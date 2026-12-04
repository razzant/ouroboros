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
 * the runs whose place or facts may still change; without a saved computer only a run no read answered yet is asked
 * (a removed computer's sessions keep their history). Two sessions under one run id are said as that, never one's
 * policy or controls shown for the other. */
import { apiClient, withinRequestLifetime } from './api_client.js';
import { LOCAL, MAC_NAME, adoptListing, computerMarkHtml, computersOf } from './computers.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { controlIcon } from './page_icons.js';
import { statusMarkHtml } from './status_mark.js';
import { escapeHtmlAttr as esc } from './utils.js';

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
    return left > 0 ? `in ${left} min` : 'now';
}
const live = (session) => !session?.ended;
const confirmedEnd = (session) => (session?.confirmed && session.ends_at !== null && session.ends_at !== undefined ? session.ends_at : null);
/** The end its engine promised for all of a session's work: confirmed, where a deadline stops every process (cgroup). */
const promisedEnd = (session) => (session?.boundary === 'cgroup' ? confirmedEnd(session) : null);
/** A recorded place that is another computer: never this one, never an unknown ''. */
const elsewhere = (place) => typeof place === 'string' && place !== '' && place !== LOCAL;
const panicTarget = (session) => JSON.stringify([session.computer, session.invocation_id, session.run_id]);

/** What ends this session by itself, conditionally: the engine's confirmed deadline and what it stops then, or that
 *  none is confirmed yet. */
export function endWords(session, where) {
    const end = confirmedEnd(session);
    if (session?.engine_not_running) return `engine not running on ${where} — work there may continue, not confirmed`;
    if (session?.deadline_state === 'enforcing') return `${where} is stopping it: its deadline came`;
    if (end === null) return 'its end is not confirmed yet';
    if (session.boundary === 'cgroup') return `permission ends at ${hhmm(end)}; if the ${where} engine is running, it stops this work`;
    return `permission ends at ${hhmm(end)}; ${session.boundary === 'marker'
        ? `the ${where} engine then stops only its marked processes, and work started through other services may go on`
        : `whether the ${where} engine then stops all of this work is not confirmed`}`;
}

// A start its engine accepted nothing for ends its record with that refusal's code (`remote_deadline.START_UNACCEPTED`).
const START_UNACCEPTED = new Set(['run_deadline_unsupported', 'run_deadline_passed']);
// An earlier version ended a start's record with these codes too; they say no more than the code itself.
const EARLIER_START_ENDS = new Map([
    ['run_deadline_expired', 'its deadline ended it there (run_deadline_expired)'],
    ['run_deadline_record_unavailable', 'its engine could not keep its deadline record there (run_deadline_record_unavailable)'],
]);

/** How a session there ended, in the engine's own terms (`end_cause`, `deadline_state`, its word), never guessed. */
export function endedWords(session) {
    const word = String(session?.ended || '');
    if (START_UNACCEPTED.has(word)) return `its engine accepted nothing there (${word}); nothing ran`;
    if (EARLIER_START_ENDS.has(word)) return EARLIER_START_ENDS.get(word);
    const stop = session?.enforcement?.result === 'confirmed' ? ' · the server confirmed its processes are gone'
        : session?.enforcement?.result === 'unresolved' ? ` · the server could not confirm every process stopped${
            session.enforcement.reason ? ` (${session.enforcement.reason})` : ''}` : '';
    if (session?.end_cause === 'deadline_queued') return 'its deadline passed while it waited in the queue there; nothing ran';
    if (session?.end_cause === 'deadline_before_run') return 'its deadline ended it there before its run began';
    // No stage proven, or an earlier record's guess from a missing start time: the cause alone.
    if (session?.end_cause === 'deadline_ended' || session?.end_cause === 'deadline_before_start') return 'its deadline ended it there';
    if (session?.end_cause === 'deadline' || word === 'expired') return `stopped there by its deadline${stop}`;
    return { interrupted: 'interrupted there when its engine restarted; not started again', closed: 'ended there',
        succeeded: 'ended there', completed: 'ended there', failed: 'failed there', cancelled: 'cancelled there',
        test_session: 'a test session, ended there' }[word] || `ended there (${word})`;
}

/** Where the session stands there, for its Runs on row. */
function runsOnWords(session, end, where) {
    if (session.ended) return endedWords(session);
    if (session.deadline_state === 'enforcing') return `${where} is stopping it: its deadline came`;
    if (session.deadline_state === 'unknown') return `its deadline there is in a state this computer does not know (${session.deadline_word || 'unnamed'})`;
    const refused = session.refused_code ? `its engine did not accept the renewal (${session.refused_code}); ` : '';
    if (end === null) return `${refused}deadline not confirmed yet`;
    return refused + (session.boundary === 'cgroup' ? `stops no later than ${hhmmss(end)}`
        : `its deadline there is ${hhmmss(end)}; ${session.boundary === 'marker' ? 'then only its marked processes stop'
            : 'whether all of it stops then is not confirmed'}`);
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
        return { chip: 'Stopping', check: true, text: endWords(session, where) };
    }
    if (session.refused_code && !(owed || session.engine_not_running || session.unreachable_since)) {
        return { chip: 'Unconfirmed', check: true, text: `Renewal not accepted there (${session.refused_code}) · ${endWords(session, where)}` };
    }
    if (!(owed || session.engine_not_running || session.unreachable_since)) return null;
    const silent = session.unreachable_since ? `No answer since ${hhmm(session.unreachable_since)} · ` : '';
    return { chip: owed ? 'Stop asked, not confirmed' : 'Unconfirmed', check: true, text: `${silent}${endWords(session, where)}` };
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
    const what = change.policy === 'finish_until' ? `Finish on its own until ${hhmm(change.finish_until)}` : `Stop after ${STOP_AFTER_MIN} min`;
    const at = change.at ? ` at ${hhmm(change.at)}` : '';
    if (change.state === 'unknown') return `${what}, sent${at}: whether it applied there is not known; the deadline there has moved on since.`;
    return change.state === 'unconfirmed'
        ? `${what}, sent${at}: its answer did not come, so it is not confirmed; the next read says whether it applies.`
        : `${what}, asked${at}: not applied there${change.code ? ` (${change.code})` : ''}.`;
}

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
    return words ? `${words}${answer.message ? ` (${answer.message})` : answer.code ? ` (${answer.code})` : ''}.` : '';
}

/** A press whose request failed: this Mac's own refusal (4xx) changed nothing; anything else (no answer, a fault after
 *  it may have been sent) leaves its outcome unknown until the next read. */
export function failedPressWords(error) {
    const status = Number(error?.status) || 0;
    const why = String(error?.message || error || '');
    return status >= 400 && status < 500 ? `Not applied: ${why}`
        : `Not confirmed: its answer did not come${why ? ` (${why})` : ''}; the next read says what holds there.`;
}

/** The Details rows of one session, `[label, html]`; only facts the server sent. `note` is what this page's last press
 *  was answered, `asking` that a press waits for its answer, `panicked` that this page pressed Panic. */
export function sessionRows(session, { computers = null, nowMs = Date.now(), note = '', asking = false, panicked = false } = {}) {
    if (!session) return [];
    const where = computers ? (computers.engines || []).find((entry) => entry.name === session.computer)?.label || session.computer : session.computer;
    if (session.deliveryOnly) return [
        ['Runs on', `${computerMarkHtml(session.computer, computers, { size: 12 })} · session permission not confirmed`],
        ['Returned', esc(stillToComeWords(session, [], where))],
    ];
    const end = confirmedEnd(session);
    const rows = [['Runs on', `${computerMarkHtml(session.computer, computers, { size: 12 })} · ${esc(runsOnWords(session, end, where))}`]];
    if (live(session)) {
        const until = finishUntilOf(session, nowMs);
        const stopped = stopAsked(session, panicked);  // its Stop was asked: nothing lengthens it, nothing is offered
        const off = asking ? ' aria-busy="true" disabled' : stopped ? ' disabled' : '';
        const choice = (policy, words, attrs = '') => `<button type="button" class="ui-segment${session.policy === policy ? ' active' : ''}" role="radio"`
            + ` aria-checked="${session.policy === policy}" data-remote-policy="${policy}"${attrs}${off}>${words}</button>`;
        const ends = endWords(session, where);
        const said = note || (asking ? 'Applying…' : stopped ? 'Its Stop was asked: nothing lengthens it any more.'
            : changeWords(session.change));
        rows.push([`If ${MAC_NAME} goes silent`, `<div class="ui-segment-group remote-session-policy" role="radiogroup" aria-label="If ${esc(MAC_NAME)} goes silent"`
            + ` data-remote-invocation="${esc(session.invocation_id)}">${choice('stop', `Stop after ${STOP_AFTER_MIN} min`)}`
            + `${choice('finish_until', `Finish on its own until ${hhmm(until)}`, ` data-until="${until}"`)}</div>`
            + `<span class="remote-session-note">${APPLIES_NOW} ${esc(ends.charAt(0).toUpperCase() + ends.slice(1))}.</span>`
            + `<span class="ui-result" data-remote-result role="status" aria-live="polite"${(note || (!asking && !stopped && changeWords(session.change)))
                ? ' data-tone="danger"' : ''}>${esc(said)}</span>`]);
    }
    const sent = sentWords(session.sent);
    if (sent) rows.push(['Sent', esc(sent)]);
    const files = Array.isArray(session.files_waiting) ? session.files_waiting : [];
    const coming = stillToComeWords(session, files, where);
    if (coming) rows.push(['Still to come', esc(coming)]);
    const by = startedByWords(session);
    if (by) rows.push(['Started by', `<span data-i18n-skip>${esc(by)}</span>`]);
    if (files.length) rows.push(['Files', filesHtml(session, files, where)]);
    return rows;
}

/** A held entry naming a folder (`dir/`, `./`): a part of what waits there its collector could not list, never one file. */
const isFolder = (file) => String(file?.path || '').endsWith('/');

/** The files still on that computer: each named one with its size and why it stayed, a folder not listed in full as
 *  that; a hold record this Mac could not read is said as that, never as a file name or a file to fetch. "Let them
 *  go" lets that copy go. */
function filesHtml(session, files, where) {
    const named = files.filter((file) => file?.path);
    return (named.length ? `<ul class="remote-session-files">${named.map((file) => `<li><span data-i18n-skip>${esc(file.path)}</span>`
        + ` · ${esc(isFolder(file) ? 'a folder not listed in full' : fileSizeWords(file.bytes))}`
        + `${file.reason ? ` · ${esc(file.reason)}` : ''}</li>`).join('')}</ul>` : '')
        + (named.length < files.length ? '<span class="remote-session-note">This computer could not read its record of what waits there.</span>' : '')
        + `<span class="remote-session-note">Still on ${esc(where)}, not copied back.</span>`
        + `<button type="button" class="btn btn-ghost btn-sm" data-remote-release="${esc(session.invocation_id)}">Let them go</button>`;
}

const count = (n, one, many = `${one}s`) => `${Number(n).toLocaleString('en-US')} ${Number(n) === 1 ? one : many}`;

/** What this Mac sent when the session was staged: the folder's copy, the instructions with the memory they carry,
 *  the attached inputs, and when; '' when it was not recorded. */
export function sentWords(sent) {
    if (!sent || typeof sent !== 'object') return '';
    const inputs = Number(sent.inputs) || 0;
    return `A copy of the project folder (${count(sent.files || 0, 'file')}, ${sizeWords(sent.bytes)}), the task's `
        + `instructions with the memory they carry (${sizeWords(sent.instructions_bytes)})`
        + (inputs ? ` and ${count(inputs, 'attached input')}` : '') + (sent.at ? ` · ${hhmm(sent.at)}` : '');
}

/** What has not come back yet: the changed files and outputs while it works, else what came home and what still
 *  waits there. Never a result nobody announced. */
export function stillToComeWords(session, files = [], where = session?.computer) {
    const folders = files.filter((file) => file?.path && isFolder(file)).length;
    const named = files.filter((file) => file?.path).length - folders;
    const parts = [...(named ? [count(named, 'file')] : []), ...(folders ? [`${count(folders, 'folder')} not listed in full`] : [])];
    const waiting = files.length ? `${parts.length ? parts.join(' and ') : 'files this computer cannot name'} still on ${where} (below)` : '';
    const back = session.returned;
    // undefined: the run's own record is not read yet (`returnedFor`); null: there is no receipt to show.
    if (back === undefined) return `File return not confirmed yet${waiting ? `; ${waiting}` : ''}`;
    if (!back) return live(session) ? 'Its changed files and outputs, when it ends' + (waiting ? `; ${waiting}` : '')
        : waiting || 'Its changed files and outputs: return not confirmed';
    const at = Number.isFinite(back.at) ? ` at ${hhmm(back.at)}`
        : back.ignored || back.evidence_files || back.changed_files ? ' (time unknown)' : '';
    if (back.state === 'outputs_returned') {
        return `${waiting ? `${waiting}; ` : ''}${count(back.ignored, 'output')} came back${at}; full return not confirmed`;
    }
    const came = [Number.isFinite(back.changed_files) ? count(back.changed_files, 'changed file') : 'its changes',
        ...(back.ignored ? [count(back.ignored, 'output')] : back.ignored === null ? ['output count unknown'] : []),
        ...(back.evidence_files ? [count(back.evidence_files, 'evidence file')] : [])];
    return `${waiting ? `${waiting}; ` : session.deliveryOnly ? '' : 'Nothing; '}${session.deliveryOnly ? 'Came' : 'came'} back${at}: ${came.join(', ')}`;
}

/** Who started it: this Ouroboros on this computer, or another one (its short id). */
export function startedByWords(session) {
    if (!session?.started_by && session?.started_here === undefined) return '';
    const at = session.sent?.at ? ` · ${hhmm(session.sent.at)}` : '';
    return session.started_here ? `Ouroboros on ${MAC_NAME}${at}`
        : `another Ouroboros (${String(session.started_by || 'unknown').slice(0, 8)})${at}`;
}

export function sizeWords(bytes) {
    const n = Number(bytes) || 0;
    return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : n >= 1e3 ? `${Math.round(n / 1e3)} KB` : `${n} B`;
}

/** A waiting file's size: 'size unknown' when its record has none; a real 0 is 0 B. */
export const fileSizeWords = (bytes) => (typeof bytes === 'number' && Number.isFinite(bytes) && bytes >= 0 ? sizeWords(bytes) : 'size unknown');

/** The banner's line for the sessions of one computer that does not answer ('' when it answers). A group promises only
 *  what each of its sessions does: one without a promised end leaves the time unsaid. The time is the engine's own
 *  promise, never a confirmation (contract run-deadline/1, item 10). */
export function outageWords(sessions, where, nowMs = Date.now()) {
    const group = (Array.isArray(sessions) ? sessions : [sessions]).filter((session) => session && live(session) && session.unreachable_since);
    if (!group.length) return '';
    const since = Math.min(...group.map((session) => Number(session.unreachable_since)));
    const ends = group.map(promisedEnd);
    const end = ends.includes(null) ? null : Math.max(...ends);
    const what = group.length === 1 ? 'this work' : `these ${group.length} sessions`;
    return `${where} unreachable since ${hhmm(since)} · ${group.some((session) => stopAsked(session)) ? 'stop not confirmed, ' : ''}`
        + (end === null ? `when it stops ${what} is not confirmed yet`
            : `its engine promised to stop ${what} by ${hhmm(end)}, ${inMinutes(end, nowMs)}; not confirmed`);
}

/** Show the number permitted to finish separately from the latest stop bound for all sessions. */
export function panicLines(panic, label = (name) => name) {
    return (Array.isArray(panic) ? panic : []).filter((line) => Number(line?.unconfirmed) > 0).map((line) => {
        const n = Number(line.unconfirmed);
        const finishing = Number(line.finishing) || 0;
        const last = line.latest_end ? hhmmss(line.latest_end) : '';
        const where = line.computer ? label(line.computer) : 'a computer whose record cannot be read';
        return `${n} ${n === 1 ? 'session' : 'sessions'} on ${where}: stop asked, not confirmed`
            + (finishing ? `; ${finishing} allowed to finish on their own` : '')
            + (last ? `; the last stops no later than ${last}`
                : finishing || Number(line.ends_unknown) > 0 ? '; when the last stops is not confirmed yet' : '');
    });
}

/** The Panic lines after a reload, from Emergency Stop's own record per computer (`owed`: its `owed_stops`; null:
 *  unread): a count with no time, since that record binds no stop to one session's deadline; an unread one is said
 *  as that, never as none. */
function owedPanicLines(owed, panic, label) {
    const mayRun = new Set((Array.isArray(panic) ? panic : []).filter((line) => Number(line?.unconfirmed) > 0).map((line) => String(line.computer)));
    return [...owed].flatMap(([name, n]) => (n === null
        ? (mayRun.has(name) ? [`${label(name)}: whether Emergency Stop still owes a stop there could not be read`] : [])
        : n > 0 ? [`${n} ${n === 1 ? 'stop' : 'stops'} on ${label(name)} asked by Emergency Stop, not confirmed`] : []));
}

/* ---- One read for every room ------------------------------------------------------------------------------------- */

const stores = new WeakMap();  // one per API client: every room of a page shares its reads
function storeFor(api) {
    let store = stores.get(api);
    if (!store) {
        store = { sessions: [], panic: [], at: 0, reading: null, since: 0, seq: 0, readingSeq: 0, adopted: 0, listeners: new Set(),
            panicPending: null, panicTargets: new Set(), onPanic: null,
            pollOrder: new Set(),  // eligible visible ids in the order they are due to be asked
            owed: new Map(),  // computer -> stops Emergency Stop's own record still owes there (runs and run-id-less starts); null: unread
            places: new Map(),  // run id -> last addressed custody fact (place and return, not policy)
            facts: new Map(),  // run id -> its own RemoteSessionFacts (live, or asked for by id: an ended one's too)
            ambiguous: new Set(),  // run ids more than one listed session carries: neither speaks for a card
            saved: false,  // a computer is saved (as the newest state body carrying the list said): read again on the timer
            listKnown: false,  // a state body carrying the computers list has been seen
            epoch: 0,  // bumped by every change that can make work (pollLifetime)
            settled: -1,  // the epoch a complete listing begun in it found nothing left to ask
            asked: -1,  // the epoch whose evidence a read was begun for at once (one such read per epoch)
            timer: 0,  // the page's one half-minute read (armPoll)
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
/** The runs that can change (or, with no saved computer, have never been answered). New cards join behind runs
 *  already waiting for their turn, newest first within the arriving group. */
function runsToAsk(store) {
    const ids = new Set();
    for (const runs of store.wanted.values()) {
        for (const id of runs) if (store.saved ? !settledRun(store, id) : !store.places.has(id)) ids.add(id);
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
        .map((row) => [String(row.name), row.owed_stops && typeof row.owed_stops === 'object'
            ? (Number(row.owed_stops.runs) || 0) + (Number(row.owed_stops.starts) || 0) : null]));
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
    const epoch = store.epoch;
    const reading = (async () => {
        try {
            const answer = adoptListing(await withinRequestLifetime((signal) => api.engineConnections({ runs, signal }),
                { lifetimeMs: READ_LIFETIME_MS }));
            // A body short of any member speaks for nothing: the last answer, its lines and the poll stand.
            if (!completeListing(answer)) throw new Error('incomplete listing');
            if (seq > store.adopted) {
                store.adopted = seq;
                adopt(store, answer);
                if (store.panicPending && seq > store.panicPending.before) store.panicPending = null;
            }
            if (epoch === store.epoch && seq === store.adopted && nothingLeft(store)) store.settled = epoch;
        } catch { /* the last answer stands; a card never claims more than it said */ }
        if (store.reading === reading) store.reading = null;
        store.at = Date.now();
        notify(store);
        armPoll(store, api);  // an answer can settle the last run still owed one
    })();
    store.reading = reading;
    store.readingSeq = seq;
    store.since = Date.now();
    return reading;
}

// The page's one half-minute read lives by one invariant: it is retired only on positive, complete evidence that
// nothing is left to ask, read after the last change that could have made work; everything else keeps it armed. Nothing
// left is a state body whose computers list is an empty array, and a complete listing begun after the last change (a
// computer saved or removed, an Emergency Stop request, a card run starting to wait, a room mounting: each bumps
// `epoch`) that shows no stop owed (run-id-less starts included), no live session and no card run waiting. Unknown is
// never empty: no body yet, a partial one, a failed or non-2xx read, a body short of a member or whose stop ledger was
// not read keeps the last obligation, its line and the read, at the same half-minute cadence. One timer per page; the
// last room closing releases it.
const completeListing = (answer) => Boolean(answer) && answer.stop_ledger_read === true
    && ['connections', 'sessions', 'panic', 'places'].every((key) => Array.isArray(answer[key]));
const owesStop = (store) => Boolean(store.panicPending) || owedPanicLines(store.owed, store.panic, String).length > 0;
const runsWaiting = (store) => [...store.wanted.values()]
    .some((runs) => [...runs].some((id) => (store.saved ? !settledRun(store, id) : !store.places.has(id))));
const nothingLeft = (store) => store.listKnown && !store.saved && !owesStop(store) && !runsWaiting(store)
    && !store.sessions.some(live);
const pollDue = (store) => store.listeners.size > 0 && !(nothingLeft(store) && store.settled === store.epoch);
// A change that could have made work: earlier "nothing left" evidence no longer counts.
const changed = (store) => { store.epoch += 1; };
function armPoll(store, api) {
    const due = pollDue(store);
    if (due && !store.timer) {
        store.timer = setInterval(function pollRemoteSessions() {
            if (pollDue(store)) void readSessions(store, api); else armPoll(store, api);
        }, READ_EVERY_MS);
    } else if (!due && store.timer) {
        clearInterval(store.timer);
        store.timer = 0;
    }
    // Due only for want of evidence after a change: ask once now rather than idle a half minute (never a retry loop:
    // a read that fails waits for the timer).
    if (due && nothingLeft(store) && store.asked !== store.epoch && !store.reading) {
        store.asked = store.epoch;
        void readSessions(store, api);
    }
}

/* ---- A room's cards and banner ----------------------------------------------------------------------------------- */

/** The delegated runs a card's timeline names (delegated_activity.js), newest last. */
const runIdsOf = (record) => [...new Set((record?.items || []).map((item) => item?.activity?.run_id).filter(Boolean).map(String))];
const ownChildren = (root, className) => [...(root?.children || [])].filter((node) => node.classList?.contains(className));
const ownChild = (root, className) => ownChildren(root, className)[0] || null;

/**
 * One room's remote sessions: `update()` after the room's cards change (cheap without sessions), `destroy()`.
 * `latest()` is the room's newest state body (its `computers`); `page` holds the bar's note (Main) or status bar.
 */
export function createRemoteSessions({ page, records = new Map(), latest = () => null, watch = null, api = apiClient,
    win = globalThis.window, ask = openConfirmDialog } = {}) {
    const doc = page?.ownerDocument;
    if (!doc) return { update() {}, destroy() {} };
    const store = storeFor(api);
    const room = {};  // this room's key among the store's wanted runs
    const cards = new Map();  // a card's record -> the runs its timeline names, as the room's last update saw them
    const painted = new Set();  // the cards holding something this module drew
    const notes = new Map();  // invocation -> what the owner's last press on this page was answered
    const asking = new Set();  // invocations whose press waits for its answer
    let computers = null;
    let banner = null;
    let destroyed = false;
    const label = (name) => (computers?.engines || []).find((entry) => entry.name === name)?.label || name;
    const computerLabelOf = (place) => (elsewhere(place) ? label(place) : 'another computer');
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
        || (() => { const node = doc.createElement(tag); node.className = className; node.setAttribute('data-remote-session', id); return node; })();
    const placed = (parent, node, cursor) => {
        if (node !== cursor && !(cursor === null && node.parentElement === parent && !node.nextElementSibling)) parent.insertBefore(node, cursor);
        return node.nextElementSibling || null;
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
                const rows = (session ? sessionRows(session, { computers, note: notes.get(key) || '', asking: asking.has(key),
                    panicked: store.panicTargets.has(panicTarget(session)) }) : [['Runs on', esc(`${computerLabelOf(placeOf(run))}: more than one session `
                    + 'there carries this run id, so this computer cannot tell which is this one; nothing is offered for it')]])
                    .map(([name, value]) => `<div class="chat-live-fact"><dt>${esc(name)}</dt><dd>${value}</dd></div>`).join('');
                if (block.dataset.html !== rows) { block.innerHTML = rows; block.dataset.html = rows; }
            }
            const said = lines.get(key);
            if (!foot || !said) continue;
            const line = keyed(foot, 'remote-session-line', key, 'div');
            footCursor = placed(foot, line, footCursor);
            const html = `<span class="ui-chip remote-session-chip" data-tone="neutral">${RING}${esc(said.chip)}</span>`
                + `<span class="remote-session-words">${esc(said.text)}</span>`
                + (said.check ? `<button type="button" class="btn btn-ghost btn-sm" data-remote-check="${esc(session.computer)}">Check status</button>` : '');
            if (line.dataset.html !== html) { line.innerHTML = html; line.dataset.html = html; }
        }
        if (entries.length || anyElsewhere) painted.add(record); else painted.delete(record);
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
            ...(store.panicPending ? panicLines(store.panicPending.lines, label) : owedPanicLines(store.owed, store.panic, label))
                .map((words) => ({ computer: '', words }))];
        if (!lines.length || !host) { banner?.remove(); banner = null; return; }
        if (!banner) {
            banner = doc.createElement('div');
            banner.className = 'remote-outage';
            banner.setAttribute('role', 'status');
            host.append(banner);
        }
        const html = lines.map(({ computer, words }) => `<p class="remote-outage-line">${computer ? `<span class="computer-mark-glyph" aria-hidden="true">${controlIcon('server', 12)}</span>` : ''}`
            + `<span>${esc(words)}</span>${computer ? `<button type="button" class="btn btn-default btn-sm" data-remote-check="${esc(computer)}">Check</button>` : ''}</p>`).join('');
        if (banner.dataset.html !== html) { banner.innerHTML = html; banner.dataset.html = html; }
    }

    function paint() {
        if (destroyed) return;
        const shown = [];
        for (const record of records.values()) {
            const runs = record?.root ? cards.get(record) || [] : [];
            if (!runs.length) continue;
            const entries = entriesOf(runs);
            shown.push(...entries.filter((entry) => entry.session).map((entry) => entry.session));
            if (entries.length || painted.has(record) || runs.some((id) => elsewhere(placeOf(id)))) paintCard(record, runs, entries);
        }
        paintBanner(shown);
    }

    // A press waits for its answer (Applying…), then says its own outcome (`pressWords`) beside the choice, which shows
    // what the engine confirmed; the session's facts the answer carries are its own, nothing else's.
    async function act(button, call, { invocation = '', press = false } = {}) {
        button.disabled = true;
        if (invocation) notes.delete(invocation);
        if (press && invocation) { asking.add(invocation); paint(); }
        try {
            const answer = await call();
            if (answer?.view && invocation) {
                for (const [id, session] of store.facts) if (session.invocation_id === invocation) store.facts.set(id, { ...session, ...answer.view });
            }
            const said = pressWords(answer);
            if (said && invocation) notes.set(invocation, said);
        } catch (error) {
            if (invocation) notes.set(invocation, failedPressWords(error));  // no answer is no refusal: unknown
        } finally {
            asking.delete(invocation);
            button.disabled = false;
            paint();
            await readSessions(store, api);
        }
    }
    const onClick = (event) => {
        const hit = (selector) => event.target?.closest?.(selector);
        const policy = hit('[data-remote-policy]');
        if (policy && policy.getAttribute('aria-checked') !== 'true' && !policy.disabled) {
            const invocation = policy.closest('[data-remote-invocation]')?.dataset.remoteInvocation;
            const body = policy.dataset.remotePolicy === 'finish_until'
                ? { policy: 'finish_until', finish_until: Number(policy.dataset.until) } : { policy: 'stop' };
            if (invocation) void act(policy, () => api.remoteSessionPermission(invocation, body), { invocation, press: true });
            return;
        }
        const release = hit('[data-remote-release]');
        if (release && !release.disabled) {
            const invocation = release.dataset.remoteRelease;
            release.disabled = true;
            void ask({ title: 'Discard this server copy?', confirmLabel: 'Discard server copy', danger: true,
                body: 'Files still on the server that were not copied back will be lost. Copies already delivered stay here.' })
                .then((confirmed) => {
                    if (confirmed && !destroyed) return act(release, () => api.remoteSessionReleaseCopy(invocation), { invocation });
                }).finally(() => { release.disabled = false; });
            return;
        }
        const check = hit('[data-remote-check]');
        if (check) void act(check, () => api.engineConnectionCheck(check.dataset.remoteCheck));
    };
    page.addEventListener('click', onClick);
    store.listeners.add(paint);
    changed(store);  // a room mounting: what it shows has not been asked yet
    // This page's Panic is said at once from what is known (never behind a read, a lost connection or another room's
    // read in flight); a read begun after it follows.
    if (!store.onPanic) {
        store.onPanic = () => {
            const before = store.seq;  // every read begun so far may be held by a lost connection
            store.panicPending = { before, lines: store.panic };
            changed(store);
            for (const session of store.sessions) {
                if (live(session) && session.started_here !== false) store.panicTargets.add(panicTarget(session));
            }
            notify(store);
            armPoll(store, api);
            setTimeout(() => void readSessions(store, api, { after: before }), 1500);
        };
    }
    if (store.listeners.size === 1) win?.addEventListener?.('ouro:panic', store.onPanic);
    // While a computer is saved, the runs still changing are read again every half minute and the words move with the
    // clock; the page's one timer (armPoll) reads by id, never the cards' history.
    // Only a state body whose computers list is an array says whether a computer is saved: a room with none yet (a
    // retired snapshot, a page still reading) or a body that omits the list knows nothing and changes nothing the
    // page's other rooms learnt.
    function learn(state) {
        const seen = computersOf(state);
        if (seen) computers = seen;
        if (!seen || !Array.isArray(state?.computers?.engines)) return false;
        const names = seen.engines.map((entry) => entry.name).sort().join('\n');
        if (!store.listKnown || names !== store.names) changed(store);  // a computer saved or removed
        store.listKnown = true;
        store.names = names;
        store.saved = seen.engines.length > 0;
        return true;
    }
    // The page's state bodies reach this room while it is away too (a removal from Settings): the poll follows them.
    const unwatch = typeof watch === 'function' ? watch(() => { if (!destroyed && learn(latest?.())) armPoll(store, api); }) : null;

    return {
        update() {
            if (destroyed) return;
            learn(latest?.());
            cards.clear();
            const wanted = new Set();
            for (const record of records.values()) {
                const runs = record?.root ? runIdsOf(record) : [];
                if (!runs.length) continue;
                cards.set(record, runs);
                for (const id of runs) wanted.add(id);
            }
            const before = store.wanted.get(room);
            if ([...wanted].some((id) => !before?.has(id))) changed(store);  // a card run starting to wait
            store.wanted.set(room, wanted);
            const since = Date.now() - store.at;
            const unasked = [...wanted].some((id) => !store.places.has(id));  // a removed computer's run is asked too
            if ((store.saved && since > READ_EVERY_MS) || (unasked && since > ASK_AGAIN_MS)) void readSessions(store, api);
            armPoll(store, api);
            if (store.sessions.length || store.places.size || banner || painted.size) paint();
        },
        destroy() {
            destroyed = true;
            if (typeof unwatch === 'function') unwatch();
            store.listeners.delete(paint);
            store.wanted.delete(room);
            armPoll(store, api);
            if (!store.listeners.size) win?.removeEventListener?.('ouro:panic', store.onPanic);
            page.removeEventListener('click', onClick);
            banner?.remove();
        },
    };
}
