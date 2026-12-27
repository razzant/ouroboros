/**
 * The last two steps of a helper at work, as its own card says them: `Read queue.py`, `Searched for "requeue", 9 matches`,
 * `Ran npm test, exit 1`. A step is a call that has ended and that this file knows how to say; any other call is no step,
 * never a tool's bare name. The words follow the tool, the subject and the count come from the call itself.
 *
 * Steps come from the live frames of the helper's own calls and, for a card opened later, from one read of the tool log
 * (`readSteps`). A helper that watches a Claude Code or Codex session is told by that session's own records instead
 * (delegated_activity.js), where they name their tools. `record.helperSteps` holds the newest two of a helper's own calls.
 */
import { apiFetch } from './api_client.js';
import { harnessPresentation } from './harness_presentation.js';
import { fmt, tr } from './i18n.js';
import { isoMicros } from './utils.js';

const KINDS = new Map(Object.entries({
    read: ['read_file', 'read', 'view_file'], edit: ['edit_file', 'edit_text', 'edit', 'multiedit', 'notebookedit', 'search_replace'],
    write: ['write_file', 'write'], list: ['list_files', 'ls', 'list_dir'], search: ['search_code', 'query_code'],
    web: ['web_search', 'search_web', 'websearch'], run: ['run_command', 'run_script', 'verify_and_record', 'bash', 'shell', 'command', 'run_terminal_cmd'],
}).flatMap(([kind, tools]) => tools.map((tool) => [tool, kind])));
const SAY = {
    read: (name) => fmt('Read {name}', { name }), edit: (name) => fmt('Edited {name}', { name }),
    write: (name) => fmt('Wrote {name}', { name }), list: (name) => fmt('Listed {name}', { name }),
    search: (query) => fmt('Searched for "{query}"', { query }), web: (query) => fmt('Searched the web for "{query}"', { query }),
    run: (command) => fmt('Ran {command}', { command }),
};
const ON_FILES = new Set(['read', 'edit', 'write', 'list']);
// How the host names the ending of a call that did its work (ouroboros/tools/tool_result.py); every other one is a refusal,
// a wait or an unread state. A command with an exit code ran whatever its ending is called.
const DID = new Set(['ok', 'ok_autocorrected', 'untyped', 'artifact_output_undeclared']);

const clip = (value, limit = 260) => typeof value !== 'string' ? ''
    : value.length > limit ? value.slice(0, limit) + '…' : value;

function commandText(cmd) {
    if (!Array.isArray(cmd)) return clip(cmd);
    const words = cmd.slice(0, 40).map(part => {
        const word = Number.isFinite(part) ? String(part) : clip(part);
        return /^[\w@%+:=./-]+$/.test(word) ? word : JSON.stringify(word);
    });
    return clip(words.join(' ') + (cmd.length > words.length ? ' …' : ''));
}

// The match count is the search's own report, never a verdict.
function searchReport(text) {
    const count = /^Found ([\d,]+) match(?:es)?\b/.exec(text);
    const matches = count ? count[1] : /^No matches found\b/.test(text) ? '0' : '';
    return matches && fmt(matches === '1' ? '{n} match' : '{n} matches', { n: matches });
}

/** What a step says, `{ text, label }`: a file by its name, the whole path in the accessible `label`. */
function step(text, label = text, report = '') {
    const said = (words) => (report ? fmt('{step}, {report}', { step: words, report }) : words);
    return { text: said(text), label: said(label) };
}
function stepWords(kind, subject, report) {
    const whole = subject.replace(/\s+/g, ' ').trim(), name = ON_FILES.has(kind) ? whole.split(/[\\/]/).filter(Boolean).at(-1) : whole;
    return name ? step(SAY[kind](name), SAY[kind](whole), report) : null;
}

/** One ended call of Ouroboros's own tools (a live frame or a row of its tool log) as a step, or null. */
export function toolCallDetail(evt) {
    const kind = KINDS.get(evt?.tool), args = evt?.args || {}, exit = Number.isSafeInteger(evt?.exit_code) ? evt.exit_code : null;
    if (!kind || !['tool_call', 'tool_call_finished'].includes(evt.type || evt.event) || evt.invocation_not_started
        || evt.tool_result_meta?.refused_step) return null;
    const ran = kind === 'run' && exit !== null;
    if (!ran && (evt.is_error || !DID.has(evt.status || 'ok'))) return null;
    if (kind === 'run') {
        if (evt.tool === 'verify_and_record' && !ran) return null;  // it looked at files or wrote down words: nothing ran
        const failed = exit ? fmt('exit {code}', { code: exit }) : '';
        return evt.tool === 'run_script' ? step(tr('task.step.ran_script', 'Ran a script'), undefined, failed)
            : stepWords(kind, commandText(args.cmd || args.command || args.check), failed);
    }
    if (kind === 'list' && ['', '.'].includes(args.path || '')) return step(tr('task.step.listed', 'Listed files'));
    return ON_FILES.has(kind) ? stepWords(kind, clip(args.path || args.file_path))
        : stepWords(kind, clip(args.query), evt.tool === 'search_code' ? searchReport(clip(evt.result_preview, 500)) : '');
}

const attemptNow = (record) => Math.max(record.cardAttempt ?? -1, record.childAttempt ?? -1);
const watchesSession = (record) => Boolean(record.executorChip && harnessPresentation(record.executorChip.harness).kind === 'harness')
    || (record.items || []).some((item) => item.activity);

/** The newest `limit` of these steps, oldest first; a step said again stands once, at its last time. */
const newest = (steps, limit = 2) => steps.sort((a, b) => a.at - b.at)
    .filter((step, index) => !steps.slice(index + 1).some((later) => later.label === step.label)).slice(-limit);

/** Keeps a helper's own ended call. A row of any other task, one that tells of no step and one said before the attempt at work
 *  began are passed over. Returns whether the card's steps changed. */
export function noteStep(record, evt) {
    if (!record?.isSubagent || evt?.task_id !== record.groupId) return false;
    const said = toolCallDetail(evt), stamp = isoMicros(evt.ts), at = Number.isFinite(stamp) ? stamp : Date.now() * 1000;
    if (!said || at < record.wordsSince || evt.task_attempt < attemptNow(record)) return false;
    const before = (record.helperSteps || []).map((step) => step.key).join(), key = evt.invocation_id || `${at}:${said.label}`;
    const attempt = evt.task_attempt ?? Math.max(attemptNow(record), 1);  // a call that names none is of the attempt at work, the first one's if none is known
    record.helperSteps = newest([...(record.helperSteps || []).filter((step) => step.key !== key && step.attempt >= attempt), { ...said, key, at, attempt }]);
    return record.helperSteps.map((step) => step.key).join() !== before;
}

// The calls a session's records name, each with the later record of its result: a call without one may still run, or have
// failed (its problem is told in the session's own words). Claude Code writes its tool's name before the target again.
function sessionSteps(record) {
    const rows = new Map();
    for (const item of record.items || []) {
        if (item.attempt < attemptNow(record)) continue;
        for (const row of item.activity?.technical?.recent || []) {
            rows.set(`${item.activity.run_id}:${row.seq ?? `${row.label}:${row.detail}`}`, { ...row, since: isoMicros(item.sourceTs) || 0 });
        }
    }
    const open = [], ended = [];
    for (const [key, { label, detail = '', actor, seq, since }] of [...rows].sort(([, a], [, b]) => a.since - b.since || a.seq - b.seq)) {
        const tool = String(label || '');
        if (tool === 'tool results') {
            const call = open.findIndex((one) => one.actor === actor && (detail === one.tool || detail.startsWith(`${one.tool} `)));
            if (call >= 0) ended.push(...open.splice(call, 1));
            continue;
        }
        const kind = KINDS.get(tool.toLowerCase()), [target, cut] = detail.split('\n⚠️ OMISSION NOTE');
        const subject = target.startsWith(`${tool}: `) ? target.slice(tool.length + 2) : target;
        // A path cut short has lost its file's name.
        const said = kind && !(cut && ON_FILES.has(kind)) && stepWords(kind, cut ? `${subject}…` : clip(subject));
        if (said) open.push({ ...said, key, actor, tool, at: since + (seq || 0) / 1e6 });
    }
    return newest(ended);
}

/** The steps a helper's card shows, at most two `{ key, text, label }`, the newest last. One that has ended shows none, live as
 *  after a reload: its report or its cause speaks for it. */
export function stepsOf(record) {
    if (!record?.isSubagent || record.finished) return [];
    const steps = watchesSession(record) ? sessionSteps(record) : (record.helperSteps || []).filter((step) => step.attempt >= attemptNow(record));
    return steps.map(({ key, text, label }) => ({ key, text, label }));
}

/** Whether a helper's card is the one its task's map shows (task_map.js). */
export const onFace = (record) => record?.root?.dataset?.mapPlace === 'plate';

/** A helper's card was opened: where fewer than two of its steps are known, one read of its tool log. An answer that comes after
 *  another card was opened, another attempt began or the helper ended is let go; so is a failed read, which shows nothing. */
export async function readSteps(record) {
    if (!record?.isSubagent || record.finished || watchesSession(record) || stepsOf(record).length > 1) return;
    const asked = record.stepRead = {}, attempt = attemptNow(record);
    try {
        const response = await apiFetch(`/api/logs/tools?task_id=${encodeURIComponent(record.groupId)}&limit=20`, { cache: 'no-store' });
        const { entries } = response.ok ? await response.json() : {};
        if (!Array.isArray(entries) || record.stepRead !== asked || !onFace(record) || record.finished || attemptNow(record) !== attempt || record.alive?.() === false) return;
        if (entries.filter((row) => noteStep(record, row)).length) (record.write || ((write) => write()))(() => { record.paintMeta?.(); return true; });
    } catch { /* The steps already heard stand. */ }
}

/** A card's slot starts over: nothing the previous helper did, spent or left is this one's (helper_facts.js keeps its two here too). */
export function clearHelperFaceState(record) {
    Object.assign(record, { helperSteps: null, stepRead: null, helperRun: null, helperEnd: null });
}
