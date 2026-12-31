/**
 * The last two steps of a helper at work, as its own card says them: `Read queue.py`, `Searched for "requeue", 9 matches`,
 * `Ran npm test, exit 1`. A step is a call that has ended and that this file knows how to say; any other call is no step,
 * never a tool's bare name. The words follow the tool, the subject and the count come from the call itself.
 *
 * Steps come from the live frames of the helper's own calls and, for a card opened later, from one read of the tool log
 * (`readSteps`). A helper that watches a Claude Code or Codex session is told by that session's own records instead
 * (delegated_activity.js), where they name their tools. `record.helperSteps` holds the newest two of a helper's own calls,
 * `record.sessionSteps` those of its session. Only the attempt at work counts.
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
// Whether a call is of the attempt at work: by its number, and by when that attempt began, which may be heard after the call.
const atWork = (record, attempt, at) => !(attempt != null && attempt < attemptNow(record) || at < record.wordsSince);
const sessionRecords = (record) => (record.items || []).filter((item) => item.activity && atWork(record, item.attempt, isoMicros(item.sourceTs)))
    .map((item) => item.activity);
const watchesSession = (record, records = sessionRecords(record)) => Boolean(records.length
    || record.executorChip && harnessPresentation(record.executorChip.harness).kind === 'harness');

/** The newest two of these steps, which stand oldest first; a step said again stands once, at its last time. */
const newest = (steps) => steps.reduceRight((last, step) => (last.length < 2 && last[0]?.label !== step.label ? [step, ...last] : last), []);

/** Keeps a helper's own ended call. A row of any other task, one that tells of no step and one of an earlier attempt are passed
 *  over. Returns whether the card's steps changed. */
export function noteStep(record, evt) {
    if (!record?.isSubagent || evt?.task_id !== record.groupId) return false;
    const said = toolCallDetail(evt), stamp = isoMicros(evt.ts), at = Number.isFinite(stamp) ? stamp : Date.now() * 1000;
    const attempt = evt.task_attempt ?? Math.max(attemptNow(record), 1);  // a call that names none is of the attempt at work, the first one's if none is known
    if (!said || !atWork(record, attempt, at)) return false;
    const held = record.helperSteps || [], key = evt.invocation_id || `${at}:${said.label}`;
    record.helperSteps = newest([...held.filter((step) => step.key !== key && step.attempt >= attempt), { ...said, key, at, attempt }].sort((a, b) => a.at - b.at));
    return record.helperSteps.map((step) => step.key).join() !== held.map((step) => step.key).join();
}

// The calls a session's records name, each a step once its result is there. A problem of its tool's name ends a call that
// failed; where several of that name were open nobody says which one did, so none of them is a step. Claude Code writes its
// tool's name before the target again. The same records are walked once.
function sessionSteps(record, records) {
    const walked = record.sessionSteps;
    if (walked?.records.length === records.length && records.every((one, i) => one === walked.records[i])) return walked.steps;
    const seen = new Set(), open = new Map();
    let ended = [];
    for (const { run_id: run, technical, parts = [] } of records) {
        for (const { kind: told, label = '', detail = '', text, actor, seq } of [...technical?.recent || [],
            ...parts.filter((part) => part.kind === 'problem')].sort((a, b) => a.seq - b.seq)) {
            const key = `${run}:${seq ?? `${label}:${detail || text}`}`, result = label === 'tool results', failed = told === 'problem';
            if (seen.has(key)) continue;
            seen.add(key);
            const tool = result ? detail.split(' ')[0] : label, name = `${run}|${actor}|${tool}`, calls = open.get(name) || { all: [], done: 0 };
            if (failed) ended = ended.filter((call) => !calls.all.includes(call));
            else if (result && calls.all.length) ended.push(calls.all[calls.done++]);
            else if (!result) {
                const kind = KINDS.get(tool.toLowerCase()), [target, cut] = detail.split('\n⚠️ OMISSION NOTE');
                const subject = target.startsWith(`${tool}: `) ? target.slice(tool.length + 2) : target;
                // A path cut short has lost its file's name.
                calls.all.push({ key, ...kind && !(cut && ON_FILES.has(kind)) && stepWords(kind, cut ? `${subject}…` : clip(subject)) });
            }
            if (failed || calls.done === calls.all.length) open.delete(name); else open.set(name, calls);
        }
    }
    const steps = newest(ended.filter((call) => call.text));
    record.sessionSteps = { records, steps };
    return steps;
}

/** The steps a helper's card shows, at most two `{ key, text, label }`, the newest last. One that has ended shows none, live as
 *  after a reload: its report or its cause speaks for it. */
export function stepsOf(record) {
    if (!record?.isSubagent || record.finished) return [];
    const records = sessionRecords(record);
    const steps = watchesSession(record, records) ? sessionSteps(record, records)
        : (record.helperSteps || []).filter((step) => atWork(record, step.attempt, step.at));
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
    Object.assign(record, { helperSteps: null, sessionSteps: null, stepRead: null, helperRun: null, helperEnd: null });
}
