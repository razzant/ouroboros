// How the window says a host sentence (DESIGN principle 7 and "Chat authorship and System rows").
//
// A host notice (ouroboros/host_notice.py) has one phrase and its next step. The browser says both from the same
// dictionary; older server projections can supply a line the browser cannot reconstruct. Raw details stay behind Details.
//
// Rows written before notices keep the display-only table below: a producer opened its sentence with a decorative
// pictograph, and the stored row keeps its bytes (history, message keys, Copy, Telegram, the model's context). A
// closed table, keyed by the row's typed `system_type`; each entry is one producer's exact source prefix. Only a row
// whose type and opening both match loses the leading mark and its space. Every other row renders as stored: another
// type, an untyped or pre-typing row, authored words (reminder, skill notice, Project mirrors), a prefix not listed
// here. A producer that moves to a notice moves its prefixes to RETIRED_HOST_NOTICE_PREFIXES for the rows it wrote.
import { fmt, isEnglish, sentence, tr } from './i18n.js';

/** After the owner's name over a message they forwarded: whose words stand under it (`''`: its chat named nobody). */
export const forwardedWords = (from, options) => `· ${from ? fmt('forwarded from {name}', { name: from }, undefined, options)
    : tr('chat.forwarded', 'forwarded', 'forwarded', options)}`;

/** The typed refusal shared by Talk and Calls Save (RealtimeSetupError.notice). These HTTP responses
 * can also carry arbitrary diagnostic text: only the exact host template gets offered to the dictionary. */
export function callModelRefusal(body) {
    const notice = body?.notice, values = notice?.values;
    const template = "{model} is not in this engine's catalog";
    if (body?.ok !== false || (body.code !== undefined && body.code !== 'model_unavailable')
        || notice?.code !== 'model_unavailable' || notice.template !== template || notice.parts || notice.terms
        || typeof values?.model !== 'string' || Object.keys(values).length !== 1) return null;
    return { code: notice.code, template, values: { model: values.model } };
}

/** A refused call admission's typed phrase (call_contracts.py ``CallRefusal``), or null: the door's code with one
 * template and string values whose filled English is the refusal's own ``error``. The values stand as written, so only
 * that constant template is ever asked of the dictionary; anything else is the ``error`` text alone. */
export function callAdmissionRefusal(body) {
    const notice = body?.notice, template = notice?.template, values = notice?.values;
    if (body?.ok !== false || typeof template !== 'string' || !template || notice.code !== body.code || notice.parts
        || notice.terms || !values || typeof values !== 'object' || Array.isArray(values)
        || !Object.values(values).every((value) => typeof value === 'string') || fill(template, values) !== body.error) return null;
    return { code: notice.code, template, values: { ...values } };
}

export const HOST_NOTICE_PREFIXES = new Map(Object.entries({
    startup_notice: ['♻️ Restored pending queue: ', '♻️ Settling ', '♻️ The server restarted itself after ',
        '♻️ Ouroboros did not start its recovery turn '],
    command_reply: ['⚠️ Command ignored: ', '✅ Owner chat registered.', '♻️ Restarting.', '⚠️ Restart cancelled: ',
        '🧬 Evolution campaign: ', '🧬 Evolution stayed OFF: ', '🧬 Evolution did not turn on: ',
        '🧠 Background consciousness ', '🧠 Consciousness off: ', '🧠 Consciousness on: ', '🧠 Consciousness on, but ',
        '🧠 Consciousness is already ', '🧠 Consciousness: '],
    restart_notice: ['♻️ Restart requested by agent: ', '⏳ Restart drain: ', '🧬 Restart cancelled: ',
        '⚠️ Restart skipped: '],
    consciousness_notice: ['🧠 Background consciousness ', '🧠 Consciousness off: ', '🧠 Consciousness on: ', '🧠 Consciousness on, but '],
    evolution_notice: ['🧬 Evolution stayed OFF: ', '🧬 Evolution stayed off: ',
        '🧬 Evolution: ', '🧬 Evolution campaigns are self-modification work',
        '🛑 Stopped evolution task(s): ', '⚠️ Evolution stop INCOMPLETE — still live: '],
    managed_update_notice: ['🔒 An update is using the repository.'],
    supervisor_failure: ['🛑 The event-bus process of this server exited', '🛑 The task loop failed three times in a row'],
    retired_settings_notice: ['⚙️ Settings: '],
    review_pool_migration_notice: ['⚙️ Review pool: ', '⚙️ Review pool initialized. ', '⚙️ Review settings migrated. ',
        '⚙️ Review settings could not be migrated automatically: '],
    optional_bounds_notice: ['⚙️ Task limits on this install: '],
    legacy_memory_notice: ['🧠 Memory: '],
    review_enforcement_notice: ['⚙️ This install had reviews set to Blocking.'],
    model_cap_notice: ['⚙️ "Requests at once per model" held 3 '],
    subagent_cap_notice: ['⚙️ "At once, for one task" held 6 '],
    wake_max_notice: ['⚙️ The longest wait between wake-ups held 4 hours '],
    light_local_box_notice: ['⚙️ An empty Light model now follows its “Use the local model for this role” box everywhere.'],
    subscription_roles_notice: ['⚙️ Main runs on a subscription here, so roles you have not set '],
    processing_preference_retired_notice: ['⚙️ Global Processing (', '⚙️ Environment variable '],
    budget_notice: ['🚫 Model budget reached. ', '🚫 The monthly limit is reached'],
    runtime_liveness_notice: ['⚠️ A chat turn looks wedged '],
    initialization_notice: ['⚠️ Ouroboros could not confirm that this ', '⚠️ The data store is still being prepared ',
        '⚠️ Startup failed before the chat could accept messages', '⚠️ The chat is not accepting messages right now',
        '⚠️ Your message was not saved: '],
    worker_failure: ['❌ Task failed after '],
    // Progress rows: a task card's timeline line (`log_events.summarizeChatLiveEvent`).
    task_scheduled: ['🗓️ Scheduled subagent ', '🗓️ Scheduled task '],
    skill_review: ['✅ Skill review round ', '⚠️ Skill review round ', '❌ Skill review round ', '⏳ Skill review round '],
    host_progress: ['🌐 The new attempt could not reach the provider ',
        '🌐 Provider connection ', '🌐 The primary provider temporarily refused ', '🌐 This request is waiting in the model queue ',
        '🌐 The model queue could not start ',
        '🌐 The local Claudexor engine ', '🌐 The request did not reach the provider ', '🌐 Primary provider answered after ',
        '🌐 Model response received after ', '🌐 Still waiting for ', '⚡ Fallback: ',
        '📐 Plan: ', '✅ PR #', '⚠️ PR #',
        // web_search legs (`tools/search.py`) and a declared-output baseline (`tools/shell_outputs.py`).
        '🔍 Trying ', '↪ Trying ', '🔍 Searching: ', '🔍 Answer from ', '⚠️ Web search ', '⚠️ Output baseline unavailable: '],
}));

// Producers this install no longer runs: rows they already wrote keep losing only the mark at
// display (host_notice_text.test.js pins that none of them is written again).
export const RETIRED_HOST_NOTICE_PREFIXES = new Map(Object.entries({
    startup_notice: ['♻️ Restored pending queue from snapshot: ', '♻️ Cancelling '],
    // The /bg status reply before the switch's words (owner 15.11, 5A) said «🧠 Background consciousness: …».
    command_reply: ['🧠 Background consciousness:'],
    supervisor_failure: ['🛑 Supervisor loop died after repeated crashes; '],
    command_timeout_notice: ['⏱️ The separate per-call ceiling'],
    fileless_coverage_notice: ['🛡️ Since this update an install without a settings file runs the work you give it '],
    worker_failure: ['⚠️ Frequent worker crashes.', '❌ worker process crashed ',
        '❌ Deep self-review failed: worker process crashed ', '❌ Task `'],
    // Producers that now write a host notice (ouroboros/host_notice.py): a phrase without a mark, its raw facts behind Details.
    restart_notice: ['🧬 Body adoption: '],
    evolution_cycle_outcome: ['🧬 Evolution cycle absorbed ', '⚠️ Evolution cycle abandoned '],
    promotion_notice: ['❌ Evolution promotion refused: ', '❌ Failed to promote to stable: ', '✅ Promoted: '],
    managed_update_notice: ['📦 Managed update: '],
    deep_self_review_queued: ['🔎 Deep self-review queued: '],
    terminal_incident: ['🔌 Task ', '⚠️ Sending a message for task '],
    task_reaper_notice: ['⚠️ A timed-out worker (task '],
    worker_readiness_notice: ['⚠️ Worker checkout sampled after initialization ', '⚠️ Worker slot '],
    task_error: ['⚠️ Error: '],
    finalization_notice: ['⏳ Task ', '▶️ Task '],
    attachment_notice: ['📎 Attachment staging report for ', '⚠️ Task not started: every attachment was rejected.',
        '⚠️ Some declared attachments could not be staged; '],
    cancellation_notice: ['❌ cancel '],
    task_admission_notice: ['✅ Repair task ', '⚠️ Cost accounting is unavailable. ', '🚫 Budget exhausted. '],
    task_started: ['🧬 Evolution task ', '🔎 Review task '],
    evolution_notice: ['🛑 Cancelled evolution task(s): ', '🧬⚠️ Evolution paused: ', '💸 Evolution stopped: ',
        '🧬 Evolution paused: '],
    host_progress: ['🌐 Connection restored ', '🌐 Could not establish a provider connection ', '📐 Plan review:', '📐 Plan review so far:',
        '🌐 The local Claudexor engine answered again after ', '🌐 No local model slot was free', '🌐 No local model slot is free',
        '🌐 Stopped waiting for '],
}));

const prefixFor = (text, type) => [...(HOST_NOTICE_PREFIXES.get(String(type || '')) || []),
    ...(RETIRED_HOST_NOTICE_PREFIXES.get(String(type || '')) || [])].find(entry => text.startsWith(entry));

// `text` is the row as stored and decides the match; `shown` is what the caller would
// otherwise paint (the translated sentence for a `tx` type), which loses the same mark.
export function hostNoticeDisplayText(text, systemType, shown = text) {
    const source = String(text ?? '');
    const display = String(shown ?? '');
    const prefix = prefixFor(source, systemType);
    if (!prefix) return display;
    const mark = prefix.slice(0, prefix.indexOf(' ') + 1);
    // The receipt's leading mark also carries severity; keep that meaning in words.
    if (prefix === '⚠️ PR #' && display.startsWith(mark)) return `${tr('task.host.warning', 'Warning')}: ${display.slice(mark.length)}`;
    return display.startsWith(mark) ? display.slice(mark.length) : display;
}

// A tool call the host typed as failed (`is_error`) opens its result with its warning mark before the error's code
// (loop_tool_execution.py "⚠️ TOOL_ERROR (tool): …", mcp_client.py "⚠️ MCP_…"): the failure is said by its chip, so
// the mark is hidden at display, as a known host prefix is; the record keeps it.
const TOOL_ERROR_MARK = '⚠️ ';
export const toolErrorDisplayText = (evt, text) => (evt?.is_error === true && String(text ?? '').startsWith(TOOL_ERROR_MARK)
    ? String(text).slice(TOOL_ERROR_MARK.length) : text);

// A pause notice's heads before the words its press recorded, which run up to the notice's retained clause
// (ouroboros/pause_notices.py notice_text; web/tests/fixtures/pause_notice_parity.json pins both sides). The words
// are their author's: never translated (DESIGN "Language").
const PAUSE_HEADS = ['You paused this task: ', 'Ouroboros paused this task: '];
const PAUSE_RETAINED = ' Its work is retained; Resume continues it.';

/** A relayed host sentence in the install's language: by its exact text (`tx`), except a pause notice's recorded words,
 *  filled unchanged into its translated frame (`fmt`). */
export function hostSentenceText(text) {
    const source = String(text ?? '');
    const head = PAUSE_HEADS.find((entry) => source.startsWith(entry));
    const end = head ? source.lastIndexOf(PAUSE_RETAINED) : -1;
    if (!head || end <= head.length) return sentence(source) ?? source;
    const template = `${head}{words}${source.slice(end)}`;
    return translatedFill(template, sentence(template), { words: source.slice(head.length, end) }) ?? source;
}

// The task that sent a mailbox message, '' when none did: the mailbox writes "unknown" for a message without a sending
// task (owner_mailbox.deliver_task_message), never a task's id.
const sendingTask = (evt) => (evt?.source_task_id && evt.source_task_id !== 'unknown' ? String(evt.source_task_id) : '');

/** A task-mailbox message the host wrote (a silence fact, a control receipt): system provenance and no sending
 *  task, so its row says who wrote it instead of «Message from task unknown». */
export const hostTaskMessage = (evt) => evt?.provenance === 'system' && !sendingTask(evt);

// owner_mailbox stamps agent_note={author,row_address}. The program's signature is data, never the owner's words.
export function agentNoteSignature(evt) {
    if (evt?.provenance !== 'agent_note') return '';
    const author = evt.agent_note?.author || {};
    const label = String(author.label || '').trim() || 'not recorded';
    const who = author.basis === 'link_key' ? `holder of key «${label}» (agent)` : `agent "${label}" (declared, not verified)`;
    return fmt('Agent note from {author}', { author: who });
}

/** The receiver's mailbox delivery names its program, host or task source. Both the live block and Logs say a place's
 * event (`place_event` provenance: an arrival the task that took it hands on, or a peer's answer to a letter, which no
 * task sent) came from a place. The live block names a sending task by value and localizes its labels; the Logs tab
 * says "another task" and leaves the sending task's id (`task`) to its opened row (owner 27.11.2026: ids leave the
 * collapsed line). Without a sending task both say the whole "another task" sentence, never the mailbox's sentinel. */
export function taskMessagePresentation(evt, { localized = false } = {}) {
    const sender = sendingTask(evt);
    const note = agentNoteSignature(evt), host = hostTaskMessage(evt), place = evt?.provenance === 'place_event';
    const headline = note || (host
        ? (localized ? tr('task.progress.system_message', 'System message') : 'System message')
        : place ? tr('logs.message.from_place', 'Message received from a place')
            : localized && sender ? fmt('Message from task {source}', { source: sender })
                : tr('logs.message.from_another_task', 'Message from another task'));
    return { headline, senderKey: note || String(evt?.source_task_id || ''), task: note || host ? '' : sender };
}

/** A host notice's line in the interface language (`noticeWords`); '' for any other row. */
export function noticeLine(row) {
    return noticeWords(row)?.line ?? '';
}

// A row signed by an author keeps that author's words whole, whatever notice a producer left beside them: a reminder,
// a skill's or Project's notice, a program's note (`provenance: agent_note`, `agent_note_received`).
const SIGNED_TYPES = new Set(['reminder', 'safety_notice', 'skill_notice', 'project_notice', 'agent_note_received']);
export const hostWords = (row) => row?.role === 'system' && row.narration !== true && !row.declared_author
    && row.provenance !== 'agent_note' && !SIGNED_TYPES.has(row.system_type || row.type);

// Same tokens as _SLOT_TOKEN in host_notice.py. A single brace is literal only if escaped.
const SLOT_TOKEN = /\{\{|\}\}|\{([A-Za-z_][A-Za-z0-9_]*)\}|[{}]/g;
const fill = (template, values) => template.replace(SLOT_TOKEN,
    (match, key) => key ? (Object.hasOwn(values, key) ? String(values[key]) : match) : match[0]);

function translatedFill(source, translated, values) {
    if (translated === null) return null;
    const slots = [...source.matchAll(SLOT_TOKEN)];
    const remaining = new Set(slots.map(([, key]) => key).filter(Boolean));
    let invalid = slots.some(([token]) => token.length === 1);
    const required = new Set(remaining);
    const shown = translated.replace(SLOT_TOKEN, (token, key) => {
        if (!key) {
            if (token.length === 1) invalid = true;
            return token[0];
        }
        if (!required.has(key) || !Object.hasOwn(values, key)) {
            invalid = true;
            return token;
        }
        remaining.delete(key);
        return String(values[key]);
    });
    return invalid || remaining.size ? null : shown;
}

function noticeClause({ template, values = {}, terms = {} }) {
    const n = Number(values.n);
    const words = /\p{L}/u.test(template.replace(SLOT_TOKEN, ''));
    const count = words && /^(?:0|-?[1-9][0-9]{0,15})$/.test(String(values.n)) && Number.isSafeInteger(n) ? n : undefined;
    const translated = sentence(template, { n: count }) ?? (words ? null : template);
    const pairs = Object.entries(terms).map(([key, ref]) => [key, sentence(ref.text, ref)]);
    return pairs.some(([, value]) => value === null) ? null
        : translatedFill(template, translated, { ...values, ...Object.fromEntries(pairs) });
}

const isTerm = (ref) => Boolean(ref) && typeof ref === 'object' && typeof ref.text === 'string' && ref.text !== '';
const isClause = (part) => Boolean(part) && typeof part === 'object' && typeof part.template === 'string'
    && part.template !== '' && (part.values === undefined || (Boolean(part.values) && typeof part.values === 'object'))
    && (part.terms === undefined || (Boolean(part.terms) && typeof part.terms === 'object'
        && Object.values(part.terms).every(isTerm)));
const joinLines = (said) => said.map((line) => (typeof line === 'string' ? line : line.join(' '))).join('\n');
// A clause of the lines without words (a mark, a slot holding a sentence or a raw code as written) is never looked up,
// so no imported entry can reword, repeat or prefix it: its values stand as written, only its closed terms are read.
function lineClause(part) {
    if (/\p{L}/u.test(part.template.replace(SLOT_TOKEN, ''))) return noticeClause(part);
    const pairs = Object.entries(part.terms || {}).map(([key, ref]) => [key, sentence(ref.text, ref)]);
    return pairs.some(([, value]) => value === null) ? null
        : fill(part.template, { ...(part.values || {}), ...Object.fromEntries(pairs) });
}

// A Stop's receipt (`notice.lines`, host_notice.py): a literal line is said as written (a blank, the agent's own words)
// and a line of clauses joins them with one space. The row says it whole in the interface language, else as its stored
// English, which no lookup of that text whole ever replaces; any other shape keeps the stored words (null).
function noticeLinesWords(text, lines) {
    if (!Array.isArray(lines) || !lines.length || !lines.every((line) => typeof line === 'string'
        || (Array.isArray(line) && line.length && line.every(isClause)))) return null;
    const say = (source, clause) => source.map((line) => (typeof line === 'string' ? line : line.map(clause)));
    const literal = ({ template, values = {} }) => fill(template, values);
    if (joinLines(say(lines, literal)) !== text) return null;
    // The stored English keeps its marks. Hide only a leading, typed mark clause; a quoted line is never examined.
    const visible = lines.map((line) => Array.isArray(line) && line.length > 1
        && (line[0].template === '⚠️' || line[0].template === '✅') ? line.slice(1) : line);
    const english = joinLines(say(visible, literal));
    const said = isEnglish() ? null : say(visible, lineClause);
    const shown = !said || said.some((line) => typeof line !== 'string' && line.includes(null)) ? english : joinLines(said);
    return { phrase: shown, line: shown };
}

/** Passive, single-language projection over host_notice.py's parts, terms, lines and step. */
export function noticeWords(row) {
    const notice = row?.notice;
    if (hostWords(row) && notice?.lines !== undefined) {
        return noticeLinesWords(String(row.text ?? row.content ?? ''), notice.lines);
    }
    if (!hostWords(row) || !notice?.code || !(notice.parts?.length || notice.template || notice.line)) return null;
    const text = String(row.text ?? row.content ?? '');
    const clauses = notice.parts?.length ? notice.parts : notice.template ? [notice] : [];
    const english = clauses.length ? clauses.map(({ template, values = {} }) => fill(template, values)).join(' ') : text;
    const step = notice.step, stepText = notice.step_text || '', server = notice.line || '';
    // Some lifecycle projections carry only the assembled line. The alternative is a raw process error.
    if (!english && server) return { phrase: notice.phrase ?? server, line: server };
    const join = (phrase, next) => ({ phrase, line: [phrase, next].filter(Boolean).join(' ') });
    if (step && !stepText) {
        // A legacy step has no English source for a dictionary match. Keep the server's whole projection or
        // an English suffix we can actually separate, never join a translated phrase to guessed step text.
        if (!isEnglish() && server) return { phrase: notice.phrase ?? (server.startsWith(`${english} `) ? english : server), line: server };
        return join(english, server.startsWith(`${english} `) ? server.slice(english.length + 1) : '');
    }
    if (isEnglish()) return join(english, stepText);
    const parts = clauses.length ? clauses.map(noticeClause) : [text ? sentence(text) : ''];
    const next = stepText ? sentence(stepText, { code: `notice.step.${step}` }) : '';
    if (next !== null && parts.every(part => part !== null)) return join(parts.join(' '), next);
    if (!clauses.length && notice.phrase == null && server) return { phrase: server, line: server };
    return join(english, stepText);
}

// A notice's raw details open from its card line as plain text (`fullBody`), never in a toast.
export const noticeBody = (row) => (hostWords(row) && row.notice?.code && row.notice.details
    ? { fullBody: String(row.notice.details), bodyFormat: 'text' } : {});

// Authored narration outranks a stale host type, on both bubble and timeline paths.
export function hostRowDisplayText(row, shown = row.text ?? row.content ?? '') {
    if (!hostWords(row)) return shown;
    const line = noticeLine(row);
    if (line) return line;
    let text = String(row.text ?? row.content ?? '');
    // A progress envelope is not authored content. Remove it only together with
    // a recognized host opening; unknown and authored rows keep every character.
    if (row.is_progress === true && text.startsWith('💬 ') && prefixFor(text.slice('💬 '.length), row.system_type)) {
        text = text.slice('💬 '.length);
        if (String(shown).startsWith('💬 ')) shown = String(shown).slice('💬 '.length);
    }
    return hostNoticeDisplayText(text, row.system_type, shown);
}
