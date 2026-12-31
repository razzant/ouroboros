// Dashboard -> Storage: who removes or shrinks what a place holds, and how its last pass ended, as one plain line
// (server `removers`, ouroboros/storage_removers.py, read fresh on every answer). Unknown, unavailable and
// unsupported are said as such, never as zero or done.

import { fmt } from './i18n.js';
import { causeWords } from './storage_free.js';
import { formatBytes, isSize, number, plural, whenLabel } from './storage_format.js';

const JOB_WORDS = {
    runtime_retirement: 'Retirement',
    saved_states: 'Saved states for exact return',
    custody_trash: 'Deleting moved folders',
    record_compression: 'Compression',
    drive_settlement: 'Work folder settlement',
    copy_retirement: 'Worktree retirement',
    review_checkout_prune: 'Review copy retirement',
    session_scratch_release: 'Scratch release',
    engine_runtime_prune: 'Engine program copies',
    body_git: 'Git upkeep',
    call_records: 'Compression',
};
const JOB_STATES = {
    done: '{job}: done',
    pending: '{job}: in progress',
    running: '{job}: running',
    failed: '{job}: failed',
    never: '{job}: not run yet',
    unsupported: '{job}: not supported on this system',
    unavailable: '{job}: unknown, its record could not be read',
};

function engineLine(fact, now) {
    const head = fmt('Removed by engine retention');
    if (fact.state === 'none') return `${head} · ${fmt('no pass yet')}`;
    if (fact.state === 'unsupported') return `${head} · ${fmt('last pass unknown: this engine does not report it')}`;
    if (!['completed', 'held', 'truncated', 'failed'].includes(fact.state)) return `${head} · ${fmt('last pass unknown: the engine is not answering')}`;
    const when = whenLabel(fact.at, now);
    // The state says how the pass ended; a hold is said even when it held no folder (a namespace or an anchor set).
    const parts = [head, fact.state === 'failed' ? fmt('last pass {when} failed', { when })
        : fact.state === 'truncated' ? fmt('last pass {when} stopped early', { when })
            : fact.state === 'held' && !(fact.held > 0) ? fmt('last pass {when} held', { when }) : fmt('last pass {when}', { when })];
    if (isSize(fact.freed_bytes)) parts.push(fmt('{size} freed', { size: formatBytes(fact.freed_bytes) }));
    if (fact.held > 0) {
        parts.push(fact.held_since ? fmt('holding {n} folders since {when}', { n: number(fact.held), when: whenLabel(fact.held_since, now) })
            : fmt('holding {n} folders', { n: number(fact.held) }));
    }
    if (fact.errors > 0) parts.push(plural(fact.errors, '{n} error', '{count} errors'));
    return parts.join(' · ');
}

const COMPRESSIONS = new Set(['record_compression', 'call_records']);

/** This place's own compression plane (task evidence, reviewer seat homes, closed log segments, the calls of finished
 *  tasks), never one total under two places: what it compressed, what that saved where reported, and an unfinished
 *  pass said as such. */
function compressionLine(fact, job) {
    const files = fact.id === 'call_records' ? plural(fact.compressed, '{n} finished task compressed', '{count} finished tasks compressed')
        : plural(fact.compressed, '{n} file compressed', '{count} files compressed');
    const line = isSize(fact.saved_bytes) ? fmt('{job}: {files}, {size} saved', { job, files, size: formatBytes(fact.saved_bytes) })
        : fmt('{job}: {files}', { job, files });
    return fact.state === 'pending' ? fmt('{line}, in progress', { line }) : line;
}

/** A retirer pass's holds in one phrase, in the one map's words: "holding 3 since …: 2 the task has a live owner,
 *  1 you asked to keep it"; a class without words is shown by its name. */
export function holdsPhrase(fact, now) {
    const holds = Array.isArray(fact.holds) ? fact.holds.filter((hold) => hold && hold.count > 0) : [];
    // A hold whose count is unknown (`null`: what it keeps was never listed) is said by its reason alone, never a number.
    const unknown = Array.isArray(fact.holds) ? fact.holds.filter((hold) => hold && hold.class && hold.count === null) : [];
    const held = holds.length ? holds.reduce((sum, hold) => sum + hold.count, 0) : (fact.held > 0 ? fact.held : 0);
    const said = (hold) => (causeWords(hold.class) ? fmt(causeWords(hold.class)) : String(hold.class || '').replace(/_/g, ' '));
    // Neither age nor another "not found" ends this hold. What may be done about it is judged by its age, so its date is said.
    const words = (hold) => (hold.class === 'run_fate_unknown' && hold.since
        ? fmt('{reason} (the oldest from {when})', { reason: said(hold), when: whenLabel(hold.since, now) }) : said(hold));
    const parts = unknown.map((hold) => (hold.since ? fmt('held since {when}: {reason}', { when: whenLabel(hold.since, now), reason: words(hold) })
        : fmt('held: {reason}', { reason: words(hold) })));
    if (held > 0) {
        const head = fact.held_since ? fmt('holding {n} since {when}', { n: number(held), when: whenLabel(fact.held_since, now) })
            : fmt('holding {n}', { n: number(held) });
        parts.unshift(holds.length ? `${head}: ${holds.map((hold) => `${number(hold.count)} ${words(hold)}`).join(', ')}` : head);
    }
    return parts.join(' · ');
}

function jobPhrase(fact, now) {
    const job = fmt(JOB_WORDS[fact.id] || String(fact.id));
    if (fact.last_error) {
        return fmt('{job}: stopped by an error ({error}, {when})', { job, error: fact.last_error.class, when: whenLabel(fact.last_error.at, now) });
    }
    const errors = fact.errors > 0 ? plural(fact.errors, '{n} error', '{count} errors') : '';
    const compressing = COMPRESSIONS.has(fact.id) && fact.state !== 'unsupported' && fact.compressed > 0;
    if (Array.isArray(fact.holds) || isSize(fact.released)) {  // a pass's report: what it released, what it holds and why
        // A count only from a pass that keeps one: a job that holds without counting what it released says none, never 0.
        // An unfinished compression pass that has compressed nothing in this place yet is still said as in progress.
        const head = compressing ? compressionLine(fact, job)
            : COMPRESSIONS.has(fact.id) && fact.state === 'pending' ? fmt(JOB_STATES.pending, { job })
                : fact.at ? fmt('{job}: last change {when}', { job, when: whenLabel(fact.at, now) }) : job;
        const parts = [head,
            isSize(fact.released) ? plural(fact.released, '{n} released', '{count} released') : '',
            holdsPhrase(fact, now), errors];
        return parts.filter(Boolean).join(' · ');
    }
    if (compressing) return compressionLine(fact, job);
    const status = fmt(JOB_STATES[fact.state] || '{job}: {state}', { job, state: String(fact.state || '') });
    return fact.id === 'runtime_retirement' && fact.state === 'pending' && errors ? `${status} · ${errors}` : status;
}

/** One place's removers as one line ('' when nothing removes it). */
export function removerLine(removers, now = new Date()) {
    const facts = Array.isArray(removers) ? removers.filter((fact) => fact && fact.id) : [];
    return facts.map((fact) => (fact.id === 'engine' ? engineLine(fact, now) : jobPhrase(fact, now))).join(' · ');
}
