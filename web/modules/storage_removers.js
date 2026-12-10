// Dashboard -> Storage: who removes or shrinks what a place holds, and how its last pass ended, as one plain line
// (server `removers`, ouroboros/storage_removers.py, read fresh on every answer). Unknown, unavailable, unsupported
// and unconfirmed are said as such, never as zero or done.

import { fmt } from './i18n.js';
import { holdsPhrase } from './storage_free.js';
import { formatBytes, isSize, number, plural, whenLabel } from './storage_format.js';

const JOB_WORDS = {
    runtime_retirement: 'Retirement',
    saved_states: 'Saved states for exact return',
    custody_trash: 'Deleting moved folders',
    evidence_packing: 'Evidence packing',
    record_compression: 'Compression',
    drive_settlement: 'Work folder settlement',
    copy_retirement: 'Worktree retirement',
    review_checkout_prune: 'Review copy retirement',
    session_scratch_release: 'Scratch release',
    engine_runtime_prune: 'Engine program copies',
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
// What an archiver pass that is not running waits for (`index_retry`: what its last pass was held by).
const PACKING_WAITS = {
    continue: '{job}: waiting to continue',
    space: '{job}: waiting for disk space',
    lock: '{job}: waiting for the archive index',
    space_and_lock: '{job}: waiting for disk space and the archive index',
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

/** This place's own compression plane (task evidence, reviewer seat homes, closed log segments), never one total
 *  under two places: what it compressed, what that saved where reported, and an unfinished pass said as such. */
function compressionLine(fact, job) {
    const files = plural(fact.compressed, '{n} file compressed', '{count} files compressed');
    const line = isSize(fact.saved_bytes) ? fmt('{job}: {files}, {size} saved', { job, files, size: formatBytes(fact.saved_bytes) })
        : fmt('{job}: {files}', { job, files });
    return fact.state === 'pending' ? fmt('{line}, in progress', { line }) : line;
}

/** The archiver's own words for a state, '' for the shared ones. A process the server looked at says when it looked,
 *  so a page left open never claims more than that look; an earlier run's error does not speak over it. A pass that is
 *  not running says what its unfinished work waits for; one that finished stays done and says what it left. */
function packingPhrase(fact, job, now) {
    const when = whenLabel(fact.observed_at, now);
    if (fact.state === 'running') return fmt('{job}: running, seen {when}', { job, when });
    if (fact.state === 'unconfirmed') return fmt('{job}: could not tell if it is running, looked {when}', { job, when });
    if (fact.last_error) return '';
    const n = fact.waiting > 0 ? number(fact.waiting) : '';
    if (fact.state === 'done') return n && fmt('{job}: pass finished, {n} still pending', { job, n });
    if (fact.state !== 'pending') return '';
    const line = fmt(PACKING_WAITS[fact.index_retry] || PACKING_WAITS.continue, { job });
    return n ? fmt('{line}, {n} left', { line, n }) : line;
}

function jobPhrase(fact, now) {
    const job = fmt(JOB_WORDS[fact.id] || String(fact.id));
    const packing = fact.id === 'evidence_packing' ? packingPhrase(fact, job, now) : '';
    if (packing) return packing;
    if (fact.last_error) {
        return fmt('{job}: stopped by an error ({error}, {when})', { job, error: fact.last_error.class, when: whenLabel(fact.last_error.at, now) });
    }
    const compressing = fact.id === 'record_compression' && fact.state !== 'unsupported' && fact.compressed > 0;
    if (Array.isArray(fact.holds) || isSize(fact.released)) {  // a pass's report: what it released, what it holds and why
        // A count only from a pass that keeps one: a job that holds without counting what it released says none, never 0.
        // An unfinished compression pass that has compressed nothing in this place yet is still said as in progress.
        const head = compressing ? compressionLine(fact, job)
            : fact.id === 'record_compression' && fact.state === 'pending' ? fmt(JOB_STATES.pending, { job })
                : fact.at ? fmt('{job}: last change {when}', { job, when: whenLabel(fact.at, now) }) : job;
        const parts = [head,
            isSize(fact.released) ? plural(fact.released, '{n} released', '{count} released') : '',
            holdsPhrase(fact, now), fact.errors > 0 ? plural(fact.errors, '{n} error', '{count} errors') : ''];
        return parts.filter(Boolean).join(' · ');
    }
    if (compressing) return compressionLine(fact, job);
    return fmt(JOB_STATES[fact.state] || '{job}: {state}', { job, state: String(fact.state || '') });
}

/** One place's removers as one line ('' when nothing removes it). */
export function removerLine(removers, now = new Date()) {
    const facts = Array.isArray(removers) ? removers.filter((fact) => fact && fact.id) : [];
    return facts.map((fact) => (fact.id === 'engine' ? engineLine(fact, now) : jobPhrase(fact, now))).join(' · ');
}

/** Whether a line says a process the server saw running: that look ages, so a page on screen reads again. */
export const removersRunning = (removers) => Object.values(removers || {}).flat()
    .some((fact) => fact?.state === 'running' && Boolean(fact.observed_at));
