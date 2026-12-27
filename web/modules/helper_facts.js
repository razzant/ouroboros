/**
 * How long a helper has worked, its tokens and its price, as the head of its own card says them: `36 min`, `1.2M tokens`, `$4.10`.
 *
 * At work they come from the state body (`works[].members.states`: `started_at`, `usage`), after its end from its stored result.
 * They are the helper's own: a lead's card counts its helpers in its price elsewhere (`record.costMeta`), never here. What
 * nobody stated is left out, never said as 0. No timer: the time is written when the card is painted.
 * `record.helperRun` holds the last body's facts, `record.helperEnd` the result's, each with its attempt.
 */
import { elapsedWords } from './activity_clock.js';
import { taskCostProjection } from './chat_activity.js';
import { attemptOf, compatibleAttempt, selectedChildAttempt } from './chat_row_placement.js';
import { compactTokens } from './cost_period.js';
import { fmt } from './i18n.js';
import { isTerminalTaskDetail } from './log_events.js';
import { accountedUpperBound } from './utils.js';

const count = (value) => (Number.isSafeInteger(value) && value > 0 ? value : null);
const epoch = (value) => (typeof value === 'string' ? Date.parse(value) / 1000 : value) || null;
// Words without an amount (`Cost pending`, `Cost unknown`) stay in the card's Details.
const amount = (payload) => taskCostProjection(payload)?.meta.find((words) => /\d/.test(words)) || '';

/** A state body's word on a helper at work. A body that does not confirm it stops the clock at the last one that did. */
export function noteRun(record, member, now = Date.now() / 1000) {
    if (member?.confirmed !== true) { if (record.helperRun) record.helperRun.live = false; return; }
    record.helperRun = { attempt: member.task_attempt ?? member.queue_attempt, began: epoch(member.started_at), live: true, heard: now,
        tokens: count(member.usage?.total_tokens), price: amount({ cost_presentation: member.usage?.cost_presentation }) };
}

/** A helper's stored result, once it has ended. A lead's names no carrier for its own spending, only a settled amount.
 *  Returns whether it brought anything. */
export function noteEnd(record, detail) {
    if (!record?.isSubagent || !isTerminalTaskDetail(detail)) return false;
    const { prompt_tokens: input, completion_tokens: output, cost_presentation: carrier } = detail, own = accountedUpperBound(detail);
    const seconds = epoch(detail.terminal_time?.occurred_at) - epoch(detail.started_at);
    record.helperEnd = { attempt: attemptOf(detail, true), seconds: epoch(detail.started_at) && seconds >= 0 ? seconds : null,
        tokens: [input, output].every((value) => Number.isSafeInteger(value) && value >= 0) ? count(input + output) : null,
        price: carrier?.scope === 'own' ? amount(detail)
            : detail.cost_final === true && own !== null && !detail.unknown_unmetered ? amount({ accounted_upper_bound_usd: own, cost_final: true }) : '' };
    return true;
}

/** The parts that are known, in their order, each a line of words of its own; [] when none is. */
export function runWords(record, now = Date.now() / 1000) {
    const attempt = selectedChildAttempt(record), ofNow = (facts) => (facts && compatibleAttempt(facts.attempt, attempt < 0 ? null : attempt) ? facts : null);
    const run = ofNow(record.helperRun), end = record.finished ? ofNow(record.helperEnd) : null;
    const lived = run?.began ? Math.max(0, (run.live && !record.finished ? now : run.heard) - run.began) : null;
    const seconds = record.finished ? record.durationSec ?? end?.seconds ?? lived : lived;
    const tokens = end?.tokens ?? run?.tokens;
    return [elapsedWords(seconds), tokens ? fmt('{count} tokens', { count: compactTokens(tokens) }) : '', end?.price || run?.price || ''].filter(Boolean);
}
