/**
 * How long a helper has worked, its tokens and its price, as the head of its own card says them: `36 min`, `1.2M tokens`, `$4.10`.
 *
 * One source speaks at a time: at work the state body (`works[].members.states`: `started_at`, `usage`), and once the stored
 * result has been read it alone, so what it leaves out is not shown. They are the helper's own: a lead's card counts its
 * helpers in its price elsewhere (`record.costMeta`), never here. What nobody stated is left out, never said as 0. No timer:
 * the time is written when the card is painted. `record.helperRun` holds the last body's facts, `record.helperEnd` the
 * result's, each with its attempt; `helperEnd.stale`, a bill came after it was read (settled_card.js reads it once more).
 */
import { elapsedWords } from './activity_clock.js';
import { costPresentationMeta, taskCostProjection } from './chat_activity.js';
import { attemptOf, compatibleAttempt, selectedChildAttempt } from './chat_row_placement.js';
import { compactTokens } from './cost_period.js';
import { fmt } from './i18n.js';
import { isTerminalTaskDetail } from './log_events.js';
import { accountedUpperBound } from './utils.js';

const count = (value) => (Number.isSafeInteger(value) && value > 0 ? value : null);
const epoch = (value) => (typeof value === 'string' ? Date.parse(value) / 1000 : value) || null;
// Words without an amount (`Cost pending`, `Cost unknown`) stay in the card's Details.
const amount = (meta) => meta?.find((words) => /\d/.test(words)) || '';

/** A state body's word on a helper at work. A body that does not confirm it, or none (an outage), stops the clock at the last
 *  one that did. */
export function noteRun(record, member, now = Date.now() / 1000) {
    if (member?.confirmed !== true) { if (record.helperRun) record.helperRun.live = false; return; }
    record.helperRun = { attempt: member.task_attempt ?? member.queue_attempt, began: epoch(member.started_at), live: true, heard: now,
        tokens: count(member.usage?.total_tokens), price: amount(costPresentationMeta(member.usage?.cost_presentation)) };
}

/** A helper's stored result, once it has ended. A lead's names no carrier for its own spending, only an amount, said once it is
 *  settled. Tokens stand beside a whole price alone: a call without a price or a session whose bill is still to come brings
 *  tokens of its own. Returns whether it brought anything. */
export function noteEnd(record, detail) {
    if (!record?.isSubagent || !isTerminalTaskDetail(detail)) return false;
    const { prompt_tokens: input, completion_tokens: output, cost_final, unknown_unmetered, non_final_rows } = detail;
    const own = detail.cost_presentation?.scope === 'own' ? detail.cost_presentation : null;
    const bill = taskCostProjection(own ? { cost_presentation: own, cost_final }
        : { accounted_upper_bound_usd: accountedUpperBound(detail), cost_final, unknown_unmetered, non_final_rows });
    const began = epoch(detail.started_at), seconds = epoch(detail.terminal_time?.occurred_at) - began;
    record.helperEnd = { attempt: attemptOf(detail, true), seconds: began && seconds >= 0 ? seconds : null,
        tokens: bill?.final && [input, output].every((value) => Number.isSafeInteger(value) && value >= 0) ? count(input + output) : null,
        price: own || bill?.final ? amount(bill?.meta) : '' };
    return true;
}

/** The parts that are known, in their order, each a line of words of its own; [] when none is. */
export function runWords(record, now = Date.now() / 1000) {
    const attempt = selectedChildAttempt(record), ofNow = (facts) => (facts && compatibleAttempt(facts.attempt, attempt < 0 ? null : attempt) ? facts : null);
    const run = ofNow(record.helperRun), lived = run?.began ? Math.max(0, (run.live && !record.finished ? now : run.heard) - run.began) : null;
    const { seconds, tokens, price } = record.finished && ofNow(record.helperEnd) || { ...run, seconds: lived };
    return [elapsedWords(record.finished ? record.durationSec ?? seconds : seconds),
        tokens ? fmt('{count} tokens', { count: compactTokens(tokens) }) : '', price].filter(Boolean);
}
