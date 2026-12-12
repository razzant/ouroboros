/**
 * A work's proven repeat on Standard (docs/DESIGN.md "A work's model on its card"): the host repeated a call of the work at
 * ordinary speed after the provider settled a typed refusal of the requested tier. The server says it as strict `true`: a
 * live work's `processing.standard_retry` or a child's member state, and `model_execution.standard_retry` on a terminal
 * frame, a late outcome, a direct reply and a Place history row. It is never read here from what was asked, sent or served,
 * or from a price.
 *
 * It is one fact of one physical attempt of one work, named by that attempt's own `task_attempt` (0 is one; a census row's
 * ordinal is the queue's and is not it). Once said it stands on that card for that attempt: a body of the same attempt that
 * does not repeat it retracts nothing, an older statement of the attempt adds it without moving the ending, and a later
 * attempt or another card inherits nothing, whether or not its start was seen. It changes no phase, no control and whether
 * the card is shown.
 */
import { tr } from './i18n.js';

/** The mark's words: the card's facts row, a direct reply and a Place history row say exactly these. */
export const retriedOnStandardWords = () => tr('model.retried_standard', 'Retried on Standard');

/** Whether a published fact (`processing`, a member state or `model_execution`) says the repeat: strictly `true`, nothing else. */
export const saysStandardRetry = (fact) => fact?.standard_retry === true;

/** A `model_execution` that adds only the repeat: it names no model and no receipt, so it replaces none. A full carrier is
 *  authoritative for its attempt, a missing `processing` in it included. */
export const addsOnlyRetry = (execution) => Object.keys(execution || {}).every((key) => key === 'standard_retry');

const attemptNumber = (value) => (Number.isSafeInteger(value) && value >= 0 ? value : null);

/**
 * The physical attempt a late outcome proves the repeat of for its own task, or null: strict `true` on its
 * `current_outcome`, which is the same task's and numbers its attempt. A `task_outcome_updated` numbers itself too and the
 * two must be one; only a legacy `review_late_result` is known to carry the ordinal on its outcome alone, and one it does
 * carry on top must agree. None is ever guessed.
 */
export function lateRetryAttempt(evt) {
    const outcome = evt?.current_outcome, attempt = attemptNumber(outcome?.task_attempt);
    if (attempt === null || !evt.task_id || outcome.task_id !== evt.task_id || !saysStandardRetry(outcome.model_execution)) return null;
    return evt.task_attempt === attempt || ((evt.type || evt.event) === 'review_late_result' && evt.task_attempt == null) ? attempt : null;
}

/** A late frame's outcome as a card may read it: a repeat it does not prove (lateRetryAttempt) is left out, the rest stays.
 *  An outcome joined to any other row is that row's and is returned as it is. */
export function attestedOutcome(evt) {
    const outcome = evt.current_outcome, type = evt.type || evt.event;
    if ((type !== 'task_outcome_updated' && type !== 'review_late_result')
            || !saysStandardRetry(outcome?.model_execution) || lateRetryAttempt(evt) !== null) return outcome;
    const { standard_retry: _unproven, ...execution } = outcome.model_execution;
    return { ...outcome, model_execution: Object.keys(execution).length ? execution : undefined };
}

/**
 * Holds the repeat on `record` for `attempt` (the card's own attempt when the frame names none). Returns whether the
 * card's reading changed. A word of an older attempt than the card knows, or than the one held, is ignored; a newer
 * attempt replaces the held one.
 */
export function noteStandardRetry(record, attempt = null) {
    if (!record) return false;
    const shown = attemptNumber(record.cardAttempt), at = attemptNumber(attempt) ?? shown;
    if (at !== null && shown !== null && at < shown) return false;  // the card has moved past that attempt: its word is no one's now
    const held = record.standardRetry;
    if (held) {
        if (at !== null && held.attempt !== null && at < held.attempt) return false;
        if (at === null || held.attempt === null || at === held.attempt) {
            if (held.attempt !== null || at === null) return false;
            held.attempt = at;  // learned which attempt it was
            return true;
        }
    }
    record.standardRetry = { attempt: at };
    return true;
}

/** Binds a repeat held before the card knew its attempt to the first one it selects (settled_card.js selectCardAttempt). */
export function bindStandardRetry(record, attempt) {
    if (record?.standardRetry && record.standardRetry.attempt === null) record.standardRetry.attempt = attemptNumber(attempt);
}

/**
 * Whether the mark stands on the card now: it was said for the attempt the card shows (or for one not yet told apart).
 * `attempt` asks it of one attempt's reply: a card showing another attempt does not say that one's, and neither does a
 * card whose fact was said for another attempt, whether or not it has told its own attempt apart yet.
 */
export function standardRetryStands(record, attempt = null) {
    const held = record?.standardRetry;
    if (!held) return false;
    const shown = attemptNumber(record.cardAttempt), asked = attemptNumber(attempt);
    if (asked !== null && held.attempt !== null && held.attempt !== asked) return false;
    return (held.attempt === null || shown === null || held.attempt === shown) && (asked === null || shown === null || asked === shown);
}

/**
 * What one state body publishes of one work, a root's `processing` or a child's member state: it names its own physical
 * attempt (0 included) and says the repeat as strict `true`. That is noted for that attempt; a body that names a newer
 * attempt than the held mark's without saying it retires the mark (the new attempt inherits nothing, its start seen or not);
 * a body of the same or an older attempt withdraws nothing. Returns whether the card's reading changed.
 */
export function syncStandardRetry(record, live) {
    if (saysStandardRetry(live)) return noteStandardRetry(record, live.task_attempt);
    const attempt = attemptNumber(live?.task_attempt), held = record?.standardRetry;
    if (!held || attempt === null || held.attempt === null || attempt <= held.attempt) return false;
    record.standardRetry = null;
    return true;
}

/**
 * A card's newest `model_execution` of `attempt` (the card's own when none is named). A full carrier replaces what the card
 * held, the absence of a receipt in it included; a body that adds only the repeat (a late outcome's sparse update) leaves
 * the model and receipt as they were and attaches the mark alone; a retained ending (`keep`) replaces none the card already
 * holds. Returns whether the card's reading changed; the mark repaints the card's line and the replies that follow it
 * (`record.paintMeta`).
 */
export function takeExecution(record, execution, attempt = null, keep = false) {
    if (!record || !execution || typeof execution !== 'object') return false;
    const marked = saysStandardRetry(execution) && noteStandardRetry(record, attempt);
    if (marked) record.paintMeta?.();
    if (addsOnlyRetry(execution) || (keep && record.modelExecution)) return marked;
    record.modelExecution = execution;
    return true;
}

// Whether a root work's own card shows the mark, stated on the card for a view that stands in its place (display only):
// `data-standard-retry` while it does, and one bubbling `ouro:work-standard-retry` when that answer changes.
export function signalStandardRetry(record, stands) {
    const root = record.root;
    if (!root?.dataset || (root.dataset.standardRetry === '1') === stands) return;
    if (stands) root.dataset.standardRetry = '1';
    else delete root.dataset.standardRetry;
    const Event = root.ownerDocument?.defaultView?.Event;
    if (Event) root.dispatchEvent?.(new Event('ouro:work-standard-retry', { bubbles: true }));
}
