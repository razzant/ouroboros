/**
 * A helper's own line: the last words it said, then what its ending says. Its narration, the messages of the Claude Code or
 * Codex session it watches, the state's saved line and a history page's carrier all bring words here, in any order and more
 * than once; the newest by their own time stand. Its card and its row on the subagent map read the one line, so they say
 * the same live, after a reload and after a reconnect.
 *
 * `record.collapsedActivity` holds the words and `record.helperWords` whose they are: when they were said (`at`, microseconds)
 * and in which attempt (null until the card knows one); `dated`, that only their time tells their attempt (a saved line
 * names none); `ending`, that its ending said them, so nothing said before or after it takes their place; `answer`, that
 * they are its report; `message` and `before`, the draft of its executor's they are a part of and the line it took, which
 * comes back if the draft is withdrawn. `record.wordsSince` is when the attempt at work began, as the state dates it.
 */
import { boundActivityPreview, observedCauseOf, renderCollapsedActivity } from './chat_activity.js';
import { placedAttempt } from './chat_row_placement.js';
import { newestMessage } from './delegated_activity.js';
import { isoMicros } from './utils.js';

// A helper that is done has a report, and the last thing it said at work may be the opposite of it.
const isDone = (phase) => phase === 'done' || phase === 'warn';

// The newest attempt the card knows, by its own facts or by the queue's word on it (task_phase_chip.js); null: none yet.
function attemptNow({ cardAttempt, childAttempt }) {
    const newest = Math.max(cardAttempt ?? -1, childAttempt ?? -1);
    return newest < 0 ? null : newest;
}

function put(record, words, lead, held, at = '') {
    const changed = (record.collapsedActivity || '') !== words || (record.collapsedActivityLead || '') !== lead;
    Object.assign(record, { collapsedActivity: words, collapsedActivityLead: lead, helperWords: held });
    // The card's clock says when its words were said, whoever brought them.
    if (at && !(isoMicros(record.latestActivityRaw) >= held.at)) record.latestActivityRaw = at;
    // Beside Finalizing… the line says why the work ended, where that is known.
    if (changed) renderCollapsedActivity(record, observedCauseOf(record) || words);
    return changed;
}

/** Offers a helper's line the words `text` said at `at` (an ISO instant) in `attempt`; `saved`, they are a stored last line,
 *  which names no attempt of its own and is the very line a frame of the same time already told. Refused: no words, words
 *  older than those that stand, an earlier attempt's, and any on a finished card that is done or has its cause. `message`,
 *  they are a part of that draft (`newestMessage`). Returns whether the line changed. */
export function offerWords(record, { text = '', at = '', attempt, saved = false, message } = {}) {
    if (!record?.isSubagent || !text) return false;
    const now = attemptNow(record), stamp = isoMicros(at), time = Number.isFinite(stamp) ? stamp : -Infinity;
    const held = record.collapsedActivity ? record.helperWords : null, dated = saved || attempt === undefined;
    if (record.finished && (held?.ending || isDone(record.phaseEl?.dataset.phase) || record.childFailure?.attempt >= (now ?? -1))) return false;
    if (now !== null && attempt < now || dated && time < record.wordsSince) return false;
    if (held && (time < held.at || saved && time === held.at)) return false;
    const words = boundActivityPreview(text), before = held?.message === message ? held?.before : [record.collapsedActivity || '', held];
    return Boolean(words) && put(record, words, '', { at: time, attempt: attempt ?? now, dated, ...(message && { message, before }) }, at);
}

/** The card goes on as another attempt, or learns when its attempt began: what an earlier one said, or reported, leaves the
 *  line, and its time the clock, which would hide when this one started. Returns whether it did. */
export function settleWords(record) {
    const held = record?.isSubagent && record.collapsedActivity ? record.helperWords : null, now = attemptNow(record);
    if (!held) return false;
    // Said before the card was told of any attempt: its first one's. A report that names none is of the attempt its row is
    // placed under, and of none known until then: it can be the next one's, whose start was never heard.
    held.attempt ??= held.answer ? placedAttempt(record.answerRow) : now;
    if (!(now !== null && held.attempt < now || held.dated && held.at < record.wordsSince)) return false;
    if (isoMicros(record.latestActivityRaw) === held.at) record.latestActivityRaw = record.latestActivityTs = '';
    return put(record, '', '', null);
}

/** A helper's frame that ends nothing: its own narration speaks at once, a record of its executor's session, which is no voice
 *  of the helper's, once the card has joined it to the others (`executorWords`); a host's note says no word. A card that has
 *  ended keeps what its ending said, whatever attempt the frame is of, until another ending takes the card. Returns whether
 *  the line changed. */
export function hearHelper(record, summary, at) {
    const left = !record.finished && settleWords(record);
    if (summary.activity) record.executorSpoke = true;
    return summary.human !== false
        && offerWords(record, { text: summary.activityPreview ?? summary.body, at, attempt: summary.attempt }) || left;
}

/** The newest message of the session a helper watches, once its records on this card are read together: a range read again
 *  or a draft told whole is no newer word, and a draft withdrawn gives the line back (delegated_activity.js). Returns
 *  whether the line changed. */
export function executorWords(record) {
    if (!record.executorSpoke) return false;
    record.executorSpoke = false;
    const { withdrawn, ...said } = newestMessage(record);
    let left = false;
    while (withdrawn.has(record.helperWords?.message)) {
        const [words, held] = record.helperWords.before;
        left = put(record, words, '', held) || left;
    }
    return offerWords(record, said) || left;
}

/** What a state body says of a live helper: when its attempt began and its newest saved line (`gateway/work_status.py`).
 *  Returns whether its card says anything new. */
export function memberWords(record, member) {
    const attempt = member.task_attempt ?? member.queue_attempt, began = Number(member.started_at) * 1e6;
    const clock = record.latestActivityRaw;
    if (began > (record.wordsSince ?? 0)) record.wordsSince = began;
    const left = settleWords(record);
    const said = offerWords(record, { text: member.last_line, at: member.last_line_at, attempt, saved: true });
    return left || said || record.latestActivityRaw !== clock;
}

/** What a helper's ending says has the line from then on: its report to its parent, or why it stopped, in the host's words
 *  too. An ending that says neither leaves its last words there, unless it is done or another attempt's ending had the line
 *  (`clearsChildPreview`, chat_row_placement.js). */
export function endWords(record, summary, at) {
    const words = boundActivityPreview(summary.activityPreview ?? (summary.human === false ? '' : summary.body));
    record.standingCause = '';
    if (!words) {
        const leaves = record.helperWords?.ending ? summary.clearsChildPreview : isDone(summary.phase);
        return leaves ? put(record, '', '', null) : settleWords(record);
    }
    Object.assign(record, { causeHeld: false, terminalActivity: null });
    const answer = summary.dedupeKey === `subagent-result:${record.groupId}`, { attempt } = summary;
    return put(record, words, summary.activityLead || '', { ending: true, answer, at: isoMicros(at), dated: attempt == null,
        attempt: attempt ?? (answer ? null : attemptNow(record)) }, at);
}
