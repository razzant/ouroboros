/**
 * A direct reply's repeat on Standard (docs/DESIGN.md "A work's model on its card"; standard_retry.js). A turn whose card
 * is not on screen has no facts row, so its reply says the repeat as a quiet note before its time. While the work's card
 * is on screen saying the same fact for that attempt the card says it and the note stands down: the fact is said once,
 * and follows the card as its mark or its place moves.
 *
 * A reply says it when its own row states it, or when the host said it of the very attempt that reply names: by the Done
 * that folded a fact heard while the attempt ran, or by a late outcome of an attempt that had ended. Both are the same
 * strict `true` of one task and one attempt (an ordinal of 0 is one); nothing is read from a reply's words, its time or
 * the absence of another reply, so a reply that names no attempt takes no later proof, and a proof never reaches the
 * reply of a neighbouring attempt. The same proof reaches the work's card when that card shows that very attempt, whatever
 * ordering refused the frame as a revision of the ending: it adds the mark and moves nothing else (settled_card.js).
 */
import { escapeHtmlText as escapeHtml } from './utils.js';
import { addAttemptRetry, attemptOf } from './settled_card.js';
import { isPortal } from './work_portal.js';
import { lateRetryAttempt, retriedOnStandardWords, saysStandardRetry, standardRetryStands } from './standard_retry.js';

const NOTE = 'msg-retried';
const LATE = new Set(['task_outcome_updated', 'review_late_result']);
const UNMATCHED = 32;

// A row states the repeat of its own attempt: on itself, or on the current outcome the history read joins to it when that
// outcome is the same task's and the same attempt's (a late revision of another is not this reply's).
const rowSays = (row) => saysStandardRetry(row?.model_execution) || (saysStandardRetry(row?.current_outcome?.model_execution)
    && Boolean(row.task_id) && row.current_outcome.task_id === row.task_id
    && attemptOf(row) !== undefined && attemptOf(row) === attemptOf(row.current_outcome));

// The attempt a log frame of the host says the repeat of, or null. A Done names its physical owner (`attemptOf`); a late
// outcome proves its own task's attempt or nothing (standard_retry.js).
function saidAttempt(evt) {
    const type = evt?.type || evt?.event;
    if (type === 'task_done') return saysStandardRetry(evt.model_execution) ? attemptOf(evt) ?? null : null;
    return LATE.has(type) ? lateRetryAttempt(evt) : null;
}

/**
 * `cards`: the room's work cards by task, `cardShown(card)`: whether one is on screen, `feed`: the column of its rows,
 * `onDomWrite`: the room's stable-viewport seam, which a log frame's own write goes through. One instance lives and ends with
 * one room's text bubbles (chat.js destroy), so what it waits for is cleared with them; no reset exists or is needed.
 * Answers what the text bubbles (chat_text_bubble.js) draw and keep: `html` for a bubble being built, `sync` for one
 * already built, `follow` for every reply of a task when its card's mark or place moved, `heard` for a log frame of the room.
 */
export function createRetryNotes({ cards = new Map(), cardShown = () => true, feed = null, onDomWrite = (write) => write() } = {}) {
    // Whether the work's card is on screen saying the repeat for that attempt (null: any); a portal says nothing of its own.
    const cardSays = (taskId, attempt) => {
        const card = cards.get(taskId);
        return Boolean(card) && !isPortal(card) && cardShown(card) && standardRetryStands(card, attempt);
    };
    // The one place a reply's proof lives is the reply: it names its attempt as its row does (`data-task-attempt`, an exact
    // ordinal; a row with none leaves it unset) and is stamped `data-standard-retry` once its row, or the host of that very
    // attempt, said the repeat. Neither is ever taken back, and a reply that leaves the page takes its proof with it. What the
    // host said before any reply of that attempt was mounted waits in `unmatched`, once per task and attempt, until that reply
    // is drawn; past the one bound the oldest goes (the reply's own row says it again), so a proof whose reply never comes holds
    // nothing for the room's life. `marked`: whether this room stamped any reply yet; until then a card that moves has none to follow.
    const unmatched = new Set();
    let marked = false;
    const waitKey = (taskId, attempt) => `${attempt}\u0000${taskId}`;
    const hold = (taskId, attempt) => {
        const key = waitKey(taskId, attempt);
        unmatched.delete(key);
        unmatched.add(key);
        if (unmatched.size > UNMATCHED) unmatched.delete(unmatched.values().next().value);
    };
    const attemptOfNode = (node) => (node.dataset.taskAttempt === undefined ? null : Number(node.dataset.taskAttempt));
    const isReply = (role, isProgress) => role === 'assistant' && !isProgress;
    const proven = (node) => node.dataset.standardRetry !== undefined;
    const stands = (node) => proven(node) && !cardSays(node.dataset.taskId || '', attemptOfNode(node));
    const mark = (node) => { node.dataset.standardRetry = '1'; marked = true; };
    const stamp = (node, row) => {
        const attempt = attemptOf(row);
        if (attempt !== undefined && node.dataset.taskAttempt === undefined) node.dataset.taskAttempt = String(attempt);
        const waited = !node.dataset.systemType && unmatched.delete(waitKey(node.dataset.taskId || '', attemptOfNode(node)));
        if (rowSays(row) || waited) mark(node);
    };
    // The replies of one task, addressed by its id: a card that moves reads its own task's rows and no other.
    const repliesOf = (taskId) => [...(feed?.querySelectorAll(
        `.chat-bubble.assistant[data-task-id="${taskId.replace(/["\\]/g, '\\$&')}"]`) || [])]
        .filter((node) => !node.classList.contains('progress'));
    function show(node, on) {
        const note = node.querySelector(`.${NOTE}`);
        if (Boolean(note) === on) return false;
        if (note) { note.remove(); return true; }
        const added = (node.ownerDocument || document).createElement('div');
        added.className = NOTE;
        added.textContent = retriedOnStandardWords();
        const time = node.querySelector('.msg-time');
        if (time) time.before(added);
        else node.append(added);
        return true;
    }
    /** The card of `taskId` moved, or the host said a repeat of it: each reply of it that proves one says it exactly when no card does. */
    function follow(taskId) {
        if (!marked) return false;
        let changed = false;
        for (const node of repliesOf(taskId).filter(proven)) changed = show(node, stands(node)) || changed;
        return changed;
    }
    return {
        /** The note's markup for a bubble being built (its words are drawn with it), '' when it says none. */
        html(bubble, role, isProgress, opts) {
            if (!isReply(role, isProgress)) return '';
            stamp(bubble, opts.reply);
            return stands(bubble) ? `<div class="${NOTE}">${escapeHtml(retriedOnStandardWords())}</div>` : '';
        },
        /** What a row says of its attempt and of the repeat, read onto a bubble already built; a row that says none takes nothing back. */
        sync(node, role, isProgress, opts) {
            if (!node || !isReply(role, isProgress)) return false;
            stamp(node, opts.reply);
            return proven(node) ? show(node, stands(node)) : false;
        },
        follow,
        /**
         * A log frame of the room: a Done or a late outcome that says the repeat of one attempt reaches that attempt's card (a
         * portal says nothing of its own) and every mounted reply that names it; with none yet mounted it waits for its reply.
         * Both paint in the room's one stable-viewport write, and a frame with nothing new to paint makes none.
         */
        heard(evt) {
            const attempt = saidAttempt(evt), taskId = String(evt?.task_id || '');
            if (attempt === null || !taskId) return false;
            const card = cards.get(taskId);
            const owed = Boolean(card) && !isPortal(card) && card.cardAttempt === attempt && !standardRetryStands(card, attempt);
            const mounted = repliesOf(taskId).filter((node) => attemptOfNode(node) === attempt && !node.dataset.systemType);
            if (!mounted.length) hold(taskId, attempt);
            const fresh = mounted.filter((node) => !proven(node));
            if (!owed && !fresh.length) return false;
            return onDomWrite(() => {
                if (owed) addAttemptRetry(card, attempt);
                fresh.forEach(mark);
                return follow(taskId) || owed;
            });
        },
    };
}
