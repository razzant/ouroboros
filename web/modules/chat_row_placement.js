// Where a task-keyed chat row belongs, read from its declared facts the same way live
// and on replay (DESIGN "Unread"). A row's task_id names a task; by itself
// it says neither who speaks, nor whether the row stands alone, nor whether it ends that task.
import { cardRowSummary as summarizeCardRow, isNonTerminalMediaHistoryRow, positiveTaskTerminalFact } from './chat_activity.js';
import { normalizeLogTs, taskDoneIsTerminal } from './log_events.js';
import { blocksLiveCardRowReplacement, clearAnchoredCardRows, conflictsStoredIdentity, detachAnchoredCardRow, exactRowAnchor,
    historyNodeIsProtected, historyStamps, itemMatchesExactAnchor, mergeHistoricalTimelineItem, mountedLineAnchor, pendingRowKey,
    rowAddressStem, sortBySource } from './chat_history_replay.js';
import { captureLiveCardProjection, liveCardProjectionChanged, updateLiveTimelineItem } from './chat_render_batch.js';
import { serviceStopCardRow } from './task_checkpoints.js';
import { compareTimelineOrder, timelineTime } from './chat_timeline_order.js';
export { anchorCard } from './chat_timeline_order.js';

const taskKey = value => String(value || '').trim();
// Host placement: custody warns; settled reviews show results.
const CARD_ROW_PHASES = new Map([['timeline', 'warn'], ['reviews', 'result']]);

export function placedCardRow(msg) {
    // A refusal a work waits on (model_wait.js) is said whole by that work's card: where this room has the card, the
    // notice is a line of it; anywhere else (a Project work's portal in Main shows no lines) it stays the System line it is.
    const waiting = msg?.system_type === 'model_capability_notice' && taskKey(msg.about_work_task_id);
    if (waiting) return { placement: 'timeline', phase: CARD_ROW_PHASES.get('timeline'), taskId: waiting, opensCard: false, ownRoom: true };
    const taskId = taskKey(msg?.task_id);
    if (!taskId) return null;
    const system = msg.role === 'system' && msg.narration !== true && !msg.lifecycle && !msg.lifecycle_virtual
        && !msg.origin_projected && !msg.delegated_activity;
    if (system && msg.system_type === 'task_checkpoint') {
        const service = serviceStopCardRow(msg);
        return service ? { taskId, placement: 'timeline', opensCard: true, service } : null;
    }
    const placement = taskKey(msg.card_row), phase = CARD_ROW_PHASES.get(placement);
    return phase ? { placement, phase, taskId, opensCard: system && placement === 'timeline'
        && msg.is_progress === true && Boolean(taskKey(msg.card_row_id)) && msg.project_mirror !== true } : null;
}

// A task's own saved speech and independent System notes quote their own row. Lifecycle, folded evidence and
// retained projections may be drawn within the same card but carry no independently quotable line.
export function lineReplyFields(msg) {
    if (!(msg?.row_address || pendingRowKey(msg)) || msg.lifecycle || msg.lifecycle_virtual || msg.origin_projected
        || msg.delegated_activity || msg.system_type === 'subagent_terminal_notice' || msg.role === 'user'
        || (msg.role === 'system' && msg.narration === true)) return {};
    const system = msg.role === 'system';
    return { replyAddress: msg.row_address || '', replyRole: system ? 'system' : 'assistant',
        replyAuthorLabel: msg.reply_author_label || '', replyAuthorDefault: msg.reply_author_default === true,
        ...(system && { replyWords: String(msg.text ?? msg.content ?? '').trim().slice(0, 200) }),
        pendingRow: typeof msg.pending_row === 'string' ? msg.pending_row : '', storedHistoryId: msg.stored_history_id || msg.history_id || '' };
}

export function cardRowSummary(msg, phase, rawTs = '') {
    const system = msg?.role === 'system' && msg?.narration !== true
        && !msg?.lifecycle_virtual && !msg?.origin_projected;
    return { ...summarizeCardRow(msg, phase, rawTs), replyAddress: '', pendingRow: '',
        replyRole: system ? 'system' : (msg?.role && msg.role !== 'system' ? String(msg.role) : 'unauthored'),
        ...(system ? lineReplyFields(msg) : {}) };
}

export function mergePlacedCardRow(record, msg, { phase, service }, rawTs, { anchor = null, anchoredRecords = null } = {}) {
    const summary = service ? { ...service, receipt: false, ...lineReplyFields(msg) } : cardRowSummary(msg, phase, rawTs);
    const ts = normalizeLogTs(rawTs);
    // Replay keeps source/order/page identity.
    if (msg.history_id) return mergeHistoricalTimelineItem(record, summary, msg, ts, { anchor, anchoredRecords });
    const existing = anchor ? record.items.find((it) => it.dedupeKey === summary.dedupeKey) : null;
    const detached = Boolean(existing && !blocksLiveCardRowReplacement(existing, summary, rawTs)
        && (!summary.replyAddress || summary.replyAddress !== existing.replyAddress)
        && itemMatchesExactAnchor(existing, anchor)
        && detachAnchoredCardRow(existing, summary.dedupeKey));
    if (detached) anchoredRecords?.add(record);
    const { timelineUpdate } = updateLiveTimelineItem(record, summary, {
        ts, rawTs, syntheticKey: summary.dedupeKey, headline: summary.headline, inPlaceByKey: true,
    });
    if (detached || timelineUpdate === 'patch-at') sortBySource(record);
    return !['none', 'duplicate-skip'].includes(timelineUpdate);
}

// One room's exact work-card line and the temporary revisions it keeps mounted. The room owns
// page changes and viewport writes; placed-row replay owns which older lines those changes retire.
export function createPlacedCardAnchors({ repaint, updateCount, withStableViewport, get, mint, leaveFallback,
    show, watchPending, observeCancel, readReviews, syncHistory }) {
    let anchor = null;
    const anchoredRecords = new Set();

    function drop(renderNow = false, keepAddress = '') {
        for (const { record, removed } of clearAnchoredCardRows(anchoredRecords, keepAddress)) {
            record._timelineDirty = true;
            if (record.isSubagent && record.root?.dataset?.expanded !== '1' && record.timelineEl) {
                const gone = new Set(removed.map((item) => item.lineKey));
                for (const child of Array.from(record.timelineEl.children)) {
                    if (gone.has(child.dataset?.liveLineKey)) child.remove();
                }
            } else if (renderNow) repaint(record);
            updateCount(record);
        }
    }

    return {
        // Own progress can be a card's first line. A receipt that only names a task needs its card already here.
        attach(msg, rawTs = '') {
            const placed = placedCardRow(msg);
            if (!placed) return undefined;
            const { taskId, placement, opensCard, ownRoom } = placed, prior = get(taskId, ownRoom);
            if (!prior && !opensCard) return undefined;
            if (leaveFallback(msg) === false) return false;
            return withStableViewport(() => {
                const record = prior || mint(msg, taskId), before = captureLiveCardProjection(record);
                const fresh = mergePlacedCardRow(record, msg, placed, rawTs, { anchor, anchoredRecords });
                if (msg.pending_row && !msg.row_address) watchPending(record, msg.pending_row);
                if (opensCard && msg.cancelable === true) observeCancel(taskId, msg);
                const changed = fresh && repaint(record);
                updateCount(record);
                show(record, rawTs);
                if (fresh && placement === 'reviews') readReviews(taskId);
                if (fresh && !msg.history_id && record.finished && msg.terminal_receipt) syncHistory();
                return Boolean(changed || liveCardProjectionChanged(before, record));
            });
        },
        forget(record) { anchoredRecords.delete(record); },
        beginPage(direction, target) {
            if (!['recent', 'latest', 'around', 'revisit'].includes(direction)) return;
            anchor = direction === 'around' ? exactRowAnchor(target) : null;
            drop();
        },
        pin(address, node) {
            anchor = mountedLineAnchor(address, node);
            drop(true, anchor?.row_address);
        },
        toPresent() {
            anchor = null;
            if (anchoredRecords.size) withStableViewport(() => { drop(true); return true; });
        },
    };
}

// project_dialogue.ORIGIN_ADDRESSED_NOTICE_TYPES: a routing refusal names the task it
// refused, never its speaker; it stays the issuing chat's own row.
export const ORIGIN_ADDRESSED_NOTICE_TYPES = new Set(['task_not_started', 'task_start_unconfirmed', 'steer_not_delivered', 'relay_reply']);
// So does a Stop's receipt (supervisor/terminal_delivery.py): the host's System row, its task only its subject.
const SUBJECT_ROWS = new Set([...ORIGIN_ADDRESSED_NOTICE_TYPES, 'cancel_receipt']);

export function referencesTaskOnly(row) {
    return SUBJECT_ROWS.has(row.system_type)
        || ['project_question_pointer', 'quiz_answer', 'quiz_closed'].includes(row.system_type);
}

// subagent_messages.DELIVERY_KINDS: each stands alone in the conversation, whichever task sent it.
const DELIVERY_KINDS = new Set(['document', 'links', 'photo', 'video', 'quiz', 'card']);

/** Whether a replayed row is its task's own card evidence (A5, CLIENT_CONTRACT §5). A delivery stands alone and a
 * reference only names its task: a card placed by either is one the page may never close (#496). */
const evidencesCard = row => Boolean(row.task_id) && !referencesTaskOnly(row)
    && !DELIVERY_KINDS.has(row.msg_type || row.system_type);

/** The tasks whose own rows this room holds (`evidencesCard`): a page's while it is in replay, then a saved row's until it
 * leaves the room's windows (`retain`), so a row let go places no card of its task later (#4549). A `latest` page begins a new
 * window: of the rows before it, only those the reader holds are evidence for it. */
export function createCardEvidence(feed) {
    const rows = new Map();  // task id → the ids of its own saved rows
    let page = new Set(), held = null;
    return {
        has: id => page.has(id) || [...rows.get(id) || []].some(row => !held || held.has(row)),
        replay(messages, direction) {
            const before = direction === 'latest' && new Set([...rows.values()].flatMap(ids => [...ids]));
            held = before && new Set(historyStamps(feed)
                .filter(([id, node]) => before.has(id) && historyNodeIsProtected(node, feed)).map(([id]) => id));
            const own = messages.filter(evidencesCard);
            page = new Set(own.map(row => row.task_id));
            for (const { task_id: id, history_id: row } of own) if (row) rows.set(id, (rows.get(id) || new Set()).add(row));
        },
        replayed() { page = new Set(); held = null; },
        retain(keeps) {
            for (const [id, ids] of rows) {
                for (const row of ids) if (!keeps(row)) ids.delete(row);
                if (!ids.size) rows.delete(id);
            }
        },
    };
}

/**
 * Where a known child's non-progress, unplaced row goes: a row naming it as its subject stays a row
 * of the conversation (''), the child's own words (send_user_message) are a line of
 * its card ('line'), and so are plain words the history marks with no confirmed ending
 * (`task_phase: unfinished`: never its Done, #4549); anything else is its card's answer ('result').
 */
export function childRowPlacement(row) {
    const type = String(row?.system_type || '');
    const unconfirmed = !type && !row?.msg_type && row?.role !== 'user' && row?.task_phase === 'unfinished';
    if (SUBJECT_ROWS.has(type)) return '';
    return type === 'proactive_message' || unconfirmed ? 'line' : 'result';
}

/** Whether replay puts a known child's row in its card, a line or its answer, as it does live: never the owner's, a
 * delivery, a placed host row or one that only names the child, which stay rows of the conversation. */
export const childCardRow = row => !row.is_progress && row.role !== 'user' && !row.card_row
    && !DELIVERY_KINDS.has(row.msg_type || row.system_type) && (childRowPlacement(row) === 'line' || replayConcludesTask(row));

/** The rows replay drew as bubbles of the conversation that it puts in a known child's card instead (`childCardRow`):
 * kept by id while drawn, so a page that brings only their task's lineage moves them there without another read (#4549). */
export function createChildBubbles() {
    const rows = new Map();
    let bubbles = new Map();
    return {
        drawn(row) { if (row.history_id && childCardRow(row)) rows.set(row.history_id, row); },
        /** The bubble a placed row of the page in replay stood in while its card was absent: it leaves only once that card
         * takes the row (chat.js attachCardRow), never on a guess that it will. */
        fallback: row => bubbles.get(row.history_id),
        /** A page's rows to replay (`rows`): its own, then those drawn in `feed` that a `known` child's lineage now claims,
         * each by the newest copy a page brought (kept while its bubble stays), with its bubble (`olds`), those the reader
         * holds apart (`held`): every one is judged before one leaves. A row no longer drawn is forgotten. */
        due(page, known, feed) {
            bubbles = new Map([...feed.querySelectorAll('[data-history-id]')]
                .filter(node => node.classList.contains('chat-bubble')).map(node => [node.dataset.historyId, node]));
            for (const id of rows.keys()) if (!bubbles.has(id)) rows.delete(id);
            for (const row of page) if (rows.has(row.history_id)) rows.set(row.history_id, row);
            const olds = new Map([...rows].map(([id, row]) => [row, bubbles.get(id)])
                .filter(([row]) => known(row.task_id) && childCardRow(row)));
            return { rows: [...new Set([...page, ...olds.keys()])], olds,
                held: new Set([...olds].filter(([, old]) => historyNodeIsProtected(old, feed)).map(([row]) => row)) };
        },
    };
}

// A child's card has one answer line, its latest concluding row; every other saved row of its words is a line of its own
// (#4549). Rows are told apart by their identity alone: two saved rows by their ids (the same words saved twice share an
// address, whose hash reads no position, never an id), a live frame and its row by their address, else by every fact a
// live frame and its row share (CLIENT_CONTRACT §5, `source` where provided). What cannot be proved one row is another.
const answerLine = record => record.items.find(item => item.dedupeKey === `subagent-result:${record.groupId}`);
const liveFacts = row => JSON.stringify([row.task_id, row.ts, row.role, row.system_type || '', Boolean(row.is_progress),
    String(row.source || ''), String(row.content ?? row.text ?? '')]);
const rowId = row => row.history_id || row.stored_history_id;
const sameRow = (a, b) => {
    if (a.history_id && b.history_id) return a.history_id === b.history_id;
    const id = rowId(a), other = rowId(b);
    if (id && other && id !== other) return false;
    if (a.row_address && b.row_address) return a.row_address === b.row_address
        || Boolean(id && other && rowAddressStem(a.row_address) && rowAddressStem(a.row_address) === rowAddressStem(b.row_address));
    return Boolean(a.ts) && liveFacts(a) === liveFacts(b);
};
const rowOrder = ({ ts, history_position: at }) => ({ ...timelineTime(ts), historySource: at?.source, historyOffset: at?.offset });
/** The key a line of a child's own words is known by until it has a saved identity: the facts its live frame and saved row
 * share (`liveFacts`, its time as drawn), so words of another kind, voice or source at that time are another line. */
export const childLineKey = (childId, row, ts = row.ts) => `subagent-line:${childId}:${ts}:${JSON.stringify([row.role,
    row.system_type || '', String(row.source || ''), String(row.content || row.text || '').trim()])}`;
// What a row says for itself, without the ending its page stamped on it (that ending is the answer's): its words and every
// fact its identity is read by.
const ROW_WORDS = ['role', 'system_type', 'is_progress', 'source', 'text', 'content', 'notice', 'narration', 'ts', 'task_id',
    'row_address', 'history_id', 'history_position', 'stored_history_id', 'pending_row', 'reply_author_label', 'reply_author_default',
    'delivery_id', 'task_attempt', 'terminal_origin'];
const ownWords = row => Object.fromEntries(ROW_WORDS.filter(key => row[key] !== undefined).map(key => [key, row[key]]));

// A report with a known attempt keeps that placement on this card. A later page's
// outcome_attempt and terminal_time describe its current result, not a new publication of the same words.
const reportPlacement = Symbol('legacy report placement');
// Only a newly accepted live task_done can place the plain report already shown. The standing end can
// still be A1 when A2's words arrive; replay, late outcomes and repeated ends do not place those words.
export function bindLiveChildAnswer(record, evt, attemptOf, previousAttempt) {
    const row = record?.answerRow, attempt = attemptOf(evt);
    if (attempt == null || attempt === previousAttempt || attempt !== record?.replayedEnding?.attempt
        || evt._historical || !taskDoneIsTerminal(evt) || row?.role !== 'assistant'
        || row.history_id || row.system_type || row.msg_type || row[reportPlacement] != null
        || attemptOf(row) != null || !answerLine(record)) return;
    record.answerRow = { ...row, [reportPlacement]: attempt };
}

/** The attempt an answer was placed under, where its row names none (`takeChildAnswer`, `bindLiveChildAnswer`). */
export const placedAttempt = answer => answer?.[reportPlacement];

const savedWordLine = (record, id) => id && record.items.find(item => item.historyId === id);
const compatibleAttempt = (a, b) => a == null || b == null || a === b;
// With no exact saved match, use the address or live occurrence. Neither equates two different saved ids or attempts.
const lineOf = (record, row, held, attempt) => record.items.filter(item => item !== held
    && !(item.historyId && row.history_id) && !conflictsStoredIdentity(item, rowId(row)) && compatibleAttempt(item[reportPlacement], attempt)
    && (item.replyAddress && row.row_address ? item.replyAddress === row.row_address
        : item.occurrenceKey === childLineKey(record.groupId, row))).pop();

// A live answer and its saved row are one row: the answer and its line keep that row's saved identity, so another saved
// row at the same address is never taken for it.
const adopt = (record, line, { history_id: id, history_position: at }) => {
    record.answerRow = { ...record.answerRow, history_id: id, history_position: at };
    Object.assign(line, { sourceHistoryId: id, historyPosition: at });
    record._timelineDirty = true;
};

/** The answer a child's card shows is this very row: no line is owed beside it, and the answer takes its saved identity. */
export function isChildAnswer(record, row) {
    const line = answerLine(record), shown = line && record.answerRow;
    // A held ordinary line with the exact saved id beats a live answer that only shares its address.
    if (!shown || !sameRow(shown, row) || !shown.history_id && savedWordLine(record, row.history_id)) return false;
    if (row.history_id && !shown.history_id) adopt(record, line, row);
    return true;
}

/** A row that concludes a known child, as replay reads it, takes its card's answer line; the line the row had while
 * unconfirmed becomes that answer. A frame carrying less than the answer shown (its echo) is that row, whose saved
 * identity and attempt stand. The answer is a row of the attempt of the card's ending (its page's, else the card's;
 * CLIENT_CONTRACT §5: one numbered attempt, or none on either side; a later attempt's row is that attempt's answer), the
 * latest of them; that attempt is read first (`attemptOf`), time only between rows of it. Plain words saved without an end
 * of their own (the unnumbered final agent_task_pipeline.py writes; `outcome_attempt` where their page shows their result's)
 * keep their legacy reading and the placement already observed for their saved identity. A row that is not stays a line of
 * its own (`own`), and the answer it was, or one it displaces, becomes a line again: drawn anew from its saved row
 * (`words`, with its saved identity), else kept where it stands with its words, an ordinary line with no ending of its
 * own, the collapsed line no longer it. Returns what is owed, or null. */
export function takeChildAnswer(record, row, attemptOf, ending = record.replayedEnding) {
    if (!row || !replayConcludesTask(row)) return null;
    const held = answerLine(record), shown = held && record.answerRow;
    const ownAttempt = answer => attemptOf({ ...answer, outcome_attempt: undefined, terminal_time: undefined });
    // Resolve the row before deciding whether it belongs under this ending. An exact id beats even the shown answer's
    // address; a live echo of a demoted line must read the same placement that promotion would otherwise adopt.
    const exact = savedWordLine(record, row.history_id), explicit = ownAttempt(row);
    const same = Boolean(shown && !exact && sameRow(shown, row) && (shown.history_id && row.history_id
        || compatibleAttempt(ownAttempt(shown) ?? shown[reportPlacement], explicit)));
    const prior = shown && !same ? shown : null;
    if (same && !row.history_id) row = shown;
    const line = same ? null : exact || lineOf(record, row, held, explicit);
    const placed = (same ? shown : line)?.[reportPlacement];
    const other = (answer, placed) => {
        const attempt = placed == null ? attemptOf(answer) : ownAttempt(answer) ?? placed;
        return Boolean(ending) && (attempt != null && ending.attempt != null
            ? attempt < ending.attempt : (attempt == null) !== (ending.attempt == null)
                && !Object.hasOwn(answer, 'outcome_attempt') && Boolean(positiveTaskTerminalFact(answer) || answer.current_outcome));
    };
    let keep;
    const demote = answer => {
        record.answerRow = null;
        record._timelineDirty = true;  // an open card's timeline redraws that line with the next write
        record.collapsedActivity = '';
        const placed = ownAttempt(answer) ?? answer[reportPlacement];
        if (answer.history_id) {
            record.items.splice(record.items.indexOf(held), 1);
            if (placed != null) keep = () => {
                const line = savedWordLine(record, answer.history_id);
                if (line) line[reportPlacement] = placed;
            };
            return ownWords(answer);
        }
        // Its own words alone: none of the answer's report label, output or cause stays on an ordinary line.
        const key = childLineKey(record.groupId, answer);
        Object.assign(held, { dedupeKey: key, occurrenceKey: key, phase: 'working', fullOutput: '', outputPreview: '',
            childCause: undefined, fullBody: String(answer.content || answer.text || '').trim(), [reportPlacement]: placed });
        return null;
    };
    if (other(row, placed) || prior && !other(prior, prior[reportPlacement]) && compareTimelineOrder(rowOrder(row), rowOrder(prior)) < 0) {
        const words = same ? demote(shown) : placed != null && !row.history_id ? null : ownWords(row);
        return { words, own: true, keep };
    }
    const words = prior && demote(prior);
    const placement = placed ?? (row.history_id && !row.system_type && !row.msg_type && ownAttempt(row) == null
        ? attemptOf(row) ?? (!Object.hasOwn(row, 'outcome_attempt') && !positiveTaskTerminalFact(row) && !row.current_outcome
            && positiveTaskTerminalFact({ task_terminal_status: ending?.lifecycle }) ? ending.attempt : undefined)
        : undefined);
    record.answerRow = placement == null ? row : { ...row, [reportPlacement]: placement };
    if (line && !answerLine(record)) {
        Object.assign(line, { dedupeKey: `subagent-result:${record.groupId}`, occurrenceKey: undefined,
            sourceHistoryId: line.historyId, historyId: undefined });
        const saved = line.sourceHistoryId;  // the saved row a live frame echoes
        if (saved && !row.history_id) adopt(record, line, { history_id: saved, history_position: line.historyPosition });
    }
    return words ? { words, own: false, keep } : null;
}

/**
 * Replay conclusion: a typed terminal fact OR a plain untyped final (replay has no
 * later task_done frame, so the bare final is the task's last word; marked rows —
 * system_type/msg_type — still never conclude, nor does a delivered photo or video).
 */
export function replayConcludesTask(row) {
    return (row.role === 'assistant' || row.role === 'system')
        && !referencesTaskOnly(row)
        && (positiveTaskTerminalFact(row) || (!row.system_type && !row.msg_type && row.task_phase !== 'unfinished'))
        && !isNonTerminalMediaHistoryRow(row);
}
