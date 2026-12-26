/** Historical rows enrich the existing timeline without acquiring live authority. */
import { foldWaitRow } from './task_checkpoints.js';
import { tx } from './i18n.js';
import { childLineCause, noticeCardWords, taskPresentation } from './log_events.js';
import { compareHistoryPosition, compareTimelineOrder, timelineTime } from './chat_timeline_order.js';
import { heldWithin } from './selection_lifecycle.js';
import { deliveredAnswerCause } from './task_reason_words.js';
export { compareHistoryPosition } from './chat_timeline_order.js';

export function historyRowIds(row) {
    return [row.history_id, ...(row.review_group?.attempts || []).map(attempt => attempt.history_id)].filter(Boolean);
}

/** A stored owner row carries its physical room in its address. Old rows in their own feed can lack it. */
export function ownerRowRoom(row, fallback) {
    const address = /^row:(-?\d+)@/.exec(row?.row_address || '');
    return address ? Number(address[1]) : Number(row?.chat_id ?? fallback);
}

/** Find the source bubble for a host receipt. A pending echo still belongs to its submitting room. */
export function ownerMessageBubble(feed, row, chatId) {
    if (!row?.client_message_id) return null;
    const room = ownerRowRoom(row, chatId);
    const bubble = [...(feed?.querySelectorAll('.chat-bubble.user[data-client-message-id]') || [])].find(({ dataset }) => {
        if (dataset.clientMessageId !== row.client_message_id) return false;
        if (row.origin_projected || dataset.originProjected) return Boolean(row.origin_projected && row.origin_id && row.origin_id === dataset.originId);
        if (dataset.rowAddress && row.row_address) return dataset.rowAddress === row.row_address;
        return ownerRowRoom({ row_address: dataset.rowAddress }, dataset.ownerChatId ?? chatId) === room;
    }) || null;
    if (bubble && row.origin_projected && row.opening_input_kind) {
        const explanation = row.opening_input_kind === 'owner_press'
            ? 'Button pressed; no quotable text was recorded. The label is the asking task’s text.'
            : row.opening_input_kind === 'owner_card_input'
                ? 'Card input received. Any button label is the asking task’s text, not the owner’s words.'
                : 'Card answer. Any button label is the asking task’s text, not part of the answer.';
        bubble.setAttribute?.('aria-description', explanation);
        if (!bubble.title) bubble.title = explanation;
    }
    return bubble;
}

/**
 * The room a mounted owner bubble's words were written in, as the host stated it: the physical address of the row it
 * was drawn from, else the original's room a Project's retained copy names (`data-source-chat-id`). `null` when the
 * host stated neither (a local echo, a copy from before copies named it): never the room on screen.
 */
export function statedOwnerRoom(node) {
    const address = /^row:(-?\d+)@/.exec(node?.dataset?.rowAddress || '');
    if (address) return Number(address[1]);
    const copy = node?.dataset?.sourceChatId;
    return copy === undefined || copy === '' ? null : Number(copy);
}

/** A receipt whose host stated that no row wears it (`source_row_address: ""`, live and saved alike): no mounted bubble
 * is its row, whatever its client id, and a unique match is no authority. */
export function statesNoRow(frame) {
    return frame?.source_row_address === '';
}

export const isRoutingAck = frame => frame?.annotation_type === 'routing_ack' && Boolean(frame.client_message_id)
    && !statesNoRow(frame) && (frame.action !== 'steer_task' || frame.status !== 'read' || Boolean(frame.source_row_address));

/* The accepted owner rows in this hold that have not been painted yet. */
export function heldOwnerReceipt(seen, row, chatId, keep = false) {
    const id = row.client_message_id;
    if (!id) return false;
    const keys = seen.ownerReceipts ||= new Set();
    const room = ownerRowRoom(row, chatId);
    const key = address => JSON.stringify([id, room, address || '']);
    if (keep) { for (const address of [row.row_address, '']) keys.add(key(address)); return true; }
    return keys.has(key(row.source_row_address));
}

/**
 * In a Project, the one mounted owner bubble another room's routing receipt paints: the bubble the host showed as
 * exactly that message, by the physical address the host stated (the row's own, or its retained copy's) and its stated
 * room. No bubble is made for it, a bubble of this room or one whose room was never stated takes nothing from it, and
 * a hidden panel or a synthetic room has no such receipt. A frame that names no room or no address (an older one) is
 * no other room's: a mounted client id is no placement, so only Main's own path ever read it as Main's.
 */
export function foreignReceiptBubble(feed, frame, chatId) {
    if (!Number.isInteger(frame?.chat_id) || !frame.source_row_address) return null;
    const room = frame.chat_id;
    const id = String(frame.client_message_id || '');
    if (!id || chatId <= 0 || room <= 0 || room === chatId) return null;
    const found = [...(feed?.querySelectorAll('.chat-bubble.user[data-client-message-id]') || [])]
        .filter((node) => node.dataset.clientMessageId === id && statedOwnerRoom(node) === room
            && (node.dataset.rowAddress || node.dataset.sourceRowAddress) === frame.source_row_address);
    return found.length === 1 ? found[0] : null;
}

/** An exact receipt cannot be painted on a pending echo that has not learned its physical address. */
export function receiptBubble(feed, frame, chatId) {
    if (statesNoRow(frame)) return null;
    const room = ownerRowRoom(frame, chatId);
    const matches = [...feed.querySelectorAll('.chat-bubble.user[data-client-message-id]')].filter((node) => {
        const data = node.dataset;
        if (data.clientMessageId !== frame.client_message_id) return false;
        if (frame.source_row_address) return (data.rowAddress || data.sourceRowAddress) === frame.source_row_address;
        return !data.originProjected && (statedOwnerRoom(node) ?? Number(data.ownerChatId ?? chatId)) === room;
    });
    return matches.length === 1 ? matches[0] : null;
}

/** An owner bubble's last live routing receipt, by its order: a history page asked for before it (`readOrder`) knows no
 * more of the route, so its row takes neither the picker nor the receipt away (chat_decision.js). */
export const routedAt = new WeakMap();

export function routingAckBubble(feed, frame, chatId, own) {
    return own ? receiptBubble(feed, frame, chatId) : chatId === 1 ? null : foreignReceiptBubble(feed, frame, chatId);
}

/** Whether a canonical history row adopts this mounted bubble as its own: the bubble is still a retained copy
 * (`data-origin-projected`, before the row's adoption clears it) of that exact origin identity, never matched by words
 * or time, and names no other row's address (a resolvable copy already wears this row's own). */
export function adoptsRetainedCopy(node, opts) {
    const data = node?.dataset || {};
    if (opts.originProjected || !opts.originId || data.originProjected !== '1' || data.originId !== opts.originId) return false;
    return !data.rowAddress || data.rowAddress === String(opts.reply?.row_address || '');
}

export function matchesHistoryBubble(node, opts, legacyKey, chatId) {
    const data = node.dataset;
    const address = opts.reply?.row_address;
    if (data.rowAddress && address && data.rowAddress !== address) return false;
    if (opts.originId && data.originId === opts.originId) return true;
    // A row shown before its write joins history only by its receipt's exact identity (chat_row_receipts.js).
    if (data.pendingRow || conflictsStoredIdentity(data, opts.historyId)) return false;
    if (!opts.clientMessageId) return !data.historyId && data.messageKey === legacyKey;
    if (opts.originProjected || data.originProjected || data.clientMessageId !== opts.clientMessageId) return false;
    if (data.rowAddress && address) return true;
    return ownerRowRoom({ row_address: data.rowAddress }, data.ownerChatId ?? chatId) === ownerRowRoom(opts.reply, chatId);
}

/** A live frame of a row the host has yet to write: its key (`pending:…`, never an address) until a receipt names the row. */
export const pendingRowKey = row => (!row?.row_address && typeof row?.pending_row === 'string' ? row.pending_row : '');

/** Saved openings keep their own placement key; the old key is only for echo correlation. Same words of one task are
 * two rows when the host names two (an address, or a row yet to be written), System's included. */
export function messagePlacementKey(opts, legacyKey) {
    if (opts.historyId) return `history:${opts.historyId}`;
    if (opts.originId) return `origin|${opts.originId}`;
    const pending = pendingRowKey(opts.reply);
    if (pending) return `pending|${pending}`;
    const address = ['user', 'assistant', 'system'].includes(opts.reply?.role) && opts.reply.row_address;
    const stored = opts.reply?.stored_history_id;
    if (address && stored) return `stored|${stored}|${rowAddressStem(address)}`;
    return address ? `row|${address}` : legacyKey;
}

/** Legacy delivery correlation; client ids are scoped to the room the owner wrote in. */
export function buildMessageKey(role, text, timestamp, opts = {}) {
    if (opts.clientMessageId) {
        const room = role === 'user' && opts.ownerChatId !== opts.chatId ? `room:${opts.ownerChatId}|` : '';
        return `${room}client|${opts.clientMessageId}`;
    }
    if (role !== 'user' && !opts.isProgress && opts.taskId) {
        return [
            'task',
            role,
            opts.systemType || '',
            ...(opts.letterPartKey ? [opts.letterPartKey] : []),
            opts.source || '',
            opts.taskId,
            text,
        ].join('|');
    }
    if (!timestamp) return '';
    return [
        role,
        opts.isProgress ? '1' : '0',
        opts.systemType || '',
        opts.source || '',
        opts.senderLabel || '',
        opts.senderSessionId || '',
        opts.taskId || '',
        timestamp,
        text,
    ].join('|');
}

/** The same stored fields label and identify a row. No node or read custody is acquired here. */
export function messageIdentity(text, role, timestamp, isProgress, opts, chatId) {
    const meta = Object.fromEntries([
        'clientMessageId', 'senderLabel', 'senderSessionId', 'source', 'initiator',
        'systemType', 'taskId', 'projectId', 'projectName', 'taskName', 'handoffId',
        'originId', 'completionLimitation', 'deliveryId', 'letterPartKey',
    ].map(key => [key, opts[key] || '']));
    const ts = timestamp || new Date().toISOString();
    meta.ownerChatId = ownerRowRoom(opts.reply, chatId);
    const legacyKey = buildMessageKey(role, text, ts, { ...meta, isProgress, chatId });
    return { meta, ts, legacyKey, messageKey: messagePlacementKey(opts, legacyKey),
        deliveryKey: opts.deliveryId ? `delivery:${opts.deliveryId}` : '' };
}

/** The stable stem (`row:<chat>@<ts>`) before `#<sha12>`, invariant across `dialogue_store.revise_text`. */
export function rowAddressStem(address) {
    const value = String(address || '');
    const hash = value.indexOf('#');
    return hash > 0 && value.startsWith('row:') ? value.slice(0, hash) : '';
}

/** Stable caption identity for `live_call` rows whose words can be revised in place (`dialogue_store.revise_text`). */
export function captionRevisionKey(row, role = row?.role, opts = {}) {
    if (opts.originProjected || row?.origin_projected) return '';
    const source = opts.source || row?.source || '';
    if (source !== 'live_call') return '';
    const cmid = opts.clientMessageId || row?.client_message_id || '';
    const stem = rowAddressStem(row?.row_address) || String(row?.ts || opts.ts || '');
    if (role === 'user' && cmid.startsWith('call:')) return `owner:${cmid}`;
    const spoken = row?.spoken;
    if (role === 'assistant' && spoken?.call_id && spoken?.item_id) return `spoken:${spoken.call_id}:${spoken.item_id}`;
    const systemType = opts.systemType || row?.system_type || '';
    const task = opts.taskId || row?.task_id || '';
    if (role === 'assistant' && systemType === 'model_narration' && task && stem) return `spoken_ts:${task}:${stem}`;
    if (role === 'system' && systemType === 'call_heard' && task && stem) return `heard:${task}:${stem}`;
    return '';
}

/** A call row that is a later version of another's words (`version_of`: the first row's address and this version's
 * number, `ConversationHost.caption`): its bubble keeps both, so the first row and each version find that one bubble
 * and its number never falls; a version's history row is read where that bubble is (`holdsHistory`). */
export function stampVersion(node, row, historyId = '') {
    if (!row?.version_of?.address) return;
    node.dataset.versionOf = row.version_of.address;
    node.dataset.captionVersion = String(Math.max(Number(row.version_of.version) || 1, Number(node.dataset.captionVersion) || 1));
    if (historyId) node.dataset.versionHistory = [...new Set([...versionHistory(node), historyId])].join(' ');
}

const versionHistory = (node) => (node.dataset.versionHistory || '').split(' ').filter(Boolean);

/** Whether `node` shows history row `id`: its own row, or a later version its words took. */
export const holdsHistory = (node, id) => node.dataset.historyId === id || versionHistory(node).includes(id);

/** One operation's lookup of mounted history rows, in DOM order, including caption versions and duplicate copies. */
export function indexHistoryNodes(feed, ids) {
    const nodes = new Map();
    for (const node of feed.querySelectorAll('[data-history-id]')) {
        for (const id of [node.dataset.historyId, ...versionHistory(node)]) {
            if (!ids.has(id)) continue;
            if (!nodes.has(id)) nodes.set(id, []);
            const matches = nodes.get(id);
            if (matches.at(-1) !== node) matches.push(node);
        }
    }
    return nodes;
}

/** The mounted bubble that shows another version of `row`'s words: its first row's, or one a version already took. */
export function versionBubble(bubbles, row, keys) {
    const first = row?.version_of?.address || row?.row_address || '';
    if (!first || (keys && !keys.address.has(first))) return null;
    return bubbles().find(({ dataset }) => !dataset.originProjected
        && (dataset.versionOf === first || (Boolean(row.version_of) && dataset.rowAddress === first))) || null;
}

const storedAt = (nodes, stored, stem) => stored && stem && nodes().find(({ dataset }) =>
    (dataset.storedHistoryId || dataset.historyId) === stored && !conflictsStoredIdentity(dataset, stored)
    && rowAddressStem(dataset.rowAddress) === stem);

function bubbleAtAddress(bubbles, address, id, admit = () => true) {
    const matches = bubbles().filter(node => node.dataset.rowAddress === address
        && !conflictsStoredIdentity(node.dataset, id) && admit(node.dataset));
    return matches.length === 1 ? matches[0] : null;
}

/** Physical evidence only: legacy text equality can reuse a node but cannot settle a send. */
export function addressedBubble(bubbles, row, keys) {
    // A row yet to be written is its own node until its receipt; never another by words or time.
    const pending = pendingRowKey(row);
    if (pending) return bubbles().find(({ dataset }) => dataset.pendingRow === pending) || null;
    const version = versionBubble(bubbles, row, keys);
    if (version) return version;
    const address = row?.row_address;
    const stored = row?.stored_history_id;
    return ((!keys || keys.stored.has(stored) || keys.history.has(stored)) && storedAt(bubbles, stored, rowAddressStem(address)))
        || (address && (!keys || keys.address.has(address)) && bubbleAtAddress(bubbles, address, stored));
}

export function priorHistoryBubble(bubbles, opts, keys, legacyKey, chatId) {
    const stored = opts.historyId, stem = rowAddressStem(opts.reply?.row_address);
    if (stored && stem && !opts.originProjected && (!keys || keys.stored.has(stored) || keys.history.has(stored))) {
        const exact = storedAt(bubbles, stored, stem);
        if (exact) return exact;
    }
    const caption = captionRevisionKey(opts.reply, opts.reply?.role, opts);
    if (caption && (!keys || keys.caption.has(caption))) {
        const exact = bubbles().find(({ dataset }) => !dataset.originProjected && dataset.captionKey === caption);
        if (exact) return exact;
    }
    const version = versionBubble(bubbles, opts.reply, keys);
    if (version) return version;
    // A unique address still joins a live bubble whose producer supplied no conflicting physical identity.
    const address = ['assistant', 'system'].includes(opts.reply?.role) && !opts.originProjected && opts.reply.row_address;
    if (address && (!keys || keys.address.has(address))) {
        const exact = bubbleAtAddress(bubbles, address, stored, data => !data.originProjected);
        if (exact) return exact;
    }
    const mounted = !keys || keys.client.has(opts.clientMessageId)
        || keys.origin.has(opts.originId) || keys.legacy.has(legacyKey);
    return mounted ? bubbles().find(node => matchesHistoryBubble(node, opts, legacyKey, chatId)) : null;
}

/** Reuse a mounted node for its live echo without changing the attribution of a retained copy. */
export function livePriorBubble(bubbles, opts, keys, legacyKey, chatId) {
    if (opts.originId) return (!keys || keys.origin.has(opts.originId))
        ? bubbles().find(node => node.dataset.originId === opts.originId) : null;
    const caption = captionRevisionKey(opts.reply, opts.reply?.role, opts);
    if (caption && (!keys || keys.caption.has(caption))) {
        const exact = bubbles().find(({ dataset }) => !dataset.originProjected && dataset.captionKey === caption);
        if (exact) return exact;
    }
    const row = opts.reply;
    // Another address is another row of the same words, System's too, even at one time; a revision keeps its node only
    // by its stored id and stem (`addressedBubble`).
    const address = ['user', 'assistant', 'system'].includes(row?.role) ? row.row_address : '';
    const room = ownerRowRoom(row, chatId);
    const physical = addressedBubble(bubbles, row, keys);
    if (physical || pendingRowKey(row) || (keys && !address && !keys.legacy.has(legacyKey))) return physical || null;
    return bubbles().find(({ dataset: data }) => {
        if (address && data.rowAddress || data.pendingRow || conflictsStoredIdentity(data, row?.stored_history_id)) return false;
        if (data.messageKey !== legacyKey) return false;
        if (row?.role !== 'user') return !data.originProjected;
        if (data.originProjected && (address || data.rowAddress)) return false;
        return ownerRowRoom({ row_address: data.rowAddress }, data.ownerChatId ?? chatId) === room;
    });
}

export function findPriorBubble(bubbles, historyNodes, opts, keys, legacyKey, chatId) {
    if (opts.historyId) {
        return keys && !keys.history.has(opts.historyId) ? null
            : historyNodes(opts.historyId).find(node => node.classList.contains('chat-bubble')) || null;
    }
    return livePriorBubble(bubbles, opts, keys, legacyKey, chatId);
}

/** During a page replay, every identity key a mounted bubble carries (a superset: keys are only added, `note`): a row
 * looks for its prior bubble only when one could be mounted, not by scanning the feed per row (O(rows²) a page). */
export function createReplayKeys() {
    const keys = { history: new Set(), stored: new Set(), client: new Set(), origin: new Set(), legacy: new Set(), address: new Set(), caption: new Set() };
    keys.note = (node) => {
        if (!node) return;
        const nodes = node.classList?.contains('chat-bubble') ? [node] : [];
        for (const bubble of [...nodes, ...(node.querySelectorAll?.('.chat-bubble') || [])]) {
            const { historyId, clientMessageId, originId, messageKey, rowAddress, captionKey, versionOf } = bubble.dataset || {};
            if (historyId) keys.history.add(historyId);
            if (bubble.dataset.storedHistoryId) keys.stored.add(bubble.dataset.storedHistoryId);
            if (clientMessageId) keys.client.add(clientMessageId);
            if (originId) keys.origin.add(originId);
            if (messageKey) keys.legacy.add(messageKey);
            if (rowAddress) keys.address.add(rowAddress);
            if (versionOf) keys.address.add(versionOf);
            if (captionKey) keys.caption.add(captionKey);
        }
    };
    return keys;
}

export function stampHistoryNode(node, id, position) {
    if (!node || !id) return false;
    node.dataset.historyId = id;
    if (!position || (node.dataset.historySource === position.source && node.dataset.historyOffset === String(position.offset))) return false;
    node.dataset.historySource = position.source;
    node.dataset.historyOffset = String(position.offset);
    return true;
}

// Cause facts only a frame that states them replaces: an absent key keeps the last stated value, an explicit
// empty debt list clears it. A reason survives only while the frame also states no typed axes or review —
// those are the new authoritative cause and drop the old reason with it.
const CARRIED_CAUSE_FACTS = ['_result_text_present', 'delegated_runs_unreconciled'];
const REASON_FACTS = ['reason_code', 'reason_detail'];
const REASON_AXES = ['outcome_axes', 'terminal_plan_review_open', 'review_status', 'task_completion'];

function mergeChildCause(stated, before) {
    if (!before) return stated;
    const keys = [...REASON_FACTS, ...REASON_AXES].some(key => stated[key] !== undefined)
        ? CARRIED_CAUSE_FACTS : [...CARRIED_CAUSE_FACTS, ...REASON_FACTS];
    const carried = keys.filter(key => stated[key] === undefined && before[key] !== undefined);
    return carried.length ? { ...stated, ...Object.fromEntries(carried.map(key => [key, before[key]])) } : stated;
}

export const CHILD_REPORT_PARTS = ['result', 'trace', 'error'];
const FULL_READ_FIELDS = ['fetchedFull', 'fetchedParts', 'fetchedCause', 'fetchedCauseBasis', 'fullReadError', '_fetchingFull'];
const sameReport = (a, b) => a === b || Boolean(a && b) && Object.keys(a).every(key => a[key] === b[key]);

/** What a line keeps across the frames that rewrite it. A child's ending carries two independent facts: its report and
 * trace (`fullOutput` with their `outputPreview`, free of cause words, from the newest frame that carried them) and its
 * cause facts (`childCause`, the newest frame's, with facts it does not restate carried). A frame of the outcome alone
 * (task_done, a late review's current outcome) carries no report: the line keeps the one it holds and words that
 * frame's cause beside it, an emptied cause included. The answer's presence stays as last stated until a frame states it again.
 * With the report travels the final it is (`finalKey`). A full read is for one `report` (log_events.js: its attempt, the final
 * it copies, its words, its cuts): another, or none, drops what was read for it, or is being read; equal cut words prove nothing. */
export function timelineReadFields(summary, previous = {}) {
    const stated = summary.childCause, before = previous.childCause;
    const cause = stated ? mergeChildCause(stated, before) : stated;
    const output = stated && before && !summary.fullOutput ? previous : summary;
    const { report } = output, held = previous.report;
    // The very row the line stands for: told again it may leave its attempt or its delivery out, and it is still where that
    // row was read.
    const sameRow = Boolean(summary.replyAddress) && summary.replyAddress === previous.replyAddress;
    const same = sameReport(report, held) || sameRow && Boolean(report && held) && report.attempt == null && sameReport({ ...report, attempt: held.attempt }, held);
    const finalKey = output.finalKey || (same && sameRow ? previous.finalKey : undefined);
    const read = {
        fullRef: summary.fullRef || previous.fullRef || '',
        fullField: summary.fullField || previous.fullField,
        truncated: summary.truncated || same && previous.truncated || false,
        ...(stated && report && !same && !sameRow && { sourceHistoryId: undefined }),
        ...(same ? {} : Object.fromEntries(FULL_READ_FIELDS.filter(key => previous[key] !== undefined).map(key => [key, undefined]))),
        ...(finalKey || previous.finalKey ? { finalKey } : {}),
        ...(report || previous.report ? { report: same ? previous.report : report } : {}),
        ...(summary.toolCall?.fact === 'wait_ended' || previous.provisionalToolWait
            ? { provisionalToolWait: summary.toolCall?.fact === 'wait_ended' } : {}),
        ...(summary.serviceStop ? { serviceStop: summary.serviceStop } : {}),
        childCause: cause && before && JSON.stringify(cause) === JSON.stringify(before) ? before : cause,
    };
    if (summary.hostProjection || previous.hostProjection) {
        const incoming = summary.hostProjection, kept = previous.hostProjection;
        read.hostProjection = incoming && kept && sameHostProjection(incoming, kept) ? kept : incoming;
    }
    if (summary.bodyFormat || previous.bodyFormat) read.bodyFormat = summary.bodyFormat;
    if (summary.replyWords !== undefined || previous.replyWords !== undefined) read.replyWords = summary.replyWords;
    if (!stated) return previous.fullOutput ? { ...read, fullOutput: '', outputPreview: '' } : read;
    const fullOutput = output.fullOutput || '', outputPreview = output.outputPreview || '';
    // A status-only frame's fullBody is the cause detail composed from its own facts; word it from the
    // carried facts instead, so an absent current debt does not drop a known open warning.
    return { ...read, fullOutput, outputPreview, ...(!summary.fullOutput && { body: summary.body || outputPreview,
        fullBody: [fullOutput, childLineCause(cause).detail].filter(Boolean).join('\n\n') }) };
}

/** A saved frame's words over the line they rewrite: its phase and titles where the frame states none, and what it keeps. */
const wordsOver = (summary, held) => ({ phase: summary.phase || held.phase, headline: summary.headline || held.headline,
    fullHeadline: summary.fullHeadline || summary.headline || held.fullHeadline,
    body: summary.body || '', fullBody: summary.fullBody || summary.body || '', ...timelineReadFields(summary, held) });

/** Close an earlier attempt's pending line, or fill the gaps in its ending without changing the outcome. */
export function enrichChildReport(item, summary, source) {
    const { report, outputPreview, fullRef } = summary, prior = item.report;
    if (!item.childCause && summary.childCause) {
        Object.assign(item, wordsOver(summary, item), source);
        return true;
    }
    if (!report || prior && (prior.attempt !== report.attempt
            || prior.copied && report.copied && prior.copied !== report.copied)) return false;
    const missing = CHILD_REPORT_PARTS.filter(part => !prior?.[part] && report[part]);
    if (!missing.length) return false;
    const filled = { ...report, ...prior };
    for (const part of missing) Object.assign(filled, { [part]: report[part], [`${part}Cut`]: report[`${part}Cut`] });
    if (missing.includes('result')) Object.assign(filled, { copied: report.copied, preview: report.preview });
    const fullOutput = CHILD_REPORT_PARTS.map(part => filled[part]).filter(Boolean).join('\n\n');
    const detail = prior ? item.fullBody.slice(item.fullOutput.length).trim() : item.fullBody;
    Object.assign(item, timelineReadFields({ ...item, report: filled, fullOutput, fullRef,
        outputPreview: item.outputPreview || outputPreview, truncated: CHILD_REPORT_PARTS.some(part => filled[`${part}Cut`]) }, item),
        { sourceHistoryId: item.sourceHistoryId, body: item.body || outputPreview, fullBody: [fullOutput, detail].filter(Boolean).join('\n\n') }, !prior && source);
    return true;
}

/** The line of this card, as held now, that says the very final a host notice's line copies. */
export const copiedAnswer = (item, record) => item?.report?.copied
    && record.items?.find(line => line.finalKey === item.report.copied);

/** A line as its card shows it now: beside the child's own report the host's notice keeps its outcome, trace, error and
 * details, no second copy, and of what the wire cut only its own trace and error. */
export function shownLine(line, record) {
    if (!line.report) return line;
    const { report, fetchedParts } = line, paired = copiedAnswer(line, record);
    if (!paired && !fetchedParts) return line;
    const parts = paired ? CHILD_REPORT_PARTS.slice(1) : CHILD_REPORT_PARTS;
    const missingParts = parts.filter(part => report[`${part}Cut`] && !fetchedParts?.[part]);
    const fetchedFull = parts.some(part => report[`${part}Cut`] && fetchedParts?.[part])
        ? parts.map(part => fetchedParts?.[part] || report[part]).filter(Boolean).join('\n\n') : '';
    return { ...line, truncated: Boolean(missingParts.length), missingParts, fetchedFull,
        ...(paired && { fullBody: line.fullBody.slice(report.result.length).trim(),
            body: line.body === report.preview ? taskPresentation(line.phase).headline : line.body }) };
}

/** Whether a line, as shown, still owes a read of words the wire cut: its action, a press on it and a return to it ask here. */
export function owesFullRead(line, record) {
    const { truncated, fullRef, fetchedFull, missingParts } = shownLine(line, record);
    return Boolean(truncated && fullRef && (missingParts || !fetchedFull));
}

// Localized server projections can vary between transports for one occurrence. The current shape can be said again
// without them; legacy rows that need their opaque server line keep it as part of their projection.
function sameHostProjection(a, b) {
    const stored = ({ row, ...rest }) => !row ? rest : ({ ...rest, row: { ...row, notice: row.notice.phrase != null
        && (!row.notice.step || row.notice.step_text) ? { ...row.notice, line: undefined, phrase: undefined } : row.notice } });
    return JSON.stringify(stored(a)) === JSON.stringify(stored(b));
}

// The first same-time history stamp may enrich a live frame. Only the newest accepted source can supply a title.
export function reconcileAuthoredHeadline(record, summary, rawTs, position, line) {
    if (!summary.human || !summary.headline) return false;
    const previous = record.lastHumanHeadlineSource, shown = previous?.preview || '';
    const time = Date.parse(rawTs);
    if (Number.isFinite(previous?.time) && (!Number.isFinite(time) || time < previous.time)) return false;
    if (time === previous?.time && (compareHistoryPosition(position, previous.position) < 0
            || previous.position && !position)) return false;
    const preview = line(record, summary) || shown;
    if (!record.isSubagent && !record.causeHeld && record.collapsedActivity === shown) record.collapsedActivity = preview;
    record.lastHumanHeadline = summary.headline;
    const host = summary.hostProjection?.slot === 'lifecycle' ? summary.hostProjection : undefined;
    record.lastHumanHeadlineSource = { time, position, preview, host };
    return true;
}

export function resayAuthoredHeadline(record, line) {
    const source = record.lastHumanHeadlineSource;
    if (!source?.host) return false;
    const words = noticeCardWords(source.host);
    if (!words.headline) return false;
    const preview = line(record, words);
    if (!record.isSubagent && !record.causeHeld && record.collapsedActivity === source.preview) record.collapsedActivity = preview;
    const changed = source.preview !== preview || record.lastHumanHeadline !== words.headline;
    source.preview = preview;
    record.lastHumanHeadline = words.headline;
    return changed;
}

const HOST_ROW_ADDRESS_RE = /^row:-?\d+@[^#\s]*#\S+$/;

function hasHostRowAddress(address) {
    return typeof address === 'string' && HOST_ROW_ADDRESS_RE.test(address);
}

function sameDisplayedCardRowWords(item, summary) {
    const itemHead = String(item?.headline || ''), nextHead = String(summary?.headline || '');
    const itemBody = String(item?.body || ''), nextBody = String(summary?.body || '');
    if (!(itemHead || itemBody) || !(nextHead || nextBody)) return false;
    const itemFullHead = String(item?.fullHeadline || itemHead), nextFullHead = String(summary?.fullHeadline || nextHead);
    const itemFullBody = String(item?.fullBody || itemBody), nextFullBody = String(summary?.fullBody || nextBody);
    return itemHead === nextHead
        && itemFullHead === nextFullHead
        && itemBody === nextBody
        && itemFullBody === nextFullBody
        && String(item?.evidenceRef?.href || '') === String(summary?.evidenceRef?.href || '')
        && String(item?.evidenceRef?.label || '') === String(summary?.evidenceRef?.label || '')
        && Boolean(item?.truncated) === Boolean(summary?.truncated)
        && String(item?.fullRef || '') === String(summary?.fullRef || '')
        && (!summary?.phase || !item?.phase || item.phase === summary.phase);
}

function sameSystemCardRowRevision(item, summary) {
    return Boolean(item && summary
        && typeof item.dedupeKey === 'string' && item.dedupeKey.startsWith('cardrow|')
        && summary.dedupeKey === item.dedupeKey
        && !item.serviceStop && !summary.serviceStop
        && item.replyRole === 'system' && summary.replyRole === 'system'
        && Number.isSafeInteger(item.cardRowRevision) && Number.isSafeInteger(summary.cardRowRevision)
        && summary.cardRowRevision === item.cardRowRevision
        && sameDisplayedCardRowWords(item, summary));
}

/** An already displayed unaddressed System card-row projection adopts a genuine host-addressed row's physical identity
 * only when exact receipt key, System authorship, safe-integer revision and displayed words agree. */
export function adoptsCardRowAddress(item, summary) {
    return Boolean(sameSystemCardRowRevision(item, summary)
        && !item.replyAddress && hasHostRowAddress(summary.replyAddress));
}

function exactRowAnchorAddress(anchor) {
    return anchor?.state === 'found' && typeof anchor.row_address === 'string' && anchor.row_address.startsWith('row:')
        ? anchor.row_address : '';
}

/** `anchor` itself when it names one found row (what a read around that row answered), else null. */
export const exactRowAnchor = (anchor) => (exactRowAnchorAddress(anchor) ? anchor : null);

export function itemMatchesExactAnchor(item, anchor) {
    const address = exactRowAnchorAddress(anchor);
    if (!address || item?.replyAddress !== address) return false;
    return !anchor.history_id || (item.sourceHistoryId || item.historyId) === String(anchor.history_id);
}

/** The anchor of an addressed work-card line already on screen, as `itemMatchesExactAnchor` reads it from the item:
 * a Reply that lands on it without a read holds it as an exact row. Any other node is no anchor. The address is
 * judged first, so a node is touched only once it can be this row's (an unaddressed `undefined` matches nothing). */
export function mountedLineAnchor(address, node) {
    const id = node?.dataset?.sourceHistoryId || node?.dataset?.historyId;
    const anchor = exactRowAnchor({ state: 'found', row_address: address, ...(id ? { history_id: id } : {}) });
    return anchor && node?.dataset?.rowAddress === address && node.matches?.('.chat-live-line')
        && !node.closest?.('[data-portal="1"]') ? anchor : null;
}

/** Demote a protected `cardrow|` item in place so its keyed DOM node keeps focus and words while a newer revision lands. */
export function detachAnchoredCardRow(item, cardRowKey) {
    const id = item?.sourceHistoryId || item?.historyId || item?.replyAddress || item?.lineKey;
    if (!id) return false;
    item.dedupeKey = `anchored:${id}`;
    item.anchoredCardRow = cardRowKey;
    return true;
}

/** Drop temporary anchored revisions from only the cards known to hold one (zero scan on ordinary replay). */
export function clearAnchoredCardRows(records, keepAddress = '') {
    if (!records?.size) return [];
    const affected = [];
    for (const record of Array.from(records)) {
        const removed = [], kept = [];
        let hasAnchored = false;
        for (const item of record.items || []) {
            if (item.anchoredCardRow && (!keepAddress || item.replyAddress !== keepAddress)) removed.push(item);
            else {
                if (item.anchoredCardRow) hasAnchored = true;
                kept.push(item);
            }
        }
        if (!hasAnchored) records.delete(record);
        if (!removed.length) continue;
        record.items = kept;
        affected.push({ record, removed });
    }
    return affected;
}

export function conflictsStoredIdentity(item, id, includeLocator = true) {
    return id && ((item.historyId && item.historyId !== id) || (includeLocator && item.sourceHistoryId && item.sourceHistoryId !== id)
        || (item.storedHistoryId && item.storedHistoryId !== id));
}

// A page locator may precede the current revision or come from a projection without a Reply address.
const conflictsTimelineIdentity = (item, id) => conflictsStoredIdentity(item, id,
    Boolean(item.replyAddress) && item.sourceHistoryRevision === item.cardRowRevision);

/** An evolving line may remember where an older revision was read. Its current words must still belong to that id. */
export function matchesTimelineStoredRow(item, id, stem) {
    return Boolean(id && stem && rowAddressStem(item.replyAddress) === stem && !conflictsTimelineIdentity(item, id)
        && (item.historyId === id || item.storedHistoryId === id
            || item.sourceHistoryId === id && item.sourceHistoryRevision === item.cardRowRevision));
}

const sourceOrder = (incoming, current) => compareTimelineOrder(timelineTime(incoming), timelineTime(current));

/** One status slot per attempt. Only pending legacy rows adopt an ordinal, never as final evidence; an unnumbered status no later than another line is past. */
export function childEndingSlot(record, attempt, ts, current, summary, hasOwnAnswer) {
    const prefix = `subagent-lifecycle:${record.groupId}:`, legacy = `${prefix}unknown`, dedupeKey = attempt == null ? legacy : `${prefix}${attempt}`;
    const held = record.items.find(line => line.dedupeKey === dedupeKey);
    const others = record.items.filter(line => line !== held && line.dedupeKey?.startsWith(prefix));
    if (!summary.terminal && (!current || held?.childCause || attempt == null
            && others.some(line => !(sourceOrder(ts, line.sourceTs) > 0)))) return null;
    const pending = !held && current && others.find(line => line.dedupeKey === legacy && !line.childCause);
    if (pending && !(sourceOrder(pending.sourceTs, ts) > 0)) pending.dedupeKey = dedupeKey;
    if (!summary.terminal) return { dedupeKey };
    const before = held?.childCause, earlier = before && sourceOrder(ts, held.sourceTs) < 0;
    // A notice, task_done, stored record or repainted outcome tells an attempt's ending in any order. The newest stands and closes an open card; the other
    // lends only what it alone states: a stop's actor, lasting proof that a cut-short ending's answer was delivered or, if earlier, an unconfirmed delivery.
    const [ending, other] = earlier ? [before, summary.childCause] : [summary.childCause, before];
    const { cancel_origin, terminal_delivery, finalization_recovery, terminal_origin, subagent_event } = attempt != null && current && before ? other : {};
    const sameStop = subagent_event === 'cancelled' && ending.subagent_event === 'cancelled', unproven = !deliveredAnswerCause(ending);
    const proof = { finalization_recovery, terminal_origin, subagent_event };
    const lent = { ...(sameStop && ending.cancel_origin === undefined && cancel_origin && { cancel_origin }),
        ...(unproven && (deliveredAnswerCause({ ...ending, ...proof }) ? proof
            : earlier && !ending.terminal_delivery && terminal_delivery?.state && { terminal_delivery })) };
    const lends = Object.keys(lent).length > 0 || Boolean(earlier && current && !record.finished), timelineOnly = !current || Boolean(earlier && !lends);
    const result = held?.report?.preview || summary.report?.preview;  // told again over an earlier frame: its line's report, none of that frame's cause
    const retold = earlier && { ...Object.fromEntries(['error', ...Object.keys(summary.childCause)].map(key => [key])), ...(result && { result }), ...before };
    return { dedupeKey, timelineOnly, lentCause: lends ? { ...retold, ...lent } : null, childCauseTs: earlier && lends ? held.sourceTs : '',
        clearsChildPreview: !timelineOnly && !hasOwnAnswer && !held?.report && others.some(line => line.childCause) };
}

const addressedSystemRow = item => item?.replyRole === 'system' && (item.replyAddress || item.sourceHistoryId);
const pendingCardEdits = new WeakMap();

/** Keep only the newest unseen edit of a saved, unnumbered System slot. A later live or replayed row can supersede it. */
export function rememberPendingCardEdit(record, item, summary, rawTs) {
    if (!summary.pendingRow || summary.replyAddress || summary.replyRole !== 'system' || !addressedSystemRow(item)
        || Number.isSafeInteger(item.cardRowRevision) || Number.isSafeInteger(summary.cardRowRevision)
        || !(sourceOrder(rawTs, item.sourceTs) > 0)) return;
    const edits = pendingCardEdits.get(record) || new Map();
    const slot = item.dedupeKey, prior = edits.get(slot);
    if (!prior || sourceOrder(rawTs, prior.ts) > 0) edits.set(slot, { key: summary.pendingRow, ts: rawTs });
    pendingCardEdits.set(record, edits);
}

/** Pending keys live with the slot, not its DOM node: a pinned predecessor may leave the slot before confirmation. */
export function waitingCardEdits(record) {
    const edits = pendingCardEdits.get(record), keys = new Set();
    if (!edits?.size) return keys;
    const current = new Map(record.items.map(item => [item.dedupeKey, item]));
    for (const [slot, { key, ts }] of edits) {
        const item = current.get(slot);
        if (addressedSystemRow(item) && !Number.isSafeInteger(item.cardRowRevision) && sourceOrder(ts, item.sourceTs) > 0) keys.add(key);
        else edits.delete(slot);
    }
    return keys;
}

/** Whether a live card row must leave its current content in place, including when that row has an exact anchor. */
export function blocksLiveCardRowReplacement(item, summary, rawTs) {
    const revision = summary.cardRowRevision;
    if (Number.isSafeInteger(item.cardRowRevision)) return !Number.isSafeInteger(revision) || revision <= item.cardRowRevision;
    if (Number.isSafeInteger(revision) || !addressedSystemRow(item)) return false;
    const id = summary.storedHistoryId, stem = rowAddressStem(summary.replyAddress);
    return !id || !stem || !(sourceOrder(rawTs, item.sourceTs) > 0) || matchesTimelineStoredRow(item, id, stem);
}

/** Address equality alone is weaker than physical identity: two imported rows may share a short address. */
export function findTimelineSource(items, { replyAddress: address, storedHistoryId: id, pendingRow: pending }) {
    if (!address && !pending) return null;
    const stem = rowAddressStem(address);
    let atAddress = null, ambiguous = false;
    for (const item of items) {
        if (conflictsStoredIdentity(item, id)) continue;
        if (pending && pending === item.pendingRow) return item;
        if (!address || !item.replyAddress) continue;
        if (matchesTimelineStoredRow(item, id, stem)) return item;
        // A held frame without a receipt cannot borrow a saved row's identity.
        if (item.replyAddress === address && (!id || !(item.historyId || item.sourceHistoryId || item.storedHistoryId))
            && (!pending || id && !item.pendingRow)) {
            if (atAddress) ambiguous = true; else atAddress = item;
        }
    }
    return ambiguous ? null : atAddress;
}

const sameTimelineField = (item, key, value) => key === 'historyPosition' || key === 'evidenceRef'
    ? JSON.stringify(item[key]) === JSON.stringify(value) : item[key] === value;

function adoptTimelineHistory(record, item, summary, row, ts, key, occurrence) {
    const author = summary.replyAuthorLabel?.trim() ? summary : item;
    const reply = summary.replyAddress ? { replyAddress: summary.replyAddress, replyRole: summary.replyRole,
        replyAuthorLabel: author.replyAuthorLabel, replyAuthorDefault: author.replyAuthorDefault } : {};
    const update = { historyId: String(row.history_id), historyPosition: row.history_position ?? item.historyPosition,
        sourceTs: row.ts || item.sourceTs, ts: ts || item.ts, dedupeKey: key, ...occurrence, count: 1, ...reply,
        evidenceRef: summary.evidenceRef || item.evidenceRef, ...wordsOver(summary, item) };
    if (Object.entries(update).every(([k, value]) => sameTimelineField(item, k, value))) return false;
    const moved = !sameTimelineField(item, 'historyPosition', update.historyPosition) || item.sourceTs !== update.sourceTs;
    Object.assign(item, update);
    if (moved) sortBySource(record);
    return true;
}

export function mergeHistoricalTimelineItem(record, summary, row, ts, { anchor = null, anchoredRecords = null } = {}) {
    if (summary.visible === false || !(summary.headline || summary.body)) return false;
    const identity = String(row?.history_id || '');
    if (!identity) return false;
    if (summary.waitEpisode) {  // the same one row per wait kind as live
        const { changed, index, moved } = foldWaitRow(record, summary, { ts, sourceTs: row.ts || '', earliest: true });
        if (index === -1) placeLastBySource(record);
        else if (moved) sortBySource(record);
        return changed;
    }
    // A child's lifecycle is one evolving status, just as it is live. Its
    // authored progress keeps every source record, even when text and time match;
    // so does each delegated observation (`activity`), projected per seq at render.
    // The task's outcome (`task_done|`) is one line too, as live: a read inside the
    // post-task window projects it still finalizing, which is that line Working,
    // never a line of work, and a finished card takes nothing from it (live: closedPhase).
    const dedupeKey = String(summary.dedupeKey || ''), outcome = dedupeKey.startsWith('task_done|');
    if (outcome && !summary.terminal && record.finished) return false;
    const isCardRow = dedupeKey.startsWith('cardrow|'), lifecycle = dedupeKey.startsWith('subagent-lifecycle:');
    const evolving = summary.terminal || outcome || lifecycle || isCardRow;
    const activity = summary.activity ? { activity: summary.activity, attempt: summary.attempt } : {};
    const anchorAddress = isCardRow ? exactRowAnchorAddress(anchor) : '';
    const matchesAnchor = Boolean(anchorAddress && String(row?.row_address || '') === anchorAddress
        && summary.replyAddress === anchorAddress
        && (!anchor.history_id || identity === String(anchor.history_id)));
    let key = evolving ? summary.dedupeKey : `history:${identity}`;
    // A child's words and a thought keep their live occurrence alias beside the physical history
    // identity: history may precede live delivery, or adopt a line before it is redelivered.
    const occurrence = /^(subagent-line|reasoning):/.test(dedupeKey) ? { occurrenceKey: dedupeKey } : {};
    const source = { sourceHistoryId: identity, sourceHistoryRevision: summary.cardRowRevision,
        historyPosition: row.history_position };
    let item = record.items.find((entry) => entry.dedupeKey === key);
    if (!evolving) {
        item ||= findTimelineSource(record.items, { replyAddress: summary.replyAddress, storedHistoryId: identity })
            // Older live rows lack any locator. This compatibility path never claims a named row by words and time.
            || record.items.find((entry) => !entry.historyId && !entry.sourceHistoryId && !entry.storedHistoryId
                && !entry.pendingRow && !entry.replyAddress && (entry.occurrenceKey ?? entry.dedupeKey) === summary.dedupeKey
                && entry.sourceTs === row.ts);
        if (item) return adoptTimelineHistory(record, item, summary, row, ts, key, occurrence);
    }
    let anchoredCardRow = '';
    if (item && evolving) {
        // Source revision advances independently of live content: an older
        // fallback can yield to its canonical current row without rolling back
        // content, while stale sources cannot redirect an already newer locator.
        const existingPosition = item.historyPosition;
        const order = sourceOrder(row.ts, item.sourceTs);
        let rejected = false;
        let adoptAddress = false;
        let keepAddress = false;
        const sameSource = matchesTimelineStoredRow(item, identity, rowAddressStem(summary.replyAddress))
            || !item.replyAddress && item.storedHistoryId === identity && !conflictsTimelineIdentity(item, identity);
        if (Number.isSafeInteger(item.cardRowRevision)) {
            // Only a newer revision of this merge's review can enrich an equal receipt revision.
            const newerReview = summary.cardReview?.record_id && Number.isSafeInteger(summary.cardReview.revision)
                && (!item.cardReview || summary.cardReview.record_id === item.cardReview.record_id
                    && summary.cardReview.revision > item.cardReview.revision);
            adoptAddress = !newerReview && (adoptsCardRowAddress(item, summary) || isCardRow && sameSource
                && !item.replyAddress && hasHostRowAddress(summary.replyAddress) && summary.cardRowRevision === item.cardRowRevision);
            keepAddress = Boolean(newerReview && sameSystemCardRowRevision(item, summary)
                && hasHostRowAddress(item.replyAddress) && !hasHostRowAddress(summary.replyAddress));
            if (!Number.isSafeInteger(summary.cardRowRevision) || summary.cardRowRevision < item.cardRowRevision
                || summary.cardRowRevision === item.cardRowRevision && !newerReview && !adoptAddress) rejected = true;
        } else if (summary.timelineOnly || !summary.childCauseTs && !(outcome && summary.currentOutcome) && !Number.isSafeInteger(summary.cardRowRevision) && (order < 0 || order === 0
                && compareHistoryPosition(row.history_position, existingPosition) < 0)) {
            if (summary.childCause && enrichChildReport(item, summary, source)) return true;
            rejected = true;
        }
        // Explicit `around` navigation to an earlier System update keeps that exact row delivered on this
        // bounded page beside the coalesced current status, preserving the anchored item's keyed DOM node.
        if (rejected && matchesAnchor && item.replyAddress !== anchorAddress) {
            anchoredCardRow = key;
            key = `anchored:${identity}`;
            item = record.items.find((entry) => entry.dedupeKey === key) || null;
        } else if (!rejected && !adoptAddress && !keepAddress && anchorAddress
            && itemMatchesExactAnchor(item, anchor)
            && summary.replyAddress !== anchorAddress && detachAnchoredCardRow(item, key)) {
            anchoredRecords?.add(record);
            item = null;
        }
        if (item) {
            const sameAddressedRow = hasHostRowAddress(item.replyAddress) && summary.replyAddress === item.replyAddress
                && (sameSystemCardRowRevision(item, summary) || sameSource && summary.cardRowRevision === item.cardRowRevision);
            // A rejected content update can fill a locator without changing the displayed words or address.
            const keepReportSource = summary.childCause && item.report && (!summary.report || summary.childCauseTs);
            const sourceFits = !keepReportSource && (!rejected || (isCardRow
                ? (!item.replyAddress || sameAddressedRow) && !conflictsTimelineIdentity(item, identity)
                : !conflictsStoredIdentity(item, identity)));
            const sourceAdvanced = Number.isSafeInteger(summary.cardRowRevision)
                && (!Number.isSafeInteger(item.sourceHistoryRevision) || summary.cardRowRevision > item.sourceHistoryRevision);
            const adoptedSource = sourceFits && (!item.sourceHistoryId || adoptAddress || sourceAdvanced
                || sameAddressedRow && item.sourceHistoryId !== identity);
            if (adoptedSource && !keepAddress) Object.assign(item, source);
            if (adoptAddress) {
                item.replyAddress = summary.replyAddress;
                item.replyRole = summary.replyRole;
                item.replyWords = summary.replyWords;
                if (!sameSource || summary.replyAuthorLabel?.trim()) {
                    item.replyAuthorLabel = summary.replyAuthorLabel;
                    item.replyAuthorDefault = summary.replyAuthorDefault;
                }
                // A logical slot may take a canonical revision without confirming which pending write it came from.
                if (!sameSource) { item.pendingRow = undefined; item.storedHistoryId = undefined; }
                return true;
            }
            if (rejected) return adoptedSource;
            const keepSource = keepAddress || sameSource, keepClock = keepAddress || summary.childCauseTs;
            const author = (keepAddress || (sameSource && !summary.replyAuthorLabel?.trim())) ? item : summary;
            const update = { ...wordsOver(summary, item), cardRowRevision: summary.cardRowRevision,
                replyAddress: keepAddress ? item.replyAddress : summary.replyAddress,
                replyRole: keepAddress ? item.replyRole : summary.replyRole,
                replyAuthorLabel: author.replyAuthorLabel, replyAuthorDefault: author.replyAuthorDefault,
                pendingRow: keepSource ? item.pendingRow : undefined,
                storedHistoryId: keepSource ? item.storedHistoryId : undefined,
                cardReview: summary.cardReview || null, evidenceRef: summary.evidenceRef || null,
                sourceTs: keepClock ? (item.sourceTs || row.ts) : (row.ts || item.sourceTs),
                ts: keepClock ? (item.ts || ts) : ts,
                ...(keepClock || keepReportSource ? {} : source) };
            if (Object.entries(update).every(([k, value]) => sameTimelineField(item, k, value))) return adoptedSource;
            Object.assign(item, update);
            return true;
        }
    }
    if (anchoredCardRow) anchoredRecords?.add(record);
    const untitled = tx('Update', '', { passive: true });
    record.items.push({
        ...wordsOver(summary, { phase: 'working', headline: untitled, fullHeadline: untitled }),
        cardRowRevision: summary.cardRowRevision, replyAddress: summary.replyAddress, replyRole: summary.replyRole,
        replyAuthorLabel: summary.replyAuthorLabel, replyAuthorDefault: summary.replyAuthorDefault,
        cardReview: summary.cardReview || null, evidenceRef: summary.evidenceRef || null,
        ts: ts || '', sourceTs: row.ts || '', count: 1, dedupeKey: key, ...activity, ...occurrence,
        ...(anchoredCardRow ? { anchoredCardRow } : {}),
        ...(evolving ? source : { historyId: identity, historyPosition: row.history_position }),
        // A child's ending takes its row's id too: a slot that adopted an ordinal leaves its first key to the next one,
        // and the very row that ends the child may also be a line of its words.
        lineKey: (evolving && !isCardRow ? `terminal-${key}${lifecycle ? `-${identity}` : ''}`
            : `${anchoredCardRow ? 'anchored' : 'history'}-${identity}`).replace(/[^A-Za-z0-9_-]/g, '-'),
    });
    placeLastBySource(record);
    return true;
}

const sourceTimes = new WeakMap();
function sourceTime(item) {
    const raw = item.sourceTs || '', cached = sourceTimes.get(item);
    if (cached?.raw === raw) return cached.time;
    const time = timelineTime(raw);
    if (typeof raw === 'string' && /(?:Z|[+-]\d{2}:?\d{2})$/i.test(raw)) sourceTimes.set(item, { raw, time });
    return time;
}

// On millisecond ties, an absent position compares equal even when two other positions differ. That legacy order is
// not transitive. Only insert into a demonstrably ordered prefix with comparable ties; mixed or corrected lines keep
// the old stable sort, immediately, since replay also reads the order while adopting child answers.
function placeLastBySource(record) {
    const { items } = record, end = items.length - 1;
    const last = items[end], time = sourceTime(last);
    const compareTie = (a, b) => Number.isSafeInteger(a.historyPosition?.offset)
        && Number.isSafeInteger(b.historyPosition?.offset) ? compareHistoryPosition(a.historyPosition, b.historyPosition) : NaN;
    if (!Number.isFinite(time.ts)) return sortBySource(record);
    let before = end, priorTime;
    for (let i = 0; i < end; i += 1) {
        const at = sourceTime(items[i]);
        const priorOrder = priorTime ? compareTimelineOrder(at, priorTime) : 1;
        if (!Number.isFinite(at.ts) || priorOrder < 0 || (priorOrder === 0 && !(compareTie(items[i - 1], items[i]) <= 0)))
            return sortBySource(record);
        const order = compareTimelineOrder(at, time) || compareTie(items[i], last);
        if (Number.isNaN(order)) return sortBySource(record);
        if (order > 0 && before === end) before = i;
        priorTime = at;
    }
    if (before < end) items.splice(before, 0, items.pop());
}

export function sortBySource(record) {
    record.items.sort((a, b) => compareTimelineOrder(sourceTime(a), sourceTime(b))
        || compareHistoryPosition(a.historyPosition, b.historyPosition));
}

/** Each mounted node a released id removes, as [id, node]: the rows it renders
 * and the evolving lines that only locate their page by it (never a row stamp). */
export const historyStamps = root => [['[data-history-id]', 'historyId'], ['[data-source-history-id]', 'sourceHistoryId']]
    .flatMap(([selector, key]) => Array.from(root.querySelectorAll(selector), node => [node.dataset[key], node]));

/** The mounted history stamps of `feed` by id, and which of the `due` ids (those not retained) hold a node that is
 * protected: read before any row leaves, all in one layout. */
export function classifyHistoryStamps(feed, ids, retained, protect) {
    const byId = new Map();
    const due = new Set([...ids].filter(id => !retained.has(id)));
    const stamps = historyStamps(feed);
    for (const stamp of stamps) {
        const [id, node] = stamp;
        const sources = node.letterHistory;
        if (sources && id === node.dataset.historyId) {
            for (const source of sources.keys()) if (!retained.has(source)) sources.delete(source);
            // Keep the mounted part while another retained row draws it. Its Reply still names its own source.
            if (due.has(id) && sources.size) {
                const [next, position] = sources.entries().next().value;
                stampHistoryNode(node, next, position);
                stamp[0] = next;
            }
        }
        const key = stamp[0];
        if (!byId.has(key)) byId.set(key, []);
        byId.get(key).push(node);
    }
    return { byId, due, held: protect(stamps) };
}

/** Release ordinary rows in place; evicted Notes share one detached resource scope. No retained line is moved. */
export function retireHistoryNodes(ids, { byId, due, held }, pending, seen, { release, dispose, disposeLine }) {
    const released = new Set(), timelines = new Map();
    for (const id of ids) {
        if (due.has(id) && held.has(id)) { pending.add(id); continue; }
        pending.delete(id);
        if (!due.has(id)) continue;
        for (const node of byId.get(id) || []) {
            const wrapper = node.closest('.chat-bubble'), timeline = node.parentElement;
            if (!wrapper && timeline?.dataset.liveTimeline !== undefined && node.classList.contains('chat-live-line')) {
                if (!timelines.has(timeline)) timelines.set(timeline, new Set());
                timelines.get(timeline).add(node);
                continue;
            }
            if (node.dataset.letterPart) seen.delete(node.dataset.messageKey);
            release(node);
            if (wrapper?.isConnected && wrapper !== node && !wrapper.querySelector('.chat-gallery-item, .chat-file-item, .chat-quiz-card')) {
                release(wrapper);
            }
        }
        seen.delete(`history:${id}`);
        released.add(id);
    }
    const detached = timelines.keys().next().value?.ownerDocument.createDocumentFragment();
    for (const [timeline, lines] of timelines) {
        for (const line of lines) disposeLine(line);
        if (lines.size === timeline.childNodes.length) timeline.replaceChildren();
        for (const line of lines) detached.appendChild(line);
    }
    if (detached) {
        dispose(detached);
        // The shared disposal is done: drop the lines out of the detached fragment, so a line something
        // still retains (its fade, its evidence) keeps itself, never the whole retired batch with it.
        detached.replaceChildren();
    }
    return released;
}

/** An exact node's gesture or portalled menu holds it. A room's range still holds its nodes while WebKit is inert.
 *  `focus` false asks about the rest: its caller hands the keyboard on itself. */
export function historyNodeIsHeld(node, selection = node?.ownerDocument?.getSelection?.() ?? globalThis.getSelection?.(), retained, focus = true) {
    if (!node?.isConnected) return false;
    const { rowHeld, rowMenuOpen, rowPress, rowSwipe } = node.dataset || {};
    if (rowHeld === '1' || rowMenuOpen === '1' || rowPress === 'hold' || rowPress === 'lift' || rowSwipe === 'drag') return true;
    const active = focus && node.ownerDocument?.activeElement;
    if (active && node.contains(active)) return true;
    const live = selection?.isCollapsed ? null : selection;
    return Boolean((live?.rangeCount || retained?.length) && heldWithin(node, { selection: live }, retained));
}

/** A page can leave the rendered window only outside reading and held interactions. */
export function historyNodeIsProtected(node, viewport, selection = globalThis.getSelection?.()) {
    return historyNodeIsHeld(node, selection) || historyNodeOnScreen(node, viewport);
}

/** A rendered node intersecting the feed's viewport (or a band of it); a collapsed one has no boxes. A row asleep
 * (chat_row_sleep.js) shows nothing outside its own box, which stays laid out while what it holds is not: off the
 * screen, it answers for everything in it without laying that out. */
export function historyNodeOnScreen(node, viewport, bounds = viewport.getBoundingClientRect()) {
    if (!node?.isConnected || bounds.top >= bounds.bottom) return false;
    const row = node.closest?.('[data-laid]');
    if (row && row !== node && !historyNodeOnScreen(row, viewport, bounds)) return false;
    const rect = node.getBoundingClientRect();
    return rect.bottom > bounds.top && rect.top < bounds.bottom && Boolean(node.getClientRects().length);
}
