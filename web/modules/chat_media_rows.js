// Row identity for media deliveries. The visible owner is a tile or a standalone bubble, never an album as a whole.
// Live and replay paint through chat_media.js; the room's shared receipt ledger supplies saves that arrived first.
import { historyNodeIsHeld, rowAddressStem, stampHistoryNode } from './chat_history_replay.js';

export const mediaAddress = (row) => typeof row?.row_address === 'string' ? row.row_address : '';
export const mediaPending = (row) => typeof row?.pending_row === 'string' ? row.pending_row : '';
const TILE = '[data-reply-tile]';
const agrees = (a, b, key) => a?.[key] == null || b?.[key] == null || String(a[key]) === String(b[key]);
const sameTask = (a, b) => agrees(a, b, 'task_id');
const sameRoomRow = (a, b) => sameTask(a, b) && agrees(a, b, 'chat_id');
const savedFields = ['row_address', 'stored_history_id', 'reply_author_label', 'reply_author_default',
    'reply_excerpt_disabled', 'room_revisions'];
// The index retains row facts and DOM identity, not another copy of the delivered media bytes.
const frameFields = [...savedFields, 'history_id', 'history_position', 'pending_row', 'chat_id', 'task_id', 'role',
    'source', 'sender_label', 'ts', 'caption', 'text_placeholder'];
function factsOf(row, fields) {
    const facts = Object.fromEntries(fields.filter(key => row?.[key] != null).map(key => [key, row[key]]));
    if (facts.reply_author_label) facts.reply_author_default = row.reply_author_default === true;
    return facts;
}
const stored = (row) => row?.history_id || row?.stored_history_id || '';

export function stampMediaFacts(node, frame) {
    if (frame.stored_history_id) node.dataset.storedHistoryId = frame.stored_history_id;
    if (frame.reply_excerpt_disabled) node.dataset.replyExcerptDisabled = '1';
    if (frame.room_revisions && typeof frame.room_revisions === 'object') {
        node.dataset.roomRevisions = JSON.stringify(frame.room_revisions);
    }
}

/** `apply` stamps in place; `retire` uses the layout owner. `holdsOverlay` checks the opener inside a row. */
export function createMediaRows({ apply, retire, knownReceipt, holdsOverlay, hasPayload, isPlaying, retainedRanges = () => null }) {
    const keys = new Map();
    let rows = new WeakMap(), order = 0;
    const names = (frame, node) => [stored(frame) && `id:${stored(frame)}`, mediaPending(frame) && `pending:${mediaPending(frame)}`,
        mediaAddress(frame) && `address:${mediaAddress(frame)}`, node.dataset.cardId && `widget:${node.dataset.cardId}`].filter(Boolean);

    function forget(node) {
        const found = rows.get(node);
        if (!found) return;
        for (const name of names(found.frame, node)) {
            const group = keys.get(name);
            group.delete(node);
            if (!group.size) keys.delete(name);
        }
        rows.delete(node);
    }

    // `frame` carries only metadata; history can improve the facts of an earlier drawing, while a repeated live
    // frame can add its pending alias but cannot replace the already-written row's data.
    function note(node, frame, { authoritative = Boolean(frame.history_id), saved = false } = {}) {
        const prior = rows.get(node);
        const next = factsOf(frame, frameFields);
        const values = !prior ? next : authoritative || saved ? { ...prior.frame, ...next } : { ...next, ...prior.frame };
        forget(node);
        const entry = { frame: values, order: prior?.order ?? ++order };
        rows.set(node, entry);
        for (const name of names(values, node)) {
            if (!keys.has(name)) keys.set(name, new Set());
            keys.get(name).add(node);
        }
        if (values.history_id) stampHistoryNode(node, values.history_id, values.history_position);
        if (!prior || authoritative || saved || savedFields.some(key => values[key] !== prior.frame[key])) apply(node, values);
    }

    function find(frame) {
        const pending = mediaPending(frame), id = stored(frame), address = mediaAddress(frame);
        const match = (name, accept, compatible = sameRoomRow) => {
            for (const node of keys.get(name) || []) {
                const other = rows.get(node).frame;
                if (compatible(frame, other) && (!accept || accept(other))) return node;
            }
            return null;
        };
        if (pending) {
            // The room admitted this frame or receipt; the exact key names the physical append, even when
            // the live frame's chat_id names its placement and the receipt's chat_id names where it was written.
            const exact = match(`pending:${pending}`, null, sameTask);
            if (exact || !address) return exact;
        }
        if (id) {
            const stem = rowAddressStem(address);
            const exact = match(`id:${id}`, other => !stem || !mediaAddress(other) || rowAddressStem(mediaAddress(other)) === stem);
            if (exact) return exact;
        }
        // Known, different physical rows may have identical addresses; count neither as a copy of the other.
        return address ? match(`address:${address}`, other => !id || !stored(other)) : null;
    }

    function complete(frame) {
        const pending = mediaPending(frame);
        const receipt = pending && !mediaAddress(frame) && knownReceipt(frame);
        return receipt && mediaPending(receipt) === pending && mediaAddress(receipt).startsWith('row:') && sameTask(frame, receipt)
            ? { ...frame, ...factsOf(receipt, savedFields) } : frame;
    }

    function hasPendingRow(key) {
        for (const node of keys.get(`pending:${key}`) || []) if (node.isConnected && !node.dataset.rowAddress) return true;
        return false;
    }

    function findSaved(frame, accept) {
        const id = stored(frame), stem = rowAddressStem(mediaAddress(frame));
        if (!id || !stem || frame.stored_history_id && frame.stored_history_id !== id) return null;
        for (const node of keys.get(`id:${id}`) || []) {
            const other = rows.get(node).frame;
            // The address stem names the physical chat, even when this frame's chat_id names its placement.
            if ((!other.stored_history_id || other.stored_history_id === id) && sameTask(frame, other)
                    && rowAddressStem(mediaAddress(other)) === stem && (!accept || accept(node))) return node;
        }
        return null;
    }

    const held = (node, retained, selection) => Boolean(node?.isConnected
        && (holdsOverlay(node) || historyNodeIsHeld(node, selection, retained)));
    // One exact saved drawing may be only a caption. It cannot suppress the first payload for that row.
    const canEnrich = (frame, node) => !hasPayload(node) && findSaved(frame, other => other === node) && !findSaved(frame, hasPayload);
    function hasSavedTwin(frame) {
        const first = findSaved(frame);
        return Boolean(first && findSaved(frame, other => other !== first));
    }
    const payloadRank = node => hasPayload(node) ? (isPlaying(node) ? 2 : 1) : 0;

    // History can name the row without supplying playable bytes (e.g. live MPEG). Keep the media node and
    // give it the history locator. Only retirement of the text waits for its reader to let go.
    function adoptFallback(frame, copy) {
        const node = findSaved(frame, hasPayload);
        if (!node) return false;
        if (copy && held(copy, retainedRanges())) return null;
        note(node, frame);
        if (copy) retire(copy);
        return true;
    }

    // A save can address a held drawing now. The room's release handler owns the remaining DOM merge.
    function confirmReceipt(receipt) {
        const pending = mediaPending(receipt);
        if (!mediaAddress(receipt).startsWith('row:')) return false;
        const node = (pending && find({ ...receipt, row_address: '', stored_history_id: '' })) || findSaved(receipt);
        if (!node) return false;
        const card = node.dataset.cardId || node.dataset.cardPublicationCopy;
        const copy = findSaved(receipt, other => other !== node);
        if (node.dataset.rowAddress && (!copy || !findSaved(receipt, other => other === node))) return false;
        const live = rows.get(node), history = copy && rows.get(copy);
        // When both copies were already addressed, the first indexed one may be the replay. Its facts still win.
        const [initial, saved] = history && live.frame.history_id && !history.frame.history_id ? [history, live] : [live, history];
        const frame = { ...initial.frame, ...factsOf(receipt, savedFields), ...saved?.frame };
        if (pending) frame.pending_row = pending;
        if (receipt.reply_excerpt_disabled) frame.reply_excerpt_disabled = true;
        const retained = retainedRanges(), selection = node.ownerDocument.getSelection?.();
        const liveHeld = held(node, retained, selection), copyHeld = held(copy, retained, selection);
        const editor = copy && card && (node.dataset.cardId ? node : copy.dataset.cardId ? copy : null);
        const preference = copy ? payloadRank(node) - payloadRank(copy) : 0;
        const keepLive = !copy || (preference ? preference > 0 : liveHeld === copyHeld ? live.order < history.order : liveHeld);
        const keeper = editor || (keepLive ? node : copy), leaving = copy && (keeper === copy ? node : copy);
        // Editors and the best media stay where they are. A held spare gets Reply now and leaves on release.
        if (leaving && (leaving === node ? liveHeld : copyHeld)) {
            if (!node.dataset.rowAddress) note(node, { ...frame, history_id: undefined, history_position: undefined }, { saved: true });
            return null;
        }
        note(keeper, frame, { saved: true });
        if (leaving) retire(leaving);
        return true;
    }

    return { note, find, complete, confirm: confirmReceipt, adoptFallback, hasPendingRow, canEnrich, hasSavedTwin,
        hasCard: id => keys.has(`widget:${id}`),
        release(root) {
            forget(root);
            for (const node of root.querySelectorAll?.(`.chat-bubble, ${TILE}`) || []) forget(node);
        },
        reset() { rows = new WeakMap(); keys.clear(); },
    };
}
