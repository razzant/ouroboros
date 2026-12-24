/** Owner-row receipts shared by live echoes and history. A projection never settles a send in this room. */
import { markIngressSaved } from './chat_activity.js';
import { ownerMessageBubble, ownerRowRoom } from './chat_history_replay.js';
import { tr } from './i18n.js';
import { markSwarmLabel } from './swarm_presentation.js';

export function createOwnerSendReceipts({ feed, chatId, unconfirmed, replies, composer, sessionId = '', write = (apply) => apply(),
    pending = new Map() }) {
    const local = row => !row.origin_projected && ownerRowRoom(row, chatId) === chatId;
    const onTheWay = new Map();  // a send's id → its bubble, while the bubble says it is pending

    // The bubble of a send that reached the host is an ordinary one; one the offline queue let go says so.
    function settleBubble(id, dropped = false) {
        const bubble = onTheWay.get(id || '');
        if (!bubble) return false;
        return write(() => {
            const note = bubble.querySelector('.msg-pending');
            if (!dropped) {
                bubble.classList.remove('pending');
                note?.remove();
            } else if (note) {
                note.dataset.pendingCode = 'chat.pending.not_delivered';
                note.textContent = tr('chat.pending.not_delivered', 'Not delivered — send again');
            }
            onTheWay.delete(id);
            return true;
        });
    }

    // The host's saved row settles both the kept copy and the model choice its message named (composer.js).
    function settle(row) {
        if (!local(row)) return;
        unconfirmed.settle(row);
        composer()?.settleNewWorkRow(row);
    }

    function mark(row) {
        return markIngressSaved(feed, row, ownerMessageBubble(feed, row, chatId));
    }

    function confirmRow(row) {
        const bubble = ownerMessageBubble(feed, row, chatId);
        const changed = markIngressSaved(feed, row, bubble) | markSwarmLabel(feed, row, bubble) | replies.adopt(row);
        settle(row);
        return changed;
    }

    // A send's outcome, heard at once away (custody) and in a hidden window (room_retire `hold` receipt), drawn on return:
    // the host's refusal, or its echo of the saved row (2A: a receipt of the user ROW, not a turn start: it settles the
    // bubble but does not retire `Sending…`; a linked typing frame, snapshot turn, routing receipt or conclusion does).
    // Another client's echo waits for history when a Project is left. Main behind another view, and the room in a
    // hidden window, keep listening and draw those echoes on return. Returns the own send's id.
    function outcome(msg, settleOnly = false) {
        if (msg.system_type === 'initialization_notice') {
            // The model it was sent on is no longer the room's: the pick made in this window does not stand either.
            if (msg.reason_code === 'model_choice_changed') composer()?.refuseNewWork(msg.client_message_id);
            // The server recognised a command rather than a path. It never accepts a command with this quote,
            // even on retry: keep the unsaved words, but the next message can already use the choice.
            if (msg.reason_code === 'peer_letter_reply_command') composer()?.releaseNewWork(msg.client_message_id);
            unconfirmed.refused(msg);  // its typed cause decides a copy's word (chat_attachments.js)
            return '';
        }
        const own = local(msg) && (msg.sender_session_id || '') === sessionId && (msg.client_message_id || '');
        if (own) {
            settleBubble(own);  // its `Sending…` learns the row (chat.js pendingSubmissions)
            const sent = pending.get(own);
            if (sent && msg.row_address) sent.rowAddress = msg.row_address;
        }
        if (settleOnly) { if (own) mark(msg); settle(msg); }
        return own;
    }

    return {
        local, settle, mark, confirm: confirmRow, outcome,
        sent(id, bubble) { if (id) onTheWay.set(id, bubble); },
        delivered: (id) => settleBubble(id),
        dropped: (id) => settleBubble(id, true),
        clear() { onTheWay.clear(); },
    };
}
