/** Owner-row receipts shared by live echoes and history. A projection never settles a send in this room. */
import { markIngressSaved } from './chat_activity.js';
import { ownerMessageBubble, ownerRowRoom } from './chat_history_replay.js';
import { markSwarmLabel } from './swarm_presentation.js';

export function createOwnerSendReceipts({ feed, chatId, unconfirmed, replies, composer, sessionId = '', delivered = () => {},
    pending = new Map() }) {
    const local = row => !row.origin_projected && ownerRowRoom(row, chatId) === chatId;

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
    // Another client's echo waits for history (away) or the return (hidden). Returns the own send's id.
    function outcome(msg, settleOnly = false) {
        if (msg.system_type === 'initialization_notice') {
            // The model it was sent on is no longer the room's: the pick made in this window does not stand either.
            if (msg.reason_code === 'model_choice_changed') composer()?.refuseNewWork(msg.client_message_id);
            unconfirmed.refused(msg);  // its typed cause decides a copy's word (chat_attachments.js)
            return '';
        }
        const own = local(msg) && (msg.sender_session_id || '') === sessionId && (msg.client_message_id || '');
        if (own) {
            delivered(own);  // its bubble no longer pending; its `Sending…` learns the row (chat.js pendingSubmissions)
            const sent = pending.get(own);
            if (sent && msg.row_address) sent.rowAddress = msg.row_address;
        }
        if (settleOnly) { if (own) mark(msg); settle(msg); }
        return own;
    }

    // A typing frame links the owner's submission to the turn. Only a state read settles Sending,
    // and only the live completion can ask for a preview.
    async function typing(msg, refresh, syncStatus) {
        const id = String(msg.client_message_id || '');
        if (!id) return;
        composer()?.suggestion.typing(msg);
        await refresh();
        if (pending.delete(id)) syncStatus();
    }

    return { local, settle, mark, confirm: confirmRow, outcome, typing };
}
