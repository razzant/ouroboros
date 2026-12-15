// Paints one room's status badge and fallback typing mark from current facts.
// History row writes stay synchronous and ordered while room-wide status and work-list updates wait for the outer write.
import { isForegroundLiveCard } from './chat_activity.js';
import { statusMarkHtml } from './status_mark.js';
import { ownStopPress, roomStatusView } from './work_status.js';

export function createChatStatus({ statusBadge, ws, hostStart, workState, liveCardRecords,
    pendingSubmissions, catchingUp, isAway, withStableViewport, paintRoomWork }) {
    let historyRoomUpdate = null, typingEl;

    function mountTyping(feed, idPrefix) {
        typingEl = feed.ownerDocument.createElement('div');
        // A per-instance id (Main's stays 'typing-indicator'): open chat columns never share one.
        typingEl.id = idPrefix === 'chat' ? 'typing-indicator' : `${idPrefix}-typing-indicator`;
        typingEl.className = 'chat-bubble assistant typing-bubble';
        typingEl.style.display = 'none';
        typingEl.innerHTML = statusMarkHtml('typing-mark', { shape: 'moving', hue: 'ink' });
        feed.appendChild(typingEl);
    }

    function updateRoomWork() {
        if (historyRoomUpdate) historyRoomUpdate.work = true;
        else paintRoomWork();
    }

    function setStatus({ kind, text, step = '', tone, mark, owner, amber, title = '' }) {
        // Replay frames never touch the badge; the outer history write paints it once.
        if (!statusBadge) return;
        statusBadge.className = `status-badge ${kind}`;
        statusBadge.textContent = text;
        statusBadge.title = title; // a failed boot step's cause, or the server-answers sentence; empty otherwise
        Object.assign(statusBadge.dataset, { tone, mark, owner: owner ? '1' : '', amber, step });
        updateRoomWork();
    }

    // The server's room under this client's own facts.
    function deriveChatStatus() {
        const state = workState();
        return roomStatusView(state, { connected: ws.isConnected ? ws.isConnected() : true,
            serverAnswers: ws.serverAnswersWhileDown?.() === true, catchingUp: catchingUp(),
            ready: hostStart.ready(),
            boot: hostStart.status().bootPhase,
            sending: pendingSubmissions.size > 0, stopping: ownStopPress(state, liveCardRecords) });
    }

    function setTypingIndicatorVisible(visible) {
        const display = visible ? '' : 'none';
        if (typingEl.style.display === display) return false;
        return withStableViewport(() => {
            typingEl.style.display = display;
            return true;
        });
    }

    // Active blocks host their own running indicator.
    function hasForegroundCard() {
        for (const record of liveCardRecords.values()) {
            if (isForegroundLiveCard(record) && !record.modelWaiting) return true;
        }
        return false;
    }

    function paintChatStatus() {
        const derived = deriveChatStatus();
        setStatus(derived);
        return setTypingIndicatorVisible(derived.mark === 'moving' && !hasForegroundCard());
    }

    // A room away draws no status: its paused socket view is no outage; it derives the status again on its return.
    function syncChatStatus() {
        if (isAway()) return false;
        if (historyRoomUpdate) {
            historyRoomUpdate.status = true;
            return false;
        }
        return paintChatStatus();
    }

    // The pager can apply a page inside a newest read. Both share one synchronous status paint and room-work scan.
    // Card state, wait editors and row placement still run in replay order. Scope this to one room and one write.
    function withHistoryRoomUpdate(write) {
        if (historyRoomUpdate) return write();
        const pending = historyRoomUpdate = { status: false, work: false };
        let complete = false;
        try {
            const result = write();
            complete = true;
            return result;
        } finally {
            // Earlier card changes survive a later row's failure. Reflect them without masking the draw error.
            try {
                if (pending.status || pending.work) withStableViewport(() => {
                    if (pending.status && !isAway()) paintChatStatus();
                    if (pending.work) paintRoomWork();
                });
            } catch (error) {
                if (complete) throw error;
                console.error('Status update after failed history draw', error);
            } finally {
                historyRoomUpdate = null;
            }
        }
    }

    return {
        mountTyping, syncChatStatus, updateRoomWork, withHistoryRoomUpdate,
        seedStatus() {
            const seed = deriveChatStatus();
            if (ws.isConnected?.()) setStatus(seed);
        },
        typingVisible: () => typingEl.style.display !== 'none',
        hideTypingIndicatorOnly: () => setTypingIndicatorVisible(false),
    };
}
