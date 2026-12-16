// Paints one room's status badge and fallback typing mark from current facts.
// History row writes stay synchronous and ordered while room-wide status and work-list updates wait for the outer write.
import { isForegroundLiveCard } from './chat_activity.js';
import { measure } from './layout_batch.js';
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
        if (!historyRoomUpdate) paintRoomWork();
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

    // A page inside a newest read shares its viewport. Finish synchronous row draws as the pager asks for them;
    // only the inner pins wait for the final typing bubble and room-work labels, before the outer anchor is restored.
    function withHistoryRoomUpdate(write) {
        if (historyRoomUpdate) return write();
        const pending = historyRoomUpdate = { status: false, activity: false, pins: [] };
        let result, failed;
        try {
            result = withStableViewport(() => {
                // A later row can fail after earlier cards changed. Still place their status and scroll.
                let value;
                try { value = write(); } catch (error) { failed = { error }; }
                try {
                    if (pending.status && !isAway()) paintChatStatus();
                    paintRoomWork();
                } catch (error) {
                    if (failed) console.error('Status update after failed history draw', error);
                    else failed = { error };
                }
                for (const pin of pending.pins) measure(...pin);
                return value;
            }, { remoteContent: () => pending.activity });
        } catch (error) {
            if (!failed) throw error;
            console.error('Status or viewport update after failed history draw', error);
        } finally {
            historyRoomUpdate = null;
        }
        if (failed) throw failed.error;
        return result;
    }

    return {
        mountTyping, syncChatStatus, updateRoomWork, withHistoryRoomUpdate,
        historyUpdating: () => Boolean(historyRoomUpdate),
        noteHistoryActivity: () => { historyRoomUpdate.activity = true; },
        measureTimelinePin(read, apply) {
            if (historyRoomUpdate) historyRoomUpdate.pins.push([read, apply]);
            else measure(read, apply);
        },
        seedStatus() {
            const seed = deriveChatStatus();
            if (ws.isConnected?.()) setStatus(seed);
        },
        typingVisible: () => typingEl.style.display !== 'none',
        // During replay, a temporary hide can clamp the feed and move an inner timeline's reading place.
        hideTypingIndicatorOnly: () => historyRoomUpdate ? syncChatStatus() : setTypingIndicatorVisible(false),
    };
}
