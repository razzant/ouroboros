// Paints one room's status badge and its typing bubble from current facts, and grows the first answer out of that bubble.
// History row writes stay synchronous and ordered while room-wide status and work-list updates wait for the outer write.
import { isForegroundLiveCard } from './chat_activity.js';
import { TEXT_TYPES } from './chat_reply_excerpt.js';
import { patchChromeAttribute, patchChromeText, refreshScopedChrome } from './i18n.js';
import { measure } from './layout_batch.js';
import { motionMs, play, reducedMotion, rowsRide, rowsStand, sheetTiming } from './motion.js';
import { SETTLED_QUIZ_STATES } from './question_presentation.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { ownStopPress, roomStatusView } from './work_status.js';

// ↓: navigation, coalesced remote activity (not a live region), and busy/Retry for the present read (style.css).
export function paintLatestButton(button, dot, { visible, busy, retry, newActivity }) {
    if (button.classList.contains('visible') !== visible) button.classList.toggle('visible', visible);
    const label = busy ? 'Loading latest messages…' : retry ? 'Retry loading latest messages'
        : newActivity ? 'New activity — scroll to latest message' : 'Scroll to latest message';
    patchChromeAttribute(button, 'aria-label', label);
    patchChromeAttribute(button, 'title', label);
    patchChromeAttribute(button, 'aria-busy', String(busy));
    if (dot && dot.hidden !== !newActivity) dot.hidden = !newActivity;
    refreshLatestLabels(button);
}

export function refreshLatestLabels(button) {
    refreshScopedChrome(button, 'aria-label');
    refreshScopedChrome(button, 'title');
}

export function createChatStatus({ statusBadge, ws, hostStart, workState, liveCardRecords,
    pendingSubmissions, catchingUp, isAway, withStableViewport, paintRoomWork, stood = () => {} }) {
    let historyRoomUpdate = null, typingEl, typing = '';  // the shape the bubble shows, '' while it is hidden
    let dots = null;    // the bubble's box as it was last drawn, and where its mark stands in it
    let waited = false;  // it stands for his words: the first row that answers them may grow out of it, and no other
    const fresh = new Set();  // the rows this very task has put into the feed: what an earlier frame has shown grows out of nothing

    function mountTyping(feed, idPrefix) {
        typingEl = feed.ownerDocument.createElement('div');
        // A per-instance id (Main's stays 'typing-indicator'): open chat columns never share one.
        typingEl.id = idPrefix === 'chat' ? 'typing-indicator' : `${idPrefix}-typing-indicator`;
        typingEl.className = 'chat-bubble assistant typing-bubble';
        typingEl.style.display = 'none';
        typingEl.innerHTML = statusMarkHtml('typing-mark', { shape: 'moving', hue: 'ink' });
        feed.appendChild(typingEl);
    }

    /** What `row` goes before: the bubble stays last in the room's own column. History draws no arrival. */
    function typingUnder(row) {
        if (!historyRoomUpdate && row.parentNode !== typingEl.parentNode) {
            fresh.add(row);
            queueMicrotask(() => fresh.clear());
        }
        return typingEl;
    }

    function updateRoomWork() {
        if (!historyRoomUpdate) paintRoomWork();
    }

    function setStatus({ kind, text, wordSource = text, wordCatalog, step = '', stepSource,
        tone, mark, owner, amber, title = '', titleSource = null, titleCatalog }) {
        // Replay frames never touch the badge; the outer history write paints it once.
        if (!statusBadge) return;
        const className = `status-badge ${kind}`;
        if (statusBadge.className !== className) statusBadge.className = className;
        const data = statusBadge.dataset;
        for (const [key, value] of Object.entries({ tone, mark, owner: owner ? '1' : '', amber, step })) {
            if (data[key] !== value) data[key] = value;
        }
        patchChromeText(statusBadge, text, wordCatalog, wordSource);
        patchChromeAttribute(statusBadge, 'title', titleSource, title, titleCatalog);
        statusBadge.statusTitle = step || wordCatalog ? {
            source: step ? (stepSource ? `${wordSource} · ${stepSource}` : null) : wordSource,
            code: wordCatalog,
        } : null;
        updateRoomWork();
    }

    // The server's room under this client's own facts.
    function deriveChatStatus() {
        const state = workState();
        // stay() precedes resume(): the room's paused view hides both facts even on a healthy page socket.
        const socket = ws.socket ?? ws;
        return roomStatusView(state, { connected: socket.isConnected ? socket.isConnected() : true,
            serverAnswers: socket.serverAnswersWhileDown?.() === true, catchingUp: catchingUp(),
            ready: hostStart.ready(),
            boot: hostStart.status().bootPhase,
            sending: pendingSubmissions.size > 0, stopping: ownStopPress(state, liveCardRecords) });
    }

    function paintTyping({ shape, answer, waits = false }) {
        // Directly over the bubble: with another row between, it has not come where the dots stood.
        if (waited && fresh.has(answer) && answer.nextElementSibling === typingEl) queueMicrotask(() => growOutOfDots(answer));
        waited = waits;
        if (shape === typing) return false;
        typing = shape;
        return withStableViewport(() => {
            const mark = typingEl.firstElementChild;
            if (shape) paintStatusMark(mark, { shape, hue: 'ink' });
            typingEl.style.display = shape ? '' : 'none';
            if (shape && mark) measure(() => ({ width: typingEl.offsetWidth, height: typingEl.offsetHeight, markLeft: mark.offsetLeft + typingEl.clientLeft, markTop: mark.offsetTop + typingEl.clientTop }), (box) => { dots = box; });
            return true;
        });
    }

    /**
     * The first answer to his words grows out of the dots that stood for them. The row lies in its place, whole, from its
     * first frame, and its box opens from theirs: no word waits for it, and the feed's place stays its reading owner's.
     * Where the feed has just followed it to its end, what stands above, and what the row holds, rides up from where it
     * stood (never the row itself: drawn past the feed's end it would lengthen what is followed). The dots melt over an
     * answer's first words; a card's chip sets out from them, so they are its own from the start. Until it stands
     * (`data-growing`) nobody has read it (project_read_state.js, read_ahead.js); a landing or a hand on the feed has it
     * stand at once (motion.js `rowsStand`), and then the room's read is offered (`stood`).
     */
    function growOutOfDots(row) {
        const feed = row.parentNode, doc = row.ownerDocument, win = doc.defaultView;
        if (feed) rowsStand(feed);
        if (!feed || !dots?.width || doc.hidden || reducedMotion(win) || row.closest('[inert], [data-covered]')) return;
        const view = feed.getBoundingClientRect(), at = row.getBoundingClientRect(), look = win.getComputedStyle(row);
        const end = typing ? typingEl.getBoundingClientRect().bottom : at.bottom;  // the dots may go on under it for another work
        const by = feed.scrollTop + feed.clientHeight < feed.scrollHeight - 1 ? 0 : Math.max(0, Math.min(feed.scrollTop, end - at.top - dots.height));
        const left = look.direction === 'rtl' ? at.right - dots.width : at.left, top = at.top + by;  // where they stood
        if (!at.height || top >= view.bottom || top + dots.height <= view.top) return;
        const chip = row.querySelector('[data-live-phase]'), own = chip?.querySelector('.status-mark'), mark = own?.getClientRects().length ? own.getBoundingClientRect() : null;
        const parts = [...row.children].filter((part) => part.getClientRects().length);
        for (let above = row.previousElementSibling; by && above; above = above.previousElementSibling) {
            const box = above.getBoundingClientRect();
            if (box.height && box.bottom + by <= view.top) break;
            if (box.height) parts.push(above);
        }
        const picture = mark || !row.classList.contains('chat-bubble') ? null : typingEl.cloneNode(true);
        if (picture) {
            picture.removeAttribute('id');
            Object.assign(picture, { className: 'typing-picture', ariaHidden: 'true' }).style.display = '';
            row.append(picture);
            parts.push(picture);
        }
        const { close: ms, ease } = sheetTiming(win), round = `round ${look.borderTopLeftRadius}`, held = row.style.overflow;
        const tracks = [], go = (el, ...frames) => tracks.push(play(el, frames, ms, { easing: ease })), home = { transform: 'none' };
        row.style.overflow = 'hidden';
        row.setAttribute('data-growing', '');
        // The row's own shape all the way, its shadow only at the very end: outside it from the start, the moving corners
        // would be square and its upper edge would run ahead of what it holds.
        go(row, { clipPath: `inset(${by}px ${at.right - left - dots.width}px ${at.height - by - dots.height}px ${left - at.left}px ${round})` },
            { clipPath: `inset(0px 0px 0px 0px ${round})`, offset: 0.99 }, { clipPath: `inset(-32px -32px -32px -32px ${round})` });
        if (by) for (const part of parts) go(part, { transform: `translateY(${by}px)` }, home);
        if (mark) go(chip, { transform: `translate(${left + dots.markLeft - mark.left}px, ${at.top + dots.markTop - mark.top}px)` }, home);
        tracks.push(play(picture, [{ opacity: 1 }, { opacity: 0 }], motionMs('--motion-fade', win), { easing: 'ease', fill: 'forwards' }));
        const stand = () => {
            row.removeAttribute('data-growing');
            row.style.overflow = held;
            picture?.remove();
            tracks.forEach((track) => track?.cancel());
            stood();
        };
        rowsRide(feed, stand);
        // Its own end, unless something else had it stand: then another may ride already.
        const ended = () => { if (row.hasAttribute('data-growing')) rowsStand(feed); };
        if (tracks[0]) tracks[0].finished.then(ended, ended); else rowsStand(feed);
    }

    /**
     * What the typing bubble shows, '' for nothing (`shape`), whether it `waits` for an answer to the owner's last message,
     * and the first row that is one (`answer`; looked for while his words wait). Under that message it stands for his
     * words: while they are sent, then while the work that answers them (it names the message, or the message's receipt
     * names it) has put no words, question or card below them. Another work's card never hides it, and it moves only while that work does.
     * Words whose own row doubts their delivery have none until a work names them. Work that answers no message here
     * shows it only where no card runs.
     */
    function typingShape(moving) {
        const below = [];
        let message = typingEl.previousElementSibling;
        for (; message; message = message.previousElementSibling) {
            if (!message.classList.contains('user')) below.push(message);
            else if (!message.dataset.declaredAuthor) break;  // a program's letter is not his message
        }
        const { clientMessageId: id, rowAddress: address } = message?.dataset || {};
        // The running work his words were handed to: the host holds it to an answer.
        const receipt = message?.querySelector('.msg-routing-annotation')?.dataset;
        const reader = receipt?.annotationAction === 'mailbox_delivery'
            && ['delivered', 'read'].includes(receipt.annotationStatus) && receipt.annotationTask;
        // The row itself doubts that his words arrived (chat_attachments.js): nobody is known to have them.
        const doubted = message?.querySelector('[data-ingress-unconfirmed], [data-unconfirmed-action], [data-ingress-saved="unconfirmed"]');
        const works = workState().works || [];
        const own = works.filter((work) => work.episode?.live
            && (id && work.client_message_id === id || reader && work.episode.task_id === reader));
        const moves = (work) => work.mark === 'moving';
        // A question's card names its work inside the row, and speaks for it until it is settled.
        const asks = (card) => (card && !SETTLED_QUIZ_STATES.includes(card.dataset.state) ? card.dataset.taskId : '');
        const speaker = (row) => row.dataset.taskId || asks(row.querySelector('.chat-quiz-card'));
        const answers = (row) => TEXT_TYPES.has(row.dataset.systemType || '')
            && own.some((work) => work.episode.task_id === speaker(row))
            || address && row.querySelector('.chat-quote[data-derived="1"]')?.dataset.address === address;
        const sent = id && !doubted && pendingSubmissions.get(id)?.queued === false, waits = Boolean(sent || own.length);
        const answer = (waits || waited && fresh.size) && below.findLast(answers);
        if (waits && !answer) return { waits, shape: moving && (sent || own.some(moves)) ? 'moving' : 'still' };
        // A work that has answered needs no bubble under its own words, and a send in doubt is no work.
        const others = !(own.length || doubted) || works.some((work) => moves(work) && !own.includes(work));
        return { answer, shape: moving && others && !hasForegroundCard() ? 'moving' : '' };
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
        return paintTyping(typingShape(derived.mark === 'moving'));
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
        mountTyping, typingUnder, syncChatStatus, updateRoomWork, withHistoryRoomUpdate,
        // The markup's Connecting… is already overlay chrome; a language payload is not a connection observation.
        retranslateStatus: () => { if (statusBadge?.dataset.tone) syncChatStatus(); },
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
        typingVisible: () => Boolean(typing),
    };
}
