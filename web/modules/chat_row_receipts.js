// The host's receipt gives a live row its saved identity; a copy drawn from history owns its words and place.
// Only the exact pending key and the saved id + address stem join them. A receipt reads nothing and never settles Send.
import { fetchJson, withinRequestLifetime } from './api_client.js';
import { documentScope, provenScope } from './chat_preview.js';
import { conflictsStoredIdentity, historyNodeIsHeld, matchesTimelineStoredRow, pendingRowKey, rowAddressStem, sortBySource,
    waitingCardEdits } from './chat_history_replay.js';
import { bindInteractionRelease } from './selection_lifecycle.js';
import { updateLiveCardCount } from './task_phase_chip.js';
import { nameLetter, waitingLetters } from './peer_letter_card.js';

const FIELDS = ['row_address', 'stored_history_id', 'reply_author_label', 'reply_author_default', 'reply_excerpt_disabled',
    'room_revisions'];
const FIRST = 6_000, PAUSES = [9_000, 12_000, 15_000, 15_000, 15_000, 15_000, 15_000];
const BATCH = 32, KNOWN = 256, ASK_MS = 10_000;
const MAX_ASKS = PAUSES.length + 1;
const withReceipt = (msg, receipt) => ({ ...msg, ...Object.fromEntries(FIELDS.filter(f => receipt[f] != null).map(f => [f, receipt[f]])) });

export const isRowReceipt = (r) => typeof r?.pending_row === 'string' && r.pending_row.startsWith('pending:')
    && typeof r.row_address === 'string' && r.row_address.startsWith('row:');

/** The room's bounded receipt reader over its existing bubble and card owners. `adoptHistory(node, args)` places
 * the saved text on that very bubble, and `retire(node)` releases a redundant copy without forgetting history. */
export function createRowReceipts({ messagesDiv: feed, chatId, ws, onWs: on, isMyThread: thread, gone,
    withStableViewport: write, replies, chatMedia: media, rowMenu: menu, liveCardRecords: cards,
    patchTimelineItemAt: patchLine, applyPlacedRow, adoptHistory, retire, retainedRanges = () => null }) {
    const known = new Map();     // bounded cache for receipts that beat their live frame
    const ledger = new Map();    // unresolved keys, each checked on its own schedule while it has a consumer
    const bubbles = new Map();   // pending key -> weak bubble (text, living card or quiz)
    const history = new Map();   // mounted text id -> weak bubble; its saved inputs live with that bubble
    const saved = new WeakMap(), drewAt = new WeakMap();
    const deferred = new Map(); // two copies are both held; neither can be retired yet
    let order = 0, timer = null, scheduled = Infinity, flight = null, unbind = null;
    const pageScope = documentScope(globalThis.document);
    const scope = () => ws.servingProfileScope?.() || '';
    const proven = () => ws.foreignProfile?.() !== true && (!pageScope || pageScope === scope());
    const shown = () => !gone() && ws.paused !== true && ws.holding !== true && proven();
    const receiptFor = (msg) => {
        const note = known.get(msg?.pending_row);
        if (note?.scope !== scope()) return null;
        const receipt = note.receipt;
        // The live frame is addressed to this room; the receipt's chat_id is where the row was written.
        return !msg.task_id || !receipt.task_id || String(msg.task_id) === String(receipt.task_id) ? receipt : null;
    };
    const knownReceipt = (msg) => proven() && thread(msg) ? receiptFor(msg) : null;

    function complete(msg) {
        const key = pendingRowKey(msg);
        if (!key || !shown() || !thread(msg)) return msg;
        const receipt = receiptFor(msg);
        if (receipt) return withReceipt(msg, receipt);
        if (!ledger.has(key)) {
            const next = Date.now() + FIRST;
            const edit = msg.role === 'system' && msg.card_row && msg.card_row_id && !Number.isSafeInteger(msg.card_row_revision);
            ledger.set(key, { next, asks: 0, task: msg.task_id, ...(edit && { frame: msg, scope: scope() }) });
            schedule(next);
        }
        return msg;
    }

    const lineFor = (record, key) => record?.items?.find(line => line.pendingRow === key && (!line.replyAddress || deferred.has(key)));
    function cardPending(record, key) {
        const entry = ledger.get(key);
        if (entry) entry.card = new WeakRef(record); // also for a timeline whose render is deferred
    }
    function cardFor(key, task) { return ledger.get(key)?.card?.deref() || cards.get(task); }
    const waitingBubble = (key) => {
        const node = bubbles.get(key)?.deref();
        if (node?.isConnected && (!node.dataset.rowAddress || deferred.has(key))) return node;
        bubbles.delete(key);
        return null;
    };
    function forWaiting(visit) {
        if (!ledger.size) return;
        const byCard = new Map(), letters = waitingLetters(feed);
        for (const [key, entry] of ledger) {
            if (deferred.has(key)) continue;
            if (letters.has(key) || waitingBubble(key) || media.hasPendingRow?.(key)) { visit(key, entry); continue; }
            const record = cardFor(key, entry.task);
            if (record && !byCard.has(record)) {
                const keys = waitingCardEdits(record);
                for (const line of record.items) if (line.pendingRow && !line.replyAddress) keys.add(line.pendingRow);
                byCard.set(record, keys);
            }
            if (byCard.get(record)?.has(key)) visit(key, entry);
            else finish(key);
        }
    }

    function settleLine(record, item, receipt) {
        const stored = receipt.stored_history_id, stem = rowAddressStem(receipt.row_address);
        const author = receipt.reply_author_label?.trim() ? { replyAuthorLabel: receipt.reply_author_label,
            replyAuthorDefault: receipt.reply_author_default === true } : {};
        const twin = stored && stem && record.items.find(line => line !== item && matchesTimelineStoredRow(line, stored, stem)
            && (!Number.isSafeInteger(line.cardRowRevision) || !Number.isSafeInteger(item.cardRowRevision)
                || line.cardRowRevision === item.cardRowRevision));
        if (!twin) {
            // A pending revision kept its predecessor's page locator while it had no address of its own.
            const locator = item.sourceHistoryId || item.historyId;
            if (stored && locator && locator !== stored) {
                Object.assign(item, { sourceHistoryId: undefined, sourceHistoryRevision: undefined, historyPosition: undefined });
            }
            if (stored && item.historyId && item.historyId !== stored) item.historyId = undefined;
            Object.assign(item, { replyAddress: receipt.row_address, storedHistoryId: stored || undefined, ...author });
            patchLine(item, record);
            return true;
        }
        const expanded = record.expandedLineKeys;
        const children = Array.from(record.timelineEl?.children || []);
        const retained = retainedRanges();
        const held = (line) => historyNodeIsHeld(children.find(node => node.dataset.liveLineKey === line.lineKey), undefined, retained);
        const pendingHeld = held(item), savedHeld = held(twin);
        if (pendingHeld && savedHeld) {
            if (!item.replyAddress) {
                Object.assign(item, { ...author, replyAddress: twin.replyAddress, replyRole: twin.replyRole,
                    ...(twin.replyAuthorLabel?.trim() && { replyAuthorLabel: twin.replyAuthorLabel,
                        replyAuthorDefault: twin.replyAuthorDefault }), replyWords: twin.replyWords, storedHistoryId: stored });
                patchLine(item, record);
            }
            return null;
        }
        const savedWins = savedHeld || (!pendingHeld && expanded?.has(twin.lineKey) && !expanded?.has(item.lineKey));
        const keep = savedWins ? twin : item, drop = savedWins ? item : twin;
        const opened = expanded?.has(item.lineKey) || expanded?.has(twin.lineKey);
        const fallbackRead = twin.fullRef && twin.fullRef === item.fullRef && twin.fullField === item.fullField ? item : {};
        const read = twin.fetchedFull ? twin : fallbackRead.fetchedFull ? fallbackRead : {};
        Object.assign(keep, { ...twin, ...(!twin.replyAuthorLabel?.trim() && author),
            fetchedFull: read.fetchedFull, fetchedCause: read.fetchedCause, fetchedCauseBasis: read.fetchedCauseBasis,
            fullReadError: read.fetchedFull ? '' : twin.fullReadError || fallbackRead.fullReadError,
            historyId: twin.historyId, sourceHistoryId: twin.sourceHistoryId, sourceHistoryRevision: twin.sourceHistoryRevision,
            lineKey: keep.lineKey, pendingRow: item.pendingRow, storedHistoryId: stored });
        expanded?.delete(drop.lineKey);
        if (opened) expanded?.add(keep.lineKey);
        record.items.splice(record.items.indexOf(drop), 1);
        sortBySource(record);
        record._timelineDirty = true;
        updateLiveCardCount(record);
        patchLine(keep, record);
        return true;
    }

    function stampRow(node, receipt) {
        if (receipt.stored_history_id) node.dataset.storedHistoryId = receipt.stored_history_id;
        if (receipt.reply_excerpt_disabled) node.dataset.replyExcerptDisabled = '1';
        if (receipt.room_revisions && typeof receipt.room_revisions === 'object') {
            node.dataset.roomRevisions = JSON.stringify(receipt.room_revisions);
        }
        replies.stamp(node, receipt);
        replies.syncDerivedQuotes?.(node);
    }

    function textCopy(row) {
        const id = row.stored_history_id || row.history_id, stem = rowAddressStem(row.row_address);
        const node = id && history.get(id)?.deref();
        return stem && node?.isConnected && node.dataset.historyId === id && !conflictsStoredIdentity(node.dataset, id)
            && rowAddressStem(node.dataset.rowAddress) === stem
            ? node : null;
    }

    function settleBubble(node, twin, receipt) {
        if (!twin || twin === node) {
            if (node.dataset.rowAddress) return false; // an already confirmed row may outlive its history copy
            stampRow(node, receipt);
            return true;
        }
        const retained = retainedRanges();
        const held = (row) => media.holdsOverlay?.(row) || historyNodeIsHeld(row, undefined, retained);
        const liveHeld = held(node), twinHeld = held(twin);
        const args = saved.get(twin);
        if (liveHeld && twinHeld) {
            if (!node.dataset.rowAddress) {
                const confirmed = args[5].reply;
                // While both drawings are held, even the pending one can Reply. Its older displayed words cannot quote a passage.
                stampRow(node, { ...receipt, ...confirmed, reply_excerpt_disabled: confirmed.reply_excerpt_disabled
                    || confirmed.row_address !== receipt.row_address });
            }
            return null;
        }
        if (twinHeld || (!liveHeld && drewAt.get(twin) < drewAt.get(node))) {
            retire(node);
        } else {
            retire(twin);
            if (!node.dataset.rowAddress) stampRow(node, receipt);
            adoptHistory(node, args);
        }
        return true;
    }

    function confirmCardEdit(record, key, receipt) {
        const entry = ledger.get(key);
        if (!entry?.frame || entry.scope !== scope() || entry.card?.deref() !== record
            || (receipt.task_id && receipt.task_id !== entry.task) || !waitingCardEdits(record).has(key)) return false;
        // Apply the original frame with its exact confirmation through the room's placement and pin owner.
        return Boolean(applyPlacedRow?.(withReceipt(entry.frame, receipt)));
    }

    function apply(receipt, key = receipt.pending_row) {
        const active = globalThis.document?.activeElement;
        const changed = Boolean(write(() => {
            const letters = waitingLetters(feed).get(key);  // every part this one row states
            if (letters) {
                for (const note of letters) nameLetter(note, receipt, replies);
                finish(key);
                return true;
            }
            const confirmed = media.confirmRow?.(receipt);
            const twin = textCopy(receipt);
            // Only a merge explicitly deferred by its owner returns null. No text twin is an ordinary save.
            const fallback = confirmed !== null && twin ? media.adoptFallback?.(saved.get(twin)[5].reply, twin) : false;
            const node = waitingBubble(key);
            const record = cardFor(key, receipt.task_id), line = lineFor(record, key);
            const landed = confirmed === null || fallback === null ? null : fallback || confirmed || (node ? settleBubble(node, twin, receipt)
                : line ? settleLine(record, line, receipt) : confirmCardEdit(record, key, receipt));
            if (landed === null) {
                const first = !deferred.has(key);
                deferred.set(key, { receipt, scope: scope() });
                unbind ||= feed.ownerDocument && bindInteractionRelease(feed, interactionReleased);
                return first;
            }
            finish(key);
            return landed;
        }));
        if (active?.isConnected && globalThis.document.activeElement !== active) active.focus?.({ preventScroll: true });
        if (changed) menu.refresh?.();
        return changed;
    }

    function take(receipt) {
        if (!shown()) return false;
        const key = receipt.pending_row;
        if (known.get(key)?.scope === scope()) return false; // a late repeat cannot overwrite history's newer words
        known.delete(key);
        known.set(key, { receipt, scope: scope() });
        if (known.size > KNOWN) known.delete(known.keys().next().value);
        const changed = apply(receipt);
        // A hold delays merging DOM copies, never incurs more lookup traffic for an already known save.
        const entry = ledger.get(key);
        if (entry && deferred.has(key)) entry.next = Infinity;
        return changed;
    }

    function interactionReleased() {
        if (!shown() || !deferred.size) return;
        for (const [key, note] of deferred) {
            if (note.scope === scope()) apply(note.receipt, key);
            else finish(key);
        }
    }

    // A saved media frame can arrive after its history text has already been drawn, even when the save came first.
    function mediaDrawn(row) {
        if (!shown() || (!textCopy(row) && !media.hasSavedTwin?.(row))) return;
        const stored_history_id = row.stored_history_id || row.history_id;
        const proof = { pending_row: row.pending_row, row_address: row.row_address, stored_history_id, task_id: row.task_id };
        apply(proof, proof.pending_row || `stored|${stored_history_id}|${rowAddressStem(proof.row_address)}`);
    }

    // The weak saved source is recorded even if no pending frame has arrived yet. No per-history-row feed walk,
    // and no history row keeps a collection of pending nodes alive.
    function drew(node, args) {
        const { pendingRow, rowAddress, historyId } = node.dataset;
        if (pendingRow && !rowAddress && (args || node.matches('.chat-card-bubble') || node.querySelector('.chat-quiz-card'))) {
            if (!drewAt.has(node)) drewAt.set(node, ++order);
            bubbles.set(pendingRow, new WeakRef(node));
        }
        const opts = args?.[5];
        if (!historyId || !rowAddress || historyId !== opts?.historyId || rowAddress !== opts.reply?.row_address) return;
        if (!drewAt.has(node)) drewAt.set(node, ++order);
        if (history.get(historyId)?.deref() !== node) history.set(historyId, new WeakRef(node));
        if (!(saved.get(node)?.[5]?.readOrder > opts.readOrder)) saved.set(node, Array.from(args));
    }

    function finish(key) {
        if (deferred.delete(key) && !deferred.size) stopWatching();
        ledger.delete(key);
        bubbles.delete(key);
        if (!ledger.size) clearTimer();
    }
    function released(node) {
        const { pendingRow, historyId } = node.dataset || {};
        if (bubbles.get(pendingRow)?.deref() === node || (pendingRow && node.matches?.('[data-reply-tile]'))) {
            finish(pendingRow);
        }
        if (history.get(historyId)?.deref() === node) history.delete(historyId);
    }
    function releaseCard(record) {
        if (!ledger.size) return;
        for (const key of waitingCardEdits(record)) if (ledger.get(key)?.card?.deref() === record) finish(key);
        for (const item of record.items) if (item.pendingRow && ledger.get(item.pendingRow)?.card?.deref() === record) {
            finish(item.pendingRow);
        }
    }

    function clearTimer() { clearTimeout(timer); timer = null; scheduled = Infinity; }
    function stopWatching() { unbind?.(); unbind = null; }
    function suspend() { clearTimer(); flight?.abort(); stopWatching(); }
    function schedule(next) {
        if (!shown() || flight || !(next < scheduled)) return;
        clearTimer();
        scheduled = next;
        timer = setTimeout(ask, Math.max(0, next - Date.now()));
    }
    function arm() {
        let next = Infinity;
        for (const entry of ledger.values()) next = Math.min(next, entry.next);
        schedule(next);
    }

    async function ask() {
        timer = null; scheduled = Infinity;
        if (flight || !shown()) return;
        const now = Date.now(), due = [];
        forWaiting((key, entry) => { if (entry.next <= now) due.push(key); });
        const controller = flight = new AbortController();
        try {
            for (let at = 0; at < due.length; at += BATCH) {
                if (!shown() || controller.signal.aborted) break;
                const keys = due.slice(at, at + BATCH).filter(key => ledger.has(key) && !deferred.has(key));
                if (keys.length) await read(keys, controller.signal);
            }
        } finally { flight = null; arm(); }
    }

    async function read(keys, signal) {
        const serving = scope(), socket = ws.ws;
        const evidence = keys.map(key => ledger.get(key)?.evidence);
        const query = new URLSearchParams({ chat_id: String(chatId) });
        for (const key of keys) query.append('pending', key);
        let body;
        try {
            body = await withinRequestLifetime(transport => fetchJson(`/api/chat/receipts?${query}`,
                { cache: 'no-store', signal: transport }), { signal, lifetimeMs: ASK_MS });
        } catch {}
        if (signal.aborted || !shown() || scope() !== serving || ws.ws !== socket) return;
        const after = Date.now();
        for (const [index, key] of keys.entries()) {
            const entry = ledger.get(key);
            if (!entry || deferred.has(key)) continue; // the socket may have confirmed a save while this read was out
            const pause = entry.asks < MAX_ASKS ? PAUSES[entry.asks++] ?? Infinity : Infinity;
            entry.next = entry.evidence === evidence[index] ? after + pause : 0;
        }
        if (!body || (pageScope && provenScope(body.profile_scope) !== pageScope)) return;
        // This endpoint already proved visibility in query.chat_id. Its receipt describes the physical row,
        // not the requested room; only this result's still-pending requested keys can use that proof.
        const asked = new Set(keys);
        for (const receipt of Array.isArray(body.receipts) ? body.receipts : []) {
            if (isRowReceipt(receipt) && asked.has(receipt.pending_row) && ledger.has(receipt.pending_row)) take(receipt);
        }
    }

    // Resume the initial series without resetting spent tries. After exhaustion only new related history or a
    // deliberate gesture on the row can ask again (once): those hints cannot make a row addressable themselves.
    function soon() {
        if (!shown()) return;
        forWaiting((_, entry) => { if (!entry.asks) entry.next = 0; });
        interactionReleased();
        arm();
    }
    function checkPending(row) {
        const key = row?.dataset?.pendingRow, entry = ledger.get(key);
        if (!shown() || !entry || !row.isConnected || row.dataset.rowAddress || deferred.has(key)) return;
        entry.next = 0;
        schedule(0);
    }
    function readHistory(rows) {
        if (!ledger.size) return;
        const waiting = new Map();
        forWaiting((key, entry) => {
            const slot = key.slice(8, key.lastIndexOf('#')); // stream and physical room/time are only lookup hints
            if (!waiting.has(slot)) waiting.set(slot, []);
            waiting.get(slot).push(entry);
        });
        if (!waiting.size) return;
        const fresh = new Map();
        for (const row of rows) {
            const id = row.history_id, stem = rowAddressStem(row.row_address);
            if (!id || !stem) continue;
            const slot = `${id.split(':', 1)[0]}:${stem.slice(4)}`;
            if (waiting.has(slot)) fresh.set(slot, `${id}:${row.row_address}`);
        }
        for (const [slot, evidence] of fresh) for (const entry of waiting.get(slot)) {
            if (entry.evidence === evidence) continue;
            entry.evidence = evidence;
            // Ask now for a first or exhausted lookup. Keep a regular retry's own turn; if its read is
            // in flight, it will see the changed evidence on return and cover it once if still pending.
            if (!entry.asks || entry.next === Infinity) {
                entry.next = 0;
                schedule(0);
            }
        }
    }

    on('chat_row_saved', receipt => isRowReceipt(receipt) && thread(receipt) && take(receipt));
    on('open', soon);
    on('connection_profile', soon); // an open event precedes the server's profile proof
    on('close', suspend);
    return {
        complete, drew, released, cardPending, releaseCard, knownReceipt, checkPending, readHistory, mediaDrawn, interactionReleased, suspend,
        shown: soon,
        destroy() { suspend(); for (const map of [known, ledger, bubbles, history, deferred]) map.clear(); },
    };
}
