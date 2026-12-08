// Chat timeline ordering, keyed item reconciliation and reading anchors.
// These helpers own no history source, navigation or task authority.
import { adoptsCardRowAddress, timelineReadFields } from './chat_history_replay.js';
import { foldWaitRow } from './task_checkpoints.js';
import { measure } from './layout_batch.js';
import { appendDelegatedItem, reconcileDelegatedItems } from './delegated_activity.js';
import { isStoreMigrating } from './api_client.js';
import { tr, tx } from './i18n.js';
import { replaceScrollFade, restoreFocusWithoutReveal } from './scroll_fade.js';
import { compareTimelineOrder } from './chat_timeline_order.js';

// A feed holding only chrome has no conversation: the history control, the typing
// indicator, Main's empty-state greeting and an ephemeral notice (Restart
// complete). The loading state and the greeting share this one rule.
export const feedIsEmpty = messages => Array.from(messages.children).every(node =>
    node.classList.contains('chat-load-older') || node.classList.contains('typing-bubble')
    || node.classList.contains('chat-empty-welcome') || node.dataset.ephemeral === '1');

const GAP_NOTE = 'Some saved history is not loaded. Shown messages may have gaps.';
const FAILED_NOTICE = 'Some saved history could not be loaded.';
const APPROXIMATE_NOTICE = 'Saved position could not be restored exactly.';

/**
 * History chrome only; the chat instance retains navigation and reading state.
 *
 * `Load more history` only ever loads OLDER messages and shows only while there are older ones, including those a newer
 * read revealed behind the reader's chain (owner decisions 2026-09-14, 2026-10-05). Whether a newer page is cached is a
 * fact about the bounded page cache, not about what the reader can see, so it never drives this button: a released newer
 * page returns through a positive gesture at an unambiguous island edge, and the floating scroll-to-latest button
 * remains the only return-to-present control.
 * What happened to the window (a read failed, a return could not land exactly) is news: the page's one notice
 * (`notify(text, kind)`, toast.js) tells it once per episode, only while the room is the one shown (`isVisible`), and
 * withdraws it when the room is left or covered (`hideNotice`) or the episode ends. The fact itself, its explanation and
 * its Retry stay at the feed's older edge for as long as they are true, as do the states (a gap, the beginning, a store
 * being upgraded, a project list it cannot read).
 */
export function createHistoryControls(messagesDiv, {
    notify = null, archive = null, others = [], isVisible = () => messagesDiv.isConnected && messagesDiv.offsetParent !== null,
} = {}) {
    const doc = messagesDiv.ownerDocument;
    const root = doc.createElement('div');
    root.className = 'chat-load-older';
    const button = doc.createElement('button');
    button.type = 'button';
    button.className = 'chat-load-older-btn ui-hit-area';
    const note = doc.createElement('span');
    note.className = 'chat-load-older-note';
    const gapNote = doc.createElement('span');
    gapNote.className = 'chat-history-gap';
    gapNote.hidden = true;
    root.append(button, note, gapNote);
    // The recent-window read is the chat's own request, not a pager page, so its in-flight and failed states are carried
    // here and drawn by the same control (issue #1102: an empty feed under a green header read as a dead app).
    let recent = null;
    // Per kind of event: its episode open, told in it, its notice while shown (a failure's ends on a read that is no failure).
    const episodes = { failed: { words: FAILED_NOTICE }, approximate: { words: APPROXIMATE_NOTICE } };
    // The room's other notices (the archive's restore, Main's Panic list) keep the same rules: `owed`, `announce`, `hide`.
    const extra = [archive, ...others].filter(Boolean);
    const hideNotice = () => { for (const ep of Object.values(episodes)) { ep.notice?.dispose?.(); ep.notice = null; } extra.forEach(x => x.hide?.()); };
    const settle = (ep, open) => { if (!open) { ep.notice?.dispose?.(); ep.told = false; ep.notice = null; } ep.open = open; };
    function showNotice() {
        const owed = Object.entries(episodes).filter(([, ep]) => ep.open && !ep.told);
        if (typeof notify !== 'function' || doc.hidden || !(owed.length || extra.some(x => x.owed)) || !isVisible()) return;
        for (const [kind, ep] of owed) { ep.told = true; ep.notice = notify(tx(ep.words), kind); }
        extra.forEach(x => x.announce(notify));
    }
    return {
        olderButton: button,
        showNotice,
        hideNotice,
        destroy() { hideNotice(); archive?.dispose(); },
        // Only an EMPTY feed (or a failure already on screen) gets the loading state: an ordinary refresh never puts
        // chrome over a painted transcript; a migrating store read again is still `waiting` for its publication.
        beginRecent() {
            if (recent?.error || feedIsEmpty(messagesDiv)) {
                recent = { loading: true, waiting: recent?.waiting || isStoreMigrating(recent?.error) };
            }
            return Boolean(recent);
        },
        // A failure is shown where the loading state was; elsewhere the reader keeps the transcript they have.
        endRecent(error = null, partial = false, page = null) { recent = error ? { error, partial } : null; archive?.recent(partial ? null : error, page); },
        recentFailed: () => Boolean(recent?.error && !recent.partial && !isStoreMigrating(recent.error)),
        render(snapshot, coverage = {}, approximate = false) {
            const retry = (!recent?.partial && recent?.error) || snapshot.error;
            const archiveNote = archive?.refusalNote(retry);
            const error = archiveNote ? retry : recent?.error || snapshot.error;
            const migrating = isStoreMigrating(error);
            const hydrating = Boolean(recent?.loading);
            const loading = hydrating || Boolean(snapshot.loading);
            const changedView = error?.body?.reason_code === 'history_view_changed';
            const incomplete = coverage.gaps === true;
            const emptyLoading = hydrating && feedIsEmpty(messagesDiv);
            const gapText = incomplete ? tr('history.gap', GAP_NOTE) : '';
            // The state at the edge: an upgrading store or the archive's refusal (the gap beside them), else the gap or
            // the beginning; an empty feed still loading says only its loading state.
            const edgeState = emptyLoading ? '' : gapText || (!error && !hydrating && coverage.complete ? 'Beginning of saved history' : '');
            const stateText = migrating ? 'Saved history is being upgraded…' : archiveNote || edgeState;
            const failed = Boolean(error) && !migrating && !archiveNote;
            if (failed || !loading) settle(episodes.failed, failed);  // an upgrade or the archive's refusal ends it too
            settle(episodes.approximate, Boolean(approximate));
            showNotice();
            // The edge keeps the event's explanation while it is true, beside its Retry.
            const edgeText = (failed ? [tx(FAILED_NOTICE), approximate && tx(APPROXIMATE_NOTICE)]  // translated where made,
                : [approximate && tx(APPROXIMATE_NOTICE), stateText]).filter(Boolean).join(' ');  // as the notice's words are
            const separateGap = Boolean(gapText) && !emptyLoading && !edgeText.includes(gapText);
            // A grown room's exhausted chain offers the way on (it rebases to the present); a chain a navigation
            // began ends at its older end: ↓ is the way to the present.
            const buttonHidden = migrating || (!retry && !snapshot.canOlder
                && !(coverage.horizonGap && !snapshot.away) && !hydrating);
            const fields = [
                [button, { textContent: hydrating ? 'Loading saved history…' : loading ? 'Loading…'
                    : changedView ? 'Refresh history' : retry ? 'Retry loading messages' : 'Load more history',
                    disabled: loading, hidden: buttonHidden }],
                [note, { textContent: edgeText, hidden: !edgeText }],
                [gapNote, { textContent: separateGap ? gapText : '', hidden: !separateGap }],
                [root, { hidden: buttonHidden && !edgeText && !separateGap }],
            ];
            archive?.offer(button, buttonHidden || loading ? null : retry);
            for (const [node, values] of fields) {
                for (const [key, value] of Object.entries(values)) if (node[key] !== value) node[key] = value;
            }
            if (hydrating) root.setAttribute('aria-busy', 'true'); else root.removeAttribute('aria-busy');
            if ((snapshot.initialized || error || hydrating) && !root.isConnected) messagesDiv.prepend(root);
            root.classList.toggle('has-gaps', !migrating && (incomplete || Boolean(error)));
            // For ↓, each read of the present by its own error, whichever note heads the edge: `failed`, one it retries where
            // the reader is (the room's newest, or the pager's `latest`); else `waiting`, one the migrating store refused.
            const latest = snapshot.retryDirection === 'latest', latestWaits = latest && isStoreMigrating(snapshot.error);
            const failedRead = Boolean(recent?.error && !recent.partial && !isStoreMigrating(recent.error)) || latest && !latestWaits;
            const waiting = !failedRead && (isStoreMigrating(recent?.error) || Boolean(recent?.waiting) || latestWaits);
            // `note`: what the window says of itself, its event's words first (the room's read state, not its paint).
            const told = failed ? FAILED_NOTICE : error ? stateText : edgeState;
            const noteText = approximate ? [error && told, APPROXIMATE_NOTICE].filter(Boolean).join(' ') : told;
            return { ...coverage, complete: Boolean(coverage.complete && !error), error: Boolean(error), failed: failedRead, waiting,
                note: noteText, truncated_by: incomplete ? ['unloaded'] : [] };
        },
    };
}

/**
 * The Main chat's live-card bound (issue #135). Main never runs destroy(), so its
 * live task cards would accumulate for the whole session. Past `cap` cards BEYOND
 * the population the last full rebuild produced, the next history sync replays
 * durable history instead of folding into the existing cards - the transaction a
 * reconnect already runs. The bound is RELATIVE because a history window mints
 * cards itself (summary rows, progress rows, lineage rows) and can exceed the cap
 * on its own; an absolute cap would rebuild on every later sync.
 *
 * Only the sync that STARTED with the arm up may consume it. A window fetched
 * before the arm went up cannot answer for the cards that raised it: rebuilding
 * from it would drop the newest cards and clear the arm without ever replaying a
 * window that contains them. The three moments a sync passes through are therefore
 * distinct: begin() before its fetch, beginReplay() when its SYNCHRONOUS replay
 * starts (no live frame can interleave after that), and settle() when it lands.
 * An arm raised between the first two came from live cards this window never saw
 * and survives the rebuild; one raised during the replay came from the window's own
 * rows and is answered by the floor that same rebuild sets.
 *
 * Accepted residual, shared with every rebuild the chat has always run (reconnect,
 * first load, Load older): cards minted after a rebuild's fetch left are replaced by
 * that rebuild and come back with their task's next frame or the next sync. A sync
 * that already started armed does not re-arm on them: carrying a dirty bit across an
 * armed rebuild would rebuild again after every busy rebuild, a storm by time where
 * the relative floor removed the storm by size.
 */
export function createLiveCardBound(cap) {
    let armed = false, floor = 0, inherited = false, raisedInFlight = false;
    return {
        isArmed: () => armed,
        observe(size) { if (size > floor + cap) armed = true; },
        begin() { inherited = armed; raisedInFlight = false; return inherited; },
        beginReplay() { raisedInFlight = armed && !inherited; },
        settle({ rebuilt, size }) { if (rebuilt) { armed = raisedInFlight; floor = size; } },
    };
}

/**
 * perf2 P4 follow-up (double-fetch fix): the debounced post-completion resync
 * behind chat.js's scheduleHistorySync. Finished transitions REPLAYED by
 * syncHistory itself (pass 1 suppressed task summaries, pass 2 / terminal-
 * resolution finishLiveCard) must NOT schedule the resync: those rows just
 * arrived from the canonical history response, so the 700ms refetch was
 * re-downloading the whole window after EVERY history load (Main bootstrap,
 * project open, Load-older, reconnect rebuild). A LIVE completion — a WS
 * frame arriving outside any replay — must keep scheduling a REAL fetch
 * [GPT#12]: a lost task_done is healed only by refetching.
 */
export function createHistoryResyncScheduler({
    isReplayActive, run, debounceMs = 700,
    setTimer = (fn, ms) => setTimeout(fn, ms), clearTimer = (id) => clearTimeout(id),
}) {
    let timer = null, why = null;  // `why`: the tags of the first schedule the pending run serves (its read's record)
    return {
        /**
         * @param {boolean} keepPending an armed full rebuild is a DEADLINE, not a
         * best-effort refetch: it is the transaction a reconnect runs, and the live-card
         * bound (issue #135) is only a bound if it actually happens. While one is armed,
         * a later completion must not push the pending run out again — completions
         * arriving faster than the debounce would otherwise starve it for as long as the
         * traffic lasts, which is exactly the busy session the bound exists for. The
         * deadline has a second hole the caller closes: a run that lands while an older
         * history request is still in flight only JOINS it, spending the timer on a
         * window fetched before the arm, so the caller re-arms when such a run settles
         * with the bound still armed.
         */
        schedule(keepPending = false, tags = null) {
            if (isReplayActive()) return false;
            if (timer != null) {
                if (keepPending) return true;
                clearTimer(timer);
            } else why = tags;
            timer = setTimer(() => { timer = null; run(why); }, debounceMs);
            return true;
        },
        cancel() { if (timer != null) { clearTimer(timer); timer = null; } },
    };
}

/**
 * Insert a top-level timeline node chronologically while keeping typing last.
 * Equal timestamps use saved position, then arrival order; timestamp-free nodes append.
 * (Moved from chat.js — that module sits at its byte ceiling.)
 */
// A focused text control keeps its own caret; Chromium mirrors it into the
// document Selection, so clearing and rebuilding document ranges around a
// timeline move collapses that caret (a typed wait-picker draft lost its
// selection on every reconnect). While such a control is focused, the document
// ranges are that mirror: leave them alone and restore the control's caret.
function textControlCaret(active) {
    const tag = String(active?.tagName || active?.nodeName || '').toUpperCase();
    if (tag !== 'INPUT' && tag !== 'TEXTAREA') return null;
    try {
        const { selectionStart, selectionEnd, selectionDirection } = active;
        if (selectionStart == null || selectionEnd == null) return null;
        return { selectionStart, selectionEnd, selectionDirection: selectionDirection || 'none' };
    } catch {
        return null; // input types without a caret (number, email, ...) throw on read
    }
}

function restoreTextControlCaret(active, caret) {
    if (!caret || typeof active?.setSelectionRange !== 'function') return;
    try {
        active.setSelectionRange(caret.selectionStart, caret.selectionEnd, caret.selectionDirection);
    } catch {
        // The control changed type or lost its value between capture and restore.
    }
}

/** The focus, caret and selection a move of mounted nodes would lose, kept to give back after it. Reading the
 * selection lays the page out in Chromium: a write that moves nothing keeps nothing. */
export function keepSelection(doc) {
    const active = doc?.activeElement;
    const caret = textControlCaret(active);
    const selection = caret ? null : doc?.getSelection?.();
    const ranges = Array.from({ length: selection?.rangeCount || 0 }, (_, index) => {
        const range = selection.getRangeAt(index);
        return [range.startContainer, range.startOffset, range.endContainer, range.endOffset];
    });
    const endpoints = ranges.length === 1 && selection.anchorNode && selection.focusNode
        ? [selection.anchorNode, selection.anchorOffset, selection.focusNode, selection.focusOffset] : null;
    return { active, caret, selection, ranges, endpoints };
}

const intactRange = ([start, , end]) => start.isConnected && end.isConnected;
export function restoreSelection(doc, scope, { active, caret, selection, ranges, endpoints }, partial = false) {
    if (active && scope.contains?.(active) && doc.activeElement !== active) restoreFocusWithoutReveal(active);
    if (caret) restoreTextControlCaret(active, caret);
    const connected = partial ? ranges.filter(intactRange) : ranges.every(intactRange) ? ranges : [];
    if (!connected.length) return;
    if (endpoints && typeof selection.setBaseAndExtent === 'function') return selection.setBaseAndExtent(...endpoints);
    selection.removeAllRanges();
    for (const [start, from, end, to] of connected) {
        const range = doc.createRange();
        range.setStart(start, from); range.setEnd(end, to); selection.addRange(range);
    }
}

export function insertTimelineNode(messages, node, typing = null, kept = null) {
    let before = null;
    if (node?.dataset?.ts) {
        const children = messages?.children || [];
        for (let index = 0; index < children.length; index += 1) {
            const child = children[index];
            if (child === node || child === typing) continue;
            if (compareTimelineOrder(child.dataset, node.dataset) > 0) {
                before = child;
                break;
            }
        }
    }
    const target = before || (typing?.parentNode === messages ? typing : null);
    if (node.parentNode === messages && node.nextElementSibling === target) return { before };
    const doc = messages.ownerDocument;
    // Only a mounted row that moves can lose the focus, caret or selection in it; a new row is just inserted. A page
    // that moves many rows passes the selection it read once (`kept`).
    const saved = node.isConnected ? kept || keepSelection(doc) : null;
    if (target) messages.insertBefore(node, target);
    else messages.appendChild(node);
    if (saved) restoreSelection(doc, node, saved);
    return { before };
}

// Small, bounded projection used to decide whether an existing live-card
// mutation actually changed its connected presentation. Timeline rows and
// review groups report their own changes, so this never serializes a whole card.
export function captureLiveCardProjection(record) {
    const root = record?.root;
    if (!root?.isConnected) return null;
    return [
        root.parentNode, root.previousElementSibling, root.className,
        root.dataset?.finished, root.dataset?.expanded, root.dataset?.subagentRole,
        record.phaseEl?.hidden, record.phaseEl?.className, record.phaseEl?.textContent,
        record.titleEl?.textContent, record.activityEl?.textContent,
        record.metaEl?.innerHTML, record.countEl?.hidden, record.countEl?.textContent,
        record.summaryButtonEl?.querySelector?.('[data-live-when]')?.textContent,
        record.phaseEl?.dataset?.chipTone, record.toggleEl?.textContent,
        record.disclosureEl?.getAttribute?.('aria-expanded'),
        root.querySelector?.('.chat-live-actions')?.innerHTML || '',
    ];
}

export function liveCardProjectionChanged(before, record) {
    const after = captureLiveCardProjection(record);
    if (!before || !after) return before !== after;
    return before.some((value, index) => value !== after[index]);
}

// The expanded state belongs to the card's one disclosure, the "Details" button; the summary band
// above it is reading content and states nothing (a Main portal hides the button: work_portal.js).
// Its word stays, the install's (its lines' Details code); `aria-expanded` and the turned chevron say open or closed.
export function syncLiveCardToggle(record) {
    if (!record?.toggleEl) return;
    const expanded = record.root.dataset.expanded === '1';
    const text = tr('chat.live.details', 'Details');
    const ariaExpanded = expanded ? 'true' : 'false';
    if (record.toggleEl.textContent !== text) record.toggleEl.textContent = text;
    if (record.disclosureEl && record.disclosureEl.getAttribute('aria-expanded') !== ariaExpanded) {
        record.disclosureEl.setAttribute('aria-expanded', ariaExpanded);
    }
}

// Incremental timeline DOM writes share the Chat viewport boundary but own no
// scroll state. Keeping them here also keeps the byte-capped instance factory
// focused on event projection rather than HTML replacement mechanics.
function timelineItemForAnchor(record, anchor) {
    if (!anchor?.lineKey) return null;
    const owner = anchor.cardChain?.[0]?.taskId;
    if (owner && record.groupId && owner !== record.groupId) return null;
    // Mounted keys preserve focus/selection in one session; the row or evolving
    // lifecycle identity survives a fresh card built from saved history.
    if (anchor.lineHistoryId) return record.items.find(item => item.historyId === anchor.lineHistoryId) || null;
    if (anchor.lineLifecycleKey) return record.items.find(item => item.dedupeKey === anchor.lineLifecycleKey) || null;
    return record.items.find(item => item.lineKey === anchor.lineKey) || null;
}

/** A card timeline's scroll before a write: whether it rests at its end, where it is, its newest line. A timeline shows
 * only while its card is expanded or its episode open (style.css `.chat-live-timeline`); hidden, it shows no scroll, focus
 * or selection to keep (null: a selection left inside it is not restored), and reading its box would lay out a row
 * that sleeps (chat_row_sleep.js) on its own. */
export function timelineScroll(record) {
    const el = record.timelineEl;
    if (record.root?.dataset?.expanded !== '1' && !el.parentElement?.open) return null;
    return { pinned: el.scrollHeight - el.scrollTop - el.clientHeight <= 24, top: el.scrollTop, newest: el.lastElementChild };
}

export function createLiveCardTimelineRenderer({ withStableViewport, buildTimelineItemHtml, isReplayActive = () => false }) {
    // Remember generated markup, not the enhanced DOM: a timestamp update must
    // not undo markdown controls or replace a body the reader has selected.
    const rendered = new WeakMap();
    const markup = (node) => node.outerHTML ?? node.nodeValue;
    const remember = (node) => {
        rendered.set(node, markup(node));
        for (const child of Array.from(node.childNodes || [])) remember(child);
        return node;
    };
    const patchNode = (current, next) => {
        const source = markup(next);
        if (rendered.get(current) === source) return false;
        if (markup(current) === source) {
            remember(current);
            return false;
        }
        if (current.nodeType !== next.nodeType || current.nodeName !== next.nodeName) {
            current.parentNode.replaceChild(remember(next), current);
            return true;
        }
        if (current.nodeType !== 1) {
            current.nodeValue = next.nodeValue;
        } else {
            const keptOutput = current.matches?.('.chat-live-line-body-full') && next.matches?.('.chat-live-line-body-full');
            for (const attr of Array.from(current.attributes)) {
                if (!next.hasAttribute(attr.name) && !attr.name.startsWith('data-scroll-')
                    && !(keptOutput && ['tabindex', 'role', 'aria-label'].includes(attr.name))) current.removeAttribute(attr.name);
            }
            for (const attr of Array.from(next.attributes)) {
                if (current.getAttribute(attr.name) !== attr.value) current.setAttribute(attr.name, attr.value);
            }
            const children = Array.from(next.childNodes);
            children.forEach((child, index) => {
                const own = current.childNodes[index];
                if (own) patchNode(own, child);
                else current.appendChild(remember(child));
            });
            while (current.childNodes.length > children.length) current.lastChild.remove();
        }
        rendered.set(current, source);
        return true;
    };
    const defer = (record) => {
        if (!isReplayActive() && (!record?.isSubagent || record.root?.dataset?.expanded === '1')) return false;
        record._timelineDirty = true;
        return true;
    };
    const nodeFor = (item, record) => {
        const doc = record.timelineEl?.ownerDocument || globalThis.document;
        const wrapper = doc.createElement('div');
        wrapper.innerHTML = buildTimelineItemHtml(item, record).trim();
        return wrapper.firstElementChild;
    };
    // Where a timeline is scrolled before a write changes it, and the selection it keeps. A caller that changes many
    // cards measures theirs at once (`render(record, { scroll, kept })`: a page and its release); a timeline whose
    // scroll an earlier write of this batch still owes keeps the state that write read.
    const owed = new WeakMap();
    const render = (record, before = null) => {
        if (defer(record)) return false;
        record._timelineDirty = false;
        reconcileDelegatedItems(record); // replay, page release and reorders re-project per seq
        return withStableViewport(() => {
            const el = record.timelineEl;
            const at = owed.get(el) || before || { scroll: timelineScroll(record) };
            const { scroll } = at;
            const byKey = new Map(Array.from(el.children).map((node) => [node.dataset.liveLineKey, node]));
            const saved = scroll ? at.kept || keepSelection(el.ownerDocument) : null;
            let changed = false;
            let moved = false;
            record.items.forEach((item, index) => {
                const next = nodeFor(item, record);
                if (!next) return;
                const current = byKey.get(String(item.lineKey || ''));
                const node = current || remember(next);
                const before = innerBox(current);
                if (current) byKey.delete(String(item.lineKey || ''));
                if (!current || patchNode(current, next)) { updateInnerFade(before, node); changed = true; }
                if (el.children[index] !== node) {
                    moved = moved || node.parentNode === el;
                    el.insertBefore(node, el.children[index] || null);
                    changed = true;
                }
            });
            for (const node of byKey.values()) {
                replaceScrollFade(innerBox(node));
                node.remove();
                changed = true;
            }
            if (moved && saved) restoreSelection(el.ownerDocument, el, saved, true);
            // Only a new newest line keeps a pinned timeline at its end; a disclosure
            // or late full output keeps the line being read where it is. The scroll is
            // written once the batch's writes are done, with every other card's (layout_batch.js).
            if (changed && scroll) {
                owed.set(el, at);
                measure(() => {
                    owed.delete(el);
                    return scroll.pinned && el.lastElementChild !== scroll.newest ? el.scrollHeight : scroll.top;
                }, (top) => { el.scrollTop = top; });
            }
            return changed && Boolean(el.isConnected);
        });
    };
    const append = (item, record) => {
        if (defer(record)) return false;
        if (record._timelineDirty) return render(record);
        const pinned = record.timelineEl.scrollHeight
            - record.timelineEl.scrollTop - record.timelineEl.clientHeight <= 24;
        const node = nodeFor(item, record);
        if (!node) return false;
        record.timelineEl.appendChild(remember(node));
        updateInnerFade(null, node);
        if (record.root.dataset.expanded === '1' && pinned) {
            record.timelineEl.scrollTop = record.timelineEl.scrollHeight;
        }
        return Boolean(record.timelineEl.isConnected);
    };
    const replace = (item, record, current) => {
        if (defer(record)) return false;
        if (record._timelineDirty || !current) return render(record);
        const node = nodeFor(item, record);
        const before = innerBox(current);
        if (!node || !patchNode(current, node)) return false;
        updateInnerFade(before, current);
        return Boolean(record.timelineEl.isConnected);
    };
    // A room away draws nothing (room_retire.js): a timeline that a late read changed meanwhile is owed, and drawn once
    // on the room's return from what that read kept.
    const owedAway = new Set();
    return {
        renderLiveCardTimeline: render,
        oweTimeline: (record) => { owedAway.add(record); },
        releaseTimeline(record) {
            owedAway.delete(record);
            for (const line of record.timelineEl.children) replaceScrollFade(innerBox(line));
        },
        drawOwedTimelines: () => { const owed = [...owedAway]; owedAway.clear(); owed.forEach((record) => render(record)); },
        appendTimelineItem: append,
        patchLastTimelineItem: (item, record) => replace(
            item, record, record.timelineEl.lastElementChild,
        ),
        patchTimelineItemAt: (item, record) => {
            const current = Array.from(record.timelineEl.children)
                .find((node) => node.dataset.liveLineKey === String(item.lineKey || ''));
            return replace(item, record, current);
        },
    };
}

const CARD_HEADER = [
    '[data-live-summary-button]', '[data-live-title]', '[data-live-activity]',
    '[data-live-meta]', '.chat-live-actions', '.chat-live-project-card-btn',
    '.chat-subagents-group-btn', '.chat-worklog-btn',
];

// Each separately scrolling box clips only its own content.
const BOUNDED_BOX = '[data-live-timeline], .chat-live-line-body-full, [data-review-attempt-detail], .chat-worklog-list';
const TRANSIENT_NOTE = '.msg-routing-annotation, .msg-routing-actions, .msg-pending, [data-ingress-unconfirmed]';

/** An explicit exact-line landing scrolls every clipping owner before the feed. */
export function revealTimelineNode(node, feed, clearance) {
    for (let box = node.parentElement; box && box !== feed; box = box.parentElement) {
        if (box.matches?.(BOUNDED_BOX)) {
            box.scrollTop += node.getBoundingClientRect().top - box.getBoundingClientRect().top;
        }
    }
    feed.scrollTop += node.getBoundingClientRect().top - feed.getBoundingClientRect().top - clearance;
}

function innerBox(node) {
    if (node?.matches?.('[data-review-attempt-detail]')) return node;
    return node?.matches?.('.chat-live-line') ? node.querySelector?.(':scope > .chat-live-line-body-full') || null : null;
}

function updateInnerFade(previous, line) {
    const next = innerBox(line);
    replaceScrollFade(previous, next, next?.matches?.('.chat-live-line-body-full')
        ? { region: tr('chat.live.full_output_region', 'Full task output') } : undefined);
}

/**
 * Capture the first timestamped node in the read band and restore its exact offset after a mutation.
 */
export function createTimelineAnchors({ messagesDiv, liveCardRecords, band = () => null }) {
    const closestClass = (el, className) => {
        for (let cur = el; cur && cur !== messagesDiv; cur = cur.parentElement) {
            if (cur.classList?.contains?.(className)) return cur;
        }
        return null;
    };

    function captureVisibleTimelineAnchor(excludeNode = null, { inPlace = true } = {}) {
        // Anchor a timestamped message, not Load older or a typing bubble.
        const nodes = Array.from(messagesDiv.children).filter(
            (node) => node !== excludeNode && !excludeNode?.contains?.(node)
                && !node.classList.contains('typing-bubble') && !node.classList.contains('chat-load-older'),
        );
        const messagesRect = messagesDiv.getBoundingClientRect();
        // The phone drawer scales the room card. Anchors are in scroll pixels, not transformed screen pixels.
        const scale = messagesRect.height / messagesDiv.offsetHeight || 1;
        // The row read is the first in the read band (the feed runs on under the bar); one whose picture still loads above
        // the band's top is passed over, as that picture grows up out of it (one in the band grows down). Feed-relative.
        const bandTop = Math.max(messagesRect.top, band()?.top ?? messagesRect.top);
        const inBand = (item, rect = item.getBoundingClientRect()) => rect.width > 0 && rect.height > 0
            && rect.bottom > bandTop && rect.top < messagesRect.bottom;
        let topNode = nodes.find(item => inBand(item) && ![...item.querySelectorAll('img')]
            .some(img => !img.complete && img.getBoundingClientRect().top < bandTop)) || nodes.find(item => inBand(item)) || null;
        if (!topNode) return null;
        const firstShown = nodes.indexOf(topNode);
        const followingVisible = () => nodes.find((item, index) => {
            if (index <= firstShown) return false;
            const rect = item.getBoundingClientRect();
            return rect.width > 0 && rect.height > 0 && rect.top >= bandTop && rect.top < messagesRect.bottom;
        }) || null;
        const transientAtTop = (el) => [...(el.querySelectorAll?.(TRANSIENT_NOTE) || [])].some((note) => {
            if (note.parentElement?.classList?.contains?.('msg-time')) return false;
            const rect = note.getBoundingClientRect();
            if (!(rect.width > 0 && rect.height > 0)) return false;
            if (rect.top <= bandTop) return true;
            const siblings = note.parentElement?.children;
            const prev = siblings ? siblings[Array.from(siblings).indexOf(note) - 1] : null;
            return Boolean(prev && prev.getBoundingClientRect().bottom <= bandTop);
        });
        // Interactive cards swap faces/frames and transient foot notes clear: step to what follows when the card
        // straddles the top edge or the transient note itself has reached the top edge (never when still below the passage).
        if (inPlace && topNode.getBoundingClientRect().top < bandTop
            && (topNode.classList?.contains?.('chat-card-bubble') || transientAtTop(topNode))) {
            topNode = followingVisible() || topNode;
        }

        // A live-card can span several screens while the reader is inside a
        // child summary or timeline line. Preserve that visible boundary, not
        // merely the root card whose own top may be far above the viewport.
        let node = topNode;
        if (!topNode.dataset?.historyId && !topNode.classList.contains('chat-live-card')
                && !topNode.classList.contains('chat-subagents-run')
                && !topNode.classList.contains('chat-worklog-run')) {
            // Media owns a layout wrapper around keyed bubbles, the saved preview (chat_preview.js) its rows.
            // Save the physical child being read, not an unidentifiable wrapper.
            node = [...(topNode.querySelectorAll?.('[data-history-id], [data-preview-history-id]') || [])]
                .find(child => child.getBoundingClientRect().bottom > bandTop) || topNode;
        }
        if (topNode.classList.contains('chat-live-card') || topNode.classList.contains('chat-subagents-run')
                || topNode.classList.contains('chat-worklog-run')) {
            const selector = [
                '.chat-live-card', '.chat-subagents-group-btn', '.chat-worklog-btn', '.chat-worklog-row',
                '[data-live-summary-button]', '[data-live-title]', '[data-live-activity]',
                '[data-live-meta]', '.chat-live-actions', '.chat-live-line', '[data-review-section]',
                '[data-review-hydrate-status]', '[data-review-group]', '[data-review-attempt]',
                '[data-review-attempt-detail]', '.chat-live-project-card-btn',
            ].join(',');
            const candidates = [topNode, ...topNode.querySelectorAll(selector)]
                .map((candidate) => {
                    let depth = 0, parent = candidate === topNode ? null : candidate.parentElement;
                    while (parent && topNode.contains(parent) && parent !== topNode) {
                        depth += 1; parent = parent.parentElement;
                    }
                    return { node: candidate, rect: candidate.getBoundingClientRect(), depth };
                })
                .filter(({ node: candidate, rect }) => candidate.getClientRects().length
                    && rect.width > 0 && rect.height > 0 && rect.bottom > bandTop && rect.top < messagesRect.bottom);
            const belowTop = candidates.filter(({ rect }) => rect.top >= bandTop)
                .sort((a, b) => (a.rect.top - b.rect.top) || (b.depth - a.depth));
            const crossing = candidates.filter(({ rect }) => rect.top <= bandTop && rect.bottom > bandTop)
                .sort((a, b) => b.depth - a.depth);
            node = belowTop[0]?.node || crossing[0]?.node || topNode;
            // Header chrome heads what it discloses: when it is all that precedes
            // an expanded line, that line is being read, and anchoring it lets a
            // reopen expand it again instead of saving the header alone.
            const header = candidate => candidate.classList.contains('chat-live-card') || CARD_HEADER.some(role => candidate.matches(role));
            const content = header(node) ? belowTop.find(({ node: candidate }) => !header(candidate))?.node : null;
            if (content?.matches('.chat-live-line') && content.dataset?.expanded === '1') node = content;
            if (inPlace && node === topNode && topNode.getBoundingClientRect().top < bandTop) {
                // The card's visible part holds nothing anchorable (a wait row, a
                // block without work): keep the reader's view of what FOLLOWS the
                // card. Pinning the card's own top, far above the viewport, would let
                // the card's shrink or growth move the content the reader is on.
                const following = followingVisible();
                if (following) { topNode = following; node = following; }
            }
        }

        // A visible bounded full output or Review detail the reader entered
        // (the band's top is inside it) or scrolled is the place being read; its
        // line or detail anchors, so reopening expands and scrolls it again.
        // Visible means one common part inside the feed and every bounded box
        // around it: overlapping each clip at different places shows nothing.
        const shown = (box, rect) => {
            let top = Math.max(rect.top, bandTop), bottom = Math.min(rect.bottom, messagesRect.bottom);
            for (let clip = box.parentElement?.closest?.(BOUNDED_BOX); clip && messagesDiv.contains(clip);
                clip = clip.parentElement?.closest?.(BOUNDED_BOX)) {
                const edge = clip.getBoundingClientRect();
                top = Math.max(top, edge.top); bottom = Math.min(bottom, edge.bottom);
            }
            return top < bottom;
        };
        // Such a box sits in its row's flow, so only the rows reaching into the view can hold one: they are searched,
        // not the whole feed on every capture.
        const shownRows = [];
        for (let index = firstShown; index < nodes.length; index += 1) {
            const rect = nodes[index].getBoundingClientRect();
            if (rect.top >= messagesRect.bottom) break;
            if (rect.bottom > bandTop) shownRows.push(nodes[index]);
        }
        const reading = shownRows.flatMap(row => Array.from(row.querySelectorAll?.('.chat-live-line-body-full, [data-review-attempt-detail]') || []))
            .map(box => ({ box, rect: box.getBoundingClientRect() }))
            .filter(({ box, rect }) => box.getClientRects().length && shown(box, rect)
                && (box.scrollTop > 0 || rect.top < bandTop))
            .sort((a, b) => a.rect.top - b.rect.top)
            .map(({ box }) => (box.matches('[data-review-attempt-detail]') ? box : box.closest('.chat-live-line')))
            .find(owner => owner && nodes.some(item => item.contains(owner)));
        if (reading) {
            node = reading;
            topNode = nodes.find(item => item.contains(reading));
        }

        const fallbacks = [];
        for (let i = nodes.indexOf(topNode) + 1; i < nodes.length && fallbacks.length < 4; i += 1) {
            const item = nodes[i], rect = item.getBoundingClientRect();
            if (rect.top >= messagesRect.bottom) break;
            if (rect.width > 0 && rect.height > 0 && rect.bottom > bandTop) {
                fallbacks.push({
                    node: item, historyId: item.dataset?.historyId || '',
                    clientMessageId: item.dataset?.clientMessageId || '',
                    offset: (rect.top - messagesRect.top) / scale,
                });
            }
        }
        const scrollBox = node?.closest?.(BOUNDED_BOX) || null;
        const cardChain = [];
        let card = node.classList.contains('chat-live-card') ? node : node.closest?.('.chat-live-card');
        while (card && messagesDiv.contains(card)) {
            cardChain.push({
                node: card, taskId: card.dataset?.taskId || '',
                offset: (card.getBoundingClientRect().top - messagesRect.top) / scale,
            });
            card = card.parentElement?.closest?.('.chat-live-card') || null;
        }

        const splitRun = node.classList?.contains('chat-subagents-run') ? node
            : (node.matches?.('.chat-subagents-group-btn') ? closestClass(node, 'chat-subagents-run') : null);
        const splitGroupChildId = splitRun
            ? (Array.from(splitRun.children || []).find((c) => c.classList?.contains('chat-live-card')
                && c.classList.contains('subagent'))?.dataset?.taskId || '')
            : '';
        const splitHistoryId = splitRun?.dataset?.historySource && splitRun.dataset.historyOffset
            ? `${splitRun.dataset.historySource}:${splitRun.dataset.historyOffset}` : '';
        const nodeHistoryId = (el) => el?.dataset?.sourceHistoryId || el?.dataset?.historyId
            || (el?.dataset?.historySource && el.dataset.historyOffset
                ? `${el.dataset.historySource}:${el.dataset.historyOffset}` : '');
        const worklogWrap = node.classList?.contains('chat-worklog') ? node
            : (node.matches?.('.chat-worklog-btn, .chat-worklog-row') ? closestClass(node, 'chat-worklog') : null);
        const worklogTaskId = worklogWrap
            ? (worklogWrap.dataset?.worklogFor
                || worklogWrap.querySelector?.('.chat-worklog-btn')?.dataset?.worklogToggle
                || cardChain[0]?.taskId || '')
            : '';
        const worklogRow = Boolean(worklogWrap && node.matches?.('.chat-worklog-row'));
        const worklogMatchedRow = worklogRow
            ? node
            : (worklogWrap
                ? (Array.from(worklogWrap.querySelectorAll?.('.chat-worklog-row') || [])
                    .find((row) => row.dataset?.worklogKey) || null)
                : null);
        const worklogKey = worklogMatchedRow?.dataset?.worklogKey || '';
        const worklogOwner = worklogTaskId ? liveCardRecords.get(worklogTaskId) : null;
        const worklogMatchedItem = worklogKey && worklogOwner?.items
            ? worklogOwner.items.find((it) => (it.dedupeKey === worklogKey || it.dedupeKey === `${worklogKey}:check`
                || it.occurrenceKey === worklogKey) && (it.sourceHistoryId || it.historyId))
            : null;
        const worklogFallbackItem = !worklogMatchedItem && worklogOwner?.items
            ? worklogOwner.items.find((it) => it.sourceHistoryId || it.historyId)
            : null;
        const worklogHistoryId = worklogWrap
            ? (nodeHistoryId(worklogMatchedRow)
                || worklogMatchedItem?.sourceHistoryId || worklogMatchedItem?.historyId
                || nodeHistoryId(worklogWrap)
                || (worklogOwner?.root?.dataset?.historySource && worklogOwner.root.dataset.historyOffset
                    ? `${worklogOwner.root.dataset.historySource}:${worklogOwner.root.dataset.historyOffset}` : '')
                || worklogOwner?.root?.dataset?.sourceHistoryId || worklogOwner?.root?.dataset?.historyId
                || (worklogOwner?.historyIds?.size ? worklogOwner.historyIds.values().next().value : '')
                || worklogFallbackItem?.sourceHistoryId || worklogFallbackItem?.historyId || '')
            : '';
        const ts = topNode.dataset?.ts || '';
        const anchorRole = CARD_HEADER.find((candidate) => node.matches?.(candidate)) || '';
        const lineKey = node.matches?.('.chat-live-line') ? (node.dataset?.liveLineKey || '') : '';
        const lineItem = lineKey ? (liveCardRecords.get(cardChain[0]?.taskId)?.items || [])
            .find(item => item.lineKey === lineKey) : null;
        const lifecycleKey = String(lineItem?.dedupeKey || '');
        return {
            node,
            // The line's physical source selects its page; its immutable row or
            // lifecycle key below selects the line inside that page's mixed card.
            historyId: lineItem?.historyId || lineItem?.sourceHistoryId
                || worklogHistoryId
                || node.closest?.('[data-history-id]')?.dataset?.historyId
                || node.dataset?.previewHistoryId || topNode.dataset?.historyId
                || splitHistoryId || '',
            ...(splitGroupChildId ? { splitGroupChildId } : {}),
            ...(worklogTaskId ? { worklogTaskId } : {}),
            ...(worklogKey ? { worklogKey } : {}),
            ...(worklogRow ? { worklogRow: true } : {}),
            reviewKey: ['reviewAttemptDetail', 'reviewAttempt', 'reviewGroup', 'reviewSection']
                .find(key => node.dataset?.[key]) || '',
            reviewValue: node.dataset?.reviewAttemptDetail || node.dataset?.reviewAttempt
                || node.dataset?.reviewGroup || node.dataset?.reviewSection || '',
            cardChain,
            lineKey,
            lineHistoryId: lineItem?.historyId || '',
            lineLifecycleKey: (lineItem?.sourceHistoryId
                || lifecycleKey.startsWith('subagent-lifecycle:')
                || lifecycleKey.startsWith('task_done|')
                || lifecycleKey.startsWith('cardrow|')) ? lifecycleKey : '',
            lineExpanded: node.matches?.('.chat-live-line') && node.dataset?.expanded === '1',
            anchorRole,
            topNode,
            fallbacks,
            scrollBox,
            boxScrollTop: scrollBox ? scrollBox.scrollTop : 0,
            shift() { const out = { delta: 0 }; restoreVisibleTimelineAnchor(this, { out }); return out.delta; },
            clientMessageId: topNode.dataset?.clientMessageId || '',
            ts,
            ordinal: ts ? nodes.filter((item) => item.dataset?.ts === ts).indexOf(topNode) : -1,
            offset: (node.getBoundingClientRect().top - messagesRect.top) / scale,
            topOffset: (topNode.getBoundingClientRect().top - messagesRect.top) / scale,
        };
    }

    function restoreVisibleTimelineAnchor(anchor, { exact = false, cardOnly = false, out = null } = {}) {
        if (!anchor) return false;
        const inPlace = !exact && !cardOnly;
        const rect = messagesDiv.getBoundingClientRect(), scale = rect.height / messagesDiv.offsetHeight || 1;
        const bandOffset = (Math.max(rect.top, band()?.top ?? rect.top) - rect.top) / scale;  // capture's bandTop, feed px
        const isRendered = (node) => {
            if (!node?.isConnected || !messagesDiv.contains(node)) return false;
            const rect = node.getBoundingClientRect();
            return node.getClientRects().length > 0 && rect.width > 0 && rect.height > 0;
        };
        const restoreNode = (node, offset) => {
            if (!isRendered(node)) return false;
            const nodeRect = node.getBoundingClientRect();
            let targetOffset = inPlace && offset < bandOffset && (node.classList?.contains?.('chat-card-bubble')
                || node.classList?.contains?.('chat-live-card')) && nodeRect.height / scale + offset <= bandOffset ? bandOffset : offset;
            if (inPlace && node === anchor.node && anchor.scrollBox && anchor.scrollBox !== node
                && anchor.scrollBox.contains?.(node)) {
                targetOffset -= anchor.scrollBox.scrollTop - (anchor.boxScrollTop || 0);
            }
            const delta = (nodeRect.top - rect.top) / scale - targetOffset;
            // A node still in place leaves the feed alone: even a write of the
            // same scrollTop stops a scroll the engine animates (WebKit's End).
            // Subpixel transform noise rounds down in WebKit's scrollTop setter; writing it every frame drifts.
            if (Math.abs(delta) > 0.5) {
                if (out) out.delta = delta;
                else messagesDiv.scrollTop += delta;
            }
            return true;
        };
        const restoreFallback = () => {
            if (exact || !Array.isArray(anchor.fallbacks)) return false;
            for (const entry of anchor.fallbacks) {
                let candidate = isRendered(entry.node) ? entry.node : null;
                if (!candidate && entry.historyId) {
                    candidate = Array.from(messagesDiv.querySelectorAll?.('[data-history-id]') || [])
                        .find((item) => item.dataset?.historyId === entry.historyId) || null;
                }
                if (!candidate && entry.clientMessageId) {
                    candidate = Array.from(messagesDiv.children || [])
                        .find((item) => item.dataset?.clientMessageId === entry.clientMessageId) || null;
                }
                if (restoreNode(candidate, entry.offset)) return true;
            }
            return false;
        };

        const isHidden = (el) => {
            for (let cur = el; cur && cur !== messagesDiv; cur = cur.parentElement) {
                if (cur.hidden) return true;
            }
            return false;
        };
        const worklogOwnerOf = (wrap) => wrap?.dataset?.worklogFor
            || wrap?.querySelector?.('.chat-worklog-btn')?.dataset?.worklogToggle
            || wrap?.closest?.('.chat-live-card')?.dataset?.taskId || '';
        const ownsLiveAnchor = (node) => {
            if (!node) return false;
            if (anchor.splitGroupChildId) {
                if (isHidden(node)) return false;
                const group = (node.classList?.contains('chat-subagents') || node.classList?.contains('chat-subagents-run'))
                    ? node : (closestClass(node, 'chat-subagents') || closestClass(node, 'chat-subagents-run'));
                if (!group || isHidden(group)) return false;
                return Array.from(group.children || []).some((c) => c.classList?.contains('chat-live-card')
                    && c.classList.contains('subagent') && c.dataset?.taskId === anchor.splitGroupChildId);
            }
            if (anchor.worklogTaskId || anchor.worklogKey) {
                if (isHidden(node)) return false;
                const wrap = node.classList?.contains('chat-worklog') ? node : closestClass(node, 'chat-worklog');
                if (!wrap || isHidden(wrap)) return false;
                if (anchor.worklogTaskId && worklogOwnerOf(wrap) !== anchor.worklogTaskId) return false;
                if (anchor.worklogRow) {
                    if (!node.matches?.('.chat-worklog-row')) return false;
                    return !anchor.worklogKey || node.dataset?.worklogKey === anchor.worklogKey;
                }
                if (anchor.worklogKey) {
                    return Array.from(wrap.querySelectorAll?.('.chat-worklog-row') || [])
                        .some((row) => row.dataset?.worklogKey === anchor.worklogKey);
                }
            }
            return true;
        };

        if (ownsLiveAnchor(anchor.node) && restoreNode(anchor.node, anchor.offset)) return true;
        // The saved node found: its owner timeline puts it back at its offset
        // there (that scroll moves the node), then its own box scrolls. A box
        // that is missing, or an own box that cannot reach its scroll, is not
        // exact. A timeline at its scroll limit has done what it can: its node
        // still takes the exact feed offset, and a reflowed earlier row only
        // moves the box around it.
        const restoreSaved = (node) => {
            const timeline = node.closest?.('[data-live-timeline]') || closestClass(node, 'chat-worklog-list'), inner = innerBox(node);
            let settled = true;
            if (Number.isFinite(anchor.timelineOffset)) {
                const offset = () => node.getBoundingClientRect().top - timeline.getBoundingClientRect().top;
                if (timeline) timeline.scrollTop += offset() - anchor.timelineOffset;
                const miss = timeline ? offset() - anchor.timelineOffset : NaN;
                settled = Boolean(timeline) && (Math.abs(miss) <= 1 || (miss > 0
                    ? timeline.scrollTop >= timeline.scrollHeight - timeline.clientHeight - 1
                    : timeline.scrollTop <= 0));
            }
            if (Number.isFinite(anchor.innerTop)) {
                if (inner) inner.scrollTop = anchor.innerTop;
                settled = settled && Boolean(inner) && Math.abs(inner.scrollTop - anchor.innerTop) <= 1;
            }
            return restoreNode(node, anchor.offset) && (settled || !exact);
        };

        if (anchor.splitGroupChildId) {
            const child = liveCardRecords.get(anchor.splitGroupChildId);
            const parent = child?.root?.parentElement;
            const group = parent && (parent.classList?.contains('chat-subagents') || parent.classList?.contains('chat-subagents-run'))
                && !isHidden(parent) ? parent : null;
            if (group) {
                const target = anchor.anchorRole
                    ? (Array.from(group.children || []).find((c) => c.matches?.(anchor.anchorRole)) || group)
                    : group;
                if (!isHidden(target) && isRendered(target)) return restoreSaved(target);
                if (target !== group && isRendered(group)) return restoreSaved(group);
            }
            if (exact) return false;
        }
        if (anchor.worklogTaskId) {
            const record = liveCardRecords.get(anchor.worklogTaskId);
            const wraps = Array.from(messagesDiv.querySelectorAll?.('.chat-worklog') || [])
                .filter((el) => worklogOwnerOf(el) === anchor.worklogTaskId && !isHidden(el) && isRendered(el));
            if (record?.worklogEl && messagesDiv.contains(record.worklogEl) && !isHidden(record.worklogEl)
                    && isRendered(record.worklogEl) && !wraps.includes(record.worklogEl)) {
                wraps.push(record.worklogEl);
            }
            let matchedWrap = null, matchedRow = null;
            if (anchor.worklogKey) {
                for (const wrap of wraps) {
                    const row = Array.from(wrap.querySelectorAll?.('.chat-worklog-row') || [])
                        .find((item) => item.dataset?.worklogKey === anchor.worklogKey);
                    if (row) { matchedWrap = wrap; matchedRow = row; break; }
                }
            } else if (!exact || wraps.length === 1) {
                matchedWrap = wraps[0] || null;
            }
            if (matchedWrap) {
                if (anchor.worklogRow) {
                    if (matchedRow && !isHidden(matchedRow) && isRendered(matchedRow)) return restoreSaved(matchedRow);
                    if (!exact) {
                        const btn = Array.from(matchedWrap.children || []).find((c) => c.matches?.('.chat-worklog-btn')) || matchedWrap;
                        if (!isHidden(btn) && isRendered(btn)) return restoreSaved(btn);
                        if (btn !== matchedWrap && isRendered(matchedWrap)) return restoreSaved(matchedWrap);
                    }
                } else {
                    const target = anchor.anchorRole
                        ? (Array.from(matchedWrap.children || []).find((c) => c.matches?.(anchor.anchorRole)) || matchedWrap)
                        : matchedWrap;
                    if (!isHidden(target) && isRendered(target)) return restoreSaved(target);
                    if (target !== matchedWrap && isRendered(matchedWrap)) return restoreSaved(matchedWrap);
                }
            }
            if (exact) return false;
        }
        const historyId = anchor.historyId || anchor.id;
        if (historyId && !anchor.lineKey && !anchor.reviewKey && !anchor.anchorRole
                && !anchor.splitGroupChildId && !anchor.worklogTaskId && !anchor.worklogKey) {
            const node = Array.from(messagesDiv.querySelectorAll('[data-history-id]'))
                .find(item => item.dataset.historyId === historyId);
            if (isRendered(node)) return restoreSaved(node);
        }

        const cardChain = Array.isArray(anchor.cardChain) && anchor.cardChain.length ? anchor.cardChain : [];
        const resolveCard = (entry) => {
            if (isRendered(entry?.node)) return entry.node;
            if (!entry?.taskId) return null;
            const record = liveCardRecords.get(entry.taskId);
            return isRendered(record?.root) ? record.root : null;
        };
        const ownerCard = resolveCard(cardChain[0]);
        if (ownerCard && anchor.reviewKey) {
            const node = Array.from(ownerCard.querySelectorAll('[data-review-section], [data-review-group], [data-review-attempt], [data-review-attempt-detail]'))
                .find(item => item.dataset?.[anchor.reviewKey] === anchor.reviewValue);
            if (isRendered(node)) return restoreSaved(node);
        }
        if (ownerCard && anchor.lineKey) {
            const item = timelineItemForAnchor(liveCardRecords.get(cardChain[0]?.taskId) || { items: [] }, anchor);
            const lineKey = item?.lineKey || (anchor.lineHistoryId || anchor.lineLifecycleKey ? '' : anchor.lineKey);
            const line = Array.from(ownerCard.querySelectorAll('.chat-live-line'))
                .find((candidate) => candidate.dataset?.liveLineKey === lineKey
                    && candidate.closest('.chat-live-card') === ownerCard);
            if (isRendered(line)) return restoreSaved(line);
        }
        if (ownerCard && anchor.anchorRole && !anchor.worklogTaskId && !anchor.splitGroupChildId) {
            const roleNode = Array.from(ownerCard.querySelectorAll(anchor.anchorRole))
                .find((candidate) => candidate.closest('.chat-live-card') === ownerCard);
            if (isRendered(roleNode)) return restoreSaved(roleNode);
        }
        if (exact && (anchor.lineKey || anchor.reviewKey || anchor.anchorRole)) return false;
        if (exact && cardChain.length && restoreNode(ownerCard, anchor.offset)) return true;
        if (exact && !anchor.clientMessageId) return false;
        for (const entry of cardChain) {
            if (inPlace && entry.offset < bandOffset && restoreFallback()) return true;
            if (restoreNode(resolveCard(entry), entry.offset)) return true;
        }
        if (cardOnly) return restoreFallback();

        const topNodeOwned = anchor.topNode && (
            (!anchor.splitGroupChildId && !anchor.worklogTaskId)
            || (!anchor.topNode.classList?.contains?.('chat-worklog')
                && !anchor.topNode.classList?.contains?.('chat-subagents-run')
                && !anchor.topNode.classList?.contains?.('chat-subagents'))
            || ownsLiveAnchor(anchor.topNode)
        );
        let node = topNodeOwned && isRendered(anchor.topNode) ? anchor.topNode : null;
        if (!node && anchor.clientMessageId) {
            node = Array.from(messagesDiv.children).find(
                (item) => item.dataset?.clientMessageId === anchor.clientMessageId
            ) || null;
        }
        if (restoreNode(node, anchor.topOffset ?? anchor.offset)) return true;
        if (restoreFallback()) return true;
        if (!anchor.cardChain?.length && anchor.ts && !exact) {
            const matches = Array.from(messagesDiv.children).filter(
                (item) => !item.classList?.contains?.('chat-live-card') && item.dataset?.ts === anchor.ts,
            );
            node = matches[anchor.ordinal] || matches[0] || null;
        }
        return restoreNode(node, anchor.topOffset ?? anchor.offset);
    }

    function serializeTimelineAnchor(anchor = captureVisibleTimelineAnchor(null, { inPlace: false })) {
        if (!anchor) return null;
        const {
            node, topNode: _topNode, cardChain, fallbacks,
            scrollBox: _scrollBox, boxScrollTop: _boxScrollTop, shift: _shift, ...fields
        } = anchor;
        const savedFallbacks = (fallbacks || []).filter((f) => f.historyId || f.clientMessageId)
            .map(({ historyId, clientMessageId, offset }) => ({ historyId, clientMessageId, offset }));
        // A bounded box scrolls on its own: the node keeps its offset inside its
        // owner timeline, and its own full output or Review detail its scroll.
        const timeline = node?.closest?.('[data-live-timeline]') || closestClass(node, 'chat-worklog-list'), inner = node && innerBox(node);
        return { ...fields, cardChain: (cardChain || []).map(({ taskId, offset }) => ({ taskId, offset })),
            ...(savedFallbacks.length ? { fallbacks: savedFallbacks } : {}),
            ...(timeline && messagesDiv.contains(timeline) ? { timelineOffset:
                node.getBoundingClientRect().top - timeline.getBoundingClientRect().top } : {}),
            ...(inner ? { innerTop: inner.scrollTop } : {}) };
    }

    /** Positioning waits for the data owners of the saved place: the Review
     * detail it names and the full output an expanded line is still fetching. */
    function anchorOwnersReady(anchor, reviewReady) {
        const taskId = anchor?.cardChain?.[0]?.taskId;
        if (anchor?.reviewKey && !reviewReady(taskId)) return false;
        const record = anchor?.lineExpanded && liveCardRecords.get(taskId);
        return !(record && timelineItemForAnchor(record, anchor)?._fetchingFull);
    }
    return { captureVisibleTimelineAnchor, restoreVisibleTimelineAnchor, serializeTimelineAnchor, anchorOwnersReady };
}

/** The row a child's live note lands in, given the frame's source occurrence. A frame a row already holds keeps that row.
 * Otherwise the newest unsaved note is the line it replaces in place, but never across a thought: a thought is its own
 * row, so a note that came after one stands after it, the order replay shows. A saved row is never a line, and rows loaded
 * before the note change nothing: identity is the occurrence alone. */
export function childProgressKey(record, occurrence) {
    if (record.items.some((item) => item.occurrenceKey === occurrence)) return occurrence;
    for (let index = record.items.length - 1; index >= 0; index -= 1) {
        const { dedupeKey, occurrenceKey } = record.items[index];
        if (dedupeKey?.startsWith('subagent-progress:')) return dedupeKey;
        if ([dedupeKey, occurrenceKey].some((key) => key?.startsWith('reasoning:'))) break;
    }
    return `subagent-progress:${occurrence}`;
}

/** Update one live timeline item using the same keys the card's producer owns.
 * Historical source-addressed insertions use mergeHistoricalTimelineItem; live
 * lifecycle notes keep their existing in-place semantics and disclosure key.
 */
export function updateLiveTimelineItem(record, summary, { ts, rawTs, syntheticKey, headline, inPlaceByKey }) {
    // A delegated observation is its own source record; its projection is per seq.
    if (summary.activity) return appendDelegatedItem(record, summary, { ts, rawTs, syntheticKey, headline });
    if (summary.waitEpisode) {
        const { changed, index } = foldWaitRow(record, summary, { ts, sourceTs: rawTs });
        return { timelineUpdate: !changed ? 'duplicate-skip' : index === -1 ? 'append' : 'patch-at', patchIndex: index };
    }
    let timelineUpdate = 'none', patchIndex = -1;
    const lastIdx = record.items.length - 1;
    // Full-array dedup keeps routine history syncs from growing Notes.
    const existingIdx = record.items.findIndex((it) => it.dedupeKey === syntheticKey || it.occurrenceKey === syntheticKey);
    if (existingIdx !== -1 && (inPlaceByKey || summary.serviceStop)) {
        const it = record.items[existingIdx];
        if (Number.isSafeInteger(it.cardRowRevision)
            && (!Number.isSafeInteger(summary.cardRowRevision) || summary.cardRowRevision <= it.cardRowRevision)) {
            if (!adoptsCardRowAddress(it, summary)) return { timelineUpdate: 'duplicate-skip', patchIndex };
            Object.assign(it, { replyAddress: summary.replyAddress, replyRole: summary.replyRole });
            return { timelineUpdate: 'patch-at', patchIndex: existingIdx };
        }
        const patch = {
            replyAddress: summary.replyAddress,
            replyRole: summary.replyRole,
            cardRowRevision: summary.cardRowRevision, phase: summary.phase || it.phase,
            headline: headline || it.headline, fullHeadline: summary.fullHeadline || headline || it.fullHeadline,
            body: summary.body || '', fullBody: summary.fullBody || summary.body || it.fullBody || '',
            ...timelineReadFields(summary, it),
            evidenceRef: summary.evidenceRef || it.evidenceRef || null,
            // A call's failure frame replaces its receipt start: the row is content again once it reports an error.
            receipt: Boolean(summary.receipt), ts: ts || it.ts,
            // Replay compares the child's current status with older pages: source time advances with live status, not narration.
            ...(syntheticKey.startsWith('subagent-lifecycle:') && rawTs ? { sourceTs: rawTs } : {}),
            // A replaced note's row now holds this frame; the saved copy of the one it replaced stands as its own row.
            ...(summary.occurrenceKey ? { occurrenceKey: summary.occurrenceKey, sourceTs: rawTs } : {}),
        };
        if (Object.entries(patch).some(([key, value]) => it[key] !== value)) {
            Object.assign(it, patch); patchIndex = existingIdx; timelineUpdate = 'patch-at';
        } else timelineUpdate = 'duplicate-skip';
    } else if (existingIdx === lastIdx && existingIdx !== -1) {
        const it = record.items[existingIdx];
        const patch = {
            ts: ts || it.ts, fullHeadline: summary.fullHeadline || it.fullHeadline || it.headline,
            fullBody: summary.fullBody || it.fullBody || it.body,
            ...timelineReadFields(summary, it),
        };
        if (Object.entries(patch).every(([key, value]) => it[key] === value)) timelineUpdate = 'duplicate-skip';
        else { Object.assign(it, patch); it.count += 1; timelineUpdate = 'patch-last'; }
    } else if (existingIdx !== -1) {
        // An older duplicate only refreshes its timestamp.
        record.items[existingIdx].ts = ts || record.items[existingIdx].ts;
        timelineUpdate = 'duplicate-skip';
    } else {
        const lineKey = `line-${Date.now()}-${Math.random().toString(16).slice(2)}`;
        record.items.push({
            replyAddress: summary.replyAddress,
            replyRole: summary.replyRole,
            cardRowRevision: summary.cardRowRevision, phase: summary.phase || 'working',
            headline: headline || 'Update', fullHeadline: summary.fullHeadline || headline || 'Update',
            body: summary.body || '', fullBody: summary.fullBody || summary.body || '',
            ...timelineReadFields(summary),
            // A late-review row's exact record link (#1369); null on every other row.
            evidenceRef: summary.evidenceRef || null, receipt: Boolean(summary.receipt),
            ts: ts || '', sourceTs: rawTs, count: 1,
            dedupeKey: syntheticKey, occurrenceKey: summary.occurrenceKey, lineKey,
        });
        timelineUpdate = 'append';
    }
    return { timelineUpdate, patchIndex };
}

/** Live frames and host metrics upsert one folded tool row, keeping its first position and time through a burst. */
export function upsertToolFoldRow(record, view, ts, rawTs) {
    const syntheticKey = `tools|${record.groupId}`;
    const first = !record.items.some((item) => item.dedupeKey === syntheticKey);
    return updateLiveTimelineItem(record, view, {
        ts: first ? ts : '', rawTs, syntheticKey, headline: view.headline, inPlaceByKey: true,
    });
}

/** Replay places evidence at its earliest recorded call observation. A surviving start
 *  outranks the history carrier, which can predate the calls it merely delivers. Without a
 *  recorded start, retain an earlier carrier (legacy late-settlement placement); no missing
 *  timestamp is reconstructed, and a partial history cannot prove the task's first call. */
export function replayedEvidenceTs(evidence, carrierTs) {
    let at = carrierTs, best = Infinity, observedStart = false;
    for (const { ts, fact } of evidence?.observations || []) {
        const time = /^\d{4}-\d\d-\d\dT/.test(ts) ? Date.parse(ts) : NaN;
        if (Number.isFinite(time) && fact === 'started') observedStart = true;
        if (time < best) [at, best] = [ts, time];
    }
    const carrier = Date.parse(carrierTs);
    return observedStart || !Number.isFinite(carrier) || best < carrier ? at : carrierTs;
}
