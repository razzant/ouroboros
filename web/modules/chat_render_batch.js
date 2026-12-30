// Chat timeline ordering, keyed item reconciliation and reading anchors.
// These helpers own no history source, navigation or task authority.
import { adoptsCardRowAddress, blocksLiveCardRowReplacement, findTimelineSource, matchesTimelineStoredRow, rememberPendingCardEdit, rowAddressStem,
    copiedAnswer, enrichChildReport, mergeHistoricalTimelineItem, sortBySource, timelineReadFields } from './chat_history_replay.js';
import { foldWaitRow, syncWaitFace, waitFoldLine } from './task_checkpoints.js';
import { noticeCardWords, taskPresentation } from './log_events.js';
import { noticeWords } from './host_notice_text.js';
import { syncHistoryRetentionItem } from './history_retention.js';
import { keepPlace, measure, scrollPlace, timelineContentPoint } from './layout_batch.js';
import { appendDelegatedItem, heldDelegatedRow, reconcileDelegatedItems } from './delegated_activity.js';
import { isStoreMigrating } from './api_client.js';
import { tr, tx } from './i18n.js';
import { replaceScrollFade } from './scroll_fade.js';
import { noticesBelow } from './toast.js';
import { clearMediaSharingNotice } from './room_notice.js';
import { rowsStand } from './motion.js';
import { bindInteractionRelease, heldWithin, keepSelection, rebaseSelectionText, restoreSelection } from './selection_lifecycle.js';
import { timelineSlot } from './chat_timeline_order.js';
import { escapeHtmlAttr, escapeHtmlText, isoMicros } from './utils.js';
import { insertWithReviewReadingPlace } from './review_dom_patch.js';
import { anchorTaskId, contentTaskOf, historyNodeInRoom, timelineItemForAnchor } from './chat_history_reveal.js';
export { keepSelection, restoreSelection };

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
    const hideNotice = () => {
        for (const ep of Object.values(episodes)) { ep.notice?.dispose?.(); ep.notice = null; }
        extra.forEach(x => x.hide?.());
        clearMediaSharingNotice(messagesDiv);
    };
    // Protect the action and warnings, not the row's empty space or the passive Beginning marker.
    const guards = new Map();
    function guardEdge(explanation, gap) {
        // The archive can add its own button beside Retry.
        const parts = [...root.children].filter(part => part.localName === 'button'
            || (part === note && explanation) || (part === gapNote && gap));
        for (const part of parts) if (!guards.has(part)) guards.set(part, noticesBelow(part, { flow: true }));
        for (const [part, release] of guards) if (!parts.includes(part)) {
            guards.delete(part);
            release();
        }
    }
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
        destroy() { hideNotice(); guards.forEach(release => release()); guards.clear(); archive?.dispose(); },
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
            const hydrating = Boolean(recent?.loading), loading = hydrating || Boolean(snapshot.loading);
            const reanchors = Boolean(error) && error === snapshot.error && snapshot.reanchors;  // a re-anchoring read's own failure too
            const changedView = reanchors || error?.body?.reason_code === 'history_view_changed';  // told at its edge alone, beside its Retry
            const incomplete = coverage.gaps === true;
            const emptyLoading = hydrating && feedIsEmpty(messagesDiv);
            const gapText = incomplete ? tr('history.gap', GAP_NOTE) : '';
            // The state at the edge: an upgrading store or the archive's refusal (the gap beside them), else the gap or
            // the beginning; an empty feed still loading says only its loading state.
            const edgeState = emptyLoading ? '' : gapText || (!error && !hydrating && !snapshot.canOlder && coverage.complete ? tx('Beginning of saved history') : '');
            const stateText = migrating ? tx('Saved history is being upgraded…') : archiveNote || edgeState;
            const failed = Boolean(error) && !migrating && !archiveNote;
            if (failed || !loading) settle(episodes.failed, failed && !changedView);  // an upgrade or the archive's refusal ends it too
            settle(episodes.approximate, Boolean(approximate));
            showNotice();
            // The edge keeps the event's explanation while it is true, beside its Retry.
            const edgeText = (failed ? [tx(FAILED_NOTICE), approximate && tx(APPROXIMATE_NOTICE)]  // translated where made,
                : [approximate && tx(APPROXIMATE_NOTICE), stateText]).filter(Boolean).join(' ');  // as the notice's words are
            const separateGap = Boolean(gapText) && !emptyLoading && !edgeText.includes(gapText) && !(failed && changedView);
            // A grown room's exhausted chain offers the way on (it rebases to the present); a chain a navigation
            // began ends at its older end: ↓ is the way to the present.
            const buttonHidden = migrating || (!retry && !snapshot.canOlder
                && !(coverage.horizonGap && !snapshot.away) && !hydrating);
            const fields = [
                [button, { textContent: tx(hydrating ? 'Loading saved history…' : loading ? 'Loading…'
                    : changedView && !reanchors ? 'Refresh history' : retry ? 'Retry loading messages' : 'Load more history'),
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
            if (root.isConnected) guardEdge(edgeText && (failed || approximate || migrating || archiveNote || incomplete), separateGap);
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
export function insertTimelineNode(messages, node, typing = null, kept = null, predecessor = null) {
    const before = timelineSlot(messages, node, typing, predecessor);
    if (before === undefined) return { before: node.nextElementSibling };
    const target = before || (typing?.parentNode === messages ? typing : null);
    if (node.parentNode === messages && node.nextElementSibling === target) return { before };
    const doc = messages.ownerDocument;
    // Only a mounted row that moves can lose the focus, caret or selection in it; a new row is just inserted. A page
    // that moves many rows passes the selection it read once (`kept`).
    const saved = node.isConnected ? kept || keepSelection(doc) : null;
    insertWithReviewReadingPlace(messages, node, target);
    if (saved) restoreSelection(doc, node, saved);
    return { before };
}

// The actions of this card live in its own foot, or directly by its timeline on a shell without a foot.
export function ownFootEnd(record) {
    const { footEl: foot, footEndEl: end, root } = record || {};
    return foot && end && foot.parentElement === root && end.parentElement === foot ? end : null;
}
export function ownLiveActionsEl(record) {
    const holder = ownFootEnd(record) || record?.root;
    return [...(holder?.children || [])].find(node => node.classList?.contains('chat-live-actions')) || null;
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
        record.titleEl?.textContent, record.activityEl?.textContent, record.modelEl?.hidden, record.modelEl?.innerHTML,
        record.metaEl?.innerHTML, record.countEl?.hidden, record.countEl?.textContent,
        record.summaryButtonEl?.querySelector?.('[data-live-when]')?.textContent,
        record.phaseEl?.dataset?.chipTone, record.toggleEl?.textContent,
        record.disclosureEl?.getAttribute?.('aria-expanded'),
        ownLiveActionsEl(record)?.innerHTML || '',
    ];
}

export function liveCardProjectionChanged(before, record) {
    const after = captureLiveCardProjection(record);
    if (!before || !after) return before !== after;
    return before.some((value, index) => value !== after[index]);
}

/** Compare one history paint with the mounted presentation it began from. An older page reports newly
 *  shown card headings, while the latest button hears new content, not a new position or liveness alone. */
export function captureReplayPresentation(feed, records, reportActivity, insertion) {
    const rows = reportActivity ? new Set(feed.children) : null;
    const head = r => r.episodeDisclosure?.isConnected ? r.episodeDisclosure.firstElementChild.textContent
        : r.root.parentNode === feed && !r.root.hidden ? r.titleEl.textContent : null;
    const cards = new Map([...records].map(([id, record]) => [id, reportActivity || insertion ? {
        ...(reportActivity && { projection: captureLiveCardProjection(record), items: record.items.length, source: record.latestSourceTs }),
        ...(insertion && { head: head(record) }),
    } : null]));
    const told = new Set();
    const newHeading = (id, record) => { const words = head(record); return words !== null && words !== cards.get(id)?.head; };
    return {
        hasCard: id => cards.has(id),
        /** This page brought words of the card's own. */
        told: record => told.add(record),
        /** Whether the page shows them, or an older one a new heading over `content`. A card out of the feed shows neither,
         *  so the walk to older messages goes on past it. */
        landed: (id, record, content) => told.has(record) && (record.episodeDisclosure || record.root).isConnected
            || Boolean(insertion && content) && newHeading(id, record),
        newActivity: quiet => reportActivity && ([...feed.children].some(node => node.classList.contains('chat-bubble') && !rows.has(node))
            || [...records].some(([id, record]) => {
                const before = cards.get(id);
                if (quiet?.has(id)) return false;  // repaired only
                // Reconciliation can change liveness or placement of words already seen; that is no arrival.
                return record.root?.isConnected && (record.items.length > (before?.items || 0)
                    || (!before?.projection || isoMicros(record.latestSourceTs) > isoMicros(before.source))
                        && liveCardProjectionChanged(before?.projection || null, record));
            })),
    };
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

/** A root's collapsed outcome line has its own current authority; a timeline row may be older or not mounted. A helper's
 *  line is helper_words.js's. */
export function syncOutcomeActivity(record, summary, preview, showUntitledCause) {
    if (preview) {
        record.collapsedActivity = preview;
        record.collapsedActivityLead = '';
        record.causeHeld = true;
        record.showUntitledCause = showUntitledCause;
        const projection = summary.hostProjection;
        record.terminalActivity = projection?.terminalReason ? { projection, preview } : null;
    } else if (summary.currentOutcome && record.causeHeld) {
        record.collapsedActivity = record.lastHumanHeadlineSource?.preview || '';
        record.causeHeld = false;
        record.terminalActivity = null;
    }
}

export function resayTerminalActivity(record, bound) {
    const cause = record.terminalActivity;
    if (!cause || !record.causeHeld || record.collapsedActivity !== cause.preview) return false;
    const preview = bound(noticeCardWords(cause.projection).activityPreview);
    if (preview === cause.preview) return false;
    record.collapsedActivity = cause.preview = preview;
    return true;
}

// Reproject source facts, then paint one keyed pass (including Files and evidence rendered from their source on demand).
export function resayLiveCard(record, repaint, toolEvidenceView) {
    syncLiveCardToggle(record);
    syncWaitFace(record);
    for (const item of record.items) {
        if (item.hostProjection) {
            Object.assign(item, noticeCardWords(item.hostProjection));
            // Repaint this row's accepted outcome, which can differ from the card's current phase.
            const { terminalQuiet } = item.hostProjection;
            if (typeof terminalQuiet === 'boolean') item.headline = item.fullHeadline = taskPresentation(item.phase, terminalQuiet).headline;
        } else if (placeholders.has(item)) Object.assign(item, placeholderWords());
        else if (toolEvidenceView && record.toolFold && item.dedupeKey === toolFoldKey(record)) {
            const { headline, fullBody } = toolEvidenceView(record.toolFold);
            Object.assign(item, { headline, fullHeadline: headline, fullBody });
        } else if (item.waitKind) item.headline = item.fullHeadline = waitFoldLine(item.waitKind, record.waitFolds[item.waitKind]);
        else if (item.retentionFact) syncHistoryRetentionItem(record, { history_retention: item.retentionFact, ts: item.sourceTs });
    }
    return repaint(record);
}

/** A card timeline's scroll before a write (layout_batch.js `scrollPlace`): whether it rests at its end, where it is, its
 * newest line and the line it shows. A timeline shows only while its card is expanded or its episode open (style.css
 * `.chat-live-timeline`), and its card is the one its map shows (task_map_face.js keeps the place of one put away);
 * hidden, it shows no scroll, focus or selection to keep (null: a selection left inside it is not restored), and reading
 * its box would lay out a row that sleeps (chat_row_sleep.js) on its own. */
export function timelineScroll(record) {
    const el = record.timelineEl;
    if (record.root?.dataset?.expanded !== '1' && !el.parentElement?.open || el.closest?.('[data-reading-helper] > :not(.chat-subagents)')) return null;
    return scrollPlace(el);
}

// Remember generated markup, not the enhanced DOM: a timestamp or label update must not disturb the reader's nodes.
function createCardNodePatcher() {
    const rendered = new WeakMap(), defaultOpen = new WeakSet();
    const markup = (node) => node.outerHTML ?? node.nodeValue;
    const rememberOpen = (node, source) => {
        if (source.hasAttribute('open')) defaultOpen.add(node);
        else defaultOpen.delete(node);
    };
    const remember = (node) => {
        rendered.set(node, markup(node));
        if (node.nodeName === 'DETAILS') rememberOpen(node, node);
        for (const child of Array.from(node.childNodes || [])) remember(child);
        return node;
    };
    const patchNode = (current, next, selection) => {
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
            if (selection && current.nodeType === 3) rebaseSelectionText(current, next.nodeValue, ...selection);
            current.nodeValue = next.nodeValue;
        } else {
            const keptOutput = current.matches?.('.chat-live-line-body-full') && next.matches?.('.chat-live-line-body-full');
            const disclosure = current.nodeName === 'DETAILS';
            // Preserve the reader's open state until the generated default changes (e.g. an older page adds speech).
            if (disclosure && defaultOpen.has(current) !== next.hasAttribute('open')) {
                current.toggleAttribute('open', next.hasAttribute('open'));
                rememberOpen(current, next);
            }
            for (const attr of Array.from(current.attributes)) {
                if (!next.hasAttribute(attr.name) && !attr.name.startsWith('data-scroll-')
                    && !['data-row-menu-open', 'data-row-held', 'data-row-press', 'data-row-swipe'].includes(attr.name)
                    && !(attr.name === 'tabindex' && attr.value === '-1' && current.hasAttribute('data-row-menu-open'))
                    && !(attr.name === 'open' && disclosure)
                    && !(keptOutput && ['tabindex', 'role', 'aria-label'].includes(attr.name))) current.removeAttribute(attr.name);
            }
            for (const attr of Array.from(next.attributes)) {
                if (attr.name === 'open' && disclosure) continue;
                if (current.getAttribute(attr.name) !== attr.value) current.setAttribute(attr.name, attr.value);
            }
            patchChildren(current, next, selection);
        }
        rendered.set(current, source);
        return true;
    };
    const patchChildren = (current, next, selection) => {
        const children = Array.from(next.childNodes);
        children.forEach((child, index) => {
            const own = current.childNodes[index];
            if (own) patchNode(own, child, selection);
            else current.appendChild(remember(child));
        });
        while (current.childNodes.length > children.length) current.lastChild.remove();
    };
    return { remember, patchNode, patchChildren };
}

const cardFacts = createCardNodePatcher(), factMarkup = new WeakMap();

/** Before save the line is its own menu target but has no row address. Confirmation changes only its source facts. */
export function timelineReplyAttrs(item, expandable, words) {
    if (!item.replyAddress && !item.pendingRow) return '';
    // A child line's title can be its role, and its body can include diagnostic details. Quote the source's phrase.
    const preview = (item.replyRole === 'system' && noticeWords(item.hostProjection?.row)?.phrase || item.replyWords || words);
    return [
        `data-work-reply-row="${escapeHtmlAttr(item.replyRole || 'system')}"`,
        expandable ? '' : 'tabindex="0"',
        item.replyAddress ? `data-row-address="${escapeHtmlAttr(item.replyAddress)}"`
            : `data-pending-row="${escapeHtmlAttr(item.pendingRow)}"`,
        item.replyAuthorLabel ? `data-reply-author="${escapeHtmlAttr(item.replyAuthorLabel)}"` : '',
        item.replyAuthorDefault ? 'data-reply-author-default="1"' : '',
        preview ? `data-row-words="${escapeHtmlAttr(preview.slice(0, 200))}"` : '',
    ].filter(Boolean).join(' ');
}

export function paintCardFactRows(el, rows, kept, retained) {
    const html = rows.filter(([, , value]) => value).map(([key, label, value, translated]) =>
        `<div class="chat-live-fact" data-live-fact-key="${escapeHtmlAttr(key)}"${translated ? ' data-i18n-fmt=""' : ''}><dt>${escapeHtmlText(label)}</dt><dd>${value}</dd></div>`).join('');
    const changed = paintCardFactMarkup(el, html, { kept, retained, keyed: true }), hidden = !html;
    if (el.hidden === hidden) return changed;
    el.hidden = hidden;
    return true;
}

/** Facts keep their own semantic rows when an adjacent fact appears or a label changes. */
export function paintCardFactMarkup(el, html, { kept, retained, keyed = false } = {}) {
    if (!el || factMarkup.get(el) === html) return false;
    factMarkup.set(el, html);
    if (el.innerHTML === html) return false;
    // A locale batch has already sampled the native range. Routine telemetry draws need no extra layout read.
    const restore = kept && (kept.ranges.some(([a, , b]) => el.contains(a) || el.contains(b)) || (kept.active && el.contains(kept.active)));
    if (!el.firstElementChild || (!restore && !retained?.length)) { el.innerHTML = html; return true; }
    const doc = el.ownerDocument, next = doc.createElement(el.tagName);
    next.innerHTML = html;
    const selection = restore || retained?.length ? [kept, retained] : null;
    if (keyed) {
        const key = (row) => row.dataset.liveFactKey;
        const planned = Array.from(next.children), keys = new Set(planned.map(key));
        const old = new Map();
        for (const row of Array.from(el.children)) {
            if (keys.has(key(row))) old.set(key(row), row);
            else row.remove();
        }
        planned.forEach((desired, index) => {
            const current = old.get(key(desired));
            if (current) cardFacts.patchNode(current, desired, selection);
            const row = current || cardFacts.remember(desired);
            if (el.children[index] !== row) el.insertBefore(row, el.children[index] || null);
        });
    } else cardFacts.patchChildren(el, next, selection);
    if (restore) restoreSelection(doc, el, kept, true);
    return true;
}

export function createLiveCardTimelineRenderer({ withStableViewport, buildTimelineItemHtml, isReplayActive = () => false,
    measureTimelinePin = measure, retainedRanges = () => null, addressed = () => {} }) {
    const { remember, patchNode } = createCardNodePatcher(), generated = new WeakMap();
    let replayed = null;
    const defer = (record) => {
        if (!isReplayActive() && (!record?.isSubagent || record.root?.dataset?.expanded === '1')) {
            if (!replayed) return false;
            replayed.add(record);
        }
        record._timelineDirty = true;
        return true;
    };
    const nodeFor = (item, record, current) => {
        const source = buildTimelineItemHtml(item, record).trim();
        if (current && generated.get(current) === source) return current;
        const wrapper = (record.timelineEl?.ownerDocument || globalThis.document).createElement('div');
        wrapper.innerHTML = source;
        const next = wrapper.firstElementChild;
        if (next) generated.set(next, source);
        return next;
    };
    const patchLine = (current, next, selection) => {
        const target = current.dataset.rowAddress || current.dataset.pendingRow;
        const focused = current.ownerDocument.activeElement;
        const reading = focused?.dataset.liveLineRead && current.contains(focused);
        const changed = patchNode(current, next, selection);
        if (reading && !focused.isConnected) current.querySelector('[data-live-line-toggle]')?.focus({ preventScroll: true });
        generated.set(current, generated.get(next));
        if (target !== (current.dataset.rowAddress || current.dataset.pendingRow)) measure(() => current, addressed);
        return changed;
    };
    // Where a timeline is scrolled before a write changes it, and the selection it keeps. A caller that changes many
    // cards measures theirs at once (`render(record, { scroll, kept })`: a page and its release); a timeline whose
    // scroll an earlier write of this batch still owes keeps the state that write read.
    const owed = new WeakMap(), heldLines = new Map();
    // A host notice's row as last drawn beside the child's own report, without its copy of it (chat_history_replay.js shownLine).
    const besideAnswer = new WeakSet();
    // The scroll is written once the batch's writes are done, with every other card's (layout_batch.js).
    const payScroll = (el, at) => {
        owed.set(el, at);
        measureTimelinePin(() => {
            if (owed.get(el) !== at) return null; // another draw in this batch paid the same scroll once
            owed.delete(el);
            return keepPlace(el, at.scroll);
        }, apply => apply?.());
    };
    const render = (record, before = null) => {
        if (defer(record)) return false;
        record._timelineDirty = false;
        return withStableViewport(() => {
            const el = record.timelineEl;
            const at = owed.get(el) || before || { scroll: timelineScroll(record) };
            const { scroll } = at;
            const byKey = new Map(Array.from(el.children).map((node) => [node.dataset.liveLineKey, node]));
            const saved = scroll ? (before?.language ? before.kept : at.kept) || keepSelection(el.ownerDocument) : null;
            const retained = retainedRanges(), holds = saved && heldWithin(el, saved, retained);
            const selection = saved && (holds || before?.language && retained?.length) ? [saved, retained] : null;
            heldLines.delete(record);
            const hold = (node) => { heldLines.set(record, (heldLines.get(record) || new Set()).add(node)); };
            reconcileDelegatedItems(record, holds ? {
                holds: (item) => holds(byKey.get(item.lineKey)), defer: (item) => hold(byKey.get(item.lineKey)),
            } : null);
            // The child's own report comes to stand beside the host's notice, which then drops its copy, or leaves it with the
            // page it is on. An arriving report opens where the reader had the copy open. Either way a notice whose words are
            // selected or focused is redrawn, from what is true then, once they are let go (retryHeldTimelines).
            const pairing = new Map();
            for (const notice of record.items.filter(item => item.report?.copied)) {
                const node = byKey.get(notice.lineKey), answer = copiedAnswer(notice, record);
                const open = record.expandedLineKeys.has(notice.lineKey);
                if (node && open && answer && !byKey.has(answer.lineKey)) record.expandedLineKeys.add(answer.lineKey);
                const body = node?.querySelector('.chat-live-line-body') || node?.lastElementChild;
                const reading = body && besideAnswer.has(node) !== Boolean(answer)
                    && open === (node.dataset.expanded === '1') && holds?.(body);
                if (reading) hold(body);
                pairing.set(notice, { answer, reading });
            }
            let changed = false, moved = false, index = 0;
            for (const item of record.items) {
                const key = String(item.lineKey || ''), current = byKey.get(key);
                if (!item.delegatedDrawn && heldDelegatedRow(record, item)) continue;
                const pair = pairing.get(item);
                const next = pair?.reading ? current : nodeFor(item, record, current);
                if (!next) continue;
                const node = current || remember(next);
                if (pair && !pair.reading) besideAnswer[pair.answer ? 'add' : 'delete'](node);
                if (current) byKey.delete(key);
                const before = current === next ? null : innerBox(current);
                if (!current || (current !== next && patchLine(current, next, selection))) { updateInnerFade(before, node); changed = true; }
                if (el.children[index] !== node) {
                    moved = moved || node.parentNode === el;
                    const at = el.children[index] || null;
                    if (node.parentNode === el && el.moveBefore) el.moveBefore(node, at);
                    else el.insertBefore(node, at);
                    changed = true;
                }
                index += 1;
            }
            for (const node of byKey.values()) {
                releaseTimelineLine(node);
                node.remove();
                changed = true;
            }
            if ((moved || before?.language && changed && holds) && saved) restoreSelection(el.ownerDocument, el, saved, true);
            // Only a new newest line keeps a pinned timeline at its end; a disclosure or late full output keeps the line
            // being read where it is, as do older lines arriving or others released before it (payScroll).
            // Retirement can have removed stamped nodes before this reconciliation.
            if (scroll && (changed || before?.retiring)) payScroll(el, at);
            return changed && Boolean(el.isConnected);
        });
    };
    // Another line can bring or take the report a host's notice copies: that child's lines are drawn together.
    const together = record => record._timelineDirty || record.isSubagent && record.items.some(item => item.report?.copied);
    const append = (item, record) => {
        if (defer(record)) return false;
        if (together(record)) return render(record);
        const { timelineEl, root } = record;
        const pinned = root.dataset.expanded === '1' && timelineEl.scrollHeight - timelineEl.scrollTop - timelineEl.clientHeight <= 24;
        const node = nodeFor(item, record);
        if (!node) return false;
        timelineEl.appendChild(remember(node));
        if (item.activity) item.delegatedDrawn = [item.delegatedView, item.delegatedSignature];
        updateInnerFade(null, node);
        if (pinned) timelineEl.scrollTop = timelineEl.scrollHeight;
        return Boolean(timelineEl.isConnected);
    };
    // `keep`: a line that grows in place above the one being read (the folded tool row whose names wrap) keeps that line
    // where it is, as a draw does (timelineScroll before the patch, keepPlace after the batch's writes).
    const replace = (item, record, current, keep = false) => {
        if (defer(record)) return false;
        if (together(record) || !current) return render(record);
        const node = nodeFor(item, record, current);
        if (!node || node === current) return false;
        const el = record.timelineEl, at = keep ? owed.get(el) || { scroll: timelineScroll(record) } : null;
        const before = innerBox(current);
        if (!patchLine(current, node)) return false;
        updateInnerFade(before, current);
        if (at?.scroll) payScroll(el, at);
        return Boolean(el.isConnected);
    };
    // A room away draws nothing (room_retire.js): a timeline that a late read changed meanwhile is owed, and drawn once
    // on return. A retired tool row also owes the card's Notes; a subsequent plain owe keeps that obligation.
    const owedAway = new Map();
    const retryHeldTimelines = () => {
        for (const [record, lines] of [...heldLines]) {
            const { timelineEl: el } = record;
            if (!el.isConnected) continue;
            const holds = heldWithin(el, keepSelection(el.ownerDocument), retainedRanges());
            if (!holds || [...lines].some(node => !holds(node))) render(record);
        }
    };
    return {
        renderLiveCardTimeline: render,
        // Held frames still update their facts in order. Draw each affected timeline once in the same viewport write.
        replayTimelines(draw, changed) {
            if (replayed) return draw();
            const dirty = replayed = new Set();
            try { return draw(); }
            finally {
                replayed = null;
                const cards = [...dirty];
                if (cards.length) {
                    const kept = keepSelection(cards[0].timelineEl.ownerDocument);
                    const places = cards.map(timelineScroll);
                    let failure;
                    cards.forEach((record, index) => {
                        try { if (render(record, { scroll: places[index], kept })) changed(); }
                        catch (error) { record._timelineDirty = true; failure ||= { error }; }
                    });
                    if (failure) throw failure.error;  // the release owner's gap recovery still applies
                }
            }
        },
        oweTimeline: (record, notes) => { if (notes || !owedAway.has(record)) owedAway.set(record, notes); },
        releaseTimeline(record) {
            owedAway.delete(record);
            replayed?.delete(record);
            heldLines.delete(record);
            for (const line of record.timelineEl.children) releaseTimelineLine(line);
        },
        drawOwedTimelines: () => {
            const owed = [...owedAway];
            owedAway.clear();
            for (const [record, notes] of owed) {
                if (notes) withStableViewport(() => { render(record); notes(); });
                else render(record);
            }
            retryHeldTimelines();
        },
        bindHeldTimelines: (feed, visible) => bindInteractionRelease(feed, () => { if (heldLines.size && visible()) retryHeldTimelines(); }),
        appendTimelineItem: append,
        patchLastTimelineItem: (item, record) => replace(
            item, record, record.timelineEl.lastElementChild,
        ),
        patchTimelineItemAt: (item, record) => {
            if (defer(record)) return false;
            const current = Array.from(record.timelineEl.children)
                .find((node) => node.dataset.liveLineKey === String(item.lineKey || ''));
            return replace(item, record, current, item.dedupeKey === toolFoldKey(record));
        },
    };
}

const CARD_HEADER = [
    '[data-live-summary-button]', '[data-live-title]', '[data-live-activity]',
    '[data-live-meta]', '.chat-live-actions', '.chat-live-project-card-btn',
];

// Each separately scrolling box clips only its own content.
const BOUNDED_BOX = '[data-live-timeline], .chat-live-line-body-full, [data-review-attempt-detail]';
const TRANSIENT_NOTE = '.msg-routing-annotation, .msg-routing-actions, .msg-pending, [data-ingress-unconfirmed]';

/** An explicit exact-line landing scrolls every clipping owner before the feed. */
export function revealTimelineNode(node, feed, clearance) {
    rowsStand(feed);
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

export const releaseTimelineLine = line => replaceScrollFade(innerBox(line));

function updateInnerFade(previous, line) {
    const next = innerBox(line);
    replaceScrollFade(previous, next, next?.matches?.('.chat-live-line-body-full')
        ? { region: tr('chat.live.full_output_region', 'Full task output') } : undefined);
}

/**
 * Capture the first timestamped node in the read band and restore its exact offset after a mutation.
 */
export function createTimelineAnchors({ messagesDiv, liveCardRecords, band = () => null, flowTop = null, surface = () => {} }) {
    // Every offset of the bookmark, a line's inside its timeline too, is where rows lie (`flowTop`), not as drawn: the phone
    // drawer scales the room card, a press a row, and a place saved under one scale comes back under another.
    const flowAt = (node, noteContent = false) => {
        const point = noteContent ? timelineContentPoint(node) : node;
        return flowTop?.(point) ?? (point.getBoundingClientRect().top - messagesDiv.getBoundingClientRect().top)
            / (messagesDiv.getBoundingClientRect().height / messagesDiv.offsetHeight || 1);
    };
    function captureVisibleTimelineAnchor(excludeNode = null, { inPlace = true, duringWrite = false } = {}) {
        // Anchor a timestamped message, not Load older or a typing bubble.
        const nodes = Array.from(messagesDiv.children).filter(
            (node) => node !== excludeNode && !excludeNode?.contains?.(node)
                && !node.classList.contains('typing-bubble') && !node.classList.contains('chat-load-older'),
        );
        const messagesRect = messagesDiv.getBoundingClientRect();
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
        if (!topNode.dataset?.historyId && !topNode.classList.contains('chat-live-card')) {
            // Media owns a layout wrapper around keyed bubbles, the saved preview (chat_preview.js) its rows.
            // Save the physical child being read, not an unidentifiable wrapper.
            node = [...(topNode.querySelectorAll?.('[data-history-id], [data-preview-history-id]') || [])]
                .find(child => child.getBoundingClientRect().bottom > bandTop) || topNode;
        }
        if (topNode.classList.contains('chat-live-card')) {
            const selector = [
                '.chat-live-card', '[data-live-summary-button]', '[data-live-title]', '[data-live-activity]',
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
                    offset: flowAt(item),
                });
            }
        }
        const scrollBox = node?.closest?.(BOUNDED_BOX) || null;
        const cardChain = [];
        let card = node.classList.contains('chat-live-card') ? node : node.closest?.('.chat-live-card');
        while (card && messagesDiv.contains(card)) {
            cardChain.push({
                node: card, taskId: card.dataset?.taskId || '',
                offset: flowAt(card),
            });
            card = card.parentElement?.closest?.('.chat-live-card') || null;
        }

        const ts = topNode.dataset?.ts || '';
        const anchorRole = CARD_HEADER.find((candidate) => node.matches?.(candidate)) || '';
        const lineKey = node.matches?.('.chat-live-line') ? (node.dataset?.liveLineKey || '') : '';
        const contentTaskId = contentTaskOf(node) || cardChain[0]?.taskId;
        const lineItem = lineKey ? liveCardRecords.get(contentTaskId)?.items
            .find(item => item.lineKey === lineKey) : null;
        const lifecycleKey = String(lineItem?.dedupeKey || '');
        const timeline = !inPlace && node.closest?.('[data-live-timeline]'), inner = !inPlace && innerBox(node);
        // A fresh layout write may scroll Notes to keep its words, not its border. A saved bookmark still measures the row.
        const noteContent = duringWrite && inPlace && lineKey && scrollBox?.matches?.('[data-live-timeline]');
        return {
            node,
            // The line's physical source selects its page; its immutable row or
            // lifecycle key below selects the line inside that page's mixed card.
            historyId: lineItem?.historyId || lineItem?.sourceHistoryId
                || node.closest?.('[data-history-id]')?.dataset?.historyId
                || node.dataset?.previewHistoryId || topNode.dataset?.historyId || '',
            reviewKey: ['reviewAttemptDetail', 'reviewAttempt', 'reviewGroup', 'reviewSection']
                .find(key => node.dataset?.[key]) || '',
            reviewValue: node.dataset?.reviewAttemptDetail || node.dataset?.reviewAttempt
                || node.dataset?.reviewGroup || node.dataset?.reviewSection || '',
            cardChain,
            ...(contentTaskId && contentTaskId !== cardChain[0]?.taskId ? { contentTaskId } : {}),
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
            ...(noteContent ? { noteContent: true } : {}),
            ...(timeline && messagesDiv.contains(timeline) ? { timelineOffset: flowAt(node) - flowAt(timeline) } : {}),
            ...(inner ? { innerTop: inner.scrollTop } : {}),
            shift() { const out = { delta: 0 }; restoreVisibleTimelineAnchor(this, { out }); return out.delta; },
            clientMessageId: topNode.dataset?.clientMessageId || '',
            // A row only a live frame drew has no history identity yet: its address finds it.
            ...(node === topNode && topNode.dataset?.rowAddress ? { rowAddress: topNode.dataset.rowAddress } : {}),
            ...(topNode.classList.contains('is-folded') ? { folded: true } : {}),
            ts,
            ordinal: ts ? nodes.filter((item) => item.dataset?.ts === ts).indexOf(topNode) : -1,
            offset: flowAt(node, noteContent),
            topOffset: flowAt(topNode),
        };
    }

    function restoreVisibleTimelineAnchor(anchor, { exact = false, cardOnly = false, work = null, neighbours = true, out = null } = {}) {
        if (!anchor) return false;
        const inPlace = !exact && !cardOnly;
        const rect = messagesDiv.getBoundingClientRect(), scale = rect.height / messagesDiv.offsetHeight || 1;
        const bandOffset = (Math.max(rect.top, band()?.top ?? rect.top) - rect.top) / scale;  // capture's bandTop, feed px
        const isRendered = (node) => {
            if (!node?.isConnected || !messagesDiv.contains(node)) return false;
            const rect = node.getBoundingClientRect();
            return node.getClientRects().length > 0 && rect.width > 0 && rect.height > 0;
        };
        const restoreNode = (node, offset, noteContent = false) => {
            if (!isRendered(node)) return false;
            const nodeRect = node.getBoundingClientRect();
            // A card or bubble its offset would put wholly above the band stands at the band, also when it is only the
            // nearest place (cardOnly): a card that shrank since (a portal now) is seen, not landed out of sight.
            let targetOffset = (inPlace || cardOnly) && offset < bandOffset && (node.classList?.contains?.('chat-card-bubble')
                || node.classList?.contains?.('chat-live-card')) && nodeRect.height / scale + offset <= bandOffset ? bandOffset : offset;
            if (inPlace && node === anchor.node && anchor.scrollBox && anchor.scrollBox !== node
                && anchor.scrollBox.contains?.(node)) {
                targetOffset -= anchor.scrollBox.scrollTop - (anchor.boxScrollTop || 0);
            }
            const delta = flowAt(node, noteContent) - targetOffset;
            // A node still in place leaves the feed alone: even a write of the
            // same scrollTop stops a scroll the engine animates (WebKit's End).
            // Subpixel transform noise rounds down in WebKit's scrollTop setter; writing it every frame drifts.
            if (Math.abs(delta) > 0.5) {
                if (out) out.delta = delta;
                else messagesDiv.scrollTop += delta;
            }
            return true;
        };
        const restoreFallback = (gone = false) => {
            if (exact && !gone || !Array.isArray(anchor.fallbacks)) return false;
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

        // The saved node found: its owner timeline puts it back at its offset there (that scroll moves the node, by
        // whole pixels as an engine keeps a scroll: WebKit floors a part, and a measure a hair short would move the
        // line a pixel), then its own box scrolls. A box that is missing, or an own box that cannot reach its scroll,
        // is not exact. A timeline at its scroll limit has done what it can: its node still takes the exact feed
        // offset, and a reflowed earlier row only moves the box around it.
        const restoreSaved = (node, noteContent = false) => {
            if (exact && (anchor.lineKey || anchor.reviewKey) && !historyNodeInRoom(node)) return false;
            if (!anchor.folded) surface(node);  // read whole, a line since (earlier_words.js): it opens again
            const timeline = node.closest?.('[data-live-timeline]'), inner = innerBox(node);
            let settled = true;
            if (Number.isFinite(anchor.timelineOffset)) {
                const miss = () => flowAt(node) - flowAt(timeline) - anchor.timelineOffset;
                if (timeline) timeline.scrollTop += Math.round(miss());
                settled = Boolean(timeline) && (Math.abs(miss()) <= 1 || (miss() > 0
                    ? timeline.scrollTop >= timeline.scrollHeight - timeline.clientHeight - 1
                    : timeline.scrollTop <= 0));
            }
            if (Number.isFinite(anchor.innerTop)) {
                if (inner) inner.scrollTop = anchor.innerTop;
                settled = settled && Boolean(inner) && Math.abs(inner.scrollTop - anchor.innerTop) <= 1;
            }
            return restoreNode(node, anchor.offset, noteContent) && (settled || !exact);
        };
        if (exact ? isRendered(anchor.node) && restoreSaved(anchor.node)
            : restoreNode(anchor.node, anchor.offset, anchor.noteContent)) return true;

        const historyId = anchor.historyId || anchor.id, { rowAddress } = anchor;
        if ((historyId || rowAddress) && !anchor.lineKey && !anchor.reviewKey && !anchor.anchorRole) {
            const node = historyId ? Array.from(messagesDiv.querySelectorAll('[data-history-id]')).find(item => item.dataset.historyId === historyId)
                : Array.from(messagesDiv.children).find(item => item.dataset?.rowAddress === rowAddress);
            if (isRendered(node)) return restoreSaved(node);
        }

        const cardChain = Array.isArray(anchor.cardChain) && anchor.cardChain.length ? anchor.cardChain : [];
        // The nearest place of a card folded into its next attempt (its hidden shell, task_episodes.js) is the card shown
        // in its place, a Main portal once the work moved to a Project.
        const resolveCard = (entry) => {
            if (isRendered(entry?.node)) return entry.node;
            if (!entry?.taskId) return null;
            const root = liveCardRecords.get(entry.taskId)?.root;
            const shown = cardOnly && root?.hidden && root.dataset?.episodeOf ? liveCardRecords.get(root.dataset.episodeOf)?.root : root;
            return isRendered(shown) ? shown : null;
        };
        const ownerCard = resolveCard(cardChain[0]), owner = liveCardRecords.get(anchorTaskId(anchor));
        // A card that left the feed while its record stays (task_origin.js) leaves its place to the rows that followed it.
        if (liveCardRecords.get(cardChain.at(-1)?.taskId)?.root.isConnected === false && restoreFallback(true)) return true;
        const reviews = owner?.reviewsHostEl || ownerCard, timeline = owner?.timelineEl || ownerCard;
        if (reviews && anchor.reviewKey && !cardOnly) {
            const node = Array.from(reviews.querySelectorAll('[data-review-section], [data-review-group], [data-review-attempt], [data-review-attempt-detail]'))
                .find(item => item.dataset?.[anchor.reviewKey] === anchor.reviewValue);
            if (isRendered(node)) return restoreSaved(node);
        }
        if (timeline && anchor.lineKey && !cardOnly) {
            const item = timelineItemForAnchor(owner, anchor);
            const lineKey = item?.lineKey || (anchor.lineHistoryId || anchor.lineLifecycleKey ? '' : anchor.lineKey);
            const line = Array.from(timeline.querySelectorAll('.chat-live-line')).find(candidate => candidate.dataset?.liveLineKey === lineKey
                && (owner?.timelineEl || candidate.closest('.chat-live-card') === ownerCard));
            if (isRendered(line)) return restoreSaved(line, anchor.noteContent);
        }
        if (ownerCard && anchor.anchorRole) {
            const roleNode = Array.from(ownerCard.querySelectorAll(anchor.anchorRole))
                .find((candidate) => candidate.closest('.chat-live-card') === ownerCard);
            if (isRendered(roleNode)) return restoreSaved(roleNode);
        }
        if (exact && (anchor.lineKey || anchor.reviewKey || anchor.anchorRole)) return false;
        if (exact && cardChain.length && ownerCard && restoreSaved(ownerCard)) return true;
        if (exact && !anchor.clientMessageId) return false;
        for (const entry of cardChain) {
            if (inPlace && entry.offset < bandOffset && restoreFallback()) return true;
            if (restoreNode(resolveCard(entry), entry.offset)) return true;
        }
        // Before mere neighbours (`neighbours: false` leaves them to its caller: Back reads a let-go page first), the card
        // its caller ties to the saved cards' work (room_work.js Back: its portal).
        if (cardOnly) return restoreNode(work?.(), cardChain.at(-1)?.offset ?? anchor.offset) || (neighbours && restoreFallback());

        let node = isRendered(anchor.topNode) ? anchor.topNode : null;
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
            node: _node, topNode: _topNode, cardChain, fallbacks,
            scrollBox: _scrollBox, boxScrollTop: _boxScrollTop, noteContent: _noteContent, shift: _shift, ...fields
        } = anchor;
        const savedFallbacks = (fallbacks || []).filter((f) => f.historyId || f.clientMessageId)
            .map(({ historyId, clientMessageId, offset }) => ({ historyId, clientMessageId, offset }));
        return { ...fields, cardChain: (cardChain || []).map(({ taskId, offset }) => ({ taskId, offset })),
            ...(savedFallbacks.length ? { fallbacks: savedFallbacks } : {}) };
    }

    /** Positioning waits for the data owners of the saved place: the Review
     * detail it names and the full output an expanded line is still fetching. */
    function anchorOwnersReady(anchor, reviewReady) {
        const taskId = anchorTaskId(anchor);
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
        const { dedupeKey, occurrenceKey, pendingRow, replyAddress } = record.items[index];
        if (pendingRow || replyAddress) break;
        if (dedupeKey?.startsWith('subagent-progress:')) return dedupeKey;
        if ([dedupeKey, occurrenceKey].some((key) => key?.startsWith('reasoning:'))) break;
    }
    return `subagent-progress:${occurrence}`;
}

/** A report of an earlier ending stays readable but never paints the card's current phase. */
export function applyEarlierChildLine(record, summary, row, ts, rawTs) {
    if (row?.history_id) return mergeHistoricalTimelineItem(record, summary, row, ts);
    const { dedupeKey: syntheticKey, headline } = summary;
    const held = record.items.find(item => item.dedupeKey === syntheticKey);
    if (held) return enrichChildReport(held, summary);
    updateLiveTimelineItem(record, summary, { ts, rawTs, syntheticKey, headline, inPlaceByKey: true });
    sortBySource(record);
    return true;
}

/** Update one live timeline item using the same keys the card's producer owns.
 * Historical source-addressed insertions use mergeHistoricalTimelineItem; live
 * lifecycle notes keep their existing in-place semantics and disclosure key.
 */
export function updateLiveTimelineItem(record, summary, { ts, rawTs, syntheticKey, headline, inPlaceByKey, whole = false }) {
    // A delegated observation is its own source record; its projection is per seq.
    if (summary.activity) return appendDelegatedItem(record, summary, { ts, rawTs, syntheticKey, headline });
    if (summary.waitEpisode) {
        const { changed, index } = foldWaitRow(record, summary, { ts, sourceTs: rawTs });
        return { timelineUpdate: !changed ? 'duplicate-skip' : index === -1 ? 'append' : 'patch-at', patchIndex: index };
    }
    let timelineUpdate = 'none', patchIndex = -1;
    const lastIdx = record.items.length - 1;
    const named = Boolean(summary.pendingRow || summary.replyAddress);
    const cardRow = syntheticKey.startsWith('cardrow|');
    const inPlace = cardRow || inPlaceByKey && !(named && syntheticKey.startsWith('subagent-progress:'));
    if (named && !inPlace) {
        const prior = findTimelineSource(record.items, summary);
        if (prior) {
            // History may precede both the receipt and the early CHAT frame it names. Keep its revised words and position.
            if (summary.pendingRow) prior.pendingRow ||= summary.pendingRow;
            return { timelineUpdate: 'duplicate-skip', patchIndex };
        }
    }
    const existingIdx = named && !inPlace ? -1 : record.items.findIndex((it) =>
        (it.dedupeKey === syntheticKey || it.occurrenceKey === syntheticKey) && (inPlace || !it.pendingRow && !it.replyAddress));
    if (existingIdx !== -1 && inPlace) {
        const it = record.items[existingIdx];
        const stored = summary.storedHistoryId, stem = rowAddressStem(summary.replyAddress);
        if (cardRow && blocksLiveCardRowReplacement(it, summary, rawTs)) {
            if (!adoptsCardRowAddress(it, summary)) {
                rememberPendingCardEdit(record, it, summary, rawTs);
                return { timelineUpdate: 'duplicate-skip', patchIndex };
            }
            Object.assign(it, { replyAddress: summary.replyAddress, replyRole: summary.replyRole,
                replyAuthorLabel: summary.replyAuthorLabel, replyAuthorDefault: summary.replyAuthorDefault,
                replyWords: summary.replyWords,
                // Live adoption adds the address, but the previously unaddressed carrier still only locates a page.
                sourceHistoryRevision: undefined,
                ...(stored && { storedHistoryId: stored }) });
            return { timelineUpdate: 'patch-at', patchIndex: existingIdx };
        }
        const sameSource = matchesTimelineStoredRow(it, stored, stem);
        const patch = {
            replyAddress: summary.replyAddress, replyRole: summary.replyRole,
            replyAuthorLabel: summary.replyAuthorLabel, replyAuthorDefault: summary.replyAuthorDefault,
            pendingRow: summary.pendingRow || undefined, storedHistoryId: summary.storedHistoryId || undefined,
            cardRowRevision: summary.cardRowRevision, phase: summary.phase || it.phase,
            headline: headline || it.headline, fullHeadline: summary.fullHeadline || headline || it.fullHeadline,
            body: summary.body || '', fullBody: (whole ? summary.fullBody : summary.fullBody || summary.body || it.fullBody) || '',
            ...timelineReadFields(summary, it),
            evidenceRef: summary.evidenceRef || it.evidenceRef || null,
            // A call's failure frame replaces its receipt start: the row is content again once it reports an error.
            receipt: Boolean(summary.receipt), ts: ts || it.ts,
            // An unaddressed revision keeps its earlier page locator until history brings its own.
            ...(cardRow && !sameSource ? { historyId: undefined, sourceTs: rawTs,
                ...(summary.replyAddress && { sourceHistoryId: undefined, sourceHistoryRevision: undefined, historyPosition: undefined }) } : {}),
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
        else {
            Object.assign(it, patch);
            // A stored row's live echo is that one occurrence: it rewords its line, never a second count.
            if (!syntheticKey.startsWith('history:')) it.count += 1;
            timelineUpdate = 'patch-last';
        }
    } else if (existingIdx !== -1) {
        // An older duplicate only refreshes its timestamp.
        record.items[existingIdx].ts = ts || record.items[existingIdx].ts;
        timelineUpdate = 'duplicate-skip';
    } else {
        // A card has just one tool disclosure. Keep its key even if a cancelled read removes the row between visits.
        const lineKey = syntheticKey === toolFoldKey(record) ? syntheticKey : `line-${Date.now()}-${Math.random().toString(16).slice(2)}`;
        record.items.push({
            replyAddress: summary.replyAddress, replyRole: summary.replyRole,
            replyAuthorLabel: summary.replyAuthorLabel, replyAuthorDefault: summary.replyAuthorDefault,
            pendingRow: summary.pendingRow || undefined, storedHistoryId: summary.storedHistoryId || undefined,
            cardRowRevision: summary.cardRowRevision, phase: summary.phase || 'working',
            headline: headline || tx('Update'), fullHeadline: summary.fullHeadline || headline || tx('Update'),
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

const toolFoldKey = record => `tools|${record.groupId}`;

/** A new attempt retires only the old aggregate, not the invocation history or its disclosure: the row says `view`, the
 *  fold's projection, in place (its key, node and expansion stay). Only retireToolFoldRow takes the row away. */
export function resetToolFoldRow(record, view) {
    const row = record.items?.find(item => item.dedupeKey === toolFoldKey(record));
    if (!row) return;
    retiringRows.delete(row); placeholders.delete(row); finalRows.delete(row);
    Object.assign(row, { headline: view.headline, fullHeadline: view.headline,
        fullBody: view.fullBody, phase: view.phase, receipt: view.receipt });
    record.paintTimeline?.(record);
}

// A retired estimate's slot survives the selecting pass and any ongoing catch-up read in its room, saying that read
// (`placeholders`, retranslated with the card) until it settles. A final retirement waits for no read.
const retiringRows = new WeakSet(), placeholders = new WeakSet(), finalRows = new WeakSet();
const placeholderWords = () => {
    const headline = tx('Tool calls');
    return { headline, fullHeadline: headline, fullBody: tx('Loading saved history…') };
};

/** The new attempt has no evidence yet. While the room's history catch-up runs (a reconnect's, a return's to a room
 *  left unheld), retire the estimate immediately but let history fill its existing slot, preserving the node, expansion
 *  and focus in either arrival order. The room supplies that read's promise, which settles on paint, failure or
 *  cancellation. An ordinary selection can fill the slot in its synchronous pass. If neither supplies evidence, retire
 *  the row and update Notes in the viewport write. A proven zero (`view.displayCount` 0) has nothing a read could add:
 *  it retires at once, saying no read, even when an earlier retirement is still waiting. A card its room has let go
 *  (`record.alive`) only leaves its model: nothing is painted or focused for it. */
export function retireToolFoldRow(record, view) {
    const row = record.items?.find(item => item.dedupeKey === toolFoldKey(record));
    const final = view?.displayCount === 0;
    if (!row || retiringRows.has(row) && !(final && !finalRows.has(row))) return;
    retiringRows.add(row);
    if (final) { finalRows.add(row); placeholders.delete(row); }
    else if (record.toolHistory?.()) {
        placeholders.add(row);
        Object.assign(row, placeholderWords(), { phase: 'result' });
        record.paintTimeline?.(record);
    }
    const settle = () => {
        if (!retiringRows.has(row)) return;
        const pending = !finalRows.has(row) && record.toolHistory?.();
        if (pending) { void pending.then(settle); return; }
        retiringRows.delete(row); placeholders.delete(row); finalRows.delete(row);
        const index = record.items.indexOf(row), el = record.timelineEl;
        if (index < 0) return;
        record.items.splice(index, 1);
        // A released card has no paint left; an away room owes the timeline and Notes to its return (chat.js).
        if (record.alive?.() === false || record.oweToolRetirement?.()) return;
        const node = Array.from(el?.children || []).find(child => child.dataset?.liveLineKey === String(row.lineKey || ''));
        const doc = el?.ownerDocument, active = doc?.activeElement;
        const focused = node?.contains(active);
        // A writer outside a frame (chat.js `write`).
        (record.write || (write => write()))(() => { record.paintTimeline?.(record); record.paintNotes?.(); });
        if (!focused || doc.hasFocus?.() === false || (doc.activeElement !== active && doc.activeElement !== doc.body)) return;
        const room = record.toolFocusRoom?.();
        if (record.toolFocusRoom && !room) return;
        const episode = el.parentElement?.open ? el.parentElement.querySelector(':scope > summary') : null;
        const target = episode || record.disclosureEl;
        (target?.isConnected ? target : room)?.focus?.({ preventScroll: true });
    };
    queueMicrotask(settle);
}

/** Live frames and host metrics upsert one folded tool row, keeping its first position and time through a burst. The row
 *  is its fold's whole projection (`whole`): a call that left the fold takes its name out of the row's body too. A view
 *  with nothing to say (toolEvidenceView `visible`) draws no row and retires one, live, on replay and at the ending
 *  alike; a call's own diagnostic is its caller's. */
export function upsertToolFoldRow(record, view, ts, rawTs) {
    if (view.visible === false) { retireToolFoldRow(record, view); return { timelineUpdate: 'none' }; }
    const syntheticKey = toolFoldKey(record);
    const held = record.items.find((item) => item.dedupeKey === syntheticKey);
    // Folded again before its retirement: the row lives on (retireToolFoldRow).
    if (held) { retiringRows.delete(held); placeholders.delete(held); finalRows.delete(held); }
    return updateLiveTimelineItem(record, view, {
        ts: held ? '' : ts, rawTs, syntheticKey, headline: view.headline, inPlaceByKey: true, whole: true,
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
