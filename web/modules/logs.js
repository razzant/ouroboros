import { escapeHtml, escapeHtmlAttr, formatMsgTime, isoMicros, machineWords, plainActivityText } from './utils.js';
import { apiFetch } from './api_client.js';
import { setInlineStatus } from './ui_helpers.js';
import { coordinatorLine, harnessIdentityMarkup } from './harness_presentation.js';
import { executorChip } from './executor_card_facts.js';
import { selectionInside as selectionWithin } from './chat_activity.js';
import {
    LOG_CATEGORIES,
    categorizeLogEvent,
    logRowFailed,
    duplicateLogEventKey,
    formatReviewProjection,
    getLogTaskGroupId,
    isGroupedTaskEvent,
    summarizeLogEvent,
    serviceOutputLinksHtml,
    taskPresentation,
} from './log_events.js';
import { markView, paintStatusMark, statusMarkHtml } from './status_mark.js';
import { bindScrollFade } from './scroll_fade.js';
import { revealStripChoice } from './page_header.js';
import { createLogRaw, logRawHtml } from './logs_raw.js';
import { stopEpisode } from './cancel_presentation.js';
import { bindLocalContextReport } from './context_report_host.js';
import { bindLibrary } from './library_pages.js';
import { fmt, tr, tx, withPassiveLookups } from './i18n.js';

/** Dashboard › Logs (docs/ARCHITECTURE.md §3 "Dashboard"). The panel's entries are data first: every live frame and
 * backfilled row updates its entry (task grouping, ×N collapse, the sticky Errors filter, the settled headline) whether
 * or not the panel is on screen, while the DOM follows only a shown panel. Hidden, the panel writes no node and reads no
 * history; shown again it places what changed newest first, RENDER_CHUNK entries a frame, so a burst that arrived
 * meanwhile never becomes one long rebuild. Every event is one shared fold whose summary is its head: a task's opens
 * its timeline, whose rows exist while it is open; an event's opens its facts and its record, which pins one compact
 * row's source or received event while open, pages asynchronously and offers a full download (logs_raw.js). The reader
 * keeps their place across hide and show: following the newest entry, or on the entry they were reading. The compact
 * history says what it left out: the fields a row's view omits (in its record) and the damaged records a read skipped
 * (in the status line). The panel is one Dashboard tab body, its scroller; an event is one tray of the list's one card
 * (U026-U035). Only a failure has a chip: the shared outcome's word and tone, beside the failure's own words. */

// The kinds of damaged record a compact read skips (`gaps`, ouroboros/gateway/logs.py); an unknown kind is shown as named.
const GAP_WORDS = { malformed_jsonl: 'malformed line', incomplete_live_line: 'unfinished live line', torn_archive_line: 'torn archive line' };

// An event's time, said by this one function: Main's clock at its head's end (utils.js formatMsgTime), its tooltip the
// exact moment to the second, as a Main message's time carries its date (chat_text_bubble.js), which leads its facts.
const timeOf = (ts) => formatMsgTime(ts) || { short: '', exact: '' };
// A task's id is a fact of its event, said whole where the event opens; its head says what happened (owner 27.11.2026).
const taskFact = (id) => (id ? fmt('task {id}', { id: String(id) }) : '');
// Words an author wrote (narration, an executor's message) read as text, without Markdown's marks (utils.js).
const wordsOf = (view, text) => (view.markdown && text ? plainActivityText(text) : text);
// A task card's words: its latest event's name, else its words; a failure's: its own words, else its name (a failed
// ending's name is its chip). Each card keeps the event that said them, so a language change says them again.
const cardWords = (view) => wordsOf(view, view.headline || view.body) || tx('Task activity');
// A stop names the reason it last learned, not a watchdog pass's bookkeeping; a settled one says its outcome.
function sayCard(record, view) {
    if (record.stop) Object.assign(record, { name: view.pending || view.headline, words: wordsOf(view, view.body) });
    else record.words = cardWords(view);
}
const failureWords = (view, settles) => wordsOf(view, view.body) || (settles ? '' : view.headline);

// What a compact row's view leaves out (`_raw.omitted_fields`, at most 64 names of `omitted_field_count`); its record has it.
function omittedNote(evt) {
    const names = Array.isArray(evt?._raw?.omitted_fields) ? evt._raw.omitted_fields.map(String) : [];
    const count = Math.max(names.length, Number.isSafeInteger(evt?._raw?.omitted_field_count) ? evt._raw.omitted_field_count : 0);
    if (!count) return '';
    const more = count - names.length;
    const left = names.length ? `${names.join(', ')}${more ? ` and ${more} more` : ''}` : `${count} fields`;
    return `Left out of this view: ${left}. The record below reads the whole row.`;
}

export function initLogs({ ws, state, mount, setControls, setBeforePageLeave, stateSnapshots = null }) {
    const MAX_LOGS = 500;
    const MAX_TASK_EVENTS = 30;
    // Entries placed per frame while a shown panel catches up with what changed while it was hidden.
    const RENDER_CHUNK = 40;
    const duplicateWindowMs = 5000;
    const duplicateState = new Map();
    const taskGroups = new Map();
    // Every entry the panel holds, oldest first: the panel's order. An entry that changes moves to the end.
    const entries = new Map();
    // Entries whose node does not show their latest state yet (or has none).
    const stale = new Set();
    const entryOf = new WeakMap();  // an entry's node → the entry
    const removedNodes = new Set(); // hidden trimming owes DOM removal until the next showing
    // Exact-duplicate guard so a backfilled row and its live-stream twin (or a
    // reconnect re-backfill) render once. Bounded; a rare full clear briefly
    // disables the guard, which at worst re-shows one row — never drops one.
    const renderedLogKeys = new Set();
    let backfillRevision = 0, order = 0, nextId = 0, painting = false, batching = false;
    // Recent history is owed to the panel: read when it is shown, again after every reconnect.
    let backfillOwed = true, backfillAbort = null, socketDown = false, disconnects = 0;
    // A history read in progress keeps the empty line quiet; Clear's time is said until an event comes.
    let historyLoading = false, clearedAt = '';
    let languageOwed = false;
    // The reader follows the newest entry (`pinned`) or reads an entry (`anchor`); `ownTop` is this module's own scroll.
    let pinned = true, anchor = null, ownTop = null, selectionInside = false, settleQueued = false;

    // The filter shows the kinds chosen, every kind while none is: All, lit at rest. The choice lives in
    // `state.activeFilters`, which meant the kinds SHOWN before (all six at rest, one turned off to narrow): read once
    // here, a kind it still shows stays chosen and all six (or none) is the rest, so what the owner saw stays.
    const KINDS = Object.keys(LOG_CATEGORIES);
    const choice = state.activeFilters || {};
    if (KINDS.every((key) => choice[key])) KINDS.forEach((key) => { choice[key] = false; });
    state.activeFilters = choice;
    const narrowed = () => KINDS.some((key) => state.activeFilters[key]);
    const shows = (category) => !narrowed() || Boolean(state.activeFilters[category]);

    // The list is one plain scroller. Its filter rail, a supported Windows shell's local requests action
    // (context_report_host.js) and Clear belong to the section's header; moving the nodes keeps their handlers and
    // counts. The history line and empty line belong to the card.
    const page = document.createElement('div');
    page.id = 'page-logs';
    page.className = 'dashboard-body settings-logs-panel scroll-fade-y';
    page.innerHTML = `
        <div class="logs-filters"><div class="logs-kinds app-tab-strip scroll-fade-x" id="log-filters" role="group" aria-label="Show" data-scroll-x>${
            Object.entries({ '': 'All', ...LOG_CATEGORIES }).map(([key, label]) => `<button type="button" class="filter-chip" data-log-kind="${key}"><span class="filter-chip-label">${label}</span><span class="filter-count"></span></button>`).join('')
        }</div><div class="logs-local-report" data-local-context-report hidden></div>
        <div class="logs-actions"><button type="button" class="btn btn-default" data-open-library aria-haspopup="dialog">Library</button>
        <button type="button" class="btn btn-default logs-clear-list" id="btn-clear-logs">Clear</button></div></div>
        <section class="ui-card logs-card">
            <div class="ui-status logs-history-status" role="status"></div>
            <p class="logs-empty" data-log-empty data-i18n-skip hidden><span data-log-empty-words></span><button type="button" class="btn btn-ghost btn-sm" data-log-show-all hidden></button></p>
            <div id="log-entries"></div>
        </section>
    `;
    mount.appendChild(page);
    bindScrollFade(page);  // the Logs panel is mounted after the app-wide pass; its newest end is hidden at first paint

    const filtersDiv = page.querySelector('#log-filters');
    const disposeLibrary = bindLibrary(page.querySelector('[data-open-library]'));
    bindScrollFade(filtersDiv, { axis: 'x' });  // a phone's one scrolling line fades where chips hide
    const { dispose: disposeLocalReport, retry: retryLocalReport } = bindLocalContextReport(page.querySelector('[data-local-context-report]'));
    const logEntries = page.querySelector('#log-entries');
    const historyStatus = page.querySelector('.logs-history-status');
    const emptyLine = page.querySelector('[data-log-empty]');
    const emptyWords = emptyLine.querySelector('[data-log-empty-words]');
    const showAll = emptyLine.querySelector('[data-log-show-all]');
    // The section's sheets decide whether its page column is drawn (a one-column list hides it): a panel with no box
    // is not shown, whatever its tab.
    function isLogsVisible() {
        return state.activePage === 'dashboard' && state.dashboardActiveSubtab === 'logs' && !document.hidden
            && page.getClientRects().length > 0;
    }

    const raw = createLogRaw({ visible: isLogsVisible });
    setBeforePageLeave?.(() => { if (isLogsVisible()) raw.rememberSelection(); });

    // A live entry never yanks the view away from history the reader scrolled
    // up to: following sticks only while the reader is at the bottom of the tab
    // body, the scroller. The reader's own scroll decides it; this module's
    // placements do not. Deliberate jumps (a filter, Clear) follow the newest entry again.
    const PINNED_SLACK_PX = 48;
    function isPinnedToLatest() {
        return page.scrollHeight - page.scrollTop - page.clientHeight <= PINNED_SLACK_PX;
    }
    function noteReader() {
        if (!isLogsVisible() || (ownTop !== null && page.scrollTop === ownTop)) return;
        ownTop = null;
        pinned = isPinnedToLatest();
        anchor = pinned ? null : captureAnchor();
    }
    // The first two entries on screen and where they stand: the second keeps the place when the first moves away.
    function captureAnchor() {
        const box = page.getBoundingClientRect();
        const marks = [];
        for (const node of logEntries.children) {
            const entry = entryOf.get(node);
            if (!entry || node.hidden) continue;
            const rect = node.getBoundingClientRect();
            if (rect.bottom <= box.top) continue;
            marks.push({ entry, order: entry.order, offset: rect.top - box.top });
            if (marks.length === 2) break;
        }
        return marks;
    }
    function anchorTop() {
        for (const mark of anchor || []) {
            const node = mark.entry.node;
            if (mark.entry.removed || mark.entry.order !== mark.order || node?.parentElement !== logEntries) continue;
            return page.scrollTop + node.getBoundingClientRect().top - page.getBoundingClientRect().top - mark.offset;
        }
        pinned = true;  // the entry read left this view (trimmed or cleared): the newest one is the place
        return page.scrollHeight;
    }
    function settle() {
        if (!isLogsVisible()) return;
        page.scrollTop = pinned ? page.scrollHeight : anchorTop();
        ownTop = page.scrollTop;
    }
    function settleSoon() {
        if (settleQueued) return;
        settleQueued = true;
        requestAnimationFrame(() => { settleQueued = false; settle(); });
    }
    function follow() {
        pinned = true;
        anchor = null;
        settleSoon();
    }

    function updateVisibility(entry) {
        if (entry.node) entry.node.hidden = !shows(entry.category);
        raw.exposure();
    }

    // One line says why the list shows nothing (U033): every event filtered out (with Show all), the owner's
    // Clear, or no event yet; nothing while the history is still loading (its own line says so). It reads the
    // entries, not the nodes a shown panel may still be placing, and is written only while the panel shows.
    function updateEmptyState() {
        if (!isLogsVisible()) return;
        syncFilterChips();
        const quiet = [...entries.values()].some((entry) => shows(entry.category))
            || (historyLoading && !entries.size);
        if (emptyLine.hidden !== quiet) emptyLine.hidden = quiet;
        if (quiet) return;
        // These words are already rendered (including the time); the overlay never uses them as source keys.
        const filtered = entries.size > 0;
        const words = filtered ? `${tx('The filters hide every event.')} ` : clearedAt
            ? fmt('Cleared at {time}. New events appear here.', { time: timeOf(clearedAt).short })
            : tx('No events yet. New events appear here.');
        setText(emptyWords, words);
        const hideAction = !filtered;
        if (showAll.hidden !== hideAction) showAll.hidden = hideAction;
        setText(showAll, filtered ? tx('Show all') : '');
    }

    // Skills' chips: All leads, lit while no kind is chosen; a kind pressed is lit beside the others chosen, All pressed
    // clears the choice. Each counts the entries held of it ("Errors 2"), one with none hides unless chosen; while the
    // first history read is in flight with nothing held, no count is said and nothing hides.
    const chips = new Map([...filtersDiv.querySelectorAll('[data-log-kind]')].map((chip) => [chip.dataset.logKind, chip]));
    function syncFilterChips() {
        const known = !historyLoading || entries.size > 0;
        const counts = { '': entries.size };
        for (const entry of entries.values()) counts[entry.category] = (counts[entry.category] || 0) + 1;
        chips.forEach((chip, key) => {
            const lit = key ? Boolean(state.activeFilters[key]) : !narrowed();
            chip.classList.toggle('active', lit);
            chip.setAttribute('aria-pressed', String(lit));
            setText(chip.querySelector('.filter-count'), known ? String(counts[key] || 0) : '');
            chip.hidden = known && Boolean(key) && !counts[key] && !lit;
        });
    }

    function choose(key) {
        if (key) state.activeFilters[key] = !state.activeFilters[key];
        else KINDS.forEach((kind) => { state.activeFilters[kind] = false; });
        entries.forEach(updateVisibility);
        updateEmptyState();
        follow();
        revealStripChoice(filtersDiv, chips.get(key));
    }

    chips.forEach((chip, key) => chip.addEventListener('click', () => choose(key)));

    // The empty line's Show all is All pressed: every kind shown.
    emptyLine.addEventListener('click', (event) => {
        if (event.target?.closest?.('[data-log-show-all]')) choose('');
    });

    // ---- The entries (data) --------------------------------------------------------------------------------------

    // An update moves its entry to the end and restamps it (`order`): an anchored reader lets a moved entry go. An entry
    // already last among the shown ones stays where the reader sees it, so it keeps its stamp and the reader their place.
    function touch(entry) {
        if (!lastShown(entry.node)) entry.order = ++order;
        entries.delete(entry.id);
        entries.set(entry.id, entry);
        stale.add(entry);
        if (batching) return;
        trim();
        paint();
    }

    function lastShown(node) {
        if (node?.parentElement !== logEntries) return false;
        let next = node.nextElementSibling;
        while (next?.hidden) next = next.nextElementSibling;
        return !next;
    }

    function trim() {
        while (entries.size > MAX_LOGS) drop(entries.values().next().value);
    }

    // A merged history is older than what arrived live while it was owed: every entry takes its place by time (U035),
    // the oldest past the bound leaves. Only moved nodes are written (`place`); an anchored reader's entries keep their stamp.
    function sortByTime() {
        const sorted = [...entries.values()].sort((a, b) => a.at - b.at);
        entries.clear();
        for (const entry of sorted) { entries.set(entry.id, entry); stale.add(entry); }
        trim();
    }

    function drop(entry) {
        entries.delete(entry.id);
        stale.delete(entry);
        entry.removed = true;
        if (taskGroups.get(entry.groupId) === entry) taskGroups.delete(entry.groupId);
        if (entry.dedupeKey && duplicateState.get(entry.dedupeKey)?.entry === entry) duplicateState.delete(entry.dedupeKey);
        if (entry.node) {
            raw.remove(entry.node);
            if (isLogsVisible()) entry.node.remove();
            else removedNodes.add(entry.node);
        }
    }

    function addEntry(entry) {
        entry.id = ++nextId;
        touch(entry);
        return entry;
    }

    function createStandaloneEntry(evt) {
        const dedupeKey = duplicateLogEventKey(evt);
        const ts = evt.ts || evt.timestamp || '';
        const now = Date.parse(ts) || Date.now();  // its own time, as a card's (updateTaskGroupCard), else now

        if (dedupeKey) {
            let last = duplicateState.get(dedupeKey);
            if (last?.entry.removed) {
                duplicateState.delete(dedupeKey);
                last = null;
            }
            if (last && Math.abs(now - last.ts) <= duplicateWindowMs) {
                last.count += 1;
                last.entry.repeat = last.count;
                // A backfilled twin may be the older one: the entry keeps showing the newest.
                if (now >= last.ts) Object.assign(last.entry, { evt, ts, at: now });
                last.ts = Math.max(last.ts, now);
                touch(last.entry);
                return;
            }
        }

        const view = summarizeLogEvent(evt);
        const subject = view.subject || evt.subagent_task_id || evt.task_id || '';
        // An event of a task with no card of its own says its task after its name, as a card does: runs side by side part.
        const entry = addEntry({
            kind: 'standalone', evt, view, ts, repeat: 1, dedupeKey, at: now, omitted: omittedNote(evt),
            category: categorizeLogEvent(evt, view), execution: executorChip(evt), subject, title: taskNames.get(subject) || '',
        });
        if (dedupeKey) duplicateState.set(dedupeKey, { entry, ts: now, count: 1 });
    }

    // One Stop request is one card; its actual records, including each distinct press, are its timeline.
    function updateTaskGroupCard(evt, stop = null, freshStopEvidence = false) {
        const groupId = stop ? stop.key : getLogTaskGroupId(evt);
        if (!groupId) {
            createStandaloneEntry(evt);
            return;
        }

        const view = summarizeLogEvent(evt);
        const eventCategory = categorizeLogEvent(evt, view);
        // A task group stays under Errors once one of its events earned it
        // (#323): the next heartbeat must not flip the card back to amber and
        // drop it out of the Errors filter while the failure is still in its
        // timeline. The phase pill still follows the latest event.
        const earlier = taskGroups.get(groupId);
        // A wake-up's group is labelled by the origin fact its frames carry
        // (sticky once seen).
        const wake = !stop && (evt.initiator === 'consciousness' || Boolean(earlier?.wake));
        const category = eventCategory === 'errors' || earlier?.category === 'errors' ? 'errors'
            : stop ? eventCategory : (wake ? 'consciousness' : 'tasks');
        // A task is named by its type in words and its short id, as every other row of the log names one (U030); the
        // type, once seen, stays the card's.
        const taskType = String(earlier?.taskType || evt.task_type || '').trim();
        const record = earlier || createTaskGroupCard(groupId, stop);
        const ts = evt.ts || evt.timestamp || '';
        const at = Date.parse(ts) || Date.now();
        // A backfilled row older than what this card already shows joins its timeline in place and leaves the rest.
        const position = stop ? isoMicros(ts) || at * 1000 : at;
        const behind = earlier && (stop ? position < record.position : batching && at < record.at);

        record.events += 1;
        record.category = category;
        record.wake = wake;
        record.taskType = taskType;
        if (!stop) record.name = wake ? 'Consciousness' : machineWords(taskType || 'task');
        // The card's time is its newest event's: an older frame, live or from history, never dates it back.
        if (stop ? !behind : at >= record.at) { record.ts = ts; record.at = at; }
        if (stop && !behind) record.position = position;
        // Control and telemetry run independently. A late tool or round frame
        // (its own `done`/`error` phase included) can arrive after its task_done:
        // it stays a timeline row and never reopens or rewrites the settled
        // headline. Until then the headline follows the latest frame.
        const settles = stop ? stop.ends : evt.type === 'task_done';
        // A task's words are its latest event's (a settled task's are its outcome). While it holds a failure they are its
        // newest failure's own words under every filter (its error, or its name where it has none; a failed ending's
        // name is its chip), kept even after the failure's row leaves the timeline.
        const newerWords = record.saidPosition === undefined || position >= record.saidPosition;
        const priority = record.saidPriority ?? -Infinity;
        const ownsStopWords = stop && (settles ? !record.terminal || newerWords : !record.terminal
            && (stop.priority > priority || (stop.priority === priority && newerWords)));
        if (stop ? ownsStopWords : settles || (!record.terminal && !behind)) {
            record.said = evt;
            sayCard(record, view);
            if (stop) Object.assign(record, { saidPosition: position, saidPriority: stop.priority, failed: settles && view.phase === 'error' ? view.phase : '' });
        }
        // A new reason can update our knowledge; claim bookkeeping cannot. A witnessed end wins regardless of coverage.
        if (stop && (settles || (record.stopObservation && freshStopEvidence && ownsStopWords && stop.priority > 0
            && isoMicros(ts) > record.stopObservation.position))) record.stopObservation = null;
        if (settles) {
            record.terminal = true;
            if (!stop) record.failed = logRowFailed(view) ? view.phase : '';
        }
        const failed = logRowFailed(view);
        if (failed && !settles) record.failures = (record.failures || 0) + 1;
        if (!stop && failed && at >= (record.failure?.at || 0)) record.failure = { at, evt, words: failureWords(view, settles) };
        const execution = executorChip(evt), review = formatReviewProjection(evt.review_projection);
        record.execution = (behind ? record.execution || execution : execution || record.execution);
        record.review = (behind ? record.review || review : review || record.review);

        const last = record.recent[record.recent.length - 1];
        const dedupeKey = duplicateLogEventKey(evt);
        if (!stop && !behind && last && last.dupKey && last.dupKey === dedupeKey) {
            Object.assign(last, { count: last.count + 1, ts, view, omitted: omittedNote(evt), evt, at, rev: last.rev + 1 });
        } else {
            const row = { ts, view, omitted: omittedNote(evt), evt, at, position, count: 1, dupKey: dedupeKey, rev: 0 };
            if (stop && failed && (!record.stopFailure || position >= record.stopFailure.position)) record.stopFailure = row;
            const later = behind ? record.recent.findIndex((item) => (stop ? item.position : item.at) > position) : -1;
            if (later >= 0) record.recent.splice(later, 0, row);
            else record.recent.push(row);
            if (record.recent.length > MAX_TASK_EVENTS) {
                record.recent.shift();
                if (stop) record.clipped = true;
            }
        }
        if (!behind) touch(record);
        else {
            stale.add(record);
            if (!batching) paint();  // a late live frame paints without reordering the card
        }
    }

    function createTaskGroupCard(groupId, stop = null) {
        const record = { kind: 'group', groupId, events: 0, recent: [], terminal: false, at: 0,
            ...(stop && { stop: true, subject: stop.subject, request: stop.request }), title: taskNames.get(stop?.subject || groupId) || '' };
        taskGroups.set(groupId, record);
        return addEntry(record);
    }

    // ---- The panel (DOM): only while shown ------------------------------------------------------------------------

    // One anatomy for every event, a task card and a timeline row alike (U027, U028): one shared fold
    // (details.ui-disclosure) whose summary is its head: its name right after the caret, its task's name where the state
    // read holds one (a task card is named by it) and its count, its time at the line's end as a sidebar row's; then its
    // line of words from the name's edge, at most three lines, led by a failure's chip. Open, the words are whole (their
    // whole text where the view cut them) over its facts, its task's id among them, and its record, or a task's timeline.
    // A head without a name says its line in the name's place (style.css).
    const HEAD_HTML = '<summary class="log-head"><span class="log-title"><span class="log-name"></span>'
        + '<span class="log-task" hidden></span><span class="log-count" hidden></span></span><time class="log-ts"></time>'
        + '<span class="log-line" hidden><span class="chat-live-phase log-failure" data-chip-tone="failed" hidden>'
        + `${statusMarkHtml('log-failure-mark', markView({ outcome: 'error' }))}<span class="log-failure-word"></span></span>`
        + '<span class="log-words"></span></span></summary>'
        + '<div class="log-facts" hidden></div><div class="log-note log-executor-detail" hidden></div>';
    const recordHtml = () => `<div class="log-note" data-log-omitted hidden></div>${logRawHtml()}`;
    const TIMELINE_HTML = '<div class="log-note log-task-review" hidden></div>'
        + '<div class="log-note" data-log-timeline-note hidden></div><div class="log-task-timeline"></div>';
    const partsOf = new WeakMap();  // an event's node → its parts, found once when it is made
    const wordsOfNode = new WeakMap();  // an event's node → its words and their whole text, where its view cut them

    function createEvent(className, body) {
        const node = document.createElement('details');
        node.className = `ui-disclosure log-fold ${className}`;
        node.innerHTML = HEAD_HTML + body;
        const find = (selector) => node.querySelector(selector);
        partsOf.set(node, { ts: find('.log-ts'), title: find('.log-title'), name: find('.log-name'), task: find('.log-task'),
            count: find('.log-count'), line: find('.log-line'), failure: find('.log-failure'), failureWord: find('.log-failure-word'),
            failureMark: find('.log-failure-mark'),
            words: find('.log-words'), facts: find('.log-facts'), detail: find('.log-executor-detail'), omitted: find('[data-log-omitted]') });
        return node;
    }

    const setText = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };
    const setAttr = (el, key, value) => { if (el.getAttribute(key) !== value) el.setAttribute(key, value); };
    const shownHtml = new WeakMap();  // markup a node was last given, so an unchanged one is not rewritten
    const setHtml = (el, html) => { if (el && shownHtml.get(el) !== html) { el.innerHTML = html; shownHtml.set(el, html); } };
    const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

    // An event's own head and fold: its name, a failure's chip (the outcome family's word), its words, and its facts
    // after the exact moment, its task's id last.
    const eventParts = (view, ts, subject = '') => ({ ts, name: view.headline, failure: logRowFailed(view) ? taskPresentation(view.phase).headline : '',
        outcome: view.phase,
        words: wordsOf(view, view.body), whole: wordsOf(view, view.full), facts: [timeOf(ts).exact, ...view.meta, taskFact(subject)],
        serviceStop: view.serviceStop });

    // The names of the tasks the newest state read holds: the work each leads (never the work a subagent belongs to),
    // '' for a work named only by its id. No read per row. A retired or failed read (a reconnect) holds no works and
    // changes nothing; each entry keeps the name a read last gave its task (`title`), until a read names it anew.
    const taskNames = new Map();
    function readTaskNames() {
        const works = stateSnapshots?.latest?.()?.works;
        if (!Array.isArray(works)) return false;
        taskNames.clear();
        for (const work of works) {
            const id = String(work?.work_id || ''), name = String(work?.name || '').trim();
            for (const key of [String(work?.episode?.task_id || ''), id]) if (key && !taskNames.has(key)) taskNames.set(key, name === id ? '' : name);
        }
        return true;
    }
    readTaskNames();
    // Every read applied says the names again: a head whose name changed (one that came after its event, a work
    // renamed) is drawn again in place, its fold, its timeline and the focus as they were.
    const unwatchTaskNames = stateSnapshots?.watch?.(() => {
        if (!readTaskNames()) return;
        for (const entry of entries.values()) {
            const id = entry.subject || entry.groupId;
            if (!taskNames.has(id) || taskNames.get(id) === entry.title) continue;
            entry.title = taskNames.get(id);
            stale.add(entry);
        }
        paint();
    });

    // An event's parts, each written only when it changed. A delegated executor is a quiet chip among its facts, and its
    // detail sentence is text in the fold (#360 A).
    function paintEvent(node, { ts = '', name = '', task = '', failure = '', outcome = 'error', count = '', words = '', whole = '', facts = [],
        execution = null, omitted = '', serviceStop = null }) {
        const parts = partsOf.get(node), time = timeOf(ts);
        setText(parts.ts, time.short);
        setAttr(parts.ts, 'datetime', ts);
        setAttr(parts.ts, 'title', time.exact);
        setText(parts.name, name);
        setText(parts.task, task);
        parts.task.hidden = !task;
        setText(parts.count, count);
        parts.count.hidden = !count;
        parts.title.hidden = !name && !task && !count;
        setText(parts.failureWord, failure);
        parts.failure.hidden = !failure;
        if (failure) {  // a cut-off task is a failure in a calm chip (Stopped)
            const mark = markView({ outcome });
            paintStatusMark(parts.failureMark, mark);
            setAttr(parts.failure, 'data-chip-tone', mark.hue);
        }
        wordsOfNode.set(node, { words, whole, failure: Boolean(failure) });
        showWords(node);
        // The sentence keeps the supervising agent's route and billing beside the executor's, as the card's Coordinator row says them.
        const coordinator = coordinatorLine({ ...execution?.coordinator, provenance: execution?.coordinatorProvenance });
        const detail = [execution?.title, coordinator && `Coordinator: ${coordinator}`].filter(Boolean).join('. ');
        const chip = execution ? `<span class="harness-chip log-executor-chip" title="${escapeHtmlAttr(detail)}">${
            harnessIdentityMarkup(execution.harness, { label: execution.label || '', className: 'log-executor-identity' })}</span>` : '';
        const said = facts.filter(Boolean);
        const links = serviceOutputLinksHtml(serviceStop?.links);
        node.classList.toggle('service-stop-result', Boolean(serviceStop));
        setHtml(parts.facts, chip + escapeHtml(said.join(' · ')) + links);
        parts.facts.hidden = !chip && !said.length && !links;
        setText(parts.detail, detail);
        parts.detail.hidden = !detail;
        if (parts.omitted) { setText(parts.omitted, omitted); parts.omitted.hidden = !omitted; }
    }

    // Open, an event's words are whole: the CSS clamp lets go, and words its view cut, or kept for its opened row alone
    // (a refusal's diagnostic), read in full.
    function showWords(node) {
        const { words = '', whole = '', failure = false } = wordsOfNode.get(node) || {};
        const parts = partsOf.get(node), said = node.open && whole ? whole : words;
        setText(parts.words, said);
        parts.line.hidden = !said && !failure;
    }

    function renderStandalone(entry) {
        if (!entry.node) {
            entry.node = createEvent('log-entry', recordHtml());
            raw.bind(entry.node, () => entry.evt);
            entryOf.set(entry.node, entry);
        }
        const { node, view } = entry;
        setAttr(node, 'data-category', entry.category);
        setAttr(node, 'data-log-time', String(entry.at));
        paintEvent(node, { ...eventParts(view, entry.ts, entry.subject), task: entry.title, count: entry.repeat > 1 ? `×${entry.repeat}` : '',
            execution: entry.execution, omitted: entry.omitted });
        raw.changed(node);
    }

    function renderTaskGroup(entry) {
        if (!entry.node) {
            const node = entry.node = createEvent('log-entry log-task-card', TIMELINE_HTML);
            node.dataset.taskGroup = entry.groupId;
            entry.dom = { review: node.querySelector('.log-task-review'), timeline: node.querySelector('.log-task-timeline'),
                note: node.querySelector('[data-log-timeline-note]') };
            entry.rows = new Map();
            entryOf.set(node, entry);
        }
        const { node, dom } = entry;
        setAttr(node, 'data-category', entry.category);
        // A card stands where its newest event does (`at`); an older event never dates it back.
        setAttr(node, 'data-log-time', String(entry.at));
        // A task that failed says the outcome's word; one that holds failed steps while it works says how many, never
        // Failed (DESIGN §4: a local failure does not relabel a working task). Its count is its events, not repeats.
        const failed = entry.failed ? taskPresentation(entry.failed).headline
            : !entry.stop && entry.failures ? `${plural(entry.failures, 'step')} failed` : '';
        // Its work's name takes the generic Task's place; a wake or a typed run keeps its origin (Consciousness, Review)
        // and says the name beside it.
        const typed = entry.stop || entry.wake || (Boolean(entry.taskType) && entry.taskType !== 'task');
        const name = entry.stopObservation ? fmt('Last observed: {state}', { state: entry.name }) : (!typed && entry.title) || entry.name;
        const ts = entry.stopObservation ? entry.said?.ts || entry.said?.timestamp || entry.ts : entry.ts;
        paintEvent(node, { ts, name, task: typed ? entry.title : '', failure: failed, outcome: entry.failed || 'error',
            facts: [taskFact(entry.subject || entry.groupId)], count: plural(entry.events, 'event'),
            words: failed && !entry.stop ? entry.failure.words : entry.words, execution: entry.execution });
        // The task's review sentence opens with its timeline.
        setText(dom.review, entry.review || '');
        dom.review.hidden = !entry.review;
        if (node.open) renderTaskTimeline(entry);
    }

    // An open Timeline's rows follow the task's recent events in place: a new event appends its row, the oldest
    // past MAX_TASK_EVENTS leaves, a collapsed repeat redraws only its own row. A Stop keeps its latest failure
    // (the actual row, including its Raw source) in chronological position if it has aged out of the tail.
    function renderTaskTimeline(entry) {
        const { rows } = entry;
        const retained = entry.stopFailure && !entry.recent.includes(entry.stopFailure);
        const items = retained ? [entry.stopFailure, ...entry.recent] : entry.recent;
        const note = [
            entry.stopGap && tr('logs.stop.observation_gap', 'Some Stop records may be missing after a connection gap.'),
            entry.clipped && (retained ? tr('logs.stop.timeline_failure_retained', 'Earlier records are omitted. The most recent failure is kept.')
                : tr('logs.stop.timeline_clipped', 'Earlier records are omitted.')),
            (entry.stopGap || entry.clipped) &&
            fmt('Records: {log} · task {task} · request {request}',
                { log: 'logs/supervisor.jsonl', task: entry.subject, request: entry.request }),
        ].filter(Boolean).join(' ');
        setText(entry.dom.note, note);
        entry.dom.note.hidden = !note;
        for (const [item, row] of rows) {
            if (!items.includes(item)) { raw.remove(row); row.remove(); rows.delete(item); }
        }
        // Newest last, placed newest first: a row new here (backfilled ones older than those on screen too) goes right
        // before the row that follows it, already placed; a row on screen never moves.
        let next = null;
        for (let index = items.length - 1; index >= 0; index -= 1) {
            const item = items[index];
            let row = rows.get(item);
            if (!row) {
                row = createEvent('log-task-event', recordHtml());
                raw.bind(row, () => item.evt);
                rows.set(item, row);
                entry.dom.timeline.insertBefore(row, next);
            }
            next = row;
            if (row.dataset.rev === String(item.rev)) continue;
            const parts = eventParts(item.view, item.ts);
            if (entry.stop && item.evt.control_id) parts.facts.push(fmt('Stop press {id}', { id: item.evt.control_id }));
            paintEvent(row, { ...parts, count: item.count > 1 ? `×${item.count}` : '', omitted: item.omitted });
            row.dataset.rev = String(item.rev);
            raw.changed(row);
        }
    }

    function closeTaskTimeline(entry) {
        raw.remove(entry.dom.timeline);
        entry.rows.clear();
        entry.dom.timeline.innerHTML = '';
    }

    function render(entry) {
        if (entry.kind === 'group') renderTaskGroup(entry);
        else renderStandalone(entry);
        updateVisibility(entry);
    }

    // Moving a node that holds the focus or the selection would drop them: they are given back.
    function place(node, before) {
        if (node.parentElement === logEntries && (node.nextElementSibling || null) === before) return;
        const doc = node.ownerDocument || document;
        const active = node.parentElement && node.contains(doc.activeElement) ? doc.activeElement : null;
        const selection = node.parentElement && selectionInside ? doc.getSelection?.() : null;
        const ranges = selection && node.contains(selection.anchorNode)
            ? Array.from({ length: selection.rangeCount }, (_, index) => {
                const range = selection.getRangeAt(index);
                return [range.startContainer, range.startOffset, range.endContainer, range.endOffset];
            }) : [];
        if (before) logEntries.insertBefore(node, before);
        else logEntries.appendChild(node);
        if (active && doc.activeElement !== active) active.focus?.({ preventScroll: true });
        if (ranges.length) {
            selection.removeAllRanges();
            for (const [start, startOffset, end, endOffset] of ranges) {
                const range = doc.createRange();
                range.setStart(start, startOffset);
                range.setEnd(end, endOffset);
                selection.addRange(range);
            }
        }
    }

    // The DOM follows the entries only while the panel is shown: newest first, RENDER_CHUNK entries now and the rest
    // on later frames, each placed right before the entry that follows it. A live event on a shown panel is one
    // entry: it is drawn at once.
    function paint() {
        if (painting || !isLogsVisible()) return;
        if (languageOwed) resayLogs();
        else updateEmptyState();
        for (const node of removedNodes) node.remove();
        removedNodes.clear();
        if (!stale.size) return;
        const list = [...entries.values()];
        let budget = RENDER_CHUNK, next = null;
        for (let index = list.length - 1; index >= 0 && stale.size && budget > 0; index -= 1) {
            const entry = list[index];
            if (stale.has(entry)) {
                if (entry.languagePaint) {
                    entry.languagePaint = false;
                    withPassiveLookups(() => render(entry));
                } else render(entry);
                place(entry.node, next);
                stale.delete(entry);
                budget -= 1;
            }
            next = entry.node;
        }
        // Finish this DOM batch's placement before its scroll event can be mistaken for the reader's.
        // Deferring to the next frame lets prepends/clamps turn follow-end into an old-reading anchor.
        settle();
        if (stale.size) {
            painting = true;
            requestAnimationFrame(() => { painting = false; paint(); });
        }
    }

    function show() {
        raw.exposure();
        if (!isLogsVisible()) {
            if (backfillAbort) { backfillAbort.abort(); backfillAbort = null; backfillRevision += 1; backfillOwed = true; }
            return;
        }
        retryLocalReport();  // a failed shell read is asked again at a real showing: no timer, no other subscription
        if (backfillOwed) void backfillRecentLogs();
        paint();
        // A page shown again starts at scrollTop 0 in WebKit (chat.js): the reader's place is set now.
        settle();
    }

    function eventKey(evt) {
        if (evt?.checkpoint_kind === 'service_stop' && evt.task_id && evt.service_stop?.launch_id && evt.card_row_revision)
            return `service-stop|${evt.task_id}|${evt.service_stop.launch_id}|${evt.card_row_revision}`;
        const ts = evt?.ts || evt?.timestamp || '';
        const type = evt?.type || '';
        if (evt.cancel_record_id && (type === 'cancel_intent' || type === 'task_cancel_subtree_snapshot'))
            return `cancel-record|${evt.cancel_record_id}`;
        if (type === 'cancel_intent') {
            // Legacy rows lack a physical identity; use only their carried fields, never invent a press or transition.
            return ts ? JSON.stringify([type, ts, evt.task_id, evt.request_id, evt.control_id, evt.event, evt.generation,
                evt.expected_generation, evt.waiting_for, evt.outcome, evt.op, evt.scope, evt.reason, evt.error, evt.detail]) : '';
        }
        if (type === 'task_cancel_subtree_snapshot') return ts ? JSON.stringify([type, ts, evt.root_task_id,
            evt.request_id, evt.control_id, evt.descendant_task_ids, evt.descendant_count, evt.resweep]) : '';
        // Dedupe on the natural identity (timestamp has microseconds, so distinct
        // events never collide; rapid same-type repeats differ by ts and still
        // reach the x-N collapse below). Only guard when both ts and type exist.
        return (ts && type)
            ? `${ts}|${type}|${evt?.task_id || evt?.taskId || ''}|${evt?.execution_id || evt?.round || evt?.tool || ''}`
            : '';
    }
    // The entries and timeline rows holding each event, by exact key: built once per backfill, when its first twin with a
    // file source arrives (one pass, not one per row); a holder whose event was replaced or that left is skipped.
    let holders = null;
    function holdersOf(key) {
        if (!holders) {
            holders = new Map();
            const hold = (evt, holder) => {
                const at = eventKey(evt);
                if (at) holders.set(at, [...holders.get(at) || [], holder]);
            };
            for (const entry of entries.values()) {
                if (entry.kind === 'group') {
                    for (const item of entry.recent) hold(item.evt, { entry, item });
                    if (entry.stopFailure && !entry.recent.includes(entry.stopFailure)) {
                        const item = entry.stopFailure;
                        hold(item.evt, { entry, item });
                    }
                } else hold(entry.evt, { entry, item: null });
            }
        }
        return holders.get(key) || [];
    }

    function addLogEntry(evt, freshStopEvidence = false) {
        const exactKey = eventKey(evt);
        if (exactKey && renderedLogKeys.has(exactKey)) {
            // Compact backfill can give a live twin its exact file source without counting the event twice.
            if (evt._raw) for (const { entry, item } of holdersOf(exactKey)) {
                const holder = item || entry;
                if (entry.removed || (item && item !== entry.stopFailure && !entry.recent.includes(item))
                    || eventKey(holder.evt) !== exactKey) continue;
                holder.evt = evt;
                if (item) item.rev += 1;
                stale.add(entry);
            }
            if (!batching) holders = null;
            return;
        }
        if (exactKey) {
            renderedLogKeys.add(exactKey);
            if (renderedLogKeys.size > 6000) {
                // Evict the oldest keys (Set preserves insertion order) instead of
                // clearing everything, so a reconnect backfill right after the cap
                // is still deduped against recent history.
                const it = renderedLogKeys.values();
                for (let i = 0; i < 1000; i += 1) renderedLogKeys.delete(it.next().value);
            }
        }
        const stop = stopEpisode(evt);
        if (stop || isGroupedTaskEvent(evt)) {
            updateTaskGroupCard(evt, stop, freshStopEvidence);
            return;
        }
        createStandaloneEntry(evt);
    }

    // A clean supervisor tail bridges a Stop observation only if it reaches the exact prior row. Another stream,
    // an unrelated newer row, or the presence of a damaged row proves no continuity. Keep the earlier gap in the
    // timeline even when a fresh reason or ending makes the headline current again.
    function markStopObservationGap() {
        for (const entry of taskGroups.values()) {
            if (!entry.stop || entry.terminal || entry.stopObservation) continue;
            const last = entry.recent.at(-1);
            entry.stopObservation = { key: eventKey(last.evt), position: last.position };
            entry.stopGap ??= entry.stopObservation;
            stale.add(entry);
        }
    }

    // Backfill only when shown; replay the bounded tails oldest first, deduping exact overlap with the live stream.
    async function backfillRecentLogs() {
        backfillOwed = false;
        backfillAbort?.abort();
        const abort = backfillAbort = new AbortController();
        const revision = ++backfillRevision;
        historyLoading = true;
        updateEmptyState();
        setInlineStatus(historyStatus, 'Loading recent history…');
        historyStatus.hidden = false;
        const merged = [];
        const failed = [];
        const damaged = [];  // the records a read skipped as damaged, in the part of each log it read (not all history)
        const observed = disconnects;
        let supervisorRows = [];
        for (const name of ['events', 'tools', 'progress', 'supervisor']) {
            try {
                const resp = await apiFetch(`/api/logs/${name}?view=compact&limit=150`, { cache: 'no-store', signal: abort.signal });
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                const data = await resp.json();
                if (!Array.isArray(data?.entries)) throw new Error('History unavailable');
                if (revision !== backfillRevision || abort.signal.aborted) return;
                merged.push(...data.entries);
                const gaps = Array.isArray(data.gaps) ? data.gaps.map((gap) => GAP_WORDS[gap] || String(gap)) : [];
                const skipped = Number.isSafeInteger(data.skipped_rows) ? data.skipped_rows : 0;
                if (skipped > 0 || gaps.length) damaged.push(`${name} ${skipped}${gaps.length ? ` (${gaps.join(', ')})` : ''}`);
                else if (name === 'supervisor') supervisorRows = data.entries;
            } catch {
                if (revision !== backfillRevision || abort.signal.aborted) return;
                failed.push(name);
            }
        }
        if (revision !== backfillRevision || abort.signal.aborted) return;
        backfillAbort = null;
        const tsOf = (evt) => isoMicros(evt?.ts || evt?.timestamp || '') || 0;
        merged.sort((a, b) => tsOf(a) - tsOf(b));
        const cleanSupervisor = new Set(!socketDown && observed === disconnects ? supervisorRows : []);
        const supervisorKeys = new Set([...cleanSupervisor].map(eventKey).filter(Boolean));
        for (const entry of taskGroups.values()) {
            if (supervisorKeys.has(entry.stopGap?.key)) entry.stopGap = null;
            if (supervisorKeys.has(entry.stopObservation?.key)) entry.stopObservation = null;
        }
        batching = true;
        try { for (const evt of merged) addLogEntry(evt, cleanSupervisor.has(evt)); } finally { batching = false; holders = null; }
        sortByTime();
        historyLoading = false;
        paint();
        if (revision === backfillRevision) {
            const status = [
                failed.length && `Recent history is incomplete: ${failed.join(', ')} could not be loaded. Live events are shown as they arrive; reconnect reloads recent history.`,
                damaged.length && `Damaged records skipped in the recent history read: ${damaged.join('; ')}.`,
            ].filter(Boolean).join(' ');
            setInlineStatus(historyStatus, status, failed.length ? 'error' : 'warn');
            historyStatus.hidden = !status;
        }
    }

    const offLog = ws.on('log', (msg) => {
        if (msg.data) addLogEntry(msg.data, !socketDown);
    });
    const offClose = ws.on('close', () => {
        socketDown = true;
        disconnects += 1;
        markStopObservationGap();
        paint();
    });

    // Backfill on every (re)connect so history missed while disconnected is
    // recovered (now if the panel is shown, else when it is); the dedupe guard
    // keeps the overlap single.
    const offOpen = ws.on('open', ({ previouslyConnected } = {}) => {
        if (socketDown || previouslyConnected) markStopObservationGap();
        socketDown = false;
        backfillOwed = true;
        if (isLogsVisible()) void backfillRecentLogs();
    });

    page.querySelector('#btn-clear-logs').addEventListener('click', () => {
        const cancelledRead = Boolean(backfillAbort);
        backfillAbort?.abort(); backfillAbort = null; backfillRevision += 1;
        backfillOwed = false;
        historyLoading = false;
        // Clear list empties this view, not the evidence that its history could not be read.
        if (cancelledRead) {
            setInlineStatus(historyStatus, 'History read cancelled. Live events continue.', 'warn');
            historyStatus.hidden = false;
        }
        raw.remove(logEntries); removedNodes.clear();
        for (const entry of entries.values()) entry.removed = true;
        entries.clear();
        stale.clear();
        duplicateState.clear();
        taskGroups.clear();
        logEntries.innerHTML = '';
        clearedAt = new Date().toISOString();
        updateEmptyState();
        follow();
    });

    page.addEventListener('scroll', noteReader, { passive: true });
    logEntries.addEventListener('click', (event) => {
        if (raw.click(event.target, event)) return;
        const head = event.target?.closest?.('summary');
        // A press that selected words of a head was reading them: it neither opens nor closes the event (DESIGN §5).
        if (head && event.detail && selectionWithin(head)) { event.preventDefault(); return; }
        // A Timeline about to open draws its rows first, so they are there when it opens.
        const entry = head && entryOf.get(head.parentElement);
        if (entry?.kind === 'group' && !head.parentElement.open) renderTaskTimeline(entry);
    });
    // `toggle` does not bubble: caught on its way down. An event's words are whole while it is open, and its record
    // opens and closes with it (logs_raw.js); a task's timeline draws its rows open and lets them go closed.
    logEntries.addEventListener('toggle', (event) => {
        const fold = event.target;
        if (!fold?.classList?.contains('log-fold')) return;
        showWords(fold);
        if (raw.toggled(fold)) return;
        const entry = entryOf.get(fold);
        if (entry?.kind !== 'group') return;
        if (fold.open) renderTaskTimeline(entry);
        else closeTaskTimeline(entry);
    }, true);
    document.addEventListener('selectionchange', () => {
        const selection = document.getSelection?.();
        selectionInside = Boolean(selection && !selection.isCollapsed
            && (logEntries.contains(selection.anchorNode) || logEntries.contains(selection.focusNode)));
    });

    window.addEventListener('ouro:dashboard-subtab-shown', show);

    // A `.page` display round-trip destroys the scroll position (documented in
    // chat.js: WebKit re-shows a hidden column at scrollTop=0). Returning to the
    // dashboard is the same class of navigation as a subtab switch (evolution.js
    // listens to both events the same way): the panel catches up and the reader's
    // place is set again, the newest entry or the one being read.
    window.addEventListener('ouro:page-shown', show);
    // Logs has its own words inside SKIP_ROOTS. Several updates while hidden cost one pass on showing the page.
    const resayLogs = () => withPassiveLookups(() => {
        languageOwed = false;
        for (const entry of entries.values()) {
            if (entry.kind !== 'group') entry.view = summarizeLogEvent(entry.evt);
            else {
                for (const item of entry.recent) { item.view = summarizeLogEvent(item.evt); item.rev += 1; }
                const retained = entry.stopFailure;
                if (retained && !entry.recent.includes(retained)) { retained.view = summarizeLogEvent(retained.evt); retained.rev += 1; }
                if (entry.said) sayCard(entry, summarizeLogEvent(entry.said));
                const { failure } = entry;
                if (failure?.evt) failure.words = failureWords(summarizeLogEvent(failure.evt), failure.evt.type === 'task_done');
            }
            entry.languagePaint = Boolean(entry.node);
            stale.add(entry);
        }
        raw.resayLabels();
        updateEmptyState();
    });
    const languageChanged = () => { languageOwed = true; paint(); };
    window.addEventListener('ouro:language-changed', languageChanged);
    window.addEventListener('pagehide', (event) => {
        if (!event?.persisted) {
            offLog?.(); offClose?.(); offOpen?.();
            window.removeEventListener('ouro:language-changed', languageChanged);
            disposeLibrary(); disposeLocalReport(); unwatchTaskNames?.();
        }
    });
    document.addEventListener('visibilitychange', show);
    setControls?.('logs', page.querySelector('.logs-filters'));
    show();
    return { captureReading() {
        const saved = { pinned, anchor: pinned ? null : captureAnchor() };
        return () => { pinned = saved.pinned; anchor = saved.anchor; settleSoon(); };
    } };
}
