// Captured conversation content mounted inside the Place sheet. The sheet owns navigation and drafts.
import { apiClient } from './api_client.js';
import { previewsRefused } from './chat_preview.js';
import { failureText } from './consciousness_api.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { bindRenderedMarkdown, mountChatMarkdown, destroyChatMarkdown } from './chat_markdown.js';
import { fmt, tr } from './i18n.js';
import { WAKE_FACT_WORDS, sendsAsHtml, signalLabels, heardFactWord, noKindChecked } from './consciousness_words.js';
import { saysStandardRetry } from './standard_retry.js';

export const INDEX_NOTE = 'The list finds conversations with saved incoming Place events. Older records and conversations where it only wrote may not be listed.';
const LOCAL_NOTE = 'Only records saved by Ouroboros are shown. Some events may never have reached it. Attention and delivery appear only when recorded; a saved reply alone does not confirm delivery.';
// Imported history spans years: a time outside the current year names its year.
const timeText = (value, now = new Date()) => {
    const date = new Date(value);
    return Number.isFinite(date.getTime()) ? date.toLocaleString([], { ...(date.getFullYear() !== now.getFullYear()
        ? { year: 'numeric' } : {}), month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '';
};

export function windowIssues(page) {
    const reasons = page?.window?.truncated_by || [];
    const gaps = Object.values(page?.coverage?.spans || {}).flatMap((span) => span?.gaps || []);
    const importing = reasons.some((reason) => reason.endsWith('_importing')) || gaps.includes('importing');
    const unavailable = gaps.some((gap) => gap !== 'importing')
        || reasons.some((reason) => /^(chat|progress)_/.test(reason) && !reason.endsWith('_importing'));
    const bounded = reasons.some((reason) => !['page', 'quota'].includes(reason) && !/^(chat|progress)_/.test(reason));
    const unknown = !page?.window || !Array.isArray(page.window.truncated_by)
        || (!page.window.complete && !reasons.length);
    return { importing, unavailable, bounded, unknown, retry: importing || unavailable || bounded || unknown };
}

/** Each returned range owns its uncertainty. A normal older page is not a gap. The pages read what
 * was saved when the newest of them was read: their start is that record's, never later imports'. */
export function capturedWindowNote(page) {
    const issues = windowIssues(page);
    return [issues.importing ? 'Older records are still being imported.' : '',
        issues.unavailable ? 'Some records in this returned range are unavailable.' : '',
        issues.bounded ? 'This returned range was limited.' : '',
        issues.unknown ? 'Coverage was not fully reported for this returned range.' : '',
        !issues.retry ? (page.has_more ? 'Earlier saved records are available.' : 'Start of the record saved when this was read. Refresh history to include anything saved since. The service may hold earlier messages.') : '',
    ].filter(Boolean).join(' ');
}

/** Whose row it is. A person's row that records neither a name nor an id says so in the host's own words
 *  (`dialogue_speaker`), never as an invented participant. */
export function historySpeaker(row) {
    if (row.role === 'assistant') return 'Ouroboros';
    if (row.role === 'system') return 'System';
    return String(row.sender_label || row.sender_session_id || tr('places.author_unknown', 'Author not recorded'));
}

/** What a row carries without words of its own (`place_history.non_text`: a change someone made, a sticker, a
 *  poll), as its connector described it; malformed entries are not this fact. */
export function nonTextFacts(row) {
    const items = row.place_history?.non_text;
    return (Array.isArray(items) ? items : []).filter((item) => item && typeof item.kind === 'string' && item.kind
        && typeof item.description === 'string' && item.description.trim());
}

/** A heard arrival's words, one per reason a heard settlement records (`place_intake.HEARD_REASONS`). */
export const HEARD_WORDS = { paused: 'Heard while Paused', off: 'Heard while consciousness was off',
    budget_exhausted: 'Heard; the spending limit was reached', no_wake_match: 'Heard; no wake matched', reaction_context_only: 'Heard as context', current_author: 'Passed to the current author', disconnected: 'Heard after disconnection',
    own_account: 'Heard; written by the account it sends as', change_actor_unknown: 'Heard as background; who made this change is unknown',
    conversation_work: 'Passed to work in this conversation', silent: 'Heard while Silent; no call opened',
    advises: 'Heard while consciousness advises; no call opened', heard: 'Heard' };

export function historyFactWords(row) {
    const facts = row.place_history || {};
    const attention = facts.attention;
    // The one anchor of a repeat is the incoming event whose work ran again on Standard (strict `true`); Ouroboros's own
    // replies and receipts say none of it. The fact names who retried, since the row is someone else's: the owner's local
    // reading, never the sender's words and never a message sent to the place.
    return [row.role === 'user' && saysStandardRetry(row.model_execution) ? tr('places.history.retried_standard', 'Ouroboros retried on Standard') : '',
        facts.actor_origin === 'machine' ? tr('places.history.actor_program', 'Program') : '',
        attention?.decision === 'focus_started' ? 'Focus started' : attention?.decision === 'heard'
        ? (attention.reason === 'conversation_work' && attention.recipient ? fmt('Passed to work {id}', { id: attention.recipient }) : HEARD_WORDS[attention.reason] || 'Heard') : '',
    { authored: 'Delivery not confirmed', accepted: 'Accepted by service; delivery not confirmed',
        delivered: 'Delivered', failed: 'Delivery failed', uncertain: 'Delivery outcome unknown' }[facts.delivery_state] || ''].filter(Boolean);
}

export function placeRoomsHtml({ rooms = null, coverage = null, error = '' } = {}) {
    const state = error ? `<p role="alert" data-i18n-authored>${escapeHtml(error)}</p>` : rooms === null
        ? '<p class="place-sheet-note" role="status">Reading captured conversations…</p>' : rooms.length
            ? `<ul class="consciousness-place-rows place-rooms">${rooms.map((room) => `<li><button type="button" class="consciousness-place-row place-room-row" data-place-room="${room.room_chat_id}"${room.thread_id ? ` title="${escapeHtml(fmt('Thread {id}', { id: room.thread_id }))}"` : ''}>
                <span class="consciousness-place-name" data-i18n-authored>${escapeHtml(room.label || room.address)}</span>
                <span class="consciousness-place-facts">${!room.label ? '<span>Name not recorded</span> · ' : ''}${room.thread_id ? 'thread · ' : ''}<time data-i18n-authored>${escapeHtml(timeText(room.last_at))}</time>${room.unanswered_count === null ? ' · Focus count unavailable' : room.unanswered_count > 0 ? ` · ${room.unanswered_count} open ${room.unanswered_count === 1 ? 'focus' : 'focuses'}` : ''}</span>
            </button></li>`).join('')}</ul>`
            : '<p>No saved conversation found in this index.</p>';
    return `${state}${coverage?.importing ? '<p class="place-sheet-note" role="status">Older records are still being imported; this list may be incomplete.</p>' : ''}
        ${coverage?.gaps ? '<p class="place-sheet-note" role="status">Some saved records are unavailable; this list may be incomplete.</p>' : ''}
        <p class="place-sheet-note">${INDEX_NOTE}</p>${error || coverage?.importing || coverage?.gaps
            ? '<button type="button" class="btn btn-default btn-sm" data-place-rooms-retry>Try again</button>' : ''}`;
}

export function placeHistoryState(place) {
    // Why it is quiet now, by its one cause, in the host's words (owner 15.11, 5A).
    if (place.quiet?.note) return place.quiet.note;
    // With no kind checked under "What calls it here" no event starts a new conversation at once, while an ongoing one
    // can still wake its author: the card says the setting and promises neither a wake nor silence.
    const unchecked = noKindChecked(place) ? { silent: 'Silent now, no wake kinds checked: it hears here, and an ongoing conversation can still wake it; what it would say or change here is held.',
        active: 'Active now, no wake kinds checked: it hears, speaks and acts here; an ongoing conversation can still wake it.' } : {};
    return unchecked[place.state] || { silent: 'Silent now: it still hears and wakes here; what it would say or change here is held.',
        paused: 'Paused now: it does not wake or act here; what the connector still reports is saved.',
        active: 'Active now: it hears, wakes, speaks and acts here.' }[place.state] || 'The current Place state is unavailable.';
}

/** A row's shown time: the provider send time its arrival recorded, else when it was saved. The title keeps
 * both; an import's saved time is its receipt, since its `ts` is the send time. */
export function shownTime(row) {
    const facts = row.place_history || {};
    const saved = facts.historical_import?.received_at || row.ts || '';
    return facts.sent_at ? { at: facts.sent_at, title: `Sent ${facts.sent_at} · saved ${saved}` } : { at: row.ts || '', title: row.ts || '' };
}

function updateHeardLabels(host, place) {
    const labels = { ...signalLabels(place.facts), ...place.labels };
    for (const node of host.querySelectorAll('[data-heard-fact]')) {
        const fact = node.dataset.heardFact, declared = labels[fact] || !Object.hasOwn(WAKE_FACT_WORDS, fact);
        const word = heardFactWord(fact, labels);
        if (node.textContent !== word) node.textContent = word;
        if (declared) node.setAttribute('data-i18n-authored', ''); else node.removeAttribute('data-i18n-authored');
    }
}

import { isReplayEvidenceRow } from './chat_activity.js';
import { letterHeadHtml, letterStatusHtml } from './peer_letter_card.js';

/** One nested letter of the opened work, before ordinary progress is filtered: its card's own facts, never a System line. */
function letterArticle(row) {
    const fact = row.peer_letter_card;
    const article = document.createElement('article'); article.className = 'place-convo-row is-assistant peer-letter-card';
    article.dataset.letterId = String(fact.letter_id || ''); article.dataset.letterPart = 'letter';
    const words = fact.text === null ? tr('peer.letter.text.long', 'The letter is too long for this card; this work has it whole.') : fact.text;
    article.innerHTML = `${letterHeadHtml(fact, { ts: row.ts })}<div class="chat-relay-excerpt"><p class="peer-letter-text" data-i18n-authored>${escapeHtml(words ?? '')}</p></div>${letterStatusHtml(fact)}`;
    if (fact.state === 'done' && fact.reply === 'given') {
        const answer = fact.answer === null ? tr('peer.letter.words.long', 'These words are too long for this card; this work has them whole.') : fact.answer;
        article.insertAdjacentHTML('beforeend', `${letterHeadHtml(fact, { answer: true, ts: row.ts })}<div class="chat-relay-excerpt"><p class="peer-letter-text" data-i18n-authored>${escapeHtml(answer ?? '')}</p></div>`);
    }
    return article;
}

function messageNode(row, markdown, place) {
    // A work's own row (its answer, its summary) carries no place facts: it is the work's, never the place's speech.
    const facts = row.place_history || {};
    const voice = row.role === 'user' ? (facts.owner_confirmed ? 'owner' : 'participant') : row.role;
    const heard = facts.attention?.decision === 'heard' ? (facts.facts || []).filter((fact) => heardFactWord(fact)).map((fact) =>
        `<span class="place-convo-fact" data-heard-fact="${escapeHtml(fact)}"></span>`).join('') : '';
    const sender = facts.sends_as && sendsAsHtml({ ...facts.sends_as, owner: facts.sends_as_owner });
    const article = document.createElement('article'); article.className = `place-convo-row is-${voice}`;
    const meta = document.createElement('div'); meta.className = 'place-convo-meta';
    const time = shownTime(row);
    meta.innerHTML = `<span class="place-convo-who"${row.role === 'user' && (row.sender_label || row.sender_session_id) ? ' data-i18n-authored' : ''}>${escapeHtml(historySpeaker(row))}</span>${voice === 'owner' ? '<span>(you)</span>' : ''}
        <time data-i18n-authored datetime="${escapeHtml(time.at)}" title="${escapeHtml(time.title)}">${escapeHtml(timeText(time.at))}</time>
        ${historyFactWords(row).map((fact) => `<span class="place-convo-fact">${escapeHtml(fact)}</span>`).join('')}${heard}${sender ? `<span class="place-convo-fact">${sender}</span>` : ''}`;
    updateHeardLabels(meta, place);
    article.append(meta);
    const reaction = facts.reaction?.summary, observed = nonTextFacts(row);
    // A reaction, a change or content without words has no words of its own; words sent beside one stay speech.
    if (row.text || !(reaction || observed.length)) {
        const text = document.createElement('div'); text.className = 'chat-markdown place-convo-text'; text.dataset.i18nAuthored = '';
        if (row.role === 'assistant' || row.markdown) { mountChatMarkdown(text, row.text, { softBreaks: true }); bindRenderedMarkdown(text); markdown.add(text); }
        else { text.classList.add('place-history-plain'); text.textContent = row.text; }
        article.append(text);
    }
    // Each is one meta line: a translated prefix, then the recorded words, which stay as written.
    const factLine = (className, prefix, words) => {
        const line = document.createElement('p'); line.className = `place-sheet-note ${className}`;
        const summary = document.createElement('span'); summary.dataset.i18nAuthored = ''; summary.textContent = words;
        line.append(`${prefix} `, summary);
        article.append(line);
    };
    if (reaction) factLine('place-convo-reaction', tr('places.history.reaction', 'Reaction:'), reaction);
    for (const item of observed) {
        factLine('place-convo-nontext', item.kind === 'state_change' ? tr('places.history.change', 'Change:')
            : tr('places.history.non_text', 'Without words:'), item.description.trim());
    }
    if (facts.held === true && facts.checked === false && typeof facts.held_text === 'string') {
        const label = document.createElement('p'); label.className = 'place-sheet-note';
        label.textContent = tr('places.history.held_unchecked', 'held, unchecked');
        const held = document.createElement('div'); held.className = 'chat-markdown place-convo-text'; held.dataset.i18nAuthored = '';
        mountChatMarkdown(held, facts.held_text, { softBreaks: true }); bindRenderedMarkdown(held); markdown.add(held);
        article.append(label, held);
    }
    const attachments = Array.isArray(row.attachments) ? row.attachments : [];
    if (attachments.length || row.msg_type) {
        const note = document.createElement('p'); note.className = 'place-sheet-note';
        note.innerHTML = attachments.length ? `Retained attachments: <span data-i18n-authored>${escapeHtml(attachments.map((entry) => entry.name || entry.label || 'attachment').join(', '))}</span>`
            : 'This reader shows the stored text of the retained attachment.';
        article.append(note);
    }
    return article;
}

// Ranges are stored oldest first. Equal times in each stream already follow the server's
// cursor order, including imports whose provider order is not their storage position.
function* readingRows(pages, shownRow) {
    for (let start = 0; start < pages.length;) {
        let end = start + 1;
        while (pages[end]?.page.continues_page === true) end += 1;
        if (end === start + 1) yield* pages[start].page.messages.filter(shownRow);
        else {
            const rows = pages.slice(start, end).flatMap(({ page }) => page.messages.filter(shownRow)).map(row => ({
                row, time: row.reading_at ?? row.ts ?? '',
                progress: (row.history_position?.source || row.history_id || '').startsWith('progress'),
            }));
            // The server sorts these strings, then keeps chat before progress at a tie. Within a stream
            // keep its original order, including provider-order ties; shownTime is only for the time label.
            rows.sort((a, b) => a.time < b.time ? -1 : a.time > b.time ? 1 : a.progress - b.progress);
            for (const { row } of rows) yield row;
        }
        start = end;
    }
}

/** One selected room; Back/Close dispose requests and Markdown before the sheet changes view. */
export function mountPlaceHistory(host, place, room, { onBack, readHistory = apiClient.chatHistory } = {}) {
    host.innerHTML = `<section class="place-sheet-section place-convo">
        <div class="place-sheet-actions"><button type="button" class="btn btn-default btn-sm" data-history-back>Back to Place</button></div>
        <p class="place-silent-card" role="note" data-history-state></p>
        <p class="place-sheet-note">${LOCAL_NOTE}</p>
        <p class="place-sheet-note" data-history-work hidden></p>
        <div data-history-coverage></div>
        <p class="place-sheet-status ui-status" data-history-status role="status" data-i18n-authored></p>
        <div class="place-sheet-actions"><button type="button" class="btn btn-default btn-sm" data-history-retry hidden>Try again</button>
        <button type="button" class="btn btn-default btn-sm" data-history-older hidden>Load older</button>
        <button type="button" class="btn btn-default btn-sm" data-history-refresh>Refresh history</button></div>
        <div class="place-convo-rows" data-history-messages></div>
        <p class="place-sheet-note">Reading sends nothing, marks nothing read and starts no work.</p>
    </section>`;
    const find = (selector) => host.querySelector(selector);
    // A room opened for the work a letter started (`room.work`, from that work's acceptance record): its own rows are
    // read beside the place's speech, and one line says whose work it is. No other room changes what it shows.
    const work = room?.work?.taskId ? room.work : null;
    const ownWork = (row) => Boolean(work) && row.task_id === work.taskId && !isReplayEvidenceRow(row) && row.system_type !== 'task_model_wait';
    // What this sheet can show of a row: one of the opened work's own letters — even on a progress row — or an
    // ordinary saved place row that is not progress. A page holding none of these shows nothing at all, however
    // many rows it carries; #5517's bounded portions can be exactly such a page.
    const letterRow = (row) => ownWork(row) && row.peer_letter_card;
    const shownRow = (row) => letterRow(row)
        || (Boolean(row.place_history || ownWork(row)) && !row.is_progress && !isReplayEvidenceRow(row)
            && ['user', 'assistant', 'system'].includes(row.role));
    if (work) {
        const line = find('[data-history-work]');
        line.textContent = fmt('Work from {name}: {title}', { name: work.from || place?.label || 'Ouroboros', title: work.title || work.taskId });
        line.dataset.i18nAuthored = '';
        line.hidden = false;
    }
    let closed = false, busy = false, generation = 0, controller = null, retry = null;
    const pages = [], markdown = new Set();
    const nodes = new Map(), key = (row) => row.row_address || row.history_id;
    const feed = find('[data-history-messages]'), scroller = host.closest('[data-place-body]') || host;
    const clear = () => { markdown.forEach(destroyChatMarkdown); markdown.clear(); nodes.clear(); feed.replaceChildren(); };
    const paint = () => {
        clear();
        for (const row of readingRows(pages, shownRow)) {
            const id = key(row);
            if (id && nodes.has(id)) continue;
            const node = letterRow(row) ? letterArticle(row) : messageNode(row, markdown, place);
            if (id) nodes.set(id, node);
            feed.append(node);
        }
        find('[data-history-coverage]').innerHTML = pages.map(({ page }, index) => `<div class="place-convo-edge">
            <p class="place-sheet-note">${escapeHtml(capturedWindowNote(page))}</p>${windowIssues(page).retry
                ? `<button type="button" class="btn btn-default btn-sm" data-history-range="${index}">Retry this range</button>` : ''}</div>`)
            .filter((_, index) => index === 0 || windowIssues(pages[index].page).retry).join('');
        find('[data-history-older]').hidden = pages[0]?.page.has_more !== true;
        find('[data-history-status]').textContent = feed.childElementCount ? '' : 'No stored messages in these returned ranges.';
    };
    const viewport = () => {
        const rect = scroller.getBoundingClientRect();
        const scale = scroller.offsetHeight && rect.height / scroller.offsetHeight || 1;
        const top = rect.top + scroller.clientTop * scale;
        return { top, bottom: top + scroller.clientHeight * scale, scale };
    };
    // Sample immediately before each write: the reader may scroll while the request is pending. A row
    // already partly visible at the top is an anchor too. Never assume new height arrived above it.
    const keepReadingPlace = (write) => {
        if (!nodes.size || !scroller.clientHeight) return write();
        const before = viewport(), rows = [...nodes], anchors = [];
        let lo = 0, hi = rows.length;
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (rows[mid][1].getBoundingClientRect().bottom <= before.top) lo = mid + 1; else hi = mid;
        }
        for (let i = lo; i < rows.length; i++) {
            const [id, node] = rows[i], rect = node.getBoundingClientRect();
            if (rect.top >= before.bottom) break;
            anchors.push([id, (rect.top - before.top) / before.scale]);
        }
        write();
        const anchor = anchors.find(([id]) => nodes.has(id));
        if (anchor) {
            const [id, offset] = anchor, after = viewport();
            const shift = (nodes.get(id).getBoundingClientRect().top - after.top) / after.scale - offset;
            // Never `scrollBy`: under a page zoom WebKit moves the screen by the unzoomed way (chat_reading_position.js).
            if (shift) scroller.scrollTo({ top: scroller.scrollTop + shift });
        }
    };
    // `replacing`: a loaded range's index, or a newest page that replaces every range once it arrives:
    // 'chain' (Refresh history) or 'changed' (the shown chain's view changed). `reason`: why, which the server counts.
    async function loadPage(askedCursor = null, replacing = null, reason = 'navigate') {
        if (closed || busy) return;
        controller?.abort(); controller = new AbortController(); const version = ++generation;
        const focused = host.contains(document.activeElement) ? document.activeElement : null;
        let cursor = askedCursor, target = replacing;
        const display = (write) => typeof target !== 'string' ? keepReadingPlace(write) : write();
        busy = true; retry = null;
        display(() => {
            find('[data-history-retry]').hidden = true;
            find('[data-history-status]').textContent = 'Reading captured history…';
            find('[data-history-status]').dataset.tone = 'muted';
        });
        find('[data-history-older]').disabled = true; find('[data-history-refresh]').disabled = true;
        const mode = cursor === null ? 'newest' : target === null ? 'older' : 'page';
        const read = (askCursor, readMode, decision = null) => readHistory({ chatId: room.room_chat_id, cursor: askCursor,
            signal: controller.signal, tags: decision ? { reason, mode: readMode, decision } : { reason, mode: readMode } });
        // A page must be whole and continue somewhere new, or nothing was skipped and nothing is pretended.
        const check = (value, asked) => {
            if (!Array.isArray(value?.messages) || value.messages.some((row) => typeof row?.text !== 'string')
                || (value.has_more === true && (typeof value.next_cursor !== 'string' || !value.next_cursor || value.next_cursor === asked))) {
                throw new Error('Captured history page is invalid; no page was skipped.');
            }
        };
        const walked = new Set();
        let landed = false;
        try {
            while (!closed && version === generation) {
                let page;
                try {
                    page = await read(cursor, mode);
                } catch (error) {
                    // A first import can invalidate the whole chain between any two reads.
                    if (cursor === null || error?.body?.reason_code !== 'history_view_changed' || closed || version !== generation) throw error;
                    cursor = null; target = 'changed';
                    page = await read(null, 'newest', 'view_changed');
                }
                if (closed || version !== generation) return;
                check(page, cursor);
                if (page.has_more && walked.has(page.next_cursor)) throw new Error('Captured history repeated a cursor.');
                const saved = { page, askedCursor: page.page_cursor || cursor };
                if (target === 'chain' || target === 'changed') pages.splice(0, pages.length, saved);
                else if (target !== null) pages[target] = saved; else pages.unshift(saved);
                // Keep the range and its retry handle, even if this portion contains only hidden steps.
                if (target !== null || mode !== 'older' || !page.has_more
                    || page.messages.some(row => shownRow(row) && !nodes.has(key(row)))) break;
                landed = true; walked.add(cursor); cursor = page.next_cursor;
            }
            landed = false;
            display(paint);
            if (target === 'changed') find('[data-history-status]').textContent = 'Saved history changed, so it was read again from the newest messages.';
        } catch (error) {
            if (closed || version !== generation) return;
            previewsRefused(error);  // a current refusal takes this browser's saved conversation text (chat_preview.js)
            display(() => {
                if (landed) paint();
                find('[data-history-status]').textContent = failureText(error);
                find('[data-history-status]').dataset.tone = 'error';
                retry = () => loadPage(cursor, target, 'retry'); find('[data-history-retry]').hidden = false;
            });
        } finally {
            if (!closed && version === generation) {
                busy = false; find('[data-history-older]').disabled = false; find('[data-history-refresh]').disabled = false;
                // A control disabled while it read, or gone with its range, dropped the focus: give it back
                // within the reader, never to the page. Focus moved elsewhere meanwhile stays there.
                const active = document.activeElement;
                if (focused && (!active || active === document.body || (host.contains(active) && active.hidden))) {
                    const older = find('[data-history-older]');
                    (focused.isConnected && !focused.hidden ? focused : older.hidden ? find('[data-history-refresh]') : older)
                        .focus({ preventScroll: true });
                }
            }
        }
    }
    const click = (event) => {
        if (event.target.closest('[data-history-back]')) { onBack(); return; }
        if (event.target.closest('[data-history-retry]')) { void retry?.(); return; }
        if (event.target.closest('[data-history-refresh]')) { void loadPage(null, 'chain', 'refresh'); return; }
        const range = event.target.closest('[data-history-range]');
        if (range) { const index = Number(range.dataset.historyRange); void loadPage(pages[index].askedCursor, index, 'retry'); return; }
        if (event.target.closest('[data-history-older]')) void loadPage(pages[0]?.page.next_cursor);
    };
    host.addEventListener('click', click);
    const updatePlace = (value) => {
        place = value;
        find('[data-history-state]').textContent = placeHistoryState(place);
        updateHeardLabels(host, place);
    };
    updatePlace(place);
    void loadPage(null, null, 'open');
    return { updatePlace, close() {
        if (closed) return;
        closed = true; generation += 1; controller?.abort(); clear(); host.removeEventListener('click', click); host.replaceChildren();
    } };
}
