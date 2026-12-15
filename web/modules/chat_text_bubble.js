// One text row of a room's feed drawn as its bubble (docs/DESIGN.md "Chat authorship and System rows", "Replies"):
// the sender line; the words in their author's voice (the owner's literal with each explicit address linked,
// Ouroboros's sanitized Markdown, System text escaped unless `markdown: true`, a Skill Review its own disclosure, a
// known host prefix hidden at display only); its attachments, record link, pending note and time; and the doors a
// saved row offers: Copy with the exact words shown, Share's source (an Ouroboros message's own words,
// message_actions.js), the reply quote and Reply (chat_reply.js), the Project reference of another room's answer
// (project_answer.js). Its caller decides whether a row is new, places the bubble and enhances its Markdown once it
// is mounted. A host notice says its one line, Copy keeps that line, and its raw details open from Details.
import { escapeHtmlAttr, escapeHtmlText as escapeHtml } from './utils.js';
import { destroyChatMarkdown, linkify, renderChatMarkdown } from './chat_markdown.js';
import { hostRowDisplayText, hostSentenceText, noticeLine } from './host_notice_text.js';
import { tr } from './i18n.js';
import { rawDetails } from './ui_primitives.js';
import { attachmentCaption, attachmentViews } from './chat_attachments.js';
import { renderSkillReviewDisclosure, wireSkillReviewDisclosure } from './skill_review_card.js';
import { evidenceLinkHtml, formatMsgTime, senderLabel, stampNodeTimestamp } from './chat_activity.js';
import { adoptsRetainedCopy, captionRevisionKey, rowAddressStem, stampHistoryNode, stampVersion } from './chat_history_replay.js';
import { nextRevisionOrder } from './chat_timeline_order.js';
import { decorateContactSource } from './chat_media.js';
import { recordAnswerWords } from './message_actions.js';
import { PROJECT_ROW_TYPES, decorateProjectRow, openAnswerAt, syncSavedProjectContext } from './project_answer.js';
import { markSwarmLabel } from './swarm_presentation.js';
import { createRetryNotes } from './standard_retry_notes.js';

/**
 * What a text row's `.message` shows, the one path its bubble (below) and the room's search (chat_search_words.js)
 * read: a host sentence in the install's language, a known host prefix hidden, the owner's literal words without the
 * composer's file-name tail, Ouroboros's (or a Markdown System row's) sanitized Markdown, other System text escaped,
 * a Skill Review's disclosure. `attachments` are the owner's attachment views. Answers `{ rendered, rich, shown,
 * skillReview, unparsed }`: the `.message` HTML, whether it is rich Markdown (enhanced once mounted), the words Copy
 * keeps, whether the row is a Skill Review and whether Markdown was left unparsed (no parser: its marks show).
 */
export function bubbleWords(text, role, { markdown = false, systemType = '', source = '', attachments = [], narration,
    textPlaceholder = false, skillReview: review = null, notice = null } = {}) {
    const stored = text;
    if (role === 'system' && ['task_pause_notice', 'legacy_memory_notice'].includes(systemType)) text = hostSentenceText(text);
    // A notice's line is what it says and what Copy keeps; other rows: render-only, Copy keeps `shown`.
    text = noticeLine({ role, narration, notice }) || text;
    const painted = hostRowDisplayText({ text: stored, role, system_type: systemType, narration, notice }, text);
    const skillReview = role === 'system' && systemType === 'skill_review' && narration !== true;
    const rich = role !== 'user' && !skillReview && (role !== 'system' || markdown === true);
    // Only the web composer writes the file-name tail; a Telegram/skill caption is kept word for word.
    const shown = attachments.length ? attachmentCaption(text, attachments,
        { placeholder: textPlaceholder === true, composed: source === 'web' }) : text;
    let unparsed = false;  // Markdown the page could not parse shows its marks: other coordinates than a parsed page's
    const rendered = role === 'user'
        ? linkify(shown)
        : skillReview
            ? renderSkillReviewDisclosure(text, review || null)
            : role === 'system' && markdown !== true
                ? escapeHtml(painted)
                : renderChatMarkdown(painted, { rowLinks: true, onPlain: () => { unparsed = true; } });
    return { rendered, rich, shown, skillReview, unparsed };
}

/** Puts `· model` (`· Auto · model` where Auto chose it) after the time of an Ouroboros answer whose row names the model that wrote it (`reply_model`: what that
 *  very reply named, ouroboros/reply_model.py). A row without one says nothing; a progress note never has one. */
export function markReplyModel(bubble, row, { role = '', isProgress = false } = {}) {
    const model = role === 'assistant' && !isProgress && typeof row?.reply_model === 'string' ? row.reply_model.trim() : '';
    const time = model ? bubble?.querySelector('.msg-time') : null;
    if (!time || time.querySelector('.msg-model')) return false;
    const doc = time.ownerDocument || document;
    const dot = doc.createElement('span');
    dot.className = 'msg-time-sep';
    dot.setAttribute('aria-hidden', 'true');
    dot.textContent = '·';
    const name = doc.createElement('bdi');
    name.className = 'msg-model';
    // A reply Auto chose the model for says so (`reply_basis: "auto"`, CLIENT_CONTRACT basis `auto`), and tells its room's
    // composer which model Auto chose last (composer_model.js: the capsule's Auto · model).
    const auto = row?.reply_basis === 'auto';
    name.textContent = auto ? `${tr('model.reply.auto', 'Auto')} · ${model}` : model;
    if (auto) name.dataset.basis = 'auto';
    time.append(dot, name);
    if (auto) {
        const View = doc.defaultView?.CustomEvent || globalThis.CustomEvent;
        if (typeof View === 'function') bubble.dispatchEvent?.(new View('ouro:auto-reply', { bubbles: true, detail: { model, ts: String(row?.ts || '') } }));
    }
    return true;
}

/**
 * One room's text bubbles. `chatMedia` is the room's media owner (chat_media.js: a row's attachments, its Copy and the
 * room's hold on what a row's action opens), `replies` its replies (chat_reply.js) and `feed` its column of rows;
 * `isMain` and `ownProjectId` name the room; `onDomWrite` is its stable-viewport seam; `cards` its work cards by task and
 * `cardShown(card)` whether one is on screen (a reply's note of a repeat on Standard follows it, and a log frame of
 * the room that says one reaches it: standard_retry_notes.js). The returned
 * `draw(text, role, { markdown, ts, isProgress, meta, legacyKey, opts })` takes a row as its caller normalized it
 * (`meta`: the identity fields that also deduplicate it; `legacyKey`: its key without a history id) and answers
 * `{ bubble, rich }`: the bubble, built but not yet placed, and whether its words are rich Markdown.
 */
export function createTextBubbles({ chatMedia, replies, feed, isMain = false, ownProjectId = '',
    onDomWrite = (write) => write(), enhanceMarkdown = () => {}, cards, cardShown }) {
    const retryNotes = createRetryNotes({ cards, cardShown, feed, onDomWrite });
    // Per-node provenance of the latest words drawn/revised onto each bubble (WeakMap: GC'd with removed DOM nodes).
    const revisionState = new WeakMap();
    const isHistoryWrite = (opts) => Boolean(opts?.historyId || Number.isFinite(opts?.readOrder) || Number.isFinite(opts?.requestedAt));
    function recordRevision(node, opts, live) {
        if (live) {
            revisionState.set(node, { order: nextRevisionOrder(), at: Date.now(), live: true });
            return;
        }
        const order = Number.isFinite(opts?.readOrder) ? opts.readOrder : null;
        const at = Number.isFinite(opts?.requestedAt) ? opts.requestedAt : null;
        if (order === null && at === null) return;
        const current = revisionState.get(node);
        if (current && order !== null && current.order !== null && order < current.order) return;
        revisionState.set(node, { order, at, live: false });
    }
    function isStaleHistoryWrite(node, opts) {
        if (!isHistoryWrite(opts)) return false;
        const current = revisionState.get(node);
        if (!current) return false;
        const order = Number.isFinite(opts?.readOrder) ? opts.readOrder : null;
        if (order !== null && current.order !== null) return order < current.order;
        const at = Number.isFinite(opts?.requestedAt) ? opts.requestedAt : null;
        if (at !== null && current.at !== null) return current.live ? current.at >= at : at < current.at;
        return false;
    }
    function draw(text, role, { markdown = false, ts, isProgress = false, meta, legacyKey = '', opts = {} }) {
        const pending = !!opts.pending;
        const ephemeral = !!opts.ephemeral;
        const { source, systemType, projectId } = meta;
        const attachments = role === 'user' ? attachmentViews(opts.attachments) : [];
        const bubble = document.createElement('div');
        bubble.className = `chat-bubble ${role}` + (isProgress ? ' progress' : '');
        if (pending) bubble.classList.add('pending');
        if (ephemeral) bubble.dataset.ephemeral = '1';
        for (const key of ['clientMessageId', 'systemType', 'senderSessionId', 'taskId', 'deliveryId', 'projectId']) {
            if (meta[key]) bubble.dataset[key] = meta[key];
        }
        if (role === 'user' && Number.isInteger(meta.ownerChatId)) bubble.dataset.ownerChatId = String(meta.ownerChatId);
        // A Project's retained copy names its original's room (history's `chat_id`), the room that room's receipts for
        // it name (chat_history_replay.statedOwnerRoom). A copy from before copies named it states none.
        if (role === 'user' && opts.originProjected && Number.isInteger(opts.reply?.chat_id)) {
            bubble.dataset.sourceChatId = String(opts.reply.chat_id);
            if (opts.reply.source_row_address) bubble.dataset.sourceRowAddress = opts.reply.source_row_address;
        }
        const captionKey = captionRevisionKey(opts.reply, role, { ...meta, ts });
        if (captionKey) bubble.dataset.captionKey = captionKey;
        stampVersion(bubble, opts.reply, opts.historyId);
        if (legacyKey) bubble.dataset.messageKey = legacyKey;
        if (opts.reply?.stored_history_id) bubble.dataset.storedHistoryId = opts.reply.stored_history_id;
        stampHistoryNode(bubble, opts.historyId, opts.historyPosition);

        const notice = role === 'system' ? opts.reply?.notice : null;
        // A notice's phrase alone, for a reader that sets its step under it (the call card); the bubble says the line.
        if (typeof notice?.phrase === 'string' && notice.phrase && opts.narration !== true) bubble.dataset.noticePhrase = notice.phrase;
        else delete bubble.dataset.noticePhrase;
        const { rendered, rich: richMarkdown, shown, skillReview, unparsed } = bubbleWords(text, role, { markdown, systemType, source,
            attachments, narration: opts.narration, textPlaceholder: opts.textPlaceholder, skillReview: opts.skillReview, notice });
        if (skillReview) bubble.classList.add('chat-skill-review');
        // A passage's coordinates are the parsed words': an unparsed message offers none, nor lands a saved one.
        const authored = ['user', 'assistant'].includes(role) && !isProgress && opts.textPlaceholder !== true && Boolean(shown)
            && !unparsed;
        const timeFmt = formatMsgTime(ts);
        const timeHtml = timeFmt ? `<div class="msg-time" title="${escapeHtmlAttr(timeFmt.full)}">${escapeHtml(timeFmt.short)}</div>` : '';
        const pendingHtml = pending ? `<div class="msg-pending">Queued until reconnect</div>` : '';
        // Preserve the card's source link in a standalone row.
        const evidenceHtml = evidenceLinkHtml(opts.evidenceRef);
        const footer = `${evidenceHtml}${pendingHtml}${retryNotes.html(bubble, role, isProgress, opts)}${timeHtml}`;
        const label = senderLabel(role, isProgress, systemType, meta);
        bubble.innerHTML = `
            <div class="sender">${escapeHtml(label)}</div>
            <div class="message${richMarkdown ? ' ui-rich-content' : ''}"${authored ? ' data-reply-body' : ''}>${rendered}</div>
            ${footer}
        `;
        stampNodeTimestamp(bubble, ts);
        if (notice?.details && opts.narration !== true) bubble.querySelector('.message')
            .after(rawDetails(document, notice.details, tr('chat.notice.details', 'Details')));
        decorateContactSource(bubble, opts.presenceContact);
        if (attachments.length) chatMedia.mountAttachments(bubble, attachments, shown);
        if (!isProgress && shown) {
            chatMedia.attachCopyControl(bubble, String(shown));
            // What Share passes on: Ouroboros's own message, Copy's exact words (a note between works is not one).
            if (role === 'assistant' && systemType !== 'relay_entry' && !String(systemType).startsWith('peer_letter') && opts.textPlaceholder !== true) {
                recordAnswerWords(bubble, String(shown), (close) => chatMedia.holdTransient(bubble, close));
            }
        }
        if (!isProgress) { replies.decorate(bubble, opts.reply); markSwarmLabel(feed, opts.reply, bubble); }
        // Legacy start/transfer rows without task or Project stay plain text with Copy; an answer tied to
        // another room's work ends with that Project reference, unfolded.
        const projectRow = PROJECT_ROW_TYPES.has(systemType);
        if (projectRow ? !(isMain && ['project_handoff', 'project_started'].includes(systemType))
            : role === 'assistant' && projectId !== ownProjectId) decorateProjectRow(bubble, { ...meta, ...opts, role,
            fold: projectRow && role === 'assistant', addedAt: ts });
        markReplyModel(bubble, opts.reply, { role, isProgress });  // last: a Project's ending redraws its time line
        syncSavedProjectContext(bubble, opts.originProjected, opts.originId);
        if (skillReview) wireSkillReviewDisclosure(bubble, { onDomWrite, own: dispose => chatMedia.own(dispose, bubble) });
        if (isHistoryWrite(opts)) recordRevision(bubble, opts, false);
        else if (!pending && !ephemeral && (captionKey || opts.reply?.row_address)) recordRevision(bubble, opts, true);
        return { bubble, rich: richMarkdown };
    }
    // Revise an already-mounted live-call caption (or same-stem revised row) in place without replacing its DOM node
    // or re-rendering unchanged ordinary history rows.
    const reviseWords = function revise(node, text, role, { markdown = false, isProgress = false, meta = {}, legacyKey = '', opts = {} } = {}) {
        if (!node || opts.originProjected || node.dataset.originProjected) return false;
        const captionKey = captionRevisionKey(opts.reply, role, meta);
        const prevAddress = node.dataset.rowAddress || '';
        const nextAddress = String(opts.reply?.row_address || '');
        const sameStemRevised = Boolean(prevAddress && nextAddress && prevAddress !== nextAddress
            && rowAddressStem(prevAddress) && rowAddressStem(prevAddress) === rowAddressStem(nextAddress));
        const versionOf = opts.reply?.version_of?.address || '';
        const isVersion = Boolean(versionOf && (versionOf === prevAddress || versionOf === node.dataset.versionOf));
        const isCaption = Boolean(captionKey || node.dataset.captionKey);
        if (!isCaption && !sameStemRevised && !isVersion) return false;
        // Words a later version took never give way to an earlier version a later page or a replay brings back.
        if ((Number(opts.reply?.version_of?.version) || 1) < (Number(node.dataset.captionVersion) || 1)) return false;
        const fromHistory = isHistoryWrite(opts);
        // An original append redelivered after history's stored revision is not another edit.
        if (!fromHistory && !isVersion && opts.reply?.stored_history_id && opts.reply.stored_history_id === node.dataset.historyId) return false;
        if (prevAddress && nextAddress && prevAddress === nextAddress) {
            if (fromHistory && !isStaleHistoryWrite(node, opts)) recordRevision(node, opts, false);
            return false;
        }
        if (fromHistory && isStaleHistoryWrite(node, opts)) return false;
        const body = [...(node.children || [])].find((child) => child.classList?.contains('message')) || node.querySelector?.('.message');
        if (!body) return false;
        const { source, systemType } = meta;
        const attachments = role === 'user' ? attachmentViews(opts.attachments) : [];
        const notice = role === 'system' ? opts.reply?.notice : null;
        const { rendered, rich: richMarkdown, shown, unparsed } = bubbleWords(text, role, { markdown, systemType, source,
            attachments, narration: opts.narration, textPlaceholder: opts.textPlaceholder, skillReview: opts.skillReview, notice });
        if (!sameStemRevised && !nextAddress && body.innerHTML === rendered) return false;

        destroyChatMarkdown(node);
        body.innerHTML = rendered;
        body.classList.toggle('ui-rich-content', richMarkdown);
        const authored = ['user', 'assistant'].includes(role) && !isProgress && opts.textPlaceholder !== true && Boolean(shown)
            && !unparsed;
        if (authored) body.setAttribute('data-reply-body', '');
        else body.removeAttribute('data-reply-body');
        if (captionKey) node.dataset.captionKey = captionKey;
        stampVersion(node, opts.reply, opts.historyId);
        if (legacyKey) node.dataset.messageKey = legacyKey;

        const doc = node.ownerDocument || globalThis.document;
        const actionsRow = [...(node.children || [])].find((child) => child.classList?.contains('chat-message-actions')) || null;
        const oldCopy = [...((actionsRow || node).children || [])].find((child) => child.classList?.contains('chat-message-copy')) || null;
        const hadCopyFocus = Boolean(oldCopy && doc?.activeElement === oldCopy);
        const copyBefore = oldCopy && actionsRow && oldCopy.parentNode === actionsRow
            ? (oldCopy.nextSibling ?? oldCopy.nextElementSibling) : null;
        if (oldCopy) { chatMedia.release?.(oldCopy); oldCopy.remove(); }
        if (!isProgress && shown) {
            const copy = chatMedia.attachCopyControl(node, String(shown));
            if (copy && actionsRow && copy.parentNode !== actionsRow) {
                if (copyBefore && copyBefore.parentNode === actionsRow) actionsRow.insertBefore(copy, copyBefore);
                else actionsRow.appendChild(copy);
            }
            if (hadCopyFocus) copy?.focus?.({ preventScroll: true });
            if (role === 'assistant' && systemType !== 'relay_entry' && !String(systemType).startsWith('peer_letter') && opts.textPlaceholder !== true) {
                recordAnswerWords(node, String(shown), (close) => chatMedia.holdTransient(node, close));
            }
        }
        if (!isProgress) {
            replies.stamp?.(node, opts.reply);
            replies.syncDerivedQuotes?.(node);
        }
        if (richMarkdown) enhanceMarkdown(node);
        // call_card.js observes `feed` with `{ childList: true }`: re-inserting a folded node at its exact index
        // keeps its DOM identity while queueing a childList mutation so the folded call card refreshes.
        if (node.classList?.contains('call-folded') && node.parentNode === feed) {
            feed.insertBefore(node, node.nextSibling ?? node.nextElementSibling);
        }
        recordRevision(node, opts, !fromHistory);
        return true;
    };
    // A row's words and what it says of the repeat on Standard are read together, in place (standard_retry_notes.js).
    draw.revise = (node, text, role, args = {}) => {
        const noted = retryNotes.sync(node, role, args.isProgress === true, args.opts || {});
        return reviseWords(node, text, role, args) || noted;
    };
    draw.follow = retryNotes.follow;
    draw.heard = retryNotes.heard;
    draw.reconcile = function reconcile(node, text, role, { markdown = false, isProgress = false, meta = {}, legacyKey = '', opts = {}, adopt = false } = {}) {
        const revised = draw.revise(node, text, role, { markdown, isProgress, meta, legacyKey, opts });
        const adopted = adopt && adoptsRetainedCopy(node, opts) && replies.adopt(opts.reply, node);
        const quoted = replies.syncDerivedQuestion(node, opts.reply, { authoritative: true });
        const origin = syncSavedProjectContext(node, opts.originProjected, opts.originId);
        // A completion copy drawn before its answer's row was known (a legacy copy has no delivery id) learns it here.
        const named = openAnswerAt(node, opts.projectRowAddress);
        const modelled = markReplyModel(node, opts.reply, { role, isProgress });
        return revised || adopted || quoted || origin || named || modelled;
    };
    return draw;
}
