// One text row of a room's feed drawn as its bubble (docs/DESIGN.md "Chat authorship and System rows", "Replies"):
// the sender line; the words in their author's voice (the owner's literal with each explicit address linked,
// Ouroboros's sanitized Markdown, System text escaped unless `markdown: true`, a Skill Review its own disclosure, a
// known host prefix hidden at display only); its attachments, record link, pending note and time; and the doors a
// saved row offers: Copy with the exact words shown, Share's source (an Ouroboros message's own words,
// message_actions.js), the reply quote and Reply (chat_reply.js), the Project reference of another room's answer
// (project_answer.js). Its caller decides whether a row is new, places the bubble and enhances its Markdown once it
// is mounted. A host notice says its one line, Copy keeps that line, and its raw details open from Details.
import { escapeHtmlText as escapeHtml } from './utils.js';
import { destroyChatMarkdown, linkify, renderChatMarkdown } from './chat_markdown.js';
import { hostRowDisplayText, hostSentenceText, hostWords, noticeWords } from './host_notice_text.js';
import { tr, tx, withPassiveLookups } from './i18n.js';
import { rawDetails } from './ui_primitives.js';
import { attachmentCaption, attachmentViews, resayUnconfirmedSends } from './chat_attachments.js';
import { paintAttachmentAccess, resayAttachmentAccess } from './chat_attachment_receipts.js';
import { renderSkillReviewDisclosure, resaySkillReviewDetail, skillReviewToggleWords, wireSkillReviewDisclosure } from './skill_review_card.js';
import { evidenceLinkHtml, senderLabel, stampNodeTimestamp } from './chat_activity.js';
import { adoptsRetainedCopy, captionRevisionKey, rowAddressStem, stampHistoryNode, stampVersion } from './chat_history_replay.js';
import { nextRevisionOrder } from './chat_timeline_order.js';
import { decorateContactSource, messageTimeHtml, resayMediaChrome, resayMessageTimes } from './chat_media.js';
import { DEFAULT_AUTHOR, DEFAULT_AUTHOR_CODE, forwardedWords } from './chat_reply_quote.js';
import { recordAnswerWords } from './message_actions.js';
import { PROJECT_ROW_TYPES, decorateProjectRow, openAnswerAt, resayTerminalTime, syncSavedProjectContext } from './project_answer.js';
import { markSwarmLabel } from './swarm_presentation.js';
import { createRetryNotes } from './standard_retry_notes.js';
import { writeLeadingText, writeTextInPlace, writeUnselected } from './selection_lifecycle.js';

const LEGACY_HOST_SENTENCES = new Set(['task_pause_notice', 'legacy_memory_notice']);
const hostBubbleText = (row, view = noticeWords(row)) => view?.line
    || (hostWords(row) && LEGACY_HOST_SENTENCES.has(row.system_type) ? hostSentenceText(row.text) : row.text);
const localizableSender = (role, isProgress, systemType, meta) => !meta.senderLabel || (role !== 'user' && (role === 'system' || isProgress || systemType !== 'peer_letter'));
// A Project mirror voices its recorded answer as assistant; letter parts use that voice for display only.
const answersOwnerFiles = (text, role, isProgress, systemType) => role === 'assistant' && !isProgress
    && (!systemType || ['project_completion_summary', 'proactive_message', 'relay_reply'].includes(systemType))
    && Boolean(text?.trim());
const setWords = (node, words) => { if (node && node.textContent !== words) node.textContent = words; };
// A default author word reads the lookup every default author shares (chat_reply_quote.js): its code only when the
// label is that role's own word, so a pin of `System` never rewrites `Thought`.
const senderCode = (role, label) => (DEFAULT_AUTHOR[role] === label ? DEFAULT_AUTHOR_CODE[role] : '');
// A message the owner forwarded keeps their sender line and names the words' writer after it.
function markForwarded(bubble, from) {
    const mark = document.createElement('span');
    mark.className = 'sender-forwarded';
    mark.dataset.forwardedFrom = from;
    mark.textContent = forwardedWords(from);
    bubble.querySelector('.sender').append(' ', mark);
}

/**
 * What a text row's `.message` shows, the one path its bubble (below) and the room's search (chat_search_words.js)
 * read: a host sentence in the install's language, a known host prefix hidden, the owner's literal words without the
 * composer's file-name tail, Ouroboros's (or a Markdown System row's) sanitized Markdown, other System text escaped,
 * a Skill Review's disclosure. `attachments` are the owner's attachment views. Answers `{ rendered, rich, shown,
 * skillReview, unparsed }`: the `.message` HTML, whether it is rich Markdown (enhanced once mounted), the words Copy
 * keeps, whether the row is a Skill Review and whether Markdown was left unparsed (no parser: its marks show).
 */
export function bubbleWords(stored, role, { markdown = false, systemType = '', source = '', attachments = [], narration,
    textPlaceholder = false, skillReview: review = null, notice = null, provenance, declared_author } = {}) {
    const row = { text: stored, role, system_type: systemType, narration, notice, provenance, declared_author };
    const view = noticeWords(row);
    const text = hostBubbleText(row, view);
    const painted = view?.line || hostRowDisplayText(row, text);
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
    return { rendered, rich, shown, skillReview, unparsed, noticePhrase: view?.phrase, painted,
        hostRow: view || (hostWords(row) && LEGACY_HOST_SENTENCES.has(systemType)) ? row : null };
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
    onDomWrite = (write) => write(), enhanceMarkdown = () => {}, cards, cardShown, kept: retainedRanges = () => null }) {
    const retryNotes = createRetryNotes({ cards, cardShown, feed, onDomWrite });
    // Per-node provenance of the latest words drawn/revised onto each bubble (WeakMap: GC'd with removed DOM nodes).
    const revisionState = new WeakMap();
    const hostText = new WeakMap();
    const senders = new WeakMap();
    // Enhancement rewrites the DOM (e.g. highlighting a code fence), not the pending row's generated markup.
    const pendingMarkup = new WeakMap();
    const copyText = new WeakMap(), confirmedHistory = new WeakSet(), deferredRevision = new WeakMap();
    const bubbleOptions = (opts, markdown, systemType, source, attachments) => ({ markdown, systemType, source,
        attachments, narration: opts.narration, textPlaceholder: opts.textPlaceholder, skillReview: opts.skillReview,
        notice: opts.reply?.notice, provenance: opts.reply?.provenance, declared_author: opts.reply?.declared_author });
    const copyWords = (node) => () => {
        const kept = hostText.get(node);
        return kept ? (kept.markup == null ? hostBubbleText(kept.row) : kept.shown) : copyText.get(node);
    };
    function syncCopy(node, words) {
        const row = node.querySelector(':scope > .chat-message-actions');
        const copy = node.querySelector(':scope > .chat-message-copy, :scope > .chat-message-actions > .chat-message-copy');
        copyText.set(node, String(words || ''));
        if (words && !copy) {
            const button = chatMedia.attachCopyControl(node, copyWords(node));
            if (button && row) row.appendChild(button);
        } else if (!words && copy) { chatMedia.release?.(copy); copy.remove(); }
    }
    const detailsLabel = () => tr('chat.notice.details', 'Details');
    function keepNotice(node, row, phrase, options, body, markup, shown) {
        const previous = hostText.get(node);
        if (phrase != null) node.dataset.noticePhrase = phrase;
        else delete node.dataset.noticePhrase;
        const raw = row?.notice?.details;
        let details = previous?.details;
        if (raw !== previous?.row.notice?.details) {
            details?.remove();
            details = raw ? rawDetails(document, raw, detailsLabel()) : null;
            if (details) body?.after(details);
        }
        if (row) hostText.set(node, { row, options, details, markup, shown });
        else hostText.delete(node);
    }
    function sender(node, role, isProgress, systemType, meta) {
        const label = senderLabel(role, isProgress, systemType, meta);
        if (!localizableSender(role, isProgress, systemType, meta)) { senders.delete(node); return label; }
        senders.set(node, [label, senderCode(role, label)]);
        return tx(label, senderCode(role, label));
    }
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
        // A call's opening row names its engine and model as typed facts (gateway `call_engine`); the call card says them
        // in the reader's language. A row without them (an older opening, a malformed value) stays its English words.
        const engine = role === 'system' && systemType === 'call_open' ? opts.reply?.call_engine : null;
        if (engine && [engine.engine, engine.model].every(name => typeof name === 'string' && name.trim()) && typeof engine.vision === 'boolean') {
            bubble.dataset.callEngine = JSON.stringify({ engine: engine.engine, model: engine.model, vision: engine.vision });
        }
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
        // A row shown before its write keeps the key its receipt names (chat_row_receipts.js); progress takes no address.
        if (typeof opts.reply?.pending_row === 'string' && !isProgress) bubble.dataset.pendingRow = opts.reply.pending_row;
        stampHistoryNode(bubble, opts.historyId, opts.historyPosition);

        const options = bubbleOptions(opts, markdown, systemType, source, attachments);
        const { rendered, rich: richMarkdown, shown, skillReview, unparsed, hostRow, noticePhrase } = bubbleWords(text, role, options);
        if (skillReview) bubble.classList.add('chat-skill-review');
        // A passage's coordinates are the parsed words': an unparsed message offers none, nor lands a saved one.
        const authored = ['user', 'assistant'].includes(role) && !isProgress && opts.textPlaceholder !== true && Boolean(shown)
            && !unparsed;
        const timeHtml = messageTimeHtml(ts);
        const pendingHtml = pending ? `<div class="msg-pending" data-pending-code="chat.pending.queued">${escapeHtml(tr('chat.pending.queued', 'Queued until reconnect'))}</div>` : '';
        // Preserve the card's source link in a standalone row.
        const evidenceHtml = evidenceLinkHtml(opts.evidenceRef);
        const footer = `${evidenceHtml}${pendingHtml}${retryNotes.html(bubble, role, isProgress, opts)}${timeHtml}`;
        bubble.innerHTML = `
            <div class="sender">${escapeHtml(sender(bubble, role, isProgress, systemType, meta))}</div>
            <div class="message${richMarkdown ? ' ui-rich-content' : ''}"${authored ? ' data-reply-body' : ''}>${rendered}</div>
            ${footer}
        `;
        stampNodeTimestamp(bubble, ts);
        if (role === 'user' && typeof opts.reply?.forwarded_from === 'string') markForwarded(bubble, opts.reply.forwarded_from);
        if (hostRow) keepNotice(bubble, hostRow, noticePhrase, options, bubble.querySelector('.message'), richMarkdown ? rendered : null, shown);
        else if (richMarkdown && bubble.dataset.pendingRow) pendingMarkup.set(bubble, rendered);
        decorateContactSource(bubble, opts.presenceContact);
        if (attachments.length) chatMedia.mountAttachments(bubble, attachments, shown);
        if (systemType === 'peer_letter') bubble.letterCopy = (words) => syncCopy(bubble, words);
        if (answersOwnerFiles(text, role, isProgress, systemType)) paintAttachmentAccess(bubble, opts.reply?.attachment_access);
        if (!isProgress && shown) {
            // Copy preserves a notice's line, including a rich line held in its earlier language by selection.
            syncCopy(bubble, shown);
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
        syncSavedProjectContext(bubble, opts.originProjected, opts.originId);
        if (skillReview) wireSkillReviewDisclosure(bubble, { onDomWrite, own: dispose => chatMedia.own(dispose, bubble) });
        if (isHistoryWrite(opts)) recordRevision(bubble, opts, false);
        // A receipt may have named this live append already. It confirmed the address, not a newer paint of its words.
        else if (!pending && !ephemeral && (captionKey || (opts.reply?.row_address
            && (!bubble.dataset.pendingRow || opts.reply.version_of?.address)))) {
            recordRevision(bubble, opts, true);
        }
        return { bubble, rich: richMarkdown };
    }
    function paintNotice(bubble, body, kept, words) {
        if (body.classList.contains('project-ending') || words.skillReview) return;
        const phrase = (value) => {
            if (value != null && bubble.dataset.noticePhrase !== value) bubble.dataset.noticePhrase = value;
        };
        if (!words.rich) {
            // Remap both ends in the existing Text so a selected literal stays selected.
            writeTextInPlace(body, words.painted, retainedRanges());
            phrase(words.noticePhrase);
        } else if (kept.markup !== words.rendered && !kept.repainting) {
            // Enhanced Markdown can carry a selection across elements. Keep that body until selection releases.
            const state = kept.repaintState ||= { deferred: new Set(), retainedRanges };
            kept.repainting = true;
            writeUnselected(body, state, onDomWrite, () => withPassiveLookups(() => {
                kept.repainting = false;
                const latest = bubbleWords(kept.row.text, kept.row.role, kept.options);
                if (kept.markup !== latest.rendered) {
                    destroyChatMarkdown(bubble);
                    body.innerHTML = kept.markup = latest.rendered;
                    enhanceMarkdown(bubble);
                }
                kept.shown = latest.shown;
                phrase(latest.noticePhrase);
            }), () => hostText.get(bubble) !== kept);
            if (state.deferred.size && !state.owned) {
                state.owned = true;
                chatMedia.own(() => { for (const stop of state.deferred) stop(); }, bubble);
            }
        }
    }

    // Reword mounted chrome from retained facts without rebuilding or rereading its row.
    const resayNotices = () => withPassiveLookups(() => {
        resayMessageTimes(feed);
        resayMediaChrome(feed, retainedRanges());
        resayUnconfirmedSends(feed, retainedRanges());
        resayAttachmentAccess(feed);
        for (const bubble of feed.querySelectorAll('.chat-bubble')) {
            resayTerminalTime(bubble);
            const own = senders.get(bubble);
            if (own) writeLeadingText(bubble.querySelector('.sender'), tx(own[0], own[1], { passive: true }), retainedRanges());
            const mark = bubble.querySelector('.sender-forwarded');
            if (mark) setWords(mark, forwardedWords(mark.dataset.forwardedFrom, { passive: true }));
            const kept = hostText.get(bubble);
            if (!kept) continue;
            const { row, options, details } = kept;
            const body = bubble.querySelector('.message');
            if (body) paintNotice(bubble, body, kept, bubbleWords(row.text, row.role, options));
            if (details) setWords(details.children[0], tr('chat.notice.details', 'Details', 'Details', { passive: true }));
        }
        // The record download of a standalone System row and a Skill Review's one control say themselves again in place;
        // the download target, the opened review, its focus and a selection stay.
        for (const link of feed.querySelectorAll('[data-live-line-evidence]')) {
            if (link.dataset.english) setWords(link, tx(link.dataset.english, '', { passive: true }));
        }
        for (const label of feed.querySelectorAll('.skill-review-toggle-label')) {
            const disclosure = label.closest?.('[data-skill-review-disclosure]');
            setWords(label, skillReviewToggleWords(disclosure?.dataset.expanded === '1', { passive: true }));
        }
        for (const full of feed.querySelectorAll('[data-skill-review-full]')) resaySkillReviewDetail(full);
        for (const node of feed.querySelectorAll('.msg-pending[data-pending-code]')) {
            const english = node.dataset.pendingCode === 'chat.pending.not_delivered' ? 'Not delivered — send again' : 'Queued until reconnect';
            setWords(node, tr(node.dataset.pendingCode, english, english, { passive: true }));
        }
    });
    draw.resayNotices = resayNotices;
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
        // The receipt can give the pending node the very same address before history supplies its canonical words
        // and author. The first exact history copy still has to paint them, even on an identical hash.
        const savedPending = Boolean(opts.historyId && node.dataset.pendingRow && opts.historyId === node.dataset.storedHistoryId
            && rowAddressStem(prevAddress) && rowAddressStem(prevAddress) === rowAddressStem(nextAddress));
        const firstHistory = savedPending && !confirmedHistory.has(node);
        if (!isCaption && !sameStemRevised && !isVersion && !firstHistory) return false;
        // Words a later version took never give way to an earlier version a later page or a replay brings back.
        if ((Number(opts.reply?.version_of?.version) || 1) < (Number(node.dataset.captionVersion) || 1)) return false;
        const fromHistory = isHistoryWrite(opts);
        // An original append redelivered after history's stored revision is not another edit.
        if (!fromHistory && !isVersion && opts.reply?.stored_history_id && opts.reply.stored_history_id === node.dataset.historyId) return false;
        if (prevAddress && nextAddress && prevAddress === nextAddress && !firstHistory) {
            if (fromHistory && !isStaleHistoryWrite(node, opts)) recordRevision(node, opts, false);
            return false;
        }
        if (fromHistory && isStaleHistoryWrite(node, opts)) return false;
        const body = [...(node.children || [])].find((child) => child.classList?.contains('message')) || node.querySelector?.('.message');
        if (!body) return false;
        const { source, systemType } = meta;
        const attachments = role === 'user' ? attachmentViews(opts.attachments) : [];
        const options = bubbleOptions(opts, markdown, systemType, source, attachments);
        const { rendered, rich: richMarkdown, shown, unparsed, hostRow, noticePhrase } = bubbleWords(text, role, options);
        const changesMarkup = () => (hostText.get(node)?.markup ?? pendingMarkup.get(node) ?? body.innerHTML) !== rendered;
        if (!sameStemRevised && !nextAddress && !changesMarkup() && !hostRow && !hostText.has(node)) return false;

        if (captionKey) node.dataset.captionKey = captionKey;
        stampVersion(node, opts.reply, opts.historyId);
        if (legacyKey) node.dataset.messageKey = legacyKey;
        if (savedPending) {
            confirmedHistory.add(node);
            if (opts.reply.reply_excerpt_disabled) node.dataset.replyExcerptDisabled = '1';
            else delete node.dataset.replyExcerptDisabled;
            if (opts.reply.room_revisions) node.dataset.roomRevisions = JSON.stringify(opts.reply.room_revisions);
            if (firstHistory && role === 'user') replies.syncDerivedQuestion?.(node, opts.reply, { savedPending: true });
        }
        if (!isProgress) {
            replies.stamp?.(node, opts.reply);
            replies.syncDerivedQuotes?.(node);
        }
        recordRevision(node, opts, !fromHistory);
        const paint = () => {
            const rewrite = changesMarkup();
            if (rewrite) { destroyChatMarkdown(node); body.innerHTML = rendered; }
            if (richMarkdown && !hostRow && node.dataset.pendingRow) pendingMarkup.set(node, rendered);
            else pendingMarkup.delete(node);
            body.classList.toggle('ui-rich-content', richMarkdown);
            keepNotice(node, hostRow, noticePhrase, options, body, richMarkdown ? rendered : null, shown);
            writeLeadingText(node.querySelector('.sender'), sender(node, role, isProgress, systemType, meta), retainedRanges());
            if (role === 'user' && typeof opts.reply?.forwarded_from === 'string' && !node.querySelector('.sender-forwarded')) {
                markForwarded(node, opts.reply.forwarded_from);  // a bubble shown before its row could be read
            }
            const authored = ['user', 'assistant'].includes(role) && !isProgress && opts.textPlaceholder !== true && Boolean(shown)
                && !unparsed;
            if (authored) body.dataset.replyBody = '';
            else delete body.dataset.replyBody;
            // The mounted Copy keeps its identity, focus and in-progress gesture; its text follows this paint.
            syncCopy(node, !isProgress && shown);
            if (!isProgress && shown && role === 'assistant' && systemType !== 'relay_entry'
                    && !String(systemType).startsWith('peer_letter') && opts.textPlaceholder !== true) {
                recordAnswerWords(node, String(shown), (close) => chatMedia.holdTransient(node, close));
            }
            if (rewrite && richMarkdown) enhanceMarkdown(node);
            // call_card.js observes `feed` with `{ childList: true }`; keep the same node at the same index.
            if (node.classList?.contains('call-folded') && node.parentNode === feed) {
                feed.insertBefore(node, node.nextSibling ?? node.nextElementSibling);
            }
            replies.refreshSelection?.(node);
            return true;
        };
        const prior = deferredRevision.get(node);
        if (prior) for (const stop of prior.deferred) stop();
        if (savedPending && changesMarkup()) {
            // With the old words still selected, they cannot name a passage in the newly addressed row.
            delete body.dataset.replyBody;
            replies.refreshSelection?.(node);
            const state = prior || { deferred: new Set(), retainedRanges };
            writeUnselected(node, state, onDomWrite, paint);
            if (!prior && state.deferred.size) {
                deferredRevision.set(node, state);
                chatMedia.own(() => { for (const stop of state.deferred) stop(); }, node);
            }
        } else paint();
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
        const canRefreshAccess = answersOwnerFiles(text, role, isProgress, meta.systemType) && !isStaleHistoryWrite(node, opts);
        const revised = draw.revise(node, text, role, { markdown, isProgress, meta, legacyKey, opts });
        const adopted = adopt && adoptsRetainedCopy(node, opts) && replies.adopt(opts.reply, node);
        const quoted = replies.syncDerivedQuestion(node, opts.reply, { authoritative: true });
        const origin = syncSavedProjectContext(node, opts.originProjected, opts.originId);
        // A completion copy drawn before its answer's row was known (a legacy copy has no delivery id) learns it here.
        const named = openAnswerAt(node, opts.projectRowAddress);
        // A row that says what its model received of the owner's files says it again; one that is silent leaves it.
        const access = canRefreshAccess && Boolean(opts.reply) && 'attachment_access' in opts.reply
            && paintAttachmentAccess(node, opts.reply.attachment_access);
        return revised || adopted || quoted || origin || named || access;
    };
    return draw;
}
