import { escapeHtmlAttr, escapeHtmlText as escapeHtml, formatMsgTime as messageTime } from './utils.js';
import { tr, fmt, tx } from './i18n.js';
import { hostRowDisplayText } from './host_notice_text.js';
import { AWAY_ICON, SHELL_ICONS, fileIcon, fluentIcon } from './page_icons.js';
import { disposeNotices, showToast } from './toast.js';
import { copyTextToClipboard, downloadBlobViaHostBridge, downloadViaHostBridge, normalizeTone, openViaHostBridge, openWithNotice, saySaved, shellBridgeApi } from './ui_helpers.js';
import { MAX_LINK_ACTIONS } from './api_types.js';
import { apiFetch, taskArtifactDownloadUrl } from './api_client.js';
import { bindMenu } from './ui_interactions.js';
import { bindDialogLayer } from './layers.js';
import { historyNodeIsHeld, stampHistoryNode } from './chat_history_replay.js';
import { createMediaRows, mediaAddress, mediaPending, stampMediaFacts } from './chat_media_rows.js';
import { buildAttachmentBlock } from './chat_attachments.js';
import { createDocumentReader, documentReaderKind } from './document_reader.js';
import { cardPublicationWords, createChatCards } from './chat_cards.js';
import { recordCardSource } from './message_actions.js';
import { artifactNameText } from './result_files.js';
import { takeFileDrops } from './window_file_drop.js';
import { authorOf, DEFAULT_AUTHOR } from './chat_reply_quote.js';
import { writeLeadingText, writeTextInPlace } from './selection_lifecycle.js';
import { mcpServerPath, mcpServerPlace } from './mcp_recovery.js';

// Player controls draw the set's Regular action glyphs; each button's aria-label names its
// current action and is rewritten with the icon whenever the state flips.
const MEDIA_ICONS = Object.fromEntries(Object.entries({
    play: 'play', pause: 'pause', volume: 'speaker-2', muted: 'speaker-mute', fullscreen: 'full-screen-maximize',
    // Repeat plays this clip once more from its start (requestPlay(true)): the one turn back, never a looping mark.
    repeat: 'arrow-clockwise', download: 'arrow-download',
}).map(([action, name]) => [action, fluentIcon(name, 16, 'regular')]));
// A file card's "more" mark and the photo's actions: the shell's More at their size.
const MORE_MARK = fluentIcon('more-horizontal', 16, 'regular');

const MIME_RE = /^[A-Za-z0-9!#$&^_.+-]+\/[A-Za-z0-9!#$&^_.+-]+$/;
const BASE64_RE = /^[A-Za-z0-9+/=\s]+$/;
const FILE_URL_RE = /^\/api\/files\/download\?/;
const SPEEDS = [1, 1.5, 2, 0.5];
const ownsNode = (root, node) => node === root || root?.contains?.(node);
function hasMediaPayload(node) {
    const file = node.querySelector('.chat-file-card');
    return Boolean(file ? !file.disabled : node.querySelector('.chat-media-player') || node.querySelector('.chat-photo'));
}
function isPlaying(node) {
    const media = node.querySelector('video, audio');
    return media?.paused === false && !media.ended && !media.error;
}

function cleanMime(value, fallback) {
    const mime = String(value || '');
    return MIME_RE.test(mime) ? mime : fallback;
}

function cleanBase64(value) {
    const raw = String(value || '');
    return raw && BASE64_RE.test(raw) ? raw.replace(/\s+/g, '') : '';
}

function base64Bytes(value) {
    if (!value) return 0;
    const padding = value.endsWith('==') ? 2 : value.endsWith('=') ? 1 : 0;
    return Math.max(0, Math.floor(value.length * 3 / 4) - padding);
}

function humanSize(value) {
    if (value === null || value === undefined || value === '') return '';
    const bytes = Number(value);
    if (!Number.isFinite(bytes) || bytes < 0) return '';
    if (bytes < 1024) return `${bytes} B`;
    const units = ['KB', 'MB', 'GB'];
    let size = bytes;
    let unit = -1;
    do {
        size /= 1024;
        unit += 1;
    } while (size >= 1024 && unit < units.length - 1);
    return `${size >= 10 ? size.toFixed(0) : size.toFixed(1)} ${units[unit]}`;
}

function fileExtension(filename) {  // a raw POSIX name byte is no type: it reads as a plain file
    const match = String(filename || '').match(/\.([^.\s\uD800-\uDFFF]+)$/u);
    return match ? match[1].slice(0, 10).toUpperCase() : 'FILE';
}

// A card the reader opens names what it does: Read a document, View an image.
function readLabelHtml(kind) {
    return `<span class="chat-file-more is-read">${escapeHtml(kind === 'image' ? tr('media.view', 'View') : tr('media.read', 'Read'))}</span>`;
}

function formatDuration(seconds) {
    const total = Number.isFinite(Number(seconds)) ? Math.max(0, Math.floor(Number(seconds))) : 0;
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    return hours
        ? `${hours}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
        : `${minutes}:${String(secs).padStart(2, '0')}`;
}

// Toast dedupe for task incident frames (moved from chat.js, byte-ratchet
// extraction; the module-level set is deliberately shared across chat
// instances so a Main and a Project panel never double-toast one incident).
const shownIncidentToastKeys = new Set();

export function showTaskIncidentToast(msg) {
    const incident = String(msg?.task_incident || '').trim();
    if (!incident) return null;
    const key = String(msg?.toast_once || `${msg?.task_id || ''}:${incident}`).trim();
    if (!key || shownIncidentToastKeys.has(key)) return null;
    shownIncidentToastKeys.add(key);
    if (shownIncidentToastKeys.size > 500) {
        const oldest = shownIncidentToastKeys.values().next().value;
        shownIncidentToastKeys.delete(oldest);
    }
    // The incident's valence rides the frame (#628): a recovery is good news,
    // a wait is a warning, an exhaustion or a cancellation fault is the alarm.
    // No tone on the frame (older producers, cancellation_fault) keeps the
    // alarm tone; the text is never parsed for it.
    const text = String(msg?.content || msg?.text || incident);
    // The words are projected here: a constant template's translation, else the host's sentence with its task and
    // countdown filled in. Both are the toast's final words; the overlay must not queue them for the generator.
    return showToast(hostRowDisplayText({ ...msg, text }), normalizeTone(msg?.toast_tone || 'error', 'error'), { haptic: false, translate: false });
}

// Best-effort teardown of temporary uploads after a failed send; lives with
// the attachment/media domain so chat.js stays within its byte ratchet.
export async function cleanupUploadedAttachments(uploaded) {
    const filenames = uploaded
        .map((item) => item.filename)
        .filter(Boolean);
    if (!filenames.length) return;
    const results = await Promise.allSettled(filenames.map(async (filename) => {
        const resp = await apiFetch('/api/chat/upload', {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename }),
        });
        if (!resp.ok) throw new Error(`DELETE ${filename} failed with HTTP ${resp.status}`);
    }));
    const failed = results.filter((result) => result.status === 'rejected');
    if (failed.length) {
        console.warn('Failed to clean up uploaded chat attachments after send failure', failed);
    }
}

/** A delivered file's name for type detection, display/search, and the existing download suggestion.
 *  Display quotes bytes and literal backslashes like the Files row. */
export function fileNames(msg) {
    const full = String(msg?.filename || 'file').replace(/[\r\n]+/g, ' ');
    const shown = artifactNameText(full).slice(0, 200);
    return { full, shown, download: /[\uD800-\uDFFF]/u.test(full) ? shown : full.slice(0, 200) };
}

/** A delivered links row's `.message`: its title and a button per safe address (an address itself is never
 *  shown), or '' when no button can be drawn. Its bubble (below) and the room's search (chat_search_words.js) read it. */
export function linksMessageHtml(msg) {
    const actions = Array.isArray(msg?.actions) ? msg.actions : [];
    const rows = actions.map((item) => {
        const url = safeHttpUrl(item?.url);
        const label = String(item?.label || '').trim().slice(0, 120);
        const place = signInPlace(item?.place);  // a place inside Ouroboros: the skill's sign-in, never an address
        if (label && !url && place) return `<a class="chat-link-button" href="#skills" data-sign-in-place="${escapeHtmlAttr(place.skill)}" data-sign-in-service="${escapeHtmlAttr(place.service)}">${escapeHtml(label)}</a>`;
        const server = mcpServerPlace(item?.place);  // an MCP server's page: its state and its first step
        if (label && !url && server) return `<a class="chat-link-button" href="#skills" data-mcp-server-place="${escapeHtmlAttr(server)}">${escapeHtml(label)}</a>`;
        return url && label
            ? `<a class="chat-link-button" href="${escapeHtmlAttr(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}<span aria-hidden="true">${AWAY_ICON}</span></a>`
            : '';
    }).filter(Boolean).slice(0, MAX_LINK_ACTIONS);
    if (!rows.length) return '';
    const title = String(msg.title || '').trim();
    return `<div class="message chat-links-message">
            ${title ? `<div class="chat-links-title">${escapeHtml(title)}</div>` : ''}
            <div class="chat-links-list">${rows.join('')}</div>
        </div>`;
}

/** `{skill, service}` of a `skill-sign-in/<skill>/<service>` place (ouroboros/link_actions.py: a canonical skill name, a
 *  declared service id), else null. */
export function signInPlace(place) {
    const found = /^skill-sign-in\/([\p{L}\p{N}_.-]{1,64})\/([a-z0-9_]{1,40})$/u.exec(String(place || ''));
    return found && !/^[._]|[._]$/.test(found[1]) ? { skill: found[1], service: found[2] } : null;
}

export function safeHttpUrl(value) {
    // safeExternalHrefAttr returns escaped markup; chat needs a raw URL before its own attribute escaping.
    const raw = String(value || '').trim();
    if (!/^https?:\/\//i.test(raw)) return '';
    try {
        const parsed = new URL(raw);
        return (parsed.protocol === 'http:' || parsed.protocol === 'https:') && parsed.host
            ? parsed.href
            : '';
    } catch {
        return '';
    }
}

/** A place's label as an attribution reads it: one stored before its connector stopped doubling its word reads once
 *  ("Telegram · Telegram · …"). The contact's voice line (below) and a work card's origin (task_origin.js) share it. */
export const placeLabelOnce = (label) => String(label || '').split(' · ').filter((part, i, all) => part !== all[i - 1]).join(' · ');

// Text and media show the same clock. Keep the instant this footer represents, independent of a row's sort anchor.
export function messageTimeHtml(ts, format = messageTime) {
    const time = format(ts);
    return time ? `<div class="msg-time" data-message-time="${escapeHtmlAttr(String(new Date(ts).getTime()))}" title="${escapeHtmlAttr(time.full)}">${escapeHtml(time.short)}</div>` : '';
}

export function resayMessageTimes(feed) {
    for (const node of feed.querySelectorAll('.msg-time[data-message-time]')) {
        const words = [...node.childNodes].find(child => child.nodeType === 3);
        if (!words) continue;  // A terminal Project row's dedicated spans have their own time renderer.
        const time = messageTime(new Date(Number(node.dataset.messageTime)));
        if (!time) continue;
        if (words.data !== time.short) words.data = time.short;
        if (node.title !== time.full) node.title = time.full;
    }
}

// Host-held source attribution belongs to the voice line, never the author's words.
export function decorateContactSource(bubble, contact) {
    const sender = bubble.querySelector('.sender');
    if (!sender || !contact?.task_id || !contact.binding_id || !contact.source_event_id) return;
    const href = safeHttpUrl(contact.url);
    const source = document.createElement(href ? 'a' : 'span');
    source.dataset.contactSource = contact.task_id;
    if (!contact.label) source.dataset.contactDefault = '';
    source.textContent = contact.label ? placeLabelOnce(contact.label) : tx('Connected place');
    source.title = fmt('Source work: {task_id}', { task_id: contact.task_id });
    if (href) {
        source.className = 'md-link';
        source.href = href;
        source.target = '_blank';
        source.rel = 'noopener noreferrer';
    }
    const separator = document.createElement('span');
    separator.textContent = ' · ';
    sender.append(separator, source);
}

const photoAlt = () => tr('media.photo_attachment', 'Photo attachment');
const groupWords = kind => kind === 'photos' ? tr('media.multiple_images', 'Multiple images') : tr('media.multiple_files', 'Multiple files');
function paintCopyWords(button) {
    const outcome = button.dataset.copyOutcome;
    const known = outcome === 'copied' ? tr('media.message_copied', 'Message copied')
        : outcome === 'failed' ? tr('media.copy_failed', 'Copy failed') : null;
    button.title = known ?? tr('code.copy', 'Copy');
    button.setAttribute('aria-label', known ?? tr('media.copy_message', 'Copy message'));
}

/** The mounted row's chrome follows the dictionary; author names, media bytes and button identity stay put. */
export function resayMediaChrome(feed, retained) {
    for (const node of feed.querySelectorAll('[data-media-author-default]')) {
        writeLeadingText(node, authorOf(node.dataset.mediaAuthorDefault), retained);
    }
    for (const node of feed.querySelectorAll('[data-contact-source]')) {
        if (node.dataset.contactDefault !== undefined) writeTextInPlace(node, tx('Connected place'), retained);
        node.title = fmt('Source work: {task_id}', { task_id: node.dataset.contactSource });
    }
    for (const node of feed.querySelectorAll('[data-default-photo-alt]')) node.alt = photoAlt();
    for (const node of feed.querySelectorAll('[data-media-group-title]')) {
        writeTextInPlace(node, groupWords(node.dataset.mediaGroupTitle), retained);
    }
    for (const node of feed.querySelectorAll('.chat-message-copy')) paintCopyWords(node);
}

export function bindComposerFileTargets({ page, inputArea, input, hint, isMain, stagePendingFiles }) {
    // The two implicit routes a file takes into the composer beside
    // "+" → Attach file: an image pasted into the textarea, and a file dragged
    // from the desktop and let go anywhere in the window while the room is on
    // screen (window_file_drop.js: who receives, what lights). Both end in the
    // caller's local stager, so nothing uploads before Send; the returned
    // disposer withdraws the room from the window's drags with the composer.
    input.addEventListener('paste', (e) => {
        const items = e.clipboardData && e.clipboardData.items;
        if (!items) return;
        const pastedImages = [];
        for (let i = 0; i < items.length; i += 1) {
            const item = items[i];
            if (item && item.kind === 'file' && typeof item.type === 'string' && item.type.startsWith('image/')) {
                const blob = item.getAsFile();
                if (!blob) continue;
                const ext = (item.type.split('/')[1] || 'png').split(';')[0].trim() || 'png';
                const ts = Date.now() + i;
                pastedImages.push(new File([blob], `clipboard-${ts}.${ext}`, { type: blob.type }));  // getAsFile gives a File
            }
        }
        if (!pastedImages.length) return;
        e.preventDefault();
        stagePendingFiles(pastedImages);
    });

    return takeFileDrops({ page, inputArea, hint, main: isMain, stage: stagePendingFiles });
}

export function createChatMedia({
    durableChatMediaUrl,
    formatMsgTime,
    insertMessageNode,
    senderLabel,
    stampNodeTimestamp,
    onDomWrite = (mutate) => mutate(),
    // The room's retirement path and the same receipt lookup its other row families use.
    removeMessageNode = null,
    knownReceipt = () => null,
    retainedRanges,
    afterRelease,
    reconcileMedia,
    replies = null,
    composer = () => null,
}) {
    const disposers = new Set();
    const resourceOwners = new Map();
    const timers = new Set();
    const timerOwners = new Map();
    const objectUrls = new Set();
    const groupingWrappers = new Set();
    const playerRegistry = new Set();
    const photoGroups = new Map();
    const fileGroups = new Map();
    const photoMenus = new Map(); // exact opener tile -> portalled menu binding, only while open
    let fileDialog = null;
    let dialogOpening = null;  // {file, leave} of the file dialog as it stands; every opening is its own
    let dialogOwner = null;  // the card's item (buildGallery may move it to an earlier group): releasing it or its holder closes the dialog
    // An overlay a row's action opened over the room (Share's sheet): it closes with the room's reader (closeTransient),
    // with its row (release) and with the room (reset, destroy).
    const transients = new Map();  // close -> its row
    let destroyed = false;
    let releaseQueued = false;
    function surfaceReleased() {
        if (!afterRelease || releaseQueued || destroyed) return;
        releaseQueued = true;
        queueMicrotask(() => {
            releaseQueued = false;
            // View transfers from a photo menu to the reader in the same click. Retry only after focus and custody settle.
            if (!destroyed) afterRelease();
        });
    }
    // Copy and Share describe the current card; Reply keeps its publication and exact address (chat_cards.js).
    // Share's sheet belongs to this room. Card reads keep the room's visit (`wireDeliveries`).
    let cardVisit = null;
    const cards = createChatCards({ frameNode: bubbleFrameNode, composer, onDomWrite, visit: () => cardVisit?.(),
        decorate(bubble, msg, text, describe) {
            attachCopyControl(bubble, () => bubble.dataset.rowWords ?? text);  // a replaced card's words are its new ones
            if (describe) recordCardSource(bubble, describe, (close) => holdTransient(bubble, close));
            replies?.decorate(bubble, msg);
        } });

    // A disposer owned like a listener (a late answer's end too): its owner's release, reset or destroy runs it.
    function own(dispose, owner) { disposers.add(dispose); resourceOwners.set(dispose, owner); return dispose; }

    function listen(target, type, handler, options, owner = target) {
        if (!target) return () => {};
        target.addEventListener(type, handler, options);
        return own(() => target.removeEventListener(type, handler, options), owner);
    }

    function later(handler, delay, owner = null) {
        const timer = setTimeout(() => {
            timers.delete(timer);
            timerOwners.delete(timer);
            if (owner && !owner.isConnected) return;
            handler();
        }, delay);
        timers.add(timer);
        if (owner) timerOwners.set(timer, owner);
        return timer;
    }

    function messageAuthor(msg, fallback = 'assistant') {
        const role = Object.hasOwn(DEFAULT_AUTHOR, msg.role) ? msg.role : fallback;
        const supplied = msg.sender_label || msg.quiz?.sender_label || (msg.reply_author_default !== true && msg.reply_author_label);
        if (supplied) return { label: supplied };
        const label = msg.reply_author_default === true ? DEFAULT_AUTHOR[role]
            : senderLabel(role, false, '', { source: msg.source || '' });
        return { label, defaultRole: label === DEFAULT_AUTHOR[role] ? role : '' };
    }

    const remove = removeMessageNode || ((node) => { if (!retireTile(node)) { release(node); node.remove(); } });
    const mediaRows = createMediaRows({ apply: addressRow, retire, knownReceipt, retainedRanges, holdsOverlay, hasPayload: hasMediaPayload, isPlaying });
    // What a quote of this tile or caption names as its source: the row's own author and time.
    function stampSource(node, msg) {
        const { label, defaultRole } = messageAuthor(msg);
        node.dataset.sourceTs = String(msg.ts || '');
        node.dataset.sourceAuthor = label;
        if (defaultRole) node.dataset.sourceAuthorDefault = '1';
        else delete node.dataset.sourceAuthorDefault;
    }

    function bubbleFrame(msg, bodyHtml) {
        const role = msg.role === 'user' ? 'user' : 'assistant';
        const bubble = document.createElement('div');
        bubble.className = `chat-bubble ${role}`;
        const rawTs = msg.ts || new Date().toISOString();
        const timeHtml = messageTimeHtml(rawTs, formatMsgTime);
        const { label, defaultRole } = messageAuthor(msg, role);
        bubble.innerHTML = `
            <div class="sender">${escapeHtml(defaultRole ? authorOf(defaultRole) : label)}</div>
            ${bodyHtml}
            ${timeHtml}
        `;
        if (defaultRole) bubble.querySelector('.sender').dataset.mediaAuthorDefault = defaultRole;
        decorateContactSource(bubble, msg.presence_contact || msg.quiz?.presence_contact);
        stampNodeTimestamp(bubble, rawTs);
        // The row's address makes a delivered photo, file, link card or question a reply target (CONTRACTS K6); a live
        // frame not saved yet carries only its pending name, which its save's receipt replaces (confirmRow).
        if (msg.row_address) bubble.dataset.rowAddress = String(msg.row_address);
        else if (mediaPending(msg)) bubble.dataset.pendingRow = mediaPending(msg);
        if (msg.history_id) bubble.dataset.historyId = msg.history_id;
        if (msg.history_position) {
            bubble.dataset.historySource = msg.history_position.source;
            bubble.dataset.historyOffset = String(msg.history_position.offset);
        }
        return bubble;
    }

    // A Main question's Project reference joins `Ouroboros` on the voice line (DESIGN "Quiz card").
    function bubbleFrameNode(msg, node, { voice = [] } = {}) {
        const bubble = bubbleFrame(msg, '');
        // The frame's own sender and time, read before the node joins them.
        const sender = bubble.querySelector('.sender');
        const time = bubble.querySelector('.msg-time');
        if (time) time.before(node); else bubble.append(node);
        if (voice.length) {
            const wrap = document.createElement('div');
            wrap.className = 'chat-bubble-voice';
            if (sender) { sender.before(wrap); wrap.append(sender); } else bubble.append(wrap);
            wrap.append(...voice);
        }
        return bubble;
    }

    function mediaSource(msg, type, mime) {
        const value = type === 'photo' ? msg.image_base64 : msg.video_base64;
        const base64 = cleanBase64(value);
        const durable = durableChatMediaUrl(msg.download_url);
        return base64 ? `data:${mime};base64,${base64}` : durable;
    }

    // Compat address for the same media bytes: packaged desktop launchers gate
    // their file bridge to a URL allowlist that predates the task-artifact
    // route, so the bridge is handed this form when the server offered one.
    // The browser keeps the canonical URL — this is an extra address, not a
    // replacement, and it is validated exactly like the document form.
    function compatMediaUrl(value) {
        const raw = String(value || '');
        return FILE_URL_RE.test(raw) ? raw : '';
    }

    // Bridge-facing view of one delivered media item. `durable` is the
    // canonical same-origin URL used for fetches; `bridge` is what a host-bridge
    // call should be given.
    function mediaSourceRef(msg, source) {
        // The displayed source may be a data: URI (live delivery) while the
        // frame still carries durable addresses; the bridge can only be handed
        // a URL, so those addresses are read from the frame, not the display.
        const isData = source.startsWith('data:');
        const canonical = isData ? durableChatMediaUrl(msg?.download_url) : source;
        return {
            base64: isData ? source.split(',')[1] || '' : '',
            durable: canonical,
            bridge: canonical ? (compatMediaUrl(msg?.download_url_compat) || canonical) : '',
        };
    }

    function fileSource(msg, mime) {
        const base64 = cleanBase64(msg.file_base64);
        const raw = String(msg.download_url || '');
        let canonical = '';
        try {
            const url = new URL(raw, 'https://artifact.invalid');
            canonical = taskArtifactDownloadUrl(msg.task_id, decodeURIComponent(url.pathname.split('/').at(-1)),
                url.searchParams.get('relpath') || '');
        } catch {}
        const durable = raw && (raw === canonical || FILE_URL_RE.test(raw)) ? raw : '';
        return {
            base64,
            durable,
            // The reader takes only the delivered copy: inline bytes or the immutable artifact route.
            reader: base64 ? { base64 } : durable && durable === canonical ? { url: durable } : null,
            bridge: compatMediaUrl(msg?.download_url_compat) || durable,
            src: base64 ? `data:${mime};base64,${base64}` : durable,
        };
    }

    async function sourceBlob(source, mime) {
        if (source.base64) {
            const bytes = Uint8Array.from(atob(source.base64), (char) => char.charCodeAt(0));
            return new Blob([bytes], { type: mime });
        }
        if (!source.durable) throw new Error(tx('File data is unavailable'));
        const response = await apiFetch(source.durable);
        if (!response.ok) throw new Error(tx(`Download failed (${response.status})`));
        return response.blob();
    }

    function downloadBlob(blob, filename, notify) {
        const blobUrl = URL.createObjectURL(blob);
        objectUrls.add(blobUrl);
        const anchor = document.createElement('a');
        Object.assign(anchor, { href: blobUrl, download: filename, rel: 'noopener' });
        document.body.appendChild(anchor);
        openWithNotice(notify, () => anchor.click());
        anchor.remove();
        later(() => {
            URL.revokeObjectURL(blobUrl);
            objectUrls.delete(blobUrl);
        }, 1000);
    }

    async function downloadSource(source, filename, mime, notify = showToast) {
        if (source.durable) {
            saySaved(await downloadViaHostBridge(source.bridge || source.durable, filename,
                { browserUrl: source.durable, streaming: true, toast: notify }), filename, notify);
            return true;
        }
        const blob = await sourceBlob(source, mime);
        if (!shellBridgeApi(window)) {
            downloadBlob(blob, filename, notify);
            return true;
        }
        // The desktop bytes owner answers only when the save settled. A refusal stays with the opening that asked;
        // the browser keeps its own anchor download above.
        try {
            const result = await downloadBlobViaHostBridge(blob, filename);
            // The bytes owner has no save method: an error of this opening, hosted by its dialog (dialogNotice) so it
            // is read and dismissed where asked, not a page notice held behind the inert dialog. Nothing saved or retried.
            if (result.unavailable) { notify(result.error, 'error'); return false; }
            if (!result.ok) throw new Error(result.error || 'save failed');
            notify(fmt('Saved to Downloads: {name}', { name: result.filename }), 'ok');
            return true;
        } catch (error) {
            notify(fmt('Could not save file: {reason}', { reason: error?.message || error }), 'error');
            return false;
        }
    }

    // A photo's Open, its menu's and the reader's: a durable photo rides the host-bridge helper
    // with BOTH addresses (bridge form for the launcher gate, canonical for browsers); a data:
    // display keeps window.open, whose shell interceptor saves the bytes and answers through `notify`.
    async function openImage(sourceRef, display, filename, notify = showToast) {
        if (!sourceRef.durable) {
            openWithNotice(notify, () => window.open(display, '_blank', 'noopener'));
            return true;
        }
        try {
            await openViaHostBridge(sourceRef.bridge || sourceRef.durable, filename, { browserUrl: sourceRef.durable, toast: notify });
            return true;
        } catch (error) {
            notify(fmt('Could not open image: {reason}', { reason: error?.message || error }), 'error');
            return false;
        }
    }

    // A photo's Copy, its menu's and the reader's: the image itself on the clipboard.
    async function copyImage(sourceRef, mime, notify = showToast) {
        try {
            if (!navigator.clipboard?.write || typeof ClipboardItem !== 'function') {
                throw new Error(tx('copying images is not available here. Use Open in new tab or Download.'));
            }
            const blob = await sourceBlob(sourceRef, mime);
            await navigator.clipboard.write([new ClipboardItem({ [blob.type || mime]: blob })]);
            notify('Image copied.', 'ok');
            return true;
        } catch (error) {
            notify(fmt('Could not copy image: {reason}', { reason: error?.message || error }), 'error');
            return false;
        }
    }

    // The card's Open and Download, shared by the file dialog and the document reader; a photo
    // (`display`) keeps its own Open, and an image in the reader the photo's Copy. Each answers through `notify`, the
    // desktop shell's copy-link handoff too: the page's notice by default, the asking modal's own (it makes the page
    // behind it inert).
    const fileActions = {
        async open(file, notify = showToast) {
            if (file.display) return openImage(file.source, file.display, file.filename, notify);
            try {
                await openViaHostBridge(file.source.bridge || file.source.durable, file.downloadName || file.filename,
                    { browserUrl: file.source.durable, toast: notify });
                return true;
            } catch (error) {
                notify(fmt('Could not open file: {reason}', { reason: error?.message || error }), 'error');
                return false;
            }
        },
        async download(file, notify = showToast) {
            try {
                return await downloadSource(file.source, file.downloadName || file.filename, file.mime, notify);
            } catch (error) {
                notify(fmt('Could not download file: {reason}', { reason: error?.message || error }), 'error');
                return false;
            }
        },
        copy: (file, notify) => copyImage(file.source, file.mime, notify),
    };
    const reader = createDocumentReader({ actions: fileActions, formatSize: humanSize, onRelease: surfaceReleased });

    // The reader over the chat for a card or photo tile; it is the one transient, so a file dialog closes first.
    function openReader(file, owner, trigger, event) {
        closeFileDialog();
        return reader.open(file, { owner, returnFocus: trigger, pointer: event?.detail > 0 });
    }

    function ensureFileDialog() {
        if (fileDialog) return fileDialog;
        fileDialog = document.createElement('dialog');
        fileDialog.className = 'chat-file-dialog';
        fileDialog.innerHTML = `
            <form method="dialog" class="chat-file-dialog-panel">
                <div class="chat-file-dialog-title" data-i18n-authored></div>
                <div class="chat-file-dialog-actions">
                    <button type="button" class="btn btn-default" data-file-action="open">Open</button>
                    <button type="button" class="btn btn-default" data-file-action="download">Download</button>
                </div>
                <button type="button" class="btn btn-default btn-glyph chat-file-dialog-close" data-file-action="close" aria-label="Close" title="Close">${SHELL_ICONS.close}</button>
            </form>`;
        listen(fileDialog.querySelector('[data-file-action="close"]'), 'click', closeFileDialog);
        listen(fileDialog, 'cancel', closeFileDialog);
        // A native close (the engine's own) is the same teardown. A queued close of a reopened dialog is stale.
        listen(fileDialog, 'close', () => { if (!fileDialog.open) closeFileDialog(); });
        // A success closes the dialog it was asked in, never a later opening (of the same file either).
        listen(fileDialog.querySelector('[data-file-action="open"]'), 'click', async () => {
            const opening = dialogOpening;
            if (opening?.file.source.durable && await fileActions.open(opening.file, dialogNotice(opening))
                && dialogOpening === opening) closeFileDialog();
        });
        listen(fileDialog.querySelector('[data-file-action="download"]'), 'click', async () => {
            const opening = dialogOpening;
            if (opening && await fileActions.download(opening.file, dialogNotice(opening))
                && dialogOpening === opening) closeFileDialog();
        });
        return fileDialog;
    }

    // A failure keeps the dialog open, so its notice is the dialog's own and leaves with it. A success closes the dialog, and an
    // answer that outlives its opening (a native close is heard only by its queued event) has none: both are the page's.
    function dialogNotice(opening) {
        return (message, tone, options = {}) => showToast(message, tone,
            { ...options, ...(tone === 'error' && dialogOpening === opening && fileDialog.open ? { host: fileDialog } : {}) });
    }

    // Every notice the dialog hosts belongs to its current opening and leaves with it.
    function endOpening() {
        disposeNotices(fileDialog);
        dialogOpening?.leave();
        dialogOpening = null;
    }

    function closeFileDialog() {
        endOpening();
        const hadOwner = dialogOwner !== null;
        dialogOwner = null;
        if (!fileDialog) return;
        if (typeof fileDialog.close === 'function') fileDialog.close();
        else fileDialog.removeAttribute('open');
        if (hadOwner) surfaceReleased();
    }

    function openFileDialog(file, owner = null) {
        reader.close({ restoreFocus: false });
        const dialog = ensureFileDialog();
        endOpening();  // a native close may still owe its event: nothing of that opening stays
        if (dialogOwner && dialogOwner !== owner) surfaceReleased();
        dialogOwner = owner;
        dialog.querySelector('.chat-file-dialog-title').textContent = file.filename;
        dialog.querySelector('[data-file-action="open"]').hidden = !file.source.durable;
        if (!dialog.open) document.body.appendChild(dialog);  // each opening mounts last, over what the page already shows (layers.js)
        owner?.querySelector('.chat-file-card')?.focus({ preventScroll: true });  // a close returns here; WebKit focuses no pressed button
        if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', '');
        dialogOpening = { file, leave: bindDialogLayer(dialog, closeFileDialog) };
    }

    function wirePlayer(root, media, { audio = false, source, filename, mime, fullscreenTarget = root }) {
        if (!root || !media) return;
        const play = root.querySelector('[data-media-action="play"]');
        const progress = root.querySelector('.chat-media-progress');
        const time = root.querySelector('.chat-media-time');
        const speed = root.querySelector('[data-media-action="speed"]');
        const rates = root.querySelector('.chat-media-rate-menu');
        const repeat = root.querySelector('[data-media-action="repeat"]');
        const mute = root.querySelector('[data-media-action="mute"]');
        const fullscreen = root.querySelector('[data-media-action="fullscreen"]');
        const update = () => {
            const duration = Number.isFinite(media.duration) ? media.duration : 0;
            const current = Number.isFinite(media.currentTime) ? media.currentTime : 0;
            const ratio = duration > 0 ? Math.min(100, current / duration * 100) : 0;
            progress.value = String(ratio);
            progress.style?.setProperty?.('--media-progress', `${ratio}%`);
            time.textContent = `${formatDuration(current)} / ${formatDuration(duration)}`;
        };
        const syncPlay = () => {
            play.innerHTML = media.paused ? MEDIA_ICONS.play : MEDIA_ICONS.pause;
            play.setAttribute('aria-label', media.paused ? tr('media.play', 'Play') : tr('media.pause', 'Pause'));
        };
        let playIntent = 0;
        const isCurrentPlay = (intent) => intent === playIntent && playerRegistry.has(media);
        const requestPlay = async (restart = false) => {
            const intent = ++playIntent;
            try {
                if (media.error) {
                    const position = restart ? 0 : media.currentTime;
                    const rate = media.playbackRate;
                    // A failed resource stays failed until explicitly reloaded. Keep
                    // load and play in this user gesture, never in an error retry loop.
                    media.load();
                    media.playbackRate = rate;
                    if (Number.isFinite(position) && position > 0) media.currentTime = position;
                }
                if (restart) media.currentTime = 0;
                await media.play();
                if (isCurrentPlay(intent)) syncPlay();
            } catch (error) {
                if (isCurrentPlay(intent)) {
                    // WebKit can leave a rejected play unpaused; restore the
                    // control without initiating another attempt.
                    if (media.error) media.pause();
                    syncPlay();
                    showToast(fmt('Could not play media: {reason}', { reason: error?.message || error }), 'error');
                }
            }
        };
        const toggle = () => {
            if (media.paused || media.error) return requestPlay();
            playIntent += 1;
            media.pause();
            syncPlay();
        };
        listen(play, 'click', toggle);
        if (!audio) listen(media, 'click', toggle);
        listen(media, 'play', syncPlay);
        listen(media, 'pause', syncPlay);
        listen(media, 'timeupdate', update);
        listen(media, 'durationchange', update);
        listen(media, 'loadedmetadata', update);
        listen(progress, 'input', () => {
            if (Number.isFinite(media.duration) && media.duration > 0) {
                media.currentTime = Number(progress.value) / 100 * media.duration;
                update();
            }
        });
        if (speed) listen(speed, 'click', () => {
            const current = Number(media.playbackRate || 1);
            const index = SPEEDS.findIndex((rate) => rate === current);
            const next = SPEEDS[(index + 1) % SPEEDS.length];
            media.playbackRate = next;
            speed.textContent = `×${next}`;
            if (rates) rates.value = String(next);
        });
        if (rates) listen(rates, 'change', () => {
            media.playbackRate = Number(rates.value) || 1;
            speed.textContent = `×${media.playbackRate}`;
        });
        if (repeat) listen(repeat, 'click', () => requestPlay(true));
        if (mute) listen(mute, 'click', () => {
            media.muted = !media.muted;
            mute.innerHTML = media.muted ? MEDIA_ICONS.muted : MEDIA_ICONS.volume;
            mute.setAttribute('aria-label', media.muted ? tr('media.unmute', 'Unmute') : tr('media.mute', 'Mute'));
        });
        if (fullscreen) listen(fullscreen, 'click', async () => {
            try {
                const request = fullscreenTarget.requestFullscreen || fullscreenTarget.webkitRequestFullscreen;
                if (!request) throw new Error(tx('Fullscreen is not supported'));
                await request.call(fullscreenTarget);
            } catch (error) {
                showToast(fmt('Could not enter fullscreen: {reason}', { reason: error?.message || error }), 'error');
            }
        });
        const download = root.querySelector('[data-media-action="download"]');
        if (download) listen(download, 'click', async () => {
            try {
                await downloadSource(source, filename, mime);
            } catch (error) {
                showToast(fmt('Could not download media: {reason}', { reason: error?.message || error }), 'error');
            }
        });
        playerRegistry.add(media);
        update();
        syncPlay();
    }

    function playerHtml({ audio = false, src, title = '' }) {
        const media = audio
            ? `<audio preload="metadata" src="${escapeHtmlAttr(src)}"></audio>`
            : `<video preload="metadata" src="${escapeHtmlAttr(src)}" playsinline></video>`;
        const videoControls = audio ? '' : `
            <button type="button" class="btn btn-default btn-sm" data-media-action="speed" aria-label="${escapeHtmlAttr(tr('media.cycle_speed', 'Cycle playback speed'))}">×1</button>
            <select class="chat-media-rate-menu" aria-label="${escapeHtmlAttr(tr('media.playback_speed', 'Playback speed'))}">
                ${SPEEDS.map((rate) => `<option value="${rate}">×${rate}</option>`).join('')}
            </select>
            <button type="button" class="btn btn-default btn-sm" data-media-action="repeat" aria-label="${escapeHtmlAttr(tr('media.repeat', 'Repeat'))}">${MEDIA_ICONS.repeat}</button>
            <button type="button" class="btn btn-default btn-sm" data-media-action="mute" aria-label="${escapeHtmlAttr(tr('media.mute', 'Mute'))}">${MEDIA_ICONS.volume}</button>
            <button type="button" class="btn btn-default btn-sm" data-media-action="fullscreen" aria-label="${escapeHtmlAttr(tr('media.enter_fullscreen', 'Enter fullscreen'))}">${MEDIA_ICONS.fullscreen}</button>`;
        return `<div class="chat-media-player${audio ? ' is-audio' : ''}">
            ${title ? `<div class="chat-media-title">${escapeHtml(title)}</div>` : ''}
            <div class="chat-media-stage">${media}</div>
            <div class="chat-media-controls">
                <button type="button" class="btn btn-default btn-sm" data-media-action="play" aria-label="${escapeHtmlAttr(tr('media.play', 'Play'))}">${MEDIA_ICONS.play}</button>
                <input class="chat-media-progress" type="range" min="0" max="100" value="0" step="0.1" aria-label="${escapeHtmlAttr(tr('media.progress', 'Media progress'))}">
                <span class="chat-media-time">0:00 / 0:00</span>
                ${videoControls}
                <button type="button" class="btn btn-default btn-sm" data-media-action="download" aria-label="${escapeHtmlAttr(tr('media.download_media', 'Download media'))}">${MEDIA_ICONS.download}</button>
            </div>
        </div>`;
    }

    function photoActionsHtml() {
        return `<details class="chat-photo-actions">
            <summary class="btn btn-float btn-sm" aria-label="${escapeHtmlAttr(tr('media.photo_actions', 'Photo actions'))}" aria-haspopup="menu" aria-expanded="false">${MORE_MARK}</summary>
            <div class="chat-photo-menu ui-popup" role="menu" aria-label="${escapeHtmlAttr(tr('media.photo_actions', 'Photo actions'))}" hidden>
                <button type="button" role="menuitem" data-photo-action="view">${escapeHtml(tr('media.view', 'View'))}</button>
                <button type="button" role="menuitem" data-photo-action="open">${escapeHtml(tr('media.open_in_new_tab', 'Open in new tab'))}</button>
                <button type="button" role="menuitem" data-photo-action="download">${escapeHtml(tr('media.download', 'Download'))}</button>
                <button type="button" role="menuitem" data-photo-action="copy">${escapeHtml(tr('media.copy_to_clipboard', 'Copy to clipboard'))}</button>
            </div>
        </details>`;
    }

    // A photo tile: the image is its own button, which opens it in the reader; `•••` keeps the explicit
    // actions and View, the same opener, for a photo so small that `•••` covers it.
    function photoHtml(src, alt, attrs = '') {
        return `<button type="button" class="chat-photo-open" aria-haspopup="dialog"><img class="chat-photo" src="${escapeHtmlAttr(src)}" alt="${escapeHtmlAttr(alt)}"${attrs}></button>
            ${photoActionsHtml()}`;
    }

    // `item` is the tile itself, not its bubble: buildGallery may move it into an earlier bubble's grid.
    function wirePhotoActions(item, source, sourceRef, filename, mime, { title = '', meta = '' } = {}) {
        const action = (name) => item.querySelector(`[data-photo-action="${name}"]`);
        const details = item.querySelector('.chat-photo-actions');
        const trigger = details.querySelector('summary');
        const menu = details.querySelector('.chat-photo-menu');
        const releaseMenu = () => { if (photoMenus.delete(item)) surfaceReleased(); };
        listen(trigger, 'click', (event) => {
            event.preventDefault();
            const binding = photoMenus.get(item);
            if (binding) return binding.close({ restoreFocus: true });
            document.body.appendChild(menu);
            menu.hidden = false;
            details.open = true;
            trigger.setAttribute('aria-expanded', 'true');
            photoMenus.set(item, bindMenu(menu, { anchor: trigger, onClose: () => {
                menu.hidden = true;
                details.open = false;
                trigger.setAttribute('aria-expanded', 'false');
                details.appendChild(menu);
                releaseMenu();
            } }));
        });
        listen(menu, 'click', (event) => {
            const action = event.target.closest('[data-photo-action]');
            // View hands focus to the reader; revealing a clipped summary here moves the feed.
            if (action) photoMenus.get(item)?.close({ restoreFocus: action.dataset.photoAction !== 'view' });
        }, { capture: true }, item);
        own(() => { photoMenus.get(item)?.destroy(); releaseMenu(); menu.remove(); }, item);

        // The tile and the menu's View show the image in the reader, from the very source it displays;
        // focus goes back to whichever opened it.
        const tile = item.querySelector('.chat-photo-open');
        const file = { kind: 'image', src: source, display: source, source: sourceRef, filename, mime, title, meta, canOpen: true };
        listen(tile, 'click', (event) => openReader(file, item, tile, event), undefined, item);
        listen(action('view'), 'click', (event) => openReader(file, item, trigger, event), undefined, item);
        listen(action('open'), 'click', () => openImage(sourceRef, source, filename), undefined, item);
        listen(action('download'), 'click', async () => {
            try { await downloadSource(sourceRef, filename, mime); }
            catch (error) { showToast(fmt('Could not download image: {reason}', { reason: error?.message || error }), 'error'); }
        }, undefined, item);
        listen(action('copy'), 'click', () => copyImage(sourceRef, mime), undefined, item);
    }

    // A saved row's caption quotes as that row's own words; a stand-in line, a system row's or an unsaved one's does not.
    function captionFacts(msg, caption) {
        if (!String(caption || '').trim() || !msg.row_address?.startsWith('row:') || msg.text_placeholder
            || (msg.role !== 'assistant' && msg.role !== 'user')) return null;
        const { label, defaultRole } = messageAuthor(msg);
        return { rowAddress: msg.row_address, sourceTs: String(msg.ts || ''), sourceAuthor: label,
            ...(defaultRole ? { sourceAuthorDefault: '1' } : {}) };
    }

    function captionMarker(msg, caption) {
        const facts = captionFacts(msg, caption);
        if (!facts) return '';
        return ` data-reply-caption data-row-address="${escapeHtmlAttr(facts.rowAddress)}"`
            + ` data-source-ts="${escapeHtmlAttr(facts.sourceTs)}" data-source-author="${escapeHtmlAttr(facts.sourceAuthor)}"`
            + (facts.sourceAuthorDefault ? ' data-source-author-default="1"' : '');
    }

    function buildMediaBubble(msg, { payloadOnly = false } = {}) {
        if (destroyed) return null;
        const type = msg.msg_type || msg.type;
        if (type !== 'photo' && type !== 'video') return null;
        const fallback = type === 'photo' ? 'image/png' : 'video/mp4';
        const mimePattern = type === 'photo' ? /^image\/[a-z0-9.+-]+$/i : /^video\/[a-z0-9.+-]+$/i;
        const mime = mimePattern.test(String(msg.mime || '')) ? String(msg.mime) : fallback;
        const source = mediaSource(msg, type, mime);
        const caption = String(msg.caption || '');
        const captionBody = caption ? `<div class="message"${captionMarker(msg, caption)}>${escapeHtml(caption)}</div>` : '';
        if (!source) return captionBody && !payloadOnly ? bubbleFrame(msg, captionBody) : null;
        if (type === 'video') {
            const extension = (mime.split('/')[1]?.split('+')[0] || '').slice(0, 10) || 'mp4';
            const sourceRef = mediaSourceRef(msg, source);
            const body = `${captionBody}<div class="message">${playerHtml({ src: source })}</div>`;
            const bubble = bubbleFrame(msg, body);
            const player = bubble.querySelector('.chat-media-player');
            wirePlayer(bubble, bubble.querySelector('video'), {
                source: sourceRef, filename: `video.${extension}`, mime, fullscreenTarget: player,
            });
            return bubble;
        }
        const filename = `image.${mime.split('/')[1]?.split('+')[0] || 'png'}`;
        const body = `<div class="message"><div class="chat-gallery-grid">
            <figure class="chat-gallery-item">
                ${photoHtml(source, photoAlt(), ' data-default-photo-alt')}
                ${caption ? `<figcaption${captionMarker(msg, caption)}>${escapeHtml(caption)}</figcaption>` : ''}
            </figure>
        </div></div>`;
        const bubble = bubbleFrame(msg, body);
        wirePhotoActions(bubble.querySelector('.chat-gallery-item'), source, mediaSourceRef(msg, source), filename, mime,
            { title: caption, meta: fileExtension(filename) });
        return bubble;
    }

    function buildDocumentBubble(msg, { displayName, saveAs, payloadOnly = false } = {}) {
        if (destroyed) return null;
        const mime = cleanMime(msg.mime, 'application/octet-stream');
        const source = fileSource(msg, mime);
        if (payloadOnly && !source.src) return null;
        // The type is read from the whole name; only its display is cut. `msg.filename` stays the retained
        // copy's name — the reader's type and the canonical address; `displayName` is display text and
        // `saveAs` the explicit safe save suggestion, falling back to the name's own download spelling.
        const { full: fullName, shown, download } = fileNames(msg);
        const filename = displayName?.slice(0, 200) ?? shown;
        const saveName = saveAs?.slice(0, 200) ?? download;
        const caption = String(msg.caption || '');
        const explicitSize = msg.size_bytes !== null && msg.size_bytes !== undefined
            && msg.size_bytes !== '' && Number.isFinite(Number(msg.size_bytes));
        const size = explicitSize ? Number(msg.size_bytes)
            : source.base64 ? base64Bytes(source.base64) : null;
        const meta = [fileExtension(fullName), humanSize(size)].filter(Boolean).join(' · ');
        // Only the delivered copy opens in the reader (a raster image too); any other address keeps the file dialog.
        const readable = source.reader ? documentReaderKind(fullName, mime) : '';
        const more = readable ? readLabelHtml(readable) : `<span class="chat-file-more" aria-hidden="true">${MORE_MARK}</span>`;
        let content;
        if (mime.startsWith('audio/') && source.src) {
            content = playerHtml({ audio: true, src: source.src, title: filename });
        } else {
            const preview = mime.startsWith('image/') && source.src
                ? `<img class="chat-file-thumb" src="${escapeHtmlAttr(source.src)}" alt="">`
                : `<span class="chat-file-glyph" aria-hidden="true">${fileIcon(24)}</span>`;
            content = `<button type="button" class="btn btn-default chat-file-card" aria-haspopup="dialog" ${source.src ? '' : 'disabled'}>
                ${preview}
                <span class="chat-file-copy">
                    <span class="chat-file-name">${escapeHtml(filename)}</span>
                    <span class="chat-file-meta">${escapeHtml(meta)}</span>
                </span>
                ${more}
            </button>`;
        }
        const body = `<div class="message"><div class="chat-file-grid">
            <div class="chat-file-item">${content}${caption ? `<div class="chat-file-caption"${captionMarker(msg, caption)}>${escapeHtml(caption)}</div>` : ''}</div>
        </div></div>`;
        const bubble = bubbleFrame(msg, body);
        if (mime.startsWith('audio/') && source.src) {
            wirePlayer(bubble, bubble.querySelector('audio'), {
                audio: true, source, filename: download, mime,
            });
        } else {
            const card = bubble.querySelector('.chat-file-card');
            // The item, not the bubble: a grouped file moves into an earlier bubble's grid.
            const item = bubble.querySelector('.chat-file-item');
            const file = { source, filename, mime, meta, kind: readable, reader: source.reader, src: source.src, size,
                canOpen: Boolean(source.durable), downloadName: saveName };
            if (card && source.src) listen(card, 'click', (event) => (readable
                ? openReader(file, item, card, event)
                : openFileDialog(file, item)));
        }
        return bubble;
    }

    function buildLinksMessage(msg) {
        if (destroyed) return null;
        const body = linksMessageHtml(msg);
        const bubble = body ? bubbleFrame(msg, body) : null;
        // A place opens its page in Extensions: a skill's sign-in, where the owner chooses the account and signs in, or an
        // MCP server's page, with Back to this room. The press itself sends and starts nothing.
        bubble?.querySelectorAll?.('[data-sign-in-place], [data-mcp-server-place]').forEach((link) => link.addEventListener('click', (event) => {
            event.preventDefault();
            const server = link.dataset.mcpServerPlace;
            globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:open-skills', { detail: server ? { path: mcpServerPath(server), opener: link }
                : { skill: link.dataset.signInPlace, service: link.dataset.signInService } }));
        }));
        return bubble;
    }

    function isFeedTailWrapper(wrapper) {
        // Timeline contract (ARCHITECTURE: messages ordered by raw numeric
        // timestamps): media may join an existing gallery only while its
        // wrapper is still the LAST message node of its feed — only typing
        // indicators may trail it. Once any other message lands below the
        // wrapper, appending there would teleport newer media above older
        // messages, so the same key starts a fresh group instead. Works for
        // the mounted live feed and for the rebuild-replay holding fragment
        // (chat_render_batch parents collected nodes in arrival order).
        const parent = wrapper?.parentNode;
        if (!parent) return false;
        const siblings = Array.from(parent.children || []);
        const index = siblings.indexOf(wrapper);
        if (index < 0) return false;
        for (let i = index + 1; i < siblings.length; i += 1) {
            if (!siblings[i]?.classList?.contains?.('typing-bubble')) return false;
        }
        return true;
    }

    function buildGallery(kind, msg, bubble) {
        if (!bubble) return false;
        const role = msg.role === 'user' ? 'user' : 'assistant';
        const taskId = String(msg.task_id || '');
        const map = kind === 'photos' ? photoGroups : fileGroups;
        const selector = kind === 'photos' ? '.chat-gallery-item' : '.chat-file-item';
        const gridSelector = kind === 'photos' ? '.chat-gallery-grid' : '.chat-file-grid';
        const item = bubble.querySelector(selector);
        if (!item) return insertMessageNode(bubble) !== false; // caption only
        if (bubble.dataset.messageKey) item.dataset.messageKey = bubble.dataset.messageKey;
        // The photo or file is a row of its own inside any group it joins: its own frame's address (or, until its save
        // is confirmed, its pending name, never the group's), author and time ride on it for its Reply.
        item.dataset.replyTile = '';
        if (bubble.dataset.rowAddress) item.dataset.rowAddress = bubble.dataset.rowAddress;
        else if (bubble.dataset.pendingRow) item.dataset.pendingRow = bubble.dataset.pendingRow;
        stampSource(item, msg);
        if (msg.history_id) {
            stampHistoryNode(item, msg.history_id, msg.history_position);  // its own place in history, in any group
            stampNodeTimestamp(item, msg.ts);
            delete bubble.dataset.historyId;
        }
        if (!taskId) {
            insertMessageNode(bubble);
            return true;
        }
        const key = `${role}:${kind}:${taskId}`;
        const existing = map.get(key);
        const sourceAfter = !msg.history_id || Number(existing?.dataset.ts) < Date.parse(msg.ts || '')
            || Number(existing?.dataset.ts) === Date.parse(msg.ts || '')
                && Number(existing?.dataset.historyOffset) <= Number(msg.history_position?.offset);
        if (existing && isFeedTailWrapper(existing) && sourceAfter) {
            const grid = existing.querySelector(gridSelector);
            if (!grid) return false;
            grid.appendChild(item);
            existing.classList.add('is-multiple');
            if (!existing.querySelector('.chat-group-title')) {
                const title = document.createElement('div');
                title.className = 'chat-group-title';
                title.dataset.mediaGroupTitle = kind;
                title.textContent = groupWords(kind);
                grid.before(title);
            }
            stampNodeTimestamp(existing, msg.ts || '', { anchor: true });
            return true;
        }
        // First bubble for this key, or adjacency broken by an intervening
        // message: start a new group under the same key. The map keeps the
        // LATEST wrapper so the next contiguous item groups with this one.
        bubble.dataset.mediaGroup = key;
        map.set(key, bubble);
        groupingWrappers.add(bubble);
        insertMessageNode(bubble);
        return true;
    }

    // The owner's attachments sit above the caption inside the bubble addMessage is
    // building (DESIGN "Chat attachments"), from these same atoms and disposers; an
    // empty caption leaves no empty text row (the node stays, hidden, as the anchor
    // other bubble decorations are placed against).
    function mountAttachments(bubble, views, caption) {
        const block = destroyed ? null : buildAttachmentBlock({
            listen, own, photoHtml, wirePhotoActions, playerHtml, wirePlayer, openFileDialog, openReader, readLabelHtml,
            humanSize, fileExtension, release, onDomWrite,
        }, views);
        const message = block && bubble?.querySelector('.message');
        if (!message) return false;
        message.before(block);
        message.hidden = !caption;
        bubble.classList.add('has-attachments');
        // Several photos or a player take the media width; one photo or a card shrinks to fit.
        bubble.classList.toggle('has-wide-media', Boolean(block.querySelector('.is-multiple')
            || block.querySelector('.chat-attachment-player')));
        return true;
    }

    function attachCopyControl(bubble, rawText) {
        const words = () => String((typeof rawText === 'function' ? rawText() : rawText) || '');
        if (!bubble || !words()) return null;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'chat-message-copy ui-hit-area';
        button.innerHTML = SHELL_ICONS.copy;
        paintCopyWords(button);
        listen(button, 'click', async () => {
            let ok = true;
            try {
                // The shared write keeps a keyboard owner on Copy and finds the open modal's selection field.
                await copyTextToClipboard(words(), { anchor: button });
            } catch {
                ok = false;
            }
            // The brief outcome keeps Copy's size and set: a tick for copied, the cross for failed, then Copy again.
            button.innerHTML = fluentIcon(ok ? 'checkmark' : 'dismiss', 14, 'regular');
            button.dataset.copyOutcome = ok ? 'copied' : 'failed';
            paintCopyWords(button);
            // The button of a message that stands as a line (earlier_words.js) is not drawn: its menu's Copy says it aloud.
            if (['chat-earlier', 'is-folded'].every((name) => bubble.classList.contains(name))) showToast(ok ? 'Copied.' : 'Could not copy.', ok ? 'ok' : 'error');
            later(() => {
                button.innerHTML = SHELL_ICONS.copy;
                delete button.dataset.copyOutcome;
                paintCopyWords(button);
            }, 1500, button);
        });
        // The bubble class reserves a timestamp gutter under the icon (style.css).
        bubble.classList.add('has-copy');
        bubble.appendChild(button);
        return button;
    }

    function reset() {
        for (const dispose of disposers) {
            try { dispose(); } catch {}
        }
        disposers.clear();
        resourceOwners.clear();
        for (const timer of timers) clearTimeout(timer);
        timers.clear();
        timerOwners.clear();
        for (const player of playerRegistry) {
            try {
                player.pause();
                player.removeAttribute('src');
                player.load?.();
            } catch {}
        }
        playerRegistry.clear();
        for (const url of objectUrls) {
            try { URL.revokeObjectURL(url); } catch {}
        }
        objectUrls.clear();
        for (const wrapper of groupingWrappers) {
            try { wrapper.remove(); } catch {}
        }
        groupingWrappers.clear();
        photoGroups.clear();
        fileGroups.clear();
        mediaRows.reset();
        closeTransient();
        if (fileDialog) {
            try { fileDialog.remove(); } catch {}
            fileDialog = null;
        }
    }

    // Leaving closes this room's overlays; a room another place replaces (`pause`) also pauses what plays.
    function closeTransient(pause = false) {
        closeTransients();
        for (const menu of photoMenus.values()) menu.close();
        reader.close({ restoreFocus: false });
        closeFileDialog();
        if (pause) for (const player of playerRegistry) { try { player.pause(); } catch {} }
    }

    // Release only the evicted page's subtree; other media and copy controls
    // keep their listeners, playback, focus and outstanding user actions.
    /** Hold `close` for an overlay opened from `owner` (a row of this room); returns its release. */
    function holdTransient(owner, close) {
        transients.set(close, owner);
        return () => { if (transients.delete(close)) surfaceReleased(); };
    }

    function holdsOverlay(root) {
        if ((dialogOwner && ownsNode(root, dialogOwner)) || reader.holds(root)) return true;
        for (const owner of photoMenus.keys()) if (ownsNode(root, owner)) return true;
        for (const owner of transients.values()) if (ownsNode(root, owner)) return true;
        return false;
    }

    function closeTransients(owns = () => true) {
        for (const [close, owner] of [...transients]) {
            if (!owns(owner)) continue;
            transients.delete(close);
            try { close(); } catch {}
        }
    }

    function release(root) {
        reader.release(root);
        cards.release(root);
        const owns = (node) => ownsNode(root, node);
        closeTransients(owns);
        if (dialogOwner && owns(dialogOwner)) closeFileDialog();  // no actions on a released message's file
        for (const [dispose, owner] of resourceOwners) if (owns(owner)) {
            try { dispose(); } catch {}
            resourceOwners.delete(dispose);
            disposers.delete(dispose);
        }
        for (const [timer, owner] of timerOwners) if (owns(owner)) {
            clearTimeout(timer); timers.delete(timer); timerOwners.delete(timer);
        }
        for (const player of playerRegistry) if (owns(player)) {
            try { player.pause(); player.removeAttribute('src'); player.load?.(); } catch {}
            playerRegistry.delete(player);
        }
        for (const wrapper of groupingWrappers) if (owns(wrapper)) {
            groupingWrappers.delete(wrapper);
            for (const map of [photoGroups, fileGroups]) {
                for (const [key, value] of map) if (value === wrapper) map.delete(key);
            }
        }
        mediaRows.release(root);
    }

    // Ordinary history eviction and duplicate retirement use the same tile removal and recompute the live wrapper.
    function retireTile(node) {
        const tile = node.closest?.('[data-reply-tile]'), wrapper = tile?.closest('.chat-bubble');
        if (!wrapper) return false;
        const tiles = [...wrapper.querySelectorAll('[data-reply-tile]')];
        const rest = tiles.filter(other => other !== tile);
        if (!rest.length) { remove(wrapper); return true; }
        release(tile);
        tile.remove();
        if (tiles[0] === tile) reframe(wrapper, rest[0]);
        rest.forEach((part, index) => stampNodeTimestamp(wrapper, part.dataset.sourceTs, { anchor: index > 0 }));
        if (rest.length === 1) {
            wrapper.classList.remove('is-multiple');
            wrapper.querySelector('.chat-group-title')?.remove();
        }
        return true;
    }

    // The copy that leaves is never the reading anchor. A spare tile can leave without disturbing the rest of its album.
    function retire(node) {
        const wrapper = node.dataset.replyTile !== undefined ? node.closest('.chat-bubble') : null;
        const leaving = wrapper?.querySelectorAll('[data-reply-tile]').length === 1 ? wrapper : node;
        onDomWrite(() => { remove(leaving); return true; }, { excludeAnchorNode: leaving });
        if (photoMenus.size) {
            const opened = [...photoMenus];
            // A removed tile can move another tile's anchor. Take its new geometry after the room keeps its place,
            // before the resulting scroll is read as a gesture away from the menu.
            queueMicrotask(() => {
                for (const [item, binding] of opened) if (photoMenus.get(item) === binding) binding.reposition();
            });
        }
    }

    function reframe(wrapper, tile) {
        // A wrapper mirrors the first tile's visible corner, not its own history id or read credit.
        for (const key of ['rowAddress', 'pendingRow', 'messageKey', 'historySource', 'historyOffset', 'storedHistoryId', 'replyExcerptDisabled']) {
            if (tile.dataset[key]) wrapper.dataset[key] = tile.dataset[key];
            else delete wrapper.dataset[key];
        }
        const { sourceTs: ts, sourceAuthor: label, sourceAuthorDefault } = tile.dataset;
        const sender = wrapper.querySelector(':scope > .sender'), time = wrapper.querySelector(':scope > .msg-time');
        const defaultRole = sourceAuthorDefault === '1' ? (wrapper.classList.contains('user') ? 'user' : 'assistant') : '';
        if (sender && label) {
            writeLeadingText(sender, defaultRole ? authorOf(defaultRole) : label);
            if (defaultRole) sender.dataset.mediaAuthorDefault = defaultRole; else delete sender.dataset.mediaAuthorDefault;
        }
        const at = time && ts && formatMsgTime(ts);
        if (at) { time.dataset.messageTime = String(new Date(ts).getTime()); time.title = at.full; writeLeadingText(time, at.short); }
    }

    function captionNode(node) {
        if (node.dataset.replyTile !== undefined) return node.querySelector(':scope > figcaption, :scope > .chat-file-caption');
        return Array.from(node.querySelectorAll(':scope > .message'))
            .find((body) => !body.querySelector('.chat-gallery-grid, .chat-file-grid, .chat-media-player')) || null;
    }

    // Adopt the exact row in place. Before a save, the item has only its pending key. With a save, the same selected
    // caption may become quotable; keep its native selection and re-evaluate whether its words have an address now.
    function addressRow(node, saved) {
        stampMediaFacts(node, saved);
        if (node.dataset.cardId || node.dataset.cardPublicationCopy) {
            if (saved.row_address) delete node.dataset.pendingRow;
            replies?.stamp(node, saved);
            return;
        }
        if (saved.row_address) {
            node.dataset.rowAddress = saved.row_address;
            delete node.dataset.pendingRow;
        }
        const bubble = node.dataset.replyTile !== undefined ? node.closest('.chat-bubble') : null;
        if (bubble) {
            stampSource(node, saved);
            if (saved.history_id) stampNodeTimestamp(node, saved.ts);
            if (bubble.querySelector('[data-reply-tile]') === node) reframe(bubble, node);
        } else if (saved.reply_author_label) {
            node.dataset.replyAuthor = saved.reply_author_label;
            if (saved.reply_author_default === true) node.dataset.replyAuthorDefault = '1';
            else delete node.dataset.replyAuthorDefault;
        }
        const facts = captionFacts(saved, saved.caption);
        const caption = facts && captionNode(node);
        if (caption) {
            Object.assign(caption.dataset, { replyCaption: '', ...facts });
            if (!facts.sourceAuthorDefault) delete caption.dataset.sourceAuthorDefault;
            // A retained live caption is kept under the reader's selection. Its coordinates are only for saved words.
            if (caption.textContent.trim() !== String(saved.caption).replace(/\r\n?/g, '\n').trim()) caption.dataset.replyExcerptDisabled = '1';
            else delete caption.dataset.replyExcerptDisabled;
            replies?.refreshSelection?.(caption);
        }
    }

    function destroy() {
        if (destroyed) return;
        reset();
        cards.destroy();
        reader.destroy();
        destroyed = true;
    }

    function wireDeliveries({
        onWs,
        isMyThread,
        syncChatStatus,
        seenMessageKeys,
        rememberMessageKey,
        chatMediaMessageKey,
        documentMessageKey,
        buildQuizCard,
        applyQuizStateFrame,
        messagesRoot,
        captureCardVisit,
        deliverContentMutation = (mutate) => mutate(),
        // A live question or its lifecycle changed what waits for the owner: the caller re-reads the state.
        onQuestionFrame = () => {},
    }) {
        cardVisit = captureCardVisit;
        const keysFor = (msg, legacy) => ({ legacy, exact: msg.history_id ? `history:${msg.history_id}` : legacy });
        // `unnamed`: a frame matched by its words (an older host's, or a replay reaching a row such a frame drew) matches
        // only a row drawn without names, never a named row sharing them, nor a group's bubble, whose photos are rows.
        function alreadyRendered(msg, keys, unnamed = false) {
            if (seenMessageKeys.has(keys.exact)) return true;
            const existing = Array.from(messagesRoot().querySelectorAll('[data-message-key]'))
                .sort((a, b) => Number(b.matches('.chat-gallery-item, .chat-file-item'))
                    - Number(a.matches('.chat-gallery-item, .chat-file-item')))
                .find(node => msg.history_id && node.dataset.historyId === msg.history_id
                    || node.dataset.messageKey === keys.legacy && (!msg.history_id || !node.dataset.historyId)
                        && !(unnamed && (node.dataset.rowAddress || node.dataset.pendingRow || node.querySelector('[data-reply-tile]'))));
            if (!existing) return false;
            if (msg.history_id) stampHistoryNode(existing, msg.history_id, msg.history_position);
            if (unnamed) mediaRows.note(existing, msg);
            rememberMessageKey(keys.exact);
            return true;
        }
        // Named deliveries join by identity. Only unnamed legacy drawings can be matched by their words.
        function rowRendered(node, msg, keys, legacyLookup) {
            if (!node) {
                const unnamed = !mediaAddress(msg) && !mediaPending(msg);
                return legacyLookup ? (unnamed || Boolean(msg.history_id)) && alreadyRendered(msg, keys, true)
                    : (unnamed || Boolean(msg.history_id)) && seenMessageKeys.has(keys.exact);
            }
            if (msg.history_id) rememberMessageKey(keys.exact);
            mediaRows.note(node, msg);
            return true;
        }
        function rememberBubble(bubble, keys, named = false) {
            bubble.dataset.messageKey = keys.legacy;
            // A named row's words are no key: another row may share them.
            if (!named || keys.exact !== keys.legacy) rememberMessageKey(keys.exact);
            if (!named) rememberMessageKey(keys.legacy);
        }
        // Draw a delivery row once: `draw(bubble)` places the built bubble; the row's tile (or bubble) is noted by its names.
        function appendRow(frame, legacy, build, draw, { legacyLookup = true } = {}) {
            const msg = mediaRows.complete(frame);
            const deferred = mediaPending(msg) && mediaAddress(msg) && mediaRows.confirm(msg) === null;
            const keys = keysFor(msg, legacy), match = mediaRows.find(msg);
            const richer = match && ['photo', 'video', 'document'].includes(msg.msg_type || msg.type) && mediaRows.canEnrich(msg, match)
                && build(msg, { payloadOnly: true });
            if (!richer && (deferred || rowRendered(match, msg, keys, legacyLookup))) return false;
            const bubble = richer || build(msg);
            if (!bubble) return false;
            const named = Boolean(mediaAddress(msg) || mediaPending(msg));
            rememberBubble(bubble, keys, named);
            const node = bubble.querySelector('.chat-gallery-item, .chat-file-item') || bubble;
            const drawn = draw(msg, bubble);
            if (drawn) {
                mediaRows.note(node, msg);
                if (mediaAddress(msg) && hasMediaPayload(node)) reconcileMedia?.(msg);
            }
            return drawn;
        }
        function appendMediaBubble(msg) {
            return appendRow(msg, chatMediaMessageKey(msg), buildMediaBubble, (row, bubble) => (
                (row.msg_type || row.type) === 'photo' ? buildGallery('photos', row, bubble) : insertMessageNode(bubble) !== false));
        }
        function appendDocumentBubble(msg) {
            return appendRow(msg, documentMessageKey(msg), buildDocumentBubble, (row, bubble) => buildGallery('files', row, bubble));
        }
        function appendLinksMessage(msg) {
            const actions = Array.isArray(msg.actions) ? msg.actions.slice(0, MAX_LINK_ACTIONS) : [];
            const key = `links:${msg.task_id || ''}:${msg.ts || ''}:${JSON.stringify(actions)}:${msg.title || ''}`;
            return appendRow(msg, key, buildLinksMessage, (row, bubble) => insertMessageNode(bubble) !== false);
        }
        // `requestedAt`: a history row's read start (a full read of the question's record); a live frame names none.
        function appendQuizMessage(msg, requestedAt) {
            const quizId = String((msg.quiz && msg.quiz.quiz_id) || msg.quiz_id || '');
            const keys = keysFor(msg, `quiz:${msg.task_id || ''}:${quizId}`);
            // The decision controller updates the existing keyed card, keeping
            // drafts/focus when targeted detail and ordinary history overlap. A
            // card first shown live gains the row history names, as media does.
            const bubble = buildQuizCard ? buildQuizCard(msg, null, requestedAt) : null;
            if (!bubble) { alreadyRendered(msg, keys); return false; }
            rememberBubble(bubble, keys);
            return insertMessageNode(bubble) !== false;
        }
        function appendCardMessage(frame) {
            const id = frame.card?.card_id;
            if (!id) return false;
            const legacy = `card:${id}`;
            const copy = frame.history_id && !mediaRows.hasCard(id) ? mediaRows.find(frame) : null;
            if (copy?.dataset.cardPublicationCopy && !holdsOverlay(copy) && !historyNodeIsHeld(copy, undefined, retainedRanges?.())) {
                // A read may outlive the earlier editor's history window. The exact text row can mount an editor again
                // when it is released, without rendering both or taking the place of another publication.
                const bubble = cards.buildCard(frame);
                if (bubble) {
                    rememberBubble(bubble, keysFor(frame, legacy), true);
                    if (insertMessageNode(bubble) === false) return false;
                    mediaRows.note(bubble, frame);
                    retire(copy);
                    return true;
                }
            }
            return appendRow(frame, legacy, (msg) => {
                // One body can have several publications. An independently saved row has its own words and Reply;
                // drawing it must not tear down the already mounted editor for this card id. An exact receipt later
                // joins a saved copy to its pending editor (if they are one publication).
                if (!mediaRows.hasCard(id)) return cards.buildCard(msg);
                const words = cardPublicationWords(msg);
                const text = document.createElement('div');
                text.className = 'message';
                text.textContent = words;
                const bubble = bubbleFrameNode(msg, text);
                bubble.dataset.cardPublicationCopy = '1';
                bubble.dataset.rowWords = bubble.dataset.publicationWords = words;
                attachCopyControl(bubble, () => words);
                replies?.decorate(bubble, { ...msg, reply_excerpt_disabled: true });
                return bubble;
            }, (_row, bubble) => insertMessageNode(bubble) !== false, { legacyLookup: false });
        }
        // One replayed delivery row (a file, photo, video, link card, question or living card), drawn before final
        // handling: a mid-task delivery cannot finish its task card. False for any other row.
        const replayed = { document: appendDocumentBubble, links: appendLinksMessage, quiz: appendQuizMessage,
            card: appendCardMessage, photo: appendMediaBubble, video: appendMediaBubble };
        function appendDelivery(msg, requestedAt) {
            const append = Object.hasOwn(replayed, msg?.msg_type || '') ? replayed[msg.msg_type] : null;
            if (!append) return mediaRows.adoptFallback(msg);
            append(msg, requestedAt);
            return true;
        }
        // Media frames carry no activity identity: the authoritative active set stays intact, and sync derives the
        // header and the dots from it, last, as for every row (a question ends the dots over it).
        const deliver = (append) => (msg) => {
            if (!isMyThread(msg)) return;
            deliverContentMutation(() => append(msg));
            syncChatStatus();
        };
        for (const type of ['photo', 'video']) onWs(type, deliver(appendMediaBubble));
        onWs('document', deliver(appendDocumentBubble));
        onWs('links', deliver(appendLinksMessage));
        const question = deliver(appendQuizMessage);
        onWs('quiz', (msg) => { question(msg); if (isMyThread(msg)) onQuestionFrame(msg); });
        onWs('card', deliver(appendCardMessage));
        // A shown card changed (a new body or a recorded press): the existing row only, no unread bump.
        onWs('card_state', (msg) => deliverContentMutation(() => cards.applyCardState(msg)));
        onWs('extension_lifecycle', cards.lifecycle);
        onWs('open', cards.reconnect);
        onWs('message', cards.relay);
        if (applyQuizStateFrame && messagesRoot) {
            // Lifecycle updates address an EXISTING card by quiz_id — no
            // thread routing, no unread bump, never a new bubble.
            onWs('quiz_state', (msg) => {
                deliverContentMutation(() => applyQuizStateFrame(messagesRoot(), msg));
                syncChatStatus();  // an answered question gives its place back to the dots
                onQuestionFrame(msg);
            });
        }
        return { appendDelivery, appendMediaBubble, appendDocumentBubble, appendLinksMessage, appendQuizMessage, appendCardMessage };
    }

    return {
        openReview: openReader,
        buildMediaBubble,
        buildDocumentBubble,
        buildLinksMessage,
        buildGallery,
        bubbleFrameNode,
        attachCopyControl,
        mountAttachments,
        wireDeliveries,
        replayCards: cards.replayCards,
        confirmRow: (receipt) => !destroyed && mediaRows.confirm(receipt),
        adoptFallback: mediaRows.adoptFallback,
        hasPendingRow: mediaRows.hasPendingRow, hasSavedTwin: mediaRows.hasSavedTwin,
        retireTile,
        reset,
        release,
        closeTransient,
        own,
        holdTransient,
        holdsOverlay,
        destroy,
    };
}
