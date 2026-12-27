import { ownerMessageBubble } from './chat_history_replay.js';
import { ownerCommand } from './owner_commands.js';
import { isPanicFrame } from './panic.js';
// Owner attachments inside the owner's own chat bubble (docs/DESIGN.md "Chat
// attachments"): one message, attachments above the caption, whole images
// (one at its own ratio, several in the shared contain grid), the existing
// players for video/audio and the existing file cards with always-visible
// actions. Everything renders from chat_media's atoms through the instance's
// own disposers; this module adds composition, never a second renderer.
//
// The views come from the server (chat_uploads.attachment_view): the upload
// response for the sender's own bubble, the echo for other tabs, history for
// replay — the same dict everywhere. Nothing here builds a file URL.
import { escapeHtmlAttr, escapeHtmlText as escapeHtml } from './utils.js';
import { fmt, tr } from './i18n.js';
import { apiClient, apiFetch } from './api_client.js';
import { documentReaderKind } from './document_reader.js';
import { SHELL_ICONS, fileIcon, fluentIcon } from './page_icons.js';
import { writeLeadingText, writeTextInPlace } from './selection_lifecycle.js';

// At most this many `[Attached file: …]` lines ride the message text.
export const ATTACHMENT_PREVIEW_COUNT = 25;
const KINDS = new Set(['image', 'video', 'audio', 'file']);
const DELIVERY_FAILURES = new Set(['too_large', 'download_failed']);
const UPLOAD_URL_RE = /^\/api\/files\/download\?upload=[0-9a-f]{32}_[^&#\s]+$/;
const FILE_GLYPH = `<span class="chat-file-glyph" aria-hidden="true">${fileIcon(24)}</span>`;
const FILE_MORE = `<span class="chat-file-more" aria-hidden="true">${fluentIcon('more-horizontal', 16, 'regular')}</span>`;

/** The generated text tail naming attachments, exactly as the composer sends it. */
export function attachmentTail(names) {
    const list = Array.from(names || [], (name) => String(name || ''));
    return list.slice(0, ATTACHMENT_PREVIEW_COUNT).map((name) => `[Attached file: ${name}]`)
        .concat(list.length > ATTACHMENT_PREVIEW_COUNT ? [`[${list.length - ATTACHMENT_PREVIEW_COUNT} more attached files]`] : [])
        .join('\n');
}

/**
 * The words a composer frame carries: the owner's text, then the generated tail
 * naming the files for the model. A host command the tail would turn into a message
 * (`/restart`, `/evolve off`) stays exact: it is still that command, its files ride
 * the same accepted row. Any other words, `/restart …` too, get the tail, and so
 * does an Evolution objective.
 */
export function composerText(text, names) {
    const words = String(text ?? ''), named = words + (words ? '\n\n' : '') + attachmentTail(names);
    return ownerCommand(words) && !ownerCommand(named) ? words : named;
}

/**
 * The words to show under the attachments. Display only: the canonical text and
 * what the model reads stay as stored. A tail is hidden only on a row the web
 * composer wrote (`composed`: its `source` is `web`, the one producer of that
 * tail) and only when it is EXACTLY the one these attachments generate (names in
 * order); the whole text only when the row marks it as the host's
 * (`text_placeholder`: the sender sent no words, e.g. "(image attached)"). The
 * same words typed by the owner, or a Telegram/skill caption no composer wrote,
 * are the owner's and show as is.
 */
export function attachmentCaption(text, views, { placeholder = false, composed = false } = {}) {
    const raw = String(text ?? '');
    if (!views?.length) return raw;
    if (placeholder === true) return '';
    if (composed !== true) return raw;
    const tail = attachmentTail(views.map((view) => view.name));
    if (raw === tail) return '';
    return raw.endsWith(`\n\n${tail}`) ? raw.slice(0, raw.length - tail.length - 2) : raw;
}

/** Server views kept to their closed shape; an unexpected URL makes a view unavailable. */
export function attachmentViews(value) {
    if (!Array.isArray(value)) return [];
    // Every attachment renders: ATTACHMENT_PREVIEW_COUNT bounds only the text tail.
    return value.filter((view) => view && typeof view === 'object').map((view) => {
        const url = String(view.url || '');
        const failure = DELIVERY_FAILURES.has(view.unavailable) ? view.unavailable : '';
        const available = !failure && view.available === true && UPLOAD_URL_RE.test(url);
        const size = Number.isFinite(Number(view.size)) && view.size !== null && view.size !== '' ? Number(view.size) : null;
        return {
            // Bounded per code point, as the server labels it (chat_uploads._label): a server
            // name passes whole, so the composer's tail still matches, and no pair is split.
            name: Array.from(String(view.name || 'attachment').replace(/[\r\n]+/g, ' ')).slice(0, 200).join(''),
            kind: available && KINDS.has(view.kind) ? view.kind : 'file',
            mime: String(view.mime || ''),
            size,
            available,
            url: available ? url : '',
            ...(failure ? { unavailable: failure, ...(Number.isSafeInteger(view.limit_bytes) && view.limit_bytes > 0
                ? { limit_bytes: view.limit_bytes } : {}) } : {}),
        };
    });
}

/**
 * A file the host could not attach to the task, named directly under the owner's own words from the
 * routing receipt's manifest (DESIGN "Chat attachments"). Its own node, not the receipt line, so the
 * Main fold of a landed receipt never hides it; a clean delivery paints nothing. Upload availability
 * is a separate fact: the file's own tile keeps Open/Download. Returns whether it changed.
 */
export function paintAttachmentOutcome(bubble, annotation) {
    if (!bubble) return false;
    const rows = Array.isArray(annotation?.attachment_manifest) ? annotation.attachment_manifest : [];
    const names = rows.filter((row) => row && typeof row === 'object' && row.status === 'rejected'
        && !DELIVERY_FAILURES.has(row.reason)) // these files already explain their absence in their own inert cards
        .map((row) => String(row.label || `#${Number(row.ordinal || 0) + 1}`));
    const text = names.length ? `${tr('chat.attachment_not_attached', 'Not attached to the task')}: ${names.join(', ')}` : '';
    const child = (name) => [...bubble.children].find((node) => node.classList?.contains(name));
    let note = child('msg-attachment-outcome');
    if (!text) {
        note?.remove();
        return Boolean(note);
    }
    if (note?.textContent === text) return false;
    if (!note) {
        note = document.createElement('div');
        note.className = 'msg-attachment-outcome';
        // One place whatever lands later (saved mark, receipt line, time): right under the words.
        const next = child('message')?.nextElementSibling;
        if (next) next.before(note);
        else bubble.append(note);
    }
    note.textContent = text;
    return true;
}

const metaText = (view, atoms, note = '') => [atoms.fileExtension(view.name), atoms.humanSize(view.size), note]
    .filter(Boolean).join(' · ');

// The owner's own Markdown or text reads in the reader from its upload; any other file, an image
// the host did not prove (served only as a download) included, keeps the file dialog.
function readable(view) {
    const kind = view.available ? documentReaderKind(view.name, view.mime) : '';
    return kind === 'markdown' || kind === 'text' ? kind : '';
}

function cardHtml(view, atoms, note = '') {
    if (!note && !view.available) {
        const limit = atoms.humanSize(view.limit_bytes);
        note = view.unavailable === 'too_large' && limit
            ? fmt('media.attachment_download_limit', { limit }, 'File exceeds the download limit ({limit})')
            : view.unavailable === 'download_failed' ? tr('media.attachment_download_failed', 'File could not be downloaded')
                : tr('media.attachment_unavailable', 'Unavailable');
    }
    const meta = metaText(view, atoms, note);
    const kind = note ? '' : readable(view);
    return `<div class="chat-file-item${view.available ? '' : ' is-unavailable'}">
        <button type="button" class="btn btn-default chat-file-card" ${view.available ? 'aria-haspopup="dialog"' : 'disabled aria-disabled="true"'}
            aria-label="${escapeHtmlAttr(`${view.name}${meta ? ` — ${meta}` : ''}`)}">
            ${FILE_GLYPH}
            <span class="chat-file-copy">
                <span class="chat-file-name" title="${escapeHtmlAttr(view.name)}">${escapeHtml(view.name)}</span>
                <span class="chat-file-meta">${escapeHtml(meta)}</span>
            </span>
            ${kind ? atoms.readLabelHtml(kind) : view.available ? FILE_MORE : ''}
        </button>
    </div>`;
}

function sourceOf(view) {
    // The upload route is both the canonical address and the one every desktop
    // launcher's file bridge already allows: no compat twin is needed.
    return { base64: '', durable: view.url, bridge: view.url, src: view.url };
}

/**
 * The attachment block for one owner bubble: images, then players, then files.
 * `atoms` are chat_media's own builders and lifecycle (listen/players/menus/dialog),
 * so the instance's release/reset/destroy dispose everything mounted here.
 */
export function buildAttachmentBlock(atoms, rawViews) {
    const views = attachmentViews(rawViews);
    if (!views.length) return null;
    const images = views.filter((view) => view.available && view.kind === 'image');
    const players = views.filter((view) => view.available && (view.kind === 'video' || view.kind === 'audio'));
    const files = views.filter((view) => !view.available || view.kind === 'file');
    const block = document.createElement('div');
    block.className = 'chat-attachments';
    block.innerHTML = [
        images.length ? `<div class="chat-gallery-grid${images.length > 1 ? ' is-multiple' : ''}">${images.map((view) => `
            <figure class="chat-gallery-item">
                ${atoms.photoHtml(view.url, view.name, ' loading="lazy" decoding="async"')}
            </figure>`).join('')}</div>` : '',
        players.map((view) => `<div class="chat-attachment-player">${atoms.playerHtml({
            audio: view.kind === 'audio', src: view.url, title: view.name })}</div>`).join(''),
        files.length ? `<div class="chat-file-grid">${files.map((view) => cardHtml(view, atoms)).join('')}</div>` : '',
    ].join('');
    const figures = block.querySelectorAll('.chat-gallery-item');
    images.forEach((view, index) => {
        const item = figures[index];
        if (!item) return;
        atoms.wirePhotoActions(item, view.url, sourceOf(view), view.name, view.mime, { meta: metaText(view, atoms) });
        atoms.listen(item.querySelector('.chat-photo'), 'error', () => degrade(atoms, block, item, view), { once: true }, item);
    });
    const playerRoots = block.querySelectorAll('.chat-attachment-player');
    players.forEach((view, index) => {
        const root = playerRoots[index];
        const media = root?.querySelector(view.kind === 'audio' ? 'audio' : 'video');
        if (!root || !media) return;
        atoms.wirePlayer(root, media, { audio: view.kind === 'audio', source: sourceOf(view), filename: view.name,
            mime: view.mime, fullscreenTarget: root.querySelector('.chat-media-player') || root });
        atoms.listen(media, 'error', () => degrade(atoms, block, root, view), { once: true }, root);
    });
    const cards = block.querySelectorAll('.chat-file-item');
    files.forEach((view, index) => wireCard(atoms, cards[index], view));
    return block;
}

function wireCard(atoms, item, view) {
    const card = item?.querySelector('.chat-file-card');
    if (!card || !view.available) return;
    const kind = card.querySelector('.chat-file-more.is-read') ? readable(view) : '';
    const file = { source: sourceOf(view), filename: view.name, mime: view.mime || 'application/octet-stream', kind,
        meta: metaText(view, atoms), reader: kind ? { url: view.url } : null, size: view.size, canOpen: true };
    atoms.listen(card, 'click', (event) => (kind ? atoms.openReader(file, item, card, event)
        : atoms.openFileDialog(file, item)), undefined, item);
}

// A preview the engine cannot show (HEIC in Chromium, an unsupported codec) stays an
// honest card with Open/Download; a file that is gone becomes the inert card. The HEAD
// answer is late, so its end is owned by `node` like the node's listeners: a message the feed
// released (a removed subtree keeps its parentNode) or the instance's reset/destroy ends it.
async function degrade(atoms, block, node, view) {
    let live = true;
    atoms.own(() => { live = false; }, node);
    let gone = false;
    try { gone = (await apiFetch(view.url, { method: 'HEAD' })).status === 404; } catch { /* unknown: keep actions */ }
    if (!live) return;
    const shown = { ...view, available: !gone };
    atoms.onDomWrite(() => {
        if (!live || !node.parentNode) return false;
        let grid = block.querySelector('.chat-file-grid');
        if (!grid) {
            grid = document.createElement('div');
            grid.className = 'chat-file-grid';
            block.appendChild(grid);
        }
        const holder = document.createElement('div');
        holder.innerHTML = cardHtml(shown, atoms, gone ? tr('media.attachment_unavailable', 'Unavailable')
            : tr('media.preview_unavailable', 'Preview unavailable'));
        const item = holder.querySelector('.chat-file-item');
        const gallery = node.closest?.('.chat-gallery-grid');
        atoms.release(node);
        node.remove();
        grid.appendChild(item);
        wireCard(atoms, item, shown);
        if (gallery) {
            const left = gallery.querySelectorAll('.chat-gallery-item').length;
            gallery.classList.toggle('is-multiple', left > 1);
            if (!left) gallery.remove();
        }
        return true;
    });
}

/**
 * The composer's staged attachments: badges with a thumbnail for each image, each
 * removed by the shared × in its own round button (ui.css .ui-icon-button, named
 * for its file), upload on Send, and the one owner of their object URLs — created once when a
 * file is staged, revoked when it is removed, sent or the composer is destroyed,
 * and kept across a failed send so the owner can retry.
 */
export function createComposerAttachments({ preview, attachBtn, fileInput, input, onLayout, showToast, onChange = () => {} }) {
    let pending = [];
    let uploading = false;

    const thumbFor = (file) => (String(file?.type || '').startsWith('image/') && typeof URL?.createObjectURL === 'function'
        ? URL.createObjectURL(file) : '');
    const revoke = (item) => {
        if (item.thumb) try { URL.revokeObjectURL(item.thumb); } catch { /* already released */ }
        item.thumb = '';
    };
    // A primary press on × leaves a focused field its focus, so a phone keeps its keyboard (as "+" and the capsules
    // do): its mousedown, where a tap moves the focus, is held back, never its pointerdown, which WebKit answers by
    // dropping a touch's click. The file goes on the click: a swipe that cancels the press removes nothing, and an
    // unfocused field, a keyboard or a screen reader press × as before.
    const keepField = (event) => {
        if (event.button === 0 && input.ownerDocument?.activeElement === input) event.preventDefault();
    };

    function render() {
        preview.classList.toggle('visible', pending.length > 0);
        preview.innerHTML = pending.map((item) => `
            <span class="attach-badge" data-attachment-id="${escapeHtmlAttr(item.id)}">
                ${item.thumb ? `<img class="attach-thumb" src="${escapeHtmlAttr(item.thumb)}" alt="">`
                    : fileIcon(14)}
                <span class="attach-name" data-i18n-authored title="${escapeHtmlAttr(item.display_name)}">${escapeHtml(item.display_name)}</span>
                <button class="ui-icon-button attach-remove" type="button" title="Remove" aria-label="${escapeHtmlAttr(fmt('Remove attachment {name}', { name: item.display_name }))}" data-attachment-remove="${escapeHtmlAttr(item.id)}" ${uploading ? 'disabled aria-disabled="true"' : ''}>${SHELL_ICONS.close}</button>
            </span>
        `).join('');
        preview.querySelectorAll('[data-attachment-remove]').forEach((button) => {
            button.addEventListener('mousedown', keepField);
            button.addEventListener('click', () => {
                if (uploading) return;
                const removeId = button.dataset.attachmentRemove || '';
                pending = pending.filter((item) => item.id !== removeId || (revoke(item), false));
                onChange();
                render();
            });
        });
        onLayout();
    }

    // Answers whether it took the files; a refusal has said why.
    function stage(files) {
        const incoming = Array.from(files || []).filter(Boolean);
        if (!incoming.length) return false;
        if (uploading) {
            showToast('Wait for the current upload to finish before changing attachments.', 'error');
            return false;
        }
        pending = pending.concat(incoming.map((file) => ({
            id: (globalThis.crypto && typeof crypto.randomUUID === 'function')
                ? crypto.randomUUID()
                : `attachment-${Date.now()}-${Math.random().toString(16).slice(2)}`,
            file,
            display_name: file.name || 'upload',
            thumb: thumbFor(file),
        })));
        onChange();
        render();
        return true;
    }

    function setUploading(flag) {
        uploading = flag;
        attachBtn.disabled = flag;
        attachBtn.classList.toggle('uploading', flag);
        fileInput.disabled = flag;
        // Read-only, not disabled: a phone keeps its keyboard and an IME its composition.
        input.readOnly = flag;
        render();
    }

    /**
     * Upload the submitted files in order; `connected()` is checked before each one.
     * Resolves with `{filename, display_name, mime, view}` per file. On failure the
     * uploads already made are handed back on the error (`error.uploaded`) for
     * cleanup, and the staged files (with their thumbnails) stay for a retry.
     */
    async function upload(connected, items = pending.slice()) {
        const uploaded = [];
        setUploading(true);
        try {
            for (const item of items) {
                if (!connected()) throw new Error('Connection closed during upload. Reconnect and try again.');
                if (item.upload) {
                    const { view } = item.upload;
                    const available = view?.url && await apiFetch(view.url, { method: 'HEAD', cache: 'no-store' });
                    if (!available || available.status === 404) throw new Error(fmt(
                        'Saved attachment “{name}” is unavailable. Remove it or attach it again.', { name: item.display_name }));
                    if (!available.ok) throw new Error(fmt('Could not check saved attachment “{name}”. Try again.',
                        { name: item.display_name }));
                    uploaded.push({ ...item.upload, reused: true });
                    continue;
                }
                const data = await apiClient.uploadChatAttachment(item.file);
                uploaded.push({
                    filename: data.filename || '',
                    display_name: data.display_name || item.display_name,
                    mime: data.mime || item.file?.type || '',
                    view: data.view || null,
                });
            }
            if (!connected()) throw new Error('Connection closed after upload. Reconnect and try again.');
            return uploaded;
        } catch (error) {
            error.uploaded = uploaded.filter(item => !item.reused);
            throw error;
        } finally {
            setUploading(false);
        }
    }

    function clear() {
        const changed = pending.length > 0;
        pending.forEach(revoke);
        pending = [];
        if (changed) onChange();
        render();
    }

    return {
        stage,
        upload,
        snapshot: () => pending.slice(),
        clear,
        // Once a message has actually been sent, a badge still staged keeps the ref of the upload
        // that just completed, matched by its staged identity and never by list index: a removed or
        // replaced badge cannot take another item's ref. Its old retry frame remains independent:
        // removing the badge must not delete the file from that frame.
        keepUploads(staged, uploads) {
            const refs = new Map();
            staged.forEach((item, index) => {
                const upload = draftUpload(uploads[index]);
                if (upload) refs.set(item.id, upload);
            });
            for (const item of pending) {
                const upload = refs.get(item.id);
                if (upload) item.upload = upload;
            }
        },
        restoreUploads(uploads) {
            pending = (Array.isArray(uploads) ? uploads : []).map(draftUpload).filter(Boolean)
                .map((upload, index) => ({ id: `saved-${index}`, display_name: upload.display_name, upload }));
            if (pending.length) render();
        },
        get uploads() { return pending.flatMap(item => item.upload ? [item.upload] : []); },
        destroy() { pending.forEach(revoke); pending = []; },
        get count() { return pending.length; },
        get busy() { return uploading; },
    };
}

// What a reload keeps of a sent frame: its words, identity, routing, its data-profile claim, the model
// choice it named as new work (`new_work`: a Send again is judged on that same choice) and the
// refs of uploads the host already stores — never bytes, never the send-time client_surface (an
// honest gap on resend). The claim stays the frame's own, so a frame kept under one profile is resent
// with that profile and refused by a connection serving another (#3294), never re-scoped into it.
const KEPT_FRAME_KEYS = ['type', 'content', 'client_message_id', 'sender_session_id', 'chat_id', 'project_id', 'reply_to', 'reply_excerpt', 'profile_scope', 'new_work'];
// The typed cause of a refused Send again whose room the core's acceptance no longer confirms (gateway/ws.py
// `_RoomWordLapsed.reason_code`).
const ROOM_WORD_LAPSED = 'ordinary_room_unconfirmed';
// The typed cause of a message sent as new work on a model choice that is no longer the room's (message_ingress
// `ModelChoiceChanged.reason_code`): nothing of it was saved.
const CHOICE_CHANGED = 'model_choice_changed';

function draftUpload(raw) {
    const filename = String(raw?.filename || '');
    if (!/^[0-9a-f]{32}_[^/\\\r\n]+$/.test(filename)) return null;
    const [view] = attachmentViews([raw.view]);
    return { filename, display_name: String(raw.display_name || view?.name || 'attachment'), mime: String(raw.mime || ''),
        view: view?.available && new URLSearchParams(view.url.split('?')[1]).get('upload') === filename ? view : null };
}

function keptFrame(frame) {
    if (isPanicFrame(frame)) return null;
    if (frame?.type !== 'chat' || typeof frame.content !== 'string' || !frame.client_message_id) return null;
    return { ...Object.fromEntries(KEPT_FRAME_KEYS.filter((key) => key in frame).map((key) => [key, frame[key]])),
        attachments: Array.from(Array.isArray(frame.attachments) ? frame.attachments : [], (item) => ({
            filename: String(item?.filename || ''), display_name: String(item?.display_name || ''), mime: String(item?.mime || '') })),
        // The model shown at the first Send stays this message's: Send again never names a later one.
        ...(typeof frame.attachment_recipient?.model === 'string' ? { attachment_recipient: {
            model: frame.attachment_recipient.model, use_local: frame.attachment_recipient.use_local === true,
            witness: String(frame.attachment_recipient.witness || '') } } : {}) };
}

/**
 * Where an owner bubble's delivery note stands (docs/DESIGN.md "Chat attachments"). The plain saved fact (its
 * `[data-ingress-saved]` note, dispatched or still pending, with nothing to act on) is a quiet tick before the message's
 * time: saved, never read or started; its words stay its text for assistive technology and a pointer's title. A note
 * with words to read or actions (the delivery doubt, Send again, Send as new) is a row above the time.
 */
export function placeIngressNote(bubble, note) {
    if (!bubble || !note) return;
    const time = bubble.querySelector('.msg-time');
    // Only the plain saved states are quiet; every other state (a delivery doubt, a legacy `undispatched`) keeps its words.
    const quiet = Boolean(time) && ['', 'pending'].includes(note.dataset.ingressSaved)
        && !note.querySelector('[data-unconfirmed-action]');
    if (quiet) note.title = note.textContent; else note.removeAttribute('title');
    if (quiet && note.parentNode !== time) time.insertBefore(note, time.lastChild);
    else if (!quiet && (note.parentNode !== bubble || note.nextElementSibling !== time)) bubble.insertBefore(note, time);
}

const doubtWords = saved => saved ? tr('chat.saved_delivery_unconfirmed', 'Saved; delivery not confirmed.')
    : `${tr('chat.send_unconfirmed', 'Not confirmed as saved.')} `;
const actionWords = kind => kind === 'retry' ? tr('chat.send_again', 'Send again') : kind === 'discard'
    ? tr('chat.send_discard', 'Discard') : tr('chat.send_as_new_short', 'Send as new');
const asNewLabel = () => tr('chat.send_as_new', 'Send as a new message');

export function resayUnconfirmedSends(feed, retained) {
    const notes = [...feed.querySelectorAll('[data-ingress-unconfirmed]'), ...feed.querySelectorAll('[data-ingress-saved="unconfirmed"]')];
    for (const note of notes) {
        writeLeadingText(note, doubtWords(note.dataset.ingressSaved === 'unconfirmed'), retained);
    }
    for (const button of feed.querySelectorAll('[data-unconfirmed-action]')) {
        const kind = button.dataset.unconfirmedAction;
        writeTextInPlace(button, actionWords(kind), retained);
        if (kind === 'send_as_new') button.setAttribute('aria-label', asNewLabel());
    }
}

/**
 * Owner messages the host has not yet confirmed saving: every send, words or attachments (a bare slash
 * command is a command, not a message). A local `send()` is not acceptance; the echo or history row
 * marked `ingress_accepted` is (`settle`, beside `markIngressSaved`). Until then the sent frame (its
 * `reply_to` included) is kept under its own client_message_id, with no count bound: each one is an
 * unsaved message of the owner's. A frame still in the socket's offline queue (`queued`) is that
 * queue's until it is written (`flushed`); a close offers nothing for it meanwhile. This tab's `storage` (sessionStorage) keeps its words, id, routing and
 * upload refs (`keptFrame`, with the bubble's views and time) across a reload and a
 * room's teardown; a storage refusal is shown and the in-memory copy still retries, and
 * a kept copy the next instance cannot read is shown too, never silently dropped. A
 * bubble the feed released or rebuilt is no proof of saving, so its frame stays. If the
 * socket closes, or the host answers with its failure notice, first — or the first
 * history read after a reload does not show the message saved (`reconcile`) — every
 * such bubble says so and offers "Send again": the SAME frame and id, which the host
 * rejoins if it saved the message after all (never a second message) or accepts now,
 * and "Discard", which forgets only this tab's copy; a bubble quoting selected words or a letter's part also offers
 * "Send as new", which returns its words and quote to an empty composer (`compose`) and sends nothing. A saved row marked
 * `ingress_pending` is the running host's, between its append and its dispatch
 * (or echoed before a deferred dispatch): the frame waits for the next fact. A saved row
 * with neither dispatch fact came from a host process that has since ended (a restart came
 * between): whether it reached the agent is unknown and Send again would only rejoin
 * it, so its bubble says "Saved; delivery not confirmed"; the tab keeps this doubt across reloads and the one action
 * "Send as a new message", which only prepares the composer with the owner's words (`compose`) and sends nothing. Bubble
 * labels (markIngressSaved): `Input saved` on `ingress_dispatched` and `ingress_pending`.
 * `count` excludes saved delivery doubts and feeds the chat
 * instance's `hasPendingWork`, which keeps a Project room holding one hidden instead of
 * destroying it. Nothing here resends by itself or deletes an upload: those stay on the host.
 */
export function createUnconfirmedSends({ send, root, onDomWrite, showToast, compose = null, storage = null, storageKey = '',
    release = null, onGivenUp = () => {}, onSentAgain = () => {} }) {
    const frames = new Map();  // id -> { frame, reply, views, ts, restored, queued, deliveryUnknown }
    const bubbleOf = id => {
        const frame = frames.get(id)?.frame;
        return ownerMessageBubble(root(), frame, Number(frame?.chat_id ?? 1));
    };
    // Kept copies a reconcile showed on a word that can lapse (`reconcile`'s `word`, chat_preview.js): id -> { word,
    // bubble, asking }. While `word.holds()` they stay shown; once not, the bubble leaves the feed (`release`; one a
    // canonical row adopted stays) and the frame waits, kept, for the next reconcile. Their Send again first asks the core
    // anew (`word.confirm`), then names the room it stood on (`ordinary_room`), which the core's acceptance asks again
    // before it saves anything (gateway/ws.py). The host's own word on the row (`settle`) or the room's canonical read
    // ends the entry.
    const proven = new Map();
    // A Panic attempt (chat_activity.js raises ouro:panic once its frame is sent) ends a Send again still waiting for that
    // answer, as it ends the composer's send (composer.js): nothing goes after it, and a press made afterwards is new.
    let panicGeneration = 0;
    const onPanic = () => { panicGeneration += 1; };
    globalThis.addEventListener?.('ouro:panic', onPanic);
    const lapsed = id => proven.has(id) && !proven.get(id).word.holds();
    function withdraw(id) {
        const { bubble } = proven.get(id);
        proven.delete(id);
        if (frames.has(id)) frames.get(id).restored = true;
        if (bubble && !bubble.dataset.historyId) (release || (node => node.remove()))(bubble);
    }
    const sweep = () => { for (const id of [...proven.keys()]) if (lapsed(id)) withdraw(id); };
    let unreadable = false;  // a kept copy this tab cannot read restores nothing, and says so
    try {
        const kept = storage && storageKey ? storage.getItem(storageKey) : null;
        for (const entry of kept === null ? [] : JSON.parse(kept)) {
            const frame = keptFrame(entry?.frame);
            if (frame) frames.set(String(frame.client_message_id), { frame, reply: entry.reply, views: attachmentViews(entry.views),
                ts: String(entry.ts || ''), restored: true, deliveryUnknown: entry.deliveryUnknown === true });
            else unreadable = true;
        }
    } catch { unreadable = true; }
    // The tab's own storage, not an action of the owner's that failed: said, but not felt (toast.js, haptics.js).
    if (unreadable) showToast(tr('chat.send_unconfirmed_unread',
        'This tab could not read an unsaved message it kept for a reload, so it cannot be offered again.'), 'error',
        { haptic: false });

    function persist() {
        if (!storage || !storageKey) return;
        try {
            if (!frames.size) storage.removeItem(storageKey);
            else storage.setItem(storageKey, JSON.stringify([...frames.values()]
                .map(({ frame, reply, views, ts, deliveryUnknown }) => ({ frame: keptFrame(frame), reply, views, ts,
                    ...(deliveryUnknown ? { deliveryUnknown: true } : {}) }))));
        } catch {
            showToast(tr('chat.send_unconfirmed_unkept',
                'This tab could not keep the unsaved message for a reload. Send again still works until then.'), 'error',
                { haptic: false });
        }
    }

    function forget(id) {
        if (frames.delete(id)) persist();
    }

    // The host refused a message sent as new work because the room's model changed elsewhere (`CHOICE_CHANGED`). Its
    // copy stops naming that choice, so nothing repeats the refused intent: a Send again is an ordinary message of the
    // same id. Plain words (no files, no quote but a selected passage) return to a composer that is free for them, and
    // their copy leaves the feed; any other copy stays, offered as before.
    function unchoose(id) {
        const entry = frames.get(id);
        if (!entry || !('new_work' in entry.frame)) return;
        const { new_work: _named, ...frame } = entry.frame;
        entry.frame = frame;
        persist();
        const bubble = bubbleOf(id);
        if (!compose || !bubble || bubble.dataset.historyId || frame.attachments?.length || (frame.reply_to && !frame.reply_excerpt)) return;
        const quote = frame.reply_excerpt ? entry.reply?.reply_to || { address: frame.reply_to, excerpt: frame.reply_excerpt } : null;
        if (compose(String(frame.content || ''), quote, { quiet: true }) !== true) return;
        forget(id);
        (release || (node => node.remove()))(bubble);
    }

    function retry(id, note) {
        const entry = frames.get(id);
        if (!entry || entry.deliveryUnknown) return;
        // A copy whose word lapsed leaves the feed and sends nothing; one still standing on it asks the core first.
        if (lapsed(id)) return void withdraw(id);
        if (proven.has(id)) return void confirmThenSend(id, entry, proven.get(id), note);
        sendAgain(id, note, entry);
    }

    // The press on a copy shown while its room's history could not be read: the frame goes once, and only after the core's
    // fresh answer confirms the room (`word.confirm`) while the copy still waits as it was, not settled, discarded or
    // taken off the feed meanwhile, and no Panic came. One ask per copy at a time, nothing before its answer, nothing
    // queued. The kept frame stays as it was; the one sent names the room (`ordinary_room`).
    async function confirmThenSend(id, entry, shown, note) {
        if (shown.asking) return;
        shown.asking = true;
        const generation = panicGeneration;
        let fresh = false;
        try { fresh = await shown.word.confirm(); } catch { fresh = false; } finally { shown.asking = false; }
        if (fresh && generation === panicGeneration && proven.get(id) === shown && frames.get(id) === entry
            && !entry.deliveryUnknown) sendAgain(id, note, entry, { ...entry.frame, ordinary_room: shown.word.room });
    }

    function sendAgain(id, note, entry, frame = entry.frame) {
        if (send(frame, { queue: false })?.status !== 'sent') {
            showToast(tr('chat.send_again_offline', 'Still offline. Reconnect and send again.'), 'error');
            return;
        }
        // The doubt waits for the next fact; a pending saved row keeps its note, without actions.
        if (note) onDomWrite(() => (note.dataset.ingressUnconfirmed !== undefined ? note.remove() : clearActions(note, bubbleOf(id)), true));
        onSentAgain(id);
    }

    // Without its actions a pending saved note is the quiet tick again (placeIngressNote).
    function clearActions(note, bubble = null) {
        for (const button of note.querySelectorAll('[data-unconfirmed-action]')) button.remove();
        placeIngressNote(bubble, note);
    }

    // The running host's own fact on the row (dispatched, or pending) ends every doubt its bubble wears, whoever drew it and
    // whether or not a saved tick followed: the delivery doubt with its "Send as new", a "Not confirmed" note with its
    // actions, and the actions of a pending note. Nothing of the warning outlives the fact it was about.
    function clearDoubt(bubble) {
        let changed = false;
        for (const note of [...bubble.querySelectorAll('[data-ingress-unconfirmed]')]) { note.remove(); changed = true; }
        for (const note of [...bubble.querySelectorAll('[data-ingress-saved]')]) {
            if (note.dataset.ingressSaved === 'unconfirmed') { note.remove(); changed = true; }
            else if (note.querySelector('[data-unconfirmed-action]')) { clearActions(note, bubble); changed = true; }
        }
        return changed;
    }

    function action(kind, onClick) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'btn btn-default btn-sm';
        button.dataset.unconfirmedAction = kind;
        button.textContent = actionWords(kind);
        if (kind === 'send_as_new') button.setAttribute('aria-label', asNewLabel());
        button.addEventListener('click', onClick);
        return button;
    }

    // Prepares the composer with the owner's own words, and the quote of selected words or of a letter's part, and sends
    // nothing: the saved row stays as it is, and the owner reads, edits and sends (or does not) from the composer. Short
    // visible words so the sentence and its actions share one row on a phone; the name stays whole.
    function sendAsNew(bubble, reply, id = '') {
        const words = () => bubble.querySelector('.message')?.textContent || '';
        // Words the composer took are the owner's next message: what the copy still owed its sender goes with them.
        return action('send_as_new', () => {
            if (compose(words(), reply?.excerpt || reply?.letter_part ? reply : null) === true && id) onGivenUp(id);
        });
    }

    // The doubt on its bubble, or a pending saved note after a disconnect, gains the two actions; a quote of selected
    // words or of a letter's part, which left the composer when it was sent, a third that brings words and quote back.
    function mark(id, bubble) {
        const entry = frames.get(id);
        if (entry?.deliveryUnknown) return doubtDelivery(bubble, entry.reply?.reply_to, id);
        const saved = bubble.querySelector('[data-ingress-saved]');
        let note = saved || bubble.querySelector('[data-ingress-unconfirmed]');
        if (!frames.has(id) || saved?.dataset.ingressSaved === '' || note?.querySelector('[data-unconfirmed-action]')) return false;
        if (!note) {
            note = document.createElement('div');
            note.className = 'msg-pending';
            note.dataset.ingressUnconfirmed = '';
            note.textContent = doubtWords(false);
            bubble.insertBefore(note, bubble.querySelector('.msg-time'));
        }
        const { frame, reply } = frames.get(id);
        const again = frame.reply_to?.letter_part ? reply?.reply_to
            : frame.reply_excerpt ? reply?.reply_to || { address: frame.reply_to, excerpt: frame.reply_excerpt } : null;
        note.append(action('retry', () => retry(id, note)),
            ...(compose && again ? [sendAsNew(bubble, again, id)] : []),
            action('discard', () => { forget(id); onGivenUp(id); onDomWrite(() => (clearActions(note, bubble), true)); }));
        placeIngressNote(bubble, note);  // a pending saved note with actions is a row again
        return true;
    }

    // Saved by a host process that has since ended: what it did with the row is unknown, and nothing replays it.
    // The one honest next step is a NEW message (`sendAsNew`).
    function doubtDelivery(bubble, reply, id = '') {
        let note = bubble.querySelector('[data-ingress-saved]');
        if (!note) {
            note = Object.assign(document.createElement('div'), { className: 'msg-pending' });
            bubble.insertBefore(note, bubble.querySelector('.msg-time'));
        }
        bubble.querySelector('[data-ingress-unconfirmed]')?.remove();
        clearActions(note);
        note.dataset.ingressSaved = 'unconfirmed';
        note.textContent = doubtWords(true);
        if (compose) note.append(sendAsNew(bubble, reply, id));
        placeIngressNote(bubble, note);
        return true;
    }

    // Every still-held message (or only `ids`) whose bubble is in the feed: a plain saved mark ends it; anything else offers the actions.
    // A copy whose word lapsed leaves the feed first instead (`withdraw`), so it offers nothing.
    function unsettle(ids = [...frames.keys()]) {
        sweep();
        for (const id of ids) {
            const bubble = frames.has(id) && bubbleOf(id);
            if (!bubble) continue;  // settled meanwhile, or not in the feed now: still unsaved, the frame stays
            if (!frames.get(id).deliveryUnknown && bubble.querySelector('[data-ingress-saved]')?.dataset.ingressSaved === '') forget(id);
            else if (!frames.get(id).queued) onDomWrite(() => mark(id, bubble));  // the socket's own queue still holds a queued one
        }
    }

    return {
        track(frame, { views = [], ts = '', queued = false, reply } = {}) {
            if (isPanicFrame(frame)) return;
            const id = String(frame?.client_message_id || '');
            if (!id) return;
            frames.set(id, { frame, reply, views: attachmentViews(views), ts, queued });
            persist();
        },
        /** The socket's offline queue wrote (or dropped) a queued frame: from now on it is this tab's to offer again. */
        flushed(id) {
            const entry = frames.get(String(id || ''));
            if (entry) entry.queued = false;
        },
        /** The host's saved row for an id (its echo or history) ends a doubt once dispatch is confirmed.
         *  `ingress_pending` keeps the frame waiting for that fact. A saved row of a host process that
         *  has since ended (neither dispatch fact) ends it in a delivery doubt. */
        settle(row) {
            const id = String(row?.client_message_id || '');
            if (row?.role !== 'user' || row.ingress_accepted !== true) return;
            proven.delete(id);  // the host's own word on the row now speaks for its bubble
            if (!frames.has(id)) return;
            const entry = frames.get(id), bubble = bubbleOf(id);
            if (row.ingress_dispatched === true) {
                forget(id);
                if (bubble) onDomWrite(() => clearDoubt(bubble));
            } else if (row.ingress_pending === true) {
                // The running host took it and still owes dispatch: the frame waits for its confirmation,
                // and a reload's first read that shows it so has answered for the kept copy (no doubt from `reconcile`).
                entry.restored = false;
                if (entry.deliveryUnknown) {
                    entry.deliveryUnknown = false;
                    persist();
                }
                if (bubble) onDomWrite(() => clearDoubt(bubble));
            } else {
                // A saved row of an ended host is a fact of the receipt, kept with the frame whether or not its bubble is in
                // the feed now. Drawn on the bubble when there is one; without it the frame stays `restored` (a kept copy
                // the first read has not yet reconciled), so `reconcile` shows its bubble again with the doubt, and any
                // later `unsettle` or replay of the row draws it.
                entry.deliveryUnknown = true;
                entry.reply = { ...entry.reply, reply_to: row.reply_to || entry.reply?.reply_to };
                if (bubble) entry.restored = false;
                persist();
                if (bubble) onDomWrite(() => doubtDelivery(bubble, entry.reply.reply_to, id));
            }
        },
        /** The socket closed or a frame was refused: every still-unsaved sent message in the feed says so. */
        unsettle,
        /** The host refused a frame (`initialization_notice`): the one it names, or every held one, says so (`unsettle`).
         *  A Send again its acceptance refused because it no longer confirms the room the copy's word named (typed
         *  `reason_code`, gateway/ws.py) first loses that word: the copy leaves the feed, kept for the next fresh word.
         *  A message sent as new work on a model choice that changed elsewhere (`CHOICE_CHANGED`) stops naming it and,
         *  where the composer can take its words, returns to it (`unchoose`).
         *  Any other refusal (a busy store, no socket) leaves it offered as before. */
        refused(notice) {
            const id = String(notice?.client_message_id || '');
            if (id && notice.reason_code === ROOM_WORD_LAPSED && proven.has(id)) withdraw(id);
            if (id && notice.reason_code === CHOICE_CHANGED) unchoose(id);
            unsettle(id ? [id] : undefined);
        },
        /** What a disconnect now puts in doubt: the held messages the socket has written (a queued one is the queue's). */
        written: () => [...frames].filter(([, entry]) => !entry.queued && !entry.deliveryUnknown).map(([id]) => id),
        /** After a reload's first history read, or a failed one on a word that can lapse (`word`): a kept message it did
         *  not settle (nor show `ingress_pending`) shows its bubble again from the kept words and views if the read did
         *  not, then its doubt. A message this page sent while that read was pending is not in doubt: the read predates it. */
        reconcile(show, word = null) {
            const kept = [...frames].filter(([, entry]) => entry.restored);
            for (const [id, entry] of kept) {
                if (!bubbleOf(id)) show(entry);
                entry.restored = false;
                if (word) proven.set(id, { word, bubble: bubbleOf(id), asking: false });
            }
            unsettle(kept.map(([id]) => id));
        },
        /** The word shown copies stand on may have lapsed: those it no longer holds leave the feed, kept (`withdraw`). */
        withdraw: sweep,
        /** The room's canonical read now stands for the copies shown on a word: they act like any other kept copy. */
        canonicalRead() { proven.clear(); },
        /** Whether a copy this tab kept for a reload still waits for a reconcile. */
        get unreconciled() { return [...frames.values()].some(entry => entry.restored); },
        get count() { return [...frames.values()].filter(entry => !entry.deliveryUnknown).length; },
        /** Room teardown: this instance forgets; the tab's kept copies stay for the room's next instance. */
        release() { frames.clear(); proven.clear(); globalThis.removeEventListener?.('ouro:panic', onPanic); },
    };
}
