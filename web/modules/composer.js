// The Main and Project composer (docs/DESIGN.md "Controls and editable choices", "Composer owner controls",
// "Chat attachments"): its markup inside the room's input dock, the message field (its growth, Enter, the input
// recall and the room's draft), the room's Model, Subagents, Context and Effort capsules with their readback, the "+"
// menu (Attach file first, then the sections later controls set), the voice and chips slots, the staged attachments with
// their paste and drop routes, and the send path that turns the draft into the owner's frame. Skills' "+" items and
// chips follow the live contributions (composer_plus.js, composer_chips.js). The room (chat.js) mounts the markup,
// namespaces its ids and shows in its feed what was sent. After a pick of another model in this window the next
// message goes as new work on it: Send and the empty field say so before the press (`syncSendWord`), and the frame
// names the saved choice (`new_work`), never a model.
import { bindComposerFileTargets, cleanupUploadedAttachments } from './chat_media.js';
import { composerText, createComposerAttachments } from './chat_attachments.js';
import { bindScrollFade } from './scroll_fade.js';
import { loadChatInputHistory, saveChatInputHistory, sendPanic } from './chat_activity.js';
import { ownerCommand } from './owner_commands.js';
import { isPanicFrame } from './panic.js';
import { clientSurfaceField } from './client_surface.js';
import { apiClient, apiFetch } from './api_client.js';
import { bindEnterSubmit, bindMenu } from './ui_interactions.js';
import { controlIcon, fluentIcon } from './page_icons.js';
import { renderMobileNavToggle } from './page_header.js';
import { createComposerOwnerControls } from './composer_owner_controls.js';
import { attachChatInputSizing, revealCaret } from './chat_input_sizing.js';
import { showToast } from './toast.js';
import { haptic } from './haptics.js';
import { setResult } from './ui_primitives.js';
import { fmt, tr, translateString } from './i18n.js';
import { bindComposerPlus } from './composer_plus.js';
import { bindComposerChips } from './composer_chips.js';
import { bindVoiceControls } from './voice_controls.js';
import { bindConversationControls } from './conversation_controls.js';
import { draftPlace, flySent } from './send_flight.js';
import { createSavedDraft } from './composer_draft.js';

const CHAT_DRAFT_VERSION_KEY = 'ouro_chat_draft_version';
const CHAT_INPUT_HISTORY_KEY = 'ouro_chat_input_history';
const MESSAGE_PLACEHOLDER = 'Message Ouroboros...';
/** Said once when another window changed the room's model after a pick here: nothing goes out on either model. */
export const NEW_WORK_CHANGED = 'The model here was changed in another window, so nothing was sent. Check the model, then send.';
/** Said when Send waited for a change of the room's Model, Effort, Context or Subagents that did not land: the owner
 *  cancelled it, or its save was refused (that control's own notice says which). Nothing went out. */
export const SETTINGS_NOT_SAVED = 'A change here was cancelled or not saved, so nothing was sent. Check it, then send.';
// The host icons a "+" item may name (`icon`); other names draw from the control glyphs a skill may name.
const PLUS_ICONS = {
    attach: fluentIcon('attach', 16, 'regular'),
    search: fluentIcon('search', 16, 'regular'),
};

/** The composer inside the room's `.chat-input-wrap`; chat.js mounts it and namespaces its `chat-*` ids in a Project.
 * The field (`.chat-field`) is one object: a staged reply's strip (chat_reply.js puts it before the text row), a failed
 * Send's line (empty until then) and the text row with "+", the words, the mic slot and Send. The words' box also holds
 * what the field says while a file is dragged over the window (window_file_drop.js writes it). */
export function composerMarkup() {
    return `
                <div id="chat-attachment-preview" class="chat-attachment-preview scroll-fade-y scroll-fade-x"></div>
                <div class="chat-toolbar-row">
                    ${renderMobileNavToggle()}
                    <div class="chat-model-mode" id="chat-model-mode"></div>
                    <div class="chat-subagents-mode" id="chat-subagents-mode"></div>
                    <div class="chat-context-mode" id="chat-context-mode" data-context-mode="max"></div>
                    <span class="chat-composer-chips" data-composer-chips hidden></span>
                </div>
                <div class="chat-field">
                    <p class="ui-status chat-send-failure scroll-fade-y" id="chat-send-failure" role="alert"></p>
                    <div class="chat-text-row">
                        <button class="chat-plus-btn ui-hit-area" id="chat-plus" type="button" data-composer-plus aria-label="More actions" aria-haspopup="menu" aria-expanded="false" title="More actions">
                            ${fluentIcon('add', 18, 'regular')}
                        </button>
                        <input type="file" id="chat-file-input" class="chat-file-input-hidden" accept="*/*" multiple>
                        <div class="chat-text-box">
                            <textarea id="chat-input" placeholder="${MESSAGE_PLACEHOLDER}" rows="1" autocorrect="on" autocapitalize="sentences" spellcheck="true"></textarea>
                            <span class="chat-drop-hint" aria-hidden="true" data-i18n-skip></span>
                        </div>
                        <span class="chat-voice-slot" data-composer-voice hidden></span>
                        <div class="chat-send-group">
                            <button class="chat-send-inline ui-hit-area" id="chat-send" title="Send message">Send</button>
                        </div>
                    </div>
                </div>`;
}

const keepFocus = (event) => event.preventDefault();

/**
 * The composer's "+" menu (docs/DESIGN.md "Composer owner controls"): `hostItems` first (Attach file), then the
 * sections later controls set, each under its label. Items are `{key, label, title, icon, disabled, onSelect}`.
 * The shared menu sheet outside every clipping parent: Enter or Space on "+" opens it with focus on the first item,
 * arrows move, Esc closes and returns focus. A pointer (a tap, a click) from elsewhere opens it and chooses from it
 * without taking the focus, so a phone typing in the field keeps its keyboard and the composer stays under the menu.
 */
export function createPlusMenu({ button, hostItems = [] }) {
    const doc = button.ownerDocument;
    let sections = [];
    let current = null;  // { menu, binding }
    // While a file drag lights the field (window_file_drop.js), its words stand on a line of their own above a typed
    // draft, the field risen by it (style.css): an open menu keeps clear of them, and comes back to "+" at the end.
    const words = button.parentElement?.querySelector?.('.chat-drop-hint');
    const keepClear = () => (words?.closest?.('.drag-active') ? words : null);

    function item(spec) {
        const node = doc.createElement('button');
        node.type = 'button';
        node.className = 'chat-plus-item';
        node.setAttribute('role', 'menuitem');
        node.dataset.plusItem = String(spec.key || '');
        if (spec.title) node.title = String(spec.title);
        // A chip listed here (composer_chips.js) is described by its skill's answer, or in words it said itself.
        if (node.dataset.plusItem.startsWith('chip:')) node.setAttribute('data-i18n-skip-attrs', '');
        node.disabled = Boolean(spec.disabled);
        if (spec.icon) {
            const icon = doc.createElement('span');
            icon.className = 'chat-plus-icon';
            icon.setAttribute('aria-hidden', 'true');
            icon.innerHTML = PLUS_ICONS[spec.icon] || controlIcon(spec.icon, 16);
            node.append(icon);
        }
        const label = doc.createElement('span');
        label.textContent = String(spec.label || '');
        node.append(label);
        node.addEventListener('mousedown', keepFocus);
        node.addEventListener('click', (event) => {
            event.stopPropagation();
            close();
            spec.onSelect?.();
        });
        return node;
    }

    function group(section) {
        const node = doc.createElement('div');
        node.className = 'chat-plus-group';
        node.setAttribute('role', 'group');
        node.dataset.plusSection = String(section.key || '');
        if (section.label) {
            node.setAttribute('aria-label', String(section.label));
            const heading = doc.createElement('div');
            heading.className = 'chat-plus-label';
            heading.setAttribute('aria-hidden', 'true');
            heading.textContent = String(section.label);
            if (node.dataset.plusSection.startsWith('skill:')) {  // under a skill's name (composer_plus.js), never a word of the page
                node.setAttribute('data-i18n-skip-attrs', '');
                heading.setAttribute('data-i18n-authored', '');
            }
            node.append(heading);
        }
        node.append(...section.items.filter(Boolean).map(item));
        return node;
    }

    function open({ focus = true } = {}) {
        if (current) return;
        const menu = doc.createElement('div');
        menu.className = 'ui-popup chat-plus-menu';
        menu.setAttribute('role', 'menu');
        menu.setAttribute('aria-label', button.getAttribute('aria-label') || 'More actions');
        menu.append(...hostItems.map(item),
            ...sections.filter((section) => section?.items?.length).map(group));
        doc.body.append(menu);
        button.setAttribute('aria-expanded', 'true');
        // Opened by a pointer, focus stays in the field: Esc still closes the menu, and only the menu.
        const onKey = (event) => {
            if (event.key !== 'Escape' || menu.contains(doc.activeElement)) return;
            event.preventDefault();
            event.stopPropagation();
            binding.close({ reason: 'escape' });
        };
        let lights = null;
        const binding = bindMenu(menu, { anchor: button, align: 'start', initialFocus: focus, keepClear, onClose: () => {
            lights?.disconnect();
            doc.removeEventListener('keydown', onKey, true);
            menu.remove();
            button.setAttribute('aria-expanded', 'false');
            if (current?.menu === menu) current = null;
        } });
        doc.addEventListener('keydown', onKey, true);
        // The light's words take their line above a typed draft and the field grows by it; words dictated or pasted
        // meanwhile grow the draft under them, and the light's end takes the line away: while open, the menu takes its
        // place again at each change of the text row's size.
        const line = words?.closest?.('.chat-text-row');
        const Watch = doc.defaultView?.ResizeObserver;
        if (line && Watch) {
            lights = new Watch(() => binding.reposition());
            lights.observe(line, { box: 'border-box' });
        }
        current = { menu, binding };
    }

    function close() {
        current?.binding.close({ restoreFocus: true, reason: 'action' });
    }

    button.addEventListener('mousedown', keepFocus);
    // A keyboard press (Enter, Space) is a click without a pointer count; it, or a press on a focused "+", moves
    // focus into the menu.
    button.addEventListener('click', (event) => (current ? close()
        : open({ focus: !event.detail || doc.activeElement === button })));

    return {
        /** Replace the sections after the host's items: `[{key, label, items: [{key, label, title, icon, disabled,
         *  onSelect}]}]`. The next opening shows them; an open menu keeps the list it opened with. */
        setSections(next) {
            sections = Array.isArray(next) ? next : [];
        },
        open,
        close,
        destroy: close,
    };
}

/**
 * Wires one room's composer once chat.js has mounted `composerMarkup()` and namespaced its ids. `byId(suffix)`
 * resolves a namespaced id; `page` is the room (the drop target and the capsules' docking box); `ws` the shared
 * socket; `replies` the room's reply controller, whose reference rides the frame; `storeKey(base)` the room's
 * storage key; `durableDraft` requires a proven profile. `refreshState()` re-reads settings, `openSettings(tab)` opens a
 * Settings tab (the Subagents capsule's way to Agents, the Model capsule's to Accounts), `onLayout()` re-measures
 * the room's dock, `onSent({ text, frame, result, views })` shows an accepted send in the feed and returns the row it
 * added (the sent draft rises into it, send_flight.js), and `readingBack()`
 * says whether the owner's own gesture took the room off its newest row (the phone fold reads it: composer_fold.js).
 */
export function createComposer({ page, byId, ws, replies, chatSessionId, isMain, chatId, projectId, storeKey,
    durableDraft = false, refreshState, openSettings = null, onLayout, onSent, readingBack, waiting }) {
    const input = byId('input');
    const sendBtn = byId('send');
    const plusBtn = byId('plus');
    const fileInput = byId('file-input');
    const failure = byId('send-failure');
    let destroyed = false, cognitionRead = false;
    let ownerControls = null;  // the room's capsules, made below: the Send word asks its Model before then too
    // A Panic attempt (chat_activity.js raises ouro:panic once its frame is sent) ends this page's own
    // work: an ordinary send or retry begun before it stops at its next await and never resumes,
    // whatever the socket does later. A Send the owner makes afterwards is a new submission. The
    // branch below still sends Panic first — never delayed, never altered.
    let panicGeneration = 0;
    const onPanicStop = () => { panicGeneration += 1; };
    globalThis.addEventListener?.('ouro:panic', onPanicStop);
    const versionKey = storeKey(CHAT_DRAFT_VERSION_KEY);
    const newVersion = () => globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
    const savedDraft = createSavedDraft({ storeKey, durable: durableDraft });
    let draftVersion = newVersion();
    let textEdits = 0;
    let savedUploads;
    try {
        const kept = sessionStorage.getItem(versionKey);
        if (kept?.startsWith('{')) {
            const { version, uploads } = JSON.parse(kept);
            if (typeof version === 'string' && version && Array.isArray(uploads)) {
                draftVersion = version;
                savedUploads = uploads;
            }
        }
    } catch {}
    function keepDraftVersion(sent = false) {
        try {
            const uploads = attachments.uploads;
            if (sent || uploads.length) sessionStorage.setItem(versionKey, JSON.stringify({ version: draftVersion, uploads }));
            else sessionStorage.removeItem(versionKey);
        } catch {}
    }
    function invalidateDraft() {
        draftVersion = newVersion();
        keepDraftVersion();
    }
    function changeComposition() {
        clearFailure();
        savedDraft.fork(input.value);
        invalidateDraft();
        syncSendWord();  // a staged or dropped Reply changes what Send would do
    }

    // A Send that failed and can be tried again says so on the field's own line, above its text row and below a staged
    // reply, at any height of the room (DESIGN "Status and chips", its channels): the words and files stay for Send to
    // try again, the focus and the keyboard stay where they were, and the field names the line as its state. Words the
    // line cannot show at once scroll in it (style.css), each failure from its first word. The next attempt, an edit, a
    // staged or dropped Reply or file, or the room's end clears it. A Send the owner made that did not go through
    // (`felt`) is felt once inside Telegram, as an error toast is (haptics.js `error`); a message held back by another
    // window's change, or by a settings save whose own notice already spoke, is not felt again.
    function sendFailed(words, { felt = false } = {}) {
        if (!failure) return;
        if (felt) haptic('error');
        input.closest('.chat-text-row')?.before(failure);
        setResult(failure, { text: words, tone: 'danger' });
        failure.scrollTop = 0;
        describeField(true);
    }
    function clearFailure() {
        if (!failure?.textContent) return;
        setResult(failure, {});
        describeField(false);
    }
    // The failure's line joins what the field announces (a staged reply's quote, chat_reply.js) and leaves it again.
    function describeField(failed) {
        const ids = (input.getAttribute('aria-describedby') || '').split(/\s+/).filter((id) => id && id !== failure.id);
        if (failed) ids.push(failure.id);
        if (ids.length) input.setAttribute('aria-describedby', ids.join(' '));
        else input.removeAttribute('aria-describedby');
    }

    // Staged files, their thumbnails and object URLs, and the upload on Send ("+" waits while it runs).
    const attachments = createComposerAttachments({ preview: byId('attachment-preview'), attachBtn: plusBtn, fileInput,
        input, showToast, onChange: changeComposition, onLayout: () => requestAnimationFrame(() => onLayout()) });
    // Staged badges scroll inside their own bounded strip when many files wait, in rows or, in a short keyboard room,
    // one sideways row (style.css); the cue follows them on either axis.
    const attachmentPreview = byId('attachment-preview');
    let disposePreviewFade = () => {};
    if (attachmentPreview) disposePreviewFade = bindScrollFade(attachmentPreview, { axis: 'both' });
    // A failed Send's words past its line's height wear the same cue where more waits, and only while they do is the
    // line a keyboard stop of its own (WebKit gives a scrolling box none), still the field's alert and description.
    const disposeFailureFade = bindScrollFade(failure, { stop: true });
    // A tap on that line over a phone's keyboard leaves the field its focus and the keyboard up, as × does
    // (chat_attachments.js); a drag still scrolls it, and with no such keyboard a press still selects its words.
    failure?.addEventListener('mousedown', (event) => {
        const doc = input.ownerDocument;
        if (event.button === 0 && doc?.activeElement === input && doc.body?.classList.contains('keyboard-open')) {
            event.preventDefault();
        }
    });

    // Search this chat is the pointer's way to the room's search (Ctrl+F or Cmd+F on a keyboard; chat_search.js).
    const plusMenu = createPlusMenu({ button: plusBtn, hostItems: [
        { key: 'attach', label: 'Attach file', icon: 'attach', onSelect: () => fileInput.click() },
        ...(replies?.search ? [{ key: 'search', label: 'Search this chat', icon: 'search', onSelect: () => replies.search.open() }] : []),
    ] });

    // Local-only staging avoids orphan uploads and fast-send races.
    fileInput.addEventListener('change', () => {
        const files = Array.from(fileInput.files || []);
        fileInput.value = '';
        attachments.stage(files);
    });

    const releaseFileTargets = bindComposerFileTargets({ page, inputArea: byId('input-area'), input,
        hint: page.querySelector('.chat-drop-hint'), isMain, stagePendingFiles: attachments.stage,
        paste: { onPasting: holdForPaste, onFailure: sendFailed, insertText: (...args) => composer.insertAtCursor(...args) } });

    const inputHistory = loadChatInputHistory(sessionStorage, CHAT_INPUT_HISTORY_KEY);
    let inputHistoryIndex = inputHistory.length;
    let inputDraft = '';
    let inputHistorySeededFromServer = false; // set true only after a successful server-side recall seed

    function rememberInput(text) {
        if (!text) return;
        if (inputHistory[inputHistory.length - 1] !== text) inputHistory.push(text);
        saveChatInputHistory(sessionStorage, CHAT_INPUT_HISTORY_KEY, inputHistory);
        inputHistoryIndex = inputHistory.length;
        inputDraft = '';
    }

    // The first successful history read seeds the recall with the room's own sent words.
    function seedInputHistory(messages) {
        if (inputHistorySeededFromServer) return;
        const serverTexts = [];
        for (const msg of messages) {
            if (msg.role !== 'user' || msg.declared_author) continue; // the host's program signature outranks the skin
            const text = (msg.text || '').trim();
            if (text) serverTexts.push(text);
        }
        const deduped = [...new Set([...serverTexts, ...inputHistory].reverse())].reverse();
        inputHistory.length = 0;
        inputHistory.push(...deduped.slice(-50));
        saveChatInputHistory(sessionStorage, CHAT_INPUT_HISTORY_KEY, inputHistory);
        inputHistoryIndex = inputHistory.length;
        inputHistorySeededFromServer = true;
    }

    // Text height is capped by chat_input_sizing.js.
    const inputSizing = attachChatInputSizing(input, { followCaret: true });
    function resizeChatInput() {
        inputSizing.sync();
        onLayout();
    }

    function restoreInputHistory(step) {
        if (!inputHistory.length) return;
        if (step < 0) {
            if (input.selectionStart !== 0 || input.selectionEnd !== 0) return;
            if (inputHistoryIndex === 0 && input.value === inputHistory[0]) return;
            if (inputHistoryIndex === inputHistory.length) inputDraft = input.value;
            inputHistoryIndex = Math.max(0, inputHistoryIndex - 1);
            input.value = inputHistory[inputHistoryIndex] || '';
        } else {
            if (input.selectionStart !== input.value.length || input.selectionEnd !== input.value.length) return;
            if (inputHistoryIndex === inputHistory.length) return;
            inputHistoryIndex = Math.min(inputHistory.length, inputHistoryIndex + 1);
            input.value = inputHistoryIndex === inputHistory.length ? inputDraft : (inputHistory[inputHistoryIndex] || '');
        }
        onInput();
        const cursor = input.value.length;
        input.setSelectionRange(cursor, cursor);
    }

    async function sendMessage() {
        const draftValue = input.value;
        let text = draftValue.trim();
        if (isPanicFrame({ type: 'chat', content: text })) {
            // Emergency input precedes settings saves, uploads and their disabled Send state.
            const frame = { type: 'chat', content: text, ...clientSurfaceField() };
            const sentEdit = textEdits;
            sendPanic({ ws, frame, onAccepted: () => {
                // Only the accepted command text is consumed. Replies, files and
                // any newer edit belong to the next message.
                if (input.value !== draftValue || textEdits !== sentEdit) return;
                savedDraft.clearTab(draftValue);
                if (destroyed) return;
                input.value = inputDraft = '';
                inputHistoryIndex = inputHistory.length;
                invalidateDraft();
                resizeChatInput();
            } });
            return;
        }
        if (sendBtn.disabled) return;  // guard against Enter re-entry during async upload
        clearFailure();  // this attempt's own result says what happened now
        const generation = panicGeneration, stopped = () => destroyed || generation !== panicGeneration;
        // Submit owns one draft, even if the next draft is made during a save or upload.
        const version = draftVersion, sentEdit = textEdits, revision = savedDraft.revision(), reply = replies.echoRow();
        const staged = replies.frameField(reply?.reply_to || null);
        const files = attachments.snapshot(), hasAttachments = files.length > 0;
        if (!text && !hasAttachments) return;
        // The model the capsule shows as Send is pressed, before a settings save or upload: the host gives an
        // original to that model only (another window may move the room's model meanwhile).
        const shownRecipient = hasAttachments ? ownerControls.model?.shownRoute() || null : null;
        if (ownerControls.hasPendingSave()) {  // the room's settings land before the next message
            setSendBusy(true, 'Saving');
            let saved = false;
            try { saved = await ownerControls.pendingSave(); } finally { setSendBusy(false); }
            // A change that did not land stops the message, and the field says so at once whatever room the page's
            // notices have; after a Panic attempt or the room's end it says nothing.
            if (!saved) {
                if (!stopped()) sendFailed(tr('chat.settings_not_saved', SETTINGS_NOT_SAVED));
                return;
            }
        }
        // Each await can be crossed by a Panic attempt or the room's end: the submitted message
        // stops before further sending, and the newer draft made meanwhile stays untouched.
        if (stopped()) return;
        // A pick of another model in this window sends this message as new work on it: the frame names the saved
        // choice and the host assigns the model. The same reading as the Send word (`newWorkFor`), from the Reply this
        // submit took. Plain words wait when another window moved the room's model meanwhile; a Reply never does,
        // because the host may give it to its work whatever the pick became.
        const newWork = ownerControls.model?.newWork;
        const picked = newWorkFor(text, reply?.reply_to);
        if (picked?.changed && !picked.quoted) {  // the draft stays, nothing goes on either model
            newWork.drop();
            sendFailed(tr('chat.new_work_changed', NEW_WORK_CHANGED));
            return;
        }
        let uploadedAttachments = [];
        if (hasAttachments) {
            // Upload at Send; offline queuing orphans files.
            if (ws.ws?.readyState !== WebSocket.OPEN) {
                sendFailed('Cannot attach file while offline. Reconnect and try again.', { felt: true });
                return;
            }
            setSendBusy(true, files.length > 1 ? 'Uploading files' : 'Uploading');
            try {
                // A Panic attempt or the room's end stops the batch before its next file starts.
                uploadedAttachments = await attachments.upload(() => !stopped() && ws.ws?.readyState === WebSocket.OPEN, files);
            } catch (e) {
                await cleanupUploadedAttachments(e.uploaded || []);
                // What a server answered stays as it said it; the page's own sentence translates.
                if (!stopped()) sendFailed(fmt('Upload error: {reason}', { reason: e.status === undefined ? { own: e.message } : e.message }), { felt: true });
                return;  // staged files and their previews remain so the user can retry
            } finally {
                setSendBusy(false);
            }
            // Model sees file names; a host command stays exact, bubbles use server views.
            text = composerText(text, uploadedAttachments.map((item) => item.view?.name || item.display_name));
        }
        if (!text) return;
        if (stopped()) {
            await cleanupUploadedAttachments(uploadedAttachments.filter(item => !item.reused));
            return;
        }
        const frame = {
            type: 'chat',
            content: text,
            sender_session_id: chatSessionId,
            ...(isMain ? {} : { chat_id: chatId }),
            ...(projectId ? { project_id: projectId } : {}),
            // Structured metadata rides the frame: model staging and native image blocks.
            ...(hasAttachments ? { attachments: uploadedAttachments.map(({ filename, display_name, mime }) => ({ filename, display_name, mime })) } : {}),
            ...staged,
            ...(picked ? { new_work: picked.token } : {}),
            ...(shownRecipient ? { attachment_recipient: shownRecipient } : {}),
            ...clientSurfaceField(),
        };
        const requireConnection = hasAttachments;
        const result = ws.send(frame, requireConnection ? { queue: false } : undefined);
        if (result?.status !== 'sent' && (requireConnection || result?.status !== 'queued')) {
            sendFailed(requireConnection ? 'Connection lost before send. Reconnect and try again.' : 'Message not sent.', { felt: true });
            await cleanupUploadedAttachments(uploadedAttachments.filter(item => !item.reused));
            return;
        }
        if (picked) newWork.sent(result.clientMessageId, picked.token);  // the host's word says whether it was spent
        // Fly from the sent draft, not the one that took its place during an await.
        const current = !destroyed && version === draftVersion && input.value === draftValue;
        const draft = current ? draftPlace(input.closest('.chat-field'), input) : null;
        rememberInput(text);
        // Keep a staged next composition's own backing. A fork of borrowed words has its own tab
        // buffer already; the older Send consumes only the revision it originally took.
        if (current || textEdits !== sentEdit || savedDraft.revision() !== revision) savedDraft.release(revision);
        if (current) {
            // The socket or its queue took the frame: the field is free for the next message. What was sent (words, quote,
            // files, id) waits in its bubble's unconfirmed row (`onSent`), where Send again and Send as new find it.
            if (hasAttachments) attachments.clear();
            input.value = '';
            savedDraft.clearTab();
            invalidateDraft();
            replies.clear();
        } else if (hasAttachments) {
            // The submitted message went out with the files it snapshotted; the newer draft
            // keeps the badges the owner left in it. A badge the message just uploaded keeps
            // exactly its own ref — matched by its staged identity, never by list index, so a
            // removed or replaced badge cannot take another's — and so survives a reload.
            attachments.keepUploads(files, uploadedAttachments);
            keepDraftVersion(true);
        }
        syncSendWord();  // the emptied field (a command just sent, too) says what the next press does
        flySent({ from: draft, row: onSent({ text, frame, reply, result, views: uploadedAttachments.map((item) => item.view) }) });
    }

    // Send mode lives on DOM so CSS and click/Enter share one source.
    const sendGroup = page.querySelector('.chat-send-group');

    // Send waits while this draft is on its way, or while an image pasted into it is still being read; the send's own
    // word is said first. A conversation feature reads the same `data-busy`, so its Talk waits with Send.
    let sendingWord = '', pasting = false;
    function setSendBusy(busy, label = '') {
        sendingWord = busy ? label || 'Sending' : '';
        paintSendBusy();
    }
    /** A paste is read in a moment: its word stands in the button's present width, so nothing beside it moves (style.css). */
    function holdForPaste(active) {
        if (active) sendBtn.style.setProperty('--chat-send-held', `${sendBtn.getBoundingClientRect().width}px`);
        pasting = active;
        paintSendBusy();
    }
    function paintSendBusy() {
        const word = sendingWord || (pasting ? 'Pasting' : '');
        sendGroup.dataset.busy = word ? '1' : '0';
        sendGroup.dataset.pasting = word === 'Pasting' ? '1' : '0';  // a send under way keeps its own look
        sendBtn.disabled = Boolean(word);
        if (word) {
            sendBtn.textContent = word;
            sendBtn.title = word;
        } else syncSendWord(true);  // the busy word was this composer's own
    }

    // What these words with this staged Reply are sent as, read one way for the Send word and for the send itself:
    // null for an ordinary message, else the pick of another model made in this window. A host command is never new
    // work, and a Reply to a work's card or to a row inside it is that work's: it names no choice. Any other Reply is
    // `quoted`: only the host knows whether its row belongs to a work (`message_ingress.new_work_choice`), so it
    // names the choice and the host gives it to that work, or starts the new work when the row is a plain quote.
    // A letter's part is quoted too: its `task_id` is the work that wrote it, where a jump goes, maybe ended since.
    function newWorkFor(text, ref) {
        const picked = ownerControls?.model?.newWork.armed() || null;
        if (!picked || ownerCommand(text)) return null;
        if (!ref) return { ...picked, quoted: false };
        const ofWork = !ref.letter_part && (ref.task_id || String(ref.address || '').startsWith('task:'));
        return ofWork ? null : { ...picked, quoted: true };
    }
    // Send says `New task` only where that is certain; a Reply the host still has to place keeps `Send` and says both
    // outcomes in the empty field and the button's name. A pick another window overtook promises nothing: the press
    // says what happened (`NEW_WORK_CHANGED`).
    // The button and the empty field are shared: a conversation feature dresses Send as its own entry (Talk) and a
    // call writes its own words in the field. Their faces stand, title included; the composer writes over its own
    // words only (`retake`: its busy word just ended) and says its word again when the button or the field is handed
    // back as an ordinary one (`handedBack`). Its own words are read as written or as the page's language shows
    // them (the overlay rewrites them in place, i18n.js), so a word already shown is never written again.
    const SEND_WORDS = ['Send', 'New task'], FIELD_WORDS = [MESSAGE_PLACEHOLDER, 'New task...', 'Reply or new task...'];
    const shows = (node, shown, word) => shown === word || shown === translateString(word, node);
    function syncSendWord(retake = false) {
        if (destroyed || sendBtn.disabled) return;  // a busy word stands until its work ends
        const read = newWorkFor(input.value, replies.echoRow()?.reply_to);
        const picked = read?.changed ? null : read;
        const sure = Boolean(picked) && !picked.quoted;
        const word = sure ? 'New task' : 'Send';
        const face = sendBtn.textContent;
        if (retake || !face || SEND_WORDS.some((own) => shows(sendBtn, face, own))) {
            if (!shows(sendBtn, face, word)) sendBtn.textContent = word;
            const title = picked?.rules ? (sure ? tr('chat.send_new_by_rules', 'Send as a new task under your model rules')
                : tr('chat.send_reply_by_rules', 'Send the Reply: its work takes it, or it starts a new task under your model rules'))
                : sure ? fmt('Send as a new task on {model}', { model: picked.model })
                : picked ? fmt('Send the Reply: its work takes it, or it starts a new task on {model}', { model: picked.model }) : 'Send message';
            if (!shows(sendBtn, sendBtn.title, title)) sendBtn.title = title;
        }
        sendGroup.dataset.newWork = sure ? '1' : picked ? 'reply' : '0';
        // No longer than the ordinary words, so no state grows the field by a wrapped line (the capsule above names
        // the model; the button's name says it whole).
        const placeholder = sure ? 'New task...' : picked ? 'Reply or new task...' : MESSAGE_PLACEHOLDER;
        const field = input.placeholder;
        if (!shows(input, field, placeholder) && (!field || FIELD_WORDS.some((own) => shows(input, field, own)))) input.placeholder = placeholder;
    }
    const handedBack = typeof MutationObserver === 'function' ? new MutationObserver(() => syncSendWord()) : null;
    handedBack?.observe(sendBtn, { childList: true });
    handedBack?.observe(input, { attributes: true, attributeFilter: ['placeholder'] });

    // Each composer owns its room's Model, Subagents, Context and Effort settings.
    ownerControls = createComposerOwnerControls({ row: page.querySelector('.chat-toolbar-row'), box: page, byId, apiFetch, showToast,
        projectId, chatId, saveEffortRange: apiClient.ownerEffortRange,
        saveSubagentsMode: apiClient.ownerSubagentsMode, saveChatModel: apiClient.ownerChatModel,
        openSettings: (tab) => openSettings?.(tab), refreshState, onLayout, readingBack, waiting,
        modelDeps: { onNewWork: () => syncSendWord() } });

    // Rooms outside the bounded sidebar still read their settings.
    async function refreshProjectCognition() {
        if (destroyed || cognitionRead) return;
        cognitionRead = true;
        try {
            const room = await apiFetch(`/api/projects?chat_id=${encodeURIComponent(chatId)}`, { cache: 'no-store' });
            if (room.ok && !destroyed) ownerControls.syncState(await room.json());
        } catch { /* Preserve the last room value, never substitute Main. */ }
        finally { cognitionRead = false; }
    }

    sendBtn.addEventListener('click', () => sendMessage());
    // The send path admits Panic even while an ordinary upload/save disables Send.
    bindEnterSubmit(input, sendBtn, () => sendMessage());
    input.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowUp' && !e.shiftKey) {
            restoreInputHistory(-1);
        } else if (e.key === 'ArrowDown' && !e.shiftKey) {
            restoreInputHistory(1);
        }
    });

    // Only mount reads; no other window can paint into this field.
    const restored = !input.value && !ws.foreignProfile?.() && savedDraft.restore({
        ordinary: !replies.echoRow() && !savedUploads?.length,
    });
    if (restored) {
        input.value = inputDraft = restored;
        resizeChatInput();
    }
    attachments.restoreUploads(savedUploads);

    // Typing, and every change this module makes on another's behalf, keeps the recall's draft, the height and the
    // room's draft current.
    function onInput() {
        clearFailure();
        textEdits += 1;
        savedDraft.save(input.value);
        invalidateDraft();
        if (inputHistoryIndex === inputHistory.length) inputDraft = input.value;
        syncSendWord();  // a draft that begins a slash command is no new work
        resizeChatInput();
    }
    input.addEventListener('input', onInput);

    const composer = {
        input,
        // `setSections(sections)` adds items after Attach file; see createPlusMenu.
        plusMenu,
        // Empty and hidden until a control mounts into them: the dictation mic between the field and Send, and
        // contributed chips after the room's capsules.
        voiceSlot: page.querySelector('[data-composer-voice]'),
        chipsSlot: page.querySelector('[data-composer-chips]'),
        focus: () => input.focus({ preventScroll: true }),
        getDraft: () => input.value,
        invalidateDraft: changeComposition,
        /** Whether the composer took the words, with the quote (`ref`) that comes back beside them. `quiet`: nobody
         *  pressed for it (a refused message's words coming back), so only an empty composer takes them and one that
         *  cannot says nothing. */
        prepareNewMessage(words, ref, { quiet = false } = {}) {
            // A delivery doubt never borrows a draft's quote or files, or appends typed words under its own quote.
            if (sendBtn.disabled || attachments.count || replies.echoRow() || ((ref || quiet) && input.value)) {
                if (!quiet) showToast(tr('chat.send_as_new_draft', 'Finish or clear the current draft before using Send as new.'), 'info');
                return false;
            }
            if (ref) replies.start(ref);
            const draft = input.value.trimEnd();
            composer.setDraft(draft ? `${draft}\n\n${words}` : words);
            composer.focus();
            return true;
        },
        /** Replace the draft (it is kept for the room like typed words). */
        setDraft(text) {
            input.value = String(text ?? '');
            onInput();
            input.dispatchEvent?.(new Event('change', { bubbles: true }));
        },
        /** Insert words at the caret, or at the place the caller kept (`start`, `end`), replacing what is selected there,
         *  and leave the caret after them in the focused field, its line in sight: words put in mid-draft push it down
         *  past the field's end, where no edit of the reader's own would leave it. `focus: false` only adds them to the
         *  draft: the cursor is in use elsewhere, and an older WebKit moves it here with any selection set in the field. */
        insertAtCursor(text, { start = input.selectionStart ?? input.value.length, end = input.selectionEnd ?? start, focus = true } = {}) {
            const words = String(text ?? '');
            input.value = input.value.slice(0, start) + words + input.value.slice(end);
            if (focus) {
                input.focus({ preventScroll: true });
                input.setSelectionRange(start + words.length, start + words.length);
            }
            onInput();
            if (focus) revealCaret(input);
            input.dispatchEvent?.(new Event('change', { bubbles: true }));
        },
        // After a send, once the feed shows it: the emptied field's height and the room's dock.
        resize: resizeChatInput,
        remeasureInput: inputSizing.remeasureViewport,
        fit: () => ownerControls?.fit(),
        seedInputHistory,
        // The room's Model, Subagents, Context and Effort readback, from Main's state or the named Project.
        syncState(data) {
            ownerControls.syncState(data);
            if (projectId && !data?.projects?.some(project => project.id === projectId && project.cognition)) void refreshProjectCognition();
        },
        // A brief composer brighten when a task leaves the main chat for a project — a calm "you're free to start
        // something else" signal (P3). The CSS animation owns the duration; the class leaves with it, no timer.
        signalFreed() {
            const field = page.querySelector('.chat-field');
            field?.classList.add('chat-freed');
            field?.addEventListener('animationend', function done(event) {
                if (event.target !== field) return;  // a child's animation is not this cue
                field.classList.remove('chat-freed');
                field.removeEventListener('animationend', done);
            });
        },
        /** The host's saved row of an owner message, read from its echo or from history when the echo never came:
         *  taken as new work (`new_work`), the model choice its message named is spent; a Reply the host gave to its
         *  work leaves it waiting. Taken as new work by a host process that has since ended (neither dispatch fact),
         *  its delivery is not known: the choice stays with that message until its owner gives the copy up
         *  (`releaseNewWork`, from "Send as new"). A row of any other message changes nothing. */
        settleNewWorkRow(row) {
            if (row?.ingress_accepted !== true || !row.client_message_id) return;
            const spent = row.new_work === true;
            if (spent && row.ingress_dispatched !== true && row.ingress_pending !== true) return;
            ownerControls.model?.newWork.settled(row.client_message_id, spent);
        },
        /** The host refused message `id` because the model choice it named is no longer the room's. */
        refuseNewWork(id) { ownerControls.model?.newWork.refused(id); },
        /** The owner gave up that message's unconfirmed copy: the choice it named waits for a message again. */
        releaseNewWork(id) { ownerControls.model?.newWork.released(id); },
        /** Stage files as Attach file does: shown as the draft's badges, uploaded on Send (a window's crop,
         *  window_preview.js). */
        stageFiles: (files) => attachments.stage(Array.from(files || [])),
        // Unsendable client-side state: a pasted image still read, staged File objects or an upload in flight.
        hasPendingWork: () => pasting || attachments.count > 0 || attachments.busy,
        destroy() {
            destroyed = true;
            clearFailure();
            handedBack?.disconnect();
            globalThis.removeEventListener?.('ouro:panic', onPanicStop);
            for (const dispose of contributed) dispose();
            plusMenu.destroy();
            attachments.destroy();
            releaseFileTargets();
            disposePreviewFade();
            disposeFailureFade();
            ownerControls.destroy();
            inputSizing.dispose();
        },
    };
    const contributed = [bindComposerPlus({ composer }), bindComposerChips({ composer, menu: createPlusMenu }),
        bindVoiceControls({ composer }), bindConversationControls({ composer, page, chatId, ws: ws.socket || ws })];  // a call keeps its frames in a room away
    return composer;
}
