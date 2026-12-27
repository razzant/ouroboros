// The quote panel (docs/DESIGN.md "Replies"): the one component that shows another message inside a bubble.
// A reply shows one ellipsized line and has a button that jumps to the quoted message; with a cancel control it
// is the strip in the composer's field while the owner replies. A relay shows the owner's complete words (they ARE
// the instruction) clamped to six lines, with a real `Show all` control in its head; inside a relay note card it
// clamps to three lines and the card's `more`/`less` (chat_relay_deck.js) owns its expansion. The bar and the author
// line wear the QUOTED author's ink; the bubble around keeps its own voice. Every string is set as text: the
// quoted words are data, never markup.
import { currentLanguage, dictionaryRevision, fmt, tr, tx } from './i18n.js';
import { formatMsgTime, selectionInside } from './chat_activity.js';
import { attachmentViews } from './chat_attachments.js';
import { validExcerpt } from './chat_reply_excerpt.js';
import { ellipsize, fitText } from './text_fit.js';
import { bindScrollFade, replaceScrollFade } from './scroll_fade.js';
import { AWAY_ICON, fluentIcon } from './page_icons.js';

const ROLES = ['user', 'assistant', 'system'];
// The referenced row's kind as the host names it (CONTRACTS K5); anything else reads as a message.
const KINDS = ['message', 'work_card', 'question', 'completion', 'system'];
// A default author's word is chrome the whole chat shares: a bubble's sender line (chat_text_bubble.js), this quote, a
// search result (chat_search.js) and a call's card (skills/live_conversation/ui/call_card.js) read one lookup: the
// reader's stronger pin of this exact English, else the code shared with the other labels (`tx`). A name the host or
// the owner supplied never comes here.
export const DEFAULT_AUTHOR = { user: 'You', assistant: 'Ouroboros', system: 'System' };
export const DEFAULT_AUTHOR_CODE = { user: 'chat.sender.you', assistant: 'chat.sender.ouroboros', system: 'chat.sender.system' };
const ROOM_LABEL_KINDS = ['main', 'project'];
const DEFAULT_ROOM_LABEL = {
    main: () => tx('Main'),
    project: () => tr('project.reference.generic', 'Project'),
};
const CANCEL_ICON = fluentIcon('dismiss', 14, 'regular');
// The parts of a letter at its sender (peer_letter_card.js), each with whose words it holds and whether it names a question.
const LETTER_PARTS = { letter: {}, question: { peer: true, asked: true }, answered: { asked: true }, answer: { peer: true } };

const oneSpace = (value) => String(value ?? '').replace(/\s+/g, ' ').trim();
const QUOTE_SIGNATURES = new WeakMap();
// The ref exactly as the host gave it for a derived question quote, so a later in-place re-render
// (a dictionary change repaints only its tr/tx chrome) rebuilds this same quote: the author's label,
// the room's own name and the snippet are the host's data and never re-translate.
const QUOTE_REFS = new WeakMap();
const REPLY_LABELS = new WeakMap();
export const resayReplyLabel = (node) => REPLY_LABELS.get(node)?.() || false;
/** The default author word of `role` (user, assistant, system), or '' for any other role. `options` is `tx`'s. */
export const authorOf = (role, options = {}) => Object.hasOwn(DEFAULT_AUTHOR, role)
    ? tx(DEFAULT_AUTHOR[role], DEFAULT_AUTHOR_CODE[role], options) : '';
/** After the owner's name over a message they forwarded: whose words stand under it (`''`: its chat named nobody). */
export const forwardedWords = (from, options) => `· ${from ? fmt('forwarded from {name}', { name: from }, undefined, options)
    : tr('chat.forwarded', 'forwarded', 'forwarded', options)}`;
/** The host ref a derived question quote was built from, or null for any other quote. */
export const derivedQuoteRaw = (node) => QUOTE_REFS.get(node) || null;
const roomLabelOf = (ref) => (ref?.room_label_kind ? DEFAULT_ROOM_LABEL[ref.room_label_kind]() : ref?.room || '');

function node(tag, className, content) {
    const el = document.createElement(tag);
    el.className = className;
    if (content !== undefined) el.textContent = content;
    return el;
}

/** The first line of words as drawn (`askedWords`), cut at a word: what a reply quote shows. */
export function replyLine(words, limit = 160) {
    const line = String(words ?? '').split('\n').map(oneSpace).find(Boolean) || '';
    if (line.length <= limit) return line;
    const cut = line.slice(0, limit);
    return ellipsize(cut.slice(0, Math.max(cut.lastIndexOf(' '), limit >> 1)));
}

/** `replyLine` of a raw source (a work's stored name), its markup marks dropped. */
export const replySnippet = (text, limit = 160) => replyLine(String(text ?? '').split('\n')
    .map((part) => part.replace(/^[#>\s]+/, '').replace(/[*`]+/g, '')).join('\n'), limit);

/** One part of a letter as the saved row that states it and the part's own identity, or null when any of it is missing. */
function letterFields(raw) {
    const part = Object.hasOwn(LETTER_PARTS, raw.letter_part) ? LETTER_PARTS[raw.letter_part] : null;
    const row = oneSpace(raw.row_address), letter = String(raw.letter_id ?? ''), question = String(raw.question_id ?? '');
    return raw.kind === 'peer_letter' && part && row.startsWith('row:') && letter && (question || !part.asked)
        ? { row_address: row, letter_part: raw.letter_part, letter_id: letter, ...(part.asked ? { question_id: question } : {}) } : null;
}

/** The host's typed `reply_to` as a safe reference, or null when it carries nothing to show. */
export function normalizeReplyRef(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const role = ROLES.includes(raw.role) ? raw.role : '';
    const chatId = Number(raw.chat_id);
    const roomKind = ROOM_LABEL_KINDS.includes(raw.room_label_kind) ? raw.room_label_kind : '';
    // A default author word is chrome the whole chat shares, never data: the host marks its own defaults, and a ref
    // with no supplied name is one too. The word is re-said in the reader's language on acceptance and on every
    // replay of the quote (createReplyQuote resolves it at paint), while a supplied name stays the host's data.
    const author = String(raw.author_label ?? '');
    const authorDefault = raw.author_default === true || !author.trim();
    const letter = letterFields(raw);
    const ref = {
        address: oneSpace(raw.address),
        chat_id: Number.isInteger(chatId) ? chatId : 1,
        role,
        ...(raw.quote_role === 'user' ? { quote_role: 'user' } : {}),
        ...(authorDefault ? { author_default: true } : {}),
        author_label: authorDefault ? '' : author,
        kind: letter ? 'peer_letter' : KINDS.includes(raw.kind) ? raw.kind : 'message',
        ...letter,
        snippet: oneSpace(raw.snippet),
        ...(validExcerpt(raw.excerpt) ? { excerpt: { text: raw.excerpt.text, start_utf16: raw.excerpt.start_utf16 } } : {}),
        // The acceptance-time lookup was unresolved; a click retries the current source state.
        unresolved: raw.unresolved === true,
        // The room holding the quoted row, named by the host only where another room shows the quote: a press leaves.
        // The normalized form is `room`, so a ref that already passed here (a stored staged reply restored, an echo
        // row, a signature re-read) keeps its room instead of silently losing it.
        room: oneSpace(raw.room_label ?? raw.room),
        ...(roomKind ? { room_label_kind: roomKind } : {}),
        ts: oneSpace(raw.ts),
        task_id: oneSpace(raw.task_id),
        // The quoted message's first photo, as its own attachment view (the same safe upload URL the
        // bubble shows): a reply to a photo carries its thumbnail, never an arbitrary address.
        // The normalized form is `media`, so an already-normalized ref keeps its thumbnail through the same re-reads.
        media: attachmentViews([raw.attachment ?? raw.media]).find((view) => view.kind === 'image' && view.available) || null,
        // Set by the host only on an automatically derived question quote for a late answer (never on an explicit Reply).
        ...(raw.derived_question === true ? { derived_question: true } : {}),
    };
    return ref.address || ref.snippet ? ref : null;
}

/** Canonical comparison key for a normalized reply reference, or '' when it carries nothing to show. */
export function replyQuoteSignature(raw) {
    const ref = normalizeReplyRef(raw);
    if (!ref) return '';
    return JSON.stringify([
        ref.address, ref.chat_id, ref.role, ref.quote_role || '', ref.author_label, ref.kind,
        ref.snippet, ref.excerpt?.text || '', ref.excerpt?.start_utf16 ?? -1, ref.unresolved,
        ref.room, ref.room_label_kind || '', currentLanguage(), dictionaryRevision(), ref.ts, ref.task_id,
        ref.media?.url || '', Boolean(ref.derived_question),
    ]);
}

/** The signature recorded for a derived question quote built by `createReplyQuote`, or '' for any other quote. */
export const quoteSignatureOf = (node) => QUOTE_SIGNATURES.get(node) || '';

/** One quote of a relay (one of the owner's messages passed into a work) as a safe value, or null. */
function normalizeRelayQuote(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const inputSource = oneSpace(raw.input_source);
    const cardId = oneSpace(raw.card_id);
    const values = raw.submitted_values && typeof raw.submitted_values === 'object' && !Array.isArray(raw.submitted_values)
        ? raw.submitted_values : null;
    const cardInput = Boolean(values || cardId || typeof raw.form === 'boolean' || inputSource === 'owner_card_input');
    const body = String(raw.text ?? '');
    const text = cardInput ? body : body.trim();
    // The panel names retained files; it does not re-serve them.
    const files = (Array.isArray(raw.attachments) ? raw.attachments : Array.isArray(raw.files) ? raw.files : [])
        .map((item) => typeof item === 'string' ? item : item?.name || item?.display_name || item?.filename || item?.label)
        .filter((name) => typeof name === 'string' && name.trim()).map((name) => cardInput ? name : oneSpace(name));
    if (!text.trim() && !files.length && !cardInput) return null;
    const source = raw.source && typeof raw.source === 'object' ? raw.source : {};
    const chatId = Number(source.chat_id ?? raw.chatId);
    return { text, files, where: oneSpace(source.label ?? raw.where), ts: oneSpace(source.ts ?? raw.ts),
        address: oneSpace(source.address ?? raw.address), chatId: Number.isInteger(chatId) ? chatId : 1,
        ...(cardId ? { card_id: cardId } : {}),
        ...(values ? { submitted_values: values } : {}),
        ...(Array.isArray(raw.entered_fields) ? { entered_fields: raw.entered_fields.filter((name) => typeof name === 'string' && name) } : {}),
        ...(typeof raw.form === 'boolean' ? { form: raw.form } : {}),
        ...(inputSource ? { input_source: inputSource } : {}),
        ...(typeof raw.forwarded_from === 'string' ? { forwarded_from: raw.forwarded_from } : {}) };
}

/** The host's typed `relay` (the owner's words passed into a work): every quote it carries, or null. */
export function normalizeRelay(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    // `quotes` holds every message the turn passed on; an older stored envelope has only its first, in the singular fields.
    const quotes = (Array.isArray(raw.quotes) && raw.quotes.length ? raw.quotes : [raw]).map(normalizeRelayQuote).filter(Boolean);
    return quotes.length ? { quotes, relayId: oneSpace(raw.relay_id ?? raw.relayId) } : null;
}

/**
 * The panel for one reply reference. `composer: true` is the field's first line: a lead word
 * (`Replying to`) and a cancel button beside the jump button; otherwise it is the quote inside a bubble.
 * Returns null for a reference with nothing to show.
 */
export function createReplyQuote(raw, { onJump = null, onCancel = null, composer = false, onDomWrite, formatTime = formatMsgTime } = {}) {
    const ref = normalizeReplyRef(raw);
    if (!ref) return null;
    const firstWhen = formatTime(ref.ts)?.short || '';
    const roomLabel = roomLabelOf(ref);
    const root = node('div', composer ? 'chat-quote chat-quote--composer' : 'chat-quote');
    // This panel owns its chrome alongside literal source words, including when staged outside the transcript.
    root.dataset.i18nAuthored = '';
    if (composer) root.setAttribute('role', 'group');
    root.dataset.author = ref.quote_role || ref.role || 'neutral';
    root.dataset.kind = ref.kind;
    if (ref.excerpt) { root.dataset.excerpt = '1'; root.dataset.address = ref.address; }
    if (!composer && ref.derived_question) {
        root.dataset.derivedQuestion = '1';
        if (roomLabel) root.dataset.away = '1';
        // Only this quote is reconciled from an incoming row (chat_reply.js syncDerivedQuestion).
        QUOTE_SIGNATURES.set(root, replyQuoteSignature(ref));
        QUOTE_REFS.set(root, raw);
    }
    root.dataset.mode = composer ? 'composer' : 'reply';

    const main = node('button', 'chat-quote-main');
    main.type = 'button';
    const excerptBody = ref.excerpt ? node('div', 'chat-quote-excerpt-body') : null;
    const body = excerptBody || main;
    const jump = () => onJump?.(ref);
    if (ref.media) {
        // A photo's thumbnail leads the panel (decorative: the panel's name already says what is quoted).
        const thumb = node('img', 'chat-quote-thumb');
        thumb.src = ref.media.url;
        thumb.alt = '';
        thumb.loading = 'lazy';
        thumb.decoding = 'async';
        body.classList.add('has-thumb');
        body.append(thumb);
        if (excerptBody) thumb.addEventListener('click', jump);
    }
    const head = node('span', 'chat-quote-head');
    if (ref.letter_part) head.dataset.letterPart = ref.letter_part;
    const leadEl = ref.excerpt || composer ? node('span', 'chat-quote-lead') : null;
    if (leadEl) head.append(leadEl);
    const authorEl = node('span', 'chat-quote-author');
    head.append(authorEl);
    // The other Ouroboros can carry this one's name: its words say whose they are beside it.
    const peerEl = LETTER_PARTS[ref.letter_part]?.peer ? node('span', 'chat-quote-room') : null;
    if (peerEl) head.append(peerEl);
    // A row in another room names that room, and the arrow says a press goes there (DESIGN "References and actions").
    const roomEl = roomLabel ? node('span', 'chat-quote-room') : null;
    if (roomEl) head.append(roomEl);
    const whenEl = firstWhen ? node('span', 'chat-quote-when') : null;
    if (whenEl) head.append(whenEl);
    if (roomLabel) {
        const away = node('span', 'chat-quote-away');
        away.innerHTML = AWAY_ICON;
        away.setAttribute('aria-hidden', 'true');
        head.append(away);
    }
    // A message with no words (a photo, a file) has no snippet: the panel names what it holds instead of staying empty.
    const sourceSnippet = ref.excerpt?.text || ref.snippet;
    let snippet;
    // One line, cut on a word with a clean ending (text_fit.js), never a CSS ellipsis after a full stop.
    const words = node('span', 'chat-quote-text');
    main.append(head);
    if (excerptBody) {
        // The jump button and the potentially focusable scroller are siblings. A pointer can still press the words;
        // a drag that selected words is a selection, not a jump (chat_activity.js selectionInside).
        excerptBody.append(main, words);
        words.addEventListener('click', (event) => {
            if (event.detail && selectionInside(words)) return;
            jump();
        });
    } else main.append(words);
    const cancel = composer ? node('button', 'chat-quote-cancel') : null;
    function sayLabel(room, when) {
        // Reply stays here: on a saved letter quote, name the jump without calling the writer its recipient.
        const lead = ref.excerpt ? tr('chat.reply.sender_selection', 'Selected by sender · Source:')
            : !composer && ref.letter_part ? tr('chat.reply.open_quote', 'Open quote from')
            : !composer ? tr('chat.reply.reply_to', 'Reply to')
            : ref.letter_part ? tr('chat.reply.here_quoting', 'Reply here · Quoting') : tr('chat.reply.replying_to', 'Replying to');
        const author = ref.author_label || authorOf(ref.quote_role || ref.role || '')
            || tr('chat.reply.unknown_author', 'Message');
        const peer = peerEl ? tr('peer.other', 'the other Ouroboros') : '';
        const nextSnippet = sourceSnippet || (ref.unresolved ? tr('chat.reply.unresolved_retry', 'Open quoted message')
            : ref.letter_part ? tr('peer.letter.answer.empty', 'The reply is empty.')
            : ref.media ? tr('chat.reply.photo', 'Photo') : tr('chat.reply.attachment', 'Attachment'));
        let changed = nextSnippet !== snippet;
        if (changed) {
            snippet = nextSnippet;
            if (ref.excerpt) words.textContent = snippet;
            else fitText(words, snippet, 1);
        }
        // The name says in words what the room and the arrow say in pixels.
        const away = room ? `, ${fmt('opens in {room}', { room })}` : '';
        const label = `${lead} ${author}${peer ? `, ${peer}` : ''}${away}${when ? `, ${when}` : ''}: ${snippet}`;
        for (const [el, text] of [[leadEl, lead], [authorEl, author], [peerEl, `· ${peer}`], [roomEl, `· ${room}`], [whenEl, `· ${when}`]]) {
            if (!el || el.textContent === text) continue;
            el.textContent = text;
            changed = true;
        }
        if (cancel) {
            const cancelLabel = tr('chat.reply.cancel', 'Cancel reply');
            if (cancel.title !== cancelLabel || cancel.getAttribute('aria-label') !== cancelLabel) {
                cancel.title = cancelLabel;
                cancel.setAttribute('aria-label', cancelLabel);
                changed = true;
            }
        }
        if (main.getAttribute('aria-label') === label) return changed;
        main.setAttribute('aria-label', label);
        return true;
    }
    sayLabel(roomLabel, firstWhen);
    main.addEventListener('click', jump);
    root.append(body);
    const toggle = excerptBody && clampWithToggle(words, root, { onDomWrite, lines: 1,
        scrollRegion: tr('chat.reply.quotation_region', 'Selected quotation') });
    if (composer || !ref.derived_question) {
        // A supplied author is literal; the lead, accessible name and disclosure still belong to the interface.
        REPLY_LABELS.set(root, () => {
            const headChanged = sayLabel(roomLabelOf(ref), formatTime(ref.ts)?.short || '');
            return sayClampToggle(words, toggle) || headChanged;
        });
    }

    if (cancel) {
        cancel.type = 'button';
        cancel.innerHTML = CANCEL_ICON;
        cancel.addEventListener('click', () => onCancel?.(ref));
        root.append(cancel);
    }
    return root;
}

// ---- The clamp of a long quotation (a relay panel's text) ----
let nextClampId = 0;
const CLAMP_LINES = 6;
// Selected excerpts and a work's cited prompt scroll while open. Relay prose instead grows in flow.
export function releaseClampFade(text) {
    replaceScrollFade(text);
    text?.classList?.remove('scroll-fade-y');
}
export const releaseQuoteFades = root => root?.querySelectorAll?.('.chat-clamp.scroll-fade-y').forEach(releaseClampFade);
/** His words on a note card (chat_relay_deck.js): two lines until the note is opened, which the deck fits them to. */
export const RELAY_CARD_LINES = 2;

function sayClampToggle(text, toggle) {
    if (!toggle) return false;
    const label = text.dataset.expanded === '1' ? tr('chat.clamp.show_less', 'Show less') : tr('chat.clamp.show_all', 'Show all');
    if (toggle.textContent === label) return false;
    toggle.textContent = label;
    return true;
}

/**
 * Clamp `text` to six lines (cut on a word, never `.…`; text_fit.js) and add a `Show all` / `Show less` toggle
 * into `host`, a row that already exists (the relay panel's head), so no
 * control floats on a row of its own. The toggle shows only while the clamp hides text or the text is open.
 * `fit` may measure a CSS-only clamp when authored child nodes must remain intact.
 */
export function clampWithToggle(text, host, { onDomWrite = (write) => write(), fit = fitText, lines = CLAMP_LINES, scrollRegion = '' } = {}) {
    if (!text || !host) return null;
    const document = text.ownerDocument || globalThis.document;
    const words = text.textContent;
    text.classList.add('chat-clamp');
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'btn btn-default btn-sm chat-clamp-toggle';
    toggle.hidden = true;
    text.id ||= `chat-clamp-${++nextClampId}`;
    toggle.setAttribute('aria-controls', text.id);
    toggle.setAttribute('aria-expanded', 'false');
    sayClampToggle(text, toggle);
    const onFit = (cut) => { if (text.dataset.expanded !== '1') toggle.hidden = !cut; };
    toggle.addEventListener('click', () => onDomWrite(() => {
        const open = text.dataset.expanded !== '1';
        if (open) text.dataset.expanded = '1'; else delete text.dataset.expanded;
        toggle.setAttribute('aria-expanded', String(open));
        sayClampToggle(text, toggle);
        toggle.hidden = false;
        fit(text, words, open ? 0 : lines, onFit);
        if (open && scrollRegion) {
            text.classList.add('scroll-fade-y');
            bindScrollFade(text, { region: scrollRegion });
        } else if (scrollRegion) releaseClampFade(text);
        return true;
    }));
    host.append(toggle);
    fit(text, words, lines, onFit);
    return toggle;
}

function submittedFields(values, entered, onDomWrite = (write) => write()) {
    const details = node('details', 'ui-disclosure chat-quote-files');
    const summary = node('summary', '', tr('chat.quote.submitted_fields', 'Submitted fields'));
    const list = node('dl', 'chat-relay-fields');
    for (const [name, value] of Object.entries(values)) {
        const entry = node('div', '');
        const key = node('dt', '', name);
        const data = node('dd', '', JSON.stringify(value));
        key.dataset.i18nAuthored = '';
        data.dataset.i18nAuthored = '';
        entry.append(key, data);
        if (entered.has(name)) entry.append(node('dd', '', tr('chat.quote.independently_entered', 'Independently entered')));
        list.append(entry);
    }
    summary.addEventListener('click', (event) => {
        event.preventDefault();
        onDomWrite(() => { details.open = !details.open; return true; });
    });
    details.append(summary, list);
    return details;
}

/** One relayed input: an owner's words or act, with the host's form record and files kept separate. */
function createRelayPanel(quote, relayId, { onDomWrite, formatTime, card }) {
    const values = quote.submitted_values;
    const form = quote.form === true || Boolean(values);
    const source = quote.input_source;
    const act = form || quote.form === false || Boolean(quote.card_id) || source === 'owner_card_input' || source === 'owner_press';
    const entered = new Set(source === 'owner_card_input' ? [] : (quote.entered_fields || []).filter((name) =>
        Object.hasOwn(values || {}, name) && typeof values[name] === 'string' && values[name].trim()));
    const words = !act || (source === 'owner_mailbox' && entered.size > 0 && Boolean(quote.text.trim()));
    const theirs = typeof quote.forwarded_from === 'string' ? ` ${forwardedWords(quote.forwarded_from)}` : '';
    const author = (act && words ? tr('chat.quote.your_words', 'Your words') : authorOf(words ? 'user' : 'system')) + theirs;
    const label = !act ? tr('chat.quote.label', 'Quoted message') : form
        ? tr('chat.quote.form_submitted', 'Form submitted by you') : tr('chat.quote.card_action', 'Card action by you');
    const place = [quote.where, formatTime(quote.ts)?.short || ''].filter(Boolean);
    const root = node('div', 'chat-quote');
    root.dataset.author = words ? 'user' : 'system';
    root.dataset.mode = 'relay';
    if (!words) root.dataset.relayAct = '1';
    if (relayId) root.dataset.relayId = relayId;
    if (act && quote.address) root.dataset.address = quote.address;
    root.setAttribute('role', 'group');
    root.setAttribute('aria-label', [label, author, ...place].join(', '));
    const head = node('div', 'chat-quote-head');
    head.append(node('span', 'chat-quote-author', act ? `${label} · ${author}` : author));
    if (place.length) head.append(node('span', 'chat-quote-when', `· ${place.join(' · ')}`));
    const legacyForm = form && source === 'owner_mailbox' && quote.entered_fields === undefined;
    const message = legacyForm
        ? tr('chat.quote.legacy_form_authorship', 'Form submitted. Independently entered text was not recorded.')
        : quote.text;
    const text = message.trim() ? node('div', 'chat-quote-text', message) : null;
    if (act && text && !legacyForm) text.dataset.i18nAuthored = '';
    root.append(head, ...(text ? [text] : []));
    if (quote.files.length) {
        const files = node('div', 'chat-quote-files', fmt('Attached: {names}', { names: quote.files.join(', ') }));
        if (act) files.dataset.i18nAuthored = '';
        root.append(files);
    }
    if (values && Object.keys(values).length) root.append(submittedFields(values, entered, onDomWrite));
    if (text) {
        if (card) {
            text.classList.add('chat-clamp');
            fitText(text, message, RELAY_CARD_LINES);
        } else clampWithToggle(text, head, { onDomWrite });
    }
    return root;
}

/**
 * A relay's panel: the owner's complete words, labelled with where and when he wrote them (`You · Main · 00:37`),
 * clamped to six lines with `Show all` in the head, or two lines when a note card owns their expansion.
 * The words stay selectable text (not inside a button). A relay
 * that passes several of his messages shows one such panel per message, in the host's order, inside one block.
 */
export function createRelayQuote(raw, { onDomWrite, formatTime = formatMsgTime, card = false } = {}) {
    const relay = normalizeRelay(raw);
    if (!relay) return null;
    const panels = relay.quotes.map((quote) => createRelayPanel(quote, relay.relayId, { onDomWrite, formatTime, card }));
    if (panels.length === 1) return panels[0];
    const group = node('div', 'chat-relay-quotes');
    group.append(...panels);
    return group;
}
