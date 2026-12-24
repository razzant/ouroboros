// A letter at its sender (DESIGN "Replies", the note between works): the card the room of the work that wrote it shows,
// dressed as the app's relay note: the address «Ouroboros → Velm» with both faces and the time, the letter's words whole
// (never cut to the relay's three lines), one status line (the app's status mark and a word, then what follows from it)
// and one line of what comes next. Its facts are the host's typed `peer_letter_card` (ouroboros/place_projection.letter_card_fact)
// on the work's own progress line, read the same way live and on replay: the first fact of a letter mounts its card
// where that fact stands in the room, a later fact rewrites the card in place, and a done fact whose reply the receiver
// stated is this Ouroboros's (`result_available`, never the words alone) mounts that answer once,
// as the note «Velm → Ouroboros»; a question the receiver asked about it and this side's answer to that question are
// notes of their own the same way, once each («Question about the letter» and «Answer to the question»);
// a fact older than the one shown never repaints the card. Its facts come only from its work's own reads, so once that
// work has ended (its card settled, `endLetters`) a letter still open says so instead of promising an answer. The card
// derives nothing from tool text: a letter stops with its work's own Stop, and nothing here sends a letter. Each part
// whose words are open here is a message to its reader, so it takes a message's Reply (`letterRef`): that quotes the
// part to this Ouroboros in this chat and tells the other side nothing.
// Python contract: `ouroboros/gateway/history_contracts.py::PeerLetterCardFact`.
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { fmt, tr } from './i18n.js';
import { formatMsgTime, formatUsdKnown } from './utils.js';
import { apiFetch, taskLetterWordsUrl } from './api_client.js';
import { pendingRowKey, stampHistoryNode } from './chat_history_replay.js';
import { replyLine } from './chat_reply_quote.js';
import { faceHtml } from './ouroboros_face.js';
import { statusMarkHtml } from './status_mark.js';
import { ARROW } from './chat_relay_deck.js';
import { HERE } from './own_ouroboroses.js';

/** `$5`, `$1.20`; '' for an unknown amount. */
export function usd(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '';
    return formatUsdKnown(value);
}

/** Where a refusal is put right, in the sender's words (its reason, then the next step at the receiver). */
export function refusalWords(code, to) {
    const names = { to, here: HERE };
    if (code === 'link_paused') return fmt('The link is paused at {to}, or its code is not checked there yet. Turn it on in {to}\'s Circles.', names);
    if (code === 'peer_may_not_start') return fmt('{to} does not take requests from {here}. Turn them on in {to}\'s Circles.', names);
    if (code === 'no_budget') return fmt('{to} has no budget left. Raise it in {to}\'s Costs.', names);
    if (['protocol_unsupported', 'unexpected_fields', 'invalid_letter', 'attachments_unsupported'].includes(code)) {
        return fmt('{to}\'s version cannot read this letter. Update {to}.', names);
    }
    if (code === 'install_mismatch' || code === 'link_unknown') return fmt('{to} does not recognise this link any more. Introduce {to} again in Circles.', names);
    return fmt('{to} refused the letter ({code}).', { to, code: code || 'no reason given' });
}

/** What a letter spent at the receiver: the total only when that side says it is final, else what is known so far. */
function spentWords(fact, limit, to) {
    const spent = usd(fact.spent_usd);
    if (!spent) return tr('peer.letter.spend_unknown', 'spend unknown');
    if (!fact.spent_final) return fmt('spent {spent} so far from {to}\'s budget', { spent, to });
    return limit ? fmt('spent {spent} of {limit} from {to}\'s budget', { spent, limit, to }) : fmt('spent {spent} from {to}\'s budget', { spent, to });
}

const OPEN = new Set(['accepted_running', 'needs_input', 'waiting_owner', 'unknown']);

/** The card's one status line and one next line for a letter's state; `ended`: the work that wrote it has ended, so
 *  an open letter is no longer read here and its last state is only what was last read; `answered`: this side's answer
 *  to the very question the read names was delivered (its receipt mounted the note), so the card no longer asks. */
export function letterCardView(fact, { ended = false, answered = false } = {}) {
    const to = fact.to || 'Ouroboros', limit = usd(fact.ceiling_usd);
    const budget = limit ? fmt('limit {limit} of {to}\'s budget', { limit, to }) : '';
    const going = tr('peer.letter.next', 'The answer will come here.');
    if (ended && OPEN.has(fact.state)) {
        const last = letterCardView(fact).word;
        return { mark: { shape: 'dot', hue: 'neutral' }, word: tr('peer.letter.ended', 'This work ended'),
            rest: fmt('last read: {state}', { state: last }), next: tr('peer.letter.ended.next', 'No answer will come here.') };
    }
    switch (fact.state) {
    case 'accepted_running':
        return fact.phase === 'queued'
            ? { mark: { shape: 'still', hue: 'ink' }, word: fmt('Queued at {to}', { to }), rest: budget, next: going }
            : { mark: { shape: 'moving', hue: 'ink' }, word: fmt('{to} is working on it', { to }), rest: budget, next: going };
    case 'needs_input':
        if (answered) return { mark: { shape: 'moving', hue: 'ink' }, word: fmt('Answered {to}\'s question', { to }), rest: budget, next: going };
        // Words the receiver holds now: nothing moves here until they come.
        if (fact.question?.held) return { mark: { shape: 'still', hue: 'ink' }, word: fmt('{to} asked about the letter', { to }), rest: budget,
            next: fact.question.held === 'rules_changed'
                ? fmt('{to}\'s rules for this link changed since it asked, so its words are not shown here.', { to })
                : fmt('{to} has not released the question\'s words yet, so {here} cannot answer it.', { to, here: HERE }) };
        return { mark: { shape: 'moving', hue: 'ink' }, word: fmt('{to} asked about the letter', { to }), rest: budget,
            next: (fact.question?.delivery_state === 'reserved'
                ? fmt('{to} reserved an answer to it; its delivery is not confirmed yet. ', { to }) : '')
                + fmt('{here} answers it in this work; the answer goes to {to} as a letter.', { to, here: HERE }) };
    case 'waiting_owner':
        return { mark: { shape: 'dot', hue: 'owner' }, word: fmt('Waiting for you at {to}', { to }), rest: '',
            next: fmt('{to} asks you about its own rights or budget, or its work there is paused. Answer in {to}\'s chat: such questions go only to you, not to {here}.', { to, here: HERE }) };
    case 'unconfirmed':
        return { mark: { shape: 'ring', hue: 'ink' }, word: tr('peer.letter.unconfirmed', 'Not confirmed'), rest: '',
            next: fmt('{to} did not confirm that it got the letter. Nothing is sent again on its own.', { to }) };
    case 'refused':
        return { mark: { shape: 'dot', hue: 'failed' }, word: tr('peer.letter.refused', 'Refused'), rest: tr('peer.letter.refused.rest', 'no work was started'),
            next: refusalWords(fact.refusal_code, to) };
    case 'not_sent':  // refused here, after it was written and before it left: the other side never saw it
        return { mark: { shape: 'dot', hue: 'failed' }, word: tr('peer.letter.not_sent', 'Not sent'), rest: tr('peer.letter.not_sent.rest', 'nothing left this computer'),
            next: fact.refusal_code === 'place_paused' ? fmt('The link with {to} is paused here. Turn it on in Circles.', { to })
                : fact.refusal_code === 'place_silent' ? fmt('{to} is Silent here: nothing is sent there while Silent.', { to })
                    : fmt('Nothing was sent ({code}).', { code: fact.refusal_code || 'no reason given' }) };
    case 'done': {
        // A reply is shown only on the receiver's explicit word that it is this Ouroboros's; its words alone are none.
        const spent = spentWords(fact, limit, to);
        if (fact.reply === 'given') {
            return { mark: { shape: 'dot', hue: 'ok' }, word: tr('peer.letter.done', 'Answered'), rest: spent,
                next: fact.answer === null ? tr('peer.letter.answer.long', 'The answer is too long for this card; this work has it whole.')
                    : fact.answer === '' ? tr('peer.letter.answer.empty', 'The reply is empty.') : '' };
        }
        const finished = { mark: { shape: 'dot', hue: 'neutral' }, word: tr('peer.letter.finished', 'Finished') };
        if (fact.reply === 'held') return { ...finished, rest: spent, next: fact.held === 'rules_changed'
            ? fmt('{to}\'s rules for this link changed since, so its reply does not come here.', { to })
            : fmt('{to} has not released its reply yet.', { to }) };
        return fact.reply === 'none'
            ? { ...finished, rest: spent, next: tr('peer.letter.reply.none', 'Work finished without a reply for this Ouroboros.') }
            : { ...finished, rest: [tr('peer.letter.reply.unknown', 'reply unknown'), spent].join(' · '), next: '' };
    }
    case 'failed':
        return { mark: { shape: 'dot', hue: 'failed' }, word: fmt('Failed at {to}', { to }),
            rest: [fact.error || '', fact.error_chars ? tr('peer.letter.error.cut', 'reason cut to its first part') : ''].filter(Boolean).join(' · '), next: '' };
    case 'cancelled':
        return { mark: { shape: 'dot', hue: 'neutral' }, word: tr('peer.letter.cancelled', 'Cancelled'), rest: '', next: '' };
    default:
        return { mark: { shape: 'none', hue: 'ink' }, word: tr('peer.letter.unknown', 'State unknown'), rest: '', next: '' };
    }
}

/** The other Ouroboros as a letter's fact names it: its face and its literal name. */
const peerHtml = (fact, to = fact.to || 'Ouroboros') => `${faceHtml(fact.to_seed || to, 20)}<span data-i18n-authored>${escapeHtml(to)}</span>`;

/** A note's address, sender → receiver · time: the letter goes from here to `to`, its answer comes back. */
export function letterHeadHtml(fact, { answer = false, ts = '' } = {}) {
    const here = `${faceHtml('', 20, { own: true })}<span>${escapeHtml(HERE)}</span>`, there = peerHtml(fact);
    const time = formatMsgTime(ts);
    return `<div class="chat-relay-card-head"><span class="chat-relay-from peer-who">${answer ? there : here}</span>
        <span class="chat-relay-dest"><span class="chat-relay-arrow" aria-hidden="true">${ARROW}</span><span class="chat-relay-to peer-who">${answer ? here : there}</span></span>
        <span class="chat-relay-side"><time class="chat-relay-time"${time ? ` title="${escapeHtml(time.full)}"` : ''}>${escapeHtml(time?.short || '')}</time></span></div>`;
}

/** The status line and the next line of a letter's card. */
export function letterStatusHtml(fact, options = {}) {
    const view = letterCardView(fact, options), tone = view.mark.hue === 'failed' ? ' data-tone="error"' : view.mark.hue === 'owner' ? ' data-tone="owner"' : '';
    const stop = fact.stop ? tr(`peer.letter.stop.${fact.stop}`, { requested: 'stop requested', refused: 'stop refused', unverified: 'stop not verified' }[fact.stop]) : '';
    return `<p class="peer-letter-status">${statusMarkHtml('', view.mark)}<span class="peer-letter-word"${tone}>${escapeHtml(view.word)}</span>${view.rest
        ? `<span class="peer-letter-rest">${escapeHtml(view.rest)}</span>` : ''}${stop ? `<span class="peer-letter-rest">${escapeHtml(stop)}</span>` : ''}</p>${view.next ? `<p class="peer-letter-next">${escapeHtml(view.next)}</p>` : ''}`;
}

const label = (fact, options = {}) => {
    const view = letterCardView(fact, options);
    return fmt('Letter from {here} to {to}: {state}', { here: HERE, to: fact.to || 'Ouroboros', state: [view.word, view.rest].filter(Boolean).join(', ') });
};

const partsIn = (feed) => [...feed.querySelectorAll('.peer-letter-card')];

/** One part of a letter in this room, when mounted: its card (`letter`), its answer (`answer`), or a question about it and
 *  the answer to that (`question:<id>`, `answered:<id>`). Its work, letter and part name it, never the row that drew it:
 *  every later fact states the same parts again. */
function partOf(feed, task, id, part) {
    return partsIn(feed).find((node) => node.dataset.letterId === id && node.dataset.letterPart === part
        && (node.dataset.letterTask || '') === task) || null;
}

/** A part's own words as they stand here: the literal ones, '' for a reply its writer left empty, null while there are
 *  none to read (held at the receiver, or too long and not read yet). */
function openWords(note) {
    const text = note.querySelector('.peer-letter-text');
    if (text?.hasAttribute('data-letter-empty')) return '';
    return (text?.hasAttribute('data-i18n-authored') && text.textContent.trim() && text.textContent) || null;
}

/** What a Reply to a part quotes: its writer and words as shown, and the saved row whose letter states them, which with
 *  the part's name is all the host resolves. Null until both the words and that row are here. */
export function letterRef(note, chatId) {
    const { letterRow: row, letterPart, letterId, letterTask = '', replyAuthor } = note.dataset, words = openWords(note);
    if (!row || words === null) return null;
    const [part, ...question] = letterPart.split(':');
    return { address: `letter:${part}:${row}`, row_address: row, letter_part: part, letter_id: letterId,
        ...(question.length ? { question_id: question.join(':') } : {}), chat_id: chatId, role: 'assistant', kind: 'peer_letter',
        author_label: replyAuthor, snippet: replyLine(words), ts: /@([^#]+)#/.exec(row)?.[1] || '', task_id: letterTask };
}

/** The part a quote names, where its words stand in this room, whichever row drew it here; null for one still held. */
export function letterNote(feed, ref) {
    const note = partOf(feed, ref.task_id, ref.letter_id, [ref.letter_part, ref.question_id].filter(Boolean).join(':'));
    return note?.dataset.held === '1' ? null : note;
}

/** The parts with a Read of their own, each by the fact's field that is null while its words are too long for the card. */
const LONG_WORDS = { letter: 'text', answer: 'answer' };

/** One jump's way to the part a quote names (chat_reply.js `seek`), wherever a room draws it: the note itself is the
 *  place, no words in it. Words too long for the card are read before anything moves: `ready` reads those of a page still
 *  to be shown in `room`, unless the part stands open there already; `open` puts them in, or reads those of a part
 *  mounted closed. A refusal is thrown, typed, and leaves everything as it was; words that come when the jump is no
 *  longer `wanted` open nothing. */
export function letterLocator(ref) {
    let words = null;  // read once for this jump, a change of room included
    const long = ({ task_id: task, peer_letter_card: fact }) => fact?.[LONG_WORDS[ref.letter_part]] === null
        && String(fact.letter_id || '') === ref.letter_id && String(task || '') === ref.task_id;
    return Object.assign(() => null, {
        find: (room) => letterNote(room, ref),
        async ready({ messages }, room, signal) {
            const note = room && letterNote(room, ref);
            if (words !== null || (note ? !note.letterOpen : !messages?.some(long))) return;
            const url = taskLetterWordsUrl(ref.task_id, ref.letter_id, ref.letter_part);
            if (url) words = await readWords(url, signal);
        },
        open: async (note, wanted) => note.letterOpen?.(wanted, words),
    });
}

/** The parts whose row is not saved yet, by that row's pending key: one row can state several of them. */
export function waitingLetters(feed) {
    const waiting = new Map();
    for (const note of partsIn(feed)) for (const key of note.letterKeys || []) waiting.set(key, [...(waiting.get(key) || []), note]);
    return waiting;
}

/** `row` states this part's words: a saved one is what its Reply quotes, the first that is known; until then the part
 *  waits for each such row's save (chat_row_receipts.js), and any of them will do. */
export function nameLetter(note, row, replies) {
    const key = pendingRowKey(row);
    if (!note || note.dataset.letterRow || !(key || row.row_address)) return;
    if (key) (note.letterKeys ||= new Set()).add(key);
    else { note.dataset.letterRow = row.row_address; note.letterKeys = null; }
    offerReply(note, replies);
}

/** The part's Reply once its words and its saved row are both here. Open words still waiting for the save say so to the
 *  row menu, which holds Reply for them as for any message. */
function offerReply(note, replies) {
    const [key] = (openWords(note) !== null && note.letterKeys) || [];
    if (key) note.dataset.pendingRow = key; else delete note.dataset.pendingRow;
    replies?.offer(note);
}

/** A bubble the room drew for a letter's part, dressed as a relay note: the face, the address and the words whole. */
// The notes beside the card: which way each goes, the line naming it, and its accessible name.
const NOTES = {
    answer: { back: true, kind: '', name: 'Answer from {to} to {here}' },
    question: { back: true, kind: 'Question about the letter', name: 'Question from {to} to {here} about the letter' },
    answered: { back: false, kind: 'Answer to the question', name: 'Answer from {here} to {to} to its question' },
};

/** The words a question note shows while the receiver holds them (its question fact's `held` code). */
export const heldWords = (to, code = '') => (code === 'rules_changed'
    ? fmt('Not shown under {to}\'s current rules for this link.', { to: to || 'Ouroboros' })
    : fmt('{to} has not released these words yet.', { to: to || 'Ouroboros' }));

function dress(bubble, fact, part, words, ts, held, replies, visit) {
    const note = NOTES[part.split(':')[0]], names = { to: fact.to || 'Ouroboros', here: HERE };
    bubble.classList.add('chat-relay-note', 'peer-letter-card');
    Object.assign(bubble.dataset, { kind: 'main', raw: '0', letterId: fact.letter_id, letterPart: part, replyAuthor: note?.back ? names.to : HERE });
    if (held) { bubble.dataset.held = '1'; bubble.dataset.heldCode = held; }
    bubble.setAttribute('role', 'group');
    const long = part === 'letter' ? tr('peer.letter.text.long', 'The letter is too long for this card; this work has it whole.')
        : tr('peer.letter.words.long', 'These words are too long for this card; this work has them whole.');
    const empty = words === '' && part === 'answer';
    const shown = held ? heldWords(fact.to, held) : words === null ? long
        : empty ? tr('peer.letter.answer.empty', 'The reply is empty.') : words;
    const source = !held && words === null && LONG_WORDS[part] ? part : '';
    bubble.insertAdjacentHTML('afterbegin', `<span class="chat-relay-face" aria-hidden="true"></span>${letterHeadHtml(fact, { answer: Boolean(note?.back), ts })}
        ${note?.kind ? `<p class="peer-letter-kind">${escapeHtml(tr(`peer.letter.${part.split(':')[0]}`, note.kind))}</p>` : ''}
        <div class="chat-relay-excerpt"><p class="peer-letter-text"${held || words === null ? '' : empty ? ' data-letter-empty' : ' data-i18n-authored'}>${escapeHtml(shown)}</p>${source
            ? `<button type="button" class="btn btn-default btn-sm peer-letter-read" data-letter-read="${source}">${escapeHtml(source === 'letter'
                ? tr('peer.letter.read_letter', 'Read letter') : tr('peer.letter.read_reply', 'Read full reply'))}</button>` : ''}</div>
        ${part === 'letter' ? '<div class="peer-letter-state"></div>' : ''}`);
    if (note) bubble.setAttribute('aria-label', fmt(note.name, names));
    if (source) wireRead(bubble, fact, source, replies, visit);
}

/** The whole words of a part the card carries none of, from this work's own records (never another installation);
 *  a refusal is thrown with the host's reason. */
async function readWords(url, signal) {
    const response = await apiFetch(url, { signal });
    if (response.ok) return response.text();
    const body = await response.json().catch(() => ({}));
    throw Object.assign(new Error(body?.reason_code || 'letter_words_unavailable'), { body });
}

/** The Read of such a part, on demand: the exact text in place of the long line, or the typed refusal beside the button
 *  that asked. A press belongs to the room visit that made it (`visit`, chat.js `roomVisit`): words or a refusal that
 *  come once that visit ended, or the card left the room, are drawn nowhere, and the button reads again. A jump that
 *  read the words before it came here (letterLocator) brings them, `known`, and keeps its own `wanted`. */
function wireRead(bubble, fact, part, replies, visit) {
    const button = bubble.querySelector('[data-letter-read]'), text = bubble.querySelector('.peer-letter-text');
    const url = taskLetterWordsUrl(bubble.dataset.letterTask || '', fact.letter_id, part);
    if (!url) { button.remove(); return; }
    let reading = null;  // the button and a jump to this part share the read under way
    bubble.letterOpen = async (wanted = () => true, known = null) => {
        const words = known ?? await (reading ||= readWords(url).finally(() => { reading = null; }));
        if (!wanted() || !bubble.isConnected || !bubble.letterOpen) return;
        text.textContent = words;
        text.setAttribute('data-i18n-authored', '');
        button.remove();
        bubble.letterOpen = null;
        bubble.letterCopy?.(words);
        offerReply(bubble, replies);
    };
    button.addEventListener('click', async () => {
        const current = visit?.() || (() => true);
        button.disabled = true;
        try { await bubble.letterOpen(current); } catch (err) {
            if (bubble.letterOpen && bubble.isConnected && current()) {  // a jump may have opened the part meanwhile
                text.textContent = fmt('The whole words could not be read now ({code}).', { code: String(err?.message || err) });
            }
        }
        button.disabled = false;  // an opened part has removed it
    });
}

/** A held question's note once a later fact carries its words: the words, whole, in place of the held line (`words` not
 *  a string: they are too long for the card, which says so), under the writer that fact names. A Reply quotes that
 *  fact's row, and the host reads both there. */
function release(note, fact, words) {
    const to = fact.to || 'Ouroboros', from = note.querySelector('.chat-relay-from');
    delete note.dataset.held;
    note.dataset.replyAuthor = to;
    note.setAttribute('aria-label', fmt(NOTES.question.name, { to, here: HERE }));
    if (from) from.innerHTML = peerHtml(fact);
    const text = note.querySelector('.peer-letter-text'), whole = typeof words === 'string';
    if (!text) return;
    text.textContent = whole ? words : tr('peer.letter.words.long', 'These words are too long for this card; this work has them whole.');
    if (whole) {
        text.setAttribute('data-i18n-authored', '');
        note.letterCopy?.(words);
    }
}

/** A fact of a mounted card: its state lines and name, written only when they change and never by a fact older than
 *  the one shown (an earlier page loading above the card replays its earlier states). */
/** Whether this side's answer to the question a needs_input fact names was delivered: the fact is that answer's own
 *  (published only on a delivered answer, observe_letter_answer), or the answer's note is already in the room. */
function answeredHere(feed, task, fact) {
    if (fact.state !== 'needs_input') return false;
    const asked = fact.question?.question_id, sent = fact.answered?.question_id;
    if (sent) return !asked || asked === sent;
    return Boolean(asked && feed && partOf(feed, task, String(fact.letter_id), `answered:${asked}`));
}

function paint(card, fact, at, feed, ended = false) {
    const options = { ended, answered: answeredHere(feed, card.dataset.letterTask || '', fact) };
    const html = letterStatusHtml(fact, options), host = card.querySelector('.peer-letter-state');
    if (!host || (at && card.dataset.letterAt && at < card.dataset.letterAt)) return false;
    if (at) card.dataset.letterAt = at;
    card.letterFact = fact;  // the fact shown: its work's end repaints it (endLetters)
    if (card.dataset.letterState === `${fact.state}:${html}`) return false;
    host.innerHTML = html;
    card.dataset.letterState = `${fact.state}:${html}`;
    card.setAttribute('aria-label', label(fact, options));
    return true;
}

/** The work `taskId` has ended (its card settled): each letter it wrote that is still open says so. */
export function endLetters(feed, taskId) {
    if (!feed || !taskId) return;
    for (const card of feed.querySelectorAll('.peer-letter-card[data-letter-part="letter"]')) {
        if (card.dataset.letterTask === String(taskId) && card.letterFact) paint(card, card.letterFact, '', feed, true);
    }
}

/**
 * One row of a room as a letter's, live or replayed: `row.peer_letter_card` is the fact; `add` is the room's own
 * `addMessage(text, role, markdown, ts, isProgress, opts)`, so a part takes its place, identity and reading anchors as
 * any message does. `works` tells when the sender ended; `replies` (chat_reply.js) gives each open part its Reply; `visit` (chat.js `roomVisit`) holds a
 * press on a part's Read to that visit. Returns whether the row was a letter's (the room then draws nothing else for it).
 */
export function letterRow(row, feed, add, works = null, replies = null, visit = null) {
    // A card fact always states its state; anything else under this name is no card and is drawn as its row.
    const fact = row?.peer_letter_card;
    if (!fact || typeof fact !== 'object' || Array.isArray(fact) || typeof fact.state !== 'string') return false;
    const id = String(fact.letter_id || ''), task = String(row.task_id || '');
    if (!id || !feed) return true;
    const find = (part) => partOf(feed, task, id, part);
    const retain = (bubble) => {
        // Any saved row drawing this part can hold its place. Only nameLetter chooses the row Reply quotes.
        if (bubble && row.history_id) {
            (bubble.letterHistory ||= new Map()).set(row.history_id, row.history_position);
            if (!bubble.dataset.historyId) stampHistoryNode(bubble, row.history_id, row.history_position);
        }
        return bubble;
    };
    const mount = (part, words, ts, held = '') => {
        const peer = NOTES[part.split(':')[0]]?.back;
        // The card is its row's own bubble, unless another part already stands for that row here.
        const own = part === 'letter' && row.history_id && !partsIn(feed).some((node) => node.dataset.historyId === row.history_id);
        const bubble = add(String(words ?? ''), 'assistant', false, ts || row.ts || null, false, { systemType: 'peer_letter',
            taskId: row.task_id || '', reply: null, letterPartKey: `${id}:${part}`, senderLabel: peer ? (fact.to || 'Ouroboros') : HERE,
            ...(own ? { historyId: row.history_id, historyPosition: row.history_position } : {}) });
        if (!bubble?.classList) return retain(find(part));
        if (task) bubble.dataset.letterTask = task;
        dress(bubble, fact, part, words, ts || row.ts, held, replies, visit);
        return retain(bubble);
    };
    const card = retain(find('letter')) || mount('letter', fact.text, fact.at);
    if (card) paint(card, fact, String(row.ts || ''), feed, works?.get(task)?.root.dataset.finished === '1');
    nameLetter(card, row, replies);
    for (const said of ['question', 'answered']) {  // a question and its answer: a note each, once
        const words = fact[said], part = words?.question_id ? `${said}:${words.question_id}` : '';
        if (!part) continue;
        const known = retain(find(part)), held = typeof words.text !== 'string' && words.held ? String(words.held) : '';
        const note = known || mount(part, words.text, undefined, held);
        if (known?.dataset.held === '1') {
            if (!held) release(known, fact, words.text);
            else if (known.dataset.heldCode !== held) {
                known.dataset.heldCode = held;
                const text = known.querySelector('.peer-letter-text');
                if (text) text.textContent = heldWords(fact.to, held);
            }
        }
        // A fact that holds the words back states none, so its row is never what a Reply to them quotes.
        if (!held) nameLetter(note, row, replies);
    }
    if (fact.state === 'done' && fact.reply === 'given') nameLetter(retain(find('answer')) || mount('answer', fact.answer), row, replies);
    return true;
}
