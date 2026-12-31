// Reply on the parts of a letter in its sender's room (DESIGN "Replies"): a part whose words are open here is quoted to
// this Ouroboros in this chat, by the saved row that states it and the part's name, and nothing reaches the other side.
// The room's own modules run together over the DOM double as chat.js joins them: the letter's parts, the bubble builder,
// the row menu, the receipt ledger, the reveal, its pager where a page replaces another, and the reply controller.
// Pointers, layout and the host's answers are the browser lane's. Every name, row, id and word here is made up.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatHistoryPager } from '../modules/chat_history.js';
import { classifyHistoryStamps, messageIdentity, retireHistoryNodes } from '../modules/chat_history_replay.js';
import { createHistoryReveal } from '../modules/chat_history_reveal.js';
import { createChatMedia } from '../modules/chat_media.js';
import { createChatReplies } from '../modules/chat_reply.js';
import { createChatRowMenu } from '../modules/chat_row_menu.js';
import { createRowReceipts } from '../modules/chat_row_receipts.js';
import { createTextBubbles } from '../modules/chat_text_bubble.js';
import { createMessageActions } from '../modules/message_actions.js';
import { letterNote, letterRow } from '../modules/peer_letter_card.js';
import { installDomDouble } from './dom_double.js';

const ROOM = 42, TASK = 'hall-survey', LETTER = 'letter-1';
const WORDS = 'Count the chairs in the north hall.\nThen say which row is short.';
const QUESTION = 'Do folding chairs count too?', ANSWERED = 'Yes, folded or not.';
const ANSWER = 'There are 48 chairs.\nRow six is one short.';
const time = (second) => `2026-12-20T10:00:0${second}.000000+00:00`;
// A saved row's digest: 64 hex whole, of which the row's address carries the first 12.
const sha = (second) => String(second).repeat(64);
const rowAt = (second) => `row:${ROOM}@${time(second)}#${sha(second).slice(0, 12)}`;
// A pending key's digest is never its row's: the host writes the row with what the key did not cover.
const keyAt = (second) => `pending:progress:${ROOM}@${time(second)}#${'abcdef'[second].repeat(64)}`;

// One fact of the letter on its work's progress row, as the host publishes it: every fact restates the letter.
const asked = (extra = { text: QUESTION }) => ({ state: 'needs_input', question: { question_id: 'q-1', ...extra } });
const replied = { state: 'needs_input', answered: { question_id: 'q-1', text: ANSWERED } };
const done = (answer = ANSWER, extra = {}) => ({ state: 'done', reply: 'given', answer, ...extra });
const row = (second, fact, extra) => ({ role: 'assistant', is_progress: true, chat_id: ROOM, task_id: TASK, ts: time(second),
    peer_letter_card: { letter_id: LETTER, place_id: 'hall', to: 'Velm', to_seed: 'velm', text: WORDS, title: '',
        ceiling_usd: 1, spent_usd: null, spent_final: false, state: 'accepted_running', phase: 'running', ...fact }, ...extra });
const saved = (second, fact, extra) => row(second, fact, { row_address: rowAt(second), history_id: `progress:${second}`,
    history_position: { source: 'progress', offset: second }, ...extra });
const unsaved = (second, fact) => row(second, fact, { pending_row: keyAt(second) });
const receipt = (second) => ({ type: 'chat_row_saved', chat_id: ROOM, task_id: TASK, ts: time(second), pending_row: keyAt(second),
    row_address: rowAt(second), stored_history_id: `progress:${second}`, reply_author_label: 'Ouroboros', reply_author_default: true,
    room_revisions: { [ROOM]: 3 }, reply_excerpt_disabled: false, project_thread: true, also_rooms: [] });
// The reference the host keeps with the owner's message: its own key by the row's whole digest, that row and the part's identity.
const stored = (second, part, author, snippet, extra = {}) => ({ address: `letter:${part}:row:${ROOM}@${time(second)}#${sha(second)}`,
    row_address: rowAt(second), row_sha256: sha(second), letter_part: part, letter_id: LETTER, chat_id: ROOM, ts: time(second),
    task_id: TASK, kind: 'peer_letter', role: 'assistant', author_label: author, snippet, ...extra });
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

/** `around(address)` answers a page read, `words(url, init)` a part's Read, `navigate` opens another room. `host(ask)` gives
 *  the room its own pager instead: it opens on the host's newest page (`ask` null), then reads the page around a row or at
 *  a cursor, draws it as chat.js does and lets go of the parts no page holds any more. One room at a time: a test that
 *  opens the next one closes this first (each is the page's document while it is open). */
function letterRoom(t, { around = async () => ({ status: 'error' }), words = () => null, navigate = null, host = null } = {}) {
    const env = installDomDouble(), { doc, el, storage } = env, requests = [], pages = [], drawn = [], held = new Map();
    doc.parseHtml = true;
    t.mock.method(globalThis, 'fetch', async (url, init) => {
        requests.push(String(url));
        return words(String(url), init) || Response.json({ receipts: [] });
    });
    const feed = el('div', { className: 'chat-messages' }), input = el('textarea', { attrs: { id: 'chat-input' } });
    const field = el('div', { className: 'chat-field' }, el('div', { className: 'chat-text-row' }, input));
    doc.body.append(feed, el('div', { className: 'chat-input-wrap' }, field));
    Object.assign(feed, { scrollTop: 120, clientHeight: 600, scrollHeight: 2400 });
    // The newest claim of the reader's place is the only current one (chat_reading_position.js).
    let claims = 0, menu;
    const reading = { cancel() {}, scroll() {}, remember() {}, stick: true,
        claim() { const mine = ++claims; return () => mine === claims; } };
    const pager = host ? createChatHistoryPager({
        fetchPage: async (cursor, { around: address }) => { pages.push(address || cursor); return host(address || cursor); },
        applyPage: (rows, { id }, ids) => { drawn.push(id); held.set(id, ids); take(...rows); },
        releasePages: (gone) => {
            const ids = new Set();
            for (const { id } of gone) {
                for (const row of held.get(id) || []) ids.add(row);
                held.delete(id);
            }
            const retained = new Set([...held.values()].flatMap(rows => [...rows]));
            // These pages have no viewport or selection hold. Use the room's actual row retirement.
            const stamps = classifyHistoryStamps(feed, ids, retained, () => new Set());
            retireHistoryNodes(ids, stamps, new Set(), seen, { release(node) {
                receipts.released(node);
                replies.release(node);
                media.release(node);
                node.remove();
            } });
        },
    }) : { around: async (address) => { pages.push(address); return around(address); } };
    const reveal = createHistoryReveal({ feed, records: new Map(), present: () => true, reading, pager });
    const actions = createMessageActions();
    const replies = createChatReplies({ chatId: ROOM, feed, input, key: 'ouro_chat_reply', actions, navigate, reading: () => reading,
        history: () => reveal, onAdopt: (node) => menu.refresh(node) });
    const media = createChatMedia({ formatMsgTime: () => null, senderLabel: () => 'Ouroboros', replies });
    const draw = createTextBubbles({ chatMedia: media, replies, feed });
    menu = createChatRowMenu({ feed, replies, actions, cardOf: () => null, readControls: () => ({}),
        checkPending: (node) => receipts.checkPending(node) });
    const handlers = new Map(), seen = new Set();
    const receipts = createRowReceipts({ messagesDiv: feed, chatId: ROOM, ws: {}, onWs: (type, fn) => handlers.set(type, fn),
        isMyThread: () => true, gone: () => false, withStableViewport: (write) => write(), chatMedia: media, liveCardRecords: new Map(),
        replies, rowMenu: menu, retire: (node) => node.remove() });
    let open = true;
    const close = () => {
        if (!open) return;
        open = false;
        for (const owner of [receipts, menu, replies, media]) owner.destroy();
        env.restore();
    };
    t.after(close);
    const add = (text, role, markdown, ts, isProgress, opts) => {
        const { meta, ts: at, legacyKey, messageKey } = messageIdentity(text, role, ts, isProgress, opts, ROOM);
        if (seen.has(messageKey)) return false;
        seen.add(messageKey);
        const { bubble } = draw(text, role, { markdown, ts: at, isProgress, meta, legacyKey, opts });
        feed.append(bubble);
        return bubble;
    };
    // chat.js `roomVisit`: a check made now holds for this visit of the room alone; leaving ends it for good.
    let visits = 0, away = false;
    const visit = () => { const at = visits; return () => !away && at === visits; };
    const take = (...rows) => { for (const it of rows) assert.equal(letterRow(receipts.complete(it), feed, add, null, replies, visit), true); };
    const letters = () => feed.querySelectorAll('.peer-letter-card');
    if (host) pager.acceptRecent(host(null));
    const popup = () => doc.body.querySelector('.chat-row-menu');
    const strip = () => field.children.find((node) => node.classList.contains('chat-quote--composer') && node.dataset.motion !== 'shut') || null;
    return { ...env, feed, input, reading, replies, receipts, pager, requests, pages, popup, strip, close, take,
        leave: () => { visits += 1; away = true; }, back: () => { away = false; },
        fire: (type, frame) => handlers.get(type)(frame),
        parts: () => letters().map((node) => node.dataset.letterPart),
        part: (name, task = TASK) => letters().find((node) => node.dataset.letterPart === name && node.dataset.letterTask === task),
        // What the reader has in front of them: the letters drawn, by how many pages and from which one, their place and their draft.
        view: () => [letters(), drawn.length, pager.getState().firstPage.requestCursor, feed.scrollTop, input.value, strip()],
        marked: () => feed.querySelectorAll('.is-quote-target'),
        toasts: () => doc.body.querySelectorAll('.toast').map((node) => node.textContent),
        reply: (node) => node.querySelector(':scope > .chat-message-actions > .chat-message-reply'),
        press: (node) => node.querySelector('.peer-letter-text').emit('contextmenu', { clientX: 40, clientY: 50 }),
        items: () => (popup()?.querySelectorAll('[data-row-action]') || []).map((node) => node.dataset.rowAction),
        item: (kind) => popup()?.querySelector(`[data-row-action="${kind}"]`) || null,
        kept: () => JSON.parse(storage.get('ouro_chat_reply') || 'null'),
        says: () => ['lead', 'author', 'room', 'text'].map((name) => strip()?.querySelector(`.chat-quote-${name}`)?.textContent ?? null),
        // The owner's own saved message with this quote above it, and a press on that quote.
        async jump(ref) {
            const mine = draw('And the short row?', 'user', { meta: { clientMessageId: `m-${ref.letter_part}`, ownerChatId: ROOM },
                opts: { reply: { row_address: rowAt(9), reply_to: ref } } }).bubble;
            feed.append(mine);
            mine.querySelector('.chat-quote-main').click();
            await settle();
            return feed.querySelectorAll('.is-quote-target');
        } };
}

const story = [saved(1), saved(2, asked()), saved(3, replied), saved(4, done())];

test('each open part of a letter takes Reply: its writer, its own words and the saved row that first states them', (t) => {
    const r = letterRoom(t);
    r.take(...story, ...story);  // replayed: the same parts, once each
    assert.deepEqual(r.parts(), ['letter', 'question:q-1', 'answered:q-1', 'answer']);
    r.input.value = 'And the short row?';
    for (const [name, second, author, whose, words] of [['letter', 1, 'Ouroboros', null, 'Count the chairs in the north hall.'],
        ['question:q-1', 2, 'Velm', '· the other Ouroboros', QUESTION], ['answered:q-1', 3, 'Ouroboros', null, ANSWERED],
        ['answer', 4, 'Velm', '· the other Ouroboros', 'There are 48 chairs.']]) {
        const node = r.part(name), [part, question] = name.split(':');
        r.reply(node).click();
        assert.deepEqual(r.says(), ['Reply here · Quoting', author, whose, words], name);
        assert.match(r.strip().querySelector('.chat-quote-main').getAttribute('aria-label'),
            new RegExp(`^Reply here · Quoting ${author}${whose ? ', the other Ouroboros' : ''}(, [^:]+:\\d\\d)?: ${words.replace('?', '\\?')}$`), name);
        assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: rowAt(second), letter_part: part } }, 'the row and the part, no passage');
        const { address, letter_id: letter, question_id: asks, task_id: task, author_label: label, kind } = r.kept();
        assert.deepEqual([address, letter, asks, task, label, kind], [`letter:${part}:${rowAt(second)}`, LETTER, question, TASK, author, 'peer_letter']);
        // The row menu and the keyboard offer the same Reply, beside Copy and nothing that reads the part as a message.
        r.press(node);
        assert.deepEqual(r.items(), ['reply', 'copy'], name);
        r.input.emit('keydown', { key: 'Escape' });
        assert.deepEqual([r.strip(), r.input.value], [null, 'And the short row?'], 'Esc drops the quote, never the draft');
        r.reply(node).focus();
        assert.equal(r.doc.activeElement.emit('keydown', { key: 'F10', shiftKey: true }).defaultPrevented, true);
        r.item('reply').click();
        assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: rowAt(second), letter_part: part } }, name);
        assert.equal(node.hasAttribute('data-row-address'), false, 'a part never stands for the row that drew it');
    }
    assert.deepEqual(r.requests, [], 'staging a quote reads and sends nothing');
});

test('two Ouroboroses of one name stay apart: the name is literal, and the other one is said to be the other', (t) => {
    const r = letterRoom(t);
    r.take(saved(2, { ...asked(), to: 'Ouroboros' }));
    r.reply(r.part('letter')).click();
    assert.deepEqual(r.says().slice(0, 3), ['Reply here · Quoting', 'Ouroboros', null]);
    r.reply(r.part('question:q-1')).click();
    assert.deepEqual(r.says().slice(0, 3), ['Reply here · Quoting', 'Ouroboros', '· the other Ouroboros']);
    assert.equal(r.kept().author_label, 'Ouroboros');
});

test('a failed letter quote save warns and drops the older target without losing the current draft', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const r = letterRoom(t);
    r.take(saved(1), saved(2, asked()));
    r.input.value = 'And the short row?';
    r.reply(r.part('letter')).click();
    assert.deepEqual([r.kept().letter_part, r.toasts()], ['letter', []]);
    t.mock.method(globalThis.sessionStorage, 'setItem', () => { throw new Error('quota'); });
    r.reply(r.part('question:q-1')).click();
    assert.equal(r.kept(), null, 'a reload finds no older quote beside the draft');
    assert.deepEqual(r.toasts(), ['This quote will only be kept until this tab reloads.']);
    assert.deepEqual([r.says()[3], r.replies.frameField(), r.input.value],
        [QUESTION, { reply_to: { row_address: rowAt(2), letter_part: 'question' } }, 'And the short row?']);
});

test('parts shown before their row is saved hold Reply; one save enables it for all of them, in the menu already open', async (t) => {
    const r = letterRoom(t);
    r.take(unsaved(2, asked()));
    const letter = r.part('letter'), question = r.part('question:q-1');
    assert.deepEqual([r.reply(letter), r.reply(question)], [null, null]);
    r.press(question);
    const menu = r.popup(), [reply, copy] = [r.item('reply'), r.item('copy')];
    assert.deepEqual([reply.disabled, reply.getAttribute('aria-busy')], [true, 'true']);
    await new Promise((resolve) => setTimeout(resolve, 5));  // past the ledger's own zero timer
    await settle();
    assert.deepEqual(r.requests, [`/api/chat/receipts?${new URLSearchParams({ chat_id: String(ROOM), pending: keyAt(2) })}`],
        'the press asks for this very save, once');
    r.fire('chat_row_saved', receipt(2));
    assert.ok(r.popup() === menu && r.item('reply') === reply && r.item('copy') === copy && r.part('question:q-1') === question,
        'the same part, menu and items');
    assert.deepEqual([reply.disabled, reply.getAttribute('aria-busy')], [false, null]);
    reply.click();
    assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: rowAt(2), letter_part: 'question' } });
    r.reply(letter).click();
    assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: rowAt(2), letter_part: 'letter' } });
});

test('whichever row of a part is saved first names it, also a save that beat its own frame; a later one renames nothing', (t) => {
    const r = letterRoom(t);
    r.take(unsaved(1), unsaved(2, { phase: 'queued' }));
    r.fire('chat_row_saved', receipt(2));
    const quoted = () => { r.reply(r.part('letter')).click(); return r.replies.frameField().reply_to.row_address; };
    assert.equal(quoted(), rowAt(2));
    r.fire('chat_row_saved', receipt(1));
    r.take(saved(3, replied));
    assert.equal(quoted(), rowAt(2));
    r.fire('chat_row_saved', receipt(4));
    r.take(unsaved(4, done()));
    r.reply(r.part('answer')).click();
    assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: rowAt(4), letter_part: 'answer' } }, 'the early save was kept');
    // The receipt can be lost: a saved row that states the part again serves it as well, in a menu already open.
    r.take(unsaved(5, asked()));
    r.press(r.part('question:q-1'));
    const held = r.item('reply');
    assert.equal(held.disabled, true);
    r.take(saved(3, { ...replied, ...asked() }));
    assert.deepEqual([r.item('reply') === held, held.disabled], [true, false]);
    held.click();
    assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: rowAt(3), letter_part: 'question' } });
});

test('words the receiver holds back are no message to quote; the fact that releases them states them and their writer, the held one never', (t) => {
    const r = letterRoom(t), held = asked({ text: null, held: 'peer_silent' });
    r.take(saved(1, held));
    const question = r.part('question:q-1');
    assert.equal(r.reply(question), null);
    assert.deepEqual([r.press(question).defaultPrevented, r.popup()], [undefined, null], 'nothing to offer: the browser keeps its own menu');
    assert.ok(r.reply(r.part('letter')), 'the letter beside it is open');
    // Each fact names the other side itself, and the host reads the writer where it reads the words: on the quoted row.
    r.take(saved(2, { ...asked(), to: 'Ouroboros', to_seed: '' }), saved(1, held));  // an earlier page then replays the held fact
    assert.equal(r.part('question:q-1'), question);
    r.reply(question).click();
    assert.deepEqual([r.says().slice(1), r.kept().author_label, r.replies.frameField()], [['Ouroboros', '· the other Ouroboros', QUESTION], 'Ouroboros',
        { reply_to: { row_address: rowAt(2), letter_part: 'question' } }]);
    assert.deepEqual([question.querySelector('.chat-relay-from [data-i18n-authored]').textContent, question.getAttribute('aria-label')],
        ['Ouroboros', 'Question from Ouroboros to Ouroboros about the letter'], 'the note names the writer its Reply does');
});

test('words too long for the card are quoted once its own Read brought them, never after a failed one; a reply left empty is a reply', async (t) => {
    let answer = null;
    const r = letterRoom(t, { words: () => answer });
    r.take(saved(4, done(null, { text: null, text_chars: 9001, answer_chars: 9002 })));
    for (const name of ['letter', 'answer']) {
        const node = r.part(name), read = () => node.querySelector('[data-letter-read]');
        assert.deepEqual([r.reply(node), r.press(node).defaultPrevented], [null, undefined], name);
        answer = Response.json({ reason_code: 'letter_words_unavailable' }, { status: 503 });
        read().click();
        await settle();
        assert.match(node.querySelector('.peer-letter-text').textContent, /could not be read now/);
        assert.equal(r.reply(node), null, 'a refusal is no word of the letter');
        answer = new Response(`\nThe ${name} opens here.\nThen it goes on.`);
        read().click();
        await settle();
        r.reply(node).click();
        assert.deepEqual([r.says()[3], r.replies.frameField(), read()],
            [`The ${name} opens here.`, { reply_to: { row_address: rowAt(4), letter_part: name } }, null]);
    }
    r.close();
    const empty = letterRoom(t);
    empty.take(saved(4, done('')));
    empty.reply(empty.part('answer')).click();
    assert.deepEqual([empty.says()[3], empty.kept().snippet], ['The reply is empty.', ''], 'the line about it is ours, never its words');
});

test('one letter id under two works is two letters, each quoted by its own row', (t) => {
    const r = letterRoom(t);
    r.take(saved(1), saved(2, {}, { task_id: 'roof-survey' }));
    assert.deepEqual(r.parts(), ['letter', 'letter']);
    for (const [task, second] of [[TASK, 1], ['roof-survey', 2]]) {
        r.reply(r.part('letter', task)).click();
        assert.deepEqual([r.replies.frameField().reply_to.row_address, r.kept().task_id], [rowAt(second), task]);
    }
});

test('a quote lands on its exact part whichever row draws it: here without a read, else on the page around its saved row', async (t) => {
    const ref = stored(2, 'question', 'Velm', QUESTION, { question_id: 'q-1' });
    const whole = letterRoom(t);
    whole.take(...story);
    assert.deepEqual([await whole.jump(ref), whole.pages], [[whole.part('question:q-1')], []]);
    assert.deepEqual([await whole.jump(stored(4, 'answer', 'Velm', 'There are 48 chairs.')), whole.pages], [[whole.part('answer')], []]);
    whole.close();
    // After a reload only a later row of the same letter is on the page: it draws the letter the quote names.
    const later = letterRoom(t);
    later.take(saved(4, done()));
    assert.deepEqual([await later.jump(stored(1, 'letter', 'Ouroboros', 'Count the chairs in the north hall.')), later.pages],
        [[later.part('letter')], []]);
    later.close();
    // The question is on no row here: its page is read around the saved row, and another row there may draw it first.
    const read = letterRoom(t, { around: async (address) => {
        read.take(saved(3, { ...replied, question: { question_id: 'q-1', text: QUESTION } }), saved(2, asked()));
        return { status: 'applied', anchor: { state: 'found', row_address: address, chat_id: ROOM, history_id: 'progress:2' } };
    } });
    read.take(saved(4, done()), saved(1, asked({ text: null, held: 'peer_silent' })));  // held here is not yet its words
    assert.deepEqual([await read.jump(ref), read.pages], [[read.part('question:q-1')], [rowAt(2)]]);
});

test('a room that moved is opened with what finds the part there; a failed or overtaken read leaves the reader where they were', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a notice's own time
    const ref = stored(1, 'letter', 'Ouroboros', 'Count the chairs in the north hall.'), opened = [];
    let answer = { status: 'anchor', anchor: { state: 'moved', chat_id: 77 } }, release;
    const r = letterRoom(t, { around: () => answer, navigate: async (address, chatId, _current, locate) => {
        opened.push([address, chatId, locate]);
        return { state: 'found' };
    } });
    const place = () => [r.feed.scrollTop, r.reading.stick, r.input.value, r.strip()];
    r.input.value = 'My draft';
    const before = place();
    await r.jump(ref);
    assert.deepEqual(opened.map(([address, chatId]) => [address, chatId]), [[rowAt(1), 77]]);
    answer = { status: 'error', error: new TypeError('offline') };
    r.reading.stick = true;
    assert.deepEqual([await r.jump(ref), place()], [[], before], 'a failed read moves nothing');
    assert.equal(r.doc.body.querySelectorAll('.toast').at(-1)?.textContent, 'Could not load the quoted message. Try again.');
    // The slow read of one quote never lands over the quote pressed after it.
    answer = new Promise((resolve) => { release = resolve; });
    assert.deepEqual(await r.jump(ref), []);
    r.take(saved(2, asked({ text: QUESTION }), { task_id: 'roof-survey' }));
    const second = r.part('question:q-1', 'roof-survey');
    assert.deepEqual(await r.jump(stored(2, 'question', 'Velm', QUESTION, { question_id: 'q-1', task_id: 'roof-survey' })), [second]);
    r.take(saved(1));
    release({ status: 'applied', anchor: { state: 'found', row_address: rowAt(1), history_id: 'progress:1' } });
    await settle();
    assert.deepEqual(r.feed.querySelectorAll('.is-quote-target'), [second]);
    r.close();
    const there = letterRoom(t);
    there.take(saved(4, done()));
    assert.equal(opened[0][2].find(there.feed), there.part('letter'), 'the new room looks for the part, not for its row');
    assert.equal(letterNote(there.feed, { ...ref, letter_id: 'letter-2' }), null);
});

// An answer too long for its card, and the owner's quote of it: made once its own Read had opened it.
const LONG = saved(4, done(null, { answer_chars: 9002 })), OPEN = 'The answer opens here.', QUOTED = stored(4, 'answer', 'Velm', OPEN);
const wordsUrl = (part) => `/api/tasks/${TASK}/artifacts/${LETTER}.${part}.txt?letter=${LETTER}`;
const refuse = (status, code) => () => Response.json({ reason_code: code }, { status });
const AGAIN = 'Could not load the quoted message. Try again.';
const REFUSALS = [[refuse(503, 'letter_words_unavailable'), AGAIN], [() => { throw new TypeError('offline'); }, AGAIN],
    [refuse(409, 'answer_not_retained'), 'Saved history that may hold the quoted message could not be read.']];
// The quoted row stands on a page of its own, which the room does not show: its newest page holds another work's letter,
// and the older history below that cannot be read now.
const ELSEWHERE = saved(8, {}, { task_id: 'roof-survey' });
const pageAt = (place, ...rows) => ({ messages: rows, page_cursor: `at:${place}`, next_cursor: `before:${place}`, has_more: true, window: {},
    anchor: { state: 'found', row_address: place, chat_id: ROOM, history_id: rows[0].history_id } });
const pagesOf = ({ row_address: place }, ...rows) => (ask) => {
    if (ask === place) return pageAt(place, ...rows);
    if (ask === null) return { ...pageAt('newest', ELSEWHERE), anchor: null };
    throw new TypeError('offline');
};
// Both parts with a Read of their own: the letter as its first fact states it, and that answer.
const FAR = [[stored(1, 'letter', 'Ouroboros', OPEN), saved(1, { text: null, text_chars: 9001 })], [QUOTED, LONG]];

// Every navigation below opens a distinct chain and delivers just one row.
const separatePages = (...rows) => ask => ask === null ? { ...pageAt('newest', ELSEWHERE), anchor: null }
    : pageAt(ask, rows.find(row => row.row_address === ask));

test('a jump to released words keeps the question through page retirement, in either direction', async (t) => {
    const held = saved(1, asked({ text: null, held: 'peer_silent' }));
    const released = saved(2, asked());
    const r = letterRoom(t, { host: separatePages(held, released, ELSEWHERE) });
    const readPage = (row) => r.pager.around(row.row_address, () => true);
    await readPage(held);
    const note = r.part('question:q-1');
    assert.equal(r.reply(note), null);
    assert.deepEqual(await r.jump(stored(2, 'question', 'Velm', QUESTION, { question_id: 'q-1' })), [note]);
    const check = (row) => {
        assert.deepEqual(r.pager.getState().cachedPages.map(page => page.requestCursor), [`at:${row.row_address}`]);
        assert.deepEqual([r.part('question:q-1'), note.dataset.historyId, note.dataset.historySource, note.dataset.historyOffset],
            [note, row.history_id, 'progress', String(row.history_position.offset)]);
        assert.equal(note.querySelector('.peer-letter-text').textContent, QUESTION);
        r.reply(note).click();
        assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: released.row_address, letter_part: 'question' } });
    };
    check(released);
    await readPage(held);  // the older fact keeps the same place, but supplies none of its open words
    check(held);
    await readPage(ELSEWHERE);
    assert.equal(r.part('question:q-1'), undefined, 'no page in the room holds the question now');
    assert.deepEqual(r.requests, []);
});

test('an opened long answer survives a non-overlapping page of the same part without reading again', async (t) => {
    const later = saved(5, done(null, { answer_chars: 9002 }));
    const r = letterRoom(t, { host: separatePages(LONG, later), words: () => new Response(OPEN) });
    await r.pager.around(LONG.row_address, () => true);
    const note = r.part('answer');
    note.querySelector('[data-letter-read]').click();
    await settle();
    for (const row of [later, LONG]) {
        await r.pager.around(row.row_address, () => true);
        assert.deepEqual([r.part('answer'), note.dataset.historyId, note.querySelector('.peer-letter-text').textContent],
            [note, row.history_id, OPEN]);
        r.reply(note).click();
        assert.deepEqual(r.replies.frameField(), { reply_to: { row_address: LONG.row_address, letter_part: 'answer' } });
    }
    assert.deepEqual(r.requests, [wordsUrl('answer')]);
});

test('Read and release restore one Copy button and the menu copies the same whole words', async (t) => {
    const whole = '\n**The hall is ready.**\nSecond line.';
    const r = letterRoom(t, { words: () => new Response(whole) });
    const prior = Object.getOwnPropertyDescriptor(globalThis, 'navigator'), copied = [];
    Object.defineProperty(globalThis, 'navigator', { configurable: true,
        value: { clipboard: { writeText: async (words) => { copied.push(words); } } } });
    t.after(() => {
        if (prior) Object.defineProperty(globalThis, 'navigator', prior);
        else delete globalThis.navigator;
    });
    const held = saved(1, asked({ text: null, held: 'peer_silent' }));
    const released = saved(2, asked());
    const buttons = (node) => node.querySelectorAll(':scope > .chat-message-copy, :scope > .chat-message-actions > .chat-message-copy');
    r.take(held, LONG);
    const question = r.part('question:q-1'), answer = r.part('answer');
    assert.deepEqual([buttons(question).length, buttons(answer).length], [0, 0]);
    answer.querySelector('[data-letter-read]').click();
    await settle();
    r.take(released, held, LONG, released);
    for (const [note, words] of [[question, QUESTION], [answer, whole]]) {
        assert.equal(buttons(note).length, 1);
        buttons(note)[0].click();
        r.press(note);
        assert.deepEqual(r.items(), ['reply', 'copy']);
        r.item('copy').click();
        await settle();
        assert.deepEqual(copied.slice(-2), [words, words]);
    }
    assert.deepEqual(copied, [QUESTION, QUESTION, whole, whole]);
    assert.deepEqual(r.requests, [wordsUrl('answer')]);
});

test('a quote of a part too long for its card lands on its open words, read before anything moves; a quote pressed meanwhile keeps its own landing', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a landing's own mark
    const reads = [];
    const r = letterRoom(t, { words: () => new Promise((resolve) => { reads.push(() => resolve(new Response(OPEN))); }) });
    r.take(saved(2, asked()), LONG);
    const note = r.part('answer');
    const seen = () => [r.feed.querySelectorAll('.is-quote-target'), r.feed.scrollTop, note.querySelector('.peer-letter-text').textContent, Boolean(r.reply(note))];
    const before = seen();
    await r.jump(QUOTED);
    assert.deepEqual([seen(), reads.length], [before, 1], 'nothing moves until the words are here');
    await r.jump(stored(2, 'question', 'Velm', QUESTION, { question_id: 'q-1' }));
    const elsewhere = seen();
    assert.deepEqual([elsewhere[0], elsewhere.slice(2)], [[r.part('question:q-1')], before.slice(2)]);
    reads[0]();
    await settle();
    assert.deepEqual(seen(), elsewhere, 'words that come after another choice open and move nothing');
    await r.jump(QUOTED);
    await r.jump(QUOTED);
    assert.equal(reads.length, 2, 'a quote pressed twice is read once');
    reads[1]();
    await settle();
    const [marked, top, words, reply] = seen();
    assert.deepEqual([marked, words, reply], [[note], OPEN, true]);
    assert.notEqual(top, elsewhere[1]);
    assert.deepEqual(r.requests, Array(2).fill(wordsUrl('answer')));
});

test('words that cannot be read now land nowhere: the view, the live edge, the draft and the closed part stay, and the notice says so', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a notice's own time
    let answer;
    const r = letterRoom(t, { words: () => answer() });
    r.take(LONG);
    r.input.value = 'My draft';
    const note = r.part('answer'), read = note.querySelector('[data-letter-read]');
    const seen = () => [r.feed.scrollTop, r.reading.stick, r.input.value, r.strip(), note.querySelector('.peer-letter-text').textContent, read.disabled, r.reply(note)];
    const before = seen();
    for (const [given, told] of REFUSALS) {
        answer = given;
        assert.deepEqual([await r.jump(QUOTED), seen(), r.toasts().at(-1)], [[], before, told]);
    }
    answer = () => new Response(OPEN);
    assert.deepEqual(await r.jump(QUOTED), [note], 'the next press reads again');
});

test('a long part on a page not shown yet: its words are read while the reader\'s page stands, then that page comes once, already open', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a landing's own mark
    for (const [ref, source] of FAR) {
        const reads = [];
        const r = letterRoom(t, { host: pagesOf(ref, source), words: () => new Promise((resolve) => { reads.push(() => resolve(new Response(OPEN))); }) });
        r.input.value = 'My draft';
        const before = r.view();
        assert.deepEqual([await r.jump(ref), r.view()], [[], before], 'the page is found and its words are not here: nothing is replaced');
        assert.deepEqual([r.pages, r.requests], [[ref.row_address], [wordsUrl(ref.letter_part)]]);
        reads[0]();
        await settle();
        const note = r.part(ref.letter_part), [shown, pages, first, top, draft] = r.view();
        assert.deepEqual([r.marked(), note.querySelector('.peer-letter-text').textContent, Boolean(r.reply(note))], [[note], OPEN, true]);
        assert.deepEqual([shown.map((node) => node.dataset.letterTask).includes('roof-survey'), pages, first, draft], [false, 2, `at:${ref.row_address}`, 'My draft']);
        assert.notEqual(top, before[3]);
        assert.deepEqual([r.pages.length, r.requests.length, r.toasts()], [1, 1, []], 'the page and its words, each read once');
        r.close();
    }
});

test('a page whose long words cannot be read replaces nothing: the reader\'s page and its own Retry, the live edge and the draft stay', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a notice's own time
    for (const [ref, source] of FAR) {
        let answer;
        const r = letterRoom(t, { host: pagesOf(ref, source), words: () => answer() });
        r.input.value = 'My draft';
        await r.pager.older();  // the room's own failed read, whose Retry is not the jump's to take
        const seen = () => [...r.view(), r.reading.stick, r.pager.getState().retryDirection, r.pager.getState().error];
        const before = seen();
        assert.deepEqual(before.slice(-3, -1), [true, 'older']);
        for (const [given, told] of REFUSALS) {
            answer = given;
            assert.deepEqual([await r.jump(ref), seen(), r.toasts().at(-1)], [[], before, told], ref.letter_part);
        }
        answer = () => new Response(OPEN);
        assert.deepEqual([await r.jump(ref), r.view()[1]], [[r.part(ref.letter_part)], 2], 'the next press reads both again');
        r.close();
    }
});

test('words that come, or are refused, after another choice draw and say nothing; ↓ stops their read', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a landing's own mark
    for (const late of [() => new Response(OPEN), refuse(503, 'letter_words_unavailable')]) {
        const reads = [];
        const r = letterRoom(t, { host: pagesOf(QUOTED, LONG), words: (_url, { signal }) => new Promise((resolve) => {
            reads.push({ signal, end: () => resolve(late()) });
        }) });
        const here = r.part('letter', 'roof-survey');
        await r.jump(QUOTED);
        assert.deepEqual(await r.jump(stored(8, 'letter', 'Ouroboros', 'Count the chairs in the north hall.', { task_id: 'roof-survey' })), [here]);
        const chosen = r.view();
        reads[0].end();
        await settle();
        assert.deepEqual([r.view(), r.marked(), r.toasts()], [chosen, [here], []]);
        await r.jump(QUOTED);
        r.reading.claim();  // ↓ takes the reader's place, then reads the present
        assert.equal((await r.pager.latest(() => true)).status, 'applied');
        assert.deepEqual(reads.map(({ signal }) => signal.aborted), [false, true]);
        reads[1].end();
        await settle();
        assert.deepEqual([r.parts(), r.marked(), r.toasts()], [['letter'], [], []]);
        r.close();
    }
});

test('a landing reads the long words of the quoted part alone', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a landing's own mark
    const letter = stored(1, 'letter', 'Ouroboros', 'Count the chairs in the north hall.'), long = { text: null, text_chars: 9001 };
    for (const [ref, ...rows] of [
        [stored(4, 'answer', 'Velm', 'There are 48 chairs.'), saved(4, done())],  // whole on its card
        [stored(4, 'letter', 'Ouroboros', 'Count the chairs in the north hall.'), LONG],  // only the answer beside it is long
        [letter, saved(1), saved(2, { ...long, letter_id: 'letter-2' }), saved(3, long, { task_id: 'roof-survey' })],  // another letter's, another work's
    ]) {
        const r = letterRoom(t, { host: pagesOf(ref, ...rows) });
        assert.deepEqual([await r.jump(ref), r.pages, r.requests], [[r.part(ref.letter_part)], [ref.row_address], []]);
        r.close();
    }
});

test('a Read answered after its room was left, or after its card left the room, draws nothing; the next press reads again', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // a landing's own mark
    const reads = [];
    const r = letterRoom(t, { words: (url) => (url === wordsUrl('letter') ? new Promise((resolve) => reads.push(resolve)) : null) });
    r.take(saved(1, { text: null, text_chars: 9001 }));
    const note = r.part('letter'), read = note.querySelector('[data-letter-read]'), text = note.querySelector('.peer-letter-text');
    const seen = () => [text.textContent, read.disabled, r.reply(note)];
    const untouched = [text.textContent, false, null];
    // The room left; left and already returned to; the card taken from the room by its page.
    const gone = [[r.leave, r.back], [() => { r.leave(); r.back(); }, () => {}], [() => note.remove(), () => r.feed.append(note)]];
    for (const [go, come] of gone) {
        for (const answer of [() => new Response(WORDS), refuse(503, 'letter_words_unavailable')]) {
            read.click();
            go();
            reads.at(-1)(answer());
            await settle();
            assert.deepEqual(seen(), untouched);
            come();
        }
    }
    assert.equal(reads.length, 6, 'each press read anew');
    // A quote's jump keeps its own claim: it shares the read under way and opens what that press no longer may.
    read.click();
    r.leave();
    r.back();
    await r.jump(stored(1, 'letter', 'Ouroboros', 'Count the chairs in the north hall.'));
    reads.at(-1)(new Response(WORDS));
    await settle();
    assert.deepEqual([text.textContent, note.querySelector('[data-letter-read]'), reads.length], [WORDS, null, 7]);
    r.close();
});
