// A sender line, a default author word, a Skill Review control and a record download say themselves again in the
// interface language without losing what the row keeps (review of #5639: sender attribution, disclosures, toasts).
import assert from 'node:assert/strict';
import test from 'node:test';

import { createChatMedia } from '../modules/chat_media.js';
import { createUnconfirmedSends } from '../modules/chat_attachments.js';
import { createRoomRetirement } from '../modules/room_retire.js';
import { authorOf, normalizeReplyRef } from '../modules/chat_reply_quote.js';
import { renderSkillReviewDisclosure } from '../modules/skill_review_card.js';
import { createTextBubbles } from '../modules/chat_text_bubble.js';
import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { formatMsgTime, terminalTimeNote } from '../modules/utils.js';
import { senderLabel } from '../modules/chat_activity.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';

const ENGLISH = { language: 'en', english: true, entries: {} };
const PAYLOAD = { language: 'ru', english: false, entries: {
    System: { text: 'Система', provenance: 'owner' },
    'code:chat.sender.you': { text: 'Вы', provenance: 'owner' },
    'code:chat.sender.ouroboros': { text: 'Уроборос', provenance: 'owner' },
    Ouroboros: { text: 'Уроборос из закрепа', provenance: 'owner' },
    'Download the review record': { text: 'Скачать отчёт рецензента' },
    'Hide review': { text: 'Скрыть отзыв' },
    'Connected place': { text: 'Подключённое место' },
    'Source work: {task_id}': { text: 'Источник: {task_id}' },
    'code:media.photo_attachment': { text: 'Фотография' },
    'code:media.multiple_images': { text: 'Изображения' },
    'code:code.copy': { text: 'Копировать' },
    'code:media.copy_message': { text: 'Копировать сообщение' },
    'code:chat.send_unconfirmed': { text: 'Нет подтверждения сохранения.' },
    'code:chat.saved_delivery_unconfirmed': { text: 'Сохранено; доставка не подтверждена.' },
    'code:chat.send_again': { text: 'Повторить отправку' },
    'code:chat.send_discard': { text: 'Убрать' },
    'code:chat.send_as_new_short': { text: 'Как новое' },
    'code:chat.send_as_new': { text: 'Отправить как новое сообщение' },
    'Show review': { text: '<img src=x onerror=alert(1) ' },
} };

test('one default-author lookup: the stronger exact pin, else the shared code; other roles and supplied names stay', () => {
    const prior = currentPayload();
    try {
        applyPayload(ENGLISH);
        assert.equal(authorOf('system'), 'System');
        applyPayload(PAYLOAD);
        // No exact pin of `System`: the code's owner pin. A pin of `Ouroboros` itself outranks the code's generated entry.
        assert.equal(authorOf('system'), 'Система');
        assert.equal(authorOf('user'), 'Вы');
        applyPayload({ language: 'ru', english: false, entries: { ...PAYLOAD.entries,
            'code:chat.sender.ouroboros': { text: 'Уроборос', provenance: 'generated', source: 'Ouroboros' } } });
        assert.equal(authorOf('assistant'), 'Уроборос из закрепа');
        assert.equal(authorOf('user'), 'Вы');
        assert.equal(authorOf('tool'), '');
        assert.equal(authorOf('system', { passive: true }), 'Система');
        // A supplied name is the host's data and never translated, whatever the memory knows.
        const ref = normalizeReplyRef({ role: 'system', author_label: 'System', snippet: 'kept' });
        assert.equal(ref.author_label, 'System');
        assert.equal(normalizeReplyRef({ role: 'tool', snippet: 'kept' }).author_label, '');
    } finally { applyPayload(prior); }
});

test('the exact pin a bubble reads is the pin a reply quote and a search author read', () => {
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: { System: { text: 'Система', provenance: 'owner' } } });
        assert.equal(authorOf('system'), 'Система', 'the context-notice browser pin (no code entry) reaches the quote and the search');
        applyPayload({ language: 'ru', english: false, entries: { 'code:chat.sender.system': { text: 'Система', provenance: 'owner' } } });
        assert.equal(authorOf('system'), 'Система', 'a code pin alone is read too');
    } finally { applyPayload(prior); }
});

test('a translated Skill Review control with an unfinished tag renders as its characters', () => {
    const prior = currentPayload();
    try {
        applyPayload(PAYLOAD);
        const html = renderSkillReviewDisclosure('## Findings\nbody', null, { render: () => '' });
        const label = /<span class="skill-review-toggle-label">([^<]*)<\/span>/.exec(html)[1];
        assert.ok(!html.includes('<img'), 'no element comes from the translation');
        assert.equal(label, '&lt;img src=x onerror=alert(1) ');
    } finally { applyPayload(prior); }
});

function bubbles(feed) {
    return createTextBubbles({ feed, chatMedia: { attachCopyControl() {}, own() {} }, replies: { decorate() {} } });
}

test('a resay keeps a place attribution and the download target; the control follows its disclosure', () => {
    const prior = currentPayload(), env = installDom();
    try {
        const feed = document.createElement('div');
        const draw = bubbles(feed);
        const origin = { task_id: 'source-work', binding_id: 'place', source_event_id: 'event',
            label: 'Telegram · Sample room', url: 'https://example.test/source' };
        const review = draw('## Findings', 'system', { meta: { systemType: 'skill_review' }, opts: { skillReview: { skill: 'a', jobId: 'j' } } }).bubble;
        const evidence = draw('Review saved.', 'system', { meta: { systemType: 'review_record' }, opts: { evidenceRef: { href: '/api/tasks/t1/review', label: 'Download the review record' } } }).bubble;
        const placed = draw('A place\'s words', 'user', { meta: {}, opts: { presenceContact: origin } }).bubble;
        const thinking = draw('Working', 'assistant', { isProgress: true, meta: {} }).bubble;
        for (const bubble of [review, evidence, placed, thinking]) feed.appendChild(bubble);
        // The flat fixture draws a sender line's word as the element's own text, without a text node.
        for (const [bubble, word] of [[review, 'Skill Review'], [evidence, 'System'], [thinking, 'Thought']]) bubble.querySelector('.sender').textContent = word;
        const toggleLabel = review.querySelector('.skill-review-toggle-label');
        const link = evidence.querySelector('[data-live-line-evidence]');
        const opened = review.querySelector('[data-skill-review-full]');
        // The words a page in English drew (the link always carries its source label).
        link.dataset.english = 'Download the review record';
        link.textContent = 'Download the review record';
        const sender = placed.querySelector('.sender');
        // The flat fixture doesn't materialize the sender's text from markup.
        const lead = document.createTextNode('You');
        sender.prepend(lead);
        const [, separator, attribution] = sender.childNodes;
        toggleLabel.textContent = 'Show review';
        applyPayload(PAYLOAD);
        const reported = pendingMisses().length;
        draw.resayNotices();
        assert.deepEqual(sender.childNodes, [lead, separator, attribution], 'the sender and attribution nodes are the same nodes');
        assert.equal(lead.data, 'Вы');
        assert.equal(attribution.href, origin.url);
        assert.equal(attribution.textContent, 'Telegram · Sample room');
        assert.equal(feed.querySelector('[data-live-line-evidence]'), link, 'the mounted link is the same node');
        assert.equal(link.textContent, 'Скачать отчёт рецензента');
        assert.equal(review.querySelector('[data-skill-review-full]'), opened, 'the opened review is not replaced');
        // The flat fixture draws the disclosure's children flat, so an open review's `Hide review` is a browser check;
        // a control's translation with an unfinished tag is its literal characters.
        assert.equal(toggleLabel.textContent, '<img src=x onerror=alert(1) ');
        assert.equal(evidence.querySelector('.sender').textContent, 'Система', 'a default author word reads its code');
        assert.equal(review.querySelector('.sender').textContent, 'Skill Review', 'the sender word the memory lacks stays');
        assert.equal(thinking.querySelector('.sender').textContent, 'Thought', 'a pin of `System` rewrites no other sender word');
        // A pinned or missing translation read again reports nothing to the generator.
        assert.equal(pendingMisses().length, reported);
    } finally { restoreDom(env.prior); applyPayload(prior); }
});

test('a forward is said again in the interface language on its own node, with the writer Telegram named as given', () => {
    const prior = currentPayload(), env = installDom();
    try {
        applyPayload(ENGLISH);
        const feed = document.createElement('div'), draw = bubbles(feed);
        const [named, unnamed] = ['Vera {name}', ''].map((forwarded_from) => {
            const { bubble } = draw('Yes, publish it', 'user', { meta: {}, opts: { reply: { forwarded_from } } });
            feed.appendChild(bubble);
            return bubble.querySelector('.sender-forwarded');
        });
        assert.deepEqual([named.textContent, unnamed.textContent], ['· forwarded from Vera {name}', '· forwarded']);
        applyPayload({ language: 'eo', english: false, entries: { 'forwarded from {name}': { text: 'plusendita de {name}' },
            'code:chat.forwarded': { text: 'plusendita' } } });
        const reported = pendingMisses().length;
        draw.resayNotices();
        assert.deepEqual(feed.querySelectorAll('.sender-forwarded').map((node) => node.textContent), ['· plusendita de Vera {name}', '· plusendita']);
        assert.equal(feed.querySelector('.sender-forwarded'), named);
        assert.equal(pendingMisses().length, reported);
    } finally { restoreDom(env.prior); applyPayload(prior); }
});

test('a backwards selection of a notice literal stays on the same Text after the dictionary changes', () => {
    const prior = currentPayload(), env = installDom();
    try {
        const draw = bubbles(env.mount);
        applyPayload(ENGLISH);
        const task = 'Work & ID <42>', template = 'Saved {task} in Main.';
        const notice = { code: 'example', template, values: { task }, details: 'Literal facts: <do not translate>' };
        const original = template.replace('{task}', task);
        const { bubble } = draw(original, 'system', { meta: { systemType: 'notice_example' }, opts: { reply: { notice } } });
        env.mount.appendChild(bubble);
        const body = bubble.querySelector('.message');
        const words = body.appendChild(document.createTextNode(original));
        // The DOM double doesn't model the browser resetting endpoints when Text.data is set.
        // The offsets below must still be restored explicitly, and still run backwards.
        const start = original.indexOf(task);
        const selection = { rangeCount: 1, anchorNode: words, focusNode: words, anchorOffset: start + task.length, focusOffset: start,
            setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
                Object.assign(this, { anchorNode, anchorOffset, focusNode, focusOffset });
            } };
        document.getSelection = () => selection;
        applyPayload({ ...PAYLOAD, entries: { [template]: { text: 'В главной комнате сохранилась задача {task}.' },
            [task]: { text: 'Do not translate this value' } } });
        const misses = pendingMisses().length;
        draw.resayNotices();
        assert.equal(body.firstChild, words);
        assert.equal(words.data, `В главной комнате сохранилась задача ${task}.`);
        assert.equal(selection.anchorNode, words);
        assert.equal(selection.focusNode, words);
        assert.ok(selection.anchorOffset > selection.focusOffset);
        assert.equal(words.data.slice(selection.focusOffset, selection.anchorOffset), task);
        assert.equal(pendingMisses().length, misses);
    } finally { restoreDom(env.prior); applyPayload(prior); }
});

test('mounted text, media and completion dates reword without disturbing their children or displayed instant', () => {
    const prior = currentPayload(), env = installDom();
    const chatMedia = createChatMedia({ formatMsgTime, senderLabel: () => 'You', stampNodeTimestamp: () => {} });
    try {
        applyPayload(ENGLISH);
        const at = '2026-02-02T09:10:00Z', ended = '2026-02-01T09:05:00Z';
        const draw = bubbles(env.mount);
        const text = draw('literal', 'user', { ts: at, meta: {} }).bubble;
        const media = chatMedia.bubbleFrameNode({ role: 'user', ts: at }, document.createElement('div'));
        const terminalTime = { source: 'executor_terminal', occurred_at: ended };
        const project = draw('Completed', 'system', { ts: at, meta: { systemType: 'project_completion_summary', projectId: '1' },
            opts: { terminalTime } }).bubble;
        env.mount.append(text, media, project);
        const original = formatMsgTime(at), times = [text, media].map(row => row.querySelector('.msg-time'));
        const literal = times.map(node => {
            const input = node.appendChild(document.createElement('input'));
            input.value = 'unchanged';
            const clock = node.appendChild(document.createTextNode(original.short));
            return { node, input, clock };
        });
        const terminal = project.querySelector('.msg-time'), [shown, spoken] = terminal.children;
        const oldTerminal = terminal.title;
        assert.match(oldTerminal, /Task ended.*Notification added/);
        // A sort anchor no longer equals the time shown in the grouped row.
        media.dataset.ts = String(Date.parse('2026-01-01T00:00:00Z'));
        applyPayload(PAYLOAD);
        draw.resayNotices();
        const current = formatMsgTime(at);
        assert.notEqual(current.full, original.full, 'Intl actually changed which date was shown');
        for (const { node, input, clock } of literal) {
            assert.deepEqual(node.childNodes, [input, clock]);
            assert.equal(input.value, 'unchanged');
            assert.equal(clock.data, current.short);
            assert.equal(node.title, current.full);
        }
        assert.deepEqual(terminal.children, [shown, spoken]);
        assert.notEqual(terminal.title, oldTerminal);
        const completion = terminalTimeNote(terminalTime, at);
        assert.equal(terminal.title, completion.full);
        assert.equal(spoken.textContent, completion.full);
        assert.equal(shown.textContent, completion.short);
    } finally { chatMedia.destroy(); restoreDom(env.prior); applyPayload(prior); }
});

test('retired rooms rebase plain notice selections and defer selected rich notices until actual release', async () => {
    const prior = currentPayload(), env = installDom();
    let selection = null;
    const listeners = new Map();
    document.getSelection = () => selection;
    document.addEventListener = (type, fn) => { if (!listeners.has(type)) listeners.set(type, new Set()); listeners.get(type).add(fn); };
    document.removeEventListener = (type, fn) => listeners.get(type)?.delete(fn);
    document.dispatchEvent = ({ type }) => { for (const fn of [...(listeners.get(type) || [])]) fn(); };
    document.createRange = () => ({
        setStart(startContainer, startOffset) {
            assert.ok(startOffset <= startContainer.data.length); Object.assign(this, { startContainer, startOffset });
        },
        setEnd(endContainer, endOffset) {
            assert.ok(endOffset <= endContainer.data.length); Object.assign(this, { endContainer, endOffset });
        },
        get collapsed() { return this.startContainer === this.endContainer && this.startOffset === this.endOffset; },
        intersectsNode(node) { return node.contains(this.startContainer) || node.contains(this.endContainer); },
    });
    const choose = (range) => ({ anchorNode: range.endContainer, anchorOffset: range.endOffset,
        focusNode: range.startContainer, focusOffset: range.startOffset, rangeCount: 1, isCollapsed: false, getRangeAt: () => range,
        setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
            Object.assign(this, { anchorNode, anchorOffset, focusNode, focusOffset });
        } });
    const inst = { page: env.mount };
    const rooms = createRoomRetirement({ instances: new Map([['p', inst]]) });
    let copyWords;
    const draw = createTextBubbles({ feed: env.mount, kept: () => inst.keptRanges,
        chatMedia: { attachCopyControl(_node, words) { copyWords = words; }, own() {} }, replies: { decorate() {} } });
    const task = 'Work & ID <42>', template = 'A very very long prefix before {task}.', english = template.replace('{task}', task);
    const options = { meta: { systemType: 'notice_example' }, opts: { reply: { notice: { code: 'example', template, values: { task } } } } };
    const russian = { ...PAYLOAD, entries: { [template]: { text: 'Задача: {task}.' } } };
    try {
        for (const markdown of [false, true]) {
            applyPayload(ENGLISH);
            const { bubble } = draw(english, 'system', { ...options, markdown });
            env.mount.appendChild(bubble);
            const body = bubble.querySelector('.message');
            const leaf = body.appendChild(document.createTextNode(english));
            const range = document.createRange(), start = english.indexOf(task);
            range.setStart(leaf, start); range.setEnd(leaf, start + task.length);
            selection = choose(range);
            rooms.putAway('p');
            assert.equal(inst.page.hidden, true);
            selection = null;  // WebKit drops the native selection when the room goes inert.
            applyPayload(russian);
            draw.resayNotices();
            if (markdown) {
                assert.equal(body.firstChild, leaf);
                assert.equal(leaf.data, english, 'the rich selected subtree stays while the room is away');
                assert.equal(copyWords(), english, 'Copy follows what remains shown');
                draw.resayNotices();
                assert.equal(listeners.get('selectionchange').size, 1, 'no duplicate deferred writer');
            } else assert.equal(leaf.data, `Задача: ${task}.`);
            inst.page.hidden = false;
            rooms.show('p');
            selection = { ...choose(range), anchorNode: null, focusNode: null };  // no surviving native endpoints
            rooms.restoreSelection(inst);
            assert.equal(inst.keptRanges, null);
            assert.equal(selection.anchorNode, leaf);
            assert.equal(leaf.data.slice(selection.focusOffset, selection.anchorOffset), task, 'restored backwards on the same literal');
            await Promise.resolve();
            if (markdown) {
                assert.equal(body.firstChild, leaf, 'the restored native selection still holds the rich notice');
                selection = null;
                document.dispatchEvent(new Event('selectionchange'));
                assert.notEqual(body.firstChild, leaf);
                assert.match(body.innerHTML, /Задача:/);
                assert.equal(copyWords(), `Задача: ${task}.`);
                assert.equal(listeners.get('selectionchange').size, 0);
            }
            bubble.remove();
        }
        const stale = env.mount.appendChild(document.createTextNode('short'));
        inst.keptRanges = [[stale, 0, stale, 75]];
        rooms.restoreSelection(inst);
        assert.equal(inst.keptRanges, null, 'old invalid coordinates are released without touching the live selection');
        assert.equal(selection, null);
    } finally { restoreDom(env.prior); applyPayload(prior); }
});

test('live and replay media frames, a quiz and its literal contact name keep their nodes while chrome changes', () => {
    const prior = currentPayload(), env = installDom(), feed = env.mount;
    const chatMedia = createChatMedia({ senderLabel, durableChatMediaUrl: () => '', stampNodeTimestamp() {},
        insertMessageNode: node => feed.appendChild(node) });
    const draw = createTextBubbles({ feed, chatMedia, replies: { decorate() {} } });
    try {
        applyPayload(ENGLISH);
        const place = { task_id: 'source-work', binding_id: 'place', source_event_id: 'event', url: 'https://example.test/source' };
        const photo = { role: 'assistant', type: 'photo', task_id: 't1', row_address: 'row:1@a#id', image_base64: 'aGVsbG8=',
            caption: 'Caption', reply_author_label: 'Ouroboros', reply_author_default: true, presence_contact: place };
        const live = chatMedia.buildMediaBubble(photo);
        chatMedia.buildGallery('photos', photo, live);
        chatMedia.buildGallery('photos', photo, chatMedia.buildMediaBubble({ ...photo, row_address: 'row:1@b#id' }));
        const quiz = chatMedia.bubbleFrameNode({ role: 'assistant', quiz: { presence_contact: { ...place, label: 'Connected place' } },
            reply_author_label: 'Ouroboros' }, document.createElement('div'));
        const card = chatMedia.bubbleFrameNode({ role: 'assistant', reply_author_label: 'Ouroboros', reply_author_default: true }, document.createElement('div'));
        const attachment = feed.appendChild(document.createElement('img'));
        attachment.alt = 'Photo attachment';  // owner-supplied filename happens to match the UI word
        feed.append(quiz, card);
        const link = live.querySelector('[data-contact-source]'), quizLink = quiz.querySelector('[data-contact-source]');
        const group = live.querySelector('.chat-group-title'), alt = live.querySelector('[data-default-photo-alt]');
        const copy = chatMedia.attachCopyControl(live, 'Caption');
        copy.focus();
        const captions = live.querySelectorAll('[data-reply-caption]');
        applyPayload(PAYLOAD);
        const misses = pendingMisses().length;
        draw.resayNotices();
        assert.equal(feed.querySelector('.chat-message-copy'), copy);
        assert.equal(document.activeElement, copy);
        assert.equal(copy.title, 'Копировать');
        assert.equal(copy.getAttribute('aria-label'), 'Копировать сообщение');
        assert.equal(live.querySelector('.sender').firstChild.data, authorOf('assistant'));
        assert.equal(card.querySelector('.sender').textContent, authorOf('assistant'));
        assert.match(quiz.innerHTML, /class="sender">Ouroboros<\/div>/, 'the supplied name equals a default but has no default provenance');
        assert.equal(quizLink.textContent, 'Connected place');
        assert.equal(live.querySelector('[data-contact-source]'), link);
        assert.equal(link.href, place.url);
        assert.equal(link.textContent, 'Подключённое место');
        assert.equal(link.title, 'Источник: source-work');
        assert.equal(group.textContent, 'Изображения');
        assert.equal(alt.alt, 'Фотография');
        assert.equal(attachment.alt, 'Photo attachment');
        assert.deepEqual(captions.map(({ dataset }) => [dataset.sourceAuthor, dataset.sourceAuthorDefault]),
            [['Ouroboros', '1'], ['Ouroboros', '1']], 'grouped captions keep their canonical labels and default provenance');
        assert.equal(pendingMisses().length, misses);
    } finally { chatMedia.destroy(); restoreDom(env.prior); applyPayload(prior); }
});

test('unconfirmed-send actions repaint with their original focus, handler and message id', () => {
    const prior = currentPayload(), env = installDom(), feed = env.mount, draw = bubbles(feed);
    const sent = [];
    const sends = createUnconfirmedSends({ root: () => feed, onDomWrite: write => write(), send: frame => {
        sent.push(frame); return { status: 'sent' };
    }, compose: () => true, showToast() {} });
    try {
        applyPayload(ENGLISH);
        const make = id => {
            const bubble = draw('My own words', 'user', { meta: { clientMessageId: id } }).bubble;
            feed.appendChild(bubble);
            const frame = { type: 'chat', content: 'My own words', client_message_id: id, reply_to: 'row:1@quoted#id',
                reply_excerpt: { text: 'Selected', start_utf16: 0 } };
            sends.track(frame);
            return { bubble, frame };
        };
        const unsaved = make('id1'), unconfirmed = make('id2');
        sends.unsettle(['id1']);
        sends.settle({ role: 'user', client_message_id: 'id2', ingress_accepted: true });
        const note = unsaved.bubble.querySelector('[data-ingress-unconfirmed]');
        const saved = unconfirmed.bubble.querySelector('[data-ingress-saved="unconfirmed"]');
        // Supply the real leading text nodes that the flat fixture doesn't make for element.textContent.
        for (const n of [note, saved]) { const words = n.textContent; n.textContent = ''; n.prepend(document.createTextNode(words)); }
        const [again, asNew, discard] = note.querySelectorAll('[data-unconfirmed-action]');
        const only = saved.querySelector('[data-unconfirmed-action]');
        again.focus();
        applyPayload(PAYLOAD);
        draw.resayNotices();
        assert.deepEqual(note.querySelectorAll('[data-unconfirmed-action]'), [again, asNew, discard]);
        assert.equal(saved.querySelector('[data-unconfirmed-action]'), only);
        assert.equal(document.activeElement, again);
        assert.equal(note.firstChild.data, 'Нет подтверждения сохранения. ');
        assert.equal(saved.firstChild.data, 'Сохранено; доставка не подтверждена.');
        assert.deepEqual([again, asNew, discard, only].map(btn => btn.textContent),
            ['Повторить отправку', 'Как новое', 'Убрать', 'Как новое']);
        assert.equal(only.getAttribute('aria-label'), 'Отправить как новое сообщение');
        assert.deepEqual(sent, []);
        again.click();
        assert.deepEqual(sent, [unsaved.frame]);
    } finally { sends.release(); restoreDom(env.prior); applyPayload(prior); }
});
