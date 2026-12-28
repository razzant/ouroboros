import assert from 'node:assert/strict';
import test from 'node:test';
import { createTextBubbles } from '../modules/chat_text_bubble.js';
import { nextRevisionOrder } from '../modules/chat_timeline_order.js';
import { installDomDouble } from './dom_double.js';

test('a receipt-first append admits the already-started history read, but a real live revision still fences an older read', () => {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    const feed = el('div', { className: 'chat-messages' });
    doc.body.append(feed);
    const stamp = (node, row) => { node.dataset.rowAddress = row.row_address; };
    const draw = createTextBubbles({ feed, replies: { decorate: stamp, stamp }, chatMedia: { attachCopyControl() {}, own() {} } });
    const stem = 'row:1@2026-12-01T10:00:00Z#';
    const row = { role: 'assistant', pending_row: 'pending:fiction', row_address: `${stem}aaa`, stored_history_id: 'chat:5' };
    const live = (reply) => ({ meta: {}, opts: { reply } });
    const history = (readOrder, reply) => ({ meta: {}, opts: { historyId: 'chat:5', readOrder, reply } });
    try {
        const beforeAppend = nextRevisionOrder();
        const { bubble } = draw('Live words.', 'assistant', live(row));
        feed.append(bubble);
        const body = bubble.querySelector('.message');
        doc.selection = { isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ intersectsNode: (node) => node === bubble }) };
        assert.equal(draw.revise(bubble, 'Recorded words.', 'assistant', history(beforeAppend, row)), true);
        assert.equal(body.textContent, 'Live words.', 'actual changed words wait for the reader to let go');
        doc.selection = null;
        doc.emit('selectionchange');
        assert.equal(body.innerHTML, 'Recorded words.');

        const beforeEdit = nextRevisionOrder();
        const edit = { ...row, row_address: `${stem}bbb`, version_of: { address: row.row_address, version: 2 } };
        assert.equal(draw.revise(bubble, 'Newer words.', 'assistant', live(edit)), true);
        const stale = { ...edit, row_address: `${stem}ccc` };
        assert.equal(draw.revise(bubble, 'Stale words.', 'assistant', history(beforeEdit, stale)), false);
        assert.deepEqual([body.innerHTML, bubble.dataset.rowAddress], ['Newer words.', edit.row_address]);
    } finally { env.restore(); }
});

test('a user quote can be filled only by the first exact history row of a named held append', () => {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    const feed = el('div', { className: 'chat-messages' });
    doc.body.append(feed);
    const recovered = [];
    const replies = { decorate() {}, stamp() {}, syncDerivedQuestion: (...args) => recovered.push(args) };
    const draw = createTextBubbles({ feed, replies, chatMedia: { attachCopyControl() {}, own() {} } });
    const address = `row:1@2026-12-01T10:00:00Z#${'b'.repeat(12)}`;
    const pending = `pending:chat:1@2026-12-01T10:00:00Z#${'b'.repeat(64)}`;
    const row = { role: 'user', row_address: address, reply_to: { address: `row:1@2026-12-01T09:00:00Z#${'a'.repeat(12)}` } };
    const history = (historyId, reply = row) => ({ opts: { historyId, readOrder: nextRevisionOrder(), reply } });
    try {
        const { bubble } = draw('My reply.', 'user', { meta: {}, opts: { reply: { pending_row: pending } } });
        feed.append(bubble);
        assert.equal(draw.revise(bubble, 'My reply.', 'user', history('chat:11')), false);
        Object.assign(bubble.dataset, { rowAddress: address, storedHistoryId: 'chat:11' });
        assert.equal(draw.revise(bubble, 'My reply.', 'user', history('chat:10')), false);
        assert.equal(draw.revise(bubble, 'My reply.', 'user', history('chat:11', { ...row, row_address: address.replace('10:00', '11:00') })), false);
        assert.equal(draw.revise(bubble, 'My reply.', 'user', history('chat:11')), true);
        assert.equal(draw.revise(bubble, 'My reply.', 'user', history('chat:11')), false);
        assert.deepEqual(recovered, [[bubble, row, { savedPending: true }]]);
    } finally { env.restore(); }
});

test('a forward shown before its row could be read takes its writer from the first history copy, once', () => {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    const feed = el('div', { className: 'chat-messages' });
    doc.body.append(feed);
    const draw = createTextBubbles({ feed, replies: { decorate() {}, stamp() {} }, chatMedia: { attachCopyControl() {}, own() {} } });
    const address = `row:1@2026-12-01T10:00:00Z#${'b'.repeat(12)}`, meta = { senderLabel: 'Telegram (owner)' };
    const read = () => draw.revise(bubble, 'Yes, publish it', 'user', { meta, opts: { historyId: 'chat:11', readOrder: nextRevisionOrder(),
        reply: { role: 'user', row_address: address, forwarded_from: 'Vera' } } });
    const { bubble } = draw('Yes, publish it', 'user', { meta, opts: { reply: { pending_row: `pending:chat:1@2026-12-01T10:00:00Z#${'b'.repeat(64)}` } } });
    try {
        feed.append(bubble);
        Object.assign(bubble.dataset, { rowAddress: address, storedHistoryId: 'chat:11' });
        assert.equal(bubble.querySelector('.sender-forwarded'), null);
        assert.deepEqual([read(), read()], [true, false]);
        assert.equal(bubble.querySelector('.sender').textContent, 'Telegram (owner) · forwarded from Vera');
        assert.equal(bubble.querySelectorAll('.sender-forwarded').length, 1);
    } finally { env.restore(); }
});

test('a forward keeps the owner as its sender and names the writer after them; its words and Copy stay the words alone', () => {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    // A browser serializes text a node was given (utils.js escapeHtmlText reads it back); the double keeps written markup alone.
    const proto = Object.getPrototypeOf(doc.body), markup = Object.getOwnPropertyDescriptor(proto, 'innerHTML');
    Object.defineProperty(proto, 'innerHTML', { ...markup,
        get() { return this.html ?? this._text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); } });
    const feed = el('div', { className: 'chat-messages' }), copied = new Map();
    doc.body.append(feed);
    const draw = createTextBubbles({ feed, replies: { decorate() {} },
        chatMedia: { attachCopyControl(node, words) { copied.set(node, words); }, own() {} } });
    const said = (reply, role = 'user') => {
        const { bubble } = draw('Yes, publish it', role, { meta: { senderLabel: 'Telegram (owner)' }, opts: { reply } });
        return { sender: bubble.querySelector('.sender'), mark: bubble.querySelector('.sender-forwarded'),
            words: [bubble.querySelector('.message').textContent, copied.get(bubble)()] };
    };
    try {
        const typed = said({}), forward = said({ forwarded_from: 'Vera' }), unnamed = said({ forwarded_from: '' });
        const odd = said({ forwarded_from: '<b onclick=x>Vera</b> {name}' });
        assert.deepEqual([typed, forward, unnamed, odd].map(({ sender }) => sender.textContent), ['Telegram (owner)',
            'Telegram (owner) · forwarded from Vera', 'Telegram (owner) · forwarded', 'Telegram (owner) · forwarded from <b onclick=x>Vera</b> {name}']);
        for (const { words } of [typed, forward, unnamed, odd]) assert.deepEqual(words, ['Yes, publish it', 'Yes, publish it']);
        assert.deepEqual([typed.mark, odd.mark.children.length, odd.sender.querySelector('b')], [null, 0, null], 'a name is text, never markup');
        assert.equal(said({ forwarded_from: 'Vera' }, 'assistant').mark, null, 'only a message of the owner is a forward of theirs');
    } finally { Object.defineProperty(proto, 'innerHTML', markup); env.restore(); }
});
