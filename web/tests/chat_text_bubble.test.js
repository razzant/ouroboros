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
