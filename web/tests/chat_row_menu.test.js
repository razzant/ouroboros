// The row menu (chat_row_menu.js): one menu per bubble or root work card, reached by a right-click, Shift+F10 or the
// ContextMenu key on the focused row, or a long press on touch; its items are the row's own doors; Esc and an outside
// press close it and focus returns to the row. Native hit testing and real gestures are in the browser lane.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatRowMenu } from '../modules/chat_row_menu.js';
import { buildTimelineItemHtml } from '../modules/chat_activity.js';
import { createChatMedia } from '../modules/chat_media.js';
import { createChatReplies } from '../modules/chat_reply.js';
import { createRowReceipts } from '../modules/chat_row_receipts.js';
import { createTextBubbles } from '../modules/chat_text_bubble.js';
import { createMessageActions } from '../modules/message_actions.js';
import { cardControls, emptyWorkState } from '../modules/work_status.js';
import { paintConvertDoor } from '../modules/work_portal.js';
import { installDomDouble } from './dom_double.js';
import { fluentIcon } from '../modules/page_icons.js';

const menuRows = (menu) => menu?.querySelector(':scope > .ui-popup-body')?.children || [];

function fixture({ actions = undefined, selectText, phone = false, addressRow = undefined, measured = false, afterRelease } = {}) {
    const env = installDomDouble();
    const { doc, el } = env;
    const feed = el('div', { className: 'chat-messages' });
    doc.body.append(feed);
    // chat.js hands the menu the reading owner's measure, read on a browser frame: the frames wait until a test runs them.
    const frames = new Map(), reads = [];
    let nextFrame = 0;
    const frame = () => { const due = [...frames.values()]; frames.clear(); due.forEach((fn) => fn()); };
    if (measured) {
        window.requestAnimationFrame = (fn) => { frames.set(++nextFrame, fn); return nextFrame; };
        window.cancelAnimationFrame = (id) => { frames.delete(id); };
    }
    const flowTop = measured ? (node) => { reads.push(node); return node.rect.top - feed.rect.top; } : undefined;
    if (phone) {
        window.ouroLayout = { layout: 'stack' };
        window.matchMedia = () => ({ matches: true });
        feed.rect = { left: 0, top: 50, right: 390, bottom: 670, width: 390, height: 620 };
    }
    const started = [];
    const replies = {
        bubbleRef: (row) => (row.dataset.rowAddress && !row.querySelector('[data-text-unread]') ? { address: row.dataset.rowAddress } : null),
        cardRef: (record) => (record.replyable ? { address: `task:${record.groupId}` } : null),
        start: (ref) => started.push(ref.address),
        canSelect: row => Boolean(selectText && row.dataset.rowAddress), selectText,
    };
    const copied = [];
    const copy = el('button', { className: 'chat-message-copy' });
    copy.addEventListener('click', () => copied.push('bubble'));
    const link = el('a', { attrs: { href: 'https://example.com' }, text: 'a link' });
    const words = el('div', { className: 'message' }, link);
    const reference = el('button', { className: 'chat-quiz-project', attrs: { 'data-intent': 'open-project' } });
    const opened = [];
    reference.addEventListener('click', () => opened.push('project'));
    const bubble = el('div', { className: 'chat-bubble assistant', dataset: { rowAddress: 'row:1@t#a' } },
        el('div', { className: 'sender', text: 'Ouroboros' }), words,
        el('div', { className: 'system-message-actions' }, reference),
        el('div', { className: 'chat-message-actions' }, copy));
    const plain = el('div', { className: 'chat-bubble user' }, el('div', { className: 'message', text: 'unsaved echo' }));
    feed.append(bubble, plain);
    const activity = { phase: 'working' };
    const works = emptyWorkState();
    const cards = new Map();
    const episode = { token: {} };
    // chat.js's own wiring: the card's Stop… items come from its work, else from the card's own task controls.
    const menu = createChatRowMenu({ feed, replies, cardOf: (id) => cards.get(id),
        readControls: (record) => ({ ...cardControls(works, record.groupId), activity, legacy: true,
            episode: episode.token, resume: Boolean(record.resumeRunBtn) }), actions, addressRow, flowTop, afterRelease });
    const openMenu = () => doc.body.children.find((node) => node.classList.contains('chat-row-menu')) || null;
    const items = () => menuRows(openMenu()).map((node) => node.dataset.rowAction);
    const touch = (node, type, extra = {}) => node.emit(type, { pointerType: 'touch', isPrimary: true, pointerId: 1,
        clientX: 30, clientY: 60, ...extra });
    return { ...env, feed, cards, bubble, plain, copy, link, words, menu, started, copied, opened, activity, works, episode, openMenu, items, touch,
        frames, frame, reads, close() { menu.destroy(); env.restore(); } };
}

function workCard(f, { resume = false, stop = true, cancelPending = false } = {}) {
    const { el } = f;
    const title = el('div', { className: 'chat-live-title', text: 'Audit the projects' });
    const line = el('div', { className: 'chat-live-activity', text: 'Checking the third project' });
    const summary = el('div', { className: 'chat-live-summary', attrs: { role: 'button', tabindex: '0' } }, title, line);
    const actions = el('div', { className: 'chat-live-actions' });
    const card = el('div', { className: 'chat-live-card', dataset: { taskId: 't-1', portal: '1' } }, summary, actions);
    const pressed = [];
    const button = (label, key) => {
        const node = el('button', { className: 'btn btn-sm btn-default', text: label });
        node.addEventListener('click', () => pressed.push(key));
        actions.append(node);
        return node;
    };
    // A work card draws no Reply of its own (owner 17.10, Q9 B): the menu's Reply calls the reply path directly.
    const record = { groupId: 't-1', root: card, titleEl: title, activityEl: line, replyable: true,
        resumeRunBtn: resume ? button('Resume', 'resume') : null,
        cancelRunBtn: stop ? button('Stop…', 'stop') : null, cancelPendingPolicy: cancelPending ? 'finalize' : '' };
    const footer = el('button', { className: 'chat-live-bound-pointer', attrs: { 'data-intent': 'open-project' } });
    footer.addEventListener('click', () => pressed.push('project'));
    card.append(footer);
    const child = el('div', { className: 'chat-live-card subagent', dataset: { taskId: 'child' } },
        el('button', { className: 'chat-quiz-project', attrs: { 'data-intent': 'open-project' } }));
    card.insertBefore(child, footer);
    f.feed.append(card);
    f.cards.set('t-1', record);
    return { card, record, pressed, summary, child };
}

test('a right-click on a bubble opens its menu at the pointer: Reply, Copy, Open project, each the row\'s own door', () => {
    const f = fixture();
    try {
        const event = f.words.emit('contextmenu', { clientX: 40, clientY: 50 });
        assert.equal(event.defaultPrevented, true, 'the browser menu yields to the row menu');
        assert.deepEqual(f.items(), ['reply', 'copy', 'project']);
        const menu = f.openMenu();
        assert.equal(menu.getAttribute('role'), 'menu');
        assert.equal(menu.getAttribute('aria-label'), 'Message actions');
        assert.equal(menuRows(menu).every((item) => item.getAttribute('role') === 'menuitem'), true);
        assert.equal(menu.css.get('--ui-popup-left'), '40px', 'placed at the pointer');
        assert.equal(f.doc.activeElement, menuRows(menu)[0], 'keyboard focus enters the menu');
        menuRows(menu)[0].click();
        assert.deepEqual(f.started, ['row:1@t#a'], 'Reply quotes this row');
        assert.equal(f.openMenu(), null, 'an item closes the menu');
        f.words.emit('contextmenu', { clientX: 1, clientY: 1 });
        menuRows(f.openMenu())[1].click();
        assert.deepEqual(f.copied, ['bubble'], 'Copy is the bubble\'s own Copy');
        f.words.emit('contextmenu', { clientX: 1, clientY: 1 });
        menuRows(f.openMenu())[2].click();
        assert.deepEqual(f.opened, ['project'], 'Open project presses the row\'s Project reference');
    } finally { f.close(); }
});

// Spoken lines as a room draws and revises them: the real text bubble, its Copy binding and the real reply path.
function spokenRoom(t, { actions = createMessageActions() } = {}) {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    const prior = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const written = [];
    Object.defineProperty(globalThis, 'navigator', { configurable: true,
        value: { clipboard: { writeText: async (text) => { written.push(text); } } } });
    const feed = el('div', { className: 'chat-messages' });
    const input = el('textarea', { attrs: { id: 'chat-input' } });
    doc.body.append(feed, el('div', {}, el('div', { className: 'chat-text-row' }, input)));
    const replies = createChatReplies({ chatId: 1, feed, input, actions: createMessageActions(),
        reading: () => ({ cancel() {}, scroll() {}, remember() {}, stick: true }) });
    const media = createChatMedia({ replies });
    const draw = createTextBubbles({ chatMedia: media, replies, feed });
    const menu = createChatRowMenu({ feed, replies, cardOf: () => null, readControls: () => ({}),
        actions });
    const frame = (item, version) => ({
        meta: { source: 'live_call', projectId: '' },
        opts: { reply: { role: 'assistant', source: 'live_call', spoken: { call_id: 'call-1', item_id: item },
            row_address: `row:1@2026-11-27T10:00:00Z#${item}-v${version}` } },
    });
    const say = (item, words) => {
        const { bubble } = draw(words, 'assistant', frame(item, 1));
        feed.append(bubble);
        return bubble;
    };
    const revise = (bubble, item, words) => assert.equal(draw.revise(bubble, words, 'assistant', frame(item, 2)), true);
    const openOn = (bubble) => {
        bubble.querySelector('.message').emit('contextmenu', { clientX: 1, clientY: 1 });
        const open = doc.body.children.find((node) => node.classList.contains('chat-row-menu'));
        return (kind) => menuRows(open).find((node) => node.dataset.rowAction === kind);
    };
    t.after(async () => {
        await new Promise((resolve) => setImmediate(resolve));  // Copy's own mark is timed after the write settles
        menu.destroy(); replies.destroy(); media.destroy();
        if (prior) Object.defineProperty(globalThis, 'navigator', prior); else delete globalThis.navigator;
        env.restore();
    });
    return { replies, written, say, revise, openOn };
}

test('Copy in a menu opened before a spoken line was revised copies the words the same row shows at the press', (t) => {
    const room = spokenRoom(t);
    room.say('other', 'A neighbouring line.');
    const line = room.say('mine', 'We meet at ten.');
    const copy = line.querySelector('.chat-message-copy');
    copy.click();
    const menuCopy = room.openOn(line)('copy');
    assert.ok(menuCopy);
    room.revise(line, 'mine', 'We meet on Friday at ten.');
    const copies = line.querySelectorAll('.chat-message-copy');
    assert.equal(copies.length, 1, 'the row still has one Copy');
    assert.equal(copies[0], copy, 'the revision keeps the mounted Copy');
    assert.equal(menuCopy.isConnected, true, 'the original menu item stays mounted');
    menuCopy.click();
    assert.deepEqual(room.written, ['We meet at ten.', 'We meet on Friday at ten.'], 'one write per press: this row\'s words at that press');
});

test('Reply in a menu opened before a spoken line was revised quotes the same row\'s present words and address', (t) => {
    const room = spokenRoom(t);
    room.say('other', 'A neighbouring line.');
    const line = room.say('mine', 'We meet at ten.');
    const item = room.openOn(line);
    room.revise(line, 'mine', 'We meet on Friday at ten.');
    item('reply').click();
    const staged = room.replies.echoRow()?.reply_to;
    assert.deepEqual([staged?.address, staged?.snippet],
        ['row:1@2026-11-27T10:00:00Z#mine-v2', 'We meet on Friday at ten.']);
});

test('a registered action in a menu opened before a spoken line was revised acts on the row as it is at the press', (t) => {
    const actions = createMessageActions();
    const ran = [];
    actions.register({ key: 'share', label: 'Share', applies: (row) => row.role === 'assistant',
        run: (row) => ran.push([row.address, row.text, row.answerWords]) });
    const room = spokenRoom(t, { actions });
    room.say('other', 'A neighbouring line.');
    const line = room.say('mine', 'We meet at ten.');
    const item = room.openOn(line);
    room.revise(line, 'mine', 'We meet on Friday at ten.');
    item('share').click();
    assert.deepEqual(ran, [['row:1@2026-11-27T10:00:00Z#mine-v2', 'We meet on Friday at ten.',
        'We meet on Friday at ten.']], 'the action reads the present words and address, not those of the opening');
});

test('a link, a field or selected words keep the browser menu; a row with nothing to offer opens none', () => {
    const f = fixture();
    try {
        assert.equal(f.link.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, undefined);
        assert.equal(f.openMenu(), null);
        f.doc.selection = { isCollapsed: false, anchorNode: f.words };
        assert.equal(f.words.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, undefined, 'selected text stays copyable');
        f.doc.selection = { isCollapsed: true, anchorNode: f.words };
        f.words.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.ok(f.openMenu(), 'a collapsed caret is no selection');
        menuRows(f.openMenu())[0].click();
        // A right button selects the word under it (macOS) before contextmenu: that selection is the gesture's own.
        f.doc.selection = { isCollapsed: true, anchorNode: f.words };
        f.words.emit('pointerdown', { button: 2, pointerType: 'mouse', isPrimary: true, pointerId: 9 });
        let cleared = false;
        f.doc.selection = { isCollapsed: false, anchorNode: f.words, removeAllRanges() { cleared = true; } };
        assert.equal(f.words.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, true);
        assert.ok(f.openMenu(), 'the row menu opens over the word the right button selected');
        assert.equal(cleared, true, 'and that gesture-made selection goes');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        // The owner's own selection, there before the right button went down, keeps the browser's menu.
        f.words.emit('pointerdown', { button: 2, pointerType: 'mouse', isPrimary: true, pointerId: 10 });
        assert.equal(f.words.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, undefined);
        assert.equal(f.openMenu(), null);
        f.doc.selection = null;
        const event = f.plain.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.equal(event.defaultPrevented, undefined, 'an unsaved echo has no address and no Copy: nothing to offer');
        assert.equal(f.openMenu(), null);
    } finally { f.close(); }
});

test('Shift+F10 and the ContextMenu key open the focused row\'s menu; Esc closes it and focus returns', () => {
    const f = fixture();
    try {
        f.copy.focus();
        const key = f.copy.emit('keydown', { key: 'F10', shiftKey: true });
        assert.equal(key.defaultPrevented, true);
        const menu = f.openMenu();
        assert.ok(menu);
        assert.equal(f.doc.activeElement, menuRows(menu)[0]);
        menu.emit('keydown', { key: 'Escape', target: menuRows(menu)[0] });
        assert.equal(f.openMenu(), null);
        assert.equal(f.doc.activeElement, f.copy, 'focus returns to where it was in the row');
        f.copy.emit('keydown', { key: 'ContextMenu' });
        assert.ok(f.openMenu(), 'the ContextMenu key too');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        assert.equal(f.copy.emit('keydown', { key: 'F10' }).defaultPrevented, undefined, 'F10 alone is not the menu key');
        assert.equal(f.openMenu(), null);
    } finally { f.close(); }
});

test('a pointer-opened menu returns focus to the row itself on Esc; an outside press closes it', () => {
    const f = fixture();
    try {
        f.words.emit('contextmenu', { clientX: 5, clientY: 5 });
        assert.equal(f.bubble.getAttribute('tabindex'), '-1', 'the bubble can hold focus to be returned to');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        assert.equal(f.doc.activeElement, f.bubble);
        f.words.emit('contextmenu', { clientX: 5, clientY: 5 });
        f.feed.parent.emit('pointerdown', { target: f.doc.body });
        assert.equal(f.openMenu(), null, 'an outside press closes it');
    } finally { f.close(); }
});

test('a long touch press opens the menu where the finger is; the tap that ends it presses nothing', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture();
    try {
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 30, clientY: 60 });
        t.mock.timers.tick(449);
        assert.equal(f.openMenu(), null, 'not before the press is long');
        t.mock.timers.tick(1);
        const menu = f.openMenu();
        assert.ok(menu, 'a long press opens it');
        assert.equal(menu.css.get('--ui-popup-top'), '60px');
        assert.equal(f.words.emit('contextmenu', { clientX: 30, clientY: 60 }).defaultPrevented, true,
            'the contextmenu Android also fires for a long press is answered already');
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: 1 });
        const tap = menuRows(menu)[0].emit('click', { target: menuRows(menu)[0] });
        assert.equal(tap.defaultPrevented, true, 'the lifting finger does not press the item under it');
        assert.deepEqual(f.started, []);
        t.mock.timers.tick(1000);
        menuRows(menu)[0].click();
        assert.deepEqual(f.started, ['row:1@t#a'], 'a deliberate tap afterwards works');
    } finally { f.close(); }
});

test('a save before the 150 ms sink keeps the later text copy under the finger', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    let released = 0;
    const f = fixture({ afterRelease: () => { released++; } });
    const handlers = new Map();
    const receipts = createRowReceipts({ messagesDiv: f.feed, chatId: 1, ws: {}, onWs: (event, fn) => handlers.set(event, fn),
        isMyThread: () => true, gone: () => false, withStableViewport: (write) => write(),
        replies: { stamp(node, { row_address }) { node.dataset.rowAddress = row_address; } },
        chatMedia: {}, rowMenu: f.menu, liveCardRecords: new Map(), adoptHistory() {}, retire: node => node.remove() });
    try {
        const address = 'row:1@2026-12-01T10:00:00.000Z#abcdef012345', id = 'chat:13';
        const pending = `pending:chat:1@2026-12-01T10:00:00.000Z#${'a'.repeat(64)}`;
        const saved = f.el('div', { className: 'chat-bubble assistant', dataset: { rowAddress: address, historyId: id } },
            f.el('p', { text: 'The observation is ready.' }));
        delete f.bubble.dataset.rowAddress;
        f.bubble.dataset.pendingRow = pending;
        receipts.drew(f.bubble, []);
        f.feed.append(saved);
        receipts.drew(saved, [null, null, null, null, null, { historyId: id, reply: { row_address: address } }]);

        f.touch(saved.firstElementChild, 'pointerdown');
        t.mock.timers.tick(75);
        assert.deepEqual([saved.dataset.rowHeld, saved.dataset.rowPress, f.bubble.dataset.rowHeld], ['1', undefined, undefined]);
        handlers.get('chat_row_saved')({ chat_id: 1, pending_row: pending, row_address: address, stored_history_id: id });
        assert.deepEqual([f.bubble.isConnected, saved.isConnected], [false, true], 'the touched twin wins over the earlier one');
        t.mock.timers.tick(375);
        assert.equal(f.menu.anchor, saved);
        const reply = menuRows(f.openMenu())[0];
        f.touch(saved, 'pointerup');
        await Promise.resolve();
        assert.deepEqual([saved.dataset.rowHeld, saved.dataset.rowMenuOpen, released], [undefined, '1', 1]);
        f.touch(reply, 'pointerdown', { pointerId: 2 });
        reply.click();
        assert.deepEqual(f.started, [address]);
    } finally { receipts.destroy(); f.close(); }
});

test('a line or tile with just a pending Reply sinks after 150 ms, without marking a neighbour or the group', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture({ phone: true });
    try {
        const pending = { pendingRow: 'pending:row' };
        const line = f.el('div', { className: 'chat-live-line', dataset: { workReplyRow: 'system', ...pending } });
        const tile = f.el('div', { dataset: { replyTile: '1', ...pending } });
        const neighbour = f.el('div', { dataset: { replyTile: '1', rowAddress: 'row:1@t#other' } });
        const album = f.el('div', { className: 'chat-bubble assistant is-multiple', dataset: { mediaGroup: '1' } }, tile, neighbour);
        f.feed.append(line, album);
        for (const [target, face] of [[line, line], [tile, album]]) {
            f.touch(target, 'pointerdown');
            t.mock.timers.tick(149);
            assert.deepEqual([target.dataset.rowHeld, face.dataset.rowPress, neighbour.dataset.rowHeld, album.dataset.rowHeld],
                ['1', undefined, undefined, undefined]);
            t.mock.timers.tick(1);
            assert.equal(face.dataset.rowPress, 'hold');
            t.mock.timers.tick(300);
            const open = f.openMenu();
            const [reply] = menuRows(open);
            assert.deepEqual([f.items(), reply.disabled, f.doc.activeElement === open], [['reply'], true, true]);
            f.touch(target, 'pointercancel');
            assert.equal(target.dataset.rowHeld, undefined);
            open.emit('keydown', { key: 'Escape' });
            t.mock.timers.tick(1000);
        }
    } finally { f.close(); }
});

test('Select text releases the touched body to native handles without staging a reply', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const calls = [];
    const f = fixture({ selectText(row, point) { calls.push(point); row.dataset.selectText = '1'; } });
    const hold = () => f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 20, clientY: 40 });
    try {
        hold();
        t.mock.timers.tick(500);
        const item = menuRows(f.openMenu()).find(button => button.textContent === 'Select text');
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: 1 });
        item.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 2 });
        item.click();
        assert.deepEqual(calls, [{ x: 20, y: 40 }]);
        hold();
        t.mock.timers.tick(800);
        assert.equal(f.openMenu(), null);
        assert.equal(f.words.emit('contextmenu', { clientX: 20, clientY: 40 }).defaultPrevented, undefined);
        assert.deepEqual(f.started, []);
    } finally { f.close(); }
});

test('feed scroll cancels a pending hold, but not the release guard of an open menu', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = fixture();
    try {
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(200);
        assert.equal(f.bubble.dataset.rowPress, 'hold');
        f.feed.emit('scroll');
        assert.equal(f.bubble.dataset.rowPress, undefined, 'a waiting row stops sinking');
        assert.equal(f.bubble.dataset.rowHeld, undefined);
        t.mock.timers.tick(250);
        assert.equal(f.openMenu(), null, 'a pending press cannot open after a scroll');

        f.touch(f.words, 'pointerup');
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(450);
        const menu = f.openMenu();
        assert.ok(menu);
        f.feed.emit('scroll'); // a reflow can scroll the feed beneath the lifted row without closing its menu
        f.touch(f.words, 'pointerup');
        const reply = menuRows(menu)[0];
        const click = reply.emit('click', { isTrusted: true, detail: 1 });
        assert.deepEqual(f.started, [], 'reflow did not turn the original release into Reply');
        assert.equal(click.defaultPrevented, true);
        assert.equal(f.openMenu(), menu);
    } finally { f.close(); }
});

// Growth above taken back by the engine or the reading owner scrolls the feed while the row stays where the finger is:
// the press waits on. The place is read on the scroll's frame (or before the menu would open), never in the scroll
// event, and a place that moved more than a finger may ends the press, like a moving finger does.
const placeAt = (node, top) => { node.rect = { left: 0, top, right: 100, bottom: top + 30, width: 100, height: 30 }; };

test('a scroll that leaves the pressed place under a still finger keeps the waiting press', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = fixture({ measured: true });
    try {
        placeAt(f.words, 60);
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(200);
        assert.equal(f.bubble.dataset.rowPress, 'hold');
        const read = f.reads.length;
        f.feed.emit('scroll');  // growth above taken back: the words stay at 60
        assert.deepEqual([f.bubble.dataset.rowPress, f.reads.length, f.frames.size], ['hold', read, 1],
            'nothing is read in the scroll event');
        f.frame();
        assert.equal(f.bubble.dataset.rowPress, 'hold', 'the place stayed under the finger');
        t.mock.timers.tick(250);
        assert.ok(f.openMenu(), 'the still press opens its menu');
        assert.equal(f.bubble.dataset.rowPress, 'lift');
        f.touch(f.words, 'pointerup');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        assert.equal(f.openMenu(), null);

        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(200);
        f.feed.emit('scroll');
        t.mock.timers.tick(250);
        assert.ok(f.openMenu(), 'a still place opens the menu before the scroll\'s frame');
    } finally { f.close(); }
});

test('a scroll that moves the pressed place ends the waiting press, on its frame or before the menu would open', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = fixture({ measured: true });
    try {
        placeAt(f.words, 60);
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(200);
        placeAt(f.words, 60 - 135);  // the feed moved the words away (a follow, a jump)
        f.feed.emit('scroll');
        f.frame();
        assert.equal(f.bubble.dataset.rowPress, undefined, 'a place that moved puts the sinking row back');
        t.mock.timers.tick(250);
        assert.equal(f.openMenu(), null, 'and opens nothing');

        placeAt(f.words, 60);
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(200);
        placeAt(f.words, 60 + 40);
        f.feed.emit('scroll');  // its frame has not come when the press is due
        t.mock.timers.tick(250);
        assert.equal(f.openMenu(), null, 'the place is read before the menu opens');
        assert.equal(f.frames.size, 0, 'the ended press leaves no frame');
    } finally { f.close(); }
});

test('an unrelated pointer end does not end a pending or fired hold', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = fixture();
    try {
        f.touch(f.words, 'pointerdown');
        f.touch(f.words, 'pointerup', { pointerId: 2 });
        t.mock.timers.tick(450);
        const menu = f.openMenu();
        assert.ok(menu, 'the waiting finger is still down');
        f.touch(f.words, 'pointercancel', { pointerId: 2 });
        f.touch(f.words, 'pointerup');
        assert.equal(menuRows(menu)[0].emit('click', { isTrusted: true, detail: 1 }).defaultPrevented, true,
            'only the original pointer ends the fired hold');
        assert.deepEqual(f.started, []);
    } finally { f.close(); }
});

for (const end of ['pointerup', 'pointercancel']) {
    test(`${end} outside the feed still ends a hold whose captured row was detached`, (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const f = fixture();
        try {
            f.touch(f.words, 'pointerdown');
            t.mock.timers.tick(450);
            const reply = menuRows(f.openMenu())[0];
            f.bubble.remove();
            f.touch(reply, end); // the portalled target is in the document, not in the chat feed
            assert.equal(reply.emit('click', { isTrusted: true, detail: 1 }).defaultPrevented, true);
            assert.deepEqual(f.started, []);
        } finally { f.close(); }
    });
}

test('movement outside the feed past the tolerance ends a pending hold after capture changed', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = fixture();
    try {
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(200);
        assert.equal(f.bubble.dataset.rowPress, 'hold');
        f.touch(f.doc.body, 'pointermove', { clientY: 71 });
        assert.equal(f.bubble.dataset.rowPress, undefined);
        assert.equal(f.bubble.dataset.rowHeld, undefined);
        t.mock.timers.tick(250);
        assert.equal(f.openMenu(), null);
    } finally { f.close(); }
});

test('a hold also swallows its compatibility mousedown, but not the next independent mouse press', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = fixture();
    try {
        f.touch(f.words, 'pointerdown');
        t.mock.timers.tick(450);
        const [reply, copy] = menuRows(f.openMenu());
        assert.equal(f.doc.activeElement, reply);
        f.touch(f.words, 'pointerup');
        const mouse = { isTrusted: true, detail: 1 };
        const compatDown = copy.emit('mousedown', { ...mouse });
        assert.equal(compatDown.defaultPrevented && compatDown.stopped, true, 'the focus default is suppressed');
        // No compatibility click arrives. A real mouse button down disarms the old tail.
        reply.emit('pointerdown', { pointerType: 'mouse', pointerId: 2 });
        assert.equal(reply.emit('mousedown', { ...mouse }).defaultPrevented, undefined);
        assert.equal(reply.emit('click', { ...mouse }).defaultPrevented, undefined);
        assert.deepEqual(f.started, ['row:1@t#a']);
    } finally { f.close(); }
});

test("Android's contextmenu before the long press's time opens the menu once, and the lift presses nothing", (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture();
    try {
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 30, clientY: 60 });
        t.mock.timers.tick(300);
        assert.equal(f.words.emit('contextmenu', { clientX: 30, clientY: 60 }).defaultPrevented, true);
        const menu = f.openMenu();
        assert.ok(menu, 'the early contextmenu opens it');
        assert.equal(f.bubble.dataset.rowPress, 'lift', 'the row lifts as a long press would');
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), menu, 'the long press time opens no second menu');
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: 1 });
        assert.equal(menuRows(menu)[0].emit('click', { target: menuRows(menu)[0] }).defaultPrevented, true,
            'the lifting finger does not press the item under it');
        assert.deepEqual(f.started, []);
    } finally { f.close(); }
});

test('a tap 250 ms after a long press presses the item it meets, once; the lift\'s own click presses nothing', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture();
    const hold = (id) => {
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: id, clientX: 30, clientY: 60 });
        t.mock.timers.tick(450);
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: id });
        return f.openMenu();
    };
    const tap = (node, id) => {
        node.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: id, clientX: 30, clientY: 60 });
        node.emit('pointerup', { pointerType: 'touch', pointerId: id });
        return node.emit('click', { target: node, detail: 1 });
    };
    try {
        assert.equal(f.doc.captures.get('click')?.size || 0, 0, 'nothing listens for clicks on the document before a press');
        const menu = hold(1);  // this host sends no click for the hold
        t.mock.timers.tick(250);
        assert.equal(tap(menuRows(menu)[0], 2).defaultPrevented, undefined, 'the next finger presses Reply');
        assert.deepEqual(f.started, ['row:1@t#a'], 'once');
        assert.equal(f.openMenu(), null);
        // A host that does send the hold's click: that one presses nothing, the next finger's does.
        const again = hold(3);
        assert.equal(menuRows(again)[1].emit('click', { target: menuRows(again)[1], detail: 1 }).defaultPrevented, true);
        assert.deepEqual(f.copied, []);
        t.mock.timers.tick(250);
        tap(menuRows(again)[1], 4);
        assert.deepEqual(f.copied, ['bubble'], 'Copy, once');
        assert.equal(f.doc.captures.get('click')?.size || 0, 0, 'and nothing waits any more');
    } finally { f.close(); }
});

test('after the browser took the hold, or by the menu\'s keys, the next action acts at once; a right-click opens anew', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture();
    const hold = (id) => {
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: id, clientX: 30, clientY: 60 });
        t.mock.timers.tick(450);
        return f.openMenu();
    };
    try {
        const menu = hold(1);
        f.words.emit('pointercancel', { pointerType: 'touch', pointerId: 1 });
        t.mock.timers.tick(250);
        menuRows(menu)[0].emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 2 });
        assert.equal(menuRows(menu)[0].emit('click', { target: menuRows(menu)[0], detail: 1 }).defaultPrevented, undefined,
            'pointercancel, then a new finger');
        assert.deepEqual(f.started, ['row:1@t#a']);
        const keyed = hold(3);
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: 3 });
        assert.equal(f.doc.activeElement, menuRows(keyed)[0], 'the keyboard focus is in the menu the press opened');
        menuRows(keyed)[1].focus();
        menuRows(keyed)[1].emit('keydown', { key: 'Enter' });
        menuRows(keyed)[1].emit('click', { target: menuRows(keyed)[1], detail: 0 });
        assert.deepEqual(f.copied, ['bubble'], 'Enter presses Copy at once');
        // The contextmenu Android may still fire for a lifted hold opens nothing; a right-click after it does.
        hold(5);
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: 5 });
        f.doc.defaultView.emit('blur');  // the window lost the focus: the menu went
        assert.equal(f.openMenu(), null);
        assert.equal(f.words.emit('contextmenu', { clientX: 30, clientY: 60 }).defaultPrevented, true);
        assert.equal(f.openMenu(), null, 'the same hold is no second opening');
        f.words.emit('pointerdown', { button: 2, pointerType: 'mouse', isPrimary: true, pointerId: 6 });
        assert.equal(f.words.emit('contextmenu', { clientX: 40, clientY: 50 }).defaultPrevented, true);
        assert.ok(f.openMenu(), 'a right-click right after it opens the menu');
    } finally { f.close(); }
});

test('movement, a mouse, a second finger or a lift before the time is no long press', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture();
    try {
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 0, clientY: 0 });
        f.words.emit('pointermove', { pointerId: 1, clientX: 0, clientY: 11 });
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null, 'a scroll gesture moved the finger');
        f.words.emit('pointerdown', { pointerType: 'mouse', isPrimary: true, pointerId: 2, clientX: 0, clientY: 0 });
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null, 'a held mouse button is not a long press');
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: false, pointerId: 3, clientX: 0, clientY: 0 });
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null);
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 4, clientX: 0, clientY: 0 });
        f.words.emit('pointerup', { pointerId: 4 });
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null, 'a short tap');
        f.link.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 5, clientX: 0, clientY: 0 });
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null, 'a link keeps its own long press');
    } finally { f.close(); }
});

test('a work card offers Reply, Copy, Open project, Resume, Pause and Stop… exactly when the card does', () => {
    const f = fixture();
    try {
        const { card, record, pressed, summary, child } = workCard(f, { resume: true });
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.equal(f.openMenu().getAttribute('aria-label'), 'Work actions');
        assert.deepEqual(f.items(), ['reply', 'copy', 'project', 'resume', 'pause', 'stop']);
        assert.equal(menuRows(f.openMenu()).at(-1).textContent, 'Stop…', 'the card\'s own words');
        const press = (kind) => {
            summary.emit('contextmenu', { clientX: 1, clientY: 1 });
            menuRows(f.openMenu()).find((node) => node.dataset.rowAction === kind).click();
        };
        press('reply'); press('project'); press('resume'); press('stop');
        assert.deepEqual(pressed.splice(0), ['project', 'resume', 'stop'], 'each item presses the card\'s own control');
        assert.deepEqual(f.started.splice(0), ['task:t-1'], 'Reply quotes the work by its task address');
        // A child without its own loaded record cannot borrow its parent's Reply or work controls.
        child.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.equal(f.openMenu(), null);
        // What the card does not offer, the menu does not offer.
        record.resumeRunBtn.remove();
        f.activity.phase = 'budget_paused';
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.deepEqual(f.items(), ['reply', 'copy', 'project', 'stop'], 'a paused work: no Pause, Resume only when shown');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        f.activity.phase = 'working';
        record.cancelPendingPolicy = 'finalize';
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.deepEqual(f.items(), ['reply', 'copy', 'project', 'stop'], 'a pending stop offers only its escalation');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        record.cancelRunBtn.remove();
        record.replyable = false;
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.deepEqual(f.items(), ['copy', 'project'], 'a card that offers no Reply, settled without Stop…');
        assert.equal(card.contains(f.openMenu()), false, 'the menu is portalled outside the card');
    } finally { f.close(); }
});

test('a work card\'s Pause follows its work\'s controls, never the census phase', () => {
    const f = fixture();
    try {
        const { summary } = workCard(f);
        const work = (controls) => f.works.episodes.set('t-1', { work_id: 't-1', confirmed: true,
            episode: { task_id: 't-1', live: true }, controls });
        work([{ action: 'stop', target: 't-1' }]);
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.deepEqual(f.items(), ['reply', 'copy', 'project', 'stop'], 'the census says working; the work offers no Pause');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        work([{ action: 'pause', target: 't-1' }, { action: 'stop', target: 't-1' }]);
        f.activity.phase = 'budget_paused';
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.deepEqual(f.items(), ['reply', 'copy', 'project', 'pause', 'stop'], 'the work\'s Pause, whatever the census says');
    } finally { f.close(); }
});

test('a row menu opened before control withdrawal cannot stop, pause or resume, but keeps its reading actions', async (t) => {
    const f = fixture();
    const posts = [];
    t.mock.method(globalThis, 'fetch', async (url, init) => {
        if (init?.method === 'POST') posts.push(String(url));
        return { ok: true, json: async () => ({ ok: true, state: 'paused' }) };
    });
    const { card, record, pressed, summary } = workCard(f, { resume: true });
    const open = () => { f.menu.open(card, { anchor: summary }); return f.openMenu(); };
    const item = (menu, kind) => menu.querySelector(`[data-row-action="${kind}"]`);
    const stop = record.cancelRunBtn;
    try {
        summary.focus();
        const pause = item(open(), 'pause');
        f.activity.phase = 'budget_paused';  // Pause withdrawn, Stop still exists.
        pause.click();
        assert.deepEqual(posts, []);
        assert.equal(f.doc.activeElement, summary, 'a withdrawn press returns focus to its own row');

        f.activity.phase = 'working';
        const oldAttempt = item(open(), 'pause');
        f.episode.token = {};
        oldAttempt.click();
        assert.deepEqual(posts, [], 'the same visible button does not authorize a different attempt');
        const openedStop = item(open(), 'stop');
        stop.remove(); record.cancelRunBtn = null;
        assert.doesNotThrow(() => openedStop.click());
        assert.equal(f.doc.activeElement, summary, 'no successor control took focus');

        const openedResume = item(open(), 'resume');
        record.resumeRunBtn.remove(); record.resumeRunBtn = null;
        assert.doesNotThrow(() => openedResume.click());
        assert.deepEqual(pressed, []);
        assert.equal(f.doc.activeElement, summary);
        const reading = open();
        assert.deepEqual(f.items(), ['reply', 'copy', 'project']);
        item(reading, 'reply').click();
        assert.deepEqual(f.started, ['task:t-1']);
        assert.ok(item(open(), 'copy'), 'Copy remains a door on the same row');
        item(f.openMenu(), 'project').click();
        card.append(stop); record.cancelRunBtn = stop;
        item(open(), 'pause').click();
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(posts, ['/api/tasks/t-1/pause'], 'a current Pause uses the shared request once');
        assert.deepEqual(pressed, ['project']);
    } finally { f.close(); }
});

test('destroy closes an open menu and leaves no listener on the feed or the document', () => {
    const f = fixture();
    f.words.emit('contextmenu', { clientX: 1, clientY: 1 });
    assert.ok(f.openMenu());
    f.menu.destroy();
    assert.equal(f.openMenu(), null);
    assert.equal(f.feed.listenerCount(), 0);
    assert.equal(f.doc.captures.get('click')?.size || 0, 0);
    assert.equal(f.doc.captures.get('pointerdown')?.size || 0, 0);
    f.restore();
});

test('destroy disposes both document tracking during a held press and its guard after release', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    for (const release of [false, true]) {
        const f = fixture();
        try {
            f.touch(f.words, 'pointerdown');
            t.mock.timers.tick(release ? 450 : 200);
            if (release) f.touch(f.words, 'pointerup');
            assert.ok(f.doc.captures.get(release ? 'mousedown' : 'pointerup')?.size);
            f.menu.destroy();
            t.mock.timers.tick(500);
            assert.equal(f.openMenu(), null);
            assert.equal(f.bubble.dataset.rowPress, undefined);
            assert.equal(f.bubble.dataset.rowHeld, undefined);
            assert.ok([...f.doc.captures.values()].every((listeners) => listeners.size === 0));
        } finally { f.close(); }
    }
});

test('a bubble\'s menu lists the registered actions after its own doors, in their present words; a work card none', () => {
    const actions = createMessageActions();
    const ran = [];
    let speaking = false;
    actions.register({ key: 'read_aloud', label: 'Read aloud', applies: (row) => row.role === 'assistant',
        state: () => (speaking ? { label: 'Stop' } : null), run: (row, ctx) => ran.push([row.address, ctx.anchor]) });
    actions.register({ key: 'mine', label: 'Mine only', applies: (row) => row.role === 'user', run() {} });
    const f = fixture({ actions });
    try {
        f.words.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.deepEqual(f.items(), ['reply', 'copy', 'project', 'read_aloud']);
        assert.equal(menuRows(f.openMenu())[3].textContent, 'Read aloud');
        menuRows(f.openMenu())[3].click();
        assert.deepEqual(ran, [['row:1@t#a', f.bubble]], 'the action runs on this row');
        assert.equal(f.openMenu(), null);
        speaking = true;
        f.words.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.equal(menuRows(f.openMenu())[3].textContent, 'Stop', 'the words follow the action\'s own state');
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        const { summary } = workCard(f);
        summary.emit('contextmenu', { clientX: 1, clientY: 1 });
        assert.equal(f.items().includes('read_aloud'), false, 'a work card is not a reply row');
    } finally { f.close(); }
});

test('on touch the row sinks while the finger holds, lifts with a haptic while its menu is open, and settles back', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture();
    const played = [];
    globalThis.window.Telegram = { WebApp: { initData: 'q', isVersionAtLeast: () => true,
        HapticFeedback: { impactOccurred: (style) => played.push(style) } } };
    try {
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 30, clientY: 60 });
        t.mock.timers.tick(149);
        assert.equal(f.bubble.dataset.rowPress, undefined, 'a tap or the start of a scroll never shows it');
        t.mock.timers.tick(1);
        assert.equal(f.bubble.dataset.rowPress, 'hold', 'a still finger: the row sinks');
        t.mock.timers.tick(300);
        assert.ok(f.openMenu());
        assert.equal(f.bubble.dataset.rowPress, 'lift', 'the menu opens over the lifted row');
        assert.deepEqual(played, ['medium'], 'one haptic as the press is recognised');
        f.words.emit('pointerup', { pointerType: 'touch', pointerId: 1 });
        assert.equal(f.bubble.dataset.rowPress, 'lift', 'it stays lifted while the menu is open');
        f.feed.parent.emit('pointerdown', { target: f.doc.body });
        assert.equal(f.openMenu(), null);
        assert.equal(f.bubble.dataset.rowPress, 'release', 'on its way back');
        t.mock.timers.tick(260);
        assert.equal(f.bubble.dataset.rowPress, undefined, 'at rest');
        // A finger that moves (a scroll) puts the sinking row back at once, and nothing opens.
        f.words.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 2, clientX: 30, clientY: 60 });
        t.mock.timers.tick(200);
        assert.equal(f.bubble.dataset.rowPress, 'hold');
        f.words.emit('pointermove', { pointerId: 2, clientX: 30, clientY: 80 });
        assert.equal(f.bubble.dataset.rowPress, undefined);
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null);
        // A row with nothing to offer never sinks; a right-click opens the menu with no lift and no haptic.
        f.plain.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 3, clientX: 30, clientY: 60 });
        t.mock.timers.tick(200);
        assert.equal(f.plain.dataset.rowPress, undefined);
        f.plain.emit('pointerup', { pointerType: 'touch', pointerId: 3 });
        t.mock.timers.tick(1000);
        f.words.emit('contextmenu', { clientX: 30, clientY: 60 });
        assert.ok(f.openMenu());
        assert.equal(f.bubble.dataset.rowPress, undefined);
        assert.deepEqual(played, ['medium']);
    } finally { delete globalThis.window.Telegram; f.close(); }
});


test('a phone swipe and the actual row menu quote the same exact System row or child card, never the enclosing work', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture({ phone: true });
    try {
        const { record, child, summary } = workCard(f);
        const childTitle = f.el('div', { text: 'Read the other room' });
        const systemTitle = f.el('span', { className: 'chat-live-line-title', text: 'Work paused' });
        const systemRow = f.el('div', { className: 'chat-live-line', dataset: {
            workReplyRow: '1', rowAddress: 'row:1@t#system',
        } }, systemTitle);
        child.append(childTitle, systemRow);
        f.cards.set('child', { groupId: 'child', root: child, titleEl: childTitle, replyable: true });

        for (const [target, row, address] of [[systemTitle, systemRow, 'row:1@t#system'],
            [childTitle, child, 'task:child'], [summary, record.root, 'task:t-1']]) {
            assert.equal(f.menu.open(row), true);
            const action = menuRows(f.openMenu()).find(node => node.dataset.rowAction === 'reply');
            action.emit('pointerdown', { pointerType: 'touch', isPrimary: true });
            action.click();
            assert.deepEqual(f.started.splice(0), [address]);
            const fingers = (x) => [{ identifier: 1, clientX: x, clientY: 220 }];
            target.emit('touchstart', { touches: fingers(300) });
            for (const x of [280, 205]) target.emit('touchmove', { touches: fingers(x), cancelable: true });
            assert.equal(row.dataset.rowSwipe, 'drag');
            const mark = f.doc.body.querySelector('.chat-row-reply-mark');
            assert.equal(mark.getAttribute('aria-hidden'), 'true', 'the swipe mark is decorative');
            assert.equal(mark.innerHTML, fluentIcon('arrow-reply', 14, 'regular'));
            target.emit('touchend', { touches: [], changedTouches: fingers(205) });
            assert.deepEqual(f.started.splice(0), [address]);
            t.mock.timers.tick(500);
        }
    } finally { f.close(); }
});

test('a member, the way back and a team\'s list on a root\'s map are no row by any gesture, nor a lead\'s Team door; the root\'s own token and door and the map\'s empty place at home are its card, an earlier episode\'s are not', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture({ phone: true });
    try {
        const { card } = workCard(f);
        const button = (className, kind, data = {}) => f.el('button', { className, dataset: { kind, ...data } }, f.el('span'));
        // task_map.js mount: the map stands in its root's card, its fork, its way back up and its team's list
        // (task_map_roster.js) inside; its `data-kind` says home (`root`) or away from it (`nav`).
        const drawMap = (rootId, into, door = null) => {
            const hub = button('task-map-hub', 'root');
            // Its members by name, and a larger team's last row, which opens the list of everyone (task_map_rows.js).
            const rows = [...['a', 'b'].map((id) => button('task-map-row', 'member', { member: `${rootId}-${id}` })), button('task-map-row', 'more')];
            const fork = f.el('div', { className: 'task-map-fork' }, hub, f.el('div', { className: 'task-map-rows' }, ...rows));
            const head = [button('ui-back', 'back', { back: '' }), button('task-map-up', 'nav', { root: '' }), button('task-map-up', 'nav', { parent: '' })];
            const list = [button('ui-back', 'back', { back: '' }), button('task-map-jump', 'jump', { last: '' }),
                button('task-map-all', 'all', { all: '' }), button('task-map-member', 'member', { member: `${rootId}-a` })];
            const roster = f.el('div', { className: 'task-map-roster' }, ...list.slice(0, 3), f.el('div', { className: 'task-map-list' }, list[3]));
            const map = f.el('div', { className: 'task-map', dataset: { mapFor: rootId, kind: 'root' } },
                f.el('div', { className: 'task-map-bar' }, ...(door ? [door] : [])),
                f.el('div', { className: 'task-map-page' }, f.el('div', { className: 'task-map-head' }, ...head), fork), roster);
            into.append(map);
            return { map, hub, rows, fork, head, list, door };
        };
        // The root's own team's door is first among its card's commands (task_map.js teamDoor).
        const door = button('btn btn-default btn-sm task-map-door', 'root', { team: 't-1' });
        card.querySelector('.chat-live-actions').prepend(door);
        const own = drawMap('t-1', card);
        // An earlier Continue episode keeps its own map, its door in the map's bar, in its successor's card
        // (task_episodes.js disclose).
        const history = f.el('details', { className: 'chat-episode-history', dataset: { episodeTask: 't-0' } });
        const box = f.el('div', { className: 'chat-subagents', dataset: { subagentsFor: 't-0' } });
        history.append(box);
        card.append(f.el('div', { className: 'chat-live-episode-history' }, history));
        const earlier = drawMap('t-0', box, button('btn btn-default btn-sm task-map-door', 'root', { team: 't-0' }));
        const fingers = (x) => [{ identifier: 1, clientX: x, clientY: 220 }];
        const menu = () => {
            const open = f.openMenu();
            open?.emit('keydown', { key: 'Escape', target: menuRows(open)[0] });
            return Boolean(open);
        };
        const gestures = {
            button(node) { node.emit('contextmenu', { clientX: 5, clientY: 5 }); return menu(); },
            key(node) {  // a control holds the focus, the map's empty place never does
                const focused = node.closest('button');
                focused?.focus();
                focused?.emit('keydown', { key: 'F10', shiftKey: true });
                return Boolean(focused) && menu();
            },
            hold(node) {
                f.touch(node, 'pointerdown');
                t.mock.timers.tick(600);
                f.touch(node, 'pointerup');
                return menu();
            },
            swipe(node) {
                node.emit('touchstart', { touches: fingers(300) });
                for (const x of [280, 205]) node.emit('touchmove', { touches: fingers(x), cancelable: true });
                node.emit('touchend', { touches: [], changedTouches: fingers(205) });
                return f.started.splice(0).join() === 'task:t-1';
            },
        };
        const answered = (node) => Object.entries(gestures).filter(([, act]) => {
            const did = act(node);
            t.mock.timers.tick(1000);
            return did;
        }).map(([name]) => name);
        const press = (node) => answered(node.tagName === 'BUTTON' ? node.children[0] : node);
        const ALL = ['button', 'key', 'hold', 'swipe'], PLACE = ['button', 'hold', 'swipe'];
        // At home: the root's token, its door and the map's empty place are its card; a member only picks, the rest only list.
        assert.deepEqual(press(own.hub), ALL);
        assert.deepEqual(press(door), ALL);
        assert.deepEqual([own.map, own.fork].map(press), [PLACE, PLACE]);
        for (const node of [...own.rows, ...own.head, ...own.list]) assert.deepEqual(press(node), [], node.className);
        // A lead's fork read: its door lists that lead's team, no row of the root's card.
        door.dataset.kind = 'team';
        assert.deepEqual(press(door), []);
        // The way back on the card of the member read, first in its status row, is no row of that card either.
        const back = button('shell-back', 'back', { back: '' });
        card.append(back);
        assert.deepEqual(press(back), []);
        // Away from home (a member read, a list open) the whole map is the reader's way: its centre, its way back up,
        // the list and the empty place answer no gesture; the root's own door is its card again once it counts the tree.
        own.map.dataset.kind = 'nav';
        for (const kind of ['hub', 'member']) {
            own.hub.dataset.kind = kind;
            assert.deepEqual(press(own.hub), [], kind);
        }
        for (const node of [own.map, own.fork, ...own.head, ...own.list]) assert.deepEqual(press(node), [], node.className);
        door.dataset.kind = 'root';
        assert.deepEqual(press(door), ALL);
        // That episode's root is not the card's: no gesture on its map or its door opens or quotes the current work.
        for (const node of [earlier.hub, earlier.door, ...earlier.rows, ...earlier.head, ...earlier.list]) {
            assert.deepEqual(press(node), [], `earlier ${node.className}`);
        }
        assert.deepEqual([earlier.map, earlier.fork].map(press), [[], []], 'an earlier episode\'s empty map place');
    } finally { f.close(); }
});

test('child narration and final report quote their own addresses; unstamped timeline rows open their card\'s doors, never its Reply', () => {
    const actions = createMessageActions();
    actions.register({ key: 'any_bubble', label: 'Bubble action', applies: () => true, run() {} });
    const f = fixture({ actions, phone: true });
    f.doc.parseHtml = true;
    try {
        const { child } = workCard(f);
        const childTitle = f.el('div', { className: 'chat-live-title', text: 'worker' });
        const timeline = f.el('div', { className: 'chat-live-timeline', dataset: { liveTimeline: '' } });
        child.append(childTitle, timeline);
        f.cards.set('child', { groupId: 'child', root: child, titleEl: childTitle, replyable: true });

        const items = [
            { lineKey: 'narr-short', phase: 'working', headline: 'worker', body: 'Scanning logs.', fullBody: 'Scanning logs.',
                replyAddress: 'row:1@t1#narr-short', replyRole: 'assistant', dedupeKey: 'history:progress:1' },
            { lineKey: 'narr-long', phase: 'working', headline: 'worker', body: 'Long preview', fullBody: 'Long preview with full details',
                replyAddress: 'row:1@t2#narr-long', replyRole: 'assistant', dedupeKey: 'history:progress:2' },
            { lineKey: 'report', phase: 'done', headline: 'worker', body: 'Audit complete.',
                fullBody: '## Report to parent\nAudit complete.\nExtra details.', outputPreview: 'Audit complete.',
                replyAddress: 'row:1@t3#report', replyRole: 'assistant', dedupeKey: 'subagent-result:child' },
            { lineKey: 'tool', phase: 'result', headline: '2 tool calls', body: '', fullBody: 'read_file · grep',
                dedupeKey: 'tools|child' },
            { lineKey: 'lifecycle', phase: 'start', headline: 'worker · Started', body: '', fullBody: '',
                dedupeKey: 'subagent-lifecycle:child' },
        ];
        const record = { groupId: 'child', items, expandedLineKeys: new Set(['report']), timelineEl: timeline };
        timeline.innerHTML = items.map((item) => buildTimelineItemHtml(item, record)).join('');

        const line = (key) => timeline.querySelector(`[data-live-line-key="${key}"]`);
        const narrShort = line('narr-short'), narrLong = line('narr-long'), report = line('report');
        const tool = line('tool'), lifecycle = line('lifecycle');
        const narrToggle = narrLong.querySelector('[data-live-line-toggle]');
        const reportToggle = report.querySelector('[data-live-line-toggle]');
        const toolToggle = tool.querySelector('[data-live-line-toggle]');

        // Tab stops and DOM snippet bounds: 1 stop on short addressable row, toggle-only stop on expandable rows, 0 on unstamped non-expandable.
        assert.equal(narrShort.getAttribute('tabindex'), '0');
        assert.equal(narrShort.dataset.rowWords, undefined);
        assert.equal(narrLong.getAttribute('tabindex'), null, 'expandable row adds no second stop on its wrapper');
        assert.equal(narrToggle.getAttribute('tabindex'), '0');
        assert.equal(narrLong.dataset.rowWords, undefined);
        assert.equal(report.getAttribute('tabindex'), null);
        assert.equal(reportToggle.getAttribute('tabindex'), '0');
        assert.equal(report.dataset.rowWords, 'Audit complete.');
        assert.equal(tool.getAttribute('tabindex'), null);
        assert.equal(toolToggle.getAttribute('tabindex'), '0');
        assert.equal(lifecycle.getAttribute('tabindex'), null);

        // Right-click on narration and report quotes each exact address without leaking bubble-only actions.
        for (const [target, address] of [[narrShort, 'row:1@t1#narr-short'], [report, 'row:1@t3#report']]) {
            assert.equal(target.emit('contextmenu', { clientX: 12, clientY: 16 }).defaultPrevented, true);
            assert.deepEqual(f.items(), ['reply'], 'timeline rows expose Reply without leaking bubble-only actions');
            menuRows(f.openMenu())[0].click();
            assert.deepEqual(f.started.splice(0), [address]);
        }

        // Shift+F10 and ContextMenu work from both a focused expandable toggle and a focused short row, restoring focus on Esc.
        narrToggle.focus();
        assert.equal(narrToggle.emit('keydown', { key: 'F10', shiftKey: true }).defaultPrevented, true);
        assert.deepEqual(f.items(), ['reply']);
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        assert.equal(f.doc.activeElement, narrToggle, 'Esc returns focus to the focused toggle');
        assert.equal(narrToggle.emit('keydown', { key: 'ContextMenu' }).defaultPrevented, true);
        menuRows(f.openMenu())[0].click();
        assert.deepEqual(f.started.splice(0), ['row:1@t2#narr-long']);

        narrShort.focus();
        assert.equal(narrShort.emit('keydown', { key: 'F10', shiftKey: true }).defaultPrevented, true);
        menuRows(f.openMenu())[0].click();
        assert.deepEqual(f.started.splice(0), ['row:1@t1#narr-short']);

        // Unstamped UI-only lines never quote `task:child` on right-click, keyboard, or swipe: the child's own doors
        // answer (its Copy, the only one this record has), and a finger swipe leaves the line alone.
        for (const unstamped of [tool, toolToggle, lifecycle]) {
            assert.equal(unstamped.emit('contextmenu', { clientX: 12, clientY: 16 }).defaultPrevented, true);
            assert.equal(f.openMenu().getAttribute('aria-label'), 'Work actions');
            assert.deepEqual(f.items(), ['copy'], 'the card\'s doors, without the card\'s Reply');
            f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        }
        toolToggle.focus();
        assert.equal(toolToggle.emit('keydown', { key: 'F10', shiftKey: true }).defaultPrevented, true);
        assert.deepEqual(f.items(), ['copy']);
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        assert.equal(f.doc.activeElement, toolToggle, 'Esc returns focus to the disclosure the menu key was pressed on');
        const fingers = (x) => [{ identifier: 1, clientX: x, clientY: 220 }];
        lifecycle.emit('touchstart', { touches: fingers(300) });
        for (const x of [280, 205]) lifecycle.emit('touchmove', { touches: fingers(x), cancelable: true });
        lifecycle.emit('touchend', { touches: [], changedTouches: fingers(205) });
        assert.deepEqual(f.started, [], 'swiping an unstamped line does not silently quote the card');
        assert.equal(lifecycle.dataset.rowSwipe, undefined, 'nor does the line follow the finger');

        // Pressing the child card's own header still quotes `task:child`.
        childTitle.emit('contextmenu', { clientX: 12, clientY: 16 });
        assert.ok(f.items().includes('reply'));
        menuRows(f.openMenu())[0].click();
        assert.deepEqual(f.started.splice(0), ['task:child']);
    } finally { f.close(); }
});

test('an open pending timeline menu checks its line and stages that saved row, never the named card', async (t) => {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    const feed = el('div', { className: 'chat-messages' }), input = el('textarea', { attrs: { id: 'chat-input' } });
    const title = el('div', { className: 'chat-live-title', text: 'Named work' });
    const timeline = el('div', { className: 'chat-live-timeline', dataset: { liveTimeline: '' } });
    const card = el('div', { className: 'chat-live-card', dataset: { taskId: 'named', expanded: '1' } }, title, timeline);
    feed.append(card);
    doc.body.append(feed, el('div', {}, el('div', { className: 'chat-text-row' }, input)));
    const record = { groupId: 'named', root: card, titleEl: title, replyable: true, timelineEl: timeline,
        expandedLineKeys: new Set() };
    const item = { lineKey: 'scan', phase: 'working', headline: 'Counting trees.', pendingRow: 'pending:scan', replyRole: 'assistant' };
    record.items = [item];
    timeline.innerHTML = buildTimelineItemHtml(item, record);
    const line = timeline.querySelector('.chat-live-line'), asked = [], released = [];
    const replies = createChatReplies({ chatId: 1, feed, input,
        reading: () => ({ cancel() {}, scroll() {}, remember() {}, stick: true }) });
    const menu = createChatRowMenu({ feed, replies, cardOf: () => record, readControls: () => ({}),
        checkPending: node => asked.push(node), afterRelease: () => released.push(replies.frameField().reply_to) });
    t.after(() => { menu.destroy(); replies.destroy(); env.restore(); });
    assert.deepEqual([line.dataset.workReplyRow, line.dataset.pendingRow], ['assistant', item.pendingRow]);
    assert.equal(line.emit('contextmenu', { clientX: 40, clientY: 50 }).defaultPrevented, true);
    const open = doc.querySelectorAll('.chat-row-menu')[0], [held] = menuRows(open);
    assert.equal(asked[0], line, 'only the line can ask about its pending key');
    assert.deepEqual([asked.length, open.getAttribute('aria-label'), menuRows(open).length, held.disabled],
        [1, 'Message actions', 1, true]);
    held.click();
    assert.deepEqual(replies.frameField(), {});

    // The receipt stamps the same DOM line; a later correction in that open menu must also be read at the press.
    const address = 'row:1@2026-12-01T10:00:00.000Z#abcdef012345';
    Object.assign(line.dataset, { rowAddress: address, rowWords: 'Counted seven trees.', replyAuthor: 'Field collector' });
    delete line.dataset.pendingRow;
    menu.refresh();
    assert.deepEqual([menuRows(open)[0] === held, line.dataset.rowMenuOpen, held.disabled, doc.activeElement === held],
        [true, '1', false, true]);
    held.click();
    assert.deepEqual(replies.frameField(), { reply_to: address });
    assert.deepEqual([replies.echoRow().reply_to.snippet, replies.echoRow().reply_to.author_label],
        ['Counted seven trees.', 'Field collector']);
    await Promise.resolve();
    assert.deepEqual(released, [address], 'reconciling after release cannot steal the pressed row from Reply');

    line.emit('contextmenu', { clientX: 40, clientY: 50 });
    const revising = doc.querySelectorAll('.chat-row-menu')[0], [reply] = menuRows(revising);
    assert.equal(doc.activeElement, reply);
    // The timeline renderer updates this same node's dataset and calls refresh (history_timeline_dom.test.js).
    delete line.dataset.rowAddress;
    Object.assign(line.dataset, { pendingRow: 'pending:rev2', workReplyRow: 'system' });
    menu.refresh();
    assert.equal(timeline.firstElementChild, line);
    assert.equal(menuRows(revising)[0], reply);
    assert.deepEqual([reply.disabled, reply.getAttribute('aria-busy'), doc.activeElement === revising], [true, 'true', true]);
    reply.click();
    assert.deepEqual(replies.frameField(), { reply_to: address }, 'the disabled revision leaves the staged quote untouched');
    const corrected = address.replace('abcdef', '111111');
    delete line.dataset.pendingRow;
    Object.assign(line.dataset, { rowAddress: corrected, rowWords: 'The stop was confirmed.' });
    menu.refresh();
    assert.equal(timeline.firstElementChild, line);
    assert.equal(menuRows(revising)[0], reply);
    assert.deepEqual([reply.disabled, reply.hasAttribute('aria-busy'), doc.activeElement === reply], [false, false, true]);
    reply.click();
    assert.deepEqual(replies.frameField(), { reply_to: corrected }, 'the original command takes the confirmed revision at activation');
    assert.deepEqual([replies.echoRow().reply_to.snippet, replies.echoRow().reply_to.role], ['The stop was confirmed.', 'system']);
});

// The timeline of a work card as the product builds it: an unstamped tool-evidence line and lifecycle line (no row
// address, so nothing to quote) around one addressed narration line.
function cardTimeline(f, card, record) {
    f.doc.parseHtml = true;
    const timeline = f.el('div', { className: 'chat-live-timeline', dataset: { liveTimeline: '' } });
    const items = [
        { lineKey: 'tool', phase: 'result', headline: '2 tool calls', body: '', fullBody: 'read_file · grep', dedupeKey: `tools|${record.groupId}` },
        { lineKey: 'narr', phase: 'working', headline: 'worker', body: 'Scanning logs.', fullBody: 'Scanning logs.',
            replyAddress: `row:1@t1#${record.groupId}-narr`, replyRole: 'assistant', dedupeKey: 'history:progress:1' },
        { lineKey: 'life', phase: 'start', headline: 'worker · Started', body: '', fullBody: '', dedupeKey: `subagent-lifecycle:${record.groupId}` },
    ];
    timeline.innerHTML = items.map((item) => buildTimelineItemHtml(item, { groupId: record.groupId, items,
        expandedLineKeys: new Set(), timelineEl: timeline })).join('');
    card.insertBefore(timeline, card.children.at(-1));
    const line = (key) => timeline.querySelector(`[data-live-line-key="${key}"]`);
    return { timeline, tool: line('tool'), narr: line('narr'), life: line('life') };
}

test('a line with no address opens its card\'s doors without the card\'s Reply; the card, not the line, takes the press', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const f = fixture({ phone: true });
    try {
        const { card, record, pressed } = workCard(f, { resume: true });
        const { tool, narr, life } = cardTimeline(f, card, record);
        const open = (node) => node.emit('contextmenu', { clientX: 12, clientY: 16 });
        const choose = (node, kind) => { open(node); menuRows(f.openMenu()).find((item) => item.dataset.rowAction === kind).click(); };

        // Pointer: the card's own doors in the card's own order, Reply alone gone (its title is not this line).
        assert.equal(open(tool).defaultPrevented, true);
        assert.equal(f.openMenu().getAttribute('aria-label'), 'Work actions');
        assert.deepEqual(f.items(), ['copy', 'project', 'resume', 'pause', 'stop']);
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        for (const kind of ['project', 'resume', 'stop']) choose(life, kind);
        assert.deepEqual(pressed.splice(0), ['project', 'resume', 'stop'], 'each item presses the card\'s own control');
        assert.deepEqual(f.started, [], 'no item quotes the card');

        // The same offer the card itself makes: a paused work shows no Pause and the line follows it.
        f.activity.phase = 'budget_paused';
        open(tool);
        assert.deepEqual(f.items(), ['copy', 'project', 'resume', 'stop']);
        f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
        f.activity.phase = 'working';

        // Touch: the card sinks while the finger holds and lifts while its menu is open; the line never does.
        f.touch(life, 'pointerdown');
        t.mock.timers.tick(150);
        assert.equal(card.dataset.rowPress, 'hold');
        assert.equal(life.dataset.rowPress, undefined);
        t.mock.timers.tick(300);
        assert.equal(card.dataset.rowPress, 'lift');
        assert.equal(life.dataset.rowPress, undefined);
        assert.deepEqual(f.items(), ['copy', 'project', 'resume', 'pause', 'stop']);
        f.touch(life, 'pointerup');
        f.feed.parent.emit('pointerdown', { target: f.doc.body });
        assert.equal(card.dataset.rowPress, 'release', 'on its way back');
        t.mock.timers.tick(260);
        assert.equal(card.dataset.rowPress, undefined, 'at rest');

        // A finger that moves on the line (a scroll) puts the sinking card back and opens nothing.
        f.touch(tool, 'pointerdown');
        t.mock.timers.tick(200);
        assert.equal(card.dataset.rowPress, 'hold');
        f.touch(tool, 'pointermove', { clientY: 80 });
        assert.equal(card.dataset.rowPress, undefined);
        t.mock.timers.tick(500);
        assert.equal(f.openMenu(), null);

        // A swipe on the line replies to nothing and moves nothing; on the addressed line beside it, it replies to that line.
        const fingers = (x) => [{ identifier: 1, clientX: x, clientY: 220 }];
        const swipe = (node) => {
            node.emit('touchstart', { touches: fingers(300) });
            for (const x of [280, 205]) node.emit('touchmove', { touches: fingers(x), cancelable: true });
            const dragged = node.dataset.rowSwipe || card.dataset.rowSwipe || '';
            node.emit('touchend', { touches: [], changedTouches: fingers(205) });
            t.mock.timers.tick(500);
            return dragged;
        };
        assert.equal(swipe(tool), '');
        assert.equal(swipe(life), '');
        assert.deepEqual(f.started, [], 'a swipe on an unaddressed line executes nothing of its card');
        assert.equal(swipe(narr), 'drag');
        assert.deepEqual(f.started.splice(0), [`row:1@t1#t-1-narr`], 'the addressed line replies as its own menu does');

        // An addressed line takes its own press and offers its own Reply alone, never its card's doors.
        f.touch(narr, 'pointerdown');
        t.mock.timers.tick(150);
        assert.equal(narr.dataset.rowPress, 'hold');
        t.mock.timers.tick(300);
        assert.equal(narr.dataset.rowPress, 'lift');
        assert.equal(card.dataset.rowPress, undefined);
        assert.deepEqual(f.items(), ['reply']);
    } finally { f.close(); }
});

test('a child\'s unaddressed line offers that child\'s own doors, never its root\'s; a child with no record of its own offers none', () => {
    const f = fixture();
    try {
        const { record, pressed, child } = workCard(f, { resume: true });
        const title = f.el('div', { className: 'chat-live-title', text: 'worker' });
        const stop = f.el('button', { className: 'btn btn-sm btn-default', text: 'Stop…' });
        stop.addEventListener('click', () => pressed.push('child-stop'));
        child.append(title, stop);
        const own = { groupId: 'child', root: child, titleEl: title, replyable: true, cancelRunBtn: stop };
        f.cards.set('child', own);
        const { tool } = cardTimeline(f, child, own);
        const open = () => tool.emit('contextmenu', { clientX: 12, clientY: 16 });

        assert.equal(open().defaultPrevented, true);
        assert.deepEqual(f.items(), ['copy', 'pause', 'stop'], 'the child\'s own: no Resume of the root, no Reply');
        menuRows(f.openMenu()).find((item) => item.dataset.rowAction === 'stop').click();
        assert.deepEqual(pressed.splice(0), ['child-stop'], 'the child\'s Stop, not the root\'s');
        assert.equal(record.cancelRunBtn.isConnected, true);

        f.cards.delete('child');  // no record of its own: it cannot borrow its root's Reply or controls
        assert.equal(open().defaultPrevented, undefined);
        assert.equal(f.openMenu(), null);
    } finally { f.close(); }
});


test('the row menu mirrors Turn into project exactly when the card offers it, and hides it when absent', () => {
    const f = fixture();
    try {
        const { card, record, pressed } = workCard(f, { stop: false });
        const convertBtn = f.el('button', { className: 'btn btn-sm btn-default', text: 'Turn into project' });
        convertBtn.addEventListener('click', () => pressed.push('convert'));
        card.append(convertBtn);
        record.turnProjectBtn = convertBtn;

        card.emit('contextmenu', { clientX: 12, clientY: 16 });
        assert.ok(f.items().includes('turn-into-project'), 'Turn into project appears in card row menu');
        menuRows(f.openMenu()).find((item) => item.dataset.rowAction === 'turn-into-project').click();
        assert.deepEqual(pressed.splice(0), ['convert'], 'row menu activates the same Turn into project button');

        // Beside its card's standing subagent map the door is the Projects glyph alone, named by its words: the menu
        // says those words and presses the same door.
        card.dataset.taskMap = 'fork';
        assert.equal(paintConvertDoor(record), true);
        assert.equal(convertBtn.textContent, '', 'the glyph door has no words of its own');
        card.emit('contextmenu', { clientX: 12, clientY: 16 });
        const glyph = menuRows(f.openMenu()).find((item) => item.dataset.rowAction === 'turn-into-project');
        assert.equal(glyph.textContent, 'Turn into project');
        glyph.click();
        assert.deepEqual(pressed.splice(0), ['convert'], 'its item presses the glyph door');
        delete card.dataset.taskMap;
        paintConvertDoor(record);
        assert.equal(convertBtn.textContent, 'Turn into project', 'a fold or a solo card says its words again');

        convertBtn.remove();
        record.turnProjectBtn = null;
        card.emit('contextmenu', { clientX: 12, clientY: 16 });
        assert.ok(!f.items().includes('turn-into-project'), 'absent button disappears from row menu');
    } finally { f.close(); }
});

// A question card the census showed before any history page, published before cards were named: its bubble names no
// row until one detail read does (chat_decision.addressRow, as chat.js hands it over; its own half is in
// question_mirrors.test.js). `reads` are the reads begun; each settles when the test says, naming `named` or nothing.
function questionRoom(t, { phone = false, actions } = {}) {
    const reads = [];
    const addressRow = (row) => {
        const card = row.querySelector(':scope > .chat-quiz-card');
        if (!card || (row.dataset.rowAddress && !card.dataset.textUnread)) return null;
        return new Promise((resolve) => reads.push({ row, settle: ({ named = '', holds = true } = {}) => {
            if (named) row.dataset.rowAddress = named;
            resolve(holds);
        } }));
    };
    const f = fixture({ addressRow, phone, actions });
    const { el } = f;
    const question = (quizId, { project = true } = {}) => {
        const asked = el('div', { className: 'chat-quiz-question', text: 'Which survey route should the counters walk?' });
        const field = el('textarea', { className: 'chat-quiz-comment' });
        const reference = el('button', { className: 'chat-quiz-project', attrs: { 'data-intent': 'open-project' } });
        const bubble = el('div', { className: 'chat-bubble system' },
            el('div', { className: 'sender', text: 'Ouroboros' }), el('div', { className: 'chat-bubble-voice' }, ...(project ? [reference] : [])),
            el('div', { className: 'chat-quiz-card', dataset: { taskId: 't-1', quizId } }, asked, field));
        f.feed.append(bubble);
        return { bubble, asked, field };
    };
    t.after(() => f.close());
    return { ...f, reads, question, settled: () => new Promise((resolve) => setImmediate(resolve)) };
}

const heldReply = (f) => menuRows(f.openMenu()).find((node) => node.dataset.rowAction === 'reply');

test('a right-click on a question card opens its menu at once; a read that settles after 1.5 s enables Reply in that same menu', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const f = questionRoom(t);
    const { asked, field } = f.question('qz-1');
    field.value = 'half-typed';
    const own = 'row:1@2026-08-31T10:00:00+00:00#aaaaaaaaaaaa';
    const event = asked.emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual([f.reads.length, f.items()], [1, ['reply', 'project']], 'one read; the menu is open with Reply held');
    const menu = f.openMenu();
    assert.equal(heldReply(f).disabled, true, 'inactive while the row is read');
    assert.equal(f.doc.activeElement, menuRows(menu)[1], 'focus is on the usable door, not the held one');
    t.mock.timers.tick(5000);  // a slow read: nothing closes or opens a second menu meanwhile
    assert.equal(f.openMenu(), menu);
    f.reads[0].settle({ named: own });
    await f.settled();
    assert.equal(f.openMenu(), menu, 'the same menu');
    assert.deepEqual([heldReply(f).disabled, f.doc.activeElement], [false, menuRows(menu)[1]], 'Reply enabled, focus not moved');
    heldReply(f).click();
    assert.deepEqual([f.started, field.value], [[own], 'half-typed'], 'one click: Reply quotes the card\'s row; the draft stays');
    asked.emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.deepEqual([f.reads.length, f.items()], [1, ['reply', 'project']], 'a row that names itself reads nothing again');
});

test('Shift+F10 and the early touch contextmenu share that menu; no named row drops Reply, a sole Reply closes, a closed menu stays closed', async (t) => {
    const f = questionRoom(t);
    const { asked, field } = f.question('qz-1');
    assert.equal(field.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, undefined, 'a field keeps its native menu');
    assert.equal(f.reads.length, 0);
    f.touch(asked, 'pointerdown');  // the contextmenu comes before the long press time
    asked.emit('contextmenu', { clientX: 1, clientY: 1 });
    assert.deepEqual([f.reads.length, f.items()], [1, ['reply', 'project']]);
    f.reads[0].settle();  // the detail names no row
    await f.settled();
    assert.deepEqual([f.items(), f.started], [['project'], []], 'Reply leaves the same menu; nothing is guessed');
    f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
    f.touch(asked, 'pointerup');  // the finger lifts

    const other = f.question('qz-2', { project: false });
    other.bubble.tabIndex = -1;
    other.bubble.focus();
    other.bubble.emit('keydown', { key: 'F10', shiftKey: true });
    assert.equal(f.doc.activeElement, f.openMenu(), 'when its only command is pending, the menu still takes Escape or Tab');
    f.reads[1].settle();
    await f.settled();
    assert.equal(f.openMenu(), null, 'its only possible door was not confirmed: the menu closes');

    const third = f.question('qz-3');
    third.asked.emit('contextmenu', { clientX: 1, clientY: 1 });
    f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
    f.reads[2].settle({ named: 'row:1@c#cccccccccccc' });
    await f.settled();
    assert.equal(f.openMenu(), null, 'a menu the person closed is not reopened');
});

test('a legacy question gains the same message actions as a fresh menu, without a second press or lost focus', async (t) => {
    const actions = createMessageActions(), ran = [];
    for (const key of ['read_aloud', 'choose_voice']) actions.register({ key, label: key,
        surface: key === 'choose_voice' ? 'menu' : undefined, run: (row) => ran.push([row.address, row.text]) });
    const f = questionRoom(t, { actions });
    const { asked } = f.question('qz-1');
    const own = 'row:1@2026-08-31T10:00:00+00:00#aaaaaaaaaaaa';
    const press = () => asked.emit('contextmenu', { clientX: 40, clientY: 50 });
    press();
    assert.deepEqual(f.items(), ['reply', 'project']);
    const menu = f.openMenu(), focused = f.doc.activeElement;
    f.reads[0].settle({ named: own });
    await f.settled();
    assert.equal(f.openMenu(), menu);
    assert.equal(f.doc.activeElement, focused);
    const ready = f.items();
    assert.deepEqual(ready, ['reply', 'read_aloud', 'project', 'choose_voice']);
    menuRows(menu).find((item) => item.dataset.rowAction === 'choose_voice').click();
    assert.deepEqual(ran, [[own, 'Which survey route should the counters walk?']]);
    press();
    assert.deepEqual(f.items(), ready);
});

test('a question copy whose frame names its row but not yet its text opens with Reply held until the read gives the text', async (t) => {
    const f = questionRoom(t);
    const { bubble, asked } = f.question('qz-1');
    const own = 'row:1@2026-08-31T10:00:00+00:00#aaaaaaaaaaaa';
    bubble.dataset.rowAddress = own;
    asked.parentElement.dataset.textUnread = '1';
    asked.emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.deepEqual([f.reads.length, f.items(), heldReply(f).disabled], [1, ['reply', 'project'], true],
        'the address alone is not a quote: one read, Reply held');
    delete asked.parentElement.dataset.textUnread;  // the read's repaint drew the question
    f.reads[0].settle();
    await f.settled();
    assert.equal(heldReply(f).disabled, false);
    heldReply(f).click();
    assert.deepEqual(f.started, [own]);
});

test('registered message actions wait for a question\'s text like Reply: the stand-in line is never their words', async (t) => {
    const actions = createMessageActions(), ran = [];
    actions.register({ key: 'read_aloud', label: 'Read aloud', run: (row) => ran.push([row.address, row.text]) });
    const f = questionRoom(t, { actions });
    const { bubble, asked } = f.question('qz-1');
    const own = 'row:1@2026-08-31T10:00:00+00:00#aaaaaaaaaaaa';
    bubble.dataset.rowAddress = own;
    asked.parentElement.dataset.textUnread = '1';
    asked.textContent = 'Open the original question for its text.';
    asked.emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.deepEqual(f.items(), ['reply', 'project'], 'the address alone gives no Read aloud while the text is unread');
    asked.textContent = 'Which survey route should the counters walk?';
    delete asked.parentElement.dataset.textUnread;  // the read's repaint drew the question
    f.reads[0].settle();
    await f.settled();
    assert.deepEqual(f.items(), ['reply', 'read_aloud', 'project']);
    menuRows(f.openMenu()).find((item) => item.dataset.rowAction === 'read_aloud').click();
    assert.deepEqual(ran, [[own, 'Which survey route should the counters walk?']]);
});

test('the keyboard menu of a question still without its text returns focus to the bubble the read redraws', async (t) => {
    const f = questionRoom(t);
    const { bubble, asked } = f.question('qz-1');
    asked.parentElement.dataset.textUnread = '1';
    asked.tabIndex = -1;
    asked.focus();
    asked.emit('keydown', { key: 'F10', shiftKey: true });
    asked.parentElement.remove();  // the read's late-text repaint replaces the card
    f.reads[0].settle({ named: 'row:1@2026-08-31T10:00:00+00:00#aaaaaaaaaaaa' });
    await f.settled();
    f.openMenu().emit('keydown', { key: 'Escape', target: menuRows(f.openMenu())[0] });
    assert.equal(f.doc.activeElement, bubble);
});
