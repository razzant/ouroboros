// Reply on delivered photos and files (chat_media.js, chat_reply.js, chat_row_menu.js, chat_row_swipe.js): a photo or
// file of a delivered group is a row of its own, so a right-click, the keys, a long press and a phone swipe on it quote
// that one row, never the group's first; a row the host has not confirmed as saved holds Reply until its save's
// receipt names it in place; each delivery is drawn once per row, whichever of live and history comes first, and of two
// copies of one row the one the person holds, else the one shown first, stays where it is.
// Fictional rows only; native hit testing and real gestures are in the browser lane.
import assert from 'node:assert/strict';
import test from 'node:test';
import { chatMediaMessageKey, documentMessageKey, stampNodeTimestamp } from '../modules/chat_activity.js';
import { createChatMedia } from '../modules/chat_media.js';
import { createChatReplies } from '../modules/chat_reply.js';
import { bindExcerptAction, excerptBody, readExcerpt } from '../modules/chat_reply_excerpt.js';
import { createChatRowMenu } from '../modules/chat_row_menu.js';
import { createRowReceipts } from '../modules/chat_row_receipts.js';
import { createMessageActions } from '../modules/message_actions.js';
import { READ_ALOUD, registerReadAloud } from '../modules/read_aloud.js';
import { frameQueue } from './chat_dom_fixture.js';
import { installDomDouble } from './dom_double.js';
import { coverRoom, roomWithFeed } from './helpers/room_cover.js';

const TS = '2026-12-01T10:00:00.000Z';
const LATER = '2026-12-01T10:00:05.000Z';
const ROW = (tail, ts = TS) => `row:1@${ts}#${tail}`;
const menuRows = (menu) => menu?.querySelector(':scope > .ui-popup-body')?.children || [];
// What a quote names: its row, words, author and time.
const quoted = ({ address, snippet, author_label: author, author_default: byDefault, ts }) => ({ address, snippet, author,
    ...(byDefault ? { byDefault } : {}), ts });
const said = (refs) => refs.splice(0).map(({ address, snippet }) => [address, snippet]);

const photo = (n, extra = {}) => ({ type: 'photo', role: 'assistant', task_id: 'task-a', ts: TS, mime: 'image/png',
    image_base64: 'aGVsbG8=', caption: `View ${n}`, row_address: ROW(`p${n}`), ...extra });
const file = (n, { task_id = 'task-a', ...extra } = {}) => ({ type: 'document', role: 'assistant', task_id, ts: TS,
    mime: 'text/plain', size_bytes: 5, filename: `notes-${n}.txt`, download_url: `/api/tasks/${task_id}/artifacts/notes-${n}.txt`,
    caption: `Notes ${n}`, row_address: ROW(`f${n}`), ...extra });
// A deferred live frame: its save is not confirmed yet, so it carries a pending name in place of an address.
const unsaved = (frame, pending) => {
    const { row_address: _address, ...rest } = frame;
    return { ...rest, pending_row: pending };
};
const receipt = (pending, address, extra = {}) => ({ pending_row: pending, row_address: address, ts: TS, chat_id: 1,
    task_id: 'task-a', ...extra });

// Two things a browser has that the double lacks, both read by the code under test: `parentNode` (the grouping rule,
// chat_media isFeedTailWrapper) and `innerHTML` serialized from text a node was given (utils escapeHtmlText).
function browserParts(doc) {
    const proto = Object.getPrototypeOf(doc.body);
    const markup = Object.getOwnPropertyDescriptor(proto, 'innerHTML');
    const text = (value) => String(value ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    Object.defineProperty(proto, 'parentNode', { configurable: true, get() { return this.parent || null; } });
    Object.defineProperty(proto, 'innerHTML', { configurable: true, set: markup.set, get() { return this.html ?? text(this._text); } });
    return () => { delete proto.parentNode; Object.defineProperty(proto, 'innerHTML', markup); };
}

// One room as chat.js wires it: the real media controller, its delivery handlers, the reply path and the row menu.
function room(t, { phone = false, addressRow, checkPending, knownReceipt, retainedRanges, clock = () => null,
    actions = createMessageActions(), useReceipts = false } = {}) {
    const env = installDomDouble();
    const { doc, el } = env;
    doc.parseHtml = true;
    const restoreParts = browserParts(doc);
    if (phone) {
        window.ouroLayout = { layout: 'stack' };
        window.matchMedia = () => ({ matches: true });
    }
    const feed = el('div', { className: 'chat-messages' });
    const input = el('textarea', { attrs: { id: 'chat-input' } });
    doc.body.append(feed, el('div', {}, el('div', { className: 'chat-text-row' }, input)));
    if (phone) feed.rect = { left: 0, top: 50, right: 390, bottom: 670, width: 390, height: 620 };
    const replies = createChatReplies({ chatId: 1, feed, input, actions: createMessageActions(),
        reading: () => ({ cancel() {}, scroll() {}, remember() {}, stick: true }) });
    const writes = [];  // what each of the feed's writes keeps out of the reading position's anchor
    let receipts;
    const media = createChatMedia({ replies, retainedRanges, durableChatMediaUrl: (value) => String(value || ''), formatMsgTime: clock,
        knownReceipt: knownReceipt || (row => receipts?.knownReceipt(row)),
        afterRelease: useReceipts ? () => receipts?.interactionReleased() : undefined,
        senderLabel: () => 'Ouroboros', stampNodeTimestamp,
        onDomWrite: (mutate, options) => { writes.push(options?.excludeAnchorNode || null); return mutate(); },
        insertMessageNode: (node) => {
            if (node.parent === feed) return false;
            feed.append(node);
            return true;
        } });
    const seen = new Set();
    const frames = new Map();
    const onWs = (type, handler) => frames.set(type, frame => handler(receipts?.complete(frame) ?? frame));
    const deliveries = media.wireDeliveries({ onWs, isMyThread: () => true,
        syncChatStatus() {}, seenMessageKeys: seen, rememberMessageKey: (key) => seen.add(key),
        chatMediaMessageKey, documentMessageKey, messagesRoot: () => feed });
    const started = [];
    const menu = createChatRowMenu({ feed, cardOf: () => null, readControls: () => ({}), actions,
        addressRow, checkPending, replies: { ...replies, start: (ref) => { started.push(quoted(ref)); replies.start(ref); } } });
    if (useReceipts) receipts = createRowReceipts({ messagesDiv: feed, chatId: 1, ws: {}, onWs,
        isMyThread: () => true, gone: () => false, withStableViewport: mutate => mutate(), replies, chatMedia: media, rowMenu: menu,
        liveCardRecords: new Map() });
    const openMenu = () => doc.body.children.find((node) => node.classList.contains('chat-row-menu')) || null;
    t.after(() => { receipts?.destroy(); menu.destroy(); replies.destroy(); media.destroy(); env.restore(); restoreParts(); });
    return {
        ...env, feed, media, replies, menu, started, openMenu, writes,
        live: (frame) => frames.get(frame.type)(frame),
        replay: (frame, id, offset) => deliveries.appendDelivery({ ...frame, msg_type: frame.type, history_id: id,
            history_position: { source: 'page-1', offset } }),
        tiles: () => feed.querySelectorAll('.chat-gallery-item, .chat-file-item'),
        items: () => menuRows(openMenu()).map((node) => node.dataset.rowAction),
        item: (kind) => menuRows(openMenu()).find((node) => node.dataset.rowAction === kind) || null,
    };
}

const flush = () => new Promise(resolve => setImmediate(resolve));

function cardRoom(t) {
    const r = room(t);
    const create = r.doc.createElement;
    t.mock.method(r.doc, 'createElement', tag => {
        const node = create(tag);
        if (tag === 'template') {
            // The component renderer reconciles the template's parsed content, not the template element.
            const content = create('div');
            Object.defineProperties(node, {
                content: { value: content },
                innerHTML: { get: () => content.innerHTML, set: html => { content.innerHTML = html; } },
            });
        }
        return node;
    });
    return r;
}

test('each photo of a group quotes its own row, words, author and time by right-click and keys; the group\'s frame quotes none', (t) => {
    const r = room(t);
    for (const frame of [photo(1), photo(2), photo(3, { ts: LATER, reply_author_label: 'Field assistant' })]) r.live(frame);
    const [group] = r.feed.children;
    const tiles = r.tiles();
    assert.deepEqual([r.feed.children.length, group.classList.contains('is-multiple'), tiles.map((tile) => tile.dataset.rowAddress)],
        [1, true, [ROW('p1'), ROW('p2'), ROW('p3')]], 'one group, each photo under its own row');

    const press = tiles[1].querySelector('.chat-photo-open').emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.deepEqual([press.defaultPrevented, r.items(), group.dataset.rowMenuOpen], [true, ['reply'], '1'],
        'the photo\'s menu, shown on its group\'s bubble');
    r.item('reply').click();
    assert.deepEqual(r.started.splice(0), [{ address: ROW('p2'), snippet: 'View 2', author: 'Ouroboros', byDefault: true, ts: TS }]);

    const third = tiles[2].querySelector('.chat-photo-open');
    third.focus();
    assert.equal(third.emit('keydown', { key: 'F10', shiftKey: true }).defaultPrevented, true);
    r.item('reply').click();
    assert.deepEqual(r.started.splice(0), [{ address: ROW('p3'), snippet: 'View 3', author: 'Field assistant', ts: LATER }]);

    const caption = tiles[0].querySelector('figcaption');
    r.doc.selection = { isCollapsed: false, anchorNode: caption, toString: () => 'View 1', removeAllRanges() {} };
    assert.equal(caption.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, undefined,
        'words selected in a caption keep the browser\'s menu');
    r.doc.selection = null;
    const frame = group.querySelector('.sender').emit('contextmenu', { clientX: 1, clientY: 1 });
    assert.deepEqual([frame.defaultPrevented, r.openMenu(), r.replies.bubbleRef(group), excerptBody(group)], [undefined, null, null, null],
        'the group\'s own frame is no row: no menu, and nothing of its first photo is quoted for it');
});

test('Read aloud and Stop follow the exact photo when its already-open single-photo menu becomes an album menu', (t) => {
    const actions = createMessageActions();
    const r = room(t, { actions });
    const spoken = [];
    const provider = { available: true, impl: { speak(text, { signal }) {
        spoken.push(text);
        return new Promise(resolve => signal.addEventListener('abort', resolve, { once: true }));
    } } };
    const off = registerReadAloud({ registry: actions,
        speech: { readAloud: () => provider, voiceId: () => '', onChange: () => () => {} } });
    t.after(off);
    const open = tile => tile.querySelector('.chat-photo-open').emit('contextmenu', { clientX: 40, clientY: 50 });

    r.live(photo(1));
    const [first] = r.tiles();
    open(first);
    const command = r.item(READ_ALOUD);
    assert.equal(command?.textContent, 'Read aloud');
    r.live(photo(2));
    assert.equal(r.item(READ_ALOUD), command, 'grouping did not replace the open control');
    command.click();
    assert.deepEqual([off.speaking(), spoken], [ROW('p1'), ['View 1']]);

    const [retained, second] = r.tiles();
    const group = first.closest('.chat-bubble');
    assert.deepEqual([retained === first, group.classList.contains('is-multiple')], [true, true]);
    group.querySelector('.sender').emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.equal(r.openMenu(), null, 'no registry actions for the album frame');
    open(second);
    assert.equal(r.item(READ_ALOUD)?.textContent, 'Read aloud', 'the neighbour is not the one speaking');
    open(first);
    const stop = r.item(READ_ALOUD);
    assert.equal(stop?.textContent, 'Stop');
    stop.click();
    assert.deepEqual([off.speaking(), spoken], ['', ['View 1']]);
});

test('a registered file action receives the tile\'s role, address and full caption for its label and its activation', (t) => {
    const actions = createMessageActions();
    const ran = [];
    const r = room(t, { actions });
    actions.register({ key: 'inspect-file', label: 'Inspect caption', order: 1,
        applies: row => row.role === 'assistant' && row.text.startsWith('Notes '),
        state: row => ({ label: `${row.address} ${row.text}` }),
        run: ({ address, role, text, content }, { anchor }) => ran.push({ address, role, text, content, anchor }) });
    const words = `Notes for the second delivery. ${'Long caption. '.repeat(40).trim()}`;
    r.live(file(1));
    r.live(file(2, { caption: words }));
    const [, tile] = r.tiles();
    const caption = tile.querySelector('.chat-file-caption');
    tile.querySelector('.chat-file-card').emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.equal(r.item('inspect-file')?.textContent, `${ROW('f2')} ${words}`);
    r.item('inspect-file').click();
    assert.equal(ran.length, 1);
    assert.deepEqual([ran[0].address, ran[0].role, ran[0].text, ran[0].content === caption, ran[0].anchor === tile],
        [ROW('f2'), 'assistant', words, true, true]);
});

test('a captionless MP3 supplies its filename to Reply and Read aloud, without the player controls', (t) => {
    const actions = createMessageActions(), spoken = [], r = room(t, { actions });
    const provider = { available: true, impl: { speak: text => { spoken.push(text); } } };
    t.after(registerReadAloud({ registry: actions,
        speech: { readAloud: () => provider, voiceId: () => '', onChange: () => () => {} } }));
    r.live(file(1, { mime: 'audio/mpeg', caption: '', filename: 'briefing.mp3' }));
    const [tile] = r.tiles();
    const use = (kind) => { tile.querySelector('.chat-media-title').emit('contextmenu'); r.item(kind).click(); };
    use('reply');
    assert.deepEqual(said(r.started), [[ROW('f1'), 'briefing.mp3']]);
    use(READ_ALOUD);
    assert.equal(spoken.join('').replaceAll(' ', ''), 'briefing.mp3');
});

test('Select text starts in the pressed caption after another tile moves under the touch point', (t) => {
    const r = room(t, { phone: true }), { doc } = r;
    r.replay(photo(1), 'h-1', 1);
    r.live(unsaved(photo(1), 'pending-1'));
    r.live(photo(2, { caption: 'Pressed caption' }));
    r.live(photo(3, { caption: 'Neighbour caption' }));
    const [first, , pressed, neighbour] = r.tiles();
    const [from, other] = [pressed, neighbour].map(tile => tile.querySelector('figcaption'));
    for (const caption of [from, other]) {
        const data = caption.textContent;
        caption.textContent = '';
        caption.append(Object.assign(doc.createTextNode(data), { data, length: data.length, nodeType: 3 }));
    }
    let hit = from, selection;
    Object.assign(doc, { elementFromPoint: () => hit,
        caretPositionFromPoint: () => ({ offsetNode: hit.children[0], offset: 11 }) });
    r.menu.open(pressed, { point: { x: 30, y: 60 }, lift: true });
    const action = r.item('select-text');
    assert.equal(r.media.confirmRow(receipt('pending-1', ROW('p1'), { stored_history_id: 'h-1' })), true);
    assert.deepEqual(r.tiles(), [first, pressed, neighbour]);
    doc.selection = { removeAllRanges() {}, addRange: range => { selection = range; } };
    doc.createRange = () => ({ setStart(node, offset) { this.startContainer = node; this.startOffset = offset; },
        setEnd(node, offset) { this.endContainer = node; this.endOffset = offset; }, intersectsNode: node => node.contains(selection.startContainer),
        comparePoint(_node, offset) { return offset < this.startOffset ? -1 : offset > this.endOffset ? 1 : 0; } });
    hit = other; action.click();
    assert.deepEqual(readExcerpt(from, selection), { text: 'Pressed', start_utf16: 0 });
    assert.equal(pressed.closest('.chat-bubble').dataset.selectText, '1');
});

test('a long press and a phone swipe on a grouped file quote that file; its group\'s bubble answers the finger', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const r = room(t, { phone: true });
    for (const frame of [file(1), file(2), file(3), unsaved(file(4), 'pending-4')]) r.live(frame);
    const [group] = r.feed.children;
    const tiles = r.tiles();
    const card = tiles[1].querySelector('.chat-file-card');
    card.emit('pointerdown', { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 30, clientY: 60 });
    assert.deepEqual([tiles[0].dataset.rowHeld, tiles[1].dataset.rowHeld, group.dataset.rowPress], [undefined, '1', undefined]);
    t.mock.timers.tick(450);
    assert.deepEqual([r.items(), group.dataset.rowPress, tiles[1].dataset.rowHeld], [['reply'], 'lift', '1']);
    card.emit('pointerup', { pointerType: 'touch', pointerId: 1 });
    assert.equal(tiles[1].dataset.rowHeld, undefined);
    r.item('reply').emit('pointerdown', { pointerType: 'touch', isPrimary: true });  // a new finger on the item
    r.item('reply').click();
    assert.deepEqual(said(r.started), [[ROW('f2'), 'Notes 2']]);
    t.mock.timers.tick(500);

    const fingers = (x) => [{ identifier: 1, clientX: x, clientY: 220 }];
    const swipe = (target) => {
        target.emit('touchstart', { touches: fingers(300) });
        for (const x of [280, 205]) target.emit('touchmove', { touches: fingers(x), cancelable: true });
        const moved = [group.dataset.rowSwipe, target.closest('.chat-file-item').dataset.rowSwipe];
        target.emit('touchend', { touches: [], changedTouches: fingers(205) });
        t.mock.timers.tick(500);
        return moved;
    };
    assert.deepEqual(swipe(tiles[2].querySelector('.chat-file-caption')), ['drag', 'drag'], 'the bubble moves, the pressed tile owns the drag');
    assert.deepEqual(said(r.started), [[ROW('f3'), 'Notes 3']]);
    assert.deepEqual(swipe(tiles[3].querySelector('.chat-file-caption')), [undefined, undefined]);
    assert.deepEqual(r.started, [], 'a file not saved yet quotes nothing, nor its neighbour');
});

test('a grouped photo not saved yet holds Reply and borrows no neighbour\'s; its receipt names that photo alone, in place', (t) => {
    const asked = [];
    const r = room(t, { checkPending: row => asked.push(row) });
    r.live(photo(1));
    r.live(unsaved(photo(2), 'pending-2'));
    const [group] = r.feed.children;
    const [first, second] = r.tiles();
    assert.deepEqual([second.dataset.rowAddress, second.dataset.pendingRow, r.replies.bubbleRef(second),
        second.querySelector('figcaption').dataset.replyCaption], [undefined, 'pending-2', null, undefined]);
    const shown = second.querySelector('.chat-photo-open');
    shown.focus();
    assert.equal(shown.emit('keydown', { key: 'F10', shiftKey: true }).defaultPrevented, true);
    const menu = r.openMenu();
    const held = r.item('reply');
    assert.deepEqual(asked, [second], 'lookup asks only for the exact pending tile');
    assert.deepEqual([r.items(), held.disabled, r.doc.activeElement], [['reply'], true, menu], 'Reply held; the menu takes the keys');
    held.click();
    assert.deepEqual(r.started, [], 'nothing is quoted meanwhile');

    assert.equal(r.media.confirmRow(receipt('pending-2', ROW('p2'), { stored_history_id: 'h-2' })), true);
    r.menu.refresh();
    assert.deepEqual([r.openMenu() === menu, r.item('reply') === held, held.disabled, r.doc.activeElement === held],
        [true, true, false, true], 'the open menu\'s own Reply enabled in place, focus moved to it from the menu');
    assert.deepEqual([second.dataset.rowAddress, second.dataset.pendingRow, second.dataset.storedHistoryId, second.dataset.historyId,
        second.querySelector('figcaption').dataset.rowAddress, group.dataset.rowAddress, first.dataset.rowAddress],
    [ROW('p2'), undefined, 'h-2', undefined, ROW('p2'), ROW('p1'), ROW('p1')],
    'the second photo and its caption are named, with its stored row (no history id); the group keeps its first photo\'s row');
    held.click();
    assert.deepEqual(r.started.splice(0), [{ address: ROW('p2'), snippet: 'View 2', author: 'Ouroboros', byDefault: true, ts: TS }]);

    r.replay(photo(2), 'h-2', 2);
    r.replay(photo(1), 'h-1', 1);
    assert.deepEqual(r.tiles().map((tile) => [tile.dataset.rowAddress, tile.dataset.historyId]),
        [[ROW('p1'), 'h-1'], [ROW('p2'), 'h-2']], 'history finds each drawn photo by its row and draws neither again');
    assert.equal(r.media.confirmRow(receipt('pending-2', ROW('p2'))), false, 'a repeated receipt names nothing new');
    r.live(unsaved(photo(2), 'pending-2'));
    assert.equal(r.tiles().length, 2, 'a repeat of its live frame finds the saved photo');
    r.live(unsaved(photo(3), 'pending-3'));
    assert.equal(r.media.confirmRow(receipt('pending-3', ROW('p3'), { task_id: 'task-other' })), false, 'another task\'s save');
    assert.equal(r.media.confirmRow(receipt('pending-3', 'task:task-a')), false, 'only a saved row\'s address names it');
    assert.equal(r.media.confirmRow({ ...receipt('pending-3', ROW('p3')), pending_row: '' }), false);
    assert.deepEqual([r.tiles()[2].dataset.pendingRow, r.tiles()[2].dataset.rowAddress], ['pending-3', undefined]);
});

test('a receipt names its photo\'s own frame too; a receipt that came first names its row as it is drawn', (t) => {
    const shared = new Map();
    const r = room(t, { knownReceipt: row => shared.get(row.pending_row) });
    r.live(unsaved(photo(1), 'pending-1'));
    r.live(photo(2));
    const [group] = r.feed.children;
    assert.deepEqual([group.dataset.pendingRow, group.dataset.rowAddress], ['pending-1', undefined]);
    assert.equal(r.media.confirmRow(receipt('pending-1', ROW('p1'))), true);
    assert.deepEqual([group.dataset.pendingRow, group.dataset.rowAddress, r.tiles()[0].dataset.rowAddress],
        [undefined, ROW('p1'), ROW('p1')], 'the group\'s frame is that photo\'s own: it is named with it');

    const early = receipt('pending-9', ROW('f9'), { reply_author_label: 'Survey desk', stored_history_id: 'h-9',
        room_revisions: { 1: 53, 6: 134 }, reply_excerpt_disabled: true });
    shared.set(early.pending_row, early);
    assert.equal(r.media.confirmRow(early), false, 'its row is not drawn: only the shared ledger keeps the receipt');
    for (let i = 0; i < 70; i += 1) r.media.confirmRow(receipt(`pending-text-${i}`, ROW(`t${i}`)));
    r.live(unsaved(file(9), 'pending-9'));
    const lone = r.feed.children[1];
    const item = lone.querySelector('.chat-file-item');
    assert.deepEqual([lone.dataset.rowAddress, lone.dataset.pendingRow, item.dataset.rowAddress, item.dataset.storedHistoryId,
        item.dataset.historyId], [ROW('f9'), undefined, ROW('f9'), 'h-9', undefined], 'drawn already named');
    const ref = quoted(r.replies.bubbleRef(lone));
    assert.deepEqual([ref.address, ref.snippet, ref.author], [ROW('f9'), 'Notes 9', 'Survey desk']);
    assert.deepEqual(JSON.parse(item.dataset.roomRevisions), { 1: 53, 6: 134 });
    assert.equal(excerptBody(item.querySelector('.chat-file-caption')), null, 'this receipt withholds the passage, not Reply');
    r.live(unsaved(file(9), 'pending-9'));
    r.live({ ...unsaved(file(9), 'pending-9'), row_address: ROW('f9'), stored_history_id: 'h-9' });
    r.replay(file(9), 'h-9', 9);
    assert.deepEqual([r.feed.children.length, item.dataset.historyId, r.media.confirmRow(receipt('pending-9', ROW('f9')))],
        [2, 'h-9', false], 'its live frame again, its saved form and its replay find it; its receipt again names nothing');
});

for (const [deliver, first, second, selector, snippet] of [
    [photo, ROW('p1'), ROW('p2'), '.chat-photo-open', 'View 1'],
    [file, ROW('f1'), ROW('f2'), '.chat-file-card', 'Notes 1'],
]) {
    test(`an open menu follows the first ${deliver.name} from lone pending delivery to a saved tile`, (t) => {
        const r = room(t);
        r.live(unsaved(deliver(1), 'pending-first'));
        const tile = r.tiles()[0];
        const open = () => tile.querySelector(selector).emit('contextmenu', { clientX: 40, clientY: 50 });
        open();
        const menu = r.openMenu();
        const held = r.item('reply');
        assert.deepEqual([r.items(), held.disabled, tile.dataset.rowMenuOpen], [['reply'], true, '1']);

        r.live(deliver(2));
        r.menu.refresh();
        assert.deepEqual([r.openMenu() === menu, held.disabled, r.tiles()[1].dataset.rowAddress], [true, true, second]);
        assert.equal(r.media.confirmRow(receipt('pending-first', first)), true);
        r.menu.refresh();
        assert.deepEqual([r.openMenu() === menu, r.item('reply') === held, held.disabled, r.doc.activeElement === held],
            [true, true, false, true]);
        held.click();
        assert.deepEqual(said(r.started), [[first, snippet]]);
        assert.equal(tile.dataset.rowMenuOpen, undefined);

        open();
        const header = r.feed.children[0].querySelector('.chat-group-title');
        const press = header.emit('contextmenu', { clientX: 40, clientY: 50 });
        assert.deepEqual([press.defaultPrevented, r.openMenu(), r.started], [undefined, null, []],
            'a new gesture on the group title dismisses the tile menu without quoting it');
    });
}

test('identical photos with different rows both show; a repeat of the same row and history after live draw nothing more', (t) => {
    const r = room(t);
    const same = { caption: 'Same view' };
    r.live(photo(1, same));
    r.live(photo(2, same));
    r.live(photo(1, same));
    r.live(unsaved(photo(3, same), 'pending-3'));
    r.live(unsaved(photo(3, same), 'pending-3'));
    r.replay(photo(1, same), 'h-1', 1);
    r.replay(photo(2, same), 'h-2', 2);
    assert.deepEqual(r.tiles().map((tile) => [tile.dataset.rowAddress, tile.dataset.pendingRow, tile.dataset.historyId]),
        [[ROW('p1'), undefined, 'h-1'], [ROW('p2'), undefined, 'h-2'], [undefined, 'pending-3', undefined]]);
});

test('live first: the unsaved photo the person reads stays in place and takes its replayed copy\'s history id; the copy leaves', (t) => {
    const r = room(t);
    r.live(unsaved(photo(1), 'pending-1'));
    r.live(photo(2));
    r.replay(photo(1), 'h-1', 1);
    const [group, copyGroup] = r.feed.children;
    const [pending, second, copy] = r.tiles();
    assert.deepEqual([r.feed.children.length, copy.dataset.historyId, copyGroup.contains(copy)], [2, 'h-1', true], 'history drew the row again');
    const shown = pending.querySelector('.chat-photo-open');
    shown.focus();
    shown.emit('keydown', { key: 'F10', shiftKey: true });
    const menu = r.openMenu();
    const held = r.item('reply');
    r.writes.length = 0;
    assert.equal(r.media.confirmRow(receipt('pending-1', ROW('p1'), { stored_history_id: 'h-1' })), true);
    r.menu.refresh();
    const now = r.tiles();
    assert.deepEqual([now.length, now[0] === pending, now[1] === second, copy.isConnected, copyGroup.isConnected,
        r.writes.length, r.writes[0] === copyGroup], [2, true, true, false, false, 1, true],
    'only the copy leaves, with its own bubble, never as the reading anchor; the read photo and its neighbour stay');
    assert.deepEqual([pending.dataset.rowAddress, pending.dataset.pendingRow, pending.dataset.storedHistoryId, pending.dataset.historyId,
        pending.dataset.historyOffset, group.dataset.rowAddress, group.classList.contains('is-multiple')],
    [ROW('p1'), undefined, 'h-1', 'h-1', '1', ROW('p1'), true]);
    assert.deepEqual([r.openMenu() === menu, r.item('reply') === held, held.disabled, r.doc.activeElement === held, pending.dataset.rowMenuOpen],
        [true, true, false, true, '1'], 'the same menu and its own Reply, enabled; focus moves to it from the menu');
    held.click();
    assert.deepEqual(said(r.started), [[ROW('p1'), 'View 1']]);
    r.live(unsaved(photo(1), 'pending-1'));
    r.live({ ...unsaved(photo(1), 'pending-1'), row_address: ROW('p1'), stored_history_id: 'h-1' });
    r.replay(photo(1), 'h-1', 1);
    assert.deepEqual([r.tiles().length, r.feed.children.length, r.media.confirmRow(receipt('pending-1', ROW('p1'), { stored_history_id: 'h-1' }))],
        [2, 1, false], 'its live frame, saved frame, replay and receipt again draw and name nothing more');
});

test('the copy the person holds stays instead; the group it leaves takes its remaining photo\'s address, author and time', (t) => {
    const r = room(t, { clock: (ts) => ({ short: String(ts).slice(11, 19), full: String(ts) }) });
    r.live(unsaved(photo(1), 'pending-1'));
    r.live(photo(2, { ts: LATER, reply_author_label: 'Field assistant' }));
    r.replay(photo(1), 'h-1', 1);
    const [group, copyGroup] = r.feed.children;
    const [pending, second, copy] = r.tiles();
    const sender = group.querySelector('.sender');
    const time = group.querySelector('.msg-time');
    assert.deepEqual([sender.textContent, sender.dataset.mediaAuthorDefault, time.textContent, group.dataset.pendingRow],
        ['Ouroboros', 'assistant', '10:00:00', 'pending-1'], 'the group\'s frame is its first photo\'s');
    const caption = copy.querySelector('figcaption');
    r.doc.selection = { isCollapsed: false, anchorNode: caption, focusNode: caption, rangeCount: 1,
        getRangeAt: () => ({ intersectsNode: (node) => node.contains(caption) }) };
    r.writes.length = 0;
    assert.equal(r.media.confirmRow(receipt('pending-1', ROW('p1'), { stored_history_id: 'h-1' })), true);
    assert.deepEqual([pending.isConnected, copy.isConnected, copyGroup.isConnected, r.writes.length, r.writes[0] === pending,
        copy.dataset.rowAddress, copy.dataset.storedHistoryId, copy.dataset.historyId, r.doc.selection.anchorNode === caption],
    [false, true, true, 1, true, ROW('p1'), 'h-1', 'h-1', true], 'the selected copy stays as it is; the other leaves alone');
    assert.deepEqual([r.tiles().length, r.tiles()[0] === second, group.classList.contains('is-multiple'), group.querySelector('.chat-group-title'),
        group.dataset.rowAddress, group.dataset.pendingRow, group.dataset.historySource, sender.textContent,
        sender.dataset.mediaAuthorDefault, time.textContent, group.dataset.ts],
    [2, true, false, null, ROW('p2'), undefined, undefined, 'Field assistant', undefined, '10:00:05', String(Date.parse(LATER))],
    'its group is its other photo\'s single row: that photo\'s own address, author and time, and no place in history');
    r.doc.selection = null;
    r.live(unsaved(photo(1), 'pending-1'));
    assert.equal(r.tiles().length, 2, 'a repeat of the frame finds the copy that stayed');
    group.querySelector('.chat-photo-open').emit('contextmenu', { clientX: 5, clientY: 5 });
    r.item('reply').click();
    assert.deepEqual(r.started.splice(0), [{ address: ROW('p2'), snippet: 'View 2', author: 'Field assistant', ts: LATER }]);
});

for (const surface of ['photo reader', 'photo actions menu', 'document reader']) {
    test(`the later history tile keeps its open ${surface} and focus when the live twin leaves`, async (t) => {
        const r = room(t);
        const isMenu = surface === 'photo actions menu';
        const isDocument = surface === 'document reader';
        const make = isDocument ? (n) => file(n, { file_base64: 'aGVsbG8=' }) : photo;
        const frames = frameQueue();
        r.doc.defaultView.requestAnimationFrame = frames.request;
        r.doc.defaultView.cancelAnimationFrame = frames.cancel;
        t.after(frames.drop);

        // This album already started in history. The pending and subsequently replayed tile share its grid.
        r.replay(make(0), 'h-0', 0);
        r.live(unsaved(make(1), 'pending-surface'));
        r.replay(make(1), 'h-1', 1);
        const [neighbour, early, later] = r.tiles();
        assert.equal(early.parentElement, later.parentElement);
        const trigger = later.querySelector(isMenu ? 'summary' : isDocument ? '.chat-file-card' : '.chat-photo-open');
        trigger.click();
        const layer = r.doc.querySelectorAll(isMenu ? '.chat-photo-menu' : '.document-reader').find(node => node.parentElement === r.doc.body);
        const focus = r.doc.activeElement;
        assert.ok(layer?.contains(focus));
        assert.equal(later.contains(focus), false, 'focus in a body-level surface cannot itself hold the tile');
        const saved = receipt('pending-surface', make(1).row_address, { stored_history_id: 'h-1' });
        assert.equal(r.media.confirmRow(saved), true);
        if (isMenu) {
            // Model the grid's reflow and the accompanying scroll event, after the DOM write moved the opener.
            trigger.rect = { ...trigger.rect, left: 40, right: 140 };
            await Promise.resolve();
            r.doc.defaultView.emit('scroll', { target: r.feed });
            frames.flush();
            assert.equal(layer.css.get('--ui-popup-left'), '40px');
        }
        assert.equal(r.tiles().length, 2);
        assert.equal(r.tiles()[0], neighbour);
        assert.equal(r.tiles()[1], later);
        assert.equal(early.isConnected, false);
        assert.deepEqual([later.dataset.rowAddress, later.dataset.historyId], [saved.row_address, 'h-1']);
        assert.deepEqual([layer.parentElement === r.doc.body, r.doc.activeElement === focus], [true, true]);
        if (isDocument) {
            await Promise.resolve();
            assert.equal(layer.querySelector('.document-reader-source').textContent, 'hello');
        }
        focus.emit('keydown', { key: 'Escape' });
        assert.equal(r.doc.activeElement, trigger, 'closing the same surface returns to the same tile');
        r.replay(make(1), 'h-1', 1);
        r.live(unsaved(make(1), saved.pending_row));
        assert.equal(r.tiles().length, 2, 'repeating both inputs does not remount the other copy');
    });
}

test('a receipt deferred by a photo menu and another hold merges on portal release without another receipt', async (t) => {
    const r = room(t, { useReceipts: true });
    const pending = 'pending:chat:1@' + TS + '#' + 'a'.repeat(64);
    const saved = receipt(pending, ROW('p1'), { stored_history_id: 'h-1', room_revisions: { 1: 2 } });
    r.live(unsaved(photo(1), pending));
    r.replay(photo(1), 'h-1', 1);
    const [early, later] = r.tiles();
    const caption = early.querySelector('figcaption');
    r.doc.selection = { isCollapsed: false, anchorNode: caption, rangeCount: 1,
        getRangeAt: () => ({ intersectsNode: node => node.contains(caption) }) };
    later.querySelector('summary').click();
    r.live({ ...saved, type: 'chat_row_saved' });
    assert.deepEqual([r.tiles().length, early.dataset.pendingRow, early.dataset.rowAddress, later.dataset.roomRevisions],
        [2, undefined, ROW('p1'), undefined], 'the pending copy gains its address while both interactions survive');

    // The click outside releases the portal without returning focus to its tile or emitting a feed focusout.
    r.doc.body.emit('pointerdown');
    r.doc.body.focus(); // the DOM double does not blur a menu item removed from the top-level surface
    await flush();
    assert.deepEqual([r.tiles().length, r.tiles()[0] === early, later.isConnected, early.dataset.historyId,
        early.dataset.rowAddress, r.doc.selection.anchorNode === caption], [1, true, false, 'h-1', ROW('p1'), true]);
    assert.deepEqual(JSON.parse(early.dataset.roomRevisions), { 1: 2 });
});

test('the same physical media receipt can confirm its exact projected pending row before or after drawing', (t) => {
    const shared = new Map();
    const r = room(t, { knownReceipt: frame => shared.get(frame.pending_row) });
    const early = receipt('pending-early-projected', ROW('p1'), { stored_history_id: 'h-1' });
    const late = receipt('pending-late-projected', ROW('p2'), { stored_history_id: 'h-2' });
    shared.set(early.pending_row, early);
    r.live(unsaved(photo(1, { chat_id: 71 }), early.pending_row));
    r.live(unsaved(photo(2, { chat_id: 71 }), late.pending_row));
    const [first, second] = r.tiles();
    assert.equal(first.dataset.rowAddress, early.row_address);
    assert.equal(r.media.confirmRow({ ...late, task_id: 'other-task' }), false);
    assert.equal(second.dataset.rowAddress, undefined);
    assert.equal(r.media.confirmRow(late), true);
    assert.equal(r.tiles()[1], second);
    assert.equal(r.replies.bubbleRef(second).address, late.row_address);
});

for (const historyFirst of [false, true]) test(`caption survives a retained-only range on the later tile (${historyFirst ? 'history' : 'live'} first)`, (t) => {
    let retained;
    const r = room(t, { retainedRanges: () => retained });
    const showSaved = () => r.replay(photo(1), 'h-1', 1);
    const showPending = () => r.live(unsaved(photo(1), 'pending-twin'));
    if (historyFirst) { showSaved(); showPending(); } else { showPending(); showSaved(); }
    const [first, later] = r.tiles();
    const caption = later.querySelector('figcaption');
    const words = Object.assign(r.doc.createTextNode('View 1'), { nodeType: 3, data: 'View 1' });
    caption.append(words);
    retained = [[words, 0, words, 4]];
    r.doc.createRange = () => ({ setStart() {}, setEnd() {}, collapsed: false,
        intersectsNode: node => node.contains(words) });
    assert.equal(r.doc.getSelection(), null, 'the native range is missing during the return');
    assert.equal(r.media.confirmRow(receipt('pending-twin', ROW('p1'), { stored_history_id: 'h-1' })), true);
    assert.equal(r.tiles()[0], later);
    assert.deepEqual([first.isConnected, caption.contains(words), later.dataset.rowAddress, later.dataset.historyId],
        [false, true, ROW('p1'), 'h-1']);
});

test('history first: identical files are found by their live frames; of an unsaved copy nobody holds, the first shown stays', (t) => {
    const r = room(t);
    const same = { caption: 'Same notes', filename: 'same.txt', download_url: '/api/tasks/task-a/artifacts/same.txt' };
    r.replay(file(1, same), 'h-1', 1);
    r.replay(file(2, same), 'h-2', 2);
    r.live(file(1, same));
    r.live(file(2, same));
    const [first, second] = r.tiles();
    assert.deepEqual(r.tiles().map((tile) => [tile.dataset.rowAddress, tile.dataset.historyId]), [[ROW('f1'), 'h-1'], [ROW('f2'), 'h-2']]);
    r.live(unsaved(file(2, same), 'pending-2'));
    const copy = r.tiles()[2];
    assert.equal(r.tiles().length, 3, 'an unsaved copy is matched by no words: it shows until its save is known');
    r.writes.length = 0;
    assert.equal(r.media.confirmRow(receipt('pending-2', ROW('f2'), { stored_history_id: 'h-2' })), true);
    const [group] = r.feed.children;
    assert.deepEqual([r.tiles().length, r.tiles()[0] === first, r.tiles()[1] === second, copy.isConnected, r.writes[0] === copy,
        second.dataset.storedHistoryId, second.dataset.historyId, group.classList.contains('is-multiple'), group.dataset.rowAddress],
    [2, true, true, false, true, 'h-2', 'h-2', true, ROW('f1')]);
    r.live(unsaved(file(2, same), 'pending-2'));
    r.live(file(1, same));
    assert.equal(r.tiles().length, 2, 'the pending frame\'s repeat finds the file that stayed');
});

test('long pressing the later pending twin keeps that exact tile, not the earlier tile sharing its wrapper', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const r = room(t, { phone: true });
    r.replay(photo(1), 'h-1', 1);
    r.live(unsaved(photo(1), 'pending-twin'));
    const [history, pending] = r.tiles(), [wrapper] = r.feed.children;
    const image = pending.querySelector('.chat-photo-open');
    const finger = { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 30, clientY: 60 };
    image.emit('pointerdown', finger);
    t.mock.timers.tick(450);
    const menu = r.openMenu(), reply = r.item('reply');
    assert.deepEqual([wrapper.dataset.rowPress, history.dataset.rowMenuOpen, pending.dataset.rowMenuOpen, reply.disabled],
        ['lift', undefined, '1', true]);
    assert.equal(r.media.confirmRow(receipt('pending-twin', ROW('p1'), { stored_history_id: 'h-1' })), true);
    r.menu.refresh();
    assert.equal(r.tiles()[0], pending, 'the pressed twin, still the same DOM tile');
    assert.deepEqual([history.isConnected, pending.dataset.historyId, r.openMenu() === menu, r.item('reply') === reply, reply.disabled],
        [false, 'h-1', true, true, false]);
    image.emit('pointerup', finger);
    reply.emit('pointerdown', { ...finger, pointerId: 2 });
    reply.click();
    assert.deepEqual(said(r.started), [[ROW('p1'), 'View 1']]);
});

test('a held media copy gains Reply immediately; merging the two nodes waits for release', (t) => {
    const saved = receipt('pending-both', ROW('p1'), { stored_history_id: 'h-1', room_revisions: { 1: 33 } });
    let known = null;
    const r = room(t, { knownReceipt: () => known });
    r.replay(photo(1), 'h-1', 1);
    const frame = unsaved(photo(1), saved.pending_row);
    r.live(frame);
    const [history, pending] = r.tiles();
    history.querySelector('.chat-photo-open').focus();
    const image = pending.querySelector('.chat-photo-open');
    const finger = { pointerType: 'touch', isPrimary: true, pointerId: 1, clientX: 30, clientY: 60 };
    image.emit('pointerdown', finger);
    known = saved;
    assert.equal(r.media.confirmRow(saved), null, 'focus holds the replay and the finger holds precisely the live tile');
    r.live(frame);
    assert.deepEqual([r.tiles().length, pending.dataset.pendingRow, pending.dataset.rowAddress, history.dataset.storedHistoryId,
        history.dataset.roomRevisions, r.media.hasPendingRow(saved.pending_row)], [2, undefined, ROW('p1'), undefined, undefined, false]);
    image.emit('pointerup', finger);
    assert.equal(r.media.confirmRow(saved), true, 'release permits the room to apply the same receipt');
    assert.equal(r.tiles()[0], history);
    assert.equal(pending.isConnected, false);
    assert.deepEqual(JSON.parse(history.dataset.roomRevisions), { 1: 33 });
});

test('a retained replay keeps its own author, caption policy and room revisions when a live twin gives it a receipt', (t) => {
    const r = room(t, { clock: ts => ({ short: ts.slice(11, 19), full: ts }) });
    const address = `row:1@${LATER}#replay-2`;
    r.replay(file(1), 'h-1', 1);
    r.replay(file(2, { ts: LATER, row_address: address, caption: 'Saved caption', reply_author_label: 'Survey desk',
        reply_excerpt_disabled: true, room_revisions: { 1: 34, 3: 83 } }), 'h-2', 2);
    r.live(unsaved(file(2, { caption: 'Early caption' }), 'pending-f2'));
    const [first, replay, live] = r.tiles(), [wrapper] = r.feed.children;
    assert.equal(r.media.hasPendingRow('pending-f2'), true);
    assert.equal(r.media.confirmRow(receipt('pending-f2', `row:1@${LATER}#early-2`, { stored_history_id: 'h-2',
        reply_author_label: 'Early author', room_revisions: { 1: 20 } })), true);
    const caption = replay.querySelector('.chat-file-caption');
    assert.deepEqual([live.isConnected, replay.dataset.rowAddress, replay.dataset.historySource,
        replay.dataset.historyOffset, replay.dataset.storedHistoryId, r.media.hasPendingRow('pending-f2')],
        [false, address, 'page-1', '2', 'h-2', false]);
    assert.deepEqual(JSON.parse(replay.dataset.roomRevisions), { 1: 34, 3: 83 });
    assert.equal(excerptBody(caption), null);
    assert.ok(excerptBody(first.querySelector('.chat-file-caption')), 'one tile’s policy cannot withhold its neighbour’s caption');

    assert.equal(r.media.retireTile(first), true, 'ordinary history eviction uses the same tile retirement');
    assert.deepEqual([r.replies.draws(ROW('f1')), r.replies.draws(address), wrapper.dataset.rowAddress, wrapper.dataset.historySource,
        wrapper.dataset.historyOffset, wrapper.dataset.historyId, wrapper.classList.contains('is-multiple'),
        wrapper.querySelector('.chat-group-title'), wrapper.querySelector('.sender').textContent,
        wrapper.querySelector('.msg-time').textContent],
    [false, true, address, 'page-1', '2', undefined, false, null, 'Survey desk', '10:00:05'], 'only the surviving row remains a quote landing');
    assert.deepEqual(quoted(r.replies.bubbleRef(wrapper)), { address, snippet: 'Saved caption', author: 'Survey desk', ts: LATER });
    assert.equal(r.media.retireTile(caption), true, 'retiring the last tile also retires its wrapper');
    assert.deepEqual([wrapper.isConnected, r.replies.draws(address)], [false, false]);
});

for (const pending of [false, true]) {
    test(`Reply quotes a ${pending ? 'pending' : 'saved'} living card publication after its editor changes`, async (t) => {
        const id = `card_survey_${pending}`;
        const original = 'The first survey';
        const changed = 'The revised survey';
        const second = 'Another publication of the survey';
        let revision = 1;
        const card = () => ({ card_id: id, kind: 'components', title: revision === 1 ? 'Plans' : 'Revised plans', revision });
        t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => ({ ...card(),
            fallback_text: revision === 1 ? original : changed, components: [], submissions_summary: [] }) }));
        const r = cardRoom(t);
        const live = { type: 'card', role: 'assistant', task_id: 'task-a', ts: TS, card: card(),
            fallback_text: original, row_address: ROW('survey-first'), reply_author_label: 'Survey desk' };
        const firstQuote = { address: live.row_address, snippet: original, author: 'Survey desk', ts: TS };
        r.live(pending ? unsaved(live, 'pending-survey') : { ...live, stored_history_id: 'chat:1' });
        await flush();
        const [editor] = r.feed.children;
        revision = 2;
        r.live({ type: 'card_state', card: card(), submissions_summary: [] });
        await flush();
        assert.deepEqual([r.feed.children[0] === editor, editor.querySelector('.chat-card-title').textContent,
            editor.dataset.rowWords, editor.dataset.publicationWords], [true, 'Revised plans', changed, original]);
        if (pending) {
            assert.equal(r.replies.bubbleRef(editor), null);
            assert.equal(r.media.confirmRow(receipt('pending-survey', live.row_address, { stored_history_id: 'chat:1' })), true);
        }
        editor.querySelector('.chat-message-reply').click();
        assert.deepEqual([r.replies.frameField(), quoted(r.replies.echoRow().reply_to)], [{ reply_to: live.row_address }, firstQuote]);

        const { fallback_text: _fallback, ...source } = live;
        r.replay({ ...source, text: original }, 'chat:1', 1);
        const next = { ...source, card: card(), text: second, ts: LATER, row_address: ROW('survey-second', LATER),
            reply_author_label: 'Evening desk' };
        r.replay(next, 'chat:2', 2);
        const [first, copy] = r.feed.children;
        assert.equal(first, editor);
        assert.equal(r.feed.querySelectorAll('.chat-card').length, 1, 'another publication cannot mount a second editor');
        assert.deepEqual([quoted(r.replies.bubbleRef(first)), quoted(r.replies.bubbleRef(copy))],
            [firstQuote, { address: next.row_address, snippet: second, author: 'Evening desk', ts: LATER }]);
        assert.deepEqual(quoted(r.replies.echoRow().reply_to), firstQuote, 'history never rewrites a staged quotation');
    });
}

test('a saved card publication can recover an evicted editor once its own text is released', async (t) => {
    t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => ({ card_id: 'card_lantern',
        title: 'Lantern survey', revision: 2, kind: 'components', fallback_text: 'Current survey', components: [] }) }));
    const r = cardRoom(t);
    const card = { type: 'card', role: 'assistant', task_id: 'task-a', ts: TS, text: 'First survey', row_address: ROW('first'),
        card: { card_id: 'card_lantern', title: 'Lantern survey', revision: 1, kind: 'components' } };
    const later = { ...card, text: 'Second survey', ts: LATER, row_address: ROW('second', LATER), reply_author_label: 'Lantern desk' };
    r.replay(card, 'chat:1', 1);
    r.replay(later, 'chat:2', 2);
    const [editor, copy] = r.feed.children;
    assert.deepEqual([editor.dataset.cardId, copy.dataset.cardPublicationCopy], ['card_lantern', '1']);
    r.media.release(editor); editor.remove();
    copy.querySelector('.chat-message-reply').focus(); r.replay(later, 'chat:2', 2);
    assert.equal(r.feed.children[0], copy, 'a focused saved row is still the row being read');
    r.doc.body.focus(); r.replay(later, 'chat:2', 2);
    const [recovered] = r.feed.children;
    assert.deepEqual([r.feed.children.length, copy.isConnected, recovered.dataset.cardId, recovered.dataset.historyId,
        recovered.dataset.rowAddress, recovered.dataset.rowWords], [1, false, 'card_lantern', 'chat:2', later.row_address, later.text]);
    await flush();
    recovered.querySelector('.chat-message-reply').click();
    assert.deepEqual([recovered.dataset.rowWords, r.replies.frameField(), quoted(r.replies.echoRow().reply_to)],
        ['Current survey', { reply_to: later.row_address }, { address: later.row_address, snippet: later.text, author: 'Lantern desk', ts: LATER }],
        'on reopening from saved history, a body already newer than the publication still changes only the editor');
});

// `text` drawn as the one Text of `body`, its units `from` to `to` selected and standing still: what the quote reads.
function stillSelection({ doc }, body, text, from, to) {
    body.textContent = '';
    body.rect = { left: 20, top: 150, right: 140, bottom: 175, width: 120, height: 25 };
    const words = Object.assign(doc.createTextNode(text), { nodeType: 3, data: text, length: text.length });
    body.append(words);
    const range = { commonAncestorContainer: words, startContainer: words, endContainer: words,
        startOffset: from, endOffset: to, intersectsNode: (node) => node.contains(words), getClientRects: () => [body.rect],
        comparePoint(node, offset) {
            assert.equal(node, words, 'all range boundaries are in the single text node');
            return offset < this.startOffset ? -1 : offset > this.endOffset ? 1 : 0;
        } };
    doc.selection = { isCollapsed: false, anchorNode: words, focusNode: words, rangeCount: 1, getRangeAt: () => range };
    return range;
}
const quoteButton = (doc) => doc.querySelectorAll('.chat-reply-selection-action')[0] || null;

test('no quote button floats over what covers the room, however its selection is heard; uncovered it is offered again', (t) => {
    const env = installDomDouble();
    t.after(env.restore);
    const { doc, el } = env, frames = frameQueue(), { feed, room: root } = roomWithFeed('page active', env);
    doc.defaultView.requestAnimationFrame = frames.request;
    doc.defaultView.cancelAnimationFrame = frames.cancel;
    t.after(frames.drop);
    doc.body.append(root);
    feed.rect = { left: 0, top: 50, right: 390, bottom: 670, width: 390, height: 620 };
    const bubble = el('div', { className: 'chat-bubble assistant', dataset: { rowAddress: ROW('covered') } },
        el('div', { className: 'message', dataset: { replyBody: '' } }));
    feed.append(bubble);
    stillSelection(env, bubble.children[0], 'Compare these two views.', 8, 17);
    const quote = bindExcerptAction({ feed, present: () => true, choose() {} });
    doc.emit('selectionchange');
    assert.equal(quoteButton(doc)?.textContent, 'Reply to quote');
    coverRoom(root);
    assert.equal(quoteButton(doc), null, 'it leaves with the cover');
    doc.emit('selectionchange');
    quote.refreshFor(bubble);  // the row's save, heard while the room lives on behind the cover
    frames.flush();
    assert.equal(quoteButton(doc), null, 'and nothing brings it over the cover');
    coverRoom(root, false);
    doc.emit('selectionchange');  // the shell gives the room its selection back
    assert.ok(quoteButton(doc), 'uncovered, its selection offers the quote again');
    quote.destroy();
    assert.deepEqual([quoteButton(doc), root.listenerCount()], [null, 0], 'a room taken down leaves neither a button nor a listener');
});

for (const kind of ['ordinary text', 'photo caption']) {
    test(`saving ${kind} makes a still selection quotable without touching focus or the draft`, (t) => {
        const r = room(t);
        const frames = frameQueue();
        r.doc.defaultView.requestAnimationFrame = frames.request;
        r.doc.defaultView.cancelAnimationFrame = frames.cancel;
        t.after(frames.drop);
        r.feed.rect = { left: 0, top: 50, right: 390, bottom: 670, width: 390, height: 620 };
        const text = 'Compare these two views.';
        const saved = receipt('pending-selection', ROW('selection'));
        const photoCaption = kind === 'photo caption';
        if (photoCaption) r.live(unsaved(photo(1, { caption: text }), saved.pending_row));
        else r.feed.append(r.el('div', { className: 'chat-bubble assistant', dataset: { pendingRow: saved.pending_row } },
            r.el('div', { className: 'message', dataset: { replyBody: '' } })));
        const [bubble] = r.feed.children;
        const body = bubble.querySelector(photoCaption ? 'figcaption' : '.message');
        const range = stillSelection(r, body, text, 8, 17), selected = r.doc.selection;
        const draft = r.doc.getElementById('chat-input');
        draft.value = 'Keep this draft';
        draft.focus();
        r.doc.emit('selectionchange');
        const action = () => quoteButton(r.doc);
        assert.equal(action(), null, 'the pending row has no canonical passage');
        if (photoCaption) assert.equal(r.media.confirmRow(saved), true);
        else r.replies.stamp(bubble, saved);
        const source = photoCaption ? body : bubble;
        assert.equal(source.dataset.rowAddress, saved.row_address);
        assert.equal(excerptBody(source), body, 'the saved row exposes its original text body');
        assert.deepEqual(readExcerpt(source, range), { text: 'these two', start_utf16: 8 });
        assert.equal(frames.size, 1, 'save alone scheduled the next quote paint');
        assert.equal(action(), null, 'the save schedules the paint without a new selection event');
        frames.flush();
        assert.equal(action()?.textContent, 'Reply to quote', 'save alone re-evaluates the stationary range');
        assert.deepEqual([r.doc.getSelection() === selected, r.doc.activeElement === draft, draft.value, r.replies.frameField()],
            [true, true, 'Keep this draft', {}]);
    });
}

test('two stored rows with one address and the same words both show; each id finds only its own copy', (t) => {
    const r = room(t);
    const twin = file(1, { caption: 'Same notes' });
    r.replay(twin, 'h-1', 1);
    r.replay(twin, 'h-2', 2);
    r.replay(twin, 'h-2', 2);
    r.live({ ...twin, stored_history_id: 'h-2' });
    assert.deepEqual(r.tiles().map((tile) => tile.dataset.historyId), ['h-1', 'h-2'], 'one copy per stored row');
    r.live(unsaved(twin, 'pending-3'));
    assert.equal(r.media.confirmRow(receipt('pending-3', ROW('f1'), { stored_history_id: 'h-3' })), true, 'no copy of its row shown');
    r.replay(twin, 'h-3', 3);
    r.replay(twin, 'h-4', 4);
    assert.deepEqual(r.tiles().map((tile) => [tile.dataset.historyId, tile.dataset.storedHistoryId]),
        [['h-1', undefined], ['h-2', 'h-2'], ['h-3', 'h-3'], ['h-4', undefined]], 'the row saved live is found by its replay; a fourth row shows');
});

test('an older host\'s unnamed frame is still found by its words, and only its own replay joins it', (t) => {
    const r = room(t);
    const { row_address: _address, ...old } = photo(5, { task_id: 'task-o' });
    r.live(old);
    r.live(old);
    r.replay({ ...old, row_address: ROW('p5') }, 'h-5', 1);
    r.replay({ ...old, row_address: ROW('p5') }, 'h-6', 2);
    assert.deepEqual(r.tiles().map((tile) => tile.dataset.historyId), ['h-5', 'h-6']);
});

test('a lone video and a link card without a caption take their receipt\'s author and stored row; a link keeps its own press', (t) => {
    const r = room(t);
    const video = { type: 'video', role: 'assistant', task_id: 'task-v', ts: TS, mime: 'video/mp4', video_base64: 'aGVsbG8=',
        row_address: ROW('v1') };
    const links = { type: 'links', role: 'assistant', task_id: 'task-l', ts: TS, title: 'Survey sources', row_address: ROW('l1'),
        actions: [{ label: 'Field guide', url: 'https://example.com/guide' }] };
    r.live(unsaved(video, 'pending-v'));
    r.replay(video, 'h-v', 3);
    r.live(unsaved(links, 'pending-l'));
    const [shown, replayed, card] = r.feed.children;
    assert.equal(r.media.confirmRow(receipt('pending-v', ROW('v1'), { task_id: 'task-v', stored_history_id: 'h-v',
        reply_author_label: 'Survey desk' })), true);
    assert.equal(r.media.confirmRow(receipt('pending-l', ROW('l1'), { task_id: 'task-l', stored_history_id: 'h-l',
        reply_author_label: 'Ouroboros', reply_author_default: true })), true);
    assert.deepEqual([r.feed.children.length, replayed.isConnected, shown.dataset.historyId, shown.dataset.storedHistoryId,
        card.dataset.storedHistoryId, card.dataset.historyId], [2, false, 'h-v', 'h-v', 'h-l', undefined],
    'the video shown first stays and its replayed copy leaves whole');
    assert.deepEqual([quoted(r.replies.bubbleRef(shown)), quoted(r.replies.bubbleRef(card)).byDefault],
        [{ address: ROW('v1'), snippet: '', author: 'Survey desk', ts: String(new Date(Date.parse(TS)).toISOString()) }, true]);
    const link = card.querySelector('a');
    assert.deepEqual([link.emit('click', { button: 0 }).defaultPrevented, link.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented],
        [undefined, undefined], 'a link opens and keeps the browser\'s menu');
    const title = card.querySelector('.chat-links-title');
    r.doc.selection = { isCollapsed: false, anchorNode: title, focusNode: title, toString: () => 'Survey', removeAllRanges() {} };
    assert.deepEqual([title.emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, r.openMenu()], [undefined, null],
        'words selected on the card keep the browser\'s menu');
    r.doc.selection = null;
});

test('a single photo, file or video quotes its caption or a file\'s name, never menu or player words; a link keeps its own menu', (t) => {
    const r = room(t);
    r.live(photo(1, { task_id: 'task-p' }));
    r.live(file(2, { task_id: 'task-f', caption: '' }));
    r.live({ type: 'video', role: 'assistant', task_id: 'task-v', ts: TS, mime: 'video/mp4', video_base64: 'aGVsbG8=',
        row_address: ROW('v1') });
    r.live({ type: 'links', role: 'assistant', task_id: 'task-l', ts: TS, title: 'Survey sources', row_address: ROW('l1'),
        actions: [{ label: 'Field guide', url: 'https://example.com/guide' }] });
    const [single, document, video, links] = r.feed.children;
    single.querySelector('.chat-photo-open').emit('contextmenu', { clientX: 5, clientY: 5 });
    r.item('reply').click();
    const card = document.querySelector('.chat-file-card');
    card.focus();
    card.emit('keydown', { key: 'ContextMenu' });
    r.item('reply').click();
    video.querySelector('.chat-media-player').emit('contextmenu', { clientX: 5, clientY: 5 });
    r.item('reply').click();
    assert.deepEqual(said(r.started), [[ROW('p1'), 'View 1'], [ROW('f2'), 'notes-2.txt'], [ROW('v1'), '']]);

    assert.equal(links.querySelector('a').emit('contextmenu', { clientX: 1, clientY: 1 }).defaultPrevented, undefined,
        'a link keeps the browser\'s menu');
    links.querySelector('.chat-links-title').emit('contextmenu', { clientX: 1, clientY: 1 });
    r.item('reply').click();
    const [[address, snippet]] = said(r.started);
    assert.deepEqual([address, snippet.startsWith('Survey sources')], [ROW('l1'), true]);
});

test('a row saved under its open menu gains Reply in the place it held, the focused Copy and the menu\'s place staying', (t) => {
    const r = room(t);
    const words = r.el('div', { className: 'message', text: 'We meet at ten.' });
    const bubble = r.el('div', { className: 'chat-bubble assistant', dataset: { pendingRow: 'pending-t' } },
        r.el('div', { className: 'sender', text: 'Ouroboros' }), words);
    r.feed.append(bubble);
    r.media.attachCopyControl(bubble, 'We meet at ten.');
    words.emit('contextmenu', { clientX: 40, clientY: 50 });
    const menu = r.openMenu();
    const [held, copy] = menuRows(menu);
    assert.deepEqual([r.items(), held.disabled, r.doc.activeElement === copy, menu.css.get('--ui-popup-left')],
        [['reply', 'copy'], true, true, '40px']);
    // The text's owner names the bubble in place (the shared confirmation in chat.js), then the menu looks again.
    bubble.dataset.rowAddress = ROW('t1');
    delete bubble.dataset.pendingRow;
    r.menu.refresh();
    r.menu.refresh();
    const now = menuRows(menu);
    assert.deepEqual([r.openMenu() === menu, now.length, now[0] === held, now[1] === copy, held.disabled,
        r.doc.activeElement === copy, menu.css.get('--ui-popup-left')], [true, 2, true, true, false, true, '40px'],
    'the same items in the same places, focus kept; Reply enabled where it was held');
    held.click();
    assert.deepEqual(said(r.started), [[ROW('t1'), 'We meet at ten.']]);
});

test('a Copy-only menu whose row is named later gains Reply after Copy, never in Copy\'s place under the pointer', (t) => {
    const r = room(t);
    const words = r.el('div', { className: 'message', text: 'Counts are in.' });
    const bubble = r.el('div', { className: 'chat-bubble assistant' }, r.el('div', { className: 'sender', text: 'Ouroboros' }), words);
    r.feed.append(bubble);
    r.media.attachCopyControl(bubble, 'Counts are in.');
    words.emit('contextmenu', { clientX: 40, clientY: 50 });
    const menu = r.openMenu();
    const [copy] = menuRows(menu);
    const place = () => [menu.css.get('--ui-popup-left'), menu.css.get('--ui-popup-top')];
    const before = place();
    assert.deepEqual([r.items(), r.doc.activeElement === copy], [['copy'], true]);
    bubble.dataset.rowAddress = ROW('t2');
    r.menu.refresh();
    const now = menuRows(menu);
    assert.deepEqual([r.items(), now[0] === copy, r.doc.activeElement === copy, place()], [['copy', 'reply'], true, true, before],
        'Copy stays the first item, the same node, focused, the menu where it was; Reply follows it');
    r.item('reply').click();
    assert.deepEqual(said(r.started), [[ROW('t2'), 'Counts are in.']]);
});

test('a save keeps Copy under the same pointer at the bottom edge; the new Share waits for the next opening', (t) => {
    const actions = createMessageActions();
    actions.register({ key: 'share', label: 'Share', run() {} });
    const r = room(t, { actions });
    const words = r.el('div', { className: 'message', text: 'We meet at ten.' });
    const bubble = r.el('div', { className: 'chat-bubble assistant', dataset: { pendingRow: 'pending-edge' } }, words);
    r.feed.append(bubble);
    r.media.attachCopyControl(bubble, words.textContent);
    const point = { clientX: 40, clientY: 747 };
    const open = () => words.emit('contextmenu', point);
    open();
    const menu = r.openMenu();
    const [held, copy] = menuRows(menu);
    // Give the DOM double a laid-out size that changes with each menu item, unlike its fixed default rect.
    Object.defineProperty(menu, 'offsetHeight', { get: () => menuRows(menu).length * 30 });
    r.menu.refresh();
    const top = () => parseInt(menu.css.get('--ui-popup-top'), 10);
    const atPointer = () => menuRows(menu)[Math.floor((point.clientY - top()) / 30)];
    assert.deepEqual([r.items(), top(), atPointer() === copy, held.disabled], [['reply', 'copy'], 700, true, true]);

    bubble.dataset.rowAddress = ROW('t3');
    delete bubble.dataset.pendingRow;
    r.menu.refresh();
    assert.deepEqual([r.items(), top(), atPointer() === copy, r.doc.activeElement === copy, held.disabled],
        [['reply', 'copy'], 700, true, true, false]);
    held.click();
    assert.deepEqual(said(r.started), [[ROW('t3'), 'We meet at ten.']]);
    open();
    assert.deepEqual(r.items(), ['reply', 'copy', 'share']);
});

test('a question read and saved under its open menu gains Reply once; Reply quotes the question, never a chosen answer', async (t) => {
    let settle = null;
    const r = room(t, { addressRow: (row) => (row.querySelector('.chat-quiz-card') && !row.dataset.rowAddress
        ? new Promise((resolve) => { settle = resolve; }) : null) });
    const asked = r.el('div', { className: 'chat-quiz-question', text: 'Which route should the counters walk?' });
    const chosen = r.el('button', { className: 'chat-quiz-option', dataset: { chosen: '1' }, text: 'The river path' });
    const bubble = r.el('div', { className: 'chat-bubble assistant', dataset: { pendingRow: 'pending-q' } },
        r.el('div', { className: 'sender', text: 'Ouroboros' }), r.el('div', { className: 'chat-quiz-card' }, asked, chosen));
    r.feed.append(bubble);
    chosen.emit('contextmenu', { clientX: 10, clientY: 20 });
    const menu = r.openMenu();
    const [held] = menuRows(menu);
    assert.deepEqual([r.items(), held.disabled, r.doc.activeElement === menu], [['reply'], true, true]);
    bubble.dataset.rowAddress = ROW('q1');
    delete bubble.dataset.pendingRow;
    r.menu.refresh();
    assert.deepEqual([held.disabled, r.doc.activeElement === held], [false, true], 'its save names it: Reply enabled and focused');
    settle(true);
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(r.items(), ['reply'], 'the read that ends later adds nothing twice');
    held.click();
    assert.deepEqual(said(r.started), [[ROW('q1'), 'Which route should the counters walk?']]);
});

test('a question\'s material file carries no row of its own, so it borrows no neighbour\'s', (t) => {
    const r = room(t);
    r.live(photo(1));
    const material = r.media.buildDocumentBubble({ task_id: 'task-a', filename: 'brief.pdf', size_bytes: 12,
        download_url: '/api/tasks/task-a/artifacts/brief.pdf', mime: 'application/pdf' }, { displayName: 'brief.pdf' });
    assert.deepEqual([material.dataset.rowAddress, material.dataset.pendingRow, material.querySelector('[data-reply-tile]'),
        material.querySelector('[data-row-address]')], [undefined, undefined, null, null]);
});
