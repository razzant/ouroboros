// A work's earlier message in Main stands as one line (earlier_words.js; docs/DESIGN.md "A work's earlier message in Main").
// Which message, by the two facts that decide it: the same work said something newer below it, and the owner has
// written in Main since. When: at once for a row nobody saw, at the feed's rest and out of sight for one he may have
// seen. Over the DOM double with a stand-in for the reading owner; geometry and motion run in the browser lane
// (tests/test_main_earlier_words_browser.py).
import assert from 'node:assert/strict';
import test from 'node:test';
import { createEarlierWords } from '../modules/earlier_words.js';
import { applyPayload } from '../modules/i18n.js';
import { installDomDouble } from './dom_double.js';

const NOTICE = 'main_notice', ENDING = 'project_completion_summary';
const words = (task, at, fields) => ({ task, at, type: NOTICE, ...fields });
const ending = (task, at) => ({ task, at, type: ENDING });
const his = (at, fields) => ({ at, his: true, ...fields });

/** The interface's language, without the page walk a browser gives it (the double has no document to walk). */
function speak(payload) {
    const { document } = globalThis;
    globalThis.document = undefined;
    try { applyPayload(payload); } finally { globalThis.document = document; }
}

function desk(t, { kin = {}, answering, retained } = {}) {
    const { doc, el, restore } = installDomDouble();
    const priorFrame = globalThis.requestAnimationFrame, frames = [], tasks = new Set();
    globalThis.requestAnimationFrame = (run) => frames.push(run);
    t.after(() => { restore(); globalThis.requestAnimationFrame = priorFrame; });
    const feed = el('div', { className: 'chat-messages' });
    doc.body.append(feed);
    const seen = new Set(), asked = [];
    const reading = { stick: false, mutate: (write) => write(), whenResting: (task) => tasks.add(task), nearBottom: () => false,
        unseen: (row, room) => { asked.push(room); return !seen.has(row); } };
    const earlier = createEarlierWords({ feed, reading: () => reading, kin: (id) => kin[id] || [], answering, retained,
        view: () => ({ top: 0, bottom: 400 }) });
    const rows = new Map();
    /** A row takes its place in the feed (`at`, its minute) and is heard there. */
    function land({ at, his: owner = false, task = '', type = '', project = '', place = '', text = `Words of ${at}`, inside = null, ...data }) {
        const row = el('div', { className: `chat-bubble ${owner ? 'user' : 'assistant'}`, dataset: {
            ts: String(at * 60000), historySource: 'chat:main', historyOffset: String(at), historyId: `chat:${at}`, rowAddress: `row:${at}`,
            ...(task ? { taskId: task } : {}), ...(type ? { systemType: type } : {}), ...data } },
        el('div', { className: 'sender' }, ...(place ? [el('span', { dataset: { contactSource: task }, text: place })] : [])),
        el('div', { className: 'message', text }, ...(inside ? [el('div', { className: inside })] : [])),
        ...(project ? [el('button', { dataset: { intent: 'open-project' } }, el('span', { className: 'chat-live-project-name', text: project }))] : []),
        el('div', { className: 'msg-time', text: `10:0${at}` }),
        el('div', { className: 'chat-message-actions' }, el('button', { className: 'chat-message-reply' })));
        for (const [key, value] of Object.entries(row.dataset)) if (value === null) delete row.dataset[key];
        row.rect = { top: at * 20, bottom: at * 20 + 20, left: 0, right: 100, width: 100, height: 20 };
        const before = [...feed.children].find((other) => Number(other.dataset.ts) > at * 60000);
        feed.insertBefore(row, before || null);
        rows.set(at, row);
        earlier.landed(row, true);
        return row;
    }
    return {
        doc, feed, earlier, reading, rows, seen, asked, land,
        page: (...list) => list.forEach(land),
        /** The minutes that stand as lines now. */
        lines: () => [...feed.children].filter((row) => row.classList.contains('is-folded')).map((row) => Number(row.dataset.historyOffset)),
        paint: () => { for (const run of frames.splice(0)) run(); },
        /** The feed rests: who waits for the next rest says so. */
        rest: () => { for (const task of [...tasks]) { tasks.delete(task); if (task() === false) tasks.add(task); } return tasks.size; },
        line: (at) => rows.get(at).querySelector('.chat-earlier-line'),
    };
}

for (const [name, rows, lines] of [
    ['a newer word of the same work, and he wrote after it', [words('a', 1), words('a', 2), his(3)], [1]],
    ['he wrote between the two', [words('a', 1), his(2), words('a', 3)], [1]],
    ['the work ended', [words('a', 1), ending('a', 2), his(3)], [1]],
    ['a work that spoke eleven times', [...Array(8).keys()].map((n) => words('a', n + 1)).concat(his(9)), [1, 2, 3, 4, 5, 6, 7]],
    ['nothing newer from its work', [words('a', 1), his(2)], []],
    ['he has not written since', [his(1), words('a', 2), words('a', 3)], []],
    ['he never wrote', [words('a', 1), words('a', 2)], []],
    ['another work of the same Project', [words('a', 1, { project: 'Film page' }), words('b', 2, { project: 'Film page' }), his(3)], []],
    ['a program\'s letter is no word of his', [words('a', 1), words('a', 2), his(3, { declaredAuthor: '1' })], []],
    ['nor is a message the host has not saved', [words('a', 1), words('a', 2), his(3, { rowAddress: null, historyId: null })], []],
    ['an ending stays', [ending('a', 1), words('a', 2), his(3)], []],
    ['a question stays', [words('a', 1, { type: 'quiz' }), words('a', 2), his(3)], []],
    ['a file stays', [words('a', 1, { type: '' }), words('a', 2), his(3)], []],
    ['Ouroboros\'s own message stays, and folds nothing', [words('a', 1), words('a', 2, { type: 'proactive_message' }), his(3)], []],
    ['a note between works stays', [words('a', 1, { type: 'relay_entry' }), words('a', 2), his(3)], []],
    ['a message with a diagram stays', [words('a', 1, { inside: 'md-mermaid' }), words('a', 2), his(3)], []],
    ['a message with a chart stays', [words('a', 1, { inside: 'md-chart' }), words('a', 2), his(3)], []],
]) test(`history: ${name}`, (t) => {
    const room = desk(t);
    room.page(...rows);
    assert.deepEqual(room.lines(), lines);
    assert.equal(room.feed.querySelectorAll('.chat-earlier-line').length, lines.length, 'a whole message carries no line');
    // The same rows from the newest page to the oldest: what lands first never decides.
    const back = desk(t);
    back.page(...[...rows].reverse());
    assert.deepEqual(back.lines(), lines);
});

test('a work and its Continue are one work only where the page knows it', (t) => {
    const rows = [words('first', 1), words('next', 2), his(3)];
    const apart = desk(t);
    apart.page(...rows);
    assert.deepEqual(apart.lines(), []);
    const tied = desk(t, { kin: { next: ['first'] } });
    tied.page(...rows);
    assert.deepEqual(tied.lines(), [1]);
    // Learned later: the two accounts join, and what grew old waits for its moment as any row he may have seen.
    const kin = {}, late = desk(t, { kin });
    late.page(words('first', 1), words('next', 2), words('next', 3), his(4), words('other', 5));
    assert.deepEqual(late.lines(), [2]);
    late.paint();
    late.earlier.joined('next');
    assert.deepEqual(late.lines(), [2], 'the page knows of no other attempt');
    kin.next = ['first'];
    late.earlier.joined('next');
    late.rest();
    assert.deepEqual(late.lines(), [1, 2]);
    late.land(words('first', 0));
    assert.deepEqual(late.lines(), [0, 1, 2], 'an older page brings the first attempt\'s words');
});

test('a work continued twice is one work, though each attempt was tied to the first alone', (t) => {
    const kin = { second: ['first'] }, room = desk(t, { kin });  // as the census names it: the latest attempt by the first
    room.earlier.joined('second');
    room.page(words('third', 7), his(8));
    delete kin.second;
    kin.third = ['first'];
    room.earlier.joined('third');
    room.page(words('first', 1), words('second', 2));
    assert.deepEqual(room.lines(), [1, 2]);
});

test('a message he may have seen folds at rest, out of sight', (t) => {
    const room = desk(t);
    room.page(words('a', 1), words('b', 2), his(3));
    room.paint();
    room.seen.add(room.rows.get(1));
    room.land(words('a', 4));
    assert.deepEqual(room.lines(), [], 'the feed is not at rest yet');
    assert.equal(room.rest(), 1, 'it waits while he sees it');
    assert.deepEqual(room.lines(), []);
    room.seen.clear();
    assert.equal(room.rest(), 0);
    assert.deepEqual(room.lines(), [1]);
    // His own message is the other fact that can come last.
    room.page(words('b', 5), words('b', 6));
    room.paint();
    room.rest();
    assert.deepEqual(room.lines(), [1, 2], 'what stands under his last message is new to him');
    room.land(his(7));
    assert.equal(room.rest(), 0);
    assert.deepEqual(room.lines(), [1, 2, 5]);
});

test('a newest word heard again stays whole, and a message he opened stays open when he writes again', (t) => {
    const room = desk(t);
    room.page(words('a', 1), his(2));
    room.paint();
    room.earlier.landed(room.rows.get(1));  // the saved row of a live one
    room.rest();
    assert.deepEqual(room.lines(), []);
    room.page(words('b', 3), words('b', 4));
    room.paint();
    room.land(his(5));
    room.rest();
    assert.deepEqual(room.lines(), [3]);
    room.line(3).click();
    room.land(his(6));
    room.rest();
    assert.deepEqual(room.lines(), [], 'his press outranks the rule');
});

test('rows folded together ask for the room they take together', (t) => {
    const room = desk(t);
    room.page(words('a', 1), words('a', 2), words('a', 3));
    room.paint();
    room.land(his(4));
    room.asked.length = 0;
    room.rest();
    assert.deepEqual([room.asked, room.lines()], [[20, 40], [1, 2]]);
});

for (const [name, hold, free] of [
    ['its open menu', (room, row) => { row.dataset.rowMenuOpen = '1'; }, (room, row) => { delete row.dataset.rowMenuOpen; }],
    ['a finger on it', (room, row) => { row.dataset.rowSwipe = 'drag'; }, (room, row) => { delete row.dataset.rowSwipe; }],
    ['the keyboard in it', (room, row) => row.querySelector('.chat-message-reply').focus(), (room) => { room.doc.activeElement = room.doc.body; }],
    ['selected words', (room, row) => { room.doc.selection = { isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ intersectsNode: (node) => node === row,
        startContainer: row, endContainer: row, commonAncestorContainer: row }), containsNode: (node) => node === row, anchorNode: row, focusNode: row }; },
    (room) => { room.doc.selection = null; }],
    ['the reply he is writing to it', (room, row) => { room.answering = row; }, (room) => { room.answering = null; }],
    ['the words he left selected for another room', (room, row) => {
        room.doc.createRange = () => ({ collapsed: false, setStart() {}, setEnd() {}, intersectsNode: (node) => node === row });
        room.retained = [[row, 0, row, 1]];
    }, (room) => { room.retained = null; }],
]) test(`a message is held by ${name}`, (t) => {
    let room = null;
    room = desk(t, { answering: (row) => room?.answering === row, retained: () => room?.retained });
    room.page(words('a', 1), his(2));
    room.paint();
    hold(room, room.rows.get(1));
    room.land(words('a', 3));
    assert.equal(room.rest(), 1);
    room.earlier.back();
    assert.deepEqual(room.lines(), [], 'held, it stays whole at rest and on his return alike');
    free(room, room.rows.get(1));
    room.rest();
    assert.deepEqual(room.lines(), [1]);
});

test('a page nobody has seen is folded without asking the page what he holds; the message of his draft reply stays whole', (t) => {
    const room = desk(t, { answering: (row) => row.dataset.rowAddress === 'row:3' });
    let asked = 0;
    room.doc.getSelection = () => { asked += 1; return null; };  // a browser lays the page out to answer
    room.page(words('a', 1), words('a', 2), words('b', 3), words('b', 4), his(5));
    assert.deepEqual([room.lines(), asked], [[1], 0]);
    // Nor is it asked again, with every line an older page brings, about a message that waits for him to look away.
    const late = desk(t);
    late.page(words('a', 5), his(6));
    late.paint();
    late.seen.add(late.rows.get(5));
    late.land(words('a', 7));
    late.doc.getSelection = () => { asked += 1; return null; };
    late.page(words('b', 1), words('b', 2), words('b', 3));
    assert.deepEqual([late.lines(), asked], [[1, 2], 0]);
});

test('on his return to Main what waited is a line before he sees it', (t) => {
    const room = desk(t);
    room.page(words('a', 1), his(2));
    room.paint();
    room.seen.add(room.rows.get(1));
    room.land(words('a', 3));
    room.earlier.back();
    assert.deepEqual(room.lines(), [1], 'no rest and no look away: the room was not shown');
    assert.equal(room.rest(), 0);
});

test('a page let go takes back neither fact', (t) => {
    const room = desk(t);
    room.page(words('a', 5), words('b', 6), his(7));
    for (const at of [5, 6, 7]) { room.earlier.release(room.rows.get(at)); room.rows.get(at).remove(); }
    room.page(his(0), words('b', 1), words('a', 2), words('c', 3));
    assert.deepEqual(room.lines(), [1, 2], 'the older page finds its newer words and his newest message already known');
    // A row let go while it waited is asked about no more.
    const seen = desk(t);
    seen.page(words('a', 1), his(2));
    seen.paint();
    seen.seen.add(seen.rows.get(1));
    seen.land(words('a', 3));
    seen.earlier.release(seen.rows.get(1));
    seen.rows.get(1).remove();
    assert.equal(seen.rest(), 0);
});

test('the line says when, which Project or place, and the first words; the button is the same once open', (t) => {
    const room = desk(t);
    room.page(words('a', 1, { project: 'Film page', text: 'The page\n opens   in 0.9 s. ' + 'Its pictures load as they come. '.repeat(9) }),
        words('b', 2, { place: 'Telegram · Abstract Chat' }), words('c', 3), words('a', 4), words('b', 5), words('c', 6), his(7));
    const parts = (at) => ['time', 'name', 'words'].map((part) => room.line(at).querySelector(`.chat-earlier-${part}`).textContent);
    assert.deepEqual([1, 2, 3].map((at) => parts(at).slice(0, 2)), [['10:01', 'Film page'], ['10:02', 'Telegram · Abstract Chat'], ['10:03', 'Ouroboros']]);
    assert.deepEqual([1, 2, 3].map((at) => room.line(at).querySelector('.chat-earlier-dot').dataset.own), [undefined, '1', '1']);
    assert.match(parts(1)[2], /^The page opens in 0\.9 s\. Its pictures load as they come\. .*…$/);
    assert.ok(parts(1)[2].length <= 161);
    const line = room.line(1), row = room.rows.get(1);
    assert.deepEqual([line.tagName, line.type, line.getAttribute('aria-expanded'), line.getAttribute('aria-label')],
        ['BUTTON', 'button', 'false', `10:01, Film page. ${parts(1)[2]}`]);
    line.click();
    assert.deepEqual([room.lines(), line.getAttribute('aria-expanded'), room.line(1) === line, row.children[0] === line], [[2, 3], 'true', true, true]);
    line.click();
    assert.deepEqual([room.lines(), line.getAttribute('aria-expanded')], [[1, 2, 3], 'false']);
    row.querySelector('.msg-time').textContent = 'gestern, 10:01';
    speak({ language: 'ru', english: false, revision: 1, entries: {
        'code:chat.sender.ouroboros': { text: 'Уроборос', source: 'Ouroboros', provenance: 'generated' } } });
    try {
        room.earlier.retranslate();
        assert.deepEqual([parts(1)[0], parts(3)[1]], ['gestern, 10:01', 'Уроборос'], 'signed as its message is');
    } finally { speak({ language: 'en', english: true, revision: 2, entries: {} }); }
});

test('one stands open; a landing opens the message it comes to, and only a line', (t) => {
    const room = desk(t), { earlier } = room;
    room.page(words('a', 1), words('a', 2), words('a', 3), his(4));
    assert.equal(earlier.standing(), null);
    room.line(1).click();
    assert.equal(earlier.standing().row, room.rows.get(1));
    earlier.landed(room.rows.get(1));
    room.rest();
    assert.deepEqual(room.lines(), [2], 'its saved row heard again changes nothing of what he opened');
    earlier.surface(room.rows.get(2).querySelector('.message'));
    assert.deepEqual([room.lines(), earlier.standing().row], [[1], room.rows.get(2)], 'the row that holds the target opens, the other folds');
    earlier.surface(room.rows.get(3));
    earlier.surface(room.rows.get(4));
    earlier.surface(null);
    assert.deepEqual(room.lines(), [1], 'a whole message has nothing to open');
    earlier.standing().fold(null);
    assert.deepEqual([room.lines(), earlier.standing()], [[1, 2], null]);
    room.line(2).click();
    earlier.release(room.rows.get(2));
    assert.equal(earlier.standing(), null);
});

test('the message he answers is not folded by a press outside, and the keyboard follows a fold', (t) => {
    let answering = null;
    const room = desk(t, { answering: (row) => row === answering });
    room.page(words('a', 1), words('a', 2), his(3));
    const row = room.rows.get(1);
    room.line(1).click();
    answering = row;
    assert.equal(room.earlier.standing(), null);
    answering = null;
    row.querySelector('.chat-message-reply').focus();
    room.earlier.standing().fold(null);
    assert.equal(room.doc.activeElement, room.line(1), 'the words that held the keyboard are gone: their line has it');
    room.doc.activeElement = room.doc.body;
    room.line(1).click();
    room.earlier.standing().fold(null);
    assert.equal(room.doc.activeElement, room.doc.body, 'a fold elsewhere takes no focus');
});

test('opening a message ends the following of the newest; shut at the very end of the feed, it goes on', (t) => {
    const room = desk(t), { reading } = room;
    room.page(words('a', 1), words('a', 2), his(3));
    reading.stick = true;
    room.earlier.unfold(room.rows.get(1));  // Select text on a line opens it where it stands, as a press does
    assert.deepEqual([reading.stick, room.lines()], [false, []]);
    room.line(1).click();
    assert.equal(reading.stick, false, 'there is more below');
    room.line(1).click();
    reading.nearBottom = () => true;
    room.line(1).click();
    assert.equal(reading.stick, true);
});
