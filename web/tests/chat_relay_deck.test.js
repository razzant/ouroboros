// Notes between works (chat_relay_deck.js) over the DOM double: a relay row's bubble is dressed as a note card and
// keeps its row (address, history identity, actions); a run of notes is one stack with the latest card in front, up to
// two ledges behind it and the older cards tucked (never `hidden`: a quote jump still lands on them); the head is an
// address whose receiver and sender read by room; a blue mark names tucked cards with the owner's words; a row between
// notes splits the run and taking it out joins it again, still open; a note without the teller's line opens with its
// own words in the meta ink; the stack fans out and folds back on its capsules with the keyboard's focus following;
// a note opens as written. Motion and layout run in the browser lane.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createRelayDecks } from '../modules/chat_relay_deck.js';
import { createChatReplies } from '../modules/chat_reply.js';
import { installDomDouble } from './dom_double.js';

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
// The product's compact clock, read in UTC so the test does not depend on the machine's zone.
const clock = (iso) => {
    const d = new Date(iso);
    const hhmm = `${String(d.getUTCHours()).padStart(2, '0')}:${String(d.getUTCMinutes()).padStart(2, '0')}`;
    return { short: `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${hhmm}`, full: `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${d.getUTCFullYear()} at ${hhmm}` };
};

function fixture(options = {}) {
    const env = installDomDouble();
    const { el } = env;
    const feed = el('div', { className: 'chat-messages' });
    env.doc.body.append(feed);
    const decks = createRelayDecks({ feed, lookupProject: async () => null, formatTime: clock, ...options });
    let seq = 0;
    const note = (text, { summary = '', sender = { name: 'Main', chat_id: 1 }, quote = '', source = null, target = null, ts = '' } = {}) => {
        seq += 1;
        ts ||= `2026-10-21T23:${String(10 + seq).padStart(2, '0')}:00Z`;
        const bubble = el('div', { className: 'chat-bubble assistant',
            dataset: { systemType: 'relay_entry', ts: String(Date.parse(ts)), rowAddress: `row:${seq}@r#${seq}` } },
        el('div', { className: 'sender', text: 'Ouroboros' }),
        ...(quote ? [el('div', { className: 'chat-quote', dataset: { mode: 'relay' }, text: quote })] : []),
        el('div', { className: 'message', text }),
        el('div', { className: 'msg-time', text: '23:10' }),
        el('div', { className: 'chat-message-actions' }, el('button', { className: 'chat-message-reply' }), el('button', { className: 'chat-message-copy' })));
        const relay = { relay_id: `r${seq}`, text: quote, quotes: quote ? [{ text: quote }] : [],
            ...(summary ? { summary } : {}), ...(sender ? { sender } : {}), ...(source ? { source } : {}), ...(target ? { target } : {}) };
        decks.adopt(bubble, { text, ts, relay }, Boolean(quote));  // dressed before it lands, as decorate does
        feed.append(bubble);
        return bubble;
    };
    const row = (text) => {
        const bubble = el('div', { className: 'chat-bubble user', text });
        feed.append(bubble);
        return bubble;
    };
    const visible = (bubble) => bubble.dataset.deckTucked !== '1';
    const act = (bubble) => bubble.querySelector('.chat-relay-act');
    const more = (bubble) => bubble.querySelector('.chat-relay-more');
    const from = (bubble) => bubble.querySelector('.chat-relay-from');
    const to = (bubble) => bubble.querySelector('.chat-relay-to');
    const time = (bubble) => bubble.querySelector('.chat-relay-time');
    const mark = (bubble) => bubble.querySelector('.chat-relay-words-inside');
    const ledges = (bubble) => bubble.querySelectorAll('.chat-relay-ledge');
    return { env, feed, decks, note, row, visible, act, more, from, to, time, mark, ledges, close() { decks.destroy(); env.restore(); } };
}

test('a run of notes is one stack of the rows themselves: the latest in front, two ledges behind, the older tucked but never hidden', async () => {
    const f = fixture();
    try {
        const rows = Array.from({ length: 8 }, (_, i) => f.note(`raw${i}:glued-work-words`, { summary: `Line ${i} for the owner` }));
        await settle();
        const front = rows[7];
        assert.equal(f.feed.children.length, 8, 'no element is added to the feed: the rows are the cards');
        assert.ok(rows.every((bubble) => bubble.classList.contains('chat-relay-note') && bubble.hidden === false), 'every row stays a row, none hidden');
        assert.ok(rows.every((bubble, i) => bubble.dataset.rowAddress === `row:${i + 1}@r#${i + 1}`), 'addresses unchanged');
        assert.ok(rows.slice(0, 7).every((bubble) => bubble.dataset.deckTucked === '1'), 'the older notes are tucked');
        assert.equal(f.visible(front), true);
        assert.equal(front.dataset.deck, 'closed');
        assert.equal(front.dataset.deckEdges, '2', 'the front card draws two ledges behind it');
        const layers = front.children.slice(0, 3);
        assert.deepEqual(layers.map((n) => n.className), ['chat-relay-ledge', 'chat-relay-ledge', 'chat-relay-face'], 'the layers lie first, behind the content');
        assert.ok(layers.every((n) => n.getAttribute('aria-hidden') === 'true'), 'the layers are decoration');
        assert.deepEqual([...f.ledges(front)].map((n) => n.dataset.level), ['2', '1']);
        assert.equal(f.from(front).textContent, 'Main');
        assert.equal(f.to(front).textContent, 'this work', 'in a work\'s room the receiver is this work');
        assert.equal(front.querySelector('.chat-relay-arrow').getAttribute('aria-hidden'), 'true');
        assert.equal(front.querySelector('.chat-relay-gist').textContent, 'Line 7 for the owner');
        assert.equal(f.act(front).hidden, false);
        assert.equal(f.act(front).textContent, '8 notes');
        assert.equal(f.act(front).getAttribute('aria-label'), 'Show 8 notes');
        assert.equal(f.act(front).getAttribute('aria-expanded'), 'false');
        assert.ok(f.act(front).className.split(' ').includes('ui-hit-area') && f.act(front).className.includes('btn-sm'), 'a real capsule with a finger\'s target');
        assert.equal(front.dataset.raw, '0', 'the note as written waits for a press');
    } finally { f.close(); }
});

test('a single note is a card without ledges or a capsule; two notes draw one ledge', async () => {
    const f = fixture();
    try {
        const lone = f.note('alone', { summary: 'One line' });
        f.row('an answer');
        const first = f.note('first');
        const second = f.note('second');
        await settle();
        assert.equal(lone.dataset.deck, undefined);
        assert.equal(lone.dataset.deckEdges, undefined, 'no ledge behind a card on its own');
        assert.equal(f.act(lone).hidden, true, 'no capsule on a card on its own');
        assert.equal(f.time(lone).textContent, 'Oct 21, 23:11');
        assert.equal(first.dataset.deckTucked, '1');
        assert.equal(second.dataset.deckEdges, '1', 'two notes: one ledge behind the front card');
        assert.equal(f.act(second).textContent, '2 notes');
    } finally { f.close(); }
});

test('the closed stack\'s time is a range: a shared day said once, two days both', async () => {
    const f = fixture();
    try {
        const sameDay = [f.note('a', { ts: '2026-10-21T22:27:00Z' }), f.note('b', { ts: '2026-10-21T23:13:00Z' })];
        f.row('break');
        const twoDays = [f.note('c', { ts: '2026-10-19T22:27:00Z' }), f.note('d', { ts: '2026-10-20T02:13:00Z' })];
        await settle();
        assert.equal(f.time(sameDay[1]).textContent, 'Oct 21, 22:27–23:13');
        assert.equal(f.time(twoDays[1]).textContent, 'Oct 19, 22:27–Oct 20, 02:13');
        f.act(twoDays[1]).click();
        assert.equal(f.time(twoDays[1]).textContent, 'Oct 20, 02:13', 'open, each card says its own time');
        assert.equal(f.time(twoDays[0]).textContent, 'Oct 19, 22:27');
    } finally { f.close(); }
});

test('the owner\'s words join a deck, while any other row ends a run', async () => {
    const f = fixture();
    try {
        const first = f.note('first');
        const second = f.note('second');
        f.row('owner says something');
        const quoted = f.note('third, passing his words', { quote: 'please check the logs', summary: 'Asks the work to check the logs' });
        const fourth = f.note('fourth');
        await settle();
        assert.equal(first.dataset.deckTucked, '1');
        assert.equal(second.dataset.deckEdges, '1');
        assert.equal(quoted.dataset.deckTucked, '1', 'his words join the next note in a deck');
        const kids = quoted.children;
        const quoteAt = kids.indexOf(quoted.querySelector('.chat-quote'));
        assert.ok(quoteAt > kids.indexOf(quoted.querySelector('.chat-relay-card-head'))
            && quoteAt < kids.indexOf(quoted.querySelector('.chat-relay-excerpt')), 'his words between the head and the line');
        assert.equal(fourth.dataset.deck, 'closed');
        assert.equal(f.act(fourth).textContent, '2 notes');
        assert.equal(f.mark(fourth).textContent, 'Your words in 1 earlier note');
        assert.equal(fourth.children.indexOf(f.mark(fourth)), fourth.children.indexOf(fourth.querySelector('.chat-relay-excerpt')) + 1,
            'the blue mark follows the excerpt');
    } finally { f.close(); }
});

test('a later note comes to the front; a row landing between notes splits the run and taking it out joins it, still open', async () => {
    const f = fixture();
    try {
        const one = f.note('one');
        const two = f.note('two');
        await settle();
        const three = f.note('three');
        await settle();
        assert.equal(three.dataset.deckEdges, '2');
        assert.equal(two.dataset.deckTucked, '1', 'the previous front card joins the deck behind the new one');
        assert.equal(f.act(three).textContent, '3 notes');
        const between = f.env.el('div', { className: 'chat-bubble user', text: 'between' });
        f.feed.insertBefore(between, two);
        f.decks.schedule();
        await settle();
        assert.equal(one.dataset.deck, undefined, 'one note before the row is a card on its own');
        assert.equal(f.visible(one), true);
        assert.equal(two.dataset.deckTucked, '1');
        assert.equal(three.dataset.deckEdges, '1');
        f.act(three).click();
        assert.equal(three.dataset.deck, 'open');
        between.remove();
        f.decks.schedule();
        await settle();
        assert.ok([one, two, three].every((bubble) => bubble.dataset.deck === 'open'), 'the joined deck stays open');
        assert.equal(one.dataset.deckFirst, '1', 'Show less moves to the new first card');
        assert.equal(f.act(one).textContent, 'Show less');
        assert.equal(f.act(two).hidden, true);
        assert.equal(f.act(three).hidden, true, 'the front card of an open column carries no control');
    } finally { f.close(); }
});

test('an ordinary reconcile rewrites nothing, and focus follows the deck\'s one control only when it had it', async () => {
    const f = fixture();
    try {
        const rows = [f.note('a'), f.note('b'), f.note('c')];
        await settle();
        const capsule = f.act(rows[2]);
        const head = rows[2].querySelector('.chat-relay-card-head');
        f.decks.schedule();
        await settle();
        assert.equal(f.act(rows[2]), capsule, 'an unchanged deck keeps its nodes');
        assert.equal(rows[2].querySelector('.chat-relay-card-head'), head);
        // A pointer opens the stack: nothing takes the focus.
        rows[2].click();
        assert.equal(rows[2].dataset.deck, 'open');
        assert.equal(f.env.doc.activeElement, f.env.doc.body, 'a press on the face moves no focus');
        f.act(rows[0]).click();
        assert.equal(rows[2].dataset.deck, 'closed');
        assert.equal(f.env.doc.activeElement, f.env.doc.body);
        // The keyboard opens it: focus moves to Show less on the first card, and back to the capsule on folding.
        capsule.focus();
        capsule.click();
        assert.equal(f.env.doc.activeElement, f.act(rows[0]), 'the opener had focus: Show less takes it');
        assert.equal(f.act(rows[0]).getAttribute('aria-expanded'), 'true');
        assert.equal(f.act(rows[0]).getAttribute('aria-label'), null, 'Show less says what it does');
        f.act(rows[0]).click();
        assert.equal(f.env.doc.activeElement, capsule, 'folded, the capsule has the focus again');
        assert.equal(capsule.getAttribute('aria-expanded'), 'false');
        // An older note becoming the first card of an open column takes the focused Show less with it.
        capsule.focus();
        capsule.click();
        const older = f.note('older');
        f.feed.insertBefore(older, rows[0]);
        f.decks.schedule();
        await settle();
        assert.equal(older.dataset.deckFirst, '1');
        assert.equal(f.act(rows[0]).hidden, true);
        assert.equal(f.env.doc.activeElement, f.act(older), 'Show less kept the focus on its new card');
    } finally { f.close(); }
});

test('a note read on its own opens the deck it joins, so the passage stays; Show less keeps a deck shut', async () => {
    const f = fixture();
    try {
        const first = f.note('a long note being read');
        await settle();
        f.more(first).click();
        assert.equal(first.dataset.raw, '1');
        const second = f.note('a second note arrives');
        await settle();
        assert.equal(first.dataset.deck, 'open', 'the deck it joins opens');
        assert.equal(f.visible(first), true, 'the note being read stays on screen');
        f.act(first).click();
        assert.equal(first.dataset.deckTucked, '1');
        f.note('a third note');
        await settle();
        assert.equal(second.dataset.deck, 'closed', 'after Show less a new note keeps the deck shut');
        assert.equal(first.dataset.raw, '1', 'its own open text stays open behind the front card');
    } finally { f.close(); }
});

test('a note without the teller\'s line opens with its own words, in the meta ink; a summary leads otherwise', async () => {
    const f = fixture();
    try {
        const raw = f.note('a0e1:research-done,no-safe-restore');
        f.row('break');
        const summarized = f.note('a0e1:research-done', { summary: 'Research is done; no safe fix yet' });
        await settle();
        assert.equal(raw.querySelector('.chat-relay-gist').dataset.raw, '1');
        assert.equal(raw.querySelector('.chat-relay-gist').textContent, 'a0e1:research-done,no-safe-restore');
        assert.equal(summarized.querySelector('.chat-relay-gist').dataset.raw, undefined, 'the teller\'s line reads in the voice\'s ink');
        assert.equal(summarized.querySelector('.chat-relay-gist').textContent, 'Research is done; no safe fix yet');
    } finally { f.close(); }
});

test('a note leads with all its words, edges trimmed, collapsed, open and folded; a summary leads instead', async () => {
    const f = fixture();
    try {
        // A short first paragraph, then the part that matters: the gist holds every word; fitText alone cuts it.
        const text = '\n  Swept the stale ports.\n\nThe tail that matters: the Slack token expires on Friday.  \n';
        const raw = f.note(text);
        f.row('break');
        const summarized = f.note(text, { summary: 'Ports swept; one token to renew' });
        // A row without its text reads the bubble's own message; with neither, the line is empty, never `undefined`.
        const bare = (message) => {
            f.row('break');
            const bubble = f.env.el('div', { className: 'chat-bubble assistant' },
                ...(message === null ? [] : [f.env.el('div', { className: 'message', text: message })]));
            const relay = { relay_id: `bare-${message}`, quotes: [] };
            f.decks.adopt(bubble, { ts: '2026-10-21T23:50:00Z', relay }, false);
            f.feed.append(bubble);
            return bubble;
        };
        const fromMessage = bare('  As the room rendered it.  '), empty = bare(null);
        await settle();
        const gist = (bubble) => bubble.querySelector('.chat-relay-gist').textContent;
        for (const step of ['collapsed', 'open', 'folded']) {
            if (step !== 'collapsed') [raw, summarized].forEach((bubble) => f.more(bubble).click());
            assert.equal(raw.dataset.raw, step === 'open' ? '1' : '0', step);
            assert.equal(gist(raw), text.trim(), `${step}: every paragraph, the tail included; only the edges trimmed`);
            assert.equal(gist(summarized), 'Ports swept; one token to renew', `${step}: the summary leads`);
        }
        assert.equal(gist(fromMessage), 'As the room rendered it.');
        assert.equal(gist(empty), '');
    } finally { f.close(); }
});

test('the sender reads by room: Main from a work\'s room, Another Main work inside Main, an unrecorded room never invented', async () => {
    const f = fixture();
    try {
        const main = f.note('from main', { sender: null, source: { chat_id: 1, label: 'Main' } });
        f.row('break');
        const unknown = f.note('from a project', { sender: null, source: { chat_id: 52601710, label: 'Main' } });
        f.row('break');
        const named = f.note('named', { sender: { name: 'Claudexor 478', chat_id: 52601710 } });
        f.row('break');
        const old = f.note('old', { sender: { task_id: 'missing-task' }, source: { chat_id: 42 } });
        await settle();
        assert.equal(f.from(main).textContent, 'Main');
        assert.equal(main.dataset.kind, 'main');
        assert.equal(f.from(unknown).textContent, 'Another work', 'never an invented room');
        assert.equal(unknown.dataset.kind, 'project');
        assert.equal(f.from(named).textContent, 'Claudexor 478');
        assert.equal(named.dataset.kind, 'project');
        assert.equal(f.from(old).textContent, 'Another work');
    } finally { f.close(); }
    const m = fixture({ chatId: 1 });
    try {
        const fromMain = m.note('a Main work writes to Main', { sender: { name: 'Main', chat_id: 1 } });
        m.row('break');
        const fromProject = m.note('a Project writes to Main', { sender: { name: 'Claudexor 478', chat_id: 52601710 } });
        await settle();
        assert.equal(m.from(fromMain).textContent, 'Another Main work', 'in Main a Main sender is another Main work, never Main → Main');
        assert.equal(m.from(fromProject).textContent, 'Claudexor 478');
    } finally { m.close(); }
});

test('in Main the receiver is the work the host stamped, or the count of works a closed stack addresses; elsewhere this work', async () => {
    const m = fixture({ chatId: 1 });
    try {
        const stamped = m.note('to one work', { target: { task_id: '9c3c', title: 'Возобновление задач и контроль кэша' } });
        m.row('break');
        const old = m.note('saved before the stamp');
        m.row('break');
        const run = [
            m.note('first', { target: { task_id: 'aaaa', title: 'Work A' } }),
            m.note('second', { target: { task_id: 'bbbb', title: 'Work B' } }),
            m.note('third', { target: { task_id: 'aaaa', title: 'Work A' } }),
        ];
        await settle();
        assert.equal(m.to(stamped).textContent, 'Возобновление задач и контроль кэша');
        assert.equal(m.to(old).textContent, 'this work', 'an old row without the stamp still reads');
        assert.equal(m.to(run[2]).textContent, '2 works', 'a closed stack naming two works says so');
        assert.notEqual(m.to(run[2]).textContent, 'Work A', 'never the front card\'s work as the stack\'s');
        m.act(run[2]).click();
        assert.deepEqual(run.map((b) => m.to(b).textContent), ['Work A', 'Work B', 'Work A'], 'open, each card names its own work');
        m.act(run[0]).click();
        m.row('break');
        const mixed = [m.note('unstamped'), m.note('stamped', { target: { task_id: 'cccc', title: 'Work C' } })];
        m.row('break');
        const shared = [m.note('one', { target: { task_id: 'dddd', title: 'Work D' } }), m.note('two', { target: { task_id: 'dddd', title: 'Work D' } })];
        await settle();
        assert.equal(m.to(mixed[1]).textContent, 'this work', 'a stack with a note of unknown receiver names no common work');
        assert.equal(m.to(shared[1]).textContent, 'Work D', 'every note names one work: the stack says it');
        m.act(mixed[1]).click();
        assert.deepEqual(mixed.map((b) => m.to(b).textContent), ['this work', 'Work C']);
    } finally { m.close(); }
    const p = fixture({ chatId: 42 });
    try {
        const note = p.note('to this work', { target: { task_id: '9c3c', title: 'A work title' } });
        await settle();
        assert.equal(p.to(note).textContent, 'this work', 'a work\'s room reads this work whatever the stamp says');
    } finally { p.close(); }
});

test('a closed stack written by several rooms says how many more; open, each card says its own', async () => {
    const f = fixture();
    try {
        const run = [
            f.note('from a project', { sender: { name: 'Claudexor 478', chat_id: 52601710 } }),
            f.note('from another project', { sender: { name: 'Community 2237', chat_id: 110770558 } }),
            f.note('from Main', { sender: { name: 'Main', chat_id: 1 } }),
        ];
        await settle();
        const rooms = (b) => b.querySelector('.chat-relay-rooms');
        assert.equal(rooms(run[2]).hidden, false);
        assert.equal(rooms(run[2]).textContent, 'and 2 more rooms');
        f.act(run[2]).click();
        assert.ok(run.every((b) => rooms(b).hidden), 'open, the cards speak for themselves');
        f.act(run[0]).click();
        f.note('from Main again', { sender: { name: 'Main', chat_id: 1 } });
        f.feed.removeChild(run[1]);
        f.decks.schedule();
        await settle();
        const front = f.feed.children[f.feed.children.length - 1];
        assert.equal(rooms(front).textContent, 'and 1 more room');
    } finally { f.close(); }
});

test('the capsule fans the deck out; more opens the note with the row\'s actions; Show less folds it', async () => {
    const f = fixture();
    try {
        const rows = [f.note('w1'), f.note('w2:as-written'), f.note('w3')];
        await settle();
        f.act(rows[2]).click();
        assert.ok(rows.every((bubble) => bubble.dataset.deck === 'open' && f.visible(bubble)), 'every card stands');
        assert.equal(rows[0].dataset.deckFirst, '1');
        assert.equal(f.act(rows[0]).textContent, 'Show less');
        assert.equal(rows[2].dataset.deckEdges, undefined, 'open, no ledges');
        assert.equal(f.act(rows[2]).hidden, true);
        const middle = rows[1];
        assert.equal(f.more(middle).textContent, 'more');
        assert.match(f.more(middle).getAttribute('aria-controls'), /^chat-relay-text-\d+-gist chat-relay-text-\d+$/);
        f.more(middle).click();
        assert.equal(middle.dataset.raw, '1', 'the note as written and its Reply and Copy show');
        assert.equal(f.more(middle).textContent, 'less');
        assert.equal(f.more(middle).getAttribute('aria-expanded'), 'true');
        f.more(middle).click();
        assert.equal(middle.dataset.raw, '0');
        f.act(rows[0]).click();
        assert.ok(rows.slice(0, 2).every((bubble) => bubble.dataset.deckTucked === '1'));
        assert.equal(f.act(rows[2]).textContent, '3 notes');
        assert.equal(f.act(rows[0]).hidden, true, 'folded, the first card\'s control goes');
    } finally { f.close(); }
});

test('a press on the front card fans the stack, except on its quote, a control or a selection', async () => {
    const f = fixture();
    try {
        const rows = [f.note('one'), f.note('two', { quote: 'his words' })];
        await settle();
        f.env.doc.selection = 'his';
        rows[1].click();
        assert.equal(rows[1].dataset.deck, 'closed', 'a selection is being made, not a press');
        f.env.doc.selection = null;
        rows[1].querySelector('.chat-quote').emit('click', { target: rows[1].querySelector('.chat-quote') });
        assert.equal(rows[1].dataset.deck, 'closed', 'the quote is its own control');
        f.more(rows[1]).click();
        assert.equal(rows[1].dataset.deck, 'closed', 'more opens only this card');
        assert.equal(rows[1].dataset.raw, '1');
        rows[1].click();
        assert.equal(rows[1].dataset.deck, 'open');
    } finally { f.close(); }
});

test('a quote\'s jump to a tucked note opens its deck at once; a visible note or any other row stays as it is', async () => {
    const f = fixture();
    try {
        const first = f.note('one');
        const second = f.note('two');
        const owner = f.row('mine');
        await settle();
        assert.equal(f.decks.surface(second), null, 'the front card is already visible');
        assert.equal(f.decks.surface(first), first);
        assert.equal(first.dataset.deck, 'open');
        assert.equal(f.visible(first), true);
        assert.equal(f.decks.surface(owner), null);
    } finally { f.close(); }
});

test('a relay row the room decorates is dressed as a note in its room; a bubble without the relay type stays a bubble', async () => {
    const env = installDomDouble();
    const feed = env.el('div', { className: 'chat-messages' });
    const input = env.el('textarea', { attrs: { id: 'chat-input' } });
    env.doc.body.append(feed, env.el('div', { className: 'chat-text-row' }, input));
    const replies = createChatReplies({ chatId: 1, feed, input, reading: () => ({ cancel() {}, scroll() {}, remember() {}, stick: true }) });
    try {
        const make = (dataset) => env.el('div', { className: 'chat-bubble assistant', dataset },
            env.el('div', { className: 'sender', text: 'Ouroboros' }), env.el('div', { className: 'message', text: 'words' }));
        const relayRow = make({ systemType: 'relay_entry' });
        const plain = make({});
        const relay = { relay_id: 'r', text: '', quotes: [], summary: 'Tells the work what to check',
            sender: { name: 'Main', chat_id: 1 }, target: { task_id: 't1', title: 'Receiving work' } };
        replies.decorate(relayRow, { row_address: 'row:1@a#1', role: 'assistant', text: 'words', relay });
        replies.decorate(plain, { row_address: 'row:2@a#2', role: 'assistant', text: 'words', relay });
        const selected = make({ systemType: 'relay_entry' });
        const selection = { text: 'Order tea', input_source: 'owner_press', form: true,
            card_id: 'card_tea', submitted_values: { size: 'large' }, entered_fields: [],
            source: { chat_id: 1, label: 'Main', address: 'row:1@tea#1' } };
        replies.decorate(selected, { role: 'assistant', text: 'One order',
            relay: { relay_id: 'r-tea', ...selection, quotes: [selection] } });
        feed.append(relayRow, plain, selected);
        await settle();
        assert.equal(selected.querySelector('.chat-quote').dataset.relayAct, '1', 'the selection draws a panel without owner words');
        assert.equal(selected.querySelector('.chat-relay-from').textContent, 'Another work', 'the quoted form’s room is not the sender');
        assert.equal(relayRow.classList.contains('chat-relay-note'), true);
        assert.equal(relayRow.querySelector('.chat-relay-gist').textContent, 'Tells the work what to check');
        assert.equal(relayRow.querySelector('.chat-relay-from').textContent, 'Another Main work', 'the room (Main) reached the deck');
        assert.equal(relayRow.querySelector('.chat-relay-to').textContent, 'Receiving work');
        assert.equal(relayRow.querySelector('.chat-message-reply') !== null, true, 'the row keeps its own Reply');
        assert.equal(plain.classList.contains('chat-relay-note'), false, 'only a relay row becomes a note');
    } finally { replies.destroy(); env.restore(); }
});

test('the blue mark counts tucked cards with the owner\'s words, never the front card, and follows arrivals and splits', async () => {
    const f = fixture();
    try {
        const one = f.note('first', { quote: 'one' });
        const two = f.note('second', { quote: 'two' });
        const plain = f.note('third, no words');
        const front = f.note('latest', { quote: 'front words' });
        await settle();
        assert.equal(f.mark(front).textContent, 'Your words in 2 earlier notes', 'the front\'s own quote and the wordless card do not count');
        f.more(front).click();
        assert.equal(front.dataset.deck, 'closed', 'more opens only this card, not the deck');
        assert.equal(front.dataset.raw, '1');
        f.act(front).click();
        assert.equal(f.mark(front), null, 'open, the quotes show themselves');
        f.act(one).click();
        const latest = f.note('new arrival');
        await settle();
        assert.equal(f.mark(latest).textContent, 'Your words in 3 earlier notes');
        const boundary = f.row('boundary');
        f.feed.insertBefore(boundary, two);
        f.decks.schedule();
        await settle();
        assert.equal(f.mark(latest).textContent, 'Your words in 2 earlier notes');
        assert.equal(one.dataset.deck, undefined);
        assert.equal(plain.dataset.deckTucked, '1');
    } finally { f.close(); }
});

test('hidden rows and typing are transparent, and a quoted tucked row is surfaced by a jump', async () => {
    const f = fixture();
    try {
        const quoted = f.note('first', { quote: 'owner words' });
        f.row('hidden').hidden = true;
        f.feed.append(f.env.el('div', { className: 'typing-bubble' }));
        const front = f.note('second', { sender: { name: 'Another work', chat_id: 42 } });
        await settle();
        assert.equal(quoted.dataset.deckTucked, '1');
        assert.equal(front.dataset.deckEdges, '1');
        assert.equal(f.decks.surface(quoted), quoted);
        assert.equal(quoted.dataset.deckTucked, undefined);
    } finally { f.close(); }
});

test('known sender rooms use the Project reference, unknown rooms remain plain and lookups are shared', async () => {
    const lookups = [];
    const project = { id: 'sender', chat_id: 42, name: 'Sender room' };
    const f = fixture({ lookupProject: async id => { lookups.push(id); return id === 42 ? project : null; } });
    try {
        const known = f.note('known', { sender: { name: 'Saved name', chat_id: 42 } });
        f.note('same room', { sender: { name: 'Saved name', chat_id: 42 } });
        const absent = f.note('absent', { sender: { name: 'Gone room', chat_id: 99 } });
        const old = f.note('old', { sender: { task_id: 'missing-task' }, source: { chat_id: 42 } });
        await settle();
        const reference = known.querySelector('[data-intent="open-project"]');
        assert.equal(reference.getAttribute('aria-label'), 'Open project Sender room');
        assert.equal(reference.querySelector('.chat-live-project-name').textContent, 'Sender room');
        assert.equal(known.querySelector('.chat-relay-card-head').children[0], reference, 'the reference stands where the name stood');
        assert.equal(f.from(absent).textContent, 'Gone room');
        assert.equal(absent.querySelector('[data-intent="open-project"]'), null);
        assert.equal(f.from(old).textContent, 'Another work');
        assert.deepEqual(lookups, [42, 99], 'a quote source is never used as the sender destination');
    } finally { f.close(); }
});

test('a fanned column at the bottom of a room asks the room to place its first card under the header, and folding returns', async () => {
    const calls = [];
    const position = { stick: true };
    const f = fixture({ reading: () => position, clearance: () => 60, place: (node, opts = {}) => calls.push([node, Boolean(opts.follow)]) });
    try {
        f.feed.getBoundingClientRect = () => ({ top: 100, bottom: 700, height: 600 });
        const rows = [f.note('a'), f.note('b'), f.note('c')];
        await settle();
        // The column does not fit: its first card would stand above the band.
        rows[0].rect = { top: -400, bottom: -100, height: 300 };
        rows[1].rect = { top: -90, bottom: 210, height: 300 };
        rows[2].rect = { top: 220, bottom: 680, height: 460 };
        f.act(rows[2]).click();
        assert.deepEqual(calls, [[rows[0], false]], 'the room places the first card; the deck never scrolls itself');
        f.act(rows[0]).click();
        assert.deepEqual(calls.at(-1), [rows[2], true], 'folded, the reader who was following is returned to the newest message');
        // A reader in history: folding brings the front card back only when it left the band.
        calls.length = 0;
        position.stick = false;
        f.act(rows[2]).click();
        rows[2].rect = { top: 900, bottom: 1360, height: 460 };
        f.act(rows[0]).click();
        assert.deepEqual(calls, [[rows[0], false], [rows[2], false]]);
        // A column that fits asks for nothing.
        calls.length = 0;
        rows[0].rect = { top: 200, bottom: 300, height: 100 };
        rows[1].rect = { top: 300, bottom: 400, height: 100 };
        rows[2].rect = { top: 400, bottom: 500, height: 100 };
        f.act(rows[2]).click();
        f.act(rows[0]).click();
        assert.deepEqual(calls, []);
    } finally { f.close(); }
});

test('whether a fanned column fits is judged in the band a reader sees, not under the composer', async () => {
    const calls = [];
    let composerTop = 700;  // first no composer over the feed, then one over its last 100 px
    const f = fixture({ reading: () => ({ stick: true }), clearance: () => 60, band: () => ({ top: 100, bottom: composerTop }),
        place: (node, opts = {}) => calls.push([node, Boolean(opts.follow)]) });
    try {
        f.feed.getBoundingClientRect = () => ({ top: 100, bottom: 700, height: 600 });
        const rows = [f.note('a'), f.note('b'), f.note('c')];
        await settle();
        // A reader at the newest end: the front card ends at the composer's top, the column's first card is under the header.
        rows[0].rect = { top: 100, bottom: 250, height: 150 };
        rows[1].rect = { top: 250, bottom: 400, height: 150 };
        rows[2].rect = { top: 400, bottom: 600, height: 200 };
        f.act(rows[2]).click();
        assert.equal(calls.length, 0, 'a column that fits what the reader sees asks for nothing');
        f.act(rows[0]).click();
        composerTop = 600;
        f.act(rows[2]).click();
        assert.equal(calls.length, 1, 'with the composer over the feed the same column does not fit: its first card is placed');
        assert.ok(calls[0][0] === rows[0] && calls[0][1] === false);
    } finally { f.close(); }
});

test('a note arriving while the column is open becomes its front, and folding returns the follower to it', async () => {
    const calls = [];
    const position = { stick: true };
    const f = fixture({ reading: () => position, clearance: () => 60, place: (node, opts = {}) => calls.push([node, Boolean(opts.follow)]) });
    try {
        f.feed.getBoundingClientRect = () => ({ top: 100, bottom: 700, height: 600 });
        const rows = [f.note('a'), f.note('b'), f.note('c')];
        await settle();
        rows[0].rect = { top: -400, bottom: -100, height: 300 };
        rows[1].rect = { top: -90, bottom: 210, height: 300 };
        rows[2].rect = { top: 220, bottom: 680, height: 460 };
        f.act(rows[2]).click();
        const late = f.note('d');
        await settle();
        assert.equal(late.dataset.deck, 'open', 'the arrival joins the open column');
        f.act(rows[0]).click();
        const who = calls.map(([node, follow]) => [rows.indexOf(node) >= 0 ? `row ${rows.indexOf(node)}` : node === late ? 'late' : '?', follow]);
        assert.deepEqual(who, [['row 0', false], ['late', true]], 'the follow intent outlives the arrival');
    } finally { f.close(); }
});

test('disposing a room aborts a pending sender lookup and prevents a late DOM write', async () => {
    let resolve, signal;
    const f = fixture({ lookupProject: (_id, pending) => { signal = pending; return new Promise(done => { resolve = done; }); } });
    try {
        const note = f.note('pending', { sender: { name: 'Known name', chat_id: 42 } });
        await settle();
        f.decks.destroy();
        assert.equal(signal.aborted, true);
        resolve({ id: 'known', chat_id: 42, name: 'Resolved room' });
        await settle();
        assert.equal(note.querySelector('[data-intent="open-project"]'), null);
    } finally { f.close(); }
});


test('Main stacks clean completed background work cards beside relay notes as "{n} updates", preserves blue owner-words mark, respects open Details and surfaces nested lines', async () => {
    let older = true;
    const f = fixture({ chatId: 1, hasOlderHistory: () => older });
    const { el } = f.env;
    const bgCard = (id, title, { expanded = false } = {}) => {
        const card = el('div', { className: 'chat-live-card',
            dataset: { taskId: id, finished: '1', bgFoldable: '1', expanded: expanded ? '1' : '0' } },
        el('div', { className: 'chat-live-summary-button' },
            el('div', { className: 'chat-live-summary' },
                el('span', { className: 'chat-live-phase done', text: 'Done' }),
                el('span', { className: 'chat-live-title', text: title }),
                el('div', { className: 'chat-live-doors' }, el('button', { className: 'chat-live-summary-side', text: 'Details' })))),
        el('div', { className: 'chat-live-foot' },
            el('div', { className: 'chat-live-meta', text: 'meta' }),
            el('div', { className: 'chat-live-foot-end' })),
        el('div', { className: 'chat-live-timeline' },
            el('div', { className: 'chat-live-line', dataset: { rowAddress: `row:${id}@t#1` }, text: 'nested line' })));
        f.feed.append(card);
        f.decks.schedule();
        return card;
    };
    // In Main the group heading replaces `Show less` inside the first card.
    const headOf = (member) => {
        for (let at = member; at; at = at.previousElementSibling) {
            const head = at.querySelector?.(':scope > .chat-deck-head');
            if (head) return head;
        }
        return null;
    };
    try {
        // Real SPA always prepends a visible .chat-load-older pager when older history exists!
        const pager = el('div', { className: 'chat-load-older' }, el('button', { text: 'Load more history' }));
        f.feed.append(pager);

        const r1 = f.note('relay body', { summary: 'Quoted note', quote: 'owner words here' });
        const c1 = bgCard('bg-1', 'Telegram chat reply');
        const c2 = bgCard('bg-2', 'Quiet morning wake');
        await settle();

        assert.equal(r1.dataset.deckTucked, '1');
        assert.equal(c1.dataset.deckTucked, '1');
        assert.equal(c2.dataset.deck, 'closed');
        assert.equal(c2.dataset.deckEdges, '2');
        assert.equal(f.act(c2).textContent, '3+ updates', 'topmost background stack shows + past visible .chat-load-older');
        assert.equal(f.act(c2).getAttribute('aria-label'), 'Show at least 3 updates');
        assert.equal(f.mark(c2)?.textContent, 'Your words in 1 earlier note', 'blue mark surfaces on closed .chat-live-card front');

        f.act(c2).click();
        const edgeHead = headOf(c2);
        assert.equal(edgeHead.querySelector('.chat-deck-head-count').textContent, '3+ updates');
        edgeHead.focus();
        const olderRow = f.note('older page joins this group', { summary: 'First note' });
        f.feed.insertBefore(olderRow, r1);
        // Model browsers that reset activeElement on a focus-bearing DOM move.
        const prepend = olderRow.prepend.bind(olderRow);
        olderRow.prepend = (...nodes) => {
            if (nodes.includes(edgeHead)) globalThis.document.activeElement = globalThis.document.body;
            prepend(...nodes);
        };
        await settle();
        assert.equal(edgeHead.parentElement, olderRow);
        assert.equal(globalThis.document.activeElement, edgeHead);
        assert.equal(edgeHead.querySelector('.chat-deck-head-count').textContent, '4+ updates');
        olderRow.remove();
        f.decks.schedule();
        await settle();
        edgeHead.click();

        // Putting an anchor message above removes the top-edge + marker.
        const anchor = el('div', { className: 'chat-bubble user', text: 'Hello' });
        f.feed.insertBefore(anchor, r1);
        f.decks.schedule();
        await settle();
        assert.equal(f.act(c2).textContent, '3 updates');
        assert.equal(f.act(c2).getAttribute('aria-label'), 'Show 3 updates');

        // Surfacing a nested line inside a tucked background card opens the whole deck in place.
        const nested = c1.querySelector('.chat-live-line');
        assert.equal(f.decks.surface(nested), nested);
        assert.equal(c1.dataset.deck, 'open');
        assert.equal(c1.dataset.deckTucked, undefined);
        assert.equal(f.act(r1).hidden, true, 'no Show less in Main: the group\'s head folds it');
        assert.equal(headOf(c2)?.querySelector('.chat-deck-head-count')?.textContent, '3 updates');
        assert.equal(headOf(c2).getAttribute('aria-expanded'), 'true');
        assert.equal(headOf(c2).parentElement, r1, 'the head lies in the group\'s first card, not as a row of the feed');
        assert.ok(![...f.feed.children].some((row) => row.classList.contains('chat-deck-head')));

        // Doors vs. Containers: clicking an open card body does not toggle the deck.
        c2.emit('click', { target: c2.querySelector('.chat-live-title') });
        assert.equal(c2.dataset.deck, 'open');

        // Folding via the group's head works; reader protection holds on BOTH a singleton AND a closed stack's visible front card!
        headOf(r1).click();
        assert.equal(c2.dataset.deck, 'closed');
        c2.dataset.expanded = '1';
        const c3 = bgCard('bg-3', 'New arrival while front card Details are open');
        await settle();
        assert.equal(c2.dataset.deck, 'open', 'busy front card in closed stack must not be tucked when a new card arrives');
        assert.equal(c2.dataset.deckTucked, undefined);
        assert.equal(c3.dataset.deck, 'open');
        // The head still folds it cleanly.
        headOf(r1).click();
        assert.equal(c3.dataset.deck, 'closed');
        assert.equal(c2.dataset.deckTucked, '1');

        // Open desktop row menu on a closed stack's front card also prevents auto-tucking on arrival.
        c3.dataset.rowMenuOpen = '1';
        const c4 = bgCard('bg-4', 'Arrival during open row menu');
        await settle();
        assert.equal(c3.dataset.deck, 'open');
        assert.equal(c4.dataset.deck, 'open');
        delete c3.dataset.rowMenuOpen;
        headOf(r1).click();

        // Singleton with open Details joining a second card opens immediately.
        f.row('break');
        const reading = bgCard('bg-open', 'Reading details', { expanded: true });
        await settle();
        assert.equal(reading.dataset.deck, undefined, 'singleton has no deck chrome');
        const joined = bgCard('bg-next', 'Next wake');
        await settle();
        assert.equal(joined.dataset.deck, 'open', 'open Details keeps joined deck open instead of tucking under the reader');

        // Mixed stack ending in a relay note preserves extraRooms across its relay notes AND protects
        // the exposed relay front while actively read (more/raw, row menu, focus, or selection).
        f.row('break2');
        const bgMix = bgCard('bg-mix', 'Mixed bg');
        f.note('from room A', { sender: { name: 'Alpha', chat_id: 10 }, summary: 'Alpha note' });
        const frontNote = f.note('from room B', { sender: { name: 'Beta', chat_id: 20 }, summary: 'Beta note' });
        await settle();
        assert.equal(f.act(frontNote).textContent, '3 updates');
        assert.equal(frontNote.querySelector('.chat-relay-rooms')?.hidden, false);
        assert.equal(frontNote.querySelector('.chat-relay-rooms')?.textContent, 'and 1 more room');

        // 1. Open full text (more) on exposed relay front -> arriving bg card opens deck instead of tucking it.
        f.more(frontNote).click();
        assert.equal(frontNote.dataset.raw, '1');
        const join1 = bgCard('bg-mix-join-1', 'Arrival while relay raw is open');
        await settle();
        assert.equal(frontNote.dataset.deck, 'open');
        assert.equal(frontNote.dataset.deckTucked, undefined);
        assert.equal(join1.dataset.deck, 'open');
        // Explicit Show less closes cleanly.
        headOf(bgMix).click();
        assert.equal(join1.dataset.deck, 'closed');

        // 2. Open row menu on exposed relay front -> arriving bg card opens deck instead of tucking it.
        f.row('break3');
        bgCard('bg-mix-2', 'Mixed bg 2');
        const menuNote = f.note('menu note', { sender: { name: 'Gamma', chat_id: 30 }, summary: 'Gamma note' });
        await settle();
        assert.equal(menuNote.dataset.deck, 'closed');
        menuNote.dataset.rowMenuOpen = '1';
        bgCard('bg-mix-2-join', 'Arrival while relay row menu is open');
        await settle();
        assert.equal(menuNote.dataset.deck, 'open');
        assert.equal(menuNote.dataset.deckTucked, undefined);
        delete menuNote.dataset.rowMenuOpen;
        headOf(f.feed.querySelector('[data-task-id="bg-mix-2"]')).click();

        // 3. Keyboard focus on exposed relay front's More button -> arriving bg card opens deck instead of tucking it.
        f.row('break4');
        bgCard('bg-mix-3', 'Mixed bg 3');
        const focusNote = f.note('focus note', { sender: { name: 'Delta', chat_id: 40 }, summary: 'Delta note' });
        await settle();
        assert.equal(focusNote.dataset.deck, 'closed');
        f.more(focusNote).focus();
        bgCard('bg-mix-3-join', 'Arrival while relay More has focus');
        await settle();
        assert.equal(focusNote.dataset.deck, 'open');
        assert.equal(focusNote.dataset.deckTucked, undefined);

        // 4. Cross-row selection starting outside the exposed card and ending inside it (focusNode inside)
        //    AND selection spanning across the whole card (intersectsNode) both prevent auto-tucking!
        const prevOwner = f.row('owner-before-sel');
        const selCard = bgCard('bg-sel-1', 'Card with cross-row selection');
        await settle();
        const origSel = globalThis.document.getSelection;
        globalThis.document.getSelection = () => ({
            isCollapsed: false,
            anchorNode: prevOwner,
            focusNode: selCard.querySelector('.chat-live-summary'),
            rangeCount: 0,
        });
        const selJoin = bgCard('bg-sel-2', 'Arrival during cross-row selection');
        await settle();
        assert.equal(selCard.dataset.deck, 'open', 'cross-row selection ending inside card must not be tucked');
        assert.equal(selCard.dataset.deckTucked, undefined);
        assert.equal(selJoin.dataset.deck, 'open');

        // Selection spanning completely across an exposed card via range.intersectsNode(el):
        const afterOwner = f.row('owner-after-sel');
        const spanCard = bgCard('bg-span-1', 'Card spanned by selection');
        await settle();
        globalThis.document.getSelection = () => ({
            isCollapsed: false,
            anchorNode: prevOwner,
            focusNode: afterOwner,
            rangeCount: 1,
            getRangeAt: () => ({ intersectsNode: (target) => target === spanCard }),
        });
        const spanJoin = bgCard('bg-span-2', 'Arrival during spanning selection');
        await settle();
        assert.equal(spanCard.dataset.deck, 'open', 'selection spanning across card must not be tucked');
        assert.equal(spanCard.dataset.deckTucked, undefined);
        assert.equal(spanJoin.dataset.deck, 'open');
        globalThis.document.getSelection = origSel;
    } finally { f.close(); }
});

test('a card that leaves Main\'s open group loses its joined spacing; the head stays with the rest, and leaves with the last of them', async () => {
    const f = fixture({ chatId: 1 });
    const { el } = f.env;
    const bgCard = (id) => {
        const card = el('div', { className: 'chat-live-card', dataset: { taskId: id, finished: '1', bgFoldable: '1', expanded: '0' } },
            el('div', { className: 'chat-live-summary-button' }, el('div', { className: 'chat-live-summary' },
                el('span', { className: 'chat-live-title', text: id }))),
            el('div', { className: 'chat-live-foot' }, el('div', { className: 'chat-live-foot-end' })));
        f.feed.append(card);
        f.decks.schedule();
        return card;
    };
    const head = () => f.feed.querySelector('.chat-deck-head');
    try {
        f.row('Hello');
        const r1 = f.note('first', { summary: 'First' });
        const c1 = bgCard('bg-1');
        const c2 = bgCard('bg-2');
        await settle();
        f.act(c2).click();
        await settle();
        const shared = head();
        assert.equal(shared.parentElement, r1);
        assert.equal(c2.dataset.deckJoin, 'last');

        // The last card now asks for attention: it leaves the group, which keeps its head and closes ranks.
        c2.dataset.bgFoldable = 'false';
        f.decks.schedule();
        await settle();
        assert.equal(c2.dataset.deckJoin, undefined, 'no joined spacing before a card that left the group');
        assert.equal(c2.__deckHead, null);
        assert.equal(head(), shared, 'the same head serves the group that remains');
        assert.equal(shared.querySelector('.chat-deck-head-count').textContent, '2 updates');
        assert.equal(c1.dataset.deckJoin, 'last');

        // Every member taken out of the feed at once: the head goes with them, not kept for a group that is gone.
        for (const row of [r1, c1, c2]) row.remove();
        f.decks.schedule();
        await settle();
        assert.equal(r1.querySelector('.chat-deck-head'), null);
    } finally {
        f.close();
    }
});

test('pure relay stack at top edge with older history stays "{n} notes" without a plus sign', async () => {
    const f = fixture({ chatId: 1, hasOlderHistory: () => true });
    try {
        f.feed.append(f.env.el('div', { className: 'chat-load-older' }));
        f.note('first relay', { summary: 'First' });
        const second = f.note('second relay', { summary: 'Second' });
        await settle();
        assert.equal(f.act(second).textContent, '2 notes');
        assert.equal(f.act(second).getAttribute('aria-label'), 'Show 2 notes');
    } finally { f.close(); }
});

test('hidden Continue predecessor card with data-bg-foldable is transparent and never inflates stack count', async () => {
    const f = fixture({ chatId: 1 });
    try {
        const makeBg = (id, hidden = false) => {
            const card = f.env.el('div', { className: 'chat-live-card' });
            card.dataset.taskId = id;
            card.dataset.finished = '1';
            card.dataset.bgFoldable = '1';
            card.hidden = hidden;
            const head = f.env.el('div', { className: 'chat-live-summary-button' });
            const when = f.env.el('span', { className: 'chat-live-when', text: '10:00' });
            when.dataset.liveWhen = '';
            head.append(when);
            const foot = f.env.el('div', { className: 'chat-live-foot' });
            const end = f.env.el('div', { className: 'chat-live-foot-end' });
            foot.append(end);
            card.append(head, foot);
            f.feed.append(card);
            f.decks.schedule();
            return card;
        };
        const hiddenPred = makeBg('bg-hidden-pred', true);
        const visibleOne = makeBg('bg-vis-1', false);
        await settle();
        // Only 1 visible card: hidden predecessor must NOT trigger a 2-card stack!
        assert.equal(visibleOne.dataset.deck, undefined);
        assert.equal(hiddenPred.dataset.deck, undefined);
        const visibleTwo = makeBg('bg-vis-2', false);
        await settle();
        assert.equal(visibleTwo.dataset.deck, 'closed');
        assert.equal(f.act(visibleTwo).textContent, '2 updates');
    } finally { f.close(); }
});

// A plain primary press as a browser delivers it: the pointer goes down (capture first), then the click arrives.
const pressOn = (target) => {
    const path = [];
    for (let node = target; node; node = node.parent) path.push(node);
    target.emit('pointerdown', { button: 0, isPrimary: true, pointerId: 1, clientX: 4, clientY: 4 });
    target.emit('click', { button: 0, detail: 1, clientX: 4, clientY: 4, composedPath: () => path });
};

test('in Main a quote\'s or a row link\'s jump folds no group until the next plain press; only a drawn disclosure or capsule strip holds one', async () => {
    const f = fixture({ chatId: 1 });
    const { el, doc } = f.env;
    try {
        f.row('Hello');
        f.note('first', { summary: 'First' });
        const front = f.note('second', { summary: 'Second' });
        const after = el('div', { className: 'chat-bubble user' },
            el('div', { className: 'chat-quote', dataset: { mode: 'reply' } }, el('button', { className: 'chat-quote-main', text: 'Reply to First' })),
            el('div', { className: 'chat-quote', dataset: { mode: 'reply' } }, el('div', { className: 'chat-quote-excerpt-body' },
                el('button', { className: 'chat-quote-main' }), el('span', { className: 'chat-quote-text', text: 'quoted words' }))),
            el('a', { dataset: { rowLink: 'row:1@x#0123456789ab' }, text: 'that note' }),
            el('span', { className: 'message', text: 'plain words' }));
        f.feed.append(after);
        await settle();
        f.act(front).click();
        await settle();
        assert.equal(front.dataset.deck, 'open');
        for (const jump of [after.querySelector('.chat-quote-main'), after.querySelector('.chat-quote-text'), after.querySelector('a')]) {
            pressOn(jump);
            await settle();
            assert.equal(front.dataset.deck, 'open', `${jump.className || 'row link'}: the jump lands its row and leaves the group open`);
        }
        // An open disclosure or capsule strip that is not drawn owns nothing: the next plain press folds the group.
        const toggle = el('button', { className: 'chat-live-summary-side' });
        toggle.setAttribute('aria-expanded', 'true');
        toggle.hidden = true;
        front.append(toggle);
        const strip = el('div', { className: 'chat-capsule', dataset: { open: 'true' } });
        strip.hidden = true;
        doc.body.append(strip);
        pressOn(after.querySelector('.message'));
        await settle();
        assert.equal(front.dataset.deck, 'closed', 'the next plain press folds the group');
        for (const owner of [toggle, strip]) {
            f.act(front).click();
            await settle();
            owner.hidden = false;
            pressOn(after.querySelector('.message'));
            await settle();
            assert.equal(front.dataset.deck, 'open', `a drawn ${owner === strip ? 'capsule strip' : 'open disclosure'} keeps the group open`);
            owner.hidden = true;
            pressOn(after.querySelector('.message'));
            await settle();
            assert.equal(front.dataset.deck, 'closed');
        }
    } finally {
        f.close();
    }
});

test('two open Main groups that join keep the head the keyboard is on', async () => {
    const f = fixture({ chatId: 1 });
    const { doc } = f.env;
    const heads = () => [...f.feed.querySelectorAll('.chat-deck-head')];
    try {
        f.row('Hello');
        const a1 = f.note('a1', { summary: 'A1' });
        const a2 = f.note('a2', { summary: 'A2' });
        const between = f.row('between');
        f.note('b1', { summary: 'B1' });
        const b2 = f.note('b2', { summary: 'B2' });
        await settle();
        f.act(a2).click();
        f.act(b2).click();
        await settle();
        assert.equal(heads().length, 2);
        const second = heads()[1];
        second.focus();
        // A browser drops the focus of a node it moves or removes.
        const prepend = a1.prepend.bind(a1);
        a1.prepend = (...nodes) => { if (nodes.includes(doc.activeElement)) doc.activeElement = doc.body; prepend(...nodes); };
        for (const head of heads()) {
            const remove = head.remove.bind(head);
            head.remove = () => { if (doc.activeElement === head) doc.activeElement = doc.body; remove(); };
        }
        between.remove();
        f.decks.schedule();
        await settle();
        assert.deepEqual(heads(), [second], 'the joined group keeps the head the keyboard was on');
        assert.equal(second.parentElement, a1);
        assert.equal(doc.activeElement, second);
        assert.equal(second.querySelector('.chat-deck-head-count').textContent, '4 notes');
    } finally {
        f.close();
    }
});

test('Escape folds a Main group the reader left where it lies; one holding the keyboard folds and brings its stack into view', async () => {
    const calls = [];
    const f = fixture({ chatId: 1, clearance: () => 60, place: (node) => calls.push(node) });
    const { doc } = f.env;
    const escape = () => doc.emit('keydown', { key: 'Escape' });
    try {
        f.feed.getBoundingClientRect = () => ({ top: 100, bottom: 700, height: 600 });
        f.row('Hello');
        f.note('first', { summary: 'First' });
        const front = f.note('second', { summary: 'Second' });
        await settle();
        f.act(front).click();
        await settle();
        // Every card of the group lies above the part of the room the reader sees, and the keyboard is elsewhere.
        escape();
        assert.equal(front.dataset.deck, 'closed');
        assert.deepEqual(calls, [], 'the view stays where the reader is');
        f.act(front).click();
        await settle();
        f.feed.querySelector('.chat-deck-head').focus();
        escape();
        assert.equal(front.dataset.deck, 'closed');
        assert.deepEqual(calls, [front], 'the keyboard\'s group folds and its stack is placed in view');
        assert.equal(doc.activeElement, f.act(front));
    } finally {
        f.close();
    }
});

test('a press owns one gesture in Main: a group the click opens folds the other open group in its own write', async () => {
    const writes = [];
    const f = fixture({ chatId: 1, onDomWrite: (write, options) => { writes.push(options?.keep || null); return write(); } });
    try {
        f.row('Hello');
        f.note('a1', { summary: 'A1' });
        const a2 = f.note('a2', { summary: 'A2' });
        f.row('between');
        f.note('b1', { summary: 'B1' });
        const b2 = f.note('b2', { summary: 'B2' });
        await settle();
        f.act(a2).click();
        await settle();
        assert.equal(a2.dataset.deck, 'open');
        writes.length = 0;
        // The capsule of the closed stack, pressed while the first group stays open (out of sight or not).
        pressOn(f.act(b2));
        assert.equal(b2.dataset.deck, 'open', 'the pressed stack opens');
        assert.equal(a2.dataset.deck, 'closed', 'the other group folds in the same gesture, before the click is done');
        assert.equal(writes.length, 1, 'one viewport write for both');
        await settle();
        assert.equal(writes.length, 1, 'no second fold arrives after the click to end the opening gesture');
        assert.equal(b2.dataset.deck, 'open');
    } finally {
        f.close();
    }
});

test('a fold holds the navigation landing or pressed row, but a click that hides the document keeps the group open', async () => {
    const writes = [];
    let generation = 0;
    const f = fixture({ chatId: 1, reading: () => ({ generation, stick: false }),
        present: () => !document.hidden,
        onDomWrite: (write, options) => { writes.push(options?.keep || null); return write(); } });
    const { el, doc } = f.env;
    try {
        f.feed.rect = { top: 0, bottom: 800, left: 0, width: 600, height: 800 };
        f.note('first', { summary: 'First' });
        const left = f.note('second', { summary: 'Second' });
        const later = f.note('third', { summary: 'Third' });
        const front = f.note('fourth', { summary: 'Fourth' });
        const plain = f.row('plain words');
        const question = el('div', { className: 'chat-bubble assistant', text: 'Keep this output?' });
        question.rect = { top: 84, bottom: 200, left: 0, width: 600, height: 116 };
        front.rect = { top: 400, bottom: 520, left: 0, width: 600, height: 120 };
        plain.rect = { top: 534, bottom: 580, left: 0, width: 600, height: 46 };
        // The waiting pill lies outside the feed; its landing claims the reading place and focuses the question.
        const pill = el('button', { className: 'chat-question-nav' });
        doc.body.append(pill);
        pill.addEventListener('click', () => {
            f.feed.insertBefore(question, later);
            f.decks.schedule();
            generation += 1;
            question.focus();
        });
        await settle();
        f.act(front).click();
        await settle();
        writes.length = 0;
        pressOn(pill);
        await settle();
        assert.deepEqual([left.dataset.deck, front.dataset.deck], ['closed', 'closed'], 'both parts of the open group fold');
        assert.deepEqual(writes, [null, question], 'after reconciling the split, one fold holds the question where the pill landed it');
        assert.equal(doc.activeElement, question, 'the question keeps the keyboard');
        f.act(front).click();
        await settle();
        writes.length = 0;
        const link = el('a', { text: 'Open another tab' });
        plain.append(link);
        const hideDocument = () => { doc.hidden = true; };
        link.addEventListener('click', hideDocument);
        pressOn(link);
        await settle();
        assert.equal(front.dataset.deck, 'open', 'the admitted press did not fold once the document became hidden');
        assert.deepEqual(writes, [], 'hiding the window causes no deck viewport write');
        link.removeEventListener('click', hideDocument);
        doc.hidden = false;
        pressOn(link);
        await settle();
        assert.equal(front.dataset.deck, 'closed');
        assert.deepEqual(writes, [plain], 'without a navigation the pressed row holds its place');
    } finally {
        f.close();
    }
});

test('a group a dated row splits into cards on their own hands the keyboard from its head to the card the head lay in', async () => {
    const f = fixture({ chatId: 1 });
    const { el, doc } = f.env;
    try {
        f.row('Hello');
        const first = f.note('first', { summary: 'First' });
        const second = f.note('second', { summary: 'Second' });
        await settle();
        f.act(second).click();
        await settle();
        const head = f.feed.querySelector('.chat-deck-head');
        head.focus();
        // A browser drops the focus of a node it removes.
        const remove = head.remove.bind(head);
        head.remove = () => { if (doc.activeElement === head) doc.activeElement = doc.body; remove(); };
        f.feed.insertBefore(el('div', { className: 'chat-bubble assistant', text: 'Keep this output?' }), second);
        f.decks.schedule();
        await settle();
        assert.equal(f.feed.querySelector('.chat-deck-head'), null, 'cards on their own have no head');
        assert.equal(doc.activeElement, f.more(first), 'the keyboard stays with the card its head lay in, on its reading control');
    } finally { f.close(); }
});

test('Escape leaves a Main group open while a full note in it is drawn, and folds it once the note is closed', async () => {
    const f = fixture({ chatId: 1 });
    const { doc } = f.env;
    const escape = () => doc.emit('keydown', { key: 'Escape' });
    try {
        f.row('Hello');
        const first = f.note('first', { summary: 'First' });
        const second = f.note('second', { summary: 'Second' });
        await settle();
        f.act(second).click();
        await settle();
        f.more(first).click();
        f.more(first).focus();
        const key = escape();
        assert.equal(second.dataset.deck, 'open', 'the note opened in full keeps its group open');
        assert.equal(first.dataset.raw, '1', 'and stays as written, never tucked behind the reader\'s back');
        assert.notEqual(key.defaultPrevented, true, 'the key is left to what else owns it');
        assert.equal(doc.activeElement, f.more(first));
        f.more(first).click();
        escape();
        assert.equal(second.dataset.deck, 'closed', 'with the note closed, Escape folds the group');
    } finally { f.close(); }
});

test('a press that takes Main off the screen folds its open groups without searching hidden history or moving focus', async () => {
    const calls = [];
    let generation = 0, awayReads = 0, writes = 0, away = false, retained = false;
    const f = fixture({ chatId: 1, present: () => !retained || !away, reading: () => ({ generation }),
        place: (node) => calls.push(node), onDomWrite: (write) => { writes += 1; return write(); } });
    const { el, doc } = f.env;
    try {
        const page = el('div', { className: 'page' });
        doc.body.append(page);
        page.append(f.feed);
        f.feed.getBoundingClientRect = () => page.hidden ? { top: 0, bottom: 0, height: 0 } : f.feed.rect;
        for (let i = 0; i < 40; i++) f.row(`History ${i}`);
        f.note('first', { summary: 'First' });
        const front = f.note('second', { summary: 'Second' });
        f.row('A reply between groups');
        f.note('third', { summary: 'Third' });
        const other = f.note('fourth', { summary: 'Fourth' });
        for (const row of f.feed.children) row.getBoundingClientRect = () => {
            if (away) awayReads += 1;
            return page.hidden ? { top: 0, bottom: 0, height: 0 } : row.rect;
        };
        const settings = el('div', { className: 'page' }, el('h1', { text: 'Settings' }));
        settings.hidden = true;
        const nav = el('button', { className: 'nav-item', text: 'Settings' });
        doc.body.append(settings, nav);
        nav.addEventListener('click', () => {
            generation += 1; away = true; page.hidden = !retained; settings.hidden = false; settings.children[0].focus();
        });
        for (retained of [false, true]) {
            await settle();
            f.act(front).click();
            f.act(other).click(); // the keyboard's click has no preceding pointer press outside the first group
            await settle();
            assert.deepEqual([front.dataset.deck, other.dataset.deck], ['open', 'open']);
            calls.length = writes = awayReads = 0;
            pressOn(nav);
            await settle();
            assert.deepEqual([front.dataset.deck, other.dataset.deck], ['closed', 'closed'], 'both groups fold while Main is away');
            assert.equal(writes, 1, 'both groups share one viewport write');
            assert.equal(f.feed.querySelector('.chat-deck-head'), null);
            assert.equal(doc.activeElement, settings.children[0], 'the focus stays where the page shown put it');
            assert.deepEqual(calls, [], 'nothing is placed in a room away');
            assert.equal(awayReads, 0, 'no row measurements even when the hidden feed keeps its box');
            away = page.hidden = false;
            settings.hidden = true;
        }
    } finally { f.close(); }
});

test('a visibly retained Main cannot open or fold a deck by direct click once it is suspended', async () => {
    let suspended = false, writes = 0, reads = 0;
    const f = fixture({ chatId: 1, present: () => !suspended,
        onDomWrite: (write) => { writes += 1; return write(); } });
    const { el, doc } = f.env;
    try {
        const measure = f.feed.getBoundingClientRect.bind(f.feed);
        f.feed.getBoundingClientRect = () => { if (suspended) reads += 1; return measure(); };
        f.note('first', { summary: 'First' });
        const note = f.note('second', { summary: 'Second' });
        f.row('A reply between groups');
        f.note('before background update', { summary: 'Third' });
        const card = el('div', { className: 'chat-live-card', dataset: { bgFoldable: '1' }, text: 'Background update' });
        f.feed.append(card);
        await settle();
        for (const front of [note, card]) {
            // Cold Project handover: leave already ran while Main is still drawn and not yet inert.
            suspended = true;
            assert.ok(f.feed.getClientRects().length > 0 && front.getClientRects().length > 0);
            assert.equal(f.feed.closest('[inert]'), null);
            assert.ok(!doc.hidden);
            writes = reads = 0;
            pressOn(front);
            f.act(front).click(); // button activation without a pointerdown (keyboard)
            assert.equal(front.dataset.deck, 'closed');
            assert.equal(writes, 0, 'neither route can write the suspended deck');
            suspended = false;
            pressOn(front);
            assert.equal(front.dataset.deck, 'open', 'the same face press opens a visible, active room');
            const head = f.feed.querySelector('.chat-deck-head');
            suspended = true;
            writes = 0;
            head.click();
            assert.equal(front.dataset.deck, 'open');
            assert.equal(writes, 0, 'the suspended head does not fold');
            assert.equal(reads, 0, 'blocked gestures do not read feed geometry');
            suspended = false;
            head.click();
            assert.equal(front.dataset.deck, 'closed', 'the same button folds after return');
            f.act(front).click();
            assert.equal(front.dataset.deck, 'open', 'the capsule also works after return');
            f.feed.querySelector('.chat-deck-head').click();
        }
    } finally { f.close(); }
});

test('the row a press holds still is found by halving the feed\'s rows, never by reading every row above the view', async () => {
    const writes = [];
    const f = fixture({ chatId: 1, onDomWrite: (write, options) => { writes.push(options?.keep || null); return write(); } });
    try {
        f.feed.rect = { top: 0, bottom: 800, left: 0, width: 600, height: 800 };
        const at = (node, top, height = 46) => { node.rect = { top, bottom: top + height, left: 0, width: 600, height }; return node; };
        const far = Array.from({ length: 150 }, (_, i) => at(f.row(`older ${i}`), -12000 + i * 60));
        const first = at(f.row('the first row in sight'), 90);
        at(f.note('a1', { summary: 'A1' }), 150, 50);
        const a2 = at(f.note('a2', { summary: 'A2' }), 210, 50);
        at(f.row('between'), 270);
        at(f.note('b1', { summary: 'B1' }), 330, 50);
        const b2 = at(f.note('b2', { summary: 'B2' }), 330, 50);
        await settle();
        f.act(a2).click();
        await settle();
        let reads = 0;
        for (const row of far) { const rect = row.rect; row.getBoundingClientRect = () => { reads += 1; return rect; }; }
        writes.length = 0;
        pressOn(f.act(b2));
        assert.equal(b2.dataset.deck, 'open');
        assert.equal(a2.dataset.deck, 'closed', 'the press folds the other group in its own write');
        assert.deepEqual(writes, [first], 'the first row in sight that stays drawn holds still');
        assert.ok(reads <= 16, `the rows far above the view were read ${reads} times`);
    } finally { f.close(); }
});

// The motion engine as the module meets it: the sheet curve's durations, and rows whose animations pause, play and
// cancel as a browser's do.
function motionDouble({ doc, el }) {
    const win = doc.defaultView;
    const computed = win.getComputedStyle;
    win.getComputedStyle = (node) => ({ ...computed(node || {}),
        getPropertyValue: (token) => ({ '--motion-open': '340ms', '--motion-close': '280ms' })[token] || '' });
    const played = [];
    function animate() {
        let fail = () => {};
        const finished = new Promise((_resolve, reject) => { fail = reject; });
        finished.catch(() => {});
        const animation = { effect: { target: this }, playState: 'running', finished,
            pause() { if (animation.playState === 'running') animation.playState = 'paused'; },
            play() { if (animation.playState === 'paused') animation.playState = 'running'; },
            cancel() { if (animation.playState !== 'idle') { animation.playState = 'idle'; fail(new Error('cancelled')); } } };
        played.push(animation);
        return animation;
    }
    return { played, moving: (node) => Object.assign(node, { animate, cloneNode: () => el('div') }),
        running: () => played.filter((animation) => animation.playState === 'running') };
}

test('a press on Main\'s gliding feed holds the gesture where it is drawn until the press ends, and never leaves it held', async () => {
    const f = fixture({ chatId: 1 });
    const { doc } = f.env;
    const { played, moving, running } = motionDouble(f.env);
    try {
        f.feed.rect = { top: 0, bottom: 800, left: 0, width: 600, height: 800 };
        const plain = moving(f.row('plain words'));
        moving(f.note('first', { summary: 'First' }));
        const front = moving(f.note('second', { summary: 'Second' }));
        await settle();
        f.act(front).click();
        await settle();
        const opening = running();
        assert.ok(opening.length > 0, 'the group opens on a glide');
        const press = (type, extra = {}) => plain.emit(type, { button: 0, isPrimary: true, pointerId: 1, clientX: 4, clientY: 4, ...extra });
        const click = () => plain.emit('click', { button: 0, detail: 1, clientX: 4, clientY: 4, composedPath: () => [plain, f.feed, doc.body] });
        // A press that becomes a scroll or a drag, or that no click ends, lets the glide go on from where it was held.
        press('pointerdown');
        assert.ok(opening.every((a) => a.playState === 'paused'), 'held where it is drawn');
        press('pointercancel');
        assert.ok(opening.every((a) => a.playState === 'running'), 'a cancelled press lets go');
        press('pointerdown');
        press('pointermove', { clientX: 40 });
        assert.ok(opening.every((a) => a.playState === 'running'), 'a drag lets go');
        press('pointerdown');
        press('pointerup');
        await settle();
        assert.ok(opening.every((a) => a.playState === 'running'), 'a press no click ends lets go');
        // A button that went up where the page did not hear it: the window lost the focus, or the pointer came back
        // with no button held; a button still held within the press's reach keeps holding.
        press('pointerdown');
        doc.defaultView.emit('blur');
        assert.ok(opening.every((a) => a.playState === 'running'), 'a window that lost the focus lets go');
        press('pointerdown');
        press('pointermove', { clientX: 6, buttons: 1 });
        assert.ok(opening.every((a) => a.playState === 'paused'), 'a button held within reach keeps holding');
        press('pointermove', { clientX: 5, buttons: 0 });
        assert.ok(opening.every((a) => a.playState === 'running'), 'the pointer back with no button held lets go');
        // A plain press folds the group from where it was held; the fold's own glide takes over, nothing stays held.
        press('pointerdown');
        press('pointerup');
        click();
        await settle();
        assert.equal(front.dataset.deck, 'closed');
        assert.ok(opening.every((a) => a.playState === 'idle'), 'the fold took over the opening glide');
        assert.ok(played.every((a) => a.playState !== 'paused'), 'nothing stays held');
        // A press while the fold glides and nothing is open: held under the press, then the glide goes on.
        const folding = running();
        assert.ok(folding.length > 0, 'the group folds on a glide');
        press('pointerdown');
        assert.ok(folding.every((a) => a.playState === 'paused'));
        press('pointerup');
        click();
        await settle();
        assert.ok(folding.every((a) => a.playState === 'running'), 'the glide goes on once the click has landed');
    } finally { f.close(); }
});

test('the row a press holds still is the first drawn in sight while a gesture\'s cards are still coming out at the band\'s edge', async () => {
    const writes = [];
    let reveal = null;
    const f = fixture({ chatId: 1, onDomWrite: (write, options) => {
        writes.push(options?.keep || null);
        const result = write();
        reveal?.();
        reveal = null;
        return result;
    } });
    const { moving } = motionDouble(f.env);
    const at = (node, top, height = 46) => { node.rect = { top, bottom: top + height, left: 0, width: 600, height }; return node; };
    const unlaid = (node) => { node.rect = { top: 0, bottom: 0, left: 0, width: 0, height: 0 }; return node; };
    try {
        f.feed.rect = { top: 0, bottom: 800, left: 0, width: 600, height: 800 };
        const far = Array.from({ length: 120 }, (_, i) => at(f.row(`older ${i}`), -9000 + i * 60));
        at(f.row('above the band'), 10, 26);
        const x1 = moving(f.note('x1', { summary: 'X1' })), x2 = moving(f.note('x2', { summary: 'X2' }));
        const x3 = moving(f.note('x3', { summary: 'X3' }));
        at(f.row('after'), 300);
        const y1 = moving(f.note('y1', { summary: 'Y1' })), y2 = moving(f.note('y2', { summary: 'Y2' }));
        at(f.row('between'), 530);
        const z1 = moving(f.note('z1', { summary: 'Z1' })), z2 = moving(f.note('z2', { summary: 'Z2' }));
        await settle();
        at(y1, 400, 50); at(y2, 460, 50); unlaid(z1); at(z2, 600, 50);
        f.act(y2).click();
        await settle();
        // X opens: its tucked cards have no box until the write lays them out, then come out from behind its front.
        unlaid(x1); unlaid(x2); at(x3, 40, 50);
        reveal = () => { at(x1, 40, 200); at(x2, 250, 24); at(x3, 280, 50); };
        f.act(x3).click();
        await settle();
        // Mid-way, as drawn: the tall card reaches into the band, the short one after it still lies above its top.
        at(x1, 40, 200); at(x2, 40, 24); at(x3, 40, 60);
        // A full note in X keeps it open against the press that opens Z and folds Y.
        f.more(x1).click();
        let reads = 0;
        for (const row of far) { const rect = row.rect; row.getBoundingClientRect = () => { reads += 1; return rect; }; }
        writes.length = 0;
        pressOn(f.act(z2));
        assert.equal(z2.dataset.deck, 'open');
        assert.equal(y2.dataset.deck, 'closed', 'the press folds the other group in its own write');
        assert.equal(x3.dataset.deck, 'open', 'the group with a full note stays open');
        assert.deepEqual(writes, [x1], 'the first card drawn in sight holds still, as the reader sees it');
        assert.ok(reads <= 16, `the rows far above the view were read ${reads} times`);
    } finally { f.close(); }
});
