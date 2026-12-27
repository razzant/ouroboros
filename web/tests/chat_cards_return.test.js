// A room back from away, or whose socket opened again, checks the cards it shows (chat_cards.js). Here: two rooms that
// share one read of a card whichever of them sends it, a skill turned off or updated once that check was lost, and an
// Open pressed while the card was being checked. Every test counts the body GETs.
import assert from 'node:assert/strict';

import { stampNodeTimestamp } from '../modules/chat_activity.js';
import { roomSocket } from '../modules/room_retire.js';
import { app, busy, FAILED, flush, form, LIVE, LOADING, LOST, mounts, offers, onPage, press, RESTS, says, title,
    widget } from './helpers/card_page.js';

// Loaded after the recorder of the mounts (card_page.js), which chat_cards.js must meet first.
const { createChatMedia } = await import('../modules/chat_media.js');

const tank = (fish) => widget('Tank', 'aquarium', { fish }), LINE = widget('Stop', 'tram');
const updateTank = (w) => { w.tabs = w.tabs.map((tab) => (tab.skill === 'aquarium' ? { ...tab, revision: '2' } : tab)); };
const opened = () => mounts.frames.map(({ tab, hooks }) => [tab.revision, hooks.input.fish]);
const ids = (name, n) => Array.from({ length: n }, (_, at) => `card_${name}_${at + 1}`);

// ── One read for two rooms ──

/** Two shown rooms, both reads of each taken by its own cards, and one card waiting for its turn in both. */
async function queuedInBoth(w, rooms, name) {
    const id = `card_shared_${name}`, own = rooms.map((_, at) => ids(`own_${name}_${at}`, 2));
    own.flat().forEach((one) => { w.put(one, form('Order')); w.slow.add(one); });
    w.put(id, tank('guppy'));
    w.slow.add(id);
    const rows = rooms.map((room, at) => [...own[at].map((one) => room.show(one, 'components')), room.show(id)].at(-1));
    await flush();
    assert.equal(w.reads(id), 0, 'the card waits for a free read in both rooms');
    w.put(id, tank('tetra')); // the connection was down: nobody heard of it
    return { id, rows, own };
}

/** `first` gets a free read and sends the card's GET, then the other room does. */
async function servedByOne(w, { id, rows, own }, first) {
    await w.answer(own[first][0]);
    assert.equal(w.reads(id), 1);
    await w.answer(own[1 - first][0]);
    assert.equal(w.reads(id), 1, 'the other room takes the GET on its way');
    await w.answer(id);
    assert.deepEqual(rows.map((row) => [title(row), offers(row), says(row)]), [['Tank', LIVE, ''], ['Tank', LIVE, '']]);
    assert.deepEqual([opened(), w.reads(id)], [[['1', 'tetra'], ['1', 'tetra']], 1]);
}

for (const [first, sender] of [[0, 'Main'], [1, 'the Project']]) for (const turns of ['one turn', 'two turns']) {
    onPage(`a card queued in Main and a Project whose socket opened again in ${turns}, ${sender} sending its GET: both open it`, async (w) => {
        const rooms = [w.room(), w.room()], card = await queuedInBoth(w, rooms, `${first}_${turns.replace(' ', '_')}`);
        rooms[0].reopens();
        if (turns === 'two turns') await flush();
        rooms[1].reopens();
        await flush();
        await servedByOne(w, card, first);
    });
}

// The same through each room's own socket view and delivery wiring, `open` heard once by the page.
for (const [first, sender] of [[0, 'Main'], [1, 'the Project']]) {
    onPage(`one page socket opens again under two shown rooms with the card queued in both, ${sender} sending its GET: both open it`, async (w) => {
        const handlers = new Map(), page = { ws: {}, isConnected: () => true, servingProfileScope: () => 'profile', on(event, fn) {
            const group = handlers.get(event) || new Set();
            handlers.set(event, group.add(fn));
            return () => group.delete(fn);
        } };
        const wire = (chatId) => {
            const root = document.createElement('div'), ws = roomSocket(page), mine = (msg) => msg.chat_id === chatId;
            const media = createChatMedia({ chatSessionId: 's', durableChatMediaUrl: () => '', formatMsgTime: () => null,
                senderLabel: () => 'Ouroboros', insertMessageNode: (node) => root.append(node), stampNodeTimestamp });
            media.wireDeliveries({ onWs: ws.on, isMyThread: mine, syncChatStatus() {}, seenMessageKeys: new Set(),
                rememberMessageKey() {}, chatMediaMessageKey: () => '', documentMessageKey: () => '', messagesRoot: () => root,
                captureCardVisit: () => { const socket = page.ws; return () => socket === page.ws; } });
            return { media, show(id, kind = 'widget') {
                for (const fn of handlers.get('card')) fn({ type: 'card', role: 'assistant', chat_id: chatId, fallback_text: 'In words',
                    ts: '2026-10-17T10:00:00Z', card: { card_id: id, kind, title: 'As published', revision: 1 } });
                return root.querySelector(`.chat-card[data-card-id="${id}"]`);
            } };
        };
        const rooms = [wire(1), wire(2)];
        try {
            const card = await queuedInBoth(w, rooms, `socket_${first}`);
            page.ws = {};
            for (const fn of [...handlers.get('open')]) fn({});
            await flush();
            await servedByOne(w, card, first);
        } finally { rooms.forEach(({ media }) => media.destroy()); }
    });
}

onPage('a card whose turn takes a GET another room sent before this room came back is read again by its check', async (w) => {
    const main = w.room(), project = w.room(), [id, ...own] = ids('taken_early', 4);
    own.forEach((one) => { w.put(one, form('Order')); w.slow.add(one); });
    w.put(id, tank('guppy'));
    w.slow.add(id);
    own.slice(0, 2).forEach((one) => project.show(one, 'components'));
    const row = project.show(id);
    project.show(own[2], 'components'); // the check starts from this one
    main.show(id);
    assert.equal(w.reads(id), 1, 'Main sent it');
    w.put(id, tank('tetra'));
    project.cards.reconnect();
    await flush();
    await w.answer(own[0]);
    await w.answer(own[1]);
    assert.equal(w.reads(id), 1, 'the Project\'s turn took Main\'s GET');
    await w.answer(id);
    assert.deepEqual([offers(row), says(row), w.reads(id)], [RESTS, LOADING, 1], 'it may have missed the change');
    await w.answer(own[2]);
    assert.equal(w.reads(id), 2);
    await w.answer(id);
    assert.deepEqual([offers(row), opened().at(-1)], [LIVE, ['1', 'tetra']]);
});

onPage('one card in two shown rooms, no read in the way, the socket opens again: one GET confirms it in both', async (w) => {
    const [id] = ids('two_rooms', 1), rooms = [w.room(), w.room()];
    w.put(id, tank('guppy'));
    const rows = rooms.map((room) => room.show(id));
    await flush();
    const before = w.reads(id);
    w.put(id, tank('tetra')); // the connection was down: nobody heard of it
    w.slow.add(id);
    rooms.forEach((room) => room.reopens());
    await flush();
    assert.equal(w.reads(id) - before, 1, 'sent after both rooms were back');
    await w.answer(id);
    assert.deepEqual([rows.map(offers), opened().slice(-2), w.reads(id) - before], [[LIVE, LIVE], [['1', 'tetra'], ['1', 'tetra']], 1]);
});

for (const [why, late, change] of [
    ['a room that came back after that GET was sent', true, () => {}],
    ['two rooms told of a new card while it was out', false, (rooms, notice) => rooms.forEach((room) => room.hear(notice))],
]) onPage(`${why}: one more GET confirms the card`, async (w) => {
    const [id] = ids(`two_gets_${late}`, 1), rooms = [w.room(), w.room()];
    w.put(id, tank('guppy'));
    const rows = rooms.map((room) => room.show(id));
    await flush();
    const before = w.reads(id);
    w.slow.add(id);
    rooms[0].reopens();
    if (!late) rooms[1].reopens();
    await flush();
    change(rooms, w.put(id, tank('tetra')));
    if (late) rooms[1].reopens();
    await flush();
    await w.answer(id);
    await w.answer(id);
    assert.deepEqual([rows.map(offers), opened().at(-1), w.reads(id) - before], [[LIVE, LIVE], ['1', 'tetra'], 2]);
});

// ── A check that was lost, and the card scrolled away and back ──

const FACE = { ...RESTS, open: true };
const passes = async (w, row) => { await w.see(row, false); await w.see(row, true); };

onPage('a card whose check was lost is asked for once each time it comes into view, and runs once an answer confirms it', async (w) => {
    const { cards, rows, reads } = await unconfirmed(w, 'back_in_view');
    await passes(w, rows[0]);
    assert.deepEqual([offers(rows[0]), says(rows[0]), reads(), opened()], [FACE, '', [3, 2], []]);
    await passes(w, rows[0]);
    assert.deepEqual(reads(), [3, 2], 'one read is on its way');
    await w.answer(cards[0], busy);
    await w.see(rows[0], true);
    assert.deepEqual([offers(rows[0]), says(rows[0]), reads()], [FACE, '', [3, 2]], 'lost too: nothing asks while it stays in view');
    await passes(w, rows[0]);
    assert.deepEqual(reads(), [4, 2]);
    await w.answer(cards[0]);
    assert.deepEqual([offers(rows[0]), opened()], [LIVE, [['1', 'guppy']]]);
    await passes(w, rows[0]);
    assert.deepEqual([offers(rows[0]), opened(), reads()], [LIVE, [['1', 'guppy'], ['1', 'guppy']], [4, 2]], 'confirmed: it starts at once');
});

onPage('a card out of view during the check that was lost, replaced meanwhile: it opens the new object as it comes into view', async (w) => {
    const room = w.room(), [id] = ids('far_check', 1);
    w.put(id, tank('guppy'));
    const row = room.show(id);
    await flush();
    await w.see(row, false);
    w.slow.add(id);
    room.cards.reconnect();
    await flush();
    await w.answer(id, busy);
    w.put(id, tank('neon'));
    assert.deepEqual([offers(row), w.reads(id)], [FACE, 2]);
    await w.see(row, true);
    assert.equal(w.reads(id), 3);
    await w.answer(id);
    assert.deepEqual([offers(row), opened(), w.reads(id)], [LIVE, [['1', 'guppy'], ['1', 'neon']], 3]);
});

onPage('a card whose check is on its way, or waits for its turn, is not asked for by coming into view', async (w) => {
    const { cards, rows, reads } = await unconfirmed(w, 'back_in_check', { lost: false });
    for (const row of rows) await passes(w, row);
    assert.deepEqual([rows.map(offers), reads()], [[FACE, FACE], [1, 2]]);
    for (const id of [...cards].reverse()) await w.answer(id);
    assert.deepEqual([rows.map(offers), reads()], [[LIVE, LIVE], [2, 2]]);
});

// ── A skill turned off or updated while the card is unconfirmed ──

/** Two running cards of one widget, back from away; `lost`: the checks of both failed. */
async function unconfirmed(w, name, { lost = true, back = (room) => room.cards.reconnect() } = {}) {
    const room = w.room(), cards = ids(name, 2), fish = ['guppy', 'tetra'];
    cards.forEach((id, at) => w.put(id, tank(fish[at])));
    const rows = cards.map((id) => room.show(id));
    await flush();
    const frames = rows.map((row) => row.querySelector('iframe'));
    const runs = () => rows.map((row, at) => [offers(row), says(row), row.querySelector('iframe') === frames[at]]);
    const running = [[LIVE, '', true], [LIVE, '', true]];
    cards.forEach((id) => w.slow.add(id));
    back(room);
    await flush();
    if (lost) for (const id of [...cards].reverse()) await w.answer(id, busy);
    assert.deepEqual([runs(), cards.map(w.reads)], [running, lost ? [2, 2] : [1, 2]]);
    mounts.frames.length = 0;
    return { room, cards, rows, runs, running, reads: () => cards.map(w.reads) };
}
const OFF = [RESTS, 'This skill is off.'];
const shown = (rows) => rows.map((row) => [offers(row), says(row)]);

for (const lost of [true, false]) {
    const when = lost ? 'after the check of its cards was lost' : 'while its cards are being checked';
    onPage(`a skill turned off ${when}: its frames go at once, whatever the cards' reads say, and it comes back with each card's own object`, async (w) => {
        const { tabs } = w, { room, cards, rows, reads } = await unconfirmed(w, `off_${lost}`, { lost });
        w.tabs = [];
        w.event(room, 'aquarium');
        await flush();
        assert.deepEqual([shown(rows), reads()], [[OFF, OFF], lost ? [2, 2] : [1, 2]]);
        if (!lost) for (const id of [...cards].reverse()) await w.answer(id, busy);
        assert.deepEqual([shown(rows), reads()], [[OFF, OFF], [2, 2]]);
        w.tabs = tabs;
        w.event(room, 'aquarium');
        await flush();
        assert.deepEqual([shown(rows), reads(), opened()], [[OFF, OFF], [3, 3], []], 'nothing starts before the card is read');
        for (const id of cards) await w.answer(id);
        assert.deepEqual([rows.map(offers), opened(), reads()], [[LIVE, LIVE], [['1', 'guppy'], ['1', 'tetra']], [3, 3]]);
    });

    onPage(`a skill updated ${when}: each card is read once more and opens its own object in the new version`, async (w) => {
        const { room, cards, rows, runs, running, reads } = await unconfirmed(w, `updated_${lost}`, { lost });
        if (lost) w.put(cards[1], tank('neon')); // replaced while the connection was down
        w.update();
        w.event(room, 'aquarium');
        await flush();
        const asked = lost ? [3, 3] : [2, 2];
        assert.deepEqual([runs(), reads(), opened()], [running, asked, []], 'the frames run on until their cards are read');
        for (const id of cards) await w.answer(id);
        assert.deepEqual([rows.map(offers), reads()], [[LIVE, LIVE], asked]);
        assert.deepEqual(opened(), [['2', 'guppy'], ['2', lost ? 'neon' : 'tetra']]);
    });

    onPage(`a skill updated ${when}, and that read lost too: the old version goes, Retry opens the new one`, async (w) => {
        const { room, cards, rows, reads } = await unconfirmed(w, `updated_lost_${lost}`, { lost });
        w.update();
        w.event(room, 'aquarium');
        await flush();
        const asked = lost ? 3 : 2;
        assert.deepEqual(reads(), [asked, asked]);
        for (const id of cards) await w.answer(id, busy);
        assert.deepEqual(rows.map(offers), [FAILED, FAILED]);
        rows.forEach((row) => assert.match(says(row), LOST));
        for (const row of rows) await press(row, 'retry');
        for (const id of cards) await w.answer(id);
        assert.deepEqual([rows.map(offers), opened(), reads()], [[LIVE, LIVE], [['2', 'guppy'], ['2', 'tetra']], [asked + 1, asked + 1]]);
    });

    if (!lost) onPage('a skill updated during the check, the room then left and shown again, and the check lost: the old version goes', async (w) => {
        const { room, cards, rows } = await unconfirmed(w, 'updated_left', { lost });
        w.update();
        w.event(room, 'aquarium');
        await flush();
        room.leave();
        room.backQuietly();
        await flush();
        for (const id of cards) await w.answer(id); // the reads of the visit that ended
        for (const id of cards) await w.answer(id, busy);
        assert.deepEqual(rows.map(offers), [FAILED, FAILED]);
    });

    onPage(`another skill's event ${when}: the frames run on and nothing more is read`, async (w) => {
        const { room, cards, runs, running, reads } = await unconfirmed(w, `stranger_${lost}`, { lost });
        w.tabs = w.tabs.map((tab) => (tab.skill === 'tram' ? { ...tab, revision: '2' } : tab));
        w.event(room, 'tram');
        await flush();
        assert.deepEqual([runs(), reads()], [running, lost ? [2, 2] : [1, 2]]);
        if (!lost) for (const id of [...cards].reverse()) await w.answer(id, busy);
        w.tabs = w.tabs.filter((tab) => tab.skill !== 'tram');
        w.event(room, 'tram');
        await flush();
        assert.deepEqual([runs(), reads(), opened()], [running, [2, 2], []]);
    });
}

// The same when the window was hidden as the event came, or before the list it asked for answered.
const HIDDEN = [
    ['heard while the window was hidden', async (w, room, skill) => {
        room.leave();
        room.backQuietly(() => { w.event(room, skill); return false; });
        await flush();
    }],
    ['kept for a window hidden again before it was laid out', async (w, room, skill) => {
        room.leave();
        room.backQuietly(() => { w.event(room, skill); return false; }, false);
        room.leave();
        await flush();
        room.backQuietly();
        await flush();
    }],
    ['whose list answered a window hidden since', async (w, room, skill) => {
        w.slowLists = true;
        w.event(room, skill);
        room.leave();
        await w.answerLists();
        w.slowLists = false;
        room.backQuietly();
        await flush();
    }],
    ['whose list was still on its way when the window was shown again', async (w, room, skill) => {
        w.slowLists = true;
        w.event(room, skill);
        room.leave();
        room.backQuietly();
        w.slowLists = false;
        await w.answerLists();
    }],
    ['whose list was lost before the window was hidden', async (w, room, skill) => {
        w.slowLists = true;
        w.event(room, skill);
        await w.answerLists(busy);
        w.slowLists = false;
        room.leave();
        room.backQuietly();
        await flush();
    }],
];
HIDDEN.forEach(([how, hidden], at) => {
    onPage(`an event ${how}, the skill off: the frames go, the cards say so and are not read`, async (w) => {
        const { room, rows, reads } = await unconfirmed(w, `hidden_off_${at}`);
        w.tabs = [];
        await hidden(w, room, 'aquarium');
        assert.deepEqual([shown(rows), reads()], [[OFF, OFF], [2, 2]]);
    });

    onPage(`an event ${how}, the skill updated: each card is read once and opens its own object in the new version`, async (w) => {
        const { room, cards, rows, runs, running, reads } = await unconfirmed(w, `hidden_updated_${at}`);
        w.update();
        await hidden(w, room, 'aquarium');
        assert.deepEqual([runs(), reads(), opened()], [running, [3, 3], []]);
        for (const id of cards) await w.answer(id);
        assert.deepEqual([shown(rows), opened()], [[[LIVE, ''], [LIVE, '']], [['2', 'guppy'], ['2', 'tetra']]]);
        room.leave();
        room.backQuietly();
        await flush();
        assert.deepEqual([opened().length, reads()], [2, [3, 3]], 'and that is all of it');
    });

    onPage(`an event ${how}, the skill updated and that read lost too: the old version goes, Retry opens the new one`, async (w) => {
        const { room, cards, rows, reads } = await unconfirmed(w, `hidden_updated_lost_${at}`);
        w.update();
        await hidden(w, room, 'aquarium');
        for (const id of cards) await w.answer(id, busy);
        assert.deepEqual([rows.map(offers), reads()], [[FAILED, FAILED], [3, 3]]);
        rows.forEach((row) => assert.match(says(row), LOST));
        for (const row of rows) await press(row, 'retry');
        for (const id of cards) await w.answer(id);
        assert.deepEqual([rows.map(offers), opened(), reads()], [[LIVE, LIVE], [['2', 'guppy'], ['2', 'tetra']], [4, 4]]);
    });

    onPage(`another skill's event ${how}: the frames run on and no card is read`, async (w) => {
        const { room, runs, running, reads } = await unconfirmed(w, `hidden_stranger_${at}`);
        w.tabs = w.tabs.map((tab) => (tab.skill === 'tram' ? { ...tab, revision: '2' } : tab));
        await hidden(w, room, 'tram');
        assert.deepEqual([runs(), reads(), opened()], [running, [2, 2], []]);
    });
});

onPage('a skill updated during the check, its list slower than the check that was lost: each card is still asked for once more', async (w) => {
    const { room, cards, rows, runs, running, reads } = await unconfirmed(w, 'updated_slow_list', { lost: false });
    w.update();
    w.slowLists = true;
    w.event(room, 'aquarium');
    for (const id of [...cards].reverse()) await w.answer(id, busy);
    assert.deepEqual([runs(), reads()], [running, [2, 2]]);
    await w.answerLists();
    assert.deepEqual([runs(), reads()], [running, [3, 3]]);
    for (const id of cards) await w.answer(id);
    assert.deepEqual([rows.map(offers), opened()], [[LIVE, LIVE], [['2', 'guppy'], ['2', 'tetra']]]);
});

onPage('a list another room\'s event made old answers a skill\'s event: a fresh one is read, and the skill is off', async (w) => {
    const { room, rows, reads } = await unconfirmed(w, 'list_old'), other = w.room();
    w.slowLists = true;
    w.event(room, 'aquarium');
    w.tabs = [];
    w.event(other, 'aquarium');
    w.slowLists = false;
    await w.answerLists();
    assert.deepEqual([shown(rows), reads()], [[OFF, OFF], [2, 2]]);
});

onPage('a window hidden during the check and a skill updated meanwhile: the check goes on and reads no card twice', async (w) => {
    const { room, cards, rows, reads } = await unconfirmed(w, 'hidden_in_check', { lost: false });
    room.leave();
    w.update();
    room.backQuietly(() => { w.event(room, 'aquarium'); return false; });
    await flush();
    await w.answer(cards[1]); // for the window that was hidden
    assert.deepEqual([reads(), opened()], [[2, 3], []]);
    for (const id of cards) await w.answer(id);
    assert.deepEqual([rows.map(offers), opened(), reads()], [[LIVE, LIVE], [['2', 'guppy'], ['2', 'tetra']], [2, 3]]);
});

// A return that checks its cards reads them by that check alone.
for (const [when, away] of [
    ['heard while its room was away', (w, room) => { room.leave(); return () => { w.event(room, 'aquarium'); return true; }; }],
    ['whose list answered a room left since', async (w, room) => {
        w.slowLists = true;
        w.event(room, 'aquarium');
        room.leave();
        await w.answerLists();
        w.slowLists = false;
        return () => false;
    }],
]) onPage(`an event ${when}, the skill updated, and Main back: its check reads each card once, the list once`, async (w) => {
    const { room, cards, rows, runs, running, reads } = await unconfirmed(w, `back_${when.length}`);
    w.update();
    const kept = await away(w, room), lists = w.lists();
    room.backMain(kept);
    await flush();
    assert.deepEqual([runs(), reads(), w.lists() - lists], [running, [2, 3], 0], 'one card at a time, the list after it');
    for (const id of [...cards].reverse()) await w.answer(id);
    assert.deepEqual([rows.map(offers), opened()], [[LIVE, LIVE], [['2', 'tetra'], ['2', 'guppy']]]);
    assert.deepEqual([reads(), w.lists() - lists], [[3, 3], 1]);
});

onPage('a skill turned off while its room was away, then the check of its card lost: the card says it is off', async (w) => {
    const room = w.room(), [id] = ids('off_away', 1);
    w.put(id, tank('guppy'));
    const row = room.show(id);
    await flush();
    room.leave();
    w.tabs = [];
    w.slow.add(id);
    room.backMain(() => { w.event(room, 'aquarium'); return true; });
    await flush();
    assert.deepEqual([offers(row), says(row)], [LIVE, ''], 'its own check goes first');
    await w.answer(id, busy);
    assert.deepEqual([shown([row]), w.reads(id)], [[OFF], 2]);
});

onPage('a widget list lost after an event leaves the frames running; the next event finds the skill off', async (w) => {
    const { room, rows, runs, running, reads } = await unconfirmed(w, 'list_lost');
    w.slowLists = true;
    w.event(room, 'aquarium');
    await w.answerLists(busy);
    assert.deepEqual([runs(), reads()], [running, [2, 2]]);
    w.slowLists = false;
    w.tabs = [];
    w.event(room, 'aquarium');
    await flush();
    assert.deepEqual([shown(rows), reads()], [[OFF, OFF], [2, 2]]);
});

onPage('a widget list lost after an event is asked for again once the cards are read: the new version opens each object', async (w) => {
    const { room, rows, reads } = await unconfirmed(w, 'list_owed');
    w.update();
    w.slowLists = true;
    w.event(room, 'aquarium');
    await w.answerLists(busy);
    w.slowLists = false;
    w.slow.clear();
    room.leave();
    room.backMain(() => false); // no event this time
    await flush();
    assert.deepEqual([rows.map(offers), opened(), reads()], [[LIVE, LIVE], [['2', 'tetra'], ['2', 'guppy']], [3, 3]]);
});

onPage('a read another room sent before this one came back is no answer to a skill\'s update: the card is asked for anew', async (w) => {
    const room = w.room(), [id, last] = ids('updated_shared', 2);
    w.put(id, tank('guppy'));
    w.put(last, LINE);
    const row = room.show(id);
    room.show(last);
    await flush();
    w.slow.add(id);
    w.slow.add(last);
    const other = w.room();
    other.show(id); // another room waits for the card as it was
    room.reopens(); // the check begins with the last card
    await flush();
    assert.deepEqual([w.reads(id), w.reads(last)], [2, 2]);
    w.put(id, tank('tetra'));
    updateTank(w);
    w.event(room, 'aquarium');
    await flush();
    assert.deepEqual([offers(row), w.reads(id)], [LIVE, 3]);
    await w.answer(id);
    assert.deepEqual([offers(row), title(row)], [LIVE, 'Tank'], 'the other room\'s answer');
    mounts.frames.length = 0;
    await w.answer(id);
    await w.answer(last);
    assert.deepEqual([offers(row), opened(), w.reads(id)], [LIVE, [['2', 'tetra']], 3]);
});

// ── Open pressed while its card is being checked ──

const WAITS = { ...RESTS, open: true };

/** Three running widgets of another skill and this card resting for want of a place; its room came back, and the check
 *  of this card is on its way. `next` replaced it meanwhile; `copied`: it runs in another room too. */
async function restsInCheck(w, name, { next = null, copied = false, change = () => {} } = {}) {
    const room = w.room(), [id, ...others] = ids(name, 4);
    others.forEach((one) => w.put(one, LINE));
    w.put(id, tank('guppy'));
    const rows = others.map((one) => room.show(one));
    await flush();
    const row = room.show(id);
    await flush();
    const live = () => rows.filter((one) => offers(one).frame).length;
    assert.deepEqual([offers(row), live()], [WAITS, 3]);
    const copy = copied && w.room().show(id);
    await flush();
    if (copy) assert.deepEqual(offers(copy), LIVE);
    const reads = w.reads(id);
    if (next) w.put(id, next);
    change();
    w.slow.add(id);
    room.reopens();
    await flush();
    assert.deepEqual([offers(row), w.reads(id)], [WAITS, reads + 1]);
    return { room, id, row, rows, copy, live };
}

onPage('Open pressed during the check of a card with no place left: confirmed as it was, it opens on that one press, once', async (w) => {
    const { room, id, row, rows, live } = await restsInCheck(w, 'press_kept');
    await press(row, 'open');
    assert.deepEqual([offers(row), says(row), live()], [RESTS, LOADING, 3]);
    await w.answer(id);
    assert.deepEqual([offers(row), live(), w.started('aquarium'), mounts.frames.at(-1).hooks.input], [LIVE, 2, 1, { fish: 'guppy' }]);
    // The three others take their places back; this one waits again.
    for (let turn = 0; turn < 3 && offers(row).frame; turn += 1) await press(rows.find((one) => offers(one).open), 'open');
    assert.deepEqual([offers(row), live()], [WAITS, 3]);
    await w.see(row, false);
    await w.see(row, true);
    assert.deepEqual([offers(row), live()], [WAITS, 3], 'nor does coming into view again');
    room.reopens();
    await flush();
    await w.answer(id);
    assert.deepEqual([offers(row), live(), w.started('aquarium')], [WAITS, 3, 1], 'nor a later check');
});

onPage('Open pressed before the check reaches a card another room is still reading: it opens on that one press', async (w) => {
    const room = w.room(), [id, ...others] = ids('press_shared', 4);
    others.forEach((one) => w.put(one, LINE));
    w.put(id, tank('guppy'));
    const row = room.show(id);
    await flush();
    others.forEach((one) => room.show(one));
    await flush();
    await press(row, 'close');
    [id, others[2]].forEach((one) => w.slow.add(one));
    w.room().show(id); // sent before this room's socket opened again
    room.reopens();
    await flush();
    assert.deepEqual([offers(row), w.reads(id), w.reads(others[2])], [WAITS, 2, 2], 'the check begins with the last card');
    await press(row, 'open');
    await w.answer(id);
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING], 'the other room\'s answer');
    await w.answer(id);
    await w.answer(others[2]);
    assert.deepEqual([offers(row), w.reads(id)], [LIVE, 3]);
});

for (const [then, meanwhile] of [
    [': it opens once the feed rests', null],
    [', replaced before it rests: nothing opens', (w, room, id) => room.hear(w.put(id, tank('tetra')))],
    [', the socket open again before it rests: nothing opens', (w, room) => room.cards.reconnect()],
]) onPage(`Open pressed during a card's check, confirmed while the feed scrolls${then}`, async (w) => {
    const frames = [], step = (n) => { for (; n > 0; n -= 1) frames.splice(0).forEach((run) => run()); };
    globalThis.requestAnimationFrame = (run) => frames.push(run);
    try {
        const { room, id, row, rows, live } = await restsInCheck(w, `press_scrolled_${then.length}`), feed = document.createElement('div');
        feed.append(...rows, row);
        await press(row, 'open');
        await w.see(rows[0], true); // the room meets its feed
        feed.dispatch('wheel');
        await w.answer(id);
        assert.deepEqual([offers(row), live()], [WAITS, 3], 'no card changes its height mid-scroll');
        meanwhile?.(w, room, id);
        step(5);
        await flush();
        assert.deepEqual([offers(row), live(), w.started('aquarium')], meanwhile ? [WAITS, 3, 0] : [LIVE, 2, 1]);
    } finally { delete globalThis.requestAnimationFrame; }
});

for (const [kind, body, key, rev] of [['widget', tank('guppy'), () => 'widget:aquarium:tank', '1'], ['app', app('Dice', 'he1d'), (id) => `app:${id}`, 'he1d']]) {
    const [id] = ids(`press_held_${kind}`, 1);
    onPage(`Open pressed during the check of a held ${kind}, whose last start failed: one press starts it`, async (w) => {
        const room = w.room();
        w.put(id, body);
        const row = room.show(id, kind);
        await flush();
        assert.deepEqual([offers(row), says(row) !== ''], [WAITS, true]);
        w.slow.add(id);
        room.reopens();
        await flush();
        await press(row, 'open');
        assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
        await w.answer(id);
        assert.deepEqual([offers(row), says(row), w.reads(id)], [LIVE, '', 2]);
    }, { held: { [key(id)]: { reason: 'start', rev, at: 1 } } });
}

for (const [why, options, meanwhile] of [
    ['the card was replaced', { next: tank('tetra') }],
    ['its skill was updated', { change: updateTank }],
    ['its check was lost and Retry read it', {}, async (w, { id, row }) => {
        await w.answer(id, busy);
        assert.deepEqual(offers(row), FAILED);
        await press(row, 'retry');
    }],
    ['its copy in another room was closed since', { copied: true }, async (w, { copy }) => press(copy, 'close')],
    ['its room was left and shown again', {}, async (w, { room, id }) => {
        room.leave();
        room.backQuietly();
        await w.answer(id); // the read of the visit that ended
    }],
    ['the feed was scrolled away from it', {}, async (w, { row }) => { w.far.add(row); }],
]) onPage(`Open pressed during a card's check opens nothing once ${why}: the running cards stay, Open is there`, async (w) => {
    const { change, ...rest } = options, name = `press_lost_${why.replaceAll(' ', '_')}`;
    const card = await restsInCheck(w, name, { ...rest, change: () => change?.(w) }), { id, row, rows, live } = card;
    const frames = () => rows.map((one) => one.querySelector('iframe')), running = frames(), started = w.started('aquarium');
    await press(row, 'open');
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
    await meanwhile?.(w, card);
    await w.answer(id);
    assert.deepEqual([offers(row), w.started('aquarium')], [WAITS, started]);
    assert.ok(frames().every((frame, at) => frame && frame === running[at]), 'the running cards were not touched');
    await press(row, 'open');
    assert.deepEqual([offers(row), live()], [LIVE, 2]);
});

onPage('Open on a card known to be replaced, with no place left, is a press on the card that was here', async (w) => {
    const { room, id, row, live } = await restsInCheck(w, 'press_replaced');
    room.hear(w.put(id, tank('tetra')));
    await press(row, 'open');
    await w.answer(id); // the check, sent before the notice
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
    await w.answer(id);
    assert.deepEqual([offers(row), live(), w.started('aquarium')], [WAITS, 3, 0]);
});

// ── A start while the widget list is read again ──

/** The core lends files and routes to the publication it serves now, and answers 409 to any other. */
function lends(w) {
    const { fetch } = globalThis, leases = [];
    w.tabs = w.tabs.map((tab) => ({ ...tab, generation: 'g1' }));
    globalThis.fetch = async (url, init = {}) => {
        const asked = url === '/api/widgets/asset-leases' && JSON.parse(init.body);
        const reply = await fetch(url, init);
        if (!asked) return reply;
        const known = w.tabs.some(({ skill, generation }) => skill === asked.skill && generation === asked.generation);
        leases.push([asked.skill, asked.generation, known ? 200 : 409]);
        return known ? reply : { ...reply, ok: false, status: 409 };
    };
    return leases;
}
/** Every skill's same bytes are published again: a new generation behind the revision the cards know. */
const republish = (w) => { w.tabs = w.tabs.map((tab) => ({ ...tab, generation: `g${Number(tab.generation.slice(1)) + 1}` })); };

/** A running card of another skill, then this one, closed or out of view; the skills published again, its list out. */
async function listOut(w, name, { closed = false, change = republish } = {}) {
    const leases = lends(w), room = w.room(), [id, other] = ids(name, 2);
    w.put(other, LINE);
    w.put(id, tank('guppy'));
    const running = room.show(other), row = room.show(id);
    await flush();
    const frame = running.querySelector('iframe');
    await (closed ? press(row, 'close') : w.see(row, false));
    assert.deepEqual([offers(row), offers(running)], [WAITS, LIVE]);
    leases.length = mounts.frames.length = 0;
    change(w);
    w.slowLists = true;
    const lists = w.lists();
    return { leases, room, id, other, row, running, lists: () => w.lists() - lists, ranOn: () => running.querySelector('iframe') === frame };
}

for (const [how, back] of [
    ['a skill\'s event', (w, { room }) => w.event(room, 'aquarium')],
    ['a return whose card is confirmed first', (w, { room }) => room.cards.reconnect()],
    ['Main back, its card confirmed first', (w, { room }) => { room.leave(); room.backMain(() => { w.event(room, 'aquarium'); return true; }); }],
]) onPage(`${how}, the same bytes published again: a card that comes into view before the list answers starts from it, not from the old publication`, async (w) => {
    const card = await listOut(w, `list_${how.length}`), { leases, row, id, lists, ranOn } = card;
    back(w, card);
    await flush();
    const reads = w.reads(id);
    await w.see(row, true);
    assert.deepEqual([offers(row), says(row), leases, lists()], [WAITS, '', [], 1], 'it waits for the list as it was');
    await w.answerLists();
    assert.deepEqual([offers(row), says(row), leases, lists()], [LIVE, '', [['aquarium', 'g2', 200]], 1]);
    assert.deepEqual([opened(), w.reads(id), ranOn()], [[['1', 'guppy']], reads, true]);
});

onPage('a place that frees up while the list is read goes at once to an app, and to a widget once the list answers', async (w) => {
    const leases = lends(w), room = w.room(), [id, dice, ...others] = ids('list_place', 5);
    others.forEach((one) => w.put(one, LINE));
    w.put(id, tank('guppy'));
    w.put(dice, app('Dice', 'd1ce'));
    const rows = others.map((one) => room.show(one));
    await flush();
    const row = room.show(id), game = room.show(dice, 'app');
    await flush();
    assert.deepEqual([row, game].map(offers), [WAITS, WAITS]);
    leases.length = 0;
    republish(w);
    w.slowLists = true;
    w.event(room, 'aquarium');
    await press(rows[0], 'close');
    assert.deepEqual([[row, game].map(offers), leases], [[WAITS, LIVE], []]);
    await press(rows[1], 'close');
    assert.deepEqual([offers(row), leases], [WAITS, []]);
    await w.answerLists();
    assert.deepEqual([[row, game, rows[2]].map(offers), leases], [[LIVE, LIVE, LIVE], [['aquarium', 'g2', 200]]]);
});

onPage('Open pressed while the list is read again: the card opens on that one press, from the new publication', async (w) => {
    const card = await listOut(w, 'list_open', { closed: true }), { leases, room, row, id, lists, ranOn } = card, reads = w.reads(id);
    w.event(room, 'aquarium');
    await flush();
    await press(row, 'open');
    assert.deepEqual([offers(row), says(row), leases], [RESTS, LOADING, []]);
    await w.answerLists();
    assert.deepEqual([offers(row), says(row), leases], [LIVE, '', [['aquarium', 'g2', 200]]]);
    assert.deepEqual([opened(), w.reads(id), lists(), ranOn()], [[['1', 'guppy']], reads, 1, true]);
});

onPage('Open pressed with no place left while the list is read, and another event before the feed rests: it still opens on that press', async (w) => {
    const frames = [], step = (n) => { for (; n > 0; n -= 1) frames.splice(0).forEach((run) => run()); };
    globalThis.requestAnimationFrame = (run) => frames.push(run);
    try {
        const leases = lends(w), room = w.room(), [id, ...others] = ids('list_open_twice', 4), feed = document.createElement('div');
        others.forEach((one) => w.put(one, LINE));
        w.put(id, tank('guppy'));
        const rows = others.map((one) => room.show(one));
        await flush();
        const row = room.show(id), live = () => rows.filter((one) => offers(one).frame).length;
        await flush();
        assert.deepEqual([offers(row), live()], [WAITS, 3]);
        feed.append(...rows, row);
        await w.see(rows[0], true); // the room meets its feed
        leases.length = 0;
        republish(w);
        w.slowLists = true;
        w.event(room, 'aquarium');
        await press(row, 'open');
        feed.dispatch('wheel');
        await w.answerLists();
        assert.deepEqual([offers(row), live(), leases], [WAITS, 3, []], 'no card changes its height mid-scroll');
        republish(w);
        w.event(room, 'aquarium');
        step(5);
        await flush();
        assert.deepEqual([offers(row), says(row), live(), leases], [RESTS, LOADING, 3, []]);
        await w.answerLists();
        assert.deepEqual([offers(row), live(), leases], [LIVE, 2, [['aquarium', 'g3', 200]]]);
    } finally { delete globalThis.requestAnimationFrame; }
});

onPage('a list lost while a card waits for it: the card starts as it was; one pressed Open says so, and Retry opens it', async (w) => {
    const card = await listOut(w, 'list_lost', { change: () => {} }), { leases, room, row, ranOn } = card, [closed] = ids('list_lost_open', 1);
    w.slowLists = false;
    w.put(closed, tank('tetra'));
    const pressed = room.show(closed);
    await flush();
    await press(pressed, 'close');
    leases.length = mounts.frames.length = 0;
    w.slowLists = true;
    w.event(room, 'tram');
    await w.see(row, true);
    await press(pressed, 'open');
    await w.answerLists(busy);
    assert.deepEqual([offers(row), opened(), leases, ranOn()], [LIVE, [['1', 'guppy']], [['aquarium', 'g1', 200]], true]);
    assert.deepEqual(offers(pressed), FAILED);
    assert.match(says(pressed), /^The widget list could not be read\./);
    await press(pressed, 'retry');
    await w.answerLists();
    assert.deepEqual([offers(pressed), opened().at(-1), ranOn()], [LIVE, ['1', 'tetra'], true]);
});

for (const [what, change, end, code] of [
    ['its skill updated', (w) => { republish(w); updateTank(w); }, LIVE, [['2', 'guppy']]],
    ['its skill off', (w) => { w.tabs = w.tabs.filter((tab) => tab.skill !== 'aquarium'); }, RESTS, []],
]) for (const closed of [false, true]) {
    onPage(`${what}, and the card ${closed ? 'pressed Open' : 'in view'} before the list says so: nothing of the old version starts`, async (w) => {
        const { room, row, leases, ranOn } = await listOut(w, `list_new_${end === LIVE}_${closed}`, { closed, change });
        w.event(room, 'aquarium');
        await (closed ? press(row, 'open') : w.see(row, true));
        assert.deepEqual([opened(), leases], [[], []]);
        await w.answerLists();
        assert.deepEqual([offers(row), says(row), opened(), ranOn()], [end, end === LIVE ? '' : 'This skill is off.', code, true]);
        assert.ok(leases.every(([, , status]) => status === 200));
    });
}

// The same bytes published again while a frame of theirs is still starting: its lease can only name the publication it
// began with. `path`: what the start waits for as the list answers.
for (const [until, path, asked] of [['its script', /widget\.js$/, []], ['its lease', /asset-leases$/, [['aquarium', 'g1', 409]]]]) {
    onPage(`the skill published again while a start waits for ${until}: it starts from the new publication, and runs on over the next`, async (w) => {
        const leases = lends(w), room = w.room(), [id] = ids(`start_republished_${asked.length}`, 1);
        w.put(id, tank('guppy'));
        w.slowStart = path;
        const row = room.show(id);
        await flush();
        assert.deepEqual([offers(row), w.started('aquarium')], [{ ...LIVE, frame: false }, 1]);
        republish(w);
        w.event(room, 'aquarium');
        await flush();
        w.event(room, 'aquarium'); // the same publication: nothing to start anew
        await flush();
        await w.answerStarts();
        assert.deepEqual([offers(row), says(row), leases], [LIVE, '', [...asked, ['aquarium', 'g2', 200]]]);
        assert.deepEqual([opened(), w.started('aquarium'), w.reads(id)], [[['1', 'guppy'], ['1', 'guppy']], 2, 1]);
        const frame = row.querySelector('iframe');
        republish(w);
        w.event(room, 'aquarium');
        await flush();
        assert.deepEqual([row.querySelector('iframe') === frame, opened().length, leases.length], [true, 2, asked.length + 1]);
    });
}

onPage('a start that was lost stays on Retry when its skill is published again; Retry starts from the new publication', async (w) => {
    const leases = lends(w), room = w.room(), [id] = ids('start_lost', 1);
    w.put(id, tank('guppy'));
    w.slowStart = /widget\.js$/;
    const row = room.show(id);
    await flush();
    await w.answerStarts(new Error('cut'));
    const lost = [offers(row), says(row)];
    assert.equal(lost[0].retry, true);
    republish(w);
    w.event(room, 'aquarium');
    await flush();
    assert.deepEqual([[offers(row), says(row)], w.started('aquarium'), leases], [lost, 1, []]);
    await press(row, 'retry');
    assert.deepEqual([offers(row), says(row), w.started('aquarium'), leases], [LIVE, '', 2, [['aquarium', 'g2', 200]]]);
});
