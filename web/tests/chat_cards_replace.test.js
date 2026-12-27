// A card replaced in place (`show_card` with its id), chat_cards.js: nothing of the card that was here starts while the
// new one is read, the new one opens the object its own `input` names, and a row drawn later never takes a body that
// missed the replacement, whichever room or Share asked for it. Every test counts the body GETs.
import assert from 'node:assert/strict';

import { app, busy, cut, FAILED, flush, form, gone, LIVE, LOADING, LOST, mounts, offers, onPage, press,
    readCardBody, RESTS, says, title, valueOf, widget, words } from './helpers/card_page.js';

for (const [was, first] of [['a widget of another skill', widget('Tank', 'aquarium', { fish: 'guppy' })], ['an app', app('Dice', 'a11ce')]]) {
    onPage(`${was} replaced while the widget list is read: its Open starts nothing, the new widget starts with its own input`, async (w) => {
        const id = `card_replaced_${first.kind}`, room = w.room();
        w.put(id, first);
        const row = room.show(id, first.kind);
        await flush();
        assert.deepEqual(offers(row), LIVE);
        w.slowLists = true;
        w.event(room, 'tram');
        room.hear(w.put(id, widget('Stop', 'tram', { line: 7 })));
        await flush();
        assert.equal(title(row), 'Stop', 'the new body arrived; the list that names its tab has not');
        await press(row, 'open'); // the old card's, if it is still here
        assert.equal(w.started('aquarium'), first.kind === 'widget' ? 1 : 0, 'the skill that was here did not start again');
        assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
        assert.ok(!w.ledger().includes('widget:aquarium:tank'), 'the stopped start left the ledger under its own key');
        await w.answerLists();
        assert.deepEqual([offers(row), w.started('tram')], [LIVE, 1]);
        const { tab, hooks } = mounts.frames.at(-1);
        assert.deepEqual([tab.skill, hooks.input], ['tram', { line: 7 }]);
        assert.ok(w.ledger().includes('widget:tram:stop'));
        assert.equal(w.reads(id), 2);
    });
}

// The card rests as its face (Close), held besides after a start of its skill the page did not outlive.
for (const [state, reads] of [['on its way', 2], ['put off', 3], ['lost', 3], ['a quiet check that is lost', 4]]) {
    const id = `card_stale_open_${state.replaceAll(' ', '_')}`;
    onPage(`Open on a card already replaced, the new body ${state}: the old widget never starts, the new one does`, async (w) => {
        const room = w.room();
        w.put(id, widget('Tank', 'aquarium', { fish: 'guppy' }));
        const row = room.show(id);
        await flush();
        assert.deepEqual(offers(row), { ...RESTS, open: true });
        w.slow.add(id);
        room.hear(w.put(id, widget('Stop', 'tram', { line: 7 })));
        if (state === 'put off') {
            room.covered(true);
            await w.answer(id); // lands while the room cannot paint
            room.covered(false);
        } else if (state.startsWith('a quiet')) {
            room.cards.reconnect(); // the sweep's quiet check takes the place of the read `card_state` asked for
            await w.answer(id, gone); // the one it replaced
        }
        await flush();
        await press(row, 'open');
        assert.equal(w.started('aquarium'), 0, 'Open started nothing of the card that was here');
        assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
        assert.deepEqual(w.ledger(), ['widget:aquarium:tank'], 'the owner\'s Close is lifted, the hold on the old code stands');
        if (state.endsWith('lost')) {
            await w.answer(id, busy);
            assert.deepEqual(offers(row), FAILED);
            assert.match(says(row), LOST);
            await press(row, 'retry');
        }
        await w.answer(id);
        assert.deepEqual([offers(row), w.started('aquarium'), w.started('tram')], [LIVE, 0, 1]);
        assert.deepEqual(mounts.frames.at(-1).hooks.input, { line: 7 });
        assert.equal(w.reads(id), reads);
    }, { held: { [`card:${id}`]: { reason: 'owner', at: 1 }, 'widget:aquarium:tank': { reason: 'start', rev: '1', at: 1 } } });
}

onPage('a replacement read only by a quiet check that fails says so with Retry: the card it replaced is no answer', async (w) => {
    const id = 'card_replaced_quietly', room = w.room();
    w.put(id, widget('Tank', 'aquarium'));
    const row = room.show(id);
    await flush();
    w.slow.add(id);
    room.hear(w.put(id, widget('Stop', 'tram')));
    room.cards.reconnect();
    await w.answer(id, busy);
    await w.answer(id, busy);
    assert.deepEqual(offers(row), FAILED);
    assert.match(says(row), LOST);
    assert.deepEqual([w.reads(id), w.started('aquarium')], [3, 1]);
});

onPage('a frame\'s place that frees up for a card already replaced starts nothing until its new body arrives', async (w) => {
    const room = w.room(), ids = [1, 2, 3, 4].map((n) => `card_place_${n}`), id = ids[2];
    ids.forEach((one) => w.put(one, widget('Tank', 'aquarium')));
    const rows = ids.map((one) => room.show(one));
    await flush();
    assert.deepEqual([offers(rows[2]), w.started('aquarium')], [{ ...RESTS, open: true }, 3], 'three run; this one waits for a place');
    w.slow.add(id);
    room.hear(w.put(id, widget('Stop', 'tram')));
    await press(rows[0], 'close');
    assert.deepEqual([offers(rows[2]).frame, w.started('aquarium')], [false, 3]);
    await w.answer(id);
    assert.deepEqual([offers(rows[2]), w.started('tram')], [LIVE, 1]);
    assert.deepEqual(ids.map(w.reads), [1, 1, 2, 1]);
});

onPage('a replacement whose widget list was lost is drawn from the next list, be its skill live as before or off by then', async (w) => {
    const room = w.room();
    for (const on of [true, false]) {
        const id = `card_list_lost_${on}`;
        w.put(id, widget('Tank', 'aquarium', { fish: 'guppy' }));
        const row = room.show(id);
        await flush();
        w.slowLists = true;
        w.event(room, 'tram');
        room.hear(w.put(id, widget('Tank', 'aquarium', { fish: 'tetra' })));
        await flush();
        await w.answerLists(busy);
        assert.deepEqual(offers(row), FAILED);
        w.slowLists = false;
        if (!on) w.tabs = [];
        w.event(room, 'tram');
        await flush();
        if (on) assert.deepEqual([offers(row), mounts.frames.at(-1).hooks.input], [LIVE, { fish: 'tetra' }]);
        else assert.deepEqual([offers(row), says(row)], [RESTS, 'This skill is off.']);
        assert.equal(w.reads(id), 2);
    }
});

for (const [status, reply] of [[404, gone], [503, busy]]) for (const [kind, was] of [['widget', 'running widget'], ['app', 'closed app']]) {
    onPage(`a replacement answered ${status}: the ${was} it was to replace goes with its foot, and a skill event brings nothing back`, async (w) => {
        const id = `card_failed_${status}_${kind}`, room = w.room(), after = status === 404 ? RESTS : FAILED;
        w.put(id, kind === 'app' ? app('Dice', `d1ce${status}`) : widget('Tank', 'aquarium'));
        const row = room.show(id, kind);
        await flush();
        assert.deepEqual(offers(row), LIVE);
        if (kind === 'app') await press(row, 'close');
        w.slow.add(id);
        room.hear(w.put(id, widget('Stop', 'tram')));
        await w.answer(id, reply);
        assert.deepEqual(offers(row), after);
        assert.match(says(row), status === 404 ? /^This card is no longer available\.$/ : LOST);
        assert.equal(row.querySelector('[data-card-actions]').textContent, '', 'the foot offers nothing of a body that is gone');
        w.tabs = w.tabs.map((tab) => ({ ...tab, revision: '2' }));
        w.event(room, 'aquarium');
        await flush();
        assert.deepEqual([offers(row), w.started('aquarium')], [after, kind === 'widget' ? 1 : 0], 'the skill\'s new code has no card here');
        assert.equal(w.reads(id), 2);
    });
}

// A declarative widget taller than its message: its box is cut, and Expand lifts the cut.
for (const [end, reads, line, run] of [
    ['a new body whose widget list is on its way', 2, /^Loading the card…$/, async (w, room, id) => {
        w.slowLists = true;
        w.event(room, 'tram');
        room.hear(w.put(id, widget('Stop', 'tram')));
    }],
    ['a replacement answered 404', 2, /^This card is no longer available\.$/, async (w, room, id) => {
        w.slow.add(id);
        room.hear(w.put(id, widget('Stop', 'tram')));
        await w.answer(id, gone);
    }],
    ['a replacement answered 503', 2, LOST, async (w, room, id) => {
        w.slow.add(id);
        room.hear(w.put(id, widget('Stop', 'tram')));
        await w.answer(id, busy);
    }],
    ['its skill turned off', 1, /^This skill is off\.$/, async (w, room) => { w.tabs = []; w.event(room, 'recipe'); }],
    ['components in its place', 2, /^$/, async (w, room, id) => { room.hear(w.put(id, form('Pay'))); }],
]) onPage(`a tall widget's Expand goes with it, by ${end}, and works again on the next tall one`, async (w) => {
    const make = document.createElement;
    document.createElement = (tag) => Object.assign(make(tag), { offsetHeight: 20000 });
    const id = `card_tall_${end.replaceAll(' ', '_')}`, room = w.room(), { tabs } = w;
    w.put(id, widget('Soup', 'recipe'));
    const row = room.show(id), expand = row.querySelector('.chat-card-expand');
    const box = () => parseInt(row.querySelector('.chat-card-widget').style.getPropertyValue('--widget-frame-height'), 10);
    const expands = async () => {
        await flush();
        const cut = box();
        assert.deepEqual([expand.hidden, expand.textContent], [false, 'Expand']);
        expand.click();
        assert.deepEqual([box() > cut, expand.textContent], [true, 'Collapse']);
    };
    await expands();
    const hides = [], { set } = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(expand), 'hidden');
    Object.defineProperty(expand, 'hidden', { configurable: true, get: () => expand.hasAttribute('hidden'),
        set(value) { if (value) hides.push(room.writing()); set.call(expand, value); } });
    await run(w, room, id);
    await flush();
    assert.match(says(row), line);
    assert.deepEqual([row.querySelector('.chat-card-widget'), expand.hidden], [null, true], 'no Expand of a widget that is gone');
    assert.ok(hides.length && hides.every(Boolean), 'the feed keeps its place over the change of height');
    assert.equal(w.reads(id), reads);
    delete expand.hidden;
    w.slow.delete(id);
    w.slowLists = false;
    await w.answerLists();
    w.tabs = tabs;
    w.event(room, 'recipe');
    room.hear(w.put(id, widget('Soup', 'recipe')));
    await expands();
    assert.equal(w.reads(id), reads + 1);
});

for (const drawn of [true, false]) {
    onPage(`a widget list that answers before the replacement's body mounts nothing of ${drawn ? 'the drawn' : 'a not yet drawn'} old card`, async (w) => {
        const id = `card_event_first_${drawn}`, room = w.room();
        w.slowLists = !drawn;
        w.put(id, widget('Tank', 'aquarium', { fish: 'guppy' }));
        const row = room.show(id);
        await flush();
        w.slow.add(id);
        room.hear(w.put(id, widget('Stop', 'tram', { line: 7 })));
        if (drawn) {
            w.tabs = w.tabs.map((tab) => ({ ...tab, revision: '2' }));
            w.event(room, 'aquarium');
            await flush();
        } else await w.answerLists();
        assert.equal(w.started('aquarium'), drawn ? 1 : 0, 'the old card is not mounted anew');
        assert.equal(offers(row).open, false);
        w.slowLists = false;
        await w.answer(id);
        assert.deepEqual([offers(row), w.started('tram')], [LIVE, 1]);
        assert.deepEqual(mounts.frames.at(-1).hooks.input, { line: 7 });
        assert.equal(w.reads(id), 2);
    });
}

// The skill of the card that was here is turned off while the replacement is read. The list knows it first, or last.
for (const [was, skill] of [['frame', 'aquarium'], ['declarative widget', 'recipe']]) for (const first of ['list', 'body']) {
    onPage(`the skill of a replaced ${was} turned off, its ${first} answered first: nothing of it stays, the read goes on`, async (w) => {
        const id = `card_off_replaced_${skill}_${first}`, room = w.room();
        const drawn = () => Boolean(row.querySelector('iframe') || row.querySelector('.chat-card-widget'));
        w.put(id, widget('Old', skill));
        const row = room.show(id);
        await flush();
        assert.ok(drawn());
        w.slow.add(id);
        w.slowLists = true;
        room.hear(w.put(id, widget('Stop', 'tram', { line: 7 })));
        w.tabs = w.tabs.filter((tab) => tab.skill !== skill);
        w.event(room, skill);
        const lists = w.lists();
        await (first === 'list' ? w.answerLists() : w.answer(id));
        assert.deepEqual([drawn(), offers(row), says(row)], [false, RESTS, LOADING]);
        assert.match(words(row)[0], /in words$/);
        await (first === 'list' ? w.answer(id) : w.answerLists());
        assert.deepEqual([title(row), offers(row), w.started('tram'), w.reads(id), w.lists() - lists], ['Stop', LIVE, 1, 2, 0]);
        assert.deepEqual(mounts.frames.at(-1).hooks.input, { line: 7 });
    });
}

onPage('a replaced card\'s skill turned off and on again before the new body: late old answers draw nothing, the new object starts once', async (w) => {
    const id = 'card_off_on_replaced', room = w.room(), { tabs } = w;
    w.put(id, widget('Tank', 'aquarium', { fish: 'guppy' }));
    const row = room.show(id), rests = () => assert.deepEqual([offers(row), says(row), w.started('aquarium'), w.reads(id)], [RESTS, LOADING, 1, 3]);
    await flush();
    w.slow.add(id);
    room.cards.reconnect(); // a check of the old body, on its way through all this
    await flush();
    room.hear(w.put(id, widget('Tank', 'aquarium', { fish: 'tetra' })));
    w.slowLists = true;
    w.event(room, 'aquarium'); // a list from before the skill went off, answered last
    w.slowLists = false;
    w.tabs = [];
    w.event(room, 'aquarium');
    await flush();
    rests();
    await w.answer(id); // the old body
    rests();
    w.tabs = tabs;
    w.event(room, 'aquarium');
    await w.answerLists();
    rests();
    await w.answer(id);
    assert.deepEqual([offers(row), says(row), w.started('aquarium'), w.reads(id)], [LIVE, '', 2, 3]);
    assert.deepEqual(mounts.frames.map(({ hooks }) => hooks.input.fish), ['guppy', 'tetra']);
});

onPage('a card replaced by one without input and back: each start gets its own card\'s input, or no `input` at all', async (w) => {
    const id = 'card_input_and_back', room = w.room();
    w.put(id, widget('Tank', 'aquarium', { fish: 'guppy' }));
    const row = room.show(id);
    await flush();
    for (const input of [undefined, { fish: 'tetra' }]) {
        room.hear(w.put(id, widget('Tank', 'aquarium', input)));
        await flush();
    }
    assert.deepEqual(offers(row), LIVE);
    assert.deepEqual(mounts.frames.map(({ hooks }) => ('input' in hooks ? hooks.input : 'none')), [{ fish: 'guppy' }, 'none', { fish: 'tetra' }]);
    assert.equal(w.reads(id), 3);
});

onPage('two cards of one widget each open their own object, and the tab they share stays as the list gave it', async (w) => {
    const room = w.room(), ids = ['card_twin_left', 'card_twin_right'], fish = ['guppy', 'tetra'];
    const listed = structuredClone(w.tabs);
    ids.forEach((id, at) => w.put(id, widget('Tank', 'aquarium', { fish: fish[at] })));
    const rows = ids.map((id) => room.show(id));
    await flush();
    assert.deepEqual(rows.map(offers), [LIVE, LIVE]);
    assert.deepEqual(mounts.frames.map(({ hooks }) => hooks.input), fish.map((name) => ({ fish: name })));
    assert.equal(mounts.frames[0].tab, mounts.frames[1].tab);
    assert.deepEqual(w.tabs, listed);
    assert.deepEqual(ids.map(w.reads), [1, 1]);
});

onPage('a card pushed out by a fourth frame, closed, or restarted on its skill\'s new code still opens its own object', async (w) => {
    const room = w.room(), ids = [1, 2, 3, 4].map((n) => `card_input_kept_${n}`), last = () => mounts.frames.at(-1);
    ids.forEach((id, at) => w.put(id, widget('Tank', 'aquarium', { fish: at })));
    const rows = ids.map((id) => room.show(id));
    await flush();
    // Two bodies at a time, the latest asked first: the third card's frame is the one with no place left.
    await press(rows[2], 'open');
    assert.deepEqual(rows.map((row) => offers(row).frame), [false, true, true, true], 'the fourth took the first one\'s place');
    await press(rows[0], 'open');
    assert.deepEqual(last().hooks.input, { fish: 0 });
    await press(rows[0], 'close');
    assert.deepEqual(offers(rows[0]), { ...RESTS, open: true });
    await press(rows[0], 'open');
    assert.deepEqual([offers(rows[0]), last().hooks.input], [LIVE, { fish: 0 }]);
    rows.slice(1).forEach((row) => room.cards.release(row));
    w.tabs = w.tabs.map((tab) => ({ ...tab, revision: '2' }));
    w.event(room, 'aquarium');
    await flush();
    assert.deepEqual([offers(rows[0]), last().tab.revision, last().hooks.input], [LIVE, '2', { fish: 0 }]);
    assert.deepEqual(ids.map(w.reads), [1, 1, 1, 1]);
});

onPage('a declarative widget hears its input and which skill\'s tab the card names', async (w) => {
    const id = 'card_declared', room = w.room();
    w.put(id, widget('Soup', 'recipe', { portions: 4 }));
    const row = room.show(id);
    await flush();
    assert.equal(row.querySelector('.chat-card-widget').textContent, 'Soup');
    assert.deepEqual(mounts.declared.map(({ options }) => options), [{ input: { portions: 4 }, card: { skill: 'recipe', tab_id: 'page', revision: 1 } }]);
    assert.equal(w.reads(id), 1);
});

// ── A declarative form over what the card shows in between ──

const COOK = { kind: 'declarative', components: [
    { type: 'form', route: 'cook', method: 'POST', mode: 'job', fields: [{ name: 'dish' }, { name: 'note', type: 'textarea' }] },
    { type: 'kv', fields: [{ label: 'Plan', path: 'plan' }] }] };
const DISH = widget('Soup', 'recipe', { dish: 'soup' });
/** A room whose card is the form of DISH, a note typed in it and its job running. */
async function cooking(w, id, job = 'J1') {
    const room = w.room(), ASKED = `GET /api/extensions/recipe/status?job_id=${job}`;
    w.tabs = w.tabs.map((tab) => (tab.skill === 'recipe' ? { ...tab, render: COOK } : tab));
    Object.assign(w.routes, { 'POST /api/extensions/recipe/cook': { job_id: job }, [ASKED]: { status: 'running', plan: 'Half done' } });
    w.put(id, DISH);
    const row = room.show(id);
    await flush();
    const note = () => row.querySelector('[name="note"]');
    const type = async (text) => { note().typed = text; note().dispatch('input'); await flush(); };
    await type('Less salt');
    row.querySelector('[data-widget-form]').dispatch('submit');
    await flush();
    assert.match(row.textContent, /Half done/);
    const asked = () => w.calls.filter((call) => call === ASKED).length;
    return { room, row, type, asked, form: () => [valueOf(note()), /Half done/.test(row.textContent)],
        async becomes(body) { room.hear(w.put(id, body)); await flush(); } };
}

for (const [what, other] of [['a frame of another skill', widget('Tank', 'aquarium', { fish: 'guppy' })], ['components', form('Order')],
    ['an app', app('Dice', 'c00c')], ['a widget of a skill that is off', widget('Sonar', 'sonar')]]) {
    onPage(`${what} in place of a declarative form, and the form again: it opens clean, its job over`, async (w) => {
        const id = `card_form_over_${other.kind}_${other.widget?.skill}`, { becomes, form: shows, asked, type } = await cooking(w, id);
        await becomes(other);
        const before = asked();
        await becomes(DISH);
        assert.deepEqual([shows(), asked() - before], [['', false], 0]);
        await type('More salt');
        await becomes({ ...DISH, title: 'Evening soup' });
        assert.deepEqual(shows(), ['More salt', false], 'the new one keeps its own');
    });
}

onPage('a form keeps its text and its job over a new title of its card and its skill turned off and on', async (w) => {
    const { room, row, becomes, form: shows } = await cooking(w, 'card_form_kept'), { tabs } = w;
    await becomes({ ...DISH, title: 'Evening soup' });
    assert.deepEqual([title(row), shows()], ['Evening soup', ['Less salt', true]]);
    w.tabs = [];
    w.event(room, 'recipe');
    await flush();
    assert.equal(says(row), 'This skill is off.');
    await becomes({ ...DISH, title: 'Late soup' });
    w.tabs = tabs;
    w.event(room, 'recipe');
    await flush();
    assert.deepEqual([title(row), shows()], ['Late soup', ['Less salt', true]]);
});

// The card's object is the same throughout: only its skill's declaration changes, so no replaced body tells of it.
for (const far of [false, true]) onPage(`a skill whose form became a frame ${far ? 'out of view' : 'in view'} and a form again: it opens clean and its old job is not asked for; off and on, it goes on`, async (w) => {
    const { room, row, form: shows, asked } = await cooking(w, `card_form_framed_${far}`, far ? 'J18' : 'J17'), { tabs } = w;
    const lists = async (now) => { w.tabs = now; w.event(room, 'recipe'); await flush(); };
    await lists([]);
    await lists(tabs);
    assert.deepEqual(shows(), ['Less salt', true]);
    if (far) w.far.add(row);
    await lists(tabs.map((tab) => (tab.skill === 'recipe' ? { ...tab, render: { kind: 'module', entry: 'widget.js' } } : tab)));
    assert.deepEqual([offers(row), w.started('recipe')], far ? [{ ...RESTS, open: true }, 0] : [LIVE, 1]);
    const before = asked();
    await lists(tabs);
    assert.deepEqual([shows(), asked() - before], [['', false], 0]);
});

onPage('a room left showing the first form does not bring its text back, nor does one that reads an old card late take the new', async (w) => {
    const id = 'card_form_lagging', { room, row, type, becomes, form: shows } = await cooking(w, id), lagging = w.room(), late = w.room();
    const old = lagging.show(id);
    await flush();
    assert.equal(valueOf(old.querySelector('[name="note"]')), 'Less salt');
    lagging.leave();
    await becomes(OLD);
    w.slow.add(id);
    late.show(id); // its GET holds the aquarium, and nobody tells the page of the next change
    w.slow.delete(id);
    w.put(id, DISH);
    room.cards.reconnect();
    await flush();
    assert.deepEqual(shows(), ['', false]);
    await type('More salt');
    lagging.cards.release(old);
    await w.answer(id);
    room.cards.release(row);
    const again = room.show(id);
    await flush();
    assert.equal(valueOf(again.querySelector('[name="note"]')), 'More salt');
});

// A row drawn after the replacement. The old body names the aquarium, the new one the tram: only the tram may start.
const [OLD, NEW] = [widget('Tank', 'aquarium'), widget('Stop', 'tram')];
const newOnly = (w, row, startedBefore = 0) => assert.deepEqual([title(row), offers(row), w.started('aquarium') - startedBefore, w.started('tram')],
    ['Stop', LIVE, 0, 1], 'the row draws the replacement alone');

onPage('a Project opened over Main away with its read out reads the replaced card itself', async (w) => {
    const id = 'card_missed_main_away', main = w.room();
    w.put(id, OLD);
    w.slow.add(id);
    main.show(id);
    main.leave(); // its socket keeps the frame of the change for its return
    w.put(id, NEW);
    const row = w.room().show(id);
    await w.answer(id);
    assert.deepEqual([title(row), w.started('aquarium')], ['As published', 0], 'Main\'s answer is not this row\'s');
    await w.answer(id);
    newOnly(w, row);
    assert.equal(w.reads(id), 2);
});

onPage('a Project that heard the change with no row for the card yet reads the replaced card itself', async (w) => {
    const id = 'card_missed_no_row', main = w.room(), project = w.room();
    w.put(id, OLD);
    w.slow.add(id);
    main.show(id);
    main.leave();
    assert.equal(project.hear(w.put(id, NEW)), false);
    const row = project.show(id);
    await w.answer(id);
    assert.deepEqual([title(row), w.started('aquarium')], ['As published', 0]);
    await w.answer(id);
    newOnly(w, row);
    assert.equal(w.reads(id), 2);
});

onPage('a row drawn while Share\'s read is out reads the replaced card itself; Share keeps its answer', async (w) => {
    const id = 'card_missed_share';
    w.put(id, OLD);
    w.slow.add(id);
    const shared = readCardBody(id, 1);
    w.put(id, NEW);
    const row = w.room().show(id);
    await w.answer(id);
    assert.deepEqual([title(row), w.started('aquarium')], ['As published', 0]);
    assert.equal((await shared).title, 'Tank');
    await w.answer(id);
    newOnly(w, row);
    assert.equal(w.reads(id), 2);
});

onPage('a widget row released with its read out and drawn again after the replacement reads its own body', async (w) => {
    const id = 'card_missed_released', room = w.room();
    w.put(id, OLD);
    w.slow.add(id);
    room.cards.release(room.show(id));
    assert.equal(room.hear(w.put(id, NEW)), false);
    const row = room.show(id);
    await w.answer(id);
    assert.deepEqual([title(row), w.started('aquarium')], ['As published', 0]);
    await w.answer(id);
    newOnly(w, row);
    assert.equal(w.reads(id), 2);
});

onPage('a row released with its read out and drawn again after components replaced it reads its own body, whatever kind it was', async (w) => {
    const room = w.room(), kinds = ['components', 'widget'], ids = kinds.map((kind) => `card_missed_released_${kind}`);
    w.put(ids[0], form('Order'));
    w.put(ids[1], OLD);
    ids.forEach((id) => w.slow.add(id));
    ids.forEach((id, at) => room.cards.release(room.show(id, kinds[at])));
    ids.forEach((id) => room.hear(w.put(id, form('Pay'))));
    const rows = ids.map((id, at) => room.show(id, kinds[at]));
    for (const id of ids) await w.answer(id); // the released rows' answers
    assert.deepEqual(ids.map(w.reads), [2, 2], 'each row asked for its own body');
    for (const id of ids) await w.answer(id);
    assert.deepEqual(rows.map((row) => [title(row), row.querySelector('[data-widget-action]')?.textContent]), [['Pay', 'Pay'], ['Pay', 'Pay']]);
    assert.equal(w.started('aquarium'), 0);
});

onPage('a card Main drew before its work moved into a Project is read again there, not taken from the body Main holds', async (w) => {
    const id = 'card_missed_moved', main = w.room();
    w.put(id, OLD);
    const covered = main.show(id);
    await flush();
    assert.deepEqual([title(covered), w.started('aquarium')], ['Tank', 1]);
    main.leave();
    w.put(id, NEW);
    const row = w.room().show(id);
    await flush();
    newOnly(w, row, 1);
    assert.equal(w.reads(id), 2);
});

// Back, the room's own read of the card is owed. Whatever body it could join missed the change as it did.
async function backAfterMissing(w, project, id, row, lost, startedBefore) {
    const before = w.reads(id);
    project.backProject();
    await flush();
    assert.deepEqual([w.reads(id), title(row), offers(row), says(row)], [before + 1, 'As published', RESTS, LOADING],
        'back, the room asks again and draws nothing of the body that missed the change');
    if (lost) {
        await w.answer(id, busy);
        assert.deepEqual(offers(row), FAILED, 'Retry, and no Open of the card that was here');
        assert.match(says(row), LOST);
        await press(row, 'retry');
    }
    await w.answer(id);
    newOnly(w, row, startedBefore);
    assert.equal(w.reads(id), before + (lost ? 2 : 1));
}

for (const lost of [false, true]) {
    const then = lost ? 'and says so when that read fails' : 'and draws the replacement';
    onPage(`a queued card that took Share's answer in a Project then away over the change: back, it is read again, ${then}`, async (w) => {
        const project = w.room(), ids = ['first', 'second', 'queued'].map((n) => `card_queue_${lost}_${n}`), id = ids[2];
        ids.forEach((one) => { w.put(one, one === id ? OLD : form('Order')); w.slow.add(one); });
        const rows = ids.map((one) => project.show(one, one === id ? 'widget' : 'components'));
        assert.equal(w.reads(id), 0, 'the third card waits for a free read');
        const shared = readCardBody(id, 1);
        await w.answer(ids[0]);
        await w.answer(ids[1]);
        assert.equal(w.reads(id), 1, 'its turn took the read Share had sent');
        project.leave();
        w.put(id, NEW); // a Project away keeps no `card_state`
        await w.answer(id);
        assert.equal((await shared).title, 'Tank');
        ids.slice(0, 2).forEach((one) => w.slow.delete(one));
        await backAfterMissing(w, project, id, rows[2], lost, 0);
    });

    onPage(`a Project away with its read out while Main reads the card, the change missed by both: back, it is read again, ${then}`, async (w) => {
        const id = `card_both_missed_${lost}`, project = w.room(), main = w.room();
        w.put(id, OLD);
        w.slow.add(id);
        const row = project.show(id);
        project.leave();
        let covered;
        main.leave();
        main.backMain(() => { covered = main.show(id); }); // the `card` frame its socket kept
        await flush();
        await w.answer(id);
        await w.answer(id);
        assert.deepEqual([title(covered), w.reads(id), w.started('aquarium')], ['Tank', 2, 1], 'Main holds a body of its own reading');
        main.leave();
        w.put(id, NEW);
        await backAfterMissing(w, project, id, row, lost, 1);
    });
}

// A widget whose first draw never ended: its body is here, its widget list is not. The room missed the change, and asks
// for the list and for the card at once: whichever answers first, only the new widget may start.
const RETURNS = [
    ['a Project back, its socket open again', (room) => room.backProject()],
    ['a Project back before its panel is laid out', (room) => room.backProject(false)],
    ['Main back with no frame of the change kept', (room) => room.backMain(() => false)],
    ['a room whose socket opens again while it shows', (room) => room.cards.reconnect(), false],
];
for (const [whose, back, away = true] of RETURNS) for (const [first, lost] of [['list', false], ['list', true], ['card', false]]) {
    onPage(`${whose}, over a widget still waiting for its list, the ${first} answering first${lost ? ' and the card\'s read lost' : ''}: the old widget never starts`, async (w) => {
        const id = `card_cut_draw_${whose.replaceAll(/\W/g, '_')}_${first}_${lost}`, room = w.room();
        w.put(id, OLD);
        w.slowLists = true;
        const row = room.show(id);
        await flush();
        assert.deepEqual([title(row), offers(row), says(row)], ['Tank', RESTS, LOADING]);
        if (away) room.leave();
        w.put(id, NEW);
        w.slow.add(id);
        back(room);
        await flush();
        if (first === 'list') {
            await w.answerLists();
            assert.deepEqual([w.started('aquarium'), offers(row), says(row), w.reads(id)], [0, RESTS, LOADING, 2]);
            w.slowLists = false;
        }
        if (lost) {
            await w.answer(id, busy);
            assert.deepEqual(offers(row), FAILED);
            assert.match(says(row), LOST);
            await press(row, 'retry');
        }
        await w.answer(id);
        await w.answerLists();
        newOnly(w, row);
        assert.equal(w.reads(id), lost ? 3 : 2);
    });
}

onPage('a Project back over a widget whose list was lost before it drew: the next list does not start the old widget', async (w) => {
    const id = 'card_lost_list_missed', project = w.room();
    w.put(id, OLD);
    w.slowLists = true;
    const row = project.show(id);
    await flush();
    await w.answerLists(busy);
    assert.deepEqual(offers(row), FAILED);
    project.leave();
    w.put(id, NEW);
    w.slow.add(id);
    project.backProject();
    await flush();
    await w.answerLists();
    assert.deepEqual([w.started('aquarium'), offers(row), says(row), w.reads(id)], [0, RESTS, LOADING, 2]);
    w.slowLists = false;
    await w.answer(id);
    newOnly(w, row);
    assert.equal(w.reads(id), 2);
});

// A start waits for its lease, its module's text or its app's page: nothing of it runs yet.
const ROUTE = { kind: 'iframe', route: 'tank' };
for (const [what, first, path, render] of [
    ['a module widget waiting for its text', OLD, /module\/widget\.js$/],
    ['a module widget waiting for its lease', OLD, /asset-leases$/],
    ['a route widget waiting for its lease', OLD, /asset-leases$/, ROUTE],
    ['an app waiting for its page', app('Dice', ''), /\/app$/],
]) {
    const setUp = async (w, id) => {
        const room = w.room(), key = first.kind === 'app' ? `app:${id}` : 'widget:aquarium:tank';
        if (render) w.tabs[0].render = render;
        w.put(id, first.kind === 'app' ? app('Dice', id) : first); // the page keeps an app's text by its bytes
        w.slowStart = path;
        const row = room.show(id, first.kind);
        await flush();
        assert.deepEqual([offers(row), w.ledger()], [{ ...RESTS, close: true }, [key]], 'the start is under way');
        return { room, row, key };
    };
    const name = what.replaceAll(' ', '_');

    for (const lost of [false, true]) onPage(`${what} when its card is replaced never shows its frame${lost ? ', the new body lost' : ''}`, async (w) => {
        const id = `card_start_cut_${name}_${lost}`, { room, row } = await setUp(w, id);
        w.slow.add(id);
        room.hear(w.put(id, NEW));
        assert.deepEqual([offers(row), says(row), w.ledger()], [RESTS, LOADING, []], 'the start ends with the notice');
        await w.answerStarts();
        assert.deepEqual([offers(row), says(row), w.ledger()], [RESTS, LOADING, []], 'what it waited for comes too late');
        if (lost) {
            await w.answer(id, busy);
            assert.deepEqual(offers(row), FAILED);
            await press(row, 'retry');
        }
        await w.answer(id);
        assert.deepEqual([title(row), offers(row), w.started('tram'), w.ledger()], ['Stop', LIVE, 1, ['widget:tram:stop']]);
        assert.equal(w.reads(id), lost ? 3 : 2);
    });

    onPage(`${what} when a press is recorded starts as it would; replaced once it runs, it stays until the new body`, async (w) => {
        const id = `card_start_kept_${name}`, { room, row, key } = await setUp(w, id);
        room.hear({ type: 'card_state', card: { card_id: id, revision: 1 }, submissions_summary: [{ id: 'go' }] });
        assert.deepEqual([offers(row), w.ledger()], [{ ...RESTS, close: true }, [key]]);
        await w.answerStarts();
        const frame = row.querySelector('iframe');
        assert.deepEqual([offers(row), w.reads(id)], [LIVE, 1]);
        w.slow.add(id);
        room.hear(w.put(id, NEW));
        await flush();
        assert.deepEqual([offers(row), row.querySelector('iframe') === frame], [LIVE, true]);
        await w.answer(id);
        assert.deepEqual([title(row), offers(row), row.querySelector('iframe') === frame], ['Stop', LIVE, false]);
        assert.equal(w.reads(id), 2);
    });

    // The room may have missed a replacement: the start gives way to the card's own answer.
    const back = async (w, id, { room, row }, [, comeBack, away = true], next) => {
        if (away) room.leave();
        if (next) w.put(id, next);
        w.slow.add(id);
        comeBack(room);
        await flush();
        const waits = () => assert.deepEqual([offers(row), says(row), words(row), w.ledger(), w.reads(id)],
            [RESTS, LOADING, [`${first.title} in words`, ''], [], 2], 'the start ended: words and loading, no Open, no ledger entry');
        waits();
        return waits;
    };
    for (const how of RETURNS) {
        const which = `${name}_${how[0].replaceAll(/\W/g, '_')}`;
        for (const lost of [false, true]) onPage(`${how[0]}, over ${what}, a replacement missed${lost ? ' and the card\'s read lost' : ''}: the old frame never shows`, async (w) => {
            const id = `card_start_missed_${which}_${lost}`, card = await setUp(w, id), { row } = card;
            const waits = await back(w, id, card, how, NEW);
            await w.answerStarts();
            waits(); // what the start waited for comes too late
            if (lost) {
                await w.answer(id, busy);
                assert.deepEqual(offers(row), FAILED);
                assert.match(says(row), LOST);
                await press(row, 'retry');
            }
            await w.answer(id);
            assert.deepEqual([title(row), offers(row), w.started('tram'), w.ledger()], ['Stop', LIVE, 1, ['widget:tram:stop']]);
            assert.equal(w.reads(id), lost ? 3 : 2);
        });
        onPage(`${how[0]}, over ${what}, the card as it was: read again, it runs in one frame`, async (w) => {
            const id = `card_start_again_${which}`, card = await setUp(w, id), { row, key } = card;
            w.slowStart = null; // the first start alone waits (an app's page is one for both)
            await back(w, id, card, how);
            await w.answer(id);
            await w.answerStarts();
            assert.deepEqual([title(row), offers(row), row.querySelectorAll('iframe').length, w.ledger()], [first.title, LIVE, 1, [key]]);
            assert.equal(w.reads(id), 2);
        });
    }

    onPage(`${what} when its room is shown again with nothing missed starts as it would`, async (w) => {
        const id = `card_start_shown_${name}`, { room, row, key } = await setUp(w, id);
        room.leave();
        room.backQuietly();
        await flush();
        assert.deepEqual([offers(row), w.ledger()], [{ ...RESTS, close: true }, [key]]);
        await w.answerStarts();
        assert.deepEqual([offers(row), w.ledger(), w.reads(id)], [LIVE, [key], 1]);
    });

    onPage(`${what} that was lost: a return keeps its error and only checks the card, a newer revision puts loading in its place`, async (w) => {
        const id = `card_start_lost_${name}`, { room, row } = await setUp(w, id);
        await w.answerStarts(new TypeError('Failed to fetch'));
        const now = () => [offers(row), says(row), w.ledger(), w.calls.filter((call) => path.test(call)).length], before = now();
        assert.deepEqual(before[0], { ...FAILED, close: true });
        assert.match(before[1], /could not (start|be read): Failed to fetch/);
        for (const [at, [, comeBack, away = true]] of RETURNS.entries()) {
            if (away) room.leave();
            comeBack(room);
            await flush();
            assert.deepEqual([now(), w.reads(id)], [before, at + 2]);
        }
        w.slow.add(id);
        room.hear(w.put(id, NEW));
        assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
        await w.answer(id);
        assert.deepEqual([title(row), offers(row), w.reads(id)], ['Stop', LIVE, RETURNS.length + 2]);
    });
}

for (const [whose, comeBack, away = true] of RETURNS) onPage(`${whose}, over a running frame, a replacement missed: it stays until the new body is here`, async (w) => {
    const id = `card_runs_missed_${whose.replaceAll(/\W/g, '_')}`, room = w.room();
    w.put(id, OLD);
    const row = room.show(id);
    await flush();
    const frame = row.querySelector('iframe');
    if (away) room.leave();
    w.put(id, NEW);
    w.slow.add(id);
    comeBack(room);
    await flush();
    assert.deepEqual([offers(row), row.querySelector('iframe') === frame, w.started('aquarium'), w.reads(id)], [LIVE, true, 1, 2]);
    await w.answer(id);
    newOnly(w, row, 1);
    assert.equal(w.reads(id), 2);
});

for (const [order, late] of [['asked for after', false], ['drawn before', true]]) {
    onPage(`a return that ends three starts gives their places to no old card that waited for one, ${order} them`, async (w) => {
        const room = w.room(), ids = [1, 2, 3, 4, 5].map((n) => `card_start_places_${late}_${n}`);
        ids.forEach((id) => w.put(id, OLD));
        w.slowStart = /module\/widget\.js$/;
        const rows = ids.map((id) => room.show(id));
        await flush();
        if (late) ids.slice(0, 2).forEach((id) => room.hear(w.put(id, OLD))); // the first two start over, behind the others
        await flush();
        const waits = rows.map((row) => offers(row).open), seen = ids.map(w.reads), started = w.started('aquarium');
        assert.deepEqual([waits, started], late ? [[true, true, false, false, false], 5] : [[false, false, true, true, false], 3]);
        room.leave();
        ids.forEach((id) => { w.put(id, NEW); w.slow.add(id); });
        room.backProject();
        await flush();
        await w.answerStarts();
        assert.deepEqual([rows.map((row) => [offers(row), says(row)]), w.ledger(), w.started('aquarium')],
            [waits.map((open) => [{ ...RESTS, open }, open ? '' : LOADING]), [], started], 'those that waited stay as they were');
        w.slow.clear();
        for (const id of ids.filter((one, at) => w.reads(one) > seen[at])) await w.answer(id);
        assert.deepEqual([rows.map(title), rows.filter((row) => offers(row).frame).length], [ids.map(() => 'Stop'), 3]);
        assert.deepEqual([w.started('aquarium'), w.started('tram'), ids.map(w.reads)], [started, 3, seen.map((n) => n + 1)]);
    });
}

onPage('a start closed before its frame ran rests with Open when its card is replaced; Open waits for the new card', async (w) => {
    const id = 'card_start_closed', room = w.room();
    w.put(id, OLD);
    w.slowStart = /module\/widget\.js$/;
    const row = room.show(id);
    await flush();
    await press(row, 'close');
    w.slow.add(id);
    room.hear(w.put(id, NEW));
    await w.answerStarts();
    assert.deepEqual([offers(row), w.ledger()], [{ ...RESTS, open: true }, [`card:${id}`]]);
    await press(row, 'open');
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
    await w.answer(id);
    newOnly(w, row, 1);
    assert.equal(w.reads(id), 2);
});

const CUT = /^The card could not be loaded\. Didn't work\. Retry$/;
onPage('a first body whose JSON was cut says so with Retry, and Retry reads the card', async (w) => {
    const id = 'card_cut_first', room = w.room();
    w.put(id, OLD);
    w.slow.add(id);
    const row = room.show(id);
    await w.answer(id, cut);
    assert.deepEqual(offers(row), FAILED);
    assert.match(says(row), CUT);
    await press(row, 'retry');
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
    await w.answer(id);
    assert.deepEqual([title(row), offers(row), w.reads(id)], ['Tank', LIVE, 2]);
});

onPage('Open on a card already replaced, the JSON of its new body cut: the card says so with Retry', async (w) => {
    const id = 'card_cut_open', room = w.room();
    w.put(id, OLD);
    const row = room.show(id);
    await flush();
    await press(row, 'close');
    w.slow.add(id);
    room.hear(w.put(id, NEW));
    await press(row, 'open');
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
    await w.answer(id, cut);
    assert.deepEqual(offers(row), FAILED);
    assert.match(says(row), CUT);
    await press(row, 'retry');
    await w.answer(id);
    newOnly(w, row, 1);
    assert.equal(w.reads(id), 3);
});

onPage('a quiet check whose JSON was cut leaves the current card running, and its answer is nobody\'s body', async (w) => {
    const id = 'card_cut_quiet', room = w.room();
    w.put(id, OLD);
    const row = room.show(id), kept = () => [offers(row), w.started('aquarium'), row.querySelector('iframe')];
    await flush();
    const before = kept();
    w.slow.add(id);
    room.cards.reconnect();
    await flush();
    await w.answer(id, cut);
    assert.deepEqual(kept(), before);
    assert.deepEqual([before[0], w.reads(id)], [LIVE, 2]);
    w.slow.delete(id);
    assert.equal((await readCardBody(id, 1)).title, 'Tank', 'Share reads the card itself');
    assert.equal(w.reads(id), 3);
});

onPage('a widget list lost once its card was replaced says nothing over the new body\'s loading', async (w) => {
    const id = 'card_lost_list_replaced', room = w.room();
    w.put(id, OLD);
    w.slowLists = true;
    const row = room.show(id);
    await flush();
    w.slow.add(id);
    room.hear(w.put(id, NEW));
    await w.answerLists(busy);
    assert.deepEqual([offers(row), says(row)], [RESTS, LOADING]);
    w.slowLists = false;
    await w.answer(id);
    newOnly(w, row);
    assert.equal(w.reads(id), 2);
});

for (const [whose, reads] of [['the room that joined it', 1], ['the room that sent it', 2]]) {
    onPage(`a row released and drawn again by ${whose} while another room waits for the read: ${reads === 1 ? 'one GET serves both' : 'it asks again'}`, async (w) => {
        const id = `card_redrawn_${reads}`, rooms = [w.room(), w.room()], at = reads === 1 ? 1 : 0;
        w.put(id, OLD);
        w.slow.add(id);
        const rows = rooms.map((room) => room.show(id));
        assert.equal(w.reads(id), 1);
        rooms[at].cards.release(rows[at]);
        rows[at] = rooms[at].show(id);
        assert.equal(w.reads(id), reads);
        for (let n = 0; n < reads; n += 1) await w.answer(id);
        assert.deepEqual(rows.map((row) => [title(row), offers(row)]), [['Tank', LIVE], ['Tank', LIVE]]);
        assert.equal(w.reads(id), reads);
    });
}

onPage('a read whose only row was released is nobody\'s: Share asks for the card itself', async (w) => {
    const id = 'card_released_read', room = w.room();
    w.put(id, OLD);
    w.slow.add(id);
    room.cards.release(room.show(id));
    w.put(id, NEW);
    const share = readCardBody(id, 1);
    assert.equal(w.reads(id), 2);
    await w.answer(id);
    await w.answer(id);
    assert.equal((await share).title, 'Stop');
});

// Back, a room may have missed a replacement of any card it holds. Whatever the list of widgets says first, no widget
// is mounted from the body it had: a declarative form mounted for an old object takes the person's note with it.
const FORM = { kind: 'declarative', components: [{ type: 'form', route: 'cook', method: 'POST', fields: [{ name: 'note', type: 'textarea' }] }] };
const SOUP = widget('Soup', 'recipe', { dish: 'soup' }), PIE = widget('Pie', 'recipe', { dish: 'pie' });
const dishes = () => mounts.declared.map(({ options }) => options.input.dish);
const noteOf = (row) => valueOf(row.querySelector('[name="note"]'));
const typeNote = (row, text) => { const note = row.querySelector('[name="note"]'); note.typed = text; note.dispatch('input'); };
const reopened = (room) => room.backMain(() => { room.cards.reconnect(); return true; }); // its socket opened again meanwhile

for (const [left, drawn, first, lost] of [
    ['before its list answered', false, 'Main'], ['before its list answered', false, 'the Project'], ['before its list answered', false, 'Main', true],
    ['with its form drawn, the skill updated since', true, 'Main'], ['with its form drawn, the skill updated since', true, 'the Project'],
]) onPage(`Main left ${left}, a replacement missed, a note typed in the Project: Main back mounts the new form alone${
    lost ? ', once Retry reads what a 503 withheld' : ''}, and the note outlives both copies, ${first} closed first`, async (w) => {
    const id = `card_note_${drawn}_${first.replace(' ', '_')}_${Boolean(lost)}`, main = w.room(), project = w.room();
    w.tabs[2].render = FORM;
    w.put(id, SOUP);
    w.slowLists = !drawn;
    const rows = [main.show(id)];
    await flush();
    main.leave();
    if (drawn) w.update();
    w.put(id, PIE); // the connection was down: nobody heard of it
    rows.push(project.show(id));
    await flush();
    await w.answerLists();
    typeNote(rows[1], 'Less salt');
    const before = drawn ? ['soup', 'pie'] : ['pie'];
    assert.deepEqual([dishes(), w.reads(id)], [before, 2]);
    w.slowLists = true;
    w.slow.add(id);
    reopened(main);
    await flush();
    await w.answerLists();
    assert.deepEqual([dishes(), w.reads(id)], [before, 3], 'the list alone mounts nothing of the body Main left with');
    assert.deepEqual([Boolean(rows[0].querySelector('form')), says(rows[0])], drawn ? [true, ''] : [false, LOADING]);
    if (lost) {
        await w.answer(id, busy);
        assert.deepEqual(offers(rows[0]), FAILED);
        assert.match(says(rows[0]), LOST);
        await press(rows[0], 'retry');
    }
    await w.answer(id);
    await w.answerLists();
    assert.deepEqual([dishes(), rows.map(noteOf)], [[...before, 'pie'], ['Less salt', 'Less salt']]);
    w.slowLists = false;
    w.slow.delete(id);
    const close = [() => main.cards.release(rows[0]), () => project.cards.release(rows[1])];
    (first === 'Main' ? close : close.reverse()).forEach((end) => end());
    const again = w.room().show(id);
    await flush();
    assert.equal(noteOf(again), 'Less salt');
    assert.equal(w.reads(id), lost ? 5 : 4);
});

onPage('Main left before its list answered and nothing changed: back, the form comes with the card\'s own answer, once', async (w) => {
    const id = 'card_form_as_it_was', main = w.room();
    w.tabs[2].render = FORM;
    w.put(id, SOUP);
    w.slowLists = true;
    const row = main.show(id);
    await flush();
    main.leave();
    w.slow.add(id);
    reopened(main);
    await flush();
    await w.answerLists();
    assert.deepEqual([dishes(), says(row)], [[], LOADING]);
    await w.answer(id);
    await w.answerLists();
    assert.deepEqual([dishes(), noteOf(row), says(row)], [['soup'], '', '']);
    assert.equal(w.reads(id), 2);
});

onPage('a declarative widget\'s mount names the revision of the body it is drawn from, the replacement\'s after it', async (w) => {
    const id = 'card_revision', room = w.room();
    w.put(id, SOUP);
    room.show(id);
    await flush();
    room.hear(w.put(id, PIE));
    await flush();
    assert.deepEqual([mounts.declared.map(({ options }) => [options.input.dish, options.card.revision]), w.reads(id)], [[['soup', 1], ['pie', 2]], 2]);
});

// The skill changed while the room was away, so its list is asked again; the drawn widget keeps running meanwhile.
const LISTENS = [['a Project back before its panel is laid out', (room) => room.backProject(false)],
    ['Main back with the skill\'s event kept', (room, w) => room.backMain(() => { w.event(room, 'aquarium'); return true; }), true]];
for (const [whose, back, event] of LISTENS) {
    // The running widget at the return: the list answers, the card has not. Nothing about it changes.
    const setUp = async (w, id, change, next) => {
        const room = w.room();
        w.put(id, OLD);
        const row = room.show(id);
        await flush();
        const frame = row.querySelector('iframe'), lists = w.lists();
        const now = () => [offers(row), says(row), row.querySelector('iframe') === frame, w.started('aquarium')];
        room.leave();
        change();
        if (next) w.put(id, next);
        w.slow.add(id);
        w.slowLists = true;
        back(room, w);
        await flush();
        await w.answerLists();
        assert.deepEqual([now(), w.reads(id)], [[LIVE, '', true, 1], 2], 'it runs on, and nothing starts');
        w.slowLists = false;
        return { room, row, now, asked: () => w.lists() - lists };
    };
    const at = whose.split(' ')[0];

    onPage(`${whose}, the skill updated and a replacement missed: the old widget runs until the new one is drawn, and never again`, async (w) => {
        const id = `card_updated_missed_${at}`, { row, asked } = await setUp(w, id, w.update, NEW);
        await w.answer(id);
        newOnly(w, row, 1);
        assert.deepEqual([mounts.frames.length, w.reads(id), asked()], [2, 2, 1]);
    });

    onPage(`${whose}, the skill updated, the card as it was: read again, it restarts once; a later live event restarts it at once`, async (w) => {
        const id = `card_updated_${at}`, { room, row, asked } = await setUp(w, id, w.update);
        await w.answer(id);
        assert.deepEqual([offers(row), w.started('aquarium'), mounts.frames.map(({ tab }) => tab.revision)], [LIVE, 2, ['1', '2']]);
        assert.deepEqual([w.reads(id), asked()], [2, 1]);
        w.update();
        w.event(room, 'aquarium');
        await flush();
        assert.deepEqual([offers(row), w.started('aquarium'), mounts.frames.at(-1).tab.revision, w.reads(id), asked()], [LIVE, 3, '3', 2, 2]);
    });

    onPage(`${whose}, the skill off: once the card is read it says so, and the return after the skill is on again brings it back`, async (w) => {
        const id = `card_off_${at}`, { tabs } = w, { room, row, asked } = await setUp(w, id, () => { w.tabs = []; });
        await w.answer(id);
        assert.deepEqual([offers(row), says(row), asked()], [RESTS, 'This skill is off.', 1]);
        room.leave();
        w.tabs = tabs;
        back(room, w);
        await flush();
        assert.deepEqual([offers(row), says(row), w.started('aquarium')], [RESTS, 'This skill is off.', 1]);
        await w.answer(id);
        assert.deepEqual([offers(row), says(row), w.started('aquarium'), w.reads(id), asked()], [LIVE, '', 2, 3, 2]);
    });

    if (!event) onPage(`${whose}, the skill updated and the card's read lost: the widget runs on, and restarts once when the card is read`, async (w) => {
        const id = `card_updated_lost_${at}`, { room, row, now, asked } = await setUp(w, id, w.update), running = now();
        await w.answer(id, busy);
        assert.deepEqual([now(), w.reads(id)], [running, 2]);
        room.leave();
        room.backQuietly(); // nothing was missed this time, and nobody has read the card yet
        await flush();
        assert.deepEqual([now(), w.reads(id)], [running, 2]);
        room.leave();
        room.backMain(() => false);
        await flush();
        assert.deepEqual([now(), w.reads(id)], [running, 3]);
        await w.answer(id);
        assert.deepEqual([offers(row), w.started('aquarium'), mounts.frames.at(-1).tab.revision, w.reads(id), asked()], [LIVE, 2, '2', 3, 1]);
    });

    // The return kept the skill's event, so a lost check is followed as a live event is: the card is read once more.
    if (event) for (const again of [false, true]) onPage(`${whose}, the skill updated and the card's read lost${again
        ? ', and the read after it too: the old version goes, Retry opens the new one'
        : ': it is read once more and the new version opens'}`, async (w) => {
        const id = `card_updated_lost_${at}_${again}`, { row, now, asked } = await setUp(w, id, w.update), running = now();
        await w.answer(id, busy);
        assert.deepEqual([now(), w.reads(id)], [running, 3], 'it runs on while the card is read once more');
        await w.answer(id, again ? busy : undefined);
        if (again) {
            assert.deepEqual([offers(row), w.started('aquarium'), w.reads(id), asked()], [FAILED, 1, 3, 1]);
            assert.match(says(row), LOST);
            w.slow.delete(id);
            await press(row, 'retry');
        }
        assert.deepEqual([offers(row), w.started('aquarium'), mounts.frames.at(-1).tab.revision, w.reads(id), asked()],
            [LIVE, 2, '2', ...(again ? [4, 2] : [3, 1])]);
    });
}

// A card at rest with Open is drawn, and its body may be the one a missed notice replaced.
const [byProject, byMain] = [(room) => room.backProject(), (room) => room.backMain(() => false)];
for (const [what, next, run, back] of [['replaced meanwhile', NEW, 'tram', byProject], ['as it was', null, 'aquarium', byProject],
    ['as it was, its list not asked again', null, 'aquarium', byMain]]) {
    onPage(`a place that frees up after a return goes to a waiting card ${what} only once the card is read`, async (w) => {
        const room = w.room(), ids = [1, 2, 3, 4].map((n) => `card_place_back_${what.length}_${n}`);
        ids.forEach((id) => w.put(id, OLD));
        const rows = ids.map((id) => room.show(id));
        await flush();
        const at = rows.findIndex((row) => offers(row).open), started = w.started(run);
        room.leave();
        if (next) w.put(ids[at], next);
        w.slow.add(ids[at]);
        back(room);
        await flush();
        await press(rows[(at + 1) % 4], 'close');
        assert.deepEqual([offers(rows[at]), says(rows[at]), w.started('aquarium')], [{ ...RESTS, open: true }, '', 3]);
        await w.answer(ids[at]);
        assert.deepEqual([offers(rows[at]), w.started(run) - started, w.started('aquarium') - 3], [LIVE, 1, next ? 0 : 1]);
        assert.deepEqual(ids.map(w.reads), [2, 2, 2, 2]);
    });

    if (back === byProject) for (const lost of [false, true]) onPage(`Open after a return, on a card ${what}, ${lost ? 'its check lost' : 'its check on the way'}: the card is read first, then runs`, async (w) => {
        const id = `card_open_back_${run}_${lost}`, room = w.room();
        w.put(id, OLD);
        const row = room.show(id);
        await flush();
        await press(row, 'close');
        room.leave();
        if (next) w.put(id, next);
        w.slow.add(id);
        byMain(room);
        await flush();
        if (lost) await w.answer(id, busy);
        assert.deepEqual([offers(row), says(row)], [{ ...RESTS, open: true }, ''], 'the check says nothing over a drawn card');
        await press(row, 'open');
        assert.deepEqual([offers(row), says(row), w.started('aquarium')], [RESTS, LOADING, 1]);
        await w.answer(id);
        assert.deepEqual([title(row), offers(row), w.started(run)], [(next || OLD).title, LIVE, next ? 1 : 2]);
        assert.deepEqual([w.reads(id), w.ledger().includes(`card:${id}`)], [lost ? 3 : 2, false]);
    });
}

onPage('Open on a card the return\'s checks have not reached yet reads it at once, and they do not read it again', async (w) => {
    const ids = ['first', 'last'].map((n) => `card_open_unreached_${n}`), room = w.room();
    ids.forEach((id) => w.put(id, OLD));
    const rows = ids.map((id) => room.show(id));
    await flush();
    await press(rows[0], 'close');
    room.leave();
    w.put(ids[0], NEW);
    ids.forEach((id) => w.slow.add(id));
    room.backMain(() => false);
    await flush();
    assert.deepEqual(ids.map(w.reads), [1, 2], 'one at a time, the latest first');
    await press(rows[0], 'open');
    assert.deepEqual([offers(rows[0]), says(rows[0]), ids.map(w.reads)], [RESTS, LOADING, [2, 2]]);
    await w.answer(ids[0]);
    await w.answer(ids[1]);
    newOnly(w, rows[0], 2);
    assert.deepEqual([offers(rows[1]), ids.map(w.reads)], [LIVE, [2, 2]]);
});

onPage('a return checks the cards near the view first, each group from the latest', async (w) => {
    const room = w.room(), ids = ['tank_1', 'tank_2', 'tank_3', 'tank_4', 'order_1', 'order_2'].map((n) => `card_near_${n}`);
    ids.forEach((id, at) => w.put(id, at < 4 ? OLD : form('Order'))); // components start nothing, wherever they are
    ids.forEach((id) => room.show(id));
    await flush();
    const before = w.calls.length;
    room.leave();
    byMain(room);
    await flush();
    assert.deepEqual(w.calls.slice(before), [3, 2, 1, 0, 5, 4].map((at) => `GET /api/cards/${ids[at]}`));
});

onPage('a list check on its way when the room comes back is asked again once the card is read', async (w) => {
    const id = 'card_check_under_way', room = w.room();
    w.put(id, OLD);
    const row = room.show(id);
    await flush();
    w.slowLists = true;
    w.update();
    w.event(room, 'aquarium');
    room.covered(true);
    w.put(id, NEW);
    w.slow.add(id);
    room.backMain(() => false); // the visit that asked for the list goes on
    await flush();
    await w.answerLists();
    assert.deepEqual([offers(row), w.started('aquarium'), w.reads(id)], [LIVE, 1, 2]);
    await w.answer(id);
    newOnly(w, row, 1);
    assert.equal(w.reads(id), 2);
});

onPage('a waiting card read while the feed scrolls starts when the feed rests', async (w) => {
    const frames = [], step = (n) => { for (; n > 0; n -= 1) frames.splice(0).forEach((run) => run()); };
    globalThis.requestAnimationFrame = (run) => frames.push(run);
    try {
        const room = w.room(), ids = [1, 2, 3, 4].map((n) => `card_scrolled_${n}`), feed = document.createElement('div');
        ids.forEach((id) => w.put(id, OLD));
        const rows = ids.map((id) => room.show(id));
        feed.append(...rows);
        await flush();
        const at = rows.findIndex((row) => offers(row).open);
        w.slow.add(ids[at]);
        room.cards.reconnect();
        await flush();
        await press(rows[(at + 1) % 4], 'close');
        feed.dispatch('wheel');
        await w.answer(ids[at]);
        step(3);
        assert.deepEqual([offers(rows[at]), w.started('aquarium')], [{ ...RESTS, open: true }, 3], 'no card changes its height mid-scroll');
        step(1);
        await flush();
        assert.deepEqual([offers(rows[at]), w.started('aquarium'), ids.map(w.reads)], [LIVE, 4, [2, 2, 2, 2]]);
    } finally { delete globalThis.requestAnimationFrame; }
});

onPage('Main and a Project back in one turn, the Project\'s read sent before the change both missed: neither starts the old widget', async (w) => {
    const id = 'card_back_together', main = w.room(), project = w.room();
    w.put(id, OLD);
    w.slowLists = true;
    const rows = [main.show(id)];
    await flush();
    main.leave();
    w.slow.add(id);
    rows.push(project.show(id));
    w.put(id, NEW);
    w.slowLists = false;
    project.cards.reconnect();
    reopened(main);
    await flush();
    await w.answer(id); // the Project's first read, which Main took
    assert.deepEqual([rows.map(offers), w.started('aquarium')], [[RESTS, RESTS], 0]);
    await w.answer(id); // the one GET sent since both came back
    assert.deepEqual([rows.map(title), rows.map(offers), w.started('aquarium'), w.started('tram')], [['Stop', 'Stop'], [LIVE, LIVE], 0, 2]);
    assert.equal(w.reads(id), 3);
});

onPage('Main back takes the Project\'s read of a replacement and its own check is lost: it says so with Retry, not loading for good', async (w) => {
    const id = 'card_back_joined_lost', main = w.room(), project = w.room();
    w.put(id, OLD);
    const rows = [main, project].map((room) => room.show(id));
    await flush();
    main.leave();
    w.slow.add(id);
    const notice = w.put(id, NEW);
    project.hear(notice);
    main.backMain(() => main.hear(notice));
    await flush();
    assert.deepEqual(rows.map(offers), [LIVE, LIVE]);
    await w.answer(id);
    assert.deepEqual([title(rows[0]), offers(rows[0]), says(rows[0]), offers(rows[1])], ['Stop', RESTS, LOADING, LIVE]);
    await w.answer(id, busy);
    assert.deepEqual(offers(rows[0]), FAILED);
    await press(rows[0], 'retry');
    await w.answer(id);
    assert.deepEqual([offers(rows[0]), w.started('aquarium'), w.started('tram')], [LIVE, 2, 2]);
    assert.equal(w.reads(id), 4);
});
