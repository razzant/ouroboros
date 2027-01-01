// A Project room that is left keeps its content while it leaves and stays whole while it is away (room_retire.js):
// out of the live instances, marked leaving and inert while its exit runs, then hidden and quiet but kept; back as the
// same room, its selection given back and its frames flowing again. Every visited room stays (parent decision
// 2026-11-04): only its project going away lets one go; its socket view carries only its own sends' custody while away.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chatLogThreadAccepts, chatThreadAccepts, durableChatMediaUrl } from '../modules/chat_activity.js';
import { createCatchUp, createHeldAdmission, createLookAway, createRoomHistoryReturn, createRoomRetirement, roomSocket, roomToolGaps } from '../modules/room_retire.js';
import { noteCardGap, owesToolProof } from '../modules/settled_card.js';

function room({ hidden = false, pending = false } = {}) {
    const page = { hidden, inert: false, dataset: {}, contains: (node) => node?.room === r };
    const r = { page, calls: [],
        leave() { this.calls.push('leave'); }, stay() { this.calls.push('stay'); }, destroy() { this.calls.push('destroy'); },
        closeTransient() { this.calls.push('transient'); }, hasPendingWork: () => pending,
        ws: { paused: false, pause() { this.paused = true; }, resume() { this.paused = false; } } };
    return r;
}

function world() {
    const instances = new Map();
    const cancelled = [];
    const rooms = createRoomRetirement({ instances, cancelPaint: (pid) => cancelled.push(pid) });
    return { instances, cancelled, rooms };
}

test('a room on screen leaves whole for its exit, then is kept away: hidden, quiet, not destroyed', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    assert.equal(w.instances.has('p1'), false);
    assert.equal(w.rooms.retiring.get('p1'), r);
    assert.deepEqual([r.page.inert, 'leaving' in r.page.dataset, r.calls, r.ws.paused], [true, true, ['transient', 'leave'], true],
        'another place replaced it: its reader closes and its playback pauses before it leaves');
    assert.deepEqual(w.cancelled, ['p1'], 'its history paint is cancelled');
    w.rooms.settle('p1', r);  // its exit has run
    assert.deepEqual([r.page.inert, 'leaving' in r.page.dataset, r.page.hidden], [false, false, true]);
    assert.deepEqual(r.calls, ['transient', 'leave'], 'still left: no stay, no destroy');
    assert.equal(w.instances.get('p1'), r, 'kept among the instances, away');
    assert.equal(w.rooms.retiring.size, 0);
    w.rooms.show('p1');
    assert.deepEqual([r.calls.at(-1), r.ws.paused], ['stay', false], 'back: it stays and hears its frames again');
});

test('back, a room takes the last census at once with its original dispatch order; a new room is not treated as back', () => {
    const instances = new Map();
    const census = { works: [] };
    const hydrated = [];
    const rooms = createRoomRetirement({ instances, latestSnapshot: () => ({ data: census, dispatchOrder: 37 }) });
    const r = room();
    r.hydrateStateSnapshot = (...args) => hydrated.push(args);
    instances.set('p1', r);
    rooms.show('p1');
    assert.deepEqual(hydrated, [], 'never away: nothing to catch up');
    rooms.putAway('p1');
    r.page.hidden = false;
    rooms.show('p1');
    assert.deepEqual(hydrated, [[census, 0, 37]]);
});

test('a delivery gap marks pre-gap and live cards, not cards born from post-gap reads', () => {
    const ws = { replayingGap: false }, cards = new Map([['a', { groupId: 'a' }], ['b', { groupId: 'b' }]]);
    let writes = 0;
    const notes = [];
    const gaps = roomToolGaps(ws, cards, (card, order) => notes.push([card.groupId, order]) > 0,
        mutate => { writes++; mutate(); }, () => false, () => new Map());
    const draw = (groupId, ...args) => {
        const card = { groupId };
        cards.set(groupId, card);
        gaps.created(card, ...args);
    };
    gaps.open(false);
    gaps.mark();  // losses known before retained frames paint
    ws.replayingGap = true;
    gaps.open(true);  // replay's open does not stamp it again
    const order = notes[0][1];
    draw('cold terminal', { stamp: { attempt: 1 } });
    draw('from replay', null);
    ws.replayingGap = false;
    draw('from covering response', null, order + 1);
    gaps.covered({ readOrder: order - 1 });  // a late response cannot close this episode
    assert.equal(gaps.recovering(), true);
    draw('from late pre-gap response', null, order - 1);
    draw('live while retrying', null);
    gaps.covered({ readOrder: order + 1, window: { truncated_by: ['chat_source_unavailable'] } },
        [{ task_id: 'from covering response', tool_evidence: { coverage: { shown: 0, matched: 0 } } }]);
    assert.equal(gaps.recovering(), true, 'nor can a page that left rows out');
    gaps.covered({ readOrder: order + 1 });
    assert.equal(gaps.recovering(), false);
    draw('after recovery', null);
    assert.equal(writes, 1);
    assert.deepEqual(notes.map(([card]) => card), ['a', 'b', 'from replay', 'from late pre-gap response', 'live while retrying']);
    assert.equal(new Set(notes.map(([, order]) => order)).size, 1);
});

// A newest page whose projection failed can draw a card without its task's journal: the page itself is that card's gap, in
// an open episode or outside one. It asks for nothing, and a card the page brought the journal of (no calls too) has none.
for (const during of [false, true]) test(`a degraded page marks the cards it drew without their journal (${during ? 'in' : 'outside'} a delivery gap)`, () => {
    const cards = new Map(), notes = [];
    let asked = 0;
    const gaps = roomToolGaps({ replayingGap: false }, cards, (card, order) => notes.push([card.groupId, order]) > 0,
        write => write(), (card, order) => notes.some(([id, at]) => id === card.groupId && at === order), () => new Map());
    if (during) gaps.open(true, () => { asked += 1; });
    const draw = (groupId, readOrder, ending) => { cards.set(groupId, { groupId }); gaps.created(cards.get(groupId), ending, readOrder); };
    const cut = { truncated_by: ['chat_projection_failed', 'progress_projection_failed'] };
    const read = 1e6, whole = { coverage: { shown: 0, matched: 0 } };
    const rows = [{ task_id: 'bare' }, { task_id: 'proven' }, { task_id: 'proven', tool_evidence: whole }, { task_id: 'ended' }];
    draw('bare', read); draw('proven', read); draw('ended', read, { stamp: {} });
    gaps.covered({ readOrder: read, window: cut }, rows);
    assert.deepEqual([notes, gaps.owing(), gaps.recovering()], [[['bare', read]], false, during]);
    draw('healthy', read + 1);
    gaps.covered({ readOrder: read + 1 }, [{ task_id: 'healthy' }]);
    draw('abandoned', read + 2);  // its page is never admitted
    gaps.covered({ readOrder: read + 3, window: cut }, rows);
    assert.deepEqual(notes, [['bare', read]], 'a page marks no card another read drew');
    assert.deepEqual([asked, gaps.owing(), gaps.recovering()], [0, false, false]);
});

// An older page, one around a task and a newest one that a later read outran draw cards too. Such a card without its
// journal is a minimum as well, and asks for nothing. The gap stays open: only the admitted newest page closes it.
test('a page that is not the admitted newest one marks the cards it drew without their journal and closes no gap', () => {
    const cards = new Map(), notes = [];
    let asked = 0;
    const gaps = roomToolGaps({ replayingGap: false }, cards, (card, order) => notes.push([card.groupId, order]) > 0,
        write => write(), (card, order) => notes.some(([id, at]) => id === card.groupId && at === order), () => new Map());
    gaps.open(true, () => { asked += 1; });
    const draw = (groupId, readOrder, ending) => { cards.set(groupId, { groupId }); gaps.created(cards.get(groupId), ending, readOrder); };
    const cut = { truncated_by: ['page', 'chat_projection_failed', 'progress_projection_failed'] }, read = 1e6;
    draw('healthy', read);
    gaps.covered({ readOrder: read, window: { truncated_by: ['page'] } }, [{ task_id: 'healthy' }], false);
    assert.deepEqual([notes, gaps.recovering()], [[], true], 'a whole page marks nothing');
    draw('bare', read + 1); draw('proven', read + 1); draw('ended', read + 1, { stamp: {} });
    gaps.covered({ readOrder: read + 1, window: cut }, [{ task_id: 'bare' },
        { task_id: 'proven', tool_evidence: { coverage: { shown: 0, matched: 0 } } }, { task_id: 'ended' }], false);
    assert.deepEqual([notes, asked, gaps.owing(), gaps.recovering()], [[['bare', read + 1]], 0, false, true]);
    gaps.covered({ readOrder: read + 2 });
    assert.equal(gaps.recovering(), false);
});

// Work a census lists as running before the page's first open is only remembered: the open that names a failed setup is
// owed its one read. A healthy open and the claim of that read let it go, and an open page remembers nothing by itself.
test('work seen running before the first open waits only for an open that names a failed setup, and within a bound', () => {
    const entry = (opened = false) => {
        const cards = new Map(), active = new Map();
        const gaps = roomToolGaps({ replayingGap: false, previouslyConnected: () => opened }, cards, () => false,
            write => write(), () => false, () => active);
        return { cards, gaps,
            lists(...ids) { active.clear(); for (const id of ids) active.set(id, { phase: 'working', tool_calls: 1 }); gaps.listed(); },
            open(failed) { opened = true; gaps.open(failed, () => {}); } };
    };
    // The census lists nothing any more, so an open that names a failure owes its read only to what was remembered.
    const remembers = e => { e.lists(); e.open(true); return e.gaps.owing(); };
    const failed = entry();
    failed.lists('a');
    assert.equal(failed.gaps.owing(), false, 'nothing is owed before the open');
    assert.equal(remembers(failed), true);
    assert.equal(failed.gaps.claim(), true);
    failed.lists('b');
    assert.equal(remembers(failed), false, 'the claim let it go, and later work is not kept');
    const healthy = entry();
    healthy.lists('a');
    healthy.open(false);
    assert.equal(remembers(healthy), false, 'a healthy open missed nothing');
    const mounted = entry(true);
    mounted.lists('a');
    assert.equal(remembers(mounted), false, 'a room mounted on an open page');
    // Even when 200 cards arrive, the missing one can be at either end of the outage. One read covers both orders.
    for (const bare of ['job-201', 'job-1']) {
        const outage = entry(), ids = Array.from({ length: 201 }, (_, i) => `job-${i + 1}`);
        for (const id of ids) outage.lists(id);
        for (const id of ids) if (id !== bare) outage.cards.set(id, {});
        assert.equal(remembers(outage), true, `${bare} is the one without a card`);
        assert.equal(outage.gaps.claim(), true);
        assert.equal(outage.gaps.claim(), false);
    }
});

// A first connection that failed while the room stayed (createRoomHistoryReturn): its opening over HTTP goes on alone, and
// one newest read follows it only for calls that still wait for proof: a card's (settled_card.js owesToolProof), or those
// of work a census has listed as running and the room has no card of.
test('after a failed first connection only calls still waiting for proof ask for a newest read, and once', async t => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const tick = () => new Promise(setImmediate);
    // The opening's read goes out between the failure and the socket (`sent`) and answers with `painted`; `setup` is what
    // the room is told in between. The page's first open says that an attempt before it `failed` (ws.js); a room mounted
    // after the failure never `heard` its close.
    const entry = ({ sent = true, failed = true, heard = failed, census = [], setup = () => {} } = {}) => {
        const cards = new Map(), active = new Map(census), reads = [], catchUp = createCatchUp(() => {});
        const ws = { replayingGap: false, previouslyConnected: () => up };
        const toolGaps = roomToolGaps(ws, cards, noteCardGap, write => write(), owesToolProof, () => active);
        let up = false, answer;
        const opening = new Promise(resolve => { answer = resolve; });
        const e = { reads, here: true, catchUp, toolGaps, active,
            draw(id = cards.size, ending) {
                const card = { root: { dataset: {} } };
                cards.set(id, card);
                toolGaps.created(card, ending);
                return card;
            },
            async painted() { answer(); await tick(); } };
        e.room = createRoomHistoryReturn({ ws, connected: () => up, isHidden: () => false, catchUp, toolGaps,
            profile: { refreshPreferences() {}, waitForHydrationWindow: async () => {}, awaitInitialHydration: () => opening },
            visit: () => () => e.here, inFlight: () => null, whenIdle: async () => {},
            read: async ({ whole, reason }) => {
                catchUp.stampRead(true);
                t.mock.timers.tick(300);  // a recovery still out by now says Updating…; the covering read never does
                reads.push([whole, reason, ...(catchUp.active ? ['Updating…'] : [])]);
            } });
        if (heard) assert.equal(e.room.disconnected(), false, 'no connection was lost');
        if (sent) catchUp.stampRead(true);
        setup(e);
        up = true;
        e.room.open({ previouslyConnected: false, ...(failed ? { failedSetup: true } : {}) }, false);
        return e;
    };
    const asked = async (arrange, options) => {
        const e = entry(options);
        arrange(e);
        await tick();
        assert.deepEqual(e.reads, [], 'the opening\'s own read goes first');
        await e.painted();
        return e.reads;
    };
    const once = [[true, 'reconnect']];
    assert.deepEqual(await asked(() => {}), [], 'a room of text');
    assert.deepEqual(await asked(e => { e.draw(); e.draw(); }), once, 'cards share the read');
    assert.deepEqual(await asked(e => { e.draw().finished = true; }), once, 'an ending is no proof');
    assert.deepEqual(await asked(e => { e.draw().root.dataset.portal = '1'; }), [], 'a portal says its census\'s count');
    assert.deepEqual(await asked(e => { e.draw(); e.catchUp.stampRead(true); }), once,
        'a newer read only asked for proves nothing: the reader may have dropped it (↓, then a scroll)');
    const landed = window => e => { e.draw(); e.toolGaps.covered({ readOrder: Infinity, window }); };
    assert.deepEqual(await asked(landed()), [], 'a newer page that landed covers the opening');
    assert.deepEqual(await asked(landed({ truncated_by: ['progress_source_unavailable'] })), once, 'one that left rows out does not');
    assert.deepEqual(await asked(e => { e.draw(); e.here = false; }), [], 'a room that was left reads on its return');
    assert.deepEqual(await asked(e => { e.draw(); }, { heard: false }), once, 'a room mounted after the failure hears of it from the open');
    const running = (tool_calls, row = {}) => ({ census: [['root', { phase: 'working', tool_calls, ...row }]] });
    assert.deepEqual(await asked(() => {}, running(2)), once, 'calls of running work without a card were missed');
    assert.deepEqual(await asked(() => {}, running(0)), once, 'the census counts delivered results: a first call still out says 0');
    assert.deepEqual(await asked(() => {}, running(0, { phase: 'budget_pausing' })), once, 'a pause asked for waits for that first call too');
    for (const phase of ['queued', 'preparing', 'finalizing', 'budget_paused'])
        assert.deepEqual(await asked(() => {}, running(0, { phase })), [], `${phase} work without calls has none out`);
    assert.deepEqual(await asked(() => {}, running(2, { phase: 'finalizing', late_work: { title: 'Answered' } })), [],
        'late work alone does not establish that its answer is on the newest page');
    assert.deepEqual(await asked(e => { e.draw('root').root.dataset.portal = '1'; }, running(2)), [], 'a portal of it says them');
    // Work seen running, by the open or a census since, may end unheard before that read goes out: the census then drops it
    // or lists only what followed its answer. Its missed calls stay to be read, unless a page has drawn its card since.
    const lists = (e, row) => { e.active.clear(); if (row) e.active.set('root', row); e.toolGaps.listed(); };
    assert.deepEqual(await asked(e => lists(e), running(2)), once, 'running at the gap, gone from the next census');
    assert.deepEqual(await asked(e => { lists(e, { phase: 'working', tool_calls: 0 }); lists(e); }), once, 'running in one census, gone from the next');
    assert.deepEqual(await asked(e => lists(e, { phase: 'finalizing', tool_calls: 2, late_work: { title: 'Answered' } }), running(2)), once,
        'running at the gap, answered since');
    assert.deepEqual(await asked(e => { e.draw('root', { stamp: {} }).finished = true; lists(e); }, running(2)), [], 'a page brought its ended card');
    // The same can happen before the open: with no socket the next census only replaces that work's row, or ends it. What an
    // earlier one showed running still counts at an open that names the failure. Its answer listed since, late work alone
    // and a healthy open run through Main (chat_reconnect_history.test.js, "Main without focus: work listed …").
    const runs = { phase: 'working', tool_calls: 2 }, answered = { phase: 'finalizing', tool_calls: 2, late_work: { title: 'Answered' } };
    const before = (...rows) => ({ setup: e => rows.forEach(row => lists(e, row)) });
    assert.deepEqual(await asked(() => {}, before(runs, null)), once, 'running before the open, gone by it');
    assert.deepEqual(await asked(() => {}, before({ phase: 'queued', tool_calls: 0 }, null)), [], 'work that had not begun');
    assert.deepEqual(await asked(e => { e.draw('root', { stamp: {} }).finished = true; }, before(runs, answered)), [],
        'a page brought the ended card of work seen before the open');
    // A card that had ended before the gap is not marked by it, but a wait its ending counts as an error may have settled.
    const waited = (fold, ending) => e => Object.assign(e.draw(undefined, ending), { finished: true, toolsGap: undefined,
        toolFold: { calls: new Map(), host: { waits: new Set(['w']) }, ...fold } });
    assert.deepEqual(await asked(waited()), once, 'the late result of a counted wait was missed');
    assert.deepEqual(await asked(waited({ calls: new Map([['w', { settlement: { status: 'error' } }]]) })), [], 'a settled one has none left');
    assert.deepEqual(await asked(waited({ coverageOrder: Infinity })), [], 'a read sent since has looked for it');
    // Without the ending's own list (an older count, or metrics that failed) the journal says which waits ended.
    const journal = settlement => ({ host: { errors: 1 }, calls: new Map([['w', { waitEnded: true, settlement }]]) });
    assert.deepEqual(await asked(waited(journal())), once, 'the late result of a wait only the journal names was missed');
    assert.deepEqual(await asked(waited(journal({ status: 'ok' }))), [], 'the journal has settled it');
    assert.deepEqual(await asked(waited({ ...journal(), host: { waits: new Set() } })), [], 'an ending that counted no wait says so');

    // A room that had read nothing by the open (Main covered from the start) lost those calls as well: its live card is a
    // minimum at once. Its first page is still to come and closes the gap, so nothing more is asked.
    const cold = entry({ sent: false }), early = cold.draw();
    assert.equal(cold.toolGaps.recovering(), true);
    assert.ok(early.toolsGap > 0, 'its count is a minimum');
    await cold.painted();
    assert.deepEqual(cold.reads, []);
    cold.toolGaps.covered({ readOrder: Infinity });
    assert.equal(cold.toolGaps.recovering(), false);

    // Nothing failed before a page's ordinary first open.
    for (const sent of [true, false]) {
        const plain = entry({ failed: false, sent }), card = plain.draw();
        await plain.painted();
        assert.deepEqual([plain.toolGaps.recovering(), card.toolsGap, plain.reads], [false, undefined, []]);
    }

    // Work that shows after the opening, drawn, only listed by the census, or drawn already ended by an older read with a
    // wait left open, asks then. With no covering answer, the next card does not ask again: the read stays owed to ↓ Retry.
    for (const show of [e => { e.draw(); e.draw(); }, e => { e.active.set('root', { tool_calls: 1 }); e.toolGaps.listed(); },
        waited({}, { stamp: {} })]) {
        const late = entry();
        await late.painted();
        assert.deepEqual(late.reads, []);
        show(late);
        await tick();
        assert.deepEqual(late.reads, once);
        late.draw();
        await tick();
        assert.deepEqual(late.reads, once);
        assert.equal(late.catchUp.retry, true);
    }

    // Main left before that read went out asks on its return, as quietly, and still owes it: a healthy return's check
    // owes nothing.
    const away = entry();
    away.draw();
    away.here = false;
    away.room.left(true);
    await away.painted();
    assert.deepEqual(away.reads, []);
    away.here = true;
    away.room.back();
    await tick();
    assert.deepEqual(away.reads, once);
    assert.equal(away.catchUp.retry, true);

    // A kept Project's return reads for itself: the work its frames show first does not replace that read, nor does later
    // work ask beside its Retry.
    const kept = entry();
    await kept.painted();
    kept.draw();
    kept.room.open({ previouslyConnected: true, resumed: true, deliveryGap: false }, false);
    await tick();
    kept.draw();
    await tick();
    assert.deepEqual(kept.reads, [[true, 'resume', 'Updating…']]);
    assert.equal(kept.catchUp.retry, true);

    // A connection lost before that asks through its own reconnect.
    const lost = entry();
    lost.draw();
    lost.room.disconnected();
    lost.room.open({ previouslyConnected: true }, false);
    await lost.painted();
    assert.deepEqual(lost.reads, [[true, 'reconnect', 'Updating…']]);
});

// A page asked for after the gap that leaves rows out marks the card it drew without a journal by its own order, not the
// gap's. That minimum takes the gap's one read only for work a census has listed as running, and until its journal is read.
test('a cut page\'s own minimum asks for the gap\'s read only for work a census listed as running', () => {
    const runs = { phase: 'working', tool_calls: 2 }, late = { ...runs, phase: 'finalizing', late_work: { title: 'Answered' } };
    const claims = (row, { journal = false, after = () => {} } = {}) => {
        const cards = new Map(), active = new Map(), card = { groupId: 'job', root: { dataset: {} } };
        const gaps = roomToolGaps({ replayingGap: false, previouslyConnected: () => true }, cards, noteCardGap, write => write(),
            owesToolProof, () => active);
        gaps.open(true, () => {});
        cards.set('job', card);
        gaps.created(card, undefined, Infinity);
        gaps.covered({ readOrder: Infinity, window: { truncated_by: ['progress_projection_failed'] } },
            journal ? [{ task_id: 'job', tool_evidence: { coverage: {} } }] : [], false);
        if (row) active.set('job', row);
        gaps.listed();
        after(card);
        return [gaps.claim(), gaps.claim()];
    };
    assert.deepEqual(claims(runs), [true, false], 'listed as running: one read, once');
    assert.deepEqual(claims(runs, { after: card => { card.finished = true; } }), [true, false], 'an ending since is no proof');
    assert.deepEqual(claims(), [false, false], 'the page alone');
    assert.deepEqual(claims(late), [false, false], 'late work alone');
    assert.deepEqual(claims(runs, { journal: true }), [false, false], 'a page that brought its journal');
    assert.deepEqual(claims(runs, { after: card => { card.root.dataset.portal = '1'; } }), [false, false], 'a portal says its census\'s count');
});

test('a room merely suspended (Main behind another place, a hidden window) keeps its reader and its playback', () => {
    const w = world();
    const main = room();
    w.rooms.suspend(main);
    assert.deepEqual([main.calls, main.ws.paused], [['leave'], true], 'quiet, but nothing it opened or plays is touched');
    w.rooms.restore(main);
    assert.deepEqual([main.calls.at(-1), main.ws.paused], ['stay', false]);
});

test('a project going away while its room leaves is let go once the exit settles, not kept hidden', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');     // closing the panel of a project being deleted …
    w.rooms.forget('p1');     // … and the registry's word arrives during its exit
    assert.equal(r.calls.includes('destroy'), false, 'still leaving: its exit runs first');
    w.rooms.settle('p1', r);
    assert.deepEqual([r.calls.at(-1), w.instances.has('p1')], ['destroy', false], 'its exit settled: let go');
    w.rooms.forget();
    assert.equal(r.calls.filter((c) => c === 'destroy').length, 1, 'once');
});

test('a room going away that holds work only it can finish is let go on a later read once that work has ended', () => {
    const w = world();
    let pending = true;
    const r = room();
    r.hasPendingWork = () => pending;
    w.instances.set('p1', r);
    w.rooms.putAway('p1');
    w.rooms.forget('p1');
    assert.equal(w.instances.get('p1'), r, 'its staged files or unsaved send keep it');
    pending = false;
    w.rooms.forget();  // the next projects read (app.js names the projects still deleting, here none new)
    assert.deepEqual([r.calls.at(-1), w.instances.has('p1')], ['destroy', false]);
});

test('a room shown again is wanted: an earlier going-away word no longer lets it go', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.forget('p1');  // the word arrives while it is on screen: nothing to let go yet
    assert.equal(w.instances.get('p1'), r);
    w.rooms.show('p1');    // the owner opens it again (the deletion was undone or refused)
    w.rooms.putAway('p1');
    w.rooms.forget();
    assert.deepEqual([w.instances.get('p1'), r.calls.includes('destroy')], [r, false]);
});

test('the registry retires a room kept away; only work only it can finish keeps it', () => {
    const w = world();
    const plain = room(), pending = room({ pending: true }), shown = room();
    w.instances.set('plain', plain); w.rooms.putAway('plain');
    w.instances.set('pending', pending); w.rooms.putAway('pending');
    w.instances.set('shown', shown);
    for (const pid of ['plain', 'pending', 'shown']) w.rooms.forget(pid);
    assert.deepEqual([...w.instances.keys()], ['pending', 'shown']);
    assert.equal(plain.calls.at(-1), 'destroy');
});

test('a hidden room has nothing to show leaving: it stays away as it is', () => {
    const w = world();
    const r = room({ hidden: true });
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    assert.equal(w.instances.get('p1'), r);
    assert.equal(w.rooms.retiring.size, 0);
    assert.equal(r.calls.includes('destroy'), false);
});

test('reopened during its exit it is the same room; a late put-away of a replaced room destroys only itself', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    w.rooms.settle('p1', undefined, false);  // reopened
    assert.equal(w.instances.get('p1'), r);
    assert.equal(r.calls.includes('destroy'), false);
    w.rooms.retire('p1');
    const next = room();
    w.instances.set('p1', next);  // a new room took its place meanwhile
    w.rooms.settle('p1', r);
    assert.deepEqual(r.calls.at(-1), 'destroy', 'the old room destroys itself');
    assert.equal(w.instances.get('p1'), next, 'the new room is untouched');
    w.rooms.settle('p1', r);
    assert.equal(r.calls.filter((c) => c === 'destroy').length, 1, 'once');
});

test('left, reopened and left again: the first exit ending late settles nothing, the second puts the room away', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    const [first] = w.rooms.exits();
    w.rooms.settle('p1', undefined, false);  // reopened during its exit …
    w.rooms.retire('p1');                     // … and left again
    const [second] = w.rooms.exits();
    assert.deepEqual([first[0], first[1], second[0], second[1]], ['p1', r, 'p1', r], 'the same room, leaving twice');
    w.rooms.settle(...first.slice(0, 2), true, first[2]);  // the first exit's motion ends during the second
    assert.equal(w.rooms.retiring.get('p1'), r, 'still leaving: its words stay while the second exit runs');
    assert.deepEqual([r.page.hidden, r.page.inert, 'leaving' in r.page.dataset], [false, true, true]);
    w.rooms.settle(...second.slice(0, 2), true, second[2]);
    assert.deepEqual([r.page.hidden, w.instances.get('p1')], [true, r], 'the second exit puts it away');
    assert.deepEqual(w.rooms.exits(), []);
});

test('every visited room stays away whole, however many: A→…→A returns the same room at once, none evicted', () => {
    const w = world();
    const visited = Array.from({ length: 24 }, (_, index) => [`p${index}`, room({ pending: index === 3 })]);
    for (const [pid, r] of visited) { w.instances.set(pid, r); w.rooms.putAway(pid); }
    assert.equal(w.instances.size, 24, 'stateless or not, no room is let go');
    assert.equal(visited.some(([, r]) => r.calls.includes('destroy')), false);
    assert.equal(visited[3][1].page.dataset.pendingWork, '1', 'one holding work only it can finish is marked');
    const [first, a] = visited[0];
    a.page.hidden = false;
    w.rooms.show(first);
    assert.deepEqual([w.instances.get(first), a.calls.at(-1), a.ws.paused], [a, 'stay', false], 'the same room, at once');
    // Only the registry's word that a project is going away lets a room go, never one holding work only it can finish.
    for (const [pid] of visited.slice(1, 5)) w.rooms.forget(pid);
    assert.deepEqual([1, 2, 3, 4].map((index) => visited[index][1].calls.includes('destroy')), [true, true, false, true]);
    assert.equal(w.instances.size, 21);
});

test("each room's own selection is kept when it leaves and given back when it returns", (t) => {
    const ranges = [];
    let selection = null;
    const previous = globalThis.document;
    globalThis.document = undefined;
    t.after(() => { globalThis.document = previous; });
    const doc = {
        getSelection: () => ({
            get rangeCount() { return selection ? 1 : 0; },
            get isCollapsed() { return !selection; },
            get anchorNode() { return selection?.start; },
            get focusNode() { return selection?.end; },
            getRangeAt: () => ({ startContainer: selection.start, startOffset: selection.from,
                endContainer: selection.end, endOffset: selection.to }),
            removeAllRanges: () => { selection = null; },
            addRange: (range) => { selection = range; ranges.push(range); },
        }),
        createRange: () => ({ setStart(node, offset) { this.start = node; this.from = offset; },
            setEnd(node, offset) { this.end = node; this.to = offset; } }),
    };
    const w = world();
    const a = room(), b = room();
    for (const r of [a, b]) r.page.ownerDocument = doc;
    const inA = { room: a, isConnected: true }, inB = { room: b, isConnected: true };
    w.instances.set('a', a);
    selection = { start: inA, from: 2, end: inA, to: 9 };  // the owner selects in A …
    w.rooms.putAway('a');
    w.instances.set('b', b);
    selection = { start: inB, from: 0, end: inB, to: 4 };  // … then something else in B
    w.rooms.putAway('b');
    assert.equal(a.keptRanges.length, 1);
    w.rooms.show('a');
    w.rooms.restoreSelection(a);
    assert.deepEqual([selection.start, selection.from, selection.end, selection.to], [inA, 2, inA, 9], 'A gets its own back');
    w.rooms.show('b');
    w.rooms.restoreSelection(b);
    assert.deepEqual([selection.start, selection.from, selection.to], [inB, 0, 4], 'and B its own');
    assert.equal(w.instances.size, 2, 'both rooms stay');
});

test('a covered room is told once, at its root: it lives on with its Find open, and its selection waits for the cover to lift', () => {
    const w = world(), r = room(), heard = [], words = { room: r };
    let selected = { rangeCount: 1, isCollapsed: false, anchorNode: words, focusNode: words,
        getRangeAt: () => ({ startContainer: words, startOffset: 2, endContainer: words, endOffset: 9 }) };
    r.page.ownerDocument = { getSelection: () => selected };
    r.page.dispatchEvent = ({ type, bubbles }) => heard.push([type, bubbles, 'covered' in r.page.dataset, r.keptRanges?.length]);
    r.search = { close: () => r.calls.push('find closed') };
    w.instances.set('p1', r);
    const press = () => w.rooms.forgetShownSelections();  // an ordinary press anywhere on the page
    w.rooms.cover(r, false);
    assert.deepEqual(heard, [], 'nothing lay over it');
    w.rooms.cover(r, true);
    w.rooms.cover(r, true);
    assert.deepEqual([heard.splice(0), r.calls, r.ws.paused], [[['ouro:room-covered', true, true, 1]], [], false]);
    selected = null;  // what covers the room took the focus: a selection ends with it in WebKit
    press();
    w.rooms.cover(r, false);
    assert.deepEqual(heard, [['ouro:room-covered', true, false, 1]], 'a press in what covers it took nothing of it');
    press();
    assert.equal(r.keptRanges, null, 'in a room nothing covers a press ends it');
    w.rooms.cover(undefined, true);  // no Project is open
});

test('a room away hears only its own sends\' custody; back, it hears everything and catches up as after a reconnect', () => {
    const listeners = new Map();
    let connected = true;
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => connected, send: (frame) => ({ status: 'sent', frame }), ws: { readyState: 1 },
    };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'log', 'outbound_sent', 'outbound_dropped', 'open', 'close']) {
        socket.on(event, (msg) => heard.push([event, msg]));
    }
    const count = () => [...listeners.values()].reduce((total, set) => total + set.size, 0);
    assert.equal(count(), 6);
    socket.pause();
    assert.equal(count(), 4, 'away, only custody listens: chat (filtered), outbound_sent, outbound_dropped, close');
    assert.equal(socket.isConnected(), false, 'and the room treats its live facts as not current');
    ws.emit('log', { data: {} });
    ws.emit('chat', { role: 'assistant', content: 'later' });
    ws.emit('chat', { role: 'user', client_message_id: 'm1' });
    ws.emit('chat', { role: 'system', system_type: 'initialization_notice' });
    // A task's incident still reaches it (it toasts, chat.js); its ordinary progress does not.
    ws.emit('chat', { role: 'system', is_progress: true, task_id: 't1', task_incident: 'deadline' });
    ws.emit('chat', { role: 'assistant', is_progress: true, task_id: 't1', content: 'narration' });
    ws.emit('chat', { role: 'system', task_incident: 'deadline' });  // not raised in a task's progress
    ws.emit('outbound_sent', { clientMessageId: 'm1' });
    ws.emit('outbound_dropped', { clientMessageId: 'm2' });
    ws.emit('close');  // a disconnect puts the room's unsaved sends in doubt; chat.js draws it on the return
    ws.emit('open', { previouslyConnected: true });  // the real socket reconnects while the room is away
    assert.deepEqual(heard.map(([event, msg]) => [event, msg?.role || msg?.clientMessageId || '']),
        [['chat', 'user'], ['chat', 'system'], ['chat', 'system'], ['outbound_sent', 'm1'], ['outbound_dropped', 'm2'], ['close', '']]);
    assert.equal(heard[2][1].task_incident, 'deadline');
    heard.length = 0;
    socket.resume();
    assert.equal(count(), 6);
    assert.deepEqual(heard, [['open', { previouslyConnected: true, resumed: true }]], 'back: one catch-up shared with the return paint');
    ws.emit('log', { data: {} });
    assert.equal(heard.at(-1)[0], 'log');
    assert.equal(socket.send({ type: 'chat' }).status, 'sent');
    assert.equal(socket.ws.readyState, 1);
    // Away while the socket is down: back, it waits for the real open instead of claiming one. The socket's own
    // observation reaches the room only while it is back, as its other live facts do.
    socket.pause();
    connected = false;
    ws.serverAnswersWhileDown = () => true;
    assert.equal(socket.serverAnswersWhileDown(), false, 'away, the room claims nothing about the socket');
    heard.length = 0;
    socket.resume();
    assert.equal(socket.serverAnswersWhileDown(), true);
    assert.deepEqual(heard, []);
    ws.emit('open', { previouslyConnected: true });
    assert.deepEqual(heard.map(([event]) => event), ['open']);
});

test('a catch-up read still out after its bound is said once and unsaid when it settles; a room leaving says nothing', async () => {
    const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    let changes = 0;
    const catchUp = createCatchUp(() => { changes += 1; }, 20);
    catchUp.begin(() => true);
    catchUp.end();  // settled within the bound: no Updating at all
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [false, 0]);
    catchUp.begin(() => true);
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [true, 1], 'still out after the bound: said');
    catchUp.end();
    assert.deepEqual([catchUp.active, changes], [false, 2], 'settled: unsaid');
    catchUp.end();
    assert.equal(changes, 2, 'an end with nothing said changes nothing');
    catchUp.begin(() => false);  // the room left before the bound
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [false, 2]);
    catchUp.begin(() => true);
    await wait(40);
    catchUp.cancel();  // leaving: its return reads, and says so, anew
    assert.deepEqual([catchUp.active, changes], [false, 3]);
    catchUp.begin(() => true);
    catchUp.cancel();
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [false, 3], 'a cancelled bound never fires');
});

test('a return\'s read is the one ↓ waits for while it is out; an earlier read\'s end or a room leaving clears nothing newer', () => {
    const catchUp = createCatchUp(() => {}, 20);
    assert.equal(catchUp.reading, null, 'an opening room is back from nowhere');
    const first = Promise.resolve(), second = Promise.resolve();
    catchUp.begin(() => true, first);
    assert.equal(catchUp.reading, first, 'out from the return on, before any request');
    catchUp.begin(() => true, second);  // the socket closed and opened again before it settled
    catchUp.end(first);
    assert.equal(catchUp.reading, second, 'an earlier read settling changes nothing');
    catchUp.end(second);
    assert.equal(catchUp.reading, null, 'settled, failed or not: the room holds what it has and says so');
    catchUp.begin(() => true, first);
    catchUp.cancel();  // the room left
    assert.equal(catchUp.reading, null);
    catchUp.end(first);
    assert.equal(catchUp.reading, null);
});

test('catch-up retry requires an attempted unconfirmed read, not a bare absence', () => {
    const catchUp = createCatchUp(() => {});
    catchUp.confirmWindow({ recentVersion: 1 });
    catchUp.cancel(1);
    assert.equal(catchUp.owed, true);
    assert.equal(catchUp.retry, false);
    const read = Promise.resolve();
    catchUp.begin(() => true, read, 1);
    assert.equal(catchUp.retry, false, 'a pending attempt is not a failure');
    catchUp.cancel(1);
    assert.equal(catchUp.retry, true, 'a started catch-up interrupted by disconnect is retryable');
    catchUp.confirmWindow({ recentVersion: 2 });
    assert.equal(catchUp.retry, false);
    catchUp.cancel(3);
    catchUp.confirmWindow({ recentVersion: 3 });
    assert.equal(catchUp.retry, true, 'a response begun before the latest absence confirms nothing');
    catchUp.confirmWindow({ recentVersion: 4 });
    catchUp.begin(() => true, read, 4);
    catchUp.end(read);
    assert.equal(catchUp.retry, true, 'a completed catch-up without confirmation failed');
    catchUp.confirmWindow({ recentVersion: 5 });
    assert.equal(catchUp.retry, false);
});

test('catch-up is owed from absence through failure, and only a read begun after it confirms the present', () => {
    const catchUp = createCatchUp(() => {});
    assert.equal(catchUp.owed, false);
    catchUp.cancel(5);
    assert.equal(catchUp.owed, true, 'before begin, the retained window is already unconfirmed');
    catchUp.confirmWindow({ recentVersion: 5 });
    assert.equal(catchUp.owed, true, 'an interrupted read may still return, but predates the absence');
    const read = Promise.resolve();
    catchUp.begin(() => true, read, 5);
    catchUp.end(read);
    assert.equal(catchUp.owed, true, 'settled, including failure, is not confirmation');
    catchUp.confirmWindow({ recentVersion: 6 });
    assert.equal(catchUp.owed, false);
    catchUp.cancel(7);
    catchUp.end(read);
    catchUp.confirmWindow({ recentVersion: 6 });
    assert.equal(catchUp.owed, true, 'a repeated disconnect cannot inherit an earlier success');
    catchUp.confirmWindow({ recentVersion: 8 });
    assert.equal(catchUp.owed, false);
});

test('a newest read that failed part-way discharges no absence; one bounded only by its page does', () => {
    const catchUp = createCatchUp(() => {});
    catchUp.cancel(5);
    catchUp.confirmWindow({ recentVersion: 6, window: { complete: false, truncated_by: ['quota', 'chat_projection_failed'] } });
    assert.equal(catchUp.owed, true, 'the rows after a projection fault are missing: this is not the present');
    catchUp.confirmWindow({ recentVersion: 7, window: { complete: false, truncated_by: ['progress_projection_failed'] } });
    catchUp.confirmWindow({ recentVersion: 8, reason_code: 'history_source_unavailable', window: { complete: false } });
    assert.equal(catchUp.owed, true);
    catchUp.confirmWindow({ recentVersion: 9, window: { complete: false, truncated_by: ['quota'] } });
    assert.equal(catchUp.owed, false, 'a whole read bounded by its page is current');
});

test('a partial newest read owes repair even without an absence; a later whole read settles it', () => {
    const catchUp = createCatchUp(() => {});
    assert.equal(catchUp.confirmWindow({ recentVersion: 1, window: { truncated_by: ['quota', 'chat_projection_failed'] } }), false);
    assert.equal(catchUp.owed, true, 'partial data must not become a reusable present');
    catchUp.confirmWindow({ recentVersion: 1 });
    assert.equal(catchUp.owed, true, 'only a newer read can repair it');
    assert.equal(catchUp.confirmWindow({ recentVersion: 2, window: { truncated_by: ['quota'] } }), true);
    assert.equal(catchUp.owed, false);
});

test('settling waits out each catch-up read a reconnect begins meanwhile, and stops for a room no longer current', async () => {
    const catchUp = createCatchUp(() => {}, 20);
    const opens = [];
    // As chat.js `open` does: a read's own settling ends its feedback before its promise answers.
    const read = () => { const promise = new Promise(resolve => opens.push(resolve)).then(() => catchUp.end(promise)); return promise; };
    const first = read();
    catchUp.begin(() => true, first);
    let settled = false;
    void catchUp.settled(() => true).then(() => { settled = true; });
    catchUp.begin(() => true, read());  // the socket closed and opened again before the first read answered
    opens[0]();
    await new Promise(setImmediate);
    assert.equal(settled, false, 'the later reconnect\'s read decides');
    opens[1]();
    await new Promise(setImmediate);
    assert.equal(settled, true);
    let current = true, stopped = false;
    catchUp.begin(() => true, read());
    void catchUp.settled(() => current).then(() => { stopped = true; });
    catchUp.begin(() => true, read());
    current = false;
    opens[2]();
    await new Promise(setImmediate);
    assert.equal(stopped, true, 'a read still out keeps no one waiting who left');
});

test("a room's socket view carries the page's profile proofs, the saved-preview permission included, also while away", () => {
    let canShow = true, foreign = false;
    const ws = {
        on: () => () => {}, isConnected: () => true, send: () => ({ status: 'sent' }), ws: { readyState: 1 },
        canShowSavedProfile: () => canShow, foreignProfile: () => foreign, servingProfileScope: () => 'scope-1',
    };
    const socket = roomSocket(ws);
    assert.equal(socket.canShowSavedProfile(), true, 'the page socket may paint the saved preview: so may the room');
    assert.equal(socket.foreignProfile(), false);
    assert.equal(socket.servingProfileScope(), 'scope-1');
    socket.pause();
    assert.equal(socket.canShowSavedProfile(), true, "away, the proof is the page's and is not paused");
    canShow = false;  // e.g. a disconnect the current socket has not yet re-proven, the profile still the same
    assert.equal(socket.canShowSavedProfile(), false, 'a page socket that may not paint keeps the room from painting');
    assert.equal(socket.foreignProfile(), false, 'the two proofs are independent');
    socket.resume();
    assert.equal(socket.canShowSavedProfile(), false, 'back, the same room still follows the page socket');
    canShow = true;
    assert.equal(socket.canShowSavedProfile(), true, 'and paints again once the page socket permits it');
    foreign = true;
    assert.equal(socket.foreignProfile(), true);
    assert.equal(roomSocket({ on: () => () => {} }).canShowSavedProfile(), false, 'a socket without the proof permits nothing');
});

// Owner 2026-12-10: a room in a hidden window keeps what it hears undrawn and gives it to its handlers, in order, when
// shown. Its sends' outcome comes at once; a close drops what was kept (its reconnect reads that gap); past the bound it
// keeps what fit and reads the rest on its return.
test('a room in a hidden window keeps its frames for its return, its sends\' outcome heard at once', () => {
    const listeners = new Map();
    let connected = true;
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => connected, send: () => ({ status: 'sent' }), ws: { readyState: 1 }, servingProfileScope: () => scope,
    };
    let scope = 'scope-a';
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'log', 'outbound_sent', 'close', 'open']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));
    socket.hold();
    assert.equal(socket.holding, true);
    assert.equal(socket.isConnected(), true, 'a held room is live, not away');
    ws.emit('chat', { n: 1 }); ws.emit('log', { n: 2 }); ws.emit('outbound_sent', { n: 3 }); ws.emit('chat', { n: 4 });
    assert.deepEqual(heard, [['outbound_sent', 3]], 'only the send\'s outcome is heard while hidden');
    socket.release();
    assert.deepEqual(heard.slice(1), [['chat', 1], ['log', 2], ['chat', 4]], 'shown: what it kept, in order, at once');
    ws.emit('chat', { n: 5 });
    assert.deepEqual(heard.at(-1), ['chat', 5], 'and live again');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 6 }); ws.emit('close'); connected = false; ws.emit('chat', { n: 7 });
    connected = true; ws.emit('open', { n: 8 });
    socket.release();
    assert.deepEqual(heard, [['close', ''], ['chat', 7], ['open', 8]], 'a close drops what came before it; its reconnect reads that');

    heard.length = 0;
    socket.hold();
    for (let n = 0; n < 501; n += 1) ws.emit('chat', { n });
    socket.release();
    assert.deepEqual(heard, [...Array.from({ length: 500 }, (_, n) => ['chat', n]), ['open', '']],
        'its bound of frames kept, in order; the one past it is read on its return');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 9 });
    socket.pause();
    socket.resume();
    assert.deepEqual(heard, [['open', '']], 'put away meanwhile, its return reads as from away; nothing kept is drawn');
    assert.equal(socket.holding, false);

    // A page no profile serves yet (ws.js: '' until `connection_profile`): live, its frames pass as before; kept, '' proves
    // nothing, so its return reads instead of replaying them.
    heard.length = 0;
    scope = '';
    ws.emit('chat', { n: 10 });
    socket.hold();
    ws.emit('chat', { n: 11 });
    socket.release();
    assert.deepEqual(heard, [['chat', 10], ['open', '']], 'live: drawn; kept unscoped: read on return');

    // The host's echo of a sent row, or its refusal, is settled the moment it comes (`receipt`), whatever a close or the
    // bound then does to what was kept; the row itself is drawn on return like any other, and another kind waits.
    scope = 'scope-a';
    heard.length = 0;
    const receipts = [];
    socket.hold(() => true, (msg) => receipts.push(msg.n));
    ws.emit('chat', { n: 12, role: 'user' });
    ws.emit('chat', { n: 13, role: 'system', system_type: 'initialization_notice' });
    ws.emit('chat', { n: 14, role: 'assistant' });
    assert.deepEqual([receipts, heard], [[12, 13], []], 'settled at once, nothing drawn');
    ws.emit('close');
    socket.release();
    assert.deepEqual([receipts, heard], [[12, 13], [['close', '']]], 'a close drops what was kept, not what was settled');
});

// The page socket gives each frame to `message` and its typed subscribers (ws.js). A held room needs only the typed
// route, once per frame before weighing it; it never subscribes to the widget relay. A frame from a
// socket or serving profile other than the one it is shown on is never given to it; that gap is read on return.
test('a held room listens once per typed event, skips the relay and gives nothing of an earlier socket or profile', (t) => {
    const listeners = new Map();
    let scope = 'scope-a';
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => scope,
    };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'chat', 'message', 'open']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));
    const asked = [];
    let weighed = 0;
    const frame = (n, room) => ({ n, room, toJSON() { weighed += 1; return { n, room }; } });
    const both = (msg) => { ws.emit('message', msg); ws.emit('chat', msg); };
    socket.hold((event, msg) => { asked.push([event, msg.n]); return event !== 'message' && msg.room === 'mine'; });
    assert.deepEqual([listeners.get('chat').size, listeners.get('message').size], [1, 0]);
    const microtasks = t.mock.method(globalThis, 'queueMicrotask', () => {});
    for (let n = 0; n < 600; n += 1) both(frame(n, 'other'));
    both(frame(600, 'mine'));
    assert.equal(microtasks.mock.callCount(), 0, 'gone rooms schedule no per-frame deduplication jobs');
    microtasks.mock.restore();
    assert.equal(asked.length, 601, 'one typed question per frame, never per subscriber');
    assert.equal(weighed, 1, 'only the frame it keeps is weighed, once');
    socket.release();
    assert.deepEqual(heard, [['chat', 600], ['chat', 600]], 'its own frame, to each subscriber, past 600 of another room');
    assert.deepEqual([listeners.get('chat').size, listeners.get('message').size], [2, 1]);

    heard.length = 0;
    socket.hold((event) => event !== 'message');
    both(frame(1, 'mine'));
    ws.ws = { id: 2 };  // a new socket whose close this room did not hear
    both(frame(2, 'mine'));
    socket.release();
    assert.deepEqual(heard, [['chat', 2], ['chat', 2], ['open', '']], 'the earlier socket\'s frame is a gap, read on return');

    heard.length = 0;
    socket.hold((event) => event !== 'message');
    both(frame(3, 'mine'));
    scope = 'scope-b';  // the serving profile changed
    socket.release();
    assert.deepEqual(heard, [['open', '']], 'a frame of another serving profile is never given to the room');

    // A frame kept with no socket to prove it (none open yet, or one gone): no proof matches nothing, read on return.
    heard.length = 0;
    socket.hold((event) => event !== 'message');
    ws.ws = null;
    both(frame(4, 'mine'));
    socket.release();
    ws.ws = { id: 3 };
    assert.deepEqual(heard, [['open', '']], 'a frame of no proven socket is never given to the room');
});

// The page socket's real handshake (ws.js): `connect` empties the serving scope, `open` comes under it, and the core's
// `connection_profile` (its first frame) sets it before any other frame passes. A room in a hidden window across a
// reconnect gives its handlers that open first, then the profile and what came after it: one open, one read. A frame
// kept before the profile was known is uncertain once a scope serves; past the bound the open and profile stay with
// what fit before it.
test('a held room replays a reconnect in its true order and hears one open, however much it could not keep', () => {
    const listeners = new Map();
    let scope = 'scope-a', foreign = false;
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => scope, foreignProfile: () => foreign,
    };
    const reconnect = (id) => { ws.emit('close'); ws.ws = { id }; scope = ''; ws.emit('open', { n: 'open' }); };
    const profile = (next) => { scope = next; ws.emit('connection_profile', { n: 'profile' }); };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'close', 'open', 'connection_profile']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));

    socket.hold();
    ws.emit('chat', { n: 1 });
    reconnect(2);
    profile('scope-a');
    ws.emit('chat', { n: 2 });
    assert.deepEqual(heard, [['close', '']], 'hidden, only the close is heard');
    assert.equal(socket.release(), true, 'the room heard an open');
    assert.deepEqual(heard.slice(1), [['open', 'open'], ['connection_profile', 'profile'], ['chat', 2]],
        'the open under the empty scope first, then its profile and what came after it');

    heard.length = 0;
    socket.hold();
    reconnect(3);
    ws.emit('chat', { n: 3 });  // before the profile: no scope proves it
    profile('scope-a');
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, [['close', ''], ['open', 'open'], ['connection_profile', 'profile']],
        'a frame from before the profile is not given; the socket\'s own open reads it, and no second open follows');

    heard.length = 0;
    socket.hold();
    reconnect(4);
    profile('scope-a');
    for (let n = 0; n < 501; n += 1) ws.emit('chat', { n });
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, [['close', ''], ['open', 'open'], ['connection_profile', 'profile'],
        ...Array.from({ length: 498 }, (_, n) => ['chat', n])], 'past its bound it keeps the open and profile, in order, with what fit, and hears one open');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 5 });
    assert.equal(socket.release(), false, 'a healthy return hears no open');
    assert.deepEqual(heard, [['chat', 5]]);

    heard.length = 0;
    socket.hold();
    reconnect(5);
    foreign = true;  // ws.js reloads the page for another profile
    profile('scope-b');
    assert.equal(socket.release(), false);
    assert.deepEqual(heard, [['close', '']], 'another profile is given nothing, not even an open');
});

// The room's own routing (chat.js): a card or question it kept during one hold is its own in that hold only; a
// question state it shows not is owed to one state read on return.
test('a hidden window\'s admission remembers what it kept for that hold alone', () => {
    const listeners = new Map();
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => 'scope-a',
    };
    const held = createHeldAdmission({ feed: { querySelectorAll: () => [] }, thread: () => true, log: () => true, showsQuestion: () => false });
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['quiz', 'quiz_state']) socket.on(event, (msg) => heard.push(event));
    const question = { task_id: 't', quiz_id: 'q' };
    socket.hold(held.admits);
    ws.emit('quiz', { ...question, quiz: { quiz_id: 'q' } });
    ws.emit('quiz_state', { ...question, state: 'answered' });
    socket.release();
    assert.deepEqual(heard, ['quiz', 'quiz_state'], 'a state of a question it kept is kept with it');
    assert.equal(held.owed(), false);

    heard.length = 0;
    socket.hold(held.admits);
    ws.emit('quiz', { ...question, quiz: { quiz_id: 'q' } });
    socket.pause();  // the room left while hidden: what it kept goes, and what it knew of it
    socket.resume();
    heard.length = 0;
    socket.hold(held.admits);
    ws.emit('quiz_state', { ...question, state: 'closed' });
    socket.release();
    assert.deepEqual(heard, [], 'a later hold does not know the earlier one\'s question');
    assert.equal(held.owed(), true, 'its state is owed to one read on return');
    assert.equal(held.owed(), false);
});

// The page's one socket as the tests below drive it (ws.js: every frame to each subscriber of its type).
function pageWs() {
    const listeners = new Map();
    return {
        listeners,
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => 'scope-a',
    };
}
const word = (msg) => msg?.n ?? (msg?.resumed ? 'resumed' : '');

test('a throwing replay subscriber leaves a recovery gap and cannot interrupt the remaining deliveries', (t) => {
    const ws = pageWs(), socket = roomSocket(ws), heard = [];
    const diagnostic = t.mock.method(console, 'warn', () => {});
    const privateText = 'private frame body';
    socket.on('chat', (msg) => {
        if (msg.content) throw new Error(msg.content);
        heard.push(['primary', msg.n]);
    });
    socket.on('chat', (msg) => heard.push(['peer', msg.n]));
    socket.on('quiz', (msg) => heard.push(['quiz', msg.n]));
    socket.on('open', (msg) => heard.push(['open', word(msg)]));
    socket.hold();
    ws.emit('chat', { n: 1, content: privateText });
    ws.emit('chat', { n: 2 });
    ws.emit('quiz', { n: 3 });
    assert.equal(socket.release(), true, 'the replay gap triggered the ordinary recovery open');
    assert.deepEqual(heard, [['peer', 1], ['primary', 2], ['peer', 2], ['quiz', 3], ['open', 'resumed']]);
    assert.equal(socket.release(), false, 'a drained hold does not replay or recover again');
    ws.emit('chat', { n: 4 });
    assert.deepEqual(heard.slice(-2), [['primary', 4], ['peer', 4]], 'the room listens live again');
    assert.equal(diagnostic.mock.callCount(), 1);
    const [label, ...details] = diagnostic.mock.calls[0].arguments;
    assert.ok(typeof label === 'string' && !label.includes(privateText));
    assert.deepEqual(details, [{ failures: 1 }]);
});

test('a failed held open cannot stand for history recovery', (t) => {
    const ws = pageWs(), socket = roomSocket(ws), heard = [];
    t.mock.method(console, 'warn', () => {});
    socket.on('open', (msg) => {
        if (!msg.resumed) throw new Error('failed to set up a read');
        heard.push('recovery');
    });
    socket.on('chat', () => heard.push('chat'));
    socket.hold();
    ws.emit('open', { previouslyConnected: true });
    ws.emit('chat', {});
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, ['chat', 'recovery']);
});

test('a failed grouped draw leaves one recovery after the delivered frames', (t) => {
    const ws = pageWs(), socket = roomSocket(ws), heard = [];
    const warn = t.mock.method(console, 'warn', () => {});
    socket.on('chat', msg => heard.push(msg.n));
    socket.on('open', msg => heard.push(word(msg)));
    socket.hold();
    ws.emit('chat', { n: 1 });
    ws.emit('chat', { n: 2 });
    assert.equal(socket.release(false, replay => { replay(); throw new Error('timeline draw failed'); }), true);
    assert.deepEqual(heard, [1, 2, 'resumed']);
    assert.equal(warn.mock.callCount(), 1);
    assert.equal(socket.release(), false);
});

// Main left for Settings or covered by a Project used to wait for a fresh read. Away it now keeps what it
// would draw, as in a hidden window, and says it is away all the same.
test('Main away keeps what it would draw and hears its custody at once; back, it is owed no open', () => {
    const ws = pageWs();
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'log', 'outbound_sent', 'open', 'close', 'card_state']) socket.on(event, (msg) => heard.push([event, word(msg)]));
    const receipts = [];
    socket.pause(() => true, (msg) => receipts.push(msg.n));
    assert.deepEqual([socket.paused, socket.holding, socket.isConnected()], [true, true, false],
        'away as before (app.js reads `paused`, the room no live fact), and keeping');
    ws.emit('chat', { n: 1, role: 'assistant' });
    ws.emit('chat', { n: 2, role: 'user' });
    ws.emit('chat', { n: 3, role: 'system', is_progress: true, task_incident: 'deadline' });
    ws.emit('log', { n: 4, data: {} });
    ws.emit('outbound_sent', { n: 5 });
    ws.emit('card_state', { n: 6 });
    socket.hold();  // a return while hidden arms its hold (chat.js `stay`): the one it has goes on
    assert.deepEqual(heard, [['chat', 2], ['chat', 3], ['outbound_sent', 5]], 'its custody at once (it toasts, settles), nothing drawn');
    assert.deepEqual(receipts, [], 'away, its custody settles its echo: the receipt is not asked again');
    heard.length = 0;
    socket.resume();
    assert.deepEqual([socket.paused, socket.holding, heard], [false, true, []], 'back: no open, its frames wait for the release');
    assert.equal(socket.release(), false, 'a whole keep is a healthy return');
    assert.deepEqual(heard, [['chat', 1], ['chat', 2], ['chat', 3], ['log', 4], ['card_state', 6]], 'all it kept, in order');
    ws.emit('chat', { n: 7 });
    assert.deepEqual(heard.at(-1), ['chat', 7], 'live again');
});

test('Main away still reads what it owes or lost: a debt, a close, another socket; down, it claims no open', () => {
    const ws = pageWs();
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'open', 'close']) socket.on(event, (msg) => heard.push([event, word(msg)]));
    socket.pause(() => true);
    ws.emit('chat', { n: 1 });
    socket.resume();
    assert.equal(socket.release(true), true, 'a read it still owed (chat.js: cut short, failed, never hydrated) is a catch-up');
    assert.deepEqual(heard, [['chat', 1], ['open', 'resumed']], 'after what it kept');

    heard.length = 0;
    socket.pause(() => true);
    ws.emit('chat', { n: 2 }); ws.emit('close'); ws.ws = { id: 2 }; ws.emit('open', { n: 'open' }); ws.emit('chat', { n: 3 });
    socket.resume();
    assert.equal(socket.release(true), true);
    assert.deepEqual(heard, [['close', ''], ['open', 'open'], ['chat', 3]], 'what came before the close goes; its reconnect reads it, once');

    heard.length = 0;
    socket.pause(() => true);
    ws.emit('chat', { n: 4 });
    ws.ws = { id: 3 };  // a socket whose close it did not hear: what it kept proves nothing
    socket.resume();
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, [['open', 'resumed']]);

    heard.length = 0;
    socket.pause(() => true);
    ws.isConnected = () => false;
    socket.resume();
    assert.equal(socket.release(true), false, 'still down: the real open will read');
    assert.deepEqual(heard, []);
});

test('a hold its hidden window began goes on when Main leaves; a Project away keeps nothing, as before', () => {
    const ws = pageWs();
    const main = roomSocket(ws), project = roomSocket(ws);
    const heard = { main: [], project: [] };
    main.on('chat', (msg) => heard.main.push(msg.n));
    project.on('chat', (msg) => heard.project.push(msg.n));
    project.on('open', () => heard.project.push('open'));
    main.hold(); project.hold();
    ws.emit('chat', { n: 1 });
    main.pause(() => true); project.pause();
    ws.emit('chat', { n: 2 });
    main.resume(); project.resume();
    main.release(); project.release();
    assert.deepEqual(heard, { main: [1, 2], project: ['open'] });
});

// A task's log and progress can flood a hold (a long run while the owner is in Settings): they go first, so the
// answer to the owner still arrives the moment he is back, in its order; what went is read on that return.
test('past its bound a held room lets its work\'s flood go first and keeps its dialogue in order', () => {
    const ws = pageWs();
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'log', 'typing', 'open']) socket.on(event, (msg) => heard.push(`${event}:${word(msg)}`));
    socket.pause(() => true);
    ws.emit('chat', { n: 'question', role: 'user' });
    ws.emit('log', { n: 'pending', data: { pending_row: 'pending:progress:1@slot' } });
    for (let n = 0; n < 450; n += 1) ws.emit('log', { n, data: {} });
    ws.emit('chat', { n: 'incident', role: 'system', is_progress: true, task_incident: 'deadline' });
    for (let n = 450; n < 600; n += 1) ws.emit(n % 2 ? 'log' : 'chat', { n, role: 'assistant', is_progress: true, data: {} });
    ws.emit('typing', { n: 'receipt', client_message_id: 'm1' });  // a send's receipt is no flood
    ws.emit('typing', { n: 'dots' });
    ws.emit('chat', { n: 'answer', role: 'assistant' });
    heard.length = 0;  // its custody, the question and the incident, was heard at once
    socket.resume();
    assert.equal(socket.release(), true, 'what it let go is read on its return');
    assert.deepEqual(heard, ['chat:question', 'log:pending', 'chat:incident', 'typing:receipt', 'chat:answer', 'open:resumed']);

    heard.length = 0;
    socket.hold();
    for (let n = 0; n < 3; n += 1) ws.emit('log', { n, data: {} });
    ws.emit('chat', { n: 'kept' });
    socket.release();
    assert.deepEqual(heard, ['log:0', 'log:1', 'log:2', 'chat:kept'], 'within its bound the flood is kept like the rest');
});

for (const overflow of [false, true]) for (const heldOpen of [false, true]) {
    test(`held replay reports ${overflow ? 'loss' : 'no loss'} before terminal, with ${heldOpen ? 'a kept' : 'a recovery'} open`, () => {
        const ws = pageWs(), socket = roomSocket(ws), heard = [];
        socket.on('log', msg => { if (msg.metric) heard.push(['metric', socket.replayingGap]); });
        socket.on('chat', () => heard.push(['answer', socket.replayingGap]));
        socket.on('open', msg => heard.push(['open', msg.deliveryGap ?? false]));
        socket.hold();
        for (let i = 0; i < (overflow ? 501 : 0); i++) ws.emit('log', { i });
        ws.emit('log', { metric: true });
        ws.emit('chat', {});
        if (heldOpen) ws.emit('open', { previouslyConnected: true, resumed: true });
        assert.equal(socket.release(true, draw => draw(), () => heard.push(['gap'])), true);
        assert.deepEqual(heard, overflow ? [['gap'], ['answer', true], ['open', true]]
            : [['metric', false], ['answer', false], ['open', false]]);
        assert.equal(socket.replayingGap, false);
    });
}

test('a held room\'s dialogue fills its bound at most, and a frame past the whole bound is never kept', () => {
    const ws = pageWs();
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'open', 'connection_profile']) socket.on(event, (msg) => heard.push(word(msg)));
    const big = (n, size) => ({ n, content: 'x'.repeat(size) });
    socket.hold();
    ws.emit('chat', big('a', 1_500_000));
    ws.emit('chat', big('huge', 4_100_000));  // past the whole bound alone: not kept, and it pushes nothing out
    ws.emit('chat', big('b', 1_500_000));
    ws.emit('chat', big('c', 1_500_000));  // the bound is full: nothing more is kept
    ws.emit('chat', { n: 'd' });
    ws.emit('connection_profile', { n: 'profile' });  // but the socket's own word
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, ['a', 'b', 'profile', 'resumed'], 'in order, what it lost read on its return');
});

test('a rejected oversized delivery does not grow the hold’s index or admit unbound updates', () => {
    const ws = pageWs(), socket = roomSocket(ws), heard = [], rows = [];
    const held = createHeldAdmission({ feed: { querySelectorAll: () => [] }, thread: () => true,
        log: () => false, row: msg => rows.push(msg.task_id), showsQuestion: () => false });
    for (const event of ['card', 'card_state', 'quiz', 'quiz_state', 'chat', 'open']) {
        socket.on(event, msg => heard.push(`${event}:${word(msg)}`));
    }
    const text = 'x'.repeat(4_000_001), quiz = { task_id: 'missing', quiz_id: 'dropped' };
    socket.pause(held.admits, held.receipt);
    ws.emit('quiz', { ...quiz, question: text });
    ws.emit('card', { card: { card_id: 'missing' }, fallback_text: text });
    ws.emit('quiz_state', { ...quiz, state: 'answered' });
    ws.emit('card_state', { card: { card_id: 'missing' } });
    ws.emit('chat', { task_id: 'fits', n: 'reply', content: 'Ready.' });
    socket.resume();
    assert.equal(socket.release(), true, 'the two gaps require repair');
    assert.deepEqual(rows, ['fits'], 'only an admitted row can introduce a binding');
    assert.deepEqual(heard, ['chat:reply', 'open:resumed']);
    assert.equal(held.owed(), true, 'resolve the unknown question from the host');
});

test('a held photo and video keep their inline bytes within the bound; the room\'s own echo settles at once', () => {
    const photoUrl = `/api/tasks/t1/artifacts/chat-media-${'a'.repeat(64)}.png`;
    const videoUrl = `/api/tasks/t1/artifacts/chat-media-${'b'.repeat(64)}.mp4`;
    const settled = [];
    let foreign = false;
    const held = createHeldAdmission({ feed: { querySelectorAll: () => [] }, thread: (msg) => msg.chat_id === 1, log: () => true,
        showsQuestion: () => false, stored: durableChatMediaUrl, foreign: () => foreign,
        outcome: (msg, user) => settled.push([msg.n, user]) });
    const photo = { n: 1, chat_id: 1, image_base64: 'QUJD', mime: 'image/png', download_url: photoUrl, caption: 'c', ts: 't' };
    const video = { n: 2, chat_id: 1, video_base64: 'REVG', mime: 'video/mp4', download_url: videoUrl };
    const ws = pageWs(), socket = roomSocket(ws);
    const got = [];
    for (const event of ['photo', 'video', 'open']) socket.on(event, (msg) => got.push(msg));
    socket.hold(held.admits);
    ws.emit('photo', photo);
    ws.emit('video', video);
    ws.emit('video', { ...video, n: 3, chat_id: 2 });
    assert.equal(socket.release(), false);
    assert.deepEqual(got, [photo, video]);

    held.receipt({ n: 2, chat_id: 1, role: 'user' });
    held.receipt({ n: 3, chat_id: 2, role: 'user' });
    foreign = true;
    held.receipt({ n: 4, chat_id: 1, role: 'user' });
    assert.deepEqual(settled, [[2, true]], 'only its own echo, and only on the profile it serves');
});

test('byte pressure makes room for dialogue using only server-backed media, in arrival order', () => {
    const ws = pageWs(), socket = roomSocket(ws), heard = [];
    const url = `/api/tasks/t1/artifacts/chat-media-${'a'.repeat(64)}.png`;
    const video = Object.freeze({ n: 1, video_base64: 'REVG'.repeat(250_000), download_url: '/elsewhere.mp4' });
    const photo = Object.freeze({ n: 2, image_base64: 'QUJD'.repeat(625_000), download_url: url, caption: 'photo' });
    const held = createHeldAdmission({ feed: { querySelectorAll: () => [] }, thread: () => true,
        log: () => true, showsQuestion: () => false, stored: durableChatMediaUrl });
    socket.on('photo', (msg) => heard.push(['photo', msg.n, msg.image_base64.length, msg.download_url, msg.caption]));
    socket.on('video', (msg) => heard.push(['video', msg.n, msg.video_base64.length, msg.download_url]));
    socket.on('chat', (msg) => heard.push(['chat', msg.n, msg.content.length]));
    socket.on('open', () => heard.push(['open']));
    socket.pause(held.admits);
    ws.emit('video', video);
    ws.emit('photo', photo);
    ws.emit('chat', { n: 3, content: 'x'.repeat(900_000) });  // fits only if the photo falls back to its durable copy
    ws.emit('chat', { n: 4, content: 'answer' });
    socket.resume();
    assert.equal(socket.release(), false, 'same media by URL does not leave a history gap');
    assert.deepEqual(heard, [['video', 1, 1_000_000, video.download_url], ['photo', 2, 0, url, 'photo'],
        ['chat', 3, 900_000], ['chat', 4, 6]]);
    assert.equal(photo.image_base64.length, 2_500_000, 'the shared frame still has its bytes');
});

// Like chat.js, the Project and its receipt reader both listen for a close. Only a replaced Project narrows admission.
function projectView(ws, chatId) {
    const held = createHeldAdmission({ chatId, thread: msg => chatThreadAccepts(msg, false, chatId),
        log: msg => chatLogThreadAccepts(msg, false, chatId) });
    const socket = roomSocket(ws), heard = [];
    const off = ['message', 'chat', 'chat_row_saved', 'log', 'photo', 'card', 'quiz', 'typing', 'card_state', 'quiz_state',
        'outbound_sent', 'outbound_dropped', 'close', 'close', 'open', 'connection_profile']
        .map(event => socket.on(event, msg => heard.push(word(msg) || event)));
    return { ...room(), ws: socket, keeps: held, held, heard,
        back() { socket.release(false, undefined, () => heard.push('gap')); },
        destroy() { for (const stop of off) stop(); } };
}

test('away Project listeners stay flat for a Main heartbeat from one to twenty Projects and on repeat visits', t => {
    const ws = pageWs(), { instances, rooms } = world();
    const total = () => [...ws.listeners.values()].reduce((n, listeners) => n + listeners.size, 0);
    function sample() {
        let address = 0, pending = 0;
        ws.emit('log', { chat_id: 1, data: { type: 'task_heartbeat', task_id: 'main',
            get chat_id() { ++address; return 1; }, get pending_row() { ++pending; return undefined; } } });
        return { log: ws.listeners.get('log').size, sent: ws.listeners.get('outbound_sent').size, address, pending };
    }
    const counts = [];
    let first;
    for (let id = 2; id <= 21; ++id) {
        instances.set(id, projectView(ws, id));
        rooms.putAway(id);
        counts.push(total());
        first ||= sample();
    }
    const last = sample();
    t.diagnostic(JSON.stringify({ first, last, counts }));
    assert.deepEqual(last, { ...first, sent: first.sent + 19 });
    assert.equal(first.pending, 0, 'an unrelated heartbeat reaches no Project hold');
    const growth = counts.slice(1).map((n, i) => n - counts[i]);
    assert.ok(new Set(growth).size === 1 && growth[0] > 0 && growth[0] <= 4, String(counts));
    for (const [id, view] of instances) {
        view.page.hidden = false;
        rooms.show(id);
        rooms.putAway(id);
    }
    assert.equal(total(), counts.at(-1));
    rooms.forget(...instances.keys());
    assert.equal(total(), 0, 'the last room releases the shared listeners too');
});

test('a Project under a phone sheet keeps unaddressed updates, then joins the shared listeners only when left', () => {
    const ws = pageWs(), { instances, rooms } = world(), view = projectView(ws, 7);
    instances.set(8, projectView(ws, 8));
    rooms.putAway(8);
    instances.set(7, view);
    rooms.cover(view, true);
    ws.emit('chat', { chat_id: 7, n: 'under a desktop window' });
    assert.deepEqual(view.heard.splice(0), ['under a desktop window']);
    rooms.cover(view, false);

    rooms.suspend(view, 'place');
    const quiz = { task_id: 't', quiz_id: 'q' }, card = { card_id: 'c' };
    ws.emit('quiz', { chat_id: 7, ...quiz });
    ws.emit('card', { chat_id: 7, card });
    ws.emit('quiz_state', { ...quiz, state: 'answered' });
    ws.emit('card_state', { card: { ...card, revision: 2 } });
    assert.equal(ws.listeners.get('log').size, 2, 'a covered Project keeps its own stream');
    rooms.putAway(7);
    assert.equal(ws.listeners.get('log').size, 1, 'both Projects are now away');
    ws.emit('chat', { chat_id: 7, n: 'already saved' });
    const pending_row = 'pending:chat:7@now#abc';
    ws.emit('chat', { chat_id: 7, pending_row, n: 'pending' });
    ws.emit('chat_row_saved', { chat_id: 7, pending_row, row_address: 'row:7@now#abc' });
    assert.deepEqual(view.heard, [], 'nothing drawn under the sheet or away');
    view.page.hidden = false;
    rooms.show(7);
    assert.deepEqual(view.heard, ['quiz', 'card', 'quiz_state', 'card_state', 'pending', 'chat_row_saved']);
});

test('away Projects keep pending rows, receipts and tool gaps only at the effective addresses', () => {
    const ws = pageWs(), { instances, rooms } = world();
    for (const id of [7, 8, 9]) {
        instances.set(id, projectView(ws, id));
        rooms.putAway(id);
    }
    const also_rooms = [8, '7', '8'], pending_row = 'pending:chat:7@now#abc';
    const saves = [];
    instances.get(8).ws.on('chat_row_saved', msg => saves.push(msg.row_address));
    ws.emit('chat', { chat_id: 7, also_rooms, role: 'user', n: 'echo' });
    ws.emit('chat', { chat_id: 7, system_type: 'initialization_notice', n: 'notice' });
    ws.emit('chat', { chat_id: 1, also_rooms: [8], is_progress: true, task_incident: 'deadline', n: 'incident' });
    ws.emit('chat', { chat_id: 7, also_rooms, role: 'assistant', pending_row, n: 'row' });
    ws.emit('chat_row_saved', { chat_id: 7, also_rooms, pending_row, row_address: 'row:7@now#abc', n: 'saved' });
    ws.emit('log', { chat_id: 9, also_rooms, data: { chat_id: '8', also_rooms: [8], pending_row }, n: 'nested' });
    ws.emit('log', { chat_id: 0, also_rooms: [9], data: { pending_row }, n: 'legacy' });
    ws.emit('log', { chat_id: 9, data: { chat_id: 1, also_rooms: ['7'], type: 'tool_call_started', task_id: 't' } });
    const heard = () => [...instances.values()].map(view => view.heard);
    assert.deepEqual(heard(), [['echo', 'notice'], ['echo', 'incident'], []], 'only immediate custody');
    for (const id of instances.keys()) rooms.show(id);
    assert.deepEqual(heard(), [['echo', 'notice', 'gap', 'row', 'saved', 'resumed'], ['echo', 'incident', 'row', 'saved', 'nested'], []]);
    assert.deepEqual(saves, ['row:7@now#abc'], 'one receipt reaches both subscribers once');
});

test('a failed Project echo leaves a gap only there and reaches the other room and later socket listeners', t => {
    const ws = pageWs(), copy = projectView(ws, 8), source = projectView(ws, 7);
    const warning = t.mock.method(console, 'warn', () => {});
    source.ws.on('chat', msg => { throw new Error(msg.content); });
    for (const view of [copy, source]) view.ws.pause(view.keeps.pending.admits);
    const live = [];
    ws.on('chat', msg => live.push(msg.n));
    ws.emit('chat', { chat_id: 7, also_rooms: [8], role: 'user', n: 'echo', content: 'private words' });
    for (const view of [copy, source]) { view.ws.resume(); view.back(); }
    assert.deepEqual([copy.heard, live], [['echo'], ['echo']]);
    assert.deepEqual(source.heard, ['echo', 'gap', 'resumed']);
    assert.deepEqual(warning.mock.calls.map(call => call.arguments), [['Room frame delivery failed', { event: 'chat' }]]);
});

test('away Project reconnect and window handover preserve socket ownership and the order of a single replay', () => {
    const ws = pageWs(), other = pageWs();
    const a = projectView(ws, 7), b = projectView(ws, 7), c = projectView(other, 7);
    for (const view of [a, b, c]) view.ws.pause(view.keeps.pending.admits);
    const row = { chat_id: 7, pending_row: 'pending:chat:7@now#abc' };
    ws.emit('chat', { ...row, n: 'old' });
    ws.emit('close');
    ws.ws = {};
    ws.emit('open');
    ws.emit('connection_profile');
    ws.emit('chat', { ...row, n: 'new' });
    assert.deepEqual(a.heard, ['close', 'close']);
    a.ws.hold(a.held.admits);
    a.ws.resume();
    ws.emit('chat', { chat_id: 7, n: 'hidden window' });
    a.back();
    assert.deepEqual(a.heard, ['close', 'close', 'open', 'connection_profile', 'new', 'hidden window']);
    ws.servingProfileScope = () => 'another';
    b.ws.resume(); b.back();
    assert.deepEqual(b.heard, ['close', 'close', 'gap', 'open'], 'only the socket open survives a profile change');
    c.ws.resume(); c.back();
    assert.deepEqual(c.heard, [], 'a different page socket receives nothing');
});

test('a Project away keeps the typed pending photo once and retains nested checkpoints and log-only narration', () => {
    const ws = pageWs(), socket = roomSocket(ws), heard = [], chatId = 7;
    const projectIds = new Set([chatId, 8]);
    const held = createHeldAdmission({ feed: { querySelectorAll: () => [] }, chatId, showsQuestion: () => false,
        thread: msg => chatThreadAccepts(msg, false, chatId, projectIds),
        log: msg => chatLogThreadAccepts(msg, false, chatId, projectIds), stored: durableChatMediaUrl });
    const ts = '2026-12-20T10:00:00+00:00', image_base64 = Buffer.alloc(2 * 1024 * 1024).toString('base64');
    const key = (stream, room, digit) => `pending:${stream}:${room}@${ts}#${digit.repeat(64)}`;
    const photo = (digit, room = chatId) => Object.freeze({ type: 'photo', chat_id: room, task_id: 'lantern',
        role: 'assistant', ts, mime: 'image/png', image_base64, caption: digit, pending_row: key('chat', room, digit),
        download_url: `/api/tasks/lantern/artifacts/chat-media-${digit.repeat(64)}.png` });
    const log = (data, room = chatId) => ({ type: 'log', chat_id: room, project_thread: true,
        data: { chat_id: room, task_id: 'lantern', ts, ...data } });
    const stop = log({ type: 'task_checkpoint', role: 'system', system_type: 'task_checkpoint', card_row: 'timeline',
        checkpoint_kind: 'service_stop', card_row_id: 'service-stop:launch-a', card_row_revision: 2,
        service_stop: { launch_id: 'launch-a', process: { state: 'stopped' } }, pending_row: key('progress', 1, 'c') });
    const progress = log({ type: 'send_message', role: 'assistant', is_progress: true, content: 'Counting lanterns.',
        pending_row: key('progress', 1, 'd') });
    const ownProgress = { ...progress.data, type: 'chat', content: 'Visible in chat.', pending_row: key('progress', chatId, '1') };
    const companion = log({ ...ownProgress, type: 'send_message', chat_row_companion: true });
    const save = { type: 'chat_row_saved', chat_id: chatId, ts, task_id: 'lantern',
        pending_row: key('chat', chatId, 'a'), row_address: `row:${chatId}@${ts}#${'e'.repeat(12)}`, stored_history_id: 'chat:31' };
    // The WebSocket sends both subscriptions the same parsed object in that order (ws.js onmessage).
    const receive = msg => { ws.emit('message', msg); ws.emit(msg.type, msg); };
    for (const event of ['message', 'photo', 'chat', 'log', 'chat_row_saved', 'open']) socket.on(event, msg => heard.push([event, msg]));
    socket.pause(held.pending.admits);
    const first = photo('a'), second = photo('b');
    for (const msg of [first, second, photo('f', 8), stop, progress, ownProgress, companion, log({ type: 'send_message', content: 'Already saved.' }),
        log({ ...progress.data, chat_id: 8 }), { ...save, chat_id: 8 }, save]) receive(msg);
    socket.resume();
    assert.deepEqual(heard, [], 'pending rows wait for presentation, not merely reattachment');
    assert.equal(socket.release(), false, 'media compaction did not lose a frame or create a recovery gap');
    assert.deepEqual(heard, [['photo', { ...first, image_base64: '' }], ['photo', second], ['log', stop], ['log', progress], ['chat', ownProgress],
        ['chat_row_saved', save]]);
    assert.equal(first.image_base64.length, 2_796_204, 'another subscriber keeps the original frame bytes');
});

test('a room only covered keeps what it would draw; back, that is drawn before the census reads; a Project replaced keeps its pending rows', () => {
    const instances = new Map();
    const order = [];
    const rooms = createRoomRetirement({ instances, latestSnapshot: () => ({ data: { works: [] } }) });
    const main = room(), keeps = { admits: () => true, receipt: () => false, pending: { admits: () => false } };
    main.keeps = keeps;
    main.leave = (under) => order.push(['leave', under]);
    main.ws.pause = function (...args) { this.paused = true; order.push(['pause', ...args]); };
    main.ws.resume = function () { this.paused = false; order.push('resume'); };
    main.stay = () => order.push('stay');
    main.back = () => order.push('back');
    main.hydrateStateSnapshot = () => order.push('census');
    rooms.suspend(main);
    rooms.restore(main);
    assert.deepEqual(order, [['leave', 'room'], ['pause', keeps.admits, keeps.receipt], 'stay', 'resume', 'back', 'census']);
    // A Project under an open place is only covered, as Main is; one another place replaces keeps less.
    const usual = ['pause', keeps.admits, keeps.receipt], pending = ['pause', keeps.pending.admits, undefined];
    for (const [how, steps, expected] of [
        ['covered by a place', ['suspend'], [['leave', 'place'], usual]],
        ['covered twice', ['suspend', 'suspend'], [['leave', 'place'], usual]],
        ['put away', ['putAway'], [['leave', ''], pending]],
        ['replaced', ['retire'], [['leave', ''], pending]],
        ['really left while it rests under a place', ['suspend', 'putAway'], [['leave', 'place'], usual, ['leave', ''], pending]],
        ['and only once', ['suspend', 'putAway', 'putAway', 'suspend'], [['leave', 'place'], usual, ['leave', ''], pending]],
    ]) {
        const project = room(), said = [];
        project.keeps = keeps;
        project.leave = (under) => said.push(['leave', under]);
        project.ws.pause = function (...args) { this.paused = true; said.push(['pause', ...args]); };
        instances.set('p1', project);
        for (const step of steps) if (step === 'suspend') rooms.suspend(project, 'place'); else rooms[step]('p1');
        assert.deepEqual(said, expected, how);
        rooms.retiring.clear();
    }
});

test('a room hears its window only while it is not away; a read the hidden window held waits for a show or a leaving', async () => {
    const events = new Map();
    const target = { addEventListener: (type, fn) => events.set(type, fn), removeEventListener: (type) => events.delete(type) };
    const doc = { ...target, hidden: false, hasFocus: () => false };
    const steps = [];
    let left = false;
    const looks = createLookAway({ look: () => steps.push('look'), back: (opened) => steps.push(`back:${opened}`) });
    const unwatch = looks.watch(doc, target, { left: () => left, hidden: () => steps.push('hidden'),
        shown: () => { steps.push('shown'); looks.show(true); }, focused: () => steps.push('focused') });
    doc.hidden = true; events.get('visibilitychange')();
    const waiting = looks.whenShown();
    doc.hidden = false; events.get('visibilitychange')();
    assert.deepEqual(steps, ['look', 'hidden', 'shown', 'look', 'back:true'], 'the room\'s own steps; its show reads once');
    looks.wake();
    await waiting;
    steps.length = 0;
    left = true;
    doc.hidden = true; events.get('visibilitychange')(); events.get('blur')({ type: 'blur' });
    assert.deepEqual(steps, [], 'away, it hears none of it');
    const leaving = looks.whenShown();
    looks.wake();  // the room left: what waited gives up
    await leaving;
    unwatch();
    assert.equal(events.size, 0, 'unwatched, nothing listens');
});

test("a room's socket view offers every public method of the page socket that a room may call", async () => {
    // An optional call (`ws?.name?.()`) reads a missing method as a quiet false, so a forward forgotten in roomSocket()
    // turns a room's gate off with no error (the saved preview went dark that way after #4149). The view therefore offers
    // every public method of the page socket except those only the page itself uses.
    const { WS } = await import('../modules/ws.js');
    const pageOnly = new Set(['constructor', 'connect', 'emit']);
    const expected = Object.getOwnPropertyNames(WS.prototype).filter((name) => !name.startsWith('_') && !pageOnly.has(name));
    assert.ok(expected.includes('canShowSavedProfile') && expected.includes('send'), "the page socket's public methods are read");
    const view = roomSocket({ on: () => () => {} });
    const missing = expected.filter((name) => typeof view[name] !== 'function');
    assert.deepEqual(missing, [], `roomSocket() lacks ${missing.join(', ')}`);
});
