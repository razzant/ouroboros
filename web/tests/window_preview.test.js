// App Cast on a running task's card (window_preview.js, window_preview_wire.js): the window's read (all four query
// parameters, the ticket and the profile scope, no cache) and its commands (one JSON body to the same address), the
// facts of a frame header and of a command's answer, which card offers which windows, and the stream: one ticket at a
// time renewed at 45 s, one request at a time at most every 200 ms, the guide snapshot asked for by its own POST while
// Live keeps moving, a 204's facts laid only over its own picture, a missed read changing nothing for 3 s, 409 ends, an
// early 403 is the ticket on its way, a command sent once and never again, and nothing answering after the view ended
// is painted. One session's requests wait for each other, another session's never. The views themselves are walked in
// window_preview_view.test.js.
import assert from 'node:assert/strict';
import test from 'node:test';

import { closeWindowPreviews, createWindowStream, followWindowPreviews, parseWindowAnswer, parseWindowFrame,
    postWindowPreview, readWindowPreview, windowPreviewTargets } from '../modules/window_preview.js';
import { createRequestLanes } from '../modules/window_preview_wire.js';

const SESSION = 'a'.repeat(32);
const OTHER = 'b'.repeat(32);
const TICKET = 'c'.repeat(64);
const TICKET2 = 'd'.repeat(64);
const SCOPE = '0123456789abcdef';
const TARGET = { taskId: 't-cast', attempt: 2, room: 7, session: SESSION };
const flush = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
// ASCII JSON, as the core sends a header: anything else is escaped.
const header = (facts = {}) => JSON.stringify({ session_id: SESSION, seq: 4, image_width: 320, image_height: 200, frame_age_ms: 120,
    input_held: false, hold_generation: facts.input_held === true ? 1 : 0,
    app: 'TextEdit', window_id: 41, point: null, ...facts }).replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`);

function withScope(run) {
    const before = { fetch: globalThis.fetch, document: globalThis.document };
    globalThis.document = { querySelector: (selector) => (selector.includes('meta') ? { content: SCOPE } : null) };
    return Promise.resolve().then(run).finally(() => {
        globalThis.fetch = before.fetch;
        globalThis.document = before.document;
    });
}

test('one read sends all four query parameters (after=0 before any frame), the ticket and the profile scope, uncached', () => withScope(async () => {
    const seen = [];
    globalThis.fetch = async (url, init) => {
        seen.push({ url, init });
        const png = seen.length === 1;
        return { status: png ? 200 : 204, headers: new Map([['X-Window-Frame', header()], ['Content-Type', 'image/png']]),
            blob: async () => ({ png: true }) };
    };
    const first = await readWindowPreview({ ...TARGET, ticket: TICKET });
    const again = await readWindowPreview({ ...TARGET, after: 4, ticket: TICKET });
    assert.equal(first.status, 200);
    assert.deepEqual(first.blob, { png: true });
    assert.equal(first.meta.seq, 4);
    assert.equal(again.status, 204);
    assert.equal(again.blob, null);
    const [one, two] = seen.map(({ url }) => new URL(url, 'http://core.test'));
    assert.equal(one.pathname, '/api/tasks/t-cast/window-preview');
    assert.deepEqual(Object.fromEntries(one.searchParams), { attempt: '2', room: '7', session: SESSION, after: '0' });
    assert.equal(two.searchParams.get('after'), '4');
    for (const { init } of seen) {
        assert.equal(init.cache, 'no-store');
        assert.deepEqual(init.headers, { 'X-Window-Preview': TICKET, 'X-Profile-Scope': SCOPE });
        assert.ok(init.signal instanceof AbortSignal);
    }
}));

test('the HTTP response marks pictures withheld and a command unconfirmed only when the core says so', () => withScope(async () => {
    for (const mark of ['', 'withheld', 'unconfirmed']) {
        globalThis.fetch = async () => new Response(null, { status: 503,
            headers: mark ? { 'X-Window-Preview-State': mark } : {} });
        const args = { ...TARGET, ticket: TICKET };
        const live = await readWindowPreview(args);
        const guide = await postWindowPreview({ ...args, op: 'guide', seq: 4 });
        for (const { status, blob, meta, withheld } of [live, guide]) {
            assert.deepEqual([status, blob, meta, withheld], [503, null, null, mark === 'withheld']);
        }
        assert.equal(guide.unconfirmed, mark === 'unconfirmed');
    }
}));

test('a command posts one JSON body to the same address with the ticket, the scope and its type; a guide answers a picture', () => withScope(async () => {
    const seen = [];
    const answers = [
        { status: 200, type: 'image/png', blob: { png: true }, frame: header({ seq: 3, point: { x: 10, y: 12, label: 'Send' } }) },
        { status: 200, type: 'application/json', json: { ok: true, seq: 4, input_held: false, hold_generation: 0, control: { role: 'AXButton', label: 'Send',
            identifier: 'send', bounds: [1, 2, 30, 20] } } },
        { status: 409, type: 'application/json', json: { ok: false, reason: 'revoked' } },
        { status: 503, type: 'text/plain', json: null },
    ];
    globalThis.fetch = async (url, init) => {
        seen.push({ url, init });
        const answer = answers.shift();
        return { status: answer.status, headers: new Map([['Content-Type', answer.type],
            ...(answer.frame ? [['X-Window-Frame', answer.frame]] : [])]), blob: async () => answer.blob, json: async () => answer.json };
    };
    const guide = await postWindowPreview({ ...TARGET, after: 9, ticket: TICKET, op: 'guide', seq: 3 });
    assert.equal(guide.status, 200);
    assert.deepEqual(guide.blob, { png: true });
    assert.equal(guide.answer, null);
    assert.deepEqual(guide.meta.point, { x: 10, y: 12, label: 'Send' });
    const located = await postWindowPreview({ ...TARGET, after: 4, ticket: TICKET, op: 'locate', seq: 4, x: 7, y: 8 });
    assert.equal(located.answer.ok, true);
    assert.equal(located.answer.seq, 4);
    assert.deepEqual(located.answer.control.original, { role: 'AXButton', label: 'Send', identifier: 'send', bounds: [1, 2, 30, 20] });
    const ended = await postWindowPreview({ ...TARGET, ticket: TICKET, op: 'take' });
    assert.equal(ended.status, 409);
    assert.equal(ended.answer.reason, 'revoked');
    const busy = await postWindowPreview({ ...TARGET, ticket: TICKET, op: 'clear', seq: -1, x: 1.5 });
    assert.equal(busy.status, 503);
    assert.equal(busy.answer, null);
    assert.deepEqual(seen.map(({ init }) => JSON.parse(init.body)), [{ op: 'guide', seq: 3 }, { op: 'locate', seq: 4, x: 7, y: 8 },
        { op: 'take' }, { op: 'clear' }], 'only whole, non-negative numbers ride along');
    assert.deepEqual(seen.map(({ url }) => new URL(url, 'http://core.test').searchParams.get('after')), ['9', '4', '0', '0']);
    for (const { url, init } of seen) {
        const address = new URL(url, 'http://core.test');
        assert.equal(address.pathname, '/api/tasks/t-cast/window-preview');
        assert.deepEqual([...address.searchParams.keys()], ['attempt', 'room', 'session', 'after']);
        assert.equal(init.method, 'POST');
        assert.equal(init.cache, 'no-store');
        assert.deepEqual(init.headers, { 'X-Window-Preview': TICKET, 'X-Profile-Scope': SCOPE, 'Content-Type': 'application/json' });
        assert.ok(init.signal instanceof AbortSignal);
    }
}));

test('the frame header holds together or is nothing; the guide and the action each name their own snapshot', () => {
    assert.deepEqual(parseWindowFrame(header()), { session: SESSION, seq: 4, width: 320, height: 200, age: 120,
        confirmedAge: null, captured: null, app: 'TextEdit', windowId: 41, point: null, guide: null, action: null,
        held: false, holdGeneration: 0, pending: false });
    assert.equal(parseWindowFrame(header({ input_held: true, input_pending: true })).pending, true);
    assert.equal(parseWindowFrame(header({ input_held: false, input_pending: true })), null);
    assert.equal(parseWindowFrame(header({ input_held: true, input_pending: false })), null);
    const full = parseWindowFrame(header({ guide: { seq: 3, x: 40, y: 30, label: '  Отправить\u00a0  сейчас → ' },
        action: { seq: 2, x: 5, y: 6, label: 'Save\u2028now' }, input_held: true, captured_at: '2026-12-20T10:00:00.000Z' }));
    assert.match(header({ guide: { seq: 1, x: 1, y: 1, label: 'Отправить' } }), /^[\x20-\x7e]+$/);
    assert.deepEqual(full.guide, { seq: 3, x: 40, y: 30, label: 'Отправить сейчас →' });
    assert.equal(full.action, null, 'an action without its number is none');
    assert.deepEqual(parseWindowFrame(header({ action: { number: 9, seq: 2, x: 5, y: 6, label: 'Save\u2028now' } })).action,
        { number: 9, seq: 2, x: 5, y: 6, label: 'Save now' });
    assert.equal(full.held, true);
    assert.equal(full.captured, Date.parse('2026-12-20T10:00:00.000Z'));
    assert.equal(parseWindowFrame(header({ input_held: 'yes' })), null);
    assert.equal(parseWindowFrame(header({ input_held: true, hold_generation: 0 })), null);
    assert.equal(parseWindowFrame(header({ guide: { x: 1, y: 1, label: 'Unnamed' } })).guide, null, 'a guide names its snapshot');
    assert.equal(parseWindowFrame(header({ action: { number: 1, seq: 1, x: -1, y: 1 } })).action, null);
    const caption = { number: 3, seq: null, x: null, y: null, label: 'Select' };
    assert.deepEqual(parseWindowFrame(header({ action: caption })).action, caption);
    assert.equal(parseWindowFrame(header({ guide: caption })).guide, null);
    assert.equal(parseWindowFrame(header({ action: { ...caption, x: 1 } })).action, null);
    assert.deepEqual(parseWindowFrame(header({ point: { x: 300, y: 10, label: 'Send' } })).point, { x: 300, y: 10, label: 'Send' });
    assert.equal(parseWindowFrame(header({ point: { x: 321, y: 10, label: 'Off' } })).point, null, 'a point outside the picture');
    assert.equal(parseWindowFrame(header({ window_id: 0 })).windowId, null);
    for (const bad of ['', 'not json', '[]', header({ session_id: 'A'.repeat(32) }), header({ seq: -1 }), header({ image_width: 0 }),
        header({ image_height: 20000 }), header({ seq: 1.5 })]) assert.equal(parseWindowFrame(bad), null, bad);
});

test('a control keeps whole names beside the caption projection; unavailable names and invalid replies stay distinct', () => {
    const label = 'Send  ```  now';
    const exact = { ok: true, seq: 7, input_held: false, hold_generation: 0 };
    const bounds = [10, 20, 30, 40];
    const answer = parseWindowAnswer({ ...exact, reason: 'fine', control: { role: 'AXButton', label,
        identifier: 'send-button', bounds } }, 'locate');
    assert.deepEqual(answer.control.original, { role: 'AXButton', label, identifier: 'send-button', bounds });
    assert.equal(answer.control.label, 'Send ``` now');
    assert.deepEqual(answer.control.bounds, bounds);
    assert.equal(answer.seq, 7);
    assert.equal(answer.held, false);
    assert.equal(answer.malformed, false);
    assert.equal(answer.observation, null);
    const nameless = parseWindowAnswer({ ...exact, control: { role: null, label: null, bounds } }, 'locate');
    assert.deepEqual(nameless.control.original, { role: null, label: null, bounds }, 'absent identifier and explicit nulls');
    const whole = '🖋'.repeat(256);
    const long = parseWindowAnswer({ ...exact, control: { label: whole, identifier: `${whole}x`, bounds } }, 'locate');
    assert.deepEqual(long.control.original, { label: whole, identifier: null, bounds }, 'omit an overlong name as null, never a prefix');
    assert.equal(parseWindowAnswer(exact, 'locate').malformed, true, 'missing control is not an exact absence');
    assert.equal(parseWindowAnswer({ ...exact, control: null }, 'locate').malformed, false);
    assert.equal(parseWindowAnswer({ ok: true }, 'clear').held, null, 'a non-locate answer may leave the hold unsaid');
    assert.equal(parseWindowAnswer({ ok: true }, 'clear').malformed, false);
    for (const control of [{}, 'Send', [1], { role: 5, bounds }, { bounds: [1, 2, 3] },
        { bounds: [1, 2, 3, Infinity] }, { bounds: [-1, 0, 1, 1] }, { bounds: '1,2,3,4' },
        ...['Send\nnow', 'Send\u0000now', 'Send\u0085now', 'Send\u202Enow', 'Send\u2028now']
            .map((name) => ({ label: name, bounds }))]) {
        const odd = parseWindowAnswer({ ...exact, control }, 'locate');
        assert.equal(odd.malformed, true, JSON.stringify(control));
        assert.equal(odd.control, null, JSON.stringify(control));
    }
    assert.equal(parseWindowAnswer({ ok: false, reason: 'frame outdated; <b>' }).reason, 'frame_outdated_b_');
    for (const none of [null, [], { seq: 1 }, { ok: 'true' }]) assert.equal(parseWindowAnswer(none), null, JSON.stringify(none));
});

test('locate over HTTP keeps a later read separate from the selected frame and checks the operation’s success shape', () => withScope(async () => {
    const control = { role: 'AXButton', label: 'Live name', identifier: null, bounds: [10, 20, 30, 40] };
    const observed_at_ms = Date.parse('2026-12-20T10:00:00.000Z');
    const observation = { control, live_seq: 9, observed_at_ms, context_bounds: [0, 18, 160, 42] };
    const raw = { ok: true, seq: 4, input_held: true, hold_generation: 1, control: null, observation };
    let payload = raw;
    globalThis.fetch = async (url, init) => {
        assert.equal(new URL(url, 'http://core.test').searchParams.get('after'), '9');
        assert.deepEqual(JSON.parse(init.body), { op: 'locate', seq: 4, x: 11, y: 21 });
        return new Response(JSON.stringify(payload), { headers: { 'Content-Type': 'application/json' } });
    };
    const ask = () => postWindowPreview({ ...TARGET, after: 9, ticket: TICKET, op: 'locate', seq: 4, x: 11, y: 21 });
    const { answer } = await ask();
    assert.deepEqual([answer.seq, answer.held, answer.control, answer.malformed], [4, true, null, false]);
    assert.deepEqual(answer.observation, { control: { original: control, role: 'AXButton', label: 'Live name',
        identifier: '', bounds: control.bounds }, liveSeq: 9, ms: observed_at_ms, contextBounds: observation.context_bounds });
    payload = { ...raw, observation: { control: null, live_seq: 4, observed_at_ms } };
    assert.deepEqual((await ask()).answer.observation, { control: null, liveSeq: 4, ms: observed_at_ms, contextBounds: null });
    for (const bad of [{ ...raw, control }, { ...raw, control: undefined }, { ...raw, input_held: undefined },
        { ...raw, observation: null }, { ...raw, observation: { ...observation, control: undefined } },
        { ...raw, observation: { ...observation, control: { ...control, label: 'Send\nnow' } } },
        { ...raw, observation: { ...observation, live_seq: 3 } }, { ...raw, observation: { ...observation, live_seq: '9' } },
        { ...raw, observation: { ...observation, observed_at_ms: 0 } },
        { ...raw, observation: { ...observation, observed_at_ms: 8_640_000_000_000_001 } },
        { ...raw, observation: { ...observation, context_bounds: [0, 0, 0, 1] } },
        { ok: true, input_held: false, hold_generation: 0, seq: 4 }]) {
        payload = bad;
        const { answer: refused } = await ask();
        assert.deepEqual([refused.malformed, refused.control, refused.observation], [true, null, null], JSON.stringify(bad));
    }
}));

function works(member, extra = {}) {
    const work = { work_id: 't-cast', room: 7, confirmed: true, episode: { task_id: 't-cast', live: true },
        members: { ids: ['t-cast'], states: { 't-cast': member } }, ...extra };
    return { works: [work], memberStates: new Map([['t-cast', member]]), memberReadFailed: false };
}
// WorkMemberState as the core publishes it: `window_previews` lists its windows' sessions, beside the member's own
// attempt and phase.
const MEMBER = { activity: 'working', transition: 'none', call: '', live: true, release: 'self', confirmed: true, turn: [],
    because: [], tails: [], mark: 'moving', task_attempt: 2, window_previews: [SESSION] };
const card = (extra = {}) => ({ groupId: 't-cast', root: { dataset: {} }, finished: false, cardAttempt: 2, ...extra });
const windowOf = (session, taskId = 't-cast') => ({ ...TARGET, taskId, session });

test('late desktop bridge restores the reading position around the first disclosure and drops abandoned waits', () => {
    const old = Object.getOwnPropertyDescriptors(globalThis);
    const events = new EventTarget();
    const record = card({ windowPreview: { toggle: { hidden: true }, note: { hidden: true } } });
    const records = new Map([[record.groupId, record]]);
    const changes = [];
    const viewport = (write) => {
        const before = record.windowPreview.toggle.hidden;
        changes.push([before, write(), record.windowPreview.toggle.hidden]);
    };
    let removed = 0;
    try {
        globalThis.addEventListener = events.addEventListener.bind(events);
        globalThis.removeEventListener = (...args) => { removed++; events.removeEventListener(...args); };
        globalThis.pywebview = {};
        followWindowPreviews(records, works(MEMBER), { room: 7, viewport });
        assert.equal(record.windowPreview.toggle.hidden, true, 'nothing is said while the bridge is on its way');
        globalThis.pywebview.api = { window_preview_ticket() {} };
        events.dispatchEvent(new Event('pywebviewready'));
        assert.deepEqual(changes, [[true, true, false]]);
        globalThis.pywebview = {};
        followWindowPreviews(records, works(MEMBER), { room: 7, viewport });
        closeWindowPreviews(records);
        assert.equal(removed, 1);
        events.dispatchEvent(new Event('pywebviewready'));
        assert.equal(changes.length, 1);
    } finally {
        closeWindowPreviews(records);
        for (const key of ['addEventListener', 'removeEventListener', 'pywebview']) {
            if (old[key]) Object.defineProperty(globalThis, key, old[key]);
            else delete globalThis[key];
        }
    }
});

test('a card offers every window its own confirmed working or waiting member state names for the attempt it shows', () => {
    assert.deepEqual(windowPreviewTargets(card(), works(MEMBER), 7), [TARGET]);
    assert.deepEqual(windowPreviewTargets(card({ cardAttempt: null }), works(MEMBER), 7), [TARGET]);
    assert.deepEqual(windowPreviewTargets(card(), works({ ...MEMBER, activity: 'waiting' }), 7), [TARGET]);
    assert.deepEqual(windowPreviewTargets(card(), works({ ...MEMBER, window_previews: [OTHER, SESSION, OTHER, 'Z'.repeat(32), 7,
        SESSION.toUpperCase(), { session_id: SESSION }] }), 7), [windowOf(OTHER), windowOf(SESSION)],
    'each window once, in the state\'s order, each a lower-hex session');
    // A helper's card offers its own windows from its own member state in the same work.
    const helper = { ...MEMBER, window_previews: [OTHER] };
    const both = works(MEMBER);
    both.works[0].members.ids.push('t-help');
    both.works[0].members.states['t-help'] = helper;
    both.memberStates.set('t-help', helper);
    assert.deepEqual(windowPreviewTargets(card({ groupId: 't-help', isSubagent: true, parentGroupId: 't-cast' }), both, 7),
        [windowOf(OTHER, 't-help')]);
    assert.deepEqual(windowPreviewTargets(card(), both, 7), [TARGET], 'and the root card its own');
    const refused = {
        portal: [card({ root: { dataset: { portal: '1' } } }), works(MEMBER)],
        finished: [card({ finished: true }), works(MEMBER)],
        'another card': [card({ groupId: 't-other' }), works(MEMBER)],
        'an older attempt on the card': [card({ cardAttempt: 1 }), works(MEMBER)],
        'an unconfirmed member': [card(), works({ ...MEMBER, confirmed: false })],
        'an unconfirmed work': [card(), works(MEMBER, { confirmed: false })],
        'a work that does not say': [card(), works(MEMBER, { confirmed: undefined })],
        paused: [card(), works({ ...MEMBER, activity: 'paused' })],
        queued: [card(), works({ ...MEMBER, activity: 'queued' })],
        pausing: [card(), works({ ...MEMBER, transition: 'pausing' })],
        finalizing: [card(), works({ ...MEMBER, transition: 'finalizing' })],
        'one session, not a list': [card(), works({ ...MEMBER, window_previews: SESSION })],
        'the older single field': [card(), works({ ...MEMBER, window_previews: undefined, window_preview: SESSION })],
        'no windows': [card(), works({ ...MEMBER, window_previews: [] })],
        'no valid window': [card(), works({ ...MEMBER, window_previews: [SESSION.toUpperCase(), ''] })],
        'no attempt': [card(), works({ ...MEMBER, task_attempt: undefined })],
        'a text attempt': [card(), works({ ...MEMBER, task_attempt: '2' })],
        'a failed read': [card(), { ...works(MEMBER), memberReadFailed: true }],
        'a stale member copy': [card(), { ...works(MEMBER), memberStates: new Map([['t-cast', { ...MEMBER }]]) }],
    };
    for (const [why, [record, state]] of Object.entries(refused)) assert.deepEqual(windowPreviewTargets(record, state, 7), [], why);
    assert.deepEqual(windowPreviewTargets(card(), works(MEMBER), '7'), [], 'the room is the chat id, an integer');
    assert.deepEqual(windowPreviewTargets(card(), works(MEMBER), 7, new Set(['t-cast'])), [], 'a Presence turn');
});

// A stream on a hand-turned clock: `run()` fires the next scheduled step; reads, commands and tickets answer when told.
function harness({ stillShown = () => true, paused = () => false, decode = async (blob) => bitmap(blob), ageChanged = null,
    hold } = {}) {
    let now = 1_000;
    const timers = [];
    const reads = [];
    const posts = [];
    const issued = [];
    const events = [];
    const h = {
        timers, reads, posts, issued, events,
        skew: 0,  // how far the wall clock has been set away from the steady one
        get now() { return now; },
        advance(ms) { now += ms; },
        async run() {
            timers.sort((a, b) => a.at - b.at);
            const next = timers.shift();
            assert.ok(next, 'a step is scheduled');
            now = Math.max(now, next.at);
            next.run();
            await flush();
            return next;
        },
        answer(status, meta = null, blob = null, withheld = false, blank = null) {
            reads.shift().resolve({ status, meta, blob, withheld, blank });
            return flush();
        },
        reply(status, { meta = null, blob = null, answer = null, withheld = false, unconfirmed = false } = {}) {
            posts.shift().resolve({ status, meta, blob, answer, withheld, unconfirmed });
            return flush();
        },
    };
    const stream = createWindowStream({
        target: TARGET,
        issue: (target) => { issued.push(target); return h.ticketAnswer ?? (issued.length > 1 ? TICKET2 : TICKET); },
        read: (args) => new Promise((resolve, reject) => reads.push({ args, resolve, reject })),
        post: (args) => new Promise((resolve, reject) => posts.push({ args, resolve, reject })),
        decode,
        paint: (picture, meta) => events.push(picture ? ['paint', meta.seq] : ['blank']),
        note: (meta) => events.push(['note', meta.seq]),
        guide: (picture, meta) => events.push(picture ? ['guide', meta.seq, meta.point?.label ?? null] : ['unguide']),
        say: (code) => events.push(['say', code]),
        ageChanged,
        hold,
        stillShown,
        paused,
        gone: () => events.push(['gone']),
        clock: () => now + h.skew,
        steady: () => now,
        schedule: (run, ms) => { const timer = { at: now + ms, run }; timers.push(timer); return timer; },
        unschedule: (timer) => { const i = timers.indexOf(timer); if (i >= 0) timers.splice(i, 1); },
    });
    h.stream = stream;
    return h;
}
const meta = (facts = {}) => parseWindowFrame(header(facts));
const png = (width = 320, height = 200) => ({ width, height });
const bitmap = ({ width, height }) => ({ width, height, closed: false, close() { this.closed = true; } });
const posted = (post) => ({ op: post.args.op, seq: post.args.seq, x: post.args.x, y: post.args.y, after: post.args.after });

test('one ticket, one request at a time from after=0, at most every 200 ms, the ticket renewed at 45 s', async () => {
    const h = harness();
    await h.run();
    assert.deepEqual(h.issued, [TARGET]);
    assert.equal(h.reads.length, 1);
    assert.equal(h.reads[0].args.after, 0);
    assert.equal(h.reads[0].args.ticket, TICKET);
    assert.equal(h.timers.length, 0, 'nothing else is asked while a read is out');
    h.advance(30);
    await h.answer(200, meta({ seq: 4 }), png());
    assert.ok(h.issued.length === 1 && h.reads.length === 0);
    assert.deepEqual(h.events, [['paint', 4]]);
    assert.equal(h.timers[0].at - h.now, 170, 'the next start is 200 ms after this one');
    await h.run();
    assert.equal(h.reads[0].args.after, 4);
    await h.answer(204, meta({ seq: 4, frame_age_ms: 900 }));
    assert.deepEqual(h.events.at(-1), ['note', 4]);
    h.advance(45_000);
    await h.run();
    assert.equal(h.issued.length, 2, 'a ticket 45 s old is renewed before the next read');
    assert.equal(h.reads[0].args.ticket, TICKET2);
});

test('the guide is its own snapshot, asked for by its seq while Live moves on, and goes when the facts stop naming it', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 9, guide: { seq: 6, x: 40, y: 30, label: 'Send' } }), png());
    assert.deepEqual(h.events, [['paint', 9]]);
    await h.run();
    assert.equal(h.reads.length, 0, 'the guide is asked for, not a frame');
    assert.deepEqual(posted(h.posts[0]), { op: 'guide', seq: 6, x: undefined, y: undefined, after: 0 });
    assert.equal(h.posts[0].args.ticket, TICKET);
    await h.reply(200, { meta: meta({ seq: 6, point: { x: 40, y: 30, label: 'Send' } }), blob: png() });
    assert.deepEqual(h.events.at(-1), ['guide', 6, 'Send']);
    await h.run();
    assert.equal(h.reads[0].args.after, 9, 'Live goes on from its own frame');
    await h.answer(200, meta({ seq: 10, guide: { seq: 6, x: 40, y: 30, label: 'Send' } }), png());
    assert.deepEqual(h.events.at(-1), ['paint', 10]);
    await h.run();
    assert.equal(h.posts.length, 0, 'a guide shown is not asked for again');
    await h.answer(204, meta({ seq: 10 }));
    assert.deepEqual(h.events.slice(-2), [['note', 10], ['unguide']]);
    // A declined Guide gives Live the next read, even while its old facts are visible.
    await h.run();
    await h.answer(204, meta({ seq: 10, guide: { seq: 8, x: 1, y: 1, label: '' } }));
    await h.run();
    assert.deepEqual(posted(h.posts[0]), { op: 'guide', seq: 8, x: undefined, y: undefined, after: 0 });
    await h.reply(200, { answer: parseWindowAnswer({ ok: false, reason: 'outdated' }) });
    assert.equal(h.events.filter(([kind]) => kind === 'guide').length, 1, 'no picture for a declined guide');
    await h.run();
    await h.answer(204, meta({ seq: 10, guide: { seq: 8, x: 1, y: 1, label: '' } }));
    await h.run();
    assert.equal(h.posts.length, 0);
    assert.equal(h.reads.length, 1);
    // A snapshot whose picture is not the one its facts name is not shown.
    await h.answer(204, meta({ seq: 10, guide: { seq: 11, x: 1, y: 1, label: '' } }));
    await h.run();
    await h.reply(200, { meta: meta({ seq: 11 }), blob: png(640, 400) });
    assert.equal(h.events.filter(([kind]) => kind === 'guide').length, 1);
    // A response for another snapshot is not usable even when its dimensions match.
    await h.run();
    await h.answer(204, meta({ seq: 10, guide: { seq: 12, x: 1, y: 1, label: '' } }));
    await h.run();
    assert.equal(h.posts[0].args.seq, 12);
    await h.reply(200, { meta: meta({ seq: 13 }), blob: png() });
    assert.equal(h.events.filter(([kind]) => kind === 'guide').length, 1);
    assert.equal(h.stream.over, false);
});

for (const [surface, withheld] of [['Live', true], ['Guide', true], ['Live', false], ['Guide', false]]) {
    test(`${surface} 503 ${withheld ? 'withholds both pictures' : 'does not bring back a superseded Guide'}`, async () => {
        const h = harness();
        const mark = (seq) => ({ seq, x: 4, y: 3, label: 'Saved point' });
        await h.run();
        await h.answer(200, meta({ seq: 9, guide: mark(6) }), png());
        await h.run();
        await h.reply(200, { meta: meta({ seq: 6, point: mark(6) }), blob: png() });
        assert.deepEqual(h.events.at(-1), ['guide', 6, 'Saved point']);
        await h.run();
        const seen = h.events.length;
        if (surface === 'Guide') {
            await h.answer(204, meta({ seq: 9, guide: mark(7) }));
            await h.run();
            assert.equal(h.posts[0].args.seq, 7);
            await h.reply(503, { withheld });
        } else {
            await h.answer(503, null, null, withheld);
        }
        assert.deepEqual(h.events.slice(seen + (surface === 'Guide' ? 1 : 0)),
            withheld ? [['unguide'], ['blank'], ['say', 'unavailable']]
                : surface === 'Live' ? [] : [['unguide']]);
        assert.equal(h.stream.over, false);
        await h.run();
        assert.equal(h.reads[0].args.after, withheld ? 0 : 9);
        h.stream.end();
    });
}

test('a command goes next and once; its answer says what came of it, and one that never answered is never sent again', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 4 }), png());
    const located = h.stream.command('locate', { seq: 4, x: 10, y: 12 });
    assert.equal(h.timers.length, 1);
    assert.equal(h.timers[0].at, h.now, 'a waiting step is brought forward');
    await h.run();
    assert.deepEqual(posted(h.posts[0]), { op: 'locate', seq: 4, x: 10, y: 12, after: 4 });
    const answer = parseWindowAnswer({ ok: true, seq: 4, input_held: false, hold_generation: 0, control: null }, 'locate');
    await h.reply(200, { answer });
    assert.deepEqual(await located, { status: 'ok', answer });
    const taken = h.stream.command('take');
    await h.run();
    await h.reply(200, { answer: parseWindowAnswer({ ok: false, reason: 'busy_window' }) });
    assert.equal((await taken).status, 'declined');
    const given = h.stream.command('give');
    await h.run();
    h.posts.shift().reject(new Error('offline'));
    await flush();
    assert.deepEqual(await given, { status: 'unreachable', answer: null });
    await h.run();
    assert.equal(h.posts.length, 0, 'nothing sends it again: the next request is a read');
    assert.equal(h.reads.length, 1);
    await h.answer(204, meta({ seq: 4, input_held: true }));
    for (const [status, word] of [[400, 'invalid'], [503, 'busy'], [500, 'failed']]) {
        const sent = h.stream.command('clear');
        await h.run();
        await h.reply(status);
        assert.equal((await sent).status, word, String(status));
    }
    assert.deepEqual(await h.stream.command('guide', { seq: 1 }), { status: 'closed', answer: null }, 'the guide is the stream\'s own');
    assert.deepEqual(await h.stream.command('click', { x: 1, y: 1 }), { status: 'closed', answer: null });
    const ended = h.stream.command('take');
    await h.run();
    await h.reply(409, { answer: parseWindowAnswer({ ok: false, reason: 'revoked' }) });
    assert.equal((await ended).status, 'ended');
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'ended']]);
    assert.equal(h.stream.over, true);
    assert.deepEqual(await h.stream.command('give'), { status: 'closed', answer: null });
});

test('a queued locate keeps its selected frame when an in-flight read advances Live', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 4 }), png());
    await h.run();
    const selected = h.stream.command('locate', { seq: 4, x: 10, y: 12 });
    await h.answer(200, meta({ seq: 5 }), png());
    assert.deepEqual(h.events.at(-1), ['paint', 5]);
    await h.run();
    assert.deepEqual(posted(h.posts[0]), { op: 'locate', seq: 4, x: 10, y: 12, after: 5 });
    const answer = parseWindowAnswer({ ok: true, seq: 4, input_held: false, hold_generation: 0, control: null,
        observation: { control: null, observed_at_ms: 1_797_760_000_000, live_seq: 5 } }, 'locate');
    await h.reply(200, { answer });
    assert.deepEqual(await selected, { status: 'ok', answer });
    assert.equal(answer.control, null);
    assert.equal(answer.observation.liveSeq, 5);
    await h.run();
    assert.equal(h.posts.length, 0, 'no second locate on the newer frame');
    assert.equal(h.reads[0].args.after, 5);
    h.stream.end();
});

test('a command the view ended before is closed; one that left without an answer is not known to have happened', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 4 }), png());
    const sent = h.stream.command('take');
    await h.run();
    assert.equal(h.posts.length, 1);
    const queued = h.stream.command('give');
    h.stream.end();
    assert.equal(h.posts[0].args.signal.aborted, false, 'a Take that has left is not cancelled: its answer still counts');
    assert.deepEqual(await queued, { status: 'closed', answer: null });
    h.posts.shift().reject(new Error('aborted'));
    await flush();
    assert.deepEqual(await sent, { status: 'unreachable', answer: null });

    const late = harness();
    await late.run();
    await late.answer(200, meta({ seq: 4 }), png());
    const held = late.stream.command('take');
    await late.run();
    late.stream.end();
    const answer = parseWindowAnswer({ ok: true, input_held: true, hold_generation: 1 });
    await late.reply(200, { answer });
    assert.deepEqual(await held, { status: 'ok', answer }, 'an answer that came is still the command\'s');
    assert.deepEqual(late.events, [['paint', 4]], 'and nothing is painted for it');
});

test('a command the core says the window never answered is not known to have happened, even where the view ends', async () => {
    for (const [status, over] of [[503, false], [403, false], [409, true]]) {
        const h = harness();
        await h.run();
        await h.answer(200, meta({ seq: 4 }), png());
        const given = h.stream.command('give', { holdGeneration: 1 });
        await h.run();
        await h.reply(status, { unconfirmed: true });
        assert.deepEqual(await given, { status: 'unreachable', answer: null }, String(status));
        assert.equal(h.stream.over, over, String(status));
        h.stream.end();
    }
    const late = harness();  // the view ended before the core's word came
    await late.run();
    await late.answer(200, meta({ seq: 4 }), png());
    const given = late.stream.command('give', { holdGeneration: 1 });
    await late.run();
    late.stream.end();
    await late.reply(503, { unconfirmed: true });
    assert.deepEqual(await given, { status: 'unreachable', answer: null });
});

test('a cleared guide goes at once and can be shown again on the same frame before the next poll', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 9, guide: { seq: 6, x: 4, y: 3, label: 'Send' } }), png());
    await h.run();
    await h.reply(200, { meta: meta({ seq: 6, point: { x: 4, y: 3, label: 'Send' } }), blob: png() });
    const cleared = h.stream.command('clear');
    await h.run();
    await h.reply(200, { answer: parseWindowAnswer({ ok: true }) });
    assert.equal((await cleared).status, 'ok');
    assert.deepEqual(h.events.at(-1), ['unguide']);
    await h.run();
    await h.answer(204, meta({ seq: 9, guide: { seq: 6, x: 4, y: 3, label: 'Send' } }));
    await h.run();
    assert.equal(h.reads.length, 0);
    assert.equal(h.posts[0].args.op, 'guide');
    assert.equal(h.posts[0].args.seq, 6);
    await h.reply(200, { meta: meta({ seq: 6, point: { x: 22, y: 3, label: 'Next' } }), blob: png() });
    assert.deepEqual(h.events.at(-1), ['guide', 6, 'Next']);
    // A successful Clear also forgets a newer guide that has not been requested yet.
    await h.run();
    await h.answer(200, meta({ seq: 10, guide: { seq: 8, x: 4, y: 3, label: 'Send' } }), png());
    const again = h.stream.command('clear');
    await h.run();
    assert.equal(h.posts[0].args.op, 'clear');
    await h.reply(200, { answer: parseWindowAnswer({ ok: true }) });
    assert.equal((await again).status, 'ok');
    assert.deepEqual(h.events.at(-1), ['unguide']);
    await h.run();
    assert.deepEqual([h.posts.length, h.reads.length], [0, 1], 'snapshot 8 is not requested');
});

test('a guide answer or decode completed after the view ended is never shown', async () => {
    const named = { guide: { seq: 6, x: 4, y: 3, label: 'Send' } };
    const snapshot = { meta: meta({ seq: 6, point: { x: 4, y: 3, label: 'Send' } }), blob: png() };
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 9, ...named }), png());
    await h.run();
    assert.equal(h.posts[0].args.op, 'guide');
    h.stream.end();
    await h.reply(200, snapshot);
    assert.deepEqual([h.events, h.timers.length], [[['paint', 9]], 0]);

    const decodes = [];
    const late = harness({ decode: () => new Promise((resolve) => decodes.push(resolve)) });
    await late.run();
    await late.answer(200, meta({ seq: 9, ...named }), png());
    decodes.shift()(bitmap(png()));
    await flush();
    await late.run();
    await late.reply(200, snapshot);
    assert.equal(decodes.length, 1, 'the guide is being decoded');
    late.stream.end();
    const picture = bitmap(png());
    decodes.shift()(picture);
    await flush();
    assert.equal(picture.closed, true, 'the late bitmap is released');
    assert.deepEqual([late.events, late.timers.length], [[['paint', 9]], 0]);
});

test('a guide snapshot that cannot be had now never holds Live up: reads go on, and the guide is asked for a while later', async () => {
    const h = harness();
    const named = { guide: { seq: 6, x: 4, y: 3, label: 'Send' } };
    await h.run();
    await h.answer(200, meta({ seq: 9, ...named }), png());
    await h.run();
    assert.equal(h.posts[0].args.op, 'guide');
    await h.reply(503);
    assert.equal(Math.min(...h.timers.map(({ at }) => at)) - h.now, 200, 'Live goes on at its own pace');
    await h.run();
    assert.equal(h.posts.length, 0, 'not the guide again at once');
    assert.equal(h.reads.length, 1, 'a read');
    await h.answer(200, meta({ seq: 10, ...named }), png());
    assert.deepEqual(h.events.at(-1), ['paint', 10]);
    await h.run();
    assert.equal(h.reads.length, 1, 'still reading while the guide waits');
    await h.answer(204, meta({ seq: 10, ...named }));
    h.advance(1_000);
    await h.run();
    assert.equal(h.posts[0].args.op, 'guide', 'asked for again a while later');
    h.posts.shift().reject(new Error('offline'));
    await flush();
    await h.run();
    assert.equal(h.reads.length, 1, 'no answer holds Live up either');
    await h.answer(204, meta({ seq: 10, ...named }));
    h.advance(1_000);
    await h.run();
    await h.reply(200, { meta: meta({ seq: 6, point: { x: 4, y: 3, label: 'Send' } }), blob: png() });
    assert.deepEqual(h.events.at(-1), ['guide', 6, 'Send']);
    assert.equal(h.events.some(([kind]) => kind === 'blank' || kind === 'say'), false, 'Live was never blanked for the guide');
    assert.equal(h.stream.over, false);
});

test('out of sight a view asks for nothing, and looks again later', async () => {
    let hidden = true;
    const h = harness({ paused: () => hidden });
    await h.run();
    assert.equal(h.reads.length + h.posts.length, 0);
    assert.equal(h.timers[0].at - h.now, 600);
    hidden = false;
    await h.run();
    assert.equal(h.reads.length, 1);
});

test('one missed read changes nothing, 3 s unanswered blank Live; a wrong size or session is not shown; 409 ends', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta(), png());
    const answered = h.now;
    await h.run();
    await h.answer(503);
    assert.deepEqual(h.events, [['paint', 4]], 'the picture and its words stay');
    await h.run();
    assert.deepEqual([h.now - answered, h.reads[0].args.after], [1_200, 4], 'asked again a second later, for that picture');
    await h.run();  // three seconds run out while that read is still out
    assert.deepEqual([h.now - answered, h.events.slice(1)], [3_000, [['blank'], ['say', 'unavailable']]]);
    await h.answer(200, meta({ seq: 5 }), png(640, 400));
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'unavailable']], 'a picture that is not the header says is not shown');
    await h.run();
    assert.equal(h.reads[0].args.after, 0, 'a blank view asks for a whole picture');
    await h.answer(409);
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'ended']]);
    assert.equal(h.timers.length, 0);
    assert.equal(h.stream.over, true);

    const other = harness();
    await other.run();
    await other.answer(200, meta({ session_id: OTHER }), png());
    assert.deepEqual(other.events, [['blank'], ['say', 'ended']], 'another session is not this view');
});

test('an early 403 is the ticket on its way: the pixels go and it is asked once more, then the view stops', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta(), png());
    await h.run();
    h.advance(100);
    await h.answer(403);
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'opening']]);
    assert.equal(h.timers[0].at - h.now, 250);
    await h.run();
    assert.equal(h.reads[0].args.ticket, TICKET, 'the same ticket, still on its way');
    assert.equal(h.reads[0].args.after, 0);
    await h.answer(403);
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'refused']]);
    assert.equal(h.issued.length, 1, 'no new ticket is asked for');
    assert.equal(h.stream.over, true);

    const late = harness();
    await late.run();
    late.advance(3_000);
    await late.answer(403);
    assert.deepEqual(late.events, [['blank'], ['say', 'refused']], 'a 403 long after issuance is a refusal');

    const refused = harness();
    refused.ticketAnswer = '';
    await refused.run();
    assert.equal(refused.reads.length, 0, 'no ticket, no read');
    assert.deepEqual(refused.events, [['blank'], ['say', 'refused']]);

    const thrown = harness();
    thrown.ticketAnswer = Promise.reject(new Error('the bridge went away'));
    await thrown.run();
    assert.deepEqual(thrown.events, [['blank'], ['say', 'refused']], 'a failed bridge call is a refusal, never an unhandled one');
});

test('a 204 that is missing its facts or names another picture blanks the one shown', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 4 }), png());
    await h.run();
    await h.answer(204, null);
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'opening']]);
    await h.run();
    assert.equal(h.reads[0].args.after, 0);
    await h.answer(200, meta({ seq: 4 }), png());
    await h.run();
    await h.answer(204, meta({ seq: 4, image_width: 640, image_height: 400 }));
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'opening']]);
    await h.run();
    await h.answer(200, meta({ seq: 4 }), png());
    await h.run();
    await h.answer(204, meta({ seq: 4, window_id: 42 }));
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'opening']], 'a different window cannot update the old pixels');
});

test('closing cancels the read and paints nothing that answers late; a view no longer shown ends once', async () => {
    const h = harness();
    await h.run();
    const { args } = h.reads[0];
    h.stream.end();
    assert.equal(args.signal.aborted, true);
    await h.answer(200, meta(), png());
    assert.deepEqual(h.events, [], 'no late revival');
    assert.equal(h.timers.length, 0);

    let shown = true;
    const g = harness({ stillShown: () => shown });
    await g.run();
    shown = false;
    await g.answer(200, meta(), png());
    assert.deepEqual(g.events, [['gone']]);
    assert.equal(g.reads.length + g.timers.length, 0);
    assert.equal(g.stream.over, true);
});

test('an unreachable core blanks and asks again later', async () => {
    const h = harness();
    await h.run();
    h.reads.shift().reject(new Error('offline'));
    await flush();
    assert.deepEqual(h.events, [['blank'], ['say', 'unreachable']]);
    assert.equal(h.timers[0].at - h.now, 1_000);
});

test('one session\'s requests wait for each other; another session\'s, the same member\'s too, never wait behind them', async () => {
    const lanes = createRequestLanes();
    const started = [];
    const pending = new Map();
    const start = (key, name) => lanes(key)(() => new Promise((resolve) => { started.push(name); pending.set(name, resolve); }));
    const first = start(SESSION, 'first');
    const second = start(SESSION, 'second');
    const sibling = start(OTHER, 'sibling');
    await flush();
    assert.deepEqual(started, ['first', 'sibling']);
    pending.get('first')('one');
    assert.equal(await first, 'one');
    await flush();
    assert.deepEqual(started, ['first', 'sibling', 'second']);
    const failing = lanes('c'.repeat(32))(() => Promise.reject(new Error('no')));
    const next = start('c'.repeat(32), 'after a failure');
    await assert.rejects(failing);
    await flush();
    assert.ok(started.includes('after a failure'), 'a failed run lets the next one go');
    for (const resolve of pending.values()) resolve();
    await Promise.all([second, sibling, next]);
});

test('Live ages during one unanswered poll and on re-entry; the same frame cannot become younger', async () => {
    let paused = false;
    const ages = [];
    const h = harness({ paused: () => paused, ageChanged: (age) => ages.push(age) });
    await h.run();
    h.advance(1000);
    await h.answer(200, meta({ frame_age_ms: 1000 }), png());
    assert.equal(ages.at(-1), 2000);
    await h.run();  // the next GET starts and stays unanswered
    await h.run();  // the independent age timer still reaches 3000
    assert.deepEqual([ages.at(-1), h.reads.length], [3000, 1]);
    paused = true;
    h.stream.refreshAge();
    h.advance(5000);
    assert.equal(ages.at(-1), 3000);
    paused = false;
    h.stream.refreshAge();
    assert.equal(ages.at(-1), 8000);
    await h.answer(204, meta({ frame_age_ms: 1 }));
    assert.equal(ages.at(-1), 8000);
    h.stream.end();
    assert.equal(h.timers.length, 0);
});

// A still window's one picture, captured a minute before the view opens, answered again each second for 5 s.
// `confirmation(second)` is the age of the capture's last confirmation as the core states it then.
async function stillPicture(confirmation) {
    const ages = [], told = [];
    const h = harness({ ageChanged: (age) => ages.push(age) });
    for (let second = 0; second <= 5; second += 1) {
        if (second) h.advance(1000);
        await h.run();
        await h.answer(second ? 204 : 200,
            meta({ frame_age_ms: 60_000 + second * 1000, confirmed_age_ms: confirmation(second) }), second ? null : png());
        told.push(ages.at(-1));
    }
    h.stream.end();
    return told;
}

test('a still picture the capture keeps confirming is as old as its last confirmation, not its capture', async () => {
    assert.deepEqual(await stillPicture(() => 100), [100, 100, 100, 100, 100, 100]);
});

test('without new confirmations a still picture ages from the last one, however often the core answers', async () => {
    assert.deepEqual(await stillPicture((second) => 100 + second * 1000), [100, 1100, 2100, 3100, 4100, 5100]);
});

test('blank Live names its app and Guide without borrowing any picture facts', () => withScope(async () => {
    const hold = { session_id: SESSION, app: '  Notes  ', input_held: false, hold_generation: 0 };
    const mark = { seq: 6, x: 4, y: 3, label: 'Saved point' };
    let payload = { ...hold, guide: mark };
    globalThis.fetch = async () => new Response(null, { status: 204, headers: {
        'X-Window-Preview-State': 'blank', 'X-Window-Preview-Hold': JSON.stringify(payload),
    } });
    const ask = () => readWindowPreview({ ...TARGET, ticket: TICKET });
    const first = (await ask()).blank;
    assert.deepEqual(first, { held: false, holdGeneration: 0, pending: false, app: 'Notes', guide: mark });
    payload = { ...hold, input_held: true, hold_generation: 1, hold_scope: 'd'.repeat(64) };
    assert.equal((await ask()).blank.holdScope, payload.hold_scope);
    payload = { ...hold, session_id: OTHER, app: 'TextEdit' };
    assert.equal((await ask()).blank, null);
    payload = hold;
    const cleared = (await ask()).blank;
    const h = harness();
    await h.run();
    await h.answer(204, null, null, false, first);
    await h.run();
    assert.equal(h.posts[0].args.seq, 6);
    await h.reply(200, { meta: meta({ seq: 6, point: mark }), blob: png() });
    assert.deepEqual(h.events.at(-1), ['guide', 6, 'Saved point']);
    await h.run();
    await h.answer(204, null, null, false, cleared);
    assert.deepEqual(h.events.slice(-2), [['guide', 6, 'Saved point'], ['unguide']], 'a repeated blank does not blank again');
    h.stream.end();
}));

test('the Guide keeps ageing without a Live picture, also while a poll is unanswered', async () => {
    const ages = [];
    const h = harness({ ageChanged: (...both) => ages.push(both) });
    const mark = { seq: 6, x: 4, y: 3, label: 'Saved point' };
    const blank = { held: false, holdGeneration: 0, pending: false, app: 'Notes', guide: mark };
    await h.run();
    await h.answer(204, null, null, false, blank);
    await h.run();  // the Guide's snapshot
    await h.reply(200, { meta: meta({ seq: 6, point: mark }), blob: png() });
    await h.run();  // the next read starts and stays unanswered
    const told = ages.length;
    h.skew = -3_600_000;  // the wall clock is set an hour back
    await h.run();  // the Guide's own age tick
    assert.deepEqual([ages.slice(told), h.reads.length], [[[null, 1_000]], 1]);
    h.stream.end();
    assert.equal(h.timers.length, 0);
});

test('a read without any answer leaves the picture and who holds it, until 3 s after the last answered one', async () => {
    const holds = [];
    const h = harness({ hold: (facts) => holds.push(facts ? facts.held : null) });
    const miss = async () => {
        await h.run();
        h.reads.shift().reject(new Error('offline'));
        await flush();
    };
    await h.run();
    await h.answer(200, meta({ input_held: true }), png());
    await miss();
    assert.deepEqual([h.events, holds], [[['paint', 4]], [true]]);
    await h.run();
    await h.answer(204, meta({ input_held: true }));
    const answered = h.now;
    assert.equal(h.timers.length, 1, 'an answered read owes no blank');
    await miss();
    await h.run();  // this read stays out
    await h.run();
    assert.deepEqual([h.now - answered, h.events.slice(-2), holds.at(-1)], [3_000, [['blank'], ['say', 'unreachable']], null]);
    h.stream.end();
    assert.equal(h.timers.length, 0);
});

test('a request that hangs never leaves the words on control older than 3 s after the last answered read', async () => {
    const holds = [];
    let hidden = false;
    const h = harness({ hold: (facts) => holds.push(facts ? facts.held : null), paused: () => hidden });
    const lapse = async () => {
        await h.run();  // the request goes out and stays out
        await h.run();  // the blank's own timer
    };
    await h.run();
    await h.answer(200, meta({ input_held: true }), png());
    let answered = h.now;
    await lapse();
    assert.deepEqual([h.now - answered, h.events.slice(1), holds], [3_000, [['blank'], ['say', 'unreachable']], [true, null]]);
    assert.equal(h.timers.length, 0, 'once blank, nothing more is owed');
    await h.answer(204, meta({ input_held: true }));  // about the picture that went
    await h.run();
    assert.equal(h.reads[0].args.after, 0);
    await h.answer(200, meta({ input_held: true }), png());
    assert.deepEqual([h.events.at(-1), holds.at(-1)], [['paint', 4], true], 'the next whole answer brings it back');

    hidden = true;
    const seen = h.events.length;
    for (let i = 0; i < 8; i += 1) await h.run();  // well past 3 s out of sight
    assert.deepEqual([h.events.length, h.reads.length, h.timers.length], [seen, 0, 1], 'a view out of sight is left as it is');
    hidden = false;
    await h.run();
    assert.deepEqual([h.reads.length, h.timers.length], [1, 0], 'and owes no blank for the time it did not ask');
    h.stream.end();
});

test('a command that has the turn loses only the word on control after 3 s: the pictures stay, a slow Point lands', async () => {
    const holds = [];
    const h = harness({ hold: (facts) => holds.push(facts ? facts.held : null) });
    await h.run();
    await h.answer(200, meta({ input_held: true }), png());
    const answered = h.now;
    const located = h.stream.command('locate', { seq: 4, x: 1, y: 1 });
    await h.run();  // it goes out and stays out
    await h.run();  // 3 s after the last answered read
    assert.deepEqual([h.now - answered, h.events, holds], [3_000, [['paint', 4]], [true, null]]);
    h.advance(1_000);  // a Point may take 4 s
    const answer = parseWindowAnswer({ ok: true, seq: 4, input_held: true, hold_generation: 1, control: null }, 'locate');
    await h.reply(200, { answer });
    assert.deepEqual(await located, { status: 'ok', answer });
    await h.run();
    assert.equal(h.reads[0].args.after, 4, 'the picture was never dropped');
    await h.answer(204, meta({ input_held: true }));
    assert.deepEqual([h.events.at(-1), holds.at(-1)], [['note', 4], true], 'the next answered read says it again');
    h.stream.end();
});

test('the words on control run out while a picture is still being decoded, and a late picture brings none back', async () => {
    const opened = async () => {
        const holds = [], ages = [], decodes = [];
        const h = harness({ hold: (facts) => holds.push(facts ? facts.held : null), ageChanged: (age) => ages.push(age),
            decode: () => new Promise((resolve) => decodes.push(resolve)) });
        await h.run();
        await h.answer(200, meta({ input_held: true }), png());
        return { h, holds, ages, decoded: () => { decodes.shift()(bitmap(png())); return flush(); } };
    };
    const slow = await opened();
    await slow.h.run();  // 3 s after that answer
    assert.deepEqual([slow.h.events, slow.holds], [[['blank'], ['say', 'blank']], [true, null]]);
    slow.h.advance(1_000);
    await slow.decoded();
    assert.deepEqual([slow.h.events.at(-1), slow.ages.at(-1), slow.holds], [['paint', 4], 4_120, [true, null]]);
    await slow.h.run();
    await slow.h.answer(204, meta({ input_held: true }));
    assert.equal(slow.holds.at(-1), true, 'the next answered read says it again');
    slow.h.stream.end();

    const edge = await opened();  // decoded just in time, the next request just too late
    edge.h.advance(2_999);
    await edge.decoded();
    assert.deepEqual(edge.holds, [true]);
    edge.h.advance(1);
    await edge.h.run();
    assert.deepEqual(edge.holds, [true, null]);
    edge.h.stream.end();
});

test('a span is the larger of the two clocks\': a wall clock set back confirms nothing, and sleep still counts', async () => {
    const holds = [], ages = [];
    const h = harness({ hold: (facts) => holds.push(facts ? facts.held : null), ageChanged: (age) => ages.push(age) });
    await h.run();
    await h.answer(200, meta({ input_held: true, confirmed_age_ms: 0 }), png());
    const answered = h.now;
    h.skew = -3_600_000;  // the wall clock is set an hour back
    while (h.timers.some((timer) => timer.at <= answered + 3_000)) await h.run();  // the next read stays out
    assert.deepEqual([h.events.slice(1), holds, ages.at(-1)], [[['blank'], ['say', 'unreachable']], [true, null], 3_000]);
    h.stream.end();

    const slept = harness({ ageChanged: (age) => ages.push(age) });
    await slept.run();
    await slept.answer(200, meta({ confirmed_age_ms: 0 }), png());
    slept.skew = 600_000;  // a Mac asleep: performance.now stood still
    slept.stream.refreshAge();
    assert.equal(ages.at(-1), 600_000);
    slept.stream.end();
});
