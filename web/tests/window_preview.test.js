// App Cast on a running task's card (window_preview.js): the window's one read (all four query parameters, the ticket
// and the profile scope, no cache), the frame header's facts, which card may offer the view, and the stream: one ticket
// at a time renewed at 45 s, one request at a time at most every 200 ms, a guide snapshot accepted below the live seq,
// a 204's new point laid only over its own picture, 503 blanks and asks again, 409 ends, an early 403 is the ticket on
// its way, and nothing answering after the view ended is painted. The card's DOM, the canvas pixels under the mark and
// the desktop bridge's call are walked on the real page (tests/test_window_preview_browser.py).
import assert from 'node:assert/strict';
import test from 'node:test';

import { closeWindowPreviews, createWindowStream, followWindowPreviews, parseWindowFrame, readWindowPreview,
    windowPreviewTarget } from '../modules/window_preview.js';

const SESSION = 'a'.repeat(32);
const OTHER = 'b'.repeat(32);
const TICKET = 'c'.repeat(64);
const TICKET2 = 'd'.repeat(64);
const SCOPE = '0123456789abcdef';
const TARGET = { taskId: 't-cast', attempt: 2, room: 7, session: SESSION };
const flush = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
// ASCII JSON, as the core sends a header: anything else is escaped.
const header = (facts = {}) => JSON.stringify({ session_id: SESSION, seq: 4, image_width: 320, image_height: 200, frame_age_ms: 120,
    app: 'TextEdit', window_id: 41, point: null, ...facts }).replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`);

test('one read sends all four query parameters (after=0 before any frame), the ticket and the profile scope, uncached', async () => {
    const seen = [];
    const before = { fetch: globalThis.fetch, document: globalThis.document };
    globalThis.document = { querySelector: (selector) => (selector.includes('meta') ? { content: SCOPE } : null) };
    globalThis.fetch = async (url, init) => {
        seen.push({ url, init });
        const png = seen.length === 1;
        return { status: png ? 200 : 204, headers: new Map([['X-Window-Frame', header()], ['Content-Type', 'image/png']]),
            blob: async () => ({ png: true }) };
    };
    try {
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
    } finally {
        globalThis.fetch = before.fetch;
        globalThis.document = before.document;
    }
});

test('the frame header holds together or is nothing; a point outside the picture keeps a guide without a mark', () => {
    assert.deepEqual(parseWindowFrame(header()), { session: SESSION, seq: 4, width: 320, height: 200, age: 120, app: 'TextEdit',
        guide: false, point: null });
    const guided = parseWindowFrame(header({ point: { x: 300, y: 10, label: '  Отправить\u00a0  сейчас → ' } }));
    assert.match(header({ point: { x: 1, y: 1, label: 'Отправить' } }), /^[\x20-\x7e]+$/);
    assert.equal(guided.guide, true);
    assert.deepEqual(guided.point, { x: 300, y: 10, label: 'Отправить сейчас →' });
    const outside = parseWindowFrame(header({ point: { x: 321, y: 10, label: 'Off' } }));
    assert.equal(outside.guide, true);
    assert.equal(outside.point, null);
    for (const bad of ['', 'not json', '[]', header({ session_id: 'A'.repeat(32) }), header({ seq: -1 }), header({ image_width: 0 }),
        header({ image_height: 20000 }), header({ seq: 1.5 })]) assert.equal(parseWindowFrame(bad), null, bad);
});

function works(member, extra = {}) {
    const work = { work_id: 't-cast', room: 7, confirmed: true, episode: { task_id: 't-cast', live: true },
        members: { ids: ['t-cast'], states: { 't-cast': member } }, ...extra };
    return { works: [work], memberStates: new Map([['t-cast', member]]), memberReadFailed: false };
}
// WorkMemberState as the core publishes it: `window_preview` is the view's session id alone, beside the member's own
// attempt and phase.
const MEMBER = { activity: 'working', transition: 'none', call: '', live: true, release: 'self', confirmed: true, turn: [],
    because: [], tails: [], mark: 'moving', task_attempt: 2, window_preview: SESSION };
const card = (extra = {}) => ({ groupId: 't-cast', root: { dataset: {} }, finished: false, cardAttempt: 2, ...extra });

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

test('a card offers the view only from its own confirmed working or waiting member state for the attempt it shows', () => {
    assert.deepEqual(windowPreviewTarget(card(), works(MEMBER), 7), TARGET);
    assert.deepEqual(windowPreviewTarget(card({ cardAttempt: null }), works(MEMBER), 7), TARGET);
    assert.deepEqual(windowPreviewTarget(card(), works({ ...MEMBER, activity: 'waiting' }), 7), TARGET);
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
        'an object, not the session': [card(), works({ ...MEMBER, window_preview: { session_id: SESSION } })],
        'a bad session': [card(), works({ ...MEMBER, window_preview: SESSION.toUpperCase() })],
        'no attempt': [card(), works({ ...MEMBER, task_attempt: undefined })],
        'a text attempt': [card(), works({ ...MEMBER, task_attempt: '2' })],
        'no view': [card(), works({ ...MEMBER, window_preview: '' })],
        'a failed read': [card(), { ...works(MEMBER), memberReadFailed: true }],
        'a stale member copy': [card(), { ...works(MEMBER), memberStates: new Map([['t-cast', { ...MEMBER }]]) }],
    };
    for (const [why, [record, state]] of Object.entries(refused)) assert.equal(windowPreviewTarget(record, state, 7), null, why);
    assert.equal(windowPreviewTarget(card(), works(MEMBER), '7'), null, 'the room is the chat id, an integer');
    assert.equal(windowPreviewTarget(card(), works(MEMBER), 7, new Set(['t-cast'])), null, 'a Presence turn');
});

// A stream on a hand-turned clock: `run()` fires the next scheduled step; reads and tickets answer when told.
function harness({ stillShown = () => true } = {}) {
    let now = 1_000;
    const timers = [];
    const reads = [];
    const issued = [];
    const events = [];
    const h = {
        timers, reads, issued, events,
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
        answer(status, meta = null, blob = null) { reads.shift().resolve({ status, meta, blob }); return flush(); },
    };
    const stream = createWindowStream({
        target: TARGET,
        issue: (target) => { issued.push(target); return h.ticketAnswer ?? (issued.length > 1 ? TICKET2 : TICKET); },
        read: (args) => new Promise((resolve, reject) => reads.push({ args, resolve, reject })),
        decode: async (blob) => ({ width: blob.width, height: blob.height, closed: false, close() { this.closed = true; } }),
        paint: (picture, meta) => events.push(picture ? ['paint', meta.seq, meta.point?.label ?? null] : ['blank']),
        note: (meta) => events.push(['note', meta.seq, meta.point?.label ?? null]),
        say: (code) => events.push(['say', code]),
        stillShown,
        gone: () => events.push(['gone']),
        clock: () => now,
        schedule: (run, ms) => { const timer = { at: now + ms, run }; timers.push(timer); return timer; },
        unschedule: (timer) => { const i = timers.indexOf(timer); if (i >= 0) timers.splice(i, 1); },
    });
    h.stream = stream;
    return h;
}
const meta = (facts = {}) => parseWindowFrame(header(facts));
const png = (width = 320, height = 200) => ({ width, height });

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
    assert.deepEqual(h.events, [['paint', 4, null]]);
    assert.equal(h.timers[0].at - h.now, 170, 'the next start is 200 ms after this one');
    await h.run();
    assert.equal(h.reads[0].args.after, 4);
    await h.answer(204, meta({ seq: 4, frame_age_ms: 900 }));
    assert.deepEqual(h.events.at(-1), ['note', 4, null]);
    h.advance(45_000);
    await h.run();
    assert.equal(h.issued.length, 2, 'a ticket 45 s old is renewed before the next read');
    assert.equal(h.reads[0].args.ticket, TICKET2);
});

test('a guide snapshot below the live seq is shown; a 204 moves its point only over the same picture', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta({ seq: 9 }), png());
    await h.run();
    await h.answer(200, meta({ seq: 6, point: { x: 40, y: 30, label: 'Send' } }), png());
    assert.deepEqual(h.events.at(-1), ['paint', 6, 'Send'], 'the pinned reference is accepted though older than the live frame');
    await h.run();
    assert.equal(h.reads[0].args.after, 6);
    await h.answer(204, meta({ seq: 6, point: { x: 80, y: 30, label: 'Cancel' } }));
    assert.deepEqual(h.events.at(-1), ['note', 6, 'Cancel']);
    await h.run();
    await h.answer(204, meta({ seq: 9, point: null }));
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'opening']], 'facts of another picture are not laid over this one');
    await h.run();
    assert.equal(h.reads[0].args.after, 0, 'the whole frame is asked for then');
    await h.answer(200, meta({ seq: 10, point: null }), png());
    assert.deepEqual(h.events.at(-1), ['paint', 10, null], 'the guide cleared: live again');
});

test('503 blanks and asks again; a frame of another size or session is not shown; 409 ends', async () => {
    const h = harness();
    await h.run();
    await h.answer(200, meta(), png());
    await h.run();
    await h.answer(503);
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'unavailable']]);
    assert.equal(h.timers[0].at - h.now, 1_000);
    await h.run();
    assert.equal(h.reads[0].args.after, 0);
    await h.answer(200, meta({ seq: 5 }), png(640, 400));
    assert.deepEqual(h.events.slice(-2), [['blank'], ['say', 'unavailable']], 'a picture that is not the header says is not shown');
    await h.run();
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
