// What an answer's model received of each owner file, under its words (ouroboros/attachment_access_rows.py rows;
// docs/DESIGN.md "Chat attachments"). The sentences are the ones tests/test_attachment_access.py expects from the
// CLI and Telegram, so all three surfaces say the same thing. The last test is the room's acknowledgement of a changed
// sharing permission (room_notice.js).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { accessLines, paintAttachmentAccess, resayAttachmentAccess } from '../modules/chat_attachment_receipts.js';
import { holdMediaSharingNotice, showMediaSharingSaved } from '../modules/room_notice.js';
import { showToast } from '../modules/toast.js';
import { NodeStub } from './chat_decision_fixture.js';
import { installDomDouble } from './dom_double.js';

class Element extends NodeStub {
    get parentElement() { return this.parentNode || null; }
    get firstElementChild() { return this.children[0] || null; }
    get lastElementChild() { return this.children.at(-1) || null; }
    replaceChildren(...nodes) {
        this.replaced = (this.replaced || 0) + 1;
        [...this.children].forEach((child) => child.remove());
        this.append(...nodes);
    }
}

function page() {
    const prior = globalThis.document;
    globalThis.document = { createElement: (tag) => new Element(tag) };
    const node = (className) => Object.assign(new Element('div'), { className });
    const bubble = node('chat-bubble');
    bubble.append(node('sender'), node('message'), node('msg-time'));
    const feed = node('chat-messages');
    feed.append(bubble);
    return { bubble, feed, restore: () => { globalThis.document = prior; } };
}

const ROWS = [
    { n: 1, name: 'cat.png', kind: 'image', access: 'original', by: 'model-a' },
    { n: 2, name: 'notes.txt', kind: 'file', access: 'read', whole: true, by: 'model-a' },
    { n: 3, name: 'plan.txt', kind: 'file', access: 'read', part: { percent: 40 }, by: 'model-a' },
    { n: 4, name: 'six.png', kind: 'image', access: 'path', why: 'image_count_limit', limit: 5 },
    { n: 5, name: 'talk.mp3', kind: 'audio', access: 'omitted', why: 'request_too_large' },
    { n: 6, name: 'clip.mp4', kind: 'video', access: 'sample', by: 'vision-model', other: true,
        part: { from_sec: 0, to_sec: 4.5, frames: 12, sound: true } },
    { n: 7, name: 'doc.pdf', kind: 'pdf', access: 'sample', by: 'vision-model', other: true, part: { pages: '3,5-6', of: 20 } },
    { n: 8, name: 'cat.png', kind: 'image', access: 'original', by: 'model-a', other: true },
    { n: 9, name: 'odd.bin', kind: 'file', access: 'unknown' },
    { n: 11, name: 'deck.mp4', kind: 'video', access: 'original', by: 'model-a', later: true, why: 'request_too_large' },
    { n: 12, name: 'x.png', kind: 'image', access: 'original', by: 'model-b', other: true, later: true, why: 'caption' },
];

test('a file the answering model received whole leaves the gaps list; each gap states what reached it', () => {
    assert.deepEqual(accessLines(ROWS, { nextStep: false }), [
        'plan.txt: partly read (about 40%)',
        'six.png: not opened (only the first 5 pictures of a message are shown); only its path reached the model',
        'talk.mp3: not shown to the model (the request was too large with it)',
        'clip.mp4: partly seen by vision-model (12 frames with sound, 0:00–0:04.5), not by the model that answered',
        'doc.pdf: partly seen by vision-model (pages 3, 5–6 of 20), not by the model that answered',
        'cat.png: seen by model-a, not by the model that answered',
        'odd.bin: delivery not confirmed',
        'deck.mp4: seen in an earlier request, not in the one that answered (the request was too large with it)',
        'x.png: seen by model-b, not by the model that answered (a description in words replaced it)',
    ]);
    assert.deepEqual(accessLines([]), []);
    assert.deepEqual(accessLines('x'), []);
    assert.deepEqual(accessLines([{ n: 1, name: 'a', access: 'seen' }, null, { n: 2, access: 'path' }]), [],
        'a row outside the closed vocabulary or without a name says nothing');
});

test('one name in two places is told apart by message and number; a name is never read as a template', () => {
    assert.deepEqual(accessLines([
        { n: 1, m: 1, name: 'a.png', kind: 'image', access: 'path', same_name: true },
        { n: 1, m: 2, name: 'a.png', kind: 'image', access: 'unknown', same_name: true },
        { n: 2, name: 'b.png', kind: 'image', access: 'unknown', same_name: true },
        { n: 3, name: '{state} {reason}', kind: 'file', access: 'omitted' },
    ], { nextStep: false }), [
        'a.png (message 1, #1): not opened; only its path reached the model',
        'a.png (message 2, #1): delivery not confirmed',
        'b.png (#2): delivery not confirmed',
        '{state} {reason}: not shown to the model',
    ]);
    assert.deepEqual(accessLines([{ n: 1, name: 'b.mp4', kind: 'video', access: 'sample', by: 'v', other: true,
        part: { from_sec: 1.25, to_sec: 3, picture: true, sound: false } }], { nextStep: false }),
    ['b.mp4: partly seen by v (picture without sound, 0:01.25–0:03), not by the model that answered'],
    'the original seconds are kept instead of rounding them to tenths');
});

test('a bounded receipt counts the rest, apart from frames whose time is unknown', () => {
    const times = Array.from({ length: 16 }, (_, at) => at);
    const clock = (at) => `0:${String(at).padStart(2, '0')}`;
    const spans = times.map((at) => ({ from_sec: at, to_sec: at + 1, sound: true }));
    assert.deepEqual(accessLines([
        { n: 1, name: 'talk.mp3', kind: 'audio', access: 'sample', part: { pieces: spans, more: 2 } },
        { n: 2, name: 'clip.mp4', kind: 'video', access: 'sample', part: { pieces: [
            { frames: 18, times_sec: times }, { frames: 1 }, { frames: 3, from_sec: 1, to_sec: 2 }] } },
        { n: 3, name: 'deck.pdf', kind: 'pdf', access: 'read', part: { pages: '1,3-4', of: 90, more: 12 } },
        { n: 4, name: 'old.mp4', kind: 'video', access: 'sample', part: { frames: 5 } },
        { n: 5, name: 'long.mp4', kind: 'video', access: 'sample', part: { frames: 16, times_sec: times, more: 4 } },
    ], { nextStep: false }), [
        `talk.mp3: partly seen (${times.map((at) => `sound only, ${clock(at)}–${clock(at + 1)}`).join('; ')}; and 2 more)`,
        `clip.mp4: partly seen (frames at ${times.map(clock).join(', ')}, some frame times unconfirmed; `
            + '1 frame at an unknown time; 3 frames, 0:01–0:02)',
        'deck.pdf: partly read (pages 1, 3–4 of 90, and 12 more)',
        'old.mp4: partly seen (5 frames at unknown times)',
        `long.mp4: partly seen (frames at ${times.map(clock).join(', ')}, and 4 more)`,
    ]);
});

test('the step after a file is the same on every surface', () => {
    // tests/test_attachment_access.py reads this table for the terminal and Telegram.
    const cases = JSON.parse(readFileSync(new URL('./fixtures/attachment_access_lines.json', import.meta.url)));
    cases.forEach(({ row, line }, at) => assert.deepEqual(accessLines([{ n: at + 1, ...row }]), [line]));
});

test('advice several files share is said once; each file keeps its own state, model, part and reason', () => {
    const rows = [
        { n: 1, name: 'talk.wav', kind: 'audio', access: 'unknown', why: 'earlier_delivery', by: 'reader' },
        { n: 2, name: 'photo.jpg', kind: 'image', access: 'sample', why: 'image_recovered' },
        { n: 3, name: 'page.pdf', kind: 'pdf', access: 'sample', other: true, part: { pages: '3', of: 4 } },
        { n: 4, name: 'moved.mp4', kind: 'video', access: 'omitted', why: 'recipient_changed' },
        { n: 5, name: 'unplaced.mp4', kind: 'video', access: 'omitted', why: 'recipient_missing' },
    ];
    const states = accessLines(rows, { nextStep: false }), lines = accessLines(rows);
    [
        [/received earlier by reader/, /Ask what the model could access/],  // a good recording needs no shorter copy
        [/a partially recovered image/, /^$/],  // the advice of the line above
        [/by a separate model \(page 3 of 4\)/, /only the pages/],
        [/connection differs/, /Choose a model/],
        [/no connection was confirmed/, /in a new message/],
    ].forEach(([state, step], at) => {
        assert.match(states[at], state);
        assert.ok(lines[at].startsWith(states[at]), lines[at]);
        assert.match(lines[at].slice(states[at].length), step);
    });
});

test('gaps and the full-delivery disclosure sit under the answer; updates keep the open disclosure', () => {
    const fx = page();
    try {
        const { bubble, feed } = fx;
        assert.equal(paintAttachmentAccess(bubble, ROWS.slice(0, 2)), true, 'all whole: one quiet disclosure');
        const note = bubble.querySelector('.msg-attachment-access');
        const gaps = note.firstElementChild;
        const details = note.lastElementChild;
        assert.equal(details.firstElementChild.textContent, 'Files received in full (2)');
        assert.equal(details.lastElementChild.firstElementChild.textContent, 'cat.png: original received by model-a');
        details.open = true;
        assert.equal(paintAttachmentAccess(bubble, ROWS), true);
        assert.equal(note.lastElementChild, details);
        assert.equal(details.open, true);
        assert.deepEqual(bubble.children.map((node) => node.className),
            ['sender', 'message', 'msg-attachment-access', 'msg-time']);
        assert.equal(gaps.children.length, 9, 'one line each, so a long name wraps on its own');
        assert.equal(gaps.children[3].textContent, accessLines(ROWS)[3]);
        assert.match(gaps.children[3].textContent, /Ask about a shorter clip or a specific moment\.$/);
        // The same rows again (a history replay of the live frame) write nothing.
        assert.equal(paintAttachmentAccess(bubble, JSON.parse(JSON.stringify(ROWS))), false);
        assert.equal(gaps.replaced, 2);
        resayAttachmentAccess(feed);
        assert.equal(gaps.replaced, 2, 'the same words in the same language: nothing rewritten');
        // A later fact for one file changes only what it says.
        const later = ROWS.map((row) => (row.n === 9 ? { ...row, access: 'read', whole: true, by: 'model-a' } : row));
        assert.equal(paintAttachmentAccess(bubble, later), true);
        assert.equal(gaps.children.length, 8);
        assert.equal(bubble.querySelector('.msg-attachment-access'), note, 'the same node, rewritten in place');
        assert.equal(paintAttachmentAccess(bubble, ROWS.slice(0, 2)), true, 'everything whole now: only details');
        assert.equal(gaps.children.length, 0);
        assert.equal(note.lastElementChild, details);
        assert.equal(paintAttachmentAccess(bubble, undefined), true);
        assert.equal(paintAttachmentAccess(bubble, undefined), false);
    } finally { fx.restore(); }
});

test('a room’s sharing acknowledgement waits behind its Model sheet, its time with it; no other notice does', (t) => {
    const { doc, el, restore } = installDomDouble();
    t.after(restore);
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const rooms = [0, 1].map(() => el('div', { className: 'chat-instance-panel' }));  // each is its own anchor here
    doc.body.append(...rooms);
    const shown = (tone) => rooms.map((room) => room.querySelectorAll(`.toast-${tone}:not([hidden]):not(.is-hiding)`).length);
    const release = holdMediaSharingNotice(rooms[0]);
    rooms.forEach((room) => showMediaSharingSaved(room));
    showToast('Other news', 'info', { host: rooms[0], ttl: 0 });
    assert.deepEqual([shown('ok'), shown('info')], [[0, 1], [1, 0]]);
    t.mock.timers.tick(60_000);
    release();
    t.mock.timers.tick(1_000);
    assert.deepEqual(shown('ok'), [1, 0], 'shown once the sheet closed, however long that took');
    t.mock.timers.tick(60_000);
    assert.deepEqual(shown('ok'), [0, 0], 'then it leaves by itself');
});
