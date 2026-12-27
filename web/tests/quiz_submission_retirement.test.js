import assert from 'node:assert/strict';
import test, { mock } from 'node:test';
import { fixture, turn, WS_MSG, NodeStub } from './chat_decision_fixture.js';

const key = `ouro_quiz_reply_v1:${JSON.stringify(['t-1', 'qz-1'])}:attempt`;
const store = () => { const rows = new Map(); return { rows, getItem: k => rows.get(k) || null,
    setItem: (k, v) => rows.set(k, v), removeItem: k => rows.delete(k) }; };
// Storage with room for so many more writes: a press takes one, each send of it another.
const roomFor = writes => { const storage = store(), write = storage.setItem; return Object.assign(storage, { room: writes,
    setItem(k, v) { if (storage.room-- < 1) throw Error('QuotaExceededError'); write(k, v); } }); };
const detail = async () => ({ task_id: 't-1', chat_id: 1, owner_quiz: { 'qz-1': WS_MSG } });
const choose = card => card.querySelectorAll('.chat-quiz-option')[0].click();
const refusal = () => ({ ok: false, status: 401, json: async () => ({ error: 'auth' }) });
const answer = () => ({ ok: true, status: 200, json: async () => ({ ok: true, state: 'answered', answered_index: 0, comment: 'winner' }) });
const retry = async card => { card.querySelector('.chat-quiz-retry').click(); await turn(); };
const UNSAVED = 'Local saving is unavailable';
const type = (card, text) => { const field = card.querySelector('.chat-quiz-comment'); field.value = text; field.listeners.get('input')(); };
const shown = card => [card.dataset.submission, card.querySelector('.chat-quiz-comment').readOnly,
    card.querySelector('.chat-quiz-storage-note').textContent.split('.')[0]];
const held = (card, storage, body) => {
    assert.deepEqual(JSON.parse(storage.getItem(key) || '{}').attempt, JSON.parse(body));
    assert.equal(card.querySelector('.chat-quiz-comment').readOnly, true);
};

for (const refused of [0, 1]) test(`physical refusal ${refused + 1} cannot retire two unresolved sends of the same answer`, async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(), sends = [];
    const fx = fixture({ storage, isMain: true, fetchDetail: detail,
        fetchImpl: () => new Promise(resolve => sends.push(resolve)) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        const body = fx.calls[0].init.body;
        mock.timers.tick(15001); await turn();
        assert.equal(card.dataset.submission, 'unknown');
        await retry(card); assert.equal(fx.calls.length, 2);
        assert.equal(fx.calls[1].init.body, body, 'retry keeps exact request identity and words');
        sends[refused](refusal()); await turn();
        held(card, storage, body);
        if (refused === 0) assert.equal(card.dataset.submission, 'sending', 'old refusal cannot relabel active retry');
        choose(card); assert.equal(fx.calls.length, 2, 'refusal cannot permit a changed new answer');
        sends[1 - refused](answer()); await turn();
        assert.equal(card.dataset.state, 'answered'); assert.equal(storage.rows.size, 0);
    } finally { fx.restore(); mock.timers.reset(); }
});

test('a first definite refusal still unlocks editing and a new deliberate answer', async () => {
    const storage = store();
    const fx = fixture({ storage, fetchImpl: async () => refusal() });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        assert.equal(storage.getItem(key), null);
        assert.equal(card.querySelector('.chat-quiz-comment').readOnly, false);
        choose(card); await turn(); assert.equal(fx.calls.length, 2);
    } finally { fx.restore(); }
});

test('a late refusal of the only send ends the Retry still checking its question', async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(), sends = [], reads = [];
    const fx = fixture({ storage, isMain: true, fetchDetail: () => new Promise(resolve => reads.push(resolve)),
        fetchImpl: () => new Promise(resolve => sends.push(resolve)) });
    const land = async () => { for (const read of reads) read(await detail()); await turn(); };
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        mock.timers.tick(15001); await turn(); await land();
        await retry(card); sends[0](refusal()); await turn(); await land();
        fx.decision.look();  // nothing waits any more, so a look away has nothing to call off
        assert.deepEqual([fx.calls.length, storage.getItem(key), ...shown(card)], [1, null, '', false, '']);
        assert.match(card.querySelector('.chat-quiz-submission-note').textContent, /^Answer not accepted\./);
    } finally { fx.restore(); mock.timers.reset(); }
});

for (const saved of [true, false]) test(`reload preserves old send uncertainty even when the new explicit retry is refused${saved ? '' : ' and storage never took that send'}`, async () => {
    const storage = roomFor(saved ? Infinity : 1);
    let fx = fixture({ storage, isMain: true, fetchDetail: detail,
        fetchImpl: async () => { throw Error('unknown old response'); } });
    let card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
    const body = fx.calls[0].init.body; fx.restore(); storage.room = Infinity;
    fx = fixture({ storage, isMain: true, fetchDetail: detail, fetchImpl: async () => refusal() });
    try {
        card = fx.decision.buildQuizCard(WS_MSG); await turn();
        await retry(card); held(card, storage, body);
        assert.equal(fx.calls.length, 1); assert.equal(card.dataset.submission, 'unknown');
    } finally { fx.restore(); }
});

test('a sibling retry is protected before its storage event reaches the old sender', async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(); let oldSend;
    const a = fixture({ storage, isMain: true, fetchDetail: detail,
        fetchImpl: () => new Promise(resolve => { oldSend = resolve; }) });
    const first = a.decision.buildQuizCard(WS_MSG); choose(first);
    const body = a.calls[0].init.body;
    mock.timers.tick(15001); await turn();
    const b = fixture({ storage, isMain: true, fetchDetail: detail, fetchImpl: () => new Promise(() => {}) });
    try {
        const sibling = b.decision.buildQuizCard(WS_MSG); await turn(); await retry(sibling);
        assert.equal(b.calls.length, 1);
        oldSend(refusal()); await turn();
        held(first, storage, body); held(sibling, storage, body);
    } finally { b.restore(); a.restore(); mock.timers.reset(); }
});

test('adopting a stored submission during an edit resets stale refusal phase and exposes recovery', async () => {
    const storage = store();
    const a = fixture({ storage, isMain: true, fetchDetail: detail, fetchImpl: async () => refusal() });
    const stale = a.decision.buildQuizCard(WS_MSG); choose(stale); await turn();
    assert.match(stale.querySelector('.chat-quiz-submission-note').textContent, /not accepted/);
    const b = fixture({ storage, isMain: true, fetchDetail: detail, fetchImpl: () => new Promise(() => {}) });
    try {
        const sender = b.decision.buildQuizCard(WS_MSG); choose(sender);
        const field = stale.querySelector('.chat-quiz-comment'); field.value = 'stale typing'; field.listeners.get('input')();
        await turn();
        assert.equal(stale.dataset.submission, 'unknown');
        assert.equal(stale.querySelector('.chat-quiz-retry').hidden, false);
        assert.doesNotMatch(stale.querySelector('.chat-quiz-submission-note').textContent, /not accepted/);
        assert.equal(field.readOnly, true);
        stale.querySelector('.chat-quiz-close').click(); assert.equal(a.calls.length, 1);
    } finally { b.restore(); a.restore(); }
});

test('a sibling clearing the attempt also clears its obsolete retry note', async () => {
    const storage = store(), events = new EventTarget();
    const fx = fixture({ storage, events, isMain: true, fetchDetail: detail,
        fetchImpl: async () => { throw Error('unknown'); } });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        assert.match(card.querySelector('.chat-quiz-submission-note').textContent, /retry the same answer/);
        storage.rows.clear();
        events.dispatchEvent(new CustomEvent('ouro:quiz-reply', { detail: {
            key: key.slice(0, -8), record: { v: 1, draft: '', reason: '', attempt: null }, phase: '',
        } }));
        await turn();
        assert.equal(card.querySelector('.chat-quiz-comment').readOnly, false);
        assert.equal(card.querySelector('.chat-quiz-submission-note').textContent, '');
    } finally { fx.restore(); }
});

// The shared fixture omits HTML parsing. Supply the dialog and its confirm
// button here; the asynchronous confirmation handler remains production.
function dialogSurface() {
    const doc = globalThis.document, create = doc.createElement;
    doc.body = new NodeStub('body'); doc.body.appendChild = node => doc.body.append(node);
    doc.addEventListener = doc.removeEventListener = () => {};
    doc.createElement = tag => {
        const backdrop = create(tag), dialog = new NodeStub(), ok = new NodeStub('button');
        backdrop.ownerDocument = dialog.ownerDocument = doc; dialog.removeEventListener = () => {};
        dialog.querySelectorAll = () => [];
        ok.closest = selector => selector === '[data-confirm-ok]' ? ok : null;
        ok.getClientRects = () => [];
        dialog.append(ok);
        backdrop.append(dialog);
        backdrop.querySelector = selector => selector === '[role="dialog"]' ? dialog : ok.closest(selector);
        return backdrop;
    };
    return () => {
        const backdrop = doc.body.children[0];
        backdrop.click({ target: backdrop.querySelector('[data-confirm-ok]') });
    };
}

for (const replaced of [false, true]) test(`Forget confirmation ${replaced ? 'adopts the newer shared answer' : 'deletes the unchanged selected answer'}`, async () => {
    const storage = store();
    let reads = 0;
    const fx = fixture({ storage, isMain: true, fetchDetail: async () => { reads++; return detail(); },
        fetchImpl: async () => { throw Error('unknown'); } });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        const beforeReads = reads;
        const confirm = dialogSurface();
        card.querySelector('.chat-quiz-forget').click();
        const replacement = { v: 1, draft: 'other window words', reason: '', attempt: {
            request_id: 'new-attempt', decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: 'other window words',
        } };
        if (replaced) storage.setItem(key, JSON.stringify(replacement)); // storage event has not arrived
        confirm(); await turn();
        assert.equal(reads, beforeReads, 'Forget revalidation is a local exact-question read, not network I/O');
        if (replaced) {
            assert.deepEqual(JSON.parse(storage.getItem(key)), replacement);
            assert.equal(card.querySelector('.chat-quiz-comment').value, 'other window words');
            assert.equal(card.querySelector('.chat-quiz-comment').readOnly, true);
            assert.equal(card.dataset.submission, 'unknown');
        } else {
            assert.equal(storage.getItem(key), null);
            assert.equal(card.querySelector('.chat-quiz-comment').readOnly, false);
            assert.equal(card.querySelector('.chat-quiz-submission-note').textContent, '');
        }
    } finally { fx.restore(); }
});

test('Forget ends a waiting Retry before its dialog is answered', async () => {
    const storage = store(), reads = [];
    const fx = fixture({ storage, isMain: true, fetchImpl: async () => { throw Error('unknown'); },
        fetchDetail: () => new Promise(resolve => reads.push(async () => { resolve(await detail()); await turn(); })) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn(); await reads[0]();
        await retry(card);
        const confirm = dialogSurface(); card.querySelector('.chat-quiz-forget').click();
        assert.match(card.querySelector('.chat-quiz-submission-note').textContent, /^Retry cancelled\./);
        await reads[1]();
        assert.equal(fx.calls.length, 1, 'the open question sends nothing under the dialog');
        held(card, storage, fx.calls[0].init.body);
        confirm(); await turn();
        assert.deepEqual([fx.calls.length, storage.getItem(key)], [1, null]);
    } finally { fx.restore(); }
});

for (const refused of [false, true]) test(`failed persistence with working empty reads retains the in-memory press and still sends${refused ? ', whatever refuses it' : ''}`, async () => {
    const storage = { getItem: () => null, setItem: () => { throw Error('QuotaExceededError'); }, removeItem: () => {} };
    let finish;
    const fx = fixture({ storage, fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        assert.equal(fx.calls.length, 1);
        assert.equal(card.dataset.submission, 'sending');
        assert.equal(card.querySelector('.chat-quiz-comment').readOnly, true);
        assert.match(card.querySelector('.chat-quiz-storage-note').textContent, /Local saving is unavailable/);
        finish(refused ? refusal() : answer()); await turn();
        if (refused) assert.deepEqual(shown(card), ['unknown', true, UNSAVED], 'nothing else holds these words');
        else assert.equal(card.dataset.state, 'answered');
    } finally { fx.restore(); }
});

test('retry dispatch metadata write failure cannot let a refusal erase the persisted unknown', async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(), sends = [];
    const fx = fixture({ storage, isMain: true, fetchDetail: detail,
        fetchImpl: () => new Promise(resolve => sends.push(resolve)) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        const body = fx.calls[0].init.body;
        mock.timers.tick(15001); await turn();
        storage.setItem = () => { throw Error('QuotaExceededError'); };
        await retry(card); assert.equal(fx.calls.length, 2);
        sends[0](refusal()); sends[1](refusal()); await turn();
        held(card, storage, body); assert.equal(card.dataset.submission, 'unknown');
    } finally { fx.restore(); mock.timers.reset(); }
});

const storageEvent = (events, changedKey = key) => {
    const event = new Event('storage'); Object.defineProperty(event, 'key', { value: changedKey });
    events.dispatchEvent(event);
};

for (const draftOnly of [false, true]) test(`failed-write memory attempt survives sibling ${draftOnly ? 'draft-only' : 'empty'} storage, then canonical settlement`, async () => {
    const storage = store(), events = new EventTarget(); let finish;
    storage.setItem = () => { throw Error('QuotaExceededError'); };
    const fx = fixture({ storage, events, isMain: true, fetchDetail: detail,
        fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG), field = card.querySelector('.chat-quiz-comment');
        field.value = '  original\nwords  '; field.listeners.get('input')(); choose(card);
        const body = fx.calls[0].init.body;
        if (draftOnly) storage.rows.set(key.slice(0, -8), JSON.stringify({ v: 1, draft: 'sibling draft', reason: '', attempt: null }));
        storageEvent(events, key.slice(0, -8)); await turn();
        assert.equal(field.readOnly, true, 'a storage event cannot erase a press whose persistence failed');
        assert.equal(field.value, '  original\nwords  ');
        assert.match(card.querySelector('.chat-quiz-storage-note').textContent, /Local saving is unavailable/);
        card.querySelectorAll('.chat-quiz-option')[1].click();
        assert.equal(fx.calls.length, 1, 'no changed answer or automatic resend');
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 0, comment: 'canonical winner' });
        finish(refusal()); await turn();
        assert.equal(card.dataset.state, 'answered'); assert.equal(card.dataset.ownerComment, 'canonical winner');
        assert.equal(card.dataset.submission, ''); assert.equal(JSON.parse(body).comment, '  original\nwords  ');
    } finally { fx.restore(); }
});

test('sibling failed retry metadata survives old sole refusal removing the shared record', async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(), events = new EventTarget(); let oldSend, retrySend;
    const a = fixture({ storage, isMain: true, fetchDetail: detail,
        fetchImpl: () => new Promise(resolve => { oldSend = resolve; }) });
    const first = a.decision.buildQuizCard(WS_MSG); choose(first);
    const body = a.calls[0].init.body, oldWindow = globalThis.window;
    mock.timers.tick(15001); await turn();
    const b = fixture({ storage, events, isMain: true, fetchDetail: detail,
        fetchImpl: () => new Promise(resolve => { retrySend = resolve; }) });
    try {
        const sibling = b.decision.buildQuizCard(WS_MSG); await turn();
        const setItem = storage.setItem;
        storage.setItem = () => { throw Error('QuotaExceededError'); };
        await retry(sibling); assert.equal(b.calls[0].init.body, body);
        storage.setItem = setItem; // the old sender can retire only its persisted sole-send record
        // The fixture shares globals, whereas real windows have separate local events.
        globalThis.window = oldWindow;
        oldSend(refusal()); await turn(); assert.equal(storage.getItem(key), null);
        globalThis.window = events;
        storageEvent(events); await turn();
        assert.equal(sibling.querySelector('.chat-quiz-comment').readOnly, true);
        assert.equal(sibling.dataset.submission, 'sending');
        assert.match(sibling.querySelector('.chat-quiz-storage-note').textContent, /Local saving is unavailable/);
        choose(sibling); assert.equal(b.calls.length, 1);
        retrySend(answer()); await turn(); assert.equal(sibling.dataset.state, 'answered');
    } finally { b.restore(); a.restore(); mock.timers.reset(); }
});

test('explicit Forget still releases a memory-only unconfirmed attempt after an empty storage event', async () => {
    const storage = store(), events = new EventTarget();
    storage.setItem = () => { throw Error('QuotaExceededError'); };
    const fx = fixture({ storage, events, isMain: true, fetchDetail: detail,
        fetchImpl: async () => { throw Error('unknown'); } });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        storageEvent(events); await turn();
        assert.equal(card.querySelector('.chat-quiz-forget').hidden, false);
        const confirm = dialogSurface(); card.querySelector('.chat-quiz-forget').click(); confirm(); await turn();
        assert.equal(card.querySelector('.chat-quiz-comment').readOnly, false);
        choose(card); await turn(); assert.equal(fx.calls.length, 2, 'only the new explicit press sends again');
    } finally { fx.restore(); }
});

test('a positively stored replacement still replaces a failed-write memory-only attempt', async () => {
    const storage = store(), events = new EventTarget();
    storage.setItem = () => { throw Error('QuotaExceededError'); };
    const fx = fixture({ storage, events, isMain: true, fetchDetail: detail,
        fetchImpl: async () => { throw Error('unknown'); } });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        storage.rows.set(key, JSON.stringify({ v: 1, draft: 'replacement words', reason: '', attempt: {
            request_id: 'replacement', decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: 'replacement words',
        } }));
        storageEvent(events); await turn();
        assert.equal(card.querySelector('.chat-quiz-comment').value, 'replacement words');
        assert.equal(card.querySelector('.chat-quiz-comment').readOnly, true);
        assert.equal(card.querySelectorAll('.chat-quiz-option')[1].classList.contains('pending-choice'), true);
        assert.equal(card.querySelector('.chat-quiz-storage-note').textContent, '');
        assert.equal(fx.calls.length, 1, 'adoption only reads the canonical question');
    } finally { fx.restore(); }
});

for (const [unsaved, writes] of [['a first send', 1], ['a Retry', 2]]) for (const [what, posts, act] of [
    ['a third press', 3, async w => { mock.timers.tick(15001); await turn(); await retry(w.card); }],
    ['a storage event', 2, w => storageEvent(w.events)],
    ['typing', 2, w => type(w.card, 'typed over it')],
    ['a late word about the stored send', 2, w => w.events.dispatchEvent(new CustomEvent('ouro:quiz-reply',
        { detail: { key: key.slice(0, -8), record: JSON.parse(w.storage.getItem(key)), phase: 'unknown' } }))],
]) test(`${what} does not put what storage still shows in place of ${unsaved} it could not save`, async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = roomFor(writes), events = new EventTarget(), sends = [];
    const fx = fixture({ storage, events, isMain: true, fetchDetail: detail, fetchImpl: () => new Promise(resolve => sends.push(resolve)) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        mock.timers.tick(15001); await turn(); await retry(card);
        await act({ card, storage, events }); await turn();
        const bodies = fx.calls.map(call => call.init.body);
        assert.deepEqual(bodies, Array(posts).fill(bodies[0]), 'every press sends the same words under the same request');
        assert.deepEqual(shown(card), ['sending', true, UNSAVED]);
        for (const [i, answers] of sends.entries()) {
            answers(refusal()); await turn(); held(card, storage, bodies[0]);
            assert.deepEqual(shown(card), [i < posts - 1 ? 'sending' : 'unknown', true, UNSAVED], `late refusal ${i + 1}`);
        }
    } finally { fx.restore(); mock.timers.reset(); }
});

test("another window's own send of this answer ends the Retry waiting here, then the send in flight here", async () => {
    const storage = roomFor(1), events = new EventTarget(), reads = []; let posts = 0;
    const fx = fixture({ storage, events, isMain: true, fetchDetail: () => new Promise(resolve => reads.push(resolve)),
        fetchImpl: () => posts++ ? new Promise(() => {}) : Promise.reject(Error('unknown')) });
    const land = async () => { for (const read of reads) read(await detail()); await turn(); };
    const theirs = async id => { storage.rows.set(key, JSON.stringify({ ...JSON.parse(storage.getItem(key)), dispatch: { id } }));
        storageEvent(events); await turn(); await land(); };
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn(); await land();
        await retry(card); await theirs('their-send');
        assert.deepEqual([posts, ...shown(card)], [1, 'unknown', true, '']);
        await retry(card); await land();
        assert.deepEqual([posts, ...shown(card)], [2, 'sending', true, UNSAVED]);
        await theirs('their-next-send');
        assert.deepEqual([posts, ...shown(card)], [2, 'unknown', true, '']);
        assert.equal(card.querySelector('.chat-quiz-retry').disabled, false);
    } finally { fx.restore(); }
});

// Rooms of one window, Main's copy and the Project's original: one storage, one local event, a card each.
const oneWindow = storage => { const events = new EventTarget(), rooms = []; return { events,
    open(options) { const room = fixture({ storage, events, isMain: true, fetchDetail: detail, fetchImpl: () => new Promise(() => {}), ...options });
        rooms.unshift(room); return Object.assign(room, { card: room.decision.buildQuizCard(WS_MSG) }); },
    bodies: () => rooms.flatMap(room => room.calls.map(call => call.init.body)),
    restore: () => rooms.forEach(room => room.restore()) }; };

for (const [unsaved, writes] of [['an answer', 0], ['a Retry', 2]]) test(`the other card of this window keeps ${unsaved} storage never took, warns of it and repeats the same bytes`, async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const w = oneWindow(roomFor(writes)), sender = w.open(), mirror = w.open();
    try {
        choose(sender.card); mock.timers.tick(15001); await turn(); await retry(sender.card); storageEvent(w.events); await turn();
        type(w.open().card, 'typed on a card drawn since, which holds the same answer'); await turn();
        for (const { card } of [sender, mirror]) assert.deepEqual(shown(card), ['sending', true, UNSAVED]);
        mock.timers.tick(15001); await turn(); await retry(mirror.card);
        assert.deepEqual([...sender.calls, ...mirror.calls].map(call => call.init.body), Array(3).fill(sender.calls[0].init.body));
        for (const { card } of [sender, mirror]) assert.deepEqual(shown(card), ['sending', true, UNSAVED]);
    } finally { w.restore(); mock.timers.reset(); }
});

for (const from of [0, 1]) test(`Forget on ${from ? 'the other card' : 'the sender'} releases an answer storage never took from both`, async () => {
    const w = oneWindow(roomFor(0)), cards = [0, 1].map(() => w.open({ fetchImpl: async () => { throw Error('unknown'); } }).card);
    try {
        choose(cards[0]); await turn();
        const confirm = dialogSurface(); cards[from].querySelector('.chat-quiz-forget').click(); confirm(); await turn();
        assert.deepEqual(cards.map(card => [...shown(card), card.querySelector('.chat-quiz-status-text').textContent]),
            Array(2).fill(['', false, '', 'Unanswered']));
    } finally { w.restore(); }
});

for (const [what, act] of [['leaves', ({ other }) => other.decision.destroy()],
    ['hears the end of a check begun before it', async ({ reads }) => { reads[0](await detail()); await turn(); }],
]) test(`the other card of this window relabels no send of the sender's when it ${what}`, async () => {
    const w = oneWindow(store()), reads = []; let posts = 0;
    const sender = w.open({ fetchImpl: () => posts++ ? new Promise(() => {}) : Promise.reject(Error('unknown')) });
    try {
        choose(sender.card); await turn();
        const other = w.open({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) }); await turn();
        await retry(sender.card); await act({ other, reads });
        assert.deepEqual([sender, other].map(({ card }) => card.dataset.submission), ['sending', 'sending']);
    } finally { w.restore(); }
});

test('a press whose card leaves while still checking its question can be repeated from the other card', async () => {
    const w = oneWindow(store()), other = w.open();
    const press = w.open({ fetchImpl: async () => refusal(), fetchDetail: () => new Promise(() => {}) });
    try {
        choose(press.card); await turn(); assert.deepEqual(shown(other.card), ['', false, ''], 'the refused answer is over on both');
        press.decision.look(); choose(press.card); press.decision.destroy(); await turn();
        assert.deepEqual([press.calls.length, ...shown(other.card)], [1, 'unknown', true, '']);
        assert.equal(other.card.querySelector('.chat-quiz-retry').hidden, false);
    } finally { w.restore(); }
});

// After a look away a press reads its question before it sends; meanwhile the answer it saved goes out from elsewhere.
for (const where of ['another card', 'another window', 'another window whose event is still queued']) for (const open of [true, false])
    test(`${where} sends the answer of a press before its check of the question ${open ? 'ends' : 'fails'}: the press sends and erases nothing`, async () => {
        const storage = store(), w = oneWindow(storage), reads = [], other = w.open();
        const press = w.open({ fetchDetail: () => new Promise((resolve, reject) => reads.push(async () => open ? resolve(await detail()) : reject(Error('busy')))) });
        const land = async () => { for (const read of reads) await read(); await turn(); };
        try {
            press.decision.look(); choose(press.card); await turn();
            const saved = JSON.parse(storage.getItem(key));
            if (where === 'another card') await retry(other.card);
            else storage.setItem(key, JSON.stringify({ ...saved, dispatch: { id: 'their-send' } }));
            if (where === 'another window') storageEvent(w.events);
            const kept = () => { for (const { card } of [press, other]) held(card, storage, JSON.stringify(saved.attempt)); };
            await land(); kept();  // no card of this window offers the words again, even before that event
            storageEvent(w.events); await turn(); await land(); kept();
            assert.equal(press.calls.length, 0);
        } finally { w.restore(); }
    });

// The same check fails. Only the saved copy can tell whether another window has sent the answer since, and a copy that cannot
// be read tells nothing: the answer then stays in storage and on both cards, and Retry still repeats it.
const denied = () => { throw Error('denied'); };
for (const [copy, sent, readable] of [['cannot be read back', true, false], ["shows another window's send", true, true], ['shows no other send', false, true]])
    test(`a press whose check fails ${sent ? 'stays an unconfirmed answer' : 'gives its words back'} when its saved copy ${copy}`, async () => {
        const storage = store(), { getItem } = storage, w = oneWindow(storage), reads = [], other = w.open();
        const press = w.open({ fetchDetail: () => new Promise((resolve, reject) => reads.push(async open => open ? resolve(await detail()) : reject(Error('busy')))) });
        const land = async open => { for (const read of reads) await read(open); await turn(); };
        try {
            type(press.card, 'my words'); press.decision.look(); choose(press.card); await turn();
            const saved = JSON.parse(getItem(key)); assert.equal(saved.dispatch, null);
            if (sent) storage.setItem(key, JSON.stringify({ ...saved, dispatch: { id: 'other-window-send' } }));  // its event is still queued
            const stored = getItem(key);
            if (!readable) storage.getItem = denied;
            await land(false); await land(false); storage.getItem = getItem;
            assert.equal(getItem(key), sent ? stored : null);
            for (const { card } of [press, other]) assert.deepEqual([...shown(card), card.querySelector('.chat-quiz-comment').value,
                card.querySelector('.chat-quiz-retry').hidden], sent ? ['unknown', true, '', 'my words', false] : ['', false, '', 'my words', true]);
            if (!sent) return;
            storageEvent(w.events); await turn(); await land(true); await retry(press.card); await land(true);
            assert.deepEqual(press.calls.map(call => call.init.body), [JSON.stringify(saved.attempt)]);
        } finally { w.restore(); }
    });

test('a press storage never took gives its words back and leaves the record another window has there', async () => {
    const storage = store(), { getItem, setItem } = storage, w = oneWindow(storage), other = w.open(); let fail;
    const press = w.open({ fetchDetail: () => new Promise((resolve, reject) => { fail = reject; }) });
    try {
        storage.getItem = storage.setItem = denied;
        press.decision.look(); choose(press.card); await turn();
        setItem(key, 'their answer'); fail(Error('busy')); await turn();
        assert.equal(getItem(key), 'their answer');
        for (const { card } of [press, other]) assert.deepEqual(shown(card).slice(0, 2), ['', false]);
    } finally { w.restore(); }
});

// A read failure can hide another window's send. A copy that reads as garbage holds no answer.
for (const readable of [false, true]) test(`a new press over a saved copy that ${readable ? 'reads as garbage replaces it' : "cannot be read leaves another window's send there"}, and is still sent`, async () => {
    const storage = store(), { getItem } = storage, w = oneWindow(storage), other = w.open(), press = w.open();
    const theirs = readable ? '{"v":1,"draft":' : JSON.stringify({ v: 1, draft: 'their words', reason: '', dispatch: { id: 'their-send' },
        attempt: { request_id: 'theirs', decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: 'their words' } });
    try {
        storage.rows.set(key, theirs); if (!readable) storage.getItem = denied;  // its storage event is still queued
        choose(press.card); await turn(); storage.getItem = getItem;
        const body = press.calls[0]?.init.body;
        assert.equal(press.calls.length, 1, 'the press is sent at once');
        if (readable) { for (const { card } of [press, other]) held(card, storage, body); return; }
        assert.equal(getItem(key), theirs);
        for (const { card } of [press, other]) assert.deepEqual(shown(card), ['sending', true, UNSAVED]);
        storageEvent(w.events); await turn();
        assert.deepEqual([...shown(press.card), press.card.querySelector('.chat-quiz-comment').value], ['unknown', true, '', 'their words']);
    } finally { w.restore(); }
});

test('a press that could not read its saved copy back before its send does not take the refusal of that send for the last word', async () => {
    const storage = store(), { getItem } = storage, w = oneWindow(storage), other = w.open(); let open, refuse;
    const press = w.open({ fetchDetail: () => new Promise(resolve => { open = async () => resolve(await detail()); }),
        fetchImpl: () => new Promise(resolve => { refuse = () => resolve(refusal()); }) });
    try {
        press.decision.look(); choose(press.card); await turn();
        const saved = JSON.parse(getItem(key));
        storage.setItem(key, JSON.stringify({ ...saved, dispatch: { id: 'other-window-send' } }));
        storage.getItem = denied; await open(); await turn(); storage.getItem = getItem;
        assert.deepEqual(press.calls.map(call => call.init.body), [JSON.stringify(saved.attempt)], 'the open question is still answered');
        refuse(); await turn();
        for (const { card } of [press, other]) held(card, storage, JSON.stringify(saved.attempt));
    } finally { w.restore(); }
});

test("a Retry sent while the saved copy cannot be read leaves another window's newer answer in storage", async () => {
    const storage = store(), { getItem } = storage, w = oneWindow(storage); let posts = 0;
    const { card, calls } = w.open({ fetchImpl: () => posts++ ? new Promise(() => {}) : Promise.reject(Error('unknown')) });
    const newer = JSON.stringify({ v: 1, draft: 'their words', reason: '', dispatch: { id: 'their-send' },
        attempt: { request_id: 'newer', decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: 'their words' } });
    try {
        choose(card); await turn();
        storage.rows.set(key, newer); storage.getItem = denied; await retry(card); storage.getItem = getItem;
        assert.deepEqual(calls.map(call => call.init.body), Array(2).fill(calls[0].init.body), 'Retry still sends the same answer');
        assert.equal(getItem(key), newer);
        assert.deepEqual(shown(card), ['sending', true, UNSAVED]);
        storageEvent(w.events); await turn();
        assert.deepEqual([...shown(card), card.querySelector('.chat-quiz-comment').value], ['unknown', true, '', 'their words']);
    } finally { w.restore(); }
});

test('a declined answer does not come back from storage when its draft could not be saved', async () => {
    const storage = store(), { setItem } = storage;
    const fx = fixture({ storage, fetchImpl: async () => { storage.setItem = denied; return refusal(); } });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); type(card, 'my words'); choose(card); await turn();
        assert.deepEqual([storage.getItem(key), ...shown(card)], [null, '', false, UNSAVED]);
        storage.setItem = setItem; type(card, 'my words, edited');
        assert.deepEqual([...shown(card), card.querySelector('.chat-quiz-comment').value], ['', false, '', 'my words, edited']);
    } finally { fx.restore(); }
});

// Words whose write failed stand nowhere but in this window. Every send below is lost, every read waits for `landAll`.
const lost = reads => ({ fetchImpl: async () => { throw Error('lost'); }, fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
const landAll = async reads => { for (let i = 0; i < reads.length; i++) { reads[i](await detail()); await turn(); await turn(); } };
const words = card => [...shown(card), card.querySelector('.chat-quiz-comment').value];
const KEPT = ['unknown', true, UNSAVED, 'my words'], EMPTY = ['', false, '', ''];

for (const [what, held, unreadable] of [
    ['another window ends an answer storage had taken before its send no longer fitted', true],
    ['another window ends an answer storage had taken but could not read back before its send', true, true],
    ['storage that never took the answer is emptied', false],
]) for (const from of [0, 1]) for (const heard of [true, false])
    test(`${what}, ${heard ? 'heard here' : 'seen only before the send'}: the Retry waiting on ${from ? 'the other card' : 'the sender'} ${held ? 'ends' : 'still sends'}, and the words stay`, async () => {
        const storage = roomFor(Infinity), { getItem, setItem } = storage, w = oneWindow(storage), reads = [], rooms = [0, 1].map(() => w.open(lost(reads)));
        try {
            type(rooms[0].card, 'my words'); storage.room = held ? 1 : 0;
            if (unreadable) storage.setItem = (k, v) => { setItem(k, v); storage.getItem = denied; };
            choose(rooms[0].card); Object.assign(storage, { getItem, setItem }); await turn(); await landAll(reads);
            assert.equal(storage.rows.has(key), held); for (const { card } of rooms) assert.deepEqual(words(card), KEPT);
            await retry(rooms[from].card); storage.rows.clear(); if (heard) storageEvent(w.events);
            await turn(); await landAll(reads);  // the question that Retry had read before says open
            assert.equal(w.bodies().length, held ? 1 : 2);
            for (const { card } of rooms) assert.deepEqual(words(card), KEPT);
            await retry(rooms[from].card); await landAll(reads);
            assert.deepEqual(w.bodies(), Array(held ? 2 : 3).fill(w.bodies()[0]), 'the next press sends the same bytes');
        } finally { w.restore(); }
    });

for (const [left, next] of [
    ['its history page', room => { room.decision.releaseViews(room.card); return Object.assign(room, { card: room.decision.buildQuizCard(WS_MSG) }); }],
    ['its room', (room, w, reads) => { room.decision.destroy(); return w.open(lost(reads)); }],
]) for (const [stored, writes, gone] of [['nothing', 0], ['an earlier send', 2], ['an earlier send that another window then removes', 2, true]])
    test(`words outlive ${left} while storage took ${stored}; the Retry that waited there does not`, async () => {
        const storage = roomFor(0), w = oneWindow(storage), reads = []; let room = w.open(lost(reads));
        try {
            type(room.card, 'my words'); room = next(room, w, reads);
            assert.deepEqual(words(room.card), ['', false, UNSAVED, 'my words'], 'typed, not yet sent');
            storage.room = writes; choose(room.card); await turn(); await landAll(reads);
            await retry(room.card); await landAll(reads); assert.equal(w.bodies().length, 2);
            await retry(room.card); if (gone) storage.rows.clear();
            room = next(room, w, reads); await turn(); await landAll(reads);
            assert.deepEqual([w.bodies().length, ...words(room.card)], [2, ...KEPT]);
            await retry(room.card); await landAll(reads);
            assert.deepEqual(w.bodies(), Array(3).fill(w.bodies()[0]), 'the next press sends the same bytes');
        } finally { w.restore(); }
    });

for (const [what, end] of [
    ['Forget', ({ card }) => { const confirm = dialogSurface(); card.querySelector('.chat-quiz-forget').click(); confirm(); }],
    ['the question is settled', ({ decision }) => decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 0, comment: 'winner' })],
    ["another window's answer took its place", async ({ decision }, w, storage) => {
        decision.destroy();
        storage.rows.set(key, JSON.stringify({ v: 1, draft: 'their words', reason: '', dispatch: { id: 'their-send' },
            attempt: { request_id: 'theirs', decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: 'their words' } }));
        const { card } = w.open(); await turn(); await turn(); assert.deepEqual(words(card), ['unknown', true, '', 'their words']);
        storage.rows.clear(); storageEvent(w.events); }],
]) test(`an answer storage never took does not come back once ${what}`, async () => {
    const storage = roomFor(0), w = oneWindow(storage), reads = [], room = w.open(lost(reads));
    try {
        type(room.card, 'my words'); choose(room.card); await turn(); await landAll(reads); assert.deepEqual(words(room.card), KEPT);
        await end(room, w, storage); await turn();
        assert.deepEqual(words(w.open().card), EMPTY);
    } finally { w.restore(); }
});

// Forget may clear a window-only attempt even if another window's stored send cannot be read.
for (const took of [false, true]) for (const from of [0, 1])
    test(`Forget on ${from ? 'the other card' : 'the sender'} with unreadable storage ${took ? 'keeps a saved answer' : 'clears a window-only answer'}`, async () => {
        mock.timers.enable({ apis: ['setTimeout'] });
        const storage = roomFor(Infinity), w = oneWindow(storage); let refuse;
        const cards = [0, 1].map(() => w.open({ fetchImpl: () => new Promise(resolve => { refuse = () => resolve(refusal()); }) }).card);
        const theirs = attempt => { storage.getItem = denied;  // their send, its storage event still queued
            storage.rows.set(key, JSON.stringify({ v: 1, draft: attempt.comment, reason: '', dispatch: { id: 'their-send' }, attempt })); };
        try {
            type(cards[0], 'my words');
            if (!took) theirs({ request_id: 'theirs', decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: 'their words' });
            storage.room = 1; choose(cards[0]);  // if readable, the answer fits but its send does not
            if (took) theirs(JSON.parse(w.bodies()[0]));
            mock.timers.tick(15001); await turn();
            const rows = [...storage.rows], confirm = dialogSurface();
            cards[from].querySelector('.chat-quiz-forget').click(); confirm(); await turn();
            refuse(); await turn();  // the late word on this window's own send
            const since = w.open().card; await turn();
            for (const card of [...cards, since]) assert.deepEqual(words(card), took ? KEPT : ['', false, UNSAVED, '']);
            assert.deepEqual([w.bodies().length, [...storage.rows]], [1, rows]);
        } finally { w.restore(); mock.timers.reset(); }
    });

test('Forget on the other card ends a press still reading its question after a look away: the late open record sends nothing', async () => {
    const storage = store(), w = oneWindow(storage), reads = [], other = w.open();
    const press = w.open({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    try {
        storage.getItem = denied; press.decision.look(); choose(press.card); await turn();
        const confirm = dialogSurface(); other.card.querySelector('.chat-quiz-forget').click(); confirm(); await turn();
        await landAll(reads);
        assert.equal(w.bodies().length, 0);
        for (const { card } of [press, other]) assert.deepEqual(words(card), ['', false, UNSAVED, '']);
    } finally { w.restore(); }
});

test('another window and another data profile take no words storage refused here', async () => {
    const storage = roomFor(0), w = oneWindow(storage), other = oneWindow(storage), reads = [], room = w.open(lost(reads));
    try {
        type(room.card, 'my words'); choose(room.card); await turn(); room.decision.destroy();
        assert.deepEqual(words(other.open().card), EMPTY); other.restore();
        assert.deepEqual(words(w.open({ foreignProfile: () => true }).card), EMPTY);
        const { card } = w.open(); await turn(); await turn();
        assert.deepEqual([w.bodies().length, ...words(card)], [1, ...KEPT]);
    } finally { w.restore(); }
});

// Storage keeps the first short words and has no room for the long answer typed after them.
test('a long unsaved answer survives a remount over a short draft and Retry repeats its bytes', async () => {
    const storage = store(), { setItem } = storage, w = oneWindow(storage), reads = [], long = 'Keep every step.\n'.repeat(400);
    storage.setItem = (k, v) => { if (v.length > 5000) throw Error('QuotaExceededError'); setItem(k, v); };
    const redraw = async room => { room.decision.destroy(); const next = w.open(lost(reads)); await turn(); await landAll(reads); return next; };
    let room = w.open(lost(reads));
    try {
        type(room.card, 'Keep'); type(room.card, long);
        room = await redraw(room);
        assert.deepEqual(words(room.card), ['', false, UNSAVED, long]);
        choose(room.card); await turn(); await landAll(reads);
        room = await redraw(room);
        assert.deepEqual(words(room.card), ['unknown', true, UNSAVED, long]);
        await retry(room.card); await landAll(reads);
        const bodies = w.bodies();
        assert.deepEqual([bodies.length, JSON.parse(bodies[0]).comment], [2, long]);
        assert.equal(bodies[1], bodies[0], 'the same bytes under the same request');
    } finally { w.restore(); }
});

test('Forget after a second window saves a new answer clears both cards here, even after an earlier Forget', async () => {
    const storage = store(), w = oneWindow(storage), cards = [0, 1].map(() => w.open().card);
    try {
        const confirm = dialogSurface();
        for (const id of ['first', 'second']) {
            const attempt = { request_id: id, decision_id: 'quiz:t-1:qz-1', option_index: 1, comment: id };
            storage.rows.set(key, JSON.stringify({ v: 1, draft: id, reason: '', dispatch: { id }, attempt }));
            storageEvent(w.events); await turn(); await turn();
            for (const card of cards) assert.deepEqual(words(card), ['unknown', true, '', id]);
            cards[0].querySelector('.chat-quiz-forget').click(); confirm(); await turn(); await turn();
            for (const card of cards) assert.deepEqual(words(card), EMPTY, id);
        }
        assert.deepEqual(w.bodies(), []);
    } finally { w.restore(); }
});
