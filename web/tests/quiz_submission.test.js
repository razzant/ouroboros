import assert from 'node:assert/strict';
import test, { mock } from 'node:test';
import { fixture as baseFixture, turn, WS_MSG } from './chat_decision_fixture.js';
import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { coverRoom, roomWithFeed } from './helpers/room_cover.js';

const fixture = options => baseFixture({ isMain: true, ...options });
const store = () => {
    const rows = new Map();
    return { rows, getItem: key => rows.get(key) || null, setItem: (key, value) => rows.set(key, value), removeItem: key => rows.delete(key) };
};
const detail = (block = WS_MSG) => ({ task_id: 't-1', chat_id: 1, owner_quiz: { 'qz-1': block } });
const choose = card => card.querySelectorAll('.chat-quiz-option')[1].click();
const field = card => card.querySelector('.chat-quiz-comment');
const edit = (card, text) => { field(card).value = text; field(card).listeners.get('input')(); };
const sent = fx => fx.calls.map(call => JSON.parse(call.init.body));

test('one press paints an expanded, neutral pending selection before transport answers and retains focus', async () => {
    let finish;
    const fx = fixture({ fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG);
        const button = card.querySelectorAll('.chat-quiz-option')[1]; button.focus();
        edit(card, '  literal\nanswer  '); choose(card);
        assert.equal(card.dataset.state, 'open');
        assert.equal(card.dataset.submission, 'sending');
        assert.equal(card.querySelector('.chat-quiz-status-text').textContent, 'Sending…');
        assert.ok(button.classList.contains('pending-choice'));
        assert.equal(button.classList.contains('chosen'), false);
        assert.equal(button.disabled, false);
        assert.equal(button.getAttribute('aria-disabled'), 'true');
        assert.equal(globalThis.document.activeElement, button);
        assert.equal(field(card).readOnly, true);
        assert.ok(card.querySelector('.chat-quiz-question'));
        choose(card); card.querySelectorAll('.chat-quiz-option')[0].click();
        assert.equal(fx.calls.length, 1);
        finish({ ok: true, status: 200, json: async () => ({ ok: true, state: 'answered', answered_index: 1, comment: '  literal\nanswer  ' }) });
        await turn();
        assert.equal(card.dataset.state, 'answered');
        assert.ok(button.classList.contains('chosen'));
        assert.equal(field(card), null);
        assert.equal(card.dataset.ownerComment, '  literal\nanswer  ');
        assert.equal(globalThis.document.activeElement, card.querySelector('.chat-quiz-question'));
    } finally { fx.restore(); }
});

test('server-known answered + owed delivery 503 is a recorded answer, not a failed save', async () => {
    const fx = fixture({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({
        state: 'answered', answered_index: 0, comment: 'winner',
        question_delivery: { state: 'owed', kind: 'quiz_answer', reason_code: 'delivery_pending' },
    }) }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        assert.equal(card.dataset.state, 'answered');
        assert.equal(card.dataset.ownerComment, 'winner');
        assert.match(card.querySelector('.chat-quiz-status-text').textContent, /recorded.*pending/i);
        assert.equal(fx.toasts.some(toast => /Could not record/.test(toast.text)), false);
    } finally { fx.restore(); }
});

test('positive WS beats a later HTTP error and no recovery can overwrite the winner', async () => {
    let finish;
    const fx = fixture({ fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 0, comment: 'other device' });
        finish({ ok: false, status: 500, json: async () => ({}) }); await turn();
        assert.equal(card.dataset.state, 'answered');
        assert.equal(card.dataset.ownerComment, 'other device');
        assert.equal(fx.toasts.length, 0);
    } finally { fx.restore(); }
});

test('verbatim unsent draft survives full instance destruction and is keyed by task plus quiz', () => {
    const storage = store();
    let fx = fixture({ storage });
    let card = fx.decision.buildQuizCard(WS_MSG); edit(card, '  preserved\nwords  '); fx.restore();
    fx = fixture({ storage });
    try {
        card = fx.decision.buildQuizCard(WS_MSG);
        assert.equal(field(card).value, '  preserved\nwords  ');
        assert.equal(fx.calls.length, 0);
        const foreign = fx.decision.buildQuizCard({ ...WS_MSG, task_id: 'different' });
        assert.equal(field(foreign).value, '');
        // No separate control clears a draft (owner 19.10, A): emptying the field releases it.
        assert.equal(card.querySelector('.chat-quiz-clear'), null);
        edit(card, '');
        assert.equal(field(card).value, ''); assert.equal(storage.rows.size, 0);
    } finally { fx.restore(); }
});

test('a long unsent draft survives a reload whole, also one saved while closing still took a reason', () => {
    const words = 'Keep every step.\n'.repeat(400);
    const key = 'ouro_quiz_reply_v1:["t-1","qz-1"]';
    for (const saved of [null, { v: 1, draft: words, reason: '', attempt: null }]) {
        const storage = store();
        let fx = fixture({ storage });
        if (saved) storage.rows.set(key, JSON.stringify(saved));
        else edit(fx.decision.buildQuizCard(WS_MSG), words);
        assert.equal(JSON.parse(storage.rows.get(key)).reason, '', 'a page of the previous version still open here reads it too');
        fx.restore();
        fx = fixture({ storage });
        try {
            const card = fx.decision.buildQuizCard(WS_MSG);
            assert.equal(field(card).value, words);
            assert.equal(card.querySelector('.chat-quiz-storage-note').textContent, '');
        } finally { fx.restore(); }
    }
});

test('emptying the unsent words releases a refusal about them, as the retired Clear did', async () => {
    const storage = store();
    const fx = fixture({ storage, fetchImpl: async () => ({ ok: false, status: 422, json: async () => ({ error: 'refused' }) }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG);
        const note = card.querySelector('.chat-quiz-submission-note');
        edit(card, 'my words'); choose(card); await turn();
        assert.match(note.textContent, /Answer not accepted/);
        assert.equal(field(card).value, 'my words', 'a refused answer keeps its draft');
        edit(card, 'my words, edited');
        assert.match(note.textContent, /Answer not accepted/, 'an edit keeps the refusal beside the words it describes');
        edit(card, '');
        assert.equal(note.textContent, '');
        assert.equal(card.querySelector('.chat-quiz-feedback').hidden, true, 'nothing left to say takes no line');
        assert.equal(storage.rows.size, 0);
    } finally { fx.restore(); }
});

test('a mounted quiz rephrases its refusal and recovery actions without touching its draft', async () => {
    const prior = currentPayload(), events = new EventTarget();
    const fx = fixture({ events, fetchImpl: async () => ({ ok: false, status: 422, json: async () => ({}) }) });
    const source = 'Answer not accepted. Your draft is kept; check the question before trying again.';
    try {
        applyPayload({ language: 'ru', entries: { [source]: { text: 'Ответ отклонён.' },
            'Could not record the answer ({status}).': { text: 'Ошибка записи {status}.' }, 'Retry same answer': { text: 'Повторить ответ' } } });
        const card = fx.decision.buildQuizCard(WS_MSG);
        edit(card, '  authored draft  '); choose(card); await turn();
        const entry = field(card), retry = card.querySelector('.chat-quiz-retry'), note = card.querySelector('.chat-quiz-submission-note');
        assert.equal(note.textContent, 'Ответ отклонён.');
        assert.equal(fx.toasts.at(-1).text, 'Ошибка записи 422.');
        assert.equal(retry.textContent, 'Повторить ответ');
        entry.focus();
        const calls = fx.calls.length;
        applyPayload({ language: 'fr', entries: { [source]: { text: 'Réponse refusée.' }, 'Retry same answer': { text: 'Réessayer' } } });
        events.dispatchEvent(new Event('ouro:language-changed'));
        assert.equal(note.textContent, 'Réponse refusée.');
        assert.equal(card.querySelector('.chat-quiz-retry'), retry);
        assert.equal(retry.textContent, 'Réessayer');
        assert.equal(field(card), entry);
        assert.equal(document.activeElement, entry);
        assert.equal(entry.value, '  authored draft  ');
        assert.equal(fx.calls.length, calls);
        assert.deepEqual(pendingMisses(), []);
    } finally { fx.restore(); applyPayload(prior); }
});

test('a code-only memory resolves the stable quiz codes, and a pin outranks a reworded English', async () => {
    const prior = currentPayload(), events = new EventTarget();
    const fx = fixture({ events, fetchImpl: async () => ({ ok: false, status: 422, json: async () => ({}) }) });
    const refusal = 'Answer not accepted. Your draft is kept; check the question before trying again.';
    try {
        // An install that only ever held the d8347fa8 catalogue keys: nothing is keyed by the sentence's text.
        applyPayload({ language: 'ru', entries: {
            'code:quiz.refused': { text: 'Ответ отклонён.', source: refusal, provenance: 'generated' },
            'code:quiz.retry_same': { text: 'Повторить ответ', provenance: 'owner' } } });
        const card = fx.decision.buildQuizCard(WS_MSG);
        edit(card, 'draft'); choose(card); await turn();
        assert.equal(card.querySelector('.chat-quiz-submission-note').textContent, 'Ответ отклонён.');
        // The owner's pin answers even though its entry names no source for a reworded English.
        assert.equal(card.querySelector('.chat-quiz-retry').textContent, 'Повторить ответ');
        assert.ok(!pendingMisses().includes(refusal), 'a resolved code is not a miss');
    } finally { fx.restore(); applyPayload(prior); }
});

test('typing never clears a frozen attempt: an unconfirmed answer keeps its words, note and recovery', async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const fx = fixture({ fetchImpl: () => new Promise(() => {}), fetchDetail: async () => detail() });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG);
        edit(card, 'frozen words'); choose(card);
        mock.timers.tick(15001); await turn(); await turn();
        assert.equal(card.dataset.submission, 'unknown');
        const note = card.querySelector('.chat-quiz-submission-note').textContent;
        assert.ok(note);
        edit(card, '');
        assert.equal(field(card).value, 'frozen words');
        assert.deepEqual([card.dataset.submission, card.querySelector('.chat-quiz-submission-note').textContent], ['unknown', note]);
        assert.equal(card.querySelector('.chat-quiz-forget').hidden, false);
    } finally { fx.restore(); mock.timers.reset(); }
});

test('the feedback follows the answer it describes: Forget first and quiet, the server actions last', async () => {
    const fx = fixture({ fetchImpl: async () => { throw new Error('lost'); }, fetchDetail: async () => detail() });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG);
        const box = card.querySelector('.chat-quiz-comment-box');
        const feedback = card.querySelector('.chat-quiz-feedback');
        // The wrapper keeps the words and Send together; the visible field is named and grows through the composer's sizing.
        assert.deepEqual(box.children.map((node) => node.className), ['chat-quiz-comment', 'chat-quiz-send ui-hit-area']);
        assert.equal(field(card).getAttribute('aria-label'), 'Your answer');
        assert.ok(['content', 'fit'].includes(field(card).dataset.sizing));
        assert.equal(box.nextElementSibling, feedback);
        assert.equal(feedback.hidden, true, 'nothing to say takes no line');
        assert.deepEqual(feedback.children.map((node) => node.className), ['chat-quiz-submission-note', 'chat-quiz-storage-note',
            'chat-quiz-forget btn btn-sm btn-ghost', 'chat-quiz-check btn btn-sm btn-default', 'chat-quiz-cancel btn btn-sm btn-default',
            'chat-quiz-retry btn btn-sm btn-default']);
        choose(card); await turn(); await turn();
        assert.equal(card.dataset.submission, 'unknown');
        assert.equal(feedback.hidden, false);
        assert.deepEqual(['forget', 'check', 'cancel', 'retry'].map((name) => card.querySelector(`.chat-quiz-${name}`).hidden),
            [false, false, true, false]);
    } finally { fx.restore(); }
});

test('unconfirmed attempt survives reload, reads before explicit retry, and replays identical payload despite attempted edits', async () => {
    const words = `  first\nwords  ${'and every step after them. '.repeat(200)}`;  // an only copy, longer than the old limit
    const storage = store();
    let fx = fixture({ storage, fetchImpl: async () => { throw new Error('lost response'); }, fetchDetail: async () => detail() });
    let card = fx.decision.buildQuizCard(WS_MSG); edit(card, words); choose(card); await turn();
    const original = sent(fx)[0]; fx.restore();
    let reads = 0;
    fx = fixture({ storage, fetchDetail: async () => { reads++; return detail(); } });
    try {
        card = fx.decision.buildQuizCard(WS_MSG); await turn();
        assert.equal(fx.calls.length, 0, 'reload only reads; never resends'); assert.equal(reads, 1);
        assert.equal(field(card).value, words);
        edit(card, 'replacement must not be sent');
        card.querySelectorAll('.chat-quiz-option')[0].click(); await turn();
        assert.equal(fx.calls.length, 0);
        assert.equal(field(card).value, words);
        card.querySelector('.chat-quiz-retry').click(); await turn();
        assert.equal(reads, 2, 'the retry gets a new canonical read');
        assert.deepEqual(sent(fx)[0], original);
        assert.equal(storage.rows.size, 0);
    } finally { fx.restore(); }
});

test('a fresh recovery read finding a winning answer or closure suppresses the retry', async () => {
    for (const state of ['answered', 'closed', 'superseded']) {
        let winner = false;
        const fx = fixture({ fetchImpl: async () => { throw new Error('unknown'); },
            fetchDetail: async () => detail(winner ? { ...WS_MSG, state, answered_index: 0, comment: 'saved elsewhere', closed_reason: 'not needed' } : WS_MSG) });
        try {
            const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn(); winner = true;
            card.querySelector('.chat-quiz-retry').click(); await turn();
            assert.equal(fx.calls.length, 1); assert.equal(card.dataset.state, state);
        } finally { fx.restore(); }
    }
});

test('failed or wrong-room canonical read cannot authorize a retry', async () => {
    const fx = fixture({ fetchImpl: async () => ({ ok: false, status: 500 }),
        fetchDetail: async () => ({ ...detail(), chat_id: 23 }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn();
        card.querySelector('.chat-quiz-retry').click(); await turn();
        assert.equal(fx.calls.length, 1); assert.equal(card.dataset.submission, 'unknown');
        assert.match(card.querySelector('.chat-quiz-submission-note').textContent, /could not be confirmed/);
    } finally { fx.restore(); }
});

// An answer saved before its window closed and never confirmed, its card back in a new one: the mount's read finds the
// question answerable and sends nothing. Every read is held until the test lands it, aborted or not.
const ATTEMPT = `ouro_quiz_reply_v1:${JSON.stringify(['t-1', 'qz-1'])}:attempt`;
async function unconfirmed({ answer = { option_index: 1, comment: 'Keep these\nwords.' }, state = 'open', ...options } = {}) {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(), events = new EventTarget(), profile = { foreign: false }, reads = [], question = detail({ ...WS_MSG, state });
    const { feed, room } = roomWithFeed();
    const frozen = { request_id: 'original', decision_id: 'quiz:t-1:qz-1', ...answer };
    const record = (attempt = frozen, dispatch) => JSON.stringify({ v: 1, draft: attempt.comment || '', reason: '', attempt, dispatch });
    storage.setItem(ATTEMPT, record());
    const fx = fixture({ storage, events, feed, foreignProfile: () => profile.foreign, ...options, fetchDetail: (taskId, { quizId, signal }) => new Promise((resolve, reject) => {
        reads.push({ taskId, quizId, signal, land: async body => { resolve(body); await turn(); },
            fail: async () => { reject(new Error('busy')); await turn(); } });
    }) });
    const card = fx.decision.buildQuizCard(question.owner_quiz['qz-1']);
    const control = name => card.querySelector(`.chat-quiz-${name}`);
    const landAll = async () => { for (const read of reads) await read.land(question); };
    await turn(); await landAll();
    return { fx, card, room, storage, events, profile, reads, frozen, record, question, landAll,
        retry: control('retry'), note: () => control('submission-note').textContent,
        press: async name => { control(name).click(); await turn(); },
        slow: async () => { mock.timers.tick(15001); await turn(); },
        shown: () => ['forget', 'check', 'cancel', 'retry'].filter(name => !control(name).hidden),
        posts: () => fx.calls.map(({ url, init }) => [url, init.method, init.body]),
        once: [['/api/decisions', 'POST', JSON.stringify(frozen)]],
        end: () => { fx.restore(); mock.timers.reset(); } };
}

for (const [task, state] of [['live', 'open'], ['finished', 'expired_terminal']]) for (const [kind, answer] of [
    ['a choice', { option_index: 1 }], ['own words', { comment: 'Keep these\nwords.' }],
    ['a choice with words', { option_index: 1, comment: 'Keep these\nwords.' }],
]) test(`one Retry sends ${kind} as saved once a slow check finds a ${task} task's question answerable`, async () => {
    const w = await unconfirmed({ answer, state });
    try {
        assert.deepEqual([w.posts(), w.shown()], [[], ['forget', 'check', 'retry']]);
        await w.press('retry'); await w.press('retry');
        assert.deepEqual(w.reads.map(read => [read.taskId, read.quizId]), [['t-1', 'qz-1'], ['t-1', 'qz-1']],
            'one fresh read of this question alone');
        assert.deepEqual([w.shown(), w.retry.disabled], [['forget', 'cancel', 'retry'], true], 'Cancel stands where Check was');
        assert.match(w.note(), /^Checking that the question can still be answered/);
        await w.slow();
        assert.deepEqual([w.posts(), w.shown(), w.retry.disabled], [[], ['forget', 'cancel', 'retry'], false]);
        assert.match(w.note(), /^Still checking the question\./, 'a slow check is not announced as a failure');
        mock.timers.tick(3000); await w.landAll();
        assert.deepEqual(w.posts(), w.once, 'the same bytes under the same request, once');
        assert.deepEqual([w.card.dataset.state, w.storage.rows.size], ['answered', 0]);
    } finally { w.end(); }
});

test('a check that never returns can be started again: only the new one sends, once', async () => {
    const w = await unconfirmed();
    try {
        await w.press('retry'); await w.slow(); await w.press('retry');
        assert.deepEqual(w.reads.map(read => read.signal?.aborted), [undefined, true, false]);
        await w.reads[1].land(w.question);
        assert.deepEqual(w.posts(), []);
        await w.reads[2].land(w.question);
        assert.deepEqual(w.posts(), w.once);
    } finally { w.end(); }
});

// What ends a waiting Retry, before its bound or past it, whatever its check brings later. `note`: the same saved
// answer stays here under it, and the next Retry sends it. Another window's write counts before its storage event is
// delivered. The window's own events give a look away and its return (chat_reconnect_history.test.js: the whole room).
const elsewhere = (row, delivered) => w => {
    if (row) w.storage.setItem(ATTEMPT, row(w)); else w.storage.rows.clear();
    if (delivered) w.events.dispatchEvent(Object.assign(new Event('storage'), { key: ATTEMPT }));
};
const theirs = w => w.record(w.frozen, { id: 'their-send' });
const newer = w => w.record({ ...w.frozen, request_id: 'newer', option_index: 0 });
for (const past of [false, true]) for (const [what, happens, note] of [
    ['Cancel', w => w.press('cancel'), /^Retry cancelled\. Your original answer is kept\.$/],
    ['a look away and back', w => { w.fx.decision.look(); w.fx.decision.look(); }, /^Not sent again: you switched away /],
    ['something coming over its room', w => coverRoom(w.room), /^Not sent again: you switched away /],
    ['a broken socket', w => w.fx.decision.look(true), /^Not sent again: question status could not be confirmed\. /],
    ['another profile', w => { w.profile.foreign = true; }],
    ['another window sending it', elsewhere(theirs, true), /still unanswered/],
    ['another window sending it, not yet announced', elsewhere(theirs), /still unanswered/],
    ['a newer answer from another window', elsewhere(newer, true)],
    ['a newer answer from another window, not yet announced', elsewhere(newer)],
    ['another window forgetting it', elsewhere(null, true)],
    ['another window forgetting it, not yet announced', elsewhere(null)],
    ['the question closing', w => w.fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'closed' })],
    ['its card leaving', w => w.fx.decision.destroy()],
]) test(`${what} ends a Retry ${past ? 'past' : 'within'} its bound: its late open record sends nothing`, async () => {
    const w = await unconfirmed();
    try {
        await w.press('retry'); if (past) await w.slow();
        await happens(w); await w.landAll();
        assert.deepEqual(w.posts(), []);
        if (!note) return;
        assert.match(w.note(), note);
        assert.deepEqual(JSON.parse(w.storage.getItem(ATTEMPT)).attempt, w.frozen);
        assert.deepEqual(w.shown(), ['forget', 'check', 'retry']);
        await w.press('retry'); await w.landAll();
        assert.deepEqual(w.posts(), w.once, 'a new Retry sends the same answer');
    } finally { w.end(); }
});

// What comes over a room says so on the room's own root (room_retire.js `cover`): Main's page or a Project's panel.
for (const root of ['page active', 'chat-instance-panel']) test(`a cover of .${root.split(' ')[0]} ends a waiting Retry alone: a first press goes on, uncovering sends nothing`, async () => {
    const { feed, room } = roomWithFeed(root), answers = [], reads = [];
    const fx = fixture({ feed, fetchImpl: () => new Promise(resolve => answers.push(resolve)),
        fetchDetail: async taskId => { reads.push(taskId); return detail(); } });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG), waits = () => !card.querySelector('.chat-quiz-cancel').hidden;
        choose(card); coverRoom(room); coverRoom(room, false);
        assert.deepEqual([card.dataset.submission, fx.calls[0].init.signal.aborted], ['sending', false], 'the first press goes on');
        answers[0]({ ok: false, status: 500, json: async () => ({}) }); await turn();
        card.querySelector('.chat-quiz-retry').click();
        assert.equal(waits(), true);
        coverRoom(room);
        assert.equal(waits(), false, 'the Retry ends at the cover, before its read lands');
        await turn(); coverRoom(room, false); await turn();
        assert.deepEqual([fx.calls.length, reads.length], [1, 2], 'neither the late read nor the uncovered room sends the answer or asks again');
    } finally { fx.restore(); }
    assert.equal(room.listenerCount(), 0, 'a room taken down leaves nothing listening on its root');
});

test('a Retry whose slow check cannot confirm the question in this room says so and keeps the answer', async () => {
    const w = await unconfirmed();
    const moved = { ...w.question, project_id: 'p1' }, unplaced = { ...w.question, question_rooms: { 'qz-1': { state: 'unknown' } } };
    try {
        for (const [what, lands] of [['moved', read => read.land(moved)], ['no known room', read => read.land(unplaced)],
            ['absent', read => read.land(null)], ['failed', read => read.fail()]]) {
            await w.press('retry'); await w.slow(); await lands(w.reads.at(-1));
            assert.deepEqual([what, w.posts(), w.card.dataset.submission], [what, [], 'unknown']);
            assert.match(w.note(), /^Not sent again: /, what);
        }
        await w.press('retry'); await w.landAll();
        assert.deepEqual(w.posts(), w.once);
    } finally { w.end(); }
});

for (const cancelled of [false, true]) for (const [what, final] of [
    ['the same answer', { state: 'answered', answered_index: 1, comment: 'Keep these\nwords.' }],
    ['another answer', { state: 'answered', answered_index: 0 }], ['a closure', { state: 'closed', closed_reason: 'Not needed.' }],
]) test(`a slow check${cancelled ? ', even cancelled,' : ''} that finds ${what} recorded settles the card without a send`, async () => {
    const w = await unconfirmed();
    try {
        await w.press('retry'); await w.slow(); if (cancelled) await w.press('cancel');
        await w.reads[1].land(detail({ ...WS_MSG, ...final }));
        assert.deepEqual([w.posts(), w.card.dataset.state, w.storage.rows.size], [[], final.state, 0]);
    } finally { w.end(); }
});

test('a status check sends nothing, slow or after a cancelled Retry', async () => {
    const w = await unconfirmed();
    try {
        await w.press('check'); await w.slow(); await w.landAll();
        await w.press('retry'); await w.press('cancel'); await w.press('check'); await w.landAll();
        assert.deepEqual([w.posts(), w.shown()], [[], ['forget', 'check', 'retry']]);
        assert.match(w.note(), /You can explicitly retry the same answer/);
    } finally { w.end(); }
});

test('two mounted forms waiting on one saved answer send it once', async () => {
    const w = await unconfirmed({ fetchImpl: () => new Promise(() => {}) });
    const reads = [], b = baseFixture({ storage: w.storage, events: w.events, isMain: true,
        fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    const landB = async () => { for (const land of reads) land(w.question); await turn(); };
    try {
        const sibling = b.decision.buildQuizCard(WS_MSG); await turn(); await landB();
        await w.press('retry'); sibling.querySelector('.chat-quiz-retry').click(); await turn();
        await w.landAll();
        assert.equal(sibling.dataset.submission, 'sending', 'the other form shows the send in flight');
        await landB();
        assert.deepEqual([w.posts(), b.calls], [w.once, []]);
    } finally { b.restore(); w.end(); }
});

for (const lost of ['save', 'read back']) test(`an answer this window could not ${lost} is sent again after a slow check, unchanged`, async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const storage = store(), reads = [], denied = () => { throw Error('denied'); };
    if (lost === 'save') storage.setItem = denied;
    const fx = fixture({ storage, fetchImpl: async () => { throw new Error('lost'); }, fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); edit(card, '  only here  '); choose(card); await turn();
        reads[0](detail()); await turn();
        if (lost !== 'save') storage.getItem = denied;
        card.querySelector('.chat-quiz-retry').click(); await turn();
        mock.timers.tick(18001); await turn();
        reads[1](detail()); await turn();
        assert.deepEqual([fx.calls.length, fx.calls[1].init.body], [2, fx.calls[0].init.body]);
    } finally { fx.restore(); mock.timers.reset(); }
});

test('local storage failure never blocks immediate feedback or overrides a later server answer', async () => {
    const storage = { getItem() { throw new Error('denied'); }, setItem() { throw new Error('full'); }, removeItem() { throw new Error('denied'); } };
    let finish;
    const fx = fixture({ storage, fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        assert.equal(card.dataset.submission, 'sending');
        assert.match(card.querySelector('.chat-quiz-storage-note').textContent, /Local saving is unavailable/);
        finish({ ok: true, status: 200, json: async () => ({ ok: true, state: 'answered', answered_index: 1 }) }); await turn();
        assert.equal(card.dataset.state, 'answered'); assert.equal(card.querySelector('.chat-quiz-storage-note').textContent, '');
    } finally { fx.restore(); }
});

test('a hung POST becomes unknown, may reconcile, and destroy releases its transport without automatic resend', async () => {
    mock.timers.enable({ apis: ['setTimeout'] });
    const fx = fixture({ fetchImpl: () => new Promise(() => {}), fetchDetail: async () => detail() });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        mock.timers.tick(15001); await turn();
        assert.equal(card.dataset.submission, 'unknown'); assert.equal(fx.calls.length, 1);
        assert.equal(card.querySelector('.chat-quiz-retry').disabled, false);
        fx.decision.destroy(); assert.equal(fx.calls[0].init.signal.aborted, true);
    } finally { fx.restore(); mock.timers.reset(); }
});

test('two mounted Main/Project forms sync drafts without GETs; one shared pending attempt gates both', async () => {
    const storage = store(), events = new EventTarget();
    let reads = 0, finish, winner = false;
    const read = async () => { reads++; return { task_id: 't-1', project_id: 'p1', owner_quiz: { 'qz-1': {
        ...WS_MSG, ...(winner ? { state: 'answered', answered_index: 1, comment: 'shared draft' } : {}),
    } } }; };
    const a = baseFixture({ storage, events, isMain: true, fetchDetail: read,
        fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    const main = a.decision.buildQuestionPointer({ ...WS_MSG, quiz_state: 'open', project_id: 'p1', project_chat_id: 23 });
    const b = baseFixture({ storage, events, projectId: 'p1', chatId: 23, fetchDetail: read });
    try {
        const project = b.decision.buildQuizCard(WS_MSG);
        edit(main, 'shared draft'); await turn();
        assert.equal(field(project).value, 'shared draft'); assert.equal(reads, 0, 'typing never GETs');
        choose(main); choose(project); await turn();
        assert.equal(a.calls.length, 1); assert.equal(b.calls.length, 0);
        assert.equal(project.dataset.submission, 'sending');
        assert.equal(field(project).readOnly, true);
        winner = true;
        finish({ ok: true, status: 200, json: async () => ({ ok: true, state: 'answered', answered_index: 1, comment: 'shared draft' }) });
        await turn(); await turn();
        assert.equal(main.dataset.state, 'answered'); assert.equal(project.dataset.state, 'answered');
        assert.equal(reads, 1, 'only learning settlement asks the other view to reconcile');
    } finally { b.restore(); a.restore(); }
});

test('Project recovery requires its existing project binding; foreign and unknown room proofs never authorize POST', async () => {
    for (const room of [{ state: 'known', project_id: 'foreign', chat_id: 99 }, { state: 'unknown' }]) {
        const storage = store();
        let fx = baseFixture({ storage, projectId: 'p1', chatId: 23, fetchImpl: async () => { throw new Error('lost'); } });
        let card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn(); fx.restore();
        fx = baseFixture({ storage, projectId: 'p1', chatId: 23, rawDetail: true, fetchDetail: async () => ({
            task_id: 't-1', question_rooms: { 'qz-1': room }, owner_quiz: { 'qz-1': WS_MSG },
        }) });
        try {
            card = fx.decision.buildQuizCard(WS_MSG); await turn();
            card.querySelector('.chat-quiz-retry').click(); await turn();
            assert.equal(fx.calls.length, 0); assert.equal(card.dataset.submission, 'unknown');
        } finally { fx.restore(); }
    }
});

test('a private Main question its Project also shows recovers there; another Project never does', async () => {
    for (const [also, posts] of [[['p1'], 1], [['other'], 0]]) {
        const storage = store();
        let fx = baseFixture({ storage, projectId: 'p1', chatId: 23, fetchImpl: async () => { throw new Error('lost'); } });
        let card = fx.decision.buildQuizCard(WS_MSG); choose(card); await turn(); fx.restore();
        fx = baseFixture({ storage, projectId: 'p1', chatId: 23, rawDetail: true, fetchDetail: async () => ({
            task_id: 't-1', owner_quiz: { 'qz-1': WS_MSG },
            question_rooms: { 'qz-1': { state: 'known', chat_id: 1, project_id: '', also_project_ids: also } },
        }) });
        try {
            card = fx.decision.buildQuizCard(WS_MSG); await turn();
            card.querySelector('.chat-quiz-retry').click(); await turn();
            assert.equal(fx.calls.length, posts, also.join());
        } finally { fx.restore(); }
    }
});

// A private Presence question is Main's own: its row names the Project of its work only as a reference. A copy of a Project's
// question and the Project's room still need the server's word that the question is shown there.
test('a question answers for the place its card stands in, not for the Project its row refers to', async () => {
    const row = { ...WS_MSG, project_id: 'p1', project_name: 'Storage',
        presence_contact: { task_id: 't-1', binding_id: 'place', source_event_id: 'event' } };
    const fetchDetail = async () => ({ task_id: 't-1', owner_quiz: { 'qz-1': WS_MSG },
        question_rooms: { 'qz-1': { state: 'known', chat_id: 1, project_id: '' } } });
    const native = fx => fx.decision.buildQuizCard(row);
    for (const [place, options, proven, draw] of [
        ['Main', { isMain: true }, true, native],
        ["Main's copy", { isMain: true }, false, fx => fx.decision.buildQuestionPointer({ ...row, quiz_state: 'open', project_chat_id: 23 })],
        ['the Project', { projectId: 'p1', chatId: 23 }, false, native],
    ]) for (const again of [false, true]) {
        const fx = baseFixture({ ...options, rawDetail: true, fetchDetail, fetchImpl: async () => { throw new Error('lost'); } });
        try {
            const card = draw(fx);
            if (!again) fx.decision.look();  // the first press after a look away reads its question before it is sent
            choose(card); await turn(); await turn();
            if (again) { card.querySelector('.chat-quiz-retry').click(); await turn(); await turn(); }
            assert.equal(fx.calls.length, Number(again) + Number(proven), `${place}, ${again ? 'Retry' : 'first press after a look'}`);
        } finally { fx.restore(); }
    }
});

test('a late negative response of an older attempt cannot clear a different attempt learned from another view', async () => {
    const events = new EventTarget(), storage = store();
    let finish;
    const fx = fixture({ events, storage, fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
    try {
        const card = fx.decision.buildQuizCard(WS_MSG); choose(card);
        const first = sent(fx)[0];
        const replacement = { v: 1, draft: 'newer attempt', reason: '', attempt: {
            ...first, request_id: 'another-owner-attempt', comment: 'newer attempt', option_index: 0,
        } };
        events.dispatchEvent(new CustomEvent('ouro:quiz-reply', { detail: {
            key: `ouro_quiz_reply_v1:${JSON.stringify(['t-1', 'qz-1'])}`, record: replacement, phase: 'unknown',
        } }));
        finish({ ok: false, status: 422, json: async () => ({ error: 'old refusal' }) }); await turn();
        assert.equal(card.dataset.submission, 'unknown'); assert.equal(field(card).value, 'newer attempt');
        assert.equal(fx.toasts.length, 0); assert.equal(fx.calls.length, 1);
    } finally { fx.restore(); }
});

test('a competing browser press settles cleanly on a file-only winner (409, 200, 503 owed, auto and manual reconcile) without prompting a retry', async () => {
    const files = [
        { name: 'shot.png', kind: 'image', size: 12, sha256: 'a'.repeat(64) },
        { name: 'big.mp4', kind: 'file', unavailable: 'too_large', limit_bytes: 10485760 },
    ];
    const shown = '📎 shot.png\n📎 big.mp4: not received, too large';
    for (const [label, status, ok, body] of [
        ['409 race loser', 409, false, { state: 'answered', attachments: files }],
        ['200 replay', 200, true, { ok: true, state: 'answered', duplicate: true, attachments: files }],
        ['503 owed delivery', 503, false, {
            state: 'answered', attachments: files,
            question_delivery: { state: 'owed', kind: 'answer', reason_code: 'mailbox_write_failed' },
        }],
    ]) {
        const fx = fixture({ fetchImpl: async () => ({ ok, status, json: async () => body }) });
        try {
            const card = fx.decision.buildQuizCard(WS_MSG);
            edit(card, 'my browser draft');
            choose(card);
            await turn();
            assert.equal(card.dataset.state, 'answered', label);
            assert.equal(card.dataset.submission, '', `${label}: no unconfirmed/retry hold`);
            assert.equal(card.querySelector('.chat-quiz-retry').hidden, true, label);
            assert.equal(field(card), null, label);
            assert.equal(card.querySelector('.chat-quiz-answer'), null, `${label}: no owner caption`);
            assert.equal(card.querySelector('.chat-quiz-answer-files')?.textContent, shown, label);
        } finally { fx.restore(); }
    }

    // Auto-reconcile on POST loss settles immediately when GET /api/tasks/{id} already returns the file-only winner.
    const auto = fixture({
        fetchImpl: async () => { throw new Error('network lost'); },
        fetchDetail: async () => detail({ ...WS_MSG, state: 'answered', asked_at: WS_MSG.ts, attachments: files }),
    });
    try {
        const card = auto.decision.buildQuizCard(WS_MSG);
        choose(card); await turn();
        assert.equal(card.dataset.state, 'answered');
        assert.equal(card.dataset.submission, '');
        assert.equal(card.querySelector('.chat-quiz-retry').hidden, true);
        assert.equal(card.querySelector('.chat-quiz-answer'), null);
        assert.equal(card.querySelector('.chat-quiz-answer-files')?.textContent, shown);
    } finally { auto.restore(); }

    // Manual Check status: first read sees the question still open (card stays unknown), next read returns the file-only winner.
    let settledBlock = { ...WS_MSG, state: 'open', asked_at: WS_MSG.ts };
    const manual = fixture({
        fetchImpl: async () => { throw new Error('network lost'); },
        fetchDetail: async () => detail(settledBlock),
    });
    try {
        const card = manual.decision.buildQuizCard(WS_MSG);
        choose(card); await turn();
        assert.equal(card.dataset.state, 'open');
        assert.equal(card.dataset.submission, 'unknown');
        assert.equal(card.querySelector('.chat-quiz-retry').hidden, false);
        settledBlock = { ...WS_MSG, state: 'answered', asked_at: WS_MSG.ts, attachments: files };
        card.querySelector('.chat-quiz-check').click(); await turn();
        assert.equal(card.dataset.state, 'answered');
        assert.equal(card.dataset.submission, '');
        assert.equal(card.querySelector('.chat-quiz-retry').hidden, true);
        assert.equal(card.querySelector('.chat-quiz-answer'), null);
        assert.equal(card.querySelector('.chat-quiz-answer-files')?.textContent, shown);
    } finally { manual.restore(); }

    // Malformed empty or nameless answered bodies (no index, no comment, no named file outcome) stay unconfirmed.
    for (const bad of [{ state: 'answered' }, { state: 'answered', attachments: [{}] }]) {
        const empty = fixture({ fetchImpl: async () => ({ ok: false, status: 409, json: async () => bad }) });
        try {
            const card = empty.decision.buildQuizCard(WS_MSG);
            choose(card); await turn();
            assert.equal(card.dataset.state, 'open', JSON.stringify(bad));
            assert.equal(card.dataset.submission, 'unknown', JSON.stringify(bad));
        } finally { empty.restore(); }
    }
});
