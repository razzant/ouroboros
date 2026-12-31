// Project questions in Main (docs/DESIGN.md "Project question mirror"): every open, passed,
// finished or replaced Project question is the Project's own form in Main, plus one chip that
// opens it in its Project. The first confirmed answer from any source shows the result for five
// seconds and removes only the Main copy; an answered question never enters Main again.
import assert from 'node:assert/strict';
import test, { mock } from 'node:test';
import { nextRevisionOrder } from '../modules/chat_timeline_order.js';
import { vouchedBy } from '../modules/question_presentation.js';
import { NodeStub, fixture, frameBubble, layOut, laidOutFeed, turn } from './chat_decision_fixture.js';

// The rows the producer emits (ouroboros/project_dialogue.py::project_question_pointer): complete
// for display, `ts` from the question's own asked_at. One batch is asked in sequence.
const ASKED = ['2026-09-18T22:00:00+00:00', '2026-09-18T22:00:07+00:00'];
const ROW = { role: 'system', system_type: 'project_question_pointer', task_id: 't-1', quiz_id: 'qz-1',
    project_id: 'p1', project_chat_id: 23, project_name: 'Storage', ts: ASKED[0], quiz_state: 'open',
    question: 'Merge **now**?', options: ['Yes', 'No'], option_details: ['Ship today', 'Wait for CI'],
    stake: 'Release timing', recommended_index: 0 };
const WAITING = { ...ROW, wait_for_answer: true, owner_wait_state: 'waiting' };
const SETTLE_MS = 5000;
const text = (node, name) => node.querySelector(`.${name}`)?.textContent ?? null;
const options = (node) => node.querySelectorAll('.chat-quiz-option');
const labels = (node) => options(node).map((button) => text(button, 'chat-quiz-option-label'));
// A Main copy names its Project in its bubble's voice line, beside `Ouroboros` (owner 19.10, A).
const chipOf = (card) => card.parentNode.querySelector('.chat-quiz-project');

// A Main column: bubbles are framed and mounted like chat.js does, and retirement goes through
// the one removal seam the chat instance hands over.
function mainFixture(extra = {}) {
    const column = new NodeStub();
    const removed = [];
    const fx = fixture({ isMain: true, frameNode: frameBubble,
        insertMessageNode: (node) => { column.append(node); return true; },
        removeMessageNode: (node) => { removed.push(node); node.remove(); },
        ...extra });
    const cards = () => column.children.map((bubble) => bubble.querySelector('.chat-quiz-card'));
    return { ...fx, column, removed, cards, add: (row) => fx.decision.appendQuestionPointer(row) };
}

function withTimers(run) {
    mock.timers.enable({ apis: ['setTimeout'] });
    return Promise.resolve().then(run).finally(() => mock.timers.reset());
}

test('a realistic burst: every unanswered question is the full Project form, an answered one never enters Main', () => {
    const fx = mainFixture();
    try {
        fx.add({ ...ROW, quiz_id: 'q-answered', quiz_state: 'answered', answered_index: 0 });
        fx.add({ ...WAITING, quiz_id: 'q-resumed', owner_wait_state: 'resumed' });
        fx.add({ ...ROW, quiz_id: 'q-optional', assumption: 'Yes meanwhile' });
        fx.add({ ...ROW, quiz_id: 'q-finished', quiz_state: 'expired_terminal', wait_for_answer: true });
        fx.add({ ...ROW, quiz_id: 'q-replaced', quiz_state: 'superseded' });
        fx.add({ ...WAITING, quiz_id: 'q-waiting', ts: ASKED[1] });
        const cards = fx.cards();
        assert.deepEqual(cards.map((card) => card.dataset.quizId), ['q-resumed', 'q-optional', 'q-finished', 'q-replaced', 'q-waiting']);
        assert.deepEqual(cards.map((card) => text(card, 'chat-quiz-status-text')), [
            'Unanswered · task continued',
            'Unanswered',
            'Unanswered · task finished',
            'Replaced by a newer question',
            'Waiting for your answer',
        ]);
        for (const card of cards) {
            assert.ok(card.classList.contains('chat-quiz-card') && card.classList.contains('project-question-card'));
            assert.equal(text(card, 'chat-quiz-chip'), 'Question');
            assert.equal(text(card.parentNode, 'chat-live-project-name'), 'Storage');
            assert.equal(card.querySelector('.chat-quiz-project'), null, 'the reference is the bubble\'s, not the card\'s');
            assert.equal(text(card, 'chat-quiz-question'), 'Merge **now**?');
            assert.equal(text(card, 'chat-quiz-stake'), 'At stake: Release timing');
            assert.deepEqual(labels(card), ['Yes', 'No']);
            assert.deepEqual(options(card).map((button) => text(button, 'chat-quiz-option-detail')), ['Ship today', 'Wait for CI']);
            assert.ok(options(card)[0].querySelector('.chat-quiz-option-recommended'), 'index zero is a recommendation too');
            assert.equal(card.querySelector('.chat-quiz-details-unavailable'), null);
        }
        // Answerable questions carry the own-answer field; the replaced one is a read-only record.
        assert.deepEqual(cards.map((card) => Boolean(card.querySelector('.chat-quiz-comment'))), [true, true, true, false, true]);
        assert.deepEqual(cards.map((card) => options(card)[0].disabled), [false, false, false, true, false]);
        assert.equal(text(cards[1], 'chat-quiz-assumption'), 'Continuing meanwhile: Yes meanwhile');
        assert.equal(text(cards[4], 'chat-quiz-assumption'), 'Waiting for your answer; Stop and the task deadline still apply.');
        assert.match(text(cards[0], 'chat-quiz-assumption'), /^The wait ended without an answer/);
    } finally { fx.restore(); }
});

test('the mirror is the Project form node for node; its one addition is the Project reference in its voice line', () => {
    const shape = (node) => [node.className, node.textContent, node.disabled, node.children.map(shape)];
    const room = fixture({ frameNode: frameBubble });
    const main = mainFixture();
    try {
        main.add({ ...WAITING, assumption: 'Yes meanwhile' });
        const mirror = main.cards()[0];
        // The Project room replays the same ask from its own chat row (option objects, stake).
        const own = room.decision.buildQuizCard({ role: 'assistant', task_id: 't-1', ts: ASKED[0], text: 'Merge **now**?',
            msg_type: 'quiz', quiz: { quiz_id: 'qz-1', state: 'open', wait_for_answer: true, owner_wait_state: 'waiting',
                stake: 'Release timing', assumption: 'Yes meanwhile', options: [
                    { label: 'Yes', detail: 'Ship today', recommended: true }, { label: 'No', detail: 'Wait for CI' }] } })
            .querySelector('.chat-quiz-card');
        const [head, ...body] = mirror.children;
        const [ownHead, ...ownBody] = own.children;
        assert.deepEqual(body.map(shape), ownBody.map(shape));
        // One head in every room: the chip, the status beside it (it describes the question), the quiet Close alone
        // at the row's end (owner 19.10, A).
        assert.deepEqual(shape(head), shape(ownHead));
        assert.deepEqual(head.children.map((node) => node.className),
            ['chat-quiz-chip', 'chat-quiz-status', 'chat-quiz-head-end', 'chat-quiz-sending-announcement']);
        assert.deepEqual(head.children[2].children.map((node) => node.className), ['chat-quiz-close ui-hit-area']);
        assert.equal(own.classList.contains('project-question-card'), false);
        // The mirror's one addition: the Project reference beside `Ouroboros` in its bubble's voice line; the room's
        // own card names no Project and keeps the plain sender line.
        const [voice] = mirror.parentNode.children;
        assert.deepEqual(voice.children.map((node) => node.className), ['sender', 'chat-live-project-card-btn chat-quiz-project ui-hit-area']);
        assert.equal(own.parentNode.children[0].className, 'sender');
        const chip = voice.children[1];
        assert.equal(chip.querySelector('.chat-live-project-status').getAttribute('aria-hidden'), 'true');
        chip.click();
        assert.deepEqual(main.opened.map((detail) => [detail.project.id, detail.project.chat_id, detail.task_id, detail.quiz_id]),
            [['p1', 23, 't-1', 'qz-1']]);
    } finally { main.restore(); room.restore(); }
});

test('an answer pressed in Main shows the result for five seconds, then only the Main copy goes', () => withTimers(async () => {
    const fx = mainFixture();
    try {
        fx.add(WAITING);
        const [card] = fx.cards();
        options(card)[1].click();
        options(card)[0].click();
        await turn();
        const sent = JSON.parse(fx.calls[0].init.body);
        assert.deepEqual([fx.calls.length, sent.decision_id, sent.option_index, 'comment' in sent], [1, 'quiz:t-1:qz-1', 1, false]);
        assert.deepEqual([card.dataset.state, text(card, 'chat-quiz-status-text')], ['answered', 'You answered']);
        assert.ok(options(card)[1].classList.contains('chosen') && options(card).every((button) => button.disabled));
        assert.equal(card.querySelector('.chat-quiz-comment'), null, 'a settled copy takes no more input');
        mock.timers.tick(SETTLE_MS - 1);
        assert.equal(fx.column.children.length, 1, 'the result stays readable for the whole moment');
        mock.timers.tick(1);
        assert.deepEqual([fx.column.children.length, fx.removed.length], [0, 1]);
        // Neither the stale open snapshot nor the answered one brings it back.
        fx.add(WAITING);
        fx.add({ ...ROW, quiz_state: 'answered', answered_index: 1 });
        fx.decision.appendActivityQuestion({ ...WAITING, owner_wait_state: 'waiting' });
        assert.deepEqual([fx.column.children.length, fx.calls.length], [0, 1]);
    } finally { fx.restore(); }
}));

test('an answer from any other source settles the copy once; repeated observations never restart the countdown', () => withTimers(async () => {
    const fx = mainFixture();
    try {
        fx.add({ ...WAITING, quiz_id: 'from-project' });
        fx.add({ ...ROW, quiz_id: 'from-history' });
        fx.add({ ...WAITING, quiz_id: 'from-census', ts: ASKED[1] });
        const [project, history, census] = fx.cards();
        // The Project form (or another device) answered: the live quiz_state frame.
        fx.decision.applyQuizStateFrame({}, { type: 'quiz_state', task_id: 't-1', quiz_id: 'from-project', state: 'answered',
            answered_index: 0, comment: 'From the Project form.', ts: '2026-09-18T23:59:59+00:00' });
        assert.deepEqual([text(project, 'chat-quiz-status-text'), text(project, 'chat-quiz-answer')],
            ['You answered', "Owner's answer: From the Project form."]);
        mock.timers.tick(3000);
        // A history re-read carries the same answer, and so does the next census tick.
        fx.add({ ...ROW, quiz_id: 'from-project', quiz_state: 'answered', answered_index: 0 });
        fx.add({ ...ROW, quiz_id: 'from-history', quiz_state: 'answered', comment: 'Neither — use the archive.' });
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'from-census', ts: ASKED[1], quiz_state: 'answered',
            answered_index: 1, owner_wait_state: 'resumed' });
        assert.equal(text(history, 'chat-quiz-answer'), "Owner's answer: Neither — use the archive.");
        assert.ok(options(census)[1].classList.contains('chosen'));
        mock.timers.tick(1999);
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'from-project', state: 'answered', answered_index: 0 });
        mock.timers.tick(1);
        assert.deepEqual(fx.cards().map((card) => card.dataset.quizId), ['from-history', 'from-census'],
            'the first answer started the only countdown');
        mock.timers.tick(3000);
        assert.deepEqual([fx.column.children.length, fx.removed.length], [0, 3]);
        assert.equal(fx.calls.length, 0, 'observing an answer never sends one');
    } finally { fx.restore(); }
}));

test('own words answer from Main; a failed attempt stays answerable and a lost race settles into the winner', () => withTimers(async () => {
    const replies = [
        { ok: false, status: 500, json: async () => ({}) },
        { ok: false, status: 409, json: async () => ({ state: 'answered', answered_index: 1, comment: 'Winner.' }) },
    ];
    const fx = mainFixture({ fetchDetail: async () => ({ task_id: 't-1', project_id: 'p1', owner_quiz: { 'qz-1': { ...ROW, state: 'open' } } }),
        fetchImpl: async (_url, init) => replies.shift()
        || { ok: true, status: 200, json: async () => ({ ok: true, state: 'answered', comment: JSON.parse(init.body).comment }) } });
    try {
        fx.add(WAITING);
        fx.add({ ...ROW, quiz_id: 'own-words' });
        const [raced, own] = fx.cards();
        options(raced)[0].click();
        await turn();
        assert.deepEqual([raced.dataset.state, fx.toasts[0].text], ['open', 'Answer not confirmed. Your original answer is kept.']);
        mock.timers.tick(SETTLE_MS);
        assert.equal(fx.column.children.length, 2, 'a refused attempt starts no countdown');
        raced.querySelector('.chat-quiz-retry').click();
        await turn();
        assert.deepEqual([raced.dataset.state, text(raced, 'chat-quiz-answer'), fx.toasts[1].text],
            ['answered', "Owner's answer: Winner.", 'Already answered.']);
        assert.ok(options(raced)[1].classList.contains('chosen'));
        const field = own.querySelector('.chat-quiz-comment');
        field.value = 'Neither — keep both.';
        field.listeners.get('input')();
        own.querySelector('.chat-quiz-send').click();
        await turn();
        const sent = JSON.parse(fx.calls.at(-1).init.body);
        assert.deepEqual([sent.comment, 'option_index' in sent], ['Neither — keep both.', false]);
        assert.equal(text(own, 'chat-quiz-answer'), "Owner's answer: Neither — keep both.");
        mock.timers.tick(SETTLE_MS);
        assert.equal(fx.column.children.length, 0);
    } finally { fx.restore(); }
}));

test('Enter answers from the Main copy through its Send; focus stays, then goes to the composer', () => withTimers(async () => {
    let composer = 0;
    const fx = mainFixture({ focusAfterRemoval: () => { composer += 1; } });
    try {
        fx.add(WAITING);
        const [card] = fx.cards();
        const field = card.querySelector('.chat-quiz-comment');
        field.focus();
        field.value = 'Neither —\nask legal first.';
        field.listeners.get('input')();
        const enter = { key: 'Enter', preventDefault() { enter.defaultPrevented = true; } };
        field.listeners.get('keydown')(enter);
        await turn();
        const sent = JSON.parse(fx.calls[0].init.body);
        assert.deepEqual([enter.defaultPrevented, fx.calls.length, sent.decision_id, sent.comment, 'option_index' in sent],
            [true, 1, 'quiz:t-1:qz-1', 'Neither —\nask legal first.', false]);
        assert.equal(text(card, 'chat-quiz-answer'), "Owner's answer: Neither —\nask legal first.");
        assert.equal(document.activeElement, card.querySelector('.chat-quiz-question'), 'focus stays in the settled copy');
        mock.timers.tick(SETTLE_MS);
        assert.deepEqual([fx.column.children.length, composer], [0, 1]);
    } finally { fx.restore(); }
}));

test('an unknown source keeps what is known; otherwise the copy is a safe record with its way to the Project', () => {
    const fx = mainFixture();
    try {
        fx.add(WAITING);
        fx.add({ ...ROW, quiz_state: 'unknown', source_status: 'unavailable', question: '', options: [] });
        const [known] = fx.cards();
        assert.deepEqual([known.dataset.state, text(known, 'chat-quiz-status-text')], ['open', 'Waiting for your answer']);
        assert.equal(known.querySelector('.chat-quiz-mark').dataset.hue, 'owner', 'the copy carries the owner\'s dot too');
        assert.equal(options(known)[0].disabled, false, 'an unavailable read never disables a known question');
        fx.add({ ...ROW, quiz_id: 'cold', quiz_state: 'unknown', source_status: 'unavailable' });
        const cold = fx.cards()[1];
        assert.deepEqual([cold.dataset.state, text(cold, 'chat-quiz-status-text')], ['unknown', 'Status unavailable']);
        assert.equal(cold.querySelector('.chat-quiz-mark').dataset.hue, 'neutral', 'an unreadable source claims no move');
        assert.ok(options(cold).every((button) => button.disabled) && !cold.querySelector('.chat-quiz-comment'),
            'no invented invitation to answer');
        // The source becomes readable: the whole answerable form mounts where the record was.
        fx.add({ ...ROW, quiz_id: 'cold', quiz_state: 'open' });
        const upgraded = fx.cards()[1];
        assert.notEqual(upgraded, cold);
        assert.deepEqual([upgraded.dataset.state, Boolean(upgraded.querySelector('.chat-quiz-comment'))], ['open', true]);
        // A census row that names a wait but not its form: a partial copy, then the form in place.
        fx.decision.appendActivityQuestion({ task_id: 't-9', quiz_id: 'narrow', project_id: 'p1', project_chat_id: 23,
            quiz_state: 'open', owner_wait_state: 'waiting', ts: ASKED[1] });
        const partial = fx.cards()[2];
        assert.deepEqual([text(partial, 'chat-quiz-question'), options(partial).length, Boolean(partial.querySelector('.chat-quiz-comment'))],
            ['Open the original question for its text.', 0, false]);
        chipOf(partial).click();
        assert.equal(fx.opened.at(-1).quiz_id, 'narrow');
        fx.add({ ...WAITING, task_id: 't-9', quiz_id: 'narrow', ts: ASKED[1], project_name: 'Storage v2' });
        const full = fx.cards()[2];
        assert.deepEqual([labels(full), text(full.parentNode, 'chat-live-project-name'), fx.column.children.length], [['Yes', 'No'], 'Storage v2', 3]);
    } finally { fx.restore(); }
});

test('a partial copy that learns its form together with the answer still shows the result, then goes', () => withTimers(() => {
    const fx = mainFixture();
    const narrow = (quizId) => fx.decision.appendActivityQuestion({ task_id: 't-9', quiz_id: quizId, project_id: 'p1',
        project_chat_id: 23, quiz_state: 'open', owner_wait_state: 'waiting', ts: ASKED[1] });
    try {
        // The census names the wait before any row carries its form; the next history read is
        // complete and already answered (the Project form or another device answered meanwhile).
        narrow('at-once');
        const partial = fx.cards()[0];
        assert.equal(options(partial).length, 0);
        fx.add({ ...WAITING, task_id: 't-9', quiz_id: 'at-once', ts: ASKED[1], quiz_state: 'answered', answered_index: 1,
            owner_wait_state: 'resumed' });
        const full = fx.cards()[0];
        assert.notEqual(full, partial, 'the whole form mounts in place of the partial copy');
        assert.deepEqual([full.dataset.state, text(full, 'chat-quiz-status-text'), labels(full)], ['answered', 'You answered', ['Yes', 'No']]);
        assert.ok(options(full)[1].classList.contains('chosen') && options(full).every((button) => button.disabled));
        mock.timers.tick(SETTLE_MS - 1);
        assert.equal(fx.column.children.length, 1, 'the result stays readable for the whole moment');
        mock.timers.tick(1);
        assert.deepEqual([fx.column.children.length, fx.removed.length], [0, 1]);
        // An answer observed while the copy was still partial keeps its one countdown across the remount.
        narrow('answered-first');
        fx.decision.applyQuizStateFrame({}, { task_id: 't-9', quiz_id: 'answered-first', state: 'answered', answered_index: 0 });
        mock.timers.tick(2000);
        fx.add({ ...WAITING, task_id: 't-9', quiz_id: 'answered-first', ts: ASKED[1], quiz_state: 'answered', answered_index: 0 });
        assert.deepEqual([labels(fx.cards()[0]), options(fx.cards()[0])[0].classList.contains('chosen')], [['Yes', 'No'], true]);
        mock.timers.tick(SETTLE_MS - 2001);
        assert.equal(fx.column.children.length, 1);
        mock.timers.tick(1);
        assert.deepEqual([fx.column.children.length, fx.removed.length], [0, 2], 'never restarted by the remount');
    } finally { fx.restore(); }
}));

test('a removed copy stays removed after the bounded memory forgets it: the canonical source decides', () => withTimers(async () => {
    // The task detail the owner-quiz store serves (GET /api/tasks/{id}): the canonical lifecycle.
    const canonical = { 't-1': { 'qz-1': 'open', 'fresh': 'open', 'kept': 'open' } };
    const reads = [];
    let unavailable = false;
    const fetchDetail = async (taskId) => {
        reads.push(taskId);
        if (unavailable) throw new Error('detail read failed');
        return { task_id: taskId, project_id: 'p1', owner_quiz: Object.fromEntries(Object.entries(canonical[taskId] || {})
            .map(([quizId, state]) => [quizId, { quiz_id: quizId, state, question: 'Merge **now**?', options: ['Yes', 'No'],
                asked_at: ASKED[0], ...(state === 'answered' ? { answered_index: 0 } : {}) }])) };
    };
    const fx = mainFixture({ fetchDetail });
    let noise = 0;
    const forget = () => {
        // A long-lived Main observes many other questions (every quiz_state frame is one) past
        // the memory's bound (OBSERVATION_LIMIT, 2000).
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${noise += 1}`, state: 'open' });
    };
    try {
        fx.add(WAITING);
        fx.add({ ...WAITING, quiz_id: 'kept' });
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 0 });
        canonical['t-1']['qz-1'] = 'answered';
        mock.timers.tick(SETTLE_MS);
        assert.deepEqual(fx.cards().map((card) => card.dataset.quizId), ['kept']);
        assert.equal(reads.length, 0, 'while this tab still remembers, nothing is re-read');
        forget();
        // A stale open snapshot (a history page or census read begun before the answer): the
        // copy is not resurrected, neither at once nor after the canonical read.
        fx.add(WAITING);
        fx.decision.appendActivityQuestion({ ...WAITING });
        assert.deepEqual(fx.cards().map((card) => card.dataset.state), ['open', 'unknown']);
        await turn();
        assert.deepEqual([fx.cards().map((card) => card.dataset.quizId), reads], [['kept'], ['t-1']],
            'one canonical read for the question, however many snapshots named it');
        fx.add(WAITING);
        assert.deepEqual([fx.cards().length, reads.length], [1, 1], 'the canonical answer is remembered again');
        // The copy still shown keeps its own lifecycle: a stale snapshot cannot move it backwards.
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'kept', state: 'expired_terminal' });
        forget();
        fx.add({ ...WAITING, quiz_id: 'kept' });
        assert.equal(fx.cards()[0].dataset.state, 'expired_terminal');
        // A question this tab never saw still arrives, once the canonical read confirms it is unanswered.
        fx.add({ ...WAITING, quiz_id: 'fresh', ts: ASKED[1] });
        assert.equal(fx.cards()[1].dataset.state, 'unknown');
        await turn();
        assert.deepEqual(fx.cards().map((card) => [card.dataset.quizId, card.dataset.state]), [['kept', 'expired_terminal'], ['fresh', 'open']]);
        assert.equal(Boolean(fx.cards()[1].querySelector('.chat-quiz-comment')), true);
        // An unavailable canonical read proves nothing: do not turn the stale open
        // snapshot into an answerable card. Its chip remains a recovery path.
        forget();
        unavailable = true;
        fx.decision.look();
        const replay = () => fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'unreadable' },
            { requestedAt: Date.now(), dispatchOrder: nextRevisionOrder() });
        replay();
        await turn();
        const unknown = fx.cards()[2];
        assert.equal(unknown.dataset.state, 'unknown');
        assert.ok(options(unknown).every(button => button.disabled));
        options(unknown)[0].click();
        assert.equal(fx.calls.length, 0, 'a fresh history response cannot authorize a forgotten form');
        chipOf(unknown).click();
        assert.equal(fx.opened.at(-1).quiz_id, 'unreadable');
        unavailable = false;
        canonical['t-1'].unreadable = 'open';
        replay();
        assert.equal(unknown.dataset.state, 'unknown', 'a second history read still cannot unlock it itself');
        const bubble = fx.column.children[2];
        fx.decision.releaseViews(bubble); bubble.remove();
        fx.add({ ...WAITING, quiz_id: 'unreadable' });
        await turn();
        assert.equal(fx.cards()[2].dataset.state, 'open', 'revisiting the history row can recover too');
        // An answer observed while the canonical read is in flight wins; so does a destroyed Main.
        unavailable = false;
        forget();
        fx.add({ ...WAITING, quiz_id: 'answered-meanwhile' });
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'answered-meanwhile', state: 'answered', answered_index: 1 });
        fx.add({ ...WAITING, quiz_id: 'torn-down' });
        fx.decision.destroy();
        await turn();
        assert.equal(fx.cards().length, 5, 'destroy never lets the pending safe copy become answerable');
        assert.equal(fx.cards()[3].dataset.state, 'answered');
        assert.equal(fx.cards()[4].dataset.state, 'unknown');
        assert.equal(fx.calls.length, 0, 'revalidation never answers anything');
    } finally { fx.restore(); }
}));

test('failed, missing and foreign canonical reads keep a safe Project recovery path after eviction', () => withTimers(async () => {
    for (const failure of ['network', '404', 'missing', 'wrong-project', 'wrong-task', 'wrong-quiz', 'unknown']) {
        let recovered = false;
        const detail = () => ({ task_id: 't-1', project_id: 'p1', owner_quiz: {
            stale: { quiz_id: 'stale', state: 'open', question: 'Canonical source', options: ['A', 'B'] },
        } });
        const fx = mainFixture({ fetchDetail: async () => {
            if (recovered) return detail();
            if (failure === 'network' || failure === '404') throw new Error(failure);
            const row = detail();
            if (failure === 'missing') row.owner_quiz = {};
            if (failure === 'wrong-project') row.project_id = 'p2';
            if (failure === 'wrong-task') row.task_id = 'other';
            if (failure === 'wrong-quiz') row.owner_quiz.stale.quiz_id = 'other';
            if (failure === 'unknown') row.owner_quiz.stale.state = 'unknown';
            return row;
        } });
        try {
            fx.add({ ...WAITING, quiz_id: 'stale' });
            fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'stale', state: 'answered', answered_index: 1 });
            mock.timers.tick(SETTLE_MS);
            assert.equal(fx.cards().length, 0);
            for (let i = 0; i < 2001; i += 1)
                fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
            fx.add({ ...WAITING, quiz_id: 'stale', question: 'Snapshot source' });
            await turn();
            const card = fx.cards()[0];
            assert.equal(text(card, 'chat-quiz-status-text'), 'Status unavailable', failure);
            const field = card.querySelector('.chat-quiz-comment');
            const send = card.querySelector('.chat-quiz-send');
            const close = card.querySelector('.chat-quiz-close');
            assert.ok(field?.disabled && send?.disabled && close?.disabled, failure);
            assert.ok(options(card).every(button => button.disabled));
            fx.add({ ...WAITING, quiz_id: 'stale' });
            await turn();
            fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'stale', state: 'open' });
            assert.equal(card.dataset.state, 'unknown', 'snapshots and non-answer live facts cannot unlock an unverified copy');
            chipOf(card).click();
            assert.equal(fx.opened.at(-1).quiz_id, 'stale');
            // An explicit retry of the owned pointer can recover the canonical Project form.
            recovered = true;
            fx.add({ ...WAITING, quiz_id: 'stale' });
            await turn();
            assert.equal(fx.cards()[0].dataset.state, 'open');
            assert.equal(text(fx.cards()[0], 'chat-quiz-question'), 'Canonical source');
        } finally { fx.decision.destroy(); fx.restore(); }
    }
}));

test('a Main card that settles asks the waiting pill to recount, and its lifecycle stays readable', () => withTimers(async () => {
    let recounts = 0;
    const fx = mainFixture({ onQuestionsChanged: () => { recounts += 1; } });
    try {
        fx.add({ ...WAITING });
        assert.deepEqual(fx.decision.observedQuestion('t-1', 'qz-1'), { state: 'open', question_delivery: undefined });
        const before = recounts;
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'open', owner_wait_state: 'resumed' });
        assert.equal(recounts, before, 'a change that keeps it answerable is no recount');
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 1 });
        assert.ok(recounts > before, 'settling is');
        assert.equal(fx.decision.observedQuestion('t-1', 'qz-1').state, 'answered');
        assert.equal(fx.decision.observedQuestion('t-1', 'other'), null);
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('only a receipt for the same delivery keeps a pending answer\'s copy out of Main', () => {
    const fx = mainFixture();
    const unknown = { ...ROW, quiz_state: 'answered', answered_index: 1,
        question_delivery: { kind: 'answer', state: 'owed', reason_code: 'late_answer_delivery_unknown' } };
    try {
        // A long-lived tab remembers the question's publication receipt from before the answer.
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'open',
            question_delivery: { kind: 'publication', state: 'delivered' } });
        fx.add(unknown);
        const [card] = fx.cards();
        assert.ok(card, 'the pending answer mounts at the first try');
        assert.equal(card.querySelector('.chat-quiz-dismiss')?.textContent, 'Remove from pending');
        fx.decision.destroy(); fx.restore();
        const other = mainFixture();
        try {
            other.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 1,
                question_delivery: { kind: 'answer', state: 'delivered' } });
            other.add(unknown);
            assert.equal(other.cards().length, 0, 'its own delivered receipt does keep it out');
        } finally { other.decision.destroy(); other.restore(); }
    } finally { fx.decision.destroy(); fx.restore(); }
});

// Main's waiting pill mounts a question beyond the loaded history from its own census rows: one the
// current census named is live at once; one kept from an older read (a gap, a failed read, a
// reconnect) is withheld until its own canonical read, so a stale "unanswered" never takes input.
test('a pointer from an older read mounts withheld until its canonical read; a current census row is live at once', async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: (...args) => new Promise(resolve => reads.push([args, resolve])) });
    try {
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'kept' }, { stale: true });
        const kept = fx.cards()[0];
        assert.equal(kept.dataset.state, 'unknown');
        assert.equal(text(kept, 'chat-quiz-status-text'), 'Status unavailable');
        assert.ok(options(kept).every(button => button.disabled));
        assert.equal(kept.querySelector('.chat-quiz-close')?.disabled ?? true, true, 'nor can it be closed');
        await turn();
        assert.equal(reads.length, 1, 'it reads its canonical question at once');
        reads[0][1]({ task_id: 't-1', project_id: 'p1', owner_quiz: {
            kept: { quiz_id: 'kept', state: 'open', question: 'Canonical source', options: ['A', 'B'] } } });
        await turn();
        const confirmed = fx.cards()[0];
        assert.equal(confirmed.dataset.state, 'open');
        assert.ok(options(confirmed).every(button => !button.disabled), 'the confirmed form takes answers');
        assert.equal(text(confirmed, 'chat-quiz-question'), 'Canonical source');
        // Memory that evicted something would make an unconfirmed pointer read too; a row of the
        // current census needs no read.
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'current', ts: ASKED[1] }, { canonical: true });
        const current = fx.cards().find(card => card.dataset.quizId === 'current');
        assert.equal(current.dataset.state, 'open');
        assert.ok(options(current).every(button => !button.disabled));
        await turn();
        assert.equal(reads.length, 1, 'no read for the current census row');
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'plain', ts: ASKED[1] });
        assert.equal(fx.cards().find(card => card.dataset.quizId === 'plain').dataset.state, 'unknown',
            'without either word, eviction alone still withholds');
        await turn();
        assert.equal(reads.length, 2);
    } finally { fx.decision.destroy(); fx.restore(); }
});

// Main's copies after the owner looked away (chat.js -> `look`: the window hidden or blurred, a socket break): nothing is
// read before a press, and the forms keep their words and focus. A press reads its own question first: one answered
// elsewhere (a phone) with no frame here shows that answer and sends nothing; one still open sends the press once. The
// chat instance's own wiring is covered in chat_reconnect_history.
const QUESTION = (quizId, state) => ({ quiz_id: quizId, state, ...(state === 'answered' ? { answered_index: 1 } : {}),
    question: 'Merge now?', options: ['Yes', 'No'] });
const DETAIL = (...blocks) => ({ task_id: 't-1', project_id: 'p1', owner_quiz: Object.fromEntries(blocks.map(block => [block.quiz_id, block])) });

test('after a look, a Main copy\'s press reads its question first: answered elsewhere sends nothing, open sends once', () => withTimers(async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    const detail = DETAIL(QUESTION('qz-1', 'answered'), QUESTION('qz-2', 'open'));
    try {
        fx.decision.appendQuestionPointer({ ...WAITING }, { canonical: true });
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'qz-2', ts: ASKED[1] }, { canonical: true });
        const [first, second] = fx.cards();
        const field = second.querySelector('.chat-quiz-comment');
        field.focus();
        field.value = 'Ship it';
        fx.decision.look();
        await turn();
        assert.deepEqual([reads.length, field.disabled, field.readOnly === true, field.value, document.activeElement === field],
            [0, false, false, 'Ship it', true], 'nothing is read before a press; the words and their focus stay');
        options(first)[0].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length, first.dataset.submission], [1, 0, 'sending'], 'the press waits for its read');
        reads[0](detail);
        await turn();
        assert.deepEqual([first.dataset.state, fx.calls.length, fx.toasts.map(toast => toast.text)], ['answered', 0, ['Already answered.']]);
        options(second)[0].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length], [2, 0]);
        reads[1](detail);
        await turn();
        assert.equal(fx.calls.length, 1, 'the open question takes the press once');
        const sent = JSON.parse(fx.calls[0].init.body);
        assert.deepEqual([sent.decision_id, sent.option_index, sent.comment], ['quiz:t-1:qz-2', 0, 'Ship it']);
        assert.equal(second.dataset.state, 'answered');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

// A card built or read open in the current look is trusted as it shows: no read before its press.
test('a copy the current look built or read open takes its press with no read', () => withTimers(async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    try {
        const observed = { canonical: true, requestedAt: Date.now() };
        fx.decision.appendQuestionPointer({ ...WAITING }, observed);
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'qz-2', ts: ASKED[1] }, observed);
        const [first, second] = fx.cards();
        options(first)[0].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length], [0, 1], 'built in this look: sent at once');
        fx.decision.look();
        second.querySelector('.chat-quiz-comment').value = 'Later';
        options(second)[1].click();
        await turn();
        reads[0](DETAIL(QUESTION('qz-2', 'open')));
        await turn();
        assert.deepEqual([reads.length, fx.calls.length], [1, 2]);
    } finally { fx.decision.destroy(); fx.restore(); }
}));

// A timed-out press does not send, even if its check later finds the question open. The late open can confirm a new press.
test('a stalled question read sends nothing; a late open only confirms the next explicit press', () => withTimers(async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    const open = DETAIL(QUESTION('qz-1', 'open'));
    try {
        fx.decision.appendQuestionPointer({ ...WAITING }, { canonical: true });
        const [card] = fx.cards();
        const field = card.querySelector('.chat-quiz-comment');
        field.value = 'Ship it';
        fx.decision.look();
        options(card)[1].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length, card.dataset.submission, field.readOnly], [1, 0, 'sending', true]);
        mock.timers.tick(15000);
        await turn();
        assert.deepEqual([fx.calls.length, card.dataset.state, card.dataset.submission, field.readOnly, field.value],
            [0, 'open', '', false, 'Ship it'], 'past its bound nothing is sent; the words stay editable');
        assert.match(text(card, 'chat-quiz-submission-note'), /^Not sent: the question could not be checked/);
        reads[0](open);
        await turn();
        assert.deepEqual([reads.length, fx.calls.length, field.readOnly, field.value], [1, 0, false, 'Ship it'],
            'its late open record sends nothing and the draft is still editable');
        options(card)[1].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length], [1, 1], 'a new explicit press sends once without another GET');
        const sent = JSON.parse(fx.calls[0].init.body);
        assert.deepEqual([sent.decision_id, sent.option_index, sent.comment], ['quiz:t-1:qz-1', 1, 'Ship it']);
        assert.equal(text(card, 'chat-quiz-submission-note'), '', 'its note goes with the send');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('a failed fresh question read sends nothing; its words stay and the next press reads again', () => withTimers(async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise((resolve, reject) => reads.push({ resolve, reject })) });
    try {
        fx.decision.appendQuestionPointer({ ...WAITING }, { canonical: true });
        const [card] = fx.cards();
        const field = card.querySelector('.chat-quiz-comment');
        field.value = 'Ship it';
        fx.decision.look();
        options(card)[1].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length, field.readOnly], [1, 0, true]);
        reads[0].reject(new Error('offline'));
        await turn();
        assert.deepEqual([reads.length, fx.calls.length, card.dataset.state, card.dataset.submission, field.readOnly, field.value],
            [1, 0, 'open', '', false, 'Ship it'], 'a failed read sends nothing and the words stay editable');
        assert.match(text(card, 'chat-quiz-submission-note'), /^Not sent: the question could not be checked/);
        options(card)[1].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length], [2, 0], 'without confirmation the new press must read first');
        reads[1].resolve(DETAIL(QUESTION('qz-1', 'open')));
        await turn();
        assert.equal(fx.calls.length, 1, 'a read that finds it open sends the press once');
        assert.deepEqual(JSON.parse(fx.calls[0].init.body).comment, 'Ship it');
        assert.equal(text(card, 'chat-quiz-submission-note'), '', 'its note goes with the send');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

// A socket break or a leave while its press's read waits (`look(true)`) confirms nothing: nothing is sent, whatever the
// read then finds, and the next press reads again. A mere glance away meanwhile (a hide or blur: `look()`) cancels nothing:
// the read began after the press, the host keeps the first answer, so an open question is sent once.
test('a press whose read outlives its socket sends nothing, the next press reads again; a glance away keeps it', () => withTimers(async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    const open = DETAIL(QUESTION('qz-1', 'open'));
    try {
        fx.decision.appendQuestionPointer({ ...WAITING }, { canonical: true });
        const [card] = fx.cards();
        fx.decision.look();
        options(card)[0].click();
        await turn();
        fx.decision.look(true);
        reads[0](open);
        await turn();
        assert.deepEqual([fx.calls.length, card.dataset.state, card.dataset.submission], [0, 'open', '']);
        options(card)[0].click();
        await turn();
        assert.equal(reads.length, 2, 'a lost check is not kept');
        fx.decision.look();
        reads[1](open);
        await turn();
        assert.equal(fx.calls.length, 1, 'a glance away during the check sends the press once');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

// Closing commits too: after a look it reads its question first. Unread or answered elsewhere, it closes nothing and says
// so; still open, the close is sent once.
test('a close after a look reads its question first: unread or answered elsewhere, nothing is sent', () => withTimers(async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise((resolve, reject) => reads.push({ resolve, reject })) });
    try {
        fx.decision.appendQuestionPointer({ ...WAITING }, { canonical: true });
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'qz-2', ts: ASKED[1] }, { canonical: true });
        const [first, second] = fx.cards();
        fx.decision.look();
        first.querySelector('.chat-quiz-close').click();
        await turn();
        reads[0].reject(new Error('offline'));
        await turn();
        assert.deepEqual([fx.calls.length, first.dataset.state, fx.toasts.at(-1)?.text],
            [0, 'open', 'Not closed: the question could not be checked. Try again.']);
        first.querySelector('.chat-quiz-close').click();
        await turn();
        reads[1].resolve(DETAIL(QUESTION('qz-1', 'answered')));
        await turn();
        assert.deepEqual([fx.calls.length, first.dataset.state, fx.toasts.at(-1)?.text], [0, 'answered', 'Already answered.']);
        second.querySelector('.chat-quiz-close').click();
        await turn();
        reads[2].resolve(DETAIL(QUESTION('qz-2', 'open')));
        await turn();
        assert.deepEqual([fx.calls.length, JSON.parse(fx.calls[0].init.body).action], [1, 'close']);
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('an answered pointer settles a pending safe copy for five seconds', () => withTimers(async () => {
    const pending = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => pending.push(resolve)) });
    try {
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
        fx.add({ ...WAITING, quiz_id: 'forgotten' });
        await turn();
        const unknown = fx.cards()[0];
        assert.equal(unknown.dataset.state, 'unknown');
        // This could be an already-removed answer whose observation was evicted. A positive
        // answered pointer shows its recorded result for the normal Main-only settlement.
        fx.add({ ...WAITING, quiz_id: 'forgotten', quiz_state: 'answered', answered_index: 1 });
        assert.equal(unknown.dataset.state, 'answered');
        assert.ok(options(unknown).every(button => button.disabled));
        pending[0]({ task_id: 't-1', project_id: 'p1', owner_quiz: {
            forgotten: { quiz_id: 'forgotten', state: 'answered', answered_index: 1,
                question: 'Canonical source', options: ['A', 'B'] },
        } });
        await turn();
        assert.equal(fx.column.children.length, 1, 'canonical answer cannot cut the live result short');
        mock.timers.tick(SETTLE_MS - 1);
        assert.equal(fx.column.children.length, 1);
        mock.timers.tick(1);
        assert.equal(fx.column.children.length, 0);
    } finally { fx.decision.destroy(); fx.restore(); }
}));

for (const newer of ['none', 'open census', 'census gap', 'closure', 'new socket']) test(`retry of a retained Main answer: ${newer}`, async () => {
    const key = 'ouro_quiz_reply_v1:["t-1","kept"]:attempt';
    const frozen = { request_id: 'original', decision_id: 'quiz:t-1:kept', option_index: 1, comment: 'Keep these words.' };
    const saved = new Map([[key, JSON.stringify({ v: 1, draft: frozen.comment, reason: '', attempt: frozen })]]);
    const pending = [];
    const fx = mainFixture({ storage: { getItem: k => saved.get(k), setItem: (k, v) => saved.set(k, v),
        removeItem: k => saved.delete(k) }, fetchDetail: () => new Promise(resolve => pending.push(resolve)) });
    const detail = { task_id: 't-1', project_id: 'p1', owner_quiz: {
        kept: { quiz_id: 'kept', state: 'open', question: WAITING.question, options: WAITING.options },
    } };
    try {
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'kept' }, { stale: true });
        const [card] = fx.cards();
        const retry = card.querySelector('.chat-quiz-retry');
        const check = card.querySelector('.chat-quiz-check');
        await turn();
        assert.equal(card.dataset.state, 'unknown');
        assert.ok(card.querySelector('.chat-quiz-comment')?.disabled && retry.disabled && check.disabled);
        retry.click();
        check.click();
        await turn();
        assert.equal(pending.length, 1, 'only the mounted copy validates; recovery cannot borrow the read');
        assert.deepEqual(fx.calls, []);
        pending[0](detail);
        await turn();
        assert.equal(fx.cards()[0].dataset.state, 'open');
        assert.deepEqual(fx.calls, [], 'confirmation does not resend');
        fx.cards()[0].querySelector('.chat-quiz-retry').click();
        await turn();
        assert.equal(pending.length, 2, 'explicit retry reads the same question first');
        const sync = (rows, complete) => fx.decision.syncCurrentQuestions(rows, complete, Date.now(), nextRevisionOrder());
        if (newer === 'new socket') {
            fx.decision.setConnected(false);
            fx.decision.look(true);
            fx.decision.setConnected(true);
        }
        if (['open census', 'new socket'].includes(newer)) sync([{ ...WAITING, quiz_id: 'kept' }], true);
        if (newer === 'census gap') sync([], false);
        if (newer === 'closure') fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'kept', state: 'closed' });
        assert.deepEqual(fx.calls, [], 'new evidence alone never sends the saved answer');
        pending[1](detail);
        await turn();
        assert.deepEqual(fx.calls.map(({ url, init }) => [url, init.method, init.body]),
            ['none', 'open census'].includes(newer) ? [['/api/decisions', 'POST', JSON.stringify(frozen)]] : []);
    } finally { fx.restore(); }
});

for (const state of ['open', 'expired_terminal', 'superseded']) test(`an exact press check outlives a live ${state} update`, async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    try {
        fx.add(WAITING);
        const [card] = fx.cards();
        fx.decision.look();
        options(card)[0].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length], [1, 0]);
        fx.decision.applyQuizStateFrame({}, { task_id: ROW.task_id, quiz_id: ROW.quiz_id, state, wait_for_answer: false });
        if (state === 'open') assert.match(text(card, 'chat-quiz-assumption'), /^The wait ended/);
        else assert.equal(card.dataset.state, state);
        reads[0](DETAIL({ ...QUESTION(ROW.quiz_id, 'open'), wait_for_answer: true }));
        await turn();
        assert.deepEqual(fx.calls.map(({ url, init }) => [url, init.method, JSON.parse(init.body).decision_id]),
            state === 'superseded' ? [] : [['/api/decisions', 'POST', 'quiz:t-1:qz-1']]);
        assert.equal(card.dataset.state, state === 'superseded' ? 'superseded' : 'answered');
    } finally { fx.restore(); }
});

test('an earlier exact press check keeps the newer census proof and lifecycle', async () => {
    const reads = [];
    let posts = 0;
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)),
        fetchImpl: async () => ++posts === 1 ? { ok: false, status: 422 }
            : { ok: true, status: 200, json: async () => ({ ok: true, state: 'answered', answered_index: 1 }) } });
    try {
        fx.add(WAITING);
        const [card] = fx.cards();
        fx.decision.look();
        options(card)[0].click();
        await turn();
        assert.deepEqual([reads.length, posts], [1, 0]);
        fx.decision.look();  // The press may finish; only the new census can prove the new look.
        fx.decision.syncCurrentQuestions([{ ...WAITING, owner_wait_state: 'resumed' }], true, Date.now(), nextRevisionOrder());
        reads[0](DETAIL({ ...QUESTION(ROW.quiz_id, 'open'), wait_for_answer: true }));
        await turn();
        assert.deepEqual([reads.length, posts], [1, 1]);
        assert.equal(text(card, 'chat-quiz-status-text'), 'Unanswered · task continued');
        options(card)[1].click();
        await turn();
        assert.deepEqual([reads.length, posts, card.dataset.state], [1, 2, 'answered'],
            'a new press after a definite refusal can still use the newer proof');
    } finally { fx.restore(); }
});

for (const intervening of ['named census', 'census gap', 'gap after omission', 'omission between gaps',
    'full coverage returns', 'partial coverage returns', 'ordinary first omission']) test(`omission while an obsolete detail is pending: ${intervening}`, async () => {
    const reads = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    const sync = (rows, complete = true) => fx.decision.syncCurrentQuestions(rows, complete, Date.now(), nextRevisionOrder());
    const open = DETAIL(QUESTION(ROW.quiz_id, 'open'));
    try {
        const coverageReturns = intervening.endsWith('coverage returns');
        const gapFirst = coverageReturns || intervening === 'omission between gaps';
        const firstOmission = intervening === 'ordinary first omission';
        const coverage = intervening === 'partial coverage returns'
            ? vouchedBy({ current_questions_complete: false, current_questions_gaps: [{ task_id: ROW.task_id, quiz_id: 'another' }] })
            : true;
        if (firstOmission) fx.decision.appendQuestionPointer(WAITING, { stale: true });
        else {
            fx.add(WAITING);
            sync([], !gapFirst);
            if (gapFirst) fx.decision.appendActivityQuestion(WAITING, Date.now(), nextRevisionOrder());
        }
        await turn();
        assert.equal(reads.length, 1, 'one exact detail is in flight');
        if (gapFirst || firstOmission) assert.ok(options(fx.cards()[0]).every(button => button.disabled));
        if (intervening === 'named census') sync([WAITING]);
        else if (coverageReturns || (!gapFirst && !firstOmission)) sync([], false);
        sync([], coverage);
        sync([], coverage);
        const lastIsGap = ['gap after omission', 'omission between gaps'].includes(intervening);
        const followUp = !lastIsGap && !firstOmission;
        if (lastIsGap) sync([], false);
        await turn();
        assert.equal(reads.length, 1, 'repeated omissions share the in-flight read');
        reads[0](open);
        await turn();
        const [card] = fx.cards();
        if (firstOmission) {
            // Known limitation without a prior gap: the initial detail can still re-enable a stale copy.
            assert.equal(card.dataset.state, 'open', 'characterize the separate first-omission case');
            assert.ok(!options(card)[0].disabled);
        } else if (intervening !== 'named census') {
            assert.equal(card.dataset.state, 'unknown');
            assert.ok(card.querySelector('.chat-quiz-comment').disabled && options(card).every(button => button.disabled),
                'the stale detail did not restore controls');
            options(card)[0].click();
        }
        assert.equal(fx.calls.length, 0);
        assert.equal(reads.length, followUp ? 2 : 1, 'only an omission still vouched for gets a fresh detail at settlement');
        if (!followUp) return;
        sync([], coverage);
        await turn();
        assert.equal(reads.length, 2, 'the fresh read serves subsequent omissions too');
        reads[1](open);
        await turn();
        assert.equal(fx.calls.length, 0, 'revalidation alone sends nothing');
        assert.equal(fx.cards()[0].dataset.state, 'open');
        assert.equal(reads.length, 2);
        options(fx.cards()[0])[0].click();
        await turn();
        assert.deepEqual(fx.calls.map(({ url, init }) => [url, init.method, JSON.parse(init.body).decision_id]),
            [['/api/decisions', 'POST', 'quiz:t-1:qz-1']]);
    } finally { fx.restore(); }
});

test('revalidation bypasses an already-started navigation detail read', () => withTimers(async () => {
    const pending = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => pending.push(resolve)) });
    const detail = (state) => ({ task_id: 't-1', project_id: 'p1', owner_quiz: {
        stale: { quiz_id: 'stale', state, answered_index: state === 'answered' ? 1 : null,
            question: 'Canonical source', options: ['A', 'B'] },
    } });
    try {
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
        const old = fx.decision.readQuestion('t-1', 'stale', 'p1');
        await turn();
        fx.add({ ...WAITING, quiz_id: 'stale' });
        await turn();
        assert.equal(pending.length, 2, 'a read already on the wire predates the revalidation');
        pending[0](detail('open'));
        await old;
        await turn();
        assert.equal(fx.cards().at(-1).dataset.state, 'unknown', 'the old open observation cannot authorize the copy');
        pending[1](detail('answered'));
        await turn();
        assert.ok(!fx.cards().some(card => card.dataset.quizId === 'stale'));
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('a copy mounted after a sibling started its validation never inherits that older read', () => withTimers(async () => {
    const pending = [];
    const fx = mainFixture({ fetchDetail: () => new Promise(resolve => pending.push(resolve)) });
    const detail = (states) => ({ task_id: 't-1', project_id: 'p1', owner_quiz: Object.fromEntries(Object.entries(states)
        .map(([quizId, state]) => [quizId, { quiz_id: quizId, state, question: 'Canonical source', options: ['A', 'B'],
            ...(state === 'answered' ? { answered_index: 1 } : {}) }])) });
    try {
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
        fx.add({ ...WAITING, quiz_id: 'sibling' });
        await turn();
        // Meanwhile 'late' is answered and this tab misses the frame; a stale open snapshot of it
        // arrives while the sibling's read, begun before that answer, is still on the wire.
        fx.add({ ...WAITING, quiz_id: 'late', ts: ASKED[1] });
        await turn();
        assert.equal(pending.length, 2, 'the newer copy validates with its own read');
        pending[0](detail({ sibling: 'open', late: 'open' }));
        await turn();
        const [sibling, late] = fx.cards();
        assert.deepEqual([sibling.dataset.state, late.dataset.state], ['open', 'unknown']);
        assert.ok(options(late).every(button => button.disabled) && late.querySelector('.chat-quiz-comment')?.disabled,
            'the older read cannot unlock the newer copy');
        pending[1](detail({ sibling: 'open', late: 'answered' }));
        await turn();
        assert.deepEqual(fx.cards().map(card => [card.dataset.quizId, card.dataset.state]), [['sibling', 'open']]);
        fx.add({ ...WAITING, quiz_id: 'late', ts: ASKED[1] });
        assert.deepEqual([fx.cards().length, pending.length], [1, 2], 'the canonical answer is remembered again');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('a canonical answer removes the copy in its own viewport transaction, never anchored on it', () => withTimers(async () => {
    const pending = [], anchors = [];
    let column = null, depth = 0;
    // chat.js withStableViewport: only the outermost write captures the anchor (the first node it
    // does not exclude) and restores it afterwards; a nested write joins that transaction.
    const viewport = (mutate, { excludeAnchorNode = null } = {}) => {
        if (depth > 0) return mutate();
        const anchor = column?.children.find(node => node !== excludeAnchorNode) || null;
        depth = 1;
        try { return mutate(); } finally { depth = 0; anchors.push(anchor); }
    };
    const fx = mainFixture({ onDomWrite: viewport, fetchDetail: () => new Promise(resolve => pending.push(resolve)),
        removeMessageNode: node => viewport(() => { node.remove(); return true; }, { excludeAnchorNode: node }) });
    column = fx.column;
    try {
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
        fx.add({ ...WAITING, quiz_id: 'gone' });
        fx.add({ ...WAITING, quiz_id: 'below', ts: ASKED[1] });
        await turn();
        const [gone, below] = fx.column.children;
        anchors.length = 0;
        pending[0]({ task_id: 't-1', project_id: 'p1', owner_quiz: {
            gone: { quiz_id: 'gone', state: 'answered', answered_index: 0, question: 'Canonical source', options: ['A', 'B'] } } });
        await turn();
        assert.deepEqual([fx.column.children, gone.parentNode], [[below], null]);
        assert.deepEqual(anchors, [below], 'the reader stays on the node below, not on the one that left');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

for (const [projection, state, expected] of [
    ['unknown', 'closed', [1, 0, 'closed']],
    ['unknown', 'open', [1, 1, 'answered']],
    ['open', 'open', [0, 1, 'answered']],
]) test(`remounted Project question trusts only a verified open (${projection}/${state})`, async (t) => {
    let now = Date.now();
    t.mock.method(Date, 'now', () => now);
    const reads = [];
    const fx = mainFixture({ fetchDetail: (taskId) => {
        reads.push(taskId);
        return { task_id: taskId, project_id: 'p1', owner_quiz: {
            'qz-1': { quiz_id: 'qz-1', state, ...(state === 'closed' ? { closed_reason: 'Closed on the phone.' } : {}) },
        } };
    }, fetchImpl: async () => ({ ok: state === 'open', status: state === 'open' ? 200 : 409,
        json: async () => state === 'open' ? { ok: true, state: 'answered', answered_index: 0 } : { state: 'closed' } }) });
    try {
        fx.decision.appendQuestionPointer(ROW, { requestedAt: now });
        const [old] = fx.column.children;
        // The same release hook chat.js calls for a pointer evicted with its history page.
        fx.decision.releaseViews(old); old.remove();
        fx.decision.look();  // hide / blur
        now += 1;
        fx.decision.look();  // show / focus
        fx.decision.appendQuestionPointer({ ...ROW, quiz_state: projection,
            ...(projection === 'unknown' ? { source_status: 'unavailable' } : {}) }, { requestedAt: ++now });
        const [card] = fx.cards();
        assert.notEqual(card.parentNode, old);
        assert.equal(card.dataset.state, 'open', 'the saved question stays readable on return');
        assert.deepEqual([reads.length, fx.calls.length], [0, 0], 'nothing is read or sent before the press');
        options(card)[0].click();
        await turn();
        assert.deepEqual([reads.length, fx.calls.length, card.dataset.state], expected);
        assert.ok(reads.every(taskId => taskId === ROW.task_id));
        assert.ok(fx.calls.every(({ url, init }) => url === '/api/decisions' && init.method === 'POST'));
    } finally { fx.restore(); }
});

test('history retirement cancels pending revalidation and an old response cannot change a replacement copy', () => withTimers(async () => {
    const pending = [], queued = [];
    let queueNext = false;
    const fx = mainFixture({ onDomWrite: mutate => {
        if (queueNext) { queueNext = false; queued.push(mutate); return; }
        return mutate();
    }, fetchDetail: () => new Promise(resolve => pending.push(resolve)) });
    const detail = state => ({ task_id: 't-1', project_id: 'p1', owner_quiz: {
        stale: { quiz_id: 'stale', state, question: 'Canonical source', options: ['A', 'B'] },
    } });
    try {
        for (let i = 0; i < 2001; i += 1)
            fx.decision.applyQuizStateFrame({}, { task_id: 'noise', quiz_id: `n-${i}`, state: 'open' });
        fx.add({ ...WAITING, quiz_id: 'stale', history_id: 'page-row' });
        await turn();
        const old = fx.column.children[0];
        // Exactly the existing chat.js releaseMessageNode seam used by history eviction.
        fx.decision.releaseViews(old); old.remove();
        fx.add({ ...WAITING, quiz_id: 'stale', history_id: 'page-row' });
        await turn();
        pending[0](detail('open'));
        await turn();
        assert.equal(fx.cards()[0].dataset.state, 'unknown', 'retired read cannot unlock the replacement');
        queueNext = true;
        pending[1](detail('open'));
        await turn();
        assert.equal(queued.length, 1);
        const replacement = fx.column.children[0];
        fx.decision.releaseViews(replacement); replacement.remove();
        for (const mutate of queued.splice(0)) mutate();
        assert.equal(fx.column.children.length, 0, 'even a queued DOM continuation respects retirement');
        fx.decision.destroy();
        fx.add({ ...WAITING, quiz_id: 'stale' });
        assert.equal(fx.column.children.length, 0);
    } finally { fx.restore(); }
}));

test('an unchanged row writes nothing and a narrower re-delivery never blanks the form', () => {
    let writes = 0;
    const fx = mainFixture({ onDomWrite: (mutate) => { writes += 1; return mutate(); } });
    try {
        fx.add({ ...WAITING, assumption: 'Yes meanwhile' });
        const painted = writes;
        fx.add({ ...WAITING, assumption: 'Yes meanwhile', ts: ASKED[0], history_id: 'later' });
        // The activity census re-delivers the waiting question without its display fields.
        fx.decision.buildQuestionPointer({ ...WAITING, question: '', options: [], option_details: [], stake: '',
            assumption: '', recommended_index: null, project_name: '' });
        assert.equal(writes, painted + 1, 'only the append attempt itself; the card is untouched');
        const [card] = fx.cards();
        assert.deepEqual([labels(card), text(card, 'chat-quiz-stake'), text(card.parentNode, 'chat-live-project-name')],
            [['Yes', 'No'], 'At stake: Release timing', 'Storage']);
        fx.decision.buildQuestionPointer({ ...WAITING, project_name: 'Storage v2' });
        assert.equal(text(card.parentNode, 'chat-live-project-name'), 'Storage v2', 'a renamed Project renames the chip in place');
    } finally { fx.restore(); }
});

test('an earlier question can share the current wait until its own end arrives', () => withTimers(() => {
    const fx = mainFixture();
    try {
        fx.add(WAITING);
        fx.add({ ...WAITING, quiz_id: 'q2', ts: ASKED[1] });
        fx.add({ ...WAITING, task_id: 'other' });
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'q2', ts: ASKED[1] }, 0);
        const [older, newer, foreign] = fx.cards();
        assert.equal(text(older, 'chat-quiz-status-text'), 'Waiting for your answer', 'a pre-arrival read cannot end a newer wait');
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'q2', ts: ASKED[1] });
        assert.equal(text(older, 'chat-quiz-status-text'), 'Waiting for your answer');
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'open', wait_for_answer: false });
        assert.deepEqual([older, newer, foreign].map((card) => text(card, 'chat-quiz-status-text')), [
            'Unanswered · task continued', 'Waiting for your answer', 'Waiting for your answer']);
        assert.match(text(older, 'chat-quiz-assumption'), /^The wait ended without an answer/);
        assert.deepEqual([older.dataset.state, Boolean(older.querySelector('.chat-quiz-comment'))], ['open', true]);
        // Neither a missing stamp nor a sub-millisecond tie is an order.
        fx.add({ ...WAITING, quiz_id: 'q3', ts: '' });
        fx.add({ ...WAITING, quiz_id: 'q4', ts: '2026-09-18T22:00:07.000100+00:00' });
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'q5', ts: '2026-09-18T22:00:07.000900+00:00' });
        assert.deepEqual(fx.cards().slice(3, 5).map((card) => text(card, 'chat-quiz-status-text')),
            ['Waiting for your answer', 'Waiting for your answer']);
        fx.add(WAITING);
        assert.equal(text(older, 'chat-quiz-status-text'), 'Unanswered · task continued',
            'stale history cannot restore the closed wait');
        mock.timers.tick(SETTLE_MS * 2);
        assert.equal(fx.removed.length, 0, 'an unanswered question is never removed');
    } finally { fx.restore(); }
}));

test('focus stays with the owner: inside the settled copy, then on to the next question or the composer', () => withTimers(async () => {
    let composer = 0;
    const fx = mainFixture({ focusAfterRemoval: () => { composer += 1; } });
    try {
        fx.add(WAITING);
        fx.add({ ...WAITING, quiz_id: 'q2', ts: ASKED[1] });
        const [first, second] = fx.cards();
        const pressed = options(first)[0];
        pressed.focus();
        pressed.click();
        await turn();
        // The pressed option is now a disabled record: focus stays in this copy.
        assert.equal(globalThis.document.activeElement, first.querySelector('.chat-quiz-question'));
        mock.timers.tick(SETTLE_MS);
        assert.equal(globalThis.document.activeElement, second.querySelector('.chat-quiz-question'));
        // The last copy hands a keyboard owner's focus to the composer...
        options(second)[1].focus();
        options(second)[1].click();
        await turn();
        mock.timers.tick(SETTLE_MS);
        assert.equal(composer, 1);
        // ...and leaves focus alone when it was elsewhere, or when a pointer put it there.
        fx.add({ ...WAITING, quiz_id: 'q3' });
        fx.add({ ...WAITING, quiz_id: 'q4' });
        const [, fourth] = fx.cards();
        const elsewhere = new NodeStub();
        elsewhere.focus();
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'q3', state: 'answered', answered_index: 0 });
        mock.timers.tick(SETTLE_MS);
        assert.equal(globalThis.document.activeElement, elsewhere);
        const tapped = options(fourth)[0];
        globalThis.document.pointerModality = true;
        tapped.focus();
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'q4', state: 'superseded' });
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'q4', state: 'answered', answered_index: 0 });
        mock.timers.tick(SETTLE_MS);
        assert.deepEqual([composer, fx.column.children.length], [1, 0], 'a tap never summons the keyboard');
    } finally { fx.restore(); }
}));

test('a replaced question stays as a read-only record; a native Main quiz is never removed', () => withTimers(async () => {
    const fx = mainFixture();
    try {
        fx.add({ ...WAITING, quiz_id: 'replaced' });
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'replaced', state: 'superseded' });
        const native = fx.decision.buildQuizCard({ type: 'quiz', role: 'assistant', quiz_id: 'native', task_id: 't-main',
            question: 'Main question?', options: [{ label: 'A' }, { label: 'B' }], assumption: 'A', state: 'open', ts: ASKED[0] });
        fx.column.append(native);
        const nativeCard = native.querySelector('.chat-quiz-card');
        assert.equal(native.querySelector('.chat-quiz-project'), null, 'a native Main question names no Project');
        options(nativeCard)[0].click();
        await turn();
        mock.timers.tick(SETTLE_MS * 2);
        const [replaced] = fx.cards();
        assert.deepEqual([replaced.dataset.state, text(replaced, 'chat-quiz-status-text'), options(replaced)[0].disabled],
            ['superseded', 'Replaced by a newer question', true]);
        assert.deepEqual([nativeCard.dataset.state, fx.column.children.length, fx.removed.length], ['answered', 2, 0]);
    } finally { fx.restore(); }
}));

test('released and destroyed copies take their countdown and rendered markdown with them', () => withTimers(async () => {
    const released = [];
    const fx = mainFixture({ renderMarkdown: (value) => `<p>${value}</p>`, enhanceMarkdown: (node) => () => released.push(node) });
    try {
        fx.add(WAITING);
        fx.add({ ...WAITING, quiz_id: 'q2' });
        const [first, second] = fx.cards();
        assert.equal(first.querySelector('.chat-quiz-question').innerHTML, '<p>Merge **now**?</p>');
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'qz-1', state: 'answered', answered_index: 0 });
        // History eviction releases the node mid-countdown through the ordinary lifecycle.
        fx.decision.releaseViews(first.parentNode);
        assert.deepEqual(released, [first]);
        mock.timers.tick(SETTLE_MS);
        assert.equal(fx.removed.length, 0, 'a released copy has no countdown left');
        fx.decision.applyQuizStateFrame({}, { task_id: 't-1', quiz_id: 'q2', state: 'answered', answered_index: 0 });
        fx.decision.destroy();
        mock.timers.tick(SETTLE_MS);
        assert.deepEqual([fx.removed.length, released], [0, [first, second]]);
    } finally { fx.restore(); }
}));

test('a Project room never mirrors its own questions', () => {
    const fx = fixture({ insertMessageNode: () => { throw new Error('no Main copy in a Project room'); } });
    try {
        assert.equal(fx.decision.appendQuestionPointer(WAITING), false);
        assert.equal(fx.decision.appendActivityQuestion(WAITING), false);
    } finally { fx.restore(); }
});

// Retained census regressions from question_rows: layout changed, ordering did not.
test('a census without positive wait evidence leaves earlier waits untouched', () => {
    const fx = mainFixture();
    try {
        fx.add(WAITING);
        fx.add({ ...WAITING, quiz_id: 'new', ts: ASKED[1] });
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'new', ts: ASKED[1], owner_wait_state: undefined });
        assert.deepEqual(fx.cards().map(card => text(card, 'chat-quiz-status-text')),
            ['Waiting for your answer', 'Waiting for your answer']);
    } finally { fx.decision.destroy(); fx.restore(); }
});

test('a census naming an older resumed wait cannot end the newer wait', () => {
    const fx = mainFixture();
    try {
        fx.add(WAITING);
        fx.add({ ...WAITING, quiz_id: 'new', ts: ASKED[1] });
        fx.decision.appendActivityQuestion({ ...WAITING, owner_wait_state: 'resumed' }, Date.now() + 1000);
        const newer = fx.cards()[1];
        assert.equal(text(newer, 'chat-quiz-status-text'), 'Waiting for your answer');
        assert.ok(options(newer).every(button => !button.disabled));
    } finally { fx.decision.destroy(); fx.restore(); }
});

test('an optional canonical ask inherits no resumed fact from another quiz wait', async () => {
    const fx = mainFixture({ fetchDetail: async () => ({ task_id: 't-1', project_id: 'p1',
        owner_quiz: { opt: { quiz_id: 'opt', state: 'open', question: 'Format?', options: ['A', 'B'], assumption: 'A' } },
        owner_wait: { quiz_id: 'new', state: 'waiting' } }) });
    try {
        const detail = await fx.decision.readQuestion('t-1', 'opt', 'p1');
        assert.equal(detail.owner_wait_state, undefined);
        const card = fx.decision.buildQuizCard(detail);
        assert.equal(text(card, 'chat-quiz-status-text'), 'Unanswered');
        assert.ok(options(card).every(button => !button.disabled));
    } finally { fx.decision.destroy(); fx.restore(); }
});

test('a Main copy never carries the answer row\'s address, even when a row names it', () => withTimers(async () => {
    const fx = mainFixture();
    try {
        const ask = { ...WAITING, ts: '2024-04-09T10:05:00+00:00', project_name: 'Seed table',
            question: 'Which colors should the table legend use?', options: ['Blue and gold', 'Gray and green'],
            option_details: ['Warm accents', 'Muted colors'], stake: 'Table readability' };
        fx.add(ask);
        const [card] = fx.cards();
        // A history row of the same question, answered, naming its answer row (DESIGN "Replies").
        fx.decision.buildQuizCard({ msg_type: 'quiz', role: 'assistant', task_id: 't-1', text: ask.question, ts: ask.ts,
            quiz: { quiz_id: 'qz-1', question: ask.question, options: ask.options, stake: ask.stake, assumption: '',
                state: 'answered', answered_index: 1, comment: 'Use clear labels', answer_row_address: 'row:23@2024-04-09T10:14:00+00:00#0123456789ab' } });
        assert.equal(card.dataset.state, 'answered');
        assert.ok(options(card)[1].classList.contains('chosen') && options(card).every((button) => button.disabled),
            'the copy keeps its recorded choice disabled: no Reply lands here');
        assert.ok([...options(card), card.querySelector('.chat-quiz-answer')].every((node) => !node?.dataset.rowAddress));
    } finally { fx.decision.destroy(); fx.restore(); }
}));

// The room's reading owner as chat_decision.js sees it (chat_reading_position.js): whether the feed rests, what of
// it shows, and the tasks that wait for its rest. A task answering false waits for the rest after.
function readingOwner() {
    const tasks = [];
    const owner = { resting: true, shown: new Set(), unseen: (node) => !owner.shown.has(node),
        whenResting(task) {
            tasks.push(task);
            return () => { const i = tasks.indexOf(task); if (i >= 0) tasks.splice(i, 1); };
        },
        rest() { owner.resting = true; for (const task of tasks.splice(0)) if (task() === false) tasks.push(task); } };
    return { owner, tasks };
}

test('five seconds are a floor: a settled copy stays while it shows or the feed moves, and goes unseen at rest', () => withTimers(async () => {
    const { owner, tasks } = readingOwner();
    const fx = mainFixture({ reading: () => owner });
    try {
        fx.add(WAITING);
        const [card] = fx.cards();
        owner.shown.add(card.parentNode);  // the copy's bubble is on screen
        options(card)[0].click();
        await turn();
        assert.deepEqual([card.dataset.state, card.querySelector('.chat-quiz-comment-box')], ['answered', null],
            'at rest the field goes with the answer');
        mock.timers.tick(SETTLE_MS);
        assert.deepEqual([fx.column.children.length, tasks.length], [1, 1], 'after the interval it waits for the rest');
        owner.rest();
        assert.deepEqual([fx.column.children.length, tasks.length], [1, 1], 'shown, it stays and looks again at the next rest');
        owner.shown.clear();  // read past it
        owner.resting = false;
        assert.deepEqual([fx.column.children.length, tasks.length], [1, 1], 'a moving feed changes nothing');
        owner.rest();
        assert.deepEqual([fx.column.children.length, fx.removed.length, tasks.length], [0, 1, 0],
            'unseen at rest, only the Main copy goes, through the one removal seam');
    } finally { fx.restore(); }
}));

test('confirmed under a gesture, the record takes the answer field\'s box at once; shown at rest the box closes to it', () => withTimers(async () => {
    const { owner, tasks } = readingOwner();
    const fx = mainFixture({ reading: () => owner });
    try {
        fx.add(WAITING);
        const [card] = fx.cards();
        const field = card.querySelector('.chat-quiz-comment');
        field.value = 'Proceed with the current draft.';
        field.listeners.get('input')();
        field.focus();
        options(card)[0].click();
        const note = card.querySelector('.chat-quiz-sending-announcement');
        assert.equal(note.textContent, 'Your choice is being sent. Waiting for confirmation.');
        assert.equal(note.getAttribute('role'), 'status');
        assert.equal(card.querySelector('.chat-quiz-feedback').hidden, true, 'sending alone adds no feedback row');
        // As laid out: the field from 300 to 414 in the feed, its notes, then the waiting line ending at 470.
        const feed = laidOutFeed();
        layOut(card.querySelector('.chat-quiz-comment-box'), 300, 414, feed);
        layOut(card.querySelector('.chat-quiz-wait'), 422, 470, feed);
        owner.resting = false;  // a finger on the page, or the feed still flies after it
        await turn();
        // The state is written at once: the status, the recorded choice, nothing left to press, type or send again.
        assert.deepEqual([card.dataset.state, text(card, 'chat-quiz-status-text'), card.dataset.submission],
            ['answered', 'You answered', '']);
        assert.ok(options(card)[0].classList.contains('chosen') && options(card).every((button) => button.disabled));
        assert.deepEqual([card.querySelector('.chat-quiz-comment-box'), card.querySelector('.chat-quiz-comment'),
            card.querySelector('.chat-quiz-wait')], [null, null, null], 'no submitted draft stays for a keyboard or a reader');
        assert.equal(document.activeElement, card.querySelector('.chat-quiz-question'));
        // The record stands in the box they leave, the whole run's extent, while it shows: nothing after it moves.
        const slot = card.querySelector('.chat-settle-slot');
        assert.equal(slot.style.props.get('--settle-slot-block'), '170px');
        assert.deepEqual(slot.children.map((node) => node.className), ['chat-quiz-feedback', 'chat-quiz-answer']);
        assert.equal(text(card, 'chat-quiz-answer'), "Owner's answer: Proceed with the current draft.");
        assert.deepEqual([note.textContent, card.querySelector('.chat-quiz-feedback').hidden], ['', true],
            'confirmation clears Sending at once');
        options(card)[0].click();
        assert.equal(fx.calls.length, 1, 'the settled choice cannot send again');
        assert.equal(tasks.length, 1);
        // Shown at rest, the box closes to the record's own run; once that motion is over it opens.
        layOut(slot, 300, 470, feed);
        layOut(card.querySelector('.chat-quiz-answer'), 300, 324, feed);
        owner.shown.add(slot);
        owner.rest();
        assert.deepEqual([slot.isConnected, slot.dataset.motion, slot.style.props.get('--settle-slot-block'), tasks.length],
            [true, 'shut', '24px', 0], 'shown, it closes to the record at rest');
        await turn();
        assert.deepEqual([slot.isConnected, card.querySelector('.chat-settle-slot')], [false, null], 'its motion over, it opens');
        assert.ok(card.children.includes(card.querySelector('.chat-quiz-answer')), 'its record back in the card\'s own flow');
        assert.equal(card.querySelector('.chat-quiz-feedback').hidden, true, 'opening the slot does not reveal stale feedback');
        mock.timers.tick(SETTLE_MS);
        owner.rest();
        assert.equal(fx.column.children.length, 0, 'the copy itself then follows the ordinary retirement');
    } finally { fx.restore(); }
}));

test('a replay copy proven answered by its first read leaves at once; one that stood unproven shows its outcome first', () => withTimers(async () => {
    const reads = [];
    const { owner, tasks } = readingOwner();
    const fx = mainFixture({ reading: () => owner, fetchDetail: () => new Promise((resolve) => reads.push(resolve)) });
    const answered = (quizId) => ({ task_id: 't-1', project_id: 'p1', owner_quiz: { [quizId]: { quiz_id: quizId, state: 'answered',
        answered_index: 1, question: 'Merge **now**?', options: ['Yes', 'No'] } } });
    try {
        // An older history read's row: withheld until its read, which finds it answered. It was never offered.
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'replayed' }, { stale: true });
        await turn();
        reads.shift()(answered('replayed'));
        await turn();
        assert.deepEqual([fx.column.children.length, fx.removed.length, tasks.length], [0, 1, 0]);
        // One whose read failed stood as `Status unavailable`; its outcome, once read, keeps the interval and the rest rule.
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'kept' }, { stale: true });
        const [kept] = fx.cards();
        owner.shown.add(kept.parentNode);
        await turn();
        reads.shift()(null);
        await turn();
        assert.equal(text(kept, 'chat-quiz-status-text'), 'Status unavailable');
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'kept' }, { stale: true });  // a later pointer reads again
        await turn();
        reads.shift()(answered('kept'));
        await turn();
        const [shown] = fx.cards();
        assert.deepEqual([shown.dataset.state, text(shown, 'chat-quiz-status-text')], ['answered', 'You answered'],
            'what stays in view says what is known, never a stale "Status unavailable"');
        assert.ok(options(shown)[1].classList.contains('chosen'));
        mock.timers.tick(SETTLE_MS - 1);
        assert.equal(tasks.length, 0);
        owner.shown.clear();
        owner.rest();
        assert.equal(fx.column.children.length, 1, 'still held even when unseen at rest');
        mock.timers.tick(1);
        assert.equal(tasks.length, 1, 'now it may retire when unseen at rest');
        owner.shown.add(shown.parentNode);
        owner.rest();
        assert.equal(fx.column.children.length, 1, 'in view, it stays');
        owner.shown.clear();
        owner.rest();
        assert.deepEqual([fx.column.children.length, fx.removed.length], [0, 2]);
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('a late full answer does not detach the old incomplete card during the gesture', () => withTimers(async () => {
    const reads = [];
    const { owner } = readingOwner();
    const fx = mainFixture({ reading: () => owner, fetchDetail: () => new Promise(resolve => reads.push(resolve)) });
    try {
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'partial', question: '', options: [] }, { stale: true });
        const [old] = fx.cards(), bubble = old.parentNode;
        await turn();
        reads.shift()(null);  // it stands unproven, as `Status unavailable`
        await turn();
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'partial', question: '', options: [] }, { stale: true });
        owner.resting = false;
        await turn();
        reads.shift()({ task_id: 't-1', project_id: 'p1', owner_quiz: { partial: { quiz_id: 'partial', state: 'answered',
            answered_index: 1, question: 'Complete question', options: ['Yes', 'No'], comment: 'One reason.' } } });
        await turn();
        assert.equal(fx.cards()[0], old, 'the old target stays mounted');
        assert.equal(text(old, 'chat-quiz-status-text'), 'You answered');
        assert.equal(old.querySelector('.chat-quiz-comment'), null);
        owner.rest();
        const [settled] = fx.cards();
        assert.notEqual(settled, old);
        assert.equal(settled.parentNode, bubble, 'preserve the anchored message itself');
        assert.equal(text(settled, 'chat-quiz-question'), 'Complete question');
        assert.ok(options(settled)[1].classList.contains('chosen') && options(settled).every(button => button.disabled));
        assert.equal(text(settled, 'chat-quiz-answer'), "Owner's answer: One reason.");
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('a copy mounted during a socket break was never offered: its answered read removes it unseen, never from under the reader', () => withTimers(async () => {
    const reads = [];
    const { owner, tasks } = readingOwner();
    const fx = mainFixture({ reading: () => owner, fetchDetail: () => new Promise((resolve) => reads.push(resolve)) });
    const answered = (quizId) => ({ task_id: 't-1', project_id: 'p1', owner_quiz: { [quizId]: { quiz_id: quizId, state: 'answered',
        answered_index: 1, question: 'Merge **now**?', options: ['Yes', 'No'] } } });
    // The order of a stale reconnect: a state read answered during the break names an old wait, the reopen's complete
    // census no longer names it, and its own canonical read says answered.
    const reopen = async (quizId) => {
        fx.decision.setConnected(true);
        fx.decision.syncCurrentQuestions([], true);
        await turn();
        reads.shift()(answered(quizId));
        await turn();
    };
    try {
        // Negative: nobody had this copy, nor saw it stand unproven. Main reopens without it, at once.
        fx.decision.setConnected(false);
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'stale' });
        const [stale] = fx.cards();
        assert.ok(options(stale).every((button) => button.disabled), 'a form arriving in the break takes no answer');
        await reopen('stale');
        assert.deepEqual([fx.column.children.length, fx.removed.length, tasks.length], [0, 1, 0],
            'the old copy is not resurrected as a record');
        // The same, when the close voided a withheld copy's read and the census of the close went over it.
        fx.decision.appendQuestionPointer({ ...WAITING, quiz_id: 'voided' }, { stale: true });
        await turn();
        assert.equal(reads.length, 1);
        fx.decision.setConnected(false);
        reads.shift()(answered('voided'));  // void: begun before the close
        await turn();
        assert.equal(fx.cards().length, 1);
        await reopen('voided');
        assert.deepEqual([fx.column.children.length, fx.removed.length, tasks.length], [0, 2, 0]);
        // Positive: the reader is looking at the break's explicit `Status unavailable`; the outcome replaces it in place
        // and the copy keeps the interval and the rest rule.
        fx.decision.setConnected(false);
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'seen' });
        const [seen] = fx.cards();
        owner.shown.add(seen.parentNode);
        assert.equal(text(seen, 'chat-quiz-status-text'), 'Status unavailable');
        await reopen('seen');
        assert.deepEqual([fx.cards()[0], seen.dataset.state, text(seen, 'chat-quiz-status-text')], [seen, 'answered', 'You answered']);
        assert.ok(options(seen)[1].classList.contains('chosen'));
        mock.timers.tick(SETTLE_MS);
        owner.rest();
        assert.equal(fx.column.children.length, 1, 'in view, it stays');
        owner.shown.clear();
        owner.rest();
        assert.deepEqual([fx.column.children.length, fx.removed.length], [0, 3]);
        // Positive: a live form the owner had before the break is a record after it, wherever the reader is.
        fx.add({ ...WAITING, quiz_id: 'live' });
        fx.decision.setConnected(false);
        await reopen('live');
        const [live] = fx.cards();
        assert.deepEqual([live.dataset.state, text(live, 'chat-quiz-status-text')], ['answered', 'You answered']);
        assert.equal(fx.removed.length, 3, 'an offered copy keeps its interval');
    } finally { fx.decision.destroy(); fx.restore(); }
}));

test('a census copy offers its Project row\'s Reply from the first show without a read; a copy without it waits for its row', () => {
    const stamped = [];
    const stampReply = (bubble, row) => {
        stamped.push(row.row_address); bubble.dataset.rowAddress = row.row_address; bubble.classList.add('has-reply');
    };
    const fx = mainFixture({ stampReply });
    const own = 'row:23@2026-09-18T22:00:00+00:00#aaaaaaaaaaaa';
    try {
        // A waiting work's `required_question` names the card's row in its Project: Reply is there on first show.
        fx.decision.appendActivityQuestion({ ...WAITING, row_address: own });
        const [card] = fx.cards();
        assert.deepEqual([stamped, card.parentNode.dataset.rowAddress, fx.calls.length], [[own], own, 0]);
        // The next census and the history row name the same row; another row never replaces it.
        fx.decision.syncCurrentQuestions([{ ...WAITING, row_address: own }], true);
        fx.add({ ...WAITING, row_address: 'row:23@2026-09-18T22:00:00+00:00#bbbbbbbbbbbb' });
        assert.deepEqual([stamped, card.parentNode.dataset.rowAddress], [[own], own]);
        // A copy whose census found no publication stays without Reply until a source names its row; its draft stays.
        fx.decision.appendActivityQuestion({ ...WAITING, quiz_id: 'qz-legacy', ts: ASKED[1] });
        const legacy = fx.cards()[1];
        const field = legacy.querySelector('.chat-quiz-comment');
        field.value = 'half-typed';
        assert.deepEqual([stamped.length, legacy.parentNode.classList.contains('has-reply')], [1, false]);
        fx.add({ ...WAITING, quiz_id: 'qz-legacy', ts: ASKED[1], row_address: 'row:23@2026-09-18T22:00:07+00:00#cccccccccccc' });
        assert.deepEqual([stamped.length, legacy.parentNode.dataset.rowAddress, legacy.querySelector('.chat-quiz-comment') === field,
            field.value, fx.calls.length], [2, 'row:23@2026-09-18T22:00:07+00:00#cccccccccccc', true, 'half-typed', 0]);
    } finally { fx.restore(); }
});

test('a census copy that names no row takes its card\'s row from one detail read on opening; the copy stays as it is', async () => {
    const stamped = [];
    const stampReply = (bubble, row) => {
        stamped.push(row.row_address); bubble.dataset.rowAddress = row.row_address; bubble.classList.add('has-reply');
    };
    const own = 'row:23@2026-09-18T22:00:00+00:00#aaaaaaaaaaaa';  // a card published before cards were named
    let reads = 0;
    const fx = mainFixture({ stampReply, fetchDetail: async () => {
        reads += 1;
        return { task_id: 't-1', owner_quiz: { 'qz-1': { quiz_id: 'qz-1', state: 'open', question: 'Merge **now**?',
            options: ['Yes', 'No'], wait_for_answer: true, asked_at: ASKED[0] } },
        owner_wait: { quiz_id: 'qz-1', state: 'waiting' },
        question_rooms: { 'qz-1': { state: 'known', project_id: 'p1', chat_id: 23, row_address: own } } };
    } });
    try {
        fx.decision.appendActivityQuestion({ ...WAITING });
        const [card] = fx.cards();
        const field = card.querySelector('.chat-quiz-comment');
        field.value = 'half-typed';
        assert.deepEqual([reads, stamped], [0, []], 'mounting reads nothing');
        await fx.decision.addressQuestion('t-1', 'qz-1');
        assert.deepEqual([reads, stamped, card.parentNode.dataset.rowAddress], [1, [own], own]);
        assert.deepEqual([fx.cards()[0] === card, card.querySelector('.chat-quiz-comment') === field, field.value],
            [true, true, 'half-typed']);
        assert.equal(fx.decision.addressQuestion('t-1', 'qz-1'), null);
        assert.equal(reads, 1, 'a copy with its row is not read again');
    } finally { fx.restore(); }
});

test('the row menu\'s first gesture on a census copy that names no row takes the one detail read; Reply only for a row it names', async () => {
    const stamped = [];
    const stampReply = (bubble, row) => {
        stamped.push(row.row_address); bubble.dataset.rowAddress = row.row_address; bubble.classList.add('has-reply');
    };
    const own = 'row:1@2026-09-18T22:00:00+00:00#aaaaaaaaaaaa';  // published in Main before cards were named
    let reads = 0;
    let named = '';
    const fx = mainFixture({ stampReply, fetchDetail: async () => {
        reads += 1;
        return { task_id: 't-1', owner_quiz: { 'qz-1': { quiz_id: 'qz-1', state: 'open', question: 'Merge **now**?',
            options: ['Yes', 'No'], wait_for_answer: true, asked_at: ASKED[0] } },
        owner_wait: { quiz_id: 'qz-1', state: 'waiting' },
        question_rooms: { 'qz-1': { state: 'known', project_id: 'p1', chat_id: 23, ...(named ? { row_address: named } : {}) } } };
    } });
    try {
        fx.decision.appendActivityQuestion({ ...WAITING });
        const [card] = fx.cards();
        const bubble = card.parentNode;
        const field = card.querySelector('.chat-quiz-comment');
        field.value = 'half-typed';
        assert.equal(reads, 0, 'mounting reads nothing');
        assert.equal(await fx.decision.addressRow(bubble), true, 'the bubble still holds this question');
        assert.deepEqual([reads, stamped, bubble.dataset.rowAddress], [1, [], undefined],
            'a detail that cannot place the card names none: no guessed row');
        named = own;
        assert.equal(await fx.decision.addressRow(bubble), true);
        assert.deepEqual([reads, stamped, bubble.dataset.rowAddress], [2, [own], own]);
        assert.deepEqual([fx.cards()[0] === card, card.querySelector('.chat-quiz-comment') === field, field.value,
            card.dataset.state], [true, true, 'half-typed', 'open'], 'the read is a read: the form and its draft stay');
        assert.equal(fx.decision.addressRow(bubble), null, 'a row that names itself: nothing to read, the menu opens at once');
        assert.equal(fx.decision.addressRow(new NodeStub()), null, 'any other row reads nothing');
        assert.equal(reads, 2);
    } finally { fx.restore(); }
});

test('a copy without its question\'s text offers no Reply until one detail read draws the question in it', async () => {
    const own = 'row:23@2026-09-18T22:00:00+00:00#aaaaaaaaaaaa';
    const stampReply = (bubble, row) => { bubble.dataset.rowAddress = row.row_address; bubble.classList.add('has-reply'); };
    const detail = (quizId, row_address) => ({ task_id: 't-1', owner_quiz: { [quizId]: { quiz_id: quizId, state: 'open',
        question: 'Tea or coffee?', options: ['Tea', 'Coffee'], wait_for_answer: true, asked_at: ASKED[0] } },
    owner_wait: { quiz_id: quizId, state: 'waiting' },
    question_rooms: { [quizId]: { state: 'known', project_id: 'p1', chat_id: 23, ...(row_address ? { row_address } : {}) } } });
    const { owner } = readingOwner();
    let answer = null, reads = 0;
    const fx = mainFixture({ stampReply, reading: () => owner, fetchDetail: async () => { reads += 1; return answer; } });
    const bare = (quizId, extra = {}) => ({ ...WAITING, quiz_id: quizId, question: undefined, options: undefined,
        option_details: undefined, ...extra });
    try {
        // An older copy: neither text nor row. A modern partial one names its row (the real frame stamps it at once,
        // chat_media.bubbleFrame) and still has nothing to quote: no Reply, whichever way the bubble was named.
        fx.add(bare('legacy'));
        fx.add(bare('partial', { row_address: own }));
        const [legacy, partial] = fx.cards().map((card) => card.parentNode);
        assert.deepEqual([legacy.dataset.rowAddress, partial.dataset.rowAddress, reads], [undefined, own, 0]);
        assert.deepEqual([legacy, partial].map((bubble) => bubble.classList.contains('has-reply')), [false, false]);
        const shows = (bubble) => [text(bubble, 'chat-quiz-question'), bubble.dataset.rowAddress];

        answer = detail('legacy', own);
        assert.equal(await fx.decision.addressRow(legacy), true, 'the same bubble holds the question');
        assert.deepEqual(shows(legacy), ['Tea or coffee?', own], 'the first read draws the question and names its row');
        assert.equal(fx.decision.addressRow(legacy), null);

        // Under a finger the form is not replaced: the read answers only once the question stands.
        answer = detail('partial');  // the row the copy already knows
        owner.resting = false;
        let held = null;
        const reading = fx.decision.addressRow(partial).then((same) => { held = same; });
        await turn();
        assert.deepEqual([held, shows(partial)], [null, ['Open the original question for its text.', own]]);
        owner.rest();
        await reading;
        assert.deepEqual([held, shows(partial), reads], [true, ['Tea or coffee?', own], 2]);
        assert.equal(partial.classList.contains('has-reply'), true, 'Reply arrives with the text, on the row the copy already named');
    } finally { fx.restore(); }
});
