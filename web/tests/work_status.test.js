// One work, one status in the browser (work_status.js) over the server's real projection: the cases in
// fixtures/work_projection_cases.json are what gateway/work_projection.works_snapshot builds for them
// (tests/test_work_projection_web_fixture.py keeps the two in step). The client says those facts in
// short words, keeps what an incomplete body omitted, and lays each work's controls on the shared doors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { applyPayload, CODE_PREFIX, currentPayload, flushMisses, pendingMisses, setMissTransport, withPassiveLookups } from '../modules/i18n.js';
import {
    ACTION_FINALIZE, ACTION_HURRY, ACTION_PAUSE, ACTION_RESUME, ACTION_STOP_EARLIER, ACTION_STOP_NOW,
    TASK_CONTROL_LABELS, requestStopAll, taskControlTriggerLabel,
} from '../modules/task_control_menu.js';
import {
    afterHold, censusTaskPhase, desiredLiveCardPhase, followRuns, holdPress, mappedRuns, observeChildPhase, pausePhaseLabel,
    taskActivityPresentation,
} from '../modules/task_phase_chip.js';
import { markView } from '../modules/status_mark.js';
import { clockTime } from '../modules/utils.js';
import { summarizeRoom } from '../modules/project_activity.js';
import {
    OUTCOME_TONES, activityWord, amberNote, applyCardWorkViews, behindWords, cardControlGuard, cardControls, cardMenuActions, cardWorkView, changedOffers, clock,
    emptyWorkState, indexDeadlineExpired, memberDeadlineExpired, memberOffer, memberPaused, memberState, ownStopPress, promoteChildCard, reasonText, reconcileWorkState, resumeAttemptClause,
    resayCardWorkView, resumeAttemptWords,
    resumeTargets, returnsOn, roomAmber, roomStatusView, workControls, workLine, workMenuActions, workQuestion, workRowView,
} from '../modules/work_status.js';
import { SERVER_REASONS, SERVER_SLEEPS, projection, room, serverMark, work as builtWork } from './work_fixture.js';

setMissTransport(() => Promise.resolve(null));
const CASES = JSON.parse(readFileSync(new URL('./fixtures/work_projection_cases.json', import.meta.url), 'utf8')).cases;
// One /api/state body for a case, as the server sends it (supervisor ready unless said otherwise).
const body = (name, extra = {}) => ({ supervisor_ready: true, ...structuredClone(CASES[name]), ...extra });
const work = (name, index = 0) => structuredClone(CASES[name].works[index]);
const stateOf = (name, chatId = 42, extra = {}) => reconcileWorkState(emptyWorkState(), body(name, extra), chatId);
// The owner's press as the fixture's fences record it, in the viewer's clock (the press time, never a restamped one).
const PRESSED = clock('2026-10-17T15:00:00Z');
// A work's name inside a sentence: in the product's quotes, set apart in its own direction (U+2068 … U+2069).
const quoted = (name) => `“\u2068${name}\u2069”`;
const NOTES = quoted('Draft the release notes');

test('the room says one short word for every activity, transition and exact call', () => {
    const words = {
        held_continue: 'Working', working_call: 'Sending', paused_by_owner: 'Paused', spending_limit: 'Paused',
        model_access: 'Waiting', sleeping: 'Waiting', queued_and_pausing: 'Pausing…', finalizing_failed: 'Finalizing…',
        finalizing_cut_off: 'Finalizing…',
        unknown: 'Activity unconfirmed', ended_with_runs: 'Working', paused_review_finishing: 'Paused',
        unconfirmed_run: 'Activity unconfirmed', paused_unattributed: 'Paused', pausing_with_queued_helper: 'Pausing…',
        two_works_one_pausing: 'Working', working_with_review: 'Working', paused_stop_unknown: 'Paused',
        pause_source_settling: 'Waiting',
    };
    for (const [name, word] of Object.entries(words)) assert.equal(roomStatusView(stateOf(name)).text, word, name);
    // A waiting room whose turn is a question says so in its word, in the amber ink beside the owner's dot; no note
    // repeats it.
    const asked = roomStatusView(stateOf('direct_question', 1));
    assert.deepEqual([asked.text, asked.tone, asked.owner, asked.amber], ['Waiting for your answer', 'wait', true, '']);
    for (const [call, word] of [['preparing', 'Preparing'], ['thinking', 'Thinking'], ['working', 'Working'], ['', 'Working']]) {
        assert.equal(activityWord({ activity: 'working', transition: 'none', call }), word, call);
    }
    assert.equal(activityWord({ activity: 'queued' }), 'Queued');
    assert.equal(activityWord({ activity: 'idle' }), 'Online');
    assert.equal(activityWord({ activity: 'something new' }), 'Activity unconfirmed');
});

test('the mark is the server\'s shape; whose move it is stands beside it, said in words where the word does not', () => {
    const view = (name, chatId = 42) => roomStatusView(stateOf(name, chatId));
    const facts = (name, chatId) => ['mark', 'tone', 'owner', 'amber'].map((key) => view(name, chatId)[key]);
    assert.deepEqual(facts('held_continue'), ['moving', 'live', false, '']);
    assert.deepEqual(facts('paused_by_owner'), ['pause', 'held', false, '']);
    assert.deepEqual(facts('paused_by_mind'), ['pause', 'held', false, ''], "Ouroboros's own Pause is not the owner's move");
    // An action only the owner takes: the word keeps its neutral ink, and the control's name says what waits.
    assert.deepEqual(facts('spending_limit'), ['pause', 'held', true, 'action']);
    assert.deepEqual(facts('model_access'), ['still', 'held', true, 'action']);
    assert.deepEqual(facts('sleeping'), ['still', 'held', false, ''], 'a wait that ends by itself holds still dots');
    assert.deepEqual(facts('pause_source_settling'), ['still', 'held', false, ''],
        'a pause still being saved ends by itself too: no limit to reach, nothing for the owner to do');
    assert.deepEqual(facts('direct_question', 1), ['still', 'wait', true, ''], 'its own word says the question');
    assert.deepEqual(facts('unknown'), ['ring', 'unknown', false, '']);
    // The room moves while anything in it runs: a paused work's finishing review moves its room, under the word Paused.
    assert.deepEqual([view('paused_review_finishing').text, ...facts('paused_review_finishing')],
        ['Paused', 'moving', 'held', false, '']);
    assert.deepEqual([view('unconfirmed_run').text, ...facts('unconfirmed_run')], ['Activity unconfirmed', 'ring', 'unknown', false, '']);
    const pausing = view('queued_and_pausing');
    assert.deepEqual([pausing.text, pausing.tone, pausing.mark], ['Pausing…', 'held', 'moving'],
        'a Pause still settling: neutral ink, the server\'s moving mark');
    const queued = roomStatusView({ room: room('queued') });
    assert.deepEqual([queued.text, queued.mark, queued.tone], ['Queued', 'still', 'queued']);
    // A working room with a question elsewhere keeps its word and its moving shape, in the owner's hue.
    const mixed = roomStatusView({ room: room('working', { turn: [{ kind: 'question', task_id: 'x', quiz_id: 'q' }] }) });
    assert.deepEqual([mixed.text, mixed.tone, mixed.mark, mixed.owner, mixed.amber], ['Working', 'live', 'moving', true, 'question']);
    assert.deepEqual(markView(mixed), { shape: 'moving', hue: 'owner' });
    assert.deepEqual(markView(view('held_continue')), { shape: 'moving', hue: 'ink' });
    // Every room the server rolls up keeps the server's own mark: nothing on the client chooses another shape.
    for (const [name, { rooms }] of Object.entries(CASES)) {
        for (const [chat, served] of Object.entries(rooms || {})) assert.equal(view(name, Number(chat)).mark, served.mark, name);
    }
});

test('a room\'s note says what waits: a question a task stands on, then an action, then an open question or its delivery', () => {
    const note = (...turn) => amberNote(roomAmber(room('idle', { turn })));
    const standing = { kind: 'question', task_id: 'a', quiz_id: 'q' };
    const action = { kind: 'action', task_id: 'b' };
    const open = { kind: 'open_question', task_id: 'c', quiz_id: 'q' };
    const delivery = { kind: 'open_question', task_id: 'd', quiz_id: 'q', code: 'delivery_unknown' };
    assert.equal(note(open, standing, action), 'A question waits for your answer');
    // An owner action outranks an unanswered question, in either order.
    assert.equal(note(open, action), 'Something here waits for you');
    assert.equal(note(action, open), 'Something here waits for you');
    assert.equal(note(open), 'An unanswered question is here');
    // Only answers whose delivery is unknown: the note says that, never an unanswered question; one open beside it
    // is said as unanswered, in either order.
    assert.equal(note(delivery), 'An answer here was recorded; its delivery is unknown');
    assert.equal(note(delivery, open), 'An unanswered question is here');
    assert.equal(note(open, delivery), 'An unanswered question is here');
    assert.equal(note(), '', 'nothing waits: no note');
});

test('only the client facts overlay the room, each with its mark: socket closed, own send, start, own Stop press', () => {
    const working = stateOf('held_continue');
    assert.deepEqual(roomStatusView(working, { connected: false }),
        { kind: 'offline', text: 'Reconnecting…', tone: 'offline', mark: 'ring', owner: false, amber: '' });
    assert.equal(roomStatusView(stateOf('spending_limit'), { connected: false }).owner, false,
        'a closed socket proves nothing current, the owner\'s move included');
    // The socket's own observation is said beside its word (the step a short bar drops first), never a cause.
    assert.deepEqual(roomStatusView(working, { connected: false, serverAnswers: true }),
        { kind: 'offline', text: 'Reconnecting…', tone: 'offline', mark: 'ring', owner: false, amber: '',
            step: 'server answers', stepSource: 'server answers', title: 'The server answers, but live updates cannot connect.',
            titleSource: 'The server answers, but live updates cannot connect.' });
    assert.deepEqual(roomStatusView(working, { serverAnswers: true }), roomStatusView(working),
        'a connected room says its work, whatever the socket observed before');
    // Shown again or reconnected, a room still reading what it missed says so over its last known state.
    assert.deepEqual(roomStatusView(working, { catchingUp: true }),
        { kind: 'starting', text: 'Updating…', tone: 'updating', mark: 'ring', owner: false, amber: '' });
    const catchingUp = roomStatusView(stateOf('spending_limit'), { catchingUp: true });
    assert.deepEqual([catchingUp.text, catchingUp.owner, catchingUp.amber], ['Updating…', true, 'action']);
    const question = roomStatusView({ room: room('working', { turn: [{ kind: 'question', task_id: 'x', quiz_id: 'q' }] }) },
        { catchingUp: true });
    assert.deepEqual([question.text, question.owner, question.amber], ['Updating…', true, 'question']);
    assert.deepEqual(markView(question), { shape: 'dot', hue: 'owner' });
    assert.equal(roomStatusView(working, { connected: false, catchingUp: true }).text, 'Reconnecting…', 'an outage outranks it');
    const idle = emptyWorkState();
    assert.deepEqual(roomStatusView(idle),
        { kind: 'online', text: 'Online', tone: 'online', mark: 'none', owner: false, amber: '' });
    // A room at rest keeps the owner's turn: a question whose work ended still waits there, Online beside the owner's dot.
    assert.deepEqual(roomStatusView({ room: room('idle', { turn: [{ kind: 'open_question', task_id: 't', quiz_id: 'q' }] }) }),
        { kind: 'online', text: 'Online', tone: 'online', mark: 'none', owner: true, amber: 'unanswered' });
    assert.deepEqual(roomStatusView(idle, { ready: false }),
        { kind: 'starting', text: 'Starting…', tone: 'starting', mark: 'none', owner: false, amber: '', step: '', title: '', detail: '' });
    // The start lies over the room's word, never over its owner's turn: an open question stays amber while the host
    // starts (as while it catches up), whether the start goes on or failed.
    const asked = { room: room('idle', { turn: [{ kind: 'open_question', task_id: 't', quiz_id: 'q' }] }) };
    const askedStart = roomStatusView(asked, { ready: false, boot: { phase: 'serving', dialogue_ready: true,
        steps: [{ name: 'extensions', state: 'running' }] } });
    assert.deepEqual(['kind', 'text', 'step', 'mark', 'owner', 'amber'].map((key) => askedStart[key]),
        ['starting', 'Chat ready', 'loading extensions', 'none', true, 'unanswered']);
    assert.deepEqual(markView(askedStart), { shape: 'dot', hue: 'owner' });
    const askedFailed = roomStatusView(asked, { ready: false, boot: { phase: 'failed', error: 'Supervisor init failed: x', steps: [] } });
    assert.deepEqual([askedFailed.text, askedFailed.tone, askedFailed.owner, askedFailed.amber], ['Start failed', 'failed', true, 'unanswered']);
    // The owner's own unconfirmed send outranks a quiet room, never work the room already does; it moves.
    const said = (state, overlay) => ['text', 'mark', 'owner'].map((key) => roomStatusView(state, overlay)[key]);
    // Work the room does keeps its own word and the owner's move while the host starts.
    assert.deepEqual(said(working, { ready: false }), said(working));
    assert.deepEqual(said(stateOf('spending_limit'), { ready: false }), said(stateOf('spending_limit')));
    assert.deepEqual(said(idle, { sending: true }), ['Sending', 'moving', false]);
    assert.deepEqual(said(stateOf('paused_by_owner'), { sending: true }), ['Sending', 'moving', false]);
    assert.deepEqual(said(stateOf('spending_limit'), { sending: true }), ['Sending', 'moving', true],
        'what waits for the owner still waits while a message goes out');
    assert.equal(roomStatusView(working, { sending: true }).text, 'Working');
    // The owner's own Stop press on every working work says Cancelling… or Finalizing… until the server catches up.
    const records = new Map([['c', { cancelPendingPolicy: 'immediate' }]]);
    assert.equal(ownStopPress(working, records), 'immediate');
    assert.deepEqual(said(working, { stopping: 'immediate' }), ['Cancelling…', 'moving', false]);
    assert.deepEqual(said(working, { stopping: 'finalize' }), ['Finalizing…', 'moving', false]);
    assert.equal(ownStopPress(working, new Map()), '');
    assert.equal(ownStopPress(stateOf('paused_by_owner'), new Map([['o', { cancelPendingPolicy: 'immediate' }]])), '',
        'a press on work that does not work changes no word');
});

// A direct turn before its first model request: every surface says Preparing with the start step the turn stands
// at (the bar keeps it apart from its word, to drop first); once its Main call started it says the word its census
// move gives, never Sending or Thinking before the census sees the request go out.
test('a turn still preparing says its start step beside Preparing on the bar and on every other surface', () => {
    // An inline executor's row and a carried lane row (the ordinary path since #2654) say the same thing.
    for (const name of ['direct_preparing', 'carried_preparing']) {
        const state = stateOf(name, 1);
        const bar = roomStatusView(state);
        assert.deepEqual([bar.text, bar.step, bar.tone, bar.mark], ['Preparing', 'Building context', 'live', 'moving'], name);
        assert.equal(summarizeRoom(state.room, state.works).label, 'Preparing · Building context', name);
        const row = workRowView(state.works[0]);
        assert.deepEqual([row.word, row.secondary], ['Preparing', 'Building context'], name);
        const card = cardWorkView(state.works[0]);
        assert.deepEqual([card.text, card.secondary], ['Preparing', 'Building context'], name);
        assert.equal(roomStatusView(state, { stopping: 'immediate' }).text, 'Cancelling…', 'the owner\'s own Stop says only its word');
    }
    const called = stateOf('direct_requested', 1);
    assert.deepEqual([roomStatusView(called).text, workRowView(called.works[0]).secondary], ['Working', '']);
    assert.ok(!('step' in roomStatusView(called)) && !('step' in roomStatusView(stateOf('working_call'))),
        'a working room says no start step');
    // Only a preparing room says a line in the bar: a working room's reason stays beside its work.
    assert.equal(workLine(stateOf('held_continue').works[0]), 'Continue starts when 3 subagents of the earlier attempt finish');
    assert.equal(roomStatusView(stateOf('held_continue')).text, 'Working');
});

test('work the monthly limit stopped says when it goes on by itself, by the member of its live episode', (t) => {
    const prior = process.env.TZ;
    t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
    const at = (returns_on, more = {}) => {
        const stopped = { ...work('monthly_limit'), ...more };
        stopped.members.states[stopped.episode.task_id].returns_on = returns_on;
        return stopped;
    };
    const january = 'Monthly limit reached · goes on by itself on January 1';
    // The same first of the month at the limit's midnight in Moscow, New York and Auckland, whatever zone reads it.
    for (const reader of ['America/New_York', 'UTC', 'Pacific/Auckland']) {
        process.env.TZ = reader;
        for (const midnight of ['2100-12-31T21:00:00+00:00', '2101-01-01T05:00:00+00:00', '2100-12-31T11:00:00+00:00']) {
            assert.equal(workLine(at(midnight)), january, `${midnight} read in ${reader}`);
        }
    }
    const stopped = work('monthly_limit');  // as the server sends it
    assert.equal(workRowView(stopped).secondary, january);
    assert.equal(cardWorkView(stopped).secondary, january);
    assert.equal(workLine(stopped.members.states[stopped.episode.task_id]), january, 'a helper\'s card says its own');
    // Its moment has come: it only waits for its turn, and a date would be wrong.
    assert.equal(workLine(at('2026-01-01T00:00:00+00:00')), 'Monthly limit reached · goes on by itself soon');
    // An older server, or work that waits for a person: today's words.
    assert.equal(workLine(work('spending_limit')), 'Spending limit reached');
    // Past its deadline nothing continues it, and another stop's words stay its own.
    assert.equal(workLine(at('2100-12-31T21:00:00+00:00', { deadline_expired: true })), 'Spending limit reached');
    assert.match(workLine(at('2100-12-31T21:00:00+00:00', { because: work('paused_by_owner').because })), /^You paused it/);
});

test('reasons read their code through the catalog; counts stay parameters; an unknown code reads its sentence', () => {
    const held = work('held_continue');
    assert.equal(reasonText(held.because[0]), 'Continue starts when 3 subagents of the earlier attempt finish');
    assert.equal(reasonText({ code: 'brand_new_reason', text: 'A sentence no client knows yet' }), 'A sentence no client knows yet');
    assert.equal(reasonText({ code: '', text: 'raw' }), 'raw');
    assert.equal(reasonText(null), '');
    // The episode's own sentence, as the server says it: who paused, and Ouroboros in its own words.
    assert.equal(reasonText(work('paused_by_owner').because[0]), 'You paused it');
    assert.equal(reasonText(work('paused_by_mind').because[0]), 'Ouroboros paused it: pause before the update you asked for');
    assert.equal(reasonText(work('spending_limit').because[0]), 'Spending limit reached');
    // A Pause that declared nobody says nothing, never its code.
    assert.equal(reasonText(work('paused_unattributed').because[0]), '');
    assert.equal(reasonText({ code: 'paused_unattributed' }), 'paused_unattributed', 'a reason without its sentence reads its code');
    const unconfirmed = work('unconfirmed_run').tails[0];
    assert.equal(reasonText(unconfirmed), '1 external run may still be running');
    assert.equal(reasonText({ ...unconfirmed, count: 3, text: '3 external runs may still be running' }), '3 external runs may still be running');
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            'Continue starts when {count} subagents of the earlier attempt finish':
                { text: 'Продолжение начнётся, когда закончат {count} помощника прошлой попытки' },
            '{count} external runs may still be running': { text: 'Возможно, ещё работают внешние запуски: {count}' },
            '{count} external runs are open': { text: 'Открыто внешних запусков: {count}' },
            [CODE_PREFIX + 'work.because.external_runs_open']: { text: 'Открыт один внешний запуск' },
            'Ouroboros: {reason}': { text: 'Уроборос: {reason}' },
            [CODE_PREFIX + 'work.because.earlier_attempt_finishing']: { text: 'Продолжение начнётся, когда закончит помощник' },
            [CODE_PREFIX + 'work.because.model_access']: { text: 'Модели нужен вход' },
            [CODE_PREFIX + 'work.because.paused_by_owner']: { text: 'Вы поставили на паузу' },
            [CODE_PREFIX + 'work.because.paused_by_mind']: { text: 'Поставлено на паузу Уроборосом' },
        } });
        // The count is a parameter of the translated template, never a number baked into a translation.
        assert.equal(reasonText(held.because[0]), 'Продолжение начнётся, когда закончат 3 помощника прошлой попытки');
        assert.equal(reasonText({ ...held.because[0], count: 18, text: 'Continue starts when 18 subagents of the earlier attempt finish' }),
            'Продолжение начнётся, когда закончат 18 помощника прошлой попытки');
        assert.equal(reasonText({ ...held.because[0], count: 1 }), 'Продолжение начнётся, когда закончит помощник');
        assert.equal(reasonText({ ...unconfirmed, count: 2, text: '2 external runs may still be running' }), 'Возможно, ещё работают внешние запуски: 2');
        assert.equal(reasonText({ code: 'external_runs_open', count: 1 }), 'Открыт один внешний запуск');
        assert.equal(reasonText({ code: 'external_runs_open', count: 4 }), 'Открыто внешних запусков: 4');
        assert.equal(reasonText(work('model_access').because[0]), 'Модели нужен вход');
        assert.equal(reasonText(work('paused_by_owner').because[0]), 'Вы поставили на паузу');
        // Ouroboros's sentence is its own prose: only the frame is translated, never its words, never by its code.
        assert.equal(reasonText(work('paused_by_mind').because[0]), 'Поставлено на паузу Уроборосом: pause before the update you asked for');
        assert.equal(reasonText({ code: 'paused_by_mind', text: 'Ouroboros paused it' }), 'Поставлено на паузу Уроборосом');
        assert.equal(reasonText(work('paused_unattributed').because[0]), '');
        assert.equal(reasonText({ code: 'brand_new_reason', text: 'Unknown sentence' }), 'Unknown sentence');
    } finally { applyPayload(prior); }
});

test('every reason the server can send reads in the server\'s own sentence; a counted one in its template', () => {
    assert.ok(Object.keys(SERVER_REASONS).length > 10);
    for (const [code, forms] of Object.entries(SERVER_REASONS)) {
        for (const [count, text] of Object.entries(forms)) {
            const reason = count ? { code, text, count: Number(count) } : { code, text };
            assert.equal(reasonText(reason), text, `${code} ${count}`);
        }
    }
    // A counted code this client does not know keeps the server's sentence: no translation bakes its number.
    assert.equal(reasonText({ code: 'brand_new_count', count: 2, text: '2 brand new things' }), '2 brand new things');
});

test('the line beside a word never says what the word already says, in any language', () => {
    const asked = work('direct_question');
    assert.deepEqual([workRowView(asked).word, workRowView(asked).secondary], ['Waiting for your answer', '']);
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            [CODE_PREFIX + 'task.chip.waiting_for_answer']: { text: 'Ждёт вашего ответа' } } });
        // The word is translated and the server's sentence is not: still nothing beside the word.
        assert.deepEqual([workRowView(asked).word, workRowView(asked).secondary], ['Ждёт вашего ответа', '']);
        // Another reason beside the same word still shows.
        assert.equal(workRowView(work('model_access')).secondary, 'The model needs you: sign in or restore access');
    } finally { applyPayload(prior); }
});

test('the owner\'s own Stop press on a work\'s card says itself on the row at once; work that does not work keeps its word', () => {
    const live = work('working_call');
    assert.deepEqual(['word', 'secondary', 'tone', 'mark'].map((key) => workRowView(live, { stopping: 'finalize' })[key]),
        ['Finalizing…', '', 'live', 'moving']);
    assert.equal(workRowView(live, { stopping: 'immediate' }).word, 'Cancelling…');
    assert.equal(workRowView(live).word, 'Sending');
    assert.equal(workRowView(work('paused_by_owner'), { stopping: 'immediate' }).word, 'Paused');
});

test('a sleep whose chosen helper still awaits its own Resume says so beside Waiting, with no new door or turn', () => {
    const state = stateOf('sleeping_on_paused_helper');
    const row = workRowView(state.works[0]);
    assert.deepEqual(row, { word: 'Waiting', tone: 'held', mark: 'still', owner: false, outcome: '', focus: '',
        secondary: 'Sleeping until the task it chose writes or finishes · 1 subagent it waits for is paused until Ouroboros resumes it' });
    // The sleeping root keeps exactly its own controls; the helper's Resume stays Ouroboros's selection.
    const grouped = workControls(state.works[0]);
    assert.deepEqual(grouped, { stop: ['sw'], stopEarlier: [], pause: 'sw', resume: '', hurry: 'sw', wrapUp: 'sw', model: '' });
    assert.deepEqual([roomStatusView(state).owner, roomStatusView(state).amber], [false, '']);
    // A translation keeps the count; the helper's own Activity sentence is unchanged.
    assert.equal(reasonText({ code: 'awaited_helpers_mind', count: 3, text: 'x' }),
        '3 subagents it waits for are paused until Ouroboros resumes them');
    assert.equal(memberState(state, 'sw-c').because[0].code, 'awaiting_selection');
});

test('a pause whose saved work is still being read waits by itself: Stop alone, no Resume, no move for the owner', () => {
    const settling = 'The pause is still being saved; Ouroboros finishes it by itself';
    const state = stateOf('pause_source_settling');
    assert.equal(state.works.length, 1, 'the queue\'s one row is one work');
    assert.deepEqual([state.works[0].activity, state.works[0].release, state.works[0].live], ['waiting', 'self', false]);
    // No spending limit to reach and nothing to press: only the Stop every work keeps; its Resume would only be refused.
    assert.deepEqual(workControls(state.works[0]),
        { stop: ['archive-pause'], stopEarlier: [], pause: '', resume: '', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual([...resumeTargets(state)], []);
    assert.deepEqual([roomStatusView(state).owner, roomStatusView(state).amber], [false, '']);
    // The member reads the same from the server: its own reason, in the server's sentence.
    const member = memberState(body('pause_source_settling'), 'archive-pause');
    assert.deepEqual([workRowView(member).word, workLine(member)], ['Waiting', settling]);
});

test('the owner\'s whole-tree pause whose saved work is still read offers no Resume; a loss says the loss', () => {
    // The root's real marker under its tree's own fence: the Resume door refuses while the source is read, so none.
    const settling = stateOf('pause_source_settling_tree');
    assert.deepEqual([settling.works[0].activity, settling.works[0].release], ['waiting', 'self']);
    assert.deepEqual(workControls(settling.works[0]),
        { stop: ['tree-pause'], stopEarlier: [], pause: '', resume: '', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual([...resumeTargets(settling)], []);
    assert.equal(settling.works[0].because[0].code, 'pause_source_settling');
    // Proven lost: the recovery's own reason, not the press; the tree's Resume stays the tree's own.
    const lost = stateOf('pause_source_lost_tree');
    assert.deepEqual([lost.works[0].because[0].code, lost.works[0].because[0].text],
        ['pause_source_unreadable', 'The work saved at the pause could not be read']);
    assert.equal(workControls(lost.works[0]).resume, 'tree-lost');
});

test('a reusable slot gets no control by its id; a real target keeps its own', () => {
    const slot = { controls: [{ action: 'stop', target: 'active' }, { action: 'pause', target: 'active' },
        { action: 'stop', target: 't-1' }] };
    assert.deepEqual(workControls(slot), { stop: ['t-1'], stopEarlier: [], pause: '', resume: '', hurry: '', wrapUp: '', model: '' });
});

test('a held Continue with three helpers of its failed earlier attempt: one working row with the reason, Stop and Stop earlier attempt, no Resume', () => {
    const state = stateOf('held_continue');
    assert.equal(state.works.length, 1, 'one work, one row: the Continue and its earlier helpers are inside it');
    const row = workRowView(state.works[0]);
    assert.deepEqual(row, { word: 'Working', secondary: 'Continue starts when 3 subagents of the earlier attempt finish',
        tone: 'live', mark: 'moving', owner: false, outcome: '', focus: '' });
    const grouped = workControls(state.works[0]);
    assert.deepEqual(grouped, { stop: ['c', 'p'], stopEarlier: ['p'], pause: '', resume: '', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual(workMenuActions(grouped), [ACTION_STOP_EARLIER, ACTION_STOP_NOW]);
    assert.equal(TASK_CONTROL_LABELS[ACTION_STOP_EARLIER], 'Stop earlier attempt');
    // The held Continue's own card says the work's word and reason, and offers no Resume.
    const card = cardControls(state, 'c');
    assert.deepEqual([card.resume, card.menu, Boolean(card.work)], [false, true, true]);
    assert.deepEqual(cardWorkView(state.works[0]), { phase: 'working', text: 'Working',
        secondary: 'Continue starts when 3 subagents of the earlier attempt finish', classes: 'working',
        tone: 'live', waiting: false });
    // A count says itself the same from one helper to eighteen; the structure does not change.
    const many = { ...state.works[0], because: [{ code: 'earlier_attempt_finishing', count: 18,
        text: 'Continue starts when 18 subagents of the earlier attempt finish' }] };
    assert.deepEqual(Object.keys(workRowView(many)), Object.keys(row));
    assert.equal(workRowView(many).tone, row.tone);
});

test('beside a standing map a root leaves its helpers to the map once it holds them all, its runs to its telemetry while its chip confirms its work', () => {
    const tails = [{ code: 'helpers_running', text: '2 subagents still working', count: 2, ids: ['h-1', 'h-2'] },
        { code: 'delegated_running', text: '1 external run still working', count: 1, ids: ['run-1'] }];
    const view = cardWorkView({ ...work('working_call'), tails });
    assert.deepEqual([view.secondary, view.beside, view.unmapped, view.helpers, view.runs],
        ['2 subagents and 1 external run still working', '', '2 subagents still working', ['h-1', 'h-2'], '1 external run']);
    assert.equal(view.alone, '1 external run still working', 'with no map, its line without its helpers\' count');
    // The telemetry line (chat_activity.js renderLiveCardMeta, which keeps what it said) counts the runs while the chip
    // says the work's word, none while it says a word that confirms no work or a Stop on its way, and is painted again as
    // the two part or meet. It reads the chip's typed phase, so a chip word in another language counts the same.
    const chip = { dataset: { phase: view.phase }, lastChild: { nodeType: 3, data: 'Работает' } };
    const record = { isSubagent: false, finished: false, root: { dataset: { taskMap: 'fork' } }, workView: view,
        phaseEl: chip, paints: 0 };
    record.paintMeta = () => { record.paints += 1; record.runsSaid = mappedRuns(record); };
    const said = () => { followRuns(record); return [record.paints, record.runsSaid]; };
    assert.deepEqual(said(), [1, '1 external run']);
    assert.deepEqual(said(), [1, '1 external run'], 'nothing parted, nothing painted');
    chip.dataset.phase = 'unknown';   // the connection lost: Activity unconfirmed
    assert.deepEqual(said(), [2, '']);
    chip.dataset.phase = view.phase;   // confirmed again: the same count says itself again
    assert.deepEqual(said(), [3, '1 external run']);
    record.cancelPendingPolicy = 'immediate';   // a Stop on its way says its own word on the same typed phase
    assert.deepEqual(said(), [4, '']);
    record.cancelPendingPolicy = '';
    assert.deepEqual(said(), [5, '1 external run']);
    for (const other of [{ ...record, root: { dataset: {} } }, { ...record, finished: true }, { ...record, isSubagent: true }]) {
        assert.equal(mappedRuns(other), '');
    }
});

test('a held root keeps its line with or without its helpers\' count, and its runs, every count and its own sentence say their present', () => {
    const tail = (code, word, n) => ({ code, count: n, text: `${n} ${word}${n === 1 ? '' : 's'} still working`,
        ids: Array.from({ length: n }, (_, i) => `${code}-${i + 1}`) });
    const helpers = (n) => tail('helpers_running', 'subagent', n), runs = (n) => tail('delegated_running', 'external run', n);
    const full = (extra, ...tails) => cardWorkView({ ...work('working_call'), ...extra, tails })?.secondary || '';
    // A root's card as its chip reads it: its shown line, its map's placed cards (`placed`) when one stands.
    const root = (map = '', placed = [], facts = {}) => {
        const card = { dataset: { taskMap: map }, querySelector: () => null }, shown = { textContent: '' };
        const record = { ...facts, isSubagent: false, finished: false, root: card, phaseSecondaryEl: shown,
            subagentsEl: { querySelectorAll: () => placed.map((id) => ({ dataset: { taskId: id } })) } };
        const sayWith = (extra, ...tails) => {
            record.workView = cardWorkView({ ...work('working_call'), ...extra, tails });
            shown.textContent = desiredLiveCardPhase(record).secondary || '';
            return shown.textContent;
        };
        const hold = (on) => { holdPress(card, on); if (!on) afterHold(); };
        return { say: (...tails) => sayWith({}, ...tails), sayWith, hold };
    };

    // No map. Held on an empty line, the runs that come say themselves, and their count its present.
    let { say, sayWith, hold } = root();
    assert.equal(say(), '');
    hold(true);
    assert.equal(say(runs(2)), '2 external runs still working');
    assert.equal(say(runs(1)), '1 external run still working');
    // Its first helpers counted under the hold leave that line as it is, its runs' count still live, none kept gone.
    assert.equal(say(helpers(1), runs(1)), '1 external run still working');
    assert.equal(say(helpers(2), runs(2)), '2 external runs still working');
    assert.equal(say(helpers(2)), '');
    // Its own sentence changing is no form kept: the line says it whole at once.
    const stop = { because: [{ code: 'stop_requested', text: 'Stop requested: it ends at its next step' }] };
    assert.equal(sayWith(stop, helpers(2)), full(stop, helpers(2)));
    assert.match(full(stop, helpers(2)), /^Stop requested/);
    assert.equal(sayWith({}, helpers(2)), '2 subagents still working', 'its sentence gone, the line says its present');
    hold(false);
    assert.equal(say(helpers(2)), '2 subagents still working', 'let go, it says the count');
    // The other way: a line saying its helpers keeps saying them, their live count with the runs that come, none kept gone.
    hold(true);
    assert.equal(say(helpers(3), runs(1)), full({}, helpers(3), runs(1)));
    assert.equal(say(runs(1)), '1 external run still working');
    hold(false);

    // Plain work has no view, so a fresh card's empty line (a detached one's `in background`) was never said with one:
    // the first update under a hold, helpers and runs at once, still says the runs alone, and the count when let go.
    for (const [facts, plain] of [[{}, ''], [{ detached: true }, 'in background']]) {
        ({ say, sayWith, hold } = root('', [], facts));
        assert.equal(say(), plain);
        hold(true);
        assert.equal(say(helpers(2), runs(1)), '1 external run still working');
        hold(false);
        assert.equal(say(helpers(2), runs(1)), '2 subagents and 1 external run still working');
        // That first update bringing a new own sentence too is no form kept: it says it whole at once.
        ({ say, sayWith, hold } = root('', [], facts));
        assert.equal(say(), plain);
        hold(true);
        assert.equal(sayWith(stop, helpers(2), runs(1)), full(stop, helpers(2), runs(1)));
        assert.match(full(stop, helpers(2), runs(1)), /^Stop requested.*2 subagents and 1 external run still working$/);
        hold(false);
    }

    // Beside a map holding one of them: the line beside it stays empty under the hold while the census counts two.
    ({ say, hold } = root('fork', ['helpers_running-1']));
    assert.equal(say(), '');
    hold(true);
    assert.equal(say(helpers(2), runs(1)), '');
    hold(false);
    assert.equal(say(helpers(2), runs(1)), '2 subagents still working', 'its runs are its telemetry\'s');
    // A count falling to the one the map shows, under a hold, still says a count, its present one.
    hold(true);
    assert.equal(say(helpers(1)), '1 subagent still working');
    hold(false);
    assert.equal(say(helpers(1)), '');
});

test('a waiting Continue the server lets the owner check offers one Resume at its own card, in its menu beside Stop', () => {
    const waiting = builtWork({ activity_id: 'c', chat_id: 42, kind: 'managed_task' }, {
        activity: 'waiting',
        because: [{ code: 'earlier_work_unconfirmed', text: "Continue starts when the earlier attempt's work is confirmed finished" }],
        controls: [{ action: 'resume', target: 'c' }, { action: 'stop', target: 'c', scope: 'cascade' }] });
    assert.equal(workRowView(waiting).word, 'Waiting');
    const grouped = workControls(waiting);
    assert.deepEqual(grouped, { stop: ['c'], stopEarlier: [], pause: '', resume: 'c', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual(workMenuActions(grouped), [ACTION_STOP_NOW], 'Resume stands as its own button');
    assert.deepEqual(workMenuActions(grouped, { resume: true }), [ACTION_RESUME, ACTION_STOP_NOW]);
    assert.deepEqual([...resumeTargets({ works: [waiting] })], ['c']);
    const state = { episodes: new Map([['c', waiting]]) };
    const card = cardControls(state, 'c');
    assert.deepEqual([card.resume, card.menu, Boolean(card.work)], [true, true, true]);
    assert.equal(cardControls(state, 'other').resume, false, 'only its own card carries the button');
});

test('an ended work whose latest episode is an answered Continue lays its card on that episode and keeps one Stop at the earlier root', () => {
    const ended = builtWork({ activity_id: 'p', chat_id: 42, kind: 'managed_task' }, {
        episode: { task_id: 's', live: false }, outcome: 'completed', members: { ids: [] }, unbound_start: true,
        controls: [{ action: 'stop', target: 'p', scope: 'cascade' }] });
    const state = reconcileWorkState(emptyWorkState(), { supervisor_ready: true, ...projection(42, [ended], room('working')) }, 42);
    assert.equal(state.episodes.get('s')?.work_id, 'p', 'the answered Continue is the work\'s episode');
    assert.equal(state.episodes.has('p'), false, 'the earlier root is no card of this work');
    const card = cardControls(state, 's');
    assert.deepEqual([card.resume, card.menu, card.work?.work_id], [false, true, 'p']);
    const grouped = workControls(ended);
    assert.deepEqual(grouped, { stop: ['p'], stopEarlier: [], pause: '', resume: '', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual(cardMenuActions(state, { groupId: 's' }), [ACTION_STOP_NOW]);
    assert.equal(taskControlTriggerLabel(workMenuActions(grouped)), TASK_CONTROL_LABELS[ACTION_STOP_NOW],
        'one Stop stays a direct trigger so its addressed confirmation remains intact');
});

test('answered Continue action composition keeps exact server targets, earlier Pause, independent stops and no invented targets', () => {
    // Proven working earlier helper/run: card sits on `s`, Pause and Stop both address `p`, no duplicate Stop earlier.
    const withEarlierPause = builtWork({ activity_id: 'p', chat_id: 42, kind: 'managed_task' }, {
        episode: { task_id: 's', live: false }, outcome: 'completed', members: { ids: [] },
        controls: [{ action: 'pause', target: 'p' }, { action: 'stop', target: 'p', scope: 'cascade' }] });
    const pauseState = reconcileWorkState(emptyWorkState(),
        { supervisor_ready: true, ...projection(42, [withEarlierPause], room('working')) }, 42);
    assert.deepEqual(workControls(withEarlierPause),
        { stop: ['p'], stopEarlier: [], pause: 'p', resume: '', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual(cardMenuActions(pauseState, { groupId: 's' }), [ACTION_PAUSE, ACTION_STOP_NOW]);
    const pauseGuard = cardControlGuard({ groupId: 's' }, (rec) => cardControls(pauseState, rec.groupId));
    assert.deepEqual([pauseGuard(ACTION_PAUSE), pauseGuard(ACTION_STOP_NOW), pauseGuard(ACTION_STOP_EARLIER), pauseGuard(ACTION_RESUME)],
        ['p', ['p'], '', ''], 'card guard dispatches Pause and Stop strictly to proven target p, never inventing s');

    // Unknown outcome behind an ended episode holding nothing: never declared Done, single Stop with no duplicate.
    const unknownOutcome = builtWork({ activity_id: 'p', chat_id: 42, kind: 'managed_task' }, {
        episode: { task_id: 's', live: false }, activity: 'unknown', members: { ids: [] }, unbound_start: true,
        controls: [{ action: 'stop', target: 'p', scope: 'cascade' }] });
    assert.equal(workRowView(unknownOutcome).word, 'Activity unconfirmed');
    assert.deepEqual(workMenuActions(workControls(unknownOutcome)), [ACTION_STOP_NOW]);
    assert.equal(taskControlTriggerLabel(workMenuActions(workControls(unknownOutcome))), TASK_CONTROL_LABELS[ACTION_STOP_NOW]);

    // Independent targets stay independent when the latest episode owns its own tail beside the earlier root.
    const independent = builtWork({ activity_id: 'p', chat_id: 42, kind: 'managed_task' }, {
        episode: { task_id: 's', live: false }, outcome: 'completed', members: { ids: [] },
        controls: [
            { action: 'pause', target: 's' },
            { action: 'stop', target: 's', scope: 'cascade' },
            { action: 'stop', target: 'p', scope: 'cascade' },
            { action: 'stop_earlier', target: 'p', scope: 'cascade' },
        ] });
    const bothState = reconcileWorkState(emptyWorkState(),
        { supervisor_ready: true, ...projection(42, [independent], room('working')) }, 42);
    assert.deepEqual(workControls(independent),
        { stop: ['s', 'p'], stopEarlier: ['p'], pause: 's', resume: '', hurry: '', wrapUp: '', model: '' });
    assert.deepEqual(cardMenuActions(bothState, { groupId: 's' }), [ACTION_PAUSE, ACTION_STOP_EARLIER, ACTION_STOP_NOW]);
    const bothGuard = cardControlGuard({ groupId: 's' }, (rec) => cardControls(bothState, rec.groupId));
    assert.deepEqual([bothGuard(ACTION_PAUSE), bothGuard(ACTION_STOP_EARLIER), bothGuard(ACTION_STOP_NOW)],
        ['s', ['p'], ['s', 'p']]);
});

test('rows: their word, the line beside it, tone, mark and the owner\'s move from the work alone', () => {
    const row = (name, index = 0) => workRowView(work(name, index));
    const quiet = { owner: false, outcome: '', focus: '' };
    assert.deepEqual(row('paused_by_owner'), { word: 'Paused', secondary: `You paused it · ${PRESSED}`, tone: 'held',
        mark: 'pause', ...quiet });
    assert.deepEqual([row('paused_by_mind').word, row('paused_by_mind').secondary],
        ['Paused', 'Ouroboros paused it: pause before the update you asked for']);
    assert.deepEqual([row('paused_unattributed').word, row('paused_unattributed').secondary], ['Paused', ''],
        'a Pause that declared nobody names nobody');
    assert.deepEqual(row('spending_limit'), { word: 'Paused', secondary: 'Spending limit reached', tone: 'held', mark: 'pause',
        ...quiet, owner: true });
    assert.deepEqual(row('model_access'), { word: 'Waiting', secondary: 'The model needs you: sign in or restore access',
        tone: 'held', mark: 'still', ...quiet, owner: true });
    // The word already says the owner's question: the reason does not repeat it; the owner's dot stands beside it.
    assert.deepEqual(row('direct_question'), { word: 'Waiting for your answer', secondary: '', tone: 'wait', mark: 'still',
        ...quiet, owner: true });
    assert.deepEqual(markView(row('direct_question')), { shape: 'dot', hue: 'owner' });
    // A Pause still settling: the owner's own Pause keeps the neutral ink while the work still moves.
    assert.deepEqual(['word', 'secondary', 'tone', 'mark'].map((key) => row('queued_and_pausing', 0)[key]),
        ['Pausing…', `You paused it · ${PRESSED}`, 'held', 'moving']);
    assert.deepEqual(['word', 'tone', 'mark'].map((key) => row('queued_and_pausing', 1)[key]), ['Queued', 'queued', 'still']);
    assert.deepEqual(['tone', 'mark'].map((key) => row('working_call')[key]), ['live', 'moving']);
    assert.deepEqual(['word', 'tone', 'mark'].map((key) => row('sleeping')[key]), ['Waiting', 'held', 'still']);
    assert.deepEqual(row('pause_source_settling'), { word: 'Waiting', tone: 'held', mark: 'still', ...quiet,
        secondary: 'The pause is still being saved; Ouroboros finishes it by itself' });
    // An outcome stays beside Finalizing…, its dot in the outcome's tone; unknown stays unknown, a ring.
    assert.deepEqual(row('finalizing_failed'), { word: 'Failed', secondary: 'Finalizing…', tone: 'failed', mark: 'moving',
        ...quiet, outcome: 'error' });
    assert.deepEqual(markView(row('finalizing_failed')), { shape: 'dot', hue: 'failed' });
    assert.deepEqual(row('finalizing_cut_off'), { word: 'Stopped', secondary: 'Finalizing…', tone: 'stopped', mark: 'moving',
        ...quiet, outcome: 'cancelled' });
    assert.deepEqual(['word', 'tone', 'mark'].map((key) => row('unknown')[key]), ['Activity unconfirmed', 'unknown', 'ring']);
    assert.deepEqual([row('ended_with_runs').word, row('ended_with_runs').secondary], ['Working', '2 external runs still working']);
    assert.deepEqual([row('helper_after_parent').word, row('helper_after_parent').secondary], ['Working', '1 subagent still working']);
    // A paused work whose review still finishes stays Paused, its bars on its row; the review is the line's second fact.
    assert.deepEqual(['word', 'secondary', 'tone', 'mark'].map((key) => row('paused_review_finishing')[key]),
        ['Paused', `You paused it · ${PRESSED} · Review work finishing`, 'held', 'pause']);
    // A run nobody can confirm stays unconfirmed: a ring, and the line says what is not confirmed.
    assert.deepEqual(['word', 'secondary', 'tone', 'mark'].map((key) => row('unconfirmed_run')[key]),
        ['Activity unconfirmed', '1 external run may still be running', 'unknown', 'ring']);
    assert.deepEqual(workQuestion(work('direct_question')), { taskId: 'd', quizId: 'q1' });
    assert.equal(workQuestion(work('model_access')), null, 'an access wait is not an answer wait');
});

test('a known outcome beside Finalizing… is a dot in its tone: Done with warnings succeeds, Stopped is neutral', () => {
    const said = (outcome) => {
        const view = workRowView({ ...work('finalizing_failed'), outcome });
        return [view.word, view.secondary, view.tone, view.outcome, markView(view)];
    };
    assert.deepEqual(said('completed'), ['Done', 'Finalizing…', 'done', 'done', { shape: 'dot', hue: 'ok' }]);
    assert.deepEqual(said('rejected_duplicate'), ['Done with warnings', 'Finalizing…', 'done', 'warn', { shape: 'dot', hue: 'ok' }]);
    assert.deepEqual(said('cancelled'), ['Stopped', 'Finalizing…', 'stopped', 'cancelled', { shape: 'dot', hue: 'neutral' }]);
    assert.deepEqual(said('failed'), ['Failed', 'Finalizing…', 'failed', 'error', { shape: 'dot', hue: 'failed' }]);
    // #2801: a lifecycle that has not settled is no outcome: plain Finalizing…, never Done.
    assert.deepEqual(said('running').slice(0, 4), ['Finalizing…', '', 'live', '']);
    assert.deepEqual(OUTCOME_TONES, { done: 'done', warn: 'done', cancelled: 'stopped', error: 'failed', timeout: 'failed',
        lifecycle_error: 'failed' });
});

test('whatever waits for the owner takes a row\'s mark place beside any word; the word keeps its own ink', () => {
    const question = [{ kind: 'question', task_id: 'w', quiz_id: 'q' }];
    const asking = workRowView({ ...work('working_call'), turn: question });
    assert.deepEqual([asking.word, asking.tone, asking.mark, asking.owner], ['Sending', 'live', 'moving', true]);
    assert.deepEqual(markView(asking), { shape: 'moving', hue: 'owner' }, 'moving work keeps its shape in the owner hue');
    // The owner's own Stop press says itself and keeps the owner's hue; an outcome yields to it too.
    const stopping = workRowView({ ...work('working_call'), turn: question }, { stopping: 'finalize' });
    assert.deepEqual([stopping.word, stopping.mark, markView(stopping)], ['Finalizing…', 'moving', { shape: 'moving', hue: 'owner' }]);
    assert.deepEqual(markView(workRowView({ ...work('finalizing_failed'), turn: [{ kind: 'action' }] })),
        { shape: 'moving', hue: 'owner' });
    // Where nothing moves, the owner's move stands alone as the amber dot.
    assert.deepEqual(markView(workRowView({ ...work('paused_by_owner'), turn: [{ kind: 'action' }] })),
        { shape: 'dot', hue: 'owner' });
    // Nothing for the owner: the work's shape in the word's ink.
    assert.deepEqual(markView(workRowView(work('working_call'))), { shape: 'moving', hue: 'ink' });
    assert.deepEqual(markView(workRowView(work('paused_by_owner'))), { shape: 'pause', hue: 'ink' });
});

test('the test builders name the marks the server names', () => {
    const unconfirmedTail = (item) => item.tails.some((tail) => tail.state === 'unknown');
    for (const { works, rooms } of Object.values(CASES)) {
        // A work's own mark follows its live episode (a run nobody can confirm is its line, never its mark); once the
        // episode ended, whatever still runs beside it.
        for (const item of works) {
            assert.equal(serverMark(item.activity, item.confirmed, { live: !item.episode.live && item.live,
                unknown: unconfirmedTail(item) && !item.live && !item.episode.live }), item.mark, item.work_id);
        }
        // A room moves while anything in it runs.
        for (const served of Object.values(rooms || {})) {
            const members = works.filter((item) => served.works.includes(item.work_id));
            assert.equal(serverMark(served.activity, served.confirmed, { live: members.some((item) => item.live),
                unknown: members.some(unconfirmedTail) }), served.mark, served.activity);
        }
    }
    assert.equal(serverMark('paused', true, { live: true }), 'moving');
    assert.equal(serverMark('paused', true), 'pause');
    for (const activity of ['working', 'queued', 'waiting', 'paused', 'unknown']) {
        assert.equal(room(activity).mark, serverMark(activity, activity !== 'unknown'), activity);
    }
    assert.equal(builtWork({ activity_id: 'x' }, { activity: 'paused' }).mark, 'pause');
    assert.equal(builtWork({ activity_id: 'x' }, { activity: 'queued', confirmed: false }).mark, 'ring');
    assert.equal(builtWork({ activity_id: 'x' }, { confirmed: false }).mark, 'moving', 'work observed running moves');
});

test('the focus line is the work\'s own update_focus text under its state, led by when it was written, and none without one', () => {
    const at = '2026-10-17T15:20:00Z';
    const focused = { ...work('working_call'), focus: { text: '  Release 7.7 · code merged · waiting for 7 signed files ', at } };
    assert.equal(workRowView(focused).focus, `${clock(at)} · Release 7.7 · code merged · waiting for 7 signed files`);
    // A line the server sent without its time says none: no stale word, no guess.
    assert.equal(workRowView({ ...focused, focus: { text: 'Drafting', at: null } }).focus, 'Drafting');
    assert.equal(workRowView(work('working_call')).focus, '');
    assert.equal(workRowView({ ...work('working_call'), focus: { text: '   ', at } }).focus, '');
});

test('a sleep says every source it chose in the server\'s words, joined by "or", a chosen time last in the viewer\'s clock', () => {
    assert.ok(Object.keys(SERVER_SLEEPS).length >= 16);
    for (const [name, reason] of Object.entries(SERVER_SLEEPS)) {
        const at = (reason.wake || []).find((clause) => clause.kind === 'time')?.at;
        assert.equal(reasonText(reason), at ? reason.text.replace(at, clock(at)) : reason.text, name);
    }
    assert.equal(reasonText(SERVER_SLEEPS.unrecorded), 'Sleeping until it is woken', 'a record without a selection');
    const at = '2026-10-17T18:05:00+00:00';
    assert.equal(reasonText(SERVER_SLEEPS.every_kind), 'Sleeping until all 2 tasks it chose finish or its external run '
        + `finishes or a service it started stops or a reviewer answers or a message arrives or ${clock(at)}`);
    // A time alone also wakes on any message; a sleep's named task writes or finishes, a task wait's finishes; a sleep
    // saved before one list reads its senders as named tasks.
    assert.equal(reasonText(SERVER_SLEEPS.time), `Sleeping until a message arrives or ${clock(at)}`);
    assert.equal(reasonText(SERVER_SLEEPS.time_only), `Sleeping until ${clock(at)}`);
    assert.equal(reasonText(SERVER_SLEEPS.task), `Sleeping until ${NOTES} writes or finishes`);
    assert.equal(reasonText(SERVER_SLEEPS.waited_task), `Sleeping until ${NOTES} finishes or a message arrives`);
    assert.equal(reasonText(SERVER_SLEEPS.tasks), 'Sleeping until one of 3 tasks writes or finishes');
    assert.equal(reasonText(SERVER_SLEEPS.sender), `Sleeping until ${NOTES} writes or finishes`);
    assert.equal(reasonText(SERVER_SLEEPS.task_and_other_sender), 'Sleeping until one of 2 tasks writes or finishes');
    assert.equal(reasonText(SERVER_SLEEPS.task_and_sender_and_time),
        `Sleeping until ${NOTES} writes or finishes or ${clock(at)}`);
    // The chosen helper by its census name, never its id; what still runs beside it stays its own fact.
    assert.equal(workLine(work('sleeping_on_named_helper')),
        `Sleeping until ${NOTES} writes or finishes · 1 subagent still working`);
    assert.equal(workLine(work('sleeping_until_time')), `Sleeping until a message arrives or ${clock(at)}`);
    assert.ok(!workLine(work('sleeping_on_named_helper')).includes('sn-c'));
    // A clause this client does not know, or a time it cannot read, keeps the server's sentence whole.
    for (const wake of [[{ kind: 'mail' }, { kind: 'later' }], [{ kind: 'time', at: 'soon' }], []]) {
        assert.equal(reasonText({ code: 'sleeping', text: 'Sleeping until x', wake }), 'Sleeping until x');
    }
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            'Sleeping until {what}': { text: 'Спит, пока {what}' },
            '“{name}” writes or finishes': { text: '«{name}» не напишет и не закончит' },
            '{a} or {b}': { text: '{a} или {b}' },
            [CODE_PREFIX + 'work.sleep.reviewer']: { text: 'не ответит ревьюер' } } });
        // A translation keeps the name as written and its own quotes; a clause it lacks stays the server's English.
        assert.equal(reasonText(SERVER_SLEEPS.task), 'Спит, пока «\u2068Draft the release notes\u2069» не напишет и не закончит');
        assert.equal(reasonText(SERVER_SLEEPS.reviewer), 'Спит, пока не ответит ревьюер');
        assert.equal(reasonText(SERVER_SLEEPS.task_and_time), `Спит, пока «\u2068Draft the release notes\u2069» не напишет и не закончит или ${clock(at)}`);
        assert.equal(reasonText(SERVER_SLEEPS.waited_task), `Спит, пока ${NOTES} finishes или a message arrives`);
    } finally { applyPayload(prior); }
});

test('a work named inside a waiting sentence stands in the product\'s quotes and in its own direction, whatever its script', () => {
    // Owner 27.11.2026: a title in another language never breaks the sentence around it (gateway/work_status.py, the twin).
    for (const name of ['Подготовить релиз', 'إعداد ملاحظات الإصدار', 'Release «7.12» notes']) {
        const said = reasonText({ code: 'sleeping', text: 'Sleeping until x', wake: [{ kind: 'task_or_writes', name }, { kind: 'task', name }] });
        assert.equal(said, `Sleeping until ${quoted(name)} writes or finishes or ${quoted(name)} finishes`, name);
        assert.equal(reasonText({ code: 'queued', text: 'x', behind: { task_id: 'h', name } }), `behind ${quoted(name)}`, name);
    }
    const counted = reasonText({ code: 'sleeping', text: 'Sleeping until x', wake: [{ kind: 'tasks', count: 3 }] });
    assert.doesNotMatch(counted, /[“”\u2068\u2069]/, 'a clause without a name adds neither');
});

test('a queued work says the work it stands behind by its name; its details give that id and the lane', () => {
    // Owner 21.11.2026 («5A»): the queue stays as it is; beside Queued a quiet line says behind which work it stands.
    const folder = work('queued_behind_folder', 1);
    assert.equal(folder.activity, 'queued');
    assert.equal(workRowView(folder).secondary, `behind ${quoted('Add Ollama support')}`);
    assert.ok(!workRowView(folder).secondary.includes('qh'), 'never by its id');
    assert.equal(behindWords(folder), 'qh keeps the folder /work/shared');
    // A retried holder and one whose queue row named nothing are named as their work reads in the list.
    assert.equal(workRowView(work('queued_behind_retry', 1)).secondary, `behind ${quoted('Add Ollama support')}`);
    assert.equal(workRowView(work('queued_behind_derived_name', 1)).secondary, `behind ${quoted('Add Ollama support')}`);
    // The message card's chip says the same line; its details give the id and the lane (no new control or style).
    assert.deepEqual([cardWorkView(folder)?.secondary, cardWorkView(folder)?.note],
        [`behind ${quoted('Add Ollama support')}`, 'qh keeps the folder /work/shared']);
    assert.equal(cardWorkView(work('queued_behind_unlisted'))?.note, undefined, 'no holder, no details line');
    // A holder the census does not list, an older payload, a non-queued work: no claim, no details line.
    const unlisted = work('queued_behind_unlisted');
    assert.deepEqual([workRowView(unlisted).secondary, behindWords(unlisted)], ['', '']);
    assert.equal(behindWords({ ...folder, activity: 'waiting' }), '');
    assert.equal(behindWords(null), '');
    assert.equal(reasonText({ code: 'queued', text: '' }), '');
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            'behind “{name}”': { text: 'за «{name}»' } } });
        assert.equal(workRowView(folder).secondary, 'за «\u2068Add Ollama support\u2069»', 'a translation keeps the name as written');
    } finally { applyPayload(prior); }
});

test('the words a Pause recorded follow its head for any declared author; only the head is translated', () => {
    const owner = { code: 'paused_by_owner', text: 'You paused it', since: '2026-10-17T15:00:00Z',
        by: { actor: 'owner', text: 'По прямому распоряжению Антона: stop the export', at: '2026-10-17T15:00:00Z' } };
    assert.equal(reasonText(owner), 'You paused it: По прямому распоряжению Антона: stop the export');
    assert.equal(workLine({ because: [owner] }), `You paused it: По прямому распоряжению Антона: stop the export · ${PRESSED}`);
    // The owner's own button records no words: as before.
    assert.equal(reasonText({ ...owner, by: { ...owner.by, text: '' } }), 'You paused it');
    assert.ok(!reasonText(owner).toLowerCase().includes('on your behalf'));
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            [CODE_PREFIX + 'work.because.paused_by_owner']: { text: 'Вы поставили на паузу' } } });
        assert.equal(reasonText(owner), 'Вы поставили на паузу: По прямому распоряжению Антона: stop the export');
    } finally { applyPayload(prior); }
});

test('a member is paused only where a confirmed work in any room says so', () => {
    const paused = stateOf('paused_by_owner', 1);  // another room's chat: the work still counts
    assert.equal(memberPaused(paused, 'o'), true);
    assert.equal(memberPaused(stateOf('working_call'), 'w'), false);
    assert.equal(memberPaused(paused, 'absent'), false);
    assert.equal(memberPaused(emptyWorkState(), 'o'), false);
    const unconfirmed = { episodes: new Map([['o', { ...work('paused_by_owner'), confirmed: false }]]) };
    assert.equal(memberPaused(unconfirmed, 'o'), false, 'an unconfirmed work proves nothing');
});

test('per-member expiry clears memberPaused and sets memberDeadlineExpired only from confirmed member state', () => {
    const expired = { code: 'deadline_expired', text: 'Deadline expired' };
    const paused = { code: 'paused_by_owner', text: 'You paused it' };
    const state = reconcileWorkState(emptyWorkState(), {
        supervisor_ready: true, works_complete: true, rooms: {},
        works: [{
            work_id: 'root', room: 2, confirmed: true, episode: { task_id: 'root', live: true },
            activity: 'paused', because: [expired, paused],
            members: {
                ids: ['root', 'healthy', 'unconfirmed-member', 'missing-confirmed'],
                states: {
                    root: { confirmed: true, activity: 'paused', because: [expired, paused] },
                    healthy: { confirmed: true, activity: 'paused', because: [paused] },
                    'unconfirmed-member': { confirmed: false, activity: 'paused', because: [expired] },
                    'missing-confirmed': { activity: 'paused', because: [expired] },
                },
            },
        }],
    }, 1);
    assert.deepEqual([memberPaused(state, 'root'), memberDeadlineExpired(state, 'root')], [false, true]);
    // Work-level expiry never leaks onto a sibling member whose own state is resumable paused.
    assert.deepEqual([memberPaused(state, 'healthy'), memberDeadlineExpired(state, 'healthy')], [true, false]);
    // Unconfirmed / unknown member states prove neither paused nor expired.
    assert.deepEqual([memberPaused(state, 'unconfirmed-member'), memberDeadlineExpired(state, 'unconfirmed-member')], [false, false]);
    assert.equal(memberDeadlineExpired(state, 'missing-confirmed'), false);
    assert.deepEqual([memberPaused(state, 'absent'), memberDeadlineExpired(state, 'absent')], [false, false]);
    // A confirmed expired member survives an unrelated unknown sibling making the aggregate work unconfirmed.
    const mixedBody = {
        supervisor_ready: true, works_complete: true, rooms: {},
        works: [{
            work_id: 'mixed', room: 2, confirmed: false, episode: { task_id: 'mixed', live: true },
            activity: 'unknown', because: [],
            members: {
                ids: ['mixed', 'expired-helper', 'unknown-sibling', 'healthy-helper'],
                states: {
                    mixed: { confirmed: true, activity: 'paused', because: [paused] },
                    'expired-helper': { confirmed: true, activity: 'paused', because: [expired, paused] },
                    'unknown-sibling': { confirmed: false, activity: 'unknown', because: [] },
                    'healthy-helper': { confirmed: true, activity: 'paused', because: [paused] },
                },
            },
        }],
    };
    const mixed = reconcileWorkState(emptyWorkState(), mixedBody, 1);
    assert.equal(memberDeadlineExpired(mixed, 'expired-helper'), true);
    assert.equal(memberDeadlineExpired(mixed, 'unknown-sibling'), false);
    assert.equal(memberDeadlineExpired(mixed, 'healthy-helper'), false);
    // Disconnected, unready, partial-omitted, synthetic-without-memberStates or failed reads never carry stale expiry.
    assert.equal(memberDeadlineExpired(reconcileWorkState(mixed, mixedBody, 1, false), 'expired-helper'), false);
    assert.equal(memberDeadlineExpired(reconcileWorkState(mixed, { ...mixedBody, supervisor_ready: false }, 1, true), 'expired-helper'), false);
    assert.equal(memberDeadlineExpired(reconcileWorkState(mixed, { supervisor_ready: true, works_complete: false, rooms: {}, works: [] }, 1, true), 'expired-helper'), false);
    const unconfirmedWork = { episodes: new Map([['root', { ...state.episodes.get('root'), confirmed: false }]]) };
    assert.deepEqual([memberPaused(unconfirmedWork, 'root'), memberDeadlineExpired(unconfirmedWork, 'root')], [false, false]);
    const failedRead = reconcileWorkState(mixed, null, 1, true);
    assert.deepEqual([memberPaused(failedRead, 'expired-helper'), memberDeadlineExpired(failedRead, 'expired-helper')], [false, false]);
    assert.deepEqual([memberPaused(reconcileWorkState(state, null, 1, true), 'healthy'), memberDeadlineExpired(reconcileWorkState(state, null, 1, true), 'healthy')], [false, false]);

    // indexDeadlineExpired matches per-source authority independently of Close tokens.
    const indexed = indexDeadlineExpired({
        active_chat_activities: [{ activity_id: 'act-exp', deadline_expired: true }, { activity_id: 'act-close-only', close_expired: { action: 'close', target: 'act-close-only', close_expired: 'a'.repeat(64) } }],
        main_attention: [{ task_id: 'attn-exp', attention_reason: 'deadline_expired' }],
        works: [
            ...mixedBody.works,
            { work_id: 'ep-exp', room: 1, confirmed: true, episode: { task_id: 'ep-exp', live: true }, activity: 'paused', because: [expired] },
            { work_id: 'ep-unconf', room: 1, confirmed: false, episode: { task_id: 'ep-unconf', live: true }, activity: 'paused', because: [expired] },
        ],
    });
    assert.deepEqual([...indexed].sort(), ['act-exp', 'attn-exp', 'ep-exp', 'expired-helper']);
});

test('controls group by action with exact targets; Resume is a button, a pending Stop leaves its escalation', () => {
    const running = workControls(work('working_call'));
    assert.deepEqual(workMenuActions(running), [ACTION_FINALIZE, ACTION_HURRY, ACTION_PAUSE, ACTION_STOP_NOW]);
    assert.deepEqual(workMenuActions(running, { cancelPending: true }), [ACTION_STOP_NOW]);
    const paused = workControls(work('paused_by_owner'));
    assert.equal(paused.resume, 'o');
    assert.deepEqual(workMenuActions(paused), [ACTION_STOP_NOW], 'Resume stands as its own button');
    assert.deepEqual(workMenuActions(paused, { resume: true }), [ACTION_RESUME, ACTION_STOP_NOW]);
    assert.deepEqual(workMenuActions(workControls(work('direct_question'))), [ACTION_PAUSE, ACTION_STOP_NOW],
        'a direct turn waiting for its answer can be paused and stopped, as its doors take it');
    assert.deepEqual(workControls({ controls: [{ action: 'teleport', target: 'x' }, { action: 'stop', target: '' }] }),
        { stop: [], stopEarlier: [], pause: '', resume: '', hurry: '', wrapUp: '', model: '' }, 'unknown or targetless actions are not offered');
    assert.equal(workControls({ controls: [{ action: 'model', target: 't1' }] }).model, 't1', 'the model control names its task');
    assert.equal(running.model, '', 'a work the server offers no model control for has none');
    assert.deepEqual([...resumeTargets(body('paused_by_owner'))], ['o']);
    assert.deepEqual([...resumeTargets(body('held_continue'))], [], 'a held Continue is never resumed by the owner');
});

test('a card menu reads its work, else its own task controls without Resume', () => {
    const state = stateOf('paused_by_owner');
    assert.deepEqual(cardMenuActions(state, { groupId: 'o' }), [ACTION_STOP_NOW]);
    assert.equal(cardControls(state, 'o').resume, true);
    assert.deepEqual(cardMenuActions(state, { groupId: 'loose' }, { phase: 'budget_paused' }), [ACTION_STOP_NOW]);
    assert.deepEqual(cardMenuActions(state, { groupId: 'loose' }, { phase: 'working' }),
        [ACTION_FINALIZE, ACTION_HURRY, ACTION_PAUSE, ACTION_STOP_NOW]);
    assert.equal(cardControls(state, 'loose').resume, false);
});

test('a released answered tree selects helpers individually, never through its work Resume', () => {
    const held = { ...work('helper_after_parent'), controls: [
        { action: 'stop', target: 'p', scope: 'cascade' },
        { action: 'resume', target: 'child-a', scope: 'single' },
        { action: 'resume', target: 'child-b', scope: 'single' },
    ] };
    assert.equal(workControls(held).resume, '', 'a work press must not choose the first helper');
    assert.deepEqual([...resumeTargets({ works: [held] })], ['child-a', 'child-b']);
});

test('a nonexecuting pause offers Resume and says the unresolved model request beside Paused', () => {
    const paused = work('paused_model_handoff');
    assert.equal(workRowView(paused).word, 'Paused');
    assert.equal(workControls(paused).resume, 'mh');
    assert.equal(paused.live, false);
    assert.match(workLine(paused), /a model request has no recorded result/);
});

test('Activity reads each member from the server, so only an executing helper says Pausing', () => {
    const data = body('pausing_with_queued_helper');
    assert.equal(workRowView(memberState(data, 'pc-new')).word, 'Paused');
    assert.equal(workRowView(memberState(data, 'pc-run')).word, 'Pausing…');
    const partial = { ...data, works: data.works.map(work => ({ ...work, confirmed: false })) };
    assert.equal(workRowView(memberState(partial, 'pc-new')).word, 'Paused', 'the member itself was confirmed');
    assert.equal(memberState(data, 'absent'), null);
    const sleeping = memberState(body('sleeping'), work('sleeping').episode.task_id);
    assert.equal(workRowView(sleeping).word, 'Waiting');
    assert.equal(workLine(sleeping), 'Sleeping until it is woken');
});

test('a parent that finished while its helper works keeps the Stop its work offers; an ended work offering nothing gives none', () => {
    const helper = stateOf('helper_after_parent');
    assert.equal(work('helper_after_parent').episode.live, false, 'the server says the parent\'s episode ended');
    const card = cardControls(helper, 'p');
    assert.deepEqual([card.menu, card.resume, card.work?.work_id], [true, false, 'p']);
    assert.deepEqual(cardMenuActions(helper, { groupId: 'p' }), [ACTION_PAUSE, ACTION_STOP_NOW]);
    // An ended work that offers nothing (the server may also offer its open runs' Stop) gives none:
    // the card keeps its own controls.
    const ended = stateOf('ended_with_runs', 42, { works: [{ ...work('ended_with_runs'), controls: [] }] });
    const runs = cardControls(ended, 'r');
    assert.deepEqual([runs.menu, runs.resume, runs.work], [false, false, null]);
});

test('the grouped Stop reaches every target in order and says one combined result', async () => {
    const asked = [], toasts = [];
    const ok = await requestStopAll(['c', 'p', 'c', ''], ACTION_STOP_NOW, {
        stopOne: async (target, action) => { asked.push([target, action]); },
        toast: (...args) => toasts.push(args) });
    assert.equal(ok, true);
    assert.deepEqual(asked, [['c', ACTION_STOP_NOW], ['p', ACTION_STOP_NOW]]);
    assert.deepEqual(toasts, []);
    const failing = await requestStopAll(['c', 'p'], ACTION_STOP_NOW, {
        stopOne: async (target) => { if (target === 'p') throw Object.assign(new Error('busy'), { status: 409 }); },
        toast: (...args) => toasts.push(args) });
    assert.equal(failing, false);
    assert.deepEqual(toasts, [['Stop failed for 1 of 2 parts of this work: busy', 'error']]);
    toasts.length = 0;
    // A target that already ended is settled, not a failure.
    assert.equal(await requestStopAll(['gone'], ACTION_STOP_NOW, {
        stopOne: async () => { throw Object.assign(new Error('missing'), { status: 404 }); },
        toast: (...args) => toasts.push(args) }), true);
    assert.deepEqual(toasts, []);
});

test('an incomplete body keeps what it omitted, unconfirmed and without controls; only a complete one clears', () => {
    const seen = stateOf('held_continue');
    const partial = reconcileWorkState(seen, { supervisor_ready: true, works: [], rooms: {}, works_complete: false }, 42);
    assert.equal(partial.complete, false);
    assert.deepEqual(partial.works.map((item) => [item.work_id, item.activity, item.confirmed, item.controls.length, item.mark]),
        [['p', 'unknown', false, 0, 'ring']]);
    assert.deepEqual(['word', 'tone', 'mark'].map((key) => workRowView(partial.works[0])[key]),
        ['Activity unconfirmed', 'unknown', 'ring'], 'what an incomplete body omitted is a ring, never moving work');
    assert.deepEqual([partial.room.activity, partial.room.mark, roomStatusView(partial).text], ['unknown', 'ring', 'Activity unconfirmed']);
    // What still ran beside an omitted work is no longer confirmed either: its line goes with its controls.
    const runs = stateOf('ended_with_runs');
    assert.equal(workRowView(runs.works[0]).secondary, '2 external runs still working');
    const omitted = reconcileWorkState(runs, { supervisor_ready: true, works: [], rooms: {}, works_complete: false }, 42);
    assert.deepEqual([omitted.works[0].tails, omitted.works[0].live, workRowView(omitted.works[0]).secondary], [[], false, '']);
    // Not ready, or read over a closed socket: no absence is proved either.
    assert.equal(reconcileWorkState(seen, { ...body('held_continue'), works: [], rooms: {}, supervisor_ready: false }, 42).works.length, 1);
    assert.equal(reconcileWorkState(seen, { ...body('held_continue'), works: [], rooms: {} }, 42, false).works.length, 1);
    const cleared = reconcileWorkState(partial, { supervisor_ready: true, works: [], rooms: {}, works_complete: true }, 42);
    assert.deepEqual([cleared.works.length, cleared.room.activity, roomStatusView(cleared).text], [0, 'idle', 'Online']);
    for (const missing of [null, { active_chat_activities: [] }]) {
        const gap = reconcileWorkState(seen, missing, 42);
        assert.equal(gap.room, seen.room);
        assert.equal(gap.episodes, seen.episodes);
        assert.equal(gap.memberStates.size, 0);
    }
    // Nothing seen before and nothing listed: the room is quiet, never invented work.
    assert.equal(roomStatusView(reconcileWorkState(emptyWorkState(), { works: [], works_complete: false }, 42)).text, 'Online');
});

test('a question row\'s facts live in the reconciled state with the turn item that makes the row', () => {
    const item = { kind: 'open_question', task_id: 't', quiz_id: 'q' };
    const row = { task_id: 't', quiz_id: 'q', quiz_state: 'open', question: 'Which format?' };
    const read = (turn, questions) => ({ supervisor_ready: true, works: [], works_complete: true,
        rooms: { 42: { ...room('idle'), turn, amber: turn.length > 0 } }, current_questions: questions });
    const first = reconcileWorkState(emptyWorkState(), read([item], [row, { task_id: 'other', quiz_id: 'q' }]), 42);
    assert.deepEqual([...first.questions], [['t:q', row]], 'only the rows of this room\'s open questions');
    // Listed again without its row: the row it came with stays; a failed read changes nothing.
    const kept = reconcileWorkState(first, read([item], []), 42);
    assert.equal(kept.questions.get('t:q'), row);
    assert.equal(reconcileWorkState(kept, null, 42).questions.get('t:q'), row);
    const answered = { ...row, quiz_state: 'answered' };
    assert.equal(reconcileWorkState(kept, read([item], [answered]), 42).questions.get('t:q'), answered);
    // Its item gone, its row goes too.
    assert.equal(reconcileWorkState(kept, read([], [row]), 42).questions.size, 0);
});

test('a room reads only its own works; every room feeds the card index and the member ids', () => {
    const merged = { supervisor_ready: true, works_complete: true,
        works: [...CASES.held_continue.works, ...CASES.direct_question.works],
        rooms: { ...CASES.held_continue.rooms, ...CASES.direct_question.rooms },
        active_chat_activities: [{ activity_id: 'c', task_attempt: 2 }] };
    const main = reconcileWorkState(emptyWorkState(), merged, 1);
    assert.deepEqual(main.works.map((item) => item.work_id), ['d']);
    assert.equal(main.room.activity, 'waiting');
    // A Main portal's work runs in its Project: its card still finds that work.
    assert.equal(main.episodes.get('c').work_id, 'p');
    assert.deepEqual([...main.members].sort(), ['c', 'd', 'h0', 'h1', 'h2']);
    assert.equal(main.attempts.get('c'), 2);
    assert.equal(reconcileWorkState(emptyWorkState(), merged, 42).works[0].work_id, 'p');
});

test('a work card says its work\'s word alone, its line beside it; plain running, finalizing and unconfirmed work keep their own', () => {
    const view = (name, index = 0) => cardWorkView(work(name, index));
    const said = (name, index = 0) => [view(name, index).text, view(name, index).secondary];
    assert.deepEqual([...said('paused_by_owner'), view('paused_by_owner').classes], ['Paused', `You paused it · ${PRESSED}`, 'paused']);
    assert.deepEqual(said('paused_by_mind'), ['Paused', 'Ouroboros paused it: pause before the update you asked for']);
    assert.deepEqual(said('paused_unattributed'), ['Paused', '']);
    assert.deepEqual([...said('spending_limit'), view('spending_limit').classes], ['Paused', 'Spending limit reached', 'warn']);
    assert.deepEqual(said('sleeping'), ['Waiting', 'Sleeping until it is woken']);
    assert.deepEqual(said('model_access'), ['Waiting', 'The model needs you: sign in or restore access']);
    assert.deepEqual([...said('queued_and_pausing', 0), view('queued_and_pausing', 0).tone],
        ['Pausing…', `You paused it · ${PRESSED}`, 'neutral']);
    assert.deepEqual(said('paused_review_finishing'), ['Paused', `You paused it · ${PRESSED} · Review work finishing`]);
    assert.equal(view('working_call'), null, 'its own model-call words already say Sending');
    assert.equal(view('finalizing_failed'), null, 'its outcome beside Finalizing… is its own');
    assert.equal(view('unknown'), null);
    assert.equal(view('unconfirmed_run'), null, 'unconfirmed work keeps the card\'s own words');
    assert.equal(view('ended_with_runs'), null, 'an ended episode keeps its own outcome');
    // Plain running work says its own word too once something runs beside it: the line names what.
    const helper = { kind: 'helper', state: 'live', code: 'helpers_running', text: '1 subagent still working', count: 1, ids: ['h'] };
    const busy = cardWorkView({ ...work('working_call'), tails: [helper] });
    assert.deepEqual([busy.text, busy.secondary, busy.tone, busy.waiting], ['Sending', '1 subagent still working', 'live', false]);
    // Its exact model call still explains that word in the card's details, never another word.
    const sending = { groupId: 'w', censusPhase: 'working', modelActivity: { phase: 'awaiting_response' }, workView: busy,
        workLook: { mark: 'moving', owner: false } };
    assert.equal(desiredLiveCardPhase(sending).detail, 'Sending request / waiting for response');
    assert.equal(desiredLiveCardPhase({ ...sending, modelActivity: { phase: 'queued' } }).detail, undefined);
    // The chip presenter takes the view, but a disconnected card still says Activity unconfirmed.
    const workView = view('paused_by_owner');
    assert.deepEqual(['text', 'secondary', 'className'].map((key) => taskActivityPresentation({ phase: 'budget_paused', workView })[key]),
        ['Paused', `You paused it · ${PRESSED}`, 'chat-live-phase paused']);
    assert.equal(taskActivityPresentation({ phase: 'unknown', workView }).text, 'Activity unconfirmed');
    const records = new Map([['o', { groupId: 'o' }], ['child', { groupId: 'child', isSubagent: true }]]);
    assert.equal(applyCardWorkViews(records, stateOf('paused_by_owner')), true);
    assert.equal(records.get('o').workView.text, 'Paused');
    assert.deepEqual(records.get('o').workLook, { mark: 'pause', owner: false }, 'the work\'s own shape, nobody\'s move');
    assert.equal(records.get('child').workView.text, 'Activity unconfirmed', 'the parent cannot speak for a missing member');
    assert.equal(applyCardWorkViews(records, stateOf('paused_by_owner')), false, 'an equal view is no change');
});

test('a dictionary updates the current card view without replaying its control state or reviving a dropped view', () => {
    const prior = currentPayload(), record = { groupId: 'o' };
    applyCardWorkViews([record], stateOf('paused_by_owner'));
    assert.equal(record.workView.text, 'Paused');
    try {
        applyPayload({ language: 'ru', entries: { 'code:task.chip.paused': { text: 'Пауза' } } });
        withPassiveLookups(() => resayCardWorkView(record));
        assert.equal(record.workView.text, 'Пауза');
        assert.deepEqual(record.workLook, { mark: 'pause', owner: false });
        assert.deepEqual(pendingMisses(), []);
        record.workLook = record.workView = null;
        withPassiveLookups(() => resayCardWorkView(record));
        assert.equal(record.workView, null);
    } finally { applyPayload(prior); }
});

test('member confirmation, finalization and Stop each belong to the addressed card', () => {
    const body = CASES.paused_by_owner;
    const parent = body.works[0];
    const { mark, ...legacy } = parent.members.states.o;
    const record = { groupId: 'nested', isSubagent: true };
    const read = (member, requestedAt = Infinity) => {
        const work = { ...parent, confirmed: false, members: { ids: ['nested'], states: { nested: member } } };
        const state = reconcileWorkState(emptyWorkState(), { works: [work], works_complete: false }, 42, true, requestedAt);
        applyCardWorkViews([record], state);
        return desiredLiveCardPhase(record);
    };
    assert.equal(read(legacy).mark, mark, 'older member states still name their own activity');
    assert.equal(read(legacy).text, 'Paused', 'another member may make the work incomplete');
    // An older read against a newer live frame: only a frame the card agreed with outranks it, and only its silence.
    const silent = (requestedAt) => {
        const work = { ...parent, confirmed: false, members: { ids: ['nested'], states: {} } };
        applyCardWorkViews([record], reconcileWorkState(emptyWorkState(), { works: [work], works_complete: false }, 42, true, requestedAt));
        return desiredLiveCardPhase(record).text;
    };
    const frame = (at) => { if (observeChildPhase(record, 'working')) record.livePhaseAt = at; };
    record.lastLiveObservedAt = 20;  // any frame bars absence; it decides no phase
    assert.equal(read({ ...legacy, activity: 'queued' }, 19).text, 'Queued', 'an older read\'s explicit state applies');
    frame(20);
    assert.equal(desiredLiveCardPhase(record).text, 'Queued', 'a recorded hold ignores a working frame');
    assert.equal(silent(19), 'Activity unconfirmed', 'so that frame outranks no read');
    frame(30);
    assert.equal(desiredLiveCardPhase(record).text, 'Working', 'an unconfirmed card takes the frame\'s phase');
    assert.equal(silent(29), 'Working', 'a read begun before that frame says nothing against it');
    assert.equal(silent(31), 'Activity unconfirmed', 'a read begun after it speaks for the child');
    frame(40);
    const seen = reconcileWorkState(emptyWorkState(), { works: [{ ...parent, confirmed: false,
        members: { ids: ['nested'], states: { nested: legacy } } }], works_complete: false }, 42, true, 35);
    applyCardWorkViews([record], reconcileWorkState(seen, null, 42, true, 35));
    assert.equal(desiredLiveCardPhase(record).text, 'Activity unconfirmed', 'a failed read is never outranked');
    assert.deepEqual([read({ ...legacy, confirmed: false }).text, record.workLook.mark], ['Activity unconfirmed', 'ring']);
    record.observedOutcome = 'error';
    const closing = read({ ...legacy, activity: 'working', transition: 'finalizing', because: [], mark: 'moving' });
    assert.deepEqual([closing.text, closing.secondary], ['Failed', 'Finalizing…']);
    record.finalizingHold = true;
    const finalizing = read(legacy);
    assert.deepEqual([finalizing.text, finalizing.secondary], ['Failed', 'Finalizing…']);
    record.cancelPendingPolicy = 'immediate';
    assert.equal(read(legacy).text, 'Cancelling…');
});

test('a failed read speaks once a body spoke the member contract; a promoted shell follows the same rule', () => {
    const parent = CASES.paused_by_owner.works[0];
    const queued = { activity: 'queued', transition: 'none', call: '', release: 'self', live: false, confirmed: true,
        turn: [], because: [], tails: [], mark: 'still' };
    const read = (states, requestedAt) => reconcileWorkState(emptyWorkState(), { works: [{ ...parent, confirmed: false,
        members: { ids: ['shell'], states } }], works_complete: false }, 42, true, requestedAt);
    const before = emptyWorkState();
    assert.equal(reconcileWorkState(before, null, 42, true, 5), before, 'before any body spoke the contract a failure changes nothing');
    const failed = reconcileWorkState(read({}, 5), null, 42, true, 10);
    assert.deepEqual([failed.memberReadFailed, failed.memberReadAt, failed.memberStates.size], [true, 10, 0],
        'an empty member map is a body that spoke the contract');
    // Frames reached a root-shaped card at 20, before its lineage; it kept a root's look.
    const promoted = (state) => {
        const record = { groupId: 'shell', isSubagent: true, livePhaseAt: 20, workView: { phase: 'paused', text: 'Paused' },
            workLook: { mark: 'pause', owner: true } };
        promoteChildCard(record, state);
        return record;
    };
    const silent = promoted(read({}, 10));
    assert.deepEqual([desiredLiveCardPhase(silent).text, silent.workView, silent.workLook], ['Working', null, null],
        'an older silent read keeps the live phase and none of the root look');
    assert.equal(desiredLiveCardPhase(promoted(read({ shell: queued }, 10))).text, 'Queued', 'a recorded hold applies');
    assert.equal(desiredLiveCardPhase(promoted(read({}, 30))).text, 'Activity unconfirmed', 'a read begun after the frame speaks');
    assert.equal(desiredLiveCardPhase(promoted(reconcileWorkState(read({ shell: queued }, 5), null, 42, true, 10))).text,
        'Activity unconfirmed', 'a failed read applies');
});

// The work's look reaches its card apart from the word: a running parent whose helper waits for the owner keeps
// its own live word and its moving dots in the owner's hue (the server takes the turn from every member), and the
// look survives the card's outcome, its record adapter and its painter (docs/DESIGN.md "Status marks").
test('a work card keeps its work\'s look beside its own words: the owner\'s hue reaches a running parent', () => {
    const parent = structuredClone(CASES.working_call.works[0]);
    assert.equal(cardWorkView(parent), null, 'plain running work keeps the card\'s own words');
    parent.turn = [{ kind: 'question', task_id: 'helper', quiz_id: 'q1' }];
    const body = { supervisor_ready: true, works_complete: true, works: [parent], rooms: {} };
    const state = reconcileWorkState(emptyWorkState(), body, 42);
    const record = { groupId: parent.episode.task_id };
    assert.equal(applyCardWorkViews(new Map([['w', record]]), state), true);
    assert.deepEqual([record.workView, record.workLook],
        [null, { mark: 'moving', owner: true, note: 'A question waits for your answer' }]);
    const view = desiredLiveCardPhase(record);
    assert.deepEqual([view.text, view.tone, view.owner, view.mark], ['Working', 'live', true, 'moving']);
    // The outcome owns the chip while its work finalizes; the owner's move keeps its hue.
    const late = desiredLiveCardPhase({ ...record, finalizingHold: true, observedOutcome: 'done' });
    assert.deepEqual([late.text, late.tone, late.owner, late.secondary], ['Done', 'ok', true, 'Finalizing…']);
    // The work's own word that is the owner's move takes the amber body too.
    const limit = structuredClone(CASES.spending_limit.works[0]);
    const waits = { ...record, workView: cardWorkView(limit), workLook: { mark: limit.mark, owner: limit.turn.length > 0 } };
    assert.deepEqual(['text', 'secondary', 'tone', 'owner'].map((key) => desiredLiveCardPhase(waits)[key]),
        ['Paused', 'Spending limit reached', 'owner', true]);
    // A turn the body lists is a fact even when another member could not be confirmed: the owner's hue stays.
    const partial = { ...parent, confirmed: false };
    const read = reconcileWorkState(emptyWorkState(), { ...body, works_complete: false, works: [partial] }, 42);
    applyCardWorkViews(new Map([['w', record]]), read);
    assert.deepEqual([record.workView, record.workLook],
        [null, { mark: 'moving', owner: true, note: 'A question waits for your answer' }]);
    assert.deepEqual([desiredLiveCardPhase(record).text, desiredLiveCardPhase(record).owner], ['Working', true]);
    // A work an incomplete body omitted proves nothing: no look, so the card's own words and shape stand.
    const kept = reconcileWorkState(state, { supervisor_ready: true, works_complete: false, works: [], rooms: {} }, 42);
    applyCardWorkViews(new Map([['w', record]]), kept);
    assert.deepEqual([record.workView, record.workLook], [null, null]);
    assert.equal(desiredLiveCardPhase(record).owner, false);
});

test('a card chip names what its work\'s turn holds as the room\'s note does, by one rule', () => {
    const open = { kind: 'open_question', task_id: 'w', quiz_id: 'q' };
    const turns = { unanswered: [open], delivery: [{ ...open, code: 'delivery_unknown' }],
        action: [open, { kind: 'action', task_id: 'w' }], question: [{ kind: 'question', task_id: 'w', quiz_id: 'q' }] };
    for (const [kind, turn] of Object.entries(turns)) {
        const parent = { ...structuredClone(CASES.working_call.works[0]), turn };
        const record = { groupId: parent.episode.task_id };
        applyCardWorkViews(new Map([['w', record]]), reconcileWorkState(emptyWorkState(),
            { supervisor_ready: true, works_complete: true, works: [parent], rooms: {} }, 42));
        // The chip's name and the room's note say the same thing for the same turn.
        assert.equal(record.workLook.note, amberNote(roomAmber(room('working', { turn }))), kind);
        assert.equal(desiredLiveCardPhase(record).ownerNote, record.workLook.note, kind);
    }
    assert.equal(amberNote(roomAmber(room('working', { turn: turns.unanswered }))), 'An unanswered question is here');
    // Nothing waits: no note.
    const quiet = { groupId: CASES.working_call.works[0].episode.task_id };
    applyCardWorkViews(new Map([['w', quiet]]), reconcileWorkState(emptyWorkState(), body('working_call'), 42));
    assert.equal(quiet.workLook?.note, undefined);
});

test('a census pause says its word alone; only the reviews a settled Pause lets finish stand beside it', () => {
    for (const cause of ['budget', 'restart', 'authority', 'owner', 'future-cause', '']) {
        assert.equal(pausePhaseLabel('budget_paused', cause), 'Paused', cause);
        assert.equal(pausePhaseLabel('budget_pausing', cause), 'Pausing…', cause);
    }
    assert.equal(pausePhaseLabel('budget_paused', 'sleep'), 'Waiting', 'a cold sleep waits: it goes on by itself');
    const census = (row) => censusTaskPhase({ activity_id: 't', ...row });
    const finishing = census({ phase: 'budget_paused', pause_cause: 'owner', finishing_reviews: true });
    assert.deepEqual([finishing.text, finishing.secondary], ['Paused', 'Review work finishing']);
    assert.equal(census({ phase: 'budget_paused', pause_cause: 'owner' }).secondary, undefined);
    assert.equal(census({ phase: 'budget_pausing', pause_cause: 'owner', finishing_reviews: true }).secondary, undefined,
        'only a settled Pause names the reviews it lets finish');
});

// Every work the server can project (each case of the shared fixture): the chip and the row say the work's word alone,
// never joined with a reason, and the line beside it carries the episode's own sentence and every tail's.
test('on every surface the word is the work\'s word alone and the line carries its reason and what still runs', () => {
    for (const [name, { works, rooms }] of Object.entries(CASES)) {
        for (const item of works) {
            const word = activityWord(item);
            const line = workLine(item);
            const reason = returnsOn(item) ? 'Monthly limit reached' : reasonText(item.because[0]);
            if (reason && reason !== word) assert.ok(line.startsWith(reason), `${name}: the episode's sentence leads the line`);
            // Helpers and external runs still working side by side are one sentence; every other tail says its own.
            const both = ['helpers_running', 'delegated_running'].every((code) => item.tails.some((tail) => tail.code === code));
            for (const tail of item.tails) {
                if (!(both && ['helpers_running', 'delegated_running'].includes(tail.code))) {
                    assert.ok(line.includes(reasonText(tail)), `${name}: ${tail.code} on the line`);
                }
            }
            if (both) assert.match(line, / and \d+ external runs? still working/, `${name}: said once`);
            const card = cardWorkView(item);
            if (card) assert.deepEqual([card.text, card.secondary], [word, line], `${name}: the card's chip and line`);
            const row = workRowView(item);
            if (!row.outcome) assert.deepEqual([row.word, row.secondary], [word, line], `${name}: the Shade row`);
            for (const said of [card?.text, row.word]) assert.ok(!said || !said.includes(' · '), `${name}: a word alone`);
        }
        for (const served of Object.values(rooms || {})) {
            // The room's line is that of the first work saying the room's own word, never another work's reason.
            const word = activityWord(served);
            const speaker = served.works.map((id) => works.find((item) => item.work_id === id))
                .find((item) => item && activityWord(item) === word);
            const sidebar = summarizeRoom(served, works);
            assert.equal(sidebar.label, [word, speaker ? workLine(speaker, word) : '', sidebar.note]
                .filter(Boolean).join(' · '), `${name}: the sidebar's name`);
        }
    }
});

// The owner's screenshot of 20.10: a Pause the owner pressed has settled while the review it launched still finishes.
test('a paused work whose review still finishes says Paused with its bars; the room moves while the review runs', () => {
    const state = stateOf('paused_review_finishing');
    const records = new Map([['rv', { groupId: 'rv' }]]);
    applyCardWorkViews(records, state);
    const card = desiredLiveCardPhase(records.get('rv'));
    assert.deepEqual([card.text, card.secondary, card.mark, card.tone, card.owner],
        ['Paused', `You paused it · ${PRESSED} · Review work finishing`, 'pause', 'neutral', false]);
    assert.equal(cardControls(state, 'rv').resume, true, 'its Resume stays beside it');
    const row = workRowView(state.works[0]);
    assert.deepEqual([row.word, row.secondary, row.mark], ['Paused', `You paused it · ${PRESSED} · Review work finishing`, 'pause']);
    const bar = roomStatusView(state);
    assert.deepEqual([bar.text, bar.mark], ['Paused', 'moving']);
    assert.equal(summarizeRoom(state.room, state.works).label, `Paused · You paused it · ${PRESSED} · Review work finishing`);
    // The review ends: the same work reads its plain Pause, the room stands still on its bars.
    const settled = structuredClone(CASES.paused_by_owner);
    const ended = reconcileWorkState(emptyWorkState(), { supervisor_ready: true, ...settled }, 42);
    assert.deepEqual([workRowView(ended.works[0]).secondary, roomStatusView(ended).mark], [`You paused it · ${PRESSED}`, 'pause']);
});

test('a work whose only remainder is a run nobody can confirm reads unconfirmed with its ring, and keeps its Stop', () => {
    const state = stateOf('unconfirmed_run');
    const row = workRowView(state.works[0]);
    assert.deepEqual([row.word, row.secondary, row.tone, row.mark], ['Activity unconfirmed', '1 external run may still be running', 'unknown', 'ring']);
    assert.deepEqual(workControls(state.works[0]).stop, ['x']);
    assert.equal(summarizeRoom(state.room, state.works).label, 'Activity unconfirmed · 1 external run may still be running');
});

test('a room never lends a newer work\'s Pause reason to the Working of the work that runs', () => {
    const state = stateOf('two_works_one_pausing');
    assert.deepEqual(state.room.works, ['wa', 'wb'], 'the newer, pausing work is listed first');
    assert.equal(summarizeRoom(state.room, state.works).label, 'Working');
    assert.equal(workLine(state.works.find((item) => item.work_id === 'wa')), `You paused it · ${PRESSED}`,
        'its own row still says its reason');
});

test('helpers and external runs still working side by side are said once; either alone keeps its sentence', () => {
    const tails = (helpers, runs) => [
        ...(helpers ? [{ code: 'helpers_running', kind: 'helper', state: 'live', count: helpers, text: 'h' }] : []),
        ...(runs ? [{ code: 'delegated_running', kind: 'run', state: 'live', count: runs, text: 'r' }] : []),
        { code: 'external_runs_unconfirmed', kind: 'run', state: 'unknown', count: 1, text: 'u' },
    ];
    const line = (helpers, runs) => workLine({ activity: 'working', transition: 'none', because: [], tails: tails(helpers, runs) });
    assert.equal(line(3, 2), '3 subagents and 2 external runs still working · 1 external run may still be running');
    assert.equal(line(1, 1), '1 subagent and 1 external run still working · 1 external run may still be running');
    assert.equal(line(2, 0), '2 subagents still working · 1 external run may still be running');
    assert.equal(line(0, 1), '1 external run still working · 1 external run may still be running');
});

test('the line\'s clock: the time today, the date as well on another day; seconds or an ISO instant; nothing without one', () => {
    // The chat's one compact clock (utils.js clockTime): the 24-hour day, whatever the device's own format, so a Pause's
    // time reads as the sidebar row's time and its menu's do beside it.
    const time = (date) => `${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`;
    const now = new Date();
    assert.equal(clock(now.getTime() / 1000), time(now));
    assert.equal(clock(now.toISOString()), time(now));
    assert.equal(clock(now.toISOString()), clockTime(now.getTime()), 'the shared clock, not a second one');
    const earlier = new Date(now.getTime() - 3 * 86400000);
    assert.notEqual(clock(earlier.toISOString()), time(earlier), 'another day is never read as today');
    assert.ok(clock(earlier.toISOString()).includes(time(earlier)));
    assert.equal(clock(earlier.getTime() / 1000), clock(earlier.toISOString()));
    for (const missing of ['', null, undefined, 0, 'not a time']) assert.equal(clock(missing), '', String(missing));
    // The owner's press is said with its time; no other reason gets one.
    assert.equal(workLine(work('paused_by_owner')), `You paused it · ${clock(work('paused_by_owner').because[0].since)}`);
    assert.equal(workLine(work('spending_limit')), 'Spending limit reached');
});

test('a recorded Stop says itself on the row and the card of a press no card saw, beside the word it still is', () => {
    const work = { activity: 'working', transition: 'none', call: '', confirmed: true, mark: 'moving', turn: [], tails: [],
        episode: { task_id: 'turn', live: true },
        because: [{ code: 'stop_requested', text: 'Stop requested: it ends at its next step' }] };
    const row = workRowView(work);
    assert.equal(row.word, 'Working');
    assert.equal(row.secondary, 'Stop requested: it ends at its next step');
    assert.equal(cardWorkView(work).secondary, 'Stop requested: it ends at its next step');
    // The owner's own press on a loaded card keeps its immediate word, and says nothing twice.
    assert.equal(workRowView(work, { stopping: 'immediate' }).word, 'Cancelling…');
    assert.equal(workRowView(work, { stopping: 'immediate' }).secondary, '');
    // Without the fact a working work's card keeps its own chip: nothing invents a Stop.
    assert.equal(cardWorkView({ ...work, because: [] }), null);
});

// #2380/#2411: a held work's latest refused Resume about the control holding it now, as the server sends it
// (work_stop.last_resume), rides last on its line, dated and naming who asked; its words explain the word in the
// card's details. It is never a control or the owner's turn, and a work an incomplete body omitted drops it with its
// line. The host's own refused start of a Continue whose earlier work settled is that Continue's reason instead.
test('a refused Resume is dated history at the end of the line, its words in the card\'s details', () => {
    const REFUSED = clock('2026-10-17T15:05:00Z');
    const owner = work('paused_resume_refused');
    const words = `Resume refused at ${REFUSED}: task h1 is queued to run; task h2 is queued to run`;
    assert.equal(workLine(owner), `You paused it · ${PRESSED} · Resume refused at ${REFUSED}`);
    assert.equal(resumeAttemptWords(owner.last_resume), words);
    const card = cardWorkView(owner);
    assert.deepEqual([card.text, card.secondary, card.note], ['Paused', workLine(owner), words]);
    const chip = taskActivityPresentation({ workView: card, work: { mark: owner.mark, owner: false } });
    assert.deepEqual([chip.text, chip.secondary, chip.note], ['Paused', workLine(owner), words]);
    assert.deepEqual(workControls(owner).resume, 'rr', 'the door\'s own Resume, unchanged');
    // Ouroboros's own refused Resume is said as its own, beside the app stop that still holds the work.
    const mind = work('saved_resume_refused');
    assert.equal(workLine(mind), `Saved when the app stopped · Resume by Ouroboros refused at ${REFUSED}`);
    assert.equal(workControls(mind).resume, 'sr');
    // A refusal about another, earlier Pause is no fact of this one: the server sends none.
    const earlier = work('paused_resume_refused_earlier');
    assert.deepEqual([earlier.last_resume, workLine(earlier), cardWorkView(earlier).note],
        [undefined, `You paused it · ${PRESSED}`, undefined]);
    for (const nothing of [null, {}, { at: 'not a time' }]) assert.equal(resumeAttemptClause(nothing), '');
    // An incomplete body that omits the work keeps it unconfirmed: no line, so no history on it either.
    const kept = reconcileWorkState(stateOf('paused_resume_refused'),
        { supervisor_ready: true, works: [], works_complete: false, rooms: {} }, 42);
    assert.deepEqual([kept.works[0].activity, workLine(kept.works[0]), cardWorkView(kept.works[0])], ['unknown', '', null]);
});

test('a refused Resume\'s words read in the install language by their exact text; a sentence the memory lacks stays English', () => {
    const prior = currentPayload();
    const attempt = (text) => ({ at: '2026-10-17T15:05:00Z', by: { actor: 'owner' }, error: 'e', text });
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            'Resume refused at {time}': { text: 'Resume отклонён в {time}' },
            'task h1 is queued to run': { text: 'задача h1 ждёт запуска' },
        } });
        // Its time is the chat's one clock, which says a day in the interface language as the sentence around it is
        // (utils.js clockTime), so it is read in that language too.
        const REFUSED = clock('2026-10-17T15:05:00Z');
        assert.equal(resumeAttemptWords(attempt('task h1 is queued to run')), `Resume отклонён в ${REFUSED}: задача h1 ждёт запуска`);
        assert.equal(resumeAttemptWords(attempt('  task h2 is queued to run ')), `Resume отклонён в ${REFUSED}: task h2 is queued to run`);
        assert.equal(resumeAttemptWords(attempt('')), `Resume отклонён в ${REFUSED}`);
        assert.equal(resumeAttemptWords({ text: 'task h1 is queued to run' }), '', 'no dated clause: nothing is said');
        assert.deepEqual(pendingMisses(), [], 'an untranslated recorded reason is never offered to the translation service');
    } finally { applyPayload(prior); }
});

test('a Continue whose own start was refused after its earlier work settled says so, waiting, with no Resume', () => {
    const REFUSED = clock('2026-10-17T15:05:00Z');
    const held = work('continue_start_refused');
    assert.equal(workRowView(held).word, 'Waiting');
    assert.equal(workLine(held), `Continue tries to start again by itself · Start refused at ${REFUSED}`);
    assert.equal(resumeAttemptWords(held.last_resume), `Start refused at ${REFUSED}: accounting unavailable`);
    assert.equal(cardWorkView(held).note, `Start refused at ${REFUSED}: accounting unavailable`);
    assert.equal(workControls(held).resume, '', 'it tries again by itself: no Resume is offered');
    assert.ok(!/earlier attempt's work is confirmed finished/.test(workLine(held)), 'never the stale wait');
});

test('a silent work says since when in its line; without a date it keeps the host sentence', () => {
    const at = Date.parse('2026-11-09T02:10:00Z') / 1000;
    const dated = reasonText({ code: 'no_progress', text: 'No recorded progress', since: at });
    assert.match(dated, /^No recorded progress since \S/);
    assert.ok(!dated.includes('undefined'));
    assert.equal(reasonText({ code: 'no_progress', text: 'No recorded progress' }), 'No recorded progress');
    assert.equal(workLine({ activity: 'working', because: [{ code: 'no_progress', text: 'No recorded progress', since: at }] }), dated);
});

test('A Project hold\'s other labels read the shared code as Telegram does and ask by their text; the code\'s own sentences keep their code', async () => {
    const hold = 'Waiting for Project verification', scope = 'Waiting for task scope verification',
        unconfirmed = 'Waiting: previous run unconfirmed', peer = "Waiting for the linked Ouroboros's answer";
    const unproven = 'Held: original Project not recorded', ending = 'Ending: its outcome is being recorded';
    const named = "Waiting for Mira Okafor's answer", room = 'Waiting for the room Atlas Nine';
    const shared = CODE_PREFIX + 'work.because.project_admission', peerCode = CODE_PREFIX + 'work.because.peer_answer';
    const held = (text) => reasonText({ code: 'project_admission', text });
    const three = () => [hold, scope, unconfirmed].map(held);
    const memory = (revision, entries) => applyPayload({ language: 'fr', english: false, revision, entries });
    const sent = [];
    const prior = currentPayload();
    setMissTransport((payload) => { sent.push(...payload.items); return Promise.resolve(null); });
    const asked = async () => { await flushMisses(); return sent.splice(0).map((item) => [item.key, item.context.source ?? '']).sort(); };
    try {
        memory(3, {});
        assert.deepEqual([...three(), reasonText({ code: 'peer_answer', text: peer })], [hold, scope, unconfirmed, peer]);
        assert.deepEqual([reasonText({ code: 'peer_answer', text: named }), held(room)], [named, room]);
        assert.deepEqual([held(unproven), held(ending)], [unproven, ending]);
        assert.deepEqual(await asked(), [[shared, hold], [peerCode, peer], [scope, ''], [unconfirmed, ''], [unproven, ''],
            [ending, '']].sort(),
            'the shared code only for its own sentence; never a code earlier clients invented, a name or a room');
        memory(4, { [shared]: { text: 'Vérification du Projet', provenance: 'generated', source: hold },
            [scope]: { text: 'Vérification de la portée', provenance: 'generated' } });
        assert.deepEqual(three(), ['Vérification du Projet', 'Vérification de la portée', unconfirmed],
            'a generated code translated another English: stale for these two');
        memory(5, { [shared]: { text: 'portée', provenance: 'generated', source: scope } });
        assert.deepEqual(three().slice(1), ['portée', unconfirmed], 'it answers exactly the English it translated');
        memory(6, { [shared]: { text: 'sans source', provenance: 'generated' } });
        assert.deepEqual(three().slice(1), [scope, unconfirmed], 'one without its source is no one\'s');
        memory(7, { [shared]: { text: '', provenance: 'imported' }, [unconfirmed]: { text: 'Lancement non confirmé', provenance: 'owner' } });
        assert.deepEqual(three(), ['', '', 'Lancement non confirmé'], 'an import\'s empty pin answers; the owner\'s exact words outrank it');
        memory(8, { [shared]: { text: 'En attente du Projet', provenance: 'owner' },
            [scope]: { text: 'Portée', provenance: 'owner' }, [unconfirmed]: { text: 'Non confirmé', provenance: 'generated' } });
        assert.equal(reasonText({ code: 'peer_answer', text: hold }), hold, 'another code does not make the same literal a label');
        assert.deepEqual(three(), ['En attente du Projet', 'En attente du Projet', 'En attente du Projet'], 'an equal or weaker hand leaves the code');
        assert.deepEqual((await asked()).filter(([key]) => key !== peerCode), []);
        memory(9, { [shared]: { text: 'Import commun', provenance: 'imported' }, [scope]: { text: '', provenance: 'owner' } });
        assert.equal(held(scope), '', 'a stronger empty exact pin wins');
        memory(10, { [CODE_PREFIX + 'work.because.project_admission_scope']: { text: 'ancienne', provenance: 'owner' } });
        assert.equal(held(scope), scope, 'an entry under a code no server defines is not read');
        applyPayload({ language: 'en', english: true, revision: 11, entries: {} });
        assert.deepEqual(three(), [hold, scope, unconfirmed]);
    } finally {
        setMissTransport(() => Promise.resolve(null));
        applyPayload(prior);
    }
});

test('a helper\'s offer changes with what it may do, never with a body that only moves its tokens, and not at all without a read', () => {
    const controls = (id = 'k') => [{ action: 'wrap_up', target: id }, { action: 'stop', target: id, scope: 'cascade' }];
    const stateWith = (extra) => reconcileWorkState(emptyWorkState(), { supervisor_ready: true, ...projection(1, [builtWork({ activity_id: 'r', chat_id: 1 },
        { members: { ids: ['r', 'k'], states: { k: { activity: 'working', confirmed: true, live: true, turn: [], because: [], tails: [], mark: 'moving', ...extra } } } })],
    room('working')) }, 1);
    const record = { groupId: 'k', isSubagent: true, root: {} }, records = new Map([['k', record]]);
    const offered = stateWith({ controls: controls(), usage: { total_tokens: 1 } });
    assert.deepEqual(workMenuActions(workControls(memberOffer(offered, record).work)), [ACTION_FINALIZE, ACTION_STOP_NOW]);
    assert.deepEqual(changedOffers(records, offered, stateWith({ controls: controls(), usage: { total_tokens: 2 } })), []);
    assert.deepEqual(changedOffers(records, offered, stateWith({ controls: controls().slice(1) })), [record]);
    assert.deepEqual(changedOffers(records, stateWith({}), offered), [record]);
    const gone = reconcileWorkState(offered, null, 1);
    assert.deepEqual([changedOffers(records, offered, gone), memberOffer(gone, record).work], [[record], undefined], 'a failed read offers nothing');
    for (const [why, extra, card] of [['an older server', {}, record], ['another task\'s control', { controls: controls('other') }, record],
        ['a door helpers do not have', { controls: [{ action: 'pause', target: 'k' }, { action: 'hurry', target: 'k' }] }, record],
        ['a member nobody confirms', { controls: controls(), confirmed: false }, record],
        ['an ended card', { controls: controls() }, { ...record, finished: true }], ['a task\'s own card', { controls: controls() }, { ...record, isSubagent: false }]]) {
        assert.equal(memberOffer(stateWith(extra), card).work, undefined, why);
    }
});
