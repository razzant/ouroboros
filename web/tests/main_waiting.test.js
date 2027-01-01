// Main's waiting navigator (docs/DESIGN.md "Project question mirror"): questions keep their
// place in the feed, a task that cannot continue without the owner is one System message there,
// and one amber pill in the composer row reaches whichever of them is off screen: a single one straight,
// several through the list its press opens.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ElementStub, installDom, nextFrame, restoreDom, walkCard } from './chat_dom_fixture.js';
import { shellStack } from './helpers/shell_stack.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { stampNodeTimestamp } from '../modules/chat_activity.js';
import { createChatInstance } from '../modules/chat.js';
import { createMainWaiting } from '../modules/main_waiting.js';
import { closeModelSheet } from '../modules/model_sheet.js';
import { createModelWaitController } from '../modules/model_wait.js';
import { createTaskResumeButton, resumeEligible, taskControlBusy } from '../modules/task_control_menu.js';
import { bindWorkPortal } from '../modules/work_portal.js';
import { resumeAttemptWords } from '../modules/work_status.js';
import { applyPayload, currentLanguage, currentPayload, pendingMisses } from '../modules/i18n.js';
import { dayHeading, formatMsgTime } from '../modules/utils.js';

const turn = () => new Promise(resolve => setTimeout(resolve, 0));
const setDictionary = payload => {
    const dom = globalThis.document;
    try { globalThis.document = undefined; applyPayload(payload); } finally { globalThis.document = dom; }
};
// Nothing of the task pending: no request awaits its answer, no Resume the read that reconciles it (the one registry).
const free = id => resumeEligible(id, () => true);
const find = (node, predicate) => predicate(node) ? node : node.children.reduce((found, child) => found || find(child, predicate), null);
const question = (id, patch = {}) => ({ task_id: 'task-1', quiz_id: id, project_id: 'project-1', project_chat_id: 12,
    project_name: 'Build', quiz_state: 'open', question: `Question ${id}?`, options: ['Yes', 'No'],
    ts: '2020-01-01T09:00:00Z', ...patch });
const action = (id, patch = {}) => ({ task_id: id, activity_id: id, project_id: 'build', project_name: 'Build',
    task_name: `Task ${id}`, phase: 'budget_paused', pause_cause: 'budget', can_resume: true, cancelable: true,
    attention_reason: 'budget', model_waits: {}, ...patch });
const census = ({ questions = [], actions = [], complete = true } = {}) => ({ current_questions: questions,
    current_questions_complete: complete, main_attention: actions, main_attention_complete: complete });
const wait = (id, patch = {}) => ({ wait_id: id, revision: 1, task_attempt: 1, state: 'waiting', reason: 'auth',
    role: 'main', model: 'openai::primary-test', refusal_code: 'api_key_auth', requires_owner_action: true, ...patch });
const access = (id, waits) => action(id, { phase: 'working', pause_cause: undefined, can_resume: false,
    attention_reason: 'model_access', model_waits: waits });

// The lookups main_waiting.js makes, answered the browser's way: descendants by class and data
// attributes (`.chat-quiz-card[data-task-id="t"][data-quiz-id="q"]`) and `closest('.chat-bubble')`.
function browserQueries(t) {
    const { querySelector, querySelectorAll, closest } = ElementStub.prototype;
    const parse = selector => selector.match(/^\.([\w-]+)((?:\[data-[\w-]+="[^"]*"\])*)$/);
    const matches = (node, [, name, attrs]) => node.classList.contains(name)
        && [...attrs.matchAll(/\[data-([\w-]+)="([^"]*)"\]/g)].every(([, key, value]) =>
            node.dataset[key.replace(/-([a-z])/g, (_all, char) => char.toUpperCase())] === value);
    ElementStub.prototype.querySelector = function(selector) {
        const parsed = parse(selector);
        if (!parsed) return querySelector.call(this, selector);
        for (const child of this.children) {
            if (matches(child, parsed)) return child;
            const nested = child.querySelector(selector);
            if (nested) return nested;
        }
        return null;
    };
    ElementStub.prototype.closest = function(selector) {
        const parsed = parse(selector);
        if (!parsed) return closest.call(this, selector);
        for (let node = this; node; node = node.parentElement) if (matches(node, parsed)) return node;
        return null;
    };
    // The wait editor disables all of its form controls with a list of tag selectors.
    ElementStub.prototype.querySelectorAll = function(selector) {
        if (!/^[a-z][\w-]*(?:\s*,\s*[a-z][\w-]*)+$/i.test(selector)) return querySelectorAll.call(this, selector);
        const tags = new Set(selector.split(',').map(tag => tag.trim().toUpperCase()));
        return querySelectorAll.call(this, '*').filter(node => tags.has(node.tagName));
    };
    t.after(() => Object.assign(ElementStub.prototype, { querySelector, querySelectorAll, closest }));
}

// Main as a browser lays it out: the feed spans 0..600 under a floating header that ends at 60
// and over the composer row that starts at 560, so the reading area is 60..560. Feed nodes are
// 200px tall, 1000px apart in time order (the timeline inserts by `data-ts`), and move up as the
// feed scrolls down. `CSS.escape` is the browser global the card lookup uses.
const ROW = 1000;
const box = (top, height) => ({ top, bottom: top + height, height, left: 0, right: 600, width: 600 });
function mainPage(t, { fetchImpl, observedQuestion = () => null, windowEvents = false, ...options } = {}) {
    browserQueries(t);
    const priorCss = globalThis.CSS;
    globalThis.CSS = { escape: value => String(value) };
    const env = installDom(fetchImpl, { windowEvents });
    document.body = env.mount;  // toasts from the task controls and the pill's list land here
    // The list floats over the page (model_sheet.js): a window to be placed in, and what the document hears while it stands.
    document.defaultView = { innerWidth: 1200, innerHeight: 800, getComputedStyle: () => ({ getPropertyValue: () => '' }),
        addEventListener() {}, removeEventListener() {} };
    const heard = new Map();
    document.addEventListener = (type, fn) => { heard.set(type, [...(heard.get(type) || []), fn]); };
    document.removeEventListener = (type, fn) => { heard.set(type, (heard.get(type) || []).filter(other => other !== fn)); };
    const happens = (type, event) => { for (const fn of heard.get(type) || []) fn({ type, preventDefault() {}, ...event }); };
    let waiting;
    t.after(() => {
        try { waiting?.destroy(); } finally { restoreDom(env.prior); globalThis.CSS = priorCss; }
    });
    const page = document.createElement('div');
    const header = document.createElement('div');
    header.className = 'chat-page-header';
    const feed = document.createElement('div');
    const toolbar = document.createElement('div');
    toolbar.className = 'chat-toolbar-row';
    toolbar.append(document.createElement('button'));  // the composer's own pills come first
    page.append(header, feed, toolbar);
    env.mount.append(page);
    header.getBoundingClientRect = () => box(0, 60);
    feed.getBoundingClientRect = () => box(0, 600);
    toolbar.getBoundingClientRect = () => box(560, 40);
    Object.defineProperty(feed, 'scrollHeight', { configurable: true, get: () => feed.children.length * ROW, set() {} });
    const insert = node => {
        const later = feed.children.find(el => Number(el.dataset.ts) > Number(node.dataset.ts));
        feed.insertBefore(node, later || null);
        node.getBoundingClientRect = () => box(feed.children.indexOf(node) * ROW - feed.scrollTop, 200);
        return true;
    };
    const message = ts => {
        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble';
        stampNodeTimestamp(bubble, ts);
        return bubble;
    };
    // A question's feed copy: the chat bubble around its card, whose question text takes focus.
    const card = row => {
        const bubble = message(row.ts);
        const quiz = document.createElement('div');
        quiz.className = 'chat-quiz-card';
        quiz.dataset.taskId = row.task_id;
        quiz.dataset.quizId = row.quiz_id;
        const text = document.createElement('div');
        text.className = 'chat-quiz-question';
        quiz.append(text);
        bubble.append(quiz);
        insert(bubble);
        return bubble;
    };
    const calls = { sync: [], connect: [], inserted: [], stamps: [], mounted: [], authority: [], revealed: [], addressed: [],
        reading: 0, scrolled: [] };
    // The reading owner's rest (chat_reading_position.js): its tasks run on `rest()`; a node is unseen outside 60..560.
    // `scroll`: the app's own move reported, with where the feed stands then.
    const rests = new Set();
    const reading = { claim: () => { calls.reading += 1; }, stick: true, scroll: () => { calls.scrolled.push(feed.scrollTop); },
        whenResting: task => { rests.add(task); return () => rests.delete(task); },
        unseen: node => { const rect = node.getBoundingClientRect(); return rect.bottom <= 60 || rect.top >= 560; } };
    const rest = () => { for (const task of [...rests]) { rests.delete(task); if (task() === false) rests.add(task); } };
    // The question owner's surface the navigator uses (chat_decision.js), recorded.
    const owner = { syncCurrentQuestions: (...args) => calls.sync.push(args), setConnected: value => calls.connect.push(value),
        appendQuestionPointer: (row, authority) => { calls.mounted.push(row); calls.authority.push(authority); card(row); return true; },
        addressQuestion: (taskId, quizId) => calls.addressed.push([taskId, quizId]), observedQuestion };
    waiting = createMainWaiting({ page, messagesDiv: feed, toolbar,
        insertMessageNode: node => { calls.inserted.push(node); return insert(node); },
        stampNodeTimestamp: (node, raw, opts) => { calls.stamps.push(raw); return stampNodeTimestamp(node, raw, opts); },
        decision: () => owner, reading: () => reading, ...options });
    const pill = toolbar.children.at(-1);
    const shown = () => pill.hidden ? null : {
        text: pill.querySelector('.chat-question-nav-count').textContent + pill.querySelector('.chat-question-nav-word').textContent,
        label: pill.getAttribute('aria-label'),
        down: pill.querySelector('.chat-question-nav-arrow').classList.contains('down'),
    };
    const scrollTo = top => { feed.scrollTop = top; for (const fn of feed.listeners.get('scroll') || []) fn(); };
    const click = node => Promise.all(node.listeners.get('click').map(fn => fn({ target: node })));
    const press = () => click(pill);
    // The list a press opens where several wait, as it is read: a day, or a row's title with what it needs under it.
    const sheet = () => find(env.mount, node => node.classList?.contains('waiting-sheet'));
    const rows = () => sheet()?.querySelectorAll('button') || [];
    const listed = () => sheet() && sheet().children[0].children.map(node => (node.tagName === 'P' ? node.textContent
        : [node.children[0].textContent, node.children[1].hidden ? '' : node.children[1].textContent]));
    const choose = async title => {
        if (!sheet()) await press();
        const row = rows().find(node => node.children[0].textContent === title);
        assert.ok(row, `the list has a row for ${title}: ${JSON.stringify(listed())}`);
        await click(row);
        assert.equal(sheet(), null, 'a press on a row closes the list');
    };
    const actionNode = id => find(feed, node => node.dataset.ownerAction === id);
    const filler = ts => insert(message(ts));
    return { env, page, feed, toolbar, waiting, pill, calls, card, filler, shown, scrollTo, press, sheet, rows, listed, choose,
        happens, actionNode, rest };
}

test('the pill is one of the composer pills: a button at the end of its row, hidden while nothing waits', t => {
    const main = mainPage(t);
    assert.equal(main.pill.tagName, 'BUTTON');
    assert.equal(main.pill.type, 'button');
    assert.ok(main.pill.classList.contains('chat-question-nav'));
    assert.ok(main.pill.classList.contains('ui-hit-area'), 'the waiting pill keeps the shared touch reach');
    assert.equal(main.toolbar.children.indexOf(main.pill), 1, 'after the row\'s own pills');
    assert.deepEqual(main.pill.children.map(node => node.className).filter(Boolean),
        ['chat-question-nav-glyph', 'chat-question-nav-count', 'chat-question-nav-word', 'chat-question-nav-arrow']);
    assert.equal(main.pill.hidden, true);
    main.waiting.snapshot(census());
    assert.equal(main.shown(), null, 'no question and no action: nothing to go to');
    main.waiting.snapshot(census({ questions: [question('q1')] }));
    assert.notEqual(main.shown(), null);
    main.waiting.snapshot(census());
    assert.equal(main.shown(), null);
});

test('a snapshot hands its questions to their owner with what it vouches for and its request time; none while disconnected', t => {
    const main = mainPage(t);
    const rows = [question('q1')];
    main.waiting.snapshot(census({ questions: rows }), 100);
    main.waiting.snapshot({ current_questions: rows }, 110);
    main.waiting.snapshot(null, 120);
    main.waiting.snapshot(census({ questions: rows }));
    assert.deepEqual(main.calls.sync.map(([sent, vouched, at]) => [sent, vouched('task-1', 'q1'), at]),
        [[rows, true, 100], [rows, false, 110], [[], false, 120], [rows, true, Infinity]]);
    main.waiting.setConnected(false);
    assert.deepEqual(main.calls.connect, [false], 'the question owner withdraws its forms with the socket');
    main.waiting.snapshot(census({ questions: [question('q2'), question('q3')], actions: [action('late')] }), 200);
    assert.equal(main.calls.sync.length, 4, 'a body read while the socket is down restores nothing');
    assert.equal(main.actionNode('late'), null);
    assert.equal(main.shown().text, '1 question', 'nor does it change what the pill counts');
    main.waiting.setConnected(true);
    assert.deepEqual(main.calls.connect, [false, true]);
    assert.equal(main.calls.sync.length, 4, 'reconnection alone is not a census');
    main.waiting.snapshot(census({ questions: [question('q2'), question('q3')], actions: [action('late')] }), 300);
    assert.equal(main.calls.sync.at(-1)[2], 300);
    assert.ok(main.actionNode('late'));
    assert.equal(main.shown().text, '3 waiting');
});

test('the pill counts unanswered questions and owner actions, in words that name them', t => {
    const main = mainPage(t);
    main.feed.scrollTop = 100 * ROW;  // reading far below: every message stays off screen
    const cases = [
        [{ questions: [question('q1')] }, '1 question', '1 unanswered: show the next question'],
        [{ questions: [question('q1'), question('q2')] }, '2 questions', '2 waiting for you: show the list'],
        [{ actions: [action('a1')] }, '1 action', '1 waiting for you: show the next one'],
        [{ actions: [action('a1'), action('a2')] }, '2 actions', '2 waiting for you: show the list'],
        [{ questions: [question('q1'), question('q2')], actions: [action('a1')] }, '3 waiting', '3 waiting for you: show the list'],
    ];
    for (const [snapshot, text, label] of cases) {
        main.waiting.snapshot(census(snapshot));
        assert.deepEqual([main.shown().text, main.shown().label, main.pill.title], [text, label, label], text);
        // Only where several wait does a press open something; a single one is gone to.
        assert.deepEqual(['aria-haspopup', 'aria-expanded'].map(name => main.pill.getAttribute(name)),
            label.endsWith('list') ? ['dialog', 'false'] : ['', ''], text);
    }
    // Only an unanswered question waits: a finished task's question still does, a settled one
    // whose delivery is merely owed does not.
    main.waiting.snapshot(census({ questions: [question('open'), question('finished', { quiz_state: 'expired_terminal' }),
        question('answered', { quiz_state: 'answered', answered_index: 0, question_delivery: { kind: 'answer', state: 'owed' } }),
        question('closed', { quiz_state: 'closed', question_delivery: { kind: 'closure', state: 'owed' } }),
        question('replaced', { quiz_state: 'superseded' })] }));
    assert.equal(main.shown().text, '2 questions');
});

// A restart can leave a late answer's delivery unknown; only the owner can take it out of pending,
// from its Main copy, so it waits on them like an action until they do.
test('a late answer whose delivery is unknown is an owner action the pill reaches, until it is removed', async t => {
    const main = mainPage(t);
    main.feed.scrollTop = 100 * ROW;
    const unknown = (patch = {}) => question('late', { quiz_state: 'answered', answered_index: 1,
        question_delivery: { kind: 'answer', state: 'owed', reason_code: 'late_answer_delivery_unknown', ...patch } });
    main.waiting.snapshot(census({ questions: [unknown()] }));
    assert.deepEqual([main.shown().text, main.shown().label], ['1 action', '1 waiting for you: show the next one']);
    const earlier = question('q1', { ts: '2020-01-01T08:00:00Z' });
    main.waiting.snapshot(census({ questions: [earlier, unknown()] }));
    assert.equal(main.shown().text, '2 waiting');
    await main.press();
    assert.deepEqual(main.listed().slice(1), [['Question q1?', ''], ['Question late?', 'Answer recorded · delivery unknown']],
        'its row says why it waits; an unanswered question\'s own words do');
    await main.choose('Question q1?');
    await main.choose('Question late?');
    assert.deepEqual(main.calls.mounted.map(row => row.quiz_id), ['q1', 'late'], 'it mounts its read-only copy at its own date');
    main.waiting.snapshot(census({ questions: [earlier, unknown({ dismissed: true })] }));
    main.feed.scrollTop = 100 * ROW;
    main.waiting.refresh();
    assert.equal(main.shown().text, '1 question', 'once removed from pending it waits no more');
    main.waiting.snapshot(census({ questions: [unknown({ reason_code: 'publication_address_unknown' })] }));
    assert.equal(main.shown(), null, 'an owed delivery the core still retries needs nobody');
});

// The census arrives every few seconds; an answer or close this tab already saw must not leave the
// pill counting it, or pointing a press at a card that has left the feed.
test('what this tab already saw settle leaves the count at once, before the next census', async t => {
    const seen = new Map();
    const main = mainPage(t, { observedQuestion: (task, quiz) => seen.get(`${task}:${quiz}`) || null });
    main.feed.scrollTop = 100 * ROW;
    const late = question('late', { quiz_state: 'answered', ts: '2020-01-01T10:00:00Z',
        question_delivery: { kind: 'answer', state: 'owed', reason_code: 'late_answer_delivery_unknown' } });
    main.waiting.snapshot(census({ questions: [question('done', { ts: '2020-01-01T08:00:00Z' }), question('next'), late] }));
    assert.equal(main.shown().text, '3 waiting');
    seen.set('task-1:done', { state: 'closed' });
    main.waiting.refresh();
    assert.equal(main.shown().text, '2 waiting', 'the close this tab saw leaves the count');
    await main.press();
    assert.deepEqual(main.listed().slice(1).map(([title]) => title), ['Question next?', 'Question late?'], 'and its row the list');
    await main.choose('Question next?');
    assert.equal(main.calls.mounted.at(-1).quiz_id, 'next');
    seen.set('task-1:next', { state: 'open' });
    // A long-lived tab remembers the question's own publication receipt from before the answer
    // came from another device: that receipt says nothing about the answer's delivery.
    seen.set('task-1:late', { state: 'open', question_delivery: { kind: 'publication', state: 'delivered' } });
    main.feed.scrollTop = 100 * ROW;
    main.waiting.refresh();
    assert.equal(main.shown().text, '2 waiting', 'another delivery\'s receipt never settles the pending answer');
    // An answer this tab saw while the census still says "open" leaves the count, unless a restart
    // left its delivery unknown: then it still waits on the owner.
    seen.set('task-1:next', { state: 'answered', question_delivery: { kind: 'answer', state: 'owed',
        reason_code: 'late_answer_delivery_unknown' } });
    main.waiting.refresh();
    assert.equal(main.shown().text, '2 waiting', 'its own unknown delivery keeps it counted, with no gap');
    seen.set('task-1:next', { state: 'open' });
    seen.set('task-1:late', { state: 'answered', question_delivery: { kind: 'answer', state: 'owed', dismissed: true } });
    main.feed.scrollTop = 100 * ROW;
    main.waiting.refresh();
    assert.equal(main.shown().text, '1 question', 'a pending answer the owner removed waits no more; an open one still does');
});

test('the pill mounts a row the latest census named live, and one kept from an older read withheld', async t => {
    const main = mainPage(t);
    main.feed.scrollTop = 100 * ROW;
    const pressFor = async (id) => {
        await main.press();
        assert.equal(main.calls.mounted.at(-1).quiz_id, id);
        return main.calls.authority.at(-1);
    };
    main.waiting.snapshot(census({ questions: [question('named', { ts: '2020-01-01T09:00:00Z' })] }), 41, 7);
    assert.deepEqual(await pressFor('named'), { canonical: true, requestedAt: 41, dispatchOrder: 7 }, 'the current census named it, as of its read');
    main.waiting.snapshot(census({ questions: [question('kept', { ts: '2020-01-01T09:30:00Z' })] }));
    main.waiting.snapshot({ current_questions: [], current_questions_complete: false, main_attention: [],
        main_attention_complete: true, current_questions_gaps: [{ task_id: 'task-1', quiz_id: 'kept', reason: 'question_source_unavailable' }] });
    assert.equal(main.shown().text, '1 question', 'its gap keeps it counted');
    assert.deepEqual(await pressFor('kept'), { stale: true }, 'kept from an older read: withheld until its own read');
    main.waiting.snapshot(census({ questions: [question('reopened', { ts: '2020-01-01T10:00:00Z' })] }));
    main.waiting.setConnected(false);
    main.waiting.setConnected(true);
    assert.deepEqual(await pressFor('reopened'), { stale: true }, 'a reopen before the next census confirms nothing');
    main.waiting.snapshot(census({ questions: [question('again', { ts: '2020-01-01T10:30:00Z' })] }), 42, 13);
    assert.deepEqual(await pressFor('again'), { canonical: true, requestedAt: 42, dispatchOrder: 13 });
});

test('an incomplete snapshot keeps the questions it cannot see; only a complete one lets them go', t => {
    const main = mainPage(t);
    main.waiting.snapshot(census({ questions: [question('q1'), question('q2')] }));
    assert.equal(main.shown().text, '2 questions');
    main.waiting.snapshot(census({ complete: false }));
    assert.equal(main.shown().text, '2 questions', 'a partial read never drops the count to zero');
    main.waiting.snapshot(null);
    assert.equal(main.shown().text, '2 questions', 'a failed read is a partial one');
    main.waiting.snapshot(census({ questions: [question('q3')], complete: false }));
    assert.equal(main.shown().text, '3 questions', 'what it does see joins what it keeps');
    main.waiting.snapshot(census({ questions: [question('q3')] }));
    assert.equal(main.shown().text, '1 question', 'a complete census is the whole current set');
    main.waiting.snapshot(census());
    assert.equal(main.shown(), null);
});

// An install can carry gaps for good (an old question whose room no import proved): an incomplete
// census still speaks for every question its gaps do not name.
test('an incomplete census vouches for every question its gaps do not name, and for nothing when a gap names no task', t => {
    const main = mainPage(t);
    const gap = (patch = {}) => ({ task_id: 'task-1', quiz_id: 'q1', reason: 'publication_address_unknown', ...patch });
    const partial = (gaps, questions = []) => ({ current_questions: questions, current_questions_complete: false,
        current_questions_gaps: gaps, main_attention: [], main_attention_complete: true });
    const probes = [['task-1', 'q1'], ['task-1', 'q2'], ['task-2', 'q1']];
    const vouching = data => { main.waiting.snapshot(data); const [, vouched] = main.calls.sync.at(-1); return probes.map(([task, quiz]) => vouched(task, quiz)); };
    assert.deepEqual(vouching(census()), [true, true, true], 'a complete census vouches for everything');
    assert.deepEqual(vouching(partial([gap()])), [false, true, true], 'a gap naming a question withholds that one');
    assert.deepEqual(vouching(partial([gap({ quiz_id: undefined })])), [false, false, true], 'a gap naming a task withholds all of its');
    assert.deepEqual(vouching(partial([gap(), { reason: 'question_index_unavailable' }])), [false, false, false],
        'a gap naming no task withholds everything');
    assert.deepEqual(vouching(partial([])), [false, false, false], 'unexplained incompleteness withholds everything');
    assert.deepEqual(vouching(null), [false, false, false], 'so does a failed read');
    // The pill drops an omitted question exactly when the census vouches for it.
    const known = [question('q1'), question('q2', { task_id: 'task-2' })];
    const counted = gaps => {
        main.waiting.snapshot(census({ questions: known }));
        main.waiting.snapshot(partial(gaps, [known[1]]));
        return main.shown().text;
    };
    assert.equal(counted([gap({ task_id: 'task-3', quiz_id: 'q9' })]), '1 question', 'gaps elsewhere: the omitted question has left');
    assert.equal(counted([gap()]), '2 questions', 'its own gap: it may still wait');
    assert.equal(counted([gap({ quiz_id: undefined })]), '2 questions');
    assert.equal(counted([gap({ task_id: 'task-3', quiz_id: 'q9' }), { reason: 'registry_unavailable' }]), '2 questions');
});

test('each owner-required action is one System message in the feed, first stamped when seen', t => {
    const main = mainPage(t);
    const before = Date.now();
    main.waiting.snapshot(census({ actions: [action('paused', { task_name: 'Nightly build' })] }));
    const after = Date.now();
    const message = main.actionNode('paused');
    assert.deepEqual(main.calls.inserted, [message], 'it enters through the feed insertion seam');
    assert.ok(['chat-bubble', 'system', 'owner-action'].every(name => message.classList.contains(name)));
    const [sender, body] = message.children;
    assert.deepEqual([sender.className, sender.textContent], ['sender', 'System']);
    assert.deepEqual([body.tagName, body.className, body.dataset.taskId], ['SECTION', 'owner-action-body', 'paused']);
    const [heading, reason, controls] = body.children;
    assert.equal(heading.className, 'model-wait-heading');
    assert.equal(heading.children[0].textContent, 'Nightly build');
    assert.deepEqual([reason.className, reason.textContent],
        ['owner-action-reason', 'Paused at the spending limit. Change the limit if needed, then Resume.']);
    assert.equal(controls.className, 'system-message-actions');
    assert.deepEqual(controls.children.map(node => node.dataset.intent || (node.dataset.resumeRun ? 'resume' : node.textContent)),
        ['open-project', 'resume', 'Stop…'], 'its Project, Resume and the task control');
    const stamped = Number(message.dataset.ts);
    assert.ok(stamped >= before && stamped <= after, 'it stands at the live edge: the time it was first seen');
    main.waiting.snapshot(census({ actions: [action('paused', { task_name: 'Nightly build' })] }));
    assert.deepEqual([main.calls.inserted.length, main.calls.stamps.length], [1, 1], 'a later census names the same message');
    // One message per task, named by the task or else its activity; a row naming neither has no message.
    main.waiting.snapshot(census({ actions: [action('paused'), { ...action(''), activity_id: 'activity-only' }, action('', { activity_id: '' })] }));
    assert.deepEqual(main.feed.children.map(node => node.dataset.ownerAction), ['paused', 'activity-only']);
});

test('a wake held at its daily share says what its Resume may add beside it; nothing more for another task or an older host', t => {
    const main = mainPage(t);
    const reason = id => find(main.actionNode(id), node => node.classList.contains('owner-action-reason')).textContent;
    const budget = 'Paused at the spending limit. Change the limit if needed, then Resume.';
    // The same body's consciousness snapshot names the held wake, its daily hold and what Resume may add now.
    const held = (hold, patch = {}) => ({ ...census({ actions: [action('wake-held'), action('other-task')] }),
        bg_consciousness_enabled: true, bg_consciousness_state: { status: 'wake_paused', live_wake_task_id: 'wake-held',
            live_wake_held: true, daily_usd: 20, spent_24h_usd: 12.4, live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99, ...hold },
            ...patch } });
    for (const [hold, words] of [
        [{ resume_additional_usd: 7.6 }, 'Estimated room on Resume: $7.60.'],
        [{ resume_additional_usd: 0.004 }, 'Estimated room on Resume: $0.0040.'],
        [{ resume_additional_usd: 0 }, 'Estimated room on Resume: none.'],
        [{ resume_additional_usd: null }, 'Estimated room on Resume: unknown now.'],
        [{ resume_additional_usd: 7.6, resume_available_usd: 3 },
            'Estimated room on Resume: $7.60 from the allowance, $3.00 available now because the total budget has less left.']]) {
        main.waiting.snapshot(held(hold));
        assert.equal(reason('wake-held'), `${budget} ${words}`, JSON.stringify(hold));
        assert.equal(reason('other-task'), budget, 'another task\'s message says nothing of the wake');
    }
    // An older host (no field), another cause, another held wake and an Off switch add nothing.
    for (const [hold, patch] of [[{}, {}], [{ cause: 'per_task_cap', resume_additional_usd: 5 }, {}],
        [{ resume_additional_usd: 5 }, { live_wake_task_id: 'another-wake' }], [{ resume_additional_usd: 5 }, { status: 'sleeping' }]]) {
        main.waiting.snapshot(held(hold, patch));
        assert.equal(reason('wake-held'), budget, JSON.stringify([hold, patch]));
    }
    const off = held({ resume_additional_usd: 5 });
    main.waiting.snapshot({ ...off, bg_consciousness_enabled: false });
    assert.equal(reason('wake-held'), budget, 'consciousness off: nothing promised');
    // Held by the total budget, its card names that budget as a past stop and, from the same body's budget, whether
    // raising it is still the step (its pause keeps the rail after a raise); another task keeps the general words.
    const budgetNow = (left) => ({ ...held({ cause: 'total_budget', ceiling_usd: null }),
        accounting: { available: true, limit_usd: 62700, remaining_known_usd: left } });
    main.waiting.snapshot(budgetNow(0));
    assert.equal(reason('wake-held'), 'Paused when the total budget was spent. The total budget has nothing left now: raise it in Costs, then Resume.');
    assert.equal(reason('other-task'), budget);
    main.waiting.snapshot(budgetNow(120.4));
    assert.equal(reason('wake-held'), 'Paused when the total budget was spent. The total budget has $120 left now: Resume continues it.');
    main.waiting.snapshot(held({ cause: 'total_budget', ceiling_usd: null }));
    assert.equal(reason('wake-held'), 'Paused when the total budget was spent.', 'a body that does not say the budget claims neither');
    // While a monthly sum is the limit, that money is named: raising the total would change nothing.
    main.waiting.snapshot({ ...budgetNow(0), accounting: { ...budgetNow(0).accounting, month: { limit_usd: 40000 } } });
    assert.equal(reason('wake-held'), 'Paused when the spending limit was reached. The monthly limit has nothing left now: raise it in Costs, then Resume.');
    main.waiting.snapshot({ ...budgetNow(0), accounting: { ...budgetNow(0).accounting, month: { limit_usd: null } } });
    assert.equal(reason('wake-held'), 'Paused when the total budget was spent. The total budget has nothing left now: raise it in Costs, then Resume.');
    main.waiting.snapshot({ ...held({ cause: 'total_budget', ceiling_usd: null }), bg_consciousness_enabled: false });
    assert.equal(reason('wake-held'), budget, 'consciousness off: no wake is proven held');
});

test('the reason names what the task needs from the owner', t => {
    const main = mainPage(t);
    // A plain resume pause beside its own Resume button says nothing more, even with a reason of its own (audit 05.11,
    // U014); without that button (the owner's own Pause rides the menu) it still says what it needs.
    const rows = [action('restart', { attention_reason: 'restart' }), action('resume', { attention_reason: 'resume', reason: 'Paused.' }),
        action('access', { attention_reason: 'model_access' }), action('own', { attention_reason: '', reason: 'A reason of its own.' }),
        action('held', { attention_reason: '', project_admission_hold: { label: 'Waiting for a Project slot.' } }),
        action('owner', { attention_reason: 'resume', pause_cause: 'owner' })];
    main.waiting.snapshot(census({ actions: rows }));
    const reason = id => find(main.actionNode(id), node => node.classList.contains('owner-action-reason'));
    assert.deepEqual(rows.map(row => reason(row.task_id).textContent), ['Needs Resume after the restart.', '',
        'Needs you to restore model access.', 'A reason of its own.', 'Waiting for a Project slot.', 'Needs an explicit Resume.']);
    assert.deepEqual(rows.map(row => reason(row.task_id).hidden), [false, true, false, false, false, false]);
    // The row's own facts decide, not the socket: a reconnect adds and removes no line.
    main.waiting.setConnected(false);
    assert.equal(reason('resume').textContent, '');
    main.waiting.setConnected(true);
    assert.equal(reason('resume').textContent, '');
});

test('a native action keeps its source when it gains a Project or changes its required action', t => {
    const main = mainPage(t);
    const native = action('index', { project_id: '', project_name: '', task_name: '', suggested_name: 'Index the atlas' });
    main.waiting.snapshot(census({ actions: [native] }));
    const message = main.actionNode('index');
    const pointer = () => find(message, node => node.dataset.intent === 'open-project');
    const resume = find(message, node => node.dataset.resumeRun === '1');
    assert.equal(message.children[1].children[0].children[0].textContent, 'Index the atlas');
    assert.ok(!pointer() && !resume.disabled);
    main.waiting.snapshot(census({ actions: [{ ...native, project_id: 'maps', project_name: 'Maps',
        phase: 'working', can_resume: false, attention_reason: 'model_access' }] }));
    assert.equal(main.actionNode('index'), message);
    assert.equal(pointer().getAttribute('aria-label'), 'Open project Maps');
    assert.ok(resume.hidden && resume.disabled);
    assert.equal(find(message, node => node.classList.contains('owner-action-reason')).textContent, 'Needs you to restore model access.');
});

test('the pause row\'s Project reference does not repeat a title that already names the Project', t => {
    // A nameless work is titled by its Project; the capsule beside that title reads `Project` (audit 05.11, U014).
    const main = mainPage(t);
    main.waiting.snapshot(census({ actions: [action('nameless', { task_name: '' }), action('named')] }));
    const label = id => find(main.actionNode(id), node => node.classList.contains('chat-live-project-name')).textContent;
    assert.equal(label('nameless'), 'Project');
    assert.equal(label('named'), 'Build');
});

test('the message says a refused Resume as dated history and opens no message of its own for one', t => {
    const main = mainPage(t, { windowEvents: true });
    const previous = currentPayload();
    t.after(() => setDictionary(previous));
    const attempt = { at: '2026-10-17T15:05:00Z', by: { actor: 'ouroboros' }, error: 'predecessor_writers_unsettled',
        text: 'task h1 is queued to run' };
    const held = (id) => ({ work_id: id, confirmed: true, episode: { task_id: id, live: true }, last_resume: attempt,
        members: { ids: [id], states: { [id]: { activity: 'paused', last_resume: attempt } } } });
    main.waiting.snapshot({ ...census({ actions: [action('saved', { attention_reason: 'restart' })] }),
        works: [held('saved'), held('quiet')] });
    const bubble = main.actionNode('saved');
    const reason = find(bubble, node => node.classList.contains('owner-action-reason'));
    const door = find(bubble, node => node.dataset.resumeRun === '1');
    assert.equal(reason.textContent, `Needs Resume after the restart. ${resumeAttemptWords(attempt)}.`);
    assert.match(reason.textContent, /Resume by Ouroboros refused at .+: task h1 is queued to run\.$/);
    assert.equal(main.actionNode('quiet'), null, 'an old refusal is no action of its own');
    setDictionary({ language: 'ru', entries: {
        'Resume by Ouroboros refused at {time}': { text: 'В {time} Ouroboros не смог возобновить задачу' },
        [attempt.text]: { text: 'задача h1 ждёт запуска' },
    } });
    window.dispatchEvent(new Event('ouro:language-changed'));
    assert.equal(reason.textContent, `Needs Resume after the restart. ${resumeAttemptWords(attempt)}.`);
    assert.match(reason.textContent, /Ouroboros не смог возобновить задачу: задача h1 ждёт запуска\.$/);
    assert.equal(find(bubble, node => node.dataset.resumeRun === '1'), door);
    main.waiting.snapshot({ ...census({ actions: [action('saved', { attention_reason: 'restart' })] }), works: [] });
    assert.equal(find(main.actionNode('saved'), node => node.classList.contains('owner-action-reason')).textContent,
        'Needs Resume after the restart.', 'a body without it says the need alone');
});

test('Resume is offered only for a resumable pause the owner did not make; the task control only when cancelable', t => {
    const main = mainPage(t);
    main.waiting.snapshot(census({ actions: [action('budget'), action('owner', { pause_cause: 'owner' }),
        action('blocked', { can_resume: false }), action('unstated', { can_resume: undefined }),
        action('restart', { pause_cause: 'restart', cancelable: false })] }));
    const has = (id, predicate) => Boolean(find(main.actionNode(id), predicate));
    const resume = node => node.dataset.resumeRun === '1';
    const control = node => node.textContent === 'Stop…';
    assert.deepEqual(['budget', 'owner', 'blocked', 'unstated', 'restart'].map(id => [id, has(id, resume), has(id, control)]), [
        ['budget', true, true], ['owner', false, true], ['blocked', false, true], ['unstated', false, true], ['restart', true, false]]);
});

test('the task control carries Resume only where the server allows it and no Resume button of its own stands', t => {
    const main = mainPage(t);
    const priorObserver = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    t.after(() => { globalThis.IntersectionObserver = priorObserver; });
    main.waiting.snapshot(census({ actions: [action('budget'), action('owner', { pause_cause: 'owner' }),
        action('blocked', { can_resume: false })] }));
    const menuOf = id => {
        const control = find(main.actionNode(id), node => node.textContent === 'Stop…');
        for (const fn of control.listeners.get('click') || []) fn({ target: control, stopPropagation() {}, preventDefault() {} });
        const items = [];
        const walk = node => { if (node?.dataset?.taskControl) items.push(node.dataset.taskControl); (node?.children || []).forEach(walk); };
        walk(main.env.mount);
        return items;
    };
    // The owner's own Pause has no Resume button: the menu carries it; a standing button or a refused Resume keeps it out.
    assert.ok(menuOf('owner').includes('resume'));
    assert.ok(!menuOf('budget').includes('resume') && menuOf('budget').includes('stop_now'));
    assert.ok(!menuOf('blocked').includes('resume') && menuOf('blocked').includes('stop_now'));
});

test('a complete census retires a message whose task no longer waits: it stops asking and leaves at a rest; an incomplete one keeps it with its controls withdrawn', t => {
    const main = mainPage(t);
    const row = action('paused');
    main.waiting.snapshot(census({ actions: [row] }));
    const message = main.actionNode('paused');
    const reason = find(message, node => node.classList.contains('owner-action-reason'));
    const chip = find(message, node => node.classList.contains('chat-live-phase'));
    const resume = () => find(message, node => node.dataset.resumeRun === '1');
    const control = () => find(message, node => node.textContent === 'Stop…');
    assert.deepEqual([reason.hidden, reason.textContent, chip.hidden, resume().disabled, control().disabled],
        [false, 'Paused at the spending limit. Change the limit if needed, then Resume.', false, false, false]);
    // An incomplete census is no withdrawal: the row keeps its ask, its authority just is not current.
    main.waiting.snapshot(census({ complete: false }));
    assert.equal(main.actionNode('paused'), message, 'a partial read is no withdrawal');
    assert.deepEqual([reason.hidden, resume().disabled, control().disabled], [false, true, true],
        'but its authority is not current and it still asks');
    main.waiting.snapshot(census({ actions: [row] }));
    assert.deepEqual([main.actionNode('paused'), resume().disabled, control().disabled], [message, false, false]);
    assert.equal(main.calls.inserted.length, 1);
    // A complete census without the task: nothing waits any more. The row stops asking at once — its need, its
    // Resume, its Stop and its phase all withdraw — and the message leaves only at a rest where nothing of it
    // shows, never from under the reader. The list's silence does not say how the work ended, so the row claims
    // no outcome of its own.
    main.waiting.snapshot(census());
    assert.deepEqual([main.actionNode('paused'), reason.hidden, reason.textContent, chip.hidden, resume(), control(), main.shown()],
        [message, true, '', true, null, null, null], 'the row asks for nothing more');
    main.rest();
    assert.equal(main.actionNode('paused'), message, 'on screen it stays');
    // Named again, it stays and acts again: a fresh request for this work remains usable.
    main.waiting.snapshot(census({ actions: [row] }));
    main.feed.scrollTop = 300;  // read past it
    main.rest();
    assert.deepEqual([main.actionNode('paused'), resume()?.disabled], [message, false], 'named again, it stays and acts again');
    main.waiting.snapshot(census());
    main.rest();
    assert.equal(main.actionNode('paused'), null, 'a complete census without the task takes its message away');
    assert.equal(message.isConnected, false);
    assert.equal(main.shown(), null);
});

test('a complete census retires a model-access row with its wait ask; an incomplete one keeps its editor inert', t => {
    nestWaitRows(t);
    const main = mainPage(t);
    const row = wait('edited');
    const named = () => census({ actions: [access('direct', { edited: row })] });
    main.waiting.snapshot(named());
    const message = main.actionNode('direct');
    const host = message.querySelector('.model-waits');
    const reason = find(message, node => node.classList.contains('owner-action-reason'));
    assert.ok(host, 'the System door holds the wait');
    assert.deepEqual([host.hidden, host.inert, reason.textContent], [false, false, 'Needs you to restore model access.']);
    // An incomplete census withholds the row: its editor stays (inert), still asking.
    main.waiting.snapshot(census({ complete: false }));
    assert.equal(main.actionNode('direct'), message, 'a partial read is no withdrawal');
    assert.equal(host.hidden, false, 'a withheld row keeps its wait editor');
    // A complete census without the task retires the row: the wait's ask leaves with the rest of its ask, and the
    // message stays in the feed until a rest.
    main.waiting.snapshot(census());
    assert.equal(message.isConnected, true, 'the message stays until a rest where nothing of it shows');
    assert.deepEqual([host.hidden, reason.hidden], [true, true], 'the retired row withdraws the wait ask and the need');
    // Named again, the editor is back and asks.
    main.waiting.snapshot(named());
    assert.deepEqual([host.hidden, reason.hidden], [false, false]);
});

// The real mixed body after Panic: the same census names every Panic-held work in both projections
// (state.py `_panic_recovery` lists it for the choice's message, and main_decisions.owner_actions offers its
// Resume as a `budget_paused`, `can_resume` row), so one work arrives twice. Main's feed holds it once, in
// the choice's one message, and the pill counts the message as one action (DESIGN "Project question
// mirror") — while a list that cannot name a work leaves its individual card as the owner's only door here.
test('a work the Panic choice names keeps no second card or second count; one it cannot name keeps its card', t => {
    const main = mainPage(t);
    main.feed.scrollTop = 100 * ROW;  // every card and message stays off screen: the pill counts
    const held = id => ({ task_id: id, panic_hold_id: `hold-${id}` });
    const panicHeld = id => action(id, { pause_cause: 'panic', attention_reason: 'resume' });
    const every = [panicHeld('held-a'), panicHeld('held-b'), action('budget')];
    const mixed = (rows, complete, actions = every) => ({ ...census({ actions }),
        panic_recovery: rows, panic_recovery_complete: complete });
    // A body with no list (an old server): every row keeps its own card, as before.
    main.waiting.snapshot(census({ actions: every }));
    const firstCard = main.actionNode('held-a');
    assert.deepEqual(every.map(row => Boolean(main.actionNode(row.task_id))), [true, true, true]);
    assert.equal(main.shown().text, '3 actions');
    // The list that names the two works: each named card leaves on this read alone — even a card from before
    // the list named it (the page outlived the Panic) — and the message is one action beside the budget card.
    main.waiting.snapshot(mixed([held('held-a'), held('held-b')], true));
    assert.ok(find(main.feed, node => node.classList?.contains('panic-recovery')), 'the choice\'s one message');
    assert.equal(firstCard.isConnected, false, 'the card from before the list named its work leaves');
    assert.deepEqual(['held-a', 'held-b', 'budget'].map(id => Boolean(main.actionNode(id))), [false, false, true]);
    assert.equal(main.shown().text, '2 actions', 'never the same work twice: the message is its card and count');
    // A named work's card leaves even when this read cannot prove the rest of the attention list, while an
    // unnamed row is only withheld, as every incomplete read withholds it.
    main.waiting.snapshot({ ...mixed([held('held-a'), held('held-b')], true, every.slice(0, 2)),
        main_attention_complete: false });
    assert.deepEqual(['held-a', 'held-b'].map(id => main.actionNode(id)), [null, null]);
    const budgetCard = main.actionNode('budget');
    assert.ok(budgetCard, 'an unnamed row keeps its message');
    assert.equal(find(budgetCard, node => node.dataset.resumeRun === '1').disabled, true,
        'withheld, exactly as any incomplete read withholds it');
    // A partial list that cannot name a work (its hold unreadable) leaves that work's card as its only door
    // here, and a row nothing can act on (no hold of its own) never covers one either.
    main.waiting.snapshot(mixed([held('held-a')], false));
    assert.deepEqual(['held-a', 'held-b', 'budget'].map(id => Boolean(main.actionNode(id))), [false, true, true]);
    assert.equal(main.shown().text, '3 actions');
    main.waiting.snapshot(mixed([held('held-a'), { task_id: 'held-b', task_name: 'Task held-b' }], false));
    assert.deepEqual(['held-a', 'held-b', 'budget'].map(id => Boolean(main.actionNode(id))), [false, true, true]);
});

test('a lost connection withdraws every control and tells the question owner; only the next census restores them', async t => {
    const posts = [];
    const main = mainPage(t, { fetchImpl: async (url, init) => { posts.push({ url, init }); return { ok: true, json: async () => ({ ok: true }) }; } });
    main.waiting.snapshot(census({ actions: [action('paused')] }));
    const resume = find(main.actionNode('paused'), node => node.dataset.resumeRun === '1');
    const control = find(main.actionNode('paused'), node => node.textContent === 'Stop…');
    main.waiting.setConnected(false);
    assert.deepEqual([resume.disabled, control.disabled, main.calls.connect], [true, true, [false]]);
    await resume.listeners.get('click')[0]({ stopPropagation() {} });
    assert.equal(posts.length, 0, 'a withdrawn Resume sends nothing, even when pressed past its disabled state');
    main.waiting.setConnected(true);
    assert.deepEqual([resume.disabled, control.disabled, main.calls.connect], [true, true, [false, true]],
        'reconnection alone cannot restore control authority');
    main.waiting.snapshot(census({ actions: [action('paused')] }));
    assert.deepEqual([resume.disabled, control.disabled], [false, false]);
    await resume.listeners.get('click')[0]({ stopPropagation() {} });
    assert.deepEqual(posts.map(post => [post.url, post.init.method]), [['/api/tasks/paused/resume', 'POST']]);
});

test('destroy takes the pill and every owner-action message away', t => {
    const main = mainPage(t);
    main.waiting.snapshot(census({ questions: [question('q1')], actions: [action('a1'), action('a2')] }));
    assert.deepEqual([main.toolbar.children.includes(main.pill), main.feed.children.length], [true, 2]);
    main.waiting.destroy();
    assert.equal(main.toolbar.children.includes(main.pill), false);
    assert.deepEqual(main.feed.children, []);
});

test('each row of the list lands its own card under the header, in any order, with focus on the question text or the Resume door', async t => {
    const main = mainPage(t);
    main.filler('2020-01-01T08:00:00Z');
    const first = main.card(question('first'));
    main.filler('2020-01-01T10:00:00Z');
    const last = main.card(question('last', { ts: '2999-01-01T00:00:00Z' }));
    main.feed.scrollTop = 2 * ROW - 72;  // reading the middle message
    main.waiting.snapshot(census({ questions: [question('first'), question('last', { ts: '2999-01-01T00:00:00Z' })],
        actions: [action('paused')] }));
    const paused = main.actionNode('paused');
    assert.equal(main.feed.children.indexOf(paused), 3, 'the action stands at the time it was first seen');
    assert.deepEqual(main.shown(), { text: '3 waiting', label: '3 waiting for you: show the list', down: false });
    const landed = [];
    const step = async title => {
        await main.choose(title);
        const node = [first, paused, last].find(candidate => candidate.getBoundingClientRect().top === 72);
        // An action lands on its explicit Resume door (owner 18.11, A); a question, on its text.
        const door = node === paused ? find(node, candidate => candidate.dataset?.resumeRun === '1') : null;
        landed.push([node === first ? 'first' : node === paused ? 'paused' : node === last ? 'last' : '?',
            document.activeElement === (door || node.querySelector('.chat-quiz-question') || node)]);
    };
    await step('Question last?');
    assert.equal(main.shown().down, false, 'the oldest one off screen is above now');
    await step('Question first?');
    assert.equal(main.shown().down, true, 'and with that one on screen, the action below');
    await step('Task paused');
    await step('Question first?');
    assert.deepEqual(landed, [['last', true], ['first', true], ['paused', true], ['first', true]],
        'each lands just under the header with focus on the question text (the action\'s own Resume door)');
    assert.equal(paused.tabIndex, -1, 'the action message is a programmatic focus target, not a tab stop');
    assert.equal(main.calls.reading, 4, 'every landing claims the reading position');
    // The feed's scroll is read on its frame, so a landing not reported was once read as the reader's own scroll there,
    // and growth before it taken back over it.
    assert.equal(main.calls.scrolled.length, 4, 'every landing reports its own move, once it is made');
    assert.ok(main.calls.scrolled.every(top => top !== 2 * ROW - 72), 'after the write, not before it');
    assert.deepEqual([main.calls.mounted, main.calls.revealed], [[], []], 'loaded cards need no mounting');
});

test('where several wait a press opens their list: a row for each one counted, oldest first under its day, in its card\'s words', async t => {
    const posts = [];
    const main = mainPage(t, { fetchImpl: async (...args) => { posts.push(args); return { ok: true, json: async () => ({}) }; } });
    main.feed.scrollTop = 100 * ROW;
    const titled = question('titled', { question: '**Keep the `old` layout?**\n\nThree people asked for the former spacing.' });
    const long = question('long', { ts: '2020-01-03T09:00:00Z', question: `## ${'x'.repeat(300)}` });
    const own = { task_id: 'main-task', quiz_id: 'own', chat_id: 1, native: true, quiz_state: 'expired_terminal',
        ts: '2020-01-03T09:30:00Z', question: 'Main\'s own?' };
    main.waiting.snapshot({ ...census({ questions: [own, long, titled],
        actions: [action('budget', { task_name: 'Check __init__.py' }), action('plain', { attention_reason: 'resume' })] }),
        panic_recovery: [{ task_id: 'held', panic_hold_id: 'hold-held', task_name: 'Sweep' }], panic_recovery_complete: true });
    await main.press();
    assert.deepEqual(main.listed(), [
        dayHeading(titled.ts), ['Keep the old layout?', ''],
        dayHeading(long.ts), [`${'x'.repeat(99)}…`, ''], ['Main\'s own?', ''],
        dayHeading(Date.now()), ['Check __init__.py', 'Paused at the spending limit. Change the limit if needed, then Resume.'],
        // Its message leaves the need to its own Resume button; the row has none, so it says it.
        ['Task plain', 'Needs an explicit Resume.'],
        ['Stopped by Panic', 'Choose which to resume. The others stay stopped.']]);
    assert.deepEqual([main.rows().length, main.shown().text], [6, '6 waiting'], 'as many rows as the pill counts');
    assert.deepEqual([main.sheet().getAttribute('role'), main.sheet().getAttribute('aria-label')], ['dialog', 'What waits for you']);
    assert.deepEqual([posts, main.calls.scrolled, main.calls.mounted], [[], [], []], 'opening it goes nowhere and starts nothing');
    await main.choose('Task plain');
    assert.equal(document.activeElement.dataset.resumeRun, '1', 'an action\'s row leads to its Resume');
    assert.deepEqual(posts, [], 'and never presses it');
});

test('a host that sends no text of Main\'s own question leaves a row that says when it was asked and leads to it', async t => {
    const revealed = [];
    const main = mainPage(t, { revealQuestion: async (task, quiz) => { if (task) revealed.push([task, quiz]); } });
    main.feed.scrollTop = 100 * ROW;
    const own = (id, ts) => ({ task_id: 'main-task', quiz_id: id, chat_id: 1, native: true, quiz_state: 'open', ...(ts ? { ts } : {}) });
    main.waiting.snapshot(census({ questions: [own('dated', '2020-01-01T09:00:00Z'), own('undated')] }));
    const dated = `Question · ${formatMsgTime('2020-01-01T09:00:00Z').short}`;
    await main.press();
    assert.deepEqual(main.listed(), [['Question', ''], dayHeading('2020-01-01T09:00:00Z'), [dated, '']], 'no day is made up for one without a time');
    await main.choose(dated);
    assert.deepEqual(revealed, [['main-task', 'dated']]);
});

test('Escape and a second press on the pill close the list and give the focus back; a press elsewhere keeps its own', async t => {
    const main = mainPage(t);
    main.feed.scrollTop = 100 * ROW;
    main.waiting.snapshot(census({ questions: [question('q1'), question('q2', { ts: '2020-01-01T09:30:00Z' }), question('q3', { ts: '2020-01-01T09:40:00Z' })] }));
    const now = () => [Boolean(main.sheet()), main.pill.getAttribute('aria-expanded'), document.activeElement === main.pill];
    await main.press();
    assert.deepEqual([...now(), document.activeElement === main.rows()[0]], [true, 'true', false, true], 'the keyboard starts on the first row');
    const key = name => { for (const fn of main.sheet().listeners.get('keydown')) fn({ key: name, preventDefault() {} }); return main.rows().indexOf(document.activeElement); };
    assert.deepEqual(['ArrowDown', 'ArrowUp', 'ArrowUp', 'ArrowDown', 'End', 'Home', 'x'].map(key), [1, 0, 2, 0, 2, 0, 0], 'the arrows walk the rows round');
    main.happens('keydown', { key: 'Escape' });
    assert.deepEqual(now(), [false, 'false', true]);
    await main.press();
    main.happens('pointerdown', { target: main.pill });
    assert.deepEqual(now(), [true, 'true', false], 'the pill\'s own press is not one outside: its click decides');
    await main.press();
    assert.deepEqual(now(), [false, 'false', true]);
    await main.press();
    const field = document.createElement('textarea');
    main.page.append(field);
    field.focus();
    main.happens('pointerdown', { target: field });
    assert.deepEqual([...now(), document.activeElement === field], [false, 'false', false, true]);
    await main.press();
    closeModelSheet({ within: main.page });
    assert.equal(main.sheet(), null, 'Main leaving the screen takes its list with it');
    assert.deepEqual(main.calls.scrolled, [], 'and none of it goes anywhere');
});

test('the pill is one of the row to its capsules: a press closes what is open there, and the list is what is open next', async t => {
    const main = mainPage(t), { control } = main.waiting;
    let closed = 0;
    control.peers = [{ snapClosed: () => { closed += 1; } }];
    main.feed.scrollTop = 100 * ROW;
    main.waiting.snapshot(census({ questions: [question('q1'), question('q2', { ts: '2020-01-01T09:30:00Z' })] }));
    assert.deepEqual([control.el === main.pill, control.isOpen()], [true, false]);
    await main.press();
    assert.deepEqual([closed, control.isOpen()], [1, true]);
    control.snapClosed();  // a capsule opening beside it
    assert.deepEqual([main.sheet(), control.isOpen()], [null, false]);
    main.waiting.snapshot(census({ questions: [question('q1')] }));
    await main.press();
    assert.deepEqual([closed, control.isOpen()], [2, false], 'a single one is gone to with no strip left open over it');
});

test('on a phone the list is a sheet from below over a scrim; the scrim, Back and a row each close it and only it', async t => {
    const main = mainPage(t), layers = shellStack(t);
    Object.assign(document.documentElement.dataset, { layout: 'stack', pointer: 'coarse' });
    main.feed.scrollTop = 100 * ROW;
    main.waiting.snapshot(census({ questions: [question('q1'), question('q2', { ts: '2020-01-01T09:30:00Z' })] }));
    const scrim = () => find(main.env.mount, node => node.classList?.contains('model-sheet-scrim'));
    await main.press();
    assert.deepEqual([main.sheet().dataset.sheet, main.sheet().getAttribute('aria-modal'), document.activeElement === main.sheet()],
        ['bottom', 'true', true], 'a finger starts on the sheet itself');
    assert.equal(main.rows().length, 2);
    scrim().click();
    assert.deepEqual([main.sheet(), scrim(), main.calls.scrolled], [null, null, []]);
    await main.press();
    assert.deepEqual([layers.size(), layers.get(layers.top())?.el === main.sheet()], [1, true]);
    layers.back('host-back');
    assert.deepEqual([main.sheet(), layers.size(), main.calls.scrolled], [null, 0, []], 'Back closes the list and leads nowhere');
    await main.press();
    main.rows()[0].click();
    await nextFrame();
    assert.deepEqual([main.sheet(), layers.size(), main.feed.scrollTop < 100 * ROW], [null, 0, true], 'a row leads to its card and leaves no layer behind');
});

test('the open list follows what waits: an answered row leaves, one that stays keeps its place, and it stands on the pill', async t => {
    const main = mainPage(t);
    main.feed.scrollTop = 100 * ROW;
    main.pill.getBoundingClientRect = () => box(700, 32);
    const [q1, q2, q3, q4] = ['09:00', '09:10', '09:20', '09:30'].map((time, i) => question(`q${i + 1}`, { ts: `2020-01-01T${time}:00Z` }));
    main.waiting.snapshot(census({ questions: [q1, q2, q4] }));
    await main.press();
    Object.defineProperty(main.sheet(), 'offsetHeight', { get: () => main.rows().length * 40 });
    const titles = () => main.rows().map(row => row.children[0].textContent.match(/q\d/)[0]);
    const [first, second, last] = main.rows();
    last.focus();
    main.waiting.snapshot(census({ questions: [q1, q2, q3, q4] }));
    assert.deepEqual([titles(), document.activeElement === last], [['q1', 'q2', 'q3', 'q4'], true], 'a new one joins at its own time');
    assert.equal(main.sheet().style.getPropertyValue('--ui-popup-top'), `${700 - 4 * 40 - 4}px`);
    // Measuring a sheet's place lets go of the reader's scroll near the list's end, so the same rows are not placed again.
    main.sheet().style.setProperty('--ui-popup-top', 'as it stood');
    main.waiting.snapshot(census({ questions: [q1, q2, q3, q4] }));
    main.scrollTo(100 * ROW - 40);
    nextFrame();
    assert.equal(main.sheet().style.getPropertyValue('--ui-popup-top'), 'as it stood', 'nor by the page scrolling under it');
    second.focus();
    main.waiting.snapshot(census({ questions: [q1, q3, q4] }));
    assert.deepEqual([titles(), main.rows()[0] === first, main.shown().text], [['q1', 'q3', 'q4'], true, '3 questions']);
    assert.equal(document.activeElement, first, 'the focus of a row that left stays in the list');
    assert.equal(main.sheet().style.getPropertyValue('--ui-popup-top'), `${700 - 3 * 40 - 4}px`, 'its foot stays on the pill');
    main.waiting.snapshot(census());
    assert.deepEqual([main.sheet(), main.pill.hidden], [null, true], 'nothing waits: the list goes with the pill');
});

test('an open list is said again in another language', async t => {
    const previous = currentPayload();
    const main = mainPage(t, { windowEvents: true });
    t.after(() => setDictionary(previous));
    main.feed.scrollTop = 100 * ROW;
    main.waiting.snapshot(census({ questions: [question('q1')], actions: [action('restart', { attention_reason: 'restart' })] }));
    await main.press();
    setDictionary({ language: 'ru', entries: { 'Needs Resume after the restart.': { text: 'Ждёт Resume после перезапуска.' },
        'code:time.today': { text: 'Сегодня' }, '{n} waiting for you: show the list': { text: 'Ждут вас: {n}, показать список' } } });
    window.dispatchEvent(new Event('ouro:language-changed'));
    assert.deepEqual(main.listed().slice(1), [['Question q1?', ''], 'Сегодня', ['Task restart', 'Ждёт Resume после перезапуска.']]);
    assert.equal(main.shown().label, 'Ждут вас: 2, показать список');
    assert.deepEqual(pendingMisses(), [], 'a repaint in another language only reads translations');
});

test('the pill lands a target below the header\'s frosted edge, as every landing in the room does', async t => {
    const main = mainPage(t);
    // The header's edge reaches 32 px below it (style.css "A room's edges"); the test above pins the bar alone (72).
    const doc = main.page.ownerDocument;
    doc.defaultView = { getComputedStyle: node => ({
        getPropertyValue: name => (name === '--edge-reach' && node.className === 'chat-page-header' ? '32px' : '') }) };
    t.after(() => { delete doc.defaultView; });
    main.filler('2020-01-01T08:00:00Z');
    const first = main.card(question('first'));
    main.filler('2020-01-01T10:00:00Z');
    main.filler('2020-01-01T11:00:00Z');
    main.feed.scrollTop = 2 * ROW - 72;  // reading below the question
    main.waiting.snapshot(census({ questions: [question('first')] }));
    await main.press();
    assert.equal(first.getBoundingClientRect().top, 60 + 32 + 12, 'just under the header and its edge');
});

test('with no chosen language, the action pill lands on its explicit Resume door and focusing sends nothing', async t => {
    assert.equal(currentLanguage(), '', 'exercise the unchosen locale, not a chosen English locale');
    const posts = [];
    const main = mainPage(t, { fetchImpl: async (url, init) => { posts.push({ url, init }); return { ok: true, json: async () => ({ ok: true }) }; } });
    main.filler('2020-01-01T08:00:00Z');
    main.waiting.snapshot(census({ actions: [action('paused')] }));
    const message = main.actionNode('paused');
    main.scrollTo(0);  // the System row stands at the live edge, off screen
    assert.deepEqual(main.shown().text, '1 action');
    await main.press();
    const door = find(message, node => node.dataset.resumeRun === '1');
    assert.ok(door, 'the row\'s explicit Resume stands in its controls');
    assert.equal(message.getBoundingClientRect().top, 72, 'the System row lands under the header');
    assert.equal(document.activeElement, door, 'the landing focuses the existing door itself (owner 18.11, A)');
    assert.deepEqual(posts, [], 'focusing the door sends no operation');
    assert.equal(main.sheet(), null, 'a single one is gone to straight, with no list between');
});

test('a server locale Intl rejects still paints and lands the waiting pill without a request', async t => {
    const posts = [], previous = currentPayload();
    const main = mainPage(t, { windowEvents: true, fetchImpl: async (...args) => posts.push(args) });
    t.after(() => setDictionary(previous));
    main.filler('2020-01-01T08:00:00Z');
    const data = census({ actions: [action('paused')] });
    main.waiting.snapshot(data);
    const door = find(main.actionNode('paused'), node => node.dataset.resumeRun === '1');
    setDictionary({ language: 'zh-cmn-Hans', entries: { action: { text: '操作' },
        '{n} waiting for you: show the next one': { text: '查看下一个，共 {n} 项' } } });
    window.dispatchEvent(new Event('ouro:language-changed'));
    assert.equal(main.shown().text, '1 操作');
    assert.equal(main.shown().label, '查看下一个，共 1 项');
    assert.deepEqual(pendingMisses(), [], 'dictionary repaint only reads translations');
    main.waiting.snapshot(data);
    assert.equal(currentLanguage(), 'zh-cmn-Hans', 'no change to the language choice');
    await main.press();
    assert.equal(document.activeElement, door);
    assert.deepEqual(posts, []);
});

test('an action without a Resume of its own lands on its message', async t => {
    const main = mainPage(t);
    main.filler('2020-01-01T08:00:00Z');
    const wait = { wait_id: 'w', revision: 1, task_attempt: 1, state: 'waiting', reason: 'auth',
        requires_owner_action: true };
    main.waiting.snapshot(census({ actions: [action('access', { phase: 'working', pause_cause: undefined,
        can_resume: false, attention_reason: 'model_access', model_waits: { w: wait } })] }));
    const message = main.actionNode('access');
    main.scrollTo(0);
    await main.press();
    assert.equal(message.getBoundingClientRect().top, 72);
    assert.equal(document.activeElement, message, 'no explicit Resume: the message is the focus target');
    assert.equal(message.tabIndex, -1);
});

// A direct Main turn's wait is hosted by its own task card (chat.js, DESIGN "Subscription waits inside task cards"); the
// census names the same wait in `main_attention` too. One wait identity is one editor: no System copy of it, and the pill
// reaches the card's own row. A task's other waits, its Resume and every other task keep their System message.
test('a late native card takes over the same wait before another census; the pill and independent actions stay usable', async t => {
    // The card in the feed and its one wait row, as model_wait.js keeps it (`shownAt`, focusable for a landing).
    const onCard = new Map();
    const asked = [];
    let main;
    const cardRow = (taskId, waitId, ts, portal = false) => {
        const card = document.createElement('div');
        card.className = 'chat-live-card';
        if (portal) card.dataset.portal = '1';  // a work portal's pointer card (work_portal.js), not the wait's host
        stampNodeTimestamp(card, ts);
        const row = document.createElement('div');
        row.className = 'model-wait-row';
        row.dataset.waitId = waitId;
        row.tabIndex = -1;
        card.append(row);
        main.feed.append(card);
        card.getBoundingClientRect = () => box(main.feed.children.indexOf(card) * ROW - main.feed.scrollTop, 200);
        row.getBoundingClientRect = () => card.getBoundingClientRect();
        onCard.set(`${taskId}:${waitId}`, row);
        return row;
    };
    const cardWaits = {
        shownAt: (id, waitId) => { asked.push([id, waitId]); return onCard.get(`${id}:${waitId}`) || null; },
        matchesAt: (id, row) => onCard.has(`${id}:${row.wait_id}`) && row.task_attempt === 1 && row.revision === 1,
    };
    main = mainPage(t, { cardWaits: () => cardWaits });
    main.filler('2020-01-01T08:00:00Z');
    cardRow('split', 'w-card', '2020-01-01T09:30:00Z');
    cardRow('other', 'w-other', '2020-01-01T09:45:00Z', true);
    main.waiting.snapshot(census({ actions: [access('direct', { 'w-direct': wait('w-direct') }),
        access('split', { 'w-card': wait('w-card'), 'w-own': wait('w-own', { role: 'light' }) }),
        access('other', { 'w-other': wait('w-other', { refusal_code: 'api_key_billing' }) }),
        action('paused')] }));
    assert.ok(asked.some(([id, waitId]) => id === 'direct' && waitId === 'w-direct'), 'hosting is read for the exact wait');
    assert.ok(!asked.some(([id]) => id === 'paused'), 'a task without waits is never handed to a card');
    const first = main.actionNode('direct'), stamp = first.dataset.ts;
    assert.ok(first.querySelector('[data-wait-retry]'), 'the first snapshot has supplied its usable System editor');
    const paused = main.actionNode('paused');
    const resume = find(paused, node => node.dataset.resumeRun === '1');
    const direct = cardRow('direct', 'w-direct', '2020-01-01T09:00:00Z');
    main.waiting.refresh('direct');
    assert.equal(first.isConnected, false, 'no second census is necessary to take the shadow editor out');
    assert.equal(main.actionNode('direct'), null);
    assert.equal(direct.hidden, false);
    assert.deepEqual([main.actionNode('paused'), resume.disabled], [paused, false]);
    const waitRows = id => {
        const rows = [];
        const walk = node => { if (node.dataset?.waitId) rows.push(node.dataset.waitId); node.children.forEach(walk); };
        walk(main.actionNode(id));
        return rows;
    };
    assert.deepEqual(waitRows('split'), ['w-own'], 'a task\'s wait its card hosts leaves its message; its other wait stays');
    assert.deepEqual(waitRows('other'), ['w-other'], 'a work its portal points at keeps its System message and its editor');
    assert.ok(main.actionNode('paused'), 'a healthy neighbour keeps its message');
    main.scrollTo(0);
    assert.equal(main.shown().text, '4 actions', 'the card\'s wait still counts: each waiting task once');
    const landed = [];
    for (const id of ['direct', 'split', 'other', 'paused']) {
        await main.choose(`Task ${id}`);
        landed.push(direct.getBoundingClientRect().top === 72 ? 'card' : 'elsewhere');
        if (landed.at(-1) === 'card') assert.equal(document.activeElement, direct, 'keyboard focus lands on the wait row itself');
    }
    assert.deepEqual(landed, ['card', 'elsewhere', 'elsewhere', 'elsewhere'], 'its row reaches the card\'s own wait, and only it');
    // A later read whose wait the card no longer hosts brings its System message back: never lost.
    onCard.delete('direct:w-direct');
    main.waiting.snapshot(census({ actions: [access('direct', { 'w-direct': wait('w-direct') })] }));
    assert.deepEqual(waitRows('direct'), ['w-direct']);
    assert.equal(main.actionNode('direct').dataset.ts, stamp, 'fallback keeps the original place in history');
    // And a message whose wait its card comes to host leaves on that read: one editor again.
    onCard.set('direct:w-direct', direct);
    main.waiting.snapshot(census({ actions: [access('direct', { 'w-direct': wait('w-direct') })] }));
    assert.equal(main.actionNode('direct'), null);
    // A Resume or a passed deadline is the message's own door: the card's wait does not take it away.
    main.waiting.snapshot(census({ actions: [access('direct', { 'w-direct': wait('w-direct') }),
        { ...access('split', { 'w-card': wait('w-card') }), can_resume: true }] }));
    assert.equal(main.actionNode('direct'), null);
    assert.ok(main.actionNode('split'), 'a work that also offers Resume keeps its System message');
    main.waiting.snapshot(census({ actions: [{ ...access('direct', { 'w-direct': wait('w-direct') }), deadline_expired: true }] }));
    assert.ok(main.actionNode('direct'), 'a passed deadline keeps its System message and its Close');
    main.waiting.snapshot(census({ actions: [access('direct', { 'w-direct': wait('w-direct') })] }));
    assert.equal(main.actionNode('direct'), null);
    // A partial read keeps the card's target while its card shows it; a complete one without it lets it go.
    main.scrollTo(0);
    main.waiting.snapshot(census({ complete: false }));
    assert.equal(main.shown()?.text, '1 action');
    assert.equal(direct.inert, true, 'the retained native target does not retain its grant');
    main.waiting.snapshot(census());
    assert.equal(main.shown(), null);
    assert.equal(direct.inert, true, 'retirement does not grant the old native editor either');
});

test('the attention pill surfaces a hidden Team member before measuring and focusing its exact wait', async t => {
    const opened = [];
    let visible = false, native;
    const main = mainPage(t, { cardWaits: () => ({ shownAt: () => native, matchesAt: () => true }),
        surface: node => { opened.push(node); visible = true; return node; } });
    main.filler('2020-01-01T08:00:00Z');
    main.filler('2020-01-01T09:00:00Z');
    const team = document.createElement('div');
    team.className = 'chat-subagents';
    team.getBoundingClientRect = () => visible ? box(ROW - main.feed.scrollTop, 120) : box(0, 0);
    const child = document.createElement('div');
    child.className = 'chat-live-card subagent';
    child.dataset.mapPlace = 'off';
    child.getBoundingClientRect = team.getBoundingClientRect;
    native = document.createElement('div');
    native.tabIndex = -1;
    native.getBoundingClientRect = child.getBoundingClientRect;
    child.append(native);
    team.append(child);
    main.feed.children.at(-1).append(team);
    main.waiting.snapshot(census({ actions: [access('hidden-member', { w: wait('w') })] }));
    assert.equal(main.shown().text, '1 action');
    assert.equal(main.shown().down, true, 'the hidden member belongs to the parent below the composer');
    main.scrollTo(2 * ROW - 72);
    nextFrame();
    assert.equal(main.shown().down, false, 'the same parent is now above the reading area');
    assert.deepEqual(opened, [], 'measuring the scroll direction does not select a Team member');
    assert.equal(main.actionNode('hidden-member'), null, 'the member owns the one editor');
    await main.press();
    assert.deepEqual(opened, [native]);
    assert.equal(native.getBoundingClientRect().top, 72, 'scroll to the surfaced geometry, not the zero box');
    assert.equal(document.activeElement, native);
});

test('a late card leaves the System draft and its pending choice intact through reconnect and rebuild', async t => {
    nestWaitRows(t);
    let native, settle;
    const sent = [];
    const row = wait('edited');
    const body = census({ actions: [access('direct', { edited: row })] });
    const main = mainPage(t, { cardWaits: () => native, fetchImpl: async (url, init) => {
        if (url === '/api/decisions') {
            const post = JSON.parse(init.body);
            sent.push(post);
            const { request_id, revision, action } = post;
            return new Promise(resolve => { settle = () => resolve({ ok: true, status: 202,
                json: async () => ({ ok: true, wait: { ...row, pending_action: { request_id, revision, action } } }) }); });
        }
        const value = url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] };
        return { ok: true, json: async () => value };
    } });
    main.waiting.snapshot(body);
    const message = main.actionNode('direct');
    message.querySelector('[data-wait-change]').click();
    await turn();
    const field = message.querySelector('[data-model-role-model]');
    const save = message.querySelector('[data-wait-persist]');
    assert.ok(field, 'the model picker opened');
    field.value = 'my-draft';
    save.checked = true;
    field.focus();

    const newCard = () => {
        const root = document.createElement('div'), timelineEl = document.createElement('div');
        root.append(timelineEl);
        return { root, timelineEl, phaseEl: document.createElement('span') };
    };
    let card = newCard();
    native = createModelWaitController({ getRecord: id => id === 'direct' ? card : null,
        onChange: id => main.waiting.refresh(id) });
    t.after(() => native.destroy());
    main.feed.append(card.root);
    native.observe('direct', { model_waits: { edited: row } });
    const duplicate = native.shownAt('direct', 'edited');
    assert.deepEqual([duplicate.hidden, duplicate.inert, document.activeElement], [true, true, field]);
    assert.equal(message.querySelector('[data-model-role-model]'), field);
    duplicate.querySelector('[data-wait-retry]').click();
    assert.equal(sent.length, 0, 'the hidden duplicate cannot send a Retry');
    const retry = message.querySelector('[data-wait-retry]');
    assert.equal(retry.closest('.model-wait-row').hidden, false, 'the System wait still shows its Retry');
    main.waiting.setConnected(false);
    retry.click();
    assert.equal(sent.length, 0, 'the disconnected System editor cannot send before a request is pending');
    main.waiting.setConnected(true);
    main.waiting.snapshot(body);
    retry.click();
    await turn();
    assert.equal(sent.length, 1);
    assert.equal(sent[0].decision_id, 'model_wait:direct:edited');
    assert.equal(retry.disabled, true, 'the POST disables Retry before the socket drops');

    main.waiting.setConnected(false);
    card.root.remove();
    native.resetViews();
    card = newCard();
    native.refresh('direct'); // history paints the recreated card before it mounts
    main.feed.append(card.root);
    await Promise.resolve();
    assert.equal(native.shownAt('direct', 'edited'), duplicate, 'the native controller reuses its keyed view');
    assert.equal(duplicate.hidden, true, 'the rebuilt card does not expose another editor');
    assert.equal(main.actionNode('direct'), message);
    const systemWaits = message.querySelector('.model-waits');
    assert.equal(systemWaits.inert, true);
    main.waiting.setConnected(true);
    assert.equal(systemWaits.inert, true, 'socket open alone does not grant the System controls');
    main.waiting.snapshot(body);
    assert.equal(systemWaits.inert, false);
    assert.equal(message.querySelector('[data-wait-retry]'), retry, 'the confirmed census kept the same control');
    assert.equal(retry.disabled, true, 'the request is still in flight');
    retry.click();
    duplicate.querySelector('[data-wait-retry]').click();
    assert.equal(sent.length, 1, 'neither surface can send again during the original POST');
    settle();
    await turn();
    main.waiting.snapshot(body); // same revision, without the server's pending receipt
    assert.equal(retry.disabled, true, 'server acceptance remains pending until the task applies it');
    retry.click();
    assert.equal(message.querySelector('[data-model-role-model]'), field);
    assert.deepEqual([field.value, save.checked, sent.length], ['my-draft', true, 1]);
    native.observe('direct', { model_waits: { edited: { ...row, revision: 2, state: 'resolved' } } });
    assert.equal(main.actionNode('direct'), null, 'a newer native settlement withdraws the old System editor');
    assert.equal(native.shownAt('direct', 'edited'), null);
});

// ElementStub normally flattens top-level markup. These tests exercise real wait controls: a
// browser hides only the auto-continue label, and the model editor is inside the picker.
function nestWaitRows(t, picker = false) {
    const proto = ElementStub.prototype;
    const html = Object.getOwnPropertyDescriptor(proto, 'innerHTML');
    Object.defineProperty(proto, 'innerHTML', { ...html, set(value) {
        if (!this.classList.contains('model-wait-row') && !(picker && this.classList.contains('model-role-editor'))) {
            return html.set.call(this, value);
        }
        // The existing fixture already parses descendants inside a top-level figure.
        html.set.call(this, `<figure>${value}</figure>`);
        const wrapper = this.firstElementChild;
        const children = [...wrapper.children];
        wrapper.remove();
        this.append(...children);
    } });
    t.after(() => Object.defineProperty(proto, 'innerHTML', html));
}

for (const before of ['idle', 'draft', 'sending']) {
    test(`conversion of a waiting Main card exposes one editor (${before})`, async t => {
        nestWaitRows(t);
        const id = 'turn', row = wait('access');
        const body = project => census({ actions: [{ ...access(id, { access: row }),
            chat_id: project ? 12 : 1, project_id: project ? 'build' : '', kind: 'direct_chat', cancelable: false }] });
        const posts = [];
        let native, accept;
        const main = mainPage(t, { cardWaits: () => native, fetchImpl: async (url, init) => {
            if (url === '/api/decisions') {
                const post = JSON.parse(init.body);
                posts.push(post);
                return new Promise(resolve => { accept = () => resolve({ ok: true, status: 202, json: async () => ({
                    ok: true, wait: { ...row, pending_action: { request_id: post.request_id, revision: row.revision, action: 'retry' } },
                }) }); });
            }
            const value = url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] };
            return { ok: true, json: async () => value };
        } });
        const card = { groupId: id, root: document.createElement('div'), timelineEl: document.createElement('div') };
        card.root.className = 'chat-live-card';
        card.root.dataset.taskId = id;
        card.root.append(card.timelineEl);
        main.feed.append(card.root);
        native = createModelWaitController({ getRecord: () => card, onChange: main.waiting.refresh });
        t.after(() => native.destroy());
        native.observe(id, { model_waits: { access: row } });
        const original = native.shownAt(id, row.wait_id);
        const usable = () => main.feed.querySelectorAll('[data-wait-id="access"]').filter(node => !node.hidden && !node.inert);
        main.waiting.snapshot(body(false));
        assert.deepEqual(usable(), [original]);

        let draft;
        if (before === 'draft') {
            original.querySelector('[data-wait-change]').click();
            await turn();
            draft = original.querySelector('[data-model-role-model]');
            draft.value = 'unsaved-choice';
            draft.focus();
        } else if (before === 'sending') {
            original.querySelector('[data-wait-retry]').click();
            await turn();
            assert.equal(posts.length, 1, 'the native card started a POST before conversion');
        }
        assert.equal(bindWorkPortal(card, { id: 'build', name: 'Build' }), true);
        main.waiting.snapshot(body(true));
        const visible = before === 'idle' ? main.actionNode(id)?.querySelector('[data-wait-id="access"]') : original;
        assert.ok(visible, 'the wait does not disappear into the portal');
        assert.deepEqual(usable(), [visible]);
        if (before !== 'idle') assert.equal(main.actionNode(id), null, 'no competing System editor while this one is in use');
        if (draft) {
            assert.equal(document.activeElement, draft);
            assert.equal(draft.value, 'unsaved-choice');
        }
        if (before === 'idle') {
            assert.equal(original.hidden && original.inert, true);
            original.querySelector('[data-wait-retry]').click();
            assert.deepEqual(posts, [], 'the old portal editor cannot send');
        }

        const retry = visible.querySelector('[data-wait-retry]');
        retry.click();
        await turn();
        main.waiting.snapshot(body(true));
        assert.deepEqual(usable(), [visible]);
        retry.click();
        assert.equal(posts.length, 1, 'a repaint during the POST adds no decision and no second door');
        assert.equal(posts[0].decision_id, 'model_wait:turn:access');
        accept();
        await turn();

        main.waiting.snapshot(census());
        main.scrollTo(20 * ROW);
        main.rest();
        assert.deepEqual(usable(), [], 'retiring the action never reactivates the old portal editor');
        assert.equal(main.actionNode(id), null);
    });
}

function portalWaitPage(t, fetchImpl, chatId = 1) {
    browserQueries(t);
    nestWaitRows(t, true);
    const env = installDom(fetchImpl), previousCss = globalThis.CSS;
    globalThis.CSS = { escape: value => String(value) };
    document.body = env.mount;
    const handlers = socketListeners();
    let online = true;
    const instance = createChatInstance({ chatId, projectId: chatId === 1 ? '' : 'build', idPrefix: 'chat', mountEl: env.mount, updateUnreadBadge() {},
        ws: { on: handlers.on, isConnected: () => online },
        state: { activePage: 'chat', projectChatIds: new Set([12]), unreadCount: 0 },
        stateSnapshots: { gate: async () => null },
    });
    t.after(() => { instance.destroy(); restoreDom(env.prior); globalThis.CSS = previousCss; });
    return { instance, feed: document.byId.get('chat-messages'), handlers,
        disconnect() { online = false; handlers.get('close')(); },
        reconnect() { online = true; handlers.get('open')(); } };
}

const liveWaitFrame = (chat, id, chatId, rows) => chat({ task_id: id, chat_id: chatId, role: 'system',
    system_type: 'task_model_wait', model_waits: rows, ts: '2020-01-01T09:00:00Z' });

test('a first and a replacement Main API wait stay inert until that exact wait id is named by attention', async t => {
    const id = 'card-first', first = wait('first'), light = wait('light', { role: 'light' });
    const second = wait('second', { revision: 3, refusal_code: 'api_key_billing' }), posts = [];
    let reply = first;
    const { instance, feed, handlers, disconnect, reconnect } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') posts.push(JSON.parse(init.body));
        return { ok: true, json: async () => ({ ok: true, wait: reply }) };
    });
    const show = (rows, complete = true) => instance.hydrateStateSnapshot({ supervisor_ready: true,
        ...census({ complete, actions: [access(id, rows)] }) });
    const chat = handlers.get('chat');
    chat({ task_id: id, chat_id: 1, _is_direct_chat: true, role: 'assistant', is_progress: true, content: 'Before the refusal.' });
    liveWaitFrame(chat, id, 1, { first, light });
    const card = walkCard(feed, id);
    const row = key => card.querySelector(`[data-wait-id="${key}"]`);
    const press = key => row(key).querySelector('[data-wait-retry]').click();
    assert.equal(row('first').inert, true, 'the first live frame does not grant an action');
    press('first');
    show({ light }, false);
    assert.equal(row('first').inert, true);
    assert.equal(row('light').inert, false, 'the body still vouches for its named wait');
    instance.hydrateStateSnapshot(null);
    press('first');
    assert.deepEqual(posts, []);

    show({ first, light });
    assert.equal(row('first').inert, false);
    press('first');
    await turn();
    assert.deepEqual(posts.map(post => post.decision_id), [`model_wait:${id}:first`]);
    reply = second;
    liveWaitFrame(chat, id, 1, { first: { ...first, revision: 2, state: 'resolved' }, second });
    assert.equal(row('first'), null);
    assert.equal(row('second').inert, true, 'the server creates a new identity after Retry');
    show({ first, light }, false);
    press('second');
    disconnect();
    show({ second, light });
    press('second');
    reconnect();
    press('second');
    assert.deepEqual(posts.map(post => post.decision_id), [`model_wait:${id}:first`]);
    show({ second, light });
    assert.equal(row('second').inert, false);
    press('second');
    await turn();
    assert.deepEqual(posts.map(({ decision_id, revision, action }) => [decision_id, revision, action]), [
        [`model_wait:${id}:first`, 1, 'retry'], [`model_wait:${id}:second`, 3, 'retry'],
    ]);
});

test('a Project API wait takes authority from its census in preparing and thinking, never a gap or outage', async t => {
    const id = 'project-native', waitRow = wait('api', { revision: 2 }), posts = [];
    const { instance, feed, handlers, disconnect, reconnect } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') posts.push(JSON.parse(init.body));
        return { ok: true, json: async () => url === '/api/decisions' ? { ok: true, wait: waitRow }
            : url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] } };
    }, 12);
    const activity = { activity_id: id, kind: 'direct_chat', chat_id: 12, project_id: 'build', phase: 'preparing',
        task_attempt: 1, model_waits: { api: waitRow } };
    const show = (rows, complete = true) => instance.hydrateStateSnapshot({ supervisor_ready: true,
        active_chat_activities_complete: complete, active_chat_activities: rows });
    liveWaitFrame(handlers.get('chat'), id, 12, { api: waitRow });
    const original = walkCard(feed, id).querySelector('[data-wait-id="api"]');
    const retry = original.querySelector('[data-wait-retry]');
    show([{ ...activity, chat_id: 13 }]);
    assert.equal(original.inert, true, 'another Project cannot vouch even for the same ids');
    retry.click();
    show([{ ...activity, carrier: 'awaiting' }]);
    assert.equal(original.inert, true, 'a lane with no carrier cannot vouch for an old wait');
    retry.click();
    show([activity]);  // No main_attention at all; an inline actor has no lane carrier field.
    assert.equal(original.inert, false);
    original.querySelector('[data-wait-change]').click();
    await turn();
    const input = original.querySelector('[data-model-role-model]');
    input.value = 'project-only-draft';
    for (const fn of input.listeners.get('input')) fn({ target: input });
    input.focus();
    const apply = original.querySelector('[data-wait-apply]');
    const proveHeld = () => {
        assert.equal(original.inert, true);
        retry.click(); apply.click();
        assert.deepEqual(posts, []);
        assert.equal(original.querySelector('[data-model-role-model]'), input);
        assert.equal(input.value, 'project-only-draft');
    };
    show([], false);
    proveHeld();
    for (const phase of ['queued', 'budget_pausing', 'budget_paused', 'unknown']) {
        show([{ ...activity, phase }]);
        proveHeld();
    }
    show([{ ...activity, phase: 'thinking' }]);
    assert.equal(original.inert, false);
    disconnect();
    show([activity]); // HTTP may finish while the socket is closed.
    proveHeld();
    reconnect();
    proveHeld();
    show([{ ...activity, model_waits: { api: { ...waitRow, revision: 1 } } }]);
    proveHeld();
    show([activity]);
    assert.equal(original.inert, false);
    apply.click();
    await turn();
    assert.deepEqual(posts.map(({ decision_id, revision, action }) => [decision_id, revision, action]),
        [[`model_wait:${id}:api`, 2, 'switch']]);
    assert.match(posts[0].model, /project-only-draft$/);
});

test('a Project helper requires its named member wait and discards a task detail from before the gap', async t => {
    const id = 'helper', row = wait('api', { revision: 2 }), pending = [], posts = [];
    const main = mainPage(t);
    nestWaitRows(t);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl);
    main.feed.append(root);
    const controller = createModelWaitController({ chatId: 12,
        getRecord: () => ({ root, timelineEl, isSubagent: true }),
        readDetail: taskId => new Promise(resolve => pending.push({ taskId, resolve })),
        send: async body => { posts.push(body); return { ok: true, wait: row }; },
    });
    t.after(() => controller.destroy());
    const named = { confirmed: true, queue_attempt: row.task_attempt,
        turn: [{ kind: 'action', task_id: id, code: 'model_access', wait_id: row.wait_id }] };
    const show = member => controller.roomSnapshot({ supervisor_ready: true, active_chat_activities: [],
        works: [{ room: '12', members: { states: { [id]: member } } }] }, true);
    controller.observe(id, { model_waits: { api: row } });
    const node = controller.shownAt(id, 'api'), retry = node.querySelector('[data-wait-retry]');
    show(named);
    show(named);
    assert.deepEqual(pending.map(item => item.taskId), [id]);
    assert.equal(node.inert, true, 'the room reports a wait id, not a usable revision');
    show({ ...named, turn: [] });
    show(named);
    pending[0].resolve({ model_waits: { api: row } });
    await turn();
    assert.equal(node.inert, true, 'the pre-gap task detail is no longer current');
    retry.click();
    assert.deepEqual(posts, []);
    pending[1].resolve({ model_waits: { api: row } });
    await turn();
    assert.equal(node.inert, false);
    retry.click();
    await turn();
    assert.deepEqual(posts.map(({ decision_id, revision }) => [decision_id, revision]), [[`model_wait:${id}:api`, 2]]);
});

test('a Main wait converted before its first attention row is hidden on the idle portal', async t => {
    const id = 'moving-unconfirmed', row = wait('api'), posts = [];
    const { instance, feed, handlers } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') posts.push(JSON.parse(init.body));
        return { ok: true, json: async () => ({ ok: true, wait: row }) };
    });
    const chat = handlers.get('chat');
    chat({ task_id: id, chat_id: 1, _is_direct_chat: true, role: 'assistant', is_progress: true, content: 'Starting.' });
    liveWaitFrame(chat, id, 1, { api: row });
    const card = walkCard(feed, id), original = card.querySelector('[data-wait-id="api"]');
    assert.deepEqual([original.hidden, original.inert], [false, true]);
    chat({ task_id: id, chat_id: 1, role: 'system', system_type: 'project_started',
        project_id: 'build', project_name: 'Build', content: 'Moved into Build', ts: '2020-01-01T10:00:00Z' });
    assert.deepEqual([card.dataset.portal, original.hidden, original.inert], ['1', true, true]);
    original.querySelector('[data-wait-retry]').click();
    assert.deepEqual(posts, []);
    instance.hydrateStateSnapshot({ supervisor_ready: true, ...census({ actions: [{ ...access(id, { api: row }), chat_id: 12 }] }) });
    const system = feed.querySelector('[data-owner-action]').querySelector('[data-wait-id="api"]');
    assert.deepEqual(feed.querySelectorAll('[data-wait-id="api"]').filter(node => !node.hidden && !node.inert), [system]);
    system.querySelector('[data-wait-retry]').click();
    await turn();
    assert.deepEqual(posts.map(post => post.decision_id), [`model_wait:${id}:api`]);
});

test('native Main withholds Retry and Switch through an attention gap and reconnect, then reuses its draft and pending receipt', async t => {
    const id = 'direct-access', first = wait('primary', { availability_observation: 'unavailable' });
    const light = wait('light', { role: 'light' });
    const posts = [], json = (body, status = 200) => ({ ok: true, status, json: async () => body });
    let current = first;
    const { instance, feed, handlers, disconnect, reconnect } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') {
            const post = JSON.parse(init.body);
            posts.push(post);
            const { request_id, action, revision } = post;
            return json({ ok: true, wait: { ...current, pending_action: { request_id, action, revision } } }, 202);
        }
        return json(url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] });
    });
    const show = (offered, complete = true) => {
        const activity = { activity_id: id, chat_id: 1, project_id: '', kind: 'direct_chat', task_attempt: 1,
            phase: 'working', model_waits: offered };
        instance.hydrateStateSnapshot({ ...census({ complete, actions: [{ ...access(id, offered), ...activity }] }),
            supervisor_ready: true, active_chat_activities_complete: complete, active_chat_activities: [activity] });
    };
    const chat = handlers.get('chat');
    chat({ task_id: id, chat_id: 1, _is_direct_chat: true, role: 'assistant', is_progress: true,
        content: 'Reading this work.', ts: '2026-10-08T10:00:00Z' });
    show({ primary: first, light });
    const card = walkCard(feed, id);
    const original = card.querySelector('[data-wait-id="primary"]');
    const independent = card.querySelector('[data-wait-id="light"]');
    assert.ok(original && independent && !original.inert && !independent.inert);
    assert.equal(feed.querySelector('[data-owner-action]'), null, 'the native card, not System, owns both waits');
    original.querySelector('[data-wait-change]').click();
    await turn();
    const input = original.querySelector('[data-model-role-model]');
    input.value = 'replacement-test';
    for (const fn of input.listeners.get('input')) fn({ target: input });
    const retry = original.querySelector('[data-wait-retry]'), apply = original.querySelector('[data-wait-apply]');
    const save = original.querySelector('[data-wait-persist]');
    save.checked = true;
    assert.equal(apply.disabled, false, 'Switch has a valid editor before the gap');
    const noPost = async () => {
        // ElementStub dispatches these clicks even under inert; the real submission path must send neither.
        retry.click();
        apply.click();
        await turn();
        assert.deepEqual(posts, []);
        assert.deepEqual([original.inert, original.hidden, original.querySelector('[data-model-role-model]'), input.value, save.checked],
            [true, false, input, 'replacement-test', true]);
    };
    show({ light }, false);  // same task is present, but this exact wait is not vouched for
    assert.ok(!independent.inert && !independent.querySelector('[data-wait-retry]').disabled);
    await noPost();
    show({ primary: first, light }, false);
    assert.equal(original.inert, false, 'a positive addressed row is usable even while another read is incomplete');
    current = { ...first, revision: 2, refusal_code: 'api_key_billing' };
    chat({ task_id: id, chat_id: 1, role: 'system', system_type: 'task_model_wait', model_waits: { primary: current },
        ts: '2026-10-08T10:01:00Z' }); // the mounted row updates in place without a new attention read
    await noPost();
    assert.ok(!independent.inert);
    show({ primary: first, light });
    await noPost();
    show({ primary: current, light });
    assert.equal(original.inert, false, 'the current revision restores this editor');

    disconnect();
    await noPost();
    show({ primary: current, light });
    await noPost();
    reconnect();
    await noPost();
    show({ primary: current, light });
    assert.equal(original.inert, false);
    apply.click();
    await turn();
    assert.deepEqual(posts.map(({ decision_id, revision, action, persist_role }) => [decision_id, revision, action, persist_role]),
        [[`model_wait:${id}:primary`, 2, 'switch', true]], 'fresh evidence restores the same real control');
    assert.match(posts[0].model, /replacement-test$/);

    instance.hydrateStateSnapshot(null);
    show({ primary: current, light }); // the same revision without the newly accepted request
    retry.click();
    apply.click();
    assert.deepEqual([original.inert, retry.disabled, apply.disabled, posts.length], [false, true, true, 1]);
    assert.match(original.querySelector('[data-wait-notice]').textContent, /Request accepted/);
    assert.equal(original.querySelector('[data-model-role-model]'), input);
});

async function nativeConfirmation(t, { lateWinner }) {
    const id = 'needs-confirmation', row = wait('primary');
    const body = census({ actions: [access(id, { primary: row })] });
    const winner = { request_id: 'accepted-in-other-tab', revision: row.revision, action: 'retry' };
    const claimed = census({ actions: [access(id, { primary: { ...row, pending_action: winner } })] });
    const posts = [];
    let native, answer;
    const main = mainPage(t, { cardWaits: () => native });
    nestWaitRows(t, true);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl);
    main.feed.append(root);
    native = createModelWaitController({ getRecord: () => ({ root, timelineEl }), onChange: main.waiting.refresh,
        read: async url => url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] },
        confirm: () => new Promise(resolve => { answer = resolve; }),
        send: async sent => {
            posts.push(sent);
            if (sent.action === 'switch' && !sent.recipient_confirmation) throw Object.assign(new Error('Confirm the recipients'), {
                body: { reason_code: 'remote_recipient_unconfirmed', recipients: { fingerprint: 'test' } },
            });
            return { ok: true, wait: row };
        },
    });
    t.after(() => native.destroy());
    native.observe(id, { model_waits: { primary: row } });
    main.waiting.snapshot(body);
    const original = native.shownAt(id, 'primary');
    original.querySelector('[data-wait-change]').click();
    await turn();
    const apply = original.querySelector('[data-wait-apply]'), repeat = original.querySelector('[data-wait-repeat]');
    const field = original.querySelector('[data-model-role-model]'), save = original.querySelector('[data-wait-persist]');
    field.value = 'replacement-draft';
    for (const fn of field.listeners.get('input')) fn({ target: field });
    save.checked = true;
    apply.click();
    await turn();
    assert.equal(posts.length, 1, 'the first request asked for confirmation while the wait was current');
    assert.equal(typeof answer, 'function');
    main.waiting.setConnected(false);
    answer({ fingerprint: 'test' });
    await turn();
    assert.equal(posts.length, 1, 'the already-open dialog cannot dispatch a second request while unconfirmed');
    const notice = original.querySelector('[data-wait-notice]');
    assert.match(notice.textContent, /Status unavailable$/);
    assert.equal(repeat.hidden, true, 'the unsent Switch is not a retryable POST');

    main.waiting.setConnected(true);
    assert.match(notice.textContent, /Status unavailable$/, 'reconnect alone does not confirm the wait');
    if (!lateWinner) {
        main.waiting.snapshot(body);
        assert.equal(notice.textContent, 'Your choice was not sent.', 'the same row can regain proof without a new claim');
        apply.click();
        await turn();
        assert.equal(posts.length, 2, 'the current editor opens a new confirmation');
    }
    main.waiting.snapshot(claimed);
    assert.equal(original.inert, false, 'the same live row and revision now have a different claim');
    if (!lateWinner) answer({ fingerprint: 'test' });
    await turn();
    const previews = lateWinner ? 1 : 2;
    assert.equal(posts.length, previews, 'learning the accepted Retry does not submit or reopen the old Switch');
    assert.equal(notice.textContent, 'Your choice was not sent. Earlier accepted request: Try again. '
        + 'Waiting for the task to apply it. Retry resends the earlier request.');
    assert.deepEqual([original.querySelector('[data-model-role-model]'), field.value, save.checked], [field, 'replacement-draft', true]);
    assert.deepEqual([repeat.hidden, repeat.disabled], [false, false]);
    repeat.click();
    await turn();
    assert.deepEqual(posts.slice(previews), [{ ...winner, decision_id: `model_wait:${id}:primary` }]);
    assert.equal(repeat.hidden, true);
    native.observe(id, { model_waits: { primary: { ...row, revision: 2, applied_request_id: winner.request_id,
        pending_action: { request_id: 'next-claim', revision: 2, action: 'retry' } } } });
    assert.equal(notice.textContent, 'Request accepted; waiting for the task to apply it.',
        'a new claim does not inherit the choice withheld for the retired request');
}

test('a withheld native Main wait does not POST a remote confirmation that was already open', t => {
    return nativeConfirmation(t, { lateWinner: false });
});

test('native Main keeps the unsent Switch when the first recovered census shows the accepted Retry', t => {
    return nativeConfirmation(t, { lateWinner: true });
});

test('Main gives its mounted helper the exact choice another tab accepted without any activity row or worker frame', async t => {
    const id = 'main-helper', posts = [];
    const row = wait('primary', { revision: 4, model_wait_owner_id: 'helper-owner', role: 'subagent:Helper' });
    const claim = { request_id: 'other-tab', revision: row.revision, action: 'retry' };
    const pending = { ...row, pending_action: claim };
    let native;
    const main = mainPage(t, { cardWaits: () => native });
    nestWaitRows(t, true);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.className = 'chat-live-card subagent';
    root.append(timelineEl);
    main.feed.append(root);
    native = createModelWaitController({ chatId: 1, getRecord: () => ({ root, timelineEl, isSubagent: true }),
        onChange: main.waiting.refresh,
        read: async url => url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] },
        send: async body => { posts.push(body); return { ok: true, wait: pending }; },
    });
    t.after(() => native.destroy());
    const show = (said, complete = true) => main.waiting.snapshot({ supervisor_ready: true,
        active_chat_activities: [], active_chat_activities_complete: true,
        ...census({ complete, actions: said ? [Object.assign(access(id, { primary: said }), {
            chat_id: 1, project_id: '', parent_task_id: 'main-root', task_attempt: 1,
        })] : [] }) });
    native.observe(id, { model_waits: { primary: row } });
    const original = native.shownAt(id, 'primary');
    const retry = original.querySelector('[data-wait-retry]'), repeat = original.querySelector('[data-wait-repeat]');
    show({ ...pending, model_wait_owner_id: 'different-owner' });
    assert.deepEqual([original.inert, repeat.hidden], [true, true], 'the same id and revision are not the same owner');
    retry.click();
    assert.deepEqual(posts, []);
    show(row);
    assert.deepEqual([original.inert, retry.disabled, repeat.hidden], [false, false, true]);
    original.querySelector('[data-wait-change]').click();
    await turn();
    const field = original.querySelector('[data-model-role-model]'), save = original.querySelector('[data-wait-persist]');
    field.value = 'unsent-helper-draft';
    save.checked = true;
    field.focus();

    show(pending); // the gateway recorded the claim but could not deliver mail; revision did not change
    assert.equal(main.actionNode(id), null, 'Main keeps just the helper’s editor, not a System shadow');
    assert.equal(original.querySelector('[data-model-role-model]'), field);
    assert.deepEqual([field.value, save.checked, document.activeElement], ['unsent-helper-draft', true, original]);
    assert.deepEqual([original.inert, retry.disabled, repeat.hidden], [false, true, false]);
    assert.match(original.querySelector('[data-wait-notice]').textContent, /Request accepted/);
    retry.click();
    show(null, false);
    assert.equal(original.inert, true, 'a partial read without this row withholds the chosen request too');
    repeat.click();
    main.waiting.setConnected(false);
    show(pending);
    assert.equal(original.inert, true);
    main.waiting.setConnected(true);
    repeat.click();
    assert.deepEqual(posts, [], 'neither a missing row nor a reconnect can replay the accepted request');
    show(row); // a stale same-revision read does not undo the accepted request
    assert.deepEqual([original.inert, retry.disabled, repeat.hidden], [false, true, false]);
    repeat.click();
    await turn();
    assert.deepEqual(posts, [{ ...claim, decision_id: `model_wait:${id}:primary` }]);
    native.observe(id, { model_waits: { primary: { ...row, revision: 5, state: 'resolved',
        requires_owner_action: false, applied_request_id: claim.request_id } } });
    show(pending);
    assert.deepEqual([original.isConnected, main.actionNode(id)], [false, null], 'a stale offer does not reopen the wait');
});

const reviewWait = (id, patch = {}) => wait(id, { refusal_code: undefined, role: 'reviewer:one',
    model: 'claudexor::codex=exact-model', model_wait_owner_id: 'review-owner',
    review_operation: { owner_id: 'review-owner', retry_key: 'wave', slot_id: 'one' }, ...patch });

for (const exit of ['pause', 'finish', 'converted-finish', 'converted-finish with a competing tab',
    'converted-finish with a Retry seen before the addressed read', 'converted-finish with a Retry found by the addressed read',
    'converted-finish with a Retry recovered after a null GET', 'converted-finish with a Retry recovered after a failed GET']) {
    test(`the mounted Main review editor survives ${exit} only on an exact live operation read`, async t => {
        let native, confirmSwitch;
        const id = 'review-author', converted = exit.startsWith('converted-finish');
        const competing = exit === 'converted-finish with a competing tab';
        const beforeRead = exit.includes('Retry seen before'), lateWinner = exit.includes('Retry recovered after');
        const failedRead = exit.endsWith('failed GET'), unsent = beforeRead || lateWinner || exit.includes('Retry found by');
        const lostRetryReply = 'The Retry reply was lost';
        let project = { chat_id: 1, project_id: '' };
        const hostReads = [], posts = [];
        const json = value => ({ ok: true, json: async () => value });
        const main = mainPage(t, { cardWaits: () => native, fetchImpl: (url, init) => {
            hostReads.push({ url, init });
            return new Promise((resolve, reject) => Object.assign(hostReads.at(-1), { answer: body => resolve(json(body)), reject }));
        } });
        nestWaitRows(t, true);
        const card = { groupId: id, root: document.createElement('div'), timelineEl: document.createElement('div'),
            footEndEl: document.createElement('div') };
        card.root.className = 'chat-live-card';
        card.root.dataset.taskId = id;
        card.root.append(card.timelineEl, card.footEndEl);
        main.feed.append(card.root);
        const review = reviewWait('review', { revision: 7 });
        const winner = { request_id: 'other-tab', revision: review.revision, action: unsent ? 'retry' : 'switch',
            ...(unsent ? {} : { model: 'openai::other-draft', credential_profile_id: '', use_local: false, persist_role: true }) };
        const claimed = unsent ? { ...review, pending_action: winner } : { ...review, saved_request_id: winner.request_id,
            pending_action: { ...winner, recipient: { engine: 'host-owned' } } };
        const author = wait('author');
        const show = (rows, complete = true) => main.waiting.snapshot({ supervisor_ready: true,
            ...census({ complete, actions: rows ? [{ ...access(id, rows), ...project, cancelable: false, task_attempt: 1 }] : [] }) });
        const proof = (row = review) => ({ review_wait: { task_id: id, ...project, wait: row } });
        native = createModelWaitController({ chatId: 1, getRecord: () => card, onChange: main.waiting.refresh,
            read: async url => url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] },
            confirm: () => new Promise(resolve => { confirmSwitch = resolve; }),
            send: async body => {
                posts.push(body);
                if (!converted) return { ok: true, wait: { ...review, state: 'resolved', revision: 8 } };
                if (unsent) {
                    if (posts.length === 1) throw Object.assign(new Error('Confirm the recipients'), { status: 409,
                        body: { reason_code: 'remote_recipient_unconfirmed', recipients: { fingerprint: 'test' } } });
                    if (failedRead && posts.length === 2) throw new Error(lostRetryReply);
                    return { ok: true, duplicate: true, applied: false, wait: claimed };
                }
                if (competing) {
                    if (posts.length === 1) throw Object.assign(new Error('Another request was accepted first'), { status: 409,
                        body: { reason_code: 'model_wait_action_pending', applied: false, saved: false, wait: claimed } });
                    return { ok: true, duplicate: true, applied: false, saved: true, wait: claimed };
                }
                const { request_id, revision, action } = body;
                // A live operation can accept this revision before applying it. No Main
                // frame will bring the application after conversion (its address is 12).
                return { ok: true, state: 'waiting', applied: false, saved: true,
                    wait: { ...review, saved_request_id: request_id, pending_action: { request_id, revision, action } } };
            },
        });
        t.after(() => native.destroy());
        native.observe(id, { model_waits: { author, review } });
        show({ author, review });
        const original = native.shownAt(id, 'review'), authorView = native.shownAt(id, 'author');
        assert.equal(original.inert, false);
        original.querySelector('[data-wait-change]').click();
        await turn();
        const field = original.querySelector('[data-model-role-model]'), save = original.querySelector('[data-wait-persist]');
        field.value = 'replacement-draft';
        for (const fn of field.listeners.get('input')) fn({ target: field });
        save.checked = true;
        field.focus();
        if (converted) {
            assert.equal(bindWorkPortal(card, { id: 'build', name: 'Build' }), true);
            main.waiting.holdPortal(card);
            project = { chat_id: 12, project_id: 'build' };
            show({ author, review });
            assert.equal(original.inert, false, 'the converted editor still has its own exact offer');
        }
        if (exit !== 'pause') {
            card.finished = true;
            native.finish(id);
        }

        const retry = original.querySelector('[data-wait-retry]');
        show(null, false);
        retry.click();
        assert.deepEqual([original.inert, hostReads.length, posts.length], [true, 0, 0]);
        show(null);
        show(null);
        assert.deepEqual(hostReads.map(read => read.url), [`/api/tasks/${id}?review_wait=review`], 'same census reads nothing twice');
        if (exit === 'pause') assert.equal(authorView.inert, true, 'the author’s suspended API wait stays unavailable');
        else assert.equal(authorView.isConnected, false, 'the author’s wait ends with the author');
        hostReads[0].reject(new Error('The first GET was lost'));
        await turn();
        assert.deepEqual([original.inert, field.value, save.checked, posts.length], [true, 'replacement-draft', true, 0]);
        show(null); // exact same complete census, no revision/room/socket change
        assert.deepEqual(hostReads.map(read => read.url), Array(2).fill(`/api/tasks/${id}?review_wait=review`));
        hostReads[1].answer(proof());
        await turn();
        assert.deepEqual([original.inert, original.querySelector('[data-model-role-model]'), field.value, save.checked],
            [false, field, 'replacement-draft', true]);
        show(null, false);
        show(null);
        const disconnectedRead = hostReads.at(-1);
        main.waiting.setConnected(false);
        disconnectedRead.answer(proof()); // this read belongs to the closed socket
        await turn();
        assert.equal(original.inert, true);
        main.waiting.setConnected(true);
        retry.click();
        show(null);
        hostReads.at(-1).answer(proof({ ...review, review_operation: { ...review.review_operation, slot_id: 'other' } }));
        await turn();
        retry.click();
        assert.deepEqual([original.inert, posts.length], [true, 0], 'a positive response about a different seat grants nothing');

        const recheck = async (gap = false) => {
            if (gap) show(null, false);
            const before = hostReads.length;
            show(null);
            assert.equal(hostReads.length, before + 1);
            hostReads.at(-1).answer(proof());
            await turn();
            assert.deepEqual([original.inert, original.hidden, main.actionNode(id)], [false, false, null]);
            assert.deepEqual([original.querySelector('[data-model-role-model]'), field.value, save.checked], [field, 'replacement-draft', true]);
        };
        await recheck(true);
        const apply = original.querySelector('[data-wait-apply]');
        const notice = original.querySelector('[data-wait-notice]');
        apply.click();
        hostReads.at(-1).answer({ review_wait: null }); // controller closed or lost proof before the POST
        await turn();
        assert.deepEqual([original.inert, posts.length], [true, 0], 'an earlier read cannot authorize a POST after revocation');
        const statusGap = converted ? 'Review status is unconfirmed. Check it in the project.' : 'Status unavailable';
        assert.ok(notice.textContent.endsWith(statusGap));
        await recheck();
        if (!lateWinner) assert.equal(notice.textContent, 'Your choice was not sent.',
            'proof of the same unclaimed revision removes only the status warning');
        apply.click();
        hostReads.at(-1).answer(proof());
        await turn();
        assert.deepEqual(posts.map(({ decision_id, revision, action }) => [decision_id, revision, action]),
            [[`model_wait:${id}:review`, 7, 'switch']], 'only the exact living review receives the switch');
        if (!converted) {
            assert.equal(original.isConnected, false, 'the resolved review never reopens');
            return;
        }
        assert.ok(card.root.contains(card.portalRefEl) && !original.contains(card.portalRefEl));
        assert.equal(card.portalRefEl.dataset.intent, 'open-project');
        if (unsent) {
            assert.equal(typeof confirmSwitch, 'function');
            assert.equal(posts[0].recipient_confirmation, undefined, 'the first POST only opened the confirmation');
            const before = hostReads.length;
            confirmSwitch({ fingerprint: 'test' });
            if (beforeRead) native.observe(id, { model_waits: { review: claimed } });
            await turn();
            assert.deepEqual([hostReads.length, posts.length], [before + 1, 1]);
            const repeat = original.querySelector('[data-wait-repeat]');
            if (lateWinner) {
                if (failedRead) hostReads.at(-1).reject(new Error('The confirmation GET was lost'));
                else hostReads.at(-1).answer({ review_wait: null });
                await turn();
                assert.deepEqual([original.inert, repeat.hidden, posts.length], [true, true, 1]);
                assert.ok(notice.textContent.endsWith(statusGap));
                show(null);
                assert.equal(hostReads.length, before + 2, 'one more addressed read on the next complete census');
            }
            hostReads.at(-1).answer(proof(beforeRead ? review : claimed)); // stale equal revision cannot erase a known claim
            await turn();
            assert.deepEqual([original.inert, posts.length], [false, 1], 'a positive read sees the earlier claim, not authority to replace it');
            const lead = 'Your choice was not sent. Earlier accepted request: Try again. Check its outcome in the project.';
            assert.equal(notice.textContent, `${lead} Retry resends the earlier request.`);
            assert.deepEqual([original.querySelector('[data-model-role-model]'), field.value, save.checked], [field, 'replacement-draft', true]);
            assert.deepEqual([repeat.hidden, repeat.disabled], [false, false]);
            const beforeRetry = hostReads.length;
            repeat.click();
            assert.deepEqual([hostReads.length, posts.length], [beforeRetry + 1, 1]);
            hostReads.at(-1).answer(proof(claimed));
            await turn();
            const exact = { ...winner, decision_id: `model_wait:${id}:review` };
            assert.deepEqual(posts.slice(1), [exact]);
            if (failedRead) {
                const retryFailed = `${lead} Retry resends the earlier request. ${lostRetryReply}`;
                assert.equal(notice.textContent, retryFailed);
                repeat.click();
                hostReads.at(-1).answer({ review_wait: null });
                await turn();
                assert.deepEqual([original.inert, posts.length], [true, 2]);
                assert.equal(notice.textContent, `Your choice was not sent. Earlier accepted request: Try again. ${lostRetryReply} ${statusGap}`);
                show(null);
                hostReads.at(-1).answer(proof(claimed));
                await turn();
                assert.deepEqual([original.inert, posts.length, notice.textContent], [false, 2, retryFailed],
                    're-proving the same claim clears the status warning without erasing the actual delivery error or sending again');
                repeat.click();
                hostReads.at(-1).answer(proof(claimed));
                await turn();
                assert.deepEqual(posts.slice(1), [exact, exact]);
            }
            assert.equal(notice.textContent, lead);
            assert.equal(repeat.hidden, true);
            return;
        }
        if (competing) {
            assert.match(notice.textContent, /^Your choice was not accepted\. Earlier accepted request: Settings saved\./);
            assert.match(notice.textContent, /Check its outcome in the project/);
            assert.doesNotMatch(notice.textContent, /waiting for the task to apply/i);
            const repeat = original.querySelector('[data-wait-repeat]');
            const afterClaim = hostReads.length;
            show(null);
            assert.equal(hostReads.length, afterClaim + 1, 'another claim invalidates proof at the same revision');
            hostReads.at(-1).answer(proof(claimed));
            await turn();
            assert.deepEqual([original.inert, repeat.hidden, main.actionNode(id)], [false, false, null]);
            assert.deepEqual([original.querySelector('[data-model-role-model]'), field.value, save.checked],
                [field, 'replacement-draft', true]);
            repeat.click();
            assert.equal(hostReads.length, afterClaim + 2, 'Retry checks the addressed review before POST');
            assert.equal(posts.length, 1);
            hostReads.at(-1).answer(proof(claimed));
            await turn();
            assert.deepEqual(posts.slice(1), [{ ...winner, decision_id: `model_wait:${id}:review` }]);
            assert.match(notice.textContent, /^Your choice was not accepted\. Earlier accepted request: Settings saved\./);
            assert.match(notice.textContent, /Check its outcome in the project/);
            assert.equal(repeat.hidden, true);
            return;
        }
        assert.equal(notice.textContent, 'Settings saved. Request accepted. Check its outcome in the project.');
        const accepted = hostReads.length;
        for (let attempt = 1; attempt <= 2; attempt += 1) {
            show(null);
            assert.equal(hostReads.length, accepted + attempt, 'acceptance invalidates even the same-revision proof');
            hostReads.at(-1).answer({ review_wait: null }); // already resolved in its Project, or not observable
            await turn();
        }
        show(null);
        retry.click();
        assert.deepEqual([original.isConnected, original.inert, hostReads.length, posts.length],
            [true, true, accepted + 2, 1], 'null is no closure, no grant, and no reason to keep reading or post again');
        assert.match(notice.textContent, /Check its outcome in the project/);
    });
}

for (const arrival of ['after Retry', 'after Retry into automatic quota', 'after author exit', 'from a closed operation', 'on an idle portal']) {
    test(`a new Main review wait ${arrival} needs proof for its own id without a new System door`, async t => {
        const id = 'late-review', replaced = arrival.startsWith('after Retry'), converted = arrival === 'on an idle portal';
        const quiet = arrival === 'after Retry into automatic quota';
        const first = reviewWait('first', { revision: 4, access_reason: 'auth' });
        const second = reviewWait('second', quiet ? { reason: 'quota', access_reason: 'quota', source: 'codex',
            auto_continue: true, requires_owner_action: false } : replaced ? { access_reason: 'auth' }
            : { reason: 'connection_unavailable', model: 'openrouter::test/model', connection: 'openrouter',
                availability_observation: 'unavailable' });
        const reads = [], posts = [];
        let native;
        const main = mainPage(t, { cardWaits: () => native, fetchImpl: (url, init) => new Promise(resolve => {
            reads.push({ url, signal: init.signal, answer: review_wait => resolve({ ok: true, json: async () => ({ review_wait }) }) });
        }) });
        nestWaitRows(t, true);
        const card = { groupId: id, root: document.createElement('div'), timelineEl: document.createElement('div') };
        card.root.className = 'chat-live-card';
        card.root.dataset.taskId = id;
        card.root.append(card.timelineEl);
        main.feed.append(card.root);
        native = createModelWaitController({ chatId: 1, getRecord: () => card, onChange: main.waiting.refresh,
            send: async post => {
                posts.push(post);
                const row = post.decision_id.endsWith(':first') ? first : second;
                const { request_id, revision, action } = post;
                return { ok: true, wait: { ...row, pending_action: { request_id, revision, action } } };
            },
        });
        t.after(() => native.destroy());
        const frame = row => native.observe(id, { type: 'task_model_wait', ...row });
        const address = row => `/api/tasks/${id}?review_wait=${row.wait_id}`;
        const room = converted ? { chat_id: 12, project_id: 'build' } : { chat_id: 1, project_id: '' };
        const prove = row => reads.at(-1).answer({ task_id: id, ...room, wait: row });
        const show = (row = null) => main.waiting.snapshot({ supervisor_ready: true, task_bindings: { [id]: room },
            ...census({ actions: row ? [{ ...access(id, { [row.wait_id]: row }), ...room }] : [] }) });

        if (replaced) {
            frame(first);
            const editor = native.shownAt(id, first.wait_id);
            assert.equal(editor.inert, true);
            show(first); // the ordinary offer works with no addressed read while the author is live
            assert.deepEqual([editor.inert, reads.length], [false, 0]);
        }
        if (converted) assert.equal(bindWorkPortal(card, { id: 'build', name: 'Build' }), true);
        card.finished = true;
        native.finish(id);
        show();
        if (replaced) {
            assert.deepEqual(reads.map(read => read.url), [address(first)]);
            prove(first);
            await turn();
            native.shownAt(id, first.wait_id).querySelector('[data-wait-retry]').click();
            prove(first);
            await turn();
            assert.deepEqual(posts.map(post => post.decision_id), [`model_wait:${id}:first`]);
            frame({ ...first, revision: 5, state: 'resolved', requires_owner_action: false,
                resolution: 'retry_requested', applied_request_id: posts[0].request_id });
        }

        frame(second); // first late wait, or a new refusal from the same review slot after Retry
        const editor = native.shownAt(id, second.wait_id), retry = editor.querySelector('[data-wait-retry]');
        const automatic = editor.querySelector('[data-wait-auto]');
        assert.deepEqual([editor.inert, editor.hidden, native.shownAt(id, first.wait_id)], [true, converted, null]);
        if (quiet) assert.deepEqual([editor.dataset.owner, editor.querySelector('[data-wait-reason]').dataset.tone,
            automatic.checked, automatic.parentElement.hidden], ['0', 'neutral', true, false]);
        retry.click();
        assert.equal(posts.length, replaced ? 1 : 0);
        show();
        assert.equal(main.actionNode(id), null);
        if (converted) {
            assert.deepEqual([reads.length, posts.length, editor.hidden, editor.inert], [0, 0, true, true]);
            return;
        }
        assert.equal(reads.at(-1).url, address(second));
        if (arrival === 'from a closed operation') {
            // The wait can still be recorded as waiting when the live controller is gone.
            for (let i = 0; i < 2; i++) {
                assert.equal(reads.length, i + 1);
                reads.at(-1).answer(null);
                await turn();
                retry.click();
                assert.deepEqual([editor.inert, posts.length], [true, 0]);
                show();
            }
            show();
            assert.equal(reads.length, 2, 'an unproven retained row does not poll forever');
            return;
        }
        if (replaced) {
            const disconnectedRead = reads.at(-1);
            main.waiting.setConnected(false);
            assert.equal(disconnectedRead.signal.aborted, true);
            prove(second);
            await turn();
            retry.click();
            if (quiet) for (const change of automatic.listeners.get('change')) change({ target: { checked: false } });
            assert.deepEqual([editor.inert, posts.length], [true, 1]);
            main.waiting.setConnected(true);
            assert.equal(editor.inert, true, 'reconnect alone is not evidence about the editor');
            show();
            assert.notEqual(reads.at(-1), disconnectedRead);
        }
        if (quiet) {
            prove({ ...second, requires_owner_action: true });
            await turn();
            retry.click();
            assert.deepEqual([editor.inert, posts.length], [true, 1], 'a proof that changes the owner fact is not exact');
            show();
        }
        prove(second);
        await turn();
        assert.equal(editor.inert, false);
        const before = reads.length;
        retry.click();
        assert.equal(reads.length, before + 1);
        assert.equal(reads.at(-1).url, address(second));
        assert.equal(posts.length, replaced ? 1 : 0, 'the decision waits for its own pre-POST check');
        prove(second);
        await turn();
        assert.deepEqual(posts.map(({ decision_id, revision }) => [decision_id, revision]), [
            ...(replaced ? [[`model_wait:${id}:first`, 4]] : []), [`model_wait:${id}:second`, 1],
        ]);
    });
}

test('a live subscription review in its Project retains its ordinary wait actions', async t => {
    const id = 'project-review', row = reviewWait('review', { access_reason: 'auth' }), posts = [];
    const { instance, feed, handlers } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') posts.push(JSON.parse(init.body));
        return { ok: true, json: async () => ({ ok: true, wait: row }) };
    }, 12);
    const model_waits = { review: row };
    liveWaitFrame(handlers.get('chat'), id, 12, model_waits);
    instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: [{ activity_id: id, kind: 'direct_chat', chat_id: 12,
            project_id: 'build', phase: 'working', task_attempt: row.task_attempt, model_waits }] });
    const editor = walkCard(feed, id).querySelector('[data-wait-id="review"]');
    assert.ok(editor && !editor.hidden && !editor.inert);
    editor.querySelector('[data-wait-retry]').click();
    await turn();
    assert.deepEqual(posts.map(({ decision_id, action }) => [decision_id, action]), [[`model_wait:${id}:review`, 'retry']]);
});

test('a converted portal observes the other tab’s accepted Retry, settles the old wait and gives the new wait one door', async t => {
    const id = 'moving-turn', row = wait('first', { revision: 4, availability_observation: 'unavailable' });
    const next = wait('second', { revision: 6 });
    const json = (body, status = 200) => ({ ok: true, status, json: async () => body });
    const posts = [];
    const { instance, feed, handlers } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') {
            const post = JSON.parse(init.body);
            posts.push(post);
            const { request_id, revision, action } = post;
            return json({ ok: true, wait: { ...next, pending_action: { request_id, revision, action } } }, 202);
        }
        return json(url === '/api/settings' ? { _meta: { connections: [] } } : { items: [], errors: [], model_sources: [] });
    });
    const show = (model_waits, offered, { moved = true, complete = true } = {}) => {
        const project = { id: 'build', name: 'Build', chat_id: 12 };
        const binding = moved ? { project_id: project.id, chat_id: project.chat_id } : { project_id: '', chat_id: 1 };
        const activity = { ...binding, activity_id: id, kind: 'direct_chat', task_attempt: 1, phase: 'working', model_waits };
        const actions = offered ? [{ ...access(id, offered), ...activity, model_waits: offered, cancelable: false }] : [];
        instance.hydrateStateSnapshot({ ...census({ actions, complete }), supervisor_ready: true,
            active_chat_activities_complete: complete, active_chat_activities: model_waits ? [activity] : [],
            ...(moved ? { task_bindings: { [id]: binding }, projects: [project] } : {}),
        });
    };
    const usable = () => feed.querySelectorAll('[data-wait-id]').filter(node => !node.hidden && !node.inert);
    handlers.get('chat')({ task_id: id, chat_id: 1, _is_direct_chat: true, role: 'assistant',
        is_progress: true, content: 'Reading this work.', ts: '2026-10-08T10:00:00Z' });
    show({ first: row }, { first: row }, { moved: false });
    const card = walkCard(feed, id), [original] = usable();
    assert.ok(card.contains(original));
    original.querySelector('[data-wait-change]').click();
    await turn();
    const input = original.querySelector('[data-model-role-model]');
    input.value = 'my-unsubmitted-model';
    input.focus();

    const retry = original.querySelector('[data-wait-retry]');
    handlers.get('chat')({ task_id: id, chat_id: 1, role: 'system', system_type: 'project_started',
        project_id: 'build', project_name: 'Build', content: 'Moved into Build', ts: '2026-10-08T10:01:00Z' });
    retry.click();
    assert.deepEqual([card.dataset.portal, original.hidden, original.inert, posts.length], ['1', false, true, 0],
        'binding alone keeps the draft but cannot use the former Main grant');
    show({ first: row }, { first: row });
    assert.deepEqual([card.dataset.portal, usable(), input.value], ['1', [original], 'my-unsubmitted-model']);
    assert.equal(retry.disabled, false);
    const pending = { ...row, pending_action: { request_id: 'other-tab-request', revision: row.revision, action: 'retry' } };
    show({ first: pending }, { first: pending });  // 202 claims this revision; publishing application comes later
    assert.equal(retry.disabled, true, 'the retained editor, not a shadow, has the actual request receipt');
    assert.match(original.querySelector('[data-wait-notice]').textContent, /Request accepted/);
    show(null, null, { complete: false });
    assert.equal(original.isConnected, true, 'absence in a partial census is not application');
    assert.equal(original.inert, true);
    show({ first: row }, { first: row });  // a read from before the claim cannot clear a same-revision receipt
    assert.equal(retry.disabled, true);
    assert.equal(input.value, 'my-unsubmitted-model');
    retry.click();
    assert.deepEqual(posts, []);

    const applied = { ...row, revision: 5, state: 'resolved', requires_owner_action: false,
        resolution: 'retry_requested', applied_request_id: pending.pending_action.request_id };
    show({ first: applied }, null); // the still-live work names the settlement, attention no longer lists it
    assert.equal(original.isConnected, false);
    assert.equal(card.dataset.modelWaiting, '0', 'the portal no longer says that the work waits on the applied choice');
    assert.notEqual(card.querySelector('[data-live-phase]').textContent, 'Waiting for access');
    show({ first: applied, second: next }, { second: next });
    assert.deepEqual(usable().map(node => node.dataset.waitId), ['second']);
    assert.equal(card.querySelector('[data-wait-id]'), null, 'the new refusal belongs to the System door');
    const followup = usable()[0].querySelector('[data-wait-retry]');
    followup.click();
    await turn();
    followup.click();
    assert.deepEqual(posts.map(({ decision_id, revision }) => [decision_id, revision]), [[`model_wait:${id}:second`, 6]]);
});

test('a converted quota wait keeps its engaged editor through auto-continue without giving idle or unconfirmed controls', async t => {
    const id = 'quota-draft', idle = 'quota-idle', posts = [];
    const { instance, feed, handlers, disconnect } = portalWaitPage(t, async (url, init) => {
        if (url === '/api/decisions') posts.push(JSON.parse(init.body));
        return { ok: true, json: async () => url === '/api/settings' ? { _meta: { connections: [] } }
            : { items: [], errors: [], model_sources: [] } };
    });
    const project = { id: 'build', name: 'Build', chat_id: 12 };
    const quota = wait('quota', { reason: 'quota', model: 'claudexor::codex=gpt-test', refusal_code: undefined,
        credential_harness: 'codex', auto_continue: true, requires_owner_action: false });
    const show = (row, { moved = true, complete = true } = {}) => {
        const binding = moved ? { project_id: project.id, chat_id: project.chat_id } : { project_id: '', chat_id: 1 };
        const activities = [id, idle].map(taskId => ({ ...binding, activity_id: taskId, kind: 'direct_chat', task_attempt: 1,
            phase: 'working', model_waits: { quota: taskId === id ? row : quota } }));
        const actions = row.requires_owner_action ? [{ ...access(id, {}), ...activities[0], cancelable: false }] : [];
        instance.hydrateStateSnapshot({ ...census({ actions, complete }), supervisor_ready: true,
            active_chat_activities_complete: complete, active_chat_activities: activities,
            ...(moved ? { projects: [project], task_bindings: { [id]: binding, [idle]: binding } } : {}),
        });
    };
    const chat = handlers.get('chat');
    for (const taskId of [id, idle]) chat({ task_id: taskId, chat_id: 1, _is_direct_chat: true, role: 'assistant',
        is_progress: true, content: 'Reading this work.', ts: '2026-10-08T10:00:00Z' });
    show(quota, { moved: false });
    const [original, untouched] = [id, idle].map(taskId => walkCard(feed, taskId).querySelector('[data-wait-id]'));
    assert.ok(original && untouched && !original.hidden && !untouched.hidden);
    original.querySelector('[data-wait-change]').click();
    await turn();
    const input = original.querySelector('[data-model-role-model]');
    input.value = 'unsubmitted-model';
    input.focus();
    original.getBoundingClientRect = () => box(1000, 20);  // off-screen: it would show in the pill if counted
    const pill = instance.page.querySelector('.chat-question-nav');
    const usable = () => feed.querySelectorAll('[data-wait-id]').filter(node => !node.hidden && !node.inert);
    const retry = original.querySelector('[data-wait-retry]');

    for (const taskId of [id, idle]) chat({ task_id: taskId, chat_id: 1, role: 'system', system_type: 'project_started',
        project_id: project.id, project_name: project.name, content: 'Moved into Build', ts: '2026-10-08T10:01:00Z' });
    assert.equal(walkCard(feed, id).dataset.portal, '1');
    assert.deepEqual([original.hidden, original.inert, untouched.hidden, untouched.inert], [false, true, true, true],
        'binding alone keeps the draft but does not grant the old Main controls');
    retry.click();
    show(quota, { complete: false });
    assert.deepEqual(usable(), [], 'an incomplete activity census does not vouch, even with a matching row');
    retry.click();
    untouched.querySelector('[data-wait-retry]').click();
    show(quota);
    assert.deepEqual([usable(), pill.hidden], [[original], true]);

    const manual = { ...quota, revision: 2, auto_continue: false, requires_owner_action: true };
    show(manual);
    assert.deepEqual([usable(), pill.hidden, pill.querySelector('.chat-question-nav-count').textContent], [[original], false, '1']);
    const automatic = { ...quota, revision: 3 };
    show(automatic);
    assert.deepEqual([usable(), pill.hidden, original.querySelector('[data-model-role-model]'), input.value],
        [[original], true, input, 'unsubmitted-model'], 'removing attention neither hides the draft nor gives it a second door');

    show(manual);  // a complete but older read is not evidence for revision 3
    assert.deepEqual([original.hidden, original.inert, pill.hidden], [false, true, true]);
    retry.click();
    show(automatic);
    assert.deepEqual(usable(), [original]);
    disconnect();
    assert.deepEqual([original.hidden, original.inert, pill.hidden], [false, true, true]);
    retry.click();
    show(automatic);
    retry.click();
    assert.deepEqual([usable(), posts], [[], []], 'neither retained nor idle actions send without current proof');
});

test('a direct Project wait mirror takes only the exact Stop of the confirmed current episode in the same census', async t => {
    const previous = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    t.after(() => { globalThis.IntersectionObserver = previous; });
    const posts = [];
    const main = mainPage(t, { fetchImpl: async (url, init) => {
        posts.push([url, JSON.parse(init.body)]); return { ok: true, json: async () => ({ ok: true }) };
    } });
    const mirror = { ...access('direct', { w: wait('w') }), kind: 'direct_chat', chat_id: 12, task_attempt: 1, cancelable: false };
    const stop = { action: 'stop', target: 'direct', scope: 'cascade' };
    const member = { confirmed: true, task_attempt: 0, queue_attempt: 1 };
    const members = (change = {}) => ({ states: { direct: { ...member, ...change } } });
    const work = { confirmed: true, room: 12, episode: { task_id: 'direct', live: true },
        members: members(),
        controls: [stop, { action: 'stop_earlier', target: 'old', scope: 'cascade' }, { action: 'pause', target: 'direct' }] };
    const snapshot = (patch = {}, row = {}, ready = true) => main.waiting.snapshot({ supervisor_ready: ready,
        ...census({ actions: [{ ...mirror, ...row }] }), works: [{ ...work, ...patch }] });
    const button = () => find(main.actionNode('direct'), node => node.tagName === 'BUTTON' && node.textContent === 'Stop…');
    for (const patch of [{ controls: [] }, { controls: [{ ...stop, target: 'old' }] }, { controls: [{ ...stop, scope: 'single' }] },
        { confirmed: false }, { room: 13 }, { members: members({ confirmed: false }) },
        { episode: { task_id: 'newer', live: true } }, { episode: { task_id: 'direct', live: false } },
        { members: members({ queue_attempt: 2, task_attempt: 1 }) },
        { members: members({ queue_attempt: undefined, task_attempt: 1 }) },
        { members: members({ queue_attempt: '1' }) }]) {
        snapshot(patch);
        assert.equal(button(), null, JSON.stringify(patch));
    }
    snapshot({}, { task_attempt: undefined });
    assert.equal(button(), null, 'no queue ordinal on the attention row');
    snapshot({}, { activity_id: 'another' });
    assert.equal(button(), null, 'the row cannot confer another activity’s Stop');
    snapshot({}, {}, false);
    assert.equal(button(), null, 'a supervisor that is not ready grants no mirrored Stop');
    snapshot();
    const open = () => {
        button().click();
        const menu = main.env.mount.querySelector('.task-control-menu');
        const items = menu.querySelectorAll('[data-task-control]');
        assert.deepEqual(items.map(item => item.dataset.taskControl), ['stop_now']);
        return items[0];
    };
    const stale = open();
    snapshot({ controls: [] });
    stale.listeners.get('click')[0]({ stopPropagation() {} });
    assert.deepEqual(posts, [], 'a withdrawn Stop sends nothing even from the open menu');
    snapshot();
    const older = open();
    snapshot({ members: members({ queue_attempt: 2, task_attempt: 2 }) }, { task_attempt: 2, model_waits: { w: wait('w2', { task_attempt: 2 }) } });
    older.listeners.get('click')[0]({ stopPropagation() {} });
    assert.deepEqual(posts, [], 'an open menu does not follow the task to its new attempt');
    open().listeners.get('click')[0]({ stopPropagation() {} });
    await turn();
    assert.equal(posts.length, 1);
    assert.equal(posts[0][0], '/api/tasks/direct/cancel');
    assert.equal(posts[0][1].cascade, true);
});

test('a Resume press that settles after the connection dropped leaves its door withdrawn: the pill lands on the message, sends nothing', async t => {
    const posts = [];
    let release;
    const main = mainPage(t, { fetchImpl: (url, init) => new Promise(resolve => {
        posts.push([url, init.method]);
        release = () => resolve({ ok: true, json: async () => ({ ok: true }) });
    }) });
    main.filler('2020-01-01T08:00:00Z');
    main.waiting.snapshot(census({ actions: [action('paused')] }));
    const message = main.actionNode('paused');
    const door = find(message, node => node.dataset.resumeRun === '1');
    const pressed = door.listeners.get('click')[0]({ stopPropagation() {} });  // the owner's own press, still in flight
    assert.equal(door.disabled, true);
    main.waiting.setConnected(false);  // the socket drops while the request is out
    release();
    await pressed;
    assert.equal(door.disabled, true, 'settling restores the door\'s current eligibility, never an enabled mark');
    main.waiting.setConnected(true);  // reconnecting alone restores no authority
    main.scrollTo(0);
    await main.press();
    assert.equal(message.getBoundingClientRect().top, 72, 'the System row lands under the header');
    assert.equal(document.activeElement, message, 'no door holds authority: the message takes focus');
    // The next census restores it: the same landing then focuses the existing door itself.
    main.waiting.snapshot(census({ actions: [action('paused')] }));
    assert.equal(door.disabled, false);
    main.scrollTo(0);
    await main.press();
    assert.equal(document.activeElement, door);
    assert.deepEqual(posts, [['/api/tasks/paused/resume', 'POST']], 'only the owner\'s own press ever sent');
});

test('a partial census that withholds an action keeps its message and counts it; the door stays withdrawn and the pill lands on the message', async t => {
    const posts = [];
    const main = mainPage(t, { fetchImpl: async url => { posts.push(url); return { ok: true, json: async () => ({ ok: true }) }; } });
    main.filler('2020-01-01T08:00:00Z');
    main.waiting.snapshot(census({ actions: [action('helper')] }));
    const message = main.actionNode('helper');
    const door = find(message, node => node.dataset.resumeRun === '1');
    main.waiting.snapshot(census({ complete: false }));  // the server could not prove the action's room: it names none
    assert.equal(main.actionNode('helper'), message, 'what was read stays visible');
    assert.equal(door.disabled, true, 'but its authority is not current');
    main.scrollTo(0);
    assert.deepEqual(main.shown().text, '1 action');
    await main.press();
    assert.equal(document.activeElement, message);
    assert.deepEqual(posts, []);
});

test('while a confirmed Resume press still awaits its census read the pill lands on the message; once the door can be pressed again, on the door', async t => {
    const posts = [];
    let settle;  // the census read the press awaits after its confirmed POST
    const main = mainPage(t, { fetchImpl: async (url, init) => { posts.push([url, init.method]); return { ok: true, json: async () => ({ ok: true }) }; },
        refresh: () => new Promise(resolve => { settle = resolve; }) });
    main.filler('2020-01-01T08:00:00Z');
    main.waiting.snapshot(census({ actions: [action('paused')] }));
    const message = main.actionNode('paused');
    const door = find(message, node => node.dataset.resumeRun === '1');
    const pressed = door.listeners.get('click')[0]({ stopPropagation() {} });  // the owner's press: its POST is confirmed
    for (let waited = 0; !settle && waited < 50; waited += 1) await turn();
    assert.ok(settle, 'the press reached the census read it awaits');
    // The window: the POST has answered, the task is still pending until that read settles (the request owner's one
    // registry, read by the repaint, the focus and the press alike), and a disabled button takes no focus in a browser.
    assert.deepEqual([free('paused'), door.disabled], [false, true]);
    main.scrollTo(0);
    await main.press();
    assert.equal(document.activeElement, message, 'no handle that can be pressed now: the message takes the landing');
    settle();
    await pressed;
    assert.deepEqual([free('paused'), door.disabled], [true, false]);
    main.scrollTo(0);
    await main.press();
    assert.equal(document.activeElement, door, 'the door can be pressed again: the landing focuses it');
    assert.deepEqual(posts, [['/api/tasks/paused/resume', 'POST']], 'the owner\'s press sent once; no landing sent');
});

// A press whose POST and reconciling census read the test settles by hand (controlled promises): the synthetic POST
// answers when `answer(i)` says how; `reads` are the reads the press awaits, each ended by calling it.
function resumeRig(t, options = {}) {
    const posts = [], answers = [], reads = [];
    const main = mainPage(t, { fetchImpl: (url, init) => new Promise((resolve, reject) => {
        posts.push([url, init.method]);
        answers.push({ resolve, reject });
    }), refresh: () => new Promise(resolve => { reads.push(resolve); }), ...options });
    main.filler('2020-01-01T08:00:00Z');
    const confirmed = { ok: true, json: async () => ({ ok: true }) };
    const wait = async (ready) => { for (let waited = 0; !ready() && waited < 50; waited += 1) await turn(); assert.ok(ready()); };
    return { ...main, posts, answers, reads, confirmed, wait };
}

test('a census read before the press and applied while its reconciling read is out lends no second Resume: one POST, then the door works', async t => {
    const rig = resumeRig(t);
    const row = action('paused');
    rig.waiting.snapshot(census({ actions: [row] }));
    const message = rig.actionNode('paused');
    const door = find(message, node => node.dataset.resumeRun === '1');
    // A second explicit Resume of the same task (a room bar's or a card's own button) shares the one request owner.
    const other = createTaskResumeButton('paused', { canResume: () => true });
    const click = button => button.listeners.get('click')[0]({ stopPropagation() {} });
    const pressed = click(door);
    assert.deepEqual(rig.posts, [['/api/tasks/paused/resume', 'POST']]);
    rig.answers[0].resolve(rig.confirmed);  // the synthetic POST is confirmed
    await rig.wait(() => rig.reads.length === 1);  // its reconciling read is out, deferred behind another
    // The read a poll began before the press lands now: it still names the task resumable.
    rig.waiting.snapshot(census({ actions: [row] }), 0);
    assert.deepEqual([free('paused'), door.disabled], [false, true], 'the repaint reads the pending fact, not the census alone');
    await click(door);
    await click(other);
    assert.equal(rig.posts.length, 1, 'neither explicit button sends a second POST');
    rig.scrollTo(0);
    await rig.press();
    assert.equal(document.activeElement, message, 'the landing focuses no door that cannot be pressed');
    assert.equal(rig.posts.length, 1, 'focus never sends');
    rig.reads[0]();  // the read that follows the press settles: the confirmed return
    await pressed;
    rig.waiting.snapshot(census({ actions: [row] }));  // its census says the task can be resumed again (a refused Resume)
    assert.deepEqual([free('paused'), door.disabled], [true, false]);
    rig.scrollTo(0);
    await rig.press();
    assert.equal(document.activeElement, door, 'the legitimate door is the landing again');
    const again = click(door);
    assert.equal(rig.posts.length, 2, 'and it sends: the pending ended with its read, never before it');
    rig.answers[1].resolve(rig.confirmed);
    await rig.wait(() => rig.reads.length === 2);
    rig.reads[1]();
    await again;
});

// What no answer or read can leave behind: a pending that never ends would be a lock nobody can lift.
for (const [name, answer] of [
    ['a network failure', ({ reject }) => reject(new TypeError('Failed to fetch'))],
    ['an acknowledgement that is not ok (a partial answer)', ({ resolve }) => resolve({ ok: true, json: async () => ({}) })],
    ['a refusal the server words', ({ resolve }) => resolve({ ok: false, status: 409, json: async () => ({ error: 'replay_unsafe' }) })],
]) {
    test(`${name} keeps the task pending only until its reconciling read settles; the retry works after it`, async t => {
        const rig = resumeRig(t);
        const row = action('paused');
        rig.waiting.snapshot(census({ actions: [row] }));
        const door = find(rig.actionNode('paused'), node => node.dataset.resumeRun === '1');
        const click = () => door.listeners.get('click')[0]({ stopPropagation() {} });
        const pressed = click();
        answer(rig.answers[0]);
        await rig.wait(() => rig.reads.length === 1);
        rig.waiting.snapshot(census({ actions: [row] }), 0);  // an older census, still resumable
        assert.deepEqual([free('paused'), door.disabled], [false, true]);
        await click();
        assert.equal(rig.posts.length, 1, 'an unknown or refused answer is no leave to send again before the read settles');
        rig.reads[0]();
        await pressed;
        rig.waiting.snapshot(census({ actions: [row] }));
        assert.deepEqual([free('paused'), door.disabled], [true, false], 'the lock lifts with the read');
        const retry = click();
        assert.equal(rig.posts.length, 2, 'the owner\'s own retry sends');
        rig.answers[1].resolve(rig.confirmed);
        await rig.wait(() => rig.reads.length === 2);
        rig.reads[1]();
        await retry;
    });
}

test('a connection that drops while the reconciling read is out withdraws the door; its authority returns only with a census', async t => {
    const rig = resumeRig(t);
    const row = action('paused');
    rig.waiting.snapshot(census({ actions: [row] }));
    const door = find(rig.actionNode('paused'), node => node.dataset.resumeRun === '1');
    const click = () => door.listeners.get('click')[0]({ stopPropagation() {} });
    const pressed = click();
    rig.answers[0].resolve(rig.confirmed);
    await rig.wait(() => rig.reads.length === 1);
    rig.waiting.setConnected(false);  // the socket drops: the page retires the read in flight and releases its waiters
    rig.reads[0]();
    await pressed;
    assert.deepEqual([free('paused'), door.disabled], [true, true], 'no pending is left, and no authority either');
    await click();
    assert.equal(rig.posts.length, 1, 'a withdrawn door sends nothing');
    rig.waiting.setConnected(true);
    assert.equal(door.disabled, true, 'reconnecting alone restores no authority');
    rig.waiting.snapshot(census({ actions: [row] }));
    assert.equal(door.disabled, false);
    const retry = click();
    assert.equal(rig.posts.length, 2);
    rig.answers[1].resolve(rig.confirmed);
    await rig.wait(() => rig.reads.length === 2);
    rig.reads[1]();
    await retry;
});

test('an action kept from an older partial read and named again by a fresh census regains its authority, not a second press', async t => {
    const rig = resumeRig(t);
    const row = action('paused');
    rig.waiting.snapshot(census({ actions: [row] }));
    const message = rig.actionNode('paused');
    const door = find(message, node => node.dataset.resumeRun === '1');
    const click = () => door.listeners.get('click')[0]({ stopPropagation() {} });
    const pressed = click();
    rig.answers[0].resolve(rig.confirmed);
    await rig.wait(() => rig.reads.length === 1);
    rig.waiting.snapshot(census({ complete: false }), 0);  // an older partial read: the row is kept, its authority withdrawn
    assert.deepEqual([rig.actionNode('paused'), door.disabled, free('paused')], [message, true, false]);
    rig.waiting.snapshot(census({ actions: [row] }));  // a fresh census names it again: the authority is back
    assert.deepEqual([door.disabled, free('paused')], [true, false], 'but the press still awaits its read');
    await click();
    assert.equal(rig.posts.length, 1);
    rig.reads[0]();
    await pressed;
    assert.deepEqual([door.disabled, free('paused')], [false, true], 'and the door is the legitimate one again');
});

test('the task control menu reads the same registry: a Resume it started keeps the task pending until its read settles, its Stop enabled', async t => {
    const priorObserver = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    t.after(() => { globalThis.IntersectionObserver = priorObserver; });
    const rig = resumeRig(t);
    const row = action('owner', { pause_cause: 'owner' });  // the owner's own Pause: no Resume button, its menu carries it
    rig.waiting.snapshot(census({ actions: [row] }));
    const items = () => {
        const found = [];
        const walk = node => { if (node?.dataset?.taskControl) found.push(node); (node?.children || []).forEach(walk); };
        walk(rig.env.mount);
        return found;
    };
    const open = () => {
        const control = find(rig.actionNode('owner'), node => node.textContent === 'Stop…');
        for (const fn of control.listeners.get('click') || []) fn({ target: control, stopPropagation() {}, preventDefault() {} });
        return items();
    };
    const item = open().find(node => node.dataset.taskControl === 'resume');
    assert.ok(item, 'the menu carries Resume where no button of its own stands');
    item.listeners.get('click')[0]({ stopPropagation() {} });
    assert.deepEqual(rig.posts, [['/api/tasks/owner/resume', 'POST']]);
    rig.answers[0].resolve(rig.confirmed);
    await rig.wait(() => rig.reads.length === 1);
    rig.waiting.snapshot(census({ actions: [row] }), 0);  // an older census, still naming the Resume
    assert.deepEqual([free('owner'), taskControlBusy('owner')], [false, false], 'the Resume awaits its read; no request is out');
    assert.deepEqual(open().map(node => [node.dataset.taskControl, node.disabled]), [['stop_now', false]],
        'no Resume is offered while the task is pending; Stop now stays enabled');
    rig.reads[0]();
    await rig.wait(() => free('owner'));
    assert.ok(open().some(node => node.dataset.taskControl === 'resume'), 'offered again once its read has settled');
    assert.equal(rig.posts.length, 1, 'one POST throughout');
});

test('a row no census names now keeps its message but its Project reference leads nowhere; a named neighbour\'s still leads to its room', t => {
    const main = mainPage(t);
    const opened = [];
    window.dispatchEvent = event => { opened.push(event.detail.project.id); };  // what `ouro:open-project` would open
    const held = action('held', { project_id: 'atlas', project_name: 'Atlas' });
    const neighbour = action('neighbour', { project_id: 'maps', project_name: 'Maps' });
    const reference = id => find(main.actionNode(id), node => node.dataset.intent === 'open-project');
    const title = id => find(main.actionNode(id), node => node.tagName === 'STRONG').textContent;
    main.waiting.snapshot(census({ actions: [held, neighbour] }));
    reference('held').click();
    reference('neighbour').click();
    assert.deepEqual(opened, ['atlas', 'maps'], 'both named: each reference leads to its own room');
    opened.length = 0;
    main.waiting.snapshot(census({ actions: [neighbour], complete: false }));  // a partial read names the neighbour only
    assert.deepEqual([title('held'), reference('held').getAttribute('aria-label')], ['Task held', 'Open project Atlas'],
        'the message and its words stay');
    reference('held').click();
    reference('neighbour').click();
    assert.deepEqual(opened, ['maps'], 'only the row the read names still leads to its room');
    opened.length = 0;
    main.waiting.snapshot(census({ actions: [held, neighbour], complete: false }));  // named again: its place is confirmed
    reference('held').click();
    assert.deepEqual(opened, ['atlas']);
});

test('an off-window question mounts at its own date (Project) or opens through its canonical read (Main\'s own)', async t => {
    const revealed = [];
    const native = { task_id: 'main-task', quiz_id: 'q-native', chat_id: 1, native: true, quiz_state: 'open',
        ts: '2020-01-01T11:00:00Z', question: 'Main\'s own?' };
    let main = null;
    main = mainPage(t, { revealQuestion: async (taskId, quizId, options) => {
        if (!taskId) return false;  // the list opening: no question, only an end to an older reveal
        revealed.push([taskId, quizId, options]);
        await turn();
        main.card(native);
        const own = find(main.feed, node => node.dataset.quizId === 'q-native');
        // The canonical reader owns the landing when the pill didn't find a mounted card.
        main.feed.scrollTop += own.parentNode.getBoundingClientRect().top - 72;
        own.children[0].focus();
        return true;
    } });
    main.filler('2020-01-01T08:00:00Z');
    main.filler('2020-01-01T12:00:00Z');
    main.feed.scrollTop = ROW - 72;
    const project = question('project', { ts: '2020-01-01T10:00:00Z' });
    main.waiting.snapshot(census({ questions: [project, native] }));
    assert.equal(main.shown().text, '2 questions');
    await main.choose('Question project?');
    assert.deepEqual([main.calls.mounted, revealed], [[project], []], 'the Project row mounts its feed copy');
    const copy = find(main.feed, node => node.dataset.quizId === 'project');
    assert.equal(main.feed.children.indexOf(copy.parentNode), 1, 'at its own date');
    assert.deepEqual([copy.parentNode.getBoundingClientRect().top, document.activeElement], [72, copy.children[0]]);
    await main.choose('Main\'s own?');
    assert.deepEqual([main.calls.mounted.length, revealed], [1, [['main-task', 'q-native', { focus: 'question', atHead: true }]]],
        'Main\'s own question opens through its canonical read, focusing the question rather than its answer field');
    const own = find(main.feed, node => node.dataset.quizId === 'q-native');
    assert.deepEqual([own.parentNode.getBoundingClientRect().top, document.activeElement], [72, own.children[0]]);
    await main.choose('Question project?');
    assert.deepEqual([main.calls.mounted.length, revealed.length], [1, 1], 'a copy already in the feed is only scrolled to');
    assert.equal(copy.parentNode.getBoundingClientRect().top, 72);
});

test('a question still being read does not land once the list is opened again', async t => {
    const native = { task_id: 'main-task', quiz_id: 'q-native', chat_id: 1, native: true, quiz_state: 'open',
        ts: '2020-01-01T11:00:00Z', question: 'Main\'s own?' };
    const reads = [], landed = [];
    let navigation = 0;
    // The question owner's rule (chat_decision.js revealQuestion): the newest one voids the older, one naming no question too.
    const main = mainPage(t, { revealQuestion: async taskId => {
        const mine = ++navigation;
        if (!taskId) return false;
        await new Promise(resolve => reads.push(resolve));
        if (mine !== navigation) return false;
        landed.push(taskId);
        return true;
    } });
    main.feed.scrollTop = 100 * ROW;
    main.waiting.snapshot(census({ questions: [question('q1'), native] }));
    const pick = async () => { await main.press(); main.rows().at(-1).click(); await turn(); };
    await pick();
    assert.deepEqual([reads.length, main.sheet()], [1, null]);
    await main.press();
    reads[0]();
    await turn();
    assert.deepEqual([landed, main.rows().length], [[], 2], 'the open list keeps the reader');
    await main.press();
    await pick();
    reads[1]();
    await turn();
    assert.deepEqual(landed, ['main-task'], 'the choice made last is the one that lands');
});

test('an independently mounted Main question does not renew a pill landing the reader cancelled', async t => {
    const native = { task_id: 'main-task', quiz_id: 'q-native', chat_id: 1, native: true, quiz_state: 'open',
        ts: '2020-01-01T11:00:00Z' };
    const read = [];
    const main = mainPage(t, { revealQuestion: () => new Promise(resolve => read.push(resolve)) });
    main.filler('2020-01-01T08:00:00Z');
    main.filler('2020-01-01T12:00:00Z');
    main.waiting.snapshot(census({ questions: [native] }));
    const pressed = main.press();
    await turn();
    assert.equal(read.length, 1);
    main.card(native);
    main.feed.scrollTop = 13;
    const priorFocus = document.activeElement;
    read[0](false);
    await pressed;
    assert.deepEqual([main.feed.scrollTop, document.activeElement], [13, priorFocus]);
});

test('the arrow points where the next target stands, or where it will mount by its time', t => {
    const main = mainPage(t);
    for (const ts of ['2020-01-01T08:00:00Z', '2020-01-01T10:00:00Z', '2020-01-01T11:00:00Z']) main.filler(ts);
    const mounted = question('mounted');
    main.card(mounted);  // 09:00, between the first two messages
    const arrow = (rows, top) => { main.scrollTo(top); main.waiting.snapshot(census({ questions: rows })); return main.shown().down; };
    assert.equal(arrow([mounted], 2 * ROW - 72), false, 'a loaded card above points up');
    assert.equal(arrow([mounted], 0), true, 'a loaded card below points down');
    // After landing on the oldest question at the top, a slightly newer one not loaded yet will
    // mount just below it: before the first later message, which is below the reading area.
    assert.equal(arrow([question('newer', { ts: '2020-01-01T09:30:00Z' })], ROW - 72), true, 'an unloaded question below points down');
    assert.equal(arrow([question('older', { ts: '2019-12-31T00:00:00Z' })], 2 * ROW - 72), false, 'an unloaded question above points up');
    assert.equal(arrow([question('newest', { ts: '2020-01-02T00:00:00Z' })], 0), true,
        'one newer than everything loaded will mount at the end of the feed');
});

test('the pill hides while every target is on screen, and the feed\'s own changes recount it', t => {
    const main = mainPage(t);
    main.filler('2020-01-01T08:00:00Z');
    main.card(question('seen'));
    main.feed.scrollTop = ROW - 200;
    main.waiting.snapshot(census({ questions: [question('seen')] }));
    assert.equal(main.shown(), null, 'the one question is on screen');
    main.scrollTo(0);
    nextFrame();  // a scroll recounts on its frame
    assert.deepEqual(main.shown(), { text: '1 question', label: '1 unanswered: show the next question', down: true });
    main.scrollTo(ROW - 200);
    nextFrame();
    assert.equal(main.shown(), null);
    // A copy the feed mounts on screen (chat_decision's onQuestionsChanged) hides the pill at the next recount.
    main.waiting.snapshot(census({ questions: [question('seen'), question('arriving', { ts: '2020-01-01T09:30:00Z' })] }));
    assert.equal(main.shown().text, '2 questions');
    const arriving = main.card(question('arriving', { ts: '2020-01-01T09:30:00Z' }));
    // Two short copies share the reading area (60..560).
    main.feed.children[1].getBoundingClientRect = () => box(100, 200);
    arriving.getBoundingClientRect = () => box(320, 200);
    main.waiting.refresh();
    assert.equal(main.shown(), null);
});

// A task that cannot continue without the owner is one System message whose chip is the owner's move (status marks:
// the amber body and the amber dot), whatever the move is: Resume after the spending limit, an interrupted Resume the
// census still names, or model access only the owner can restore. Resume stays the crimson primary, Stop… neutral;
// a closed socket proves nothing, so the chip says Activity unconfirmed with its ring and no amber.
test('an owner-action message says its task\'s state as the owner\'s move, beside Resume and a neutral Stop…', t => {
    const main = mainPage(t);
    const chipOf = id => find(main.actionNode(id), node => node.classList?.contains('chat-live-phase'));
    const look = id => {
        const chip = chipOf(id), mark = chip.firstElementChild;
        return [chip.textContent, chip.dataset.chipTone, mark.hidden ? 'none' : `${mark.dataset.shape}/${mark.dataset.hue}`];
    };
    const wait = { wait_id: 'w', revision: 1, task_attempt: 1, state: 'waiting', reason: 'auth', role: 'main',
        model: 'codex::gpt', requires_owner_action: true };
    main.waiting.snapshot(census({ actions: [action('limit'),
        action('resumed', { pause_cause: 'owner', attention_reason: 'resume' }),
        action('access', { phase: 'working', pause_cause: undefined, can_resume: false, attention_reason: 'model_access',
            model_waits: { w: wait } })] }));
    // The chip says its word; why it waits is the message's own sentence.
    assert.deepEqual(look('limit'), ['Paused', 'owner', 'dot/owner']);
    assert.deepEqual(look('resumed'), ['Paused', 'owner', 'dot/owner']);
    assert.deepEqual(look('access'), ['Waiting for access', 'owner', 'dot/owner']);
    const resume = find(main.actionNode('limit'), node => node.dataset?.resumeRun === '1');
    // Both keep their look and carry the one touch hit area (ui.css .ui-hit-area), like a task card's.
    assert.equal(resume.className, 'btn btn-sm btn-primary ui-hit-area');
    const stop = find(main.actionNode('limit'), node => node.tagName === 'BUTTON' && node.textContent === 'Stop…');
    assert.equal(stop.className, 'btn btn-sm btn-default ui-hit-area');
    main.waiting.setConnected(false);
    for (const id of ['limit', 'resumed', 'access']) assert.deepEqual(look(id), ['Activity unconfirmed', 'neutral', 'ring/ink'], id);
});

test('Main paints the selected wake name, never a stale stamp, and keeps the neighbouring Resume', (t) => {
    const previous = currentPayload();
    setDictionary({ language: 'ru', entries: { 'code:task.title.own_time': { text: 'Своё время' } } });
    const main = mainPage(t);
    t.after(() => setDictionary(previous));
    const title = (id) => find(main.actionNode(id), node => node.tagName === 'STRONG');
    const peer = action('literal', { task_name: 'Own time' });
    const runTitle = { text: 'Own time', task_attempt: 1, own_time_title: true };
    const paint = (patch = {}) => main.waiting.snapshot(census({ actions: [
        action('wake', { task_name: 'Own time', task_attempt: 1, run_title: runTitle, ...patch }), peer,
    ] }));

    paint();
    assert.equal(title('wake').textContent, 'Своё время');
    assert.equal(title('literal').textContent, 'Own time');
    assert.equal(title('literal').getAttribute('data-i18n-authored'), '');
    const resume = find(main.actionNode('literal'), node => node.dataset.resumeRun === '1');
    assert.equal(resume.disabled, false);
    for (const patch of [{ task_attempt: 2 }, { task_attempt: undefined }, { activity_id: 'foreign' },
        { run_title: { text: 'Own time', task_attempt: 1 } }, { title: 'Own time' }]) {
        paint(patch);
        assert.equal(title('wake').textContent, 'Own time');
        assert.equal(find(main.actionNode('literal'), node => node.dataset.resumeRun === '1'), resume);
        assert.equal(resume.disabled, false);
    }
});

test('a question the pill lands on, mounted before or by the press, asks its owner for its row; an action does not', async t => {
    // chat_decision.addressQuestion reads the detail only for a copy that names no row yet (web/tests/chat_decision.test.js).
    const main = mainPage(t);
    main.filler('2020-01-01T08:00:00Z');
    main.card(question('loaded', { ts: '2020-01-01T09:00:00Z' }));
    main.filler('2020-01-01T12:00:00Z');
    main.feed.scrollTop = 2 * ROW;
    const later = question('later', { ts: '2020-01-01T10:00:00Z' });
    main.waiting.snapshot(census({ questions: [question('loaded', { ts: '2020-01-01T09:00:00Z' }), later],
        actions: [action('paused')] }));
    for (const title of ['Question loaded?', 'Question later?', 'Task paused']) await main.choose(title);
    assert.deepEqual(main.calls.mounted, [later], 'the off-window copy mounts on its press');
    assert.deepEqual(main.calls.addressed, [['task-1', 'loaded'], ['task-1', 'later']]);
});
