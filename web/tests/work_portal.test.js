// One work, one card (work_portal.js) through the real Main chat consumer: a card whose work moved into a Project
// room stays the same node and becomes its portal — from /api/state task_bindings, from a census row naming the
// Project, and from a project_started / project_handoff row (no second entry) — reads its present from the
// all-chat census (CONTRACTS K8: last_line, last_line_at, tool_calls, detached), keeps its commands (… [Stop…]), and
// settles from the completion row's typed outcome. A census without the new fields leaves today's card.
import assert from 'node:assert/strict';
import test, { after } from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { formatMsgTime } from '../modules/chat_activity.js';
import { createWorkPortals } from '../modules/work_portal.js';
import { roomSocket } from '../modules/room_retire.js';
import { closeTaskControlMenu } from '../modules/task_control_menu.js';
import { clock } from '../modules/work_status.js';
import { ElementStub, PREVIEW_SCOPE, installDom, restoreDom, walkCard } from './chat_dom_fixture.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { projection, room as serverRoom, SERVER_CASES, SERVER_NAMING_REFUSALS, work as fixtureWork } from './work_fixture.js';
import { CODE_PREFIX, applyPayload, flushMisses, pendingMisses, setMissTransport, tx } from '../modules/i18n.js';
import { TASK_CAUSE_PHRASES } from '../modules/task_reason_words.js';
import { taskReasonDetail } from '../modules/log_events.js';

const originalQuery = ElementStub.prototype.querySelector;
after(() => { ElementStub.prototype.querySelector = originalQuery; });
ElementStub.prototype.querySelector = function (selector) {
    const direct = originalQuery.call(this, selector);
    if (direct) return direct;
    for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
    return null;
};

// A bubbling event, as the browser delivers the Continue control's announcement to its chat's feed.
const originalDispatch = ElementStub.prototype.dispatchEvent;
after(() => { ElementStub.prototype.dispatchEvent = originalDispatch; });
ElementStub.prototype.dispatchEvent = function (event) {
    for (let node = this; node; node = node.parentNode) {
        for (const fn of node.listeners?.get(event.type) || []) fn(event);
        if (!event.bubbles) break;
    }
    return true;
};

const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };

function fixture({ history = [], details = {}, continues = {}, chatId = 1, hold = {}, fail = {}, historyGate = null,
    detailReply, stopFailure = false, conversion = null, held = false } = {}) {
    const reads = [];
    const posts = [];
    const env = installDom(async (url, init = {}) => {
        const path = String(url);
        if (init.method === 'POST' && path.endsWith('/projects/from-task') && conversion) return conversion(init);
        if (init.method === 'POST' && path.endsWith('/continue')) {
            return { ok: true, json: async () => continues[path.split('/').at(-2)] || { ok: false, error: 'not admitted' } };
        }
        if (init.method === 'POST') {
            posts.push(path);
            if (stopFailure && path.endsWith('/cancel')) return { ok: false, status: 409, json: async () => ({ error: 'Synthetic refusal' }) };
            return { ok: true, json: async () => ({ ok: true, applied: true }) };
        }
        if (path.startsWith('/api/tasks/')) {
            const id = path.split('/').pop().split('?')[0];
            reads.push(id);
            if (detailReply) return detailReply(id, reads.filter(key => key === id).length);
        }
        // A history read the test gates answers only when the gate opens: the instance's own first read (after its
        // hydration window, a timer) and the test's own both wait, whatever the host's timer granularity.
        if (path.startsWith('/api/chat/history') && historyGate) await historyGate;
        // A read the test holds open answers only when the test releases it.
        if (path.startsWith('/api/tasks/') && hold[path.split('/').pop().split('?')[0]]) await hold[path.split('/').pop().split('?')[0]];
        // A read the test fails answers 500, which the strict read raises: a failed read, never an absent record.
        if (path.startsWith('/api/tasks/') && fail[path.split('/').pop().split('?')[0]]) {
            return { ok: false, status: 500, json: async () => ({ error: 'unavailable' }) };
        }
        // `null` is a record the host does not have: its real answer, a 404.
        if (path.startsWith('/api/tasks/') && details[path.split('/').pop().split('?')[0]] === null) {
            return { ok: false, status: 404, json: async () => ({ error: 'task not found' }) };
        }
        return { ok: true, json: async () => (path.startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : path.startsWith('/api/tasks/') ? details[path.split('/').pop().split('?')[0]] || { status: 'running' }
                : { active_direct_turns: [] }) };
    });
    const handlers = socketListeners();
    let generation = 0, connected = true;
    // `held`: the room's own socket view (room_retire.js) on one page socket, and a window the test hides and shows.
    const visibility = [];
    if (held) globalThis.document.addEventListener = (type, fn) => type === 'visibilitychange' && visibility.push(fn);
    const socket = { on: handlers.on, isConnected: () => connected, send() {},
        ws: { id: 1 }, servingProfileScope: () => PREVIEW_SCOPE };
    const instance = createChatInstance({
        ws: held ? roomSocket(socket) : socket,
        state: { activePage: 'chat', projectChatIds: new Set([7]), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, asPanel: chatId !== 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    const card = (id) => walkCard(messages, id);
    return {
        instance, messages, card, reads, posts,
        connection: (on) => { connected = on; if (!on) handlers.get('close')?.(); },
        part: (id, attr) => card(id)?.querySelector(`[data-${attr}]`),
        narrate: (taskId, content, seconds = 0, extra = {}) => handlers.get('chat')({ chat_id: chatId, role: 'assistant',
            is_progress: true, narration: true, task_id: taskId, content, ts: `2026-10-10T12:00:${String(seconds).padStart(2, '0')}Z`,
            ...extra }),
        frame: (row) => handlers.get('chat')({ chat_id: chatId, ...row }),
        emit: (type, row) => handlers.get(type)?.(row),
        state: (data) => instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
            active_chat_activities: [], projects: [{ id: 'p-1', name: 'Audit', chat_id: 7 },
                { id: 'p-2', name: 'Release', chat_id: 8 }], ...data }),
        visible: (shown) => { globalThis.document.hidden = !shown; visibility.forEach(fn => fn({ type: 'visibilitychange' })); },
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

const room = (extra = {}) => ({ activity_id: 'w-1', chat_id: 7, kind: 'managed_task', phase: 'working', cancelable: true,
    started_at: Date.parse('2026-10-10T12:00:00Z') / 1000, ...extra });
const controls = (f, id) => (f.card(id)?.querySelector('.chat-live-actions')?.children || []).map((node) => node.textContent);
// The Project reference leads the card's own action row, under its meta line (owner 26.10, B).
const reference = (node) => node?.querySelector('[data-live-foot-end]')?.firstElementChild || null;
const shownName = (node) => reference(node)?.querySelector('.chat-live-project-name')?.textContent;

test('a bound card becomes its work\'s portal in place: Project reference, the room\'s present, Stop…', async () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        const node = f.card('w-1');
        assert.ok(node, 'the work card is in Main');
        f.state({ task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Audit' }],
            active_chat_activities: [room({ last_line: 'Checking the third project.', last_line_at: '2026-10-10T12:05:00Z',
                tool_calls: 41 })] });
        await settle();
        assert.ok(f.card('w-1') === node, 'the SAME node, never a second card or an entry');
        assert.equal(node.dataset.portal, '1');
        assert.equal(node.dataset.projectId, 'p-1');
        const door = reference(node);
        assert.ok(door?.classList.contains('chat-live-bound-pointer'), 'the Project reference leads the card\'s action row');
        assert.equal(door.getAttribute('aria-label'), 'Open project Audit');
        assert.equal(shownName(node), 'Audit', 'a Project named apart from its work shows its name');
        assert.equal(node.querySelectorAll('[data-intent="open-project"]').length, 1, 'one door, never a second footer');
        assert.equal(f.part('w-1', 'live-activity').textContent, 'Checking the third project.', 'the room\'s latest line');
        assert.match(f.part('w-1', 'live-meta').innerHTML, /41 tool calls/);
        assert.match(f.part('w-1', 'live-meta').innerHTML, /updated /);
        assert.deepEqual(controls(f, 'w-1'), ['Stop…'], 'one action row of commands: Stop… while the room runs it (Reply is the row menu\'s)');
        assert.ok(!node.querySelector('[data-turn-into-project]'), 'a moved work no longer converts');
        assert.equal(messages(f).filter((child) => child.classList.contains('project-handoff')).length, 0);
    } finally { f.close(); }
});

const messages = (f) => f.messages.children;

const status = (f, id = 'w-1') => {
    const chip = f.part(id, 'live-phase');
    const line = f.part(id, 'live-phase-secondary');
    return [chip.hidden ? null : chip.textContent, chip.firstElementChild.dataset.shape, line.hidden ? '' : line.textContent,
        controls(f, id)];
};
const audit = room({ project_id: 'p-1', project_name: 'Audit' });
const startedAudit = { chat_id: 1, task_id: 'w-1', role: 'system', system_type: 'project_started',
    project_id: 'p-1', project_name: 'Audit', task_name: 'Compare notes', ts: '2026-10-10T12:00:00Z', history_id: 'audit-start' };
const stop = { action: 'stop', target: 'w-1' };
const pause = { action: 'pause', target: 'w-1' };
const resume = { action: 'resume', target: 'w-1' };
// Also exercise projections without a Project id: the positively bound room is sufficient.
const work = (...args) => { const value = fixtureWork(...args); delete value.project_id; return value; };
const partial = (works, activities = []) => ({ active_chat_activities_complete: false,
    active_chat_activities: activities, ...projection(7, works, null, false) });
const unconfirmed = ['Activity unconfirmed', 'ring', '', []];

test('conversion leaves Main controls available and a concurrent binding survives its late refusal', async () => {
    let resolve;
    let sends = 0;
    let sent;
    const reply = new Promise(done => { resolve = done; });
    const f = fixture({ conversion: (init) => { sends += 1; sent = JSON.parse(init.body); return reply; } });
    const held = { activity: 'paused', controls: [stop, resume] };
    try {
        f.narrate('w-1', 'Reading the harbor map.');
        const node = f.card('w-1');
        const convert = node.querySelector('[data-turn-into-project]');
        clickControl(convert);
        clickControl(convert);
        assert.equal(sends, 1);
        assert.deepEqual(sent, { task_id: 'w-1' }, 'the server owns the destination id and the name');
        assert.equal(node.dataset.projectCreating, '1');
        assert.equal(convert.disabled, true);

        const main = { ...audit, chat_id: 1 };
        f.state({ ...partial([work(main, held)], [main]), ...projection(1, [work(main, held)], null, false) });
        assert.ok(f.part('w-1', 'resume-run'));
        assert.ok(f.part('w-1', 'cancel-run'));
        f.state({ ...partial([work(audit, held)], [audit]),
            task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } } });
        assert.equal(shownName(node), 'Audit');
        assert.equal(node.dataset.projectCreating, undefined);
        assert.deepEqual(status(f), ['Paused', 'pause', '', ['Resume', 'Stop…']]);

        resolve({ ok: false, status: 409, json: async () => ({ reason_code: 'project_name_unavailable' }) });
        await settle();
        assert.equal(f.card('w-1'), node);
        assert.ok(!node.querySelector('[data-turn-into-project]'));
        assert.deepEqual(status(f), ['Paused', 'pause', '', ['Resume', 'Stop…']]);
    } finally { f.close(); }
});

test('a naming refusal shows the server\'s one sentence and leaves the card and its button for a retry', async () => {
    const sentences = SERVER_NAMING_REFUSALS; // every typed refusal the server can send, as it words it (the shared fixture)
    const russian = 'Модель, называющая проекты, недоступна, поэтому работа осталась в Main.';
    const toasts = (text) => {
        const found = [];
        const walk = (node) => { for (const child of node.children || []) { if (child.textContent === text) found.push(child); walk(child); } };
        walk(document.body);
        return found;
    };
    const everyToast = () => {
        const found = [];
        const walk = (node) => { for (const child of node.children || []) { if (child.textContent) found.push(child.textContent); walk(child); } };
        walk(document.body);
        return found;
    };
    setMissTransport(() => Promise.resolve(null));
    for (const [reason, sentence] of Object.entries(sentences)) {
        // The sentence is the server's, read through the one `tr` seam under the card's own code: an English client
        // shows it as written; a translated one shows its entry, or the server's English while it is reported missing.
        for (const language of ['english', 'translated', 'missing']) {
            const code = `${CODE_PREFIX}task.card.project_refused.${reason}`;
            applyPayload(language === 'english' ? { language: '', english: true, revision: 0, entries: {} }
                : { language: 'ru', english: false, revision: 1, entries: language === 'translated' ? { [code]: { text: russian } } : {} });
            const sent = [];
            const f = fixture({ conversion: async (init) => { sent.push(init); return { ok: false, status: 409,
                json: async () => ({ error: sentence, reason_code: reason }) }; } });
            const restore = quietToasts();
            try {
                f.narrate('w-1', 'Reading the harbor map.');
                const node = f.card('w-1');
                clickControl(node.querySelector('[data-turn-into-project]'));
                await settle();
                const shown = language === 'translated' ? russian : sentence;
                assert.equal(toasts(shown).length, 1, `${reason} (${language}): the sentence the server wrote, as written or as translated`);
                assert.equal(toasts(language === 'translated' ? sentence : russian).length, 0, `${reason} (${language}): one text only`);
                assert.ok(!everyToast().some((text) => text.startsWith('Project conversion not confirmed')),
                    `${reason}: a typed refusal is no unknown outcome`);
                assert.deepEqual(pendingMisses().filter((key) => key === code), language === 'missing' ? [code] : [],
                    `${reason} (${language}): a sentence the memory lacks is reported once, by the card's own code`);
                assert.equal(sent.length, 1, `${reason} (${language}): one request; nothing retries by itself`);
                assert.equal(f.card('w-1'), node, 'the card stays in Main');
                const again = node.querySelector('[data-turn-into-project]');
                assert.ok(again && !again.disabled, 'the existing button is available again');
                assert.equal(again.textContent, 'Turn into project');
                assert.equal(node.dataset.projectCreating, undefined);
                clickControl(again);
                await settle();
                assert.equal(sent.length, 2, `${reason} (${language}): the explicit press is the only retry`);
            } finally { restore(); f.close(); flushMisses(); applyPayload({ language: '', english: true, revision: 0, entries: {} }); }
        }
    }
});

test('a conversion\'s notices ask for their words, never for the project\'s name or the server\'s reason', async () => {
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, revision: 1, entries: {} });
    const replies = [{ ok: false, status: 500, json: async () => ({ error: 'Quill 7 holds the lock' }) },
        { ok: true, status: 200, json: async () => ({ project: { id: 'quill-7', name: 'Quill 3', chat_id: 77 }, binding: { project_id: 'quill-7' } }) }];
    const f = fixture({ conversion: async () => replies.shift() });
    const restore = quietToasts();
    try {
        f.narrate('w-1', 'Reading the harbor map.');
        for (let press = 0; press < 2; press += 1) { clickControl(f.card('w-1').querySelector('[data-turn-into-project]')); await settle(); }
        const said = [];
        const walk = (node) => { for (const child of node.children || []) { if (/^toast-words/.test(child.className)) said.push(child.textContent); walk(child); } };
        walk(document.body);
        assert.deepEqual(said.filter((words) => /Quill/.test(words)), ['Project conversion not confirmed: Quill 7 holds the lock', 'Project created: Quill 3']);
        said.forEach((words) => tx(words));  // the overlay's own question about a toast
        assert.deepEqual(pendingMisses().filter((key) => /quill|^project c/i.test(key)), ['Project conversion not confirmed: {reason}', 'Project created: {name}']);
    } finally { restore(); f.close(); flushMisses(); applyPayload({ language: '', english: true, revision: 0, entries: {} }); }
});

test('R2: a projected finalizing outcome never inherits a running row’s axes', () => {
    const f = fixture();
    const running = { ...audit, task_attempt: 1, status: 'running', outcome_axes: { lifecycle: { status: 'running' } } };
    const finishing = work(audit, { transition: 'finalizing', outcome: 'cancelled' });
    try {
        f.frame(startedAudit);
        f.state(partial([finishing], [running]));
        assert.deepEqual(status(f), ['Stopped', 'dot', 'Finalizing…', []]);
        assert.equal(f.card('w-1').dataset.finished, '0');
    } finally { f.close(); }
});

test('a portal says why its work was cut off while the wrap-up runs; an answered one keeps its last line', () => {
    const f = fixture(), step = 'Comparing the source notes.';
    const said = () => [...status(f).slice(0, 3), f.part('w-1', 'live-activity').textContent];
    const census = (word, row) => f.state(partial([work(audit, { transition: 'finalizing', outcome: word })],
        [{ ...audit, task_attempt: 1, phase: 'finalizing', last_line: step, ...row }]));
    const cut = { status: 'failed', reason_code: 'provider_unavailable',
        outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed' } } };
    try {
        f.frame(startedAudit);
        census('cancelled', cut);
        assert.deepEqual(said(), ['Stopped', 'dot', 'Finalizing…', TASK_CAUSE_PHRASES.provider_unavailable]);
        census('completed', { status: 'completed', outcome_axes: { lifecycle: { status: 'completed' } } });
        assert.deepEqual(said(), ['Done', 'dot', 'Finalizing…', step], 'the cause left with its outcome');
        census('completed', cut);
        assert.deepEqual(said(), ['Done', 'dot', 'Finalizing…', step], 'a row that says another ending does not speak for the word');
        census('cancelled', { ...cut, status: 'running', outcome_axes: { lifecycle: { status: 'running' } } });
        assert.equal(said()[3], step, 'a row still running says nothing of an ending');
        // Two endings of a completed run: its author stopped it, and its reviewers did not accept it.
        const ended = (axes) => ({ status: 'completed', reason_code: 'final_message', outcome_axes: { lifecycle: { status: 'completed' }, ...axes } });
        const stopped = ended({ execution: { status: 'ok', task_completion: { action: 'stop', rationale: 'Two checks remain.' } },
            objective: { status: 'fail', source: 'task_completion', reason: 'author_stop' } });
        const rejected = ended({ review: { status: 'fail', acceptance_decision: { status: 'finalized_unaccepted', reason: 'review_failed' } } });
        for (const [word, row, heading, why] of [['cancelled', stopped, 'Stopped', /Two checks remain/], ['failed', rejected, 'Failed', /\w/]]) {
            census(word, row);
            assert.deepEqual(said(), [heading, 'dot', 'Finalizing…', taskReasonDetail(row)]);
            assert.match(taskReasonDetail(row), why);
        }
    } finally { f.close(); }
});

// An answer still owed to its room when the app stopped: the census lists the work no more, and its own record, read
// after every census, keeps its wrap-up open. The word never stands alone, not even while that record is being read.
test('a portal no census lists any more says why from its own record, and keeps it between the reads', async () => {
    const details = { 'w-1': { task_id: 'w-1', status: 'failed', task_attempt: 1, task_phase: 'finalizing', terminal_origin: 'model_final',
        reason_code: 'finalization_incomplete', finalization_recovery: { cause: 'app_stop', answer: 'owed', attempt: 1, delivery_bound: false },
        outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'finalization_incomplete' } } } };
    const f = fixture({ details }), why = TASK_CAUSE_PHRASES.finalization_incomplete;
    const said = () => [status(f)[0], f.part('w-1', 'live-activity').textContent];
    try {
        f.frame(startedAudit);
        f.state({});
        await settle();
        assert.deepEqual([...said(), status(f)[2]], ['Stopped', why, 'Finalizing…']);
        for (let poll = 0; poll < 2; poll += 1) {
            f.state({});
            assert.deepEqual(said(), ['Stopped', why], 'the next census names it no more, and blanks nothing');
            await settle();
            assert.deepEqual(said(), ['Stopped', why]);
        }
        // It is listed again and runs: the line is its own, not an ending's.
        f.state(partial([work(audit)], [{ ...audit, task_attempt: 2, last_line: 'Comparing the source notes.' }]));
        assert.equal(said()[1], 'Comparing the source notes.');
    } finally { f.close(); }
});

// The copy of a delivered answer whose packaging was cut off (a stop of the app) names no recovery: read alone, its axes
// would say that nothing came. The host's own reading travels on it (tests/test_project_completion_mirror.py builds it).
for (const [phase, heading, artifacts, cause] of [
    ['warn', 'Done with warnings', 'missing', 'The answer was delivered. The task stopped before its review evidence, artifacts and cost accounting were stored · Some result files are missing or could not be preserved.'],
    ['done', 'Done', 'not_applicable', 'The answer was delivered. The task stopped before its review evidence, artifacts and cost accounting were stored.'],
]) test(`a portal takes the host's reading of a delivered answer whose packaging was cut off: ${heading}`, () => {
    const f = fixture();
    try {
        f.frame(startedAudit);
        f.state(partial([work(audit)], [{ ...audit, task_attempt: 1, last_line: 'Comparing the source notes.' }]));
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_attempt: 1, status: 'failed', completion_answer: 'The audit is complete.', ts: '2026-10-10T12:00:20Z',
            outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'finalization_incomplete' }, artifacts: { status: artifacts } },
            completion_notice: { neutral: false, detail: cause, phase, salvage: '', cause, undescribed: [] } });
        assert.deepEqual([status(f)[0], f.part('w-1', 'live-activity').textContent], [heading, cause]);
    } finally { f.close(); }
});

// Main's copy carries the outcome axes, not the delivery to the Project's room or who stopped the work: only the host can say
// those. A copy saved before 23 Dec 2026 stores a fact for Details as its cause, marked `neutral`; a later one stores none.
// One saved before 12 Nov read Done with warnings over that very fact, so there it is still the reason.
const undelivered = 'Sending the final answer was not confirmed after the delivery attempts ran out; no copy of the answer could be saved.';
const byApp = 'Stopped from the app (Stop now).', noReceipt = 'No host verification receipt was recorded; other checks may have run.';
const leftFiles = { mutation_attribution: { uncommitted_remainder: { state: 'known', count: 2 } } };
for (const [name, notice, line, { status: ended = 'completed', heading = 'Done', execution = {} } = {}] of [
    ['an older copy stores it as the cause', { neutral: true, cause: TASK_CAUSE_PHRASES.receipt_absent }, 'Forty sources agree.'],
    ['a later copy stores no cause', { neutral: true, cause: '' }, 'Forty sources agree.'],
    ['the page itself reads a count of left files beside it', { neutral: true, cause: '' }, '2 uncommitted files remain in the saved candidate.', { execution: leftFiles }],
    ['the host names a lost delivery beside it', { neutral: false, detail: undelivered, cause: `Source Project: ${undelivered}` }, `Source Project: ${undelivered}`],
    ['the host names who stopped the work beside it', { neutral: false, phase: 'cancelled', detail: byApp, cause: byApp }, byApp, { status: 'cancelled', heading: 'Stopped' }],
    ['it was the whole reason of an older warning', { neutral: true, phase: 'warn', cause: noReceipt }, noReceipt, { heading: 'Done with warnings' }],
]) test(`a portal keeps a fact for Details off its line and any other cause on it: ${name}`, () => {
    const f = fixture();
    try {
        f.frame(startedAudit);
        f.state(partial([work(audit)], [{ ...audit, task_attempt: 1, last_line: 'Comparing the source notes.' }]));
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_attempt: 1, status: ended, completion_answer: 'The audit is complete.', wake_summary: 'Forty sources agree.', ts: '2026-10-10T12:00:20Z',
            outcome_axes: { lifecycle: { status: ended }, execution: { status: 'ok', ...execution }, objective: { status: 'pass', warnings: ['receipt_absent'] } },
            completion_notice: { detail: '', phase: 'done', salvage: '', undescribed: [], ...notice } });
        assert.deepEqual([status(f)[0], f.part('w-1', 'live-activity').textContent], [heading, line]);
    } finally { f.close(); }
});

test('a portal keeps its own words for an ending it reads as the host does, and takes the host\'s where it has none', () => {
    const said = 'Модель не дала ответа.', byAgent = 'Stopped by Ouroboros · no longer needed.';
    applyPayload({ language: 'ru', english: false, revision: 1, entries: { [`${CODE_PREFIX}task.cause.provider_unavailable`]: { text: said } } });
    const stopped = { status: 'cancelled', outcome_axes: { lifecycle: { status: 'cancelled' }, execution: { status: 'cancelled', reason_code: 'cancelled' } },
        completion_notice: { neutral: false, detail: byAgent, phase: 'cancelled', cause: byAgent, undescribed: [], salvage: '' } };
    const wrapUp = 'Stopped from the app (Wrap up).', unanswered = { status: 'failed', reason_code: '',
        outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'owner_requested_finalization' } },
        completion_notice: { neutral: false, detail: wrapUp, phase: 'cancelled', cause: wrapUp, undescribed: [], salvage: '' } };
    // The copy's axes name a silent provider, so the page says it in the reader's language; who stopped a work they do not
    // name, nor that a Wrap up went unanswered: "no description yet" is no words of its own.
    for (const [extra, line] of [[{}, said], [stopped, byAgent], [unanswered, wrapUp]]) {
        const f = fixture();
        try {
            f.frame(startedAudit);
            f.state(partial([work(audit)], [{ ...audit, task_attempt: 1, last_line: 'Comparing the source notes.' }]));
            f.frame(cutRow('w-1', null, { task_attempt: 1, ...extra }));
            assert.equal(f.part('w-1', 'live-activity').textContent, line);
        } finally { f.close(); }
    }
    flushMisses(); applyPayload({ language: '', english: true, revision: 0, entries: {} });
});

for (const [axis, observed, heading] of [['execution', 'degraded', 'Done with warnings'],
    ['review', 'fail', 'Failed']]) test(`bare completed cannot erase a known ${observed} outcome`, () => {
    const f = fixture();
    const row = { ...audit, task_attempt: 1, phase: 'finalizing', status: 'completed' };
    const finishing = work(audit, { transition: 'finalizing', outcome: 'completed' });
    const axes = { lifecycle: { status: 'completed' }, [axis]: { status: observed } };
    try {
        f.frame(startedAudit);
        f.state(partial([finishing], [{ ...row, outcome_axes: axes }]));
        const chip = [heading, 'dot', 'Finalizing…'];
        assert.deepEqual(status(f).slice(0, 3), chip);
        f.state(partial([finishing], [{ ...row, outcome_axes: { lifecycle: axes.lifecycle } }]));
        assert.deepEqual(status(f).slice(0, 3), chip);
        f.state(partial([finishing]));
        assert.deepEqual(status(f).slice(0, 3), chip, 'the work-only word cannot replace an outcome with axes');
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1',
            task_attempt: 1, status: 'completed', outcome_axes: { lifecycle: axes.lifecycle, [axis]: { status: 'ok' } } });
        assert.deepEqual(status(f), ['Done', 'dot', '', []]);
    } finally { f.close(); }
});

const skillReview = (owner = 'w-1') => ({ role: 'system', system_type: 'skill_review', task_id: owner,
    review_group: { surface: 'skill', id: `task:${owner}:audit-skill`, presentation_owner_task_id: owner,
        skill: 'audit-skill', status: 'clean', attempts: [{ job_id: 'audit-job', skill: 'audit-skill', status: 'clean' }] } });

test('R2: an inert Skill review owner becomes a visible portal even while both live and detail reads have gaps', async () => {
    const f = fixture({ fail: { 'w-1': true } });
    try {
        f.frame(skillReview());
        const keeper = f.card('w-1');
        assert.equal(f.part('w-1', 'live-phase').hidden, true, 'review alone is an inert anchor');
        await settle();
        f.state(partial([]));
        f.frame(startedAudit);
        assert.equal(f.card('w-1'), keeper);
        assert.deepEqual(status(f), unconfirmed);
        assert.equal(reference(keeper).getAttribute('aria-label'), 'Open project Audit');
        f.state(partial([work(audit, { controls: [stop] })]));
        assert.deepEqual(status(f), ['Working', 'moving', '', ['Stop…']]);
    } finally { f.close(); }
});

test('R2: a replayed pre-conversion progress row preserves the portal’s legacy Stop trigger', async () => {
    const history = [{ ...startedAudit, role: 'assistant', system_type: '', is_progress: true, narration: true,
        cancelable: true, history_id: 'pre-move', text: 'Starting to compare the notes in Main.' }];
    const f = fixture({ history });
    try {
        f.frame(startedAudit);
        f.state(partial([], [audit]));
        const trigger = f.part('w-1', 'cancel-run');
        assert.ok(trigger);
        trigger.focus();
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(f.part('w-1', 'cancel-run'), trigger);
        assert.equal(document.activeElement, trigger);
    } finally { f.close(); }
});

test('R2: a portal uses a matching project or its positively known address, not an origin queue row', () => {
    const f = fixture();
    const origin = { ...audit, chat_id: 8, project_id: '' };
    const unlabelled = { ...audit, project_id: '' };
    const snapshot = (bound, row) => f.state({ ...partial([], [row]), task_bindings: bound, projects: [] });
    try {
        f.frame(startedAudit);
        snapshot({}, origin);
        assert.deepEqual(status(f), unconfirmed);
        snapshot(undefined, audit); // positively binds its room even without a registry read
        assert.deepEqual(status(f), ['Working', 'moving', '', ['Stop…']]);
        snapshot({}, unlabelled);
        assert.deepEqual(status(f), ['Working', 'moving', '', ['Stop…']], 'the same portal keeps its last positive bound chat');
        snapshot({}, origin);
        assert.deepEqual(status(f), unconfirmed);
        snapshot({ 'w-1': { project_id: 'p-1', chat_id: 9 } }, unlabelled);
        assert.deepEqual(status(f), unconfirmed, 'an authoritative address change supersedes the remembered chat');
    } finally { f.close(); }
});

test('R2: complete activity census does not settle a portal during incomplete upkeep projection', async () => {
    const f = fixture({ details: { 'w-1': { task_id: 'w-1', status: 'completed' } } });
    try {
        f.frame(startedAudit);
        f.state({ ...projection(7, [], null, false), active_chat_activities: [] });
        await settle();
        assert.equal(f.reads.length, 0, 'no negative inference on an incomplete work read');
        f.state(partial([work(audit, { transition: 'finalizing', outcome: 'completed' })]));
        assert.deepEqual(status(f), ['Done', 'dot', 'Finalizing…', []]);
        assert.equal(f.card('w-1').dataset.finished, '0');
        f.state({ active_chat_activities: [] }); // legacy host, no works/works_complete
        await settle();
        assert.ok(f.reads.includes('w-1'));
        assert.deepEqual(status(f), ['Done', 'dot', '', []]);
    } finally { f.close(); }
});

test('R2: delayed detail can file reviews without concluding an again-live Main portal', async () => {
    let release;
    const f = fixture({ hold: { 'w-1': new Promise(resolve => { release = resolve; }) }, details: {
        'w-1': { task_id: 'w-1', status: 'failed', plan_review_state: { waves_omitted: 0,
            waves: [{ request_fingerprint: 'plan-after-start', aggregate: 'GREEN', closed: true }] } },
    } });
    try {
        f.frame(startedAudit);
        f.state({ active_chat_activities: [] });
        assert.ok(f.reads.includes('w-1'));
        f.state(partial([work(audit, { transition: 'finalizing', outcome: 'completed' })]));
        release();
        await settle();
        assert.deepEqual(status(f), ['Done', 'dot', 'Finalizing…', []]);
        assert.equal(f.card('w-1').dataset.finished, '0');
        assert.match(f.part('w-1', 'live-review-summary')?.textContent || '', /Reviews 1/);
    } finally { release(); f.close(); }
});

for (const [reader, missing, rootOnly] of [['census', false, true], ['census', true, false],
    ['review reference', false, false]]) test(`late ${reader} detail (${missing ? '404' : 'Stopped'}) cannot settle after a positive return`, async () => {
    let release;
    const id = 'w-1';
    const details = { [id]: missing ? null : { task_id: id, status: 'failed', plan_review_state: { waves_omitted: 0,
        waves: [{ request_fingerprint: 'plan-after-start', aggregate: 'GREEN', closed: true }] } } };
    const f = fixture({ hold: { [id]: new Promise(resolve => { release = resolve; }) }, details });
    const finishing = ['Done', 'dot', 'Finalizing…', []];
    try {
        f.frame(startedAudit);
        if (reader === 'census') f.state({ active_chat_activities: [] });
        else {
            f.frame({ role: 'system', is_progress: true, system_type: 'review_reference', task_id: id,
                surface: 'plan_review', state_revision: 'a'.repeat(64) });
            await settle();
        }
        assert.deepEqual(f.reads, [id], 'the actual reader starts a held GET');
        const member = { activity: 'working', confirmed: true, transition: 'finalizing', mark: 'moving', live: true };
        const inProgress = rootOnly ? { confirmed: false, members: { ids: [id, 'child'], states: {
            [id]: member, child: { activity: 'unknown', confirmed: false, transition: 'none', mark: 'ring', live: false },
        } } } : {};
        f.state(partial([work(audit, { transition: 'finalizing', outcome: 'completed', ...inProgress })]));
        assert.deepEqual(status(f), finishing);
        f.state(partial([]));
        release();
        await settle();
        if (!missing) assert.match(f.part(id, 'live-review-summary')?.textContent || '', /Reviews 1/);
        assert.equal(f.card(id).dataset.finished, '0', 'the old response cannot close the episode');
        assert.deepEqual(status(f), ['Done', 'dot', '', []], 'the gap keeps the outcome, not the live hold');
        assert.deepEqual(f.reads, [id], 'partial absence cannot start another read');
        details[id] = { task_id: id, status: 'completed' };
        f.state({ active_chat_activities: [] });
        await settle();
        assert.deepEqual(f.reads, [id, id], 'another complete absence permits a fresh read');
        assert.deepEqual(status(f), ['Done', 'dot', '', []]);
        assert.equal(f.card(id).dataset.finished, '1');
        if (!missing) assert.match(f.part(id, 'live-review-summary')?.textContent || '', /Reviews 1/);
        assert.deepEqual(f.posts, []);
    } finally { release(); f.close(); }
});

test('fresh detail with failed open synthesis says Stopped; fresh absence cannot hide the outcome', async () => {
    const id = 'w-1';
    const details = { [id]: null };
    const f = fixture({ details });
    try {
        // Finish Main's initial history replay before counting reads from the test's snapshots.
        await f.instance.refreshHistory();
        assert.ok(f.instance.hasPaintedHistory(), 'Main history was applied');
        f.frame(startedAudit);
        f.state({ active_chat_activities: [] });
        await settle();
        assert.equal(status(f)[0], null, 'an absent record hides the chip only while no outcome is known');
        details[id] = { task_id: id, status: 'failed', root_phase_checkpoint: { post_task_synthesis: 'running' } };
        f.state({ active_chat_activities: [] });
        await settle();
        assert.equal(status(f)[0], 'Stopped');
        assert.equal(f.card(id).dataset.finished, '0');
        f.state(partial([]));
        assert.deepEqual(status(f), ['Stopped', 'dot', '', []]);
        details[id] = null;
        f.state({ active_chat_activities: [] });
        await settle();
        assert.deepEqual(f.reads, [id, id, id]);
        assert.deepEqual(status(f), ['Stopped', 'dot', '', []]);
        assert.equal(f.card(id).dataset.finished, '0');
        details[id] = { task_id: id, status: 'failed' };
        f.state({ active_chat_activities: [] });
        await settle();
        assert.equal(f.card(id).dataset.finished, '1');
    } finally { f.close(); }
});

for (const historyFirst of [false, true]) test(`history and work-only state join a visible portal (${historyFirst ? 'history' : 'state'} first)`, async () => {
    let release;
    const historyGate = new Promise(resolve => { release = resolve; });
    const history = [startedAudit, { task_id: 'w-1', chat_id: 1, system_type: 'task_evidence', role: 'system',
        ts: '2026-10-10T12:01:00Z', history_id: 'audit-evidence' }];
    const f = fixture({ history, historyGate });
    const listed = partial([work(audit, { call: 'sending', controls: [stop] })]);
    try {
        if (!historyFirst) f.state(listed);
        release();
        await f.instance.refreshHistory({ revision: 1 });
        if (historyFirst) {
            assert.deepEqual(status(f), unconfirmed, 'a bound card has a visible ring before any live proof');
            f.state(listed);
        }
        assert.deepEqual(status(f), ['Sending', 'moving', '', ['Stop…']]);
        assert.equal(f.reads.length, 0, 'a partial omission does not imply durable detail');
    } finally { f.close(); }
});

test('an existing Main card takes the work-only call and tail immediately when history binds it', () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Inspecting notes in Main.', 0, { cancelable: true });
        const node = f.card('w-1');
        f.state(partial([work(audit, { call: 'sending', controls: [stop] })]));
        f.frame(startedAudit);
        assert.equal(f.card('w-1'), node);
        assert.deepEqual(status(f), ['Sending', 'moving', '', ['Stop…']], 'the same body is used when the card becomes a portal');
    } finally { f.close(); }
});

test('a failed poll and an offline or projection-less body cannot keep old portal offers or tails', () => {
    const f = fixture();
    const running = partial([work(audit, { call: 'sending', controls: [stop],
        tails: [{ code: 'helpers_running', text: '1 subagent still working', count: 1 }] })]);
    const held = partial([work(audit, { activity: 'paused', controls: [stop, resume] })]);
    const main = room({ ...audit, chat_id: 1 });  // a matching Project id alone is only a lease
    const staleMain = () => f.state(partial([work(main, { controls: [stop, resume] })], [main]));
    try {
        f.narrate('w-1', 'Inspecting notes in Main.', 0, { cancelable: true });
        f.frame(startedAudit);
        f.state(running);
        assert.deepEqual(status(f), ['Sending', 'moving', '1 subagent still working', ['Stop…']]);
        f.instance.hydrateStateSnapshot(null);
        assert.deepEqual(status(f), unconfirmed, 'the REST failure retires an earlier working body');
        f.state(held);
        assert.deepEqual(status(f), ['Paused', 'pause', '', ['Resume', 'Stop…']]);
        f.state({ active_chat_activities_complete: false });
        assert.deepEqual(status(f), unconfirmed, 'an absent works field cannot offer Resume from the previous body');
        f.state(held);
        f.connection(false);
        assert.deepEqual(status(f), unconfirmed, 'the socket close itself removes the commands and live phase');
        f.state(held);
        staleMain();
        assert.deepEqual(status(f), unconfirmed, 'an offline response and the old Main marker grant no action');
        f.connection(true);  // a new connection by itself says nothing about work
        assert.deepEqual(status(f), unconfirmed);
        staleMain();
        assert.deepEqual(status(f), unconfirmed, 'a connected Main-addressed row cannot stand for the bound room');
        f.state(running);
        assert.deepEqual(status(f), ['Sending', 'moving', '1 subagent still working', ['Stop…']]);
    } finally { f.close(); }
});

test('a new finalizing result replaces a bare hold; only a known outcome survives the missing live fact', () => {
    const f = fixture();
    const open = (outcome) => partial([work(audit, { transition: 'finalizing', outcome })]);
    try {
        f.frame(startedAudit);
        f.state(open(undefined));
        assert.deepEqual(status(f), ['Finalizing…', 'moving', '', []]);
        f.state(partial([]));
        assert.deepEqual(status(f), unconfirmed, 'a bare prior hold cannot attest current activity');
        f.state(open(undefined));
        f.state(open('cancelled'));
        assert.deepEqual(status(f), ['Stopped', 'dot', 'Finalizing…', []], 'fresh answer through the existing hold');
        f.state(partial([]));
        assert.deepEqual(status(f), ['Stopped', 'dot', '', []], 'observed outcome stays without current Finalizing evidence');
        assert.equal(f.card('w-1').dataset.finished, '0');
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1',
            outcome_axes: { lifecycle: { status: 'failed' } }, status: 'failed', content: 'Export failed.' });
        assert.deepEqual(status(f), ['Stopped', 'dot', '', []]);
    } finally { f.close(); }
});

for (const [mode, expected] of [
    ['single-target projection replaces census', ['w-1']], ['appearance of an attempt number', ['w-1']],
    ['legacy WS to room poll', ['w-1']], ['ended author with surviving helper', ['w-1']],
    ['census to ended author with surviving helper', ['p']],
    ['WS attempt before poll', []], ['WS attempt followed by an older poll', []],
    ['positive attempt replacement then sparse', []], ['first known attempt then another then sparse', []],
    ['additional stop target', []], ['same group', ['w-1', 'w-2']], ['different bound chat', []],
]) test(`R2: an open Stop action keeps its episode and complete targets (${mode})`, async () => {
    const native = mode === 'legacy WS to room poll' || mode.startsWith('WS attempt');
    const survivor = mode === 'census to ended author with surviving helper';
    const f = fixture({ chatId: native ? 7 : 1 });
    const observer = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() {} };
    const click = (node) => { assert.ok(node); node.dispatchEvent({ type: 'click', target: node, stopPropagation() {} }); };
    const secondStop = { action: 'stop', target: 'w-2' };
    const snapshot = (attempt, { controls = [stop], census = false, projectionOnly = false, ended = false, roomId = 7 } = {}) => {
        const row = { ...audit, task_attempt: attempt, chat_id: roomId };
        f.state({ ...partial(census ? [] : [work(row, { controls, ...(ended ? { episode: { task_id: 'w-1', live: false } } : {}) })],
            projectionOnly ? [] : [row]), task_bindings: { 'w-1': { project_id: 'p-1', chat_id: roomId } } });
    };
    try {
        const id = survivor ? 'p' : 'w-1';
        if (survivor) {
            f.frame({ ...startedAudit, task_id: id });
            f.state(partial([], [{ ...audit, activity_id: id, task_attempt: 1 }]));
        } else if (native) f.narrate('w-1', 'Starting the archive comparison.', 0, { cancelable: true });
        else f.frame(startedAudit);
        if (mode.startsWith('WS attempt')) f.state(partial([], [{ ...audit, task_attempt: 1 }]));
        else if (mode === 'single-target projection replaces census') snapshot(1, { census: true });
        else if (mode === 'same group') snapshot(1, { controls: [stop, secondStop] });
        else if (mode === 'appearance of an attempt number' || mode === 'first known attempt then another then sparse') snapshot(undefined, { projectionOnly: true });
        else if (!native && !survivor) snapshot(1);
        const trigger = f.part(id, 'cancel-run');
        click(trigger);
        const stopNow = document.body.querySelector('[data-task-control="stop_now"]');
        if (mode === 'positive attempt replacement then sparse' || mode === 'first known attempt then another then sparse') {
            if (mode.startsWith('first')) snapshot(1);
            snapshot(2);
            snapshot(undefined, { projectionOnly: true });
        } else if (mode === 'additional stop target' || mode === 'same group') snapshot(1, { controls: [stop, secondStop] });
        else if (mode === 'different bound chat') snapshot(1, { roomId: 9 });
        else if (mode === 'ended author with surviving helper') {
            f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1',
                status: 'completed', outcome_axes: { lifecycle: { status: 'completed' } } });
            snapshot(undefined, { projectionOnly: true, ended: true });
        } else if (survivor) {
            f.state(partial([{ ...SERVER_CASES.helper_after_parent.works[0], room: 7 }]));
            f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: id, project_id: 'p-1',
                task_attempt: 1, status: 'completed', outcome_axes: { lifecycle: { status: 'completed' } } });
        } else if (mode.startsWith('WS attempt')) {
            f.emit('log', { chat_id: 7, data: { type: 'task_started', task_id: id, task_attempt: 2, cancelable: true } });
            if (mode.endsWith('older poll')) f.state(partial([], [{ ...audit, task_attempt: 1 }]));
        } else snapshot(1, { census: native });
        if (!mode.startsWith('WS attempt')) assert.equal(f.part(id, 'cancel-run'), trigger,
            'a current offer keeps the same trigger even if the old press is stale');
        click(stopNow);
        await settle();
        assert.deepEqual(f.posts, expected.map((id) => `/api/tasks/${id}/cancel`));
    } finally { closeTaskControlMenu(); globalThis.IntersectionObserver = observer; f.close(); }
});

test('an addressed ended episode paints its outcome before the completion frame and only offers its surviving Stop', () => {
    const f = fixture();
    try {
        f.frame({ ...startedAudit, task_id: 'p' });
        f.state(partial([{ ...SERVER_CASES.helper_after_parent.works[0], room: 7 }]));
        assert.deepEqual(status(f, 'p'), ['Done', 'dot', '', ['Stop…']]);
        assert.equal(f.card('p').dataset.finished, '1');
        f.state(partial([]));
        assert.deepEqual(status(f, 'p'), ['Done', 'dot', '', []]);
    } finally { f.close(); }
});

const clickControl = node => { assert.ok(node); node.dispatchEvent({ type: 'click', target: node, stopPropagation() {} }); };
const menuItem = action => document.body.querySelector(`[data-task-control="${action}"]`);
const statusLog = (f, type, attempt, extra = {}) => f.emit('log', { chat_id: 7,
    data: { type, task_id: 'w-1', task_attempt: attempt, ...extra } });
function inControlMenu(f, run) {
    const previous = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() {} };
    return Promise.resolve().then(run).finally(() => { closeTaskControlMenu(); globalThis.IntersectionObserver = previous; f.close(); });
}

test('R4: the first in-room physical ending at 0 is not older than queue ordinal 1', () => {
    const f = fixture({ chatId: 7 });
    try {
        f.narrate('w-1', 'First direct turn.', 0, { cancelable: true, task_attempt: 0 });
        f.state(partial([], [{ ...audit, kind: 'direct_chat', task_attempt: 1 }]));
        assert.ok(f.part('w-1', 'cancel-run'));
        statusLog(f, 'task_done', 0, { status: 'completed', duration_sec: 9 });
        assert.equal(f.card('w-1').dataset.finished, '1');
        assert.equal(status(f)[0], 'Done');
        assert.ok(!f.part('w-1', 'cancel-run'));
    } finally { f.close(); }
});

for (const ended of [false, true]) test(`R4: a physical retry has its own Stop after ${ended ? 'census settlement' : 'an old poll'}`, () => {
    const f = fixture({ chatId: 7 });
    return inControlMenu(f, async () => {
        const first = { ...audit, task_attempt: 1 };
        f.narrate('w-1', 'First attempt.', 0, { cancelable: true, task_attempt: 1 });
        f.state(partial([], [first]));
        clickControl(f.part('w-1', 'cancel-run'));
        const old = menuItem('stop_now');
        if (ended) {
            f.state(partial([], [{ ...first, task_attempt: 2, status: 'completed' }]));
            assert.equal(f.card('w-1').dataset.finished, '1');
        }
        statusLog(f, 'task_started', 2);
        statusLog(f, 'tool_call_started', 2, { tool: 'read_file', cancelable: true });
        clickControl(old);
        assert.deepEqual(f.posts, []);
        assert.equal(f.card('w-1').dataset.finished, '0');
        clickControl(f.part('w-1', 'cancel-run'));
        clickControl(menuItem('stop_now'));
        await settle();
        assert.deepEqual(f.posts, ['/api/tasks/w-1/cancel']);
    });
});

const bareFinal = (id = 'w-1') => ({ role: 'system', system_type: 'project_completion_summary', task_id: id,
    project_id: 'p-1', status: 'completed' });

for (const [axis, outcome, headline] of [['review', 'fail', 'Failed'], ['execution', 'degraded', 'Done with warnings']])
    test(`R4: a finished parent with a live helper refines ${outcome}, keeps Stop and publishes its closing facts`, () => {
        let release;
        const details = { p: { task_id: 'p', status: 'completed', task_attempt: 0,
            outcome_axes: { lifecycle: { status: 'completed' }, [axis]: { status: outcome } },
            continuation_offer: { eligible: true }, wake_summary: 'A durable closing sentence.' } };
        const f = fixture({ hold: { p: new Promise(resolve => { release = resolve; }) }, details });
        return inControlMenu(f, async () => {
            try {
                f.frame({ ...startedAudit, task_id: 'p' });
                const surviving = { ...SERVER_CASES.helper_after_parent.works[0], room: 7,
                    members: { ids: ['p', 'child'], states: { p: { queue_attempt: 1 } } } };
                f.state(partial([surviving]));
                const node = f.card('p');
                assert.equal(node.dataset.finished, '1');
                clickControl(f.part('p', 'cancel-run'));
                const stopNow = menuItem('stop_now');
                f.frame(bareFinal('p'));
                f.state(partial([surviving]));
                assert.deepEqual(f.reads, ['p'], 'live-tail projection and bare ending must share one GET');
                release();
                await settle();
                f.state(partial([surviving]));
                assert.deepEqual(f.reads, ['p']);
                assert.equal(f.card('p'), node);
                assert.equal(node.dataset.finished, '1');
                assert.equal(status(f, 'p')[0], headline);
                assert.ok(controls(f, 'p').includes('Continue') && controls(f, 'p').includes('Stop…'));
                assert.equal(f.part('p', 'live-activity').textContent, 'A durable closing sentence.');
                clickControl(stopNow);
                await settle();
                assert.deepEqual(f.posts, ['/api/tasks/p/cancel']);
            } finally { release(); }
        });
    });

const detailResponse = detail => ({ ok: detail !== null, status: detail === null ? 404 : 200, json: async () => detail });

for (const [signal, first] of [['complete census', null], ['bare final', { status: 'failed' }]])
    test(`R4: ${signal} uses one newer detail instead of joining the pre-proof GET`, async () => {
        let release;
        const held = new Promise(resolve => { release = resolve; });
        const f = fixture({ detailReply: async (_id, number) => {
            if (number === 1) await held;
            return detailResponse(number === 1 ? first : { status: 'completed' });
        } });
        try {
            f.frame(startedAudit);
            f.frame({ role: 'system', is_progress: true, system_type: 'review_reference', task_id: 'w-1',
                surface: 'plan_review', state_revision: 'a'.repeat(64) });
            await settle();
            assert.deepEqual(f.reads, ['w-1']);
            f.state(partial([work(audit, { controls: [stop] })], [audit]));
            if (signal === 'complete census') f.state({ works: [], works_complete: true });
            else f.frame(bareFinal());
            await settle();
            assert.deepEqual(f.reads, ['w-1', 'w-1']);
            release();
            await settle();
            assert.equal(f.card('w-1').dataset.finished, '1');
            assert.equal(status(f)[0], 'Done');
            assert.deepEqual(f.posts, []);
        } finally { release(); f.close(); }
    });

for (const refused of [false, true]) test(`R4: late detail after ${refused ? 'a refused Stop' : 'Wrap up'} cannot replace a newer phase`, () => {
    let release;
    const held = new Promise(resolve => { release = resolve; });
    const f = fixture({ stopFailure: refused, detailReply: async () => {
        await held;
        return detailResponse(refused ? { status: 'running' } : { status: 'failed' });
    } });
    return inControlMenu(f, async () => {
        try {
            f.frame(startedAudit);
            f.state(partial([], [{ ...audit, phase: 'thinking' }]));
            clickControl(f.part('w-1', 'cancel-run'));
            clickControl(menuItem(refused ? 'stop_now' : 'finalize'));
            await settle();
            assert.deepEqual(f.posts, ['/api/tasks/w-1/cancel']);
            assert.deepEqual(f.reads, ['w-1']);
            f.state(partial([work(audit, { transition: 'finalizing', outcome: 'completed', controls: [stop] })]));
            const current = status(f).slice(0, 3);
            release();
            await settle();
            assert.equal(f.card('w-1').dataset.finished, '0');
            assert.deepEqual(status(f).slice(0, 3), current);
        } finally { release(); }
    });
});

test('R4: a replayed finalizing bare completion cannot replace a typed observed outcome', async () => {
    const history = [{ ...startedAudit, role: 'system', system_type: 'task_evidence', is_progress: true,
        history_id: 'old-finalizing', task_phase: 'finalizing', status: 'completed', text: 'Earlier interim final.' }];
    const f = fixture({ history });
    try {
        f.frame(startedAudit);
        const row = { ...audit, phase: 'finalizing', status: 'completed',
            outcome_axes: { lifecycle: { status: 'completed' }, review: { status: 'fail' } } };
        f.state(partial([work(audit, { transition: 'finalizing', outcome: 'completed' })], [row]));
        assert.equal(status(f)[0], 'Failed');
        f.state(partial([]));
        await f.instance.refreshHistory({ revision: 1 });
        f.state(partial([]));
        assert.deepEqual(status(f), ['Failed', 'dot', '', []]);
    } finally { f.close(); }
});

test('R4: late review detail does not remount a card after its history page is released', async () => {
    let release;
    const id = 'w-1', history = [
        { ...startedAudit, history_id: 'old-progress', role: 'assistant', system_type: '', is_progress: true,
            narration: true, text: 'Read the archived notes.' },
        { ...startedAudit, history_id: 'old-ending', system_type: 'task_summary', status: 'completed',
            outcome_final: true, outcome_phase: 'done', outcome_axes: { lifecycle: { status: 'completed' } } },
    ];
    const details = { [id]: { status: 'completed', plan_review_state: { waves_omitted: 0,
        waves: [{ request_fingerprint: 'plan-after-history', aggregate: 'GREEN', closed: true }] } } };
    const f = fixture({ history, details, hold: { [id]: new Promise(resolve => { release = resolve; }) } });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(f.card(id)?.dataset.finished, '1');
        f.frame({ role: 'system', is_progress: true, system_type: 'review_reference', task_id: id,
            surface: 'plan_review', state_revision: 'a'.repeat(64) });
        await settle();
        assert.deepEqual(f.reads, [id]);
        // This entire old card has scrolled away; the next full history omits it.
        const offscreen = node => {
            node.getBoundingClientRect = () => ({ top: -40, bottom: -20, left: 0, right: 100, width: 100, height: 20 });
            for (const child of node.children) offscreen(child);
        };
        offscreen(f.card(id));
        history.length = 0;
        await f.instance.refreshHistory({ revision: 2 });
        assert.ok(!f.card(id), 'the old card actually leaves before the response');
        release();
        await settle();
        assert.ok(!f.card(id), 'an old review read is not a new anchor');
        assert.deepEqual(f.reads, [id]);
    } finally { release(); f.close(); }
});

test('R4: a direct turn on a projection gap needs addressed positive Stop evidence', () => {
    const f = fixture({ chatId: 7 });
    const direct = { ...audit, kind: 'direct_chat', cancelable: undefined, task_attempt: 1 };
    try {
        f.narrate('w-1', 'An ordinary direct turn.');
        f.state(partial([], [direct]));
        assert.ok(!f.part('w-1', 'cancel-run'));
        f.narrate('w-1', 'A direct turn whose current frame offers Stop.', 1, { cancelable: true, task_attempt: 0 });
        f.state(partial([], [direct]));
        assert.deepEqual(controls(f, 'w-1'), ['Stop…']);
    } finally { f.close(); }
});

for (const current of [true, false]) test(`R4: census model waiting affects controls only on its current attempt (${current})`, () => {
    const f = fixture();
    return inControlMenu(f, () => {
        f.frame(startedAudit);
        f.state(partial([], [{ ...audit, task_attempt: 2, model_waits: { wait: { state: 'waiting', task_attempt: current ? 2 : 1 } } }]));
        clickControl(f.part('w-1', 'cancel-run'));
        assert.ok(menuItem('pause') && menuItem('stop_now'));
        assert.equal(Boolean(menuItem('hurry') && menuItem('finalize')), !current);
    });
});

test('R4: a withdrawn then restored Pause cannot use the old menu; continuously offered Stop can', () => {
    const f = fixture();
    return inControlMenu(f, async () => {
        const state = controls => f.state(partial([work(audit, { controls })]));
        f.frame(startedAudit);
        state([pause, stop]);
        clickControl(f.part('w-1', 'cancel-run'));
        const oldPause = menuItem('pause'), continuousStop = menuItem('stop_now');
        state([stop]);
        state([pause, stop]);
        clickControl(oldPause);
        clickControl(continuousStop);
        await settle();
        assert.deepEqual(f.posts, ['/api/tasks/w-1/cancel']);
    });
});

for (const phase of ['queued', 'budget_pausing']) test(`legacy ${phase} keeps Pause and Stop, not Hurry or Wrap up`, () => {
    const f = fixture();
    const observer = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    try {
        f.frame(startedAudit);
        f.state(partial([], [{ ...audit, phase }]));
        f.part('w-1', 'cancel-run').dispatchEvent({ type: 'click', stopPropagation() {} });
        assert.deepEqual(document.body.querySelectorAll('[data-task-control]').map(el => el.dataset.taskControl), ['pause', 'stop_now']);
    } finally { closeTaskControlMenu(); globalThis.IntersectionObserver = observer; f.close(); }
});

test('R2: Presence census alone offers only Stop unless moved text can Pause; explicit work actions still decide', async () => {
    const f = fixture();
    const observer = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() {} };
    const click = (node) => { assert.ok(node); node.dispatchEvent({ type: 'click', target: node, stopPropagation() {} }); };
    const open = () => click(f.part('w-1', 'cancel-run'));
    const item = (action) => document.body.querySelector(`[data-task-control="${action}"]`);
    const presence = { ...audit, kind: 'presence', task_attempt: 1 };
    try {
        f.frame(startedAudit);
        f.state(partial([], [audit]));
        open();
        assert.ok(item('hurry') && item('finalize'), 'legacy managed controls survive');
        f.state(partial([], [presence]));
        open();
        assert.ok(!item('hurry') && !item('finalize') && item('stop_now'));
        f.state(partial([], [{ ...presence, presence_pause: true }]));
        open();
        assert.ok(item('pause') && item('stop_now') && !item('hurry') && !item('finalize'));
        const addressedGap = work(presence, { confirmed: false,
            gaps: [{ reason: 'episode_record_unavailable', task_id: 'w-1' }], controls: [stop] });
        f.state(partial([addressedGap], [presence]));
        open();
        assert.ok(item('stop_now') && !item('hurry'), 'a listed guarded Stop survives an unreadable episode result');
        f.state(partial([{ ...addressedGap, controls: [] }], [presence]));
        assert.deepEqual(controls(f, 'w-1'), [], 'an addressed work with no offer is not a license for legacy controls');
        f.state(partial([work(presence, { place_turn: true, controls: [stop, pause] })], [presence]));
        open();
        assert.ok(item('pause'), 'the work names the sanctioned Pause');
        click(item('stop_now'));
        await settle();
        assert.deepEqual(f.posts, ['/api/tasks/w-1/cancel']);
    } finally { closeTaskControlMenu(); globalThis.IntersectionObserver = observer; f.close(); }
});

test('an open portal Stop menu checks Pause and Stop at dispatch, without disabling a newly proved action', async () => {
    const f = fixture();
    const observer = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    const click = (node) => { assert.ok(node); node.dispatchEvent({ type: 'click', target: node, stopPropagation() {} }); };
    const menu = (action) => {
        click(f.part('w-1', 'cancel-run'));
        return document.body.querySelector(`[data-task-control="${action}"]`);
    };
    try {
        f.frame(startedAudit);
        f.state(partial([work(audit, { controls: [pause, stop] })]));
        const stalePause = menu('pause');
        f.instance.hydrateStateSnapshot(null);
        click(stalePause);
        f.state(partial([work(audit, { controls: [pause, stop] })]));
        const staleStop = menu('stop_now');
        f.state(partial([]));
        click(staleStop);
        await settle();
        assert.deepEqual(f.posts, [], 'neither stale menu item submitted a request');

        const running = () => f.state(partial([work(audit, { controls: [pause, stop] })]));
        running();
        const currentPause = menu('pause');
        running();  // a new body carrying the same attempt and target does not revoke the choice
        click(currentPause);
        await settle();
        assert.deepEqual(f.posts, ['/api/tasks/w-1/pause'], 'same action on the current work posts once');
        f.state(partial([work(audit, { activity: 'paused', controls: [resume] })]));
        const staleResume = f.part('w-1', 'resume-run');
        f.instance.hydrateStateSnapshot(null);
        click(staleResume);
        assert.deepEqual(f.posts, ['/api/tasks/w-1/pause']);
        f.state(partial([work(audit, { activity: 'paused', controls: [resume] })]));
        click(f.part('w-1', 'resume-run'));
        await settle();
        assert.deepEqual(f.posts, ['/api/tasks/w-1/pause', '/api/tasks/w-1/resume']);
    } finally { closeTaskControlMenu(); globalThis.IntersectionObserver = observer; f.close(); }
});

test('an addressed, cancelable Presence turn keeps a hard Stop even when its phase is unknown', async () => {
    const f = fixture();
    const observer = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    const click = (node) => { assert.ok(node); node.dispatchEvent({ type: 'click', target: node, stopPropagation() {} }); };
    try {
        f.frame(startedAudit);
        f.state(partial([], [{ ...audit, kind: 'presence', presence_pause: true, phase: 'unknown' }]));
        assert.deepEqual(status(f), ['Activity unconfirmed', 'ring', '', ['Stop…']]);
        click(f.part('w-1', 'cancel-run'));
        assert.ok(!document.body.querySelector('[data-task-control="pause"]'));
        click(document.body.querySelector('[data-task-control="stop_now"]'));
        await settle();
        assert.deepEqual(f.posts, ['/api/tasks/w-1/cancel']);
    } finally { closeTaskControlMenu(); globalThis.IntersectionObserver = observer; f.close(); }
});

test('a partial census unconfirms only the omitted portal until the next positive read', async () => {
    const f = fixture();
    const a = room({ project_id: 'p-1', project_name: 'Audit', last_line: 'Comparing the source notes.' });
    const b = room({ activity_id: 'w-2', chat_id: 8, project_id: 'p-2', project_name: 'Release' });
    const stop = ({ activity_id: target }) => [{ action: 'stop', target }];
    const working = work(a, { controls: stop(a) });
    const unrelated = work(b, { controls: stop(b) });
    const sending = { ...a, model_activity: { phase: 'awaiting_response' } };
    const sendingWork = work(a, { call: 'sending', controls: stop(a),
        tails: [{ code: 'helpers_running', text: '1 subagent still working', count: 1 }] });
    const snapshot = (complete, activities, works) => f.state({ active_chat_activities_complete: complete,
        active_chat_activities: activities, ...projection(7, works, null, complete) });
    const status = (id) => {
        const chip = f.part(id, 'live-phase');
        const secondary = f.part(id, 'live-phase-secondary');
        return [chip.textContent, chip.firstElementChild.dataset.shape, secondary.hidden ? '' : secondary.textContent,
            controls(f, id)];
    };
    try {
        for (const row of [a, b]) f.frame({ role: 'system', system_type: 'project_started', task_id: row.activity_id,
            project_id: row.project_id, project_name: row.project_name, task_name: `${row.project_name} work` });
        snapshot(false, [a, b], [working, unrelated]);
        await settle();
        const first = f.card('w-1'), second = f.card('w-2'), door = reference(first);
        const running = ['Working', 'moving', '', ['Stop…']];
        assert.deepEqual(status('w-1'), running, 'a listed portal takes its own phase even in a partial read');
        snapshot(true, [sending, b], [sendingWork, unrelated]);
        await settle();
        assert.deepEqual(status('w-1'), ['Sending', 'moving', '1 subagent still working', ['Stop…']]);

        snapshot(false, [b], [unrelated]);
        await settle();
        assert.deepEqual(status('w-1'), ['Activity unconfirmed', 'ring', '', []], 'omission is not current activity');
        assert.ok(f.card('w-1') === first && reference(first) === door && !first.hidden && first.dataset.finished === '0');
        assert.ok(!f.reads.includes('w-1'), 'partial absence does not send the portal down the detail path');
        assert.ok(f.card('w-2') === second);
        assert.deepEqual(status('w-2'), running, 'the other work is still listed');

        snapshot(true, [a, b], [working, unrelated]);
        await settle();
        assert.ok(f.card('w-1') === first && reference(first) === door);
        assert.deepEqual(status('w-1'), running);
    } finally { f.close(); }
});

test('a moved card follows fresh work projection, not a retained Main row or control marker', async () => {
    const f = fixture();
    const moved = room({ project_id: 'p-1', project_name: 'Audit' });
    const offered = work(moved, { call: 'sending', controls: [{ action: 'stop', target: 'w-1' }] });
    const partial = (activities, works = []) => f.state({ active_chat_activities_complete: false,
        active_chat_activities: activities, ...projection(7, works, null, false) });
    const chip = () => f.part('w-1', 'live-phase');
    try {
        f.narrate('w-1', 'Checking the notes.', 0, { cancelable: true });
        f.state({ active_chat_activities: [room({ chat_id: 1, cancelable: true })] });
        assert.ok(controls(f, 'w-1').includes('Stop…'));
        partial([moved], [work(moved)]);
        assert.equal(f.card('w-1').dataset.portal, '1');
        assert.equal(chip().textContent, 'Working', 'the new room row outranks Main’s retained, unconfirmed row');
        partial([]);
        assert.equal(chip().textContent, 'Activity unconfirmed');
        assert.deepEqual(controls(f, 'w-1'), [], 'the old Main marker is not current portal control authority');
        partial([], [work(moved)]);
        assert.equal(chip().textContent, 'Working', 'a positive work read need not include the activity row');
        assert.deepEqual(controls(f, 'w-1'), [], 'a work that offers nothing does not inherit Main’s old Stop');
        partial([], [offered]);
        f.frame({ role: 'system', system_type: 'task_evidence', task_id: 'w-1' });
        assert.equal(chip().textContent, 'Sending', 'a listed, confirmed current episode speaks without a census row');
        assert.equal(chip().firstElementChild.dataset.shape, 'moving');
        assert.deepEqual(controls(f, 'w-1'), ['Stop…'], 'the work itself lists the control');
    } finally { f.close(); }
});

test('a partial omission does not replace a portal’s observed finalizing outcome', async () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Checking the notes.');
        f.state({ active_chat_activities: [room({ chat_id: 1 })] });
        f.state({ active_chat_activities_complete: false,
            active_chat_activities: [room({ project_id: 'p-1', phase: 'finalizing', status: 'completed' })] });
        const phase = () => [f.part('w-1', 'live-phase').textContent, f.part('w-1', 'live-phase-secondary').textContent];
        assert.deepEqual(phase(), ['Done', 'Finalizing…']);
        f.state({ active_chat_activities_complete: false });
        f.frame({ role: 'system', system_type: 'task_evidence', task_id: 'w-1' });
        assert.deepEqual(phase(), ['Done', '']);
        assert.deepEqual(controls(f, 'w-1'), []);
        assert.equal(f.card('w-1').dataset.finished, '0');
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1',
            outcome_axes: { lifecycle: { status: 'completed' } }, status: 'completed', content: 'Finished.' });
        assert.deepEqual(phase(), ['Done', '']);
        assert.equal(f.card('w-1').dataset.finished, '1');
    } finally { f.close(); }
});

test('a portal whose attempt is selected without a scalar keeps the census count on its line', async () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        // A journal-only metrics frame for a numbered attempt selects the attempt (its scalar
        // store empties) without stating this attempt's counters: the census count is the work's
        // whole present and must keep the line, not the empty attempt store.
        f.emit('log', { chat_id: 1, data: { task_id: 'w-1', type: 'task_metrics_event', task_attempt: 1,
            tool_evidence: { observations: [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }] } } });
        await settle();
        f.state({ task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Audit' }],
            active_chat_activities: [room({ last_line: 'Checking the third project.', last_line_at: '2026-10-10T12:05:00Z',
                tool_calls: 41 })] });
        await settle();
        const node = f.card('w-1');
        assert.ok(node, 'the work card is in Main');
        assert.equal(node.dataset.portal, '1');
        assert.match(f.part('w-1', 'live-meta').innerHTML, /41 tool calls/);
    } finally { f.close(); }
});

test('a running portal says its census count over the count an earlier frame of its attempt froze', async () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        f.emit('log', { chat_id: 1, data: { task_id: 'w-1', type: 'task_metrics_event', task_attempt: 1, tool_calls: 7 } });
        await settle();
        f.state({ task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Audit' }],
            active_chat_activities: [room({ last_line: 'Checking the third project.', last_line_at: '2026-10-10T12:05:00Z',
                tool_calls: 41 })] });
        await settle();
        assert.equal(f.card('w-1').dataset.portal, '1');
        const meta = f.part('w-1', 'live-meta').innerHTML;
        assert.match(meta, /41 tool calls/, 'the census is the work\'s present');
        assert.doesNotMatch(meta, /(^|[^0-9])7 tool calls|≥/);
    } finally { f.close(); }
});

test('a running portal keeps its last census count through a census that omits it and a lost connection, with no command', async () => {
    const f = fixture();
    const bound = { task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Audit' }] };
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        f.emit('log', { chat_id: 1, data: { task_id: 'w-1', type: 'task_metrics_event', task_attempt: 1, tool_calls: 7 } });
        await settle();
        f.state({ ...bound, active_chat_activities: [room({ last_line: 'Checking the third project.',
            last_line_at: '2026-10-10T12:05:00Z', tool_calls: 41 })] });
        await settle();
        for (const [lose, said] of [[() => f.state({ ...bound, active_chat_activities_complete: false, active_chat_activities: [] }),
            'a partial census'], [() => f.connection(false), 'a lost connection']]) {
            lose();
            await settle();
            const meta = f.part('w-1', 'live-meta').innerHTML;
            assert.match(meta, /41 tool calls/, `${said} leaves the last count the census gave`);
            assert.doesNotMatch(meta, /(^|[^0-9])7 tool calls/, `${said} does not bring back the count an earlier frame froze`);
            assert.deepEqual(controls(f, 'w-1'), [], `${said}: a remembered count offers no command`);
        }
    } finally { f.close(); }
});

test('an older census without the new facts leaves today\'s card: its own line, a start time, no invented count', async () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        f.narrate('w-1', 'Comparing the two runs.', 1);
        const before = { title: f.part('w-1', 'live-title').textContent, line: f.part('w-1', 'live-activity').textContent };
        f.state({ projects: [], task_bindings: { 'w-1': { project_id: 'p-1' } }, active_chat_activities: [room()] });
        await settle();
        const node = f.card('w-1');
        assert.equal(node.dataset.portal, '1');
        assert.deepEqual({ title: f.part('w-1', 'live-title').textContent, line: f.part('w-1', 'live-activity').textContent },
            before, 'its own title and last line stay as they were');
        const meta = f.part('w-1', 'live-meta').innerHTML;
        assert.doesNotMatch(meta, /tool call/, 'a count the host did not send is never shown');
        assert.match(meta, /(updated|started) /, 'an unfinished card always carries a time');
        assert.equal(reference(node).getAttribute('aria-label'), 'Open project Project', 'an unnamed Project reads Project');
    } finally { f.close(); }
});

test('a census row naming the work\'s Project binds it too; detached work says in background', async () => {
    const f = fixture();
    try {
        f.narrate('w-1', 'Started the audit.');
        f.state({ projects: [], active_chat_activities: [room({ project_id: 'p-2', project_name: 'Second room', detached: true,
            last_line: 'Queued behind the build.' })] });
        await settle();
        const node = f.card('w-1');
        assert.equal(node.dataset.portal, '1');
        assert.equal(reference(node).getAttribute('aria-label'), 'Open project Second room');
        assert.equal(f.part('w-1', 'live-phase-secondary')?.textContent, 'in background');
    } finally { f.close(); }
});

test('a Main-addressed row\'s Project ID is a folder lease, not a room: the card stays Main\'s own', async () => {
    // The scope/census twin of the server rule (gateway/main_decisions.py): a Main start in a registered
    // room's folder carries that room's own ID as its lease scope while its census row keeps Main's
    // address. The ID alone binds nothing; a real move re-homes the row's address with its binding.
    const f = fixture();
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        const node = f.card('w-1');
        f.state({ projects: [{ id: 'p-2', name: 'Second room' }],
            active_chat_activities: [room({ chat_id: 1, project_id: 'p-2', project_name: 'Second room' })] });
        await settle();
        assert.ok(f.card('w-1') === node, 'the SAME card stays mounted in Main');
        assert.ok(node.dataset.portal !== '1', 'a lease is no move: the card is no portal');
        assert.equal(node.querySelectorAll('[data-intent="open-project"]').length, 0,
            'the scope alone draws no Project reference');
        // The host re-homes the row's address with its durable binding: now the same ID is the room.
        f.state({ task_bindings: { 'w-1': { project_id: 'p-2', chat_id: 7 } },
            projects: [{ id: 'p-2', name: 'Second room' }],
            active_chat_activities: [room({ chat_id: 7, project_id: 'p-2', project_name: 'Second room' })] });
        await settle();
        assert.ok(f.card('w-1') === node, 'a real move keeps the work\'s one card');
        assert.equal(node.dataset.portal, '1');
        assert.equal(reference(node).getAttribute('aria-label'), 'Open project Second room');
    } finally { f.close(); }
});

test('beside a title that already says its name the reference reads Project; its accessible name stays whole (owner 26.10, B)', async () => {
    const f = fixture();
    try {
        for (const id of ['w-1', 'w-2']) f.narrate(id, 'Reading the logs before the audit.');
        f.emit('task_named', { task_id: 'w-1', suggested_name: 'Audit the projects' });
        f.emit('task_named', { task_id: 'w-2', suggested_name: 'Audit the projects' });
        f.state({ task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 }, 'w-2': { project_id: 'p-2', chat_id: 8 } },
            projects: [{ id: 'p-1', name: 'audit  the Projects' }, { id: 'p-2', name: 'Audit room' }],
            active_chat_activities: [room(), room({ activity_id: 'w-2', chat_id: 8 })] });
        await settle();
        assert.equal(f.part('w-1', 'live-title').textContent, 'Audit the projects');
        assert.equal(shownName(f.card('w-1')), 'Project', 'the same words (case and spacing aside) are not said twice');
        assert.equal(reference(f.card('w-1')).getAttribute('aria-label'), 'Open project audit  the Projects');
        assert.equal(reference(f.card('w-1')).title, 'Open project audit  the Projects', 'the tooltip names it too');
        assert.equal(shownName(f.card('w-2')), 'Audit room', 'a differently named Project keeps its name on the capsule');
        assert.equal(reference(f.card('w-2')).getAttribute('aria-label'), 'Open project Audit room');
    } finally { f.close(); }
});

test('an unnamed portal relabels on narration and completion before the next census', async () => {
    for (const [before, after] of [['Comparing the two runs.', 'Audit the projects'],
        ['Audit the projects', 'Comparing the two runs.']]) {
        const f = fixture();
        try {
            f.narrate('w-1', before);
            const binding = { task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } },
                projects: [{ id: 'p-1', name: 'Audit the projects' }] };
            f.state({ ...binding, active_chat_activities: [room()] });
            await settle();
            f.narrate('w-1', after, 1);
            const expected = after === 'Audit the projects' ? 'Project' : 'Audit the projects';
            assert.equal(f.part('w-1', 'live-title').textContent, after);
            assert.equal(shownName(f.card('w-1')), expected, 'narration changes both title and capsule immediately');
            f.frame({ role: 'system', system_type: 'task_summary', task_id: 'w-1', status: 'completed',
                outcome_axes: { lifecycle: { status: 'completed' } }, content: 'Finished.', ts: '2026-10-10T12:00:02Z' });
            f.state({ ...binding, active_chat_activities: [] });
            await settle();
            assert.equal(shownName(f.card('w-1')), expected, 'settlement and a later census do not leave a stale label');
            assert.equal(reference(f.card('w-1')).getAttribute('aria-label'), 'Open project Audit the projects');
        } finally { f.close(); }
    }
});

test('a project_started row binds its work\'s card at the request\'s place instead of drawing an entry', async () => {
    const history = [
        { role: 'user', text: 'make the audit a project', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-3', project_id: 'p-3',
            project_name: 'Audit room', task_name: 'Audit the projects', text: 'Audit room › Audit the projects · Started',
            ts: '2026-10-10T12:00:00Z', history_id: 'h-2' },
    ];
    const f = fixture({ history });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        const node = f.card('w-3');
        assert.ok(node, 'the work has its card');
        assert.equal(node.dataset.portal, '1');
        assert.equal(f.part('w-3', 'live-title').textContent, 'Audit the projects', 'named by the row\'s work name');
        assert.equal(messages(f).filter((child) => child.dataset?.systemType === 'project_started').length, 0,
            'the row is data: no second entry');
    } finally { f.close(); }
});

test('a portal says started only from a worker\'s census row; a queued row\'s time is its queue entry, never a start', async () => {
    // The census dates a waiting row with its queue entry (gateway/state.py) and a managed task a worker holds with its
    // start; without narration the portal's clock reads that start, else its own first row as `since`.
    const history = [{ role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-6', project_id: 'p-6',
        project_name: 'Audit room', task_name: 'Audit the projects', text: 'Audit room › Audit the projects · Started',
        ts: '2026-10-10T12:00:00Z', history_id: 'h-6' }];
    const f = fixture({ history });
    const at = (ms) => formatMsgTime(new Date(ms).toISOString()).short;
    const queuedAt = Date.parse('2026-10-10T12:30:00Z'), startedAt = Date.parse('2026-10-10T12:42:00Z');
    const queued = room({ activity_id: 'w-6', phase: 'queued', started_at: queuedAt / 1000 });
    const census = (row) => f.state({ task_bindings: { 'w-6': { project_id: 'p-6', chat_id: 7 } }, active_chat_activities: [row] });
    const meta = () => f.part('w-6', 'live-meta').innerHTML;
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        census(queued);
        await settle();
        assert.equal(f.card('w-6').dataset.portal, '1');
        assert.ok(meta().includes(`since ${at(Number(f.card('w-6').dataset.ts))}`), meta());
        assert.doesNotMatch(meta(), /started/, 'a queue entry is never called a start');
        assert.ok(!meta().includes(at(queuedAt)), 'nor shown as one');
        census({ ...queued, phase: 'working', carrier: 'worker', started_at: startedAt / 1000 });
        await settle();
        assert.ok(meta().includes(`started ${at(startedAt)}`), meta());
        census(queued);
        await settle();
        assert.doesNotMatch(meta(), /started/, 'queued again, it claims no start of its own');
    } finally { f.close(); }
});

test('the author\'s final settles the portal from its typed outcome; without one, the durable detail decides', async () => {
    const f = fixture({ details: { 'w-5': { task_id: 'w-5', status: 'failed', outcome_axes: { lifecycle: { status: 'failed' } } } } });
    try {
        for (const id of ['w-4', 'w-5']) f.narrate(id, 'Working on it.');
        f.state({ task_bindings: { 'w-4': { project_id: 'p-1' }, 'w-5': { project_id: 'p-1' } },
            active_chat_activities: [room({ activity_id: 'w-4' }), room({ activity_id: 'w-5' })] });
        await settle();
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-4', project_id: 'p-1',
            project_name: 'Audit', content: 'All seven projects run again.', completion_answer: 'All seven projects run again.',
            outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } }, status: 'completed',
            ts: '2026-10-10T13:00:00Z' });
        await settle();
        assert.equal(f.part('w-4', 'live-phase').textContent, 'Done', 'the typed outcome speaks');
        f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-5', project_id: 'p-1',
            project_name: 'Audit', content: 'Stopped early.', status: 'completed', ts: '2026-10-10T13:01:00Z' });
        await settle();
        assert.ok(f.reads.includes('w-5'), 'the bare lifecycle word never decides: the durable detail is read');
    } finally { f.close(); }
});

test('the completion row carries the root\'s closing sentence to its portal; without one the old line goes', async () => {
    const f = fixture();
    try {
        for (const id of ['w-6', 'w-7']) f.narrate(id, 'Copying the export presets into the v3 store.');
        f.state({ task_bindings: { 'w-6': { project_id: 'p-1', chat_id: 7 }, 'w-7': { project_id: 'p-1', chat_id: 7 } },
            active_chat_activities: [room({ activity_id: 'w-6' }), room({ activity_id: 'w-7' })] });
        await settle();
        const done = { role: 'system', system_type: 'project_completion_summary', project_id: 'p-1', project_name: 'Audit',
            outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } }, status: 'completed' };
        f.frame({ ...done, task_id: 'w-6', content: 'Audit › Export · Done', ts: '2026-10-10T13:00:00Z',
            wake_summary: 'The export settings moved to v3; nothing needed you.' });
        f.frame({ ...done, task_id: 'w-7', content: 'Audit › Export · Done', ts: '2026-10-10T13:00:01Z' });
        await settle();
        assert.equal(f.part('w-6', 'live-phase').textContent, 'Done');
        assert.equal(f.part('w-6', 'live-activity').textContent, 'The export settings moved to v3; nothing needed you.',
            'the row\'s own closing sentence replaces the census line');
        assert.equal(f.part('w-7', 'live-activity').textContent, '', 'no recorded sentence: nothing, never the old census line');
        assert.ok(!f.reads.includes('w-6'), 'the row carries the sentence: no record read');
    } finally { f.close(); }
});

// The start row names the work as it was then. What it is called since, a live `task_named` says once; after a reload only
// the completion row's own `task_name` does. The portal is headed alike both ways, and its closing words are said once.
for (const reloaded of [false, true]) for (const [words, named, head, beside] of [
    [{ task_name: 'Проверка завершена.', wake_summary: 'Проверка завершена.', named_by_summary: true }, 'Проверка завершена.',
        'Проверка завершена.', ''],
    [{ task_name: `${'a'.repeat(79)}…`, wake_summary: `${'a'.repeat(90)}.`, named_by_summary: true }, `${'a'.repeat(90)}.`,
        `${'a'.repeat(90)}.`, ''],
    [{ task_name: 'Проверил оба формата, в т.', wake_summary: 'Проверил оба формата, в т.', named_by_summary: true,
        wake_line: 'Проверил оба формата, в т. ч. таблицы.' }, 'Проверил оба формата, в т.', 'Проверил оба формата, в т. ч. таблицы.', ''],
    [{ task_name: 'Weekly report', wake_summary: 'Проверил оба формата, в т.', wake_line: 'Проверил оба формата, в т. ч. таблицы.' },
        'Weekly report', 'Weekly report', 'Проверил оба формата, в т. ч. таблицы.'],
]) test(`a portal's completion row names it and its words are said once (${reloaded ? 'after a reload' : 'live'}: ${head.slice(0, 24)})`, async () => {
    const row = (system_type, ts, extra) => ({ role: 'system', system_type, chat_id: 1, task_id: 'w-8', project_id: 'p-1',
        project_name: 'Audit', ts, history_id: `h-${ts}`, ...extra });
    const started = row('project_started', '2026-10-10T12:00:00Z', { task_name: 'Таблицы', text: 'Audit › Таблицы · Started' });
    const completed = row('project_completion_summary', '2026-10-10T13:00:00Z', { ...words, text: 'Audit › Export · Done', status: 'completed',
        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } } });
    const f = fixture({ history: reloaded ? [started, completed] : [] });
    try {
        if (reloaded) await f.instance.refreshHistory({ revision: 1 });
        else {
            f.frame({ ...started, content: started.text });
            assert.equal(f.part('w-8', 'live-title').textContent, 'Таблицы', 'as the work was named at its start');
            f.emit('task_named', { task_id: 'w-8', suggested_name: named });
            f.frame({ ...completed, content: completed.text });
        }
        await settle();
        assert.equal(f.card('w-8').dataset.portal, '1');
        assert.equal(f.part('w-8', 'live-phase').textContent, 'Done');
        assert.deepEqual([f.part('w-8', 'live-title').textContent, f.part('w-8', 'live-activity').textContent], [head, beside]);
        assert.equal(shownName(f.card('w-8')), 'Audit', 'its Project reference follows the head');
        assert.ok(!f.reads.includes('w-8'), 'the row says it: no record read');
    } finally { f.close(); }
});

test('Main only: a Project room\'s portals bind nothing and read nothing', () => {
    const records = new Map([['w-1', { groupId: 'w-1', root: { dataset: {}, isConnected: true } }]]);
    const calls = [];
    const portals = createWorkPortals({ isMain: false, feed: null, records, onDomWrite: (write) => (calls.push('write'), write()),
        card: new Proxy({}, { get: (_target, name) => () => calls.push(name) }) });
    assert.equal(portals.bind(records.get('w-1'), { id: 'p-1' }), false);
    portals.sync({ task_bindings: { 'w-1': { project_id: 'p-1' } }, active_chat_activities: [room()] });
    assert.equal(portals.bindRow({ task_id: 'w-1', project_id: 'p-1' }), false);
    assert.deepEqual(calls, [], 'the room shows the full card');
    assert.equal(records.get('w-1').root.dataset.portal, undefined);
});

// #5096: whether the first frame beats paging or not, the admitted successor still takes its worker's start.
for (const order of ['frame first', 'empty census first', 'worker census first']) test(`a room's successor takes its worker's start after paging (${order})`, () => {
    const at40 = Date.parse('2026-10-10T12:00:40Z') / 1000;
    const first = { groupId: 'w-1', isSubagent: false, finished: true, root: { dataset: {}, isConnected: true } };
    const next = { groupId: 'w-1-c1', isSubagent: false, finished: false,
        root: { dataset: { ts: String(Date.parse('2026-10-10T12:00:50Z')) }, isConnected: true } };
    const records = new Map([[first.groupId, first]]);
    const starts = [];
    const observe = (record) => {
        const started = portals.observedRoomAttempt(record)?.started;
        if (started) starts.push(started);
    };
    const portals = createWorkPortals({ isMain: false, chatId: 7, feed: null, records, onDomWrite: (write) => write(),
        predecessorOf: id => id === next.groupId ? first.groupId : undefined,
        card: { get: (id) => assert.fail(`census minted unexpected card ${id}`), show: observe } });
    const census = (...rows) => portals.sync({ supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: rows });
    const worker = (activity_id) => room({ activity_id, carrier: 'worker', started_at: at40 });
    if (order === 'frame first') records.set(next.groupId, next);
    portals.follow('w-1-c1', first);
    assert.deepEqual(starts, [], 'no start known yet');
    records.delete('w-1');  // the earlier episode's page left
    if (order !== 'frame first') {
        census();  // neither episode's card is loaded
        if (order === 'worker census first') census(worker(next.groupId));
        assert.equal(records.size, 0, 'paging does not remount either card');
        records.set(next.groupId, next);  // the late first frame draws the successor
    }
    census(room({ activity_id: next.groupId, carrier: 'queue', started_at: at40 - 30 }), worker('unrelated'));
    assert.deepEqual(starts, [], 'a queued row\'s time is not its start');
    if (order === 'worker census first') observe(next);
    else census(worker(next.groupId));
    assert.deepEqual(starts, ['2026-10-10T12:00:40.000000Z'], 'use only the addressed worker start');
    assert.deepEqual(portals.observedRoomAttempt(next), { attempt: 1, started: starts[0] },
        'reading does not consume the observed start or separate it from its attempt');
});

// A Continue made in the Project room (owner QB = A, 16.10 Q1 = A): Main sees none of the successor's frames, so the
// predecessor's admitted link (its durable detail) and the successor's census row are what its ONE card follows.
const bindings = { 'w-1': { project_id: 'p-1', chat_id: 7 } };
// A task detail's end as the host records it (terminal_time.py): the executor observed it.
const endedAt = (occurred_at, started_at) => ({ v: 1, occurred_at, source: 'executor_terminal', attempt: { started_at } });
const failedDetail = (extra = {}) => ({ task_id: 'w-1', status: 'failed', reason_code: 'model_provider_failed',
    terminal_time: endedAt('2026-10-10T12:20:00Z', '2026-10-10T12:00:00Z'), ...extra });
const continuedBy = (state = 'admitted') => ({
    continued_by: { state, successor_task_id: 'w-1-c1', action_nonce: 'n-1', binding: { project_id: 'p-1', chat_id: 7 } },
    continuation_offer: state === 'bound'
        ? { eligible: false, refusal: 'continuation_unconfirmed', state, successor_task_id: 'w-1-c1', action_nonce: 'n-1' }
        : { eligible: false, refusal: 'already_continued', state, successor_task_id: 'w-1-c1' } });
const successorRow = (extra = {}) => room({ activity_id: 'w-1-c1', project_id: 'p-1', project_name: 'Audit',
    started_at: Date.parse('2026-10-10T12:30:00Z') / 1000, last_line: 'Continuing the audit.', tool_calls: 3,
    cancelable: true, ...extra });

async function runningPortal(f) {
    f.narrate('w-1', 'Reading the logs before the audit.');
    f.emit('task_named', { task_id: 'w-1', suggested_name: 'Audit the projects' });
    f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }],
        active_chat_activities: [room({ project_id: 'p-1', project_name: 'Audit' })] });
    await settle();
    assert.equal(f.card('w-1').dataset.portal, '1');
    return f.card('w-1');
}

function assertFollowed(f, node) {
    const next = f.card('w-1-c1');
    assert.ok(next, 'the successor has the work\'s card in Main');
    assert.equal(node.hidden, true, 'the ended episode folds into it: never a second card');
    assert.equal(next.hidden, false);
    const feed = f.messages.children;
    assert.equal(feed.indexOf(next), feed.indexOf(node) + 1, 'it stands where the work began');
    assert.equal(feed.filter((child) => child.classList.contains('chat-live-card') && !child.hidden).length, 1,
        'one visible card for the work');
    assert.equal(next.dataset.portal, '1');
    assert.equal(reference(next).getAttribute('aria-label'), 'Open project Audit', 'the Project reference leads its action row');
    assert.equal(f.part('w-1-c1', 'live-title').textContent, 'Audit the projects', 'the work keeps its first name');
    assert.equal(f.part('w-1-c1', 'live-phase').textContent, 'Working', 'the current episode owns the chip');
    assert.equal(f.part('w-1-c1', 'live-activity').textContent, 'Continuing the audit.');
    assert.match(f.part('w-1-c1', 'live-meta').innerHTML, /3 tool calls/);
    assert.deepEqual(controls(f, 'w-1-c1'), ['Stop…'], 'its own controls: Stop… while the room runs it');
    const episodes = f.part('w-1-c1', 'live-episodes');
    assert.equal(episodes.hidden, false);
    assert.match(episodes.innerHTML, /Episode 1<\/span> · <span class="chat-live-episode-name">Audit the projects<\/span> · <span class="chat-live-episode-span">[^<]+<\/span> · <span class="chat-live-episode-outcome" data-tone="neutral">Stopped<\/span>/,
        'the ended episode is one meta line on the same card');
    assert.match(episodes.innerHTML, /data-episode="2" data-current="1"/);
}

// The capsule's words follow the card's title through the title's naming owner (task_episodes.js `renamed`), with no
// watch of its own on the title (DEVELOPMENT "UI resources carry a disposer") and no census in between.
test('the title\'s naming owner names the Project reference again: a rename and a Continue\'s first name (owner 26.10, B)', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        f.narrate('w-1', 'Reading the logs before the audit.');
        f.emit('task_named', { task_id: 'w-1', suggested_name: 'Audit the projects' });
        f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit the projects' }],
            active_chat_activities: [room({ project_id: 'p-1', project_name: 'Audit the projects' })] });
        await settle();
        assert.equal(shownName(f.card('w-1')), 'Project');
        f.emit('task_named', { task_id: 'w-1', suggested_name: 'Audit, second pass' });
        assert.equal(f.part('w-1', 'live-title').textContent, 'Audit, second pass');
        assert.equal(shownName(f.card('w-1')), 'Audit the projects', 'renamed apart: the capsule names its Project at once');
        f.emit('task_named', { task_id: 'w-1', suggested_name: 'Audit the projects' });
        assert.equal(shownName(f.card('w-1')), 'Project');
        // Continued in its room: the successor's card is minted, then the chain gives it the work's first name.
        details['w-1'] = failedDetail(continuedBy());
        f.state({ task_bindings: bindings, active_chat_activities: [] });
        await settle();
        f.state({ task_bindings: bindings, active_chat_activities: [successorRow({ project_name: 'Audit the projects' })] });
        await settle();
        const next = f.card('w-1-c1');
        assert.equal(f.part('w-1-c1', 'live-title').textContent, 'Audit the projects', 'the work keeps its first name');
        assert.equal(shownName(next), 'Project', 'in the same census that minted it');
        assert.equal(reference(next).getAttribute('aria-label'), 'Open project Audit the projects');
    } finally { f.close(); }
});

test('a Continue made in the room: the successor\'s census row takes the work\'s card in Main, live; no row, no change', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        const node = await runningPortal(f);
        // Interrupted and continued in its room: Main reads the link, but the successor's row is not here yet.
        details['w-1'] = failedDetail(continuedBy());
        f.state({ task_bindings: bindings, active_chat_activities: [] });
        await settle();
        assert.ok(!f.card('w-1-c1'), 'without the successor\'s own facts Main mints nothing');
        assert.equal(node.hidden, false, 'and the card stays as it was');
        assert.equal(f.part('w-1', 'live-phase').textContent, 'Stopped');
        // The census that lists it arrives while Main is open.
        f.state({ task_bindings: bindings, active_chat_activities: [successorRow()] });
        await settle();
        assertFollowed(f, node);
    } finally { f.close(); }
});

test('continued later in the room: a new root in its Project makes the settled portal read its own record once', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        const node = await runningPortal(f);
        details['w-1'] = failedDetail({ continuation_offer: { eligible: true, cause: 'model_provider_failed' } });
        f.state({ task_bindings: bindings, active_chat_activities: [] });
        await settle();
        assert.deepEqual(controls(f, 'w-1'), ['Continue'], 'the interrupted work offers Continue');
        const reads = () => f.reads.filter((id) => id === 'w-1').length;
        const read = reads();
        // Another work starts in the same room: the portal's record names no successor, so nothing changes.
        const other = room({ activity_id: 'w-9', project_id: 'p-1', project_name: 'Audit' });
        f.state({ task_bindings: bindings, active_chat_activities: [other] });
        await settle();
        assert.equal(reads(), read + 1, 'a new root in its Project: the settled portal reads its own record');
        assert.ok(!f.card('w-9'), 'a root its record does not name is not its Continue');
        assert.equal(node.hidden, false);
        f.state({ task_bindings: bindings, active_chat_activities: [other] });
        await settle();
        assert.equal(reads(), read + 1, 'once per root, never a poll');
        // The owner (or the mind) presses Continue in the room: the record now names its admitted successor.
        details['w-1'] = failedDetail(continuedBy());
        f.state({ task_bindings: bindings, active_chat_activities: [other, successorRow()] });
        await settle();
        assertFollowed(f, node);
    } finally { f.close(); }
});

test('a queued successor whose start the census does not know still stands at the work\'s place', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        const node = await runningPortal(f);
        details['w-1'] = failedDetail(continuedBy());
        f.state({ task_bindings: bindings, active_chat_activities: [successorRow({ started_at: 0 })] });
        await settle();
        assertFollowed(f, node);
    } finally { f.close(); }
});

test('after a Main reload the start row binds the work and its record names the successor: the same one card', async () => {
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: '2026-10-10T12:00:00Z',
            history_id: 'h-2' },
    ];
    const f = fixture({ history, details: { 'w-1': failedDetail(continuedBy()) } });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [successorRow()] });
        await settle();
        assertFollowed(f, f.card('w-1'));
        assert.equal(f.messages.children.filter((child) => child.dataset?.systemType === 'project_started').length, 0);
    } finally { f.close(); }
});

test('after a Main reload the followed card keeps the request\'s place inside one millisecond or one recorded time', async () => {
    for (const [label, times] of [['tails', ['.123400', '.123800', '.123900']], ['one time', ['.123', '.123', '.123']]]) {
        const at = (tail) => `2026-10-10T12:00:00${tail}Z`;
        const history = [
            { role: 'user', text: 'audit the projects in their own room', ts: at(times[0]), chat_id: 1, source: 'web',
                history_id: 'h-1', row_address: 'row:1@h#1', history_position: { source: 'chat', offset: 10 } },
            { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
                task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: at(times[1]),
                history_id: 'h-2', history_position: { source: 'chat', offset: 11 } },
            { role: 'assistant', text: 'Moved it into its own room.', ts: at(times[2]), chat_id: 1, history_id: 'h-3',
                row_address: 'row:1@h#3', history_position: { source: 'chat', offset: 12 } },
        ];
        const f = fixture({ history, details: { 'w-1': failedDetail(continuedBy()) } });
        try {
            await f.instance.refreshHistory({ revision: 1 });
            await settle();
            f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [successorRow()] });
            await settle();
            assertFollowed(f, f.card('w-1'));
            const feed = f.messages.children.filter((row) => !row.hidden && row.dataset?.ts);
            const order = feed.map((row) => row.dataset.taskId || row.dataset.historyId || row.textContent);
            assert.equal(feed.indexOf(f.card('w-1-c1')), 1, `${label}: one link, right after the request, before the reply: ${order}`);
        } finally { f.close(); }
    }
});

test('after a Main reload whose census arrives before the history draws the card, that census still decides it', async () => {
    // The page's state read can land before its history replay mounts the start row's card; the next census is a
    // poll away, so the card drawn later meets the census already read (both directions: before and after the replay).
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: '2026-10-10T12:00:00Z',
            history_id: 'h-2' },
    ];
    // The census is applied at once; the instance also reads its history by itself after its hydration window (a timer).
    // On a host with a coarse timer (a Windows runner) that read landed inside `settle()`, before the check below and
    // the test's own read. The gate holds every history read until the test opens it.
    let open;
    const historyGate = new Promise((resolve) => { open = resolve; });
    const f = fixture({ history, historyGate, details: { 'w-1': failedDetail(continuedBy()) } });
    try {
        f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [successorRow()] });
        await settle();
        assert.ok(!f.card('w-1'), 'no card before the history is read');
        const read = f.instance.refreshHistory({ revision: 1 });
        open();
        await read;
        await settle();
        assertFollowed(f, f.card('w-1'));
    } finally { open(); f.close(); }
});

test('a record read the reload started and Main left before its answer changes nothing away; the return reconciles', async () => {
    // Quiet rooms (PR #2951): Main left while the replay's read of the moved work's record is in flight neither draws
    // the answer nor reads again while away; shown again, it takes the state and follows the admitted link.
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: '2026-10-10T12:00:00Z',
            history_id: 'h-2' },
    ];
    let release;
    const hold = { 'w-1': new Promise((resolve) => { release = resolve; }) };
    const f = fixture({ history, hold, details: { 'w-1': failedDetail(continuedBy()) } });
    const census = { task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [successorRow()] };
    try {
        f.state(census);
        await settle();
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        assert.ok(f.reads.includes('w-1'), 'the replayed card reads its record');
        const asked = f.reads.length;
        f.instance.leave();
        delete hold['w-1'];
        release();
        await settle();
        assert.ok(!f.card('w-1-c1'), 'nothing is drawn while Main is away');
        assert.equal(f.card('w-1').hidden, false, 'the old card stays as it was left');
        assert.equal(f.reads.length, asked, 'no new read while away');
        f.instance.stay();
        f.state(census);
        await settle();
        assertFollowed(f, f.card('w-1'));
    } finally { f.close(); }
});

test('a census read before a disconnect never decides a later replay: the card stays unconfirmed until the next census', async () => {
    // A reconnect reads the history again, and its answer can land before the post-open state read (which can also
    // fail): the replay meets only a census read after the outage, so the card the outage parked stays unconfirmed.
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: '2026-10-10T12:00:00Z',
            history_id: 'h-2' },
    ];
    const f = fixture({ history });
    const census = { task_bindings: { 'w-1': { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Audit' }],
        active_chat_activities: [room()] };
    const phase = () => f.part('w-1', 'live-phase').dataset.phase;
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        f.state(census);
        await settle();
        assert.equal(phase(), 'working', 'the census before the outage shows the work running');
        f.emit('close');
        await settle();
        assert.equal(phase(), 'unknown', 'the outage parks the card as unconfirmed');
        await f.instance.refreshHistory({ revision: 2 });
        await settle();
        assert.equal(phase(), 'unknown', 'the replay after the outage does not bring the old census back');
        f.state(census);
        await settle();
        assert.equal(phase(), 'working', 'the census read after the outage decides');
    } finally { f.close(); }
});

test('a card first bound after a disconnect takes nothing from the census read before it', async () => {
    // The census before the outage lists a work Main holds no card for; the replay after the reconnect draws its start
    // row. Until a census read after the outage, the new card shows neither that room's line nor its Stop.
    const history = [];
    const started = { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-2', project_id: 'p-1',
        project_name: 'Audit', task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started',
        ts: '2026-10-10T12:00:00Z', history_id: 'h-2' };
    const f = fixture({ history });
    const census = { task_bindings: { 'w-2': { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Audit' }],
        active_chat_activities: [room({ activity_id: 'w-2', last_line: 'Checking the third project.', cancelable: true })] };
    try {
        f.state(census);
        await settle();
        assert.ok(!f.card('w-2'), 'no card before its start row is read');
        f.emit('close');
        await settle();
        history.push(started);
        await f.instance.refreshHistory({ revision: 2 });
        await settle();
        assert.equal(f.card('w-2')?.dataset.portal, '1', 'the replay binds the work\'s card');
        assert.notEqual(f.part('w-2', 'live-activity').textContent, 'Checking the third project.',
            'the room\'s line from before the outage is not drawn');
        assert.ok(!controls(f, 'w-2').includes('Stop…'), 'no Stop from the census read before the outage');
        f.state(census);
        await settle();
        assert.equal(f.part('w-2', 'live-activity').textContent, 'Checking the third project.', 'the next census decides');
        assert.ok(controls(f, 'w-2').includes('Stop…'));
    } finally { f.close(); }
});

test('a complete census read before a disconnect proves no work gone after it', async () => {
    // A work started during the outage is absent from the complete census read before it. A replay after the close
    // binds its card: the old census does not drop its line or send it to the missing-work read.
    const history = [{ role: 'user', text: 'audit the projects', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
        history_id: 'h-1', row_address: 'row:1@h#1' }];
    const f = fixture({ history });
    const reads = () => f.reads.filter((id) => id === 'w-2').length;
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        f.state({ active_chat_activities: [] });  // complete, and w-2 has not started yet
        await settle();
        f.emit('close');
        await settle();
        f.narrate('w-2', 'Started during the outage.');
        await settle();
        const before = reads();
        history.push({ role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-2', project_id: 'p-1',
            project_name: 'Audit', task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started',
            ts: '2026-10-10T12:00:00Z', history_id: 'h-2' });
        await f.instance.refreshHistory({ revision: 2 });
        await settle();
        assert.equal(f.card('w-2')?.dataset.portal, '1', 'the replay binds the work\'s card');
        assert.equal(reads(), before, 'no missing-work read: the old census proves no absence');
    } finally { f.close(); }
});

test('a history replay retries no failed successor read; the next census does', async () => {
    // A followed successor whose record read failed is read again at the next census (sync), never by a history read,
    // whose answer may land while Main is away.
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: '2026-10-10T12:00:00Z',
            history_id: 'h-2' },
    ];
    const f = fixture({ history, fail: { 'w-1-c1': true },
        details: { 'w-1': failedDetail({ ...continuedBy(), wake_summary: 'The first attempt stopped here.' }) } });
    const census = { task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [] };
    const successorReads = () => f.reads.filter((id) => id === 'w-1-c1').length;
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        f.state(census);
        await settle();
        assert.equal(successorReads(), 1, 'the admitted successor\'s record is read once, and that read fails');
        await f.instance.refreshHistory({ revision: 2 });
        await settle();
        assert.equal(successorReads(), 1, 'a history read does not read it again');
        f.state(census);
        await settle();
        assert.equal(successorReads(), 2, 'the next census does');
    } finally { f.close(); }
});

test('a bound claim stays pending: Retry Continue on the work\'s own card, nothing folds until the host admits it', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        const node = await runningPortal(f);
        details['w-1'] = failedDetail(continuedBy('bound'));
        for (let pass = 0; pass < 2; pass += 1) {
            f.state({ task_bindings: bindings, active_chat_activities: [successorRow()] });
            await settle();
        }
        assert.ok(!f.card('w-1-c1'), 'a bound claim mints no successor card');
        assert.equal(node.hidden, false, 'nor hides or replaces the work\'s card');
        assert.deepEqual(controls(f, 'w-1'), ['Retry Continue'], 'the claim shows as pending');
        details['w-1'] = failedDetail(continuedBy());
        f.state({ task_bindings: bindings, active_chat_activities: [successorRow()] });
        await settle();
        assertFollowed(f, node);
    } finally { f.close(); }
});

test('an admitted successor paused in the room carries Resume as its one primary, from its work\'s own control', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        const node = await runningPortal(f);
        details['w-1'] = failedDetail(continuedBy());
        const paused = successorRow({ phase: 'budget_paused', pause_cause: 'owner', can_resume: true, last_line: '' });
        // The work runs in its Project room (chat 7): the portal's card in Main still reads that work's controls.
        const pressed = '2026-09-15T10:00:00Z';
        const pausedWork = (controls) => projection(7, [work(paused, { activity: 'paused', because: [{ code: 'paused_by_owner',
            text: 'You paused it', since: pressed, by: { actor: 'owner', text: '', at: pressed } }], controls })],
        serverRoom('paused'));
        f.state({ task_bindings: bindings, active_chat_activities: [paused],
            ...pausedWork([{ action: 'stop', target: 'w-1-c1' }]) });
        await settle();
        assert.equal(node.hidden, true);
        assert.deepEqual(controls(f, 'w-1-c1'), ['Stop…'], 'a paused phase alone offers no Resume');
        f.state({ task_bindings: bindings, active_chat_activities: [paused],
            ...pausedWork([{ action: 'resume', target: 'w-1-c1' }, { action: 'stop', target: 'w-1-c1' }]) });
        await settle();
        assert.deepEqual(controls(f, 'w-1-c1'), ['Resume', 'Stop…'], 'paused: Resume beside Stop…');
        assert.deepEqual([f.part('w-1-c1', 'live-phase').textContent, f.part('w-1-c1', 'live-phase-secondary').textContent],
            ['Paused', `You paused it · ${clock(pressed)}`], 'the portal says the work\'s word, its line beside it');
        const primary = f.card('w-1-c1').querySelector('.chat-live-actions').children.filter((b) => b.classList.contains('btn-primary'));
        assert.deepEqual(primary.map((b) => b.textContent), ['Resume']);
        // Released in the room: the next body says working, and the card's controls follow its work.
        const working = successorRow();
        f.state({ task_bindings: bindings, active_chat_activities: [working], ...projection(7, [work(working, {
            controls: [{ action: 'wrap_up', target: 'w-1-c1' }, { action: 'stop', target: 'w-1-c1' }] })],
        serverRoom('working')) });
        await settle();
        assert.deepEqual(controls(f, 'w-1-c1'), ['Stop…']);
        assert.equal(f.part('w-1-c1', 'live-activity').textContent, 'Continuing the audit.');
    } finally { f.close(); }
});

// A work's own card where its frames land (owner QB = A on every surface): the Project room, or Main for a work that
// never moved. A Continue pressed there, or made anywhere else, folds the ended episode into the successor's card, live
// and not only after a reload. `here` builds census rows of that chat.
async function failedInRoom(f, details, here = room) {
    f.narrate('w-1', 'Reading the logs before the audit.', 0);
    f.emit('task_named', { task_id: 'w-1', suggested_name: 'Audit the projects' });
    f.state({ active_chat_activities: [here({ cancelable: true })] });
    await settle();
    details['w-1'] = failedDetail({ continuation_offer: { eligible: true, cause: 'model_provider_failed' } });
    f.frame({ role: 'system', system_type: 'task_summary', task_id: 'w-1', status: 'failed', reason_code: 'model_provider_failed',
        outcome_axes: { lifecycle: { status: 'failed' } }, content: 'The model provider failed.', ts: '2026-10-10T12:00:20Z' });
    f.state({ active_chat_activities: [] });
    await settle();
    assert.equal(f.part('w-1', 'live-phase').textContent, 'Stopped');
    assert.ok(controls(f, 'w-1').includes('Continue'), 'the interrupted work offers Continue on its own card');
    return f.card('w-1');
}

// The real Continue control answers from the fixture's POST /continue; its toast gets a body and its dismiss timer
// may not hold the run.
function quietToasts() {
    document.body ||= new ElementStub('body', document);
    const real = globalThis.setTimeout;
    globalThis.setTimeout = (fn, ms, ...args) => { const timer = real(fn, ms, ...args); if (ms >= 1000) timer?.unref?.(); return timer; };
    return () => { globalThis.setTimeout = real; };
}

// An ordinary message of the owner's between the ended episode and the Continue (the summary is at :20, the successor at :40).
const meanwhile = (f) => f.frame({ role: 'user', content: 'Meanwhile: check the release notes', source: 'web',
    client_message_id: 'cm-meanwhile', ts: '2026-10-10T12:00:30Z' });
const meanwhileRow = (f) => f.messages.children.find((row) => row.dataset?.clientMessageId === 'cm-meanwhile');

const pressContinue = (f, id) => f.card(id).querySelector('[data-continue-task]').onclick({ stopPropagation() {} });
const successorFrame = (f) => f.narrate('w-1-c1', 'Continuing the audit.', 40, { cancelable: true });

// Where the work's one card stands: in Main at the request, where the work began; in a room where its
// current episode began, below every row said meanwhile, and never above a row of its own episode's time.
function assertPlace(f, next, node, chatId, startedAt) {
    const feed = f.messages.children;
    if (chatId === 1) {  // only folded episodes of the same work lie between
        const between = feed.slice(feed.indexOf(node) + 1, feed.indexOf(next));
        return assert.ok(feed.indexOf(next) > feed.indexOf(node) && between.every((row) => row.hidden), 'Main: it stands where the work began');
    }
    assert.equal(next.dataset.ts, String(Date.parse(startedAt)), 'room: it stands where its current episode began');
    const at = feed.indexOf(next);
    assert.ok(feed.every((row, index) => !row.dataset?.ts || (index < at) === (Number(row.dataset.ts) < Number(next.dataset.ts))
        || row === next), 'room: everything said before its episode began stays above it, nothing after it climbs over');
    assert.ok(feed.indexOf(node) < at, 'room: the ended episode keeps its own place above, folded');
}

function assertRoomFollowed(f, node, chatId = 7, startedAt = '2026-10-10T12:00:40Z') {
    const next = f.card('w-1-c1');
    assert.ok(next, 'the successor\'s card is in the room');
    assert.equal(node.hidden, true, 'the ended episode folds into it: never a second card');
    assert.equal(next.hidden, false);
    assertPlace(f, next, node, chatId, startedAt);
    assert.equal(f.part('w-1-c1', 'live-title').textContent, 'Audit the projects', 'the work keeps its first name');
    assert.equal(f.part('w-1-c1', 'live-phase').textContent, 'Working', 'the current episode owns the chip');
    assert.equal(f.part('w-1-c1', 'live-activity').textContent, 'Continuing the audit.', 'and its own latest line');
    assert.ok(controls(f, 'w-1-c1').includes('Stop…'), 'and its controls');
    assert.ok(!controls(f, 'w-1-c1').includes('Continued'));
    const episodes = f.part('w-1-c1', 'live-episodes');
    assert.equal(episodes.hidden, false);
    assert.match(episodes.innerHTML, /Episode 1<\/span> · <span class="chat-live-episode-name">Audit the projects<\/span> · <span class="chat-live-episode-span">[^<]+<\/span> · <span class="chat-live-episode-outcome" data-tone="neutral">Stopped<\/span>/,
        'the ended episode is one meta line on the same card');
    assert.match(episodes.innerHTML, /data-episode="2" data-current="1"/);
}

const chats = [[7, room], [1, (extra = {}) => room({ chat_id: 1, ...extra })]];  // the room; Main's own work

test('a Continue pressed on the work\'s own card is the same card there, live, whether the successor speaks before or after the answer', async () => {
    for (const [chatId, here] of chats) for (const successorFirst of [false, true]) {
        const details = {};
        const f = fixture({ details, chatId, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
        const restore = quietToasts();
        try {
            const node = await failedInRoom(f, details, here);
            meanwhile(f);
            details['w-1'] = failedDetail(continuedBy());  // the record the host has written once the press is admitted
            const pressed = pressContinue(f, 'w-1');
            if (successorFirst) successorFrame(f);
            await pressed;
            await settle();
            if (!successorFirst) {
                assert.ok(!f.card('w-1-c1'), 'no successor card before the successor speaks');
                assert.equal(node.hidden, false, 'nothing folds before the successor has a card');
                successorFrame(f);
            }
            await settle();
            assertRoomFollowed(f, node, chatId);
            assert.ok(meanwhileRow(f), 'the owner\'s message stands in the feed');
            assert.ok(f.messages.children.indexOf(f.card('w-1-c1')) < f.messages.children.indexOf(meanwhileRow(f)) === (chatId === 1),
                'the owner\'s words said meanwhile stay where they were said, the card above them only in Main');
        } finally { restore(); f.close(); }
    }
});

test('a second Continue moves the room\'s one card to its newest episode; Main keeps it at the request', async () => {
    for (const [chatId, here] of chats) {
        const details = {};
        const continues = { 'w-1': { ok: true, successor_task_id: 'w-1-c1' }, 'w-1-c1': { ok: true, successor_task_id: 'w-1-c2' } };
        const f = fixture({ details, chatId, continues });
        const restore = quietToasts();
        try {
            const node = await failedInRoom(f, details, here);
            meanwhile(f);
            details['w-1'] = failedDetail(continuedBy());
            await pressContinue(f, 'w-1');
            successorFrame(f);
            await settle();
            assertRoomFollowed(f, node, chatId);
            const second = f.card('w-1-c1');
            // The second episode ends too; the owner speaks again, then presses Continue on the same card.
            details['w-1-c1'] = failedDetail({ task_id: 'w-1-c1', continuation_offer: { eligible: true, cause: 'model_provider_failed' },
                terminal_time: endedAt('2026-10-10T12:00:45Z', '2026-10-10T12:00:40Z') });
            f.frame({ role: 'system', system_type: 'task_summary', task_id: 'w-1-c1', status: 'failed', reason_code: 'model_provider_failed',
                outcome_axes: { lifecycle: { status: 'failed' } }, content: 'The model provider failed.', ts: '2026-10-10T12:00:45Z' });
            f.state({ active_chat_activities: [] });
            await settle();
            assert.ok(controls(f, 'w-1-c1').includes('Continue'), 'the current episode offers Continue on the one card');
            f.frame({ role: 'user', content: 'And the changelog too', source: 'web', client_message_id: 'cm-again',
                ts: '2026-10-10T12:00:50Z' });
            details['w-1-c1'] = { ...details['w-1-c1'],
                continued_by: { state: 'admitted', successor_task_id: 'w-1-c2', action_nonce: 'n-2' },
                continuation_offer: { eligible: false, refusal: 'already_continued', state: 'admitted', successor_task_id: 'w-1-c2' } };
            await pressContinue(f, 'w-1-c1');
            f.narrate('w-1-c2', 'Continuing the audit once more.', 55, { cancelable: true });
            await settle();
            const third = f.card('w-1-c2');
            assert.ok(third, 'the newest episode has the work\'s card');
            assert.deepEqual([node.hidden, second.hidden, third.hidden], [true, true, false], 'one visible card for the work');
            assert.equal(f.messages.children.filter((row) => row.classList?.contains('chat-live-card') && !row.hidden).length, 1);
            assertPlace(f, third, node, chatId, '2026-10-10T12:00:55Z');
            const again = f.messages.children.find((row) => row.dataset?.clientMessageId === 'cm-again');
            assert.ok(again && (f.messages.children.indexOf(third) < f.messages.children.indexOf(again)) === (chatId === 1),
                'the owner\'s words before the newest episode stay above its card in the room');
            assert.equal(f.part('w-1-c2', 'live-title').textContent, 'Audit the projects', 'the work keeps its first name');
            const lines = f.part('w-1-c2', 'live-episodes').innerHTML;
            assert.equal((lines.match(/data-episode="/g) || []).length, 3, 'three episodes, one meta line each');
            assert.match(lines, /data-episode="3" data-current="1"/);
            const history = f.part('w-1-c2', 'live-episode-history');
            assert.deepEqual([...history.children].map(row => row.dataset.episodeTask), ['w-1', 'w-1-c1']);
        } finally { restore(); f.close(); }
    }
});

test('a room\'s card stays below what was said meanwhile when an earlier row of either episode lands late', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
    const restore = quietToasts();
    try {
        const node = await failedInRoom(f, details, room);
        meanwhile(f);
        details['w-1'] = failedDetail(continuedBy());
        await pressContinue(f, 'w-1');
        successorFrame(f);
        await settle();
        assertRoomFollowed(f, node, 7);
        // Its own earlier line arrives after the later one: the card goes to its episode's real start, still below.
        f.narrate('w-1-c1', 'Reopening the audit notes.', 35, { cancelable: true });
        await settle();
        assertRoomFollowed(f, node, 7, '2026-10-10T12:00:35Z');
        // A late line of the ended episode moves only that episode's folded place, never the work's card.
        f.narrate('w-1', 'Reading the logs before the audit.', 5);
        await settle();
        assertRoomFollowed(f, node, 7, '2026-10-10T12:00:35Z');
        assert.equal(f.messages.children.filter((row) => row.classList?.contains('chat-live-card') && !row.hidden).length, 1);
    } finally { restore(); f.close(); }
});

test('a Continue made elsewhere (another chat or tab, the mind): the card\'s chat reads its record when the census lists the new root', async () => {
    for (const [chatId, here] of chats) {
    const details = {};
    const f = fixture({ details, chatId });
    try {
        const node = await failedInRoom(f, details, here);
        const reads = () => f.reads.filter((id) => id === 'w-1').length;
        const read = reads();
        // Another work starts in the room: the settled card's record names no successor, so nothing changes.
        f.narrate('w-9', 'Another audit.', 30);
        f.state({ active_chat_activities: [here({ activity_id: 'w-9' })] });
        await settle();
        assert.equal(reads(), read + 1, 'a new root in this chat: the settled card reads its own record');
        assert.equal(node.hidden, false);
        f.state({ active_chat_activities: [here({ activity_id: 'w-9' })] });
        await settle();
        assert.equal(reads(), read + 1, 'once per root, never a poll');
        // Continued elsewhere: the successor speaks in the room before its link is read, and nothing is guessed.
        details['w-1'] = failedDetail(continuedBy());
        successorFrame(f);
        await settle();
        assert.equal(node.hidden, false, 'no census, no read: two cards stay as they are');
        f.state({ active_chat_activities: [here({ activity_id: 'w-9' }), here({ activity_id: 'w-1-c1', cancelable: true,
            carrier: 'worker', started_at: Date.parse('2026-10-10T12:00:40Z') / 1000 })] });
        await settle();
        assertRoomFollowed(f, node, chatId);
        assert.equal(f.card('w-9').hidden, false, 'the unrelated work keeps its own card');
    } finally { f.close(); }
    }
});

// A room's admitted successor whose census row of this room confirms its start before its first line: its card stands at
// that start, above what was said after it, whether the link or the row arrives first. A bound claim or a row not yet
// started mints nothing: no start is guessed.
test('a room\'s admitted successor stands at its census start before its first line, link or row first', async () => {
    const at40 = Date.parse('2026-10-10T12:00:40Z') / 1000;
    for (const rowFirst of [false, true]) {
        const details = {};
        const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
        const restore = quietToasts();
        try {
            const node = await failedInRoom(f, details, room);
            meanwhile(f);
            const running = room({ activity_id: 'w-1-c1', cancelable: true, carrier: 'worker', started_at: at40 });
            if (rowFirst) {
                details['w-1'] = failedDetail(continuedBy('bound'));
                f.state({ active_chat_activities: [running] });
                await settle();
                assert.ok(!f.card('w-1-c1') && !node.hidden, 'a census row alone names no link: nothing is minted');
            }
            details['w-1'] = failedDetail(continuedBy());
            await pressContinue(f, 'w-1');
            await settle();
            if (!rowFirst) {
                assert.ok(!f.card('w-1-c1') && !node.hidden, 'no census row, no start: nothing is minted');
                f.state({ active_chat_activities: [running] });
                await settle();
            }
            const next = f.card('w-1-c1');
            assert.ok(next && !next.hidden && node.hidden, `the census start draws the work's one card (${rowFirst ? 'row' : 'link'} first)`);
            assert.equal(next.dataset.ts, String(at40 * 1000));
            f.frame({ role: 'user', content: 'While it runs', source: 'web', client_message_id: 'cm-later', ts: '2026-10-10T12:00:45Z' });
            f.narrate('w-1-c1', 'Continuing the audit.', 50, { cancelable: true });
            await settle();
            assertRoomFollowed(f, node, 7);
            const later = f.messages.children.find((row) => row.dataset?.clientMessageId === 'cm-later');
            assert.ok(f.messages.children.indexOf(f.card('w-1-c1')) < f.messages.children.indexOf(later),
                'what was said after the episode began stays below its card');
        } finally { restore(); f.close(); }
    }
});

test('a frame already drawn at :50 is reanchored to the successor start at :40 in either link/census order', async () => {
    for (const censusFirst of [false, true]) {
        const details = {};
        const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
        const restore = quietToasts();
        try {
            const prior = await failedInRoom(f, details, room);
            meanwhile(f);
            f.frame({ role: 'user', content: 'While it runs', source: 'web', client_message_id: 'cm-later',
                ts: '2026-10-10T12:00:45Z' });
            f.narrate('w-1-c1', 'Continuing the audit.', 50, { cancelable: true });
            await settle();
            const next = f.card('w-1-c1');
            assert.equal(next.dataset.ts, String(Date.parse('2026-10-10T12:00:50Z')));
            details['w-1'] = failedDetail(continuedBy());
            const activity = room({ activity_id: 'w-1-c1', carrier: 'worker', started_at: Date.parse('2026-10-10T12:00:40Z') / 1000 });
            if (!censusFirst) {
                await pressContinue(f, 'w-1');
                await settle();
                assert.ok(prior.hidden, 'the link is known before the census');
            }
            f.state({ active_chat_activities: [activity] });
            await settle();
            assert.equal(f.card('w-1-c1'), next, 'reorder the live node, never replace it');
            assertRoomFollowed(f, prior, 7);
        } finally { restore(); f.close(); }
    }
});

test('a Continue in another tab draws the running successor from census even with no frame yet', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7 });
    try {
        const prior = await failedInRoom(f, details, room);
        meanwhile(f);
        details['w-1'] = failedDetail(continuedBy());
        f.state({ active_chat_activities: [room({ chat_id: 8, activity_id: 'w-1-c1', carrier: 'worker', started_at: 1 })] });
        await settle();
        assert.ok(!prior.hidden && !f.card('w-1-c1'), 'foreign room cannot place the card');
        const started = '2026-10-10T12:00:40Z';
        f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', carrier: 'worker', started_at: Date.parse(started) / 1000 })] });
        await settle();
        const next = f.card('w-1-c1');
        assert.ok(prior.hidden && next && !next.hidden);
        assert.equal(prior.dataset.episodeOf, 'w-1-c1', 'landing on the predecessor can resolve its visible successor');
        assertPlace(f, next, prior, 7, started);
    } finally { f.close(); }
});

test('a bound Continue claim or a census row not yet started mints no successor card in a room', async () => {
    for (const [state, phase] of [['bound', 'working'], ['admitted', 'queued']]) {
        const details = {};
        const f = fixture({ details, chatId: 7 });
        try {
            const node = await failedInRoom(f, details, room);
            details['w-1'] = failedDetail(continuedBy(state));
            f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', phase,
                started_at: Date.parse('2026-10-10T12:00:40Z') / 1000 })] });
            await settle();
            f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', phase,
                started_at: Date.parse('2026-10-10T12:00:40Z') / 1000 })] });
            await settle();
            assert.ok(!f.card('w-1-c1'), `${state}/${phase}: no card is guessed`);
            assert.equal(node.hidden, false, `${state}/${phase}: the ended episode keeps its own card`);
        } finally { f.close(); }
    }
});

// A successor that ended quietly with only its summary (no line, no census row) still is the work's one card: the earlier
// episode folds into it and stays readable there, whichever of the link and the summary lands first. A failed one is
// drawn before its link is known; when it becomes the work's card, it takes Reply and its address at once.
test('a summary-only successor in a room is the work\'s visible card, carrying the earlier episode', async () => {
    for (const [linkFirst, status] of [[false, 'completed'], [true, 'completed'], [false, 'failed']]) {
        const details = {};
        const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
        const restore = quietToasts();
        try {
            const node = await failedInRoom(f, details, room);
            const own = f.part('w-1', 'live-timeline');
            meanwhile(f);
            details['w-1'] = failedDetail({ ...continuedBy(), terminal_time: endedAt('2026-10-10T12:00:20Z', '2026-10-10T12:00:00Z') });
            await pressContinue(f, 'w-1');
            if (linkFirst) await settle();
            const done = status === 'completed';
            f.frame({ system_type: 'task_summary', role: 'system', task_id: 'w-1-c1', status,
                task_terminal_status: status, outcome_final: true,
                outcome_axes: { lifecycle: { status }, execution: { status: done ? 'ok' : 'error' } },
                ...(done ? { terminal_time: endedAt('2026-10-10T12:00:55Z', '2026-10-10T12:00:40Z') } : {}),
                ts: '2026-10-10T12:00:55Z' });
            await settle();
            const next = f.card('w-1-c1');
            assert.ok(next && !next.hidden, `the ${status} successor's card is shown (${linkFirst ? 'link' : 'summary'} first)`);
            // The shown card is the work's card everywhere: Reply, its address and a quote of it land here (neon R5).
            assert.equal(next.dataset.rowAddress, 'task:w-1-c1', 'the work\'s one card offers Reply to its current episode');
            assert.ok(f.instance.drawsSource('task:w-1-c1') && f.instance.drawsSource('task:w-1'), 'quotes of either episode land on it');
            assert.equal(node.hidden, true, 'the ended episode folds into it: never a lost card');
            assert.equal(f.messages.children.filter((row) => row.classList?.contains('chat-live-card') && !row.hidden).length, 1);
            const history = f.part('w-1-c1', 'live-episode-history');
            assert.deepEqual([...history.children].map((row) => row.dataset.episodeTask), ['w-1']);
            assert.ok(own && history.children[0].contains(own), 'its own original timeline is readable in the Details');
            assert.ok(f.messages.children.indexOf(meanwhileRow(f)) < f.messages.children.indexOf(next));
        } finally { restore(); f.close(); }
    }
});

// Main keeps a moved work's portal where its first episode stood, to the exact row: an answer of the same time stays
// after it (astra F1), whether a project_started row or one final frame drew the card.
test('Main\'s portal keeps the first episode\'s exact slot among rows of its time when the work continues', async () => {
    const binding = { 'w-1': { project_id: 'p-1', chat_id: 7 } };
    const same = '2026-10-10T12:00:00.123456Z';
    for (const drawn of ['project_started', 'final frame']) {
        const details = {};
        const f = fixture({ details });
        const order = () => f.messages.children.filter((node) => !node.hidden && node.dataset?.ts)
            .map((node) => (node.classList.contains('chat-live-card') ? node.dataset.taskId : node.dataset.clientMessageId || 'reply'));
        try {
            await f.instance.refreshHistory({ revision: 1 });
            await settle();
            f.frame({ role: 'user', source: 'web', content: 'Start Alpha', ts: '2026-10-10T11:59:00Z', client_message_id: 'request' });
            if (drawn === 'project_started') {
                f.frame({ role: 'system', system_type: 'project_started', task_id: 'w-1', project_id: 'p-1', task_name: 'Audit',
                    ts: same, content: 'Alpha · Started' });
                f.frame({ role: 'assistant', content: 'Moved it to the room.', ts: same });
                f.state({ task_bindings: binding, active_chat_activities: [room({ project_id: 'p-1' })] });
            } else {
                f.frame({ role: 'assistant', task_id: 'w-1', task_terminal_status: 'failed', outcome_final: true,
                    reason_code: 'model_provider_failed', outcome_axes: { lifecycle: { status: 'failed' } },
                    tool_calls: 2, rounds: 2, ts: same, content: 'I saved the partial audit.' });
                details['w-1'] = failedDetail({ continuation_offer: { eligible: true, cause: 'model_provider_failed' } });
                f.state({ task_bindings: binding, active_chat_activities: [] });
            }
            await settle();
            assert.deepEqual(order(), ['request', 'w-1', 'reply'], `${drawn}: the card, then the answer of its time`);
            details['w-1'] = failedDetail(continuedBy());
            f.state({ task_bindings: binding, active_chat_activities: [successorRow()] });
            await settle();
            assert.deepEqual(order(), ['request', 'w-1-c1', 'reply'], `${drawn}: the continued card takes that same slot`);
        } finally { f.close(); }
    }
});

test('after a room reload its history folds the same chain: one card for the work', async () => {
    const offer = { eligible: false, refusal: 'already_continued', state: 'admitted', successor_task_id: 'w-1-c1' };
    const history = [
        { role: 'user', text: 'audit the projects', chat_id: 7, source: 'web', ts: '2026-10-10T11:59:00Z', history_id: 'h-1',
            row_address: 'row:7@h#1' },
        { role: 'assistant', is_progress: true, narration: true, chat_id: 7, task_id: 'w-1', text: 'Reading the logs before the audit.',
            ts: '2026-10-10T12:00:00Z', history_id: 'h-2', suggested_name: 'Audit the projects', task_terminal_status: 'failed',
            reason_code: 'model_provider_failed', outcome_axes: { lifecycle: { status: 'failed' } }, outcome_final: true,
            continuation_offer: offer },
        { role: 'user', text: 'Meanwhile: check the release notes', chat_id: 7, source: 'web', ts: '2026-10-10T12:00:30Z',
            history_id: 'h-m', row_address: 'row:7@h#m', client_message_id: 'cm-meanwhile' },
        { role: 'assistant', is_progress: true, narration: true, chat_id: 7, task_id: 'w-1-c1', text: 'Continuing the audit.',
            ts: '2026-10-10T12:00:40Z', history_id: 'h-3', cancelable: true },
        // An earlier line of the same episode, read after the later one: the card takes its episode's real start.
        { role: 'assistant', is_progress: true, narration: true, chat_id: 7, task_id: 'w-1-c1', text: 'Reopening the audit notes.',
            ts: '2026-10-10T12:00:35Z', history_id: 'h-4' },
    ];
    const f = fixture({ history, chatId: 7, details: { 'w-1': failedDetail(continuedBy()) } });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        // No census start is known in this replay: its earliest recorded successor row sets the place.
        f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', cancelable: true, started_at: null })] });
        await settle();
        assertRoomFollowed(f, f.card('w-1'), 7, '2026-10-10T12:00:35Z');
        const feed = f.messages.children;
        assert.ok(feed.indexOf(meanwhileRow(f)) > -1 && feed.indexOf(meanwhileRow(f)) < feed.indexOf(f.card('w-1-c1')),
            'after a reload too, the owner\'s words said meanwhile stand above the work\'s card');
    } finally { f.close(); }
});

// A successor that ended before Main's census ever listed it (astra W2 R2): the predecessor's admitted link names it and
// its own durable record, read through the existing task read, is its whole present. The work's ONE card follows it and
// settles from that outcome; a bound claim or an absent record changes nothing.
const finishedSuccessor = (id = 'w-1-c1', extra = {}) => ({ task_id: id, status: 'completed', chat_id: 7, project_id: 'p-1',
    outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } },
    terminal_time: endedAt('2026-10-10T12:42:00Z', '2026-10-10T12:30:00Z'), ...extra });

function assertSettledFollow(f, folded, { id = 'w-1-c1', episodes = 2, settledOutOfOrder = false } = {}) {
    const next = f.card(id);
    assert.ok(next, 'the finished successor has the work\'s card in Main');
    for (const node of folded) assert.equal(node.hidden, true, 'every ended episode folds into it: never a second card');
    assert.equal(next.hidden, false);
    const feed = f.messages.children;
    if (settledOutOfOrder) assert.equal(next.dataset.ts, folded[0].dataset.ts, 'it stands where the work began');
    else assert.equal(feed.indexOf(next), feed.indexOf(folded[0]) + folded.length, 'it stands where the work began');
    assert.equal(feed.filter((child) => child.classList.contains('chat-live-card') && !child.hidden).length, 1,
        'one visible card for the work');
    assert.equal(next.dataset.portal, '1');
    assert.equal(reference(next).getAttribute('aria-label'), 'Open project Audit', 'the Project reference leads its action row');
    assert.equal(f.part(id, 'live-title').textContent, 'Audit the projects', 'the work keeps its first name');
    assert.equal(f.part(id, 'live-phase').textContent, 'Done', 'the current episode settles from its durable outcome');
    assert.ok(!controls(f, id).includes('Stop…') && !controls(f, id).includes('Continued'), 'a settled work offers no Stop');
    const lines = f.part(id, 'live-episodes').innerHTML;
    assert.equal((lines.match(/data-episode="/g) || []).length, episodes);
    assert.match(lines, /Episode 1<\/span> · <span class="chat-live-episode-name">Audit the projects<\/span> · <span class="chat-live-episode-span">[^<]+<\/span> · <span class="chat-live-episode-outcome" data-tone="neutral">Stopped<\/span>/);
    assert.match(lines, new RegExp(`data-episode="${episodes}" data-current="1"><span class="chat-live-episode-label">Episode ${episodes}</span> · (?:<span class="chat-live-episode-name">[^<]+</span> · )?<span class="chat-live-episode-span">[^<]+–[^<]+</span></div>`),
        'the finished current episode carries its own span; the chip is its outcome');
}

test('a successor that finished before Main\'s census is the work\'s current episode, live; a bound claim or an absent record changes nothing', async () => {
    for (const [claim, successor] of [['bound', finishedSuccessor()], ['admitted', null], ['admitted', finishedSuccessor()]]) {
        const details = {};
        const f = fixture({ details });
        try {
            const node = await runningPortal(f);
            details['w-1'] = failedDetail({ ...continuedBy(claim), wake_summary: 'The first attempt stopped here.' });
            details['w-1-c1'] = successor;
            // Stopped, continued in its room, and the successor already finished: the census lists neither.
            f.state({ task_bindings: { ...bindings, 'w-1-c1': { project_id: 'p-1', chat_id: 7 } }, active_chat_activities: [] });
            await settle();
            f.frame({ role: 'system', system_type: 'project_completion_summary', task_id: 'w-1-c1', project_id: 'p-1',
                project_name: 'Audit', content: 'The audit is complete.', ts: '2026-10-10T12:42:30Z' });
            await settle();
            if (claim === 'bound' || successor === null) {
                assert.ok(!f.card('w-1-c1'), `${claim}/${successor ? 'record' : 'no record'}: no successor card`);
                assert.equal(node.hidden, false, 'the old card stays as it was');
                assert.equal(f.part('w-1', 'live-phase').textContent, 'Stopped');
                assert.equal(f.reads.includes('w-1-c1'), claim !== 'bound', `${claim}: only an admitted claim reads its successor`);
                continue;
            }
            assertSettledFollow(f, [node]);
            assert.equal(f.part('w-1-c1', 'live-activity').textContent, '', 'Continue without a sentence leaves no old closing line');
        } finally { f.close(); }
    }
});

test('after a Main reload a finished successor named by the record still settles the work\'s one card', async () => {
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1', project_name: 'Audit',
            task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started', ts: '2026-10-10T12:00:00Z',
            history_id: 'h-2' },
    ];
    const f = fixture({ history, details: { 'w-1': failedDetail({ ...continuedBy(), wake_summary: 'The first attempt stopped here.' }), 'w-1-c1': finishedSuccessor() } });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [] });
        await settle();
        assertSettledFollow(f, [f.card('w-1')]);
        assert.equal(f.part('w-1-c1', 'live-activity').textContent, '', 'reload keeps the second episode free of the first sentence');
    } finally { f.close(); }
});

test('a chain of successors that each ended unseen follows its proven links to one card', async () => {
    const details = {};
    const f = fixture({ details });
    try {
        const node = await runningPortal(f);
        details['w-1'] = failedDetail(continuedBy());
        // The first successor failed too and was continued; the second finished. Each record names the next.
        details['w-1-c1'] = finishedSuccessor('w-1-c1', { status: 'failed', reason_code: 'model_provider_failed',
            outcome_axes: { lifecycle: { status: 'failed' } },
            terminal_time: endedAt('2026-10-10T12:35:00Z', '2026-10-10T12:30:00Z'),
            continued_by: { state: 'admitted', successor_task_id: 'w-1-c2', binding: { project_id: 'p-1', chat_id: 7 } } });
        details['w-1-c2'] = finishedSuccessor('w-1-c2');
        f.state({ task_bindings: bindings, active_chat_activities: [] });
        await settle();
        assertSettledFollow(f, [node, f.card('w-1-c1')], { id: 'w-1-c2', episodes: 3 });
    } finally { f.close(); }
});

// Main already read the moved work's Stopped record (no link yet) and offers Continue; the owner continues in the room and
// the successor finishes before any census lists it (astra W3). What Main still receives about it: its new Project
// binding and its mirrored final. Either is a reason for the settled portals of that Project to read their own record
// once; only the record's admitted link joins the cards. Project membership alone never does.
async function failedWithContinue(f, details) {
    const node = await runningPortal(f);
    details['w-1'] = failedDetail({ continuation_offer: { eligible: true, cause: 'model_provider_failed' } });
    f.state({ task_bindings: bindings, active_chat_activities: [] });
    await settle();
    assert.deepEqual(controls(f, 'w-1'), ['Continue'], 'Main shows the interruption and offers Continue');
    return node;
}
const lateFinal = (id = 'w-1-c1') => ({ role: 'system', system_type: 'project_completion_summary', task_id: id, project_id: 'p-1',
    project_name: 'Audit', content: 'The audit is complete.', ts: '2026-10-10T12:42:30Z' });

test('a Project receipt revises only its existing Main portal and only at its stored attempt and revision', async () => {
    const f = fixture();
    const older = '2026-10-10T12:00:21.000001Z';
    const failedAt = '2026-10-10T12:00:21.000002Z';
    const updatedAt = '2026-10-10T12:00:21.000003Z';
    const failed = { type: 'task_done', task_id: 'w-1', chat_id: 1, ts: failedAt, revision: failedAt,
        status: 'failed', task_attempt: 2, reason_code: 'finalization_incomplete', outcome_final: true };
    const unrelated = 'Project-only evidence that must never be painted in Main';
    const receipt = { type: 'task_outcome_updated', task_id: 'w-1', chat_id: 7, task_attempt: 2,
        ts: '2026-10-10T12:42:30Z', current_outcome: { task_id: 'w-1', task_attempt: 2, revision: updatedAt,
            status: 'failed', outcome_phase: 'done', reason_code: 'finalization_incomplete',
            terminal_origin: 'model_final', reason_detail: unrelated,
            finalization_recovery: { attempt: 2, delivery_bound: true, chat_id: 7 } } };
    const emit = (data, room = data.chat_id, projectThread = room > 1) =>
        f.emit('log', { type: 'log', chat_id: room, project_thread: projectThread, data });
    const outcome = () => f.part('w-1', 'live-phase').textContent;
    try {
        await f.instance.refreshHistory();  // Settle Main's initial history before counting feed nodes.
        f.frame(startedAudit);
        f.state(partial([], [audit]));
        emit(failed);
        await settle();
        const node = f.card('w-1'), link = reference(node), rows = f.messages.children.length;
        assert.equal(node.dataset.portal, '1');
        assert.equal(outcome(), 'Stopped');
        const readsBefore = f.reads.slice();
        for (const [bad, room] of [
            [{ ...receipt, task_id: 'unshown', current_outcome: { ...receipt.current_outcome, task_id: 'unshown' } }],
            [{ ...receipt, current_outcome: { ...receipt.current_outcome, task_id: 'another-task' } }],
            [{ ...receipt, chat_id: 8 }],
            [receipt, 8],
            [{ ...receipt, chat_id: 0 }],
            [{ ...receipt, chat_id: 1 }],
            [{ ...receipt, task_attempt: 3, current_outcome: { ...receipt.current_outcome, task_attempt: 3,
                finalization_recovery: { attempt: 3, delivery_bound: true, chat_id: 7 } } }],
            [{ ...receipt, current_outcome: { ...receipt.current_outcome, revision: older } }],
            [{ ...receipt, current_outcome: { ...receipt.current_outcome,
                finalization_recovery: { attempt: 2, answer: 'delivered', chat_id: 7 } } }],
        ]) {
            emit(bad, room);
            assert.equal(outcome(), 'Stopped');
        }
        assert.ok(!f.card('unshown'));
        emit(receipt);
        assert.equal(outcome(), 'Done');
        assert.match(f.part('w-1', 'live-activity').textContent, /The answer was delivered/);
        // An older publication arrives later at the same address as the original Main card.
        emit({ ...failed, ts: receipt.ts });
        emit(receipt);
        await settle();
        assert.equal(outcome(), 'Done');
        assert.equal(f.card('w-1'), node);
        assert.equal(reference(node), link);
        assert.equal(f.messages.children.length, rows);
        assert.ok(!f.part('w-1', 'live-activity').textContent.includes(unrelated));
        assert.deepEqual(f.reads, readsBefore);
        assert.deepEqual(f.posts, []);
    } finally { f.close(); }
});

// The receipt can reach a portal Main still shows open: its census or its record read may not have met the ending yet.
const failedAt = '2026-10-10T12:00:21.000002Z';
const deliveredAt = '2026-10-10T12:00:21.000003Z';
const storedFailure = { task_id: 'w-1', task_attempt: 2, status: 'failed', reason_code: 'finalization_incomplete', ts: failedAt,
    terminal_origin: 'model_final', outcome_axes: { lifecycle: { status: 'failed' } },
    finalization_recovery: { attempt: 2, answer: 'exhausted', delivery_bound: false },
    continuation_offer: { eligible: false, cause: 'finalization_incomplete', refusal: 'finalization_delivery_unconfirmed' } };
const deliveredReceipt = (attempt = 2) => ({ type: 'task_outcome_updated', task_id: 'w-1', chat_id: 7, task_attempt: attempt,
    ts: '2026-10-10T12:42:30Z', current_outcome: { task_id: 'w-1', task_attempt: attempt, revision: deliveredAt,
        status: 'failed', outcome_phase: 'done', reason_code: 'finalization_incomplete', terminal_origin: 'model_final',
        finalization_recovery: { attempt, delivery_bound: true, chat_id: 7 } } });
// The record after the binding, and the attempt's own Stopped publication and Main summary from before it.
const deliveredRecord = { ...storedFailure, finalization_recovery: { attempt: 2, answer: 'exhausted', delivery_bound: true, chat_id: 7 },
    continuation_offer: { eligible: false, cause: 'finalization_incomplete_delivered', refusal: 'final_answer_delivered' } };
const lateFailedDone = { type: 'task_done', task_id: 'w-1', chat_id: 1, ts: failedAt, revision: failedAt, status: 'failed',
    task_attempt: 2, reason_code: 'finalization_incomplete', outcome_final: true };
const lateFailedSummary = { role: 'system', system_type: 'project_completion_summary', task_id: 'w-1', project_id: 'p-1',
    project_name: 'Audit', content: 'The audit stopped.', ts: failedAt, task_attempt: 2, status: 'failed',
    reason_code: 'finalization_incomplete', outcome_axes: { lifecycle: { status: 'failed' } } };
const logFrame = (f, data) => f.emit('log', { type: 'log', chat_id: data.chat_id, project_thread: data.chat_id > 1, data });

test('a delivered-answer receipt ends a still-open Main portal at its census attempt; a late Stopped summary, publication, census or earlier read cannot undo it', async () => {
    let release;
    const f = fixture({ hold: { 'w-1': new Promise((resolve) => { release = resolve; }) }, details: { 'w-1': storedFailure } });
    const outcome = () => f.part('w-1', 'live-phase').textContent;
    const running = { ...audit, task_attempt: 2 };
    try {
        await f.instance.refreshHistory();  // Main's initial history replay ends before reads are counted
        f.frame(startedAudit);
        f.state(partial([], [running]));
        await settle();
        const node = f.card('w-1');
        assert.equal(node.dataset.portal, '1');
        f.state({ active_chat_activities: [] });  // the work left the census: its record read is sent and held
        assert.deepEqual(f.reads, ['w-1']);
        logFrame(f, deliveredReceipt(1));
        assert.equal(node.dataset.finished, '0', 'the portal shows attempt 2: an older attempt\'s receipt ends nothing');
        const rows = f.messages.children.length;
        logFrame(f, deliveredReceipt());
        assert.equal(node.dataset.finished, '1');
        assert.equal(outcome(), 'Done');
        assert.match(f.part('w-1', 'live-activity').textContent, /The answer was delivered/);
        assert.equal(f.messages.children.length, rows, 'the receipt draws no row');
        release();  // the read sent before the receipt answers with the stored Stopped
        await settle();
        logFrame(f, lateFailedDone);
        f.frame(lateFailedSummary);
        f.state(partial([], [running]));  // a lagging census still lists the run
        logFrame(f, deliveredReceipt());
        await settle();
        assert.ok(f.card('w-1') === node && node.isConnected);
        assert.equal(outcome(), 'Done');
        assert.match(f.part('w-1', 'live-activity').textContent, /The answer was delivered/);
        assert.deepEqual(f.reads, ['w-1'], 'no read follows the receipt');
        assert.deepEqual(f.posts, []);
    } finally { release(); f.close(); }
});

// Without a numbered census row the portal cannot tell the receipt's attempt from another: the record it reads after the
// receipt names the attempt it holds, and the read sent before the receipt no longer answers.
for (const [holds, record, ended] of [
    ['the delivered attempt', deliveredRecord, true],
    ['a newer running attempt', { task_id: 'w-1', task_attempt: 3, status: 'running' }, false],
]) test(`a delivered-answer receipt makes a Main portal without an attempt read its record again: ${holds}`, async () => {
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    const answer = (body) => ({ ok: true, json: async () => body });
    const f = fixture({ detailReply: (_id, n) => (n === 1 ? held.then(() => answer(storedFailure)) : answer(record)) });
    const outcome = () => f.part('w-1', 'live-phase').textContent;
    try {
        await f.instance.refreshHistory();  // Main's initial history replay ends before reads are counted
        f.frame(startedAudit);
        f.state(partial([], [audit]));
        await settle();
        const node = f.card('w-1');
        f.state({ active_chat_activities: [] });
        assert.deepEqual(f.reads, ['w-1']);
        logFrame(f, deliveredReceipt());
        assert.equal(node.dataset.finished, '0', 'the receipt alone does not name this portal\'s attempt');
        await settle();
        assert.deepEqual(f.reads, ['w-1', 'w-1'], 'its record is read again');
        release();  // the read sent before the receipt answers with the stored Stopped
        await settle();
        assert.equal(node.dataset.finished, ended ? '1' : '0');
        assert.notEqual(outcome(), 'Stopped');
        if (ended) {  // proven Done: the attempt's late Stopped publication and summary, and a lagging census, undo nothing
            assert.equal(outcome(), 'Done');
            logFrame(f, lateFailedDone);
            f.frame(lateFailedSummary);
            f.state(partial([], [audit]));
            await settle();
            assert.equal(outcome(), 'Done');
            assert.match(f.part('w-1', 'live-activity').textContent, /The answer was delivered/);
        }
        assert.deepEqual(f.posts, []);
    } finally { release(); f.close(); }
});

// The opposite order: the attempt's own Stopped publication lands between the receipt and the answer of the record read
// after it, and the Continue control's read of the now Stopped card can answer first. Only a record that holds the
// receipt's delivery ends the portal Done; one that does not keeps its Stopped.
for (const [holds, record, shown] of [['the delivered answer', deliveredRecord, 'Done'], ['no delivery', storedFailure, 'Stopped']]) {
    test(`a late Stopped publication before an unnumbered Main portal's record answers: the record holds ${holds}`, async () => {
        const gates = [];
        const held = [0, 1].map(() => new Promise((resolve) => { gates.push(resolve); }));
        const answer = (body) => ({ ok: true, json: async () => body });
        const f = fixture({ detailReply: (_id, n) => (held[n - 1] || Promise.resolve())
            .then(() => answer(n === 1 ? storedFailure : record)) });
        const outcome = () => f.part('w-1', 'live-phase').textContent;
        try {
            await f.instance.refreshHistory();  // Main's initial history replay ends before reads are counted
            f.frame(startedAudit);
            f.state(partial([], [audit]));
            await settle();
            f.state({ active_chat_activities: [] });
            logFrame(f, deliveredReceipt());
            await settle();
            assert.deepEqual(f.reads, ['w-1', 'w-1']);
            logFrame(f, lateFailedDone);
            f.frame(lateFailedSummary);
            await settle();
            gates[1]();  // the record read after the receipt answers
            await settle();
            assert.equal(outcome(), shown);
            const reads = f.reads.length;
            gates[0]();  // the read sent before the receipt answers last, beside a lagging census
            f.state(partial([], [audit]));
            await settle();
            assert.equal(outcome(), shown);
            assert.equal(f.reads.length, reads, 'neither the earlier read nor the census reads again');
            assert.deepEqual(f.posts, []);
        } finally { gates.forEach((open) => open()); f.close(); }
    });
}

// The card's physical attempt (its own start) and Main's census number (a control ordinal) can differ: the census can
// count the next attempt while the card still shows the older start. Only the attempt the card shows takes the receipt at
// once; a card that started an older one reads its record once, and the record names the attempt it holds.
const startedAttempt = (attempt) => ({ type: 'task_started', task_id: 'w-1', chat_id: 1, task_attempt: attempt,
    cancelable: true, ts: '2026-10-10T12:00:01Z' });
const countedPortal = async (f, started, counted) => {
    await f.instance.refreshHistory();  // Main's initial history replay ends before reads are counted
    f.frame(startedAudit);
    logFrame(f, startedAttempt(started));
    f.state(partial([], [{ ...audit, task_attempt: counted }]));
    await settle();
    const node = f.card('w-1');
    assert.equal(node.dataset.portal, '1');
    assert.equal(node.dataset.finished, '0');
    return node;
};
for (const [started, reads] of [[2, 0], [1, 1]]) {
    test(`a delivered-answer receipt of the attempt Main's census counts ends a portal whose card started attempt ${started}`, async () => {
        const f = fixture({ details: { 'w-1': deliveredRecord } });
        const outcome = () => f.part('w-1', 'live-phase').textContent;
        try {
            await countedPortal(f, started, 2);
            const before = f.reads.length;
            logFrame(f, deliveredReceipt());
            await settle();
            assert.equal(outcome(), 'Done');
            assert.equal(f.reads.length - before, reads, 'a card that started an older attempt reads its record once');
            logFrame(f, lateFailedDone);  // the attempt's own Stopped publication and summary, and a lagging census
            f.frame(lateFailedSummary);
            f.state(partial([], [{ ...audit, task_attempt: 2 }]));
            await settle();
            assert.equal(outcome(), 'Done');
            assert.match(f.part('w-1', 'live-activity').textContent, /The answer was delivered/);
            assert.equal(f.reads.length - before, reads, 'never a poll');
            assert.deepEqual(f.posts, []);
        } finally { f.close(); }
    });
}

test('a Main portal whose card started an older attempt refuses, unread, a receipt its census already counts past', async () => {
    const f = fixture({ details: { 'w-1': deliveredRecord } });
    try {
        const node = await countedPortal(f, 1, 3);
        const reads = f.reads.length;
        for (const attempt of [2, 1]) {
            logFrame(f, deliveredReceipt(attempt));
            await settle();
            assert.equal(node.dataset.finished, '0', `attempt ${attempt} is older than the counted attempt 3`);
        }
        assert.equal(f.reads.length, reads);
        assert.deepEqual(f.posts, []);
    } finally { f.close(); }
});

for (const [intervening, shown] of [
    ['same attempt', 'Done'], ['newer attempt', 'Working'], ['different room', 'Working'],
    ['different delivery', 'Working'],
]) test(`Main portal receipt read in flight: ${intervening}`, async () => {
    let release;
    const held = new Promise(resolve => { release = resolve; });
    const delivery = { ...deliveredRecord.finalization_recovery, delivery_id: 'final:synthetic-answer' };
    const receipt = deliveredReceipt();
    receipt.current_outcome.finalization_recovery.delivery_id = intervening === 'different delivery'
        ? 'final:another-answer' : delivery.delivery_id;
    const f = fixture({ hold: { 'w-1': held }, details: { 'w-1': { ...deliveredRecord, finalization_recovery: delivery } } });
    const outcome = () => f.part('w-1', 'live-phase').textContent;
    try {
        const node = await countedPortal(f, 1, 2);
        const reads = f.reads.length;
        logFrame(f, receipt);
        await settle();
        assert.equal(f.reads.length, reads + 1, 'the addressed GET is in flight');
        const row = { ...audit, task_attempt: intervening === 'newer attempt' ? 3 : 2, last_line: 'More progress.' };
        if (intervening === 'different room') {
            f.frame({ ...startedAudit, history_id: 'moved-audit', project_id: 'p-2', project_name: 'Release' });
            assert.equal(node.dataset.projectId, 'p-2');
            f.state(partial([], [{ ...row, chat_id: 8, project_id: 'p-2', project_name: 'Release' }]));
        } else f.state(partial([], [row]));
        await settle();
        const rows = f.messages.children.length;
        release();
        await settle();
        assert.equal(outcome(), shown);
        assert.equal(node.dataset.finished, shown === 'Done' ? '1' : '0');
        assert.equal(f.card('w-1'), node);
        assert.equal(f.messages.children.length, rows, 'the receipt adds no message');
        if (shown === 'Done') {
            logFrame(f, lateFailedDone);
            f.frame(lateFailedSummary);
            await settle();
            assert.equal(outcome(), 'Done');
            assert.match(f.part('w-1', 'live-activity').textContent, /The answer was delivered/);
        }
        assert.equal(f.reads.length, reads + 1, 'no second GET to handle the census repaint');
        assert.deepEqual(f.posts, []);
    } finally { release(); f.close(); }
});

// The record read for the receipt speaks for the attempt it holds: a newer attempt keeps the portal open, and the counted
// attempt without the receipt's delivery keeps its own Stopped.
for (const [holds, record, finished, phase] of [
    ['a newer running attempt', { task_id: 'w-1', task_attempt: 3, status: 'running' }, '0', 'Working'],
    ['no delivery', storedFailure, '1', 'Stopped'],
]) test(`a receipt reaching a portal whose card started an older attempt: its record holds ${holds}`, async () => {
    const f = fixture({ details: { 'w-1': record } });
    try {
        const node = await countedPortal(f, 1, 2);
        const reads = f.reads.length;
        logFrame(f, deliveredReceipt());
        await settle();
        assert.equal(f.reads.length - reads, 1);
        assert.equal(node.dataset.finished, finished);
        assert.equal(f.part('w-1', 'live-phase').textContent, phase);
        assert.deepEqual(f.posts, []);
    } finally { f.close(); }
});

test('W3: a portal already showing Stopped follows a later Continue that finished between censuses', async () => {
    for (const via of ['binding and final', 'binding', 'final']) {
        const details = {};
        const f = fixture({ details });
        try {
            const node = await failedWithContinue(f, details);
            details['w-1'] = failedDetail(continuedBy());
            details['w-1-c1'] = finishedSuccessor();
            const after = { task_bindings: { ...bindings, ...(via === 'final' ? {} : { 'w-1-c1': { project_id: 'p-1', chat_id: 7 } }) },
                active_chat_activities: [] };
            if (via !== 'binding') f.frame(lateFinal());
            for (let pass = 0; pass < 3; pass += 1) { f.state(after); await settle(); }
            assert.ok(f.card('w-1-c1'), `${via}: still the old episode, reads=${JSON.stringify(f.reads)}`);
            assertSettledFollow(f, [node]);
        } finally { f.close(); }
    }
});

test('W3: an unrelated work in the same Project, or a claim still bound, leaves the Stopped card as it was', async () => {
    for (const [claim, other] of [['none', 'w-7'], ['bound', 'w-1-c1']]) {
        const details = {};
        const f = fixture({ details });
        try {
            const node = await failedWithContinue(f, details);
            const reads = () => f.reads.filter((id) => id === 'w-1').length;
            const read = reads();
            if (claim === 'bound') details['w-1'] = failedDetail(continuedBy('bound'));
            details[other] = finishedSuccessor(other);
            const after = { task_bindings: { ...bindings, [other]: { project_id: 'p-1', chat_id: 7 } }, active_chat_activities: [] };
            f.frame(lateFinal(other));
            for (let pass = 0; pass < 3; pass += 1) { f.state(after); await settle(); }
            assert.ok(!f.card(other), `${claim}: no second card for ${other}`);
            assert.equal(node.hidden, false, 'the old card stays');
            assert.equal(f.part('w-1', 'live-phase').textContent, 'Stopped');
            assert.ok(reads() > read, 'the observation made the settled portal read its own record');
            assert.ok(reads() <= read + 2, 'once per observation, never a poll');
            assert.deepEqual(controls(f, 'w-1'), [claim === 'bound' ? 'Retry Continue' : 'Continue']);
        } finally { f.close(); }
    }
});

for (const [words, expected] of [
    [{ wakeSummary: 'Export fixed.' }, 'Export fixed.'],
    [{ wakeSummary: 'Export fixed.', suggestedName: 'Export fixed.' }, ''],
    [{ wakeSummary: 'Export fixed.', causeHeld: true, collapsedActivity: 'The upload failed.' }, 'The upload failed.'],
    [{ wakeSummary: 'Export fixed.', finished: false }, ''],
    [{}, ''],
]) test(`a portal leaving the census keeps its closing words (${expected})`, () => {
    const { prior, mount } = installDom();
    try {
        const root = document.createElement('div'); mount.appendChild(root); root.dataset.portal = '1';
        const activityEl = document.createElement('div'); root.appendChild(activityEl);
        const record = { root, groupId: 'w-1', activityEl, finished: true, collapsedActivity: 'Old activity.', ...words };
        const portals = createWorkPortals({ isMain: true, feed: mount, records: new Map([['w-1', record]]),
            onDomWrite: write => write(), card: new Proxy({}, { get: () => () => false }) });
        portals.sync({ supervisor_ready: true, active_chat_activities_complete: true, active_chat_activities: [] });
        assert.equal(record.collapsedActivity, expected);
        assert.equal(activityEl.textContent, expected);
    } finally { restoreDom(prior); }
});

test('a works snapshot promoting convertible_to_project from false to true mounts Turn into project on a mounted card', () => {
    const { prior, mount } = installDom();
    try {
        const root = document.createElement('div');
        const actions = document.createElement('div');
        root.appendChild(actions);
        mount.appendChild(root);
        const record = { root, groupId: 'w-promote', isSubagent: false, finished: false, convertibleToProject: false, turnProjectBtn: null };
        const portals = createWorkPortals({
            isMain: true,
            feed: mount,
            records: new Map([['w-promote', record]]),
            onDomWrite: (write) => write(),
            actionsOf: () => actions,
            card: new Proxy({ hasWork: () => true }, { get: (target, prop) => (prop in target ? target[prop] : () => false) }),
        });
        // Initial card started convertibleToProject: false -> no button.
        portals.syncConvert(record, true);
        assert.equal(record.turnProjectBtn, null);
        // Later /api/state.works promotes convertible_to_project: true -> button is mounted and stays true.
        const work = { work_id: 'w-promote', episode: { task_id: 'w-promote', live: true }, room: 1, convertible_to_project: true, members: { ids: ['w-promote'] } };
        portals.sync({
            supervisor_ready: true,
            active_chat_activities_complete: true,
            active_chat_activities: [],
            works: [work],
        }, new Map([['w-promote', work]]));
        assert.ok(record.turnProjectBtn, 'Turn into project must be mounted when /api/state promotes convertible_to_project to true');
        assert.equal(record.convertibleToProject, true);
    } finally { restoreDom(prior); }
});

// #5096 second review: one start fact, one placement order, one read per census.
const at = (time) => Date.parse(`2026-10-10T${time}Z`) / 1000;
const finished = (id, ended, started) => ({ system_type: 'task_summary', role: 'system', task_id: id, status: 'completed',
    task_terminal_status: 'completed', outcome_final: true, outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } },
    terminal_time: endedAt(`2026-10-10T${ended}Z`, `2026-10-10T${started}Z`), ts: `2026-10-10T${ended}Z` });

// An off-worker finalizer's census row dates its queue entry (gateway/state.py), not its run: a successor queued at :25
// and started at :40 never climbs above the owner's words at :30, and its own record then gives the start.
test('a successor\'s queue time on an off-worker finalizing row places nothing; its record\'s start does', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
    const restore = quietToasts();
    try {
        const node = await failedInRoom(f, details, room);
        meanwhile(f);
        details['w-1'] = failedDetail(continuedBy());
        await pressContinue(f, 'w-1');
        await settle();
        f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', phase: 'finalizing', started_at: at('12:00:25') })] });
        await settle();
        assert.ok(!f.card('w-1-c1'), 'a queue time mints no card');
        f.frame(finished('w-1-c1', '12:00:55', '12:00:40'));
        await settle();
        const next = f.card('w-1-c1');
        assert.ok(next && !next.hidden && node.hidden, 'the work\'s one card');
        assertPlace(f, next, node, 7, '2026-10-10T12:00:40Z');
    } finally { restore(); f.close(); }
});

// A worker's start in epoch seconds keeps its microseconds (`epochIso`), as a row stamped with them does: started at
// :40.123456, the successor stands above the owner's words at :40.123789 of the same millisecond.
test('a worker\'s start keeps its microseconds against a row of the same millisecond', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
    const restore = quietToasts();
    try {
        const node = await failedInRoom(f, details, room);
        f.frame({ role: 'user', content: 'And the changelog.', source: 'web', client_message_id: 'cm-later', ts: '2026-10-10T12:00:40.123789Z' });
        details['w-1'] = failedDetail(continuedBy());
        await pressContinue(f, 'w-1');
        await settle();
        f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', cancelable: true, carrier: 'worker', started_at: at('12:00:40') + 0.123456 })] });
        await settle();
        const next = f.card('w-1-c1'), feed = f.messages.children;
        assert.ok(next && !next.hidden && node.hidden, 'the work\'s one card');
        assert.ok(feed.indexOf(next) < feed.findIndex((row) => row.dataset?.clientMessageId === 'cm-later'),
            'it began before those words: it stands above them');
    } finally { restore(); f.close(); }
});

// Main places a folded episode before its work's card (`episodes.sync`): when a history read brings the first episode's
// earlier start row, both stand above what was said meanwhile, and the reply of that start's time stays after them.
test('Main moves a continued work\'s portal with its first episode when a history read brings an earlier start row', async () => {
    const history = [
        { role: 'user', text: 'audit the projects in their own room', ts: '2026-10-10T11:59:00Z', chat_id: 1, source: 'web',
            history_id: 'h-1', row_address: 'row:1@h#1' },
        { role: 'user', text: 'Meanwhile: check the release notes', ts: '2026-10-10T12:00:30Z', chat_id: 1, source: 'web',
            history_id: 'h-m', row_address: 'row:1@h#m', client_message_id: 'cm-meanwhile' },
        { role: 'assistant', is_progress: true, narration: true, chat_id: 1, task_id: 'w-1', text: 'Reading the logs before the audit.',
            ts: '2026-10-10T12:00:50Z', history_id: 'h-p' },
    ];
    const f = fixture({ history, details: { 'w-1': failedDetail(continuedBy()) } });
    const order = () => f.messages.children.filter((node) => !node.hidden && node.dataset?.ts)
        .map((node) => (node.classList.contains('chat-live-card') ? node.dataset.taskId : node.dataset.clientMessageId || node.dataset.historyId));
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await settle();
        f.state({ task_bindings: bindings, projects: [{ id: 'p-1', name: 'Audit' }], active_chat_activities: [successorRow()] });
        await settle();
        assert.deepEqual(order(), ['h-1', 'cm-meanwhile', 'w-1-c1'], 'the continued work stands where its first episode does');
        history.splice(1, 0, { role: 'system', system_type: 'project_started', chat_id: 1, task_id: 'w-1', project_id: 'p-1',
            project_name: 'Audit', task_name: 'Audit the projects', text: 'Audit › Audit the projects · Started',
            ts: '2026-10-10T12:00:00Z', history_id: 'h-s' },
        { role: 'assistant', text: 'Moved it to the room.', ts: '2026-10-10T12:00:00Z', chat_id: 1, history_id: 'h-r' });
        await f.instance.refreshHistory({ revision: 2 });
        await settle();
        assert.deepEqual(order(), ['h-1', 'w-1-c1', 'h-r', 'cm-meanwhile'],
            'both move to the earlier start, the card before the reply of its time');
    } finally { f.close(); }
});

// A reload's failed predecessor whose only row is its summary is drawn after its admitted link is read: the room keeps
// following that successor until a worker's census row dates it, whichever lands first, with no second read.
test('a room reload whose failed predecessor has only its summary follows its successor to its start', async () => {
    const offer = { eligible: false, refusal: 'already_continued', state: 'admitted', successor_task_id: 'w-1-c1' };
    for (const stateFirst of [false, true]) for (const narrated of [false, true]) {
        const label = `${stateFirst ? 'state' : 'history'} first, ${narrated ? 'with' : 'without'} its own line`;
        const history = [
            { role: 'user', text: 'audit the projects', chat_id: 7, source: 'web', ts: '2026-10-10T11:59:00Z', history_id: 'h-1',
                row_address: 'row:7@h#1' },
            { role: 'system', system_type: 'task_summary', chat_id: 7, task_id: 'w-1', status: 'failed', reason_code: 'model_provider_failed',
                task_terminal_status: 'failed', outcome_final: true, outcome_axes: { lifecycle: { status: 'failed' } },
                text: 'The model provider failed.', ts: '2026-10-10T12:00:20Z', history_id: 'h-2', continuation_offer: offer },
            { role: 'user', text: 'Meanwhile: check the release notes', chat_id: 7, source: 'web', ts: '2026-10-10T12:00:45Z',
                history_id: 'h-m', row_address: 'row:7@h#m', client_message_id: 'cm-meanwhile' },
            ...(narrated ? [{ role: 'assistant', is_progress: true, narration: true, chat_id: 7, task_id: 'w-1-c1',
                text: 'Continuing the audit.', ts: '2026-10-10T12:00:50Z', history_id: 'h-3', cancelable: true }] : []),
        ];
        let open;
        const historyGate = new Promise((resolve) => { open = resolve; });
        const f = fixture({ history, historyGate, chatId: 7, details: { 'w-1': failedDetail(continuedBy()) } });
        const census = { active_chat_activities: [room({ activity_id: 'w-1-c1', cancelable: true, carrier: 'worker',
            started_at: at('12:00:40'), last_line: 'Continuing the audit.' })] };
        const reads = () => f.reads.filter((id) => id === 'w-1').length;
        const placed = () => {
            const next = f.card('w-1-c1');
            assert.ok(next && !next.hidden, `${label}: the successor's card is drawn`);
            assertPlace(f, next, f.card('w-1'), 7, '2026-10-10T12:00:40Z');
            assert.ok(f.messages.children.indexOf(next) < f.messages.children.indexOf(meanwhileRow(f)), `${label}: above the later words`);
        };
        try {
            if (stateFirst) { f.state(census); await settle(); }
            const read = f.instance.refreshHistory({ revision: 1 });
            open();
            await read;
            await settle();
            if (stateFirst) placed();  // on open, not at a later poll
            const asked = reads();
            f.state(census);
            await settle();
            placed();
            assert.equal(reads(), asked, `${label}: the census reads the predecessor's record no second time`);
        } finally { open(); f.close(); }
    }
});

// One census naming many new roots reads a settled card's record once; its answer is compared with all of them.
test('a census naming many new roots reads a settled card\'s record once', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7 });
    const reads = () => f.reads.filter((id) => id === 'w-1').length;
    try {
        await failedInRoom(f, details, room);
        const read = reads();
        const census = { active_chat_activities: Array.from({ length: 8 }, (_, index) => room({ activity_id: `w-${index + 10}`,
            carrier: 'worker', started_at: at('12:00:50') })) };
        f.state(census);
        await settle();
        assert.equal(reads(), read + 1, 'one read for eight roots');
        f.state(census);
        await settle();
        assert.equal(reads(), read + 1, 'none again for the same roots');
    } finally { f.close(); }
});

// #5096 third review (5): Continue pressed in another tab or by the mind, its successor running and ending between two
// census reads, never in one. The host's `owner_continue_admitted` (every socket hears it) names the predecessor: that
// card alone reads its record once, and its admitted link folds the two. An admission naming no card here reads nothing.
test('a Continue admitted elsewhere joins the cards by its link alone, however soon the successor ended', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7 });
    const reads = (id) => f.reads.filter((read) => read === id).length;
    try {
        const node = await failedInRoom(f, details, room);
        details['w-1'] = failedDetail(continuedBy());
        successorFrame(f);
        f.frame(finished('w-1-c1', '12:00:55', '12:00:40'));
        f.state({ active_chat_activities: [] });
        await settle();
        assert.equal(node.hidden, false, 'before the admission is heard, two cards');
        const before = reads('w-1');
        f.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'w-9-c1', predecessor_task_id: 'w-9' } });
        await settle();
        assert.equal(reads('w-9'), 0, 'an unrelated admission reads nothing');
        f.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'w-1-c1', predecessor_task_id: 'w-1' } });
        await settle();
        assert.equal(reads('w-1'), before + 1, 'one read of the named predecessor');
        const next = f.card('w-1-c1');
        assert.ok(next && !next.hidden && node.hidden, 'the work\'s one card');
        assert.equal(node.dataset.episodeOf, 'w-1-c1');
        f.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'w-1-c1', predecessor_task_id: 'w-1' } });
        await settle();
        assert.equal(reads('w-1'), before + 1, 'a repeated admission reads nothing again');
    } finally { f.close(); }
});

// Astra and Carbon, RC2: Main hidden kept only its own log frames, so a Continue admitted elsewhere (no room of Main's) was
// lost; shown, the two cards stayed apart. Kept, it joins them on return, read once.
test('a Continue admitted elsewhere while the window is hidden joins the cards on return', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7, held: true });
    const reads = (id) => f.reads.filter((read) => read === id).length;
    try {
        const node = await failedInRoom(f, details, room);
        details['w-1'] = failedDetail(continuedBy());
        successorFrame(f);
        f.frame(finished('w-1-c1', '12:00:55', '12:00:40'));
        f.state({ active_chat_activities: [] });
        await settle();
        const before = reads('w-1');
        f.visible(false);
        f.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'w-1-c1', predecessor_task_id: 'w-1' } });
        await settle();
        assert.equal(reads('w-1'), before, 'hidden: kept, nothing read');
        f.visible(true);
        await settle();
        assert.equal(reads('w-1'), before + 1, 'shown: one read of the named predecessor');
        assert.ok(f.card('w-1-c1') && node.hidden, 'the work\'s one card');
    } finally { globalThis.document.hidden = false; f.close(); }
});

for (const mounted of [true, false]) test(`Main keeps its ${mounted ? 'mounted' : 'first seen while hidden'} portal’s Continue chain despite unrelated admissions`, async () => {
    let releaseIntermediate;
    const details = { 'w-1': failedDetail(), 'w-1-c1': finishedSuccessor(), 'w-1-c2': finishedSuccessor('w-1-c2') };
    const f = fixture({ details, held: true, hold: { 'w-1-c1': new Promise(resolve => { releaseIntermediate = resolve; }) } });
    const continued = (from, to) => f.emit('log', { chat_id: 0,
        data: { type: 'owner_continue_admitted', predecessor_task_id: from, task_id: to } });
    const reply = () => f.messages.children.filter(row => row.innerHTML.includes('While away in Main'));
    try {
        if (mounted) await runningPortal(f);
        f.state({ active_chat_activities: [] });  // the Project is registered; only its portal is still absent
        await settle();
        f.visible(false);
        if (!mounted) f.frame({ ...startedAudit, task_name: 'Audit the projects', content: 'Started while away' });
        for (let n = 0; n < 520; n++) continued(`foreign-${n}`, `next-${n}`);
        f.frame({ role: 'assistant', content: 'While away in Main', ts: '2026-10-10T12:46:00Z',
            row_address: 'row:1@2026-10-10T12:46:00Z#800000000001' });
        continued('w-1', 'w-1-c1');
        continued('w-1-c1', 'w-1-c2');
        assert.equal(reply().length, 0);
        assert.ok(!f.reads.includes('w-1-c1'), 'no hidden successor lookup');
        f.visible(true);
        assert.equal(reply().length, 1, 'own text survived the bound and paints before HTTP');
        await settle();
        assert.ok(f.reads.includes('w-1-c2'), 'the second edge is followed before the intermediate lookup answers');
        assert.ok(f.card('w-1-c2') && !f.card('w-1-c2').hidden);
        releaseIntermediate();
        await settle();
        assertSettledFollow(f, [f.card('w-1'), f.card('w-1-c1')], { id: 'w-1-c2', episodes: 3, settledOutOfOrder: true });
        assert.ok(!f.reads.some(id => id.startsWith('foreign-') || id.startsWith('next-')));
    } finally { releaseIntermediate(); f.close(); }
});

// #5096 Astra: the host writes `owner_continue_admitted` only once the successor is durably admitted, even when the
// predecessor's own record still says `bound` (its claim mark failed) or the read in flight predates it. That typed event
// is the episode edge; the record read stays for the card's ordinary facts. A failed read or a stale `bound` answer, with
// the next census empty, leaves one card.
test('a heard admission joins the cards even when the predecessor\'s read fails or still says bound', async () => {
    for (const answer of ['failed read', 'bound record']) {
        const details = {}, fail = {};
        const f = fixture({ details, fail, chatId: 7 });
        try {
            const node = await failedInRoom(f, details, room);
            successorFrame(f);
            f.frame(finished('w-1-c1', '12:00:55', '12:00:40'));
            f.state({ active_chat_activities: [] });
            await settle();
            assert.equal(node.hidden, false, `${answer}: before the admission is heard, two cards`);
            if (answer === 'failed read') fail['w-1'] = true;
            else details['w-1'] = failedDetail(continuedBy('bound'));
            f.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'w-1-c1', predecessor_task_id: 'w-1' } });
            await settle();
            f.state({ active_chat_activities: [] });
            await settle();
            const next = f.card('w-1-c1');
            assert.ok(next && !next.hidden && node.hidden, `${answer}: the work's one card`);
            assert.equal(node.dataset.episodeOf, 'w-1-c1');
            assert.equal(f.messages.children.filter((row) => row.classList?.contains('chat-live-card') && !row.hidden).length, 1,
                `${answer}: one visible card`);
            assert.equal(f.part('w-1-c1', 'live-title').textContent, 'Audit the projects', `${answer}: the work keeps its name`);
            f.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'w-9-c1', predecessor_task_id: 'w-9' } });
            await settle();
            assert.ok(!f.card('w-9-c1') && !f.card('w-9'), `${answer}: an admission naming no card here draws nothing`);
        } finally { f.close(); }
    }
});

// #5096 third review: in a room the worker's start, arriving after the successor's narration drew its card, is one fact:
// the card's place and the time its episode line names, and the record's later start does not split them.
test('a worker\'s start after the narration places the room\'s card and names its episode\'s time alike', async () => {
    const details = {};
    const f = fixture({ details, chatId: 7, continues: { 'w-1': { ok: true, successor_task_id: 'w-1-c1' } } });
    const restore = quietToasts();
    const clock = (iso) => { const d = new Date(iso); return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`; };
    try {
        const node = await failedInRoom(f, details, room);
        meanwhile(f);
        details['w-1'] = failedDetail(continuedBy());
        await pressContinue(f, 'w-1');
        await settle();
        f.frame({ role: 'assistant', is_progress: true, narration: true, task_id: 'w-1-c1', content: 'Continuing the audit.',
            ts: '2026-10-10T12:07:00Z' });
        await settle();
        f.state({ active_chat_activities: [room({ activity_id: 'w-1-c1', carrier: 'worker', started_at: at('12:03:00') })] });
        await settle();
        const next = f.card('w-1-c1');
        assert.ok(next && !next.hidden && node.hidden, 'the work\'s one card');
        const current = () => next.querySelector('[data-live-episodes]').innerHTML.split('data-current="1"')[1] || '';
        assert.equal(next.dataset.ts, String(Date.parse('2026-10-10T12:03:00Z')), 'placed at the worker\'s start');
        assert.match(current(), new RegExp(`since ${clock('2026-10-10T12:03:00Z')}`), 'its line names the same start');
        f.frame({ role: 'user', content: 'Another request.', source: 'web', client_message_id: 'cm-correction', ts: '2026-10-10T12:04:00Z' });
        const between = f.messages.children.find(row => row.dataset.clientMessageId === 'cm-correction');
        assert.ok(f.messages.children.indexOf(next) < f.messages.children.indexOf(between));
        f.state({ active_chat_activities: [] });
        f.frame(finished('w-1-c1', '12:09:00', '12:05:00'));
        await settle();
        assert.equal(next.dataset.ts, String(Date.parse('2026-10-10T12:05:00Z')), 'the durable start corrects the actual place');
        assert.match(current(), new RegExp(clock('2026-10-10T12:05:00Z')), 'the record\'s start also corrects the label');
        assert.ok(f.messages.children.indexOf(next) > f.messages.children.indexOf(between));
    } finally { restore(); f.close(); }
});

// #5096: the first row can already be terminal, after the predecessor's page left.
for (const order of ['worker before eviction', 'worker after eviction', 'terminal before worker',
    'durable terminal', 'no start', 'different attempt']) test(`first terminal row of a continued Project card (${order})`, async () => {
    const id = 'episode-b', a = 'episode-a', attempt = order === 'different attempt' ? 2 : 1;
    const terminal = { ...finished(id, '11:28:00', '11:05:00'), status: 'failed', task_terminal_status: 'failed',
        outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'failed' } },
        terminal_time: { v: 1, source: 'unknown', occurred_at: null, attempt: { task_attempt: attempt, started_at: null } } };
    const middle = { role: 'user', source: 'web', text: 'Another request.', history_id: 'middle', ts: '2026-10-10T11:15:00Z' };
    const history = [{ ...terminal, task_id: a, chat_id: 7, ts: '2026-10-10T11:01:00Z', history_id: 'first-ending' },
        { ...middle, chat_id: 7 }];
    const f = fixture({ chatId: 7, history });
    const worker = room({ activity_id: id, carrier: 'worker', started_at: at('11:05:00'), task_attempt: attempt });
    const snapshot = (...rows) => f.state({ active_chat_activities: rows });
    const expectOrder = (time) => {
        const card = f.card(id), other = f.messages.children.find((row) => row.dataset.historyId === 'middle');
        assert.ok(card && !card.hidden && other, 'the actual card and intervening owner row are visible');
        assert.equal(f.part(id, 'live-phase').textContent, 'Stopped');
        assert.equal(card.dataset.ts, String(at(time) * 1000));
        assert.equal(f.messages.children.indexOf(card) < f.messages.children.indexOf(other), time < '11:15:00', 'feed order');
    };
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const predecessor = f.card(a);
        assert.ok(predecessor);
        f.emit('log', { data: { type: 'owner_continue_admitted', task_id: id, predecessor_task_id: a } });
        await settle();
        if (order === 'worker before eviction') snapshot(worker);
        const offscreen = (node) => {
            node.getBoundingClientRect = () => ({ top: -40, bottom: -20, left: 0, right: 100, width: 100, height: 20 });
            for (const child of node.children) offscreen(child);
        };
        offscreen(predecessor);
        if (f.card(id)) offscreen(f.card(id));
        history.shift();
        await f.instance.refreshHistory({ revision: 2 });
        assert.ok(!f.card(a), 'the predecessor is released by the real history path');
        if (['worker after eviction', 'durable terminal', 'different attempt'].includes(order)) {
            snapshot(order === 'different attempt' ? { ...worker, task_attempt: 1 } : worker);
            assert.ok(!f.card(id), 'a worker alone cannot draw an absent successor after eviction');
        }
        snapshot({ ...worker, carrier: 'queue', phase: 'queued', started_at: at('11:02:00') });
        snapshot({ ...worker, chat_id: 8, started_at: at('11:03:00') });
        snapshot({ ...worker, carrier: undefined, phase: 'finalizing', started_at: at('11:04:00') });
        snapshot();  // no subsequent worker observation in the early-worker cases
        const stored = endedAt(terminal.ts, '2026-10-10T11:18:00Z');
        f.frame(order === 'durable terminal' ? { ...terminal,
            terminal_time: { ...stored, attempt: { ...stored.attempt, task_attempt: attempt } } } : terminal);
        await settle();
        if (order === 'terminal before worker' || order === 'durable terminal') {
            expectOrder(order === 'durable terminal' ? '11:18:00' : '11:28:00');
            snapshot(worker);
        }
        if (order === 'worker before eviction' || order === 'worker after eviction' || order === 'terminal before worker') expectOrder('11:05:00');
        else expectOrder(order === 'durable terminal' ? '11:18:00' : '11:28:00');
        assert.ok(!f.card(a), 'settlement never resurrects an evicted predecessor');
    } finally { f.close(); }
});

for (const order of ['both shells leave', 'retry worker first', 'retry terminal first']) {
    test(`a continued Project start belongs to the attempt, not the shell (${order})`, async () => {
        const a = 'episode-a', b = 'episode-b';
        const terminal = (id, time, task_attempt) => ({ ...finished(id, time, '11:00:00'),
            status: 'failed', task_terminal_status: 'failed', task_attempt,
            outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'failed' } },
            terminal_time: { v: 1, source: 'unknown', occurred_at: null, attempt: { task_attempt, started_at: null } } });
        const first = { ...terminal(a, '11:01:00', 1), chat_id: 7, history_id: 'first-ending' };
        const marker = { role: 'user', chat_id: 7, source: 'web', text: 'Another request.',
            history_id: 'middle', ts: '2026-10-10T11:15:00Z' };
        const evidence = { role: 'system', chat_id: 7, system_type: 'task_evidence', task_id: b, task_attempt: 1,
            history_id: 'b-evidence', ts: '2026-10-10T11:08:00Z' };
        const history = [first, marker];
        // While B has no terminal summary, its ordinary detail read can fail; this must not hold a page open.
        const f = fixture({ chatId: 7, history, fail: { [b]: true } });
        const worker = (task_attempt, time) => room({ activity_id: b, carrier: 'worker', task_attempt, started_at: at(time) });
        const snapshot = (...rows) => f.state({ active_chat_activities: rows });
        const placedAt = (time) => {
            const card = f.card(b), middle = f.messages.children.find(row => row.dataset.historyId === 'middle');
            assert.ok(card && !card.hidden && middle, 'the card and intervening words are in the feed');
            assert.equal(card.dataset.ts, String(at(time) * 1000), 'the card coordinate');
            assert.equal(f.messages.children.indexOf(card) < f.messages.children.indexOf(middle), time < '11:15:00', 'the DOM order');
        };
        const offscreen = (node) => {
            node.getBoundingClientRect = () => ({ top: -40, bottom: -20, left: 0, right: 100, width: 100, height: 20 });
            for (const child of node.children) offscreen(child);
        };
        try {
            await f.instance.refreshHistory({ revision: 1 });
            f.emit('log', { data: { type: 'owner_continue_admitted', task_id: b, predecessor_task_id: a } });
            await settle();
            snapshot(worker(1, '11:05:00'));
            placedAt('11:05:00');
            const shell = f.card(b);
            snapshot();
            history.splice(1, 0, evidence);
            await f.instance.refreshHistory({ revision: 2 });
            assert.equal(f.card(b), shell, 'saved evidence held the temporary shell');
            offscreen(f.card(a));
            offscreen(shell);
            history.splice(0, order === 'both shells leave' ? 2 : 1);
            await f.instance.refreshHistory({ revision: 3 });
            assert.ok(!f.card(a), 'the real history path released A');
            if (order === 'both shells leave') assert.ok(!f.card(b), 'B also left before its first terminal row');
            else assert.equal(f.card(b), shell, 'B remained mounted');

            const retry = order !== 'both shells leave';
            if (order === 'retry worker first') {
                snapshot(worker(2, '11:19:00'));
                snapshot();
            }
            f.frame(terminal(b, '11:28:00', retry ? 2 : 1));
            await settle();
            if (order === 'retry terminal first') {
                placedAt('11:28:00'); // the first receipt is honest until that attempt's start is known
                snapshot(worker(2, '11:19:00'));
            }
            if (retry) snapshot(worker(1, '11:04:00')); // a late old attempt cannot take the card back
            const time = retry ? '11:19:00' : '11:05:00';
            placedAt(time);
            assert.equal(f.part(b, 'live-phase').textContent, 'Stopped');
            assert.ok(!f.card(a), 'neither a census nor settlement resurrects A');

            // Re-open A's page to make the episode line visible again. Its date and placement must agree.
            history.unshift(first);
            await f.instance.refreshHistory({ revision: 4 });
            const current = f.part(b, 'live-episodes').innerHTML.split('data-current="1"')[1] || '';
            const label = formatMsgTime(`2026-10-10T${time}Z`).short;
            assert.ok(current.includes(`Started ${label}`), current);
            placedAt(time);
            assert.ok(f.card(a)?.hidden, 'the earlier episode folds into the one visible card');
        } finally { f.close(); }
    });
}

for (const scenario of ['worker mints retry', 'older history after retry ends', 'older progress with current outcome']) {
    test(`Project Continue chronology: ${scenario}`, async () => {
        const a = 'episode-a', b = 'episode-b';
        const terminal = (id, time, task_attempt) => ({ ...finished(id, time, '11:00:00'),
            status: 'failed', task_terminal_status: 'failed', task_attempt,
            outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'failed' } },
            terminal_time: { v: 1, source: 'unknown', occurred_at: null, attempt: { task_attempt, started_at: null } } });
        const messageAt = scenario === 'worker mints retry' ? '11:21:00' : '11:15:00';
        const history = [{ ...terminal(a, '11:01:00', 1), chat_id: 7, history_id: 'first-ending' },
            { role: 'user', chat_id: 7, source: 'web', text: 'Another request.', history_id: 'middle',
                ts: `2026-10-10T${messageAt}Z` }];
        const f = fixture({ chatId: 7, history, fail: { [b]: true } });
        const worker = (task_attempt, time) => room({ activity_id: b, carrier: 'worker', task_attempt, started_at: at(time) });
        const snapshot = (...rows) => f.state({ active_chat_activities: rows });
        const cardView = () => {
            const card = f.card(b), middle = f.messages.children.find(row => row.dataset.historyId === 'middle');
            assert.ok(card?.isConnected && !card.hidden && middle && f.card(a)?.hidden, 'one visible work card, with A folded');
            const current = f.part(b, 'live-episodes').innerHTML.split('data-current="1"')[1] || '';
            return { at: Number(card.dataset.ts), before: f.messages.children.indexOf(card) < f.messages.children.indexOf(middle),
                time: current.match(/class="chat-live-episode-span">([^<]*)/)?.[1] || '',
                phase: f.part(b, 'live-phase').textContent };
        };
        const label = (time) => formatMsgTime(`2026-10-10T${time}Z`).short;
        const clockAt = (time) => new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' })
            .format(new Date(at(time) * 1000));
        const ended = terminal(b, '11:28:00', 2);
        try {
            await f.instance.refreshHistory({ revision: 1 });
            f.emit('log', { data: { type: 'owner_continue_admitted', task_id: b, predecessor_task_id: a } });
            await settle();
            if (scenario === 'worker mints retry') {
                assert.ok(!f.card(b));
                snapshot(worker(2, '11:19:00'));
                const working = { at: at('11:19:00') * 1000, before: true, time: `since ${clockAt('11:19:00')}`, phase: 'Working' };
                assert.deepEqual(cardView(), working);
                snapshot(worker(1, '11:05:00'));
                assert.deepEqual(cardView(), working);
                return;
            }
            f.frame(ended);
            await settle();
            const initial = cardView();
            assert.equal(initial.at, at('11:28:00') * 1000);
            assert.equal(initial.before, false);
            assert.equal(initial.phase, 'Stopped');
            assert.match(initial.time, new RegExp(`^End time not recorded · added .*${clockAt('11:28:00')}$`));

            const oldTime = '2026-10-10T11:08:00Z';
            const old = { chat_id: 7, task_id: b, task_attempt: 1, ts: oldTime, history_id: 'old-progress' };
            const carrier = scenario === 'older progress with current outcome'
                // attach_current_outcomes adds the new attempt's result to the old progress row. Its revision
                // orders outcome updates; the result carries no publication ts or unobserved terminal_time.
                ? { ...old, role: 'assistant', text: 'Reading the logs.', is_progress: true, narration: true,
                    current_outcome: { task_id: b, task_attempt: 2, status: 'failed', task_terminal_status: 'failed',
                        outcome_phase: 'cancelled', outcome_axes: ended.outcome_axes, _result_text_present: false,
                        quiet_effective: false, continuation_offer: null, revision: '2026-10-10T11:29:00Z' } }
                : { ...old, role: 'system', system_type: 'task_evidence', text: '', is_progress: false, narration: false,
                    tool_evidence: { observations: [{ key: 'older-call', tool: 'read_file', fact: 'settled', status: 'ok', ts: oldTime }] } };
            history.splice(1, 0, carrier);
            await f.instance.refreshHistory({ revision: 2 });
            const firstRead = cardView();
            f.frame(ended);
            await settle();
            await f.instance.refreshHistory({ revision: 3 });
            const secondRead = cardView();
            f.frame(ended);
            await settle();
            assert.deepEqual({ firstRead, secondRead, repeatedEnding: cardView() },
                { firstRead: initial, secondRead: initial, repeatedEnding: initial });

            snapshot(worker(2, '11:11:00'));
            assert.equal(cardView().at, at('11:11:00') * 1000);
            assert.equal(cardView().before, true);
            assert.ok(cardView().time.includes(`Started ${label('11:11:00')}`));
            const stored = endedAt(ended.ts, '2026-10-10T11:18:00Z');
            const terminal_time = { ...stored, attempt: { ...stored.attempt, task_attempt: 2 } };
            if (carrier.current_outcome) {
                history[1] = { ...carrier, current_outcome: { ...carrier.current_outcome, terminal_time,
                    revision: '2026-10-10T11:30:00Z' } };
                await f.instance.refreshHistory({ revision: 4 });
            } else {
                f.frame({ ...ended, terminal_time });
                await settle();
            }
            assert.deepEqual(cardView(), { at: at('11:18:00') * 1000, before: false,
                time: `${clockAt('11:18:00')}–${clockAt('11:28:00')}`, phase: 'Stopped' });
        } finally { f.close(); }
    });
}

// The System row of a Project work that ended before its result (ending_continue.js; DESIGN "Project completion mirror"):
// it offers the Continue its card offers and, once the work went on, says so with the continuation's present state, live
// and after a reload alike, while its own outcome, cause and time stay what they were.
const PROVIDER = 'The task could not get a usable model answer, so it could not finish.';
const cutRow = (id = 'w-1', offer = { eligible: true, cause: 'provider_unavailable', refusal: '' }, extra = {}) => ({
    role: 'system', system_type: 'project_completion_summary', task_id: id, project_id: 'p-1', project_name: 'Audit',
    task_name: 'Compare notes', delivery_id: `project-completion:${id}`, status: 'failed', ts: '2026-10-10T12:00:20Z',
    content: `Audit › Compare notes · Stopped\n${PROVIDER}`, text: `Audit › Compare notes · Stopped\n${PROVIDER}`,
    outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'provider_unavailable' } },
    completion_notice: { neutral: false, detail: PROVIDER, phase: 'cancelled', cause: PROVIDER, undescribed: [], salvage: '' },
    ...(offer ? { continuation_offer: offer } : {}), ...extra });
const endedRow = (id, phase, extra = {}) => cutRow(id, null, { completion_notice: { neutral: false, detail: '', phase, cause: '', undescribed: [], salvage: '' }, ...extra });
const goesOn = { eligible: false, refusal: 'already_continued', successor_task_id: 'w-1-c1', state: 'admitted' };
const rowFor = (f, id = 'w-1') => messages(f).find((node) => node.dataset.deliveryId === `project-completion:${id}`);
// What the row says at its end: its Continue control, or `Continued` and the chip beside it.
const rowEnd = (f, id) => (rowFor(f, id)?.querySelector('.project-ending-next')?.children || []).map((node) => node.textContent);
const rowHead = (f, id) => rowFor(f, id).querySelector('.project-ending-head').children.map((node) => node.textContent).join('');
const HEAD = `Compare notes Stopped · ${PROVIDER}`;
const admitted = (before = 'w-1', next = 'w-1-c1') => ({ data: { type: 'owner_continue_admitted', task_id: next, predecessor_task_id: before } });
const liveSuccessor = (extra = {}, id = 'w-1-c1') => partial([work({ ...audit, activity_id: id }, extra)]);

test('a cut-off work\'s ending row offers Continue only while the server does; card and row send one request', async () => {
    const details = { 'w-1': failedDetail({ continuation_offer: { eligible: true, cause: 'provider_unavailable' } }) };
    const sent = [];
    const continues = new Proxy({}, { get: (_all, id) => { sent.push(id);
        return { ok: true, task_id: id, successor_task_id: 'w-1-c1', state: 'admitted' }; } });
    const f = fixture({ details, continues });
    try {
        f.frame(startedAudit);
        f.state({});
        f.frame(cutRow());
        await settle();
        assert.equal(rowHead(f), HEAD, 'the word and the cause on one line');
        assert.equal(rowFor(f).querySelector('.ui-status').dataset.tone, 'neutral', 'calm, never the failure\'s red');
        assert.deepEqual(rowEnd(f), ['Continue']);
        assert.deepEqual(controls(f, 'w-1'), ['Continue'], 'the card offers the same');
        for (const [id, offer, extra] of [['w-2', { eligible: false, cause: 'deadline', refusal: 'hard_limit_reached' }], ['w-3', null],
            ['w-4', { eligible: true, cause: 'author_stop', refusal: '' }, { completion_answer: 'Two checks remain.' }]]) {
            f.frame(cutRow(id, offer, extra));
            assert.deepEqual(rowEnd(f, id), [], 'no button without an offer, nor on the row of an answer');
        }
        details['w-1'] = failedDetail({ continuation_offer: goesOn, continued_by: { successor_task_id: 'w-1-c1', state: 'admitted' } });
        const press = (button) => button.onclick({ stopPropagation() {} });
        const [row, card] = [rowFor(f).querySelector('[data-continue-task]'), f.card('w-1').querySelector('[data-continue-task]')];
        await Promise.all([press(row), press(card)]);
        await settle();
        assert.deepEqual(sent, ['w-1'], 'one request, wherever it was pressed');
        assert.deepEqual(rowEnd(f), ['Continued'], 'an admission, never a claim that the continuation started');
        assert.deepEqual(controls(f, 'w-1'), ['Continued'], 'the card follows the row\'s press');
        assert.equal(rowHead(f), HEAD, 'the attempt keeps its outcome and cause');
    } finally { f.close(); }
});

test('a Continue from another tab turns the row live; a reload says the same from the page\'s own facts', async () => {
    const f = fixture();
    try {
        f.frame(cutRow());
        const row = rowFor(f), reference = row.querySelector('[data-intent="open-project"]');
        assert.deepEqual(rowEnd(f), ['Continue']);
        f.emit('log', { data: { ...admitted().data, held: true, blockers: [] } });
        assert.deepEqual(rowEnd(f), ['Continued'], 'the socket\'s word needs no card and no request');
        assert.deepEqual([f.posts, f.reads], [[], []]);
        f.state(liveSuccessor({ activity: 'paused' }));
        assert.deepEqual(rowEnd(f), ['Continued', 'Paused'], 'the recovered admission kept the pause');
        f.state(liveSuccessor());
        assert.deepEqual(rowEnd(f), ['Continued', 'Working'], 'the census says what the continuation does now');
        f.state(liveSuccessor({ activity: 'paused' }));
        assert.deepEqual(rowEnd(f), ['Continued', 'Paused']);
        for (const code of ['earlier_attempt_finishing', 'earlier_runs_finishing']) {
            f.state(liveSuccessor({ because: [{ code, count: 3, text: 'Continue starts when 3 subagents of the earlier attempt finish' }] }));
            assert.deepEqual(rowEnd(f), ['Continued'], 'admitted, not begun: what works is the earlier attempt\'s');
        }
        f.state(liveSuccessor({ confirmed: false, activity: 'unknown' }));
        assert.deepEqual(rowEnd(f), ['Continued'], 'an unconfirmed state is not told');
        f.state(partial([]));
        assert.deepEqual(rowEnd(f), ['Continued'], 'nor is one the census dropped');
        f.frame(endedRow('w-1-c1', 'done', { completion_answer: 'The audit is complete.' }));
        assert.deepEqual(rowEnd(f), ['Continued', 'Done'], 'its own ending in this feed is');
        assert.ok(rowFor(f) === row && row.querySelector('[data-intent="open-project"]') === reference, 'the row and its reference stay mounted');
        assert.equal(rowHead(f), HEAD);
    } finally { f.close(); }
    const saved = (row, n) => ({ ...row, history_id: `chat:${n}`, history_position: { source: 'chat', offset: n } });
    for (const [rows, state, expected] of [
        [[cutRow('w-1', goesOn)], partial([]), ['Continued']],
        [[cutRow('w-1', goesOn)], liveSuccessor(), ['Continued', 'Working']],
        [[cutRow('w-1', goesOn), endedRow('w-1-c1', 'done', { completion_answer: 'The audit is complete.' })], partial([]), ['Continued', 'Done']],
        // Cancelled before it started: the row still says it went on, and what became of that.
        [[cutRow('w-1', goesOn), endedRow('w-1-c1', 'cancelled')], partial([]), ['Continued', 'Stopped']],
        // The continuation was cut off and went on in its turn: the last one admitted is the present.
        [[cutRow('w-1', goesOn), cutRow('w-1-c1', { ...goesOn, successor_task_id: 'w-1-c2' })],
            partial([work({ ...audit, activity_id: 'w-1-c2' })]), ['Continued', 'Working']],
        // It stopped itself with an answer and went on: its own row is that answer and has no button, only the link.
        [[cutRow('w-1', goesOn), endedRow('w-1-c1', 'cancelled', { completion_answer: 'Two checks remain.',
            continuation_offer: { ...goesOn, successor_task_id: 'w-1-c2' } }), endedRow('w-1-c2', 'done')], partial([]), ['Continued', 'Done']],
    ]) {
        const g = fixture({ history: rows.map((row, n) => saved(row, n + 1)) });
        try {
            await g.instance.refreshHistory({ revision: 1 });
            g.state(state);
            assert.deepEqual(rowEnd(g), expected, JSON.stringify([rows.length, expected]));
            assert.equal(rowHead(g), HEAD, 'a reload changes neither the word nor the cause');
        } finally { g.close(); }
    }
});

// The chip's look: [word, tone, shape, hue], the same as on the continuation's own card.
const rowChip = (f) => { const chip = rowFor(f).querySelector('.chat-live-phase');
    return [chip.textContent, chip.dataset.chipTone, chip.firstElementChild.dataset.shape, chip.firstElementChild.dataset.hue]; };

test('the continuation\'s chip looks as on its card: a live word keeps its colour beside the owner\'s mark, an ending its own', () => {
    const f = fixture();
    try {
        f.frame(cutRow('w-1', goesOn));
        const waits = { turn: [{ kind: 'question', task_id: 'w-1-h1', quiz_id: 'q-1' }] };
        for (const [extra, look] of [[{}, ['Working', 'live', 'moving', 'ink']], [waits, ['Working', 'live', 'moving', 'owner']],
            [{ activity: 'paused', mark: 'pause' }, ['Paused', 'neutral', 'pause', 'ink']],
            [{ activity: 'waiting', mark: 'still', ...waits }, ['Waiting for your answer', 'owner', 'dot', 'owner']]]) {
            f.state(liveSuccessor(extra));
            assert.deepEqual(rowChip(f), look, JSON.stringify(extra));
        }
        f.state(partial([]));
        for (const [phase, look] of [['error', ['Failed', 'failed', 'dot', 'failed']], ['cancelled', ['Stopped', 'neutral', 'dot', 'neutral']]]) {
            f.frame(endedRow('w-1-c1', phase, { delivery_id: `project-completion:w-1-c1:${phase}` }));
            assert.deepEqual(rowChip(f), look, phase);
        }
    } finally { f.close(); }
});

test('a row the page unloaded is let go: a later census paints it no more', () => {
    const f = fixture();
    try {
        f.frame(cutRow('w-1', goesOn));
        f.state(liveSuccessor());
        const row = rowFor(f), said = () => row.querySelector('.project-ending-next').children.map((node) => node.textContent);
        row.remove();
        f.state(liveSuccessor({ activity: 'paused' }));
        assert.deepEqual(said(), ['Continued', 'Working']);
    } finally { f.close(); }
});

for (const arrives of ['before Main is covered', 'while Main is covered']) {
    test(`a Continue admitted while a Project covers Main reaches the ending row that has no card (row ${arrives})`, async () => {
        const f = fixture({ held: true });
        try {
            f.state({});
            if (arrives.startsWith('before')) f.frame(cutRow());
            f.visible(false);
            if (arrives.startsWith('while')) f.frame(cutRow());
            f.emit('log', { chat_id: 0, data: admitted().data });
            f.emit('log', { chat_id: 0, data: admitted('foreign', 'next').data });
            f.visible(true);
            await settle();
            assert.equal(f.card('w-1'), null);
            assert.deepEqual(rowEnd(f), ['Continued']);
        } finally { globalThis.document.hidden = false; f.close(); }
    });
}

test('a Continue of an answered link reaches the chain\'s first row while a Project covers Main', async () => {
    const f = fixture({ held: true });
    try {
        f.state({});
        f.frame(cutRow('w-1', goesOn));
        // The first continuation answered: its row in Main is the answer itself, with no end of its own to write on.
        f.frame(endedRow('w-1-c1', 'done', { role: 'assistant', status: 'completed', content: 'The notes agree.', text: 'The notes agree.',
            completion_answer: 'The notes agree.', delivery_id: 'project-completion:w-1-c1', ts: '2026-10-10T12:30:00Z' }));
        assert.deepEqual(rowEnd(f), ['Continued', 'Done']);
        f.visible(false);
        f.emit('log', { chat_id: 0, data: admitted('w-1-c1', 'w-1-c2').data });
        f.visible(true);
        await settle();
        f.state(liveSuccessor({}, 'w-1-c2'));
        assert.deepEqual(rowEnd(f), ['Continued', 'Working'], 'the last work of the chain, never the link that answered');
    } finally { globalThis.document.hidden = false; f.close(); }
});

test('a mounted ending row takes what a later history read says of it: the return of a hidden window reads one', async () => {
    const saved = (offer) => ({ ...cutRow('w-1', offer), history_id: 'chat:1', history_position: { source: 'chat', offset: 1 } });
    const history = [saved()];
    const f = fixture({ history });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const row = rowFor(f);
        assert.deepEqual(rowEnd(f), ['Continue']);
        history[0] = saved(goesOn);
        await f.instance.refreshHistory({ revision: 2 });
        assert.ok(rowFor(f) === row, 'the same mounted row');
        assert.deepEqual(rowEnd(f), ['Continued']);
    } finally { f.close(); }
});
