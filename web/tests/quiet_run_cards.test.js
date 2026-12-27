import assert from 'node:assert/strict';
import test, { after } from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { feedIsEmpty } from '../modules/chat_render_batch.js';
import { summarizeLogEvent, taskTerminalSummary } from '../modules/log_events.js';
import { censusTaskPhase, desiredLiveCardPhase } from '../modules/task_phase_chip.js';
import { roomSocket } from '../modules/room_retire.js';
import { TASK_CAUSE_PHRASES } from '../modules/task_reason_words.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { projection, work } from './work_fixture.js';

// Retain each parsed row's markup, as in chat_activity_block.test.js.
const innerHTML = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
let observeTimelineMarkup;
after(() => Object.defineProperty(ElementStub.prototype, 'innerHTML', innerHTML));
Object.defineProperty(ElementStub.prototype, 'innerHTML', {
    configurable: true,
    get() { return innerHTML.get.call(this); },
    set(value) {
        innerHTML.set.call(this, value);
        const html = String(value || '');
        observeTimelineMarkup?.(html);
        let cursor = 0;
        for (const child of this.children) {
            const index = html.indexOf(`<${child.tagName.toLowerCase()}`, cursor);
            if (index < 0) continue;
            child._innerHTML = html.slice(index);
            cursor = index + 1;
        }
    },
});

const TS = '2026-10-21T12:00:00Z';
const NOTICE = 'A tool this task used failed';
const RETAINED_REPORT = 'Retained reference report.';
const RETAINED_TRACE = 'Only the task trace says this.';
const cases = [
    ['quiet', { wake_silent: true, quiet_effective: true }, 'Done · no message', ''],
    ['schedule report', { quiet_effective: true, schedule_report_only: true }, 'Done · no message', ''],
    ['quiet with notice', { wake_silent: true, quiet_effective: false,
        reason_code: 'tool_failure', outcome_axes: { execution: { status: 'degraded', reason_code: 'tool_failure' } } },
    'Done with warnings', NOTICE],
    ['ordinary', { wake_silent: false, quiet_effective: false }, 'Done', ''],
    ['legacy', {}, 'Done', ''],
    // "Done · no message" names a clean quiet finish only: a quiet run that ended otherwise keeps its word and cause.
    ['quiet with warnings', { wake_silent: true, quiet_effective: true, reason_code: 'tool_failure',
        outcome_axes: { execution: { status: 'degraded', reason_code: 'tool_failure' } } }, 'Done with warnings', NOTICE],
    ['quiet failure', { wake_silent: true, quiet_effective: true, status: 'failed', reason_code: 'provider_unavailable',
        outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'failed', reason_code: 'provider_unavailable' } } },
    'Stopped', TASK_CAUSE_PHRASES.provider_unavailable],
    ['quiet rejection', { wake_silent: true, quiet_effective: true, reason_code: 'final_message', outcome_axes: {
        execution: { status: 'ok' }, objective: { status: 'fail', source: 'task_acceptance_review', reason: 'review_cycles_exhausted' },
        review: { status: 'fail', acceptance_decision: { status: 'finalized_unaccepted', reason: 'review_cycles_exhausted' } } } },
    'Failed', TASK_CAUSE_PHRASES.review_cycles_exhausted.replace(/\.$/, '')],
    // A silent work that answered someone in another place told somebody: its label never says that nobody was told.
    ['quiet, answered elsewhere', { wake_silent: true, quiet_effective: true, spoke_elsewhere: true }, 'Done', ''],
    ['quiet own stop', { wake_silent: true, quiet_effective: true, reason_code: 'final_message', outcome_axes: {
        execution: { status: 'ok', reason_code: 'final_message', task_completion: { action: 'stop', rationale: 'Nothing left.' } },
        objective: { status: 'fail', source: 'task_completion', reason: 'author_stop' } } },
    'Stopped', TASK_CAUSE_PHRASES.author_stop.replace(/\.$/, '')],
];
const PHASES = { Done: 'done', 'Done · no message': 'done', 'Done with warnings': 'warn', Failed: 'error', Stopped: 'cancelled' };
const terminal = (flags) => ({ task_id: 'check', status: 'completed', outcome_final: true, ts: TS, ...flags });

for (const [name, flags, headline, notice] of cases) {
    test(`${name}: shared summary, Logs and phase chip agree`, () => {
        const row = terminal(flags);
        const summary = taskTerminalSummary(row);
        assert.equal(summary.headline, headline);
        assert.equal(summary.terminal, true);
        assert.equal(summary.phase, PHASES[headline]);
        if (notice) assert.ok(summary.body.includes(notice) && summary.activityPreview.includes(notice), 'the cause, on the collapsed line too');
        else assert.equal(summary.body, '');
        assert.equal(summarizeLogEvent({ ...row, type: 'task_done' }).headline, headline);
        assert.equal(desiredLiveCardPhase({ finished: true, quietEffective: flags.quiet_effective, spokeElsewhere: flags.spoke_elsewhere },
            summary.phase).text, headline);
        assert.equal(censusTaskPhase(null, row).text, headline);
    });

    const paths = ['log', 'chat', 'history'].map(via => [via, true]);
    if (name === 'schedule report') paths.push(...paths.map(([via]) => [via, false]));
    else paths.push(['pruned', true]);
    for (const [via, withProgress] of paths) test(`${name}: actual card via ${via}${withProgress ? '' : ' without progress'}`, async () => {
        const progress = { task_id: 'check', role: 'assistant', is_progress: true, narration: true,
            text: 'Checking for changes', ts: '2026-10-21T11:59:00Z' };
        const summaryRow = { ...terminal(flags), role: 'system', system_type: 'task_summary',
            text: headline, history_id: 'terminal-check' };
        if (via === 'pruned') {
            progress.historical_terminal = { ...flags, status: flags.status || 'completed', phase: PHASES[headline],
                ts: TS, provenance: 'canonical_task_result_after_finalization' };
            delete summaryRow.wake_silent;
            delete summaryRow.quiet_effective;
            delete summaryRow.spoke_elsewhere;
        }
        const answer = name === 'ordinary' || name === 'legacy'
            ? { task_id: 'check', role: 'assistant', text: 'The published answer.', ts: TS } : null;
        const rows = [...(withProgress ? [progress] : []), ...(answer ? [answer] : []), summaryRow];
        let reportReads = 0;
        const { prior, mount } = installDom(async (url, options) => ({ ok: true, json: async () => {
            if (String(url).startsWith('/api/chat/history')) return { profile_scope: PREVIEW_SCOPE, messages: rows };
            if (String(url) === '/api/tasks/check') {
                if (options?.cache === 'no-store') reportReads++;  // separate from the card's shared artifact/detail read
                return { result: RETAINED_REPORT, trace_summary: RETAINED_TRACE };
            }
            return { active_direct_turns: [] };
        } }));
        const handlers = new Map();
        let instance;
        try {
            instance = createChatInstance({
                ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
                    isConnected: () => true, send() {} },
                state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
                stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }),
                    gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
                chatId: 2, idPrefix: 'chat', mountEl: mount, asPanel: true,
            });
            const messages = globalThis.document.byId.get('chat-messages');
            if (via === 'history' || via === 'pruned') await instance.refreshHistory({ revision: 1 });
            else {
                if (withProgress) handlers.get('chat')({ ...progress, chat_id: 2, content: progress.text });
                if (answer) handlers.get('chat')({ ...answer, chat_id: 2, content: answer.text });
                if (via === 'chat') handlers.get('chat')({ ...summaryRow, chat_id: 2, content: summaryRow.text });
                else handlers.get('log')({ chat_id: 2, data: { ...terminal(flags), type: 'task_done' } });
                await new Promise(resolve => setImmediate(resolve));
            }
            const card = walkCard(messages, 'check');
            assert.ok(card, 'the task retains its card');
            assert.equal(card.dataset.finished, '1');
            assert.equal(card.querySelector('[data-live-phase]').textContent, headline);
            assert.equal(reportReads, 0, 'rendering does not open the report');
            card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
            const nodes = (node) => [node, ...(node.children || []).flatMap(nodes)];
            const markup = nodes(card).map(node => node.innerHTML || '').join('\n');
            if (notice) assert.ok(markup.includes(notice), 'the notice still shows inside the card');
            else assert.doesNotMatch(markup, /class="chat-live-line-body/, 'no empty answer box');
            if (name === 'quiet') assert.match(markup, /Done · no message/, 'the terminal timeline shares the quiet headline');
            if (name === 'schedule report') {
                assert.equal(reportReads, 0, 'Details alone does not open the report');
                assert.ok(nodes(messages).every(node => !String(node.innerHTML || '').includes(RETAINED_REPORT)),
                    'the report is absent from the whole transcript before Show full');
                const key = /data-live-line-toggle="([^"]+)"/.exec(markup)?.[1];
                assert.ok(key, 'the saved report is available on demand');
                const timeline = card.querySelector('.chat-live-timeline');
                const line = { dataset: { liveLineKey: key }, contains: () => false };
                const header = { matches: () => true };
                // The stub keeps the original innerHTML string after keyed DOM patches.
                // Observe the production renderer's new row markup at its parse boundary.
                const renders = [];
                observeTimelineMarkup = html => {
                    if (html.includes(`data-live-line-key="${key}"`)) renders.push(html);
                };
                timeline.listeners.get('click')[0]({ stopPropagation() {},
                    target: { closest: selector => selector === '.chat-live-line.expandable' ? line
                        : selector === '[data-live-line-read]' ? null : header } });
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(reportReads, 1);
                assert.match(renders.at(-1) || '', /Retained reference report\./);
                assert.ok(!renders.some(html => html.includes(RETAINED_TRACE)), 'the saved report reader does not render the trace');
                observeTimelineMarkup = undefined;
            }
            assert.equal(messages.children.some(node => node.classList.contains('assistant')
                && !node.classList.contains('typing-bubble')), Boolean(answer), 'only an actual answer gets a bubble');
            // Replaying into the live card cannot erase or duplicate the terminal presentation.
            await instance.refreshHistory({ revision: 2 });
            assert.equal(walkCard(messages, 'check'), card);
            assert.equal(card.querySelector('[data-live-phase]').textContent, headline);
        } finally { observeTimelineMarkup = undefined; instance?.destroy(); restoreDom(prior); }
    });
}

test('silent intent alone keeps legacy rendering and unfinished work stays unfinished', () => {
    assert.equal(taskTerminalSummary(terminal({ wake_silent: true })).headline, 'Done');
    const summary = taskTerminalSummary({ ...terminal({ quiet_effective: true }), task_phase: 'finalizing' });
    assert.equal(summary.terminal, false);
    assert.equal(summary.headline, 'Working');
    assert.equal(desiredLiveCardPhase({ finished: false, quietEffective: true, finalizingHold: true }).text, 'Finalizing…');
    assert.equal(desiredLiveCardPhase({ finished: true,
        historicalTerminal: { quiet_effective: true } }).text, 'Done · no message');
});

test('effective quiet suppresses terminal explanation while a notice-bearing run retains it', () => {
    const facts = { wake_silent: true, reason_code: 'receipt_absent' };
    assert.equal(taskTerminalSummary(terminal({ ...facts, quiet_effective: true })).body, '');
    assert.ok(taskTerminalSummary(terminal({ ...facts, quiet_effective: false })).body
        .includes(TASK_CAUSE_PHRASES.receipt_absent.replace(/\.$/, '')));
});

// ---- Main keeps no card of silent work no conversation began (task_origin.js; its own rules: task_origin.test.js) ----

const at = (minute) => `2026-12-22T10:${String(minute).padStart(2, '0')}:00Z`;
const stored = (minute, part, row) => ({ ts: at(minute), history_id: `chat:${minute * 10 + part}`,
    history_position: { source: 'chat:rotation-1', offset: minute * 10 + part }, ...row });
const said = (minute) => stored(minute, 0, { role: 'assistant', text: `Said at ${minute}`, row_address: `row:chat:${minute * 10}` });
const PLACE_ORIGIN = { place_id: 'github:example-org/lanternworks', place_label: 'GitHub · Lanternworks', provider: 'github',
    actor: { id: '4242', label: 'tern-walker' }, wakes: ['my_thread'] };
const QUIET = { wake_silent: true, quiet_effective: true };
/** What history holds of one root work: its narration, and its ending unless it still runs. */
const run = (task_id, minute, facts = {}, ending = {}) => [
    stored(minute, 1, { task_id, role: 'assistant', is_progress: true, narration: true, text: 'Looking around', ...facts }),
    ...(ending ? [stored(minute, 2, { task_id, role: 'system', system_type: 'task_summary', summary_kind: 'terminal_root_projection',
        text: 'Done · no message', status: 'completed', outcome_phase: 'done', outcome_final: true, ...facts, ...QUIET, ...ending })] : []),
];

/** The live frame of a stored row: no history identity yet. */
const live = ({ history_id: _id, history_position: _position, ...row }) => ({ ...row, content: row.text });

/** One room over the page's socket, as app.js gives it. `pages` answers the older and the anchored reads by their cursor or
 *  address; a card is drawn in the middle of the feed, or above what it shows once `sight` says so of its task. */
async function openRoom(t, rows, { chatId = 1, pages = {}, next = null, tasks = {} } = {}) {
    const calls = [], handlers = new Map(), sight = new Map(), rect = ElementStub.prototype.getBoundingClientRect;
    let feed = { contains: () => false };
    const priorSocket = globalThis.WebSocket;
    globalThis.WebSocket = { OPEN: 1 };
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () => {
        if (!String(url).startsWith('/api/chat/history')) return tasks[String(url)] || { active_direct_turns: [] };
        const query = new URL(String(url), 'http://local').searchParams, asked = query.get('cursor') || query.get('around');
        if (asked) calls.push(asked);
        const found = asked ? pages[asked] : { messages: rows, page_cursor: 'newest', next_cursor: next };
        assert.ok(found, `an unexpected read: ${url}`);
        return { profile_scope: PREVIEW_SCOPE, has_more: Boolean(found.next_cursor), window: { complete: !found.next_cursor,
            truncated_by: found.next_cursor ? ['quota'] : [] }, ...found };
    } }));
    ElementStub.prototype.getBoundingClientRect = function () {
        const box = (top, height) => ({ top, bottom: top + height, left: 0, right: 100, width: 100, height });
        const card = this.classList.contains('chat-live-card') ? this : this.closest('.chat-live-card');
        if (card) return box(sight.get(card.dataset.taskId) === 'above' ? -300 : 150, 60);
        return this.id === 'chat-messages' ? box(0, 400) : feed.contains(this) ? rect.call(this) : box(380, 20);  // the composer
    };
    const instance = createChatInstance({
        // One proven socket: what comes while the room is away is kept for its return (room_retire.js roomSocket).
        ws: roomSocket({ ws: {}, servingProfileScope: () => PREVIEW_SCOPE, isConnected: () => true, send() {},
            on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); } }),
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId, idPrefix: 'chat', mountEl: mount, asPanel: true,
    });
    t.after(() => { instance.destroy(); restoreDom(prior); globalThis.WebSocket = priorSocket; ElementStub.prototype.getBoundingClientRect = rect; });
    feed = globalThis.document.byId.get('chat-messages');
    feed.offsetHeight = 400;
    const settle = async () => { for (let n = 0; n < 6; n += 1) await new Promise(resolve => setImmediate(resolve)); };
    const shown = () => feed.children.filter(node => !node.hidden);  // an earlier attempt's shell only keeps its place
    const press = async (type, event = {}) => { for (const run of feed.listeners.get(type) || []) run({ type, target: feed, ...event }); await settle(); };
    await instance.refreshHistory({ revision: 1 });
    await settle();
    return {
        instance, feed, calls, settle,
        emit: async (type, frame) => { handlers.get(type)({ chat_id: chatId, ...frame }); await settle(); },
        /** The feed's rows in their order: a work by its task, a message by its minute. */
        rows: () => shown().map(node => (node.classList.contains('chat-live-card') ? node.dataset.taskId
            : node.dataset.historyId ? Number(node.dataset.historyId.split(':')[1]) / 10 : null)).filter(Boolean),
        cards: () => shown().filter(node => node.classList.contains('chat-live-card')).map(node => node.dataset.taskId),
        /** The reader moved on: `task` lies above what the feed shows, with room above it to spare. */
        pass: async (task) => { sight.set(task, 'above'); Object.assign(feed, { scrollHeight: 4000, scrollTop: 2000 }); await press('scroll'); },
        /** The reader leaves the room and comes back; `meanwhile` is what arrives while he is away. */
        away: async (meanwhile = () => {}) => {
            instance.leave();
            const keeps = chatId === 1 ? instance.keeps : instance.keeps.pending;  // room_retire.js `leave`
            instance.ws.pause(keeps.admits, keeps.receipt);
            await meanwhile();
            instance.stay();
            instance.ws.resume();
            instance.back();
        },
        older: async () => { for (const run of feed.querySelector('.chat-load-older-btn').listeners.get('click')) await run({ target: feed }); await settle(); },
    };
}

const PAGE = [
    said(1),
    ...run('wake', 2, { initiator: 'consciousness' }),
    ...run('place', 3, { place_origin: PLACE_ORIGIN }),
    ...run('schedule', 4, { schedule_name: 'Morning check' }),
    ...run('report', 5, { schedule_report_only: true }),
    ...run('letter', 6),
    ...run('spoke', 7, { initiator: 'consciousness' }, { quiet_effective: false, wake_silent: false }),
    ...run('warned', 8, { initiator: 'consciousness' }, { outcome_phase: 'warn', reason_code: 'tool_failure',
        outcome_axes: { execution: { status: 'degraded', reason_code: 'tool_failure' } } }),
    ...run('running', 9, { initiator: 'consciousness' }, null),
    said(10),
];

for (const [name, chatId, cards] of [
    ['Main shows no card of silent work no conversation began, and every other one', 1, ['letter', 'spoke', 'warned', 'running']],
    ['a Project shows them all', 4132, ['wake', 'place', 'schedule', 'report', 'letter', 'spoke', 'warned', 'running']],
]) test(`a page of history: ${name}`, async (t) => {
    const room = await openRoom(t, PAGE, { chatId });
    assert.deepEqual(room.rows(), [1, ...cards, 10]);
    await room.instance.refreshHistory({ revision: 2 });
    await room.settle();
    assert.deepEqual(room.rows(), [1, ...cards, 10], 'the next read of the page changes nothing');
});

test('Main holding only such work is an empty chat', async (t) => {
    const room = await openRoom(t, run('wake', 2, { initiator: 'consciousness' }));
    assert.equal(feedIsEmpty(room.feed), true, 'the rule its greeting and its loading state share');
});

test('a door to a silent card stands it at its place, loaded or not, and it leaves unseen once the reader moves on', async (t) => {
    const wake = run('old', 3, { initiator: 'consciousness' });
    const room = await openRoom(t, PAGE, { pages: { 'task:old': { messages: [said(1), ...wake, said(4)],
        page_cursor: 'around', next_cursor: null, anchor: { state: 'found', task_id: 'old', history_id: wake[1].history_id } } } });
    assert.equal(room.instance.drawsSource('task:place'), true, 'a loaded one needs no read');
    assert.equal(room.rows().includes('place'), false, 'and asking draws nothing');
    for (const id of ['place', 'old']) {
        assert.equal((await room.instance.revealSource(`task:${id}`))?.state, 'found');
        await room.settle();
        assert.deepEqual(room.rows().slice(0, 2), [1, id], 'right after the message it followed');
        await room.pass(id);
        assert.equal(room.rows().includes(id), false, `${id} left at the feed's rest`);
    }
    assert.deepEqual(room.calls, ['task:old'], 'only the one not loaded was read');
});

test('live in Main: a silent work ending on the screen stays there, leaves unseen, and a late warning brings it back', async (t) => {
    const room = await openRoom(t, [said(1)]);
    const [start, end] = run('wake', 2, { initiator: 'consciousness' });
    await room.emit('chat', live(start));
    assert.deepEqual(room.cards(), ['wake'], 'running, it shows as any work');
    await room.emit('chat', live(end));
    assert.deepEqual(room.cards(), ['wake'], 'nothing goes before the reader\'s eyes');
    await room.pass('wake');
    assert.deepEqual(room.cards(), []);
    await room.emit('log', { data: { type: 'task_done', task_id: 'wake', status: 'completed', outcome_final: true, initiator: 'consciousness',
        quiet_effective: true, wake_silent: true, reason_code: 'tool_failure', ts: at(3),
        outcome_axes: { execution: { status: 'degraded', reason_code: 'tool_failure' } } } });
    assert.deepEqual(room.cards(), ['wake'], 'by itself, at its place');
    // One that started and ended between two frames was seen by nobody.
    const [began, ended] = run('blink', 4, { initiator: 'consciousness' });
    await Promise.all([room.emit('chat', live(began)), room.emit('chat', live(ended))]);
    assert.equal(room.rows().includes('blink'), false);
});

test('a warning the saved detail brings after the silent card left brings the card back', async (t) => {
    let answer;
    const room = await openRoom(t, PAGE, { tasks: { '/api/tasks/place': new Promise(resolve => { answer = resolve; }) } });
    await room.instance.revealSource('task:place');
    walkCard(room.feed, 'place').querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
    await room.pass('place');
    assert.equal(room.cards().includes('place'), false, 'he moved on before its detail was read');
    answer({ task_id: 'place', status: 'completed', review_overrides: { count: 1, latest: { at: at(9), reason: 'fail', text: 'Missing test' } } });
    await room.settle();
    assert.equal(room.cards()[0], 'place');
});

test('what a silent work left running keeps its card while the owner can stop it', async (t) => {
    const room = await openRoom(t, PAGE);
    // The server's shape of an ended work whose delegated run still goes (fixtures/work_projection_cases.json `ended_with_runs`).
    const held = work({ activity_id: 'wake', chat_id: 1 }, { episode: { task_id: 'wake', live: false }, members: { ids: [], states: {} },
        controls: [{ action: 'stop', target: 'wake', scope: 'cascade' }] });
    const census = (works) => room.instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: [], ...projection(1, works) });
    census([held]);
    await room.settle();
    assert.equal(room.cards()[0], 'wake', 'it stands at its place');
    census([]);
    await room.settle();
    assert.equal(room.cards()[0], 'wake', 'its end takes nothing from under the reader\'s eyes');
    await room.pass('wake');
    assert.equal(room.cards().includes('wake'), false);
});

test('an answer whose question stands right above it quotes nothing, whatever silent work ran between them', async (t) => {
    const asked = stored(1, 0, { role: 'user', text: 'What changed?', client_message_id: 'q', row_address: 'row:chat:10' });
    const answer = stored(3, 0, { role: 'assistant', text: 'Two files.', row_address: 'row:chat:30',
        reply_to: { address: 'row:chat:10', role: 'user', derived: true, snippet: 'What changed?' } });
    const quote = (room) => room.feed.children.find(node => node.dataset.rowAddress === 'row:chat:30')
        .children.find(node => node.classList.contains('chat-quote'));
    const silent = await openRoom(t, [asked, ...run('wake', 2, { initiator: 'consciousness' }), answer]);
    assert.deepEqual([silent.rows(), quote(silent).hidden], [[1, 3], true]);
    // A work that stands between them parts them.
    await silent.instance.revealSource('task:wake');
    await silent.settle();
    assert.deepEqual([silent.rows(), quote(silent).hidden], [[1, 'wake', 3], false]);
});

test('back in Main: a silent work that ended meanwhile, or stood when the reader left, is not there', async (t) => {
    const room = await openRoom(t, [said(1)]);
    const [first, firstEnd] = run('stood', 2, { initiator: 'consciousness' }), [second, secondEnd] = run('meanwhile', 3, { schedule_name: 'Check' });
    await room.emit('chat', live(first));
    await room.emit('chat', live(second));
    await room.emit('chat', live(firstEnd));
    assert.deepEqual(room.cards(), ['stood', 'meanwhile']);
    await room.away(() => room.emit('chat', live(secondEnd)));
    assert.deepEqual(room.cards(), [], 'before a frame shows the room');
});

// A Continue is one card with the attempt it goes on from (task_episodes.js): what broke stands with what came of it.
const PLACE = { place_origin: PLACE_ORIGIN };
const broke = (facts) => run('broke', 2, PLACE, { wake_silent: false, quiet_effective: false, status: 'failed', text: 'Failed',
    outcome_phase: 'error', reason_code: 'provider_unavailable', outcome_axes: { lifecycle: { status: 'failed' },
        execution: { status: 'failed', reason_code: 'provider_unavailable' } }, ...facts });
const CONTINUED = { continued_by: { state: 'admitted', successor_task_id: 'next' } };
const next = (minute, requester = 'owner') => run('next', minute, { ...PLACE, continue_requester: requester });
const attempts = (room) => walkCard(room.feed, 'next').querySelector('[data-live-episode-history]').children.map(node => node.dataset.episodeTask);

test('a break he continued stays in Main with its silent outcome, at a rest and on his return; a lone silent work leaves', async (t) => {
    const room = await openRoom(t, [said(1), ...broke()], { tasks: { '/api/tasks/broke': { task_id: 'broke', status: 'failed', ...CONTINUED } } });
    assert.deepEqual(room.rows(), [1, 'broke']);
    await room.emit('log', { data: { type: 'owner_continue_admitted', task_id: 'next', predecessor_task_id: 'broke', ts: at(3) } });
    for (const row of [...next(3), ...run('lone', 4, PLACE)]) await room.emit('chat', live(row));
    assert.deepEqual(room.cards(), ['next', 'lone']);
    for (const id of ['next', 'lone']) await room.pass(id);
    assert.deepEqual([room.rows(), attempts(room)], [[1, 'next'], ['broke']]);
    await room.away();
    assert.deepEqual([room.rows(), attempts(room)], [[1, 'next'], ['broke']]);
});

for (const requester of ['owner', 'ouroboros']) test(`a page of history: a break ${requester} continued stands with its silent outcome`, async (t) => {
    const room = await openRoom(t, [said(1), ...broke(CONTINUED), ...next(3, requester), ...run('lone', 4, PLACE), said(5)]);
    assert.deepEqual([room.rows(), attempts(room)], [[1, 'next', 5], ['broke']]);
    await room.pass('next');
    await room.instance.refreshHistory({ revision: 2 });
    await room.settle();
    assert.deepEqual([room.rows(), attempts(room)], [[1, 'next', 5], ['broke']]);
});

test('a break on an older page brings its silent outcome with it, at its own place', async (t) => {
    const room = await openRoom(t, [...next(30), said(40)], { next: 'p1', pages: {
        p1: { messages: [said(1), ...broke(CONTINUED), said(3)], page_cursor: 'p1', next_cursor: null } } });
    assert.deepEqual(room.rows(), [40]);
    await room.older();
    assert.deepEqual([room.rows(), attempts(room)], [[1, 'next', 3, 40], ['broke']]);
});

// A skill review can go on after the work that asked for it has ended (skill_review_runner.py).
const reviewed = (minute, status) => stored(minute, 7, { task_id: 'skill_lifecycle_review_alpha_job-1', role: 'system',
    system_type: 'skill_lifecycle', is_progress: true, text: 'Skill review', progress_meta: { lifecycle: { kind: 'review', status,
        target: 'alpha', job_id: 'job-1', group_id: 'task:wake:alpha', presentation_owner_task_id: 'wake' } } });

test('a review begun after a silent work left brings its card back and keeps it until the review closes', async (t) => {
    const room = await openRoom(t, [said(1), ...run('wake', 2, { initiator: 'consciousness' }), said(3)]);
    assert.deepEqual(room.rows(), [1, 3]);
    await room.emit('chat', live(reviewed(4, 'running')));
    assert.deepEqual(room.rows(), [1, 'wake', 3], 'at its place');
    await room.pass('wake');
    await room.away();
    assert.deepEqual(room.rows(), [1, 'wake', 3]);
    await room.emit('chat', live(reviewed(5, 'succeeded')));
    await room.pass('wake');
    assert.deepEqual(room.rows(), [1, 3], 'a review closed clean holds nothing');
});

for (const [status, rows] of [['running', [1, 'wake', 4]], ['queued', [1, 'wake', 4]], ['succeeded', [1, 4]]]) {
    test(`a page of history: a silent work whose review is ${status}`, async (t) => {
        const room = await openRoom(t, [said(1), ...run('wake', 2, { initiator: 'consciousness' }), reviewed(3, status), said(4)]);
        assert.deepEqual(room.rows(), rows);
    });
}

const night = [31, 32, 33].map(minute => run(`w${minute}`, minute, { initiator: 'consciousness' }));
for (const [page, newest, older] of [
    ['whole works', [], { messages: night.flat() }],
    ['what they said while they ran', night.map(([, end]) => end), { messages: night.map(([start]) => start), coverage: { spans: { chat: null } } }],
]) test(`older history of silent work only, a page of ${page}, is walked past to the next message`, async (t) => {
    const room = await openRoom(t, [...newest, said(40)], { next: 'p1', pages: {
        p1: { ...older, page_cursor: 'p1', next_cursor: 'p2' }, p2: { messages: [said(20)], page_cursor: 'p2', next_cursor: null },
    } });
    await room.older();
    assert.deepEqual(room.calls, ['p1', 'p2'], 'one press');
    assert.deepEqual(room.rows(), [20, 40]);
});
