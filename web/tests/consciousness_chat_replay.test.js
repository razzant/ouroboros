import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { fullText } from '../modules/text_fit.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
const fixture = JSON.parse(readFileSync(new URL('./fixtures/consciousness_contract.json', import.meta.url), 'utf8'));

// The cards of quiet runs are read in a Project's room: Main keeps none of them (task_origin.test.js).
const ROOM = 4132;

async function replay(history, check) {
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, ...structuredClone(history) } : {} }));
    const handlers = new Map();
    const ws = { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} };
    let instance, generation = 0;
    const stateSnapshots = { begin: () => ({ generation: ++generation, requestedAt: Date.now() }),
        gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} };
    try {
        instance = createChatInstance({ ws, state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
            updateUnreadBadge() {}, stateSnapshots, chatId: ROOM, idPrefix: 'chat', mountEl: mount, asPanel: true });
        await instance.refreshHistory({ revision: 1 });
        await new Promise(resolve => setTimeout(resolve, 0));
        await check(document.byId.get('chat-messages'), handlers, instance);
    } finally { instance?.destroy(); restoreDom(prior); }
}
const card = (feed, id) => walkCard(feed, id);
const text = (node) => [node.textContent, node.innerHTML, ...(node.children || []).map(text)].join(' ');

test('terminal-only producer history keeps quiet truth without a progress row', async () => {
    for (const [index, history] of fixture.terminal_only_history.entries()) {
        assert.ok(history.messages.every(row => !row.is_progress));
        await replay(history, feed => {
            const root = card(feed, '214a31b6');
            assert.ok(root);
            assert.equal(text(root).includes('Done · no message'), index === 0);
        });
    }
});

test('checkpoint-only history applies the admission title, with no fabricated title when absent', async () => {
    for (const named of [true, false]) {
        const history = structuredClone(fixture.running_history);
        assert.ok(history.messages.length > 0 && history.messages.every(row => row.is_progress));
        if (!named) for (const row of history.messages) delete row.suggested_name;
        await replay(history, feed => {
            const root = card(feed, 'w-running');
            assert.ok(root);
            assert.equal(text(root).includes('Own time'), named);
        });
    }
});

test('the authored summary is the first Details fact on replay, absent on older wakes', async () => {
    for (const messages of [fixture.history.messages, [...fixture.history.messages].reverse()]) await replay({ ...fixture.history, messages }, feed => {
        const named = card(feed, 'w-summary'), old = card(feed, '214a31b6');
        const summary = fixture.consciousness.recent_wakes.find(row => row.task_id === 'w-summary').summary;
        const findFacts = (node) => Object.hasOwn(node?.dataset || {}, 'liveFacts') ? node : (node?.children || []).map(findFacts).find(Boolean);
        const facts = findFacts(named);
        assert.ok(facts, 'the actual card Details facts');
        assert.match(facts.innerHTML, /^<div\b[^>]*\bdata-live-fact-key="wake"[^>]*><dt>In its words<\/dt>/);
        assert.ok(facts.innerHTML.includes(`<span data-i18n-authored>${summary}</span>`));
        assert.doesNotMatch(text(old), /In its words/);
    });
});

test('live terminal frames add and clear the authored summary through card facts', async () => {
    await replay(fixture.running_history, (feed, handlers) => {
        const send = (summary) => handlers.get('log')({ chat_id: ROOM, data: { type: 'task_done',
            task_id: 'w-running', status: 'completed', wake_summary: summary, quiet_effective: true,
            ts: '2026-10-24T08:00:00+00:00' } });
        send('Kept my own words.');
        assert.match(card(feed, 'w-running').querySelector('[data-live-facts]').innerHTML, /In its words/);
        assert.match(card(feed, 'w-running').querySelector('[data-live-facts]').innerHTML, /data-i18n-authored>Kept my own words/);
        send(null);
        assert.doesNotMatch(card(feed, 'w-running').querySelector('[data-live-facts]').innerHTML, /In its words/);
    });
});

// A self-started run says what it did: a schedule-born root keeps the schedule's name as its title and
// shows its sentence as the line under it; a wake's sentence is its title alone. Live and replay meet in one place.
const SENTENCE = 'Checked the disk: 30 GiB free, 30 less than last night; the cause is still unknown.';
const AT = '2026-10-28T06:39:00+00:00';
const checkpoint = (task_id, extra = {}) => {
    const row = { ...structuredClone(fixture.running_history.messages[0]), task_id, ts: '2026-10-28T06:30:00+00:00', ...extra };
    delete row.suggested_name; if (!extra.initiator) delete row.initiator;
    return row;
};
const terminal = (task_id, words = {}) => ({ role: 'system', system_type: 'task_summary', summary_kind: 'terminal_root_projection',
    task_id, chat_id: ROOM, ts: AT, text: 'Done · no message', status: 'completed', outcome_phase: 'done', outcome_final: true,
    outcome_authority: 'canonical_task_result_after_finalization', wake_silent: true, quiet_effective: true, ...words });
const evidence = (task_id, words = {}) => ({ role: 'system', system_type: 'task_summary', summary_kind: 'terminal_root_projection',
    task_id, chat_id: ROOM, ts: AT, text: '', is_progress: false, wake_silent: true, quiet_effective: true,
    historical_terminal: { status: 'completed', phase: 'done', ts: AT, wake_silent: true, quiet_effective: true }, ...words });
const named = { suggested_name: 'Daily check', schedule_name: 'Daily check' };
const find = (node, test) => (test(node) ? node : (node?.children || []).map((child) => find(child, test)).find(Boolean));
const view = (feed, id) => {
    const root = card(feed, id);
    return { title: find(root, (n) => n.classList?.contains('chat-live-title'))?.textContent || '',
        line: fullText(find(root, (n) => Object.hasOwn(n?.dataset || {}, 'liveActivity'))),
        facts: find(root, (n) => Object.hasOwn(n?.dataset || {}, 'liveFacts'))?.innerHTML || '' };
};

test('replay: a quiet schedule run is titled by its schedule and says what it did under that title', async () => {
    for (const row of [terminal('s1', { ...named, wake_summary: SENTENCE }), evidence('s1', { ...named, wake_summary: SENTENCE })]) {
        await replay({ messages: [checkpoint('s1'), row], window: { complete: true } }, (feed) => {
            const seen = view(feed, 's1');
            assert.equal(seen.title, 'Daily check', 'the authored name from the terminal row or its evidence');
            assert.equal(seen.line, SENTENCE, 'the sentence is the line under the title');
            assert.match(seen.facts, /^<div\b[^>]*\bdata-live-fact-key="wake"[^>]*><dt>In its words<\/dt><dd><span data-i18n-authored>Checked the disk/);
            assert.match(seen.facts, /<dt>Started by<\/dt><dd>Schedule · <span data-i18n-authored>Daily check<\/span><\/dd>/);
        });
    }
    // Without the sentence nothing is invented; without the name the ended card stays Task activity.
    await replay({ messages: [checkpoint('s2'), terminal('s2', named)], window: { complete: true } }, (feed) => {
        const seen = view(feed, 's2');
        assert.equal(seen.title, 'Daily check');
        assert.notEqual(seen.line, SENTENCE);
        assert.doesNotMatch(seen.facts, /In its words/);
        assert.match(seen.facts, /<dt>Started by<\/dt><dd>Schedule · <span data-i18n-authored>Daily check<\/span><\/dd>/);
    });
    await replay({ messages: [checkpoint('s3'), evidence('s3', { schedule_name: 'Daily check', wake_summary: SENTENCE })], window: { complete: true } }, (feed) => {
        assert.equal(view(feed, 's3').title, 'Task activity');
        assert.equal(view(feed, 's3').line, SENTENCE);
    });
});

test('replay keeps the sentence when history stamps completion on progress before the summary', async () => {
    for (const row of [terminal('stamped', { ...named, wake_summary: SENTENCE }),
        evidence('stamped', { ...named, wake_summary: SENTENCE })]) {
        const progress = checkpoint('stamped', { ...named, task_terminal_status: 'completed',
            text: 'Checking the disk and the gateway.', outcome_phase: 'done', outcome_final: true });
        delete progress.task_phase;
        // The fixture's running checkpoint is its task's outcome carrier (no summary on its page); beside a summary
        // the producer gives that truth to the summary and stamps the progress row with status alone.
        delete progress.outcome_axes; delete progress.reason_code;
        assert.ok(!Object.hasOwn(progress, 'wake_summary') && !Object.hasOwn(row, 'task_terminal_status'));
        await replay({ messages: [progress, row], window: { complete: true } }, feed => {
            assert.equal(view(feed, 'stamped').title, 'Daily check');
            assert.equal(view(feed, 'stamped').line, SENTENCE, 'a history status stamp does not replace the task summary');
            assert.ok(view(feed, 'stamped').facts.includes(SENTENCE));
        });
    }
});

test('the task own terminal carriers clear an absent sentence even in the same attempt', async () => {
    for (const source of ['task_done', 'task_summary']) {
        await replay({ messages: [checkpoint('cleared'), terminal('cleared', { ...named, wake_summary: SENTENCE })],
            window: { complete: true } }, (feed, handlers) => {
            assert.equal(view(feed, 'cleared').line, SENTENCE);
            if (source === 'task_done') handlers.get('log')({ chat_id: ROOM, data: {
                type: 'task_done', task_id: 'cleared', status: 'completed', task_terminal_status: 'completed', ts: AT } });
            else handlers.get('chat')(terminal('cleared', named));
            assert.notEqual(view(feed, 'cleared').line, SENTENCE);
            assert.ok(!view(feed, 'cleared').facts.includes(SENTENCE));
        });
    }
});

// A wake's narration as the live path sends it and history replays it: the words after the mark are its line.
const narration = (task_id, words, extra = {}) => ({ task_id, chat_id: ROOM, ts: '2026-10-28T06:30:00+00:00', role: 'assistant',
    is_progress: true, narration: true, text: `💬 ${words}`, content: `💬 ${words}`, ...extra });

test('replay and live: a wake whose sentence is its title shows that sentence alone, no older narration under it', async () => {
    const wake = narration('w1', 'Reading the rooms', { initiator: 'consciousness', suggested_name: 'Own time' });
    await replay({ messages: [wake, terminal('w1', { suggested_name: SENTENCE, wake_summary: SENTENCE, initiator: 'consciousness' })], window: { complete: true } }, (feed) => {
        const seen = view(feed, 'w1');
        assert.equal(seen.title, SENTENCE);
        assert.equal(seen.line, '', 'the title already says the sentence; the earlier narration stays in Details');
        assert.match(seen.facts, /<dt>Started by<\/dt><dd>Consciousness<\/dd>/);
    });
    // The saved shape: every row names the card, the last (legacy, unmarked) narration carries the outcome and sentence.
    const long = 'Weighing whether a body edit — "after merge" — asks anything of me; it **does not**. '.repeat(60);
    const ended = { initiator: 'consciousness', suggested_name: SENTENCE, task_terminal_status: 'completed', outcome_phase: 'done',
        outcome_final: true, outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } }, wake_summary: SENTENCE,
        _is_direct_chat: true, tool_calls: 2, ts: AT };
    const saved = [narration('w2', 'Reading the rooms', { initiator: 'consciousness', suggested_name: SENTENCE }), narration('w2', long, ended)];
    await replay({ messages: saved, window: { complete: true } }, (feed) => {
        const seen = view(feed, 'w2');
        assert.equal(seen.title, SENTENCE);
        assert.equal(seen.line, '', 'a reload does not resurrect the long narration under the summary');
    });
    await replay({ messages: [], window: { complete: true } }, (feed, handlers) => {
        handlers.get('chat')(wake);
        handlers.get('log')({ chat_id: ROOM, data: { type: 'task_done', task_id: 'w1', status: 'completed', wake_summary: SENTENCE,
            wake_silent: true, quiet_effective: true, initiator: 'consciousness', ts: AT } });
        handlers.get('task_named')({ task_id: 'w1', suggested_name: SENTENCE });  // _wake_finished names the card after task_done
        const seen = view(feed, 'w1');
        assert.equal(seen.title, SENTENCE);
        assert.equal(seen.line, '');
    });
    await replay({ messages: [checkpoint('o1'), terminal('o1', { suggested_name: 'Owner work', quiet_effective: false, wake_silent: false })], window: { complete: true } }, (feed) => {
        assert.doesNotMatch(view(feed, 'o1').facts, /Started by/);
    });
});

test('a host cause that holds the line is not hidden by the sentence', async () => {
    const stopped = terminal('c1', { ...named, wake_summary: SENTENCE, status: 'cancelled', outcome_phase: 'cancelled',
        reason_code: 'author_stop', quiet_effective: false, text: 'Stopped' });
    await replay({ messages: [checkpoint('c1'), stopped], window: { complete: true } }, (feed) => {
        const seen = view(feed, 'c1');
        assert.equal(seen.title, 'Daily check');
        assert.match(seen.line, /^Ouroboros stopped with unfinished work/);
        assert.match(seen.facts, /In its words/);
    });
});

test('live: the terminal frame of a quiet schedule run names the card and puts its sentence under the name', async () => {
    await replay({ messages: [], window: { complete: true } }, (feed, handlers) => {
        handlers.get('chat')({ chat_id: ROOM, ts: '2026-10-28T06:30:00+00:00', task_id: 'l1', role: 'assistant', is_progress: true,
            text: '💬 Reading the disk', content: '💬 Reading the disk', suggested_name: 'Daily check' });
        assert.equal(view(feed, 'l1').title, 'Daily check');
        handlers.get('chat')(terminal('l1', { ...named, wake_summary: SENTENCE }));
        const seen = view(feed, 'l1');
        assert.equal(seen.title, 'Daily check');
        assert.equal(seen.line, SENTENCE, 'the run\'s own words replace its last narration once it ends');
        assert.match(seen.facts, /<dt>Started by<\/dt><dd>Schedule · <span data-i18n-authored>Daily check<\/span><\/dd>/);
    });
});

test('replay: a page whose terminal row lies beyond it settles the card from its last progress row\'s terminal truth', async () => {
    // The history producer stamps the retained result's terminal truth on the window's last progress row.
    const stamped = { ...checkpoint('p1'), task_terminal_status: 'completed', outcome_phase: 'done', outcome_final: true,
        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } }, ...named, wake_summary: SENTENCE };
    delete stamped.task_phase;
    await replay({ messages: [stamped], window: { complete: true } }, (feed) => {
        const seen = view(feed, 'p1');
        assert.equal(seen.title, 'Daily check');
        assert.equal(seen.line, SENTENCE);
        assert.match(seen.facts, /^<div\b[^>]*\bdata-live-fact-key="wake"[^>]*><dt>In its words<\/dt>/);
        assert.match(seen.facts, /<dt>Started by<\/dt><dd>Schedule · <span data-i18n-authored>Daily check<\/span><\/dd>/);
    });
});

test('live: the supervisor\'s task_done names the origin without waiting for a history read', async () => {
    await replay({ messages: [], window: { complete: true } }, (feed, handlers) => {
        handlers.get('chat')(narration('l2', 'Reading the disk', { suggested_name: 'Daily check' }));
        assert.doesNotMatch(view(feed, 'l2').facts, /Started by/);
        handlers.get('log')({ chat_id: ROOM, data: { type: 'task_done', task_id: 'l2', status: 'completed', wake_summary: SENTENCE,
            schedule_name: 'Daily check', wake_silent: true, quiet_effective: true, ts: AT } });
        const seen = view(feed, 'l2');
        assert.equal(seen.title, 'Daily check');
        assert.equal(seen.line, SENTENCE);
        assert.match(seen.facts, /<dt>Started by<\/dt><dd>Schedule · <span data-i18n-authored>Daily check<\/span><\/dd>/);
    });
});


test('an ordinary root says its closing sentence once; a held cause keeps the sentence in Details', async () => {
    const done = (objective, execution) => ({ outcome_axes: { lifecycle: { status: 'completed' },
        execution: { status: 'ok', ...execution }, objective: { status: 'pass', ...objective } } });
    for (const [held, ending] of [
        [false, {}],
        // A fact that asks nothing of a person takes no line (owner 24.12, A); a real limitation of a Done does.
        [false, done({ warnings: ['receipt_absent'] })],
        [true, done({}, { plan_review: 'awaiting' })],
        [true, { status: 'cancelled', outcome_phase: 'cancelled', reason_code: 'author_stop' }],
    ]) {
        const row = terminal('o-summary', { suggested_name: 'Owner work', wake_summary: SENTENCE, quiet_effective: false, ...ending });
        await replay({ messages: [checkpoint('o-summary'), row], window: { complete: true } }, feed => {
            const seen = view(feed, 'o-summary');
            assert.equal(seen.facts.includes('In its words'), held);
            if (!held) assert.equal(seen.line, SENTENCE);
            else assert.notEqual(seen.line, SENTENCE);
        });
    }
});

for (const [type, status] of [['task_started', 'running'], ['task_done', 'completed']]) test(`a new attempt clears its previous sentence (${type})`, async () => {
    await replay({ messages: [checkpoint('retry'), terminal('retry', { suggested_name: 'Owner work', wake_summary: SENTENCE,
        task_attempt: 1 })], window: { complete: true } }, (feed, handlers) => {
        assert.equal(view(feed, 'retry').line, SENTENCE);
        handlers.get('log')({ chat_id: ROOM, data: { type: 'task_metrics_event', task_id: 'retry', rounds: 2 } });
        assert.equal(view(feed, 'retry').line, SENTENCE, 'a partial same-attempt update does not erase the sentence');
        handlers.get('log')({ chat_id: ROOM, data: { type, task_id: 'retry', status,
            task_attempt: 2, ts: '2026-10-28T07:00:00+00:00' } });
        assert.notEqual(view(feed, 'retry').line, SENTENCE);
        assert.ok(!view(feed, 'retry').facts.includes(SENTENCE));
    });
});
