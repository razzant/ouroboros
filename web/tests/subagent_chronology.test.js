import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { directSubagentNodes, partitionChronologicalRuns } from '../modules/chat_live_timeline.js';
import { createTimelineAnchors } from '../modules/chat_render_batch.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const ROOT = 'syn-chrono-root';

function createRoom({ chatId = 1, projectId = '', idPrefix = 'chat', asPanel = false, pages = null, prefs = null } = {}) {
    const pageMap = pages || (() => ({ messages: [], window: { complete: true }, has_more: false, page_cursor: 'page:0', next_cursor: null }));
    const env = installDom(async (url) => {
        if (String(url).startsWith('/api/ui/preferences')) {
            const body = typeof prefs === 'function' ? prefs() : (prefs || {});
            return { ok: true, json: async () => body };
        }
        if (String(url).startsWith('/api/chat/history')) {
            const cursor = new URL(url, 'http://local').searchParams.get('cursor');
            const body = typeof pageMap === 'function' ? pageMap(cursor) : pageMap;
            return {
                ok: true,
                json: async () => ({
                    profile_scope: PREVIEW_SCOPE,
                    page_cursor: cursor || 'page:0',
                    next_cursor: null,
                    has_more: false,
                    window: { complete: true },
                    ...body,
                }),
            };
        }
        return {
            ok: true,
            json: async () => ({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }),
        };
    });
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: {
            on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
            isConnected: () => true,
            send() { return { status: 'sent', clientMessageId: 'cm-syn-1' }; },
        },
        state: { activePage: 'chat', projectChatIds: new Set(asPanel ? [chatId] : []), unreadCount: 0 },
        updateUnreadBadge() {},
        chatId,
        projectId,
        idPrefix,
        mountEl: env.mount,
        asPanel,
        stateSnapshots: {
            begin: () => ({ generation: ++generation, requestedAt: Date.now() }),
            gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true,
            apply() {},
            fail() {},
            latest: () => null,
        },
    });
    const messages = env.mount.querySelector(`[id="${idPrefix}-messages"]`);
    const input = env.mount.querySelector(`[id="${idPrefix}-input"]`);
    const emit = (channel, payload) => handlers.get(channel)?.({ chat_id: chatId, ...payload });
    const seedCensus = (activities, works = []) => instance.hydrateStateSnapshot({
        supervisor_ready: true,
        active_chat_activities_complete: true,
        active_chat_activities: activities.map((a) => ({ chat_id: chatId, kind: 'managed_task', ...a })),
        works,
        works_complete: true,
    });
    return {
        env,
        instance,
        messages,
        input,
        emit,
        seedCensus,
        card: (id) => walkCard(messages, id),
        async loadOlder() {
            const btn = messages.querySelector('.chat-load-older')?.querySelector('.chat-load-older-btn');
            assert.ok(btn, 'Load older button exists');
            for (const fn of btn.listeners.get('click') || []) await fn({ target: btn });
        },
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

function subagentRow({
    chatId = 1,
    id,
    parent = ROOT,
    root = ROOT,
    role = 'researcher',
    event = 'running',
    content = 'Working on slice',
    ts,
    route = 'claude=claude-opus-5-5',
    extra = {},
}) {
    return {
        chat_id: chatId,
        role: 'system',
        is_progress: true,
        task_id: id,
        subagent_task_id: id,
        parent_task_id: parent,
        root_task_id: root,
        delegation_role: 'subagent',
        subagent_role: role,
        subagent_event: event,
        content,
        text: content,
        ts,
        executor_route: route,
        requested_executor_route: { kind: 'agent_session', target_id: route },
        ...extra,
    };
}

/** Summarize visible top-level transcript items in feed DOM order. */
function transcriptOutline(messages) {
    const out = [];
    for (const node of messages.children) {
        if (node.hidden) continue;
        if (node.classList.contains('chat-load-older') || node.classList.contains('chat-empty-welcome')
            || node.classList.contains('typing-bubble')) continue;
        if (node.classList.contains('chat-subagents-run')) {
            const kids = directSubagentNodes(node).map((k) => k.dataset.taskId);
            out.push({ kind: 'run', parent: node.dataset.subagentsFor, kids, node });
            continue;
        }
        if (node.classList.contains('chat-live-card')) {
            const inlineEl = node.children.find((c) => c.classList?.contains('chat-subagents'));
            const kids = inlineEl ? directSubagentNodes(inlineEl).map((k) => k.dataset.taskId) : [];
            out.push({
                kind: node.classList.contains('subagent') ? 'orphan' : 'card',
                taskId: node.dataset.taskId,
                kids,
                node,
            });
            continue;
        }
        if (node.classList.contains('chat-bubble')) {
            const body = node.querySelector('.message');
            const html = String(body?.innerHTML || node.innerHTML || '');
            const textMatch = html.match(/<div class="message[^"]*"[^>]*>([\s\S]*?)<\/div>/);
            const raw = (body?.textContent?.trim()
                || (textMatch ? textMatch[1] : html).replace(/<[^>]+>/g, '').trim());
            out.push({ kind: 'bubble', role: node.classList.contains('user') ? 'user' : 'assistant', text: raw, node });
        }
    }
    return out;
}

test('Main and Project: A -> human-visible message -> B renders in chronological order with separate collapsible groups, avatars, and Details', () => {
    for (const roomOpts of [
        { chatId: 1, asPanel: false, idPrefix: 'chat' },
        { chatId: 42, projectId: 'proj-syn-chrono', asPanel: true, idPrefix: 'pchat-chrono' },
    ]) {
        const room = createRoom(roomOpts);
        try {
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
                content: 'Starting phase one investigation', ts: '2026-12-06T10:00:00Z',
            });
            room.emit('chat', subagentRow({
                chatId: roomOpts.chatId, id: 'syn-a1', role: 'schema-audit', event: 'running',
                content: 'Scanning schema', ts: '2026-12-06T10:00:05Z', route: 'claude=claude-opus-5-5',
            }));
            room.emit('chat', subagentRow({
                chatId: roomOpts.chatId, id: 'syn-a2', role: 'route-check', event: 'running',
                content: 'Checking routes', ts: '2026-12-06T10:00:08Z', route: 'codex=gpt-5.5',
            }));

            // Mid-work human-visible message from the root task.
            room.emit('chat', {
                role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
                content: 'Phase one findings are ready; launching verification now.',
                ts: '2026-12-06T10:00:15Z',
            });

            // Second wave of launches AFTER the mid-work message.
            room.emit('chat', subagentRow({
                chatId: roomOpts.chatId, id: 'syn-b1', role: 'diff-verify', event: 'running',
                content: 'Verifying patch', ts: '2026-12-06T10:00:20Z', route: 'agy=gemini-4',
            }));
            room.emit('chat', subagentRow({
                chatId: roomOpts.chatId, id: 'syn-b2', role: 'test-sweep', event: 'completed',
                content: 'Tests passed', ts: '2026-12-06T10:00:22Z', route: 'claude=claude-opus-5-5',
                extra: { status: 'completed', result: 'All synthetic assertions passed.' },
            }));

            // Final assistant reply after wave B.
            room.emit('chat', {
                role: 'assistant', is_progress: false, system_type: '', task_id: ROOT,
                content: 'Everything verified end to end.',
                ts: '2026-12-06T10:00:35Z',
            });

            const outline = transcriptOutline(room.messages);
            assert.deepEqual(
                outline.map((item) => (item.kind === 'card'
                    ? ['card', item.taskId, item.kids]
                    : item.kind === 'run'
                        ? ['run', item.parent, item.kids]
                        : ['bubble', item.text])),
                [
                    ['card', ROOT, ['syn-a1', 'syn-a2']],
                    ['bubble', 'Phase one findings are ready; launching verification now.'],
                    ['run', ROOT, ['syn-b1', 'syn-b2']],
                    ['bubble', 'Everything verified end to end.'],
                ],
                `room ${roomOpts.chatId}: exact A -> mid-work message -> B -> final order`,
            );

            // Both groups start collapsed behind their own toggle buttons with accurate counts, status, and provider marks.
            const rootCard = outline[0].node;
            const inlineGroup = rootCard.children.find((n) => n.classList?.contains('chat-subagents'));
            const feedRun = outline[2].node;
            assert.equal(inlineGroup.dataset.groupExpanded, '0');
            assert.equal(feedRun.dataset.groupExpanded, '0');
            assert.equal(inlineGroup.dataset.subagentCount, '2');
            assert.equal(feedRun.dataset.subagentCount, '2');
            assert.equal(inlineGroup.querySelector('[data-subagents-count]').textContent, '2 subagents');
            assert.equal(inlineGroup.querySelector('.chat-subagents-status-text').textContent, '2 Working');
            assert.equal(feedRun.querySelector('[data-subagents-count]').textContent, '2 subagents');
            assert.equal(feedRun.querySelector('.chat-subagents-status-text').textContent, '1 Working · 1 Done');
            assert.match(inlineGroup.querySelector('.chat-subagents-avatars').innerHTML, /t3-claude\.svg/);
            assert.match(inlineGroup.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
            assert.match(feedRun.querySelector('.chat-subagents-avatars').innerHTML, /t3-antigravity\.png/);
            assert.match(feedRun.querySelector('.chat-subagents-avatars').innerHTML, /t3-claude\.svg/);
            // Root Details count truthfully counts all 4 direct children across inline + split runs.
            const rootCount = rootCard.querySelector('[data-live-count]');
            assert.equal(rootCount.hidden, false);
            assert.equal(rootCount.textContent, '4 children');
            assert.equal(rootCard.dataset.children, '1', 'local data-children flag stays set while inline children exist');

            // Feed-level run toggle expands independently, preserves focus and button identity, and opens child Details cleanly.
            const runBtn = feedRun.querySelector('[data-subagents-toggle]');
            runBtn.focus();
            runBtn.click();
            assert.equal(feedRun.dataset.groupExpanded, '1');
            assert.equal(inlineGroup.dataset.groupExpanded, '0', 'expanding wave B leaves wave A collapsed');
            assert.equal(document.activeElement, runBtn);

            const b1 = room.card('syn-b1');
            const b2 = room.card('syn-b2');
            assert.equal(b1.querySelector('[data-turn-into-project]'), null, 'split child still has no root conversion control');
            b2.querySelector('[data-live-disclosure]').click();
            assert.equal(b2.dataset.expanded, '1');
            assert.equal(b1.dataset.expanded, '0');

            // Later status updates on A1 (after M1 and B) MUST NOT move A1 after M1 or lose B's expansion/focus.
            room.emit('chat', subagentRow({
                chatId: roomOpts.chatId, id: 'syn-a1', role: 'schema-audit', event: 'completed',
                content: 'Schema audit done', ts: '2026-12-06T10:00:40Z', route: 'claude=claude-opus-5-5',
                extra: { status: 'completed', result: 'No schema issues.' },
            }));
            room.emit('log', {
                data: {
                    type: 'task_done', task_id: 'syn-a1', chat_id: roomOpts.chatId,
                    status: 'completed', ts: '2026-12-06T10:00:41Z',
                },
            });
            const afterUpdate = transcriptOutline(room.messages);
            assert.deepEqual(
                afterUpdate.map((item) => (item.kind === 'card' ? ['card', item.kids]
                    : item.kind === 'run' ? ['run', item.kids] : ['bubble', item.text])),
                [
                    ['card', ['syn-a1', 'syn-a2']],
                    ['bubble', 'Phase one findings are ready; launching verification now.'],
                    ['run', ['syn-b1', 'syn-b2']],
                    ['bubble', 'Everything verified end to end.'],
                ],
                'late status updates on A1 preserve original launch ordering across M1',
            );
            assert.equal(inlineGroup.querySelector('.chat-subagents-status-text').textContent, '1 Done · 1 Working');
            assert.equal(feedRun.querySelector('[data-subagents-toggle]'), runBtn, 'feed run toggle patched in place');
            assert.equal(feedRun.dataset.groupExpanded, '1');
            assert.equal(document.activeElement, runBtn);
        } finally {
            room.close();
        }
    }
});

test('owner message, System notice, and pre-launch assistant speech each split subagent launch groups', () => {
    const room = createRoom({ chatId: 42, projectId: 'proj-splits', asPanel: true, idPrefix: 'pchat-splits' });
    try {
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Starting coordinated run', ts: '2026-12-06T11:00:00Z',
        });
        // Root speaks BEFORE any subagent launch.
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Opening note before any helper runs.', ts: '2026-12-06T11:00:05Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-s1', role: 'first', event: 'running', ts: '2026-12-06T11:00:10Z',
        }));
        // Owner message intervenes.
        room.emit('chat', {
            role: 'user', client_message_id: 'owner-mid-1', sender_session_id: 'other-tab',
            content: 'Also check edge cases please.', ts: '2026-12-06T11:00:15Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-s2', role: 'second', event: 'running', ts: '2026-12-06T11:00:20Z',
        }));
        // System notice intervenes.
        room.emit('chat', {
            role: 'system', is_progress: false, system_type: 'steer_not_delivered', task_id: ROOT,
            content: 'Notice between launches.', ts: '2026-12-06T11:00:25Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-s3', role: 'third', event: 'running', ts: '2026-12-06T11:00:30Z',
        }));

        const outline = transcriptOutline(room.messages);
        assert.deepEqual(
            outline.map((item) => (item.kind === 'card' ? ['card', item.kids]
                : item.kind === 'run' ? ['run', item.kids] : ['bubble', item.text])),
            [
                ['card', []],
                ['bubble', 'Opening note before any helper runs.'],
                ['run', ['syn-s1']],
                ['bubble', 'Also check edge cases please.'],
                ['run', ['syn-s2']],
                ['bubble', 'Notice between launches.'],
                ['run', ['syn-s3']],
            ],
        );
        const rootCard = room.card(ROOT);
        assert.equal(rootCard.querySelector('[data-subagents-toggle]'), null, 'parent with no inline children has no stale toggle');
        const rootCount = rootCard.querySelector('[data-live-count]');
        assert.equal(rootCount.hidden, false, 'root Details count stays visible when all children live in split runs');
        assert.equal(rootCount.textContent, '3 children', 'root Details count sums all direct children across split runs');
        assert.equal(rootCard.dataset.children, undefined, 'local data-children layout flag stays unset without inline children');
        for (const runItem of outline.filter((item) => item.kind === 'run')) {
            assert.equal(runItem.node.dataset.subagentCount, '1');
            assert.equal(runItem.node.querySelector('[data-subagents-count]').textContent, '1 subagent');
        }
    } finally {
        room.close();
    }
});

test('concurrent parents never merge launches and another parent launch splits non-adjacent runs', () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'root-1',
            content: 'Root one active', ts: '2026-12-06T12:00:00Z',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'root-2',
            content: 'Root two active', ts: '2026-12-06T12:00:02Z',
        });
        room.emit('chat', subagentRow({
            id: 'r1-a', parent: 'root-1', root: 'root-1', role: 'alpha', ts: '2026-12-06T12:00:05Z',
        }));
        room.emit('chat', subagentRow({
            id: 'r2-x', parent: 'root-2', root: 'root-2', role: 'beta', ts: '2026-12-06T12:00:08Z',
        }));
        room.emit('chat', subagentRow({
            id: 'r1-b', parent: 'root-1', root: 'root-1', role: 'gamma', ts: '2026-12-06T12:00:10Z',
        }));
        room.emit('chat', subagentRow({
            id: 'r1-c', parent: 'root-1', root: 'root-1', role: 'delta', ts: '2026-12-06T12:00:12Z',
        }));

        const outline = transcriptOutline(room.messages);
        assert.deepEqual(
            outline.map((item) => (item.kind === 'card'
                ? ['card', item.taskId, item.kids]
                : ['run', item.parent, item.kids])),
            [
                ['card', 'root-1', []],
                ['card', 'root-2', []],
                ['run', 'root-1', ['r1-a']],
                ['run', 'root-2', ['r2-x']],
                ['run', 'root-1', ['r1-b', 'r1-c']],
            ],
        );
    } finally {
        room.close();
    }
});

test('reload, history pagination (Load older), and reconnect preserve launch ordering and node identity without guessed timing', async () => {
    const pStart = {
        history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
        role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
        content: 'Coordinating multi-wave check', text: 'Coordinating multi-wave check',
        ts: '2026-12-06T13:00:00Z',
    };
    const aStart = {
        ...subagentRow({ id: 'syn-pa', role: 'wave-a', event: 'scheduled', content: 'Scheduled A', ts: '2026-12-06T13:00:05Z' }),
        history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
    };
    const midMsg = {
        history_id: 'chat:10', history_position: { source: 'chat', offset: 10 },
        role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
        text: 'Mid-work update between A and B.', content: 'Mid-work update between A and B.',
        ts: '2026-12-06T13:00:15Z',
    };
    const bStart = {
        ...subagentRow({ id: 'syn-pb', role: 'wave-b', event: 'scheduled', content: 'Scheduled B', ts: '2026-12-06T13:00:20Z' }),
        history_id: 'progress:3', history_position: { source: 'progress', offset: 3 },
    };
    const bDone = {
        ...subagentRow({
            id: 'syn-pb', role: 'wave-b', event: 'completed', content: 'B finished', ts: '2026-12-06T13:00:25Z',
            extra: { status: 'completed', result: 'B report' },
        }),
        history_id: 'progress:4', history_position: { source: 'progress', offset: 4 },
    };
    const aDone = {
        ...subagentRow({
            id: 'syn-pa', role: 'wave-a', event: 'completed', content: 'A finished late', ts: '2026-12-06T13:00:30Z',
            extra: { status: 'completed', result: 'A report' },
        }),
        history_id: 'progress:5', history_position: { source: 'progress', offset: 5 },
    };
    const finalMsg = {
        history_id: 'chat:20', history_position: { source: 'chat', offset: 20 },
        role: 'assistant', is_progress: false, system_type: '', task_id: ROOT,
        text: 'All waves complete.', content: 'All waves complete.',
        ts: '2026-12-06T13:00:35Z',
    };

    // 1. Fresh reload with full page: A stays before midMsg even though aDone (13:00:30) is after bDone (13:00:25).
    const reloadRoom = createRoom({
        chatId: 42, projectId: 'proj-reload', asPanel: true, idPrefix: 'pchat-reload',
        pages: () => ({ messages: [pStart, aStart, midMsg, bStart, bDone, aDone, finalMsg] }),
    });
    try {
        await reloadRoom.instance.refreshHistory({ revision: 1 });
        assert.deepEqual(
            transcriptOutline(reloadRoom.messages).map((item) => (item.kind === 'card'
                ? ['card', item.kids] : item.kind === 'run' ? ['run', item.kids] : ['bubble', item.text])),
            [
                ['card', ['syn-pa']],
                ['bubble', 'Mid-work update between A and B.'],
                ['run', ['syn-pb']],
                ['bubble', 'All waves complete.'],
            ],
            'reload restores exact launch order despite out-of-order completions',
        );

        // Reconnect replays the same window: keeps node identity, expansion state, and zero duplication.
        const aNode = reloadRoom.card('syn-pa');
        const bNode = reloadRoom.card('syn-pb');
        const runEl = transcriptOutline(reloadRoom.messages)[2].node;
        runEl.querySelector('[data-subagents-toggle]').click();
        assert.equal(runEl.dataset.groupExpanded, '1');

        reloadRoom.emit('open', { previouslyConnected: true });
        await new Promise((resolve) => setTimeout(resolve, 25));
        assert.equal(reloadRoom.card('syn-pa'), aNode, 'A keeps DOM node identity across reconnect');
        assert.equal(reloadRoom.card('syn-pb'), bNode, 'B keeps DOM node identity across reconnect');
        assert.equal(transcriptOutline(reloadRoom.messages)[2].node, runEl, 'feed run keeps DOM node identity');
        assert.equal(runEl.dataset.groupExpanded, '1', 'feed run expansion survives reconnect');
    } finally {
        reloadRoom.close();
    }

    // 2. Paginated history: page 0 holds only completions (after midMsg); Load older brings P + A/B starts.
    const pagedRoom = createRoom({
        chatId: 1, asPanel: false, idPrefix: 'chat',
        pages: (cursor) => (cursor === 'page:1'
            ? { messages: [pStart, aStart, bStart], page_cursor: 'page:1', next_cursor: null, has_more: false }
            : { messages: [midMsg, bDone, aDone, finalMsg], page_cursor: 'page:0', next_cursor: 'page:1', has_more: true }),
    });
    try {
        await pagedRoom.instance.refreshHistory({ revision: 1 });
        // Before Load older: midMsg/finalMsg evidence ROOT, and unseen starts at 13:00:05/13:00:20 are never guessed
        // (B's earliest known row is 13:00:25, A's is 13:00:30 — both after midMsg).
        const aBefore = pagedRoom.card('syn-pa');
        const bBefore = pagedRoom.card('syn-pb');
        assert.deepEqual(
            transcriptOutline(pagedRoom.messages).map((item) => (item.kind === 'card'
                ? ['card', item.kids] : ['bubble', item.text])),
            [
                ['bubble', 'Mid-work update between A and B.'],
                ['card', ['syn-pb', 'syn-pa']],
                ['bubble', 'All waves complete.'],
            ],
            'before Load older, unseen launches are never guessed',
        );

        await pagedRoom.loadOlder();
        assert.equal(pagedRoom.card('syn-pa'), aBefore, 'A keeps its DOM node when older launch row arrives');
        assert.equal(pagedRoom.card('syn-pb'), bBefore, 'B keeps its DOM node when older launch row arrives');
        assert.deepEqual(
            transcriptOutline(pagedRoom.messages).map((item) => (item.kind === 'card'
                ? ['card', item.kids] : item.kind === 'run' ? ['run', item.kids] : ['bubble', item.text])),
            [
                ['card', ['syn-pa']],
                ['bubble', 'Mid-work update between A and B.'],
                ['run', ['syn-pb']],
                ['bubble', 'All waves complete.'],
            ],
            'Load older reanchors A before midMsg and groups B in its chronological run after midMsg',
        );
    } finally {
        pagedRoom.close();
    }
});

test('nested descendants stay inside their split subagent card and exact row reveal opens the feed-level run and nested groups', async () => {
    const leafAddress = 'row:42@2026-12-06T14:00:25Z#leafchrono01';
    const history = [
        {
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', text: 'Root work', ts: '2026-12-06T14:00:00Z',
        },
        {
            ...subagentRow({ chatId: 42, id: 'syn-first', role: 'first', event: 'completed', ts: '2026-12-06T14:00:05Z' }),
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
        {
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            text: 'Intervening progress message', content: 'Intervening progress message', ts: '2026-12-06T14:00:15Z',
        },
        {
            ...subagentRow({ chatId: 42, id: 'syn-mid', role: 'mid-worker', event: 'running', ts: '2026-12-06T14:00:20Z' }),
            history_id: 'progress:3', history_position: { source: 'progress', offset: 3 },
        },
        {
            ...subagentRow({
                chatId: 42, id: 'syn-leaf', parent: 'syn-mid', role: 'leaf-scout', event: 'progress',
                content: 'Leaf finding inside split run', ts: '2026-12-06T14:00:25Z',
                extra: { role: 'assistant', narration: true, row_address: leafAddress },
            }),
            history_id: 'progress:4', history_position: { source: 'progress', offset: 4 },
        },
    ];
    const room = createRoom({
        chatId: 42, projectId: 'proj-nested', asPanel: true, idPrefix: 'pchat-nested',
        pages: () => ({ messages: history }),
    });
    try {
        await room.instance.refreshHistory({ revision: 1 });
        await new Promise((resolve) => setTimeout(resolve, 20));
        const outline = transcriptOutline(room.messages);
        assert.deepEqual(
            outline.map((item) => (item.kind === 'card'
                ? ['card', item.kids] : item.kind === 'run' ? ['run', item.kids] : ['bubble', item.text])),
            [
                ['card', ['syn-first']],
                ['bubble', 'Intervening progress message'],
                ['run', ['syn-mid']],
            ],
        );
        const rootCard = room.card(ROOT);
        const runEl = outline[2].node;
        const midCard = room.card('syn-mid');
        const leafCard = room.card('syn-leaf');
        const midSubagents = midCard.children.find((n) => n.classList?.contains('chat-subagents'));
        assert.equal(leafCard.parentNode, midSubagents, 'grandchild remains nested inside its split child card');
        assert.equal(runEl.dataset.groupExpanded, '0');
        assert.equal(midSubagents.dataset.groupExpanded, '0');
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 children',
            'root counts only its direct children across inline + split runs (not grandchildren)');
        assert.equal(rootCard.dataset.children, '1');
        assert.equal(midCard.querySelector('[data-live-count]').textContent, '1 child');
        assert.equal(midCard.dataset.children, '1');

        await room.instance.revealSource?.(leafAddress);
        assert.equal(runEl.dataset.groupExpanded, '1', 'feed-level run opened for exact reveal');
        assert.equal(midSubagents.dataset.groupExpanded, '1', 'nested grandchild group opened for exact reveal');
        assert.equal(leafCard.dataset.expanded, '1', 'grandchild Details opened for exact reveal');
    } finally {
        room.close();
    }
});

test('scrolled-up reading position and draft stay intact on split arrival; portal hides Main split runs; CSS covers light/dark tokens', async () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        await new Promise((resolve) => setTimeout(resolve, 0));
        const feed = room.messages;
        room.input.value = 'Unsent draft text';
        Object.defineProperty(feed, 'scrollHeight', { get: () => 2200, set() {} });
        feed.clientHeight = 450;

        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work started', ts: '2026-12-06T15:00:00Z',
        });
        room.emit('chat', subagentRow({ id: 'syn-r1', role: 'first', ts: '2026-12-06T15:00:05Z' }));

        // User scrolls up into history.
        feed.listeners.get('wheel')[0]({ type: 'wheel', deltaY: -320, timeStamp: 1000, target: feed });
        feed.scrollTop = 310;
        feed.listeners.get('scroll')[0]();

        // Mid-work message + split subagent arrive while reading above.
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Mid-work reply while user reads above.', ts: '2026-12-06T15:00:15Z',
        });
        room.emit('chat', subagentRow({ id: 'syn-r2', role: 'second', ts: '2026-12-06T15:00:20Z' }));
        assert.equal(feed.scrollTop, 310, 'reading position stays untouched');
        assert.equal(room.input.value, 'Unsent draft text', 'composer draft stays untouched');

        // Re-delivering identical frame preserves run and toggle identity.
        const runEl = transcriptOutline(feed).find((i) => i.kind === 'run').node;
        const btn = runEl.querySelector('[data-subagents-toggle]');
        room.emit('chat', subagentRow({ id: 'syn-r2', role: 'second', ts: '2026-12-06T15:00:20Z' }));
        assert.equal(transcriptOutline(feed).find((i) => i.kind === 'run').node, runEl);
        assert.equal(runEl.querySelector('[data-subagents-toggle]'), btn);

        // Converting the Main work into a Project portal folds its split run back inside the hidden portal.
        room.instance.hydrateStateSnapshot({
            supervisor_ready: true,
            projects: [{ id: 'proj-moved', name: 'Moved Project', chat_id: 99 }],
            task_bindings: { [ROOT]: { project_id: 'proj-moved', chat_id: 99 } },
            active_chat_activities: [],
            active_chat_activities_complete: true,
        });
        assert.equal(feed.children.filter((n) => n.classList?.contains('chat-subagents-run')).length, 0,
            'Main portal leaves no standalone split subagent run behind');

        const uiCss = readFileSync(new URL('../ui.css', import.meta.url), 'utf8');
        const styleCss = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
        assert.match(uiCss, /:root:not\(\[data-theme="light"\]\)\s+:is\([^)]*\.chat-subagents-run/,
            'dark Ouroboros voice palette includes .chat-subagents-run');
        assert.match(styleCss, /\.chat-subagents\.chat-subagents-run\s*\{[^}]*background:\s*var\(--voice-ouroboros-card\)/,
            'feed-level launch runs use the Ouroboros task card surface token');
        assert.match(styleCss, /\.chat-subagents\.chat-subagents-run:not\(\[data-parent-finished="1"\]\)\[data-group-expanded="0"\]\s*>\s*\.chat-live-card\.subagent\s*\{\s*display:\s*none;\s*\}/,
            'collapsed feed-level launch runs hide child rows cleanly while parent is running');
    } finally {
        room.close();
    }
});

test('a mid-work message arriving out-of-order splits an existing inline group; a dateless child stays inline without inventing a timestamp', () => {
    const room = createRoom({ chatId: 42, projectId: 'proj-split-late', asPanel: true, idPrefix: 'pchat-split-late' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T16:00:00Z',
        });
        room.emit('chat', subagentRow({ chatId: 42, id: 'syn-early', role: 'early', ts: '2026-12-06T16:00:05Z', route: 'claude=claude-opus-5-5' }));
        room.emit('chat', subagentRow({ chatId: 42, id: 'syn-late', role: 'late', ts: '2026-12-06T16:00:20Z', route: 'codex=gpt-5.5' }));
        const rootCard = room.card(ROOT);
        const inlineGroup = rootCard.children.find((n) => n.classList?.contains('chat-subagents'));
        const lateNode = room.card('syn-late');
        assert.deepEqual(
            transcriptOutline(room.messages).map((item) => [item.kind, item.kids]),
            [['card', ['syn-early', 'syn-late']]],
            'both adjacent launches start grouped inline',
        );
        assert.equal(inlineGroup.dataset.subagentCount, '2');
        assert.equal(inlineGroup.querySelector('[data-subagents-count]').textContent, '2 subagents');
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 children');
        assert.equal(rootCard.dataset.children, '1');

        // Intervening message with timestamp 16:00:12 arrives later -> splits syn-late into a chronological feed run.
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Arrived with timestamp between early and late.', ts: '2026-12-06T16:00:12Z',
        });
        assert.equal(room.card('syn-late'), lateNode, 'split child keeps its exact DOM node');
        const afterSplit = transcriptOutline(room.messages);
        assert.deepEqual(
            afterSplit.map((item) => (item.kind === 'card'
                ? ['card', item.kids] : item.kind === 'run' ? ['run', item.kids] : ['bubble', item.text])),
            [
                ['card', ['syn-early']],
                ['bubble', 'Arrived with timestamp between early and late.'],
                ['run', ['syn-late']],
            ],
        );
        // Rendered headers reflect final 1+1 membership immediately (never stale 2 subagents on inline).
        const splitRun = afterSplit[2].node;
        assert.equal(inlineGroup.dataset.subagentCount, '1', 'inline data-subagent-count updates to 1 after split');
        assert.equal(inlineGroup.querySelector('[data-subagents-count]').textContent, '1 subagent');
        assert.equal(inlineGroup.querySelector('.chat-subagents-status-text').textContent, '1 Working');
        assert.match(inlineGroup.querySelector('.chat-subagents-avatars').innerHTML, /t3-claude\.svg/);
        assert.doesNotMatch(inlineGroup.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
        assert.equal(splitRun.dataset.subagentCount, '1', 'feed run data-subagent-count is 1 after split');
        assert.equal(splitRun.querySelector('[data-subagents-count]').textContent, '1 subagent');
        assert.equal(splitRun.querySelector('.chat-subagents-status-text').textContent, '1 Working');
        assert.match(splitRun.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
        // Root Details count still truthfully counts both direct children across inline + split run.
        assert.equal(rootCard.querySelector('[data-live-count]').hidden, false);
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 children');
        assert.equal(rootCard.dataset.children, '1');

        // A child card created with an invalid/empty timestamp keeps no fabricated data-ts and stays inline under its parent.
        room.emit('chat', subagentRow({ chatId: 42, id: 'syn-dateless', role: 'dateless', ts: 'not-a-timestamp' }));
        const dateless = room.card('syn-dateless');
        assert.equal(dateless.dataset.ts, undefined, 'no fabricated timestamp for unparseable launch time');
        assert.equal(dateless.parentNode?.parentNode, room.card(ROOT), 'dateless child stays inline under its parent');
        assert.equal(inlineGroup.dataset.subagentCount, '2');
        assert.equal(inlineGroup.querySelector('[data-subagents-count]').textContent, '2 subagents');
        assert.equal(splitRun.dataset.subagentCount, '1');
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '3 children');
    } finally {
        room.close();
    }
});

test('feed-to-feed splits, reverse cross-run migrations, feed-to-feed merges, and full inline splits keep group headers and root Details counts truthful', async () => {
    // 1. Feed->feed split: a late message splits an already-rendered 2-child feed run into 1+1.
    const splitRoom = createRoom({ chatId: 42, projectId: 'proj-ff-split', asPanel: true, idPrefix: 'pchat-ff-split' });
    try {
        splitRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T17:00:00Z',
        });
        splitRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Pre-launch speech', ts: '2026-12-06T17:00:05Z',
        });
        splitRoom.emit('chat', subagentRow({ chatId: 42, id: 'syn-f1', role: 'first', ts: '2026-12-06T17:00:10Z', route: 'claude=claude-opus-5-5' }));
        splitRoom.emit('chat', subagentRow({ chatId: 42, id: 'syn-f2', role: 'second', ts: '2026-12-06T17:00:20Z', route: 'codex=gpt-5.5' }));
        const rootCard = splitRoom.card(ROOT);
        const before = transcriptOutline(splitRoom.messages);
        assert.deepEqual(
            before.map((i) => (i.kind === 'card' ? ['card', i.kids] : i.kind === 'run' ? ['run', i.kids] : ['bubble', i.text])),
            [['card', []], ['bubble', 'Pre-launch speech'], ['run', ['syn-f1', 'syn-f2']]],
        );
        const firstRun = before[2].node;
        assert.equal(firstRun.dataset.subagentCount, '2');
        assert.equal(firstRun.querySelector('[data-subagents-count]').textContent, '2 subagents');
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 children');
        assert.equal(rootCard.dataset.children, undefined, 'no inline children -> no local data-children flag');

        // Late intervening message splits the single feed run into 1+1.
        splitRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Between f1 and f2', ts: '2026-12-06T17:00:15Z',
        });
        const after = transcriptOutline(splitRoom.messages);
        assert.deepEqual(
            after.map((i) => (i.kind === 'card' ? ['card', i.kids] : i.kind === 'run' ? ['run', i.kids] : ['bubble', i.text])),
            [
                ['card', []],
                ['bubble', 'Pre-launch speech'],
                ['run', ['syn-f1']],
                ['bubble', 'Between f1 and f2'],
                ['run', ['syn-f2']],
            ],
        );
        const run1 = after[2].node;
        const run2 = after[4].node;
        assert.equal(run1, firstRun, 'first feed run reuses its container node');
        assert.equal(run1.dataset.subagentCount, '1');
        assert.equal(run1.querySelector('[data-subagents-count]').textContent, '1 subagent');
        assert.doesNotMatch(run1.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
        assert.equal(run2.dataset.subagentCount, '1');
        assert.equal(run2.querySelector('[data-subagents-count]').textContent, '1 subagent');
        assert.match(run2.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 children');
        assert.equal(rootCard.dataset.children, undefined);
    } finally {
        splitRoom.close();
    }

    // 2. Reverse feed->feed migration (earlier launch evidence moves syn-m1 from later feed run into earlier feed run).
    const migrateRoom = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        migrateRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T18:00:00Z',
        });
        migrateRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Pre-launch note', ts: '2026-12-06T18:00:02Z',
        });
        migrateRoom.emit('chat', subagentRow({ id: 'syn-m0', role: 'zero', event: 'running', ts: '2026-12-06T18:00:04Z', route: 'claude=claude-opus-5-5' }));
        migrateRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Divider between waves', ts: '2026-12-06T18:00:10Z',
        });
        migrateRoom.emit('chat', subagentRow({ id: 'syn-m2', role: 'two', event: 'running', ts: '2026-12-06T18:00:20Z', route: 'agy=gemini-4' }));
        migrateRoom.emit('chat', subagentRow({
            id: 'syn-m1', role: 'one', event: 'completed', ts: '2026-12-06T18:00:25Z', route: 'codex=gpt-5.5',
            extra: { status: 'completed', result: 'Done' },
        }));

        // Before earlier start arrives: syn-m0 in run 0 (1), syn-m2 + syn-m1 in run 1 (2).
        const runsBefore = transcriptOutline(migrateRoom.messages).filter((i) => i.kind === 'run');
        assert.equal(runsBefore.length, 2);
        assert.deepEqual(runsBefore.map((r) => r.kids), [['syn-m0'], ['syn-m2', 'syn-m1']]);
        assert.equal(runsBefore[0].node.dataset.subagentCount, '1');
        assert.equal(runsBefore[1].node.dataset.subagentCount, '2');

        // Earlier launch row reanchors syn-m1 from run 1 -> run 0; donor run 1 MUST project 1 subagent (never stale 2).
        migrateRoom.emit('chat', subagentRow({ id: 'syn-m1', role: 'one', event: 'scheduled', ts: '2026-12-06T18:00:06Z', route: 'codex=gpt-5.5' }));
        const runsAfter = transcriptOutline(migrateRoom.messages).filter((i) => i.kind === 'run');
        assert.equal(runsAfter.length, 2);
        assert.deepEqual(runsAfter.map((r) => r.kids), [['syn-m0', 'syn-m1'], ['syn-m2']]);
        assert.equal(runsAfter[0].node, runsBefore[0].node, 'earlier run reuses its container node');
        assert.equal(runsAfter[1].node, runsBefore[1].node, 'donor run reuses its container node');
        assert.equal(runsAfter[0].node.dataset.subagentCount, '2');
        assert.equal(runsAfter[0].node.querySelector('[data-subagents-count]').textContent, '2 subagents');
        assert.equal(runsAfter[1].node.dataset.subagentCount, '1', 'donor feed run updates to 1 after child moves to earlier run');
        assert.equal(runsAfter[1].node.querySelector('[data-subagents-count]').textContent, '1 subagent');
        assert.doesNotMatch(runsAfter[1].node.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
        const migRoot = migrateRoom.card(ROOT);
        assert.equal(migRoot.querySelector('[data-live-count]').textContent, '3 children');
        assert.equal(migRoot.dataset.children, undefined);
    } finally {
        migrateRoom.close();
    }

    // 3. Feed->feed merge: removing an intervening other-parent run merges two adjacent feed runs back into one.
    const mergeRoom = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        mergeRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'root-other',
            content: 'Other root', ts: '2026-12-06T19:00:00Z',
        });
        mergeRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Primary root', ts: '2026-12-06T19:00:02Z',
        });
        mergeRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Opening update', ts: '2026-12-06T19:00:04Z',
        });
        mergeRoom.emit('chat', subagentRow({ id: 'syn-g1', parent: ROOT, root: ROOT, role: 'g1', ts: '2026-12-06T19:00:10Z', route: 'claude=claude-opus-5-5' }));
        mergeRoom.emit('chat', subagentRow({ id: 'other-c1', parent: 'root-other', root: 'root-other', role: 'other', ts: '2026-12-06T19:00:15Z', route: 'agy=gemini-4' }));
        mergeRoom.emit('chat', subagentRow({ id: 'syn-g2', parent: ROOT, root: ROOT, role: 'g2', ts: '2026-12-06T19:00:20Z', route: 'codex=gpt-5.5' }));

        const splitOutline = transcriptOutline(mergeRoom.messages);
        assert.deepEqual(
            splitOutline.filter((i) => i.kind === 'run').map((r) => [r.parent, r.kids]),
            [[ROOT, ['syn-g1']], ['root-other', ['other-c1']], [ROOT, ['syn-g2']]],
        );
        const primaryCard = mergeRoom.card(ROOT);
        assert.equal(primaryCard.querySelector('[data-live-count]').textContent, '2 children');

        // Converting root-other into a Project portal folds other-c1 into its portal, so syn-g1 and syn-g2 become adjacent and merge.
        mergeRoom.instance.hydrateStateSnapshot({
            supervisor_ready: true,
            projects: [{ id: 'proj-other', name: 'Other Project', chat_id: 98 }],
            task_bindings: { 'root-other': { project_id: 'proj-other', chat_id: 98 } },
            active_chat_activities: [],
            active_chat_activities_complete: true,
        });
        const mergedRuns = transcriptOutline(mergeRoom.messages).filter((i) => i.kind === 'run');
        assert.equal(mergedRuns.length, 1, 'adjacent feed runs merge into a single feed run');
        assert.deepEqual(mergedRuns[0].kids, ['syn-g1', 'syn-g2']);
        assert.equal(mergedRuns[0].node.dataset.subagentCount, '2');
        assert.equal(mergedRuns[0].node.querySelector('[data-subagents-count]').textContent, '2 subagents');
        assert.match(mergedRuns[0].node.querySelector('.chat-subagents-avatars').innerHTML, /t3-claude\.svg/);
        assert.match(mergedRuns[0].node.querySelector('.chat-subagents-avatars').innerHTML, /t3-codex\.svg/);
        assert.equal(primaryCard.querySelector('[data-live-count]').textContent, '2 children');
        assert.equal(primaryCard.dataset.children, undefined);
    } finally {
        mergeRoom.close();
    }

    // 4. Full inline->feed split: clearing inline children drops local data-children while preserving root Details count.
    const emptyInlineRoom = createRoom({ chatId: 42, projectId: 'proj-empty-inline', asPanel: true, idPrefix: 'pchat-empty-inline' });
    try {
        emptyInlineRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T20:00:00Z',
        });
        emptyInlineRoom.emit('chat', subagentRow({ chatId: 42, id: 'syn-only', role: 'only', ts: '2026-12-06T20:00:10Z' }));
        const rootCard = emptyInlineRoom.card(ROOT);
        const inlineGroup = rootCard.children.find((n) => n.classList?.contains('chat-subagents'));
        assert.equal(rootCard.dataset.children, '1');
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '1 child');
        assert.equal(inlineGroup.dataset.subagentCount, '1');

        emptyInlineRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Interposed before the only child', ts: '2026-12-06T20:00:05Z',
        });
        assert.equal(inlineGroup.querySelector('[data-subagents-toggle]'), null, 'emptied inline group removes its toggle');
        assert.equal(inlineGroup.dataset.subagentCount, undefined, 'emptied inline group clears data-subagent-count');
        assert.equal(rootCard.dataset.children, undefined, 'local data-children flag clears once no inline children remain');
        assert.equal(rootCard.querySelector('[data-live-count]').hidden, false);
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '1 child',
            'root Details count still truthfully reports its split child');
        const feedRun = transcriptOutline(emptyInlineRoom.messages).find((i) => i.kind === 'run')?.node;
        assert.ok(feedRun);
        assert.equal(feedRun.dataset.subagentCount, '1');
        assert.equal(feedRun.querySelector('[data-subagents-count]').textContent, '1 subagent');
    } finally {
        emptyInlineRoom.close();
    }
});

test('no-child conversations and repeated phase-only updates avoid chronology repartition and feed scans', () => {
    function spyChildren(el, patterns) {
        const backing = el.children;
        const hits = Object.fromEntries(patterns.map((p) => [p, 0]));
        let total = 0;
        let active = false;
        Object.defineProperty(el, 'children', {
            get() {
                if (active) {
                    total += 1;
                    const stack = new Error().stack || '';
                    for (const p of patterns) {
                        if (stack.includes(p)) hits[p] += 1;
                    }
                }
                return backing;
            },
            set(next) { backing.length = 0; backing.push(...next); },
            configurable: true,
        });
        return {
            start() { active = true; },
            stop() { active = false; },
            reset() { total = 0; for (const p of patterns) hits[p] = 0; },
            get total() { return total; },
            hits,
        };
    }

    // 1. Conversation with no subagents: ordinary insertions, root progress, and census snapshots do no feed partition/count walks.
    const plain = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        plain.input.value = 'unsent no-child draft';
        const feedSpy = spyChildren(plain.messages, ['chat_live_timeline.js', 'task_phase_chip.js']);
        feedSpy.start();
        plain.emit('chat', { role: 'user', content: 'Hi there', ts: '2026-12-06T21:00:00Z' });
        plain.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'plain-root',
            content: 'Investigating', ts: '2026-12-06T21:00:01Z',
        });
        plain.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'plain-root',
            content: 'Still investigating', ts: '2026-12-06T21:00:02Z',
        });
        plain.emit('chat', {
            role: 'assistant', is_progress: false, task_id: 'plain-root',
            content: 'All set.', ts: '2026-12-06T21:00:03Z',
        });
        plain.seedCensus([{ activity_id: 'plain-root', phase: 'working' }]);
        feedSpy.stop();
        assert.equal(feedSpy.hits['chat_live_timeline.js'], 0, 'no-child room never scans feed in chat_live_timeline.js');
        assert.equal(feedSpy.hits['task_phase_chip.js'], 0, 'no-child root count never walks feed in task_phase_chip.js');
        assert.equal(plain.input.value, 'unsent no-child draft', 'composer draft stays untouched');
    } finally {
        plain.close();
    }

    // 2. Room with inline + split subagents: repeated phase-only updates do not repartition or touch unrelated groups.
    const room = createRoom({ chatId: 42, projectId: 'proj-phase-noop', asPanel: true, idPrefix: 'pchat-phase-noop' });
    try {
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root start', ts: '2026-12-06T22:00:00Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-p1', role: 'alpha', event: 'running',
            content: 'Alpha running', ts: '2026-12-06T22:00:05Z', route: 'claude=claude-opus-5-5',
        }));
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Mid-work checkpoint', ts: '2026-12-06T22:00:10Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-p2', role: 'beta', event: 'running',
            content: 'Beta running', ts: '2026-12-06T22:00:15Z', route: 'codex=gpt-5.5',
        }));

        const rootCard = room.card(ROOT);
        const inlineGroup = rootCard.children.find((n) => n.classList?.contains('chat-subagents'));
        const splitRun = transcriptOutline(room.messages).find((i) => i.kind === 'run')?.node;
        assert.ok(inlineGroup && splitRun, 'inline and split runs exist before phase-only updates');
        room.input.value = 'composer draft intact';

        const feedSpy = spyChildren(room.messages, ['chat_live_timeline.js', 'task_phase_chip.js']);
        const inlineSpy = spyChildren(inlineGroup, ['chat_live_timeline.js']);
        let feedInserts = 0;
        const origInsertBefore = room.messages.insertBefore.bind(room.messages);
        room.messages.insertBefore = (node, before) => {
            feedInserts += 1;
            return origInsertBefore(node, before);
        };

        feedSpy.start();
        inlineSpy.start();
        // Repeated phase-only updates on split child syn-p2 (later timestamps, no reanchor, no structural change).
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-p2', role: 'beta', event: 'running',
            content: 'Beta step 2', ts: '2026-12-06T22:00:18Z', route: 'codex=gpt-5.5',
        }));
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-p2', role: 'beta', event: 'completed',
            content: 'Beta finished', ts: '2026-12-06T22:00:22Z', route: 'codex=gpt-5.5',
            extra: { status: 'completed', result: 'Done cleanly.' },
        }));
        assert.equal(inlineSpy.hits['chat_live_timeline.js'], 0,
            'phase-only updates on split child never sweep unrelated inline group');
        // Root progress update + census snapshot update also must not scan feed or repartition.
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root still working', ts: '2026-12-06T22:00:24Z',
        });
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        feedSpy.stop();
        inlineSpy.stop();

        assert.equal(feedSpy.hits['chat_live_timeline.js'], 0, 'phase-only updates never repartition or scan feed');
        assert.equal(feedSpy.hits['task_phase_chip.js'], 0, 'root count updates never walk feed for split counts');
        assert.equal(feedInserts, 0, 'phase-only updates never remount feed rows');
        assert.equal(splitRun.querySelector('.chat-subagents-status-text').textContent, '1 Done',
            'split run header still updates in place');
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 notes · 2 children',
            'root count stays accurate across inline + split children without feed walk');
        assert.equal(room.input.value, 'composer draft intact', 'composer DOM/draft untouched');

        // Positive falsifiability control: a genuine structural reanchor DOES trigger partition and keeps counts accurate.
        feedSpy.reset();
        inlineSpy.reset();
        feedSpy.start();
        inlineSpy.start();
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-p2', role: 'beta', event: 'scheduled',
            content: 'Earlier launch evidence', ts: '2026-12-06T22:00:07Z', route: 'codex=gpt-5.5',
        }));
        feedSpy.stop();
        inlineSpy.stop();
        assert.ok(feedSpy.hits['chat_live_timeline.js'] > 0, 'real structural reanchor triggers chronology partition');
        assert.ok(inlineSpy.hits['chat_live_timeline.js'] > 0, 'real structural reanchor updates affected inline group');
        assert.deepEqual(
            transcriptOutline(room.messages).map((i) => (i.kind === 'card' ? ['card', i.kids] : [i.kind, i.text])),
            [['card', ['syn-p1', 'syn-p2']], ['bubble', 'Mid-work checkpoint']],
        );
        assert.equal(rootCard.querySelector('[data-live-count]').textContent, '2 notes · 2 children');
    } finally {
        room.close();
    }
});

test('1) mounted root anchor initial 20, child25 then child10 with message15 applies pending parent move in DOM and splits cleanly', () => {
    const room = createRoom({ chatId: 42, projectId: 'proj-f1', asPanel: true, idPrefix: 'pchat-f1' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: 'other-task',
            content: 'Message at 15', ts: '2026-12-06T10:00:15Z',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root initially at 20', ts: '2026-12-06T10:00:20Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-c25', role: 'late-child', event: 'running', ts: '2026-12-06T10:00:25Z',
        }));
        assert.deepEqual(
            transcriptOutline(room.messages).map((i) => (i.kind === 'card' ? ['card', i.kids] : ['bubble', i.text])),
            [['bubble', 'Message at 15'], ['card', ['syn-c25']]],
        );

        // Earlier child at 10 reanchors mounted ROOT from 20 -> 10: ROOT must physically move before Message at 15,
        // keeping syn-c10 inline and splitting syn-c25 after Message at 15.
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-c10', role: 'early-child', event: 'running', ts: '2026-12-06T10:00:10Z',
        }));
        assert.deepEqual(
            transcriptOutline(room.messages).map((i) => (i.kind === 'card'
                ? ['card', i.kids] : i.kind === 'run' ? ['run', i.kids] : ['bubble', i.text])),
            [
                ['card', ['syn-c10']],
                ['bubble', 'Message at 15'],
                ['run', ['syn-c25']],
            ],
            'ROOT moves before message15 in DOM; syn-c10 stays inline and syn-c25 splits after message15',
        );
    } finally {
        room.close();
    }
});

test('2) canonical absent timestamp from history does not use browser clock for placement', async () => {
    const history = [
        {
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Historical root work', text: 'Historical root work', ts: '2025-05-01T10:00:00Z',
        },
        {
            ...subagentRow({ chatId: 42, id: 'syn-hist-notime', role: 'dateless-history', event: 'running', content: 'No ts in history' }),
            ts: undefined,
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
        {
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            text: 'Later historical message', content: 'Later historical message', ts: '2025-05-01T10:00:15Z',
        },
        {
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 },
            role: 'assistant', is_progress: false, task_id: ROOT,
            text: 'Dateless historical message', content: 'Dateless historical message',
        },
    ];
    const room = createRoom({
        chatId: 42, projectId: 'proj-f2', asPanel: true, idPrefix: 'pchat-f2',
        pages: () => ({ messages: history }),
    });
    try {
        await room.instance.refreshHistory({ revision: 1 });
        const datelessChild = room.card('syn-hist-notime');
        assert.ok(datelessChild, 'dateless historical child card exists');
        assert.equal(datelessChild.dataset.ts, undefined, 'absent history timestamp must not fabricate browser-clock data-ts on child');
        assert.deepEqual(
            transcriptOutline(room.messages).map((i) => (i.kind === 'card'
                ? ['card', i.kids] : i.kind === 'run' ? ['run', i.kids] : ['bubble', i.text])),
            [
                ['card', ['syn-hist-notime']],
                ['bubble', 'Later historical message'],
                ['bubble', 'Dateless historical message'],
            ],
            'dateless historical child stays inline under its parent instead of jumping past historical messages via browser clock',
        );
        const datelessBubble = transcriptOutline(room.messages)[2].node;
        assert.equal(datelessBubble.dataset.ts, undefined, 'absent history timestamp must not fabricate browser-clock data-ts on bubble');
    } finally {
        room.close();
    }
});

test('3) opening a finished split child Details does not expand an earlier inline sibling group', () => {
    const room = createRoom({ chatId: 42, projectId: 'proj-f3', asPanel: true, idPrefix: 'pchat-f3' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T10:00:00Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-inline-a', role: 'inline-a', event: 'completed', ts: '2026-12-06T10:00:05Z',
            extra: { status: 'completed', result: 'Inline result' },
        }));
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Between inline and split', ts: '2026-12-06T10:00:10Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-split-b', role: 'split-b', event: 'completed', ts: '2026-12-06T10:00:15Z',
            extra: { status: 'completed', result: 'Split result' },
        }));

        const rootCard = room.card(ROOT);
        const inlineGroup = rootCard.children.find((n) => n.classList?.contains('chat-subagents'));
        const splitRun = transcriptOutline(room.messages).find((i) => i.kind === 'run').node;
        assert.equal(inlineGroup.dataset.groupExpanded, '0');
        assert.equal(splitRun.dataset.groupExpanded, '0');

        // Expand split group and click Details on finished split child syn-split-b.
        splitRun.querySelector('[data-subagents-toggle]').click();
        assert.equal(splitRun.dataset.groupExpanded, '1');
        assert.equal(inlineGroup.dataset.groupExpanded, '0');

        const splitChild = room.card('syn-split-b');
        splitChild.querySelector('[data-live-disclosure]').click();
        assert.equal(splitChild.dataset.expanded, '1');
        assert.equal(splitRun.dataset.groupExpanded, '1');
        assert.equal(inlineGroup.dataset.groupExpanded, '0',
            'opening a finished split child Details must NOT expand earlier inline sibling group');
    } finally {
        room.close();
    }
});

test('4) reconnect and preference changes: inherited child expansion is not an explicit split group choice', async () => {
    let expandedPref = true;
    const history = [
        {
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', text: 'Root work', ts: '2026-12-06T10:00:00Z',
        },
        {
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            text: 'Before split child', content: 'Before split child', ts: '2026-12-06T10:00:05Z',
        },
        {
            ...subagentRow({
                chatId: 42, id: 'syn-pref-child', role: 'pref-worker', event: 'completed', ts: '2026-12-06T10:00:10Z',
                extra: { status: 'completed', result: 'Done' },
            }),
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
    ];
    const room = createRoom({
        chatId: 42, projectId: 'proj-f4', asPanel: true, idPrefix: 'pchat-f4',
        pages: () => ({ messages: history }),
        prefs: () => ({ nested_subagents_expanded: expandedPref }),
    });
    try {
        await room.instance.refreshHistory({ revision: 1 });
        await new Promise((resolve) => setTimeout(resolve, 20));
        const splitRun = transcriptOutline(room.messages).find((i) => i.kind === 'run')?.node;
        assert.ok(splitRun, 'split run rendered');
        assert.equal(splitRun.dataset.groupExpanded, '1', 'follows initial nested_subagents_expanded=true preference');
        assert.equal(room.card('syn-pref-child').dataset.expanded, '1');

        // Reconnect with preference turned OFF: split run must collapse because child expansion was inherited, not explicit.
        expandedPref = false;
        room.emit('open', { previouslyConnected: true });
        await new Promise((resolve) => setTimeout(resolve, 30));
        assert.equal(room.card('syn-pref-child').dataset.expanded, '0');
        assert.equal(splitRun.dataset.groupExpanded, '0',
            'split run collapses when nested_subagents_expanded flips true -> false without explicit choice');

        // Flip preference false -> true -> false on already-mounted finished split child: still must not become explicit.
        expandedPref = true;
        room.emit('open', { previouslyConnected: true });
        await new Promise((resolve) => setTimeout(resolve, 30));
        assert.equal(splitRun.dataset.groupExpanded, '1');
        expandedPref = false;
        room.emit('open', { previouslyConnected: true });
        await new Promise((resolve) => setTimeout(resolve, 30));
        assert.equal(splitRun.dataset.groupExpanded, '0',
            'preference false -> true -> false on finished split child must not stamp an explicit groupChoice');
    } finally {
        room.close();
    }
});

test('5) photo -> child -> photo and file -> child -> file after replay do not merge across child', async () => {
    const history = [
        {
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root media work', text: 'Root media work', ts: '2026-12-06T10:00:00Z',
        },
        {
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
            role: 'assistant', msg_type: 'photo', task_id: ROOT,
            mime: 'image/png', image_base64: 'iVBORw0KGgo=', caption: 'Photo one',
            ts: '2026-12-06T10:00:05Z',
        },
        {
            ...subagentRow({ chatId: 42, id: 'syn-mid-photo', role: 'between-photos', event: 'completed', ts: '2026-12-06T10:00:10Z' }),
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
        {
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 },
            role: 'assistant', msg_type: 'photo', task_id: ROOT,
            mime: 'image/png', image_base64: 'iVBORw0KGgo=', caption: 'Photo two',
            ts: '2026-12-06T10:00:15Z',
        },
        {
            history_id: 'chat:2b', history_position: { source: 'chat', offset: 2.5 },
            role: 'assistant', msg_type: 'photo', task_id: ROOT,
            mime: 'image/png', image_base64: 'iVBORw0KGgo=', caption: 'Photo three',
            ts: '2026-12-06T10:00:16Z',
        },
        {
            history_id: 'chat:3', history_position: { source: 'chat', offset: 3 },
            role: 'assistant', msg_type: 'document', task_id: ROOT,
            filename: 'first.txt', mime: 'text/plain', download_url: '/api/files/download?f=1',
            ts: '2026-12-06T10:00:20Z',
        },
        {
            ...subagentRow({ chatId: 42, id: 'syn-mid-file', role: 'between-files', event: 'completed', ts: '2026-12-06T10:00:25Z' }),
            history_id: 'progress:3', history_position: { source: 'progress', offset: 3 },
        },
        {
            history_id: 'chat:4', history_position: { source: 'chat', offset: 4 },
            role: 'assistant', msg_type: 'document', task_id: ROOT,
            filename: 'second.txt', mime: 'text/plain', download_url: '/api/files/download?f=2',
            ts: '2026-12-06T10:00:30Z',
        },
        {
            history_id: 'chat:5', history_position: { source: 'chat', offset: 5 },
            role: 'assistant', msg_type: 'document', task_id: ROOT,
            filename: 'third.txt', mime: 'text/plain', download_url: '/api/files/download?f=3',
            ts: '2026-12-06T10:00:31Z',
        },
    ];
    const room = createRoom({
        chatId: 42, projectId: 'proj-f5', asPanel: true, idPrefix: 'pchat-f5',
        pages: () => ({ messages: history }),
    });
    try {
        await room.instance.refreshHistory({ revision: 1 });
        const outline = transcriptOutline(room.messages);
        const summary = outline.map((item) => {
            if (item.kind === 'card') return ['card', item.kids];
            if (item.kind === 'run') return ['run', item.kids];
            const photos = item.node.querySelectorAll('.chat-gallery-item').length;
            const files = item.node.querySelectorAll('.chat-file-item').length;
            return photos ? ['photos', photos] : ['files', files];
        });
        assert.deepEqual(
            summary,
            [
                ['card', []],
                ['photos', 1],
                ['run', ['syn-mid-photo']],
                ['photos', 2],
                ['files', 1],
                ['run', ['syn-mid-file']],
                ['files', 2],
            ],
            'photos and files do not merge across intervening subagent runs during replay, while adjacent files still group',
        );
    } finally {
        room.close();
    }
});

test('6) removal of offscreen settled mirrored Project question re-joins formerly separated groups', async () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Main root work', ts: '2026-12-06T10:00:00Z',
        });
        room.emit('chat', subagentRow({
            chatId: 1, id: 'syn-q1', role: 'before-q', event: 'running', ts: '2026-12-06T10:00:05Z',
        }));
        // Mirrored Project question lands in Main between syn-q1 and syn-q2.
        room.emit('chat', {
            role: 'system', system_type: 'project_question_pointer',
            task_id: 'proj-task-q', quiz_id: 'qz-sep-1', project_id: 'proj-q', project_chat_id: 77,
            project_name: 'Side project', question: 'Approve?', options: ['Yes', 'No'],
            quiz_state: 'pending', ts: '2026-12-06T10:00:10Z',
        });
        room.emit('chat', subagentRow({
            chatId: 1, id: 'syn-q2', role: 'after-q', event: 'running', ts: '2026-12-06T10:00:15Z',
        }));

        const before = transcriptOutline(room.messages);
        assert.deepEqual(
            before.map((i) => (i.kind === 'card' ? ['card', i.kids] : i.kind === 'run' ? ['run', i.kids] : ['bubble'])),
            [['card', ['syn-q1']], ['bubble'], ['run', ['syn-q2']]],
            'mirrored Project question separates syn-q1 and syn-q2 before retirement',
        );

        // Position the question offscreen above the viewport and settle it via quiz_state -> MIRROR_SETTLE_MS -> retire.
        const qBubble = before[1].node;
        room.messages.scrollTop = 200;
        room.messages.offsetHeight = 400;
        room.messages.getBoundingClientRect = () => ({ top: 0, bottom: 400, left: 0, right: 600, width: 600, height: 400 });
        qBubble.getBoundingClientRect = () => ({ top: -120, bottom: -60, left: 0, right: 600, width: 600, height: 60 });
        const origSetTimeout = globalThis.setTimeout;
        const scheduled = [];
        globalThis.setTimeout = (fn, ms, ...args) => {
            if (ms >= 5000) { scheduled.push(() => fn(...args)); return scheduled.length; }
            return origSetTimeout(fn, ms, ...args);
        };
        try {
            room.emit('quiz_state', {
                task_id: 'proj-task-q', quiz_id: 'qz-sep-1', state: 'answered', answered_index: 0,
            });
            assert.ok(scheduled.length > 0, 'settled mirrored Project question scheduled retirement');
            for (const run of scheduled) run();
        } finally {
            globalThis.setTimeout = origSetTimeout;
        }

        assert.equal(qBubble.isConnected, false, 'offscreen settled mirror removed');
        assert.deepEqual(
            transcriptOutline(room.messages).map((i) => (i.kind === 'card' ? ['card', i.kids] : [i.kind, i.kids])),
            [['card', ['syn-q1', 'syn-q2']]],
            'removing the offscreen mirrored Project question re-joins syn-q1 and syn-q2 into one group',
        );
    } finally {
        room.close();
    }
});

test('7) finished-parent visibility of still-live children extends to collapsed split groups', () => {
    const room = createRoom({ chatId: 42, projectId: 'proj-f7', asPanel: true, idPrefix: 'pchat-f7' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T10:00:00Z',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Pre-launch message', ts: '2026-12-06T10:00:05Z',
        });
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-live-split', role: 'still-live', event: 'running', ts: '2026-12-06T10:00:10Z',
        }));
        room.emit('chat', subagentRow({
            chatId: 42, id: 'syn-done-split', role: 'already-done', event: 'completed', ts: '2026-12-06T10:00:12Z',
            extra: { status: 'completed', result: 'Finished' },
        }));

        const splitRun = transcriptOutline(room.messages).find((i) => i.kind === 'run').node;
        assert.equal(splitRun.dataset.groupExpanded, '0');
        assert.equal(splitRun.dataset.parentFinished, '0', 'split run tracks running parent state');

        // Root finishes while syn-live-split is still running.
        room.emit('log', {
            data: { type: 'task_done', task_id: ROOT, chat_id: 42, status: 'completed', ts: '2026-12-06T10:00:20Z' },
        });
        assert.equal(room.card(ROOT).dataset.finished, '1');
        assert.equal(splitRun.dataset.parentFinished, '1', 'split run mirrors finished parent state immediately');
        assert.equal(room.card('syn-live-split').dataset.finished, '0');
        assert.equal(room.card('syn-done-split').dataset.finished, '1');

        const styleCss = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
        assert.match(
            styleCss,
            /\.chat-subagents\.chat-subagents-run:not\(\[data-parent-finished="1"\]\)\[data-group-expanded="0"\]\s*>\s*\.chat-live-card\.subagent\s*\{\s*display:\s*none;\s*\}/,
            'blanket collapsed hide on split runs applies only while parent is not finished',
        );
        assert.match(
            styleCss,
            /\.chat-subagents\.chat-subagents-run\[data-parent-finished="1"\]:not\(\[data-group-expanded="1"\]\)\s*>\s*\.chat-live-card\.subagent\[data-finished="1"\]:not\(:has\(\.chat-live-card\[data-finished="0"\]\)\)/,
            'collapsed finished-parent split runs hide only finished children without live descendants',
        );
    } finally {
        room.close();
    }
});

test('8) intervening split group breaks adjacent duplicate Reply suppression; moving/removing updates only affected neighbors', () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        // Unrelated pair earlier in feed to verify moving/removing a later split run does not scan/touch unrelated bubbles.
        room.emit('chat', {
            role: 'user', content: 'Earlier question', ts: '2026-12-06T10:00:00Z',
            row_address: 'row:1@2026-12-06T10:00:00Z#u0',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: 'unrelated-task', content: 'Earlier answer',
            ts: '2026-12-06T10:00:01Z', row_address: 'row:1@2026-12-06T10:00:01Z#a0',
            reply_to: { address: 'row:1@2026-12-06T10:00:00Z#u0', role: 'user', author_label: 'You', snippet: 'Earlier question' },
        });
        // Primary pair where a split run will intervene between user prompt and final answer.
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root started earlier', ts: '2026-12-06T10:00:02Z',
        });
        room.emit('chat', {
            role: 'user', content: 'Target question', ts: '2026-12-06T10:00:10Z',
            row_address: 'row:1@2026-12-06T10:00:10Z#u1',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: ROOT, content: 'Target answer',
            ts: '2026-12-06T10:00:20Z', row_address: 'row:1@2026-12-06T10:00:20Z#a1',
            reply_to: { address: 'row:1@2026-12-06T10:00:10Z#u1', role: 'user', author_label: 'You', snippet: 'Target question' },
        });

        const bubbles = transcriptOutline(room.messages).filter((i) => i.kind === 'bubble').map((i) => i.node);
        const unrelatedAnswer = bubbles[1];
        const targetAnswer = bubbles[3];
        const unrelatedQuote = unrelatedAnswer.querySelector('.chat-quote');
        const targetQuote = targetAnswer.querySelector('.chat-quote');
        assert.equal(unrelatedQuote.hidden, true);
        assert.equal(targetQuote.hidden, true, 'adjacent reply quote starts suppressed');

        // Spy on full-feed derived-quote scan AND unrelated quote hidden writes.
        let fullFeedQuoteScans = 0;
        const origQsa = room.messages.querySelectorAll.bind(room.messages);
        room.messages.querySelectorAll = (sel) => {
            if (String(sel).includes('[data-derived="1"]')) fullFeedQuoteScans += 1;
            return origQsa(sel);
        };
        let unrelatedHiddenWrites = 0;
        let unrelatedHiddenVal = unrelatedQuote.hidden;
        Object.defineProperty(unrelatedQuote, 'hidden', {
            get() { return unrelatedHiddenVal; },
            set(v) { unrelatedHiddenWrites += 1; unrelatedHiddenVal = v; },
            configurable: true,
        });

        // Split run arrives at 10:00:15 between Target question (10:00:10) and Target answer (10:00:20).
        room.emit('chat', subagentRow({
            chatId: 1, id: 'syn-between-reply', role: 'between', event: 'running', ts: '2026-12-06T10:00:15Z',
        }));
        assert.equal(targetQuote.hidden, false, 'intervening split group breaks adjacent duplicate Reply suppression');
        assert.equal(fullFeedQuoteScans, 0, 'split insertion updates only affected neighbor without full-feed scan');
        assert.equal(unrelatedHiddenWrites, 0, 'unrelated quote is untouched');

        // Reanchor syn-between-reply earlier (10:00:05) so the split run leaves between Target question and Target answer.
        room.emit('chat', subagentRow({
            chatId: 1, id: 'syn-between-reply', role: 'between', event: 'scheduled', ts: '2026-12-06T10:00:05Z',
        }));
        assert.equal(targetQuote.hidden, true, 'removing intervening split group restores adjacent duplicate Reply suppression');
        assert.equal(fullFeedQuoteScans, 0, 'split removal updates only affected neighbor without full-feed scan');
        assert.equal(unrelatedHiddenWrites, 0, 'unrelated quote remains untouched');
    } finally {
        room.close();
    }
});

test('9) reading anchor on a split header round-trips by first child identity and restores to its current group not its root card', () => {
    const box = (top, bottom) => ({ top, bottom, left: 0, right: 600, width: 600, height: bottom - top });
    const makeNode = (bounds, classes = []) => {
        const node = { bounds, dataset: {}, children: [], isConnected: true, parentElement: null, parentNode: null };
        node.classList = { contains: (value) => classes.includes(value) };
        node.getBoundingClientRect = () => node.bounds;
        node.getClientRects = () => [node.bounds];
        node.matches = (selector) => selector.split(',').some((part) => {
            const trimmed = part.trim();
            return trimmed.startsWith('.') && classes.includes(trimmed.slice(1));
        });
        node.append = (...kids) => {
            for (const kid of kids) {
                kid.parentElement = node;
                kid.parentNode = node;
                node.children.push(kid);
            }
        };
        node.contains = (candidate) => {
            for (let cur = candidate; cur; cur = cur.parentElement) if (cur === node) return true;
            return false;
        };
        node.closest = (selector) => {
            for (let cur = node; cur; cur = cur.parentElement) {
                if (cur.matches(selector)) return cur;
            }
            return null;
        };
        node.querySelectorAll = (selector) => {
            const out = [];
            const walk = (el) => {
                for (const c of el.children) {
                    if (c.matches(selector)) out.push(c);
                    walk(c);
                }
            };
            walk(node);
            return out;
        };
        return node;
    };

    const messages = makeNode(box(0, 400));
    messages.offsetHeight = 400;
    messages.scrollTop = 500;

    const rootCard = makeNode(box(-300, -220), ['chat-live-card']);
    rootCard.dataset.taskId = ROOT;
    const splitRun = makeNode(box(30, 80), ['chat-subagents', 'chat-subagents-run']);
    splitRun.dataset.subagentsFor = ROOT;
    splitRun.dataset.ts = String(Date.parse('2026-12-06T10:00:15Z'));
    splitRun.dataset.historySource = 'progress';
    splitRun.dataset.historyOffset = '42';
    const splitBtn = makeNode(box(30, 74), ['chat-subagents-group-btn']);
    const child1 = makeNode(box(0, 0), ['chat-live-card', 'subagent']);
    child1.dataset.taskId = 'syn-first-kid';
    const child2 = makeNode(box(0, 0), ['chat-live-card', 'subagent']);
    child2.dataset.taskId = 'syn-second-kid';
    splitRun.append(splitBtn, child1, child2);
    messages.append(rootCard, splitRun);

    const records = new Map([
        [ROOT, { root: rootCard, groupId: ROOT }],
        ['syn-first-kid', { root: child1, groupId: 'syn-first-kid', isSubagent: true, parentGroupId: ROOT }],
        ['syn-second-kid', { root: child2, groupId: 'syn-second-kid', isSubagent: true, parentGroupId: ROOT }],
    ]);
    const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
    const saved = anchors.serializeTimelineAnchor();
    assert.equal(saved.splitGroupChildId, 'syn-first-kid', 'split header anchor serializes first child identity');
    assert.equal(saved.cardChain.length, 0, 'split header anchor does not bind to root card');
    assert.equal(saved.historyId, 'progress:42', 'split header anchor carries first child history coordinate');

    // Rebuild DOM with syn-first-kid now in a DIFFERENT group (e.g. merged back into rootCard inline group),
    // with rootCard far above the inline group header. Restore MUST land on the inline group header, NOT rootCard.
    splitRun.isConnected = splitBtn.isConnected = child1.isConnected = false;
    messages.children = [];
    const newRoot = makeNode(box(-150, 260), ['chat-live-card']);
    newRoot.dataset.taskId = ROOT;
    const inlineGroup = makeNode(box(120, 170), ['chat-subagents']);
    inlineGroup.dataset.subagentsFor = ROOT;
    const inlineBtn = makeNode(box(120, 164), ['chat-subagents-group-btn']);
    const newChild1 = makeNode(box(0, 0), ['chat-live-card', 'subagent']);
    newChild1.dataset.taskId = 'syn-first-kid';
    inlineGroup.append(inlineBtn, newChild1);
    newRoot.append(inlineGroup);
    messages.append(newRoot);
    records.set(ROOT, { root: newRoot, groupId: ROOT, subagentsEl: inlineGroup });
    records.set('syn-first-kid', { root: newChild1, groupId: 'syn-first-kid', isSubagent: true, parentGroupId: ROOT });

    assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), true);
    // saved offset was 30; inlineBtn is at 120 -> scrollTop shifts by +(120 - 30) = +90 (500 -> 590), NOT newRoot (-150 -> 320)!
    assert.equal(messages.scrollTop, 590, 'restores to first child current group header, not root card');
});

test('partitionChronologicalRuns avoids per-child linear barrier rescans while preserving exact tie/order invariants', () => {
    let barrierTsReads = 0;
    const makeBarrier = (ts, seq, extra = {}) => {
        const ds = { ...extra };
        if (ts != null) {
            const val = String(ts);
            Object.defineProperty(ds, 'ts', {
                get() { barrierTsReads += 1; return val; },
                enumerable: true,
                configurable: true,
            });
        }
        return {
            hidden: false,
            classList: { contains: (c) => c === 'chat-bubble' },
            dataset: ds,
            _seq: seq,
        };
    };
    const rootNode = {
        hidden: false,
        isConnected: true,
        classList: { contains: (c) => c === 'chat-live-card' },
        dataset: { ts: '1000' },
        _seq: 0,
    };
    const barriers = [rootNode];
    for (let i = 1; i <= 200; i += 1) {
        barriers.push(makeBarrier(1000 + i * 10, i));
    }
    const feed = { children: barriers };
    const records = new Map([[ROOT, { groupId: ROOT, isSubagent: false, root: rootNode }]]);
    for (let k = 1; k <= 40; k += 1) {
        const id = `c-${k}`;
        records.set(id, {
            groupId: id, isSubagent: true, parentGroupId: ROOT,
            root: { hidden: false, isConnected: true, classList: { contains: () => false }, dataset: { ts: String(1000 + k * 45) }, _seq: 1000 + k },
        });
    }
    const seqOf = (n) => n._seq ?? 0;
    const { feedRuns } = partitionChronologicalRuns({ feed, records, seqOf });
    assert.equal(feedRuns.length, 40);
    // O(B + C log B) stays far below O(C * B) linear rescans (which reads barrier.dataset.ts > 7000 times).
    assert.ok(barrierTsReads < 2000, `expected sub-quadratic barrier reads, got ${barrierTsReads}`);
    // Verify tie-breaking with mixed historyPosition/null at exact same timestamp remains exact:
    const tieFeed = {
        children: [
            rootNode,
            makeBarrier(2000, 1, { historySource: 'chat', historyOffset: '10' }),
            makeBarrier(2000, 5, {}), // live barrier without historyPosition
            makeBarrier(2000, 10, { historySource: 'chat', historyOffset: '2' }),
        ],
    };
    const tieChild = {
        groupId: 'tie-c', isSubagent: true, parentGroupId: ROOT,
        root: { hidden: false, isConnected: true, classList: { contains: () => false }, dataset: { ts: '2000', historySource: 'chat', historyOffset: '5' }, _seq: 20 },
    };
    const tieRecords = new Map([[ROOT, { groupId: ROOT, isSubagent: false, root: rootNode }], ['tie-c', tieChild]]);
    const tieRes = partitionChronologicalRuns({ feed: tieFeed, records: tieRecords, seqOf: (n) => n._seq ?? 0 });
    // Barrier 1 (offset 10 > offset 5) already breaks > 0, so tie-c stays inline immediately after rootNode!
    assert.deepEqual((tieRes.inlineRuns.get(ROOT) || []).map((c) => c.groupId), ['tie-c']);
    assert.equal(tieRes.feedRuns.length, 0);
});
