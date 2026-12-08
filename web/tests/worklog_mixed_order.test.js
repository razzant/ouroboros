import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { directSubagentNodes } from '../modules/chat_live_timeline.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const ROOT = 'mix-root-1';

function createRoom({ chatId = 1, projectId = '', idPrefix = 'chat', asPanel = false, history = [] } = {}) {
    const env = installDom(async (url) => ({
        ok: true,
        json: async () => (String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true }, has_more: false }
            : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }),
    }));
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: {
            on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
            isConnected: () => true,
            send() { return { status: 'sent', clientMessageId: 'cm-mix-1' }; },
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
        emit,
        seedCensus,
        card: (id) => walkCard(messages, id),
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

function subagentRow({
    chatId = 1,
    id,
    parent = ROOT,
    root = ROOT,
    role = 'worker',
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

function toolFinishedLog({
    chatId = 1,
    taskId = ROOT,
    tool,
    invocationId,
    target = '',
    ts,
    status = 'ok',
    isError = false,
}) {
    return {
        data: {
            type: 'tool_call_finished',
            task_id: taskId,
            chat_id: chatId,
            tool,
            invocation_id: invocationId,
            ...(target ? { display_target: target } : {}),
            is_error: isError,
            status,
            ...(ts !== undefined ? { ts } : {}),
        },
    };
}

/** Summarize visible top-level feed rows in exact DOM order, including both subagent and worklog runs. */
function mixedOutline(messages) {
    const out = [];
    for (const node of messages.children) {
        if (node.hidden) continue;
        if (node.classList.contains('chat-load-older') || node.classList.contains('chat-empty-welcome')
            || node.classList.contains('typing-bubble')) continue;
        if (node.classList.contains('chat-worklog-run')) {
            out.push({
                kind: 'worklog',
                parent: node.dataset.worklogFor,
                counts: node.querySelector('.chat-worklog-counts')?.textContent || '',
                node,
            });
            continue;
        }
        if (node.classList.contains('chat-subagents-run')) {
            out.push({
                kind: 'subagents',
                parent: node.dataset.subagentsFor,
                kids: directSubagentNodes(node).map((k) => k.dataset.taskId),
                node,
            });
            continue;
        }
        if (node.classList.contains('chat-live-card')) {
            const inlineWl = node.children.find((c) => c.classList?.contains('chat-worklog') && !c.hidden);
            const inlineSub = node.children.find((c) => c.classList?.contains('chat-subagents'));
            out.push({
                kind: 'card',
                taskId: node.dataset.taskId,
                worklog: inlineWl ? (inlineWl.querySelector('.chat-worklog-counts')?.textContent || '') : null,
                kids: inlineSub ? directSubagentNodes(inlineSub).map((k) => k.dataset.taskId) : [],
                node,
            });
            continue;
        }
        if (node.classList.contains('chat-bubble')) {
            const photos = node.querySelectorAll('.chat-gallery-item').length;
            const files = node.querySelectorAll('.chat-file-item').length;
            if (photos) { out.push({ kind: 'photos', count: photos, node }); continue; }
            if (files) { out.push({ kind: 'files', count: files, node }); continue; }
            const body = node.querySelector('.message');
            const html = String(body?.innerHTML || node.innerHTML || '');
            const textMatch = html.match(/<div class="message[^"]*"[^>]*>([\s\S]*?)<\/div>/);
            const text = (body?.textContent?.trim()
                || (textMatch ? textMatch[1] : html).replace(/<[^>]+>/g, '').trim());
            out.push({ kind: 'bubble', text, node });
        }
    }
    return out;
}

function summarize(outline) {
    return outline.map((item) => {
        if (item.kind === 'card') return ['card', item.taskId, item.worklog, item.kids];
        if (item.kind === 'worklog') return ['worklog', item.parent, item.counts];
        if (item.kind === 'subagents') return ['subagents', item.parent, item.kids];
        if (item.kind === 'photos') return ['photos', item.count];
        if (item.kind === 'files') return ['files', item.count];
        return ['bubble', item.text];
    });
}

test('after speech: command at :06, child at :07, and edit at :08 display in exact chronological order without grouping across child (live, out-of-order split, and replay)', async () => {
    // 1. Live arrival in chronological order across Main and Project.
    for (const roomOpts of [
        { chatId: 1, asPanel: false, idPrefix: 'chat' },
        { chatId: 42, projectId: 'proj-mix', asPanel: true, idPrefix: 'pchat-mix' },
    ]) {
        const room = createRoom(roomOpts);
        try {
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
                content: 'Starting task', ts: '2026-12-06T10:00:00Z',
            });
            room.emit('chat', {
                role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
                content: 'Checking next steps.', ts: '2026-12-06T10:00:05Z',
            });
            room.emit('log', toolFinishedLog({
                chatId: roomOpts.chatId, tool: 'run_command', invocationId: 'inv-06',
                target: 'npm test', ts: '2026-12-06T10:00:06Z',
            }));
            room.emit('chat', subagentRow({
                chatId: roomOpts.chatId, id: 'mix-c07', role: 'verifier',
                ts: '2026-12-06T10:00:07Z',
            }));
            room.emit('log', toolFinishedLog({
                chatId: roomOpts.chatId, tool: 'edit_text', invocationId: 'inv-08',
                target: 'web/modules/chat_work_log.js', ts: '2026-12-06T10:00:08Z',
            }));
            room.emit('chat', {
                role: 'assistant', is_progress: false, task_id: ROOT,
                content: 'Done.', ts: '2026-12-06T10:00:10Z',
            });

            assert.deepEqual(
                summarize(mixedOutline(room.messages)),
                [
                    ['card', ROOT, null, []],
                    ['bubble', 'Checking next steps.'],
                    ['worklog', ROOT, '1 command'],
                    ['subagents', ROOT, ['mix-c07']],
                    ['worklog', ROOT, '1 edit'],
                    ['bubble', 'Done.'],
                ],
                `room ${roomOpts.chatId}: command (:06) -> child (:07) -> edit (:08) stay in exact chronological order`,
            );
        } finally {
            room.close();
        }
    }

    // 2. Out-of-order split: command (:06) and edit (:08) start grouped, then child (:07) splits them while preserving first run identity & expansion.
    const splitRoom = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        splitRoom.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        splitRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Starting task', ts: '2026-12-06T10:00:00Z',
        });
        splitRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Running checks.', ts: '2026-12-06T10:00:05Z',
        });
        splitRoom.emit('log', toolFinishedLog({
            tool: 'run_command', invocationId: 'inv-s06', ts: '2026-12-06T10:00:06Z',
        }));
        splitRoom.emit('log', toolFinishedLog({
            tool: 'edit_text', invocationId: 'inv-s08', target: 'a.js', ts: '2026-12-06T10:00:08Z',
        }));
        const before = mixedOutline(splitRoom.messages);
        assert.deepEqual(
            summarize(before),
            [
                ['card', ROOT, null, []],
                ['bubble', 'Running checks.'],
                ['worklog', ROOT, '1 command · 1 edit'],
            ],
        );
        const firstWlNode = before[2].node;
        const firstWlBtn = firstWlNode.querySelector('[data-worklog-toggle]');
        firstWlBtn.focus();
        firstWlBtn.click();
        assert.equal(firstWlNode.dataset.worklogExpanded, '1');

        // Child at :07 arrives and splits the work-log run into :06 -> child :07 -> :08.
        splitRoom.emit('chat', subagentRow({ id: 'mix-split-07', role: 'checker', ts: '2026-12-06T10:00:07Z' }));
        const after = mixedOutline(splitRoom.messages);
        assert.deepEqual(
            summarize(after),
            [
                ['card', ROOT, null, []],
                ['bubble', 'Running checks.'],
                ['worklog', ROOT, '1 command'],
                ['subagents', ROOT, ['mix-split-07']],
                ['worklog', ROOT, '1 edit'],
            ],
        );
        assert.equal(after[2].node, firstWlNode, 'first work-log run reuses its container node across split');
        assert.equal(after[2].node.querySelector('[data-worklog-toggle]'), firstWlBtn, 'toggle button identity preserved');
        assert.equal(after[2].node.dataset.worklogExpanded, '1', 'expanded state preserved on first run');
        assert.equal(document.activeElement, firstWlBtn, 'focus preserved across split');
    } finally {
        splitRoom.close();
    }

    // 3. History replay + reconnect dedup preserves exact mixed order and DOM identity.
    const history = [
        {
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Starting replay task', text: 'Starting replay task', ts: '2026-12-06T10:00:00Z',
        },
        {
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            text: 'Checking next steps.', content: 'Checking next steps.', ts: '2026-12-06T10:00:05Z',
        },
        {
            ...subagentRow({ id: 'mix-rep-07', role: 'verifier', event: 'completed', ts: '2026-12-06T10:00:07Z' }),
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
        {
            history_id: 'ev:1',
            role: 'system', system_type: 'task_evidence', task_id: ROOT,
            ts: '2026-12-06T10:00:09Z', task_terminal_status: 'completed', outcome_final: true,
            tool_calls: 2, tool_errors: 0,
            tool_evidence: {
                observations: [
                    { key: `tool:${ROOT}:rep-06`, tool: 'run_command', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', ts: '2026-12-06T10:00:06Z' },
                    { key: `tool:${ROOT}:rep-08`, tool: 'edit_text', target: 'b.js', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', ts: '2026-12-06T10:00:08Z' },
                ],
            },
        },
        {
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 },
            role: 'assistant', is_progress: false, task_id: ROOT,
            text: 'Replay done.', content: 'Replay done.', ts: '2026-12-06T10:00:10Z',
        },
    ];
    const replayRoom = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat', history });
    try {
        await replayRoom.instance.refreshHistory({ revision: 1 });
        const first = mixedOutline(replayRoom.messages);
        assert.deepEqual(
            summarize(first),
            [
                ['card', ROOT, null, []],
                ['bubble', 'Checking next steps.'],
                ['worklog', ROOT, '1 command'],
                ['subagents', ROOT, ['mix-rep-07']],
                ['worklog', ROOT, '1 edit'],
                ['bubble', 'Replay done.'],
            ],
            'replay places command (:06) -> child (:07) -> edit (:08) in chronological order',
        );
        const wl1 = first[2].node;
        const sub1 = first[3].node;
        const wl2 = first[4].node;
        wl2.querySelector('[data-worklog-toggle]').click();
        assert.equal(wl2.dataset.worklogExpanded, '1');

        replayRoom.emit('open', { previouslyConnected: true });
        await new Promise((resolve) => setTimeout(resolve, 25));
        const second = mixedOutline(replayRoom.messages);
        assert.deepEqual(summarize(second), summarize(first), 'reconnect preserves exact mixed order without duplication');
        assert.equal(second[2].node, wl1, 'first worklog run keeps DOM node identity on reconnect');
        assert.equal(second[3].node, sub1, 'subagent run keeps DOM node identity on reconnect');
        assert.equal(second[4].node, wl2, 'second worklog run keeps DOM node identity on reconnect');
        assert.equal(wl2.dataset.worklogExpanded, '1', 'expanded worklog run keeps its state on reconnect');
    } finally {
        replayRoom.close();
    }
});

test('a tool separates two child launches (post-speech, inline immediately after root card, and inline tool->child->tool)', () => {
    // 1. Post-speech: child1 (:06) and child2 (:08) start grouped, then tool (:07) splits them.
    const postRoom = createRoom({ chatId: 42, projectId: 'proj-sep', asPanel: true, idPrefix: 'pchat-sep' });
    try {
        postRoom.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        postRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T11:00:00Z',
        });
        postRoom.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: ROOT,
            content: 'Launching helpers.', ts: '2026-12-06T11:00:05Z',
        });
        postRoom.emit('chat', subagentRow({ chatId: 42, id: 'sep-c1', role: 'first', ts: '2026-12-06T11:00:06Z' }));
        postRoom.emit('chat', subagentRow({ chatId: 42, id: 'sep-c2', role: 'second', ts: '2026-12-06T11:00:08Z' }));
        assert.deepEqual(
            summarize(mixedOutline(postRoom.messages)),
            [
                ['card', ROOT, null, []],
                ['bubble', 'Launching helpers.'],
                ['subagents', ROOT, ['sep-c1', 'sep-c2']],
            ],
            'adjacent children start grouped before intervening tool arrives',
        );

        postRoom.emit('log', toolFinishedLog({
            chatId: 42, tool: 'run_command', invocationId: 'inv-sep-07', ts: '2026-12-06T11:00:07Z',
        }));
        assert.deepEqual(
            summarize(mixedOutline(postRoom.messages)),
            [
                ['card', ROOT, null, []],
                ['bubble', 'Launching helpers.'],
                ['subagents', ROOT, ['sep-c1']],
                ['worklog', ROOT, '1 command'],
                ['subagents', ROOT, ['sep-c2']],
            ],
            'tool at :07 separates child1 (:06) and child2 (:08)',
        );
        assert.match(postRoom.card(ROOT).querySelector('[data-live-count]').textContent, /\b2 children\b/);
    } finally {
        postRoom.close();
    }

    // 2. Immediately after root card (no speech): child1 (:06) -> tool (:07) -> child2 (:08).
    const inlineRoom = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        inlineRoom.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        inlineRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T12:00:00Z',
        });
        inlineRoom.emit('chat', subagentRow({ id: 'inl-c1', role: 'first', ts: '2026-12-06T12:00:06Z' }));
        inlineRoom.emit('log', toolFinishedLog({
            tool: 'run_command', invocationId: 'inv-inl-07', ts: '2026-12-06T12:00:07Z',
        }));
        inlineRoom.emit('chat', subagentRow({ id: 'inl-c2', role: 'second', ts: '2026-12-06T12:00:08Z' }));
        assert.deepEqual(
            summarize(mixedOutline(inlineRoom.messages)),
            [
                ['card', ROOT, null, ['inl-c1']],
                ['worklog', ROOT, '1 command'],
                ['subagents', ROOT, ['inl-c2']],
            ],
            'immediately after root card: child1 stays inline, tool splits after card (not inverted above child1), child2 follows tool',
        );
        assert.match(inlineRoom.card(ROOT).querySelector('[data-live-count]').textContent, /\b2 children\b/);
    } finally {
        inlineRoom.close();
    }

    // 3. Immediately after root card: tool (:01) -> child (:02) -> tool (:03).
    // Inline worklog renders above inline subagents inside rootCard, so :01 and :02 stay inline while :03 splits after card.
    const sandwichRoom = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        sandwichRoom.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        sandwichRoom.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Root work', ts: '2026-12-06T12:30:00Z',
        });
        sandwichRoom.emit('log', toolFinishedLog({
            tool: 'read_file', invocationId: 'inv-sw-01', target: 'a.js', ts: '2026-12-06T12:30:01Z',
        }));
        sandwichRoom.emit('chat', subagentRow({ id: 'sw-c1', role: 'mid', ts: '2026-12-06T12:30:02Z' }));
        sandwichRoom.emit('log', toolFinishedLog({
            tool: 'edit_text', invocationId: 'inv-sw-03', target: 'a.js', ts: '2026-12-06T12:30:03Z',
        }));
        assert.deepEqual(
            summarize(mixedOutline(sandwichRoom.messages)),
            [
                ['card', ROOT, '1 read', ['sw-c1']],
                ['worklog', ROOT, '1 edit'],
            ],
            'tool (:01) stays inline above child (:02); edit (:03) splits after card rather than merging above child',
        );
    } finally {
        sandwichRoom.close();
    }
});

test('two photos or files separated by a recorded tool do not merge during replay, while adjacent media and child/receipt/untimed controls still merge', async () => {
    const history = [
        {
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
            role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
            content: 'Media and tools work', text: 'Media and tools work', ts: '2026-12-06T13:00:00Z',
        },
        {
            ...subagentRow({ chatId: 42, id: 'media-child', role: 'helper', event: 'completed', ts: '2026-12-06T13:00:02Z' }),
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
        // Photo 1 (:05) -> recorded root tool read_file (:10) -> Photo 2 (:15) + Photo 3 (:16)
        {
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
            role: 'assistant', msg_type: 'photo', task_id: ROOT,
            mime: 'image/png', image_base64: 'iVBORw0KGgo=', caption: 'Photo one',
            ts: '2026-12-06T13:00:05Z',
        },
        {
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 },
            role: 'assistant', msg_type: 'photo', task_id: ROOT,
            mime: 'image/png', image_base64: 'iVBORw0KGgo=', caption: 'Photo two',
            ts: '2026-12-06T13:00:15Z',
        },
        {
            history_id: 'chat:3', history_position: { source: 'chat', offset: 3 },
            role: 'assistant', msg_type: 'photo', task_id: ROOT,
            mime: 'image/png', image_base64: 'iVBORw0KGgo=', caption: 'Photo three',
            ts: '2026-12-06T13:00:16Z',
        },
        // File 1 (:20) -> recorded root tool run_command (:25) -> File 2 (:30) + File 3 (:31)
        // Between File 2 (:30) and File 3 (:31), a child tool (:30.5) and a receipt-only root tool (:30.7) must NOT split them!
        {
            history_id: 'chat:4', history_position: { source: 'chat', offset: 4 },
            role: 'assistant', msg_type: 'document', task_id: ROOT,
            filename: 'first.txt', mime: 'text/plain', download_url: '/api/files/download?f=1',
            ts: '2026-12-06T13:00:20Z',
        },
        {
            history_id: 'chat:5', history_position: { source: 'chat', offset: 5 },
            role: 'assistant', msg_type: 'document', task_id: ROOT,
            filename: 'second.txt', mime: 'text/plain', download_url: '/api/files/download?f=2',
            ts: '2026-12-06T13:00:30Z',
        },
        {
            history_id: 'chat:6', history_position: { source: 'chat', offset: 6 },
            role: 'assistant', msg_type: 'document', task_id: ROOT,
            filename: 'third.txt', mime: 'text/plain', download_url: '/api/files/download?f=3',
            ts: '2026-12-06T13:00:31Z',
        },
        {
            history_id: 'ev:root',
            role: 'system', system_type: 'task_evidence', task_id: ROOT,
            ts: '2026-12-06T13:00:35Z', task_terminal_status: 'completed', outcome_final: true,
            tool_calls: 4, tool_errors: 0,
            tool_evidence: {
                observations: [
                    { key: `tool:${ROOT}:untimed`, tool: 'list_files', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok' },
                    { key: `tool:${ROOT}:t-photo`, tool: 'read_file', target: 'fig.py', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', ts: '2026-12-06T13:00:10Z' },
                    { key: `tool:${ROOT}:t-file`, tool: 'run_command', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', ts: '2026-12-06T13:00:25Z' },
                    { key: `tool:${ROOT}:t-receipt`, tool: 'finish_task', fact: 'settled', live: false, receipt: true, hostError: false, status: 'ok', ts: '2026-12-06T13:00:30.700Z' },
                ],
            },
        },
        {
            history_id: 'ev:child',
            role: 'system', system_type: 'task_evidence', task_id: 'media-child',
            ts: '2026-12-06T13:00:35Z', task_terminal_status: 'completed', outcome_final: true,
            tool_calls: 1, tool_errors: 0,
            tool_evidence: {
                observations: [
                    { key: 'tool:media-child:c-mid', tool: 'search_code', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', ts: '2026-12-06T13:00:30.500Z' },
                ],
            },
        },
    ];
    const room = createRoom({
        chatId: 42, projectId: 'proj-media-wl', asPanel: true, idPrefix: 'pchat-media-wl', history,
    });
    try {
        await room.instance.refreshHistory({ revision: 1 });
        const outline = mixedOutline(room.messages);
        assert.deepEqual(
            summarize(outline),
            [
                ['card', ROOT, '1 read', ['media-child']],
                ['photos', 1],
                ['worklog', ROOT, '1 read'],
                ['photos', 2],
                ['files', 1],
                ['worklog', ROOT, '1 command'],
                ['files', 2],
            ],
            'photos and files split across recorded root tools during replay, while adjacent media merges across child/receipt/untimed calls',
        );
        // Child tool stays strictly scoped inline inside child card.
        const childCard = room.card('media-child');
        const childWl = childCard.children.find((c) => c.classList?.contains('chat-worklog'));
        assert.ok(childWl && !childWl.hidden);
        assert.equal(childWl.querySelector('.chat-worklog-counts').textContent, '1 search');
        // Untimed root tool stays inline without inventing a timestamp.
        const rootCard = room.card(ROOT);
        const inlineWl = rootCard.children.find((c) => c.classList?.contains('chat-worklog'));
        assert.equal(inlineWl.dataset.ts, undefined, 'untimed inline worklog has no fabricated timestamp');

        // Reconnect replay of the same window deduplicates all photos, files, and worklog runs in place.
        const photoRun1 = outline[1].node;
        const wlRun1 = outline[2].node;
        const photoRun2 = outline[3].node;
        const fileRun1 = outline[4].node;
        const wlRun2 = outline[5].node;
        const fileRun2 = outline[6].node;
        room.emit('open', { previouslyConnected: true });
        await new Promise((resolve) => setTimeout(resolve, 25));
        const afterReconnect = mixedOutline(room.messages);
        assert.deepEqual(summarize(afterReconnect), summarize(outline), 'reconnect preserves exact media + worklog layout');
        assert.equal(afterReconnect[1].node, photoRun1);
        assert.equal(afterReconnect[2].node, wlRun1);
        assert.equal(afterReconnect[3].node, photoRun2);
        assert.equal(afterReconnect[4].node, fileRun1);
        assert.equal(afterReconnect[5].node, wlRun2);
        assert.equal(afterReconnect[6].node, fileRun2);
    } finally {
        room.close();
    }
});

test('child tool scope, concurrent parents, and dateless rows preserve boundaries without inventing timestamps', () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'root-a',
            content: 'Root A', ts: '2026-12-06T14:00:00Z',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'root-b',
            content: 'Root B', ts: '2026-12-06T14:00:02Z',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, system_type: 'proactive_message', task_id: 'root-a',
            content: 'Checkpoint', ts: '2026-12-06T14:00:05Z',
        });
        // Interleaved tools from root-a and root-b must not merge across each other.
        room.emit('log', toolFinishedLog({
            taskId: 'root-a', tool: 'run_command', invocationId: 'inv-a1', ts: '2026-12-06T14:00:06Z',
        }));
        room.emit('log', toolFinishedLog({
            taskId: 'root-b', tool: 'search_code', invocationId: 'inv-b1', ts: '2026-12-06T14:00:07Z',
        }));
        room.emit('log', toolFinishedLog({
            taskId: 'root-a', tool: 'edit_text', invocationId: 'inv-a2', target: 'x.js', ts: '2026-12-06T14:00:08Z',
        }));
        // Child launched under root-a at :09 with its own tool call at :10 must stay scoped inside child card.
        room.emit('chat', subagentRow({
            id: 'child-a', parent: 'root-a', root: 'root-a', role: 'scout', ts: '2026-12-06T14:00:09Z',
        }));
        room.emit('log', toolFinishedLog({
            taskId: 'child-a', tool: 'read_file', invocationId: 'inv-ca1', target: 'child.js', ts: '2026-12-06T14:00:10Z',
        }));
        // Dateless child and dateless tool on root-a stay inline without invented timestamps.
        room.emit('chat', subagentRow({
            id: 'child-dateless', parent: 'root-a', root: 'root-a', role: 'nodate', ts: 'not-a-date',
        }));
        room.emit('log', toolFinishedLog({
            taskId: 'root-a', tool: 'list_files', invocationId: 'inv-a-nodate', ts: 'not-a-date',
        }));

        assert.deepEqual(
            summarize(mixedOutline(room.messages)),
            [
                ['card', 'root-a', '1 read', ['child-dateless']],
                ['card', 'root-b', null, []],
                ['bubble', 'Checkpoint'],
                ['worklog', 'root-a', '1 command'],
                ['worklog', 'root-b', '1 search'],
                ['worklog', 'root-a', '1 edit'],
                ['subagents', 'root-a', ['child-a']],
            ],
            'concurrent parents stay separated, child tools stay inside child card, and dateless items stay inline',
        );
        const childCard = room.card('child-a');
        const childWl = childCard.children.find((c) => c.classList?.contains('chat-worklog'));
        assert.ok(childWl && !childWl.hidden);
        assert.equal(childWl.querySelector('.chat-worklog-counts').textContent, '1 read');
        assert.equal(room.card('child-dateless').dataset.ts, undefined, 'no fabricated timestamp on dateless child');
    } finally {
        room.close();
    }
});
