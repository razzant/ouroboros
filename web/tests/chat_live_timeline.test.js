import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { isBareExecutorChip } from '../modules/harness_presentation.js';
import { directSubagentNodes, roomEpisodeWork, selectScrollStep } from '../modules/chat_live_timeline.js';
import { avatarImage, avatarLabel, avatarStack } from '../modules/subagent_avatars.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const ROOT = 'syn-root-1';

function createRoom({ chatId = 1, projectId = '', idPrefix = 'chat', asPanel = false, history = [] } = {}) {
    const env = installDom(async (url) => ({
        ok: true,
        json: async () => (String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }),
    }));
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: {
            on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
            isConnected: () => true,
            send() { return { status: 'sent', clientMessageId: 'cm-1' }; },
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
    const inputArea = env.mount.querySelector(`[id="${idPrefix}-input-area"]`);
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
        inputArea,
        input,
        emit,
        seedCensus,
        card: (id) => walkCard(messages, id),
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

function emitSubagent(room, {
    id,
    parent = ROOT,
    role = 'researcher',
    event = 'running',
    content = 'Inspecting files',
    ts = '2026-12-05T14:09:10Z',
    model = 'openai/gpt-5-syn',
    extra = {},
}) {
    room.emit('chat', {
        role: 'system',
        is_progress: true,
        task_id: id,
        subagent_task_id: id,
        parent_task_id: parent,
        root_task_id: ROOT,
        delegation_role: 'subagent',
        subagent_role: role,
        subagent_event: event,
        content,
        model,
        ts,
        ...extra,
    });
}

test('real driver marks come from the offline bundle, independent of the child role or model', () => {
    const children = ['agy','claude','codex','unknown'].map(harness=>({executorChip:{harness}}));
    const stack = avatarStack(children);
    for (const name of ['antigravity.png','claude.svg','codex.svg']) assert.ok(stack.includes(`/static/providers/t3-${name}`));
    assert.match(stack, /\+1</); assert.doesNotMatch(avatarImage({role:'claude',executorChip:{harness:'https://test.invalid/icon'}}), /<img|https:/);
});

test('grouped nested subagents render one button with max 3 overlapped colored avatars +N, truthful status/elapsed, and canonical child rows without duplication', () => {
    for (const roomOpts of [
        { chatId: 1, asPanel: false, idPrefix: 'chat' },
        { chatId: 42, projectId: 'proj-syn', asPanel: true, idPrefix: 'pchat-syn' },
    ]) {
        const room = createRoom(roomOpts);
        try {
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
            room.emit('chat', {
                role: 'assistant', is_progress: true, task_id: ROOT, narration: true,
                content: 'Coordinating synthesis checks', ts: '2026-12-05T14:08:00Z',
            });
            // Non-child tool call and review must NOT be counted as subagents.
            room.emit('log', {
                data: {
                    type: 'tool_call_finished', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'read_file', invocation_id: 'inv-1', ok: true, ts: '2026-12-05T14:08:05Z',
                },
            });
            const rootCard = room.card(ROOT);
            assert.equal(rootCard.querySelector('[data-subagents-toggle]'), null, 'no subagents button without children');

            // Spawn 5 synthetic children: 3 running, 2 completed.
            for (const [id, role, event, ts] of [
                ['syn-c1', 'code-lens', 'running', '2026-12-05T14:08:10Z'],
                ['syn-c2', 'test-runner', 'running', '2026-12-05T14:08:15Z'],
                ['syn-c3', 'doc-audit', 'running', '2026-12-05T14:08:20Z'],
                ['syn-c4', 'lint-check', 'completed', '2026-12-05T14:08:25Z'],
                ['syn-c5', 'diff-scan', 'completed', '2026-12-05T14:08:30Z'],
            ]) {
                emitSubagent(room, {
                    id, role, event, ts,
                    extra: event === 'completed' ? { status: 'completed', result: 'Verified cleanly.' } : {},
                });
            }

            const container = rootCard.children.find((node) => node.classList.contains('chat-subagents'));
            assert.ok(container, 'parent has canonical .chat-subagents container');
            assert.equal(container.dataset.groupExpanded, '0', 'grouped subagents start collapsed behind one button');
            assert.equal(container.dataset.subagentCount, '5');

            const directKids = directSubagentNodes(container);
            assert.equal(directKids.length, 5, 'exact 5 canonical child cards, zero duplication');

            const toggleBtn = container.querySelector('[data-subagents-toggle]');
            assert.ok(toggleBtn, 'single grouped toggle button exists');
            assert.equal(toggleBtn.tagName, 'BUTTON');
            assert.equal(toggleBtn.getAttribute('aria-expanded'), 'false');

            const avatarsHtml = toggleBtn.querySelector('.chat-subagents-avatars').innerHTML;
            const stackedMatches = avatarsHtml.match(/class="chat-agent-circle"/g) || [];
            assert.equal(stackedMatches.length, 3, 'max 3 overlapped colored avatars');
            assert.match(avatarsHtml, /class="chat-agent-overflow"[^>]*>\+2</, '+2 overflow badge');
            assert.equal(toggleBtn.querySelector('[data-subagents-count]').textContent, '5 subagents');
            assert.equal(toggleBtn.querySelector('.chat-subagents-status-text').textContent, '3 Working · 2 Done');

            // Each canonical child card keeps its own matching colored avatar slot.
            for (const kid of directKids) {
                assert.ok(kid.querySelector('.chat-row-avatar'), `child ${kid.dataset.taskId} has avatar slot`);
                assert.equal(kid.querySelector('[data-turn-into-project]'), null, 'child carries no root conversion control');
            }

            // Expand group in place: button node identity and focus are preserved across live updates.
            toggleBtn.focus();
            toggleBtn.click();
            assert.equal(container.dataset.groupExpanded, '1');
            assert.equal(toggleBtn.getAttribute('aria-expanded'), 'true');
            assert.equal(document.activeElement, toggleBtn);

            // Live update to child 1 patches in place without replacing button or collapsing group.
            emitSubagent(room, {
                id: 'syn-c1', role: 'code-lens', event: 'progress',
                content: 'Checking second module', ts: '2026-12-05T14:09:00Z',
            });
            assert.equal(container.querySelector('[data-subagents-toggle]'), toggleBtn, 'toggle button patched in place');
            assert.equal(container.dataset.groupExpanded, '1', 'expansion preserved across live updates');
            assert.equal(document.activeElement, toggleBtn, 'focus preserved across live updates');
            assert.equal(directSubagentNodes(container).length, 5, 'still zero duplication');

            // Clicking a single child's existing Details button opens only that child's details.
            const kid1 = room.card('syn-c1');
            const kid2 = room.card('syn-c2');
            kid1.querySelector('[data-live-disclosure]').click();
            assert.equal(kid1.dataset.expanded, '1');
            assert.equal(kid2.dataset.expanded, '0');
        } finally {
            room.close();
        }
    }
});

test('nested grandchildren group recursively and exact reveal opens collapsed ancestor subagent groups', async () => {
    const history = [
        { history_id: 'h1', role: 'assistant', is_progress: true, task_id: ROOT, narration: true, content: 'Root step', ts: '2026-12-05T14:00:00Z' },
        {
            history_id: 'h2', role: 'system', is_progress: true, task_id: 'syn-mid',
            subagent_task_id: 'syn-mid', parent_task_id: ROOT, root_task_id: ROOT,
            delegation_role: 'subagent', subagent_role: 'mid-worker', subagent_event: 'running',
            content: 'Mid progress', ts: '2026-12-05T14:00:05Z',
        },
        {
            history_id: 'h3', role: 'assistant', is_progress: true, narration: true, task_id: 'syn-leaf',
            subagent_task_id: 'syn-leaf', parent_task_id: 'syn-mid', root_task_id: ROOT,
            delegation_role: 'subagent', subagent_role: 'leaf-scout', subagent_event: 'progress',
            content: 'Leaf narration row', ts: '2026-12-05T14:00:10Z',
            row_address: 'row:1@2026-12-05T14:00:10Z#leaf00000001',
        },
    ];
    const room = createRoom({ history });
    try {
        await room.instance.refreshHistory?.();
        // Wait a microtask for history hydration to complete.
        await new Promise((resolve) => setTimeout(resolve, 20));
        const rootCard = room.card(ROOT);
        const midCard = room.card('syn-mid');
        const leafCard = room.card('syn-leaf');
        assert.ok(rootCard && midCard && leafCard, 'replayed root, child, and grandchild mounted');

        const rootGroup = rootCard.children.find((node) => node.classList.contains('chat-subagents'));
        const midGroup = midCard.children.find((node) => node.classList.contains('chat-subagents'));
        assert.equal(rootGroup.dataset.groupExpanded, '0', 'root subagent group starts collapsed');
        assert.equal(midGroup.dataset.groupExpanded, '0', 'nested child subagent group starts collapsed');
        assert.equal(directSubagentNodes(rootGroup).length, 1);
        assert.equal(directSubagentNodes(midGroup).length, 1);

        // Reveal an exact row inside the leaf grandchild: ancestor groups and cards must open cleanly.
        await room.instance.revealSource?.('row:1@2026-12-05T14:00:10Z#leaf00000001');
        assert.equal(rootGroup.dataset.groupExpanded, '1', 'root subagent group opened for exact reveal');
        assert.equal(midGroup.dataset.groupExpanded, '1', 'nested subagent group opened for exact reveal');
        assert.equal(leafCard.dataset.expanded, '1', 'leaf card Details opened for exact reveal');
    } finally {
        room.close();
    }
});

test('current step stays with the reader, separate from translation/navigation, and leaves on outage', async () => {
    const room = createRoom();
    try {
        await new Promise(resolve => setTimeout(resolve,0));
        room.seedCensus([{activity_id: ROOT,phase:'working'}]);
        const say = (text, sec) => room.emit('chat', {role:'assistant',is_progress:true,narration:true,task_id:ROOT,content:text,ts:`2026-12-05T14:00:${sec}Z`});
        say('First authored note', '01');
        const feed = room.messages, jump = document.byId.get('chat-scroll-bottom'), step = document.byId.get('chat-scroll-step');
        room.input.value = 'Draft text';
        Object.defineProperty(feed, 'scrollHeight', {get: () => 2000, set() {}}); feed.clientHeight = 450;
        feed.listeners.get('wheel')[0]({type:'wheel',deltaY:-300,timeStamp:800,target:feed});
        feed.scrollTop = 320; feed.listeners.get('scroll')[0]();
        say('New authored note', '02');
        assert.equal(step.textContent, 'New authored note'); assert.equal(step.hidden,false);
        assert.equal(jump.getAttribute('aria-describedby'),step.id); assert.ok(!jump.getAttribute('aria-label').includes('authored'));
        assert.equal(feed.scrollTop,320); assert.equal(room.input.value,'Draft text');
        room.emit('close',{}); assert.equal(step.hidden,true); assert.equal(step.textContent,'');
    } finally { room.close(); }
});

test('compact nested rows hide duplicate bare harness chips, keep accessible avatar names, model metadata, exceptions, and Details', () => {
    const room = createRoom({ chatId: 42, projectId: 'proj-syn', asPanel: true, idPrefix: 'pchat-syn' });
    try {
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('chat', {
            role: 'assistant', is_progress: true, task_id: ROOT, narration: true,
            content: 'Coordinating helpers', ts: '2026-12-06T07:45:00Z',
        });
        emitSubagent(room, {
            id: 'syn-claude', role: 'ui-audit', event: 'running', content: 'Reviewing cards',
            ts: '2026-12-06T07:45:05Z',
            extra: {
                executor_route: 'claude=claude-opus-5-5',
                requested_executor_route: { kind: 'agent_session', target_id: 'claude=claude-opus-5-5' },
            },
        });
        emitSubagent(room, {
            id: 'syn-codex-blocked', role: 'patch-check', event: 'failed', content: 'Blocked pin',
            ts: '2026-12-06T07:45:06Z',
            extra: {
                status: 'failed',
                reason_code: 'subagent_executor_unavailable',
                executor_route: 'codex=gpt-5.5',
                requested_executor_route: { kind: 'agent_session', target_id: 'codex=gpt-5.5' },
            },
        });

        const claudeCard = room.card('syn-claude');
        const claudeAvatar = claudeCard.querySelector('.chat-row-avatar');
        assert.equal(claudeAvatar.getAttribute('role'), 'img');
        assert.equal(claudeAvatar.getAttribute('aria-label'), 'Claude Code');
        assert.equal(claudeAvatar.hasAttribute('aria-hidden'), false);
        assert.equal(Object.hasOwn(claudeAvatar.dataset, 'i18nAuthored'), true);
        assert.equal(avatarLabel({ executorChip: { harness: 'codex' } }), 'Codex');
        assert.equal(avatarLabel({}), 'Subagent');

        const claudeMeta = claudeCard.querySelector('[data-live-meta]').innerHTML;
        assert.match(claudeMeta, /class="chat-live-meta-part chat-live-meta-executor-part" data-executor-detail-only="1"/,
            'redundant bare Claude Code chip is isolated as a hideable meta part with its own trailing separator');
        assert.match(claudeMeta, /<span class="chat-live-meta-part"><span class="chat-live-meta-text">requested claude-opus-5-5/,
            'model metadata stands cleanly as its own meta part with no leading dot');
        const claudeFacts = claudeCard.querySelector('[data-live-facts]').innerHTML;
        assert.match(claudeFacts, /<dt>Executor<\/dt><dd>[^<]*Claude Code[^<]*<\/dd>/, 'exact harness stays in Details');

        assert.equal(isBareExecutorChip({label: 'Claude Code · last update'}), false, 'a progress observation is not a bare executor');
        const blockedMeta = room.card('syn-codex-blocked').querySelector('[data-live-meta]').innerHTML;
        assert.match(blockedMeta, /class="chat-live-meta-part chat-live-meta-executor-part" data-executor-detail-only="0"/,
            'genuine exception chip (Codex · blocked) stays visible');

        emitSubagent(room, { id: 'syn-agy', event: 'completed',
            extra: { status: 'completed', executor_route: 'agy', result: 'Report' } });
        const agy = room.card('syn-agy');
        assert.equal(agy.querySelector('.chat-row-avatar').getAttribute('aria-label'), 'Antigravity');
        assert.match(agy.querySelector('[data-live-meta]').innerHTML, /data-executor-detail-only="1"[^>]*>[\s\S]+run outcome unknown/);
        assert.match(agy.querySelector('[data-live-facts]').innerHTML, /Antigravity[^<]+outcome is unknown/);

        const uiCss = readFileSync(new URL('../ui.css', import.meta.url), 'utf8');
        const styleCss = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
        assert.match(uiCss, /--voice-ouroboros-tray:\s*#832336;/, 'dark theme uses opaque lighter cherry voice step');
        assert.match(uiCss, /--voice-ouroboros-tray:\s*#faebec;/, 'light theme uses slightly deeper rose tint of the card voice');
        assert.doesNotMatch(styleCss, /\.chat-live-card:not\(\.subagent\):not\(\[data-portal="1"\]\):not\(\[data-inert="1"\]\)\[data-finished="0"\]\s*\{\s*background:\s*transparent/,
            'live root cards keep the ordinary Ouroboros voice card surface and rest shadow');
        assert.match(styleCss, /\.chat-subagents\[data-subagent-count\]\s*>\s*\.chat-live-card\.subagent\s*>\s*\.chat-live-foot\s+\.chat-live-meta-executor-part\[data-executor-detail-only="1"\]\s*\{\s*display:\s*none;\s*\}/,
            'CSS hides only the redundant bare harness chip in compact nested subagent rows');
    } finally {
        room.close();
    }
});

test('compact step disclosure reads only confirmed room/episode update_focus, distinguishes a model thinking call from other active work, never appends task duration, and updates in place', () => {
    for (const roomOpts of [
        { chatId: 1, asPanel: false, idPrefix: 'chat' },
        { chatId: 42001, projectId: 'proj-syn', asPanel: true, idPrefix: 'pchat-syn' },
    ]) {
        const room = createRoom(roomOpts);
        try {
            const work = (focus, activity = 'working') => ({
                work_id: ROOT,
                room: roomOpts.chatId,
                name: 'Synthetic check',
                live: true,
                confirmed: true,
                activity,
                episode: { task_id: ROOT, live: true },
                members: { ids: [ROOT], states: {} },
                ...(focus ? { focus } : {}),
            });
            // Narration, provider reasoning, host traces, tool calls, and foreign-room focus alone never mint Thinking.
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }], [
                {
                    work_id: ROOT, room: 99999, name: 'Foreign room', live: true, confirmed: true, activity: 'working',
                    episode: { task_id: ROOT, live: true },
                    focus: { text: 'Foreign room secret note', at: '2026-12-06T07:46:30Z' },
                },
            ]);
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
                content: 'Checking tray tokens across light and dark themes', ts: '2026-12-06T07:45:50Z',
            });
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, reasoning: true, task_id: ROOT,
                content: 'PRIVATE_PROVIDER_CHAIN_OF_THOUGHT', ts: '2026-12-06T07:45:55Z',
            });
            room.emit('chat', {
                role: 'system', system_type: 'host_progress', is_progress: true, narration: false, task_id: ROOT,
                content: 'HOST_INTERNAL_TRACE_NOTE', ts: '2026-12-06T07:45:58Z',
            });
            room.emit('log', {
                data: {
                    type: 'tool_call_finished', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'read_file', invocation_id: 'inv-syn-1', ok: true, ts: '2026-12-06T07:45:59Z',
                },
            });
            const card = room.card(ROOT);
            assert.equal(card.querySelector('[data-live-thinking]'), null, 'no Thinking block without confirmed room/episode update_focus');

            // Confirmed live working update_focus mounts the compact disclosure in place.
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }], [
                { ...work({ text: 'Auditing CSS tokens · mapped voice steps · testing rows', at: '2026-12-06T07:46:00Z' }), call: 'thinking' },
            ]);
            const thinking = card.querySelector('[data-live-thinking]');
            assert.ok(thinking && !thinking.hidden, 'root card renders compact live Thinking disclosure');
            const btn = thinking.querySelector('[data-thinking-toggle]');
            const body = thinking.querySelector('.chat-thinking-body');
            const label = thinking.querySelector('.chat-thinking-label');
            const preview = thinking.querySelector('.chat-thinking-preview');
            const time = thinking.querySelector('.chat-thinking-time');
            const textEl = thinking.querySelector('.chat-thinking-text');
            assert.equal(btn.getAttribute('aria-expanded'), 'false', 'starts collapsed');
            assert.equal(body.hidden, true);
            assert.ok(body.id.includes(`-${roomOpts.chatId}-`), 'a portal and its home do not share aria-controls targets');
            assert.equal(btn.getAttribute('aria-controls'), body.id);
            assert.equal(label.textContent, 'Thinking', 'active working phase reads Thinking (never a model name)');
            assert.equal(preview.textContent, 'Auditing CSS tokens · mapped voice steps · testing rows');
            assert.equal(Object.hasOwn(preview.dataset, 'i18nAuthored'), true, 'authored focus text stays untranslated');
            assert.equal(Object.hasOwn(textEl.dataset, 'i18nAuthored'), true, 'expanded focus text stays untranslated');
            assert.equal(time.hidden, false, 'host focus time is shown');

            room.emit('close', {});
            assert.equal(label.hidden, true);
            assert.equal(label.textContent, '');
            assert.equal(preview.hidden, false);
            assert.equal(preview.textContent, textEl.textContent);
            assert.equal(btn.getAttribute('aria-labelledby'), body.id);
            room.emit('open', { previouslyConnected: true });
            assert.equal(label.hidden, true, 'a socket opening alone does not prove the task is thinking');
            // Expand in place: focus and button identity persist across live updates; single latest note replaces cleanly.
            btn.focus();
            btn.click();
            assert.equal(btn.getAttribute('aria-expanded'), 'true');
            assert.equal(body.hidden, false);
            assert.equal(document.activeElement, btn);

            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }], [
                work({ text: 'Verifying contrast · tray updated · running tests', at: '2026-12-06T07:46:20Z' }, 'working'),
            ]);
            assert.equal(card.querySelector('[data-thinking-toggle]'), btn, 'button node patched in place');
            assert.equal(btn.getAttribute('aria-expanded'), 'true', 'open state preserved across live updates');
            assert.equal(document.activeElement, btn, 'focus preserved across live updates');
            assert.equal(label.hidden, false);
            assert.ok(!btn.getAttribute('aria-labelledby'));
            assert.equal(label.textContent, 'Current step', 'ongoing work without a thinking call is not Thinking');
            assert.equal(textEl.textContent, 'Verifying contrast · tray updated · running tests', 'only the single latest public update_focus note is shown');
            assert.ok(!textEl.textContent.includes('PRIVATE_PROVIDER_CHAIN_OF_THOUGHT'));
            assert.ok(!textEl.textContent.includes('HOST_INTERNAL_TRACE_NOTE'));
            assert.ok(!textEl.textContent.includes('Foreign room secret note'));

            // Non-working phases (queued, waiting, paused) NEVER say Thinking.
            for (const phase of ['queued', 'waiting', 'paused']) {
                room.seedCensus([{ activity_id: ROOT, phase, cancelable: true }], [
                    work({ text: 'Verifying contrast · tray updated · running tests', at: '2026-12-06T07:46:20Z' }, phase),
                ]);
                assert.equal(label.hidden, true, `${phase} keeps the saved note without a status prefix`);
            }

            // A settled disclosure still opens and closes without losing its note or time.
            room.emit('log', {
                data: {
                    type: 'task_done', task_id: ROOT, chat_id: roomOpts.chatId, status: 'completed',
                    duration_sec: 14, ts: '2026-12-06T07:46:30Z',
                },
            });
            assert.equal(label.hidden, true);
            btn.click();
            assert.equal(btn.getAttribute('aria-expanded'), 'false');
            assert.equal(preview.textContent, textEl.textContent);
            assert.equal(preview.hidden, false);
            assert.equal(time.hidden, false);
            assert.equal(roomEpisodeWork({ works: [work({ text: 'x', at: '2026-12-06T07:46:00Z' })] }, 99999, ROOT), null);
        } finally {
            room.close();
        }
    }
});

test('WebKit scenario: scrolled up with two subagent rows and New activity, published update_focus appears in .chat-scroll-step with exact room/task/time precedence', async () => {
    for (const roomOpts of [
        { chatId: 1, asPanel: false, idPrefix: 'chat' },
        { chatId: 42001, projectId: 'proj-syn-webkit', asPanel: true, idPrefix: 'pchat-webkit' },
    ]) {
        const room = createRoom(roomOpts);
        try {
            await new Promise((resolve) => setTimeout(resolve, 0));
            const feed = room.messages;
            const jump = room.env.mount.querySelector('.chat-scroll-bottom-btn');
            const step = room.env.mount.querySelector('.chat-scroll-step');
            room.input.value = 'Unsent draft';
            Object.defineProperty(feed, 'scrollHeight', { get: () => 2400, set() {} });
            feed.clientHeight = 450;

            // Root task runs with two subagents and NO narration chat frame — only update_focus via state snapshot.
            const liveWork = (focus, extra = {}) => ({
                work_id: ROOT,
                room: roomOpts.chatId,
                name: 'T3 feed polish',
                live: true,
                confirmed: true,
                activity: 'working',
                episode: { task_id: ROOT, live: true },
                members: { ids: [ROOT, 'syn-w1', 'syn-w2'], states: {} },
                ...(focus ? { focus } : {}),
                ...extra,
            });
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }], [
                liveWork({ text: 'Inspecting focus pipeline · mapped state · checking UI', at: '2026-12-06T07:47:00Z' }),
            ]);
            // User scrolls up into earlier history.
            feed.listeners.get('wheel')[0]({ type: 'wheel', deltaY: -400, timeStamp: 900, target: feed });
            feed.scrollTop = 280;
            feed.listeners.get('scroll')[0]();

            // Two subagent rows arrive while reading above -> ↓ marks New activity and .chat-scroll-step shows update_focus!
            emitSubagent(room, { id: 'syn-w1', role: 'claude-worker', event: 'running', content: 'Scanning layout', ts: '2026-12-06T07:47:02Z' });
            emitSubagent(room, { id: 'syn-w2', role: 'codex-worker', event: 'running', content: 'Checking tokens', ts: '2026-12-06T07:47:03Z' });

            assert.equal(jump.getAttribute('aria-label'), 'New activity — scroll to latest message');
            assert.equal(step.hidden, false, '.chat-scroll-step is visible for published update_focus');
            assert.equal(step.textContent, 'Inspecting focus pipeline · mapped state · checking UI');
            assert.equal(jump.getAttribute('aria-describedby'), step.id);
            assert.equal(feed.scrollTop, 280, 'reading position stays untouched');
            assert.equal(room.input.value, 'Unsent draft', 'composer draft stays untouched');

            // A newer update_focus in a subsequent state snapshot updates .chat-scroll-step in place.
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }], [
                liveWork({ text: 'Patching scroll-step · wired works.focus · verifying', at: '2026-12-06T07:47:15Z' }),
            ]);
            assert.equal(step.textContent, 'Patching scroll-step · wired works.focus · verifying');

            // A newer narration outranks an older update_focus; an older narration does not overwrite a newer update_focus.
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
                content: 'Stale earlier narration', ts: '2026-12-06T07:47:05Z',
            });
            assert.equal(step.textContent, 'Patching scroll-step · wired works.focus · verifying', 'older narration never overwrites newer update_focus');
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, task_id: ROOT,
                content: 'Fresh later narration', ts: '2026-12-06T07:47:25Z',
            });
            assert.equal(step.textContent, 'Fresh later narration', 'newer narration beats older update_focus');

            // Multi-work room prefixes winning note with its own confirmed work name; foreign/unconfirmed/ended works ignored.
            const multi = selectScrollStep({
                chatId: roomOpts.chatId,
                works: [
                    liveWork({ text: 'First focus', at: '2026-12-06T07:48:10.982101Z' }),
                    {
                        work_id: 'syn-root-2', room: roomOpts.chatId, name: 'Second work', live: true, confirmed: true,
                        episode: { task_id: 'syn-root-2', live: true },
                        focus: { text: 'Second focus', at: '2026-12-06T07:48:10.982842Z' },
                    },
                    {
                        work_id: 'syn-other', room: 999999, name: 'Foreign', live: true, confirmed: true,
                        episode: { task_id: 'syn-other', live: true },
                        focus: { text: 'Foreign focus', at: '2026-12-06T07:59:00Z' },
                    },
                    {
                        work_id: 'syn-unconf', room: roomOpts.chatId, name: 'Unconfirmed', live: true, confirmed: false,
                        episode: { task_id: 'syn-unconf', live: true },
                        focus: { text: 'Unconfirmed focus', at: '2026-12-06T07:59:00Z' },
                    },
                ],
                activeDirectActivities: new Map(),
                liveCardRecords: new Map(),
                isForegroundLiveCard: () => true,
                isPortal: () => false,
            });
            assert.equal(multi.note, 'Second work: Second focus');
            assert.equal(multi.taskId, 'syn-root-2');

            // Outage clears .chat-scroll-step cleanly.
            room.emit('close', {});
            assert.equal(step.hidden, true);
            assert.equal(step.textContent, '');
        } finally {
            room.close();
        }
    }
});
