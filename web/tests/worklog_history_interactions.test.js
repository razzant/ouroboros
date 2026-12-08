import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { createTimelineAnchors } from '../modules/chat_render_batch.js';
import { createHistoryReveal } from '../modules/chat_history_reveal.js';
import { createTaskEpisodes } from '../modules/task_episodes.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const ROOT = 'wl-hist-root';

function box(top, bottom) {
    return { top, bottom, left: 0, right: 600, width: 600, height: bottom - top };
}

function makeAnchorNode(bounds, classes = []) {
    const node = {
        bounds,
        dataset: {},
        children: [],
        isConnected: true,
        hidden: false,
        parentElement: null,
        parentNode: null,
        scrollTop: 0,
        scrollHeight: 0,
        clientHeight: 0,
    };
    node.classList = { contains: (value) => classes.includes(value) };
    node.getBoundingClientRect = () => node.bounds;
    node.getClientRects = () => (node.hidden || (node.bounds.width <= 0 && node.bounds.height <= 0) ? [] : [node.bounds]);
    node.matches = (selector) => selector.split(',').some((part) => {
        const trimmed = part.trim();
        if (trimmed === '[data-history-id]') return Boolean(node.dataset?.historyId);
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
    node.querySelector = (selector) => node.querySelectorAll(selector)[0] || null;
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
}

function createRoom({ chatId = 1, projectId = '', idPrefix = 'chat', asPanel = false, fetchImpl = null } = {}) {
    const defaultFetch = async (url) => ({
        ok: true,
        json: async () => (String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: [], has_more: false, page_cursor: 'p0', window: { complete: true } }
            : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }),
    });
    const env = installDom(fetchImpl || defaultFetch);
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
    const emit = (channel, payload) => handlers.get(channel)?.({ chat_id: chatId, ...payload });
    const seedCensus = (activities, works = [], extra = {}) => instance.hydrateStateSnapshot({
        supervisor_ready: true,
        active_chat_activities_complete: true,
        active_chat_activities: activities.map((a) => ({ chat_id: chatId, kind: 'managed_task', ...a })),
        works,
        works_complete: true,
        ...extra,
    });
    const clickOlder = async () => {
        const btn = messages.querySelector('.chat-load-older')?.querySelector('.chat-load-older-btn');
        assert.ok(btn && !btn.hidden, 'Load older button is visible');
        for (const handler of btn.listeners.get('click') || []) await handler({ target: btn });
    };
    return {
        env,
        instance,
        messages,
        emit,
        seedCensus,
        clickOlder,
        card: (id) => walkCard(messages, id),
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

function setRect(node, top, bottom) {
    const r = box(top, bottom);
    node.getBoundingClientRect = () => r;
    node.getClientRects = () => (node.hidden || bottom <= top ? [] : [r]);
}

function pagePayload(messages, pageCursor, nextCursor = null) {
    return {
        profile_scope: PREVIEW_SCOPE,
        messages,
        page_cursor: pageCursor,
        next_cursor: nextCursor,
        has_more: Boolean(nextCursor),
        window: { complete: !nextCursor },
    };
}

test('1) work-log reading anchor preserves owning task, invocation, and history coordinate across rebuilds and page departure', () => {
    const messages = makeAnchorNode(box(0, 400));
    messages.offsetHeight = 400;
    messages.scrollTop = 500;

    const rootCard = makeAnchorNode(box(-300, -220), ['chat-live-card']);
    rootCard.dataset.taskId = ROOT;
    rootCard.dataset.historySource = 'progress';
    rootCard.dataset.historyOffset = '77';

    const splitRun = makeAnchorNode(box(24, 140), ['chat-worklog', 'chat-worklog-run']);
    splitRun.dataset.worklogFor = ROOT;
    splitRun.dataset.worklogRun = '1';
    splitRun.dataset.ts = String(Date.parse('2026-12-06T10:00:15Z'));
    const splitBtn = makeAnchorNode(box(30, 68), ['chat-worklog-btn']);
    const splitList = makeAnchorNode(box(68, 140), ['chat-worklog-list']);
    splitList.hidden = true;
    const row1 = makeAnchorNode(box(0, 0), ['chat-worklog-row']);
    row1.dataset.worklogKey = `tool:${ROOT}:inv-2`;
    const row2 = makeAnchorNode(box(0, 0), ['chat-worklog-row']);
    row2.dataset.worklogKey = `tool:${ROOT}:inv-3`;
    splitList.append(row1, row2);
    splitRun.append(splitBtn, splitList);
    messages.append(rootCard, splitRun);

    const records = new Map([
        [ROOT, { root: rootCard, groupId: ROOT, historyIds: new Set(['progress:77']), items: [] }],
    ]);
    const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });

    // 1a. Header anchor on collapsed split work-log run serializes owning task, first invocation key, and history coordinate.
    const savedRun = anchors.serializeTimelineAnchor();
    assert.equal(savedRun.worklogTaskId, ROOT);
    assert.equal(savedRun.worklogKey, `tool:${ROOT}:inv-2`);
    assert.equal(savedRun.cardChain.length, 0, 'split work-log run does not bind to root card');
    assert.equal(savedRun.historyId, 'progress:77', 'carries owning task history coordinate');

    // When the split run wrapper straddles the viewport top, capture lands on .chat-worklog-btn with anchorRole.
    splitRun.bounds = box(-10, 140);
    const savedHeader = anchors.serializeTimelineAnchor();
    assert.equal(savedHeader.worklogTaskId, ROOT);
    assert.equal(savedHeader.worklogKey, `tool:${ROOT}:inv-2`);
    assert.equal(savedHeader.anchorRole, '.chat-worklog-btn');
    assert.equal(savedHeader.cardChain.length, 0, 'split work-log header does not bind to root card');
    assert.equal(savedHeader.historyId, 'progress:77', 'carries owning task history coordinate');

    // Departure resolves the exact page cursor for Back/revisit.
    const reveal = createHistoryReveal({
        pager: { around: async () => ({}), revisit: async () => ({}), pageOf: (id) => (id === 'progress:77' ? 'cursor:p2' : null) },
        reading: { claim: () => () => true, stick: false, nearBottom: () => false },
        feed: messages,
        records,
        present: () => true,
    });
    assert.equal(reveal.departure(savedHeader).cursor, 'cursor:p2', 'departure resolves page cursor from work-log history coordinate');

    // Rebuild DOM with inv-2 merged back into inline work log inside newRoot (plus a hidden stale inline copy skipped!).
    splitRun.isConnected = splitBtn.isConnected = splitList.isConnected = row1.isConnected = false;
    messages.children = [];
    const newRoot = makeAnchorNode(box(-160, 260), ['chat-live-card']);
    newRoot.dataset.taskId = ROOT;
    const inlineWl = makeAnchorNode(box(120, 160), ['chat-worklog']);
    inlineWl.dataset.worklogFor = ROOT;
    const inlineBtn = makeAnchorNode(box(120, 156), ['chat-worklog-btn']);
    const inlineList = makeAnchorNode(box(156, 200), ['chat-worklog-list']);
    inlineList.hidden = true;
    const newRow1 = makeAnchorNode(box(0, 0), ['chat-worklog-row']);
    newRow1.dataset.worklogKey = `tool:${ROOT}:inv-2`;
    inlineList.append(newRow1);
    inlineWl.append(inlineBtn, inlineList);
    newRoot.append(inlineWl);
    messages.append(newRoot);
    records.set(ROOT, { root: newRoot, groupId: ROOT, worklogEl: inlineWl, historyIds: new Set(['progress:77']), items: [] });

    assert.equal(anchors.restoreVisibleTimelineAnchor(savedHeader, { exact: true }), true);
    // Saved offset was 30; inlineBtn is at 120 -> scrollTop shifts +90 (500 -> 590), NOT newRoot (-160).
    assert.equal(messages.scrollTop, 590, 'restores to invocation current work-log header, not root card');

    // A different split run with a different invocation key must NOT match exact restore.
    newRow1.dataset.worklogKey = `tool:${ROOT}:inv-other`;
    assert.equal(anchors.restoreVisibleTimelineAnchor(savedHeader, { exact: true }), false,
        'different invocation key does not falsely claim exact match');

    // 1b. Expanded row anchor restores exact row + skips hidden inline wrap when invocation split out to a feed run.
    const rowMessages = makeAnchorNode(box(0, 400));
    rowMessages.offsetHeight = 400;
    rowMessages.scrollTop = 300;
    const expRun = makeAnchorNode(box(-40, 220), ['chat-worklog', 'chat-worklog-run']);
    expRun.dataset.worklogFor = ROOT;
    const expBtn = makeAnchorNode(box(-40, -4), ['chat-worklog-btn']);
    const expList = makeAnchorNode(box(0, 200), ['chat-worklog-list']);
    expList.scrollTop = 40;
    expList.scrollHeight = 400;
    expList.clientHeight = 200;
    const expRowA = makeAnchorNode(box(-20, 0), ['chat-worklog-row']);
    expRowA.dataset.worklogKey = `tool:${ROOT}:inv-a`;
    const expRowB = makeAnchorNode(box(24, 54), ['chat-worklog-row']);
    expRowB.dataset.worklogKey = `tool:${ROOT}:inv-b`;
    expList.append(expRowA, expRowB);
    expRun.append(expBtn, expList);
    rowMessages.append(expRun);

    const rowRecords = new Map([
        [ROOT, { root: newRoot, groupId: ROOT, historyIds: new Set(['h-ev-row']), items: [] }],
    ]);
    const rowAnchors = createTimelineAnchors({ messagesDiv: rowMessages, liveCardRecords: rowRecords });
    const savedRow = rowAnchors.serializeTimelineAnchor();
    assert.equal(savedRow.worklogTaskId, ROOT);
    assert.equal(savedRow.worklogKey, `tool:${ROOT}:inv-b`);
    assert.equal(savedRow.worklogRow, true);
    assert.equal(savedRow.timelineOffset, 24);
    assert.equal(savedRow.historyId, 'h-ev-row', 'falls back to record.historyIds when root lacks historySource');

    // Rebuild with a hidden inline wrap holding stale inv-b AND a visible split run holding real inv-b.
    expRun.isConnected = expRowB.isConnected = false;
    rowMessages.children = [];
    const staleRoot = makeAnchorNode(box(-200, -100), ['chat-live-card']);
    staleRoot.dataset.taskId = ROOT;
    const hiddenInline = makeAnchorNode(box(-150, -110), ['chat-worklog']);
    hiddenInline.dataset.worklogFor = ROOT;
    hiddenInline.hidden = true;
    const hiddenRow = makeAnchorNode(box(-140, -120), ['chat-worklog-row']);
    hiddenRow.dataset.worklogKey = `tool:${ROOT}:inv-b`;
    hiddenInline.append(hiddenRow);
    staleRoot.append(hiddenInline);

    const rebuiltRun = makeAnchorNode(box(40, 260), ['chat-worklog', 'chat-worklog-run']);
    rebuiltRun.dataset.worklogFor = ROOT;
    const rebuiltBtn = makeAnchorNode(box(40, 76), ['chat-worklog-btn']);
    const rebuiltList = makeAnchorNode(box(76, 260), ['chat-worklog-list']);
    rebuiltList.scrollTop = 0;
    rebuiltList.scrollHeight = 400;
    rebuiltList.clientHeight = 184;
    const rebuiltRowB = makeAnchorNode(box(100, 130), ['chat-worklog-row']);
    rebuiltRowB.dataset.worklogKey = `tool:${ROOT}:inv-b`;
    rebuiltList.append(rebuiltRowB);
    rebuiltRun.append(rebuiltBtn, rebuiltList);
    rowMessages.append(staleRoot, rebuiltRun);
    rowRecords.set(ROOT, { root: staleRoot, groupId: ROOT, worklogEl: hiddenInline, historyIds: new Set(['h-ev-row']), items: [] });

    assert.equal(rowAnchors.restoreVisibleTimelineAnchor(savedRow, { exact: true }), true);
    // savedRow offset = 24, rebuiltRowB.top = 100 -> scrollTop shifts +76 (300 -> 376)
    assert.equal(rowMessages.scrollTop, 376, 'skips hidden stale inline wrap and restores to visible split row');

    // If rebuilt collapsed, exact fails while cardOnly falls back to the owning work-log button.
    rebuiltList.hidden = true;
    assert.equal(rowAnchors.restoreVisibleTimelineAnchor(savedRow, { exact: true }), false);
    assert.equal(rowAnchors.restoreVisibleTimelineAnchor(savedRow, { cardOnly: true }), true);
    assert.equal(rowMessages.scrollTop, 376 + (40 - 24), 'cardOnly falls back to split work-log toggle button');
});

test('2) history eviction protects focused, selected, and visible split work-log and subagent siblings until unpinned', async () => {
    const taskRows = [
        {
            history_id: 'prog:10', role: 'system', system_type: 'task_evidence', task_id: ROOT,
            ts: '2026-12-06T10:00:00Z', task_terminal_status: 'completed', outcome_final: true,
            history_position: { source: 'progress', offset: 10 },
            tool_calls: 2, tool_errors: 0,
            tool_evidence: {
                observations: [
                    { key: `tool:${ROOT}:e1`, tool: 'read_file', target: 'a.js', fact: 'settled', status: 'ok', ts: '2026-12-06T10:00:01Z' },
                    { key: `tool:${ROOT}:e2`, tool: 'edit_text', target: 'b.js', fact: 'settled', status: 'ok', ts: '2026-12-06T10:00:10Z' },
                ],
            },
        },
        {
            history_id: 'chat:20', role: 'assistant', task_id: ROOT, text: 'Mid-work speech barrier',
            ts: '2026-12-06T10:00:05Z', history_position: { source: 'chat', offset: 20 },
        },
    ];
    const recentPage = pagePayload([
        {
            history_id: 'chat:900', role: 'assistant', text: 'Recent message',
            ts: '2026-12-06T12:00:00Z', history_position: { source: 'chat', offset: 900 },
        },
    ], 'p-recent', 'before:1');
    const olderPage = (idx) => (idx === 1
        ? pagePayload(taskRows, 'p-task', 'before:2')
        : pagePayload([
            {
                history_id: `chat:old-${idx}`, role: 'assistant', text: `Older page ${idx}`,
                ts: `2026-12-06T09:0${9 - idx}:00Z`, history_position: { source: 'chat', offset: 100 - idx },
            },
        ], `p-old-${idx}`, idx < 8 ? `before:${idx + 1}` : null));

    const origGetSelection = globalThis.getSelection;
    const makeEvictRoom = () => createRoom({
        fetchImpl: async (url) => {
            const s = String(url);
            if (!s.startsWith('/api/chat/history')) {
                return { ok: true, json: async () => ({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }) };
            }
            const m = /cursor=before%3A(\d+)|cursor=before:(\d+)/.exec(s);
            const body = m ? olderPage(Number(m[1] || m[2])) : recentPage;
            return { ok: true, json: async () => body };
        },
    });
    const hideOffscreen = (node) => {
        setRect(node, -500, -420);
        for (const el of node.querySelectorAll('*')) setRect(el, -500, -420);
    };
    const hideAllExcept = (messages, keep) => {
        for (const el of messages.children) {
            if (el === keep || el.classList?.contains('typing-bubble') || el.classList?.contains('chat-load-older')) continue;
            hideOffscreen(el);
        }
    };

    // 2a. Focused split work-log sibling protects its archive page beyond maxPages=3, then evicts cleanly when blurred.
    const room = makeEvictRoom();
    try {
        setRect(room.messages, 0, 400);
        await room.instance.refreshHistory();
        await new Promise((r) => setTimeout(r, 15));
        await room.clickOlder(); // loads page 1 (taskRows)

        const rootCard = room.card(ROOT);
        const splitWl = Array.from(room.messages.children).find((n) => n.classList?.contains('chat-worklog-run'));
        assert.ok(rootCard && splitWl, 'task card and split work-log run mounted from page 1');

        hideAllExcept(room.messages, null);
        const splitBtn = splitWl.querySelector('.chat-worklog-btn');
        splitBtn.focus();
        assert.equal(globalThis.document.activeElement, splitBtn);

        // Load pages 2, 3, 4 (exceeding maxPages=3) -> page 1 stays protected solely by focused splitBtn!
        for (let i = 0; i < 3; i += 1) {
            await room.clickOlder();
            hideAllExcept(room.messages, null);
        }
        assert.ok(room.card(ROOT), 'ROOT page protected during pager eviction while split work-log is focused');
        assert.equal(splitWl.isConnected, true, 'focused split work-log stays mounted across pager eviction');
        assert.equal(globalThis.document.activeElement, splitBtn, 'focus preserved on split sibling');

        // Unpin focus and load next page -> page 1 evicts cleanly!
        globalThis.document.activeElement = null;
        await room.clickOlder();
        assert.equal(room.card(ROOT), null, 'unfocused ROOT evicts cleanly once split sibling loses focus');
        assert.equal(splitWl.isConnected, false, 'split work-log sibling removed when owner page evicts');
    } finally {
        room.close();
    }

    // 2b/2c/2d. Selection and visibility protection on split work-log sibling, plus clean eviction once unpinned.
    const room2 = makeEvictRoom();
    try {
        setRect(room2.messages, 0, 400);
        await room2.instance.refreshHistory();
        await new Promise((r) => setTimeout(r, 15));
        await room2.clickOlder(); // loads page 1 (taskRows)

        const split2 = Array.from(room2.messages.children).find((n) => n.classList?.contains('chat-worklog-run'));
        assert.ok(split2, 'split work-log run mounted');
        hideAllExcept(room2.messages, null); // off-screen and unfocused: ONLY selection protects it

        // 2b. Selected split work-log sibling protects page 1 beyond maxPages=3.
        globalThis.getSelection = () => ({
            isCollapsed: false,
            rangeCount: 1,
            getRangeAt: () => ({ intersectsNode: (node) => node === split2 || split2.contains(node) }),
        });
        for (let i = 0; i < 3; i += 1) {
            await room2.clickOlder();
            hideAllExcept(room2.messages, null);
        }
        assert.ok(room2.card(ROOT), 'ROOT stays alive while split work-log sibling has active selection');
        assert.equal(split2.isConnected, true, 'selected split work-log sibling stays mounted');

        // 2c. Visible split work-log sibling protects page 1 even without focus or selection.
        globalThis.getSelection = () => ({ isCollapsed: true, rangeCount: 0 });
        setRect(split2, 40, 80);
        await room2.clickOlder();
        hideAllExcept(room2.messages, split2);
        assert.ok(room2.card(ROOT), 'ROOT stays alive while split work-log sibling is visible on screen');
        assert.equal(split2.isConnected, true, 'visible split work-log sibling stays mounted');

        // 2d. Once unpinned (off-screen, unfocused, unselected), next page trim evicts ROOT and split2 cleanly.
        hideOffscreen(split2);
        await room2.clickOlder();
        assert.equal(room2.card(ROOT), null, 'unpinned ROOT is evicted cleanly once split sibling leaves viewport');
        assert.equal(split2.isConnected, false, 'split work-log sibling removed when owner evicts');
    } finally {
        globalThis.getSelection = origGetSelection;
        room2.close();
    }
});

test('3) barrier removal reconciles split work-log groups even with zero subagents (settled question and evicted speech)', async () => {
    // 3a. Settled offscreen mirrored Project question retirement reconciles split work-log with ZERO subagents.
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'read_file', invocation_id: 'q-pre', display_target: 'a.js',
                is_error: false, status: 'ok', ts: '2026-12-06T13:00:01Z',
            },
        });
        // Mirrored Project question in Main acts as a visible feed barrier at 13:00:05.
        room.emit('chat', {
            role: 'system', system_type: 'project_question_pointer',
            task_id: 'proj-q-task', quiz_id: 'qz-wl-1', project_id: 'proj-q', project_chat_id: 77,
            project_name: 'Side Project', question: 'Proceed?', options: ['Yes', 'No'],
            quiz_state: 'pending', ts: '2026-12-06T13:00:05Z',
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'edit_text', invocation_id: 'q-post', display_target: 'b.js',
                is_error: false, status: 'ok', ts: '2026-12-06T13:00:10Z',
            },
        });

        assert.equal(
            Array.from(room.messages.children).filter((n) => n.classList?.contains('chat-worklog-run')).length,
            1,
            'post-question tool call splits into a feed-level work-log run with zero subagents',
        );
        const qBubble = Array.from(room.messages.children).find((n) => n.classList?.contains('chat-bubble')
            && !n.classList.contains('typing-bubble') && !n.classList.contains('chat-live-card'));
        assert.ok(qBubble, 'mirrored Project question barrier mounted');
        room.messages.scrollTop = 200;
        room.messages.offsetHeight = 400;
        setRect(room.messages, 0, 400);
        setRect(qBubble, -120, -60);

        const origSetTimeout = globalThis.setTimeout;
        const scheduled = [];
        globalThis.setTimeout = (fn, ms, ...args) => {
            if (ms >= 5000) { scheduled.push(() => fn(...args)); return scheduled.length; }
            return origSetTimeout(fn, ms, ...args);
        };
        try {
            room.emit('quiz_state', {
                task_id: 'proj-q-task', quiz_id: 'qz-wl-1', state: 'answered', answered_index: 0,
            });
            assert.ok(scheduled.length > 0, 'settled mirrored question scheduled retirement');
            for (const run of scheduled) run();
        } finally {
            globalThis.setTimeout = origSetTimeout;
        }

        assert.equal(qBubble.isConnected, false, 'settled mirrored question retired');
        assert.equal(
            Array.from(room.messages.children).filter((n) => n.classList?.contains('chat-worklog-run')).length,
            0,
            'split work-log run re-merges when question barrier leaves even with zero subagents',
        );
        const inlineWl = room.card(ROOT).querySelector('[data-live-worklog]');
        assert.equal(inlineWl.querySelector('.chat-worklog-counts').textContent, '1 read · 1 edit');
    } finally {
        room.close();
    }

    // 3b. Evicting an intervening speech barrier during history release reconciles split work-log with ZERO subagents.
    const rootEvidence = {
        history_id: 'prog:100', role: 'system', system_type: 'task_evidence', task_id: ROOT,
        ts: '2026-12-06T14:00:00Z', task_terminal_status: 'completed', outcome_final: true,
        history_position: { source: 'progress', offset: 100 },
        tool_calls: 2, tool_errors: 0,
        tool_evidence: {
            observations: [
                { key: `tool:${ROOT}:s1`, tool: 'read_file', target: 'x.js', fact: 'settled', status: 'ok', ts: '2026-12-06T14:00:01Z' },
                { key: `tool:${ROOT}:s2`, tool: 'run_command', target: 'npm test', fact: 'settled', status: 'ok', ts: '2026-12-06T14:00:10Z' },
            ],
        },
    };
    const speechBarrier = {
        history_id: 'chat:105', role: 'assistant', task_id: 'other-task', text: 'Temporary barrier',
        ts: '2026-12-06T14:00:05Z', history_position: { source: 'chat', offset: 105 },
    };
    let currentResp = pagePayload([rootEvidence], 'p0', 'before:1');
    const evictRoom = createRoom({
        fetchImpl: async (url) => {
            const s = String(url);
            if (!s.startsWith('/api/chat/history')) {
                return { ok: true, json: async () => ({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }) };
            }
            const m = /cursor=before%3A(\d+)|cursor=before:(\d+)/.exec(s);
            if (m) {
                const idx = Number(m[1] || m[2]);
                if (idx === 1) return { ok: true, json: async () => pagePayload([speechBarrier], 'p1', 'before:2') };
                return {
                    ok: true,
                    json: async () => pagePayload([
                        { history_id: `chat:pad-${idx}`, role: 'assistant', text: `Pad ${idx}`, ts: `2026-12-06T12:0${9 - idx}:00Z` },
                    ], `p${idx}`, idx < 6 ? `before:${idx + 1}` : null),
                };
            }
            return { ok: true, json: async () => currentResp };
        },
    });
    try {
        setRect(evictRoom.messages, 0, 400);
        await evictRoom.instance.refreshHistory();
        await new Promise((r) => setTimeout(r, 15));
        // Load page 1 containing speechBarrier (14:00:05Z), which splits rootEvidence's work log with ZERO subagents!
        await evictRoom.clickOlder();
        assert.equal(
            Array.from(evictRoom.messages.children).filter((n) => n.classList?.contains('chat-worklog-run')).length,
            1,
            'speech bubble splits work-log run with zero subagents',
        );
        const barrierEl = Array.from(evictRoom.messages.children).find((n) => n.dataset?.historyId === 'chat:105');
        setRect(barrierEl, -200, -150); // off-screen so page 1 evicts when we paginate past maxPages=3
        // Keep rootEvidence's card visible so page 0 stays pinned while page 1 evicts!
        setRect(evictRoom.card(ROOT), 20, 120);
        for (let i = 0; i < 3; i += 1) {
            await evictRoom.clickOlder();
            for (const el of evictRoom.messages.children) {
                if (el.dataset?.historyId?.startsWith('chat:pad-')) setRect(el, -300, -250);
            }
        }
        assert.equal(barrierEl.isConnected, false, 'evicted speech barrier removed');
        assert.equal(
            Array.from(evictRoom.messages.children).filter((n) => n.classList?.contains('chat-worklog-run')).length,
            0,
            'evicting speech barrier reconciles split work-log even with zero subagents',
        );
        assert.equal(
            evictRoom.card(ROOT).querySelector('[data-live-worklog]').querySelector('.chat-worklog-counts').textContent,
            '1 read · 1 command',
        );
    } finally {
        evictRoom.close();
    }
});

test('4) visible split work-log run breaks adjacent duplicate Reply suppression and restores it when removed', () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        // Earlier unrelated pair to ensure no full-feed scan or unrelated quote writes occur.
        room.emit('chat', {
            role: 'user', content: 'Earlier prompt', ts: '2026-12-06T10:00:00Z',
            row_address: 'row:1@2026-12-06T10:00:00Z#u0',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: 'other-t', content: 'Earlier reply',
            ts: '2026-12-06T10:00:01Z', row_address: 'row:1@2026-12-06T10:00:01Z#a0',
            reply_to: { address: 'row:1@2026-12-06T10:00:00Z#u0', role: 'user', author_label: 'You', snippet: 'Earlier prompt' },
        });
        // Primary pair where a split work-log run will intervene.
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'read_file', invocation_id: 'adj-pre', display_target: 'a.js',
                is_error: false, status: 'ok', ts: '2026-12-06T10:00:02Z',
            },
        });
        room.emit('chat', {
            role: 'user', content: 'Target prompt', ts: '2026-12-06T10:00:10Z',
            row_address: 'row:1@2026-12-06T10:00:10Z#u1',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: ROOT, content: 'Target reply',
            ts: '2026-12-06T10:00:20Z', row_address: 'row:1@2026-12-06T10:00:20Z#a1',
            reply_to: { address: 'row:1@2026-12-06T10:00:10Z#u1', role: 'user', author_label: 'You', snippet: 'Target prompt' },
        });

        const bubbles = Array.from(room.messages.children).filter((n) => n.classList?.contains('chat-bubble')
            && !n.classList.contains('typing-bubble') && !n.classList.contains('chat-live-card'));
        const unrelatedQuote = bubbles[1].querySelector('.chat-quote');
        const targetQuote = bubbles[3].querySelector('.chat-quote');
        assert.equal(unrelatedQuote.hidden, true);
        assert.equal(targetQuote.hidden, true, 'adjacent reply quote starts suppressed');

        let fullFeedQuoteScans = 0;
        const origQsa = room.messages.querySelectorAll.bind(room.messages);
        room.messages.querySelectorAll = (sel) => {
            if (String(sel).includes('[data-derived="1"]')) fullFeedQuoteScans += 1;
            return origQsa(sel);
        };
        let unrelatedWrites = 0;
        let unrelatedHiddenVal = unrelatedQuote.hidden;
        Object.defineProperty(unrelatedQuote, 'hidden', {
            get() { return unrelatedHiddenVal; },
            set(v) { unrelatedWrites += 1; unrelatedHiddenVal = v; },
            configurable: true,
        });

        // Tool call at 10:00:15 splits between Target prompt (10:00:10) and Target reply (10:00:20).
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'edit_text', invocation_id: 'adj-between', display_target: 'b.js',
                is_error: false, status: 'ok', ts: '2026-12-06T10:00:15Z',
            },
        });
        const splitWl = Array.from(room.messages.children).find((n) => n.classList?.contains('chat-worklog-run'));
        assert.ok(splitWl, 'split work-log run mounted between prompt and reply');
        assert.equal(targetQuote.hidden, false, 'visible work-log run breaks adjacent duplicate Reply suppression');
        assert.equal(fullFeedQuoteScans, 0, 'targeted neighbor sync performs zero full-feed scans');
        assert.equal(unrelatedWrites, 0, 'unrelated earlier quote is untouched');

        // Converting ROOT into a Project portal removes its Main split work-log run and restores suppression.
        room.instance.hydrateStateSnapshot({
            supervisor_ready: true,
            projects: [{ id: 'proj-adj', name: 'Adj Project', chat_id: 91 }],
            task_bindings: { [ROOT]: { project_id: 'proj-adj', chat_id: 91 } },
            active_chat_activities: [],
            active_chat_activities_complete: true,
        });
        assert.equal(
            Array.from(room.messages.children).filter((n) => n.classList?.contains('chat-worklog-run')).length,
            0,
            'portal removes split work-log run from Main feed',
        );
        assert.equal(targetQuote.hidden, true, 'removing intervening work-log run restores adjacent duplicate Reply suppression');
        assert.equal(fullFeedQuoteScans, 0);
        assert.equal(unrelatedWrites, 0);
    } finally {
        room.close();
    }
});

test('5) Continue episode preserves predecessor worklogEl in disclosure and discloses predecessor split calls inline without expanding successor', () => {
    // 5a. Direct createTaskEpisodes verification: previous.worklogEl is rehomed into previous.episodeDisclosure.
    const env = installDom();
    try {
        const makeRecord = (id, ts) => {
            const root = document.createElement('div');
            root.className = 'chat-live-card';
            root.dataset.taskId = id;
            root.dataset.ts = String(ts);
            const titleEl = document.createElement('span');
            const worklogEl = document.createElement('div');
            worklogEl.className = 'chat-worklog';
            worklogEl.dataset.worklogFor = id;
            const detailsEl = document.createElement('div');
            const timelineEl = document.createElement('div');
            const episodesEl = document.createElement('div');
            const episodeHistoryEl = document.createElement('div');
            root.append(titleEl, worklogEl, detailsEl, timelineEl, episodesEl, episodeHistoryEl);
            return {
                groupId: id, root, titleEl, worklogEl, detailsEl, timelineEl, episodesEl, episodeHistoryEl,
                isSubagent: false, items: [],
            };
        };
        const ep1 = makeRecord('ep-1', 1000);
        const ep2 = makeRecord('ep-2', 2000);
        const origWorklog = ep1.worklogEl;
        const records = new Map([['ep-1', ep1], ['ep-2', ep2]]);
        const episodes = createTaskEpisodes({
            records,
            reanchor: () => false,
            activity: () => null,
        });
        episodes.note(ep1, {
            task_id: 'ep-1',
            continued_by: { state: 'admitted', successor_task_id: 'ep-2' },
            task_terminal_status: 'stopped',
        });
        assert.equal(ep1.root.hidden, true);
        assert.equal(ep1.root.dataset.episodeOf, 'ep-2');
        assert.ok(ep1.episodeDisclosure, 'predecessor disclosure created');
        assert.equal(origWorklog.parentNode, ep1.episodeDisclosure, 'predecessor worklogEl moved intact into episode disclosure');
    } finally {
        restoreDom(env.prior);
    }

    // 5b. End-to-end chat instance: clicking Details on predecessor split work-log opens visible Continue card + episode disclosure.
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        room.seedCensus([{ activity_id: 'ep-pre', phase: 'working', cancelable: true }]);
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: 'ep-pre', chat_id: 1,
                tool: 'read_file', invocation_id: 'ep-pre-r1', display_target: 'a.js',
                is_error: false, status: 'ok', ts: '2026-12-06T15:00:01Z',
            },
        });
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: 'ep-pre',
            content: 'Interim update before running failing command.',
            ts: '2026-12-06T15:00:05Z',
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: 'ep-pre', chat_id: 1,
                tool: 'run_command', invocation_id: 'ep-pre-cmd', display_target: 'npm test',
                duration_sec: 1.2, is_error: true, status: 'non_zero_exit', exit_code: 1,
                result_preview: 'Test failed in suite',
                ts: '2026-12-06T15:00:10Z',
            },
        });
        // Predecessor finishes and admits Continue successor ep-next.
        room.emit('chat', {
            role: 'system', system_type: 'task_summary', task_id: 'ep-pre',
            content: 'Stopped after failure.', task_terminal_status: 'failed',
            continued_by: { state: 'admitted', successor_task_id: 'ep-next' },
            ts: '2026-12-06T15:00:15Z',
        });
        room.emit('chat', {
            role: 'assistant', is_progress: true, narration: true, task_id: 'ep-next',
            content: 'Continuing work', ts: '2026-12-06T15:00:20Z',
        });

        const preCard = room.card('ep-pre');
        const nextCard = room.card('ep-next');
        assert.ok(preCard && nextCard, 'both physical records exist');
        assert.equal(preCard.hidden, true, 'predecessor card hidden behind Continue host');
        assert.equal(preCard.dataset.episodeOf, 'ep-next');
        assert.equal(nextCard.hidden, false, 'successor Continue card is visible');
        assert.equal(nextCard.dataset.expanded, '0', 'successor starts collapsed');

        const disclosure = nextCard.querySelector('.chat-episode-history');
        assert.ok(disclosure, 'episode disclosure mounted inside visible Continue card');
        assert.equal(disclosure.open, undefined, 'episode disclosure starts closed');
        assert.ok(disclosure.querySelector('[data-live-worklog]'), 'predecessor worklogEl preserved inside episode disclosure');

        // A delayed pre-speech call must reuse the visible predecessor disclosure, not its hidden shell.
        const original = disclosure.querySelector('[data-live-worklog]');
        room.emit('log', { data: { type: 'tool_call_finished', task_id: 'ep-pre', chat_id: 1,
            tool: 'read_file', invocation_id: 'ep-pre-late', display_target: 'late.js',
            status: 'ok', ts: '2026-12-06T15:00:02Z' } });
        assert.equal(disclosure.querySelector('[data-live-worklog]'), original);
        assert.ok(original.querySelectorAll('.chat-worklog-row').some(r => r.dataset.worklogKey === 'tool:ep-pre:ep-pre-late'));
        assert.equal(preCard.querySelector('[data-live-worklog]'), null);

        // Expand predecessor split work-log run holding ep-pre-cmd and disclose its failing row inline in place.
        const splitPreRuns = Array.from(room.messages.children)
            .filter((n) => n.classList?.contains('chat-worklog-run') && n.dataset?.worklogFor === 'ep-pre');
        const splitPreWl = splitPreRuns.find((run) => run.querySelectorAll('.chat-worklog-row')
            .some((r) => r.dataset?.worklogKey === 'tool:ep-pre:ep-pre-cmd'));
        assert.ok(splitPreWl, 'predecessor post-speech split work-log run is mounted');
        splitPreWl.querySelector('[data-worklog-toggle]').click();
        const cmdRow = splitPreWl.querySelectorAll('.chat-worklog-row')
            .find((r) => r.dataset?.worklogKey === 'tool:ep-pre:ep-pre-cmd');
        assert.ok(cmdRow, 'failing command row found in predecessor split work-log');

        cmdRow.querySelector('.chat-worklog-row-btn').click();
        assert.equal(cmdRow.dataset.rowExpanded, '1', 'failing predecessor call discloses inline in place');
        assert.equal(cmdRow.querySelector('.chat-worklog-detail').hidden, false);
        assert.equal(cmdRow.querySelector('.chat-worklog-detail-note').textContent, 'Command exited with code 1.');
        assert.equal(nextCard.dataset.expanded, '0', 'disclosing a call row never expands the Continue successor card');
        assert.equal(disclosure.open, undefined, 'disclosing a call row never auto-opens episode disclosure');

        // The successor card's own Details button remains independent and opens the card.
        nextCard.querySelector('[data-live-disclosure]').click();
        assert.equal(nextCard.dataset.expanded, '1', 'successor card Details button still opens Details independently');
    } finally {
        room.close();
    }
});

test('6) live anchor verifies key ownership on still-connected reused headers and selects matched invocation physical page over wrapper/root', () => {
    // 6a. Still-connected reused work-log header: unchanged DOM keeps direct fast path + shift/out,
    // while migrating original worklogKey out of a reused wrapper/button follows the key instead of
    // silently returning on the still-connected reused header.
    const messages = makeAnchorNode(box(0, 400));
    messages.offsetHeight = 400;
    messages.scrollTop = 400;

    const rootCard = makeAnchorNode(box(-300, -220), ['chat-live-card']);
    rootCard.dataset.taskId = ROOT;
    const inlineWl = makeAnchorNode(box(-260, -220), ['chat-worklog']);
    inlineWl.dataset.worklogFor = ROOT;
    inlineWl.hidden = true;
    const inlineBtn = makeAnchorNode(box(-260, -224), ['chat-worklog-btn']);
    const inlineList = makeAnchorNode(box(-224, -220), ['chat-worklog-list']);
    inlineList.hidden = true;
    inlineWl.append(inlineBtn, inlineList);
    rootCard.append(inlineWl);

    const splitRun = makeAnchorNode(box(-8, 120), ['chat-worklog', 'chat-worklog-run']);
    splitRun.dataset.worklogFor = ROOT;
    splitRun.dataset.worklogRun = '1';
    const splitBtn = makeAnchorNode(box(30, 68), ['chat-worklog-btn']);
    const splitList = makeAnchorNode(box(68, 120), ['chat-worklog-list']);
    splitList.hidden = true;
    const row2 = makeAnchorNode(box(0, 0), ['chat-worklog-row']);
    row2.dataset.worklogKey = `tool:${ROOT}:inv-2`;
    const row3 = makeAnchorNode(box(0, 0), ['chat-worklog-row']);
    row3.dataset.worklogKey = `tool:${ROOT}:inv-3`;
    splitList.append(row2, row3);
    splitRun.append(splitBtn, splitList);
    messages.append(rootCard, splitRun);

    const records = new Map([
        [ROOT, { root: rootCard, groupId: ROOT, worklogEl: inlineWl, historyIds: new Set(['progress:10']), items: [] }],
    ]);
    const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });

    const liveHeader = anchors.captureVisibleTimelineAnchor();
    assert.equal(liveHeader.node, splitBtn);
    assert.equal(liveHeader.worklogTaskId, ROOT);
    assert.equal(liveHeader.worklogKey, `tool:${ROOT}:inv-2`);
    assert.equal(liveHeader.anchorRole, '.chat-worklog-btn');

    // Normal unchanged DOM: direct fast path preserves shift()/out compensation.
    splitBtn.bounds = box(45, 83);
    assert.equal(liveHeader.shift(), 15, 'unchanged live work-log header preserves out/shift compensation');
    assert.equal(messages.scrollTop, 400, 'shift() measures without mutating scrollTop');
    splitBtn.bounds = box(30, 68);

    // Renderer reuses still-connected splitRun/splitBtn for inv-3 while inv-2 migrates into inlineWl.
    splitList.children = [row3];
    rootCard.bounds = box(-160, 210);
    inlineWl.bounds = box(140, 180);
    inlineBtn.bounds = box(140, 176);
    inlineList.bounds = box(176, 210);
    inlineWl.hidden = false;
    inlineList.append(row2);
    assert.equal(splitRun.isConnected, true, 'reused splitRun remains connected');
    assert.equal(splitBtn.isConnected, true, 'reused splitBtn remains connected');

    assert.equal(liveHeader.shift(), 110, 'shift() follows migrated worklogKey to inlineBtn (140 - 30), not reused splitBtn (0)');
    assert.equal(anchors.restoreVisibleTimelineAnchor(liveHeader, { exact: true }), true);
    assert.equal(messages.scrollTop, 510, 'exact restore lands on inlineBtn holding inv-2 instead of reused splitBtn');

    // If inv-2 disappears completely while splitRun/splitBtn stays connected holding inv-3, exact restore MUST fail.
    inlineList.children = [];
    inlineWl.hidden = true;
    assert.equal(anchors.restoreVisibleTimelineAnchor(liveHeader, { exact: true }), false,
        'exact restore rejects still-connected reused header once original worklogKey is gone');
    assert.equal(messages.scrollTop, 510, 'failed exact restore does not move scrollTop');

    // 6b. Still-connected reused split subagent header when first child migrates to inline group.
    const subMessages = makeAnchorNode(box(0, 400));
    subMessages.offsetHeight = 400;
    subMessages.scrollTop = 200;
    const subRoot = makeAnchorNode(box(-300, -220), ['chat-live-card']);
    subRoot.dataset.taskId = ROOT;
    const inlineSubs = makeAnchorNode(box(-260, -220), ['chat-subagents']);
    inlineSubs.dataset.subagentsFor = ROOT;
    const inlineSubBtn = makeAnchorNode(box(-260, -224), ['chat-subagents-group-btn']);
    inlineSubs.append(inlineSubBtn);
    subRoot.append(inlineSubs);

    const splitSubs = makeAnchorNode(box(-6, 90), ['chat-subagents', 'chat-subagents-run']);
    splitSubs.dataset.subagentsFor = ROOT;
    const splitSubBtn = makeAnchorNode(box(20, 58), ['chat-subagents-group-btn']);
    const kid1 = makeAnchorNode(box(0, 0), ['chat-live-card', 'subagent']);
    kid1.dataset.taskId = 'kid-1';
    const kid2 = makeAnchorNode(box(0, 0), ['chat-live-card', 'subagent']);
    kid2.dataset.taskId = 'kid-2';
    splitSubs.append(splitSubBtn, kid1, kid2);
    subMessages.append(subRoot, splitSubs);

    const subRecords = new Map([
        [ROOT, { root: subRoot, groupId: ROOT, subagentsEl: inlineSubs, items: [] }],
        ['kid-1', { root: kid1, groupId: 'kid-1', isSubagent: true, parentGroupId: ROOT }],
        ['kid-2', { root: kid2, groupId: 'kid-2', isSubagent: true, parentGroupId: ROOT }],
    ]);
    const subAnchors = createTimelineAnchors({ messagesDiv: subMessages, liveCardRecords: subRecords });
    const liveSubHeader = subAnchors.captureVisibleTimelineAnchor();
    assert.equal(liveSubHeader.node, splitSubBtn);
    assert.equal(liveSubHeader.splitGroupChildId, 'kid-1');

    // Reuse still-connected splitSubs/splitSubBtn for kid-2 while kid-1 migrates to inlineSubs.
    splitSubs.children = [splitSubBtn, kid2];
    subRoot.bounds = box(-160, 190);
    inlineSubs.bounds = box(130, 175);
    inlineSubBtn.bounds = box(130, 168);
    inlineSubs.append(kid1);
    assert.equal(subAnchors.restoreVisibleTimelineAnchor(liveSubHeader, { exact: true }), true);
    assert.equal(subMessages.scrollTop, 310, 'follows migrated splitGroupChildId to inlineSubBtn (130 - 20 = +110)');

    // 6c. Expanded work-log row whose matched invocation sourceHistoryId differs from its wrapper & root's FIRST coordinate.
    const rowMessages = makeAnchorNode(box(0, 400));
    rowMessages.offsetHeight = 400;
    rowMessages.scrollTop = 300;

    const expRoot = makeAnchorNode(box(-320, -240), ['chat-live-card']);
    expRoot.dataset.taskId = ROOT;
    expRoot.dataset.historyId = 'progress:10';
    expRoot.dataset.historySource = 'progress';
    expRoot.dataset.historyOffset = '10';

    const expRun = makeAnchorNode(box(-40, 220), ['chat-worklog', 'chat-worklog-run']);
    expRun.dataset.worklogFor = ROOT;
    expRun.dataset.historyId = 'progress:10';
    expRun.dataset.historySource = 'progress';
    expRun.dataset.historyOffset = '10';
    const expBtn = makeAnchorNode(box(-40, -4), ['chat-worklog-btn']);
    const expList = makeAnchorNode(box(0, 200), ['chat-worklog-list']);
    expList.scrollTop = 20;
    expList.scrollHeight = 400;
    expList.clientHeight = 200;
    const expRowA = makeAnchorNode(box(-20, 0), ['chat-worklog-row']);
    expRowA.dataset.worklogKey = `tool:${ROOT}:inv-a`;
    const expRowB = makeAnchorNode(box(24, 54), ['chat-worklog-row']);
    expRowB.dataset.worklogKey = `tool:${ROOT}:inv-b`;
    expList.append(expRowA, expRowB);
    expRun.append(expBtn, expList);
    rowMessages.append(expRoot, expRun);

    const rowRecords = new Map([
        [ROOT, {
            root: expRoot,
            groupId: ROOT,
            historyIds: new Set(['progress:10', 'progress:55']),
            items: [
                { dedupeKey: `tool:${ROOT}:inv-a`, sourceHistoryId: 'progress:10' },
                { dedupeKey: `tool:${ROOT}:inv-b`, sourceHistoryId: 'progress:55' },
            ],
        }],
    ]);
    const rowAnchors = createTimelineAnchors({ messagesDiv: rowMessages, liveCardRecords: rowRecords });
    const savedRow = rowAnchors.serializeTimelineAnchor();
    assert.equal(savedRow.worklogKey, `tool:${ROOT}:inv-b`);
    assert.equal(savedRow.worklogRow, true);
    assert.equal(savedRow.historyId, 'progress:55',
        'expanded row uses matched invocation sourceHistoryId before wrapper or root FIRST coordinate');

    const reveal = createHistoryReveal({
        pager: {
            around: async () => ({}),
            revisit: async () => ({}),
            pageOf: (id) => (id === 'progress:55' ? 'cursor:p55' : id === 'progress:10' ? 'cursor:p10' : null),
        },
        reading: { claim: () => () => true, stick: false, nearBottom: () => false },
        feed: rowMessages,
        records: rowRecords,
        present: () => true,
    });
    assert.equal(reveal.departure(savedRow).cursor, 'cursor:p55',
        'departure resolves physical page from matched invocation sourceHistoryId, not wrapper coordinate');

    // Missing per-invocation and wrapper facts still preserve owner-provided fallback.
    delete expRun.dataset.historyId;
    delete expRun.dataset.historySource;
    delete expRun.dataset.historyOffset;
    rowRecords.get(ROOT).items = [];
    const fallbackRow = rowAnchors.serializeTimelineAnchor();
    assert.equal(fallbackRow.historyId, 'progress:10',
        'missing invocation and wrapper coordinates keep owner-provided root fallback');

    // Live anchor on still-connected expanded row does not silently pass exact restore once its list collapses.
    const liveRow = rowAnchors.captureVisibleTimelineAnchor();
    assert.equal(liveRow.node, expRowB);
    expList.hidden = true;
    assert.equal(rowAnchors.restoreVisibleTimelineAnchor(liveRow, { exact: true }), false,
        'collapsed still-connected row fails exact restore instead of silently accepting hidden row');
    assert.equal(rowAnchors.restoreVisibleTimelineAnchor(liveRow, { cardOnly: true }), true,
        'cardOnly fallback still lands on the owning work-log button');
});
