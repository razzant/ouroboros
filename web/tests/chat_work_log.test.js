import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { directSubagentNodes } from '../modules/chat_live_timeline.js';
import { noteToolCall } from '../modules/chat_activity.js';
import {
    formatWorkLogSummary,
    invocationDetailView,
    invocationStatusView,
    safeDisplayTarget,
    workLogGlyphKind,
} from '../modules/chat_work_log.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const ROOT = 'wl-root-1';

test('provisional returns cannot change outcome metadata; matching worker returns enrich it', () => {
    const r = {}, key = 'tool:t:i';
    const put = o => noteToolCall(r, { key, fact: 'settled', tool: 'verify_and_record', ...o });
    put({ status: 'ok', recordedStatus: 'ok' });
    put({ status: 'error', hostError: true, recordedStatus: 'host_error', elapsedMs: 99 });
    assert.equal(invocationStatusView(r.toolFold.calls.get(key)).kind, 'ok');
    assert.equal(r.toolFold.calls.get(key).elapsedMs, undefined);
    put({ status: 'ok', checkFailed: true });
    assert.equal(invocationStatusView(r.toolFold.calls.get(key)).kind, 'check_failed');
    noteToolCall(r, { key: 'q', tool: 'pr_merge', fact: 'settled', status: 'ok', operationOutcome: 'unknown' });
    assert.equal(invocationStatusView(r.toolFold.calls.get('q')).kind, 'unknown');
});

function createRoom({ chatId = 1, projectId = '', idPrefix = 'chat', asPanel = false, history = [] } = {}) {
    const env = installDom(async (url) => ({
        ok: true,
        json: async () => (String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }),
    }));
    const handlers = new Map();
    let generation = 0;
    let connected = true;
    const instance = createChatInstance({
        ws: {
            on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
            isConnected: () => connected,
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
    const input = env.mount.querySelector(`[id="${idPrefix}-input"]`);
    const emit = (channel, payload) => {
        if (channel === 'close') connected = false;
        if (channel === 'open') connected = true;
        return handlers.get(channel)?.({ chat_id: chatId, ...payload });
    };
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
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

function collectText(node) {
    if (!node) return '';
    let out = node._textContent || '';
    for (const child of node.children || []) {
        if (child.nodeType === 3) out += child.data;
        else out += ' ' + collectText(child);
    }
    return out;
}

test('glyph classification, strict target privacy, natural-language call counts, and truthful statuses', () => {
    assert.equal(workLogGlyphKind('read_file'), 'read');
    assert.equal(workLogGlyphKind('run_command'), 'terminal');
    assert.equal(workLogGlyphKind('edit_text'), 'edit');
    assert.equal(workLogGlyphKind('search_code'), 'search');
    assert.equal(workLogGlyphKind('browse_page'), 'web');
    assert.equal(workLogGlyphKind('custom_mcp_tool'), 'tool');

    // Privacy: only benign relative repo paths on exact builtin file tools are displayed.
    assert.equal(safeDisplayTarget('read_file', 'web/modules/chat.js'), 'web/modules/chat.js');
    assert.equal(safeDisplayTarget('write_file', 'src/app.py'), 'src/app.py');
    assert.equal(safeDisplayTarget('edit_text', 'web/style.css'), 'web/style.css');
    assert.equal(safeDisplayTarget('run_command', 'curl -H Bearer EXAMPLE_NOT_A_REAL_CREDENTIAL'), '');
    assert.equal(safeDisplayTarget('search_code', 'EXAMPLE_NOT_A_REAL_CREDENTIAL'), '');
    assert.equal(safeDisplayTarget('browse_page', 'https://example.com/bearer/EXAMPLE_NOT_A_REAL_CREDENTIAL'), '');
    assert.equal(safeDisplayTarget('mcp_read_file', 'src/app.py'), '');
    assert.equal(safeDisplayTarget('read_file', '/etc/passwd'), '');
    assert.equal(safeDisplayTarget('read_file', '.env'), '');
    assert.equal(safeDisplayTarget('read_file', 'data/state/dialog.sqlite'), '');

    // Statuses: Done ONLY from recorded known success; unknown/unrecognized/transport receipts NEVER become Done.
    assert.deepEqual(invocationStatusView({ status: 'calling' }), { label: 'Running', tone: 'live', kind: 'calling' });
    assert.deepEqual(invocationStatusView({ status: 'unknown' }), { label: 'Outcome unknown', tone: 'muted', kind: 'unknown' });
    assert.deepEqual(invocationStatusView({}), { label: 'Outcome unknown', tone: 'muted', kind: 'unknown' });
    assert.deepEqual(invocationStatusView({ status: 'unrecognized_bucket' }), { label: 'Outcome unknown', tone: 'muted', kind: 'unknown' });
    assert.deepEqual(invocationStatusView({ status: 'queued' }), { label: 'Outcome unknown', tone: 'muted', kind: 'unknown' });
    assert.deepEqual(invocationStatusView({ status: 'ok', recordedStatus: 'untyped' }), { label: 'Outcome unknown', tone: 'muted', kind: 'unknown' });
    assert.deepEqual(invocationStatusView({ status: 'ok', recordedStatus: 'inspection_required' }), { label: 'Inspection required', tone: 'warn', kind: 'inspection_required' });
    assert.deepEqual(invocationStatusView({ tool: 'schedule_subagent', status: 'ok' }), { label: 'Recorded', tone: 'muted', kind: 'recorded' });
    assert.deepEqual(invocationStatusView({ tool: 'forward_to_worker', status: 'ok', waitEnded: true }), { label: 'Wait ended · Recorded', tone: 'muted', kind: 'recorded' });
    assert.deepEqual(invocationStatusView({ tool: 'read_file', status: 'ok', recordedStatus: 'ok' }), { label: 'Done', tone: 'ok', kind: 'ok' });
    assert.deepEqual(invocationStatusView({ status: 'wait_ended', waitEnded: true }), { label: 'Wait ended', tone: 'warn', kind: 'wait_ended' });
    assert.deepEqual(invocationStatusView({ status: 'ok', waitEnded: true }), { label: 'Wait ended · Done', tone: 'ok', kind: 'ok' });
    assert.deepEqual(invocationStatusView({ status: 'error', waitEnded: true }), { label: 'Wait ended · Failed', tone: 'error', kind: 'error' });
    assert.deepEqual(invocationStatusView({ status: 'held' }), { label: 'Held', tone: 'warn', kind: 'held' });
    assert.deepEqual(invocationStatusView({ status: 'interrupted' }), { label: 'Interrupted', tone: 'warn', kind: 'interrupted' });
    assert.deepEqual(invocationStatusView({ status: 'git_error' }), { label: 'Refused', tone: 'warn', kind: 'refused' });
    assert.deepEqual(invocationStatusView({ status: 'ok', checkFailed: true }), { label: 'Check failed', tone: 'warn', kind: 'check_failed' });

    // Natural-language counts count calls (not unique files).
    const summary = formatWorkLogSummary([
        { tool: 'read_file', target: 'a.js', status: 'ok' },
        { tool: 'read_file', target: 'a.js', status: 'ok' },
        { tool: 'list_files', status: 'ok' },
        { tool: 'run_command', status: 'error' },
        { tool: 'run_script', status: 'ok' },
    ], { calls: 5, errors: 1, gap: {} });
    assert.equal(summary.countsText, '3 reads · 2 commands');
    assert.equal(summary.statusText, '1 error');
    assert.equal(summary.tone, 'error');
    assert.equal(summary.primaryGlyph, 'read');
});

test('live work log in Main and Project summarizes observed tool counts, expands in place preserving focus, keeps same-name calls separate, and never leaks raw content', () => {
    for (const roomOpts of [
        { chatId: 1, asPanel: false, idPrefix: 'chat' },
        { chatId: 42, projectId: 'proj-wl', asPanel: true, idPrefix: 'pchat-wl' },
    ]) {
        const room = createRoom(roomOpts);
        try {
            room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
            // Raw reasoning must never enter the work log.
            room.emit('chat', {
                role: 'assistant', is_progress: true, narration: true, reasoning: true, task_id: ROOT,
                content: 'RAW_PROVIDER_REASONING_SECRET', ts: '2026-12-06T10:00:00Z',
            });
            // Three separate read_file calls (two on the same path, distinct invocation_ids) + one live running command.
            room.emit('log', {
                data: {
                    type: 'tool_call_started', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'read_file', invocation_id: 'inv-r1', display_target: 'web/modules/chat.js',
                    args: { path: 'web/modules/chat.js', secret_token: 'SECRET_INPUT_1' },
                    ts: '2026-12-06T10:00:01Z',
                },
            });
            room.emit('log', {
                data: {
                    type: 'tool_call_finished', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'read_file', invocation_id: 'inv-r1', display_target: 'web/modules/chat.js',
                    duration_sec: 0.4, is_error: false, status: 'ok',
                    result_preview: 'RAW_TOOL_OUTPUT_SECRET_1',
                    ts: '2026-12-06T10:00:02Z',
                },
            });
            room.emit('log', {
                data: {
                    type: 'tool_call_finished', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'read_file', invocation_id: 'inv-r2', display_target: 'web/modules/chat.js',
                    duration_sec: 0.2, is_error: false, status: 'ok',
                    ts: '2026-12-06T10:00:03Z',
                },
            });
            room.emit('log', {
                data: {
                    type: 'tool_call_finished', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'read_file', invocation_id: 'inv-r3',
                    duration_sec: 0.3, is_error: false, status: 'ok',
                    ts: '2026-12-06T10:00:04Z',
                },
            });
            room.emit('log', {
                data: {
                    type: 'tool_call_started', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'run_command', invocation_id: 'inv-cmd1', display_target: 'npm test',
                    ts: '2026-12-06T10:00:05Z',
                },
            });

            const card = room.card(ROOT);
            assert.ok(card, 'canonical root card mounted');
            const worklog = card.querySelector('[data-live-worklog]');
            assert.ok(worklog && !worklog.hidden, 'compact inline work log is visible');
            const toggle = worklog.querySelector('[data-worklog-toggle]');
            const list = worklog.querySelector('.chat-worklog-list');
            assert.equal(toggle.tagName, 'BUTTON');
            assert.equal(toggle.getAttribute('aria-expanded'), 'false', 'starts collapsed');
            assert.equal(toggle.getAttribute('aria-controls'), list.id);
            assert.equal(list.hidden, true);
            assert.equal(worklog.querySelector('.chat-worklog-counts').textContent, '3 reads · 1 command');
            assert.equal(worklog.querySelector('.chat-worklog-meta').textContent, '1 running');

            // Expand in place and verify node identity + focus persist across live settlement.
            toggle.focus();
            toggle.click();
            assert.equal(toggle.getAttribute('aria-expanded'), 'true');
            assert.equal(list.hidden, false);
            assert.equal(document.activeElement, toggle);

            const rowsBefore = worklog.querySelectorAll('.chat-worklog-row');
            assert.equal(rowsBefore.length, 4, 'all 3 same-name read_file calls + 1 run_command stay separate');
            assert.equal(rowsBefore[0].querySelector('.chat-worklog-row-glyph').dataset.glyphKind, 'read');
            assert.equal(rowsBefore[0].querySelector('.chat-worklog-target').textContent, 'web/modules/chat.js');
            assert.equal(rowsBefore[2].querySelector('.chat-worklog-tool').textContent, 'Read');
            assert.equal(rowsBefore[2].querySelector('.chat-worklog-target').hidden, true, 'no invented target when absent');
            assert.equal(rowsBefore[3].querySelector('.chat-worklog-row-glyph').dataset.glyphKind, 'terminal');
            assert.equal(rowsBefore[3].querySelector('.chat-worklog-tool').textContent, 'Command');
            assert.equal(rowsBefore[3].querySelector('.chat-worklog-target').hidden, true, 'commands display tool name only, never argv');
            assert.equal(rowsBefore[3].querySelector('.chat-worklog-status').textContent, 'Running');

            const cmdRowBefore = rowsBefore[3];
            const cmdBtnBefore = cmdRowBefore.querySelector('.chat-worklog-row-btn');
            assert.ok(cmdBtnBefore, 'running command row exposes inline call disclosure button');
            assert.equal(cmdBtnBefore.getAttribute('aria-expanded'), 'false');
            assert.equal(cmdRowBefore.querySelector('.chat-worklog-row-action'), null, 'no misleading per-call jump to whole-task Details');

            // Disclose the live running command inline in place without expanding the parent card.
            cmdBtnBefore.focus();
            cmdBtnBefore.click();
            assert.equal(card.dataset.expanded, '0', 'disclosing a call row never expands the parent card');
            assert.equal(cmdRowBefore.dataset.rowExpanded, '1');
            assert.equal(cmdBtnBefore.getAttribute('aria-expanded'), 'true');
            const cmdDetail = cmdRowBefore.querySelector('.chat-worklog-detail');
            assert.equal(cmdBtnBefore.getAttribute('aria-controls'), cmdDetail.id);
            assert.equal(cmdDetail.hidden, false);
            assert.match(cmdDetail.querySelector('.chat-worklog-detail-note').textContent, /In progress/);
            assert.equal(cmdDetail.querySelector('.chat-worklog-detail-note').dataset.tone, 'live');
            assert.equal(cmdDetail.querySelector('.chat-worklog-detail-tool').textContent, 'run_command');
            assert.equal(document.activeElement, cmdBtnBefore, 'focus stays on per-call disclosure button');

            // Live command settles as failed -> patches in place without replacing toggle, row, button, focus, or open disclosure!
            room.emit('log', {
                data: {
                    type: 'tool_call_finished', task_id: ROOT, chat_id: roomOpts.chatId,
                    tool: 'run_command', invocation_id: 'inv-cmd1', display_target: 'npm test',
                    duration_sec: 2.1, is_error: true, status: 'non_zero_exit', exit_code: 1,
                    result_preview: 'RAW_STDERR_SHOULD_STAY_IN_DETAILS',
                    ts: '2026-12-06T10:00:07Z',
                },
            });
            assert.equal(worklog.querySelector('[data-worklog-toggle]'), toggle, 'toggle button patched in place');
            assert.equal(worklog.querySelectorAll('.chat-worklog-row')[3], cmdRowBefore, 'row node patched in place');
            assert.equal(cmdRowBefore.querySelector('.chat-worklog-row-btn'), cmdBtnBefore, 'row toggle button identity preserved');
            assert.equal(document.activeElement, cmdBtnBefore, 'focus preserved on row disclosure button across live update');
            assert.equal(toggle.getAttribute('aria-expanded'), 'true', 'worklog expanded state preserved');
            assert.equal(cmdRowBefore.dataset.rowExpanded, '1', 'per-call user disclosure preserved across live settlement');
            assert.equal(cmdDetail.hidden, false, 'inline detail stays open across live settlement');
            assert.equal(cmdRowBefore.querySelector('.chat-worklog-status').textContent, 'Failed');
            assert.equal(cmdDetail.querySelector('.chat-worklog-detail-note').textContent, 'Command exited with code 1.');
            assert.equal(cmdDetail.querySelector('.chat-worklog-detail-note').dataset.tone, 'error');
            assert.match(cmdDetail.querySelector('.chat-worklog-detail-facts').textContent, /2\.1s/);
            assert.equal(worklog.querySelector('.chat-worklog-meta').textContent, '1 error');
            assert.equal(card.dataset.expanded, '0', 'parent card still not expanded after settlement');

            // Approved file read row discloses its full relative path, tool name, and timing inline.
            const readBtn = rowsBefore[0].querySelector('.chat-worklog-row-btn');
            readBtn.click();
            const readDetail = rowsBefore[0].querySelector('.chat-worklog-detail');
            assert.equal(readDetail.hidden, false);
            assert.equal(readDetail.querySelector('.chat-worklog-detail-path').textContent, 'web/modules/chat.js');
            assert.equal(readDetail.querySelector('.chat-worklog-detail-note').hidden, true, 'ordinary Done call invents no prose');
            assert.equal(readDetail.querySelector('.chat-worklog-detail-tool').textContent, 'read_file');
            assert.match(readDetail.querySelector('.chat-worklog-detail-facts').textContent, /Done/);
            assert.match(readDetail.querySelector('.chat-worklog-detail-facts').textContent, /0\.4s/);
            assert.equal(card.dataset.expanded, '0', 'disclosing file read row never expands parent card');

            // No raw provider reasoning, raw secrets, or raw tool output inside the work log (even with inline details open).
            const worklogText = collectText(worklog);
            assert.ok(!worklogText.includes('RAW_PROVIDER_REASONING_SECRET'));
            assert.ok(!worklogText.includes('SECRET_INPUT_1'));
            assert.ok(!worklogText.includes('RAW_TOOL_OUTPUT_SECRET_1'));
            assert.ok(!worklogText.includes('RAW_STDERR_SHOULD_STAY_IN_DETAILS'));

            // Whole-task Details remains its own independent action on the card.
            const cardDetailsBtn = card.querySelector('[data-live-disclosure]');
            assert.ok(cardDetailsBtn, 'card keeps its own Details button');
            cardDetailsBtn.click();
            assert.equal(card.dataset.expanded, '1', 'card Details button still opens whole-task Details independently');
        } finally {
            room.close();
        }
    }
});

test('per-call inline disclosure avoids false disclosure when no extra detail exists and distinguishes pending, failure, check, wait, and unconfirmed', async () => {
    // Pure unit checks for invocationDetailView:
    const bare = invocationDetailView({ tool: 'search_code', status: 'ok' });
    assert.equal(bare.expandable, false, 'bare settled call without timing/path/note avoids false disclosure');
    const bareRead = invocationDetailView({ tool: 'read_file', status: 'ok' });
    assert.equal(bareRead.expandable, false, 'shortened verb alone without timing/path/note avoids false disclosure');
    const shortRead = invocationDetailView({ tool: 'read_file', target: 'a.js', status: 'ok' });
    assert.equal(shortRead.expandable, false, 'short already-visible path without timing avoids false disclosure');
    const longRead = invocationDetailView({ tool: 'read_file', target: 'web/modules/chat_timeline_partition.js', status: 'ok' });
    assert.equal(longRead.expandable, true, 'long relative repo path allows unclipped inline inspection');
    assert.equal(longRead.path, 'web/modules/chat_timeline_partition.js');

    // Distinct pending, failure, check_failed, held, interrupted, refused, recorded, inspection, unconfirmed:
    const killed = { tool: 'run_command', status: 'error', recordedStatus: 'non_zero_exit', exitCode: -9 };
    assert.match(invocationDetailView({ ...killed, signal: 'SIGKILL' }).note, /signal SIGKILL/);
    assert.match(invocationDetailView(killed).note, /signal 9/);
    const refusedTimeout = { tool: 'extension', status: 'error', recordedStatus: 'timeout', refusedStep: true, controlReason: 'cancelled' };
    assert.match(invocationDetailView(refusedTimeout).note, /timed out.*further step was refused by Stop/i);
    const queued = { tool: 'pr_merge', status: 'ok', operationOutcome: 'queued', settlement: { status: 'ok' } };
    assert.match(invocationDetailView(queued, { gap: { disconnected: true } }).note, /operation outcome was not confirmed/);

    const chk = invocationDetailView({
        tool: 'verify_and_record',
        status: 'ok',
        checkFailed: true,
        exitCode: 0,
        verification: { status: 'fail', expected_match: 'substring', matched: false, check: 'SECRET_CMD_NEVER_SHOWN', detail: 'SECRET_DETAIL_NEVER_SHOWN' },
    });
    assert.equal(chk.expandable, true);
    assert.equal(chk.noteTone, 'warn');
    assert.match(chk.note, /expected text not found/);
    assert.ok(!chk.note.includes('SECRET_CMD_NEVER_SHOWN'));
    assert.ok(!chk.note.includes('SECRET_DETAIL_NEVER_SHOWN'));

    const interrupted = invocationDetailView({ tool: 'run_command', status: 'interrupted', controlReason: 'owner_pause' });
    assert.equal(interrupted.note, 'Interrupted by Pause');

    const unconfirmedStart = invocationDetailView({ tool: 'read_file', target: 'README.md', status: 'unknown', started: true });
    assert.equal(unconfirmedStart.expandable, true);
    assert.equal(unconfirmedStart.noteTone, 'muted');
    assert.match(unconfirmedStart.note, /no outcome in this view/);

    const unconfirmedOffline = invocationDetailView({ tool: 'run_command', status: 'unknown', started: true }, { gap: { disconnected: true } });
    assert.match(unconfirmedOffline.note, /Connection lost/);

    const recorded = invocationDetailView({ tool: 'schedule_subagent', status: 'ok' });
    assert.equal(recorded.expandable, true);
    assert.match(recorded.note, /downstream completion is not confirmed/);

    // End-to-end DOM test: bare settled call renders static head without disclosure button or chevron;
    // user disclosure on an expandable call survives speech barrier split into a feed run!
    const history = [
        {
            history_id: 'h-bare-1',
            role: 'system',
            system_type: 'task_evidence',
            task_id: ROOT,
            ts: '2026-12-06T12:00:00Z',
            task_terminal_status: 'completed',
            outcome_final: true,
            tool_calls: 2,
            tool_errors: 0,
            tool_evidence: {
                observations: [
                    { key: `tool:${ROOT}:bare-1`, tool: 'search_code', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok' },
                    { key: `tool:${ROOT}:focus-1`, tool: 'update_focus', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', publishedFocus: 'Inspecting full inline focus disclosure note', ts: '2026-12-06T12:00:02Z' },
                ],
            },
        },
    ];
    const room = createRoom({ history });
    try {
        await room.instance.refreshHistory?.();
        await new Promise((resolve) => setTimeout(resolve, 20));
        const card = room.card(ROOT);
        const wl = card.querySelector('[data-live-worklog]');
        wl.querySelector('[data-worklog-toggle]').click();
        const rows = wl.querySelectorAll('.chat-worklog-row');
        const bareRow = rows.find((r) => r.dataset.worklogKey === `tool:${ROOT}:bare-1`);
        const focusRow = rows.find((r) => r.dataset.worklogKey === `tool:${ROOT}:focus-1`);
        assert.ok(bareRow && focusRow);
        assert.equal(bareRow.dataset.rowExpandable, '0');
        assert.equal(bareRow.querySelector('.chat-worklog-row-btn'), null, 'no button for bare row');
        assert.equal(bareRow.querySelector('.chat-worklog-row-chevron'), null, 'no chevron for bare row');
        assert.ok(bareRow.querySelector('.chat-worklog-row-head'), 'static head rendered for bare row');

        assert.equal(focusRow.dataset.rowExpandable, '1');
        focusRow.querySelector('.chat-worklog-row-btn').focus();
        focusRow.querySelector('.chat-worklog-row-btn').click();
        assert.equal(focusRow.querySelector('.chat-worklog-detail').hidden, false);
        assert.equal(focusRow.querySelector('.chat-worklog-detail-note').textContent, 'Inspecting full inline focus disclosure note');
        assert.equal(focusRow.querySelector('.chat-worklog-detail-tool').textContent, 'update_focus');
        assert.equal(card.dataset.expanded, '0');

        // Split barrier arrives before focus-1 (at 12:00:01) -> focus-1 moves into a split feed run while keeping its open inline disclosure!
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: ROOT,
            content: 'Intervening speech splits focus-1 into feed run.',
            ts: '2026-12-06T12:00:01Z',
        });
        const splitRun = Array.from(room.messages.children).find((n) => n.classList?.contains('chat-worklog-run'));
        assert.ok(splitRun, 'split feed run mounted');
        assert.equal(splitRun.querySelector('[data-worklog-toggle]').getAttribute('aria-expanded'), 'true', 'keep the visible call open through regrouping');
        const movedFocusRow = splitRun.querySelectorAll('.chat-worklog-row').find((r) => r.dataset.worklogKey === `tool:${ROOT}:focus-1`);
        assert.ok(movedFocusRow, 'focus-1 moved into split feed run');
        assert.equal(movedFocusRow.ownerDocument.activeElement, movedFocusRow.querySelector('.chat-worklog-row-btn'), 'keyboard focus follows the same invocation');
        assert.equal(movedFocusRow.dataset.rowExpanded, '1', 'user per-call disclosure preserved across split migration');
        assert.equal(movedFocusRow.querySelector('.chat-worklog-detail').hidden, false);
    } finally {
        room.close();
    }
});

test('replayed tool_evidence renders identical work log, distinguishes historical unknown/wait_ended/held/interrupted/check_failed/gaps, and never revives Running', async () => {
    const history = [
        {
            history_id: 'h-ev-1',
            role: 'system',
            system_type: 'task_evidence',
            task_id: ROOT,
            ts: '2026-12-06T11:00:00Z',
            task_terminal_status: 'completed',
            outcome_final: true,
            tool_calls: 8,
            tool_errors: 1,
            tool_evidence: {
                observations: [
                    { key: `tool:${ROOT}:i-start-only`, tool: 'read_file', target: 'README.md', fact: 'started', live: false, receipt: false, hostError: false, status: 'unknown', ts: '2026-12-06T11:00:01Z' },
                    { key: `tool:${ROOT}:i-wait`, tool: 'run_command', target: 'pytest', fact: 'started', live: false, receipt: false, hostError: false, status: 'unknown', ts: '2026-12-06T11:00:02Z' },
                    { key: `tool:${ROOT}:i-wait`, tool: 'run_command', target: 'pytest', fact: 'wait_ended', live: false, receipt: false, hostError: false, status: 'unknown', waited_ms: 15000, ts: '2026-12-06T11:00:17Z' },
                    { key: `tool:${ROOT}:i-late-ok`, tool: 'run_command', target: 'make build', fact: 'started', live: false, receipt: false, hostError: false, status: 'unknown', ts: '2026-12-06T11:00:20Z' },
                    { key: `tool:${ROOT}:i-late-ok`, tool: 'run_command', target: 'make build', fact: 'wait_ended', live: false, receipt: false, hostError: false, status: 'unknown', waited_ms: 5000, ts: '2026-12-06T11:00:25Z' },
                    { key: `tool:${ROOT}:i-late-ok`, tool: 'run_command', target: 'make build', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', elapsed_ms: 8200, ts: '2026-12-06T11:00:28Z' },
                    { key: `tool:${ROOT}:i-held`, tool: 'run_command', target: 'rm -rf /tmp/x', fact: 'settled', live: false, receipt: false, hostError: false, status: 'held', elapsed_ms: 120, ts: '2026-12-06T11:00:30Z' },
                    { key: `tool:${ROOT}:i-int`, tool: 'run_command', target: 'sleep 99', fact: 'settled', live: false, receipt: false, hostError: false, status: 'interrupted', elapsed_ms: 300, ts: '2026-12-06T11:00:31Z' },
                    { key: `tool:${ROOT}:i-chk`, tool: 'verify_and_record', target: 'npm test', fact: 'settled', live: false, receipt: false, hostError: false, status: 'ok', verification: { status: 'fail' }, elapsed_ms: 1100, ts: '2026-12-06T11:00:32Z' },
                    { key: `tool:${ROOT}:i-err`, tool: 'edit_text', target: 'app.js', fact: 'settled', live: false, receipt: false, hostError: true, status: 'error', elapsed_ms: 50, ts: '2026-12-06T11:00:33Z' },
                ],
                legacy: { calls: 1, errors: 0, wait_ended: false, unknown: false },
                coverage: { source: 'tools.jsonl', live_size: 1000, live_window: 500, archives: 0, archives_available: 0, archives_bounded: false, matched: 8, shown: 7, gaps: [] },
            },
        },
    ];
    const room = createRoom({ history });
    try {
        await room.instance.refreshHistory?.();
        await new Promise((resolve) => setTimeout(resolve, 20));
        const card = room.card(ROOT);
        const worklog = card.querySelector('[data-live-worklog]');
        assert.ok(worklog && !worklog.hidden, 'replayed work log mounted');
        worklog.querySelector('[data-worklog-toggle]').click();

        const rows = worklog.querySelectorAll('.chat-worklog-row');
        assert.equal(rows.length, 7);
        assert.deepEqual(
            rows.map((row) => row.querySelector('.chat-worklog-status').textContent),
            ['Outcome unknown', 'Wait ended', 'Wait ended · Done', 'Held', 'Interrupted', 'Check failed', 'Failed'],
        );
        // Privacy on replay: only exact builtin file tools display benign relative repo paths; commands/other tools hide targets.
        assert.equal(rows[0].querySelector('.chat-worklog-target').textContent, 'README.md');
        assert.equal(rows[1].querySelector('.chat-worklog-target').hidden, true);
        assert.equal(rows[5].querySelector('.chat-worklog-target').hidden, true);
        assert.equal(rows[6].querySelector('.chat-worklog-target').textContent, 'app.js');
        // Never says Running on replay.
        assert.ok(!collectText(worklog).includes('Running'));
        const gapEl = worklog.querySelector('.chat-worklog-gap');
        assert.equal(gapEl.hidden, false, 'bounded + legacy gap disclosed explicitly');
        assert.match(gapEl.textContent, /Only recent tool history was read/);
        assert.match(gapEl.textContent, /1 earlier tool call was recorded without per-invocation detail/);

        // Replay per-call inline disclosures show accurate status-specific details without expanding the card.
        rows[0].querySelector('.chat-worklog-row-btn').click();
        assert.match(rows[0].querySelector('.chat-worklog-detail-note').textContent, /no outcome in this view/);
        assert.equal(rows[0].querySelector('.chat-worklog-detail-path').textContent, 'README.md');
        rows[1].querySelector('.chat-worklog-row-btn').click();
        assert.match(rows[1].querySelector('.chat-worklog-detail-note').textContent, /Tool wait ended/);
        assert.match(rows[1].querySelector('.chat-worklog-detail-facts').textContent, /waited 15s/);
        rows[2].querySelector('.chat-worklog-row-btn').click();
        assert.match(rows[2].querySelector('.chat-worklog-detail-note').textContent, /Wait ended after 5\.0s; settled later as Done/);
        assert.match(rows[2].querySelector('.chat-worklog-detail-facts').textContent, /8\.2s/);
        rows[5].querySelector('.chat-worklog-row-btn').click();
        assert.match(rows[5].querySelector('.chat-worklog-detail-note').textContent, /Check did not pass/);
        rows[6].querySelector('.chat-worklog-row-btn').click();
        assert.match(rows[6].querySelector('.chat-worklog-detail-note').textContent, /host error/);
        assert.equal(rows[6].querySelector('.chat-worklog-detail-path').textContent, 'app.js');
        assert.equal(card.dataset.expanded, '0', 'replayed per-call disclosures never expand parent card');

        // Re-clicking collapses the inline detail cleanly.
        rows[0].querySelector('.chat-worklog-row-btn').click();
        assert.equal(rows[0].dataset.rowExpanded, '0');
        assert.equal(rows[0].querySelector('.chat-worklog-row-btn').getAttribute('aria-expanded'), 'false');
        assert.equal(rows[0].querySelector('.chat-worklog-detail').hidden, true);
    } finally {
        room.close();
    }
});

test('speech barriers split consecutive work-log runs chronologically alongside subagent runs without duplicating cards', () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        // Initial burst before speech (14:00:01 - 14:00:02)
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'read_file', invocation_id: 'inv-b1', display_target: 'a.js',
                is_error: false, status: 'ok', ts: '2026-12-06T14:00:01Z',
            },
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'read_file', invocation_id: 'inv-b2', display_target: 'b.js',
                is_error: false, status: 'ok', ts: '2026-12-06T14:00:02Z',
            },
        });

        // Intervening visible assistant speech bubble (14:00:05)
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: ROOT,
            content: 'Checked the initial files; running verification next.',
            ts: '2026-12-06T14:00:05Z',
        });

        // Subagent + tool burst AFTER first speech bubble (14:00:07 - 14:00:09)
        room.emit('chat', {
            role: 'system', is_progress: true, task_id: 'wl-sub-1',
            subagent_task_id: 'wl-sub-1', parent_task_id: ROOT, root_task_id: ROOT,
            delegation_role: 'subagent', subagent_role: 'verifier', subagent_event: 'running',
            content: 'Checking', ts: '2026-12-06T14:00:07Z',
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'run_command', invocation_id: 'inv-b3', display_target: 'npm test',
                is_error: false, status: 'ok', ts: '2026-12-06T14:00:08Z',
            },
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'edit_text', invocation_id: 'inv-b4', display_target: 'c.js',
                is_error: false, status: 'ok', ts: '2026-12-06T14:00:09Z',
            },
        });

        // Second speech bubble (14:00:12) and final tool call (14:00:15)
        room.emit('chat', {
            role: 'assistant', is_progress: false, task_id: ROOT,
            content: 'Applied the fix; double checking.',
            ts: '2026-12-06T14:00:12Z',
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'search_code', invocation_id: 'inv-b5', display_target: 'partitionWorkLogRuns',
                is_error: false, status: 'ok', ts: '2026-12-06T14:00:15Z',
            },
        });

        const feedKids = Array.from(room.messages.children);
        const rootCard = room.card(ROOT);
        // Scope strictly to the two assistant speech bubbles (excluding chrome like .typing-bubble and .chat-live-card).
        const bubbles = feedKids.filter((n) => n.classList.contains('chat-bubble')
            && !n.classList.contains('typing-bubble') && !n.classList.contains('chat-live-card'));
        const splitWorkLogs = feedKids.filter((n) => n.classList.contains('chat-worklog-run'));
        const splitSubagents = feedKids.filter((n) => n.classList.contains('chat-subagents-run'));

        assert.equal(bubbles.length, 2, 'two real speech barriers mounted');
        assert.equal(splitWorkLogs.length, 2, 'two post-speech work-log groups split cleanly');
        assert.equal(splitSubagents.length, 1, 'subagent chronology preserved alongside work-log runs');
        assert.equal(directSubagentNodes(splitSubagents[0]).length, 1);

        // Inline work log holds ONLY the pre-speech calls.
        const inlineWl = rootCard.querySelector('[data-live-worklog]');
        assert.equal(inlineWl.querySelector('.chat-worklog-counts').textContent, '2 reads');

        // Feed order: rootCard < bubble1 < (splitSubagent + splitWorkLog1) < bubble2 < splitWorkLog2
        const idx = (node) => feedKids.indexOf(node);
        assert.ok(idx(rootCard) < idx(bubbles[0]));
        assert.ok(idx(bubbles[0]) < idx(splitWorkLogs[0]));
        assert.ok(idx(splitWorkLogs[0]) < idx(bubbles[1]));
        assert.ok(idx(bubbles[1]) < idx(splitWorkLogs[1]));
        assert.equal(splitWorkLogs[0].querySelector('.chat-worklog-counts').textContent, '1 command · 1 edit');
        assert.equal(splitWorkLogs[1].querySelector('.chat-worklog-counts').textContent, '1 search');
        assert.equal(feedKids.filter((n) => n.classList.contains('chat-live-card') && n.dataset.taskId === ROOT).length, 1, 'zero duplicate root cards');
    } finally {
        room.close();
    }
});

test('child tool calls stay scoped to identifiable child card, orphan calls never attach to root, and receipt-only calls stay silent', () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        // 1. Receipt-only turn creates NO visible block and NO work log.
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: 'receipt-only-task', chat_id: 1,
                tool: 'move_to_project', invocation_id: 'inv-rec-1', routing_action: 'move_to_project',
                is_error: false, status: 'ok', ts: '2026-12-06T15:00:00Z',
            },
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: 'receipt-only-task', chat_id: 1,
                tool: 'finish_task', invocation_id: 'inv-rec-2', completion_control: true,
                is_error: false, status: 'ok', ts: '2026-12-06T15:00:01Z',
            },
        });
        assert.equal(room.card('receipt-only-task'), null, 'receipt-only task stays hidden');

        // 2. Root + identifiable child + unrelated orphan task.
        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'read_file', invocation_id: 'inv-root-1', display_target: 'root.py',
                is_error: false, status: 'ok', ts: '2026-12-06T15:01:00Z',
            },
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: ROOT, chat_id: 1,
                tool: 'finish_task', invocation_id: 'inv-root-rec', completion_control: true,
                is_error: false, status: 'ok', ts: '2026-12-06T15:01:01Z',
            },
        });
        room.emit('chat', {
            role: 'system', is_progress: true, task_id: 'child-1',
            subagent_task_id: 'child-1', parent_task_id: ROOT, root_task_id: ROOT,
            delegation_role: 'subagent', subagent_role: 'inspector', subagent_event: 'running',
            content: 'Inspecting child files', ts: '2026-12-06T15:01:02Z',
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: 'child-1', chat_id: 1,
                tool: 'search_code', invocation_id: 'inv-child-1', display_target: 'safe_tool_target',
                is_error: false, status: 'ok', ts: '2026-12-06T15:01:03Z',
            },
        });
        room.emit('log', {
            data: {
                type: 'tool_call_finished', task_id: 'orphan-task-99', chat_id: 1,
                tool: 'run_command', invocation_id: 'inv-orphan-1', display_target: 'echo orphan',
                is_error: false, status: 'ok', ts: '2026-12-06T15:01:04Z',
            },
        });

        const rootCard = room.card(ROOT);
        const childCard = room.card('child-1');
        const rootWl = rootCard.children.find((n) => n.classList.contains('chat-worklog'));
        const childWl = childCard.children.find((n) => n.classList.contains('chat-worklog'));
        assert.ok(rootWl && !rootWl.hidden);
        assert.ok(childWl && !childWl.hidden);
        assert.equal(rootWl.querySelector('.chat-worklog-counts').textContent, '1 read', 'root shows only its own non-receipt call, never child or orphan');
        assert.equal(childWl.querySelector('.chat-worklog-counts').textContent, '1 search', 'child shows its own tool call inline');
        assert.ok(!collectText(rootWl).includes('echo orphan'));
        assert.ok(!collectText(rootWl).includes('finish_task'));
    } finally {
        room.close();
    }
});

test('outage transitions live Running work-log rows to Outcome unknown with gap disclosure while preserving scroll position and composer draft', async () => {
    const room = createRoom({ chatId: 1, asPanel: false, idPrefix: 'chat' });
    try {
        await new Promise((resolve) => setTimeout(resolve, 0));
        const feed = room.messages;
        room.input.value = 'Keep my draft';
        Object.defineProperty(feed, 'scrollHeight', { get: () => 2200, set() {} });
        feed.clientHeight = 450;
        feed.listeners.get('wheel')[0]({ type: 'wheel', deltaY: -350, timeStamp: 850, target: feed });
        feed.scrollTop = 260;
        feed.listeners.get('scroll')[0]();

        room.seedCensus([{ activity_id: ROOT, phase: 'working', cancelable: true }]);
        room.emit('log', {
            data: {
                type: 'tool_call_started', task_id: ROOT, chat_id: 1,
                tool: 'run_command', invocation_id: 'inv-live-1', display_target: 'make test',
                ts: '2026-12-06T16:00:00Z',
            },
        });
        const card = room.card(ROOT);
        const wl = card.querySelector('[data-live-worklog]');
        wl.querySelector('[data-worklog-toggle]').click();
        const liveRow = wl.querySelector('.chat-worklog-row');
        const liveBtn = liveRow.querySelector('.chat-worklog-row-btn');
        liveBtn.focus();
        liveBtn.click();
        assert.equal(wl.querySelector('.chat-worklog-status').textContent, 'Running');
        assert.match(liveRow.querySelector('.chat-worklog-detail-note').textContent, /In progress/);
        assert.equal(feed.scrollTop, 260, 'scroll position untouched while reading above');
        assert.equal(room.input.value, 'Keep my draft', 'composer draft untouched');

        // Socket outage: never keep claiming Running, while preserving open row disclosure and focus!
        room.emit('close', {});
        assert.equal(wl.querySelector('.chat-worklog-row'), liveRow, 'row identity preserved across outage');
        assert.equal(liveRow.querySelector('.chat-worklog-row-btn'), liveBtn, 'button identity preserved across outage');
        assert.equal(document.activeElement, liveBtn, 'focus preserved across outage');
        assert.equal(liveRow.dataset.rowExpanded, '1', 'open inline detail preserved across outage');
        assert.equal(wl.querySelector('.chat-worklog-status').textContent, 'Outcome unknown');
        assert.match(liveRow.querySelector('.chat-worklog-detail-note').textContent, /Connection lost/);
        assert.match(wl.querySelector('.chat-worklog-meta').textContent, /connection lost/);
        assert.equal(wl.querySelector('.chat-worklog-gap').hidden, false);
        assert.match(wl.querySelector('.chat-worklog-gap').textContent, /Connection lost/);
    } finally {
        room.close();
    }
});
