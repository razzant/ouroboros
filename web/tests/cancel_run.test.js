import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';

import {
    summarizeChatLiveEvent,
    summarizeLogEvent,
    taskCancelPending,
    taskDoneIsTerminal,
    taskOutcomeSeverity,
    taskTerminalPhase,
} from '../modules/log_events.js';
import { isTerminalTaskPhase, rootProgressSummary, withTaskCostMeta } from '../modules/chat_activity.js';
import { attemptOf } from '../modules/settled_card.js';
import { cancelRunEligibility } from '../modules/task_control_menu.js';
import { captureLiveCardPhaseState, markCancelPending, restoreLiveCardPhaseState } from '../modules/task_phase_chip.js';
import { ElementStub, TextStub } from './chat_dom_fixture.js';

// --- cancelled severity reducer (added ONCE, consumed everywhere) ---

test('taskOutcomeSeverity classifies cancelled lifecycle as its own severity', () => {
    assert.equal(taskOutcomeSeverity({ status: 'cancelled' }), 'cancelled');
    // 'cancel_requested' as a STATUS is legacy replay only (phase A moved intent
    // to the typed cancel_state projection) — old frames still resolve honestly.
    assert.equal(taskOutcomeSeverity({ status: 'cancel_requested' }), 'cancelled');
    assert.equal(taskOutcomeSeverity({
        outcome_axes: { lifecycle: { status: 'cancelled' }, execution: { status: 'cancelled' } },
    }), 'cancelled');
});

// --- phase A: typed pending-cancel projection + interim card state ---

test('taskCancelPending reads the typed projection, never the status', () => {
    assert.equal(taskCancelPending({ status: 'running', cancel_state: 'pending' }), true);
    assert.equal(taskCancelPending({ status: 'scheduled', cancel_state: 'pending' }), true);
    // A settled record is settled — the projection cannot resurrect it.
    assert.equal(taskCancelPending({ status: 'cancelled', cancel_state: 'pending' }), false);
    assert.equal(taskCancelPending({ status: 'completed', cancel_state: 'pending' }), false);
    // No projection = no pending cancel.
    assert.equal(taskCancelPending({ status: 'running' }), false);
});

test('the cancel click shows the honest interim, not an instant Stopped', () => {
    // The click handler marks the card before dispatch, and the stored-record reconcile branches keep the
    // interim for a nonterminal record with cancel_state=pending instead of
    // finishing the card — through the SHARED taskCancelPending helper (AR2-8:
    // one consumer path for the typed projection, never an inline status peek).
    // Git's Windows checkout may expose CRLF even though the committed blob is
    // LF. Normalize the source before asserting the cross-file wiring so the
    // contract tests check behavior, not the platform's line-ending policy.
    const chat = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8')
        .replace(/\r\n/g, '\n');
    assert.match(chat, /markLiveCardCancelPending\(taskId, soft\);\n[\s\S]{0,600}await requestStop\(/);
    assert.match(chat, /taskCancelPending\(stored\)[\s\S]{0,200}return markLiveCardCancelPending\(taskId, taskSoftStopPending\(stored\)\)/);
    assert.doesNotMatch(chat, /cancel_state === 'pending'/);
    // Both pending words now come from the shared painter, not literals in chat.js.
    const doc = { createElement: (tag) => new ElementStub(tag, doc), createTextNode: (text) => new TextStub(text) };
    const liveCardRecords = new Map();
    const markPending = cardHandlers(['markLiveCardCancelPending'], { liveCardRecords, taskKey, markCancelPending });
    for (const [soft, policy, words] of [[false, 'immediate', 'Cancelling…'], [true, 'finalize', 'Finalizing…']]) {
        const record = { finished: false, phaseEl: doc.createElement('span') };
        liveCardRecords.set('r', record);
        assert.equal(markPending('r', soft), true);
        assert.equal(record.cancelPendingPolicy, policy);
        assert.equal(record.phaseEl.textContent, words);
        assert.equal(record.finished, false, 'pending is not a settled card');
    }
});

test('cancellation wins over failure-shaped teardown side facts', () => {
    // A cancelled workspace task legitimately has artifacts=missing — that must
    // not relabel an owner-requested cancellation as "Failed".
    assert.equal(taskOutcomeSeverity({
        status: 'cancelled',
        artifact_status: 'missing',
        outcome_axes: { lifecycle: { status: 'cancelled' }, artifacts: { status: 'missing' } },
    }), 'cancelled');
});

test('non-cancelled severities are unchanged', () => {
    assert.equal(taskOutcomeSeverity({ status: 'done' }), 'done');
    assert.equal(taskOutcomeSeverity({ outcome_axes: { lifecycle: { status: 'failed' } } }), 'error');
    assert.equal(taskOutcomeSeverity({ outcome_axes: { execution: { status: 'degraded' } } }), 'warn');
});

test('taskTerminalPhase maps every severity to its card phase', () => {
    assert.equal(taskTerminalPhase({ status: 'cancelled' }), 'cancelled');
    assert.equal(taskTerminalPhase({ outcome_axes: { lifecycle: { status: 'failed' } } }), 'error');
    assert.equal(taskTerminalPhase({ outcome_axes: { execution: { status: 'degraded' } } }), 'warn');
    assert.equal(taskTerminalPhase({ status: 'done' }), 'done');
});

// --- both task_done summarizers ---

test('chat live task_done summarizer renders an honest Stopped state', () => {
    const view = summarizeChatLiveEvent({ type: 'task_done', status: 'cancelled' });
    assert.equal(view.phase, 'cancelled');
    assert.equal(view.headline, 'Stopped');
    assert.equal(view.terminal, true);
});

test('chat live task_done summarizer keeps the clean Done contract', () => {
    const view = summarizeChatLiveEvent({ type: 'task_done', status: 'done' });
    assert.equal(view.phase, 'done');
    assert.equal(view.headline, 'Done');
});

test('logs task_done summarizer labels cancellation as Stopped', () => {
    const view = summarizeLogEvent({ type: 'task_done', status: 'cancelled' });
    assert.equal(view.phase, 'cancelled');
    assert.equal(view.headline, 'Stopped');
});

// --- terminal phase + history replay fallback ---

test('cancelled is a terminal card phase (card resolves, never re-inflates)', () => {
    assert.equal(isTerminalTaskPhase('cancelled'), true);
    assert.equal(isTerminalTaskPhase('done'), true);
    assert.equal(isTerminalTaskPhase('working'), false);
});

test('history replay of a cancelled root resolves to Stopped, not Done', () => {
    // The reload fallback builds {...row, status: task_terminal_status} and asks
    // taskTerminalPhase for the finishLiveCard phase (chat.js terminal fallback).
    const terminalRecord = { task_id: 'root1', status: 'cancelled' };
    assert.equal(taskTerminalPhase(terminalRecord), 'cancelled');
    assert.notEqual(taskTerminalPhase(terminalRecord), 'done');
});

// --- Cancel run eligibility (host-attested marker + structural gates) ---

test('Cancel run offered only on live, marker-attested root cards', () => {
    const eligible = {
        groupId: 'abc12345', isSubagent: false, finished: false, cancelable: true, converted: false,
    };
    assert.equal(cancelRunEligibility(eligible), true);
    // Subagent cards never offer it (the root cascade covers them).
    assert.equal(cancelRunEligibility({ ...eligible, isSubagent: true }), false);
    // The one remaining reusable slot (the legacy 'active' id) never offers it;
    // a consciousness wake-up is an ordinary direct turn and does.
    assert.equal(cancelRunEligibility({ ...eligible, groupId: 'active' }), false);
    assert.equal(cancelRunEligibility({ ...eligible, groupId: 'wake-1' }), true);
    // Finished and converted cards have nothing live to cancel.
    assert.equal(cancelRunEligibility({ ...eligible, finished: true }), false);
    assert.equal(cancelRunEligibility({ ...eligible, converted: true }), false);
    // Without the host-attested marker (e.g. a replayed subagent narration that
    // lost its lineage, or a card whose turn the supervisor no longer owns):
    assert.equal(cancelRunEligibility({ ...eligible, cancelable: false }), false);
    assert.equal(cancelRunEligibility({ ...eligible, groupId: '' }), false);
});

test('both cancel surfaces report a refused cancellation', () => {
    // A recorded Stop may answer 202 while teardown remains pending. A failed
    // intent write still refuses with 503 and must not read as a silent no-op.
    // S3: both surfaces route through the SHARED requestStop (one endpoint
    // binding for the dropdown's stop actions).
    const chat = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8');
    const activity = readFileSync(new URL('../modules/activity.js', import.meta.url), 'utf8');
    for (const source of [chat, activity]) {
        assert.match(source, /await requestStop\(/);
    }
    // ...and Activity no longer swallows a refused cancel (503) as a no-op click,
    // while keeping the documented 404 completion race graceful.
    assert.match(activity, /exc\?\.status !== 404/);
    assert.match(activity, /catch \(exc\)[\s\S]{0,400}showToast\(`Action failed/);
});

const chat = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const taskKey = (value) => String(value || '').trim();
// The private handlers' change booleans aren't exposed by the DOM. Run the
// actual bodies with controlled boundary effects; adjacent tests drive the card.
function cardHandlers(names, bindings) {
    const source = names.map((name) => {
        const body = chat.match(new RegExp(`^    (?:async )?function ${name}\\([\\s\\S]*?\\n    \\}`, 'm'))?.[0];
        assert.ok(body, `missing chat handler ${name}`);
        return body;
    }).join('\n');
    return new Function(...Object.keys(bindings), `${source}\nreturn ${names.at(-1)};`)(...Object.values(bindings));
}

test('a timeout-retry root gains Cancel run: the host marker is the truth for its current attempt', () => {
    const retry = { task_id: 'retry-1', root_task_id: 'original-1', task_attempt: 2, cancelable: true };
    const cancelableTaskIds = new Set();
    const progress = cardHandlers(['markTaskCancelable', 'updateLiveCardFromProgressMessage'], {
        taskKey, attemptOf, cancelableTaskIds, liveCardRecords: new Map([[retry.task_id, { cardAttempt: 2 }]]),
        modelWaits: { observe() {} }, _historyReplayActive: false, noteToolMetrics: () => true,
        syncCancelRunButton: () => false, subagentChildParents: new Map(), rootProgressSummary,
        lineReplyFields: () => ({}), withTaskCostMeta, queueTaskLiveUpdate: () => false,
        applySuggestedName: () => false, taskDoneIsTerminal,
    });
    assert.equal(progress({ ...retry, task_id: '' }), false, 'no task identity means no change');
    for (const [label, row, scope] of [
        ['unattested', { ...retry, cancelable: undefined }],
        ['scoped-away', retry, { grantCancelAuthority: false }],
        ['stale', { ...retry, task_attempt: 1 }],
    ]) {
        progress(row, scope);
        assert.deepEqual([...cancelableTaskIds], [], `${label} progress cannot grant Stop`);
    }
    assert.equal(progress(retry), true, 'an unchanged Stop button must not erase the tool-evidence change');
    assert.deepEqual([...cancelableTaskIds], ['retry-1'], 'the retry root may differ from the original root id');
    // The shared predicate owns Main/Project ingress; its routing cases live in chat_thread_routing.test.js.
    assert.match(chat, /const isMyThread = msg => chatThreadAccepts\(msg, isMain, chatId, state\.projectChatIds\);/);
    assert.match(chat, /updateLiveCardFromProgressMessage\(msg, \{ grantCancelAuthority: true \}\)/);
    // ...and the eligibility reducer still refuses subagent/finished/reusable cards,
    // so trusting the marker does not widen the button beyond live pooled roots.
    assert.equal(cancelRunEligibility({
        groupId: 'retry-1', isSubagent: false, finished: false, cancelable: true,
    }), true);
    assert.equal(cancelRunEligibility({
        groupId: 'child-1', isSubagent: true, finished: false, cancelable: true,
    }), false);
});

// cancel_pending_stop.test.js drives the full 200/404/503 matrix through the UI.
test('every Stop answer reconciles through the one helper; a refused one keeps its delta', async () => {
    const stop = chat.slice(chat.indexOf('async function cancelRunFromCard'), chat.indexOf('function restoreCardActivity'));
    assert.equal(stop.match(/\breadCardDetail\(/g)?.length, 1, 'one shared reader for every answer');
    for (const [status, detailChanged] of [[200, false], [404, true], [503, false], [503, true]]) {
        const record = { groupId: 'r', controlEpisode: {}, cancelRunBtn: { disabled: false } };
        const stored = { status: 'running' };
        const calls = [], writes = [];
        const cancel = cardHandlers(['cancelRunFromCard'], {
            taskKey, taskCancelPending, ACTION_FINALIZE: 'soft', liveCardRecords: new Map([['r', record]]),
            captureLiveCardPhaseState, restoreLiveCardPhaseState,
            withStableViewport: (write) => writes.push(write()),
            markLiveCardCancelPending: () => { record.cancelPendingPolicy = 'immediate'; },
            requestStop: async () => { if (status !== 200) throw Object.assign(new Error('Stop refused'), { status }); },
            showToast() {}, revokeManagedTaskCancelAuthority() {},
            readCardDetail: async (...args) => { calls.push(['read', ...args]); return stored; },
            reconcileCancelCardFromDetail: (...args) => { calls.push(['reconcile', ...args]); return detailChanged; },
            isPortal: () => false, setLiveCardPhase: () => false,
        });
        await cancel(record);
        assert.deepEqual(calls, [['read', record, { fresh: true }], ['reconcile', record, 'r', stored]], `HTTP ${status}`);
        assert.equal(writes.at(-1), detailChanged, `HTTP ${status}: preserve the reconcile delta even if rollback changes no chip`);
    }
});
