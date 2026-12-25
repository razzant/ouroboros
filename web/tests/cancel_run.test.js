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
import * as settledCard from '../modules/settled_card.js';
import { fmt } from '../modules/i18n.js';
import { cancelRunEligibility } from '../modules/task_control_menu.js';
import { captureLiveCardPhaseState, markCancelPending, restoreLiveCardPhaseState } from '../modules/task_phase_chip.js';
import { ElementStub, TextStub } from './chat_dom_fixture.js';

const { attemptOf, grantStop, revokeStop } = settledCard;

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

test('a cut-off work reads Stopped like a cancelled one, a rejected result stays an error', () => {
    assert.equal(taskOutcomeSeverity({ status: 'done' }), 'done');
    assert.equal(taskOutcomeSeverity({ outcome_axes: { lifecycle: { status: 'failed' } } }), 'cancelled');
    assert.equal(taskOutcomeSeverity({ outcome_axes: { lifecycle: { status: 'failed' }, review: { status: 'fail' } } }), 'error');
    assert.equal(taskOutcomeSeverity({ outcome_axes: { execution: { status: 'degraded' } } }), 'warn');
});

test('taskTerminalPhase maps every severity to its card phase', () => {
    assert.equal(taskTerminalPhase({ status: 'cancelled' }), 'cancelled');
    assert.equal(taskTerminalPhase({ outcome_axes: { lifecycle: { status: 'failed' } } }), 'cancelled');
    assert.equal(taskTerminalPhase({ outcome_axes: { review: { status: 'fail' } } }), 'error');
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
    assert.match(activity, /catch \(exc\)[\s\S]{0,400}showToast\(fmt\('Action failed: \{error\}'/);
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
    const cancelableTaskIds = new Map();
    const progress = cardHandlers(['markTaskCancelable', 'updateLiveCardFromProgressMessage'], {
        taskKey, attemptOf, grantStop, cancelableTaskIds, liveCardRecords: new Map([[retry.task_id, { cardAttempt: 2 }]]),
        modelWaits: { observe() {} }, isReplayActive: () => false, noteToolMetrics: () => true,
        syncCancelRunButton: () => false, subagentChildParents: new Map(), rootProgressSummary,
        lineReplyFields: () => ({}), withTaskCostMeta, queueTaskLiveUpdate: () => false,
        applySuggestedName: () => false, taskDoneIsTerminal,
    });
    assert.equal(progress({ ...retry, task_id: '' }), false, 'no task identity means no change');
    for (const [label, row, scope] of [
        ['unattested', { ...retry, cancelable: undefined }, true],
        ['scoped-away', retry, false],
        ['missing scope', retry],
        ['non-boolean scope', retry, { grantCancelAuthority: false }],
        ['stale', { ...retry, task_attempt: 1 }, true],
    ]) {
        progress(row, scope);
        assert.deepEqual([...cancelableTaskIds.keys()], [], `${label} progress cannot grant Stop`);
    }
    assert.equal(progress(retry, true), true, 'an unchanged Stop button must not erase the tool-evidence change');
    assert.deepEqual([...cancelableTaskIds.keys()], ['retry-1'], 'the retry root may differ from the original root id');
    // The shared predicate owns Main/Project ingress; its routing cases live in chat_thread_routing.test.js.
    assert.match(chat, /const isMyThread = msg => chatThreadAccepts\(msg, isMain, chatId, state\.projectChatIds\);/);
    assert.match(chat, /settled\(updateLiveCardFromProgressMessage\(msg, true\)\)/);
    assert.match(chat, /updateLiveCardFromProgressMessage\(evt, false\)/);
    assert.match(chat, /updateLiveCardFromProgressMessage\(msg, ongoing && msg\.project_mirror !== true\)/);
    // ...and the eligibility reducer still refuses subagent/finished/reusable cards,
    // so trusting the marker does not widen the button beyond live pooled roots.
    assert.equal(cancelRunEligibility({
        groupId: 'retry-1', isSubagent: false, finished: false, cancelable: true,
    }), true);
    assert.equal(cancelRunEligibility({
        groupId: 'child-1', isSubagent: true, finished: false, cancelable: true,
    }), false);
});

// A Stop grant and its revocation are one pair (settled_card.js, used by both live channels): a census
// miss or a missing detail retires Stop at the newest attempt the card or its own grant knows, so a
// delayed echo of that attempt registers nothing while a newer attempt is genuine work again. The
// presence read in chat.js looks the card id up directly, so neither way may key it differently.
test('a Stop revocation is attempt-keyed, and a grant registers the key the eligibility read looks up', () => {
    const grants = new Map();
    const revoked = { cardAttempt: 2, stopRevokedAt: 2 };
    assert.equal(grantStop(grants, revoked, 'r', 2), false, 'the revoked attempt rejects its own echo');
    assert.equal(grantStop(grants, revoked, 'r', 1), false, 'an older echo is stale too');
    assert.equal(grantStop(grants, revoked, 'r', undefined), false, 'an unnumbered echo speaks for its revoked card');
    assert.deepEqual([...grants.keys()], [], 'a rejected echo registers nothing the card could read');
    assert.equal(grantStop(grants, revoked, 'r', 3), true, 'a newer attempt re-earns Stop');
    assert.equal(grants.has('r'), true, 'the presence read is keyed by the card id alone');
    assert.equal(grants.get('r'), 3, 'the withdrawal remembers the newest attempt granted');
    assert.equal(grantStop(new Map(), { cardAttempt: 2 }, 'r', 2), true, 'without a revocation the host marker grants');
    assert.equal(grantStop(grants, undefined, 'cardless', 2), true, 'a cardless grant has no attempt to compare with');
    // A marker ahead of the number the card knows still revokes at that number: its later echo is stale.
    const blind = { cardAttempt: null };
    const early = new Map();
    assert.equal(grantStop(early, blind, 'b', 5), true, 'a card that opened mid-run may know its attempt only from the grant');
    revokeStop(early, blind, 'b');
    assert.equal(early.has('b'), false, 'the withdrawal removes exactly the key the grant wrote');
    assert.equal(blind.stopRevokedAt, 5, 'the revoked number survives the card never having seen it');
    assert.equal(grantStop(early, blind, 'b', 5), false, 'that attempt cannot come back');
    // A census miss for a record nobody holds still withdraws the grant its card would have read.
    const gone = new Map([['g', 2]]);
    revokeStop(gone, undefined, 'g');
    assert.equal(gone.has('g'), false, 'a cardless revocation clears the grant');
});

// Both registration ways run verbatim from chat.js, sharing one Map: an accepted marker reports its
// repaint, a rejected echo reports none. cancel_pending_stop.test.js drives the full 200/404/503 matrix through the UI.
test('the live marker grants Stop, the census revokes it, its own echo returns nothing and a newer attempt does', () => {
    const grants = new Map();
    const record = { groupId: 'live-1', cardAttempt: 3, finished: false, isSubagent: false };
    const liveCardRecords = new Map([['live-1', record]]);
    // chat.js asks the map for the card id alone, then hands that to the shared reducer.
    const offered = () => cancelRunEligibility({ groupId: record.groupId, isSubagent: record.isSubagent,
        finished: record.finished, cancelable: grants.has(record.groupId) });
    const repaint = () => true;  // so a grant that was refused cannot report a repaint
    const mark = cardHandlers(['markTaskCancelable'], {
        taskKey, grantStop, cancelableTaskIds: grants, liveCardRecords, syncCancelRunButton: repaint,
    });
    const withdraw = cardHandlers(['revokeManagedTaskCancelAuthority'], {
        revokeStop, cancelableTaskIds: grants, liveCardRecords, syncCancelRunButton: repaint,
    });
    assert.equal(mark('live-1', 3), true, 'the host-attested marker registers its attempt');
    assert.equal(offered(), true, 'and the running card offers Stop');
    withdraw('live-1');
    assert.equal(offered(), false, 'the census miss takes Stop away');
    assert.equal(record.stopRevokedAt, 3, 'at the attempt it retired');
    assert.equal(mark('live-1', 3), false, 'the retired attempt\'s delayed echo grants nothing');
    assert.equal(offered(), false, 'so no Stop comes back for it');
    assert.equal(mark('live-1', 4), true, 'a newer attempt is genuine work again');
    assert.equal(offered(), true, 'and its Stop is offered');
});

test('every Stop answer reconciles through the one helper; a refused one keeps its delta', async () => {
    const stop = chat.slice(chat.indexOf('async function cancelRunFromCard'), chat.indexOf('function restoreCardActivity'));
    assert.equal(stop.match(/\breadCardDetail\(/g)?.length, 1, 'one shared reader for every answer');
    for (const [status, detailChanged] of [[200, false], [404, true], [503, false], [503, true]]) {
        const record = { groupId: 'r', controlEpisode: {}, cancelRunBtn: { disabled: false } };
        const stored = { status: 'running' };
        const calls = [], writes = [];
        const cancel = cardHandlers(['cancelRunFromCard'], {
            ...settledCard, fmt, cancelableTaskIds: new Map(), currentActivity: () => undefined, taskKey, taskCancelPending, ACTION_FINALIZE: 'soft', liveCardRecords: new Map([['r', record]]),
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

// A Stop the server answered 404 (no active task) reads the task's stored detail: when that read names the attempt
// that ended, a later grant of that attempt cannot revive Stop, while a newer attempt's grant stays. A read that names
// no attempt cannot tell the ended one from a newer one granted during it, so that grant stays too. Other answers
// leave the grant as it was.
test('a Stop that found no active task retires the attempt its read names; other answers keep the grant', async () => {
    const ended = { task_id: 'r', task_attempt: 7, status: 'completed', task_phase: 'finalizing' };
    const press = async ({ status, stored = ended, during = () => {} }) => {
        const grants = new Map();
        const record = { groupId: 'r', cardAttempt: null, controlEpisode: {}, cancelRunBtn: { disabled: false } };
        assert.equal(grantStop(grants, record, 'r', undefined), true, 'a marker that named no attempt');
        const cancel = cardHandlers(['revokeManagedTaskCancelAuthority', 'cancelRunFromCard'], {
            ...settledCard, fmt, taskKey, taskCancelPending, ACTION_FINALIZE: 'soft', liveCardRecords: new Map([['r', record]]),
            revokeStop, cancelableTaskIds: grants, currentActivity: () => undefined, syncCancelRunButton: () => false,
            captureLiveCardPhaseState, restoreLiveCardPhaseState, withStableViewport: (write) => write(),
            markLiveCardCancelPending: () => { record.cancelPendingPolicy = 'immediate'; },
            requestStop: async () => { if (status !== 200) throw Object.assign(new Error('Stop refused'), { status }); },
            showToast() {}, readCardDetail: async () => { during(grants, record); return stored; },
            reconcileCancelCardFromDetail: () => false, isPortal: () => false, setLiveCardPhase: () => false,
        });
        await cancel(record);
        return { grants, record };
    };
    const gone = await press({ status: 404 });
    assert.equal(gone.record.stopRevokedAt, 7, 'the finalizing read names the attempt the Stop found ended');
    assert.equal(gone.grants.has('r'), false);
    assert.equal(grantStop(gone.grants, gone.record, 'r', 7), false, 'a late grant of that attempt cannot revive Stop');
    assert.equal(grantStop(gone.grants, gone.record, 'r', undefined), false, 'nor can an unnumbered one');
    assert.equal(grantStop(gone.grants, gone.record, 'r', 8), true, 'a newer attempt earns Stop');
    const running = await press({ status: 404, stored: { task_id: 'r', task_attempt: 7, status: 'running' } });
    assert.equal(running.record.stopRevokedAt, 0, 'a read that ends nothing adds nothing to the 404');
    assert.equal(grantStop(running.grants, running.record, 'r', 7), true, 'its running attempt earns Stop again');
    const successor = await press({ status: 404, during: (grants, record) => grantStop(grants, record, 'r', 8) });
    assert.equal(successor.grants.get('r'), 8, 'a newer attempt granted during the read keeps its Stop');
    assert.equal(successor.record.stopRevokedAt, 0);
    const unnumbered = { task_id: 'r', status: 'completed', task_phase: 'finalizing' };
    const blindRead = await press({ status: 404, stored: unnumbered, during: (grants, record) => grantStop(grants, record, 'r', 8) });
    assert.equal(blindRead.grants.get('r'), 8, 'an unnumbered read keeps the Stop granted during it');
    assert.equal(blindRead.record.stopRevokedAt, 0);
    const blindGone = await press({ status: 404, stored: unnumbered });
    assert.equal(blindGone.grants.has('r'), false, 'with no grant during it, the 404 still retires Stop');
    assert.equal(grantStop(blindGone.grants, blindGone.record, 'r', undefined), false, 'and an unnumbered echo cannot revive it');
    for (const status of [200, 503]) {
        const kept = await press({ status });
        assert.equal(kept.grants.get('r'), 0, `HTTP ${status} keeps the grant`);
        assert.equal(kept.record.stopRevokedAt, undefined, `HTTP ${status} retires nothing`);
    }
});

// A first direct launch (physical 0) goes on as attempt 1 under queue number 1 (first_launch_continued): a revocation
// counts the state body's queue number only above 1 once the card knows its attempt or holds a grant.
test('a revocation leaves the continued first launch its Stop and retires only what its read ended', () => {
    const first = { cardAttempt: 0, controlQueueAttempt: 1 };
    const grants = new Map([['d', 0]]);
    revokeStop(grants, first, 'd');
    assert.equal(first.stopRevokedAt, 0, 'the first launch retires at its physical attempt');
    assert.equal(grantStop(grants, first, 'd', 0), false, 'its echo grants nothing');
    assert.equal(grantStop(grants, first, 'd', undefined), false, 'nor does an unnumbered one');
    assert.equal(grantStop(grants, first, 'd', 1), true, 'the attempt that goes on with it keeps its Stop');
    const retried = { cardAttempt: null, controlQueueAttempt: 2 };
    revokeStop(new Map(), retried, 'm');
    assert.equal(retried.stopRevokedAt, 2, 'above 1 the queue number is the physical attempt');
    const open = { cardAttempt: 7 };
    const held = new Map([['o', 7]]);
    assert.equal(revokeStop(held, open, 'o', { task_id: 'o', task_attempt: 7, status: 'running' }), open);
    assert.deepEqual([held.get('o'), open.stopRevokedAt], [7, undefined], 'a read that ends nothing keeps the grant');
    revokeStop(held, open, 'o', null);
    assert.deepEqual([held.has('o'), open.stopRevokedAt], [false, 7], 'a missing detail retires it');
    const next = { cardAttempt: 8 };
    const successor = new Map([['s', 8]]);
    revokeStop(successor, next, 's', { task_id: 's', task_attempt: 7, status: 'completed', task_phase: 'finalizing' });
    assert.deepEqual([successor.get('s'), next.stopRevokedAt], [8, undefined], 'a newer grant is its successor\'s own');
});
