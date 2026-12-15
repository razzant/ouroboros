import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';

import { apiClient, updateStrategyForPlan } from '../modules/api_client.js';
import { bindUpdateRefreshEvents, heldStatusOutranks, updateAttemptView, updatePillDetail, updatePillText, updateReadTicket, verifiedUpdatePlan } from '../modules/update_status.js';
import {
    applyFailureText,
    initUpdates,
    updateVerdict,
    restartStatusCanSettle,
    statusReadFailed,
} from '../modules/updates.js';
import { hostLivePage, settingsShows } from '../modules/live_pages.js';
import { NodeStub, orderedText, setup } from './dashboard_dom_fixture.js';


test('update failure renders the rollback stash disclosure without losing diagnostics', () => {
    const stash = 'a'.repeat(40);
    const note = `rolled back to 123456789abc; conflicting paths: "draft\\nname.txt"; `
        + `recover with \`git stash apply ${stash}\`\nGit diagnostics:\nCONFLICT from stdout`;
    const rendered = applyFailureText({ message: 'smoke failed', body: {
        rolled_back: true, rollback: note, stash_note: note,
    } });
    assert.ok(rendered.includes(note));
    // The update, not necessarily the checkout: a rollback may verify its target already present.
    assert.ok(rendered.includes('the update was rolled back') && !rendered.includes('checkout was rolled back'));
    assert.equal(rendered.split(`git stash apply ${stash}`).length - 1, 1);
    const pending = applyFailureText({ message: 'write failed', body: {
        reason: 'stash_recovery_incomplete', rolled_back: false,
        stash_note: 'Automatic recovery is unconfirmed; current files were left unchanged.',
    } });
    assert.ok(pending.includes('unconfirmed'));
    assert.ok(!pending.includes('was rolled back'));
});


class FakeWS {
    constructor() { this.listeners = new Map(); this.connected = false; }
    on(type, handler) {
        this.listeners.set(type, handler);
        return () => this.listeners.delete(type);
    }
    isConnected() { return this.connected; }
    emit(type, payload) {
        if (type === 'open' || type === 'close') this.connected = type === 'open';
        this.listeners.get(type)?.(payload);
    }
}


test('ordinary update selects clean or assisted merge without recovery replacement or client-side stash', () => {
    assert.equal(updateStrategyForPlan({
        available: true,
        kind: 'clean',
        local_dirty_count: 0,
        code_conflict_paths: [],
        doc_conflict_paths: [],
    }), 'auto_merge');
    assert.equal(updateStrategyForPlan({
        available: true,
        kind: 'conflicting',
        recommended_strategy: 'assisted',
        local_dirty_count: 2,
        code_conflict_paths: ['ouroboros/config.py'],
    }), 'assisted');
    assert.equal(updateStrategyForPlan({
        available: true,
        kind: 'clean',
        recommended_strategy: 'assisted',
        local_dirty_count: 0,
        code_conflict_paths: [],
        doc_conflict_paths: [],
    }), 'auto_merge');
    assert.equal(updateStrategyForPlan({ available: true, kind: 'unknown' }), '');
    assert.equal(updateStrategyForPlan({ available: false, kind: 'clean' }), '');

    const source = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    const ordinary = source.slice(
        source.indexOf('async function applyUpdate()'),
        source.indexOf('async function replaceWithOfficial()'),
    );
    assert.doesNotMatch(ordinary, /['"]replace['"]/);
    assert.doesNotMatch(ordinary, /updateApply\(['"]stash['"]/);

    // The pill is a pointer, not a second apply surface (owner decision
    // 2026-08-31): it must never call updateApply or preflight itself.
    const pill = readFileSync(new URL('../modules/update_status.js', import.meta.url), 'utf8');
    assert.doesNotMatch(pill, /updateApply\(/);
    assert.doesNotMatch(pill, /updatePreflight\(/);
    assert.match(pill, /openDashboardTab\('updates'\)/);
});


test('update apply sends exact preflight pins and recovery confirmation only when asked', async () => {
    const originalFetch = globalThis.fetch;
    const calls = [];
    globalThis.fetch = async (url, init) => {
        calls.push({ url, init, body: JSON.parse(init.body) });
        return { ok: true, status: 200, json: async () => ({ status: 'ok' }) };
    };
    try {
        const plan = { base_sha: 'base123', target_sha: 'target456' };
        await apiClient.updateApply('auto_merge', plan);
        await apiClient.updateApply('replace', plan, { confirmRecovery: true });
    } finally {
        globalThis.fetch = originalFetch;
    }

    assert.deepEqual(calls[0].body, {
        strategy: 'auto_merge',
        expected_base_sha: 'base123',
        expected_target_sha: 'target456',
    });
    assert.deepEqual(calls[1].body, {
        strategy: 'replace',
        expected_base_sha: 'base123',
        expected_target_sha: 'target456',
        confirm_recovery: true,
    });
});


test('detailed Updates UI makes destructive replacement an explicit recovery action', () => {
    const source = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.match(source, />Save recovery point<\/button>/);
    assert.doesNotMatch(source, />Promote to QA<\/button>/);
    assert.doesNotMatch(source, />Promote to Stable<\/button>/);
    assert.match(source, /does not change the official QA feed/);
    assert.match(source, /<summary>Recovery<\/summary>/);
    assert.match(source, />Replace with the official version<\/button>/);
    assert.match(source, /apiClient\.updateApply\('replace', plan, \{ confirmRecovery: true \}\)/);
    assert.match(source, /updatePreflight\(\)/);
    assert.match(source, /data\.check_ok === false/);
    assert.match(source, /!data\.from_cache.*official_status_requires_check/);
    assert.match(source, /restart_required/);
    // Restart now is honest about refusals: apiFetch does not reject on 4xx/5xx.
    assert.match(source, /async function restartNow\(\)/);
    assert.match(source, /if \(!resp\.ok\) throw new Error/);
    assert.match(source, /Rollback \$\{data\.switch_deferred \? 'recorded' : 'completed'\}:.*Restart Ouroboros to finish/s);
    assert.match(source, /Rollback \$\{data\.switch_deferred \? 'requested' : 'successful'\}:.*Server is restarting/s);
    assert.match(source, /Rollback failed:.*Runtime shutdown was incomplete/s);

    const pillSource = readFileSync(new URL('../modules/update_status.js', import.meta.url), 'utf8');
    assert.match(pillSource, /update_status_ready/);
});


test('the main pill says "Update", the word alone; the commit identity is its title (owner Q6=A, 21.11)', () => {
    const qa = { current_version: '6.87.6', latest_version: '6.87.6', current_sha: 'aaaaaaaa00000000', latest_sha: 'bbbbbbbb11111111' };
    assert.equal(updatePillText(qa), 'Update');
    assert.equal(updatePillDetail(qa), 'Update aaaaaaaa → bbbbbbbb');
    assert.equal(updatePillText({ current_version: '7.6.0', latest_version: '7.6.1' }), 'Update');
    assert.equal(updatePillDetail({ current_version: '7.6.0', latest_version: '7.6.1' }), 'Update 7.6.0 → 7.6.1');
    assert.equal(updatePillDetail({}), 'Update available');
});


test('main update dialog never invents facts for an unverified preflight', () => {
    assert.equal(verifiedUpdatePlan(null), null);
    assert.equal(verifiedUpdatePlan({ merge_plan: {
        available: true,
        kind: 'unknown',
        base_sha: 'base123',
        target_sha: 'target456',
        local_dirty_count: 0,
    } }), null);
    assert.deepEqual(verifiedUpdatePlan({ merge_plan: {
        available: true,
        kind: 'clean',
        base_sha: 'base123',
        target_sha: 'target456',
        local_dirty_count: 0,
    } }), {
        plan: {
            available: true,
            kind: 'clean',
            base_sha: 'base123',
            target_sha: 'target456',
            local_dirty_count: 0,
        },
        strategy: 'auto_merge',
    });

    // The verification helper still guards the one apply surface: the panel
    // imports it, and an unverified plan never reaches updateApply.
    const panel = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.match(panel, /verifiedUpdatePlan\(preflight\)/);
    assert.match(panel, /could not be verified\. No files were changed\./);
});

test('restart continuation and Replace gating are fail-closed in source', () => {
    const src = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    // The panel-lifetime flag re-applies restart_needed on every status refresh.
    assert.match(src, /restartNeeded && !data\?\.update_tx\?\.active \? 'restart_needed' : ''/);
    // A failed status read keeps the continuation too.
    assert.match(src, /setPhase\(restartNeeded \? 'restart_needed' : ''\)/);
    // render() alone owns the Replace gate, failing closed on unreadable status
    // and on every busy/blocked state including restart_needed.
    assert.match(src, /statusReadFailed\(latestStatus\) \|\| \[\s*'loading', 'checking', 'updating', 'preflighting', 'restarting',\s*'restart_required', 'restart_needed', 'resolving', 'unmanaged',\s*\]/);
    // The catches never assign replaceBtn.disabled themselves.
    const catches = src.split('catch').slice(1);
    for (const c of catches) {
        assert.doesNotMatch(c.slice(0, 400), /replaceBtn\.disabled\s*=/);
    }
});

test('Replace carries an in-flight latch that render respects across re-renders', () => {
    const src = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.match(src, /replaceBtn\.disabled = replaceInFlight \|\| statusReadFailed/);
    // The latch opens before the preflight request and closes in finally.
    const fn = src.slice(src.indexOf('async function replaceWithOfficial'));
    const body = fn.slice(0, fn.indexOf('async function', 10));
    assert.match(body, /replaceInFlight = true;[\s\S]*updatePreflight/);
    assert.match(body, /finally \{\s*replaceInFlight = false;\s*render\(\);/);
});

test('Replace outcomes say a restart was requested, never that the version already landed', () => {
    const src = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    const fn = src.slice(src.indexOf('async function replaceWithOfficial'));
    const body = fn.slice(0, fn.indexOf('async function', 10));
    const toasts = [...body.matchAll(/showToast\(['`]([^'`$]*)/g)].map((match) => match[1]);
    assert.deepEqual(toasts, [
        'Recovery needs a restart that could not be requested. Restart Ouroboros to finish.',
        'Restart requested to finish recovery with the official version.',
        'Recovery failed: ',
    ]);
    assert.ok(toasts.every((text) => !/restored|landed/i.test(text)));
});

test('restart refresh waits for a real reconnect before honoring boot status', () => {
    const ws = new FakeWS();
    let phase = 'restarting';
    const restartReads = [];
    let ordinaryReads = 0;
    const binding = bindUpdateRefreshEvents({
        ws,
        getPhase: () => phase,
        reconcileRestart: () => { restartReads.push(binding.restartEvidence(updateReadTicket())); },
        loadStatus: () => { ordinaryReads += 1; },
    });

    binding.beginRestarting();
    ws.emit('update_status_ready');
    ws.emit('open', { previouslyConnected: false });
    assert.equal(restartReads.length, 0, 'an old boot signal or first open cannot settle a restart');

    ws.emit('open', { previouslyConnected: true });
    assert.deepEqual(restartReads, [{ afterBootNotice: false }], 'same-SHA reconnect rereads durable update status');
    ws.emit('update_status_ready');
    assert.deepEqual(restartReads, [
        { afterBootNotice: false },
        { afterBootNotice: true },
    ], 'boot finalization gets one typed post-reconnect reconciliation');

    binding.beginRestarting();
    ws.emit('update_status_ready');
    assert.equal(restartReads.length, 2, 'a new restart episode resets the reconnect proof');

    phase = '';
    ws.emit('open', { previouslyConnected: true });
    phase = 'restarting';
    ws.emit('update_status_ready');
    assert.equal(restartReads.length, 2, 'an idle reconnect cannot leak proof into a later restart');

    phase = '';
    ws.emit('update_status_ready');
    assert.equal(ordinaryReads, 2, 'idle reconnect and ordinary ready both refresh status');
    binding.dispose();
    ws.emit('open', { previouslyConnected: true });
    ws.emit('update_status_ready');
    assert.equal(restartReads.length, 2, 'disposed restart listeners are inert');
    assert.equal(ordinaryReads, 2, 'disposed ordinary listener is inert');
});

test('a reconnect reads a deferred boot from status even when its cue was missed', () => {
    // server.py: a Colab boot that left Update undecided (e.g. store unpublished) reports it in status while it serves.
    const ws = new FakeWS();
    const restartReads = [];
    const binding = bindUpdateRefreshEvents({
        ws, getPhase: () => 'restarting', reconcileRestart: () => { restartReads.push(binding.restartEvidence(updateReadTicket())); }, loadStatus: () => {},
    });
    binding.beginRestarting();
    ws.emit('update_progress_changed');  // the cue, sent while this browser was still disconnected
    ws.emit('open', { previouslyConnected: true });
    assert.deepEqual(restartReads, [{ afterBootNotice: false }], 'only the reconnect reads status');
    const pending = { update_tx: { active: true, phase: 'pending_boot_smoke' } };
    assert.equal(restartStatusCanSettle({ ...pending, boot_deferred: true }, restartReads[0]), true,
        'the deferred boot, not "Restarting…", then owns the panel');
    assert.equal(restartStatusCanSettle(pending, restartReads[0]), false, 'a boot still starting keeps Restarting');
    assert.equal(restartStatusCanSettle({ ...pending, boot_deferred: 'true' }, restartReads[0]), false);
    assert.equal(restartStatusCanSettle({ ...pending, boot_deferred: true, warnings: ['status_error:down'] },
        restartReads[0]), false, 'a failed read supplies no result');
    binding.dispose();
});

const settle = () => new Promise((resolve) => setImmediate(resolve));

test('a post-reconnect restart read that proved nothing is read again, status only, with a growing pause', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const ws = new FakeWS();
    let phase = 'restarting';
    let unread = true;
    const reads = [];
    const binding = bindUpdateRefreshEvents({
        ws, getPhase: () => phase,
        reconcileRestart: async () => { reads.push(binding.restartEvidence(updateReadTicket())); return unread; },
        loadStatus: () => { throw new Error('an ordinary read or command during restarting'); },
    });
    const tick = async (ms) => { t.mock.timers.tick(ms); await settle(); };
    binding.beginRestarting();
    ws.emit('update_progress_changed');
    await tick(60000);
    assert.equal(reads.length, 0, 'no reread before the socket reopened');
    ws.emit('open', { previouslyConnected: true });
    await settle();
    for (const pause of [2000, 3000, 4500, 6750, 10125, 15188, 22782, 30000, 30000]) {
        const before = reads.length;
        await tick(pause - 1);
        assert.equal(reads.length, before, `nothing before ${pause} ms`);
        await tick(1);
        assert.equal(reads.length, before + 1, `one reread after ${pause} ms`);
    }
    unread = false;
    await tick(30000);
    const answered = reads.length;
    await tick(120000);
    assert.equal(reads.length, answered, 'a read that answers ends the rereads');
    unread = true;
    ws.emit('update_progress_changed');
    await settle();
    await tick(2000);
    assert.equal(reads.length, answered + 2, 'the next unproven read starts again from the shortest pause');
    phase = '';
    await tick(3000);
    assert.equal(reads.length, answered + 2, 'the phase left restarting: the due reread reads nothing');
    for (const end of [() => binding.beginRestarting(), () => binding.dispose()]) {
        phase = 'restarting';
        ws.emit('open', { previouslyConnected: true });
        await settle();
        const count = reads.length;
        end();
        await tick(120000);
        assert.equal(reads.length, count, 'a new episode or dispose cancels the pending reread');
    }
    assert.ok(reads.every((options) => options.afterBootNotice === false), 'no ready was seen');
});

// The panel's reconcile closure from this file on a socket; every status read waits for the order's answer, and any
// other apiClient call (a restart, an apply) is recorded as a command.
function restartPanel(t) {
    const src = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    const section = (start, end) => {
        const from = src.indexOf(start);
        const to = src.indexOf(end, from + 1);
        assert.ok(from >= 0 && to > from, start);
        return src.slice(from, to);
    };
    const body = section('    function restartObservation', '    let statusRefreshPromise');
    const waiting = [];
    const commands = [];
    const apiClient = new Proxy({}, { get: (target, name) => (name === 'updateStatus'
        ? () => new Promise((resolve, reject) => waiting.push({ resolve, reject }))
        : (...args) => commands.push([name, args])) });
    const ws = new FakeWS();
    const panel = Function('apiClient', 'readEvidence', 'statusReadFailed', 'restartStatusCanSettle', 'updateReadTicket', `'use strict'; let phase = 'restarting', latestStatus = null,
        unrefreshedReceipt = null, restartNeeded = true, restartReconcileInFlight = false,
        restartReconcileQueued = false;
        const restartRefresh = { restartEvidence: readEvidence };
        const render = () => {}; const setPhase = (next) => { phase = next; }; const keepUnreadLetter = (data) => data; const tookRead = () => {};
        let latestTicket = 0;
        ${body}
        return { reconcileRestartStatus, phase: () => phase };`)(apiClient, (ticket) => binding.restartEvidence(ticket), statusReadFailed, restartStatusCanSettle, updateReadTicket);
    const binding = bindUpdateRefreshEvents({ ws, getPhase: panel.phase, reconcileRestart: panel.reconcileRestartStatus,
        loadStatus: () => { throw new Error('an ordinary read during restarting'); } });
    binding.beginRestarting();
    t.after(() => binding.dispose());
    return { phase: panel.phase, ws, waiting, commands };
}

const BOOT = { update_tx: { active: true, phase: 'pending_boot_smoke' } };
const ANSWERS = {
    fail: (read) => read.reject(new Error('test: status unreachable')),
    error: (read) => read.resolve({ ...BOOT, boot_deferred: true, warnings: ['status_error:test'] }),
    pending: (read) => read.resolve(BOOT),
    deferred: (read) => read.resolve({ ...BOOT, boot_deferred: true }),
    refusal: (read) => read.resolve({ ...BOOT, available: false, check_ok: false, warnings: ['git_checkout_unverified:test'] }),
};
const EVENTS = { open: 'open', close: 'close', ready: 'update_status_ready', progress: 'update_progress_changed' };
// Played step by step: a socket event, the answer to the oldest waiting read, the reread's pause (wait), then the
// phase shown (R: still "Restarting…", S: settled) or that no read waits (none). stale: ws.js reports the late close of a
// socket it already replaced; the current one stays open.
const ORDERS = {
    'a failed read is read again until status answers; an answered boot phase waits for the next cue':
        'open fail R wait error R wait pending R wait none progress deferred S',
    'a reread alone reads the deferred boot whose cue was missed': 'open fail wait deferred S',
    'a reread can instead settle a checkout refusal without a ready cue': 'open fail wait refusal S wait none',
    'one socket keeps its ready for a later cue\'s read': 'open pending ready fail progress pending S',
    'and for its reread': 'open pending ready fail wait pending S',
    'a reopened socket does not inherit it; its own ready counts':
        'open pending ready fail close open fail wait pending R ready pending S',
    'nor does a read made while no socket is open': 'open pending ready fail close wait pending R',
    'nor a read queued behind an earlier one across the reopen': 'open ready close open fail pending R',
    'an earlier read\'s late answer does not settle past the reopened socket\'s own read':
        'open pending ready close open pending R pending R',
    'its ready proves nothing once it closed, though the status answers before the next open; a new one\'s ready does':
        'open ready close fail pending R open pending R ready pending S',
    'nor for an answer already on its way when it closed': 'open pending ready close pending R open pending ready pending S',
    'nor after the earlier read answered': 'open ready pending close pending R',
    'nor for the reread on its way': 'open pending ready fail wait close pending R open pending ready pending S',
    'closed, a failed read and a status error are still read again, and the deferred boot needs no ready':
        'open ready close fail fail wait error R wait deferred S',
    'the next open reads the boot that ended unseen': 'open ready close fail pending R none open deferred S',
    'an open socket\'s ready settles the read queued behind a failed one': 'open ready fail pending S',
    'and the one queued behind an answer from before it': 'open ready pending R pending S',
    'an older socket\'s late close takes nothing from the open one': 'open pending ready stale pending S',
};
for (const [name, order] of Object.entries(ORDERS)) {
    test(`restart order: ${name}`, async (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const panel = restartPanel(t);
        for (const step of order.split(' ')) {
            if (step === 'R' || step === 'S') assert.equal(panel.phase(), step === 'R' ? 'restarting' : '', `${order}: ${step}`);
            else if (step === 'none') assert.equal(panel.waiting.length, 0, `${order}: no read waits`);
            else if (step === 'wait') t.mock.timers.tick(30000);
            else if (step === 'stale') panel.ws.listeners.get('close')?.({});
            else if (ANSWERS[step]) {
                assert.ok(panel.waiting.length, `${order}: a read waits for "${step}"`);
                ANSWERS[step](panel.waiting.shift());
            } else panel.ws.emit(EVENTS[step], { previouslyConnected: true });
            await settle();
        }
        assert.deepEqual(panel.commands, [], 'nothing but status is read; no restart or apply is sent again');
    });
}

test('restart reconciliation waits only for boot-owned transaction phases', () => {
    assert.equal(restartStatusCanSettle(null), false);
    assert.equal(restartStatusCanSettle('invalid'), false);
    assert.equal(restartStatusCanSettle({ warnings: ['status_error:down'] }), false);
    assert.equal(restartStatusCanSettle({}), true);
    assert.equal(restartStatusCanSettle({ update_tx: { active: false } }), true);
    assert.equal(restartStatusCanSettle({
        update_tx: { active: true, phase: 'pending_boot_smoke' },
    }), false);
    assert.equal(restartStatusCanSettle({
        update_tx: { active: true, phase: 'applying_replace' },
    }), false);
    assert.equal(restartStatusCanSettle({
        update_tx: { active: true, phase: 'pending_boot_smoke' },
    }, { afterBootNotice: true }), true);
    assert.equal(restartStatusCanSettle({
        update_tx: { active: true, phase: 'gate_blocked' },
    }), true);
    assert.equal(restartStatusCanSettle({
        update_tx: { active: true, phase: 'rolling_back' },
    }), true);
});

test('a verified Git hold replaces Restarting without claiming a new checkout or recovery action', () => {
    const detail = 'git_checkout_unverified:synthetic failure at local .git';
    const data = { managed: true, check_ok: false, warnings: [detail],
        update_tx: { active: true, phase: 'assisted_resolution', assisted_recovery_held: true } };
    const previous = { ...data, warnings: [], check_ok: true, checked_at: '2026-12-13T20:00:00Z' };
    assert.equal(heldStatusOutranks(previous, 3, data, 4), false, 'older green check cannot hide the hold');
    assert.equal(heldStatusOutranks(previous, 5, data, 4), true, 'older response cannot override a newer read');
    assert.equal(restartStatusCanSettle(data), true);
    const verdict = updateVerdict(data, 'restarting');
    assert.equal(verdict.headline, 'Updates are waiting for Git.');
    assert.match(verdict.hint, /restart the server process/);
    assert.deepEqual(verdict.action, { id: 'check', label: 'Check again' });
    assert.deepEqual(verdict.codes, [detail]);
    assert.deepEqual(verdict.warnings, []);
});

test('all successful restart paths share one lifecycle entry', () => {
    const source = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.equal((source.match(/setPhase\('restarting'\)/g) || []).length, 1);
    // Definition plus rollback, ordinary apply, recovery replace, and Restart now.
    assert.equal((source.match(/enterRestarting\(\)/g) || []).length, 5);
    assert.doesNotMatch(source, /restartNeeded = false;\s*enterRestarting\(\)/);
});


test('a showing of Updates reads the server under either list: at rest it says the status, and a restart that is owed or asked for stands over what a server that still owes it answers', async (t) => {
    // The real panel on the seam that tells it when it is on screen (live_pages.js). Replace and Restart are answered here in
    // memory, so nothing is updated and nothing restarts. The status is answered as the server answers it: an update on
    // offer, and from the moment its Replace answered "restart required" that attempt too, as every status read then holds
    // it (ouroboros/gateway/update_progress.py `_finish`, `_public`: the record ends `restart_required` for the generation
    // that serves; gateway/control.py `_managed_update_payload`: its transaction stays open, its check before the restart passed).
    const { mount, window, document, ws, routes } = setup(t);
    const reply = (data) => ({ ok: true, status: 200, json: async () => structuredClone(data) });
    const asked = { status: 0, versions: 0, sent: [] };
    const OWED = { update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: false, attempt_id: 'tx-1', pre_restart_smoke: 'passed' },
        update_progress: { operation_id: 'op-1', generation: 'server-1', current_generation: true, active: false, stage: 'checking', result: 'restart_required',
            restart_required: true, error: 'restart callback is unavailable', outcome: '', tx_attempt_id: 'tx-1',
            started_at: '2026-12-07T00:01:00Z', stage_started_at: '2026-12-07T00:01:10Z' } };
    let holds = {};
    const answer = (path, body, then = () => {}) => routes.set(path, (_url, init = {}) => { asked.sent.push(`${init.method} ${path}`); then(); return reply(body); });
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/update/status', () => { asked.status += 1; return reply({ managed: true, update_channel: 'stable', available: true, check_ok: true,
        safe_to_apply: true, behind: 1, latest_version: '2.0', checked_at: '2026-12-07T00:00:00Z', ...holds }); });
    routes.set('/api/git/log', () => { asked.versions += 1; return reply({ commits: [], tags: [] }); });
    answer('/api/update/preflight', { merge_plan: { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) } });
    answer('/api/update/apply', { status: 'restart_required', error: 'restart callback is unavailable' }, () => { holds = OWED; });
    answer('/api/command', { ok: true });
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates', settingsPath: '' };
    initUpdates({ mount, ws, state });
    const level = new NodeStub('section');  // Settings' place for the page
    hostLivePage('updates', level);
    const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const place = (page) => { state.activePage = page; window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } })); };
    const tab = (name) => { state.dashboardActiveSubtab = name; window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: name } })); };
    // The four showings: the Dashboard returned to with the page open, its tab chosen again, and the same two under Settings.
    const showings = {
        'the Dashboard returned to': async () => { place('chat'); await settle(); place('dashboard'); await settle(); },
        'its tab chosen again': async () => { tab('costs'); await settle(); tab('updates'); await settle(); },
        'Settings returned to': async () => { place('chat'); settingsShows(''); await settle(); place('settings'); settingsShows('updates', 'returned'); await settle(); },
        'its Settings row pressed': async () => { settingsShows(''); await settle(); settingsShows('updates', 'opened'); await settle(); },
    };
    const underSettings = async () => { state.settingsPath = 'updates'; place('settings'); settingsShows('updates', 'opened'); await settle(); };
    const underDashboard = async () => { state.settingsPath = ''; settingsShows(''); place('dashboard'); await settle(); };
    const primary = mount.querySelector('#btn-update-primary');
    const body = mount.querySelector('#page-updates');
    const panel = () => [body.querySelector('#updates-summary').textContent, primary.textContent, primary.disabled];
    const reads = () => [asked.status, asked.versions];
    // Every showing asks the server: a return the status alone, once; an opening the status and the versions.
    const everyShowing = async (expected, words) => {
        let [status, versions] = reads();
        for (const [how, show] of Object.entries(showings)) {
            if (how === 'Settings returned to') { await underSettings(); [status, versions] = reads(); }
            await show();
            const opened = how === 'its tab chosen again' || how === 'its Settings row pressed';
            assert.deepEqual([panel(), reads()], [expected, [status += 1, versions += opened ? 1 : 0]], `${how}: ${words}`);
        }
        assert.equal(body.parentElement, level, 'the one body stands under Settings while Settings shows it');
        await underDashboard();
        assert.deepEqual([panel(), body.parentElement], [expected, mount], `back under the Dashboard, which takes the body back: ${words}`);
    };
    tab('updates');
    await settle();
    const offer = panel();
    assert.deepEqual([offer[1], offer[2], reads()], ['Update to 2.0', false, [1, 1]], 'at rest the panel offers the update the status names');
    await everyShowing(offer, 'an ordinary showing reads again');

    // Recovery's Replace is answered "landed, restart it yourself": the panel owes a restart and says how.
    const replaced = body.querySelector('#btn-update-replace').fire('click');
    await settle();
    const dialog = document.body.querySelector('[role="dialog"]');
    await dialog.parentElement.fire('click', { target: dialog.querySelector('[data-confirm-ok]') });
    await replaced;
    await settle();
    const owed = panel();
    assert.deepEqual(owed, ['The update needs a restart that could not be requested automatically.', 'Restart now', false]);
    await everyShowing(owed, 'the server is asked, still owes the restart, and the instruction stays: no read puts the update offer in its place');

    // Restart now is asked for: the control waits, disabled, for the reconnect, whatever a showing reads meanwhile.
    await primary.fire('click');
    await settle();
    const waiting = panel();
    assert.deepEqual(waiting, ['Restarting the server…', 'Restarting…', true]);
    for (const [how, show] of Object.entries(showings)) {
        if (how === 'Settings returned to') await underSettings();
        await show();
        assert.deepEqual(panel(), waiting, `${how}: a pending restart stays pending: no second Update or Restart is offered`);
    }
    await underDashboard();
    assert.deepEqual(panel(), waiting, 'back under the Dashboard: a pending restart stays pending');
    assert.deepEqual(asked.sent, ['POST /api/update/preflight', 'POST /api/update/apply', 'POST /api/command'], 'each action was asked once');
});

const keptFence = {
    reason: 'update_writer_fence_blocked', restart_required: true,
    error: 'Could not prove every repository writer stopped. The repository was not changed, but runtime shutdown may be incomplete.'
        + ' In Activity › Background, use Stop if offered. If every affected service is confirmed stopped, restart'
        + ' Ouroboros before retrying. Otherwise choose Restart in Windows (not Shut down with Fast Startup) and'
        + ' reopen Ouroboros promptly. A reboot can confirm a stop only if the new uptime is below the service\'s'
        + ' saved uptime. Other blockers may still keep the operation from completing.',
    blockers: ['kept_service:launch-fixture', 'kept_start_in_flight'],
};
const keptAttempt = { ...keptFence, operation_id: 'op-kept', generation: 'before-restart', current_generation: true,
    active: false, stage: 'stopping_services', result: 'failed', outcome: 'not_applied', concluded_by: 'executor', work_stop: 'invoked' };

function keptServicePanel(t) {
    const fixture = setup(t);
    orderedText(t); // Parse character references in HTML text as the browser does, rather than compare entity spelling.
    const { mount, window, ws, routes } = fixture;
    const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
    const offer = { managed: true, update_channel: 'stable', available: true, check_ok: true, safe_to_apply: true, latest_version: '2.0' };
    const status = (progress) => reply({ ...offer, update_tx: { active: false }, update_progress: progress });
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/git/log', reply({ commits: [], tags: [] }));
    routes.set('/api/update/preflight', reply({ merge_plan: {
        kind: 'clean', available: true, base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), local_dirty_count: 0,
    } }));
    routes.set(`/api/update/remote-impact?target=${'b'.repeat(40)}`, reply({ supported: true, lines: [] }));
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates', settingsPath: '' };
    initUpdates({ mount, ws, state });
    const open = () => window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    const node = (id) => mount.querySelector(`#${id}`);
    return { ...fixture, open, node, reply, status, visibleHelp: () => [node('updates-hint'), node('updates-attempt-text')]
        .filter((el) => !el.hidden).map((el) => el.textContent).join(' ') };
}

function assertKeptServiceDetails(facts) {
    assert.equal(facts.closest('details')?.hidden, false, 'the diagnostic belongs in an available disclosure');
    for (const [label, value] of [['Blocked by', keptFence.blockers.join(', ')], ['Error', keptFence.error]]) {
        const cell = facts.querySelectorAll('dt').find((dt) => dt.textContent === label)?.nextElementSibling;
        assert.equal(cell?.tagName, 'dd', `${label} has its own value`);
        assert.equal(cell.textContent, value, `${label} retains the exact response text`);
    }
}

async function checkKeptServiceRefusal(t, replace) {
    const { document, routes, calls, toasts, open, node, reply, status, visibleHelp } = keptServicePanel(t);
    routes.set('/api/update/status', status());
    open();
    await settle();
    let finishStatus;
    const pendingStatus = new Promise((resolve) => { finishStatus = resolve; });
    const sent = [];
    routes.set('/api/update/apply', (_url, init) => {
        sent.push([init.method, JSON.parse(init.body)]);
        routes.set('/api/update/status', () => pendingStatus);
        return reply(keptFence, 409);
    });
    const operation = node(replace ? 'btn-update-replace' : 'btn-update-primary').fire('click');
    await settle();
    const dialog = document.body.querySelector('[role="dialog"]');
    assert.ok(dialog, 'the verified preflight reached confirmation');
    assert.deepEqual(sent, [], 'preflight does not apply without confirmation');
    await dialog.parentElement.fire('click', { target: dialog.querySelector('[data-confirm-ok]') });
    await settle();

    const assertInstruction = () => {
        const restart = node('btn-update-primary');
        assert.deepEqual([restart.textContent, restart.dataset.action, restart.hidden, restart.disabled], ['Restart now', 'restart', false, false]);
        const text = visibleHelp();
        assert.match(text, /Activity › Background, use Stop if offered/);
        assert.match(text, /If all affected services are confirmed stopped, use Restart now to restart Ouroboros before retrying/);
        assert.match(text, /Otherwise choose Restart in Windows \(not Shut down\) and reopen Ouroboros right away/);
        assert.equal(text.split('choose Restart in Windows').length, 2);
        assert.match(text, /Other issues also blocked this update/);
        assert.doesNotMatch(text, /restart, then retry|kept_service:|new uptime/);
    };
    try {
        assertInstruction();  // the follow-up GET has not returned
        assert.deepEqual(toasts(), ['The update could not confirm that a Windows service stopped.']);
        assertKeptServiceDetails(node('updates-facts'));
    } finally {
        routes.set('/api/update/status', status(keptAttempt));
        finishStatus(status(keptAttempt));
        await operation;
        await settle();
    }
    assertInstruction();
    assert.match(node('updates-attempt-text').textContent, /Running work may have been interrupted/);
    assertKeptServiceDetails(node('updates-attempt-facts'));
    assert.doesNotMatch(node('updates-facts').textContent, /kept_service:/);
    assert.deepEqual(sent, [['POST', { strategy: replace ? 'replace' : 'auto_merge',
        expected_base_sha: 'a'.repeat(40), expected_target_sha: 'b'.repeat(40), ...(replace ? { confirm_recovery: true } : {}) }]]);
    assert.ok(!calls.includes('/api/command'), 'the hint does not restart anything');
    const commands = [];
    routes.set('/api/command', (_url, init) => { commands.push([init.method, JSON.parse(init.body)]); return reply({ ok: true }); });
    await node('btn-update-primary').fire('click');
    await settle();
    assert.deepEqual(commands, [['POST', { cmd: '/restart', ui_control: { name: 'restart' } }]]);
}

for (const action of ['Apply', 'Replace']) {
    test(`${action}: the kept Windows service 409 shows one instruction and keeps exact blockers in Details`,
        (t) => checkKeptServiceRefusal(t, action === 'Replace'));
}

const restoreTarget = 'c'.repeat(40);
function restorePanel(t, refusal) {
    const panel = keptServicePanel(t);
    const { document, routes, calls, open, node, reply, status } = panel;
    routes.set('/api/update/status', status());
    routes.set('/api/git/log', reply({ commits: [{ sha: restoreTarget, message: 'Fixture version' }], tags: [] }));
    routes.set(`/api/update/remote-impact?target=${restoreTarget}&engine=1`, reply({ supported: true, lines: [] }));
    const sent = [];
    routes.set('/api/git/rollback', (_url, init) => {
        sent.push([init.method, JSON.parse(init.body)]);
        return reply(refusal, 409);
    });
    open();
    const restore = async (confirm) => {
        const operation = node('updates-commits').querySelector('button').fire('click');
        await settle();
        const dialog = document.body.querySelector('[role="dialog"]');
        assert.ok(dialog, 'Restore opens its own confirmation');
        assert.match(dialog.textContent, new RegExp(restoreTarget));
        assert.ok(!calls.includes('/api/git/rollback'), 'confirmation precedes the request');
        await dialog.parentElement.fire('click', { target: dialog.querySelector(confirm ? '[data-confirm-ok]' : '[data-confirm-cancel]') });
        await operation;
    };
    return { ...panel, restore, sent };
}

test('Restore: the kept Windows service 409 owns one instruction and its own Details, even with the same failed Update in history', async (t) => {
    const { routes, calls, toasts, open, node, status, visibleHelp, restore, sent } = restorePanel(t, keptFence);
    await settle();
    assert.equal(node('updates-attempt').hidden, true);
    await restore(false);
    assert.deepEqual(sent, []);
    await restore(true);
    const refused = 'The earlier version was not restored. A Windows service may still be running.';
    const assertRestoreRefusal = () => {
        assert.equal(node('updates-summary').textContent, refused);
        const restart = node('btn-update-primary');
        assert.deepEqual([restart.textContent, restart.dataset.action, restart.hidden, restart.disabled], ['Restart now', 'restart', false, false]);
        assert.match(visibleHelp(), /Activity › Background, use Stop if offered\. If all affected services are confirmed stopped, use Restart now to restart Ouroboros before retrying\. Otherwise choose Restart in Windows \(not Shut down\) and reopen Ouroboros right away\./);
        assert.equal(visibleHelp().split('choose Restart in Windows').length, 2);
        assert.match(node('updates-hint').textContent, /Other issues also blocked this restore\. See Details\./);
        assert.doesNotMatch(visibleHelp(), /restart, then retry|kept_service:|new uptime/);
        const facts = node('updates-facts');
        assert.equal(node('updates-facts-more').hidden, false);
        assert.ok(facts.textContent.includes(keptFence.reason));
        assertKeptServiceDetails(facts);
        assert.deepEqual(toasts(), [refused]);
    };
    assertRestoreRefusal();
    assert.equal(node('updates-attempt').hidden, true, 'the Restore response creates no Update attempt');

    routes.set('/api/update/status', status({ ...keptAttempt, current_generation: false }));
    open();
    await settle();
    assert.equal(node('updates-attempt-headline').textContent, 'No update was applied.');
    assertKeptServiceDetails(node('updates-attempt-facts')); // the prior Update retains its own Details
    assertRestoreRefusal();
    assert.deepEqual(sent, [['POST', { target: restoreTarget, label: restoreTarget.slice(0, 8) }]]);
    assert.ok(!calls.includes('/api/command') && !calls.includes('/api/update/apply'), 'no restart or update is sent');
});

test('Restore: an index lock 409 keeps its existing failure without a restart', async (t) => {
    const refusal = { reason: 'restore_not_applied', error: 'the restore was not applied: Git refused its reset: index locked' };
    const { toasts, node, visibleHelp, restore } = restorePanel(t, refusal);
    await settle();
    await restore(true);
    assert.deepEqual(toasts(), [`Rollback failed: ${refusal.error}`]);
    assert.equal(node('btn-update-primary').textContent, 'Update to 2.0');
    assert.doesNotMatch(visibleHelp(), /Restart in Windows/);
});

test('reopened Updates shows the same service instruction only while it belongs to the current server', async (t) => {
    const { routes, node, open, status, visibleHelp } = keptServicePanel(t);
    routes.set('/api/update/status', status(keptAttempt));
    open();
    await settle();
    assert.equal(node('btn-update-primary').textContent, 'Restart now');
    assert.equal(visibleHelp().split('choose Restart in Windows').length, 2);
    assert.doesNotMatch(visibleHelp(), /new uptime/);
    assertKeptServiceDetails(node('updates-attempt-facts'));

    routes.set('/api/update/status', status({ ...keptAttempt, current_generation: false }));
    open();
    await settle();
    assert.equal(node('btn-update-primary').textContent, 'Update to 2.0');
    assert.equal(node('updates-attempt-headline').textContent, 'No update was applied.');
    assert.match(visibleHelp(), /The update could not confirm that a Windows service stopped/);
    assert.doesNotMatch(visibleHelp(), /Restart now|Restart in Windows|new uptime/);
    assertKeptServiceDetails(node('updates-attempt-facts'));

    const groupOnly = { ...keptAttempt, current_generation: true, blockers: ['kept_services:unconfirmed'], error: 'A group still holds its writers.' };
    routes.set('/api/update/status', status(groupOnly));
    open();
    await settle();
    assert.equal(node('btn-update-primary').textContent, 'Restart now');
    assert.match(visibleHelp(), /A group still holds its writers/);
    assert.doesNotMatch(visibleHelp(), /Restart in Windows/);
});


test('pending local-work recovery never offers the refused in-app Restart', () => {
    const ordinary = { update_tx: { active: true, phase: 'pending_boot_smoke', pre_restart_smoke: 'passed' } };
    assert.equal(updateVerdict(ordinary).action.id, 'restart');
    const pending = { update_tx: { ...ordinary.update_tx, local_work_recovery: true } };
    for (const phase of ['', 'restarting', 'restart_needed', 'restart_required']) {
        const view = updateVerdict(pending, phase);
        assert.equal(view.action.id, 'check');
        assert.match(view.hint, /Quit and reopen/);
        assert.match(view.hint, /restart the server process/);
        assert.match(view.hint, /stash is retained/);
    }
});

test('the in-app Restart follows the attempt\'s own check or its own receipt, never the phase alone', () => {
    // pending_boot_smoke is what the restart admits (server_restart._RESTARTABLE_UPDATE_PHASES), and every lane records it
    // before its dependency and import check: the phase proves nothing until that attempt's check passed.
    const tx = (smoke, extra = {}) => ({ active: true, phase: 'pending_boot_smoke', attempt_id: 'tx-1',
        ...(smoke ? { pre_restart_smoke: smoke } : {}), ...extra });
    const verdict = (data) => updateVerdict({ managed: true, ...data }, '');
    assert.deepEqual(verdict({ update_tx: tx('passed') }).action, { id: 'restart', label: 'Restart now' });
    const checking = verdict({ update_tx: tx('pending') });
    assert.deepEqual([checking.headline, checking.action], ['Checking the update and dependencies…',
        { id: 'check', label: 'Check again' }]);
    // An older record or server that does not say how the check went is not made ready.
    assert.equal(verdict({ update_tx: tx('') }).action, null);
    // A passed check carried into another phase is no readiness there.
    for (const phase of ['applying_replace', 'gate_blocked', 'marker_cleanup_retry', 'rolling_back', 'committing_assisted']) {
        assert.notEqual(verdict({ update_tx: tx('passed', { phase }) }).action?.id, 'restart', phase);
    }
    // The apply's own answer that it could not request the restart stays this server's continuation: a store-less Replace
    // defers its check to the next start, so its transaction stays `pending`; an older record that never says how its
    // check went is ready on that receipt too, never on its phase.
    const receipt = { operation_id: 'op-1', current_generation: true, active: false, result: 'restart_required',
        restart_required: true, error: '', tx_attempt_id: 'tx-1' };
    for (const smoke of ['pending', '']) {
        const deferred = verdict({ update_tx: tx(smoke), update_progress: receipt });
        assert.deepEqual([deferred.state, deferred.action], ['restart_required', { id: 'restart', label: 'Restart now' }],
            smoke || 'unsaid');
        // An earlier server's receipt is not this server's restart: the transaction's own reading stands.
        const earlier = verdict({ update_tx: tx(smoke), update_progress: { ...receipt, current_generation: false } });
        assert.notEqual(earlier.action?.id, 'restart', `${smoke || 'unsaid'}, earlier server`);
    }
    // A check an earlier server's executor started and never finished (its process ended, its record unconcluded and
    // bound, as gateway/update_progress serves it): neither surface offers the restart; the next start reruns the check.
    const interrupted = { operation_id: 'op-2', generation: 'server-a', current_generation: false, active: false,
        stage: 'checking', result: '', outcome: '', tx_attempt_id: 'tx-1' };
    assert.notEqual(verdict({ update_tx: tx('pending'), update_progress: interrupted }).action?.id, 'restart');
    assert.deepEqual([updateAttemptView(interrupted, tx('pending')).pill, updateAttemptView(interrupted, tx('pending')).says],
        ['Confirming update…', 'stage']);
    // The post-boot readiness event alone settles a restart while the boot owns this phase, whatever the check said.
    for (const smoke of ['pending', 'passed', '']) {
        assert.equal(restartStatusCanSettle({ update_tx: tx(smoke) }), false, smoke || 'unsaid');
        assert.equal(restartStatusCanSettle({ update_tx: tx(smoke) }, { afterBootNotice: true }), true, smoke || 'unsaid');
    }
});
