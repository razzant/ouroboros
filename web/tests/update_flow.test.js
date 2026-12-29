import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';

import { apiClient, updateStrategyForPlan } from '../modules/api_client.js';
import { bindUpdateRefreshEvents, heldStatusOutranks, shareStatusRead, updateAttemptView, updatePillDetail, updatePillText, updateReadTicket, verifiedUpdatePlan } from '../modules/update_status.js';
import {
    applyFailureText,
    initUpdates,
    restartSuffix,
    updateVerdict,
    restartStatusCanSettle,
    statusReadFailed,
} from '../modules/updates.js';
import { sayUnsavedCheck } from '../modules/update_announcement.js';
import { conflictHistoryHtml, unsavedRequestWords, updateOverReview } from '../modules/update_letter_view.js';
import { hostLivePage, settingsShows } from '../modules/live_pages.js';
import { openAddSourceDialog } from '../modules/skill_dialogs.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { overlayPage } from './helpers/overlay_page.js';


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
        source.indexOf('async function replaceWithOfficial('),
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
        return { ok: true, status: 200, json: async () => ({ status: 'ok', restarting: true }) };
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

    const pillSource = readFileSync(new URL('../modules/update_status.js', import.meta.url), 'utf8');
    assert.match(pillSource, /update_status_ready/);
});


test('a failed Restore or Replace asks for a restart once', () => {
    assert.match(restartSuffix({ restart_required: true }), /restart Ouroboros before retrying/);
    assert.equal(restartSuffix({ restart_required: true, reason: 'update_writer_fence_blocked' }), '', 'its own sentence said it');
    for (const body of [{ restart_required: false }, undefined]) assert.equal(restartSuffix(body), '');
});

test('an active turn is named by its kind in the notice and Last attempt, and the advice covers a turn that waits for an answer', (t) => {
    const page = overlayPage(t, { entries: {
        'Live call': { text: 'Звонок' }, Chat: { text: 'Чат' },
        'Try again when it finishes.': { text: 'Дождись окончания работы и попробуй снова.' },
        'If you paused the chat, resume it.': { text: 'Если ты приостановил чат, возобнови его.' },
        'Answer any open question, then try again when the work finishes.': { text: 'Ответь на открытый вопрос.' },
    } });
    const body = { reason: 'update_writer_fence_blocked', restart_required: false,
        error: 'No work was stopped. Wait for this work to finish, then try again.',
        blockers: ['active:presence-direct', 'active:outside', 'active:voice', 'active:other'],
        active_writers: {
            'presence-direct': { kind: 'direct_chat', chat_id: 1, executor: 'inline_degraded' },
            outside: { kind: 'presence', chat_id: 42, executor: 'inline_degraded' },
            voice: { kind: 'direct_chat', chat_id: 7, executor: 'inline_call' },
            other: { kind: 'unknown' },
        } };
    const attempt = { ...body, operation_id: 'refused', result: 'failed', outcome: 'not_applied',
        current_generation: false, work_stop: 'none', concluded_by: 'executor' };
    const brief = applyFailureText({ message: body.error, body });
    const steps = 'Если ты приостановил чат, возобнови его. Ответь на открытый вопрос.';
    assert.equal(brief, `Work was still active: Чат, Presence, Звонок, Work. ${steps}`);
    const pair = { ...body, blockers: ['active:outside', 'active:second'],
        active_writers: { outside: body.active_writers.outside, second: { kind: 'presence', chat_id: 9 } } };
    assert.equal(applyFailureText({ message: body.error, body: pair }), 'Work was still active: Presence ×2. Ответь на открытый вопрос.');
    assert.match(applyFailureText({ message: body.error, body: { ...pair, restart_required: true } }),
        /Presence ×2\. New work is held\. Restart Ouroboros to continue\.$/, 'held work asks for the restart, not a wait');
    assert.ok(applyFailureText({ message: body.error, body: { ...body, stash_note: 'Edits are in a stash.' } }).endsWith('Edits are in a stash.'));
    // A live call asks aloud: only its end is awaited.
    assert.equal(applyFailureText({ message: body.error, body: { ...body, blockers: ['active:voice'] } }), 'Work was still active: Звонок. Дождись окончания работы и попробуй снова.');
    const opaque = /presence-direct|outside|voice|other|inline_|\d/;
    assert.equal(updateAttemptView(attempt).text, 'Work was still active: Чат, Presence, Звонок, Work. '
        + `This attempt stopped no running work. ${steps}`);
    assert.match(updateAttemptView({ ...attempt, ...pair }).text, /active: Presence ×2\. This attempt/);
    // One turn without facts keeps its id: nothing else names it.
    assert.match(updateAttemptView({ ...attempt, active_writers: { outside: body.active_writers.outside } }).text,
        /active: presence-direct, Presence, voice, other\./);
    assert.doesNotMatch(JSON.stringify(page.asked()), /presence-direct|outside|voice|42/);
    const legacy = { ...attempt, active_writers: undefined, error: 'pause it or restart Ouroboros' };
    assert.doesNotMatch(updateAttemptView(legacy).text, /pause|restart|Presence|Чат|Звонок/);
    assert.equal(applyFailureText({ message: legacy.error, body: legacy }), 'Work was still finishing. Дождись окончания работы и попробуй снова.');
    assert.doesNotMatch(updateAttemptView({ ...attempt, concluded_by: 'boot' }).text, /stopped no running work/);
    // Held work: the panel says the kinds and the restart above, the record below repeats neither, and the stash stays.
    const held = { ...attempt, restart_required: true, current_generation: true,
        error: 'New work is held. Restart Ouroboros to continue. Active at timeout: Presence from source room 42 (outside, inline_degraded).' };
    const above = updateVerdict({ managed: true, update_progress: held });
    assert.deepEqual([above.state, above.action.id, above.composed], ['restart_needed', 'restart', true]);
    assert.equal(above.hint, 'Work was still active: Чат, Presence, Звонок, Work. '
        + 'This attempt stopped no running work. New work is held. Restart Ouroboros to continue.');
    assert.equal(updateAttemptView(held).text, above.hint);
    assert.equal(updateAttemptView(held, null, { saidAbove: above.hint }).text, '');
    assert.equal(updateAttemptView({ ...held, stash_note: 'Edits are in a stash.' }, null, { saidAbove: above.hint }).text, 'Edits are in a stash.');
    for (const text of [brief, above.hint, updateAttemptView(attempt).text]) assert.doesNotMatch(text, opaque);
    // An older hold has only its server's sentence. After a restart no hold is claimed.
    const heldLegacy = { ...held, active_writers: undefined };
    assert.equal(updateVerdict({ managed: true, update_progress: heldLegacy }).hint, held.error);
    assert.equal(updateAttemptView(heldLegacy, null, { saidAbove: held.error }).text, '');
    assert.equal(updateVerdict({ managed: true, update_progress: { ...held, current_generation: false } }).composed, undefined);
    assert.doesNotMatch(updateAttemptView({ ...held, current_generation: false }).text, /restart|held/i);
});

test('the Details of a refusal by active work keep its codes and ids, and only a sentence that still holds', () => {
    const refused = { operation_id: 'refused', result: 'failed', outcome: 'not_applied', current_generation: true,
        reason: 'update_writer_fence_blocked', blockers: ['active:presence-1', 'active:task-2'], work_stop: 'none', concluded_by: 'executor',
        restart_required: false, stash_note: 'Edits are in a stash.', keep_branch: 'local-keep',
        error: 'Active work is still running (presence-1, task-2); wait for it to finish, pause it, or restart Ouroboros to clear the blocker.' };
    const rows = (progress) => Object.fromEntries(updateAttemptView(progress).details.map((row) => [row.label, row.value]));
    for (const current_generation of [true, false]) { // read at once and after the reload and restart that follow it
        const old = rows({ ...refused, current_generation });
        assert.deepEqual([old.Error, old.Reason, old['Blocked by'], old['Saved local work']],
            [undefined, 'update_writer_fence_blocked', 'active:presence-1, active:task-2', 'local-keep']);
        assert.match(updateAttemptView({ ...refused, current_generation }).text, /local-keep.*Edits are in a stash\./);
    }
    const active_writers = { 'presence-1': { kind: 'presence', chat_id: 42, executor: 'inline_degraded' } };
    assert.equal(rows({ ...refused, active_writers })['Blocked by'],
        'active:presence-1 (kind: presence, source chat_id: 42, executor: inline_degraded), active:task-2');
    // Held work needs this server's restart, and any other refusal has no words but its own.
    const held = { ...refused, restart_required: true, error: 'New work is held. Restart Ouroboros to continue.' };
    assert.equal(rows(held).Error, held.error);
    assert.equal(updateAttemptView(held).text.startsWith(held.error), true);
    const known = { ...held, blockers: ['active:presence-1'], active_writers };
    assert.deepEqual([rows(known).Error, rows(known)['Blocked by']],
        [held.error, 'active:presence-1 (kind: presence, source chat_id: 42, executor: inline_degraded)'], 'exact words stay in Details');
    assert.equal(rows({ ...held, current_generation: false }).Error, undefined, 'another server already runs');
    // A turn that awaits its start: the server alone knows whether a Project folder holds it, so its words are shown whole.
    const folder = { ...refused, stash_note: '', keep_branch: '', blockers: ['conversation_handoff:moved'],
        error: 'No work was stopped by this request. A conversation is waiting for its Project folder. Restore the folder or choose a usable one, then try again.' };
    assert.deepEqual([updateAttemptView(folder).text, rows(folder)['Blocked by'], rows(folder).Error],
        [folder.error, 'conversation_handoff:moved', folder.error]);
    const notice = (body) => applyFailureText({ message: body.error, body });
    assert.equal(notice(folder), folder.error, 'the record beside this notice keeps its code and id');
    assert.equal(notice({ ...folder, stash_note: 'Edits are in a stash.' }), `${folder.error} Edits are in a stash.`);
    assert.match(notice({ ...folder, blockers: ['conversation_handoff:moved', 'service:web'] }), /blocked by: conversation_handoff:moved, service:web$/);
    assert.match(notice({ ...folder, stash_note: '', blockers: Array.from({ length: 7 }, (_, i) => `service:s${i}`) }), /service:s4 and 2 more$/, 'a cut list says so');
    for (const other of [{ blockers: ['service:web'] }, { blockers: ['active:task-2', 'maintenance:gc'] }, { blockers: [] },
        { reason: 'update_rescue_incomplete' }, { outcome: 'failed' }]) {
        assert.equal(rows({ ...refused, ...other }).Error, refused.error, JSON.stringify(other));
    }
});

test('the panel says a refused stop once, and Recovery keeps the whole answer of a Restore refused by work until the next request', async (t) => {
    // The real panel, its versions list, confirmation and notice, over the answers of ouroboros/gateway/control.py `_fence_failure`.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { mount, ws, window, document, routes, toasts } = setup(t);
    const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
    const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const blockers = ['custody_service:4242 (service:web): did not end'];
    const held = { operation_id: 'op-1', current_generation: true, active: false, result: 'failed', outcome: 'not_applied',
        error: 'Nothing was applied. Work is held. Restart Ouroboros to continue; the blockers name what did not settle.',
        reason: 'update_writer_fence_blocked', blockers, work_stop: 'invoked', concluded_by: 'executor', restart_required: true };
    let progress = held;
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/update/status', () => reply({ managed: true, update_channel: 'stable', check_ok: true, update_tx: { active: false }, update_progress: progress }));
    routes.set('/api/git/log', () => reply({ commits: [{ sha: 'a'.repeat(40), short_sha: 'aaaaaaaaaa', message: 'Earlier' }], tags: [] }));
    initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();
    const shown = () => ['#updates-hint', '#updates-attempt-text'].map((id) => mount.querySelector(id)).map((node) => (node.hidden ? '' : node.textContent));
    assert.deepEqual(shown(), [held.error, ''], 'beside Restart now, not again in the record below');
    progress = { ...held, current_generation: false };
    ws.emit('update_progress_changed');
    await settle();
    assert.deepEqual(shown(), ['', held.error], 'after the restart the record keeps it');

    const section = mount.querySelector('#updates-restore-refusal'), recovery = mount.querySelector('.updates-recovery');
    const facts = () => { const cells = section.querySelector('dl').children; return Object.fromEntries(cells.flatMap((cell, i) => (i % 2 ? [] : [[cell.textContent, cells[i + 1].textContent]]))); };
    const words = () => section.querySelector('p').textContent;
    const press = async (ok = true, button = mount.querySelector('.updates-restore-row').querySelector('button')) => {
        const pressed = button.fire('click');
        await settle();
        const dialog = document.body.querySelector('[role="dialog"]');
        await dialog.parentElement.fire('click', { target: dialog.querySelector(ok ? '[data-confirm-ok]' : '[data-confirm-cancel]') });
        await pressed;
        await settle();
    };
    const wait = () => { t.mock.timers.tick(6000); t.mock.timers.tick(1000); };  // a notice's time, then its leaving
    const restore = async (body, status = 409) => {
        wait();
        routes.set('/api/git/rollback', () => { assert.equal(section.hidden, true, 'an earlier answer is gone once the next is asked'); return reply(body, status); });
        await press();
        return toasts().at(-1);
    };
    const base = { reason: held.reason, restart_required: false };
    assert.equal(section.hidden, true, 'nothing was refused yet');

    // Seven turns, one of a kind the server does not know: kinds in the notice and in view, every id and room in the rows.
    const active_writers = Object.fromEntries(Array.from({ length: 7 }, (_, i) => [`turn-${i}`,
        i < 2 ? { kind: 'direct_chat', chat_id: 100 + i, executor: 'inline_degraded' } : i < 6 ? { kind: 'presence', chat_id: 100 + i } : { kind: 'unknown' }]));
    const active = { ...base, active_writers, blockers: Object.keys(active_writers).map((id) => `active:${id}`),
        error: 'No work was stopped by this request. Active at timeout: seven.' };
    let toast = await restore(active);
    assert.match(words(), /^Work was still active: Chat ×2, Presence ×4, Work\. .*open question.*try again/);
    assert.ok(toast.includes(words()) && /Recovery/.test(toast) && !/turn-|\b10\d\b/.test(toast), toast);
    assert.equal(recovery.open, true);
    for (let i = 0; i < 7; i += 1) assert.ok(facts()['Blocked by'].includes(`active:turn-${i}`));
    for (let i = 0; i < 6; i += 1) assert.ok(facts()['Blocked by'].includes(`source chat_id: ${100 + i}`));
    assert.deepEqual([facts().Reason, facts().Error], [active.reason, active.error]);
    wait();
    assert.equal(toasts().length, 0, 'the notice leaves the buttons');
    assert.ok(!section.hidden && words(), 'the answer stays');
    const details = section.querySelector('details'), summary = details.querySelector('summary');
    details.open = true;
    summary.focus();
    const memory = overlayPage(t, { doc: document, entries: { Chat: { text: 'Чат' } } });
    assert.match(words(), /Чат ×2/);
    assert.ok(details.open && section.querySelector('summary') === summary && document.activeElement === summary);
    assert.equal(memory.asked().includes('If you paused the chat, resume it.'), false);
    recovery.open = false;
    window.dispatchEvent(new CustomEvent('ouro:language-changed'));
    assert.ok(!recovery.open && section.querySelector('details') === details && details.open);
    recovery.open = true;
    await press(false);
    assert.equal(section.hidden, false, 'a cancelled question asked nothing');

    // More handoffs than a notice ever named, and a stash: the sentence, the stash and every id.
    const waiting = { ...base, blockers: Array.from({ length: 6 }, (_, i) => `conversation_handoff:wait-${i}`),
        error: 'A conversation was waiting to start.', stash_note: 'Edits are in a stash.' };
    toast = await restore(waiting);
    assert.equal(words(), `${waiting.error} ${waiting.stash_note}`);
    assert.ok(toast.includes(waiting.stash_note) && !toast.includes('wait-'));
    assert.equal(facts()['Blocked by'], waiting.blockers.join(', '));
    assert.equal(facts().Error, undefined, 'the whole server sentence is already in the hint');

    // Turns without facts keep no guess about their kind; mixed blockers keep the server's sentence.
    await restore({ ...base, blockers: ['active:bare'], error: 'Busy.' });
    assert.ok(!/bare|Chat|Presence/.test(words()) && facts()['Blocked by'] === 'active:bare');
    await restore({ ...base, blockers, error: 'The blockers name what may still be running.' });
    assert.deepEqual([words(), facts()['Blocked by']], ['The blockers name what may still be running.', blockers[0]]);
    assert.equal(facts().Error, undefined);

    // A sent update takes the answer away, and its own refusal is Last attempt's.
    wait();
    routes.set('/api/update/preflight', reply({ merge_plan: { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) } }));
    let asked = 0;
    routes.set('/api/update/apply', () => { asked += 1; assert.equal(section.hidden, true); return reply(active, 409); });
    await press(true, mount.querySelector('#btn-update-replace'));
    assert.deepEqual([asked, section.hidden], [1, true]);

    // Any other failure keeps its own notice, which stays, and never the block: raw Git text is not said.
    toast = await restore({ error: 'Nothing was restored.', reason: 'restore_not_applied', details: 'fatal: raw git text', status: { details: 'fatal: raw git text' } });
    assert.equal(section.hidden, true);
    assert.match(toast, /Nothing was restored\. · reason: restore_not_applied$/);
    t.mock.timers.tick(600000);
    assert.equal(toasts().at(-1), toast, 'only this notice names it');

    // Held work asks for the restart, which ends the answer.
    await restore({ ...active, restart_required: true });
    assert.match(words(), /New work is held\. Restart Ouroboros/);
    assert.doesNotMatch(words(), /try again/);
    assert.equal(mount.querySelector('#btn-update-primary').dataset.action, 'restart');
    routes.set('/api/command', reply({ status: 'ok' }));
    await mount.querySelector('#btn-update-primary').fire('click');
    await settle();
    assert.deepEqual([section.hidden, section.textContent], [true, '']);
});

for (const next of ['Restore', 'Update', 'Replace', 'Restart']) {
    test(`a late Restore refusal cannot replace a later ${next} or reopen Recovery`, async (t) => {
        const { mount, ws, window, document, routes, toasts, calls } = setup(t);
        const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
        const settle = () => new Promise(resolve => setImmediate(resolve));
        const turn = { reason: 'update_writer_fence_blocked', blockers: ['active:older'], error: 'Earlier refusal.' };
        const newer = { reason: turn.reason, blockers: ['service:newer'], error: 'Newer refusal.' };
        const plan = { available: true, kind: 'clean', base_sha: 'a', target_sha: 'b', local_dirty_count: 0 };
        const owed = { operation_id: 'op', current_generation: true, active: false, result: 'failed', restart_required: true };
        routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
        routes.set('/api/update/status', reply({ managed: true, update_channel: 'stable', check_ok: true, available: true,
            current_sha: 'a', latest_sha: 'b', update_progress: next === 'Restart' ? owed : {} }));
        routes.set('/api/git/log', reply({ commits: [{ sha: 'a', message: 'Earlier' }] }));
        routes.set('/api/update/preflight', reply({ merge_plan: plan }));
        routes.set('/api/update/apply', reply(newer, 409));
        let finish, restart;
        routes.set('/api/command', () => new Promise(resolve => { restart = resolve; }));
        routes.set('/api/git/rollback', () => new Promise(resolve => { finish = resolve; }));
        initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
        await settle();
        const recovery = mount.querySelector('.updates-recovery'), section = mount.querySelector('#updates-restore-refusal');
        const restore = mount.querySelector('.updates-restore-row').querySelector('button'), primary = mount.querySelector('#btn-update-primary');
        const confirm = async () => {
            await settle();
            const dialog = document.body.querySelector('[role="dialog"]');
            await dialog.parentElement.fire('click', { target: dialog.querySelector('[data-confirm-ok]') });
            await settle();
        };
        recovery.open = true;
        const first = restore.fire('click');
        await confirm();
        assert.equal(typeof finish, 'function');
        routes.set('/api/git/rollback', reply(newer, 409));
        const press = (next === 'Restore' ? restore : next === 'Replace' ? mount.querySelector('#btn-update-replace') : primary).fire('click');
        if (next !== 'Restart') await confirm();
        await press;
        await settle();
        assert.equal(calls.filter(url => url === '/api/git/rollback').length, next === 'Restore' ? 2 : 1);
        if (next !== 'Restore') assert.ok(calls.includes(next === 'Restart' ? '/api/command' : '/api/update/apply'));
        assert.equal(section.hidden, next !== 'Restore');
        if (!section.hidden) assert.match(section.textContent, /Newer refusal/);
        const before = section.textContent, notices = toasts().length;
        recovery.open = false;
        const held = next === 'Replace';
        finish(reply(held ? { ...turn, restart_required: true, stash_note: 'Keep stash 123.' } : turn, 409));
        await first;
        window.dispatchEvent(new CustomEvent('ouro:language-changed'));
        assert.deepEqual([section.textContent, recovery.open], [before, false]);
        assert.deepEqual(toasts().slice(notices), held ? ['Keep stash 123.'] : []);
        if (held) assert.deepEqual([primary.dataset.action, primary.disabled], ['restart', false]);
        if (next === 'Restart') {
            restart(reply({ status: 'ok' }));
            await settle();
            assert.deepEqual([primary.dataset.action, primary.disabled], ['restart', true]);
        }
    });
}

// The panel's three questions each read first: the update's plan, or the effect on connected computers. A form opened during
// that read holds what is being typed, and a question mounted now would close it: the older press asks and sends nothing.
// A field of the page typed in meanwhile takes no turn: the question opens on Cancel, where the next key confirms nothing.
const LATE_QUESTIONS = {
    Update: ['/api/update/preflight', (mount) => mount.querySelector('#btn-update-primary')],
    Replace: ['/api/update/preflight', (mount) => mount.querySelector('#btn-update-replace')],
    Restore: [`/api/update/remote-impact?target=${'a'.repeat(40)}&engine=1`, (mount) => mount.querySelector('.updates-restore-row').querySelector('button')],
};
for (const [name, [read, button]] of Object.entries(LATE_QUESTIONS)) {
    test(`a late ${name} leaves a form opened after its press as it is typed and sends nothing, and the panel is at rest again; over a field of the page it asks on Cancel`, async (t) => {
        const { mount, ws, window, document, routes, calls, toasts } = setup(t);
        const reply = (data) => ({ ok: true, status: 200, json: async () => structuredClone(data) });
        const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
        routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
        routes.set('/api/update/status', reply({ managed: true, update_channel: 'stable', available: true, check_ok: true, safe_to_apply: true,
            behind: 1, latest_version: '2.0', checked_at: '2026-12-07T00:00:00Z' }));
        routes.set('/api/git/log', reply({ commits: [{ sha: 'a'.repeat(40), short_sha: 'aaaaaaaaaa', message: 'Earlier' }], tags: [] }));
        let answer;
        routes.set(read, () => new Promise((resolve) => { answer = resolve; }));
        initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
        await settle();
        const controls = () => ['#btn-update-primary', '#btn-update-replace'].map((id) => mount.querySelector(id)).map((node) => [node.textContent, node.disabled]);
        const rest = [['Update to 2.0', false], ['Replace with the official version', false]];
        assert.deepEqual(controls(), rest);
        const pressed = button(mount).fire('click');
        await settle();
        assert.equal(typeof answer, 'function', 'the press reads before it asks');
        const added = openAddSourceDialog({ api: {} });
        const form = document.body.querySelector('[role="dialog"]'), revision = form.querySelector('[data-source-revision]');
        revision.value = 'release/2.0';
        revision.focus();
        const facts = reply({ supported: true, merge_plan: { available: true, kind: 'clean', base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), local_dirty_count: 0 } });
        answer(facts);
        await settle();
        assert.deepEqual([document.body.querySelector('[role="dialog"]') === form, revision.value, document.activeElement === revision], [true, 'release/2.0', true]);
        await pressed;
        assert.deepEqual([controls(), toasts()], [rest, []]);
        await form.parentElement.fire('click', { target: form.querySelector('[data-dialog-cancel]') });
        assert.equal(await added, null);

        button(mount).fire('click');
        await settle();
        document.body.appendChild(document.createElement('textarea')).focus();
        answer(facts);
        await settle();
        const question = document.body.querySelector('[role="dialog"]'), cancel = question.querySelector('[data-confirm-cancel]');
        assert.equal(document.activeElement === cancel, true);
        await question.parentElement.fire('click', { target: cancel });
        await settle();
        assert.deepEqual(calls.filter((url) => ['/api/update/apply', '/api/git/rollback'].includes(url)), []);
    });
}

test('a newer read on the same channel can withdraw a conflict or either Replace question, including during preflight', async (t) => {
    const { mount, ws, window, document, routes, calls } = setup(t);
    const reply = data => ({ ok: true, status: 200, json: async () => structuredClone(data) });
    const settle = async () => { for (let i = 0; i < 4; i++) await new Promise(resolve => setImmediate(resolve)); };
    const offer = { managed: true, update_channel: 'stable', check_ok: true, available: true, current_sha: 'a', latest_sha: 'b' };
    const merge_plan = { available: true, kind: 'conflicting', base_sha: 'a', target_sha: 'b', local_dirty_count: 0 };
    let status = offer, answer;
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/update/status', () => reply(status));
    routes.set('/api/update/preflight', () => new Promise(resolve => { answer = () => resolve(reply({ merge_plan })); }));
    routes.set('/api/update/remote-impact?target=b', reply({ supported: true }));
    initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();
    const dialog = () => document.body.querySelector('[role="dialog"]');
    const primary = mount.querySelector('#btn-update-primary'), direct = mount.querySelector('#btn-update-replace');
    const share = facts => { status = { ...offer, ...facts }; shareStatusRead(status, updateReadTicket(), 'home'); };
    for (const [when, facts] of [
        ['reading', { current_sha: 'moved' }], ['conflict', { managed_by_deployment: 'Managed elsewhere' }],
        ['second', { update_tx: { active: true, phase: 'assisted_resolution' } }], ['second', { latest_sha: 'newer' }],
        ['second', { warnings: ['managed_updates_unavailable'] }], ['direct', { warnings: ['managed_updates_unavailable'] }],
    ]) {
        const done = (when === 'direct' ? direct : primary).fire('click');
        await settle();
        if (when === 'reading') share(facts);
        answer();
        await settle();
        if (when === 'second') {
            const first = dialog();
            await first.parentElement.fire('click', { target: first.querySelector('[data-confirm-alternative]') });
            await settle();
            assert.equal(dialog().querySelector('[data-confirm-ok]').textContent, 'Replace checkout');
        }
        if (when !== 'reading') {
            assert.ok(dialog(), when);
            share(facts);
        }
        await settle();
        assert.equal(dialog(), null, when);
        await done;
        if (facts.warnings) assert.ok(direct.disabled, 'the Recovery gate remains shut after the latch clears');
        share({});
        assert.deepEqual([primary.disabled, direct.disabled, calls.includes('/api/update/apply')], [false, false, false]);
    }

    // A late reconnect answer cannot revive a cancelled question. Losing that answer must
    // retire even a pinned Replace, without a second read hiding the failed one.
    for (const pinned of [false, true]) {
        const pressed = primary.fire('click');
        await settle();
        answer();
        await settle();
        if (pinned) {
            await dialog().parentElement.fire('click', { target: dialog().querySelector('[data-confirm-alternative]') });
            await settle();
        }
        const read = Promise.withResolvers();
        routes.set('/api/update/status', () => read.promise);
        calls.length = 0;
        ws.emit('open', { previouslyConnected: true });
        const cancel = dialog().querySelector('[data-confirm-cancel]');
        assert.equal(cancel.disabled, false);
        if (pinned) read.reject(new TypeError('Load failed'));
        else {
            await dialog().parentElement.fire('click', { target: cancel });
            assert.equal(dialog(), null);
            read.resolve(reply(offer));
        }
        await pressed;
        await settle();
        assert.equal(dialog(), null);
        assert.equal(direct.disabled, pinned);
        assert.deepEqual(calls, ['/api/update/status']);
    }
});

test('an unusable Apply reply never announces a restart or repeats the request; a refusal keeps its reason', async (t) => {
    const { mount, ws, window, document, routes, calls, toasts } = setup(t);
    const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
    const settle = () => new Promise(resolve => setImmediate(resolve));
    const offer = { managed: true, update_channel: 'stable', check_ok: true, available: true, current_sha: 'a', latest_sha: 'b' };
    const merge_plan = { available: true, kind: 'conflicting', base_sha: 'a', target_sha: 'b', local_dirty_count: 0 };
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/update/status', reply(offer));
    routes.set('/api/update/preflight', new TypeError('Lost the preview'));
    routes.set('/api/update/remote-impact?target=b', reply({ supported: true }));
    initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();
    const dialog = () => document.body.querySelector('[role="dialog"]');
    const press = async (selector) => {
        await dialog().parentElement.fire('click', { target: dialog().querySelector(selector) });
        await settle();
    };
    await mount.querySelector('#btn-update-primary').fire('click');
    await settle();
    assert.doesNotMatch(toasts().at(-1), /outcome unconfirmed/);
    assert.ok(!calls.includes('/api/update/apply'));
    routes.set('/api/update/preflight', reply({ merge_plan }));
    const unreadable = status => ({ ok: status === 200, status, json: async () => JSON.parse('') });
    const needsRestart = reply({ error: 'Merge failed', rolled_back: false, rollback: 'held',
        restart_required: true, stash_note: 'Check your files.' }, 500);
    const busy = reply({ error: 'Work still active.', reason: 'update_writer_fence_blocked', restart_required: false,
        blockers: ['active:outside'], active_writers: { outside: { kind: 'presence', chat_id: 42, executor: 'inline_degraded' } } }, 409);
    for (const [strategy, answer, ...words] of [
        ['auto_merge', busy, 'did not complete: Work was still active: Presence. Answer any open question, then try again when the work finishes.'],
        ['replace', busy, 'failed: Work was still active: Presence. Answer any open question, then try again when the work finishes.'],
        ['replace', unreadable(200), 'Recovery outcome unconfirmed'],
        ['replace', reply({}), 'Recovery outcome unconfirmed'],
        ['replace', reply({ status: 'assisted_started' }), 'Recovery outcome unconfirmed'],
        ['replace', reply({ status: 'ok', restarting: false }), 'Recovery outcome unconfirmed'],
        ['replace', reply({ error: 'release moved', reason: 'release_moved' }, 409), 'release moved'],
        ['replace', new TypeError('Failed to fetch'), 'Recovery outcome unconfirmed'],
        ['replace', unreadable(502), 'Recovery outcome unconfirmed'],
        ['assisted', reply({ status: 'ok' }), 'Update outcome unconfirmed'],
        ['assisted', new TypeError('Load failed'), 'Update outcome unconfirmed'],
        ['auto_merge', reply({ error: 'Gateway timeout' }, 504), 'Update outcome unconfirmed'],
        ['auto_merge', reply({ error: 'Git found conflicts. Check the update again and choose how to resolve them.',
            outcome: 'not_applied', reason: 'assisted_confirmation_required', stash_note: 'Edits restored.' }, 409),
            'Git found conflicts', 'Edits restored.'],
        ['assisted', needsRestart, 'Merge failed', 'Check your files.'],
    ]) {
        merge_plan.kind = strategy === 'auto_merge' ? 'clean' : 'conflicting';
        let posted;
        routes.set('/api/update/apply', (_, init) => {
            posted = JSON.parse(init.body);
            if (answer instanceof Error) throw answer;
            return answer;
        });
        mount.querySelector('#btn-update-primary').fire('click');
        await settle();
        if (strategy === 'replace') await press('[data-confirm-alternative]');
        calls.length = 0;
        const before = toasts().length;
        await press('[data-confirm-ok]');
        assert.equal(posted.strategy, strategy);
        assert.deepEqual(calls, ['/api/update/apply', '/api/update/status']);
        assert.equal(toasts().length, before + 1);
        for (const part of words) assert.ok(toasts().at(-1).includes(part), toasts().at(-1));
        assert.doesNotMatch(toasts().at(-1), /Restart requested|assisted_confirmation_required|update_writer_fence_blocked|outside|room 42/);
        assert.equal(mount.querySelector('#btn-update-replace').disabled, answer === needsRestart);
    }
});

test('a commit, a computer, a task and an error on Updates never reach the translator; the words around them do', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { mount, ws, window, document, routes, toasts } = setup(t);
    const page = overlayPage(t, { doc: document, entries: { 'Your local commits are kept on branch {branch}.': { text: 'Твои коммиты лежат в ветке {branch}.' },
        'Update available': { text: 'Есть обновление' }, 'Merged over a review FAIL.': { text: 'Влито поверх отказа ревью.' } } });
    const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
    const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const sha = 'c'.repeat(40);
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    let progress = { operation_id: 'op-1', active: false, current_generation: false, outcome: 'not_applied',
        result: 'failed', reason: 'gate_refused', error: 'Quill holds the lock.', keep_branch: 'quill/keep', concluded_by: 'executor' };
    routes.set('/api/update/status', () => reply({ managed: true, update_channel: 'stable', check_ok: true, available: true, safe_to_apply: true,
        official_repo_url: 'https://github.com/quill/fork', current_version: '7.14.0', latest_version: '7.15.0', current_short_sha: 'quillc0de',
        latest_message: 'Settings', local_changes: 'present', local_changes_base: 'quillba5e', warnings: ['odd_state: Quill is away'],
        update_tx: { active: false }, update_progress: progress,
        letter: { state: 'none', text: '', error_text: 'Quill: 503', request: { task_id: 'quill-81c2', status: 'running' } } }));
    routes.set('/api/git/log', reply({ branch: 'quill/main', sha: 'quillc0de', commits: [{ sha, short_sha: 'cccccccccc', message: 'Settings' }], tags: [] }));
    routes.set(`/api/update/remote-impact?target=${sha}&engine=1`, reply({ supported: false, lines: ['quill-mac: running sessions stop'],
        engine: { lines: ['Claudexor 6.6.4 is serving now.'] } }));
    routes.set('/api/git/rollback', reply({ status: 'ok', message: 'Moved to quill/main' }));
    initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();
    page.read(mount);
    const says = (id) => mount.querySelector(id).textContent;
    assert.match(says('#updates-attempt-text'), /^Quill holds the lock\. Твои коммиты лежат в ветке quill\/keep\.$/);
    assert.match(says('#updates-hint'), /Warning: odd_state: Quill is away/);
    assert.match(says('#updates-letter-note'), /\(task quill-81c2\)/);
    const row = mount.querySelector('.updates-restore-row'), message = row.querySelector('.updates-restore-msg');
    assert.deepEqual([message.textContent, message.getAttribute('title')], ['Settings', 'Settings'], 'a commit may be called Settings');
    const pressed = row.querySelector('button').fire('click');
    await settle();
    const dialog = document.body.querySelector('[role="dialog"]');
    page.read(document.body);
    assert.match(dialog.querySelector('[data-confirm-body]').textContent, /Go back to cccccccccc\?[\s\S]*Connected computers after this change\nquill-mac: running sessions stop/);
    await dialog.parentElement.fire('click', { target: dialog.querySelector('[data-confirm-ok]') });
    await pressed;
    await settle();
    page.read(document.body);
    assert.equal(toasts()[0], 'Rollback successful: Moved to quill/main. Server is restarting...');
    // An attempt of this very server that ended on an error: the hint is that error, as its author wrote it.
    const owed = updateVerdict({ update_progress: { ...progress, current_generation: true, restart_required: true } });
    assert.deepEqual([owed.hint, owed.reported], ['Quill holds the lock.', true]);
    // A commit's row is shown as written, so what the page says of it is said beside its subject.
    const over = updateOverReview({ landed_over_review: [{ sha: 'quillc0de', subject: 'Settings', outcome: 'review FAIL: Quill said no' }],
        commits: [{ sha: 'quillba5e', subject: 'Settings', receipt: { review: { observed: 'FAIL' } } }] });
    assert.deepEqual([over.made[0].value, over.merges[0].value], ['Settings\nOuroboros made it on this computer; review FAIL: Quill said no.', 'Settings\nВлито поверх отказа ревью.']);
    // Two sentences in one notice: each is asked for by itself, never the pair with its commit and task.
    sayUnsavedCheck({ available: true, latest_short_sha: 'quillc0de' }, unsavedRequestWords({ status: 'queued', task_id: 'quill-81c2', key: { base_sha: 'quillba5e', target_sha: 'quillc0de' } }));
    page.read(document.body);
    // The capsule's sentence is read out by a region the overlay leaves alone, so it is said where it is made.
    assert.equal(updatePillDetail({}), 'Есть обновление');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill|cccc|Settings|Твои/i.test(key)), []);
    for (const words of ['Recovery', 'Latest', 'Warning: {code}', 'present since {commit}', 'Branch: {branch} @ {commit}', 'Go back to {version}?', 'Exact target',
        'Connected computers after this change', 'Claudexor {n} is serving now.', 'Rollback successful: {message}. Server is restarting...',
        'Last failure: {error}', 'A description of {range} was requested (task {task}).',
        'Ouroboros made it on this computer; {outcome}']) assert.ok(asked.includes(words), words);
});

test('conflict counts use translated templates while identical commit titles and both ids stay literal', (t) => {
    const page = overlayPage(t, { entries: {
        'Same title and author time only': { text: 'Совпадают только заголовок и время автора' },
        'Files with conflicts: {n}': { text: 'Файлов с конфликтами: {n}' },
        'Local commit matches in official history: {n}': { text: 'Совпадений с официальной историей: {n}' },
        'Additional matches not shown: {n}': { text: 'Ещё совпадений вне списка: {n}' },
    } });
    const html = conflictHistoryHtml({ code_conflict_paths: ['a', 'b'], doc_conflict_paths: ['c'],
        duplicate_local_commits: { scan: 'partial', omitted: 7, matches: [
            { kind: 'subject_time', sha: 'facebeef', subject: 'Settings', official_sha: 'fee1dead' },
            { kind: 'patch', sha: 'abcdabcd', subject: 'Rename Quill project' },
            { kind: 'patch', sha: 'abcdef12', subject: 'Files with conflicts: 3' },
        ] } });
    const history = page.draw(html);
    for (const words of ['Файлов с конфликтами: 3', 'Совпадений с официальной историей: 10', 'Ещё совпадений вне списка: 7']) {
        assert.ok(html.includes(words) && history.textContent.includes(words), words);
    }
    assert.match(history.textContent, /abcdef12\s+Files with conflicts: 3/);
    assert.match(history.textContent, /Совпадают только заголовок и время автора/);
    assert.match(history.textContent, /facebeef\s+Settings/);
    assert.doesNotMatch(history.textContent, /Настройки/);
    assert.deepEqual(page.asked().filter(key => /facebeef|fee1dead|abcdabcd|Quill/.test(key)), []);
    assert.ok(page.asked().includes('Only part of the history could be compared.'));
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
    assert.match(src, /replaceBtn\.disabled = replaceInFlight \|\| recoveryBlocked\(verdict\)/);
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
    const toasts = [...body.matchAll(/showToast\((?:fmt\()?['`]([^'`$]*)/g)].map((match) => match[1]);
    assert.deepEqual(toasts, [
        'Recovery needs a restart that could not be requested. Restart Ouroboros to finish.',
        'Restart requested to finish recovery with the official version.',
        'Recovery outcome unconfirmed. Checking update status.',
        'Recovery failed: {error}',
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
