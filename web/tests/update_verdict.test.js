import assert from 'node:assert/strict';
import test from 'node:test';

import { afterChannelSave, bodyOwner, updatesOffered } from '../modules/update_status.js';
import { initUpdates, updateRowAnswer, updateVerdict } from '../modules/updates.js';
import { forgetSettingRows } from '../modules/settings_controls.js';
import { homeAnswers, searchSettings } from '../modules/settings_home.js';
import { pendingMisses } from '../modules/i18n.js';
import { orderedText, setup } from './dashboard_dom_fixture.js';
import { ENGLISH, RUSSIAN, speak } from './helpers/overlay_page.js';


test('a failed or never-run status read never fabricates "up to date" (R8)', () => {
    // status_error fall-through: managed, no warnings the state machine knows,
    // check_ok null, no checked_at — the old screen said "up to date" here.
    const verdict = updateVerdict({
        managed: true,
        warnings: ['status_error:boom'],
        check_ok: null,
        available: false,
        current_version: '6.113.4',
        current_short_sha: 'baba1acb',
    }, '');
    assert.equal(verdict.state, 'unknown');
    assert.notEqual(verdict.state, 'current');
    // Its code is the record's: in Details, never the sentence.
    assert.deepEqual(verdict.codes, ['status_error:boom']);
    assert.doesNotMatch(verdict.hint, /status_error/);
    assert.equal(verdict.action.id, 'check');
});


test('the Dashboard list says the panel\'s verdict in a row\'s words, a failed check and an unmanaged checkout included', () => {
    const answer = (data) => updateRowAnswer(updateVerdict(data, ''));
    assert.deepEqual(answer({ managed: true, check_ok: false, warnings: ['fetch_failed'] }), { text: 'Could not check', owner: false });
    assert.deepEqual(answer({ managed: false }), { text: 'Managed updates unavailable', owner: false });
    assert.deepEqual(answer({ managed: true, check_ok: true, available: true, safe_to_apply: true, behind: 7, local_changes: 'absent',
        current_version: '7.13.2', latest_version: '7.13.3', checked_at: '2026-11-29T17:00:00Z' }), { text: '7.13.2 → 7.13.3', owner: true });
});

test('a managed deployment is one verdict for its page and its row, before any check too, and keeps only a permitted restart', () => {
    const why = 'Updated by your administrator.';
    const status = (facts) => ({ managed: true, managed_by_deployment: why, ...facts });
    const never = { check_ok: null, warnings: ['official_status_requires_check'] };
    const offer = { check_ok: true, available: true, safe_to_apply: true, behind: 7, local_changes: 'absent',
        current_version: '7.13.2', latest_version: '7.13.3', checked_at: '2026-11-29T17:00:00Z' };
    for (const facts of [never, offer, { check_ok: false, warnings: ['fetch_failed'] }, { managed: false }]) {
        const verdict = updateVerdict(status(facts), '');
        assert.deepEqual([verdict.headline, verdict.hint, verdict.action], ['Managed by your organization', why, null]);
        const row = { text: 'Managed by your organization', owner: false };
        assert.deepEqual(updateRowAnswer(verdict), row, 'the open page\'s answer');
        assert.deepEqual(homeAnswers({ update: status(facts) }).updates, row, 'the answer of the header\'s reading');
    }
    const restart = updateVerdict(status(offer), 'restart_needed');
    assert.deepEqual([restart.headline, restart.action.id, updateRowAnswer(restart).text],
        ['Managed by your organization', 'restart', 'Managed by your organization']);
    assert.deepEqual(updateRowAnswer(updateVerdict({ managed: true, ...never }, '')), { text: 'Not checked', owner: false });
});

test('a Python package names its installer\'s way on its page and its row, and keeps only a permitted restart', () => {
    const how = 'Stop Ouroboros, run uv tool upgrade ouroboros in a terminal, then start it again.';
    const status = (facts) => ({ managed: false, check_ok: null, warnings: [], packaged_installation: how, ...facts });
    const { headline } = bodyOwner(status({}));
    const others = [{ managed: false }, { managed: true, managed_by_deployment: 'org' }].map((facts) => updateVerdict(facts, '').headline);
    assert.ok(headline && !others.includes(headline), 'neither a plain checkout nor an organization\'s install');
    for (const facts of [{}, { check_ok: true, available: true, latest_version: '9.0.0' }]) {
        const verdict = updateVerdict(status(facts), '');
        assert.deepEqual([verdict.headline, verdict.hint, verdict.action, verdict.managed], [headline, how, null, true]);
        const row = { text: headline, owner: false };
        assert.deepEqual(updateRowAnswer(verdict), row);
        assert.deepEqual(homeAnswers({ update: status(facts) }).updates, row);
        assert.equal(updatesOffered(status(facts)), false);
    }
    assert.equal(updateVerdict(status({}), 'restart_needed').action.id, 'restart');
    assert.equal(afterChannelSave(status({})).packaged_installation, how, 'a saved channel does not turn it into a checkout');
    const managed = { managed: true, managed_by_deployment: 'org' };
    assert.deepEqual(bodyOwner({ ...managed, packaged_installation: how }), bodyOwner(managed), 'the administrator decides first');
    assert.equal(bodyOwner({ managed: true }), null);
});

// uv upgrades a package along the reference it was installed from: a channel chosen or named here would promise what nothing does.
for (const packaged of [true, false]) {
    test(`the real page and Settings search: ${packaged ? 'a Python package offers no update channel or Restore, its command is code' : 'a checkout keeps both'}`, async (t) => {
        forgetSettingRows();
        const { mount, ws, window, routes } = setup(t);
        orderedText(t);
        const how = 'To update, stop Ouroboros and upgrade the package. If you used uv, run uv tool upgrade ouroboros in a terminal. Then start Ouroboros again.';
        const reply = (data) => () => ({ ok: true, status: 200, json: async () => structuredClone(data) });
        routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'qa', _meta: { effects: {}, tokens: {}, policy_state: packaged ? { packaged_installation: how } : {} } }));
        routes.set('/api/git/log', reply({ commits: [], tags: [] }));
        routes.set('/api/update/status', reply({ current_version: '7.14.0', available: false, warnings: [], checked_at: '2026-12-06T12:00:00Z', update_tx: { active: false },
            // The update a checkout applied in this data folder earlier.
            update_progress: { operation_id: 'op-1', active: false, result: 'ok', outcome: 'applied', base_sha: 'a'.repeat(40), concluded_by: 'boot' },
            ...(packaged ? { managed: false, update_channel: '', packaged_installation: how } : { managed: true, update_channel: 'qa' }) }));
        initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
        for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve));
        const shown = (node) => (node.hidden ? '' : node.nodeType === 3 ? node.textContent : node.childNodes.map(shown).join(''));
        const page = mount.querySelector('#page-updates');
        const channels = page.querySelector('[data-updates-settings]');
        const offered = shown(channels).trim() ? channels.querySelectorAll('[data-setting-value]').map((choice) => choice.dataset.settingValue) : [];
        assert.deepEqual(offered, packaged ? [] : ['stable', 'qa', 'development']);
        const card = shown(page.querySelector('#updates-status-card'));
        assert.equal(/\bqa\b/i.test(card), !packaged, `the saved channel is named only where updates follow it: ${card}`);
        assert.deepEqual(['release channel', 'start floor'].flatMap((words) => searchSettings(words).map((entry) => entry.row)),
            packaged ? [] : ['OUROBOROS_UPDATE_CHANNEL', 'OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD']);
        assert.equal(page.querySelector('#updates-attempt-restore').hidden, packaged);
        const hint = page.querySelector('#updates-hint'), code = hint.querySelector('code');
        assert.equal(code?.textContent, packaged ? 'uv tool upgrade ouroboros' : undefined);
        ws.emit('update_progress_changed');
        for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve));
        assert.equal(hint.querySelector('code'), code, 'the same words are not written again over a selection');
        if (!packaged) return;
        // The server's own sentence: asked for as the server's, then shown translated with its command as it is typed.
        t.after(() => speak(ENGLISH));
        const inRussian = 'Остановите Ouroboros, выполните uv tool upgrade ouroboros и запустите снова.';
        for (const entries of [{}, { [how]: { text: inRussian } }]) {
            speak({ ...RUSSIAN, entries });
            ws.emit('update_progress_changed');
            for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve));
            assert.equal(hint.textContent, entries[how]?.text ?? how);
            assert.equal(hint.querySelector('code').textContent, 'uv tool upgrade ouroboros');
            if (!entries[how]) assert.deepEqual([pendingMisses('server').includes(how), pendingMisses().includes(how)], [true, false]);
        }
    });
}

test('up to date is claimed only over a real check result, with its age', () => {
    const fresh = updateVerdict({ managed: true, check_ok: true, available: false, current_version: '1', current_short_sha: 'aaaa' }, '');
    assert.equal(fresh.state, 'current');
    const cached = updateVerdict({
        managed: true, check_ok: null, available: false,
        warnings: ['official_status_requires_check'],
        checked_at: new Date(Date.now() - 3 * 3600 * 1000).toISOString(),
        current_version: '1', current_short_sha: 'aaaa',
    }, '');
    assert.equal(cached.state, 'current');
    assert.equal(cached.checkedAgo, 'checked 3 h ago');
    const never = updateVerdict({
        managed: true, check_ok: null, available: false,
        warnings: ['official_status_requires_check'],
    }, '');
    assert.equal(never.state, 'unchecked');
});


test('restarting and restart_required stay distinct states with distinct actions', () => {
    const restarting = updateVerdict({}, 'restarting');
    assert.equal(restarting.state, 'restarting');
    assert.equal(restarting.action.disabled, true);
    assert.match(restarting.hint, /page updates itself/);
    assert.doesNotMatch(restarting.hint, /reload/i);
    const required = updateVerdict({}, 'restart_required');
    assert.equal(required.state, 'restart_required');
    assert.equal(required.action.id, 'restart');
    assert.equal(required.action.disabled, undefined);
    assert.equal(required.action.label, 'Restart now');
});


test('an unsafe update keeps ONE button plus a warning, never a second control', () => {
    const verdict = updateVerdict({
        managed: true, check_ok: true, available: true, safe_to_apply: false,
        ahead: 2, dirty: true, dirty_count: 1, local_changes: 'present', local_changes_base: 'c0ffee0123456789',
        current_version: '1', latest_version: '2',
        current_short_sha: 'aaaa', latest_short_sha: 'bbbb',
    }, '');
    assert.equal(verdict.state, 'available_unsafe');
    assert.equal(verdict.tone, 'warn');
    assert.equal(verdict.action.id, 'update');
    assert.match(verdict.action.label, /Update to 2/);
    const chip = (label) => verdict.chips.find((item) => item.label === label)?.value;
    assert.equal(chip('Commits'), '2 local');
    assert.equal(chip('Local changes'), 'present since c0ffee01');
    assert.equal(chip('Uncommitted'), '1 file(s)');
    assert.match(verdict.hint, /changed since its last shared commit .* applying merges those changes\. Git stashes uncommitted changes/);
});


test('commits ahead with no content of their own are history, not a caution (#1718)', () => {
    const facts = { managed: true, check_ok: true, available: true, behind: 1, ahead: 45, dirty: false,
        current_version: '1', latest_version: '2', current_short_sha: 'aaaa', latest_short_sha: 'bbbb' };
    const merges = updateVerdict({ ...facts, safe_to_apply: true, local_changes: 'absent' }, '');
    assert.equal(merges.state, 'available');
    assert.equal(merges.tone, 'ok');
    assert.equal(merges.hint, '');
    assert.equal(merges.chips.find((chip) => chip.label === 'Commits').value, '1 incoming / 45 local');
    assert.equal(merges.chips.find((chip) => chip.label === 'Local changes').value, 'none');
    const unknown = updateVerdict({ ...facts, safe_to_apply: false, local_changes: 'unknown' }, '');
    assert.equal(unknown.state, 'available_unsafe');
    assert.match(unknown.hint, /^Could not compare this checkout with the official line/);
    assert.equal(unknown.chips.find((chip) => chip.label === 'Local changes').value, 'unknown');
    const dirtyOnly = updateVerdict({ ...facts, ahead: 0, safe_to_apply: false, local_changes: 'absent',
        dirty: true, dirty_count: 3 }, '');
    assert.equal(dirtyOnly.hint, 'Git stashes uncommitted changes. Restoring them after the update may cause conflicts.');
    assert.equal(dirtyOnly.chips.find((chip) => chip.label === 'Commits').value, '1 incoming');
});


test('an active assisted resolution is visible on re-entry and blocks the button', () => {
    const verdict = updateVerdict({
        managed: true, check_ok: true, available: true,
        update_tx: { active: true, phase: 'assisted_resolution', task_id: 'task-7' },
    }, '');
    assert.equal(verdict.state, 'resolving');
    assert.equal(verdict.action, null);
    assert.match(verdict.hint, /task-7/);
});


test('a failed check keeps the button its name and says the last good check in words, its code in Details', () => {
    const verdict = updateVerdict({ managed: true, check_ok: false, warnings: ['fetch_error:down'] }, '');
    assert.equal(verdict.state, 'check_failed');
    assert.equal(verdict.action.label, 'Check for updates', 'never checked: the first check keeps its name');
    assert.deepEqual(verdict.codes, ['fetch_error:down']);
    assert.doesNotMatch(verdict.hint, /fetch_error/);
    const after = updateVerdict({ managed: true, check_ok: false, warnings: ['status_error:Load failed'],
        checked_at: new Date(Date.now() - 54 * 60 * 1000).toISOString() }, '');
    assert.equal(after.action.label, 'Check again', 'after a good check the button is still Check again');
    assert.equal(after.hint, 'The last good check was 54 min ago.');
    assert.equal(after.checkedAgo, '', 'the age is said once, by the hint');
    assert.doesNotMatch(after.hint, /Load failed/);
});

test('the headline names versions, never commits; the commits are the record\'s facts', () => {
    const facts = { managed: true, check_ok: true, current_version: '7.10.0-alpha.0', current_short_sha: 'e686f019' };
    const current = updateVerdict(facts, '');
    assert.equal(current.headline, 'Up to date · 7.10.0-alpha.0');
    assert.equal(current.chips.find((chip) => chip.label === 'Running commit').value, 'e686f019');
    const newer = updateVerdict({ ...facts, available: true, safe_to_apply: true, local_changes: 'absent',
        latest_version: '7.10.0-alpha.1', latest_short_sha: '2cd211aa' }, '');
    assert.equal(newer.headline, 'Update available: 7.10.0-alpha.0 → 7.10.0-alpha.1');
    assert.doesNotMatch(newer.headline, /e686f019|2cd211aa|->/);
    const sameVersion = updateVerdict({ ...facts, available: true, safe_to_apply: true, local_changes: 'absent', behind: 6,
        latest_version: '7.10.0-alpha.0', latest_short_sha: '2cd211aa' }, '');
    assert.equal(sameVersion.headline, 'Update available: 6 new changes');
});


test('unknown backend warning classes surface verbatim instead of vanishing (R7)', () => {
    const verdict = updateVerdict({
        managed: true, check_ok: true, available: false,
        warnings: ['target_ref_error:no shared stable release'],
    }, '');
    assert.deepEqual(verdict.warnings, ['target_ref_error:no shared stable release']);
});


test('non-assisted and corrupt update transactions are named honestly, never "under review"', () => {
    const rollback = updateVerdict({ managed: true, update_tx: { active: true, phase: 'rolling_back' } }, '');
    assert.equal(rollback.state, 'resolving');
    assert.match(rollback.headline, /transaction is still active/);
    assert.match(rollback.hint, /Phase: rolling_back/);
    const corrupt = updateVerdict({ managed: true, update_tx: { active: true, phase: 'corrupt' } }, '');
    assert.equal(corrupt.tone, 'error');
    assert.match(corrupt.headline, /corrupt/);
    const assisted = updateVerdict({ managed: true, update_tx: { active: true, phase: 'assisted_resolution', task_id: 't1' } }, '');
    assert.match(assisted.headline, /resolved under review/);
});

test('a corrupt marker names out-of-process boot recovery without offering the refused restart', () => {
    const corrupt = updateVerdict({ managed: true, update_tx: { active: true, phase: 'corrupt' } }, '');
    assert.equal(corrupt.action?.id, 'check');
    assert.equal(corrupt.action?.label, 'Check again');
    assert.match(corrupt.hint, /Quit and reopen Ouroboros/);
    assert.match(corrupt.hint, /in-app restart is deferred/i);
    assert.match(corrupt.hint, /If this state remains after reopening/);
    assert.match(corrupt.hint, /ouroboros-update-tx\.json/);
    assert.doesNotMatch(corrupt.hint, /restart will not clear/i);
    assert.doesNotMatch(corrupt.hint, /Replace with Official/);
});

test('a landed-but-unrestarted transaction keeps the Restart continuation across reloads', () => {
    const landed = updateVerdict({ managed: true, update_tx: { active: true, phase: 'pending_boot_smoke',
        pre_restart_smoke: 'passed' } }, '');
    assert.match(landed.headline, /waiting for a restart/);
    assert.equal(landed.action?.id, 'restart');
});

test('a recovery the in-app Restart defers points at quitting and reopening, never at Restart', () => {
    // server_restart._safe_restart_serialized restarts only pending_boot_smoke and applying_replace.
    for (const txPhase of ['gate_blocked', 'marker_cleanup_retry']) {
        for (const phase of ['', 'restart_needed', 'restart_required']) {
            const view = updateVerdict({ managed: true, update_tx: { active: true, phase: txPhase } }, phase);
            assert.equal(view.tone, 'error');
            assert.doesNotMatch(view.headline, /update landed/i);
            assert.deepEqual(view.action, { id: 'check', label: 'Check again' });
            assert.match(view.hint, /Quit and reopen the desktop app, or restart the server process/);
            assert.match(view.hint, /in-app Restart is deferred/);
        }
    }
});

test('restart_needed is honest: no "update landed" claim, restart continuation kept', () => {
    const v = updateVerdict({ managed: true }, 'restart_needed');
    assert.doesNotMatch(v.headline, /update landed/i);
    assert.match(v.headline, /needs a restart/);
    assert.equal(v.action?.id, 'restart');
});

test('restart verdicts are true for an applied update and for a deferred store-less replace alike', () => {
    // A store-less replace moves its checkout only at the restart exit, so no restart verdict may
    // claim the version already landed; each keeps the Restart continuation.
    const phase = updateVerdict({ managed: true }, 'restart_required');
    // The deferred Replace's own carrier: its check waits for the next start (`pending`), its apply answered
    // restart_required; the answer, not the phase, is what offers the restart.
    const progress = updateVerdict({ managed: true, update_tx: { active: true, phase: 'pending_boot_smoke',
        pre_restart_smoke: 'pending', attempt_id: 'tx-1' }, update_progress: {
        operation_id: 'op-1', active: false, result: 'restart_required', error: '', tx_attempt_id: 'tx-1' } }, '');
    const pending = updateVerdict({ managed: true, update_tx: { active: true, phase: 'pending_boot_smoke',
        pre_restart_smoke: 'passed' } }, '');
    assert.equal(phase.headline, 'The update needs a restart that could not be requested automatically.');
    assert.equal(progress.headline, phase.headline);
    assert.equal(pending.headline, 'An update is waiting for a restart to finish.');
    for (const view of [phase, progress, pending]) {
        assert.doesNotMatch(view.headline, /landed|restored/i);
        assert.equal(view.action?.id, 'restart');
    }
});


test('a checkout only ahead of the official tip shows its own commits beside "up to date" (audit 05.11, item 6)', () => {
    // The passive read now carries ahead/local_changes when the cached tip validates, incoming or not.
    const verdict = updateVerdict({ managed: true, check_ok: true, available: false, behind: 0, ahead: 2,
        local_changes: 'present', local_changes_base: 'c0ffee0123456789', current_version: '1',
        current_short_sha: 'aaaa' }, '');
    assert.equal(verdict.state, 'current');
    assert.equal(verdict.chips.find((chip) => chip.label === 'Commits').value, '2 local');
    assert.equal(verdict.chips.find((chip) => chip.label === 'Local changes').value, 'present since c0ffee01');
});
