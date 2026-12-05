import assert from 'node:assert/strict';
import test from 'node:test';
import { mountUpdatePrograms, programRowsFromSnapshot, programVersionView } from '../modules/update_programs.js';
import { initUpdates } from '../modules/updates.js';
import { setup as setupDashboardDom } from './dashboard_dom_fixture.js';
import { installDomDouble } from './dom_double.js';
import { applyPayload, pendingMisses } from '../modules/i18n.js';

const settle = async () => {
    for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setImmediate(resolve));
};

test('passive snapshot renders installed → latest, honest statuses, provenance, and preserves unchanged rows', () => {
    const env = installDomDouble();
    env.doc.parseHtml = true;
    const calls = [];
    const opened = [];
    const api = {
        harnessMaintenanceInventory: async (args) => { calls.push(['inventory', args]); return { harnesses: [] }; },
    };
    const host = env.el('div');
    env.doc.body.append(host);
    const programs = mountUpdatePrograms({ host, api, openSettings: (path) => opened.push(path) });
    try {
        const status = {
            available: false,
            program_updates: {
                machine: 'Test workstation',
                remote_machines: [{ name: 'test-server', label: 'Test server' }],
                observed: true,
                complete: true,
                programs: [
                    {
                        harness: 'claude', installed: true, version: '2.1.319',
                        update_available: 'yes', newest_status: 'available', newest_version: '2.1.321',
                        observed_at: '2026-12-04T08:00:00Z', newest_observed_at: '2026-12-04T07:55:00Z',
                    },
                    {
                        harness: 'agy', installed: true, version: '1.5.0',
                        update_available: 'no', newest_status: 'available', newest_version: '1.5.0',
                        observed_at: '2026-12-04T08:00:00Z', newest_observed_at: '2026-12-04T07:55:00Z',
                    },
                    {
                        harness: 'codex', installed: true, version: '0.50.0',
                        update_available: 'cannot_tell', newest_status: 'available', newest_version: '0.51.0',
                        observed_at: '2026-12-04T08:00:00Z', newest_observed_at: '2026-12-04T07:55:00Z',
                    },
                    {
                        harness: 'cursor', installed: false, version: '',
                        update_available: 'yes', newest_status: 'available', newest_version: '1.0.0',
                        observed_at: '2026-12-04T08:00:00Z', newest_observed_at: '',
                    },
                ],
            },
        };
        programs.update(status);
        assert.deepEqual(calls, [], 'passive render starts no engine and makes no network request');
        assert.match(host.querySelector('[data-programs-lead]').textContent, /Test workstation/);
        assert.match(host.querySelector('[data-programs-remote]').textContent, /Test server/);
        assert.equal(host.querySelector('[data-programs-remote]').hidden, false);

        const rows = host.querySelectorAll('[data-update-program]');
        assert.deepEqual(rows.map((r) => r.dataset.updateProgram), ['claude', 'agy', 'codex'],
            'installed programs appear with updates-available first; absent programs omitted');

        const [claude, agy, codex] = rows;
        assert.match(claude.textContent, /Claude Code/);
        assert.doesNotMatch(claude.textContent, /Test workstation/, 'the authoritative machine name belongs once to the card');
        assert.match(claude.textContent, /2\.1\.319 → 2\.1\.321/);
        assert.match(claude.textContent, /Update available/);

        assert.match(agy.textContent, /Antigravity/);
        assert.match(agy.textContent, /1\.5\.0/);
        assert.match(agy.textContent, /Up to date/);

        // Engine verdict cannot_tell must never be promoted via browser semver comparison.
        assert.match(codex.textContent, /Codex/);
        assert.match(codex.textContent, /0\.50\.0/);
        assert.match(codex.textContent, /order unknown/);

        // Re-rendering identical snapshot keeps unchanged row nodes in place.
        programs.update(structuredClone(status));
        const rowsAfter = host.querySelectorAll('[data-update-program]');
        assert.equal(rowsAfter[0], claude, 'unchanged claude row is not re-created');
        assert.equal(rowsAfter[1], agy, 'unchanged agy row is not re-created');
        assert.equal(rowsAfter[2], codex, 'unchanged codex row is not re-created');

        // Manage doors route to existing Settings › Accounts maintenance pages without duplicating maintenance here.
        host.querySelector('[data-programs-manage]').click();
        claude.querySelector('[data-program-manage="claude"]').click();
        assert.deepEqual(opened, ['accounts', 'accounts/claude']);
    } finally {
        programs.dispose();
        env.restore();
    }
});

test('explicit Check programs runs read-only fresh+checkLatest, re-reads canonical status, and reports errors honestly', async () => {
    const env = installDomDouble();
    env.doc.parseHtml = true;
    const calls = [];
    let failCheck = false;
    let statusRefreshes = 0;
    const api = {
        harnessMaintenanceInventory: async (args) => {
            calls.push(['inventory', args]);
            if (failCheck) throw new Error('Local engine unavailable: /synthetic/private/tool');
            return { observedAt: '2026-12-04T08:15:00Z', harnesses: [] };
        },
        startHarnessMaintenance: async () => { throw new Error('must never mutate from Dashboard Updates'); },
        cancelHarnessMaintenance: async () => { throw new Error('must never mutate from Dashboard Updates'); },
    };
    const host = env.el('div');
    env.doc.body.append(host);
    let programs;
    programs = mountUpdatePrograms({
        host, api,
        onCheckComplete: async () => {
            statusRefreshes += 1;
            programs.update({
                program_updates: {
                    machine: 'Test workstation',
                    observed: true,
                    complete: true,
                    programs: [
                        {
                            harness: 'claude', installed: true, version: '2.1.319',
                            update_available: 'cannot_tell', newest_status: 'unavailable', newest_version: '',
                            observed_at: '2026-12-04T08:15:00Z', newest_observed_at: '',
                        },
                    ],
                },
            });
        },
    });
    try {
        // Explicit Check programs queries engine read-only and re-reads canonical status.
        host.querySelector('[data-programs-check]').click();
        await settle();
        assert.deepEqual(calls, [['inventory', { fresh: true, checkLatest: true }]]);
        assert.equal(statusRefreshes, 1);
        const claudeRow = host.querySelector('[data-update-program="claude"]');
        assert.match(claudeRow.textContent, /Latest unavailable/);
        assert.doesNotMatch(claudeRow.textContent, /Up to date/);

        // A failed check reports the error clearly and never labels unavailable as Up to date.
        failCheck = true;
        host.querySelector('[data-programs-check]').click();
        await settle();
        const note = host.querySelector('[data-programs-note]');
        assert.equal(note.hidden, false);
        assert.equal(note.dataset.tone, 'error');
        assert.match(note.textContent, /Could not check agent programs/);
        assert.doesNotMatch(host.textContent, /\/synthetic\/private/, 'raw diagnostics cannot become translation input');
        assert.doesNotMatch(note.textContent, /Up to date/);
        assert.equal(statusRefreshes, 1, 'failed check does not pretend status refreshed');
    } finally {
        programs.dispose();
        env.restore();
    }
});

test('partial and last-known rows stay qualified; machine names are values, not translation keys', () => {
    const env = installDomDouble(); env.doc.parseHtml = true;
    const host = env.el('div');
    env.doc.documentElement = env.el('html');
    applyPayload({ language: 'fr', english: false, revision: 1, entries: {} });
    const panel = mountUpdatePrograms({ host });
    try {
        panel.update({ program_updates: { machine: 'private-local', remote_machines: [{ label: 'private-vps' }],
            complete: false, programs: [{ harness: 'claude', installed: true, version: '2.1.1', update_available: 'no' }] } });
        assert.equal(host.querySelector('[data-programs-coverage]').hidden, false);
        assert.equal(host.querySelector('[data-programs-lead]').dataset.i18nFmt, 'Saved observations for {machine}');
        assert.equal(host.querySelector('[data-programs-remote]').dataset.i18nFmt, 'Remote versions not checked here: {names}.');
        assert.ok(!pendingMisses().some((key) => key.includes('private-')));
        panel.update(null, { failed: true });
        assert.match(host.querySelector('[data-update-program]').textContent, /2\.1\.1/);
        assert.match(host.querySelector('[data-programs-note]').textContent, /last available information/);
    } finally { panel.dispose(); env.restore(); applyPayload({ language: '', english: true, revision: 0, entries: {} }); }
});

test('a successful but unpersisted program check is not reported as current', async () => {
    const env = installDomDouble(); env.doc.parseHtml = true;
    const host = env.el('div');
    const held = { complete: true, complete_observed_at: '2026-12-04T08:00:00Z', programs: [
        { harness: 'codex', installed: true, version: '1', update_available: 'no', observed_at: '2026-12-04T08:00:00Z' },
    ] };
    const panel = mountUpdatePrograms({ host, api: { harnessMaintenanceInventory: async () => ({
        observedAt: '2026-12-04T08:02:00Z', harnesses: [{ harness: 'codex', updateAvailable: 'yes' }],
    }) }, onCheckComplete: async () => panel.update({ program_updates: held }) });
    try {
        panel.update({ program_updates: held });
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.match(host.querySelector('[data-programs-note]').textContent, /not caught up/);
    } finally { panel.dispose(); env.restore(); }
});

test('programVersionView handles all engine verdicts honestly without guessing versions', () => {
    assert.deepEqual(programVersionView({ installed: true, version: '2.1.319', update_available: 'yes', newest_status: 'available', newest_version: '2.1.321' }),
        { versions: '2.1.319 → 2.1.321', stateText: 'Update available', stateTone: 'ok' });
    assert.deepEqual(programVersionView({ installed: true, version: '2.1.319', update_available: 'yes', newest_status: 'not_read', newest_version: '' }),
        { versions: '2.1.319', stateText: 'Update available', stateTone: 'ok' });
    assert.deepEqual(programVersionView({ installed: true, version: '1.0.0', update_available: 'no', newest_status: 'available', newest_version: '1.0.0' }),
        { versions: '1.0.0', stateText: 'Up to date', stateTone: 'muted' });
    assert.deepEqual(programVersionView({ installed: true, version: '1.0.0', update_available: 'cannot_tell', newest_status: 'unavailable', newest_version: '' }),
        { versions: '1.0.0', stateText: 'Latest unavailable', stateTone: 'muted' });
    assert.deepEqual(programVersionView({ installed: true, version: '1.0.0', update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '' }),
        { versions: '1.0.0', stateText: 'Latest not checked', stateTone: 'muted' });
    assert.deepEqual(programRowsFromSnapshot(null), []);
});

test('JS readback verifies release freshness and clears catch-up warning on matching event', async () => {
    const env = installDomDouble(); env.doc.parseHtml = true;
    const host = env.el('div');
    env.doc.body.append(host);
    const t0 = '2026-12-05T10:00:00Z';
    const t1 = '2026-12-05T10:01:00Z';
    const t2 = '2026-12-05T10:02:00Z';
    const t3 = '2026-12-05T10:03:00Z';
    let nextAnswer = null;
    let statusSnapshot = null;
    const panel = mountUpdatePrograms({
        host,
        api: { harnessMaintenanceInventory: async () => nextAnswer },
        onCheckComplete: async () => panel.update({ program_updates: statusSnapshot }),
    });
    const note = () => host.querySelector('[data-programs-note]');
    try {
        // 10:02 passive read retaining 10:00 "no" must NOT satisfy a 10:01 explicit "yes" check.
        nextAnswer = {
            observedAt: t1,
            harnesses: [{
                harness: 'codex', observedAt: t1,
                selection: { path: '/vendor/codex', version: '1.0' },
                updateAvailable: 'yes',
                newest: { status: 'available', version: '1.1', observedAt: t1 },
            }],
        };
        statusSnapshot = {
            complete: true, complete_observed_at: t2,
            programs: [{
                harness: 'codex', installed: true, version: '1.0',
                update_available: 'no', newest_status: 'available', newest_version: '1.0',
                observed_at: t2, newest_observed_at: t0,
            }],
        };
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, false);
        assert.equal(note().dataset.tone, 'warn');
        assert.match(note().textContent, /not caught up/);

        // Another passive read still holding 10:00 release evidence must keep the catch-up warning.
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t3,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'no', newest_status: 'available', newest_version: '1.0',
                    observed_at: t3, newest_observed_at: t0,
                }],
            },
        });
        assert.equal(note().hidden, false, 'stale passive event must not clear catch-up warning');

        // A new matching event (same 10:01 release evidence) clears the catch-up warning automatically.
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t3,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'yes', newest_status: 'available', newest_version: '1.1',
                    observed_at: t3, newest_observed_at: t1,
                }],
            },
        });
        assert.equal(note().hidden, true, 'matching event clears catch-up warning');

        // Explicit not_read at 10:01 is not satisfied by 10:02 passive still carrying 10:00 available
        // or a never-read passive row (empty release_observed_at), and clears once explicit not_read lands.
        nextAnswer = {
            observedAt: t1,
            harnesses: [{
                harness: 'codex', observedAt: t1,
                selection: { path: '/vendor/codex', version: '1.0' },
                updateAvailable: 'cannot_tell',
                newest: { status: 'not_read' },
            }],
        };
        statusSnapshot = {
            complete: true, complete_observed_at: t2,
            programs: [{
                harness: 'codex', installed: true, version: '1.0',
                update_available: 'yes', newest_status: 'available', newest_version: '1.1',
                observed_at: t2, newest_observed_at: t0, release_observed_at: t0,
            }],
        };
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, false, 'stale 10:00 release does not satisfy 10:01 explicit not_read');
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t2,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '',
                    observed_at: t2, newest_observed_at: '', release_observed_at: '',
                }],
            },
        });
        assert.equal(note().hidden, false, 'never-read passive row does not satisfy 10:01 explicit not_read');
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t2,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '',
                    observed_at: t2, newest_observed_at: '', release_observed_at: t1,
                }],
            },
        });
        assert.equal(note().hidden, true, 'persisted explicit not_read with release_observed_at clears catch-up warning');

        // 10:01 explicit yes vs superseding 10:02 explicit not_read + 10:03 passive MUST be caught up.
        nextAnswer = {
            observedAt: t1,
            harnesses: [{
                harness: 'codex', observedAt: t1,
                selection: { path: '/vendor/codex', version: '1.0' },
                updateAvailable: 'yes',
                newest: { status: 'available', version: '1.1', observedAt: t1 },
            }],
        };
        statusSnapshot = {
            complete: true, complete_observed_at: t3,
            programs: [{
                harness: 'codex', installed: true, version: '1.0',
                update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '',
                observed_at: t3, newest_observed_at: '', release_observed_at: t2,
            }],
        };
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, true, 'superseding 10:02 explicit not_read + 10:03 passive catches up 10:01 explicit yes');

        // 10:02 explicit not_read vs older 10:01 explicit not_read + 10:03 passive MUST NOT be caught up.
        nextAnswer = {
            observedAt: t2,
            harnesses: [{
                harness: 'codex', observedAt: t2,
                selection: { path: '/vendor/codex', version: '1.0' },
                updateAvailable: 'cannot_tell',
                newest: { status: 'not_read' },
            }],
        };
        statusSnapshot = {
            complete: true, complete_observed_at: t3,
            programs: [{
                harness: 'codex', installed: true, version: '1.0',
                update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '',
                observed_at: t3, newest_observed_at: '', release_observed_at: t1,
            }],
        };
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, false, 'older 10:01 explicit not_read + 10:03 passive must not satisfy 10:02 explicit not_read');
        assert.equal(note().dataset.tone, 'warn');

        // Same-version path replacement clears stored release clock without exposing paths -> conservative catch-up stays
        // until a fresh release check on the replacement lands.
        nextAnswer = {
            observedAt: t1,
            harnesses: [{
                harness: 'codex', observedAt: t1,
                selection: { path: '/vendor/a/codex', version: '1.0' },
                updateAvailable: 'yes',
                newest: { status: 'available', version: '1.1', observedAt: t1 },
            }],
        };
        statusSnapshot = {
            complete: true, complete_observed_at: t2,
            programs: [{
                harness: 'codex', installed: true, version: '1.0',
                update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '',
                observed_at: t2, newest_observed_at: '', release_observed_at: '',
            }],
        };
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, false, 'same-version path replacement keeps conservative catch-up warning without exposing path');
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t3,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'no', newest_status: 'available', newest_version: '1.0',
                    observed_at: t3, newest_observed_at: t3, release_observed_at: t3,
                }],
            },
        });
        assert.equal(note().hidden, true, 'fresh check on replacement clears conservative warning');

        // Explicit unavailable at 10:01 requires unavailable@10:01 (or newer install change / removal).
        nextAnswer = {
            observedAt: t1,
            harnesses: [{
                harness: 'codex', observedAt: t1,
                selection: { path: '/vendor/codex', version: '1.0' },
                updateAvailable: 'cannot_tell',
                newest: { status: 'unavailable', observedAt: t1 },
            }],
        };
        statusSnapshot = {
            complete: true, complete_observed_at: t2,
            programs: [{
                harness: 'codex', installed: true, version: '1.0',
                update_available: 'yes', newest_status: 'available', newest_version: '1.1',
                observed_at: t2, newest_observed_at: t0, release_observed_at: t0,
            }],
        };
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, false);
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t2,
                programs: [{
                    harness: 'codex', installed: true, version: '1.1',
                    update_available: 'cannot_tell', newest_status: 'not_read', newest_version: '',
                    observed_at: t2, newest_observed_at: '', release_observed_at: '',
                }],
            },
        });
        assert.equal(note().hidden, true, 'newer install change supersedes earlier check and clears catch-up');
    } finally {
        panel.dispose();
        env.restore();
    }
});

test('Manage focus is restored after rows are reordered in DOM', () => {
    const env = installDomDouble(); env.doc.parseHtml = true;
    const host = env.el('div');
    env.doc.body.append(host);
    const panel = mountUpdatePrograms({ host, openSettings: () => {} });
    const listEl = host.querySelector('[data-programs-list]');
    // Emulate real browsers blurring activeElement when insertBefore moves a node containing focus.
    const rawInsertBefore = listEl.insertBefore.bind(listEl);
    listEl.insertBefore = (node, before) => {
        if (node.parent && node.contains(env.doc.activeElement)) env.doc.activeElement = env.doc.body;
        return rawInsertBefore(node, before);
    };
    try {
        const makeRow = (harness, verdict) => ({
            harness, installed: true, version: '1.0',
            update_available: verdict, newest_status: 'available',
            newest_version: verdict === 'yes' ? '2.0' : '1.0',
            observed_at: '2026-12-05T10:00:00Z', newest_observed_at: '2026-12-05T10:00:00Z',
        });
        panel.update({ program_updates: { complete: true, programs: [makeRow('agy', 'no'), makeRow('claude', 'no')] } });
        const claudeBtn = host.querySelector('[data-program-manage="claude"]');
        claudeBtn.focus();
        assert.equal(env.doc.activeElement, claudeBtn);

        // Focused row changes AND reorders from index 1 to index 0.
        panel.update({ program_updates: { complete: true, programs: [makeRow('agy', 'no'), makeRow('claude', 'yes')] } });
        assert.deepEqual(host.querySelectorAll('[data-update-program]').map((n) => n.dataset.updateProgram), ['claude', 'agy']);
        assert.equal(env.doc.activeElement, host.querySelector('[data-program-manage="claude"]'),
            'focus stays on claude Manage after content update + DOM reorder');

        // Unchanged focused row moves via insertBefore when a preceding row drops below it.
        panel.update({
            program_updates: {
                complete: true,
                programs: [makeRow('agy', 'yes'), makeRow('claude', 'yes'), makeRow('codex', 'no')],
            },
        });
        const claudeBtn2 = host.querySelector('[data-program-manage="claude"]');
        claudeBtn2.focus();
        assert.equal(env.doc.activeElement, claudeBtn2);
        panel.update({
            program_updates: {
                complete: true,
                programs: [makeRow('agy', 'no'), makeRow('claude', 'yes'), makeRow('codex', 'no')],
            },
        });
        assert.deepEqual(host.querySelectorAll('[data-update-program]').map((n) => n.dataset.updateProgram), ['claude', 'agy', 'codex']);
        assert.equal(env.doc.activeElement, host.querySelector('[data-program-manage="claude"]'),
            'focus stays on unchanged claude Manage after DOM reorder');
    } finally {
        panel.dispose();
        env.restore();
    }
});

test('app status_error with valid program_updates shows CLI card; only real failed program reads preserve snapshot', async (t) => {
    const { mount, window, ws, routes } = setupDashboardDom(t);
    const reply = (data) => ({ ok: true, json: async () => data });
    const prog = (version, verdict, newest) => ({
        machine: 'Test workstation',
        remote_machines: [],
        observed: true,
        complete: true,
        complete_observed_at: '2026-12-05T10:00:00Z',
        programs: [{
            harness: 'claude', installed: true, version,
            update_available: verdict, newest_status: 'available', newest_version: newest,
            observed_at: '2026-12-05T10:00:00Z', newest_observed_at: '2026-12-05T10:00:00Z',
        }],
    });
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/git/commits', reply({ commits: [] }));
    routes.set('/api/update/status', reply({
        managed: true, available: false,
        warnings: ['status_error:git status failed'],
        program_updates: prog('2.1.319', 'yes', '2.1.321'),
    }));

    initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();

    const row = () => mount.querySelectorAll('.updates-program-row').find((node) => node.dataset.updateProgram === 'claude');
    const note = () => mount.querySelector('[data-programs-note]');
    assert.ok(row(), 'CLI card renders valid program_updates despite app status_error');
    assert.match(row().textContent, /2\.1\.319 → 2\.1\.321/);
    assert.equal(note().hidden, true, 'valid program_updates must not show a program-read failure');
    assert.equal(mount.querySelector('#btn-update-replace').disabled, true, 'app Replace stays fail-closed on app status_error');

    // A real failed status read (network/HTTP error with no program_updates) preserves the last snapshot.
    routes.set('/api/update/status', () => Promise.reject(new Error('offline')));
    ws.emit('update_progress_changed');
    await settle();
    assert.match(row().textContent, /2\.1\.319 → 2\.1\.321/, 'real failed read preserves last snapshot');
    assert.equal(note().hidden, false);
    assert.equal(note().dataset.tone, 'error');
    assert.match(note().textContent, /last available information/);

    // A later response with app status_error + fresh valid program_updates refreshes the card and clears the error.
    routes.set('/api/update/status', reply({
        managed: true, available: false,
        warnings: ['status_error:git status failed'],
        program_updates: prog('2.1.321', 'no', '2.1.321'),
    }));
    ws.emit('update_progress_changed');
    await settle();
    assert.match(row().textContent, /2\.1\.321/);
    assert.match(row().textContent, /Up to date/);
    assert.equal(note().hidden, true, 'fresh valid program_updates clears the error even with app status_error');

    // Absent program_updates in a 200 payload preserves last snapshot (consistent with rail); an authoritative empty list clears it.
    routes.set('/api/update/status', reply({ managed: true, available: false }));
    ws.emit('update_progress_changed');
    await settle();
    assert.match(row().textContent, /2\.1\.321/, 'absent program_updates preserves last known rows');
    assert.equal(note().hidden, false);
    assert.equal(note().dataset.tone, 'error');

    routes.set('/api/update/status', reply({
        managed: true, available: false,
        program_updates: { machine: 'Test workstation', remote_machines: [], observed: true, complete: true, complete_observed_at: '2026-12-05T10:05:00Z', programs: [] },
    }));
    ws.emit('update_progress_changed');
    await settle();
    assert.equal(row(), undefined, 'good new empty programs list is authoritative and clears prior rows');
    assert.equal(note().hidden, true);
});

test('pending check survives status transport failure, warns on stale event, and clears on matching event', async () => {
    const env = installDomDouble(); env.doc.parseHtml = true;
    const host = env.el('div');
    env.doc.body.append(host);
    const t0 = '2026-12-05T10:00:00Z';
    const t1 = '2026-12-05T10:01:00Z';
    const t2 = '2026-12-05T10:02:00Z';
    const initial = {
        complete: true, complete_observed_at: t0,
        programs: [{
            harness: 'codex', installed: true, version: '1.0',
            update_available: 'no', newest_status: 'available', newest_version: '1.0',
            observed_at: t0, newest_observed_at: t0, release_observed_at: t0,
        }],
    };
    const panel = mountUpdatePrograms({
        host,
        api: {
            harnessMaintenanceInventory: async () => ({
                observedAt: t1,
                harnesses: [{
                    harness: 'codex', observedAt: t1,
                    selection: { path: '/vendor/codex', version: '1.0' },
                    updateAvailable: 'yes',
                    newest: { status: 'available', version: '1.1', observedAt: t1 },
                }],
            }),
        },
        // Status read fails in transport immediately after the engine check succeeds.
        onCheckComplete: async () => panel.update({ warnings: ['status_error:offline'] }, { failed: true }),
    });
    const note = () => host.querySelector('[data-programs-note]');
    try {
        panel.update({ program_updates: initial });
        host.querySelector('[data-programs-check]').click(); await settle();
        assert.equal(note().hidden, false);
        assert.equal(note().dataset.tone, 'error');
        assert.match(note().textContent, /last available information/);

        // Transport recovers with a stale 10:02 passive snapshot holding 10:00 release evidence -> catch-up warning surfaces.
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t2,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'no', newest_status: 'available', newest_version: '1.0',
                    observed_at: t2, newest_observed_at: t0, release_observed_at: t0,
                }],
            },
        });
        assert.equal(note().hidden, false, 'stale event after transport failure must show catch-up warning');
        assert.equal(note().dataset.tone, 'warn');
        assert.match(note().textContent, /not caught up/);

        // Matching event arrives -> catch-up warning clears.
        panel.update({
            program_updates: {
                complete: true, complete_observed_at: t2,
                programs: [{
                    harness: 'codex', installed: true, version: '1.0',
                    update_available: 'yes', newest_status: 'available', newest_version: '1.1',
                    observed_at: t2, newest_observed_at: t1, release_observed_at: t1,
                }],
            },
        });
        assert.equal(note().hidden, true, 'matching event clears pending catch-up warning');
    } finally {
        panel.dispose();
        env.restore();
    }
});
