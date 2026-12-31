import assert from 'node:assert/strict';
import test from 'node:test';
import { accountCatalogRefreshKey } from '../modules/settings_catalog.js';

function statusView({ profileId = 'work', verification = 'passed', verifiedAt = '' } = {}) {
    return {
        reads: { accounts: 'ok' },
        snapshot: {
            profiles: {
                profiles: [{
                    profile: { harness_id: 'codex', profile_id: profileId, enabled: true },
                    identity: { email: `${profileId}@example.test` },
                    status: { verification, last_verified_at: verifiedAt },
                }],
                harnessAccounts: [],
            },
        },
    };
}

test('catalog refresh key waits for a confirmed Accounts read', () => {
    assert.equal(accountCatalogRefreshKey({ reads: { accounts: 'unread' }, snapshot: {} }), null);
    assert.equal(accountCatalogRefreshKey({ reads: { accounts: 'failed' }, snapshot: {} }), null);
    assert.notEqual(accountCatalogRefreshKey(statusView()), null);
    const recovering = statusView();
    recovering.snapshot.daemon = { state: 'running', servingMode: 'recovery_only' };
    assert.equal(accountCatalogRefreshKey(recovering), null, 'accounts read before a restart do not ask an engine still recovering');
});

test('account login/status changes produce a new catalog refresh key', () => {
    const settled = accountCatalogRefreshKey(statusView());
    assert.equal(accountCatalogRefreshKey(statusView()), settled, 'an unchanged poll is quiet');
    assert.notEqual(accountCatalogRefreshKey(statusView({ verification: 'not_run' })), settled,
        'a reconnect/status transition is observable');
    assert.notEqual(accountCatalogRefreshKey(statusView({ profileId: 'personal' })), settled,
        'a newly settled account is observable');
    assert.notEqual(accountCatalogRefreshKey(statusView({ verifiedAt: '2026-12-01T10:00:00Z' })), settled,
        'a new verification under the same name is observable');
});

test('a new pool recipient invalidates Auto independently of the same role pinned to one profile', () => {
    const view = statusView();
    const pool = { harness_id: 'codex', next_up: { kind: 'profile', profileId: 'work' } };
    view.snapshot.profiles.accountPools = [pool];
    const key = profile => accountCatalogRefreshKey(view, { harness: 'codex', profile });
    const pinned = key('work'), auto = key('');
    pool.next_up.profileId = 'another-profile';
    assert.equal(key('work'), pinned);
    assert.notEqual(key(''), auto);
});

test('an empty confirmed catalog still asks for an account on a clean install', async () => {
    const { routeChoiceGroups } = await import('../modules/route_editor_primitives.js');
    const empty = routeChoiceGroups({ catalogKnown: true, accountsKnown: true, hasConfiguredAccounts: false });
    assert.equal(empty[0].options[0].label, 'No model sources listed: connect one in Accounts');
    const stale = routeChoiceGroups({ catalogKnown: true, accountsKnown: true, hasConfiguredAccounts: true });
    assert.equal(stale[0].options[0].label, 'No model sources listed: press Read again in Models');
});
