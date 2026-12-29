// OB1851: the card reader and claudexor_observations.quota_availability judge
// one shared matrix (tests/fixtures/quota_subject_matrix, engine-computed rows).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { routeQuotaFact, sessionRouteVerdict } from '../modules/subagent_status_primitives.js';

const MATRIX = JSON.parse(readFileSync(new URL('../../tests/fixtures/quota_subject_matrix/matrix.json', import.meta.url)));
const CASES = Object.fromEntries(MATRIX.cases.map((item) => [item.name, item]));

// The passive status read carries the quota envelope under these names (docs/PASSIVE_QUOTA_READ.md).
const snapshotOf = (envelope) => ({ quota: envelope.snapshots, quota_absences: envelope.absences,
    ...(envelope.availability_scope ? { availability_scope: envelope.availability_scope } : {}) });

for (const item of MATRIX.cases) {
    test(`shared matrix: ${item.name}`, () => {
        const fact = routeQuotaFact(snapshotOf(item.envelope), item.harness, item.model, item.profile,
            Date.parse(item.now), item.request_kind);
        assert.equal(fact.state, item.expect.state);
        if ('resets_at' in item.expect) assert.equal(fact.resets_at, item.expect.resets_at);
        assert.equal(fact.known, fact.state !== 'unknown');
        assert.equal(fact.exhausted, ['exhausted', 'cooldown'].includes(fact.state));
    });
}

const account = (id) => ({ profile: { harness_id: 'codex', profile_id: id, enabled: true }, status: { verification: 'passed' } });

function cardState(item, profiles = ['a', 'b']) {
    return {
        catalogKnown: true, accountsKnown: true, quotaKnown: true,
        snapshot: {
            ...snapshotOf(item.envelope),
            harnesses: [{ id: 'codex', status: 'ok', enabled: true, models: [{ id: item.model }] }],
            profiles: { harnessAccounts: [], profiles: profiles.map(account),
                accountPools: [{ harness_id: 'codex', next_up: { kind: 'profile', profile_id: profiles[0] } }] },
        },
    };
}

const card = (item, pin = item.profile) => sessionRouteVerdict({ route: { kind: 'agent_session',
    target_id: `codex=${item.model}`, credential_profile_id: pin } }, cardState(item), Date.parse(item.now));

test('Agents card words follow the subject verdict, Auto and pinned', () => {
    assert.equal(card(CASES.split_primary20_secondary100).label, 'Limit reached');
    assert.equal(card(CASES.split_primary20_secondary100).text, 'codex · all known accounts reached a limit · next reset in 3d');
    assert.equal(card(CASES.split_primary20_secondary100, 'a').text, 'codex · pinned account a limit reached');
    assert.equal(card(CASES.available_beside_blocked_subject).label, 'Available');
    assert.equal(card(CASES.available_beside_blocked_subject, 'b').label, 'Limit reached');
    assert.equal(card(CASES.available_beside_blocked_subject, 'a').label, 'Available');
    for (const name of ['absence_only_alternative', 'model_scoped_available_beside_blocked_subject',
        'image_only_window_for_text', 'early_reset_repoll', 'fresh_available_beside_stale_nonblock']) {
        const verdict = card(CASES[name]);
        assert.equal(verdict.label, 'Not checked', name);
        assert.equal(verdict.text, 'codex · live availability not checked', name);
    }
    assert.equal(card(CASES.absence_only_pin).text, 'codex · pinned account ready; quota availability not proven');
    assert.equal(card(CASES.strict_pin_blocked_beside_free_sibling).label, 'Limit reached');
    assert.equal(card(CASES.strict_pin_own_available).label, 'Available');
});

test('an unpinned card judges only the accounts carrying the model, absences included', () => {
    const item = CASES.absence_only_alternative;  // a: dated block, b: absence only
    const state = cardState(item);
    state.snapshot.harnesses[0].models = [{ id: item.model, credential_profile_id: 'a' }];
    const row = { route: { kind: 'agent_session', target_id: `codex=${item.model}`, credential_profile_id: '' } };
    assert.equal(sessionRouteVerdict(row, state, Date.parse(item.now)).label, 'Limit reached',
        'a non-carrier gap cannot hide the only carrier\'s block');
    state.snapshot.harnesses[0].models.push({ id: item.model, credential_profile_id: 'b' });
    assert.equal(sessionRouteVerdict(row, state, Date.parse(item.now)).label, 'Not checked');
});

// The engine's pool answer names its cause in prose alone, and the page's one quota read names no model.
test('a pool that offers no account is told apart: none signed in, a limit, or the engine\'s own reason', () => {
    const now = Date.parse('2026-12-16T08:20:00Z'), soon = '2026-12-16T08:43:00Z', later = '2026-12-16T11:40:00Z';
    const measured = (id, windows, blocking = [], credential_route = 'vendor_native') => ({
        subject: { harness: 'claude', credential_route, subject_id: id }, freshness: 'fresh',
        constraints: windows.map((each) => ({ applies_to_models: null, freshness: 'fresh', ...each })), availability: blocking.length
            ? { state: 'exhausted', blocking_constraints: blocking, resets_at: windows.find((each) => each.id === blocking[0]).resets_at }
            : { state: 'available', blocking_constraints: [], resets_at: null } });
    const spent = (id, resets_at) => measured(id, [{ id: 'five_hour', used_ratio: 1, resets_at }, { id: 'week', used_ratio: 0.4 }], ['five_hour']);
    const kept = (id) => measured(id, [{ id: 'five_hour', used_ratio: 0.91, resets_at: soon }]);
    const family = (id) => measured(id, [{ id: 'other-week', used_ratio: 1, resets_at: later, applies_to_models: ['other-1'],
        applies_to_model_prefixes: ['other-'], applies_to_unspecified_model: true }], ['other-week']);
    const reason = 'every enabled account has reached its saved quota reserve (headroom_threshold 88%)';
    const judged = (quota, { next_up = { kind: 'none', reason }, model = 'opus', kinds = [], verification = 'passed', ...snapshot } = {}) =>
        sessionRouteVerdict({ route: { kind: 'agent_session', target_id: `claude=${model}`, credential_profile_id: '' } }, {
            catalogKnown: true, accountsKnown: true, quotaKnown: true, snapshot: {
                harnesses: [{ id: 'claude', status: 'ok', enabled: true, models: ['a', 'b'].map((id) => ({ id: 'opus', credential_profile_id: id })) }],
                profiles: { accountPools: [{ harness_id: 'claude', next_up }], profiles: ['a', 'b'].map((id, index) => ({ status: { verification },
                    profile: { harness_id: 'claude', profile_id: id, enabled: true, credential_kind: kinds[index] || 'config_dir_login' } })) },
                quota, availability_scope: { model: null, requestKind: 'text', basis: 'quota_block' }, ...snapshot } }, now);
    const said = (label, text, more = {}) => ({ label, tone: 'warn', text: `claude · ${text}`, reason: `claude · ${text}`, ...more });

    const limit = said('Limit reached', 'all known accounts reached a limit · next reset in 23m');
    assert.deepEqual(judged([spent('a', later), spent('b', soon)]), limit);
    assert.deepEqual(judged([spent('a', later), spent('b', soon)], { next_up: { kind: 'api_key_route' } }), limit);
    assert.deepEqual(judged([family('a'), family('b')]), said('Limit reached', 'all known accounts reached a limit for some models · next reset in 3h'),
        'the page cannot say whether this model is one of them');
    assert.equal(judged([family('a'), family('b')], { model: '' }).text, 'claude · all known accounts reached a limit · next reset in 3h');
    const both = (id, first) => measured(id, [{ ...first, used_ratio: 1, resets_at: soon }, { id: 'week', used_ratio: 1, resets_at: later }], [first.id, 'week']);
    for (const first of [{ id: 'five_hour' }, { id: 'other-5h', applies_to_models: ['other-1'] }]) {
        assert.equal(judged([both('a', first), both('b', first)]).text, 'claude · all known accounts reached a limit · next reset in 3h',
            'an account opens when the last window that holds it does');
    }

    const held = said('Unavailable', 'accounts are signed in, but the engine offers none of them now');
    for (const [why, quota, more] of [
        ['the owner keeps a reserve', [kept('a'), kept('b')]],
        ['one account is spent, the other kept', [spent('a', soon), kept('b')]],
        ['one account is spent, the other not read', [spent('a', soon)], { quota_absences: [{ subject: { harness: 'claude', subject_id: 'b' }, reason: 'refresh_failed' }] }],
        ['only an API key of that name is spent', [kept('a'), kept('b'), measured('b', [{ id: 'key', used_ratio: 1, resets_at: soon }], ['key'], 'managed_api_key'), spent('a', soon)]],
        ['the reset has passed', [spent('a', '2026-12-16T08:00:00Z'), spent('b', '2026-12-16T08:00:00Z')]],
        ['nothing was measured', []],
    ]) assert.deepEqual(judged(quota, more), { ...held, quoted: reason }, why);
    assert.deepEqual(judged([kept('a'), kept('b')], { next_up: { kind: 'none', reason: 'every enabled account is over its quota window' } }),
        { ...held, quoted: 'every enabled account is over its quota window' }, 'the engine\'s prose decides nothing');
    assert.deepEqual(judged([kept('a'), kept('b')], { next_up: { kind: 'api_key_route' } }), held);

    assert.equal(judged([], { verification: 'failed' }).label, 'No account');
    assert.equal(judged([], { kinds: ['api_key', 'api_key'] }).label, 'No account', 'a session asks for a subscription');
    assert.equal(judged([spent('a', soon)], { kinds: ['config_dir_login', 'api_key'] }).label, 'Limit reached');
    for (const next_up of [{ kind: 'profile', profileId: 'b' }, null]) {
        assert.equal(judged([spent('a', soon), kept('b')], { next_up }).label, 'Not checked', 'nothing is accused while the pool offers one');
    }
});
