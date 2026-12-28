import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { quotaConstraintFact, undatedTextQuotaBlock } from '../modules/claudexor_status_store.js';
import { quotaSummary } from '../modules/harness_accounts.js';
import { accountResourcesMarkup } from '../modules/account_resources.js';
import { subscriptionDoors } from '../modules/costs_subscriptions.js';
import { quotaBars } from '../modules/settings_accounts.js';
import { routeQuotaFact, sessionRouteVerdict } from '../modules/subagent_status_primitives.js';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/quota_window_facts.json', import.meta.url), 'utf8'));
const nowMs = Date.parse(fixture.now);
const row = { route: { kind: 'agent_session', target_id: 'claude=fable', credential_profile_id: 'chosen' } };

function stateFor(constraints) {
    return {
        catalogKnown: true, accountsKnown: true, quotaKnown: true,
        snapshot: {
            harnesses: [{ id: 'claude', enabled: true, status: 'ok', models: ['fable'] }],
            profiles: { profiles: [{
                profile: { harness_id: 'claude', profile_id: 'chosen', enabled: true },
                status: { verification: 'passed' },
            }] },
            quota: [{ subject: { harness: 'claude', subject_id: 'chosen' },
                freshness: 'fresh', constraints }],
        },
    };
}

for (const example of fixture.cases) {
    test(`quota evidence: ${example.name}`, () => {
        assert.deepEqual(quotaConstraintFact(example.constraint, nowMs), {
            exhausted: example.exhausted, resetsAt: example.resetsAt, unknown: example.unknown,
        });
        const state = stateFor([example.constraint]);
        const summary = quotaSummary(state.snapshot.quota, 'claude', 'chosen', { nowMs });
        assert.equal(summary.exhausted, example.exhausted);
        if (example.unknown) {
            assert.match(summary.label, /100% used · availability not proven/);
            assert.equal(summary.tone, 'muted');
        }
        const verdict = sessionRouteVerdict(row, state, nowMs);
        assert.equal(verdict.label, 'Not checked'); // ratios are useful display, not an exact engine verdict
    });
}

test('model scope, account pin and stale evidence remain independent', () => {
    const spent = { used_ratio: 1, resets_at: '2030-01-01T02:00:00Z', applies_to_models: ['other-model'] };
    // The engine's "available" names this request only beside one measured every-model window (OB1851).
    const state = stateFor([spent, { id: 'primary', used_ratio: 0.2 }]);
    state.snapshot.availability_scope = { model: 'fable', requestKind: 'text', basis: 'quota_block' };
    state.snapshot.quota[0].availability = { state: 'available' };
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Available');
    // No fuzzy matcher: raw aliases/ratios cannot overturn the engine's verdict.
    state.snapshot.quota[0].constraints[0].applies_to_models = ['fable'];
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Available');
    state.snapshot.quota[0].availability = { state: 'exhausted', resets_at: spent.resets_at };
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Limit reached');
    state.snapshot.quota[0].subject.subject_id = 'sibling';
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Not checked');
    state.snapshot.quota[0].subject.subject_id = 'chosen';
    state.snapshot.quota[0].freshness = 'stale';
    // A stale row's dated, unexpired engine block stays a live cap (OB1851); a stale positive does not.
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Limit reached');
    assert.equal(sessionRouteVerdict(row, state, Date.parse(spent.resets_at)).label, 'Not checked');
    state.snapshot.quota[0].availability = { state: 'available' };
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Not checked');
});

test('one incomplete profile cannot certify or refuse the whole rotation pool', () => {
    const state = stateFor([{ used_ratio: 1 }]);
    state.snapshot.availability_scope = { model: 'fable', requestKind: 'text', basis: 'quota_block' };
    state.snapshot.quota.push({ subject: { harness: 'claude', subject_id: 'sibling' },
        freshness: 'fresh', availability: { state: 'exhausted' },
        constraints: [{ used_ratio: 1, resets_at: '2030-01-01T02:00:00Z' }] });
    const unpinned = { route: { ...row.route, credential_profile_id: '' } };
    assert.equal(sessionRouteVerdict(unpinned, state, nowMs).label, 'Not checked');
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Not checked');
});


test('only an honored exact text scope may turn cached quota into an actor verdict', () => {
    const state = stateFor([{ used_ratio: 1, applies_to_models: ['fable'], freshness: 'fresh' }, { id: 'primary', used_ratio: 0.2 }]);
    state.snapshot.quota[0].availability = { state: 'available' }; // engine, not host ratio/matcher
    for (const scope of [undefined, {}, { model: null, requestKind: 'text', basis: 'quota_block' },
        { model: 'fable-extra', requestKind: 'text', basis: 'quota_block' },
        { model: 'fable', requestKind: 'image', basis: 'quota_block' }]) {
        state.snapshot.availability_scope = scope;
        assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Not checked');
    }
    state.snapshot.availability_scope = { model: 'fable', requestKind: 'text', basis: 'quota_block' };
    assert.equal(sessionRouteVerdict(row, state, nowMs).label, 'Available');
});

test('a default pin never borrows an unprofiled window, whatever the roster says', () => {
    // #244, as in Python inspection: a null/empty subject is an unprofiled route's
    // own window, never `claude-default`'s; only the exact subject answers.
    const state = stateFor([{ id: 'primary', used_ratio: 0.2 }]);
    const defaultRow = { route: { ...row.route, credential_profile_id: 'claude-default' } };
    state.snapshot.profiles.profiles[0].profile.profile_id = 'claude-default';
    state.snapshot.availability_scope = { model: 'fable', requestKind: 'text', basis: 'quota_block' };
    state.snapshot.quota[0].availability = { state: 'available' };
    for (const pools of [undefined, []]) {
        state.snapshot.profiles.accountPools = pools;
        for (const subject of [null, '', 'healthy-sibling']) {
            state.snapshot.quota[0].subject.subject_id = subject;
            assert.equal(sessionRouteVerdict(defaultRow, state, nowMs).label, 'Not checked', String(subject));
        }
    }
    state.snapshot.quota[0].subject.subject_id = 'claude-default';
    assert.equal(sessionRouteVerdict(defaultRow, state, nowMs).label, 'Available');
});

const model = 'gpt-5.4';
const scope = { model: null, requestKind: 'text', basis: 'quota_block' };
const windowReset = new Date(nowMs + 7_200_000).toISOString();
const codexText = (id, used, availability) => ({
    subject: { harness: 'codex', subject_id: id, credential_route: 'vendor_native' },
    source: 'codex_app_server', observed_at: fixture.now, freshness: 'fresh',
    constraints: [{ id: 'codex:primary', label: 'Session', used_ratio: used, resets_at: windowReset,
        applies_to_request_kinds: ['text'], freshness: 'fresh' }],
    availability: { model_scoped_exhaustions: [], ...availability },
});
const denied = codexText('a', 0.9, {
    state: 'exhausted', blocking_constraints: ['codex:ordinary_usage_denied'], resets_at: null,
});
const available = codexText('b', 0.25, { state: 'available', blocking_constraints: [], resets_at: null });

test('at 90%, denied included text keeps its share and no recovery date in Settings and Costs', () => {
    const profiles = ['a', 'b'].map(id => ({ profile: { harness_id: 'codex', profile_id: id, enabled: true },
        status: { verification: 'passed' } }));
    const a = { harness: 'codex', profile_id: 'a' }, b = { harness: 'codex', profile_id: 'b' };
    const quota = [denied, available];
    const payload = { availability_scope: scope, quota, profiles: { profiles },
        reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } };
    assert.deepEqual(quotaSummary(quota, 'codex', 'a', { nowMs, availabilityScope: scope }), {
        label: '90% used · Included text usage denied', tone: 'warn', exhausted: true, resetsAt: '',
    });
    const panel = accountResourcesMarkup(a, payload);
    assert.match(panel, /90% used/);
    assert.match(panel, /Included text usage denied/);
    assert.doesNotMatch(panel, /Renews/);
    assert.deepEqual(quotaBars([a, b], payload).bars.map(bar => bar.state), ['ok', 'spent']);
    const [{ value, meta }] = subscriptionDoors(payload, { nowMs });
    assert.equal(value, '1 of 2 have room');
    assert.match(meta, /1 at the limit/);
    assert.doesNotMatch(meta, /next reset/);
    assert.equal(quotaSummary(quota, 'codex', 'a', { nowMs }).resetsAt, '', 'exact-account Refresh has no scope echo');
    assert.equal(quotaSummary(quota, 'codex', 'a', { nowMs, availabilityScope: { ...scope, requestKind: 'image' } }).exhausted, false);
    const dated = { ...denied, freshness: 'stale', availability: { ...denied.availability, resets_at: windowReset } };
    assert.equal(quotaSummary([denied, dated], 'codex', 'a', { nowMs }).resetsAt, windowReset);
    dated.availability.resets_at = '2030-02-30T00:00:00Z';
    assert.equal(quotaSummary([denied, dated], 'codex', 'a', { nowMs }).resetsAt, '');
});

test('the typed undated denial is checked only under the exact text scope and exact pin', () => {
    const exact = { ...scope, model };
    const read = (quota, pin, availability_scope = exact, requestKind = 'text') =>
        routeQuotaFact({ quota, availability_scope }, 'codex', model, pin, nowMs, requestKind);
    assert.deepEqual(read([denied, available], 'a'), { state: 'exhausted', known: true, exhausted: true, resets_at: null });
    assert.equal(read([denied, available], 'b').state, 'available');
    assert.equal(read([denied, available], '').state, 'available');
    assert.equal(read([denied, { ...available, freshness: 'stale' }], '').state, 'unknown');
    assert.equal(read([denied], 'codex-default').state, 'unknown');
    assert.equal(read([denied], 'a', scope).state, 'unknown');
    assert.equal(read([denied], 'a', { ...exact, requestKind: 'image' }, 'image').state, 'unknown');
    for (const row of [
        { ...denied, freshness: 'stale' },
        { ...denied, subject: { ...denied.subject, credential_route: 'api_key' } },
        { ...denied, availability: { ...denied.availability, blocking_constraints: [] } },
        { ...denied, availability: { ...denied.availability, resets_at: '2030-02-30T00:00:00Z' } },
        { ...denied, availability: { ...denied.availability, resets_at: fixture.now } },
    ]) assert.equal(read([row], 'a').state, 'unknown');
    const dated = codexText('a', 1, { state: 'exhausted', resets_at: windowReset });
    assert.equal(read([denied, { ...dated, freshness: 'stale' }], 'a').resets_at, windowReset);
    assert.equal(read([denied, { ...dated, subject: available.subject }], '').resets_at, null);
});

test('an undated full window needs an engine block, even beside a lower window on the same account', () => {
    const exact = { ...scope, model };
    const full = codexText('a', 1, { state: 'available', blocking_constraints: [], resets_at: null });
    Object.assign(full.constraints[0], { resets_at: null, cooldown_until: null });
    full.constraints.push({ ...full.constraints[0], id: 'codex:secondary', used_ratio: 0.1 });
    const typed = { ...full, availability: { ...full.availability, state: 'exhausted', blocking_constraints: ['codex:primary'] } };
    const notTyped = { ...typed, availability: { ...typed.availability, blocking_constraints: ['codex:secondary'] } };
    const target = { harness: 'codex', profile_id: 'a' };
    const state = stateFor([]);
    state.snapshot.harnesses[0] = { id: 'codex', enabled: true, models: [model] };
    state.snapshot.profiles.profiles[0].profile = { harness_id: 'codex', profile_id: 'a', enabled: true };
    const actor = { route: { kind: 'agent_session', target_id: `codex=${model}`, credential_profile_id: 'a' } };
    const { snapshot } = state;
    for (const [quota, label] of [[full, 'Not checked'], [notTyped, 'Not checked'], [typed, 'Limit reached']]) {
        Object.assign(snapshot, { quota: [quota], availability_scope: exact });
        assert.equal(sessionRouteVerdict(actor, state, nowMs).label, label);
        assert.equal(routeQuotaFact(snapshot, 'codex', model, 'a', nowMs).resets_at, null);
        snapshot.availability_scope = scope;
        assert.equal(sessionRouteVerdict(actor, state, nowMs).label, 'Not checked', 'a generic echo cannot prove a model');
        assert.equal(quotaSummary(snapshot.quota, 'codex', 'a', { nowMs }).exhausted, quota === typed);
        const html = accountResourcesMarkup(target, snapshot);
        assert.match(html, /100% used/);
        assert.doesNotMatch(html, /Included text usage denied|Renews/);
        assert.equal(html.match(/data-spent="true"/g)?.length || 0, Number(quota === typed), 'only a named blocking window is spent');
        const [door] = subscriptionDoors({ ...snapshot, daemon: { state: 'running' } }, { nowMs });
        assert.equal(door.value, quota === typed ? 'At its limit' : 'Usage not checked');
        assert.doesNotMatch(door.meta, /next reset/);
    }
    snapshot.availability_scope = exact;
    snapshot.quota = [full, { ...full, constraints: [full.constraints[1]] }];
    assert.equal(sessionRouteVerdict(actor, state, nowMs).label, 'Not checked', 'a second fresh row is not a different account');
    snapshot.quota = [typed, { ...typed, freshness: 'stale', availability: { state: 'exhausted', resets_at: windowReset } }];
    assert.equal(routeQuotaFact(snapshot, 'codex', model, 'a', nowMs).resets_at, windowReset, 'a valid engine date still has precedence');
    for (const controlling of ['codex:primary', 'codex:secondary']) {
        const bothFull = { ...typed, constraints: typed.constraints.map(window => ({ ...window, used_ratio: 1 })),
            availability: { ...typed.availability, blocking_constraints: [controlling] } };
        snapshot.quota = [bothFull];
        assert.equal(sessionRouteVerdict(actor, state, nowMs).label, 'Limit reached');
        const html = accountResourcesMarkup(target, snapshot);
        const spent = html.match(/data-spent="true"[^>]*>/g);
        assert.equal(spent.length, 1);
        assert.ok(spent[0].includes(controlling), 'only the engine’s controlling window is marked');
    }
});

test('an undated Codex block needs a general text window and no live date on that window', () => {
    const exact = { ...scope, model };
    const source = codexText('a', 1, { state: 'exhausted', resets_at: null, blocking_constraints: ['codex:primary'] });
    const target = { harness: 'codex', profile_id: 'a' };
    const { resets_at, ...undated } = source.constraints[0];
    const read = (constraints, scopeEcho = exact) => ({ quota: [{ ...source, constraints }], availability_scope: scopeEcho });
    for (const differentScope of [{ applies_to_models: [model] }, { applies_to_model_prefixes: ['gpt-5'] },
        { applies_to_request_kinds: ['image'] }]) {
        const snapshot = read([{ ...undated, ...differentScope }]);
        assert.equal(routeQuotaFact(snapshot, 'codex', model, 'a', nowMs).state, 'unknown');
        snapshot.availability_scope = scope;
        assert.equal(quotaSummary(snapshot.quota, 'codex', 'a', { nowMs, availabilityScope: scope }).exhausted, false);
        assert.doesNotMatch(accountResourcesMarkup(target, snapshot, { nowMs }), /Limit reached|data-spent="true"/);
    }
    const scoped = read([{ ...undated, applies_to_model_prefixes: ['gpt-5'] }, { ...undated, id: 'another', used_ratio: 0.25 }], scope);
    assert.deepEqual(quotaBars([target], scoped).bars, [{ state: 'ok', left: 0.75 }]);
    // A full image-only counter beside a general text window is no reading of the text share: the account stays
    // in rotation, its bar is the text share, and the image window keeps its own renewal date.
    const image = read([{ ...undated, used_ratio: 0.2 }, { ...undated, id: 'codex:images', label: 'Images', used_ratio: 1,
        resets_at, applies_to_request_kinds: ['image'] }], scope);
    assert.equal(quotaSummary(image.quota, 'codex', 'a', { nowMs, availabilityScope: scope }).exhausted, false);
    assert.deepEqual(quotaBars([target], image).bars, [{ state: 'ok', left: 0.8 }]);
    const panel = accountResourcesMarkup(target, image, { nowMs });
    assert.equal(panel.match(/data-spent="true"[^>]*>/g)?.length, 1);
    assert.match(panel, /data-spent="true"[^>]*codex:images[^>]*>[\s\S]*Images[\s\S]*Renews /,
        'the image window is itself spent and keeps its future date; the text account is not spent');

    for (const dates of [{}, { resets_at: fixture.now, cooldown_until: fixture.now },
        { resets_at: '2030-02-30T00:00:00Z', cooldown_until: '2030-02-30T00:00:00Z' }]) {
        const snapshot = read([{ ...undated, ...dates }]);
        assert.equal(routeQuotaFact(snapshot, 'codex', model, 'a', nowMs).state, 'exhausted');
        assert.match(accountResourcesMarkup(target, { ...snapshot, availability_scope: undefined }, { nowMs }), /Limit reached/);
    }
    for (const live of [{ resets_at }, { cooldown_until: resets_at }]) {
        const snapshot = read([{ ...undated, ...live }]);
        assert.equal(undatedTextQuotaBlock(snapshot.quota[0], exact, nowMs), null);
        assert.equal(routeQuotaFact(snapshot, 'codex', model, 'a', nowMs).state, 'unknown');
    }
});
