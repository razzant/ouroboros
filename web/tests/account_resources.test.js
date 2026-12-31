import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { accountResourcesMarkup, capabilityMarkup, confirmAccountReset, resourceAmount, resourceFacetNote,
    resourceReadGap, resetOutcome, resourceSummary, revealAccountResources } from '../modules/account_resources.js';
import { createClaudexorStatusStore, mergeAccountResources } from '../modules/claudexor_status_store.js';
import { accountRowFacts, quotaSummary } from '../modules/harness_accounts.js';
import { sessionRouteVerdict } from '../modules/subagent_status_primitives.js';
import { overlaid } from './helpers/overlay_page.js';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/account_resources.json', import.meta.url)));
const target = fixture.receipt.request.target;
const row = { ...target, kind: 'profile', enabled: false, identity: { display_name: 'Personal' } };
const snapshot = () => ({ daemon: { state: 'running' }, harnesses: [], profiles: {},
    reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
    quota: structuredClone(fixture.quota.snapshots), quota_absences: [],
    resources: structuredClone(fixture.quota.resources),
    resource_capabilities: { read: true, refresh: true, reset: true, inspect_reset: true } });
const response = data => ({ ok: true, json: async () => structuredClone(data) });
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { resolve, promise }; };

test('an account a page reveals late opens its resources, and takes the focus only where it may', () => {
    for (const focus of [true, false]) {
        const did = [];
        const node = { hasAttribute: () => true, getAttribute: (name) => (name === 'aria-expanded' ? 'false' : 'panel'),
            ownerDocument: { getElementById: () => null }, click: () => did.push('open'), scrollIntoView: () => did.push('show'), focus: () => did.push('focus') };
        assert.equal(revealAccountResources(node, { focus }), true);
        assert.deepEqual(did, focus ? ['open', 'show', 'focus'] : ['open', 'show']);
    }
});

test('unknown quota is not zero, including a missing field; explicit zero remains visible', () => {
    for (const used of [null, undefined, '', false]) {
        const windows = structuredClone(fixture.quota.snapshots);
        windows[0].constraints = [{ used_ratio: used }];
        assert.equal(quotaSummary(windows, target.harness, target.profile_id).label, 'Usage unavailable');
    }
    const windows = structuredClone(fixture.quota.snapshots);
    windows[0].constraints = [{ used_ratio: 0 }];
    assert.match(quotaSummary(windows, target.harness, target.profile_id).label, /^0% used/);
});

test('a failed usage read quoting Google\'s refusal the row already says is not quoted again; other words stay (#793)', () => {
    // Claudexor #793, synthetic: the row's typed refusal and the engine's absence for the same account.
    const sentence = 'Your current account is not eligible for Antigravity, because it is not currently available in your location.';
    const abroad = { harness: 'agy', profile_id: 'abroad', enabled: true, identity: {}, location_refusal: sentence };
    const absence = { subject: { harness: 'agy', credential_route: 'vendor_native', subject_id: 'abroad' }, reason: 'refresh_failed', detail: sentence };
    const payload = { ...snapshot(), quota: [], resources: [], quota_absences: [absence] };
    assert.ok(!accountResourcesMarkup(abroad, payload).includes(sentence), 'said once, on the row');
    assert.ok(accountResourcesMarkup({ ...abroad, location_refusal: '' }, payload).includes(sentence), 'without the typed fact it stays');
    const other = { ...payload, quota_absences: [{ ...absence, detail: 'Usage endpoint timed out.' }] };
    assert.ok(accountResourcesMarkup(abroad, other).includes('Usage endpoint timed out.'), 'another gap keeps its words');
});

test('a usage check\'s sign-in rejection asked before Google\'s refusal is dated as that earlier answer; a later one stands (#793)', (t) => {
    // Claudexor #793's race, synthetic: the engine dates the rejection by its usage check's question, and the refusal
    // by Google's own (`last_verified_at`), asked four minutes ago.
    const now = Date.parse('2026-04-16T12:00:00Z');
    t.mock.method(Date, 'now', () => now);
    const asked = now - 4 * 60_000;
    const abroad = { harness: 'agy', profile_id: 'abroad', enabled: true, identity: {}, status: { last_verified_at: new Date(asked).toISOString() },
        location_refusal: 'Your current account is not eligible for Antigravity, because it is not currently available in your location.' };
    const revoked = (at) => ({ ...snapshot(), quota: [], resources: [], quota_absences: [{ reason: 'auth_revoked',
        subject: { harness: 'agy', credential_route: 'vendor_native', subject_id: 'abroad' },
        detail: 'authentication required. Run agy to log in', observed_at: new Date(at).toISOString() }] });
    const earlier = accountResourcesMarkup(abroad, revoked(asked - 1000));
    assert.match(earlier, /Usage check started 4m ago, before Google&#39;s refusal: <span data-i18n-authored>authentication required\. Run agy to log in</);
    assert.match(earlier, /Usage not reported/);
    const later = accountResourcesMarkup(abroad, revoked(asked + 1000));
    assert.ok(later.includes('>authentication required. Run agy to log in<') && !later.includes('before Google'), later);
});

test('amount strings, unknown limits and independently stale balance survive the rendered disclosure', () => {
    assert.equal(resourceAmount('123456789012345678.0010', { unit: 'credits' }), '123456789012345678.0010 credits');
    assert.equal(resourceAmount('2460', { unit: 'cents', currency: 'USD' }), '2460 cents (USD)');
    assert.equal(resourceAmount('1240', { unit: 'minor', currency: 'USD', decimal_places: 2 }), '12.40 USD');
    assert.equal(resourceAmount('1', { unit: 'minor', currency: 'KWD', decimal_places: 3 }), '0.001 KWD');
    assert.equal(resourceAmount('1234567890123456780010', { unit: 'minor', currency: 'USD', decimal_places: 2 }), '12345678901234567800.10 USD');
    assert.equal(resourceAmount('1240', { unit: 'minor', currency: 'USD' }), '1240 minor (USD)');
    assert.equal(resourceAmount(null, { unit: 'USD' }), 'Not reported');
    const html = accountResourcesMarkup(row, snapshot());
    assert.match(html, /24.60 USD/);
    assert.match(html, /0.00 USD/);
    assert.match(html, /Last known.*Last check failed/);
    assert.match(html, /<details[^>]*>.*Source details[\s\S]*balance_read_failed/);
    assert.match(html, /Weekly limits still apply/);
    assert.match(html, /data-resource-grant="grant-one"/);
    assert.match(html, /Disabled for automatic routing; account management remains available/);
    assert.match(html, /data-resource-reset="opaque-refill"/);
    assert.match(html, /Available now · count not reported/);
    assert.match(resourceFacetNote(null), /Not reported/);
});

test('known outcomes without effect preserve prior usage and availability', () => {
    for (const outcome of ['nothing_to_reset', 'no_credit', 'not_eligible', 'cooldown', 'unavailable']) {
        const action = { request: fixture.receipt.request, receipt: { ...fixture.receipt, outcome } };
        assert.equal(resourceReadGap(action), false, outcome);
        const html = accountResourcesMarkup(row, snapshot(), { action });
        assert.doesNotMatch(html, /Last known · 100% used/);
        assert.match(resourceSummary(row, snapshot(), { action }), /1 available/);
    }
});

test('resource rows keep their own identities when labels coincide or the engine reorders them', () => {
    const payload = snapshot();
    const resource = payload.resources[0];
    const [offer, refill] = resource.resets.value;
    refill.grants = structuredClone(offer.grants); // Grant ids are local to an offer.
    payload.quota.push({ ...structuredClone(payload.quota[0]), source: 'second-source' });
    const balance = resource.balances.value[0];
    resource.balances.value.push({ ...balance, id: resource.spending.value[0].id }, { ...balance, id: null });
    const keys = () => [...accountResourcesMarkup(row, payload).matchAll(/ data-resource-reading="([^"]+)"/g)]
        .map(match => match[1]).sort();
    const before = keys();
    assert.equal(new Set(before).size, before.length);
    for (const [prefix, count] of [['usage', 4], ['balance', 2], ['spending', 1], ['reset', 2], ['grant', 2],
        ['source', 6], ['source-diagnostic', 1], ['source-grant', 2]]) {
        assert.equal(before.filter(key => key.startsWith(prefix + ':')).length, count, prefix);
    }
    payload.quota.reverse();
    resource.resets.value.reverse();
    resource.balances.value.reverse();
    for (const item of resource.balances.value) item.label = 'Renamed balance';
    assert.deepEqual(keys(), before);
});

test('normal copy uses engine descriptions and keeps native provenance in optional details', () => {
    const payload = snapshot();
    const offer = payload.resources[0].resets.value[0];
    offer.grants[0].description = 'Restores the five-hour and weekly included limits.';
    offer.grants[0].clears = ['five_hour', 'seven_day'];
    payload.resources[0].diagnostics.value = [{ code: 'can_refill', detail: 'true' },
        { code: 'account_state', detail: 'Included usage is exhausted.' }];
    const [normal, details] = accountResourcesMarkup(row, payload).split('<details');
    assert.match(normal, /Restores the five-hour and weekly included limits/);
    assert.match(normal, /Included usage is exhausted/);
    assert.doesNotMatch(normal, /provider_fixture|five_hour|seven_day|>true<|2026-10-09T/);
    assert.match(details, /can_refill/);
    assert.match(details, /five_hour, seven_day/);
});

test('offer count is authoritative even when grant details are capped or absent', () => {
    const payload = snapshot();
    const offer = payload.resources[0].resets.value[0];
    offer.available_count = 8;
    offer.grants = null;
    assert.match(accountResourcesMarkup(row, payload), /8 available/);
    assert.match(resourceSummary(row, payload), /8 available/);
    payload.resources[0].resets.freshness = 'stale';
    assert.equal(resourceSummary(row, payload), '');
    // Stale facts do not prohibit an explicit known operation.
    assert.match(accountResourcesMarkup(row, payload), /data-resource-reset="opaque-grant"/);
});

test('confirmed unavailable grants are disabled independently of refill; stale or missing counts permit explicit action', () => {
    const payload = snapshot();
    const offer = payload.resources[0].resets.value[0];
    for (const unavailable of [{ available_count: 0 }, { usable_now: false }, { eligible: false }]) {
        Object.assign(offer, { available_count: 1, usable_now: true, eligible: true }, unavailable);
        const html = accountResourcesMarkup(row, payload);
        assert.match(html, /data-resource-reset="opaque-grant"[^>]* disabled/);
        assert.match(html, /data-resource-reset="opaque-refill" aria-disabled="false"/);
        assert.match(html, /Refresh to check again/);
    }
    payload.resources[0].resets.freshness = 'stale';
    assert.doesNotMatch(accountResourcesMarkup(row, payload), / disabled/);
    Object.assign(offer, { available_count: null, usable_now: null, eligible: null, grants: null });
    payload.resources[0].resets.freshness = 'fresh';
    assert.match(accountResourcesMarkup(row, payload), /data-resource-reset="opaque-grant" aria-disabled="false"/);
});

test('known usability does not become unknown when the count is missing', () => {
    const payload = snapshot();
    const offer = payload.resources[0].resets.value[0];
    offer.available_count = null;
    offer.grants[0].available_count = null;
    const html = accountResourcesMarkup(row, payload);
    assert.match(html, /Included usage reset · Available now · count not reported/);
    assert.doesNotMatch(html, /Availability not reported/);
    offer.usable_now = null;
    assert.match(accountResourcesMarkup(row, payload), /Availability not reported/);
});

test('reset applied and failed readback remain separate; already_used is not own success', () => {
    for (const outcome of ['reset', 'already_redeemed']) {
        const action = { request: fixture.receipt.request, receipt: { ...fixture.receipt, outcome } };
        assert.equal(resetOutcome(action).title, 'Reset applied');
        assert.equal(resourceReadGap(action), true);
        const html = accountResourcesMarkup(row, snapshot(), { action });
        assert.match(html, /Last known · 100% used/);
        assert.match(html, /Last reported: 1 available · current availability unknown/);
        assert.match(html, /Use another reset/);
        assert.doesNotMatch(html, /Last reported: 0 available/);
    }
    const unconfirmed = { request: fixture.receipt.request, receipt: { ...fixture.receipt, outcome: 'already_used' } };
    assert.equal(resetOutcome(unconfirmed).tone, 'warn');
    assert.match(resetOutcome(unconfirmed).body, /does not confirm/);
    // In flight or unconfirmed goes on by itself: a quiet message, never amber.
    for (const receipt of [{ ...fixture.receipt, outcome: 'pending', state: 'running' }, { ...fixture.receipt, outcome: 'unknown' }]) {
        const outcome = resetOutcome({ request: fixture.receipt.request, receipt });
        assert.equal(outcome.tone, 'neutral', receipt.outcome);
    }
    assert.equal(resetOutcome({ request: fixture.receipt.request, receipt: { ...fixture.receipt, outcome: 'pending',
        state: 'running' } }).title, 'Reset is in progress');
});

test('a refresh or reset envelope replaces only the addressed subject, including named default', () => {
    const payload = snapshot();
    const other = { ...payload.quota[0], subject: { ...payload.quota[0].subject, subject_id: 'other' } };
    const resources = { ...payload.resources[0], target: { ...target, profile_id: 'other' } };
    payload.quota.push(other);
    payload.resources.push(resources);
    const incoming = structuredClone(fixture.quota);
    incoming.snapshots[0].constraints[0].used_ratio = 0;
    const merged = mergeAccountResources(payload, incoming, target);
    assert.equal(merged.quota[0], other);
    assert.equal(merged.resources[0], resources);
    assert.equal(merged.quota[1].constraints[0].used_ratio, 0);
});

test('quota scope follows replacement, retained quota and mixed-target values as one binding', () => {
    const scoped = { model: null, requestKind: 'text', basis: 'quota_block' };
    const held = snapshot();
    held.availability_scope = scoped;
    const incoming = atTime('2099-01-01T00:00:00Z', 0.2, 1);
    assert.equal(mergeAccountResources(held, incoming, target).availability_scope, undefined);
    incoming.availability_scope = { ...scoped, model: 'new-model' };
    assert.deepEqual(mergeAccountResources(held, incoming).availability_scope, incoming.availability_scope);
    const sibling = { ...held.quota[0], subject: { ...held.quota[0].subject, subject_id: 'sibling' } };
    held.quota.push(sibling);
    let merged = mergeAccountResources(held, incoming, target);
    assert.equal(merged.quota[0], sibling);
    assert.equal(merged.availability_scope, undefined, 'new scope cannot certify retained different-scope rows');
    incoming.availability_scope = { ...scoped };
    merged = mergeAccountResources(held, incoming, target);
    assert.deepEqual(merged.availability_scope, scoped, 'common proven scope survives a partial replacement');
    delete held.availability_scope;
    assert.equal(mergeAccountResources(held, incoming, target).availability_scope, undefined,
        'a new echo cannot certify an unproven retained sibling');
    held.availability_scope = scoped;
    const old = atTime('2000-01-01T00:00:00Z', 0.9, 7);
    old.availability_scope = incoming.availability_scope;
    merged = mergeAccountResources(held, old, target);
    assert.equal(merged.quota, held.quota);
    assert.equal(merged.quota_absences, held.quota_absences);
    assert.equal(merged.availability_scope, held.availability_scope, 'retained quota keeps its own scope');
    const absent = { ...incoming, snapshots: [], absences: [{ subject: held.quota[0].subject,
        observed_at: '2099-01-01T00:00:00Z', reason: 'unavailable' }], availability_scope: undefined };
    assert.equal(mergeAccountResources(held, absent, target).availability_scope, undefined);
});

for (const operation of ['refresh', 'reset']) {
    test(`actual store does not borrow quota scope after unscoped ${operation} replacement`, async () => {
        // Accepted synthetic response shape, not a claim that the current engine
        // emits this sequence. The new engine currently decorates both reads alike.
        let payload = snapshot();
        payload.harnesses = [{ id: target.harness, enabled: true, status: 'ok', models: ['synthetic'] }];
        payload.profiles = { profiles: [{ profile: { harness_id: target.harness, profile_id: target.profile_id,
            enabled: true }, status: { verification: 'passed' } }], harnessAccounts: [] };
        payload.availability_scope = { model: null, requestKind: 'text', basis: 'quota_block' };
        payload.quota[0].availability = { state: 'exhausted', resets_at: '2099-01-01T05:00:00Z' };
        const incoming = atTime('2099-01-01T00:00:00Z', 0.2, 1);
        incoming.snapshots[0].availability = { state: 'available' };
        const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async url =>
            response(url.includes('/status') ? payload : operation === 'reset'
                ? { ...fixture.receipt, resources: incoming } : incoming) });
        const actor = { route: { kind: 'agent_session', target_id: target.harness, credential_profile_id: target.profile_id } };
        const verdict = () => sessionRouteVerdict(actor, { snapshot: store.snapshot, catalogKnown: store.catalogKnown,
            accountsKnown: store.accountsKnown, quotaKnown: store.quotaKnown });
        try {
            await store.refresh();
            assert.equal(verdict().label, 'Limit reached');
            if (operation === 'refresh') await store.refreshResources(target);
            else await store.resetAccount(fixture.receipt.request, { key: 'synthetic-scope-replacement' });
            assert.equal(store.snapshot.quota[0].availability.state, 'available');
            assert.equal(store.snapshot.availability_scope, undefined);
            assert.equal(verdict().label, 'Not checked');
            // A failed later read retains the quota's binding, not the new body's.
            payload = { ...payload, availability_scope: { ...payload.availability_scope, model: 'other' },
                reads: { ...payload.reads, quota: 'failed' }, quota: [], quota_absences: [] };
            await store.refresh();
            assert.equal(store.snapshot.availability_scope, undefined);
            assert.equal(store.quotaKnown, false);
            assert.equal(verdict().label, 'Not checked');
        } finally { store.dispose(); }
    });
}

test('lost POST response retains exact key/body through remount; recovery spends no new logical operation', async () => {
    const values = new Map();
    const storage = () => ({ getItem: key => values.get(key), setItem: (key, value) => values.set(key, value) });
    const calls = [];
    let lose = true;
    const fetchImpl = async (url, init) => {
        if (url.includes('/status')) return response(snapshot());
        calls.push({ url, ...init });
        if (lose) { lose = false; throw new Error('HTTP timeout'); }
        return response(fixture.receipt);
    };
    let store = createClaudexorStatusStore({ fetchImpl, storage, doc: null });
    await store.refresh();
    await store.resetAccount(fixture.receipt.request, { key: 'original-logical-key' });
    assert.equal(store.resourceAction(target).receipt, undefined);
    assert.equal(store.resourceAction(target).key, 'original-logical-key');
    store.dispose();
    store = createClaudexorStatusStore({ fetchImpl, storage, doc: null });
    await store.refresh();
    await store.resetAccount(fixture.receipt.request, { recover: true });
    assert.deepEqual(calls[0], calls[1]);
    assert.equal(calls[1].headers['Idempotency-Key'], 'original-logical-key');
    assert.deepEqual(JSON.parse(calls[1].body), fixture.receipt.request);
    assert.equal(JSON.parse(values.get('ouroboros.account-reset-requests'))[0].receipt.resources, null);
    const refreshes = [];
    store.dispose();
    store = createClaudexorStatusStore({ storage, doc: null, fetchImpl: async (url, init) => {
        if (url.includes('/status')) return response(snapshot());
        refreshes.push([url, JSON.parse(init.body)]);
        return response(fixture.quota);
    } });
    await store.refresh();
    await store.refreshResources(target);
    assert.deepEqual(refreshes, [['/api/claudexor/quota/refresh', { target }]]);
    assert.equal(store.resourceAction(target).receipt.outcome, 'reset');
    assert.deepEqual(JSON.parse(values.get('ouroboros.account-reset-requests')), []);
    store.dispose();
});

test('running receipts use their read URL; completed unknown recovers with original key', async () => {
    const calls = [];
    const receipt = { ...fixture.receipt, state: 'running', outcome: 'pending' };
    const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async (url, init) => {
        if (url.includes('/status')) return response(snapshot());
        calls.push([url, init]);
        return response(receipt);
    } });
    await store.refresh();
    await store.resetAccount(receipt.request, { key: 'once' });
    receipt.state = 'completed'; receipt.outcome = 'unknown';
    await store.resetAccount(receipt.request, { recover: true });
    assert.equal(calls[1][0], '/api/claudexor/account-resets/reset-fixture');
    await store.resetAccount(receipt.request, { recover: true });
    assert.equal(calls[2][1].headers['Idempotency-Key'], 'once');
    store.dispose();
});

test('one shared confirmation authorizes new reset, cancel creates no key or operation', async () => {
    const calls = [];
    const store = { resourceAction: () => ({ request: fixture.receipt.request, receipt: fixture.receipt }),
        resetAccount: async request => calls.push(request) };
    const offer = fixture.quota.resources[0].resets.value[1];
    for (const answer of [false, null, { confirmed: true }]) {
        await confirmAccountReset(row, offer, null, { store, dialogImpl: async () => answer });
    }
    assert.deepEqual(calls, []);
    let count = 0;
    await confirmAccountReset(row, offer, null, { store, dialogImpl: async options => {
        count += 1;
        assert.match(options.body, /separate request.*additional reset/);
        assert.match(options.body, /Weekly limits still apply/);
        assert.equal(options.confirmLabel, 'Refill session again');
        assert.equal(options.title, 'Refill session again for claude-default?');
        return true;
    } });
    assert.equal(count, 1);
    assert.deepEqual(calls, [{ target, offer_id: 'opaque-refill' }]);
});

for (const nativeUuid of [true, false]) {
    for (const offer of fixture.quota.resources[0].resets.value) {
        test(`confirmed ${offer.kind} retains its generated key through lost-reply recovery (native UUID: ${nativeUuid})`, async () => {
            const priorCrypto = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
            let generated = 0;
            Object.defineProperty(globalThis, 'crypto', { configurable: true,
                value: nativeUuid ? { randomUUID: () => `native-request-${++generated}` } : {} });
            const values = new Map(), calls = [];
            const storage = () => ({ getItem: key => values.get(key), setItem: (key, value) => values.set(key, value) });
            const grant = offer.grants?.[0] || null;
            const request = { target, offer_id: offer.id, ...(grant ? { grant_id: grant.id } : {}) };
            const fetchImpl = async (url, init) => {
                const key = init.headers['Idempotency-Key'];
                assert.ok(key);
                assert.ok(JSON.parse(values.get('ouroboros.account-reset-requests'))
                    .some(entry => entry.key === key && JSON.stringify(entry.request) === init.body),
                'the original key and body must be saved before transport');
                calls.push({ url, key, body: JSON.parse(init.body) });
                if (calls.length === 1) throw new Error('lost response');
                return response({ ...fixture.receipt, request, outcome: 'no_credit', resources: null });
            };
            let store = createClaudexorStatusStore({ doc: null, storage, fetchImpl });
            try {
                await confirmAccountReset(row, offer, grant, { store, dialogImpl: async () => false });
                assert.equal(calls.length, 0);
                assert.equal(values.size, 0);
                assert.equal(generated, 0);
                let confirmations = 0;
                const confirm = () => { confirmations += 1; return true; };
                await confirmAccountReset(row, offer, grant, { store, dialogImpl: confirm });
                assert.equal(confirmations, 1);
                assert.deepEqual(calls[0].body, request);
                const original = calls[0];
                assert.equal(store.resourceAction(target).key, original.key);
                store.dispose();
                store = createClaudexorStatusStore({ doc: null, storage, fetchImpl });
                assert.equal(calls.length, 1, 'reopening must not resend a reset');
                await store.resetAccount(request, { recover: true });
                assert.deepEqual(calls[1], original);
                assert.equal(generated, nativeUuid ? 1 : 0, 'recovery never mints a new key');
                await confirmAccountReset(row, offer, grant, { store, dialogImpl: confirm });
                assert.equal(confirmations, 2);
                assert.notEqual(calls[2].key, original.key, 'a deliberate new intent has its own key');
                assert.deepEqual(calls[2].body, request);
            } finally {
                store.dispose();
                if (priorCrypto) Object.defineProperty(globalThis, 'crypto', priorCrypto);
                else delete globalThis.crypto;
            }
        });
    }
}

const atTime = (at, used, count) => {
    const envelope = structuredClone(fixture.quota);
    for (const quota of envelope.snapshots) {
        quota.observed_at = at;
        quota.constraints[0].used_ratio = used;
    }
    for (const resource of envelope.resources) {
        for (const name of ['balances', 'spending', 'resets', 'diagnostics']) {
            resource[name].observed_at = resource[name].last_attempt_at = at;
        }
        resource.resets.value[0].available_count = count;
    }
    return envelope;
};

for (const heldAbsence of [false, true]) {
    for (const receiptAbsence of [false, true]) {
        test(`receipt replay retains newer quota/absence and refresh acknowledgement (${heldAbsence}/${receiptAbsence})`, async () => {
            const older = atTime('2026-10-09T10:00:00Z', 0.9, 1);
            const newer = atTime('2026-10-09T12:00:00Z', 0.4, 0);
            const absent = envelope => {
                envelope.absences = [{ subject: envelope.snapshots[0].subject,
                    observed_at: envelope.snapshots[0].observed_at, reason: 'source_unavailable' }];
                envelope.snapshots = [];
            };
            if (heldAbsence) absent(newer);
            if (receiptAbsence) absent(older);
            const payload = snapshot();
            const sibling = { ...payload.quota[0], subject: { ...payload.quota[0].subject, subject_id: 'sibling' } };
            const siblingResource = { ...payload.resources[0], target: { ...target, profile_id: 'sibling' } };
            payload.quota.push(sibling);
            payload.resources.push(siblingResource);
            const receipt = { ...fixture.receipt, outcome: 'already_used', resources: older };
            const store = createClaudexorStatusStore({ doc: null, storage: () => null,
                fetchImpl: async url => response(url.includes('/status') ? payload
                    : url.includes('/quota/refresh') ? newer : receipt) });
            await store.refresh();
            await store.resetAccount(receipt.request, { key: 'old-operation' });
            await store.refreshResources(target);
            const held = structuredClone(store.snapshot);
            await store.resetAccount(receipt.request, { recover: true });
            assert.deepEqual(store.snapshot, held);
            assert.equal(store.resourceAction(target).refreshed, !heldAbsence);
            assert.equal(store.resourceAction(target).refreshDone, true);
            assert.equal(resourceReadGap(store.resourceAction(target)), heldAbsence,
                'an authoritative absence does not establish reset usage/readback');
            // Equivalent instants with different offsets are ties, not new reads.
            receipt.resources = atTime('2026-10-09T15:00:00+03:00', 0.8, 7);
            await store.resetAccount(receipt.request, { recover: true });
            assert.deepEqual(store.snapshot, held);
            // Receiving that old receipt after a failed status read is not a new read.
            payload.reads.quota = 'failed';
            await store.refresh();
            assert.equal(store.resourceAction(target).resourceRead, false);
            const generation = store.generation;
            await store.resetAccount(receipt.request, { recover: true });
            assert.equal(store.resourceAction(target).resourceRead, false);
            assert.equal(store.generation, generation);
            // Recovery can still deliver genuinely newer observations.
            receipt.resources = atTime('2026-10-09T09:30:00-03:00', 0.2, 2);
            if (receiptAbsence) absent(receipt.resources);
            await store.resetAccount(receipt.request, { recover: true });
            if (receiptAbsence) assert.deepEqual(store.snapshot.quota, [sibling]);
            else assert.equal(store.snapshot.quota.at(-1).constraints[0].used_ratio, 0.2);
            assert.deepEqual(store.snapshot.quota_absences, receipt.resources.absences);
            assert.equal(store.snapshot.resources.at(-1).resets.value[0].available_count, 2);
            assert.equal(store.resourceAction(target).resourceRead, true);
            assert.deepEqual(store.snapshot.quota[0], sibling);
            assert.deepEqual(store.snapshot.resources[0], siblingResource);
            store.dispose();
        });
    }
}

test('receipt observations merge each facet independently using observation and attempt clocks', async () => {
    const newer = atTime('2026-10-09T12:00:00Z', 0.4, 0);
    const mixed = atTime('2026-10-09T10:00:00Z', 0.9, 1);
    mixed.resources[0].balances.observed_at = '2026-10-09T09:30:00-03:00';
    mixed.resources[0].balances.value[0].amount = '100';
    mixed.resources[0].spending.last_attempt_at = '2026-10-09T12:30:00Z';
    mixed.resources[0].spending.last_error = 'spending_read_failed';
    mixed.resources[0].spending.freshness = 'stale';
    mixed.resources[0].diagnostics.observed_at = null;
    mixed.resources[0].diagnostics.last_attempt_at = null;
    const store = createClaudexorStatusStore({ doc: null, storage: () => null,
        fetchImpl: async url => response(url.includes('/status') ? snapshot()
            : url.includes('/quota/refresh') ? newer : { ...fixture.receipt, resources: mixed }) });
    await store.refresh();
    await store.refreshResources(target);
    await store.resetAccount(fixture.receipt.request, { key: 'mixed-observations' });
    const resource = store.snapshot.resources[0];
    assert.deepEqual(resource.balances, mixed.resources[0].balances);
    assert.deepEqual(resource.spending, { ...newer.resources[0].spending, freshness: 'stale',
        last_attempt_at: mixed.resources[0].spending.last_attempt_at,
        last_error: mixed.resources[0].spending.last_error });
    assert.deepEqual(resource.resets, newer.resources[0].resets);
    assert.deepEqual(resource.diagnostics, newer.resources[0].diagnostics);
    store.dispose();
});

test('new no-effect intent keeps every earlier unresolved key through close and exact recovery', async () => {
    let saved = '[]';
    const storage = () => ({ getItem: () => saved, setItem: (_, value) => { saved = value; } });
    const calls = [];
    const fetchImpl = async (url, init) => {
        if (url.includes('/status')) return response(snapshot());
        calls.push({ url, ...init });
        if (calls.length <= 2) throw new Error('lost reply');
        return response({ ...fixture.receipt, request: JSON.parse(init.body), outcome: 'no_credit', resources: null });
    };
    let store = createClaudexorStatusStore({ doc: null, storage, fetchImpl });
    await store.refresh();
    const refill = { target, offer_id: 'opaque-refill' };
    await store.resetAccount(fixture.receipt.request, { key: 'first-lost' });
    await store.resetAccount(refill, { key: 'second-lost' });
    await store.resetAccount(refill, { key: 'deliberate-no-effect' });
    assert.deepEqual(JSON.parse(saved).map(entry => entry.key), ['first-lost', 'second-lost']);
    assert.equal(store.resourceAction(target).receipt.outcome, 'no_credit');
    assert.equal(store.resourceAction(target).earlierRequests.length, 2);
    const html = accountResourcesMarkup(row, store.snapshot, { action: store.resourceAction(target) });
    assert.match(html, /Earlier unresolved requests/);
    assert.match(html, /data-recover-reset="first-lost"/);
    assert.match(html, /data-recover-reset="second-lost"/);
    assert.equal(resourceReadGap(store.resourceAction(target)), true);
    store.dispose();
    store = createClaudexorStatusStore({ doc: null, storage, fetchImpl });
    assert.equal(calls.length, 3, 'restoration sends nothing');
    await store.resetAccount(fixture.receipt.request, { recover: true, key: 'first-lost' });
    assert.deepEqual(calls[3], calls[0]);
    assert.deepEqual(JSON.parse(saved).map(entry => entry.key), ['second-lost']);
    assert.equal(store.resourceAction(target).key, 'second-lost');
    await store.resetAccount(refill, { recover: true, key: 'second-lost' });
    assert.deepEqual(calls[4], calls[1]);
    assert.deepEqual(JSON.parse(saved), []);
    store.dispose();
});

for (const read of ['refresh', 'wake']) {
    test(`unread operations catalog preserves resource facts, independently of successful agent catalog (${read})`, async () => {
        let payload = snapshot();
        const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async () => response(payload) });
        await store.refresh();
        payload = { ...snapshot(), resources: undefined, resource_capabilities: { read: false, reset: false },
            resource_capabilities_read: 'failed' };
        payload.quota[0].constraints[0].used_ratio = 0.3;
        payload.profiles = { profiles: [{ profile: { harness_id: 'claude', profile_id: 'new-account' } }] };
        await store[read]();
        assert.equal(store.catalogKnown, true);
        assert.equal(store.quotaKnown, true);
        assert.equal(store.snapshot.quota[0].constraints[0].used_ratio, 0.3);
        // The full producer's optional manifest policy is additive; the roster
        // itself must still replace the old account independently of resources.
        assert.deepEqual(store.snapshot.profiles, { ...payload.profiles, login_capable_harnesses: null });
        assert.deepEqual(store.snapshot.resources, fixture.quota.resources);
        const html = accountResourcesMarkup(row, store.snapshot);
        assert.match(html, /capabilities could not be checked/i);
        assert.doesNotMatch(html, /does not expose account resources/);
        assert.match(html, /Last reported: 1 available/);
        assert.match(html, /data-resource-reset="opaque-refill"/);
        assert.equal(resourceSummary(row, store.snapshot), '');
        // An actual legacy catalog is authoritative absence, and a later rich read recovers.
        payload.resource_capabilities_read = 'ok';
        await store[read]();
        assert.equal(store.snapshot.resources, undefined);
        assert.match(accountResourcesMarkup(row, store.snapshot), /does not expose account resources/);
        payload = snapshot();
        payload.resource_capabilities_read = 'ok';
        await store[read]();
        assert.match(resourceSummary(row, store.snapshot), /1 available/);
        store.dispose();
    });
}

test('refill keeps its verb with and without previous operations', async () => {
    const offer = fixture.quota.resources[0].resets.value[1];
    for (const prior of [{}, { request: fixture.receipt.request, receipt: fixture.receipt }]) {
        const label = prior.request ? 'Refill session again' : 'Refill session';
        assert.match(accountResourcesMarkup(row, snapshot(), { action: prior }),
            new RegExp(`data-resource-reset="opaque-refill"[^>]*>${label}</button>`));
        await confirmAccountReset(row, offer, null, { store: { resourceAction: () => prior },
            dialogImpl: async options => { assert.equal(options.confirmLabel, label); return false; } });
    }
});

test('provider refresh proceeds beside held discovery; its quota survives the older read', async () => {
    const old = deferred(), post = deferred();
    const calls = [];
    const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async (url, init) => {
        calls.push([url, init]);
        return calls.length === 2 ? old.promise : url.includes('/refresh') ? post.promise : response(snapshot());
    } });
    await store.refresh();
    const read = store.refresh();
    const refresh = store.refreshResources(target);
    assert.equal(calls.length, 3, 'provider work does not wait for diagnostics');
    assert.equal(calls[2][0], '/api/claudexor/quota/refresh');
    post.resolve(response(fixture.quota));
    await refresh;
    const fresh = structuredClone(store.snapshot.quota);
    old.resolve(response({ ...snapshot(), quota: [] }));
    await read;
    assert.deepEqual(store.snapshot.quota, fresh);
    assert.equal(store.catalogKnown, true);
    store.dispose();
});

test('a Refresh queued behind discovery keeps the Accounts status read model-free; a Models caller keeps models', async () => {
    for (const includeModels of [false, true]) {
        const first = deferred(), post = deferred();
        const urls = [];
        const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url => {
            urls.push(url);
            if (url.includes('/refresh')) return post.promise;
            return urls.length === 1 ? first.promise : response(snapshot());
        } });
        const discovery = store.refresh();
        const follow = store.refresh({ afterCurrent: true, includeModels }); // the owner's Refresh, or a Models view
        const refresh = store.refreshResources();
        first.resolve(response(snapshot())); await discovery;
        post.resolve(response(fixture.quota)); await refresh; await follow;
        assert.deepEqual(urls, ['/api/claudexor/status', '/api/claudexor/quota/refresh',
            includeModels ? '/api/claudexor/status?include=models' : '/api/claudexor/status']);
        assert.equal(store.includesModels, includeModels);
        store.dispose();
    }
});

test('evidence asked for after an event waits out a provider Refresh and still begins after the older read', async () => {
    const older = deferred(), post = deferred();
    const urls = [];
    const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url => {
        urls.push(url);
        if (url.includes('/refresh')) return post.promise;
        return urls.length === 2 ? older.promise : response(snapshot());
    } });
    await store.refresh();
    const read = store.refresh(); // an older discovery stays in flight across the Refresh
    const refresh = store.refreshResources(target);
    const after = store.refresh({ afterCurrent: true }); // a switch confirmed now asks for a read begun after it
    const joined = store.refresh(); // an ordinary caller still shares what is in flight
    post.resolve(response(fixture.quota)); await refresh;
    older.resolve(response(snapshot())); await read; await after; await joined;
    assert.deepEqual(urls, ['/api/claudexor/status', '/api/claudexor/status', '/api/claudexor/quota/refresh',
        '/api/claudexor/status'], 'the caller joined a read begun before its event, or an ordinary one read twice');
    assert.equal(store.includesModels, false);
    store.dispose();
});

test('a later accepted passive quota failure retires a Refresh reading; an older passive answer does not', async () => {
    const passive = quota => ({ view: 'quota', profiles: {}, quota: quota === 'ok' ? snapshot().quota : [],
        quota_absences: [], reads: { catalog: 'not_read', accounts: 'ok', quota }, read_errors: {}, timings_ms: {} });
    for (const order of ['later', 'older']) {
        const observation = deferred();
        const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url => {
            if (url.includes('/quota/refresh')) return response(fixture.quota);
            if (url.includes('view=quota')) return order === 'older' ? observation.promise : response(passive('failed'));
            return response(snapshot());
        } });
        await store.refresh();
        const older = order === 'older' ? store.observe() : null; // dispatched before the Refresh
        await store.refreshResources(target);
        assert.equal(store.resourceAction(target).resourceRead, true);
        if (older) { observation.resolve(response(passive('failed'))); await older; } else await store.observe();
        const action = store.resourceAction(target);
        assert.equal(action.resourceRead, order === 'older', order);
        assert.equal(action.refreshDone, true, 'the Refresh outcome itself stays');
        assert.equal(store.facet('quota'), order === 'older' ? 'ok' : 'failed');
        store.dispose();
    }
});

// Evidence order: a reading is superseded only by a later event about the same thing, and an event dates only what it read.
const lostStatus = { ok: false, status: 503, json: async () => ({ error: 'discovery timed out' }) };
const sibling = { harness: target.harness, profile_id: 'sibling' };
const withSibling = envelope => ({ ...envelope, snapshots: [...envelope.snapshots,
    { ...envelope.snapshots[0], subject: { ...envelope.snapshots[0].subject, subject_id: 'sibling' } }] });
const limits = (store, who) => accountRowFacts({ ...row, ...who }, store.snapshot,
    { quotaRead: store.facet('quota'), action: store.resourceAction(who) }).quota.label;

test('a lost status request retires a Refresh reading only when it began after that reading', async () => {
    for (const order of ['older', 'later']) {
        const held = deferred();
        let lose = false;
        const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url => {
            if (url.includes('/quota/refresh')) return response(fixture.quota);
            if (!lose) return response({ ...snapshot(), reads: { catalog: 'ok', accounts: 'ok', quota: 'failed' } });
            return order === 'older' ? held.promise : lostStatus;
        } });
        await store.refresh(); // an earlier failed quota facet
        lose = true;
        const older = order === 'older' ? store.refresh() : null; // dispatched before the Refresh, lost after it
        await store.refreshResources(target);
        assert.match(limits(store, target), /^Limit reached/);
        if (older) { held.resolve(lostStatus); await older; } else await store.refresh();
        assert.equal(store.error, 'discovery timed out');
        assert.equal(store.resourceAction(target).resourceRead, order === 'older', order);
        assert.match(limits(store, target), order === 'older' ? /^Limit reached/ : /^Limits not checked/, order);
        assert.equal(limits(store, sibling), 'Limits not checked', 'one account\'s reading never spoke for another');
        store.dispose();
    }
});

test('one account\'s Refresh dates neither a sibling nor the facet after a lost status request; every account\'s dates the facet', async () => {
    for (const scope of [target, null]) {
        let lose = false;
        const payload = snapshot();
        payload.quota = withSibling({ snapshots: payload.quota }).snapshots;
        const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url =>
            url.includes('/quota/refresh') ? response(scope ? fixture.quota : withSibling(fixture.quota))
                : lose ? lostStatus : response(payload) });
        await store.refresh();
        lose = true;
        await store.refresh();
        assert.deepEqual([limits(store, target), limits(store, sibling)], ['Limits not checked', 'Limits not checked']);
        await store.refreshResources(scope);
        assert.equal(store.facet('quota'), scope ? 'transport' : 'ok',
            scope ? 'one account\'s Refresh was taken for a read of the quota facet' : 'a provider read of every account is a quota read');
        assert.match(limits(store, target), /^Limit reached/);
        assert.match(limits(store, sibling), scope ? /^Limits not checked$/ : /^Limit reached/,
            'the untouched sibling was dated by another account\'s Refresh');
        assert.equal(store.facet('accounts'), 'transport', 'no quota Refresh reads the roster');
        // A status request lost after it still ages every reading it covers.
        await store.refresh();
        assert.deepEqual([limits(store, target), limits(store, sibling)], ['Limits not checked', 'Limits not checked']);
        store.dispose();
    }
});

test('a joined Refresh attempt is no new reading and takes none away; a failed one retires the reading', async () => {
    let mode = 'joined';
    const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url => {
        if (!url.includes('/quota/refresh')) return response({ ...snapshot(), reads: { catalog: 'ok', accounts: 'ok', quota: 'failed' } });
        return mode === 'failed' ? { ok: false, status: 503, json: async () => ({ error: 'engine restarting' }) }
            : response(attempt(fixture.quota, mode === 'joined'));
    } });
    const refresh = async next => { mode = next; return store.refreshResources(target); };
    await store.refresh();
    await refresh('joined');
    assert.equal(store.resourceAction(target).resourceRead, false, 'an attempt begun before this request proves nothing new');
    assert.equal(limits(store, target), 'Limits not checked');
    await refresh('own');
    await refresh('joined'); // another window's identical attempt was still in flight
    assert.equal(store.resourceAction(target).resourceRead, true, 'nothing newer failed: the own reading stands');
    assert.match(limits(store, target), /^Limit reached/);
    assert.equal(await refresh('failed'), null);
    assert.equal(store.resourceAction(target).resourceRead, false, 'its own failed attempt is a later failure about this account');
    await refresh('joined'); // clears the error line, proves nothing
    assert.equal(store.resourceAction(target).error, '');
    assert.equal(limits(store, target), 'Limits not checked', 'the failed attempt was forgotten with its error line');
    store.dispose();
});

test('failed status quota read retains resource facts with failed provenance', async () => {
    let payload = snapshot();
    const store = createClaudexorStatusStore({ storage: () => null, doc: null,
        fetchImpl: async url => response(url.includes('/quota/refresh') ? fixture.quota : payload) });
    await store.refresh();
    await store.refreshResources(target);
    assert.equal(store.resourceAction(target).resourceRead, true);
    payload = { ...snapshot(), quota: [], resources: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'failed' } };
    await store.refresh();
    assert.equal(store.resourceAction(target).resourceRead, false);
    assert.deepEqual(store.snapshot.resources, fixture.quota.resources);
    assert.equal(store.facet('quota'), 'failed');
    assert.match(accountResourcesMarkup(row, store.snapshot, {
        quotaRead: store.facet('quota'), action: store.resourceAction(target) }), /Last known · 100%/);
    store.dispose();
});

test('a full refresh preceding a queued reset cannot freshen its failed readback', async () => {
    const foreground = deferred();
    const calls = [];
    const store = createClaudexorStatusStore({ storage: () => null, doc: null, fetchImpl: async url => {
        calls.push(url);
        if (url.includes('/status')) return response(snapshot());
        return url.includes('/quota/refresh') ? foreground.promise : response(fixture.receipt);
    } });
    await store.refresh();
    const refresh = store.refreshResources();
    const reset = store.resetAccount(fixture.receipt.request, { key: 'queued-reset' });
    assert.equal(calls.length, 2);
    foreground.resolve(response(fixture.quota));
    await refresh;
    await reset;
    assert.equal(calls.at(-1), '/api/claudexor/account-resets');
    assert.equal(resourceReadGap(store.resourceAction(target)), true);
    assert.match(accountResourcesMarkup(row, store.snapshot, { action: store.resourceAction(target) }), /Last known · 100% used/);
    store.dispose();
});

test('a temporary model mark is one escaped line per model, only beside a successful account read', async () => {
    const { capabilityMarksReadFailedAt } = await import('../modules/claudexor_status_store.js');
    const now = Date.now();
    const mark = (model, state, expiresIn) => ({ harness_id: row.harness, profile_id: row.profile_id,
        requested_model: model, provider_reason: `<b>${model}</b> is not supported`, state,
        observed_at: new Date(now - 25 * 60000).toISOString(), expires_at: new Date(now + expiresIn).toISOString() });
    const payload = { ...snapshot(), profiles: { routing_evidence: { refusals: [], lastService: [], capabilities: [
        mark('gpt-6.1-sol', 'provisional', 4 * 3600000), mark('gpt-6-astra', 'probe_due', -60000),
        { ...mark('other', 'confirmed', 3600000), profile_id: 'someone-else' }] } } };
    const html = capabilityMarkup(row, payload);
    assert.equal(html.match(/data-model-capability/g).length, 2);
    assert.match(html, /Cannot serve gpt-6\.1-sol: &lt;b&gt;gpt-6\.1-sol&lt;\/b&gt; is not supported · temporary mark set 25m ago; may be retried in 4h/);
    assert.match(html, /Cannot serve gpt-6-astra: .* the next request may recheck it/);
    assert.doesNotMatch(html, /<b>/);
    // A stale roster cannot assert a current mark; a failed read is one section fact, never "no marks".
    assert.equal(capabilityMarkup(row, { ...payload, reads: { ...payload.reads, accounts: 'failed' } }), '');
    assert.equal(capabilityMarksReadFailedAt(payload), '');
    const failed = { ...snapshot(), profiles: { routing_evidence_read: { state: 'failed', observed_at: '2026-10-21T02:00:00Z' } } };
    assert.equal(capabilityMarksReadFailedAt(failed), '2026-10-21T02:00:00Z');
    assert.equal(capabilityMarkup(row, failed), '');
    assert.equal(capabilityMarksReadFailedAt({ ...failed, reads: { ...failed.reads, accounts: 'failed' } }), '');
});

test('what the engine or a provider says of an account is never a word to translate; the labels beside it are', () => {
    const said = (words) => `Quill ${words} quill@private.test`;
    const payload = { ...snapshot(), quota_absences: [{ subject: { harness: row.harness, credential_route: 'vendor_native',
        subject_id: row.profile_id }, reason: 'refresh_failed', detail: 'Settings' }],
    profiles: { routing_evidence: { capabilities: [{ harness_id: row.harness, profile_id: row.profile_id, requested_model: 'quill-model',
        provider_reason: said('refused'), observed_at: new Date(Date.now() - 25 * 60_000).toISOString() }] } } };
    payload.quota[0].constraints[0].applies_to_models = ['quill-model'];
    const [resource] = payload.resources;
    resource.spending.value[0].reason = said('spent');
    resource.balances.last_error = said('balance');
    const [offer] = resource.resets.value;
    Object.assign(offer, { reason: said('offer'), weekly_limit_applies: true });
    const action = { error: said('no answer'), activity: 'refresh', receipt: { detail: said('receipt'), readback: { detail: said('readback') } } };
    const { page, asked } = overlaid(() => accountResourcesMarkup({ ...row, identity: { plan: 'quill_plan' } }, payload, { action })
        + capabilityMarkup(row, payload));
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    const notes = page.querySelectorAll('.resource-age').map((node) => node.textContent);
    assert.ok(notes.includes('Settings') && !notes.includes('Настройки'), 'the engine\'s own words are said as they came');
    for (const key of ['Resources', 'Showing last-known values. Other accounts are unchanged.', 'Applies to {models}',
        'Restores the five-hour and weekly included limits. Weekly limits still apply.',
        'Cannot serve {model} \u00b7 temporary mark set {when}; {retry}', '{n}m ago', 'the next request may recheck it', 'Plan id']) {
        assert.ok(asked.includes(key), `${key} is asked for`);
    }
});

const attempt = (envelope, reused = false) => ({ ...envelope, refresh_attempt: {
    started_at: '2026-10-09T11:00:00Z', completed_at: '2026-10-09T11:01:00Z', reused,
} });

test('a joined full refresh attempt cannot retire failed reset readback, including remount', async () => {
    const values = new Map();
    const storage = () => ({ getItem: key => values.get(key), setItem: (key, value) => values.set(key, value) });
    const old = atTime('2026-10-09T11:00:00Z', 1, 1);
    const calls = [];
    let store = createClaudexorStatusStore({ storage, doc: null, fetchImpl: async url => {
        calls.push(url);
        return response(url.includes('/status') ? snapshot()
            : url.includes('/quota/refresh') ? attempt(old, calls.length > 2) : fixture.receipt);
    } });
    try {
        await store.refresh();
        await store.refreshResources();
        await store.resetAccount(fixture.receipt.request, { key: 'post-refresh-reset' });
        assert.equal(resourceReadGap(store.resourceAction(target)), true);
        await store.refreshResources();
        assert.equal(resourceReadGap(store.resourceAction(target)), true, 'a joined attempt is not a new provider read');
        assert.equal(JSON.parse(values.get('ouroboros.account-reset-requests'))[0].key, 'post-refresh-reset');
        store.dispose();
        store = createClaudexorStatusStore({ storage, doc: null, fetchImpl: async url =>
            response(url.includes('/status') ? snapshot() : attempt(old, true)) });
        await store.refresh();
        await store.refreshResources();
        assert.equal(resourceReadGap(store.resourceAction(target)), true, 'saved readback duty survives a fresh client');
    } finally { store.dispose(); }
});

for (const absent of [false, true]) {
    test(`a joined full refresh retains newer exact-account observations and scope (${absent})`, async () => {
        const old = atTime('2026-10-09T11:00:00Z', 1, 1);
        const newer = atTime('2026-10-09T12:00:00Z', 0.2, 0);
        const scope = { model: 'new-model', requestKind: 'text', basis: 'quota_block' };
        newer.availability_scope = scope;
        if (absent) {
            newer.absences = [{ subject: newer.snapshots[0].subject, observed_at: '2026-10-09T12:00:00Z', reason: 'unavailable' }];
            newer.snapshots = [];
        }
        const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async (url, init) =>
            response(url.includes('/status') ? snapshot() : JSON.parse(init.body).target ? attempt(newer) : attempt(old, true)) });
        try {
            await store.refresh();
            await store.refreshResources(target);
            const held = structuredClone(store.snapshot);
            await store.refreshResources();
            assert.deepEqual(store.snapshot, held);
        } finally { store.dispose(); }
    });
}

test('a joined refresh does not fence a passive observation already in flight', async () => {
    const held = deferred();
    const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async url =>
        url.includes('view=quota') ? held.promise : response(url.includes('/status') ? snapshot() : attempt(fixture.quota, true)) });
    try {
        await store.refresh();
        const reading = store.observe();
        await store.refreshResources();
        const incoming = { ...snapshot(), view: 'quota' };
        incoming.quota[0].observed_at = '2026-10-09T13:00:00Z';
        incoming.quota[0].constraints[0].used_ratio = 0.1;
        held.resolve(response(incoming));
        await reading;
        assert.equal(store.snapshot.quota[0].constraints[0].used_ratio, 0.1);
    } finally { store.dispose(); }
});

test('depletion ages a balance even on tied clocks; neither cached status nor an old receipt freshens it', async () => {
    const initial = snapshot();
    const balanceOf = payload => payload.resources.find(item => item.target.profile_id === target.profile_id).balances;
    const balance = balanceOf(initial);
    Object.assign(balance, { freshness: 'fresh', last_attempt_at: balance.observed_at, last_error: null });
    const depleted = structuredClone(initial);
    balanceOf(depleted).freshness = 'stale';
    const priorReceipt = { ...fixture.receipt, resources: { ...fixture.quota, resources: initial.resources } };
    let status = initial;
    const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async url => {
        if (url.includes('/account-resets')) return response(priorReceipt);
        return response(url.includes('view=quota') ? { ...status, view: 'quota' } : status);
    } });
    const shown = () => balanceOf(store.snapshot);
    const aged = { ...balance, freshness: 'stale' };
    try {
        await store.refresh();
        assert.deepEqual(shown(), balance);
        status = depleted;
        await store.observe();
        assert.deepEqual(shown(), aged, 'the only changed field is freshness');
        status = initial;
        await store.observe();
        assert.deepEqual(shown(), aged, 'a later poll can carry the earlier fact');
        await store.resetAccount(fixture.receipt.request, { key: 'prior-to-depletion' });
        assert.equal(store.resourceAction(target).receipt.id, fixture.receipt.id, 'the old receipt landed');
        assert.deepEqual(shown(), aged);
        status = structuredClone(initial);
        Object.assign(balanceOf(status), { observed_at: '2099-01-01T00:00:00Z', last_attempt_at: '2099-01-01T00:00:00Z' });
        await store.observe();
        assert.equal(shown().freshness, 'fresh', 'new positive provider evidence is not suppressed');
    } finally { store.dispose(); }
});

test('a new full attempt acknowledges only post-reset fresh observations for the addressed account', async () => {
    let envelope = attempt(atTime('2026-10-09T11:00:00Z', 1, 1));
    const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async url =>
        response(url.includes('/status') ? snapshot() : url.includes('/quota/refresh') ? envelope : fixture.receipt) });
    try {
        await store.refresh();
        await store.resetAccount(fixture.receipt.request, { key: 'clocked-readback' });
        for (const candidate of [
            envelope,
            { ...attempt(atTime('2026-10-09T13:00:00Z', 0.1, 0)), snapshots: [], resources: [], absences: [] },
            { ...attempt(atTime('2026-10-09T13:00:00Z', 0.1, 0)), snapshots: [] },
        ]) {
            envelope = candidate;
            await store.refreshResources();
            assert.equal(resourceReadGap(store.resourceAction(target)), true);
        }
        envelope = attempt(atTime('2026-10-09T13:00:00Z', 0.1, 0));
        envelope.refresh_attempt.started_at = '2026-10-09T12:30:00Z';
        envelope.refresh_attempt.completed_at = '2026-10-09T13:00:00Z';
        envelope.resources[0].resets.freshness = 'stale';
        await store.refreshResources();
        assert.equal(resourceReadGap(store.resourceAction(target)), true, 'quota success does not refresh remaining resets');
        envelope.resources[0].resets.freshness = 'fresh';
        await store.refreshResources();
        assert.equal(resourceReadGap(store.resourceAction(target)), false);
        assert.equal(store.resourceAction(target).key, 'clocked-readback');
        assert.equal(store.resourceAction(target).receipt.outcome, 'reset');
    } finally { store.dispose(); }
});

for (const exact of [true, false]) {
    test(`a later failed resource attempt does not promote its older retained value (${exact})`, () => {
        const held = { ...snapshot(), resources: atTime('2026-10-09T12:00:00Z', 0.2, 0).resources };
        const incoming = atTime('2026-10-09T11:00:00Z', 0.9, 1);
        incoming.resources[0].resets.last_attempt_at = '2026-10-09T13:00:00Z';
        incoming.resources[0].resets.last_error = 'reset_read_failed';
        incoming.resources[0].resets.freshness = 'stale';
        const merged = mergeAccountResources(held, incoming, exact ? target : null);
        assert.equal(merged.resources[0].resets.value[0].available_count, 0);
        assert.equal(merged.resources[0].resets.observed_at, '2026-10-09T12:00:00Z');
        assert.equal(merged.resources[0].resets.last_attempt_at, '2026-10-09T13:00:00Z');
        assert.equal(merged.resources[0].resets.last_error, 'reset_read_failed');
        assert.equal(merged.resources[0].resets.freshness, 'stale');
    });
}

const financialFacets = ['balances', 'spending', 'resets'];
const financialGap = (at, error, observedAt = at) => {
    const envelope = atTime(at, 1, 0);
    for (const name of financialFacets) Object.assign(envelope.resources[0][name], {
        value: null, observed_at: observedAt, freshness: 'unknown', last_attempt_at: at, last_error: error,
    });
    return envelope;
};

test('dated financial absences name each facet without calling an answered check a failure', t => {
    const now = Date.parse('2026-10-09T14:00:00Z');
    const clock = t.mock.method(Date, 'now', () => now);
    try {
        const held = { ...snapshot(), resources: atTime('2026-10-09T12:00:00Z', 1, 1).resources };
        const unknown = financialGap('2026-10-09T13:59:00Z', 'payer_unconfirmed');
        const { spending, resets } = unknown.resources[0];
        Object.assign(spending, { last_error: 'not_reported_for_confirmed_payer',
            observed_at: '2026-10-09T13:55:00Z', last_attempt_at: '2026-10-09T13:55:00Z' });
        resets.last_error = null; // Legacy unknown without a classified reason.
        const snapshotWithAbsence = mergeAccountResources(held, unknown, target);
        const [normal, details] = accountResourcesMarkup(row, snapshotWithAbsence).split('<details');
        assert.match(normal, /Balance: payer not confirmed · checked just now/);
        assert.match(normal, /Spending: not reported for this payer · checked 5m ago/);
        assert.match(normal, /Resets: not reported · checked just now/);
        assert.doesNotMatch(normal, /Last check failed|24\.60 USD|Extra usage|data-resource-reset=/);
        assert.match(details, /2026-10-09T13:59:00Z · payer_unconfirmed/);
        assert.match(details, /2026-10-09T13:55:00Z · not_reported_for_confirmed_payer/);
        assert.match(accountResourcesMarkup(row, snapshotWithAbsence, { quotaRead: 'transport' }),
            /Balance: payer not confirmed · Last known · checked just now/);

        const failure = financialGap('2026-10-09T13:57:00Z', 'network_timeout', '2026-10-09T13:55:00Z');
        failure.resources[0] = { target, spending: failure.resources[0].spending };
        const afterFailure = mergeAccountResources(snapshotWithAbsence, failure, target);
        const [failed, failedDetails] = accountResourcesMarkup(row, afterFailure).split('<details');
        assert.match(failed, /Spending: not reported · checked 5m ago · Last check failed · attempted 3m ago/);
        assert.match(failed, /Balance: payer not confirmed · checked just now/);
        assert.doesNotMatch(failed, /not reported for this payer|24\.60 USD|Extra usage|data-resource-reset=/);
        assert.match(failedDetails, /2026-10-09T13:55:00Z · network_timeout/);
    } finally { clock.mock.restore(); }
});

test('payer invalidation orders financial values, unlike a transient read failure', () => {
    const old = atTime('2026-10-09T12:00:00Z', 1, 1);
    const lost = financialGap('2026-10-09T13:00:00Z', 'payer_unconfirmed');
    const failed = financialGap('2026-10-09T14:00:00Z', 'network_timeout', '2026-10-09T13:00:00Z');
    // When the payer is unchanged the engine retains its observed value on a failed poll.
    const retained = structuredClone(old);
    Object.assign(retained.resources[0].balances, { freshness: 'stale', last_attempt_at: failed.resources[0].balances.last_attempt_at,
        last_error: 'network_timeout' });
    const confirmed = atTime('2026-10-09T15:00:00Z', 1, 2);
    for (const subject of [target, null]) {
        let held = { ...snapshot(), resources: old.resources };
        const read = envelope => { held = mergeAccountResources(held, envelope, subject); };
        const facet = name => held.resources[0][name];
        read(retained);
        assert.equal(facet('balances').value[0].amount, old.resources[0].balances.value[0].amount);
        assert.equal(facet('balances').last_error, 'network_timeout');
        read(lost); // newer value evidence than the old balance, despite the failed later attempt
        for (const envelope of [old, atTime('2026-10-09T13:00:00Z', 1, 1)]) {
            read(envelope);
            for (const name of financialFacets) {
                assert.equal(facet(name).value, null, name);
                assert.equal(facet(name).observed_at, lost.resources[0][name].observed_at, name);
            }
            const html = accountResourcesMarkup(row, held);
            assert.doesNotMatch(html, /24\.60 USD|Extra usage|data-resource-reset=/);
            assert.match(html, /100% used/);
        }
        read(failed); // the engine retained the null, but its latest error is no longer payer_unconfirmed
        read(old);
        for (const name of financialFacets) assert.deepEqual(facet(name), failed.resources[0][name], name);
        const newerValue = atTime('2026-10-09T13:30:00Z', 0.2, 2);
        read(newerValue); // the 14:00 failed poll does not outrank a successful 13:30 reading
        for (const name of financialFacets) {
            assert.deepEqual(facet(name).value, newerValue.resources[0][name].value, name);
            assert.equal(facet(name).observed_at, newerValue.resources[0][name].observed_at, name);
        }
        read(confirmed);
        read(failed); // an older invalidation cannot undo a newer confirmed value
        for (const name of financialFacets) assert.deepEqual(facet(name), confirmed.resources[0][name], name);
    }
});

test('an undated legacy network miss is not a successful financial observation', () => {
    const old = atTime('2026-10-09T12:00:00Z', 1, 1);
    const held = { ...snapshot(), resources: old.resources };
    const miss = financialGap('2026-10-09T13:00:00Z', 'network_timeout', null);
    const merged = mergeAccountResources(held, miss, target);
    for (const name of financialFacets) {
        assert.deepEqual(merged.resources[0][name].value, old.resources[0][name].value, name);
        assert.equal(merged.resources[0][name].last_error, 'network_timeout', name);
    }
    const legacy = financialGap('2026-10-09T13:00:00Z', 'payer_unconfirmed', null);
    assert.equal(mergeAccountResources(held, legacy, target).resources[0].balances.value, null);
});

test('payer invalidation survives both a late passive reply and a later read of cached facts', async () => {
    const old = atTime('2026-10-09T12:00:00Z', 1, 1);
    // This browser never saw payer_unconfirmed; its first refresh sees the already cleared engine facet.
    const lost = financialGap('2026-10-09T13:30:00Z', 'network_timeout', '2026-10-09T13:00:00Z');
    const confirmed = atTime('2026-10-09T15:00:00Z', 1, 2);
    const late = deferred();
    const status = envelope => ({ ...snapshot(), quota: envelope.snapshots, resources: envelope.resources });
    let current = old, passive = late.promise, refresh = response(lost);
    const store = createClaudexorStatusStore({ doc: null, storage: () => null, fetchImpl: async url =>
        url.includes('view=quota') ? passive : url.includes('/status') ? response(status(current)) : refresh });
    try {
        await store.refresh();
        const outstanding = store.observe();
        await store.refreshResources(target);
        late.resolve(response({ ...status(old), view: 'quota' }));
        await outstanding;
        const unreported = financialGap('2026-10-09T14:00:00Z', 'not_reported_for_confirmed_payer');
        passive = response({ ...status(unreported), view: 'quota' });
        await store.observe();
        passive = response({ ...status(old), view: 'quota' });
        await store.observe();
        await store.refresh();
        for (const name of financialFacets) assert.deepEqual(store.snapshot.resources[0][name], unreported.resources[0][name], name);
        current = confirmed;
        await store.refresh();
        for (const name of financialFacets) assert.deepEqual(store.snapshot.resources[0][name], confirmed.resources[0][name], name);
        refresh = { ok: false, status: 503, json: async () => ({ error: 'Network unavailable' }) };
        await store.refreshResources(target);
        assert.equal(store.resourceAction(target).error, 'Network unavailable');
        assert.deepEqual(store.snapshot.resources[0].balances, confirmed.resources[0].balances);
    } finally { store.dispose(); }
});
