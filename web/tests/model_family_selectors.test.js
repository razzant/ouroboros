// Settings → Agents/Reviewers, a model chosen apart from its effort (Claudexor's `family/<key>` selector, owner
// decision 2026-12-03 for Antigravity and Cursor). The page offers a family only where the engine published it on
// an account catalog, saves the selector as the row's model with the row's own effort facet (Auto inherits, a
// level pins), reopens legacy level-in-the-name rows unchanged, and says why a saved family cannot run here.
// The fixture is synthetic, shaped by the engine candidate's contract; nothing here resolves a family. The row's
// effort facet with a family (Auto inherits, a pin, save and reopen) lives with the facet: agents_effort_facet.test.js.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import {
    ROUTE_KIND_AGENT_SESSION, accountScopedModelCatalog, compoundSessionEffort, compoundSessionEffortConflict,
    familyLevelsText, isModelFamilySelector, modelFamilySelectorError, sessionModelFamilies, sessionModelOptions,
} from '../modules/route_editor_primitives.js';
import { rowMeta, rowStatus, sessionRouteVerdict } from '../modules/subagent_status_primitives.js';
import { createAgentModelCatalog } from '../modules/agent_model_catalog.js';
import { applyPayload, setMissTransport } from '../modules/i18n.js';
import { validateAvailableSubagentsSetting } from '../modules/subagents_settings.js';

const envelope = JSON.parse(readFileSync(new URL('./fixtures/model_families_catalog.json', import.meta.url)));
// `declaration` is the row's `model_families`: what the engine's operation catalog said (claudexor_metadata).
function agy(catalog = envelope, declaration = 'declared') {
    const models = catalog.accounts.flatMap((account) => (account.catalog?.models || [])
        .map((model) => ({ ...model, credential_profile_id: account.credentialProfileId })));
    return { id: 'agy', enabled: true, status: 'ok', models, model_catalog: structuredClone(catalog),
        ...(declaration ? { model_families: declaration } : {}) };
}
function withoutFamilies() {
    const old = structuredClone(envelope);
    for (const account of old.accounts) delete account.catalog.modelFamilies;  // an engine that predates selectors
    return old;
}
function snapshotFor(harness) {
    const snapshot = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url))).status;
    snapshot.harnesses = [harness];
    snapshot.profiles.profiles.forEach((row) => { row.profile.harness_id = 'agy'; });
    snapshot.quota = [];
    return snapshot;
}
const familyRow = (extra = {}) => ({ subagent_id: 'neon', recommended_use: 'Review.', access: 'full',
    route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'agy=family/gemini-4-neon', ...extra.route }, ...extra.row });

test('a family selector names no level, whatever its key holds; legacy level-in-the-name stays as it was', () => {
    assert.equal(isModelFamilySelector('family/gemini-4-neon'), true);
    assert.equal(compoundSessionEffort('agy=family/gemini-4-neon'), '');
    assert.equal(compoundSessionEffort('cursor=family/grok-4.7-ultra'), '', 'a tier-looking word in a key is no pin');
    assert.equal(compoundSessionEffortConflict('cursor=family/grok-4.7-ultra', 'low'), '');
    assert.equal(compoundSessionEffort('agy=gemini-4-neon-high'), 'high', 'an exact native pin keeps its detector');
    assert.equal(compoundSessionEffort('cursor=grok-4.7-xhigh-fast'), 'xhigh');
    assert.equal(modelFamilySelectorError('family/'),
        'names model “family/”, which is not a family selector (family/<key> without whitespace)');
    assert.equal(modelFamilySelectorError('family/gemini-4-neon'), '');
    assert.equal(modelFamilySelectorError('gemini-4-neon-high'), '');
    // The engine's reading: the namespace after trimStart, with ECMAScript whitespace (U+FEFF too). Such a selector
    // is refused, at its edges too, exactly as route_spec refuses it: never saved, never silently trimmed.
    assert.equal(isModelFamilySelector('\ufefffamily/gemini-4-neon'), true);
    assert.equal(isModelFamilySelector('\u3000family/gemini-4-neon'), true);
    assert.notEqual(modelFamilySelectorError('\ufefffamily/gemini-4-neon'), '');
    assert.notEqual(modelFamilySelectorError('family/gemini-4-neon\u2028'), '');
    assert.notEqual(modelFamilySelectorError('family/a\u3000b'), '');
    assert.equal(isModelFamilySelector('gemini-4-neon-high'), false);
    // Selectors are an agent-session contract: a raw Claudexor API model keeps the name's level.
    assert.equal(compoundSessionEffort('claudexor::cursor=family/grok-4.7-high'), 'high');
    assert.equal(compoundSessionEffort('claudexor::agy=family/gemini-4-neon'), '');
});

test('families come from the engine catalog only: offered, empty, undeclared and unread are four different answers', () => {
    const all = sessionModelFamilies(agy());
    assert.equal(all.state, 'offered');
    assert.deepEqual(all.families.map(({ selector, name, levels, everywhere }) => ({ selector, name, levels, everywhere })),
        [{ selector: 'family/gemini-4-neon', name: 'Gemini 4 Neon', levels: ['low', 'high'], everywhere: false }]);
    const work = sessionModelFamilies(agy(), 'work');
    assert.deepEqual([work.state, work.families], ['offered', []], 'an advertised empty list offers no family');
    assert.equal(sessionModelFamilies(agy(withoutFamilies(), 'undeclared')).state, 'unsupported');
    assert.equal(sessionModelFamilies(agy(withoutFamilies(), 'declared')).state, 'unread',
        'a declaring engine whose accounts answered without the field says nothing about families');
    assert.equal(sessionModelFamilies(agy(withoutFamilies(), 'unread')).state, 'unread',
        'operations unread: a native Auto catalog loaded, families were never asked');
    assert.equal(sessionModelFamilies(agy(withoutFamilies(), '')).state, 'unread');
    const unread = structuredClone(envelope);
    unread.accounts.forEach((account) => { account.catalog = null; });
    assert.equal(sessionModelFamilies(agy(unread)).state, 'unread');
    assert.equal(sessionModelFamilies({ id: 'agy', models: [{ id: 'gemini-4-neon-high' }] }).state, 'unread',
        'a legacy catalog without accounts proves nothing and the page never derives families from ids');
});

test('the chooser offers the family first and keeps every exact variant for an intentional pin', () => {
    const options = sessionModelOptions(accountScopedModelCatalog(agy(), 'personal'), '', { pin: 'personal' });
    assert.deepEqual(options.map((option) => option.value),
        ['', 'family/gemini-4-neon', 'gemini-4-neon-low', 'gemini-4-neon-high', 'gemini-4-orchestrator']);
    assert.deepEqual(options[1], { value: 'family/gemini-4-neon', label: 'Gemini 4 Neon', meta: 'effort: low · high' });
    assert.deepEqual(sessionModelOptions(accountScopedModelCatalog(agy(), 'work'), '', { pin: 'work' }).map((o) => o.value),
        ['', 'gemini-4-orchestrator'], 'another account’s family is not offered on a pinned account');
    const legacy = sessionModelOptions(accountScopedModelCatalog(agy(), 'personal'), 'gemini-4-neon-high', { pin: 'personal' });
    assert.equal(legacy.filter((option) => option.value === 'gemini-4-neon-high').length, 1, 'a saved exact pin reopens as itself');
    const old = sessionModelOptions(accountScopedModelCatalog(agy(withoutFamilies(), 'undeclared')), 'family/gemini-4-neon');
    assert.deepEqual(old.at(-1), { value: 'family/gemini-4-neon', custom: true,
        label: 'family/gemini-4-neon (model families need a newer Claudexor)' });
    assert.equal(old.filter((option) => isModelFamilySelector(option.value)).length, 1, 'kept as saved, never another model');
    const unread = sessionModelOptions(accountScopedModelCatalog(agy(withoutFamilies(), 'unread')), 'family/gemini-4-neon');
    assert.deepEqual(unread.at(-1), { value: 'family/gemini-4-neon', custom: true, label: 'family/gemini-4-neon (not checked)' });
});

test('availability: a listed family is not "unavailable", an absent one says where it falls short', () => {
    const state = (harness) => ({ snapshot: snapshotFor(harness), catalogKnown: true, accountsKnown: true, quotaKnown: false });
    const offered = state(agy());
    const auto = sessionRouteVerdict(familyRow(), offered);
    assert.notEqual(auto.label, 'Unavailable', auto.text);
    const pinnedHere = sessionRouteVerdict(familyRow({ route: { credential_profile_id: 'personal' } }), offered);
    assert.notEqual(pinnedHere.label, 'Unavailable', pinnedHere.text);
    const pinnedThere = sessionRouteVerdict(familyRow({ route: { credential_profile_id: 'work' } }), offered);
    assert.equal(pinnedThere.label, 'Unavailable');
    assert.match(pinnedThere.text, / · family\/gemini-4-neon is not listed by pinned account work now/);
    const old = sessionRouteVerdict(familyRow(), state(agy(withoutFamilies(), 'undeclared')));
    assert.equal(old.label, 'Unavailable');
    assert.match(old.text, /family\/gemini-4-neon: model families need a newer Claudexor/);
    // Operations unread while the native Auto catalog loaded: not checked, never "absent on every account".
    const unread = sessionRouteVerdict(familyRow(), state(agy(withoutFamilies(), 'unread')));
    assert.equal(unread.label, 'Not checked', unread.text);
    assert.doesNotMatch(unread.text, /not listed|newer Claudexor|model family/);
    assert.match(unread.text, / · family\/gemini-4-neon: model list not read · reopen this page to read again$/);
    const meta = { ...offered, setting: { items: [familyRow()] } };
    assert.equal(rowMeta(familyRow(), meta, []).text,
        'Listed levels: low, high · not on every account');
    assert.equal(familyLevelsText({ levels: ['high'], everywhere: true }), 'Listed level: high only');
});

// Two accounts, two kinds of answer (the engine's own projection): `personal` reads its live catalog with families,
// `work` answers a manifest catalog with no `modelFamilies` field, so `partial` stays false and `work` is unknown.
function mixed(personalFamilies) {
    const catalog = structuredClone(envelope);
    const [personal, work] = catalog.accounts;
    personal.catalog.modelFamilies = personalFamilies;
    work.catalog = { ...work.catalog, source: 'manifest', provenance: 'manifest' };
    delete work.catalog.modelFamilies;
    return catalog;
}
const carbon = [{ selector: 'family/gemini-4-carbon', label: 'Gemini 4 Carbon', effortLevels: ['high'],
    members: [{ effort: 'high', id: 'gemini-4-carbon-high' }] }];

test('mixed account answers: an offer stays usable, an absence is asserted only where every account answered', () => {
    const state = (catalog) => ({ snapshot: snapshotFor(agy(catalog)), catalogKnown: true, accountsKnown: true,
        quotaKnown: false });
    const absent = state(mixed(carbon));
    const offer = sessionModelFamilies(agy(mixed(carbon)));
    assert.deepEqual([offer.state, offer.complete, offer.families.map((family) => family.everywhere)],
        ['offered', false, [null]], 'carbon is on personal; work never answered about families');
    const auto = sessionRouteVerdict(familyRow(), absent);
    assert.equal(auto.label, 'Not checked', auto.text);
    assert.match(auto.text, /family\/gemini-4-neon: some accounts' lists are not read yet · reopen this page to read again$/);
    assert.doesNotMatch(auto.text, /any account|newer Claudexor/);
    assert.equal(sessionModelOptions(accountScopedModelCatalog(agy(mixed(carbon))), 'family/gemini-4-neon').at(-1).label,
        'family/gemini-4-neon (not checked)');
    const pinned = sessionRouteVerdict(familyRow({ route: { credential_profile_id: 'personal' } }), absent);
    assert.equal(pinned.label, 'Unavailable', 'the pinned account answered completely');
    assert.match(pinned.text, /is not listed by pinned account personal now/);
    // The family IS on the read account: offered, chosen, available; its levels say the rest is unknown.
    const listed = state(mixed(envelope.accounts[0].catalog.modelFamilies));
    assert.notEqual(sessionRouteVerdict(familyRow(), listed).label, 'Unavailable');
    assert.ok(sessionModelOptions(accountScopedModelCatalog(agy(mixed(envelope.accounts[0].catalog.modelFamilies))), '')
        .some((option) => option.value === 'family/gemini-4-neon'));
    assert.equal(rowMeta(familyRow(), { ...listed, setting: { items: [familyRow()] } }, []).text,
        'Listed levels: low, high · other accounts not checked');
    // Every usable account answered and none lists it: absent from the accounts Auto rotates through.
    const everyone = structuredClone(envelope);
    everyone.accounts.forEach((account) => { account.catalog.modelFamilies = carbon; });
    const none = sessionRouteVerdict(familyRow(), state(everyone));
    assert.equal(none.label, 'Unavailable');
    assert.match(none.text, /is not listed by any usable account now/);
    assert.equal(sessionModelFamilies(agy(everyone)).complete, true);
    // Only the usable account was judged: a disabled one that never answered about families is not spoken for.
    const disabledWork = state(mixed(carbon));
    disabledWork.snapshot.profiles.profiles.forEach((row) => { if (row.profile.profile_id === 'work') row.profile.enabled = false; });
    const usableOnly = sessionRouteVerdict(familyRow(), disabledWork);
    assert.equal(usableOnly.label, 'Unavailable', usableOnly.text);
    assert.match(usableOnly.text, / · family\/gemini-4-neon is not listed by any usable account now$/);
    assert.doesNotMatch(usableOnly.text, /by any account/);
});

test('Auto off the usable accounts: a family only a disabled account lists is unknown until each usable one answers', () => {
    const state = (catalog, disabled) => {
        const snapshot = snapshotFor(agy(catalog));
        snapshot.profiles.profiles.forEach((row) => { if (disabled.includes(row.profile.profile_id)) row.profile.enabled = false; });
        return { snapshot, catalogKnown: true, accountsKnown: true, quotaKnown: false };
    };
    // Neon is on `personal` (disabled); usable `work` answered a manifest catalog with no `modelFamilies`.
    const unknown = sessionRouteVerdict(familyRow(), state(mixed(envelope.accounts[0].catalog.modelFamilies), ['personal']));
    assert.equal(unknown.label, 'Not checked', unknown.text);
    assert.match(unknown.text, /family\/gemini-4-neon: some accounts' lists are not read yet · reopen this page to read again$/);
    assert.doesNotMatch(unknown.text, /no usable account|Listed level/);
    // `work` answered fully: an empty list, or another family only. Absent from every usable account: No account.
    for (const workFamilies of [[], carbon]) {
        const read = structuredClone(envelope);
        read.accounts[1].catalog.modelFamilies = workFamilies;
        const none = sessionRouteVerdict(familyRow(), state(read, ['personal']));
        assert.equal(none.label, 'No account', none.text);
        assert.match(none.text, /no usable account currently carries family\/gemini-4-neon/);
    }
    // No usable account at all keeps its own word, whatever the catalogs left unknown.
    const nobody = sessionRouteVerdict(familyRow(), state(mixed(envelope.accounts[0].catalog.modelFamilies), ['personal', 'work']));
    assert.equal(nobody.label, 'No account', nobody.text);
    assert.match(nobody.text, /no usable account currently$/);
});

test('the Model menu judges a family by the accounts its card judges: the pin, else the usable ones', () => {
    const NEON = 'family/gemini-4-neon';
    const withDisabled = (catalog, disabled) => {
        const snapshot = snapshotFor(agy(catalog));
        snapshot.profiles.profiles.forEach((row) => { if (disabled.includes(row.profile.profile_id)) row.profile.enabled = false; });
        return snapshot;
    };
    const neon = (options) => options.find((option) => option.value === NEON);
    // Only the disabled account lists Neon; the usable account has not reported families or levels.
    const silent = mixed(envelope.accounts[0].catalog.modelFamilies);
    const scoped = sessionModelOptions(accountScopedModelCatalog(agy(silent)), NEON, { snapshot: withDisabled(silent, ['personal']) });
    assert.equal(neon(scoped.filter((option) => !option.custom)), undefined);
    assert.doesNotMatch(JSON.stringify(scoped), /low · high/);
    assert.equal(scoped.at(-1).label, `${NEON} (not checked)`, 'the saved family stays, as the status says');
    assert.ok(scoped.some((option) => option.value === 'gemini-4-neon-high'), 'native variants stay choosable');
    // A usable carrier offers its own levels, never the disabled account's.
    const carried = structuredClone(envelope);
    carried.accounts[1].catalog.modelFamilies = [{ selector: NEON, label: 'Gemini 4 Neon', effortLevels: ['high'],
        members: [{ effort: 'high', id: 'gemini-4-neon-high' }] }];
    assert.equal(neon(sessionModelOptions(accountScopedModelCatalog(agy(carried)), '',
        { snapshot: withDisabled(carried, ['personal']) })).meta, 'effort: high');
    // A pin speaks for its own account, usable or not, as the effort caption does.
    assert.equal(neon(sessionModelOptions(accountScopedModelCatalog(agy(carried), 'personal'), '',
        { pin: 'personal', snapshot: withDisabled(carried, ['personal']) })).meta, 'effort: low · high');
    // The Accounts list unread (null): families are named, no account's levels are attributed.
    const unread = neon(sessionModelOptions(accountScopedModelCatalog(agy(carried)), '', { snapshot: null }));
    assert.equal(unread.label, 'Gemini 4 Neon');
    assert.equal(unread.meta, '');
    // Read with none usable, a literally empty list or every account off: Auto offers no family row, while the
    // saved family, the native variants and a pin stay.
    const empty = snapshotFor(agy(carried));
    empty.profiles.profiles = [];
    const unverified = withDisabled(carried, []);
    unverified.profiles.profiles.forEach((row) => { row.status = { ...row.status, verification: 'failed' }; });
    for (const [name, snapshot] of [['[]', empty], ['all off', withDisabled(carried, ['personal', 'work'])],
        ['unverified', unverified]]) {
        const catalog = accountScopedModelCatalog(agy(carried));
        assert.equal(neon(sessionModelOptions(catalog, '', { snapshot })), undefined, name);
        const kept = sessionModelOptions(catalog, NEON, { snapshot });
        assert.equal(kept.filter((option) => option.value === NEON).length, 1, name);
        assert.equal(neon(kept).label, `${NEON} (not checked)`, name);
        assert.doesNotMatch(JSON.stringify(kept), /low · high/, name);
        assert.ok(kept.some((option) => option.value === 'gemini-4-neon-high'), name);
        assert.ok(sessionModelOptions(catalog, 'gemini-x-typed', { snapshot }).some((option) => option.value
            === 'gemini-x-typed'), name);
    }
    assert.equal(neon(sessionModelOptions(accountScopedModelCatalog(agy(carried), 'work'), '',
        { pin: 'work', snapshot: empty })).meta, 'effort: high', 'a pin keeps its own offer');
});

test('Auto, no account lists the family: a usable account the held catalog never read is unknown, not absent', () => {
    // Both profiles are usable in the roster; the catalog the form holds was read before `work` joined it
    // (subagents_settings refreshes the roster apart from the model catalog), and `personal` lists no family.
    const state = (catalog, disabled = []) => {
        const snapshot = snapshotFor(agy(catalog));
        snapshot.profiles.profiles.forEach((row) => { if (disabled.includes(row.profile.profile_id)) row.profile.enabled = false; });
        return { snapshot, catalogKnown: true, accountsKnown: true, quotaKnown: false };
    };
    const personalOnly = (families) => {
        const catalog = structuredClone(envelope);
        catalog.accounts = catalog.accounts.slice(0, 1);
        catalog.accounts[0].catalog.modelFamilies = families;
        return catalog;
    };
    const unknown = sessionRouteVerdict(familyRow(), state(personalOnly([])));
    assert.equal(unknown.label, 'Not checked', unknown.text);
    assert.match(unknown.text, /family\/gemini-4-neon: some accounts' lists are not read yet · reopen this page to read again$/);
    assert.doesNotMatch(unknown.text, /not listed|newer Claudexor/);
    // Every usable account answered and none lists it: absent, as before (an empty list, or another family only).
    for (const families of [[], carbon]) {
        const read = structuredClone(envelope);
        read.accounts.forEach((account) => { account.catalog.modelFamilies = families; });
        const none = sessionRouteVerdict(familyRow(), state(read));
        assert.equal(none.label, 'Unavailable', none.text);
        assert.match(none.text, /is not listed by any usable account now/);
    }
    // The unread account is disabled: the usable one answered completely, so absent.
    const offUsable = sessionRouteVerdict(familyRow(), state(personalOnly([]), ['work']));
    assert.equal(offUsable.label, 'Unavailable', offUsable.text);
    // No usable account at all: the whole catalog speaks, as before.
    const nobody = sessionRouteVerdict(familyRow(), state(personalOnly([]), ['personal', 'work']));
    assert.equal(nobody.label, 'Unavailable', nobody.text);
    assert.match(nobody.text, /is not listed by any account now/);
    // A pin answers for its own account alone, unchanged: the unread one is unknown, the read one absent.
    assert.equal(sessionRouteVerdict(familyRow({ route: { credential_profile_id: 'work' } }), state(personalOnly([]))).label,
        'Not checked');
    assert.equal(sessionRouteVerdict(familyRow({ route: { credential_profile_id: 'personal' } }), state(personalOnly([]))).label,
        'Unavailable');
    // A usable account's offer stays offered while another usable one is unknown.
    const offered = sessionRouteVerdict(familyRow(), state(personalOnly(envelope.accounts[0].catalog.modelFamilies)));
    assert.ok(!['Unavailable', 'No account'].includes(offered.label), offered.text);
    // No family answer at all: a declaring engine is unknown; one that declares no families still says so.
    const silent = personalOnly([]);
    delete silent.accounts[0].catalog.modelFamilies;
    assert.equal(sessionRouteVerdict(familyRow(), state(silent)).label, 'Not checked');
    const old = sessionRouteVerdict(familyRow(), { snapshot: snapshotFor(agy(silent, 'undeclared')),
        catalogKnown: true, accountsKnown: true, quotaKnown: false });
    assert.equal(old.label, 'Unavailable', old.text);
    assert.match(old.text, /model families need a newer Claudexor/);
});

test('save validation: a well-formed family saves with or without a level; an empty key is refused', () => {
    const setting = (row) => ({ enabled: true, items: [row] });
    assert.deepEqual(validateAvailableSubagentsSetting(setting(familyRow())), []);
    assert.deepEqual(validateAvailableSubagentsSetting(setting(familyRow({ row: { effort: 'low' } }))), []);
    assert.deepEqual(validateAvailableSubagentsSetting(setting(familyRow({ route: { target_id: 'agy=family/' } }))),
        ['Subagent 1 names model “family/”, which is not a family selector (family/<key> without whitespace).']);
    // A family row beside an ordinary agent: the roster stays usable as a whole.
    const plain = { subagent_id: 'plain', recommended_use: 'Work.', access: 'readonly',
        route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'claude=claude-opus-5-5' } };
    assert.deepEqual(validateAvailableSubagentsSetting({ enabled: true, items: [familyRow(), plain] }), []);
});

// W4 residuals. A failed model read keeps what the engine's operation catalog said about families, and an unrelated
// account's unread catalog never hides a usable account's family evidence.
const highOnly = [{ selector: 'family/gemini-4-neon', label: 'Gemini 4 Neon', effortLevels: ['high'],
    members: [{ effort: 'high', id: 'gemini-4-neon-high' }] }];
function personalHighWorkUnread() {
    const catalog = structuredClone(envelope);
    catalog.accounts[0].catalog.modelFamilies = highOnly;
    catalog.accounts[1] = { ...catalog.accounts[1], catalog: null, availability: 'unavailable',
        problem: { code: 'catalog_unavailable', message: 'Account model list could not be read' } };
    return catalog;
}
const known = (harness, extra = {}) => ({ snapshot: snapshotFor(harness), catalogKnown: true, accountsKnown: true,
    quotaKnown: false, ...extra });

test('W4: a usable High-only family survives an unrelated account whose catalog was not read', () => {
    // `work` is disabled and unread: Auto rotates through `personal` alone, which answered completely.
    const state = known(agy(personalHighWorkUnread()));
    state.snapshot.profiles.profiles.forEach((row) => { if (row.profile.profile_id === 'work') row.profile.enabled = false; });
    const auto = sessionRouteVerdict(familyRow(), state);
    assert.doesNotMatch(auto.text, /model availability not checked|not listed|newer Claudexor/, auto.text);
    assert.match(auto.text, /account ready; quota not checked/);
    assert.equal(rowMeta(familyRow(), { ...state, setting: { items: [familyRow()] } }, []).text, 'Listed level: high only');
    // `work` usable but unread: the offer stands on `personal`; the unread account is said, never the whole catalog.
    const both = known(agy(personalHighWorkUnread()));
    const open = sessionRouteVerdict(familyRow(), both);
    assert.doesNotMatch(open.text, /model availability not checked|not listed/, open.text);
    assert.equal(rowMeta(familyRow(), { ...both, setting: { items: [familyRow()] } }, []).text,
        'Listed level: high only · other accounts not checked');
});

test('W4: an older engine stays "needs a newer Claudexor" through a failed pinned read', () => {
    const failed = { id: 'agy', enabled: true, status: 'ok', models: [], models_error: 'profile_catalog_unsupported',
        model_families: 'undeclared' };
    const pinned = sessionRouteVerdict(familyRow({ route: { credential_profile_id: 'personal' } }), known(failed));
    assert.equal(pinned.label, 'Unavailable', pinned.text);
    assert.match(pinned.text, /model families need a newer Claudexor/);
    // A failed read with families unread says nothing about them: not checked, never absent.
    const unread = sessionRouteVerdict(familyRow(), known({ ...failed, model_families: 'unread' }));
    assert.equal(unread.label, 'Not checked', unread.text);
    assert.doesNotMatch(unread.text, /newer Claudexor|not listed/);
});

test('W4: the session read that failed keeps the engine\'s family declaration in the page\'s merge', async (t) => {
    const fetch = globalThis.fetch;
    const failed = { read_state: 'failed', items: [], errors: [{ harness_id: 'agy', code: 'profile_catalog_unsupported',
        error: 'This engine cannot list models for a pinned agent account.' }],
        session_catalog: { id: 'agy', models: [], models_error: 'profile_catalog_unsupported', model_families: 'undeclared' } };
    globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => structuredClone(failed) });
    t.after(() => { globalThis.fetch = fetch; });
    const row = familyRow({ route: { credential_profile_id: 'personal' } });
    const catalog = createAgentModelCatalog({ state: { providers: [], modelSources: [] }, saved: true, rows: () => [row],
        apiCatalogAllowed: () => true, supportsScopes: () => true, changed() {}, adoptSources() {} });
    await catalog.read(row);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const merged = catalog.session(row);
    assert.equal(merged.models_error, 'profile_catalog_unsupported');
    assert.equal(merged.model_families, 'undeclared');
});

test('W4: a row that starts on another computer, saved or drafted, shows none of this Mac\'s family levels', () => {
    const computers = { agents: {}, new_sessions: '', engines: [{ name: 'studio', label: 'Studio' }] };
    const base = { ...known(agy()), computers };
    const here = familyRow();
    assert.equal(rowMeta(here, { ...base, setting: { items: [here] } }, []).text, 'Listed levels: low, high · not on every account');
    const saved = familyRow();
    const savedState = { ...base, computers: { ...computers, agents: { neon: 'studio' } }, setting: { items: [saved] } };
    assert.equal(rowMeta(saved, savedState, []).text, '', 'saved elsewhere: this Mac\'s catalog says nothing there');
    const drafted = { ...familyRow(), _uiComputer: 'studio' };
    const draftedState = { ...base, setting: { items: [drafted] } };
    assert.equal(rowMeta(drafted, draftedState, []).text, '', 'a drafted Computer is where Save will place it');
    assert.equal(rowStatus(drafted, draftedState).label, 'Checked at start');
    assert.match(rowStatus(drafted, draftedState).text, /^Starts on Studio/);
    // Drafted back to this Mac from a saved remote: this Mac's levels again.
    const back = { ...familyRow(), _uiComputer: 'local' };
    const backState = { ...savedState, setting: { items: [back] } };
    assert.equal(rowMeta(back, backState, []).text, 'Listed levels: low, high · not on every account');
});

test('W4: the open page says availability once; the family\'s levels stay beside effort and in the card\'s tooltip', () => {
    const state = { ...known(agy()), setting: { items: [familyRow()] } };
    const status = rowStatus(familyRow(), state);
    assert.match(status.text, /Listed levels: low, high/, 'the collapsed card\'s title keeps them');
    assert.ok(status.pageText, 'the page reads its own sentence');
    assert.doesNotMatch(status.pageText, /Listed level/);
    assert.equal(status.pageText, status.text.replace(/ · Listed levels: low, high · not on every account/, ''));
});

test('W4: the chooser\'s effort label is translated; vendor ids and level values stay as the engine wrote them', (t) => {
    setMissTransport(() => Promise.resolve({ ok: true }));
    applyPayload({ language: 'ru', english: false, revision: 1, entries: { 'effort: {levels}': { text: 'усилие: {levels}' } } });
    t.after(() => applyPayload({ language: '', english: true, revision: 0, entries: {} }));
    const family = sessionModelOptions(accountScopedModelCatalog(agy(), 'personal'), '', { pin: 'personal' })
        .find((option) => option.value === 'family/gemini-4-neon');
    assert.equal(family.meta, 'усилие: low · high');
});
