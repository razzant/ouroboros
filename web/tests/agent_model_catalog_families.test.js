// Settings → Agents: a session catalog read that comes short after a successful family read. Native last-known
// models stay suggestions and a saved family stays as saved, but an earlier read's `modelFamilies` never offer a
// family or levels as current; another good read offers them again. Synthetic fixture; nothing reaches an engine.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { createAgentModelCatalog } from '../modules/agent_model_catalog.js';
import {
    ROUTE_KIND_AGENT_SESSION, accountScopedModelCatalog, sessionModelFamilies, sessionModelMatches, sessionModelOptions,
} from '../modules/route_editor_primitives.js';

const envelope = JSON.parse(readFileSync(new URL('./fixtures/model_families_catalog.json', import.meta.url)));
const FAMILY = 'family/gemini-4-neon';

function row(catalog = envelope, declaration = 'declared') {
    const models = catalog.accounts.flatMap((account) => (account.catalog?.models || [])
        .map((model) => ({ ...model, credential_profile_id: account.credentialProfileId })));
    return { id: 'agy', models, model_catalog: structuredClone(catalog), model_families: declaration };
}
const ok = (session = row()) => ({ read_state: 'ok', items: [], model_sources: [], errors: [], session_catalog: session });
const failedOlder = () => ({ items: [], model_sources: [], errors: [{ provider_id: 'claudexor', harness_id: 'agy',
    code: 'profile_catalog_unsupported', error: 'This engine cannot list models for a pinned agent account.' }],
    session_catalog: { id: 'agy', models: [], models_error: 'profile_catalog_unsupported', model_families: 'undeclared' } });

function editor(t, answers) {
    const fetch = globalThis.fetch;
    globalThis.fetch = async () => {
        const next = answers.shift();
        if (next instanceof Error) throw next;
        return { ok: true, status: 200, json: async () => structuredClone(next) };
    };
    t.after(() => { globalThis.fetch = fetch; });
    const agent = { subagent_id: 'neon', route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: `agy=${FAMILY}`,
        credential_profile_id: 'personal' } };
    const catalog = createAgentModelCatalog({ state: { providers: [], modelSources: [] }, saved: true, rows: () => [agent],
        apiCatalogAllowed: () => true, supportsScopes: () => true, changed() {}, adoptSources() {} });
    // As subagents_settings.js `state.sessionCatalog` hands the chooser and status: the passive status row (the
    // last successful family read) under the scoped read.
    const passive = row();
    const shown = () => {
        const selected = catalog.session(agent);
        return { ...passive, ...selected, model_catalog: selected.model_catalog, models_error: selected.models_error };
    };
    const read = async () => { await catalog.read(agent, true); await new Promise((resolve) => setTimeout(resolve, 0)); };
    return { read, shown };
}

function observe(harness) {
    const offer = sessionModelFamilies(harness, 'personal');
    const options = sessionModelOptions(accountScopedModelCatalog(harness, 'personal'), FAMILY, { pin: 'personal' });
    return { state: offer.state, families: offer.families.map((family) => `${family.selector}:${family.levels.join('|')}`),
        matches: sessionModelMatches(harness, FAMILY, { pin: 'personal' }).length,
        saved: options.filter((option) => option.value === FAMILY).map((option) => option.label),
        native: options.filter((option) => option.value && !option.value.startsWith('family/')).map((option) => option.value) };
}

const NATIVE = ['gemini-4-neon-low', 'gemini-4-neon-high', 'gemini-4-orchestrator'];

test('an older engine answering after a family read: needs a newer Claudexor, native suggestions kept', async (t) => {
    const { read, shown } = editor(t, [ok(), failedOlder()]);
    await read();
    assert.deepEqual(observe(shown()), { state: 'offered', families: [`${FAMILY}:low|high`], matches: 1,
        saved: ['Gemini 4 Neon'], native: NATIVE });
    await read();
    assert.deepEqual(observe(shown()), { state: 'unsupported', families: [], matches: 0,
        saved: [`${FAMILY} (model families need a newer Claudexor)`], native: NATIVE });
    assert.equal(shown().models_error, 'profile_catalog_unsupported');
});

test('a transport gap after a family read: not checked, the earlier declaration is no answer, recovery offers again',
    async (t) => {
        const { read, shown } = editor(t, [ok(), new Error('connection reset'), ok()]);
        await read();
        await read();
        const gap = shown();
        assert.equal(gap.model_families, 'unread', 'a gap says nothing of the declaration, the passive row neither');
        assert.match(gap.models_error, /connection reset/);
        assert.deepEqual(observe(gap), { state: 'unread', families: [], matches: 0,
            saved: [`${FAMILY} (not checked)`], native: NATIVE });
        await read();
        assert.deepEqual(observe(shown()), { state: 'offered', families: [`${FAMILY}:low|high`], matches: 1,
            saved: ['Gemini 4 Neon'], native: NATIVE });
    });

test('a partial read after a family read: the unread account offers no earlier family, its native models stay',
    async (t) => {
        const partial = structuredClone(envelope);
        partial.partial = true;
        partial.accounts[0] = { ...partial.accounts[0], catalog: null, availability: 'unavailable',
            problem: { code: 'catalog_unavailable', message: 'Account model list could not be read' } };
        const { read, shown } = editor(t, [ok(), { ...ok(row(partial)), read_state: 'partial', partial: true }]);
        await read();
        await read();
        const harness = shown();
        assert.equal(sessionModelFamilies(harness).state, 'offered', '`work` answered with its own (empty) list');
        assert.deepEqual(sessionModelFamilies(harness).families, []);
        assert.deepEqual(observe(harness), { state: 'unread', families: [], matches: 0,
            saved: [`${FAMILY} (not checked)`], native: NATIVE });
    });

test('a sibling account whose nested catalog is not an object is no family evidence through a gap and recovery',
    async (t) => {
        const mixed = structuredClone(envelope);
        mixed.accounts[1] = { ...mixed.accounts[1], catalog: 'unreadable' };  // the gateway forwards the envelope whole
        const { read, shown } = editor(t, [ok(row(mixed)), new Error('connection reset'), ok(row(mixed))]);
        await read();
        assert.deepEqual(observe(shown()), { state: 'offered', families: [`${FAMILY}:low|high`], matches: 1,
            saved: ['Gemini 4 Neon'], native: NATIVE });
        await read();
        assert.deepEqual(observe(shown()), { state: 'unread', families: [], matches: 0,
            saved: [`${FAMILY} (not checked)`], native: NATIVE });
        assert.equal(shown().model_catalog.accounts[1].catalog, 'unreadable', 'kept as it came, never read as families');
        await read();
        assert.deepEqual(observe(shown()), { state: 'offered', families: [`${FAMILY}:low|high`], matches: 1,
            saved: ['Gemini 4 Neon'], native: NATIVE });
    });
