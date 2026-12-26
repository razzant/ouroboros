import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import '../modules/settings_models.js';
import { CLAUDE_MAIN_NOTE, MAIN_FOLLOW_NOTE, composeModelSource, createModelRolesEditor, inheritTargetOf,
    modelContextNote, modelSourceGroups, parseModelSource, sourceChoice, sourceFromChoice } from '../modules/model_roles.js';
import { configuredApiProviders, routeChoiceGroups } from '../modules/route_editor_primitives.js';
import { markChosenTiers, modelRoleRows as roleRows, resolveModelRoleAssignments, retainedTierOf, roleBody, setupTiers,
    tierMapKey } from '../modules/model_role_values.js';
import { settingsTitle } from '../modules/settings_home.js';
import { pendingMisses } from '../modules/i18n.js';
import { toneOf } from './helpers/button_html.js';
import { ENGLISH, RUSSIAN, markupOf, overlaid, speak } from './helpers/overlay_page.js';

const { contract } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));

test('a model role names its destination without repeating the source section, while the parent stays Models', () => {
    assert.equal(settingsTitle('models'), 'Models');
    for (const [slot, name] of [['main', 'Main model'], ['light', 'Light model'], ['vision', 'Vision model'],
        ['consciousness', 'Consciousness model'], ['websearch', 'Web search model'], ['fallback/2', 'Fallback model 2']]) {
        assert.equal(settingsTitle(`models/role/${slot}`), name);
    }
    // Vision's row is named "Vision model" on the list; its page still says "model" once.
    assert.doesNotMatch(settingsTitle('models/role/vision'), /model model/);
    assert.equal(settingsTitle('models'), 'Models');
});

test('source/model spelling is reversible and never embeds the account', () => {
    for (const value of ['google/a', 'openai::b', 'claudexor::codex=gpt-test', 'custom::x=y']) {
        const { source, model } = parseModelSource(value);
        assert.equal(composeModelSource(source, model), value);
    }
    assert.equal(composeModelSource('subscription:codex', ''), '');
    assert.equal(composeModelSource('openrouter', 'openai::owner-model'), 'openai::owner-model');
});

test('Models shows only model-capable sources and only providers with a stored key', () => {
    const providers = configuredApiProviders({ OPENAI_API_KEY: '***set***' }, contract.providerProfiles);
    const groups = modelSourceGroups({ sources: [{ id: 'codex', label: 'Codex' }], providers,
        providerProfiles: contract.providerProfiles });
    assert.deepEqual(groups[0].options.map((row) => row.value), ['subscription:codex']);
    assert.deepEqual(groups[1].options.map((row) => row.value), ['api:openai', '']);
    assert.equal(groups[1].options[0].label, 'OpenAI');
    // Every other provider is a key the owner has not added; the tail says where.
    assert.equal(groups[1].options.at(-1).disabled, true);
    assert.match(groups[1].options.at(-1).label, /Accounts/);
    // A model role cannot be delivered by an agent session, so that group is absent.
    assert.deepEqual(groups.map((group) => group.label), ['Subscriptions · models', 'API keys']);
    const saved = modelSourceGroups({ current: 'subscription:future' });
    assert.equal(saved[0].options[0].value, 'subscription:future');
    assert.match(saved[0].options[0].label, /not checked/);
    const sources = [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }];
    const sourceDescriptors = [...sources, { id: 'claude', label: 'Studio models', credentialHarness: '' }];
    const choices = (current) => modelSourceGroups({ sources, sourceDescriptors, current })[0].options;
    assert.deepEqual(choices('subscription:codex').map(({ value }) => value), ['subscription:codex']);
    assert.deepEqual(choices('subscription:claude').at(-1),
        { value: 'subscription:claude', label: 'Studio models (model) · not checked' });
});

test('Models and the route editors draw the same groups, in the same order, from one builder', () => {
    const args = { sources: [{ id: 'codex', label: 'Codex' }],
        providers: configuredApiProviders({ OPENROUTER_API_KEY: 'k' }), catalogKnown: true, accountsKnown: true };
    const shared = routeChoiceGroups({ modelSources: args.sources, providers: args.providers,
        catalogKnown: true, accountsKnown: true, includeSessions: false });
    assert.deepEqual(modelSourceGroups(args), shared);
    // "Uses Main" is the only entry a model role adds on top of the shared list.
    const inherited = modelSourceGroups({ ...args, current: 'inherit' });
    assert.deepEqual(inherited[0].options, [{ value: 'inherit', label: 'Uses Main' }]);
    assert.deepEqual(inherited.slice(1), shared);
});

test('a saved source whose key was removed stays selectable and says the key is gone', () => {
    const groups = modelSourceGroups({ current: 'anthropic',
        providers: configuredApiProviders({ OPENROUTER_API_KEY: 'k' }) });
    const api = groups.find((group) => group.label === 'API keys').options;
    assert.deepEqual(api.map((row) => row.value), ['api:openrouter', 'api:anthropic', '']);
    assert.equal(api[1].label, 'Anthropic (no key)');
    assert.ok(!api[1].disabled, 'the owner can still keep their own assignment');
});

test('the select vocabulary is shared while the stored spelling is unchanged', () => {
    for (const [source, choice] of [['openrouter', 'api:openrouter'], ['openai', 'api:openai'],
        ['subscription:codex', 'subscription:codex'], ['inherit', 'inherit']]) {
        assert.equal(sourceChoice(source), choice);
        assert.equal(sourceFromChoice(choice), source);
        assert.ok(!choice.includes('::'), choice);
    }
});

test('Models distinguishes an unread Accounts facet from a confirmed empty account set', () => {
    for (const facts of [{}, { catalogKnown: true }, { accountsKnown: true }]) {
        const groups = modelSourceGroups(facts);
        assert.doesNotMatch(groups[0].options[0].label, /connect one/i);
    }
    const noAccounts = modelSourceGroups({ catalogKnown: true, accountsKnown: true, hasConfiguredAccounts: false });
    assert.match(noAccounts[0].options[0].label, /connect one in Accounts/i);
    const empty = modelSourceGroups({ catalogKnown: true, accountsKnown: true, hasConfiguredAccounts: true });
    assert.match(empty[0].options[0].label, /No model sources listed/);
    assert.match(empty[0].options[0].label, /press Read again in Models/);
    assert.doesNotMatch(empty[0].options[0].label, /connect one in Accounts/i);
    const saved = modelSourceGroups({ current: 'subscription:owner-source' });
    assert.equal(saved[0].options[0].value, 'subscription:owner-source');
});

test('role pins and context survive a no-edit save, including identical model names', () => {
    const editor = createModelRolesEditor({ hostId: 'test', doc: () => null });
    const settings = {
        OUROBOROS_MODEL: 'claudexor::codex=gpt-test',
        OUROBOROS_MODEL_LIGHT: 'claudexor::codex=gpt-test',
        OUROBOROS_MODEL_FALLBACKS: 'claudexor::codex=gpt-second, openai::model, openai/gpt-5.6-terra',
        OUROBOROS_MODEL_ACCOUNTS: { main: 'personal', light: 'work', vision: 'work', fallback: ['reserve', '', ''], websearch: 'saved' },
        OUROBOROS_MODEL_CONTEXT_WINDOWS: { main: 1000000, fallback: [872000, 0, 0], deep_review: 250000 },
    };
    editor.load(settings, contract);
    const after = editor.collect();
    for (const [key, value] of Object.entries(settings)) assert.deepEqual(after[key], value, key);
    editor.adoptCatalog({ model_sources: [{ id: 'codex', label: 'Codex' }], items: [] });
    assert.deepEqual(editor.collect(), after, 'new discovery never rewrites the assignment');
    assert.equal(editor.validate(), '');
    editor.destroy();
});

// #3833: a proposal is taken per slot, in place. Only the named slots change; every other row keeps the draft it
// holds (an owner's Vision, a fallback list being built), so an edit in progress is never reloaded away.
test('a proposal lands only in the named slots and keeps every other row as drafted', () => {
    const editor = createModelRolesEditor({ hostId: 'test', doc: () => null });
    editor.load({
        OUROBOROS_MODEL: 'claudexor::codex=old-main',
        OUROBOROS_MODEL_LIGHT: 'claudexor::codex=old-light',
        OUROBOROS_MODEL_VISION: 'claudexor::codex=owner-vision',
        OUROBOROS_MODEL_FALLBACKS: 'claudexor::codex=keep-one, openai::keep-two',
    }, contract);
    const before = editor.collect();
    assert.equal(editor.adoptProposal({ OUROBOROS_MODEL: 'claudexor::codex=new-main', OUROBOROS_MODEL_LIGHT: 'claudexor::codex=new-light' }), true);
    const after = editor.collect();
    assert.equal(after.OUROBOROS_MODEL, 'claudexor::codex=new-main');
    assert.equal(after.OUROBOROS_MODEL_LIGHT, 'claudexor::codex=new-light');
    assert.equal(after.OUROBOROS_MODEL_VISION, before.OUROBOROS_MODEL_VISION, 'an edited role is never named, never overwritten');
    assert.equal(after.OUROBOROS_MODEL_FALLBACKS, before.OUROBOROS_MODEL_FALLBACKS, 'the fallback list being built stays');
    assert.equal(editor.adoptProposal({}), false, 'nothing named changes nothing');
    editor.destroy();
});

// Beside a kept old tier (setup's `retainedTier`, Settings' `_meta.retained_tier`) every role shows the launch map's
// tier, then the old one on Main and on a role that serves itself, at once and as its reader fills it after a Save
// (model_role_values.retainedTierOf). The roles without a new tier choice keep the old tier where it applied.
const TIERS = 'OUROBOROS_MODEL_PROCESSING_PREFERENCES';
const keptTier = (chosen = []) => ({ tier: 'fast', chosen });
const draftOf = (light, tiers = { main: 'standard' }, more = {}) => ({ OUROBOROS_MODEL: 'openai::main', OUROBOROS_MODEL_LIGHT: light,
    OUROBOROS_MODEL_FALLBACKS: '', [TIERS]: tiers, ...more });

test('a kept old tier fills Main and a role that serves itself at once, never a role picked since or a Fallback', () => {
    const tierOf = (draft, slot, chosen = []) => {
        const rows = markChosenTiers(roleRows(draft, contract.modelSlots), keptTier(chosen));
        return retainedTierOf(rows.find((row) => row.slot.slot === slot), rows, keptTier(chosen));
    };
    assert.equal(tierOf(draftOf('', {}), 'main'), 'fast', 'a Main the launch map leaves blank takes it');
    assert.equal(tierOf(draftOf(''), 'main'), '', 'the launch map comes first');
    assert.equal(tierOf(draftOf(''), 'light'), '', 'a Light following Main takes Main\'s');
    assert.equal(tierOf(draftOf('openai::own'), 'light'), 'fast', 'on its own model, before any preview answers');
    assert.equal(tierOf(draftOf('openai::own', { main: 'standard', light: '' }), 'light', ['light']), '', 'Default picked there stays');
    assert.equal(tierOf(draftOf('', {}, { OUROBOROS_MODEL_FALLBACKS: 'openai::spare' }), 'fallback'), '');
    // Summary reads the draft the same way, so it shows the tier Start keeps.
    const light = (draft, chosen = []) => resolveModelRoleAssignments(draft, contract.modelSlots, null, keptTier(chosen))
        .find((role) => role.slot === 'light');
    assert.equal(light(draftOf('openai::own')).inheritedProcessing, 'fast');
    assert.equal(light(draftOf('')).inheritedProcessing, 'standard');
    assert.equal(light(draftOf('openai::own', { main: 'standard', light: '' }), ['light']).inheritedProcessing, '');
});

// A checker a deployment manages (setup contract `managed`) keeps its policy's entry: a map holding another one there is
// refused (deployment_policy._keep_raw_entry), so no reader of the kept old tier puts it there.
test('a kept old tier never fills a checker a deployment manages: not in Summary, Start or a Settings Save', () => {
    const managed = contract.modelSlots.map((slot) => (slot.slot === 'safety' ? { ...slot, managed: true } : slot));
    const draft = draftOf('', { main: 'standard' }, { OUROBOROS_MODEL_SAFETY: 'openai::checker' });
    const shown = (slots) => resolveModelRoleAssignments(draft, slots, null, keptTier()).find((role) => role.slot === 'safety');
    assert.equal(shown(contract.modelSlots).inheritedProcessing, 'fast', 'a checker on a model the owner set serves itself');
    assert.equal(shown(managed).inheritedProcessing, '', 'a managed one shows no tier its policy does not hold');
    const retained = { tier: 'fast', launch: { main: 'standard' } };
    const start = (slots) => setupTiers(draft, slots, null, { token: 'tiers-read', base: tierMapKey(retained.launch), retained, chosen: ['main'] })[TIERS];
    assert.deepEqual(start(contract.modelSlots), { main: 'standard', safety: 'fast' });
    assert.deepEqual(start(managed), { main: 'standard' });
    // Settings: Main's pick from the read whose contract marks the checker.
    const main = contract.modelSlots.find((slot) => slot.slot === 'main');
    const pick = { slot: main, value: 'openai::main', account: '', context: 0, processing: 'economy', local: false, tierChosen: true };
    const save = (slots) => roleBody({ ...draft, _meta: { retained_tier: retained, setup_contract: { modelSlots: slots } } }, pick)[TIERS];
    assert.deepEqual(save(contract.modelSlots), { main: 'economy', safety: 'fast' });
    assert.deepEqual(save(managed), { main: 'economy' });
});

test('setup sends a tier map only once the owner chose one, always beside the read its roles were drawn from', () => {
    const token = 'tiers-read', base = tierMapKey({ main: 'standard', light: 'fast' });
    const retained = { tier: 'fast', launch: { main: 'standard' } };
    const send = (draft, chosen = [], kept = null) => setupTiers(draft, contract.modelSlots, null, { token, base, retained: kept, chosen });
    // The blanks added fallbacks pad the list with, in any order, are no choice: the map stays out, the read goes.
    const padded = draftOf('openai::own', { light: 'fast', main: 'standard', vision: '', fallback: ['', ''] });
    const { [TIERS]: _padding, ...rest } = padded;
    assert.deepEqual(send(padded), { ...rest, role_tiers_if_unchanged: token });
    // A tier a fallback carries, moved or removed with it, is one.
    const carried = tierMapKey({ main: 'standard', light: 'fast', fallback: ['fast', ''] });
    assert.notEqual(carried, tierMapKey({ main: 'standard', light: 'fast', fallback: ['', 'fast'] }));
    assert.notEqual(carried, base);
    assert.deepEqual(send(draftOf('openai::own', { main: 'standard', light: 'fast', fallback: ['fast'] }))[TIERS].fallback, ['fast']);
    // A pick, Default too, sends the map even where it equals the read. Beside a kept old tier the roles it fills
    // hold it in that map, so they keep it once the old tier retires.
    const mainPicked = send(draftOf('openai::own'), ['main'], retained);
    assert.deepEqual([mainPicked[TIERS], mainPicked.role_tiers_if_unchanged], [{ main: 'standard', light: 'fast' }, token]);
    assert.deepEqual(send(draftOf('openai::own', { main: 'standard', light: '' }), ['light'], retained)[TIERS], { main: 'standard', light: '' });
    // A bootstrap without the read (an older core): the draft goes as drafted.
    assert.deepEqual(setupTiers(padded, contract.modelSlots, null, { token: undefined, base }), padded);
});

test('a role\'s Save writes the tier map for a pick, Default too, and never for a tier it only shows', () => {
    const fresh = draftOf('openai::own', { main: 'standard', light: 'fast' });  // the reader's map: the old tier filled
    const light = contract.modelSlots.find((slot) => slot.slot === 'light');
    const entry = (changes = {}) => ({ slot: light, value: 'openai::own', account: '', context: 0, processing: '', local: false, ...changes });
    assert.deepEqual(roleBody(fresh, entry({ tierChosen: true }))[TIERS], { main: 'standard', light: '' });
    const unfilled = { ...fresh, [TIERS]: { main: 'standard' } };
    assert.deepEqual(roleBody(unfilled, entry({ tierChosen: true }))[TIERS], { main: 'standard', light: '' },
        'Default picked where the read holds no tier of the role');
    assert.ok(!(TIERS in roleBody(unfilled, entry())), 'a tier only shown writes no map');
});

test('a role over a kept old tier shows the tier its route takes before Save, both ways; a pick there, Default too, is the owner\'s', async (t) => {
    const retained = { tier: 'fast', launch: { main: 'standard' } };
    // Settings' read: the reader's map with the old tier filled in, and the kept tier beside it.
    const read = (light) => ({ OUROBOROS_MODEL: 'zai::example', OUROBOROS_MODEL_LIGHT: light,
        [TIERS]: { main: 'standard', ...(light ? { light: 'fast' } : {}) }, _meta: { retained_tier: retained } });
    const typing = async (page, text) => {
        const model = page.host.querySelector('[data-model-role-model]');
        model.disabled = true; model.value = text; await model.fire('input', { target: model }); await page.settle();
    };
    const shown = (page) => [page.editor.entry().tier, page.select().value];
    const summary = (page) => page.host.querySelector('[data-processing-summary]').textContent;
    const blank = await rolePage(t, 'light', read(''));
    assert.deepEqual(blank.editor.retainedTier(), retained);
    assert.deepEqual(shown(blank), ['', '']);
    assert.match(summary(blank), /Standard/);
    await typing(blank, 'own');  // its own model: the old Fast there, with that tier's price, before any Save
    assert.deepEqual(shown(blank), ['fast', 'fast']);
    assert.match(summary(blank), /Fast/);
    assert.deepEqual([blank.editor.entry().processing, blank.editor.entry().tierChosen], ['', false], 'shown, not chosen');
    assert.deepEqual(blank.editor.collect()[TIERS], { main: 'standard' }, 'the draft holds no tier the owner did not pick');
    await blank.tier('');  // Default where the old tier showed and the role holds none of its own: a pick all the same
    assert.deepEqual([...shown(blank), blank.editor.entry().tierChosen], ['', '', true]);
    assert.match(summary(blank), /Route default/);
    const own = await rolePage(t, 'light', read('zai::own'));
    assert.deepEqual(shown(own), ['fast', 'fast']);
    await typing(own, '');  // cleared: it follows Main's Standard at once
    assert.deepEqual(shown(own), ['', '']);
    assert.match(summary(own), /Standard/);
    assert.equal(own.editor.entry().tierChosen, false);
});

// The consumer half of #3833: on the mounted whole-list editor, a proposal for Main and Light repaints only those
// rows. An added (still empty) fallback row, a Vision source chosen and not yet filled, and the caret in that
// Vision field all survive the adoption — the exact draft the reverted per-slot attempt (#3832) reloaded away.
// A role still proposed takes the new value in its own controls, so the field the caret is in, or the Source face a
// keyboard-opened list belongs to (source_picker.js), stays where it is.
test('an in-place proposal keeps an added fallback row, an unfinished source and the focused field', async (t) => {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'roles'; env.document.body.append(host);
    const editor = createModelRolesEditor({ hostId: 'roles', doc: env.document, showContext: false,
        store: { snapshot: {}, accountsKnown: true } });
    try {
        // Vision starts on Uses Main: the real picker sends a change only for another source (source_picker.js choose).
        editor.load({ OUROBOROS_MODEL: 'owner/proposed-main', OUROBOROS_MODEL_LIGHT: 'owner/proposed-light',
            OPENROUTER_API_KEY: 'key' }, contract);
        await settle();
        const byLabel = (selector, label) => host.querySelectorAll(selector).find((node) => node.getAttribute('aria-label') === label);
        const selectedSource = (label) => byLabel('[data-model-role-source]', label).querySelectorAll('option')
            .find((node) => node.hasAttribute('selected'))?.getAttribute('value');
        host.querySelector('[data-model-add]').fire('click');            // a fallback row being added, still empty
        const fallbackGroup = () => host.querySelector('[data-model-role-group="fallback"]');
        const fallbackHint = () => fallbackGroup().querySelector('[data-model-role-model]').getAttribute('placeholder');
        assert.equal(fallbackHint(), 'Choose a model');
        assert.ok(editor.validateAll().some(message => /choose a model or remove this fallback/.test(message)));
        assert.equal(selectedSource('Vision Model source'), 'inherit');
        const visionSource = byLabel('[data-model-role-source]', 'Vision Model source');
        visionSource.value = 'api:openrouter';
        await visionSource.fire('change', { target: visionSource });     // a source chosen, model not yet filled
        const visionModel = byLabel('[data-model-role-model]', 'Vision Model');
        visionModel.focus();
        assert.equal(editor.adoptProposal({ OUROBOROS_MODEL: 'owner/new-main', OUROBOROS_MODEL_LIGHT: 'owner/new-light' }), true);
        await settle();
        assert.equal(host.querySelectorAll('[data-model-role]').filter((node) => node.getAttribute('data-model-role').startsWith('fallback')).length, 1,
            'the added, still-empty fallback row is not reloaded away');
        assert.equal(fallbackHint(), 'Choose a model', 'a proposal must not suggest that this empty fallback uses Main');
        assert.match(fallbackGroup().querySelector('[data-model-role-status]').textContent, /Choose a model or remove this fallback/);
        assert.equal(selectedSource('Vision Model source'), 'api:openrouter',
            'the unfinished Vision source stays chosen');
        // A field written since it was drawn holds its value as a property; one only drawn, as its attribute.
        const shown = (label) => { const node = byLabel('[data-model-role-model]', label); return node.value ?? node.getAttribute('value'); };
        assert.equal(shown('Vision Model'), '', 'the unfilled Vision model stays empty');
        assert.equal(shown('Main Model'), 'owner/new-main');
        assert.equal(shown('Light Model'), 'owner/new-light');
        assert.equal(env.document.activeElement, byLabel('[data-model-role-model]', 'Vision Model'),
            'the caret stays in the field the owner was in');
        // Main entered but not edited is still the proposal's: a later proposal lands in the very field the caret is in.
        const enteredMain = byLabel('[data-model-role-model]', 'Main Model');
        enteredMain.focus();
        assert.equal(editor.adoptProposal({ OUROBOROS_MODEL: 'owner/newer-main' }), true);
        assert.equal(byLabel('[data-model-role-model]', 'Main Model'), enteredMain, 'the role keeps its field');
        assert.equal(shown('Main Model'), 'owner/newer-main');
        assert.equal(env.document.activeElement, enteredMain);
        // So does Light's Source control, which a keyboard-opened list belongs to.
        const lightSource = byLabel('[data-model-role-source]', 'Light Model source');
        lightSource.focus();
        assert.equal(editor.adoptProposal({ OUROBOROS_MODEL_LIGHT: 'owner/newer-light' }), true);
        assert.equal(byLabel('[data-model-role-source]', 'Light Model source'), lightSource, 'the role keeps its Source control');
        assert.equal(env.document.activeElement, lightSource);
        assert.equal(shown('Light Model'), 'owner/newer-light');
    } finally { editor.destroy(); }
});

// A typed Max output tokens is a draft of its route, never a write. In the whole list (setup) typing it is an
// edit of its role, so the wizard's next proposal names only untouched roles and the number, the open Details and the
// caret stay; a role's page in Settings reports nothing for it. Only Apply writes a maximum.
test('a typed maximum makes its role the owner\'s in the whole list only, and typing never applies it', async (t) => {
    const { apiClient } = await import('../modules/api_client.js');
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const original = [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck];
    const acked = [];
    apiClient.responseLimitPreview = async ({ model }) => ({ route: { provider: 'openrouter', model },
        response_limit: { route_fp: `fp-${model}`, max_output_tokens: 0, source: 'none' } });
    apiClient.ownerCapabilityAck = async (payload) => { acked.push(payload); return { ok: true, ack: payload }; };
    t.after(() => { [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck] = original; });
    const settings = { OUROBOROS_MODEL: 'owner/proposed-main', OUROBOROS_MODEL_LIGHT: 'owner/proposed-light', OPENROUTER_API_KEY: 'key' };
    for (const only of [null, { slot: 'light', index: 0 }]) {
        const host = new Stub(); host.id = only ? 'light-page' : 'roles'; env.document.body.append(host);
        const edits = [];
        const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, only, store: { snapshot: {}, accountsKnown: true },
            onChange: (_settings, { slot }) => { edits.push(slot); } });
        try {
            editor.load(settings, contract);
            await settle();
            const light = () => host.querySelector('[data-model-role="light"]');
            const details = light().querySelector('.model-role-details');
            details.open = true;
            const limit = light().querySelector('[data-response-limit]');
            limit.focus();
            limit.value = '8192';
            await limit.fire('input', { target: limit });
            assert.deepEqual(edits, only ? [] : ['light'], only ? 'a role\'s page reports nothing' : 'the whole list reports the role');
            if (!only) {
                assert.equal(editor.adoptProposal({ OUROBOROS_MODEL: 'owner/new-main' }), true);
                await settle();
                const main = host.querySelectorAll('[data-model-role-model]').find((node) => node.getAttribute('aria-label') === 'Main Model');
                assert.equal(main.value, 'owner/new-main', 'an untouched role still takes the proposal, in its own field');
                assert.equal(light().querySelector('[data-response-limit]'), limit, 'the drafted maximum stays mounted');
                assert.deepEqual([limit.value, details.open, env.document.activeElement === limit], ['8192', true, true]);
                // A role that took a proposal keeps its bound controls, and a Fallback list drawn anew binds its own:
                // the owner's next edit there is recorded.
                const edit = async (slot, value) => {
                    const node = host.querySelector(`[data-model-role-group="${slot}"]`).querySelector('[data-model-role-context]');
                    node.value = value;
                    await node.fire('input', { target: node });
                };
                await edit('main', '200000');
                assert.equal(editor.adoptProposal({ OUROBOROS_MODEL_FALLBACKS: 'owner/new-fallback' }), true);
                await settle();
                await edit('fallback', '100000');
                assert.deepEqual(edits, ['light', 'main', 'fallback']);
            }
        } finally { editor.destroy(); host.remove(); }
    }
    assert.deepEqual(acked, [], 'typing never applies a maximum');
});

// A number typed and not applied belongs to the route it was typed for. When a proposal moves the route under
// it (Light under a Safety that follows it, or a blank Main taking its first proposal), it stays in its field, still
// that route's: Apply sends nothing for the new route until an edit made there. A number under a blank Main claims
// nothing, so Main still takes its first proposal.
test('a typed maximum stays with the route it was typed for until an edit names the new one', async (t) => {
    const { apiClient } = await import('../modules/api_client.js');
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const original = [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck];
    const acked = [];
    apiClient.responseLimitPreview = async ({ model }) => ({ route: { provider: 'openrouter', model },
        response_limit: { route_fp: `fp-${model}`, max_output_tokens: 0, source: 'none' } });
    apiClient.ownerCapabilityAck = async ({ model, max_output_tokens }) => {
        acked.push([model, max_output_tokens]);
        return { ok: true, ack: { route_fp: `fp-${model}`, max_output_tokens, source: 'owner_ack' } };
    };
    t.after(() => { [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck] = original; });
    for (const [slot, main, patch, moved] of [
        ['safety', 'owner/proposed-main', { OUROBOROS_MODEL_LIGHT: 'owner/new-light' }, 'owner/new-light'],
        ['main', '', { OUROBOROS_MODEL: 'owner/first-main' }, 'owner/first-main'],
    ]) {
        const host = new Stub(); host.id = `roles-${slot}`; env.document.body.append(host);
        const edits = [];
        const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, store: { snapshot: {}, accountsKnown: true },
            onChange: (_settings, change) => { edits.push(change.slot); } });
        try {
            editor.load({ OUROBOROS_MODEL: main, OUROBOROS_MODEL_LIGHT: 'owner/proposed-light', OPENROUTER_API_KEY: 'key' }, contract);
            await settle();
            const part = (selector) => host.querySelector(`[data-model-role-group="${slot}"]`).querySelector(selector);
            const type = async (value) => {
                const field = Object.assign(part('[data-response-limit]'), { value, validity: { badInput: false } });
                await field.fire('input', { target: field });
                return field;
            };
            const apply = async () => { await part('[data-response-apply]').fire('click'); await settle(); };
            const typed = await type('8192');
            assert.deepEqual(edits, main ? [slot] : [], main ? 'Safety has a route, Light\'s' : 'under a blank Main a number claims nothing');
            assert.equal(editor.adoptProposal(patch), true);
            await settle();
            assert.deepEqual([part('[data-response-limit]'), typed.value], [typed, '8192'], 'the typed number stays, mounted');
            assert.match(part('[data-response-note]').textContent, /typed for the previous route/);
            await apply();
            assert.deepEqual(acked, [], 'Apply sends nothing for the new route unedited');
            await type('4096');
            await apply();
            assert.deepEqual(acked, [[moved, 4096]], 'an edit made for the new route is what Apply sends');
            acked.length = 0;
        } finally { editor.destroy(); host.remove(); }
    }
});

async function maximumProposalScene(t, only = null, responseHold = only ? null : () => '', extraSettings = {}) {
    const { apiClient } = await import('../modules/api_client.js');
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'maximum-proposal-roles'; env.document.body.append(host);
    const a = 'fixture/route-a', b = 'fixture/route-b';
    const caps = new Map([[a, 2048], [b, 4096]]);
    const scene = { a, b, caps, fingerprints: new Map(), reads: [], writes: [], readGate: null, writeGate: null, writeError: '' };
    const original = [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck];
    apiClient.responseLimitPreview = async ({ model, role }) => {
        const held = caps.get(model) || 0;  // what the server holds when the read arrives, though it may answer later
        if (role === 'safety') {
            scene.reads.push(model);
            if (model === a && scene.readGate) await scene.readGate;
        } else if (role === 'light' && scene.lightGate) await scene.lightGate;
        const cap = { route_fp: scene.fingerprints.has(model) ? scene.fingerprints.get(model) : `fp-${model}`,
            max_output_tokens: held, source: 'owner_ack' };
        return { route: { provider: 'openrouter', model }, response_limit: cap, response_ceiling: cap,
            window_ack: true, window_route: { model }, window: { tokens: 65000 } };
    };
    apiClient.ownerCapabilityAck = async ({ model, route_fp, max_output_tokens }) => {
        scene.writes.push([model, route_fp, max_output_tokens]);
        if (scene.writeGate) await scene.writeGate;
        if (scene.writeError) return { ok: false, error: scene.writeError };
        caps.set(model, max_output_tokens);
        return { ok: true, ack: { route_fp, max_output_tokens, source: 'owner_ack' } };
    };
    const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, only, responseHold,
        store: { snapshot: {}, accountsKnown: true } });
    t.after(() => { editor.destroy(); host.remove(); [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck] = original; });
    const settings = { OUROBOROS_MODEL: 'fixture/main', OUROBOROS_MODEL_LIGHT: a, OPENROUTER_API_KEY: 'key', ...extraSettings };
    editor.load(settings, contract);
    await settle();
    const row = host.querySelector('[data-model-role="safety"]');
    const field = row.querySelector('[data-response-limit]');
    field.validity = { badInput: false };
    assert.equal(field.value, responseHold?.({ model: a }, settings) ? '' : '2048');
    return Object.assign(scene, {
        field, row, refresh: editor.refreshResponseBindings, settle, note: () => row.querySelector('[data-response-note]').textContent,
        readWindow(context) { editor.load({ ...settings, OUROBOROS_MODEL_CONTEXT_WINDOWS: { safety: context } }, contract); },
        async type(value) { field.value = value; await field.fire('input', { target: field }); },
        async apply() { await row.querySelector('[data-response-apply]').fire('click'); await settle(); },
        async remountFallbacks() {
            for (const node of host.querySelectorAll('[data-model-role]'))
                Object.defineProperty(node, 'isConnected', { value: false });
            editor.load({ ...settings, OUROBOROS_MODEL_FALLBACKS: [b, a].join(', ') }, contract);
            await settle();
            const group = host.querySelector('[data-model-role-group="fallback"]');
            return Array.from(group.querySelectorAll('[data-model-role]'), node => this.role(node.getAttribute('data-model-role')));
        },
        role(slot) {  // another role's maximum, on a route it may share with Safety's
            const part = (selector) => host.querySelector(`[data-model-role="${slot}"]`).querySelector(selector);
            const other = Object.assign(part('[data-response-limit]'), { validity: { badInput: false } });
            return { part, field: other, note: () => part('[data-response-note]').textContent,
                async type(value) { other.value = value; await other.fire('input', { target: other }); },
                async apply() { await part('[data-response-apply]').fire('click'); await settle(); } };
        },
        move(model = b) {
            const patch = { OUROBOROS_MODEL_LIGHT: model };
            if (only) editor.load({ ...settings, ...patch }, contract, { keep: true });
            else assert.equal(editor.adoptProposal(patch), true);
            assert.equal(host.querySelector('[data-model-role="safety"]').querySelector('[data-response-limit]'), field);
        },
    });
}

test('Settings keeps a typed maximum when a clean context window changes underneath it', async (t) => {
    const scene = await maximumProposalScene(t, { slot: 'safety' });
    scene.row.querySelector('.model-role-details').open = true;
    await scene.type('8192');
    scene.field.focus();
    scene.readWindow(72000);
    await scene.settle();
    assert.equal(scene.row.querySelector('[data-response-limit]'), scene.field);
    assert.equal(scene.field.value, '8192');
    assert.equal(scene.field.ownerDocument.activeElement, scene.field);
    assert.equal(scene.row.querySelector('.model-role-details').open, true);
    assert.equal(String(scene.row.querySelector('[data-model-role-context]').value), '72000');
    assert.deepEqual(scene.writes, [], 'nothing confirmed by the settings read');
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]]);
});

test('setup waits for the selected source before reading, applying or clearing a capability', async t => {
    let hold = 'The selected file is still loading.';
    const s = await maximumProposalScene(t, null, () => hold);
    const part = key => s.row.querySelector(key);
    const details = () => part('.model-role-details').fire('toggle', { target: { open: true } });
    const clear = part('[data-window-clear]'), apply = part('[data-response-apply]');
    assert.deepEqual([s.field.disabled, apply.disabled, clear.hidden], [true, true, true]);
    assert.notEqual(part('[data-model-role-context]').disabled, true);
    assert.match(s.note(), /After Start.*Settings/);
    await details(); await s.apply(); await clear.fire('click');
    assert.deepEqual([s.reads, s.writes], [[], []]);

    hold = ''; s.refresh(); await s.settle();
    assert.deepEqual([s.field.value, apply.disabled, clear.hidden], ['2048', false, false]);
    assert.match(part('[data-model-context-note]').textContent, /^Window /);
    let release;
    s.readGate = new Promise(resolve => { release = resolve; });
    await details();
    hold = 'Waiting for the local file.'; s.refresh(); release(); await s.settle();
    assert.deepEqual([s.field.value, clear.hidden], ['', true]);
    assert.match(s.note(), /Waiting for the local file/);
    assert.doesNotMatch(part('[data-model-context-note]').textContent, /^Window /);

    hold = ''; s.refresh(); await s.settle();
    await s.type('8192');
    hold = 'The selected connection is new.'; s.move(); await s.settle();
    assert.equal(s.field.value, '8192');
    assert.match(s.note(), /Your entry is kept here/);
    assert.ok(!s.reads.includes(s.b));
    hold = ''; s.refresh(); await s.settle();
    await s.apply();
    assert.deepEqual(s.writes, []);
    assert.match(s.note(), /previous route/);
    await s.type('12288'); await s.apply();
    assert.deepEqual(s.writes, [[s.b, `fp-${s.b}`, 12288]]);
});

test('a newly selected connection holds the typed maximum while the model name is empty', async t => {
    const { setupCapabilityHold } = await import('../modules/onboarding_catalog.js');
    const draft = { OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'lab', api_key: '***set***' }] };
    const s = await maximumProposalScene(t, null, (binding, settings) => setupCapabilityHold(binding, settings, {}, ''), draft);
    const main = s.role('main');
    await main.type('8192');
    const select = main.part('[data-model-role-source]');
    select.value = sourceChoice('openai@lab');
    await select.fire('change', { target: select }); await s.settle();
    const blank = s.role('main');
    assert.deepEqual([blank.field.value, blank.field.disabled, blank.part('[data-response-apply]').disabled], ['8192', true, true]);
    assert.match(blank.note(), /Your entry is kept here.*After Start/);
    await blank.apply();
    assert.deepEqual(s.writes, []);
});

test('a late Apply cannot clear the held edit or paint its earlier route', async t => {
    let hold = '';
    const s = await maximumProposalScene(t, null, () => hold);
    let release;
    s.writeGate = new Promise(resolve => { release = resolve; });
    await s.type('8192'); await s.apply();
    hold = 'Checking the selected file.'; s.refresh();
    release(); await s.settle();
    assert.deepEqual(s.writes, [[s.a, `fp-${s.a}`, 8192]]);
    assert.deepEqual([s.field.value, s.field.disabled], ['8192', true]);
    assert.match(s.note(), /Your entry is kept here\..*Checking the selected file/);
});

for (const [name, retype] of [
    ['a late Apply retires the submitted fallback edit after Models reopens', false],
    ['a late Apply keeps the same number retyped after Models reopens', true],
]) {
    test(name, async t => {
        const s = await maximumProposalScene(t);
        const [first, second] = await s.remountFallbacks();
        await first.type('8192');
        await second.type('8192');
        let confirm;
        s.writeGate = new Promise(resolve => { confirm = resolve; });
        await second.apply();
        assert.deepEqual(s.writes, [[s.a, `fp-${s.a}`, 8192]]);

        const [firstBack, secondBack] = await s.remountFallbacks();
        assert.notEqual(secondBack.field, second.field);
        assert.deepEqual([firstBack.field.value, secondBack.field.value], ['8192', '8192']);
        if (retype) {
            await secondBack.type('819');
            await secondBack.type('8192');
        }
        confirm(); await s.settle();

        const light = s.role('light');
        await light.type('12288'); await light.apply();
        assert.deepEqual(s.writes, [[s.a, `fp-${s.a}`, 8192], [s.a, `fp-${s.a}`, 12288]]);
        assert.deepEqual([firstBack.field.value, secondBack.field.value], ['8192', retype ? '8192' : '12288']);
        const reopened = await s.remountFallbacks();
        assert.deepEqual(reopened.map(role => role.field.value), ['8192', retype ? '8192' : '12288']);
    });
}

test('a saved maximum above every catalogue still reads as a limit after Apply, a read and reopening', async (t) => {
    const scene = await maximumProposalScene(t, null, undefined, { OUROBOROS_MODEL: 'fixture/route-a' });
    const main = scene.role('main');
    const windowRequirement = /known context window.*room after input/i;
    assert.match(scene.note(), /2,048 tokens.*your maximum/);
    await scene.type('393216');
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 393216]]);
    assert.match(scene.note(), /393,216 tokens.*your maximum/);
    assert.match(scene.note(), /server[’']s output limit/i);
    assert.doesNotMatch(scene.note(), windowRequirement, 'Safety shares the route, not the Main hint');
    assert.equal(main.field.value, '393216');
    assert.match(main.note(), windowRequirement);
    const [, reopened] = await scene.remountFallbacks();
    assert.equal(reopened.field.value, '393216');
    assert.match(reopened.note(), /393,216 tokens.*your maximum/);
});

test('a confirmed wizard maximum is not carried to a new inherited model', async (t) => {
    const scene = await maximumProposalScene(t);
    await scene.type('8192');
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]]);
    assert.match(scene.note(), /8,192 tokens · your maximum/);
    scene.move();
    await scene.settle();
    assert.equal(scene.field.value, '4096', 'show the saved B ceiling, not the number applied to A');
    assert.match(scene.note(), /^4,096 tokens · your maximum/);
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]], 'the proposal only reads');
});

test('retyping the same wizard maximum during Apply still leaves a new edit', async (t) => {
    const scene = await maximumProposalScene(t);
    await scene.type('8192');
    let release;
    scene.writeGate = new Promise(resolve => { release = resolve; });
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]], 'the POST is pending');
    await scene.type('819');
    await scene.type('8192');
    release();
    await scene.settle();
    scene.move();
    await scene.settle();
    assert.equal(scene.field.value, '8192', 'equal text does not identify the edit that was saved');
    assert.match(scene.note(), /typed for the previous route.*4,096 tokens/);
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]], 'the newer edit still belongs to A');
});

test('a pending wizard Apply preview cannot block a read or acknowledge after an inherited model change', async (t) => {
    const scene = await maximumProposalScene(t);
    await scene.type('8192');
    let release;
    scene.readGate = new Promise(resolve => { release = resolve; });
    const before = scene.reads.length;
    await scene.apply();
    assert.deepEqual(scene.reads.slice(before), [scene.a], 'Apply is waiting for its A preview');
    scene.move();
    await scene.settle();
    const readsWhileAHeld = scene.reads.slice(before);
    const noteWhileAHeld = scene.note();
    release();
    await scene.settle();
    assert.deepEqual(readsWhileAHeld, [scene.a, scene.b], 'B reads without waiting for the retired Apply');
    assert.match(noteWhileAHeld, /typed for the previous route.*4,096 tokens/);
    assert.equal(scene.note(), noteWhileAHeld, 'the stale A response does not repaint B');
    assert.equal(scene.field.value, '8192');
    assert.deepEqual(scene.writes, [], 'neither A nor B was acknowledged by the retired Apply');
    await scene.type('12288');
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.b, `fp-${scene.b}`, 12288]]);
    assert.match(scene.note(), /12,288 tokens · your maximum/);
});

test('Settings reads the new maximum instead of carrying an edit to a different inherited model', async (t) => {
    const scene = await maximumProposalScene(t, { slot: 'safety', index: 0 });
    await scene.type('8192');
    scene.move();
    await scene.settle();
    assert.equal(scene.field.value, '4096');
    assert.match(scene.note(), /^4,096 tokens · your maximum/);
    assert.deepEqual(scene.writes, []);
});

test('the wizard cannot apply a draft from a prior server after returning to the same inherited model name', async (t) => {
    const scene = await maximumProposalScene(t);
    await scene.type('8192');
    scene.move();
    await scene.settle();
    scene.fingerprints.set(scene.a, '');
    scene.caps.set(scene.a, 3072);
    scene.move(scene.a);
    await scene.settle();
    assert.equal(scene.field.value, '8192', 'an unread identity is no authority to adopt the draft');
    await scene.apply();
    assert.deepEqual(scene.writes, []);
    scene.fingerprints.set(scene.a, 'server-a2');
    await scene.apply();
    assert.deepEqual(scene.writes, [], 'the read of a new physical server does not rebind the draft');
    assert.match(scene.note(), /typed for the previous route.*3,072 tokens/);
    await scene.type('8192');
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, 'server-a2', 8192]]);
});

test('a refused maximum shows the server\'s own words as written; the next words of that line are the interface\'s again', async (t) => {
    const scene = await maximumProposalScene(t), line = scene.row.querySelector('[data-response-note]');
    await scene.type('8192');
    scene.writeError = 'Settings';
    await scene.apply();
    assert.deepEqual([line.textContent, line.hasAttribute('data-i18n-authored')], ['Settings', true]);
    assert.equal(overlaid(() => markupOf(line)).page.textContent, 'Settings', 'a word the memory knows is not changed there');
    scene.writeError = '';
    await scene.type('8192');
    await scene.apply();
    assert.match(line.textContent, /8,192 tokens/);
    assert.equal(line.hasAttribute('data-i18n-authored'), false);
});

for (const outcome of ['saved', 'refused', 'new edit']) {
    test(`a late A acknowledgement on the wizard's B view: ${outcome}`, async (t) => {
        const scene = await maximumProposalScene(t);
        await scene.type('8192');
        let release;
        scene.writeGate = new Promise(resolve => { release = resolve; });
        await scene.apply();
        assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]]);
        scene.move();
        await scene.settle();
        assert.match(scene.note(), /typed for the previous route.*4,096 tokens/);
        if (outcome === 'new edit') await scene.type('8192');
        if (outcome === 'refused') scene.writeError = 'Not saved';
        const reads = scene.reads.slice();
        release();
        await scene.settle();
        assert.deepEqual(scene.reads, reads, 'B was already read');
        assert.equal(scene.field.value, outcome === 'saved' ? '4096' : '8192');
        assert.equal(scene.caps.get(scene.a), outcome === 'refused' ? 2048 : 8192);
        if (outcome === 'saved') assert.match(scene.note(), /^4,096 tokens · your maximum/);
        assert.equal(scene.caps.get(scene.b), 4096);
        if (outcome === 'new edit') {
            await scene.apply();
            assert.deepEqual(scene.writes.at(-1), [scene.b, `fp-${scene.b}`, 8192], 'B owns its new edit even with identical text');
        } else {
            assert.equal(scene.writes.length, 1, 'settlement never writes to B');
        }
    });
}

// A read of A sent before A's write landed answers with the number before it. Back on A while that write is
// pending, its acknowledgement can land first: the read is read again, never shown as the saved maximum, and the
// settlement reads nothing of B. On a role's page in Settings as in setup.
for (const only of [null, { slot: 'safety', index: 0 }]) {
    test(`a read begun before its route's write landed is read again, not shown (${only ? 'Settings' : 'setup'})`, async (t) => {
        const scene = await maximumProposalScene(t, only);
        await scene.type('8192');
        let write, read;
        scene.writeGate = new Promise((resolve) => { write = resolve; });
        await scene.apply();
        scene.move();
        await scene.settle();
        scene.readGate = new Promise((resolve) => { read = resolve; });
        scene.move(scene.a);
        await scene.settle();
        scene.readGate = null;
        const before = scene.reads.length;
        write();
        await scene.settle();
        read();
        await scene.settle();
        assert.equal(scene.caps.get(scene.a), 8192);
        assert.equal(scene.field.value, '8192', 'the read that found 2,048 is not shown as saved');
        assert.match(scene.note(), /^8,192 tokens · your maximum/);
        assert.deepEqual(scene.reads.slice(before), [scene.a], 'A is read once more, B not at all');
        assert.equal(scene.writes.length, 1);
    });
}

// Max output tokens are one record per route, so a second Apply of it, by the same role or another showing it
// (Light and the Safety that follows it), is held until the first lands instead of racing it; each typed number stays.
test('one Apply per route at a time, whichever role presses it, so the writes land in the order pressed', async (t) => {
    const scene = await maximumProposalScene(t);
    const light = scene.role('light');
    await scene.type('8192');
    let write;
    scene.writeGate = new Promise((resolve) => { write = resolve; });
    await scene.apply();
    await light.type('4096');
    await light.apply();
    await scene.type('16384');
    await scene.apply();
    assert.deepEqual(scene.writes, [[scene.a, `fp-${scene.a}`, 8192]], 'no second write while the first is pending');
    assert.match(light.note(), /^An earlier Apply of this route is still saving/);
    assert.match(scene.note(), /^An earlier Apply of this route is still saving/);
    scene.writeGate = null;
    write();
    await scene.settle();
    assert.deepEqual([light.field.value, scene.field.value], ['4096', '16384'], 'each typed number stays');
    assert.match(light.note(), /^8,192 tokens · your maximum/, 'both read the landed write again');
    assert.match(scene.note(), /^8,192 tokens · your maximum/);
    await light.apply();
    await scene.apply();
    assert.deepEqual(scene.writes.map((entry) => entry[2]), [8192, 4096, 16384]);
    assert.equal(scene.caps.get(scene.a), 16384, 'the last press is the saved maximum');
});

// An Apply holds its route from the press, so a later Apply of that route (here Safety's, while Light's preview
// is still out) waits instead of landing first and being overwritten by the earlier press.
test('a press whose preview is still out holds its route against a later press', async (t) => {
    const scene = await maximumProposalScene(t);
    const light = scene.role('light');
    let release;
    scene.lightGate = new Promise((resolve) => { release = resolve; });
    await light.type('4096');
    await light.apply();
    await light.apply();  // a second click on the same row, input untouched, while its preview is still out
    assert.match(light.note(), /^An earlier Apply of this route is still saving/);
    await scene.type('16384');
    await scene.apply();
    assert.deepEqual(scene.writes, [], 'the later press does not write first');
    assert.match(scene.note(), /^An earlier Apply of this route is still saving/);
    scene.lightGate = null;
    release();
    await scene.settle();
    assert.deepEqual([scene.writes.map((entry) => entry[2]), scene.field.value], [[4096], '16384']);
    assert.match(scene.note(), /^4,096 tokens · your maximum/);
    await scene.apply();
    assert.deepEqual(scene.writes.map((entry) => entry[2]), [4096, 16384]);
    assert.equal(scene.caps.get(scene.a), 16384, 'the later press is the saved maximum');
});

test('Safety following a local Light or a local-labelled model reads and applies on the local lane', async (t) => {
    const { apiClient } = await import('../modules/api_client.js');
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const original = [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck], reads = [], writes = [];
    apiClient.responseLimitPreview = async ({ model, local, account, role }) => {
        if (role === 'safety') reads.push([model, local, account]);
        return { route: { provider: local ? 'local' : 'claudexor', model },
            response_limit: { route_fp: local ? 'fixture-local-fp' : 'fixture-cloud-fp', max_output_tokens: 0, source: 'none' } };
    };
    apiClient.ownerCapabilityAck = async (payload) => {
        writes.push(payload);
        return { ok: true, ack: { ...payload, source: 'owner_ack' } };
    };
    t.after(() => { [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck] = original; });
    const light = 'claudexor::codex=fixture-light';
    for (const safety of ['', 'fixture.gguf (local)']) {
        const host = new Stub(); host.id = 'safety-local-roles'; env.document.body.append(host);
        const editor = createModelRolesEditor({ hostId: host.id, doc: env.document,
            localSlot: slot => !safety && ['main', 'light', 'consciousness', 'fallback'].includes(slot),
            store: { snapshot: {}, accountsKnown: true } });
        try {
            editor.load({ OUROBOROS_MODEL: 'fixture/main', OUROBOROS_MODEL_LIGHT: light, OUROBOROS_MODEL_SAFETY: safety,
                OUROBOROS_MODEL_ACCOUNTS: { light: 'fixture-account' } }, contract);
            await settle();
            const row = host.querySelector('[data-model-role="safety"]');
            assert.deepEqual(reads.at(-1), [safety || light, true, '']);
            assert.match(row.querySelector('[data-model-role-status]').textContent, /Uses the local runtime/);
            const field = Object.assign(row.querySelector('[data-response-limit]'), { value: '8192', validity: { badInput: false } });
            await field.fire('input', { target: field });
            await row.querySelector('[data-response-apply]').fire('click');
            await settle();
            const { provider, route_fp, max_output_tokens } = writes.at(-1);
            assert.deepEqual([provider, route_fp, max_output_tokens], ['local', 'fixture-local-fp', 8192]);
        } finally { editor.destroy(); host.remove(); }
    }
    assert.equal(writes.length, 2);
});

test('an inherited Safety cap and pending Apply belong to the effective account, even when the model is unchanged', async (t) => {
    const { apiClient } = await import('../modules/api_client.js');
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'safety-account'; env.document.body.append(host);
    const model = 'claudexor::codex=gpt-test';
    const original = [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck];
    const caps = new Map([['personal', 2048], ['work', 4096]]), reads = [], writes = [];
    let personalGate;
    apiClient.responseLimitPreview = async ({ model, role, account }) => {
        if (role === 'safety') {
            reads.push([model, account]);
            if (account === 'personal' && personalGate) await personalGate;
        }
        const cap = { route_fp: `fp-${account}`, max_output_tokens: caps.get(account) || 0, source: 'owner_ack' };
        return { route: { provider: 'claudexor', model,
            options: { source_id: 'codex', credential_profile_id: account, account_fingerprint: `identity-${account}` } },
        response_limit: cap, response_ceiling: cap };
    };
    apiClient.ownerCapabilityAck = async ({ options, route_fp, max_output_tokens }) => {
        writes.push([options.credential_profile_id, options.account_fingerprint, route_fp, max_output_tokens]);
        caps.set(options.credential_profile_id, max_output_tokens);
        return { ok: true, ack: { route_fp, max_output_tokens, source: 'owner_ack' } };
    };
    const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, store: { snapshot: {}, accountsKnown: true } });
    t.after(() => { editor.destroy(); host.remove(); [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck] = original; });
    editor.load({ OUROBOROS_MODEL: model, OUROBOROS_MODEL_LIGHT: model, OUROBOROS_MODEL_ACCOUNTS: { light: 'personal' } }, contract);
    await settle();
    const safety = host.querySelector('[data-model-role="safety"]'), field = safety.querySelector('[data-response-limit]');
    const note = () => safety.querySelector('[data-response-note]').textContent;
    field.validity = { badInput: false };
    const type = async (value) => { field.value = value; await field.fire('input', { target: field }); };
    const apply = async () => { await safety.querySelector('[data-response-apply]').fire('click'); await settle(); };
    assert.equal(field.value, '2048');
    assert.deepEqual(reads.at(-1), [model, 'personal']);
    await type('8192');
    let release;
    personalGate = new Promise(resolve => { release = resolve; });
    const before = reads.length;
    await apply();
    assert.deepEqual(reads.slice(before), [[model, 'personal']], 'the pending Apply reads the account the route then had');
    assert.deepEqual(writes, [], 'a gated read acknowledges nothing');
    const account = host.querySelector('[data-model-role="light"]').querySelector('[data-model-role-account]');
    account.value = 'work';
    await account.fire('change', { target: account });
    await settle();
    try {
        assert.deepEqual(reads.slice(before), [[model, 'personal'], [model, 'work']], 'the new read uses the inherited account');
        assert.match(note(), /typed for the previous route.*4,096 tokens/);
        assert.equal(field.value, '8192');
    } finally { release(); }
    const seen = note();
    await settle();
    assert.equal(note(), seen, 'the old preview cannot repaint the new pin');
    await apply();
    assert.deepEqual(writes, [], 'neither the retired Apply nor the still-foreign edit can acknowledge a cap');
    await type('12288');
    await apply();
    assert.deepEqual(writes, [['work', 'identity-work', 'fp-work', 12288]]);
    assert.match(note(), /12,288 tokens · your maximum/);
    assert.deepEqual(editor.collect().OUROBOROS_MODEL_ACCOUNTS, { light: 'work' }, 'an inherited read never authors Safety\'s own pin');
});

for (const account of ['work', '']) test(`account reconnect refreshes only affected role previews (${account || 'Auto'})`, async (t) => {
    const { apiClient } = await import('../modules/api_client.js');
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'account-window'; env.document.body.append(host);
    const model = 'claudexor::codex=gpt-test';
    let listener, oldGate, nextGate, freeOld, freeNext, version = 1;
    const profiles = ['work', 'personal'].map(profile_id => ({ profile: { harness_id: 'codex', profile_id, enabled: true },
        status: { verification: 'passed', last_verified_at: '2026-12-13T10:00:00Z' } }));
    const store = { reads: { accounts: 'ok' }, snapshot: { profiles: { profiles } }, accountsKnown: true,
        subscribe: (next) => { listener = next; return () => { listener = null; }; } };
    const original = [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck], reads = [], writes = [];
    apiClient.responseLimitPreview = async ({ role, account: pin }) => {
        const n = pin === 'personal' ? 1 : version;
        reads.push([role, pin, n]);
        if (pin !== 'personal') await (n === 1 ? oldGate : nextGate);
        const options = { source_id: 'codex', credential_profile_id: pin || 'work', account_fingerprint: `identity-${n}` };
        const fp = `fp-${pin}-${n}`;
        return { route: { provider: 'claudexor', model, options }, window: { tokens: n === 1 ? 500000 : 300000, source: 'owner_ack' },
            window_ack: n === 1, window_route: { provider: 'claudexor', model, options, route_fp: fp },
            response_limit: { route_fp: fp, source: 'owner_ack', max_output_tokens: n === 1 ? 4096 : 2048 } };
    };
    apiClient.ownerCapabilityAck = async (body) => { writes.push(body); return { ok: true }; };
    const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, store,
        catalogFetch: async () => ({ items: [], model_sources: [{ id: 'codex', credentialHarness: 'codex' }] }) });
    t.after(() => { freeOld?.(); freeNext?.(); editor.destroy(); host.remove(); [apiClient.responseLimitPreview, apiClient.ownerCapabilityAck] = original; });
    editor.mount();
    editor.load({ OUROBOROS_MODEL: model, OUROBOROS_MODEL_LIGHT: '', OUROBOROS_MODEL_ACCOUNTS: { main: 'personal', light: account } },
        { ...contract, modelSlots: contract.modelSlots.filter(slot => ['main', 'light'].includes(slot.slot)) });
    await settle();
    const row = host.querySelector('[data-model-role="light"]'), note = row.querySelector('[data-model-context-note]');
    const field = row.querySelector('[data-response-limit]'), clear = row.querySelector('[data-window-clear]');
    assert.match(note.textContent, /Window 500k/);
    assert.equal(clear.hidden, false);
    field.value = '8192'; field.validity = { badInput: false };
    await field.fire('input', { target: field });
    oldGate = new Promise(resolve => { freeOld = resolve; });
    await row.querySelector('[data-response-apply]').fire('click');
    const before = reads.length;
    version = 2; nextGate = new Promise(resolve => { freeNext = resolve; });
    profiles[0].status.last_verified_at = '2026-12-13T10:01:00Z';
    listener(store);
    await settle();
    assert.equal(note.textContent, 'Context limit not known for this route.');
    assert.equal(clear.hidden, true);
    assert.deepEqual(reads.slice(before), [['light', account, 2]]);
    listener(store);
    freeNext();
    await settle();
    assert.deepEqual(reads.slice(before), [['light', account, 2]], 'an identical poll does not request a preview');
    assert.match(note.textContent, /Window 300k/);
    freeOld();
    await settle();
    assert.match(note.textContent, /Window 300k/, 'an earlier answer arriving last cannot repaint the account');
    assert.equal(clear.hidden, true);
    assert.equal(row.querySelector('[data-response-limit]'), field);
    assert.equal(field.value, '8192');
    assert.deepEqual(writes, [], 'the late Apply cannot confirm the old account or adopt the draft on the new one');
});

test('image generation has no settings default or chat model role', () => {
    const editor = createModelRolesEditor({ hostId: 'test', doc: () => null });
    editor.load({ OUROBOROS_MODEL: 'openai::model', OUROBOROS_MODEL_IMAGE: 'legacy' }, contract);
    const saved = editor.collect();
    assert.ok(!('OUROBOROS_MODEL_IMAGE' in saved));
    assert.ok(!contract.modelSlots.some((slot) => slot.slot === 'image'));
    assert.equal(editor.validate(), '');
    editor.destroy();
});

test('an unloaded editor authors nothing and an API-only save does not create role maps', () => {
    const editor = createModelRolesEditor({ hostId: 'test', doc: () => null });
    assert.deepEqual(editor.collect(), {});
    editor.load({ OUROBOROS_MODEL: 'openai::model' }, contract);
    const setting = editor.collect();
    assert.equal(setting.OUROBOROS_MODEL, 'openai::model');
    assert.ok(!('OUROBOROS_MODEL_ACCOUNTS' in setting));
    assert.ok(!('OUROBOROS_MODEL_CONTEXT_WINDOWS' in setting));
    editor.destroy();
});

test('context note uses the server projection, never catalogue arithmetic', () => {
    // The projection's typed fields become owner words; its own sentence (for Main) is not copied.
    const window = { tokens: 872000, kind: 'total', source: 'provider_metadata', observed_at: '2026-11-05T16:33:00Z',
        reserve: 65536, usable: 806464, text: 'window 872,000 total: server metadata 2026-11-05 16:33; usable input 806,464; reply reserve 65,536' };
    assert.equal(modelContextNote({ window }), 'Window 872k tokens (from the server) · 806k usable for input');
    assert.equal(modelContextNote({ window: { ...window, source: 'user_setting', usable: undefined,
        contradiction: { source: 'provider_metadata', tokens: 272000, kind: 'total' } } }),
    'Window 872k tokens (set in Settings) · 806k usable for input · the server says 272k');
    assert.equal(modelContextNote({ window: { ...window, retired_ack: { window_tokens: 1000000, ts: '2026-11-01T10:00:00Z' } } }),
        'Window 872k tokens (from the server) · 806k usable for input · old confirmation 1M not used');
    assert.doesNotMatch(modelContextNote({ window }), /2026|65,536|reserve|metadata/);
    assert.equal(modelContextNote({ window: { tokens: 1050000, source: 'user_setting', usable: 984464 } }),
        'Window 1.1M tokens (set in Settings) · 984k usable for input');
    assert.match(modelContextNote({ context_window: 272000, max_context_window: 872000 }), /not known/);
    assert.match(modelContextNote(null), /not known/);
    // A window the sign-in's last reply stated names that reply's day; a typed one keeps its own words.
    const replied = { tokens: 1000000, source: 'provider_metadata', from_reply: true, usable: 934464,
        observed_at: new Date(2026, 11, 24, 12).toISOString() };  // the reader's own noon, in any time zone
    assert.equal(modelContextNote({ window: replied }), 'Window 1M tokens (from a reply on 24 Dec) · 934k usable for input');
    // Another language gets the line as one sentence, its names left out; never a translated part inside an English one.
    speak(RUSSIAN);
    modelContextNote({ window: replied, window_inheritance: { role: 'main', tokens: 1200000, limited_by_account: true } });
    const asked = pendingMisses().filter((said) => /\{day\}|\{role\}/.test(said));
    speak(ENGLISH);
    assert.deepEqual(asked, ['Window 1M tokens (from a reply on {day}) · 934k usable for input · '
        + '{role} is set to {window}; the reply stated a smaller one']);
    assert.equal(modelContextNote({ window: { ...replied, observed_at: 'not a date' } }),
        'Window 1M tokens (from a reply) · 934k usable for input', 'a day nobody can read makes it no word of the server');
    // A read that answered and named no window (Claude Code before a reply has stated one) points at this field; a read
    // still under way or failed says only that the limit is not known.
    assert.equal(modelContextNote({ window: { tokens: 0 } }),
        'Context limit not known for this route. Enter it here and this role sizes its requests by it.');
    assert.equal(modelContextNote(null), 'Context limit not known for this route.');
});

test('a window a refusal set says how its number was known, and claims no basis the projection does not name', () => {
    // A size refusal's input limit in window_projection's shape; the numbers are made up, no provider was asked.
    const window = { tokens: 883899, kind: 'input', source: 'refusal', observed_at: '2026-11-15T12:00:00+00:00',
        reserve: 65536, usable: 883899, admitted: 883899, contradiction: null, retired_ack: {} };
    const note = (basis) => modelContextNote({ window: { ...window, basis } });
    const said = (words) => `Window 884k tokens (${words}) · 884k usable for input`;
    assert.equal(note('provider_stated'), said('stated by the provider in a refusal'));
    // A local instance counted the request Ouroboros refused before sending: no server stated or withheld a number.
    assert.equal(note('exact_local_count'), said('derived from an exact local count before sending'));
    // Derived by Ouroboros from a numberless refusal: an anchored estimate or a confirmed declared total.
    assert.equal(note('anchored_estimate'), said('derived from a refusal that stated no number'));
    assert.equal(note('unrecorded'), said('from an earlier refusal, basis not recorded'));
    // A server from before bases were kept sends none; an empty, unknown or inherited name is never guessed at.
    assert.equal(modelContextNote({ window }), said('from a refusal, basis unknown'));
    for (const basis of ['', null, 'sent_estimate', 'toString', '__proto__']) assert.equal(note(basis), said('from a refusal, basis unknown'));
    for (const basis of ['provider_stated', 'exact_local_count', 'anchored_estimate', 'unrecorded', undefined]) {
        assert.doesNotMatch(note(basis), /2026|65,536|reserve|\(refusal\)|_/);  // stamps and codes stay in the record
    }
    // A basis is a refusal's alone: every other source keeps its words, whatever a projection carries beside it.
    for (const [source, words] of [['provider_metadata', 'from the server'], ['user_setting', 'set in Settings'],
        ['owner_ack', 'your confirmation'], ['local_health', 'the local serving window'], ['accepted', 'accepted']]) {
        for (const basis of [undefined, '', 'provider_stated']) {
            assert.equal(modelContextNote({ window: { ...window, source, basis } }), said(words), `${source} ${basis}`);
        }
    }
});

test('the same role sheets are loaded by both actual UI hosts', () => {
    for (const file of ['index.html', 'onboarding_template.html']) {
        const html = readFileSync(new URL(`../${file}`, import.meta.url), 'utf8');
        // The wizard loads the core's own tree whatever main interface is selected.
        const sheet = `${file === 'index.html' ? '' : '/onboarding'}/static/model_roles.css`;
        assert.ok(html.includes(`href="${sheet}"`), `${file} loads ${sheet}`);
        // The review lanes editor is retired: reviewers are rows of the subagent catalog.
        assert.ok(!html.includes('reviewer_slots.css'), `${file} still loads the retired review lanes sheet`);
    }
});

test('role disclosures wear the one shared disclosure look on their own line', () => {
    const css = readFileSync(new URL('../model_roles.css', import.meta.url), 'utf8');
    const block = (selector) => css.match(new RegExp(`${selector}\\s*\\{([^}]*)\\}`))?.[1] ?? '';
    // The caret and the quiet summary are ui.css details.ui-disclosure's; the role sheet draws no marker of its own.
    assert.doesNotMatch(css, /summary::before|summary::-webkit-details-marker/);
    assert.match(readFileSync(new URL('../modules/model_roles.js', import.meta.url), 'utf8'), /<details class="model-role-details ui-disclosure">/);
    // The disclosure owns a full row under the status text instead of sharing its baseline.
    assert.match(block('\\.model-role-notes'), /flex-wrap:\s*wrap/);
    assert.match(block('\\.model-role-notes\\s*>\\s*\\.model-role-details'), /flex-basis:\s*100%/);
});

test('an empty role names the slot it uses: Main, and the Light model for the Safety Supervisor', () => {
    assert.equal(inheritTargetOf({ slot: 'vision' }), 'main');
    assert.equal(inheritTargetOf({ slot: 'light' }), 'main');
    assert.equal(inheritTargetOf({ slot: 'safety' }), 'light');
    assert.equal(inheritTargetOf({ slot: 'future', inherits: 'consciousness' }), 'consciousness', 'a contract row may name its own');
    assert.deepEqual(modelSourceGroups({ current: 'inherit', inheritLabel: 'Uses Light' })[0].options,
        [{ value: 'inherit', label: 'Uses Light' }]);
    const source = readFileSync(new URL('../modules/model_roles.js', import.meta.url), 'utf8');
    assert.match(source, /`Empty uses the \$\{inheritName\(row\)\} model`/);
    assert.match(source, /`Uses \$\{inheritName\(row\)\}\.`/);
});

/** An element stub that accepts every property, call and query (the house idiom: no jsdom). */
function inertNode() {
    return new Proxy(function () {}, {
        get: (target, key) => (key === Symbol.iterator ? function* () {} : key === Symbol.toPrimitive ? () => ''
            : key === 'then' ? undefined : key in target ? target[key] : inertNode()),
        set: (target, key, value) => { target[key] = value; return true; },
        apply: () => inertNode(),
    });
}

test('Settings says under Main, before Save, what a new Main does to running work; no other host does', () => {
    // Its fact, not its words (DESIGN principle 7): work that follows Main switches at its next call, and work with
    // its own model is not said to switch. The note forecasts no tokens or cost (DESIGN §7).
    assert.match(MAIN_FOLLOW_NOTE, /\bfollow(?:s|ing)? Main\b/);
    assert.match(MAIN_FOLLOW_NOTE, /\bnext (?:call|request|step|turn)\b/);
    assert.match(MAIN_FOLLOW_NOTE, /\bswitch(?:es)?\b|\buses this model\b/i);
    assert.doesNotMatch(MAIN_FOLLOW_NOTE, /\b(?:not|never|no longer)\b|n't/i);
    assert.doesNotMatch(MAIN_FOLLOW_NOTE, /\bown model\b[^.]*\bswitch/i);
    assert.doesNotMatch(MAIN_FOLLOW_NOTE, /token|cost|\$|\d/i);
    const rendered = (mainNote) => {
        const host = inertNode();
        const editor = createModelRolesEditor({ hostId: 'roles', doc: { getElementById: () => host }, showContext: false, mainNote });
        editor.load({ OUROBOROS_MODEL: 'openai::main', OUROBOROS_MODEL_FALLBACKS: 'openai::reserve' }, contract);
        editor.destroy();
        return String(host.innerHTML);
    };
    const html = rendered(true);
    const main = html.slice(html.indexOf('data-model-role-group="main"'), html.indexOf('data-model-role-group="light"'));
    assert.ok(main.includes(`<p class="model-role-copy" id="roles-main-note" data-main-follow-note>${MAIN_FOLLOW_NOTE}</p>`));
    assert.match(main, /data-model-role-model aria-label="Main Model" aria-describedby="roles-main-note"/);
    assert.equal(html.split('data-main-follow-note').length, 2, 'one note, under Main and not under Fallback');
    assert.ok(!rendered(false).includes('data-main-follow-note'), 'the wizard and the wait card never show it');
});

test('each role says what it serves once, visibly under its name, never as a hover title', () => {
    const rendered = (slots) => {
        const host = inertNode();
        const editor = createModelRolesEditor({ hostId: 'roles', doc: { getElementById: () => host }, showContext: false });
        editor.load({ OUROBOROS_MODEL: 'openai::main' }, { ...contract, ...(slots ? { modelSlots: slots } : {}) });
        editor.destroy();
        return String(host.innerHTML);
    };
    const html = rendered();
    const group = (slot) => html.slice(html.indexOf(`data-model-role-group="${slot}"`)).split('</section>')[0];
    const light = contract.modelSlots.find((slot) => slot.slot === 'light');
    assert.match(light.note, /Memory consolidation/);
    assert.ok(group('light').includes(`<p class="model-role-copy ui-field-help" data-model-role-note>${light.note}</p>`));
    assert.doesNotMatch(html, /<h4 title=/, 'touch and keyboard readers never meet a hover-only caption');
    for (const slot of contract.modelSlots) assert.equal(group(slot.slot).split('data-model-role-note').length, 2, `${slot.slot}: one note`);
    assert.match(group('fallback'), /data-model-role-note>Tried in this order/);
    // A host whose role carries no note (the wait card's picker) draws none.
    assert.ok(!rendered([{ slot: 'main', settingKey: 'model', inputId: 'wait-model', label: 'Model' }]).includes('data-model-role-note'));
});

test('a kept fallback preserves its unfinished field while source choices follow a new settings read', async (t) => {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'roles'; env.document.body.append(host);
    const editor = createModelRolesEditor({ hostId: 'roles', doc: env.document,
        only: { slot: 'fallback', index: 2 }, store: { snapshot: {}, accountsKnown: true } });
    const settings = { OUROBOROS_MODEL: 'owner/main', OPENROUTER_API_KEY: 'key',
        OUROBOROS_MODEL_FALLBACKS: 'owner/first, owner/second, owner/third',
        OUROBOROS_MODEL_CONTEXT_WINDOWS: { fallback: [0, 0, 0] } };
    try {
        editor.load(settings, contract);
        const field = host.querySelector('[data-model-role-context]');
        const details = host.querySelector('.model-role-details'); details.open = true;
        field.value = ''; field.validity = { badInput: true };  // the native number field holding "1e"
        await field.fire('input', { target: field });
        const choices = () => host.querySelector('[data-model-role-source]').querySelectorAll('option').map(node => node.getAttribute('value'));
        assert.ok(!choices().includes('api:openai'));
        editor.load({ ...settings, OPENAI_API_KEY: 'new key', OUROBOROS_MODEL: 'owner/new-main' }, contract, { keep: true });
        assert.equal(host.querySelector('[data-model-role-context]'), field, 'the browser keeps the unfinished field itself');
        assert.equal(host.querySelector('.model-role-details'), details);
        assert.equal(details.open, true);
        assert.equal(field.validity.badInput, true);
        assert.equal(editor.entry().value, 'owner/third');
        assert.match(editor.entry().errors[0], /context window must be a positive whole number/);
        assert.ok(choices().includes('api:openai'), 'the newly added account still reaches the kept form');
        assert.equal(editor.collect().OUROBOROS_MODEL, 'owner/new-main');
        // Discard uses reset, unlike a clean read on the same route. It drops the native invalid edit.
        editor.load({ ...settings, OUROBOROS_MODEL_CONTEXT_WINDOWS: { fallback: [0, 0, 32768] } }, contract, { reset: true });
        assert.notEqual(host.querySelector('[data-model-role-context]'), field);
        assert.equal(editor.entry().context, 32768);
        assert.deepEqual(editor.entry().errors, []);
        await settle();
    } finally { editor.destroy(); }
});


test('a clean fallback refresh takes a new saved context window', async (t) => {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'roles'; env.document.body.append(host);
    const editor = createModelRolesEditor({ hostId: 'roles', doc: env.document,
        only: { slot: 'fallback', index: 0 }, store: { snapshot: {}, accountsKnown: true } });
    const settings = { OUROBOROS_MODEL_FALLBACKS: 'owner/first', OPENROUTER_API_KEY: 'key' };
    try {
        editor.load(settings, contract);
        editor.load({ ...settings, OUROBOROS_MODEL_CONTEXT_WINDOWS: { fallback: [32768] } }, contract);
        assert.equal(editor.entry().context, 32768);
        assert.deepEqual(editor.entry().errors, []);
        await settle();
    } finally { editor.destroy(); }
});

test('a remote source the owner chose is kept while the local catalog and the computers arrive late, in either order', async (t) => {
    // #3839: source pickers show sources as they arrive. A role on a computer's engine (`claudexor@<engine>::`, its one
    // home) must stay chosen whichever read lands first, and a role page's Save body must not lose it or its pin.
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const value = 'claudexor@vps::codex=gpt-6-remote';
    const local = (editor) => {
        const sources = { read_state: 'ok', model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }] };
        editor.adoptSources(sources);
        editor.adoptCatalog({ ...sources, items: [{ id: 'gpt-local', value: 'claudexor::codex=gpt-local' }] });
    };
    const remote = (editor) => editor.adoptRemoteEngines([{ name: 'vps', label: 'build-box', state: 'connected', accounts_state: 'ok',
        accounts: [{ harness_id: 'codex', profile_id: 'remote-main', label: 'remote-main', enabled: true, verification: 'passed' }],
        sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex',
            models: [{ id: 'gpt-6-remote', label: 'gpt-6-remote', value }] }] }]);
    for (const [index, order] of [[local, remote], [remote, local]].entries()) {
        const host = new Stub(); host.id = `roles-late-${index}`; env.document.body.append(host);
        const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, only: { slot: 'main', index: 0 },
            store: { snapshot: {}, accountsKnown: true } });
        const chosen = () => host.querySelector('[data-model-role-source]').querySelectorAll('option')
            .filter((node) => node.hasAttribute('selected')).map((node) => node.getAttribute('value'));
        try {
            editor.load({ OUROBOROS_MODEL: value, OUROBOROS_MODEL_ACCOUNTS: { main: 'remote-main' } }, contract);
            assert.deepEqual(chosen(), ['remote:vps:codex'], 'before anything is read: kept, "not checked"');
            for (const arrive of order) {
                arrive(editor);
                assert.deepEqual(chosen(), ['remote:vps:codex'], `${index}: still chosen after ${arrive === local ? 'the local' : 'the computers\''} read`);
                // Its pin rides the save with it and no key of this computer binds it, so Main's Ultrafast save on it is
                // never refused as a key that could not be verified.
                assert.deepEqual([editor.entry().value, editor.entry().account, editor.entry().revision], [value, 'remote-main', '']);
            }
            const options = host.querySelector('[data-model-role-source]').querySelectorAll('option').map((node) => node.getAttribute('value'));
            assert.ok(options.includes('subscription:codex') && options.filter((option) => option === 'remote:vps:codex').length === 1,
                'the local source joins the list beside it, never in its place, and the remote one is listed once');
            await settle();
        } finally { editor.destroy(); }
    }
});

test('a computer\'s engine is offered to Main alone, and Main\'s note says what it tries when that computer is unreachable', async (t) => {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const engines = [{ name: 'vps', label: 'build-box', state: 'connected', sources: [{ id: 'codex', label: 'Codex', models: [] }] }];
    let serial = 0;
    const offered = (slot, settings) => {
        const host = new Stub(); host.id = `roles-only-${slot}-${serial += 1}`; env.document.body.append(host);
        const editor = createModelRolesEditor({ hostId: host.id, doc: env.document, only: { slot, index: 0 }, store: { snapshot: {}, accountsKnown: true } });
        editor.load(settings, contract);
        editor.adoptRemoteEngines(engines);
        const values = host.querySelector('[data-model-role-source]').querySelectorAll('option').map((node) => node.getAttribute('value'));
        const status = host.querySelector('[data-model-role-status]')?.textContent || '';
        editor.destroy();
        return { values, status };
    };
    const main = offered('main', { OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6', OUROBOROS_MODEL_FALLBACKS: 'openai::gpt-5.5, openrouter::z-ai/glm-5.3' });
    assert.ok(main.values.includes('remote:vps:codex'));
    assert.match(main.status, /If build-box is unreachable, Main tries: gpt-5\.5, glm-5\.3\./);
    const alone = offered('main', { OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6' });
    assert.match(alone.status, /If build-box is unreachable, Main(&#39;|')s next turn is refused \(no fallback models set\)\./);
    for (const slot of ['light', 'fallback']) {
        assert.ok(!offered(slot, { OUROBOROS_MODEL: 'openai::m', OUROBOROS_MODEL_LIGHT: 'openai::l', OUROBOROS_MODEL_FALLBACKS: 'openai::f' })
            .values.some((value) => String(value).startsWith('remote:')), `${slot}: the server refuses it there (remote_route_role_invalid)`);
    }
    const saved = offered('light', { OUROBOROS_MODEL: 'openai::m', OUROBOROS_MODEL_LIGHT: 'claudexor@vps::codex=x' });
    assert.ok(saved.values.includes('remote:vps:codex'), 'a saved one stays chosen, never silently rewritten');
    assert.match(saved.status, /^Only Main may answer on another computer/);
    await settle();
});

/* --- a role's Processing follows its own route as it is bound (DESIGN "Composer owner controls", the tier strip) --- */

// Codex with two accounts as one read gives them: `home` lists Ultrafast for gpt-6-astra, `work` does not; the
// transport carries no Flex.
const CODEX_TIERS = (() => {
    const account = (id, modes) => ({ credentialProfileId: id, availability: 'available', problem: null,
        catalog: { source: 'codex', credentialProfileId: id, provenance: 'live', models: [{ id: 'gpt-6-astra', processing: { modes } }] } });
    return { errors: [], model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex', processingPreferences: ['standard', 'fast', 'ultrafast'] }],
        account_catalogs: [{ source: 'codex', partial: false, accounts: [account('home', ['standard', 'fast', 'ultrafast']), account('work', ['standard', 'fast'])] }],
        items: ['home', 'work'].map((profile) => ({ provider_id: 'claudexor', provider: 'Codex', source_id: 'codex', id: 'gpt-6-astra', name: 'gpt-6-astra',
            value: 'claudexor::codex=gpt-6-astra', credential_profile_id: profile })) };
})();

/* One role alone on its page: its scoped catalog read answered by `fetched.value` (an Error: the read fails), its
   question and its endpoint reads recorded. `answer.value` is what the question is answered, or a function run while
   it stands. */
async function rolePage(t, slot, settings, { answer = { value: true }, fetched = { value: CODEX_TIERS }, detail = () => null, readDetail = () => {} } = {}) {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'roles'; env.document.body.append(host);
    const seen = { questions: [], endpoints: [], changes: 0 };
    const editor = createModelRolesEditor({ hostId: 'roles', doc: env.document, only: { slot, index: 0 }, store: { snapshot: {}, accountsKnown: true },
        catalogFetch: async (url) => {
            const value = typeof fetched.value === 'function' ? fetched.value(url) : fetched.value;
            if (value instanceof Error) throw value;
            return value;
        }, onChange: () => { seen.changes += 1; },
        tierStore: { detail, readDetail: async (route) => { seen.endpoints.push(route.model); return readDetail(route); }, subscribe: () => () => {} },
        askUltrafast: async (facts) => { seen.questions.push(facts); return typeof answer.value === 'function' ? answer.value() : answer.value; } });
    t.after(() => editor.destroy());
    editor.load(settings, contract);
    await settle();
    const select = () => host.querySelector('[data-model-role-processing]');
    const put = (selector, value) => { const node = host.querySelector(selector); node.value = value; return node.fire('change', { target: node }); };
    const set = async (selector, value) => { await put(selector, value); await settle(); };
    return { editor, host, seen, answer, fetched, select, settle, put,
        field: () => host.querySelector('[data-processing-field]'),
        options: () => select().querySelectorAll('option').map((node) => [node.getAttribute('value'), node.textContent]),
        note: () => host.querySelector('[data-processing-capability]').textContent,
        account: (id) => set('[data-model-role-account]', id), tier: (value) => set('[data-model-role-processing]', value) };
}
const MAIN_ON_CODEX = { OUROBOROS_MODEL: 'claudexor::codex=gpt-6-astra', OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } };

test('the confirmed Claude transport still constrains Main after typing a model whose inventory failed', async (t) => {
    const read = { items: [], errors: [], model_sources_complete: true,
        model_sources: [{ id: 'claude', label: 'Claude Code', processingPreferences: [] }] };
    const urls = [];
    const page = await rolePage(t, 'main', { OUROBOROS_MODEL: 'openai::fixture' }, { fetched: { value: (url) => {
        urls.push(url);
        return url.endsWith('view=sources') ? read : new Error('account inventory unavailable');
    } } });
    await page.editor.refreshCatalogs();
    await page.put('[data-model-role-source]', 'subscription:claude');
    assert.equal(page.editor.entry().value, '');
    assert.deepEqual(page.options().map(([value]) => value), ['', 'standard']);
    const model = page.host.querySelector('[data-model-role-model]');
    model.disabled = true;  // do not open the native popover in the text-only Settings fixture
    model.value = 'fixture';
    await model.fire('input', { target: model });
    model.disabled = false;
    await page.settle();
    assert.ok(urls.includes('/api/model-catalog?source_id=claude'));
    assert.equal(page.editor.entry().value, 'claudexor::claude=fixture');
    assert.deepEqual(page.options().map(([value]) => value), ['', 'standard']);
    await page.tier('fast');
    assert.equal(page.editor.entry().processing, '', 'an attempted unsupported tier leaves the draft alone');
    await page.tier('standard');
    assert.equal(page.editor.entry().processing, 'standard');
    assert.deepEqual(page.seen.endpoints, [], 'no endpoint is needed for a source-only draft');
});

test('the role page hides redundant Standard processing without hiding a reset or an inherited override', async (t) => {
    const settings = { OUROBOROS_MODEL: 'zai::example' };
    const page = await rolePage(t, 'main', settings);
    assert.equal(page.field().hidden, false, 'not read is not Standard-only');
    page.editor.adoptCatalog({ items: [{ id: 'example', value: settings.OUROBOROS_MODEL, processing_transport: ['standard'] }] });
    assert.equal(page.field().hidden, true);
    assert.match(page.note(), /Standard is the only listed tier/);
    assert.equal(page.editor.entry().processing, '', 'catalog information did not create a draft override');

    for (const tier of ['standard', 'fast']) {
        page.editor.load({ ...settings, OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: tier } }, contract);
        assert.equal(page.field().hidden, false, `a saved ${tier} can still be cleared`);
        assert.equal(page.editor.entry().processing, tier);
        await page.tier('');
        assert.equal(page.editor.entry().processing, '');
        assert.equal(page.field().hidden, true);
    }
    // An empty following role inheriting Main's Fast keeps the field visible and overridable.
    const lightPage = await rolePage(t, 'light', { ...settings, OUROBOROS_MODEL_LIGHT: '', OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'fast' } });
    lightPage.editor.adoptCatalog({ items: [{ id: 'example', value: settings.OUROBOROS_MODEL, processing_transport: ['standard'] }] });
    assert.equal(lightPage.field().hidden, false, 'inherited Fast remains visible and overridable');
    assert.match(lightPage.host.querySelector('[data-processing-summary]').textContent, /Fast/);
    assert.ok(lightPage.options().some(([tier]) => tier === 'standard'));
    await lightPage.tier('standard');
    assert.equal(lightPage.editor.entry().processing, 'standard');
});

test('a Standard-only endpoint list does not erase the OpenRouter workspace override', async (t) => {
    const settings = { OUROBOROS_MODEL: 'vendor/example' };
    const page = await rolePage(t, 'main', settings, { detail: () => ({ state: 'ok', complete: true, modes: new Set(['standard']), endpoints: [] }) });
    page.editor.adoptCatalog({ items: [{ id: settings.OUROBOROS_MODEL, value: settings.OUROBOROS_MODEL, provider_id: 'openrouter',
        processing_transport: ['standard', 'fast', 'economy', 'ultrafast'] }] });
    assert.equal(page.field().hidden, false);
    assert.match(page.note(), /OpenRouter may apply a workspace default/);
    assert.deepEqual(page.options().map(([tier]) => tier), ['', 'standard']);
    // An empty follower inheriting Main's explicit Standard already requests Standard, so redundant Standard hides.
    const lightPage = await rolePage(t, 'light', { ...settings, OUROBOROS_MODEL_LIGHT: '', OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'standard' } },
        { detail: () => ({ state: 'ok', complete: true, modes: new Set(['standard']), endpoints: [] }) });
    lightPage.editor.adoptCatalog({ items: [{ id: settings.OUROBOROS_MODEL, value: settings.OUROBOROS_MODEL, provider_id: 'openrouter',
        processing_transport: ['standard', 'fast', 'economy', 'ultrafast'] }] });
    assert.equal(lightPage.field().hidden, true, 'inheriting explicit Standard already requests the same mode');
});

// A kept old Standard is the tier a Save keeps on Main (model_roles `tierOf`), as a saved one is: Default there omits it
// and takes OpenRouter's own default, so the choice stays in view.
test('a kept old Standard on a Standard-only OpenRouter route stays a choice between it and Default', async (t) => {
    const settings = { OUROBOROS_MODEL: 'vendor/example', [TIERS]: { main: 'standard' }, _meta: { retained_tier: { tier: 'standard', launch: {} } } };
    const page = await rolePage(t, 'main', settings, { detail: () => ({ state: 'ok', complete: true, modes: new Set(['standard']), endpoints: [] }) });
    page.editor.adoptCatalog({ items: [{ id: settings.OUROBOROS_MODEL, value: settings.OUROBOROS_MODEL, provider_id: 'openrouter',
        processing_transport: ['standard', 'fast', 'economy', 'ultrafast'] }] });
    assert.equal(page.field().hidden, false, 'never hidden as a redundant Standard');
    assert.deepEqual([page.select().value, page.options().map(([tier]) => tier)], ['standard', ['', 'standard']]);
    await page.tier('');
    assert.deepEqual([page.editor.entry().tierChosen, page.select().value, page.field().hidden], [true, '', false]);
});

test('a role\'s page offers the tiers its own route lists for its own account; another account of the same model is another word', async (t) => {
    const page = await rolePage(t, 'main', MAIN_ON_CODEX);
    assert.deepEqual(page.options(), [['', 'Route default'], ['standard', 'Standard'], ['fast', 'Fast'], ['ultrafast', 'Ultrafast · not confirmed']],
        'pinned to the account that does not list Ultrafast: never confirmed on the other account\'s word (its transport carries it, so Main may try it); Flex is beyond the transport');
    assert.equal(page.note(), '', 'the ordinary service needs no note');
    assert.deepEqual(page.seen.endpoints, ['claudexor::codex=gpt-6-astra'], 'the page\'s own model is asked for once, however often it repaints');
    await page.account('home');
    assert.deepEqual(page.options().slice(1), [['standard', 'Standard'], ['fast', 'Fast'], ['ultrafast', 'Ultrafast']]);
    await page.account('');
    assert.deepEqual(page.options().at(-1), ['ultrafast', 'Ultrafast · some accounts'], 'Auto: said for a part of the accounts, with no count of them');
    await page.tier('fast');
    assert.deepEqual([page.note(), page.editor.entry().processing, page.seen.questions], ['Requests faster processing. It may cost more.', 'fast', []]);
});

test('a subscription role is told by its own account\'s read alone: a failed one, or one kept from another engine store, confirms nothing', async (t) => {
    const fetched = { value: new Error('offline') };
    const page = await rolePage(t, 'main', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } }, { fetched });
    // The general catalog lists everything for this account; the role's own read failed, so it stands in for nothing.
    page.editor.adoptCatalog({ ...CODEX_TIERS, store_id: 'store-a' });
    await page.settle();
    assert.deepEqual(page.options().slice(1), [['standard', 'Standard'], ['fast', 'Fast · not confirmed'], ['ultrafast', 'Ultrafast · not confirmed']],
        'the transport still excludes Flex and carries Ultra, but no account confirms it');
    // Its own read answers, from the same store: the account's word stands.
    fetched.value = { ...CODEX_TIERS, store_id: 'store-a' };
    page.editor.adoptCatalog({ ...CODEX_TIERS, store_id: 'store-a' });
    await page.settle();
    assert.deepEqual(page.options().slice(1), [['standard', 'Standard'], ['fast', 'Fast'], ['ultrafast', 'Ultrafast']]);
    // The engine is another store now, and the role's read still answers from the old one: yesterday's account is not today's.
    page.editor.adoptCatalog({ ...CODEX_TIERS, store_id: 'store-b' });
    await page.settle();
    assert.deepEqual(page.options().slice(1), [['standard', 'Standard'], ['fast', 'Fast · not confirmed'], ['ultrafast', 'Ultrafast · not confirmed']]);
    fetched.value = { ...CODEX_TIERS, store_id: 'store-b' };
    page.editor.adoptCatalog({ ...CODEX_TIERS, store_id: 'store-b' });
    await page.settle();
    assert.deepEqual(page.options().at(-1), ['ultrafast', 'Ultrafast'], 'read again from the store that serves now');
});

test('Main\'s draft takes Ultrafast only after its question, for the route it has; a cancel leaves the draft and a changed account asks again at Save', async (t) => {
    const page = await rolePage(t, 'main', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } }, { answer: { value: false } });
    const read = page.editor.entry();
    await page.tier('ultrafast');
    const { doc: _doc, ...facts } = page.seen.questions[0];
    assert.deepEqual(facts, { model: 'gpt-6-astra', source: 'Codex · Pinned account home', pinned: true, priceSaid: false,
        explain: 'Requests the fastest processing this source offers. It may cost more.' });
    assert.deepEqual([page.editor.entry().processing, page.select().value, page.seen.changes], ['', '', 0], 'a cancel leaves the draft and its select as they were');
    page.answer.value = true;
    await page.tier('ultrafast');
    assert.deepEqual([page.seen.questions.length, page.editor.entry().processing, page.editor.entry().errors, page.editor.ultrafastUnasked(read)],
        [2, 'ultrafast', [], false], 'asked at the choice: its Save asks nothing more');
    // The account changes after the question: the yes was for another binding, so Save asks for this one.
    await page.account('work');
    assert.equal(page.editor.ultrafastUnasked(read), true);
    page.answer.value = false;
    assert.equal(await page.editor.confirmUltrafast(), false);
    assert.match(page.seen.questions.at(-1).explain, /Not confirmed for gpt-6-astra here: a provider may serve it as Standard\.$/);
    assert.equal(page.editor.ultrafastUnasked(read), true, 'a no confirms nothing');
    page.answer.value = true;
    assert.deepEqual([await page.editor.confirmUltrafast(), page.editor.ultrafastUnasked(read)], [true, false]);
    // The account moves while the question stands, back to one confirmed earlier: the answer is for the binding it
    // was asked for, which the row no longer has, so it confirms nothing, whatever was confirmed before.
    await page.account('home');
    assert.equal(await page.editor.confirmUltrafast(), true);
    page.answer.value = () => { void page.put('[data-model-role-account]', 'work'); return true; };
    assert.equal(await page.editor.confirmUltrafast(), false, 'asked for home, answered when the row is on work');
    await page.settle();
    page.answer.value = () => { void page.put('[data-model-role-account]', 'home'); return true; };
    assert.equal(await page.editor.confirmUltrafast(), false, 'asked for work: an earlier yes for home does not stand in');
    await page.settle();
    page.answer.value = async () => {
        await page.account('work');
        await page.account('home');
        return true;
    };
    assert.equal(await page.editor.confirmUltrafast(), false, 'a return to the same pin cannot revive a dialog left open across edits');
    assert.equal(page.editor.ultrafastUnasked(read), true);
    // A stored Ultrafast left as it was read never asks; it is offered whatever the route says, so it can be left.
    page.editor.load({ ...MAIN_ON_CODEX, OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'ultrafast' } }, contract);
    await page.settle();
    const stored = page.editor.entry();
    assert.deepEqual([stored.processing, page.editor.ultrafastUnasked(stored), page.editor.ultrafastUnasked(null)], ['ultrafast', false, true]);
    assert.deepEqual(page.options().at(-1), ['ultrafast', 'Ultrafast · not confirmed']);
});

test('Main confirmation retains the general fingerprint when the scoped catalog omits it', async (t) => {
    const page = await rolePage(t, 'main', MAIN_ON_CODEX);
    const read = page.editor.entry();
    const adopt = async (fingerprint) => {
        const catalog = structuredClone(CODEX_TIERS);
        catalog.store_id = 'same-store';
        catalog.account_catalogs[0].accounts.find((entry) => entry.credentialProfileId === 'work').catalog.accountFingerprint = fingerprint;
        page.editor.adoptCatalog(catalog);
        await page.settle();
    };
    await adopt('first-account');
    await page.tier('ultrafast');
    assert.equal(page.editor.entry().processing, 'ultrafast');
    assert.equal(page.editor.ultrafastUnasked(read), false);
    await adopt('replaced-account');
    assert.equal(page.editor.ultrafastUnasked(read), true);
});

test('after a refused pinned Ultrafast the page asks again, and the yes stands on the store and fingerprint its reread names', async (t) => {
    const read = (store, login) => {
        const catalog = structuredClone(CODEX_TIERS);
        catalog.store_id = store;
        for (const account of catalog.account_catalogs[0].accounts) account.catalog.accountFingerprint = `${login}-${account.credentialProfileId}`;
        return catalog;
    };
    const fetched = { value: read('store-a', 'first') };
    const page = await rolePage(t, 'main', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } }, { fetched });
    await page.editor.refreshCatalogs();  // the page also holds the sources, which name the engine store
    const asRead = page.editor.entry();
    page.editor.adoptCatalog(read('store-a', 'first'));
    await page.settle();
    await page.tier('ultrafast');
    const refused = page.editor.entry();
    assert.deepEqual(JSON.parse(refused.tierBinding).slice(2), ['home', 'store-a', 'first-home']);
    // Its Save answered 409 for the pinned account: the page retires what it held of that scope and reads again
    // (mountRole's save). The account signed in anew under another engine store meanwhile.
    fetched.value = read('store-b', 'second');
    page.editor.invalidateAccountCatalog(refused);
    assert.equal(page.options().at(-1)[1], 'Ultrafast · not confirmed', 'nothing held of the scope confirms it meanwhile');
    page.editor.adoptCatalog(read('store-b', 'second'));
    await page.editor.refreshCatalogs({ force: false });  // the page's own read after the refusal: only what it lacks
    await page.settle();
    assert.equal(page.options().at(-1)[1], 'Ultrafast', 'the scope answers again under the store the reread sources name');
    assert.equal(page.editor.ultrafastUnasked(asRead), true, 'the yes was for the identity the server refused');
    assert.equal(await page.editor.confirmUltrafast(), true);
    assert.deepEqual(JSON.parse(page.editor.entry().tierBinding).slice(2), ['home', 'store-b', 'second-home']);
    assert.deepEqual([page.editor.ultrafastUnasked(asRead), page.seen.questions.length], [false, 2]);
});

test('Settings confirms a key model after its priced detail answers, not after the picker moves away', async (t) => {
    const first = 'fixture/first', second = 'fixture/second';
    const reads = new Map();
    const replies = new Map();
    const page = await rolePage(t, 'main', { OUROBOROS_MODEL: first }, {
        detail: (route) => replies.get(route.model),
        readDetail: (route) => reads.get(route.model)?.promise,
    });
    const block = (model) => { let done; const promise = new Promise((resolve) => { done = resolve; }); reads.set(model, { promise }); return done; };
    const firstDone = block(first);
    const secondDone = block(second);
    page.editor.adoptCatalog({ api_sources: [{ id: 'openrouter', label: 'Fixture key', processing_transport: ['standard', 'ultrafast'] }],
        items: [first, second].map((value) => ({ id: value, value })) });
    const awaitingPrice = page.put('[data-model-role-processing]', 'ultrafast');
    await page.settle();
    assert.equal(page.seen.questions.length, 0, 'the already requested model detail is still out');
    replies.set(first, { state: 'ok', complete: true, modes: new Set(['standard', 'ultrafast']),
        endpoints: [{ mode: 'ultrafast', price: { input: 19, output: 23 } }] });
    firstDone();
    await awaitingPrice;
    assert.equal(page.seen.questions.length, 1);
    assert.match(page.seen.questions[0].explain, /Listed at \$19 in \/ \$23 out per 1M tokens/);
    assert.equal(page.editor.entry().processing, 'ultrafast');

    const field = page.host.querySelector('[data-model-role-model]');
    field.disabled = true;  // no layout in this stub: a disabled field never opens the chooser's popup, the editor still reads the input
    field.value = second;
    await field.fire('input', { target: field });
    const awaitingSecond = page.editor.confirmUltrafast(true);
    field.value = first;
    await field.fire('input', { target: field });
    secondDone();
    assert.equal(await awaitingSecond, false);
    assert.equal(page.seen.questions.length, 1, 'the late reply cannot open a question under either model');
});

test('no other role may hold Ultrafast, and the whole list of roles keeps each role\'s tiers as they are', async (t) => {
    const light = await rolePage(t, 'light', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_PROCESSING_PREFERENCES: { light: 'ultrafast' } });
    assert.match(light.editor.entry().errors[0], /choose Standard, Fast, Flex or inherited processing/);
    await light.tier('fast');
    assert.deepEqual([light.editor.entry().errors, light.seen.questions], [[], []], 'another role\'s tier asks nothing');
    const editor = createModelRolesEditor({ hostId: 'none', doc: () => null });
    editor.load({ ...MAIN_ON_CODEX, OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'ultrafast', light: 'ultrafast' } }, contract);
    assert.match(editor.validate(), /^Light/, 'Main\'s stored Ultrafast is valid wherever the roles are edited');
    editor.destroy();
});

// One role's model field typed into as the chooser receives inputs: each a text, or [text, the event's own fields] (a
// pick's `detail`, a paste's `inputType`). Back come the role's value and account as its Save writes them.
function typingInto(page, read = () => [page.editor.entry().value, page.editor.entry().account]) {
    const field = page.host.querySelector('[data-model-role-model]'), doc = field.ownerDocument;  // the whole list's first: Main's
    // Every input opens the chooser; this stub has no layout, so its popup gets the room a browser would give it.
    Object.assign(doc.getElementById(field.getAttribute('aria-controls')).closest('[data-model-popup]'),
        { offsetWidth: 240, offsetHeight: 120, style: { setProperty() {} } });
    Object.assign(doc.defaultView, { innerWidth: 800, innerHeight: 600 });
    return async (...inputs) => {
        for (const input of inputs) {
            const [value, event] = typeof input === 'string' ? [input, {}] : input;
            field.value = value;
            await field.fire('input', { target: field, ...event });
        }
        await page.settle();
        return read();
    };
}

test('a role keeps its own id whose head names a provider through edits, an emptied field, retyping and a new pick; a full route over it is a route', async (t) => {
    // #3404: `openai::opaque` and `openai::picked` are fictitious Codex ids.
    const value = 'claudexor::codex=openai::opaque';
    const type = typingInto(await rolePage(t, 'main', { OUROBOROS_MODEL: value, OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } }));
    assert.deepEqual(await type('openai::opaque (local)', 'openai::opaque', '', 'openai:', 'openai::', 'openai::opaque'), [value, 'work']);
    assert.deepEqual(await type(['openai::picked', { detail: { selectionValue: 'claudexor::codex=openai::picked' } }], '', 'openai::', 'openai::picked'),
        ['claudexor::codex=openai::picked', 'work'], 'a new pick from the list is what the role holds');
    assert.deepEqual(await type(['anthropic::claude-fixture', { inputType: 'insertFromPaste' }]), ['anthropic::claude-fixture', ''],
        'a head the role never held, pasted over its id, names its own source');
});

test('a full route over a role\'s model leaves the account and window of the source it was on, and finds them again there', async (t) => {
    const here = 'claudexor::codex=gpt-6-astra', there = 'claudexor@vps::codex=gpt-6-astra';
    const page = await rolePage(t, 'main', { OUROBOROS_MODEL: here, OUROBOROS_MODEL_LIGHT: here,
        OUROBOROS_MODEL_ACCOUNTS: { main: 'work', light: 'home' }, OUROBOROS_MODEL_CONTEXT_WINDOWS: { main: 100000, light: 50000 } });
    const type = typingInto(page), paste = (route) => type([route, { inputType: 'insertFromPaste' }]);
    const size = page.host.querySelector('[data-model-role-context]');
    size.value = size.getAttribute('value');  // as a browser starts a field; the stub does not
    const held = () => [page.editor.entry().context, String(size.value || '')];
    const own = ['work', 100000, '100000'], none = ['', 0, ''];
    // The same source: a typed id, a pasted route and one spelled by hand, letter by letter, keep what was chosen on it.
    const spelled = 'claudexor::codex=gpt-6-sol';
    for (const edit of [() => type('gpt-6-sol'), () => paste(spelled), () => type(...[...spelled].map((_, at) => spelled.slice(0, at + 1)))]) {
        const [value, account] = await edit();
        assert.deepEqual([value, account, ...held()], [spelled, ...own]);
        await paste(here);
    }
    // Another computer's engine, another vendor here, a key: none of them has that account or that window.
    for (const route of [there, 'claudexor::claude=claude-opus-5-5', 'openai::gpt-6-astra']) {
        const [value, account] = await paste(route);
        assert.deepEqual([value, account, ...held()], [route, ...none]);
        const saved = page.editor.collect();
        assert.deepEqual([saved.OUROBOROS_MODEL_ACCOUNTS, saved.OUROBOROS_MODEL_CONTEXT_WINDOWS],
            [{ main: '', light: 'home' }, { main: 0, light: 50000 }], 'another role keeps its own');
        assert.deepEqual([...await paste(here), ...held()], [here, ...own]);
    }
    // What is chosen on the new engine is its own, there and here.
    await paste(there);
    await page.account('remote-pin');
    assert.deepEqual(await type('gpt-6-sol'), ['claudexor@vps::codex=gpt-6-sol', 'remote-pin']);
    assert.deepEqual([...await paste(here), ...held()], [here, ...own]);
    assert.deepEqual([...await paste(there), ...held()], [there, 'remote-pin', 0, '']);
});

test('an optional role emptied onto another source drops its own account and window; on the same one it keeps them', async (t) => {
    for (const [main, kept] of [['claudexor::claude=claude-opus-5-5', false], ['claudexor::codex=gpt-6-sol', true]]) {
        const page = await rolePage(t, 'light', { OUROBOROS_MODEL: main, OUROBOROS_MODEL_LIGHT: 'claudexor::codex=gpt-6-astra',
            OUROBOROS_MODEL_ACCOUNTS: { light: 'work' }, OUROBOROS_MODEL_CONTEXT_WINDOWS: { light: 100000 } });
        const type = typingInto(page);
        assert.deepEqual([...await type(''), page.editor.entry().context], ['', kept ? 'work' : '', kept ? 100000 : 0], main);
        assert.deepEqual([...await type('claudexor::codex=gpt-6-astra'), page.editor.entry().context],
            ['claudexor::codex=gpt-6-astra', 'work', 100000], 'typed back whole, it is the role as it was');
    }
});

// An empty role's account and window are facts of the source it follows: Main moved elsewhere leaves them there, an
// unrelated role keeps its own, and they come back with the source (a same-spelled account elsewhere is another payer).
const FOLLOWING = { OUROBOROS_MODEL: 'claudexor::claude=main-a', OUROBOROS_MODEL_VISION: 'claudexor::claude=own-vision',
    OUROBOROS_MODEL_ACCOUNTS: { light: 'work', vision: 'own' }, OUROBOROS_MODEL_CONTEXT_WINDOWS: { light: 50000 } };
const followed = (draft) => [draft.OUROBOROS_MODEL_ACCOUNTS.light, draft.OUROBOROS_MODEL_CONTEXT_WINDOWS.light, draft.OUROBOROS_MODEL_ACCOUNTS.vision];
const KEPT = ['work', 50000, 'own'], LEFT = ['', 0, 'own'];

test('a proposal moving the source empty roles follow leaves their accounts and windows on it, and tells the draft', () => {
    const drafts = [];
    const editor = createModelRolesEditor({ hostId: 'test', doc: () => null, onOptionsMoved: (draft) => drafts.push(draft) });
    editor.load(FOLLOWING, contract);
    const propose = (main) => { editor.adoptProposal({ OUROBOROS_MODEL: main }); return followed(editor.collect()); };
    assert.deepEqual(propose('claudexor::claude=main-b'), KEPT, 'another model of the same source keeps them');
    assert.equal(drafts.length, 0, 'nothing moved, nothing told');
    for (const main of ['claudexor@studio::claude=main-b', 'claudexor::codex=main-b']) {  // another computer's engine; another vendor
        assert.deepEqual(propose(main), LEFT, main);
        assert.deepEqual(followed(drafts.at(-1)), LEFT, 'the host\'s draft holds what the roles hold');
        assert.deepEqual(propose('claudexor::claude=main-a'), KEPT, 'back on their source they return');
    }
    editor.destroy();
});

test('Main typed or chosen onto another source leaves its empty roles\' accounts and windows on the old one', async (t) => {
    const page = await readsPage(t, FOLLOWING, { only: false, answer: () => ({ items: [], model_sources: [], read_state: 'ok' }) });
    const type = typingInto(page, () => followed(page.editor.collect()));
    assert.deepEqual(await type('claudexor::claude=main-b'), KEPT, 'the same source keeps them');
    assert.deepEqual(await type('claudexor@studio::claude=main-b'), LEFT, 'another computer\'s engine holds none of them');
    assert.deepEqual(await type('claudexor::claude=main-b'), KEPT, 'they return with their source');
    for (const [choice, expected] of [['subscription:codex', LEFT], ['subscription:claude', KEPT]]) {
        const source = page.host.querySelector('[data-model-role-source]');  // Main's, drawn anew after each choice
        source.value = choice;
        await source.fire('change', { target: source });
        await page.settle();
        assert.deepEqual(followed(page.editor.collect()), expected, choice);
    }
});

test('a remote role compares managed whitespace without rewriting its stored route', async (t) => {
    const native = 'openai::fixture  keep=x::y';
    const prefix = 'claudexor@vps::codex=', stored = `claudexor@vps:: codex =  ${native}`;
    const page = await rolePage(t, 'main', { OUROBOROS_MODEL: stored, OUROBOROS_MODEL_ACCOUNTS: { main: 'remote-pin' },
        OPENAI_API_KEY: 'fixture-key' });
    const type = typingInto(page);
    assert.equal(page.editor.collect().OUROBOROS_MODEL, stored);
    assert.deepEqual(await type([native, { detail: { selectionValue: prefix + native } }]), [stored, 'remote-pin']);
    assert.deepEqual(await type(`${native} (local)`, '', 'openai::', `${native}-edited`), [prefix + native + '-edited', 'remote-pin']);
    assert.equal(page.editor.collect().OUROBOROS_MODEL, prefix + native + '-edited');
    await page.put('[data-model-role-source]', 'api:openai');
    await page.settle();
    assert.deepEqual(await typingInto(page)('fixture-model'), ['openai::fixture-model', '']);
});

test('an optional role emptied still follows the role it follows; its own id vouches only in the source it then uses', async (t) => {
    const type = typingInto(await rolePage(t, 'light', { OUROBOROS_MODEL: 'openai::gpt-main', OUROBOROS_MODEL_LIGHT: 'claudexor::codex=openai::opaque' }));
    assert.equal((await type(''))[0], '', 'empty means: use Main');
    assert.equal((await type('openai::opaque'))[0], 'openai::opaque', 'a refill starts in the source it followed (Main on an OpenAI key), where the text is a route');
});

test('an empty Safety Supervisor\'s page names the route it runs on as the runtime resolves it: Light, else Main, with account, tier and local', async (t) => {
    const viaMain = await rolePage(t, 'safety', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'fast' } });
    const placeholder = (page) => page.host.querySelector('[data-model-role-model]').getAttribute('placeholder');
    assert.equal(placeholder(viaMain), 'Empty uses the Light model: gpt-6-astra · account work · Fast');
    // Light's box over a cloud Main puts Main's model on the local model, for the Supervisor too.
    const local = await rolePage(t, 'safety', { ...MAIN_ON_CODEX, USE_LOCAL_LIGHT: true });
    assert.match(placeholder(local), /^Empty uses the Light model: gpt-6-astra · local/);
    // Light with its own model ends the chain there: Main's tier is not the Supervisor's.
    const viaLight = await rolePage(t, 'safety', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_LIGHT: 'openai::gpt-light',
        OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'fast' } });
    assert.equal(placeholder(viaLight), 'Empty uses the Light model: gpt-light');
});

test('an account\'s name and a key\'s own label in a role\'s lines are never asked of the translator; the lines around them are', async (t) => {
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    const safety = await rolePage(t, 'safety', { ...MAIN_ON_CODEX, OUROBOROS_MODEL_ACCOUNTS: { main: 'quill' } });
    const placeholder = safety.host.querySelector('[data-model-role-model]').getAttribute('placeholder');
    assert.equal(placeholder, 'Empty uses the Light model: gpt-6-astra · account quill');
    const key = (name) => ({ id: `openai@${name}`, kind: 'openai', name, label: `Quill ${name}`, builtin: false, enabled: true, configured: true, source: 'settings', display: `OpenAI · Quill ${name}` });
    const main = await rolePage(t, 'main', { OUROBOROS_MODEL: 'openai::gpt-main', _meta: { main_connection_choice: ['openai@work', 'openai@home'], connections: [key('work'), key('home')] } });
    const status = main.host.querySelector('[data-model-role-status]');
    assert.match(status.textContent, /Main is not set yet\. Choose the key it uses: .*Quill work or .*Quill home\./);
    const templates = pendingMisses();
    assert.deepEqual([...templates, ...overlaid(() => `<input placeholder="${placeholder}">${markupOf(status)}`).asked].filter((said) => /quill/i.test(said)), []);
    for (const said of ['account {name}', 'Empty uses the Light model', 'Main is not set yet. Choose the key it uses: {keys} or {last}.']) assert.ok(templates.includes(said), `${said} is asked for`);
});

/* --- Read again beside a role's unread catalogue (owner decision of 27.11.2026: retry where the field is) --- */

const SOURCES_READ = '/api/model-catalog?view=sources';
const WORK_READ = '/api/model-catalog?source_id=codex&credential_profile_id=work';
const deferredAnswer = () => { let done; const promise = new Promise((resolve) => { done = resolve; }); return { promise, done }; };

/* A role's editor whose catalogue reads `answer(url)` answers (data, an Error, or a promise of either), every read
   recorded; `only: false` draws the whole list of roles, as setup does. */
async function readsPage(t, settings, { slot = 'main', only = true, answer, slots = null, ...options } = {}) {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'roles'; env.document.body.append(host);
    const reads = [];
    let changes = 0;
    const fetchCatalog = async (url) => { reads.push(url); const value = await answer(url); if (value instanceof Error) throw value; return value; };
    const editor = createModelRolesEditor({ hostId: 'roles', doc: env.document, only: only ? { slot, index: 0 } : null, showContext: false,
        store: { snapshot: {}, accountsKnown: true }, catalogFetch: fetchCatalog, readApiCatalog: fetchCatalog,
        onChange: () => { changes += 1; }, ...options });
    let closed = false;
    t.after(() => { if (!closed) editor.destroy(); });
    editor.load(settings, slots ? { ...contract, modelSlots: contract.modelSlots.filter((each) => slots.includes(each.slot)) } : contract);
    await editor.refreshCatalogs();
    await settle();
    const retry = () => host.querySelector('[data-model-role-retry]');
    return { env, editor, host, reads, settle, retry, changes: () => changes, close: () => { closed = true; editor.destroy(); },
        status: () => host.querySelector('[data-model-role-status]').textContent,
        press: async () => { reads.length = 0; await retry().fire('click'); await settle(); } };
}

// A role held on the local runtime by setup's routing, the role it follows or a local label, not only
// one ticked Local, reads the local list, and that list's late answer redraws its line with the local model's window.
test('a late local list redraws a role held on the local runtime that is not ticked Local', async (t) => {
    const local = deferredAnswer();
    const page = await readsPage(t, { OUROBOROS_MODEL: 'fixture/cloud-main', OPENROUTER_API_KEY: 'fixture-key' }, {
        only: false, slots: ['main'], localSlot: (slot) => slot === 'main',
        answer: (url) => (url.includes('provider_id=local') ? local.promise : { items: [], model_sources: [], read_state: 'ok' }) });
    assert.ok(page.reads.some((url) => url.includes('provider_id=local')), 'the held role reads the local list');
    assert.equal(page.status(), 'Uses the local runtime.');
    local.done({ items: [{ use_local: true, value: 'fixture.gguf', max_context_window: 32768 }], read_state: 'ok' });
    await page.settle();
    assert.equal(page.status(), 'Too small for Ouroboros: its context window is 33K, it needs about 45K to start and 80K to work. Uses the local runtime.');
});

// A newcomer hears it before Start (owner 22.12.2026): under Main alone, only of a window somebody stated, and nothing is
// forbidden. An unsaved server holds the host's own reading of it, not what its list says of this very model.
test('Main with a stated window under what Ouroboros needs says so in the warning tone; enough, unknown or another role does not', async (t) => {
    const model = 'openai-compatible::qwen3-32b';
    const row = (window) => ({ items: [{ id: 'qwen3-32b', value: model, provider_id: 'openai-compatible', ...(window && { context_window: window }) }],
        model_sources: [], read_state: 'ok' });
    for (const [slot, window, warned] of [['main', 32768, 'Too small for Ouroboros: its context window is 33K, it needs about 45K to start and 80K to work. '],
        ['main', 64000, 'Its context window is 64K. Ouroboros works best from about 80K. '], ['main', 80000, ''], ['main', 0, ''], ['light', 32768, '']]) {
        const page = await readsPage(t, { [slot === 'main' ? 'OUROBOROS_MODEL' : 'OUROBOROS_MODEL_LIGHT']: model, OPENAI_COMPATIBLE_BASE_URL: 'http://127.0.0.1:1/v1' },
            { only: false, slots: [slot], responseHold: () => 'This connection is not saved yet.', answer: () => row(window) });
        const status = page.host.querySelector('[data-model-role-status]');
        assert.equal(status.dataset.tone, warned ? 'warn' : undefined, `${slot} ${window}`);
        if (warned) assert.ok(page.status().startsWith(warned), page.status());  // the reason of the colour first, the price after it
        else assert.ok(!page.status().includes('Ouroboros'), page.status());
        page.close();
    }
});

test('a local fallback shows no subscription account but keeps its saved choice', async (t) => {
    const page = await readsPage(t, { OUROBOROS_MODEL: 'claudexor@studio::codex=main', USE_LOCAL_FALLBACK: true,
        OUROBOROS_MODEL_FALLBACKS: 'claudexor::codex=fixture', OUROBOROS_MODEL_ACCOUNTS: { fallback: ['work'] } },
        { slot: 'fallback', answer: () => ({ items: [], model_sources: [], read_state: 'ok' }) });
    for (const selector of ['[data-model-role-account]', '[data-model-role-account-field]']) {
        assert.equal(page.host.querySelector(selector).hidden, true);
    }
    assert.match(page.status(), /Uses the local runtime/);
    assert.equal(page.editor.entry().account, 'work');
    assert.deepEqual(page.editor.collect().OUROBOROS_MODEL_ACCOUNTS.fallback, ['work']);
});

// Setup keeps Settings' local-only Fallback untouched until an edit of its route (onboarding_agents_step keptLocalFallback):
// the editor tells each edit of a route, the very text shown typed again included, from an option changed beside it.
test('an edit tells its host whether it edited a route: the text shown typed again does, an account does not', async (t) => {
    for (const fallback of ['claudexor::codex=fixture-fallback', 'claudexor::codex=fixture-main (local)']) {
        const edits = [];
        const page = await readsPage(t, { OUROBOROS_MODEL: 'claudexor::codex=fixture-main', OUROBOROS_MODEL_FALLBACKS: fallback }, {
            only: false, slots: ['main', 'fallback'], answer: () => ({ items: [], model_sources: [], read_state: 'ok' }),
            onChange: (draft, { slot, route }) => edits.push([slot, route, draft.OUROBOROS_MODEL_FALLBACKS]) });
        const group = (slot) => page.host.querySelector(`[data-model-role-group="${slot}"]`);
        const edit = async (field, value, kind) => { field.value = value; await field.fire(kind, { target: field }); await page.settle(); return edits.at(-1); };
        assert.deepEqual(await edit(group('main').querySelector('[data-model-role-account]'), 'work', 'change'), ['main', false, fallback]);
        assert.deepEqual(await edit(group('fallback').querySelector('[data-model-role-account]'), 'work', 'change'), ['fallback', false, fallback]);
        const model = group('fallback').querySelector('[data-model-role-model]');
        model.disabled = true;  // no layout in this stub: a disabled field never opens the chooser's popup, the editor still reads it
        assert.deepEqual(await edit(model, model.value ?? model.getAttribute('value'), 'input'), ['fallback', true, fallback], fallback);
        page.close();
    }
});

test('a role alone on its page says why its catalogue could not be read, and its Read again reads that again with the typed model kept', async (t) => {
    const answers = { fail: true };
    const page = await readsPage(t, MAIN_ON_CODEX, { answer: () => (answers.fail ? new Error('engine offline') : CODEX_TIERS) });
    assert.match(page.status(), /^Subscription sources could not be read\. Model catalog could not be read: engine offline\./);
    assert.doesNotMatch(page.status(), /in Models/, 'the press is here, not on the Models page');
    assert.equal(page.retry().hidden, false);
    assert.equal(page.retry().textContent, 'Read again');
    assert.equal(page.retry().getAttribute('aria-describedby'), page.host.querySelector('[data-model-role-status]').id, 'the button names what failed');
    // The owner types a model of their own while nothing is listed.
    const input = page.host.querySelector('[data-model-role-model]');
    input.disabled = true;  // no layout in this stub: a disabled field never opens the chooser's popup, the editor still reads it
    input.value = 'my-own-model';
    await input.fire('input', { target: input });
    const changed = page.changes();
    // Failure → Read again → the same failure: the button stays and keeps the caret; the cause is said again.
    page.retry().focus();
    await page.press();
    assert.deepEqual(page.reads.sort(), [WORK_READ, SOURCES_READ].sort(), 'exactly the two reads that failed');
    assert.equal(page.retry().hidden, false);
    assert.equal(page.env.document.activeElement, page.retry());
    assert.match(page.status(), /engine offline/);
    // Failure → Read again → success: the same field holds the typed model; nothing was saved or drawn anew.
    answers.fail = false;
    await page.press();
    assert.deepEqual(page.reads.sort(), [WORK_READ, SOURCES_READ].sort());
    assert.equal(page.retry().hidden, true);
    assert.doesNotMatch(page.status(), /could not be read/);
    assert.equal(page.host.querySelector('[data-model-role-model]'), input, 'the field the owner typed in is the same field');
    assert.equal(input.value, 'my-own-model');
    assert.equal(page.editor.entry().value, 'claudexor::codex=my-own-model');
    assert.equal(page.editor.entry().account, 'work');
    assert.equal(page.changes(), changed, 'a read changes no draft');
    // Its button gone, the caret lands on the row's first field, never on the page.
    assert.equal(page.env.document.activeElement, page.host.querySelector('[data-model-role-source]'));
});

test('Read again reads again only what failed: the sources, the row\'s own catalogue, neither when both answered', async (t) => {
    const onlySources = await readsPage(t, MAIN_ON_CODEX, { answer: (url) => (url === SOURCES_READ ? new Error('offline') : CODEX_TIERS) });
    assert.match(onlySources.status(), /^Subscription sources could not be read: offline\. Uses your subscription\./, 'alone on its page it says why');
    await onlySources.press();
    assert.deepEqual(onlySources.reads, [SOURCES_READ]);
    const onlyRow = await readsPage(t, MAIN_ON_CODEX, { answer: (url) => (url === WORK_READ ? new Error('quota reached') : CODEX_TIERS) });
    assert.match(onlyRow.status(), /^Model catalog could not be read: quota reached\./);
    await onlyRow.press();
    assert.deepEqual(onlyRow.reads, [WORK_READ]);
    const answered = await readsPage(t, MAIN_ON_CODEX, { answer: () => CODEX_TIERS });
    assert.equal(answered.retry().hidden, true, 'nothing failed: no Read again');
    // A successful empty list is an answer, not a failure.
    const empty = await readsPage(t, MAIN_ON_CODEX, { answer: () => ({ ...CODEX_TIERS, items: [] }) });
    assert.match(empty.status(), /No models were listed for this source/);
    assert.equal(empty.retry().hidden, true);
});

test('an API role alone on its page names the cause; among the other roles it keeps the compact line, each with Read again', async (t) => {
    const refused = (url) => (url === SOURCES_READ ? CODEX_TIERS : new Error("Client error '401 Unauthorized'"));
    const settings = { OUROBOROS_MODEL: 'openai::gpt-x', OPENAI_API_KEY: 'k' };
    const alone = await readsPage(t, settings, { answer: refused });
    assert.match(alone.status(), /^Model catalog could not be read: Client error '401 Unauthorized'\. Existing suggestions and your selection are kept\.$/);
    assert.equal(alone.retry().hidden, false);
    const listed = await readsPage(t, settings, { only: false, slots: ['main'], answer: refused });
    assert.equal(listed.status(), 'Model catalog could not be read. Existing suggestions and your selection are kept.');
    assert.equal(listed.retry().hidden, false);
    await listed.press();
    assert.deepEqual(listed.reads, ['/api/model-catalog?provider_id=openai']);
});

test('a read that answers late, or for a page already closed, changes nothing the newer read said', async (t) => {
    // `held` answers the next reads in turn (a read Read again sends waits on it); the rest take `answers.next`.
    const held = [];
    const answers = { next: () => new Error('offline') };
    const answer = () => (held.length ? held.shift() : answers.next());
    const page = await readsPage(t, MAIN_ON_CODEX, { answer });
    assert.equal(page.retry().hidden, false);
    // Read again sends the two reads that failed and they wait; the page's own reading meanwhile answers first, and well.
    const late = deferredAnswer();
    held.push(late.promise, late.promise);
    answers.next = () => CODEX_TIERS;
    const pressed = page.retry().fire('click');
    await page.settle();
    assert.equal(held.length, 0, 'both reads of the press went out and wait');
    await page.editor.refreshCatalogs();
    await page.settle();
    assert.equal(page.retry().hidden, true);
    late.done(new Error('offline'));
    await pressed;
    await page.settle();
    assert.equal(page.retry().hidden, true, 'the superseded failure is not adopted');
    assert.doesNotMatch(page.status(), /could not be read/);
    // Closed while a read is out: its answer lands nowhere, nothing is drawn or written.
    answers.next = () => new Error('offline');
    const closed = await readsPage(t, MAIN_ON_CODEX, { answer });
    const said = closed.status();
    assert.match(said, /could not be read/);
    const gone = deferredAnswer();
    held.push(gone.promise, gone.promise);
    const out = closed.retry().fire('click');
    await closed.settle();
    closed.close();
    gone.done(CODEX_TIERS);
    await out;
    await closed.settle();
    assert.deepEqual([closed.status(), closed.changes()], [said, 0]);
});

test('setup\'s Read again asks setup\'s own discovery for what it supplied; Settings reads its sources itself', async (t) => {
    const sources = [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }];
    const unread = { read_state: 'transport', errors: [{ error: 'Engine offline' }], model_sources: sources };
    const asked = [];
    const setup = await readsPage(t, MAIN_ON_CODEX, { only: false, slots: ['main'], answer: () => CODEX_TIERS,
        readHostCatalog: async (what) => { asked.push(what); } });
    setup.editor.adoptSources(unread);
    assert.equal(setup.retry().hidden, false);
    await setup.press();
    assert.deepEqual(asked, [{ sources: true, catalog: false }]);
    assert.ok(!setup.reads.includes(SOURCES_READ), 'the editor never reads past the host that supplies its sources');
    // The general catalogue a row falls back to is the host's too.
    const general = await readsPage(t, { OUROBOROS_MODEL: 'openai::gpt-x', OPENAI_API_KEY: 'k' }, { only: false, slots: ['main'],
        answer: () => CODEX_TIERS, readApiCatalog: null, readHostCatalog: async (what) => { asked.push(what); } });
    general.editor.adoptCatalog({ items: [], errors: [{ error: 'draft catalog timed out' }] });
    assert.match(general.status(), /^Model catalog could not be read\./);
    await general.press();
    assert.deepEqual(asked.at(-1), { sources: false, catalog: true });
    assert.deepEqual(general.reads, []);
    // Without a host's reads (Settings, a wait card) the same unread sources are this editor's own read.
    const settings = await readsPage(t, MAIN_ON_CODEX, { only: false, slots: ['main'], answer: () => CODEX_TIERS });
    settings.editor.adoptSources(unread);
    await settings.press();
    assert.deepEqual(settings.reads, [SOURCES_READ]);
    // No host's reads and no read of its own: a general catalogue this editor never reads offers no button.
    const unowned = await readsPage(t, { OUROBOROS_MODEL: 'openai::gpt-x', OPENAI_API_KEY: 'k' }, { only: false, slots: ['main'],
        answer: () => CODEX_TIERS, readApiCatalog: null });
    unowned.editor.adoptCatalog({ items: [], errors: [{ error: 'timed out' }] });
    assert.equal(unowned.retry().hidden, true);
});

test('on a core that lists all models together, Read again reads that list, then the role\'s scopes from it', async (t) => {
    const { modelCatalog } = await import('../modules/model_catalog_store.js');
    t.after(() => modelCatalog.adopt({ items: [], model_sources: [] }));
    const page = await readsPage(t, MAIN_ON_CODEX, { answer: () => CODEX_TIERS, supportsScopes: () => false,
        legacyCatalog: () => modelCatalog.catalog() });
    // The window hears every general read (model_catalog_store.js listens the same way on a page).
    page.env.document.addEventListener('settings-model-catalog:updated', (event) => modelCatalog.adopt(event.detail));
    page.env.routes.set('/api/model-catalog', async () => ({ ok: true, status: 200, json: async () => CODEX_TIERS }));
    assert.match(page.status(), /^This core lists all models together\./);
    assert.doesNotMatch(page.status(), /in Models/);
    const general = () => page.env.calls.filter((url) => url === '/api/model-catalog').length;
    const before = general();
    await page.press();
    assert.equal(general(), before + 1, 'the one list was read again');
    assert.doesNotMatch(page.status(), /lists all models together/);
    assert.equal(page.retry().hidden, true);
});

/* A core that lists all models together answers no scoped read: the sources and a key's list are views of its one general
   list (settings_catalog.js fetchScope), so a view that came short is that list read again; a subscription's list is a
   read of its own. */
const OPENAI_ROLE = { OUROBOROS_MODEL: 'openai::gpt-x', OPENAI_API_KEY: 'k' };
const ONE_LIST = { ...CODEX_TIERS, items: [...CODEX_TIERS.items, { provider_id: 'openai', provider: 'OpenAI', id: 'gpt-x', value: 'openai::gpt-x' }] };

test('on a core that lists all models together, a view of the list that came short reads the list again at every press', async (t) => {
    const { modelCatalog } = await import('../modules/model_catalog_store.js');
    t.after(() => modelCatalog.adopt({ items: [], model_sources: [] }));
    // Settings' general list failed before the role's page opened; the window keeps that outcome (model_catalog_store.js).
    modelCatalog.adopt({ read_state: 'transport', errors: [{ error: 'catalog timed out' }] });
    const page = await readsPage(t, OPENAI_ROLE, { answer: () => CODEX_TIERS, supportsScopes: () => false, legacyCatalog: () => modelCatalog.catalog() });
    page.env.document.addEventListener('settings-model-catalog:updated', (event) => modelCatalog.adopt(event.detail));
    const list = { answer: { ok: false, status: 500, json: async () => ({ error: 'still down' }) } };
    page.env.routes.set('/api/model-catalog', async () => list.answer);
    const general = () => page.env.calls.filter((url) => url === '/api/model-catalog').length;
    assert.match(page.status(), /^Subscription sources could not be read\. Model catalog could not be read: catalog timed out\./);
    assert.equal(page.retry().hidden, false);
    // Failure → Read again → the same failure → Read again once it answers: each press reads the one list once.
    for (const answered of [false, true]) {
        if (answered) list.answer = { ok: true, status: 200, json: async () => ONE_LIST };
        const before = general();
        await page.press();
        assert.equal(general(), before + 1, answered ? 'the press after a failed one reads the list again' : 'the first press reads the list');
        assert.equal(page.retry().hidden, answered);
    }
    assert.doesNotMatch(page.status(), /could not be read/);
});

test('alone on its page on a core that lists all models together, a key\'s role says so once and Read again reads the list', async (t) => {
    const { modelCatalog } = await import('../modules/model_catalog_store.js');
    const page = await readsPage(t, OPENAI_ROLE, { answer: () => CODEX_TIERS, supportsScopes: () => false, legacyCatalog: () => null });
    page.env.routes.set('/api/model-catalog', async () => ({ ok: true, status: 200, json: async () => ONE_LIST }));
    t.after(() => modelCatalog.adopt({ items: [], model_sources: [] }));
    assert.equal(page.status(), 'This core lists all models together. Model catalog has not been read yet. Existing suggestions and your selection are kept.');
    const before = page.env.calls.filter((url) => url === '/api/model-catalog').length;
    await page.press();
    assert.equal(page.env.calls.filter((url) => url === '/api/model-catalog').length, before + 1);
});

test('a host that supplies the list is asked for what came short: the sources on a core that reads them, else its one list', async (t) => {
    const failedSources = { read_state: 'transport', errors: [{ error: 'Engine offline' }], model_sources: CODEX_TIERS.model_sources };
    for (const [scoped, snapshot, sources, expected] of [
        [true, () => null, failedSources, { sources: true, catalog: false }],
        [false, () => ({ ...CODEX_TIERS }), failedSources, { sources: false, catalog: true }],
        [false, () => null, null, { sources: false, catalog: true }],  // the list not read at all
    ]) {
        const asked = [];
        const setup = await readsPage(t, MAIN_ON_CODEX, { only: false, slots: ['main'], answer: () => CODEX_TIERS,
            supportsScopes: () => scoped, legacyCatalog: snapshot, readHostCatalog: async (what) => { asked.push(what); } });
        if (sources) setup.editor.adoptSources(sources);
        assert.equal(setup.retry().hidden, false);
        await setup.press();
        assert.deepEqual(asked, [expected], `scoped ${scoped}, sources ${sources ? 'failed' : 'unread'}`);
        assert.deepEqual(setup.reads, [], 'the subscription\'s own list answered: it is not read again');
        assert.ok(!setup.env.calls.includes('/api/model-catalog'), 'never the Settings reader past the host');
    }
    // A subscription's own list that failed on such a core is still its own read, with the sources answered.
    const own = await readsPage(t, MAIN_ON_CODEX, { answer: (url) => (url === WORK_READ ? new Error('quota reached') : CODEX_TIERS),
        supportsScopes: () => false, legacyCatalog: () => ({ ...CODEX_TIERS }) });
    await own.press();
    assert.deepEqual(own.reads, [WORK_READ]);
    assert.ok(!own.env.calls.includes('/api/model-catalog'));
});

test('sources that failed are named where Read again stands: the source list points to it, a role alone on its page says why', async (t) => {
    const optionsOf = (page) => page.host.querySelector('[data-model-role-source]').innerHTML;
    // The descriptors failed while the key's own list answered (owner decision of 27.11.2026: retry where the field is).
    const answer = (url) => (url === SOURCES_READ ? new Error('descriptor service timed out') : ONE_LIST);
    const alone = await readsPage(t, OPENAI_ROLE, { answer });
    assert.match(alone.status(), /^Subscription sources could not be read: descriptor service timed out\./);
    assert.equal(alone.retry().hidden, false);
    assert.match(optionsOf(alone), /Model sources could not be read: press Read again below/);
    assert.doesNotMatch(optionsOf(alone), /in Models|not read yet/);
    const listed = await readsPage(t, OPENAI_ROLE, { answer, only: false, slots: ['main'] });
    assert.match(listed.status(), /^Subscription sources could not be read\. /, 'among the other roles the line stays short');
    assert.doesNotMatch(listed.status(), /descriptor service/);
    assert.match(optionsOf(listed), /Model sources could not be read: press Read again below/);
    // Unread on a core that lists all models together: still unread, and the press is under the row.
    const unread = await readsPage(t, OPENAI_ROLE, { answer: () => CODEX_TIERS, supportsScopes: () => false, legacyCatalog: () => null });
    assert.match(optionsOf(unread), /Model sources not read yet: press Read again below/);
    // An editor that draws no Read again of its own (Agents) keeps its pointer to the Models page.
    assert.equal(modelSourceGroups({ catalogKnown: false })[0].options[0].label, 'Model sources not read yet: press Read again in Models');
    assert.equal(modelSourceGroups({ sourcesState: 'failed' })[0].options[0].label, 'Model sources could not be read: press Read again in Models');
});

test('a source list read in part or last known says so, and points to the Read again that reads its list again', async (t) => {
    const optionsOf = (page) => page.host.querySelector('[data-model-role-source]').innerHTML;
    // On a core that lists all models together the key's list and the sources are views of one general read that came short.
    for (const [state, words] of [['partial', 'Some model sources could not be read'], ['stale', 'Model sources are last known']]) {
        const list = { ...ONE_LIST, model_sources: [], read_state: state, errors: [{ error: 'one source was unavailable' }] };
        const asked = [];
        const setup = await readsPage(t, OPENAI_ROLE, { only: false, slots: ['main'], answer: () => CODEX_TIERS, supportsScopes: () => false,
            legacyCatalog: () => list, readHostCatalog: async (what) => { asked.push(what); } });
        assert.equal(setup.retry().hidden, false);
        assert.match(optionsOf(setup), new RegExp(`${words}: press Read again below`), state);
        assert.doesNotMatch(optionsOf(setup), /in Models|not read yet/, state);
        await setup.press();
        assert.deepEqual(asked, [{ sources: false, catalog: true }], 'the press reads the list the source list shows');
    }
    // Where this row's Read again does not read the sources (a core that reads them apart, read in part), the words stay
    // true and the pointer stays the Models page's.
    const partial = { ...CODEX_TIERS, model_sources: [], read_state: 'partial', errors: [{ error: 'one source was unavailable' }] };
    const scoped = await readsPage(t, OPENAI_ROLE, { answer: (url) => (url === SOURCES_READ ? partial : ONE_LIST) });
    assert.match(optionsOf(scoped), /Some model sources could not be read: press Read again in Models/);
});

test('on a core that lists all models together, the general list read again leaves an account\'s answered list alone', async (t) => {
    const { modelCatalog } = await import('../modules/model_catalog_store.js');
    t.after(() => modelCatalog.adopt({ items: [], model_sources: [] }));
    const settings = { ...OPENAI_ROLE, OUROBOROS_MODEL_LIGHT: 'claudexor::codex=gpt-6-astra', OUROBOROS_MODEL_ACCOUNTS: { light: 'work' } };
    for (const answered of [true, false]) {
        // The general list failed (Main's key reads a view of it); Light's own account list answered, or failed too.
        modelCatalog.adopt({ read_state: 'transport', errors: [{ error: 'catalog timed out' }] });
        const account = { down: !answered };
        const page = await readsPage(t, settings, { only: false, slots: ['main', 'light'], supportsScopes: () => false,
            legacyCatalog: () => modelCatalog.catalog(), answer: (url) => (url === WORK_READ && account.down ? new Error('quota reached') : CODEX_TIERS) });
        page.env.document.addEventListener('settings-model-catalog:updated', (event) => modelCatalog.adopt(event.detail));
        page.env.routes.set('/api/model-catalog', async () => ({ ok: true, status: 200, json: async () => ONE_LIST }));
        const light = () => page.host.querySelectorAll('[data-model-role-status]')[1].textContent;
        assert.equal(/Uses your subscription/.test(light()), answered);
        account.down = false;
        await page.press();  // Main's Read again: the general list, then what it backs
        assert.deepEqual(page.reads, answered ? [] : [WORK_READ], answered ? 'an answered account list is not asked again' : 'a failed one is');
        assert.match(light(), /Uses your subscription/);
    }
});

test('in the whole list of roles a lone fallback keeps Remove alone; with two the order arrows return with their ends held', async (t) => {
    const { Stub, world } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    const host = new Stub(); host.id = 'roles'; env.document.body.append(host);
    const editor = createModelRolesEditor({ hostId: 'roles', doc: env.document, showContext: false, store: { snapshot: {}, accountsKnown: true } });
    t.after(() => editor.destroy());
    const fallbacks = () => host.querySelectorAll('[data-model-role-group="fallback"]')[0];
    editor.load({ OUROBOROS_MODEL: 'openai::main', OUROBOROS_MODEL_FALLBACKS: 'openai::reserve' }, contract);
    assert.equal(fallbacks().querySelectorAll('[data-model-up], [data-model-down]').length, 0, 'nothing to move past');
    assert.equal(fallbacks().querySelectorAll('[data-model-remove]').length, 1);
    assert.equal(toneOf(fallbacks().querySelector('[data-model-remove]')), 'btn-danger', 'Remove wears the danger tone it wears on every list');
    editor.load({ OUROBOROS_MODEL: 'openai::main', OUROBOROS_MODEL_FALLBACKS: 'openai::reserve, openai::second' }, contract);
    const [up, down] = [fallbacks().querySelectorAll('[data-model-up]'), fallbacks().querySelectorAll('[data-model-down]')];
    assert.deepEqual([up.length, down.length], [2, 2]);
    assert.deepEqual([up[0].disabled, up[1].disabled, down[0].disabled, down[1].disabled], [true, false, false, true]);
});

test('only a ticked Local on the only, still empty fallback names the local lane on a subscription Main', async () => {
    const { localFallbackValue, modelRoleRow } = await import('../modules/model_role_values.js');
    const slots = { main: { slot: 'main' }, fallback: { slot: 'fallback', settingsToggleId: 's-local-fallback' } };
    const rowsFor = (settings, fallbacks = ['']) => [modelRoleRow(settings, slots.main, settings.OUROBOROS_MODEL),
        ...fallbacks.map((value, index) => modelRoleRow(settings, slots.fallback, value, index))];
    const ticked = (rows) => { rows.filter((row) => row.slot.slot === 'fallback').forEach((row) => { row.local = true; row.localChosen = true; }); return rows; };
    const subscription = { OUROBOROS_MODEL: 'claudexor::codex=gpt-test' };
    const lane = (rows) => localFallbackValue(rows.at(-1), rows);
    assert.equal(lane(ticked(rowsFor(subscription))), 'claudexor::codex=gpt-test (local)');
    assert.equal(lane(rowsFor(subscription)), '', 'an unticked empty row is still a choice to make');
    assert.equal(lane(rowsFor({ ...subscription, USE_LOCAL_FALLBACK: true })), '', 'a box read checked over a saved blank is no proposal');
    assert.equal(lane(ticked(rowsFor(subscription, ['claudexor::codex=gpt-other', '']))), '', 'a second fallback stays unfinished');
    const erased = ticked(rowsFor(subscription, ['claudexor::codex=gpt-other']));
    Object.assign(erased.at(-1), { model: '', routeValue: '' });  // as typing the saved route away leaves the row
    assert.equal(lane(erased), '', 'the only fallback, saved and its model erased, is no new one');
    assert.equal(lane(ticked(rowsFor({ ...subscription, USE_LOCAL_MAIN: true }))), '', 'a local Main proposes nothing');
    assert.equal(lane(ticked(rowsFor({ OUROBOROS_MODEL: 'openai::gpt-test' }))), '', 'a key Main proposes nothing');
});

test('a window being typed when the source it follows moves keeps its text, and the open edit stays with that source', async () => {
    const { bindWindowField, followerOptions } = await import('../modules/model_role_values.js');
    const row = { slot: { slot: 'light' }, source: 'inherit', account: '', context: 0 };
    const heard = {}, edits = [];
    const field = { value: '', addEventListener: (type, listener) => { heard[type] = listener; } };
    const type = (value) => { field.value = value; heard.input(); };
    let source = 'subscription:codex', active = field;
    const move = (to) => {
        const after = followerOptions([row], () => source, [], () => field, () => active);
        source = to;
        return after().length;
    };
    bindWindowField(row, field, () => edits.push(row.context));
    type('6553');
    assert.equal(move('remote:studio:codex'), 1);
    assert.deepEqual([field.value, row.context], ['6553', 0], 'the field being typed in keeps its text; the new source has no window');
    type('65536');
    assert.deepEqual([row.context, row.bySource['subscription:codex'][1], edits], [0, '65536', ['6553', 0]],
        'the next digit continues the number of the source it began on');
    active = null;
    heard.blur();
    assert.deepEqual([field.value, row.context, row.typedFor], ['', 0, undefined], 'left, the field shows the new source\'s own');
    assert.equal(move('subscription:codex'), 1);
    assert.deepEqual([field.value, row.context], ['65536', '65536'], 'back on its source the whole number returns');
    assert.equal(move('remote:studio:codex'), 1);
    assert.deepEqual([field.value, row.context], ['', 0], 'and stays off the other one');
    active = field;
    type('1000');
    assert.deepEqual([row.context, row.bySource['subscription:codex'][1]], ['1000', '65536'], 'a new edit is the current source\'s');
    assert.equal(move('subscription:codex'), 1);
    assert.deepEqual([field.value, row.context, row.typedFor], ['1000', '65536', 'remote:studio:codex'], 'that edit stays its source\'s too');
    assert.equal(move('remote:studio:codex'), 1);
    assert.deepEqual([field.value, row.context, row.typedFor], ['1000', '1000', undefined], 'back there it is the row\'s own again');
});

test('roleSummaryWords shows Main manual window on All-models-local and hides it on cloud-Main local-Light break', async () => {
    const { roleSummaryWords, modelRoleRows, roleBreaksFollow } = await import('../modules/model_role_values.js');
    const { routeWords, windowWords } = await import('../modules/chat_model_routes.js');
    const { tierNamed, tierWord } = await import('../modules/processing_choice.js');
    const slots = {
        main: { slot: 'main', settingKey: 'OUROBOROS_MODEL', settingsToggleId: 'use-local-main' },
        light: { slot: 'light', settingKey: 'OUROBOROS_MODEL_LIGHT', settingsToggleId: 'use-local-light' },
        safety: { slot: 'safety', settingKey: 'OUROBOROS_MODEL_SAFETY' },
    };
    const allLocal = {
        OUROBOROS_MODEL: 'qwen', USE_LOCAL_MAIN: 'true',
        OUROBOROS_MODEL_LIGHT: '', USE_LOCAL_LIGHT: 'true',
        OUROBOROS_MODEL_SAFETY: '',
        OUROBOROS_MODEL_CONTEXT_WINDOWS: JSON.stringify({ main: 131072 }),
    };
    const localFn = (slot) => slot === 'main' || slot === 'light';
    const pageRows = modelRoleRows(allLocal, Object.values(slots));
    const route = (slot, follows) => routeWords(allLocal[slots[slot].settingKey], { follows, local: localFn(slot) });
    const lightWords = roleSummaryWords('light', {
        settings: allLocal, slots, pageRows, local: localFn, mainLocal: true,
        route, routeWords, tierNamed, tierWord, windowWords, sources: [], engines: [],
    });
    assert.match(lightWords.name, /131K window/, 'same-lane local Light shows inherited Main manual window');
    // Reverse: cloud Main + local Light breaks follow.
    const mixed = { ...allLocal, USE_LOCAL_MAIN: 'false' };
    const mixedRows = modelRoleRows(mixed, Object.values(slots));
    const lightRow = mixedRows.find((r) => r.slot.slot === 'light');
    const mainRow = mixedRows.find((r) => r.slot.slot === 'main');
    assert.equal(roleBreaksFollow(lightRow, mainRow, (s) => s === 'light'), true);
});

test('local follower subpage does not duplicate window text when both inherited and local windows are present', async (t) => {
    const page = await readsPage(t, {
        OUROBOROS_MODEL: 'fixture-local.gguf', USE_LOCAL_MAIN: 'true',
        OUROBOROS_MODEL_LIGHT: '', USE_LOCAL_LIGHT: 'true',
        OUROBOROS_MODEL_CONTEXT_WINDOWS: JSON.stringify({ main: 131072 }),
    }, {
        only: false, slots: ['main', 'light'],
        localSlot: (slot) => slot === 'main' || slot === 'light',
        answer: (url) => (url.includes('provider_id=local')
            ? { items: [{ use_local: true, value: 'fixture-local.gguf', max_context_window: 131072 }], read_state: 'ok' }
            : { items: [], model_sources: [], read_state: 'ok' }),
    });
    const statuses = page.host.querySelectorAll('[data-model-role-status]');
    assert.equal(statuses.length, 2);
    const lightStatus = statuses[1].textContent;
    assert.equal((lightStatus.match(/131K window/g) || []).length, 1, `expected single window label, got: ${lightStatus}`);
    // Reverse: unequal inherited manual window (33K) beside a 131K local catalog window stays visible.
    const unequal = await readsPage(t, {
        OUROBOROS_MODEL: 'fixture-local.gguf', USE_LOCAL_MAIN: 'true',
        OUROBOROS_MODEL_LIGHT: '', USE_LOCAL_LIGHT: 'true',
        OUROBOROS_MODEL_CONTEXT_WINDOWS: JSON.stringify({ main: 32768 }),
    }, {
        only: false, slots: ['main', 'light'],
        localSlot: (slot) => slot === 'main' || slot === 'light',
        answer: (url) => (url.includes('provider_id=local')
            ? { items: [{ use_local: true, value: 'fixture-local.gguf', max_context_window: 131072 }], read_state: 'ok' }
            : { items: [], model_sources: [], read_state: 'ok' }),
    });
    const unequalStatus = unequal.host.querySelectorAll('[data-model-role-status]')[1].textContent;
    assert.match(unequalStatus, /33K window/, `unequal inherited window must stay visible, got: ${unequalStatus}`);
});

// Why a saved subscription choice cannot answer is said under its row: a narrow screen cuts the select's own words.
const NO_CLAUDE = [{ id: 'codex', label: 'ChatGPT', credentialHarness: 'codex' }];

test('a saved Claude Code the engine does not offer says so and where to look', async (t) => {
    const page = await readsPage(t, { OUROBOROS_MODEL: 'claudexor::claude=claude-opus-5-6[1m]' }, {
        answer: (url) => (url.includes('source_id=claude')
            ? { items: [], model_sources: NO_CLAUDE, errors: [{ provider_id: 'claudexor', source_id: 'claude',
                code: 'model_source_unavailable', error: 'This engine does not provide the selected model transport.' }] }
            : { items: [], model_sources: NO_CLAUDE, read_state: 'ok' }) });
    assert.equal(page.status(), 'This engine does not offer Claude Code. '
        + 'See Settings › Accounts and keys › Claude Code. Your selection is kept.');
    assert.equal(page.host.querySelector('[data-model-role-status]').dataset.tone, 'warn');
});

// Settings › Models › Main on this computer's Claude Code: before Save the page says that its requests go through Claude
// Code and share the plan's limits, with that page's own conditions (settings_rows.js) folded in place.
test('Main on Claude Code says whose limits it spends, its conditions folded in place, and only there', async (t) => {
    const { rowById } = await import('../modules/settings_rows.js');
    const { meta, more } = rowById('OUROBOROS_CLAUDE_MODEL_SOURCE');
    assert.match(CLAUDE_MAIN_NOTE, /\bClaude Code\b.*\bshare\b.*\blimits\b/);
    assert.doesNotMatch(CLAUDE_MAIN_NOTE, /\b(?:offers?|available|ready|connected)\b/i, 'no claim about the engine now');
    const claude = 'claudexor::claude=claude-opus-5-6[1m]';
    const offered = { items: [], model_sources: [...NO_CLAUDE, { id: 'claude', label: 'Claude', credentialHarness: 'claude' }], read_state: 'ok' };
    const refused = (url) => (url.includes('source_id=claude')
        ? { items: [], model_sources: NO_CLAUDE, errors: [{ source_id: 'claude', code: 'model_source_unavailable', error: 'not provided' }] }
        : { items: [], model_sources: NO_CLAUDE, read_state: 'ok' });
    const mainPage = (settings, answer = () => offered) => readsPage(t, settings, { mainNote: true, answer });
    const note = (page) => page.host.querySelector('[data-model-claude-note]');
    // The fixture keeps text as written in the markup, entities included.
    const words = (node) => node.textContent.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, '&');

    // Reading the conditions is in place: a later read keeps the open fold and the typed model, and saves nothing.
    const draft = await mainPage({ OUROBOROS_MODEL: claude });
    const fold = note(draft).querySelector('details');
    assert.ok(!fold.open, 'folded until asked');
    assert.match(words(note(draft).querySelector('span')), /With Usage credits on, .*cost extra\. Check Settings › Usage on claude\.ai/);
    fold.open = true;
    const field = draft.host.querySelector('[data-model-role-model]');
    field.disabled = true;  // no layout in this stub: a disabled field never opens the chooser's popup, the editor still reads it
    field.value = 'claude-typed';
    await field.fire('input', { target: field });
    const changes = draft.changes();
    await draft.editor.refreshCatalogs();
    await draft.settle();
    assert.equal(note(draft).querySelector('details'), fold);
    assert.deepEqual([fold.open, field.value, draft.changes()], [true, 'claude-typed', changes]);

    // Chosen on the page from another subscription, and left again for a key.
    const picking = await mainPage({ OUROBOROS_MODEL: 'claudexor::codex=gpt-test' });
    const choose = async (value) => {
        const source = picking.host.querySelector('[data-model-role-source]');
        source.value = value;
        await source.fire('change', { target: source });
        await picking.settle();
        return note(picking).hidden;
    };
    assert.deepEqual([note(picking).hidden, await choose('subscription:claude'), await choose('api:anthropic')], [true, false, true]);

    // The saved choice's route, so it stands while the list is not read or the engine refuses the source.
    for (const answer of [() => new Error('engine offline'), refused]) {
        const page = await mainPage({ OUROBOROS_MODEL: claude }, answer);
        assert.match(page.status(), /could not be read|does not offer Claude Code/);
        assert.equal(note(page).hidden, false);
        const said = words(note(page));
        assert.ok(said.startsWith(CLAUDE_MAIN_NOTE), said);
        assert.match(said, /Accounts and keys › Claude Code/, 'where its conditions live');
        for (const part of [meta, ...more.split('\n\n')]) assert.ok(said.includes(part), part);
    }

    // A key's Claude, another subscription, Claude Code on another computer and the local runtime say nothing of it.
    for (const [route, extra] of [['anthropic::claude-opus-5-6', { ANTHROPIC_API_KEY: 'k' }], ['claudexor::codex=gpt-test', {}],
        ['claudexor@vps::claude=claude-opus-5-6', {}], [claude, { USE_LOCAL_MAIN: true }]]) {
        const page = await mainPage({ OUROBOROS_MODEL: route, ...extra });
        assert.deepEqual([note(page).hidden, note(page).textContent], [true, ''], route);
    }
    // Another role's page draws no such line, nor does a host without Settings' Main note (setup's list, the wait card).
    const light = await readsPage(t, { OUROBOROS_MODEL: 'openai::m', OUROBOROS_MODEL_LIGHT: claude },
        { slot: 'light', mainNote: true, answer: () => offered });
    const setup = await readsPage(t, { OUROBOROS_MODEL: claude }, { only: false, slots: ['main'], answer: () => offered });
    assert.deepEqual([note(light), note(setup)], [null, null]);
});

test('what only the recovering engine refused is no failed read: it is said calmly, with no press, and read again later', async (t) => {
    const refusal = { items: [], model_sources: [], errors: [{ provider_id: 'claudexor', source_id: '', code: 'daemon_recovery_only', error: 'recovery only' }] };
    const engine = (servingMode) => ({ daemon: { state: 'running', servingMode } });
    const AWAITED = 'Subscription models are read here once Claudexor is ready.';
    const options = (page) => page.host.querySelector('[data-model-role-source]').innerHTML;
    for (const only of [true, false]) {
        const store = { snapshot: engine('recovery_only'), error: '', accountsKnown: false, subscribe: () => () => {} };
        let answer = refusal;
        const page = await readsPage(t, MAIN_ON_CODEX, { only, ...(only ? {} : { slots: ['main'] }), store, answer: () => answer });
        assert.equal(page.status(), AWAITED, 'once, though the sources and the row\'s own list were both refused');
        assert.equal(page.retry().hidden, true, 'the engine would refuse the press');
        assert.doesNotMatch(options(page) + page.status(), /could not be read|Read again/);
        // The status is lost, or the engine serves and the reads it refused were not made again yet: nothing promises
        // a read by itself, and the press stands.
        for (const [snapshot, error] of [[engine('recovery_only'), 'HTTP 502'], [engine('normal'), '']]) {
            Object.assign(store, { snapshot, error });
            page.editor.adoptCatalog({});
            assert.doesNotMatch(options(page) + page.status(), /are read here/);
            assert.match(page.status(), /could not be read/);
            assert.equal(page.retry().hidden, false);
        }
        store.error = '';
        // The engine serves and the reads answer: the line has nothing left to say of them.
        store.snapshot = engine('normal');
        answer = CODEX_TIERS;
        await page.editor.refreshCatalogs({ force: true });
        assert.doesNotMatch(page.status(), /are read here/);
        // Another failure during a recovery is a failure still.
        store.snapshot = engine('recovery_only');
        answer = { ...refusal, errors: [{ ...refusal.errors[0], code: 'catalog_unavailable', error: 'broken' }] };
        await page.editor.refreshCatalogs({ force: true });
        assert.match(page.status(), /Subscription sources could not be read/);
        assert.equal(page.retry().hidden, false);
        page.close();
    }
    // A role on an API model reads its own list, and its source list names what is still to be read.
    const api = await readsPage(t, { OUROBOROS_MODEL: 'openai::m' }, { answer: () => refusal,
        store: { snapshot: engine('recovery_only'), error: '', accountsKnown: false, subscribe: () => () => {} } });
    assert.match(options(api), new RegExp(AWAITED));
    assert.doesNotMatch(options(api), /press Read again/);
});

// A Claude Code turned on that this engine does not have yet is not in the source list: Main's page says the next step
// from the status alone, so a list not read hides nothing, and follows the reads made anyway.
test('Main says what a Claude Code turned on still waits for, before and after the list is read, and only there', async (t) => {
    const saved = { OUROBOROS_MODEL: 'claudexor::codex=gpt-test', OUROBOROS_CLAUDE_MODEL_SOURCE: true };
    const engine = (given, extra = {}) => ({ daemon: { state: 'running', self_started: true, claude_model_source: { given }, ...extra } });
    const without = { items: [], model_sources: NO_CLAUDE, read_state: 'ok' };
    const offered = { ...without, model_sources: [...NO_CLAUDE, { id: 'claude', label: 'Claude', credentialHarness: 'claude' }] };
    const owed = 'Claude Code is turned on. The running Claudexor was started without it. '
        + 'Restart Claudexor in Settings › Accounts and keys › Claude Code to apply it.';
    const open = async (settings, { daemon = engine(false), answer = () => without, ...options } = {}) => {
        const store = { snapshot: daemon, error: '', accountsKnown: true, subscribe(listener) { store.changed = listener; return () => {}; } };
        const page = await readsPage(t, settings, { mainNote: true, store, answer, ...options });
        page.editor.mount();
        const node = page.host.querySelector('[data-model-claude-step]');
        return { ...page, store, node, said: () => (node.hidden ? null : [node.dataset.tone, node.textContent]),
            now: (snapshot, error = '') => { Object.assign(store, { snapshot, error }); store.changed(); } };
    };
    // The list failed, then has no Claude Code, then a new start recovers, lists none either and at last offers it.
    let list = new Error('engine offline');
    const page = await open(saved, { answer: () => list });
    assert.deepEqual(page.said(), ['warn', owed]);
    list = without;
    await page.editor.refreshCatalogs({ force: true });
    assert.deepEqual(page.said(), ['warn', owed]);
    page.reads.length = 0;
    page.now(engine(true, { servingMode: 'recovery_only' }));
    assert.deepEqual(page.said(), ['muted', 'Claude Code is turned on. Claudexor is still recovering after its start. '
        + 'What it offers is read here once it is ready.']);
    list = { items: [], model_sources: [], errors: [{ provider_id: 'claudexor', source_id: '', code: 'daemon_recovery_only', error: 'recovery only' }] };
    await page.editor.refreshCatalogs({ force: true });
    assert.deepEqual([page.said(), page.status()], [null, 'Subscription models are read here once Claudexor is ready.'], 'one sentence says the wait');
    page.now(engine(false, { servingMode: 'recovery_only' }));
    assert.equal(page.said()[0], 'warn', 'a choice the running engine does not have is said all the same');
    page.reads.length = 0;
    page.now(engine(true, { servingMode: 'recovery_only' }), 'HTTP 502');
    assert.match(page.said()[1], /Could not read Claudexor’s status\. Claude Code availability is unknown\.$/);
    assert.deepEqual([page.reads, page.changes()], [[], 0], 'the step follows the status, reads nothing and changes no draft');
    page.now(engine(true));
    list = without;
    await page.editor.refreshCatalogs({ force: true });
    assert.deepEqual(page.said(), ['warn', 'Claude Code is turned on. Claudexor was started with Claude Code on but lists no '
        + 'Claude Code models. Check its version in Settings › Accounts and keys › Claude Code.']);
    list = offered;
    await page.editor.refreshCatalogs({ force: true });
    assert.equal(page.said(), null);

    // Main already on Claude Code: the step beside it says where, so the refusal under the row does not say it again.
    const refused = await open({ ...saved, OUROBOROS_MODEL: 'claudexor::claude=claude-opus-5-6[1m]' }, {
        answer: (url) => (url.includes('source_id=claude') ? { items: [], model_sources: NO_CLAUDE,
            errors: [{ source_id: 'claude', code: 'model_source_unavailable', error: 'not provided' }] } : without) });
    assert.deepEqual(refused.said(), ['warn', owed]);
    assert.equal(refused.status(), 'This engine does not offer Claude Code. Your selection is kept.');

    // Turned off, or Main on the local runtime: nothing waits here. Another role and setup's list have no such line.
    assert.equal((await open({ ...saved, OUROBOROS_CLAUDE_MODEL_SOURCE: false })).said(), null);
    assert.equal((await open({ ...saved, USE_LOCAL_MAIN: true })).said(), null);
    assert.equal((await open(saved, { slot: 'light' })).node, null);
    assert.equal((await open(saved, { only: false, slots: ['main'], mainNote: false })).node, null);
});

test('a saved account that no model source can use says so', async (t) => {
    const account = { profile: { harness_id: 'codex', profile_id: 'work-key', display_name: 'Work key',
        credential_kind: 'api_key', enabled: true } };
    const page = await readsPage(t, { OUROBOROS_MODEL: 'claudexor::codex=gpt-test', OUROBOROS_MODEL_ACCOUNTS: { main: 'work-key' } }, {
        store: { snapshot: { profiles: { profiles: [account] } }, accountsKnown: true },
        answer: () => ({ items: [], model_sources: NO_CLAUDE, read_state: 'ok' }) });
    assert.equal(page.status(), 'Work key is not signed in through Claudexor, so a model cannot use it. Choose another account.');
    assert.equal(page.host.querySelector('[data-model-role-status]').dataset.tone, 'warn');
});
