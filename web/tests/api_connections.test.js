// Several API keys per provider (OUROBOROS_CONNECTIONS): every key the owner adds under Accounts is its own
// source in each picker, spelled `kind@name::model` by the editor, and a saved choice whose key is turned
// off or removed stays visible and is never swapped for another key. The Accounts rows render from the same
// document. Fixtures follow the settings API contract (`_meta.connections`, masked row secrets).
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import {
    apiConnections, apiProviderLabel, changeRouteChoice, composeModelSource, configuredApiProviders, connectionDefaults,
    decodeRouteChoice, encodeRouteChoice, parseModelSource, routeChoiceGroups, routeModelFields,
    routeModelInputHtml, routeModelSuggestions, routeSupportsAccount, routeTargetFromModel, setupProviderProfile, sourceIdentityLabel,
    subscriptionSlotDefaults,
} from '../modules/route_editor_primitives.js';
import { modelSourceGroups, sourceChoice, sourceFromChoice } from '../modules/model_roles.js';
import { adoptConnectionLabels, connectionLabel, routeConnectionId } from '../modules/connection_labels.js';
import { PROVIDER_CARDS, PROVIDER_SECRET_KEYS, connectionRowHtml, providerSettingsCard } from '../modules/settings_provider_cards.js';
import { otherKeyRows } from '../modules/settings_accounts.js';
import { rowById } from '../modules/settings_rows.js';
import { isQwenCloudRow } from '../modules/qwencloud_preset.js';

// Setup retains the shared provider cards, each with its keys and forms.
const renderSettingsPage = () => PROVIDER_CARDS.map(providerSettingsCard).join('');
import {
    cacheHintsNote, connectionNameFor, connectionRowFacts, connectionRows, connectionUsage, keyHeads,
} from '../modules/settings_connections.js';
import { renderLiveCardMeta } from '../modules/chat_activity.js';
import { buttonsIn } from './helpers/button_html.js';
import { overlaid } from './helpers/overlay_page.js';

const { contract } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url)));
const entry = (kind, name, { label = '', enabled = true, configured = true, source = 'settings' } = {}) => ({
    kind, name, label, builtin: !name, enabled, configured, source,
    id: name ? `${kind}@${name}` : kind,
    display: name ? `${apiProviderLabel(kind, contract.providerProfiles)} · ${label || name}` : apiProviderLabel(kind, contract.providerProfiles),
});
// The owner's install of the mockups: a second OpenRouter account, a keyless local server, a turned-off one.
const CONNECTIONS = [
    entry('openrouter', ''), entry('openrouter', 'claude-credits', { label: 'Claude credits' }),
    entry('openai', '', { configured: false, source: 'none' }),
    entry('anthropic', '', { source: 'environment' }),
    entry('openai-compatible', '', { configured: false, source: 'none' }),
    entry('openai-compatible', 'local-vllm', { label: 'Local vLLM' }),
    entry('openai-compatible', 'gigaagent', { label: 'GigaAgent', enabled: false }),
];
const SETTINGS = {
    OPENROUTER_API_KEY: 'sk-or-v1...',
    OUROBOROS_MODEL: 'openrouter@claude-credits::anthropic/claude-opus-5.5',
    OUROBOROS_MODEL_LIGHT: 'claudexor::codex=gpt-6.1-sol',
    OUROBOROS_MODEL_FALLBACKS: 'anthropic/claude-opus-5.5, openai-compatible@gigaagent::giga-max',
    OUROBOROS_CONNECTIONS: [
        { kind: 'openrouter', name: 'claude-credits', label: 'Claude credits', api_key: 'sk-or-v1...' },
        { kind: 'openai-compatible', name: 'local-vllm', label: 'Local vLLM', base_url: 'http://127.0.0.1:8000/v1' },
        { kind: 'openai-compatible', name: 'gigaagent', label: 'GigaAgent', enabled: false,
            base_url: 'https://gigaagent.example.com/v1', api_key: 'ga-live-...' },
    ],
    _meta: { connections: CONNECTIONS },
};
const api = (target, kind = 'api_model') => ({ kind, target_id: target });
const apiGroup = (groups) => groups.find((group) => group.label === 'API keys').options;

test('the API keys group lists one source per enabled connection that holds its key, in the server order', () => {
    const providers = configuredApiProviders(SETTINGS, contract.providerProfiles);
    assert.deepEqual(providers, [
        { id: 'openrouter', label: 'OpenRouter' },
        { id: 'openrouter@claude-credits', label: 'OpenRouter · Claude credits' },
        { id: 'anthropic', label: 'Anthropic' },
        { id: 'openai-compatible@local-vllm', label: 'OpenAI-compatible endpoint · Local vLLM' },
    ]);
    const options = apiGroup(routeChoiceGroups({ providers, connections: apiConnections(SETTINGS) }));
    assert.deepEqual(options.map((option) => option.value), [
        'api:openrouter', 'api:openrouter@claude-credits', 'api:anthropic', 'api:openai-compatible@local-vllm', '',
    ]);
    assert.equal(options.at(-1).label, 'Add a key in Accounts for more');
    for (const option of options) assert.ok(!option.value.includes('::'), option.value);
    // A document without the list (the first-run wizard's flat draft) still names its built-in keys.
    assert.deepEqual(configuredApiProviders({ OPENROUTER_API_KEY: 'k' }).map((provider) => provider.id), ['openrouter']);
    assert.deepEqual(apiConnections({}).filter((connection) => connection.configured), []);
});

test('Source leads with Hopscotch only for profiled keys, and no two names read alike', () => {
    const row = { kind: 'openai-compatible', label: 'Hopscotch', base_url: 'https://api.hopscotchlabs.ai/v1', api_key: 'k' };
    const rows = [{ ...row, name: 'own', profile: 'hopscotch' }, { ...row, name: 'work', label: 'Team', profile: 'hopscotch' },
        { ...row, name: 'led', label: 'Hopscotch · Team', profile: 'hopscotch' }, { ...row, name: 'manual' }];
    const draft = { OUROBOROS_CONNECTIONS: rows };
    for (const doc of [draft, { ...draft, _meta: { connections: rows.map((r) => entry(r.kind, r.name, r)) } }]) {
        const args = { providers: configuredApiProviders(doc), connections: apiConnections(doc) };
        for (const groups of [routeChoiceGroups(args), modelSourceGroups(args)]) {
            assert.deepEqual(apiGroup(groups).filter((item) => item.value).map((item) => item.label),
                ['Hopscotch', 'Hopscotch · Team', 'Hopscotch · Hopscotch · Team', 'OpenAI-compatible endpoint · Hopscotch']);
        }
    }
});

test('a saved key that cannot send stays selectable, says why, and is never replaced by another key', () => {
    const connections = apiConnections(SETTINGS);
    const providers = configuredApiProviders(SETTINGS);
    const saved = (choice) => apiGroup(routeChoiceGroups({ providers, connections, currentChoice: choice }))
        .filter((option) => option.value === choice);
    assert.deepEqual(saved('api:openai-compatible@gigaagent'),
        [{ value: 'api:openai-compatible@gigaagent', label: 'OpenAI-compatible endpoint · GigaAgent (off)' }]);
    assert.deepEqual(saved('api:openrouter@old-team'), [{ value: 'api:openrouter@old-team', label: 'OpenRouter · old-team (removed)' }]);
    assert.deepEqual(saved('api:openai'), [{ value: 'api:openai', label: 'OpenAI (no key)' }]);
    // An offered key is never listed twice by the rescue.
    assert.equal(saved('api:openrouter@claude-credits').length, 1);
    // The Models editor keeps the saved source on a row that names a turned-off key.
    const fallback = modelSourceGroups({ providers, connections, current: 'openai-compatible@gigaagent', providerProfiles: contract.providerProfiles });
    assert.equal(sourceChoice('openai-compatible@gigaagent'), 'api:openai-compatible@gigaagent');
    assert.ok(apiGroup(fallback).some((option) => option.value === 'api:openai-compatible@gigaagent' && /\(off\)$/.test(option.label)));
    assert.equal(sourceFromChoice('api:openrouter@claude-credits'), 'openrouter@claude-credits');
});

test('compact Source choices put the Kimi plan before the intact key name in Agents and Models', () => {
    const label = 'Research · Pay as you go & Membership (off) · a very long team name';
    const kind = 'openai-compatible';
    const rows = [
        { kind, name: 'personal', label, profile: 'kimi-code', base_url: 'https://api.kimi.ai/coding/v1', api_key: 'k' },
        { kind, name: 'metered', label, profile: 'kimi-payg', base_url: 'https://api.moonshot.ai/v1', api_key: 'k' },
        { kind, name: 'plain', label, base_url: 'https://api.moonshot.ai/v1' },
    ];
    const ids = rows.map((row) => `${row.kind}@${row.name}`);
    const expected = [
        { value: `api:${ids[0]}`, label: `Kimi Membership · ${label}`, authored: true },
        { value: `api:${ids[1]}`, label: `Kimi Pay as you go · ${label}`, authored: true },
        { value: `api:${ids[2]}`, label: `OpenAI-compatible endpoint · ${label}`, authored: true },
    ];
    const args = (doc) => ({ providers: configuredApiProviders(doc), connections: apiConnections(doc) });
    const draft = { OUROBOROS_CONNECTIONS: rows };
    const saved = { ...draft, _meta: { connections: rows.map((row) => entry(row.kind, row.name, row)) } };
    for (const doc of [draft, saved]) {
        assert.deepEqual(apiGroup(routeChoiceGroups(args(doc))).slice(0, -1), expected);
        assert.deepEqual(apiGroup(modelSourceGroups(args(doc))).slice(0, -1), expected);
        assert.equal(apiProviderLabel(ids[0], {}, args(doc).connections), `OpenAI-compatible endpoint · ${label} · membership key`);
        assert.equal(apiProviderLabel(ids[1], {}, args(doc).connections), `OpenAI-compatible endpoint · ${label} · pay as you go`);
    }
    const off = args({ ...saved, OUROBOROS_CONNECTIONS: [rows[0], { ...rows[1], enabled: false }, rows[2]] });
    assert.ok(!apiGroup(routeChoiceGroups(off)).some((option) => option.value === expected[1].value));
    const held = { value: expected[1].value, label: `${expected[1].label} (off)` };
    assert.deepEqual(apiGroup(routeChoiceGroups({ ...off, currentChoice: held.value })).find((option) => option.value === held.value), held);
    assert.deepEqual(apiGroup(modelSourceGroups({ ...off, current: ids[1] })).find((option) => option.value === held.value), held);
});

test('an added key round-trips through the editor-authored spelling `kind@name::model`', () => {
    const value = 'openrouter@claude-credits::anthropic/claude-opus-5.5';
    assert.deepEqual(parseModelSource(value), { source: 'openrouter@claude-credits', model: 'anthropic/claude-opus-5.5' });
    assert.equal(composeModelSource('openrouter@claude-credits', 'anthropic/claude-opus-5.5'), value);
    assert.equal(composeModelSource('openai-compatible@local-vllm', 'qwen3-coder'), 'openai-compatible@local-vllm::qwen3-coder');
    // The built-in key keeps today's spelling; its long form is the same source.
    assert.equal(composeModelSource('openrouter', 'anthropic/claude-opus-5.5'), 'anthropic/claude-opus-5.5');
    assert.equal(composeModelSource('anthropic', 'claude-opus-5.5'), 'anthropic::claude-opus-5.5');
    assert.deepEqual(parseModelSource('anthropic@default::claude-opus-5.5'), { source: 'anthropic', model: 'claude-opus-5.5' });
    assert.equal(parseModelSource('openrouter@default::openai/gpt-6').source, 'openrouter');
    // The source choice carries the key and never a `::`; picking a key leaves an empty draft on it.
    assert.equal(encodeRouteChoice({ route: api(value) }), 'api:openrouter@claude-credits');
    assert.deepEqual(decodeRouteChoice('api:openrouter@claude-credits'), { kind: 'api_model', provider: 'openrouter@claude-credits' });
    assert.deepEqual(changeRouteChoice(api('anthropic/claude-opus-5.5'), 'api:openrouter@claude-credits'),
        { kind: 'api_model', target_id: 'openrouter@claude-credits::' });
    assert.equal(routeTargetFromModel(api('openrouter@claude-credits::'), 'openai/gpt-6'), 'openrouter@claude-credits::openai/gpt-6');
    assert.equal(routeTargetFromModel(api(value), ''), 'openrouter@claude-credits::');
    const fields = routeModelFields(api(value), [], { connections: apiConnections(SETTINGS) });
    assert.equal(fields.model, 'anthropic/claude-opus-5.5');
    assert.equal(fields.provider, 'openrouter@claude-credits');
    assert.equal(fields.providerLabel, 'OpenRouter · Claude credits');
    // An API key is a source, never a subscription account: the Account select stays off it.
    assert.equal(routeSupportsAccount(api(value)), false);
});

test("the model chooser lists the chosen key's own catalog; the same model on two keys stays two entries", () => {
    const catalog = [
        { value: 'anthropic/claude-opus-5.5', provider: 'openrouter' },
        { value: 'openrouter@claude-credits::anthropic/claude-opus-5.5', provider: 'openrouter@claude-credits' },
        { value: 'openrouter@claude-credits::openai/gpt-6', provider: 'openrouter@claude-credits' },
        { value: 'openai-compatible@local-vllm::qwen3-coder', provider: 'openai-compatible@local-vllm' },
    ];
    assert.deepEqual(routeModelSuggestions(api('openrouter@claude-credits::'), catalog), ['anthropic/claude-opus-5.5', 'openai/gpt-6']);
    assert.deepEqual(routeModelSuggestions(api(''), catalog), ['anthropic/claude-opus-5.5']);
    assert.deepEqual(routeModelSuggestions(api('openai-compatible@local-vllm::'), catalog), ['qwen3-coder']);
    const html = routeModelInputHtml('data-model', api('openrouter@claude-credits::'), catalog, 'models');
    assert.match(html, /data-model-selection-value="openrouter@claude-credits::openai\/gpt-6"/);
    assert.doesNotMatch(html.replace(/ data-model-selection-value="[^"]*"/g, ''), /openrouter@|::|qwen3/,
        'the chooser shows models only, of this key only');
});

test("a route names its key in the owner's words: the chip, and the task card's model line", () => {
    const connections = apiConnections(SETTINGS);
    assert.equal(sourceIdentityLabel(api('openrouter@claude-credits::anthropic/claude-opus-5.5'), { connections }),
        'API · OpenRouter · Claude credits');
    assert.equal(sourceIdentityLabel(api('anthropic/claude-opus-5.5'), { connections }), 'API · OpenRouter');
    // Without the document the stored name still tells the keys apart.
    assert.equal(sourceIdentityLabel(api('openrouter@claude-credits::x')), 'API · OpenRouter · claude-credits');

    assert.equal(routeConnectionId('openrouter@claude-credits::anthropic/claude-opus-5.5'), 'openrouter@claude-credits');
    for (const builtin of ['anthropic/claude-opus-5.5', 'anthropic::claude-opus-5.5', 'openrouter@default::x',
        'claudexor::codex=gpt-6', 'model@tag', '']) assert.equal(routeConnectionId(builtin), '', builtin);
    assert.equal(connectionLabel('openrouter@claude-credits'), 'claude-credits', 'the stored name until a read names it');
    adoptConnectionLabels(CONNECTIONS);
    assert.equal(connectionLabel('openrouter@claude-credits'), 'Claude credits');
    assert.equal(connectionLabel(''), '');

    const priorDocument = globalThis.document;
    globalThis.document = { createElement: () => ({ textContent: '', get innerHTML() { return this.textContent; } }) };
    try {
        const card = (agentModel) => {
            const record = { finished: true, metaEl: { innerHTML: '', isConnected: true } };
            renderLiveCardMeta(record, { agentModel });
            return record.metaEl.innerHTML;
        };
        assert.match(card('openrouter@claude-credits::anthropic/claude-opus-5.5'), /claude-opus-5\.5 · Claude credits/);
        assert.doesNotMatch(card('anthropic/claude-opus-5.5'), /·\s*(Default|OpenRouter)/, 'the built-in key adds nothing');
        // Audit 05.11 (U007): a Claudexor route names its model, never its stored spelling `codex=…`.
        assert.match(card('claudexor::codex=gpt-6-astra'), /gpt-6-astra/);
        assert.doesNotMatch(card('claudexor::codex=gpt-6-astra'), /codex=|claudexor/);
        const unobserved = { finished: true, metaEl: { innerHTML: '', isConnected: true },
            modelExecution: { source: 'none', requested_model: 'claudexor::codex=gpt-6-astra' } };
        renderLiveCardMeta(unobserved);
        assert.match(unobserved.metaEl.innerHTML, /Requested gpt-6-astra · execution not observed/);
        // An observed execution names the key it actually used, not the requested one.
        const record = { finished: true, metaEl: { innerHTML: '', isConnected: true }, modelExecution: {
            source: 'usable_solve_response', requested_model: 'anthropic/claude-opus-5.5',
            used_model: 'openai-compatible@local-vllm::qwen3-coder', reported_model: '' } };
        renderLiveCardMeta(record, { agentModel: 'anthropic/claude-opus-5.5' });
        assert.match(record.metaEl.innerHTML, /qwen3-coder[^<]*· Local vLLM/);
    } finally {
        globalThis.document = priorDocument;
        adoptConnectionLabels([]);
    }
});

test('setup renders one card per provider with its Default row, and an added row with its own fields', () => {
    const html = renderSettingsPage();
    assert.equal([...html.matchAll(/data-connection-add="([^"]+)"/g)].length, PROVIDER_CARDS.length);
    assert.equal([...html.matchAll(/data-connection-row data-kind="[^"]+" data-builtin="1"/g)].length, PROVIDER_CARDS.length);
    // The built-in key keeps its flat setting, with one input per key on the whole page.
    for (const field of contract.providerFields.filter((field) => field.inputType === 'password')) {
        assert.equal(html.split(`data-secret-setting="${field.settingKey}"`).length - 1, 1, field.settingKey);
    }
    assert.match(html, /id="s-openrouter" name="OPENROUTER_API_KEY" data-secret-setting="OPENROUTER_API_KEY"/);
    // A provider's key has one home, its own page: the other keys of Accounts and keys never list one, even when a
    // skill asks for it or it was stored as a key of the owner's own.
    const others = otherKeyRows({ _meta: { custom_secret_keys: ['OPENAI_API_KEY', 'TEAM_HOOK'] } },
        [{ name: 'one', grants: { requested_keys: [...PROVIDER_SECRET_KEYS, 'GITHUB_TOKEN', 'SLACK_TOKEN'] } }]).map((row) => row.id);
    for (const key of PROVIDER_SECRET_KEYS) assert.ok(!others.includes(key), key);
    assert.deepEqual(others, ['GITHUB_TOKEN', 'GITHUB_REPO', 'SLACK_TOKEN', 'TEAM_HOOK']);
    // The network password has one control, a row beside the choice it guards (Host computer), not a field here.
    assert.doesNotMatch(others.join(' ') + html, /OUROBOROS_NETWORK_PASSWORD/);
    assert.deepEqual([rowById('OUROBOROS_NETWORK_PASSWORD').page, rowById('OUROBOROS_SERVER_HOST').page], ['computer', 'computer']);

    const compatible = PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible');
    const row = connectionRowHtml(compatible, { uid: 'compatible-7', name: 'gigaagent', label: 'GigaAgent', enabled: false,
        values: { base_url: 'https://gigaagent.example.com/v1', api_key: 'ga-live-...' } });
    assert.match(row, /data-uid="compatible-7" data-name="gigaagent" data-enabled="0"/);
    assert.match(row, /<strong data-connection-title data-i18n-skip>GigaAgent<\/strong>/);
    assert.match(row, /data-connection-label value="GigaAgent"/);
    // A row secret arrives masked and is kept as shown; it is no flat setting.
    assert.match(row, /data-connection-field="api_key"[^>]*value="ga-live-\.\.\." data-applied-value="ga-live-\.\.\."[^>]*class="secret-input ui-control" type="password"/);
    assert.match(row, /data-connection-field="base_url"[^>]*value="https:\/\/gigaagent\.example\.com\/v1"/);
    assert.doesNotMatch(row, /data-secret-setting/);
    assert.match(row, />Enable<\/button>/);
    // Every field's accessible name says whose key it is.
    assert.match(row, /aria-label="OpenAI Compatible GigaAgent API key"/);
    const draft = connectionRowHtml(PROVIDER_CARDS[0], { uid: 'openrouter-8', draft: true });
    assert.match(draft, /data-draft="1"/);
    assert.match(draft, />New OpenRouter key</);
    assert.match(draft, /placeholder="e\.g\. Claude credits"/);
    // Values are escaped where they are written.
    assert.match(connectionRowHtml(PROVIDER_CARDS[0], { uid: 'x', label: '<b>"x"</b>' }), /value="&lt;b&gt;&quot;x&quot;&lt;\/b&gt;"/);
    // Remove wears the danger tone every Remove of a saved thing wears (DESIGN principle 4); Test and Disable stay neutral.
    for (const html of [row, draft, connectionRowHtml(PROVIDER_CARDS[0])]) {
        assert.deepEqual(buttonsIn(html, 'data-connection-remove').map(({ tone, words }) => [tone, words]), [['btn-danger', 'Remove']]);
        assert.deepEqual(['data-connection-test', 'data-connection-toggle'].map((act) => buttonsIn(html, act)[0]?.tone), ['btn-default', 'btn-default']);
    }
});

test('a key\'s own label and an unknown stored word are never asked of the translator; the field\'s name and the sentence are', () => {
    const openai = PROVIDER_CARDS.find((card) => card.kind === 'openai');
    const { page, asked } = overlaid(() => connectionRowHtml(openai, { uid: 'a', name: 'quill', label: 'Quill', values: { api_surface: 'quill-api' } })
        + connectionRowHtml(openai, { uid: 'b', name: 'settings', label: 'Settings' }) + connectionRowHtml(openai));
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    const names = (field) => page.querySelectorAll(`[data-connection-field="${field}"]`).map((node) => node.getAttribute('aria-label'));
    assert.deepEqual(names('api_key'), ['OpenAI Quill API key', 'OpenAI Settings API key', 'OpenAI API key']);
    assert.deepEqual(page.querySelectorAll('.ui-segment-group').map((node) => node.getAttribute('aria-label')), ['OpenAI Quill API', 'OpenAI Settings API']);
    assert.deepEqual(page.querySelectorAll('[data-connection-title]').map((node) => node.textContent), ['Quill', 'Settings', 'Default']);
    assert.match(page.querySelector('[data-connection-choice-note]').textContent, /^Saved value “quill-api” is none of these\. Choose one\.$/);
    for (const key of ['API key', 'API', 'OpenAI API key', 'Saved value “{value}” is none of these. Choose one.']) assert.ok(asked.includes(key), `${key} is asked for`);
});

test('a row says what is true of its key now: status, use, and who provides it', () => {
    assert.deepEqual(connectionRowFacts({ enabled: true, configured: true, source: 'settings', usedBy: ['Main', 'Fallback 2'] }),
        { tone: 'ok', label: 'Ready', meta: 'Enabled · used by Main, Fallback 2' });
    assert.deepEqual(connectionRowFacts({ enabled: true, configured: true, source: 'environment' }),
        { tone: 'ok', label: 'Ready', meta: 'Provided by environment · not used by any role' });
    assert.deepEqual(connectionRowFacts({ enabled: false, configured: true, usedBy: ['Fallback 2'] }),
        { tone: 'neutral', label: 'Disabled', meta: 'Named by Fallback 2 · nothing is sent through it' });
    assert.deepEqual(connectionRowFacts({ enabled: false }),
        { tone: 'neutral', label: 'Disabled', meta: 'Not used by any role · nothing is sent through it' });
    assert.deepEqual(connectionRowFacts({ enabled: true, configured: false, usedBy: ['Light'] }),
        { tone: 'neutral', label: 'No key', meta: 'Used by Light' });
    assert.deepEqual(connectionRowFacts({ draft: true, usedBy: ['Main'] }), { tone: 'neutral', label: 'Not saved', meta: '' });
    // A built-in compatible row served by the legacy pair names that address and where it is edited.
    const legacyAddress = 'http://127.0.0.1:8080/v1';
    assert.deepEqual(connectionRowFacts({ configured: true, usedBy: ['Main'], legacyAddress }), { tone: 'ok', label: 'Ready',
        meta: 'Legacy OpenAI Base URL http://127.0.0.1:8080/v1 with the OpenAI API key · change the address in Settings → Accounts and keys · used by Main' });
    assert.deepEqual(connectionRowFacts({ configured: false, usedBy: ['Main'], legacyAddress }), { tone: 'neutral', label: 'No key',
        meta: 'Legacy OpenAI Base URL http://127.0.0.1:8080/v1 with the OpenAI API key · change the address in Settings → Accounts and keys · used by Main' });
    assert.equal(connectionRowFacts({ configured: true, source: 'environment', legacyAddress }).meta,
        'Provided by environment · not used by any role');
    assert.equal(connectionRowFacts({ enabled: false, legacyAddress }).label, 'Disabled');
    assert.equal(connectionRowFacts({ draft: true, legacyAddress }).meta, '', 'an edited row says nothing it cannot vouch for');

    const usage = connectionUsage({ ...SETTINGS, OUROBOROS_SUBAGENTS: { items: [
        { route: { kind: 'api_model', target_id: 'openrouter@claude-credits::openai/gpt-6' } },
        { route: { kind: 'agent_session', target_id: 'codex=gpt-6' } },
        { route: { kind: 'api_model', target_id: 'openai/gpt-6' } },
        { route: { kind: 'api_model', target_id: 'anthropic/claude-opus-5.5' } },
    ] } }, contract.modelSlots);
    // Roles by name, Agents rows as one count: a long roster never turns the line into a list.
    assert.deepEqual(usage.get('openrouter@claude-credits'), ['Main', '1 agent']);
    assert.deepEqual(usage.get('openrouter'), ['Fallback 1', '2 agents']);
    assert.deepEqual(usage.get('openai-compatible@gigaagent'), ['Fallback 2']);
    assert.equal(usage.has('subscription:codex'), false, 'subscriptions are not API keys');

    // A learned refusal of cache hints is a quiet fact, shown only when the server reports one.
    assert.equal(cacheHintsNote({ id: 'openai-compatible@local-vllm' }), '');
    assert.match(cacheHintsNote({ cache_hints: { refused: true, learned_at: '2026-10-20T10:00:00Z' } }),
        /^Cache hints: refused by this server since /);
    assert.equal(cacheHintsNote({ cache_hints: { refused: false } }), '');
});

test('Accounts names a saved Second check using its API key, and skips the local spelling', (t) => {
    t.after(() => adoptConnectionLabels([]));
    const id = 'openai-compatible@local-vllm';
    const meta = (model) => keyHeads({ ...SETTINGS, OUROBOROS_MODEL_SAFETY_RECHECK: model })
        .keys.find((key) => key.id === id).meta;
    assert.equal(meta(`${id}::checker`), 'Second check');
    assert.equal(meta(`${id}::checker (local)`), 'No role uses it');
    assert.equal(meta(''), 'No role uses it');
});

test('the model of a key\'s last test stands in its head and is never asked of the translator', (t) => {
    t.after(() => adoptConnectionLabels([]));
    const id = 'openai-compatible@local-vllm';
    const settings = { ...SETTINGS, _meta: { connections: CONNECTIONS.map((row) => ({ ...row, edit_revision: `r-${row.id}` })) } };
    const tests = new Map([[id, { text: 'Works', tone: 'ok', revision: `r-${id}`, model: 'quill/glm-9' }]]);
    const { page, asked } = overlaid(() => `<p>${keyHeads(settings, { tests }).keys.find((key) => key.id === id).meta}</p>`);
    assert.match(page.textContent, /^Last Test model: quill\/glm-9 · /);
    assert.deepEqual([asked.includes('Last Test model: {model}'), asked.filter((key) => /quill/.test(key))], [true, []]);
});

test('a new key takes a stored name from its label once; the setting reads safely', () => {
    assert.equal(connectionNameFor('Claude credits'), 'claude-credits');
    assert.equal(connectionNameFor('  Crédits — équipe 2 '), 'credits-equipe-2');
    assert.equal(connectionNameFor('Default'), 'default-2', '`default` is the built-in key');
    assert.equal(connectionNameFor('Claude credits', ['claude-credits', 'claude-credits-2']), 'claude-credits-3');
    assert.equal(connectionNameFor('Кредиты'), 'key', 'a label without latin letters still gets a valid name');
    assert.match(connectionNameFor('x'.repeat(60), ['x'.repeat(32)]), /^x{30}-2$/);
    for (const name of ['claude-credits', 'default-2', 'credits-equipe-2', 'key']) assert.match(name, /^[a-z0-9][a-z0-9_-]{0,31}$/);

    assert.deepEqual(connectionRows('[{"kind":"zai","name":"coding"}]'), [{ kind: 'zai', name: 'coding' }]);
    assert.deepEqual(connectionRows('not json'), []);
    assert.deepEqual(connectionRows([null, 'x', [], { kind: 'openai', name: 'b' }]), [{ kind: 'openai', name: 'b' }]);
});

test('a wizard draft lists named endpoints without saved metadata, keeping identical model IDs distinct', () => {
    const settings = { OUROBOROS_CONNECTIONS: [
        { kind: 'openai-compatible', name: 'alpha', label: 'Local reasoning server', base_url: 'http://127.0.0.1:41001/v1' },
        { kind: 'openai-compatible', name: 'beta', label: 'Remote research server', base_url: 'http://127.0.0.1:41002/v1', api_key: 'b' },
        { kind: 'openai-compatible', name: 'off', base_url: 'http://127.0.0.1:41003/v1', enabled: false },
        { kind: 'openai-compatible', name: 'empty', api_key: 'no-url' },
    ] };
    const providers = configuredApiProviders(settings);
    assert.deepEqual(providers.map((entry) => entry.id), ['openai-compatible@alpha', 'openai-compatible@beta']);
    assert.equal(composeModelSource(providers[0].id, 'same-model'), 'openai-compatible@alpha::same-model');
    assert.equal(composeModelSource(providers[1].id, 'same-model'), 'openai-compatible@beta::same-model');
    assert.equal(apiConnections({ OPENAI_COMPATIBLE_BASE_URL: 'http://127.0.0.1:41001/v1',
        OUROBOROS_CONNECTIONS: [{ kind: 'openai-compatible', name: 'default', enabled: false }] })
        .find((entry) => entry.id === 'openai-compatible').enabled, false);
});

// The wizard's profile is the setup contract's (settings_setup_contract.derive_provider_profile): OpenRouter first, then a
// compatible endpoint, several direct kinds, the one kind, a local model alone, else OpenRouter's shipped defaults.
test('the setup profile follows the keys the draft holds', () => {
    const keys = (...kinds) => ({ OUROBOROS_CONNECTIONS: kinds.map((kind, index) => ({ kind, name: `k${index}`, api_key: 'k' })) });
    assert.equal(setupProviderProfile(keys('openai', 'openrouter')), 'openrouter');
    assert.equal(setupProviderProfile({ ...keys('anthropic'), OPENAI_COMPATIBLE_BASE_URL: 'http://127.0.0.1:41001/v1' }), 'openai-compatible');
    assert.equal(setupProviderProfile(keys('openai', 'anthropic')), 'direct-multi');
    assert.equal(setupProviderProfile(keys('openai', 'openai')), 'openai', 'two keys of one kind are that kind');
    assert.equal(setupProviderProfile({}, {}, true), 'local');
    assert.equal(setupProviderProfile({}), 'openrouter');
});

// A QwenCloud key counts as the server's provider_models.exclusive_direct_kind counts it: beside a direct key it leaves
// that key's profile (and so its recommended Main), alone it is a compatible endpoint as any compatible key alone is.
test('a QwenCloud key keeps the direct profile beside it and is a compatible profile alone', () => {
    const qwen = { kind: 'openai-compatible', name: 'qwencloud', base_url: 'https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1',
        profile: 'qwencloud', api_key: '***set***' };
    const manual = { kind: 'openai-compatible', name: 'manual', base_url: qwen.base_url, api_key: 'k' };
    const deepseek = { kind: 'deepseek', name: 'k0', api_key: 'k' }, anthropic = { kind: 'anthropic', name: 'k1', api_key: 'k' };
    const profile = (rows, flat = {}) => setupProviderProfile({ ...flat, OUROBOROS_CONNECTIONS: rows });
    assert.equal(profile([deepseek, qwen]), 'deepseek');
    assert.equal(profile([qwen], { DEEPSEEK_API_KEY: '***set***' }), 'deepseek', 'the flat built-in key too');
    assert.equal(profile([anthropic, qwen]), 'anthropic');
    assert.equal(profile([deepseek, anthropic, qwen]), 'direct-multi');
    assert.equal(profile(JSON.stringify([deepseek, qwen])), 'deepseek', 'the rows as JSON text');
    assert.equal(profile([qwen]), 'openai-compatible', 'a sole QwenCloud key still proposes on itself');
    assert.equal(profile([deepseek, manual]), 'openai-compatible', 'a key without the profile counts as before');
    assert.equal(profile([deepseek, { ...qwen, base_url: 'https://llm.example.com/v1' }]), 'deepseek');
    const { defaults } = connectionDefaults({ deepseek: { main: 'deepseek::deepseek-pro' }, 'openai-compatible': { main: '' } },
        profile([deepseek, qwen]), { OUROBOROS_CONNECTIONS: [deepseek, qwen] });
    assert.equal(defaults.main, 'deepseek@k0::deepseek-pro', 'the recommended Main stays the direct one');
    assert.equal(isQwenCloudRow({ ...qwen, kind: ' openai-compatible ' }), true, 'the kind is read as the server reads it');
    // An operator's variable may pad kind or name: the draft reads the key's id as the server's metadata names it.
    const meta = (...ids) => ({ connections: ids.map((id) => ({ id, kind: id.split('@')[0], name: id.split('@')[1] || '', configured: true })) });
    const both = (rows, ids) => [{ OUROBOROS_CONNECTIONS: rows }, { OUROBOROS_CONNECTIONS: rows, _meta: meta(...ids) }];
    const roles = { deepseek: { main: 'deepseek::deepseek-pro' }, 'openai-compatible': { main: '' } };
    for (const padded of [{ ...qwen, name: 'qwencloud ' }, { ...qwen, kind: ' openai-compatible ', name: ' qwencloud' }]) {
        for (const doc of both([deepseek, padded], ['deepseek@k0', 'openai-compatible@qwencloud'])) {
            assert.equal(setupProviderProfile(doc), 'deepseek');
            assert.equal(connectionDefaults(roles, setupProviderProfile(doc), doc).defaults.main, 'deepseek@k0::deepseek-pro');
        }
        for (const doc of both([padded], ['openai-compatible@qwencloud'])) {
            assert.equal(setupProviderProfile(doc), 'openai-compatible', 'a sole padded QwenCloud key is still found');
            assert.deepEqual(configuredApiProviders(doc).map(({ id }) => id).filter((id) => id.includes('@')), ['openai-compatible@qwencloud']);
        }
    }
    assert.equal(profile([deepseek, { ...manual, kind: ' openai-compatible ' }]), 'deepseek', 'an old generic draft row reads as before');
});

// The table the server reads too (tests/test_hopscotch_connection.py): setup and the server judge a profiled key alike.
for (const { case: name, rows, configured, profile } of JSON.parse(readFileSync(new URL('./fixtures/profiled_keys.json', import.meta.url)))) {
    test(`which keys serve and what they propose: ${name}`, () => {
        const doc = { OUROBOROS_CONNECTIONS: rows };
        assert.deepEqual(configuredApiProviders(doc).map((entry) => entry.id.split('@')[1]).filter(Boolean).sort(), configured);
        assert.equal(setupProviderProfile(doc), profile);
        // Every reader finds a profiled key's row by the kind and name of its id, blanks or not (its page, its switch, setup).
        for (const { id, kind, name: own } of apiConnections(doc).filter((key) => key.profile)) {
            assert.equal(connectionRows(rows).filter((row) => row.kind === kind && row.name === own).length, 1, id);
        }
    });
}

// A subscription Main, this computer's or a named engine's, proposes no paid service role (server_runtime.
// subscription_slot_defaults): Light keeps only a Light on Main's own source, Fallback the local lane's one label.
test('Kimi Code readiness and subscription defaults require the exact draft connection', () => {
    const kimi = { kind: 'openai-compatible', name: 'readable-name', profile: 'kimi-code',
        base_url: 'https://api.kimi.ai/coding/v1', api_key: '***set***' };
    const settings = (rows) => ({ OUROBOROS_CONNECTIONS: rows });
    const configured = (row) => configuredApiProviders(settings([row])).length;
    assert.equal(configured(kimi), 1);
    assert.equal(configured({ ...kimi, api_key: '' }), 0);
    assert.equal(configured({ ...kimi, base_url: kimi.base_url + '/' }), 0);
    assert.equal(configured({ ...kimi, profile: '', api_key: '' }), 1, 'ordinary compatible server can still be keyless');
    assert.equal(setupProviderProfile(settings([kimi, { kind: 'deepseek', name: 'own', api_key: 'key' }])), 'deepseek');
    // AI/ML API beside it, named or flat, decides as it does in the setup bootstrap (derive_provider_profile).
    assert.equal(setupProviderProfile(settings([kimi, { kind: 'aimlapi', name: 'own', api_key: 'key' }])), 'aimlapi');
    assert.equal(setupProviderProfile({ ...settings([kimi]), AIMLAPI_API_KEY: 'key' }), 'aimlapi');
    const options = { connections: apiConnections(settings([kimi])) };
    const main = 'openai-compatible@readable-name::k3.1-pro';
    assert.deepEqual(subscriptionSlotDefaults(main, 'openrouter::test/light', options), { light: '', fallback: '' });
    assert.equal(subscriptionSlotDefaults(main, 'openai-compatible@readable-name::light', options).light, 'openai-compatible@readable-name::light', 'a Light on the key itself stays');
    assert.equal(subscriptionSlotDefaults(main, '', { ...options, localFallback: true }).fallback, `${main} (local)`);
    assert.equal(subscriptionSlotDefaults(main.replace('readable-name', 'kimi-code'), '', options), null);
});

// A Kimi key's label ends with what pays, in the server's list and in a draft alike, whatever the key is called; its
// effort rules ride only with the setup contract's table (kimi_code.effort_contract).
test('a Kimi key names what pays in its label and carries effort rules only from the setup contract', () => {
    const rows = [{ kind: 'openai-compatible', name: 'personal', label: 'Personal', profile: 'kimi-code', base_url: 'https://api.kimi.ai/coding/v1', api_key: 'k' },
        { kind: 'openai-compatible', name: 'metered', label: 'Team', profile: 'kimi-payg', base_url: 'https://api.moonshot.ai/v1', api_key: 'k' },
        { kind: 'openai-compatible', name: 'plain', label: 'Plain', base_url: 'https://compatible.example/v1' }];
    const kimiEffort = { tiers: { low: 'low', high: 'high', max: 'max' }, profiles: { 'kimi-code': { adjustable: ['k3'], fixed: [], default: 'adjustable' } } };
    const listed = { OUROBOROS_CONNECTIONS: rows, _meta: { connections: rows.map((row) => ({ id: `${row.kind}@${row.name}`, kind: row.kind,
        name: row.name, configured: true, display: `OpenAI Compatible · ${row.label}` })) } };
    for (const doc of [listed, { OUROBOROS_CONNECTIONS: rows }]) {
        const keys = apiConnections(doc, { 'openai-compatible': { kimiEffort } }).filter((key) => key.name);
        assert.deepEqual(keys.map((key) => [key.profile, key.label.split(' · ').slice(1).join(' · '), key.effort]), [
            ['kimi-code', 'Personal · membership key', { ...kimiEffort.profiles['kimi-code'], tiers: kimiEffort.tiers }],
            ['kimi-payg', 'Team · pay as you go', undefined], [undefined, 'Plain', undefined]]);
        assert.equal(apiConnections(doc).find((key) => key.name === 'personal').effort, undefined, 'no table, no rules');
    }
});

test('a subscription Main leaves Light and Fallback off any key', () => {
    assert.deepEqual(subscriptionSlotDefaults('claudexor::claude=opus', 'claudexor::claude=haiku'),
        { light: 'claudexor::claude=haiku', fallback: '' }, 'the preset\'s Light on the same subscription stays');
    assert.deepEqual(subscriptionSlotDefaults('claudexor::claude=opus', 'claudexor::codex=gpt'), { light: '', fallback: '' });
    assert.deepEqual(subscriptionSlotDefaults('claudexor@box::codex=gpt', 'openrouter::or/light'), { light: '', fallback: '' },
        'a named engine\'s Main is a subscription too');
    assert.equal(subscriptionSlotDefaults('claudexor::claude=opus', '', { localFallback: true }).fallback, 'claudexor::claude=opus (local)');
    assert.equal(subscriptionSlotDefaults('claudexor::claude=opus (local)', '', { localFallback: true }).fallback,
        'claudexor::claude=opus (local)', 'one label, never doubled');
    for (const [main, options] of [['openrouter::or/main', {}], ['claudexor::claude=opus', { localMain: true }], [' ', {}]]) {
        assert.equal(subscriptionSlotDefaults(main, '', options), null, `${main}: a key's, local or empty Main keeps the key defaults`);
    }
});

// The defaults are the chosen key's own: an OpenAI key on Responses proposes that profile, a key that never chose the
// earlier one, and among several named keys the one Main runs on decides (provider_connections.direct_provider_defaults).
test('a proposal takes the defaults of the API its own key chose', () => {
    const modelDefaults = { openai: { main: 'openai::gpt-5.6-terra', light: 'openai::gpt-5.6-luna' },
        'openai-responses': { main: 'openai::gpt-6.1-terra', light: 'openai::gpt-6-luna' }, openrouter: { main: 'or/main' } };
    const rows = [{ kind: 'openai', name: 'lab', api_key: 'k1', api_surface: 'responses' }, { kind: 'openai', name: 'old', api_key: 'k2' }];
    const profileOf = (kind, name) => ((rows.find((row) => row.kind === kind && row.name === name) || {}).api_surface === 'responses' ? 'openai-responses' : '');
    const only = (row) => ({ OUROBOROS_CONNECTIONS: [row] });
    assert.deepEqual(connectionDefaults(modelDefaults, 'openai', only(rows[0]), {}, '', profileOf).defaults,
        { main: 'openai@lab::gpt-6.1-terra', light: 'openai@lab::gpt-6-luna' }, 'the only key, on Responses');
    assert.deepEqual(connectionDefaults(modelDefaults, 'openai', only(rows[1]), {}, '', profileOf).defaults,
        { main: 'openai@old::gpt-5.6-terra', light: 'openai@old::gpt-5.6-luna' }, 'the only key, never chosen: the earlier API');
    const both = { OUROBOROS_CONNECTIONS: rows };
    assert.equal(connectionDefaults(modelDefaults, 'openai', both, {}, 'openai@lab::x', profileOf).defaults.main, 'openai@lab::gpt-6.1-terra');
    assert.equal(connectionDefaults(modelDefaults, 'openai', both, {}, 'openai@old::x', profileOf).defaults.main, 'openai@old::gpt-5.6-terra');
    const waiting = connectionDefaults(modelDefaults, 'openai', both, {}, 'openai::gpt-5.6-terra', profileOf);
    assert.deepEqual([waiting.defaults.main, waiting.choice], ['openai::gpt-5.6-terra', ['openai@lab', 'openai@old']],
        'before Main names a key, no key and no API is guessed');
    assert.equal(connectionDefaults(modelDefaults, 'openai', only(rows[0])).defaults.main, 'openai@lab::gpt-5.6-terra',
        'a caller without a resolver keeps the kind\'s own table');
});

// #2969: the wizard proposes on the key a draft has — every direct provider's own defaults (none falls back to
// OpenRouter), on its only named key, or its built-in key first; several named keys wait for Main's choice.
test('every direct provider the wizard knows proposes on the key a draft has', () => {
    const { modelDefaults } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url)));
    const direct = ['openai', 'anthropic', 'cloudru', 'gigachat', 'minimax', 'deepseek', 'zai'];
    for (const kind of direct) {
        assert.ok(modelDefaults[kind]?.main?.startsWith(`${kind}::`), `${kind} has wizard defaults of its own`);
        const named = { _meta: { connections: [entry(kind, 'corp')] } };
        const { defaults, choice } = connectionDefaults(modelDefaults, kind, named, contract.providerProfiles);
        assert.equal(defaults.main, modelDefaults[kind].main.replace(`${kind}::`, `${kind}@corp::`), kind);
        assert.deepEqual(choice, []);
        const both = { _meta: { connections: [entry(kind, ''), entry(kind, 'corp')] } };
        assert.equal(connectionDefaults(modelDefaults, kind, both, contract.providerProfiles).defaults.main, modelDefaults[kind].main);
        const two = { _meta: { connections: [entry(kind, 'corp'), entry(kind, 'home')] } };
        assert.deepEqual(connectionDefaults(modelDefaults, kind, two, contract.providerProfiles, modelDefaults[kind].main).choice,
            [`${kind}@corp`, `${kind}@home`]);
        assert.equal(connectionDefaults(modelDefaults, kind, two, contract.providerProfiles, `${kind}@home::x`).defaults.main,
            modelDefaults[kind].main.replace(`${kind}::`, `${kind}@home::`));
    }
});

test('a QwenCloud key without its key is no source to send to; the same address without the profile is as before', () => {
    const qwen = 'https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1';
    const ids = (settings) => configuredApiProviders(settings, {}).map(({ id }) => id).filter((id) => id.startsWith('openai-compatible'));
    const rows = (key) => [{ kind: 'openai-compatible', name: 'qwencloud', base_url: qwen, profile: 'qwencloud', ...(key ? { api_key: key } : {}) },
        { kind: 'openai-compatible', name: 'manual', base_url: qwen }, { kind: 'openai-compatible', name: 'lab', base_url: 'http://127.0.0.1:8080/v1' }];
    assert.deepEqual(ids({ OUROBOROS_CONNECTIONS: rows('') }), ['openai-compatible@manual', 'openai-compatible@lab'], 'keyless keys without the profile serve as before');
    assert.deepEqual(ids({ OUROBOROS_CONNECTIONS: rows('sk-qwen-synthetic') }), ['openai-compatible@qwencloud', 'openai-compatible@manual', 'openai-compatible@lab']);
    const elsewhere = [{ kind: 'openai-compatible', name: 'qwencloud', base_url: 'https://llm.example.com/v1', profile: 'qwencloud', api_key: 'sk-qwen-synthetic' }];
    assert.deepEqual(ids({ OUROBOROS_CONNECTIONS: elsewhere }), [], 'a QwenCloud key saved at another address is no source either (the server refuses its send)');
    assert.deepEqual(ids({ OPENAI_COMPATIBLE_BASE_URL: qwen }), ['openai-compatible'], 'the built-in pair has no profile');
});
