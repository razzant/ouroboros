// The home of Settings (docs/DESIGN.md "Settings"): what Ouroboros's card lists is decided by one pure function from
// facts that were read; a row's answer says its fact or that it was not read; and showing the home starts nothing: no
// daemon, no model catalogue, no review pool, no tool-server refresh, no status poll. A page reads when it is shown.
import assert from 'node:assert/strict';
import { settingsDoorName } from '../modules/settings_pages.js';
import test from 'node:test';

test('a door names its destination, without adding words to an internal row', () => {
    assert.equal(settingsDoorName('Costs', 'dashboard:costs'), 'Costs, Dashboard');
    assert.equal(settingsDoorName('Context', 'main:context'), 'Context, Main');
    assert.equal(settingsDoorName('Circles', 'page:circles'), 'Circles');
    assert.equal(settingsDoorName('Models', 'models'), 'Models');
});

import { apiClient } from '../modules/api_client.js';
import { LOCATION_REFUSAL_SENTENCE, STATUS_READ_LIFETIME_MS, createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import { normalizeConsciousness } from '../modules/consciousness_api.js';
import { initConsciousnessDashboard } from '../modules/consciousness_dashboard.js';
import { createContributionsStore, getContributions } from '../modules/contributions.js';
import { campaignView } from '../modules/evolution.js';
import { createHolds } from '../modules/holds.js';
import { createHostModules } from '../modules/host_modules.js';
import { createHostStart } from '../modules/host_starting_status.js';
import { modelCatalog } from '../modules/model_catalog_store.js';
import { initDashboard } from '../modules/dashboard.js';
import { applyPayload, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { hostLivePage, mountLivePage, settingsShows } from '../modules/live_pages.js';
import { writeModelKeys } from '../modules/model_role_values.js';
import { initSettings } from '../modules/settings.js';
import { readAutostart } from '../modules/settings_autostart.js';
import { bindSettingRows, doorSign, readSettings, settingsRow, writeEntry } from '../modules/settings_controls.js';
import { askOuroboros, beingState, homeAnswers, homeGroupsHtml, mountSettingsHome, needRows, resultsHtml, searchEntries, searchSettings } from '../modules/settings_home.js';
import { KIMI } from '../modules/kimi_code_preset.js';
import { HOPSCOTCH } from '../modules/hopscotch_preset.js';
import { fluentIcon } from '../modules/page_icons.js';
import { registerSettingsPage, settingsPageFor } from '../modules/settings_pages.js';
import { rowById } from '../modules/settings_rows.js';
import { getSpeech } from '../modules/speech_providers.js';
import { createStateSnapshotSequencer, readStateSnapshot } from '../modules/state_snapshots.js';
import { initStorage } from '../modules/storage.js';
import { shareStatusRead, updateReadTicket } from '../modules/update_status.js';
import { updateReadingForDashboard, updateVerdict } from '../modules/updates.js';
import { ANSWERS, STARTS, Stub, settle, world } from './helpers/settings_dom.js';
import { ENGLISH, speak } from './helpers/overlay_page.js';
import { orderedText } from './dashboard_dom_fixture.js';
import { clock } from './state_read_fixture.js';

const account = (harness, id, verification, enabled = true) => ({
    harness, profile_id: id, display_name: `${id}@example.com`, enabled, identity: {}, status: { verification, verification_source: 'vendor' },
});
const accounts = (rows, read = 'ok', kind = 'refresh') => ({ read, rows, kind, snapshot: { harnesses: [{ id: 'codex', display_name: 'Codex' }] } });
const restartState = (state = {}) => ({ _meta: { restart_state: { restart_required: false, restart_keys: [], restart_source_unknown_keys: [],
    local_model: { pending_keys: [] }, ...state } } });
const kinds = (rows) => rows.map((row) => `${row.kind}:${row.id}`);

test('accounts that need sign-in again are one row per harness, only over an accounts facet that was read', () => {
    const rows = needRows({ accounts: accounts([
        account('codex', 'a', 'failed'), account('codex', 'b', 'failed'), account('codex', 'c', 'passed'),
        account('codex', 'off', 'failed', false), account('codex', 'unknown', 'not_run'), account('claude', 'solo', 'expired'),
    ]) });
    assert.deepEqual(kinds(rows), ['sign-in:codex', 'sign-in:claude']);
    assert.equal(rows[0].text, '2 Codex accounts need sign-in again');
    assert.equal(rows[1].text, 'Claude Code account solo@example.com needs sign-in again');
    assert.deepEqual(rows.map((row) => [row.owner, row.action, row.open]), [[true, 'Sign in', 'accounts/codex'], [true, 'Sign in', 'accounts/claude']]);
    // Read, and nobody needs sign-in: no row, and no sentence that nothing waits.
    assert.deepEqual(needRows({ accounts: accounts([account('codex', 'c', 'passed'), account('codex', 'off', 'failed', false)]) }), []);
    // Not read: the same failing rows are a memory. The card lists no row for them (what was not read is said by the
    // row it concerns, never as a line of the card with a Check), and the Accounts row prints no count from them.
    for (const read of ['unread', 'not_read', 'failed', 'transport', 'indeterminate']) {
        assert.deepEqual(needRows({ accounts: accounts([account('codex', 'a', 'failed')], read) }), [], read);
        assert.equal(homeAnswers({ accounts: accounts([account('codex', 'a', 'failed')], read) }).accounts, undefined, read);
    }
    // A read that found the daemon unasked is no row either: nothing on the card offers to start it.
    assert.deepEqual(needRows({ accounts: accounts([], 'not_read', 'wake') }), []);
    assert.deepEqual(needRows({}), [], 'nothing read yet says nothing');
});

test('an account Google refuses where it runs is no sign-in need on the home, and the first row is judged like the rest (#793)', () => {
    // Claudexor #793, synthetic: the store's projection of Google's typed refusal on an Antigravity row.
    const abroad = { ...account('agy', 'abroad', 'failed'), location_refusal: LOCATION_REFUSAL_SENTENCE };
    const expired = account('agy', 'expired', 'failed');
    // `.filter` hands its index on: the shared needsSignIn would read 0 as "last known" for the first row.
    const rows = needRows({ accounts: accounts([expired, abroad]) });
    assert.deepEqual(kinds(rows), ['sign-in:agy']);
    assert.match(rows[0].text, /expired@example\.com needs sign-in again/);
    assert.deepEqual(needRows({ accounts: accounts([abroad]) }), []);
    assert.equal(homeAnswers({ accounts: accounts([abroad]) }).accounts.owner, false);
    assert.equal(homeAnswers({ accounts: accounts([expired, abroad]) }).accounts.owner, true);
});

test('a tool server that waits for the owner is a row with its cause and its one button; unreadable MCP status is named apart from the skills count', () => {
    const servers = [
        { id: 'journalbox', name: 'Journalbox', enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required', reason: 'expired' } },
        { id: 'docs', name: 'Docs', enabled: true, tool_count: 0, sign_in: { state: 'signed_in', reason: 'insufficient_scope', required_scope: 'write' } },
        { id: 'git', name: 'GitHub', enabled: true, tool_count: 3, sign_in: { state: 'signed_in' } },
        { id: 'off', name: 'Off', enabled: false, tool_count: 0, sign_in: { state: 'sign_in_required' } },
        { id: 'local', enabled: true, tool_count: 0, code: 'MCP_CONFIG_ERROR' },
    ];
    const rows = needRows({ tools: { enabled: true, servers } });
    assert.deepEqual(kinds(rows), ['mcp-server:journalbox', 'mcp-server:docs', 'mcp-server:local']);
    // A sign-in and a correction are done on the server's page, Extensions › MCP
    // servers, with Back to Settings (settings.js).
    assert.deepEqual(rows.map((row) => [row.text, row.note, row.action, row.open, row.owner]), [
        ['Journalbox stopped', 'The sign-in expired', 'Sign in again', 'tools/journalbox', true],
        ['Docs needs more access', '', 'Sign in again', 'tools/docs', true],
        ['local stopped', 'Its saved settings could not be loaded', 'Open', 'tools/local', true]]);
    assert.deepEqual(needRows({ tools: { enabled: true, servers: servers.slice(2, 4) } }), []);
    // A status that could not be read is no line of the card: the Extensions row says it was not checked.
    assert.deepEqual(needRows({ tools: null }), []);
    assert.deepEqual(homeAnswers({ tools: null }).extensions, { text: 'MCP status unavailable', owner: false });
    const skills = { skills: [{}, {}] };
    assert.deepEqual(homeAnswers({ skills }).extensions, { text: '2 skills', owner: false });
    assert.deepEqual(homeAnswers({ skills, tools: null }).extensions, { text: '2 skills · MCP status unavailable', owner: false });
    assert.equal(homeAnswers({ tools: null }).tools, undefined, 'Settings has no Tools row now');
    // A server waiting for its sign-in is the owner's move on the Extensions row.
    assert.deepEqual(homeAnswers({ tools: { enabled: true, servers } }).extensions,
        { text: '2 servers stopped · 3 of 5 MCP servers on · 1 needs sign-in', owner: true });
    assert.deepEqual(needRows({ tools: undefined }), []);
    assert.deepEqual(needRows({ tools: { enabled: true, sdk_available: false, servers } }), []);
    // A server whose list failed or that did not answer is asked again right here; signed out on purpose is no need.
    const trouble = [{ id: 'notes', name: 'Notes', enabled: true, tool_count: 0, last_error: 'HTTP 502', latest_attempt: { ok: false, error: 'HTTP 502' } },
        { id: 'keyed_api', name: 'Keyed', enabled: true, tool_count: 2, latest_call: { ok: false, code: 'MCP_ERROR', at: '2026-12-20T10:00:00Z' } },
        { id: 'docs', name: 'Docs', enabled: true, tool_count: 1, sign_in: { state: 'sign_in_required', reason: 'signed_out' } }];
    assert.deepEqual(needRows({ tools: { enabled: true, servers: trouble } }).map((row) => [row.text, row.note, row.action, row.open, Boolean(row.mend)]), [
        ['Notes stopped', 'Its tools could not be listed', 'Reconnect', undefined, true],
        ['Keyed stopped', 'The server could not be reached or refused the call', 'Reconnect', undefined, true]]);
    assert.deepEqual(homeAnswers({ tools: { enabled: true, servers: trouble } }).extensions,
        { text: '2 servers stopped · 3 of 3 MCP servers on', owner: true });
    // Hand-written entries the loader rejected and could not name are one row, and it leads to the list, which shows them.
    const nameless = { id: '', enabled: true, tool_count: 0, code: 'MCP_CONFIG_ERROR' };
    assert.deepEqual(needRows({ tools: { enabled: true, servers: [nameless, servers[4], nameless] } }).map((row) => [row.text, row.action, row.open]),
        [['An MCP server stopped', 'Open', 'tools'], ['local stopped', 'Open', 'tools/local']]);
    assert.deepEqual(homeAnswers({ skills, tools: { enabled: true, servers: [trouble[0], trouble[2]] } }).extensions,
        { text: 'Notes stopped · 2 skills · 2 of 2 MCP servers on', owner: true }, 'the one that stopped is named, before what is counted');
});

test('saved settings that wait for a restart are one row; a local model\'s pending change is its own, not a restart', () => {
    const named = needRows({ settings: restartState({ restart_required: true, restart_keys: ['OUROBOROS_SKILLS_REPO_PATH'] }) });
    assert.deepEqual(named.map((row) => [row.kind, row.text, row.action, row.run, row.owner]),
        [['restart', 'Restart to apply: Skills folder', 'Restart', 'restart', true]]);
    // A key no row names is counted, never guessed.
    const counted = needRows({ settings: restartState({ restart_required: true, restart_keys: ['OUROBOROS_SKILLS_REPO_PATH', 'NO_ROW_NAMES_THIS'] }) });
    assert.equal(counted[0].text, 'Restart to apply 2 saved settings');
    assert.equal(needRows({ settings: restartState({ restart_source_unknown_keys: ['OUROBOROS_SERVER_HOST'] }) })[0].text,
        'The saved server address may need a restart');
    assert.deepEqual(needRows({ settings: restartState() }), [], 'nothing pending: the row has left');
    const local = needRows({ settings: restartState({ local_model: { pending_keys: ['LOCAL_MODEL_PORT'] } }) });
    assert.deepEqual(local.map((row) => [row.kind, row.open, row.action, row.run]), [['local-model', 'models/local', 'Open', undefined]]);
    // In another language each name is that row's own label there; one without a translation yet stays English.
    speak({ language: 'fr', english: false, entries: { 'Restart to apply: {names}': { text: 'À redémarrer : {names}' }, 'Skills folder': { text: 'Dossier des compétences' } } });
    try {
        const { name } = rowById('OUROBOROS_UI_DIR');
        const [row] = needRows({ settings: restartState({ restart_required: true, restart_keys: ['OUROBOROS_SKILLS_REPO_PATH', 'OUROBOROS_UI_DIR'] }) });
        assert.equal(row.text, `À redémarrer : Dossier des compétences, ${name}`);
        assert.deepEqual(pendingMisses(), [name], 'the name is asked for as the label it is');
    } finally { speak(ENGLISH); }
    // A settings document that could not be read is no line of the card: the rows it answers say so.
    assert.deepEqual(needRows({ settings: null }), []);
    assert.deepEqual(homeAnswers({ settings: null }).models, { text: 'Could not be read', owner: false });
});

test('a row answers its fact, says when it was not read, and marks the owner\'s move', () => {
    const settings = { OUROBOROS_MODEL: 'openrouter::z-ai/glm-5.3', OUROBOROS_SAFETY_OWNER_RULES: ' never email clients ',
        OUROBOROS_SUBAGENTS: { enabled: true, items: [{ subagent_id: 'a' }, { subagent_id: 'b', enabled: false }, { subagent_id: 'c' }] },
        _meta: { policy_state: { access: { configured: 'cyber_pro', current_process: 'pro', restart_required: true } },
            connections: [{ id: 'openrouter', configured: true }, { id: 'openai', configured: false }, { id: 'anthropic', configured: true }] } };
    const state = { spent_usd: 500, budget_limit: 500, accounting: { available: true }, main_attention: [{ attention_reason: 'budget' }],
        evolution_enabled: null, bg_consciousness_enabled: true, bg_consciousness_state: { status: 'allowance_exhausted', detail: 'Stopped by its spending limit' } };
    const answers = homeAnswers({ settings, state, accounts: accounts([account('codex', 'a', 'passed')]),
        tools: { enabled: true, servers: [{ enabled: true, tool_count: 3 }, { enabled: false, tool_count: 0 }, { name: 'broken' }] },
        skills: { skills: [{}, {}] }, places: { places: [{}] }, storage: { count: null }, autostart: { state: 'off' },
        update: { managed: true, check_ok: true, checked_at: '2026-11-11T10:00:00Z', current_version: '7.10.2', available: true, target_version: '7.11.0' },
        device: { theme: 'dark', notify: { enabled: true, sound: false }, dictation: { key: '' } } });
    const text = (to) => answers[to]?.text;
    assert.equal(text('models'), 'glm-5.3');
    assert.equal(text('agents'), '2 of 3 on');
    assert.equal(text('rules'), 'Written');
    assert.equal(text('permissions'), 'Pro now, Cyber Pro after restart');
    assert.equal(text('accounts'), '1 account, 2 API keys');
    // The Extensions row says both kinds it holds, each by its own name.
    assert.equal(text('extensions'), '2 skills · 1 of 3 MCP servers on');
    assert.equal(text('tools'), undefined);
    assert.equal(text('page:circles'), '1 place');
    assert.equal(text('storage'), 'Not measured');
    assert.equal(text('evolution'), 'State unknown');
    assert.equal(text('computer'), 'Starts by hand');
    assert.equal(text('appearance'), 'Dark');
    assert.equal(text('notifications'), 'On, silent');
    assert.equal(text('voice'), 'Dictation not chosen');
    // The owner's move: a stop by the spending limit, a consciousness held by its allowance, an update that waits.
    assert.deepEqual(['costs', 'consciousness', 'updates', 'models', 'rules'].map((to) => answers[to].owner),
        [true, true, true, false, false]);
    assert.equal(text('consciousness'), 'Stopped by its spending limit');
    // While a monthly limit rules Costs says how long it lasts, in the colour the same state gives it; no month, or a
    // spend the ledger could not say, keeps the header's words.
    const month = { zone: 'UTC', limit_usd: 40000, spent_usd: 27800, left_usd: 12200, starts_at: '2026-12-01T00:00:00Z',
        resets_at: '2027-01-01T00:00:00Z', lasts_until: '2026-12-20T10:00:00Z' };
    const costsWith = (patch) => homeAnswers({ state: { ...state, spent_usd: 27800, budget_limit: 40000, accounting: { available: true, ...patch } } }).costs;
    assert.deepEqual(costsWith({ month }), { text: 'Lasts until about Dec\u00a020', owner: true });
    assert.equal(costsWith({ month: { ...month, limit_usd: null } }).text, '$27,800 of $40,000');
    assert.equal(costsWith({ month, available: false }).text, 'Unavailable');
    // The same rows without the trouble carry no mark; an empty rules text says Empty.
    const calm = homeAnswers({ settings: { ...settings, OUROBOROS_SAFETY_OWNER_RULES: '' },
        state: { ...state, main_attention: [], bg_consciousness_state: { status: 'idle', detail: 'Awake' } }, update: { managed: true, check_ok: true, current_version: '7.10.2' } });
    assert.deepEqual(['costs', 'consciousness', 'updates'].map((to) => calm[to].owner), [false, false, false]);
    assert.equal(calm.rules.text, 'Empty');
    // Main whose key cannot send, or that waits for the owner to choose one of two keys, says so in the owner's colour.
    const main = (patch) => homeAnswers({ settings: { ...settings, ...patch, _meta: { ...settings._meta, ...patch._meta } } }).models;
    assert.deepEqual(main({ _meta: { connections: [{ id: 'openrouter', configured: true, enabled: false }] } }), { text: 'Its key is off', owner: true });
    assert.deepEqual(main({ _meta: { connections: [] } }), { text: 'No key for it', owner: true });
    assert.deepEqual(main({ OUROBOROS_MODEL: 'openai::gpt-x', _meta: { main_connection_choice: ['openai@work', 'openai@home'] } }),
        { text: 'Choose its key', owner: true });
    assert.deepEqual(main({ USE_LOCAL_MAIN: true, _meta: { connections: [] } }).owner, false, 'a local Main needs no key');
    // Not read yet: no answer is claimed. A read that failed says so, a row of the settings document in the words its
    // page says it in, and an unread accounts facet never prints a count.
    assert.deepEqual(homeAnswers({}), {});
    const failed = homeAnswers({ settings: null, state: null, tools: null, storage: null, update: null, skills: null, places: null });
    for (const to of ['models', 'agents', 'rules', 'permissions', 'engines']) assert.equal(failed[to].text, 'Could not be read', to);
    for (const to of ['storage', 'costs', 'consciousness', 'evolution', 'page:circles', 'updates']) assert.equal(failed[to].text, 'Not checked', to);
    assert.deepEqual(failed.extensions, { text: 'Not checked · MCP status unavailable', owner: false });
    assert.equal(homeAnswers({ settings, accounts: accounts([account('codex', 'a', 'passed')], 'not_read') }).accounts.text, '2 API keys');
    // A sign-in is the owner's move on the row too, only over what was read.
    const signIn = (read) => homeAnswers({ settings, accounts: accounts([account('codex', 'a', 'failed')], read) }).accounts.owner;
    assert.deepEqual([signIn('ok'), signIn('not_read'), answers.accounts.owner], [true, false, false]);
    const needy = { enabled: true, servers: [{ enabled: true, tool_count: 1, sign_in: { state: 'sign_in_required' } }] };
    assert.deepEqual([homeAnswers({ tools: needy }).extensions.owner, answers.extensions.owner], [true, false]);
    assert.equal(homeAnswers({ settings: { _meta: {} } }).permissions.text, 'Not reported');
});

test('the Evolution row says what its page says of the campaign, also where the two fields of one state body differ', () => {
    const says = { true: 'On', false: 'Off', null: 'State unknown' };
    for (const flag of [true, false, null, undefined]) for (const enabled of [true, false, null, undefined]) {
        const state = { evolution_enabled: flag, evolution_state: { enabled } };
        assert.equal(homeAnswers({ state }).evolution.text, says[campaignView(state).enabled], JSON.stringify(state));
    }
    assert.equal(homeAnswers({ state: { evolution_enabled: false, evolution_state: { enabled: true, status: 'running' } } }).evolution.text, 'On');
    assert.equal(homeAnswers({ state: { evolution_enabled: true } }).evolution.text, 'On', 'an older server states the flag alone');
});

test('the Accounts row keeps the count of accounts that were read and says its keys apart when the settings read failed', () => {
    const roster = (verification, read) => accounts([account('codex', 'a', verification), account('claude', 'b', 'passed')], read);
    const row = (facts) => homeAnswers({ settings: null, ...facts }).accounts;
    assert.deepEqual(row({ accounts: roster('passed') }), { text: '2 accounts · API keys could not be read', owner: false });
    assert.deepEqual(row({ accounts: roster('failed') }), { text: '2 accounts · API keys could not be read', owner: true }, 'a sign-in stays the owner\'s move');
    for (const read of ['unread', 'not_read', 'failed']) {
        assert.deepEqual(row({ accounts: roster('failed', read) }), { text: 'API keys could not be read', owner: false }, `${read}: no count is claimed`);
    }
    // A document that was read and lists no connections says nothing of keys: nothing failed.
    assert.equal(homeAnswers({ settings: {}, accounts: roster('passed') }).accounts.text, '2 accounts');
    assert.equal(homeAnswers({ settings: {} }).accounts, undefined);
});

test('the Accounts summary counts membership keys separately', () => {
    const membership = { id: 'openai-compatible@my-key', kind: 'openai-compatible', name: 'my-key', configured: true };
    const connections = (rows) => homeAnswers({ settings: { _meta: { connections: rows },
        OUROBOROS_CONNECTIONS: [{ kind: membership.kind, name: membership.name, profile: 'kimi-code' }] } }).accounts.text;
    assert.equal(connections([membership]), '1 membership key');
    assert.equal(connections([membership, { id: 'openai', configured: true }]), '1 API key, 1 membership key');
});

test('search opens the Xindu key editor from More providers', () => {
    const hit = searchSettings('Xindu', searchEntries({ forms: [] })).find((entry) => entry.id === 'door:xindu');
    assert.equal(hit?.to, 'accounts/key/new/xindu');
});

test('search finds the Hopscotch entry behind More providers and opens its page', () => {
    for (const words of ['Hopscotch', 'Hopscotch key', 'More providers']) {
        assert.deepEqual(searchSettings(words, searchEntries({ forms: [] })).filter((entry) => entry.id === 'door:hopscotch')
            .map((hit) => [hit.to, hit.name, hit.where]), [[HOPSCOTCH.path, 'Hopscotch', 'Accounts and keys › More providers']], words);
    }
});

test('search finds the one Kimi entry behind More providers by either plan’s words and opens its page', () => {
    const entries = searchEntries({ forms: [] });
    for (const words of ['Kimi', 'Kimi Code', 'membership key', 'Kimi Open Platform', 'PAYG', 'pay as you go', 'Moonshot', 'More providers']) {
        const hits = searchSettings(words, entries).filter((entry) => entry.id.startsWith('door:kimi'));
        assert.deepEqual(hits.map((hit) => [hit.id, hit.to, hit.name, hit.where]),
            [['door:kimi', KIMI.path, 'Kimi', 'Accounts and keys › More providers']], words);
    }
});

test('Host computer and Updates answer on every host: who can open it where the host starts nothing, the version until the status is read', () => {
    const listens = (reachability) => ({ _meta: { reachability } });
    const computer = (facts) => homeAnswers(facts).computer?.text;
    // The desktop app knows how it starts: that is the answer, whatever listens.
    assert.equal(computer({ autostart: { state: 'on' }, settings: listens('lan_reachable') }), 'Starts at sign-in');
    // A browser or a server host starts nothing itself (`unavailable`): the row says who can open it, from the settings read.
    assert.equal(computer({ autostart: { state: 'unavailable' }, settings: listens('loopback_only') }), 'Open only here');
    assert.equal(computer({ autostart: { state: 'unavailable' }, settings: listens('lan_reachable') }), 'Open to your network');
    assert.equal(computer({ autostart: { state: 'unavailable' }, settings: listens('host_ip_unknown') }), 'Open to your network');
    assert.equal(computer({ autostart: null, settings: listens('loopback_only') }), 'Open only here', 'a failed host read still leaves the settings\' fact');
    // Nothing is claimed before the host answered (no word that the next read would replace), nor from a document
    // that does not say what listens; a read that failed with nothing else to say says so.
    assert.equal(computer({ settings: listens('loopback_only') }), undefined);
    assert.equal(computer({ autostart: { state: 'unavailable' }, settings: { _meta: {} } }), undefined);
    assert.equal(computer({ autostart: { state: 'unavailable' } }), undefined);
    assert.equal(computer({ autostart: null, settings: null }), 'Could not be read');
    assert.equal(computer({ autostart: { state: 'unavailable' }, settings: null }), 'Could not be read');
    assert.equal(computer({ autostart: null, settings: { _meta: {} } }), 'Not checked', 'the document was read: only the host was not');
    // Updates: the running version from the state snapshot until the status read answers, then what that read says.
    const updates = (facts) => homeAnswers(facts).updates?.text;
    assert.equal(updates({ state: { version: '7.10.2' } }), 'Version 7.10.2');
    assert.equal(updates({ state: {} }), undefined, 'no version, no claim');
    assert.equal(updates({ state: { version: '7.10.2' }, update: { managed: true, check_ok: true, current_version: '7.10.2' } }), 'Up to date · 7.10.2');
    assert.equal(updates({ state: { version: '7.10.2' }, update: null }), 'Not checked', 'a status read that failed says so');
    // An update that waits says what it brings, in the owner's colour: the row's name already says Updates, and the
    // list's one line keeps the number whole ("Update available: 163 ne…" lost it).
    const waiting = { managed: true, check_ok: true, available: true, safe_to_apply: true, current_version: '7.10.2' };
    assert.deepEqual(homeAnswers({ update: { ...waiting, latest_version: '7.10.2', behind: 163 } }).updates, { text: '163 new changes', owner: true });
    assert.equal(updates({ update: { ...waiting, latest_version: '7.11.0' } }), '7.10.2 → 7.11.0');
});

test('the card says who it is and its state, never that nothing waits', () => {
    assert.deepEqual(beingState({ connected: true, ready: true }), { text: 'Online', tone: 'ok' });
    assert.deepEqual(beingState({ connected: false, ready: true }), { text: 'Reconnecting…', tone: 'muted' });
    assert.deepEqual(beingState({ connected: true, ready: false, boot: { phase: 'failed', error: 'x' } }), { text: 'Start failed', tone: 'danger' });
    // Only a body that said ready is Online: none read yet, or one forgotten at a disconnect, keeps Starting….
    assert.deepEqual(beingState({ connected: true }), { text: 'Starting…', tone: 'muted' });
    assert.deepEqual(beingState({ connected: true, ready: false, boot: null }), { text: 'Starting…', tone: 'muted' });
    assert.deepEqual(beingState({ connected: true, ready: false, boot: {
        phase: 'serving', dialogue_ready: true, steps: [{ name: 'startup:task_recovery', state: 'running' }],
    } }), { text: 'Chat ready · restoring saved work', tone: 'muted' }, 'the card has room for the step the bar may drop');
});

test('a failed start is the card\'s first line: its cause beside it and Restart, never only a word', async (t) => {
    const failed = { supervisor_ready: false, boot: { phase: 'failed', error: 'Supervisor init failed: queue RPC failed', steps: [] } };
    assert.deepEqual(needRows({ state: failed }), [{ kind: 'start', id: 'start', owner: true, action: 'Restart', run: 'restart',
        text: 'Ouroboros could not finish starting.', note: 'Supervisor init failed: queue RPC failed' }]);
    const held = { ...failed.boot, error: 'The file is empty.\nExpecting value', steps: [{ name: 'settings', state: 'failed' }] };
    assert.equal(needRows({ state: { ...failed, boot: held } })[0].note, 'The file is empty.', 'its owner\'s words, without the parser\'s');
    for (const state of [{ supervisor_ready: true, boot: failed.boot }, { supervisor_ready: false, boot: { phase: 'serving', steps: [] } }, null]) {
        assert.deepEqual(needRows({ state }), [], 'readiness outranks the phase, and a start that goes on is no need');
    }
    // The page's newest snapshot reaches the card while it shows (app.js applies each): the start's word follows it.
    const { content } = world(t);
    const starting = { supervisor_ready: false, boot: { phase: 'serving', dialogue_ready: true, steps: [{ name: 'extensions', state: 'running' }] } };
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => starting } } });
    t.after(() => home.dispose());
    await home.refresh();
    await settle();
    const stateEl = content.querySelector('[data-being-state]');
    assert.equal(stateEl.textContent, 'Chat ready · loading extensions');
    home.stateApplied(failed);
    assert.equal(stateEl.textContent, 'Start failed');
    const startRow = content.querySelector('[data-needs="start"]');
    assert.equal(startRow.querySelector('.ui-row-meta').textContent, 'Supervisor init failed: queue RPC failed');
    assert.equal(startRow.querySelector('[data-need-action]').textContent, 'Restart');
    home.stateApplied({ supervisor_ready: true });
    assert.equal(stateEl.textContent, 'Online');
    assert.equal(content.querySelector('[data-needs="start"]'), null);
});

// The card's word against an outage (#3376 M2): a live socket proves only the transport, as for the room's bar
// (docs/DESIGN.md "Foreground and state colour"), so Online needs a snapshot that states readiness.
test('the card says Online only from a snapshot that states readiness; a close and a reconnect forget older snapshots', async (t) => {
    // The card's word for one body, as its reducer (createHostStart, the header's) reads it.
    const cardWord = (state) => {
        const start = createHostStart();
        start.read(state);
        return beingState({ connected: true, ready: start.ready(), boot: start.status().bootPhase });
    };
    for (const state of [null, {}, { supervisor_error: 'Supervisor init failed: x' }]) {
        assert.deepEqual(cardWord(state), { text: 'Starting…', tone: 'muted' }, JSON.stringify(state));
    }
    // A head start that failed and was replaced leaves its failed step in a ready boot: readiness outranks it.
    const recovered = { supervisor_ready: true, boot: { phase: 'ready', dialogue_ready: true, tasks_ready: true,
        steps: [{ name: 'startup:event_queue', state: 'failed', error: 'OSError: the first event-bus Queue() RPC is refused' }] } };
    assert.deepEqual([cardWord(recovered), needRows({ state: recovered })], [{ text: 'Online', tone: 'ok' }, []]);
    const { content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    let connected = true;
    let latest = { supervisor_ready: true };
    const handlers = new Map();
    const ws = { isConnected: () => connected, on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); } };
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws, stateSnapshots: { latest: () => latest } } });
    t.after(() => home.dispose());
    await home.refresh(['settings']);
    const word = () => content.querySelector('[data-being-state]').textContent;
    assert.equal(word(), 'Online');
    connected = false;
    latest = null;  // the page's sequencer retires its bodies at every socket change (app.js)
    handlers.get('close')({});
    assert.equal(word(), 'Reconnecting…');
    // A valid HTTP poll can finish while the socket is down, answered by the server from before a restart.
    latest = { supervisor_ready: true };
    home.stateApplied(latest);
    assert.equal(word(), 'Reconnecting…');
    connected = true;
    latest = null;  // open retires that intermediate reply in the page's sequencer
    handlers.get('open')({ previouslyConnected: true });
    assert.equal(word(), 'Starting…', 'the reconnect forgets that reply, as the header does: it may not be this server\'s');
    home.stateApplied({ supervisor_ready: true });
    assert.equal(word(), 'Online', 'a body read after the reconnect proves readiness again');
    home.stateApplied({ supervisor_ready: false, boot: { phase: 'serving', dialogue_ready: true, steps: [{ name: 'extensions', state: 'running' }] } });
    assert.equal(word(), 'Chat ready · loading extensions', 'a newer snapshot speaks at once, without a reload');
    home.hide();  // off screen (settings.js): the newest snapshot is kept, nothing is painted
    home.stateApplied({ supervisor_ready: false, boot: { phase: 'failed', error: 'Supervisor init failed: x', steps: [] } });
    assert.equal(word(), 'Chat ready · loading extensions');
    await home.refresh([]);
    assert.equal(word(), 'Start failed', 'shown again, the card says the newest snapshot it was given');
    home.stateApplied({ supervisor_ready: true });
    assert.equal(word(), 'Online');
});

test('a state read from before an outage never repaints the card: the page\'s one sequencer orders the replies', async (t) => {
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    let connected = true;
    let home = null;
    const handlers = new Map();
    const ws = { isConnected: () => connected, on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); } };
    // As in app.js: every body the sequencer applies reaches the card; a socket change retires the older reads.
    const snapshots = createStateSnapshotSequencer((data) => home?.stateApplied(data));
    const answers = [];
    const body = (data) => ({ ok: true, status: 200, json: async () => data });
    env.routes.set('/api/state', () => new Promise((resolve) => { answers.push(resolve); }));
    home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws, stateSnapshots: snapshots } });
    t.after(() => home.dispose());
    const shown = home.refresh(['settings', 'state']);  // the list comes on screen: its state read is in flight
    await settle();
    assert.equal(answers.length, 1);
    connected = false;
    snapshots.retire();
    handlers.get('close')({});
    connected = true;
    snapshots.retire();
    handlers.get('open')({ previouslyConnected: true });
    const reread = snapshots.gate(true).then((request) => request && readStateSnapshot(snapshots, request));  // app.js's read after an open
    await settle();
    assert.equal(answers.length, 2);
    const word = () => content.querySelector('[data-being-state]').textContent;
    assert.equal(word(), 'Starting…', 'reconnected, nothing read yet');
    answers[1](body({ supervisor_ready: false, boot: { phase: 'serving', dialogue_ready: true,
        steps: [{ name: 'startup:worker_spawn', state: 'running' }] } }));
    await reread;
    assert.equal(word(), 'Chat ready · starting executors');
    answers[0](body({ supervisor_ready: true }));  // the older generation answers last
    await shown;
    await settle();
    assert.equal(word(), 'Chat ready · starting executors', 'an older generation never paints over a newer one');
});

// A page module that stopped or is held in this page is a standing case (host_modules.js `pageModuleCases`): one entry
// each on Ouroboros's card with its own action, and the count on Extensions' one door beside its present answer, whose
// MCP sign-in keeps its own mark and entries.
const moduleFacts = ({ held = [], faults = [], stopped = false } = {}) => ({ stopped,
    held: held.map((key) => ({ key, revision: 'r1', skill: 'voice', skill_label: 'Voice', label: key.split(':')[1], reason: 'start' })),
    faults: faults.map((key) => ({ key, revision: 'r1', skill: 'voice', skill_label: 'Voice', label: key.split(':')[1], reason: 'boom', current: true })) });

test('each page-module case is an entry with its action, and the Extensions row counts cases beside MCP sign-in', () => {
    const signIn = { enabled: true, servers: [{ id: 'journalbox', name: 'Journalbox', enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required' } }] };
    const skills = { skills: [{ name: 'voice' }] };
    const door = (pageModules, tools = undefined) => homeAnswers({ skills, tools, pageModules }).extensions;
    assert.deepEqual(door(moduleFacts()), { text: '1 skill', owner: false }, 'no case: the answer as it was');
    assert.deepEqual(door(undefined), { text: '1 skill', owner: false });
    assert.deepEqual(door(moduleFacts({ faults: ['voice:stt'] })), { text: '1 skill · 1 needs you', owner: true });
    assert.deepEqual(door(moduleFacts({ faults: ['voice:stt'], held: ['voice:tts'] })), { text: '1 skill · 2 need you', owner: true },
        'two modules of one skill are two cases');
    assert.deepEqual(door(moduleFacts(), signIn), { text: '1 skill · 1 of 1 MCP server on · 1 needs sign-in', owner: true }, 'a sign-in keeps its own mark');
    assert.deepEqual(door(moduleFacts({ held: ['voice:tts'] }), signIn), { text: '1 skill · 1 of 1 MCP server on · 1 needs sign-in · 1 needs you', owner: true });
    assert.deepEqual(homeAnswers({ pageModules: moduleFacts({ held: ['voice:tts'] }) }).extensions, { text: '1 needs you', owner: true },
        'a case is known in this page before any read');

    const rows = needRows({ tools: signIn, pageModules: moduleFacts({ faults: ['voice:stt'], held: ['voice:tts'] }) });
    assert.deepEqual(kinds(rows), ['mcp-server:journalbox', 'page-module:voice:stt@r1', 'page-module:voice:tts@r1'], 'sign-in keeps its entry');
    assert.deepEqual(rows.slice(1).map((row) => [row.owner, row.text, row.note, row.action, row.skill, row.start?.key, row.start?.revision]), [
        [true, 'stt (Voice) stopped working', 'boom', 'Open', 'voice', undefined, undefined],
        [true, 'tts (Voice) did not start', 'Held back: the page stopped while this was starting last time.', 'Start it', undefined, 'voice:tts', 'r1'],
    ]);
    const stopped = needRows({ pageModules: moduleFacts({ held: ['voice:tts'], stopped: true }) });
    assert.deepEqual(stopped.map((row) => [row.action, row.skill, row.start, row.note]),
        [['Open', 'voice', undefined, 'Reload this page to restore it.']], 'after Panic no Start it is offered');
    assert.deepEqual(needRows({ pageModules: moduleFacts() }), []);
});

test('the card and the Extensions row follow the page\'s module facts in place; Start it and Open act on their own case', async (t) => {
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    let facts = moduleFacts();
    const listeners = new Set();
    const started = [];
    const modules = { pageModuleFacts: () => facts, onFactsChange: (fn) => { listeners.add(fn); return () => listeners.delete(fn); },
        startHeldModule(key, revision) { started.push([key, revision]); return true; } };
    const tell = (next) => { facts = next; listeners.forEach((fn) => fn()); };
    const home = mountSettingsHome(content, { open() {}, store, modules,
        ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({ supervisor_ready: true }) } } });
    await home.refresh();
    await settle();
    const card = content.querySelector('[data-settings-card]');
    const entries = () => card.querySelectorAll('[data-needs="page-module"]').map((row) => row.dataset.needId);
    const door = () => content.querySelector('[data-settings-open="extensions"]').querySelector('[data-settings-answer]').textContent;
    assert.deepEqual(entries(), []);
    assert.equal(door(), '1 skill · No MCP servers');
    // Facts that arrive while the home is on screen are painted there, without a reopen or a read.
    const calls = env.calls.length;
    tell(moduleFacts({ faults: ['voice:stt'], held: ['voice:tts'] }));
    assert.deepEqual(entries(), ['voice:stt@r1', 'voice:tts@r1']);
    assert.equal(door(), '1 skill · No MCP servers · 2 need you');
    assert.equal(card.querySelector('[data-being-count]').textContent, '2 things need you');
    assert.equal(env.calls.length, calls, 'nothing is read for them');
    const press = (id) => card.fire('click', { target: card.querySelector(`[data-need-id="${id}"]`).querySelector('[data-need-action]') });
    const opened = [];
    const onOpen = (event) => opened.push(event.detail);
    env.window.addEventListener('ouro:open-skills', onOpen);
    t.after(() => env.window.removeEventListener('ouro:open-skills', onOpen));
    await press('voice:stt@r1');
    assert.deepEqual(opened, [{ skill: 'voice' }], 'Open asks Extensions for that skill\'s card');
    assert.deepEqual(started, []);
    await press('voice:tts@r1');
    assert.deepEqual(started, [['voice:tts', 'r1']], 'Start it starts that module, for the revision it was drawn for');
    tell(moduleFacts({ faults: ['voice:stt'] }));
    assert.deepEqual(entries(), ['voice:stt@r1'], 'the started case leaves, and only it');
    assert.equal(door(), '1 skill · No MCP servers · 1 needs you');
    assert.equal(card.querySelector('[data-being-count]').textContent, 'One thing needs you');
    home.dispose();
    assert.equal(listeners.size, 0, 'the home lets the runtime go');
});

test('the Extensions row keeps no count of a case that is gone, also before its skills and MCP reads settled', async (t) => {
    const { content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    let facts = moduleFacts({ faults: ['voice:stt'] });
    const listeners = new Set();
    const modules = { pageModuleFacts: () => facts, onFactsChange: (fn) => { listeners.add(fn); return () => listeners.delete(fn); } };
    // Mounted and not yet on screen: nothing is read, so the case alone answers the row.
    const home = mountSettingsHome(content, { open() {}, store, modules, ctx: { ws: { isConnected: () => true } } });
    t.after(() => home.dispose());
    const row = content.querySelector('[data-settings-open="extensions"]');
    const said = () => [row.querySelector('[data-settings-answer]').textContent, row.querySelector('.settings-door-mark').dataset.hue || ''];
    assert.deepEqual(said(), ['1 needs you', 'owner']);
    facts = moduleFacts();
    listeners.forEach((fn) => fn());
    assert.deepEqual(said(), ['', 'ink'], 'the case cleared: the row says nothing of it and has no owner mark from it');
    assert.equal(row.querySelector('.settings-door-mark').hidden, true);
});

test('a row whose fact is not read keeps what it shows: only Extensions drops a count that is gone', async (t) => {
    const { env, content } = world(t);
    // One account read through the real store; then the home's settings read is held while the next status read fails.
    let ok = true;
    const payload = { daemon: { state: 'running' }, harnesses: [], quota: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
        profiles: { profiles: [{ profile: { harness_id: 'codex', profile_id: 'fixture', enabled: true }, status: { verification: 'passed' }, identity: {} }] } };
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok, status: ok ? 200 : 503, json: async () => payload }) });
    const gate = deferred();
    env.routes.set('/api/settings', () => gate.promise);
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings } });
    t.after(() => { home.dispose(); store.dispose(); });
    await store.refresh();
    const answer = () => content.querySelector('[data-settings-open="accounts"]').querySelector('[data-settings-answer]').textContent;
    const pending = home.refresh(['settings']);
    assert.equal(answer(), '1 account');
    ok = false;
    await store.refresh();
    assert.equal(answer(), '1 account', 'the read failed and settings are not read yet: the row keeps its last words');
    gate.resolve(reply({ _meta: { connections: [] } }));
    await pending;
    assert.equal(answer(), '0 API keys', 'and says the new fact once one is read');
    // The two facts fail apart: the settings read is refused while the roster is read again, and the other way round.
    ok = true;
    await store.refresh();
    env.routes.set('/api/settings', () => reply({ error: 'starting' }, 503));
    await home.refresh(['settings']);
    assert.equal(answer(), '1 account · API keys could not be read');
    env.routes.set('/api/settings', () => reply({ _meta: { connections: [{ id: 'openai', configured: true }] } }));
    await home.refresh(['settings']);
    assert.equal(answer(), '1 account, 1 API key');
});

test('Home drops stale Restart on read failure, keeps Main, and ignores failures overtaken by a successful read', async (t) => {
    const { env, content } = world(t);
    const { home, answer } = listHome(t, content);
    const doc = (model) => ({ ...ANSWERS['/api/settings'], OUROBOROS_MODEL: model, OUROBOROS_SAFETY_OWNER_RULES: ' be kind ',
        _meta: { restart_state: { restart_required: true, restart_keys: [], restart_source_unknown_keys: ['OUROBOROS_SERVER_HOST'], local_model: { pending_keys: [] } },
            policy_state: { access: { configured: 'cyber_pro', current_process: 'pro', restart_required: true } } } });
    const restart = () => content.querySelectorAll('[data-needs="restart"]').length;
    let answerWith = () => reply({ error: 'starting' }, 503);
    env.routes.set('/api/settings', () => answerWith());
    await home.refresh(['settings']);
    await settle();
    for (const to of ['models', 'agents', 'rules', 'permissions']) assert.equal(answer(to), 'Could not be read', to);
    assert.equal(restart(), 0);
    answerWith = () => reply(doc('openrouter::z-ai/glm-5.3'));
    await home.refresh(['settings']);
    await settle();
    assert.deepEqual([answer('models'), answer('rules'), answer('permissions'), restart()],
        ['glm-5.3', 'Written', 'Pro now, Cyber Pro after restart', 1]);
    answerWith = () => reply({ error: 'starting' }, 503);
    await home.refresh(['settings']);
    await settle();
    assert.deepEqual([answer('models'), answer('rules'), answer('permissions'), restart()],
        ['glm-5.3', 'Could not be read', 'Could not be read', 0]);
    await home.refresh([]);
    assert.equal(restart(), 0, 'an unrelated repaint must not restore the stale action');
    const gate = deferred();
    answerWith = () => gate.promise;
    const older = home.refresh(['settings']);
    await settle();
    answerWith = () => reply(doc('openrouter::qwen/qwen3.8'));
    await readSettings({ join: false });  // the Models page's own fresh read meanwhile
    gate.resolve(reply({ error: 'starting' }, 503));
    await older;
    await settle();
    assert.deepEqual([answer('models'), answer('rules'), answer('permissions')], ['qwen3.8', 'Written', 'Pro now, Cyber Pro after restart']);

    // Home joined the reconnect, but Accounts started its own newer read. The joined result supplies no new facts.
    const reconnect = deferred(), accounts = deferred();
    let calls = 0;
    answerWith = () => [reconnect, accounts][calls++].promise;
    const a = readSettings({ acceptedOnly: true });
    const joined = home.refresh(['settings']);
    const b = readSettings().catch(() => null);
    reconnect.resolve(reply(doc('openrouter::unaccepted')));
    assert.equal(await a, null);
    await joined;
    assert.deepEqual([answer('models'), answer('permissions'), restart()], ['qwen3.8', 'Pro now, Cyber Pro after restart', 1]);
    accounts.resolve(reply({ error: 'offline' }, 503));
    await b;
    await settle();
    assert.deepEqual([answer('models'), answer('permissions'), restart()], ['qwen3.8', 'Could not be read', 0]);
    assert.equal(calls, 2, 'Home joined A and learned about B without requesting C');

    answerWith = () => reply(doc('openrouter::qwen/qwen3.8'));
    await home.refresh(['settings']);
    answerWith = () => Promise.reject(new DOMException('cancelled', 'AbortError'));
    await home.refresh(['settings']);
    assert.deepEqual([answer('models'), answer('permissions'), restart()], ['qwen3.8', 'Pro now, Cyber Pro after restart', 1]);
});

test('Home withdraws Main’s old name and source only when the displayed choice needs a new read', async (t) => {
    const { env, content } = world(t);
    const { home, answer } = listHome(t, content);
    const key = 'OUROBOROS_MODEL', slot = 'models/role/main';
    const before = { ...ANSWERS['/api/settings'], _meta: { tokens: { [key]: 'before' } } };
    const after = { ...before, [key]: 'openrouter::qwen/qwen3.8', _meta: { tokens: { [key]: 'after' } } };
    let pending = deferred(), next = () => reply(before);
    env.routes.set('/api/settings', () => next());
    env.routes.set('/api/owner/safety-model', () => reply({ ok: true, status: 'saved', receipt: 'unavailable' }));
    const glyph = () => content.querySelector('[data-settings-open="models"]').querySelector('[data-settings-glyph]').dataset.glyph;
    await home.refresh(['settings']);
    const provider = glyph();
    assert.ok(provider.includes('M16.778'), 'the old choice carries an OpenRouter mark');

    next = () => pending.promise;
    const warm = home.refresh(['settings']);
    assert.deepEqual([answer('models'), glyph()], ['glm-5.3', provider], 'a passive warm read keeps Main as shown');
    pending.resolve(reply(before));
    await warm;

    pending = deferred();
    const outcome = await writeModelKeys(slot, { [key]: after[key] }, before);
    assert.equal(outcome.needsRead, true);
    assert.equal(answer('models'), 'Reading…');
    const neutral = glyph();
    assert.notEqual(neutral, provider);

    pending.resolve(reply({ ...after, _meta: { unreadable: true } }));
    await settle();
    assert.deepEqual([answer('models'), glyph()], ['Could not be read', neutral]);
    next = () => reply(after);
    await home.refresh(['settings']);
    assert.deepEqual([answer('models'), glyph()], ['qwen3.8', provider]);
});

test('after this page\'s Panic a skill that leaves takes its case off the card and the Extensions row', async (t) => {
    const { content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    // The page's real runtime over a real contributions store, holding everything on this load.
    const held = { key: 'voice:tts', skill: 'voice', skill_label: 'Voice', label: 'Reading', revision: 'r1',
        render: { kind: 'host', url: '/api/extensions/voice/ui/r1/ui/tts.js' } };
    let payload = { contributions: [held] };
    const contributions = createContributionsStore({ client: { uiContributions: async () => payload } });
    await contributions.refresh();
    const win = { location: { href: 'http://127.0.0.1:8765/?hold=all#chat' }, addEventListener() {}, removeEventListener() {} };
    const modules = createHostModules({ store: contributions, win, holds: createHolds({ win }), notice: () => null }).start();
    t.after(() => modules.destroy());
    const home = mountSettingsHome(content, { open() {}, store, modules,
        ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({ supervisor_ready: true }) } } });
    t.after(() => home.dispose());
    await home.refresh();
    await settle();
    const entries = () => content.querySelectorAll('[data-needs="page-module"]').map((row) => row.dataset.needId);
    const door = () => content.querySelector('[data-settings-open="extensions"]').querySelector('[data-settings-answer]').textContent;
    assert.deepEqual(entries(), ['voice:tts@r1']);
    assert.equal(door(), '1 skill · No MCP servers · 1 needs you');
    modules.stop();  // this page's Panic
    assert.deepEqual(entries(), ['voice:tts@r1'], 'the case stays, with Open');
    payload = { contributions: [] };
    await contributions.refresh();
    assert.deepEqual(entries(), [], 'the skill left: no entry on the card');
    assert.equal(door(), '1 skill · No MCP servers', 'and no count on the Extensions row');
});

test('showing the home reads only what is passive: no catalogue, no review pool, no wake, no refresh, no status poll', async (t) => {
    const { env, content } = world(t);
    const statusReads = [];
    const store = createClaudexorStatusStore({ fetchImpl: async (url) => { statusReads.push(url); return { ok: false, status: 503, json: async () => ({}) }; } });
    t.after(() => store.dispose());
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({ supervisor_ready: true }) } } });
    t.after(() => home.dispose());
    await home.refresh();
    await settle();
    assert.deepEqual([...new Set(env.calls)].sort(), Object.keys(ANSWERS).sort(), 'the home\'s own reads, each a GET that starts nothing');
    // A start is any read under these addresses but the passive ones the home reads, which ANSWERS lists exactly.
    for (const url of STARTS) assert.ok(!env.calls.some((call) => String(call).startsWith(url) && !Object.hasOwn(ANSWERS, String(call))), url);
    assert.deepEqual(statusReads, [], 'the accounts store is read as it stands, never asked');
    assert.equal(store.subscriberCount, 1);
    assert.equal(store.polling, false, 'the home is no visible surface of the store: it arms no poll');
    // The card: an accounts facet nobody read is no line of it (no Check that would read or wake), and nothing claims
    // that nothing waits.
    const card = content.querySelector('[data-settings-card]');
    assert.deepEqual(card.querySelectorAll('[data-needs]').map((row) => [row.dataset.needs, row.dataset.needId]), []);
    assert.equal(card.querySelector('[data-need-action]'), null);
    assert.equal(card.querySelector('[data-being-state]').textContent, 'Online');
    assert.equal(card.querySelector('[data-being-count]').hidden, true);
    assert.doesNotMatch(card.textContent, /nothing/i);
    const answer = (to) => content.querySelector(`[data-settings-open="${to}"]`).querySelector('[data-settings-answer]').textContent;
    // The Accounts row says nothing it did not read: no count of accounts, and no keys from a document that lists none.
    assert.deepEqual(['models', 'rules', 'extensions', 'storage', 'accounts'].map(answer),
        ['glm-5.3', 'Empty', '1 skill · No MCP servers', 'Not measured', '']);
    await settle();
    assert.deepEqual(statusReads, [], 'still no read of the status and no wake');
});

// The Models door says Main's source: its own mark — the record's program when one is held, else the source's own
// exact mark entry — by the catalogue a model sheet already holds; an adopter repaints that one glyph, never a
// read, never a whole list.
test('the Models door wears its source\'s own mark, and a late record repaints only that glyph', async (t) => {
    // Already held when the home is first shown: the true mark at once, and nothing read for it.
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity', credentialHarness: 'agy' }] });
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    env.routes.set('/api/settings', async () => ({ ok: true, status: 200, json: async () => ({ ...ANSWERS['/api/settings'],
        OUROBOROS_MODEL: 'claudexor::agy=claude-opus-5-5' }) }));
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    await home.refresh(['settings']);
    await settle();
    const glyph = (to) => content.querySelector(`[data-settings-open="${to}"]`).querySelector('[data-settings-glyph]');
    const drawn = () => glyph('models').dataset.glyph;
    assert.match(drawn(), /viewBox="0 0 180 180"/, 'a held record draws its mark at first paint');
    assert.ok(!env.calls.some((call) => String(call).startsWith('/api/model-catalog')), 'showing the home still reads no catalogue');
    // A read gap (another window's read, a cleared list): the saved source keeps its own mark.
    const rules = glyph('rules').dataset.glyph, reads = env.calls.length;
    modelCatalog.adopt({ items: [], model_sources: [] });
    await settle();
    assert.match(drawn(), /viewBox="0 0 180 180"/, 'no record: its own exact mark stays');
    // A record adopted late wins over the saved mark: one glyph, nothing read, no other row touched.
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity', credentialHarness: 'claude' }] });
    await settle();
    assert.match(drawn(), /d="m4\.7144 15\.9555/, 'the record\'s program: Claude Code\'s star');
    assert.equal(glyph('rules').dataset.glyph, rules, 'another row\'s glyph is untouched');
    assert.equal(env.calls.length, reads, 'a mark reads nothing');
    // The same descriptor again writes nothing: the drawn node stays the one the owner sees.
    const node = glyph('models').firstChild;
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity', credentialHarness: 'claude' }] });
    await settle();
    assert.equal(glyph('models').firstChild, node, 'an unchanged result writes nothing');
    // A record that names no program is no evidence of one: the door's neutral cube returns.
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity', credentialHarness: '' }] });
    await settle();
    assert.doesNotMatch(drawn(), /viewBox="0 0 180 180"/, 'an unbound record is never branded');
    assert.doesNotMatch(drawn(), /m4\.7144/, 'nor does the earlier program\'s mark stay');
});

// A known provider as Main's source wears its own sourced mark on the door too — the same one answer every other
// surface draws of that source (model_source_mark.js) — and a provider without a sourced mark keeps the cube.
test('the Models door wears a known provider\'s own mark; the cube only where the source has none', async (t) => {
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    env.routes.set('/api/settings', async () => ({ ok: true, status: 200, json: async () => ({ ...ANSWERS['/api/settings'],
        OUROBOROS_MODEL: 'openai/gpt-6' }) }));
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    await home.refresh(['settings']);
    await settle();
    const drawn = () => content.querySelector('[data-settings-open="models"]').querySelector('[data-settings-glyph]').dataset.glyph;
    assert.match(drawn(), /M16\.778 1\.844v1\.919/, 'OpenRouter\'s split arrows, the same sourced mark as every surface');
    env.routes.set('/api/settings', async () => ({ ok: true, status: 200, json: async () => ({ ...ANSWERS['/api/settings'],
        OUROBOROS_MODEL: 'zai::glm-5.3' }) }));
    await home.refresh(['settings']);
    await settle();
    assert.doesNotMatch(drawn(), /M16\.778/, 'a provider with no sourced mark of its own keeps the cube');
});

test('the Models door uses Main’s local flag rather than its spelling', async (t) => {
    let saved = { ...ANSWERS['/api/settings'], OUROBOROS_MODEL: 'zai::glm-5.3' };   // no sourced mark: the cube
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    env.routes.set('/api/settings', async () => ({ ok: true, status: 200, json: async () => saved }));
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    await home.refresh(['settings']);
    await settle();
    const drawn = () => content.querySelector('[data-settings-open="models"]').querySelector('[data-settings-glyph]').dataset.glyph;
    const cube = drawn();
    for (const [model, flag] of [['qwen3 (local)', 'false'], ['openai::gpt-6 (local)', false], ['claudexor::codex=gpt-6 (local)', 'false']]) {
        saved = { ...ANSWERS['/api/settings'], OUROBOROS_MODEL: model, USE_LOCAL_MAIN: flag };
        await home.refresh(['settings']);
        await settle();
        assert.notEqual(drawn(), cube, `a remote Main (${model}) wears its provider or harness mark`);
    }
    saved = { ...ANSWERS['/api/settings'], OUROBOROS_MODEL: 'claudexor::codex=gpt-6 (local)', USE_LOCAL_MAIN: 'true' };
    await home.refresh(['settings']);
    await settle();
    assert.equal(drawn(), cube, 'the flag is still enough by itself');
    saved = { ...ANSWERS['/api/settings'], OUROBOROS_MODEL: 'openai::gpt-6', USE_LOCAL_MAIN: 'false' };
    await home.refresh(['settings']);
    await settle();
    assert.match(drawn(), /M239\.184/, 'OpenAI as Main still wears its knot');
});

test('the card\'s first word follows the socket: an open or a close repaints it and reads nothing', async (t) => {
    // The home can finish its reads before the socket's first open; since it reads only when it comes on screen, that
    // open alone must move the card off Reconnecting.
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    let connected = false;
    const handlers = new Map();
    const ws = { isConnected: () => connected, on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); } };
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws, stateSnapshots: { latest: () => ({ supervisor_ready: true }) } } });
    t.after(() => home.dispose());
    await home.refresh();
    await settle();
    const word = () => content.querySelector('[data-settings-card]').querySelector('[data-being-state]').textContent;
    assert.equal(word(), 'Reconnecting…', 'painted while the socket was down');
    const reads = env.calls.length;
    connected = true;
    handlers.get('open')?.({});
    assert.equal(word(), 'Online', 'the first open repaints the card');
    connected = false;
    handlers.get('close')?.({});
    assert.equal(word(), 'Reconnecting…', 'a close repaints it back');
    connected = true;
    handlers.get('open')?.({ previouslyConnected: true });  // before app.js's retire: the newest body is still the old one
    assert.equal(word(), 'Starting…', 'a reconnect repaints it without reading back the body from before it, ready as it is');
    await settle();
    assert.equal(env.calls.length, reads, 'none of them reads anything');
    home.dispose();
    assert.equal(handlers.has('open') || handlers.has('close'), false, 'dispose lets the socket go');
});

test('the card keeps the header\'s readiness rule over the page\'s sequencer: a reconnect never paints a retired Online', async (t) => {
    // The home is mounted at start and reads only when it comes on screen. app.js retires the page's sequencer on the
    // socket's close and open before the home's own handlers run (it registers first); the card and the list's own
    // Ouroboros row follow every body the sequencer applies (`watch`), keep what the last one said over a failed read,
    // and forget it at the close and again at a reconnect, never at the first open, as the header's createHostStart
    // does (chat.js): a poll applied while the socket was down may be the answer of the server from before a restart.
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    const snapshots = createStateSnapshotSequencer(() => {});
    let connected = false;
    const handlers = new Map();
    const ws = { isConnected: () => connected, on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); } };
    let opened = false;  // ws.js: an open after an earlier one is a reconnect (`previouslyConnected`)
    const emit = (type) => {  // app.js's handler, then the home's
        snapshots.retire();
        handlers.get(type)?.(type === 'open' ? { previouslyConnected: opened } : {});
        if (type === 'open') opened = true;
    };
    const apply = async (body) => snapshots.apply(await snapshots.gate(false), body);
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws, stateSnapshots: snapshots } });
    t.after(() => home.dispose());
    const words = () => [content.querySelector('[data-settings-card]').querySelector('[data-being-state]').textContent,
        content.querySelector('[data-overview-answer]').textContent];
    const said = (word) => [word, word];
    assert.deepEqual(words(), said('Reconnecting…'), 'painted while the socket was down');
    connected = true;
    emit('open');
    assert.deepEqual(words(), said('Starting…'), 'open, no state read yet: not Online');
    await apply({ supervisor_ready: true });
    assert.deepEqual(words(), said('Online'), 'a body the page read repaints the card: the home read nothing for it');
    snapshots.fail(await snapshots.gate(false));
    assert.deepEqual(words(), said('Online'), 'a failed read states nothing: the card keeps the last word, as the header does');
    await apply({ version: '7.10.2' });
    assert.deepEqual(words(), said('Online'), 'neither does a body without supervisor_ready');
    await apply({ supervisor_ready: true });
    await home.refresh([]);  // the home comes on screen while ready: its own copy now holds that Online body
    connected = false;
    emit('close');
    assert.deepEqual(words(), said('Reconnecting…'));
    connected = true;
    emit('open');
    assert.deepEqual(words(), said('Starting…'), 'the reconnect forgot the old Online: a restart is no longer Online here');
    const held = await snapshots.gate(false);
    assert.deepEqual(words(), said('Starting…'), 'still Starting… while the fresh read is in flight');
    snapshots.apply(held, { supervisor_ready: false, boot: { phase: 'failed', error: 'init failed' } });
    assert.deepEqual(words(), ['Start failed', 'Start failed · One thing needs you'],
        'the restart failed: the card says so, and its own row (#3376) is the one thing that needs the owner');
    await apply({ supervisor_ready: true });
    assert.deepEqual(words(), said('Online'));
    connected = false;
    emit('close');
    await apply({ supervisor_ready: true });  // a state poll the server from before a restart answered while the socket was down
    assert.deepEqual(words(), said('Reconnecting…'));
    connected = true;
    emit('open');
    assert.deepEqual(words(), said('Starting…'), 'the reconnect forgets that poll, as the header does: the server that answers now may be new');
    snapshots.fail(await snapshots.gate(false));
    assert.deepEqual(words(), said('Starting…'), 'a failed read after the reconnect proves nothing');
    await apply({ version: '7.10.2' });
    assert.deepEqual(words(), said('Starting…'), 'nor does a body that states no readiness');
    await apply({ supervisor_ready: true });
    assert.deepEqual(words(), said('Online'), 'a body read after the reconnect proves readiness again');
    // A failed start a poll read while the socket was down is forgotten with it: its Restart leaves with the word, and
    // returns only with a body read after the reconnect that says the start failed.
    connected = false;
    emit('close');
    await apply({ supervisor_ready: false, boot: { phase: 'failed', error: 'the old start failed' } });
    connected = true;
    emit('open');
    assert.deepEqual(words(), said('Starting…'));
    assert.equal(content.querySelector('[data-needs="start"]'), null, 'the failure read in the outage is no need of the server now');
    await apply({ supervisor_ready: false, boot: { phase: 'failed', error: 'init failed again' } });
    assert.deepEqual(words(), ['Start failed', 'Start failed · One thing needs you']);
    await apply({ supervisor_ready: true });
    connected = false;
    handlers.get('close')?.({});  // the home's close handler first this time, then app.js's retire
    snapshots.retire();
    connected = true;
    emit('open');
    assert.deepEqual(words(), said('Starting…'), 'in either order, the close does not read back the body before it');
    await apply({ supervisor_ready: true });
    assert.deepEqual(words(), said('Online'));
    assert.equal(env.calls.length, 0, 'the home read nothing');
    home.dispose();
    await apply({ supervisor_ready: false, boot: { phase: 'failed', error: 'later' } });
    assert.deepEqual(words(), said('Online'), 'dispose lets the sequencer go: a later body no longer repaints the card');
});

test('a page reads when it is shown, not when Settings is', async (t) => {
    const { env, content, state, showPage } = world(t);
    const reads = [];
    env.routes.set('/api/settings', async () => { reads.push(1); return { ok: true, status: 200, json: async () => ANSWERS['/api/settings'] }; });
    const controls = initSettings({ state, ws: env.ws, showPage, openDashboardTab() {}, setBeforePageLeave() {} });
    await controls.open('');
    await settle();
    const atHome = reads.length;
    assert.ok(atHome >= 1 && !env.calls.some((call) => STARTS.some((url) => String(call).startsWith(url) && !Object.hasOwn(ANSWERS, String(call)))));
    assert.equal(content.querySelectorAll('.settings-page').length, 0);
    // The rules page (settings_safety.js): its own read fires for its own path only.
    assert.ok(settingsPageFor('rules'));
    await controls.open('rules');
    await settle();
    assert.ok(reads.length > atHome, 'opening the page read its settings');
    const before = reads.length;
    env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'rules/over-it' } }));
    await settle();
    assert.equal(reads.length, before, 'a level shown over it rereads neither rules nor the Settings list');
    const level = content.querySelector('.settings-page');
    assert.equal(level.dataset.settingsPage, 'rules');
    assert.ok(level.querySelector('[data-setting-row="OUROBOROS_SAFETY_OWNER_RULES"]'));
});

test('the Context door shows Main and nothing else: with a project room open it posts no context mode', async (t) => {
    const { env, posts, state, shown, showPage } = world(t);
    state.activePage = 'settings';
    const dashboard = [];
    const controls = initSettings({ state, ws: env.ws, showPage, openDashboardTab: (...args) => dashboard.push(args), setBeforePageLeave() {} });
    // A project room is open over Main: showPage('chat') with no options is what closes it (app.js showPage).
    await controls.open('main:context');
    await settle();
    assert.deepEqual(shown.map(([page]) => page), ['chat'], 'Main is shown, the open Project closed by the page change itself');
    assert.deepEqual(posts, [], 'no POST /api/owner/context-mode, no write of any kind');
    assert.ok(!env.calls.some((call) => String(call).includes('context-mode')));
    assert.deepEqual(dashboard, []);
    // A door carries its destination row; the shell, not Settings, owns its return.
    await controls.open('dashboard:costs', { row: 'TOTAL_BUDGET' });
    assert.deepEqual(dashboard, [['costs', { row: 'TOTAL_BUDGET' }]]);
});

test('a page of Settings that names one of the pages both lists show by its Dashboard door opens it here; the same door from outside opens the Dashboard', async (t) => {
    const { env, state, showPage, layers } = world(t);
    const dashboard = [];
    let door = null;
    registerSettingsPage('test-live-door', { title: 'Door', mount(_body, { ctx }) { door = ctx.openSettings; } });
    const controls = initSettings({ state, ws: env.ws, showPage, layers, openDashboardTab: (...args) => dashboard.push(args), setBeforePageLeave() {} });
    await controls.open('test-live-door');
    await settle();
    door('dashboard:costs', { row: 'TOTAL_BUDGET' });
    assert.deepEqual([state.activePage, state.settingsPath, dashboard], ['settings', 'costs', []], 'opened under Settings, where the person is');
    door('dashboard:logs');
    assert.deepEqual(dashboard, [['logs', { row: '' }]], 'a page of the Dashboard alone is a door there, as before');
    await controls.open('dashboard:costs', { row: 'TOTAL_BUDGET' });
    assert.deepEqual(dashboard.at(-1), ['costs', { row: 'TOTAL_BUDGET' }], 'from outside Settings the door opens the Dashboard');
});

test('Settings\' one door uses ordinary navigation; Extensions and the five pages both lists show open here; a page\'s door retains its level for the shell return', async (t) => {
    const { env, content, state, shown, showPage, layers } = world(t);
    const dashboard = [];
    const controls = initSettings({ state, ws: env.ws, showPage, layers,
        openDashboardTab: (...args) => dashboard.push(args), setBeforePageLeave() {} });
    await controls.open('');
    await settle();
    const home = content.querySelector('[data-settings-home]');
    home.clientHeight = 500;
    home.getBoundingClientRect = () => ({ top: 0, bottom: 500 });
    home.querySelectorAll('[data-settings-open]').forEach((row) => { row.getBoundingClientRect = () => ({ top: 0, bottom: 40 }); });
    // What lives elsewhere is a door, marked as leaving, so its end shows beside a page too; its sign is the chevron of
    // any row that opens a page: another place opens in the same window. ↗ is a conversation's, as on the line that asks.
    const drawn = (to) => homeGroupsHtml().split(`data-settings-open="${to}"`)[1].split('</button>')[0];
    const [IN, OUT] = ['chevron-right', 'arrow-up-right'].map((name) => fluentIcon(name, 14, 'regular'));
    const circles = home.querySelector('[data-settings-open="page:circles"]');
    assert.ok(circles.hasAttribute('data-section-out'));
    assert.deepEqual([drawn('page:circles').includes(IN), drawn('page:circles').includes(OUT)], [true, false]);
    await home.fire('click', { target: circles });
    await settle();
    assert.deepEqual(shown.at(-1), ['circles', {}]);
    // Extensions, Consciousness, Evolution, Costs, Updates and Storage are rows like any other: no ↗, no destination in the
    // name, and a press opens the page as a level of Settings, no other place ever asked.
    await controls.open('');
    const left = shown.length;
    for (const name of ['extensions', 'consciousness', 'evolution', 'costs', 'updates', 'storage']) {
        assert.equal(home.querySelector(`[data-settings-open="dashboard:${name}"]`), null, `${name}: no door to the Dashboard`);
        const row = home.querySelector(`[data-settings-open="${name}"]`);
        assert.deepEqual([row.hasAttribute('data-section-out'), row.getAttribute('aria-label')], [false, null], name);
        await home.fire('click', { target: row });
        await settle();
        assert.deepEqual([state.activePage, state.settingsPath, row.getAttribute('aria-current')], ['settings', name, 'page'], name);
        assert.deepEqual(['.settings-page', '.settings-live-page'].flatMap((kind) => content.querySelectorAll(kind))
            .filter((level) => !level.hidden && !('settingsOverview' in level.dataset)).map((level) => level.dataset.settingsPage), [name], `${name} is the one level on screen`);
    }
    assert.deepEqual([dashboard, shown.length], [[], left], 'no door was taken');
    // A Settings page with a door to
    // Main, drawn and bound by the real row machinery (settings_controls.js), keeps the level contract:
    // an ordinary jump, and the shell's return restores the same node.
    const doorRow = structuredClone(rowById('voice:dictation'));
    registerSettingsPage('test-door-main', { title: 'Door page', mount(container, { ctx }) {
        container.innerHTML = settingsRow(doorRow);
        const bound = bindSettingRows(container, { rows: [doorRow],
            openDoor: (door, opener) => ctx.openSettings?.(door.control.to, { opener }) });
        return { unmount: () => bound.dispose() };
    } });
    await controls.open('test-door-main');
    await settle();
    const origin = controls.capture();
    const level = content.querySelector('.settings-page');
    assert.equal(level.dataset.settingsPage, 'test-door-main');
    await level.querySelector('.settings-page-body').fire('click', { target: level.querySelector('[data-setting-row="voice:dictation"]') });
    assert.deepEqual(shown.at(-1), ['chat', {}], 'a level door needs no private Back callback');
    origin.restore();
    assert.equal(content.querySelector('.settings-page'), level, 'the retained level is restored');
    assert.equal(origin.title, 'Settings › Door page');
    const signs = ['main:context', 'page:circles', 'tools', 'dashboard:logs'].map((to) => [to, doorSign(to).includes('data-out')]);
    assert.deepEqual(signs, [['main:context', true], ['page:circles', false], ['tools', false], ['dashboard:logs', false]]);
    assert.ok(resultsHtml('no such words', []).includes(OUT), 'Ask Ouroboros leads into Main');
});

test('Ask Ouroboros puts the words into Main as an unsent draft and replaces no draft that is there', async () => {
    const events = [];
    const input = { value: '', dispatchEvent: (event) => events.push(event.type), focus() {} };
    const doc = { querySelector: (selector) => (selector === '#page-chat #chat-input' ? input : null) };
    const pages = [];
    assert.equal(await askOuroboros('never email my clients', { showPage: async (name) => { pages.push(name); return true; }, doc }), true);
    assert.deepEqual([input.value, events, pages], ['never email my clients', ['input'], ['chat']]);
    input.value = 'half a thought';
    await askOuroboros('quiet', { showPage: async () => true, doc });
    assert.deepEqual([input.value, events], ['half a thought', ['input']], 'a draft already there stays, and nothing is written');
    assert.equal(await askOuroboros('x', { showPage: async () => false, doc }), false, 'a vetoed leave shows nothing');
});

test('Ask Ouroboros gives Main the caret once the closing window has uncovered it, and never under a place opened again', async () => {
    for (const free of [true, false]) {
        const log = [];
        const input = { value: 'half a thought', dispatchEvent() {}, focus: () => log.push('caret') };
        const doc = { querySelector: () => input };
        let answer;
        const done = askOuroboros('quiet', { doc, showPage: async () => true, uncovered: () => new Promise((resolve) => { answer = resolve; }) });
        await settle();
        assert.deepEqual([log, input.value], [[], 'half a thought'], 'while the window is on its way out Main is inert');
        answer(free);
        assert.equal(await done, true);
        assert.deepEqual(log, free ? ['caret'] : []);
    }
});

test('a choice of this device made beside the list is its row\'s answer at once, read after its own module stored it', async (t) => {
    const { env, content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    const kept = new Map();
    const before = globalThis.localStorage;
    globalThis.localStorage = { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => { kept.set(key, String(value)); } };
    t.after(() => { globalThis.localStorage = before; });
    env.window.ouroTheme = { choice: 'dark' };
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    await home.refresh();
    await settle();
    const answer = (to) => content.querySelector(`[data-settings-open="${to}"]`).querySelector('[data-settings-answer]').textContent;
    assert.deepEqual([answer('appearance'), answer('notifications')], ['Dark', 'Off on this device']);
    const inside = (attr, value = '') => { const control = new Stub('div'); control.setAttribute(attr, value); const hit = new Stub('button'); control.appendChild(hit); return hit; };
    // The theme's strip: theme.js stored the choice from the document's handler, and the window hears the press after it.
    env.window.ouroTheme.choice = 'light';
    env.window.dispatchEvent({ type: 'click', target: inside('data-theme-control') });
    assert.equal(answer('appearance'), 'Light');
    env.window.ouroTheme.choice = 'system';
    env.window.dispatchEvent({ type: 'keydown', target: inside('data-theme-control') });
    assert.equal(answer('appearance'), 'System', 'an arrow in the strip chooses too');
    // A notification switch: the notifier stored its prefs on the change.
    kept.set('ouroboros.notifications', JSON.stringify({ enabled: true, sound: false }));
    env.window.dispatchEvent({ type: 'change', target: inside('data-notify-pref', 'enabled') });
    assert.equal(answer('notifications'), 'On, silent');
    // A press anywhere else reads nothing again.
    env.window.ouroTheme.choice = 'dark';
    env.window.dispatchEvent({ type: 'click', target: inside('data-other') });
    assert.equal(answer('appearance'), 'System');
    home.dispose();
    env.window.dispatchEvent({ type: 'click', target: inside('data-theme-control') });
    assert.equal(answer('appearance'), 'System', 'a disposed home hears nothing');
});

test('the list marks the page that is open: the top level\'s own row, else the nearest level under it that has one', async (t) => {
    const { content } = world(t);
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    const chosen = () => content.querySelectorAll('[data-settings-open]').filter((row) => row.getAttribute('aria-current') === 'page')
        .map((row) => row.dataset.settingsOpen);
    home.mark(['agents', 'permissions']);
    assert.deepEqual(chosen(), ['agents'], 'Permissions\' Reviewers door opened Agents over it');
    home.mark(['agents/reviewer', 'agents', 'permissions']);
    assert.deepEqual(chosen(), ['agents'], 'an agent\'s page is Agents\'');
    home.mark(['skill/voice-form', 'voice']);
    assert.deepEqual(chosen(), ['extensions'], 'a skill\'s form, opened from Voice, is a page of Extensions');
    home.mark(['tools/slack', 'tools', 'extensions']);
    assert.deepEqual(chosen(), ['extensions'], 'and so is a server\'s page');
    home.mark(['test-rowless/one', 'voice']);
    assert.deepEqual(chosen(), ['voice'], 'a page with no row: the page under it keeps its own');
    home.mark('models');
    assert.deepEqual(chosen(), ['models']);
    home.mark([]);
    assert.deepEqual(chosen(), []);
});

test('the Accounts row counts the accounts beside every page: the home\'s passive roster until a page read them', async (t) => {
    const { env, content } = world(t);
    const roster = (n) => ({ profiles: Array.from({ length: n }, (_, i) => ({ profile: { harness_id: 'codex', profile_id: `p${i}`,
        display_name: `p${i}`, enabled: true }, status: { verification: 'passed' }, identity: {} })) });
    env.routes.set('/api/settings', async () => ({ ok: true, status: 200,
        json: async () => ({ ...ANSWERS['/api/settings'], _meta: { connections: [{ configured: true }, { configured: true }] } }) }));
    env.routes.set('/api/claudexor/status?view=quota', async () => ({ ok: true, status: 200,
        json: async () => ({ view: 'quota', profiles: roster(3), quota: [], reads: { catalog: 'not_read', accounts: 'ok', quota: 'ok' } }) }));
    const statusReads = [];
    const store = createClaudexorStatusStore({ fetchImpl: async (url) => { statusReads.push(url); return { ok: true, status: 200,
        json: async () => ({ daemon: { state: 'running' }, harnesses: [], profiles: roster(4), quota: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } }) }; } });
    t.after(() => store.dispose());
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    await home.refresh();
    await settle();
    const answer = () => content.querySelector('[data-settings-open="accounts"]').querySelector('[data-settings-answer]').textContent;
    const passive = () => env.calls.filter((call) => call === '/api/claudexor/status?view=quota').length;
    // Beside Models, before any page read the shared store: the roster the home read itself, never the store asked.
    assert.deepEqual([answer(), statusReads], ['3 accounts, 2 API keys', []]);
    // A page that shows the accounts read the store (Agents, a provider's page): its roster answers, and the home stops
    // reading its own.
    await store.refresh();
    await settle();
    assert.equal(answer(), '4 accounts, 2 API keys');
    const before = passive();
    await home.refresh();
    await settle();
    assert.deepEqual([answer(), passive()], ['4 accounts, 2 API keys', before]);
});

test('a roster the home asked before the store read the accounts never speaks after it, also once the store\'s next read fails', async (t) => {
    const { env, content } = world(t);
    const roster = (verification) => ({ profiles: [{ profile: { harness_id: 'codex', profile_id: 'p0', display_name: 'p0',
        enabled: true }, status: { verification, verification_source: 'vendor' }, identity: {} }] });
    let answerRoster = null;
    env.routes.set('/api/claudexor/status?view=quota', () => new Promise((resolve) => {
        answerRoster = () => resolve({ ok: true, status: 200, json: async () => ({ view: 'quota', profiles: roster('failed'),
            quota: [], reads: { catalog: 'not_read', accounts: 'ok', quota: 'ok' } }) });
    }));
    let full = { ok: true, status: 200, json: async () => ({ daemon: { state: 'running' }, harnesses: [], profiles: roster('passed'),
        quota: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } }) };
    const store = createClaudexorStatusStore({ fetchImpl: async () => full });
    t.after(() => store.dispose());
    const home = mountSettingsHome(content, { open() {}, store, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) } } });
    t.after(() => home.dispose());
    const shown = home.refresh();
    await settle();
    assert.equal(typeof answerRoster, 'function', 'the home\'s own roster read is out');
    await store.refresh();                     // a page read the accounts: signed in
    await settle();
    answerRoster();                            // the older roster lands late, still saying the login failed
    await shown;
    await settle();
    const needs = () => content.querySelector('[data-settings-card]').querySelectorAll('[data-needs]').map((row) => row.dataset.needs);
    assert.deepEqual(needs(), []);
    full = { ok: false, status: 503, json: async () => ({ error: 'engine unreachable' }) };
    await store.refresh();                     // the store's next read fails: its own memory, never the older roster
    await settle();
    assert.deepEqual(needs(), []);
});

test('a Settings door keeps one history entry from the list or a page, and a refused leave keeps its levels', async (t) => {
    const { createLayerStack } = await import('../modules/layers.js');
    const { createPageNavigation } = await import('../modules/page_navigation.js');
    const { registerSettingsPage } = await import('../modules/settings_pages.js');
    // The list's own doors, and from a page a door to a page of the Dashboard that only the Dashboard shows.
    for (const origin of ['list', 'one-column', 'two-pane']) for (const allowed of [true, false]) {
        const door = origin === 'list' ? 'page:circles' : 'dashboard:logs';
        await t.test(`${origin}/${door}/${allowed}`, async (sub) => {
            const { env, content, state } = world(sub);
            const calls = [];
            const layers = createLayerStack({ win: null, doc: null, history: {
                pushState: () => calls.push('push'), back: () => calls.push('back'),
            } });
            sub.after(() => layers.destroy());
            let leave, controls;
            registerSettingsPage('test-door-history', { title: 'Door', mount(_body, { ctx }) { leave = ctx.openSettings; } });
            const shown = name => {
                state.activePage = name;
                env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: name } }));
            };
            const nav = createPageNavigation({ layers, doc: env.document, page: () => state.activePage,
                canLeave: async key => key.startsWith('settings:') || allowed,
                capture: () => {
                    const saved = controls.capture();
                    return { key: `settings:${state.settingsPath}`, label: 'Settings', title: saved.title,
                        restore() { state.activePage = 'settings'; saved.restore(); shown('settings'); } };
                } });
            sub.after(() => nav.destroy());
            const showPage = (name, options = {}) => nav.go(options.key || name,
                () => { shown(name); options.enter?.(); }, options);
            controls = initSettings({ state, ws: env.ws, layers, showPage,
                openDashboardTab: name => showPage('dashboard', { key: `dashboard:${name}` }) });
            const home = content.querySelector('[data-settings-home]');
            home.getClientRects = () => origin === 'one-column' ? [] : [{}];
            await controls.open(origin === 'list' ? '' : 'test-door-history', { map: true });
            await settle();
            const hadLayer = origin === 'one-column';
            assert.deepEqual(calls, hadLayer ? ['push'] : []);
            const retained = content.querySelector('[data-settings-page="test-door-history"]');
            if (origin === 'list') await home.fire('click', { target: home.querySelector(`[data-settings-open="${door}"]`) });
            else await leave(door);
            await settle();
            assert.deepEqual(calls, hadLayer || allowed ? ['push'] : [], 'the handover never consumes and replaces an existing history entry');
            assert.equal(layers.size(), hadLayer || allowed ? 1 : 0);
            assert.equal(layers.top(), allowed ? 'page-return-1' : hadLayer ? 'settings-level-1' : null);
            assert.equal(state.activePage, allowed ? { 'page:circles': 'circles', 'dashboard:logs': 'dashboard' }[door] : 'settings');
            if (allowed) {
                assert.equal(layers.returnPage().back.label, 'Settings');
                layers.back('escape'); await settle();
                assert.equal(state.activePage, 'settings');
                assert.equal(state.settingsPath, origin === 'list' ? '' : 'test-door-history');
                assert.equal(layers.top(), hadLayer ? 'settings-level-1' : null);
            }
            if (retained) assert.equal(content.querySelector('[data-settings-page="test-door-history"]'), retained, 'the same level survives leave or refusal');
        });
    }
});

// The list's reads (settings.js shows it, settings_home.js reads): its sources are read when it comes on screen, one
// read of a source at a time, dropped when it leaves the screen, and again for the row of a page that is left.
const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };
const LIST = ['/api/mcp/status', '/api/extensions', '/api/places', '/api/update/status', '/api/storage', '/api/desktop/autostart',
    '/api/claudexor/status?view=quota'];
function listHome(t, content, ctx = {}, options = {}) {
    const store = createClaudexorStatusStore({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({}) }) });
    t.after(() => store.dispose());
    const home = mountSettingsHome(content, { open() {}, store, ...options, ctx: { readSettings, ws: { isConnected: () => true }, stateSnapshots: { latest: () => ({}) }, ...ctx } });
    t.after(() => home.dispose());
    return { home, answer: (to) => content.querySelector(`[data-settings-open="${to}"]`).querySelector('[data-settings-answer]').textContent };
}

test('the list reads when it comes on screen: never at a press beside it, again once Settings was left, as one column returns to it', async (t) => {
    const { env, content, state, showPage } = world(t);
    let pageCtx = null;
    registerSettingsPage('test-list-a', { title: 'A', mount(body, { ctx }) { pageCtx = ctx; } });
    registerSettingsPage('test-list-b', { title: 'B', mount() {} });
    const observers = [];
    const kept = { observer: globalThis.ResizeObserver };
    globalThis.ResizeObserver = class { constructor(fn) { this.fn = fn; observers.push(this); } observe() {} disconnect() {} };
    const proto = Object.getPrototypeOf(Stub.prototype);
    Object.assign(kept, { box: proto.getBoundingClientRect, prepend: proto.prepend });
    proto.getBoundingClientRect = () => ({ top: 0, bottom: 10, width: 0 });
    proto.prepend = function prepend(node) { this.insertBefore(node, this.children[0] || null); };
    t.after(() => { globalThis.ResizeObserver = kept.observer; Object.assign(proto, { getBoundingClientRect: kept.box, prepend: kept.prepend }); });
    const controls = initSettings({ state, ws: env.ws, showPage, openDashboardTab() {}, setBeforePageLeave() {} });
    t.after(() => {
        const previousWindow = globalThis.window;
        const previousDocument = globalThis.document;
        globalThis.window = env.window;
        globalThis.document = env.document;
        env.window.dispatchEvent({ type: 'pagehide', persisted: false });
        globalThis.window = previousWindow;
        globalThis.document = previousDocument;
    });
    // The sheets: two panes show the list beside the page; one column shows the list alone, or a page alone.
    const wide = { on: true };
    const shell = content.querySelector('.settings-shell');
    controls.page.getBoundingClientRect = () => ({ top: 0, bottom: 10, width: wide.on ? 1000 : 300 });
    content.querySelector('[data-settings-home]').getClientRects = () => (wide.on || shell.dataset.settingsView === 'home' ? [{ width: 1, height: 1 }] : []);
    const reads = () => env.calls.filter((call) => LIST.includes(call)).length;
    const resized = async () => { observers.forEach((observer) => observer.fn([{ target: shell }])); await settle(); };
    await controls.open('test-list-a');
    await settle();
    assert.equal(reads(), LIST.length, 'Settings shown: each of the list\'s sources read once');
    pageCtx.openSettings('test-list-b');
    await settle();
    assert.equal(reads(), LIST.length, 'a page pressed beside the list reads none of them');
    // The socket's first open changes nothing (it waits for the app's first state read); a reconnect may follow a restart.
    env.ws.emit('open', { previouslyConnected: false });
    await settle();
    assert.equal(reads(), LIST.length, 'the socket\'s first open reads nothing again');
    env.ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(reads(), 2 * LIST.length, 'a reconnect reads again');
    // Leaving Settings takes the list off screen; shown again, it reads again.
    state.activePage = 'chat';
    env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    await controls.open('test-list-b');
    await settle();
    assert.equal(reads(), 3 * LIST.length, 'Settings shown again: read again');
    // One column: the page hides the list, which reads when the column returns to it.
    wide.on = false;
    await resized();
    assert.equal(reads(), 3 * LIST.length, 'a width that takes the list away reads nothing');
    await controls.open('');
    await settle();
    assert.equal(reads(), 4 * LIST.length, 'one column back on the list: read');
    // A width that brings the list beside an open page reads it as it comes.
    await controls.open('test-list-a');
    await settle();
    assert.equal(reads(), 4 * LIST.length, 'one column, a page over the list: nothing');
    wide.on = true;
    await resized();
    assert.equal(reads(), 5 * LIST.length, 'the list beside the page again: read');
});

test('the Settings shell drops held list reads off screen, keeps a press beside it, and renews only its live sources', async (t) => {
    const { env, content, state, showPage } = world(t);
    const held = new Map();
    const hold = (url) => {
        const request = { signal: null, ...deferred() };
        const previous = held.get(url) || [];
        held.set(url, [...previous, request]);
        return request;
    };
    for (const url of ['/api/extensions', '/api/update/status', '/api/desktop/autostart']) {
        env.routes.set(url, async (_url, init = {}) => {
            const request = hold(url);
            request.signal = init.signal;
            return request.promise;
        });
    }
    const controls = initSettings({ state, ws: env.ws, showPage, openDashboardTab() {}, setBeforePageLeave() {} });
    const proto = Object.getPrototypeOf(Stub.prototype);
    const beforeRects = Stub.prototype.getClientRects;
    Stub.prototype.getClientRects = () => [];
    t.after(() => { Stub.prototype.getClientRects = beforeRects; });
    const beforeRect = proto.getBoundingClientRect;
    proto.getBoundingClientRect = () => ({ top: 0, bottom: 10, width: 300 });
    t.after(() => { proto.getBoundingClientRect = beforeRect; });
    controls.page.getBoundingClientRect = () => ({ top: 0, bottom: 10, width: 1000 });
    const homeRoot = content.querySelector('[data-settings-home]');
    homeRoot.getClientRects = () => [{ width: 1, height: 1 }];
    homeRoot.getBoundingClientRect = () => ({ top: 0, bottom: 10, width: 300 });
    await controls.open('models');
    await settle();
    for (const url of ['/api/extensions', '/api/update/status', '/api/desktop/autostart']) {
        assert.equal(held.get(url)?.length, 1, `${url} was held by the shell's list read`);
        assert.equal(held.get(url)[0].signal?.aborted, false, `${url} is live while the list is shown`);
    }

    // A Settings page beside the list is a press inside the same screen: it must leave the held sources alone.
    await controls.open('agents');
    await settle();
    for (const [url, requests] of held) assert.equal(requests[0].signal.aborted, false, `${url} stays live beside a page`);

    // The shell's own page path hides the list, and therefore aborts every source it started for that screen.
    state.activePage = 'chat';
    env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    await settle();
    for (const [url, requests] of held) assert.equal(requests[0].signal.aborted, true, `${url} is aborted when Settings is left`);
    for (const requests of held.values()) requests[0].resolve(reply({}));
    await settle();

    // Back on the list, each live source has one subscription and each subscription is quiet after the list leaves.
    const counts = new Map();
    const live = (url, body) => {
        env.routes.set(url, async () => { counts.set(url, (counts.get(url) || 0) + 1); return reply(body); });
    };
    live('/api/extensions', ANSWERS['/api/extensions']);
    live('/api/places', ANSWERS['/api/places']);
    live('/api/update/status', ANSWERS['/api/update/status']);
    env.routes.set('/api/ui/contributions', async () => reply({}));
    state.activePage = 'settings';
    env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'settings' } }));
    await settle();
    const detach = getContributions().attach({ ws: env.ws, target: env.window });
    t.after(detach);
    await settle();
    const count = (url) => counts.get(url) || 0;
    const renews = [['/api/extensions', () => env.ws.emit('extension_lifecycle')],
        ['/api/places', () => env.window.dispatchEvent(new CustomEvent('ouro:places-changed'))],
        ['/api/update/status', () => env.ws.emit('update_status_ready')]];
    for (const [url, signal] of renews) {
        const before = count(url);
        signal();
        await settle();
        assert.ok(count(url) > before, `${url} renews while the list is on screen`);
    }
    state.activePage = 'chat';
    env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    await settle();
    await settle(); // finish the source refreshes requested just before the list left the screen
    const quiet = new Map([...counts].map(([url, value]) => [url, value]));
    env.ws.emit('extension_lifecycle');
    env.window.dispatchEvent(new CustomEvent('ouro:places-changed'));
    env.ws.emit('update_status_ready');
    await settle();
    assert.deepEqual([...counts], [...quiet], 'live-source subscriptions are quiet when the list is hidden');
    env.window.dispatchEvent({ type: 'pagehide', persisted: false });
});

test('the Updates row takes the update status the version row or the Updates page read, with no read of its own; an older answer, a failed read and a channel left say nothing', async (t) => {
    const { env, content } = world(t);
    const gates = [];
    env.routes.set('/api/update/status', () => { const gate = deferred(); gates.push(gate); return gate.promise; });
    const shared = [];
    env.window.addEventListener('ouro:update-status-read', ({ detail }) => shared.push(`${detail.source}:${detail.status.update_channel}`));
    const { home, answer } = listHome(t, content);
    const qa = (facts = {}) => ({ managed: true, update_channel: 'qa', current_version: '7.13.3', available: false, check_ok: null, warnings: [], ...facts });
    const found = qa({ available: true, safe_to_apply: true, latest_version: '7.14.0', checked_at: '2026-12-06T12:50:00Z', check_ok: true });
    void home.refresh(['update']);             // the home's own read, asked now and answered last
    await settle();
    const own = gates.shift();
    shareStatusRead(found, updateReadTicket(), 'row');        // the version row's read, asked after it
    await settle();
    const seen = { taken: answer('updates') };
    own.resolve(reply(qa({ warnings: ['official_status_requires_check'] })));
    await settle();
    seen.olderOwn = answer('updates');
    shareStatusRead(qa({ warnings: ['status_error:fatal: index.lock'] }), updateReadTicket(), 'page');
    await settle();
    seen.failedShared = answer('updates');
    void home.refresh(['update']);
    await settle();
    gates.shift().resolve(reply(found));
    await settle();
    seen.shared = shared.slice();
    // A new channel saved: nothing the left one said stands, and an answer of it asked before the save is not taken.
    const late = updateReadTicket();
    env.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings-row', page: 'updates', row: 'OUROBOROS_UPDATE_CHANNEL' } }));
    await settle();
    seen.saved = answer('updates');
    shareStatusRead(found, late, 'row');
    await settle();
    seen.leftAnswer = answer('updates');
    assert.deepEqual(seen, { taken: '7.13.3 → 7.14.0', olderOwn: '7.13.3 → 7.14.0', failedShared: '7.13.3 → 7.14.0',
        shared: ['row:qa', 'home:qa'], saved: 'Update status is unknown', leftAnswer: 'Update status is unknown' });
    assert.equal(env.calls.filter((call) => call === '/api/update/status').length, 2, 'only the home\'s own reads went out');
});

test('the Settings Updates row drops its previous offer when its own GET cannot verify the checkout', async (t) => {
    const { env, content } = world(t);
    const { home, answer } = listHome(t, content);
    await home.refresh([]); // Settings shows the list; a hidden list keeps shared facts without painting them.
    const offer = { managed: true, update_channel: 'development', current_version: '7.13.3', current_sha: 'a'.repeat(40),
        latest_version: '7.14.0', checked_at: '2026-12-06T12:50:00Z', available: true, safe_to_apply: true, check_ok: true };
    const refused = { ...offer, current_sha: '', latest_version: '', checked_at: '', available: false, safe_to_apply: false,
        check_ok: false, warnings: ['git_checkout_unverified:proof unavailable'] };
    shareStatusRead(offer, updateReadTicket(), 'row');
    await settle();
    assert.equal(answer('updates'), '7.13.3 → 7.14.0');
    const old = updateReadTicket();
    let shared;
    env.window.addEventListener('ouro:update-status-read', ({ detail }) => { if (detail.source === 'home') shared = detail.status; });
    env.routes.set('/api/update/status', async () => reply(refused));
    await home.refresh(['update']);
    await settle();
    assert.equal(answer('updates'), 'Updates are waiting for Git');
    assert.equal(shared?.available, false);
    shareStatusRead(offer, old, 'row');
    assert.equal(answer('updates'), 'Updates are waiting for Git');
    shareStatusRead(offer, updateReadTicket(), 'page');
    await settle();
    assert.equal(answer('updates'), '7.13.3 → 7.14.0');
});

test('the Updates row orders its own answers like the other readers\': a status the server could not read (HTTP 200) leaves the check it knew and says the attempt it read, and an answer still reading an earlier stage takes back no restart', async (t) => {
    const { env, content } = world(t);
    const gates = [];
    env.routes.set('/api/update/status', () => { const gate = deferred(); gates.push(gate); return gate.promise; });
    const { home, answer } = listHome(t, content);
    const qa = (facts = {}) => ({ managed: true, update_channel: 'qa', current_version: '7.13.3', latest_version: '', available: false, safe_to_apply: false,
        check_ok: null, warnings: [], update_tx: { active: false }, update_progress: {}, ...facts });
    const found = qa({ available: true, safe_to_apply: true, latest_version: '7.14.0', checked_at: '2026-12-06T12:50:00Z' });
    const unread = (facts = {}) => qa({ warnings: ['status_error:fatal: Unable to create index.lock'], ...facts });
    const resolution = (tx) => ({ ...found, update_tx: { active: true, attempt_id: 'tx-7', task_id: 'resolve-1', restart_required: false, ...tx },
        update_progress: { operation_id: 'op-7', active: false, result: 'assisted_started', stage: 'applying', outcome: '', tx_attempt_id: 'tx-7',
            started_at: '2026-12-06T12:11:00Z', stage_started_at: '2026-12-06T12:11:30Z', current_generation: true } });
    const read = async (body) => { void home.refresh(['update']); await settle(); gates.shift().resolve(reply(body)); await settle(); return answer('updates'); };
    const seen = { found: await read(found), unread: await read(unread()) };
    seen.passed = await read(resolution({ phase: 'pending_boot_smoke', pre_restart_smoke: 'passed' }));
    seen.earlierStage = await read(resolution({ phase: 'committing_assisted' }));
    seen.unreadAttempt = await read(unread({ update_progress: { operation_id: 'op-8', active: true, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-8',
        started_at: '2026-12-06T12:31:00Z', stage_started_at: '2026-12-06T12:31:30Z' } }));
    assert.deepEqual(seen, { found: '7.13.3 → 7.14.0', unread: '7.13.3 → 7.14.0', passed: 'An update is waiting for a restart to finish',
        earlierStage: 'An update is waiting for a restart to finish', unreadAttempt: 'Applying the update…' });
});

test('one read of a source at a time: asked again in flight it starts no second request and runs once more after; off screen it is dropped', async (t) => {
    const { env, content } = world(t);
    const signals = [];
    const gates = [deferred(), deferred(), deferred()];
    env.routes.set('/api/places', async (_url, init = {}) => { signals.push(init.signal); return gates[signals.length - 1].promise; });
    const { home, answer } = listHome(t, content);
    const first = home.refresh(['places']);
    void home.refresh(['places']);
    void home.refresh(['places']);
    await settle();
    assert.equal(signals.length, 1, 'asked twice more while it runs: no second request');
    gates[0].resolve(reply({ places: [{}] }));
    await settle();
    assert.deepEqual([signals.length, answer('page:circles')], [2, '1 place'], 'its answer is painted, then one more read for the asks it heard');
    gates[1].resolve(reply({ places: [{}, {}] }));
    await first;
    assert.deepEqual([signals.length, answer('page:circles')], [2, '2 places']);
    // Off screen: the read in flight is aborted, freeing its connection, and its late answer paints nothing.
    void home.refresh(['places']);
    await settle();
    home.hide();
    assert.equal(signals[2].aborted, true);
    gates[2].resolve(reply({ places: [] }));
    await settle();
    assert.equal(answer('page:circles'), '2 places');
});

test('answers that land together paint the list once, at the next frame; refresh paints what its reads left as it settles; put away, nothing', async (t) => {
    const { env, content } = world(t);
    const frames = [];
    globalThis.requestAnimationFrame = (fn) => frames.push(fn);  // the world's frame runs at once, this one waits (the world restores it)
    const gates = Object.fromEntries(['/api/places', '/api/storage', '/api/desktop/autostart'].map((url) => [url, deferred()]));
    for (const [url, gate] of Object.entries(gates)) env.routes.set(url, () => gate.promise);
    let paints = 0;  // the card reads the page's newest state body once at each paint
    // No page-module runtime: its first facts, told once per process, would be a paint of their own (they paint at once).
    const { home, answer } = listHome(t, content, { stateSnapshots: { latest: () => { paints += 1; return {}; } } }, { modules: {} });
    const shown = home.refresh(['places', 'storage', 'autostart']);
    const before = paints;
    gates['/api/places'].resolve(reply({ places: [{}, {}] }));
    await settle();
    // The shared MCP status lands between them (mcp_settings.js publishes it to both sections).
    env.window.dispatchEvent(new CustomEvent('ouro:mcp-status-updated', { detail: { enabled: true, servers: [{ id: 'docs', enabled: true, tool_count: 3 }] } }));
    gates['/api/storage'].resolve(reply({ count: null }));
    await settle();
    assert.deepEqual([paints - before, frames.length, answer('page:circles')], [0, 1, ''], 'two answers and the tool status wait for one frame');
    frames.shift()();
    assert.deepEqual([paints - before, answer('page:circles')], [1, '2 places'], 'the frame paints them, once');
    assert.match(answer('extensions'), /1 of 1 MCP server on/, 'the frame says the newest tool status');
    gates['/api/desktop/autostart'].resolve(reply({ state: 'off' }));
    await shown;
    assert.equal(paints - before, 2, 'the last answer is painted as refresh settles, not a frame later');
    frames.splice(0).forEach((run) => run());
    assert.equal(paints - before, 2, 'and its frame paints nothing again');
    // Put away while an answer waits for its frame: the frame paints nothing.
    const late = deferred();
    env.routes.set('/api/places', () => reply({ places: [{}] }));
    env.routes.set('/api/storage', () => late.promise);
    void home.refresh(['places', 'storage']);
    await settle();
    const away = paints;
    assert.equal(frames.length, 1, 'the answer asks for a frame');
    home.hide();
    frames.splice(0).forEach((run) => run());
    await settle();
    assert.deepEqual([paints, answer('page:circles')], [away, '2 places'], 'put away, the list paints nothing it was asked for before');
});

test('the passive roster read ends at the status reads\' lifetime: one that never answers frees the read asked after it; off screen it is dropped', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // before the world, so the timers it keeps are these
    const { env, content } = world(t);
    const roster = { view: 'quota', quota: [], reads: { catalog: 'not_read', accounts: 'ok', quota: 'ok' },
        profiles: { profiles: ['p0', 'p1'].map((id) => ({ profile: { harness_id: 'codex', profile_id: id, display_name: id,
            enabled: true }, status: { verification: 'passed' }, identity: {} })) } };
    const signals = [];
    // The first request and the last never answer, abort or not: an engine that stalls, not a host that is offline.
    env.routes.set('/api/claudexor/status?view=quota', async (_url, init = {}) => {
        signals.push(init.signal);
        return signals.length === 2 ? reply(roster) : new Promise(() => {});
    });
    const { home, answer } = listHome(t, content);
    const first = home.refresh(['roster']);
    void home.refresh(['roster']);                    // asked again while it runs: it waits for the first
    await settle();
    t.mock.timers.tick(STATUS_READ_LIFETIME_MS - 1);
    await settle();
    assert.equal(signals.length, 1, 'within its lifetime the read is out and the next one waits');
    t.mock.timers.tick(1);
    await first;
    assert.deepEqual([signals.length, signals[0].aborted, answer('accounts')], [2, true, '2 accounts'],
        'at its lifetime its transport ends and the read asked meanwhile goes out');
    // Off screen the read in flight is dropped as before, freeing its connection, and paints nothing.
    void home.refresh(['roster']);
    await settle();
    home.hide();
    assert.equal(signals[2].aborted, true);
    await settle();
    assert.equal(answer('accounts'), '2 accounts');
});

test('the MCP servers status writer updates the Extensions row beside another page without reading; off screen it paints and reads nothing', async (t) => {
    const { env, content } = world(t);
    const status = (enabled) => ({ sdk_available: true, enabled: true, servers: [{ id: 'docs', enabled, tool_count: 3,
        ...(enabled ? { sign_in: { state: 'sign_in_required' } } : {}) }] });
    env.routes.set('/api/mcp/status', () => reply(status(false)));
    const { home, answer } = listHome(t, content);
    await home.refresh();
    home.mark('rules');
    // The Extensions row says both kinds it holds: the listing's one skill, then the servers.
    assert.equal(answer('extensions'), '1 skill · 0 of 1 MCP server on');
    const pending = deferred();
    env.routes.set('/api/mcp/status', () => pending.promise);
    const tools = await settingsPageFor('tools').mount(new Stub(), { path: 'tools', ctx: { readSettings } });
    t.after(() => tools.unmount());
    await settle();
    const before = [...env.calls];
    pending.resolve(reply(status(true)));  // the page's completed status is stored by refreshStatus
    await settle();
    assert.equal(answer('extensions'), '1 skill · 1 of 1 MCP server on · 1 needs sign-in');
    assert.ok(content.querySelector('[data-needs="mcp-server"]'));
    assert.deepEqual(env.calls, before, 'adopting the completed status starts no request');
    const late = deferred();
    env.routes.set('/api/mcp/status', () => late.promise);
    env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools' } }));
    await settle();
    home.hide();
    const hiddenReads = [...env.calls];
    const hiddenText = content.textContent;
    late.resolve({ ok: false, status: 503, json: async () => ({}) });
    await settle();
    assert.equal(content.textContent, hiddenText, 'a completed status paints nothing off screen');
    assert.deepEqual(env.calls, hiddenReads, 'a completed status reads nothing off screen');
    const recovery = deferred();
    env.routes.set('/api/mcp/status', () => recovery.promise);
    const reopened = home.refresh(['tools']);
    assert.equal(answer('extensions'), '1 skill · MCP status unavailable', 'use the shared completed failure before the new read settles');
    assert.equal(content.querySelector('[data-needs="mcp-server"]'), null, 'no flash of the old sign-in need');
    recovery.resolve(reply(status(false)));
    await reopened;
    assert.equal(answer('extensions'), '1 skill · 0 of 1 MCP server on', 'the status updates when the new read answers');
});

test('an answer is painted though another source was read meanwhile: a slow source, and the state snapshot by its sequencer', async (t) => {
    const { env, content } = world(t);
    const places = deferred();
    const state = deferred();
    env.routes.set('/api/places', async () => places.promise);
    env.routes.set('/api/state', async () => state.promise);
    const snapshots = createStateSnapshotSequencer(() => {});
    snapshots.apply(snapshots.begin(), { evolution_enabled: false });
    const { home, answer } = listHome(t, content, { stateSnapshots: snapshots });
    const held = home.refresh(['places', 'state']);
    await home.refresh(['settings']);
    assert.deepEqual([answer('page:circles'), answer('evolution'), answer('models')], ['', 'Off', 'glm-5.3']);
    places.resolve(reply({ places: [{}, {}] }));
    state.resolve(reply({ evolution_enabled: true }));
    await held;
    await settle();
    assert.deepEqual([answer('page:circles'), answer('evolution')], ['2 places', 'On']);
});

test('the row of a page that is left reads its sources again, a setting\'s row and one that is not; a save reads its page\'s row', async (t) => {
    const { env, content } = world(t);
    const now = { model: 'openrouter::z-ai/glm-5.3', places: [], servers: [] };
    env.routes.set('/api/settings', async () => reply({ ...ANSWERS['/api/settings'], OUROBOROS_MODEL: now.model }));
    env.routes.set('/api/places', async () => reply({ places: now.places }));
    env.routes.set('/api/mcp/status', async () => reply({ enabled: true, servers: now.servers }));
    const { home, answer } = listHome(t, content);
    await home.refresh();
    const go = async (type, detail) => { env.window.dispatchEvent(new CustomEvent(type, { detail })); await settle(); };
    const count = (url) => env.calls.filter((call) => call === url).length;
    await go('ouro:settings-page-shown', { path: 'models' });
    const before = Object.fromEntries([...LIST, '/api/settings'].map((url) => [url, count(url)]));
    const since = () => Object.entries(before).filter(([url, n]) => count(url) > n).map(([url, n]) => `${url} ${count(url) - n}`);
    now.model = 'openrouter::openai/gpt-5';
    await go('ouro:settings-page-shown', { path: 'models/role/main' });
    assert.deepEqual([answer('models'), since()], ['glm-5.3', []], 'a page of the same row: nothing is left, nothing read');
    await go('ouro:settings-page-shown', { path: 'agents' });
    assert.deepEqual([answer('models'), since()], ['gpt-5', ['/api/settings 1']], 'Models left: its one source, nothing else of the list');
    const beforeAgents = count('/api/settings');
    await go('ouro:settings-page-shown', { path: 'rules' });
    assert.equal(count('/api/settings'), beforeAgents + 1, 'Agents left: its settings source is read once');
    // A server switched on the MCP servers page is one entry of MCP_SERVERS written; its event names the row, not the page.
    // The document alone is read again: the page asks for the servers' status itself, and the list hears its answer.
    env.routes.set('/api/settings', async (_url, init = {}) => (init.method === 'POST'
        ? reply({ status: 'saved', changes: { MCP_SERVERS: { withheld: 'structure', token: 'servers@2' } } })
        : reply({ ...ANSWERS['/api/settings'], MCP_SERVERS: [{ id: 'docs', enabled: false }], _meta: { tokens: { MCP_SERVERS: 'servers@1' } } })));
    now.servers = [{ id: 'docs', enabled: true, tool_count: 2 }];
    const statusReads = count('/api/mcp/status');
    assert.equal((await writeEntry('MCP_SERVERS', 'docs', (before) => ({ ...before, enabled: true }))).state, 'saved');
    await settle();
    assert.equal(count('/api/mcp/status'), statusReads, 'the status is not the list\'s to read');
    await home.refresh(['tools']);
    assert.equal(answer('extensions'), '1 skill · 1 of 1 MCP server on');
    // A width change covers the list and brings it back beside the same page, without announcing a new path.
    home.hide();
    await home.refresh();
    const afterWidth = count('/api/settings');
    await go('ouro:settings-page-shown', { path: 'models' });
    assert.equal(count('/api/settings'), afterWidth + 1, 'the first press after resizing still leaves Rules');
    await go('ouro:settings-page-shown', { path: 'models/role/main' });
    assert.equal(count('/api/settings'), afterWidth + 1, 'a level of the same page still reads nothing');
});

test('the Updates row\'s own read that fails (503) erases nothing and outranks nothing: the reading it held stays, an earlier-asked whole read arriving after it is taken, and with nothing held the row says Not checked', async (t) => {
    const { env, content } = world(t);
    const gates = [];
    env.routes.set('/api/update/status', () => { const gate = deferred(); gates.push(gate); return gate.promise; });
    const { home, answer } = listHome(t, content);
    const qa = (facts = {}) => ({ managed: true, update_channel: 'qa', current_version: '7.13.3', available: false, check_ok: null, warnings: [], ...facts });
    const found = qa({ available: true, safe_to_apply: true, latest_version: '7.14.0', checked_at: '2026-12-06T12:50:00Z', check_ok: true });
    void home.refresh(['update']);
    await settle();
    gates.shift().resolve(reply({ error: 'starting' }, 503));
    await settle();
    const seen = { firstFailed: answer('updates') };
    void home.refresh(['update']);
    await settle();
    gates.shift().resolve(reply(found));
    await settle();
    seen.read = answer('updates');
    const page = updateReadTicket();                  // the Updates page's read, asked before the home's next one
    void home.refresh(['update']);
    await settle();
    gates.shift().resolve(reply({ error: 'starting' }, 503));
    await settle();
    seen.ownFailed = answer('updates');
    shareStatusRead(qa({ available: true, safe_to_apply: true, latest_version: '7.14.1', checked_at: '2026-12-06T12:55:00Z', check_ok: true }), page, 'page');
    await settle();
    seen.lateWhole = answer('updates');
    assert.deepEqual(seen, { firstFailed: 'Not checked', read: '7.13.3 → 7.14.0', ownFailed: '7.13.3 → 7.14.0', lateWhole: '7.13.3 → 7.14.1' });
    assert.equal(env.calls.filter((call) => call === '/api/update/status').length, 3);
});

test('the row of a page Settings shows says what that page says, as its Dashboard row then does from the same answer, and the home\'s own answer otherwise', async (t) => {
    // The home first, then the Dashboard, then the page (app.js's order). Costs says its meter's words for its row
    // (dashboard.js setTabAnswer); the home's own answer for it is the header's budget, which this state cannot say.
    const { env, content, state } = world(t);
    Object.assign(state, { activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: '' });
    const { home, answer } = listHome(t, content);
    await home.refresh();
    await settle();
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-costs');
    const body = new Stub('div'); body.className = 'dashboard-body';
    panel.appendChild(body);
    const unmount = mountLivePage('costs', { state, body });
    hostLivePage('costs', new Stub('section'));
    t.after(() => {  // with the globals they were mounted with, which the fixture has given back by then
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { unmount(); dashboard.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    const rail = () => dashboard.page.querySelector('[data-dashboard-tab="costs"]').querySelector('[data-dashboard-answer]').textContent;
    // What Settings says when its top level changes: the seam first (settings.js paint), then the page announced.
    const level = (path) => {
        state.settingsPath = path;
        settingsShows(path, 'opened');
        env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
    };
    const own = answer('costs');
    assert.equal(own, 'Unavailable', 'the home\'s own answer: no spend is known to this state');
    dashboard.setTabAnswer('costs', { text: '$4 of $10' });
    assert.deepEqual([answer('costs'), rail()], [own, own], 'said, and on screen under neither list: each row keeps the home\'s answer');
    level('costs');
    assert.deepEqual([answer('costs'), rail()], ['$4 of $10', '$4 of $10'], 'Settings shows the page: its row says the page\'s words, and so does the Dashboard\'s');
    dashboard.setTabAnswer('costs', { text: '$5 of $10' });
    assert.equal(answer('costs'), '$5 of $10', 'said again as the page says something new');
    level('models');
    assert.deepEqual([answer('costs'), rail()], [own, own], 'the page has left: the home\'s own answer again');
});

test('a row\'s answer is rewritten in place: a selection over the part that did not change keeps its node, its words and its direction', async (t) => {
    // Costs open beside the list says its meter for its row; the reader selects the unchanged budget, backwards, and the
    // spend moves (the page's next read). The Dashboard's row is written the same way (dashboard.js paintAnswers).
    const { env, content, state } = world(t);
    Object.assign(state, { activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: 'costs' });
    const { home } = listHome(t, content);
    await home.refresh();
    await settle();
    const dashboard = initDashboard({ state });
    const body = new Stub('div'); body.className = 'dashboard-body';
    dashboard.page.querySelector('#dashboard-panel-costs').appendChild(body);
    const unmount = mountLivePage('costs', { state, body });
    hostLivePage('costs', new Stub('section'));
    t.after(() => {  // with the globals they were mounted with, which the fixture has given back by then
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { unmount(); dashboard.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    settingsShows('costs', 'opened');
    dashboard.setTabAnswer('costs', { text: '$4 of $10' });
    const words = content.querySelector('[data-settings-open="costs"]').querySelector('[data-settings-answer]');
    assert.equal(words.textContent, '$4 of $10');
    const leaf = env.document.createTextNode(words.textContent);
    words.textContent = ''; words.appendChild(leaf);  // the stub keeps ordinary words inline; make these one DOM Text, as a browser has them
    const selection = { rangeCount: 1, anchorNode: leaf, focusNode: leaf, anchorOffset: 9, focusOffset: 3,
        getRangeAt: () => ({ startContainer: leaf }),
        setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) { Object.assign(selection, { anchorNode, anchorOffset, focusNode, focusOffset }); } };
    const kept = env.document.getSelection;
    env.document.getSelection = () => selection;
    t.after(() => { env.document.getSelection = kept; });
    const selected = () => [leaf.data.slice(Math.min(selection.anchorOffset, selection.focusOffset), Math.max(selection.anchorOffset, selection.focusOffset)),
        selection.anchorOffset > selection.focusOffset, selection.anchorNode === leaf && selection.focusNode === leaf];
    assert.deepEqual(selected(), ['of $10', true, true], 'the budget, selected backwards');
    dashboard.setTabAnswer('costs', { text: '$15 of $10' });
    assert.deepEqual([words.textContent, words.firstChild === leaf, words.childNodes.length], ['$15 of $10', true, 1], 'the new answer, in the node the reader holds');
    assert.deepEqual(selected(), ['of $10', true, true], 'the same words, the same node, the same direction');
});

// Another dictionary, told to what listens for one. English comes back after the test.
function dictionary(t, env) {
    const quietly = (payload) => {
        const kept = globalThis.document;
        globalThis.document = undefined;  // the stub tests the event's consumers, not the overlay's own walk of a browser's document
        try { applyPayload(payload); } finally { globalThis.document = kept; }
    };
    setMissTransport(() => Promise.resolve(null));
    t.after(() => quietly({ language: 'en', english: true }));
    return (payload) => { quietly(payload); env.window.dispatchEvent(new CustomEvent('ouro:language-changed')); };
}

test('another dictionary says the open page\'s answer again on its Settings row, the words its page says, with no read made for it; a home put away hears it no longer', async (t) => {
    // The home read an older count; Storage, open beside the list, read a newer one, which is what its row says. A
    // dictionary revision is neither a visit nor a new answer: the row is said again from the answer the home holds.
    const { env, content, state } = world(t);
    Object.assign(state, { activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: 'storage' });
    const counted = (bytes) => reply({ count: { bytes, finished_at: '2026-12-05T12:00:00Z', places: [] } });
    env.routes.set('/api/storage', counted(20));
    const { home, answer } = listHome(t, content);
    await home.refresh();
    await settle();
    const dashboard = initDashboard({ state });
    env.routes.set('/api/storage', counted(23));
    const storage = initStorage({ state, mount: dashboard.page.querySelector('#dashboard-panel-storage'), onTabAnswer: (reading) => dashboard.setTabAnswer('storage', reading) });
    const level = new Stub('section');
    hostLivePage('storage', level);
    const language = dictionary(t, env);
    t.after(() => {  // with the globals they were mounted with, which the fixture has given back by then
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { storage.destroy(); dashboard.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    settingsShows('storage', 'opened');
    await settle();
    const total = level.querySelector('.storage-total');
    const reads = () => env.calls.filter((call) => call === '/api/storage').length;
    assert.deepEqual([answer('storage'), total.textContent], ['23 bytes', '23 bytes'], 'open under Settings: the row says the page\'s count');
    const before = reads();
    const ru = { language: 'ru', english: false, entries: { '{count} bytes': { text: '{count} байта' } } };
    language(ru);
    assert.deepEqual([answer('storage'), total.textContent, reads() - before], ['23 байта', '23 байта', 0], 'the row and the page say the same words, and nothing was read');
    language({ ...ru, entries: { '{count} bytes': { text: 'байт: {count}' } } });
    assert.deepEqual([answer('storage'), total.textContent, reads() - before], ['байт: 23', 'байт: 23', 0], 'and again at the next revision');
    // Put away, the home hears no dictionary.
    home.dispose();
    language({ language: 'en', english: true });
    assert.deepEqual([answer('storage'), total.textContent], ['байт: 23', '23 bytes'], 'a disposed home paints nothing');
});

// A server that stopped, its one button on the card (mcp_mend.js): the same row from the press to the answer.
const DOWN = 'ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception) [ConnectError: All connection attempts failed]';
const slackRow = (row) => ({ id: 'slack', name: 'Slack', enabled: true, tool_count: 11, ...row });
const slackStopped = slackRow({ last_error: DOWN, latest_attempt: { ok: false, at: '2026-12-20T12:00:00Z', error: DOWN }, latest_call: { ok: false, code: 'MCP_TIMEOUT' } });
const slackListed = slackRow({ tool_count: 12, latest_attempt: { ok: true, at: '2026-12-20T13:00:00Z', error: '' } });
async function stoppedCard(t, options = {}) {
    orderedText(t);
    const { env, content } = world(t), sent = [], gates = [], shown = { servers: [slackStopped], list: 'list@1' };
    env.routes.set('/api/mcp/status', async () => reply({ enabled: true, servers: shown.servers, server_list_token: shown.list }));
    env.routes.set('/api/mcp/refresh', (_url, init) => { sent.push(JSON.parse(init.body)); const gate = deferred(); gates.push(gate); return gate.promise; });
    const { home, answer } = listHome(t, content, {}, options);
    await home.refresh();
    await settle();
    const card = content.querySelector('[data-settings-card]'), need = () => card.querySelector('[data-need-id="slack"]');
    const button = () => need().querySelector('[data-need-action]');
    return { env, home, card, answer, sent, shown, need, button, count: () => card.querySelector('[data-being-count]'),
        says: () => [need().querySelector('.ui-row-title').textContent, need().querySelector('.ui-row-meta')?.textContent, button()?.textContent],
        press: async () => { await card.fire('click', { target: button() }); await settle(); },
        reply: async (body, status = 200) => { gates.at(-1).resolve({ ok: status < 400, status, json: async () => body }); await settle(); } };
}

test('the list and the card name a stopped server as its row on the sheet of Extensions does: by its service where it is the only one there', async (t) => {
    const raw = 'Slack · demo workspace · Anton (user account)', c = await stoppedCard(t);
    c.shown.servers = [{ ...slackStopped, name: raw }];
    c.env.routes.set('/api/settings', async () => reply({ MCP_SERVERS: [{ id: 'slack', name: raw, enabled: true, destination: 'vendor:Slack' }], _meta: { tokens: { MCP_SERVERS: 'list@1' } } }));
    await c.home.refresh();
    await settle();
    assert.deepEqual([c.says()[0], c.answer('extensions').split(' · ')[0]], ['Slack stopped', 'Slack stopped']);
    // Two of one service are told apart by their own names, there and here.
    c.env.routes.set('/api/settings', async () => reply({ MCP_SERVERS: [{ id: 'slack', name: raw, enabled: true, destination: 'vendor:Slack' }, { id: 'two', name: 'Two', enabled: true, destination: 'vendor:Slack' }],
        _meta: { tokens: { MCP_SERVERS: 'list@1' } } }));
    await c.home.refresh();
    await settle();
    assert.equal(c.says()[0], `${raw} stopped`);
});

test('a server that stopped is asked again from the card: its row says so, says why it did not help and keeps the button, and says "answers again" only once the server gave its list', async (t) => {
    const c = await stoppedCard(t);
    assert.deepEqual([c.says(), c.answer('extensions')], [['Slack stopped', 'No answer in time', 'Reconnect'], 'Slack stopped · 1 skill · 1 of 1 MCP server on']);
    assert.deepEqual([c.sent, c.count().textContent], [[], 'One thing needs you'], 'showing the home asks nothing');
    const kept = c.button();
    kept.focus();
    await c.press();
    await c.press();
    assert.deepEqual([c.sent, c.says(), kept.getAttribute('aria-disabled')], [[{ server_id: 'slack', if_unchanged: { MCP_SERVERS: 'list@1' } }], ['Slack stopped', 'Asking again...', 'Reconnect'], 'true'],
        'one question however often it is pressed, for the list the row was drawn from');
    assert.equal(kept.getAttribute('aria-label'), 'Reconnect: Slack', 'several servers have several of these buttons');
    assert.deepEqual([c.button() === kept, c.env.document.activeElement === kept], [true, true], 'the same button, the keyboard still on it');
    await c.reply({ server_id: 'slack', ok: false, published: true, retained_previous: true, tool_count: 11, error: DOWN });
    assert.deepEqual([c.says(), kept.getAttribute('aria-disabled')], [['Slack stopped', 'Its tools still could not be listed', 'Reconnect'], null]);
    assert.equal(c.need().querySelector('.ui-result-details').textContent, DOWN);
    assert.equal(c.count().textContent, 'One thing needs you');

    await c.press();
    c.shown.servers = [slackListed];
    await c.reply({ server_id: 'slack', ok: true, complete: true, published: true, tool_count: 12 });
    assert.deepEqual(c.says(), ['Slack answers again', '12 tools', undefined], 'the count that listing returned');
    assert.equal(c.need().querySelector('.status-mark').dataset.hue, 'ok');
    assert.deepEqual([c.count().hidden, c.answer('extensions')], [true, '1 skill · 1 of 1 MCP server on'], 'nothing waits for the owner any more');
    await c.home.refresh(['places']);
    assert.ok(c.need(), 'a neighbour read again takes nothing of it');
    c.home.hide();
    await c.home.refresh();
    await settle();
    assert.equal(c.need(), null, 'the next visit is told only what waits then');
});

test('what a press was told leaves the card with the first status that says something newer, another server under that ID among it', async (t) => {
    for (const newer of [{ servers: [{ ...slackListed, tool_count: 5, listed_at: '2026-12-20T13:30:00Z' }] }, { servers: [{ ...slackListed, enabled: false }] },
        { servers: [{ ...slackListed, sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'signed_out' } }] },
        { list: 'list@2', servers: [slackRow({ name: 'Mail' })] }]) {
        const c = await stoppedCard(t);
        await c.press();
        c.shown.servers = [slackListed];
        await c.reply({ server_id: 'slack', ok: true, complete: true, published: true, tool_count: 12 });
        assert.deepEqual(c.says(), ['Slack answers again', '12 tools', undefined]);
        Object.assign(c.shown, newer);
        await c.home.refresh(['tools']);
        await settle();
        assert.equal(c.need(), null, JSON.stringify(newer));
    }
    // The same for a press that did not help: a call that timed out since is another cause.
    const c = await stoppedCard(t);
    await c.press();
    await c.reply({ server_id: 'slack', ok: false, published: true, retained_previous: true, tool_count: 11, error: DOWN });
    assert.equal(c.says()[1], 'Its tools still could not be listed');
    c.shown.servers = [{ ...slackListed, latest_call: { ok: false, code: 'MCP_TIMEOUT' } }];
    await c.home.refresh(['tools']);
    await settle();
    assert.deepEqual([c.says(), c.need().querySelector('.ui-result-details')], [['Slack stopped', 'No answer in time', 'Reconnect'], null]);
});

test('servers that answer again do not count among the first rows', async (t) => {
    const c = await stoppedCard(t), needs = c.need().closest('[data-being-needs]');
    const others = ['docs', 'mail', 'notes'].map((id) => ({ ...slackStopped, id, name: id }));
    c.shown.servers = [slackStopped, ...others];
    await c.home.refresh();
    await settle();
    const shape = () => [needs.dataset.count, needs.querySelectorAll('[data-waits]').length, Boolean(needs.querySelector('[data-needs-more]'))];
    assert.deepEqual(shape(), ['4', 4, true]);
    await c.press();
    c.shown.servers = [slackListed, ...others.slice(0, 2)];
    await c.reply({ server_id: 'slack', ok: true, complete: true, published: true, tool_count: 12 });
    assert.deepEqual([c.says()[0], ...shape()], ['Slack answers again', '2', 2, false], 'two wait, and nothing hides them');

});

test('a server named like an account\'s service holds its own button only while it is asked', async (t) => {
    const snapshot = { daemon: { state: 'running' }, harnesses: [], quota: [], profiles: { profiles: [
        { profile: { harness_id: 'slack', profile_id: 'fixture', enabled: true }, status: { verification: 'failed', verification_source: 'vendor' }, identity: {} }] } };
    const c = await stoppedCard(t, { store: { reads: { accounts: 'ok' }, snapshot, everSettled: true, subscribe: () => () => {} } });
    const needs = c.card.querySelector('[data-being-needs]');
    const button = (kind) => needs.querySelectorAll('[data-need-action]').find((one) => one.closest('[data-needs]').dataset.needs === kind);
    await c.card.fire('click', { target: button('mcp-server') });
    await settle();
    assert.deepEqual(['mcp-server', 'sign-in'].map((kind) => button(kind).getAttribute('aria-disabled')), ['true', null]);
});

test('the status decides what the card says after a press: a call that failed since, a refused question, an answer after the list was left', async (t) => {
    const c = await stoppedCard(t);
    await c.press();
    c.shown.servers = [{ ...slackListed, latest_call: { ok: false, code: 'MCP_ERROR' } }];
    await c.reply({ server_id: 'slack', ok: true, complete: true, published: true, tool_count: 12 });
    assert.deepEqual(c.says(), ['Slack stopped', 'The server could not be reached or refused the call', 'Reconnect'], 'never said to answer beside that');
    await c.press();
    await c.reply({ ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'MCP settings changed.' }, 409);
    assert.equal(c.says()[1], 'Nothing was done: the server list changed elsewhere. Check the current settings, then try again.', 'changed settings, not the server\'s failure');
    // The press found out that the sign-in ended: the row turns into that act, on the server's page.
    await c.press();
    c.shown.servers = [slackRow({ sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'token_rejected' }, latest_attempt: { ok: false, error: 'MCPAuthRequired' } })];
    await c.reply({ server_id: 'slack', ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'token_rejected' });
    assert.deepEqual(c.says(), ['Slack stopped', 'The provider no longer accepts the sign-in', 'Sign in again']);
    c.shown.servers = [slackStopped];
    await c.home.refresh();
    await settle();
    await c.press();
    c.home.hide();
    c.shown.servers = [slackListed];
    await c.reply({ server_id: 'slack', ok: true, complete: true, published: true, tool_count: 12 });
    await c.home.refresh();
    await settle();
    assert.equal(c.need(), null, 'an answer for a list that was left is no news of the next visit');
});

test('what waits for the owner is said again in place: another dictionary, a neighbour or a cause that comes keeps the button the keyboard is on', async (t) => {
    orderedText(t);  // a row said again in place is given text nodes
    const { env, content } = world(t);
    const server = (id) => ({ id, name: id, enabled: true, tool_count: 1, sign_in: { state: 'sign_in_required' } });
    let servers = [server('journal'), server('ledger')];
    env.routes.set('/api/mcp/status', async () => ({ ok: true, status: 200, json: async () => ({ enabled: true, servers }) }));
    const { home } = listHome(t, content);
    await home.refresh();
    await settle();
    const need = (id) => content.querySelector(`[data-need-id="${id}"]`);
    const button = (id) => need(id).querySelector('[data-need-action]');
    const kept = [button('ledger'), button('journal')];
    kept[0].focus();
    const stands = () => kept.map((node, at) => node === button(['ledger', 'journal'][at])).concat(env.document.activeElement === button('ledger'));
    dictionary(t, env)({ language: 'ru', english: false, entries: { 'MCP server {name} needs sign-in': { text: 'Войдите в {name}' } } });
    assert.equal(need('ledger').querySelector('.ui-row-title').textContent, 'Войдите в ledger');
    assert.deepEqual(stands(), [true, true, true]);
    const failed = (error) => ({ supervisor_ready: false, boot: { phase: 'failed', error, steps: [] } });
    home.stateApplied(failed(''));
    assert.deepEqual([content.querySelectorAll('[data-needs]').map((row) => row.dataset.needId), stands()], [['start', 'journal', 'ledger'], [true, true, true]]);
    const restart = button('start');
    restart.focus();
    home.stateApplied(failed('Queue RPC failed'));
    assert.equal(need('start').querySelector('.ui-row-meta').textContent, 'Queue RPC failed');
    assert.deepEqual([button('start') === restart, env.document.activeElement === restart], [true, true]);
    servers = [server('ledger')];
    await home.refresh(['tools']);
    await settle();
    assert.deepEqual([need('journal'), button('ledger') === kept[0]], [null, true]);
});

test('over an open search another language says the asking line again around the same words, and a result it kept still opens its row; the field is not touched and nothing is read', async (t) => {
    const { env, content } = world(t);
    const opened = [];
    const { home } = listHome(t, content, { ws: { isConnected: () => false } }, { open: (to, { row }) => opened.push([to, row]) });
    await home.refresh();
    await settle();
    const language = dictionary(t, env);
    const ru = { language: 'ru', english: false, entries: { Theme: { text: 'Тема' }, 'Reconnecting…': { text: 'Подключаюсь…' },
        'Ask Ouroboros: “{words}”': { text: 'Спросить Ouroboros: «{words}»' } } };
    language(ru);
    const field = content.querySelector('#settings-search');
    field.focus();
    field.value = 'тема ';
    field.dispatchEvent({ type: 'input' });
    const line = content.querySelector('[data-i18n-fmt="settings.ask"]');
    const said = () => [content.querySelector('[data-being-state]').textContent, content.querySelector('[data-i18n-fmt="settings.ask"]').textContent];
    assert.deepEqual(said(), ['Подключаюсь…', 'Спросить Ouroboros: «тема»']);
    const reads = env.calls.length;
    language({ language: 'en', english: true });
    assert.deepEqual(said(), ['Reconnecting…', 'Ask Ouroboros: “тема”'], 'the card and the line speak the language chosen');
    assert.deepEqual([content.querySelector('[data-i18n-fmt="settings.ask"]') === line, field.value, env.document.activeElement === field, env.calls.length - reads],
        [true, 'тема ', true, 0], 'the line keeps its node, the field its words and the focus; no read was made');
    // The words found Theme by its Russian name; in English they find nothing, and the result on screen still leads to its row.
    await content.fire('click', { target: content.querySelector('[data-settings-result="appearance:theme"]') });
    assert.deepEqual(opened, [['appearance', 'appearance:theme']]);
    language({ language: 'de', english: false, entries: {} });
    assert.deepEqual(pendingMisses().filter((key) => key.includes('Ask Ouroboros') || key.includes('тема')), ['Ask Ouroboros: “{words}”'],
        'a language without the line asks for its template, never for the words typed');
    home.dispose();
    language(ru);
    assert.deepEqual(said(), ['Reconnecting…', 'Ask Ouroboros: “тема”'], 'a disposed home paints nothing');
});

test('the Updates row keeps the restart its page owes or asked for while Settings shows another page, as the Dashboard\'s closed row does; any other answer of a page that left gives way to the home\'s own', async (t) => {
    // The home reads an update on offer. The page hands its row what updates.js hands it (updateReadingForDashboard): a
    // restart of its own (`localRestart`: its Apply was answered "restart required", then Restart now was pressed) is no
    // status read, so no list could say it from its own facts; a check under way is an ordinary answer.
    const { env, content, state } = world(t);
    Object.assign(state, { activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: '' });
    const found = { managed: true, update_channel: 'qa', current_version: '7.13.3', latest_version: '7.14.0', available: true, safe_to_apply: true,
        check_ok: true, checked_at: '2026-12-06T12:50:00Z', warnings: [], update_tx: { active: false }, update_progress: {} };
    env.routes.set('/api/update/status', reply(found));
    const { home, answer } = listHome(t, content);
    await home.refresh();
    await settle();
    const dashboard = initDashboard({ state });
    const body = new Stub('div'); body.className = 'dashboard-body';
    dashboard.page.querySelector('#dashboard-panel-updates').appendChild(body);
    const unmount = mountLivePage('updates', { state, body });
    hostLivePage('updates', new Stub('section'));
    t.after(() => {  // with the globals they were mounted with, which the fixture has given back by then
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { unmount(); dashboard.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    const rail = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
    // What Settings says when its top level changes, and again at each of its repaints: the seam first, then the page announced.
    const level = (path) => {
        state.settingsPath = path;
        settingsShows(path, 'opened');
        env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
    };
    const pageSays = (phase) => dashboard.setTabAnswer('updates', updateReadingForDashboard(found, updateVerdict(found, phase), phase));
    const OFFER = '7.13.3 → 7.14.0', OWED = 'The update needs a restart that could not be requested automatically';
    assert.equal(answer('updates'), OFFER, 'the home\'s own answer: the status it read');
    level('updates');
    pageSays('restart_required');
    assert.equal(answer('updates'), OWED, 'on screen under Settings: the page\'s words');
    level('models');
    assert.deepEqual([answer('updates'), rail()], [OWED, OWED], 'another page of Settings: both closed rows keep the restart that is owed');
    pageSays('restarting');
    level('models');
    assert.deepEqual([answer('updates'), rail()], ['Restarting the server…', 'Restarting the server…'], 'and the one asked for, said while the page is away');
    // An ordinary answer of the page is said on screen and gives way when the page leaves: the restart alone is kept.
    pageSays('checking');
    assert.equal(answer('updates'), OFFER, 'the restart is over and the page is away: the home\'s own answer again');
    level('updates');
    assert.equal(answer('updates'), 'Checking the official channel…', 'on screen it says the page\'s words');
    level('models');
    assert.equal(answer('updates'), OFFER, 'left: an ordinary answer is not kept');
});

test('a state body the page applies is said by its rows beside another page at once: nothing is read, a row that says the same is not written, a list put away waits', async (t) => {
    const { env, content } = world(t);
    let home = null;
    const snapshots = createStateSnapshotSequencer((data) => home?.stateApplied(data));  // app.js: the list hears each applied body
    const body = (patch) => ({ supervisor_ready: true, budget_limit: 10, accounting: { available: true }, spent_usd: 4,
        evolution_enabled: false, bg_consciousness_enabled: true, bg_consciousness_state: { status: 'idle', detail: 'Awake' }, ...patch });
    const apply = (patch) => snapshots.apply(snapshots.begin(), body(patch));
    env.routes.set('/api/state', () => reply(body()));
    const list = listHome(t, content, { stateSnapshots: snapshots });
    home = list.home;
    await home.refresh();
    await settle();
    home.mark('models');
    const said = () => ['consciousness', 'evolution', 'costs'].map(list.answer);
    const before = said();
    assert.deepEqual(before.slice(0, 2), ['Awake', 'Off']);
    assert.match(before[2], /\$4/);
    const calls = env.calls.length;
    const written = [];
    for (const to of ['consciousness', 'evolution', 'costs', 'models']) {  // one text node in each row's place, as a browser has it
        const words = content.querySelector(`[data-settings-open="${to}"]`).querySelector('[data-settings-answer]');
        const leaf = env.document.createTextNode(words.textContent);
        words.replaceChildren(leaf);
        words._text = '';
        let { data } = leaf;
        Object.defineProperty(leaf, 'data', { get: () => data, set: (value) => { written.push(to); data = value; } });
    }
    apply();
    assert.deepEqual([said(), written], [before, []], 'the same facts write nothing');
    apply({ evolution_enabled: true });
    assert.deepEqual([said(), written], [[before[0], 'On', before[2]], ['evolution']], 'only the row that changed is written');
    apply({ evolution_enabled: true, bg_consciousness_enabled: false, bg_consciousness_state: { status: 'disabled', detail: 'Off' }, spent_usd: 7 });
    assert.equal(list.answer('consciousness'), 'Off');
    assert.match(list.answer('costs'), /\$7/);
    assert.equal(env.calls.length, calls, 'the list reads nothing for a body the page already has');
    home.hide();
    const kept = said();
    apply({ evolution_enabled: false, spent_usd: 9 });
    assert.deepEqual(said(), kept, 'put away, nothing is painted');
    await home.refresh([]);
    assert.equal(list.answer('evolution'), 'Off', 'shown again, the list says the newest body');
    assert.match(list.answer('costs'), /\$9/);
});

test('Consciousness turned off and on by its page beside either list: the row says what the page read after it, and keeps saying it when the page is left', async (t) => {
    const { env, content, state } = world(t);
    const advance = clock(t, 100);
    Object.assign(state, { activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: '' });
    let on = true;
    const facts = () => (on ? { enabled: true, status: 'sleeping', detail: 'Sleeping until 09:30.', position: 'Also on its own', position_short: 'Also on its own' }
        : { enabled: false, status: 'disabled', detail: 'Off' });
    env.routes.set('/api/state', () => reply({ supervisor_ready: true, bg_consciousness_enabled: on, bg_consciousness_state: facts() }));
    for (const to of ['on', 'off']) env.routes.set(`/api/consciousness?switch=${to}`, reply({ lines: [], places: [] }));
    let home = null;
    const stateSnapshots = createStateSnapshotSequencer((data) => home?.stateApplied(data));  // app.js: the list hears each applied body
    const list = listHome(t, content, { stateSnapshots });
    home = list.home;
    await home.refresh();
    const dashboard = initDashboard({ state, stateSnapshots });
    const page = initConsciousnessDashboard({ mount: dashboard.page.querySelector('#dashboard-panel-consciousness'), state, stateSnapshots,
        ws: { send: (frame) => { on = frame.cmd === '/bg start'; } }, read: async () => normalizeConsciousness({ ...facts(), recent_wakes: [] }),
        onTabAnswer: (answer) => dashboard.setTabAnswer('consciousness', answer) });
    hostLivePage('consciousness', new Stub('section'));
    t.after(() => {  // with the globals they were mounted with, which the fixture has given back by then
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { page.destroy(); dashboard.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    const body = dashboard.page.querySelector('.consciousness-root');
    const headline = () => body.querySelector('.consciousness-headline').textContent;
    const rail = () => dashboard.page.querySelector('[data-dashboard-tab="consciousness"]').querySelector('[data-dashboard-answer]').textContent;
    const turn = async () => { void body.fire('click', { target: body.querySelector('[data-cx-act="toggle"]') }); await advance(400); };
    const level = async (path) => {
        state.settingsPath = path;
        settingsShows(path, 'opened');
        env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
        await settle();
    };
    await level('consciousness');
    assert.deepEqual([list.answer('consciousness'), headline()], ['Also on its own', 'Also on its own']);
    await turn();
    assert.deepEqual([list.answer('consciousness'), headline()], ['Off', 'Off'], 'Settings\' row follows the headline');
    await level('models');
    assert.equal(list.answer('consciousness'), 'Off', 'the page has left: the state was read for its switch');
    state.activePage = 'dashboard';
    env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    dashboard.activateTab('consciousness');
    await settle();
    assert.deepEqual([rail(), headline()], ['Off', 'Off']);
    await turn();
    assert.deepEqual([rail(), headline()], ['Also on its own', 'Also on its own'], 'and so does the Dashboard\'s');
    dashboard.activateTab('logs');
    assert.equal(rail(), 'Also on its own');
});

test('the Host computer row says what its page learns from the host: a confirmed switch at once, one confirmed after the page was left, never a read asked before', async (t) => {
    const { env, content } = world(t);
    let entry = 'off';
    const writes = [];
    env.routes.set('/api/desktop/autostart', (_url, init = {}) => {
        if (init.method !== 'POST') return reply({ state: entry });
        const write = deferred();
        writes.push(() => { entry = JSON.parse(init.body).enabled ? 'on' : 'off'; write.resolve(reply({ state: entry })); });
        return write.promise;
    });
    env.routes.set('/api/desktop/background', reply({ state: 'off' }));
    const { home, answer } = listHome(t, content);
    await home.refresh();
    home.mark('computer');
    assert.equal(answer('computer'), 'Starts by hand');
    const go = async (path) => { env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } })); await settle(); };
    const open = async () => {
        const body = new Stub('div');
        const page = await settingsPageFor('computer').mount(body, { path: 'computer', ctx: { readSettings, openSettings() {} } });
        await go('computer');
        const box = body.querySelector('[data-autostart-toggle]');
        return { page, box, press(on) { box.checked = on; void box.fire('change'); } };
    };
    const reads = () => env.calls.filter((call) => call === '/api/desktop/autostart').length;
    let shown = await open();
    const before = reads();
    shown.press(true);
    writes.at(-1)();
    await settle();
    assert.deepEqual([answer('computer'), shown.box.checked, reads() - before], ['Starts at sign-in', true, 1], 'the switch\'s own request and no read');
    // Left while the change is on its way: the list reads its row again as the page leaves, before the host applied it.
    shown.press(false);
    shown.page.unmount();
    await go('models');
    assert.equal(answer('computer'), 'Starts at sign-in');
    writes.at(-1)();
    await settle();
    assert.equal(answer('computer'), 'Starts by hand', 'the answer the page no longer waits for reaches its row');
    // A read asked before the change and answered after it.
    shown = await open();
    const held = deferred();
    const live = env.routes.get('/api/desktop/autostart');
    env.routes.set('/api/desktop/autostart', (url, init = {}) => (init.method === 'POST' ? live(url, init) : held.promise));
    const older = home.refresh(['autostart']);
    shown.press(true);
    writes.at(-1)();
    await settle();
    held.resolve(reply({ state: 'off' }));
    await older;
    await settle();
    assert.deepEqual([answer('computer'), shown.box.checked], ['Starts at sign-in', true]);
    shown.page.unmount();
});

test('the Host computer row takes the newer of two answers that land in one tick, never its own older one again, and stays the same row', async (t) => {
    const { content } = world(t);
    const reads = [];
    t.mock.method(apiClient, 'desktopAutostart', () => { reads.push(deferred()); return reads.at(-1).promise; });
    const { home, answer } = listHome(t, content);
    const row = content.querySelector('[data-settings-open="computer"]');
    const own = home.refresh(['autostart']);
    const newer = readAutostart();  // its page asked after the list did
    reads[0].resolve({ state: 'off' });
    reads[1].resolve({ state: 'on' });
    await Promise.all([own, newer]);
    assert.equal(answer('computer'), 'Starts at sign-in');
    assert.equal(content.querySelector('[data-settings-open="computer"]'), row, 'reworded in place, so a focus on it stays');
});

test('the Voice row says the chosen dictation engine in its page\'s words as the engine changes, never its saved key, and reads nothing for it', async (t) => {
    const { env, content } = world(t);
    const KEY = 'whisper-voice:stt';
    const engine = { key: KEY, provides: 'stt', runtime: 'client', skill: 'whisper-voice', label: 'Whisper' };
    const served = { contributions: [engine], preferences: {} };
    env.routes.set('/api/ui/contributions', () => reply(structuredClone(served)));
    env.routes.set('/api/ui/preferences', (_url, init) => { Object.assign(served.preferences, JSON.parse(init.body)); return reply(served.preferences); });
    // The page's shared speech engines, given back empty: a client engine is asked whether it can run over a secure page only.
    const kept = globalThis.isSecureContext;
    globalThis.isSecureContext = true;
    let ready = { ok: true };
    let changed = null;
    getSpeech().attachHosts({ clientProviders: (kind) => (kind === 'stt' ? [{ key: KEY, kind, impl: { start() {}, available: () => ready } }] : []),
        onProvidersChange: (listener) => { changed = listener; return () => { changed = null; }; } });
    await getContributions().refresh();
    try {
        const { home, answer } = listHome(t, content);
        await home.refresh();
        home.mark('voice');
        const body = new Stub('div');
        const page = await settingsPageFor('voice').mount(body, { path: 'voice', ctx: { readSettings, openSettings() {} } });
        const says = async () => { await settle(); return [answer('voice'), body.querySelector('[data-fact="voice:dictation"]').textContent]; };
        assert.deepEqual(await says(), ['Dictation not chosen', 'Not chosen']);
        await getSpeech().choose('stt', KEY);  // what Add dictation at the message field saves
        assert.deepEqual(await says(), ['Dictation: Whisper', 'Whisper']);
        const calls = env.calls.length;
        ready = { ok: false, reason: 'Its model is loading.' };
        changed();
        assert.deepEqual(await says(), ['Dictation: Whisper · not ready here', 'Whisper · not ready here']);
        assert.equal(env.calls.length, calls, 'an engine that says it changed is followed, not read');
        served.contributions = [];  // its skill was turned off: only the saved key is left
        await getContributions().refresh();
        assert.deepEqual(await says(), ['Dictation: chosen engine is not here', 'Chosen engine is not here']);
        page.unmount();
        home.hide();
        served.contributions = [engine];
        ready = { ok: true };
        await getContributions().refresh();
        await settle();
        assert.equal(answer('voice'), 'Dictation: chosen engine is not here', 'put away, the list paints nothing');
        await home.refresh([]);
        assert.equal(answer('voice'), 'Dictation: Whisper');
    } finally {
        Object.assign(served, { contributions: [], preferences: {} });
        await getContributions().refresh();
        getSpeech().attachHosts(null);
        globalThis.isSecureContext = kept;
    }
});

test('typed words are searched again when a read changes the kind of install', async (t) => {
    const { env, content } = world(t);
    let packaged = false;
    env.routes.set('/api/settings', async () => reply({ ...ANSWERS['/api/settings'],
        _meta: packaged ? { policy_state: { packaged_installation: 'how' } } : {} }));
    const { home } = listHome(t, content);
    await home.refresh();
    await settle();
    const search = content.querySelector('#settings-search');
    const found = () => content.querySelectorAll('[data-settings-result]').map((row) => row.dataset.settingsResult);
    const settingsReads = () => env.calls.filter((call) => call === '/api/settings').length;
    search.value = 'update';
    await search.fire('input', { target: search });
    const before = found();
    assert.ok(before.includes('OUROBOROS_UPDATE_CHANNEL'), before.join());
    const held = before.find((id) => id !== 'OUROBOROS_UPDATE_CHANNEL');
    content.querySelector(`[data-settings-result="${held}"]`).focus();
    const reads = settingsReads();
    for (const [install, listed] of [[true, false], [false, true]]) {
        packaged = install;
        await readSettings();
        await settle();
        assert.equal(found().includes('OUROBOROS_UPDATE_CHANNEL'), listed);
        assert.equal(env.document.activeElement, content.querySelector(`[data-settings-result="${held}"]`), 'the held result keeps the focus');
    }
    assert.equal(settingsReads(), reads + 2, 'only the two reads this test asked for');
});
