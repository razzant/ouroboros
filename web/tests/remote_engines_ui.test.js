// Computers (OUROBOROS_ENGINE_CONNECTIONS) in the shared route editor, the Models editor, the composer's Model capsule
// and Settings › Claudexor engines: a computer's engine is a role's own source ("On <computer> · <source>"),
// a stored `claudexor@<engine>::source=model` round-trips through every editor step and is never collapsed into the
// owned engine or read as an API key, a pin is always that engine's own account, a saved choice an unread catalog
// cannot confirm stays selectable as "not checked"; an agent's row never names an engine (its Computer is
// OUROBOROS_SUBAGENT_COMPUTERS); and a computer's page writes one entry with that key's token, keeping unknown, not
// connected, needs sign-in, unreachable and owed apart. Add computer saves untrusted, checks, and connects only trusted.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
    changeRouteChoice, composeModelSource, encodeRouteChoice, parseModelSource, routeChoiceGroups,
    routeKeyProblem, routeModelFields, routeTargetFromModel, serializeRouteSpec, sourceIdentityLabel,
} from '../modules/route_editor_primitives.js';
import { createModelRolesEditor, modelSourceGroups, roleBody, routeWords, sourceChoice, sourceFromChoice } from '../modules/model_roles.js';
import { buildModelIndex, describeRoute, sourceUnlisted } from '../modules/chat_model_routes.js';
import { sourceMark } from '../modules/model_source_mark.js';
import { connectionUsage } from '../modules/settings_connections.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import {
    engineDetails, SESSION_RECEIVES, accountsThere, checkSteps, computerHeads, deadlineWords, engineConnectionRows,
    engineNameFor, engineRowFacts, enginePath, engineTitle, mayConnect, parseEnginePath, removedOwedLine, engineAccountsWords,
} from '../modules/settings_engine_connections.js';
import { defaultChoices } from '../modules/settings_computers.js';
import { MAC_NAME, THIS_COMPUTER, adoptListing, adoptThisComputer } from '../modules/computers.js';

adoptThisComputer('MacBook Pro');  // the host's name, as /api/state carries it (remote_identity.this_computer_name)
import { settingsPageFor } from '../modules/settings_pages.js';
import { HAND_WRITTEN, HOME_ROWS } from '../modules/settings_rows.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { Stub } from './helpers/settings_dom.js';
import '../modules/settings_computers.js';  // registers Claudexor engines and an engine's pages

const { contract } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url)));
const WHO = 'SHA256:fixture-host-key/1000';  // the SSH principal a check's own session reached (host key and login uid)
/** OUROBOROS_ENGINE_TRUST as a confirmed trust saves it: per engine, the store and SSH principal one check proved. */
const trustOf = (stores) => JSON.stringify(Object.fromEntries(Object.entries(stores)
    .map(([name, store]) => [name, { store, principal: WHO }])));

test('a computer\'s engine is a role\'s own source and its routes round-trip', () => {
    assert.deepEqual(parseModelSource('claudexor@vps::codex=gpt-6'), { source: 'remote:vps:codex', model: 'gpt-6' });
    assert.deepEqual(parseModelSource('claudexor@default::codex=gpt-6'), parseModelSource('claudexor::codex=gpt-6'));
    assert.equal(composeModelSource('remote:vps:codex', 'gpt-6'), 'claudexor@vps::codex=gpt-6');
    const route = { kind: 'api_model', target_id: 'claudexor@vps::codex=gpt-6' };
    const fields = routeModelFields(route);
    assert.equal(fields.remote, true);
    assert.equal(fields.engine, 'vps');
    assert.equal(routeTargetFromModel(route, 'gpt-6-mini'), 'claudexor@vps::codex=gpt-6-mini');
    // That engine's own id whose head names a provider stays its own (#3404): the route the row holds (its anchor) vouches
    // for the head, through an emptied field too; a head it never held, or an anchor on another source, leaves a route.
    const opaque = { kind: 'api_model', target_id: 'claudexor@vps::codex=openai::opaque' };
    const emptied = { kind: 'api_model', target_id: 'claudexor@vps::codex=' };
    assert.equal(routeTargetFromModel(opaque, 'openai::opaque (local)'), 'claudexor@vps::codex=openai::opaque (local)');
    assert.equal(routeTargetFromModel(emptied, 'openai::', undefined, opaque.target_id), 'claudexor@vps::codex=openai::');
    assert.equal(routeTargetFromModel(emptied, 'openai::', undefined, 'claudexor::codex=openai::opaque'), 'openai::');
    assert.equal(routeTargetFromModel(opaque, 'anthropic::claude-fixture'), 'anthropic::claude-fixture');
    assert.equal(encodeRouteChoice({ route }), 'remote:vps:codex');
    assert.equal(sourceIdentityLabel(route), 'On vps · codex · model');
    assert.deepEqual(changeRouteChoice({ kind: 'api_model', target_id: 'claudexor::codex=m' }, 'remote:vps:codex'),
        { kind: 'api_model', target_id: 'claudexor@vps::codex=' });
    assert.deepEqual(changeRouteChoice(route, 'subscription:codex'), { kind: 'api_model', target_id: 'claudexor::codex=' });
    assert.equal(sourceFromChoice(sourceChoice('remote:vps:codex')), 'remote:vps:codex');
});

test('an agent\'s session row never names an engine: a PR-era engine or folder is read, never written back', () => {
    const row = { route: { kind: 'agent_session', target_id: 'codex=gpt-6', credential_profile_id: 'p', engine: 'vps', workspace: '/srv/x' } };
    assert.equal(encodeRouteChoice(row), 'session:codex', 'the source is the agent; its computer is its own Computer');
    assert.deepEqual(serializeRouteSpec(row.route), { kind: 'agent_session', target_id: 'codex=gpt-6', credential_profile_id: 'p' });
    assert.equal(sourceIdentityLabel(row.route), 'codex · agent');
    // No session choice names a computer, however many computers serve agents.
    const groups = routeChoiceGroups({ remoteEngines: [{ name: 'vps', state: 'connected', sources: [], harnesses: ['codex'] }] });
    assert.ok(groups.flatMap((group) => group.options).every((option) => !String(option.value).startsWith('remote-session:')));
});

test('the Remote engines group lists a connected computer\'s models and keeps an unconfirmed saved choice', () => {
    const groups = routeChoiceGroups({ includeSessions: false, remoteEngines: [
        { name: 'vps', label: 'Build box', state: 'connected', sources: [{ id: 'codex', label: 'Codex' }], harnesses: ['codex'] },
        { name: 'lab', label: 'Lab box', state: 'offline' },
    ] });
    const remote = groups.find((group) => group.label === 'Remote engines');
    assert.deepEqual(remote.options.map((option) => option.value), ['remote:vps:codex', '']);
    assert.match(remote.options[0].label, /^On Build box · Codex \(model\)$/);
    assert.match(remote.options[1].label, /Lab box · not connected — check it in Settings › Claudexor engines/);
    const saved = modelSourceGroups({ current: 'remote:vps:codex' });
    assert.deepEqual(saved[0].options, [{ value: 'remote:vps:codex', label: 'On vps · Codex (model) · not checked' }]);
    const offline = routeChoiceGroups({ currentChoice: 'remote:vps:codex',
        remoteEngines: [{ name: 'vps', label: 'Build box', state: 'offline' }] })
        .find((group) => group.label === 'Remote engines');
    assert.deepEqual(offline.options.map((option) => option.label),
        ['On Build box · not connected — check it in Settings › Claudexor engines', 'On Build box · Codex (model) · not checked']);
    assert.equal(routeChoiceGroups({}).some((group) => group.label === 'Remote engines'), false);
});

test('a computer\'s facts keep unknown, offline, sign-in and failure apart and never invent success', () => {
    assert.deepEqual(engineConnectionRows('[{"name":"vps","ssh_host":"ouroboros@vds"}]'), [{ name: 'vps', ssh_host: 'ouroboros@vds' }]);
    assert.deepEqual(engineConnectionRows('not json'), []);
    assert.equal(engineRowFacts({ draft: true }).label, 'Not saved');
    assert.equal(engineRowFacts({}).label, 'Not checked');
    assert.equal(engineRowFacts({ observation: { state: 'offline' } }).label, 'Not connected');
    const ok = engineRowFacts({ check: { ok: true, engine_version: '5.1.0', store: 'store-remote-123456' } });
    assert.deepEqual([ok.label, ok.tone], ['Ready', 'ok']);  // one status word for every engine (v5)
    assert.match(engineRowFacts({ check: { ok: true, engine_version: '5.1.0', user_mismatch: true } }).meta, /another user/);
    assert.equal(engineRowFacts({ check: { ok: false, code: 'remote_ssh_needs_interaction' } }).label, 'Needs sign-in');
    const failed = engineRowFacts({ check: { ok: false, code: 'remote_engine_not_running', message: 'No running engine' } });
    assert.deepEqual([failed.label, failed.tone], ['Unreachable', 'error']);
    assert.match(engineRowFacts({ enabled: false }).meta, /^Off: takes no new sessions/);
    const owed = engineRowFacts({ observation: { state: 'offline' }, owed: { runs: 1, starts: 1 } });
    assert.equal(owed.tone, 'warn');
    assert.match(owed.owed, /^Emergency Stop: 2 runs are not yet confirmed stopped on this computer;/);
    assert.equal(engineRowFacts({ owed: { runs: 0, starts: 0 } }).owed, '');
    assert.match(engineRowFacts({ observation: { state: 'offline' }, owed: null }).owed, /could not be read$/);
    const edited = engineRowFacts({ dirty: true, check: { ok: true, engine_version: '5.1.0' } });
    assert.deepEqual([edited.label, edited.meta], ['Unsaved changes', 'Saved computer: ready · Save, then Check reads the new fields']);
    assert.equal(engineRowFacts({ observation: { state: 'unread', message: 'HTTP 500' } }).label, 'Status unknown');
    const unstopped = engineRowFacts({ observation: { state: 'stop_unconfirmed' } });
    assert.deepEqual([unstopped.label, unstopped.tone], ['Stop unconfirmed', 'warn'], 'an unconfirmed stop is never "Not connected"');
});

test('a stop still owed on a removed computer stays in view and says how it is delivered', () => {
    const connections = [
        { name: 'vps', observation: { state: 'connected' }, owed_stops: { runs: 1, starts: 0 } },
        { name: 'old-box', removed: true, observation: { state: 'removed' }, owed_stops: { runs: 1, starts: 1 } },
        { name: 'quiet', removed: true, observation: { state: 'removed' }, owed_stops: { runs: 0, starts: 0 } },
    ];
    assert.match(removedOwedLine(connections), /^Emergency Stop: 2 runs are not yet confirmed stopped on old-box, which is no longer saved;/);
    assert.equal(removedOwedLine(connections.slice(0, 1)), '');
    assert.equal(removedOwedLine(undefined), '');
});

const CATALOG = { name: 'vps', state: 'connected', sources: [], harnesses: ['claude', 'codex', 'cursor'], accounts_state: 'ok',
    accounts: [{ harness_id: 'claude', profile_id: 'max', label: 'Max', enabled: true, verification: 'passed' },
        { harness_id: 'codex', profile_id: 'pro', label: 'Pro', enabled: true, verification: 'passed' }] };

test('the Computers heads say who is signed in where, an untrusted computer is not connected yet, and an unread status claims nothing', () => {
    assert.deepEqual([enginePath('vps'), enginePath()], ['engines/vps', 'engines/new']);
    assert.deepEqual(parseEnginePath('engines/new'), { name: '', fresh: true });
    assert.deepEqual(parseEnginePath('engines/a%20b'), { name: 'a b', fresh: false });
    assert.equal(parseEnginePath('engines/x/y'), null);
    assert.equal(parseEnginePath('accounts/engine/vps'), null, 'the old address is the shell\'s to forward (settings.js)');
    assert.equal(engineTitle('engines/new'), 'New engine');
    assert.deepEqual(['Build box', 'New', 'Local', 'default'].map((label) => engineNameFor(label)), ['build-box', 'new-2', 'local-2', 'default-2']);
    const settings = { OUROBOROS_ENGINE_TRUST: trustOf({ vps: 'store-vps', lab: 'store-lab' }),
        OUROBOROS_ENGINE_CONNECTIONS: [{ name: 'vps', label: 'build-box', ssh_host: 'build-box', trusted: true },
            { name: 'lab', ssh_host: 'lab', enabled: false, trusted: true }, { name: 'new-one', ssh_host: 'x' }] };
    assert.deepEqual(computerHeads(settings, null).map((head) => head.meta),
        ['', 'Off: takes no new sessions', 'Needs your trust: open it to check it and trust it'], 'an unread status claims nothing');
    const [vps] = computerHeads(settings, [{ name: 'vps', observation: { state: 'connected', sessions: 'fit' }, owed_stops: { runs: 0, starts: 0 } }],
        new Map([['vps', CATALOG]]));
    assert.equal(vps.meta, 'Ready · accounts for Claude Code and Codex');
    const [tunnelOnly] = computerHeads(settings, [{ name: 'vps', observation: { state: 'connected' }, owed_stops: { runs: 0, starts: 0 } }]);
    assert.equal(tunnelOnly.meta, 'Connected', 'a tunnel without a Check verdict is not Ready');
    const [owed] = computerHeads(settings, [{ name: 'vps', observation: { state: 'connected' }, owed_stops: { runs: 1, starts: 0 } }]);
    assert.deepEqual(owed.chip, { text: '1 stop owed', tone: 'warn' });
    const [unread] = computerHeads(settings, [{ name: 'vps', observation: { state: 'unread' }, owed_stops: null }]);
    assert.deepEqual(unread.chip, { text: 'Status unknown', tone: 'warn' }, 'a status that could not be read is said, never "connected"');
    assert.equal(engineTitle('engines/vps'), 'build-box');
    // The default strip offers This Mac and each trusted engine; a saved default no engine has stays chosen.
    assert.deepEqual(defaultChoices(settings), { saved: 'local', choices: [{ value: 'local', label: 'This computer' },
        { value: 'vps', label: 'build-box' }, { value: 'lab', label: 'lab' }] });
    assert.equal(defaultChoices({ ...settings, OUROBOROS_NEW_SESSIONS_COMPUTER: 'gone' }).choices.at(-1).label, 'gone · needs your trust');
    const row = HAND_WRITTEN.find((entry) => entry.id === 'OUROBOROS_ENGINE_CONNECTIONS');
    assert.equal(row.page, 'engines');
    // Its own page in Connections, right after Accounts and keys, never a card inside it.
    assert.deepEqual(HOME_ROWS.filter((door) => door.group === 'Connections').map((door) => door.to).slice(0, 2), ['accounts', 'engines']);
    assert.ok(['VPS', 'SSH', 'Add engine', 'Computers'].every((word) => row.aliases.includes(word)));
});

test('Check\'s steps: reachability, an engine that cannot keep a deadline refused with claudexor update, and the accounts there', () => {
    assert.deepEqual(checkSteps(null, null), []);
    const unreachable = checkSteps({ ok: false, code: 'remote_ssh_failed', message: 'Connection refused' }, null, { name: 'build-box' });
    assert.deepEqual(unreachable.map((step) => [step.title, step.status, step.meta]), [['Connection', 'Unreachable', 'Connection refused']]);
    const old = checkSteps({ ok: true, engine_version: '5.0.0', deadline: false }, CATALOG, { name: 'build-box', host: 'build-box' });
    assert.equal(old[1].status, 'Cannot keep a deadline');
    assert.equal(old[1].tone, 'error');
    assert.match(old[1].meta, /no session starts on build-box\. Run `claudexor update` on build-box, then Check again\.$/);
    assert.equal(mayConnect({ ok: true, deadline: false }, true), false, 'trust never connects an engine that cannot keep a deadline');
    const good = checkSteps({ ok: true, engine_version: '6.3.0', deadline: true }, CATALOG, { name: 'build-box', host: 'build-box' });
    assert.deepEqual(good.map((step) => step.status), ['Ready', 'Can keep a deadline', 'Accounts listed']);
    assert.equal(good[0].meta, 'Over SSH as build-box');
    assert.match(good[1].meta, /stops the processes marked as the session's; work it started through other services \(docker, a tmux server already running, systemd-run\) may go on\.$/, 'an unsaid boundary reads as marker');
    const cgroup = checkSteps({ ok: true, engine_version: '6.4.0', deadline: true, deadline_boundary: 'cgroup' }, CATALOG, { name: 'build-box' });
    assert.match(cgroup[1].meta, /\. At its deadline the server stops the processes in the session's own group \(cgroup\); work it hands to other services is not covered\.$/);
    assert.equal(good[2].meta, 'Claude Code · Max. Codex · Pro. Cursor · no account listed');
    const unknown = { ...CATALOG, accounts: [{ ...CATALOG.accounts[0], verification: 'unknown' }] };
    assert.equal(accountsThere(unknown).rows.find((row) => row.harness === 'claude').enabled, true);
    assert.match(checkSteps({ ok: true, deadline: true }, unknown)[2].meta, /Max, login not verified/);
    // Nothing usable signed in says once what to do there; a healthy, a partial and an unread listing say nothing new.
    const empty = checkSteps({ ok: true, engine_version: '6.4.0', deadline: true },
        { name: 'vps', state: 'connected', sources: [], harnesses: [], accounts_state: 'ok', accounts: [] }, { name: 'build-box' });
    assert.equal(empty[2].status, 'None enabled');
    assert.match(empty[2].meta, /On build-box, open the Claudexor bin directory/);
    for (const text of ['~/.claudexor/remote/current/bin', './claudexor harness inspect codex',
        './claudexor harness install codex --yes', './claudexor auth login codex', 'then press Check']) assert.ok(empty[2].meta.includes(text));
    const allMissing = checkSteps({ ok: true, engine_version: '6.4.0', deadline: true },
        { ...CATALOG, accounts: [] }, { name: 'build-box' });
    assert.equal(allMissing[2].status, 'None enabled');
    assert.equal((allMissing[2].meta.match(/On build-box, open the Claudexor bin directory/g) || []).length, 1, 'the next step is said once, not per family');
    assert.match(allMissing[2].meta, /Cursor · no account listed\. On build-box, open the Claudexor bin directory/);
    assert.equal(good[2].meta.includes('harness inspect codex'), false, 'a partially signed listing keeps its old words');
    const one = checkSteps({ ok: true, engine_version: '6.4.0', deadline: true },
        { name: 'vps', state: 'connected', sources: [], harnesses: ['claude'], accounts_state: 'ok',
            accounts: [{ harness_id: 'claude', profile_id: 'max', label: 'Max', enabled: true, verification: 'passed' }] },
        { name: 'build-box' });
    assert.equal(one[2].meta.includes('harness inspect codex'), false, 'a signed-in account asks for nothing');
    const unread = checkSteps({ ok: true, engine_version: '6.4.0', deadline: true },
        { name: 'vps', state: 'connected', harnesses: [], accounts_state: 'unread', accounts_code: 'malformed_response' },
        { name: 'build-box' });
    assert.deepEqual([unread[2].status, unread[2].meta.includes('harness inspect codex')], ['Not read', false], 'an unread read claims nothing');
    assert.equal(mayConnect({ ok: true, deadline: true }, false), false, 'never without the owner\'s trust');
    assert.equal(mayConnect({ ok: true, deadline: true }, true), true);
    assert.equal(accountsThere({ state: 'connected', accounts_state: 'unread', accounts_code: 'malformed_response' }).state, 'unread');
    assert.equal(engineAccountsWords({ state: 'connected', accounts_state: 'unread' }), 'accounts there could not be read');
    assert.equal(engineAccountsWords({ state: 'offline' }), '');
});

test('what a session there receives is said exactly, and the More says what runs where', () => {
    assert.deepEqual(SESSION_RECEIVES, ['A copy of the task\'s folder, including files Git does not ignore that are outside Git (for example .env)',
        'The task\'s instructions', 'The memory the task carries, which can include other rooms\' memory', 'Skill folders',
        'BIBLE and DESIGN']);
    for (const words of [/never starts, updates or stops it, and installs Claudexor there only when you press Install on an empty server/, /Ouroboros acts only on its own runs and never shows it/,
        /Models paid by key are always called from MacBook Pro/, /while the tools it calls run on MacBook Pro/,
        /is never moved to another one, MacBook Pro included: switched off, removed or unreachable, it is refused/,
        /its stop may not reach that computer/]) assert.match(engineDetails(), words);
});

test('a remote route is named where it answers, never as an API key that cannot send (capsule, Models, Accounts, home)', async () => {
    const catalog = { model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }], items: [] };
    const remote = { model: 'claudexor@vps::codex=gpt-6', use_local: false };
    // Before that computer's own catalog is read, only its route names it: no descriptor there brands it.
    const unread = describeRoute(buildModelIndex({ catalog, connections: [] }), remote);
    assert.deepEqual([unread.lane, unread.sourceLabel, unread.computer, unread.facts], ['remote', 'Codex', 'vps', 'Codex · subscription · vps']);
    assert.equal(unread.harness, '', 'this Mac\'s same-named Codex says nothing of that engine\'s');
    const index = buildModelIndex({ catalog, connections: [], remoteEngines: [{ name: 'vps', label: 'Build box', state: 'connected',
        sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex', models: [{ id: 'gpt-6', label: 'gpt-6', value: remote.model }] }] }] });
    const said = describeRoute(index, remote);
    assert.deepEqual([said.lane, said.sourceLabel, said.pay, said.harness, said.computer, said.computerLabel, said.facts, said.listed],
        ['remote', 'Codex', 'subscription', 'codex', 'vps', 'Build box', 'Codex · subscription · Build box', true]);
    assert.ok(index.sources.some((entry) => entry.id === 'remote:vps:codex' && entry.computer === 'vps'), 'its source leads a work here');
    assert.equal(sourceUnlisted(index, remote), false, 'no key read is asked for to explain it');
    const api = describeRoute(index, { model: 'openai::gpt-x', use_local: false });
    assert.deepEqual([api.lane, api.sourceLabel, api.computer, sourceUnlisted(index, { model: 'openai::gpt-x' })], ['api', 'OpenAI (no key)', '', true]);
    assert.match(sourceMark(said), /^<svg class="model-source-mark"/, 'a remote Codex route wears Codex\'s mark, from that computer\'s descriptor');
    assert.equal(routeKeyProblem('claudexor@vps::codex=gpt-6', {}, {}), '');
    assert.equal(routeKeyProblem('openai::gpt-x', {}, {}), 'no key');
    assert.deepEqual(routeWords('claudexor@vps::codex=gpt-6', { account: 'remote-main', engines: [{ name: 'vps', label: 'Build box' }] }),
        { name: 'gpt-6', mark: 'codex', label: '', source: 'On Build box · Codex subscription · account remote-main' });
    const slots = [{ slot: 'main', settingKey: 'OUROBOROS_MODEL', label: 'Main Model' }, { slot: 'light', settingKey: 'OUROBOROS_MODEL_LIGHT', label: 'Light Model' }];
    const usage = connectionUsage({ OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6', OUROBOROS_MODEL_LIGHT: 'openai::m' }, slots);
    const named = usage instanceof Map ? [...usage.keys()] : Object.keys(usage.used || usage);
    assert.ok(named.includes('openai') && !named.some((id) => id.startsWith('remote:')), 'a remote route names no key of this computer');
    const { homeAnswers } = await import('../modules/settings_home.js');
    assert.deepEqual(homeAnswers({ settings: { OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6', _meta: {} } }).models, { text: 'gpt-6', owner: false });
    assert.equal(homeAnswers({ settings: { OUROBOROS_ENGINE_CONNECTIONS: [{ name: 'vps' }], _meta: {} } }).engines.text, 'This computer and 1 server engine');
});

test('a remote role keeps that engine\'s own account through collect and a role page\'s Save body', () => {
    const settings = { OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6', OUROBOROS_MODEL_ACCOUNTS: { main: 'remote-main' } };
    const all = createModelRolesEditor({ hostId: 'remote-all', doc: () => null });
    all.load(settings, contract);
    assert.equal(all.collect().OUROBOROS_MODEL, 'claudexor@vps::codex=gpt-6');
    assert.deepEqual(all.collect().OUROBOROS_MODEL_ACCOUNTS, { main: 'remote-main' });
    all.destroy();
    const one = createModelRolesEditor({ hostId: 'remote-one', doc: () => null, only: { slot: 'main', index: 0 } });
    one.load(settings, contract);
    const entry = one.entry();
    assert.deepEqual([entry.value, entry.account], ['claudexor@vps::codex=gpt-6', 'remote-main']);
    assert.deepEqual(roleBody(settings, entry).OUROBOROS_MODEL_ACCOUNTS, { main: 'remote-main' });
    one.destroy();
});

test('an agent\'s saved row drops a PR-era engine, folder and nothing else', async () => {
    const { buildAvailableSubagentsSetting, validateAvailableSubagentsSetting } = await import('../modules/subagents_settings.js');
    const setting = { enabled: true, items: [{ subagent_id: 'r1', recommended_use: 'x', access: 'full',
        route: { kind: 'agent_session', target_id: 'codex=gpt-6', engine: 'vps', workspace: '/srv/project' } }] };
    assert.deepEqual(validateAvailableSubagentsSetting(setting), [], 'an older row is still read');
    assert.deepEqual(buildAvailableSubagentsSetting(setting).items[0].route, { kind: 'agent_session', target_id: 'codex=gpt-6' });
});

const REMOTE = [{ name: 'vps', label: 'Build box', state: 'connected', harnesses: ['codex'], sources: [
    { id: 'codex', label: 'Codex', credentialHarness: 'codex',
        models: [{ id: 'gpt-6-remote', label: 'GPT-6 remote', value: 'claudexor@vps::codex=gpt-6-remote' }] }] }];

test('a remote route suggests only that engine\'s models, never this computer\'s same-named source', async () => {
    const { remoteCatalogItems, routeModelSuggestions } = await import('../modules/route_editor_primitives.js');
    const local = { id: 'gpt-local-only', value: 'claudexor::codex=gpt-local-only' };
    const items = [local, ...remoteCatalogItems(REMOTE)];
    assert.deepEqual(remoteCatalogItems(REMOTE), [{ id: 'gpt-6-remote', value: 'claudexor@vps::codex=gpt-6-remote', label: 'GPT-6 remote' }]);
    assert.deepEqual(remoteCatalogItems([{ name: 'lab', state: 'offline' }]), [], 'an engine not connected lists nothing');
    assert.deepEqual(routeModelSuggestions({ kind: 'api_model', target_id: 'claudexor@vps::codex=' }, items), ['gpt-6-remote']);
    assert.deepEqual(routeModelSuggestions({ kind: 'api_model', target_id: 'claudexor::codex=' }, items), ['gpt-local-only']);
});

test('an agent\'s Engine field offers This Mac and each engine under the order sentence; its status names where it starts', async () => {
    const { availableSubagentRowMarkup } = await import('../modules/subagents_settings.js');
    const { rowStatus } = await import('../modules/subagent_status_primitives.js');
    const { computersFromSettings } = await import('../modules/computers.js');
    const computers = computersFromSettings({ OUROBOROS_NEW_SESSIONS_COMPUTER: '', OUROBOROS_SUBAGENT_COMPUTERS: '{"r1":"vps"}',
        OUROBOROS_ENGINE_TRUST: trustOf({ vps: 'store-vps' }), OUROBOROS_ENGINE_CONNECTIONS: [{ name: 'vps', label: 'build-box', ssh_host: 'b', trusted: true }] });
    const snapshot = { harnesses: [{ id: 'codex', enabled: true, status: 'ok', models: [] }], profiles: { profiles: [] } };
    const row = (id) => ({ subagent_id: id, recommended_use: 'x', access: 'full', route: { kind: 'agent_session', target_id: 'codex=' } });
    const html = availableSubagentRowMarkup(row('r1'), { snapshot, catalogKnown: true, accountsKnown: true, computers });
    const field = html.match(/<select[^>]*data-subagent-field="computer"[^>]*>([\s\S]*?)<\/select>/)[1];
    assert.deepEqual([...field.matchAll(/<option value="([^"]*)"/g)].map(([, value]) => value), ['', 'local', 'vps']);
    assert.match(field, /As in Settings · This computer/);
    assert.match(field, /<option value="vps" selected>/);
    assert.match(html, /Who decides where it runs: a request in chat first, then the agent, then Settings\./);
    assert.match(html, /Engine for Subagent/, 'the field is called Engine');
    assert.doesNotMatch(html, /data-subagent-field="workspace"/);
    assert.doesNotMatch(availableSubagentRowMarkup(row('r1'), { snapshot, catalogKnown: true }), /data-subagent-field="computer"/,
        'setup, which saves no computer, offers none');
    assert.match(rowStatus(row('r1'), { snapshot, catalogKnown: true, computers }).text, /^Starts on build-box · .*a request in chat may place it elsewhere$/);
    assert.notEqual(rowStatus(row('r2'), { snapshot, catalogKnown: true, computers }).label, 'Checked at start', 'MacBook Pro keeps the local verdict');
});

test('Engine sits under Source where an engine moves the row; away from This Mac it offers that engine\'s automatic account and no models of This Mac', async () => {
    const { availableSubagentRowMarkup } = await import('../modules/subagents_settings.js');
    const { computersFromSettings } = await import('../modules/computers.js');
    const computers = computersFromSettings({ OUROBOROS_SUBAGENT_COMPUTERS: '{"r1":"vps","r3":"old-box"}',
        OUROBOROS_ENGINE_TRUST: trustOf({ vps: 'store-vps' }), OUROBOROS_ENGINE_CONNECTIONS: [{ name: 'vps', label: 'build-box', ssh_host: 'b', trusted: true }] });
    const snapshot = { harnesses: [{ id: 'codex', display_name: 'Codex', status: 'ok', models: [{ id: 'gpt-mac-only' }] }],
        profiles: { harnessAccounts: [], profiles: [{ profile: { harness_id: 'codex', profile_id: 'mac-main', enabled: true }, status: { verification: 'passed' } }] } };
    const state = { snapshot, catalogKnown: true, accountsKnown: true, computers };
    const row = (id, route = { kind: 'agent_session', target_id: 'codex=gpt-6', credential_profile_id: 'mac-main' }) =>
        ({ subagent_id: id, recommended_use: 'x', ...(route.kind === 'agent_session' ? { access: 'full' } : {}), route });
    const away = availableSubagentRowMarkup(row('r1'), state);
    const at = (text) => away.indexOf(text);
    assert.ok(at('data-subagent-field="route"') < at('data-subagent-field="computer"') && at('data-subagent-field="computer"') < at('data-subagent-field="model"')
        && at('data-subagent-field="model"') < at('Account for Subagent'), 'Source, Engine, Model, Account');
    assert.doesNotMatch(away, /id="actor-r1-models-0"/, 'no model of This Mac is offered for build-box');
    assert.doesNotMatch(away, /data-subagent-field="account"/);
    assert.match(away, />Account <select[^>]*data-subagent-account-away[^>]*disabled><option value="" selected>automatic on build-box</);
    assert.match(away, /mac-main stays chosen for This computer; on build-box a session takes its automatic account\./);
    const here = availableSubagentRowMarkup(row('r2', { kind: 'agent_session', target_id: 'codex=gpt-6' }), state);
    assert.match(here, /id="actor-r2-models-0"/, 'This Mac keeps its own catalog');
    assert.match(here, /data-subagent-field="account"[\s\S]*mac-main/);
    assert.match(availableSubagentRowMarkup(row('r3'), state), /<option value="old-box" selected>old-box · no longer saved</,
        'an engine no longer saved stays chosen, so it can be taken away');
    assert.match(availableSubagentRowMarkup(row('r3'), { ...state, computers: computersFromSettings({ OUROBOROS_SUBAGENT_COMPUTERS: '{"r3":"old-box"}' }) }),
        /data-subagent-field="computer"/, 'with no engine left the field stays while the agent still names one');
    assert.match(availableSubagentRowMarkup(row('r1', { kind: 'api_model', target_id: 'claudexor::codex=gpt-6' }), state), /data-subagent-field="computer"/);
    assert.doesNotMatch(availableSubagentRowMarkup(row('r1', { kind: 'api_model', target_id: 'anthropic/claude-opus-5' }), state),
        /data-subagent-field="computer"/, 'a model paid by key runs from This Mac and has no Engine');
    const inherited = { ...state, computers: { ...computers, new_sessions: 'vps' } };
    for (const target of ['claudexor::codex=gpt-6 (local)', 'claudexor@vps::codex=gpt-6 (local)']) {
        for (const id of ['r1', 'r2']) {  // own engine, then just the default engine
            const local = availableSubagentRowMarkup(row(id, { kind: 'api_model', target_id: target, credential_profile_id: 'mac-main' }), inherited);
            assert.doesNotMatch(local, /data-subagent-field="(?:computer|account)"|data-subagent-account-away|Automatic rotation|Starts on|uses a session seat/, target);
        }
    }
    const similarSession = availableSubagentRowMarkup(row('r2', { kind: 'agent_session', target_id: 'codex=gpt-6-local' }), inherited);
    assert.match(similarSession, /data-subagent-account-away[^>]*disabled><option value="" selected>automatic on build-box/);
});

test('an agent away from This Mac is offered what its engine published for its source, and keeps a named model when nothing is', async () => {
    const { availableSubagentRowMarkup } = await import('../modules/subagents_settings.js');
    const { computersFromSettings } = await import('../modules/computers.js');
    const connections = [{ name: 'vps', label: 'Build box', ssh_host: 'b', trusted: true }];
    const computers = computersFromSettings({ OUROBOROS_SUBAGENT_COMPUTERS: '{"r1":"vps"}', OUROBOROS_ENGINE_TRUST: trustOf({ vps: 'store-vps' }),
        OUROBOROS_ENGINE_CONNECTIONS: connections });
    const snapshot = { harnesses: [{ id: 'codex', display_name: 'Codex', status: 'ok', models: [{ id: 'gpt-mac-only' }] }], profiles: { harnessAccounts: [], profiles: [] } };
    const base = { snapshot, catalogKnown: true, accountsKnown: true, computers, apiModels: [{ id: 'gpt-mac-only', value: 'claudexor::codex=gpt-mac-only' }] };
    const subscription = { subagent_id: 'r1', recommended_use: 'x', route: { kind: 'api_model', target_id: 'claudexor::codex=gpt-6-remote' } };
    const served = availableSubagentRowMarkup(subscription, { ...base, remoteEngines: REMOTE });
    assert.match(served, /id="actor-r1-models-0"[\s\S]*GPT-6 remote/, 'Build box\'s own Codex model');
    assert.doesNotMatch(served, /gpt-mac-only/, 'never This Mac\'s same-named source');
    assert.match(served, /<span class="ui-field-help" data-subagent-model-note hidden><\/span>/);
    const opaque = availableSubagentRowMarkup(subscription, { ...base, remoteEngines: [{ ...REMOTE[0],
        sources: [{ ...REMOTE[0].sources[0], models: [{ id: 'openai::opaque', label: 'Opaque fixture',
            value: 'claudexor@vps::codex=openai::opaque' }] }] }] });
    assert.match(opaque, /data-model-selection-value="claudexor::codex=openai::opaque"/);
    const unread = availableSubagentRowMarkup(subscription, base);
    assert.match(unread, /value="gpt-6-remote"/, 'the named model stays chosen');
    assert.doesNotMatch(unread, /id="actor-r1-models-0"/);
    assert.match(unread, /data-subagent-model-note>What Build box serves is not read yet; the named model is sent there as written\.</);
    assert.match(availableSubagentRowMarkup(subscription, { ...base, remoteEngines: [{ name: 'vps', label: 'Build box', state: 'offline' }] }),
        /data-subagent-model-note>Build box could not be read \(offline\); the named model is sent there as written\.</);
    const session = { subagent_id: 'r1', recommended_use: 'x', access: 'full', route: { kind: 'agent_session', target_id: 'codex=gpt-6-remote' } };
    const sessionHtml = availableSubagentRowMarkup(session, { ...base, remoteEngines: REMOTE });
    assert.doesNotMatch(sessionHtml, /id="actor-r1-models-0"/, 'an engine lists no session models');
    assert.match(sessionHtml, /Build box runs Codex and lists no models for its sessions; the named model is sent there as written\./);
    const legacy = { ...session, route: { ...session.route, engine: 'vps', credential_profile_id: 'box-main' } };
    const legacyHtml = availableSubagentRowMarkup(legacy, { ...base, computers: computersFromSettings({ OUROBOROS_ENGINE_TRUST: trustOf({ vps: 'store-vps' }), OUROBOROS_ENGINE_CONNECTIONS: connections }), remoteEngines: REMOTE });
    assert.match(legacyHtml, /<option value="vps" selected>/, 'a PR-era row still places where it was saved');
    assert.match(legacyHtml, /data-subagent-account-away[^>]*disabled><option value="" selected>box-main on Build box</);
    assert.match(legacyHtml, /box-main is the account Build box was given with this agent before; a session there asks it until Agents are saved again, then its automatic account\./);
});

test('an agent\'s page reads what its engines serve per Settings read; only the newest answer lands, and none is asked without an engine', async () => {
    const { readFieldEngines } = await import('../modules/agent_computer_field.js');
    const { computersFromSettings } = await import('../modules/computers.js');
    const settings = { OUROBOROS_ENGINE_TRUST: trustOf({ vps: 'store-vps' }),
        OUROBOROS_ENGINE_CONNECTIONS: [{ name: 'vps', label: 'Build box', ssh_host: 'b', trusted: true }] };
    const state = { computers: computersFromSettings(settings) };
    const answers = [];
    const read = () => new Promise((resolve) => answers.push(resolve));
    let painted = 0;
    readFieldEngines(state, settings, () => { painted += 1; }, read);
    readFieldEngines(state, settings, () => { painted += 1; }, read);
    answers[1](REMOTE);
    answers[0]([]);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(state.remoteEngines, REMOTE, 'the older answer arriving later is not adopted');
    assert.equal(painted, 1);
    const none = { computers: computersFromSettings({}), remoteEngines: REMOTE };
    readFieldEngines(none, {}, () => { painted += 1; }, read);
    assert.deepEqual(none.remoteEngines, []);
    assert.equal(answers.length, 2, 'no engine saved: nothing is asked');
});

test('remote pins come from that engine\'s roster, with disabled, unverified and unread said plainly', async () => {
    const { REMOTE_ROSTER_UNKNOWN, remoteProfileOptions, routeSupportsAccount } = await import('../modules/route_editor_primitives.js');
    const rostered = [{ ...REMOTE[0], accounts_state: 'ok', accounts: [
        { harness_id: 'codex', profile_id: 'remote-main', label: 'Remote main', enabled: true, verification: 'passed' },
        { harness_id: 'codex', profile_id: 'remote-spare', label: 'remote-spare', enabled: false, verification: 'not_run' }] }];
    assert.deepEqual(remoteProfileOptions(rostered, 'vps', 'codex', 'remote-main').map((option) => [option.value, option.label]), [
        ['', 'automatic on Build box'], ['remote-main', 'Remote main · remote-main'], ['remote-spare', 'remote-spare (disabled, not verified)']]);
    const unread = remoteProfileOptions([{ ...REMOTE[0], accounts_state: 'unread', accounts_code: 'accounts_unavailable' }], 'vps', 'codex', 'remote-main');
    assert.deepEqual(unread.at(-1), { value: REMOTE_ROSTER_UNKNOWN, disabled: true, label: 'Accounts on Build box could not be read (accounts_unavailable)' });
    assert.equal(remoteProfileOptions([], 'lab', 'codex', '').at(-1).label, 'Accounts on lab: check it in Settings › Claudexor engines');
    assert.ok(routeSupportsAccount({ kind: 'api_model', target_id: 'claudexor@vps::codex=m' }));
});

/* ---- Settings › Claudexor engines, mounted as the shell mounts it ------------------------------------- */

// A field's value starts as its `value` attribute, as a browser's does.
Object.defineProperty(NodeStub.prototype, 'value', { configurable: true,
    get() { return this.typed ?? this.attrs.value ?? ''; }, set(text) { this.typed = String(text); } });
const settle = async (rounds = 16) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const KEY = 'OUROBOROS_ENGINE_CONNECTIONS';
const TRUST = 'OUROBOROS_ENGINE_TRUST';
const POLICIES = 'OUROBOROS_ENGINE_SESSION_POLICIES';

/** The settings server with its computers: the document with each key's token, a 409 for a list that changed since its
 *  token was read, and the engine endpoints (`status`: GET /api/engine-connections, `null` = unreadable; `checks` and
 *  `catalogs` by name; `hosts` of ~/.ssh/config). No host is contacted by any of them; every request is recorded. */
function server(t, { rows = [], status = [], checks = {}, catalogs = {}, disconnect = { closed: true }, hosts = [], extra = {} } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const state = { calls: [], revision: 1, rows: structuredClone(rows), status: structuredClone(status), checks, catalogs, disconnect,
        answer: true, extra: { [TRUST]: '{}', [POLICIES]: '{}', ...structuredClone(extra) } };
    const documentNow = () => ({ OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6', OUROBOROS_CONNECTIONS: [], [KEY]: structuredClone(state.rows),
        ...state.extra,
        _meta: { connections: [], effects: { [KEY]: 'next_call', [TRUST]: 'next_call', [POLICIES]: 'next_call' },
            tokens: { [KEY]: `engines-${state.revision}`, [TRUST]: `trust-${state.revision}`, [POLICIES]: `policies-${state.revision}`, OUROBOROS_CONNECTIONS: 'list-1' },
            setup_contract: { modelSlots: [{ slot: 'main', settingKey: 'OUROBOROS_MODEL', label: 'Main Model' }] } } });
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0];
        const method = init.method || 'GET';
        const body = init.body ? JSON.parse(init.body) : null;
        state.calls.push({ method, path, body });
        if (path === '/api/settings' && method === 'GET') return response(documentNow());
        if (path === '/api/settings') {
            const { if_unchanged: wanted, ...changed } = body;
            if ((wanted?.[KEY] && wanted[KEY] !== `engines-${state.revision}`)
                || (wanted?.[TRUST] && wanted[TRUST] !== `trust-${state.revision}`)
                || (wanted?.[POLICIES] && wanted[POLICIES] !== `policies-${state.revision}`)) {
                return response({ saved: false, code: 'settings_changed_elsewhere', error: 'Changed on another device. Reload the current value before saving.' }, 409);
            }
            if (KEY in changed) state.rows = structuredClone(changed[KEY]);
            for (const [key, value] of Object.entries(changed)) if (key !== KEY) state.extra[key] = value;
            state.revision += 1;
            return response({ status: 'saved', saved: true, changes: Object.fromEntries(Object.keys(changed)
                .map((key) => [key, { withheld: 'structure', token: key === KEY ? `engines-${state.revision}` : `${key}-${state.revision}` }])) });
        }
        if (path === '/api/extensions') return response({ skills: [], live: { settings_sections: [] } });
        if (path === '/api/engine-connections/ssh-hosts') return response({ hosts });
        if (path === '/api/engine-connections') {
            return state.status === null ? response({ error: 'status unreadable' }, 500) : response({ connections: state.status, sessions: [], panic: [] });
        }
        const engine = path.match(/^\/api\/engine-connections\/([^/]+)\/(catalog|check|disconnect|test-session|preflight|install)$/);
        if (engine) {
            const [, name, act] = engine;
            if (act === 'preflight') return response((state.preflights || []).shift() || { name, ok: false, code: 'engine_install_unavailable',
                message: 'This computer\'s Claudexor has no command to install an engine on a server yet.' });
            if (act === 'install') {
                state.installs = [...(state.installs || []), JSON.parse(init?.body || '{}')];
                return response((state.installAnswers || []).shift() || { name, ok: false, code: 'install_failed', message: 'no answer set' });
            }
            if (act === 'test-session') {
                state.tests = [...(state.tests || []), JSON.parse(init?.body || '{}')];
                return response(state.testAnswer || { name, harness: 'codex', ok: true, state: 'succeeded', answer: 'READY', seconds: 4 });
            }
            if (act === 'catalog') return response({ state: 'offline', ...state.catalogs[decodeURIComponent(name)], name: decodeURIComponent(name) });
            if (act === 'check') {
                const result = state.checks[decodeURIComponent(name)] || { name, ok: false, code: 'remote_engine_not_running', message: 'No running engine' };
                if (result.ok) state.status = (state.status || []).map((row) => (row.name === name ? { ...row, observation: { state: 'connected' } } : row));
                return response(result);
            }
            return response({ name, ...state.disconnect });
        }
        throw new Error(`Unexpected request ${method} ${url}`);
    };
    env.document.createElement = (tag) => new Stub(tag);
    const container = new Stub('div');
    const beside = new Stub('div');  // the list the shell keeps under an opened page
    env.document.body.appendChild(beside);
    env.document.body.appendChild(container);
    const asked = [];
    const opened = [];
    const ctx = { readSettings, openSettings: (path) => { opened.push(path); return true; },
        ask: async (question) => { asked.push(question); return state.answer; } };
    const mount = async (path, into = container) => {
        const handle = await settingsPageFor(path).mount(into, { path, row: '', ctx });
        globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path } });
        await settle();
        return handle;
    };
    const posts = () => state.calls.filter((call) => call.method === 'POST' && call.path === '/api/settings').map((call) => call.body);
    const click = async (selector, into = container) => { await into.fire('click', { target: into.querySelector(selector) }); await settle(); };
    const type = async (field, text) => {
        const input = container.querySelector(`[data-engine-field="${field}"]`);
        input.value = text;
        await container.fire('input', { target: input });
    };
    return { state, container, beside, asked, opened, mount, posts, click, type,
        find: (selector) => container.querySelector(selector), text: (selector) => container.querySelector(selector)?.textContent || '' };
}
const contacted = (world) => world.state.calls.filter((call) => /\/(check|disconnect)$/.test(call.path));

test('the Claudexor engines card: This Mac, a head per engine from what this Mac observed, Soon rows, contacts no host; the strip writes the default', async (t) => {
    const world = server(t, {
        rows: [{ name: 'vps', label: 'build-box', ssh_host: 'build-box', trusted: true }, { name: 'lab', ssh_host: 'lab', enabled: false, trusted: true }],
        status: [{ name: 'vps', observation: { state: 'connected', engine_version: '6.3.0', sessions: 'fit' }, owed_stops: { runs: 0, starts: 0 } },
            { name: 'lab', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } },
            { name: 'old-box', removed: true, observation: { state: 'removed' }, owed_stops: { runs: 1, starts: 0 } }],
        catalogs: { vps: CATALOG }, extra: { [TRUST]: trustOf({ vps: 'store-vps', lab: 'store-lab' }) } });
    const list = await world.mount('engines');
    const rows = world.find('[data-engine-rows]');
    assert.match(rows.children[0].textContent, /This computer.*Built-in · Not checked yet/s, 'no Ready the local engine never said');
    assert.deepEqual(rows.querySelectorAll('[data-engine-soon]').map((node) => node.textContent.replace(/\s+/g, ' ').trim()),
        ['Claudexor appSoonAnother engine on this computer, with its own sign-ins', 'Your other OuroborosSoonIts engine, over your link in Circles']);
    assert.equal(rows.querySelectorAll('[data-engine-soon] [data-open-path]').length, 0, 'a Soon row opens nothing');
    assert.deepEqual(rows.querySelectorAll('[data-engine-name]').map((head) => head.dataset.openPath), ['engines/vps', 'engines/lab']);
    assert.match(rows.querySelectorAll('[data-engine-name]')[0].textContent, /build-box.*Ready · accounts for Claude Code and Codex/s);
    assert.match(rows.querySelectorAll('[data-engine-name]')[1].textContent, /Off: takes no new sessions/);
    assert.match(world.text('[data-engine-owed]'), /old-box, which is no longer saved/);
    assert.deepEqual(contacted(world), [], 'drawing the card checks no computer');
    assert.match(world.text('[data-computers-lead]'), /An engine runs Claude Code, Codex, Cursor and subscription models with the sign-ins of its own computer\. Models paid by key \(OpenRouter\) use no engine: Ouroboros calls them from MacBook Pro\./);
    assert.match(world.text('[data-computers]'), /Engines.*Add engine/s);
    assert.match(world.text('[data-computers-default]'), /Default engine for agents.*Who decides where it runs: a request in chat first, then the agent, then Settings\./s);
    const strip = world.find('[data-computers-default]');
    assert.deepEqual(strip.querySelectorAll('[data-computer-default]').map((node) => [node.dataset.computerDefault, node.getAttribute('aria-checked')]),
        [['local', 'true'], ['vps', 'false'], ['lab', 'false']]);
    await world.click('[data-computer-default="vps"]');  // the page's own press
    assert.deepEqual(world.posts().at(-1), { OUROBOROS_NEW_SESSIONS_COMPUTER: 'vps' });
    list.unmount();
});

test('Ready is said only for an engine that would take a session: This Mac from its own read, a server past its tunnel', async () => {
    const { localEngineWords } = await import('../modules/settings_computers.js');
    const { engineRowFacts, computerHeads } = await import('../modules/settings_engine_connections.js');
    assert.equal(localEngineWords(null), 'Built-in · Not checked yet');
    assert.equal(localEngineWords({ daemon: { state: 'running' } }, { asked: true }), 'Built-in · Ready');
    assert.equal(localEngineWords({ daemon: { state: 'running', servingMode: 'recovery_only' } }, { asked: true }), 'Built-in · Recovery only');
    assert.equal(localEngineWords({ daemon: { state: 'stale' } }, { asked: true }), 'Built-in · Not running');
    assert.equal(localEngineWords({ daemon: { state: 'not_provisioned' } }, { asked: true }), 'Built-in · Not set up');
    assert.equal(localEngineWords({ daemon: { state: 'unreachable' } }, { asked: true }), 'Built-in · Status unknown');
    assert.equal(localEngineWords({ daemon: { state: 'running', runtime: { state: 'error' } } }, { asked: true }), 'Built-in · Needs repair');
    assert.equal(engineRowFacts({ check: { ok: true, deadline: true } }).label, 'Ready');
    assert.equal(engineRowFacts({ check: { ok: true, deadline: false } }).label, 'Takes no sessions');
    assert.equal(engineRowFacts({ check: { ok: true, deadline: true, user_mismatch: true } }).label, 'Takes no sessions');
    const weak = { ok: true, deadline: true, deadline_boundary: 'marker', deadline_code: 'remote_engine_boundary_weak', engine_version: '6.4.0' };
    assert.equal(engineRowFacts({ check: weak }).label, 'Takes no sessions', 'a marker-only stop is refused by the backend, so never Ready');
    assert.match(engineRowFacts({ check: weak }).meta, /Stops marked processes only/);
    const { checkSteps, mayConnect } = await import('../modules/settings_engine_connections.js');
    const engineStep = checkSteps(weak, null, { name: 'vps' }).find((step) => step.key === 'engine');
    assert.equal(engineStep.status, 'Stops marked processes only');
    assert.match(engineStep.meta, /only the processes marked as a session's.*cgroup boundary/s);
    assert.doesNotMatch(`${engineStep.meta} ${engineStep.next}`, /daemon stop|systemd-run|claudexord/, 'no stop or default start over a running engine');
    assert.match(engineStep.meta, /your own dedicated, idle engine.*Delegate=yes in its own service.*wait for it to exit.*same engine home.*do not manage/s);
    assert.equal(engineStep.next, "Check the engine's service on vps; do not start a second copy.");
    assert.equal(mayConnect(weak, true, true), false, 'Add engine stays closed for it');
    assert.equal(mayConnect({ ...weak, deadline_boundary: 'cgroup', deadline_code: '' }, true, true), true);
    const settings = { [TRUST]: trustOf({ vps: 'store-vps' }), OUROBOROS_ENGINE_CONNECTIONS: [{ name: 'vps', ssh_host: 'vps', trusted: true }] };
    const head = (observation) => computerHeads(settings, [{ name: 'vps', observation, owed_stops: { runs: 0, starts: 0 } }])[0];
    assert.match(head({ state: 'connected', transport_uid: 1000, engine_owner_uid: 1000, sessions: 'fit' }).meta, /^Ready/);
    assert.equal(head({ state: 'connected', transport_uid: 1000, engine_owner_uid: 1000, sessions: 'unchecked' }).meta, 'Connected',
        'a tunnel no Check judged is not Ready');
    assert.equal(head({ state: 'connected', sessions: 'refused' }).chip?.text, 'Takes no sessions');
    assert.equal(engineRowFacts({ enabled: false, observation: { state: 'connected', sessions: 'fit' } }).label, 'Off');
    assert.equal(engineRowFacts({ enabled: false, check: { ok: true, deadline: true } }).label, 'Off', 'Off is never Ready');
    const wrongUser = head({ state: 'connected', transport_uid: 1000, engine_owner_uid: 1001 });
    assert.doesNotMatch(wrongUser.meta, /Ready/);
    assert.equal(wrongUser.chip?.text, 'Takes no sessions');
});

test('Add computer: hosts from ~/.ssh/config, Check saves it untrusted and checks it, an old engine is refused, Connect only once trusted', async (t) => {
    const world = server(t, { rows: [], status: [], hosts: ['build-box', 'lab-gpu'],
        checks: { 'build-box': { name: 'build-box', ok: true, engine_version: '5.0.0', deadline: false, store: 'store-bb', target: { user: 'ouroboros', hostname: '10.0.0.7', principal: WHO }, harnesses: ['codex'], model_sources: [] } },
        catalogs: { 'build-box': CATALOG } });
    const list = await world.mount('engines', world.beside);
    const page = await world.mount('engines/new');
    assert.match(world.text('[data-engine-form]'), /This computer must already connect to it over SSH: a host from ~\/\.ssh\/config or user@host\./);
    assert.match(world.find('[data-engine-form]').textContent, /build-box.*lab-gpu/s, 'the suggestions are the config\'s hosts');
    await world.click('[data-engine-add]');
    assert.match(world.text('[data-editor-result]'), /^Not checked\./);
    assert.equal(world.posts().length, 0);
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    assert.deepEqual(world.posts()[0][KEY], [{ name: 'build-box', label: 'build-box', ssh_host: 'build-box', trusted: false }],
        'saved untrusted: nothing starts there yet');
    assert.deepEqual(contacted(world).map((call) => call.path), ['/api/engine-connections/build-box/check']);
    assert.match(world.text('[data-computer-steps]'), /Cannot keep a deadline/);
    assert.match(world.text('[data-computer-steps]'), /Run (`|&#96;)claudexor update(`|&#96;) on build-box, then Check again\./);
    assert.match(world.text('[data-computer-consent]'), /What a session there receives.*for example \.env.*BIBLE and DESIGN.*Main, a room(&#39;|')s or a work(&#39;|')s own model and the roles that follow Main send there only what you confirm when you choose them; this trust covers agents(&#39;|') sessions\..*I trust build-box with this/s);
    const trust = world.find('[data-computer-trust]');
    trust.checked = true;
    await world.container.fire('change', { target: trust });
    assert.equal(world.find('[data-computer-connect]').disabled, true, 'an engine that cannot keep a deadline is never connected');
    // Updated there and checked again: now it may connect, and Connect writes it trusted and accepting new sessions.
    world.state.checks['build-box'] = { name: 'build-box', ok: true, engine_version: '6.3.0', deadline: true, store: 'store-bb',
        target: { user: 'ouroboros', hostname: '10.0.0.7', principal: WHO }, harnesses: CATALOG.harnesses };
    await world.click('[data-engine-add]');
    assert.match(world.text('[data-computer-steps]'), /Can keep a deadline/);
    world.find('[data-computer-trust]').checked = true;
    await world.container.fire('change', { target: world.find('[data-computer-trust]') });
    // A test session first: one tiny session there, spending that account's quota; Connect opens once it answered.
    assert.equal(world.find('[data-computer-connect]').disabled, true, 'Connect waits for the test session');
    assert.match(world.text('[data-computer-test-run]'), /^Run a test session · Claude Code$/);  // the first signed in there
    const pick = world.find('[data-computer-test-harness]');
    pick.value = 'codex';
    pick.selectedOptions = [{ value: 'codex', textContent: 'Codex' }];
    await world.container.fire('change', { target: pick });
    assert.equal(world.text('[data-computer-test-run]'), 'Run a test session · Codex');
    assert.match(world.text('[data-computer-consent]'), /Uses that account(&#39;|')s quota\. Add engine opens once it has answered\./);
    assert.match(world.text('[data-computer-recipient]'), /^build-box \(ouroboros@10\.0\.0\.7\) · engine store …ore-bb\. Your trust is bound to this engine/, 'the recipient, as Check proved it');
    world.state.testAnswer = { name: 'build-box', harness: 'codex', ok: false, code: 'test_session_no_answer', message: 'The test session ended failed without an answer.' };
    await world.click('[data-computer-test-run]');
    assert.equal(world.text('[data-computer-test-result]'), 'The test session ended failed without an answer.');
    assert.equal(world.find('[data-computer-connect]').disabled, true, 'no answer, no Connect');
    world.state.testAnswer = null;
    await world.click('[data-computer-test-run]');
    assert.deepEqual(world.state.tests.at(-1), { harness: 'codex', trusted: true, store: 'store-bb', principal: WHO }, 'the chosen agent, the trust with the request, bound to what its check proved');
    assert.equal(world.text('[data-computer-test-result]'), 'Answered “READY” in 4 s.');
    assert.equal(world.find('[data-computer-connect]').disabled, false);
    await world.click('[data-computer-connect]');
    assert.equal(world.posts().length, 2, 'one draft write and one guarded trust write');
    assert.deepEqual(world.posts().at(-1), {
        [KEY]: [{ name: 'build-box', label: 'build-box', ssh_host: 'build-box', trusted: true }],
        [TRUST]: JSON.stringify({ 'build-box': { store: 'store-bb', principal: WHO } }), if_unchanged: { [KEY]: 'engines-2', [TRUST]: 'trust-2' },
    }, 'the row and the checked store land together');
    assert.deepEqual(world.opened, ['engines']);
    assert.equal(world.beside.querySelector('[data-engine-result]').textContent, 'Added build-box.');
    page.unmount();
    list.unmount();
});

test('a computer\'s page: Check reads it and its accounts, an edit sets Check aside, Save writes what changed, Accepts new sessions acts at once', async (t) => {
    const world = server(t, {
        rows: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true, workspaces: ['/srv/kept'] }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        checks: { vps: { name: 'vps', ok: true, engine_version: '6.3.0', deadline: true, store: 'f11dacf1-5052', harnesses: ['codex'], model_sources: ['codex'] } },
        catalogs: { vps: CATALOG }, extra: { [TRUST]: trustOf({ vps: 'f11dacf1-5052' }) } });
    const page = await world.mount('engines/vps');
    assert.equal(world.find('[data-engine-field="ssh_host"]').value, 'ouroboros@vds');
    assert.equal(world.text('[data-engine-status]'), 'Not connected');
    assert.match(world.text('[data-computer-use]'), /Accepts new sessions.*Off: nothing new starts on build-box, even where it is chosen\. Running sessions finish\./s);
    assert.equal(world.find('[data-computer-consent]').hidden, true, 'a trusted computer asks no consent again');
    assert.deepEqual(contacted(world), [], 'opening the page checks nothing');
    await world.click('[data-engine-check]');
    assert.deepEqual(contacted(world).map((call) => `${call.method} ${call.path}`), ['POST /api/engine-connections/vps/check']);
    assert.equal(world.text('[data-engine-status]'), 'Ready');
    assert.match(world.text('[data-engine-meta]'), /engine 6\.3\.0 · store …1-5052/);
    assert.match(world.text('[data-computer-accounts]'), /Claude Code.*Max.*Account listed.*Codex.*Pro.*Account listed.*Cursor.*Sign in on build-box to use it there.*No account/s);
    assert.equal(world.text('[data-computer-accounts]').includes('harness inspect codex'), false, 'a partially signed saved page is told nothing new');

    await world.type('remote_root', '/srv/runs');
    assert.equal(world.text('[data-engine-status]'), 'Unsaved changes');
    assert.equal(world.find('[data-engine-check]').disabled, true, 'a check speaks for the saved computer, never the typed fields');
    await world.click('[data-editor-save]');
    assert.deepEqual(world.posts().at(-1)[KEY], [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true,
        workspaces: ['/srv/kept'], remote_root: '/srv/runs' }], 'what the form does not show is kept as stored');
    assert.equal(world.text('[data-editor-result]'), 'Saved · applies from the next model call');

    // Changed on another device since this form read it: shown, never written over.
    world.state.rows = [{ name: 'vps', label: 'build-box', ssh_host: 'other@vds', trusted: true }];
    world.state.revision += 1;
    await world.type('label', 'Renamed box');
    const before = world.posts().length;
    await world.click('[data-editor-save]');
    assert.equal(world.posts().length, before);
    assert.equal(world.text('[data-editor-result]'), 'Changed on another device. This is the current value.');
    assert.equal(world.find('[data-engine-field="ssh_host"]').value, 'other@vds');

    const accepts = world.find('[data-engine-accepts]');
    accepts.checked = false;
    await world.container.fire('change', { target: accepts });
    await settle();
    assert.deepEqual(world.posts().at(-1)[KEY], [{ name: 'vps', label: 'build-box', ssh_host: 'other@vds', trusted: true, enabled: false }]);
    assert.equal(world.text('[data-editor-result]'), 'Takes no new sessions · applies from the next model call');
    page.unmount();
});

test('a saved engine needs a proved recipient; unread accounts do not waive a probe', async (t) => {
    const world = server(t, { rows: [{ name: 'vps', label: 'build-box', ssh_host: 'b', trusted: false }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        checks: { vps: { name: 'vps', ok: true, engine_version: '6.4.0', deadline: true, store: 'store-model',
            target: { user: 'fixture', hostname: 'box.invalid', principal: WHO }, harnesses: [], model_sources: ['fixture-source'] } },
        catalogs: { vps: { state: 'connected', harnesses: [], accounts_state: 'unread' } } });
    const page = await world.mount('engines/vps');
    assert.match(world.text('[data-engine-lead]'), /saved but needs your trust/);
    assert.equal(world.find('[data-computer-trust]'), null, 'there is no recipient to trust yet');
    await world.click('[data-engine-check]');
    const approve = async () => {
        const trust = world.find('[data-computer-trust]');
        trust.checked = true;
        await world.container.fire('change', { target: trust });
    };
    await approve();
    assert.equal(world.find('[data-computer-connect]').disabled, true);
    assert.match(world.text('[data-consent-note]'), /No test session was verified; Check again/);
    assert.equal(world.posts().length, 0);
    world.state.catalogs.vps = { state: 'connected', sources: [{ id: 'fixture-source' }], harnesses: [], accounts_state: 'ok', accounts: [] };
    await world.click('[data-engine-check]');
    await approve();
    assert.equal(world.find('[data-computer-connect]').disabled, false);
    assert.match(world.text('[data-consent-note]'), /No test session was run/);
    // The saved page reads the same empty roster: the next step is said once, and escaped as text.
    assert.match(world.text('[data-computer-accounts]'), /No agent there\./);
    assert.match(world.text('[data-computer-accounts]'), /On build-box, open the Claudexor bin directory/);
    assert.ok(world.text('[data-computer-accounts]').includes('./claudexor harness install codex --yes'));
    assert.equal((world.text('[data-computer-accounts]').match(/harness inspect codex/g) || []).length, 1, 'the page says it once');
    assert.equal(world.find('[data-computer-test-run]'), null);
    page.unmount();
});

test('a source whose model list could not be read stops no signed-in agent\'s probe', async (t) => {
    const world = server(t, { rows: [{ name: 'vps', label: 'build-box', ssh_host: 'b', trusted: false }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        checks: { vps: { name: 'vps', ok: true, engine_version: '6.4.0', deadline: true, store: 'store-sub',
            target: { user: 'fixture', hostname: 'box.invalid', principal: WHO }, harnesses: ['claude'], model_sources: ['claude', 'openai-compat'] } },
        catalogs: { vps: { name: 'vps', state: 'connected', sources: [], harnesses: ['claude'], accounts_state: 'ok',
            accounts: [{ harness_id: 'claude', profile_id: 'max', label: 'Max', enabled: true, verification: 'passed' }],
            errors: [{ source: 'openai-compat', code: 'provider_refused', message: 'its model list could not be read' }] } } });
    const page = await world.mount('engines/vps');
    await world.click('[data-engine-check]');
    const trust = world.find('[data-computer-trust]');
    trust.checked = true;
    await world.container.fire('change', { target: trust });
    assert.match(world.text('[data-computer-test-run]'), /^Run a test session · Claude Code$/,
        'the signed-in agent stays testable although another source\'s model list could not be read');
    assert.doesNotMatch(world.text('[data-consent-note]'), /catalog could not be confirmed/);
    assert.equal(world.find('[data-computer-connect]').disabled, true, 'Connect still waits for the probe to answer');
    world.state.testAnswer = { name: 'vps', harness: 'claude', ok: true, state: 'succeeded', answer: 'READY', seconds: 4 };
    await world.click('[data-computer-test-run]');
    assert.equal(world.text('[data-computer-test-result]'), 'Answered “READY” in 4 s.');
    assert.equal(world.find('[data-computer-connect]').disabled, false, 'the subscription answered; Connect opens');
    page.unmount();
});

test('a computer\'s status that cannot be read is "Status unknown", and a Disconnect this Mac cannot confirm is said so', async (t) => {
    const world = server(t, { rows: [{ name: 'vps', ssh_host: 'ouroboros@vds', trusted: true }], status: null, disconnect: { closed: null } });
    const page = await world.mount('engines/vps');
    assert.equal(world.text('[data-engine-status]'), 'Status unknown');
    assert.equal(world.find('[data-engine-status]').dataset.tone, 'warn');
    assert.match(world.text('[data-engine-owed]'), /could not be read/, 'whether a stop is owed is unknown too, never "none"');
    await world.click('[data-engine-disconnect]');
    const sessionNote = ' Disconnect sends no stop request to the remote engine or its sessions. '
        + 'Check the work card for the last known session status.';
    assert.equal(world.text('[data-editor-result]'), `Could not confirm that the local tunnel closed. Try Disconnect again.${sessionNote}`);
    assert.equal(world.text('[data-engine-status]'), 'Stop unconfirmed');
    world.state.disconnect = { closed: false };
    await world.click('[data-engine-disconnect]');
    assert.equal(world.text('[data-editor-result]'), `No local tunnel was open.${sessionNote}`);
    page.unmount();
});

test('Remove asks first, says the stops still owed there, and writes the computer out of the list only when confirmed', async (t) => {
    const world = server(t, { rows: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true }, { name: 'lab', ssh_host: 'lab' }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 1, starts: 0 } }] });
    const page = await world.mount('engines/vps');
    assert.match(world.text('[data-engine-owed]'), /^Emergency Stop: 1 run is not yet confirmed stopped on this computer/);
    world.state.answer = false;
    await world.click('[data-editor-remove]');
    assert.equal(world.posts().length, 0, 'declined: nothing is written');
    assert.equal(world.asked[0].title, 'Remove build-box?');
    assert.match(world.asked[0].body, /Sessions already running there continue/);
    assert.match(world.asked[0].body, /1 run is not yet confirmed stopped on this computer.*removing it leaves those stops undelivered/s);
    world.state.answer = true;
    await world.click('[data-editor-remove]');
    assert.deepEqual(world.posts().at(-1)[KEY], [{ name: 'lab', ssh_host: 'lab' }]);
    assert.deepEqual(world.opened, ['engines']);
    page.unmount();
});

test('a computer that takes no remote session says why: update, a Linux server, or an engine outside its contract', () => {
    const old = deadlineWords({ deadline: false, deadline_code: 'remote_engine_cannot_keep_deadline' }, 'Claudexor 6.3.0', 'build-box');
    assert.equal(old.status, 'Cannot keep a deadline');
    assert.match(old.meta, /Run `claudexor update` on build-box/);
    const mac = deadlineWords({ deadline: false, deadline_code: 'remote_engine_platform_unsupported' }, 'Claudexor 6.4.0', 'mini');
    assert.equal(mac.status, 'Not a Linux server');
    assert.doesNotMatch(mac.meta + mac.next, /claudexor update/, 'updating would not help there');
    const odd = deadlineWords({ deadline: false, deadline_code: 'remote_engine_deadline_contract_mismatch' }, 'Claudexor 6.4.0', 'vps');
    assert.equal(odd.status, 'Answers outside its contract');
    assert.match(odd.meta, /stop grace outside 1–30 s/);
    assert.match(odd.next, /report it to Claudexor/);
    const steps = checkSteps({ ok: true, deadline: false, deadline_code: 'remote_engine_platform_unsupported',
        engine_version: '6.4.0' }, null, { name: 'mini' });
    assert.equal(steps.find((step) => step.key === 'engine').status, 'Not a Linux server');
});

test('Settings adopts this computer\'s name from the engine listing before any room state arrives', () => {
    const answer = { connections: [], sessions: [], panic: [], this_computer: 'Studio' };
    assert.equal(adoptListing(answer), answer);
    assert.equal(MAC_NAME, 'Studio');
    assert.equal(THIS_COMPUTER, 'This computer', 'the built-in engine keeps its name; the computer is said by its own');
    adoptListing({ connections: [] });  // an answer without it keeps the adopted name
    assert.equal(MAC_NAME, 'Studio');
    adoptThisComputer('MacBook Pro');
});

test('the test session says what became of its copy on that computer', async () => {
    const { testSessionWords } = await import('../modules/computer_test_session.js');
    assert.equal(testSessionWords({ ok: true, answer: 'READY', seconds: 7.4, host_copy: 'removed' }).text,
        'Answered “READY” in 7 s. Its copy there was removed.');
    assert.equal(testSessionWords({ ok: false, message: 'No answer within 150 s; its deadline stops it there by itself.', host_copy: 'kept',
        host_copy_path: '/home/ouroboros/ouroboros-runs/inst/test-1' }).text,
    'No answer within 150 s; its deadline stops it there by itself. Its copy stays there at /home/ouroboros/ouroboros-runs/inst/test-1.');
    assert.equal(testSessionWords({ ok: false, code: 'remote_engine_untrusted', host_copy: 'none' }).text, 'remote_engine_untrusted');
});


// The server's SSH host keys as `claudexor remote preflight` names them: by type and fingerprint, never a raw key.
const KEYS = [{ type: 'ssh-ed25519', fingerprint: 'SHA256:4Xk2' }];

test('a saved engine reopens its install and trust steps without transferring consent or a probe across identities', async (t) => {
    const row = { name: 'vps', label: 'Build box', ssh_host: 'old-box', trusted: true };
    const check = (store, hostname, principal = WHO) => ({ name: 'vps', ok: true, deadline: true, store,
        target: { user: 'fixture', hostname, principal }, harnesses: CATALOG.harnesses });
    const world = server(t, { rows: [row], extra: { [TRUST]: trustOf({ vps: 'store-old', another: 'store-keep' }) },
        status: [{ name: 'vps', observation: { state: 'offline' } }], checks: { vps: check('store-old', 'old.invalid') },
        catalogs: { vps: CATALOG } });
    const approve = async () => {
        const trust = world.find('[data-computer-trust]');
        trust.checked = true;
        await world.container.fire('change', { target: trust });
    };
    const choose = async (value, label) => {
        const picker = world.find('[data-computer-test-harness]');
        picker.value = value;
        picker.selectedOptions = [{ value, textContent: label }];
        await world.container.fire('change', { target: picker });
    };
    const page = await world.mount('engines/vps');
    await world.type('label', 'Renamed box');
    await world.click('[data-editor-save]');
    assert.equal(world.state.rows[0].trusted, true);
    assert.equal(world.state.extra[TRUST], trustOf({ vps: 'store-old', another: 'store-keep' }));
    assert.equal(contacted(world).length, 0, 'rename asks no server');
    await world.type('ssh_host', 'new-box');
    await world.click('[data-editor-save]');
    assert.equal(world.state.rows[0].ssh_host, 'new-box');
    assert.equal(world.posts().at(-1)[KEY][0].trusted, false, 'the new destination carries no old authority');
    page.unmount();

    const back = await world.mount('engines/vps');
    const digest = `sha256:${'a'.repeat(64)}`;
    world.state.checks.vps = { name: 'vps', ok: false, code: 'remote_engine_not_running' };
    world.state.preflights = [{ name: 'vps', ok: true, state: 'empty', destination: 'new-box', digest,
        server: { hostname: 'new.invalid', user: 'fixture', hostKeys: KEYS }, install: { version: '6.4.0', sudo: false } },
    { name: 'vps', ok: true, state: 'installed', destination: 'new-box', runtime: { version: '6.4.0' },
        after_unknown: true, read_back: 'unproven' }];
    world.state.installAnswers = [{ name: 'vps', ok: false, code: 'install_outcome_unknown' }];
    await world.click('[data-engine-check]');
    assert.ok(world.find('[data-engine-install]'), 'the saved page offers the same explicit install');
    await world.click('[data-engine-install]');
    assert.equal(world.find('[data-engine-install]'), null);
    await world.click('[data-engine-preflight]');
    assert.equal(world.state.installs.length, 1);
    assert.match(world.text('[data-engine-install-card]'), /outcome stays unknown/);
    world.state.checks.vps = check('fixture-store-one', 'new.invalid');
    await world.click('[data-engine-recheck]');
    await approve();
    await choose('codex', 'Codex');
    world.state.testAnswer = { name: 'vps', harness: 'claude', ok: true, state: 'succeeded', answer: 'READY' };
    await world.click('[data-computer-test-run]');
    assert.equal(world.find('[data-computer-connect]').disabled, true, 'a different agent did not answer this probe');
    world.state.testAnswer = { name: 'vps', harness: 'codex', ok: true, state: 'succeeded', answer: 'READY' };
    await world.click('[data-computer-test-run]');
    assert.equal(world.find('[data-computer-connect]').disabled, false);
    await choose('claude', 'Claude Code');
    assert.equal(world.find('[data-computer-connect]').disabled, true);
    assert.doesNotMatch(world.text('[data-computer-test-result]'), /Answered/);
    await choose('codex', 'Codex');
    await world.click('[data-computer-test-run]');
    await world.click('[data-computer-connect]');
    assert.deepEqual(JSON.parse(world.posts().at(-1)[TRUST]).vps, { store: 'fixture-store-one', principal: WHO });
    assert.deepEqual(JSON.parse(world.posts().at(-1)[TRUST]).another, { store: 'store-keep', principal: WHO });
    world.state.checks.vps = check('fixture-store-two', 'new.invalid');
    await world.click('[data-engine-check]');
    assert.match(world.text('[data-engine-lead]'), /different engine store/);
    assert.equal(Boolean(world.find('[data-computer-trust]').checked), false);
    assert.equal(world.find('[data-computer-connect]').disabled, true);
    assert.doesNotMatch(world.text('[data-computer-test-result]'), /Answered/);
    assert.deepEqual(JSON.parse(world.state.extra[TRUST]).vps, { store: 'fixture-store-one', principal: WHO },
        'Check did not renew the consent');
    world.state.checks.vps = check('fixture-store-one', 'new.invalid', 'SHA256:fixture-host-key/0');
    await world.click('[data-engine-check]');
    assert.match(world.text('[data-engine-lead]'), /another computer or SSH login/, 'the same store reached as another login is not the engine trusted');
    assert.equal(world.find('[data-computer-connect]').disabled, true);
    assert.deepEqual(JSON.parse(world.state.extra[TRUST]).vps, { store: 'fixture-store-one', principal: WHO });
    back.unmount();
});

test('an empty server: Claudexor\'s own preflight is shown, Install sends only that digest, a change reads again', async (t) => {
    const D1 = `sha256:${'a'.repeat(64)}`;
    const D2 = `sha256:${'b'.repeat(64)}`;
    const empty = (digest) => ({ name: 'build-box', ok: true, state: 'empty', destination: 'build-box', digest,
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000, home: '/home/ouro', target: 'linux-x64', hostKeys: KEYS },
        install: { version: '6.4.0', buildSha: 'abc1234def5678', archiveSha256: 'f'.repeat(64), root: '/home/ouro/.claudexor', sudo: false } });
    const world = server(t, { rows: [], status: [] });
    world.state.preflights = [empty(D1), empty(D2)];
    world.state.installAnswers = [{ name: 'build-box', ok: false, code: 'preflight_changed', message: 'The server changed since it was checked.' },
        { name: 'build-box', ok: true, outcome: 'installed', destination: 'build-box', server: empty(D2).server, runtime: { version: '6.4.0' },
            check: { name: 'build-box', ok: true, engine_version: '6.4.0', deadline: true, store: 'store-new' } }];
    const page = await world.mount('engines/new');
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    const card = world.text('[data-engine-install-card]');
    for (const fact of [/Address\s*build-box/, /Machine\s*build\.invalid · linux-x64/, /Host key\s*ssh-ed25519 SHA256:4Xk2/,
        /System user\s*ouro \(uid 1000\) · home \/home\/ouro/, /Installs\s*Claudexor 6\.4\.0 \(build abc1234def56\), signed release/,
        /Into\s*\/home\/ouro\/\.claudexor, as that user, without administrator rights \(no sudo\)/]) {
        assert.match(card, fact, 'the real address, machine, system user and version are shown before any install');
    }
    assert.equal((world.state.installs || []).length, 0, 'reading what an install would be installs nothing');
    await world.click('[data-engine-install]');
    assert.deepEqual(world.state.installs.at(-1), { confirm: true, digest: D1 }, 'the press names the digest shown');
    assert.match(world.text('[data-install-outcome]'), /The server changed since it was checked\./);
    assert.equal(world.find('[data-engine-install]'), null, 'no Install on a spent digest');
    const reads = () => world.state.calls.filter((call) => call.path.endsWith('/preflight')).length;
    assert.equal(reads(), 1, 'a refusal reads nothing on its own');
    await world.click('[data-engine-preflight]');
    assert.equal(reads(), 2, 'Check again is the read-only preflight');
    await world.click('[data-engine-install]');
    assert.deepEqual(world.state.installs.at(-1), { confirm: true, digest: D2 }, 'a changed server is read again, never confirmed by the old digest');
    assert.match(world.text('[data-computer-steps]'), /Can keep a deadline/, 'installed, then checked again');
    page.unmount();
});

test('an empty preflight without the machine, its host keys, user or version offers no Install', async () => {
    const { installHtml } = await import('../modules/engine_install_card.js');
    const full = { ok: true, state: 'empty', destination: 'box', digest: `sha256:${'a'.repeat(64)}`,
        server: { hostname: 'h', user: 'u', uid: 1, hostKeys: KEYS }, install: { version: '6.4.0', sudo: false } };
    assert.match(installHtml(full, 'box'), /data-engine-install/);
    for (const hole of [{ server: { user: 'u', hostKeys: KEYS } }, { server: { hostname: 'h', hostKeys: KEYS } },
        { server: { hostname: 'h', user: 'u', uid: 1, hostKeys: [] } }, { install: { sudo: false } }, { digest: '' }]) {
        assert.doesNotMatch(installHtml({ ...full, ...hole }, 'box'), /data-engine-install/, JSON.stringify(hole));
    }
});

test('installed, not running names the one start only for Linux with the default engine home', async () => {
    const { installHtml, ENGINE_START_COMMAND } = await import('../modules/engine_install_card.js');
    assert.equal(ENGINE_START_COMMAND, 'systemd-run --user --unit=claudexor --collect -p Delegate=yes ~/.claudexor/remote/current/bin/claudexord');
    const read = (target) => ({ ok: true, state: 'installed', engine: 'not_running', destination: 'box',
        server: { hostname: 'h', user: 'u', uid: 1000, target }, runtime: { version: '6.4.0', target } });
    const linux = installHtml(read('linux-x64'), 'box');
    assert.ok(linux.includes(`<code>${ENGINE_START_COMMAND}</code>`));
    assert.match(linux, /press Check and wait for “Can keep a deadline” before you sign in there/);
    assert.match(linux, /On logout and restart.*delegated cgroup v2.*no CLAUDEXOR_CONFIG_DIR.*linger/s);
    const lead = linux.split('<details')[0];
    assert.match(lead, /after the last SSH session closes/, 'the survival rule is visible, not only in the disclosure');
    assert.ok(lead.indexOf('after the last SSH session closes') < lead.indexOf('before you sign in'), 'it is shown before the sign-in step');
    assert.doesNotMatch(linux, /marked processes/, 'the launch command does not prove a boundary');
    assert.equal(installHtml(read('linux-x64'), 'box', null, '~/.claudexor/v3'), linux);
    const custom = installHtml(read('linux-x64'), 'box', null, '/srv/cx');
    assert.match(custom, /\(\/srv\/cx\) the way its own setup does.*Delegate=yes/s);
    const mac = installHtml(read('darwin-arm64'), 'box');
    const unknown = installHtml(read(''), 'box');
    for (const card of [custom, mac, unknown]) assert.doesNotMatch(card, /systemd-run|claudexord|daemon (start|stop)|linger|after the last SSH session closes/);
    for (const card of [mac, unknown]) {
        assert.doesNotMatch(card, /Delegate=yes|systemd/);
        assert.match(card, /Linux server/);
    }
    assert.doesNotMatch(installHtml({ ...read('linux-x64'), engine: 'unknown' }, 'box'), /systemd-run/);
});

test('installed is not running: the card says so and offers a read-only Check', async (t) => {
    const digest = `sha256:${'c'.repeat(64)}`;
    const world = server(t, { rows: [], status: [] });
    world.state.preflights = [{ name: 'build-box', ok: true, state: 'empty', destination: 'build-box', digest,
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000, target: 'linux-x64', hostKeys: KEYS }, install: { version: '6.4.0', root: '/home/ouro/.claudexor', sudo: false } }];
    world.state.installAnswers = [{ name: 'build-box', ok: true, outcome: 'installed', destination: 'build-box', runtime: { version: '6.4.0', buildSha: 'abc' },
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000, target: 'linux-x64' },
        check: { name: 'build-box', ok: false, code: 'remote_engine_not_running', message: 'No running engine' } }];
    const page = await world.mount('engines/new');
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    await world.click('[data-engine-install]');
    const card = world.text('[data-engine-install-card]');
    assert.match(card, /Installed, not running/);
    const { ENGINE_START_COMMAND } = await import('../modules/engine_install_card.js');
    assert.equal(card.split(ENGINE_START_COMMAND).length, 2, 'the wizard shows the command once');
    assert.match(card, /Installed\s*Claudexor 6\.4\.0 \(build abc\)/);
    assert.equal(world.find('[data-engine-install]'), null, 'installed: no second install');
    assert.ok(world.find('[data-engine-recheck]'), 'a read-only Check is offered');
    assert.equal(world.find('[data-engine-preflight]'), null, 'no second preflight press');
    assert.equal(world.find('[data-computer-consent]')?.hidden, true, 'no trust is offered for an engine that does not answer');
    assert.equal(world.find('[data-computer-connect]')?.disabled ?? true, true, 'Add engine stays closed');
    const checks = () => world.state.calls.filter((call) => call.path.endsWith('/check')).length;
    const before = checks();
    await world.click('[data-engine-recheck]');
    assert.equal(checks(), before + 1, 'Check is the ordinary attach-only check');
    assert.equal(world.state.installs.length, 1, 'no second install');
    page.unmount();
});

async function installReceiptWorld(t, check) {
    const row = { name: 'vps', label: 'Build box', ssh_host: 'build-box', trusted: false };
    const world = server(t, { rows: [row], status: [{ name: 'vps', observation: { state: 'offline' } }],
        checks: { vps: { name: 'vps', ok: false, code: 'remote_engine_not_running' } }, catalogs: { vps: CATALOG } });
    const shown = { hostname: 'build.invalid', user: 'ouro', uid: 1000, target: 'linux-x64', hostKeys: KEYS };
    world.state.preflights = [{ name: 'vps', ok: true, state: 'empty', destination: 'build-box', digest: '6'.repeat(64),
        server: shown, install: { version: '6.4.0', sudo: false } }];
    world.state.installAnswers = [{ name: 'vps', ok: true, outcome: 'installed', destination: 'build-box', server: shown,
        runtime: { version: '6.4.0' }, ...(check ? { check } : {}) }];
    const page = await world.mount('engines/vps');
    await world.click('[data-engine-check]');
    const catalogReads = () => world.state.calls.filter((call) => call.path.endsWith('/catalog')).length;
    return { row, world, page, catalogReads };
}

const installCheckA = { name: 'vps', ok: true, engine_version: '6.4.0', deadline: true, store: 'store-a',
    target: { user: 'ouro', hostname: 'build.invalid', principal: `${KEYS[0].fingerprint}/1000` }, harnesses: CATALOG.harnesses };

test('an install never takes the accounts of a catalog read by name', async (t) => {
    const { row, world, page, catalogReads } = await installReceiptWorld(t, installCheckA);
    const before = catalogReads();
    await world.click('[data-engine-install]');
    assert.equal(catalogReads(), before);
    assert.deepEqual(world.state.rows, [row]);
    assert.match(world.text('[data-editor-result]'), /Installed Claudexor 6\.4\.0; its engine answered\./);
    assert.match(world.text('[data-computer-steps]'), /Can keep a deadline/);
    assert.doesNotMatch(world.text('[data-computer-accounts]'), /Signed in/);
    const trust = world.find('[data-computer-trust]');
    trust.checked = true;
    await world.container.fire('change', { target: trust });
    assert.equal(world.find('[data-computer-connect]').disabled, true);
    assert.match(world.text('[data-consent-note]'), /Check again/);
    page.unmount();
});

test('an install whose row was saved anew keeps only its own install facts', async (t) => {
    const { row, world, page } = await installReceiptWorld(t, installCheckA);
    const fetchBefore = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
        if (String(url).endsWith('/install')) world.state.rows = [{ ...row, ssh_host: 'other-box' }];
        return fetchBefore(url, init);
    };
    try { await world.click('[data-engine-install]'); } finally { globalThis.fetch = fetchBefore; }
    assert.equal(world.state.installs.length, 1);
    assert.match(world.text('[data-engine-install-card]'), /build\.invalid/);
    assert.match(world.text('[data-editor-result]'), /Whether its engine runs is not known yet/);
    assert.doesNotMatch(world.text('[data-computer-steps]'), /Can keep a deadline/);
    assert.equal(world.find('[data-computer-consent]').hidden, true);
    assert.ok(world.find('[data-engine-recheck]'));
    page.unmount();
});

test('a held install card is not mixed with status or accounts by name on return', async (t) => {
    const { world, page, catalogReads } = await installReceiptWorld(t, null);
    await world.click('[data-engine-install]');
    world.state.status = [{ name: 'vps', observation: { state: 'connected', engine_version: '9.9.9', store: 'store-b', sessions: 'fit' },
        owed_stops: { runs: 1, starts: 0 } }];
    const before = catalogReads();
    globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'engines/vps' } });
    await settle();
    assert.equal(catalogReads(), before);
    assert.match(world.text('[data-engine-install-card]'), /Installed[\s\S]*Whether its engine runs there is not known yet/);
    assert.doesNotMatch(world.text('[data-engine-status]'), /Ready|Connected/);
    assert.doesNotMatch(world.text('[data-engine-meta]'), /9\.9\.9/);
    assert.doesNotMatch(world.text('[data-computer-accounts]'), /Signed in/);
    assert.match(world.text('[data-engine-owed]'), /Emergency Stop/);
    world.state.checks.vps = { ...installCheckA, engine_version: '9.9.9', store: 'store-b',
        target: { user: 'ouro', hostname: 'other.invalid', principal: WHO } };
    await world.click('[data-engine-recheck]');
    assert.match(world.text('[data-computer-accounts]'), /Account listed/);
    assert.equal(world.find('[data-engine-install-card]').hidden, true);
    page.unmount();
});

const interruptedWorld = async (t, installAnswer, readBack) => {
    const digest = `sha256:${'d'.repeat(64)}`;
    const shown = { name: 'build-box', ok: true, state: 'empty', destination: 'build-box', digest,
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000, hostKeys: KEYS }, install: { version: '6.4.0', sudo: false } };
    const world = server(t, { rows: [], status: [] });
    world.state.preflights = [shown, readBack(shown)];
    world.state.installAnswers = [installAnswer];
    const page = await world.mount('engines/new');
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    await world.click('[data-engine-install]');
    const reads = () => world.state.calls.filter((call) => call.path.endsWith('/preflight')).length;
    return { world, page, reads };
};

test('installed, then the Check after it lost the connection: installed is said, the engine state unknown, Check offered', async (t) => {
    const world = server(t, { rows: [], status: [] });
    world.state.preflights = [{ name: 'build-box', ok: true, state: 'empty', destination: 'build-box', digest: `sha256:${'7'.repeat(64)}`,
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000, hostKeys: KEYS }, install: { version: '6.4.0', sudo: false } }];
    world.state.installAnswers = [{ name: 'build-box', ok: true, outcome: 'installed', destination: 'build-box', runtime: { version: '6.4.0' },
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000 },
        check: { name: 'build-box', ok: false, code: 'remote_ssh_failed', message: 'connection reset' } }];
    const page = await world.mount('engines/new');
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    await world.click('[data-engine-install]');
    const card = world.text('[data-engine-install-card]');
    assert.match(card, /Installed[\s\S]*Whether its engine runs there is not known yet\. The last read did not tell: connection reset\./);
    assert.doesNotMatch(card, /not running/, 'a lost connection is no evidence that it is not running');
    assert.equal(world.find('[data-engine-install]'), null, 'no second install');
    const checks = () => world.state.calls.filter((call) => call.path.endsWith('/check')).length;
    const before = checks();
    await world.click('[data-engine-recheck]');
    assert.equal(checks(), before + 1, 'Check is the ordinary attach-only check');
    assert.equal(world.state.installs.length, 1);
    page.unmount();
});

test('an unknown install outcome shows only what is known; Check again reads back, nothing is installed again', async (t) => {
    const { world, page, reads } = await interruptedWorld(t,
        { name: 'build-box', ok: false, code: 'install_outcome_unknown', message: 'No answer within 900s.' },
        (shown) => ({ ...shown, state: 'installed', digest: undefined, install: undefined, after_unknown: true, read_back: 'unproven', runtime: { version: '6.4.0' } }));
    assert.equal(world.state.installs.length, 1, 'one press, one install');
    assert.equal(reads(), 1, 'nothing is read back on its own');
    const outcome = world.text('[data-install-outcome]');
    assert.match(world.text('[data-engine-install-card]'), /Outcome unknown/);
    assert.match(outcome, /Whether the install changed build-box is unknown\. No answer within 900s\./);
    assert.doesNotMatch(outcome, /activated/, 'nothing is said about activation Claudexor did not report');
    assert.equal(world.find('[data-engine-install]'), null, 'no second Install');
    world.state.preflights.unshift({ name: 'build-box', ok: false, code: 'ssh_unavailable', message: 'connection reset',
        after_unknown: true, read_back: 'unread' });
    await world.click('[data-engine-preflight]');
    assert.equal(reads(), 2, 'a read that did not complete is the owner\'s Check again too');
    assert.match(world.text('[data-install-outcome]'), /Whether the install changed build-box is unknown\. No answer within 900s\./,
        'a read that did not complete keeps the outcome already known');
    assert.match(world.text('[data-install-result]'), /This read did not complete \(connection reset\); what was known of the last install stays as shown\./);
    assert.doesNotMatch(world.text('[data-engine-install-card]'), /not running/, 'an unreachable server is no evidence about its engine');
    assert.equal(world.find('[data-engine-install]'), null, 'still no second Install');
    await world.click('[data-engine-preflight]');
    assert.equal(reads(), 3, 'the read-back is the owner\'s read-only Check again');
    const card = world.text('[data-engine-install-card]');
    assert.match(card, /Installed[\s\S]*Whether its engine runs there is not known yet[\s\S]*The last install's outcome stays unknown: this read does not show exactly the runtime that install was activating\./,
        'the same program read back is not counted as that install, and no engine was read: no stale "not running"');
    assert.doesNotMatch(card, /not running/);
    assert.ok(world.find('[data-engine-recheck]'), 'an ordinary Check is offered');
    assert.equal(world.state.installs.length, 1);
    page.unmount();
});

test('activation Claudexor confirmed before an interruption stays a separate fact, on the outcome and its read-back', async (t) => {
    const { world, page } = await interruptedWorld(t,
        { name: 'build-box', ok: false, code: 'install_outcome_unknown', message: '', context: { step: 'verify', activated: true } },
        (shown) => ({ ...shown, after_unknown: true, after_activated: true, read_back: 'absent', digest: `sha256:${'e'.repeat(64)}` }));
    const outcome = world.text('[data-install-outcome]');
    assert.match(outcome, /Claudexor says this install activated its runtime on build-box; the read-only check after that did not confirm it\./);
    assert.doesNotMatch(outcome, /roll|start|runs there/, 'Claudexor neither rolls an install back nor starts anything');
    await world.click('[data-engine-preflight]');
    assert.match(world.text('[data-install-unknown]'), /The last install's outcome was not known, after Claudexor had said it was activated\./);
    assert.ok(world.find('[data-engine-install]'), 'an empty read-back lets the owner choose again; it presses, nothing presses for them');
    assert.equal(world.state.installs.length, 1);
    page.unmount();
});

test('a refusal says only what Claudexor proved: this install activated nothing, and nothing is retried', async (t) => {
    const { world, page, reads } = await interruptedWorld(t,
        { name: 'build-box', ok: false, code: 'install_in_progress', message: 'another install holds the install lock; this install activated nothing',
            context: { step: 'install', activated: false } },
        (shown) => ({ ...shown, digest: `sha256:${'f'.repeat(64)}` }));
    assert.match(world.text('[data-engine-install-card]'), /The install did not finish/);
    const outcome = world.text('[data-install-outcome]');
    assert.match(outcome, /Claudexor says it was not activated\. another install holds the install lock; this install activated nothing/);
    assert.doesNotMatch(outcome, /upload|unknown/, 'nothing Claudexor did not report');
    assert.equal(reads(), 1);
    assert.equal(world.state.installs.length, 1, 'not retried');
    page.unmount();
});

test('a read-back counts the last install only by Claudexor\'s own proof, and a read that failed confirms nothing', async () => {
    const { installHtml } = await import('../modules/engine_install_card.js');
    const server = { hostname: 'h', user: 'u', uid: 1, hostKeys: KEYS };
    const installed = { ok: true, state: 'installed', destination: 'box', after_unknown: true, server, runtime: { version: '6.4.0' } };
    assert.match(installHtml({ ...installed, read_back: 'completed' }, 'box'), /on the same server and account: that install completed\./);
    const same = installHtml({ ...installed, read_back: 'unproven' }, 'box');
    assert.match(same, /stays unknown: this read does not show exactly the runtime that install was activating\./);
    assert.doesNotMatch(same, /completed/, 'the same version at the same address is not that install');
    const failed = installHtml({ ok: false, code: 'ssh_unavailable', message: 'connection reset', after_unknown: true, read_back: 'unread' }, 'box');
    assert.match(failed, /still unknown: this read did not complete, so nothing confirms it\./);
    assert.match(failed, /data-engine-preflight/, 'a read that failed offers the read again');
    const shown = { ok: true, state: 'empty', destination: 'box', digest: `sha256:${'a'.repeat(64)}`, server, install: { version: '6.4.0', sudo: false } };
    assert.match(installHtml(shown, 'box'), /Host key[\s\S]*ssh-ed25519 SHA256:4Xk2/, 'the keys are shown where the owner confirms');
    assert.doesNotMatch(installHtml(shown, 'box', { ok: false, code: 'preflight_changed' }), /SHA256/, 'not again on a later screen');
});

test('a lost answer to the install request is an unknown outcome, never a known failure', async (t) => {
    const world = server(t, { rows: [], status: [] });
    world.state.preflights = [{ name: 'build-box', ok: true, state: 'empty', destination: 'build-box', digest: `sha256:${'9'.repeat(64)}`,
        server: { hostname: 'build.invalid', user: 'ouro', uid: 1000, hostKeys: KEYS }, install: { version: '6.4.0', sudo: false } }];
    const page = await world.mount('engines/new');
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    const fetchBefore = globalThis.fetch;
    globalThis.fetch = async (url, init) => (String(url).endsWith('/install') ? Promise.reject(new TypeError('network connection was lost')) : fetchBefore(url, init));
    await world.click('[data-engine-install]');
    globalThis.fetch = fetchBefore;
    assert.match(world.text('[data-engine-install-card]'), /Outcome unknown/);
    assert.match(world.text('[data-install-outcome]'), /Whether the install changed build-box is unknown\. This computer lost the answer:/);
    assert.ok(world.find('[data-engine-preflight]'));
    page.unmount();
});

test('without Claudexor\'s install command an empty server says so and offers no button', async (t) => {
    const world = server(t, { rows: [], status: [] });
    const page = await world.mount('engines/new');
    await world.type('ssh_host', 'build-box');
    world.state.status = [{ name: 'build-box', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }];
    await world.click('[data-engine-add]');
    assert.match(world.text('[data-engine-install-card]'), /has no command to install an engine on a server yet/);
    assert.equal(world.find('[data-engine-install]'), null, 'no Install while the CLI cannot do it');
    page.unmount();
});

test('per-engine silent startup preference: two-phase Save/Cancel, exact subject, honest copy, 3-token guard, keeps Connection draft and refuses stale writes', async (t) => {
    const { durationWords, savedEngineSessionPolicy } = await import('../modules/computers.js');
    const vpsSubject = { ssh_host: 'ouroboros@vds', engine_home: '~/.claudexor/v3', store: 'store-vps', principal: WHO };
    const vpsSettings = (policies, rowOverrides = {}, trustStore = 'store-vps', trustPrincipal = WHO) => ({
        [KEY]: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true, ...rowOverrides }],
        [TRUST]: JSON.stringify({ vps: { store: trustStore, principal: trustPrincipal } }),
        [POLICIES]: typeof policies === 'string' ? policies : JSON.stringify(policies),
    });
    assert.equal(durationWords(1800), '30 min');
    assert.equal(durationWords(5400), '1 hour 30 min');
    assert.equal(durationWords(28800), '8 hours');
    assert.deepEqual(savedEngineSessionPolicy({}, 'vps'), { policy: 'stop', duration_sec: null, unreadable: false });
    assert.deepEqual(savedEngineSessionPolicy({ [POLICIES]: '{bad' }, 'vps'), { policy: 'stop', duration_sec: null, unreadable: true });
    assert.deepEqual(savedEngineSessionPolicy(vpsSettings({ vps: { policy: 'finish_until', duration_sec: 900, subject: vpsSubject } }), 'vps'),
        { policy: 'stop', duration_sec: null, unreadable: true });
    assert.deepEqual(savedEngineSessionPolicy(vpsSettings({ vps: { policy: 'finish_until', duration_sec: 7200, subject: vpsSubject, extra: 1 } }), 'vps'),
        { policy: 'stop', duration_sec: null, unreadable: true });
    // Unbound (missing subject) or subject-mismatched entries fail closed to short default.
    assert.deepEqual(savedEngineSessionPolicy(vpsSettings({ vps: { policy: 'finish_until', duration_sec: 7200 } }), 'vps'),
        { policy: 'stop', duration_sec: null, unreadable: true, unbound: true });
    for (const [label, mutated] of [
        ['ssh_host', { ...vpsSubject, ssh_host: 'ouroboros@other' }],
        ['engine_home', { ...vpsSubject, engine_home: '/srv/other' }],
        ['store', { ...vpsSubject, store: 'store-other' }],
        ['principal', { ...vpsSubject, principal: 'SHA256:other/1000' }],
    ]) {
        assert.deepEqual(savedEngineSessionPolicy(vpsSettings({ vps: { policy: 'finish_until', duration_sec: 7200, subject: mutated } }), 'vps'),
            { policy: 'stop', duration_sec: null, unreadable: false, mismatched: true }, label);
    }
    assert.deepEqual(savedEngineSessionPolicy(vpsSettings({ vps: { policy: 'finish_until', duration_sec: 7200, subject: vpsSubject } }, { trusted: false }), 'vps'),
        { policy: 'stop', duration_sec: null, unreadable: false, mismatched: true }, 'untrusted fails closed');
    // Malformed sibling entry fails closed only for that sibling, not for a valid bound engine.
    const mixed = vpsSettings({ vps: { policy: 'finish_until', duration_sec: 7200, subject: vpsSubject }, other: 'corrupt' });
    assert.deepEqual(savedEngineSessionPolicy(mixed, 'vps'), { policy: 'finish_until', duration_sec: 7200, subject: vpsSubject, unreadable: false });
    assert.deepEqual(savedEngineSessionPolicy(mixed, 'other'), { policy: 'stop', duration_sec: null, unreadable: true });

    const world = server(t, {
        rows: [
            { name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true },
            { name: 'other', label: 'lab', ssh_host: 'ouroboros@lab', trusted: true },
        ],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        extra: {
            [TRUST]: trustOf({ vps: 'store-vps', other: 'store-other' }),
            [POLICIES]: JSON.stringify({ vps: { policy: 'finish_until', duration_sec: 28800, subject: vpsSubject }, other: 'corrupt-sibling' }),
        } });
    const page = await world.mount('engines/vps');

    // Existing saved choice is visible on open, Save/Cancel hidden, copy honest (from launch, time not dollar spend, confirmation).
    assert.equal(world.text('[data-engine-silent-title]'), 'If MacBook Pro goes silent');
    assert.equal(world.find('[data-engine-silent-policy="stop"]').getAttribute('aria-checked'), 'false');
    assert.equal(world.find('[data-engine-silent-policy="finish_until"]').getAttribute('aria-checked'), 'true');
    const duration = world.find('[data-engine-silent-duration]');
    assert.equal(duration.hidden, false);
    assert.equal(duration.value, '28800');
    assert.equal(world.find('[data-engine-silent-actions]').hidden, true);
    assert.match(world.text('[data-engine-silent-meta]'), /Preference saved for future ordinary sessions.*8 hours from launch.*engine confirmation.*enforce time, not dollar spend.*Stop still applies/);

    // Typing an unsaved edit in Connection fields is preserved; changing duration enters draft WITHOUT writing.
    await world.type('label', 'Draft name');
    duration.value = '43200';
    await world.container.fire('change', { target: duration });
    await settle();
    assert.equal(world.posts().length, 0, 'changing duration must not write before Save');
    assert.equal(world.find('[data-engine-silent-actions]').hidden, false);
    assert.match(world.text('[data-engine-silent-meta]'), /Unsaved change.*12 hours from launch.*Press Save/);

    // Pressing Cancel reverts locally with zero writes.
    await world.click('[data-engine-silent-cancel]');
    assert.equal(world.posts().length, 0, 'Cancel writes nothing');
    assert.equal(world.find('[data-engine-silent-actions]').hidden, true);
    assert.equal(world.find('[data-engine-silent-duration]').value, '28800');
    assert.equal(world.find('[data-engine-field="label"]').value, 'Draft name');

    // Selecting 12 hours and pressing Save sends ONE POST with exact subject and all 3 tokens, preserves malformed sibling and Connection draft.
    duration.value = '43200';
    await world.container.fire('change', { target: duration });
    await settle();
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 1);
    assert.deepEqual(world.posts().at(-1), {
        [POLICIES]: JSON.stringify({ vps: { policy: 'finish_until', duration_sec: 43200, subject: vpsSubject }, other: 'corrupt-sibling' }),
        if_unchanged: { [KEY]: 'engines-1', [TRUST]: 'trust-1', [POLICIES]: 'policies-1' },
    });
    assert.equal(world.find('[data-engine-silent-actions]').hidden, true);
    assert.match(world.text('[data-engine-silent-result]'), /Preference saved for future sessions.*engine confirmation/);
    assert.match(world.text('[data-engine-silent-meta]'), /12 hours from launch/);
    assert.equal(world.find('[data-engine-field="label"]').value, 'Draft name', 'unsaved Connection draft stays intact');

    // Switching back to Stop after 15 min is two-phase: first click stages draft, Save commits.
    await world.click('[data-engine-silent-policy="stop"]');
    assert.equal(world.posts().length, 1, 'clicking Stop after 15 min must not write before Save');
    assert.equal(world.find('[data-engine-silent-actions]').hidden, false);
    assert.equal(world.find('[data-engine-silent-duration]').hidden, true);
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 2);
    assert.deepEqual(world.posts().at(-1), {
        [POLICIES]: JSON.stringify({ other: 'corrupt-sibling' }),
        if_unchanged: { [KEY]: 'engines-2', [TRUST]: 'trust-2', [POLICIES]: 'policies-2' },
    });
    assert.equal(world.find('[data-engine-silent-policy="stop"]').getAttribute('aria-checked'), 'true');
    assert.match(world.text('[data-engine-silent-meta]'), /stop after 15 min without renewal/);

    // Opting back in: first click on Finish on its own opens picker + Save/Cancel with zero writes (no hidden 2h auto-grant).
    await world.click('[data-engine-silent-policy="finish_until"]');
    assert.equal(world.posts().length, 2, 'first click on Finish on its own writes nothing');
    assert.equal(world.find('[data-engine-silent-duration]').hidden, false);
    assert.equal(world.find('[data-engine-silent-duration]').value, '7200');
    assert.equal(world.find('[data-engine-silent-actions]').hidden, false);
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 3);
    assert.deepEqual(world.posts().at(-1), {
        [POLICIES]: JSON.stringify({ other: 'corrupt-sibling', vps: { policy: 'finish_until', duration_sec: 7200, subject: vpsSubject } }),
        if_unchanged: { [KEY]: 'engines-3', [TRUST]: 'trust-3', [POLICIES]: 'policies-3' },
    });

    // Stale token refusal does not overwrite the newer server choice.
    const fetchBefore = globalThis.fetch;
    let firstPost = true;
    globalThis.fetch = async (url, init = {}) => {
        if (String(url).split('?')[0] === '/api/settings' && init.method === 'POST' && firstPost) {
            firstPost = false;
            world.state.extra[POLICIES] = JSON.stringify({ vps: { policy: 'finish_until', duration_sec: 14400, subject: vpsSubject } });
            world.state.revision += 1;
        }
        return fetchBefore(url, init);
    };
    await world.click('[data-engine-silent-policy="stop"]');
    await world.click('[data-engine-silent-save]');
    globalThis.fetch = fetchBefore;
    assert.equal(world.text('[data-engine-silent-result]'), 'Changed on another device. This is the current value.');
    assert.equal(world.find('[data-engine-silent-policy="finish_until"]').getAttribute('aria-checked'), 'true');
    assert.equal(world.find('[data-engine-silent-duration]').value, '14400');
    assert.equal(world.find('[data-engine-silent-actions]').hidden, true);
    page.unmount();
});

test('per-engine silent startup preference binds edit-start recipient & policy, preserves unrelated edits, and refuses competing edits even after background reload', async (t) => {
    const { enginePolicyBasis, engineRecipientIdentity, setEngineSessionPolicy } = await import('../modules/settings_engine_connections.js');
    const vpsSubject = { ssh_host: 'ouroboros@vds', engine_home: '~/.claudexor/v3', store: 'store-vps', principal: WHO };
    const otherSubject = { ssh_host: 'ouroboros@lab', engine_home: '~/.claudexor/v3', store: 'store-other', principal: WHO };
    const world = server(t, {
        rows: [
            { name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true },
            { name: 'other', label: 'lab', ssh_host: 'ouroboros@lab', trusted: true },
        ],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        extra: { [TRUST]: trustOf({ vps: 'store-vps', other: 'store-other' }), [POLICIES]: '{}' } });
    const page = await world.mount('engines/vps');

    // Stage opt-in, then mutate the engine's store on the server AND run a background page-shown reload before Save:
    // the draft stays bound to the edit-start recipient, so Save refuses with zero POSTs.
    await world.click('[data-engine-silent-policy="finish_until"]');
    world.state.extra[TRUST] = trustOf({ vps: 'store-different', other: 'store-other' });
    world.state.revision += 1;
    globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'engines/vps' } });
    await settle();
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 0, 'stale trust identity after background reload must refuse without POST');
    assert.equal(world.text('[data-engine-silent-result]'), 'Changed on another device. This is the current value.');

    // Restore original trust and test competing edit to THIS engine's policy (with background reload): zero POSTs.
    world.state.extra[TRUST] = trustOf({ vps: 'store-vps', other: 'store-other' });
    world.state.revision += 1;
    globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'engines/vps' } });
    await settle();
    await world.click('[data-engine-silent-policy="finish_until"]');
    world.state.extra[POLICIES] = JSON.stringify({ vps: { policy: 'finish_until', duration_sec: 14400, subject: vpsSubject } });
    world.state.revision += 1;
    globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'engines/vps' } });
    await settle();
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 0, 'competing policy edit on this engine must refuse without POST');
    assert.equal(world.text('[data-engine-silent-result]'), 'Changed on another device. This is the current value.');
    assert.equal(world.find('[data-engine-silent-duration]').value, '14400');

    // Stage change on vps (14400 -> 28800), then apply UNRELATED edits elsewhere (other engine's policy + vps label/enabled):
    // Save compares against edit-start recipient & vps policy (both match), CASes with fresh tokens, and preserves unrelated edits.
    const duration = world.find('[data-engine-silent-duration]');
    duration.value = '28800';
    await world.container.fire('change', { target: duration });
    await settle();
    world.state.rows[0].label = 'Build Box Renamed';
    world.state.rows[0].enabled = false;
    world.state.extra[POLICIES] = JSON.stringify({
        vps: { policy: 'finish_until', duration_sec: 14400, subject: vpsSubject },
        other: { policy: 'finish_until', duration_sec: 3600, subject: otherSubject },
    });
    world.state.revision += 1;
    const revBeforeSave = world.state.revision;
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 1, 'unrelated edits must not block saving vps');
    assert.deepEqual(world.posts().at(-1), {
        [POLICIES]: JSON.stringify({
            vps: { policy: 'finish_until', duration_sec: 28800, subject: vpsSubject },
            other: { policy: 'finish_until', duration_sec: 3600, subject: otherSubject },
        }),
        if_unchanged: { [KEY]: `engines-${revBeforeSave}`, [TRUST]: `trust-${revBeforeSave}`, [POLICIES]: `policies-${revBeforeSave}` },
    });
    assert.equal(world.state.rows[0].label, 'Build Box Renamed');
    assert.equal(world.state.rows[0].enabled, false);

    // Stage change, then mutate ssh_host on the server before Save: refused with zero additional POSTs.
    await world.click('[data-engine-silent-policy="stop"]');
    world.state.rows[0].ssh_host = 'ouroboros@moved-box';
    world.state.revision += 1;
    await world.click('[data-engine-silent-save]');
    assert.equal(world.posts().length, 1, 'stale ssh_host must refuse without POST');
    assert.equal(world.text('[data-engine-silent-result]'), 'Changed on another device. This is the current value.');
    page.unmount();

    // Missing expectedPolicy or missing concurrency tokens never permit a blind write.
    const baseSettings = {
        [KEY]: [{ name: 'vps', ssh_host: 'ouroboros@vds', trusted: true }],
        [TRUST]: trustOf({ vps: 'store-vps' }),
        [POLICIES]: '{}',
    };
    const identity = engineRecipientIdentity(baseSettings, baseSettings[KEY][0]);
    const policyBasis = enginePolicyBasis(baseSettings, 'vps');
    const noPolicyBasis = await setEngineSessionPolicy('vps', { policy: 'finish_until', duration_sec: 7200 }, 'vps', {
        read: async () => ({ ...baseSettings, _meta: { tokens: { [KEY]: 'e-1', [TRUST]: 't-1', [POLICIES]: 'p-1' } } }),
        expectedIdentity: identity,
    });
    assert.equal(noPolicyBasis.state, 'refused');
    assert.equal(noPolicyBasis.code, 'engine_policy_unproven');
    const noTokens = await setEngineSessionPolicy('vps', { policy: 'finish_until', duration_sec: 7200 }, 'vps', {
        read: async () => ({ ...baseSettings, _meta: { tokens: { [KEY]: 'e-1', [TRUST]: 't-1' } } }),
        expectedIdentity: identity,
        expectedPolicy: policyBasis,
    });
    assert.equal(noTokens.state, 'refused');
    assert.equal(noTokens.code, 'settings_unread');
    assert.equal(world.posts().length, 1);

    // Untrusted engine disables Finish on its own in the UI and refuses opt-in writes.
    const untrusted = server(t, {
        rows: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: false }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        extra: { [TRUST]: '{}', [POLICIES]: '{}' } });
    const page2 = await untrusted.mount('engines/vps');
    assert.equal(untrusted.find('[data-engine-silent-policy="finish_until"]').disabled, true);
    assert.match(untrusted.text('[data-engine-silent-meta]'), /Trust this engine before allowing/);
    page2.unmount();
});

test('per-engine silent startup preference displays custom saved durations honestly and warns when unreadable or mismatched', async (t) => {
    const vpsSubject = { ssh_host: 'ouroboros@vds', engine_home: '~/.claudexor/v3', store: 'store-vps', principal: WHO };
    const world = server(t, {
        rows: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        extra: { [TRUST]: trustOf({ vps: 'store-vps' }), [POLICIES]: JSON.stringify({ vps: { policy: 'finish_until', duration_sec: 5400, subject: vpsSubject } }) } });
    const page = await world.mount('engines/vps');
    assert.equal(world.find('[data-engine-silent-duration]').value, '5400');
    assert.match(world.find('[data-engine-silent-duration]').innerHTML, /Up to 1 hour 30 min from launch/);
    assert.match(world.text('[data-engine-silent-meta]'), /1 hour 30 min from launch/);
    page.unmount();

    const mismatched = server(t, {
        rows: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        extra: { [TRUST]: trustOf({ vps: 'store-vps' }), [POLICIES]: JSON.stringify({
            vps: { policy: 'finish_until', duration_sec: 7200, subject: { ...vpsSubject, store: 'store-old' } },
        }) } });
    const pageMismatch = await mismatched.mount('engines/vps');
    assert.equal(mismatched.find('[data-engine-silent-policy="stop"]').getAttribute('aria-checked'), 'true');
    assert.equal(mismatched.find('[data-engine-silent-duration]').hidden, true);
    assert.match(mismatched.text('[data-engine-silent-meta]'), /belongs to another engine identity and is not used/);
    pageMismatch.unmount();

    const broken = server(t, {
        rows: [{ name: 'vps', label: 'build-box', ssh_host: 'ouroboros@vds', trusted: true }],
        status: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }],
        extra: { [TRUST]: trustOf({ vps: 'store-vps' }), [POLICIES]: '{corrupt' } });
    const page2 = await broken.mount('engines/vps');
    assert.equal(broken.find('[data-engine-silent-policy="stop"]').getAttribute('aria-checked'), 'true');
    assert.equal(broken.find('[data-engine-silent-duration]').hidden, true);
    assert.match(broken.text('[data-engine-silent-meta]'), /Saved preference could not be read\. New ordinary sessions stop after 15 min/);
    page2.unmount();
});
