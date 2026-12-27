// The model rules as data and words (model_routing.js; docs/DESIGN.md "Model rules"): what `/api/state` says of them
// (`model_routing`), what stands in their way, what a chat on them says, what they did for one work
// (`model_routing_result`, route_rules.py) and their one write (`POST /api/model-routing`).
import assert from 'node:assert/strict';
import test from 'node:test';

import { askForRules, defaultRoute, isStale, leadsHere, noteRouting, optionOf, refusedWords, routePlace, routingFact, routingOf,
    rulesFacts, rulesNote, rulesState, rulesUnapplied, saveRouting, staysHere, takeAsked, toolFacts, waits } from '../modules/model_routing.js';
import { ElementStub } from './chat_dom_fixture.js';

const GLM = 'z-ai/glm-5.3';
const KIMI = 'moonshotai/kimi-k3';
const LOCAL = 'qwen3-8b';
const ROUTER = { id: 'skill:router', title: 'Router', available: true };
const POLICY = { router: 'skill:router', rules: 'Code to GLM.', evaluator: { model: KIMI, use_local: false }, default: 'kimi',
    options: [{ id: 'glm', name: 'glm-5.3', model: GLM, use_local: false }, { id: 'kimi', name: 'kimi-k3', model: KIMI, use_local: false }],
    reads: ['conversation'] };
const wire = (extra = {}) => ({ model_routing: { revision: 'r5', routers: [ROUTER], tools: [{ skill: 'notes', title: 'Notes' }], policy: POLICY,
    tool_models: {}, policy_needs_confirmation: false, tool_needs_confirmation: [], needs_confirmation: false, ...extra } });
const doc = { createElement: (tag) => new ElementStub(tag, doc), byId: new Map() };

test('a body without model_routing is a server without rules; rows without a name are no rows; an empty policy is none', () => {
    assert.equal(routingOf({ main_route: { model: GLM } }), null);
    assert.equal(routingOf({ model_routing: [] }), null);
    const routing = routingOf(wire({ routers: [ROUTER, { title: 'nameless' }], tools: [{ skill: '' }, { skill: 'notes' }], revision: 7 }));
    assert.deepEqual([routing.revision, routing.routers.map((row) => row.id), routing.tools.map((row) => row.skill)], ['7', ['skill:router'], ['notes']]);
    assert.equal(routingOf(wire({ policy: { ...POLICY, options: [] } })).policy, null);
    // The granular answers each part waits for; the aggregate is only an older reader's.
    const waiting = routingOf(wire({ needs_confirmation: true, tool_needs_confirmation: ['notes'] }));
    assert.deepEqual([waits(waiting), waits(waiting, 'notes'), waits(waiting, 'other')], [false, true, false]);
});

test('what stands first in the rules\' way: none saved, then the owner\'s answer, then their skill', () => {
    assert.deepEqual(rulesState(null), { state: 'unset', skill: '', router: null, reason: '' });
    assert.equal(rulesState(routingOf(wire())).state, 'ready');
    assert.deepEqual(rulesState(routingOf(wire({ routers: [] }))), { state: 'gone', skill: 'gone', router: null, reason: '' });
    const off = rulesState(routingOf(wire({ routers: [{ ...ROUTER, available: false, reason: 'its extension is unloading' }] })));
    assert.deepEqual([off.state, off.skill, off.reason], ['off', 'off', 'its extension is unloading']);
    const both = rulesState(routingOf(wire({ routers: [], policy_needs_confirmation: true })));
    assert.deepEqual([both.state, both.skill], ['unconfirmed', 'gone'], 'the answer comes first; the skill is still named');
});

test('the rules and a skill\'s model in one line each, as their rows and the Models card say them', () => {
    assert.equal(rulesFacts(routingOf(wire())), '2 models, kimi-k3 by default');
    assert.equal(rulesFacts(routingOf(wire({ policy: { ...POLICY, options: [POLICY.options[1]] } }))), 'Only kimi-k3');
    assert.equal(rulesFacts(routingOf(wire({ policy: null }))), 'Not set up yet');
    assert.equal(rulesFacts(routingOf(wire({ policy: null, policy_needs_confirmation: true }))), 'Cannot be read');
    assert.equal(rulesFacts(routingOf(wire({ policy_needs_confirmation: true }))), 'Needs your confirmation');
    assert.equal(rulesFacts(routingOf(wire({ routers: [] }))), 'Its skill is off or not installed');
    const tools = routingOf(wire({ tool_models: { notes: { model: LOCAL, use_local: true, reads: [] } } }));
    assert.deepEqual([toolFacts(tools, 'notes'), toolFacts(tools, 'other')], ['qwen3-8b · on this computer', 'No model']);
    assert.equal(toolFacts(routingOf(wire({ tool_needs_confirmation: ['notes'] })), 'notes'), 'Needs your confirmation');
    assert.equal(routePlace({ model: GLM, use_local: false }), 'glm-5.3 · OpenRouter');
});

test('a chat on the rules says when they choose and what its tasks start on otherwise, and promises nothing while they wait', () => {
    const before = { model: GLM, use_local: false };
    assert.equal(rulesNote(routingOf(wire()), { before }), 'Your model rules choose which model leads each new task here when it starts; '
        + 'running tasks keep theirs. If the router picks no model, the rules use their default: kimi-k3. '
        + 'If routing fails or the budget rules out that default, the chat falls back to its usual model: glm-5.3. '
        + 'To send the original video, audio or PDF, pick a model by name in the chat.');
    assert.equal(rulesNote(routingOf(wire({ policy_needs_confirmation: true })), { before }),
        'Your model rules wait for your confirmation of what they send. Until then, new tasks here do not start. Select “By my rules” to review.');
    assert.equal(rulesNote(routingOf(wire({ policy: null, policy_needs_confirmation: true })), { before }),
        'This chat is set to “By my rules”, but the saved ones cannot be read, so new tasks here do not start. Select “By my rules” to review.');
    assert.equal(rulesNote(routingOf(wire({ routers: [] })), { before }),
        'The skill that applies your model rules is off or not installed. Until it runs, new tasks here start on glm-5.3. Select “By my rules” to review.');
    assert.equal(rulesNote(routingOf(wire({ policy: null })), { before }), 'No rules are saved, so new tasks here start on glm-5.3. '
        + 'To send the original video, audio or PDF, pick a model by name in the chat.');
    // Rules that keep everything on this computer never move a task to the chat's own network model.
    const local = { ...POLICY, evaluator: { model: LOCAL, use_local: true }, default: 'here', options: [{ id: 'here', name: 'qwen3-8b', model: LOCAL, use_local: true }] };
    assert.deepEqual([leadsHere(local), staysHere(local), leadsHere(POLICY), staysHere({ ...local, evaluator: { model: KIMI, use_local: false } })], [true, true, false, false]);
    assert.match(rulesNote(routingOf(wire({ policy: local })), { before }),
        /If the router picks no model, the rules use their default: qwen3-8b\. If routing fails or the budget rules out that default, the task won’t start: these rules keep it on this computer\./);
    assert.match(rulesNote(routingOf(wire({ policy: local })), { before: { model: 'qwen3-4b', use_local: true }, here: true }),
        /If the router picks no model, the rules use their default: qwen3-8b\. If routing fails or the budget rules out that default, the chat falls back to its usual model: qwen3-4b\./);
    assert.deepEqual(defaultRoute(POLICY), { model: KIMI, use_local: false });
});

test('what the rules did for a work is its Agent model fact: the router\'s own reason, the default, or why they were not applied', () => {
    assert.equal(routingFact({ status: 'selected', model: GLM, reason: 'The task is about code.' }), 'your model rules chose glm-5.3: The task is about code.');
    assert.equal(routingFact({ status: 'selected', model: GLM, reason: '' }), 'your model rules chose glm-5.3');
    assert.equal(routingFact({ status: 'default', model: KIMI, reason: 'abstained' }), 'your model rules named no model, so their default kimi-k3 was taken');
    assert.equal(routingFact({ status: 'unavailable', model: GLM, reason: 'The router could not decide (model_unavailable).' }),
        'your model rules were not applied, so glm-5.3 was taken. The router model did not answer.');
    assert.equal(routingFact({ status: 'unavailable', model: GLM, reason: 'The routing skill is not running.' }),
        'your model rules were not applied, so glm-5.3 was taken. The routing skill is not running.', 'the host\'s own sentence otherwise');
    // A work the rules could not start ends on its own host notice; a work not under them says nothing.
    assert.deepEqual([routingFact({ status: 'unavailable', model: '', reason: 'x' }), routingFact(null), routingFact({ status: 'future', model: GLM })], ['', '', '']);
    assert.deepEqual([rulesUnapplied({ status: 'unavailable', model: GLM }), rulesUnapplied({ status: 'unavailable', model: '' }), rulesUnapplied({ status: 'default', model: GLM })],
        [true, false, false]);
});

test('a carrier\'s result is kept until another one names a different one; one that omits it takes nothing away', () => {
    const record = {};
    assert.equal(noteRouting(record, { model_routing_result: { status: 'selected', model: GLM, reason: '' } }), true);
    assert.equal(noteRouting(record, { model_routing_result: { status: 'selected', model: GLM, reason: '' } }), false);
    assert.equal(noteRouting(record, { status: 'running' }), false);
    assert.deepEqual(record.routingResult, { status: 'selected', model: GLM, reason: '' });
    assert.equal(noteRouting(record, { model_routing_result: { status: 'default', model: KIMI, reason: '' } }), true);
});

test('a model the server could not check is named in the owner\'s words by what was sent; another refusal keeps its own', () => {
    const changes = { policy: POLICY, toolModels: { notes: { model: LOCAL, use_local: true } } };
    const refusal = (text) => Object.assign(new Error(text), { status: 400, body: { code: 'model_routing_invalid', error: text } });
    const unchecked = 'could not be checked now: its connection or engine does not answer, or it has no saved key.';
    assert.equal(refusedWords(refusal('lead kimi: the model recipient is unavailable or unverified.'), changes), `kimi-k3 · OpenRouter ${unchecked}`);
    assert.equal(refusedWords(refusal('router skill:router: the model recipient is unavailable or unverified.'), changes), `kimi-k3 · OpenRouter ${unchecked}`);
    assert.equal(refusedWords(refusal('plugin_tool notes: the model recipient is unavailable or unverified.'), changes), `qwen3-8b · on this computer ${unchecked}`);
    assert.deepEqual(refusedWords(refusal('policy rules must not be empty.'), changes), { own: 'Policy rules must not be empty.', said: 'server' });
    assert.equal(isStale(Object.assign(new Error('x'), { status: 409, body: { code: 'settings_changed_elsewhere' } })), true);
    assert.equal(isStale(Object.assign(new Error('x'), { status: 409, body: { code: 'remote_recipient_unconfirmed' } })), false);
});

test('a model already among the leads is added under a name and an id of its own', () => {
    const options = [{ id: 'glm-5.3', name: 'glm-5.3', model: GLM, use_local: false }];
    assert.deepEqual(optionOf({ model: 'claudexor::codex=glm-5.3', use_local: false }, options), {
        id: 'glm-5.3-2', name: 'glm-5.3 (Codex)', model: 'claudexor::codex=glm-5.3', use_local: false });
});

test('the write sends only the part given, on its revision, and asks what each model receives before sending it again', async () => {
    const posts = [];
    const asked = [];
    const preview = { needed: true, fingerprint: 'fp-9', recipients: [{ label: 'OpenRouter', source: 'openrouter',
        sends: [{ scope: 'plugin_tool', role: 'Plugin tool', model: GLM, skill: 'notes', carries: 'Messages prepared by this extension\'s tool.' }] }] };
    const post = async (body) => {
        posts.push(body);
        if (posts.length === 1) throw Object.assign(new Error('Confirm the recipients.'), { status: 409, body: { code: 'remote_recipient_preview', saved: false, recipients: preview } });
        return { model_routing: { ...wire().model_routing, revision: 'r6' } };
    };
    const dialog = async (question) => { asked.push(question.title); question.content.mount(new ElementStub('section', doc)); return true; };
    const saved = await saveRouting({ toolModels: { notes: { model: GLM, use_local: false, reads: [] } } }, { revision: 'r5', post, dialog, doc });
    assert.deepEqual(posts, [{ if_unchanged: 'r5', tool_models: { notes: { model: GLM, use_local: false, reads: [] } } },
        { if_unchanged: 'r5', tool_models: { notes: { model: GLM, use_local: false, reads: [] } }, recipient_confirmation: { fingerprint: 'fp-9' } }]);
    assert.deepEqual([asked, saved.revision], [['What each model will receive'], 'r6']);
    await assert.rejects(saveRouting({ policy: null }, { revision: 'r6', post: async (body) => { posts.push(body); return { ok: true }; }, dialog, doc }),
        /The server did not confirm the change\./);
    assert.deepEqual(posts.at(-1), { if_unchanged: 'r6', policy: null });
});

test('a chat\'s request to use the rules is given up to the page once', () => {
    const request = { main: true, room: '', choose: async () => true };
    askForRules(request);
    assert.equal(takeAsked(), request);
    assert.equal(takeAsked(), undefined);
    askForRules(null);
    assert.equal(takeAsked(), null);
});

test('the recipient dialog matches a retained lead by route and its preview by draft option ID', async () => {
    const lead = { id: 'cedar', name: 'Cedar', model: 'openrouter::mock-cedar', use_local: false };
    const newLead = { id: 'birch', name: 'Birch', model: 'openrouter::mock-birch', use_local: false };
    const renamed = { ...lead, id: 'cedar-next' };
    const savedPolicy = { ...POLICY, rules: 'Use Cedar.', evaluator: { model: 'openrouter::mock-elm', use_local: false },
        options: [lead], default: lead.id };
    const withRename = { ...savedPolicy, options: [renamed], default: renamed.id };
    const router = (model) => ({ scope: 'router', model, skill: savedPolicy.router });
    const grant = (option) => ({ scope: 'lead', model: option.model, option: option.id });
    for (const [label, policy, send, warns] of [
        ['evaluator change to the same model as a lead', { ...savedPolicy, evaluator: { model: lead.model, use_local: false } }, router(lead.model), false],
        ['evaluator reads change', { ...savedPolicy, reads: ['memory'] }, router(savedPolicy.evaluator.model), false],
        ['new lead', { ...savedPolicy, options: [lead, newLead] }, grant(newLead), false],
        ['same option and route', savedPolicy, grant(lead), true],
        ['retained route with new option ID', withRename, grant(renamed), true],
        ['preview must address the new option ID', withRename, grant(lead), false],
    ]) {
        const preview = { fingerprint: 'test-preview', recipients: [{ label: 'Mock', sends: [send] }] };
        const posts = [], asked = [];
        await saveRouting({ policy }, { revision: 'r5', savedPolicy, doc,
            post: async (request) => {
                posts.push(request);
                if (posts.length === 1) throw Object.assign(new Error('Confirm the recipients.'), { status: 409,
                    body: { code: 'remote_recipient_unconfirmed', saved: false, recipients: preview } });
                return wire({ policy, revision: 'r6' });
            },
            dialog: async (question) => {
                asked.push(question.body);
                question.content.mount(new ElementStub('section', doc));
                return true;
            } });
        assert.deepEqual(asked, [warns
            ? 'A running task ends before its next model call if its lead model loses approval. To keep the task running, change the model on its task card before saving.'
            : 'Confirm to allow these requests.'], label);
        assert.deepEqual(posts, [{ if_unchanged: 'r5', policy },
            { if_unchanged: 'r5', policy, recipient_confirmation: { fingerprint: preview.fingerprint } }]);
    }
});
