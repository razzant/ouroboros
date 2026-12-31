import assert from 'node:assert/strict';
import test from 'node:test';
import {
    changeRouteChoice, composeModelSource, decodeRouteChoice, encodeRouteChoice,
    parseModelSource, routeChoiceGroups, routeModelFields, routeModelSuggestions,
    routeSupportsAccount, routeTargetFromModel, serializeRouteSpec,
} from '../modules/route_editor_primitives.js';
import {
    availableSubagentRowMarkup, buildAvailableSubagentsSetting,
    parseAvailableSubagentsSetting, validateAvailableSubagentsSetting,
} from '../modules/subagents_settings.js';

const sources = [{ id: 'opaque-source', label: 'Subscription model', credentialHarness: 'codex' }];
const route = (kind = 'api_model', pin = 'personal') => ({
    kind, target_id: 'claudexor::opaque-source=gpt-test',
    [kind === 'api_model' ? 'credential_profile_id' : 'profile_id']: pin,
});
const actor = () => ({ subagent_id: 'native', recommended_use: 'Inspect the repository.', route: route() });
const roster = () => ({ enabled: true, items: [actor()] });

test('source parsing is shared with Models and never assumes source id equals harness', () => {
    assert.deepEqual(parseModelSource(route().target_id), { source: 'subscription:opaque-source', model: 'gpt-test' });
    assert.equal(composeModelSource('subscription:opaque-source', 'gpt-test'), route().target_id);
    assert.equal(routeModelFields(route(), sources).harness, 'codex');
    assert.equal(routeModelFields(route(), []).harness, '');
    assert.equal(routeSupportsAccount(route()), true);
    assert.equal(routeSupportsAccount({ kind: 'api_model', target_id: 'openai::gpt-test' }), false);
});

test('each delivery owner retains its own kind and account field', () => {
    for (const kind of ['api_model', 'api_chat']) {
        const field = kind === 'api_model' ? 'credential_profile_id' : 'profile_id';
        assert.deepEqual(serializeRouteSpec(route(kind), { apiKind: kind, credentialField: field }), route(kind));
        assert.deepEqual(serializeRouteSpec({ ...route(kind), target_id: 'openai::gpt-test' },
            { apiKind: kind, credentialField: field }), { kind, target_id: 'openai::gpt-test' });
    }
    const parsed = parseAvailableSubagentsSetting(JSON.stringify(roster()));
    assert.equal(parsed.error, '');
    assert.deepEqual(buildAvailableSubagentsSetting(parsed.setting), roster());
    assert.deepEqual(validateAvailableSubagentsSetting(roster()), []);
});

test('the setup catalog projects the local choice without changing the same-source draft pin', () => {
    const draft = roster(), { route: edited } = draft.items[0];
    edited.target_id = routeTargetFromModel(edited, 'gpt-test (local)');
    const local = { kind: 'api_model', target_id: `${route().target_id} (local)` };
    assert.deepEqual(validateAvailableSubagentsSetting(draft), []);
    assert.match(parseAvailableSubagentsSetting(draft).error, /account pin on an API route/, 'raw saved values stay strict');
    const prepared = buildAvailableSubagentsSetting(draft);
    assert.deepEqual(prepared.items[0].route, local);
    const parsed = parseAvailableSubagentsSetting(JSON.stringify(prepared));
    assert.equal(parsed.error, '');
    assert.deepEqual(parsed.setting.items[0].route, local);
    assert.equal(edited.credential_profile_id, route().credential_profile_id);
    edited.target_id = routeTargetFromModel(edited, 'gpt-test');
    assert.deepEqual(buildAvailableSubagentsSetting(draft), roster());
});

 test('subscription source choices round-trip and do not hide a saved undiscovered source', () => {
    assert.equal(encodeRouteChoice({ route: route() }), 'subscription:opaque-source');
    assert.deepEqual(decodeRouteChoice('subscription:opaque-source'), { kind: 'api_model', source: 'opaque-source' });
    const groups = routeChoiceGroups({ modelSources: sources, harnesses: [{ id: 'cursor' }] });
    assert.deepEqual(groups.map((group) => group.label), ['Subscriptions · models', 'API keys', 'Agents · sessions']);
    // A complete engine list with another source proves absence. An empty projection can precede engine setup.
    const missing = routeChoiceGroups({ currentChoice: 'subscription:removed', modelSources: sources, sourcesKnown: true });
    const retained = missing[0].options.find((option) => option.value === 'subscription:removed');
    assert.match(retained.label, /not offered by this engine/);
    for (const sourcesKnown of [true, false]) {
        const unread = routeChoiceGroups({ currentChoice: 'subscription:removed', sourcesKnown });
        assert.match(unread[0].options[0].label, /not checked/);
        assert.equal(unread[0].options[0].value, 'subscription:removed');
    }
});

test('model and account edits retain native versus packed delivery', () => {
    for (const kind of ['api_model', 'api_chat']) {
        const original = route(kind);
        assert.deepEqual(changeRouteChoice(original, 'subscription:opaque-source', { apiKind: kind }), original);
        assert.equal(routeTargetFromModel(original, 'gpt-next'), 'claudexor::opaque-source=gpt-next');
        assert.equal(routeTargetFromModel(original, ''), 'claudexor::opaque-source=');
        assert.deepEqual(changeRouteChoice(original, 'subscription:other', { apiKind: kind }),
            { kind, target_id: 'claudexor::other=' });
        assert.deepEqual(changeRouteChoice(original, 'api', { apiKind: kind }), { kind, target_id: '' });
    }
    assert.ok(validateAvailableSubagentsSetting({ ...roster(), items: [
        { ...actor(), route: { ...route(), target_id: 'claudexor::opaque-source=' } },
    ] }).length);
});

test('catalog suggestions are source-scoped without borrowing session inventory', () => {
    assert.deepEqual(routeModelSuggestions(route(), [
        'claudexor::opaque-source=gpt-test', 'openai::api-only', 'claudexor::other=not-this-source',
    ]), ['gpt-test']);
});

test('a reviewer row on a subscription keeps its pin and is priced as a seat, not in money', () => {
    const reviewer = { ...actor(), review_eligible: true };
    const parsed = parseAvailableSubagentsSetting({ enabled: true, items: [reviewer] });
    assert.equal(parsed.error, '');
    assert.equal(buildAvailableSubagentsSetting(parsed.setting).items[0].route.credential_profile_id, 'personal');
    const html = availableSubagentRowMarkup(reviewer, { catalogKnown: false, accountsKnown: false, modelSources: sources });
    assert.match(html, /data-subagent-review-facts>uses a session seat and time</);
    assert.match(html, /<option value="" selected>Auto \(reviews at the top of the chat range\)<\/option>/);
    // Delivery belongs to the route kind: a subscription model call is an API-model row.
    assert.match(html, /data-subagent-field="delivery"/);
});

test('actor subscription controls use the mapped account family and preserve unlisted pins', () => {
    const state = { catalogKnown: true, accountsKnown: true, modelSources: sources,
        apiModels: [route().target_id], snapshot: { harnesses: [], profiles: { profiles: [
            { profile: { harness_id: 'codex', profile_id: 'work' } },
        ] } } };
    const html = availableSubagentRowMarkup(actor(), state);
    assert.match(html, /data-subagent-field="account"/);
    assert.match(html, /value="work"/);
    assert.match(html, /value="personal" selected/);
    assert.match(html, /value="gpt-test"/);
    assert.match(html, /value="subscription:opaque-source" selected/);
    // The chip names the SOURCE and wears its CREDENTIAL HARNESS's mark — the
    // opaque source id is never split as if it were a session target.
    assert.match(html, /data-harness-identity="codex"/);
    assert.match(html, />Subscription model · model<\/span>/);
    const unknown = availableSubagentRowMarkup(actor(), { ...state, modelSources: [] });
    assert.match(unknown, /personal \(not checked\)/);
    // With no descriptor to map the id, the chip wears the neutral mark and claims no harness it could not
    // resolve; the source's own text is the label beside it.
    assert.match(unknown, /data-harness-identity=""/);
    assert.match(unknown, /class="harness-identity-mark" viewBox="0 0 24 24"/, 'the neutral mark, not a program\'s own');
    assert.doesNotMatch(unknown, /data-harness-identity="opaque-source"/, 'an opaque source id is not a harness');
    assert.match(unknown, />opaque-source · model<\/span>/, 'the source\'s own text is the label');
});
