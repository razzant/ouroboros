import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import {
    ROUTE_KIND_AGENT_SESSION,
    ROUTE_KIND_API_MODEL,
    compoundSessionEffort,
    configuredApiProviders,
    compoundSessionEffortConflict,
    normalizeRouteSpec,
    routeModelFields,
    routeModelSuggestions,
    routeTargetFromModel,
    serializeRouteSpec,
    sourceIdentityLabel,
} from '../modules/route_editor_primitives.js';
import {
    MAX_AVAILABLE_SUBAGENTS,
    REVIEWER_TICK_CAPTIONS,
    availableSubagentRowMarkup,
    availableSubagentsLoadValue,
    availableSubagentsRenderSignature,
    availableSubagentsSavePayload,
    buildAvailableSubagentsSetting,
    createAvailableSubagentsEditor,
    generatedPreviewCanReplace,
    parseAvailableSubagentsSetting,
    reviewerTickCaption,
    validateAvailableSubagentsSetting,
} from '../modules/subagents_settings.js';
import { toggleHtml } from '../modules/agents_list_view.js';
import {
    lastReviewRunText, modelTariffText, reviewCostText, reviewMoneyLine, reviewTwinAllowed, rowIdentity, rowMeta, rowStatus, rowTaskRun, sessionRouteVerdict,
} from '../modules/subagent_status_primitives.js';
import { revealNewRow } from '../modules/ui_helpers.js';
import { createAgentModelCatalog } from '../modules/agent_model_catalog.js';
import { overlaid } from './helpers/overlay_page.js';
import { accessEditorDom, apiRow, sessionRow, setting } from './helpers/subagents_editor.js';

const CONTRACT_FIXTURE = JSON.parse(fs.readFileSync(
    new URL('./fixtures/available_subagents_contract.json', import.meta.url),
    'utf8',
));

// An edited catalog is judged for its review pool too; this row keeps that
// pool non-empty on its own engine, so the twin rules under test stay alone.
function poolReviewer(overrides = {}) {
    return apiRow({
        subagent_id: 'pool_reviewer', recommended_use: 'Reviews changes.',
        route: { kind: ROUTE_KIND_API_MODEL, target_id: 'anthropic/claude-opus-5' },
        review_eligible: true, ...overrides,
    });
}

test('canonical parser accepts object or JSON and refuses unknown saved fields', () => {
    const objectResult = parseAvailableSubagentsSetting(setting());
    assert.equal(objectResult.error, '');
    assert.deepEqual(objectResult.setting, setting());

    const textResult = parseAvailableSubagentsSetting(JSON.stringify(setting([apiRow()])));
    assert.equal(textResult.setting.items[0].subagent_id, 'api_scout');

    // Legacy `name` parses and is DROPPED (retired field, 1=A) — the next
    // serialize omits the key, which is the whole migration.
    const legacyNamed = parseAvailableSubagentsSetting(setting([
        apiRow({ name: 'Fast scout' }),
    ]));
    assert.equal(legacyNamed.error, '');
    assert.equal('name' in legacyNamed.setting.items[0], false);

    const unknown = parseAvailableSubagentsSetting({ ...setting(), surprise: true });
    assert.equal(unknown.setting, null);
    assert.match(unknown.error, /unknown field: surprise/);
    // A damaged value shows a piece of itself, a field or a stable ID of the owner's: the sentence is asked for, never those.
    const damaged = ['{"note": Alice}', { ...setting(), alice: 1 }, setting([{ ...apiRow(), alice: 1 }]), setting([apiRow({ route: { ...apiRow().route, alice: 1 } })]),
        setting([apiRow({ subagent_id: 'alice' }), apiRow({ subagent_id: 'alice' })])];
    const { page, asked } = overlaid(() => damaged.map((saved) => `<p>${parseAvailableSubagentsSetting(saved).error}</p>`).join(''));
    assert.match(page.textContent, /saved value is not valid JSON: .+saved value is invalid: Subagent 2 repeats stable ID “alice”\.$/);
    assert.deepEqual(asked.filter((key) => /alice/i.test(key)), []);
    for (const key of ['saved value is not valid JSON: {error}', 'row {n} has unknown field: {field}', 'Subagent {n1} repeats stable ID “{quoted2}”.']) assert.ok(asked.includes(key), key);

    const rowUnknown = parseAvailableSubagentsSetting(setting([{ ...apiRow(), role: 'scout' }]));
    assert.equal(rowUnknown.setting, null);
    assert.match(rowUnknown.error, /unknown field: role/);

    const routeUnknown = parseAvailableSubagentsSetting(setting([
        apiRow({ route: { ...apiRow().route, base_url: 'https://example.test' } }),
    ]));
    assert.equal(routeUnknown.setting, null);
    assert.match(routeUnknown.error, /route has unknown field: base_url/);

    const badKind = parseAvailableSubagentsSetting(setting([
        apiRow({ route: { kind: 'api_chat', target_id: 'openai/gpt-5.6-luna' } }),
    ]));
    assert.equal(badKind.setting, null);
    assert.match(badKind.error, /unsupported route kind/);

    const apiPin = parseAvailableSubagentsSetting(setting([
        apiRow({ route: {
            kind: 'api_model', target_id: 'openai/gpt-5.6-luna',
            credential_profile_id: 'must-not-ride-api',
        } }),
    ]));
    assert.equal(apiPin.setting, null);
    assert.match(apiPin.error, /account pin on an API route/);
});

test('the shared strict contract fixture has the same accept/reject boundary in the UI', () => {
    for (const fixture of CONTRACT_FIXTURE.valid) {
        const parsed = parseAvailableSubagentsSetting(fixture.value);
        assert.ok(parsed.setting, `${fixture.name}: ${parsed.error}`);
    }
    for (const fixture of CONTRACT_FIXTURE.invalid) {
        const parsed = parseAvailableSubagentsSetting(fixture.value);
        assert.equal(parsed.setting, null, fixture.name);
        assert.ok(parsed.error, fixture.name);
    }

    assert.equal(compoundSessionEffort('agy=gemini-3.7-flash-high-fast'), 'high');
    assert.equal(
        compoundSessionEffortConflict('cursor=gpt-5.6-sol-high-fast', 'medium'),
        'high',
    );
});

test('an unloaded or malformed view cannot replace the owner setting', () => {
    assert.deepEqual(availableSubagentsSavePayload({ loaded: false, setting: setting() }), {});
    assert.deepEqual(availableSubagentsSavePayload({
        loaded: false,
        parseError: 'invalid JSON',
        setting: setting(),
    }), {});
    assert.deepEqual(availableSubagentsSavePayload({ loaded: true, setting: setting([apiRow()]) }), {
        OUROBOROS_SUBAGENTS: setting([apiRow()]),
    });
});

test('a list that could not be loaded says so and is never read as an empty one', () => {
    const editor = createAvailableSubagentsEditor({ doc: null, win: null });
    editor.load(undefined, { source: 'undecided' });
    assert.match(editor.validate()[0], /was not loaded/);
    assert.equal(editor.loaded, false);

    editor.load({ enabled: true, items: [{ ...apiRow(), recommended_use: 7 }] }, { source: 'configured' });
    assert.match(editor.validate()[0], /recommended use must be a string/);
    assert.equal(editor.loaded, false);
    editor.load(setting([apiRow()]), { source: 'configured' });
    assert.deepEqual(editor.validate(), []);
});

test('loaded saved rows remain collectible when live status is unavailable', () => {
    const store = {
        error: 'agent service offline',
        snapshot: null,
        facet: () => 'transport_error',
        subscribe: () => () => {},
        refresh: async () => {},
    };
    const editor = createAvailableSubagentsEditor({ store, doc: null, win: null });
    editor.load(setting([sessionRow()]), { source: 'configured' });
    assert.deepEqual(editor.setting, setting([sessionRow()]));
});

test('validation protects stable unique IDs, route shape, effort and the row limit', () => {
    assert.deepEqual(validateAvailableSubagentsSetting(setting()), []);
    assert.match(validateAvailableSubagentsSetting(setting([
        apiRow(), apiRow({ name: 'duplicate' }),
    ])).join(' '), /repeats stable ID/);
    assert.match(validateAvailableSubagentsSetting(setting([
        apiRow({ subagent_id: 'bad id' }),
    ])).join(' '), /stable ID/);
    assert.match(validateAvailableSubagentsSetting(setting([
        apiRow({ route: { kind: 'api_chat', target_id: 'x' } }),
    ])).join(' '), /API model or Agent session/);
    assert.match(validateAvailableSubagentsSetting(setting([
        apiRow({ effort: 'enormous' }),
    ])).join(' '), /unsupported reasoning effort/);
    assert.deepEqual(validateAvailableSubagentsSetting(setting([
        apiRow({ effort: 'ultra' }),
    ])), []);
    assert.deepEqual(validateAvailableSubagentsSetting(setting([
        apiRow({ subagent_id: 'owner.scout' }),
    ])), []);
    assert.match(validateAvailableSubagentsSetting(setting([
        sessionRow({ route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=' } }),
    ])).join(' '), /harness=model/);
    // The ceiling is the catalog's (MAX_CONFIGURED_SUBAGENTS, every saved row, switched
    // off or not); the message quotes the module constant.
    const tooMany = Array.from({ length: MAX_AVAILABLE_SUBAGENTS + 1 }, (_, index) =>
        apiRow({ subagent_id: `actor_${index}` }));
    assert.match(validateAvailableSubagentsSetting(setting(tooMany)).join(' '),
        new RegExp(`at most ${MAX_AVAILABLE_SUBAGENTS}\\b`));
});

test('the catalog holds 50 rows, switched off or not: 26 to 50 load whole, a 51st is refused on read and on save', () => {
    assert.equal(MAX_AVAILABLE_SUBAGENTS, 50);
    const rows = (length) => Array.from({ length }, (_, index) => apiRow({
        subagent_id: `actor_${index}`, route: { kind: ROUTE_KIND_API_MODEL, target_id: `openai/model-${index}` },
        ...(index % 3 === 2 ? { enabled: false } : {}),
    }));
    for (const length of [26, 27, 49, 50]) {
        const loaded = parseAvailableSubagentsSetting(setting(rows(length)));
        assert.equal(loaded.error, '');
        assert.deepEqual(loaded.setting.items, rows(length), 'every row, in order, with its fields');
        assert.deepEqual(validateAvailableSubagentsSetting(loaded.setting, { uniqueEngines: true }), []);
    }
    assert.match(parseAvailableSubagentsSetting(setting(rows(51))).error, /more than 50 rows/);
    assert.deepEqual(validateAvailableSubagentsSetting(setting(rows(51))), ['Available subagents supports at most 50 rows.']);
    // Setup: Add and Duplicate each reach the 50th row; a full list holds both (aria-disabled, so their hints stay
    // reachable: agents_settings.test.js) and neither adds a 51st. No sentence joins the list's own lines.
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    const held = () => [/data-subagent-add\s+aria-disabled="true"/.test(dom.html()),
        dom.row(0).html.includes('aria-disabled="true">Duplicate'), /data-subagent-(add|duplicate)[^>]*\sdisabled[\s>=]/.test(dom.html())];
    editor.load(setting(rows(49)));
    assert.deepEqual(held(), [false, false, false]);
    dom.toolbar.add.emit('click', '');
    assert.equal(editor.setting.items.length, 50);
    assert.match(dom.html(), /<span class="available-subagents-count">50\/50<\/span>/);
    assert.deepEqual(held(), [true, true, false]);
    assert.doesNotMatch(dom.html(), /holds at most/);
    dom.toolbar.add.emit('click', '');
    dom.row(49).querySelector('[data-subagent-duplicate]').emit('click');
    assert.equal(editor.setting.items.length, 50);
    editor.load(setting(rows(49)));
    dom.row(0).querySelector('[data-subagent-duplicate]').emit('click');
    assert.equal(editor.setting.items.length, 50);
    assert.deepEqual(held(), [true, true, false]);
    editor.destroy();
});

test('Settings loads the backend migration candidate when no new setting is materialized', () => {
    const candidate = setting([apiRow()]);
    assert.deepEqual(availableSubagentsLoadValue({
        OUROBOROS_SUBAGENTS: '',
        _meta: { available_subagents: { source: 'undecided', candidate } },
    }), candidate);
    const configured = JSON.stringify(setting([sessionRow()]));
    assert.equal(availableSubagentsLoadValue({
        OUROBOROS_SUBAGENTS: configured,
        _meta: { available_subagents: { candidate } },
    }), configured);
});

test('a clean undecided Settings draft is enriched from connected status through preview', async () => {
    const requests = [];
    const store = {
        error: '',
        snapshot: {
            harnesses: [{ id: 'codex', status: 'ok', models: [{ id: 'gpt-5.6-sol-high' }] }],
            profiles: {
                harnessAccounts: [],
                profiles: [{
                    profile: { harness_id: 'codex', profile_id: 'owner', enabled: true },
                    status: { verification: 'passed' },
                }],
            },
        },
        facet: () => 'ok',
        subscribe: () => () => {},
        refresh: async () => {},
    };
    const editor = createAvailableSubagentsEditor({
        store,
        doc: null,
        win: null,
        previewGenerated: async (request) => {
            requests.push(request);
            return {
                available_subagents: setting([sessionRow()]),
                source: 'onboarding_default',
                diagnostics: [],
            };
        },
    });
    editor.load(setting([apiRow()]), { source: 'undecided' });

    await editor.reloadStatus();

    assert.deepEqual(requests, [{ subscriptionsConnected: true }]);
    assert.equal(editor.setting.items[0].subagent_id, 'codex_builder');
    assert.equal(editor.dirty, false);
});

test('a status reload does not await the preview, and only the newest preview lands', async () => {
    const releases = [];
    const store = {
        error: '',
        snapshot: { profiles: { harnessAccounts: [], profiles: [] }, harnesses: [] },
        facet: () => 'ok',
        subscribe: () => () => {},
        refresh: async () => {},
    };
    const editor = createAvailableSubagentsEditor({
        store,
        doc: null,
        win: null,
        previewGenerated: () => new Promise((resolve) => { releases.push(resolve); }),
    });
    editor.load(setting([apiRow()]), { source: 'undecided' });

    await editor.reloadStatus();
    assert.equal(releases.length, 1, 'preview starts in the background');
    assert.equal(editor.setting.items[0].subagent_id, 'api_scout');

    // A second preview is asked for while the first is in flight: the older answer is dropped.
    const refresh = editor.refreshGeneratedPreview({ force: true });
    assert.equal(releases.length, 2);
    releases.shift()({ available_subagents: setting([apiRow({ subagent_id: 'stale' })]), source: 'onboarding_default', diagnostics: [] });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(editor.setting.items[0].subagent_id, 'api_scout');
    releases.shift()({
        available_subagents: setting([sessionRow()]),
        source: 'onboarding_default',
        diagnostics: [],
    });
    assert.equal(await refresh, true);
    assert.equal(editor.setting.items[0].subagent_id, 'codex_builder');
});

test('a late generated preview cannot replace a newly loaded configured document', async () => {
    let releasePreview;
    const store = {
        error: '',
        snapshot: { profiles: { harnessAccounts: [], profiles: [] }, harnesses: [] },
        facet: () => 'ok',
        subscribe: () => () => {},
        refresh: async () => {},
    };
    const editor = createAvailableSubagentsEditor({
        store,
        doc: null,
        win: null,
        previewGenerated: () => new Promise((resolve) => { releasePreview = resolve; }),
    });
    editor.load(setting([apiRow()]), { source: 'undecided' });
    const pending = editor.reloadStatus();
    while (!releasePreview) await new Promise((resolve) => setImmediate(resolve));
    editor.load(setting([sessionRow()]), { source: 'configured' });
    releasePreview({
        available_subagents: setting([apiRow({ subagent_id: 'stale' })]),
        source: 'onboarding_default',
        diagnostics: [],
    });
    await pending;

    assert.equal(editor.setting.items[0].subagent_id, 'codex_builder');
});

test('save never fabricates or carries a name — the field is retired (1=A)', () => {
    const built = buildAvailableSubagentsSetting(setting([
        apiRow({ subagent_id: 'fast_research', name: 'Legacy Label', recommended_use: '  owner text  ' }),
    ]));
    assert.equal(built.items[0].subagent_id, 'fast_research');
    assert.equal('name' in built.items[0], false);
    assert.equal(built.items[0].recommended_use, '  owner text  ');
});

test('the editor shows a numbered row and only one owner-authored prose field', () => {
    const html = availableSubagentRowMarkup(apiRow(), {
        catalogKnown: false,
        accountsKnown: false,
        quotaKnown: false,
        statusError: '',
        snapshot: null,
    }, 2);

    assert.match(html, /class="available-subagent-heading"[^>]*>Subagent 3</);
    assert.match(html, />Description\s*<textarea\b[^>]*data-subagent-field="recommended_use"/);
    assert.equal((html.match(/<textarea\b/g) || []).length, 1);
    // Setup asks its question under the field, where it stays readable while the person writes; the field holds no example.
    assert.doesNotMatch(html.match(/<textarea\b[^>]*>/)[0], /placeholder=/);
    assert.match(html, /<span class="ui-field-help" id="actor-api_scout-recommended_use-help">When should Ouroboros choose this subagent\?<\/span><\/label>/);
    assert.doesNotMatch(html, /data-subagent-field="(?:id|name)"/);
    assert.doesNotMatch(html, />Stable ID<|<label>Name/);
    assert.match(html, /data-subagent-field="model"/);
    assert.match(html, /aria-labelledby="available-subagent-api_scout-heading"/);
    assert.match(html, /aria-label="Duplicate Subagent 3"/);
});

test('a form-saved on/off, the reviewer mark and the re-check mark are the shared check box', () => {
    const html = availableSubagentRowMarkup(apiRow(), {
        catalogKnown: false, accountsKnown: false, quotaKnown: false, statusError: '', snapshot: null,
    }, 0);
    const boxes = (html.match(/<input\b[^>]*type="checkbox"[^>]*>/g) || []).filter((tag) => !/role="switch"/.test(tag));
    assert.ok(boxes.length >= 3, boxes.join('\n'));
    for (const tag of boxes) assert.match(tag, /class="[^"]*\bui-checkbox\b/, tag);
    // An unsaved agent's page builds its Available and Reviewer fields through the same builder; a saved one switches.
    for (const field of ['enabled', 'review_eligible']) {
        assert.match(toggleHtml(field, 'Reviewer', false, false), /^<input class="ui-checkbox" type="checkbox"/);
        assert.match(toggleHtml(field, 'Reviewer', true, true), /^<label class="ui-switch"><input [^>]*role="switch"/);
    }
});

test('API and session rows render different controls; account belongs only to session', () => {
    const state = {
        catalogKnown: true,
        accountsKnown: true,
        statusError: '',
        snapshot: {
            harnesses: [{
                id: 'codex', display_name: 'Codex', status: 'ok',
                models: [{ id: 'gpt-5.6-sol-high' }],
            }],
            profiles: {
                harnessAccounts: [],
                profiles: [{
                    profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true },
                    status: { verification: 'passed' },
                }],
            },
        },
    };
    const apiHtml = availableSubagentRowMarkup(apiRow(), state);
    assert.match(apiHtml, /aria-label="API model for Subagent 1"/);
    assert.doesNotMatch(apiHtml, /data-subagent-field="account"/);

    const sessionHtml = availableSubagentRowMarkup(sessionRow(), state);
    assert.match(sessionHtml, /aria-label="Agent session model for Subagent 1"/);
    assert.match(sessionHtml, /data-subagent-field="account"/);
    assert.match(sessionHtml, />Account <select[^>]*data-subagent-field="account"[\s\S]*>lagoon \(pinned\)</);
});

test('saved unavailable session route and account remain selectable', () => {
    const state = {
        catalogKnown: true,
        accountsKnown: true,
        statusError: '',
        snapshot: { harnesses: [], profiles: { harnessAccounts: [], profiles: [] } },
    };
    const html = availableSubagentRowMarkup(sessionRow(), state);
    // The saved harness keeps its display name (the catalog's table), never the raw id (U097).
    assert.match(html, />Codex \(agent\) · not in discovery</);
    assert.doesNotMatch(html, />codex \(/);
    assert.match(html, /gpt-5.6-sol-high \(not in discovery\)/);
    assert.match(html, />lagoon \(not in discovery\)</);
    assert.match(html, /currently unavailable/);
});

test('session status never calls a missing model or failed pin available', () => {
    const state = {
        catalogKnown: true,
        accountsKnown: true,
        quotaKnown: true,
        statusError: '',
        snapshot: {
            harnesses: [{
                id: 'codex', status: 'ok', enabled: true,
                models: [{ id: 'different-model' }],
            }],
            profiles: { harnessAccounts: [], profiles: [{
                profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true },
                status: { verification: 'passed' },
            }] },
            quota: [],
        },
    };
    const missingModel = availableSubagentRowMarkup(sessionRow(), state);
    assert.match(missingModel, /selected model gpt-5\.6-sol-high currently unavailable/);
    assert.doesNotMatch(missingModel, /available now/);

    state.snapshot.profiles.profiles[0].status.verification = 'failed';
    assert.match(availableSubagentRowMarkup(sessionRow(), state), /pinned account lagoon currently unavailable/,
        'a failed pin is the named cause even when the model is absent too');
    state.snapshot.harnesses[0].models = [{ id: 'gpt-5.6-sol-high' }];
    const failedPin = availableSubagentRowMarkup(sessionRow(), state);
    assert.match(failedPin, /pinned account lagoon currently unavailable/);
    assert.doesNotMatch(failedPin, /available now/);
});

test('session status uses model-scoped quota and keeps missing quota as not proven', () => {
    const state = {
        catalogKnown: true,
        accountsKnown: true,
        quotaKnown: false,
        statusError: '',
        snapshot: {
            harnesses: [{
                id: 'codex', status: 'ok', enabled: true,
                models: [{ id: 'gpt-5.6-sol-high' }],
            }],
            profiles: { harnessAccounts: [], profiles: [{
                profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true },
                status: { verification: 'passed' },
            }] },
            quota: [],
        },
    };
    assert.match(availableSubagentRowMarkup(sessionRow(), state), /quota not checked/);
    assert.doesNotMatch(availableSubagentRowMarkup(sessionRow(), state), /available now/);

    state.quotaKnown = true;
    state.snapshot.availability_scope = { model: 'gpt-5.6-sol-high', requestKind: 'text', basis: 'quota_block' };
    state.snapshot.quota = [{
        subject: { harness: 'codex', subject_id: 'lagoon' },
        freshness: 'fresh',
        availability: { state: 'exhausted', resets_at: '2099-01-01T00:00:00Z' },
        constraints: [{
            applies_to_models: ['gpt-5.6-sol'], used_ratio: 1, resets_at: '2099-01-01T00:00:00Z',
        }],
    }];
    const exhausted = availableSubagentRowMarkup(sessionRow(), state);
    assert.match(exhausted, /pinned account lagoon limit reached/);
    assert.doesNotMatch(exhausted, /available now/);

    state.snapshot.quota[0].constraints[0].applies_to_models = ['other-model'];
    assert.match(availableSubagentRowMarkup(sessionRow(), state), /pinned account lagoon limit reached/);
    state.snapshot.quota[0].availability = { state: 'available', resets_at: null };
    // A model-scoped window alone witnesses no measurement of this request (OB1851).
    assert.match(availableSubagentRowMarkup(sessionRow(), state), /quota availability not proven/);
    state.snapshot.quota[0].constraints.push({ id: 'primary', used_ratio: 0.2 });
    assert.match(availableSubagentRowMarkup(sessionRow(), state), /available now/);
});

test('session render signature follows account-pool routing verdict changes', () => {
    const state = {
        loaded: true, parseError: '', setting: setting([apiRow(), sessionRow({
            route: {
                kind: ROUTE_KIND_AGENT_SESSION,
                target_id: 'codex=gpt-5.6-sol-high',
                credential_profile_id: '',
            },
        })]), baseline: 'saved',
        source: 'configured', diagnostics: [], statusError: '', catalogKnown: true,
        accountsKnown: true, quotaKnown: true, apiModels: [],
        snapshot: {
            harnesses: [{
                id: 'codex', status: 'ok', enabled: true,
                models: [{ id: 'gpt-5.6-sol-high' }],
            }],
            profiles: {
                profiles: [{
                    profile: { harness_id: 'codex', profile_id: 'p1', enabled: true },
                    status: { verification: 'passed' },
                }],
                harnessAccounts: [],
                accountPools: [{ harness_id: 'codex', next_up: { kind: 'profile', profile_id: 'p1' } }],
            },
            quota: [],
        },
    };
    const available = availableSubagentsRenderSignature(state);
    state.snapshot.profiles.accountPools[0].next_up = { kind: 'none' };
    assert.notEqual(availableSubagentsRenderSignature(state), available);
});

test('session render signature waits for an engine verdict instead of inferring cooldown expiry', () => {
    const cooldownUntil = Date.parse('2030-01-01T00:00:00Z');
    const state = {
        loaded: true, parseError: '', setting: setting(), baseline: 'saved',
        source: 'configured', diagnostics: [], statusError: '', catalogKnown: true,
        accountsKnown: true, quotaKnown: true, apiModels: [],
        snapshot: {
            harnesses: [{
                id: 'codex', status: 'ok', enabled: true,
                models: [{ id: 'gpt-5.6-sol-high' }],
            }],
            profiles: { profiles: [{
                profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true },
                status: { verification: 'passed' },
            }] },
            quota: [{
                subject: { harness: 'codex', subject_id: 'lagoon' },
                freshness: 'fresh', constraints: [{
                    cooldown_until: '2030-01-01T00:00:00Z', applies_to_models: ['gpt-5.6-sol'],
                }],
            }],
        },
    };
    const cooling = availableSubagentsRenderSignature(state, cooldownUntil - 1);
    assert.equal(availableSubagentsRenderSignature(state, cooldownUntil + 1), cooling);
    state.snapshot.availability_scope = { model: 'gpt-5.6-sol-high', requestKind: 'text', basis: 'quota_block' };
    state.snapshot.quota[0].availability = { state: 'available' };
    state.snapshot.quota[0].constraints.push({ id: 'primary', used_ratio: 0.2 });
    assert.notEqual(availableSubagentsRenderSignature(state, cooldownUntil + 1), cooling);
});

test('last actual execution uses the one typed receipt and only its exact actor id', () => {
    const state = {
        catalogKnown: false,
        accountsKnown: false,
        quotaKnown: false,
        statusError: '',
        snapshot: {
            harnesses: [], profiles: {}, quota: [],
            subagent_last_delegation: {
                selected_subagent_id: 'codex_builder',
                route: 'codex',
                requested_model: 'gpt-5.6-sol-high',
                applied_model: 'GPT-5.6 Sol High',
                requested_profile: 'lagoon',
                applied_profile: 'lagoon',
                run_id: 'run-1',
                ts: new Date().toISOString(),
            },
        },
    };
    const matching = availableSubagentRowMarkup(sessionRow(), state);
    assert.match(matching, /<dt>Last task run<\/dt><dd data-i18n-authored>Settings not reported · codex session/);
    assert.match(matching, /GPT-5\.6 Sol High/);
    assert.match(matching, /account lagoon/);

    const other = availableSubagentRowMarkup(sessionRow({ subagent_id: 'other' }), state);
    assert.match(other, /<div hidden data-subagent-last-task><dt>Last task run<\/dt><dd data-i18n-authored><\/dd>/);

    state.snapshot.subagent_last_delegation.applied_model = '';
    state.snapshot.subagent_last_delegation.applied_profile = '';
    const oldReceipt = availableSubagentRowMarkup(sessionRow(), state);
    assert.match(oldReceipt, /<dd data-i18n-authored>Settings not reported · codex session · model not disclosed/);
    assert.doesNotMatch(oldReceipt, /Last task run<\/dt><dd[^>]*>[^<]*gpt-5\.6-sol-high/);
    assert.doesNotMatch(oldReceipt, /Last task run<\/dt><dd[^>]*>[^<]*account lagoon/);
});

test('preview replaces only a clean generated baseline', () => {
    assert.equal(generatedPreviewCanReplace({ dirty: false, parsedSetting: setting() }), true);
    assert.equal(generatedPreviewCanReplace({ dirty: true, parsedSetting: setting() }), false);
    assert.equal(generatedPreviewCanReplace({ dirty: false, parsedSetting: null }), false);

    const editor = createAvailableSubagentsEditor({ doc: null, win: null });
    editor.load(setting([apiRow()]), { source: 'onboarding_default' });
    const result = editor.applyGeneratedPreview({
        available_subagents: setting([sessionRow()]),
        source: 'onboarding_default',
        diagnostics: [],
    });
    assert.equal(result.applied, true);
    assert.equal(editor.setting.items[0].subagent_id, 'codex_builder');
});

test('dated API failures stay informational and bind to the exact execution choices', () => {
    const row = apiRow({ processing_preference: 'standard' });
    const state = { snapshot: { subagent_last_delegation: { latest_by_subagent: {
        api_scout: { selected_subagent_id: 'api_scout', route: 'api_model',
            requested_model: row.route.target_id, applied_model: '', outcome: 'failed',
            failure_code: 'quota_exhausted', ts: '2026-09-18T12:00:00Z', occurred_at: '2026-09-18T12:00:00Z',
            identity: { ...row.route, credential_profile_id: '', effort: 'high', processing_preference: 'standard' } },
    } } } };
    const run = rowTaskRun(row, state);
    assert.deepEqual(rowMeta(row, state, []), { text: '', tone: '' }, 'a past failure is history, not a current meta line');
    assert.match(run, /^API model.*failed \(quota_exhausted\).*2026-09-18/);
    assert.equal(rowTaskRun({ ...row, recommended_use: 'Changed description' }, state), run);
    for (const changed of [
        { ...row, effort: 'low' },
        { ...row, processing_preference: 'flex' },
        { ...row, route: { ...row.route, target_id: 'another-model' } },
        { ...row, route: { ...row.route, credential_profile_id: 'another-account' } },
    ]) assert.match(rowTaskRun(changed, state), /^Earlier settings · /);
    const oldStatus = rowStatus(row, state);
    delete state.snapshot.subagent_last_delegation;
    assert.deepEqual(rowStatus(row, state), oldStatus, 'history never changes live admission/status');
});

test('a typed preview refusal stays typed and cannot become an empty fictional draft', () => {
    const editor = createAvailableSubagentsEditor({ doc: null, win: null });
    editor.setPreviewFailure({
        message: 'preview refused',
        body: {
            code: 'subagent_preview_unavailable',
            diagnostics: { errors: [{ code: 'catalog_unread', message: 'Model catalog was not read.' }] },
        },
    });
    assert.equal(editor.loaded, false);
    assert.match(editor.parseError, /subagent_preview_unavailable: preview refused/);
    assert.match(editor.parseError, /catalog_unread: Model catalog was not read/);
    assert.match(editor.validate()[0], /subagent_preview_unavailable/);
});

test('shared route primitive preserves each semantic owner account spelling', () => {
    const normalizedReviewer = normalizeRouteSpec({
        kind: 'agent_session', target_id: 'codex=gpt-5.6-sol-high', profile_id: 'review-account',
    });
    assert.equal(normalizedReviewer.credential_pin, 'review-account');
    assert.deepEqual(serializeRouteSpec(normalizedReviewer, {
        apiKind: 'api_chat', credentialField: 'profile_id',
    }), {
        kind: 'agent_session',
        target_id: 'codex=gpt-5.6-sol-high',
        profile_id: 'review-account',
    });
    assert.deepEqual(serializeRouteSpec(sessionRow().route, {
        apiKind: ROUTE_KIND_API_MODEL,
        credentialField: 'credential_profile_id',
    }), sessionRow().route);
});

// IMPL_SPEC §5, verbatim: the Reviewer tick means whose agreement counts, said per saved strictness.
const TICK = {
    advisory: 'Counts when chosen: for each check Ouroboros asks one, several or all reviewers and writes why; it never skips a check that is owed.',
    cyber_pro: 'Trusted to judge: Ouroboros decides whom to ask, if anyone; reviews inform and never block.',
};

test('the Reviewer tick caption is one line per Access: Cyber Pro trusts the judgment, every other level counts when chosen', () => {
    assert.deepEqual({ ...REVIEWER_TICK_CAPTIONS }, TICK);
    for (const access of ['light', 'advanced', 'pro']) assert.equal(reviewerTickCaption(access), TICK.advisory, access);
    assert.equal(reviewerTickCaption('cyber_pro'), TICK.cyber_pro);
    assert.equal(reviewerTickCaption(' Cyber_Pro '), TICK.cyber_pro);
    // The shipped default (advanced) when the document names no Access.
    assert.equal(reviewerTickCaption(undefined), TICK.advisory);
    for (const caption of Object.values(TICK)) assert.doesNotMatch(caption, /\n/);
});

test('revealNewRow scrolls the shortest distance and focuses the named field without a second scroll', () => {
    // docs/DESIGN.md "List editors": a freshly added entry is scrolled into
    // view without animation and takes the caret. Both arguments are the
    // caller's; a stub or detached node without the DOM methods is tolerated.
    const calls = [];
    const row = { scrollIntoView: (opts) => calls.push(['scroll', opts]) };
    const field = { focus: (opts) => calls.push(['focus', opts]) };
    revealNewRow(row, field);
    assert.deepEqual(calls, [
        ['scroll', { block: 'nearest' }],
        ['focus', { preventScroll: true }],
    ]);
    assert.doesNotThrow(() => revealNewRow({}, null));
    assert.doesNotThrow(() => revealNewRow(null, {}));
});

const QUIET_STATE = Object.freeze({
    snapshot: null, catalogKnown: false, accountsKnown: false, quotaKnown: false,
    dirty: false, baseline: 'saved', saveAttempted: false,
});

test('the card head carries the ordinal, the route mark, one availability word and the actions', () => {
    // docs/DESIGN.md §6 row anatomy on the open card: one primary thing (the
    // ordinal), the harness mark, a dot + one availability word (the sentence in
    // its title; saved/draft intent is one editor fact), Reviewer and actions docked right.
    const html = availableSubagentRowMarkup(sessionRow(), QUIET_STATE, 2);
    const head = html.slice(html.indexOf('available-subagent-head'), html.indexOf('available-subagent-purpose'));
    assert.match(head, /class="available-subagent-heading"[^>]*>Subagent 3</);
    assert.match(head, /available-subagent-route-identity-wrap/);
    assert.match(head, /class="settings-inline-status" data-subagent-status data-tone="neutral" title="Agent session · live availability not checked">Not checked</);
    assert.match(head, /data-subagent-duplicate/);
    assert.match(head, /data-subagent-remove/);
    assert.match(html, /<textarea\b[^>]*data-subagent-field="recommended_use" rows="1"/);
    assert.equal((html.match(/<textarea/g) || []).length, 1);
    // A routed row with no run evidence carries no meta band at all.
    assert.match(html, /data-subagent-meta[^>]*hidden/);
    assert.doesNotMatch(html, /data-invalid/);
    // An API model's availability is only known when a child starts: the
    // second word says that instead of repeating the route mark beside it.
    const api = availableSubagentRowMarkup(apiRow(), { ...QUIET_STATE, dirty: true }, 0);
    assert.match(api, /data-tone="neutral" title="OpenRouter API model · availability is checked when a child starts">Checked at start</);
});

test('a fresh row invites instead of erroring until the owner tries to save', () => {
    const fresh = {
        subagent_id: 'subagent_new', recommended_use: '',
        route: { kind: ROUTE_KIND_API_MODEL, target_id: '' },
    };
    const before = availableSubagentRowMarkup(fresh, QUIET_STATE, 3);
    assert.doesNotMatch(before, /data-invalid/);
    assert.doesNotMatch(before, /data-tone="error"/);
    assert.match(before, /data-subagent-meta[^>]*>Choose how this subagent runs: an API model or an agent session\.</);

    // A save attempt judges the rows that existed then (`_uiAttempted`) …
    const judged = availableSubagentRowMarkup({ ...fresh, _uiAttempted: true }, { ...QUIET_STATE, saveAttempted: true }, 3);
    assert.match(judged, /<article[^>]*data-invalid/);
    assert.match(judged, /data-subagent-meta data-tone="error"[^>]*>Subagent 4 needs a model or agent-session route\.</);
    // … while an entry added AFTER that attempt is an invitation again.
    const later = availableSubagentRowMarkup(fresh, { ...QUIET_STATE, saveAttempted: true }, 4);
    assert.doesNotMatch(later, /data-invalid/);
    assert.match(later, /data-subagent-meta[^>]*>Choose how this subagent runs/);
});

test('validate() stays pure and names rows the way the cards do', () => {
    const editor = createAvailableSubagentsEditor({ doc: null, win: null });
    editor.load(setting([apiRow()]), { source: 'configured' });
    assert.deepEqual(editor.validate(), []);
    // The Save button reports the attempt; the validator itself changes nothing
    // and a host-less editor (node tests, detached panel) tolerates the note.
    assert.doesNotThrow(() => editor.noteSaveAttempt());
    assert.deepEqual(editor.validate(), []);
    assert.deepEqual(editor.setting, setting([apiRow()]));

    const unrouted = validateAvailableSubagentsSetting(setting([
        apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: '' } }),
    ]));
    assert.deepEqual(unrouted, ['Subagent 1 needs a model or agent-session route.']);
    const errors = validateAvailableSubagentsSetting(setting([apiRow(), apiRow()]));
    assert.match(errors[0], /^Subagent 2 repeats stable ID/);
    assert.doesNotMatch(errors.join(' '), /\bRow \d/);
});

test('sessionRouteVerdict decides label, tone and sentence together', () => {
    const unchecked = sessionRouteVerdict(sessionRow(), { catalogKnown: false, accountsKnown: false });
    assert.deepEqual(unchecked, {
        label: 'Not checked', tone: 'neutral', text: 'Agent session · live availability not checked', reason: '',
    });
    const gone = { catalogKnown: true, accountsKnown: true, quotaKnown: true, snapshot: { harnesses: [] } };
    const missing = sessionRouteVerdict(sessionRow(), gone);
    assert.deepEqual(missing, { label: 'Unavailable', tone: 'warn', text: 'codex · currently unavailable', reason: '' });
});

test('the verdict reads a reviewer row pin, spelled profile_id, not only the roster spelling', () => {
    // Review-lane rows serialize their account pin as `profile_id`; roster rows
    // use `credential_profile_id`. Reading one spelling judged every pinned
    // reviewer row as unpinned — a worse falsehood than saying nothing.
    const state = {
        catalogKnown: true, accountsKnown: true, quotaKnown: true, statusError: '',
        snapshot: {
            availability_scope: { model: 'gpt-5.6-sol-high', requestKind: 'text', basis: 'quota_block' },
            harnesses: [{ id: 'codex', status: 'ok', enabled: true, models: [{ id: 'gpt-5.6-sol-high' }] }],
            profiles: { harnessAccounts: [], profiles: [{
                profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true },
                status: { verification: 'failed' },
            }] },
            quota: [],
        },
    };
    const reviewerRow = { route: {
        kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-5.6-sol-high', profile_id: 'lagoon',
    } };
    const live = sessionRouteVerdict(reviewerRow, state);
    assert.equal(live.label, 'Unavailable');
    assert.match(live.text, /pinned account lagoon currently unavailable/);
});

function pinnedAccountState(verification) {
    return {
        ...QUIET_STATE, catalogKnown: true, accountsKnown: true, quotaKnown: true, statusError: '',
        snapshot: {
            availability_scope: { model: 'gpt-5.6-sol-high', requestKind: 'text', basis: 'quota_block' },
            harnesses: [{ id: 'codex', status: 'ok', enabled: true, models: [{ id: 'gpt-5.6-sol-high' }] }],
            profiles: { harnessAccounts: [], profiles: [{
                profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true }, status: { verification },
            }] },
            quota: [{ subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
                availability: { state: 'available' }, constraints: [{ id: 'primary', used_ratio: 0.2 }] }],
        },
    };
}
const PINNED_UNAVAILABLE = 'codex · pinned account lagoon currently unavailable';

test('a row that will not run says why in a visible line and keeps its title', () => {
    // A phone, the Telegram mini app or a touch screen has no hover: the title alone hid the reason.
    const blocked = availableSubagentRowMarkup(sessionRow(), pinnedAccountState('failed'), 0);
    assert.match(blocked, new RegExp(`data-subagent-status data-tone="warn" title="${PINNED_UNAVAILABLE}">Unavailable<`));
    assert.match(blocked, new RegExp(
        `<div class="available-subagent-status-reason" data-subagent-status-reason>${PINNED_UNAVAILABLE}</div>`));
    // A row that runs, one not checked yet and an API row checked when a child starts carry no reason line.
    for (const html of [
        availableSubagentRowMarkup(sessionRow(), pinnedAccountState('passed'), 0),
        availableSubagentRowMarkup(sessionRow(), QUIET_STATE, 0),
        availableSubagentRowMarkup(apiRow(), pinnedAccountState('failed'), 0),
    ]) assert.match(html, /<div class="available-subagent-status-reason" data-subagent-status-reason hidden><\/div>/);
});

test('the status reason line follows a live status change in place', async () => {
    const store = {
        error: '', snapshot: pinnedAccountState('failed').snapshot,
        facet: () => 'ok', subscribe: () => () => {}, refresh: async () => {},
    };
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ store, doc: dom.doc, win: null });
    editor.load(setting([sessionRow()]));
    await editor.reloadStatus();
    assert.equal(dom.row(0).status.textContent, 'Unavailable');
    assert.deepEqual({ ...dom.row(0).reason }, { textContent: PINNED_UNAVAILABLE, hidden: false });

    store.snapshot = pinnedAccountState('passed').snapshot;
    await editor.reloadStatus();
    assert.equal(dom.row(0).status.textContent, 'Available');
    assert.deepEqual({ ...dom.row(0).reason }, { textContent: '', hidden: true });
});

test('an unpinned verdict intersects the usable accounts with the accounts carrying the model', () => {
    // The live defect this pins: `gpt-5.4` was listed only by `guest`, whose
    // login is not verified, while a sibling account passed — "some account
    // works" and "some account has this model" were both true of DIFFERENT
    // accounts and the row still read Available.
    const snapshot = (models) => ({
        availability_scope: { model: 'gpt-5.4', requestKind: 'text', basis: 'quota_block' },
        harnesses: [{ id: 'codex', status: 'ok', enabled: true, models }],
        profiles: { harnessAccounts: [], profiles: [
            { profile: { harness_id: 'codex', profile_id: 'guest', enabled: true }, status: { verification: '' } },
            { profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true }, status: { verification: 'passed' } },
        ] },
        quota: [{ subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
                availability: { state: 'available' }, constraints: [{ id: 'primary', used_ratio: 0.2 }] }],
    });
    const facets = { catalogKnown: true, accountsKnown: true, quotaKnown: true, statusError: '' };
    const row = { route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-5.4', profile_id: '' } };

    const orphaned = sessionRouteVerdict(row, {
        ...facets, snapshot: snapshot([{ id: 'gpt-5.4', credential_profile_id: 'guest' }]),
    });
    assert.deepEqual(orphaned, { label: 'No account', tone: 'warn', text: 'codex · no usable account currently carries gpt-5.4',
        reason: 'codex · no usable account currently carries gpt-5.4' });
    // The verified account carries it: the verdict is the one it always was.
    const carried = sessionRouteVerdict(row, {
        ...facets, snapshot: snapshot([{ id: 'gpt-5.4', credential_profile_id: 'lagoon' }]),
    });
    assert.equal(carried.label, 'Available');
    // A legacy engine stamps no account on its catalog entries, so it proves no
    // absence: the older, weaker rule stands rather than a new accusation.
    const legacy = sessionRouteVerdict(row, { ...facets, snapshot: snapshot([{ id: 'gpt-5.4' }]) });
    assert.equal(legacy.label, carried.label);
    assert.doesNotMatch(legacy.text, /carries/);
    // No usable account at all keeps today's sentence, unqualified by a model.
    const none = snapshot([{ id: 'gpt-5.4', credential_profile_id: 'guest' }]);
    none.profiles.profiles[1].status.verification = '';
    assert.equal(sessionRouteVerdict(row, { ...facets, snapshot: none }).text,
        'codex · no usable account currently');
});

test('the card status is availability alone; saved/draft intent never repeats per card', () => {
    // docs/DESIGN.md §6: saved/draft intent is ONE editor fact (the toolbar), so a
    // card's word and tone follow availability only, whether the draft is saved,
    // edited or generated; a saved API row stays neutral because an API model is
    // only checked when a child starts.
    const live = {
        catalogKnown: true, accountsKnown: true, quotaKnown: true, statusError: '',
        dirty: false, baseline: 'saved', saveAttempted: false,
        snapshot: {
            availability_scope: { model: 'gpt-5.6-sol-high', requestKind: 'text', basis: 'quota_block' },
            harnesses: [{ id: 'codex', status: 'ok', enabled: true, models: [{ id: 'gpt-5.6-sol-high' }] }],
            profiles: { harnessAccounts: [], profiles: [{
                profile: { harness_id: 'codex', profile_id: 'lagoon', enabled: true },
                status: { verification: 'passed' },
            }] },
            quota: [{ subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
                availability: { state: 'available' }, constraints: [{ id: 'primary', used_ratio: 0.2 }] }],
        },
    };
    assert.match(availableSubagentRowMarkup(sessionRow(), live, 0),
        /data-tone="ok" title="codex · available now[^"]*">Available</);
    assert.match(availableSubagentRowMarkup(sessionRow(), { ...live, dirty: true }, 0),
        /data-tone="ok" title="codex · available now[^"]*">Available</);
    assert.match(availableSubagentRowMarkup(sessionRow(), { ...live, baseline: 'generated' }, 0),
        /data-tone="ok"[^>]*>Available</);
    assert.match(availableSubagentRowMarkup(apiRow(), live, 0), /data-tone="neutral"[^>]*>Checked at start</);
});

test('actor access defaults to full and round-trips an explicit lower choice', () => {
    const defaults = setting([apiRow(), sessionRow()]);
    const explicit = setting([apiRow(), sessionRow({ access: 'workspace_write' })]);
    assert.deepEqual(parseAvailableSubagentsSetting(explicit).setting, explicit);
    assert.notDeepEqual(buildAvailableSubagentsSetting(parseAvailableSubagentsSetting(explicit).setting),
        buildAvailableSubagentsSetting(parseAvailableSubagentsSetting(defaults).setting));
    const readonly = setting([sessionRow({ access: 'readonly' })]);
    assert.deepEqual(buildAvailableSubagentsSetting(parseAvailableSubagentsSetting(JSON.stringify(readonly)).setting), readonly);
    const full = setting([sessionRow({ access: 'full' })]);
    const parsed = parseAvailableSubagentsSetting(JSON.stringify(full));
    assert.equal(parsed.error, '');
    assert.deepEqual(buildAvailableSubagentsSetting(parsed.setting), full);
    for (const access of [null, '', 'FULL', ' full ', false, 'inherit_native']) {
        assert.equal(parseAvailableSubagentsSetting(setting([sessionRow({ access })])).setting, null);
    }
    assert.equal(parseAvailableSubagentsSetting(setting([apiRow({ access: 'full' })])).setting, null);
    assert.match(validateAvailableSubagentsSetting(setting([apiRow({ access: 'full' })]))[0], /Agent session/);
    assert.equal(parseAvailableSubagentsSetting(setting([sessionRow({ route: {
        ...sessionRow().route, access: 'full',
    } })])).setting, null, 'access belongs to the actor, never RouteSpec');
});

test('session access uses a named native select with a readable capability explanation', () => {
    const html = availableSubagentRowMarkup(sessionRow({ access: 'full' }), QUIET_STATE);
    assert.match(html, /<select class="ui-control"[^>]*data-subagent-field="access"/);
    assert.match(html, /value="full" selected>Full system access/);
    assert.match(html, /<dt>Access<\/dt><dd id="actor-codex_builder-access-help">Full system access \(the default\)/);
    assert.match(html, /can reach outside the working folder/);
    assert.match(availableSubagentRowMarkup(sessionRow({ access: 'readonly' }), QUIET_STATE), /value="readonly" selected>Read only/);
    assert.match(html, /The selected agent must support it/);
    assert.doesNotMatch(availableSubagentRowMarkup(apiRow(), QUIET_STATE), /data-subagent-field="access"/);
    const row = sessionRow({ effort: 'high', processing_preference: 'standard' });
    const receipt = { selected_subagent_id: row.subagent_id, route: 'codex', applied_model: 'observed',
        outcome: 'succeeded', identity: { ...row.route, access: 'full', effort: 'high', processing_preference: 'standard' } };
    const history = { ...QUIET_STATE, snapshot: { subagent_last_delegation: receipt } };
    assert.match(rowTaskRun(row, history), /^codex session · observed/);
    assert.match(rowTaskRun({ ...row, access: 'workspace_write' }, history), /^Earlier settings · codex session/);
    const both = availableSubagentRowMarkup(row, history);
    assert.match(both, /data-subagent-field="access"/);
    assert.match(both, /data-subagent-last-task><dt>Last task run<\/dt><dd data-i18n-authored>codex session · observed/);
});

test('access edit saves and clones the lower choice, resets for API and restores full', () => {
    const dom = accessEditorDom();
    const changes = [];
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null, onChange: (value) => changes.push(value) });
    editor.load(setting([sessionRow(), poolReviewer()]));
    const control = (name, index = 0) => dom.row(index).querySelector(`[data-subagent-field="${name}"]`);
    control('access').emit('change', 'workspace_write');
    assert.equal(editor.dirty, true);
    assert.equal(editor.setting.items[0].access, 'workspace_write');
    assert.equal(changes.at(-1).items[0].route.access, undefined);
    assert.match(control('access').attributes['aria-describedby'], /-access-help/);
    assert.match(control('recommended_use').attributes['aria-describedby'], /^actor-\S+-meta actor-\S+-recommended_use-help$/);
    assert.match(control('model').attributes['aria-describedby'], /^actor-\S+-meta$/, 'a field without words of its own is described by the row alone');
    dom.row().querySelector('[data-subagent-duplicate]').emit('click');
    assert.equal(editor.setting.items.length, 3);
    assert.equal(editor.setting.items[1].access, 'workspace_write');
    assert.notEqual(editor.setting.items[0].subagent_id, editor.setting.items[1].subagent_id);
    control('route', 1).emit('change', 'api');
    assert.equal(editor.setting.items[1].access, undefined);
    assert.equal(control('access', 1), null);
    control('model', 1).emit('input', 'openai/gpt-5.6-luna');
    assert.deepEqual(editor.validate(), []);
    control('access').emit('change', 'readonly');
    const saved = editor.setting;
    assert.equal(saved.items[0].access, 'readonly');
    editor.load(JSON.stringify(saved));
    assert.equal(editor.setting.items[0].access, 'readonly');
    control('access').emit('change', 'full');
    assert.equal(editor.setting.items[0].access, 'full');
    editor.destroy();
});

test('Duplicate is born a judged draft that names its twin until one engine field changes', () => {
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([sessionRow({ subagent_id: 'fast-scout', effort: 'high' }), poolReviewer()]));
    assert.deepEqual(editor.validate(), []);
    const control = (name, index) => dom.row(index).querySelector(`[data-subagent-field="${name}"]`);

    dom.row().querySelector('[data-subagent-duplicate]').emit('click');
    // The hidden key is neutral: an inherited `<source>_copy` label would rot with the route.
    assert.match(editor.setting.items[1].subagent_id, /^subagent_[a-z0-9]+$/);
    // The card names its twin BEFORE any Save click; the source row stays clean.
    assert.match(dom.row(1).meta.textContent, /^Subagent 2 runs the same engine as Subagent 1 — change its model/);
    assert.doesNotMatch(dom.row(0).meta.textContent, /same engine/);
    assert.deepEqual(editor.validate().filter((text) => /same engine/.test(text)).length, 1);

    // The description is not part of the engine; one engine field is.
    control('recommended_use', 1).emit('input', 'Other words, same engine.');
    assert.match(editor.validate()[0], /same engine as Subagent 1/);
    control('effort', 1).emit('change', 'low');
    assert.deepEqual(editor.validate(), []);
    assert.doesNotMatch(dom.row(1).meta.textContent, /same engine/);
    editor.destroy();
});

test('twins saved earlier are hinted, never Save-blocking, until the roster is edited', () => {
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([apiRow({ subagent_id: 'one' }), apiRow({ subagent_id: 'two' }), sessionRow(), poolReviewer()]));
    // Untouched: an unrelated Settings save must go through, so nothing blocks...
    assert.deepEqual(editor.validate(), []);
    editor.noteSaveAttempt();
    assert.deepEqual(editor.validate(), []);
    // ...but the later twin says what it is, in a neutral tone.
    assert.match(dom.row(1).meta.textContent, /^Runs the same engine as Subagent 1 — change one of them/);
    assert.equal(dom.row(1).meta.dataset.tone, undefined);
    assert.doesNotMatch(dom.row(0).meta.textContent, /same engine/);
    // Any roster edit - here another row's words - makes the save judge the whole roster.
    dom.row(2).querySelector('[data-subagent-field="recommended_use"]').emit('input', 'New words.');
    assert.deepEqual(editor.validate(), ['Subagent 2 runs the same engine as Subagent 1 — change its model, effort, access, account or processing, mark both as Reviewer for a repeated review, or remove it.']);
    editor.noteSaveAttempt();
    assert.equal(dom.row(1).meta.dataset.tone, 'error');
    editor.destroy();
});

test('the row switch is not an engine facet: switching a twin off keeps the twin, so that edit is judged', () => {
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([apiRow({ subagent_id: 'one' }), apiRow({ subagent_id: 'two' }), poolReviewer()]));
    assert.deepEqual(editor.validate(), [], 'twins saved earlier never block an untouched roster');
    dom.row(1).querySelector('[data-subagent-field="enabled"]').toggle(false);
    assert.match(editor.validate()[0], /^Subagent 2 runs the same engine as Subagent 1/);
    // A switched-off row with its own engine is an ordinary seat, and an off twin is hinted like any twin.
    dom.row(1).querySelector('[data-subagent-field="effort"]').emit('change', 'low');
    assert.deepEqual(editor.validate(), []);
    const parked = { setting: setting([apiRow({ subagent_id: 'one' }), apiRow({ subagent_id: 'two', enabled: false })]) };
    assert.match(rowMeta(parked.setting.items[1], { ...QUIET_STATE, ...parked }, []).text, /^Runs the same engine as Subagent 1/);
    editor.destroy();
});

test('engine uniqueness is a SAVE rule: a roster saved with twins still loads, and empty drafts are not twins', () => {
    const twins = setting([apiRow({ subagent_id: 'one' }), apiRow({ subagent_id: 'two', recommended_use: 'x' })]);
    const parsed = parseAvailableSubagentsSetting(twins);
    assert.equal(parsed.error, '', 'an existing install never turns invalid on read');
    assert.deepEqual(validateAvailableSubagentsSetting(parsed.setting), []);
    assert.deepEqual(validateAvailableSubagentsSetting(parsed.setting, { uniqueEngines: true }),
        ['Subagent 2 runs the same engine as Subagent 1 — change its model, effort, access, account or processing, mark both as Reviewer for a repeated review, or remove it.']);
    // The engine is judged under the processing it inherits: an unset row IS a fast row under a global fast.
    const inherits = setting([apiRow({ subagent_id: 'one' }), apiRow({ subagent_id: 'two', processing_preference: 'fast' })]);
    assert.deepEqual(validateAvailableSubagentsSetting(inherits, { uniqueEngines: true }), []);
    assert.match(validateAvailableSubagentsSetting(inherits, { uniqueEngines: true, processingPreference: 'fast' })[0], /same engine as Subagent 1/);
    // Two freshly added rows have no engine yet: each asks for a route, neither is called a twin.
    const blank = { recommended_use: '', route: { kind: ROUTE_KIND_API_MODEL, target_id: '' } };
    const drafts = validateAvailableSubagentsSetting(
        setting([{ ...blank, subagent_id: 'a' }, { ...blank, subagent_id: 'b' }]), { uniqueEngines: true });
    assert.equal(drafts.length, 2);
    assert.ok(drafts.every((text) => /needs a model or agent-session route/.test(text)));
});

// ---------------------------------------------------------------------------
// The source is CHOSEN, never spelled (docs/DESIGN.md §7): the roster card
// offers the same grouped picker the review lanes and Models do, scoped to the
// providers this install actually has a credential for.
// ---------------------------------------------------------------------------

test('the roster picker offers only credentialed providers and keeps a saved keyless one', () => {
    const state = {
        ...QUIET_STATE,
        providers: configuredApiProviders({ OPENROUTER_API_KEY: 'k', OPENAI_API_KEY: '***set***' }),
        providerProfiles: { openai: { label: 'OpenAI' } },
    };
    const html = availableSubagentRowMarkup(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-x' } }), state, 0);
    assert.match(html, /<optgroup label="API keys">/);
    assert.match(html, /<option value="api:openai" selected>OpenAI<\/option>/);
    assert.match(html, /<option value="api:openrouter">OpenRouter<\/option>/);
    assert.match(html, /<option value="" disabled>Add a key in Accounts for more<\/option>/);
    assert.doesNotMatch(html, /value="api:anthropic"/, 'a provider with no key is not offered');
    // The model field holds the model ALONE; the editor composes the prefix.
    assert.match(html, /data-subagent-field="model"[^>]*value="gpt-x"/);
    // The chip names the provider, and the exact stored id is a Details fact, never a standing caption.
    assert.match(html, />API · OpenAI<\/span>/);
    assert.match(html, /<div data-subagent-stored><dt>Stored as<\/dt><dd data-i18n-authored>openai::gpt-x<\/dd>/);
    assert.match(html, /title="OpenAI API model · availability is checked when a child starts"/);

    // A saved provider whose key is gone stays selectable and says why.
    const keyless = availableSubagentRowMarkup(
        apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'anthropic::claude-opus-5' } }), state, 0);
    assert.match(keyless, /<option value="api:anthropic" selected>Anthropic \(no key\)<\/option>/);
    assert.match(keyless, />API · Anthropic<\/span>/);
});

test('the roster row status and meta name the source, never a bare channel', () => {
    const base = { ...QUIET_STATE, providerProfiles: { openai: { label: 'OpenAI' } } };
    const row = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-x' } });
    assert.equal(rowStatus(row, base).text,
        'OpenAI API model · availability is checked when a child starts');
    assert.deepEqual(rowMeta(row, base, []), { text: '', tone: '' }, 'the stored spelling lives in Details');
    // An empty provider draft is still an invitation, not a stored id.
    assert.match(rowMeta(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::' } }), base, []).text, /Choose how this subagent runs/);
    // A subscription row answers to its source, not to an API provider.
    const subscription = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::codex-models=gpt' } });
    assert.match(rowStatus(subscription, base).text, /Subscription model/);
    assert.match(availableSubagentRowMarkup(subscription, base, 0),
        /<dt>Stored as<\/dt><dd data-i18n-authored>claudexor::codex-models=gpt<\/dd>/);
    // A session already spells harness and model in its own controls.
    assert.deepEqual(rowMeta(sessionRow(), base, []), { text: '', tone: '' });
    // An error and the fresh-row invitation still outrank the disclosure.
    assert.deepEqual(rowMeta({ ...row, _uiAttempted: true }, base, ['Subagent 1 needs a model or agent-session route.']),
        { text: 'Subagent 1 needs a model or agent-session route.', tone: 'error' });
    assert.match(rowMeta(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: '' } }), base, []).text,
        /^Choose how this subagent runs/);
});

test('the editor derives its provider list from the settings document it is given', () => {
    const editor = createAvailableSubagentsEditor({ doc: null, win: null });
    assert.doesNotThrow(() => editor.setSourceContext({
        settings: { OPENAI_API_KEY: '***set***' }, providerProfiles: { openai: { label: 'OpenAI' } },
    }));
    // The signature moves with the provider list, so a key typed in Accounts
    // repaints these rows instead of leaving a stale picker on screen.
    const state = { ...QUIET_STATE, setting: setting([apiRow()]), providers: [], providerProfiles: {} };
    assert.notEqual(
        availableSubagentsRenderSignature(state),
        availableSubagentsRenderSignature({ ...state, providers: configuredApiProviders({ OPENAI_API_KEY: 'k' }) }),
    );
});

// ---------------------------------------------------------------------------
// The per-row owner switch (docs/DESIGN.md "List editors"): a native checkbox
// leading the card head, saved through the section's common Save like every
// other field. Owner-disabled is its own axis — distinct from the list-level
// Enabled and from live availability — and never dims or locks the card.
// ---------------------------------------------------------------------------

test('the card head leads with a native enable checkbox that never dims the row', () => {
    const html = availableSubagentRowMarkup(sessionRow(), QUIET_STATE, 1);
    const head = html.slice(html.indexOf('available-subagent-head'), html.indexOf('available-subagent-purpose'));
    // BEFORE the title, using the shared primitive, with its own hit target.
    assert.ok(head.indexOf('data-subagent-field="enabled"') < head.indexOf('available-subagent-heading'));
    assert.match(head, /<label class="available-subagent-enable"[^>]*title="[^"]+"><input class="ui-checkbox" type="checkbox"/);
    assert.match(head, /data-subagent-field="enabled" aria-label="Subagent 2 enabled for new work" checked>/);
    // A switched-off row keeps every control editable: only the box clears.
    const off = availableSubagentRowMarkup(sessionRow({ enabled: false }), QUIET_STATE, 1);
    assert.match(off, /data-subagent-field="enabled" aria-label="Subagent 2 enabled for new work"><\/label>/);
    assert.doesNotMatch(off, /data-subagent-field="(model|effort|access|recommended_use)"[^>]*\sdisabled/);
    // The status chip still reports intent × availability only; the switch is
    // not smuggled into the live-availability sentence.
    assert.equal(rowStatus(sessionRow({ enabled: false }), QUIET_STATE).text,
        rowStatus(sessionRow(), QUIET_STATE).text);
});

test('in setup the row switch is a draft its Finish writes, never an instant save', () => {
    const dom = accessEditorDom();
    const changes = [];
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null, onChange: (value) => changes.push(value) });
    editor.load(setting([apiRow(), sessionRow()]), { source: 'undecided' });
    const control = (name, index = 0) => dom.row(index).querySelector(`[data-subagent-field="${name}"]`);
    assert.equal(editor.dirty, false);
    control('enabled').toggle(false);
    assert.equal(editor.dirty, true);
    // Held in the draft only: setup's Finish is the one writer, and the payload
    // carries `false` explicitly while the untouched sibling stays omitted.
    const payload = editor.setting;
    assert.equal(payload.items[0].enabled, false);
    assert.equal('enabled' in payload.items[1], false);
    assert.equal(changes.at(-1).items[0].enabled, false);

    // A pending unrelated edit survives the same draft; both ride ONE save.
    control('recommended_use', 1).emit('input', 'Pending prose the owner is still writing.');
    assert.deepEqual(editor.setting.items.map((row) => row.enabled),
        [false, undefined]);
    assert.equal(editor.setting.items[1].recommended_use,
        'Pending prose the owner is still writing.');

    // off -> save -> reload -> on: the saved bytes round-trip, and switching the
    // row back on returns the roster to its original canonical form.
    const saved = editor.setting;
    editor.load(saved);
    assert.equal(editor.dirty, false);
    assert.equal(editor.setting.items[0].enabled, false);
    dom.row(0).querySelector('[data-subagent-field="enabled"]').toggle(true);
    assert.equal('enabled' in editor.setting.items[0], false);
    editor.destroy();
});

test('duplicate carries the row switch and the two enabled axes stay independent', () => {
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([apiRow({ enabled: false })]));
    assert.equal(editor.setting.enabled, true, 'a disabled ROW does not disable the list');

    dom.row(0).querySelector('[data-subagent-duplicate]').emit('click');
    assert.equal(editor.setting.items.length, 2);
    assert.equal(editor.setting.items[1].enabled, false, 'the copy preserves the owner choice');
    assert.notEqual(editor.setting.items[0].subagent_id, editor.setting.items[1].subagent_id);
    // A freshly ADDED row is enabled: the invitation is never born switched off.
    dom.toolbar.add.emit('click', '');
    assert.equal(editor.setting.items.length, 3);
    assert.equal('enabled' in editor.setting.items[2], false);

    // The list-level switch writes only itself, leaving every row switch alone.
    dom.toolbar.listEnabled.toggle(false);
    const payload = editor.setting;
    assert.equal(payload.enabled, false);
    assert.deepEqual(payload.items.map((row) => row.enabled), [false, false, undefined]);
    dom.toolbar.listEnabled.toggle(true);
    assert.equal(editor.setting.enabled, true);
    assert.equal(editor.setting.items[0].enabled, false);
    editor.destroy();
});

// ---------------------------------------------------------------------------
// The review pool: a row marked Reviewer reviews. The mark, its price or
// non-money equivalent, the repeat caption, the last run and the empty-pool
// refusal are visible text on the card and the toolbar, never only a tooltip.
// ---------------------------------------------------------------------------

test('review fields parse strictly and only their non-default values are written', () => {
    const marked = apiRow({ review_eligible: true, delivery: 'packet', minted_from: 'review_lane' });
    assert.deepEqual(parseAvailableSubagentsSetting(setting([marked])).setting, setting([marked]));
    const defaults = parseAvailableSubagentsSetting(setting([apiRow({ review_eligible: false, delivery: 'native' })]));
    assert.deepEqual(defaults.setting, setting([apiRow()]), 'an untouched row keeps its exact bytes');
    for (const [row, error] of [
        [apiRow({ review_eligible: 'yes' }), /^row 1 reviewer mark must be true or false$/],
        [apiRow({ review_eligible: true, delivery: 'tools' }), /^row 1 delivery must be native or packet$/],
        [sessionRow({ review_eligible: true, delivery: 'packet' }), /^row 1 delivery requires an API model$/],
        [apiRow({ minted_from: 'elsewhere' }), /^row 1 has an unknown origin$/],
        [apiRow({ review_eligible: true, coupling_focus: true }), /^row 1 has unknown field: coupling_focus$/],
    ]) {
        const parsed = parseAvailableSubagentsSetting(setting([row]));
        assert.equal(parsed.setting, null);
        assert.match(parsed.error, error);
    }
});

test('every card carries the Reviewer box and its Review cost; a marked API row shows its delivery and price', () => {
    const plain = availableSubagentRowMarkup(apiRow(), QUIET_STATE, 0);
    assert.match(plain, /<label class="available-subagent-reviewer"><input class="ui-checkbox" type="checkbox" data-subagent-field="review_eligible" aria-label="Subagent 1 reviews"> Reviewer<\/label>/);
    assert.match(plain, /<div hidden><dt>Review cost<\/dt><dd data-subagent-review-facts><\/dd>/, 'nothing was measured or read: nothing is promised');
    assert.match(plain, /<div hidden data-subagent-tariff><dt>Model tariff<\/dt><dd data-i18n-fmt="model price"><\/dd>/, 'no catalog was read: no tariff');
    assert.match(plain, /data-subagent-delivery-field hidden>/, 'the delivery waits, rendered, for the mark');

    const marked = availableSubagentRowMarkup(apiRow({ review_eligible: true }), QUIET_STATE, 0);
    assert.match(marked, /aria-label="Subagent 1 reviews" checked> Reviewer/);
    assert.doesNotMatch(marked, /In the review pool/, 'the checked box already says it');
    assert.match(marked, /<select class="ui-control" data-subagent-field="delivery" aria-label="Review delivery for Subagent 1">/);
    assert.match(marked, /<option value="native" selected>Reads the work itself<\/option>[\s\S]*data-subagent-delivery-cost><\/span>/);
    // A read catalog that prices the model: the marked row says the tariff beside its delivery and keeps it in Details.
    const priced = { ...QUIET_STATE, modelCatalog: { read_state: 'ok', items: [
        { value: 'openai/gpt-5.6-luna', price: { input: 5, output: 25 } }, { value: 'vendor/unpriced' }] } };
    const tariffed = availableSubagentRowMarkup(apiRow({ review_eligible: true }), priced, 0);
    // The tariff is words composed through the translation seam: its two places are marked, so the overlay leaves
    // them alone instead of reporting each price as a missing string.
    assert.match(tariffed, /data-subagent-delivery-cost data-i18n-fmt="model price">\$5 in \/ \$25 out per 1M tokens<\/span>/);
    assert.match(tariffed, /<div data-subagent-tariff><dt>Model tariff<\/dt><dd data-i18n-fmt="model price">\$5 in \/ \$25 out per 1M tokens<\/dd>/);
    assert.match(availableSubagentRowMarkup(apiRow({ review_eligible: true, route: { kind: ROUTE_KIND_API_MODEL, target_id: 'vendor/unpriced' } }), priced, 0),
        /data-subagent-delivery-cost data-i18n-fmt="model price">Price unknown<\/span>[\s\S]*<dd data-i18n-fmt="model price">Price unknown<\/dd>/);
    assert.match(marked, /data-subagent-delivery-cost><\/span>/, 'a line that is not a tariff carries no mark');
    assert.match(availableSubagentRowMarkup(apiRow({ review_eligible: true, delivery: 'packet' }), QUIET_STATE, 0),
        /<option value="packet" selected>Packet — for models without tool calling<\/option>/);
    // Effort left to Auto reviews at the top of the chat range, and its select says so.
    assert.match(availableSubagentRowMarkup(apiRow({ review_eligible: true, effort: '' }), QUIET_STATE, 0),
        /<option value="" selected>Auto \(reviews at the top of the chat range\)<\/option>/);
    assert.match(availableSubagentRowMarkup(apiRow({ effort: '' }), QUIET_STATE, 0),
        /<option value="" selected>Auto \(work’s effort\)<\/option>/);
    // A session is spoken as a seat and time, and has no packet delivery.
    const session = availableSubagentRowMarkup(sessionRow({ review_eligible: true }), QUIET_STATE, 0);
    assert.match(session, /data-subagent-review-facts>uses a session seat and time</);
    assert.doesNotMatch(session, /data-subagent-field="delivery"/);
    assert.match(availableSubagentRowMarkup(apiRow({ review_eligible: true, enabled: false }), QUIET_STATE, 0),
        /data-subagent-review-exception>Switched off, so not in the review pool\.</);
});

test('a possible return to the payer of a held Fast claims neither an active Fast nor a known catalog rate', () => {
    const row = apiRow({ processing_preference: 'fast', route: { kind: ROUTE_KIND_API_MODEL, target_id: 'vendor/model' } });
    const item = { id: 'vendor/model', provider_id: 'openrouter', value: 'vendor/model', price: { input: 4, output: 20 } };
    const earlier = { ...row, route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-test' } };
    const markup = (original) => availableSubagentRowMarkup(row, { ...QUIET_STATE, apiModels: [item],
        modelCatalog: { items: [item], read_state: 'ok' }, loadedItems: [original],
        fastRead: { statuses: { [row.subagent_id]: 'held' } } }, 0);
    assert.match(markup(row), /\$4 in \/ \$20 out/, 'on a known different payer the catalog rate is visible');
    const returning = markup(earlier);
    assert.match(returning, /value="withheld" selected disabled>Fast · saved/);
    assert.match(returning, /original connection/);
    assert.doesNotMatch(returning, /Fast \(override\)|\$4 in|\$20 out/);
});

test('a helper on Fast or Economy is offered its models without the catalog price; on Standard with it', () => {
    const opus = { provider_id: 'openrouter', id: 'anthropic/claude-opus-5.5', value: 'anthropic/claude-opus-5.5',
        name: 'Anthropic: Claude Opus 5.5', price: { input: 4, output: 20 } };
    const row = (processing) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: opus.value },
        ...(processing ? { processing_preference: processing } : {}) });
    const markup = (processing, global = '') => availableSubagentRowMarkup(row(processing), { ...QUIET_STATE, apiModels: [opus],
        processingPreference: global }, 0);
    assert.match(markup(''), /ui-model-option-meta" data-i18n-skip>\$4 in \/ \$20 out</);
    assert.match(markup('standard', 'fast'), /ui-model-option-meta/, "the helper's own choice outranks the global one");
    for (const [processing, global] of [['economy', ''], ['fast', ''], ['', 'fast']]) {
        const html = markup(processing, global);
        assert.doesNotMatch(html, /ui-model-option-meta/, `${processing || '-'} / ${global || '-'}`);
        assert.match(html, /data-model-value="anthropic\/claude-opus-5\.5"/, 'the model is still offered');
    }
});

test('a price is what one review measured or plainly unknown, and a seat is spoken as time, never as $0', () => {
    const api = apiRow();
    assert.equal(reviewCostText(sessionRow()), 'uses a session seat and time');
    assert.equal(reviewCostText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::codex-models=gpt' } })),
        'uses a session seat and time');
    assert.equal(reviewCostText(api), '', 'a row whose cost was not read promises nothing');
    assert.equal(reviewCostText(api, { usd_per_review: null, basis: 'unknown' }), 'cost unknown');
    assert.equal(reviewCostText(api, { usd_per_review: 0.5, basis: 'unknown' }), 'cost unknown');
    assert.equal(reviewCostText(api, { usd_per_review: 0.5, basis: 'route_tariff' }), 'cost unknown', 'a one-call tariff is no price');
    assert.equal(reviewCostText(api, { usd_per_review: null, basis: 'observed_reviews' }), 'cost unknown');
    assert.equal(reviewCostText(api, { usd_per_review: 0, basis: 'observed_reviews', reviews: 4, low: 0, high: 0 }),
        'no API cost per review');
    // A whole review: every turn of the seat in one wave, the median of its measured reviews.
    assert.equal(reviewCostText(api, { usd_per_review: 1.234, basis: 'observed_reviews', reviews: 7, low: 0.5, high: 3.1 }),
        '≈$1.23 per review (median of 7 measured, $0.50–$3.10)');
    assert.equal(reviewCostText(apiRow({ delivery: 'packet' }), { usd_per_review: 0.0042, basis: 'observed_reviews', reviews: 1,
        low: 0.0042, high: 0.0042 }), '≈$0.0042 per review (1 measured)');
    // A charge below the printed precision is never a proven zero (the words review_price.py prints).
    assert.equal(reviewCostText(api, { usd_per_review: 0.00003, basis: 'observed_reviews', reviews: 1, low: 0.00003, high: 0.00003 }),
        '<$0.0001 per review (1 measured)');
    assert.equal(reviewCostText(api, { usd_per_review: 0.02, basis: 'observed_reviews', reviews: 3, low: 0.00003, high: 0.05 }),
        '≈$0.02 per review (median of 3 measured, <$0.0001–$0.05)');
});

test('a reviewer says its model\'s published tariff until a review is measured, and never a rate it does not pay', () => {
    const api = apiRow();
    const catalog = { read_state: 'ok', items: [{ value: 'openai/gpt-5.6-luna', price: { input: 5, output: 25 } }, { value: 'vendor/unpriced' },
        { value: 'local-file.gguf', use_local: true, price: { input: 1, output: 1 } }] };
    const tariff = '$5 in / $25 out per 1M tokens';
    assert.equal(modelTariffText(api, catalog), tariff);
    assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'vendor/unpriced' } }), catalog), 'Price unknown');
    assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'vendor/unlisted' } }), catalog), 'Price unknown');
    // The role line's own words for an entry priced only under a condition: the same helper, never a figure.
    const deepseek = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'deepseek::deepseek-v4-pro' } });
    assert.equal(modelTariffText(deepseek, { read_state: 'ok', items: [{ value: 'deepseek::deepseek-v4-pro',
        price_condition: 'off_peak_usd' }] }), 'Estimated for text, off-peak · USD only');
    assert.equal(reviewMoneyLine(deepseek, null, 'Estimated for text, off-peak · USD only'), 'Estimated for text, off-peak · USD only');
    // A row its own source listed keeps its tariff when another source of the read failed (a partial catalog, or a
    // failed read that kept the earlier rows); a model no read listed is unknown only once the catalog is read whole.
    for (const state of ['partial', 'transport']) {
        assert.equal(modelTariffText(api, { ...catalog, read_state: state }), tariff);
        assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'vendor/unpriced' } }), { ...catalog, read_state: state }), 'Price unknown');
        assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'vendor/unlisted' } }), { ...catalog, read_state: state }), '');
    }
    // Nothing is said where the figure would not be the row's: an unread catalog, a session or subscription
    // seat, a local model, a Fast or Economy row (the row's own tier, else the install's).
    for (const [row, read, tier] of [[api, {}, ''], [sessionRow(), catalog, ''],
        [apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::codex-models=gpt' } }), catalog, ''],
        [apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'local-file.gguf' } }), catalog, ''],
        [apiRow({ processing_preference: 'fast' }), catalog, ''], [api, catalog, 'economy']]) {
        assert.equal(modelTariffText(row, read, tier), '');
    }
    // The one line beside the delivery: the measured cost once there is one, else the tariff, else what is unknown.
    const measured = { usd_per_review: 0.42, basis: 'observed_reviews', reviews: 3, low: 0.3, high: 0.9 };
    assert.equal(reviewMoneyLine(api, measured, tariff), '≈$0.42 per review (median of 3 measured, $0.30–$0.90)');
    assert.equal(reviewMoneyLine(api, { usd_per_review: null, basis: 'unknown' }, tariff), tariff);
    assert.equal(reviewMoneyLine(api, null, tariff), tariff, 'a draft row not saved yet');
    assert.equal(reviewMoneyLine(api, { usd_per_review: null, basis: 'unknown' }, ''), 'cost unknown', 'a saved row while no catalog is read');
    assert.equal(reviewMoneyLine(api, { usd_per_review: null, basis: 'unknown' }, 'Price unknown'), 'cost unknown');
    assert.equal(reviewMoneyLine(api, null, 'Price unknown'), 'Price unknown');
    assert.equal(reviewMoneyLine(api, null, ''), '');
    assert.equal(reviewMoneyLine(sessionRow(), null, ''), 'uses a session seat and time');
    // AI/ML API prices each call by its reply: said listed or not, after a failed read and on any tier, never in a
    // rate; a measured review still wins; an OpenRouter id that merely contains `aimlapi::` stays OpenRouter's.
    const reported = 'Counted when AI/ML API reports a price';
    const aiml = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'aimlapi::vendor/chat' } });
    const failed = { read_state: 'failed', items: [] };
    for (const [read, tier] of [[{ read_state: 'ok', items: [{ value: 'aimlapi::vendor/chat' }] }, ''],
        [catalog, ''], [failed, ''], [{}, ''], [catalog, 'economy']]) {
        assert.equal(modelTariffText(aiml, read, tier), reported);
        assert.equal(modelTariffText(aiml, read, tier, { rate: true }), '');
    }
    assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'aimlapi@team::vendor/chat' },
        processing_preference: 'fast' }), failed), reported);
    assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openrouter::aimlapi::x' } }), catalog),
        'Price unknown');
    assert.equal(reviewMoneyLine(aiml, measured, reported), '≈$0.42 per review (median of 3 measured, $0.30–$0.90)');
    assert.equal(reviewMoneyLine(aiml, { usd_per_review: null, basis: 'unknown' }, reported), reported);
});

test('a list head\'s rate is the whole figures its own key publishes, by the route\'s one spelling', () => {
    const at = (target, extra = {}) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target }, ...extra });
    const builtin = { read_state: 'ok', items: [{ value: 'vendor/model', price: { input: 3, output: 15 } },
        { value: 'vendor/ranged', price: { input: 2, output: 10, tiers: [{ input: 4, output: 15 }] } },
        { value: 'vendor/free', price: { input: 0, output: 0 } }, { value: 'vendor/unpriced' },
        { value: 'vendor/conditional', price_condition: 'off_peak_usd' }] };
    // The built-in key's bare, explicit and @default spellings are one route; a named key's entry is its own.
    for (const target of ['vendor/model', 'openrouter::vendor/model', 'openrouter@default::vendor/model']) {
        assert.equal(modelTariffText(at(target), builtin, '', { rate: true }), '$3 in / $15 out per 1M tokens', target);
    }
    assert.equal(modelTariffText(at('openrouter@work::vendor/model'), builtin, '', { rate: true }), '', 'another key\'s row never takes this price');
    assert.equal(modelTariffText(at('openrouter@work::vendor/model'),
        { read_state: 'ok', items: [{ value: 'openrouter@work::vendor/model', price: { input: 1, output: 2 } }] }, '', { rate: true }),
    '$1 in / $2 out per 1M tokens');
    assert.equal(modelTariffText(at('vendor/ranged'), builtin, '', { rate: true }), '$2–4 in / $10–15 out per 1M tokens');
    assert.equal(modelTariffText(at('vendor/free'), builtin, '', { rate: true }), 'free');
    // A condition, an unknown, an unlisted model, an unread catalog or a tier that pays another rate: no figure at all.
    for (const [row, read, tier] of [[at('vendor/unpriced'), builtin, ''], [at('vendor/conditional'), builtin, ''],
        [at('vendor/unlisted'), builtin, ''], [at('vendor/model'), {}, ''], [at('vendor/model'), builtin, 'fast'],
        [at('vendor/model', { processing_preference: 'economy' }), builtin, '']]) {
        assert.equal(modelTariffText(row, read, tier, { rate: true }), '');
    }
    // The Details tariff reads the same spelling rule.
    assert.equal(modelTariffText(at('openrouter::vendor/model'), builtin), '$3 in / $15 out per 1M tokens');
});

test('an opaque model id keeps its own connection: a nested :: never takes another source\'s price', () => {
    const at = (target) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target } });
    const other = { read_state: 'ok', items: [{ value: 'openrouter::a::b', price: { input: 1, output: 2 } }] };
    // The built-in key's spellings collapse to one; every other connection keeps its tag, so `openai::a::b` reads as
    // its own (unlisted) row and never as `openrouter::a::b`'s price.
    assert.equal(modelTariffText(at('openai::a::b'), other), 'Price unknown');
    assert.equal(modelTariffText(at('openai::a::b'), other, '', { rate: true }), '');
    // A local route pays no per-token rate, and its bare spelling is not an OpenRouter read.
    assert.equal(routeModelFields(at('foo (local)').route, []).local, true);
    assert.equal(modelTariffText(at('foo (local)'), other), '');
    assert.equal(modelTariffText(at('foo (local)'), other, '', { rate: true }), '');
});

test('a built-in-key model id holding `::` is never another key\'s model: each reads only its own entry', () => {
    const at = (target) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target } });
    // `openrouter::openai::foo` is an OpenRouter id and `openai::foo` is the OpenAI key's model; one canonical
    // spelling would join them, so the entry is the row's only by its source and its model together.
    const mixed = { read_state: 'ok', items: [{ value: 'openrouter::openai::foo', price: { input: 9, output: 9 } },
        { value: 'openai::foo', price: { input: 1, output: 2 } }] };
    assert.equal(modelTariffText(at('openai::foo'), mixed), '$1 in / $2 out per 1M tokens');
    assert.equal(modelTariffText(at('openrouter::openai::foo'), mixed), '$9 in / $9 out per 1M tokens');
    // Alone in a Details catalog, the lookalike lends neither row a figure: the key's own model is unlisted.
    const builtin = { read_state: 'ok', items: [mixed.items[0]] };
    assert.equal(modelTariffText(at('openai::foo'), builtin), 'Price unknown');
    assert.equal(modelTariffText(at('openai::foo'), builtin, '', { rate: true }), '');
    // The same rule on the other side: the OpenAI key's entry is no OpenRouter model's price.
    assert.equal(modelTariffText(at('openrouter::openai::foo'), { read_state: 'ok', items: [mixed.items[1]] }), 'Price unknown');
});

test('a local route names the local lane, never a provider whose catalog and tariff it never touches', () => {
    for (const target of ['qwen.gguf (local)', 'openai::gpt-5 (local)', 'deepseek@work::chat (local)']) {
        assert.equal(sourceIdentityLabel({ kind: ROUTE_KIND_API_MODEL, target_id: target }), 'Local · model', target);
        assert.equal(modelTariffText(apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target } }),
            { read_state: 'ok', items: [{ value: 'qwen.gguf', price: { input: 1, output: 2 } }] }), '', target);
    }
    // The ` (local)` suffix decides, not the head: the saved form still round-trips untouched.
    const local = { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-5 (local)' };
    assert.equal(sourceIdentityLabel({ kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-5' }), 'API · OpenAI');
    assert.equal(routeTargetFromModel(local, routeModelFields(local, []).model), 'openai::gpt-5 (local)');
    assert.equal(routeTargetFromModel({ kind: ROUTE_KIND_API_MODEL, target_id: 'qwen.gguf (local)' }, 'qwen.gguf (local)'),
        'qwen.gguf (local)');
});

test('a catalog entry\'s own provider and opaque id price the row; a head that names no provider is OpenRouter\'s id', () => {
    const at = (target) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target } });
    // The wire shape of `gateway/models._build_model_catalog_entry`: `provider_id`, the opaque `id` (which may
    // itself hold `::`), and a `value` that is bare for OpenRouter — so reparsing that value would name another
    // connection's model.
    const catalog = { read_state: 'ok', items: [
        { provider_id: 'openrouter', id: 'openai::vendor/model', value: 'openai::vendor/model', name: 'openai::vendor/model', price: { input: 3, output: 15 } },
        { provider_id: 'openai', id: 'vendor/model', value: 'openai::vendor/model', name: 'vendor/model', price: { input: 10, output: 30 } },
    ] };
    // The OpenRouter row's own rate, never the OpenAI key's, though both entries spell the same id.
    assert.match(modelTariffText(at('openrouter::openai::vendor/model'), catalog), /\$3 in \/ \$15 out/);
    assert.match(modelTariffText(at('openai::vendor/model'), catalog), /\$10 in \/ \$30 out/);
    // A head that names no known provider is not a connection: the runtime reads the whole spelling as one
    // OpenRouter id, so the row keeps OpenRouter's own entry.
    const opaque = { read_state: 'ok', items: [
        { provider_id: 'openrouter', id: 'vendor::family/model', value: 'vendor::family/model', name: 'vendor::family/model', price: { input: 2, output: 8 } },
    ] };
    assert.match(modelTariffText(at('vendor::family/model'), opaque), /\$2 in \/ \$8 out/);
    // A legacy row that states only a value is read by the same grammar: the whole spelling is OpenRouter's id.
    const legacy = { read_state: 'ok', items: [{ value: 'vendor::family/model', name: 'vendor::family/model', price: { input: 4, output: 9 } }] };
    assert.match(modelTariffText(at('vendor::family/model'), legacy), /\$4 in \/ \$9 out/);
    assert.match(modelTariffText(at('openrouter::vendor::family/model'), legacy), /\$4 in \/ \$9 out/);
});

test('a local row is the local lane: a neutral mark and no automatic read — its chooser still offers alternatives', async (t) => {
    const local = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::codex=foo (local)' } });
    const sources = [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }];
    assert.equal(routeModelFields(local.route, sources).local, true, 'the suffix decides the lane');
    // The identity is the neutral local one, never the subscription's brand.
    const identity = rowIdentity(local, { modelSources: sources });
    assert.equal(identity.harnessId, 'api');
    assert.equal(identity.channel, 'api');
    assert.equal(identity.label, 'Local · model');
    // The automatic pass reads no catalog for it (it exists only to price or mark a row), while an explicit
    // opening reads its own source and offers that source's models as the alternatives.
    const asked = [];
    const real = globalThis.fetch;
    globalThis.fetch = async (url) => {
        asked.push(String(url).split('?')[1]);
        return new Response(JSON.stringify({ read_state: 'ok', errors: [], model_sources: [],
            items: [{ provider_id: 'claudexor', source_id: 'codex', id: 'gpt-6-astra', value: 'claudexor::codex=gpt-6-astra', name: 'gpt-6-astra' }] }),
        { headers: { 'content-type': 'application/json' } });
    };
    t.after(() => { globalThis.fetch = real; });
    const settle = () => new Promise((resolve) => setTimeout(resolve, 25));
    const catalog = createAgentModelCatalog({ state: { providers: [{ id: 'openrouter' }], modelSources: sources },
        saved: true, rows: () => [local], apiCatalogAllowed: () => true, supportsScopes: () => true,
        changed() {}, adoptSources() {} });
    catalog.refresh({ list: true });
    await settle();
    assert.deepEqual(asked, [], 'the automatic pass reads nothing for a local row');
    catalog.open(local);
    await settle();
    assert.deepEqual(asked, ['source_id=codex'], 'an explicit opening reads its own source');
    assert.deepEqual(routeModelSuggestions(local.route, catalog.get(local).items), ['gpt-6-astra'],
        'the alternatives it offers are that source\'s models');
});

test('the built-in key\'s own spellings read as one source, and a named lane never lends its rate', () => {
    const at = (target) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target } });
    // The built-in key's spellings — bare, tagged and its long `@default` form — are one source.
    const builtin = { read_state: 'ok', items: [
        { provider_id: 'openrouter', id: 'gpt-6', value: 'gpt-6', name: 'gpt-6', price: { input: 1, output: 5 } }] };
    for (const target of ['gpt-6', 'openrouter::gpt-6', 'openrouter@default::gpt-6']) {
        assert.match(modelTariffText(at(target), builtin), /\$1 in \/ \$5 out/, target);
    }
    // A named lane is a source of its own: it prices its own row and never lends its rate to the built-in key.
    const lanes = { read_state: 'ok', items: [
        { provider_id: 'openrouter', id: 'openai::vendor/model', value: 'openai::vendor/model', name: 'openai::vendor/model', price: { input: 3, output: 15 } },
        { provider_id: 'openrouter@claude-credits', id: 'anthropic/claude-opus-5.5', value: 'openrouter@claude-credits::anthropic/claude-opus-5.5',
            name: 'Claude Opus 5.5', price: { input: 4, output: 20 } }] };
    assert.match(modelTariffText(at('openrouter@claude-credits::anthropic/claude-opus-5.5'), lanes),
        /\$4 in \/ \$20 out/, 'the named lane entry');
    assert.match(modelTariffText(at('openrouter::openai::vendor/model'), lanes), /\$3 in \/ \$15 out/,
        'the built-in key keeps its own rate');
    // A legacy entry that states only a value is read by the same grammar, bare or tagged.
    const legacy = { read_state: 'ok', items: [
        { value: 'anthropic/claude-opus-5.5', name: 'anthropic/claude-opus-5.5', price: { input: 4, output: 20 } }] };
    assert.match(modelTariffText(at('anthropic/claude-opus-5.5'), legacy), /\$4 in \/ \$20 out/, 'bare model');
    assert.match(modelTariffText(at('openrouter::anthropic/claude-opus-5.5'), legacy), /\$4 in \/ \$20 out/, 'tagged model');
});

test('a model no read listed is unknown only once the catalog is read whole', () => {
    const at = (target) => apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: target } });
    // A partial read (another source failed) says nothing about a model it did not list.
    assert.equal(modelTariffText(at('unlisted/model'), { read_state: 'partial', items: [] }), '');
    // The whole catalog read: the model's price is unknown.
    assert.match(modelTariffText(at('unlisted/model'), { read_state: 'ok', items: [] }), /Price unknown/i);
});

test('a list head reads a key\'s catalog only for a row that shows a rate: a tier-only twin never costs a read', async (t) => {
    const asked = [];
    const real = globalThis.fetch;
    globalThis.fetch = async (url) => {
        asked.push(String(url).split('?')[1]);
        return new Response(JSON.stringify({ read_state: 'ok', items: [], errors: [], model_sources: [] }),
            { headers: { 'content-type': 'application/json' } });
    };
    t.after(() => { globalThis.fetch = real; });
    const settle = () => new Promise((resolve) => setTimeout(resolve, 25));
    const keys = () => asked.filter((query) => String(query).startsWith('provider_id'));
    const catalogFor = (rows, fastRead) => createAgentModelCatalog({ state: { providers: [{ id: 'openrouter' }], modelSources: [], fastRead, loadedItems: rows },
        saved: true, rows: () => rows, apiCatalogAllowed: () => true, supportsScopes: () => true, changed() {}, adoptSources() {} });
    const tier = apiRow({ subagent_id: 'tier', processing_preference: 'fast' });
    const standard = apiRow({ subagent_id: 'plain', processing_preference: 'standard' });
    // One query serves both rows; the screen decides before the dedup, so neither roster order loses the read the
    // row that shows a rate needs — and the tier-only key is never read at all.
    for (const roster of [[standard, tier], [tier, standard]]) {
        asked.length = 0;
        catalogFor(roster).refresh({ list: true });
        await settle();
        assert.deepEqual(keys(), ['provider_id=openrouter'], `${roster[0].subagent_id} first`);
    }
    asked.length = 0;
    catalogFor([tier]).refresh({ list: true });
    await settle();
    assert.deepEqual(keys(), [], 'a tier-only key is not read for the list');
    catalogFor([tier], { statuses: { tier: 'unbound' } }).refresh({ list: true });
    await settle();
    assert.deepEqual(keys(), ['provider_id=openrouter'], 'a saved Fast without a payer shows the ordinary rate');
    // The screen is the list head's alone: the edit form still reads that key.
    asked.length = 0;
    catalogFor([]).read(tier);
    await settle();
    assert.deepEqual(keys(), ['provider_id=openrouter'], 'the edit form still reads the tier row\'s key');
});

test('a saved source keeps its program\'s mark and name without a descriptor; a record naming no program wins', () => {
    // `claudexor::agy=…` presents the program its id exactly names even before any read — the drawing describes the
    // saved source, never its right to call it — and the chip's name is the same one answer. A descriptor is still
    // the record: its label is authoritative and its credential harness earns the program's mark; one that names
    // none binds none.
    const opaque = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::agy=claude-x' } });
    const state = { modelSources: [], snapshot: { harnesses: [] }, catalogKnown: false };
    const unconfirmed = rowIdentity(opaque, state);
    assert.equal(unconfirmed.harnessId, 'agy');
    assert.match(unconfirmed.label, /^Antigravity\b/, 'the chip names the source by its own known name');
    const confirmed = rowIdentity(opaque, { ...state, modelSources: [{ id: 'agy', label: 'Antigravity models', credentialHarness: 'agy' }] });
    assert.equal(confirmed.harnessId, 'agy');
    assert.match(confirmed.label, /^Antigravity models\b/, 'the record\'s label is authoritative');
    // Codex before any read (its own mark entry, never a guessed binding), and a record naming no program wins.
    const codex = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::codex=gpt-x' } });
    assert.equal(rowIdentity(codex, state).harnessId, 'codex');
    assert.match(rowIdentity(codex, state).label, /^Codex\b/);
    const unbound = rowIdentity(codex, { ...state, modelSources: [{ id: 'codex', label: 'Codex', credentialHarness: '' }] });
    assert.equal(unbound.harnessId, '');
    assert.match(unbound.label, /^Codex\b/, 'an unbound record keeps its own label, never a mark');
    const studio = apiRow({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::claude=studio-x' } });
    const filtered = { ...QUIET_STATE, modelSources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }],
        sourceDescriptors: [{ id: 'claude', label: 'Studio models', credentialHarness: '' }] };
    assert.equal(rowIdentity(studio, filtered).harnessId, '');
    assert.match(rowIdentity(studio, filtered).label, /^Studio models\b/);
    assert.match(availableSubagentRowMarkup(studio, filtered, 0), /value="subscription:claude" selected>Studio models \(model\) · not checked<\//);
    assert.doesNotMatch(availableSubagentRowMarkup(codex, filtered, 0), /value="subscription:claude"/);
});

test('a minted row names its origin, and a copy keeps the mark but never the origin', () => {
    assert.match(availableSubagentRowMarkup(apiRow({ review_eligible: true, minted_from: 'review_lane' }), QUIET_STATE, 0),
        /<div data-subagent-minted><dt>Origin<\/dt><dd>From a former review lane<\/dd>/);
    assert.match(availableSubagentRowMarkup(apiRow({ review_eligible: true, minted_from: 'factory_default' }), QUIET_STATE, 0),
        /data-subagent-minted><dt>Origin<\/dt><dd>Factory reviewer</);
    assert.doesNotMatch(availableSubagentRowMarkup(apiRow({ review_eligible: true }), QUIET_STATE, 0), /data-subagent-minted/);

    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([apiRow({ review_eligible: true, minted_from: 'review_lane' })]));
    dom.row(0).querySelector('[data-subagent-duplicate]').emit('click');
    assert.equal(editor.setting.items[1].minted_from, undefined);
    assert.equal(editor.setting.items[1].review_eligible, true);
    // Two marked rows on one engine are a repeated review, not a copy slip.
    assert.deepEqual(editor.validate(), []);
    assert.equal(dom.row(1).notes.textContent, 'Repeat of Subagent 1: another independent run of the same model, not a different reviewer.');
    assert.equal(dom.row(1).notes.hidden, false);
    assert.equal(dom.row(0).notes.hidden, true);
    editor.destroy();
});

test('same-engine twins preserve runtime origins; unminted twins need both Reviewer marks', () => {
    const twins = (first, second) => validateAvailableSubagentsSetting(setting([
        apiRow({ subagent_id: 'one', ...first }), apiRow({ subagent_id: 'two', ...second }),
    ]), { uniqueEngines: true });
    assert.deepEqual(twins({ review_eligible: true }, { review_eligible: true }), []);
    assert.deepEqual(twins({ review_eligible: true, minted_from: 'review_lane' }, {}), [],
        'a review row minted beside the owner delegation row is no slip');
    assert.match(twins({ review_eligible: true }, {})[0], /^Subagent 2 runs the same engine as Subagent 1 — .* mark both as Reviewer for a repeated review, or remove it\.$/);
    // Match validate_unique_engines: migration can mint both an old review seat
    // and a helper (or two helpers). Either birth marker permits the pair.
    for (const [first, second] of [
        [{ review_eligible: true, minted_from: 'factory_default' }, { minted_from: 'review_lane' }],
        [{ minted_from: 'review_lane' }, { review_eligible: true, minted_from: 'review_lane' }],
        [{ minted_from: 'review_lane' }, { minted_from: 'review_lane' }],
    ]) {
        assert.deepEqual(twins(first, second), []);
        const rows = setting([apiRow({ subagent_id: 'one', ...first }), apiRow({ subagent_id: 'two', ...second })]);
        assert.doesNotMatch(rowMeta(rows.items[1], { ...QUIET_STATE, setting: rows }, []).text, /same engine/);
        const dom = accessEditorDom();
        const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
        editor.load(setting([...rows.items, poolReviewer()]));
        dom.row(1).querySelector('[data-subagent-field="recommended_use"]').emit('input', 'Updated purpose.');
        assert.deepEqual(editor.validate(), []);
        assert.equal(editor.setting.items[1].minted_from, second.minted_from);
        editor.destroy();
    }
    assert.equal(reviewTwinAllowed({ review_eligible: true }, { review_eligible: true }), true);
    assert.equal(reviewTwinAllowed({}, {}), false);

    const repeat = setting([apiRow({ subagent_id: 'one', review_eligible: true }), apiRow({ subagent_id: 'two', review_eligible: true })]);
    const state = { ...QUIET_STATE, setting: repeat };
    assert.doesNotMatch(rowMeta(repeat.items[1], state, []).text, /same engine/);
    assert.match(availableSubagentRowMarkup(repeat.items[1], state, 1),
        /data-subagent-review-notes>Repeat of Subagent 1: another independent run of the same model, not a different reviewer\.</);
    const slip = setting([apiRow({ subagent_id: 'one', review_eligible: true }), apiRow({ subagent_id: 'two' })]);
    const slipState = { ...QUIET_STATE, setting: slip };
    assert.match(rowMeta(slip.items[1], slipState, []).text, /^Runs the same engine as Subagent 1/);
    assert.doesNotMatch(availableSubagentRowMarkup(slip.items[1], slipState, 1), /Repeat of/);
});

test('Last review names what actually ran and the review record it wrote', () => {
    assert.equal(lastReviewRunText(null), '');
    assert.equal(lastReviewRunText({}), '');
    assert.equal(lastReviewRunText({ observed_model: 'openai/gpt-5.6-sol', record_id: 'rev_42', status: 'ok' }),
        'openai/gpt-5.6-sol · record rev_42');
    assert.equal(lastReviewRunText({ effective: { route: 'agent_session:codex', model: 'gpt-5.6-sol-high', credential_profile_id: 'lagoon' } }),
        'codex session · gpt-5.6-sol-high · account lagoon');
});

test('review-pool facts price saved rows by their loaded route; an edited route waits for its save', () => {
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([apiRow({ review_eligible: true }), sessionRow()]));
    editor.setReviewPool({
        row_costs: {
            api_scout: { usd_per_review: 0.42, basis: 'observed_reviews', reviews: 3, low: 0.3, high: 0.9 },
            codex_builder: { usd_per_review: null, basis: 'subscription_seat' },
        },
        pool: [{ subagent_id: 'api_scout', last_execution: { observed_model: 'openai/gpt-5.6-luna', record_id: 'rev_7' } }],
        last_executions: { codex_builder: { effective: { route: 'agent_session:codex', model: 'gpt-5.6-sol-high' } } },
    });
    assert.equal(dom.row(0).facts.textContent, '≈$0.42 per review (median of 3 measured, $0.30–$0.90)');
    assert.deepEqual([dom.row(0).lastReview.hidden, dom.row(0).lastReview.dd.textContent], [false, 'openai/gpt-5.6-luna · record rev_7']);
    assert.equal(dom.row(1).facts.textContent, 'uses a session seat and time');
    assert.equal(dom.row(1).lastReview.dd.textContent, 'codex session · gpt-5.6-sol-high');
    assert.equal(dom.pool.count.textContent, 'Reviewers: 1');

    // The saved price belongs to the saved route, not to the edited one.
    dom.row(0).querySelector('[data-subagent-field="model"]').emit('input', 'openai/gpt-5.6-sol');
    assert.equal(dom.row(0).facts.textContent, '', 'nothing measured belongs to the edited route');

    // A failed read, or a pool error, prices nothing and says why.
    editor.load(setting([apiRow({ review_eligible: true })]));
    editor.setReviewPool({ load_error: 'Review pool facts could not be read: HTTP 503' });
    assert.equal(dom.row(0).facts.textContent, 'cost unknown');
    assert.equal(dom.pool.note.textContent, 'Review pool facts could not be read: HTTP 503');
    assert.equal(dom.pool.note.hidden, false);
    editor.setReviewPool({ config_error: 'row 2 route is malformed', pool: [], row_costs: {} });
    assert.equal(dom.pool.note.textContent, 'The saved review pool has an error: row 2 route is malformed');
    assert.equal(dom.row(0).facts.textContent, 'cost unknown');
    editor.setReviewPool({ row_costs: {}, pool: [], migration: { snapshot: 'state/review_lanes_snapshot.json', reported: false } });
    assert.deepEqual([dom.pool.note.hidden, dom.pool['history-text'].textContent], [true,
        'Rows whose origin is “From a former review lane” were converted from your review lanes; snapshot state/review_lanes_snapshot.json keeps their previous value.']);
    editor.destroy();
});

test('the pool note says what the migration did to the owner\'s review settings and when no pool row has credentials', () => {
    const dom = accessEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load(setting([apiRow({ review_eligible: true })]));
    const snapshot = 'state/review_migrations/20261008T101010Z-slots-to-pool.json';
    const receipt = (fields) => ({ snapshot, reported: true, trigger: 'lanes_key', error: '', source: 'document', ...fields });
    const pool = [{ subagent_id: 'api_scout', route: { target_id: 'openai/gpt-5.6-sol' }, cost: { basis: 'per_review' } }];

    // A completed conversion is provenance behind "Reviewer origin"; what still acts stays visible.
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'converted' }) });
    assert.deepEqual([dom.pool.note.hidden, dom.pool.history.hidden, dom.pool['history-text'].textContent], [true, false,
        `Rows whose origin is “From a former review lane” were converted from your review lanes; snapshot ${snapshot} keeps their previous value.`]);
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'factory', trigger: 'never_configured' }) });
    assert.equal(dom.pool['history-text'].textContent,
        `This install had no review settings, so factory reviewers were set up (rows whose origin is “Factory reviewer”); snapshot ${snapshot}.`);
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'factory', trigger: 'never_configured', source: 'environment' }) });
    assert.equal(dom.pool.note.textContent, 'The catalog from the environment runs instead of these rows.');
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'error', error: 'OUROBOROS_REVIEWER_SLOTS: row 2 has no model', source: 'error' }) });
    assert.equal(dom.pool.note.textContent,
        `Review migration failed: OUROBOROS_REVIEWER_SLOTS: row 2 has no model; your lanes were kept; snapshot ${snapshot}. Mark reviewers here and save to finish.`);
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'error', error: 'bad lanes', snapshot: '', source: 'error' }) });
    assert.equal(dom.pool.note.textContent,
        'Review migration failed: bad lanes; your lanes were kept; no snapshot was written. Mark reviewers here and save to finish.');
    // A receipt of an earlier document the owner has since re-saved says nothing.
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'converted', source: 'history' }) });
    assert.deepEqual([dom.pool.note.hidden, dom.pool.history.hidden], [true, true]);

    // VD3-08: every pool row without credentials is the loud fact; some rows is a shorter one.
    editor.setReviewPool({ row_costs: {}, pool, migration: null, pool_without_credentials: ['api_scout'] });
    assert.equal(dom.pool.note.textContent,
        'No pool row has credentials: none of the 1 reviewer model has an API key in this install, so every review will fail until a key is added or a reviewer with one is marked.');
    const two = [...pool, { subagent_id: 'critic', route: { target_id: 'anthropic/claude-fable-5' }, cost: { basis: 'per_review' } }];
    editor.setReviewPool({ row_costs: {}, pool: two, migration: null, pool_without_credentials: ['critic'] });
    assert.equal(dom.pool.note.textContent, 'No credentials in this install for critic: those seats cannot answer.');
    // Both facts stand side by side; a pool error still comes first.
    editor.setReviewPool({ row_costs: {}, pool, migration: receipt({ outcome: 'error', error: 'bad' }), pool_without_credentials: ['api_scout'] });
    assert.match(dom.pool.note.textContent, /^Review migration failed: bad; .* No pool row has credentials: /);
    editor.destroy();
});
