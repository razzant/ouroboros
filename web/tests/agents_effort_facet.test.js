// Settings → Agents, the effort facet of a row (DECISIONS v3 §6): the select's empty option is
// Auto (the chat range; a Reviewer reviews at its top); a row whose level is in the model name
// — a session slug `cursor=…-xhigh[-fast]` or the API-wrapped `claudexor::agy=…-high` — shows the
// read-only "<Level> · in the model name" instead. The facet follows the model IN PLACE (select
// <-> read-only) on every model or source edit, keeping the caret, and the owner's pick of a
// named model clears the pin in the draft so the row still saves.
import assert from 'node:assert/strict';
import test from 'node:test';

import {
    ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL, apiConnections, compoundSessionEffort, compoundSessionEffortConflict,
} from '../modules/route_editor_primitives.js';
import {
    availableSubagentRowMarkup, availableSubagentsSavePayload, createAvailableSubagentsEditor, validateAvailableSubagentsSetting,
} from '../modules/subagents_settings.js';

const QUIET = { catalogKnown: false, accountsKnown: false, quotaKnown: false, statusError: '', snapshot: null };
const api = (extra = {}) => ({ subagent_id: 'scout', recommended_use: 'Research.',
    route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-x' }, ...extra });
const session = (extra = {}) => ({ subagent_id: 'builder', recommended_use: 'Build.', access: 'full',
    route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-test' }, ...extra });

/* A row's elements are found in its markup; a node's innerHTML can be rewritten, after which
   its own children are found in the new markup — enough to watch the facet swap in place. */
function fakeNode(html) {
    const children = new Map();
    return {
        _html: html, textContent: '', hidden: false, dataset: {}, listeners: {},
        get innerHTML() { return this._html; },
        set innerHTML(value) { this._html = String(value); children.clear(); },
        setAttribute() {}, toggleAttribute() {}, removeAttribute() {},
        addEventListener(type, fn) { this.listeners[type] = fn; },
        querySelector(selector) {
            const key = selector.match(/^\[(data-[a-z-]+)(?:="([^"]+)")?\]/);
            if (!key) return null;
            const needle = key[2] ? `${key[1]}="${key[2]}"` : key[1];
            const at = this._html.indexOf(needle);
            if (at < 0) return null;
            if (!children.has(selector)) children.set(selector, fakeNode(this._html.slice(at)));
            return children.get(selector);
        },
        querySelectorAll: () => [],
    };
}
function fakeEditorDom() {
    let rows = [];
    const toolbar = fakeNode('data-subagents-enabled data-subagents-intent data-review-pool-stays data-review-pool-count data-subagents-validation');
    const container = {
        scrollTop: 0,
        set innerHTML(html) {
            rows = [...html.matchAll(/<article[^>]*data-subagent-row="([^"]+)"[^>]*>([\s\S]*?)<\/article>/g)]
                .map(([, key, body]) => Object.assign(fakeNode(body), { dataset: { subagentRow: key } }));
        },
        querySelector(selector) {
            const row = selector.match(/^\[data-subagent-row="([^"]+)"\]$/)?.[1];
            return row ? rows.find((item) => item.dataset.subagentRow === row) || null : toolbar.querySelector(selector);
        },
        querySelectorAll: (selector) => (selector === '[data-subagent-row]' ? rows : []),
    };
    return { doc: { getElementById: () => container }, rows: () => rows };
}
const facetOf = (row) => row.querySelector('[data-subagent-effort-facet]');
const typeModel = (row, value) => row.querySelector('[data-subagent-field="model"]').listeners.input({ target: { value } });
const chooseEffort = (row, value) => row.querySelector('[data-subagent-effort-facet] [data-subagent-field="effort"]').listeners.change({ target: { value } });

test('the level in a model name is read for session targets and API-wrapped Claudexor models alike', () => {
    assert.equal(compoundSessionEffort('cursor=gpt-5.6-sol-high-fast'), 'high');
    assert.equal(compoundSessionEffort('claudexor::cursor=gpt-5.6-sol-high-fast'), 'high');
    assert.equal(compoundSessionEffort('claudexor::agy=gemini-3.7-flash-xhigh'), 'xhigh');
    assert.equal(compoundSessionEffort('claudexor::codex=gpt-6-astra-high'), '', 'only Cursor and Agy encode a level');
    assert.equal(compoundSessionEffort('openai::gpt-5.6-terra-high'), '');
    assert.equal(compoundSessionEffortConflict('claudexor::agy=gemini-3.7-flash-xhigh', 'low'), 'xhigh');
    assert.equal(compoundSessionEffortConflict('claudexor::agy=gemini-3.7-flash-xhigh', 'xhigh'), '', 'the same level is no conflict');
});

test('a stored pin beside a named model: a session row is refused, an API-wrapped row still saves', () => {
    const setting = (row) => ({ enabled: true, items: [row] });
    const sessionNamed = session({ route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor=grok-4.7-xhigh-fast' }, effort: 'low' });
    assert.match(validateAvailableSubagentsSetting(setting(sessionNamed)).join(' '), /conflicts with compound route effort “xhigh”/);
    // A factory reviewer seat or an older row may carry an explicit level beside `claudexor::cursor=…-xhigh`:
    // the name wins when it runs, and the rest of the catalog must still save.
    const apiNamed = api({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::cursor=grok-4.7-xhigh-fast' }, effort: 'low' });
    assert.deepEqual(validateAvailableSubagentsSetting(setting(apiNamed)), []);
});

test('markup: Auto reads the work’s effort, a Reviewer the top of it, a named row the level in the model name', () => {
    const plain = availableSubagentRowMarkup(api(), QUIET, 0);
    assert.match(plain, /data-subagent-effort-facet[^>]*><select class="ui-control" data-subagent-field="effort"/);
    assert.match(plain, /<option value="" selected>Auto \(work’s effort\)<\/option>/);
    assert.match(plain, /title="Preferred reasoning effort — default: within the chat range"/);
    assert.match(availableSubagentRowMarkup(api({ review_eligible: true }), QUIET, 0),
        /<option value="" selected>Auto \(reviews at the top of the chat range\)<\/option>/);
    for (const row of [session({ route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor=gpt-5.6-sol-xhigh-fast' } }),
        api({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::agy=gemini-3.7-flash-xhigh' }, review_eligible: true })]) {
        const html = availableSubagentRowMarkup(row, QUIET, 0);
        assert.match(html, /data-subagent-effort-named="xhigh"[^>]*>X-High · in the model name<\/span>/);
        assert.doesNotMatch(html, /data-subagent-field="effort"/, 'no select for a named row');
        assert.doesNotMatch(html, /reviews at/, 'the name decides, not the pool default');
    }
    // All eight raw tiers stay selectable on an ordinary row.
    const select = plain.slice(plain.indexOf('data-subagent-field="effort"'));
    const options = [...select.slice(0, select.indexOf('</select>')).matchAll(/<option value="([a-z]*)"/g)].map((m) => m[1]);
    assert.deepEqual(options, ['', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra']);
});

// A Cursor session row and a Cursor subscription (API-wrapped `claudexor::cursor=…`) row: the
// Source select fixes the harness, the model field types the slug.
for (const [kind, make, prefix] of [
    ['session', () => session({ effort: 'low', route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor=gpt-test' } }), 'cursor='],
    ['API', () => api({ effort: 'low', route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor::cursor=gpt-test' } }), 'claudexor::cursor='],
]) {
    test(`a ${kind} row: ordinary -> named -> named -> ordinary swaps the facet in place, clears the pin, and saves`, () => {
        const dom = fakeEditorDom();
        const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
        editor.load({ enabled: true, items: [make()] });
        const [row] = dom.rows();
        const facet = facetOf(row);
        const named = `${prefix}gpt-5.6-sol-high-fast`;
        assert.match(facet.innerHTML, /data-subagent-field="effort"/);
        assert.equal(editor.setting.items[0].effort, 'low');
        // The owner picks a model whose name carries the level: read-only facet, pin gone.
        typeModel(row, 'gpt-5.6-sol-high-fast');
        assert.equal(editor.setting.items[0].route.target_id, named);
        assert.equal(facet.dataset.named, 'high');
        assert.match(facet.innerHTML, /High · in the model name/);
        assert.doesNotMatch(facet.innerHTML, /data-subagent-field="effort"/);
        assert.equal('effort' in editor.setting.items[0], false, 'a named model retires the pin in the draft');
        assert.equal(dom.rows()[0], row, 'the row was patched, not rebuilt');
        let saved = availableSubagentsSavePayload({ loaded: true, setting: editor.setting }).OUROBOROS_SUBAGENTS.items[0];
        assert.equal('effort' in saved, false);
        assert.equal(saved.route.target_id, named);
        // Named -> another named: the facet follows the new level, still in place.
        typeModel(row, 'grok-4.7-xhigh-fast');
        assert.equal(editor.setting.items[0].route.target_id, `${prefix}grok-4.7-xhigh-fast`);
        assert.equal(facet.dataset.named, 'xhigh');
        assert.match(facet.innerHTML, /X-High · in the model name/);
        assert.equal(dom.rows()[0], row);
        // Back to an ordinary model: the select returns, Auto, no stale pin, and it edits again.
        typeModel(row, 'gpt-test');
        assert.equal(editor.setting.items[0].route.target_id, `${prefix}gpt-test`);
        assert.equal(facet.dataset.named, undefined);
        assert.match(facet.innerHTML, /<option value="" selected>Auto \(work’s effort\)<\/option>/);
        chooseEffort(row, 'medium');
        assert.equal(editor.setting.items[0].effort, 'medium');
        saved = availableSubagentsSavePayload({ loaded: true, setting: editor.setting }).OUROBOROS_SUBAGENTS.items[0];
        assert.equal(saved.effort, 'medium');
        editor.destroy();
    });
}

test('named -> another named: a session slug under a new level re-reads the facet without a rebuild', () => {
    const dom = fakeEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load({ enabled: true, items: [session({ route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor=gpt-5.6-sol-high-fast' } })] });
    const [row] = dom.rows();
    const facet = facetOf(row);
    assert.match(facet.innerHTML, /High · in the model name/);
    typeModel(row, 'grok-4.7-xhigh-fast');
    assert.equal(editor.setting.items[0].route.target_id, 'cursor=grok-4.7-xhigh-fast');
    assert.equal(facet.dataset.named, 'xhigh');
    assert.match(facet.innerHTML, /X-High · in the model name/);
    assert.equal(dom.rows()[0], row);
    assert.deepEqual(availableSubagentsSavePayload({ loaded: true, setting: editor.setting }).OUROBOROS_SUBAGENTS.items[0].route,
        { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor=grok-4.7-xhigh-fast' });
    editor.destroy();
});

/* A model chosen apart from its effort (Claudexor's `family/<key>`, owner decision 2026-12-03): the facet treats the
   selector as naming no level, so Auto inherits and an explicit level pins; catalog offers live in
   model_family_selectors.test.js. */
const familyRow = (extra = {}) => ({ subagent_id: 'neon', recommended_use: 'Review.', access: 'full',
    route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'agy=family/gemini-4-neon', ...extra.route }, ...extra.row });
const savedRow = (editor) => availableSubagentsSavePayload({ loaded: true, setting: editor.setting }).OUROBOROS_SUBAGENTS.items[0];

for (const harness of ['agy', 'cursor']) {
    test(`${harness}: legacy named pin -> family (Auto inherits) -> explicit effort -> save -> reopen keeps both`, () => {
        const legacy = harness === 'agy' ? 'gemini-4-neon-high' : 'grok-4.7-high';
        const family = harness === 'agy' ? 'family/gemini-4-neon' : 'family/grok-4.7';
        const dom = fakeEditorDom();
        const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
        editor.load({ enabled: true, items: [familyRow({ route: { target_id: `${harness}=${legacy}` } })] });
        let [row] = dom.rows();
        assert.equal(facetOf(row).dataset.named, 'high', 'the saved exact pin reopens read-only, unchanged');
        assert.equal(savedRow(editor).route.target_id, `${harness}=${legacy}`);
        typeModel(row, family);
        assert.equal(editor.setting.items[0].route.target_id, `${harness}=${family}`, 'the selector is saved as typed, never a native id');
        assert.equal(facetOf(row).dataset.named, undefined);
        assert.match(facetOf(row).innerHTML, /<option value="" selected>Auto \(work’s effort\)<\/option>/);
        assert.equal('effort' in savedRow(editor), false, 'Auto: the work’s effort decides at each start');
        chooseEffort(row, 'low');
        const saved = savedRow(editor);
        assert.deepEqual([saved.route.target_id, saved.effort], [`${harness}=${family}`, 'low']);
        // Reopen what was saved: the family and its pin come back as they were written.
        const again = fakeEditorDom();
        const reopened = createAvailableSubagentsEditor({ doc: again.doc, win: null });
        reopened.load({ enabled: true, items: [saved] });
        [row] = again.rows();
        assert.match(facetOf(row).innerHTML, /<option value="low" selected>low<\/option>/);
        assert.deepEqual(savedRow(reopened), saved);
    });
}

test('a reviewer family row reviews at the top of the chat range unless pinned', () => {
    const html = availableSubagentRowMarkup(familyRow({ row: { review_eligible: true } }), QUIET, 0);
    assert.match(html, /<option value="" selected>Auto \(reviews at the top of the chat range\)<\/option>/);
    assert.doesNotMatch(html, /in the model name/);
});


// The setup contract's Kimi table (kimi_code.effort_contract), substituted: the facet shows what the table says,
// so a rule the server changes reaches Agents without a web change.
const KIMI_TIERS = { none: 'low', minimal: 'low', low: 'low', medium: 'high', high: 'high', xhigh: 'max', max: 'max', ultra: 'max' };
const kimiContract = (profiles = {}, tiers = KIMI_TIERS) => ({ 'openai-compatible': { kimiEffort: { tiers, profiles: {
    'kimi-code': { adjustable: ['k3.1-pro', 'k3'], fixed: ['kimi-for-coding-highspeed'], default: 'adjustable' },
    'kimi-payg': { adjustable: ['kimi-k3'], fixed: ['kimi-k2.6'], default: 'generic' }, ...profiles } } } });
const KIMI_ADDRESS = { 'kimi-code': 'https://api.kimi.ai/coding/v1', 'kimi-payg': 'https://api.moonshot.ai/v1' };
const kimiKey = (profile, name = 'mine') => ({ OUROBOROS_CONNECTIONS: [{ kind: 'openai-compatible', name, profile,
    base_url: KIMI_ADDRESS[profile] || 'https://example.test/v1', api_key: 'fixture' }] });
const optionValues = (html) => [...html.matchAll(/<option value="(.*?)"/g)].map((hit) => hit[1]);

test('Kimi efforts follow the setup contract for the named key and the exact model, keeping older pins shown', () => {
    const facet = (profile, model, effort, providerProfiles = kimiContract()) => {
        const row = api({ route: { kind: ROUTE_KIND_API_MODEL, target_id: `openai-compatible@mine::${model}` }, effort });
        const connections = apiConnections(kimiKey(profile), providerProfiles);
        return availableSubagentRowMarkup(row, { ...QUIET, connections }, 0).split('data-subagent-field="effort"')[1].split('</select>')[0];
    };
    for (const [profile, model] of [['kimi-code', 'k3.1-pro'], ['kimi-payg', 'kimi-k3'], ['kimi-code', 'future-model']]) {
        const html = facet(profile, model, 'max');
        assert.deepEqual(optionValues(html), ['', 'low', 'high', 'max'], `${profile} ${model}`);
        assert.match(html, /<option value="max" selected>Max<\/option>/);
        assert.doesNotMatch(html, /reasoning<\/option>/, 'the level is its word, as on every other row');
    }
    assert.match(facet('kimi-code', 'k3', 'medium'), /value="medium" selected disabled>Medium \(saved; sends High\)/);
    assert.match(facet('kimi-code', 'kimi-for-coding-highspeed'), /disabled><option value="" selected>Fixed by the model/);
    assert.match(facet('kimi-payg', 'kimi-k2.6'), /disabled><option value="" selected>Fixed by the model/);
    const pinned = facet('kimi-payg', 'kimi-k2.6', 'high');
    assert.doesNotMatch(pinned, /^[^>]*disabled>/, 'a saved pin keeps the select open, so it can be cleared');
    assert.match(pinned, /value="high" selected disabled>High \(saved; fixed by model\)/);
    // The common scale: no Kimi key, an unlisted Open Platform ID, an ID spelled otherwise, or no table at all.
    assert.match(facet('', 'kimi-k3'), /value="none"/, 'a model name never makes a key Kimi’s');
    assert.match(facet('kimi-payg', 'future-model'), /value="ultra"/);
    assert.match(facet('kimi-payg', 'Kimi-K3'), /value="ultra"/, 'the ID is matched exactly, as the request names it');
    assert.match(facet('kimi-code', 'k3.1-pro', '', {}), /value="none"/, 'no rules without the contract');
    // A substituted table: the server's own change reaches the facet.
    assert.match(facet('kimi-payg', 'kimi-k3', '', kimiContract({ 'kimi-payg': { adjustable: [], fixed: ['kimi-k3'], default: 'generic' } })),
        /Fixed by the model/);
    assert.deepEqual(optionValues(facet('kimi-code', 'k3', '', kimiContract({}, { ...KIMI_TIERS, medium: 'medium' }))),
        ['', 'low', 'medium', 'high', 'max']);
});

test('an API agent on the local lane keeps the common scale whatever its key', () => {
    const row = api({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai-compatible@mine::k3.1-pro (local)' } });
    const html = availableSubagentRowMarkup(row, { ...QUIET, connections: apiConnections(kimiKey('kimi-code'), kimiContract()) }, 0);
    assert.deepEqual(optionValues(html.split('data-subagent-field="effort"')[1].split('</select>')[0]),
        ['', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra']);
});

test('Kimi levels arrive with a late contract and successive changes keep the same bound select', () => {
    const dom = fakeEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    const kind = 'openai-compatible', name = 'work';
    editor.setSourceContext({ settings: kimiKey('kimi-code', name) });
    editor.load({ enabled: true, items: [api({ route: { kind: ROUTE_KIND_API_MODEL, target_id: `${kind}@${name}::k3` }, effort: 'medium' })] });
    assert.match(facetOf(dom.rows()[0]).innerHTML, /<option value="medium" selected>medium<\/option>/,
        'before the contract arrives: the common scale, nothing claimed');
    // A browser patches the drawn row (paint's discovery path); this stub redraws it, so the row is read again.
    editor.setSourceContext({ settings: kimiKey('kimi-code', name), providerProfiles: kimiContract() });
    const [row] = dom.rows();
    const facet = facetOf(row);
    assert.equal(facet.dataset.facet, 'kimi:low,high,max');
    assert.match(facet.innerHTML, /value="medium" selected disabled>Medium \(saved; sends High\)/);
    const select = facet.querySelector('[data-subagent-field="effort"]');
    for (const tier of ['low', 'high', 'max']) {
        chooseEffort(row, tier);
        assert.equal(editor.setting.items[0].effort, tier);
        assert.equal(facet.querySelector('[data-subagent-field="effort"]'), select);
    }
    editor.destroy();
});

// The table's keys may arrive in any order (a serializer that sorts them, as the setup fixture's do): the levels stand
// in the common scale's order all the same, each stored as the tier of its own name.
test('Kimi levels stand in the common scale\'s order whatever order the table\'s keys arrive in', () => {
    const sorted = Object.fromEntries(Object.entries(KIMI_TIERS).sort(([a], [b]) => a.localeCompare(b)));
    const row = api({ route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai-compatible@mine::k3.1-pro' }, effort: 'medium' });
    const html = availableSubagentRowMarkup(row, { ...QUIET, connections: apiConnections(kimiKey('kimi-code'), kimiContract({}, sorted)) }, 0)
        .split('data-subagent-field="effort"')[1].split('</select>')[0];
    assert.deepEqual(optionValues(html), ['', 'low', 'high', 'max', 'medium']);
    assert.match(html, /<option value="low">Low<\/option><option value="high">High<\/option><option value="max">Max<\/option>/);
    assert.match(html, /value="medium" selected disabled>Medium \(saved; sends High\)/);
});
