// Settings → Agents, Context beside Reasoning effort for a Cursor agent session: the windows an account lists for the
// row's model (`modelContexts`, read for the edited row alone), saved whole as the model (`cursor=context/<window>/<id>`).
// Synthetic fixture shaped like the engine's contract (engine packages/schema/src/model-context.ts); nothing reaches an
// engine. On any harness but Cursor `context/…` is an ordinary model id and none of this applies (engine INV-104).
import assert from 'node:assert/strict';
import test from 'node:test';

import { createAgentModelCatalog } from '../modules/agent_model_catalog.js';
import {
    bindReasoningFacets, contextFacet, contextFieldHtml, editContextModel, effortFieldHtml, modelPicked, syncReasoningFacets,
} from '../modules/agent_reasoning_facets.js';
import {
    ROUTE_KIND_AGENT_SESSION, compoundSessionEffort, contextSelectorModel, isModelContextSelector, modelContextSelectorError,
    sessionModelContexts,
} from '../modules/route_editor_primitives.js';
import { rowStatus, sessionRouteVerdict } from '../modules/subagent_status_primitives.js';
import { overlaid } from './helpers/overlay_page.js';
import {
    agentName, availableSubagentRowMarkup, availableSubagentsSavePayload, validateAvailableSubagentsSetting,
} from '../modules/subagents_settings.js';

const NEON = 'gemini-4-neon';
const offer = (context, level) => ({ selector: `context/${context}/${NEON}-${level}`, modelId: `${NEON}-${level}`,
    nativeId: `${NEON}[context=${context},reasoning_effort=${level}]`, context, label: context.toUpperCase(), effort: level });
const PERSONAL = [offer('1m', 'high'), offer('1m', 'xhigh'), offer('300k', 'high'), offer('300k', 'xhigh')];
const WORK = [offer('300k', 'high'), offer('300k', 'xhigh')];
// The family the chooser picks for Gemini 4 Neon: its members are the level ids the windows above name.
const FAMILY = { selector: `family/${NEON}`, label: 'Gemini 4 Neon', effortLevels: ['high', 'xhigh'],
    members: [{ effort: 'high', id: `${NEON}-high` }, { effort: 'xhigh', id: `${NEON}-xhigh` }] };

/** A Cursor session row as the server returns it; `null` for an account that listed no windows (an older answer), or
 *  in `families` for one whose families were not read. */
function cursorSession({ personal = PERSONAL, work = WORK, declaration = 'declared', families = {} } = {}) {
    const listed = { personal: [FAMILY], work: [FAMILY], ...families };
    const account = (id, contexts) => ({ credentialProfileId: id, availability: 'available', problem: null,
        catalog: { models: [{ id: `${NEON}-high` }, { id: `${NEON}-xhigh` }], ...(listed[id] ? { modelFamilies: listed[id] } : {}),
            ...(contexts ? { modelContexts: contexts } : {}) } });
    const accounts = [account('personal', personal), account('work', work)];
    return { id: 'cursor', model_contexts: declaration, model_catalog: { source: 'cursor', accounts },
        models: accounts.flatMap((item) => item.catalog.models.map((model) => ({ ...model, credential_profile_id: item.credentialProfileId }))) };
}
const accounts = (ids = ['personal', 'work']) => ({ profiles: { profiles: ids.map((id) => ({
    profile: { harness_id: 'cursor', profile_id: id, enabled: true }, status: { verification: 'passed' } })) } });
const agent = (model, pin = 'personal', target = `cursor=${model}`) => ({ subagent_id: 'neon', recommended_use: 'Review.',
    access: 'full', route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: target, ...(pin ? { credential_profile_id: pin } : {}) } });
const facetState = (answer, extra = {}) => ({ contextOffers: () => answer, accountsKnown: true, snapshot: accounts(),
    computers: null, ...extra });
const answered = (session = cursorSession()) => ({ session, reading: false });

/* A row element whose two facet controls take listeners: enough to drive a choice as the page binds it. */
function rowElement() {
    const nodes = new Map();
    return {
        querySelector(selector) {
            if (!nodes.has(selector)) nodes.set(selector, { listeners: {}, addEventListener(type, fn) { this.listeners[type] = fn; } });
            return nodes.get(selector);
        },
    };
}
function bound(row, state) {
    const el = rowElement(), calls = [];
    bindReasoningFacets(el, row, state, { markDirty: (options) => calls.push(['dirty', options]), paint: () => calls.push(['paint']) });
    const fire = (selector) => (value) => el.querySelector(selector).listeners.change({ target: { value } });
    return { calls, window: fire('[data-subagent-context-facet] [data-subagent-field="context"]'),
        level: fire('[data-subagent-effort-facet] [data-subagent-field="effort"]'),
        readAgain: () => el.querySelector('[data-subagent-context-read]').listeners.click() };
}
const optionValues = (html, id, attr = 'data-testid') => {
    const at = html.indexOf(`${attr}="${id}"`);
    if (at < 0) return null;
    const select = html.slice(at, html.indexOf('</select>', at));
    return [...select.matchAll(/<option value="([^"]*)"( selected)?/g)].map(([, value, on]) => (on ? `[${value}]` : value));
};
const saved = (row) => availableSubagentsSavePayload({ loaded: true, setting: { enabled: true, items: [row] } })
    .OUROBOROS_SUBAGENTS.items[0];

test('a context selector is engine vocabulary on Cursor only: elsewhere the same string is an ordinary model id', () => {
    assert.equal(isModelContextSelector('cursor', 'context/1m/gemini-4-neon-xhigh'), true);
    assert.equal(isModelContextSelector(' Cursor ', ' context/1m/gemini-4-neon-xhigh'), true);
    for (const harness of ['claude', 'agy', 'codex', '', undefined]) {
        assert.equal(isModelContextSelector(harness, 'context/foo'), false, `${harness}: an ordinary model id`);
    }
    assert.equal(isModelContextSelector('cursor', 'family/gemini-4-neon'), false);
    assert.equal(contextSelectorModel('cursor', 'context/1m/gemini-4-neon-xhigh'), 'gemini-4-neon-xhigh');
    assert.equal(contextSelectorModel('claude', 'context/foo'), 'context/foo');
    assert.equal(compoundSessionEffort('cursor=context/1m/gemini-4-neon-xhigh'), 'xhigh', 'the level is its model name’s own');
});

test('offers: a pin reads its account; Auto only what every usable account lists alike, once all of them answered', () => {
    const selectors = (read) => read.offers.map((item) => item.selector);
    const pinned = sessionModelContexts(cursorSession(), 'personal');
    assert.deepEqual([pinned.state, pinned.complete, selectors(pinned)], ['offered', true, PERSONAL.map((item) => item.selector)]);
    const both = { profiles: ['personal', 'work'] };
    const auto = sessionModelContexts(cursorSession(), '', both);
    assert.deepEqual([auto.complete, selectors(auto)], [true, WORK.map((item) => item.selector)], 'no 1M: work does not list it');
    assert.equal(sessionModelContexts(cursorSession({ work: null }), '', both).complete, false, 'a usable account unanswered');
    assert.equal(sessionModelContexts(cursorSession(), '', { profiles: ['personal', 'work', 'spare'] }).complete, false,
        'a usable account absent from the read');
    // One selector naming another level on another account is no common offer: nothing is glued across accounts.
    const odd = sessionModelContexts(cursorSession({ work: [{ ...offer('300k', 'high'), effort: 'xhigh' }, offer('300k', 'xhigh')] }), '', both);
    assert.deepEqual(selectors(odd), ['context/300k/gemini-4-neon-xhigh']);
    const malformed = sessionModelContexts(cursorSession({ personal: [null, { ...offer('1m', 'high'), selector: 'family/gemini-4-neon' },
        { ...offer('1m', 'high'), selector: 'context/1m/gemini 4' }, { ...offer('1m', 'high'), effort: undefined }, offer('1m', 'xhigh')] }), 'personal');
    assert.deepEqual(selectors(malformed), ['context/1m/gemini-4-neon-xhigh']);
    const silent = cursorSession({ personal: null, work: null, declaration: 'undeclared' });
    assert.equal(sessionModelContexts(silent, 'personal').state, 'unsupported');
    assert.equal(sessionModelContexts({ ...silent, model_contexts: 'unread' }, 'personal').state, 'unread');
});

test('a model’s offers by the same account’s lists alone: its own id, or the members of the family naming it', () => {
    const selectors = (read) => read.offers.map((item) => item.selector);
    const of = (model, session = cursorSession(), pin = 'personal', options = {}) => sessionModelContexts(session, pin, { model, ...options });
    const all = PERSONAL.map((item) => item.selector);
    assert.deepEqual(selectors(of(`family/${NEON}`)), all, 'a family: every window of each member, at its level');
    assert.deepEqual(selectors(of(`${NEON}-xhigh`)), all, 'a member: its family’s other level too');
    const unread = cursorSession({ families: { personal: null } });
    assert.deepEqual(selectors(of(`${NEON}-xhigh`, unread)), [offer('1m', 'xhigh').selector, offer('300k', 'xhigh').selector],
        'families unread: the model’s own offers only');
    const family = of(`family/${NEON}`, unread);
    assert.deepEqual([family.state, family.complete, family.offers], ['offered', false, []], 'a family waits for its members');
    assert.deepEqual(selectors(of(NEON)), [], 'no offer by a name’s likeness: the bare key is no member');
    const other = cursorSession({ families: { personal: [{ ...FAMILY, selector: 'family/other', members: [{ effort: 'high', id: 'other-high' }] }] } });
    assert.deepEqual(selectors(of(`family/${NEON}`, other)), [], 'another family’s members are not this one’s');
    const misnamed = cursorSession({ personal: [{ ...offer('1m', 'high'), effort: 'xhigh' }, offer('1m', 'xhigh')] });
    assert.deepEqual(selectors(of(`family/${NEON}`, misnamed)), [offer('1m', 'xhigh').selector], 'a member at another level is no offer of it');
    const auto = of(`family/${NEON}`, cursorSession({ families: { work: null } }), '', { profiles: ['personal', 'work'] });
    assert.equal(auto.complete, false, 'Auto: a usable account whose families are unread');
});

function catalogWith(t, rows, answer, editCursor = false) {
    const urls = [], changes = [];
    const fetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
        urls.push(String(url));
        const next = await answer(String(url));  // a gated answer arrives late, as its data
        if (next instanceof Error) throw next;
        return { ok: true, status: 200, json: async () => structuredClone(next) };
    };
    t.after(() => { globalThis.fetch = fetch; });
    const state = { providers: [], modelSources: [], computers: { agents: { away: 'office-mac' } } };
    const catalog = createAgentModelCatalog({ state, saved: true, editCursor, rows: () => rows, apiCatalogAllowed: () => true,
        supportsScopes: () => true, changed() { changes.push(true); }, adoptSources() {} });
    return { catalog, state, urls, changes, windows: () => urls.filter((url) => url.includes('contexts=1')) };
}
const ok = (session) => ({ read_state: 'ok', items: [], model_sources: [], errors: [], session_catalog: session });
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

test('windows are read for the edited Cursor row alone: never by the automatic pass, another harness or computer', async (t) => {
    const cursor = agent(`${NEON}-xhigh`);
    const claude = agent('context/foo', 'personal', 'claude=context/foo');
    const away = { ...agent(`${NEON}-xhigh`), subagent_id: 'away' };
    const { catalog, windows } = catalogWith(t, [cursor, claude, away], () => ok(cursorSession()));
    catalog.refresh({});
    await settle();
    assert.deepEqual(windows(), [], 'the automatic pass never asks an account for its windows');
    for (const row of [claude, away]) {
        assert.equal(catalog.contexts(row), null);
        catalog.read(row, true);
        catalog.open(row);
    }
    await settle();
    assert.deepEqual(windows(), [], 'claude=context/foo is an ordinary model; an agent on another computer is read there');
    catalog.read(cursor, true);
    assert.deepEqual(catalog.contexts(cursor), { session: undefined, reading: true }, 'the row says it is reading at once');
    await settle();
    const read = catalog.contexts(cursor);
    assert.equal(read.reading, false);
    assert.equal(sessionModelContexts(read.session, 'personal').offers.length, PERSONAL.length);
    assert.equal(windows().length, 1);
    assert.match(windows()[0], /harness_id=cursor&credential_profile_id=personal&contexts=1$/);
    catalog.readContexts(cursor);
    catalog.openContexts(cursor);
    await settle();
    assert.equal(windows().length, 1, 'an answered row is not asked again: its page shown anew keeps the list');
});

test('an explicit opening asks again only for windows still missing (a failed program read), never for `[]`', async (t) => {
    let answer = cursorSession({ personal: null });  // the pinned account's program read failed: no list at all
    const row = agent(`${NEON}-xhigh`);
    const { catalog, state, windows } = catalogWith(t, [row], () => ok(answer));
    catalog.openContexts(row);
    catalog.openContexts(row);
    assert.equal(catalog.contexts(row).reading, true);
    await settle();
    assert.equal(windows().length, 1, 'a read already out is this opening’s attempt');
    answer = cursorSession({ personal: [] });  // read, and no window offered
    catalog.openContexts(row);
    await settle();
    assert.equal(windows().length, 2, 'the missing list is asked for again');
    catalog.openContexts(row);
    catalog.open(row);
    catalog.read(row);
    await settle();
    assert.equal(windows().length, 2, '`[]` is an answer: kept');
    assert.equal(contextFacet(row, facetState(catalog.contexts(row))).state, 'none');
    // Another account's gap is not this pinned row's; on Auto it is.
    answer = cursorSession({ personal: null });
    const auto = agent(`${NEON}-xhigh`, '');
    const pinned = { ...agent(`${NEON}-high`, 'work'), subagent_id: 'pinned' };
    const before = windows().length;
    for (const item of [auto, pinned]) catalog.openContexts(item);
    await settle();
    for (const item of [auto, pinned]) catalog.openContexts(item);
    await settle();
    assert.deepEqual(windows().slice(before).map((url) => url.includes('credential_profile_id=work')), [false, true, false]);
    Object.assign(state, { accountsKnown: true, snapshot: accounts(['work']) });  // personal is not in rotation
    catalog.openContexts(auto);
    await settle();
    assert.equal(windows().length, before + 3, 'Auto asks only for its usable accounts’ lists');
});

test('Read again before choosing a model also recovers an unanswered owned Model list', async (t) => {
    const row = agent('');
    const session = cursorSession();
    let ordinary = new Error('no model list');
    const { catalog, state, urls, windows } = catalogWith(t, [row], (url) => url.includes('contexts=1') ? ok(session) : ordinary, true);
    Object.assign(state, { contextOffers: catalog.contexts, readContextOffers: catalog.retryContexts });
    catalog.read(row);
    await settle();
    assert.equal(contextFacet(row, state).state, 'unread', 'an answered context read does not hide the Model list failure');
    assert.equal(contextFacet(row, state).retry, true);
    ordinary = { ...ok({ ...session, models: [], model_catalog: { partial: true,
        accounts: [{ ...session.model_catalog.accounts[0], catalog: null }] } }), read_state: undefined, partial: true };
    bound(row, state).readAgain();
    await settle();
    assert.equal(contextFacet(row, state).retry, true, 'a partial ordinary read without model choices is still retryable');
    assert.equal(windows().length, 2);
    assert.equal(urls.length, 4);
    ordinary = ok(session);
    bound(row, state).readAgain();
    await settle();
    assert.equal(contextFacet(row, state).state, 'model');
    assert.equal(windows().length, 3);
    assert.equal(urls.length, 6);
    assert.equal(catalog.session(row).models[0].id, `${NEON}-high`);
});

test('an owned editor keeps its ordinary Model, Account and status while Context is pending or failed', async (t) => {
    const row = agent(`${NEON}-xhigh`), session = cursorSession();
    let release;
    const wait = new Promise((resolve) => { release = resolve; });
    const { catalog, state, urls } = catalogWith(t, [row], (url) => url.includes('contexts=1') ? wait : ok(session), true);
    Object.assign(state, { nativeSessionAccountScope: 'owned', catalogKnown: true, accountsKnown: true, quotaKnown: true,
        snapshot: { ...accounts(), harnesses: [session], availability_scope: { model: `${NEON}-xhigh`, requestKind: 'text', basis: 'quota_block' },
            quota: [{ subject: { harness: 'cursor', subject_id: 'personal' }, freshness: 'fresh', availability: { state: 'available' },
                constraints: [{ id: 'primary', used_ratio: 0.2 }] }] },
        cursorCatalog: catalog.cursorEditor, contextOffers: catalog.contexts, sessionCatalog: catalog.session });
    catalog.read(row);
    await settle();
    const checkOrdinary = () => {
        assert.equal(catalog.cursorEditor(row), null);
        assert.equal(catalog.session(row).models[0].id, `${NEON}-high`);
        assert.equal(sessionRouteVerdict(row, state).label, 'Available');
        const html = availableSubagentRowMarkup(row, state);
        assert.deepEqual(optionValues(html, 'account', 'data-subagent-field'), ['', '[personal]', 'work']);
    };
    checkOrdinary();
    assert.equal(contextFacet(row, state).state, 'reading');
    row.route.target_id = 'cursor=';
    assert.match(contextFieldHtml(row, 1, state), /data-subagent-context-facet data-state="model" hidden/,
        'the pending window read alone does not show Context before choosing a model');
    row.route.target_id = `cursor=${NEON}-xhigh`;
    release(new Error('window read failed'));
    await settle();
    checkOrdinary();
    assert.equal(contextFacet(row, state).state, 'unread');
    row.route.target_id = 'cursor=';
    assert.equal(catalog.contexts(row).modelsUnread, undefined);
    assert.equal(contextFacet(row, state).state, 'model', 'a window gap is not a failure to read the ordinary Model list');
    assert.equal(urls.length, 2);
});

test('managed Cursor never reuses or rereads the service catalog, including a split review seat', async (t) => {
    const reviewer = { ...agent(`${NEON}-xhigh`), review_eligible: true };
    const remote = { ...reviewer, subagent_id: 'away' };
    const raw = { ...agent(`${NEON}-xhigh`), route: { kind: 'api_model', target_id: `claudexor::cursor=${NEON}-xhigh` } };
    const work = { ...cursorSession(), context_account_scope: 'work' };
    const { catalog, state, urls } = catalogWith(t, [reviewer, remote, raw], (url) =>
        ok(url.includes('contexts=1') ? work : cursorSession()), true);
    catalog.refresh({ list: true, harness: 'cursor' }); // legacy Settings cached an ordinary reply before a scope was identified
    await settle();
    assert.ok(catalog.session(reviewer));

    state.nativeSessionAccountScope = 'work';
    state.computers.new_sessions = 'office-mac';
    const before = urls.length;
    catalog.refresh({ list: true });
    catalog.open(remote);
    catalog.read(reviewer, true);
    catalog.open(raw);
    await settle();
    for (const row of [reviewer, remote]) {
        assert.equal(catalog.cursorEditor(row), null, 'the remote form gets neither local model nor account choices');
        assert.ok(!catalog.get(row) && !catalog.session(row), 'a cached service result cannot leak into the form or banner');
        assert.equal(rowStatus(row, state).label, 'Checked at start');
    }
    assert.deepEqual(urls.slice(before).filter((url) => url.includes('harness_id=cursor')),
        ['/api/model-catalog?harness_id=cursor&credential_profile_id=personal&contexts=1']);
    assert.equal(catalog.contexts(reviewer).session.context_account_scope, 'work');
    assert.equal(catalog.contexts(remote), null, 'an explicitly remote reviewer gets no local windows');
    assert.ok(urls.some((url) => url.endsWith('source_id=cursor')), 'the raw API source keeps its own catalog');
});

test('a new managed form can first choose Cursor without any service Cursor descriptor', async (t) => {
    const draft = { ...agent('', ''), route: { kind: 'api_model', target_id: 'openai::gpt-test' } };
    const work = { ...cursorSession(), context_account_scope: 'work' };
    const { catalog, state, urls, windows } = catalogWith(t, [draft], () => ok(work), true);
    const service = { harnesses: [{ id: 'codex', enabled: true }] };
    assert.deepEqual(catalog.sessionSources(service), service.harnesses, 'an ordinary deployment only offers listed sources');
    Object.assign(state, { nativeSessionAccountScope: 'work', catalogKnown: true, snapshot: service,
        sessionSources: catalog.sessionSources, cursorCatalog: catalog.cursorEditor, contextOffers: catalog.contexts });
    const markup = () => availableSubagentRowMarkup(draft, state);
    assert.match(markup(), /<option value="session:cursor">Cursor \(agent\) · not checked<\/option>/);
    catalog.refresh();
    await settle();
    assert.deepEqual(windows(), []);
    const before = urls.length;
    draft.route = { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor' };
    catalog.read(draft);
    await settle();
    assert.deepEqual(urls.slice(before), ['/api/model-catalog?harness_id=cursor&contexts=1']);
    assert.equal(sessionRouteVerdict(draft, state).label, 'Not checked', 'model discovery does not certify a live run');
    assert.deepEqual(optionValues(markup(), 'account', 'data-subagent-field'), ['[]', 'personal', 'work']);
});

test('a managed chooser can use models from a partial account read and accepts a complete empty list', async (t) => {
    const row = agent('', ''), session = { ...cursorSession(), context_account_scope: 'work' };
    const [personal, work] = session.model_catalog.accounts;
    let reply = { ...ok({ ...session, models: session.models.filter((item) => item.credential_profile_id === 'personal'),
        model_catalog: { partial: true, accounts: [personal, { ...work, catalog: null }] } }), read_state: undefined, partial: true };
    const { catalog, state, urls, windows } = catalogWith(t, [row], () => reply, true);
    Object.assign(state, { nativeSessionAccountScope: 'work', contextOffers: catalog.contexts, cursorCatalog: catalog.cursorEditor });
    catalog.read(row);
    await settle();
    assert.equal(catalog.cursorEditor(row).session.models[0].id, `${NEON}-high`);
    assert.equal(contextFacet(row, state).retry, false, 'successful suggestions are not a failed Model read');
    row.route.target_id = `cursor=${NEON}-high`;
    assert.deepEqual(contextFacet(row, state).windows, [], 'an unanswered account still withholds a common context window');
    row.route.target_id = 'cursor=';
    reply = ok({ ...session, models: [], model_catalog: { partial: false, accounts: [{ ...personal,
        catalog: { models: [], modelFamilies: [], modelContexts: [] } }] } });
    catalog.retryContexts(row);
    await settle();
    assert.equal(contextFacet(row, state).state, 'model');
    assert.equal(contextFacet(row, state).retry, false, 'a complete empty list is not a failed Model read');
    assert.equal(urls.length, windows().length, 'the managed editor never reads the ordinary (owned) Model catalog');
});

test('a complete Auto keeps a pin the work engine itself answered for a confirmed Account choice', async (t) => {
    // Auto answers with the work engine's subscription rotation (its unpinned read is `route=local_session`-scoped;
    // the pinned read is unfiltered), so a saved pin the rotation does not carry can still be the engine's own.
    const rotation = { ...cursorSession(), context_account_scope: 'work',
        model_catalog: { partial: false, accounts: [cursorSession().model_catalog.accounts[0]] } };
    const keyed = { credentialProfileId: 'keyed', availability: 'available', problem: null, catalog: { models: [] } };
    const run = async (pin, reply) => {
        const row = { ...agent(`${NEON}-xhigh`, pin), subagent_id: 'pinned' };
        const twin = { ...agent(`${NEON}-xhigh`, ''), subagent_id: 'auto' };
        const { catalog, state, windows } = catalogWith(t, [row, twin], (url) =>
            url.includes(`credential_profile_id=${pin}&`) ? ok(reply) : ok(rotation), true);
        Object.assign(state, { nativeSessionAccountScope: 'work', catalogKnown: true, snapshot: accounts(),
            sessionSources: catalog.sessionSources, cursorCatalog: catalog.cursorEditor, contextOffers: catalog.contexts });
        catalog.read(twin);
        catalog.read(row);
        await settle();
        return { windows, editor: catalog.cursorEditor(row), markup: () => availableSubagentRowMarkup(row, state) };
    };
    // The unfiltered pinned answer names the saved pin beside the rotation's own rows and an api-key row.
    const pinned = { ...cursorSession(), context_account_scope: 'work',
        model_catalog: { source: 'cursor', accounts: [...cursorSession().model_catalog.accounts, keyed] } };
    const confirmed = await run('work', pinned);
    assert.deepEqual([confirmed.editor.profiles, confirmed.editor.accountsKnown, confirmed.editor.canDiscoverAccounts],
        [['personal', 'work'], true, false], 'the pin the rotation hides stays a choice beside it');
    assert.deepEqual(optionValues(confirmed.markup(), 'account', 'data-subagent-field'), ['', 'personal', '[work]']);
    assert.match(confirmed.markup(), /<option value="work" selected>work \(pinned\)<\/option>/, 'confirmed, not "not in discovery"');
    assert.doesNotMatch(confirmed.markup(), /keyed/, 'the unfiltered answer\'s other accounts join no menu');
    assert.equal(confirmed.windows().length, 2, 'the menu asks for nothing beyond the reads the form already made');
    // An ordinary matching id is already a rotation row: offered once, not twice.
    const ordinary = await run('personal', pinned);
    assert.deepEqual(ordinary.editor.profiles, ['personal']);
    assert.deepEqual(optionValues(ordinary.markup(), 'account', 'data-subagent-field'), ['', '[personal]']);
    // A pin no work answer names keeps its undiscovered state, and another engine's reply at the pin confirms nothing.
    const unconfirmed = await run('spare', pinned);
    assert.deepEqual(unconfirmed.editor.profiles, ['personal']);
    assert.match(unconfirmed.markup(), /<option value="spare" selected>spare \(not in discovery\)<\/option>/);
    const foreign = await run('work', cursorSession());  // the owned service answered at this pin, not the work engine
    assert.deepEqual(foreign.editor.profiles, ['personal']);
    assert.match(foreign.markup(), /<option value="work" selected>work \(not in discovery\)<\/option>/);
});

test('a blank managed Model shows its pending read and offers Read again if the partial reply has no choices', async (t) => {
    const row = agent('', ''), session = { ...cursorSession(), context_account_scope: 'work' };
    const { catalog, state } = catalogWith(t, [row], () => ({ ...ok({ ...session, models: [], model_catalog: {
        partial: true, accounts: [{ ...session.model_catalog.accounts[0], catalog: null }],
    } }), read_state: undefined, partial: true }), true);
    Object.assign(state, { nativeSessionAccountScope: 'work', contextOffers: catalog.contexts, cursorCatalog: catalog.cursorEditor });
    catalog.read(row);
    let html = contextFieldHtml(row, 1, state);
    assert.match(html, /data-subagent-context-facet data-state="reading">/);
    assert.match(html, /<div class="ui-action-row"><button [^>]*data-subagent-context-read[^>]* disabled>Read again/);
    await settle();
    html = contextFieldHtml(row, 1, state);
    assert.match(html, /data-subagent-context-facet data-state="unread">/);
    assert.match(html, /<div class="ui-action-row"><button [^>]*data-subagent-context-read[^>]*>Read again/);
    assert.doesNotMatch(html, /data-subagent-context-read[^>]* disabled/);
});

test('an older work engine can leave Model unanswered without losing Read again after the upgrade', async (t) => {
    const row = agent('', ''), session = { ...cursorSession(), context_account_scope: 'work' };
    let reply = new Error('catalog unavailable');
    const { catalog, state, urls, windows } = catalogWith(t, [row], () => reply, true);
    Object.assign(state, { nativeSessionAccountScope: 'work', contextOffers: catalog.contexts, cursorCatalog: catalog.cursorEditor,
        readContextOffers: catalog.retryContexts });
    catalog.openContexts(row, false);
    await settle();
    assert.equal(contextFacet(row, state).state, 'unread');

    reply = { ...ok({ ...session, model_contexts: 'undeclared', models: [], model_catalog: {
        partial: true, accounts: [{ ...session.model_catalog.accounts[0], catalog: null }],
    } }), read_state: undefined, partial: true };
    const { readAgain } = bound(row, state);
    readAgain();
    await settle();
    assert.equal(catalog.contexts(row).modelsUnread, true);
    assert.match(contextFieldHtml(row, 1, state), /<div class="ui-action-row"><button [^>]*data-subagent-context-read[^>]*>Read again/);
    assert.match(contextFacet(row, state).note, /model list could not be read.*work engine to Claudexor 6\.8\.0/);

    reply = ok(session);
    catalog.openContexts(row, false);  // a Settings refresh must not probe for an upgrade
    await settle();
    assert.equal(windows().length, 2);
    readAgain();
    readAgain();
    assert.equal(contextFacet(row, state).state, 'reading');
    await settle();
    assert.equal(contextFacet(row, state).state, 'model');
    assert.equal(catalog.cursorEditor(row).session.models[0].id, `${NEON}-high`);
    row.route.target_id = `cursor=${NEON}-xhigh`;
    assert.deepEqual(contextFacet(row, state).windows.map(({ value }) => value), ['300k']);
    assert.equal(urls.length, 3);
    assert.deepEqual(urls, windows(), 'recovery reads only the work engine');
});

test('retired or incompatible work evidence leaves a manual read even with no model selected', async (t) => {
    const row = agent('', 'personal'), work = { ...cursorSession(), context_account_scope: 'work' };
    let reply = ok(work);
    const { catalog, state, urls, windows } = catalogWith(t, [row], () => reply, true);
    Object.assign(state, { nativeSessionAccountScope: 'work', contextOffers: catalog.contexts, cursorCatalog: catalog.cursorEditor,
        readContextOffers: catalog.retryContexts });
    assert.equal(catalog.cursorEditor(row).canDiscoverAccounts, true, 'the configured source already says whose accounts to discover');
    catalog.refresh({ list: true });
    catalog.openContexts(row, false);
    await settle();
    assert.equal(catalog.contexts(row).modelsUnread, undefined);
    catalog.refresh({ harness: 'cursor' });
    catalog.openContexts(row, false);  // A repeated Settings adopt is not a second opening or a passive ACP read.
    await settle();
    assert.deepEqual([catalog.cursorEditor(row).session, catalog.contexts(row).modelsUnread, contextFacet(row, state).retry], [null, true, true]);
    assert.equal(windows().length, 1);
    reply = ok(cursorSession());  // plausible owned result at this exact pin, but not a work answer
    bound(row, state).readAgain();
    bound(row, state).readAgain();
    await settle();
    assert.deepEqual([catalog.cursorEditor(row).session, catalog.contexts(row).modelsUnread, contextFacet(row, state).retry], [null, true, true]);
    assert.equal(windows().length, 2, 'the duplicate gesture joins the current read');
    reply = ok(work);
    bound(row, state).readAgain();
    await settle();
    assert.equal(contextFacet(row, state).state, 'model');
    assert.equal(catalog.cursorEditor(row).session.context_account_scope, 'work');
    assert.equal(urls.length, 3, 'none of the three reads asked the owned service');
});

test('a last-known (stale) answer offers no window: its models and families stay as they are', async (t) => {
    const row = agent('context/1m/gemini-4-neon-xhigh');
    const { catalog, windows } = catalogWith(t, [row], () => ({ ...ok(cursorSession()), read_state: undefined, stale: true }));
    const state = facetState(null);
    state.contextOffers = (item) => catalog.contexts(item);
    catalog.readContexts(row);
    await settle();
    const session = catalog.contexts(row).session;
    assert.ok(session.model_catalog.accounts.every((account) => !Object.hasOwn(account.catalog, 'modelContexts')));
    assert.ok(session.model_catalog.accounts.every((account) => account.catalog.modelFamilies?.[0]?.selector === FAMILY.selector));
    const view = contextFacet(row, state);
    assert.deepEqual([view.state, view.value, view.group], ['unread', '1m', []]);
    assert.equal(view.note, 'Cursor’s context windows could not be read now. The saved window is checked when a run starts.');
    catalog.openContexts(row);
    await settle();
    assert.equal(windows().length, 2, 'a last-known answer is asked again by the next opening');
});

test('a read still out or a failed read offers nothing an earlier read listed; a saved window stays, Default leaves it',
    async (t) => {
        let fail = false;
        const row = agent('context/1m/gemini-4-neon-xhigh');
        const { catalog } = catalogWith(t, [row], (url) => (fail && url.includes('contexts=1') ? new Error('connection reset') : ok(cursorSession())));
        const state = facetState(null);
        state.contextOffers = (item) => catalog.contexts(item);
        catalog.read(row, true);
        let view = contextFacet(row, state);
        assert.deepEqual([view.state, view.value, view.level, view.windows], ['reading', '1m', 'xhigh', [{ value: '1m', label: '1m' }]]);
        await settle();
        view = contextFacet(row, state);
        assert.deepEqual([view.state, view.value, view.level, view.levels], ['offered', '1m', 'xhigh', ['high', 'xhigh']]);
        fail = true;
        catalog.readContexts(row, true);
        assert.equal(contextFacet(row, state).state, 'reading', 'an earlier answer offers nothing while another is out');
        await settle();
        const gap = catalog.contexts(row).session;
        assert.equal(gap.model_contexts, 'unread');
        assert.ok(gap.model_catalog.accounts.every((account) => !Object.hasOwn(account.catalog, 'modelContexts')));
        view = contextFacet(row, state);
        assert.deepEqual([view.state, view.value, view.windows.map((item) => item.value)], ['unread', '1m', ['1m']]);
        assert.equal(row.route.target_id, 'cursor=context/1m/gemini-4-neon-xhigh', 'nothing here rewrites the row');
        const { window } = bound(row, state);
        window('');
        assert.equal(row.route.target_id, `cursor=${NEON}-xhigh`, 'Default: the model the window named');
    });

test('legacy → 1M at the same level → High → 300K → Default keeps High on its model; Save writes the selector whole', () => {
    const row = agent(`${NEON}-xhigh`);
    const state = facetState(answered());
    const html = `${contextFieldHtml(row, 1, state)}${effortFieldHtml(row, 1, state, (label, control) => control)}`;
    assert.deepEqual(optionValues(html, 'agent-model-context'), ['[]', '1m', '300k']);
    assert.match(html, /data-subagent-context-facet data-state="offered"/);
    assert.match(html, /X-High · in the model name/, 'a legacy row keeps its level in its name');
    const { calls, window, level } = bound(row, state);
    window('');
    assert.deepEqual(calls, [], 'Default in force picked again is no edit');
    window('1m');
    assert.equal(row.route.target_id, 'cursor=context/1m/gemini-4-neon-xhigh', 'the offer of this very model at 1M');
    assert.deepEqual(calls, [['dirty', { structural: true }], ['paint']]);
    let markup = effortFieldHtml(row, 1, state, (label, control) => control);
    assert.deepEqual(optionValues(markup, 'agent-model-effort'), ['high', '[xhigh]'], 'Extra High is kept');
    level('xhigh');
    assert.equal(calls.length, 2, 'the level in force picked again is no edit');
    level('high');
    assert.equal(row.route.target_id, 'cursor=context/1m/gemini-4-neon-high', 'another level is another ready selector');
    window('300k');
    assert.equal(row.route.target_id, 'cursor=context/300k/gemini-4-neon-high');
    assert.equal('effort' in row, false, 'no pin beside a selector');
    assert.deepEqual(Object.keys(saved(row)).filter((key) => key.startsWith('_ui')), [], 'drafting marks are never saved');
    assert.deepEqual(saved(row).route, { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'cursor=context/300k/gemini-4-neon-high',
        credential_profile_id: 'personal' });
    window('');
    assert.deepEqual([row.route.target_id, 'effort' in row], [`cursor=${NEON}-high`, false],
        'Default drops the window, never the level the owner chose after it');
    markup = contextFieldHtml(row, 1, state);
    assert.deepEqual(optionValues(markup, 'agent-model-context'), ['[]', '1m', '300k']);
    assert.deepEqual(validateAvailableSubagentsSetting({ enabled: true, items: [row] }), []);
});

test('reopened with a saved pair, before its read answers: both choices shown, testids in place, nothing rewritten', () => {
    const row = agent('context/1m/gemini-4-neon-xhigh');
    const state = facetState({ session: undefined, reading: true });
    const html = availableSubagentRowMarkup(row, { catalogKnown: false, accountsKnown: false, quotaKnown: false,
        statusError: '', snapshot: null, contextOffers: state.contextOffers }, 0);
    assert.deepEqual(optionValues(html, 'agent-model-context'), ['', '[1m]']);
    assert.deepEqual(optionValues(html, 'agent-model-effort'), ['[xhigh]']);
    assert.ok(html.indexOf('data-testid="agent-model-context"') < html.indexOf('data-testid="agent-model-effort"'));
    assert.match(html, /data-subagent-field="model"[^>]*value="gemini-4-neon-xhigh"/, 'Model shows the model, Context its window');
    assert.match(html, /Reading the context windows Cursor offers here…/);
    assert.equal(row.route.target_id, 'cursor=context/1m/gemini-4-neon-xhigh');
    assert.deepEqual(saved(row).route.target_id, 'cursor=context/1m/gemini-4-neon-xhigh');
});

test('Auto: a missing or unread usable account offers no new pair, a saved one not listed everywhere stays with an exit', () => {
    const fresh = agent(`${NEON}-xhigh`, '');
    for (const [label, state] of [
        ['work listed nothing', facetState(answered(cursorSession({ work: null })))],
        ['a usable account was not read', facetState(answered(), { snapshot: accounts(['personal', 'work', 'spare']) })],
        ['Accounts not read', facetState(answered(), { accountsKnown: false })],
    ]) {
        const view = contextFacet(fresh, state);
        assert.deepEqual([view.state, view.windows], ['incomplete', []], label);
        assert.match(contextFieldHtml(fresh, 1, state), /data-testid="agent-model-context"[^>]* disabled/);
        const { calls, window } = bound(fresh, state);
        window('1m');
        assert.deepEqual([fresh.route.target_id, calls], [`cursor=${NEON}-xhigh`, []], label);
    }
    // Every usable account answered: only their common windows, 300K, are offered.
    const common = contextFacet(fresh, facetState(answered()));
    assert.deepEqual([common.state, common.windows.map((item) => item.value)], ['offered', ['300k']]);
    const family = agent(`family/${NEON}`, '');
    assert.deepEqual(contextFacet(family, facetState(answered())).windows.map((item) => item.value), ['300k']);
    assert.equal(contextFacet(family, facetState(answered(cursorSession({ families: { work: null } })))).state, 'incomplete',
        'a usable account whose families are unread offers its family nothing');
    const savedOne = agent('context/1m/gemini-4-neon-xhigh', '');
    const state = facetState(answered());
    const view = contextFacet(savedOne, state);
    assert.deepEqual([view.state, view.value, view.windows.map((item) => item.label)], ['stale', '1m', ['300K', '1m (not offered now)']]);
    assert.equal(savedOne.route.target_id, 'cursor=context/1m/gemini-4-neon-xhigh');
    bound(savedOne, state).window('');
    assert.equal(savedOne.route.target_id, `cursor=${NEON}-xhigh`);
});

test('the family row (Gemini 4 Neon, Auto level): a window waits for an explicit level; Default leaves the window, keeps that level', () => {
    const row = agent(`family/${NEON}`);
    const state = facetState(answered());
    const view = contextFacet(row, state);
    assert.deepEqual([view.state, view.value, view.windows.map((item) => item.value)], ['offered', '', ['1m', '300k']]);
    const { window, level } = bound(row, state);
    window('1m');
    assert.equal(row.route.target_id, `cursor=family/${NEON}`, 'no level is guessed for Auto');
    assert.match(validateAvailableSubagentsSetting({ enabled: true, items: [row] }).join(' '),
        /needs a level for its 1M context window, or Default under Context\./);
    const markup = effortFieldHtml(row, 1, state, (label, control) => control);
    assert.deepEqual(optionValues(markup, 'agent-model-effort'), ['[]', 'high', 'xhigh']);
    assert.match(markup, /Choose a level/);
    level('xhigh');
    assert.equal(row.route.target_id, 'cursor=context/1m/gemini-4-neon-xhigh');
    assert.deepEqual(validateAvailableSubagentsSetting({ enabled: true, items: [row] }), []);
    window('300k');
    assert.equal(row.route.target_id, 'cursor=context/300k/gemini-4-neon-xhigh');
    window('');
    assert.deepEqual([row.route.target_id, row.effort], [`cursor=family/${NEON}`, 'xhigh'],
        'Default takes the window away, not the level chosen for it (its first one): the family at Extra High');
    // A level the owner set on the row is explicit: the window takes it at once, and Default gives it back.
    const pinned = { ...agent(`family/${NEON}`), effort: 'high' };
    const pick = bound(pinned, state).window;
    pick('300k');
    assert.deepEqual([pinned.route.target_id, 'effort' in pinned], ['cursor=context/300k/gemini-4-neon-high', false]);
    pick('');
    assert.deepEqual([pinned.route.target_id, pinned.effort], [`cursor=family/${NEON}`, 'high']);
    // Context alone changes only the window: a level edited after it stays when Default leaves it, on the family.
    const edited = { ...agent(`family/${NEON}`), effort: 'high' };
    const facets = bound(edited, state);
    facets.window('1m');
    facets.level('xhigh');
    facets.window('300k');
    assert.equal(edited.route.target_id, 'cursor=context/300k/gemini-4-neon-xhigh');
    facets.window('');
    assert.deepEqual([edited.route.target_id, edited.effort], [`cursor=family/${NEON}`, 'xhigh']);
    // A bare key no account lists as a member is offered nothing by its likeness.
    const bare = contextFacet(agent(NEON), state);
    assert.deepEqual([bare.state, bare.windows], ['none', []]);
    assert.equal(bare.note, 'No context window is listed for this model.');
    assert.match(contextFieldHtml(agent(NEON), 1, state), /data-state="none">\s*<label class="ui-field">Context <select[^>]* hidden disabled/);
    assert.doesNotMatch(contextFieldHtml(edited, 1, state), /data-state="offered" hidden/);
});

test('filtering Model and picking the same member keeps its exact window only until a committed change', () => {
    const selector = `cursor=${offer('1m', 'xhigh').selector}`;
    const row = agent(offer('1m', 'xhigh').selector), state = facetState(answered());
    assert.equal(editContextModel(row, state, 'neon'), true);
    assert.equal(row.route.target_id, 'cursor=neon', 'the model filter is editable text');
    assert.equal(editContextModel(row, state, `${NEON}-xhigh`), true);
    assert.equal(saved(row).route.target_id, selector);
    bound(row, state).window('');
    assert.equal(editContextModel(row, state, `${NEON}-xhigh`), null);
    assert.equal(saved(row).route.target_id, `cursor=${NEON}-xhigh`, 'Default clears any restoration path');
    row.route.target_id = selector;
    editContextModel(row, state, `${NEON}-high`);
    assert.equal(saved(row).route.target_id, `cursor=${NEON}-high`, 'another exact member cannot pick up the window');
    row.route.target_id = 'claude=context/example';
    modelPicked(row);
    row.route.target_id = 'cursor=neon';
    assert.equal(editContextModel(row, state, `${NEON}-xhigh`), null, 'a change of source forgets the edit');
});

test('an incomplete pasted selector remains Model text so clearing it really clears the draft', () => {
    const row = agent(offer('1m', 'xhigh').selector), state = facetState(answered());
    assert.equal(editContextModel(row, state, 'context/1m'), true);
    assert.equal(row.route.target_id, 'cursor=context/1m');
    assert.equal(contextSelectorModel('cursor', 'context/1m'), 'context/1m');
    assert.equal(editContextModel(row, state, ''), true);
    assert.equal(saved(row).route.target_id, 'cursor');
    assert.equal(editContextModel(row, state, `${NEON}-xhigh`), true);
    assert.equal(saved(row).route.target_id, `cursor=${offer('1m', 'xhigh').selector}`);
});

test('a saved window with another listed level names the missing pair and keeps the owner selection until a choice', () => {
    const row = agent(offer('1m', 'xhigh').selector), state = facetState(answered(cursorSession({ personal: [offer('1m', 'high')] })));
    const view = contextFacet(row, state);
    assert.deepEqual([view.state, view.level, view.levels], ['pair_unavailable', 'xhigh', ['high']]);
    assert.match(view.note, /1M is unavailable at X-High/);
    assert.match(effortFieldHtml(row, 1, state, (_, value) => value), /<option value="xhigh" selected disabled>X-High \(not offered\)<\/option>/);
    assert.equal(row.route.target_id, `cursor=${offer('1m', 'xhigh').selector}`);
    bound(row, state).level('high');
    assert.equal(row.route.target_id, `cursor=${offer('1m', 'high').selector}`);
});

test('a pending 300K choice replaces 1M before account, engine and context-catalog changes', () => {
    const row = agent(offer('1m', 'xhigh').selector);
    let answer = answered(cursorSession({ personal: [offer('1m', 'xhigh'), offer('300k', 'high')] }));
    const state = facetState(null, { contextOffers: () => answer });
    const { window, level } = bound(row, state);
    window('300k');
    assert.equal(saved(row).route.target_id, `cursor=${NEON}-xhigh`, 'no hidden 1M under the draft');
    for (const [pin, computers, next] of [
        ['work', null, { reading: false }],  // the account changed before its list answered
        ['work', { agents: { neon: 'office' } }, { reading: false }],
        ['work', { agents: { neon: 'office' } }, answered()],
        ['work', null, { reading: true }],
    ]) {
        row.route.credential_profile_id = pin;
        state.computers = computers;
        answer = next;
        const view = contextFacet(row, state);
        assert.equal(view.value, '300k');
        assert.match(view.note, /^300K still needs a level\./);
        assert.doesNotMatch(view.note, /saved window|1M/);
        assert.match(validateAvailableSubagentsSetting({ enabled: true, items: [row] }).join(' '), /needs a level for its 300K/);
    }
    answer = answered();
    level('high');
    assert.equal(saved(row).route.target_id, `cursor=${offer('300k', 'high').selector}`);
});

test('saved and reopened: Default leaves for the member it names, Model for the family at Auto; no pin left behind', () => {
    const editing = agent(`family/${NEON}`);
    const state = facetState(answered());
    const { window, level } = bound(editing, state);
    window('1m');
    level('xhigh');
    const reopened = structuredClone(saved(editing));  // a page Save reloads the roster from what it wrote
    assert.deepEqual([reopened.route.target_id, Object.keys(reopened).filter((key) => key.startsWith('_ui'))],
        ['cursor=context/1m/gemini-4-neon-xhigh', []]);
    bound(reopened, state).window('');
    assert.deepEqual([reopened.route.target_id, 'effort' in reopened], [`cursor=${NEON}-xhigh`, false]);
    const viaModel = structuredClone(saved(editing));
    viaModel.route.target_id = `cursor=family/${NEON}`;  // the Model field's pick, as its handler makes it
    modelPicked(viaModel);
    const view = contextFacet(viaModel, state);
    assert.deepEqual([view.state, view.value, view.level, 'effort' in viaModel], ['offered', '', '', false]);
    assert.match(effortFieldHtml(viaModel, 1, state, (label, control) => control), /data-facet="select"/, 'Auto, as before the window');
});

test('no Context where Cursor does not run the row here: another harness, another computer, no page', () => {
    const claude = agent('context/foo', 'personal', 'claude=context/foo');
    const state = facetState(answered());
    assert.equal(contextFacet(claude, state), null);
    assert.equal(contextFieldHtml(claude, 1, state), '');
    assert.match(availableSubagentRowMarkup(claude, { catalogKnown: false, accountsKnown: false, snapshot: null,
        contextOffers: state.contextOffers }, 0), /data-subagent-field="model"[^>]*value="context\/foo"/);
    assert.equal(contextFacet(agent(`${NEON}-xhigh`), { ...state, contextOffers: null }), null);
    const oldCore = contextFacet(agent(`${NEON}-xhigh`), facetState({ unsupported: true }));
    assert.deepEqual([oldCore.state, oldCore.retry], ['unsupported', false], 'an old Ouroboros endpoint cannot retry this read');
    const away = contextFacet(agent('context/1m/gemini-4-neon-xhigh'), facetState(answered(), { computers: { agents: { neon: 'office-mac' } } }));
    assert.deepEqual([away.state, away.value, away.group], ['away', '1m', []], 'that computer checks it when a run starts');
});

test('a read answering patches the facets in place: options, state and note follow, the effort select keeps its node', () => {
    const row = agent('context/1m/gemini-4-neon-xhigh');
    let answer = { session: undefined, reading: true };
    const state = facetState(null);
    state.contextOffers = () => answer;
    const node = (extra = {}) => ({ dataset: {}, innerHTML: '', value: '', disabled: false, textContent: '', ...extra });
    let writes = 0;
    const browserSelect = () => {
        let html = '';
        const control = node();
        Object.defineProperty(control, 'innerHTML', { get: () => html, set: (markup) => {
            writes += 1;
            html = markup.replace(/ selected>/g, ' selected="">'); // serialized options are not their original markup
        } });
        return control;
    };
    const select = browserSelect(), note = node(), levels = browserSelect();
    const context = node({ querySelector: (selector) => ({ '[data-subagent-field="context"]': select, '[data-subagent-context-note]': note })[selector] });
    const facet = node({ dataset: { facet: 'context' } });
    const el = { querySelector: (selector) => ({ '[data-subagent-context-facet]': context, '[data-subagent-effort-facet]': facet,
        '[data-subagent-effort-facet] [data-subagent-field="effort"]': levels })[selector] || null };
    const hooks = { markDirty() {}, paint() {} };
    syncReasoningFacets(el, row, 0, state, hooks);
    assert.deepEqual([context.dataset.state, select.value, select.disabled], ['reading', '1m', false]);
    answer = answered();
    syncReasoningFacets(el, row, 0, state, hooks);
    assert.deepEqual([context.dataset.state, select.value, note.textContent],
        ['offered', '1m', 'A larger window can cost more. Cursor checks the window when a run starts.']);
    assert.match(select.innerHTML, /<option value="300k">300K<\/option>/);
    assert.deepEqual([facet.innerHTML, levels.value], ['', 'xhigh'], 'the same mode patches its select, never redraws it');
    assert.match(levels.innerHTML, /<option value="high">High<\/option>/);
    const before = writes;
    assert.match(select.innerHTML, / selected=""/);
    syncReasoningFacets(el, row, 0, state, hooks);
    assert.equal(writes, before, 'an unrelated repaint cannot replace either native menu’s options');
});

test('status: a saved window is not checked by the flat model list, which never lists it; elsewhere the id is ordinary', () => {
    const session = cursorSession();
    const quota = (harness, model) => ({ availability_scope: { model, requestKind: 'text', basis: 'quota_block' },
        quota: [{ subject: { harness, subject_id: 'personal' }, freshness: 'fresh', availability: { state: 'available' },
            constraints: [{ id: 'primary', used_ratio: 0.2 }] }] });
    const state = (harness, model) => ({ catalogKnown: true, accountsKnown: true, quotaKnown: true,
        snapshot: { harnesses: [{ ...session, id: harness }], ...accounts(), ...quota(harness, model) } });
    const selector = 'context/1m/gemini-4-neon-xhigh';
    for (const pin of ['personal', '']) {
        const verdict = sessionRouteVerdict(agent(selector, pin), state('cursor', selector));
        assert.equal(verdict.label, 'Not checked', pin || 'Auto');
        assert.match(verdict.text, /the context window is checked when a run starts/);
        assert.doesNotMatch(verdict.text, /unavailable/);
    }
    assert.equal(sessionRouteVerdict(agent(`${NEON}-xhigh`), state('cursor', `${NEON}-xhigh`)).label, 'Available');
    const claudeProfiles = { profiles: { profiles: [{ profile: { harness_id: 'claude', profile_id: 'personal', enabled: true },
        status: { verification: 'passed' } }] } };
    const claude = state('claude', 'context/foo');
    claude.snapshot = { ...claude.snapshot, ...claudeProfiles };
    assert.match(sessionRouteVerdict(agent('context/foo', 'personal', 'claude=context/foo'), claude).text,
        /selected model context\/foo currently unavailable/, 'on Claude it is an ordinary model, judged by its list');
});

test('a context selector saves only in the engine codec’s form, as a family selector does in its own', () => {
    for (const model of ['context/1m/gemini-4-neon-xhigh', 'context/300k/gemini-4-neon-minimal', 'context/1m/vendor/gemini-4-neon-high',
        'context/1.5m_x/a--xhigh']) {
        assert.equal(modelContextSelectorError('cursor', model), '', model);
    }
    for (const model of ['context/', 'context/1m', 'context/1m/', 'context//gemini-4-neon-xhigh', 'context/1M/gemini-4-neon-xhigh',
        'context/1m/gemini-4-neon', 'context/1m/xhigh', 'context/1m/-xhigh', 'context/1m/gemini-high-xhigh',
        'context/1m/gemini-xhigh-fast', 'context/1m/gemini[x]-xhigh', 'context/1m/gemini 4-xhigh', ' context/1m/gemini-4-neon-xhigh']) {
        assert.match(modelContextSelectorError('cursor', model), /is not a context selector \(context\/<window>\/<model>-<level>\)/, model);
    }
    assert.equal(modelContextSelectorError('claude', 'context/'), '', 'elsewhere an ordinary model id');
    for (const model of ['context/', 'context/1m/gemini-4-neon']) {
        assert.match(validateAvailableSubagentsSetting({ enabled: true, items: [agent(model)] }).join(' '), /is not a context selector/, model);
    }
    assert.deepEqual(validateAvailableSubagentsSetting({ enabled: true, items: [agent('context/1m/gemini-4-neon-xhigh')] }), []);
});

test('only an explicit level is offered: an offer with no level, or another level than its id’s, is none', () => {
    const levelless = cursorSession({ personal: [{ ...offer('1m', 'xhigh'), effort: '' }, { ...offer('1m', 'high'), effort: 'auto' },
        { ...offer('300k', 'xhigh'), selector: 'context/1m/gemini-4-neon-xhigh' }, offer('300k', 'high')] });
    assert.deepEqual(sessionModelContexts(levelless, 'personal').offers.map((item) => item.selector), [offer('300k', 'high').selector]);
});

test('an agent is named with its window, so Default, 300K and 1M rows of one model read apart', () => {
    assert.equal(agentName(agent('context/1m/gemini-4-neon-xhigh', '')), 'gemini-4-neon-xhigh/1m');
    assert.equal(agentName(agent('context/300k/gemini-4-neon-xhigh')), 'gemini-4-neon-xhigh/300k/@personal');
    assert.equal(agentName(agent(`${NEON}-xhigh`, '')), `${NEON}-xhigh`);
    assert.equal(agentName(agent('context/foo', '', 'claude=context/foo')), 'foo', 'elsewhere an ordinary id, named as any');
});

test('only a confirmed change of Cursor account or program retires window evidence, without starting another read', async (t) => {
    let release;
    let gate = new Promise((resolve) => { release = resolve; });
    const row = agent(`${NEON}-xhigh`);
    const { catalog, state, windows } = catalogWith(t, [row], (url) => (gate && url.includes('contexts=1') ? gate : ok(cursorSession())));
    const accountView = (verifiedAt, claude = '') => {
        const snapshot = accounts();
        snapshot.profiles.profiles[0].status.last_verified_at = verifiedAt;
        if (claude) snapshot.profiles.profiles.push({ profile: { harness_id: 'claude', profile_id: claude, enabled: true }, status: { verification: 'passed' } });
        return { reads: { accounts: 'ok' }, snapshot };
    };
    Object.assign(state, { contextOffers: catalog.contexts, readContextOffers: (item) => catalog.readContexts(item, true) });
    catalog.openContexts(row);
    assert.equal(catalog.observeContextAccounts(accountView('before')), false, 'first Accounts confirmation does not cancel the pending read');
    catalog.refresh({ accounts: true });
    assert.equal(catalog.contexts(row).reading, true);
    release(ok(cursorSession()));
    await settle();
    assert.equal(sessionModelContexts(catalog.contexts(row).session, 'personal').offers.length, PERSONAL.length);
    assert.equal(catalog.observeContextAccounts(accountView('before', 'new-claude')), false);
    assert.ok(catalog.contexts(row).session, 'another harness signing in cannot drop a Cursor answer');
    assert.equal(catalog.observeContextAccounts(accountView('after', 'new-claude')), true);
    assert.deepEqual(catalog.contexts(row), { session: undefined, reading: false }, 'the old 1M is no choice now');
    assert.match(contextFieldHtml(row, 1, state), /have not been read[^<]*<\/span>\s*<div[^>]*><button[^>]*>Read again/);
    await settle();
    assert.equal(windows().length, 1, 'retiring asks nothing by itself');
    // A read out when the program changes: its late answer is dropped, never an offer.
    gate = new Promise((resolve) => { release = resolve; });
    bound(row, state).readAgain();
    await settle();
    assert.equal(windows().length, 2, 'the second read is out');
    assert.equal(catalog.contexts(row).reading, true);
    catalog.refresh({ harness: 'cursor' });
    release(ok(cursorSession()));  // a valid 200, late: only the generation check drops it
    await settle();
    assert.deepEqual(catalog.contexts(row), { session: undefined, reading: false });
    gate = null;
    catalog.refresh({ harness: 'claude' });
    catalog.refresh({ list: true });
    await settle();
    assert.equal(windows().length, 2, 'another program and the automatic pass ask for no window');
    catalog.openContexts(row);
    await settle();
    assert.equal(windows().length, 3, 'the next opening asks anew');
    assert.ok(catalog.contexts(row).session);
});

test('on Auto, only a real local account-specific choice merits a pin suggestion', () => {
    const row = agent(`${NEON}-xhigh`, '');
    const empty = facetState(answered(cursorSession({ personal: [], work: [] })));
    const some = facetState(answered(cursorSession({ work: [] })));
    assert.doesNotMatch(contextFacet(row, empty).note, /Choose a Cursor account/);
    assert.match(contextFacet(row, some).note, /Choose a Cursor account/);
    row.review_eligible = true;
    some.computers = { new_sessions: 'vps', agents: {}, engines: [{ name: 'vps', label: 'Build box' }] };
    assert.doesNotMatch(contextFacet(row, some).note, /Choose a Cursor account/);
});

test('managed Context uses the work engine’s accounts, never the owned rotation or an incomplete work catalog', () => {
    const row = agent(`${NEON}-xhigh`, '');
    const view = (session, partial = false) => contextFacet(row, facetState(answered({ ...session, context_account_scope: 'work',
        model_catalog: { ...session.model_catalog, partial } }), { snapshot: accounts(['owned-only']) }));
    assert.deepEqual(view(cursorSession()).windows.map((item) => item.value), ['300k']);
    assert.deepEqual(view(cursorSession(), true).windows, []);
    assert.deepEqual(view(cursorSession({ work: null })).windows, []);
    assert.doesNotMatch(view(cursorSession({ work: [] })).note, /Choose a Cursor account/);
    const empty = { ...cursorSession(), model_catalog: { accounts: [] } };
    assert.deepEqual([view(empty).state, view(empty, true).state], ['no_accounts', 'unread']);
    const unknown = { ...empty, context_account_scope: 'work' };
    assert.equal(contextFacet(row, facetState(answered(unknown))).state, 'unread', 'no coverage flag is not an empty work rotation');
    row.route.credential_profile_id = 'owned-only';
    assert.deepEqual(view(cursorSession()).windows, []);
    row.route.credential_profile_id = 'personal';
    assert.deepEqual(view(cursorSession()).windows.map((item) => item.value), ['1m', '300k']);
});

const accountView = (value) => ({ reads: { accounts: value ? 'ok' : 'failed' }, snapshot: value });

for (const work of [true, false]) {
    test(`the first catalog read survives an Accounts change; its ${work ? 'work' : 'owned'} answer has the right lifetime`, async (t) => {
        const row = agent(`${NEON}-xhigh`), first = accounts();
        let release;
        let reply = new Promise((resolve) => { release = resolve; });
        const { catalog, windows } = catalogWith(t, [row], () => reply, true);
        catalog.observeContextAccounts(accountView(first));
        catalog.openContexts(row, false);
        await settle();
        const moved = accounts();
        moved.profiles.profiles[0].status.last_verified_at = 'new-sign-in'; // same pin, different account evidence
        catalog.observeContextAccounts(accountView(moved));
        assert.equal(catalog.contexts(row).reading, true, 'we have not read which engine answers');
        const session = { ...cursorSession(), ...(work ? { context_account_scope: 'work' } : {}) };
        release(ok(session));
        await settle();
        const view = (item) => contextFacet(item, facetState(catalog.contexts(item), { cursorCatalog: catalog.cursorEditor }));
        assert.deepEqual(view(row).windows.map(({ value }) => value), work ? ['1m', '300k'] : []);
        assert.equal(windows().length, 1);
        if (!work) {
            reply = ok(cursorSession());
            catalog.readContexts(row, true);
            await settle();
            assert.deepEqual(view(row).windows.map(({ value }) => value), ['1m', '300k'], 'a fresh owned answer still offers windows');
            return;
        }
        // A non-work reply must not replace the proven work source, even if it is valid JSON and the pin matches.
        reply = ok(cursorSession());
        catalog.readContexts(row, true);
        await settle();
        assert.deepEqual(view(row).windows, []);
        assert.equal(catalog.cursorEditor(row).session, null);
        assert.equal(catalog.contexts(row).session.context_account_scope, 'work');
    });
}

test('a pinned owned answer stays retired after Accounts recovers unchanged, including a retry during the gap', async (t) => {
    const row = agent(`${NEON}-xhigh`);
    let reply = ok(cursorSession()), release;
    const { catalog, state, windows } = catalogWith(t, [row], () => reply, true);
    state.nativeSessionAccountScope = 'owned';
    catalog.observeContextAccounts(accountView(accounts()));
    catalog.openContexts(row, false);
    await settle();
    const view = () => contextFacet(row, facetState(catalog.contexts(row)));
    assert.equal(view().state, 'offered');
    reply = new Promise((resolve) => { release = resolve; });
    catalog.readContexts(row, true);
    await settle();
    assert.equal(catalog.observeContextAccounts(accountView(null)), true);
    assert.deepEqual(view().windows, [], 'losing Accounts retires confirmed windows and the in-flight request');
    reply = ok(cursorSession({ personal: WORK }));
    catalog.readContexts(row, true);
    await settle();
    assert.deepEqual(view().windows.map(({ value }) => value), ['300k'], 'the explicit new pinned read can answer during the gap');
    catalog.observeContextAccounts(accountView(accounts()));
    release(ok(cursorSession()));
    await settle();
    assert.deepEqual(view().windows.map(({ value }) => value), ['300k'], 'the overtaken 1M does not return on unchanged recovery');
    catalog.open(row);  // opening Model still reads its ordinary catalog, not the windows
    await settle();
    assert.equal(windows().length, 3);

    catalog.observeContextAccounts(accountView(null));
    reply = new Promise((resolve) => { release = resolve; });
    catalog.readContexts(row, true);
    await settle();
    const moved = accounts();
    moved.profiles.profiles[0].status.last_verified_at = 'signed-in-during-gap';
    assert.equal(catalog.observeContextAccounts(accountView(moved)), true);
    release(ok(cursorSession()));
    await settle();
    assert.deepEqual(view().windows, [], 'changed Accounts supersede even a pending read started during the gap');
    reply = ok(cursorSession());
    catalog.readContexts(row, true);
    await settle();
    assert.deepEqual(view().windows.map(({ value }) => value), ['1m', '300k']);
    assert.equal(windows().length, 5);
});

test('an overtaken first owned answer resolves the source and refreshes the editor even after the pin changes', async (t) => {
    let release;
    const wait = new Promise((resolve) => { release = resolve; });
    const row = agent(`${NEON}-xhigh`);
    const { catalog, changes } = catalogWith(t, [row], () => wait, true);
    catalog.observeContextAccounts(accountView(accounts()));
    catalog.openContexts(row, false);
    await settle();
    assert.ok(catalog.cursorEditor(row), 'before a legacy read identifies the source, no service data is shown');
    const moved = accounts();
    moved.profiles.profiles[0].status.last_verified_at = 'changed-personal';
    catalog.observeContextAccounts(accountView(moved));
    row.route.credential_profile_id = 'work';
    const before = changes.length;
    release(ok(cursorSession()));
    await settle();
    assert.equal(changes.length, before + 1, 'the active pin needs to repaint its source, not the old pin’s offers');
    assert.equal(catalog.cursorEditor(row), null, 'the old answer identified the engine, but not current windows');
    row.route.credential_profile_id = 'personal';
    assert.deepEqual(catalog.contexts(row), { session: undefined, reading: false });
});

test('an opening asks again what the facet itself finds incomplete: a family whose members are unread', async (t) => {
    let answer = cursorSession({ families: { personal: null } });
    const row = agent(`family/${NEON}`);
    const { catalog, windows } = catalogWith(t, [row], () => ok(answer));
    catalog.openContexts(row);
    await settle();
    assert.equal(contextFacet(row, facetState(catalog.contexts(row))).state, 'unread');
    answer = cursorSession();
    catalog.openContexts(row);
    await settle();
    assert.equal(windows().length, 2, 'an answer without the family’s members is no complete one');
    assert.equal(contextFacet(row, facetState(catalog.contexts(row))).state, 'offered');
    catalog.openContexts(row);
    await settle();
    assert.equal(windows().length, 2);
    // Auto before Accounts is read: the same projection over every account the answer lists, families included.
    answer = cursorSession({ families: { work: null } });
    const auto = { ...agent(`family/${NEON}`, ''), subagent_id: 'auto' };
    for (let round = 0; round < 2; round += 1) { catalog.openContexts(auto); await settle(); }
    assert.equal(windows().length, 4, 'a listed account whose families are unread is asked again on Auto too');
    answer = cursorSession();
    for (let round = 0; round < 2; round += 1) { catalog.openContexts(auto); await settle(); }
    assert.equal(windows().length, 5, 'complete for every listed account: kept');
    assert.ok(windows().slice(2).every((url) => url.endsWith('harness_id=cursor&contexts=1')));
});

test('a marked reviewer whose work goes to another engine reviews here: its windows are read and offered, said so', async (t) => {
    const computers = { new_sessions: 'vps', agents: {}, engines: [{ name: 'vps', label: 'Build box', trusted: true, enabled: true }] };
    const reviewer = { ...agent(`${NEON}-xhigh`), review_eligible: true };
    const helper = { ...agent(`${NEON}-xhigh`), subagent_id: 'helper' };
    const view = contextFacet(reviewer, facetState(answered(), { computers }));
    assert.equal(view.state, 'offered');
    assert.match(view.note, /Reviews here; Build box checks its other runs\.$/);
    const { asked } = overlaid(() => `<p>${contextFacet(reviewer, facetState(answered(), { computers })).note}</p>`);
    assert.ok(asked.includes('Reviews here; {computer} checks its other runs.') && asked.length === 2, 'its name is a value; the sentence before it is asked for by itself');
    assert.equal(contextFacet(helper, facetState(answered(), { computers })).state, 'away', 'a helper there says nothing of a reviewer');
    const pinnedThere = { ...reviewer, subagent_id: 'there' };
    assert.equal(contextFacet(pinnedThere, facetState(answered(), { computers: { ...computers, agents: { there: 'vps' } } })).state, 'away',
        'the agent’s own engine is its review seat too');
    const { catalog, state, windows } = catalogWith(t, [reviewer, helper], () => ok(cursorSession()));
    state.computers = computers;
    catalog.openContexts(helper);
    catalog.openContexts(reviewer);
    await settle();
    assert.equal(windows().length, 1);
    assert.match(windows()[0], /harness_id=cursor&credential_profile_id=personal&contexts=1$/);
});
