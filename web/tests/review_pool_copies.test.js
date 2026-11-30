// The "copies of one model" offer of the Available-subagents editor (owner Q5=A): a review pool
// whose rows run one engine (`sameEngineAs`) says what the copies cost, and its button removes
// them from the DRAFT only; the owner's Save writes the change. Diverse rows, a single row,
// unmarked or switched-off look-alikes and another effort never offer it.
import assert from 'node:assert/strict';
import test from 'node:test';

import { ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL } from '../modules/route_editor_primitives.js';
import { createAvailableSubagentsEditor, reviewCopiesText, reviewPoolCopies, validateAvailableSubagentsSetting } from '../modules/subagents_settings.js';
import { renderListBelowHtml } from '../modules/agents_list_view.js';
import { accessEditorDom } from './helpers/subagents_editor.js';
import { bindComputerField, reviewSeat } from '../modules/agent_computer_field.js';
import { createAgentsStep } from '../modules/onboarding_agents_step.js';

const MAIN = 'openai-compatible::glm-5.3';
const api = (id, extra = {}) => ({ subagent_id: id, recommended_use: 'Reviews.', effort: 'high',
    route: { kind: ROUTE_KIND_API_MODEL, target_id: MAIN }, review_eligible: true, ...extra });
const session = (id, extra = {}) => ({ subagent_id: id, recommended_use: 'Reviews.', access: 'full', effort: 'medium',
    route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'claude=claude-opus-5-5' }, review_eligible: true, ...extra });
const catalog = (items) => ({ enabled: true, items });
const offer = (items) => {
    const setting = catalog(items);
    return reviewCopiesText(reviewPoolCopies(setting), items.filter((row) => row.review_eligible && row.enabled !== false).length);
};

test('copies of one model are grouped under the first pool row and priced as repeated runs', () => {
    const twins = catalog([api('review-1', { minted_from: 'factory_default' }), api('review-2', { minted_from: 'factory_default' }),
        api('review-3', { minted_from: 'factory_default' })]);
    assert.deepEqual(reviewPoolCopies(twins), [{ keep: 0, copies: [1, 2] }]);
    assert.equal(offer(twins.items), 'Subagents 1, 2 and 3 are copies of one model: a review that asks all of them pays for '
        + '3 runs of it and gets no second opinion. The pool has 1 independent seat, with or without the copies.');
    // What the former one-harness subscription wizard saved: the owner's own row marked plus two minted twins.
    assert.deepEqual(reviewPoolCopies(catalog([session('primary-builder'), session('review-claude', { minted_from: 'factory_default' }),
        session('review-claude-2', { minted_from: 'factory_default' })])), [{ keep: 0, copies: [1, 2] }]);
    // An unmarked delegation row on the same engine is no pool row: the first MARKED row is kept.
    const helper = catalog([api('helper', { review_eligible: undefined }), api('review-1'), api('review-2')]);
    assert.deepEqual(reviewPoolCopies(helper), [{ keep: 1, copies: [2] }]);
    // Copies beside a distinct reviewer: keeping one leaves two answers, not one.
    const mixed = [api('a'), api('b'), api('c', { route: { kind: ROUTE_KIND_API_MODEL, target_id: 'anthropic::claude-opus-5' } })];
    assert.equal(offer(mixed), 'Subagents 1 and 2 are copies of one model: a review that asks all of them pays for 2 runs of it '
        + 'and gets no second opinion. The pool has 2 independent seats, with or without the copies.');
    const other = { route: { kind: ROUTE_KIND_API_MODEL, target_id: 'anthropic::claude-opus-5' } };
    const pairs = catalog([api('a'), api('b'), api('c', other), api('d', other)]);
    assert.deepEqual(reviewPoolCopies(pairs), [{ keep: 0, copies: [1] }, { keep: 2, copies: [3] }]);
    assert.equal(offer(pairs.items), 'Subagents 1 and 2; Subagents 3 and 4 are copies of one model per group: a review that asks '
        + 'every copy pays for each one and gets no second opinion. The pool has 2 independent seats, with or without the copies.');
});

test('the offer promises no count of answers per review: how many seats a review asks follows the strictness', () => {
    // Advisory may ask one copy and Cyber Pro none (IMPL_SPEC §2): the line prices asking every copy and counts
    // the pool's independent seats, never that every copy runs or that its answers decide or block each review.
    const other = { route: { kind: ROUTE_KIND_API_MODEL, target_id: 'anthropic::claude-opus-5' } };
    for (const items of [[api('a'), api('b'), api('c')], [api('a'), api('b'), api('c', other)], [api('a'), api('b'), api('c', other), api('d', other)]]) {
        const text = offer(items);
        assert.match(text, /a review that asks (all of them|every copy) pays for/);
        assert.match(text, /The pool has \d independent seats?, with or without the copies\.$/);
        assert.doesNotMatch(text, /each review pays|decides? each review|block or pass|answers decide/);
    }
});

test('one model on two Engines is no copy: Keep one takes only the same-Engine duplicate', () => {
    // A saved place rides the row itself (PR-era route.engine, remote_placement.with_computers);
    // the plain editor offers no Engine select, so this split is the saved one.
    const trio = [session('review-1'), session('review-2', { minted_from: 'factory_default' }),
        session('review-3', { minted_from: 'factory_default' })];
    trio[1].route.engine = 'test-box';
    assert.deepEqual(reviewPoolCopies(catalog(trio)), [{ keep: 0, copies: [2] }]);
    const dom = accessEditorDom();
    const changes = [];
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null, onChange: (value) => changes.push(value) });
    editor.load(catalog(trio));
    assert.match(dom.pool['copies-text'].textContent, /^Subagents 1 and 3 are copies of one model/);
    dom.toolbar.keepOne.emit('click');
    assert.deepEqual(editor.setting.items.map((row) => row.subagent_id), ['review-1', 'review-2']);
    assert.equal(dom.pool.copies.hidden, true, 'with the places split, no copy is left to offer');
    assert.deepEqual(changes.at(-1).items.map((row) => row.subagent_id), ['review-1', 'review-2']);
    editor.destroy();
    // The drafted select choice is the same split, through the real binder: it writes _uiComputer on the
    // draft row, never on editor.setting (a canonical copy).
    const plain = catalog([session('review-1'), session('review-2', { minted_from: 'factory_default' }),
        session('review-3', { minted_from: 'factory_default' })]);
    assert.deepEqual(reviewPoolCopies(plain, '', { agents: {} }), [{ keep: 0, copies: [1, 2] }]);
    assert.deepEqual(reviewPoolCopies(plain, '', { agents: { 'review-2': 'test-box' } }), [{ keep: 0, copies: [2] }]);
    const select = { listeners: {}, addEventListener(type, handler) { this.listeners[type] = handler; } };
    bindComputerField({ querySelector: () => select }, plain.items[1], () => {});
    select.listeners.change({ target: { value: 'test-box' } });
    assert.equal(plain.items[1]._uiComputer, 'test-box');
    assert.deepEqual(reviewPoolCopies(plain, '', { agents: {} }), [{ keep: 0, copies: [2] }], 'the drafted Engine splits the pool');
});

test('helper validation distinguishes explicit local from the inherited server, but folds equal effective assignments', () => {
    for (const [kind, target_id] of [[ROUTE_KIND_AGENT_SESSION, 'codex=gpt-6'], [ROUTE_KIND_API_MODEL, 'claudexor::codex=gpt-6']]) {
        const worker = (id, pin) => ({ subagent_id: id, recommended_use: 'Builds.', route: { kind, target_id, credential_profile_id: pin } });
        const judge = (items, agents) => validateAvailableSubagentsSetting(catalog(items), {
            uniqueEngines: true, computers: { agents, new_sessions: 'test-box' },
        });
        const sameSavedPin = [worker('follows', 'mac-a'), worker('chosen', 'mac-a')];
        assert.deepEqual(judge(sameSavedPin, { chosen: 'local' }), []);
        const differentSavedPins = [worker('follows', 'mac-a'), worker('chosen', 'mac-b')];
        assert.match(judge(differentSavedPins, { chosen: 'test-box' })[0], /runs the same engine/);
        assert.deepEqual(judge(differentSavedPins, { follows: 'local', chosen: 'local' }), []);
    }
});

test('review copies fold Auto on the same server, while bulk removal also compares ordinary helper placement', () => {
    const pinned = (id, pin, engine = '') => session(id, { route: { kind: ROUTE_KIND_AGENT_SESSION,
        target_id: 'claude=claude-opus-5-5', credential_profile_id: pin, ...(engine ? { engine } : {}) } });
    const remote = catalog([pinned('a', 'mac-a'), pinned('b', 'mac-b'), pinned('c', 'srv-pin', 'test-box')]);
    const computers = { agents: { a: 'test-box', b: 'test-box' }, new_sessions: 'test-box' };
    assert.deepEqual(reviewPoolCopies(remote, '', computers), [{ keep: 0, copies: [1] }]);

    const rows = [session('inherit'), session('home'), session('other-home')];
    const split = { agents: { home: 'local', 'other-home': 'local' }, new_sessions: 'test-box' };
    assert.deepEqual(reviewPoolCopies(catalog(rows), '', split), [{ keep: 0, copies: [1, 2] }]);
    assert.deepEqual(reviewPoolCopies(catalog(rows), '', split, { removable: true }), [{ keep: 1, copies: [2] }]);
    const pair = catalog(rows.slice(0, 2));
    const repeats = reviewPoolCopies(pair, '', split), removable = reviewPoolCopies(pair, '', split, { removable: true });
    assert.deepEqual(repeats, [{ keep: 0, copies: [1] }]);
    assert.deepEqual(removable, []);
    const html = renderListBelowHtml({ copies: reviewCopiesText(repeats, 2), keepOne: removable.length > 0 });
    assert.match(html, /copies of one model/);
    assert.match(html, /data-review-pool-keep-one hidden>/);
});

test('reopened setup Keep one compares the preview computers and accounts in both roles', () => {
    const pinned = (id, pin) => session(id, { route: { kind: ROUTE_KIND_AGENT_SESSION,
        target_id: 'claude=claude-opus-5-5', credential_profile_id: pin } });
    const preview = { available_subagents: catalog([pinned('inherit', 'mac-a'), pinned('home', 'mac-a'),
        pinned('duplicate', 'mac-a'), pinned('other-account', 'mac-b')]),
        computers: { agents: { home: 'local', duplicate: 'local', 'other-account': 'local' }, new_sessions: 'test-box' },
        source: 'configured_by_owner' };
    for (const receive of ['applyGeneratedPreview', 'applyOwnerPreview']) {
        const dom = accessEditorDom(), changes = [];
        const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null, onChange: (value) => changes.push(value) });
        assert.equal(editor[receive](preview).applied, true);
        dom.toolbar.keepOne.emit('click');
        assert.deepEqual(changes.at(-1).items.map((row) => row.subagent_id), ['inherit', 'home', 'other-account']);
        editor.destroy();
    }
});

// The setup step over the real editor, answered like the endpoint: where each id runs is what is saved for it, and a
// read of the saved roster alone carries the guard a draft must send back.
const editorOnly = (dom) => ({ getElementById: (id) => (id === 'onboarding-available-subagents' ? dom.doc.getElementById(id) : null) });
const old = (id) => session(id, { route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'claude=claude-opus-5-5' } });
const home = () => session('home', { route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex' } });

function reopenedSetup(items, world) {
    const dom = accessEditorDom(), requests = [];
    const step = createAgentsStep({ doc: editorOnly(dom), previewTransport: async (payload) => {
        requests.push(payload);
        const guard = payload.assignments_if_unchanged;
        if (guard && guard.read !== world.read) {
            throw Object.assign(new Error('moved'), { body: { code: 'settings_changed_elsewhere', saved: false } });
        }
        return { source: 'configured_by_owner', computers: { new_sessions: '', agents: world.agents },
            available_subagents: structuredClone(payload.OUROBOROS_SUBAGENTS || catalog(items)),
            ...(payload.OUROBOROS_SUBAGENTS ? {} : { assignments_if_unchanged: { read: world.read } }) };
    } });
    return { dom, step, requests, ids: () => step.availableSubagents.items.map((row) => row.subagent_id) };
}

test('editing the Source of an old row leaves its saved computer in the comparison: Keep one never takes it for a local copy', async () => {
    const afterSourceEdit = async (agents) => {
        const { dom, step, ids } = reopenedSetup([home(), old('old')], { agents, read: 'before' });
        assert.equal(await step.refreshSubagentsPreview(), true);
        dom.row(1).querySelector('[data-subagent-field="route"]').emit('change', 'session:codex');  // the local row's own model
        assert.equal(step.availableSubagents.items[1].route.target_id, 'codex');
        const offered = !dom.pool.copies.hidden;
        dom.toolbar.keepOne.emit('click');
        const kept = ids();
        step.detach();
        return { offered, kept };
    };
    assert.deepEqual(await afterSourceEdit({ old: 'test-box' }), { offered: false, kept: ['home', 'old'] });
    // Control: were the row really local, it would be a copy and Keep one would take it.
    assert.deepEqual(await afterSourceEdit({}), { offered: true, kept: ['home'] });
});

test('an edited old row and Keep one: its genuine copy still leaves, and nothing else does', async () => {
    const { dom, step, ids } = reopenedSetup([home(), old('old'), old('twin')], { agents: { old: 'test-box', twin: 'test-box' }, read: 'before' });
    assert.equal(await step.refreshSubagentsPreview(), true);
    assert.match(dom.pool['copies-text'].textContent, /^Subagents 2 and 3 are copies of one model/);
    dom.row(1).querySelector('[data-subagent-field="recommended_use"]').emit('input', 'Reviews after an edit.');
    dom.toolbar.keepOne.emit('click');
    assert.deepEqual(ids(), ['home', 'old']);
    assert.equal(step.availableSubagents.items[1].recommended_use, 'Reviews after an edit.');
    assert.deepEqual(step.assignmentGuard, { assignments_if_unchanged: { read: 'before' } });
    step.detach();
});

test('a draft stays on the read it came from: a moved read refuses it, and Reload shows the moved agent', async () => {
    const world = { agents: {}, read: 'before' };
    const { dom, step, requests, ids } = reopenedSetup([session('a'), session('b')], world);
    assert.equal(await step.refreshSubagentsPreview(), true);
    assert.equal(requests[0].assignments_if_unchanged, undefined, 'a read of the saved agents carries no guard');
    dom.toolbar.keepOne.emit('click');
    assert.deepEqual(ids(), ['a']);
    Object.assign(world, { agents: { b: 'test-box' }, read: 'after' });  // another window moves b
    assert.equal(await step.refreshSubagentsPreview({ force: true }), false);
    assert.equal(step.previewFailure.code, 'settings_changed_elsewhere');
    assert.deepEqual(requests.at(-1).assignments_if_unchanged, { read: 'before' }, 'the draft keeps the read it came from');
    assert.deepEqual(ids(), ['a'], 'the draft stays until Reload is pressed');
    assert.equal(await step.reloadSavedAgents(), true);
    assert.equal(requests.at(-1).OUROBOROS_SUBAGENTS, undefined);
    assert.deepEqual(step.assignmentGuard, { assignments_if_unchanged: { read: 'after' } });
    assert.deepEqual(ids(), ['a', 'b']);
    dom.toolbar.keepOne.emit('click');
    assert.deepEqual(ids(), ['a', 'b'], 'b runs on test-box now: it is no copy of a');
    step.detach();
});

test('a review seat is said as Keep one reads it: its own computer, its pin there or Auto, never the default for new sessions', () => {
    const worker = (id, pin, route = {}) => session(id, { route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-6', credential_profile_id: pin, ...route } });
    const computers = { agents: { saved: 'test-box', moved: 'test-box', chosen: 'local' }, new_sessions: 'other-box' };
    assert.deepEqual(reviewSeat(worker('saved', 'srv-pin', { engine: 'test-box' }), computers), { engine: 'test-box', pin: 'srv-pin' }, 'a pin saved beside its own engine rides there');
    assert.deepEqual(reviewSeat(worker('moved', 'mac-pin'), computers), { engine: 'test-box', pin: '' }, 'a pin of this computer asks Auto on another');
    assert.deepEqual(reviewSeat(worker('chosen', 'mac-pin'), computers), { engine: '', pin: 'mac-pin' }, 'an explicit local seat keeps its pin');
    assert.deepEqual(reviewSeat(worker('follows', 'mac-pin'), computers), { engine: '', pin: 'mac-pin' }, 'the default for new sessions never seats a reviewer');
    const model = (id, target, pin = '') => api(id, { route: { kind: ROUTE_KIND_API_MODEL, target_id: target, ...(pin ? { credential_profile_id: pin } : {}) } });
    assert.deepEqual(reviewSeat(model('sub', 'claudexor::codex=gpt-6', 'mac-pin'), { agents: { sub: 'test-box' } }), { engine: 'test-box', pin: '' }, 'a subscription model is seated by the same rule');
    assert.deepEqual(reviewSeat(model('named', 'claudexor@test-box::codex=gpt-6'), computers), { engine: 'test-box', pin: '' }, 'a PR-era target names its own computer');
    assert.equal(reviewSeat(model('key', 'openai/gpt-5.6-sol'), computers), null, 'a key has no computer and no subscription account');
    for (const target of ['claudexor::codex=gpt-6 (local)', 'claudexor@test-box::codex=gpt-6 (local)']) {
        assert.equal(reviewSeat(model('lane', target, 'mac-pin'), computers), null, `${target} is the local lane, whatever head it is written with: no computer, no subscription account`);
    }
    assert.deepEqual(reviewSeat(worker('chosen', 'mac-pin', { target_id: 'codex=gpt-6 (local)' }), computers), { engine: '', pin: 'mac-pin' }, 'the suffix marks an API target only: a session is always placed');
    assert.deepEqual(reviewSeat(worker('home', 'mac-pin'), undefined), { engine: '', pin: 'mac-pin' }, 'no computers read: this computer, as Keep one reads it');
    // The facts Keep one folds by are the ones said: two seats alike on one server are copies.
    const alike = catalog([worker('a', 'mac-a'), worker('b', 'mac-b')]), there = { agents: { a: 'test-box', b: 'test-box' } };
    assert.deepEqual(alike.items.map((row) => reviewSeat(row, there)), [{ engine: 'test-box', pin: '' }, { engine: 'test-box', pin: '' }]);
    assert.deepEqual(reviewPoolCopies(alike, '', there), [{ keep: 0, copies: [1] }]);
});

test('the setup editor says each seat as Start saves it: the pin saved beside an old computer leaves with it', async () => {
    const worker = (id, pin, route = {}) => session(id, { route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-6', credential_profile_id: pin, ...route } });
    const items = [worker('saved', 'srv-pin', { engine: 'test-box' }), worker('moved', 'mac-pin'), worker('home', 'mac-pin'),
        api('key', { route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai/gpt-5.6-sol' } })];
    const { step } = reopenedSetup(items, { agents: { saved: 'test-box', moved: 'test-box' }, read: 'before' });
    assert.equal(await step.refreshSubagentsPreview(), true);
    assert.equal(step.availableSubagents.items[0].route.engine, undefined, 'the roster Start sends names no computer');
    assert.deepEqual([...step.seats], [['saved', { engine: 'test-box', pin: '' }], ['moved', { engine: 'test-box', pin: '' }],
        ['home', { engine: '', pin: 'mac-pin' }], ['key', null]]);
    step.detach();
});

test('an old row placed on this computer: Start saves Auto for its old pin, even picked again, keeps a pin picked anew, and Reload takes the pin saved since', async () => {
    const legacy = session('legacy', { route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-6', credential_profile_id: 'srv-pin', engine: 'test-box' } });
    const { dom, step } = reopenedSetup([legacy], { agents: { legacy: 'local' }, read: 'before' });  // saved on test-box, placed here now
    const pick = (pin) => dom.row(0).querySelector('[data-subagent-field="account"]').emit('change', pin);
    assert.equal(await step.refreshSubagentsPreview(), true);
    assert.deepEqual(step.seats.get('legacy'), { engine: '', pin: '' }, 'untouched: the old pin left with test-box');
    pick('mac-pin');
    assert.deepEqual(step.seats.get('legacy'), { engine: '', pin: 'mac-pin' }, 'a pin picked anew stays');
    pick('srv-pin');
    assert.deepEqual(step.seats.get('legacy'), { engine: '', pin: '' }, 'the old pin picked again is the one Start drops');
    assert.equal(step.availableSubagents.items[0].route.credential_profile_id, 'srv-pin', 'the Summary reads a copy: the draft Start sends stays as picked');
    legacy.route.credential_profile_id = 'srv-pin-2';  // another window saved a different pin beside test-box
    assert.equal(await step.reloadSavedAgents(), true);
    assert.deepEqual(step.seats.get('legacy'), { engine: '', pin: '' }, 'Reload reads the pin saved now');
    pick('srv-pin');
    assert.deepEqual(step.seats.get('legacy'), { engine: '', pin: 'srv-pin' }, 'and the earlier one is a pin picked anew');
    step.detach();
});

test('a row that names its computer in its target loses its pin at Start, and that old pin stays dropped after its Source changes', async () => {
    const target = (id) => api(id, { route: { kind: ROUTE_KIND_API_MODEL, target_id: 'claudexor@test-box::codex=gpt-6', credential_profile_id: 'srv-pin' } });
    const { dom, step } = reopenedSetup([target('named'), target('moved')], { agents: { named: 'test-box', moved: 'local' }, read: 'before' });
    assert.equal(await step.refreshSubagentsPreview(), true);
    assert.deepEqual([...step.seats], [
        ['named', { engine: 'test-box', pin: '', target: 'claudexor::codex=gpt-6' }],
        ['moved', { engine: '', pin: '', target: 'claudexor::codex=gpt-6' }],
    ]);
    const emit = (name, type, value) => dom.row(1).querySelector(`[data-subagent-field="${name}"]`).emit(type, value);
    emit('route', 'change', 'subscription:codex');  // a plain subscription, placed on this computer
    emit('model', 'input', 'gpt-6');
    emit('account', 'change', 'srv-pin');
    assert.equal(step.availableSubagents.items[1].route.credential_profile_id, 'srv-pin', 'the draft Start sends holds the pin as picked');
    assert.deepEqual(step.seats.get('moved'), { engine: '', pin: '' }, 'it is still the pin saved with test-box: Start drops it');
    emit('account', 'change', 'mac-pin');
    assert.deepEqual(step.seats.get('moved'), { engine: '', pin: 'mac-pin' });
    step.detach();
});

test('diverse rows, one row, unmarked or switched-off look-alikes and another effort are no copies', () => {
    const diverse = catalog(['openai/gpt-6-sol', 'anthropic/claude-opus-5', 'google/gemini-3.8-pro'].map((target, index) =>
        api(`review-${index + 1}`, { route: { kind: ROUTE_KIND_API_MODEL, target_id: target } })));
    for (const setting of [diverse, catalog([api('review-1')]), catalog([api('review-1'), api('helper', { review_eligible: undefined })]),
        catalog([api('review-1'), api('review-2', { enabled: false })]), catalog([api('review-1'), api('review-2', { effort: 'low' })]),
        catalog([])]) {
        assert.deepEqual(reviewPoolCopies(setting), [], JSON.stringify(setting.items.map((row) => row.subagent_id)));
        assert.equal(reviewCopiesText(reviewPoolCopies(setting), setting.items.length), '');
    }
});

test('Keep one per model removes the copies from the draft only, and the offer follows the marks in place', () => {
    const dom = accessEditorDom();
    const changes = [];
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null, onChange: (value) => changes.push(value) });
    editor.load(catalog([api('helper', { review_eligible: undefined, effort: 'low' }), api('review-1', { minted_from: 'factory_default' }),
        api('review-2', { minted_from: 'factory_default' }), api('review-3', { minted_from: 'factory_default' })]));
    assert.equal(dom.pool.copies.hidden, false);
    assert.match(dom.pool['copies-text'].textContent, /^Subagents 2, 3 and 4 are copies of one model: a review that asks all of them pays for 3 runs/);
    assert.match(dom.html(), /<button type="button" class="btn btn-default" data-review-pool-keep-one>Keep one per model<\/button>/);
    assert.equal(editor.dirty, false, 'loading shows the offer and changes nothing');

    // An unmarked copy leaves the pool, so the line is patched in place: the cards are not rebuilt.
    const card = dom.row(3);
    card.querySelector('[data-subagent-field="review_eligible"]').toggle(false);
    assert.equal(dom.row(3), card);
    assert.match(dom.pool['copies-text'].textContent, /^Subagents 2 and 3 are copies of one model: a review that asks all of them pays for 2 runs/);
    card.querySelector('[data-subagent-field="review_eligible"]').toggle(true);

    dom.toolbar.keepOne.emit('click');
    assert.deepEqual(editor.setting.items.map((row) => [row.subagent_id, row.review_eligible === true]), [['helper', false], ['review-1', true]]);
    assert.equal(editor.dirty, true, 'an unsaved draft: the owner sees it and saves it');
    assert.deepEqual(changes.at(-1).items.map((row) => row.subagent_id), ['helper', 'review-1']);
    assert.deepEqual(editor.setting.items.map((row) => row.subagent_id), ['helper', 'review-1']);
    assert.deepEqual(editor.validate(), []);
    assert.equal(dom.pool.copies.hidden, true, 'nothing is a copy any more');

    editor.load(catalog([api('review-1'), api('review-2', { route: { kind: ROUTE_KIND_API_MODEL, target_id: 'anthropic::claude-opus-5' } })]));
    assert.equal(dom.pool.copies.hidden, true, 'diverse reviewers are no copies');
    editor.load('{broken');
    assert.equal(dom.pool.copies.hidden, true, 'an unread catalog states no pool fact');
    editor.destroy();
});
