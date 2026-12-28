// Setup makes agents and reviewers for every connected program or for none. A program that gives nothing to run is named
// with the ways on: Try again first, then going on without it, which is the owner's own press, stays in view and is taken
// back by one. The same rows say what Skip agent defaults did. Nothing here saves; only Start does.

import assert from 'node:assert/strict';
import test from 'node:test';

import { createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import { ALLOW_EMPTY_REVIEW_POOL } from '../modules/subagents_settings.js';
import {
    accessRowState,
    agentsStepHtml,
    createAgentsStep,
    leftOutWords,
    programFailureWords,
    programRowsHtml,
    subscriptionDeclaration,
} from '../modules/onboarding_agents_step.js';
import { overlaid } from './helpers/overlay_page.js';
import { accessEditorDom, sessionRow } from './helpers/subagents_editor.js';

const flush = async () => { for (let i = 0; i < 60; i += 1) await Promise.resolve(); };
const LABELS = { claude: 'Claude Code', codex: 'Codex', cursor: 'Cursor', agy: 'Antigravity' };
const labels = (harnesses) => harnesses.map((harness) => LABELS[harness]).join(', ');
const program = (harness, reason = 'empty') => ({ harness, reason, detail: `The engine listed no models for ${harness}.` });
const signedIn = (harnesses) => ({
    daemon: { state: 'running' }, reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' }, quota: [],
    harnesses: Object.keys(LABELS).map((id) => ({ id, enabled: true })),
    profiles: { accountPools: harnesses.map((harness_id) => ({ harness_id, next_up: { kind: 'none' } })), profiles: harnesses.map((harness) => ({
        profile: { harness_id: harness, profile_id: `${harness}-default`, enabled: true, credential_kind: 'config_dir_login' },
        status: { verification: 'passed', verification_source: 'vendor' } })) },
});

/** The typed 503 of both posts, as the client throws it: `programs` that failed, or a fault of the engine (none). */
const refused = (programs, facts = {}) => Object.assign(new Error('Agent defaults were not made.'), { body: {
    error: 'Agent defaults were not made.', code: programs ? 'models_unavailable' : 'daemon_unavailable', can_skip: true, saved: false,
    detail: programs ? programs.map((row) => row.detail).join(' ') : 'The engine did not answer.',
    ...(programs ? { programs, can_exclude: true } : {}), ...facts } });
const agent = (harness, facts = { review_eligible: true }) => ({ ...sessionRow({ subagent_id: `${harness}_agent`,
    route: { kind: 'agent_session', target_id: `${harness}=${harness}-model` } }), ...facts });
const factory = { subagent_id: 'review-1', recommended_use: 'Independent review.', review_eligible: true, minted_from: 'factory_default',
    route: { kind: 'api_model', target_id: 'google/gemini-4-hydrogen' } };
const list = (...items) => ({ source: 'onboarding_default', diagnostics: [], available_subagents: { enabled: true, items } });
const ids = (payload) => payload.OUROBOROS_SUBAGENTS?.items.map((row) => row.subagent_id + (row.review_eligible ? '*' : ''));

/** The step over a page that has its hosts and these rows, by the ids their markup gives. `answers.next` is what the
 *  preview answers from now on: a list, a refusal, or a function of the request. */
async function setupOf(t, harnesses, first, options = {}) {
    const nodes = new Map(), asked = [], answers = { next: first };
    const doc = { hidden: false, activeElement: null, defaultView: { addEventListener() {}, removeEventListener() {} },
        getElementById: (id) => nodes.get(id) || null, addEventListener() {}, removeEventListener() {} };
    for (const [, id] of (agentsStepHtml() + programRowsHtml()).matchAll(/ id="([^"]+)"/g)) {
        nodes.set(id, { id, innerHTML: '', textContent: '', hidden: false, disabled: false, dataset: {}, shown: 0,
            contains: () => false, querySelector: () => null, querySelectorAll: () => [],
            addEventListener(type, fn) { this[`on${type}`] = fn; },
            focus() { doc.activeElement = this; }, scrollIntoView() { this.shown += 1; } });
    }
    const editor = accessEditorDom();
    nodes.set('onboarding-available-subagents', editor.doc.getElementById());
    const store = createClaudexorStatusStore({ pollMs: 5000, doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        fetchImpl: async () => ({ ok: true, status: 200, json: async () => signedIn(harnesses) }) });
    const step = createAgentsStep({ doc, store, ...options,
        previewTransport: async (payload) => {
            asked.push(JSON.parse(JSON.stringify(payload)));
            const answer = await (typeof answers.next === 'function' ? answers.next(payload) : answers.next);
            if (answer instanceof Error) throw answer;
            return answer;
        },
        onRetry: () => step.refreshSubagentsPreview({ force: true }) });
    t.after(() => { step.detach(); store.dispose(); });
    step.mount();
    step.bindPrograms();
    await flush();
    const press = async (id) => { const node = nodes.get(id); node.focus(); node.onclick(); await flush(); };
    const edit = (value) => editor.row(0).querySelector('[data-subagent-field="recommended_use"]').emit('input', value);
    /** What the two rows say, in reading order: the words, then each press that stands (`…`: it waits). */
    const rows = () => [['onboarding-programs-row', 'onboarding-programs-note', 'onboarding-programs-retry', 'onboarding-programs-skip'],
        ['onboarding-left-out-row', 'onboarding-left-out-note', 'onboarding-left-out-undo']]
        .filter(([row]) => !nodes.get(row).hidden)
        .flatMap(([, note, ...presses]) => [nodes.get(note).textContent, ...presses.map((id) => nodes.get(id))
            .filter((node) => !node.hidden).map((node) => node.textContent + (node.disabled ? '…' : ''))]);
    return { step, nodes, doc, editor, asked, answers, press, edit, rows };
}

const WITHOUT_CURSOR = /no agents for Cursor.*stay signed in.*Settings › Agents/;
const unmarked = (names) => new RegExp(`Reviewer mark.*removed.*${names}`);

test('overlapping previews join one read and navigation follows the newer draft even if the earlier one fails last', async (t) => {
    let main = 'first';
    const { step, answers, rows } = await setupOf(t, ['codex', 'cursor'], list(agent('cursor')), {
        previewPayload: () => ({ OUROBOROS_MODEL: main }),
    });
    const replies = [];
    answers.next = () => new Promise((done) => replies.push(done));
    const first = step.refreshSubagentsPreview({ force: true });
    const second = step.refreshSubagentsPreview({ force: true });
    assert.equal(replies.length, 1, 'two presses on the same draft');
    main = 'second';
    const current = step.refreshSubagentsPreview();
    replies[1](list(agent('codex')));
    assert.equal(await current, true);
    replies[0](refused([program('cursor')]));
    assert.deepEqual(await Promise.all([first, second]), [true, true]);
    assert.deepEqual(rows(), []);
    assert.equal(step.availableSubagents.items[0].subagent_id, 'codex_agent');
});

test('every program that failed is named by its cause, and one press goes on without them all', async (t) => {
    const all = refused([program('claude', 'incompatible'), program('cursor'), program('agy')]);
    const { asked, answers, press, rows } = await setupOf(t, ['claude', 'codex', 'cursor', 'agy'], all);
    const [words, ...actions] = rows();
    assert.match(words, /Cursor, Antigravity.*no models.*missing from Claude Code.*not set up/);
    assert.deepEqual(actions, ['Try again', 'Continue without Claude Code, Cursor, Antigravity']);
    answers.next = list(agent('codex'));
    await press('onboarding-programs-skip');
    assert.deepEqual(asked.at(-1).skipSubscriptionPresetsFor, ['claude', 'cursor', 'agy']);

    // Another program fails later: only that one is asked about, and the earlier choice stands with it.
    const { asked: later, answers: next, press: tap, rows: said } = await setupOf(t, ['codex', 'cursor', 'agy'], refused([program('cursor')]));
    next.next = refused([program('agy', 'unreadable')]);
    await tap('onboarding-programs-skip');
    assert.match(said()[0], /Could not read.*Antigravity/);
    assert.doesNotMatch(said()[0], /Cursor/);
    assert.match(said().at(-2), WITHOUT_CURSOR);
    assert.equal(said().at(-1), 'Include Cursor');
    next.next = list(agent('codex'));
    await tap('onboarding-programs-skip');
    assert.deepEqual(later.at(-1).skipSubscriptionPresetsFor, ['cursor', 'agy']);
});

test('a refusal the others cannot make up for offers Try again and no exclusion; one of the engine names no program', async (t) => {
    const alone = await setupOf(t, ['cursor'], refused([program('cursor')], { can_exclude: false }));
    assert.deepEqual(alone.rows().slice(1), ['Try again']);
    assert.match(alone.rows()[0], /skip agent defaults under Review\.$/);
    const unable = await setupOf(t, ['cursor'], refused([program('cursor')], { can_exclude: false }), { setup: () => ({ byHand: false, busy: false }) });
    assert.doesNotMatch(unable.rows()[0], /under Review/, 'without an access of its own setup does not reach Review');

    const engine = await setupOf(t, ['codex', 'cursor'], refused(null));
    assert.deepEqual(engine.rows(), []);
    assert.deepEqual([engine.step.failedPrograms, engine.step.previewError], [[], 'The engine did not answer.']);
    assert.deepEqual(engine.step.previewSaid, { raw: 'The engine did not answer.' });
    // A program named a moment ago is not blamed for an engine that then does not answer.
    engine.answers.next = refused([program('cursor')]);
    await engine.step.refreshSubagentsPreview({ force: true });
    assert.equal(engine.rows().length, 3);
    engine.answers.next = refused(null);
    await engine.step.refreshSubagentsPreview({ force: true });
    assert.deepEqual(engine.rows(), []);
});

test('an edited list goes with the change, takes the answer in view and has its reviewers back on undo', async (t) => {
    const own = { ...factory, subagent_id: 'own_key' };
    const helper = agent('cursor', {});
    const { step, asked, answers, press, edit, rows } = await setupOf(t, ['codex', 'cursor'], list(agent('cursor'), own));
    edit('My words.');
    answers.next = refused([program('cursor')]);
    await step.refreshSubagentsPreview({ force: true });
    assert.deepEqual(ids(asked.at(-1)), ['cursor_agent*', 'own_key*'], 'the list the owner made is checked as it stands');
    assert.equal(step.availableSubagents.items[0].recommended_use, 'My words.', 'a refusal leaves the draft alone');

    answers.next = list({ ...helper, recommended_use: 'My words.' }, own);
    await press('onboarding-programs-skip');
    assert.deepEqual(ids(asked.at(-1)), ['cursor_agent*', 'own_key*']);
    assert.deepEqual(ids({ OUROBOROS_SUBAGENTS: step.availableSubagents }), ['cursor_agent', 'own_key*'], 'the agent stays and no longer reviews');
    assert.match(rows()[0], WITHOUT_CURSOR);
    assert.match(rows()[0], unmarked('Cursor'));
    assert.doesNotMatch(rows()[0], /model access/);
    assert.deepEqual(rows().slice(1), ['Include Cursor']);
    assert.equal(step.generatedPreviewReady, true);

    answers.next = (payload) => ({ ...list(), available_subagents: payload.OUROBOROS_SUBAGENTS });
    await press('onboarding-left-out-undo');
    assert.deepEqual(ids(asked.at(-1)), ['cursor_agent*', 'own_key*'], 'undo asks for the list as it was');
    assert.deepEqual(ids({ OUROBOROS_SUBAGENTS: step.availableSubagents }), ['cursor_agent*', 'own_key*']);
    assert.equal(step.availableSubagents.items[0].recommended_use, 'My words.');

    // Edited after the change, the list is the owner's as it stands: undo brings back no mark over it. The words tell
    // what the change did, so they do not move while the owner types beneath them.
    answers.next = list({ ...helper, recommended_use: 'My words.' }, own);
    await step.setSkipPresets(true);
    const said = rows();
    assert.match(said[0], unmarked('Cursor'));
    assert.doesNotMatch(said[0], /model access/);
    edit('Later words.');
    step.paint();
    assert.deepEqual(rows(), said);
    answers.next = (payload) => ({ ...list(), available_subagents: payload.OUROBOROS_SUBAGENTS });
    await press('onboarding-left-out-undo');
    assert.deepEqual(ids(asked.at(-1)), ['cursor_agent', 'own_key*']);
    assert.equal(step.availableSubagents.items[0].recommended_use, 'Later words.');
});

test('Skip keeps the edited subagent and explains why it lost its Reviewer mark', async (t) => {
    const missing = { ...factory, subagent_id: 'gone', route: { kind: 'api_model', target_id: 'anthropic@away::model' } };
    const { step, answers, edit, rows } = await setupOf(t, ['cursor'], list(missing));
    edit('Keep my text');
    answers.next = list({ ...missing, review_eligible: false, recommended_use: 'Keep my text' }, factory);
    assert.equal(await step.setSkipPresets(true), true);
    assert.deepEqual(listed(step), ['gone', 'review-1*']);
    assert.equal(step.availableSubagents.items[0].recommended_use, 'Keep my text');
    assert.match(rows()[0], unmarked('enabled .*model access'));
});

// The reviewers setup chose on Skip suit the access of that moment: here the three of OpenRouter, or a direct Main's own.
const reviewer = (id) => ({ ...factory, subagent_id: id });
const reviewersFor = (payload) => (payload.OPENROUTER_API_KEY ? ['panel-1', 'panel-2', 'panel-3'] : ['direct-main']).map(reviewer);
const recovery = (payload) => list(...payload.OUROBOROS_SUBAGENTS.items.map(({ review_eligible: _mark, ...row }) => row), ...reviewersFor(payload));
const listed = (step) => ids({ OUROBOROS_SUBAGENTS: step.availableSubagents });
const ON_A_KEY = ['codex_agent', 'panel-1*', 'panel-2*', 'panel-3*'], ON_ITS_OWN = ['codex_agent', 'direct-main*'];

/** An edited helper, then Skip agent defaults with an OpenRouter key: `move()` puts Main on a direct provider instead. */
async function recoveredList(t) {
    const draft = { OPENROUTER_API_KEY: 'sk-or-fixture', OUROBOROS_MODEL: 'openai/gpt-test' };
    const page = await setupOf(t, ['codex'], list(agent('codex')), { previewPayload: () => ({ ...draft }) });
    page.edit('My words.');
    page.answers.next = recovery;
    assert.equal(await page.step.setSkipPresets(true), true);
    assert.deepEqual([listed(page.step), page.step.generatedPreviewReady], [ON_A_KEY, true]);
    const move = () => { Object.assign(draft, { OPENROUTER_API_KEY: '', OUROBOROS_MODEL: 'openai::gpt-test' }); page.step.invalidateGeneratedPreview(); };
    return { ...page, move };
}

test('reviewers that setup chose for an edited list are chosen anew for a later draft, and Start waits for that answer', async (t) => {
    const { step, asked, answers, rows, move } = await recoveredList(t);
    move();
    assert.equal(step.generatedPreviewReady, false, 'the reviewers shown need the key that is gone');
    answers.next = refused(null);
    assert.equal(await step.refreshSubagentsPreview({ force: true }), false);
    assert.deepEqual([step.generatedPreviewReady, listed(step)], [false, ON_A_KEY], 'a failed answer settles nothing');

    let settle;
    answers.next = (payload) => new Promise((done) => { settle = () => done(recovery(payload)); });
    const asking = step.refreshSubagentsPreview({ force: true });
    assert.deepEqual([ids(asked.at(-1)), asked.at(-1).OUROBOROS_MODEL], [['codex_agent*'], 'openai::gpt-test'], 'asked from the list the owner wrote');
    assert.equal(step.generatedPreviewReady, false);
    settle();
    assert.equal(await asking, true);
    assert.deepEqual([step.generatedPreviewReady, listed(step), step.availableSubagents.items[0].recommended_use], [true, ON_ITS_OWN, 'My words.']);
    assert.match(rows()[0], unmarked('Codex'), 'the way back and its words stand');
});

test('a list edited after that is the owner\'s own: no later answer changes it, not one already on its way either', async (t) => {
    for (const inFlight of [false, true]) {
        const { step, asked, answers, edit, move } = await recoveredList(t);
        let settle = () => {};
        if (inFlight) answers.next = (payload) => new Promise((done) => { settle = () => done(recovery(payload)); });
        else edit('Later words.');
        move();
        const asking = step.refreshSubagentsPreview({ force: true });
        if (inFlight) edit('Later words.');
        settle();
        await asking;
        assert.deepEqual([listed(step), step.availableSubagents.items[0].recommended_use], [ON_A_KEY, 'Later words.']);
        answers.next = recovery;
        await step.refreshSubagentsPreview({ force: true });
        assert.deepEqual([ids(asked.at(-1)), listed(step), step.generatedPreviewReady], [ON_A_KEY, ON_A_KEY, true], 'checked and saved as it stands');
    }
});

test('undo ends that: the list is as the owner wrote it, and a later draft leaves it so', async (t) => {
    const { step, asked, answers, press, move } = await recoveredList(t);
    answers.next = (payload) => ({ ...list(), available_subagents: payload.OUROBOROS_SUBAGENTS });
    await press('onboarding-left-out-undo');
    assert.deepEqual(listed(step), ['codex_agent*']);
    move();
    answers.next = list(reviewer('late'));
    assert.equal(await step.refreshSubagentsPreview({ force: true }), true);
    assert.deepEqual([ids(asked.at(-1)), listed(step)], [['codex_agent*'], ['codex_agent*']]);
});

test('Start marks a list as generated only while it is setup\'s own, untouched, with subscription agents in it', async (t) => {
    const marked = { generatedSubagents: true };
    const { step, answers, press, edit } = await setupOf(t, ['codex', 'cursor'], refused([program('cursor')]));
    assert.deepEqual(step.generatedRoster, {}, 'nothing is shown yet');
    answers.next = list(agent('codex'), factory);
    await press('onboarding-programs-skip');
    assert.deepEqual(step.generatedRoster, marked, 'made without Cursor, it is still setup\'s own');
    edit('Mine.');
    assert.deepEqual(step.generatedRoster, {});

    const saved = { ...list(agent('codex')), source: 'configured_by_owner' };
    for (const [why, answer] of [['a saved list', saved], ['no subscription agent', list(factory)]]) {
        assert.deepEqual((await setupOf(t, ['codex'], answer)).step.generatedRoster, {}, why);
    }
    const emptied = await setupOf(t, ['codex'], list(agent('codex', {})));
    assert.deepEqual(emptied.step.generatedRoster, marked);
    emptied.editor.toolbar.allowEmpty.toggle(true);
    assert.deepEqual(emptied.step.generatedRoster, {}, 'going without reviewers is the owner\'s word');
    const skipped = await setupOf(t, ['codex'], list(agent('codex')));
    skipped.answers.next = list(factory);
    await skipped.step.setSkipPresets(true);
    assert.deepEqual(skipped.step.generatedRoster, {});
});

test('a model that Start no longer finds is said as it is, and Try again proposes the agents anew', async (t) => {
    const { step, asked, answers, press, rows } = await setupOf(t, ['codex', 'cursor'], list(agent('codex'), agent('cursor')));
    const gone = { saved: false, canSkip: true, canExclude: true, programs: [program('cursor', 'incompatible')], detail: 'cursor-model is not listed.' };
    assert.equal(step.noteStartRefusal(gone), true);
    assert.match(rows()[0], /missing from Cursor/);
    assert.deepEqual(rows().slice(1), ['Try again', 'Continue without Cursor']);
    const newer = { ...agent('cursor'), route: { kind: 'agent_session', target_id: 'cursor=newer-model' } };
    answers.next = list(agent('codex'), newer);
    await press('onboarding-programs-retry');
    assert.equal('OUROBOROS_SUBAGENTS' in asked.at(-1), false, 'the untouched list is not sent back');
    assert.deepEqual([rows(), step.availableSubagents.items[1].route.target_id, step.generatedPreviewReady], [[], 'cursor=newer-model', true]);
});

test('a later Start that saved, or may have, ends the ways on of an earlier refusal; one that wrote nothing leaves them', async (t) => {
    const named = { saved: false, canSkip: true, canExclude: true, programs: [program('cursor')], detail: '' };
    for (const [why, later, kept] of [['no answer', { saved: null }, false], ['saved, then a step failed', { saved: true, stage: 'supervisor start' }, false],
        ['refused for something else', { saved: false }, true], ['cancelled before it was sent', { declined: true }, true]]) {
        const { step, answers, edit, rows } = await setupOf(t, ['codex', 'cursor'], list(agent('codex'), agent('cursor')));
        step.noteStartRefusal(named);
        assert.equal(rows().length, 3);
        assert.equal(step.noteStartRefusal(later), false);
        assert.deepEqual([rows().length, step.failedPrograms.length, step.startRefused, step.generatedPreviewReady], [kept ? 3 : 0, kept ? 1 : 0, false, true], why);
        // An edited list goes to Start past a preview that refused it: that refusal ends with the same answer.
        edit('Mine.');
        answers.next = refused([program('cursor')]);
        await step.refreshSubagentsPreview({ force: true });
        step.noteStartRefusal(later);
        assert.deepEqual([rows().length, Boolean(step.previewError)], [kept ? 3 : 0, kept], why);
    }
});

/** Setup's own access as the wizard reports it, and what an edit that moves it asks and leaves on offer. */
async function ownAccess(t, harnesses, first) {
    const own = { byHand: true, busy: false, access: null }, page = await setupOf(t, harnesses, first, { setup: () => own });
    const moved = async (access, { byHand = access !== false } = {}) => {
        Object.assign(own, { access, byHand });
        page.step.paintPrograms();
        const since = page.asked.length, atOnce = page.rows()[2] || '';
        page.step.accessMoved();
        page.step.accessMoved();
        await flush();
        return [atOnce, page.asked.length - since, page.rows()[2] || ''];
    };
    return { ...page, moved };
}
const ON = 'Continue without Cursor';

test('a finished edit asks anew only when it gave setup an access of its own, or took it, while programs are named', async (t) => {
    const { answers, rows, moved } = await ownAccess(t, ['cursor'], refused([program('cursor')], { can_exclude: false }));
    assert.deepEqual([await moved(null), await moved(false)], [['', 0, ''], ['', 0, '']], 'nothing yet, and a refused key');
    answers.next = refused([program('cursor')]);
    assert.deepEqual(await moved(true, { byHand: false }), ['', 0, ''], 'the form has something else to correct first');
    assert.deepEqual(await moved(true), ['', 1, ON]);
    assert.deepEqual(await moved(true, { byHand: false }), [ON, 0, ON], 'nor does an unrelated gap in the form take it back');
    assert.deepEqual(await moved(true), [ON, 0, ON], 'judged for this access already');
    answers.next = refused([program('cursor')], { can_exclude: false });
    assert.deepEqual(await moved(null), ['', 1, '']);
    answers.next = list(agent('cursor'));
    assert.deepEqual(await moved(true), ['', 1, '']);
    assert.deepEqual([await moved(null), rows()], [['', 0, ''], []], 'nothing is named any more');
});

test('going on without a program is offered only while what it was judged by carries setup: a key the provider refused does not', async (t) => {
    // The server counts a key as the form spells it, so its word alone keeps the offer with a refused one.
    const alone = await ownAccess(t, ['cursor'], refused([program('cursor')]));
    assert.deepEqual(await alone.moved(null), [ON, 0, ON], 'judged without a key: a Main on a subscription carries it');
    assert.deepEqual(await alone.moved(true), [ON, 1, ON]);
    assert.deepEqual(await alone.moved(false), ['', 0, ''], 'refused');
    await alone.press('onboarding-programs-retry');
    assert.deepEqual(alone.rows().slice(1), ['Try again'], 'and asked with that key again');
    assert.deepEqual(await alone.moved(true), ['', 1, ON]);
    assert.deepEqual(await alone.moved(null, { byHand: false }), ['', 0, ''], 'cleared, with nothing else to go on with');
    assert.deepEqual(await alone.moved(true), [ON, 0, ON]);
    // Another program included makes a set by itself, whatever becomes of a key.
    const beside = await ownAccess(t, ['codex', 'cursor'], refused([program('cursor')]));
    for (const access of [true, false, null]) assert.equal((await beside.moved(access)).filter((said) => said === ON).length, 2, String(access));
});

test('a list edited while the change is out is asked for as edited, and the older answer is dropped', async (t) => {
    const { step, asked, answers, edit } = await setupOf(t, ['codex', 'cursor'], list(agent('codex'), agent('cursor')));
    const waiting = [];
    answers.next = () => new Promise((settle) => waiting.push(settle));
    const change = step.setSkipPresets(true);
    await flush();
    assert.equal('OUROBOROS_SUBAGENTS' in asked.at(-1), false, 'untouched: made anew');
    edit('Typed meanwhile.');
    waiting[0](list(factory));
    await flush();
    assert.deepEqual([waiting.length, ids(asked.at(-1))], [2, ['codex_agent*', 'cursor_agent*']]);
    assert.equal(step.availableSubagents.items[0].recommended_use, 'Typed meanwhile.', 'the answer made for the untouched list is dropped');
    assert.equal(step.generatedPreviewReady, false, 'Start waits for the list the change asked for');
    waiting[1](list({ ...agent('codex', {}), recommended_use: 'Typed meanwhile.' }, agent('cursor', {}), factory));
    assert.equal(await change, true);
    assert.deepEqual(ids({ OUROBOROS_SUBAGENTS: step.availableSubagents }), ['codex_agent', 'cursor_agent', 'review-1*']);
    assert.equal(step.generatedPreviewReady, true);
});

test('a change whose answer failed is not forgotten: Start waits until the list shows it', async (t) => {
    const { step, asked, answers, press, edit } = await setupOf(t, ['codex', 'cursor'], list(agent('codex'), agent('cursor')));
    edit('My words.');
    answers.next = refused([program('cursor')]);
    await step.refreshSubagentsPreview({ force: true });
    assert.equal(step.generatedPreviewReady, true, 'an edited list goes to Start, which checks it again');
    answers.next = refused(null);
    await press('onboarding-programs-skip');
    assert.equal(step.generatedPreviewReady, false, 'the list still shows a reviewer that was given up');
    answers.next = list({ ...agent('codex'), recommended_use: 'My words.' }, agent('cursor', {}));
    assert.equal(await step.refreshSubagentsPreview({ force: true }), true);
    assert.deepEqual(asked.at(-1).skipSubscriptionPresetsFor, ['cursor']);
    assert.deepEqual([step.generatedPreviewReady, ids({ OUROBOROS_SUBAGENTS: step.availableSubagents })], [true, ['codex_agent*', 'cursor_agent']]);
});

test('Skip agent defaults gives an edited list back its reviewers on undo and brings its words into view', async (t) => {
    const { step, nodes, doc, asked, answers, press, edit, rows } = await setupOf(t, ['codex', 'cursor'], list(agent('codex'), agent('cursor')));
    edit('My words.');
    answers.next = list({ ...agent('codex', {}), recommended_use: 'My words.' }, agent('cursor', {}), factory);
    assert.equal(await step.setSkipPresets(true), true);
    assert.match(rows()[0], /defaults are skipped.*stay signed in/);
    assert.match(rows()[0], unmarked('Codex, Cursor'));
    assert.deepEqual(rows().slice(1), ['Use agent defaults']);
    assert.deepEqual([doc.activeElement?.id, nodes.get('onboarding-left-out-note').shown], ['onboarding-left-out-note', 1], 'the press was in the footer');
    answers.next = (payload) => ({ ...list(), available_subagents: payload.OUROBOROS_SUBAGENTS });
    await press('onboarding-left-out-undo');
    assert.deepEqual([asked.at(-1).skipSubscriptionPresets, ids(asked.at(-1))], [false, ['codex_agent*', 'cursor_agent*']]);
    assert.deepEqual(rows(), []);
});

test('an emptied list and its confirmation go with a change and come back as they were', async (t) => {
    const { step, editor, asked, answers } = await setupOf(t, ['codex'], list(agent('codex', {})));
    editor.toolbar.allowEmpty.toggle(true);
    editor.row(0).querySelector('[data-subagent-field="recommended_use"]').emit('input', 'Mine.');
    assert.equal(step.allowEmptyReviewPool, true);
    answers.next = (payload) => ({ ...list(), available_subagents: payload.OUROBOROS_SUBAGENTS });
    assert.equal(await step.setSkipPresets(true), true);
    assert.equal(asked.at(-1)[ALLOW_EMPTY_REVIEW_POOL], true);
    assert.deepEqual([step.allowEmptyReviewPool, step.validateSubagents()], [true, []], 'the same list keeps the owner\'s tick');
});

test('the presses wait for an answer and for a save, and a focused press that is gone hands the focus to the words', async (t) => {
    const hold = { byHand: true, busy: false };
    const { step, nodes, doc, answers, press, rows } = await setupOf(t, ['codex', 'cursor'], refused([program('cursor')]), { setup: () => hold });
    let settle;
    answers.next = () => new Promise((done) => { settle = done; });
    await press('onboarding-programs-skip');
    const [note] = rows();
    assert.match(note, WITHOUT_CURSOR);
    assert.doesNotMatch(note, /Reviewer/);
    assert.deepEqual(rows(), [note, 'Include Cursor…'], 'chosen at once, and pressed twice by nobody');
    assert.equal(doc.activeElement.id, 'onboarding-left-out-note');
    settle(list(agent('codex')));
    await flush();
    assert.deepEqual(rows(), [note, 'Include Cursor']);
    hold.busy = true;
    step.paint();
    assert.deepEqual(rows(), [note, 'Include Cursor…'], 'Start is saving');
    hold.busy = false;
    // A repaint for another reason leaves a press the owner is about to use alone.
    nodes.get('onboarding-left-out-undo').focus();
    step.paint();
    assert.equal(doc.activeElement.id, 'onboarding-left-out-undo');
});

test('an explicit omission survives a page poll that does not see a program the server saw', () => {
    const declare = (connected, leftOut = ['cursor']) => subscriptionDeclaration({ connected, leftOut });
    assert.deepEqual(declare(['codex']), { subscriptionsConnected: true, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['cursor'] });
    assert.deepEqual(declare(['codex', 'cursor']), { subscriptionsConnected: true, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['cursor'] });
    assert.deepEqual(declare(['cursor']), { subscriptionsConnected: false, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['cursor'] },
        'nothing is asked of the engine when every program is left out');
});

test('the models row beneath does not repeat a refusal that names programs, and keeps its own retry for an unread list', () => {
    const facts = { connected: ['codex', 'cursor'], sources: [{ id: 'codex', credentialHarness: 'codex' }], previewError: 'No models.', named: true };
    const read = accessRowState(facts);
    assert.deepEqual([read.note, read.retryHidden], ['', true]);
    const unread = accessRowState({ ...facts, read: 'partial' });
    assert.deepEqual([unread.note, unread.retryHidden], ['The model list is incomplete. Your choices are kept.', false]);
    assert.match(accessRowState({ ...facts, named: false }).note, /^Automatic assignments could not be prepared: No models\./, 'any other refusal is said there');
    // Agents left out return by their own row: no second press stands beneath it, unless something is there to read again.
    const chosen = { ...facts, previewError: '', named: false };
    const retry = (more) => !accessRowState({ ...chosen, ...more }).retryHidden;
    assert.deepEqual([retry({ omitted: true }), retry({ omitted: true, configured: true }), retry({ omitted: true, read: 'partial' }), retry({ omitted: true, previewError: 'Down.' })],
        [false, false, true, true]);
    assert.equal(retry({}), true, 'with everything included the lists can still be read again');
});

test('the page\'s sentences are translated around the programs\' names, which nobody is asked to translate', () => {
    const { page, asked } = overlaid(() => [programFailureWords([program('cursor'), program('agy', 'unreadable'), program('cursor', 'incompatible')], labels, { alone: true }),
        leftOutWords(['cursor'], labels, { unmarked: ['cursor'] }), leftOutWords([], labels, { skipPresets: true, missingAccess: true })]
        .map((said) => `<p>${said}</p>`).join(''));
    assert.deepEqual(asked.filter((key) => /Cursor|Antigravity/.test(key)), []);
    // Three causes, a program left out and one whose agents lost their mark: each is one sentence around the names. The
    // five sentences that name nobody are asked for too, and none is asked for joined to its neighbour.
    const around = asked.filter((key) => key.includes('{names}'));
    assert.deepEqual([around.length, asked.length - around.length], [5, 5]);
    assert.deepEqual(asked.filter((key) => /[.] \S/.test(key)), []);
    assert.match(page.textContent, /Cursor listed no models.*Antigravity/);
});
