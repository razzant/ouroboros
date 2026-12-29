// A program that lists no usable model, from the sign-in to Start: Review asks about it over its rows, Try again first; going
// on without it, or without all that are signed in where the host allows no less, is one press by their names, stands until
// Start and is taken back by one. The real sign-in step, helpers' controller, core and Review over a host that answers as the
// endpoints do; tests/test_setup_linked_page.py runs the same page against the endpoints themselves.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createSummaryStep } from '../modules/onboarding_summary.js';
import { overlaid } from './helpers/overlay_page.js';
import { LIST, PLAN, account, host, model, open } from './helpers/setup_host.js';
import { BOOTSTRAP, SUBSCRIPTION, settle } from './helpers/setup_page.js';

const PREVIEW = '/api/onboarding/subagents/preview', START = '/api/onboarding/complete';
const FIELDS = ['subscriptionsConnected', 'skipSubscriptionPresets', 'skipSubscriptionPresetsFor'];
const declared = (body) => Object.fromEntries(FIELDS.filter((key) => key in body).map((key) => [key, body[key]]));
const helper = (harness, version) => ({ subagent_id: harness, recommended_use: 'General tasks.', route: { kind: 'agent_session', target_id: `${harness}=${harness}-${version}` },
    ...(harness !== 'agy' && { review_eligible: true }) });
const onMain = (main) => ({ subagent_id: 'review-1', recommended_use: 'Independent review.', review_eligible: true, minted_from: 'factory_default', effort: 'high',
    route: { kind: 'api_model', target_id: main } });
const named = (programs, more = {}) => ({ status: 503, body: { error: 'I could not set up my helpers, and nothing was saved.', code: 'models_unavailable', can_skip: true, saved: false,
    can_exclude: true, detail: programs.map((row) => row.detail).join(' '), programs, ...more } });
const program = (harness, reason = 'empty') => ({ harness, reason, detail: `The engine listed no models for ${harness}.` });

const down = (more = {}) => ({ status: 503, body: { error: 'I could not set up my helpers, and nothing was saved.', code: 'daemon_unavailable', detail: 'The agent engine is not running.', can_skip: true, saved: false, ...more } });
const noMain = { status: 503, body: { error: 'Choose a Main model with access. Nothing was saved.', code: 'main_without_access', detail: 'Main thinks with codex, and nobody is signed in to it any more.', can_skip: true, saved: false } };

/** The host whose engine lists no fitting model for the programs of `trouble` (`{ harness: reason }`); every other signed-in
 *  one gives one helper, and where none of them checks the work Main does. A list the install keeps (`source`) is no
 *  question, and a Main on ChatGPT's plan needs somebody signed in there (gateway/onboarding.py). */
function engine(more = {}) {
    const at = host({ signed: ['codex', 'claude', 'cursor'], trouble: { cursor: 'empty' }, exclude: true, version: 'model', ...more });
    at.preview ??= (body) => {
        const { subscriptionsConnected, skipSubscriptionPresets, skipSubscriptionPresetsFor: left = [], OUROBOROS_MODEL: main } = body;
        if (main === PLAN && !at.signed.includes('codex')) return noMain;
        const included = subscriptionsConnected && !skipSubscriptionPresets ? at.signed.filter((harness) => !left.includes(harness)) : [];
        const failed = at.source ? [] : included.filter((harness) => at.trouble[harness]);
        if (failed.length) return named(failed.map((harness) => program(harness, at.trouble[harness])), { can_exclude: at.exclude });
        const items = included.map((harness) => helper(harness, at.version));
        if (!items.some((row) => row.review_eligible)) items.push(onMain(main || PLAN));
        return { body: { source: at.source || 'onboarding_default', diagnostics: [], available_subagents: { enabled: true, items }, model_settings: main || !at.signed.includes('codex') ? {} : { OUROBOROS_MODEL: PLAN, OUROBOROS_MODEL_LIGHT: PLAN } } };
    };
    const serve = at.server;
    at.server = (call, body) => {
        const answer = serve(call, body);
        return call === `POST ${START}` && at.starts?.length ? at.starts.shift() : answer;
    };
    at.asked = () => at.posts(PREVIEW);
    return at;
}
const words = (node) => node.textContent.replace(/\s+/g, ' ').trim();

/** Setup with ChatGPT pressed and Review open. */
async function atReview(t, at, options = {}) {
    const page = await open(t, at, { ...options, bodies: { summary: createSummaryStep } });
    await page.later(500);
    await page.click('[data-sign-in="codex"]');
    assert.equal(page.title(), 'You’re in.');
    await page.press('skip-btn');
    assert.equal(page.step(), 'summary');
    return onReview(page);
}
/** Setup of one who thinks with a key, `signed` his other sign-ins, and Review open. */
async function withKey(t, at, options = {}) {
    const page = await open(t, at, { state: { openrouterKey: '***set***', mainModel: GLM }, ...options, bodies: { summary: createSummaryStep } });
    await page.later(500);
    await page.press('skip-btn');
    return onReview(page);
}
const GLM = BOOTSTRAP.modelDefaults.openrouter.main;
const onReview = (page) => Object.assign(page, {
    /** What stands over Review's rows, in reading order: the words, then each press. */
    over: () => page.root.querySelectorAll('.review-ways').map((row) => [words(row.querySelector('span[data-i18n-fmt="review"]') || row), ...row.querySelectorAll('button').map(words)]),
    row: () => words(page.one('.review-row').querySelector('.review-row-value')),
    /** The eye and the focus stand on what waits over the rows. */
    led: () => page.doc.activeElement === page.one('[data-review-part="ask"]') && page.one('.sheet-body').scrollTop === 0,
    /** Start's receipt is in: the sign is awake. */
    done: () => page.one('.wizard-shell').hasAttribute('data-awake'),
    async start() { await page.press('next-btn'); return page.posted.at(-1); },
});
const FOOT = ['back-btn', 'next-btn'];  // whatever is asked, the foot of Review stays as it is
const CURSOR = ['Cursor listed no models.', 'Try again', 'Go on without Cursor'];
const LATER = 'It stays signed in; you can add it later in Settings › Agents.', LATER_ALL = 'They stay signed in; you can add them later in Settings › Agents.';
const WITHOUT_CURSOR = [`I start without Cursor. ${LATER} My work is checked by codex-model and claude-model.`, 'Take it back'];
const WITHOUT_ALL = [`I start without Cursor and Claude Code. ${LATER_ALL} My work is checked by gpt-test.`, 'Take it back'];
const ids = (body) => body.OUROBOROS_SUBAGENTS.items.map((row) => row.subagent_id);
const unmarked = (at) => assert.ok(at.asked().every((body) => !('generatedSubagents' in body || 'OUROBOROS_SUBAGENTS' in body)), 'the list is asked for, never sent back, and only Start marks it');

test('one program lists nothing: Start leads to its question and saves nothing, and goes on without it once told to', async (t) => {
    const at = engine(), page = await atReview(t, at);
    assert.deepEqual([page.over(), page.shown(), page.row()], [[CURSOR], FOOT, 'ChatGPT'], 'nobody is named as a helper while no list stands');
    assert.equal(await page.start(), undefined, 'nothing is saved');
    assert.deepEqual([page.said(), page.led()], ['Choose above how to go on.', true]);
    await page.click('[data-review-without]');
    assert.deepEqual([page.over(), page.said(), page.led(), page.shown(), page.row()], [[WITHOUT_CURSOR], '', true, FOOT, 'ChatGPThelpers: Claude Code']);
    const sent = await page.start(), last = at.asked().at(-1);
    assert.deepEqual([declared(sent), sent.generatedSubagents, ids(sent)], [
        { subscriptionsConnected: true, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['cursor'] }, true, ['codex', 'claude']]);
    assert.deepEqual([declared(last), page.done()], [declared(sent), true]);
    unmarked(at);
});

test('taken back, the program is asked about where it stood; once it lists models Try again brings it in', async (t) => {
    const at = engine(), page = await atReview(t, at), answer = at.preview;
    await page.click('[data-review-without]');
    let settled = () => {};
    at.preview = (body) => new Promise((done) => { settled = () => done(answer(body)); });
    page.one('[data-review-back]').focus();
    await page.click('[data-review-back]');
    assert.deepEqual([page.over(), page.led()], [[['Asking again']], true]);
    settled();
    await settle();
    assert.deepEqual([page.over(), page.led(), declared(at.asked().at(-1))], [[CURSOR], true, { subscriptionsConnected: true, skipSubscriptionPresets: false }]);
    at.preview = answer;
    assert.equal(await page.start(), undefined);
    at.trouble = {};
    await page.click('[data-review-again]');
    assert.deepEqual([page.over(), page.said()], [[], '']);
    assert.deepEqual(ids(await page.start()), ['codex', 'claude', 'cursor']);
});

test('two programs with two causes are one question, in one order; a later one is asked about alone and the earlier choice stands', async (t) => {
    const at = engine({ signed: ['codex', 'claude', 'cursor', 'agy'], trouble: { claude: 'incompatible', cursor: 'unreadable' } }), page = await atReview(t, at);
    assert.deepEqual(page.over(), [['I could not read the models of Cursor. Claude Code does not list a model my helpers need.', 'Try again', 'Go on without Cursor and Claude Code']]);
    at.trouble.agy = 'empty';
    await page.click('[data-review-without]');
    assert.deepEqual(page.over(), [['Antigravity listed no models.', 'Try again', 'Go on without Antigravity'],
        [`I start without Cursor and Claude Code. ${LATER_ALL} I could not choose who checks my work yet.`, 'Take it back']]);
    await page.click('[data-review-without]');
    assert.deepEqual(declared(await page.start()).skipSubscriptionPresetsFor, ['cursor', 'claude', 'agy']);
});

test('nobody is left out while another answer is out, and Start goes on by itself with the list that answers', async (t) => {
    const at = engine(), page = await atReview(t, at), answer = at.preview;
    let settled = () => {};
    at.preview = (body) => new Promise((done) => { settled = () => done(answer(body)); });
    await page.click('[data-review-again]');
    assert.deepEqual([page.over(), words(page.one('.signin-wait'))], [[CURSOR.slice(0, 1)], 'Asking again']);
    settled();
    await settle();
    await page.click('[data-review-without]');
    assert.deepEqual([page.over()[0], words(page.one('.signin-wait'))], [[`I start without Cursor. ${LATER}`, 'Take it back'], 'Choosing who checks my work']);
    await page.press('next-btn');
    assert.deepEqual([page.posted.length, page.said()], [0, 'Getting ready to start…'], 'Start waits for the list it is about to save');
    settled();
    await settle();
    assert.deepEqual([page.posted.length, page.done()], [1, true]);
});

// Which way on there is: the host's word alone, one at a time, and always by name.
test('where leaving the named ones out leaves nobody, or the host allows no less, all that are signed in are left out by their names', async (t) => {
    const all = { subscriptionsConnected: true, skipSubscriptionPresets: true };
    for (const [signed, trouble, exclude, question, left] of [
        [['codex', 'claude', 'cursor'], { cursor: 'empty' }, false, 'Go on without Cursor and Claude Code', WITHOUT_ALL[0]],
        [['codex', 'cursor'], { cursor: 'empty', codex: 'incompatible' }, true, 'Go on without Cursor and ChatGPT as a helper', `I start without Cursor and ChatGPT as a helper. ${LATER_ALL} My work is checked by gpt-test.`],
        [['codex'], { codex: 'incompatible' }, true, 'Go on without ChatGPT as a helper', `I start without ChatGPT as a helper. ${LATER} My work is checked by gpt-test.`]]) {
        await t.test(question, async (sub) => {
            const at = engine({ signed, trouble, exclude }), page = await atReview(sub, at);
            assert.deepEqual([page.over().length, page.over()[0].slice(1), page.shown()], [1, ['Try again', question], FOOT]);
            await page.click('[data-review-without]');
            assert.deepEqual([page.over(), page.led()], [[[left, 'Take it back']], true]);
            await page.click('[data-review-back]');
            assert.deepEqual(page.over()[0].slice(1), ['Try again', question]);
            await page.click('[data-review-without]');
            const sent = await page.start();
            assert.deepEqual([declared(sent), ids(sent), sent.generatedSubagents, declared(at.asked().at(-1))], [all, ['review-1'], true, all]);
        });
    }
});

test('a way on is offered by the host\'s word alone: a program named by a host that allows none waits with Try again', async (t) => {
    const at = engine(), page = await atReview(t, at);
    at.preview = () => named([program('cursor')], { can_exclude: false, can_skip: false });
    await page.click('[data-review-again]');
    assert.deepEqual([page.over(), page.shown()], [[CURSOR.slice(0, 2)], FOOT]);
});

test('an engine that is down for the plan that thinks alone: the plan goes on thinking, its helper is all there is to leave out', async (t) => {
    const at = engine({ signed: ['codex'], trouble: {}, starts: [down()] }), page = await atReview(t, at);
    await page.press('next-btn');
    assert.deepEqual(page.over(), [['I could not get my helpers ready.', 'Try again', 'Go on without ChatGPT as a helper']]);
});

for (const [what, refused, way] of [
    ['an engine that is down', down(), 'Go on without Claude Code and Cursor'],
    ['the host says nobody may be left out', down({ can_skip: false }), undefined],
    ['settings changed in another window', { status: 409, body: { error: 'Changed.', code: 'settings_changed_elsewhere', saved: false } }, undefined],
    ['a Main no helper can run on', { status: 400, body: { error: 'An agent row cannot use this Main route.', code: 'invalid_onboarding_settings', saved: false } }, undefined],
    ['a Main without access', noMain, undefined]]) {
    test(`a way on is offered by the host's word alone: ${what}`, async (t) => {
        const at = engine({ trouble: {} }), page = await atReview(t, at);
        at.preview = () => refused;
        await page.press('back-btn');
        await page.press('next-btn');
        assert.deepEqual([page.over(), page.shown().filter((id) => id !== 'reload-agents-btn')], [way ? [['I could not get my helpers ready.', 'Try again', way]] : [], FOOT]);
        assert.equal(await page.start(), undefined);
        assert.deepEqual([page.step(), page.said()], way ? ['summary', 'Choose above how to go on.']
            : refused === noMain ? ['accounts', 'ChatGPT is not connected here.'] : ['summary', refused.body.detail || refused.body.error]);
    });
}

test('an engine that stopped answering holds nobody who thinks with a key: he goes on without his programs', async (t) => {
    const at = engine({ signed: ['claude', 'cursor'], trouble: {} }), page = await withKey(t, at), serve = at.server;
    assert.equal(page.row(), 'OpenRouterhelpers: Claude Code, Cursor');
    at.server = (call, body) => (call.includes('/api/claudexor/status') ? { body: { ...SUBSCRIPTION.status, reads: { ...SUBSCRIPTION.status.reads, accounts: 'failed' } } } : serve(call, body));
    at.preview = (body) => (body.skipSubscriptionPresets ? { body: { source: 'onboarding_default', diagnostics: [], model_settings: {}, available_subagents: { enabled: true, items: [onMain(GLM)] } } } : down());
    await page.press('back-btn');
    await page.press('next-btn');
    await page.click('[data-review-again]');
    assert.deepEqual([page.over(), page.row()], [[['I could not get my helpers ready.', 'Try again', 'Go on without Claude Code and Cursor']], 'OpenRouteraccounts not checked']);
    await page.click('[data-review-without]');
    assert.match(page.over()[0][0], /^I start without Claude Code and Cursor\. You can add them later in Settings › Agents\. My work is checked by /, 'nobody says that they stay signed in');
    const sent = await page.start();
    assert.deepEqual([sent.skipSubscriptionPresets, ids(sent), page.done()], [true, ['review-1'], true]);
});

test('accounts nobody has read yet are said as not checked, and the key goes on', async (t) => {
    const at = engine({ signed: ['claude'], trouble: {} }), serve = at.server;
    at.server = (call, body) => (call.includes('/api/claudexor/status') ? new Promise(() => {}) : serve(call, body));
    const page = await withKey(t, at);
    assert.equal(page.row(), 'OpenRouteraccounts not checked');
    assert.equal((await page.start()).subscriptionsConnected, false);
});

test('one who lost his mind meanwhile is offered no way on: Try again leads to where he thinks, which knows it', async (t) => {
    const at = engine(), page = await atReview(t, at);
    at.signed = ['claude', 'cursor'];  // ChatGPT signed out in another window
    await page.click('[data-review-again]');
    assert.deepEqual([page.step(), page.said(), page.title(), page.posted.length], ['accounts', 'ChatGPT is not connected here.', 'I can’t think right now.', 0]);
});

for (const [press, more] of [['[data-review-without]', {}], ['[data-review-without]', { exclude: false }], ['[data-review-back]', {}]]) {
    test(`a Main that lost its account is said on the first step after ${press}${more.exclude === false ? ' for all' : ''}, never saved`, async (t) => {
        const at = engine(more), page = await atReview(t, at);
        if (press === '[data-review-back]') { await page.click('[data-review-without]'); at.trouble = {}; }
        at.signed = ['claude', 'cursor'];
        await page.click(press);
        assert.deepEqual([page.step(), page.said(), page.title(), page.posted.length], ['accounts', 'ChatGPT is not connected here.', 'I can’t think right now.', 0]);
    });
}

test('Try again is one act: the question and Start wait for the accounts, the sources and the plan\'s own list too', async (t) => {
    const out = { '/api/claudexor/status': 'status', 'view=sources': 'sources', 'source_id=codex': 'list' };
    for (const [part, name] of Object.entries(out)) {
        await t.test(name, async (sub) => {
            const at = engine(), page = await atReview(sub, at), serve = at.server;
            let release = () => {};
            at.server = (call, body) => (call.includes(part) ? new Promise((done) => { release = () => done(serve(call, body)); }) : serve(call, body));
            const asked = at.asked().length;
            await page.click('[data-review-again]');
            assert.deepEqual([page.over(), at.asked().length], [[CURSOR.slice(0, 1)], asked], 'the helpers are asked for last, for what the others brought');
            at.trouble = {};
            await page.press('next-btn');
            assert.deepEqual([page.posted.length, page.said()], [0, 'Getting ready to start…']);
            at.server = serve;
            release();
            await settle();
            assert.deepEqual([page.over(), page.posted.map(ids), page.done()], [[], [['codex', 'claude', 'cursor']], true]);
        });
    }
});

test('Try again reads the plan\'s own list anew: a role proposed from a model that went is open again, and a Main that went is said', async (t) => {
    const LIGHT = 'claudexor::codex=gpt-light', other = model('gpt-newer', { is_default: true });
    const at = engine({ models: [...LIST, model('gpt-light')] }), answer = at.preview;
    at.preview = (body) => { const said = answer(body); if (said.body.model_settings && !body.OUROBOROS_MODEL) said.body.model_settings.OUROBOROS_MODEL_LIGHT = at.models.some((row) => row.value === LIGHT) ? LIGHT : PLAN; return said; };
    at.trouble = {};
    const page = await atReview(t, at);
    assert.equal(page.env.draft().OUROBOROS_MODEL_LIGHT, LIGHT);
    at.trouble = { cursor: 'empty' };
    await page.press('back-btn');
    await page.press('next-btn');
    at.models = LIST;
    await page.click('[data-review-again]');
    assert.notEqual(page.env.draft().OUROBOROS_MODEL_LIGHT, LIGHT);
    at.models = [other];
    await page.click('[data-review-again]');
    assert.deepEqual([page.step(), page.said()], ['accounts', 'ChatGPT does not offer gpt-test here now.']);
});

test('a choice whose answer failed is not forgotten: Start asks once more under it before anything is saved', async (t) => {
    const at = engine(), page = await atReview(t, at), answer = at.preview;
    at.preview = () => ({ status: 500, body: { error: 'The server did not answer.' } });
    await page.click('[data-review-without]');
    assert.deepEqual([page.over(), await page.start(), page.said()], [[[`I start without Cursor. ${LATER} I could not choose who checks my work yet.`, 'Take it back']], undefined, 'The server did not answer.']);
    at.preview = answer;
    const sent = await page.start();
    assert.deepEqual([declared(sent).skipSubscriptionPresetsFor, ids(sent)], [['cursor'], ['codex', 'claude']]);
});

test('where setup was never finished and a key thinks already, nothing is sent that was not shown', async (t) => {
    // The document stands (a container's own, a language) and holds the key: no way was pressed here, and no list was ever saved.
    const at = engine({ signed: ['claude', 'cursor'] }), first = { fresh: false, bootstrap: { consciousnessOffer: { ...BOOTSTRAP.consciousnessOffer, offered: true } } }, page = await withKey(t, at, first), answer = at.preview;
    assert.deepEqual(page.over(), [CURSOR]);
    at.preview = () => ({ status: 500, body: { error: 'The server did not answer.' } });
    await page.click('[data-review-without]');
    const asked = at.asked().length;
    assert.deepEqual([await page.start(), at.asked().length, page.said()], [undefined, asked + 1, 'The server did not answer.']);
    at.preview = answer;
    const sent = await page.start();
    assert.deepEqual([ids(sent), sent.generatedSubagents, page.done()], [['claude'], true, true]);
});

test('while Start is saving nothing is taken back under it, and what is read meanwhile waits for its end', async (t) => {
    const at = engine(), page = await atReview(t, at);
    let land;
    await page.click('[data-review-without]');
    at.starts = [new Promise((done) => { land = () => done({ status: 400, body: { error: 'The spending limit must be a number.', saved: false } }); })];
    await page.press('next-btn');
    const asked = at.asked().length;
    assert.ok(page.one('[data-review-back]').disabled);
    at.trouble.claude = 'empty';
    at.signed = ['codex', 'claude', 'cursor', 'agy'];
    await page.signin.agents.refreshStatus();
    await settle();
    assert.deepEqual([page.over(), at.asked().length], [[WITHOUT_CURSOR], asked]);
    land();
    await settle();
    assert.equal(page.said(), 'The spending limit must be a number.', 'its own words come before what was read meanwhile');
    assert.deepEqual(page.over()[0], ['Claude Code listed no models.', 'Try again', 'Go on without Claude Code']);
    await page.click('[data-review-back]');
    assert.equal(page.over()[0][0], 'Claude Code and Cursor listed no models.', 'refused, it can be taken back again');
});

test('the outcome of a save comes before an older question, and no way on is offered over a save that may stand', async (t) => {
    const more = { can_skip: true, can_exclude: true, programs: [program('cursor')] };  // whatever else the answer names
    for (const [answer, said, foot] of [
        [{ status: 500, body: { ...more, error: 'The supervisor did not start.', saved: true, post_commit_failed: 'supervisor start' } }, /Your settings WERE written/, FOOT],
        [{ status: 503, body: { ...more, error: 'No answer in time.', code: 'settings_save_timeout', saved: null } }, /The save result is unknown/, ['back-btn', 'next-btn', 'check-save-btn']]]) {
        await t.test(String(said), async (sub) => {
            const at = engine({ trouble: {} }), page = await atReview(sub, at);
            let land;
            at.starts = [new Promise((done) => { land = () => done(answer); })];
            await page.press('next-btn');
            at.trouble = { cursor: 'empty' };
            at.signed = ['codex', 'claude', 'cursor', 'agy'];
            await page.signin.agents.refreshStatus();
            await settle();
            land();
            await settle();
            assert.match(page.said(), said);
            assert.deepEqual([page.over(), page.shown()], [[], foot]);
        });
    }
});

// Start's own refusals.
test('a model that Start no longer finds is asked about as a refused preview is, and says once that nothing was saved', async (t) => {
    const at = engine({ trouble: {}, starts: [named([program('claude', 'incompatible')])] }), page = await atReview(t, at);
    assert.deepEqual(page.over(), []);
    await page.press('next-btn');
    assert.deepEqual([page.over(), page.said(), page.led(), page.done()], [[['Claude Code does not list a model my helpers need.', 'Try again', 'Go on without Claude Code']],
        'Nothing was saved. Choose above how to go on.', true, false]);
    await page.press('next-btn');
    assert.deepEqual([page.posted.length, page.said()], [1, 'Choose above how to go on.'], 'not sent again while the question waits for a word');
    await page.click('[data-review-without]');
    assert.deepEqual([ids(await page.start()), page.posted.length, page.done()], [['codex', 'cursor'], 2, true]);
});

test('an engine that Start does not reach is asked about too, and the answer of a later list takes the question back', async (t) => {
    const at = engine({ trouble: {}, starts: [down()] }), page = await atReview(t, at);
    await page.press('next-btn');
    assert.deepEqual([page.over(), page.said()], [[['I could not get my helpers ready.', 'Try again', 'Go on without Claude Code and Cursor']], 'Nothing was saved. Choose above how to go on.']);
    await page.press('back-btn');
    await page.press('next-btn');  // Review asks for the list anew
    assert.deepEqual([page.step(), page.over(), page.said()], ['summary', [], '']);
});

test('after such a refusal Try again puts what is listed now into the next Start', async (t) => {
    const at = engine({ trouble: {}, starts: [named([program('claude', 'incompatible')])] }), page = await atReview(t, at);
    await page.press('next-btn');
    at.version = 'newer';
    await page.click('[data-review-again]');
    assert.deepEqual([page.over(), page.said()], [[], '']);
    const sent = await page.start();
    assert.deepEqual([sent.generatedSubagents, sent.OUROBOROS_SUBAGENTS.items.map((row) => row.route.target_id)], [true, ['codex=codex-newer', 'claude=claude-newer', 'cursor=cursor-newer']]);
});

const stale = { status: 400, body: { error: 'The generated list changed. Run Preview without OUROBOROS_SUBAGENTS and send the displayed list to Start.', code: 'invalid_onboarding_settings', saved: false } };
test('a list that moved while Start ran is asked for by the page itself and shown; another refusal keeps its own words', async (t) => {
    const at = engine({ trouble: {}, starts: [stale, { status: 400, body: { ...stale.body, error: 'The spending limit must be a number.' } }] }), page = await atReview(t, at), before = at.asked().length;
    at.signed = ['codex', 'claude'];  // Cursor signed out meanwhile
    await page.press('next-btn');
    assert.deepEqual([page.said(), at.asked().length, page.posted.length, page.row()], ['My helpers changed while I was starting. Look once more, then start.', before + 1, 1, 'ChatGPThelpers: Claude Code']);
    at.signed = ['codex'];
    await page.press('next-btn');
    assert.deepEqual([ids(page.posted[1]), page.said(), at.asked().length], [['codex', 'claude'], 'The spending limit must be a number.', before + 1], 'that refusal was about something else');
    at.signed = ['codex', 'claude'];
    await page.press('next-btn');
    assert.deepEqual([page.posted.length, page.done()], [3, true]);
});

test('a list that moved and could not be asked for anew is never said to have changed: what stands in the way is', async (t) => {
    for (const [refused, over, said] of [[down(), [['I could not get my helpers ready.', 'Try again', 'Go on without Claude Code and Cursor']], 'Nothing was saved. Choose above how to go on.'],
        [{ status: 500, body: { error: 'The server did not answer.' } }, [], 'The server did not answer.']]) {
        await t.test(said, async (sub) => {
            const at = engine({ trouble: {}, starts: [stale] }), page = await atReview(sub, at);
            at.preview = () => refused;
            await page.press('next-btn');
            assert.deepEqual([page.over(), page.said()], [over, said]);
        });
    }
});

test('a Main the host finds no access for leads to the first step, which has read the accounts and says so', async (t) => {
    const at = engine({ trouble: {}, starts: [noMain] }), page = await atReview(t, at), serve = at.server;
    at.signed = ['claude', 'cursor'];
    let read = () => {};
    at.server = (call, body) => (call.includes('/api/claudexor/status') ? new Promise((done) => { read = () => done(serve(call, body)); }) : serve(call, body));
    await page.press('next-btn');
    assert.equal(page.step(), 'summary', 'not before the accounts are read');
    at.server = serve;
    read();
    await settle();
    assert.deepEqual([page.step(), page.said(), page.title()], ['accounts', 'ChatGPT is not connected here.', 'I can’t think right now.']);
});

// One answer to what setup goes on without, in both requests whatever is pressed after it.
const key = async (page) => {
    await page.press('back-btn');
    while (page.step() !== 'accounts') await page.press('back-btn');
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-or-v1-fixture');
    await page.click('[data-use="key"]');
    assert.equal(page.title(), 'You’re in.');
    await page.press('skip-btn');
};
async function startAgrees(page, at, expected, list) {
    const sent = await page.start(), last = at.asked().at(-1);
    assert.ok(sent, page.said());
    assert.deepEqual([declared(sent), sent.generatedSubagents, ids(sent)], [expected, true, list]);
    assert.deepEqual(declared(last), declared(sent), 'the last preview was asked under the same words as Start');
    const rows = (items) => items.map((row) => [row.subagent_id, row.route, row.review_eligible]);
    assert.deepEqual(rows(sent.OUROBOROS_SUBAGENTS.items), rows(at.preview(last).body.available_subagents.items), 'and Start sends its rows, routes and reviewer marks as they were shown');
    unmarked(at);
}
const EVERYBODY = { subscriptionsConnected: true, skipSubscriptionPresets: false };

for (const [what, exclude, expected, list, asked] of [
    ['all of them', false, { ...EVERYBODY, skipSubscriptionPresets: true }, ['review-1'], ['Cursor listed no models.', 'Try again', 'Go on without Cursor and Claude Code']],
    ['one program', true, { ...EVERYBODY, skipSubscriptionPresetsFor: ['cursor'] }, ['codex', 'claude'], CURSOR]]) {
    test(`${what} left out, then another way to think: a new start for the helpers in both requests`, async (t) => {
        const at = engine({ exclude }), page = await atReview(t, at);
        await page.click('[data-review-without]');
        await key(page);
        assert.deepEqual(page.over().map((row) => row.slice(0, 2)), [CURSOR.slice(0, 2)], 'it still lists nothing: the person sees it and says so once more');
        at.trouble = {};
        await page.click('[data-review-again]');
        await startAgrees(page, at, EVERYBODY, ['codex', 'claude', 'cursor']);
    });

    test(`${what} left out and taken back: both requests are with everybody`, async (t) => {
        const at = engine({ exclude }), page = await atReview(t, at);
        assert.deepEqual(page.over(), [asked]);
        await page.click('[data-review-without]');
        at.trouble = {};
        await page.click('[data-review-back]');
        assert.deepEqual(page.over(), []);
        await startAgrees(page, at, EVERYBODY, ['codex', 'claude', 'cursor']);
    });

    test(`${what} left out, then another model of the same plan: it stays left out in both requests`, async (t) => {
        const at = engine({ exclude, models: [...LIST, model('gpt-other')] }), page = await atReview(t, at);
        await page.click('[data-review-without]');
        await page.env.think({ kind: 'subscription', source: 'codex', name: 'ChatGPT', model: 'claudexor::codex=gpt-other' });
        await settle();
        assert.equal(page.env.draft().OUROBOROS_MODEL, 'claudexor::codex=gpt-other');
        assert.match(page.over()[0][0], exclude ? /^I start without Cursor\. / : /^I start without Cursor and Claude Code\. .+ My work is checked by gpt-other\.$/);
        await startAgrees(page, at, expected, list);
    });

    test(`${what} left out, then another way that was only tried: it stays left out in both requests`, async (t) => {
        const at = engine({ exclude, signed: ['codex', 'claude', 'cursor'], models: [] }), page = await withKey(t, at);
        await page.click('[data-review-without]');
        await page.env.think({ kind: 'subscription', source: 'codex', name: 'ChatGPT' });  // a plan that lists no model yet
        await settle();
        assert.equal(page.env.thinking().state, 'failed');
        await page.env.think(null);
        await settle();
        assert.equal(page.env.draft().OUROBOROS_MODEL, GLM);
        at.trouble = {};  // nobody took it back
        await startAgrees(page, at, expected, list);
    });
}

test('saved helpers read anew begin with everybody again, and the press goes with the read it asked for', async (t) => {
    const moved = { status: 409, body: { error: 'Changed.', code: 'settings_changed_elsewhere', saved: false } };
    const at = engine({ starts: [moved] }), page = await atReview(t, at);
    await page.click('[data-review-without]');
    await page.press('next-btn');
    assert.ok(page.shown().includes('reload-agents-btn'));
    await page.press('reload-agents-btn');
    assert.deepEqual([page.over(), page.said(), declared(at.asked().at(-1))], [[CURSOR], 'Choose above how to go on.', EVERYBODY]);
    await page.click('[data-review-without]');
    assert.deepEqual([page.over(), page.shown()], [[WITHOUT_CURSOR], FOOT]);
});

test('the plan that thinks left out beside another program is held by name: nobody is asked to propose from it', async (t) => {
    const at = engine({ signed: ['codex', 'claude'], trouble: { codex: 'incompatible' } }), page = await atReview(t, at);
    assert.deepEqual(page.over(), [['ChatGPT does not list a model my helpers need.', 'Try again', 'Go on without ChatGPT as a helper']]);
    await page.click('[data-review-without]');
    assert.deepEqual([at.asked().at(-1).OUROBOROS_MODEL, declared(at.asked().at(-1)).subscriptionsConnected], [PLAN, true]);
    await startAgrees(page, at, { ...EVERYBODY, skipSubscriptionPresetsFor: ['codex'] }, ['claude']);
    assert.equal(page.posted[0].OUROBOROS_MODEL, PLAN);
});

test('a key signed in to a program is no helper: the other one is all there is to leave out, and the row names nobody', async (t) => {
    const at = engine({ signed: [account('claude', { profile: { credential_kind: 'api_key' } }), 'cursor'] });
    at.preview = ({ subscriptionsConnected, skipSubscriptionPresets, OUROBOROS_MODEL: main }) => (subscriptionsConnected && !skipSubscriptionPresets ? named([program('cursor')])
        : { body: { source: 'onboarding_default', diagnostics: [], model_settings: {}, available_subagents: { enabled: true, items: [onMain(main)] } } });
    const page = await withKey(t, at);
    assert.deepEqual([page.env.state.agentsConnected, page.over()], [['claude', 'cursor'], [CURSOR]]);
    await page.click('[data-review-without]');
    assert.equal(page.row(), 'OpenRouter');
    await page.press('next-btn');
    assert.deepEqual([declared(page.posted[0]), ids(page.posted[0])], [{ subscriptionsConnected: true, skipSubscriptionPresets: true }, ['review-1']]);
});

test('a list the operator gave this launch goes to Start as it is, and not as the host\'s own proposal', async (t) => {
    const at = engine({ source: 'configured' }), page = await atReview(t, at), sent = await page.start();
    assert.deepEqual([ids(sent), 'generatedSubagents' in sent], [['codex', 'claude', 'cursor'], false]);
});

test('each sentence is translated by itself, around the programs\' names, which nobody is asked to translate', () => {
    const programs = [program('cursor'), program('agy', 'unreadable'), program('claude', 'incompatible')];
    const drawn = (agents) => () => createSummaryStep({ contract: BOOTSTRAP.contract, state: { agentsConnected: ['cursor', 'agy'] }, limitsRows: () => [],
        reads: () => ({ thinks: null, draft: {}, catalog: { items: [onMain(PLAN)] }, agents: { snapshot: null, question: null, without: { skip: false, leftOut: [] }, asking: false, ready: true, ...agents } }) }).html();
    for (const agents of [{ question: { programs, way: { names: ['cursor', 'agy', 'claude'] }, detail: 'The engine listed no models for cursor.' } }, { without: { skip: false, leftOut: ['cursor'] } }, { without: { skip: true, leftOut: ['cursor', 'agy'] } }]) {
        const { asked, page } = overlaid(drawn(agents));
        assert.deepEqual(asked.filter((key) => /Cursor|Antigravity|Claude|gpt-test/.test(key) || /[.!?] [A-Z]/.test(key)), []);
        assert.ok(asked.some((key) => key.includes('{names}')) && /Cursor|gpt-test/.test(page.textContent));
    }
});

test('on the first step the helper\'s own row says it, with no press but the ones it has, and Main\'s plan that it is no helper', async (t) => {
    const at = engine(), page = await atReview(t, at), row = (harness) => page.one(`[data-agent-family="${harness}"]`), end = (harness) => words(row(harness).querySelector('.signin-ready')), who = () => words(page.one('.signin-who').querySelector('small'));
    await page.rail('accounts');
    assert.deepEqual([end('cursor'), end('claude'), who()], ['No models listed', 'Signed in', 'Thinks for me and my helpers']);
    assert.equal(row('cursor').querySelectorAll('button').length, 0);
    await page.press('skip-btn');
    await page.click('[data-review-without]');
    await page.rail('accounts');
    assert.deepEqual([end('cursor'), end('claude'), who()], ['Left out', 'Signed in', 'Thinks for me and my helpers']);
    at.exclude = false;
    at.trouble = { claude: 'empty' };
    await page.press('skip-btn');
    await page.click('[data-review-without]');
    await page.rail('accounts');
    assert.deepEqual([end('cursor'), end('claude'), who()], ['Left out', 'Left out', 'Thinks for me'], 'without any of them the plan that thinks gives no helper either');
});

for (const [source, sent] of [['', ['codex', 'claude']], ['configured', undefined]]) {
    test(`set up before, another way to think is chosen: ${sent ? 'an install that saved no list is asked about a program and gets the list without it' : 'saved helpers are no question at all'}`, async (t) => {
        const at = engine({ source }), page = onReview(await open(t, at, { fresh: false, state: { openrouterKey: '***set***', mainModel: 'z-ai/glm-5.3', automaticModels: ['safetyModel'] },
            bootstrap: { consciousnessOffer: { offered: false, enabled: true } }, bodies: { summary: createSummaryStep } }));
        const row = () => words(page.one('[data-agent-family="cursor"]').querySelector('.signin-ready'));
        await page.later(500);
        await page.press('skip-btn');
        assert.deepEqual(page.over(), [], 'nothing about its helpers was asked here');
        await page.rail('accounts');
        await page.click('[data-turn="home"]');
        await page.click('[data-sign-in="codex"]');
        assert.equal(row(), sent ? 'No models listed' : 'Signed in');
        await page.press('skip-btn');
        assert.deepEqual([page.over(), page.row()], sent ? [[CURSOR], 'ChatGPTbefore: OpenRouter'] : [[], 'ChatGPTbefore: OpenRouter · helpers: Claude Code, Cursor']);
        if (sent) await page.click('[data-review-without]');
        await page.press('next-btn');
        const [body] = page.posted;
        assert.deepEqual([body.OUROBOROS_SUBAGENTS?.items.map((item) => item.subagent_id), body.skipSubscriptionPresetsFor], [sent, sent && ['cursor']]);
    });
}

test('Review names no helpers while their list is asked for: the list of before is not the one Start saves', async (t) => {
    const at = engine(), page = await atReview(t, at);
    await page.click('[data-review-without]');
    assert.equal(page.row(), 'ChatGPThelpers: Claude Code');
    const answer = at.preview, held = [];
    at.preview = (body) => new Promise((done) => held.push(() => done(answer(body))));
    await key(page);
    assert.equal(page.step(), 'summary');
    assert.ok(held.length);
    assert.equal(page.row(), 'OpenRouter');
    assert.ok(page.one('.review-row small'), 'the line stays, so the row keeps its height');
});
