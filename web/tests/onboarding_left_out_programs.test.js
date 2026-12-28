// A program that lists no usable model, from the sign-in to Start: Review names it with the ways on, Try again first; going
// on without it, or without every helper, is a press of the person's own, stands until Start and is taken back by one. The
// real sign-in step, helpers' controller, core and Review over a host that answers as the endpoints do.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createSummaryStep } from '../modules/onboarding_summary.js';
import { overlaid } from './helpers/overlay_page.js';
import { LIST, PLAN, account, host, model, open } from './helpers/setup_host.js';
import { BOOTSTRAP, settle } from './helpers/setup_page.js';

const PREVIEW = '/api/onboarding/subagents/preview', START = '/api/onboarding/complete';
const FIELDS = ['subscriptionsConnected', 'skipSubscriptionPresets', 'skipSubscriptionPresetsFor'];
const declared = (body) => Object.fromEntries(FIELDS.filter((key) => key in body).map((key) => [key, body[key]]));
const helper = (harness, listed = 'model') => ({ subagent_id: harness, recommended_use: 'General tasks.', route: { kind: 'agent_session', target_id: `${harness}=${harness}-${listed}` },
    ...(harness !== 'agy' && { review_eligible: true }) });
const onMain = (main) => ({ subagent_id: 'review-1', recommended_use: 'Independent review.', review_eligible: true, minted_from: 'factory_default', effort: 'high',
    route: { kind: 'api_model', target_id: main } });
const named = (programs, more = {}) => ({ status: 503, body: { error: 'I could not set up my helpers, and nothing was saved.', code: 'models_unavailable', can_skip: true, saved: false,
    can_exclude: true, detail: programs.map((row) => row.detail).join(' '), programs, ...more } });
const program = (harness, reason = 'empty') => ({ harness, reason, detail: `The engine listed no models for ${harness}.` });

/** The host whose engine lists no fitting model for the programs of `trouble` (`{ harness: reason }`); every other signed-in
 *  one gives one helper, and where none of them checks the work Main does (gateway/onboarding.py). */
function engine(more = {}) {
    const at = host({ signed: ['codex', 'claude', 'cursor'], trouble: { cursor: 'empty' }, exclude: true, ...more });
    at.preview ??= (body) => {
        const { subscriptionsConnected, skipSubscriptionPresets, skipSubscriptionPresetsFor: left = [], OUROBOROS_MODEL: main } = body;
        const included = subscriptionsConnected && !skipSubscriptionPresets ? at.signed.filter((harness) => !left.includes(harness)) : [];
        const failed = included.filter((harness) => at.trouble[harness]);
        if (failed.length) return named(failed.map((harness) => program(harness, at.trouble[harness])), { can_exclude: at.exclude });
        const items = included.map((harness) => helper(harness, at.listed));
        if (!items.some((row) => row.review_eligible)) items.push(onMain(main || PLAN));
        return { body: { source: at.source || 'onboarding_default', diagnostics: [], available_subagents: { enabled: true, items }, model_settings: main ? {} : { OUROBOROS_MODEL: PLAN, OUROBOROS_MODEL_LIGHT: PLAN } } };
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
    return Object.assign(page, {
        /** What stands under Review's rows, in reading order: the words, then each press. */
        under: () => page.root.querySelectorAll('.review-ways').map((row) => [words(row.querySelector('span')), ...row.querySelectorAll('button').map(words)]),
        /** The eye and the focus stand on what waits under the rows. */
        led: () => page.doc.activeElement === page.one('[data-review-part="out"]'),
        /** Start's receipt is in: the sign is awake. */
        done: () => page.one('.wizard-shell').hasAttribute('data-awake'),
        async start() { await page.press('next-btn'); return page.posted.at(-1); },
    });
}
const CURSOR = ['Cursor listed no models.', 'Try again', 'Go on without Cursor'];
const WITHOUT_CURSOR = ['I start without Cursor. It stays signed in; you can add it later in Settings › Agents.', 'Take it back'];
const ALONE = ['I start without helpers. My work is checked by gpt-test. Start Ouroboros saves this.', 'Take it back'];
const ids = (body) => body.OUROBOROS_SUBAGENTS.items.map((row) => row.subagent_id);

test('one program lists nothing: Start leads to its row and saves nothing, and goes on without it once told to', async (t) => {
    const at = engine(), page = await atReview(t, at);
    assert.deepEqual(page.under(), [CURSOR]);
    assert.equal(await page.start(), undefined, 'nothing is saved');
    assert.deepEqual([page.said(), page.led()], ['Choose above how to go on.', true]);
    await page.click('[data-review-without]');
    assert.deepEqual([page.under(), page.said(), page.led()], [[WITHOUT_CURSOR], '', true]);
    const sent = await page.start(), last = at.asked().at(-1);
    assert.deepEqual([declared(sent), sent.generatedSubagents, ids(sent)], [
        { subscriptionsConnected: true, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['cursor'] }, true, ['codex', 'claude']]);
    assert.deepEqual(declared(last), declared(sent));
    assert.deepEqual(['OUROBOROS_SUBAGENTS' in last, page.done()], [false, true], 'the list is asked for, never sent back');
});

test('taken back, the program is asked about again and named again; once it lists models Try again brings it in', async (t) => {
    const at = engine(), page = await atReview(t, at);
    await page.click('[data-review-without]');
    await page.click('[data-review-back]');
    assert.deepEqual([page.under(), declared(at.asked().at(-1))], [[CURSOR], { subscriptionsConnected: true, skipSubscriptionPresets: false }]);
    assert.equal(await page.start(), undefined);
    at.trouble = {};
    const reads = page.calls.filter((call) => /claudexor\/status|view=sources/.test(call)).length;
    await page.click('[data-review-again]');
    assert.ok(page.calls.filter((call) => /claudexor\/status|view=sources/.test(call)).length >= reads + 2, 'the accounts and the sources are read anew too');
    assert.deepEqual([page.under(), page.said()], [[], '']);
    assert.deepEqual(ids(await page.start()), ['codex', 'claude', 'cursor']);
});

test('two programs with two causes are one refusal; a later one is asked about alone and the earlier choice stands', async (t) => {
    const at = engine({ signed: ['codex', 'claude', 'cursor', 'agy'], trouble: { claude: 'incompatible', cursor: 'unreadable' } }), page = await atReview(t, at);
    assert.deepEqual(page.under(), [['I could not read the models of Cursor. Claude Code does not list a model my helpers need.', 'Try again', 'Go on without Claude Code, Cursor']]);
    at.trouble.agy = 'empty';
    await page.click('[data-review-without]');
    assert.deepEqual(page.under(), [['Antigravity listed no models.', 'Try again', 'Go on without Antigravity'],
        ['I start without Claude Code, Cursor. They stay signed in; you can add them later in Settings › Agents.', 'Take it back']]);
    await page.click('[data-review-without]');
    assert.deepEqual(declared(await page.start()).skipSubscriptionPresetsFor, ['claude', 'cursor', 'agy']);
});

test('nobody is left out while another answer is out, and Start goes on by itself with the list that answers', async (t) => {
    const at = engine(), page = await atReview(t, at), answer = at.preview;
    let settled = () => {};
    at.preview = (body) => new Promise((done) => { settled = () => done(answer(body)); });
    await page.click('[data-review-again]');
    assert.deepEqual([page.under(), words(page.one('.signin-wait'))], [[CURSOR.slice(0, 1)], 'Asking again']);
    settled();
    await settle();
    await page.click('[data-review-without]');
    await page.press('next-btn');
    assert.deepEqual([page.posted.length, page.said()], [0, 'Getting ready to start…'], 'Start waits for the list it is about to save');
    settled();
    await settle();
    assert.deepEqual([page.posted.length, page.done()], [1, true]);
});

test('where the others make no set the program is not left out by name; the way without helpers names who checks and is taken back', async (t) => {
    const at = engine({ exclude: false }), page = await atReview(t, at);
    assert.deepEqual(page.under(), [CURSOR.slice(0, 2)]);
    assert.ok(page.shown().includes('skip-presets-btn'));
    await page.press('skip-presets-btn');
    assert.deepEqual([page.under(), page.led(), page.shown()], [[ALONE], true, ['back-btn', 'next-btn']]);
    await page.click('[data-review-back]');
    assert.deepEqual(page.under(), [CURSOR.slice(0, 2)]);
    await page.press('skip-presets-btn');
    const sent = await page.start();
    assert.deepEqual([declared(sent), ids(sent), sent.generatedSubagents], [{ subscriptionsConnected: true, skipSubscriptionPresets: true }, ['review-1'], true]);
    assert.deepEqual(declared(at.asked().at(-1)), declared(sent));
});

test('a refusal without the word that helpers can be skipped offers no way without them', async (t) => {
    const at = engine(), page = await atReview(t, at);
    assert.ok(page.shown().includes('skip-presets-btn'), 'beside the row while the host says so');
    at.preview = () => named([program('cursor')], { can_skip: false });
    await page.click('[data-review-again]');
    assert.deepEqual([page.under(), page.shown().includes('skip-presets-btn')], [[CURSOR], false]);
});

test('a refusal that names nobody is said by Start as it came, blames nobody named before, and the way without helpers stands in the foot', async (t) => {
    const at = engine(), page = await atReview(t, at);
    assert.deepEqual(page.under(), [CURSOR]);
    at.preview = () => ({ status: 503, body: { error: 'No.', code: 'daemon_unavailable', detail: 'The agent engine is not running.', can_skip: true, saved: false } });
    await page.press('back-btn');
    await page.press('next-btn');
    assert.deepEqual([page.under(), page.said()], [[], '']);
    assert.equal(await page.start(), undefined);
    assert.equal(page.said(), 'The agent engine is not running.');
    assert.ok(page.shown().includes('skip-presets-btn'));
});

test('the way without helpers that a refused Start offered goes once a list answers again', async (t) => {
    const down = { status: 503, body: { error: 'No.', code: 'daemon_unavailable', detail: 'The agent engine is not running.', can_skip: true, saved: false } };
    const at = engine({ trouble: {}, starts: [down] }), page = await atReview(t, at), offered = () => page.shown().includes('skip-presets-btn');
    assert.equal(offered(), false);
    await page.start();
    assert.deepEqual([page.said(), offered()], ['No. — The agent engine is not running.', true]);
    await page.press('back-btn');
    await page.press('next-btn');  // Review asks for the list anew
    assert.deepEqual([page.step(), offered(), page.said()], ['summary', false, '']);
});

test('a choice whose answer failed is not forgotten: Start asks once more under it before anything is saved', async (t) => {
    const at = engine(), page = await atReview(t, at), answer = at.preview;
    at.preview = () => ({ status: 503, body: { error: 'No.', code: 'daemon_unavailable', detail: 'The engine did not answer.', can_skip: true, saved: false } });
    await page.click('[data-review-without]');
    assert.deepEqual([page.under(), await page.start(), page.said()], [[WITHOUT_CURSOR], undefined, 'The engine did not answer.']);
    at.preview = answer;
    const sent = await page.start();
    assert.deepEqual([declared(sent).skipSubscriptionPresetsFor, ids(sent)], [['cursor'], ['codex', 'claude']]);
});

test('one who lost his mind meanwhile is not offered to go on without a helper: Start leads to where he thinks', async (t) => {
    const at = engine(), page = await atReview(t, at);
    at.signed = ['claude', 'cursor'];  // ChatGPT signed out in another window
    await page.click('[data-review-again]');
    assert.deepEqual(page.under(), [CURSOR.slice(0, 2)]);
    await page.press('next-btn');
    assert.deepEqual([page.step(), page.said(), page.posted.length], ['accounts', 'ChatGPT is not connected here.', 0]);
});

test('while Start is saving nothing is taken back under it', async (t) => {
    const at = engine(), page = await atReview(t, at);
    let land;
    await page.click('[data-review-without]');
    at.starts = [new Promise((done) => { land = () => done({ status: 400, body: { error: 'No.', saved: false } }); })];
    await page.press('next-btn');
    const asked = at.asked().length;
    await page.click('[data-review-back]');
    assert.deepEqual([page.under(), at.asked().length], [[WITHOUT_CURSOR], asked]);
    land();
    await settle();
    await page.click('[data-review-back]');
    assert.deepEqual(page.under(), [CURSOR], 'refused, it can be taken back again');
});

// Start's own refusals.
test('a model that Start no longer finds stands on Review as a refused preview does, and nothing is saved', async (t) => {
    const at = engine({ trouble: {}, starts: [named([program('claude', 'incompatible')])] }), page = await atReview(t, at);
    assert.deepEqual(page.under(), []);
    await page.press('next-btn');
    assert.deepEqual([page.under(), page.said(), page.led(), page.done()], [[['Claude Code does not list a model my helpers need.', 'Try again', 'Go on without Claude Code']],
        'Choose above how to go on.', true, false]);
    await page.press('next-btn');
    assert.equal(page.posted.length, 1, 'not sent again while the row waits for a word');
    await page.click('[data-review-without]');
    assert.deepEqual([ids(await page.start()), page.posted.length, page.done()], [['codex', 'cursor'], 2, true]);
});

test('after such a refusal Try again puts what is listed now into the next Start', async (t) => {
    const at = engine({ trouble: {}, starts: [named([program('claude', 'incompatible')])] }), page = await atReview(t, at);
    await page.press('next-btn');
    at.listed = 'newer';
    await page.click('[data-review-again]');
    assert.deepEqual([page.under(), page.said()], [[], '']);
    const sent = await page.start();
    assert.deepEqual([sent.generatedSubagents, sent.OUROBOROS_SUBAGENTS.items.map((row) => row.route.target_id)], [true, ['codex=codex-newer', 'claude=claude-newer', 'cursor=cursor-newer']]);
});

test('a list that moved while Start ran is asked for by the page itself and shown; the host\'s own sentence is never said', async (t) => {
    const refused = (error) => ({ status: 400, body: { error, code: 'invalid_onboarding_settings', saved: false } });
    const stale = refused('The generated list changed. Run Preview without OUROBOROS_SUBAGENTS and send the displayed list to Start.');
    const at = engine({ trouble: {}, starts: [stale, refused('The spending limit must be a number.')] }), page = await atReview(t, at), before = at.asked().length;
    at.signed = ['codex', 'claude'];  // Cursor signed out meanwhile
    await page.press('next-btn');
    assert.deepEqual([page.said(), at.asked().length, page.posted.length], ['My helpers changed while I was starting. Look once more, then start.', before + 1, 1]);
    await page.press('next-btn');
    assert.deepEqual([ids(page.posted[1]), page.said()], [['codex', 'claude'], 'The spending limit must be a number.'], 'the same list again: the refusal was about something else');
    await page.press('next-btn');
    assert.deepEqual([page.posted.length, page.done()], [3, true]);
});

test('a Main the host finds no access for leads to the first step, which says so', async (t) => {
    const detail = 'Main (OUROBOROS_MODEL) has no access in this setup.';
    const refused = { status: 503, body: { error: 'Choose a Main model with access. Nothing was saved.', code: 'main_without_access', detail, can_skip: false, saved: false } };
    const at = engine({ trouble: {}, starts: [refused] }), page = await atReview(t, at);
    await page.press('next-btn');
    assert.deepEqual([page.step(), page.said()], ['accounts', 'ChatGPT is not connected here.']);
    at.preview = () => refused;
    await page.press('skip-btn');
    assert.equal(page.step(), 'summary');
    await page.press('next-btn');
    assert.deepEqual([page.step(), page.said(), page.posted.length], ['accounts', 'ChatGPT is not connected here.', 1]);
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
    assert.deepEqual(sent.OUROBOROS_SUBAGENTS.items.map((row) => row.subagent_id), at.preview(last).body.available_subagents.items.map((row) => row.subagent_id));
}
const EVERYBODY = { subscriptionsConnected: true, skipSubscriptionPresets: false };

for (const [what, leave, expected, list] of [
    ['every helper', (page) => page.press('skip-presets-btn'), { ...EVERYBODY, skipSubscriptionPresets: true }, ['review-1']],
    ['one program', (page) => page.click('[data-review-without]'), { ...EVERYBODY, skipSubscriptionPresetsFor: ['cursor'] }, ['codex', 'claude']]]) {
    test(`${what} left out, then another way to think: a new start for the helpers in both requests`, async (t) => {
        const at = engine(), page = await atReview(t, at);
        await leave(page);
        await key(page);
        assert.deepEqual(page.under(), [CURSOR], 'it still lists nothing: the person sees it and says so once more');
        at.trouble = {};
        await page.click('[data-review-again]');
        await startAgrees(page, at, EVERYBODY, ['codex', 'claude', 'cursor']);
    });

    test(`${what} left out and taken back: both requests are with everybody`, async (t) => {
        const at = engine(), page = await atReview(t, at);
        await leave(page);
        at.trouble = {};
        await page.click('[data-review-back]');
        assert.deepEqual(page.under(), []);
        await startAgrees(page, at, EVERYBODY, ['codex', 'claude', 'cursor']);
    });

    test(`${what} left out, then another model of the same plan: it stays left out in both requests`, async (t) => {
        const at = engine({ models: [...LIST, model('gpt-other')] }), page = await atReview(t, at);
        await leave(page);
        await page.env.think({ kind: 'subscription', source: 'codex', name: 'ChatGPT', model: 'claudexor::codex=gpt-other' });
        await settle();
        assert.equal(page.env.draft().OUROBOROS_MODEL, 'claudexor::codex=gpt-other');
        assert.match(page.under()[0][0], /^I start without (helpers\. My work is checked by gpt-other\.|Cursor\.)/);
        await startAgrees(page, at, expected, list);
    });
}

test('saved helpers read anew begin with everybody again', async (t) => {
    const moved = { status: 409, body: { error: 'Changed.', code: 'settings_changed_elsewhere', saved: false } };
    const at = engine({ starts: [moved] }), page = await atReview(t, at);
    await page.click('[data-review-without]');
    await page.press('next-btn');
    await page.press('reload-agents-btn');
    assert.deepEqual([page.under(), page.said(), declared(at.asked().at(-1))], [[CURSOR], 'Choose above how to go on.', EVERYBODY]);
});

test('the plan that thinks may be left out as a helper: nothing is asked of the engine then, and Main checks the work', async (t) => {
    const at = engine({ signed: ['codex'], trouble: { codex: 'incompatible' } }), page = await atReview(t, at);
    assert.deepEqual(page.under(), [['ChatGPT does not list a model my helpers need.', 'Try again', 'Go on without ChatGPT as a helper']]);
    await page.click('[data-review-without]');
    await startAgrees(page, at, { subscriptionsConnected: false, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['codex'] }, ['review-1']);
});

test('the plan that thinks left out beside another program is held by name: nobody is asked to propose from it', async (t) => {
    const at = engine({ signed: ['codex', 'claude'], trouble: { codex: 'incompatible' } }), page = await atReview(t, at);
    await page.click('[data-review-without]');
    assert.deepEqual([at.asked().at(-1).OUROBOROS_MODEL, declared(at.asked().at(-1)).subscriptionsConnected], [PLAN, true]);
    await startAgrees(page, at, { ...EVERYBODY, skipSubscriptionPresetsFor: ['codex'] }, ['claude']);
    assert.equal(page.posted[0].OUROBOROS_MODEL, PLAN);
});

test('a key signed in to a program asks for no helper of a subscription: without the other one nothing is asked of the engine', async (t) => {
    const at = engine({ signed: [account('claude', { profile: { credential_kind: 'api_key' } }), 'cursor'] }), page = await open(t, at, { bodies: { summary: createSummaryStep },
        state: { openrouterKey: '***set***', mainModel: BOOTSTRAP.modelDefaults.openrouter.main } });
    at.preview = ({ subscriptionsConnected, skipSubscriptionPresetsFor: left = [], OUROBOROS_MODEL: main }) => (subscriptionsConnected && !left.includes('cursor') ? named([program('cursor')])
        : { body: { source: 'onboarding_default', diagnostics: [], model_settings: {}, available_subagents: { enabled: true, items: [onMain(main)] } } });
    await page.later(500);
    await page.press('skip-btn');
    assert.deepEqual([page.env.state.agentsConnected, at.asked().at(-1).subscriptionsConnected], [['claude', 'cursor'], true]);
    await page.click('[data-review-without]');
    await page.press('next-btn');
    assert.deepEqual([declared(page.posted[0]), ids(page.posted[0])], [{ subscriptionsConnected: false, skipSubscriptionPresets: false, skipSubscriptionPresetsFor: ['cursor'] }, ['review-1']]);
});

test('a list the operator gave this launch goes to Start as it is, and not as the host\'s own proposal', async (t) => {
    const at = engine({ trouble: {}, source: 'configured_by_owner' }), page = await atReview(t, at), sent = await page.start();
    assert.deepEqual([ids(sent), 'generatedSubagents' in sent], [['codex', 'claude', 'cursor'], false]);
});

test('the sentences are translated around the programs\' names, which nobody is asked to translate', () => {
    const programs = [program('cursor'), program('agy', 'unreadable'), program('claude', 'incompatible')];
    const drawn = (agents) => () => createSummaryStep({ contract: BOOTSTRAP.contract, state: { agentsConnected: [] }, limitsRows: () => [],
        reads: () => ({ thinks: null, draft: {}, catalog: { items: [onMain(PLAN)] }, agents: { snapshot: null, refusal: null, without: { skip: false, leftOut: [] }, asking: false, ready: true, ...agents } }) }).html();
    for (const agents of [{ refusal: { programs, canExclude: true, detail: 'The engine listed no models for cursor.' } }, { without: { skip: false, leftOut: ['cursor'] } }, { without: { skip: true, leftOut: [] } }]) {
        const { asked, page } = overlaid(drawn(agents));
        assert.deepEqual(asked.filter((key) => /Cursor|Antigravity|Claude|gpt-test/.test(key)), []);
        assert.ok(asked.some((key) => key.includes('{names}')) && /Cursor|gpt-test/.test(page.textContent));
    }
});

test('on the first step the helper\'s own row says it, with no press but the ones it has', async (t) => {
    const at = engine(), page = await atReview(t, at), row = (harness) => page.one(`[data-agent-family="${harness}"]`), end = (harness) => words(row(harness).querySelector('.signin-ready'));
    await page.rail('accounts');
    assert.deepEqual([end('cursor'), end('claude')], ['No models listed', 'Signed in']);
    assert.equal(row('cursor').querySelectorAll('button').length, 0);
    await page.press('skip-btn');
    await page.click('[data-review-without]');
    await page.rail('accounts');
    assert.equal(end('cursor'), 'Left out');
});

for (const [source, sent] of [['onboarding_default', ['codex', 'claude']], ['configured_by_owner', undefined]]) {
    test(`set up before, a program is left out: ${sent ? 'an install that saved no list gets the one without it' : 'a saved list stays as it is'}`, async (t) => {
        const at = engine({ source }), page = await open(t, at, { fresh: false, state: { openrouterKey: '***set***', mainModel: 'z-ai/glm-5.3', automaticModels: ['safetyModel'] },
            bootstrap: { consciousnessOffer: { offered: false, enabled: true } }, bodies: { summary: createSummaryStep } });
        await page.later(500);
        await page.press('skip-btn');
        assert.equal(page.one('.review-ways'), null, 'nothing about its helpers was asked here');
        await page.rail('accounts');
        await page.click('[data-turn="home"]');
        await page.click('[data-sign-in="codex"]');
        await page.press('skip-btn');
        await page.click('[data-review-without]');
        assert.equal(words(page.one('[data-review-left]').querySelector('span')), sent ? WITHOUT_CURSOR[0] : 'My saved helpers stay as they are.');
        await page.press('next-btn');
        const [body] = page.posted;
        assert.deepEqual([body.OUROBOROS_SUBAGENTS?.items.map((row) => row.subagent_id), body.skipSubscriptionPresetsFor], [sent, ['cursor']]);
    });
}
