// The Review step of first-run setup: six quiet rows, each with its Change, and under them a way out of a refused
// Start only while it is needed. The bodies are the product's own; what the wizard has read is given.
import assert from 'node:assert/strict';
import test from 'node:test';

import { WITH_HELPERS } from '../modules/onboarding_agents_step.js';
import { createLimitsStep } from '../modules/onboarding_limits.js';
import { createStarterSkillsStep } from '../modules/onboarding_starter_skills.js';
import { createSummaryStep } from '../modules/onboarding_summary.js';
import { installCardDom } from './helpers/card_dom.js';
import { BOOTSTRAP, settle, signedIn } from './helpers/setup_page.js';

const PLAN = { kind: 'subscription', source: 'codex', name: 'ChatGPT', state: 'ready', error: '', before: null };
const reviewer = (id, target_id, more = {}) => ({ subagent_id: id, enabled: true, review_eligible: true, effort: 'high', route: { kind: 'api_model', target_id }, ...more });
const helper = (harness, more = {}) => ({ subagent_id: harness, route: { kind: 'agent_session', target_id: `${harness}=${harness}-model` }, ...more });
const listOf = (...harnesses) => ({ enabled: true, items: [...harnesses.map((harness) => helper(harness)), reviewer('review-1', 'claudexor::codex=gpt-test')] });
const ROSTER = listOf();

/** Review on a page of its own. `read` is what the wizard has read; `refused` what the last Start answered. */
function reviewOf(t, { read = {}, agents = {}, state = {}, refused = null, said = {}, bootstrap = BOOTSTRAP } = {}) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const body = dom.doc.createElement('div'), went = [], pressed = [];
    dom.doc.body.append(body);
    const facts = { thinks: PLAN, quota: true, api: false, catalog: ROSTER, draft: {}, ...read,
        agents: { snapshot: null, catalogKnown: false, previewError: '', unchecked: false, question: null, without: WITH_HELPERS, asking: false, ready: true, ...agents } };
    const env = { bootstrap, contract: BOOTSTRAP.contract, state: { agentsConnected: ['codex'], runtimeMode: 'advanced', ...state }, facts: () => facts, localSlot: () => false, edited() {} };
    const answer = { failure: refused };
    const step = createSummaryStep({ ...env, reads: env.facts, limitsRows: createLimitsStep(env).summaryRows, go: (id) => went.push(id), keySaid: (key) => said[key] || '', failure: () => answer.failure,
        recover: { allowNoReviewers(on) { env.state.allowNoReviewers = on; answer.failure = null; pressed.push(on); }, mainAtDefaultSpeed: () => pressed.push('speed'),
            askAgain: () => pressed.push('again'), goWithout: (change) => pressed.push(change) } });
    body.innerHTML = step.html();
    step.bind(body);
    return { step, body, went, pressed, facts, answer, state: env.state,
        rows: () => body.querySelectorAll('.review-row').map((row) => [row.querySelector('.review-row-title').textContent,
            row.querySelector('b').textContent, row.querySelector('small')?.textContent || '']) };
}

test('each choice is one row in the order of the steps, with what holds it, and its Change goes to its step', (t) => {
    const page = reviewOf(t, { read: { catalog: listOf('codex', 'cursor', 'claude') } });
    assert.deepEqual(page.rows(), [['Sign-in', 'ChatGPT', 'helpers: Cursor, Claude Code'], ['Access', 'Advanced', 'Also my own skills and outer code'],
        ['Consciousness', 'On', 'I find work myself while you’re away. Your ChatGPT plan is the limit.'], ['Spending limit', '$200 a month', 'Only for paid keys, if you add one']]);
    page.body.querySelectorAll('[data-review-change]').forEach((button) => button.click());
    assert.deepEqual(page.went, ['accounts', 'budget', 'budget', 'budget']);
    assert.ok(page.body.querySelector('[data-starter-skills="row"]'), 'the skills step paints its own rows between');
    assert.deepEqual(page.body.querySelectorAll('.review-out').map((part) => part.innerHTML), ['', ''], 'nothing over the rows and nothing under them while nothing is wrong');
    assert.doesNotMatch(page.body.innerHTML, /model-source-mark|setup-language/, 'words, no logos, and the language has its chip');
});

test('the sign-in row says what is known of the way: ChatGPT as a helper, the way before, a key not answered yet', (t) => {
    const key = { ...PLAN, kind: 'key', source: 'openrouter', name: 'OpenRouter' };
    const page = reviewOf(t, { read: { thinks: { ...key, before: { name: 'ChatGPT' } }, catalog: listOf('codex') }, state: { openrouterKey: 'sk-or-x' }, said: { openrouterKey: 'Could not reach OpenRouter.' } });
    assert.deepEqual(page.rows()[0], ['Sign-in', 'OpenRouter', 'Could not reach OpenRouter. · before: ChatGPT · helpers: ChatGPT']);
    page.facts.thinks = { ...key, state: 'failed', error: 'OpenRouter is not connected here.' };
    page.step.refresh(page.body);
    assert.match(page.rows()[0][2], /^OpenRouter is not connected here\./);
});

test('the sign-in row names who is saved as a helper: the programs of the list Start would save, and nobody while there is none', (t) => {
    // Claude Code is signed in with an API key, so the host made no helper of it.
    const page = reviewOf(t, { read: { catalog: listOf('codex', 'cursor', 'agy') }, state: { agentsConnected: ['codex', 'cursor', 'agy', 'claude'] } });
    const helpers = (agents, catalog = page.facts.catalog) => { page.facts.agents = { ...page.facts.agents, question: null, previewError: '', unchecked: false, without: WITH_HELPERS, ...agents }; page.facts.catalog = catalog; page.step.refresh(page.body); return page.rows()[0][2]; };
    assert.equal(helpers({}), 'helpers: Cursor, Antigravity');
    assert.equal(helpers({ without: { skip: false, leftOut: ['cursor'] } }), 'helpers: Antigravity');
    for (const none of [{ without: { skip: true, leftOut: ['cursor', 'agy'] } }, { previewError: 'The agent engine is not running.' }, { question: question(['cursor', 'empty']) }]) assert.equal(helpers(none), '');
    assert.equal(helpers({ previewError: 'The agent engine is not running.', unchecked: true }), 'accounts not checked', 'no word is made of a read that did not come');
    assert.equal(helpers({}, { enabled: true, items: [helper('cursor', { enabled: false }), helper('agy')] }), 'helpers: Antigravity');
    assert.equal(helpers({}, { ...listOf('cursor'), enabled: false }), '');
});

test('a late read rewrites only the row whose words moved', (t) => {
    const page = reviewOf(t);
    const [signin, access] = page.body.querySelectorAll('.review-row');
    page.step.refresh(page.body);
    assert.equal(page.body.querySelectorAll('.review-row')[0], signin);
    page.facts.thinks = { ...PLAN, name: 'Claude Code', source: 'claude' };
    page.step.refresh(page.body);
    assert.notEqual(page.body.querySelectorAll('.review-row')[0], signin);
    assert.equal(page.rows()[0][1], 'Claude Code');
    assert.ok(access);
});

test('a list that leaves nobody to review asks once, for that list alone', (t) => {
    const page = reviewOf(t);
    const box = () => page.body.querySelector('[data-review-alone]');
    assert.equal(box(), null);
    page.answer.failure = { code: 'empty_review_pool', text: 'no reviewers marked' };
    page.step.refresh(page.body);
    box().checked = true;
    box().dispatch('change');
    page.step.refresh(page.body);
    assert.deepEqual([page.pressed, box().hasAttribute('checked')], [[true], true], 'the answer stands while Start is pressed again');
    page.facts.catalog = { enabled: true, items: [] };  // another list
    page.step.refresh(page.body);
    assert.deepEqual([page.pressed, box()], [[true, false], null]);
});

test('Main that was on Ultrafast and moved elsewhere may take the default speed; no other refusal offers it', (t) => {
    const page = reviewOf(t, { refused: { code: 'invalid_onboarding_settings', text: 'Confirm Ultrafast for this model and account in Settings → Models, or choose Standard or Default for Main first.' } });
    page.body.querySelector('[data-review-speed]').click();
    assert.deepEqual(page.pressed, ['speed']);
    page.answer.failure = { code: 'invalid_onboarding_settings', text: 'Total budget must be a number.' };
    page.step.refresh(page.body);
    assert.equal(page.body.querySelector('[data-review-speed]'), null);
});

const question = (...programs) => ({ programs: programs.map(([harness, reason]) => ({ harness, reason, detail: `The engine listed no models for ${harness}.` })), detail: 'The engine listed no models for cursor.',
    way: { names: programs.map(([harness]) => harness), change: { leftOut: programs.map(([harness]) => harness) } } });
const words = (node) => node.textContent.replace(/\s+/g, ' ').trim();
/** What stands over the rows, in reading order: the words, then each press. */
const over = (page) => page.body.querySelectorAll('.review-ways').map((row) => [words(row.querySelector('span[data-i18n-fmt="review"]') || row), ...row.querySelectorAll('button').map(words)]);

test('a program that lists no models is asked about over the rows, Try again first and one way on; the host\'s words wait folded', (t) => {
    const page = reviewOf(t, { agents: { question: question(['cursor', 'empty']) } });
    const order = page.body.querySelectorAll('[data-review-part], .step-copy').map((node) => node.dataset.reviewPart || 'copy');
    assert.deepEqual(order, ['copy', 'ask', 'above', 'below', 'out'], 'what waits for the person comes before what is settled');
    assert.deepEqual(over(page), [['Cursor listed no models.', 'Try again', 'Go on without Cursor']]);
    const details = page.body.querySelector('details');
    assert.deepEqual([details.hasAttribute('open'), words(details.querySelector('pre')), details.querySelector('pre').hasAttribute('data-i18n-server')], [false, 'The engine listed no models for cursor.', true]);
    page.body.querySelector('[data-review-again]').click();
    page.body.querySelector('[data-review-without]').click();
    assert.deepEqual(page.pressed, ['again', { leftOut: ['cursor'] }]);
    page.facts.agents = { ...page.facts.agents, asking: true };
    page.step.refresh(page.body);
    assert.deepEqual(over(page), [['Cursor listed no models.']], 'nobody is left out while the answer is out');
    assert.equal(words(page.body.querySelector('.signin-wait')), 'Asking again');
});

test('each cause is said once, in the order of the names in the press; a refusal that names nobody has words of its own, and no way where the host offers none', (t) => {
    const named = question(['cursor', 'empty'], ['agy', 'empty'], ['claude', 'unreadable'], ['codex', 'incompatible']);
    const page = reviewOf(t, { read: { thinks: { ...PLAN, kind: 'key', source: 'openrouter', name: 'OpenRouter' } }, state: { agentsConnected: ['claude', 'cursor'] }, agents: { question: named } });
    const now = (agents) => { page.facts.agents = { ...page.facts.agents, ...agents }; page.step.refresh(page.body); return over(page); };
    assert.deepEqual(over(page), [['Cursor and Antigravity listed no models. I could not read the models of Claude Code. ChatGPT does not list a model my helpers need.',
        'Try again', 'Go on without Cursor, Antigravity, Claude Code and ChatGPT']]);
    assert.deepEqual(now({ question: { ...question(['cursor', 'empty']), way: null }, without: { skip: false, leftOut: ['claude'] }, ready: false, previewError: 'No.' }), [['Cursor listed no models.', 'Try again'],
        ['I start without Claude Code. It stays signed in; you can add it later in Settings › Agents. I could not choose who checks my work yet.', 'Take it back']]);
    assert.deepEqual(now({ question: { programs: [], detail: 'The agent engine is not running.', way: { names: ['cursor'], change: { skip: true, leftOut: ['cursor'] } } }, without: WITH_HELPERS }),
        [['I could not get my helpers ready.', 'Try again', 'Go on without Cursor']]);
    page.body.querySelector('[data-review-without]').click();
    assert.deepEqual(page.pressed, [{ skip: true, leftOut: ['cursor'] }]);
});

test('the plan that thinks goes on thinking: only its helper is left out, and the words say so', (t) => {
    const page = reviewOf(t, { agents: { question: question(['codex', 'incompatible']) } });
    assert.deepEqual(over(page), [['ChatGPT does not list a model my helpers need.', 'Try again', 'Go on without ChatGPT as a helper']]);
    page.facts.agents = { ...page.facts.agents, question: null, without: { skip: false, leftOut: ['codex'] } };
    page.step.refresh(page.body);
    assert.match(over(page)[0][0], /^I start without ChatGPT as a helper\. It stays signed in;/);
});

test('what is left out is said with who checks the work, only from the answer Start would save, and is taken back whole', (t) => {
    const page = reviewOf(t, { state: { agentsConnected: ['codex', 'cursor', 'claude'] }, agents: { without: { skip: true, leftOut: ['cursor', 'claude'] }, asking: true, ready: false } });
    const LEFT = 'I start without Cursor and Claude Code. They stay signed in; you can add them later in Settings › Agents.';
    assert.deepEqual(over(page), [[LEFT, 'Take it back']], 'the list of before is no answer');
    assert.equal(words(page.body.querySelector('.signin-wait')), 'Choosing who checks my work');
    const say = (agents, catalog = page.facts.catalog) => { page.facts.agents = { ...page.facts.agents, ...agents }; page.facts.catalog = catalog; page.step.refresh(page.body); return over(page)[0][0]; };
    assert.equal(say({ asking: false, previewError: 'No answer.' }), `${LEFT} I could not choose who checks my work yet.`);
    assert.equal(say({ previewError: '', ready: true }), `${LEFT} My work is checked by gpt-test.`);
    const panel = ['google/gemini-4-hydrogen', 'openai/gpt-6.1-sol', 'anthropic/claude-opus-5.5'].map((model, index) => reviewer(`review-${index + 1}`, model));
    assert.equal(say({}, { enabled: true, items: panel }), `${LEFT} My work is checked by gemini-4-hydrogen, gpt-6.1-sol and claude-opus-5.5.`);
    assert.equal(say({}, { enabled: true, items: [] }), `${LEFT} My main model checks its own work.`);
    assert.match(say({ without: { skip: false, leftOut: ['cursor'] } }, listOf('codex', 'claude')), /^I start without Cursor\. It stays .+ My work is checked by gpt-test\.$/, 'a named omission says it too');
    page.state.agentsConnected = [];  // no read says so now
    assert.match(say({}), /^I start without Cursor\. You can add it later in Settings › Agents\. My/);
    page.state.saving = true;
    page.step.refresh(page.body);
    assert.ok(page.body.querySelector('[data-review-back]').disabled, 'nothing is taken back under a save');
    page.state.saving = false;
    page.step.refresh(page.body);
    page.body.querySelector('[data-review-back]').click();
    assert.deepEqual(page.pressed, [WITH_HELPERS]);
});

test('a press that is gone leaves the focus to the words that stand there now; one that stays keeps it', (t) => {
    const page = reviewOf(t, { agents: { question: question(['cursor', 'empty']) } });
    const at = (selector) => page.body.ownerDocument.activeElement === page.body.querySelector(selector), ask = '[data-review-part="ask"]';
    const now = (agents) => { page.facts.agents = { ...page.facts.agents, ...agents }; page.step.refresh(page.body); };
    page.body.querySelector('[data-review-again]').focus();
    now({ asking: true });
    assert.ok(at(ask));
    now({ asking: false });
    page.body.querySelector('[data-review-without]').focus();
    now({ question: question(['cursor', 'unreadable']) });
    assert.ok(at('[data-review-without]'));
    page.body.scrollTop = 200;
    page.step.lead(page.body);
    assert.deepEqual([at(ask), page.body.scrollTop], [true, 0], 'the eye goes there too');
    now({ question: null });
    assert.ok(at('.step-title') && page.body.querySelector('.step-title').getAttribute('tabindex') === '-1', 'nothing waits any more');
});

test('taken back, what was left out is asked about where it stood: the place and the focus stay until the question returns', (t) => {
    const page = reviewOf(t, { agents: { without: { skip: false, leftOut: ['cursor'] } } }), ask = page.body.querySelector('[data-review-part="ask"]');
    const now = (agents) => { page.facts.agents = { ...page.facts.agents, ...agents }; page.step.refresh(page.body); return [over(page), page.body.ownerDocument.activeElement === ask]; };
    page.body.querySelector('[data-review-back]').focus();
    assert.deepEqual(now({ without: WITH_HELPERS, asking: true, ready: false }), [[['Asking again']], true]);
    assert.deepEqual(now({ asking: false, question: question(['cursor', 'empty']) }), [[['Cursor listed no models.', 'Try again', 'Go on without Cursor']], true]);
    assert.equal(ask.getAttribute('aria-live'), 'polite', 'and each of these words is heard');
    page.facts.agents.question = null;
    page.body.innerHTML = page.step.html();
    assert.deepEqual(now({ asking: true })[0], [], 'an answer that is only awaited is no question');
});

test('Details come into sight when they are opened, and only then', (t) => {
    const page = reviewOf(t, { agents: { question: question(['cursor', 'empty']) } }), details = page.body.querySelector('details'), seen = [];
    details.scrollIntoView = (how) => seen.push(how);
    for (const open of [true, false]) { details.open = open; details.dispatch('toggle'); }
    assert.deepEqual(seen, [{ block: 'nearest' }]);
});

test('a new install is told who writes first; one in use owes no first conversation', (t) => {
    const copy = (offered) => reviewOf(t, { bootstrap: { ...BOOTSTRAP, consciousnessOffer: { ...BOOTSTRAP.consciousnessOffer, offered } } }).body.querySelector('.step-copy').textContent;
    assert.deepEqual([copy(true), copy(false)], ['Change any line, or start. I’ll write to you first.', 'Change any line, or start.']);
});

test('a kind whose key is served by other companies says so once more before Start', (t) => {
    const note = BOOTSTRAP.contract.providerFields.find((field) => field.settingKey === 'AIMLAPI_API_KEY').note;
    const page = reviewOf(t, { read: { draft: { AIMLAPI_API_KEY: 'key' } } });
    assert.equal(page.body.querySelector('[data-routing-notice]').textContent, note);
    page.facts.draft = {};
    page.step.refresh(page.body);
    assert.equal(page.body.querySelector('[data-routing-notice]'), null);
});

test('through the core with every body its own: six rows, and Telegram\'s Change opens its card', async (t) => {
    const card = { skill: 'telegram', title: 'Phone via Telegram', token: 'botToken', steps: [{ text: 'Paste it here' }], pairing: { link: 'https://t.me/{username}?start={code}' } };
    const list = { groups: [{ category: 'builtin', label: 'Built in', items: [{ id: 'b/telegram', name: 'telegram', title: 'Telegram', recommended: true, builtin: true, connection: card, needs: '' },
        { id: 'b/council', name: 'council', title: 'Council', recommended: true, builtin: true, needs: '' }] }], hub_rows: [], sources: [] };
    const shown = await signedIn({ server: (call) => (call === 'GET /api/onboarding/starter-skills' ? { body: list } : undefined),
        bodies: { limits: createLimitsStep, summary: createSummaryStep, skills: createStarterSkillsStep } });
    t.after(() => shown.close());
    assert.equal(shown.fact('skills'), '2 of 2 on');
    await shown.press('skip-btn');
    const rows = () => shown.root.querySelectorAll('.review-row').map((row) => row.querySelector('.review-row-title').textContent + ': ' + row.querySelector('b').textContent);
    assert.deepEqual(rows(), ['Sign-in: OpenRouter', 'Skills: 2 of 2 on', 'Telegram: Not connected', 'Access: Advanced', 'Consciousness: Up to $15 a day', 'Spending limit: $200 a month']);
    shown.root.querySelector('[data-starter-change="card"]').click();
    await settle();
    assert.equal(shown.step(), 'skills');
    assert.equal(shown.root.querySelector('[data-connection-toggle]').getAttribute('aria-expanded'), 'true');
    assert.ok(shown.root.querySelector('[data-starter-show]'), 'the list waits folded under the open card');
});
