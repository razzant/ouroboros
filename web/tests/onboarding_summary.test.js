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
const ROSTER = { enabled: true, items: [reviewer('review-1', 'claudexor::codex=gpt-test')] };

/** Review on a page of its own. `read` is what the wizard has read; `refused` what the last Start answered. */
function reviewOf(t, { read = {}, agents = {}, state = {}, refused = null, said = {}, bootstrap = BOOTSTRAP } = {}) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const body = dom.doc.createElement('div'), went = [], pressed = [];
    Object.getPrototypeOf(body).getBoundingClientRect ??= () => ({ top: 0, bottom: 0, left: 0, right: 0 });
    dom.doc.body.append(body);
    const facts = { thinks: PLAN, quota: true, api: false, catalog: ROSTER, draft: {}, ...read,
        agents: { snapshot: null, catalogKnown: false, previewError: '', refusal: null, without: WITH_HELPERS, asking: false, ready: true, ...agents } };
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
    const page = reviewOf(t, { state: { agentsConnected: ['codex', 'cursor', 'claude'] } });
    assert.deepEqual(page.rows(), [['Sign-in', 'ChatGPT', 'helpers: Cursor, Claude Code'], ['Access', 'Advanced', 'Also my own skills and outer code'],
        ['Consciousness', 'On', 'I find work myself while you’re away. Your ChatGPT plan is the limit.'], ['Spending limit', '$200 a month', 'Only for paid keys, if you add one']]);
    page.body.querySelectorAll('[data-review-change]').forEach((button) => button.click());
    assert.deepEqual(page.went, ['accounts', 'budget', 'budget', 'budget']);
    assert.ok(page.body.querySelector('[data-starter-skills="row"]'), 'the skills step paints its own rows between');
    assert.equal(page.body.querySelector('[data-review-part="out"]').textContent.trim(), '', 'nothing under the rows while nothing is wrong');
    assert.doesNotMatch(page.body.innerHTML, /model-source-mark|setup-language/, 'words, no logos, and the language has its chip');
});

test('the sign-in row says what is known of the way: ChatGPT as a helper, the way before, a key not answered yet', (t) => {
    const key = { ...PLAN, kind: 'key', source: 'openrouter', name: 'OpenRouter' };
    const page = reviewOf(t, { read: { thinks: { ...key, before: { name: 'ChatGPT' } } }, state: { openrouterKey: 'sk-or-x' }, said: { openrouterKey: 'Could not reach OpenRouter.' } });
    assert.deepEqual(page.rows()[0], ['Sign-in', 'OpenRouter', 'Could not reach OpenRouter. · before: ChatGPT · helpers: ChatGPT']);
    page.facts.thinks = { ...key, state: 'failed', error: 'OpenRouter is not connected here.' };
    page.step.refresh(page.body);
    assert.match(page.rows()[0][2], /^OpenRouter is not connected here\./);
});

test('a program left out is no helper in the sign-in row either', (t) => {
    const page = reviewOf(t, { state: { agentsConnected: ['codex', 'cursor', 'claude'] }, agents: { without: { skip: false, leftOut: ['cursor'] } } });
    assert.equal(page.rows()[0][2], 'helpers: Claude Code');
    page.facts.agents = { ...page.facts.agents, without: { skip: true, leftOut: [] } };
    page.step.refresh(page.body);
    assert.equal(page.rows()[0][2], '');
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

const refusal = (...programs) => ({ programs: programs.map(([harness, reason]) => ({ harness, reason, detail: `The engine listed no models for ${harness}.` })), canExclude: true, canSkip: true, detail: 'The engine listed no models for cursor.' });
const words = (node) => node.textContent.replace(/\s+/g, ' ').trim();
/** What stands under the rows, in reading order: the words, then each press. */
const under = (page) => page.body.querySelectorAll('.review-ways').map((row) => [words(row.querySelector('span')), ...row.querySelectorAll('button').map(words)]);

test('a program that lists no models is named with its cause and the ways on, Try again first; the host\'s words wait folded', (t) => {
    const page = reviewOf(t, { agents: { refusal: refusal(['cursor', 'empty']) } });
    assert.deepEqual(under(page), [['Cursor listed no models.', 'Try again', 'Go on without Cursor']]);
    const details = page.body.querySelector('details');
    assert.deepEqual([details.hasAttribute('open'), words(details.querySelector('pre')), details.querySelector('pre').hasAttribute('data-i18n-server')], [false, 'The engine listed no models for cursor.', true]);
    page.body.querySelector('[data-review-again]').click();
    page.body.querySelector('[data-review-without]').click();
    assert.deepEqual(page.pressed, ['again', { leftOut: ['cursor'] }]);
    page.facts.agents = { ...page.facts.agents, asking: true };
    page.step.refresh(page.body);
    assert.deepEqual(under(page), [['Cursor listed no models.']], 'nobody is left out while the answer is out');
    assert.equal(words(page.body.querySelector('.signin-wait')), 'Asking again');
});

test('two causes at once are said once each, a program left out before stays left out, and an answer without the others offers no way on by name', (t) => {
    const named = refusal(['claude', 'unreadable'], ['cursor', 'empty'], ['agy', 'empty'], ['codex', 'incompatible']);
    const page = reviewOf(t, { read: { thinks: { ...PLAN, kind: 'key', source: 'openrouter', name: 'OpenRouter' } }, agents: { refusal: named } });
    assert.deepEqual(under(page), [['Cursor, Antigravity listed no models. I could not read the models of Claude Code. ChatGPT does not list a model my helpers need.',
        'Try again', 'Go on without Claude Code, Cursor, Antigravity, ChatGPT']]);
    page.facts.agents = { ...page.facts.agents, refusal: { ...refusal(['cursor', 'empty']), canExclude: false }, without: { skip: false, leftOut: ['claude'] } };
    page.step.refresh(page.body);
    assert.deepEqual(under(page), [['Cursor listed no models.', 'Try again'], ['I start without Claude Code. It stays signed in; you can add it later in Settings › Agents.', 'Take it back']]);
    page.facts.agents.refusal = refusal(['cursor', 'empty']);
    page.step.refresh(page.body);
    page.body.querySelector('[data-review-without]').click();
    page.facts.agents = { ...page.facts.agents, refusal: null, without: { skip: false, leftOut: ['claude', 'cursor'] } };
    page.step.refresh(page.body);
    assert.deepEqual(under(page), [['I start without Claude Code, Cursor. They stay signed in; you can add them later in Settings › Agents.', 'Take it back']]);
    page.body.querySelector('[data-review-back]').click();
    assert.deepEqual(page.pressed, [{ leftOut: ['claude', 'cursor'] }, { leftOut: [] }]);
});

test('the plan that thinks goes on thinking: only its helper is left out, and the words say so', (t) => {
    const page = reviewOf(t, { agents: { refusal: refusal(['codex', 'incompatible']) } });
    assert.deepEqual(under(page), [['ChatGPT does not list a model my helpers need.', 'Try again', 'Go on without ChatGPT as a helper']]);
    page.facts.agents = { ...page.facts.agents, refusal: null, without: { skip: false, leftOut: ['codex'] } };
    page.step.refresh(page.body);
    assert.match(under(page)[0][0], /^I start without ChatGPT as a helper\. It stays signed in;/);
});

test('going on without helpers names who checks the work only from the answer Start would save, and can be taken back', (t) => {
    const page = reviewOf(t, { agents: { without: { skip: true, leftOut: ['cursor'] }, asking: true, ready: false } });
    assert.deepEqual(under(page), [['I start without helpers.', 'Take it back']], 'the list of before is no answer');
    assert.equal(words(page.body.querySelector('.signin-wait')), 'Choosing who checks my work');
    const say = (agents, catalog = page.facts.catalog) => { page.facts.agents = { ...page.facts.agents, ...agents }; page.facts.catalog = catalog; page.step.refresh(page.body); return under(page)[0][0]; };
    assert.equal(say({ asking: false, previewError: 'No answer.' }), 'I start without helpers. I could not choose who checks my work yet.');
    assert.equal(say({ previewError: '', ready: true }), 'I start without helpers. My work is checked by gpt-test. Start Ouroboros saves this.');
    const panel = ['google/gemini-4-hydrogen', 'openai/gpt-6.1-sol', 'anthropic/claude-opus-5.5'].map((model, index) => reviewer(`review-${index + 1}`, model));
    assert.equal(say({}, { enabled: true, items: panel }), 'I start without helpers. My work is checked by gemini-4-hydrogen, gpt-6.1-sol, claude-opus-5.5. Start Ouroboros saves this.');
    assert.match(say({}, { enabled: true, items: [] }), /My main model checks its own work\./);
    page.body.querySelector('[data-review-back]').click();
    assert.deepEqual(page.pressed, [{ skip: false }], 'the program left out before it stays left out');
});

test('a press that is gone leaves the focus to the words that stand there now; one that stays keeps it', (t) => {
    const page = reviewOf(t, { agents: { refusal: refusal(['cursor', 'empty']) } });
    const at = (selector) => page.body.ownerDocument.activeElement === page.body.querySelector(selector), out = '[data-review-part="out"]';
    page.body.querySelector('[data-review-again]').focus();
    page.facts.agents = { ...page.facts.agents, asking: true };
    page.step.refresh(page.body);
    assert.ok(at(out));
    page.facts.agents = { ...page.facts.agents, asking: false };
    page.step.refresh(page.body);
    page.body.querySelector('[data-review-without]').focus();
    page.facts.agents.refusal = refusal(['cursor', 'unreadable']);
    page.step.refresh(page.body);
    assert.ok(at('[data-review-without]'));
    page.step.lead(page.body);
    assert.ok(at(out));
    page.facts.agents.refusal = null;
    page.step.refresh(page.body);
    assert.ok(at('.step-title'), 'nothing waits any more');
});

test('programs that are named come into sight once and stay in it while a row above grows; one who scrolled away is left there', async (t) => {
    const page = reviewOf(t, { agents: { refusal: refusal(['cursor', 'empty']) } }), sheet = page.body, out = sheet.querySelector('[data-review-part="out"]');
    let top = 380;
    const pro = () => page.rows()[1][1] === 'Pro';
    Object.assign(sheet, { clientHeight: 400, scrollHeight: 900, scrollTop: 100, getBoundingClientRect: () => ({ top: 0, bottom: 400, left: 0, right: 0 }) });
    out.getBoundingClientRect = () => ({ top: top + (pro() ? 40 : 0), bottom: top + (pro() ? 40 : 0) + 80, left: 0, right: 0 });
    const refresh = async () => { page.step.refresh(sheet); await settle(); return [pro(), sheet.scrollTop]; };
    assert.deepEqual(await refresh(), [false, 160], 'at the opening');
    assert.deepEqual(await refresh(), [false, 160], 'nothing reads otherwise, nothing moves');
    top = 320;  // where that left them: just clear of the lower edge
    page.state.runtimeMode = 'pro';  // the row above them reads otherwise now, a line longer
    assert.deepEqual(await refresh(), [true, 200]);
    for (top of [340, 500]) {  // the person went up to the rows: a part of the words is still seen, or none
        page.state.runtimeMode = pro() ? 'advanced' : 'pro';
        assert.equal((await refresh())[1], 200);
    }
    page.step.lead(sheet);
    assert.equal(sheet.scrollTop, 420, 'Start leads there again');
    page.step.html();  // Review is opened anew
    sheet.scrollTop = 0;
    assert.deepEqual(await refresh(), [true, 220]);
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
