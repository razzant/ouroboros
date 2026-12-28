// The Review step of first-run setup: six quiet rows, each with its Change, and under them a way out of a refused
// Start only while it is needed. The bodies are the product's own; what the wizard has read is given.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createLimitsStep } from '../modules/onboarding_limits.js';
import { createStarterSkillsStep } from '../modules/onboarding_starter_skills.js';
import { createSummaryStep } from '../modules/onboarding_summary.js';
import { installCardDom } from './helpers/card_dom.js';
import { BOOTSTRAP, openSetup, settle, signedIn } from './helpers/setup_page.js';

const PLAN = { kind: 'subscription', source: 'codex', name: 'ChatGPT', state: 'ready', error: '', before: null };
const ROSTER = { enabled: true, items: [{ subagent_id: 'one', name: 'Opus 5.5', enabled: true, review_eligible: true, delivery: 'packet', route: { kind: 'api_model', target_id: 'anthropic/opus' } }] };

/** Review on a page of its own. `read` is what the wizard has read; `refused` what the last Start answered. */
function reviewOf(t, { read = {}, state = {}, refused = null, said = {} } = {}) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const body = dom.doc.createElement('div'), went = [], pressed = [];
    dom.doc.body.append(body);
    const facts = { thinks: PLAN, quota: true, api: false, catalog: ROSTER, draft: {}, agents: { snapshot: null, catalogKnown: false, previewError: '' }, ...read };
    const env = { bootstrap: BOOTSTRAP, contract: BOOTSTRAP.contract, state: { agentsConnected: ['codex'], runtimeMode: 'advanced', ...state }, facts: () => facts, localSlot: () => false, edited() {} };
    const answer = { failure: refused };
    const step = createSummaryStep({ ...env, reads: env.facts, limitsRows: createLimitsStep(env).summaryRows, go: (id) => went.push(id), keySaid: (key) => said[key] || '', failure: () => answer.failure,
        recover: { allowNoReviewers(on) { env.state.allowNoReviewers = on; answer.failure = null; pressed.push(on); }, mainAtDefaultSpeed: () => pressed.push('speed') } });
    body.innerHTML = step.html();
    step.bind(body);
    return { step, body, went, pressed, facts, answer, state: env.state,
        rows: () => body.querySelectorAll('.review-row').map((row) => [row.querySelector('.review-row-title').textContent,
            row.querySelector('b').textContent, row.querySelector('small')?.textContent || '']) };
}

test('each choice is one row in the order of the steps, with what holds it, and its Change goes to its step', (t) => {
    const page = reviewOf(t, { state: { agentsConnected: ['codex', 'cursor', 'claude'] } });
    assert.deepEqual(page.rows(), [['Sign-in', 'ChatGPT', 'helpers: Cursor, Claude Code'], ['Access', 'Advanced', 'Also my own skills and outer code'],
        ['Consciousness', 'On', 'Your ChatGPT plan is the limit'], ['Spending limit', '$200 a month', 'Only for paid keys, if you add one']]);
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

test('after going on without helpers the row under the choices names who reviews before anything is saved', (t) => {
    const page = reviewOf(t, { state: { recoveryPrepared: true } });
    assert.equal(page.body.querySelector('[data-recovery-note]').textContent, 'I start without helpers. My work is checked by Opus 5.5. Start Ouroboros saves this.');
    page.facts.catalog = { enabled: true, items: [] };
    page.step.refresh(page.body);
    assert.match(page.body.querySelector('[data-recovery-note]').textContent, /My main model checks its own work\./);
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
