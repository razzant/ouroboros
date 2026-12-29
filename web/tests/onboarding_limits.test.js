// The Limits step of first-run setup: what holds the work for each way it may think, the two sums (a day on its own
// and all together), and what of it Start sends. Driven over the DOM double, and once through the wizard's own core.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createLimitsStep, parseSum } from '../modules/onboarding_limits.js';
import { applyPayload, setMissTransport } from '../modules/i18n.js';
import { installCardDom } from './helpers/card_dom.js';
import { BOOTSTRAP, openSetup, signedIn } from './helpers/setup_page.js';

const MONTH = 'OUROBOROS_MONTHLY_BUDGET_USD', DAY = 'OUROBOROS_CONSCIOUSNESS_DAILY_USD';
const PLAN = { thinks: { kind: 'subscription', source: 'codex', name: 'ChatGPT' }, quota: true, api: false };
const KEY = { thinks: { kind: 'key', source: 'openrouter', name: 'OpenRouter' }, quota: false, api: true };
const LOCAL = { thinks: { kind: 'local', source: 'local', name: 'Qwen3.5-9B' }, quota: false, api: false };

/** The step on a page of its own; `facts` is what the wizard has read, and may be changed before `sync()`. */
function limitsOf(t, facts = KEY, { offer = {}, limit = {}, state = {}, bootstrap = {} } = {}) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const body = dom.doc.createElement('div'), read = { ...facts, agents: { previewError: '' } }, edits = [];
    dom.doc.body.append(body);
    dom.win.location = { hostname: '127.0.0.1' };
    const step = createLimitsStep({ contract: BOOTSTRAP.contract, state: { runtimeMode: 'advanced', ...state }, facts: () => read, edited: () => edits.push(1), localSlot: () => false,
        bootstrap: { ...BOOTSTRAP, consciousnessOffer: { ...BOOTSTRAP.consciousnessOffer, ...offer }, spendingLimit: { ...BOOTSTRAP.spendingLimit, ...limit }, ...bootstrap } });
    body.innerHTML = step.html();
    step.mount(body);
    const at = (selector) => body.querySelector(selector);
    return { step, body, read, edits, at,
        say: (name) => at(`[data-limits-say="${name}"]`)?.textContent,
        press: (name, up) => at(`[data-limits-step="${name}"][data-up="${up ? '1' : ''}"]`).click(),
        type(name, text) { const field = at(`[data-limits-sum="${name}"]`); field.value = text; field.dispatch('input'); },
        fold: () => at('[data-limits-fold]').click(),
        turn(on) { const box = at('[data-limits-life]'); box.checked = on; box.dispatch('change'); },
        rows: () => step.summaryRows().map(({ title, value, note }) => [title, value, note || '']) };
}

test('on a plan the plan is the limit: dollars wait folded for a key that may come', (t) => {
    const page = limitsOf(t, PLAN);
    assert.equal(page.say('life'), 'While you’re away I find work myself, on your ChatGPT plan. When its limit is reached, I wait for the reset.');
    assert.equal(page.say('folded'), 'Consciousness up to $15 a day, all together up to $200 a month.');
    assert.equal(page.at('[data-limits-sum]'), null);
    page.fold();
    assert.deepEqual(page.body.querySelectorAll('[data-limits-sum]').map((field) => [field.dataset.limitsSum, field.value]), [['day', '15'], ['all', '200']]);
    assert.equal(page.at('[data-limits-fold]').getAttribute('aria-expanded'), 'true');
    assert.deepEqual([page.step.rail(), page.rows()], ['Advanced, Consciousness on', [['Access', 'Advanced', 'Also my own skills and outer code'],
        ['Consciousness', 'On', 'I find work myself while you’re away. Your ChatGPT plan is the limit.'], ['Spending limit', '$200 a month', 'Only for paid keys, if you add one']]]);
});

test('a Claude plan may charge beyond its limit, a membership key waits for the person, a local model costs nothing', (t) => {
    const page = limitsOf(t, { ...PLAN, thinks: { kind: 'subscription', source: 'claude', name: 'Claude Code' } });
    assert.match(page.say('life'), /on your Claude plan\. Its limit stops me, unless usage credits are on\.$/);
    Object.assign(page.read, { ...PLAN, thinks: { kind: 'key', source: 'moonshot@kimi', name: 'Kimi Code' } });
    page.step.sync();
    assert.match(page.say('life'), /on your Kimi Code quota\. When it ends, I wait until you tell me to go on\.$/);
    assert.equal(page.rows()[1][2], 'I find work myself while you’re away. Your Kimi Code plan is the limit.');
    Object.assign(page.read, LOCAL);
    page.step.sync();
    assert.equal(page.say('life'), 'While you’re away I find work myself, right on this computer. It costs nothing.');
    assert.deepEqual(page.rows()[1], ['Consciousness', 'On', 'I find work myself while you’re away. It runs on this computer, free.']);
    globalThis.window.location.hostname = 'box.example';  // read from elsewhere: he lives there, not here
    page.step.sync();
    assert.match(page.say('life'), /right on this server\./);
    assert.match(page.rows()[1][2], /It runs on this server, free\.$/);
    // A key that bills beside it: a sum stands in the row, so nothing is said to be free.
    Object.assign(page.read, { ...LOCAL, api: true, quota: false });
    page.step.sync();
    assert.deepEqual([page.say('life'), page.rows()[1]], ['While you’re away I find work myself.', ['Consciousness', 'Up to $15 a day', 'I find work myself while you’re away.']]);
});

test('the role the host writes out on Main\'s own source is Main\'s way; one on another source is its own', (t) => {
    const state = { mainModel: 'claudexor::codex=gpt-test', consciousnessModel: 'claudexor::codex=gpt-small' }, page = limitsOf(t, PLAN, { state });
    assert.match(page.say('life'), /on your ChatGPT plan/);
    const other = limitsOf(t, PLAN, { state: { ...state, consciousnessModel: 'openai::gpt-small' } });
    assert.equal(other.say('life'), 'While you’re away I find work myself.');
});

test('Review says what Consciousness does before what holds it: somebody who skipped the step reads it there', (t) => {
    const row = (facts, more) => limitsOf(t, facts, more).rows()[1];
    assert.deepEqual(row(KEY), ['Consciousness', 'Up to $15 a day', 'I find work myself while you’re away.']);
    for (const offer of [{ autonomy: 'observe' }, { maxTasks: 0 }]) {
        assert.deepEqual(row(PLAN, { offer }), ['Consciousness', 'On', 'I study on my own and start no work. Your ChatGPT plan is the limit.']);
    }
    assert.equal(row({ ...PLAN, quota: false, api: true })[2], 'I find work myself while you’re away.', 'beside a key that bills the sum of the day holds it too');
    const page = limitsOf(t, KEY);
    page.type('day', '0');
    assert.deepEqual(page.rows()[1], ['Consciousness', 'On', 'At $0 a day I don’t wake on my own.']);
    page.turn(false);
    assert.deepEqual(page.rows()[1], ['Consciousness', 'Off', '']);
});

test('a key that bills opens both sums, and what a day is and how the two add up is said', (t) => {
    const page = limitsOf(t, KEY);
    assert.equal(page.at('[data-limits-fold]'), null);
    assert.equal(page.say('stop'), 'At $200 paid calls stop and I tell you.');
    assert.match(page.say('both'), /The daily one covers the last 24 hours and is part of the monthly one\.$/);
    assert.deepEqual([page.step.rail(), page.rows().slice(1)], ['Advanced, $15 a day', [['Consciousness', 'Up to $15 a day', 'I find work myself while you’re away.'], ['Spending limit', '$200 a month', '']]]);
    // The plan beside it: its own sentence, and the sums stay open, for they hold that key.
    Object.assign(page.read, { ...PLAN, quota: false, api: true });
    page.step.sync();
    assert.match(page.say('life'), /ChatGPT plan/);
    assert.equal(page.at('[data-limits-sum="all"]').value, '200');
});

test('− and + go to the next round sum, down to nothing for the day and never below one step for the limit', (t) => {
    const page = limitsOf(t, KEY);
    page.press('day', false);
    assert.equal(page.at('[data-limits-sum="day"]').value, '10');
    page.press('day', false);
    page.press('day', false);
    assert.deepEqual([page.at('[data-limits-sum="day"]').value, page.at('[data-limits-step="day"]').disabled], ['0', true]);
    assert.equal(page.say('life'), 'At $0 a day I don’t wake on my own.');
    page.type('all', '225.5');
    page.press('all', true);
    assert.equal(page.at('[data-limits-sum="all"]').value, '250');
    page.type('all', '60');
    page.press('all', false);
    assert.deepEqual([page.at('[data-limits-sum="all"]').value, page.at('[data-limits-step="all"]').disabled], ['50', true]);
    assert.ok(page.edits.length >= 7, 'the wizard hears of every change');
});

test('at zero a day it does not wake, on a plan and on a local model too', (t) => {
    for (const facts of [PLAN, LOCAL]) {
        const page = limitsOf(t, facts, { offer: { dailyUsd: 0 } });
        assert.equal(page.say('life'), 'At $0 a day I don’t wake on my own.');
        assert.deepEqual(page.rows()[1], ['Consciousness', 'On', 'At $0 a day I don’t wake on my own.']);
    }
});

test('a new install sends the month untouched and nothing else of the sums; what is moved goes as a number', (t) => {
    const page = limitsOf(t, KEY);
    assert.deepEqual(page.step.payload(), { consciousness: true, [MONTH]: 200 });
    page.type('day', '12,5');
    page.type('all', '350');
    assert.deepEqual(page.step.payload(), { consciousness: true, [DAY]: 12.5, [MONTH]: 350 });
    page.type('day', '0');
    page.turn(false);
    assert.deepEqual(page.step.payload(), { consciousness: false, [DAY]: 0, [MONTH]: 350 });
    assert.deepEqual([page.say('life'), page.step.rail()], ['I do only what you asked for.', 'Advanced, Consciousness off']);
    assert.equal(page.at('[data-limits-sum="day"]').disabled, true);
    page.type('day', '15.00');
    assert.equal(DAY in page.step.payload(), false, 'the same sum written otherwise is no change');
});

test('where Ouroboros was set up before, the limit that rules is shown and goes only when moved', (t) => {
    const used = { offer: { offered: false, enabled: true, dailyUsd: 33.333 }, limit: { settingKey: 'TOTAL_BUDGET', period: 'total', value: 500, sendUntouched: false } };
    const page = limitsOf(t, KEY, used);
    assert.deepEqual([page.step.payload(), page.at('[data-limits-life]')], [{}, null], 'no switch, and an untouched visit says nothing');
    assert.match(page.at('[data-limits-row="all"]').textContent.replace(/\s+/g, ' '), /At \$500 paid calls stop and I tell you\. \$ in total/);
    assert.deepEqual([page.step.rail(), page.rows().map(([title]) => title)], ['Advanced', ['Access', 'Spending limit']]);
    page.type('all', '600');
    page.press('day', true);
    assert.deepEqual(page.step.payload(), { TOTAL_BUDGET: 600, [DAY]: 35 });
    assert.deepEqual(page.rows()[1], ['Consciousness', 'Up to $35 a day', '']);
    assert.equal(limitsOf(t, KEY, { ...used, offer: { offered: false, enabled: false } }).say('life'), 'Off now. Dashboard › Consciousness turns it on.');
});

test('no limit is said as none, stays none untouched, and + starts from the sum a new install has', (t) => {
    const page = limitsOf(t, KEY, { limit: { settingKey: 'TOTAL_BUDGET', period: 'total', value: null, sendUntouched: false } });
    assert.deepEqual([page.say('stop'), page.rows().at(-1)[1], page.step.hold(), page.step.payload()], ['Paid calls never stop by themselves.', 'No limit', '', { consciousness: true }]);
    page.press('all', true);
    assert.equal(page.step.payload().TOTAL_BUDGET, 200);
    page.type('all', '');
    assert.equal('TOTAL_BUDGET' in page.step.payload(), false, 'an emptied field is no limit again');
});

test('a sum that is none holds every way forward, says why, and the folded row opens to show it', (t) => {
    const page = limitsOf(t, KEY);
    for (const text of ['', '0', 'abc', '-5', '1,000', '1e3']) {
        page.type('all', text);
        assert.equal(page.step.hold(), 'The spending limit needs a sum in dollars, above zero.', text);
        assert.equal(page.at('[data-limits-sum="all"]').getAttribute('aria-invalid'), 'true');
    }
    page.type('all', '1000');
    page.type('day', '-1');
    assert.match(page.step.hold(), /^The daily limit needs a sum/);
    Object.assign(page.read, PLAN);
    page.step.sync();
    assert.equal(page.at('[data-limits-fold]').getAttribute('aria-expanded'), 'true');
    assert.deepEqual([parseSum('0'), parseSum(' 12,50 '), parseSum(''), parseSum('1.234')], [0, 12.5, null, NaN]);
});

test('a plan with Fallback models does not promise that it only waits', (t) => {
    const page = limitsOf(t, PLAN, { state: { fallbackModel: 'z-ai/glm-5.3-flash' } });
    assert.equal(page.say('life'), 'While you’re away I find work myself, on your ChatGPT plan. When its limit is reached, I try the Fallback models, then wait for the reset.');
    assert.match(page.rows()[1][2], /Your ChatGPT plan comes first, then the Fallback models\.$/);
    Object.assign(page.read, { ...PLAN, thinks: { kind: 'key', source: 'moonshot@kimi', name: 'Kimi Code' } });
    page.step.sync();
    assert.match(page.say('life'), /When it ends, I try the Fallback models, then wait until you tell me to go on\.$/);
});

test('what cannot be priced is not promised to stop, and Review names it', (t) => {
    const state = { spendGaps: ['Main'] }, page = limitsOf(t, KEY, { state });
    assert.equal(page.say('stop'), 'At $200 the paid calls I can price stop and I tell you.');
    assert.deepEqual(page.rows().at(-1), ['Spending limit', '$200 a month', 'Not counted: Main (price unknown).']);
    state.spendGaps = [];
    assert.equal(limitsOf(t, KEY, { state }).rows().at(-1)[2], '');
});

test('half a daily sum holds nobody once Consciousness is off', (t) => {
    const page = limitsOf(t, KEY);
    page.type('day', '');
    assert.match(page.step.hold(), /^The daily limit needs a sum/);
    page.turn(false);
    assert.deepEqual([page.step.hold(), page.at('[data-limits-sum="day"]').value, page.step.payload()], ['', '15', { consciousness: false, [MONTH]: 200 }]);
    page.turn(true);
    assert.equal(page.step.hold(), '');
});

test('a saved sum finer than a cent stands as it is until somebody edits it', (t) => {
    const page = limitsOf(t, KEY, { offer: { offered: false, enabled: true, dailyUsd: 0.001 }, limit: { value: 0.001, sendUntouched: false } });
    assert.deepEqual(['day', 'all'].map((name) => page.at(`[data-limits-sum="${name}"]`).value), ['0.001', '0.001']);
    assert.deepEqual([page.step.hold(), page.step.payload()], ['', {}]);
    assert.doesNotMatch(page.say('life'), /don’t wake/);
    page.type('all', '0.002');
    assert.match(page.step.hold(), /^The spending limit needs a sum/);
});

test('Access is four choices in a few words each; one an organisation leaves is said with its bound', (t) => {
    const page = limitsOf(t, KEY, { bootstrap: { deployment: { access_max: 'pro' } } });
    const levels = page.body.querySelectorAll('[data-runtime-mode]');
    assert.deepEqual(levels.map((button) => button.children.map((node) => node.textContent)), [['Light', 'Only your projects'], ['Advanced', 'Also my own skills and outer code'],
        ['Pro', 'Also my core, after a review'], ['Cyber Pro', 'This whole computer, myself included']]);
    assert.ok(page.at('[data-access-bound]').textContent);
    levels[2].click();
    assert.deepEqual(levels.map((button) => button.getAttribute('aria-pressed')), ['false', 'false', 'true', 'false']);
    assert.equal(page.step.rail(), 'Pro, $15 a day');
});

test('a late read changes the words in place: the field under the hand stays', (t) => {
    const page = limitsOf(t, KEY);
    const field = page.at('[data-limits-sum="all"]');
    page.type('all', '300');
    page.step.sync();
    assert.equal(page.at('[data-limits-sum="all"]'), field);
    assert.equal(page.say('stop'), 'At $300 paid calls stop and I tell you.');
});

test('the sum stands where the language puts it, and its words follow the language', (t) => {
    const page = limitsOf(t, KEY), around = () => page.at('[data-limits-row="all"]').querySelector('.limits-amount').querySelectorAll('span').map((node) => node.textContent);
    assert.deepEqual(around(), ['$', ' a month']);
    t.after(() => applyPayload({ language: 'en', english: true, entries: {} }));  // after the page is away
    setMissTransport(async () => {});
    const { body } = document;
    document.body = null;  // the overlay has a test of its own: here only the words the step says are looked at
    applyPayload({ language: 'de', english: false, revision: 2, entries: { '${sum} a month': { text: 'im Monat {sum} $', provenance: 'generated' } } });
    document.body = body;
    page.step.sync();
    assert.deepEqual([around(), page.at('[data-limits-sum="all"]').value], [['im Monat ', ' $'], '200']);
});

test('through the core: a new install that never opened Limits starts with $200 a month and is born conscious', async (t) => {
    const shown = await signedIn({ bodies: { limits: createLimitsStep } });
    t.after(() => shown.close());
    assert.equal(shown.fact('budget'), 'Advanced, $15 a day');
    await shown.press('skip-btn');
    await shown.press('next-btn');
    const [body] = shown.posted;
    assert.deepEqual([body[MONTH], body.consciousness, DAY in body, 'TOTAL_BUDGET' in body], [200, true, false, false]);
});

test('through the core: a wrong sum stops Skip to review on its step', async (t) => {
    const shown = await signedIn({ bodies: { limits: createLimitsStep } });
    t.after(() => shown.close());
    await shown.rail('budget');
    const field = shown.root.querySelector('[data-limits-sum="all"]');
    field.value = '0';
    field.dispatch('input');
    await shown.rail('accounts');
    await shown.press('skip-btn');
    assert.deepEqual([shown.step(), shown.said()], ['budget', 'The spending limit needs a sum in dollars, above zero.']);
});
