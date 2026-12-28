// What setup asks a provider about a key typed into it, when, and what the answer holds up (onboarding_key_check.js).
// The fields are the setup contract's own, drawn by the module; the wizard's half (Continue, the badges, Summary) is in
// onboarding_wizard_render.test.js, the real page over the real server in tests/test_onboarding_connections_browser.py.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { STATE_READ_LIFETIME_MS } from '../modules/api_client.js';
import { createKeyChecks, providerFieldHtml } from '../modules/onboarding_key_check.js';
import { installCardDom } from './helpers/card_dom.js';
import { overlaid } from './helpers/overlay_page.js';

const BOOTSTRAP = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));
const FIELDS = BOOTSTRAP.contract.providerFields;
const MASK = BOOTSTRAP.secretPlaceholder;
const KEY = 'sk-or-v1-fixture-not-a-secret';
const no = (error) => ({ ok: false, error });
const settle = async () => { for (let i = 0; i < 10; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

/** The form of the Accounts step over the contract's fields. `saved`: what the install holds, by settings key; `answer`: what
 *  the provider test answers (a function of the request; one that returns a promise is held by the test; null leaves the
 *  page's own client); `elsewhere`: the kinds whose key goes to an address of the install's own. */
function form(t, { saved = {}, answer = () => ({ ok: true }), elsewhere } = {}) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const root = dom.doc.createElement('div');
    dom.doc.body.append(root);
    const draft = { ...Object.fromEntries(FIELDS.map(({ settingKey }) => [settingKey, ''])), ...saved };
    const sent = [], pressed = [], settled = [];
    const checks = createKeyChecks({ root, providerFields: FIELDS, saved, draft: () => ({ ...draft }), changed: () => checks.paint(), elsewhere,
        settled: () => settled.push({ ...draft }),
        ...(answer && { test: async (body) => { sent.push(body); return answer(body); } }) });
    const draw = () => { root.innerHTML = FIELDS.map((field) => providerFieldHtml(field, { value: draft[field.settingKey] })).join(''); checks.paint(); };
    const input = (id) => root.querySelector(`[id="${id}"]`);
    // As the wizard's own listener does on each edit: the draft takes the value and a press that waits is let go.
    const edit = (id, value, inputType) => {
        draft[FIELDS.find((field) => field.id === id).settingKey] = value;
        checks.release();
        checks.paint();
        input(id).dispatch('input', { inputType });
    };
    const line = (id) => root.querySelector(`[data-key-check="${id}"]`);
    draw();
    return {
        checks, sent, draft, draw, input, line, doc: dom.doc,
        type: (id, value) => { for (let at = 1; at <= value.length; at += 1) edit(id, value.slice(0, at), 'insertText'); },
        paste: (id, value) => edit(id, value, 'insertFromPaste'),
        clear: (id) => edit(id, '', 'deleteContentBackward'),
        /** The field's Clear button: the wizard empties the draft and draws the step again. */
        pressClear: (id) => { const button = root.querySelector(`[data-clear="${id}"]`); edit(id, ''); button.click(); draw(); },
        leave: (id) => input(id).dispatch('change'),
        again: (id) => line(id).querySelector('[data-key-check-again]'),
        /** The line under a key: hidden, or [its words, its tone, whether Try again is offered]. */
        said: (id) => (line(id).hidden ? 'hidden' : [line(id).querySelector('.ui-status').textContent,
            line(id).querySelector('.ui-status').dataset.tone, !line(id).querySelector('[data-key-check-again]').hidden]),
        press: () => { const mine = () => pressed.push(checks.refusal() || 'went on'); return checks.holds(mine); },
        pressed, settled,
    };
}

test('only the provider\'s own word that the key is wrong holds Continue; every other answer names itself and lets go', async (t) => {
    const cases = [
        [{ ok: true }, 'Works', 'ok', false],
        [no('Invalid key'), 'OpenRouter rejected this key. Copy it again or clear it.', 'danger', true],
        [no('Could not reach provider'), 'Could not reach OpenRouter', 'warn', true],
        [no('Timed out'), 'OpenRouter did not answer', 'warn', true],
        [no('Rate limited'), 'OpenRouter is limiting requests', 'warn', true],
        [no('No credits'), 'This key has no credits', 'warn', true],
        [no('Provider unavailable'), 'OpenRouter is down right now', 'warn', true],
        [no('Access denied'), 'OpenRouter denied access', 'warn', true],
        // A reason without a sentence of its own keeps the server's words, as a key's Test shows them.
        [no('Could not reach provider through the proxy 10.0.0.1:3128 set on this computer'),
            'Not ready — Could not reach provider through the proxy 10.0.0.1:3128 set on this computer', 'warn', true],
        [no('Model unavailable'), 'Not ready — Model unavailable', 'warn', true],
        [{}, 'Not ready', 'warn', true],
    ];
    for (const [answer, words, tone, offered] of cases) {
        const page = form(t, { answer: () => answer });
        assert.equal(page.checks.carries(), null, 'no key at all');
        page.paste('openrouter-key', KEY);
        assert.deepEqual(page.said('openrouter-key'), ['Checking…', 'muted', false], 'said at once, before the answer');
        assert.equal(page.checks.carries(), false, 'nor does setup count on it yet');
        await settle();
        assert.deepEqual(page.said('openrouter-key'), [words, tone, offered]);
        assert.equal(page.input('openrouter-key').getAttribute('aria-describedby'), 'openrouter-key-check openrouter-key-help', 'the field itself says it');
        const wrong = tone === 'danger';
        assert.deepEqual([page.checks.refusal(), page.checks.carries()], [wrong ? words : '', !wrong], words);
        assert.equal(page.input('openrouter-key').getAttribute('aria-invalid'), wrong ? 'true' : null);
        assert.equal(page.press(), false, 'an answered key makes no press wait');
    }
});

test('an edit is finished once its field is left and every typed key is answered about, and not while a press waits for that', async (t) => {
    const answers = [];
    const page = form(t, { answer: () => new Promise((done) => answers.push(done)) });
    page.type('openrouter-key', KEY);
    assert.equal(page.settled.length, 0, 'not letter by letter');
    page.leave('openrouter-key');
    page.paste('zai-key', 'fixture-zai-key');
    answers[0]({ ok: true });
    await settle();
    assert.equal(page.settled.length, 0, 'the other key is still being asked about');
    answers[1](no('Rate limited'));
    await settle();
    assert.deepEqual(page.settled.map((draft) => [draft.OPENROUTER_API_KEY, draft.ZAI_API_KEY]), [[KEY, 'fixture-zai-key']]);
    page.clear('zai-key');
    page.leave('zai-key');
    assert.deepEqual([page.settled.length, page.settled.at(-1).ZAI_API_KEY], [2, ''], 'an emptied field has nothing to ask about');
    page.type('anthropic-key', 'fixture-anthropic-key');
    page.press();
    answers[2]({ ok: true });
    await settle();
    assert.deepEqual([page.pressed, page.settled.length], [['went on'], 2], 'the press goes on with that draft itself');
});

test('a key refused where the provider has regions is told about the region too, and asked about again in the one chosen', async (t) => {
    const page = form(t, { answer: ({ overrides }) => (overrides.MINIMAX_REGION === 'cn_zh' ? { ok: true } : no('Invalid key')) });
    page.paste('minimax-key', 'fixture-key-of-the-other-region');
    await settle();
    assert.deepEqual(page.said('minimax-key'), ['MiniMax rejected this key. Check the region, copy it again or clear it.', 'danger', true]);
    page.type('minimax-region', 'cn_zh');
    assert.equal(page.checks.refusal(), '', 'the refusal spoke of the other region');
    page.leave('minimax-region');
    await settle();
    assert.deepEqual(page.said('minimax-key'), ['Works', 'ok', false]);
});

test('a key without credits where the provider has plans is told about its plan: the other one may have them', async (t) => {
    const page = form(t, { answer: ({ overrides }) => (overrides.ZAI_PLAN === 'coding' ? { ok: true } : no('No credits')) });
    page.paste('zai-key', 'fixture-coding-plan-key');
    await settle();
    assert.deepEqual([page.said('zai-key'), page.checks.refusal()], [['This key has no credits on this plan', 'warn', true], '']);
    page.type('zai-plan', 'coding');
    page.leave('zai-plan');
    await settle();
    assert.deepEqual(page.said('zai-key'), ['Works', 'ok', false]);
});

test('a request that failed on the way to Ouroboros judges no key', async (t) => {
    const refused = Object.assign(new Error('unknown MiniMax region'), { status: 400, body: { error: 'unknown MiniMax region' } });
    for (const [error, words] of [[new TypeError('fetch failed'), "Couldn't reach Ouroboros."], [refused, 'Unknown MiniMax region.']]) {
        const page = form(t, { answer: () => { throw error; } });
        page.paste('minimax-key', 'fixture-minimax-key');
        await settle();
        assert.deepEqual(page.said('minimax-key'), [words, 'warn', true]);
        assert.equal(page.checks.refusal(), '');
    }
});

test('a key is asked about once it is finished, and once for each draft of it', async (t) => {
    const page = form(t);
    page.type('openrouter-key', KEY);
    assert.deepEqual(page.sent, [], 'no letter asks');
    assert.deepEqual(page.said('openrouter-key'), ['', undefined, false], 'its line stands empty from the first one');
    page.leave('openrouter-key');
    await settle();
    assert.equal(page.sent.length, 1, 'leaving the field does');
    page.leave('openrouter-key');
    page.paste('openrouter-key', KEY);
    assert.equal(page.press(), false);
    await settle();
    assert.equal(page.sent.length, 1, 'the same key pasted, left or continued with is already answered');
    page.type('openrouter-key', 'sk-or-v1-other');
    assert.deepEqual(page.said('openrouter-key'), ['', undefined, false], 'an edited key is not answered yet');
    page.type('openrouter-key', KEY);
    assert.deepEqual(page.said('openrouter-key'), ['Works', 'ok', false], 'and put back it is the one that was');
    page.leave('openrouter-key');
    assert.equal(page.sent.length, 1);
    page.clear('openrouter-key');
    page.leave('openrouter-key');
    assert.equal(page.said('openrouter-key'), 'hidden');
    assert.equal(page.input('openrouter-key').getAttribute('aria-describedby'), 'openrouter-key-help', 'and has nothing more to describe');
    assert.equal(page.sent.length, 1, 'an emptied field asks nothing');
});

test('a late answer about a replaced key is dropped', async (t) => {
    const held = [];
    const page = form(t, { answer: () => new Promise((resolve) => held.push(resolve)) });
    page.paste('openrouter-key', 'sk-or-v1-old');
    page.paste('openrouter-key', KEY);
    held[1]({ ok: true });
    await settle();
    held[0](no('Invalid key'));
    await settle();
    assert.deepEqual(page.said('openrouter-key'), ['Works', 'ok', false]);
    assert.equal(page.checks.refusal(), '');
});

test('the provider gets its own fields as the form shows them, and nothing of a kept secret or of another provider', async (t) => {
    const saved = { OPENAI_API_KEY: MASK, MINIMAX_REGION: 'cn_zh', GIGACHAT_CREDENTIALS: MASK };
    const page = form(t, { saved });
    page.paste('openrouter-key', KEY);
    assert.deepEqual(page.sent.pop(), { provider_id: 'openrouter', overrides: { OPENROUTER_API_KEY: KEY } });
    // A region or a plan travels with its key, so a key of the other endpoint is not judged by the wrong one; changing
    // it asks again, once it is left.
    page.paste('minimax-key', 'fixture-minimax-key');
    assert.deepEqual(page.sent.pop(), { provider_id: 'minimax', overrides: { MINIMAX_API_KEY: 'fixture-minimax-key', MINIMAX_REGION: 'cn_zh' } });
    await settle();
    page.type('minimax-region', 'global_en');
    assert.deepEqual([page.sent.length, page.said('minimax-key')[0]], [0, '']);
    page.leave('minimax-region');
    assert.deepEqual(page.sent.pop().overrides.MINIMAX_REGION, 'global_en');
    // A saved key is never asked about, whatever stands beside it, and never travels.
    for (const id of ['openai-key', 'gigachat-credentials']) { page.leave(id); page.paste(id, MASK); }
    page.paste('gigachat-user', 'fixture-user');
    page.paste('gigachat-password', 'fixture-password');
    page.leave('gigachat-password');
    assert.deepEqual(page.sent, [], 'GigaChat still sends its saved authorization key');
    assert.equal(page.said('gigachat-password'), 'hidden');
    // Once that is cleared, the user and password are the key: together, never one of them alone.
    page.clear('gigachat-credentials');
    page.leave('gigachat-credentials');
    assert.deepEqual(page.sent.pop(), { provider_id: 'gigachat', overrides: { GIGACHAT_CREDENTIALS: '', GIGACHAT_USER: 'fixture-user', GIGACHAT_PASSWORD: 'fixture-password' } });
    await settle();
    assert.deepEqual([page.said('gigachat-credentials'), page.said('gigachat-password')], ['hidden', ['Works', 'ok', false]]);
    page.clear('gigachat-user');
    page.leave('gigachat-user');
    assert.deepEqual(page.sent, []);
});

test('GigaChat is asked about the way of signing in that is active, and the other one neither travels nor asks again', async (t) => {
    // The authorization key wins wherever both are filled, so the user and password beside it change nothing.
    const page = form(t, { saved: { GIGACHAT_PASSWORD: MASK } });
    page.paste('gigachat-credentials', 'fixture-authorization');
    await settle();
    page.paste('gigachat-user', 'fixture-user');
    page.paste('gigachat-password', 'fixture-password');
    page.leave('gigachat-password');
    assert.deepEqual(page.sent, [{ provider_id: 'gigachat', overrides: { GIGACHAT_CREDENTIALS: 'fixture-authorization' } }]);
    assert.deepEqual([page.said('gigachat-credentials')[0], page.said('gigachat-password')], ['Works', 'hidden']);
    // Under a user and password the empty key is said: one saved meanwhile in another window would answer for them.
    const basic = form(t);
    basic.paste('gigachat-user', 'fixture-user');
    basic.paste('gigachat-password', 'fixture-password');
    assert.deepEqual(basic.sent, [{ provider_id: 'gigachat', overrides: { GIGACHAT_CREDENTIALS: '', GIGACHAT_USER: 'fixture-user', GIGACHAT_PASSWORD: 'fixture-password' } }]);
});

test('a mask copied from Settings is no typed key: nothing is asked and nothing says it works', async (t) => {
    const page = form(t, { saved: { OPENROUTER_API_KEY: MASK } });
    for (const mask of ['sk-or-v1...', '***', MASK]) {
        page.paste('openrouter-key', mask);
        await settle();
        assert.deepEqual([page.sent, page.said('openrouter-key'), page.press()], [[], 'hidden', false], mask);
    }
});

test('a switched-off key is neither asked about nor able to hold Continue, and is once it is on', async (t) => {
    const page = form(t, { answer: () => no('Invalid key') });
    page.draft.OUROBOROS_CONNECTIONS = [{ kind: 'openrouter', name: 'default', enabled: false }];
    page.paste('openrouter-key', KEY);
    await settle();
    assert.deepEqual([page.sent, page.said('openrouter-key'), page.press(), page.checks.refusal()], [[], 'hidden', false, '']);
    page.draft.OUROBOROS_CONNECTIONS = [];
    assert.equal(page.press(), true);
    await settle();
    assert.deepEqual([page.sent.length, page.pressed], [1, ['OpenRouter rejected this key. Copy it again or clear it.']]);
});

test('Clear forgets the answer, one still out too: the same key typed again is asked about anew', async (t) => {
    const held = [];
    const page = form(t, { answer: () => new Promise((resolve) => held.push(resolve)) });
    page.paste('openrouter-key', KEY);
    held[0](no('Could not reach provider'));
    await settle();
    page.pressClear('openrouter-key');
    page.paste('openrouter-key', KEY);
    assert.deepEqual([page.sent.length, page.said('openrouter-key')[0]], [2, 'Checking…']);
    page.pressClear('openrouter-key');
    held[1](no('Invalid key'));
    await settle();
    page.type('openrouter-key', KEY);
    assert.deepEqual([page.said('openrouter-key'), page.checks.refusal()], [['', undefined, false], '']);
});

test('an answer that never arrives, or stops halfway, lets the press go on when the request\'s lifetime ends', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const before = globalThis.fetch, signals = [];
    t.after(() => { globalThis.fetch = before; });
    const never = () => new Promise(() => {});
    for (const reply of [never, async () => ({ ok: true, status: 200, json: never })]) {
        globalThis.fetch = (_url, { signal }) => { signals.push(signal); return reply(); };
        const page = form(t, { answer: null });
        page.type('openrouter-key', KEY);
        assert.equal(page.press(), true);
        await settle();
        t.mock.timers.tick(STATE_READ_LIFETIME_MS - 1);
        await settle();
        assert.deepEqual(page.pressed, []);
        t.mock.timers.tick(1);
        await settle();
        assert.deepEqual([page.pressed, page.said('openrouter-key'), page.checks.refusal()], [['went on'], ["Couldn't reach Ouroboros.", 'warn', true], '']);
    }
    assert.deepEqual(signals.map((signal) => signal.aborted), [true, true], 'one request each, and it is ended');
});

test('OpenAI\'s API chosen under the key asks again through it', async (t) => {
    const page = form(t);
    page.draft.OPENAI_API_SURFACE = 'responses';
    page.paste('openai-key', 'sk-fixture');
    await settle();
    const strip = page.doc.createElement('div');
    strip.setAttribute('data-flat-key-choice', 'OPENAI_API_SURFACE');
    page.line('openai-key').after(strip);
    strip.click();
    assert.equal(page.sent.length, 1, 'a press that changed nothing asks nothing');
    page.draft.OPENAI_API_SURFACE = 'chat_completions';
    strip.click();
    assert.deepEqual(page.sent.map(({ overrides }) => overrides), [{ OPENAI_API_KEY: 'sk-fixture', OPENAI_API_SURFACE: 'responses' },
        { OPENAI_API_KEY: 'sk-fixture', OPENAI_API_SURFACE: 'chat_completions' }]);
});

test('a key the install sends to an address of its own is not tried unasked, and counts as entered', async (t) => {
    const page = form(t, { elsewhere: ['openai', 'cloudru'], answer: () => no('Invalid key') });
    for (const [id, kind] of [['openai-key', 'openai'], ['cloudru-key', 'cloudru']]) {
        page.paste(id, 'fixture-key');
        page.leave(id);
        await settle();
        assert.deepEqual([page.sent, page.said(id), page.checks.refusal(), page.press()], [[], 'hidden', '', false], id);
        assert.equal(page.checks.stands(kind), true);
    }
    page.paste('openrouter-key', KEY);
    assert.equal(page.sent.length, 1, 'the others are');
});

test('Continue waits for a key typed and not answered yet, then goes on by itself; an edit takes the press back', async (t) => {
    const held = [];
    const page = form(t, { answer: () => new Promise((resolve) => held.push(resolve)) });
    assert.equal(page.press(), false, 'nothing typed, nothing to wait for');
    page.type('openrouter-key', KEY);
    page.paste('zai-key', 'fixture-zai-key');
    assert.equal(page.press(), true);
    assert.equal(page.checks.waiting, true);
    assert.deepEqual(page.sent.map(({ provider_id: id }) => id), ['zai', 'openrouter'], 'the press asks what was not asked, once');
    held[0]({ ok: true });
    await settle();
    assert.deepEqual(page.pressed, [], 'for every key');
    held[1](no('No credits'));
    await settle();
    assert.deepEqual([page.pressed, page.checks.waiting], [['went on'], false]);
    page.type('openrouter-key', 'sk-or-v1-wrong');
    page.press();
    held[2](no('Invalid key'));
    await settle();
    assert.deepEqual(page.pressed.slice(1), ['OpenRouter rejected this key. Copy it again or clear it.']);
    page.type('openrouter-key', 'sk-or-v1-next');
    page.press();
    page.type('openrouter-key', 'sk-or-v1-next-one');
    assert.equal(page.checks.waiting, false);
    held[3]({ ok: true });
    await settle();
    assert.equal(page.pressed.length, 2, 'nobody is carried off a field he is typing in');
});

test('a press that waited and was refused leaves the person on that key, unless he is somewhere else by then', async (t) => {
    const held = [];
    const page = form(t, { answer: () => new Promise((resolve) => held.push(resolve)) });
    const next = page.doc.createElement('button');
    const press = (id, key) => { page.type(id, key); next.focus(); page.press(); next.disabled = true; };  // Continue is held while it waits
    press('openrouter-key', 'sk-or-v1-wrong');
    held[0](no('Invalid key'));
    await settle();
    assert.equal(page.doc.activeElement.id, 'openrouter-key', 'the held button let the focus go');
    press('openrouter-key', 'sk-or-v1-unpaid');
    held[1](no('No credits'));
    await settle();
    assert.equal(page.doc.activeElement, next, 'a press that goes on has its own place');
    press('openrouter-key', 'sk-or-v1-wrong-again');
    page.input('deepseek-key').focus();
    held[2](no('Invalid key'));
    await settle();
    assert.equal(page.doc.activeElement.id, 'deepseek-key', 'nobody is taken out of another field');
});

test('"Configured" stands for a key that answered or was saved, and Summary says what the others heard', async (t) => {
    const answers = { openrouter: { ok: true }, anthropic: no('No credits') };
    const page = form(t, { saved: { DEEPSEEK_API_KEY: MASK }, answer: ({ provider_id: id }) => answers[id] });
    const { stands, said } = page.checks;
    for (const id of ['openrouter-key', 'anthropic-key', 'zai-key']) page.type(id, `${id}-fixture`);
    assert.deepEqual(['openrouter', 'anthropic', 'deepseek'].map(stands), [false, false, true]);
    page.leave('openrouter-key');
    page.leave('anthropic-key');
    await settle();
    assert.deepEqual(['openrouter', 'anthropic', 'zai', 'deepseek', 'openai-compatible', 'openai@work'].map(stands), [true, false, false, true, true, true],
        'a server and a named key have a Test of their own and count as entered');
    assert.deepEqual(['openrouterKey', 'anthropicKey', 'zaiKey', 'deepseekKey', 'openaiKey'].map(said), ['', 'This key has no credits', 'not checked', '', '']);
});

test('Try again asks once more, keeps its place and the focus meanwhile, and gives the focus to the field when it goes', async (t) => {
    const held = [];
    const page = form(t, { answer: () => new Promise((resolve) => held.push(resolve)) });
    page.paste('openrouter-key', KEY);
    held[0](no('Timed out'));
    await settle();
    const again = page.again('openrouter-key');
    again.focus();
    again.click();
    again.click();
    assert.equal(page.sent.length, 2, 'one question at a time');
    assert.deepEqual([page.said('openrouter-key'), again.getAttribute('aria-busy'), page.doc.activeElement === again], [['Checking…', 'muted', true], 'true', true]);
    held[1]({ ok: true });
    await settle();
    assert.deepEqual(page.said('openrouter-key'), ['Works', 'ok', false]);
    assert.equal(page.doc.activeElement.id, 'openrouter-key');
    page.draw();  // Back, or another field cleared: the step is drawn again
    assert.deepEqual(page.said('openrouter-key'), ['Works', 'ok', false]);
});

test('a field the organization holds has no line, and a plain field none either', () => {
    const [key, region] = ['openrouter-key', 'minimax-region'].map((id) => FIELDS.find((field) => field.id === id));
    assert.match(providerFieldHtml(key), /aria-describedby="openrouter-key-help"[\s\S]*id="openrouter-key-check" role="status"/);
    const fixed = providerFieldHtml(key, { value: MASK, fixed: 'Set by your organization.' });
    assert.match(fixed, /aria-describedby="openrouter-key-help"[^>]* readonly>/);
    assert.doesNotMatch(fixed, /data-key-check|data-clear/);
    assert.doesNotMatch(providerFieldHtml(region), /data-key-check/);
});

test('the sentences are asked for with the provider as a value, and none of its names', async (t) => {
    const lines = [];
    for (const reason of ['Invalid key', 'Could not reach provider', 'No credits']) {
        const page = form(t, { answer: () => no(reason) });
        page.paste('deepseek-key', KEY);
        await settle();
        lines.push(page.said('deepseek-key')[0]);
    }
    assert.deepEqual(lines, ['DeepSeek rejected this key. Copy it again or clear it.', 'Could not reach DeepSeek', 'This key has no credits']);
    const { asked } = overlaid(() => lines.map((words) => `<span>${words}</span>`).join(''));
    assert.deepEqual(asked, ['{provider} rejected this key. Copy it again or clear it.', 'Could not reach {provider}', 'This key has no credits']);
});
