// Settings › Models › Model rules, the model a skill's own tools may ask, and their card on Settings › Models
// (settings_model_rules.js; docs/DESIGN.md "Model rules"), against a fake server that answers `POST /api/model-routing`
// as the real one does: the sections sent replace what is saved, the rest stays, every save moves the revision, and a
// save on an older revision is refused (`settings_changed_elsewhere`). The state body comes from the app's one clock
// (state_snapshots.js), or a read of the page's own where there is none.
import assert from 'node:assert/strict';
import test from 'node:test';

import { applyPayload, createTranslator, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { askForRules } from '../modules/model_routing.js';
import { createSectionLevels } from '../modules/section_levels.js';
import { MODEL_RULES_CARD, bindModelRulesCard } from '../modules/settings_model_rules.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { NodeStub, orderedText, setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

const GLM = 'z-ai/glm-5.3';
const KIMI = 'moonshotai/kimi-k3';
const QWEN = 'qwen/qwen-4-flash';
const ROUTER = { id: 'skill:router', title: 'Router', description: 'Applies your model rules.', available: true };
const POLICY = Object.freeze({ router: 'skill:router', rules: 'Code goes to GLM; the rest to Kimi.', evaluator: { model: QWEN, use_local: false },
    options: [{ id: 'glm', name: 'glm-5.3', model: GLM, use_local: false }, { id: 'kimi', name: 'kimi-k3', model: KIMI, use_local: false }],
    default: 'kimi', reads: ['conversation', 'decisions'] });
const STALE = { saved: false, code: 'settings_changed_elsewhere', error: 'Settings changed elsewhere. Reload and try again.' };
/** `/api/state`'s `model_routing` (routing_policy.public_settings): saved rules on revision r5 unless `extra` says otherwise. */
const routing = (extra = {}) => ({ revision: 'r5', routers: [ROUTER], tools: [], policy: structuredClone(POLICY), tool_models: {},
    policy_needs_confirmation: false, tool_needs_confirmation: [], needs_confirmation: false, ...extra });
/** A state body; without `model_routing` it is an older server's. */
const body = (modelRouting) => ({ main_route: { model: GLM, use_local: false }, ...(modelRouting === undefined ? {} : { model_routing: modelRouting }) });
const revisionAfter = (revision) => `r${Number(String(revision).slice(1)) + 1}`;

/* One page on the fake server. `clock: false` leaves the page to its own `/api/state` reads. `answers` holds one-off
   answers to the next writes (a function of the body sent); the fake writer answers the rest. */
async function open(t, path, { state = body(routing()), clock = true, answer = async () => true } = {}) {
    const env = setup(t);
    const server = { state, posts: [], answers: [], reads: 0 };
    const watchers = new Set();
    // The app's one clock as a page sees it: its newest body, and the owners to tell when another arrives.
    const snapshots = { gate: async () => null, latest: () => structuredClone(server.state), retire() {},
        watch: (told) => { watchers.add(told); return () => watchers.delete(told); } };
    const push = async (next) => { server.state = next; watchers.forEach((told) => told()); await settle(); };
    env.routes.set('/api/state', async () => {
        server.reads += 1;
        if (!server.state) throw new TypeError('Failed to fetch');
        return response(server.state);
    });
    env.routes.set('/api/model-routing', async (_url, init) => {
        const sent = JSON.parse(init.body);
        server.posts.push(sent);
        const once = server.answers.shift();
        if (once) return once(sent);
        const now = server.state.model_routing;
        if (sent.if_unchanged !== now.revision) return response(STALE, 409);
        const saved = { ...now, revision: revisionAfter(now.revision), ...(Object.hasOwn(sent, 'policy') ? { policy: sent.policy } : {}),
            ...(Object.hasOwn(sent, 'tool_models') ? { tool_models: sent.tool_models } : {}),
            policy_needs_confirmation: false, tool_needs_confirmation: [], needs_confirmation: false };
        server.state = { ...server.state, model_routing: saved };
        return response({ model_routing: saved });
    });
    const opened = [];
    const asked = [];
    const titles = [];  // the names the page gave itself, as written
    const ctx = { openSettings: (to) => { opened.push(to); return true; }, setLiteralTitle: (title) => titles.push(title),
        ask: async (question) => { asked.push(question); question.content?.mount(new NodeStub()); return answer(question); },
        ...(clock ? { stateSnapshots: snapshots } : {}) };
    const container = new NodeStub();
    const handle = await settingsPageFor(path).mount(container, { path, row: '', ctx });
    await settle();
    t.after(() => handle?.unmount?.());
    const $ = (selector) => container.querySelector(selector);
    const field = () => $('[data-rules-text]');
    const box = (kind) => container.querySelectorAll('[data-read]').find((node) => node.dataset.read === kind);
    return { ...env, server, ctx, container, handle, opened, asked, titles, push, $, field, box,
        press: async (target) => { await container.fire('click', { target: typeof target === 'string' ? $(target) : target }); await settle(); },
        type: async (text) => { field().value = text; await container.fire('input', { target: field() }); await settle(); },
        tick: async (kind, on) => { box(kind).checked = on; await container.fire('change', { target: box(kind) }); await settle(); },
        // What the form says beside Save, and over the form.
        saveLine: () => $('[data-editor-result]').textContent, confirmLine: () => $('[data-confirm-result]').textContent,
        obstacles: () => $('[data-form-state]').querySelectorAll('[data-row-key]').map((row) => row.dataset.rowKey),
        leads: () => $('[data-leads]').querySelectorAll('.ui-row-title').map((node) => node.textContent),
        checked: () => container.querySelectorAll('[data-read]').filter((node) => node.checked).map((node) => node.dataset.read) };
}

/** Another dictionary of these texts (none: plain English), told to what listens for one. English comes back after the test. */
function dictionary(t, { window }) {
    const quietly = (payload) => {
        const kept = globalThis.document;
        globalThis.document = undefined;  // the stub tests the event's consumers, not the overlay's own walk of a browser's document
        try { applyPayload(payload); } finally { globalThis.document = kept; }
    };
    setMissTransport(() => Promise.resolve(null));
    t.after(() => quietly({ language: 'en', english: true }));
    return (texts = null) => {
        const entries = Object.fromEntries(Object.entries(texts || {}).map(([key, text]) => [key, { text }]));
        quietly(texts ? { language: 'ru', english: false, entries } : { language: 'en', english: true });
        window.dispatchEvent({ type: 'ouro:language-changed' });
    };
}

test('a read that fails offers Retry; an older server has no model rules, until it is updated and the page is shown again', async (t) => {
    const page = await open(t, 'models/rules', { state: null, clock: false });
    const [line, retry] = page.$('[data-form-reading]').children;
    assert.deepEqual([line.textContent, retry.hidden, page.$('[data-form-body]').hidden], ['Could not be read', false, true]);
    page.server.state = body();
    await page.press(retry);
    assert.deepEqual([line.textContent, retry.hidden, page.$('[data-form-body]').hidden], ['This Ouroboros server has no model rules yet.', true, true]);
    page.server.state = body(routing());
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/rules' } });
    await settle();
    assert.deepEqual([page.$('[data-form-reading]').hidden, page.$('[data-form-body]').hidden, page.field().value], [true, false, POLICY.rules]);
});

test('with no skill to apply them and none saved, the page names what is needed, with a door to it and no form', async (t) => {
    const page = await open(t, 'models/rules', { state: body(routing({ routers: [], policy: null })) });
    assert.deepEqual([page.obstacles(), page.$('[data-form-body]').hidden, page.titles], [['none'], true, []]);
    assert.match(page.$('[data-form-state]').textContent, /Model rules need a skill that applies them\.\s*Install one, or turn it on if you have it\./);
    await page.press('[data-door]');
    assert.deepEqual(page.opened, ['page:skills']);
});

test('a first draft stands on Main\'s model and guesses no router model; Save says what it still needs and sends nothing', async (t) => {
    const page = await open(t, 'models/rules', { state: body(routing({ policy: null })) });
    assert.deepEqual([page.obstacles(), page.leads(), page.checked()], [[], ['glm-5.3'], ['conversation', 'decisions', 'attachments']]);
    assert.equal(page.$('[data-default]'), null, 'one model leads by itself: no default to choose, nothing to remove');
    assert.match(page.$('[data-router]').textContent, /Not chosen yet\s*Choose a model/);
    assert.match(page.$('[data-router-skill]').textContent, /^\s*Skill\s*Applies your rules in code, with the router model, or both\.\s*Router\s*$/);
    assert.equal(page.$('[data-rules-fallback]').textContent, 'If the router picks no model, the rules use their default. '
        + 'If routing fails or the budget rules out that default, the chat falls back to its usual model. '
        + 'If any recipient needs confirmation, the task won’t start.');
    assert.deepEqual([page.$('[data-form-remove]').hidden, page.$('[data-rules-here]').hidden], [true, true]);
    await page.press('[data-editor-save]');
    assert.deepEqual([page.saveLine(), page.server.posts], ['Choose the router model.', []]);
});

test('with local leads, the editor distinguishes abstention from router failure and a recipient needing confirmation', async (t) => {
    const local = { ...POLICY, options: [{ id: 'here', name: 'qwen3-8b', model: 'qwen3-8b', use_local: true }], default: 'here' };
    const page = await open(t, 'models/rules', { state: body(routing({ policy: local })) });
    assert.equal(page.$('[data-rules-fallback]').textContent, 'If the router picks no model, the rules use their default. '
        + 'If routing fails or the budget rules out that default, the task starts only if the chat’s usual model runs on this computer. '
        + 'If any recipient needs confirmation, the task won’t start.');
});

test('Save sends the draft as it was pressed, on the revision it stands on, and only the part this page owns', async (t) => {
    const page = await open(t, 'models/rules');
    const told = [];
    page.window.addEventListener('ouro:settings-updated', (event) => told.push(event.detail.keys));
    await page.type('Code and long research go to GLM.');
    await page.tick('memory', true);
    assert.deepEqual([page.saveLine(), page.$('[data-editor-discard]').hidden, page.handle.saveStatus()],
        ['Not saved yet. Use Save to apply your changes.', false, 'Not saved yet']);
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts, [{ if_unchanged: 'r5', policy: { ...structuredClone(POLICY), rules: 'Code and long research go to GLM.',
        reads: ['conversation', 'decisions', 'memory'] } }]);
    assert.deepEqual([page.saveLine(), page.$('[data-editor-discard]').hidden, page.handle.saveStatus(), told], ['Saved', true, '', [['OUROBOROS_MODEL_ROUTING']]]);
    // The default is a choice among the models; dropping it gives the role to the first left.
    const kimi = page.container.querySelectorAll('[data-default]').find((radio) => radio.dataset.default === 'glm');
    kimi.checked = true;
    await page.container.fire('change', { target: kimi });
    const warning = page.$('[data-lead-withdrawal]');
    assert.equal(warning.hidden, true, 'changing the default keeps both lead routes');
    await page.press(page.container.querySelectorAll('[data-drop]').find((button) => button.dataset.drop === 'glm'));
    assert.equal(warning.hidden, false);
    assert.match(warning.textContent, /ends before its next model call if its lead model loses approval\./);
    assert.match(warning.textContent, /change the model on its task card before saving\./);
    await page.press('[data-editor-save]');
    assert.equal(warning.hidden, true, 'a settled Save is no longer a prospective withdrawal');
    assert.deepEqual(page.server.posts.at(-1).policy.options.map((row) => row.id), ['kimi']);
    assert.deepEqual([page.server.posts.at(-1).if_unchanged, page.server.posts.at(-1).policy.default], ['r6', 'kimi']);
    await page.press('[data-form-remove]');
    assert.equal(page.asked.at(-1).title, 'Remove your model rules?');
    assert.match(page.asked.at(-1).body, /ends before its next model call\./);
    assert.match(page.asked.at(-1).body, /change the model on its task card before removing the rules\./);
});

test('a body that arrives while the owner types moves what the draft stands on and never a word of it', async (t) => {
    const page = await open(t, 'models/rules');
    await page.type('Everything long goes to GLM.');
    // Another window saved a skill's model: this part is as it was, so nothing is said.
    await page.push(body(routing({ revision: 'r6', tool_models: { notes: { model: KIMI, use_local: false, reads: [] } } })));
    assert.deepEqual([page.field().value, page.saveLine()], ['Everything long goes to GLM.', 'Not saved yet. Use Save to apply your changes.']);
    // Another window changed the rules themselves: the draft stays, and the owner is told.
    await page.push(body(routing({ revision: 'r7', policy: { ...structuredClone(POLICY), rules: 'Everything to Kimi.' } })));
    assert.deepEqual([page.field().value, page.saveLine()], ['Everything long goes to GLM.', 'Changed on another device. Discard changes to see it, or save yours.']);
    await page.press('[data-editor-discard]');
    assert.deepEqual([page.field().value, page.saveLine(), page.server.posts], ['Everything to Kimi.', '', []]);
});

test('a Save refused because the other part changed goes once more on the newest revision; one whose own part changed keeps the draft', async (t) => {
    const page = await open(t, 'models/rules');
    // Between the page's read and its Save, another window saved a skill's model.
    page.server.answers.push(() => {
        page.server.state = body(routing({ revision: 'r6', tool_models: { notes: { model: KIMI, use_local: false, reads: [] } } }));
        return response(STALE, 409);
    });
    await page.type('Short questions to Kimi.');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts.map((sent) => [sent.if_unchanged, sent.policy.rules, Object.hasOwn(sent, 'tool_models')]),
        [['r5', 'Short questions to Kimi.', false], ['r6', 'Short questions to Kimi.', false]]);
    assert.equal(page.saveLine(), 'Saved');
    assert.deepEqual(page.server.state.model_routing.tool_models, { notes: { model: KIMI, use_local: false, reads: [] } }, 'the other part is kept');
    // Now another window changes the rules themselves first: nothing is sent again, the draft stays.
    page.server.answers.push(() => {
        page.server.state = body(routing({ revision: 'r8', policy: { ...structuredClone(POLICY), rules: 'Everything to GLM.' } }));
        return response(STALE, 409);
    });
    await page.type('Short questions to Kimi, code to GLM.');
    await page.press('[data-editor-save]');
    assert.equal(page.server.posts.length, 3);
    assert.deepEqual([page.field().value, page.saveLine()], ['Short questions to Kimi, code to GLM.',
        'Not saved. It changed on another device. Discard changes to see it, or save again.']);
});

test('a Save whose answer never came is never sent again by itself: the next body that holds it says it was saved', async (t) => {
    const page = await open(t, 'models/rules');
    page.server.answers.push(async () => { throw new TypeError('Failed to fetch'); });
    await page.type('Research goes to GLM.');
    await page.press('[data-editor-save]');
    assert.match(page.saveLine(), /^Save not confirmed\. Nothing here was lost; press again to retry\./);
    assert.deepEqual([page.server.posts.length, page.handle.saveStatus(), page.field().value], [1, 'Save not confirmed', 'Research goes to GLM.']);
    await page.push(body(routing({ revision: 'r6', policy: { ...structuredClone(POLICY), rules: 'Research goes to GLM.' } })));
    assert.deepEqual([page.saveLine(), page.server.posts.length, page.handle.saveStatus()], ['Saved', 1, '']);
});

test('a model the server could not check refuses the Save in the owner\'s words, naming that model and its place', async (t) => {
    const page = await open(t, 'models/rules');
    page.server.answers.push(() => response({ saved: false, code: 'model_routing_invalid', error: 'lead glm: the model recipient is unavailable or unverified.' }, 400));
    await page.type('Code goes to GLM.');
    await page.press('[data-editor-save]');
    assert.equal(page.saveLine(), 'Not saved. glm-5.3 · OpenRouter could not be checked now: its connection or engine does not answer, or it has no saved key.');
    assert.equal(page.field().value, 'Code goes to GLM.');
});

test('rules that wait for the owner\'s answer stand over the form; Confirm sends what is saved, never the draft, with the answer given', async (t) => {
    const preview = { code: 'remote_recipient_preview', saved: false, recipients: { needed: true, fingerprint: 'fp-1', recipients: [
        { label: 'OpenRouter', source: 'openrouter', sends: [{ scope: 'router', role: 'Routing evaluator', model: QWEN, carries: 'The routing rules and the new request.' },
            { scope: 'lead', role: 'Lead model', model: GLM, carries: 'The full ordinary context for new work.', option: 'glm' }] }] } };
    orderedText(t);  // the disclosure's words beside its elements, as an engine keeps them
    const page = await open(t, 'models/rules', { state: body(routing({ policy_needs_confirmation: true, needs_confirmation: true })) });
    assert.deepEqual(page.obstacles(), ['unconfirmed']);
    assert.equal(page.$('[data-lead-withdrawal]').hidden, true, 'a pending profile does not identify a withdrawn lead');
    await page.type('A draft that is not ready.');
    page.server.answers.push(() => response(preview, 409));
    await page.press('[data-form-confirm]');
    assert.deepEqual(page.server.posts.map((sent) => sent.policy.rules), [POLICY.rules, POLICY.rules]);
    assert.deepEqual(page.server.posts.map((sent) => sent.recipient_confirmation), [undefined, { fingerprint: 'fp-1' }]);
    assert.equal(page.asked[0].title, 'What each model will receive');
    assert.match(page.asked[0].body, /ends before its next model call if its lead model loses approval\./);
    assert.match(page.asked[0].body, /change the model on its task card before saving\./);
    assert.deepEqual([page.obstacles(), page.field().value, page.handle.saveStatus()], [[], 'A draft that is not ready.', 'Not saved yet']);
    assert.match(page.toasts().at(-1), /^Model rules: Confirmed\. Your other changes are not saved yet\.$/);
});

test('declining what each model receives saves nothing and keeps the draft', async (t) => {
    const preview = { code: 'remote_recipient_unconfirmed', saved: false, recipients: { needed: true, fingerprint: 'fp-2', recipients: [
        { label: 'OpenRouter', source: 'openrouter', sends: [{ scope: 'lead', role: 'Lead model', model: KIMI, carries: 'The full ordinary context for new work.', option: 'kimi' }] }] } };
    orderedText(t);
    const page = await open(t, 'models/rules', { answer: async () => false });
    page.server.answers.push(() => response(preview, 409));
    await page.type('Everything to Kimi.');
    await page.press('[data-editor-save]');
    assert.deepEqual([page.server.posts.length, page.saveLine(), page.field().value], [1, 'Nothing was saved.', 'Everything to Kimi.']);
});

test('opened from a chat\'s model list, Save uses the rules there as this Save left them, and says whether the chat took them', async (t) => {
    const chosen = [];
    const took = { value: true };
    askForRules({ main: true, room: '', choose: async (saved) => { chosen.push([saved.revision, saved.policy.rules]); return took.value; } });
    const page = await open(t, 'models/rules');
    assert.equal(page.$('[data-editor-save]').textContent, 'Save and use in the Main chat');
    // Unchanged, Save only uses them, as the page shows them.
    took.value = false;
    await page.press('[data-editor-save]');
    assert.deepEqual([chosen, page.saveLine(), page.server.posts], [[['r5', POLICY.rules]],
        'The chat’s choice was not confirmed. Check its model before sending.', []]);
    // Changed, the chat takes the rules on the revision of this Save's own answer, never the one the page read.
    took.value = true;
    await page.type('Code goes to GLM.');
    await page.press('[data-editor-save]');
    assert.deepEqual([page.server.posts.map((sent) => sent.if_unchanged), chosen], [['r5'], [['r5', POLICY.rules], ['r6', 'Code goes to GLM.']]]);
    assert.deepEqual([page.saveLine(), page.$('[data-editor-save]').textContent], ['Saved. The Main chat is on your model rules now.', 'Save']);
    dictionary(t, page)({ 'Saved. {room} is on your model rules now.': 'Сохранено. {room}: теперь по вашим правилам.', 'code:routing.room.main': 'Основной чат' });
    assert.equal(page.saveLine(), 'Сохранено. Основной чат: теперь по вашим правилам.', 'and says it again in another language');
});

test('the readback of a lost Rules save changes no chat until the owner presses Save and use again', async (t) => {
    const chosen = [];
    askForRules({ main: true, room: '', choose: async (saved) => { chosen.push(saved.revision); return true; } });
    const page = await open(t, 'models/rules');
    const rules = 'Research goes to GLM.';
    page.server.answers.push(async () => {
        page.server.state = body(routing({ revision: 'r6', policy: { ...structuredClone(POLICY), rules } }));
        throw new TypeError('Failed to fetch');
    });
    await page.type(rules);
    await page.press('[data-editor-save]');
    assert.deepEqual([page.server.posts.length, chosen, page.saveLine()], [1, [], 'The rules are saved. Press Save and use to apply them to the chat.']);
    await page.press('[data-editor-save]');
    assert.deepEqual([page.server.posts.length, chosen], [1, ['r6']]);
});

test('a room that asked is named on the Save; rules opened to be edited ask nothing', async (t) => {
    askForRules({ main: false, room: 'Research', choose: async () => true });
    const page = await open(t, 'models/rules');
    assert.equal(page.$('[data-editor-save]').textContent, 'Save and use in Research');
    const language = dictionary(t, page);
    await page.type('Code goes to GLM');
    language({ 'Save and use in {room}': 'Сохранить и включить в «{room}»' });
    assert.deepEqual([page.$('[data-editor-save]').textContent, page.field().value, page.server.posts], ['Сохранить и включить в «Research»', 'Code goes to GLM', []],
        'another language says the Save again and leaves the rules being typed');
    language();
    askForRules(null);
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/rules' } });
    await settle();
    assert.equal(page.$('[data-editor-save]').textContent, 'Save');
});

test('a model picked twice is said to be here already, and again in another language, over a draft that is not saved yet', async (t) => {
    const page = await open(t, 'models/rules'), language = dictionary(t, page);
    page.window.ouroLayout = { layout: 'stack' };  // the phone's sheet stands at the foot: nothing is measured to place it
    page.routes.set('/api/ui/preferences', response({ model_recents: [{ model: GLM, use_local: false }] }));
    await page.type('Code goes to GLM');
    await page.press('[data-lead-add]');
    const list = page.document.body.querySelector('.model-sheet-list');
    await list.fire('click', { target: list.querySelector(`[data-row="route|${GLM}"]`) });
    const said = () => page.$('[data-lead-result]').textContent;
    const draft = () => [page.field().value, page.leads(), page.saveLine(), page.handle.unsaved(), page.server.posts.length];
    const typed = ['Code goes to GLM', ['glm-5.3', 'kimi-k3'], 'Not saved yet. Use Save to apply your changes.', true, 0];
    assert.deepEqual([said(), draft()], ['glm-5.3 is already here', typed]);
    language({ '{model} is already here': '{model} уже в списке' });
    assert.deepEqual([said(), draft()], ['glm-5.3 уже в списке', typed]);
    language();
    assert.deepEqual([said(), draft()], ['glm-5.3 is already here', typed]);
});

test('a skill\'s own model needs no router: it is chosen, read, confirmed and removed on its own, and the whole map goes', async (t) => {
    const other = { model: KIMI, use_local: false, reads: [] };
    const page = await open(t, 'models/skill/notes', { state: body(routing({ routers: [], policy: null, tools: [{ skill: 'notes', title: 'Notes' }],
        tool_models: { other } })) });
    assert.equal(page.$('.settings-page-lead').textContent, 'Notes can ask a model for its own work. It asks the one you choose here, and none until then.');
    assert.deepEqual([...new Set(page.titles)], ['Notes'], 'the page takes the skill\'s own name as its title, never a word to translate');
    assert.deepEqual([page.obstacles(), page.$('[data-form-remove]').hidden, page.checked()], [[], true, []]);
    assert.match(page.$('[data-tool-model]').textContent, /Not chosen yet\s*Choose a model/);
    await page.press('[data-editor-save]');
    assert.deepEqual([page.saveLine(), page.server.posts], ['Choose a model first.', []]);
    // Saved elsewhere: the untouched draft follows it.
    await page.push(body(routing({ revision: 'r6', routers: [], policy: null, tools: [{ skill: 'notes', title: 'Notes' }],
        tool_models: { other, notes: { model: GLM, use_local: false, reads: ['conversation'] } } })));
    assert.match(page.$('[data-tool-model]').textContent, /glm-5\.3/);
    assert.deepEqual([page.checked(), page.$('[data-form-remove]').hidden], [['conversation'], false]);
    await page.tick('attachments', true);
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts, [{ if_unchanged: 'r6', tool_models: { other, notes: { model: GLM, use_local: false, reads: ['conversation', 'attachments'] } } }]);
    // Its own answer is its own: the rules' do not wait.
    await page.push(body({ ...page.server.state.model_routing, tool_needs_confirmation: ['notes'], needs_confirmation: true }));
    assert.deepEqual(page.obstacles(), ['unconfirmed']);
    await page.press('[data-form-confirm]');
    assert.deepEqual(page.server.posts.at(-1).tool_models.notes, { model: GLM, use_local: false, reads: ['conversation', 'attachments'] });
    await page.press('[data-form-remove]');
    assert.equal(page.asked.at(-1).title, 'Stop using a model here?');
    assert.deepEqual(page.server.posts.at(-1).tool_models, { other }, 'removing it keeps another skill\'s model');
    assert.equal(page.saveLine(), 'Removed. This skill can no longer ask a model.');
});

const LEAD = '{skill} can ask a model for its own work. It asks the one you choose here, and none until then.';
const LEAD_RU = { [LEAD]: 'Навыку «{skill}» для его работы можно выбрать модель.' };

test('another language says a skill\'s opening words again around its name, over a draft that is not saved yet; a closed page hears it no longer', async (t) => {
    const page = await open(t, 'models/skill/briefs', { state: body(routing({ tools: [{ skill: 'briefs', title: 'Morning briefs' }],
        tool_models: { briefs: { model: GLM, use_local: false, reads: ['conversation'] } } })) });
    const language = dictionary(t, page);
    const lead = page.$('.settings-page-lead');
    await page.tick('memory', true);
    const kept = () => [page.$('.settings-page-lead') === lead, page.checked(), page.saveLine(), page.handle.unsaved(), page.server.posts.length, page.calls.length];
    const before = kept();
    assert.deepEqual(before.slice(1, 4), [['conversation', 'memory'], 'Not saved yet. Use Save to apply your changes.', true]);
    language(LEAD_RU);
    assert.equal(lead.textContent, 'Навыку «Morning briefs» для его работы можно выбрать модель.');
    language({});
    assert.equal(lead.textContent, LEAD.replace('{skill}', 'Morning briefs'), 'a dictionary without the sentence says it in English');
    assert.deepEqual(pendingMisses().filter((key) => key === LEAD || key.includes('briefs')), [LEAD], 'and asks for it without the skill\'s name');
    assert.deepEqual(kept(), before, 'the same line, the draft and its word as they stood; nothing read or sent');
    page.handle.unmount();
    language(LEAD_RU);
    assert.equal(lead.textContent, LEAD.replace('{skill}', 'Morning briefs'));
});

test('a skill\'s page that could not be read speaks the language chosen too, and takes the skill\'s name from the body that comes', async (t) => {
    const page = await open(t, 'models/skill/digest', { state: null, clock: false });
    const language = dictionary(t, page);
    const lead = page.$('.settings-page-lead');
    language(LEAD_RU);
    assert.deepEqual([page.$('[data-form-body]').hidden, lead.textContent], [true, 'Навыку «digest» для его работы можно выбрать модель.']);
    page.server.state = body(routing({ tools: [{ skill: 'digest', title: 'News digest' }] }));
    await page.press('[data-form-retry]');
    assert.deepEqual([page.$('[data-form-body]').hidden, page.$('.settings-page-lead') === lead, lead.textContent],
        [false, true, 'Навыку «News digest» для его работы можно выбрать модель.']);
});

test('a skill\'s page is titled by the skill\'s own name, which no dictionary changes or is asked for: its id, then the title a Retry brought', async (t) => {
    const env = setup(t), path = 'models/skill/recap', overlay = createTranslator();
    let state = null, header;
    env.routes.set('/api/state', async () => { if (!state) throw new TypeError('Failed to fetch'); return response(state); });
    const section = createSectionLevels({ place: 'settings', pane: new NodeStub(), title: settingsPageFor(path).title,
        onTitled: (level) => { header = level.literalTitle; } });  // settings.js paints the header's title from it
    t.after(() => section.destroy());
    const { el } = section.open(path);
    await settle();
    dictionary(t, env)({ recap: 'сводка' });  // a word of the interface spelled as the skill's id
    const titles = () => { overlay.applyAttribute(el, 'aria-label'); return [header, el.getAttribute('aria-label')]; };
    assert.deepEqual(titles(), ['recap', 'recap']);
    state = body(routing({ tools: [{ skill: 'recap', title: 'Weekly recap' }] }));
    await el.querySelector('.settings-page-body').fire('click', { target: el.querySelector('[data-form-retry]') });
    await settle();
    assert.deepEqual(titles(), ['Weekly recap', 'Weekly recap']);
    assert.deepEqual(pendingMisses().filter((key) => key.includes('recap')), []);
});

test('what a skill\'s Save came to is said again in another language, over the same draft: refused, failed at a later step, ticked meanwhile', async (t) => {
    const page = await open(t, 'models/skill/notes', { state: body(routing({ tools: [{ skill: 'notes', title: 'Notes' }],
        tool_models: { notes: { model: GLM, use_local: false, reads: [] } } })) });
    const language = dictionary(t, page);
    const ru = () => language({ 'Not saved. {why}': 'Не сохранено. {why}', 'Saved, but a later step failed: {why}': 'Сохранено, но дальше не вышло: {why}',
        '{model} could not be checked now: its connection or engine does not answer, or it has no saved key.': 'Сейчас не проверить {model}.',
        Saved: 'Сохранено', 'Your other changes are not saved yet.': 'Остальное ещё не сохранено.' });
    await page.tick('memory', true);
    page.server.answers.push(() => response({ saved: false, code: 'model_routing_invalid', error: 'plugin_tool notes: the model recipient is unavailable or unverified.' }, 400),
        () => response({ saved: true, error: 'Stage refused.' }, 500));
    await page.press('[data-editor-save]');
    assert.match(page.saveLine(), /^Not saved\. glm-5\.3 · OpenRouter could not be checked now/);
    ru();
    const line = page.$('[data-editor-result]'), words = line.firstChild;
    assert.deepEqual([page.saveLine(), line.dataset.tone, page.checked()], ['Не сохранено. Сейчас не проверить glm-5.3 · OpenRouter.', 'danger', ['memory']]);
    ru();
    assert.equal(line.firstChild, words, 'an update that changes no word here writes nothing');
    await page.press('[data-editor-save]');
    language();
    assert.deepEqual([page.saveLine(), page.checked()], ['Saved, but a later step failed: Stage refused.', ['memory']]);
    const saving = page.press('[data-editor-save]');
    await page.tick('conversation', true);
    await saving;
    assert.equal(page.saveLine(), 'Saved. Your other changes are not saved yet.');
    ru();
    assert.deepEqual([page.saveLine(), page.checked(), page.server.posts.length], ['Сохранено. Остальное ещё не сохранено.', ['conversation', 'memory'], 3]);
});

test('a fixed refusal of the server is asked for as the server\'s, and said again once the dictionary has it', async (t) => {
    const page = await open(t, 'models/rules'), language = dictionary(t, page);
    const unreadable = 'Ouroboros could not read settings.json, so nothing was saved.';
    language({});
    await page.type('Everything long goes to GLM.');
    page.server.answers.push(() => response({ saved: false, code: 'settings_unreadable', error: unreadable }, 409));
    await page.press('[data-editor-save]');
    assert.equal(page.saveLine(), `Not saved. ${unreadable}`);
    assert.deepEqual([pendingMisses('server'), pendingMisses().filter((key) => key.includes('settings.json'))], [[unreadable], []]);
    language({ 'Not saved. {why}': 'Не сохранено. {why}', [unreadable]: 'Файл настроек не читается.' });
    assert.deepEqual([page.saveLine(), page.field().value], ['Не сохранено. Файл настроек не читается.', 'Everything long goes to GLM.']);
});

test('a fresh dictionary is asked for the page\'s own sentences of a Save the draft outran, never for a model or a room they name', async (t) => {
    const page = await open(t, 'models/rules'), language = dictionary(t, page);
    page.ctx.stateSnapshots.latest = () => structuredClone(page.server.state);
    language({});
    const typedOver = async (text) => { await page.type(text); const saving = page.press('[data-editor-save]'); await page.type(`${text} Still typing.`); await saving; };
    await typedOver('One.');
    assert.equal(page.saveLine(), 'Saved. Your other changes are not saved yet.');
    assert.deepEqual(['Saved', 'Your other changes are not saved yet.'].filter((key) => !pendingMisses().includes(key)), []);
    askForRules({ main: false, room: 'Settings room', choose: async () => true });
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/rules' } });
    await settle();
    await typedOver('Two.');
    assert.equal(page.saveLine(), 'Saved. Settings room is on your model rules now. Your other changes are not saved yet.');
    assert.deepEqual([...pendingMisses(), ...pendingMisses('server')].filter((key) => /Settings room|glm|kimi/.test(key)), []);
});

test('a notice off the page names a skill as it is written and the rules in the interface\'s language', async (t) => {
    const tool = await open(t, 'models/skill/recap', { state: body(routing({ tools: [{ skill: 'recap', title: 'Recap' }],
        tool_models: { recap: { model: GLM, use_local: false, reads: [] } } })) });
    const refuse = async (page, act) => {
        page.ctx.onScreen = () => false;
        await act();
        page.server.answers.push(() => response(STALE, 409), () => response(STALE, 409));
        await page.press('[data-editor-save]');
        return page.toasts().at(-1);
    };
    const words = { Recap: 'Сводка', 'Model rules': 'Правила моделей' };
    dictionary(t, tool)(words);
    assert.match(await refuse(tool, () => tool.tick('memory', true)), /^Recap: Not saved\./);
    dictionary(t, tool)({});
    await refuse(tool, () => tool.tick('conversation', true));
    assert.deepEqual([pendingMisses().filter((key) => key.includes('Recap')), pendingMisses().some((key) => key.startsWith('Not saved. It changed'))], [[], true]);
    const rules = await open(t, 'models/rules');
    dictionary(t, rules)(words);
    assert.match(await refuse(rules, () => rules.type('Other words.')), /^Правила моделей: Not saved\./);
});

test('a skill that is off or asks no model says so over its saved model, with the way to Extensions', async (t) => {
    const page = await open(t, 'models/skill/notes', { state: body(routing({ routers: [], policy: null, tools: [],
        tool_models: { notes: { model: GLM, use_local: false, reads: [] } } })) });
    assert.deepEqual(page.obstacles(), ['gone']);
    assert.match(page.$('[data-form-state]').textContent, /This skill is off, not installed, or asks no model\./);
    await page.press('[data-door]');
    assert.deepEqual(page.opened, ['page:skills']);
});

test('Settings › Models has a card for the rules and each skill\'s model only where the server has them', async (t) => {
    const env = setup(t);
    let state = body();
    const watchers = new Set();
    const snapshots = { gate: async () => null, latest: () => structuredClone(state), retire() {},
        watch: (told) => { watchers.add(told); return () => watchers.delete(told); } };
    const opened = [];
    const container = new NodeStub();
    container.innerHTML = MODEL_RULES_CARD;
    const off = bindModelRulesCard(container, { ctx: { stateSnapshots: snapshots, openSettings: (to) => opened.push(to) } });
    t.after(off);
    await settle();
    const card = container.querySelector('[data-models-rules]');
    assert.equal(card.hidden, true, 'an older server: no card');
    state = body(routing({ tools: [{ skill: 'notes', title: 'Notes' }] }));
    watchers.forEach((told) => told());
    await settle();
    const doors = card.querySelectorAll('[data-rules-door]');
    assert.deepEqual(doors.map((door) => [door.dataset.rulesDoor, door.querySelector('.ui-row-title').textContent, door.querySelector('.settings-row-value').textContent]),
        [['models/rules', 'Model rules', '2 models, kimi-k3 by default'], ['models/skill/notes', 'Notes', 'No model']]);
    state = body(routing({ tools: [{ skill: 'notes', title: 'Notes' }], policy_needs_confirmation: true }));
    watchers.forEach((told) => told());
    await settle();
    const value = card.querySelectorAll('.settings-row-value')[0];
    assert.deepEqual([value.textContent, value.dataset.tone], ['Needs your confirmation', 'warn']);
    await card.fire('click', { target: card.querySelectorAll('[data-rules-door]')[0] });
    assert.deepEqual([opened, env.calls], [['models/rules'], []]);
    const language = dictionary(t, env), values = () => card.querySelectorAll('.settings-row-value').map((node) => node.textContent);
    language({ 'code:routing.state.unconfirmed': 'Ждёт вашего подтверждения', 'code:routing.tool.unset': 'Без модели' });
    assert.deepEqual([values(), env.calls], [['Ждёт вашего подтверждения', 'Без модели'], []], 'another language says the values again, with no read for it');
    off();
    language();
    assert.deepEqual(values(), ['Ждёт вашего подтверждения', 'Без модели'], 'a card put away hears it no longer');
});
