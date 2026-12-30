// First-run setup's core: the four steps and their one door forward, the one choice of who thinks, and what Start
// sends on a new install and where Ouroboros was set up before. The bodies of the steps have tests of their own.
import assert from 'node:assert/strict';
import test from 'node:test';

import { BOOTSTRAP, SUBSCRIPTION, openSetup, receipt, settle, signedIn } from './helpers/setup_page.js';

const PLAN = 'claudexor::codex=gpt-test';
const plans = (rows = SUBSCRIPTION.catalog.items, sources = SUBSCRIPTION.catalog.model_sources) => (call) => {
    if (call.startsWith('GET /api/model-catalog?view=sources')) return { body: { items: [], model_sources: sources, errors: [], read_state: 'ok' } };
    if (call.startsWith('GET /api/model-catalog?source_id=')) return { body: { items: rows, model_sources: sources, errors: [], read_state: 'ok' } };
    return undefined;
};
const MODELS = ['OUROBOROS_MODEL', 'OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL_VISION', 'OUROBOROS_MODEL_FALLBACKS'];
const models = (body) => MODELS.map((key) => body[key]);
const scoped = { contract: { ...BOOTSTRAP.contract, scopedModelCatalogs: true } };
// One page at a time holds the globals: the next one opened in a test puts the last one away first.
let last = null;
const page = async (t, open) => {
    last?.close();
    last = null;
    const mine = last = await open();
    t.after(() => { if (last === mine) { mine.close(); last = null; } });
    return mine;
};

test('four steps, in order, with what is chosen under each; one the server does not offer is not drawn', async (t) => {
    const shown = await page(t, () => openSetup({ bodies: { limits: () => ({ rail: () => 'Advanced' }) } }));
    const rows = () => shown.root.querySelectorAll('.wizard-step').map((row) => row.dataset.step);
    assert.deepEqual(rows(), ['accounts', 'skills', 'budget', 'summary']);
    assert.deepEqual([shown.step(), shown.fact('budget'), shown.fact('accounts')], ['accounts', 'Advanced', '']);
    const without = await page(t, () => openSetup({ bootstrap: { stepOrder: BOOTSTRAP.stepOrder.filter((id) => id !== 'skills') } }));
    assert.deepEqual(without.root.querySelectorAll('.wizard-step').map((row) => row.dataset.step), ['accounts', 'budget', 'summary']);
});

test('nobody goes on before somebody can think; then every step is open, Back keeps the draft and the rail walks', async (t) => {
    const shown = await page(t, () => openSetup());
    assert.ok(shown.root.querySelectorAll('.wizard-step').slice(1).every((row) => row.disabled));
    await shown.press('next-btn');
    assert.deepEqual([shown.step(), shown.said()], ['accounts', 'Choose how I think first.']);
    shown.env.state.openrouterKey = 'sk-or-v1-fixture';
    await shown.env.think({ kind: 'key', source: 'openrouter', name: 'OpenRouter' });
    assert.deepEqual([shown.said(), shown.fact('accounts')], ['', 'OpenRouter']);
    await shown.press('skip-btn');
    assert.deepEqual([shown.step(), shown.shown()], ['summary', ['back-btn', 'next-btn']]);
    await shown.rail('skills');
    assert.deepEqual([shown.step(), shown.shown()], ['skills', ['back-btn', 'skip-btn', 'next-btn']]);
    await shown.press('back-btn');
    assert.equal(shown.step(), 'accounts');
    assert.equal(shown.env.draft().OPENROUTER_API_KEY, 'sk-or-v1-fixture');
});

test('every way forward runs the same checks: Skip, a step in the rail and Start stop where the wrong number is', async (t) => {
    let wrong = '';
    const shown = await page(t, () => signedIn({ bodies: { limits: () => ({ hold: () => wrong }) } }));
    wrong = 'The limit must be a number.';
    await shown.rail('summary');
    assert.deepEqual([shown.step(), shown.said()], ['budget', wrong]);
    await shown.rail('accounts');
    await shown.press('skip-btn');
    assert.deepEqual([shown.step(), shown.said()], ['budget', wrong]);
    wrong = '';
    await shown.press('next-btn');
    assert.equal(shown.step(), 'summary');
    wrong = 'The limit must be a number.';
    await shown.press('next-btn');
    assert.deepEqual([shown.step(), shown.posted.length], ['budget', 0], 'Start asks again: nothing is sent');
});

test('a way forward pressed while a key is being tried goes on once it was taken', async (t) => {
    let then = null;
    const shown = await page(t, () => signedIn({ bodies: { signin: () => ({ waits: (go) => { if (then === false) return false; then = go; return true; }, waiting: () => (then ? 'Checking the key…' : '') }) } }));
    await shown.press('skip-btn');
    assert.deepEqual([shown.step(), shown.said(), shown.button('next-btn').disabled], ['accounts', 'Checking the key…', true]);
    const go = then;
    then = false;
    go();
    await settle();
    assert.equal(shown.step(), 'summary', 'the step that was pressed, not the next one');
});

test('a plan thinks once it lists a model: its own default, whatever another plan proposes first', async (t) => {
    const foreign = { ...SUBSCRIPTION.preview, model_settings: { ...SUBSCRIPTION.preview.model_settings, OUROBOROS_MODEL: 'claudexor::claude=opus', OUROBOROS_MODEL_LIGHT: 'claudexor::claude=opus' } };
    const shown = await page(t, () => openSetup({ bootstrap: scoped, server: plans(), agents: { answer: foreign } }));
    const going = shown.env.think({ kind: 'subscription', source: 'codex' });
    assert.equal(shown.env.thinking().state, 'reading');
    shown.agents.connect(['claude', 'codex'], ['claude', 'codex']);
    assert.deepEqual(await going, { ok: true, error: '' });
    const { state, name, model } = shown.env.thinking();
    assert.deepEqual([state, name, model], ['ready', 'ChatGPT', PLAN]);
    assert.equal(shown.env.draft().OUROBOROS_MODEL, PLAN, 'the other plan never becomes Main');
    shown.agents.answer = SUBSCRIPTION.preview;
    await shown.agents.refreshSubagentsPreview();
    assert.equal(shown.agents.asked.at(-1).OUROBOROS_MODEL, '', 'the server proposes the whole set for the plan');
    assert.deepEqual(models(shown.env.draft()), [PLAN, PLAN, '', '']);
});

test('a plan that is not signed in, or lists nothing, does not think, and the same press is Try again', async (t) => {
    let rows = [];
    const shown = await page(t, () => openSetup({ bootstrap: scoped, server: (call) => plans(rows)(call) }));
    shown.agents.connect(['codex']);
    const first = await shown.env.think({ kind: 'subscription', source: 'codex' });
    assert.deepEqual([first.ok, shown.env.thinking().state], [false, 'failed']);
    assert.match(first.error, /ChatGPT lists no model yet/);
    rows = SUBSCRIPTION.catalog.items;
    assert.equal((await shown.env.think({ kind: 'subscription', source: 'codex' })).ok, true);
    shown.agents.connect([], []);  // the account went away
    assert.deepEqual([shown.env.thinking().state, shown.env.thinking().error], ['failed', 'ChatGPT is not connected here.']);
});

test('the way pressed last is Main, and what the other ways typed is not sent', async (t) => {
    const shown = await page(t, () => signedIn({ bootstrap: scoped, server: plans() }));
    const { env } = shown;
    Object.assign(env.state, { localPreset: 'qwen35-9b', ...{ localSource: 'unsloth/Qwen3.5-9B-GGUF', localFilename: 'Qwen3.5-9B-Q4_K_M.gguf' } });
    await env.think({ kind: 'local' });
    assert.deepEqual([env.draft().OPENROUTER_API_KEY, env.draft().LOCAL_ROUTING_MODE, env.thinking().kind], ['', 'all', 'local']);
    assert.deepEqual(models(env.draft()).slice(1), ['', '', ''], 'the other roles follow the local model');
    env.state.anthropicKey = 'sk-ant-fixture';
    await env.think({ kind: 'key', source: 'anthropic' });
    const { main, light, fallback } = BOOTSTRAP.modelDefaults.anthropic;
    assert.deepEqual(models(env.draft()), [main, light, '', fallback]);
    assert.deepEqual([env.draft().LOCAL_MODEL_SOURCE, env.draft().LOCAL_ROUTING_MODE], ['', 'cloud']);
    shown.agents.connect(['codex']);
    await env.think({ kind: 'subscription', source: 'codex' });
    assert.deepEqual([env.draft().ANTHROPIC_API_KEY, env.draft().OUROBOROS_MODEL], ['', PLAN]);
    env.state.connections = [{ kind: 'openai-compatible', name: 'lab', base_url: 'https://lab.test/v1', api_key: 'k' }];
    await env.think({ kind: 'server', source: 'openai-compatible@lab', model: 'openai-compatible@lab::big' });
    assert.deepEqual([env.draft().OUROBOROS_MODEL, env.draft().OUROBOROS_CONNECTIONS.length], ['openai-compatible@lab::big', 1]);
    assert.equal((await env.think({ kind: 'server', source: 'openai-compatible@lab' })).error, 'Name the model to use.');
    env.state.openaiKey = 'sk-fixture';
    await env.think({ kind: 'key', source: 'openai' });
    assert.deepEqual(env.draft().OUROBOROS_CONNECTIONS, []);
});

test('a new install whose launch already gives it a key thinks with it at once and sends the seven steps\' whole draft', async (t) => {
    const { main } = BOOTSTRAP.modelDefaults.openrouter;
    const shown = await page(t, () => openSetup({ state: { openrouterKey: '***set***', mainModel: main } }));
    const { env } = shown, { kind, name, state, before } = env.thinking();
    assert.deepEqual([kind, name, state, before], ['key', 'OpenRouter', 'ready', null]);
    shown.agents.answer = SUBSCRIPTION.preview;
    shown.agents.connect(['codex']);
    await shown.agents.refreshSubagentsPreview();
    assert.equal(env.draft().OUROBOROS_MODEL, main, 'nobody pressed the plan');
    await shown.press('skip-btn');
    await shown.press('next-btn');
    assert.deepEqual([shown.posted[0]?.OUROBOROS_MODEL, shown.posted[0]?.propose_models.includes('OUROBOROS_MODEL')], [main, true]);
    for (const fresh of [true, false]) {
        const bare = await page(t, () => openSetup({ fresh }));
        assert.equal(bare.env.thinking(), null, 'the shipped route nobody chose, without a key, is nobody');
    }
});

test('a plan signed in for the helpers proposes itself as Main beside a local model or a key, and is not taken', async (t) => {
    const shown = await page(t, () => signedIn({ bootstrap: scoped, server: plans() }));
    const { env, agents } = shown;
    shown.agents.answer = SUBSCRIPTION.preview;  // the host takes the shipped route a local model runs under for no choice
    agents.connect(['codex']);
    for (const way of [{ kind: 'local' }, { kind: 'key', source: 'openrouter' }]) {
        Object.assign(env.state, way.kind === 'local' ? { localPreset: 'qwen35-9b', localSource: 'unsloth/Qwen3.5-9B-GGUF', localFilename: 'Qwen3.5-9B-Q4_K_M.gguf' }
            : { openrouterKey: 'sk-or-v1-fixture' });
        await env.think(way);
        await agents.refreshSubagentsPreview();
        assert.equal(env.thinking().kind, way.kind);
        assert.ok(models(env.draft()).every((model) => !model.startsWith('claudexor::')), `${way.kind}: ${models(env.draft())}`);
    }
});

test('a new install sends the whole draft with its proposals named; the caps and the folder are not setup\'s', async (t) => {
    const shown = await page(t, () => signedIn({ bodies: { limits: () => ({ payload: () => ({ OUROBOROS_MONTHLY_BUDGET_USD: 200 }) }) } }));
    await shown.press('skip-btn');
    await shown.press('next-btn');
    const [body] = shown.posted;
    const { main, light, fallback } = BOOTSTRAP.modelDefaults.openrouter;
    assert.deepEqual(models(body), [main, light, '', fallback]);
    assert.deepEqual([body.OPENROUTER_API_KEY, body.OUROBOROS_MONTHLY_BUDGET_USD, body.LOCAL_ROUTING_MODE], ['sk-or-v1-fixture', 200, 'cloud']);
    assert.deepEqual(body.OUROBOROS_SUBAGENTS, { enabled: true, items: [] });
    assert.deepEqual(body.assignments_if_unchanged, { read: 'now' });
    assert.ok(['OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL_FALLBACKS'].every((key) => body.propose_models.includes(key)));
    for (const key of ['TOTAL_BUDGET', 'OUROBOROS_PER_TASK_COST_USD', 'OUROBOROS_SKILLS_REPO_PATH', 'OUROBOROS_RUNTIME_MODE']) assert.ok(!(key in body), key);
    assert.deepEqual([shown.left, shown.agents.disposed], [['/'], true]);
});

test('each newcomer\'s roles are his own connection\'s: its defaults, its image model, no paid role beside a membership', async (t) => {
    const kimi = { kind: 'openai-compatible', name: 'kimi', profile: 'kimi_code', base_url: 'https://api.kimi.com/coding/v1', api_key: 'k' };
    const defaults = (name) => ['main', 'light', 'vision', 'fallback'].map((slot) => BOOTSTRAP.modelDefaults[name][slot]);
    for (const [way, typed, expected] of [
        [{ kind: 'key', source: 'openai' }, { openaiKey: 'k' }, defaults('openai-responses')],
        [{ kind: 'key', source: 'zai' }, { zaiKey: 'k', zaiPlan: 'coding' }, defaults('zai')],
        [{ kind: 'key', source: 'minimax' }, { minimaxKey: 'k', minimaxRegion: 'cn_zh' }, defaults('minimax')],
        [{ kind: 'key', source: 'openai-compatible@kimi', model: 'openai-compatible@kimi::k3' }, { connections: [kimi] }, ['openai-compatible@kimi::k3', '', '', '']],
    ]) {
        const shown = await page(t, () => openSetup());
        Object.assign(shown.env.state, typed);
        assert.deepEqual(await shown.env.think(way), { ok: true, error: '' }, way.source);
        assert.deepEqual(models(shown.env.draft()), expected, way.source);
        const [key, value] = Object.entries({ OPENAI_API_SURFACE: way.source === 'openai' ? 'responses' : '', ZAI_PLAN: typed.zaiPlan || '', MINIMAX_REGION: typed.minimaxRegion || '' }).find(([, word]) => word) || ['OUROBOROS_CONNECTIONS', [kimi]];
        assert.deepEqual(shown.env.draft()[key], value, 'its own region, plan or API goes with it');
    }
});

// Where Ouroboros was set up before: a plan thinks, an OpenRouter key and a pinned account are saved.
const USED = { openrouterKey: '***set***', mainModel: 'z-ai/glm-5.3', lightModel: '', visionModel: '', fallbackModel: 'z-ai/glm-5.3-flash', automaticModels: ['safetyModel'],
    modelAccounts: { main: 'work' }, totalBudget: 0, runtimeMode: 'pro', connections: [{ kind: 'openai', name: 'lab', api_key: '***set***' }], connections_if_unchanged: 'c1', role_tiers_if_unchanged: 't1' };
const DECLARED = ['attempt_id', 'client_surface', 'skipSubscriptionPresets', 'subscriptionsConnected'];
const changed = (body) => Object.keys(body).filter((key) => !DECLARED.includes(key)).sort();

test('a second run that changes nothing sends nothing but the facts of completion', async (t) => {
    // Nothing about the helpers was asked here, so no refusal about them holds this Start.
    const refusal = { programs: [{ harness: 'cursor', reason: 'empty' }], way: { names: ['cursor'], change: { leftOut: ['cursor'] } }, detail: '' };
    const shown = await page(t, () => openSetup({ fresh: false, state: USED, bootstrap: { consciousnessOffer: { ...BOOTSTRAP.consciousnessOffer, offered: false } },
        agents: { generatedPreviewReady: false, previewError: 'the engine is down', previewFailure: { code: 'main_without_access' }, refusal } }));
    assert.deepEqual([shown.env.thinking().state, shown.env.facts().agents.question], ['ready', null]);
    await shown.press('skip-btn');
    await shown.press('next-btn');
    assert.deepEqual(changed(shown.posted[0]), []);
    assert.equal(shown.env.failure(), null);
});

test('a saved plan goes on thinking while the engine does not answer, and one that lost its account is named', async (t) => {
    const state = { ...USED, mainModel: PLAN };
    const quiet = await page(t, () => openSetup({ fresh: false, state, bootstrap: scoped, server: plans(), agents: { accountsKnown: false } }));
    await quiet.press('skip-btn');
    assert.deepEqual([quiet.step(), quiet.fact('accounts')], ['summary', 'ChatGPT']);
    await quiet.press('next-btn');
    assert.deepEqual(changed(quiet.posted[0]), []);
    const lost = await page(t, () => openSetup({ fresh: false, state, bootstrap: scoped, server: plans() }));
    await lost.press('skip-btn');
    assert.deepEqual([lost.step(), lost.said()], ['accounts', 'ChatGPT is not connected here.']);
});

test('a second run sends what it changed and what belongs to it, nothing else', async (t) => {
    const run = async (change) => {
        const shown = await openSetup({ fresh: false, state: USED });
        try {
            await change(shown.env);
            await shown.press('skip-btn');
            await shown.press('next-btn');
            return shown.posted[0];
        } finally { shown.close(); }
    };
    assert.deepEqual(changed(await run((env) => { env.state.runtimeMode = 'light'; env.edited(); })), ['OUROBOROS_RUNTIME_MODE']);
    const other = await run(async (env) => { env.state.anthropicKey = 'sk-ant-fixture'; await env.think({ kind: 'key', source: 'anthropic' }); });
    assert.equal(other.OUROBOROS_MODEL, BOOTSTRAP.modelDefaults.anthropic.main);
    assert.deepEqual([other.LOCAL_ROUTING_MODE, other.OUROBOROS_MODEL_ACCOUNTS, other.role_tiers_if_unchanged], ['cloud', {}, 't1'], 'the account pinned for the old source goes');
    // The local file stays unsent: another window may have changed it since this page was read.
    for (const kept of ['LOCAL_MODEL_SOURCE', 'LOCAL_MODEL_FILENAME', 'LOCAL_MODEL_CHAT_FORMAT', 'LOCAL_MODEL_CONTEXT_LENGTH', 'LOCAL_MODEL_N_GPU_LAYERS', 'OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL_FALLBACKS', 'OPENROUTER_API_KEY', 'OUROBOROS_CONNECTIONS', 'OUROBOROS_SUBAGENTS']) assert.ok(!(kept in other), kept);
    const own = await run(async (env) => { env.state.localSource = '/models/own.gguf'; await env.think({ kind: 'local' }); });
    assert.deepEqual([own.LOCAL_MODEL_SOURCE, own.LOCAL_ROUTING_MODE, 'LOCAL_MODEL_CONTEXT_LENGTH' in own], ['/models/own.gguf', 'all', true]);
    assert.deepEqual(changed(await run(async (env) => {
        env.state.anthropicKey = 'sk-ant-fixture';
        await env.think({ kind: 'key', source: 'anthropic' });
        await env.think(null);
    })), [], 'taken back is not changed');
});

test('a replacement key guards the tier read even with the same model, without choosing Fast', async (t) => {
    const state = { ...USED, automaticModels: [], modelProcessingPreferences: { main: 'fast', light: 'fast' } };
    const shown = await page(t, () => openSetup({ fresh: false, state }));
    shown.env.state.openrouterKey = 'sk-or-v1-replacement';
    await shown.env.think({ kind: 'key', source: 'openrouter' });
    await shown.press('skip-btn');
    await shown.press('next-btn');
    assert.equal(shown.posted.length, 1);
    for (const sent of [shown.agents.asked.at(-1), shown.posted[0]]) {
        assert.equal(sent.OPENROUTER_API_KEY, 'sk-or-v1-replacement');
        assert.equal(sent.role_tiers_if_unchanged, 't1');
        assert.ok(!('OUROBOROS_MODEL' in sent || 'OUROBOROS_MODEL_PROCESSING_PREFERENCES' in sent || 'role_fast' in sent));
    }
});

test('a changed way says what thought before', async (t) => {
    const shown = await page(t, () => openSetup({ fresh: false, state: USED, bootstrap: scoped, server: plans() }));
    shown.agents.connect(['codex']);
    await shown.env.think({ kind: 'subscription', source: 'codex' });
    const { name, before } = shown.env.thinking();
    assert.deepEqual([name, before.name], ['ChatGPT', 'OpenRouter']);
    assert.equal(shown.agents.asked.at(-1).OUROBOROS_MODEL, PLAN, 'a saved Main is replaced by name: the server proposes none over it');
});

test('the same plan chosen again keeps the model, the account and the window that were saved for it', async (t) => {
    const saved = { ...USED, mainModel: 'claudexor::codex=picked', modelAccounts: { main: 'work', vision: 'work' }, modelContextWindows: { main: 150000 } };
    const rows = [...SUBSCRIPTION.catalog.items, { ...SUBSCRIPTION.catalog.items[1], id: 'picked', value: saved.mainModel, is_default: false }];
    const run = async (list) => {
        const shown = await page(t, () => openSetup({ fresh: false, state: saved, bootstrap: scoped, server: plans(list) }));
        shown.agents.connect(['codex']);
        assert.equal((await shown.env.think({ kind: 'subscription', source: 'codex', name: 'ChatGPT' })).ok, true);
        await shown.press('skip-btn');
        await shown.press('next-btn');
        return shown.posted[0];
    };
    assert.deepEqual(changed(await run(rows)), ['propose_models'], 'no role, no account, no window');
    const moved = await run(SUBSCRIPTION.catalog.items);  // the saved model is not listed any more: the plan's default
    assert.deepEqual([moved.OUROBOROS_MODEL, 'OUROBOROS_MODEL_ACCOUNTS' in moved], [PLAN, false], 'the account still offers it');
    const other = await run([{ ...SUBSCRIPTION.catalog.items[0] }]);
    assert.deepEqual(other.OUROBOROS_MODEL_ACCOUNTS, { vision: 'work' }, 'an account that does not offer the new model goes, no other');
});

test('a proposal made around another model of the same plan does not replace Main', async (t) => {
    const other = { ...SUBSCRIPTION.preview, model_settings: { ...SUBSCRIPTION.preview.model_settings, OUROBOROS_MODEL: 'claudexor::codex=other', OUROBOROS_MODEL_CONSCIOUSNESS: 'claudexor::codex=other' } };
    const shown = await page(t, () => openSetup({ bootstrap: scoped, server: plans(), agents: { answer: other } }));
    shown.agents.connect(['codex']);
    await shown.env.think({ kind: 'subscription', source: 'codex' });
    await shown.agents.refreshSubagentsPreview();
    assert.deepEqual([shown.env.draft().OUROBOROS_MODEL, shown.env.draft().OUROBOROS_MODEL_CONSCIOUSNESS], [PLAN, '']);
});

test('a key typed for a refused Start and taken out since is cleared by the next one', async (t) => {
    let refuse = true;
    const shown = await page(t, () => openSetup({ fresh: false, state: USED, server: (call) => (call.startsWith('POST /api/onboarding/complete') && refuse
        ? { status: 400, body: { saved: false, error: 'No.' } } : undefined) }));
    shown.env.state.deepseekKey = 'typed';
    shown.env.edited();
    await shown.press('skip-btn');
    await shown.press('next-btn');
    assert.deepEqual([shown.posted[0].DEEPSEEK_API_KEY, shown.said(), shown.env.failure().text], ['typed', 'No.', 'No.']);
    refuse = false;
    shown.env.state.deepseekKey = '';
    shown.env.edited();
    await shown.press('next-btn');
    assert.equal(shown.posted[1].DEEPSEEK_API_KEY, '');
});

test('Start waits for the helpers\' list of this draft, stops where it did not come and at a question, and sends nothing else', async (t) => {
    const shown = await page(t, () => signedIn({ bootstrap: scoped, server: plans() }));
    shown.agents.connect(['codex']);
    await shown.env.think({ kind: 'subscription', source: 'codex' });
    await shown.press('skip-btn');
    Object.assign(shown.agents, { generatedPreviewReady: false, previewPending: true });
    await shown.press('next-btn');
    assert.deepEqual([shown.said(), shown.button('next-btn').disabled, shown.posted.length], ['Getting ready to start…', true, 0]);
    Object.assign(shown.agents, { previewPending: false, previewError: 'The engine did not answer.', previewSaid: { raw: 'The engine did not answer.' } });
    shown.agents.previewSettled();
    await settle();
    assert.deepEqual([shown.said(), shown.posted.length], ['The engine did not answer.', 0]);
    Object.assign(shown.agents, { previewError: '', refusal: { programs: [], way: { names: ['codex'], change: { skip: true, leftOut: ['codex'] } }, detail: '' } });
    await shown.press('next-btn');
    assert.deepEqual([shown.said(), shown.posted.length, shown.shown()], ['Choose above how to go on.', 0, ['back-btn', 'next-btn']]);
    Object.assign(shown.agents, { refusal: null, generatedPreviewReady: true });
    await shown.press('next-btn');
    assert.equal(shown.posted.length, 1);
});

test('Start asks again for helpers that did not come, once for each press', async (t) => {
    const shown = await page(t, () => signedIn());
    await shown.press('skip-btn');
    const { agents } = shown;
    Object.assign(agents, { slow: true, generatedPreviewReady: false, previewSaid: { raw: 'no network' } });
    const answer = async (ready) => { Object.assign(agents, { previewPending: false, generatedPreviewReady: ready }); agents.previewSettled(); await settle(); };
    for (const ready of [false, true]) {
        const before = agents.asked.length;
        await shown.press('next-btn');
        assert.deepEqual([agents.asked.length, shown.said(), shown.button('next-btn').disabled], [before + 1, 'Getting ready to start…', true]);
        await answer(ready);
        assert.deepEqual([agents.asked.length, shown.said(), shown.posted.length], ready ? [before + 1, '', 1] : [before + 1, 'no network', 0]);
    }
});

test('a Start pressed while the helpers are still asked for goes on by itself; Back takes it back', async (t) => {
    const shown = await page(t, () => signedIn());
    await shown.press('skip-btn');
    for (const back of [true, false]) {
        shown.agents.previewPending = true;
        await shown.press('next-btn');
        if (back) { await shown.press('back-btn'); await shown.press('next-btn'); }
        shown.agents.previewPending = false;
        shown.agents.previewSettled();
        await settle();
        assert.equal(shown.posted.length, back ? 0 : 1);
    }
});

test('a settings file that stood before the first setup gets the proposed helpers; an own list and a used install do not', async (t) => {
    const items = { enabled: true, items: [] };
    for (const [offered, source, sent] of [[true, 'onboarding_default', true], [true, 'configured', false], [false, 'onboarding_default', false]]) {
        const shown = await page(t, () => openSetup({ fresh: false, state: { openrouterKey: '***set***' }, agents: { answer: { source, available_subagents: items } },
            bootstrap: { consciousnessOffer: { ...BOOTSTRAP.consciousnessOffer, offered } } }));
        await shown.press('skip-btn');
        await shown.press('next-btn');
        assert.equal('OUROBOROS_SUBAGENTS' in shown.posted[0], sent, `${offered} ${source}`);
    }
});

test('Review\'s ways out are sent with the next Start: no reviewers on purpose, Main at the default speed', async (t) => {
    const shown = await page(t, () => signedIn({ state: { modelProcessingPreferences: { main: 'ultrafast', light: 'fast' }, role_tiers_if_unchanged: 't1' } }));
    await shown.press('skip-btn');
    shown.env.recover.allowNoReviewers();
    await shown.env.recover.mainAtDefaultSpeed();
    await shown.press('next-btn');
    const [body] = shown.posted;
    assert.deepEqual([body.allow_empty_review_pool, body.OUROBOROS_MODEL_PROCESSING_PREFERENCES], [true, { light: 'fast' }]);
    assert.equal(body.role_tiers_if_unchanged, 't1');
    for (const draft of [...shown.agents.asked, body]) {
        for (const key of ['role_fast', 'agent_fast', 'agent_processing']) assert.ok(!(key in draft), key);
    }
});

// ---- The one Start and its unknown outcome -------------------------------------------------------------------------
const TIMEOUT = { status: 503, body: { code: 'settings_save_timeout', saved: null, error: 'still running' } };
/** Start answered by `posted(count)`; `attempts[id]` is what reading an attempt back says. */
function completion(posted, attempts = {}) {
    let count = 0;
    return (call) => {
        if (call.startsWith('POST /api/onboarding/complete')) { count += 1; return posted(count); }
        const id = call.match(/attempt=(.+)$/)?.[1];
        return id ? { body: attempts[id] || { saved: null } } : undefined;
    };
}
const atReview = async (t, options) => { const shown = await page(t, () => signedIn(options)); await shown.press('skip-btn'); return shown; };

test('an unknown save keeps the draft; Check status reads back this very attempt', async (t) => {
    const attempts = {};
    const shown = await atReview(t, { server: completion(() => TIMEOUT, attempts) });
    await shown.press('next-btn');
    assert.match(shown.said(), /The save result is unknown\. Your draft has not been discarded\./);
    assert.deepEqual([shown.button('next-btn').textContent, shown.button('next-btn').classList.contains('btn-primary'), shown.shown().includes('check-save-btn')], ['Retry save', false, true]);
    await shown.press('check-save-btn');
    assert.deepEqual([shown.calls.at(-1), shown.left], [`GET /api/onboarding/complete?attempt=${shown.posted[0].attempt_id}`, []]);
    assert.match(shown.said(), /This save is not confirmed\./);
    await shown.press('next-btn');  // a second attempt: the first one landing late confirms nothing of it
    assert.notEqual(shown.posted[0].attempt_id, shown.posted[1].attempt_id);
    attempts[shown.posted[0].attempt_id] = { saved: true, receipt: receipt() };
    await shown.press('check-save-btn');
    assert.deepEqual(shown.left, []);
    attempts[shown.posted[1].attempt_id] = { saved: true, receipt: receipt() };
    await shown.press('check-save-btn');
    assert.deepEqual([shown.left, shown.posted.length], [['/'], 2]);
});

test('a confirmed save whose values changed since does not finish setup', async (t) => {
    const attempts = {};
    const shown = await atReview(t, { server: completion(() => TIMEOUT, attempts) });
    await shown.press('next-btn');
    attempts[shown.posted[0].attempt_id] = { saved: true, receipt: receipt() };
    shown.env.state.runtimeMode = 'pro';
    shown.env.edited();
    await shown.press('check-save-btn');
    assert.match(shown.said(), /does not contain the values shown now/);
    assert.deepEqual([shown.left, shown.button('next-btn').textContent], [[], 'Start Ouroboros']);
});

test('a list of skills that came late asks for no second save', async (t) => {
    const attempts = {};
    let list = {};
    const shown = await atReview(t, { bodies: { skills: () => ({ payload: () => list }) }, server: completion(() => TIMEOUT, attempts) });
    await shown.press('next-btn');
    attempts[shown.posted[0].attempt_id] = { saved: true, receipt: receipt() };
    list = { starter_skills: ['builtin/one'] };
    shown.env.sync();
    await shown.press('check-save-btn');
    assert.deepEqual([shown.left, shown.posted.length], [['/'], 1]);
});

test('a retry refused while the earlier save still finishes keeps that save checkable', async (t) => {
    const attempts = {};
    const shown = await atReview(t, { server: completion((count) => (count === 1 ? TIMEOUT : { status: 409, body: { saved: false, code: 'settings_busy', error: 'Busy.' } }), attempts) });
    await shown.press('next-btn');
    await shown.press('next-btn');
    assert.match(shown.said(), /The earlier save may still be finishing/);
    attempts[shown.posted[0].attempt_id] = { saved: true, receipt: receipt() };
    await shown.press('check-save-btn');
    assert.deepEqual(shown.left, ['/']);
});

test('changed saved agents: Reload saved agents, then Start', async (t) => {
    const shown = await atReview(t, { server: completion((count) => (count === 1 ? { status: 409, body: { saved: false, code: 'settings_changed_elsewhere', error: 'Changed.' } } : undefined)) });
    await shown.press('next-btn');
    assert.ok(shown.shown().includes('reload-agents-btn'));
    await shown.press('reload-agents-btn');
    assert.match(shown.said(), /Saved agents reloaded/);
    assert.ok(!shown.shown().includes('reload-agents-btn'));
    await shown.press('next-btn');
    assert.deepEqual(shown.left, ['/']);
});

test('the receipt goes to whoever holds the page: the framing app, an older app\'s window, or this tab', async (t) => {
    const pro = (offered) => () => ({ body: receipt('pro', true), headers: offered ? { 'X-Ouroboros-First-Access': 'pro' } : {} });
    const messages = [], finished = [];
    const framed = await atReview(t, { server: completion(pro(true)), win: { parent: { postMessage: (message) => messages.push(message) } } });
    await framed.press('next-btn');
    assert.deepEqual(messages, [{ type: 'ouroboros:onboarding-complete', restart_required: true, runtime_mode: 'pro', runtime_label: 'Pro', restart_offered: true }]);
    assert.ok(framed.root.querySelector('.wizard-shell').hasAttribute('data-awake'), 'the sign wakes on the receipt');
    const older = await atReview(t, { server: completion(pro(true)), win: { pywebview: { api: { onboarding_finished: (message) => finished.push(message) } } } });
    await older.press('next-btn');
    assert.deepEqual([finished, older.left], [[{ ok: true, restart_required: true, runtime_mode: 'pro' }], []]);
    const tab = await atReview(t, { server: completion(pro(true)) });
    await tab.press('next-btn');
    assert.deepEqual(tab.left, ['/'], 'the main page carries the offered restart out');
    const used = await atReview(t, { server: completion(pro(false)) });
    await used.press('next-btn');
    assert.deepEqual([used.left, used.shown()], [[], ['open-app-btn']]);
    assert.equal(used.root.querySelector('.sheet-mood').textContent, 'I’m awake.');
    assert.match(used.root.textContent, /restart to apply it[\s\S]*Pro access applies from the next start/);
});

test('the language chosen in the corner is written only after setup is saved, and a busy writer keeps the page', async (t) => {
    let busy = true;
    const attempts = {};
    const shown = await atReview(t, { server: (call, body) => (call === 'POST /api/ui/i18n/language'
        ? (busy ? { status: 503, body: { error: 'busy' } } : { body: { language: 'de', entries: {} } }) : completion(() => TIMEOUT, attempts)(call, body)) });
    shown.env.state.languageChoice = 'de';
    await shown.press('next-btn');
    assert.ok(!shown.calls.includes('POST /api/ui/i18n/language'));
    assert.equal(shown.posted[0].client_surface.language, 'de');
    attempts[shown.posted[0].attempt_id] = { saved: true, receipt: receipt() };
    await shown.press('check-save-btn');
    assert.match(shown.said(), /could not switch the language yet/);
    busy = false;
    await shown.press('next-btn');
    assert.deepEqual([shown.left, shown.posted.length], [['/'], 1]);
});

test('an ordinary Start whose language finds the writer busy keeps the choice and tries that write alone, or opens without it', async (t) => {
    for (const [press, asked] of [['next-btn', 3], ['check-save-btn', 1]]) {
        let busy = 2;
        const shown = await atReview(t, { server: (call) => (call !== 'POST /api/ui/i18n/language' ? undefined
            : busy-- > 0 ? { status: 503, body: { error: 'busy' } } : { body: { language: 'de', entries: {} } }) });
        shown.env.state.languageChoice = 'de';
        await shown.press('next-btn');
        assert.deepEqual([shown.root.querySelector('.sheet-body').textContent.trim(), shown.said()], ['Setup is saved', 'My settings are busy, so I could not switch the language yet.']);
        assert.deepEqual(['next-btn', 'check-save-btn'].map((id) => shown.button(id).classList.contains('btn-primary')), [true, false]);
        assert.deepEqual([shown.shown().sort(), shown.button('next-btn').textContent, shown.button('check-save-btn').textContent], [['check-save-btn', 'next-btn'], 'Try again', 'Open without it']);
        assert.ok(shown.root.querySelectorAll('.wizard-step').filter((row) => !row.hasAttribute('aria-current')).every((row) => row.disabled), 'what is saved is not edited here');
        assert.deepEqual([shown.left, shown.env.state.languageChoice], [[], 'de']);
        while (!shown.left.length) await shown.press(press);
        assert.deepEqual([shown.posted.length, shown.calls.filter((call) => call === 'POST /api/ui/i18n/language').length], [1, asked], press);
    }
});

test('a Start that landed keeps saying Saving until the page leaves: nothing asks to try again what went well', async (t) => {
    const foot = [];
    const shown = await atReview(t, { server(call) {
        if (call !== 'POST /api/ui/i18n/language') return undefined;
        foot.push([shown.shown(), shown.button('next-btn').textContent, shown.button('next-btn').disabled]);
        return { body: { language: 'de', entries: {} } };
    } });
    shown.env.state.languageChoice = 'de';
    await shown.press('next-btn');
    while (!shown.left.length) await shown.press('next-btn');
    assert.deepEqual(foot, [[['back-btn', 'next-btn'], 'Saving...', true]]);
});

test('a skill whose source moved is asked again, and the page stays', async (t) => {
    const asked = [];
    const shown = await atReview(t, { bodies: { skills: () => ({ reconfirm: (items) => asked.push(items) }) },
        server: completion(() => ({ status: 409, body: { saved: false, code: 'starter_source_changed', error: 'Changed.', items: ['hub/one'] } })) });
    await shown.press('next-btn');
    assert.deepEqual([asked, shown.left], [[['hub/one']], []]);
});
