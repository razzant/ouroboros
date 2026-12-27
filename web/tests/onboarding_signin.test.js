// Setup's first step, how Ouroboros begins to think: the real step and the real helpers' controller over the page's core,
// with a host that answers the sign-ins, the key checks, the servers and the local model as a test says.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import { createSigninStep } from '../modules/onboarding_signin.js';
import { BOOTSTRAP, SUBSCRIPTION, openSetup, settle } from './helpers/setup_page.js';

const PLAN = 'claudexor::codex=gpt-test';
const CODE = { flow: 'chatgptDeviceCode', verificationUrl: 'https://auth.example/device', userCode: 'ABCD-1234' };
const LINK = { flow: 'oauth_url_input', verificationUrl: 'https://claude.example/authorize' };
const account = (harness, more = {}) => ({ profile: { profile_id: `${harness}-default`, harness_id: harness, enabled: true, credential_kind: 'config_dir_login', ...more.profile },
    status: { verification: more.verification || 'passed', availability: 'available' }, identity: {} });

/** The host: `signed` its accounts, `end` how the running sign-in ended, the rest one answer each. */
function host(more = {}) {
    const at = { signed: [], end: null, job: null, models: SUBSCRIPTION.catalog.items, test: { ok: true }, listed: [], local: { status: 'offline', runtime_status: 'ok', runtime_install: 'offered' }, sent: [], ...more };
    const job = () => (at.end ? { job_id: 'j1', job: { jobId: 'j1', harness: at.job.harness, state: at.end[0], outcome: { reason: at.end[1] } }, sequence: 2, cursor: 'x' }
        : { job_id: 'j1', job: { jobId: 'j1', harness: at.job.harness, state: 'waiting_for_input', phase: 'awaiting_user' }, sequence: 1, cursor: 'x', deviceCode: at.job.harness === 'codex' ? at.link || CODE : LINK });
    at.server = (call, body) => {
        const [method, url] = call.split(' '), path = url.split('?')[0];
        if (method !== 'GET') at.sent.push([method, path, body]);
        if (path === '/api/claudexor/status') return { body: { ...SUBSCRIPTION.status, profiles: { ...SUBSCRIPTION.status.profiles, profiles: at.signed.map((row) => (typeof row === 'string' ? account(row) : row)) } } };
        if (path.startsWith('/api/claudexor/login')) {
            if (method === 'POST' && at.refuse) return at.refuse;
            if (method === 'POST') Object.assign(at, { job: body, end: null });
            if (method === 'DELETE') at.end = ['cancelled', 'cancelled'];
            return { body: job() };
        }
        if (path === '/api/model-catalog') return { body: { items: url.includes('view=sources') ? [] : at.models, model_sources: SUBSCRIPTION.catalog.model_sources, errors: [], read_state: 'ok' } };
        if (path === '/api/onboarding/subagents/preview') {
            // As the server does: a Main that is named is nobody's to replace.
            const { model_settings, ...rest } = SUBSCRIPTION.preview;
            return { body: { ...rest, model_settings: body.subscriptionsConnected && !body.OUROBOROS_MODEL ? model_settings : {} } };
        }
        if (path === '/api/providers/test') return { body: at.test };
        if (path === '/api/openai-compatible/models') return { body: { models: at.listed, ...(at.windows && { windows: at.windows }) } };
        if (path === '/api/local-model/status') return { body: at.local };
        if (path === '/api/local-model/start') return at.start || { body: { status: 'starting' } };
        if (path === '/api/local-model/install-runtime') { at.local = { status: 'offline', runtime_status: 'installing', runtime_install: 'offered' }; return { body: { status: 'installing' } }; }
        if (path === '/api/local-model/stop') { at.local = { status: 'offline', runtime_status: 'ok', runtime_install: 'offered' }; return { body: { status: 'stopped' } }; }
        return undefined;
    };
    at.posts = (path) => at.sent.filter(([method, to]) => method === 'POST' && to === path).map(([, , body]) => body);
    return at;
}

async function open(t, at, options = {}) {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    let step = null, store = null;
    const page = await openSetup({ server: at.server, win: { location: { hostname: '127.0.0.1', origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', replace() {} } }, ...options,
        bootstrap: { supportsLocalRuntimeControls: true, contract: { ...BOOTSTRAP.contract, scopedModelCatalogs: true }, ...options.bootstrap },
        bodies: { signin(env) {
            store = createClaudexorStatusStore({ fetchImpl: (...args) => fetch(...args), doc: { hidden: false, addEventListener() {}, removeEventListener() {} } });
            step = createSigninStep({ ...env, agentsOptions: { ...env.agentsOptions, store } });
            return step;
        } } });
    t.after(() => { page.close(); store.dispose(); });
    const one = (selector) => page.root.querySelector(selector);
    return Object.assign(page, { one, signin: step,
        title: () => page.root.querySelectorAll('.step-title').map((node) => node.textContent)[0],
        copy: () => one('.step-copy')?.textContent,
        words: () => one('.sheet-body').textContent.replace(/\s+/g, ' '),
        async click(selector) { const node = one(selector); assert.ok(node && !node.disabled, `${selector} can be pressed`); node.click(); await settle(); },
        async type(selector, value) { const node = one(selector); node.value = value; node.dispatch('input'); node.dispatch('change'); await settle(); },
        async later(ms = 3000) { for (let passed = 0; passed < ms; passed += 500) { t.mock.timers.tick(500); await settle(); } } });
}
const GPT = '[data-sign-in="codex"]', CLAUDE = '[data-sign-in="claude"]';

test('the first face asks one thing: two buttons in words, the quiet doors, and nothing that reports a failed read', async (t) => {
    const page = await open(t, host());
    assert.equal(page.title(), 'Hi, I’m Ouroboros.');
    assert.match(page.copy(), /^I live on this computer, /, 'a page on this computer');
    assert.deepEqual([page.one(GPT).textContent, page.one(CLAUDE).textContent], ['Continue with ChatGPT', 'Continue with Claude Code']);
    assert.doesNotMatch(page.one(GPT).innerHTML + page.one(CLAUDE).innerHTML, /<svg/, 'names, not marks');
    assert.match(page.words(), /Your ChatGPT plan is enough\. No key needed\..*No plan\?.*API key.*Local model/);
    assert.deepEqual([page.shown(), page.fact('accounts')], [[], ''], 'nothing to continue with yet');
});

test('a page of a host elsewhere says so', async (t) => {
    const away = await open(t, host(), { win: { location: { hostname: 'box.example', origin: 'https://box.example', href: 'https://box.example/', search: '', replace() {} } } });
    assert.match(away.copy(), /^I live on this server, /);
});

test('ChatGPT: the code, the wait, and "You’re in." only once its plan lists a model; Start names that model', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click(GPT);
    assert.deepEqual(at.posts('/api/claudexor/login'), [{ harness: 'codex', login_flow: 'device_auth' }]);
    assert.equal(page.title(), 'Sign in to ChatGPT');
    assert.equal(page.one('[data-device-code]').textContent, 'ABCD-1234');
    assert.equal(page.one('[data-open-signin]').textContent, 'Copy code and open ChatGPT');
    assert.deepEqual(page.shown(), ['back-btn']);
    at.end = ['succeeded', 'ok'];
    at.signed = ['codex'];
    await page.later();
    assert.deepEqual([page.title(), page.copy()], ['You’re in.', 'I think with ChatGPT now. That’s enough to start.']);
    assert.match(page.one('[data-who]').textContent, /ChatGPT.*Thinks for me and my helpers.*Signed in/s);
    assert.equal(page.one('[data-agent-family="codex"]'), null, 'who thinks stands above the helpers, not among them');
    assert.deepEqual([page.fact('accounts'), page.env.draft().OUROBOROS_MODEL], ['ChatGPT', PLAN]);
    assert.deepEqual(page.shown(), ['skip-btn', 'next-btn']);
});

test('a plan without a model does not think: it is said, and Try again asks once more', async (t) => {
    const at = host({ signed: ['codex'], models: [] }), page = await open(t, at);
    await page.later(500);
    await page.click(GPT);
    assert.equal(at.posts('/api/claudexor/login').length, 0, 'an account that is signed in is not signed in twice');
    assert.equal(page.title(), 'I can’t think with ChatGPT yet');
    assert.match(page.words(), /ChatGPT lists no model yet.*Nothing is lost.*Try again.*Pick another way/);
    at.models = SUBSCRIPTION.catalog.items;
    await page.click('[data-again]');
    assert.equal(page.title(), 'You’re in.');
});

test('a sign-in given up before its start has answered is no helper being signed in: its row says it is ending', async (t) => {
    const at = host(), answer = at.server;
    let started = null;
    at.server = (call, body) => (call.startsWith('POST /api/claudexor/login') ? new Promise((resolve) => { started = () => resolve(answer(call, body)); }) : answer(call, body));
    const page = await open(t, at);
    await page.click(GPT);
    await page.press('back-btn');
    assert.match(page.words(), /Ending the sign-in…/);
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-or-v1-fixture');
    await page.click('[data-use="key"]');
    assert.equal(page.title(), 'You’re in.');
    const row = () => page.one('[data-agent-family="codex"]');
    assert.match(row().textContent, /Ending the sign-in/);
    assert.equal(row().querySelector('[data-agent-cancel]')?.disabled ?? true, true);
    started();
    await page.later();
    assert.deepEqual([at.sent.filter(([method]) => method === 'DELETE').length, /Connect/.test(row().textContent)], [1, true]);
});

test('Back in the middle of a sign-in ends it, says so, and leaves the draft as it was', async (t) => {
    const at = host(), page = await open(t, at), before = JSON.stringify(page.env.draft());
    await page.click(GPT);
    await page.press('back-btn');
    await page.later(500);
    assert.equal(at.sent.filter(([method]) => method === 'DELETE').length, 1);
    assert.equal(page.one('.signin-note').textContent, 'Sign-in cancelled. Nothing changed.');
    assert.deepEqual([JSON.stringify(page.env.draft()), page.title()], [before, 'Hi, I’m Ouroboros.']);
});

test('in the desktop app ChatGPT’s own page comes first and the code is one press away', async (t) => {
    const opened = [], at = host();
    const page = await open(t, at, { win: { pywebview: { api: { open_external_url: async (url) => { opened.push(url); return { ok: true }; } } }, location: { hostname: '127.0.0.1', origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/', search: '', replace() {} } } });
    at.link = { flow: 'chatgpt', verificationUrl: 'https://auth.example/authorize' };
    await page.click(GPT);
    assert.deepEqual(at.posts('/api/claudexor/login').map((body) => body.login_flow), ['browser_callback']);
    assert.deepEqual([page.one('[data-open-signin]').textContent, page.one('[data-device-code]')], ['Open ChatGPT', null]);
    await page.click('[data-open-signin]');
    await page.later(500);
    assert.deepEqual(opened, ['https://auth.example/authorize']);
    assert.match(page.words(), /Finish in the browser.*Waiting for ChatGPT/);
    at.link = null;
    await page.click('[data-login-other-way]');
    await page.later(500);
    assert.deepEqual(at.posts('/api/claudexor/login').map((body) => body.login_flow), ['browser_callback', 'device_auth']);
    assert.equal(page.one('[data-device-code]').textContent, 'ABCD-1234');
});

test('another sign-in found open is shown by the ordinary card, in the page’s own name and without a mark', async (t) => {
    const at = host(), page = await open(t, at), serve = at.server;
    at.refuse = { status: 409, body: { error: 'another codex login job is active', context: { active_login: { job_id: 'j0', profile_id: null, transport: 'daemon', state: 'waiting_for_input' } } } };
    await page.click(GPT);
    assert.ok(serve && page.one('[data-login-observed]'));
    assert.match(page.words(), /Another ChatGPT sign-in is already open/);
    assert.doesNotMatch(page.one('.sheet-body').innerHTML, /harness-identity|Codex/);
});

test('a code nobody used: one sentence, a new code or another way', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click(GPT);
    at.end = ['timed_out', 'timed_out'];
    await page.later();
    assert.equal(page.title(), 'The code ran out of time');
    assert.match(page.words(), /Nothing is lost\./);
    assert.equal(page.one('[data-login-retry]').textContent, 'Get a new code');
    await page.click('[data-login-dismiss]');
    assert.equal(page.title(), 'Hi, I’m Ouroboros.');
});

test('Claude Code alone runs the helpers: the three ways to a mind stand there, and nobody goes on without one', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click(CLAUDE);
    assert.ok(page.one('[data-login-code-input]'), 'a page that shows a code has a place for it');
    at.end = ['succeeded', 'ok'];
    at.signed = ['claude'];
    await page.later();
    assert.deepEqual([page.title(), page.copy()], ['Claude can run my helpers.', 'To think myself I need ChatGPT, a key or a local model.']);
    assert.ok(page.one(GPT) && page.one('[data-turn="key"]') && page.one('[data-turn="local"]'));
    await page.rail('skills');
    assert.equal(page.step(), 'accounts');
    await page.click('[data-turn="key"]');
    await page.press('back-btn');
    assert.equal(page.title(), 'Claude can run my helpers.', 'back is where the door was');
});

test('a helper signed in later never becomes Main, and its row says it is signed in', async (t) => {
    const at = host({ signed: ['codex'] }), page = await open(t, at);
    await page.later(500);
    await page.click(GPT);
    await page.click('[data-agent-connect="claude"]');
    assert.equal(page.title(), 'You’re in.');
    assert.match(page.one('[data-agent-family="claude"]').textContent, /Waiting for Claude Code.*Cancel/s);
    at.end = ['succeeded', 'ok'];
    at.signed = ['claude', 'codex'];
    await page.later();
    assert.match(page.one('[data-agent-family="claude"]').textContent, /Does tasks and checks the work.*Signed in/s);
    assert.deepEqual([page.env.draft().OUROBOROS_MODEL, page.fact('accounts')], [PLAN, 'ChatGPT']);
});

test('several saved accounts: the person says which, and no unnamed sign-in starts', async (t) => {
    const saved = ['work', 'home'].map((id) => account('codex', { verification: 'failed', profile: { profile_id: id } }));
    const at = host({ signed: saved }), page = await open(t, at);
    await page.later(500);
    await page.click(GPT);
    assert.equal(page.title(), 'Which ChatGPT account?');
    assert.equal(at.posts('/api/claudexor/login').length, 0);
    await page.click('[data-account="home"]');
    assert.deepEqual(at.posts('/api/claudexor/login'), [{ harness: 'codex', login_flow: 'device_auth', profile_id: 'home' }]);
});

test('a key is the form’s until it is used; a refused one is not usable, and one left behind is not sent', async (t) => {
    const at = host({ test: { ok: false, error: 'Invalid key' } }), page = await open(t, at);
    await page.click('[data-turn="key"]');
    assert.equal(page.one('[data-use="key"]').disabled, true);
    await page.type('[data-first]', 'sk-or-v1-fixture');
    assert.match(page.words(), /OpenRouter rejected this key/);
    assert.deepEqual([page.one('[data-use="key"]').disabled, page.env.draft().OPENROUTER_API_KEY], [true, '']);
    at.test = { ok: true };
    await page.type('[data-first]', 'sk-or-v1-other');
    await page.press('back-btn');
    assert.equal(page.env.draft().OPENROUTER_API_KEY, '');
    await page.click('[data-turn="key"]');
    await page.click('[data-use="key"]');
    assert.deepEqual([page.title(), page.env.draft().OPENROUTER_API_KEY, page.env.thinking().source], ['You’re in.', 'sk-or-v1-other', 'openrouter'], 'what was typed is still there');
    assert.match(page.one('[data-who]').textContent, /OpenRouter.*paid by use.*Key works/s);
    assert.equal(at.posts('/api/providers/test').length, 2, 'one question for each draft of the key');
});

test('a key that looks like another provider’s is asked about nowhere until the person says whose it is', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-ant-fixture');
    assert.match(page.words(), /This looks like an Anthropic key/);
    assert.deepEqual([at.posts('/api/providers/test'), page.one('[data-use="key"]').disabled], [[], true]);
    await page.click('[data-key-use]');
    assert.equal(page.one('[data-provider]').textContent, 'Anthropic');
    assert.deepEqual(at.posts('/api/providers/test').map((body) => [body.provider_id, body.overrides.ANTHROPIC_API_KEY]), [['anthropic', 'sk-ant-fixture']]);
    await page.click('[data-use="key"]');
    assert.deepEqual([page.env.draft().ANTHROPIC_API_KEY, page.env.draft().OPENROUTER_API_KEY], ['sk-ant-fixture', '']);
});

test('Change opens the ways again and loses nothing: a way that fails goes back to the one that thought', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-or-v1-fixture');
    await page.click('[data-use="key"]');
    await page.click('[data-turn="home"]');
    assert.equal(page.copy(), 'OpenRouter thinks for me now. Pick another way or go back.');
    Object.assign(at, { signed: ['codex'], models: [] });
    await page.click(GPT);
    if (page.title() !== 'I can’t think with ChatGPT yet') { at.end = ['succeeded', 'ok']; await page.later(); }
    assert.equal(page.title(), 'I can’t think with ChatGPT yet');
    await page.click('[data-other]');
    assert.equal(page.copy(), 'OpenRouter thinks for me now. Pick another way or go back.');
    assert.deepEqual([page.env.draft().OPENROUTER_API_KEY, page.env.thinking().state], ['sk-or-v1-fixture', 'ready']);
    await page.press('back-btn');
    assert.equal(page.title(), 'You’re in.');
});

test('an own server: its models are listed, it is asked once, and one that does not answer may be used all the same', async (t) => {
    const at = host({ listed: ['big', 'small'], test: { ok: false, error: 'Could not reach provider' } }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.click('[data-turn="server"]');
    await page.click('[data-use="server"]');
    assert.match(page.words(), /Start the address with http/);
    await page.type('[data-form="url"]', 'http://lab.test:11434/v1/');
    assert.match(page.words(), /Pick one of its 2 models or type a name\./);
    await page.click('[data-use="server"]');
    assert.match(page.words(), /Name the model I should use\./);
    await page.type('[data-form="serverModel"]', 'big');
    await page.click('[data-use="server"]');
    assert.equal(at.posts('/api/providers/test').length, 1);
    assert.equal(page.one('[data-use="server"]').textContent, 'Use it anyway');
    assert.deepEqual(page.env.draft().OUROBOROS_CONNECTIONS, []);
    await page.click('[data-use="server"]');
    assert.equal(page.title(), 'You’re in.');
    const { OUROBOROS_CONNECTIONS: [row], OUROBOROS_MODEL } = page.env.draft();
    assert.deepEqual([row.kind, row.base_url, row.label], ['openai-compatible', 'http://lab.test:11434/v1', 'lab.test:11434']);
    assert.equal(OUROBOROS_MODEL, `openai-compatible@${row.name}::big`);
});

test('an own server that states too small a window says so under the model before it is used', async (t) => {
    const at = host({ listed: ['big', 'small'], windows: { big: 128000, small: 8192 } }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.click('[data-turn="server"]');
    await page.type('[data-form="url"]', 'http://lab.test:11434/v1');
    await page.type('[data-form="serverModel"]', 'small');
    assert.match(page.one('[data-models-said]').textContent, /Too small for Ouroboros: its context window is 8K, it needs about 45K to start/);
    await page.type('[data-form="serverModel"]', 'big');
    assert.match(page.one('[data-models-said]').textContent, /Pick one of its 2 models/);
});

test('Kimi stands among the keys: a fixed address, a key and the model by name', async (t) => {
    const at = host({ listed: ['kimi-one'] }), page = await open(t, at);
    await page.click('[data-turn="key"]');
    await page.click('[data-provider]');
    page.doc.body.querySelectorAll('[role="menuitemradio"]').find((item) => item.textContent === 'Kimi').click();
    await settle();
    await page.type('[data-form="kimiKey"]', 'fixture');
    assert.equal(page.one('[data-form="kimiModel"]').value, 'kimi-one', 'the only model it lists is filled in');
    await page.click('[data-use="server"]');
    const [row] = page.env.draft().OUROBOROS_CONNECTIONS;
    assert.deepEqual([page.title(), row.profile, row.base_url, row.api_key], ['You’re in.', 'kimi-code', 'https://api.kimi.ai/coding/v1', 'fixture']);
    assert.match(page.one('[data-who]').textContent, /on your membership.*Key works/s);
});

test('what the install already holds and no model names yet is used as it stands: a Kimi key, a server\'s address', async (t) => {
    const kimi = { kind: 'openai-compatible', name: 'kimi-code', label: 'Kimi Code', profile: 'kimi-code', base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixt***' };
    const lab = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.test/v1', api_key: 'fixl***' };
    const at = host({ listed: ['kimi-one'] }), page = await open(t, at, { state: { connections: [kimi, lab], mainModel: '' } });
    assert.equal(page.title(), 'Hi, I’m Ouroboros.');
    await page.click('[data-turn="key"]');
    await page.click('[data-provider]');
    page.doc.body.querySelectorAll('[role="menuitemradio"]').find((item) => item.textContent === 'Kimi').click();
    await settle();
    assert.equal(page.one('[data-form="kimiKey"]').getAttribute('placeholder'), 'Saved. Paste another to replace it');
    await page.click('[data-use="server"]');
    assert.deepEqual([page.title(), page.env.draft().OUROBOROS_MODEL], ['You’re in.', 'openai-compatible@kimi-code::kimi-one']);
    assert.deepEqual(page.env.draft().OUROBOROS_CONNECTIONS, [kimi, lab], 'no second key');
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="local"]');
    await page.click('[data-turn="server"]');
    assert.equal(page.one('[data-form="url"]').getAttribute('value'), 'http://lab.test/v1');
});

test('a local model: Get installs what is missing, says how far it is, keeps the steps open and Start waiting', async (t) => {
    const at = host({ local: { status: 'offline', runtime_status: 'missing', runtime_install: 'offered' } }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    assert.match(page.one('[data-model="qwen35-9b"]').textContent, /Qwen3\.5-9B.*5\.7 GB to download · 12\.7 GB of memory/s);
    assert.match(page.one('[data-model="qwen38-27b"]').textContent, /at least 19 GB of memory/, 'measured at a smaller window than it opens with');
    assert.doesNotMatch(page.one('[data-model="qwen36-35b-a3b"]').textContent, /memory/, 'not measured, not said');
    await page.click('[data-get="qwen35-9b"]');
    const [{ start_after_install: launch }] = at.posts('/api/local-model/install-runtime');
    assert.deepEqual([launch.source, launch.filename, launch.n_ctx, launch.port], ['unsloth/Qwen3.5-9B-GGUF', 'Qwen3.5-9B-Q4_K_M.gguf', 80000, 8766]);
    assert.equal(at.posts('/api/local-model/start').length, 0);
    assert.match(page.words(), /Installing what runs it/);
    at.local = { status: 'downloading', runtime_status: 'ok', download_progress: 0.5 };
    await page.later();
    assert.match(page.one('[data-model="qwen35-9b"]').textContent, /2\.9 of 5\.7 GB|2\.8 of 5\.7 GB/);
    assert.equal(page.fact('accounts'), 'Qwen3.5-9B · 50%');
    await page.press('skip-btn');
    assert.equal(page.step(), 'summary');
    await page.press('next-btn');
    assert.deepEqual([page.step(), page.posted.length], ['summary', 0]);
    assert.match(page.said(), /I’ll start as soon as my model is ready: 2\.[89] of 5\.7 GB\./);
    await page.press('back-btn');
    assert.equal(page.said(), '', 'leaving Review takes the press back');
    await page.press('next-btn');
    at.local = { status: 'loading', runtime_status: 'ok' };
    await page.later();
    assert.equal(page.posted.length, 0, 'nothing starts by itself');
    await page.press('next-btn');
    assert.match(page.said(), /ready: Loading into memory\./);
    at.local = { status: 'ready', runtime_status: 'ok' };
    await page.later();
    assert.deepEqual([page.posted.length, page.posted[0]?.LOCAL_ROUTING_MODE], [1, 'all'], 'the press goes on by itself');
});

test('a local model that fails under a pressed Start says so where it can be tried again', async (t) => {
    const at = host({ local: { status: 'offline', runtime_status: 'ok' } }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    at.local = { status: 'loading', runtime_status: 'ok' };
    await page.click('[data-get="qwen35-9b"]');
    await page.press('skip-btn');
    await page.press('next-btn');
    at.local = { status: 'error', error: 'Not enough memory', runtime_status: 'ok' };
    await page.later();
    assert.deepEqual([page.step(), page.posted.length], ['accounts', 0]);
    assert.match(page.said(), /My model did not start: .*Not enough memory/);
    assert.match(page.one('[data-model="qwen35-9b"]').textContent, /Try again/);
});

test('a local model that did not start says why; Stop gives the way back to what thought before', async (t) => {
    const at = host({ signed: ['codex'] }), page = await open(t, at);
    await page.later(500);
    await page.click(GPT);
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="local"]');
    at.start = { status: 500, body: { error: 'Not enough memory' } };
    at.local = { status: 'error', error: 'Not enough memory', runtime_status: 'ok' };
    await page.click('[data-get="qwen35-9b"]');
    assert.match(page.one('[data-model="qwen35-9b"]').textContent, /Not enough memory.*Try again/s);
    at.start = null;
    at.local = { status: 'loading', runtime_status: 'ok' };
    await page.click('[data-get="qwen35-9b"]');
    await page.click('[data-stop]');
    assert.equal(at.posts('/api/local-model/stop').length, 1);
    assert.deepEqual([page.env.thinking().name, page.env.draft().OUROBOROS_MODEL, page.env.draft().LOCAL_MODEL_SOURCE], ['ChatGPT', PLAN, '']);
});

test('where Ouroboros was set up before the step opens on who thinks, and says when he cannot', async (t) => {
    const at = host(), saved = { mainModel: PLAN, automaticModels: [] };
    const page = await open(t, at, { fresh: false, state: saved });
    await page.later(500);
    assert.deepEqual([page.title(), page.copy()], ['I can’t think right now.', 'ChatGPT is not connected here.']);
    at.signed = ['codex'];
    await page.signin.agents.refreshStatus();
    await settle();
    assert.equal(page.title(), 'You’re in.', 'the account came with a later read');
});
