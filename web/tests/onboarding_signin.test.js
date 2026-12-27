// Setup's first step, how Ouroboros begins to think: the real step and the real helpers' controller over the page's core,
// with a host that answers the sign-ins, the key checks, the servers and the local model as a test says.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import { createSigninStep } from '../modules/onboarding_signin.js';
import { BOOTSTRAP, SUBSCRIPTION, openSetup, settle } from './helpers/setup_page.js';

const PLAN = 'claudexor::codex=gpt-test';
// The plan's list as the account signed in here offers it.
const LIST = SUBSCRIPTION.catalog.items.map((row) => ({ ...row, credential_profile_id: 'codex-default' }));
const model = (name, more = {}) => ({ ...LIST[0], id: name, name, value: `claudexor::codex=${name}`, is_default: false, ...more });
const CODE = { flow: 'chatgptDeviceCode', verificationUrl: 'https://auth.example/device', userCode: 'ABCD-1234' };
const LINK = { flow: 'oauth_url_input', verificationUrl: 'https://claude.example/authorize' };
const account = (harness, more = {}) => ({ profile: { profile_id: `${harness}-default`, harness_id: harness, enabled: true, credential_kind: 'config_dir_login', ...more.profile },
    status: { verification: more.verification || 'passed', availability: 'available' }, identity: {} });

/** The host: `signed` its accounts, `end` how the running sign-in ended, the rest one answer each. */
function host(more = {}) {
    const at = { signed: [], end: null, job: null, models: LIST, test: { ok: true }, listed: [], local: { status: 'offline', runtime_status: 'ok', runtime_install: 'offered' }, sent: [], ...more };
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
    const page = await openSetup({ server: (...call) => at.server(...call), win: { location: { hostname: '127.0.0.1', origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', replace() {} } }, ...options,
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
    at.models = LIST;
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
    assert.deepEqual([page.title(), page.copy()], ['Your server is saved.', 'Nothing answers at this address, so it is not tried yet. You can go on.']);
    assert.deepEqual([page.shown(), page.one('.signin-ready')], [['skip-btn', 'next-btn'], null], 'it is a way on, and no tick stands for it');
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

// ---- One address, one permission, one key ---------------------------------------------------------------------------
const server = async (page) => { await page.click('[data-turn="local"]'); await page.click('[data-turn="server"]'); };
const kimi = async (page) => {
    await page.click('[data-turn="key"]');
    await page.click('[data-provider]');
    page.doc.body.querySelectorAll('[role="menuitemradio"]').find((item) => item.textContent === 'Kimi').click();
    await settle();
};
/** The next Test waits until its answer is given: `answer()`. */
const slowTest = (at) => {
    const serve = at.server, held = [];
    at.server = (call, body) => (call === 'POST /api/providers/test' ? (at.sent.push(['POST', '/api/providers/test', body]), new Promise((resolve) => held.push((said) => resolve({ body: said })))) : serve(call, body));
    return async (said = { ok: true }) => { held.shift()(said); await settle(); };
};

test('another address starts clean: the key, the permission and the model given for one server never reach the next', async (t) => {
    const at = host({ listed: ['big', 'small'], test: { ok: false, code: 'ollama_guard_consent', error: 'The server does not show which program it runs.' } }), page = await open(t, at);
    await server(page);
    await page.type('[data-form="url"]', 'http://a.test/v1');
    await page.type('[data-form="serverKey"]', 'key-of-a');
    await page.type('[data-form="serverModel"]', 'big');
    await page.click('[data-use="server"]');
    assert.match(page.words(), /It does not say which program it runs, so I sent it nothing yet/);
    const box = () => page.one('[data-consent]');
    assert.equal(page.one('[data-server-consent]').hidden, false);
    box().checked = true;
    box().dispatch('change');
    at.sent.length = 0;
    await page.type('[data-form="url"]', 'http://b.test/v1');
    assert.deepEqual([page.one('[data-form="serverKey"]').value, page.one('[data-form="serverModel"]').value, box().checked, page.one('[data-server-consent]').hidden], ['', '', false, true]);
    assert.match(page.words(), /This is another address\. If it asks for a key, enter it again\./);
    assert.deepEqual(at.posts('/api/openai-compatible/models').map((body) => [body.baseUrl, body.apiKey]), [['http://b.test/v1', '']]);
    await page.type('[data-form="serverModel"]', 'small');
    at.test = { ok: true };
    await page.click('[data-use="server"]');
    assert.deepEqual(at.posts('/api/providers/test').map((body) => body.overrides), [{ base_url: 'http://b.test/v1', api_key: '' }]);
    assert.deepEqual(page.env.draft().OUROBOROS_CONNECTIONS.map((row) => [row.base_url, row.api_key, row.continue_unconfirmed]), [['http://b.test/v1', undefined, undefined]]);
});

test('an address pressed with Enter before its field was left starts clean too', async (t) => {
    const at = host({ listed: ['big', 'small'] }), page = await open(t, at);
    await server(page);
    await page.type('[data-form="url"]', 'http://a.test/v1');
    await page.type('[data-form="serverKey"]', 'key-of-a');
    await page.type('[data-form="serverModel"]', 'big');
    const url = page.one('[data-form="url"]');
    url.value = 'http://b.test/v1';
    url.dispatch('input');
    await page.click('[data-use="server"]');
    assert.deepEqual(at.posts('/api/providers/test'), [], 'its model is asked for first');
    assert.match(page.words(), /Name the model I should use\./);
});

test('Back from a form ends its question: an answer that comes later chooses nobody', async (t) => {
    const at = host({ listed: ['big'] }), answer = slowTest(at), page = await open(t, at);
    await server(page);
    await page.type('[data-form="url"]', 'http://a.test/v1');
    await page.click('[data-use="server"]');
    await page.press('back-btn');
    await page.press('back-btn');
    await answer();
    assert.deepEqual([page.title(), page.env.thinking(), page.env.draft().OUROBOROS_CONNECTIONS], ['Hi, I’m Ouroboros.', null, []]);
    await page.rail('summary');
    assert.equal(page.step(), 'accounts');
});

test('a refusal that names what to do is no way on: the same press asks again', async (t) => {
    const at = host({ listed: ['big'], test: { ok: false, code: 'ollama_guard_unavailable', error: 'Update Ollama to 0.30 or later.' } }), page = await open(t, at);
    await server(page);
    await page.type('[data-form="url"]', 'http://a.test/v1');
    for (const times of [1, 2]) {
        await page.click('[data-use="server"]');
        assert.equal(at.posts('/api/providers/test').length, times);
        assert.deepEqual([page.one('[data-use="server"]').textContent, page.env.thinking()], ['Use this server', null]);
        assert.match(page.words(), /Update Ollama to 0\.30 or later/);
    }
    at.test = { ok: true };
    await page.click('[data-use="server"]');
    assert.equal(page.title(), 'You’re in.');
});

test('a Kimi key its provider refused is never Main, and one of another provider goes nowhere before its owner says', async (t) => {
    const at = host({ listed: ['kimi-one'], test: { ok: false, error: 'Invalid key' } }), page = await open(t, at);
    await kimi(page);
    await page.type('[data-form="kimiKey"]', 'sk-or-v1-fixture');
    assert.match(page.words(), /This looks like an OpenRouter key/);
    assert.deepEqual([at.sent.filter(([method, path]) => method === 'POST' && /models|providers/.test(path)), page.one('[data-use="server"]').disabled], [[], true]);
    await page.click('[data-key-keep]');
    assert.equal(at.posts('/api/openai-compatible/models').length, 1, 'kept here, its models are asked for');
    for (const times of [1, 2]) {
        await page.click('[data-use="server"]');
        assert.deepEqual([at.posts('/api/providers/test').length, page.env.thinking()], [times, null]);
        assert.match(page.words(), /rejected this key/);
    }
    await page.type('[data-form="kimiKey"]', 'sk-or-v1-other');
    await page.click('[data-key-use]');
    assert.deepEqual([page.one('[data-provider]').textContent, page.one('[data-first]').value || page.one('[data-first]').getAttribute('value')], ['OpenRouter', 'sk-or-v1-other']);
    await page.type('[data-first]', 'sk-kimi-fixture');
    assert.match(page.words(), /This looks like a Kimi key/);
    await page.click('[data-key-use]');
    assert.equal(page.one('[data-provider]').textContent, 'Kimi');
});

test('GigaChat with a name and a password is as complete as with its key', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="key"]');
    await page.click('[data-provider]');
    page.doc.body.querySelectorAll('[role="menuitemradio"]').find((item) => item.textContent === 'GigaChat').click();
    await settle();
    await page.type('[id="gigachat-user"]', 'fixture');
    assert.equal(page.one('[data-use="key"]').disabled, true, 'a name alone is not');
    await page.type('[id="gigachat-password"]', 'fixture');
    await page.click('[data-use="key"]');
    const draft = page.env.draft();
    assert.deepEqual([page.title(), draft.GIGACHAT_USER, draft.GIGACHAT_PASSWORD, page.env.thinking().source], ['You’re in.', 'fixture', 'fixture', 'gigachat']);
    assert.match(page.one('[data-who]').textContent, /Key works/);
});

test('while a key is tried nobody goes on with the one before it; the refusal stands at its field', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-or-v1-fixture');
    await page.click('[data-use="key"]');
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="key"]');
    const answer = slowTest(at);
    await page.type('[data-first]', 'sk-or-v1-other');
    await page.click('[data-use="key"]');
    await page.rail('summary');
    assert.equal(page.step(), 'accounts');
    await answer({ ok: false, error: 'Invalid key' });
    assert.match(page.one('.signin-said').textContent, /OpenRouter rejected this key/);
    assert.equal(page.env.draft().OPENROUTER_API_KEY, 'sk-or-v1-fixture');
    await page.type('[data-first]', 'sk-or-v1-third');
    await page.click('[data-use="key"]');
    await answer();
    assert.deepEqual([page.title(), page.env.draft().OPENROUTER_API_KEY], ['You’re in.', 'sk-or-v1-third']);
});

test('which OpenAI API is the form’s choice until the key is used', async (t) => {
    const at = host(), page = await open(t, at, { fresh: false, state: { openrouterKey: '***set***', openaiKey: '***set***', openaiApiSurface: 'responses', mainModel: 'z-ai/glm-5.3', automaticModels: [] } });
    const openai = async () => {
        await page.click('[data-turn="home"]');
        await page.click('[data-turn="key"]');
        await page.click('[data-provider]');
        page.doc.body.querySelectorAll('[role="menuitemradio"]').find((item) => item.textContent === 'OpenAI').click();
        await settle();
        const strip = page.one('[data-connection-choice-value="chat_completions"]');
        strip.click();
        await settle();
    };
    const before = JSON.stringify(page.env.draft());
    await openai();
    await page.press('back-btn');
    await page.press('back-btn');
    assert.equal(JSON.stringify(page.env.draft()), before, 'looked at and left');
    await openai();
    await page.click('[data-use="key"]');
    assert.deepEqual([page.title(), page.env.draft().OPENAI_API_SURFACE], ['You’re in.', 'chat_completions']);
});

// ---- Which model, by whose account ----------------------------------------------------------------------------------
const two = (work = {}) => [account('codex', { verification: 'failed', profile: { profile_id: 'personal' } }), account('codex', { profile: { profile_id: 'work', ...work } })];
const lost = model('lost', { credential_profile_id: 'personal', is_default: true });

test('only what a signed-in, switched-on account offers counts: another account’s default is not his', async (t) => {
    const at = host({ signed: two(), models: [lost, model('solid', { credential_profile_id: 'work' })] }), page = await open(t, at);
    await page.later(500);
    await page.click(GPT);
    assert.deepEqual([page.title(), page.env.draft().OUROBOROS_MODEL], ['You’re in.', 'claudexor::codex=solid']);
});

test('where the plan’s default is not offered the person says which model, and that one is Main', async (t) => {
    const at = host({ signed: two(), models: [lost, model('one', { credential_profile_id: 'work' }), model('two', { credential_profile_id: 'work' })] }), page = await open(t, at);
    await page.later(500);
    await page.click(GPT);
    assert.equal(page.title(), 'Which model should I think with?');
    assert.deepEqual(page.root.querySelectorAll('[data-model-pick]').map((node) => node.textContent), ['one', 'two']);
    await page.rail('skills');
    assert.equal(page.step(), 'accounts');
    await page.click('[data-model-pick="claudexor::codex=two"]');
    assert.equal(page.title(), 'You’re in.');
    await page.press('skip-btn');
    await page.press('next-btn');
    assert.deepEqual([page.posted[0].OUROBOROS_MODEL, page.posted[0].propose_models.includes('OUROBOROS_MODEL')], ['claudexor::codex=two', false], 'picked by the person: nobody proposes over it');
});

test('a saved plan whose model is gone is not "in"; it is said, and the person goes on or picks another', async (t) => {
    const saved = { mainModel: 'claudexor::codex=old', automaticModels: [] };
    const at = host({ signed: ['codex'] }), page = await open(t, at, { fresh: false, state: saved });
    await page.later(500);
    assert.deepEqual([page.title(), page.copy()], ['I can’t think right now.', 'ChatGPT does not offer old here now.']);
    await page.press('skip-btn');
    assert.equal(page.step(), 'summary');
    await page.press('next-btn');
    assert.ok(!('OUROBOROS_MODEL' in page.posted[0]), 'untouched, it is not sent');
});

test('a saved plan pinned to an account is judged by what that account offers', async (t) => {
    const signed = ['personal', 'work'].map((id) => account('codex', { profile: { profile_id: id } }));
    const page = await open(t, host({ signed, models: [model('solid', { credential_profile_id: 'work' })] }), { fresh: false,
        state: { mainModel: 'claudexor::codex=solid', automaticModels: [], modelAccounts: { main: 'personal' } } });
    await page.later(500);
    assert.equal(page.copy(), 'ChatGPT does not offer solid here now.');
    await page.click('[data-turn="home"]');
    await page.click(GPT);
    assert.deepEqual([page.title(), page.env.draft().OUROBOROS_MODEL, page.env.draft().OUROBOROS_MODEL_ACCOUNTS], ['You’re in.', 'claudexor::codex=solid', {}]);
});

test('a saved plan whose list cannot be read stays, and is not called checked', async (t) => {
    const at = host({ signed: ['codex'] }), serve = at.server;
    at.server = (call, body) => (call.includes('source_id=codex') && at.dark ? { body: { items: [], model_sources: [], errors: [{ error: 'The plan did not answer' }], read_state: 'failed' } } : serve(call, body));
    at.dark = true;
    const page = await open(t, at, { fresh: false, state: { mainModel: PLAN, automaticModels: [] } });
    await page.later(500);
    assert.deepEqual([page.title(), page.copy()], ['I could not check ChatGPT.', 'It stays as it was, and you can go on.']);
    at.dark = false;
    await page.click('[data-again]');
    assert.deepEqual([page.title(), page.env.draft().OUROBOROS_MODEL], ['You’re in.', PLAN]);
});

test('a sign-in whose account cannot be read offers Try again, and a later read answers it', async (t) => {
    const at = host(), serve = at.server;
    at.server = (call, body) => (at.dark && call.startsWith('GET /api/claudexor/status') ? new Error('dropped') : serve(call, body));
    at.dark = true;
    const page = await open(t, at);
    await page.click(GPT);
    at.end = ['succeeded', 'ok'];
    at.signed = ['codex'];
    await page.later(9000);
    assert.match(page.words(), /I could not read your ChatGPT account just now.*Try again/);
    at.dark = false;
    await page.click('[data-again]');
    await page.later(500);
    assert.equal(page.title(), 'You’re in.');
});

test('a key nobody could try is said to be saved and not tried yet; a key with a limit says which', async (t) => {
    const at = host({ test: { ok: false, error: 'Could not reach provider' } }), page = await open(t, at);
    await page.click('[data-turn="key"]');
    assert.match(page.words(), /I check it with one short request the moment you paste it\./);
    await page.type('[data-first]', 'sk-or-v1-fixture');
    await page.click('[data-use="key"]');
    assert.deepEqual([page.title(), page.copy()], ['Your key is saved.', 'Could not reach OpenRouter, so it is not tried yet. You can go on.']);
    assert.deepEqual([page.one('.signin-ready'), page.one('.sheet-mood').textContent, page.shown()], [null, 'Still asleep.', ['skip-btn', 'next-btn']]);
    at.test = { ok: false, error: 'No credits' };
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-or-v1-other');
    await page.click('[data-use="key"]');
    assert.equal(page.copy(), 'This key has no credits. You can go on.');
});

test('keys saved under names of their own can be chosen when nobody has said which thinks', async (t) => {
    const keys = ['Work', 'Home'].map((label) => ({ kind: 'openai', name: label.toLowerCase(), label, api_key: '***set***' }));
    const at = host(), page = await open(t, at, { fresh: false, state: { connections: keys, mainModel: 'google/gemini-4-hydrogen' } });
    assert.equal(page.title(), 'Hi, I’m Ouroboros.');
    await page.click('[data-turn="key"]');
    assert.deepEqual(page.root.querySelectorAll('[data-saved-key]').map((node) => node.dataset.savedKey), ['openai@work', 'openai@home']);
    await page.click('[data-saved-key="openai@home"]');
    assert.deepEqual([page.title(), page.env.thinking().source], ['You’re in.', 'openai@home']);
    assert.match(page.env.draft().OUROBOROS_MODEL, /^openai@home::/);
    assert.deepEqual(page.env.draft().OUROBOROS_CONNECTIONS, keys);
});

// ---- A model the host already runs ----------------------------------------------------------------------------------
const QWEN = '/models/hub/Qwen3.5-9B-Q4_K_M.gguf', OTHER = '/models/other.gguf';
const running = (model_path, more = {}) => ({ status: 'ready', runtime_status: 'ok', runtime_install: 'offered', stoppable: true, model_path, context_length: 32768, ...more });

test('a model that already runs after a reload can think, or be stopped', async (t) => {
    const at = host({ local: running(QWEN) }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    const row = () => page.one('[data-model="qwen35-9b"]');
    assert.match(row().textContent, /Running here now.*Use it.*Stop/s);
    assert.equal(page.one('[data-get="qwen38-27b"]').disabled, true, 'one model at a time');
    await page.click('[data-stop]');
    assert.equal(at.posts('/api/local-model/stop').length, 1);
    assert.match(row().textContent, /Get/);
    at.local = running(QWEN);
    await page.later();
    await page.click('[data-local-use]');
    assert.equal(at.posts('/api/local-model/start').length, 0, 'nothing is started twice');
    assert.deepEqual([page.title(), page.env.draft().LOCAL_MODEL_SOURCE, page.env.draft().LOCAL_MODEL_FILENAME], ['You’re in.', 'unsloth/Qwen3.5-9B-GGUF', 'Qwen3.5-9B-Q4_K_M.gguf']);
});

test('a running model of no row here stands under its own name and is saved by its path', async (t) => {
    const at = host({ local: running(OTHER) }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    assert.match(page.one('[data-model="running"]').textContent, /other\.gguf.*Running here now/s);
    await page.click('[data-local-use]');
    const draft = page.env.draft();
    assert.deepEqual([page.title(), draft.LOCAL_MODEL_SOURCE, draft.LOCAL_MODEL_FILENAME, draft.LOCAL_MODEL_CONTEXT_LENGTH, draft.LOCAL_ROUTING_MODE], ['You’re in.', OTHER, '', 32768, 'all']);
});

test('another model than the saved one that runs is not he: it is said, and he can take it', async (t) => {
    const saved = { localSource: 'unsloth/Qwen3.5-9B-GGUF', localFilename: 'Qwen3.5-9B-Q4_K_M.gguf', localPreset: 'qwen35-9b', localRoutingMode: 'all', automaticModels: [] };
    const page = await open(t, host({ local: running(OTHER) }), { fresh: false, state: saved });
    await page.later(500);
    assert.deepEqual([page.title(), page.copy()], ['I can’t think right now.', 'It is not running.']);
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="local"]');
    await page.click('[data-local-use]');
    assert.deepEqual([page.title(), page.env.draft().LOCAL_MODEL_SOURCE], ['You’re in.', OTHER]);
});

test('Start waits for the very model that was asked for, and another one that is ready does not release it', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    at.local = { status: 'downloading', runtime_status: 'ok', download_progress: 0.4 };
    await page.click('[data-get="qwen35-9b"]');
    await page.press('skip-btn');
    await page.press('next-btn');
    at.local = running(OTHER);
    await page.later();
    assert.deepEqual([page.posted.length, page.step()], [0, 'accounts']);
    assert.match(page.said(), /Another model is running here\. Stop it first\./);
    assert.ok(page.one('[data-model="running"]').querySelector('[data-stop]'));
});

test('a download left for a key can be taken back or stopped, and a Stop that failed can be pressed again', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    at.local = { status: 'downloading', runtime_status: 'ok', download_progress: 0.4 };
    await page.click('[data-get="qwen35-9b"]');
    await page.press('back-btn');
    await page.click('[data-turn="key"]');
    await page.type('[data-first]', 'sk-or-v1-fixture');
    await page.click('[data-use="key"]');
    await page.click('[data-turn="home"]');
    await page.click('[data-turn="local"]');
    assert.match(page.one('[data-model="qwen35-9b"]').textContent, /2\.3 of 5\.7 GB.*Use it.*Stop/s);
    await page.click('[data-local-use]');
    assert.equal(page.env.thinking().kind, 'local');
    const serve = at.server;
    at.server = (call, body) => (call === 'POST /api/local-model/stop' ? (at.sent.push(['POST', '/api/local-model/stop', body]), { status: 500, body: { error: 'It is still there' } }) : serve(call, body));
    at.local = { status: 'error', error: 'It is still there', runtime_status: 'ok', stoppable: true };
    await page.click('[data-stop]');
    assert.match(page.words(), /Stop failed: It is still there/);
    await page.click('[data-stop]');
    assert.equal(at.posts('/api/local-model/stop').length, 2);
});

test('a model that became ready while another step stood is met with a way on', async (t) => {
    const at = host(), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    at.local = { status: 'loading', runtime_status: 'ok', model_path: QWEN };
    await page.click('[data-get="qwen35-9b"]');
    await page.press('skip-btn');
    at.local = running(QWEN);
    await page.later();
    await page.rail('accounts');
    assert.deepEqual([page.title(), page.shown()], ['You’re in.', ['skip-btn', 'next-btn']]);
});

test('a runtime that is here and does not load is updated from the row, after a question', async (t) => {
    const broken = { status: 'error', error: 'x', runtime_status: 'missing', runtime_install: 'offered', runtime_load_error: 'ImportError: no wheel', runtime_package_version: '0.3.1', runtime_verified_version: '0.3.9' };
    const at = host({ local: broken, start: { status: 412, body: { error: 'runtime_missing', runtime_install: 'offered', runtime_load_error: 'ImportError: no wheel' } } }), page = await open(t, at);
    await page.click('[data-turn="local"]');
    await page.later(500);
    await page.click('[data-get="qwen35-9b"]');
    assert.match(page.one('[data-model="qwen35-9b"]').textContent, /What runs models here does not start\. Updating it may help\..*Update/s);
    assert.doesNotMatch(page.words(), /Settings/);
    await page.click('[data-local-update]');
    assert.equal(at.posts('/api/local-model/install-runtime').length, 0, 'asked first');
    page.doc.body.querySelectorAll('button').find((button) => button.textContent.trim() === 'Update' && !button.hasAttribute('data-local-update')).click();
    await settle();
    assert.deepEqual(at.posts('/api/local-model/install-runtime').map((body) => body.start_after_install.filename), ['Qwen3.5-9B-Q4_K_M.gguf']);
});
