// Setup's first step over the page's core with a host that answers it: the real sign-in step and the real helpers'
// controller, and behind them the accounts, the sign-ins, the key checks, the servers, the local model and the helpers'
// list as a test says.
import assert from 'node:assert/strict';

import { createClaudexorStatusStore } from '../../modules/claudexor_status_store.js';
import { createSigninStep } from '../../modules/onboarding_signin.js';
import { BOOTSTRAP, SUBSCRIPTION, openSetup, settle } from './setup_page.js';

export const PLAN = 'claudexor::codex=gpt-test';
// The plan's list as the account signed in here offers it.
export const LIST = SUBSCRIPTION.catalog.items.map((row) => ({ ...row, credential_profile_id: 'codex-default' }));
export const model = (name, more = {}) => ({ ...LIST[0], id: name, name, value: `claudexor::codex=${name}`, is_default: false, ...more });
export const CODE = { flow: 'chatgptDeviceCode', verificationUrl: 'https://auth.example/device', userCode: 'ABCD-1234' };
export const LINK = { flow: 'oauth_url_input', verificationUrl: 'https://claude.example/authorize' };
export const account = (harness, more = {}) => ({ profile: { profile_id: `${harness}-default`, harness_id: harness, enabled: true, credential_kind: 'config_dir_login', ...more.profile },
    status: { verification: more.verification || 'passed', availability: 'available' }, identity: {} });

/** The host: `signed` its accounts, `end` how the running sign-in ended, `preview(body)` its answer about the helpers' list,
 *  the rest one answer each. */
export function host(more = {}) {
    const at = { signed: [], end: null, job: null, models: LIST, test: { ok: true }, listed: [], local: { status: 'offline', runtime_status: 'ok', runtime_install: 'offered' }, sent: [], ...more };
    const job = () => (at.end ? { job_id: 'j1', job: { jobId: 'j1', harness: at.job.harness, state: at.end[0], outcome: { reason: at.end[1] } }, sequence: 2, cursor: 'x' }
        : { job_id: 'j1', job: { jobId: 'j1', harness: at.job.harness, state: 'waiting_for_input', phase: 'awaiting_user' }, sequence: 1, cursor: 'x', deviceCode: at.job.harness === 'codex' ? at.link || CODE : LINK });
    at.server = (call, body) => {
        const [method, url] = call.split(' '), path = url.split('?')[0];
        if (method !== 'GET') at.sent.push([method, path, body]);
        if (path === '/api/claudexor/status') {
            const profiles = at.signed.map((row) => (typeof row === 'string' ? account(row) : row));
            return { body: { ...SUBSCRIPTION.status, profiles: { ...SUBSCRIPTION.status.profiles, profiles,
                accountPools: [...new Set(profiles.map(({ profile }) => profile.harness_id))].map((harness_id) => ({ harness_id, next_up: { kind: 'none' } })) } } };
        }
        if (path.startsWith('/api/claudexor/login')) {
            if (method === 'POST' && at.refuse) return at.refuse;
            if (method === 'POST') Object.assign(at, { job: body, end: null });
            if (method === 'DELETE') at.end = ['cancelled', 'cancelled'];
            return { body: job() };
        }
        if (path === '/api/model-catalog') return { body: { items: url.includes('view=sources') ? [] : at.models, model_sources: SUBSCRIPTION.catalog.model_sources, errors: [], read_state: 'ok' } };
        if (path === '/api/onboarding/subagents/preview' && at.preview) return at.preview(body);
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

export async function open(t, at, options = {}) {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    let step = null, store = null;
    const page = await openSetup({ server: (...call) => at.server(...call), win: { location: { hostname: '127.0.0.1', origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', replace() {} } }, ...options,
        bootstrap: { supportsLocalRuntimeControls: true, contract: { ...BOOTSTRAP.contract, scopedModelCatalogs: true }, ...options.bootstrap },
        bodies: { signin(env) {
            store = createClaudexorStatusStore({ fetchImpl: (...args) => fetch(...args), doc: { hidden: false, addEventListener() {}, removeEventListener() {} } });
            step = createSigninStep({ ...env, agentsOptions: { ...env.agentsOptions, store } });
            return step;
        }, ...options.bodies } });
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
