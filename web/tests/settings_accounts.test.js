// Settings › Accounts and keys (settings_accounts.js composes harness_accounts.js, settings_connections.js and
// settings_secrets.js; docs/DESIGN.md "Settings"): the list, a provider's page, a key's page and the stored keys, each
// mounted the way the shell mounts it, against a server that answers like the settings server with its receipt.
// What must never happen by itself is proved in both directions: showing the list reads no status, starts no daemon
// and calls no provider (a recovery on screen is followed by status reads alone), while a provider's page observes
// accounts/quota independently of full discovery and wake.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { LOCATION_REFUSAL_SENTENCE, claudexorStatus } from '../modules/claudexor_status_store.js';
import { accountGroups, destroyHarnessAccounts, familyAction, harnessFamilyMarkup } from '../modules/harness_accounts.js';
import { applyPayload, setMissTransport, translateNow } from '../modules/i18n.js';
import { accountMarkHtml, otherKeyRows, providerLead, providerPending, providerRowFacts, quotaBars, quotaLeft } from '../modules/settings_accounts.js';
import { editorLine, keyHeads, keyPath, keyTitle, parseKeyPath, referencesLine, setKeyEnabled } from '../modules/settings_connections.js';
import { bindSettingRows, commitSetting, forgetSettingRows, readSettings, settingsSnapshot } from '../modules/settings_controls.js';
import { isQwenCloudUrl, qwenCloudDraftProblem } from '../modules/qwencloud_preset.js';
import { createSectionLevels } from '../modules/section_levels.js';
import { readSkills, skillForms } from '../modules/settings_extension_forms.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { PROVIDER_CARDS, createFlatKeyChoices, providerSettingsCard } from '../modules/settings_provider_cards.js';
import { HAND_WRITTEN, ROWS, rowById } from '../modules/settings_rows.js';
import { bindSecretRows, secretRowHtml, storedKeyRow } from '../modules/settings_secrets.js';
import { SAVE_ACK_MS } from '../modules/ui_primitives.js';
import { fmt, pendingMisses } from '../modules/i18n.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { Stub } from './helpers/settings_dom.js';
import { ENGLISH, RUSSIAN, markupOf, overlaid, speak } from './helpers/overlay_page.js';

// A field's value starts as its `value` attribute, as a browser's does.
Object.defineProperty(NodeStub.prototype, 'value', { configurable: true,
    get() { return this.typed ?? this.attrs.value ?? ''; }, set(text) { this.typed = String(text); } });
Object.defineProperty(NodeStub.prototype, 'lastElementChild', { configurable: true, get() { return this.children.at(-1) || null; } });
NodeStub.prototype.insertAdjacentHTML ??= function insertAdjacentHTML(_where, html) {
    const parsed = new Stub('div');
    parsed.innerHTML = html;
    [...parsed.children].forEach((child) => this.appendChild(child));
};

const settle = async (rounds = 14) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const MASK = 'sk-…mask';
const editRevision = (kind, version = 1) => `${kind}#${String(version).padStart(24, '0')}`;
const LABELS = { openrouter: 'OpenRouter', openai: 'OpenAI', anthropic: 'Anthropic', deepseek: 'DeepSeek', zai: 'Z.ai (GLM)', minimax: 'MiniMax',
    cloudru: 'Cloud.ru Foundation Models', gigachat: 'GigaChat', 'openai-compatible': 'OpenAI-compatible endpoint' };
const STARTS = ['/api/claudexor/status', '/api/claudexor/wake', '/api/claudexor/maintenance/harnesses', '/api/providers/test',
    '/api/model-catalog', '/api/claudexor/quota/refresh', '/api/claudexor/login', '/api/review-pool'];

const profile = (harness, id, { enabled = true, verification = 'passed' } = {}) => ({
    profile: { harness_id: harness, profile_id: id, display_name: `${id}@example.com`, enabled },
    status: { verification, verification_source: 'vendor', availability: verification === 'passed' ? 'available' : 'unavailable' },
    identity: { email: `${id}@example.com`, plan: 'pro' } });
/** A status answer with eighteen Codex accounts (one needs sign-in, one is out of rotation) and two of Claude Code. */
function statusAnswer({ daemon = { state: 'running', engine_version: '3.8.0', runtime: { state: 'ready' } }, reads = 'ok' } = {}) {
    const profiles = [
        ...Array.from({ length: 18 }, (_, i) => profile('codex', `studio-${String(i + 1).padStart(2, '0')}`,
            { enabled: i !== 4, verification: i === 2 ? 'failed' : 'passed' })),
        profile('claude', 'home'), profile('claude', 'work'),
    ];
    return { daemon, config_dir: '/tmp/home', unified_accounts: true, reads: { catalog: reads, accounts: reads, quota: reads },
        harnesses: [{ id: 'codex', display_name: 'Codex' }, { id: 'claude', display_name: 'Claude Code' }],
        profiles: { profiles: reads === 'ok' ? profiles : [] },
        quota: reads === 'ok' ? profiles.filter((row) => row.profile.harness_id === 'codex').map((row, i) => ({
            subject: { harness: 'codex', subject_id: row.profile.profile_id }, freshness: 'fresh',
            constraints: [{ id: 'window', used_ratio: i === 7 ? 1 : i / 20, resets_at: new Date(Date.now() + 3600e3).toISOString() }] })) : [],
        quota_absences: [] };
}

/** What the settings server takes for its own mask of a stored key (secret_masking.looks_masked_settings_secret), and the
 *  mask it shows for one (mask_settings_secret): it counts characters, as Python does. */
const takenForMask = (key, value, stored) => {
    const text = Array.from(value.trim()), said = text.join('');
    const old = Array.from(stored || '').length > 8 && maskOf(key, stored);
    return said === '***set***' || (!/PASSWORD|CREDENTIALS/.test(key) && (said === '***' || (text.length === 11 && said.endsWith('...'))
        || (old && (value === old || value === old.replace(/[\r\n]/g, '')))));
};
const maskOf = (key, value) => (/PASSWORD|CREDENTIALS/.test(key) ? '***set***'
    : Array.from(value).length > 8 ? `${Array.from(value).slice(0, 8).join('')}...` : '***');

/** The settings server: the document as a read masks it, tokens, a receipt for every write, and a 409 for a list that
 *  changed since the token was read. Only a mask that differs from the stored value is reported as ignored. */
function server(t, { values = {}, status = statusAnswer(), skills = [], legacy = false } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const state = {
        calls: [], status, wakes: 0, revision: 1, bindingVersion: 1, askedTests: [], refuse: null, env,
        values: { OPENROUTER_API_KEY: 'sk-or-real', OPENAI_API_KEY: '', ANTHROPIC_API_KEY: '', OPENAI_BASE_URL: '', GITHUB_TOKEN: 'ghp_real',
            GITHUB_REPO: 'studio/home', TEAM_HOOK: 'https://hook', OUROBOROS_MODEL: 'openrouter::z-ai/glm-5.3',
            OUROBOROS_CONNECTIONS: [{ kind: 'openrouter', name: 'research-credits', label: 'Research credits', api_key: 'sk-or-second' }], ...values },
    };
    const secret = (key) => /KEY|TOKEN|HOOK|PASSWORD|CREDENTIALS/.test(key), shown = (key, value) => (/_API_KEY$/.test(key) ? MASK : maskOf(key, legacy ? value : value.trim()));
    state.document = () => {
        const now = state.values;
        // The server reads a row's kind and name without the blanks around them (provider_connections.find_row).
        const rows = now.OUROBOROS_CONNECTIONS.map((row) => ({ ...row, kind: row.kind.trim(), name: row.name.trim() }));
        const connections = Object.keys(LABELS).flatMap((kind) => {
            const off = rows.some((row) => row.kind === kind && row.name === 'default' && row.enabled === false);
            const configured = Boolean(now[{ openrouter: 'OPENROUTER_API_KEY', openai: 'OPENAI_API_KEY', anthropic: 'ANTHROPIC_API_KEY' }[kind]]);
            return [{ kind, name: '', builtin: true, enabled: !off, configured, source: configured ? 'settings' : 'none',
                id: kind, display: LABELS[kind], edit_revision: editRevision(kind, state.bindingVersion + (off ? 1000 : 0)) },
                ...rows.filter((row) => row.kind === kind && row.name !== 'default').map((row) => ({ kind, name: row.name, label: row.label || '', builtin: false,
                    enabled: row.enabled !== false, configured: Boolean(row.api_key), source: 'settings', id: `${kind}@${row.name}`,
                    display: `${LABELS[kind]} · ${row.label || row.name}`,
                    edit_revision: editRevision(`${kind}@${row.name}`, state.bindingVersion + (row.enabled === false ? 1000 : 0)),
                    // The server's own reading of a private compatible key: its consent stands for the address it has.
                    ...(state.unidentified ? { unidentified: { ...state.unidentified, admission: row.continue_unconfirmed && row.continue_unconfirmed === row.base_url ? 'consent' : '' } } : {}) }))];
        });
        return { ...Object.fromEntries(Object.entries(now).map(([key, value]) => [key, secret(key) && value ? shown(key, value) : structuredClone(value)])),
            OUROBOROS_CONNECTIONS: now.OUROBOROS_CONNECTIONS.map((row) => ({ ...row, ...(row.api_key ? { api_key: MASK } : {}) })),
            _meta: { connections, effects: { GITHUB_REPO: 'now', GITHUB_TOKEN: 'now', TEAM_HOOK: 'next_task', OUROBOROS_CONNECTIONS: 'next_call' },
                tokens: { OUROBOROS_CONNECTIONS: `list-${state.revision}`, GITHUB_REPO: 'repo-1' },
                custom_secret_keys: Object.keys(now).filter((key) => /^(TEAM|SLACK|MY)_/.test(key) && now[key]),
                setup_contract: { modelSlots: [{ slot: 'main', settingKey: 'OUROBOROS_MODEL', label: 'Main Model' }] } } };
    };
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0];
        const method = init.method || 'GET';
        const body = init.body ? JSON.parse(init.body) : null;
        state.calls.push({ method, path, url: String(url), body, key: init.headers?.['Idempotency-Key'] || '' });
        if (path === '/api/settings' && method === 'GET') return response(state.document());
        if (path === '/api/settings') {
            if (state.refuse) { const refusal = state.refuse; state.refuse = null; return response(...refusal); }
            const { if_unchanged: wanted, ...changed } = body;
            if ((wanted?.OUROBOROS_CONNECTIONS && wanted.OUROBOROS_CONNECTIONS !== `list-${state.revision}`)
                    || (wanted?.connection_edit && !state.document()._meta.connections.some((row) => row.edit_revision === wanted.connection_edit))) {
                return response({ saved: false, code: 'settings_changed_elsewhere', error: 'Changed on another device. Reload the current value before saving.' }, 409);
            }
            const changes = {}, ignored_keys = {};
            for (const [key, value] of Object.entries(changed)) {
                if (key === 'OUROBOROS_CONNECTIONS') {
                    // A mask a row sends back keeps the stored secret of the row with that identity.
                    const rows = value.map((row, index) => {
                        const stored = state.values[key].find((old) => old.kind.trim() === row.kind && old.name.trim() === row.name)?.api_key;
                        if (row.api_key === MASK) return { ...row, api_key: stored || '' };
                        if (!row.api_key || !takenForMask('api_key', row.api_key, stored)) return row;
                        if (row.api_key !== stored) ignored_keys[`${key}[${index}].api_key`] = 'POST /api/settings';
                        return { ...row, api_key: stored || '' };
                    });
                    if (JSON.stringify(rows) === JSON.stringify(state.values[key])) continue;
                    state.values[key] = rows;
                    state.revision += 1;
                    changes[key] = { withheld: 'structure', token: `list-${state.revision}` };
                } else if (secret(key) && value !== state.values[key] && takenForMask(key, value, state.values[key])) {
                    ignored_keys[key] = 'POST /api/settings';
                } else if (!secret(key) || state.values[key] !== value) {
                    changes[key] = secret(key) ? { withheld: 'secret' } : { old: state.values[key], new: value, token: 'repo-2' };
                    state.values[key] = value;
                }
            }
            // The rows that still name a key which cannot send ride on the answer, as the gateway sends them.
            const id = wanted?.connection_edit?.split('#')[0];
            if (state.advanceBuiltinRevision && id && !id.includes('@') && !Object.hasOwn(changed, 'OUROBOROS_CONNECTIONS')) state.bindingVersion += 1;
            const installed = state.document()._meta.connections.find((row) => row.id === id)?.edit_revision;
            return response({ status: 'saved', saved: true, changes, ignored_keys, ...(Object.keys(changes).length ? {} : { no_changes: true }),
                ...(installed ? { connection_edit: installed } : {}), ...(state.references ? { connection_references: state.references } : {}) });
        }
        if (path === '/api/settings/github-origin' && state.githubOrigin) return response(await state.githubOrigin(method, body, init.headers));
        if (path === '/api/extensions') return response({ skills, live: { settings_sections: [] } });
        if (path === '/api/claudexor/status') {
            if (state.statusRefused) return response({ error: 'The app could not reach the engine.' }, 503);
            if (new URL(String(url), 'http://fixture').searchParams.get('view') === 'quota') {
                const { profiles, quota, quota_absences, unified_accounts, reads } = state.status;
                return response({ view: 'quota', profiles, quota, quota_absences, unified_accounts,
                    reads: { catalog: 'not_read', accounts: reads.accounts, quota: reads.quota }, read_errors: {}, timings_ms: {} });
            }
            return response(state.status);
        }
        if (path === '/api/claudexor/wake') { state.wakes += 1; state.onWake?.(); return state.wakeAnswer?.() ?? response(statusAnswer()); }
        if (path === '/api/claudexor/maintenance/harnesses') return state.inventoryRefused
            ? response({ error: { code: state.inventoryCode || 'daemon_unreachable', message: typeof state.inventoryRefused === 'string' ? state.inventoryRefused : 'The engine is not running.' } }, 503)
            : state.executableGone
                // The engine's own typed observation: the executable its last inspection reported is gone (#2461).
                ? response({ error: { code: 'ENOENT', message: `spawn ${state.executableGone} ENOENT`, retryable: false, requiredActions: [],
                    context: { observation: 'reported_executable_missing', observedAt: '2026-11-27T02:00:00Z', engineVersion: '6.4.2',
                        engineBuildSha: 'f10efc2f' } } }, 500)
                : response({ harnesses: state.inventory || [] });
        if (path === '/api/claudexor/maintenance/operations' && method === 'POST') {
            if (state.installAnswer) {
                const answer = state.installAnswer(body);
                if (answer) return answer;
            }
            return response({ id: 'op-1', harness: body.harness, state: 'running', phase: 'installing', target: { kind: 'latest', version: null },
                outcome: 'unknown', mutation: 'unknown', termination: 'not_applicable', commands: [], limitations: [], progress: [] }, 202);
        }
        if (path === '/api/claudexor/login' && method === 'POST') return state.login ? state.login(body) : response({ error: 'refused', code: 'refused' }, 400);
        if (path.startsWith('/api/claudexor/login/') && method === 'GET' && state.job) return response(state.job);
        if (path === '/api/providers/test') {
            state.askedTests.push(body);
            const id = [body.provider_id, body.connection].filter(Boolean).join('@');
            if (body.connection_edit && !state.document()._meta.connections.some((row) => row.id === id && row.edit_revision === body.connection_edit)) {
                return response({ error: 'Changed elsewhere', code: 'settings_changed_elsewhere' }, 409);
            }
            return response(await state.testAnswer?.(body) ?? { ok: false, error: 'No credits' });
        }
        if (path === '/api/settings/secret') return response({ value: state.values[body.key] });
        throw new Error(`Unexpected request ${method} ${url}`);
    };
    env.document.createElement = (tag) => new Stub(tag);
    const container = new Stub('div');
    env.document.body.appendChild(container);
    const asked = [];
    const opened = [];
    const ctx = { readSettings, openSettings: (path) => { opened.push(path); return true; },
        ask: async (question) => { asked.push(question); return state.answer ?? true; } };
    let mountedPath = '';
    const show = (path) => {
        // The shell makes the mounted provider visible; the text-only DOM has no layout engine.
        const groups = container.querySelector('#harness-accounts-groups');
        if (groups) groups.offsetParent = path === mountedPath ? container : null;
        return globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path } });
    };
    const mount = async (path) => {
        mountedPath = path;
        const handle = await settingsPageFor(path).mount(container, { path, row: '', ctx });
        t.after(() => handle?.unmount?.());  // a test that failed leaves no page to the next
        show(path);
        await settle();
        return handle;
    };
    const posts = () => state.calls.filter((call) => call.method === 'POST' && call.path === '/api/settings').map((call) => call.body);
    return { ...state, state, container, ctx, asked, opened, mount, show, posts,
        find: (selector) => container.querySelector(selector), all: (selector) => container.querySelectorAll(selector) };
}
const starts = (world) => world.state.calls.filter((call) => STARTS.includes(call.path)).map((call) => `${call.method} ${call.url}`);

test('GitHub code copy discloses exact public target and sends nothing more on Cancel', async (t) => {
    const world = server(t);
    let saved = '', current = '';
    world.state.githubOrigin = (method, body) => {
        if (method === 'GET') return { token_saved: true, saved_repo: saved, current: saved || current, local_only: false };
        assert.equal(body.target, 'studio/other');
        if (!body.confirmation) return { status: 'preview', confirmation: 'test-binding', account: 'fictional',
            repo: 'studio/other', visibility: 'public', current: 'studio/home' };
        assert.equal(body.confirmation, 'test-binding');
        saved = 'studio/other';
        return { status: 'saved', repo: saved, visibility: 'public' };
    };
    const local = await world.mount('accounts/github-code');
    assert.equal(world.find('[data-github-copy-current]').textContent, 'No code copy connected.');
    local.unmount();
    current = 'studio/home';
    const page = await world.mount('accounts/github-code');
    const form = world.find('[data-github-copy-form]');
    form.querySelector('[name="target"]').value = 'studio/other';
    const submit = () => form.fire('submit', { target: form, preventDefault() {}, submitter: form.querySelector('[value="connect"]') });
    world.state.answer = false;
    await submit();
    const posts = () => world.state.calls.filter(({ path, method }) => path === '/api/settings/github-origin' && method === 'POST').map(({ body }) => body);
    assert.deepEqual(posts(), [{ action: 'connect', target: 'studio/other' }]);
    const prompt = world.asked.at(-1);
    assert.deepEqual(prompt.details.rows.map(({ value }) => value), ['studio/home', 'fictional', 'studio/other', 'Public']);
    assert.equal(saved, '', 'Cancel leaves the destination untouched');
    assert.equal(world.find('[data-github-copy-result]').textContent, 'Code copy unchanged.');
    world.state.answer = true;
    await submit();
    assert.deepEqual(posts().at(-1), { action: 'connect', target: 'studio/other', confirmation: 'test-binding' });
    assert.match(world.find('[data-github-copy-current]').textContent, /studio\/other/);
    assert.equal(world.find('[data-github-copy-result]').textContent, 'Connected studio/other.');
    assert.deepEqual(world.posts(), []);
    page.unmount();
});

test('GitHub code copy returns to this computer after one question, as the owner\'s own press', async (t) => {
    const world = server(t);
    let saved = 'studio/prior', off = false, headers = null, refuse = true;
    world.state.githubOrigin = (method, body, sent) => {
        if (method === 'GET') return { token_saved: false, saved_repo: saved, current: 'studio/home', local_only: off };
        assert.deepEqual(body, { action: 'local_only' });
        headers = sent;
        if (refuse) throw new Error('Could not turn off automatic pushes.');
        saved = ''; off = true;
        return { status: 'local_only', changes: {} };
    };
    const page = await world.mount('accounts/github-code');
    const button = world.find('[data-github-copy-local]');
    const posts = () => world.state.calls.filter(({ path, method }) => path === '/api/settings/github-origin' && method === 'POST');
    assert.equal(button.disabled, false, 'leaving needs no token');
    world.state.answer = false;
    await button.fire('click', { target: button });
    assert.deepEqual([posts().length, world.asked.length], [0, 1], 'Cancel sends nothing');
    assert.equal(world.asked[0].bodyParams.repo, 'studio/home');
    assert.equal(world.asked[0].details.rows[0].value, 'studio/prior');
    world.state.answer = true;
    await button.fire('click', { target: button });
    assert.match(world.find('[data-github-local-result]').textContent, /Could not turn off/);
    assert.equal(world.find('[data-github-token-hint]').hidden, false);
    refuse = false;
    await button.fire('click', { target: button });
    assert.equal(posts().length, 2);
    assert.equal(world.find('[data-github-local-result]').textContent, 'Code changes stay on this computer.');
    assert.deepEqual([headers['X-Ouroboros-Surface'], headers['X-Ouroboros-Actor']], ['app', 'owner']);
    assert.match(world.find('[data-github-copy-current]').textContent, /^Only on this computer\. .*studio\/home/);
    assert.equal(button.disabled, true, 'nothing is left to stop');
    page.unmount();
});

test('an installed package offers no code copy to connect: its page and its row point to a source checkout', async (t) => {
    const world = server(t);
    let saved = 'studio/prior';
    world.state.githubOrigin = () => ({ token_saved: true, saved_repo: saved, current: '', local_only: false, packaged_installation: 'how' });
    const page = await world.mount('accounts/github-code');
    const lead = world.find('.settings-page-lead'), guide = lead.querySelector('a');
    assert.match(lead.textContent, /source checkout/i);
    assert.match(guide.getAttribute('href'), /README\.md#run-from-source$/);
    assert.deepEqual([world.find('[data-github-copy-form]').hidden, world.find('[data-github-copy-local]').parentElement.hidden], [true, true]);
    const current = world.find('[data-github-copy-current]');
    assert.match(current.textContent, /studio\/prior/);
    assert.equal(current.parentElement.hidden, false);
    saved = '';
    world.show('accounts/github-code');
    await settle();
    assert.equal(current.parentElement.hidden, true, 'without a saved copy only the way to one is said');
    assert.equal(lead.querySelector('a'), guide, 'a later read keeps the link where the keyboard may stand');
    page.unmount();
    const said = async () => {
        const list = await world.mount('accounts');
        const words = world.find('[data-code-copy]').textContent;
        list.unmount();
        return words;
    };
    assert.equal(await said(), 'studio/home', 'a checkout names its saved copy');
    const checkout = world.state.document;
    world.state.document = () => { const read = checkout(); read._meta.policy_state = { packaged_installation: 'how' }; return read; };
    assert.match(await said(), /source checkout/i);
});

const checkoutCopy = { token_saved: true, saved_repo: 'studio/home', current: 'studio/home', local_only: false };
const packageCopy = (saved = '') => ({ ...checkoutCopy, saved_repo: saved, current: '', packaged_installation: 'how' });

test('the open code copy page follows a restart between a package and a checkout, and always shows a failed read', async (t) => {
    const world = server(t);
    const path = 'accounts/github-code';
    world.state.githubOrigin = () => packageCopy();
    const page = await world.mount(path);
    const [lead, form, local, current] = ['.settings-page-lead', '[data-github-copy-form]', '[data-github-copy-local]', '[data-github-copy-current]'].map(world.find);
    const submits = form.querySelectorAll('button');
    const seen = async (answer) => {
        world.state.githubOrigin = () => { if (answer instanceof Error) throw answer; return answer; };
        world.show(path);
        await settle();
        return { form: !form.hidden, local: !local.parentElement.hidden, status: !current.parentElement.hidden,
            guide: Boolean(lead.querySelector('a')), live: [local, ...submits].some((button) => !button.disabled) };
    };
    const asPackage = { form: false, local: false, status: false, guide: true, live: false };
    const asCheckout = { form: true, local: true, status: true, guide: false, live: true };
    assert.deepEqual(await seen(packageCopy()), asPackage);
    assert.deepEqual(await seen(new Error('unavailable')), { ...asPackage, status: true });
    const unread = current.textContent;
    assert.ok(unread, 'a read that failed says so');
    assert.deepEqual(await seen(checkoutCopy), asCheckout);
    assert.match(current.textContent, /studio\/home/);
    const target = form.querySelector('[name="target"]');
    target.value = 'studio/draft';
    assert.deepEqual(await seen(packageCopy('studio/home')), { ...asPackage, status: true });
    assert.match(current.textContent, /studio\/home/);
    // Nothing the checkout allowed is left to press, by Enter in the hidden form either.
    const sent = () => world.state.calls.filter((call) => call.method === 'POST').length;
    await form.fire('submit', { preventDefault() {}, submitter: submits[0] });
    await local.fire('click');
    await settle();
    assert.deepEqual([sent(), world.asked.length], [0, 0]);
    assert.deepEqual(await seen(new Error('unavailable')), { ...asPackage, status: true });
    assert.equal(current.textContent, unread);
    assert.deepEqual(await seen(checkoutCopy), asCheckout);
    assert.equal(target.value, 'studio/draft', 'the typed draft waited');
    page.unmount();
});

test('the question before a removal says what the server says it leaves behind, for that key alone and with no read of its own', async (t) => {
    const world = server(t);
    const left = 'A copy may stay elsewhere.\n\nRevoke it there.';
    const checkout = world.state.document;
    let warnings = { GITHUB_TOKEN: left };
    world.state.document = () => { const read = checkout(); if (warnings) read._meta.removal_warnings = warnings; return read; };
    const row = (id) => world.all('[data-setting-row]').find((node) => node.dataset.settingRow === id);
    const press = async (id) => {
        const from = world.state.calls.length;
        await row(id).parentElement.fire('click', { target: row(id).querySelector('[data-secret-remove]') });
        await settle();
        const { body, bodyParams } = world.asked.at(-1);
        return { body: fmt(body, bodyParams || {}), calls: world.state.calls.slice(from) };  // as the dialog fills it
    };
    world.state.answer = false;
    let list = await world.mount('accounts');
    const [token, other] = [await press('GITHUB_TOKEN'), await press('TEAM_HOOK')];
    assert.ok(token.body.startsWith(`${other.body}\n\n`) && token.body.endsWith(left), token.body);
    assert.deepEqual([token.calls, other.calls], [[], []]);
    list.unmount();
    warnings = null;  // a checkout, or an older server
    list = await world.mount('accounts');
    assert.equal((await press('GITHUB_TOKEN')).body, other.body);
    // A token an administrator fixes on a package is neither replaced nor removed from here.
    world.state.document = () => { const read = checkout(); read._meta.removal_warnings = { GITHUB_TOKEN: left };
        read._meta.policy_state = { packaged_installation: 'how', deployment: { extensions: { required: [{ name: 'org', settings: ['GITHUB_TOKEN'] }] } } };
        return read; };
    list.unmount();
    list = await world.mount('accounts');
    assert.deepEqual(['[data-secret-open]', '[data-secret-field]'].map((part) => row('GITHUB_TOKEN').querySelector(part).hidden), [true, true]);
    world.state.document = () => { const read = checkout(); read._meta.removal_warnings = warnings; return read; };
    // The save landed and its answer, with the warning, did not: the readback must repeat what the question said.
    warnings = { GITHUB_TOKEN: left };
    list.unmount();
    list = await world.mount('accounts');
    const fetch = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        const answer = await fetch(url, init);
        if (init.method === 'POST') throw new TypeError('connection lost');
        return answer;
    };
    world.state.answer = true;
    assert.ok((await press('GITHUB_TOKEN')).body.endsWith(left));
    assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: '' }], 'the lost answer is not sent for again');
    assert.equal(row('GITHUB_TOKEN').querySelector('[data-secret-remove]').hidden, true);
    const result = row('GITHUB_TOKEN').querySelector('[data-setting-result]');
    assert.equal(result.dataset.tone, 'warn', 'an absence seen after a lost answer is no plain success');
    assert.ok(result.textContent.includes(left.replace('\n\n', ' ')), result.textContent);
    list.unmount();
});

for (const [when, pressAgain] of [['at the next press', true], ['at the next read of the page', false]]) {
    test(`a Remove left unconfirmed shows the absence ${when}, with what it leaves behind and no second write`, async (t) => {
        const world = server(t);
        const left = 'A copy may stay elsewhere.';
        const checkout = world.state.document;
        world.state.document = () => { const read = checkout(); read._meta.removal_warnings = { GITHUB_TOKEN: left }; return read; };
        const list = await world.mount('accounts');
        const row = () => world.all('[data-setting-row]').find((node) => node.dataset.settingRow === 'GITHUB_TOKEN');
        const part = (name) => row().querySelector(name);
        const press = async () => { await row().parentElement.fire('click', { target: part('[data-secret-remove]') }); await settle(); };
        const send = globalThis.fetch;
        let down = false;
        globalThis.fetch = async (url, init = {}) => {
            if (down) throw new TypeError('offline');
            const answer = await send(url, init);
            if (init.method === 'POST') { down = true; throw new TypeError('connection lost'); }
            return answer;
        };
        await press();
        assert.equal(part('[data-secret-remove]').hidden, false, 'nothing could be read, so the key still shows');
        assert.equal(part('[data-setting-result]').textContent.includes(left), false);
        down = false;
        if (pressAgain) await press(); else { await readSettings(); await settle(); }
        assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: '' }]);
        assert.equal(part('[data-secret-remove]').hidden, true);
        assert.equal(part('[data-setting-result]').dataset.tone, 'warn');
        assert.ok(part('[data-setting-result]').textContent.includes(left));
        world.state.values.GITHUB_TOKEN = 'ghp_other';  // saved from another window
        await readSettings();
        await settle();
        assert.deepEqual([part('[data-secret-remove]').hidden, part('[data-setting-result]').textContent], [false, ''],
            'the absence seen is no longer true, so its line goes');
        list.unmount();
    });
}

test('what a removal leaves behind goes to the translator as the server\'s sentences, in the question and on the row', async (t) => {
    const world = server(t);
    const checkout = world.state.document;
    world.state.document = () => { const read = checkout();
        read._meta.removal_warnings = { GITHUB_TOKEN: 'A second copy may remain.\n\nRevoke that one.' }; return read; };
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    const list = await world.mount('accounts');
    const row = world.all('[data-setting-row]').find((node) => node.dataset.settingRow === 'GITHUB_TOKEN');
    world.state.refuse = [{ status: 'saved', no_changes: true, changes: {}, warnings: ['The first copy stays.'] }];
    await row.parentElement.fire('click', { target: row.querySelector('[data-secret-remove]') });
    await settle();
    const { body, bodyParams } = world.asked.at(-1);
    fmt(body, bodyParams);  // as the dialog fills it
    const asked = pendingMisses('server');
    for (const said of ['A second copy may remain.', 'Revoke that one.', 'The first copy stays.']) assert.ok(asked.includes(said), said);
    list.unmount();
});

test('Remove of a key another window already cleared is sent once, and the row then shows what is stored', async (t) => {
    const world = server(t, { values: { MY_SPARE: 'example' } });
    const list = await world.mount('accounts');
    t.after(() => list.unmount());
    const row = (id) => world.all('[data-setting-row]').find((node) => node.dataset.settingRow === id);
    const press = async (id, part) => { await row(id).parentElement.fire('click', { target: row(id).querySelector(part) }); await settle(); };
    const left = 'A copy may stay elsewhere.';
    const nothing = [{ status: 'saved', no_changes: true, changes: {}, warnings: [left] }];
    const doc = row('GITHUB_TOKEN').ownerDocument, send = globalThis.fetch;
    globalThis.fetch = (url, init = {}) => {
        if (init.method === 'POST') doc.activeElement = doc.body;  // a browser takes the caret from a button once it is disabled
        return send(url, init);
    };
    const remove = async (id) => { row(id).querySelector('[data-secret-remove]').focus(); await press(id, '[data-secret-remove]'); };
    await press('TEAM_HOOK', '[data-secret-open]');
    const draft = row('TEAM_HOOK').querySelector('[data-setting-control]');
    Object.assign(draft, { value: 'typed-only' }).dataset.settingDirty = '1';
    await press('GITHUB_TOKEN', '[data-secret-open]');
    world.state.values.GITHUB_TOKEN = '';
    world.state.refuse = nothing;
    await remove('GITHUB_TOKEN');
    assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: '' }]);
    const part = (name) => row('GITHUB_TOKEN').querySelector(name);
    assert.deepEqual([part('[data-secret-state]').textContent, part('[data-secret-open]').textContent], ['', 'Add']);
    assert.deepEqual([part('[data-secret-remove]').hidden, part('[data-secret-field]').hidden], [true, true]);
    assert.ok(part('[data-setting-result]').textContent.includes(left), 'what the removal leaves behind stays said');
    assert.equal(doc.activeElement, part('[data-secret-open]'), 'the caret is on Add');
    assert.equal(row('TEAM_HOOK').querySelector('[data-setting-control]'), draft);
    assert.deepEqual([draft.value, row('TEAM_HOOK').querySelector('[data-secret-field]').hidden], ['typed-only', false], 'another row keeps its draft');
    // A custom key without a draft disappears; the unsaved text in the neighbouring row stays.
    await press('MY_SPARE', '[data-secret-open]');
    world.state.values.MY_SPARE = '';
    world.state.refuse = [{ status: 'saved', no_changes: true, changes: {} }];
    await remove('MY_SPARE');
    assert.equal(row('MY_SPARE'), undefined);
    assert.equal(row('TEAM_HOOK').querySelector('[data-setting-control]').value, 'typed-only');
    assert.ok(world.all('[data-setting-row]').some((node) => node.contains(doc.activeElement)), 'the caret stays in the list');
    assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: '' }, { MY_SPARE: '' }]);
});

test('an unanswered creation names the previewed repository and checks the local connection', async (t) => {
    const world = server(t);
    const calls = [];
    world.state.githubOrigin = (method, body) => {
        calls.push(method);
        if (method === 'GET') return { token_saved: true, saved_repo: '', current: '', local_only: false };
        if (!body.confirmation) return { status: 'preview', confirmation: 'fixture', account: 'studio',
            repo: 'studio/personal', visibility: 'private', current: '' };
        throw Object.assign(new Error('Writer still running'), { body: { code: 'settings_save_timeout', saved: null } });
    };
    const page = await world.mount('accounts/github-code');
    const form = world.find('[data-github-copy-form]');
    form.querySelector('[name="target"]').value = 'personal';
    world.state.answer = true;
    await form.fire('submit', { target: form, preventDefault() {}, submitter: form.querySelector('[value="create_private"]') });
    assert.match(world.find('[data-github-copy-result]').textContent, /studio\/personal on GitHub and the current code copy here/);
    assert.deepEqual(calls, ['GET', 'POST', 'POST', 'GET']);
    page.unmount();
});

test('code copy distinguishes server replies, browser errors and the page’s own refusal', async (t) => {
    const world = server(t);
    let answer = null;
    world.state.githubOrigin = (method) => { if (method === 'GET') return { token_saved: true, saved_repo: '', current: '', local_only: false }; if (answer instanceof Error) throw answer; return answer; };
    const page = await world.mount('accounts/github-code');
    const form = world.find('[data-github-copy-form]'), result = world.find('[data-github-copy-result]');
    const marked = [];
    for (answer of [Object.assign(new Error('no'), { status: 409, body: { error: 'quill has no such repository' } }),
        Object.assign(new Error('HTTP 502 from quill'), { status: 502 }), new TypeError('network down'), {}]) {
        form.querySelector('[name="target"]').value = 'personal';
        await form.fire('submit', { target: form, preventDefault() {}, submitter: form.querySelector('[value="connect"]') });
        await settle();
        const markers = result.children[0]?.dataset;
        marked.push([result.textContent, markers?.i18nServer === '', markers?.i18nAuthored === '']);
    }
    assert.deepEqual(marked, [['quill has no such repository', true, false], ['HTTP 502 from quill', true, false],
        ['network down', false, true], ['GitHub did not confirm the destination.', false, false]]);
    page.unmount();
});

test('returning to GitHub code copy keeps the draft and uses the latest read', async (t) => {
    const world = server(t);
    world.state.githubOrigin = () => { throw new Error('unavailable'); };
    const page = await world.mount('accounts/github-code');
    const target = world.find('[name="target"]');
    target.value = 'studio/draft';
    let finish;
    world.state.githubOrigin = () => new Promise((resolve) => { finish = resolve; });
    world.show('accounts/github-code');
    await settle();
    world.state.githubOrigin = () => ({ token_saved: true, current: 'studio/current', saved_repo: '', local_only: false });
    world.show('accounts/github-code');
    await settle();
    finish({ token_saved: false, current: '', saved_repo: '', local_only: false });
    await settle();
    assert.match(world.find('[data-github-copy-current]').textContent, /studio\/current/);
    assert.equal(world.find('[value="connect"]').disabled, false);
    assert.equal(target.value, 'studio/draft');
    page.unmount();
});

test('GitHub code copy distinguishes an incomplete status from no copy or no token', async (t) => {
    const world = server(t);
    const path = 'accounts/github-code';
    const complete = { token_saved: true, saved_repo: 'studio/current', current: 'studio/current', local_only: false };
    world.state.githubOrigin = () => complete;
    const page = await world.mount(path);
    const current = world.find('[data-github-copy-current]');
    const hint = world.find('[data-github-token-hint]');
    const buttons = ['[value="connect"]', '[value="create_private"]', '[data-github-copy-local]'].map(world.find);
    assert.equal(current.textContent, 'Current code copy: studio/current');
    assert.ok(buttons.every((button) => !button.disabled));
    for (const answer of [null, {}, { ...complete, token_saved: 'yes' }, { ...complete, local_only: undefined },
        { ...complete, saved_repo: null }, { ...complete, current: 0 }, { error: 'non-json response (HTTP 200)' }]) {
        world.state.githubOrigin = () => answer;
        world.show(path);
        await settle();
        assert.equal(current.textContent, 'Could not read the current Git remote.', JSON.stringify(answer));
        assert.equal(hint.hidden, true);
        assert.ok(buttons.every((button) => button.disabled));
    }
    page.unmount();
});

test('GitHub code copy acknowledgements keep one deadline and yield to the latest status', async (t) => {
    const world = server(t);
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const path = 'accounts/github-code';
    const connected = { token_saved: true, saved_repo: 'studio/next', current: 'studio/next', local_only: false };
    const here = { ...connected, saved_repo: '', local_only: true };
    let status = connected;
    world.state.githubOrigin = (method, body) => {
        if (method === 'GET') return status;
        if (body.action === 'local_only') { status = here; return { status: 'local_only' }; }
        if (!body.confirmation) return { status: 'preview', confirmation: 'binding', account: 'fictional',
            repo: connected.current, visibility: 'private' };
        status = connected;
        return { status: 'saved', repo: connected.current, visibility: 'private' };
    };
    let page;
    try {
        page = await world.mount(path);
        const form = world.find('[data-github-copy-form]');
        const local = world.find('[data-github-copy-local]');
        const connect = () => {
            form.querySelector('[name="target"]').value = connected.current;
            return form.fire('submit', { preventDefault() {}, submitter: form.querySelector('[value="connect"]') });
        };
        const refresh = async (answer) => { status = answer; world.show(path); await settle(); };
        const repaint = () => globalThis.window.dispatchEvent({ type: 'ouro:language-changed' });
        const words = (line) => [line.textContent, line.dataset.tone];
        const ended = ['', undefined];
        for (const [press, line, text, matching, newer] of [
            [connect, world.find('[data-github-copy-result]'), 'Connected studio/next.',
                { ...connected, current: 'Studio/Next' }, [here, { ...connected, saved_repo: 'studio/other' }, {}]],
            [() => local.fire('click'), world.find('[data-github-local-result]'), 'Code changes stay on this computer.',
                here, [connected, { ...here, saved_repo: 'studio/other' }, {}]],
        ]) {
            await refresh(connected);
            await press();
            t.mock.timers.tick(SAVE_ACK_MS - 1);
            await refresh(matching);
            repaint();
            assert.deepEqual(words(line), [text, 'ok']);
            t.mock.timers.tick(1);
            repaint();
            assert.deepEqual(words(line), ended, 'reading and repainting do not extend the acknowledgement');
            for (const changed of newer) {
                await refresh(connected);
                await press();
                assert.deepEqual(words(line), [text, 'ok']);
                await refresh(changed);
                assert.deepEqual(words(line), ended, 'an incompatible or unreadable status ends a standing acknowledgement');
                await refresh(matching);
                repaint();
                assert.deepEqual(words(line), ended, 'a later compatible read cannot restore an earlier acknowledgement');
            }
        }
    } finally {
        page?.unmount();
        t.mock.timers.reset();
    }
});

test('the family is registered, and every path of it names its page', () => {
    assert.equal(settingsPageFor('accounts')?.prefix, 'accounts');
    const title = settingsPageFor('accounts').title;
    assert.deepEqual(['accounts', 'accounts/codex', 'accounts/key/openai', 'accounts/key/new', 'accounts/key/custom'].map(title),
        ['Accounts and keys', 'Codex', 'OpenAI · Default', 'New key', 'New key']);
    assert.deepEqual(parseKeyPath('accounts/key/openrouter/research-credits'), { kind: 'openrouter', name: 'research-credits', fresh: false });
    assert.deepEqual(parseKeyPath('accounts/key/new'), { kind: '', name: '', fresh: true });
    assert.equal(parseKeyPath('accounts/key/nobody'), null, 'a word that names no provider is no key');
    assert.equal(parseKeyPath('accounts/codex'), null, 'a provider\'s page is not a key\'s');
    assert.equal(keyPath('openai-compatible', 'my server'), 'accounts/key/openai-compatible/my%20server');
    assert.equal(keyTitle(keyPath('openrouter', 'second')), 'OpenRouter · second', 'an added key is named by its stored name until a read names its label');
});

test('the rows of the page are data with one control per key, and search finds a key by its provider', () => {
    assert.deepEqual([rowById('GITHUB_TOKEN').control.kind, rowById('GITHUB_REPO').control.kind], ['secret', 'door']);
    assert.deepEqual([rowById('GITHUB_TOKEN').page, rowById('GITHUB_REPO').page, rowById('OPENAI_BASE_URL').page, rowById('OPENAI_BASE_URL').fold],
        ['accounts', 'accounts', 'accounts/key/openai', true]);
    // Every field of every provider card has exactly one home: its key's page (or, for the legacy address, the fold).
    const keys = [...ROWS, ...HAND_WRITTEN].flatMap((row) => row.keys);
    for (const card of PROVIDER_CARDS) {
        for (const field of card.fields) assert.equal(keys.filter((key) => key === field.settingKey).length, 1, field.settingKey);
        assert.ok(HAND_WRITTEN.some((row) => row.page === keyPath(card.kind) && settingsPageFor(row.page)), card.kind);
    }
    assert.equal(HAND_WRITTEN.find((row) => row.keys.includes('OUROBOROS_CONNECTIONS')).page, 'accounts');
});

test('a provider\'s head says how many take turns and who needs the owner, from what was read; nothing read is "Not checked"', () => {
    const payload = statusAnswer();
    const [codex, claude, cursor] = accountGroups(payload, { accountsRead: 'ok' });
    assert.deepEqual(providerRowFacts(codex), { meta: '16 of 18 in rotation', chip: { text: '1 needs sign-in', tone: 'warn' }, action: null });
    assert.deepEqual(providerRowFacts(claude), { meta: '2 of 2 in rotation', chip: null, action: null });
    assert.deepEqual(providerRowFacts(cursor), { meta: 'No account connected', chip: null, action: null }, 'a provider with no account says so once it was read');
    // A store nobody read claims nothing; a remembered roster is dated, raises no alarm and counts as it was read.
    assert.deepEqual(providerRowFacts(codex, { asked: false }), { meta: 'Not checked', chip: null, action: null });
    assert.deepEqual(providerRowFacts(codex, { accountsRead: 'failed' }), { meta: '16 of 18 in rotation · last known', chip: null, action: null });
    // The program's one fact rides only when this session already read it, and only when it asks for the owner.
    const installed = { selection: { path: '/vendor/claude', version: '2.4.0' } };
    assert.equal(providerRowFacts(claude, { program: { ...installed, updateAvailable: 'yes', newest: { status: 'available', version: '2.5.0' } } }).meta,
        '2 of 2 in rotation · program update: 2.5.0 available');
    assert.equal(providerRowFacts(claude, { program: { ...installed, updateAvailable: 'no' } }).meta, '2 of 2 in rotation');

    // A program the engine reads as absent: where it is missing, and the one press that installs it (and signs in, for
    // a provider with no account; its saved accounts need the program alone). Accounts unread still know the absence.
    const absent = (install = { available: true, reason: null, commands: [] }, operation = null) => ({ harness: 'cursor',
        selection: { path: null, version: null }, actions: { install }, updateAvailable: 'cannot_tell', newest: { status: 'not_read' }, operation });
    const connect = { label: 'Install & connect', connect: true };
    assert.deepEqual(providerRowFacts(cursor, { program: absent() }), { meta: 'Not installed where Claudexor runs', chip: null, action: connect });
    assert.deepEqual(providerRowFacts(cursor, { asked: false, program: absent() }).action, connect);
    // Accounts that could not be read (a refused roster, an engine on the retired account model) may hold one a first
    // sign-in would duplicate: the head installs the program alone and never promises to connect.
    for (const accountsRead of ['failed', 'not_read']) {
        assert.deepEqual(providerRowFacts(cursor, { accountsRead, program: absent() }).action, { label: 'Install', connect: false }, accountsRead);
    }
    assert.deepEqual(providerRowFacts(claude, { program: absent() }),
        { meta: '2 of 2 in rotation · program not installed', chip: null, action: { label: 'Install', connect: false } });
    assert.deepEqual(providerRowFacts({ harness: 'opencode', rows: [], programOnly: true }, { program: absent() }),
        { meta: 'Not installed where Claudexor runs', chip: null, action: { label: 'Install', connect: false } });
    assert.deepEqual(providerRowFacts({ harness: 'opencode', rows: [], programOnly: true }, { program: { ...absent(), ...installed } }),
        { meta: 'Program 2.4.0', chip: null, action: null }, 'installed, a program alone stays found by its version');
    // Where the engine cannot install it, its own reason is said and nothing is pressed; a failed install keeps its press.
    assert.deepEqual(providerRowFacts(cursor, { program: absent({ available: false, reason: 'cursor has no installer for linux.', commands: [] }) }),
        { meta: 'Not installed · cursor has no installer for linux.', chip: null, action: null, quoted: 'cursor has no installer for linux.' });
    assert.deepEqual(providerRowFacts(cursor, { program: absent(undefined, { id: 'op-1', state: 'failed', termination: 'confirmed' }) }),
        { meta: 'Not installed where Claudexor runs · the last install failed', chip: null, action: connect });
});

test('an unsettled press of the owner\'s own outranks the newest read of the program: no new install over it', () => {
    const absent = (install = { available: true, reason: null, commands: [] }) => ({ harness: 'cursor',
        selection: { path: null, version: null }, actions: { install }, updateAvailable: 'cannot_tell', newest: { status: 'not_read' }, operation: null });
    // What the press itself says. A request on its way is not proof that an installer runs.
    assert.deepEqual(providerPending({ request: { verb: 'Install' }, busy: true, entry: absent() }),
        { words: 'Install requested' });
    assert.deepEqual(providerPending({ request: { verb: 'Install' }, busy: false, entry: absent() }),
        { words: 'Install request unconfirmed' });
    // A newer press outranks a historical receipt: the receipt of an earlier operation says nothing about the press
    // now open, and its own words never stand over it.
    assert.deepEqual(providerPending({ request: { verb: 'Install' }, busy: false, entry: absent(),
        operation: { id: 'op-old', state: 'succeeded', outcome: 'changed' } }),
    { words: 'Install request unconfirmed' });
    // An operation the engine accepted and has not settled speaks in the engine's own words.
    assert.deepEqual(providerPending({ entry: absent(), operation: { id: 'op-1', state: 'running', phase: 'installing' } }),
        { words: 'Installing…' });
    // A settled press is no press: the ordinary absence stands again.
    assert.equal(providerPending({ entry: absent(), operation: { id: 'op-1', state: 'succeeded', outcome: 'changed' } }), null);

    const press = { words: 'Install request unconfirmed' };
    // A program alone: the press speaks, and no Install is offered over it.
    assert.deepEqual(providerRowFacts({ harness: 'opencode', rows: [], programOnly: true }, { program: absent(), pending: press }),
        { meta: 'Install request unconfirmed', chip: null, action: null });
    // An empty family: no "Install & connect" over the press either.
    assert.deepEqual(providerRowFacts({ harness: 'cursor', rows: [], status: { label: 'No account connected' } },
        { program: absent(), pending: press }),
    { meta: 'Install request unconfirmed', chip: null, action: null });
    // A family with accounts keeps its own line; the press rides beside it.
    const codex = accountGroups(statusAnswer(), { accountsRead: 'ok' })[0];
    assert.deepEqual(providerRowFacts(codex, { pending: press }),
        { meta: '16 of 18 in rotation · Install request unconfirmed', chip: { text: '1 needs sign-in', tone: 'warn' }, action: null });
    // Without a press the ordinary absence and its one press stand as they did.
    assert.deepEqual(providerRowFacts({ harness: 'cursor', rows: [], status: { label: 'No account connected' } }, { program: absent() }),
        { meta: 'Not installed where Claudexor runs', chip: null, action: { label: 'Install & connect', connect: true } });
});

test('an account Google refuses where it runs takes no turn: the provider\'s head and bars count it apart (#793)', () => {
    // Claudexor #793, synthetic projections: one account in rotation, one Google refuses where it runs, one switched off.
    const row = (id, over = {}) => ({ harness: 'agy', profile_id: id, display_name: id, enabled: true, identity: {},
        status: { availability: 'available', verification: 'passed', verification_source: 'vendor' }, ...over });
    const abroad = row('abroad', { location_refusal: LOCATION_REFUSAL_SENTENCE, status: { availability: 'available',
        verification: 'failed', verification_source: 'vendor', verification_reason: 'unsupported_location' } });
    const rows = [abroad, row('off', { enabled: false }), row('home')];
    assert.deepEqual(providerRowFacts({ harness: 'agy', rows }), { meta: '1 of 3 in rotation', chip: null, action: null },
        'no turn, and no sign-in asked');
    const glance = quotaBars(rows, { quota: [] });
    assert.deepEqual(glance.bars.map((bar) => bar.state), ['ok', 'away', 'off']);
    assert.equal(glance.bars[1].left, null, 'its bar draws no height');
    assert.equal(glance.words, '1 in rotation · 1 unavailable in this location · 1 out of rotation');
    // Switched off, it is the owner's switch first; unread, a remembered refusal still asks for nothing.
    assert.deepEqual(quotaBars([{ ...abroad, enabled: false }], { quota: [] }).bars.map((bar) => bar.state), ['off']);
    assert.deepEqual(quotaBars([abroad], { quota: [] }, { accountsRead: 'failed' }).bars.map((bar) => bar.state), ['away']);
});

test('a provider page\'s lead promises turns only to accounts that take them, by its head\'s own count (#793)', () => {
    // Synthetic projections: healthy accounts keep the benefit of taking turns; a switched-off account, one waiting for
    // a sign-in and one Google refuses where it runs are counted apart, as the head in the list counts them.
    const row = (harness, id, over = {}) => ({ harness, profile_id: id, display_name: id, enabled: true, identity: {},
        status: { availability: 'available', verification: 'passed', verification_source: 'vendor' }, ...over });
    const abroad = row('agy', 'abroad', { location_refusal: LOCATION_REFUSAL_SENTENCE, status: { availability: 'available',
        verification: 'failed', verification_source: 'vendor', verification_reason: 'unsupported_location' } });
    const signedOut = row('agy', 'signed-out', { status: { availability: 'available', verification: 'failed',
        verification_source: 'vendor' } });
    const off = row('agy', 'off', { enabled: false });
    assert.equal(providerLead([row('codex', 'work')]), 'One account. Add a second one and they take turns.');
    assert.equal(providerLead([abroad]), 'One account, not in rotation now.', 'a refused account is offered no turn');
    assert.equal(providerLead(['a', 'b', 'c'].map((id) => row('codex', id))),
        '3 accounts take turns, so a spent quota does not stop the work.');
    assert.equal(providerLead([row('agy', 'home'), row('agy', 'home-2'), abroad, off]),
        '2 of 4 accounts take turns, so a spent quota does not stop the work.');
    assert.equal(providerLead([row('agy', 'home'), abroad, signedOut, off]), '4 accounts, 1 in rotation now.');
    assert.equal(providerLead([abroad, signedOut, off]), '3 accounts, none in rotation now.');
    assert.equal(providerLead([]), 'No account yet.');
    const claudeLead = providerLead(['a', 'b', 'c', 'd'].map(id => row('claude', id)), true, true);
    assert.match(claudeLead, /Agent accounts/i);
    assert.match(claudeLead, /4 of 4 in rotation/i);
    assert.equal(providerLead([row('codex', 'work')], false), '', 'accounts not read say nothing');
});

test('the glance is one bar per account from windows that were read; the accounts that need sign-in stand first on the page', () => {
    const payload = statusAnswer();
    const rows = accountGroups(payload, { accountsRead: 'ok' })[0].rows;
    assert.equal(quotaLeft(payload, rows[0]), 1);
    assert.equal(quotaLeft(payload, rows[10]), 0.5);
    assert.equal(quotaLeft({ quota: [] }, rows[0]), null, 'no reading is no number');
    // The row says "Limits not checked" after a failed read; its ring keeps no share from before it.
    const ring = (quotaRead) => accountMarkHtml({ row: rows[10], badge: { tone: 'ok' } }, payload, quotaRead);
    assert.match(ring('ok'), /settings-gauge-lit/);
    for (const read of ['failed', 'transport', 'not_read']) assert.doesNotMatch(ring(read), /settings-gauge-lit/, read);
    const glance = quotaBars(rows, payload);
    assert.equal(glance.bars.length, 18);
    assert.equal(glance.words, '16 in rotation · 1 spent · 1 needs sign-in · 1 out of rotation');
    assert.deepEqual(glance.bars.map((bar) => bar.state).slice(-3), ['spent', 'need', 'off']);
    const lefts = glance.bars.filter((bar) => bar.state === 'ok').map((bar) => bar.left);
    assert.deepEqual(lefts, [...lefts].sort((a, b) => b - a), 'the ones that take turns, by what they have left');
    assert.ok(quotaBars(rows, payload, { quotaRead: 'failed' }).bars.every((bar) => bar.left === null), 'a window that was not read draws no height');

    const html = harnessFamilyMarkup(accountGroups(payload, { accountsRead: 'ok' })[0], payload, { accountsRead: 'ok', quotaRead: 'ok' });
    const order = [...html.matchAll(/data-profile="([^"]+)"/g)].map((hit) => hit[1]);
    assert.equal(order[0], 'studio-03', 'the account whose login failed leads');
    assert.deepEqual(order.slice(1, 4), ['studio-01', 'studio-02', 'studio-04'], 'the rest keep the engine\'s order');
    // Kept unknown, the same rows raise no alarm and keep their order.
    const stale = harnessFamilyMarkup(accountGroups(payload, { accountsRead: 'failed' })[0], payload, { accountsRead: 'failed', quotaRead: 'failed' });
    assert.equal([...stale.matchAll(/data-profile="([^"]+)"/g)][0][1], 'studio-01');
    // A row's place in rotation is a switch; what is rare waits behind More; the program's row stands above.
    assert.equal((html.match(/role="switch" data-harness-toggle/g) || []).length, 18);
    assert.match(html, /data-harness-login>Sign in<\/button><button[^>]*data-harness-remove data-rare>/, 'Sign in stands on the line under the words of the account that needs it, the switch keeps the row\'s end');
    assert.equal((html.match(/data-harness-login data-rare>Sign in again</g) || []).length, 17);
    const actionsOf = [...html.matchAll(/<div class="harness-account-actions">([\s\S]*?)<\/div>/g)].map((hit) => hit[1]);
    assert.equal(actionsOf.length, 18);
    assert.ok(actionsOf.every((part) => /data-harness-toggle/.test(part) && /data-resources/.test(part) && !/data-harness-login|data-harness-remove/.test(part)),
        'every row keeps only its switch and More at its end, whether or not it needs sign-in');
    assert.equal((html.match(/data-harness-remove data-rare>Remove</g) || []).length, 18);
    assert.doesNotMatch(html, /title="/, 'no fact lives in a hover title');
});

test('showing the list reads no status, starts no daemon and calls no provider; a provider observes independently and wakes once', async (t) => {
    const world = server(t, { status: statusAnswer({ daemon: { state: 'stale', runtime: { state: 'ready' } }, reads: 'not_read' }) });
    t.after(() => { destroyHarnessAccounts(); });
    const before = { subscribers: claudexorStatus.subscriberCount, polling: claudexorStatus.polling };
    const list = await world.mount('accounts');
    world.show('accounts');
    world.show('');
    await settle();
    const inventory = 'GET /api/claudexor/maintenance/harnesses';
    assert.deepEqual(starts(world).filter((line) => line !== inventory), [], 'the list is drawn from what the shared store already holds');
    assert.ok(starts(world).includes(inventory), 'and the program inventory as it stands: never fresh, never its latest, so never a start');
    assert.equal(claudexorStatus.polling, before.polling, 'and its subscriber arms no poll');
    // One head per provider, never a row per account; an unread store says so in words and offers one Check.
    assert.deepEqual(world.all('[data-provider-rows]')[0].children.map((head) => head.dataset.entryId), ['codex', 'claude', 'cursor', 'agy']);
    assert.match(world.find('[data-provider-rows]').textContent, /Not checked/);
    assert.equal(world.find('[data-accounts-check]').hidden, false);
    // Claudexor engines have their own page (settings_computers.js): this list reads nothing of them.
    assert.deepEqual([...new Set(world.state.calls.map((call) => `${call.method} ${call.path}`))].sort(),
        ['GET /api/claudexor/maintenance/harnesses', 'GET /api/extensions', 'GET /api/settings'],
        'only the settings document, the skills and the programs are read');
    list.unmount();

    // The provider's page starts one full discovery and one independent passive observation.
    // The passive envelope carries no lifecycle: activation joins that full read and wakes the stale home once.
    world.state.calls.length = 0;
    const page = await world.mount('accounts/codex');
    assert.deepEqual(starts(world).filter((line) => line.includes('status')), [
        'GET /api/claudexor/status', 'GET /api/claudexor/status?view=quota']);
    assert.deepEqual(starts(world).filter((line) => line.includes('wake')), ['POST /api/claudexor/wake']);
    assert.deepEqual(starts(world).filter((line) => !/\/claudexor\/(status|wake|maintenance\/harnesses)(\?|$)/.test(line)), [],
        'opening the provider starts no provider refresh, login, model catalog or review-pool read');
    const programs = world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses' && /checkLatest=true/.test(call.url));
    assert.equal(programs.length, 1, 'the program is read once, with its latest version');
    assert.equal(world.all('.harness-account-row').length, 18, 'this provider\'s accounts, and no other\'s');
    assert.ok(world.all('.harness-account-row').every((row) => row.dataset.harness === 'codex'));
    // The frame: Refresh, then Restart Claudexor (hidden until an owned engine was ever started), in words.
    assert.equal(world.find('#btn-harness-refresh').textContent, 'Refresh');
    assert.equal(world.find('#btn-claudexor-restart').textContent, 'Restart Claudexor');
    assert.ok(world.find('[data-family-maintenance]'), 'the program\'s row has its host above the accounts');
    const family = world.find('[data-family="codex"]');
    const login = family.querySelector('[data-family-login]');
    const program = family.querySelector('[data-family-maintenance]');
    await claudexorStatus.observe({ afterCurrent: true });
    assert.equal(world.find('[data-family="codex"]'), family);
    assert.equal(world.find('[data-family-login]'), login);
    assert.equal(world.find('[data-family-maintenance]'), program);
    // Another page of Settings shown while this one stands reads nothing more.
    world.state.calls.length = 0;
    world.show('accounts');
    world.show('');
    await settle();
    assert.deepEqual(starts(world), []);
    page.unmount();
    assert.equal(claudexorStatus.subscriberCount, before.subscribers, 'both pages let the store go');
});

test('a program the engine reads as absent stands in the list with its one press; its page does the press once', async (t) => {
    const install = { available: true, reason: null, commands: [] };
    const absent = (harness) => ({ harness, selection: { path: null, realPath: null, version: null, versionOutput: null, overrideEnv: null, overrideValue: null },
        newest: { status: 'not_read', source: null }, updateAvailable: 'cannot_tell', releaseNotesUrl: null, observedAt: '2026-11-26T12:00:00Z', operation: null,
        actions: { install, update: { available: false, reason: 'No program is selected; use Install.', commands: [] }, exactVersion: { available: false, reason: 'x', commands: [] } } });
    const world = server(t);
    world.state.inventory = [absent('agy'), absent('opencode')];
    let answer;
    world.state.login = () => new Promise((resolve) => { answer = resolve; });
    t.after(() => { destroyHarnessAccounts(); });
    const list = await world.mount('accounts');
    const heads = () => world.find('[data-provider-rows]').children;
    assert.deepEqual(heads().map((head) => head.dataset.entryId), ['codex', 'claude', 'cursor', 'agy', 'opencode']);
    const head = (id) => heads().find((node) => node.dataset.entryId === id);
    assert.match(head('agy').textContent, /Not installed where Claudexor runs/);
    const words = (text) => String(text).replace(/&amp;/g, '&');  // the text-only DOM keeps the markup's entities
    assert.equal(words(head('agy').querySelector('[data-program-install]').textContent), 'Install & connect');
    assert.equal(words(head('agy').querySelector('[data-program-install]').getAttribute('aria-label')), 'Install & connect Antigravity');
    assert.equal(head('opencode').querySelector('[data-program-install]').textContent, 'Install', 'a program alone is installed, no sign-in promised');
    assert.equal(head('codex').querySelector('[data-program-install]'), null, 'a program not read as absent has no such press');

    // The press opens the program's page, which does it once: Install & connect is Connect, which installs it first.
    const page = new Stub('div');
    globalThis.document.body.appendChild(page);
    const handles = [];
    world.ctx.openSettings = (path) => { world.opened.push(path); handles.push(settingsPageFor(path).mount(page, { path, row: '', ctx: world.ctx })); return true; };
    const press = (id) => world.container.fire('click', { target: head(id).querySelector('[data-program-install]') });
    await press('agy');
    assert.deepEqual(world.opened, ['accounts/agy']);
    await settle();
    const logins = () => world.state.calls.filter((call) => call.path === '/api/claudexor/login');
    assert.deepEqual(logins().map((call) => call.body), [{ harness: 'agy', login_flow: 'device_auth' }]);
    // The first sign-in only asks for a name: nothing is said installed, only what may happen.
    assert.match(page.querySelector('[data-login-state]').textContent, /^Connecting Antigravity; if it is still missing where Claudexor runs, it is installed first…$/);
    answer(response({ error: 'Antigravity keeps each account under its own name.', code: 'credential_profile_required',
        required_actions: ['add_named_account'] }, 400));
    await settle();
    assert.ok(page.querySelector('[data-profile-name-entry]'), 'the engine\'s own next step: a name for the account');
    const rereads = () => world.state.calls.filter((call) => /maintenance\/harnesses\?harness=agy&fresh=true/.test(call.url)).length;
    assert.equal(rereads(), 1, 'the program it met absent is read again');
    // The named sign-in: the engine saves the name, then installs the program first. An installer that failed: the program
    // row says so and reads it again; a release-notes page is no install guide and what the engine ran never runs again.
    const name = async (value) => {
        const field = page.querySelector('[data-profile-name-input]');
        field.value = value;
        await field.fire('input');
        await page.querySelector('[data-profile-name-submit]').fire('click');
        await settle();
    };
    world.state.inventory = [{ ...absent('agy'), releaseNotesUrl: 'https://vendor.invalid/agy/releases', operation: { id: 'op-9', harness: 'agy', state: 'failed', termination: 'confirmed',
        outcome: 'unknown', mutation: 'none', finishedAt: '2026-11-26T12:01:00Z',
        commands: [{ binary: 'npm', args: ['install', '-g', 'vendor-agy'], env: {}, script: null }] } }, absent('opencode')];
    world.state.login = () => response({ error: 'The installer exited with 1.', code: 'installer_failed', context: { operationId: 'op-9' } }, 503);
    await name('work');
    assert.deepEqual(logins().at(-1).body, { harness: 'agy', login_flow: 'device_auth', profile_id: 'work' });
    assert.equal(rereads(), 2, 'the named answer reads it again too');
    const program = () => page.querySelector('[data-family-maintenance="agy"]').textContent;
    assert.match(program(), /Install failed/);
    assert.match(program().split('Details')[0], /Install[\s\S]*Check again/);
    assert.doesNotMatch(program().split('Details')[0], /npm install|To install it by hand/);
    // The saved name keeps its place: the list's head now has an account, so its press installs the program alone, and
    // the engine's earlier accounts stand as they were.
    world.state.status.profiles.profiles.push({ profile: { harness_id: 'agy', profile_id: 'work', credential_kind: 'config_dir_login' },
        status: { verification: 'failed', verification_source: 'vendor' }, identity: {} });
    await claudexorStatus.refresh();
    await settle();
    assert.equal(head('agy').querySelector('[data-program-install]').textContent, 'Install', 'no second account from the list');
    assert.match(head('codex').textContent, /16 of 18 in rotation/);
    // Again, and installed: the program row says so, while the sign-in it opened stands as it is.
    const installed = { ...absent('agy'), updateAvailable: 'no', selection: { path: '/vendor/agy', realPath: '/vendor/agy', version: '1.11.3',
        versionOutput: '1.11.3', overrideEnv: null, overrideValue: null } };
    world.state.inventory = [installed, absent('opencode')];
    world.state.job = { job_id: 'job-agy', job: { state: 'waiting_for_input', phase: 'awaiting_user', harness: 'agy' }, sequence: 1,
        cursor: 'c', deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://signin.example/agy' } };
    world.state.login = () => response(world.state.job);
    await page.querySelector('[data-login-retry]').fire('click');
    await settle();
    assert.deepEqual(logins().at(-1).body, { harness: 'agy', login_flow: 'device_auth', profile_id: 'work' }, 'retried on the same name');
    assert.deepEqual([...new Set(logins().map((call) => call.body.profile_id).filter(Boolean))], ['work'], 'no second account');
    assert.equal(rereads(), 3);
    const card = page.querySelector('[data-login-card]');  // the text-only DOM draws it in the page's own host
    assert.ok(card.querySelector('[data-open-signin]'), 'the sign-in link stands');
    assert.match(program(), /Program 1\.11\.3/);
    assert.doesNotMatch(words(page.querySelector('[data-family="agy"]').textContent), /Install & connect/);
    await claudexorStatus.observe({ afterCurrent: true });
    await settle();
    assert.equal(page.querySelector('[data-login-card]'), card, 'a repaint keeps the open sign-in');
    assert.ok(card.querySelector('[data-open-signin]'));
    // Opened again, the page installs and signs in nothing by itself.
    const before = logins().length;
    handles.splice(0).forEach((handle) => handle?.unmount?.());
    handles.push(settingsPageFor('accounts/agy').mount(page, { path: 'accounts/agy', row: '', ctx: world.ctx }));
    await settle();
    assert.equal(logins().length, before);
    // Its one account failed its check: the lead promises it no turn, nor one a second account would bring (#793).
    assert.equal(page.querySelector('[data-provider-lead]').textContent, 'One account, not in rotation now.');

    // Install on a program alone runs the program row's Install, once.
    await press('opencode');
    await settle();
    const installs = () => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/operations');
    assert.deepEqual(installs().map((call) => call.body), [{ harness: 'opencode', target: { kind: 'latest' } }]);
    assert.equal(page.querySelector('[data-provider-lead]').textContent, '', 'a program alone has no account to speak of');
    assert.match(page.querySelector('[data-family-maintenance="opencode"]').textContent, /Installing…[\s\S]*Cancel install/);
    handles.splice(0).forEach((handle) => handle?.unmount?.());
    handles.push(settingsPageFor('accounts/opencode').mount(page, { path: 'accounts/opencode', row: '', ctx: world.ctx }));
    await settle();
    assert.equal(installs().length, 1);
    assert.equal(logins().length, before);
    // Installed, a program alone stays in the list, found by its version and with nothing more to press. The inventory
    // carries the install's own receipt, as the engine's does: the shared session leaves no press unresolved here.
    world.state.inventory = [installed, { ...installed, harness: 'opencode', selection: { ...installed.selection, path: '/vendor/opencode', version: '0.9.0' },
        operation: { id: 'op-1', harness: 'opencode', state: 'succeeded', outcome: 'changed', mutation: 'none', termination: 'not_applicable',
            before: null, after: { version: '0.9.0' }, finishedAt: '2026-11-26T12:02:00Z', commands: [], limitations: [], progress: [] } }];
    world.show('accounts');
    await settle();
    assert.match(head('opencode').textContent, /Program 0\.9\.0/);
    assert.equal(head('opencode').querySelector('[data-program-install]'), null);
    handles.forEach((handle) => handle?.unmount?.());
    list.unmount();
    world.state.status.profiles.profiles.pop();  // the shared store as the next test expects it: no Antigravity account
    await claudexorStatus.refresh();
});

test('a head\'s Install is an install to its page: it reads once, sends one install, and never an update', async (t) => {
    const install = { available: true, reason: null, commands: [] };
    // A program of its own in this file: the session keeps what it read of each, and a neighbour's operation is not this test's.
    const program = (installed) => ({ harness: 'copilot', selection: installed ? { path: '/vendor/copilot', realPath: '/vendor/copilot', version: '1.0.0', versionOutput: '1.0.0', overrideEnv: null, overrideValue: null }
        : { path: null, realPath: null, version: null, versionOutput: null, overrideEnv: null, overrideValue: null },
    newest: { status: installed ? 'available' : 'not_read', version: '2.0.0', source: null }, updateAvailable: installed ? 'yes' : 'cannot_tell', releaseNotesUrl: null,
    observedAt: '2026-11-26T12:00:00Z', operation: null, actions: { install, update: { available: installed, reason: installed ? null : 'No program is selected; use Install.', commands: [] },
        exactVersion: { available: installed, reason: null, commands: [] } } });
    const world = server(t);
    world.state.inventory = [program(true)];  // another read found it installed, with an update offered
    t.after(() => { destroyHarnessAccounts(); });
    const list = await world.mount('accounts');
    const page = new Stub('div');
    globalThis.document.body.appendChild(page);
    const handle = settingsPageFor('accounts/copilot').mount(page, { path: 'accounts/copilot', row: '', ctx: world.ctx });
    await settle();
    const calls = () => world.state.calls.filter((call) => /maintenance\/(operations|harnesses\?harness=copilot)/.test(call.url))
        .map((call) => `${call.method} ${call.path}${call.body ? ` ${JSON.stringify(call.body)}` : ''}`);
    const press = async () => { const at = calls().length; assert.equal(familyAction('copilot', 'install'), true); await settle(); return calls().slice(at); };
    // The press the list head captured says Install. The page holds the program installed: nothing is sent, in particular
    // no update, and nothing is read for it either.
    assert.deepEqual(await press(), []);
    // Read absent again, as the list's own read does when shown: the press reads the program once more first. A refused
    // read sends nothing and leaves the press free; the answer that finds it absent sends one install.
    world.state.inventory = [program(false)];
    world.show('accounts');
    await settle();
    world.state.inventoryRefused = true;
    assert.deepEqual(await press(), ['GET /api/claudexor/maintenance/harnesses']);
    world.state.inventoryRefused = false;
    assert.deepEqual(await press(), ['GET /api/claudexor/maintenance/harnesses', 'POST /api/claudexor/maintenance/operations {"harness":"copilot","target":{"kind":"latest"}}']);
    // The install the engine accepted reports its own receipt in the next inventory, as it does live: no press of this
    // test stays open in the shared session for a neighbour's list to carry.
    world.state.inventory = [{ ...program(true), operation: { id: 'op-1', harness: 'copilot', state: 'succeeded', outcome: 'changed',
        mutation: 'none', termination: 'not_applicable', before: null, after: { version: '2.0.0' }, finishedAt: '2026-11-26T12:02:00Z',
        commands: [], limitations: [], progress: [] } }];
    world.show('accounts');
    await settle();
    handle.unmount();
    list.unmount();
});

test('an install the engine accepted and has not settled keeps the provider\'s head and offers no new install', async (t) => {
    const install = { available: true, reason: null, commands: [] };
    const program = (installed) => ({ harness: 'copilot', selection: installed ? { path: '/vendor/copilot', realPath: '/vendor/copilot', version: '1.0.0', versionOutput: '1.0.0', overrideEnv: null, overrideValue: null }
        : { path: null, realPath: null, version: null, versionOutput: null, overrideEnv: null, overrideValue: null },
    newest: { status: installed ? 'available' : 'not_read', version: '2.0.0', source: null }, updateAvailable: installed ? 'yes' : 'cannot_tell', releaseNotesUrl: null,
    observedAt: '2026-11-26T12:00:00Z', operation: null, actions: { install, update: { available: installed, reason: installed ? null : 'No program is selected; use Install.', commands: [] },
        exactVersion: { available: installed, reason: null, commands: [] } } });
    const world = server(t);
    world.state.inventory = [program(false)];
    const settled = { id: 'op-2', harness: 'copilot', state: 'succeeded', outcome: 'changed',
        mutation: 'none', termination: 'not_applicable', before: null, after: { version: '2.0.0' }, finishedAt: '2026-11-26T12:10:00Z',
        commands: [], limitations: [], progress: [] };
    t.after(() => { destroyHarnessAccounts(); });
    const list = await world.mount('accounts');
    const headOf = (id) => [...world.find('[data-provider-rows]').children].find((node) => node.dataset.entryId === id);
    const page = new Stub('div');
    globalThis.document.body.appendChild(page);
    let handle = null;
    try {
        // The ordinary absence: the head says it and offers the one press that installs it.
        assert.match(headOf('copilot').textContent, /Not installed where Claudexor runs/);
        assert.equal(headOf('copilot').querySelector('[data-program-install]').textContent, 'Install');
        // The press: the provider's page stands for it, and the engine accepts the install.
        handle = settingsPageFor('accounts/copilot').mount(page, { path: 'accounts/copilot', row: '', ctx: world.ctx });
        await settle();
        assert.equal(familyAction('copilot', 'install'), true);
        await settle();
        // The install has not settled: the head says the press itself and offers no new install over it.
        assert.match(headOf('copilot').textContent, /Installing…/);
        assert.equal(headOf('copilot').querySelector('[data-program-install]'), null, 'no new install over an unsettled press');
        assert.equal(headOf('copilot').dataset.openPath, 'accounts/copilot',
            'the head opens the same provider, where the operation is recovered');
        // The operation settles: the ordinary head stands again.
        world.state.inventory = [{ ...program(true), operation: settled }];
        world.show('accounts');
        await settle();
        assert.match(headOf('copilot').textContent, /Program 1\.0\.0/);
        assert.equal(headOf('copilot').querySelector('[data-program-install]'), null);
    } finally {
        // The session keeps an unsettled press across tests: settle it here, whatever the assertions above did.
        world.state.inventory = [{ ...program(true), operation: settled }];
        world.show('accounts');
        await settle();
        handle?.unmount?.();
        list.unmount();
    }
});

test('a program row left from an earlier read is no current fact: a list whose own read was refused offers no install', async (t) => {
    const world = server(t);
    world.state.inventory = [{ harness: 'opencode', selection: { path: null, version: null }, newest: { status: 'not_read', source: null },
        updateAvailable: 'cannot_tell', operation: null, actions: { install: { available: true, reason: null, commands: [] } } }];
    let list = await world.mount('accounts');
    const heads = () => world.find('[data-provider-rows]').children.map((head) => head.dataset.entryId);
    assert.ok(heads().includes('opencode') && world.find('[data-program-install]'));
    list.unmount();
    world.state.inventoryRefused = true;  // the engine has stopped since: the session's row stays, the list says nothing of it
    list = await world.mount('accounts');
    assert.deepEqual(heads(), ['codex', 'claude', 'cursor', 'agy']);
    assert.equal(world.find('[data-program-install]'), null);
    assert.doesNotMatch(world.find('[data-provider-rows]').textContent, /Not installed/);
    list.unmount();
});

test('Claudexor stopped: the list says once that Connect installs a missing program, and one press that says it starts the daemon lists them', async (t) => {
    const absent = (harness) => ({ harness, selection: { path: null, version: null }, newest: { status: 'not_read', source: null },
        updateAvailable: 'cannot_tell', operation: null, actions: { install: { available: true, reason: null, commands: [] } } });
    const world = server(t, { status: statusAnswer({ daemon: { state: 'stale', runtime: { state: 'ready' } }, reads: 'not_read' }) });
    world.state.inventoryRefused = true;
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();  // the engine as the app last heard it: installed and idle
    let list = await world.mount('accounts');
    const line = () => world.find('[data-programs-unknown]');
    const press = () => line().querySelector('[data-program-action="find"]');
    const heads = () => world.find('[data-provider-rows]').children;
    const effects = () => world.state.calls.filter((call) => /\/api\/claudexor\/(wake|login|maintenance\/operations)/.test(call.path));
    assert.equal(line().hidden, false);
    assert.match(line().textContent, /^If a program is missing, Connect tries to install it first\./);
    assert.equal(press().textContent, 'Show programs to install (starts the agent daemon)');
    assert.deepEqual(heads().map((head) => head.dataset.entryId), ['codex', 'claude', 'cursor', 'agy']);
    assert.doesNotMatch(world.find('[data-provider-rows]').textContent, /Not installed|Install &amp; connect/, 'an unread program is never said absent');
    // Observed and shown again, the list starts nothing.
    await claudexorStatus.observe({ afterCurrent: true });
    world.show('accounts');
    await settle();
    assert.deepEqual(effects(), []);

    // A start the engine refuses says so in its words and leaves the press.
    world.state.wakeAnswer = () => response({ error: 'claudexor_unavailable: The engine could not start.' }, 503);
    await world.container.fire('click', { target: press() });
    await settle();
    assert.equal(world.state.wakes, 1);
    assert.match(line().textContent, /Could not start the agent daemon: claudexor_unavailable: The engine could not start\./);
    assert.equal(press().textContent, 'Show programs to install (starts the agent daemon)');
    // A recovery that outlasted the wait is a started engine: no failed start is said.
    world.state.wakeAnswer = () => response({ error: 'daemon_recovery_only: still recovering', code: 'daemon_recovery_only' }, 503);
    await world.container.fire('click', { target: press() });
    await settle();
    assert.doesNotMatch(line().textContent, /Could not start|daemon_recovery_only/);
    // It starts: the programs as it reads them, each missing one with its one press; the line has said its part.
    world.state.wakeAnswer = null;
    world.state.onWake = () => { world.state.inventoryRefused = false; world.state.inventory = [absent('agy'), absent('opencode')]; };
    await world.container.fire('click', { target: press() });
    await settle();
    assert.equal(world.state.wakes, 3);
    assert.equal(line().hidden, true);
    assert.deepEqual(heads().map((head) => head.dataset.entryId), ['codex', 'claude', 'cursor', 'agy', 'opencode']);
    const head = (id) => heads().find((node) => node.dataset.entryId === id);
    assert.match(head('agy').textContent, /Not installed where Claudexor runs/);
    assert.equal(head('opencode').querySelector('[data-program-install]').textContent, 'Install');
    assert.deepEqual(effects().map((call) => call.path), Array(3).fill('/api/claudexor/wake'), 'it installs and signs in nothing');
    list.unmount();

    // An engine that runs yet refuses its inventory (one too old for it): its own words, and a press that only reads
    // the programs again — the right side always offers a way past a refusal, and it promises no start.
    world.state.inventoryRefused = 'Update the app or connect an engine at version 6.0.0 or newer to install or update harness programs.';
    world.state.status = statusAnswer();
    await claudexorStatus.refresh();
    list = await world.mount('accounts');
    assert.equal(line().hidden, false);
    assert.match(line().textContent, /Connect tries to install it first\.[\s\S]*Update the app or connect an engine at version 6\.0\.0 or newer/);
    assert.equal(press().textContent, 'Show programs to install (reads the programs again)');
    const wakes = world.state.wakes;
    world.container.fire('click', { target: press() });
    await settle();
    assert.equal(world.state.wakes, wakes, 'the engine serves already: the press starts nothing');
    assert.equal(line().hidden, false, 'the refusal stands until a fresh read answers');
    list.unmount();
});

test('the list draws a head per key that exists and a row per provider that has none; a head\'s switch writes one entry at once', async (t) => {
    const world = server(t);
    const list = await world.mount('accounts');
    const heads = () => world.find('[data-key-rows]').children;
    assert.deepEqual(heads().map((head) => head.dataset.entryId), ['openrouter', 'openrouter@research-credits']);
    assert.match(heads()[0].textContent, /OpenRouter · Default\s*Main/);
    assert.match(heads()[1].textContent, /OpenRouter · Research credits\s*No role uses it/);
    const more = world.find('[data-more-rows]');
    assert.equal(more.children.length, 10, 'More providers holds the eight unconfigured kinds, one Kimi door and one Hopscotch door');
    assert.match(more.querySelector('[data-open-path="accounts/key/new/kimi-code"]').textContent, /^\s*Kimi\s*Membership or pay as you go\s*$/,
        'its words name both plans; its page asks which');
    assert.equal(more.querySelector('[data-open-path="accounts/key/new/kimi-payg"]'), null);
    assert.equal(world.find('[data-settings-fold]').hidden, false);
    assert.doesNotMatch(world.container.textContent, /sk-or-real|sk-or-second|ghp_real/, 'no key is ever drawn');
    // A head with a switch says where its press leads right after its name, before its chip, and its switch alone ends
    // the row; a head without one (a program's) keeps that sign at its end (#4373 item 10).
    const signs = (head) => ['.ui-row-title', '.ui-row-actions'].map((part) => Boolean(head.querySelector(part)?.querySelector('.ui-door-sign')));
    assert.deepEqual(heads().map(signs), [[true, false], [true, false]]);
    assert.deepEqual(heads().map((head) => head.querySelector('.ui-row-actions').children.map((node) => node.className)), [['ui-switch'], ['ui-switch']]);
    const programs = world.find('[data-provider-rows]').children;
    assert.ok(programs.length && programs.every((head) => signs(head).join() === 'false,true'), 'a head without a switch keeps its sign at the end');

    // Off for an added key: its one entry changes, with the token of the fresh read.
    const second = heads()[1].querySelector('[data-entry-switch]');
    second.checked = false;
    await world.container.fire('change', { target: second });
    await settle();
    assert.equal(world.posts().length, 1);
    assert.deepEqual(world.posts()[0], { OUROBOROS_CONNECTIONS: [{ kind: 'openrouter', name: 'research-credits', label: 'Research credits', api_key: MASK, enabled: false }],
        if_unchanged: { OUROBOROS_CONNECTIONS: 'list-1' } });
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].api_key, 'sk-or-second', 'the kept mask kept the stored secret');
    assert.equal(heads()[1].querySelector('[data-entry-switch]').hasAttribute('checked'), false);
    // Off for a built-in key: the secret-free row that names it; on again takes that row away.
    assert.equal((await setKeyEnabled({ kind: 'openrouter' }, false)).state, 'saved');
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS.at(-1), { kind: 'openrouter', name: 'default', enabled: false });
    assert.equal((await setKeyEnabled({ kind: 'openrouter' }, true, { revision: editRevision('openrouter', 1001) })).state, 'saved');
    assert.ok(!world.posts().at(-1).OUROBOROS_CONNECTIONS.some((row) => row.name === 'default'));

    // A list that changed between the read and the write is refused and never retried: one request, and the head
    // shows what is stored.
    const before = world.posts().length;
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        const answer = await realFetch(url, init);
        if ((init.method || 'GET') === 'GET' && String(url) === '/api/settings') world.state.revision += 1;  // another device wrote meanwhile
        return answer;
    };
    const outcome = await setKeyEnabled({ kind: 'openrouter', name: 'research-credits' }, true,
        { revision: editRevision('openrouter@research-credits', 1001) });
    globalThis.fetch = realFetch;
    assert.equal(outcome.state, 'changed_elsewhere');
    assert.equal(world.posts().length, before + 1, 'refused once, not retried');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, false, 'nothing was written');
    assert.equal(editorLine(outcome).text, 'Changed on another device. This is the current value.');
    // A key that is gone is no entry to switch: nothing is sent.
    assert.equal((await setKeyEnabled({ kind: 'openrouter', name: 'nobody' }, false)).state, 'changed_elsewhere');
    assert.equal(world.posts().length, before + 1);
    list.unmount();
});

// #3345: a read takes no key's head and no press from it. A refused press is turned back on the switch pressed; a read
// while a write is in flight draws that switch as pressed and held, never as stored; the caret stays on its switch.
test('a key\'s switch keeps its head through reads: held while its write is in flight, turned back when refused', async (t) => {
    const world = server(t);
    const list = await world.mount('accounts');
    const heads = () => world.find('[data-key-rows]').children;
    const [first, second] = heads();
    const neighbour = first.querySelector('[data-entry-switch]'), input = second.querySelector('[data-entry-switch]');
    const press = (on) => { input.focus(); input.checked = on; return world.container.fire('change', { target: input }); };

    world.state.refuse = [{ saved: false, code: 'settings_changed_elsewhere', error: 'Changed on another device. Reload the current value before saving.' }, 409];
    await press(false);
    await settle();
    assert.match(world.find('[data-entry-result]').textContent, /Changed on another device/);
    assert.equal(heads()[1], second, 'the head drawn as before keeps its nodes');
    assert.equal(second.querySelector('[data-entry-switch]'), input);
    assert.deepEqual([input.checked, input.disabled, input.hasAttribute('aria-busy')], [true, false, false], 'turned back, pressable again');
    assert.equal(globalThis.document.activeElement, input);

    const realFetch = globalThis.fetch;
    let release;
    const hold = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (url, init = {}) => { if (init.method === 'POST') await hold; return realFetch(url, init); };
    await press(false);
    await settle();
    world.show('accounts');   // shown again: the list reads the settings while the write waits
    await settle();
    const pressed = heads()[1].querySelector('[data-entry-switch]');
    assert.equal(pressed, input, 'the read does not replace the pressed switch');
    assert.deepEqual([pressed.checked, pressed.disabled, pressed.getAttribute('aria-busy')], [false, true, 'true'],
        'drawn as pressed and held, not as stored');
    assert.equal(heads()[0], first);
    assert.equal(first.querySelector('[data-entry-switch]'), neighbour, 'the neighbour keeps its switch');
    release();
    globalThis.fetch = realFetch;
    await settle();
    const now = heads()[1].querySelector('[data-entry-switch]');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, false, 'the write landed');
    assert.equal(now, input, 'the successful receipt does not replace it either');
    assert.deepEqual([now.hasAttribute('checked'), now.disabled, now.hasAttribute('aria-busy')], [false, false, false]);
    assert.equal(globalThis.document.activeElement, now, 'the caret the press held is on its switch');
    list.unmount();
});

test('Turn on requires the revision shown in the Accounts list or editor', async (t) => {
    for (const inEditor of [false, true]) await t.test(inEditor ? 'editor' : 'list', async (t) => {
        const kind = 'openai-compatible', id = `${kind}@lab`;
        const row = { kind, name: 'lab', label: 'Lab', enabled: false, base_url: 'https://before.invalid/v1', api_key: 'synthetic-first' };
        const world = server(t, { values: { OUROBOROS_CONNECTIONS: [row] } });
        const page = await world.mount(inEditor ? keyPath(kind, 'lab') : 'accounts');
        const toggle = () => inEditor ? world.find('[data-key-toggle]')
            : world.find(`[data-entry-id="${id}"]`).querySelector('[data-entry-switch]');
        const press = async (on) => {
            const input = toggle();
            if (!inEditor) input.checked = on;
            await world.container.fire(inEditor ? 'click' : 'change', { target: input });
            await settle();
        };
        const label = world.find('[data-connection-label]');
        if (label) { label.value = 'Later draft'; await world.container.fire('input', { target: label }); }
        Object.assign(row, { base_url: 'https://new.invalid/v1', api_key: 'synthetic-rotated' });
        world.state.bindingVersion += 1;
        world.state.revision += 1;
        await press(true);
        assert.deepEqual([row.enabled, world.posts().length], [false, 0]);
        if (inEditor) {
            assert.equal(world.find('[data-connection-label]'), label);
            assert.equal(label.value, 'Later draft');
            assert.match(world.find('[data-editor-result]').textContent, /^The key was not switched/);
            await pressOn(world.container, '[data-editor-discard]');
        } else assert.equal(toggle().checked, false);
        await press(true);
        assert.deepEqual(world.posts()[0].if_unchanged, { OUROBOROS_CONNECTIONS: 'list-2', connection_edit: editRevision(id, 1002) });
        assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, true);
        page.unmount();
    });
});

// The list renders only the accepted settings snapshot. An older read cannot undo the switch state after a save.
test('a read out before a key was turned off, answering after the newer read, never turns its switch back on', async (t) => {
    const world = server(t);
    const list = await world.mount('accounts');
    const heads = () => world.find('[data-key-rows]').children;
    const switchOn = () => heads()[1].querySelector('[data-entry-switch]').hasAttribute('checked');
    const realFetch = globalThis.fetch;
    let release, held = 0;
    const hold = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (url, init = {}) => {
        if ((init.method || 'GET') !== 'GET' || String(url).split('?')[0] !== '/api/settings' || held++) return realFetch(url, init);
        const answer = await realFetch(url, init);  // the document as it stands now: the key on
        await hold;
        return answer;
    };
    world.show('accounts');  // shown again: its read is out
    await settle();
    globalThis.fetch = realFetch;
    assert.equal(held, 1, 'the page\'s read is out, held');
    const input = heads()[1].querySelector('[data-entry-switch]');
    input.checked = false;
    await world.container.fire('change', { target: input });
    await settle();
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, false, 'the write landed');
    assert.equal(switchOn(), false, 'the read after it shows the key off');
    release();
    await settle();
    assert.equal(switchOn(), false, 'the overtaken read paints nothing');
    list.unmount();
});

// #3469: a card with no rows was also what an unread or unreadable document looked like. Both groups of keys say how the
// one read of the settings stands, and a press of either Retry reads for both.
const isSettingsRead = (url, init = {}) => (init.method || 'GET') === 'GET' && String(url).split('?')[0] === '/api/settings';
/** Every read of the settings waits for `answer(how, at)`: '' is the document as it stood when asked, else how it fails;
 *  `at` is its place among those still out, the oldest first. */
function heldReads(world) {
    const real = globalThis.fetch, waiting = [];
    globalThis.fetch = async (url, init = {}) => {
        const asked = await real(url, init);
        if (!isSettingsRead(url, init)) return asked;
        const how = await new Promise((resolve) => waiting.push(resolve));
        if (how === 'dropped') throw new TypeError('Failed to fetch');
        if (how === 'refused') return response({ error: 'Busy' }, 503);
        // What the server sends for a file it cannot read: its own defaults, marked.
        if (how === 'unreadable') return response({ OUROBOROS_CONNECTIONS: [], _meta: { connections: [], custom_secret_keys: [], unreadable: true } });
        return asked;
    };
    return { count: () => world.state.calls.filter(({ url, method }) => isSettingsRead(url, { method })).length, waits: () => waiting.length,
        answer: async (how = '', at = 0) => { waiting.splice(at, 1)[0](how); await settle(); } };
}
const onView = (node) => !node || (!node.hidden && onView(node.parentElement));
const wordsOn = (node) => (node.hidden ? '' : `${node._text} ${node.children.map(wordsOn).join(' ')}`);
const retryOn = (card) => card.querySelectorAll('button').find((button) => button.textContent === 'Retry' && onView(button));
const keyCards = (world) => ['[data-key-rows]', '[data-other-rows]'].map((rows) => world.find(rows).parentElement);
const otherIds = (world) => world.find('[data-other-rows]').children.map((node) => node.children[0].dataset.settingRow);
const pressed = async (button) => { await button.fire('click', { target: button }); await settle(); };
const focused = () => globalThis.document.activeElement;
/** Replace pressed on the GitHub token, and half of the new one typed into its field. */
async function halfTyped(world) {
    const row = world.find('[data-setting-row="GITHUB_TOKEN"]'), field = row.querySelector('[data-setting-control]');
    await row.parentElement.fire('click', { target: row.querySelector('[data-secret-open]') });
    field.value = 'ghp_half';
    return field;
}
const AS_LAST_READ = /Could not be read again\. This shows the keys as last read\./;

for (const [how, at, next, values = {}] of [
    ['dropped', 1, '[data-secret-open]'],
    ['refused', 0, '[data-entry-open]'],
    ['unreadable', 0, '[data-open-path="accounts/key/new"]', { OPENROUTER_API_KEY: '', OUROBOROS_CONNECTIONS: [] }],
]) test(`a first read that is out or ${how} is said over both groups of keys, and one press of a Retry reads for both`, async (t) => {
    const world = server(t, { values }), reads = heldReads(world);
    const list = await world.mount('accounts');
    const cards = keyCards(world);
    const say = (words, retry) => cards.forEach((card, i) => {
        assert.match(wordsOn(card), words, `group ${i}`);
        assert.doesNotMatch(wordsOn(card), /No API key yet/, 'nothing read is not nothing saved');
        assert.equal(Boolean(retryOn(card)), retry, `Retry of group ${i}`);
    });
    say(/Reading…/, false);
    await reads.answer(how);
    say(/Could not be read/, true);

    const engine = starts(world), retry = retryOn(cards[at]);
    retry.focus();
    await pressed(retry);
    assert.equal(reads.count(), 2, 'one press is one read');
    say(/Reading…/, true);
    assert.equal(focused(), retry, 'the press keeps its focus while its read is out');
    await pressed(retryOn(cards[1 - at]));
    assert.equal(reads.count(), 2, 'a second press meanwhile sends nothing');
    await reads.answer(how);
    say(/Could not be read/, true);
    assert.ok(focused() === retry && onView(retry), 'refused again, the same press is under the finger');

    await pressed(retry);
    await reads.answer();
    assert.deepEqual([reads.count(), world.posts().length], [3, 0]);
    cards.forEach((card) => { assert.doesNotMatch(wordsOn(card), /Reading…|Could not be read/); assert.equal(retryOn(card), undefined); });
    assert.equal(world.find('[data-key-rows]').querySelectorAll('[data-entry-open]').length, values.OUROBOROS_CONNECTIONS ? 0 : 2);
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'TEAM_HOOK']);
    assert.equal(focused(), cards[at].querySelector(next), 'the focus goes on to the first control of the same group');
    assert.deepEqual(starts(world), engine, 'the subscriptions and their Check were not asked');
    list.unmount();
});

test('a read accepted from any page fills both groups and leaves the typing, the focus and More as they were', async (t) => {
    const world = server(t), reads = heldReads(world);
    const list = await world.mount('accounts');
    await reads.answer('dropped');
    const elsewhere = async () => { const read = readSettings(); await settle(); await reads.answer(); await read; await settle(); };
    retryOn(keyCards(world)[1]).focus();
    await elsewhere();
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'TEAM_HOOK'], 'Other keys take another page\'s read as API keys do');
    keyCards(world).forEach((card) => assert.equal(retryOn(card), undefined));
    assert.equal(focused(), world.find('[data-other-rows]').querySelector('[data-secret-open]'), 'a focus that stood on Retry goes on to the rows');

    const field = await halfTyped(world);
    world.state.values.MY_HOOK = 'added on another device';
    await elsewhere();
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'TEAM_HOOK', 'MY_HOOK']);
    assert.ok(world.container.contains(field) && focused() === field && onView(field), 'the field being typed in stands, open and focused');
    assert.equal(field.value, 'ghp_half');

    const fold = world.find('[data-settings-fold]'), door = () => fold.querySelector(`[data-open-path="${keyPath('anthropic')}"]`), held = door();
    fold.open = true;
    held.focus();
    world.state.values.OPENAI_API_KEY = 'sk-added-elsewhere';
    await elsewhere();
    assert.equal(fold.querySelector(`[data-open-path="${keyPath('openai')}"]`), null, 'the provider that has a key now left More');
    assert.ok(door() === held && focused() === held && fold.open, 'its neighbour keeps its node and the focus');
    list.unmount();
});

test('a failed re-read keeps both lists and what is typed there, says they are older, and a late answer never undoes a newer save', async (t) => {
    const world = server(t);
    const list = await world.mount('accounts');
    const reads = heldReads(world), cards = keyCards(world), before = reads.count();
    const rows = () => ['[data-key-rows]', '[data-other-rows]'].flatMap((selector) => world.find(selector).children);
    const drawn = rows(), field = await halfTyped(world);
    world.show('accounts');
    await settle();
    cards.forEach((card) => assert.doesNotMatch(wordsOn(card), /Reading…/, 'rows already read stand without a word'));
    await reads.answer('refused');
    cards.forEach((card) => { assert.match(wordsOn(card), AS_LAST_READ); assert.ok(retryOn(card)); });
    assert.deepEqual([rows().every((row, i) => row === drawn[i]), rows().length, field.value, focused() === field], [true, 5, 'ghp_half', true]);

    // Retry's read is out when a save made elsewhere lands: that older answer is dropped. No read was accepted since the
    // failed one, so both groups go on saying so, with their Retry, until one is. Retry asks for the settings alone.
    const skillReads = () => world.state.calls.filter(({ path }) => path === '/api/extensions').length, asked = skillReads();
    await pressed(retryOn(cards[1]));
    cards.forEach((card) => assert.match(wordsOn(card), /Reading…/));
    await commitSetting({ id: 'elsewhere', keys: ['GITHUB_REPO'], page: 'other', name: 'Elsewhere', control: { kind: 'text' }, writer: 'generic' },
        'studio/next', { confirmed: true });
    await reads.answer();
    assert.equal(world.find('[data-code-copy]').textContent, 'studio/next');
    cards.forEach((card) => { assert.match(wordsOn(card), AS_LAST_READ); assert.ok(retryOn(card)); });
    await pressed(retryOn(cards[1]));
    await reads.answer();
    cards.forEach((card) => { assert.doesNotMatch(wordsOn(card), /Reading…|Could not be read/); assert.equal(retryOn(card), undefined); });
    assert.deepEqual([reads.count() - before, skillReads(), field.value], [3, asked, 'ghp_half']);
    list.unmount();
});

test('a Retry left hanging ends only its own wait when it answers: the one pressed since still reads, busy and with the focus', async (t) => {
    const world = server(t), list = await world.mount('accounts');
    const reads = heldReads(world), cards = keyCards(world), before = reads.count();
    const say = (words, busy) => cards.forEach((card) => {
        assert.match(wordsOn(card), words);
        assert.deepEqual([retryOn(card).hasAttribute('aria-busy'), retryOn(card).disabled], [busy, false]);
    });
    const openedAgain = async (at) => { world.show('accounts'); await settle(); await reads.answer('refused', at); say(AS_LAST_READ, false); };
    await openedAgain(0);
    const retry = retryOn(cards[0]);
    retry.focus();
    await pressed(retry);
    await openedAgain(1);  // the read of that press is still out
    await pressed(retry);
    await reads.answer();  // the first press's, overtaken twice
    say(/Reading…/, true);
    await pressed(retryOn(cards[1]));
    assert.deepEqual([reads.count() - before, focused() === retry], [4, true], 'a press meanwhile sends nothing');
    await reads.answer();
    cards.forEach((card) => { assert.doesNotMatch(wordsOn(card), /Reading…|Could not be read/); assert.equal(retryOn(card), undefined); });
    list.unmount();
});

test('opened again in the same session, both groups stand at once as last read; a refused read says so over them', async (t) => {
    const world = server(t, { skills: [{ name: 'team', title: 'Team', grants: { requested_keys: ['TEAM_HOOK'] } }] });
    (await world.mount('accounts')).unmount();
    world.container.innerHTML = '';
    const reads = heldReads(world), rest = globalThis.fetch;
    globalThis.fetch = (url, init) => (String(url).startsWith('/api/extensions') ? new Promise(() => {}) : rest(url, init));
    const list = await world.mount('accounts');
    const count = () => [world.find('[data-key-rows]').querySelectorAll('[data-entry-open]').length, otherIds(world).length];
    assert.deepEqual(count(), [2, 3], 'the page\'s own read is still out');
    assert.match(wordsOn(keyCards(world)[1]), /Asked by Team/, 'and so is the one of the skills: who asked for a key is said as last read');
    await reads.answer('dropped');
    assert.deepEqual(count(), [2, 3]);
    keyCards(world).forEach((card) => { assert.match(wordsOn(card), AS_LAST_READ); assert.ok(retryOn(card)); });
    list.unmount();
});

test('a late answer of the skills moves the other rows around the key being typed in, never its own field', async (t) => {
    const skills = [], world = server(t, { values: { MY_HOOK: 'https://mine' }, skills });
    const list = await world.mount('accounts');
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'TEAM_HOOK', 'MY_HOOK']);
    const node = world.find('[data-setting-row="MY_HOOK"]'), row = node.parentElement, field = node.querySelector('[data-setting-control]');
    await row.fire('click', { target: node.querySelector('[data-secret-open]') });
    field.value = 'half';
    // A field taken out of the page, even to be put back at once, is left: the caret goes and what it holds is written.
    const remove = row.remove.bind(row);
    row.remove = () => { globalThis.document.activeElement = globalThis.document.body; void row.fire('change', { target: field }); remove(); };
    skills.push({ name: 'hooks', title: 'Hooks', grants: { requested_keys: ['MY_HOOK', 'SLACK_HOOK'] } });
    world.show('accounts');
    await settle();
    assert.deepEqual([world.posts(), focused() === field, field.value], [[], true, 'half']);
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'MY_HOOK', 'SLACK_HOOK', 'TEAM_HOOK']);
    list.unmount();
});

// The press that opens a key's field agrees to what stood then (#3469). Once a read says otherwise, leaving the field
// writes nothing: the row asks, and one press of its answer is one write.
const SAVED_SINCE = 'Replace', GONE_SINCE = 'Save';  // what the row's answer would do about the value that stands now
const LOCKED = [{ saved: false, error: 'The file is locked.' }, 400];
// Why a text was not sent: nobody could read what stands, or the read says something else than its press agreed to.
const UNREAD = /^Not saved\. Settings could not be read\. Save again\./;
const ONE_NOW = 'Not saved. A value is saved under this name now.', NONE_NOW = 'Not saved. Nothing is saved under this name now.';
const readElsewhere = async () => { await readSettings(); await settle(); };
/** A stored key's row as the owner works it; its events go up the page as a browser sends them. */
function keyRow(world, id) {
    const node = world.find(`[data-setting-row="${id}"]`), part = (hook) => node.querySelector(hook);
    const field = part('[data-setting-control]'), opener = part('[data-secret-open]');
    const send = async (type, target, event = {}) => {
        for (let at = target; at; at = at.parentElement) await at.fire(type, { target, ...event });
        await settle();
    };
    return { node, part, field, opener, leave: () => send('change', field), send: (type, hook, event) => send(type, part(hook), event),
        press: (hook) => { part(hook).focus(); return send('click', part(hook)); },
        type: (text) => { field.focus(); field.value = text; return send('input', field); },
        isOpen: () => !part('[data-secret-field]').hidden, says: () => part('[data-setting-result]').textContent,
        asks: () => (part('[data-secret-asks]').hidden || !part('[data-secret-question]').textContent ? '' : part('[data-secret-keep]').textContent) };
}

for (const [press, stored, now] of [['Add', '', 'ghp_elsewhere'], ['Replace', 'ghp_real', '']]) {
    test(`a token typed after ${press} waits for an answer once the saved one changed elsewhere, and is written once`, async (t) => {
        const world = server(t, { values: { GITHUB_TOKEN: stored } }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
        const real = globalThis.fetch;
        globalThis.fetch = (url, init = {}) => {  // a control held while its write is out loses the focus, as in a browser
            if (init.method === 'POST') globalThis.document.activeElement = globalThis.document.body;
            return real(url, init);
        };
        assert.equal(row.opener.textContent, press);
        await row.press('[data-secret-open]');
        await row.type('ghp_mine');
        for (const value of [now, stored, now]) {  // there, back, and there again
            world.state.values.GITHUB_TOKEN = value;
            await readElsewhere();
            assert.deepEqual([row.asks(), row.field.value, focused() === row.field, row.opener.hidden, list.unsaved()],
                [value ? SAVED_SINCE : GONE_SINCE, 'ghp_mine', true, true, true]);
            await row.leave();
        }
        assert.deepEqual(world.posts(), [], 'leaving the field agrees to nothing');

        world.state.refuse = LOCKED;
        await row.press('[data-secret-keep]');
        assert.deepEqual([row.says(), row.asks(), row.field.value, focused() === row.part('[data-secret-keep]')],
            ['Not saved. The file is locked.', now ? SAVED_SINCE : GONE_SINCE, 'ghp_mine', true]);
        await row.press('[data-secret-keep]');
        assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: 'ghp_mine' }, { GITHUB_TOKEN: 'ghp_mine' }], 'one write for each press');
        assert.deepEqual([row.says(), row.asks(), row.field.value, row.isOpen(), focused() === row.opener, list.unsaved()],
            ['Saved', '', '', false, true, false]);

        await row.press('[data-secret-open]');
        await row.type('ghp_next');
        await row.leave();
        assert.deepEqual([world.posts().length, world.state.values.GITHUB_TOKEN, row.isOpen()], [3, 'ghp_next', false], 'the next Replace saves on leaving, as ever');
        list.unmount();
    });
}

test('Discard drops what was typed, refused before or not: nothing more is written, and no later paint brings it back', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    const away = () => { globalThis.document.activeElement = globalThis.document.body; };
    await row.press('[data-secret-open]');
    await row.type('ghp_mine');
    world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
    await readElsewhere();
    world.state.refuse = LOCKED;
    await row.press('[data-secret-keep]');
    await row.press('[data-secret-discard]');
    assert.deepEqual([row.field.value, row.isOpen(), row.asks(), row.says(), focused() === row.opener, list.unsaved()], ['', false, '', '', true, false]);
    away();
    await row.leave();
    await readElsewhere();
    await row.press('[data-secret-open]');
    assert.deepEqual([row.field.value, world.posts()], ['', [{ GITHUB_TOKEN: 'ghp_mine' }]], 'the refused press alone was sent');

    // An ordinary refused draft that is erased by hand is as gone.
    world.state.refuse = LOCKED;
    await row.type('ghp_other');
    await row.leave();
    assert.deepEqual([row.says(), row.field.value], ['Not saved. The file is locked.', 'ghp_other']);
    await row.type('');
    await row.leave();
    away();
    await readElsewhere();
    assert.deepEqual([row.field.value, row.says(), world.posts().length], ['', '', 2]);
    list.unmount();
});

// While nothing is saved, the document holds the token as a blank and leaves out a key that a skill asks for.
for (const [id, given] of [['GITHUB_TOKEN', { values: { GITHUB_TOKEN: '' } }],
    ['SLACK_KEY', { skills: [{ name: 'slack', title: 'Slack', grants: { requested_keys: ['SLACK_KEY'] } }] }]]) test(`Escape in the field of ${id} drops what was typed there, asked about or refused; the next one is the page’s`, async (t) => {
    const world = server(t, given), list = await world.mount('accounts'), row = keyRow(world, id);
    let spent = 0;
    const escape = () => row.send('keydown', '[data-setting-control]', { key: 'Escape', preventDefault: () => { spent += 1; } });
    const stands = () => [spent, row.field.value, row.asks(), row.opener.hidden, focused() === row.field, list.unsaved()];
    await row.press('[data-secret-open]');
    await row.type('wrong');
    await escape();
    assert.deepEqual(stands(), [1, '', '', false, true, false], 'nothing is saved yet');
    await row.type('ghp_mine');
    world.state.values[id] = 'ghp_elsewhere';
    await readElsewhere();
    assert.equal(row.asks(), SAVED_SINCE);
    await escape();
    assert.deepEqual(stands(), [2, '', '', false, true, false]);
    world.state.refuse = LOCKED;
    await row.type('ghp_other');
    await row.press('[data-secret-keep]');
    assert.deepEqual([row.says(), world.posts().length], ['Not saved. The file is locked.', 1]);
    row.field.focus();
    await escape();
    assert.deepEqual([spent, row.field.value, row.asks(), row.says()], [3, '', '', '']);
    await escape();
    await row.leave();
    await readElsewhere();
    assert.deepEqual([spent, row.field.value, world.posts().length], [3, '', 1], 'nothing more is written, and no later paint brings it back');
});

for (const answer of ['Save', 'Discard']) test(`a key no skill asks for any more keeps its row while something is typed there, until ${answer}`, async (t) => {
    const asking = (...keys) => ({ name: 'slack', title: 'Slack', grants: { requested_keys: keys } });
    const skills = [asking('SLACK_A_KEY', 'SLACK_B_KEY', 'SLACK_C_KEY')], world = server(t, { skills }), list = await world.mount('accounts');
    const [empty, row, next] = ['SLACK_A_KEY', 'SLACK_B_KEY', 'SLACK_C_KEY'].map((id) => keyRow(world, id));
    await empty.press('[data-secret-open]');
    await row.press('[data-secret-open]');
    await row.type('half');
    skills[0] = asking('SLACK_C_KEY');
    world.show('accounts');
    await settle();
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'SLACK_B_KEY', 'SLACK_C_KEY', 'TEAM_HOOK'], 'the one left empty is gone, the other stands in its place');
    assert.deepEqual([row.asks(), row.field.value, focused() === row.field, row.part('[data-setting-meta]').textContent],
        [GONE_SINCE, 'half', true, '']);
    await row.leave();
    assert.deepEqual(world.posts(), []);

    const saves = answer === 'Save';
    await row.press(saves ? '[data-secret-keep]' : '[data-secret-discard]');
    assert.deepEqual(world.posts(), saves ? [{ SLACK_B_KEY: 'half' }] : []);
    assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'SLACK_C_KEY', 'TEAM_HOOK', ...(saves ? ['SLACK_B_KEY'] : [])]);
    assert.ok(saves ? focused() === row.opener && world.container.contains(row.opener) : next.node.contains(focused()), 'the focus stays in the row, or goes on to the next one');
    list.unmount();
});

// Any surface's read of the skills says who asks for a key; one that holds a value stays listed as the owner's own.
for (const [when, typed, waits] of [['before anything is typed', false, false], ['before its field is left', true, false], ['as it waits for a read', true, true]]) {
    test(`a text typed for a skill asks once no skill asks for its key, though that keeps its value: ${when}`, async (t) => {
        const skills = [{ name: 'team', title: 'Team', grants: { requested_keys: ['TEAM_HOOK'] } }], world = server(t, { skills });
        await readSettings();
        const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'TEAM_HOOK');
        if (!waits) await reads.answer();
        await row.press('[data-secret-open]');
        if (typed) await row.type('https://mine');
        if (waits) await row.leave();
        skills.length = 0;
        const asked = reads.count();
        await readSkills();
        if (!typed) await row.type('https://mine');
        if (waits) await reads.answer(); else await row.leave();
        if (typed) {
            assert.deepEqual([world.posts(), row.asks(), row.field.value, reads.count() - asked], [[], SAVED_SINCE, 'https://mine', 0]);
            assert.match(row.part('[data-secret-question]').textContent, /skill/);
            await row.press('[data-secret-keep]');
        }
        assert.deepEqual([world.posts(), row.isOpen()], [[{ TEAM_HOOK: 'https://mine' }], false]);
        list.unmount();
    });
}

test('a key of the owner\'s own, removed under a refused text, is not said to be asked for by a skill', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'TEAM_HOOK');
    world.state.refuse = LOCKED;
    await enter(row, 'https://mine');
    await row.press('[data-secret-remove]');
    assert.deepEqual([world.state.values.TEAM_HOOK, row.asks(), row.field.value], ['', GONE_SINCE, 'https://mine']);
    assert.doesNotMatch(row.part('[data-secret-question]').textContent, /skill/);
    list.unmount();
});

/** New key opened over the mounted list: its name and value typed, its Save pressed, the page left. Answers what it
 *  said last and the pair its fields held then. */
async function addOwnKey(world, key, value) {
    const box = new Stub('div'), path = 'accounts/key/custom', part = (hook) => box.querySelector(hook);
    const page = await settingsPageFor(path).mount(box, { path, row: '', ctx: world.ctx });
    [part('[data-custom-secret-key]').value, part('[data-custom-secret-value]').value] = [key, value];
    part('[data-editor-save]').focus();  // the caret is on this page, not in a field of the list under it
    await part('[data-editor-save]').fire('click');
    await settle();
    page.unmount();
    return [part('[data-editor-result]').textContent, part('[data-custom-secret-key]').value, part('[data-custom-secret-value]').value];
}

// New key finds a removed key's name free while the list under it still holds what was typed to replace that key. What
// it saves is not that text, so the row keeps the text and asks about the value that stands now: by the write itself,
// while no read names that value yet.
for (const answer of ['Replace', 'Discard']) test(`text typed for a removed key outlives New key saving another value under its name, until ${answer}`, async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'TEAM_HOOK'), real = globalThis.fetch, heard = [];
    let up = () => true;
    globalThis.fetch = async (url, init) => {
        const reply = await real(url, init);
        if (isSettingsRead(url, init) && !up()) throw new TypeError('Failed to fetch');
        return reply;
    };
    globalThis.window.addEventListener('ouro:settings-updated', ({ detail }) => heard.push(detail));
    await row.press('[data-secret-open]');
    await row.type('https://older');
    delete world.state.values.TEAM_HOOK;  // removed in another window
    await readElsewhere();
    assert.equal(row.asks(), GONE_SINCE);

    const from = world.state.calls.length;
    up = () => !world.posts().length;  // the link drops with New key's Save
    await addOwnKey(world, 'TEAM_HOOK', 'https://newer');
    assert.deepEqual(world.state.calls.slice(from).map(({ method, path }) => `${method} ${path}`),
        ['GET /api/settings', 'POST /api/settings', 'GET /api/settings'], 'its own read, its write, the list\'s read');
    const waits = async (when) => {
        assert.deepEqual([row.asks(), row.field.value, list.unsaved()], [SAVED_SINCE, 'https://older', true], when);
        await row.leave();
        assert.deepEqual(world.posts(), [{ TEAM_HOOK: 'https://newer' }], `${when}: Enter or leaving the field agrees to nothing`);
    };
    await waits('no read names the new value yet');
    up = () => true;
    await readElsewhere();
    await waits('a read names it');

    const over = answer === 'Replace';
    await row.press(over ? '[data-secret-keep]' : '[data-secret-discard]');
    assert.deepEqual([world.posts().slice(1), world.state.values.TEAM_HOOK], over ? [[{ TEAM_HOOK: 'https://older' }], 'https://older'] : [[], 'https://newer']);
    assert.deepEqual([row.asks(), row.field.value, row.isOpen(), row.opener.textContent, list.unsaved()], ['', '', false, 'Replace', false]);
    assert.doesNotMatch(JSON.stringify(heard), /older|newer/, 'no event carries a value');
    list.unmount();
});

test('New key saving a name keeps the refused text of its row, and puts away a field emptied by hand', async (t) => {
    const skills = [{ name: 'slack', title: 'Slack', grants: { requested_keys: ['SLACK_HOOK', 'SLACK_KEY'] } }];
    const world = server(t, { skills }), list = await world.mount('accounts');
    const [emptied, refused] = ['SLACK_HOOK', 'SLACK_KEY'].map((id) => keyRow(world, id));
    for (const row of [emptied, refused]) {
        await row.press('[data-secret-open]');
        await row.type('older');
    }
    await emptied.type('');
    world.state.refuse = LOCKED;
    await refused.leave();
    assert.deepEqual([refused.says(), refused.field.value], ['Not saved. The file is locked.', 'older']);

    const real = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {  // a read names the new value before its write is answered
        const reply = await real(url, init);
        if (init.method === 'POST') await readSettings();
        return reply;
    };
    for (const key of ['SLACK_HOOK', 'SLACK_KEY']) await addOwnKey(world, key, 'newer');
    assert.deepEqual([emptied.asks(), emptied.isOpen(), emptied.opener.textContent], ['', false, 'Replace']);
    assert.deepEqual([refused.asks(), refused.field.value, refused.isOpen(), list.unsaved()], [SAVED_SINCE, 'older', true, true]);
    await refused.press('[data-secret-discard]');
    assert.deepEqual([world.state.values.SLACK_KEY, refused.isOpen(), list.unsaved(), world.posts().length], ['newer', false, false, 3]);
    list.unmount();
});

// A Save offered over no value means to add one. After an answer that never came its row reads before it sends again, and
// a saved value reads masked, whoever saved it: over one that stands there now, or on a read a newer one overtook,
// nothing is written. The text stays, and Replace alone goes over that value.
for (const [how, asks, overtaken] of [['Save of a row that asks', true], ['Enter after Add', false], ['Save whose read a newer one overtook', true, true]]) {
    test(`after a lost answer, ${how} writes nothing over a value saved since, until Replace`, async (t) => {
        const world = server(t, { values: { GITHUB_TOKEN: '' } }), list = await world.mount('accounts'), real = globalThis.fetch;
        const id = asks ? 'TEAM_HOOK' : 'GITHUB_TOKEN', row = keyRow(world, id);
        await row.press('[data-secret-open]');
        await row.type('older');
        if (asks) {
            delete world.state.values[id];  // removed in another window
            await readElsewhere();
        }
        globalThis.fetch = async (url, init) => {  // the link drops with the first write: that arrives, no answer comes back
            const reply = await real(url, init);
            if (world.posts().length) throw new TypeError('Failed to fetch');
            return reply;
        };
        await (asks ? addOwnKey(world, id, 'newer') : row.leave());
        assert.deepEqual([row.says(), row.asks()], ['Not confirmed yet', asks ? GONE_SINCE : '']);
        globalThis.fetch = real;
        world.state.values[id] = 'newer';
        const typed = asks ? 'older' : 'corrected', reads = heldReads(world);
        if (!asks) await row.type(typed);

        const save = async (meanwhile = () => {}) => {
            const press = asks ? row.press('[data-secret-keep]') : row.leave();
            await settle();
            await meanwhile();
            await reads.answer();
            await press;
            assert.deepEqual([world.posts().slice(1), row.field.value], [[], typed]);
        };
        if (overtaken) {
            await save(async () => { readSettings().catch(() => {}); await settle(); });
            assert.deepEqual([row.says(), row.asks()], ['Not confirmed yet', GONE_SINCE], 'an overtaken read is no leave to write');
            await reads.answer('dropped');
        }
        await save();
        assert.deepEqual([row.says(), row.asks()], ['Not saved. A value is saved under this name now.', SAVED_SINCE]);
        await row.press('[data-secret-keep]');
        await reads.answer();
        assert.deepEqual([world.posts().slice(1), world.state.values[id], row.asks(), row.isOpen()], [[{ [id]: typed }], typed, '', false]);
        list.unmount();
    });
}

for (const [says, late, first, second] of [
    ['keeps its pair when the first write lands late', true, 'first', 'second'],
    ['keeps its pair when the first write lands late and its mask reads like the new text', true, ' abcdefg-real', 'abcdefg...'],
    ['writes once while its name is free', false, 'first', 'second'],
]) test(`New key saved again after a lost answer ${says}`, async (t) => {
    const world = server(t), page = await world.mount('accounts/key/custom'), real = globalThis.fetch;
    const [name, value, save, result] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]', '[data-editor-result]'].map(world.find);
    [name.value, value.value] = ['MY_KEY', first];
    globalThis.fetch = async (url, init = {}) => (init.method === 'POST'  // the writer outlives the wait
        ? response({ saved: null, error: 'The save did not answer in time.' }, 503) : real(url, init));
    await save.fire('click');
    assert.equal(result.textContent, 'Not confirmed yet');
    globalThis.fetch = real;
    value.value = second;
    const reads = heldReads(world), again = save.fire('click');
    await settle();
    if (late) world.state.values.MY_KEY = first;  // Save's own read still found the name free
    await reads.answer();
    await reads.answer();
    await again;
    assert.deepEqual([world.posts(), world.state.values.MY_KEY, world.opened], late ? [[], first, []] : [[{ MY_KEY: second }], second, ['accounts']]);
    if (late) assert.deepEqual([result.textContent, name.value, value.value], ['Not saved. A value is saved under this name now.', 'MY_KEY', second]);
    page.unmount();
});

// What stands in for New key's own read, once that is overtaken, went out after it (#3469).
test('a name shown free by a read that was out before New key pressed Save is no free name once its own read is overtaken', async (t) => {
    const world = server(t), list = await world.mount('accounts'), reads = heldReads(world);
    world.show('accounts');
    await settle();  // the list's read is out: no such key yet
    world.state.values.MY_KEY = 'saved elsewhere';
    const adding = addOwnKey(world, 'MY_KEY', 'mine');
    await settle();
    await reads.answer();  // the list's
    await saveAnotherPage();
    while (reads.waits()) await reads.answer();
    const [said, ...pair] = await adding;
    assert.deepEqual([world.posts().filter((body) => 'MY_KEY' in body), world.state.values.MY_KEY, pair], [[], 'saved elsewhere', ['MY_KEY', 'mine']]);
    assert.match(said, /Duplicate key MY_KEY/);
    list.unmount();
});

// Replace, in its turn, means to go over a value: the read before its retry may name none any more, and one that a newer
// read overtook names nothing.
for (const overtaken of [false, true]) test(`after a lost answer, Enter after Replace adds nothing under a name freed since, until Save${overtaken ? ', nor on an overtaken read' : ''}`, async (t) => {
    const world = server(t, { values: { MY_KEY: 'first' } }), list = await world.mount('accounts'), row = keyRow(world, 'MY_KEY'), real = globalThis.fetch;
    await row.press('[data-secret-open]');
    await row.type('older');
    globalThis.fetch = async (url, init) => { await real(url, init); throw new TypeError('Failed to fetch'); };
    await row.leave();
    assert.deepEqual([row.says(), row.asks()], ['Not confirmed yet', '']);
    globalThis.fetch = real;
    delete world.state.values.MY_KEY;  // removed in another window
    await row.type('corrected');
    if (overtaken) {
        const reads = heldReads(world);
        await row.leave();
        readSettings().catch(() => {});  // any page's read: started later, it makes the one this save waits for the older
        await settle();
        await reads.answer();
        assert.deepEqual([world.posts().slice(1), row.says(), row.field.value], [[], 'Not confirmed yet', 'corrected']);
        await reads.answer('dropped');
        globalThis.fetch = real;
    }
    await row.leave();
    assert.deepEqual([world.posts().slice(1), row.says(), row.asks(), row.field.value],
        [[], 'Not saved. Nothing is saved under this name now.', GONE_SINCE, 'corrected']);
    await row.press('[data-secret-keep]');
    assert.deepEqual([world.posts().slice(1), world.state.values.MY_KEY, row.asks(), row.isOpen()], [[{ MY_KEY: 'corrected' }], 'corrected', '', false]);
    list.unmount();
});

const ASKS_SLACK = [{ name: 'slack', title: 'Slack', grants: { requested_keys: ['SLACK_KEY'] } }];
/** What a stored key's row says of itself at rest, and whether its field is put away with nothing in it. */
const atRest = (row) => [row.part('[data-secret-state]').textContent, row.opener.textContent, row.isOpen(), row.field.value];

// New key reads for itself, and that read finds a name free while the row's own Add of it is still on its way.
test('New key waiting behind an Add under the same name writes nothing over what that saved, and keeps its pair', async (t) => {
    const world = server(t, { skills: ASKS_SLACK }), list = await world.mount('accounts'), row = keyRow(world, 'SLACK_KEY'), real = globalThis.fetch, heard = [];
    globalThis.window.addEventListener('ouro:settings-updated', ({ detail }) => heard.push(detail));
    let arrive;
    globalThis.fetch = async (url, init = {}) => {
        if (init.method === 'POST' && !arrive) await new Promise((resolve) => { arrive = resolve; });
        return real(url, init);
    };
    await row.press('[data-secret-open]');
    await row.type('first');
    await row.leave();
    const added = addOwnKey(world, 'SLACK_KEY', 'second');
    await settle();
    arrive();
    assert.deepEqual(await added, ['Not saved. A value is saved under this name now.', 'SLACK_KEY', 'second']);
    assert.deepEqual([world.posts(), atRest(row), list.unsaved()], [[{ SLACK_KEY: 'first' }], ['Saved', 'Replace', false, ''], false]);
    assert.doesNotMatch(JSON.stringify([heard, settingsSnapshot()]), /first|second/, 'no event and no snapshot carries a value');
    list.unmount();
});

// A write this window saw confirmed is what its row shows until a later read, also when none can be made. It says nothing
// of what another device saved since, so what is typed next waits for a read and, while there is none, for the owner.
for (const [how, stands] of [['New key', true], ['Remove', false]]) test(`the row says what ${how} left under its name while the settings cannot be read again, and nothing goes over that until they are`, async (t) => {
    const world = server(t, { values: stands ? {} : { SLACK_KEY: 'xoxb' }, skills: ASKS_SLACK }), list = await world.mount('accounts');
    const row = keyRow(world, 'SLACK_KEY'), real = globalThis.fetch;
    globalThis.fetch = async (url, init) => {  // the link drops once the write is answered
        const reply = await real(url, init);
        if (isSettingsRead(url, init) && world.posts().length) throw new TypeError('Failed to fetch');
        return reply;
    };
    if (stands) await addOwnKey(world, 'SLACK_KEY', 'xoxb');
    else for (const hook of ['[data-secret-open]', '[data-secret-remove]']) await row.press(hook);
    assert.deepEqual(atRest(row), stands ? ['Saved', 'Replace', false, ''] : ['', 'Add', false, '']);
    await row.press('[data-secret-open]');
    await row.type('next');
    await row.leave();
    assert.match(row.says(), UNREAD);
    assert.deepEqual([world.posts().slice(1), row.asks(), row.field.value, list.unsaved()], [[], stands ? SAVED_SINCE : GONE_SINCE, 'next', true]);

    globalThis.fetch = real;
    if (stands) delete world.state.values.SLACK_KEY; else world.state.values.SLACK_KEY = 'elsewhere';  // on another device
    await row.press('[data-secret-keep]');
    assert.deepEqual([world.posts().slice(1), row.says(), row.asks(), row.field.value], [[], ...(stands ? [NONE_NOW, GONE_SINCE] : [ONE_NOW, SAVED_SINCE]), 'next']);
    await row.press('[data-secret-keep]');
    assert.deepEqual([world.posts().slice(1), atRest(row)], [[{ SLACK_KEY: 'next' }], ['Saved', 'Replace', false, '']]);
    delete world.state.values.SLACK_KEY;  // removed in another window
    await readElsewhere();
    assert.deepEqual(atRest(row), ['', 'Add', false, ''], 'a later read has the word again');
    list.unmount();
});

/** This window's next write is answered on the call this returns; the answer is the same whether the write reached the
 *  server at once or, `late`, only then. */
function heldWrite(late) {
    const real = globalThis.fetch;
    let go;
    const held = new Promise((resolve) => { go = resolve; });
    globalThis.fetch = async (url, init = {}) => {
        if (init.method !== 'POST') return real(url, init);
        globalThis.fetch = real;
        if (late) await held;
        const reply = await real(url, init);
        await held;
        return reply;
    };
    return async () => { go(); await settle(); };
}

// A read accepted while a write is out saw the key before that write or after it, and the answers are the same either
// way (#3469). Where the two disagree nothing goes out on the word of either: a read sent after both decides.
for (const late of [false, true]) test(`a Replace crossed by a read that shows no key leaves the next one to ask and read first: the ${late ? 'write' : 'removal elsewhere'} came last`, async (t) => {
    const world = server(t, { values: { SLACK_KEY: 'first' }, skills: ASKS_SLACK }), list = await world.mount('accounts'), row = keyRow(world, 'SLACK_KEY');
    const replace = async (text) => { await row.press('[data-secret-open]'); await row.type(text); await row.leave(); };
    const answered = heldWrite(late);
    await replace('second');
    delete world.state.values.SLACK_KEY;  // removed in another window
    await readElsewhere();
    const reads = heldReads(world);
    await answered();  // the list's read goes out with it
    const asked = reads.count();
    await replace('third');
    assert.deepEqual([world.posts(), row.says(), row.asks(), row.field.value, list.unsaved(), reads.count()],
        [[{ SLACK_KEY: 'second' }], '', SAVED_SINCE, 'third', true, asked], 'leaving the field agrees to nothing');

    const keep = async (...answers) => {
        const from = reads.count(), press = row.press('[data-secret-keep]');
        await settle();
        const out = reads.count() - from;
        for (const how of answers) await reads.answer(how);
        await press;
        return out;
    };
    assert.equal(await keep('dropped', 'dropped'), 0, 'the read that is out already is the one it waits for, and one more is made after it');
    assert.match(row.says(), /^Not saved\. Settings could not be read\. Save again\./);
    assert.deepEqual([world.posts().length, row.asks(), row.field.value, list.unsaved()], [1, SAVED_SINCE, 'third', true]);
    assert.equal(await keep(''), 1);
    if (!late) {
        assert.deepEqual([world.posts().length, row.says(), row.asks(), row.field.value],
            [1, 'Not saved. Nothing is saved under this name now.', GONE_SINCE, 'third'], 'Replace adds no key that is gone');
        await row.press('[data-secret-keep]');
    }
    await reads.answer();  // the list's own, after the save
    assert.deepEqual([world.posts().slice(1), world.state.values.SLACK_KEY, row.asks(), atRest(row)],
        [[{ SLACK_KEY: 'third' }], 'third', '', ['Saved', 'Replace', false, '']]);
    list.unmount();
});

for (const [late, how, ends] of [[false, '', 'finds the name taken'], [true, '', 'saves once a newer read shows it free'], [false, 'dropped', 'keeps its pair when nobody can tell']]) {
    test(`New key waiting behind a Remove crossed by a read that shows a value reads first and ${ends}`, async (t) => {
        const world = server(t, { values: { SLACK_KEY: 'first' }, skills: ASKS_SLACK }), list = await world.mount('accounts'), row = keyRow(world, 'SLACK_KEY');
        const answered = heldWrite(late);
        await row.press('[data-secret-open]');
        const removing = row.press('[data-secret-remove]');
        await settle();
        delete world.state.values.SLACK_KEY;  // where the Remove is late, another window removed it first
        const adding = addOwnKey(world, 'SLACK_KEY', 'third');  // its own read finds the name free
        await settle();
        world.state.values.SLACK_KEY = 'elsewhere';  // saved in another window
        await readElsewhere();
        const reads = heldReads(world);
        await answered();
        assert.deepEqual(world.posts(), [{ SLACK_KEY: '' }], 'nothing goes over the value this window was shown');
        await reads.answer(how);
        await reads.answer(how);  // the list's own, after the Remove
        if (late) await reads.answer();  // and after the save
        const [said, ...pair] = await adding;
        await removing;
        assert.deepEqual(pair, late ? ['', ''] : ['SLACK_KEY', 'third']);
        assert.deepEqual([world.posts().slice(1), world.state.values.SLACK_KEY], late ? [[{ SLACK_KEY: 'third' }], 'third'] : [[], 'elsewhere']);
        assert.match(said, late ? /^Added SLACK_KEY\.$/ : how ? /^Not saved\. Settings could not be read\. Save again\./ : /^Not saved\. A value is saved under this name now\.$/);
        if (!how) assert.deepEqual(atRest(row), ['Saved', 'Replace', false, '']);
        list.unmount();
    });
}

// The ordinary way asks nothing and reads nothing of its own: the list's one read after each save is all there is, and a
// text left while it is out goes with its answer.
for (const [how, crossed, late] of [['crossed by no read', false, false], ['crossed by a read that shows its key', true, false],
    ['crossed by a read from before it, once the list has read again,', true, true]]) {
    test(`after a save ${how} the next one goes out on leaving its field`, async (t) => {
        const world = server(t, { skills: ASKS_SLACK }), list = await world.mount('accounts'), row = keyRow(world, 'SLACK_KEY');
        const answered = heldWrite(late);
        await row.press('[data-secret-open]');
        await row.type('first');
        await row.leave();
        if (crossed) await readElsewhere();
        const reads = heldReads(world);
        await answered();
        const asked = reads.count();
        await row.press('[data-secret-open]');
        if (late) await reads.answer();
        await row.type('second');
        await row.leave();
        if (!late) {
            assert.deepEqual([world.posts().length, reads.count() - asked, row.asks()], [1, 0, '']);
            await reads.answer();
        }
        assert.deepEqual([world.posts(), row.asks(), reads.count() - asked], [[{ SLACK_KEY: 'first' }, { SLACK_KEY: 'second' }], '', 1]);
        await reads.answer();
        assert.deepEqual(atRest(row), ['Saved', 'Replace', false, '']);
        list.unmount();
    });
}

/** Enters `text` over what stands at the press of the row's Add or Replace, and leaves the field. */
const enter = async (row, text) => { await row.press('[data-secret-open]'); await row.type(text); await row.leave(); };
const away = () => { globalThis.document.activeElement = globalThis.document.body; };

// The list draws at once what this window read before, while its own read is out (#3469). What is typed meanwhile waits
// for that read and goes by it.
for (const [press, stored, now, asks] of [['Add', '', 'ghp_elsewhere', SAVED_SINCE], ['Replace', 'ghp_real', '', GONE_SINCE]]) {
    test(`a token typed after ${press} on an earlier read waits for the read on its way, and is not written where that says otherwise`, async (t) => {
        const world = server(t, { values: { GITHUB_TOKEN: stored } });
        await readSettings();
        world.state.values.GITHUB_TOKEN = now;  // on another device
        const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), asked = reads.count();
        assert.equal(row.opener.textContent, press);
        await enter(row, 'ghp_mine');
        assert.deepEqual([world.posts(), reads.count() - asked, row.field.value], [[], 0, 'ghp_mine'], 'it waits for the read already out');
        await reads.answer();
        assert.deepEqual([world.posts(), world.state.values.GITHUB_TOKEN, row.asks(), row.field.value, row.isOpen(), list.unsaved()],
            [[], now, asks, 'ghp_mine', true, true]);
        await row.press('[data-secret-keep]');
        assert.deepEqual([world.posts(), reads.count() - asked], [[{ GITHUB_TOKEN: 'ghp_mine' }], 1], 'the answer goes out at once; the list reads after it');
        list.unmount();
    });
}

// The reason stands in the row for as long as the text does: a page in another language says it again in its own words.
for (const [why, typed, ...answers] of [['Это маска', '***'], ['Значение другое', 'ghp_mine', ''], ['Не прочитано', 'ghp_mine', 'dropped', 'dropped']]) {
    test(`why a token was not saved follows the page to another language and back: ${why}`, async (t) => {
        const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), reads = heldReads(world);
        const line = row.part('[data-setting-result]'), words = { 'Not saved. {message}': { text: 'Не сохранено. {message}' } };
        speak({ ...RUSSIAN, entries: words });
        t.after(() => speak(ENGLISH));
        world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
        world.show('accounts');
        await settle();
        await enter(row, typed);
        for (const how of answers) await reads.answer(how);
        const [, reason] = line._text.match(/^Не сохранено\. (.+)$/), said = (memory) => overlaid(() => `<p>${line._text}</p>`, memory).page.textContent;
        assert.equal(said({ ...RUSSIAN, entries: { ...words, [reason]: { text: why } } }), `Не сохранено. ${why}`);
        assert.equal(said(ENGLISH), `Not saved. ${reason}`);
        list.unmount();
    });
}

test('a token typed while a read is out is written once that read says nothing changed, with no read of its own', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } });
    await readSettings();
    const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), asked = reads.count();
    await enter(row, 'ghp_mine');
    assert.deepEqual(world.posts(), []);
    await reads.answer();
    assert.deepEqual([world.posts(), reads.count() - asked], [[{ GITHUB_TOKEN: 'ghp_mine' }], 1], 'the list\'s read after the save is the only other one');
    await reads.answer();
    assert.deepEqual(atRest(row), ['Saved', 'Replace', false, '']);
    await enter(row, 'ghp_next');
    assert.deepEqual([world.posts().length, reads.count() - asked], [2, 2], 'on a page that is read the next one goes out at once');
    list.unmount();
});

for (const again of ['', 'dropped']) test(`when the read a typed token waits for fails, one more is made: ${again ? 'with none the text stays and asks' : 'it decides'}`, async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } });
    await readSettings();
    const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), asked = reads.count();
    await enter(row, 'ghp_mine');
    await reads.answer('dropped');
    assert.deepEqual([world.posts(), reads.count() - asked], [[], 1]);
    await reads.answer(again);
    if (again) {
        assert.match(row.says(), /^Not saved\. Settings could not be read\. Save again\./);
        assert.deepEqual([world.posts(), row.field.value, row.isOpen(), list.unsaved()], [[], 'ghp_mine', true, true]);
        // The text gives no change event of its own any more, so its answers stand beside it.
        assert.equal(row.asks(), GONE_SINCE);
        await row.leave();
        await row.press('[data-secret-keep]');
        await reads.answer();
    }
    assert.deepEqual([world.posts(), world.state.values.GITHUB_TOKEN], [[{ GITHUB_TOKEN: 'ghp_mine' }], 'ghp_mine']);
    await reads.answer();
    assert.deepEqual([atRest(row), row.asks()], [['Saved', 'Replace', false, ''], '']);
    list.unmount();
});

// What this window's own Remove left is no news of another device. Its confirming read failed, a value was saved elsewhere
// since, and the list opened again could not read it either: until a read is accepted, Add means nothing (#3469).
for (const [ends, ...answers] of [['asks once a read shows it', ''], ['asks once the second read shows it', 'dropped', ''], ['stays with its row while none can be made', 'dropped', 'dropped']]) {
    test(`a token typed after Add over a value saved elsewhere since its Remove here ${ends}`, async (t) => {
        const world = server(t);
        let list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
        const reads = heldReads(world);
        for (const hook of ['[data-secret-open]', '[data-secret-remove]']) await row.press(hook);
        await reads.answer('dropped');
        assert.deepEqual([world.posts(), atRest(row)], [[{ GITHUB_TOKEN: '' }], ['', 'Add', false, '']]);
        list.unmount();
        world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
        list = await world.mount('accounts');
        await reads.answer('dropped');
        row = keyRow(world, 'GITHUB_TOKEN');
        assert.deepEqual(atRest(row), ['', 'Add', false, '']);

        const asked = reads.count(), sent = () => world.posts().slice(1);
        await enter(row, 'ghp_mine');
        for (const [at, how] of answers.entries()) {
            assert.deepEqual([sent(), reads.count() - asked, row.says()], [[], at + 1, ''], 'it waits, one read at a time');
            await reads.answer(how);
        }
        const unread = answers.at(-1) === 'dropped';
        assert.match(row.says(), unread ? UNREAD : new RegExp(`^${ONE_NOW}$`));
        assert.deepEqual([sent(), reads.count() - asked, row.asks(), row.field.value, list.unsaved()],
            [[], answers.length, unread ? GONE_SINCE : SAVED_SINCE, 'ghp_mine', true]);
        if (unread) {
            const saved = row.press('[data-secret-keep]');
            await settle();
            await reads.answer();
            await saved;
            assert.deepEqual([sent(), row.says(), row.asks(), row.field.value], [[], ONE_NOW, SAVED_SINCE, 'ghp_mine'], 'Save adds nothing over it either');
        }
        await row.press('[data-secret-keep]');
        assert.deepEqual([sent(), world.state.values.GITHUB_TOKEN], [[{ GITHUB_TOKEN: 'ghp_mine' }], 'ghp_mine']);
        list.unmount();
    });
}

/** A save of another page, after which nothing is read: a read that was out as it landed is overtaken. */
const saveAnotherPage = (value = 42) => commitSetting(rowById('TOTAL_BUDGET'), value, { confirmed: true });
const tokensSent = (world) => world.posts().filter((body) => 'GITHUB_TOKEN' in body);

// The list's read that such a save overtook is no word on the keys, whether its answer is here already or not.
for (const came of [true, false]) for (const now of ['ghp_elsewhere', '']) {
    test(`a token typed after Add once another save overtook the list's read, ${came ? 'answered' : 'still out'}, takes one read more and ${now ? 'asks about the value it shows' : 'is written by it'}`, async (t) => {
        const world = server(t, { values: { GITHUB_TOKEN: '' } });
        await readSettings();
        world.state.values.GITHUB_TOKEN = now;  // on another device
        const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), asked = reads.count();
        await saveAnotherPage();
        if (came) await reads.answer();
        await enter(row, 'ghp_mine');
        assert.deepEqual([tokensSent(world), reads.count() - asked, row.field.value], [[], 1, 'ghp_mine']);
        if (!came) {
            await reads.answer();
            assert.deepEqual([tokensSent(world), row.says()], [[], ''], 'the overtaken answer decides nothing');
        }
        await reads.answer();
        if (now) {
            assert.deepEqual([tokensSent(world), row.says(), row.asks(), row.field.value], [[], ONE_NOW, SAVED_SINCE, 'ghp_mine']);
            await row.press('[data-secret-keep]');
        }
        assert.deepEqual([tokensSent(world), world.state.values.GITHUB_TOKEN, row.asks()], [[{ GITHUB_TOKEN: 'ghp_mine' }], 'ghp_mine', '']);
        list.unmount();
    });
}

test('on a page that is read, a save of another page makes no typed token wait for a read', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    const reads = heldReads(world), asked = reads.count();
    await saveAnotherPage();
    await enter(row, 'ghp_mine');
    assert.deepEqual([tokensSent(world), reads.count() - asked], [[{ GITHUB_TOKEN: 'ghp_mine' }], 1], 'the list\'s read after the save is the only one');
    list.unmount();
});

test('a page\'s own read, accepted after the list\'s one failed, tells what stands too: the token waits for no other', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } });
    await readSettings();
    const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    await reads.answer('dropped');
    const own = readSettings({ signal: new AbortController().signal });
    await settle();
    await reads.answer();
    await own;
    const asked = reads.count();
    await enter(row, 'ghp_mine');
    assert.deepEqual([tokensSent(world), reads.count() - asked], [[{ GITHUB_TOKEN: 'ghp_mine' }], 1], 'the list\'s read after the save is the only one');
    await reads.answer();
    list.unmount();
});

test('a typed token does not wait for ever for reads that other saves keep overtaking: it is given back unsent', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } });
    await readSettings();
    const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    await enter(row, 'ghp_mine');
    let overtaken = 0;
    while (!row.says() && overtaken < 20) {
        await saveAnotherPage(overtaken += 1);
        await reads.answer();
    }
    assert.match(row.says(), UNREAD);
    assert.ok(overtaken > 2, 'one other save, whose page reads after it, is no reason to give up');
    assert.deepEqual([tokensSent(world), row.asks(), row.field.value, list.unsaved()], [[], GONE_SINCE, 'ghp_mine', true]);
    const saved = row.press('[data-secret-keep]');
    await settle();
    await reads.answer();
    await saved;
    assert.deepEqual(tokensSent(world), [{ GITHUB_TOKEN: 'ghp_mine' }]);
    list.unmount();
});

// An answer means what its button said when the press began: a held key is let go after a read changed that.
for (const [how, begin] of [['Space', ['keydown', { key: ' ' }]], ['a finger', ['pointerdown', {}]]]) {
    test(`Save held with ${how} while a value turns up replaces nothing; a press of Replace does`, async (t) => {
        const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), keep = '[data-secret-keep]';
        await row.press('[data-secret-open]');
        await row.type('ghp_mine');
        world.state.values.GITHUB_TOKEN = '';
        await readElsewhere();
        assert.equal(row.asks(), GONE_SINCE);
        row.part(keep).focus();
        await row.send(begin[0], keep, begin[1]);
        world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
        await readElsewhere();
        await row.send('click', keep);
        assert.deepEqual([world.posts(), row.asks(), row.field.value, focused() === row.part(keep)], [[], SAVED_SINCE, 'ghp_mine', true]);
        const asked = world.state.calls.length;
        await row.send(begin[0], keep, begin[1]);
        await row.send('click', keep);
        assert.deepEqual(world.state.calls.slice(asked).map(({ method }) => method), ['POST', 'GET'], 'a fresh press writes at once');
        assert.equal(world.state.values.GITHUB_TOKEN, 'ghp_mine');
        list.unmount();
    });
}

test('Enter kept down on Save answers once: its repeats go over nothing that was saved meanwhile', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), keep = '[data-secret-keep]';
    await row.press('[data-secret-open]');
    await row.type('ghp_mine');
    world.state.values.GITHUB_TOKEN = '';
    await readElsewhere();
    world.state.refuse = LOCKED;
    for (const repeat of [false, true, true]) {
        await row.send('keydown', keep, { key: 'Enter', repeat });
        await row.send('click', keep);
        world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
        await readElsewhere();
    }
    assert.deepEqual([world.posts(), world.state.values.GITHUB_TOKEN, row.asks(), row.field.value], [[{ GITHUB_TOKEN: 'ghp_mine' }], 'ghp_elsewhere', SAVED_SINCE, 'ghp_mine']);
    list.unmount();
});

test('Add held while a value turns up opens a field that asks before it goes over that value', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    row.opener.focus();
    await row.send('keydown', '[data-secret-open]', { key: ' ' });
    world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
    await readElsewhere();
    await row.send('click', '[data-secret-open]');
    await row.type('ghp_mine');
    await row.leave();
    assert.deepEqual([world.posts(), row.asks(), row.field.value], [[], SAVED_SINCE, 'ghp_mine']);
    list.unmount();
});

// Remove clears the value its press saw: another one that came meanwhile stays, and with none left nothing is sent.
const REMOVE = '[data-secret-remove]';
for (const [out, now] of [['question', 'ghp_elsewhere'], ['question', ''], ['press', 'ghp_elsewhere'], ['read', 'ghp_elsewhere'], ['read', ''], ['read', 'ghp_real']]) {
    const same = now === 'ghp_real';
    test(`Remove goes over the value its press saw alone: the ${out} is out as ${same ? 'nothing changes' : now ? 'another is saved' : 'that one is removed'} elsewhere`, async (t) => {
        const world = server(t), elsewhere = () => { world.state.values.GITHUB_TOKEN = now; };
        await readSettings();
        if (out === 'read') elsewhere();
        const reads = out === 'read' && heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
        await row.press('[data-secret-open]');
        let answer;
        if (out === 'question') world.state.answer = new Promise((resolve) => { answer = resolve; });
        if (out === 'press') { await row.send('pointerdown', REMOVE); elsewhere(); await readElsewhere(); }
        const removing = row.send('click', REMOVE);
        await settle();
        if (out === 'question') { elsewhere(); await readElsewhere(); answer(true); }
        if (reads) { assert.deepEqual(world.posts(), [], 'it waits for the read already out'); await reads.answer(); }
        await removing;
        assert.deepEqual([world.posts(), world.state.values.GITHUB_TOKEN], same ? [[{ GITHUB_TOKEN: '' }], ''] : [[], now]);
        if (now && !same) {
            assert.match(row.says(), /^Not saved\./);
            await row.send('click', REMOVE);
            assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: '' }], 'a new press removes that one, once');
        }
        assert.deepEqual([row.says(), atRest(row)], ['Saved', ['', 'Add', false, '']]);
        list.unmount();
    });
}

test('Remove sends nothing while nobody can tell what stands, and no word of it asks to save', async (t) => {
    const world = server(t);
    await readSettings();
    const reads = heldReads(world), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    await row.press('[data-secret-open]');
    const removing = row.send('click', REMOVE);
    await settle();
    for (const how of ['dropped', 'dropped']) await reads.answer(how);
    await removing;
    assert.match(row.says(), /^Not saved\. Settings could not be read\./);
    assert.doesNotMatch(row.says(), /Save again/);
    assert.deepEqual([world.posts(), world.state.values.GITHUB_TOKEN], [[], 'ghp_real']);
    list.unmount();
});

test('a token saved here can be removed at once: the mask a read shows for it is no news', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), reads = heldReads(world);
    await enter(row, 'one of my own');
    await row.press('[data-secret-open]');
    const removing = row.send('click', REMOVE);
    await settle();
    await reads.answer();  // the list's own, after the save
    await removing;
    assert.deepEqual([world.posts(), atRest(row)], [[{ GITHUB_TOKEN: 'one of my own' }, { GITHUB_TOKEN: '' }], ['', 'Add', false, '']]);
    list.unmount();
});

// This window's own save is known by the mask it will read as: another mask is another value, though no read named its own.
for (const before of [true, false]) test(`a token typed after a save whose read was lost asks about one saved elsewhere since, ${before ? 'read before it is left' : 'read as it waits'}`, async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), reads = heldReads(world);
    await enter(row, 'first of mine');
    await reads.answer('dropped');
    world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
    await row.press('[data-secret-open]');
    await row.type('next of mine');
    if (before) { world.show('accounts'); await settle(); await reads.answer(); }
    await row.leave();
    if (!before) await reads.answer();
    assert.deepEqual([world.posts().slice(1), row.asks(), row.field.value], [[], SAVED_SINCE, 'next of mine']);
    await row.press('[data-secret-keep]');
    assert.deepEqual(world.posts().slice(1), [{ GITHUB_TOKEN: 'next of mine' }]);
    list.unmount();
});

// What is typed goes with the write that sent it, a Discard or the owner's own erasing: no other write takes it along.
test('a text that waits for an answer hides Remove, and a refused one outlives the Remove of the saved value', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), remove = row.part('[data-secret-remove]');
    world.state.refuse = LOCKED;
    await enter(row, 'ghp_mine');
    assert.deepEqual([row.says(), row.asks(), remove.hidden], ['Not saved. The file is locked.', '', false]);
    away();
    await row.press('[data-secret-remove]');
    assert.deepEqual([world.posts().slice(1), world.state.values.GITHUB_TOKEN], [[{ GITHUB_TOKEN: '' }], '']);
    assert.deepEqual([row.asks(), row.field.value, row.isOpen(), list.unsaved(), focused() === row.part('[data-secret-keep]')],
        [GONE_SINCE, 'ghp_mine', true, true, true], 'the press that is gone gives the focus to the answer');
    world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
    await readElsewhere();
    assert.deepEqual([row.asks(), remove.hidden], [SAVED_SINCE, true], 'removing the other value is no answer about this text');
    await row.press('[data-secret-keep]');
    assert.deepEqual([world.posts().slice(2), atRest(row)], [[{ GITHUB_TOKEN: 'ghp_mine' }], ['Saved', 'Replace', false, '']]);
    list.unmount();
});

for (const first of ['Remove', 'Save']) test(`a token typed while a ${first} of the row is out stays, asks nothing about it and is written on leaving its field`, async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), answered = heldWrite();
    await row.press('[data-secret-open]');
    if (first === 'Save') { await row.type('first of mine'); await row.leave(); } else { void row.press('[data-secret-remove]'); await settle(); }
    await row.type('ghp_second');
    await answered();
    assert.deepEqual([row.field.value, row.isOpen(), row.asks(), list.unsaved()], ['ghp_second', true, '', true]);
    await row.leave();
    assert.deepEqual([world.posts().slice(1), atRest(row)], [[{ GITHUB_TOKEN: 'ghp_second' }], ['Saved', 'Replace', false, '']]);
    list.unmount();
});

test('a refused token the owner saw outlives leaving Settings, and keeps its page', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    world.state.refuse = LOCKED;
    await enter(row, 'ghp_mine');
    away();
    globalThis.window.dispatchEvent({ type: 'ouro:page-shown', detail: { page: 'chat' } });
    assert.deepEqual([row.field.value, row.says(), row.isOpen(), list.unsaved()], ['ghp_mine', 'Not saved. The file is locked.', true, true]);
    list.unmount();
});

// The mask is the one sign that another device replaced a value by another: a field over it goes by the one it was opened on.
test('a token typed after Replace asks once the saved one was replaced elsewhere, also when the read that says so is still out', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    await row.press('[data-secret-open]');
    world.state.values.GITHUB_TOKEN = 'ghp_one elsewhere';
    await readElsewhere();
    await row.type('ghp_mine');
    assert.equal(row.asks(), '', 'with nothing typed yet the new value is the one it goes over');
    world.state.values.GITHUB_TOKEN = 'ghp_two elsewhere';
    await readElsewhere();
    await row.leave();
    assert.deepEqual([world.posts(), row.asks(), row.field.value, row.part('[data-secret-remove]').hidden], [[], SAVED_SINCE, 'ghp_mine', true]);
    await row.press('[data-secret-keep]');
    assert.deepEqual([world.posts(), row.isOpen()], [[{ GITHUB_TOKEN: 'ghp_mine' }], false]);

    const reads = heldReads(world);
    await row.press('[data-secret-open]');
    await row.type('ghp_later');
    world.state.values.GITHUB_TOKEN = 'ghp_third elsewhere';
    world.show('accounts');
    await settle();
    await row.leave();
    await reads.answer();
    assert.deepEqual([world.posts().slice(1), row.asks(), row.field.value], [[], SAVED_SINCE, 'ghp_later']);
    assert.doesNotMatch(markupOf(world.container), /ghp_/, 'neither a value nor its mask stands in the page\'s markup');
    list.unmount();
});

for (const token of ['next one of mine', ' Bonjour...']) test(`a token saved here and typed again asks nothing when the next read shows its own new mask (${token})`, async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    await enter(row, 'ghp_mine');
    const reads = heldReads(world);
    await enter(row, token);
    assert.equal(world.state.values.GITHUB_TOKEN, token);
    assert.equal(row.isOpen(), false);
    world.show('accounts');
    await settle();
    await row.press('[data-secret-open]');
    await row.type('ghp_third');
    await reads.answer();
    await reads.answer();
    assert.deepEqual([row.asks(), row.field.value], ['', 'ghp_third']);
    await row.leave();
    assert.deepEqual(world.posts().at(-1), { GITHUB_TOKEN: 'ghp_third' });
    list.unmount();
});

test('Replace over the very value typed, whose own answer was lost, ends as a save', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN'), real = globalThis.fetch;
    let lost = false;
    globalThis.fetch = async (url, init = {}) => {
        if (init.method !== 'POST') return real(url, init);
        const same = world.state.values.GITHUB_TOKEN === JSON.parse(init.body).GITHUB_TOKEN, reply = await real(url, init);
        if (!lost) { lost = true; throw new TypeError('Failed to fetch'); }
        return same ? response({ status: 'saved', no_changes: true, changes: {} }) : reply;
    };
    await enter(row, 'ghp_mine');
    assert.deepEqual([row.asks(), row.field.value], [SAVED_SINCE, 'ghp_mine'], 'a mask does not say whose value it is');
    await row.press('[data-secret-keep]');
    assert.deepEqual([atRest(row), row.asks(), row.says(), list.unsaved()], [['Saved', 'Replace', false, ''], '', 'Saved', false]);
    list.unmount();
});

// The server takes a text in the shape of its own masks for no change and answers as if all went well (#3469). Such a
// text is refused here unsent: nothing calls it saved, and it stays for the owner to correct. Refused too is the mask a
// read from an earlier server shows for a value saved with a blank before it.
const NO_MASK = /^Not saved\..* mask/;
const MASKS = ['***', '***set***', 'ghp_orig...', ' ghp_orig... ', '\u{1f511}hp_orig...'];
for (const [press, stored, own] of [['Add', ''], ['Replace', ' ghp_real_one', ' ghp_rea...']]) {
    test(`a mask typed after ${press} is refused unsent and stays; a value that only resembles one is saved`, async (t) => {
        const world = server(t, { values: { GITHUB_TOKEN: stored }, legacy: true }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
        assert.equal(row.opener.textContent, press);
        await row.press('[data-secret-open]');
        for (const mask of own ? [...MASKS, own] : MASKS) {
            await row.type(mask);
            await row.leave();
            assert.match(row.says(), NO_MASK, mask);
            assert.deepEqual([world.posts(), row.field.value, row.isOpen(), row.asks(), list.unsaved()], [[], mask, true, '', true], mask);
        }
        const real = '\u{1f511}hp_ori...';  // ten characters, though a string's length says eleven
        await row.type(real);
        await row.leave();
        assert.deepEqual([world.posts(), world.state.values.GITHUB_TOKEN, atRest(row)], [[{ GITHUB_TOKEN: real }], real, ['Saved', 'Replace', false, '']]);
        list.unmount();
    });
}

for (const [key, failed] of [['TEAM_HOOK'], ['GITHUB_TOKEN'], ['TEAM_HOOK', true]]) test(
    `Replace keeps an old mask as a refused draft under today's display of ${key}${failed ? ' after a hot-reload failure' : ''}`, async (t) => {
    const stored = ' Bonjour-original', echo = ' Bonjour...';
    const world = server(t, { values: { [key]: stored } }), list = await world.mount('accounts'), row = keyRow(world, key);
    assert.equal(world.state.document()[key], 'Bonjour-...');
    const before = world.state.calls.length;
    if (failed) landsWith({ status: 'saved_with_post_commit_error', post_commit_failed: 'hot-reload', error: DISK }, 500);
    await enter(row, echo);
    assert.equal(world.state.values[key], stored);
    assert.match(row.says(), NO_MASK);
    if (failed) assert.match(row.says(), /hot-reload/);
    assert.deepEqual([row.field.value, row.isOpen(), list.unsaved()], [echo, true, true]);
    assert.deepEqual(world.state.calls.slice(before).map(({ method, body }) => [method, body]), [['POST', { [key]: echo }]]);
    await row.type(stored);
    await row.leave();
    assert.deepEqual([row.says(), list.unsaved()], ['Saved', false]);
    list.unmount();
});

test('Replace pressed over a mask leaves the question and the text; the real value ends both, also the one the server holds already', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } }), list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    await row.press('[data-secret-open]');
    await row.type('***');
    world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
    await readElsewhere();
    for (const mask of ['***', 'ghp_else...']) {
        await row.type(mask);
        await row.press('[data-secret-keep]');
        assert.match(row.says(), NO_MASK, mask);
        assert.deepEqual([world.posts(), row.asks(), row.field.value, list.unsaved()], [[], SAVED_SINCE, mask, true], mask);
    }
    await row.type('ghp_elsewhere');
    await row.press('[data-secret-keep]');
    assert.deepEqual([world.posts(), atRest(row), row.asks(), row.says(), list.unsaved()],
        [[{ GITHUB_TOKEN: 'ghp_elsewhere' }], ['Saved', 'Replace', false, ''], '', 'Saved', false]);
    list.unmount();
});

test('a refused token erased by hand while its row asks is gone: nothing is sent, and the list opened again does not bring it back', async (t) => {
    const world = server(t, { values: { GITHUB_TOKEN: '' } });
    let list = await world.mount('accounts'), row = keyRow(world, 'GITHUB_TOKEN');
    world.state.refuse = LOCKED;
    await enter(row, 'ghp_mine');
    world.state.values.GITHUB_TOKEN = 'ghp_elsewhere';
    await readElsewhere();
    assert.equal(row.asks(), SAVED_SINCE);
    await row.type('');
    await row.leave();
    away();
    assert.deepEqual([world.posts().length, row.asks(), row.says(), list.unsaved()], [1, '', '', false]);
    list.unmount();
    list = await world.mount('accounts');
    row = keyRow(world, 'GITHUB_TOKEN');
    await row.press('[data-secret-open]');
    assert.deepEqual([row.field.value, world.posts().length], ['', 1]);
    list.unmount();
});

/** Settings' own levels (section_levels.js) over this server: `go` shows a page, over the ones under it. */
function levelsOf(world) {
    const place = { shown: true };
    const go = (path, options) => {
        const at = levels.indexOf(path);
        if (at >= 0) levels.closeLevels(at + 1); else levels.open(path, options);
        levels.showTop();
        levels.announce();
        return true;
    };
    const levels = createSectionLevels({ place: 'settings', pane: world.container, shown: () => place.shown,
        ctx: { ...world.ctx, openSettings: go, onScreen: (path) => levels.onScreen(path), releaseAside: (path) => levels.releasePage(path) } });
    const newKey = async (...pair) => {
        go('accounts/key/custom');
        await settle();
        const [name, value, save, result] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]', '[data-editor-result]'].map(world.find);
        if (pair.length) [name.value, value.value] = pair;
        return { name, value, save, result, pair: () => [name.value, value.value], press: async () => { save.focus(); void save.fire('click'); await settle(); } };
    };
    return { place, newKey, top: () => levels.top()?.path, opener: () => levels.top()?.opener, back: async () => { go('accounts'); await settle(); }, leave: () => { levels.closeLevels(0); }, end: () => levels.destroy(),
        handle: (path) => levels.handleFor(path) };
}

// The fixture, like WebKit, gives a pressed button no focus: only the press itself says where Back returns it.
test('each page opened from the list knows the button it was opened by, also when a head is pressed beside its title', async (t) => {
    const world = server(t);
    const no = { available: false, reason: 'No program is selected.', commands: [] };
    world.state.inventory = [{ harness: 'opencode', selection: { path: null, realPath: null, version: null }, newest: { status: 'not_read', source: null },
        updateAvailable: 'cannot_tell', operation: null, actions: { install: { available: true, reason: null, commands: [] }, update: no, exactVersion: no } }];
    t.after(() => { destroyHarnessAccounts(); });
    const section = levelsOf(world);
    await section.back();
    const inHead = (id, hook) => `[data-entry-id="${id}"] ${hook}`, title = '[data-entry-open]';
    const at = (selector) => selector.split(' ').reduce((node, part) => node.querySelector(part), world.container);
    for (const [target, path, button] of [
        [inHead('codex', title), 'accounts/codex'],
        [inHead('codex', '.settings-head-glyph'), 'accounts/codex', inHead('codex', title)],
        [inHead('opencode', '[data-program-install]'), 'accounts/opencode'],
        [inHead('openrouter', '.settings-head-glyph'), 'accounts/key/openrouter', inHead('openrouter', title)],
        ['[data-more-rows] .ui-row-title', null, '[data-more-rows] [data-open-path]'],
        ['[data-open-path="accounts/key/new"]', 'accounts/key/new'],
        ['[data-open-path="accounts/key/custom"]', 'accounts/key/custom'],
        ['[data-setting-row="GITHUB_REPO"] .ui-row-title', 'accounts/github-code', '[data-setting-row="GITHUB_REPO"]'],
    ]) {
        const pressed = at(target), opener = at(button || target);
        globalThis.document.activeElement = globalThis.document.body;
        for (let node = pressed; node; node = node.parentElement) await node.fire('click', { target: pressed });
        await settle();
        assert.equal(section.top(), path || opener.dataset.openPath, target);
        assert.equal(opener.tagName, 'button', target);
        assert.ok(section.opener() === opener, target);
        await section.back();
    }
    section.end();
});

// Back leaves New key while its Save still compares: the list's own read overtakes that comparison, and decides.
for (const [how, order] of [['the older answer comes first', [0, 0]], ['the newer answer comes first', [1, 0]]]) {
    test(`Save of New key pressed before Back is written once: ${how}`, async (t) => {
        const world = server(t), section = levelsOf(world);
        await section.back();
        const reads = heldReads(world), page = await section.newKey('MY_KEY', 'typed'), asked = reads.count();
        await page.press();
        await section.back();
        assert.deepEqual([section.top(), reads.count() - asked, world.posts()], ['accounts', 2, []], 'its own read and the list\'s');
        for (const at of order) await reads.answer('', at);
        assert.deepEqual([world.posts(), reads.count() - asked, section.top()], [[{ MY_KEY: 'typed' }], 3, 'accounts'], 'the list\'s read after the save is the only one more');
        await reads.answer();
        assert.match(world.find('[data-other-result]').textContent, /MY_KEY/);
        assert.deepEqual([otherIds(world).includes('MY_KEY'), page.pair(), section.handle('accounts/key/custom')], [true, ['', ''], undefined], 'the form is let go');
        assert.deepEqual((await section.newKey()).pair(), ['', '']);
        section.end();
    });
}

test('New key refused after Back says so where the owner is, and keeps its pair for the return', async (t) => {
    const world = server(t), section = levelsOf(world);
    await section.back();
    const reads = heldReads(world), page = await section.newKey('MY_KEY', 'typed');
    await page.press();
    await section.back();
    world.state.refuse = LOCKED;
    await reads.answer();
    await reads.answer();
    const notices = world.env.toasts();
    assert.equal(notices.length, 1);
    assert.match(notices[0], /The file is locked/);
    assert.doesNotMatch(notices[0], /typed/);
    assert.equal(section.top(), 'accounts', 'the owner is not moved');
    const again = await section.newKey();
    assert.deepEqual([again.pair(), again.save.disabled], [['MY_KEY', 'typed'], false]);
    assert.match(again.result.textContent, /The file is locked/);
    await again.press();
    await reads.answer();
    assert.deepEqual([world.posts().length, world.state.values.MY_KEY, section.top()], [2, 'typed', 'accounts'], 'pressed on its own page, Save returns to the list');
    section.end();
});

test('a mask left behind by Back is there on the return with the reason, in New key and in a key\'s row', async (t) => {
    const world = server(t), section = levelsOf(world);
    await section.back();
    await enter(keyRow(world, 'GITHUB_TOKEN'), 'ghp_orig...');
    section.leave();
    assert.equal(section.handle('accounts')?.unsaved(), true);
    await section.back();
    const row = keyRow(world, 'GITHUB_TOKEN');
    assert.match(row.says(), NO_MASK);
    assert.deepEqual([row.field.value, row.isOpen()], ['ghp_orig...', true]);

    const reads = heldReads(world), page = await section.newKey('MY_KEY', '***');
    await page.press();
    await section.back();
    for (const at of [0, 0]) await reads.answer('', at);  // New key's own read and the list's
    assert.deepEqual(world.env.toasts().map((notice) => /^New key: Not saved\..* mask/.test(notice)), [true]);
    assert.equal(section.top(), 'accounts', 'the owner is not moved');
    const again = await section.newKey();
    assert.match(again.result.textContent, NO_MASK);
    assert.deepEqual([again.pair(), again.save.disabled, world.posts()], [['MY_KEY', '***'], false, []]);
    section.end();
});

/** This window's next write lands, and the server's answer says `more` of it. */
function landsWith(more, status) {
    const real = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        const reply = await real(url, init);
        if (init.method !== 'POST') return reply;
        globalThis.fetch = real;
        return response({ ...await reply.json(), ...more }, status);
    };
}
const lineOf = (node) => [node?._text, node?.dataset.tone, node?.querySelector('.ui-result-details')?.textContent || ''];

// A key that was added and something about it: both are said, where the key's own word is said, or where the owner is.
const DISK = 'Settings were saved to disk, but the hot-reload step failed afterwards: OSError: 28';
for (const [what, more, status, words, details] of [
    ['a warning', { warnings: ['Running work moves at its next call.'] }, 200, 'Added MY_KEY. Running work moves at its next call.', ''],
    ['a later step that failed', { status: 'saved_with_post_commit_error', post_commit_failed: 'hot-reload', error: DISK }, 500,
        'Added MY_KEY. The hot-reload step failed afterwards.', DISK],
]) for (const where of ['on its page', 'after Back', 'in another place of the app', 'with Settings left']) {
    test(`New key saved with ${what} says it with the key, ${where}`, async (t) => {
        const world = server(t), section = levelsOf(world);
        await section.back();
        const reads = heldReads(world), page = await section.newKey('MY_KEY', 'typed'), left = where === 'with Settings left';
        landsWith(more, status);
        await page.press();
        if (where === 'after Back') await section.back();
        if (where === 'in another place of the app') section.place.shown = false;
        if (left) section.leave();
        while (reads.waits()) await reads.answer();
        const line = [words, 'warn', details];
        assert.deepEqual([world.posts(), world.state.values.MY_KEY, page.pair()], [[{ MY_KEY: 'typed' }], 'typed', ['', '']]);
        assert.deepEqual(lineOf(page.result), line, 'the page itself');
        if (!left) {
            assert.deepEqual(lineOf(world.find('[data-other-result]')), line, 'the list');
            assert.ok(!world.find('[data-other-result]').closest('.settings-card-head'), 'Add key stays on the line of its title');
        }
        assert.deepEqual(world.env.toasts().map((notice) => notice.startsWith(words)), left ? [true] : [], 'a notice only where no list is left to say it');
        assert.equal(Boolean(section.handle('accounts/key/custom')), where === 'in another place of the app', 'nothing typed is left to keep');
        section.end();
    });
}

test('a half-typed New key is there again after Back; saved while another place is shown, it moves nobody', async (t) => {
    const world = server(t), section = levelsOf(world);
    await section.back();
    await section.newKey('MY_KEY', 'typed');
    await section.back();
    const reads = heldReads(world), page = await section.newKey();
    assert.deepEqual(page.pair(), ['MY_KEY', 'typed']);
    await page.press();
    section.place.shown = false;  // another place of the app
    await reads.answer();
    assert.deepEqual([world.posts(), section.top(), page.pair()], [[{ MY_KEY: 'typed' }], 'accounts/key/custom', ['', '']]);
    assert.match(page.result.textContent, /MY_KEY/, 'and the page says what became of it');
    section.end();
});

test('a token whose write is out as its page is left ends as here: saved, the kept page goes with it; refused, text and reason are there on the return', async (t) => {
    const world = server(t), section = levelsOf(world);
    await section.back();
    for (const refused of [false, true]) {
        const answered = heldWrite(), row = keyRow(world, 'GITHUB_TOKEN');
        if (refused) world.state.refuse = LOCKED;
        await enter(row, 'ghp_mine');
        section.leave();
        assert.equal(section.handle('accounts')?.unsaved(), true, 'its write is still out');
        await answered();
        assert.deepEqual([world.posts().length, Boolean(section.handle('accounts'))], [refused ? 2 : 1, refused]);
        assert.deepEqual(world.env.toasts().map((notice) => /GitHub.*The file is locked/.test(notice)), refused ? [true] : [], 'a refusal is said where the owner is');
        await section.back();
        const now = keyRow(world, 'GITHUB_TOKEN');
        assert.deepEqual([now.field.value, now.isOpen(), now.field.disabled, now.says()],
            refused ? ['ghp_mine', true, false, 'Not saved. The file is locked.'] : ['', false, false, 'Saved']);
    }
    section.end();
});

test('an older answer of the skills that comes after a newer one takes no requested key and no form away', async (t) => {
    const skills = [], world = server(t, { skills }), real = globalThis.fetch, waiting = [];
    globalThis.fetch = async (url, init) => {
        if (!String(url).startsWith('/api/extensions')) return real(url, init);
        const asked = structuredClone(skills);
        await new Promise((resolve) => waiting.push(resolve));
        return response({ skills: asked, live: { settings_sections: asked.map(({ name: skill, title }) => ({ skill, title, fields: [] })) } });
    };
    const list = await world.mount('accounts');  // no skill asks for a key as this read goes out
    skills.push({ name: 'slack', title: 'Slack', grants: { requested_keys: ['SLACK_KEY'] } });
    world.show('accounts');
    await settle();
    for (const at of [1, 0]) {
        waiting[at]();
        await settle();
        assert.deepEqual(otherIds(world), ['GITHUB_TOKEN', 'GITHUB_REPO', 'SLACK_KEY', 'TEAM_HOOK']);
        assert.deepEqual(skillForms().map(({ skill }) => skill), ['slack'], 'nor the form its page and the search know');
    }
    list.unmount();
});

test('an accepted read puts a shown key away and drops one still on its way; what is typed stays, and is written once', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'TEAM_HOOK'), real = globalThis.fetch;
    const show = row.part('[data-secret-show]'), preview = row.part('.settings-secret-value');
    row.field.setAttribute('data-secret-reveal', '1');  // this DOM keeps a dataset write out of its attributes
    const shown = () => [preview.textContent, preview.hidden, row.field.hidden, show.textContent], away = ['', true, false, 'Show'];
    await row.press('[data-secret-open]');
    await row.press('[data-secret-show]');
    assert.deepEqual(shown(), ['https://hook', false, true, 'Hide']);
    await readElsewhere();
    assert.deepEqual(shown(), away);

    let release;
    globalThis.fetch = async (url, init) => {
        if (String(url) === '/api/settings/secret') await new Promise((resolve) => { release = resolve; });
        return real(url, init);
    };
    const late = row.press('[data-secret-show]');
    await settle();
    await readElsewhere();
    release();
    await late;
    assert.deepEqual(shown(), away, 'its answer came for a document that is no longer shown');

    await row.type('https://mine');
    await row.press('[data-secret-show]');
    assert.equal(preview.textContent, 'https://mine');
    await readElsewhere();
    assert.deepEqual([...shown(), row.field.value, row.isOpen(), row.asks()], [...away, 'https://mine', true, '']);
    await row.leave();
    assert.deepEqual(world.posts(), [{ TEAM_HOOK: 'https://mine' }]);
    list.unmount();
});

test('a key the organization fixed while one was typed is not written on leaving its field', async (t) => {
    const world = server(t), list = await world.mount('accounts'), row = keyRow(world, 'TEAM_HOOK'), plain = world.state.document;
    await row.press('[data-secret-open]');
    await row.type('https://mine');
    const deployment = { extensions: { required: [{ name: 'Audit', settings: ['TEAM_HOOK'] }] } };
    world.state.document = () => ({ ...plain(), _meta: { ...plain()._meta, policy_state: { deployment } } });
    await readElsewhere();
    await row.leave();
    assert.deepEqual([world.posts(), row.part('[data-secret-state]').textContent, row.isOpen(), row.opener.hidden, row.asks()],
        [[], 'Set by your organization for Audit', false, true, '']);
    list.unmount();
});

// The network password's page: settings_ui.js sends the text that stands in the open field with the opening of the network
// as well, so a question would not hold it back.
test('a page that hears no Discard asks nothing: its field is written on leaving it, whatever a read said meanwhile', async (t) => {
    const world = server(t, { values: { OUROBOROS_NETWORK_PASSWORD: '' } }), password = rowById('OUROBOROS_NETWORK_PASSWORD');
    await readSettings();
    world.container.innerHTML = secretRowHtml(password);
    const bound = [bindSettingRows(world.container, { rows: [password] }), bindSecretRows(world.container, { rowOf: () => password })];
    const row = keyRow(world, password.id);
    await row.press('[data-secret-open]');
    await row.type('old horse');
    world.state.values.OUROBOROS_NETWORK_PASSWORD = 'set elsewhere';
    await readElsewhere();
    assert.deepEqual([row.asks(), row.opener.textContent, row.opener.hidden], ['', 'Replace', false]);
    await row.leave();
    assert.deepEqual(world.posts(), [{ OUROBOROS_NETWORK_PASSWORD: 'old horse' }]);

    // Nor does a lost answer hold it: with no Replace here, a refusal would leave nothing to press.
    const real = globalThis.fetch;
    world.state.values.OUROBOROS_NETWORK_PASSWORD = '';
    await readElsewhere();
    globalThis.fetch = async (url, init) => { await real(url, init); throw new TypeError('Failed to fetch'); };
    for (const text of ['new horse', 'newer horse']) {
        await row.type(text);
        await row.leave();
        globalThis.fetch = real;
    }
    assert.deepEqual(world.posts().slice(1), [{ OUROBOROS_NETWORK_PASSWORD: 'new horse' }, { OUROBOROS_NETWORK_PASSWORD: 'newer horse' }]);
    bound.forEach((handle) => handle.dispose());
});

test('a network password may look like the mask of a key: only the word the server shows for a password is refused', async (t) => {
    const world = server(t, { values: { OUROBOROS_NETWORK_PASSWORD: '' } }), password = rowById('OUROBOROS_NETWORK_PASSWORD');
    await readSettings();
    world.container.innerHTML = secretRowHtml(password);
    const bound = [bindSettingRows(world.container, { rows: [password] }), bindSecretRows(world.container, { rowOf: () => password })];
    const row = keyRow(world, password.id);
    await row.press('[data-secret-open]');
    await row.type('***set***');
    await row.leave();
    assert.match(row.says(), NO_MASK);
    assert.deepEqual([world.posts(), row.field.value], [[], '***set***']);
    for (const text of ['***', 'horses12...']) {
        await row.type(text);
        await row.leave();
        assert.deepEqual([world.state.values.OUROBOROS_NETWORK_PASSWORD, row.says()], [text, 'Saved · applies to new tasks']);
    }
    bound.forEach((handle) => handle.dispose());
});

// The server names a key of the owner's own only while it holds a value; its own settings stand in every document.
test('a Remove whose answer was lost is confirmed by a read that no longer names the key', async (t) => {
    const world = server(t, { values: { SLACK_KEY: 'xoxb' }, skills: [{ name: 'slack', title: 'Slack', grants: { requested_keys: ['SLACK_KEY'] } }] });
    const list = await world.mount('accounts'), real = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        const answer = await real(url, init);
        if (init.method !== 'POST') return answer;
        for (const key of Object.keys(JSON.parse(init.body))) delete world.state.values[key];
        throw new TypeError('Failed to fetch');
    };
    for (const [id, line] of [['SLACK_KEY', 'Saved'], ['GITHUB_TOKEN', 'Not confirmed yet']]) {
        const row = keyRow(world, id);
        await row.press('[data-secret-open]');
        await row.press('[data-secret-remove]');
        assert.deepEqual([row.says(), row.opener.textContent, row.asks()], [line, 'Add', ''], id);
    }
    assert.deepEqual(world.posts(), [{ SLACK_KEY: '' }, { GITHUB_TOKEN: '' }]);
    list.unmount();
});

for (const at of ['Retry', 'a field being typed in', 'the search beside the list']) test(`a key added as the list could not be read again ${at === 'Retry' ? 'takes the focus from' : 'leaves the caret in'} ${at} once a read brings it`, async (t) => {
    const world = server(t), list = await world.mount('accounts'), real = globalThis.fetch;
    let up = () => true;
    globalThis.fetch = async (url, init) => { if (isSettingsRead(url, init) && !up()) throw new TypeError('Failed to fetch'); return real(url, init); };
    const box = new Stub('div'), path = 'accounts/key/new';
    const page = await settingsPageFor(path).mount(box, { path, row: '', ctx: world.ctx });
    await settle();
    box.querySelector('[data-connection-label]').value = 'Night batch';
    box.querySelector('[data-connection-field="api_key"]').value = 'sk-or-third';
    up = () => !world.posts().length;  // the link drops with the Save
    await box.fire('click', { target: box.querySelector('[data-editor-save]') });
    await settle();
    page.unmount();
    const card = keyCards(world)[0], retry = retryOn(card);
    assert.match(wordsOn(card), /Added OpenRouter · Night batch\./);
    assert.match(wordsOn(card), AS_LAST_READ);
    up = () => true;
    const field = at.startsWith('a field') ? await halfTyped(world) : at === 'Retry' ? retry : world.env.document.body.appendChild(new Stub('input'));
    if (!at.startsWith('a field')) field.focus();
    await readSettings();
    await settle();
    const added = world.find('[data-key-rows]').children.find((node) => node.dataset.entryId === 'openrouter@night-batch');
    assert.ok(added, 'the read brought it');
    assert.ok(focused() === (at === 'Retry' ? added.querySelector('[data-entry-open]') : field), 'leaving a field writes what it holds, here half a token over the stored one');
    list.unmount();
});

test('with no key saved More providers opens once; put away, it stays put away through later reads', async (t) => {
    const world = server(t, { values: { OPENROUTER_API_KEY: '', OUROBOROS_CONNECTIONS: [] } });
    const list = await world.mount('accounts');
    const fold = world.find('[data-settings-fold]');
    assert.equal(fold.open, true);
    fold.open = false;
    world.show('accounts');
    await settle();
    assert.equal(fold.open, false);
    list.unmount();
});

// #5521: the overlay itself runs here, over a small text layer: this DOM keeps an element's own words in one field.
test('the API keys title and lead follow a language change on the open page, without a request', async (t) => {
    const world = server(t), doc = world.env.document, texts = new WeakMap();
    const textOf = (el) => texts.get(el) ?? texts.set(el, { nodeType: 3, parentElement: el,
        get nodeValue() { return el._text; }, set nodeValue(words) { el._text = words; } }).get(el);
    const textsIn = (el) => [...(el._text ? [textOf(el)] : []), ...el.children.flatMap(textsIn)];
    doc.documentElement = new NodeStub('html');
    doc.createTreeWalker = (root) => { const nodes = textsIn(root); return { nextNode: () => nodes.shift() || null }; };
    setMissTransport(() => Promise.resolve(null));
    t.after(() => applyPayload({ language: 'en', entries: {} }));
    const english = ['API keys', 'Paid by use. A role or an agent names the key it uses.'], russian = ['Ключи API', 'Оплата по расходу.'];
    const speak = (language) => applyPayload({ language, entries: language === 'en' ? {}
        : { [english[0]]: { text: russian[0] }, [english[1]]: { text: russian[1] }, 'API and membership keys': { text: 'Ключи API и подписок' } } });
    const said = () => ['[data-model-keys-title]', '[data-model-keys-lead]'].map((selector) => world.find(selector).textContent);

    const list = await world.mount('accounts'), asked = world.state.calls.length;
    speak('ru');
    assert.deepEqual(said(), russian);
    speak('en');
    assert.deepEqual(said(), english);
    speak('ru');
    assert.equal(world.state.calls.length, asked, 'a language change asks the server for nothing');
    // The next read says the same words, so it leaves the translation where it stands; other words are translated anew.
    world.show('accounts');
    await settle();
    assert.deepEqual(said(), russian);
    const plain = world.state.document;
    world.state.document = () => ({ ...plain(), OUROBOROS_CONNECTIONS: [...plain().OUROBOROS_CONNECTIONS, { kind: 'openai-compatible', name: 'member', profile: 'kimi-code' }],
        _meta: { ...plain()._meta, connections: [...plain()._meta.connections, { id: 'openai-compatible@member', kind: 'openai-compatible', name: 'member', configured: true }] } });
    world.show('accounts');
    await settle();
    translateNow(doc.body);
    assert.equal(said()[0], 'Ключи API и подписок');
    list.unmount();
});

// A key the organization's Safety Supervisor sends through is fixed (settings_connections.js keyHeads): it has no
// switch, so its head keeps the sign at its end, none after its name, beside a switched key (#4373 item 10).
test("a key the organization's checker sends through has no switch and keeps its sign at the row's end", async (t) => {
    const world = server(t);
    const plain = world.state.document;
    world.state.document = () => ({ ...plain(), _meta: { ...plain()._meta, policy_state: { deployment: { checker: { connections: ['openrouter'], fields: [] } } } } });
    const list = await world.mount('accounts');
    const heads = world.find('[data-key-rows]').children;
    const read = (head) => ({ id: head.dataset.entryId, title: Boolean(head.querySelector('.ui-row-title').querySelector('.ui-door-sign')),
        end: head.querySelector('.ui-row-actions').children.map((node) => node.className) });
    assert.deepEqual(heads.map(read), [
        { id: 'openrouter', title: false, end: ['ui-door-sign'] },
        { id: 'openrouter@research-credits', title: true, end: ['ui-switch'] },
    ]);
    assert.match(heads[0].textContent, /Set by your organization/, 'the fixed key says why it has no switch');
    list.unmount();
});

test('the Accounts section names membership keys separately from API keys', async (t) => {
    const world = server(t);
    const plain = world.state.document;
    world.state.document = () => ({ ...plain(), OUROBOROS_CONNECTIONS: [
        ...plain().OUROBOROS_CONNECTIONS, { kind: 'openai-compatible', name: 'member', profile: 'kimi-code' }],
        _meta: { ...plain()._meta, connections: [...plain()._meta.connections,
            { id: 'openai-compatible@member', kind: 'openai-compatible', name: 'member', configured: true }] } });
    const list = await world.mount('accounts');
    assert.match(world.container.textContent, /API and membership keys/);
    list.unmount();
});

for (const [suffix, rename] of [[''], ['/research-credits'], ['/research-credits', true]]) test(
    `a provider key keeps a refused replacement: openrouter${suffix}${rename ? ' with a new label' : ''}`, async (t) => {
    const world = server(t), stored = ' Bonjour-original';
    const current = suffix ? world.state.values.OUROBOROS_CONNECTIONS[0] : world.state.values;
    current[suffix ? 'api_key' : 'OPENROUTER_API_KEY'] = stored;
    const page = await world.mount(`accounts/key/openrouter${suffix}`);
    const field = () => world.find('[data-connection-field="api_key"]');
    if (rename) world.find('[data-connection-label]').value = 'New label';
    for (const text of ['abcdefgh...', ' Bonjour...', 'other-key']) {
        field().value = text;
        await world.container.fire('input', { target: field() });
        await world.container.fire('click', { target: world.find('[data-editor-save]') });
        await settle();
        if (text === 'other-key') break;
        assert.match(world.find('[data-editor-result]').textContent, NO_MASK);
        assert.equal(field().value, text);
        if (rename && text === ' Bonjour...') {
            assert.match(world.find('[data-editor-result]').textContent, /Other changes were saved/);
            const [row] = world.state.values.OUROBOROS_CONNECTIONS;
            assert.deepEqual([row.label, row.api_key], ['New label', stored]);
        }
    }
    assert.equal(world.posts().length, 2);
    assert.equal(suffix ? world.state.values.OUROBOROS_CONNECTIONS[0].api_key : world.state.values.OPENROUTER_API_KEY, 'other-key');
    if (rename) assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].label, 'New label');
    assert.equal(page.unsaved(), false);
    page.unmount();
});

test('a rename beside a refused key cannot rebase over another window’s later key', async (t) => {
    const world = server(t);
    world.state.values.OUROBOROS_CONNECTIONS[0].api_key = ' Bonjour-original';
    const page = await world.mount('accounts/key/openrouter/research-credits');
    const field = world.find('[data-connection-field="api_key"]');
    world.find('[data-connection-label]').value = 'New label';
    field.value = ' Bonjour...';
    await world.container.fire('input', { target: field });
    const release = holdBuiltinReply(t, world);
    await pressOn(world.container, '[data-editor-save]');
    await settle();
    const [row] = world.state.values.OUROBOROS_CONNECTIONS;
    assert.equal(row.label, 'New label');
    row.api_key = 'different-key';
    world.state.revision += 1;
    release();
    await settle();
    assert.equal(field.value, ' Bonjour...');
    assert.equal(world.find('[data-editor-save]').disabled, true);
    assert.equal(world.posts().length, 1);
    page.unmount();
});

test('a key\'s page: Save sends only what changed, Test says what the provider said, Remove asks first', async (t) => {
    const world = server(t);
    // The built-in key: its field shows the mask; an untouched Save sends nothing, a replaced key travels alone.
    let page = await world.mount('accounts/key/openrouter');
    const field = () => world.find('[data-connection-field="api_key"]');
    assert.equal(field().value, MASK);
    assert.equal(world.find('.settings-page-lead').textContent, 'Main.', 'the lead says who names the key');
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.equal(world.posts().length, 0);
    assert.equal(world.find('[data-editor-result]').textContent, 'Nothing changed.');
    field().value = 'sk-or-new';
    await world.container.fire('input', { target: field() });
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.deepEqual(world.posts(), [{ OPENROUTER_API_KEY: 'sk-or-new', if_unchanged: { connection_edit: editRevision('openrouter') } }]);
    assert.equal(world.find('[data-editor-result]').textContent, 'Saved · applies to new tasks', 'a secret has no "was" and no Undo');
    assert.equal(world.find('[data-setting-undo]'), null);
    assert.equal(field().value, MASK, 'and is shown back only as its mask');
    // Test: the provider's own word, on the page and then in the list's chip. Nothing is said about credit before it.
    assert.equal(keyHeads(world.state.document()).keys[0].chip, null);
    await world.container.fire('click', { target: world.find('[data-connection-test]') });
    await settle();
    assert.deepEqual(world.state.askedTests, [{ provider_id: 'openrouter', overrides: {}, connection_edit: editRevision('openrouter') }]);
    assert.equal(world.find('[data-editor-result]').textContent, 'Not ready — No credits');
    assert.deepEqual(keyHeads(world.state.document()).keys[0].chip, { text: 'Not ready — No credits', tone: 'warn' });
    // Remove asks first; declined, nothing is sent. Confirmed, the built-in key's credential is cleared.
    world.state.answer = false;
    await world.container.fire('click', { target: world.find('[data-editor-remove]') });
    await settle();
    assert.equal(world.asked.length, 1);
    assert.match(world.asked[0].title, /^Remove OpenRouter · Default\?$/);
    assert.equal(world.posts().length, 1);
    world.state.answer = true;
    await world.container.fire('click', { target: world.find('[data-editor-remove]') });
    await settle();
    assert.deepEqual(world.posts().at(-1), { OPENROUTER_API_KEY: '', if_unchanged: { connection_edit: editRevision('openrouter') } });
    assert.deepEqual(world.opened, ['accounts'], 'and the page returns to the list');
    assert.equal(keyHeads(world.state.document()).keys.some((head) => head.id === 'openrouter'), false, 'a removed key has no head; its provider waits under More providers');
    page.unmount();

    // A changed row is neither overwritten nor used to erase the draft. Only Discard adopts it.
    page = await world.mount('accounts/key/openrouter/research-credits');
    assert.equal(world.find('[data-connection-label]').value, 'Research credits');
    world.find('[data-connection-label]').value = 'Research';
    world.state.values.OUROBOROS_CONNECTIONS[0].label = 'Renamed elsewhere';
    const sent = world.posts().length;
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.equal(world.posts().length, sent, 'a form read from an older row writes nothing');
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved.*Discard changes/);
    assert.equal(world.find('[data-connection-label]').value, 'Research');
    assert.equal(world.find('[data-editor-save]').disabled, true);
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.equal(world.posts().length, sent, 'the conflict did not advance the original baseline');
    await world.container.fire('click', { target: world.find('[data-editor-discard]') });
    await settle();
    assert.equal(world.find('[data-connection-label]').value, 'Renamed elsewhere');
    world.find('[data-connection-label]').value = 'Research';
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.deepEqual(world.posts().at(-1), { OUROBOROS_CONNECTIONS: [{ kind: 'openrouter', name: 'research-credits', label: 'Research', api_key: MASK }],
        if_unchanged: { OUROBOROS_CONNECTIONS: `list-${world.state.revision - 1}` } });
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].api_key, 'sk-or-second');
    // The server's refusal is said on the page, and the typed text stays.
    world.state.refuse = [{ saved: false, error: 'OUROBOROS_CONNECTIONS: a key needs its API key.' }, 400];
    world.find('[data-connection-label]').value = 'Typed';
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved\. OUROBOROS_CONNECTIONS: a key needs its API key\./);
    assert.equal(world.find('[data-connection-label]').value, 'Typed');
    page.unmount();
});

test('a confirmed named key switch stays off if the read-back fails', async (t) => {
    const world = server(t);
    const list = await world.mount('accounts');
    const input = () => world.find('[data-key-rows]').children[1].querySelector('[data-entry-switch]');
    const real = globalThis.fetch;
    let posted = false;
    globalThis.fetch = async (url, init = {}) => {
        if (String(url) !== '/api/settings') return real(url, init);
        if (init.method === 'POST') { posted = true; return real(url, init); }
        if (posted) return response({ error: 'Read interrupted' }, 503);
        return real(url, init);
    };
    input().checked = false;
    await world.container.fire('change', { target: input() });
    await settle();
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, false);
    assert.deepEqual([input().checked, input().hasAttribute('checked'), input().disabled], [false, false, false]);
    globalThis.fetch = real;
    world.state.values.OUROBOROS_CONNECTIONS[0].enabled = true;
    world.show('accounts');
    await settle();
    assert.equal(input().hasAttribute('checked'), true, 'an accepted newer document still governs');
    list.unmount();
});

test('an overtaken first read opens the key on the last full read and a later answer cannot replace typing', async (t) => {
    for (const failed of [false, true]) await t.test(failed ? 'newer read fails' : 'newer read arrives', async (t) => {
        const world = server(t), kind = 'openrouter', name = 'research-credits';
        // The switch projects its receipt onto the shared cache, but does not read back the full key.
        assert.equal((await setKeyEnabled({ kind, name }, false)).state, 'saved');
        const row = world.state.values.OUROBOROS_CONNECTIONS[0];
        assert.equal(row.enabled, false);
        row.label = 'Overtaken read';
        const overtaken = world.state.document();
        row.label = 'Current key';
        const real = globalThis.fetch, gets = [];
        globalThis.fetch = (url, init = {}) => String(url) === '/api/settings' && !init.method
            ? new Promise((resolve) => gets.push(resolve)) : real(url, init);

        const opening = world.mount(keyPath(kind, name));
        const newer = readSettings().then(() => true, () => false);
        assert.equal(gets.length, 2);
        gets[0](response(overtaken));
        const page = await opening;
        const field = () => world.find('[data-connection-label]');
        const status = () => world.find('[data-editor-result]').textContent;
        assert.equal(field()?.value, 'Research credits', 'neither the overtaken GET nor a write projection is a full read');
        assert.equal(world.find('[data-key-toggle]').textContent, 'Turn off', 'the switch is shown as last read as well');
        assert.match(status(), /as last read/);

        const input = field();
        input.value = 'Keep this draft';
        input.focus();
        await world.container.fire('input', { target: input });
        gets[1](failed ? response({ error: 'Read interrupted' }, 503) : response(world.state.document()));
        assert.equal(await newer, !failed);
        assert.deepEqual([field(), input.value, globalThis.document.activeElement], [input, 'Keep this draft', input]);
        assert.match(status(), /as last read/);
        assert.equal(world.posts().length, 1, 'opening, following and typing made no other save');
        globalThis.fetch = real;
        await pressOn(world.container, '[data-editor-discard]');
        assert.equal(field().value, 'Current key');
        assert.equal(world.find('[data-key-toggle]').textContent, 'Turn on');
        assert.equal(status(), '');
        page.unmount();
    });
});

test('a built-in key draft is conditional on its original connection; Discard takes a fresh binding', async (t) => {
    const kind = 'openai-compatible', path = keyPath(kind);
    const base = 'OPENAI_COMPATIBLE_BASE_URL', secret = 'OPENAI_COMPATIBLE_API_KEY';
    const world = server(t, { values: { [base]: 'https://first.invalid/v1', [secret]: 'synthetic-from-first' } });
    const page = await world.mount(path);
    const type = async (value) => {
        const input = world.find('[data-connection-field="api_key"]');
        input.value = value;
        await world.container.fire('input', { target: input });
    };
    await type('synthetic-first-draft');
    world.state.values[base] = 'https://second.invalid/v1';
    world.state.values[secret] = 'synthetic-from-second';
    world.state.bindingVersion += 1;
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.posts()[0].if_unchanged.connection_edit, editRevision(kind));
    assert.equal(world.state.values[secret], 'synthetic-from-second');
    assert.equal(world.find('[data-connection-field="api_key"]').value, 'synthetic-first-draft');
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved\..*Discard changes/);
    assert.doesNotMatch(world.find('[data-editor-result]').textContent, /another device/);
    assert.equal(world.find('[data-editor-save]').disabled, true);
    assert.equal(world.find('[data-connection-test]').disabled, true);
    await pressOn(world.container, '[data-connection-test]');
    assert.deepEqual(world.state.askedTests, [], 'a known conflict cannot start another Test');
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.posts().length, 1);

    const fetch = globalThis.fetch;
    globalThis.fetch = (url, init) => String(url) === '/api/settings' && !init?.method
        ? response({ error: 'Read interrupted' }, 503) : fetch(url, init);
    await pressOn(world.container, '[data-editor-discard]');
    const line = () => world.find('[data-editor-result]').textContent;
    assert.match(line(), /as last read/);
    world.show(path);
    await settle();
    assert.match(line(), /as last read/, 'another failed read cannot clear the warning');
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (url, init) => {
        const reply = await fetch(url, init);
        if (String(url) === '/api/settings' && !init?.method) await held;
        return reply;
    };
    world.show(path);
    await settle();
    await type('synthetic-later-draft');
    release();
    await settle();
    assert.equal(world.find('[data-connection-field="api_key"]').value, 'synthetic-later-draft');
    assert.match(line(), /as last read/, 'the returned read could not adopt over later typing');
    globalThis.fetch = fetch;
    await pressOn(world.container, '[data-editor-discard]');
    assert.equal(line(), '');
    assert.equal(world.find('[data-connection-field="base_url"]').value, 'https://second.invalid/v1');
    await type('synthetic-second-draft');
    await pressOn(world.container, '[data-connection-test]');
    assert.equal(world.state.askedTests[0].connection_edit, editRevision(kind, 2));
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts()[1], { [secret]: 'synthetic-second-draft', if_unchanged: { connection_edit: editRevision(kind, 2) } });
    assert.equal(world.state.values[secret], 'synthetic-second-draft');
    page.unmount();
});

test('Remove holds competing actions before confirmation; cancellation and a refused write keep the draft', async (t) => {
    const world = server(t);
    const page = await world.mount('accounts/key/openrouter/research-credits');
    const remove = world.find('[data-editor-remove]');
    const label = world.find('[data-connection-label]');
    label.value = 'Another name';
    await world.container.fire('input', { target: label });
    let decide, asks = 0;
    world.ctx.ask = () => { asks += 1; return new Promise((resolve) => { decide = resolve; }); };
    remove.focus();
    await world.container.fire('click', { target: remove });
    for (const selector of ['[data-editor-save]', '[data-editor-discard]', '[data-key-toggle]']) {
        assert.equal(world.find(selector).disabled, true);
        await pressOn(world.container, selector);
    }
    assert.equal(world.find('.accounts-key-form').hasAttribute('inert'), true);
    await pressOn(world.container, '[data-editor-remove]');
    assert.deepEqual([asks, world.posts().length], [1, 0]);
    decide(false);
    await settle();
    assert.equal(world.find('.accounts-key-form').hasAttribute('inert'), false);
    assert.equal(world.find('[data-editor-discard]').disabled, false);
    assert.equal(globalThis.document.activeElement, remove);

    await world.container.fire('click', { target: remove });
    world.state.refuse = [{ saved: false, error: 'Try again later.' }, 409];
    decide(true);
    await settle();
    assert.match(world.find('[data-editor-result]').textContent, /Try again later/);
    assert.deepEqual([world.posts().length, world.opened.length, label.value], [1, 0, 'Another name']);
    assert.equal(world.find('[data-editor-remove]'), remove);
    assert.equal(globalThis.document.activeElement, remove);
    assert.equal(world.find('[data-editor-save]').disabled, false);
    await world.container.fire('click', { target: remove });
    page.unmount();
    decide(true);
    await settle();
    assert.equal(world.posts().length, 1, 'a confirmation answered after unmount starts no write');
});

test('Accounts keeps typing during Save on its own receipt and leaves untouched row fields unchanged', async (t) => {
    const world = server(t);
    const page = await world.mount('accounts/key/openrouter/research-credits');
    const input = world.find('[data-connection-label]');
    const type = async (value) => { input.value = value; await world.container.fire('input', { target: input }); };
    const save = () => world.container.fire('click', { target: world.find('[data-editor-save]') });
    const real = globalThis.fetch;
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (url, init = {}) => { if (init.method === 'POST' && String(url) === '/api/settings') await gate; return real(url, init); };
    await type('First');
    await save();
    await settle();
    input.focus();
    await type('Second');
    release();
    await settle();
    assert.deepEqual([world.find('[data-connection-label]'), input.value, world.state.values.OUROBOROS_CONNECTIONS[0].label], [input, 'Second', 'First']);
    assert.equal(globalThis.document.activeElement, input);
    assert.match(world.find('[data-editor-result]').textContent, /Changes made since are not saved yet/);
    assert.equal(world.find('[data-editor-discard]').hasAttribute('hidden'), false, 'the rendered Discard is exposed');
    await save();
    await settle();
    assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS[0], { kind: 'openrouter', name: 'research-credits', label: 'Second', api_key: 'sk-or-second' });
    page.unmount();
});

/** Pause the first POST reply after its server step, so the tests can introduce actual later inputs and reads. */
function holdBuiltinReply(t, world, answer = (reply) => reply) {
    world.state.advanceBuiltinRevision = true;
    const real = globalThis.fetch;
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    t.after(release);
    globalThis.fetch = async (url, init) => {
        const reply = await real(url, init);
        if (String(url) !== '/api/settings' || init?.method !== 'POST' || world.posts().length !== 1) return reply;
        await gate;
        return answer(reply);
    };
    return release;
}

test('continuing built-in OpenAI input keeps its field and selection and saves on the installed revision', async (t) => {
    const world = server(t), kind = 'openai';
    const page = await world.mount(keyPath(kind));
    const findKey = () => world.find('[data-connection-field="api_key"]');
    const input = findKey(), api = apiStrip(world.container);
    const type = async (value) => { input.value = value; await world.container.fire('input', { target: input }); };
    const save = () => pressOn(world.container, '[data-editor-save]');
    // Unlike a browser, the fixture's value setter does not move the selection. Give this field that behavior.
    const descriptor = Object.getOwnPropertyDescriptor(NodeStub.prototype, 'value');
    Object.defineProperty(input, 'value', { get: descriptor.get, set(value) {
        descriptor.set.call(this, value);
        this.selectionStart = this.selectionEnd = this.value.length;
        this.selectionDirection = 'none';
    } });
    const release = holdBuiltinReply(t, world);
    await type('fixture-first-key');
    await save();
    assert.deepEqual(world.posts(), [{ OPENAI_API_KEY: 'fixture-first-key', OPENAI_API_SURFACE: 'responses',
        if_unchanged: { connection_edit: editRevision(kind, 1) } }]);
    await type('fixture-second-key');
    await api.press('chat_completions');
    input.focus();
    Object.assign(input, { selectionStart: 2, selectionEnd: 6, selectionDirection: 'backward' });
    release();
    await settle();

    assert.equal(findKey(), input);
    assert.equal(globalThis.document.activeElement, input);
    assert.deepEqual([input.value, input.dataset.appliedValue, input.selectionStart, input.selectionEnd, input.selectionDirection],
        ['fixture-second-key', MASK, 2, 6, 'backward']);
    assert.deepEqual([api.shown(), api.input().dataset.appliedValue, api.input().dataset.fresh], [['Chat Completions'], 'responses', undefined]);
    assert.match(world.find('[data-editor-result]').textContent, /Changes made since are not saved yet/);
    assert.equal(world.find('[data-editor-save]').disabled, false);
    assert.equal(page.unsaved(), true);
    await save();
    assert.deepEqual(world.posts()[1], { OPENAI_API_KEY: 'fixture-second-key', OPENAI_API_SURFACE: 'chat_completions',
        if_unchanged: { connection_edit: editRevision(kind, 2) } });
    assert.equal(world.state.values.OPENAI_API_KEY, 'fixture-second-key');
    assert.equal(page.unsaved(), false);
    page.unmount();
});

test('continuing built-in input needs the write receipt and the matching full read', async (t) => {
    for (const mode of ['missing receipt', 'foreign revision', 'failed read', 'overtaken read', 'observed only', 'checker moved',
        'refused write', 'failed after saving']) await t.test(mode, async (t) => {
        const kind = 'zai', world = server(t, { values: { ZAI_PLAN: 'payg', ZAI_API_KEY: 'fixture-base-key' } });
        const page = await world.mount(keyPath(kind));
        const field = (name) => world.find(`[data-connection-field="${name}"]`);
        const type = async (input, value) => { input.value = value; await world.container.fire('input', { target: input }); };
        const save = () => pressOn(world.container, '[data-editor-save]');
        const input = field('api_key');
        if (mode === 'refused write') world.state.refuse = [{ saved: false, error: 'Fixture refused the change.' }, 400];
        const release = holdBuiltinReply(t, world, async (reply) => {
            if (mode === 'observed only') return response(...TIMED_OUT);
            if (mode === 'missing receipt') {
                const { connection_edit: _edit, ...body } = await reply.json();
                return response(body); // field receipt is not the connection receipt
            }
            if (mode === 'failed after saving') return response({ ...(await reply.json()), saved: true,
                post_commit_failed: 'fixture follow-up', error: 'Fixture follow-up failed.' }, 500);
            return reply;
        });
        const heldFetch = globalThis.fetch;
        let finishRead;
        if (mode === 'failed read' || mode === 'overtaken read') globalThis.fetch = async (url, init) => {
            const reply = await heldFetch(url, init);
            if (String(url) !== '/api/settings' || init?.method || !world.posts().length) return reply;
            if (mode === 'failed read') return response({ error: 'Read interrupted' }, 503);
            return finishRead ? reply : new Promise((resolve) => { finishRead = () => resolve(reply); });
        };
        await type(field('plan'), 'coding');
        await save();
        assert.equal(world.posts().length, 1);
        const ownWrite = mode !== 'refused write';
        assert.equal(world.state.values.ZAI_PLAN, ownWrite ? 'coding' : 'payg');
        await type(input, 'fixture-later-key');
        input.focus();
        if (mode === 'foreign revision') {
            world.state.values.ZAI_API_KEY = 'fixture-other-key'; // same mask and same plan as the write
            world.state.bindingVersion += 1;
        }
        if (mode === 'checker moved') {
            const read = world.state.document;
            world.state.document = () => {
                const doc = read();
                doc._meta.policy_state = { deployment: { checker: { fields: ['ZAI_API_KEY'] } } };
                return doc;
            };
        }
        release();
        await settle();
        if (mode === 'overtaken read') {
            assert.equal(typeof finishRead, 'function'); // the held reply has the installed revision but has not been accepted
            world.state.bindingVersion += 1;
            await readSettings();
            finishRead();
            await settle();
        }
        assert.deepEqual([field('api_key'), input.value, globalThis.document.activeElement], [input, 'fixture-later-key', input]);

        const line = world.find('[data-editor-result]').textContent;
        if (mode === 'refused write' || mode === 'failed after saving') {
            assert.equal(world.find('[data-editor-save]').disabled, false);
            assert.match(line, mode === 'refused write' ? /Fixture refused/ : /fixture follow-up/);
            await save();
            assert.deepEqual(world.posts()[1], { ...(ownWrite ? {} : { ZAI_PLAN: 'coding' }), ZAI_API_KEY: 'fixture-later-key',
                if_unchanged: { connection_edit: editRevision(kind, ownWrite ? 2 : 1) } });
        } else {
            assert.match(line, /Discard changes to read it/);
            assert.equal(world.find('[data-editor-save]').disabled, true);
            await save();
            assert.equal(world.posts().length, 1);
        }
        page.unmount();
    });
});

test('a late accepted read of the Save receipt recovers built-in input without Discard', async (t) => {
    for (const typing of [false, true]) await t.test(typing ? 'keeps later typing' : 'retires saved fields', async (t) => {
        const world = server(t), kind = 'openai';
        const page = await world.mount(keyPath(kind)), field = () => world.find('[data-connection-field="api_key"]');
        const input = field(), type = async (value) => { input.value = value; await world.container.fire('input', { target: input }); };
        const releasePost = holdBuiltinReply(t, world), fetch = globalThis.fetch;
        const pending = [];
        globalThis.fetch = async (url, init) => {
            const answer = await fetch(url, init);
            if (String(url) !== '/api/settings' || init?.method || !world.posts().length || pending.length >= 2) return answer;
            return new Promise((resolve) => pending.push(() => resolve(answer)));
        };
        t.after(() => pending.forEach((reply) => reply()));
        await type('fixture-first-key');
        await pressOn(world.container, '[data-editor-save]');
        if (typing) { input.focus(); await type('fixture-later-key'); }
        releasePost();
        await settle();
        assert.equal(pending.length, 1);
        const secondRead = readSettings();
        await settle();
        assert.equal(pending.length, 2);
        pending[0](); // overtaken, not an accepted read
        await settle();
        assert.equal(world.find('[data-editor-save]').disabled, true);
        assert.match(world.find('[data-editor-result]').textContent, /Check the current key/);
        pending[1]();
        await secondRead;
        assert.equal(world.find('[data-editor-save]').disabled, false);
        assert.equal(page.unsaved(), typing);
        assert.equal(field().value, typing ? 'fixture-later-key' : MASK);
        if (typing) {
            assert.equal(field(), input);
            assert.equal(globalThis.document.activeElement, input);
            await pressOn(world.container, '[data-editor-save]');
            assert.deepEqual(world.posts()[1], { OPENAI_API_KEY: 'fixture-later-key', if_unchanged: { connection_edit: editRevision(kind, 2) } });
        } else assert.equal(world.posts().length, 1);
        page.unmount();
    });
});

test('cancelling a recipient preview in Accounts keeps the unsaved fields', async (t) => {
    const world = server(t), page = await world.mount(keyPath('openrouter')), input = world.find('[data-connection-field="api_key"]');
    input.value = 'synthetic-unsaved';
    await world.container.fire('input', { target: input });
    world.state.refuse = [{ saved: false, code: 'remote_recipient_unconfirmed', recipients: { fingerprint: 'fixture' } }, 409];
    world.state.answer = false;
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.asked.length, 1);
    assert.deepEqual([input.value, page.unsaved(), world.state.values.OPENROUTER_API_KEY, world.posts().length],
        ['synthetic-unsaved', true, 'sk-or-real', 1]);
    assert.match(world.find('[data-editor-result]').textContent, /Confirmation was cancelled/);
    page.unmount();
});

test('a rotated key discards an outstanding Test and does not reacquire its result when it answers', async (t) => {
    const kind = 'openrouter', world = server(t), page = await world.mount(keyPath(kind));
    const input = world.find('[data-connection-field="api_key"]'), button = world.find('[data-connection-test]');
    const press = () => pressOn(world.container, '[data-connection-test]');
    const result = () => world.find('[data-editor-result]').textContent;
    world.state.testAnswer = () => ({ ok: true });
    await press();
    assert.match(result(), /Works/);
    assert.match(keyHeads(world.state.document()).keys[0].chip.text, /Works/);
    const fetch = globalThis.fetch;
    let answer;
    globalThis.fetch = async (url, init) => {
        const reply = await fetch(url, init);
        return String(url) === '/api/providers/test' ? new Promise((resolve) => { answer = () => resolve(reply); }) : reply;
    };
    t.after(() => answer?.());
    await press();
    assert.equal(button.disabled, true);
    world.state.values.OPENROUTER_API_KEY = 'synthetic-rotated';
    world.state.bindingVersion += 1;
    await readSettings();
    assert.deepEqual([input, input.value, button.disabled, result(), keyHeads(world.state.document()).keys[0].chip],
        [world.find('[data-connection-field="api_key"]'), MASK, false, '', null]);
    globalThis.fetch = fetch;
    answer();
    await settle();
    assert.equal(result(), '');
    await press();
    assert.equal(world.state.askedTests.at(-1).connection_edit, editRevision(kind, 2));
    assert.match(result(), /Works/);
    page.unmount();
});

test('a Test of a key typed over the saved one says Works on its own line only: after Discard the list says nothing of the saved key', async (t) => {
    const world = server(t), page = await world.mount(keyPath('openrouter'));
    const input = () => world.find('[data-connection-field="api_key"]');
    const chip = () => keyHeads(world.state.document()).keys[0].chip;
    world.state.testAnswer = () => ({ ok: true });
    input().value = 'synthetic-draft-key';
    await world.container.fire('input', { target: input() });
    await pressOn(world.container, '[data-connection-test]');
    assert.equal(world.state.askedTests.at(-1).overrides.OPENROUTER_API_KEY, 'synthetic-draft-key', 'the typed key was tested');
    assert.match(world.find('[data-editor-result]').textContent, /^Works/);
    assert.equal(chip(), null, 'the list\'s head is the saved key\'s');
    await pressOn(world.container, '[data-editor-discard]');
    assert.deepEqual([input().value, chip()], [MASK, null], 'the saved key was never tested');
    await pressOn(world.container, '[data-connection-test]');
    assert.match(chip().text, /Works/, 'a Test of the key as saved is its word');
    page.unmount();
});

test('continuing built-in input retires the submitted secret and keeps a later explicit Clear', async (t) => {
    const kind = 'gigachat', world = server(t, { values: { GIGACHAT_CREDENTIALS: 'fixture-auth', GIGACHAT_PASSWORD: 'fixture-password' } });
    const page = await world.mount(keyPath(kind));
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const auth = field('credentials'), pass = field('password');
    // The browser reflects dataset writes in attribute selectors; NodeStub does not.
    const hasAttribute = auth.hasAttribute.bind(auth);
    auth.hasAttribute = (name) => name === 'data-secret-reveal'
        ? Object.hasOwn(auth.dataset, 'secretReveal') : hasAttribute(name);
    auth.value = 'fixture-first-auth';
    await world.container.fire('input', { target: auth });
    const release = holdBuiltinReply(t, world);
    const save = () => pressOn(world.container, '[data-editor-save]');
    await save();
    const clear = pass.closest('.secret-input-row').querySelector('.secret-clear');
    await clear.fire('click', { target: clear });
    await world.container.fire('input', { target: pass }); // the fixture does not bubble the Clear's synthetic input event
    const show = auth.closest('.secret-input-row').querySelector('.secret-toggle');
    await show.fire('click', { target: show });
    const preview = world.find(`#${auth.id}-reveal`);
    assert.deepEqual([auth.hidden, preview.hidden, preview.textContent], [true, false, 'fixture-first-auth']);
    release();
    await settle();
    assert.deepEqual([field('credentials'), auth.value, auth.dataset.appliedValue, auth.hidden, preview.hidden, preview.textContent],
        [auth, '***set***', '***set***', false, true, '']);
    assert.deepEqual([field('password'), pass.value, pass.dataset.forceClear], [pass, '', '1']);
    await save();
    assert.deepEqual(world.posts(), [{ GIGACHAT_CREDENTIALS: 'fixture-first-auth', if_unchanged: { connection_edit: editRevision(kind, 1) } },
        { GIGACHAT_PASSWORD: '', if_unchanged: { connection_edit: editRevision(kind, 2) } }]);
    assert.equal(world.state.values.GIGACHAT_PASSWORD, '');
    page.unmount();
});

test('continuing built-in input uses the persisted binding even for a pin with no effective change', async (t) => {
    const kind = 'minimax', world = server(t, { values: { MINIMAX_REGION: 'global_en', MINIMAX_API_KEY: 'fixture-original' } });
    const page = await world.mount(keyPath(kind));
    const input = world.find('[data-connection-field="region"]');
    const save = () => pressOn(world.container, '[data-editor-save]');
    const release = holdBuiltinReply(t, world, async (reply) => {
        const { connection_edit } = await reply.json();
        world.state.values.MINIMAX_REGION = 'global_en'; // the server canonicalizes an explicit empty region
        return response({ status: 'saved', changes: {}, no_changes: true, connection_edit });
    });
    input.value = '';
    await world.container.fire('input', { target: input });
    await save();
    input.value = 'cn_zh';
    await world.container.fire('input', { target: input });
    release();
    await settle();
    assert.deepEqual([world.find('[data-connection-field="region"]'), input.value, input.dataset.appliedValue], [input, 'cn_zh', 'global_en']);
    await save();
    assert.deepEqual(world.posts(), [{ MINIMAX_REGION: '', if_unchanged: { connection_edit: editRevision(kind, 1) } },
        { MINIMAX_REGION: 'cn_zh', if_unchanged: { connection_edit: editRevision(kind, 2) } }]);
    page.unmount();
});

test('continuing built-in compatible input keeps a newer address and checkbox over the saved consent', async (t) => {
    const kind = 'openai-compatible', base = 'OPENAI_COMPATIBLE_BASE_URL', consent = 'OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED';
    const before = 'http://first.lan/v1', later = 'http://second.lan/v1';
    const world = server(t, { values: { [base]: before, OPENAI_COMPATIBLE_API_KEY: 'fixture-original' } });
    const read = world.state.document;
    world.state.document = () => {
        const doc = read();
        const entry = doc._meta.connections.find((item) => item.id === kind);
        entry.unidentified = { checked: { type: 'unknown' }, admission: world.state.values[consent] === world.state.values[base] ? 'consent' : '' };
        return doc;
    };
    const page = await world.mount(keyPath(kind));
    const address = world.find('[data-connection-field="base_url"]'), box = world.find('[data-connection-consent]');
    const save = () => pressOn(world.container, '[data-editor-save]');
    box.checked = true;
    await world.container.fire('input', { target: box });
    const release = holdBuiltinReply(t, world);
    await save();
    address.value = later;
    await world.container.fire('input', { target: address }); // moving the address unticks the box
    release();
    await settle();
    assert.deepEqual([address.value, address.dataset.appliedValue, box.checked, box.dataset.applied, box.dataset.appliedUrl],
        [later, before, false, '1', before]);
    await save();
    assert.deepEqual(world.posts(), [{ [consent]: before, if_unchanged: { connection_edit: editRevision(kind, 1) } },
        { [base]: later, [consent]: '', if_unchanged: { connection_edit: editRevision(kind, 2) } }]);
    page.unmount();
});

test('a key’s toggle updates in place and keeps the label draft, with or without its read-back', async (t) => {
    for (const failed of [false, true]) await t.test(failed ? 'unavailable read-back' : 'answered read-back', async (t) => {
        const world = server(t);
        const page = await world.mount('accounts/key/openrouter/research-credits');
        const label = world.find('[data-connection-label]');
        label.value = 'New label';
        label.focus();
        await world.container.fire('input', { target: label });
        const real = globalThis.fetch, toggle = world.find('[data-key-toggle]');
        if (failed) globalThis.fetch = (url, init = {}) => (String(url) === '/api/settings' && !init.method && world.posts().length
            ? response({ error: 'Read interrupted' }, 503) : real(url, init));
        await world.container.fire('click', { target: toggle });
        await settle();
        globalThis.fetch = real;
        assert.equal(world.find('[data-key-toggle]'), toggle);
        assert.deepEqual([toggle.textContent, toggle.disabled, toggle.getAttribute('aria-busy')], ['Turn on', false, null]);
        assert.match(world.find('[data-key-lead]').textContent, /It is off/);
        assert.equal(world.find('[data-connection-label]'), label);
        assert.deepEqual([label.value, globalThis.document.activeElement, world.find('[data-editor-discard]').hasAttribute('hidden')], ['New label', label, false]);
        assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS[0], { kind: 'openrouter', name: 'research-credits', label: 'Research credits', api_key: 'sk-or-second', enabled: false });
        await world.container.fire('click', { target: world.find('[data-editor-save]') });
        await settle();
        assert.equal(world.posts().length, 2);
        assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS[0], { kind: 'openrouter', name: 'research-credits', label: 'New label', api_key: 'sk-or-second', enabled: false });
        assert.equal(world.find('[data-editor-discard]').hasAttribute('hidden'), true);
        page.unmount();
    });
});

test('a built-in key draft follows its own switch receipt, never a concurrent credential change', async (t) => {
    for (const change of ['read-back', 'unavailable', 'rotated-before', 'rotated-after']) await t.test(change, async (t) => {
        const world = server(t), kind = 'openrouter';
        const page = await world.mount(keyPath(kind));
        const input = world.find('[data-connection-field="api_key"]');
        input.value = 'fixture-draft-key';
        await world.container.fire('input', { target: input });
        input.focus();
        const real = globalThis.fetch;
        const rotate = () => { world.state.values.OPENROUTER_API_KEY = 'fixture-other-key'; world.state.bindingVersion += 1; };
        if (change === 'rotated-before') rotate();
        globalThis.fetch = async (url, init = {}) => {
            if (String(url) !== '/api/settings') return real(url, init);
            if (init.method === 'POST') {
                const reply = await real(url, init);
                if (change === 'rotated-after' && world.posts().length === 1) rotate();
                return reply;
            }
            if (change === 'unavailable' && world.posts().length === 1) return response({ error: 'Read interrupted' }, 503);
            return real(url, init);
        };
        await pressOn(world.container, '[data-key-toggle]');
        globalThis.fetch = real;
        assert.equal(world.find('[data-key-toggle]').textContent, 'Turn on');
        assert.equal(world.find('[data-connection-field="api_key"]'), input);
        assert.equal(globalThis.document.activeElement, input);
        assert.equal(input.value, 'fixture-draft-key');
        const bound = editRevision(kind, change === 'rotated-before' ? 1 : 1001);
        await pressOn(world.container, '[data-connection-test]');
        assert.equal(world.state.askedTests[0].connection_edit, bound);
        if (change.startsWith('rotated-')) {
            assert.match(world.find('[data-editor-result]').textContent, /^Not tested\..*Discard changes/);
            assert.equal(world.find('[data-editor-save]').disabled, true);
            assert.equal(world.state.values.OPENROUTER_API_KEY, 'fixture-other-key');
        } else {
            await pressOn(world.container, '[data-editor-save]');
            assert.deepEqual(world.posts()[1], { OPENROUTER_API_KEY: 'fixture-draft-key', if_unchanged: { connection_edit: bound } });
            assert.equal(world.state.values.OUROBOROS_CONNECTIONS.at(-1).enabled, false);
            assert.equal(page.unsaved(), false);
        }
        page.unmount();
    });
});

test('a key’s Save receipt cannot attach later typing to another device’s newer row', async (t) => {
    const world = server(t);
    const page = await world.mount('accounts/key/openrouter/research-credits');
    const label = world.find('[data-connection-label]');
    const type = async (value) => { label.value = value; await world.container.fire('input', { target: label }); };
    const press = (selector) => world.container.fire('click', { target: world.find(selector) });
    const real = globalThis.fetch;
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    t.after(() => release());
    globalThis.fetch = async (url, init = {}) => {
        const result = await real(url, init);
        if (String(url) === '/api/settings' && init.method === 'POST') await gate;
        return result;
    };
    await type('First');
    await press('[data-editor-save]');
    await settle();
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].label, 'First');
    await type('Second');
    world.state.values.OUROBOROS_CONNECTIONS[0].label = 'Another device';
    world.state.revision += 1;
    release();
    await settle();
    globalThis.fetch = real;
    assert.equal(world.find('[data-connection-label]'), label);
    assert.equal(label.value, 'Second');
    assert.match(world.find('[data-editor-result]').textContent, /Discard changes to read it/);
    await press('[data-editor-save]');
    assert.equal(world.posts().length, 1, 'another device’s newer row was not a basis for the draft');
    await press('[data-editor-discard]');
    await settle();
    assert.equal(world.find('[data-connection-label]').value, 'Another device');
    assert.equal(page.unsaved(), false);
    page.unmount();
});

test('a label-only GigaChat edit keeps the boolean spelling of its TLS option', async (t) => {
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [
        { kind: 'gigachat', name: 'giga', label: 'Giga', credentials: MASK, verify_ssl_certs: false },
    ] } });
    const page = await world.mount('accounts/key/gigachat/giga');
    const input = world.find('[data-connection-label]');
    input.value = 'Research';
    await world.container.fire('input', { target: input });
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    const [saved] = world.posts().at(-1).OUROBOROS_CONNECTIONS;
    assert.deepEqual(saved, { kind: 'gigachat', name: 'giga', label: 'Research', credentials: MASK, verify_ssl_certs: false });
    page.unmount();
});

const TIMED_OUT = [{ saved: null, error: 'The save did not answer in time.' }, 504];
/** The next settings write lands, then its answer is lost: the server holds the new value and answers 504. */
function landsThenTimesOut() {
    const real = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        if ((init.method || 'GET') !== 'POST' || String(url) !== '/api/settings') return real(url, init);
        globalThis.fetch = real;
        await real(url, init);
        return response(...TIMED_OUT);
    };
}

test('a key\'s write whose outcome is unknown is judged by what a read shows, field by field; the typed draft stays until then', async (t) => {
    const LAB = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'https://old.example/v1', api_key: 'sk-lab' };
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [LAB] } });
    const page = await world.mount(keyPath('openai-compatible', 'lab'));
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const said = () => world.find('[data-editor-result]').textContent;
    const save = async () => { await world.container.fire('click', { target: world.find('[data-editor-save]') }); await settle(); };
    assert.equal(field('base_url').value, 'https://old.example/v1');
    field('base_url').value = 'https://new.example/v1';
    await world.container.fire('input', { target: field('base_url') });
    // Not landed: the read shows the old entry. The typed address stays and nothing says Saved.
    world.state.refuse = TIMED_OUT;
    await save();
    assert.equal(world.posts().length, 1);
    assert.equal(said(), 'Not confirmed yet');
    assert.equal(field('base_url').value, 'https://new.example/v1', 'the typed address stays');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].base_url, 'https://old.example/v1');
    // Landed: the read shows the new entry, with the kept secret's mask as sent, so it is saved.
    landsThenTimesOut();
    await save();
    assert.equal(world.posts().length, 2);
    assert.equal(said(), 'Saved · applies from the next model call');
    assert.equal(field('base_url').value, 'https://new.example/v1');
    // A new secret in the entry: the read can only show its mask, so a lost answer stays unknown and the draft stays.
    field('api_key').value = 'sk-lab-2';
    await world.container.fire('input', { target: field('api_key') });
    landsThenTimesOut();
    await save();
    assert.equal(said(), 'Not confirmed yet');
    assert.equal(field('api_key').value, 'sk-lab-2');
    page.unmount();
});

test('a compatible key\'s consent is its own box: it stores the address shown, a new address clears it, Test checks the draft', async (t) => {
    const LAB = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', api_key: 'sk-lab' };
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [LAB] } });
    world.state.unidentified = { checked: { type: 'unknown', observed_at: '2026-11-19T10:00:00Z' } };
    await world.mount(keyPath('openai-compatible', 'lab'));
    const box = () => world.find('[data-connection-consent]');
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const press = async (selector) => { await world.container.fire('click', { target: world.find(selector) }); await settle(); };
    const tick = async (on) => { box().checked = on; await world.container.fire('input', { target: box() }); };
    const stored = () => world.state.values.OUROBOROS_CONNECTIONS[0].continue_unconfirmed;
    assert.equal(box().checked, false);
    assert.match(world.container.textContent, /Continue via the compatible API without confirmation that history is preserved/);
    assert.match(world.find('[data-connection-unidentified]').textContent, /^Server type not confirmed at the last recorded check.*A request goes to one only with your consent\.$/);
    // Ticked and not saved: Test checks what a save would allow, and nothing is stored.
    await tick(true);
    await press('[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai-compatible', connection: 'lab', connection_edit: editRevision('openai-compatible@lab'), overrides: { continue_unconfirmed: 'http://lab.lan/v1' } });
    assert.equal(stored(), undefined);
    await press('[data-editor-save]');
    assert.equal(stored(), 'http://lab.lan/v1', 'the consent names the address shown');
    assert.equal(box().checked, true, 'read back, it stands');
    assert.match(world.find('[data-connection-unidentified]').textContent, /may shorten a long conversation without saying so\.$/, 'the ticked box says the rest');
    // Another address typed: the consent was not given for it, and saving so withdraws it.
    field('base_url').value = 'http://other.lan/v1';
    await world.container.fire('input', { target: field('base_url') });
    assert.equal(box().checked, false, 'a new address asks again');
    await press('[data-editor-save]');
    assert.deepEqual([world.state.values.OUROBOROS_CONNECTIONS[0].base_url, stored()], ['http://other.lan/v1', ''], 'no consent is left behind');
    await tick(true);
    await press('[data-editor-save]');
    assert.deepEqual([world.state.values.OUROBOROS_CONNECTIONS[0].base_url, stored()], ['http://other.lan/v1', 'http://other.lan/v1']);
    // Revoked by clearing the box.
    await tick(false);
    await press('[data-editor-save]');
    assert.equal(stored(), '');
    assert.equal(box().checked, false);
    // Only the kind whose server can be a private one of unknown program has such a box.
    assert.deepEqual(PROVIDER_CARDS.filter((card) => card.consent).map((card) => card.kind), ['openai-compatible']);
});

test('the consent box is offered only where a consent can matter', async (t) => {
    const LAB = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', api_key: 'sk-lab' };
    const page = async (unidentified, row = LAB) => {
        const world = server(t, { values: { OUROBOROS_CONNECTIONS: [row] } });
        world.state.unidentified = unidentified;
        await world.mount(keyPath('openai-compatible', 'lab'));
        return world;
    };
    const offered = (world) => !world.find('.accounts-key-consent').hidden;
    const seen = { type: 'ollama', version: '0.40.16', observed_at: '2026-11-19T10:00:00Z' };
    // A private server that named no program, at its last check or before any.
    assert.equal(offered(await page({ checked: { type: 'unknown' } })), true);
    assert.equal(offered(await page({})), true);
    // An identified server and an address where Ollama was seen: no consent changes what they send.
    assert.equal(offered(await page({ checked: { type: 'llama.cpp' } })), false);
    assert.equal(offered(await page({ ollama: seen })), false);
    // A public address keeps no such fact, and typing another offers nothing: the page cannot tell a private server from a
    // public one, so only a Test that was refused for want of the consent (or a consent that stands) opens the box.
    const open = await page(null);
    assert.equal(offered(open), false);
    const address = open.find('[data-connection-field="base_url"]');
    address.value = 'http://127.0.0.1:8000/v1';
    await open.container.fire('input', { target: address });
    assert.equal(offered(open), false);
    // A consent that stands stays shown even where it decides nothing, so that it can be withdrawn.
    const held = await page({ ollama: seen }, { ...LAB, continue_unconfirmed: LAB.base_url });
    assert.deepEqual([offered(held), held.find('[data-connection-consent]').checked], [true, true]);
    // A key with no address yet offers none either: its first Test says whether the server needs one.
    const empty = server(t);
    await empty.mount(keyPath('openai-compatible'));
    assert.equal(offered(empty), false);
});


/** A compatible key's page and what it needs to be driven: the box, the note, the Test and its line. */
async function compatiblePage(t, { unidentified, row = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', api_key: 'sk-lab' } } = {}) {
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [row] } });
    world.state.unidentified = unidentified;
    const mounted = await world.mount(keyPath('openai-compatible', 'lab'));
    const press = async (selector) => { await world.container.fire('click', { target: world.find(selector) }); await settle(); };
    const type = async (name, value) => { const input = world.find(`[data-connection-field="${name}"]`); input.value = value; await world.container.fire('input', { target: input }); };
    const tick = async (on) => { world.find('[data-connection-consent]').checked = on; await world.container.fire('input', { target: world.find('[data-connection-consent]') }); };
    const view = () => ({ offered: !world.find('.accounts-key-consent').hidden, why: world.find('.accounts-key-consent').dataset.consentOffer,
        ticked: world.find('[data-connection-consent]').checked, note: world.find('[data-connection-unidentified]'),
        line: world.find('[data-editor-result]') });
    return { world, press, type, tick, view, mounted };
}
const REFUSAL = (code, error) => ({ ok: false, code, error });
const NO_PROGRAM = 'The server at http://lab.lan does not show which program it runs, so Ouroboros cannot confirm that it keeps the whole history; nothing was sent.';

test('Ollama Test works twice across reopening: the seen address warns about a future refusal, not either Test', async (t) => {
    const { world, press, view, mounted } = await compatiblePage(t, { unidentified: {} });
    world.state.testAnswer = () => {
        // Test can record an address sighting, without recording a check for the key or changing its settings.
        world.state.unidentified = { ollama: { type: 'ollama', version: '0.40.16', observed_at: '2026-11-19T10:00:00Z' } };
        return { ok: true };
    };
    await press('[data-connection-test]');
    assert.equal(view().line.textContent, 'Works');
    mounted.unmount();
    await world.mount(keyPath('openai-compatible', 'lab'));
    const reopened = view().note.textContent;
    assert.deepEqual([view().note.hidden, view().note.dataset.serverState, view().offered], [false, 'held', false]);
    await press('[data-connection-test]');
    assert.deepEqual([view().line.textContent, view().note.textContent, view().offered], ['Works', reopened, false]);
    assert.equal(world.state.askedTests.length, 2);
    assert.equal(world.posts().length, 0);
});

test('a Test that is refused for want of the consent opens its box unticked, even where the saved key knew a program; Test and Save then carry it', async (t) => {
    // The key was identified at its last check; now the server names nothing.
    const page = await compatiblePage(t, { unidentified: { checked: { type: 'llama.cpp', observed_at: '2026-11-18T10:00:00Z' } } });
    const { world, press, tick, view } = page;
    assert.deepEqual([view().offered, view().note.dataset.serverState], [false, 'identified'], 'a named program needs no consent, so no box yet');
    world.state.testAnswer = () => REFUSAL('ollama_guard_consent', NO_PROGRAM);
    await press('[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai-compatible', connection: 'lab', connection_edit: editRevision('openai-compatible@lab'), overrides: {} }, 'a Test of an untouched form sends nothing of the consent');
    assert.deepEqual([view().offered, view().why, view().ticked], [true, 'test', false], 'actionable and unticked');
    assert.equal(view().line.textContent, `Not ready — ${NO_PROGRAM}`);
    assert.deepEqual([view().line.dataset.tone, view().line.dataset.testCode], ['warn', 'ollama_guard_consent']);
    // Ticking is an edit of the form: the answer to the old request goes, the box stays where the owner put the cursor.
    await tick(true);
    assert.deepEqual([view().offered, view().ticked, view().line.textContent, view().line.dataset.testCode], [true, true, '', undefined]);
    world.state.testAnswer = () => ({ ok: true, caution: 'Server type not confirmed: Ouroboros cannot tell whether it keeps the whole history.' });
    await press('[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai-compatible', connection: 'lab', connection_edit: editRevision('openai-compatible@lab'), overrides: { continue_unconfirmed: 'http://lab.lan/v1' } },
        'the Test checks what a save would allow');
    assert.equal(view().line.dataset.tone, 'warn', 'a pass on a server that named no program is a warning');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].continue_unconfirmed, undefined, 'a Test saves no consent');
    assert.equal(world.posts().length, 0, 'nor anything else');
    await tick(false);
    assert.equal(view().offered, true, 'unticked again it is still there: the control that was asked for does not leave');
    await tick(true);
    await press('[data-editor-save]');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].continue_unconfirmed, 'http://lab.lan/v1');
});

test('a hold or an old Ollama found by a Test is told in the server\'s words and offers no consent; the head says it short', async (t) => {
    for (const [code, error, chip] of [['ollama_guard_held', 'Ollama was seen at http://lab.lan before, but this connection\'s program was not identified for this request, so nothing was sent.', 'Ollama was seen at this address'],
        ['ollama_guard_unavailable', 'Ollama 0.12.5 can silently truncate history. Upgrade to 0.12.6 or later.', 'Ollama needs an update']]) {
        const { world, press, view } = await compatiblePage(t, { unidentified: { admission: '', checked: { type: 'unknown', observed_at: '2026-11-18T10:00:00Z' } } });
        assert.deepEqual([view().offered, view().why], [true, 'facts'], 'before the Test, the saved facts offer it');
        world.state.testAnswer = () => REFUSAL(code, error);
        await press('[data-connection-test]');
        assert.deepEqual([view().offered, view().line.textContent, view().line.dataset.tone, view().line.dataset.testCode], [false, `Not ready — ${error}`, 'warn', code], code);
        const head = keyHeads(await readSettings()).keys.find((key) => key.id === 'openai-compatible@lab');
        assert.deepEqual(head.chip, { text: chip, tone: 'warn' }, 'a long sentence is no chip');
    }
});

test('a held address shows no box to open it, and a consent that stands is shown only to be withdrawn', async (t) => {
    const seen = { type: 'ollama', version: '0.40.16', observed_at: '2026-11-19T10:00:00Z' };
    const { world, press, tick, view } = await compatiblePage(t, { unidentified: { ollama: seen, checked: { type: 'unknown', observed_at: '2026-11-19T10:00:00Z' } },
        row: { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', api_key: 'sk-lab', continue_unconfirmed: 'http://lab.lan/v1' } });
    assert.deepEqual([view().offered, view().why, view().ticked, view().note.dataset.serverState, view().note.dataset.admission], [true, 'ticked', true, 'held', 'consent']);
    assert.doesNotMatch(view().note.textContent, /consent/, 'the hold says nothing a consent could change');
    await tick(false);
    await press('[data-editor-save]');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].continue_unconfirmed, '', 'withdrawn');
    assert.deepEqual([view().offered, view().ticked], [false, false], 'withdrawn and held: nothing to offer');
});

test('a draft whose address is not the saved one leaves the saved facts out, starts unticked and carries no old answer', async (t) => {
    const LAB = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', api_key: 'sk-lab', continue_unconfirmed: 'http://lab.lan/v1' };
    const { world, press, type, view } = await compatiblePage(t, { row: LAB, unidentified: { checked: { type: 'unknown', observed_at: '2026-11-19T10:00:00Z' } } });
    assert.deepEqual([view().note.dataset.serverState, view().note.dataset.admission, view().ticked], ['unconfirmed', 'consent', true]);
    world.state.testAnswer = () => REFUSAL('ollama_guard_consent', NO_PROGRAM);
    await type('base_url', 'http://other.lan/v1');
    assert.deepEqual([view().note.dataset.serverState, view().note.dataset.admission, view().ticked, view().offered], ['draft', undefined, false, false],
        'the earlier note is labelled as of the saved address; the consent was not given for this one');
    const draft = "Server details for the saved address don't apply here.";
    assert.equal(view().note.textContent, draft);
    await press('[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1).overrides, { base_url: 'http://other.lan/v1', continue_unconfirmed: '' }, 'the draft is tested without the consent the saved address had');
    assert.deepEqual([view().offered, view().why, view().ticked], [true, 'test', false]);
    assert.equal(keyHeads(await readSettings()).keys.find((key) => key.id === 'openai-compatible@lab').chip, null, 'a Test of another address is not the saved key\'s word');
    // Another address typed: what the Test found at the last is gone, and so is the offer.
    await type('base_url', 'https://api.example.com/v1');
    assert.deepEqual([view().offered, view().line.dataset.testCode], [false, undefined]);
    await type('api_key', 'sk-other-test');
    world.state.testAnswer = () => ({ ok: true });
    await press('[data-connection-test]');
    assert.deepEqual([view().line.textContent, view().note.textContent], ['Works', draft]);
    // The saved address typed back: its facts and its consent stand again.
    await type('base_url', 'http://lab.lan/v1');
    assert.deepEqual([view().note.dataset.serverState, view().ticked, view().offered], ['unconfirmed', true, true]);
    assert.equal(world.posts().length, 0, 'none of it was saved');
});

test('Default and named keys, fresh or saved, start without a consent and say nothing until something asks', async (t) => {
    const world = server(t, { values: { OPENAI_COMPATIBLE_BASE_URL: 'http://lab.lan/v1', OPENAI_COMPATIBLE_API_KEY: 'sk-lab' } });
    for (const path of [keyPath('openai-compatible'), 'accounts/key/new']) {
        await world.mount(path);
        if (path.endsWith('/new')) {  // the provider is chosen first
            Object.assign(world.find('[data-key-kind]'), { value: 'openai-compatible' });
            await world.container.fire('change', { target: world.find('[data-key-kind]') });
        }
        assert.equal(world.find('[data-connection-consent]').checked, false, path);
        assert.equal(world.find('.accounts-key-consent').hidden, true, path);
        assert.equal(world.find('[data-connection-unidentified]').hidden, true, path);
    }
});

/** The document of `world` with its built-in compatible key saved, its server's `facts`, and what a managed deployment's checker reads. */
function builtinCompatible(world, { facts, checker } = {}) {
    const read = world.state.document;
    world.state.document = () => {
        const document = read();
        Object.assign(document._meta.connections.find((row) => row.id === 'openai-compatible'), { configured: true, source: 'settings', ...(facts ? { unidentified: facts } : {}) });
        if (checker) document._meta.policy_state = { deployment: { checker } };
        return document;
    };
}

test('how long Ollama keeps the model loaded is asked only of a key whose server is Ollama; the choice is tested as shown, saved and read back', async (t) => {
    const OLLAMA = { type: 'ollama', version: '0.40.16', observed_at: '2026-11-19T10:00:00Z' };
    const keep = (world) => world.find('[data-connection-field="ollama_keep_alive"]');
    const offered = (world) => !keep(world).closest('.form-field').hidden;
    // The key's own last check found Ollama, or none named a program and Ollama was seen at its address: its requests go
    // to Ollama's own API or nowhere. Another program's, an unnamed and a public server's go elsewhere.
    for (const [facts, shown] of [[{ checked: OLLAMA }, true], [{ ollama: OLLAMA }, true], [{ ollama: OLLAMA, checked: { type: 'unknown' } }, true],
        [{ ollama: OLLAMA, checked: { type: 'llama.cpp' } }, false], [{ checked: { type: 'LM Studio' } }, false], [{ checked: { type: 'unknown' } }, false], [{}, false], [null, false]]) {
        assert.equal(offered((await compatiblePage(t, { unidentified: facts })).world), shown, JSON.stringify(facts));
    }

    const { world, press, type } = await compatiblePage(t, { unidentified: { checked: OLLAMA } });
    const stored = () => world.state.values.OUROBOROS_CONNECTIONS[0].ollama_keep_alive;
    assert.deepEqual(keep(world).querySelectorAll('option').map((option) => option.getAttribute('value')), ['', '15m', '30m']);
    assert.equal(keep(world).value, '', 'nothing is chosen for the owner');
    await type('ollama_keep_alive', '30m');
    await press('[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai-compatible', connection: 'lab', connection_edit: editRevision('openai-compatible@lab'), overrides: { ollama_keep_alive: '30m' } });
    assert.equal(stored(), undefined, 'a Test saves nothing of the form');
    await press('[data-editor-save]');
    assert.deepEqual([stored(), keep(world).value, offered(world)], ['30m', '30m', true]);
    await type('ollama_keep_alive', '');
    await press('[data-editor-save]');
    assert.deepEqual([stored(), keep(world).value], [undefined, ''], 'given back to the server, and the row keeps no word of it');
    await type('base_url', 'http://other.lan/v1');
    assert.equal(offered(world), false, 'what was read at the saved address says nothing of another');

    // A stored word that is none of the options shows as nothing chosen, which is how the send reads it.
    const other = await compatiblePage(t, { unidentified: { checked: OLLAMA },
        row: { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', api_key: 'sk-lab', ollama_keep_alive: '45m' } });
    assert.equal(keep(other.world).value, '');

    // The built-in key writes its flat setting; one the organization's checker sends through shows it and changes nothing.
    for (const checker of [null, { connections: ['openai-compatible'], fields: ['OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE'] }]) {
        const builtin = server(t, { values: { OPENAI_COMPATIBLE_BASE_URL: 'http://lab.lan/v1', OPENAI_COMPATIBLE_API_KEY: 'sk-lab', OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE: '15m' } });
        builtinCompatible(builtin, { facts: { checked: OLLAMA }, checker });
        await builtin.mount(keyPath('openai-compatible'));
        assert.deepEqual([offered(builtin), keep(builtin).value, Boolean(keep(builtin).disabled)], [true, '15m', Boolean(checker)]);
        if (checker) continue;
        keep(builtin).value = '30m';
        await builtin.container.fire('input', { target: keep(builtin) });
        await builtin.container.fire('click', { target: builtin.find('[data-editor-save]') });
        await settle();
        assert.deepEqual(builtin.posts(), [{ OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE: '30m', if_unchanged: { connection_edit: editRevision('openai-compatible') } }]);
    }
});

test('Remove on the built-in compatible key clears its address, key, loaded time and consent; a consent the organization\'s checker reads stays', async (t) => {
    const saved = { OPENAI_COMPATIBLE_BASE_URL: 'http://lab.lan/v1', OPENAI_COMPATIBLE_API_KEY: 'sk-lab', OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE: '30m',
        OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED: 'http://lab.lan/v1' };
    for (const [checker, cleared] of [[null, Object.keys(saved)], [{ fields: ['OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED'] }, Object.keys(saved).slice(0, 3)]]) {
        const world = server(t, { values: { ...saved } });
        builtinCompatible(world, { checker });
        const page = await world.mount(keyPath('openai-compatible'));
        await world.container.fire('click', { target: world.find('[data-editor-remove]') });
        await settle();
        assert.deepEqual(world.posts().at(-1), { ...Object.fromEntries(cleared.map((key) => [key, ''])),
            if_unchanged: { connection_edit: editRevision('openai-compatible') } }, JSON.stringify(checker));
        assert.deepEqual(world.opened, ['accounts'], 'and the page returns to the list');
        page.unmount();
    }
});

test('a key\'s switch whose outcome is unknown is not called saved until a read shows it', async (t) => {
    const world = server(t);
    world.state.refuse = TIMED_OUT;
    const lost = await setKeyEnabled({ kind: 'openrouter', name: 'research-credits' }, false);
    assert.equal(lost.state, 'unknown');
    assert.equal(editorLine(lost).text, 'Not confirmed yet');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, undefined);
    landsThenTimesOut();
    assert.equal((await setKeyEnabled({ kind: 'openrouter', name: 'research-credits' }, false)).state, 'saved');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS[0].enabled, false);
});

test('a new key needs its name; saved, it takes a stored name from it and the list says so', async (t) => {
    const world = server(t);
    const page = await world.mount('accounts/key/new');
    // Every provider kind, and QwenCloud, Kimi and Hopscotch right after OpenAI Compatible, the kind their keys are saved as.
    assert.deepEqual(world.find('[data-key-kind]').children.map((option) => option.attrs.value),
        PROVIDER_CARDS.flatMap((card) => [card.kind, ...(card.kind === 'openai-compatible' ? ['qwencloud', 'kimi', 'hopscotch'] : [])]), 'the provider is chosen first');
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.equal(world.posts().length, 0);
    assert.equal(world.find('[data-editor-result]').textContent, 'Not saved. OpenRouter: name the new key.');
    world.find('[data-connection-label]').value = 'Research credits';
    world.find('[data-connection-field="api_key"]').value = 'sk-or-third';
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.equal(world.posts().length, 0, 'a name another key of the provider has is refused here');
    assert.match(world.find('[data-editor-result]').textContent, /two keys are named Research credits/);
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    const twin = [...pendingMisses(), ...overlaid(() => `<p>${world.find('[data-editor-result]').textContent}</p>`).asked];
    assert.ok(twin.includes('Not saved. OpenRouter: two keys are named {name}. Give each its own name.') && !twin.some((key) => /Research/.test(key)), 'a key\'s name is a value of the sentence');
    world.find('[data-connection-label]').value = 'Night batch';
    await world.container.fire('click', { target: world.find('[data-editor-save]') });
    await settle();
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS.at(-1), { kind: 'openrouter', name: 'night-batch', label: 'Night batch', api_key: 'sk-or-third' });
    assert.deepEqual(world.opened, ['accounts']);
    assert.ok(pendingMisses().includes('Added {provider} · {name}.') && !pendingMisses().some((key) => /Night/.test(key)));
    page.unmount();
});

test('QwenCloud on Add key fills an unsaved OpenAI Compatible draft, sends nothing until its region address and key are there, and saves one row with its profile', async (t) => {
    const world = server(t);
    const before = structuredClone(world.state.values);
    const page = await world.mount('accounts/key/new');
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const press = async (selector) => { await world.container.fire('click', { target: world.find(selector) }); await settle(); };
    const type = async (name, text) => { field(name).value = text; await world.container.fire('input', { target: field(name) }); };
    Object.assign(world.find('[data-key-kind]'), { value: 'qwencloud' });
    await world.container.fire('change', { target: world.find('[data-key-kind]') });
    assert.equal(world.find('[data-key-kind]').querySelector('[selected]')?.attrs.value, 'qwencloud', 'the choice stays shown');
    assert.deepEqual([world.find('[data-connection-label]').value, field('base_url').value, field('api_key').value],
        ['QwenCloud', 'https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1', ''], 'the draft is filled, the key left to the owner');
    for (const said of ['cn-beijing', 'us-east-1', 'same region', 'Token Plan', 'QwenCloud regions']) {
        assert.ok(world.find('[data-qwencloud-note]').textContent.includes(said), said);
    }
    // One step about the model, beside Test; the regional note does not repeat it.
    assert.match(world.container.textContent, /Before Test, save this key and enter its model ID, such as .*for a role in Settings › Models: QwenCloud publishes no model list/);
    assert.doesNotMatch(world.find('[data-qwencloud-note]').textContent, /model/i);
    assert.doesNotMatch(world.container.textContent, /OpenCode Go/, 'the generic compatible note gives way to QwenCloud\'s');
    assert.equal(world.calls.filter((call) => call.method === 'POST').length, 0, 'choosing writes and sends nothing');
    // No key: neither Test nor Save sends anything; QwenCloud has no keyless use.
    await press('[data-connection-test]');
    await press('[data-editor-save]');
    assert.deepEqual([world.state.askedTests.length, world.posts().length], [0, 0]);
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved\. QwenCloud: enter the API key, created in the same region/);
    assert.equal(field('api_key').attrs['aria-invalid'], 'true');
    // A key with an address that is no listed pay-as-you-go region (Token Plan's, a plain HTTP one, another host) is refused too.
    await type('api_key', 'sk-qwen-synthetic');
    for (const url of ['https://token-plan.maas.qwencloudapi.com/compatible-mode/v1', 'http://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1',
        'https://qwen.example/compatible-mode/v1', 'https://eu-central-1.maas.qwencloudapi.com/v1', 'not a url']) {
        await type('base_url', url);
        await press('[data-connection-test]');
        assert.match(world.find('[data-editor-result]').textContent, /^Not tested\. QwenCloud: enter a pay-as-you-go Base URL/, url);
    }
    assert.deepEqual([world.state.askedTests.length, world.posts().length], [0, 0]);
    // Another listed region, typed loosely: its Test goes as a QwenCloud draft, and a refused key gets the region hint.
    await type('base_url', ' HTTPS://EU-CENTRAL-1.maas.qwencloudapi.com/compatible-mode/v1/ ');
    world.state.testAnswer = () => ({ ok: false, error: 'Invalid key' });
    await press('[data-connection-test]');
    assert.deepEqual(world.state.askedTests, [{ provider_id: 'openai-compatible', connection: 'qwencloud',
        draft_only: true, overrides: { base_url: 'HTTPS://EU-CENTRAL-1.maas.qwencloudapi.com/compatible-mode/v1/', api_key: 'sk-qwen-synthetic', profile: 'qwencloud' } }]);
    assert.equal(world.find('[data-editor-result]').textContent,
        'Not ready — Invalid key. A QwenCloud key works only in the region it was created in: check that the Base URL names that region.');
    await press('[data-editor-save]');
    assert.deepEqual(world.posts().map(Object.keys), [['OUROBOROS_CONNECTIONS', 'if_unchanged']], 'one write of the list, nothing else');
    assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS, [...before.OUROBOROS_CONNECTIONS, { kind: 'openai-compatible', name: 'qwencloud',
        label: 'QwenCloud', base_url: 'https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1', api_key: 'sk-qwen-synthetic', profile: 'qwencloud' }],
    'one row added, at its endpoint\'s one spelling (the server\'s canonical_row); the existing ones as they were');
    const { OUROBOROS_CONNECTIONS: _rows, ...rest } = world.state.values;
    const { OUROBOROS_CONNECTIONS: _old, ...restBefore } = before;
    assert.deepEqual(rest, restBefore, 'no default, flat key or role changes');
    assert.deepEqual(world.opened, ['accounts']);
    page.unmount();
    // The saved key's own page keeps QwenCloud's words because of its profile.
    const saved = await world.mount(keyPath('openai-compatible', 'qwencloud'));
    assert.equal(world.find('[data-key-kind]'), null);
    assert.match(world.find('[data-qwencloud-note]').textContent, /same region/);
    saved.unmount();
    // A plain compatible key, a local keyless server included, is no QwenCloud: no profile, no QwenCloud check or words.
    const local = await world.mount('accounts/key/new');
    Object.assign(world.find('[data-key-kind]'), { value: 'openai-compatible' });
    await world.container.fire('change', { target: world.find('[data-key-kind]') });
    world.find('[data-connection-label]').value = 'Lab';
    await type('base_url', 'http://127.0.0.1:8080/v1');
    world.state.testAnswer = () => ({ ok: false, error: 'Invalid key' });
    await press('[data-connection-test]');
    assert.equal(world.find('[data-editor-result]').textContent, 'Not ready — Invalid key');
    assert.equal(world.find('[data-qwencloud-note]'), null);
    await press('[data-editor-save]');
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS.at(-1), { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://127.0.0.1:8080/v1' });
    local.unmount();
    // QwenCloud's address typed into a plain compatible key marks nothing: it saves as typed, with no key, as before.
    const typedHere = await world.mount('accounts/key/new');
    Object.assign(world.find('[data-key-kind]'), { value: 'openai-compatible' });
    await world.container.fire('change', { target: world.find('[data-key-kind]') });
    world.find('[data-connection-label]').value = 'Typed';
    await type('base_url', 'https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1');
    assert.equal(world.find('[data-qwencloud-note]'), null);
    await press('[data-editor-save]');
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS.at(-1),
        { kind: 'openai-compatible', name: 'typed', label: 'Typed', base_url: 'https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1' });
    typedHere.unmount();
});

test('the page knows QwenCloud by the one exact spelling set the server does (fixtures/qwencloud_urls.json)', () => {
    const cases = JSON.parse(readFileSync(new URL('./fixtures/qwencloud_urls.json', import.meta.url), 'utf8'));
    assert.deepEqual(cases.accepted.filter((url) => !isQwenCloudUrl(url)), []);
    assert.deepEqual(cases.rejected.filter((url) => isQwenCloudUrl(url)), []);
    // A key without the profile is never held as QwenCloud's, whatever its address: it moves with its kept key.
    for (const url of [...cases.accepted, ...cases.rejected]) {
        assert.equal(qwenCloudDraftProblem({ kept: true, before: 'https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1', after: url }), null, url);
    }
    // One endpoint identity on both sides (compatible_profiles.key_move_profile): a QwenCloud key's kept key stays at its endpoint.
    for (const [before, after, moves] of cases.key_moves) {
        const apiKey = 'sk-q...saved';  // the masked stored key the field shows
        assert.equal(qwenCloudDraftProblem({ profile: true, kept: true, before, after, apiKey }) !== null, moves, `${before} -> ${after}`);
        assert.equal(qwenCloudDraftProblem({ profile: true, kept: false, before, after, apiKey: 'sk-qwen-typed' }), null, 'a fresh key goes where it is typed');
    }
});

test('a saved QwenCloud key moves to another address only with its key typed again; a key without the profile moves as before', async (t) => {
    const singapore = 'https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1';
    const frankfurt = 'https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1';
    const rows = [{ kind: 'openai-compatible', name: 'qwencloud', label: 'QwenCloud', base_url: singapore, api_key: 'sk-qwen-saved', profile: 'qwencloud' },
        { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://127.0.0.1:8080/v1' },
        { kind: 'openai-compatible', name: 'manual', label: 'Manual', base_url: singapore, api_key: 'sk-manual-saved' }];
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: rows } });
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const press = async (selector) => { await world.container.fire('click', { target: world.find(selector) }); await settle(); };
    const type = async (name, text) => { field(name).value = text; await world.container.fire('input', { target: field(name) }); };
    const page = await world.mount(keyPath('openai-compatible', 'qwencloud'));
    // Another region with the saved key kept: the kept key would follow the address on Save, so nothing goes.
    await type('base_url', frankfurt);
    await press('[data-editor-save]');
    assert.equal(world.posts().length, 0);
    assert.equal(world.find('[data-editor-result]').textContent,
        'Not saved. QwenCloud: a key works only in the region it was created in. Enter the key for the new Base URL.');
    assert.equal(field('api_key').attrs['aria-invalid'], 'true');
    await press('[data-connection-test]');
    assert.deepEqual([world.state.askedTests.length, world.posts().length], [0, 0], 'Test of the moved draft is held as well');
    // Another host is no address a QwenCloud key may have.
    await type('base_url', 'https://elsewhere.example/v1');
    await press('[data-editor-save]');
    assert.equal(world.posts().length, 0);
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved\. QwenCloud: enter a pay-as-you-go Base URL/);
    // The address as saved, or the new region with its own key typed: Save goes.
    await type('base_url', frankfurt);
    await type('api_key', 'sk-qwen-frankfurt');
    await press('[data-editor-save]');
    assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS, [{ ...rows[0], base_url: frankfurt, api_key: 'sk-qwen-frankfurt' }, rows[1], rows[2]]);
    page.unmount();
    // Without a chosen model the server sends nothing and says what to choose (gateway QWENCLOUD_NO_MODEL); no hint is added.
    const again = await world.mount(keyPath('openai-compatible', 'qwencloud'));
    const unchosen = 'No model chosen: QwenCloud publishes no model list. In Models, choose this key and enter a model ID such as qwen3.8-flash, then Test again';
    world.state.testAnswer = () => ({ ok: false, error: unchosen });
    await press('[data-connection-test]');
    assert.equal(world.find('[data-editor-result]').textContent, `Not ready — ${unchosen}`);
    again.unmount();
    // Token Plan's host is another product: a key there is a plain compatible key, moving freely, with no QwenCloud words.
    const plan = await world.mount(keyPath('openai-compatible', 'lab'));
    await type('base_url', 'https://token-plan.maas.qwencloudapi.com/compatible-mode/v1');
    assert.equal(world.find('[data-qwencloud-note]'), null);
    await press('[data-editor-save]');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS.find((row) => row.name === 'lab').base_url, 'https://token-plan.maas.qwencloudapi.com/compatible-mode/v1');
    plan.unmount();
    // A key typed at QwenCloud's address without the profile moves with its kept key and says nothing of QwenCloud.
    const manual = await world.mount(keyPath('openai-compatible', 'manual'));
    assert.equal(world.find('[data-qwencloud-note]'), null);
    await type('base_url', frankfurt);
    await press('[data-editor-save]');
    assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS.at(-1), { ...rows[2], base_url: frankfurt });
    manual.unmount();
    // A key saved without one (a local server) changes its address as it always did.
    const lab = await world.mount(keyPath('openai-compatible', 'lab'));
    await type('base_url', 'http://127.0.0.1:9090/v1');
    await press('[data-editor-save]');
    assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS.find((row) => row.name === 'lab'), { ...rows[1], base_url: 'http://127.0.0.1:9090/v1' });
    lab.unmount();
});

test('a key\'s label, a skill\'s name and the engine\'s reason are never asked of the translator; the words around them are', async (t) => {
    const world = server(t, { skills: [{ name: 'quill-notes', grants: { requested_keys: ['SLACK_BOT_TOKEN'] } }], values: { OUROBOROS_CONNECTIONS: [
        { kind: 'openrouter', name: 'quill', label: 'Quill', api_key: 'sk-or-second' }, { kind: 'openrouter', name: 'other', label: 'Settings', api_key: 'sk-or-third' }] } });
    const program = (harness, reason) => ({ harness, selection: { path: null }, actions: { install: { available: !reason, reason, commands: [] } },
        updateAvailable: 'cannot_tell', newest: {}, observedAt: '2026-11-26T12:00:00Z', operation: null });
    world.state.inventory = [program('first', 'Settings'), program('second', 'Quill has none.'), program('third', null)];
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    const titles = [];
    const list = await world.mount('accounts');
    await world.container.fire('click', { target: world.find('[data-accounts-check]') });  // a fresh read of the programs
    await settle();
    const templates = pendingMisses();
    const { page, asked } = overlaid(() => markupOf(world.container));
    list.unmount();
    // A named key's page takes its title from its owner's label, as written; the built-in key's is the interface's own.
    for (const path of [keyPath('openrouter', 'quill'), keyPath('openrouter')]) {
        const mounted = await settingsPageFor(path).mount(world.container, { path, row: '', ctx: { ...world.ctx, setLiteralTitle: (title) => titles.push(title) } });
        mounted.unmount();
    }
    assert.deepEqual([...new Set(titles)], ['OpenRouter · Quill']);
    assert.deepEqual([...templates, ...asked].filter((key) => /quill/i.test(key)), []);
    assert.deepEqual(page.querySelectorAll('[data-entry-switch]').map((node) => node.getAttribute('aria-label')),
        ['Use OpenRouter · Default', 'Use OpenRouter · Quill', 'Use OpenRouter · Settings']);
    const meta = (id) => page.querySelectorAll('[data-entry-id]').find((node) => node.dataset.entryId === id).querySelector('.ui-row-meta').textContent;
    assert.deepEqual([meta('first'), meta('second')], ['Not installed · Settings', 'Not installed · Quill has none.']);
    for (const key of ['Use {name}', 'Asked by {names}', 'Install {name}']) assert.ok(templates.includes(key), `${key} is asked for`);
    for (const key of ['Not installed', 'Subscriptions', 'Tokens Ouroboros and its skills use to reach your services.']) assert.ok(asked.includes(key), `${key} is asked for`);
});

test('a stored key\'s row says only whether a value is saved: no echo, no "was", no Undo; Remove asks first', async (t) => {
    const world = server(t, { skills: [{ name: 'slack', title: 'Slack connector', grants: { requested_keys: ['SLACK_BOT_TOKEN', 'OPENROUTER_API_KEY'] } }] });
    // A skill may ask for a list of settings too: that is no key, and has a page of its own.
    assert.deepEqual(otherKeyRows({ ...world.state.document(), MCP_SERVERS: [] }, [{ name: 'slack', grants: { requested_keys: ['SLACK_BOT_TOKEN', 'MCP_SERVERS', 'OUROBOROS_CONNECTIONS'] } }])
        .map((row) => [row.id, row.meta]),
        [['GITHUB_TOKEN', rowById('GITHUB_TOKEN').meta], ['GITHUB_REPO', rowById('GITHUB_REPO').meta], ['SLACK_BOT_TOKEN', 'Asked by slack'], ['TEAM_HOOK', 'Your own key']]);
    assert.doesNotMatch(secretRowHtml(storedKeyRow('TEAM_HOOK', 'Your own key')), /value="/, 'the row is drawn with no value');
    const list = await world.mount('accounts');
    const row = (id) => world.all('[data-setting-row]').find((node) => node.dataset.settingRow === id);
    assert.deepEqual(world.find('[data-other-rows]').children.map((node) => node.children[0].dataset.settingRow), ['GITHUB_TOKEN', 'GITHUB_REPO', 'SLACK_BOT_TOKEN', 'TEAM_HOOK']);
    const token = row('GITHUB_TOKEN');
    const input = token.querySelector('[data-setting-control]');
    assert.equal(token.querySelector('[data-secret-state]').textContent, 'Saved');
    assert.equal(token.querySelector('[data-secret-open]').textContent, 'Replace');
    assert.equal(row('SLACK_BOT_TOKEN').querySelector('[data-secret-open]').textContent, 'Add', 'a key nobody stored offers Add');
    assert.equal(row('SLACK_BOT_TOKEN').querySelector('[data-secret-state]').textContent, '');
    assert.equal(input.value ?? '', '', 'the stored value is never put into the field');
    assert.equal(token.querySelector('[data-secret-field]').hidden, true);
    assert.doesNotMatch(world.container.textContent, /ghp_real|https:\/\/hook/);
    // Replace opens the field; a typed value is written when the field is left, like every typed row.
    await token.parentElement.fire('click', { target: token.querySelector('[data-secret-open]') });
    assert.equal(token.querySelector('[data-secret-field]').hidden, false);
    input.value = 'ghp_new';
    await token.parentElement.fire('change', { target: input });
    await settle();
    assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: 'ghp_new' }]);
    const result = row('GITHUB_TOKEN').querySelector('[data-setting-result]');
    assert.equal(result.textContent, 'Saved');
    assert.doesNotMatch(result.textContent, /was|ghp_/);
    assert.equal(row('GITHUB_TOKEN').querySelector('[data-setting-undo]'), null);
    assert.equal(row('GITHUB_TOKEN').querySelector('[data-setting-control]').value, '', 'the field is emptied');
    assert.equal(row('GITHUB_TOKEN').querySelector('[data-secret-field]').hidden, true, 'and put away once the write landed');
    // The copy uses a separate preview; the Settings page never sends a scalar repo save.
    assert.equal(row('GITHUB_REPO').querySelector('[data-setting-control]'), null);
    assert.equal(row('GITHUB_REPO').querySelector('[data-code-copy]').textContent, 'studio/home', 'the door says its current answer');
    await world.container.fire('click', { target: row('GITHUB_REPO') });
    assert.deepEqual(world.opened, ['accounts/github-code']);
    assert.deepEqual(world.posts(), [{ GITHUB_TOKEN: 'ghp_new' }]);
    // Remove asks first; declined, nothing is sent; confirmed, the key is cleared and the row offers Add.
    const sent = world.posts().length;
    world.state.answer = false;
    await row('TEAM_HOOK').parentElement.fire('click', { target: row('TEAM_HOOK').querySelector('[data-secret-remove]') });
    await settle();
    assert.equal(world.asked.length, 1);
    assert.equal(world.posts().length, sent);
    world.state.answer = true;
    await row('TEAM_HOOK').parentElement.fire('click', { target: row('TEAM_HOOK').querySelector('[data-secret-remove]') });
    await settle();
    assert.deepEqual(world.posts().at(-1), { TEAM_HOOK: '' });
    assert.equal(row('TEAM_HOOK'), undefined, 'a key of the owner\'s own that holds nothing is no row');
    list.unmount();
});

test('a key of the owner\'s own: its name is judged before anything is sent, and a name already stored is refused', async (t) => {
    const world = server(t);
    const page = await world.mount('accounts/key/custom');
    const [name, value, save] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]'].map(world.find);
    const press = async () => { await save.fire('click'); await settle(); };
    const said = () => world.find('[data-editor-result]').textContent;
    for (const [typed, secret, refusal] of [['', 'x', /Enter a key name/], ['ab', 'x', /at least three letters/], ['OUROBOROS_MODEL', 'x', /built-in setting/],
        ['TEAM_HOOK', 'x', /Duplicate key TEAM_HOOK/], ['MY_KEY', '', /Enter a value for this key/]]) {
        name.value = typed;
        value.value = secret;
        await press();
        assert.match(said(), refusal, typed);
    }
    assert.equal(world.posts().length, 0, 'none of them reached the server');
    name.value = 'my_key';
    value.value = 'v-1';
    await press();
    assert.deepEqual(world.posts(), [{ MY_KEY: 'v-1' }]);
    assert.deepEqual(world.opened, ['accounts']);
    page.unmount();
});

test('a mask is no value for a key of the owner\'s own, under a free name or a taken one: nothing is sent or added, and the pair stays', async (t) => {
    const world = server(t), page = await world.mount('accounts/key/custom');
    const [name, value, save, result] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]', '[data-editor-result]'].map(world.find);
    const press = async (...pair) => { [name.value, value.value] = pair; await save.fire('click'); await settle(); };
    for (const key of ['MY_KEY', 'TEAM_HOOK']) for (const mask of MASKS) {
        await press(key, mask);
        assert.match(result.textContent, NO_MASK, `${key} ${mask}`);
        assert.deepEqual([world.posts(), world.opened, name.value, value.value, focused() === value], [[], [], key, mask, true], `${key} ${mask}`);
    }
    await press('TEAM_HOOK', 'typed');
    assert.match(result.textContent, /Duplicate key TEAM_HOOK/);
    await press('MY_KEY', 'typed');
    assert.deepEqual([world.posts(), world.opened], [[{ MY_KEY: 'typed' }], ['accounts']]);
    page.unmount();
});

test('a key of the owner\'s own is not written while nobody could tell whether its name is taken; the next Save asks again', async (t) => {
    for (const how of ['dropped', 'unreadable']) await t.test(how, async (t) => {
        const world = server(t);
        await readSettings();
        const reads = heldReads(world);
        const page = await world.mount('accounts/key/custom');
        const [name, value, save, result] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]', '[data-editor-result]'].map(world.find);
        const press = async (answer) => {
            save.focus();
            const done = save.fire('click');
            await settle();
            if (save.disabled) globalThis.document.activeElement = globalThis.document.body;  // as a browser does with a busy press
            await reads.answer(answer);
            await done;
            await settle();
        };
        const unwritten = (words) => {
            assert.deepEqual(world.posts(), [], 'nothing was sent');
            assert.match(result.textContent, words);
            assert.equal(save.disabled, false);
        };
        [name.value, value.value] = ['TEAM_HOOK', 'typed'];
        await press(how);
        unwritten(/^Not saved\. Settings could not be read\. Save again\./);
        assert.deepEqual([name.value, value.value, focused() === save], ['TEAM_HOOK', 'typed', true]);
        await press('');
        unwritten(/Duplicate key TEAM_HOOK/);
        assert.equal(world.state.values.TEAM_HOOK, 'https://hook', 'the stored key was never replaced');
        name.value = 'MY_KEY';
        await press(how);
        unwritten(/Save again/);
        await press('');
        assert.deepEqual([world.posts(), world.opened], [[{ MY_KEY: 'typed' }], ['accounts']]);
        page.unmount();
    });
});

test('Save of a new key writes the pair that stood at its press; a refusal gives the fields back', async (t) => {
    const world = server(t), page = await world.mount('accounts/key/custom'), reads = heldReads(world);
    const [name, value, save, result] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]', '[data-editor-result]'].map(world.find);
    const held = () => [name, value, save].map(({ disabled }) => disabled);
    [name.value, value.value] = ['MY_KEY', 'typed'];
    world.state.refuse = LOCKED;
    const first = save.fire('click');
    await settle();
    assert.deepEqual([held(), world.posts()], [[true, true, true], []], 'the fields wait with their Save');
    [name.value, value.value] = ['MY_OTHER', 'later'];
    await reads.answer();
    await first;
    assert.deepEqual([held(), world.posts(), world.opened], [[false, false, false], [{ MY_KEY: 'typed' }], []]);
    assert.match(result.textContent, /^Not saved\. The file is locked\./);
    const next = save.fire('click');
    await settle();
    await reads.answer();
    await next;
    assert.deepEqual([world.posts().slice(1), world.opened], [[{ MY_OTHER: 'later' }], ['accounts']], 'the next Save writes what stands now, once');
    page.unmount();
});

for (const warm of [true, false]) test(`a name stored elsewhere while its Save was reading is not written over, ${warm ? 'after a first read' : 'with nothing read before'}: the read that overtook it decides`, async (t) => {
    const world = server(t);
    if (warm) await readSettings();
    const reads = heldReads(world);
    const page = await world.mount('accounts/key/custom');
    const [name, value, save, result] = ['[data-custom-secret-key]', '[data-custom-secret-value]', '[data-editor-save]', '[data-editor-result]'].map(world.find);
    [name.value, value.value] = ['MY_KEY', 'typed'];
    const first = save.fire('click');
    await settle();
    world.state.values.MY_KEY = 'added on another device';
    const newer = readSettings();  // any page's read: started later, it makes the answer Save waits for the older one
    await settle();
    const asked = reads.count();
    await reads.answer();
    assert.deepEqual([world.posts(), save.disabled], [[], true], 'an overtaken answer compares nothing: Save waits for the newer one');
    await reads.answer();
    await Promise.all([first, newer]);
    assert.deepEqual([world.posts(), name.value, value.value, save.disabled, reads.count() - asked], [[], 'MY_KEY', 'typed', false, 0]);
    assert.match(result.textContent, /Duplicate key MY_KEY/);
    page.unmount();
});

test('the wizard\'s provider step renders and collects as before', async (t) => {
    const { createConnectionsEditor } = await import('../modules/settings_connections.js');
    const world = server(t);
    const element = globalThis.Element;
    globalThis.Element = NodeStub;  // the editor asks whether a press landed on an element
    t.after(() => { globalThis.Element = element; });
    const root = new Stub('div');
    root.innerHTML = `<div data-settings-panel="providers">${PROVIDER_CARDS.map(providerSettingsCard).join('')}</div>`;
    assert.equal(root.querySelectorAll('[data-connection-row]').length, PROVIDER_CARDS.length, 'one Default row per provider card');
    assert.equal(root.querySelectorAll('[data-connection-add]').length, PROVIDER_CARDS.length);
    let edits = 0;
    const editor = createConnectionsEditor({ root, onChange: () => { edits += 1; } });
    const document = world.state.document();
    editor.load(document, { modelSlots: document._meta.setup_contract.modelSlots });
    assert.deepEqual(editor.collect(), {}, 'an untouched draft collects nothing');
    assert.deepEqual(editor.validate(), []);
    const added = root.querySelectorAll('[data-connection-row]').find((row) => row.dataset.name === 'research-credits');
    assert.ok(added, 'a saved added key is a row of its provider\'s card');
    assert.equal(added.querySelector('[data-connection-status]').textContent, 'Ready');
    // Disable in the wizard stays a draft: it is collected with the wizard's other answers, never written at once.
    await root.querySelector('[data-settings-panel="providers"]').fire('click', { target: added.querySelector('[data-connection-toggle]') });
    assert.equal(edits, 1);
    assert.deepEqual(editor.collect(), { OUROBOROS_CONNECTIONS: [{ kind: 'openrouter', name: 'research-credits', label: 'Research credits', api_key: MASK, enabled: false }] });
    assert.equal(world.posts().length, 0);
    editor.destroy();
});

test('the wizard\'s compatible rows carry the same consent box: it opens by a Test, rides the Test and the draft, and a new address starts it false', async (t) => {
    const { createConnectionsEditor } = await import('../modules/settings_connections.js');
    const world = server(t);
    const element = globalThis.Element;
    globalThis.Element = NodeStub;
    t.after(() => { globalThis.Element = element; });
    const mount = (settings, answer = () => ({ ok: true })) => {
        const root = new Stub('div');
        root.innerHTML = `<div data-settings-panel="providers">${PROVIDER_CARDS.map(providerSettingsCard).join('')}</div>`;
        const sent = [];
        const editor = createConnectionsEditor({ root, test: async (body) => { sent.push(body); return answer(body); } });
        const draft = { OPENAI_COMPATIBLE_BASE_URL: '', OPENAI_COMPATIBLE_API_KEY: '', OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED: '', OUROBOROS_CONNECTIONS: [], ...settings };
        for (const field of PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible').fields) {  // the wizard puts the draft in the built-in fields first
            root.querySelector(`#${field.id}`).value = draft[field.settingKey];
        }
        editor.load(draft, { modelSlots: [] });
        const panel = root.querySelector('[data-settings-panel="providers"]');
        const row = (named) => root.querySelectorAll('[data-connection-row]').find((each) => each.dataset.kind === 'openai-compatible'
            && (named ? each.dataset.name === named || each.dataset.draft === '1' : each.dataset.builtin === '1'));
        const view = (each) => ({ offered: !each.querySelector('.accounts-key-consent').hidden, why: each.querySelector('.accounts-key-consent').dataset.consentOffer,
            ticked: each.querySelector('[data-connection-consent]').checked, line: each.querySelector('[data-connection-test-status]') });
        const type = async (each, field, value) => { const input = each.querySelector(`[data-connection-field="${field}"]`); input.value = value; await panel.fire('input', { target: input }); };
        const tick = async (each, on) => { each.querySelector('[data-connection-consent]').checked = on; await panel.fire('input', { target: each.querySelector('[data-connection-consent]') }); };
        const test = async (each) => { await panel.fire('click', { target: each.querySelector('[data-connection-test]') }); await settle(); };
        return { root, editor, sent, panel, row, view, type, tick, test };
    };
    const NONAME = REFUSAL('ollama_guard_consent', NO_PROGRAM);

    // The built-in key: nothing is offered, ticked or sent before something asks.
    const wizard = mount({}, () => NONAME);
    const key = wizard.row();
    assert.deepEqual([wizard.view(key).offered, wizard.view(key).ticked, wizard.editor.consent('openai-compatible')], [false, false, null]);
    await wizard.type(key, 'base_url', 'http://lab.lan/v1');
    assert.equal(wizard.view(key).offered, false, 'typing an address offers nothing');
    await wizard.test(key);
    assert.equal(wizard.sent.at(-1).overrides.OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED, undefined, 'an unticked draft sends no consent');
    assert.deepEqual([wizard.view(key).offered, wizard.view(key).why, wizard.view(key).ticked], [true, 'test', false], 'the refusal opens the box, unticked');
    assert.deepEqual([wizard.view(key).line.textContent, wizard.view(key).line.dataset.tone, wizard.view(key).line.dataset.testCode], [`Not ready — ${NO_PROGRAM}`, 'warn', 'ollama_guard_consent']);
    await wizard.tick(key, true);
    assert.equal(wizard.view(key).line.textContent, '', 'ticking is an edit: the answer to the old request goes');
    assert.equal(wizard.editor.consent('openai-compatible'), 'http://lab.lan/v1', 'the draft names the address shown');
    await wizard.test(key);
    assert.equal(wizard.sent.at(-1).overrides.OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED, 'http://lab.lan/v1', 'a Test checks what finishing would allow');
    assert.equal(wizard.sent.at(-1).api_key_setting, 'OPENAI_COMPATIBLE_API_KEY');
    await wizard.type(key, 'base_url', 'http://other.lan/v1');
    assert.deepEqual([wizard.view(key).ticked, wizard.view(key).offered, wizard.view(key).line.dataset.testCode, wizard.editor.consent('openai-compatible')], [false, false, undefined, null],
        'a consent given for one address is not given for another, and nothing is left behind');

    // A named key: the same box, its consent one field of the row the draft collects.
    const named = mount({}, () => NONAME);
    await named.panel.fire('click', { target: named.root.querySelector('[data-connection-add="openai-compatible"]') });
    const fresh = named.row('new');
    fresh.querySelector('[data-connection-label]').value = 'Lab';
    await named.type(fresh, 'base_url', 'http://lab.lan/v1');
    await named.test(fresh);
    assert.deepEqual([named.view(fresh).offered, named.view(fresh).why], [true, 'test']);
    await named.tick(fresh, true);
    assert.deepEqual(named.editor.collect().OUROBOROS_CONNECTIONS, [{ kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'http://lab.lan/v1', continue_unconfirmed: 'http://lab.lan/v1' }]);
    await named.test(fresh);
    assert.deepEqual(named.sent.at(-1), { provider_id: 'openai-compatible', connection: 'lab', overrides: { base_url: 'http://lab.lan/v1', continue_unconfirmed: 'http://lab.lan/v1' } });
    assert.equal(named.editor.consent('openai-compatible'), null, 'the built-in key is another row');

    // A hold or an old Ollama is found by the Test: no box, the server's words, whatever is ticked before.
    for (const code of ['ollama_guard_held', 'ollama_guard_unavailable']) {
        const held = mount({ OPENAI_COMPATIBLE_BASE_URL: 'http://lab.lan/v1' }, () => REFUSAL(code, 'Ollama 0.12.5 can silently truncate history. Upgrade to 0.12.6 or later.'));
        await held.test(held.row());
        assert.deepEqual([held.view(held.row()).offered, held.view(held.row()).line.dataset.testCode], [false, code]);
        held.editor.destroy();
    }

    // A later Test that succeeds is shown only as its own result, including after leaving and reopening the step.
    const address = { OPENAI_COMPATIBLE_BASE_URL: 'http://lab.lan/v1' };
    for (let i = 0; i < 2; i += 1) {
        const opened = mount(address);
        const row = opened.row();
        const before = opened.editor.collect();
        await opened.test(row);
        assert.deepEqual([opened.view(row).line.textContent, opened.view(row).offered], ['Works', false]);
        assert.equal(opened.sent.length, 1);
        assert.deepEqual(opened.editor.collect(), before, 'testing does not change the draft');
        opened.editor.destroy();
    }
    assert.equal(world.posts().length, 0, 'Setup Test saves nothing');

    // A draft that already holds a consent (an install's, or the wizard's own after Back): shown ticked, as loaded; withdrawing is an edit.
    const loaded = mount({ OPENAI_COMPATIBLE_BASE_URL: 'http://lab.lan/v1', OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED: 'http://lab.lan/v1' });
    const stood = loaded.row();
    assert.deepEqual([loaded.view(stood).offered, loaded.view(stood).why, loaded.view(stood).ticked, loaded.editor.consent('openai-compatible')], [true, 'ticked', true, null]);
    await loaded.tick(stood, false);
    assert.equal(loaded.editor.consent('openai-compatible'), '');
    await loaded.type(stood, 'base_url', 'http://other.lan/v1');
    assert.deepEqual([loaded.view(stood).ticked, loaded.editor.consent('openai-compatible')], [false, ''], 'a new address withdraws the consent that stood');
    await loaded.type(stood, 'base_url', 'http://lab.lan/v1');
    assert.deepEqual([loaded.view(stood).ticked, loaded.editor.consent('openai-compatible')], [true, null], 'typed back, it covers the address again');
    // A key that serves no private server has no such box.
    assert.equal(loaded.root.querySelector('[data-connection-row][data-kind="openrouter"] [data-connection-consent]'), null);
    for (const each of [wizard, named, loaded]) each.editor.destroy();
});

test('setup\'s compatible card adds one Kimi key: the new row chooses its plan, whose address, profile and words it takes; a key not saved yet says why it has no Test, a saved one tests and keeps its plan', async (t) => {
    const { createConnectionsEditor } = await import('../modules/settings_connections.js');
    const { KIMI, KIMI_CODE } = await import('../modules/kimi_code_preset.js');
    const { KIMI_PAYG } = await import('../modules/kimi_payg_preset.js');
    server(t);
    const element = globalThis.Element;
    globalThis.Element = NodeStub;
    t.after(() => { globalThis.Element = element; });
    const compatible = PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible');
    const mount = (rows = [], held = []) => {
        const root = new Stub('div');
        root.innerHTML = `<div data-settings-panel="providers">${providerSettingsCard({ ...compatible, presets: [KIMI] })}</div>`;
        const sent = [];
        let edits = 0;
        const editor = createConnectionsEditor({ root, onChange: () => { edits += 1; },
            test: async (body) => { sent.push(body); return { ok: false, error: 'fixture: the server answers here' }; } });
        editor.load({ OUROBOROS_CONNECTIONS: rows }, { modelSlots: [], saved: held });
        const panel = root.querySelector('[data-settings-panel="providers"]');
        const kimi = (profile = 'kimi-code') => root.querySelector(`[data-connection-row][data-profile="${profile}"]`);
        const field = (name, profile) => kimi(profile).querySelector(`[data-connection-field="${name}"]`);
        const plans = (profile) => kimi(profile).querySelectorAll('[data-kimi-plan-value]');
        // What stands for Test: the button, or the card's hint.
        const offered = (profile) => [kimi(profile).querySelector('[data-connection-test]').hidden, kimi(profile).querySelector('[data-connection-test-hint]').hidden];
        return { root, editor, panel, sent, kimi, field, plans, offered, edits: () => edits };
    };
    const strip = (plans) => plans.map((plan) => [plan.textContent, plan.getAttribute('aria-pressed'), plan.disabled]);
    const setup = mount();
    const adds = setup.root.querySelectorAll('[data-connection-preset]');
    assert.deepEqual(adds.map((add) => [add.textContent, add.dataset.connectionAdd]), [['Add Kimi', 'openai-compatible']],
        'one Kimi entry, which the card\'s own rows take');
    assert.equal(setup.kimi(), null, 'nothing before the press');
    await setup.panel.fire('click', { target: adds[0] });
    const row = setup.kimi();
    assert.deepEqual([row.dataset.draft, setup.edits()], ['1', 1], 'a draft key, collected with the other answers');
    assert.deepEqual(strip(setup.plans()), [['Membership', 'true', false], ['Pay as you go', 'false', false]], 'a new key starts on Membership');
    assert.deepEqual([row.querySelector('[data-connection-label]').value, setup.field('base_url').value, setup.field('base_url').readOnly],
        ['Kimi Code', KIMI_CODE.baseUrl, true], 'its name and fixed address stand filled; the address is not edited');
    assert.equal(setup.field('api_key').getAttribute('aria-label'), 'Kimi Code Membership key');
    assert.equal(row.querySelector('[data-connection-profile-note]').querySelector('[href]').getAttribute('href'), 'https://www.kimi.com/code/console');
    // Pay as you go on the same new row: it becomes that plan's draft, and a key typed for the membership stays behind.
    setup.field('api_key').value = 'fixture-membership-key';
    await setup.panel.fire('input', { target: setup.field('api_key') });
    await setup.panel.fire('click', { target: setup.plans()[1] });
    const metered = setup.kimi('kimi-payg');
    assert.equal(setup.kimi(), null, 'the draft is replaced, not doubled');
    assert.equal(setup.root.querySelectorAll('[data-connection-row][data-draft="1"]').length, 1);
    assert.equal(globalThis.document.activeElement, setup.plans('kimi-payg')[1], 'the press keeps its place');
    assert.deepEqual(strip(setup.plans('kimi-payg')), [['Membership', 'false', false], ['Pay as you go', 'true', false]]);
    assert.deepEqual([metered.querySelector('[data-connection-label]').value, setup.field('base_url', 'kimi-payg').value,
        setup.field('base_url', 'kimi-payg').readOnly, setup.field('api_key', 'kimi-payg').value], ['Kimi Open Platform', KIMI_PAYG.baseUrl, true, '']);
    assert.equal(metered.querySelector('[data-connection-profile-note]').querySelector('[href]').getAttribute('href'), 'https://platform.kimi.ai/console/api-keys');
    assert.deepEqual(setup.offered('kimi-payg'), [true, false]);
    assert.deepEqual(setup.editor.validate().map((error) => error.message), ['Enter your Kimi Open Platform API key.']);
    // And back: the membership draft again, its key field empty.
    await setup.panel.fire('click', { target: setup.plans('kimi-payg')[0] });
    assert.deepEqual([setup.kimi('kimi-payg'), setup.field('api_key').value], [null, '']);
    // Its Test would need a model on this key: the hint stands in its place until it is saved.
    assert.deepEqual(setup.offered(), [true, false]);
    assert.equal(setup.kimi().querySelector('[data-connection-test-hint]').textContent,
        'Choose its model on the Models step. Test it after Start, in Settings → Accounts and keys.');
    // No membership key: Continue names it.
    assert.deepEqual(setup.editor.validate().map((error) => error.message), ['Enter your Kimi Code membership key.']);
    setup.field('api_key').value = 'fixture-membership-key';
    await setup.panel.fire('input', { target: setup.field('api_key') });
    assert.deepEqual(setup.editor.validate(), []);
    // Its name is its label's words and a suffix of its own, the same at each collect: no route left on an older key lands on it.
    const [saved, ...others] = setup.editor.collect().OUROBOROS_CONNECTIONS;
    assert.match(saved.name, /^kimi-code-[a-z0-9]{6}$/);
    assert.deepEqual([setup.editor.collect().OUROBOROS_CONNECTIONS, others], [[saved], []], 'one named row; no flat key, no other provider');
    assert.deepEqual(saved, { kind: 'openai-compatible', name: saved.name, label: 'Kimi Code', base_url: KIMI_CODE.baseUrl,
        api_key: 'fixture-membership-key', profile: 'kimi-code' }, 'of its profile');
    assert.deepEqual([setup.offered(), setup.sent], [[true, false], []]);
    setup.editor.destroy();

    // A second Kimi key on the other plan beside the first: its own row and name, the first untouched.
    const platform = mount([saved]);
    await platform.panel.fire('click', { target: platform.root.querySelector('[data-connection-preset]') });
    const fresh = () => platform.root.querySelector('[data-connection-row][data-draft="1"]');
    await platform.panel.fire('click', { target: fresh().querySelector('[data-kimi-plan-value="kimi-payg"]') });
    const token = fresh().querySelector('[data-connection-field="api_key"]');
    assert.match(platform.editor.validate()[0].message, /Open Platform/);
    token.value = 'synthetic-metered-key';
    await platform.panel.fire('input', { target: token });
    const rows = platform.editor.collect().OUROBOROS_CONNECTIONS;
    assert.deepEqual(rows[0], saved);
    assert.deepEqual([rows[1].profile, rows[1].base_url], ['kimi-payg', KIMI_PAYG.baseUrl]);
    assert.match(rows[1].name, /^kimi-open-platform-[a-z0-9]{6}$/);
    // Saved, a key keeps its plan: the strip is held and says so; its Test carries its own profile.
    const reopened = mount(rows, rows);
    assert.deepEqual(strip(reopened.plans('kimi-payg')).map(([, pressed, disabled]) => [pressed, disabled]), [['false', true], ['true', true]]);
    assert.match(reopened.kimi('kimi-payg').textContent, /A saved key keeps its plan\. For the other, add another Kimi key\./);
    await reopened.panel.fire('click', { target: reopened.plans('kimi-payg')[0] });
    assert.ok(reopened.kimi('kimi-payg'), 'a press on a saved key\'s plan changes nothing');
    assert.ok(reopened.field('base_url', 'kimi-payg').readOnly);
    await reopened.panel.fire('click', { target: reopened.kimi('kimi-payg').querySelector('[data-connection-test]') });
    assert.equal(reopened.sent[0].overrides.profile, 'kimi-payg');
    platform.editor.destroy(); reopened.editor.destroy();
    const back = mount([saved]);
    assert.deepEqual([back.kimi().dataset.draft, back.field('base_url').readOnly, back.field('api_key').value], [undefined, true, 'fixture-membership-key']);
    assert.ok(back.kimi().querySelector('[data-connection-profile-note]'));
    assert.deepEqual(back.offered(), [true, false], 'still not saved: no Test');
    assert.equal(back.kimi().querySelector('[data-connection-status]').textContent, 'Not saved', 'and its status says so, never Ready');
    // Back from Models before Start, its plan stays open, and its typed key is no saved one: Show reveals it here, looks nothing up.
    assert.deepEqual([strip(back.plans()), back.field('api_key').dataset.appliedValue], [[['Membership', 'true', false], ['Pay as you go', 'false', false]], '']);
    assert.deepEqual(back.editor.collect(), {}, 'nothing changed');
    back.field('api_key').value = '';
    await back.panel.fire('input', { target: back.field('api_key') });
    assert.deepEqual(back.editor.validate().map((error) => error.message), ['Enter your Kimi Code membership key.'], 'an emptied key stops Continue too');
    back.editor.destroy();
    // A plan pressed there makes a new key in its place, with no typed key, reveal or name of the old one: a model chosen on
    // Models for the old key keeps naming it (and Models says it is gone), never moves to the new one. Only the keys change.
    const again = mount([saved]);
    await again.panel.fire('click', { target: again.plans()[1] });
    const [switched] = again.editor.collect().OUROBOROS_CONNECTIONS;
    assert.deepEqual([again.kimi(), again.kimi('kimi-payg').dataset.draft, again.field('api_key', 'kimi-payg').value, 'api_key' in switched], [null, '1', '', false]);
    assert.match(switched.name, /^kimi-open-platform-[a-z0-9]{6}$/);
    await again.panel.fire('click', { target: again.plans('kimi-payg')[0] });
    const returned = again.editor.collect();
    assert.deepEqual([Object.keys(returned), returned.OUROBOROS_CONNECTIONS.length], [['OUROBOROS_CONNECTIONS'], 1]);
    assert.match(returned.OUROBOROS_CONNECTIONS[0].name, /^kimi-code-[a-z0-9]{6}$/);
    assert.notEqual(returned.OUROBOROS_CONNECTIONS[0].name, saved.name, 'back on Membership it is still another key');
    assert.deepEqual(again.editor.validate().map((error) => error.message), ['Enter your Kimi Code membership key.']);
    again.editor.destroy();

    // A saved key has its Test: it travels with its profile and shows the server's words; without the key nothing is sent.
    const held = mount([saved], [saved]);
    assert.deepEqual([held.offered(), held.kimi().querySelector('[data-connection-status]').textContent], [[false, true], 'Ready']);
    const test = held.kimi().querySelector('[data-connection-test]');
    await held.panel.fire('click', { target: test });
    await settle();
    assert.deepEqual(held.sent, [{ provider_id: 'openai-compatible', connection: saved.name, overrides: { profile: 'kimi-code' } }],
        'the untouched key and address are tested as saved');
    assert.equal(held.kimi().querySelector('[data-connection-test-status]').textContent.includes('fixture: the server answers here'), true,
        'the server\'s own words, never a success the client supposes');
    held.field('api_key').value = '';
    await held.panel.fire('input', { target: held.field('api_key') });
    await held.panel.fire('click', { target: test });
    await settle();
    assert.deepEqual([held.sent.length, held.kimi().querySelector('[data-connection-test-status]').textContent],
        [1, 'Not tested. Enter your Kimi Code membership key.']);
    held.editor.destroy();

    // An ordinary compatible key stays as it was: no profile, its address typed.
    const plain = mount();
    const addKey = plain.root.querySelectorAll('[data-connection-add="openai-compatible"]').find((button) => !button.dataset.connectionPreset);
    assert.equal(addKey.textContent.trim(), 'Add key');
    await plain.panel.fire('click', { target: addKey });
    const typed = plain.root.querySelector('[data-connection-row][data-draft="1"]');
    assert.deepEqual([typed.dataset.profile, typed.querySelector('[data-connection-field="base_url"]').readOnly === true,
        typed.querySelector('[data-connection-profile-note]'), typed.querySelector('[data-connection-label]').value], [undefined, false, null, '']);
    plain.editor.destroy();
});

test('an added key\'s card row draws its API: a new one is saved and tested on Responses, a loaded one keeps what it stored', async (t) => {
    const { createConnectionsEditor } = await import('../modules/settings_connections.js');
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [
        { kind: 'openai', name: 'lab', label: 'Lab', api_key: 'sk-lab', api_surface: 'responses' },
        { kind: 'openai', name: 'old', label: 'Old', api_key: 'sk-old' }] } });
    const element = globalThis.Element;
    globalThis.Element = NodeStub;
    t.after(() => { globalThis.Element = element; });
    const root = new Stub('div');
    root.innerHTML = `<div data-settings-panel="providers">${PROVIDER_CARDS.map(providerSettingsCard).join('')}</div>`;
    const sent = [];
    const editor = createConnectionsEditor({ root, test: async (body) => { sent.push(body); return { ok: true }; } });
    const document = world.state.document();
    editor.load(document, { modelSlots: document._meta.setup_contract.modelSlots });
    const panel = root.querySelector('[data-settings-panel="providers"]');
    const row = (name) => root.querySelectorAll('[data-connection-row]').find((each) => each.dataset.name === name);
    const shown = (each) => each.querySelector('[data-connection-choice-value][aria-pressed="true"]')?.dataset.connectionChoiceValue;
    assert.equal(root.querySelectorAll('[data-connection-row][data-builtin="1"] [data-connection-choice]').length, 0,
        'the built-in key\'s choice stands on its own page and under the wizard\'s flat key');
    assert.deepEqual([shown(row('lab')), shown(row('old'))], ['responses', 'chat_completions'], 'a stored word, or none: Chat');
    assert.deepEqual(editor.collect(), {}, 'loading changes nothing');
    await panel.fire('click', { target: row('old').querySelector('[data-connection-test]') });
    assert.deepEqual(sent.pop(), { provider_id: 'openai', connection: 'old', overrides: {} }, 'a legacy row is tested as saved');
    await panel.fire('click', { target: root.querySelector('[data-connection-add="openai"]') });
    const fresh = root.querySelectorAll('[data-connection-row][data-draft="1"]').at(-1);
    assert.equal(shown(fresh), 'responses', 'a new key starts where its save would put it');
    fresh.querySelector('[data-connection-label]').value = 'Work';
    fresh.querySelector('[data-connection-field="api_key"]').value = 'sk-work';
    await panel.fire('click', { target: fresh.querySelector('[data-connection-test]') });
    assert.equal(sent.pop().overrides.api_surface, 'responses', 'Test asks on the API Save stores');
    assert.deepEqual(editor.collect().OUROBOROS_CONNECTIONS.at(-1), { kind: 'openai', name: 'work', label: 'Work', api_key: 'sk-work', api_surface: 'responses' });
    await panel.fire('click', { target: fresh.querySelector('[data-connection-choice-value="chat_completions"]') });
    assert.equal(editor.collect().OUROBOROS_CONNECTIONS.at(-1).api_surface, 'chat_completions', 'the owner\'s press is what travels');
    await panel.fire('click', { target: row('old').querySelector('[data-connection-choice-value="chat_completions"]') });
    assert.equal(editor.collect().OUROBOROS_CONNECTIONS.find((each) => each.name === 'old').api_surface, undefined,
        'pressing the option a legacy row already shows stores nothing');
    editor.destroy();
});

/* ---- An OpenAI key's API (settings_provider_cards.js: a choice among a kind's fields) -------------------------------
   The stored words are the selected contract's: the flat `OPENAI_API_SURFACE`, a row's `api_surface`, `chat_completions`
   or `responses`. A key saved before the choice existed stores neither and keeps Chat Completions. */
const OPENAI = PROVIDER_CARDS.find((card) => card.kind === 'openai');
const API = OPENAI.fields.find((field) => field.choices);
const NOTES = Object.fromEntries(API.choices.map((choice) => [choice.value, choice.note]));
/** The API strip of the key page mounted in `box`: what it shows, what travels, and a press. */
function apiStrip(box) {
    const input = () => box.querySelector('[data-connection-field="api_surface"]');
    const options = () => box.querySelectorAll('[data-connection-choice-value]');
    return {
        input,
        shown: () => options().filter((option) => option.getAttribute('aria-pressed') === 'true').map((option) => option.textContent),
        marked: () => options().filter((option) => option.classList.contains('active')).map((option) => option.textContent),
        held: () => options().map((option) => option.disabled),
        note: () => box.querySelector('[data-connection-choice-note]').textContent,
        tone: () => box.querySelector('[data-connection-choice-note]').dataset.tone || '',
        press: async (value) => { await box.fire('click', { target: options().find((option) => option.dataset.connectionChoiceValue === value) }); await settle(); },
    };
}
const pressOn = async (box, selector) => { await box.fire('click', { target: box.querySelector(selector) }); await settle(); };

test('an OpenAI key saved before the choice keeps Chat Completions; only a pressed change is tested and saved, alone', async (t) => {
    const world = server(t, { values: { OPENAI_API_KEY: 'sk-openai-real', OUROBOROS_MODEL: 'openai::gpt-kept' } });
    const page = await world.mount('accounts/key/openai');
    const api = apiStrip(world.container);
    assert.equal(world.find('[data-settings-fold]').querySelector('[data-setting-control]').readOnly, false);
    assert.deepEqual([api.shown(), api.marked(), api.input().value], [['Chat Completions'], ['Chat Completions'], ''],
        'no stored word reads as Chat Completions, and nothing stands to be sent');
    assert.equal(api.note(), NOTES.chat_completions);
    assert.match(world.container.textContent, /Test checks a short tool call through the API chosen above\./);
    // An ordinary save of another field is no migration: the key travels alone.
    const key = world.find('[data-connection-field="api_key"]');
    key.value = 'sk-openai-new';
    await world.container.fire('input', { target: key });
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts(), [{ OPENAI_API_KEY: 'sk-openai-new', if_unchanged: { connection_edit: editRevision('openai') } }]);
    assert.equal('OPENAI_API_SURFACE' in world.state.values, false, 'the choice was not written by the way');
    // A press is a draft: it ends what the last Test said of the key as it was, Test asks with it, nothing is saved
    // until Save, and the line says what the option means.
    const verdict = () => [world.find('[data-editor-result]').textContent, keyHeads(world.state.document()).keys.find((head) => head.id === 'openai').chip];
    await pressOn(world.container, '[data-connection-test]');
    assert.deepEqual(verdict(), ['Not ready — No credits', { text: 'Not ready — No credits', tone: 'warn' }]);
    await api.press('responses');
    assert.deepEqual(verdict(), ['', null], 'the verdict was about the draft that was tested');
    assert.deepEqual([api.shown(), api.input().value, api.note()], [['Responses'], 'responses', NOTES.responses]);
    assert.equal(world.posts().length, 1, 'a press writes nothing');
    await pressOn(world.container, '[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai', connection_edit: editRevision('openai'), overrides: { OPENAI_API_SURFACE: 'responses' } });
    // Pressing the option the key already holds undoes the draft: nothing is left to send, and Test asks the saved key.
    await api.press('chat_completions');
    assert.deepEqual([api.shown(), api.input().value], [['Chat Completions'], '']);
    await pressOn(world.container, '[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai', connection_edit: editRevision('openai'), overrides: {} });
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.posts().length, 1);
    assert.equal(world.find('[data-editor-result]').textContent, 'Nothing changed.');
    // The deliberate change: one key in the body, and the page shows what is stored after it.
    await api.press('responses');
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts().at(-1), { OPENAI_API_SURFACE: 'responses', if_unchanged: { connection_edit: editRevision('openai') } });
    assert.match(world.find('[data-editor-result]').textContent, /^Saved/);
    assert.deepEqual([apiStrip(world.container).shown(), apiStrip(world.container).input().value], [['Responses'], 'responses']);
    assert.equal(world.state.values.OUROBOROS_MODEL, 'openai::gpt-kept', 'the model a role names is left as it was');
    assert.match(keyHeads(world.state.document()).keys.find((head) => head.id === 'openai').meta, /^Responses API · Main$/);
    // Back to the earlier API is stored as its own word: the key now has a choice on record.
    await apiStrip(world.container).press('chat_completions');
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts().at(-1), { OPENAI_API_SURFACE: 'chat_completions', if_unchanged: { connection_edit: editRevision('openai') } });
    page.unmount();
});

test('a new OpenAI key starts on Responses and stores it with the key; the proposal is never sent alone', async (t) => {
    const world = server(t);
    // The built-in key that holds nothing yet (More providers): the strip proposes Responses.
    let page = await world.mount('accounts/key/openai');
    let api = apiStrip(world.container);
    assert.deepEqual([api.shown(), api.input().value, api.note()], [['Responses'], 'responses', NOTES.responses]);
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.posts().length, 0, 'a proposal nobody pressed is stored with the key, never alone');
    assert.equal(world.find('[data-editor-result]').textContent, 'Nothing changed.');
    await pressOn(world.container, '[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai', connection_edit: editRevision('openai'), overrides: { OPENAI_API_SURFACE: 'responses' } }, 'Test asks through what a save would store');
    const key = world.find('[data-connection-field="api_key"]');
    key.value = 'sk-openai-first';
    await world.container.fire('input', { target: key });
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts(), [{ OPENAI_API_KEY: 'sk-openai-first', OPENAI_API_SURFACE: 'responses',
        if_unchanged: { connection_edit: editRevision('openai') } }]);
    assert.deepEqual(apiStrip(world.container).shown(), ['Responses']);
    page.unmount();
    // A key added beside it, the provider chosen first: its row carries the word.
    page = await world.mount('accounts/key/new');
    assert.equal(world.find('[data-connection-choice]'), null, 'a kind without the choice draws no strip');
    Object.assign(world.find('[data-key-kind]'), { value: 'openai' });
    await world.container.fire('change', { target: world.find('[data-key-kind]') });
    api = apiStrip(world.container);
    assert.deepEqual([api.shown(), api.input().value], [['Responses'], 'responses']);
    world.find('[data-connection-label]').value = 'Work account';
    world.find('[data-connection-field="api_key"]').value = 'sk-work';
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS.at(-1), { kind: 'openai', name: 'work-account', label: 'Work account', api_key: 'sk-work', api_surface: 'responses' });
    page.unmount();
    // The owner may start a new key on the earlier API: that press is stored as its own word.
    page = await world.mount('accounts/key/new');
    Object.assign(world.find('[data-key-kind]'), { value: 'openai' });
    await world.container.fire('change', { target: world.find('[data-key-kind]') });
    await apiStrip(world.container).press('chat_completions');
    world.find('[data-connection-label]').value = 'Old tools';
    world.find('[data-connection-field="api_key"]').value = 'sk-old';
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.posts().at(-1).OUROBOROS_CONNECTIONS.at(-1).api_surface, 'chat_completions');
    page.unmount();
    // Beside an older setup (the legacy base address this key reaches) the built-in key starts on the earlier API, as
    // the server seeds it, and the word shown is stored with the key.
    const older = server(t, { values: { OPENAI_BASE_URL: 'http://127.0.0.1:8080/v1' } });
    page = await older.mount('accounts/key/openai');
    api = apiStrip(older.container);
    assert.deepEqual([api.shown(), api.input().value, api.input().dataset.seeded], [['Chat Completions'], 'chat_completions', '1']);
    const reached = older.find('[data-connection-field="api_key"]');
    reached.value = 'sk-openai-legacy';
    await older.container.fire('input', { target: reached });
    await pressOn(older.container, '[data-editor-save]');
    assert.deepEqual(older.posts(), [{ OPENAI_API_KEY: 'sk-openai-legacy', OPENAI_API_SURFACE: 'chat_completions',
        if_unchanged: { connection_edit: editRevision('openai') } }]);
    page.unmount();
});

test('named OpenAI keys choose on their own; an unknown stored word is said; the environment\'s and the organization\'s keys keep the rule', async (t) => {
    const world = server(t, { values: { OPENAI_API_KEY: 'sk-openai-real', OPENAI_API_SURFACE: 'responses', OUROBOROS_CONNECTIONS: [
        { kind: 'openai', name: 'work', label: 'Work account', api_key: 'sk-work' },
        { kind: 'openai', name: 'lab', label: 'Lab', api_key: 'sk-lab', api_surface: 'responses' },
        { kind: 'openai', name: 'odd', label: 'Odd', api_key: 'sk-odd', api_surface: 'Response' }] } });
    const metaOf = (id) => keyHeads(world.state.document()).keys.find((head) => head.id === id).meta;
    assert.deepEqual(['openai', 'openai@work', 'openai@lab', 'openai@odd'].map(metaOf),
        ['Responses API · No role uses it', 'Chat Completions API · No role uses it', 'Responses API · No role uses it', 'Unknown API · No role uses it']);
    assert.equal(keyHeads(world.state.document()).keys.find((head) => head.id === 'openrouter').meta, 'Main', 'a kind without the choice says nothing of it');
    // The key saved before the choice: its own row changes, the others and the built-in key stay as they were.
    let page = await world.mount('accounts/key/openai/work');
    let api = apiStrip(world.container);
    assert.deepEqual([api.shown(), api.input().value], [['Chat Completions'], '']);
    world.find('[data-connection-label]').value = 'Work';
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS[0], { kind: 'openai', name: 'work', label: 'Work', api_key: MASK }, 'renaming it writes no choice');
    await apiStrip(world.container).press('responses');
    await pressOn(world.container, '[data-connection-test]');
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai', connection: 'work', connection_edit: editRevision('openai@work'), overrides: { api_surface: 'responses' } });
    await pressOn(world.container, '[data-editor-save]');
    assert.deepEqual(world.posts().at(-1).OUROBOROS_CONNECTIONS.map((row) => row.api_surface), ['responses', 'responses', 'Response']);
    assert.equal(world.state.values.OPENAI_API_SURFACE, 'responses');
    page.unmount();
    // A stored word that is neither option: neither is shown pressed, the line says so, and nothing travels by itself.
    page = await world.mount('accounts/key/openai/odd');
    api = apiStrip(world.container);
    assert.deepEqual([api.shown(), api.marked(), api.tone()], [[], [], 'error']);
    assert.equal(api.note(), 'Saved value “Response” is none of these. Choose one.');
    await api.press('responses');
    assert.deepEqual([api.shown(), api.tone(), api.note()], [['Responses'], '', NOTES.responses]);
    await pressOn(world.container, '[data-editor-save]');
    assert.equal(world.posts().at(-1).OUROBOROS_CONNECTIONS[2].api_surface, 'responses');
    page.unmount();
    // The server's refusal of a word is said on the page and the pressed option stays.
    page = await world.mount('accounts/key/openai');
    await apiStrip(world.container).press('chat_completions');
    world.state.refuse = [{ saved: false, error: 'OPENAI_API_SURFACE must be chat_completions or responses.' }, 400];
    await pressOn(world.container, '[data-editor-save]');
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved\. OPENAI_API_SURFACE must be chat_completions or responses\./);
    assert.deepEqual(apiStrip(world.container).shown(), ['Chat Completions']);
    page.unmount();

    // A key the environment provides, with no word in the document, is an existing key: Chat Completions, not the seed.
    const fromEnvironment = server(t, { values: { OPENAI_API_KEY: '' } });
    const document = fromEnvironment.state.document;
    fromEnvironment.state.document = () => {
        const answer = document();
        Object.assign(answer._meta.connections.find((entry) => entry.id === 'openai'), { configured: true, source: 'environment' });
        return answer;
    };
    page = await fromEnvironment.mount('accounts/key/openai');
    api = apiStrip(fromEnvironment.container);
    assert.deepEqual([api.shown(), api.input().value, api.input().dataset.fresh || ''], [['Chat Completions'], '', '']);
    assert.equal(keyHeads(fromEnvironment.state.document()).keys.find((head) => head.id === 'openai').meta, 'From the environment · Chat Completions API · No role uses it');
    page.unmount();

    // The organization's Supervisor sends through the key: the choice is shown, never changed.
    const managed = server(t, { values: { OPENAI_API_KEY: 'sk-openai-real' } });
    const plain = managed.state.document;
    managed.state.document = () => ({ ...plain(), _meta: { ...plain()._meta, policy_state: { deployment: {
        checker: { connections: ['openai'], fields: ['OPENAI_BASE_URL'] } } } } });
    page = await managed.mount('accounts/key/openai');
    api = apiStrip(managed.container);
    assert.deepEqual([api.shown(), api.held()], [['Chat Completions'], [true, true]]);
    assert.equal(managed.find('[data-editor-save]'), null);
    const legacy = managed.find('[data-settings-fold]');
    assert.equal(legacy.querySelector('[data-setting-control]').readOnly, true);
    assert.match(legacy.textContent, /Legacy OpenAI Base URL: set by your organization/);
    page.unmount();
});

test('the wizard\'s flat OpenAI key: a key typed where none was starts on Responses, a configured one keeps what it stored', async () => {
    const fields = [{ id: 'openrouter-key', stateKey: 'openrouterKey', settingKey: 'OPENROUTER_API_KEY' },
        { id: 'openai-key', stateKey: 'openaiKey', settingKey: 'OPENAI_API_KEY' }];
    const mounted = ({ initial, held }) => {
        const state = { ...initial };
        let edits = 0;
        const choices = createFlatKeyChoices({ state, initial, providerFields: fields, held, onChange: () => { edits += 1; } });
        const root = new Stub('div');
        root.innerHTML = `<input id="openai-key">${choices.html('OPENAI_API_KEY')}`;
        choices.bind(root);
        const holder = root.querySelector('[data-flat-key-choice]');
        const type = async (text) => { state.openaiKey = text; await root.querySelector('#openai-key').fire('input', { target: { value: text } }); };
        return { state, choices, root, holder, api: apiStrip(holder), type, edits: () => edits };
    };
    assert.equal(createFlatKeyChoices({ state: {}, providerFields: fields }).html('OPENROUTER_API_KEY'), '', 'a kind without the choice draws nothing');
    // A fresh install: the strip waits for a key, comes with it on Responses, and the draft stores the word with the key.
    let wizard = mounted({ initial: { openaiKey: '', openaiApiSurface: '' } });
    assert.equal(wizard.holder.hidden, true);
    assert.deepEqual([wizard.choices.draft(), wizard.choices.words('openaiKey')], [{}, []], 'no key, no choice');
    await wizard.type('sk-typed');
    assert.equal(wizard.holder.hidden, false);
    assert.deepEqual([wizard.api.shown(), wizard.choices.draft(), wizard.choices.words('openaiKey')], [['Responses'], { OPENAI_API_SURFACE: 'responses' }, ['Responses API']]);
    await wizard.api.press('chat_completions');
    assert.deepEqual([wizard.api.shown(), wizard.choices.draft(), wizard.edits()], [['Chat Completions'], { OPENAI_API_SURFACE: 'chat_completions' }, 1]);
    assert.match(wizard.choices.html('OPENAI_API_KEY'), /class="ui-segment active" data-connection-choice-value="chat_completions" aria-pressed="true"/, 'a later render draws the pressed option');
    await wizard.type('');
    assert.deepEqual([wizard.holder.hidden, wizard.choices.draft()], [true, {}], 'the key gone, its choice is no part of the draft');
    // An install that already has a key (the bootstrap's configured marker, from the document or the environment) and
    // no stored word: Chat Completions, and an untouched choice sends nothing.
    wizard = mounted({ initial: { openaiKey: '***configured***' } });
    assert.deepEqual([wizard.holder.hidden, wizard.api.shown(), wizard.choices.draft(), wizard.choices.words('openaiKey')],
        [false, ['Chat Completions'], {}, ['Chat Completions API']]);
    await wizard.type('sk-replaced');
    assert.deepEqual([wizard.api.shown(), wizard.choices.draft()], [['Chat Completions'], {}], 'replacing its key does not switch it');
    await wizard.api.press('responses');
    assert.deepEqual(wizard.choices.draft(), { OPENAI_API_SURFACE: 'responses' });
    await wizard.api.press('chat_completions');
    assert.deepEqual([wizard.choices.draft(), wizard.state.openaiApiSurface], [{}, ''], 'pressed back, nothing is left to send');
    // A stored word is kept as it is; the organization's key shows it and takes no press.
    wizard = mounted({ initial: { openaiKey: '***configured***', openaiApiSurface: 'responses' }, held: (kind, key) => kind === 'openai' && key === 'OPENAI_API_SURFACE' });
    assert.deepEqual([wizard.api.shown(), wizard.api.held(), wizard.choices.draft()], [['Responses'], [true, true], {}]);
    // The setup contract lists the stored word as a field of its own: it is this strip, never a text field.
    const listed = createFlatKeyChoices({ state: {}, providerFields: [...fields, { id: 'openai-api-surface', stateKey: 'openaiApiSurface', settingKey: 'OPENAI_API_SURFACE' }] });
    assert.deepEqual([listed.owns({ settingKey: 'OPENAI_API_SURFACE' }), listed.owns({ settingKey: 'OPENAI_API_KEY' })], [true, false]);
    // Beside an older setup a typed key starts on the earlier API, and the draft stores that word with it.
    wizard = mounted({ initial: { openaiKey: '', legacyCompatibleBaseUrl: 'http://127.0.0.1:8080/v1' } });
    await wizard.type('sk-typed');
    assert.deepEqual([wizard.api.shown(), wizard.choices.draft()], [['Chat Completions'], { OPENAI_API_SURFACE: 'chat_completions' }]);
    // The profile a proposal on one key takes is that key's own choice: the built-in key's as the draft holds it, an
    // added key's as its row stores it (connectionDefaults asks per key, never one table for the whole kind).
    wizard = mounted({ initial: { openaiKey: '', connections: [] } });
    wizard.state.connections = [{ kind: 'openai', name: 'lab', api_surface: 'responses' }, { kind: 'openai', name: 'old' }];
    assert.equal(wizard.choices.profileOf('openai'), '', 'no OpenAI key in the draft: the kind\'s own');
    await wizard.type('sk-typed');
    assert.equal(wizard.choices.profileOf('openai'), 'openai-responses');
    assert.deepEqual([wizard.choices.profileOf('openai', 'lab'), wizard.choices.profileOf('openai', 'old')], ['openai-responses', ''],
        'an added key answers by its own stored word; none is the earlier API');
    await wizard.api.press('chat_completions');
    assert.equal(wizard.choices.profileOf('openai'), '', 'the earlier API proposes the kind\'s own defaults');
    assert.equal(wizard.choices.profileOf('anthropic', 'corp'), '', 'a kind without the choice has one profile');
});

test('a key saved, turned off or removed names the rows that still point at a key which cannot send; none, nothing is added', () => {
    const references = [{ setting: 'OUROBOROS_MODEL_LIGHT', route: 'openai@work::gpt-light', connection: 'openai@work' },
        { setting: 'OUROBOROS_MODEL_FALLBACKS', entry: '2', route: 'anthropic::claude-a', connection: 'anthropic' },
        { setting: 'OUROBOROS_MAIN_CHAT_MODEL', route: 'openai@work::gpt-chat', connection: 'openai@work' },
        { setting: 'OUROBOROS_MODEL_SAFETY_RECHECK', route: 'openai@work::gpt-check', connection: 'openai@work' }];
    const saved = { state: 'saved', effect: 'next_call', withheld: 'structure', message: '', code: '', references };
    assert.deepEqual(referencesLine(saved), { tone: 'warn',
        text: 'Still naming a key that was removed or turned off, so they cannot send: '
            + 'Light (OpenAI · work), Fallback 2 (Anthropic), Main chat (OpenAI · work), Second check (OpenAI · work)' });
    assert.match(editorLine(saved).text, /^Saved.*Still naming a key that was removed or turned off, so they cannot send: Light \(OpenAI · work\)/);
    // The read's keys give a key its own label.
    assert.match(referencesLine(saved, [{ id: 'openai@work', label: 'Work account' }]).text, /Light \(Work account\)/);
    assert.equal(editorLine(saved).tone, 'warn');
    const clean = { ...saved, references: [] };
    assert.deepEqual(referencesLine(clean), {});
    assert.doesNotMatch(editorLine(clean).text, /Still naming/);
});

test('a key turned off, added or removed on its page while a role names a key that cannot send: the line names it by its label, and the list says it after the page', async (t) => {
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'work', label: 'Work account', api_key: 'sk-work' },
        { kind: 'openrouter', name: 'research-credits', label: 'Research credits', api_key: 'sk-or-second' }] } });
    const list = await world.mount('accounts');
    // A key's page opens as its own level above the list, which stays underneath to be told what the page did.
    const onPage = async (path, act) => {
        const box = new Stub('div');
        const page = await settingsPageFor(path).mount(box, { path, row: '', ctx: world.ctx });
        await settle();
        await act(box);
        await settle();
        page.unmount();
    };
    const press = (selector) => async (box) => box.fire('click', { target: box.querySelector(selector) });
    const line = () => world.find('[data-entry-result]');
    const naming = 'Still naming a key that was removed or turned off, so they cannot send: Light (OpenAI · Work account)';
    world.state.references = [{ setting: 'OUROBOROS_MODEL_LIGHT', route: 'openai@work::gpt-light', connection: 'openai@work' }];
    // Turned off on its page: the page's line names the key by the label the owner gave it, not its stored name.
    await onPage('accounts/key/openai/work', async (box) => {
        await press('[data-key-toggle]')(box);
        await settle();
        assert.equal(box.querySelector('[data-editor-result]').textContent, naming);
        assert.equal(box.querySelector('[data-editor-result]').dataset.tone, 'warn');
    });
    // A key added meanwhile: the list says what was added and the roles still unable to send.
    await onPage('accounts/key/new', async (box) => {
        box.querySelector('[data-connection-label]').value = 'Night batch';
        box.querySelector('[data-connection-field="api_key"]').value = 'sk-or-third';
        await press('[data-editor-save]')(box);
    });
    assert.equal(line().textContent, `Added OpenRouter · Night batch. ${naming}`);
    assert.equal(line().dataset.tone, 'warn');
    await onPage('accounts/key/openai/work', press('[data-editor-remove]'));
    assert.equal(line().textContent, `Removed OpenAI · Work account. ${naming}`);
    assert.equal(line().dataset.tone, 'warn');
    // Nothing names the next one: the line says only what was removed, in the plain colour.
    world.state.references = null;
    await onPage('accounts/key/openrouter/research-credits', press('[data-editor-remove]'));
    assert.equal(line().textContent, 'Removed OpenRouter · Research credits.');
    assert.notEqual(line().dataset.tone, 'warn');
    list.unmount();
});


// W2 (rl-20261126T182402-74fd5ad4e9aa): a refused inventory is no fact about the engine's readiness, and the list
// keeps its own read; a stale 'running' row may not promise a daemon that stopped, nor hide what the engine said.
test('a daemon that stopped since the list last knew it: the refused inventory reads the status again and offers the start', async (t) => {
    const world = server(t);
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();   // as a provider's visit left the store: the engine serving, the accounts read
    world.state.status = statusAnswer({ daemon: { state: 'stale', runtime: { state: 'ready' } }, reads: 'not_read' });
    world.state.inventoryRefused = true;   // the daemon has stopped since: the engine's inventory is refused
    const list = await world.mount('accounts');
    await settle();
    const line = () => world.find('[data-programs-unknown]');
    assert.equal(line().hidden, false);
    const press = line().querySelector('[data-program-action="find"]');
    assert.ok(press, 'the start stands again: a stopped daemon is not masked by the row an older visit left');
    assert.equal(press.textContent, 'Show programs to install (starts the agent daemon)');
    assert.equal(world.find('[data-accounts-check]').hidden, false, 'the list keeps its one read');
    const status = () => world.state.calls.filter((call) => call.path === '/api/claudexor/status' && !call.url.includes('view=quota'));
    assert.ok(status().length > 1, 'the refused inventory read the status once more, so no stale row decides');
    assert.deepEqual(world.state.calls.filter((call) => /wake|login|operations/.test(call.path)), [], 'and started nothing by itself');
    list.unmount();
});

test('the list follows an engine\'s recovery by itself, and arms no poll once the engine serves', async (t) => {
    const daemon = { state: 'running', engine_version: '3.8.0', servingMode: 'recovery_only', runtime: { state: 'ready' } };
    const world = server(t, { status: statusAnswer({ daemon }) });
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();
    const list = await world.mount('accounts');
    const line = () => world.find('[data-accounts-engine]').textContent;
    assert.match(line(), /^Claudexor is recovering after its start and takes no new work until it is ready\. This page updates by itself\./);
    // Its programs wait with it: nothing the engine must refuse is asked, no failure is shown and no press is offered.
    await settle();
    const programs = () => world.find('[data-programs-unknown]');
    const inventories = () => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses');
    assert.equal(programs().textContent, 'Programs to install are read here once Claudexor is ready.');
    assert.equal(programs().hidden, false);
    assert.deepEqual(inventories(), []);
    assert.equal(claudexorStatus.polling, true, 'the page does what its line says');
    world.state.status = statusAnswer();
    await claudexorStatus.refresh();
    await settle();
    assert.doesNotMatch(line(), /recovering/);
    assert.equal(claudexorStatus.polling, false);
    assert.equal(programs().hidden, true, 'the programs are read once the engine serves');
    assert.deepEqual(inventories().map((call) => call.url.includes('fresh=true')), [true]);
    list.unmount();
});

test('a list opened on a held recovery reads the programs when the very next status says the engine serves', async (t) => {
    const recovering = { state: 'running', engine_version: '3.8.0', servingMode: 'recovery_only', runtime: { state: 'ready' } };
    const world = server(t, { status: statusAnswer({ daemon: recovering }) });
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();
    world.state.status = statusAnswer();  // the recovery ended while no list was open
    const list = await world.mount('accounts');
    await settle();
    assert.equal(world.find('[data-programs-unknown]').hidden, true, 'no press is asked for');
    assert.deepEqual(world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses')
        .map((call) => call.url.includes('fresh=true')), [true]);
    list.unmount();
});

test('a press that finds the engine recovering ends with the true sentence, and the programs follow the recovery', async (t) => {
    const recovering = statusAnswer({ daemon: { state: 'running', servingMode: 'recovery_only', runtime: { state: 'ready' } } });
    const world = server(t, { status: statusAnswer({ daemon: { state: 'stale', runtime: { state: 'ready' } }, reads: 'not_read' }) });
    t.after(() => { destroyHarnessAccounts(); });
    world.state.inventoryRefused = true;
    await claudexorStatus.refresh();
    const list = await world.mount('accounts');
    await settle();
    const programs = () => world.find('[data-programs-unknown]');
    assert.match(programs().textContent, /Program inspection unavailable/);
    world.state.inventoryRefused = false;
    world.state.onWake = () => { world.state.status = recovering; };
    world.state.wakeAnswer = () => response({ error: 'daemon_recovery_only: still recovering', code: 'daemon_recovery_only' }, 503);
    world.container.fire('click', { target: programs().querySelector('[data-program-action="find"]') });
    await settle();
    assert.equal(programs().textContent, 'Programs to install are read here once Claudexor is ready.');
    world.state.status = statusAnswer();
    await claudexorStatus.refresh();
    await settle();
    assert.equal(programs().hidden, true, 'the refusal of the stopped engine does not outlive the recovery');
    list.unmount();
});

test('a refusal between two states is read once more by the first status that serves, never in a loop and never off screen', async (t) => {
    const serving = statusAnswer();
    const recovering = statusAnswer({ daemon: { state: 'running', servingMode: 'recovery_only', runtime: { state: 'ready' } } });
    const refusal = (world) => { world.state.inventoryRefused = 'recovery only'; world.state.inventoryCode = 'daemon_recovery_only'; };
    const inventories = (world) => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses').map((call) => call.url.includes('fresh=true'));
    const programs = (world) => world.find('[data-programs-unknown]');
    t.after(() => { destroyHarnessAccounts(); });
    // The start is refused, and the status asked after it already says that the engine serves.
    let world = server(t, { status: statusAnswer({ daemon: { state: 'stale', runtime: { state: 'ready' } }, reads: 'not_read' }) });
    world.state.inventoryRefused = true;
    await claudexorStatus.refresh();
    let list = await world.mount('accounts');
    await settle();
    let before = inventories(world).length;
    world.state.onWake = () => { world.state.status = serving; world.state.inventoryRefused = false; };
    world.state.wakeAnswer = () => response({ error: 'daemon_recovery_only: still recovering', code: 'daemon_recovery_only' }, 503);
    world.container.fire('click', { target: programs(world).querySelector('[data-program-action="find"]') });
    await settle();
    assert.deepEqual([inventories(world).slice(before), programs(world).hidden, world.state.wakes], [[true], true, 1], 'no second press is needed');
    list.unmount();
    // The list of programs is refused while the status, before and after, says that the engine serves.
    for (const again of [false, true]) {
        world = server(t);
        refusal(world);
        await claudexorStatus.refresh();
        world.ctx.onScreen = () => world.shown;
        world.shown = false;
        list = await world.mount('accounts');
        await settle();
        before = inventories(world).length;
        await claudexorStatus.refresh();
        await settle();
        assert.equal(inventories(world).length, before, 'a list nobody sees reads nothing');
        world.shown = true;
        if (!again) world.state.inventoryRefused = false;
        await claudexorStatus.refresh();
        await settle();
        assert.deepEqual([inventories(world).slice(before), programs(world).hidden], [[true], !again]);
        for (let round = 0; round < 3; round += 1) { await claudexorStatus.refresh(); await settle(); }
        assert.equal(inventories(world).length, before + 1, 'a second refusal asks for no third');
        list.unmount();
    }
    // Check asks for both at once. The status it began before the refusal answers late that the engine serves: only the
    // one asked after the refusal may spend the read.
    world = server(t);
    await claudexorStatus.refresh();
    list = await world.mount('accounts');
    await settle();
    refusal(world);
    world.state.status = recovering;
    const answer = globalThis.fetch;
    let late = null;
    globalThis.fetch = (url, init) => (!late && String(url).split('?')[0] === '/api/claudexor/status' && !String(url).includes('view=quota')
        ? new Promise((resolve) => { late = () => resolve(response(serving)); }) : answer(url, init));
    before = inventories(world).length;
    world.container.fire('click', { target: world.find('[data-accounts-check]') });
    await settle();
    assert.deepEqual(inventories(world).slice(before), [true], 'refused, while the older status is still on its way');
    late();
    await settle();
    assert.equal(inventories(world).length, before + 1, 'the older status spends nothing');
    world.state.status = serving;
    world.state.inventoryRefused = false;
    await claudexorStatus.refresh();
    await settle();
    assert.deepEqual([inventories(world).slice(before), programs(world).hidden], [[true, true], true]);
    list.unmount();
    // The recovery refuses every read: the list offers no Check for it, and polls also while the engine says nothing yet.
    world = server(t, { status: recovering });
    await claudexorStatus.refresh();
    list = await world.mount('accounts');
    await settle();
    assert.equal(world.find('[data-accounts-check]').hidden, true);
    world.state.status = statusAnswer({ daemon: { state: 'stale', self_started: true, runtime: { state: 'ready' } }, reads: 'not_read' });
    await claudexorStatus.refresh();
    await settle();
    assert.match(world.find('[data-accounts-engine]').textContent, /not answering yet\. Ouroboros checks again by itself/);
    assert.equal(claudexorStatus.polling, true, 'the page does what its line says');
    list.unmount();
});

test('an account whose own refresh failed loses its share in the bars as in its ring', async (t) => {
    const world = server(t);
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();
    const page = await world.mount('accounts/codex');
    const lit = () => world.find('[data-provider-bars]').children.filter((bar) => !bar.children[0].getAttribute('style').endsWith(':0%')).length;
    const before = lit();
    assert.ok(before > 3);
    const answer = globalThis.fetch;
    globalThis.fetch = (url, init) => (String(url).startsWith('/api/claudexor/quota/refresh') ? Promise.resolve(response({ error: 'Not reached.' }, 502)) : answer(url, init));
    await claudexorStatus.refreshResources({ harness: 'codex', profile_id: 'studio-11' });
    await settle();
    assert.equal(lit(), before - 1);
    page.unmount();
});

test('an engine that serves yet refuses its inventory: its own words stand, the press only reads them again, and the Check stays', async (t) => {
    const world = server(t);   // a fresh load: nobody read the engine yet, and it is serving
    world.state.inventoryRefused = 'Update the app or connect an engine at version 6.0.0 or newer to install or update harness programs.';
    t.after(() => { destroyHarnessAccounts(); });
    const list = await world.mount('accounts');
    await settle();
    const line = () => world.find('[data-programs-unknown]');
    assert.equal(line().hidden, false);
    assert.match(line().textContent, /Program inspection unavailable/);
    assert.match(line().textContent, /at version 6\.0\.0 or newer/, 'what the engine said is not hidden behind a generic start');
    // An engine the client already sees serving is only read again: the press stays — the right side always offers a
    // way past a refusal — promises no start, and the owner's own press asks for a fresh read, not an answer.
    const press = line().querySelector('[data-program-action="find"]');
    assert.ok(press, 'the refusal keeps its own action');
    assert.equal(press.textContent, 'Show programs to install (reads the programs again)');
    const reads = () => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses');
    const before = reads().length;
    world.container.fire('click', { target: press });
    await settle();
    const after = reads().slice(before);
    assert.ok(after.length >= 1, 'the press reads the programs at all');
    assert.ok(after.every((call) => call.url.includes('fresh=true')), 'and asks for a fresh read: an answered cache proves nothing current');
    assert.deepEqual(world.state.calls.filter((call) => /wake|login|operations/.test(call.path)), [], 'and starts nothing: the engine serves already');
    assert.equal(line().hidden, false, 'the refusal stands until a fresh read answers');
    assert.equal(world.find('[data-accounts-check]').hidden, false, 'the refused programs keep the list\'s one read');
    list.unmount();
});

test('a cached answer never hides a standing refusal: its own words, its press and the list\'s own read stay', async (t) => {
    const world = server(t);
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();   // the store answered: from here the list's own read may answer from the cache
    const list = await world.mount('accounts');
    await settle();
    world.state.inventoryRefused = true;   // the engine refuses the inventory...
    world.container.fire('click', { target: world.find('[data-accounts-check]') });   // ...to the owner's own fresh read
    await settle();
    const line = () => world.find('[data-programs-unknown]');
    assert.equal(line().hidden, false, 'the refused fresh read says why a program cannot be seen');
    assert.match(line().textContent, /Program inspection unavailable/);
    // The engine answers again, and the next read is the list's own — a cached 200 (U106) that proves nothing current.
    world.state.inventoryRefused = false;
    world.show('accounts');
    await settle();
    assert.equal(line().hidden, false, 'a cached success does not hide why a program is missing');
    assert.match(line().textContent, /Program inspection unavailable/);
    assert.equal(world.find('[data-accounts-check]').hidden, false, 'nor the list\'s one read that asks again');
    list.unmount();
});

test('the list\'s own read is the way back: it lists a program the refused inventory had hidden, and the focused head keeps focus', async (t) => {
    const absent = (harness) => ({ harness, selection: { path: null, version: null }, newest: { status: 'not_read', source: null },
        updateAvailable: 'cannot_tell', operation: null, actions: { install: { available: true, reason: null, commands: [] } } });
    const world = server(t);
    world.state.inventoryRefused = true;
    t.after(() => { destroyHarnessAccounts(); });
    const list = await world.mount('accounts');
    await settle();
    const heads = () => world.find('[data-provider-rows]').children;
    assert.equal(world.find('[data-accounts-check]').hidden, false, 'a refused inventory leaves the list\'s own read');
    const focused = [];
    const original = NodeStub.prototype.focus;
    NodeStub.prototype.focus = function focusThrough(options) { focused.push(options); original.call(this); };
    t.after(() => { NodeStub.prototype.focus = original; });
    const before = [...heads()];
    const held = before.find((node) => node.dataset.entryId === 'codex').querySelector('[data-entry-open]');
    held.focus();
    world.state.inventoryRefused = false;   // the engine answers now: the same read lists what it had hidden
    world.state.inventory = [absent('opencode')];
    world.container.fire('click', { target: world.find('[data-accounts-check]') });
    await settle();
    assert.deepEqual(heads().map((node) => node.dataset.entryId), ['codex', 'claude', 'cursor', 'agy', 'opencode']);
    // Each head keeps its nodes around the new row, its words said again in place (#3345): the focused control is the
    // one the reader is on, and nothing was taken from it to be given back.
    assert.ok(before.every((node, at) => heads()[at] === node), 'each head keeps its node');
    assert.equal(heads()[0].querySelector('[data-entry-open]'), held);
    assert.equal(globalThis.document.activeElement, held, 'the focused head keeps focus');
    assert.equal(focused.length, 1, 'no focus was moved');
    list.unmount();
});

// W5 (rl-20261126T225718-5d096a3dc84c): an unresolved press is the owner's own way back; the engine's typed
// missing-executable observation is one explained fact, not the same sentence twice; and a press that starts nothing
// says it is reading. Each holds across an inventory that came back refused, empty or shorter.
const unreadable = (harness) => ({ harness,
    selection: { path: null, realPath: null, version: null, versionOutput: null, overrideEnv: null, overrideValue: null },
    newest: { status: 'not_read', source: null }, updateAvailable: 'cannot_tell', releaseNotesUrl: null,
    observedAt: '2026-11-27T02:00:00Z', operation: null,
    actions: { install: { available: true, reason: null, commands: [] }, update: { available: false, reason: 'No program is selected; use Install.', commands: [] },
        exactVersion: { available: false, reason: 'x', commands: [] } } });

test('an install the owner pressed keeps its head across a Back, whatever the next inventory answers', async (t) => {
    const world = server(t);
    world.state.inventory = [unreadable('warp'), unreadable('lume'), unreadable('mote')];
    // One press the engine never received, one it accepted and has not finished, and one the owner never pressed.
    world.state.installAnswer = (body) => (body.harness === 'warp'
        ? response({ error: { code: 'network_lost', message: 'The engine did not answer.' } }, 503) : null);
    t.after(() => { destroyHarnessAccounts(); });
    const list = await world.mount('accounts');
    const heads = () => world.find('[data-provider-rows]').children;
    const head = (id) => heads().find((node) => node.dataset.entryId === id);
    const page = new Stub('div');
    globalThis.document.body.appendChild(page);
    const sends = () => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/operations'
        && call.body?.harness === 'warp');
    let handle = settingsPageFor('accounts/warp').mount(page, { path: 'accounts/warp', row: '', ctx: world.ctx });
    await settle();
    assert.equal(familyAction('warp', 'install'), true);
    await settle();
    assert.equal(sends().length, 1, 'the press went once');
    handle.unmount();
    handle = settingsPageFor('accounts/lume').mount(page, { path: 'accounts/lume', row: '', ctx: world.ctx });
    await settle();
    assert.equal(familyAction('lume', 'install'), true);
    await settle();
    handle.unmount();
    // Back to the list, whose next read answers with an inventory that names no program at all. The rows the owner
    // pressed keep their route, because that route is the only place their request can be retried or carried on; the
    // row nobody pressed is gone, since an inventory that left it out is no fact about it.
    world.state.inventory = [];
    world.show('accounts');
    await settle();
    assert.ok(head('warp'), 'the press the engine never received survives an empty inventory');
    assert.ok(head('lume'), 'and so does the operation still running');
    assert.ok(!head('mote'), 'a program the owner never pressed is no current fact');
    assert.equal(head('warp').dataset.openPath, 'accounts/warp', 'the head is the route back to the row');
    assert.equal(head('warp').querySelector('[data-program-install]'), null, 'and offers no second install');
    assert.equal(head('lume').querySelector('[data-program-install]'), null, 'nor does the running one');
    assert.match(head('lume').textContent, /Installing…/, 'the open operation says itself');
    assert.match(head('warp').textContent, /Install request unconfirmed/,
        'the press without a receipt says itself: nothing confirms that the engine received it');
    assert.doesNotMatch(head('warp').textContent, /Not installed ·?\s*$/);
    // The route works: reopening the head reaches the same request. The list's next read answered with an
    // inventory that names no program at all, so no current absence stands under the press: an Install sent on
    // that answer could be carried out as an Update. The row keeps the request and its reason, and the way on is
    // the read-only Check again, never a Retry.
    handle = settingsPageFor('accounts/warp').mount(page, { path: 'accounts/warp', row: '', ctx: world.ctx });
    await settle();
    const row = () => page.querySelector('[data-family-maintenance="warp"]');
    const control = (action) => row().querySelector(`[data-maintenance-action="${action}"]`);
    const reads = () => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses').length;
    assert.equal(control('rejoin'), null, 'an omission is no current absence to send the press on');
    assert.match(row().textContent, /This Install is not sent again: a fresh read no longer finds the program absent\./,
        'and the row says why the press is withheld');
    assert.equal(control('inspect').textContent, 'Check again', 'the way on is a read-only check');
    assert.equal(sends().length, 1, 'the visit itself sent nothing new');
    // The read-only check reads and starts nothing: the answer still names no program, so the press stays unsent.
    let readsBefore = reads();
    await control('inspect').fire('click');
    await settle();
    assert.equal(reads(), readsBefore + 1, 'Check again is one fresh read of this program');
    assert.equal(sends().length, 1, 'and sends no Install');
    assert.equal(control('rejoin'), null, 'a read that names no absence keeps the reason');
    // A fresh read that names the program absent again is the fact an Install is sent on: the row offers the same
    // request, and nothing is sent until the owner presses it.
    world.state.inventory = [unreadable('warp')];
    readsBefore = reads();
    await control('inspect').fire('click');
    await settle();
    assert.equal(reads(), readsBefore + 1, 'the check reads this program again');
    assert.equal(sends().length, 1, 'and the read itself starts nothing');
    assert.equal(control('rejoin').textContent, 'Retry same request', 'the row the head leads to offers the same request again');
    await control('rejoin').fire('click');
    await settle();
    assert.equal(sends().length, 2, 'and the owner\'s retry went');
    assert.equal(sends()[1].key, sends()[0].key, 'under the same key: the press is rejoined, never replaced');
    assert.deepEqual(sends()[1].body, sends()[0].body, 'and with the same body: the retained request, never a second Install');
    handle.unmount();
    list.unmount();
});

test('an engine whose reported executable is gone says so once: explained on its own line, not repeated in the section', async (t) => {
    const world = server(t);
    world.state.executableGone = '/Applications/Moved.app/Contents/Frameworks/node-standalone/bin/node';
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();   // the engine answers its status; only the program read is refused
    const list = await world.mount('accounts');
    await settle();
    const line = () => world.find('[data-programs-unknown]');
    const engine = () => world.find('[data-accounts-engine]');
    assert.match(engine().textContent, /executable reported by the last program inspection is no longer present/, 'the typed observation is explained where it belongs');
    assert.equal((world.container.textContent.match(/no longer present/g) || []).length, 1, 'said once on the tab');
    assert.doesNotMatch(line().textContent, /ENOENT/, 'the programs section does not repeat the raw sentence');
    assert.match(line().textContent, /If a program is missing, Connect tries to install it first\./, 'and still says its part');
    assert.ok(line().querySelector('[data-program-action="find"]'), 'the way back stands');
    assert.equal(line().querySelector('[data-program-action="find"]').textContent, 'Show programs to install (reads the programs again)',
        'the engine serves: the press promises only a read');
    assert.equal(world.find('[data-accounts-check]').hidden, false, 'the refusal keeps the list\'s one read');
    // And it is a real fresh read that retires it: the engine-wide current answer speaks again, and the tab stops.
    // saying anything about an observation the engine no longer makes.
    world.state.executableGone = null;
    world.state.inventory = [unreadable('gast')];
    world.container.fire('click', { target: world.find('[data-accounts-check]') });
    await settle();
    assert.doesNotMatch(world.find('[data-accounts-engine]').textContent, /no longer present/, 'a fresh answered read retires it');
    assert.doesNotMatch(world.container.textContent, /no longer present/);
    list.unmount();
});

test('the press behind a standing refusal is one fresh read that starts nothing, and says it is checking programs', async (t) => {
    const world = server(t);
    world.state.inventoryRefused = 'Update the app or connect an engine at version 6.0.0 or newer to install or update harness programs.';
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();   // the engine answering, no error on the store
    const list = await world.mount('accounts');
    await settle();
    const line = () => world.find('[data-programs-unknown]');
    const reads = () => world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/harnesses');
    const before = reads().length;
    world.container.fire('click', { target: line().querySelector('[data-program-action="find"]') });
    assert.match(line().textContent, /Checking programs/, 'while a read that starts nothing runs, the note says what it is doing');
    assert.doesNotMatch(line().querySelector('[data-program-action="find"]').textContent, /Starting the agent daemon/,
        'and it never claims a start the press is not making');
    await settle();
    const after = reads().slice(before);
    assert.equal(after.length, 1, 'one read per press');
    assert.ok(after.every((call) => call.url.includes('fresh=true')), 'and it is the fresh one the press asked for');
    assert.deepEqual(world.state.calls.filter((call) => /\/api\/claudexor\/(wake|login|maintenance\/operations)/.test(call.path)), [],
        'an answering engine is read again, never started');
    assert.doesNotMatch(line().textContent, /Checking programs/, 'the words go when the read answers');
    // A `running` the store kept behind its own failed status read proves nothing: the press says the start it will do,
    // and does it, rather than quietly waiting on a daemon nobody confirmed.
    world.state.statusRefused = true;
    world.container.fire('click', { target: world.find('[data-accounts-check]') });
    await settle();
    const press = line().querySelector('[data-program-action="find"]');
    assert.doesNotMatch(press.textContent, /reads the programs again/, 'the retained row no longer signs a mere read');
    assert.match(press.textContent, /the agent daemon/, 'and the press is the labelled start');
    const wakes = world.state.wakes;
    world.container.fire('click', { target: press });
    await settle();
    assert.equal(world.state.wakes, wakes + 1, 'one start');
    list.unmount();
});

test('a refusal of a row the newest answered inventory left out is not the section\'s fact', async (t) => {
    const world = server(t);
    world.state.inventory = [unreadable('gast')];
    t.after(() => { destroyHarnessAccounts(); });
    await claudexorStatus.refresh();
    const list = await world.mount('accounts');
    await settle();
    // A whole-inventory refusal the session still carries from an earlier read is retired only by a current answered
    // one: this test's own fresh Check gives a clean start, so what follows is this scenario's, not a neighbour's.
    world.container.fire('click', { target: world.find('[data-accounts-check]') });
    await settle();
    assert.match(world.find('[data-provider-rows]').textContent, /Gast|gast/, 'the program stood in the list');
    // The press reads that one program fresh, and this read is refused: the refusal stands as that row's own fact.
    world.state.inventoryRefused = true;
    const page = new Stub('div');
    globalThis.document.body.appendChild(page);
    const handle = settingsPageFor('accounts/gast').mount(page, { path: 'accounts/gast', row: '', ctx: world.ctx });
    await settle();
    assert.equal(familyAction('gast', 'install'), true);
    await settle();
    assert.equal(world.state.calls.filter((call) => call.path === '/api/claudexor/maintenance/operations').length, 0,
        'a read that did not answer sends no install');
    handle.unmount();
    // The list's own next read answers the whole inventory and simply does not include that program: the row is not a
    // live row any more, so the refusal its own read left says nothing about this list, and the section falls away.
    world.state.inventoryRefused = false;
    world.state.inventory = [];
    world.show('accounts');
    await settle();
    assert.equal(world.find('[data-programs-unknown]').hidden, true, 'the omitted row holds no warning here');
    assert.doesNotMatch(world.container.textContent, /Program inspection unavailable/);
    assert.equal(world.find('[data-accounts-check]').hidden, true, 'and the list has nothing left to read again');
    list.unmount();
});

// ── R4: a Kimi Code key's Test, a key the launch holds, and the membership wording ─────────────────────────────
const KIMI_ROW = { kind: 'openai-compatible', name: 'kimi-code', label: 'Kimi Code', base_url: 'https://api.kimi.ai/coding/v1',
    api_key: 'fixture-membership-key', profile: 'kimi-code' };
const PLAIN_ROW = { kind: 'openai-compatible', name: 'plain', label: 'Plain', base_url: 'https://compatible.example/v1', api_key: 'fixture-plain-key' };

test('key usage lists the Main chat choice apart from Settings roles and excludes local routes', async (t) => {
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [KIMI_ROW, PLAIN_ROW],
        OUROBOROS_MODEL: 'openai-compatible@plain::local-main', USE_LOCAL_MAIN: true,
        OUROBOROS_MAIN_CHAT_MODEL: 'openai-compatible@kimi-code::k3.1-pro',
    } });
    const read = world.state.document;
    world.state.document = () => {
        const doc = read();
        doc._meta.setup_contract.modelSlots[0].settingsToggleId = 's-local-main';
        return doc;
    };
    const meta = (name) => keyHeads(world.state.document()).keys.find(key => key.name === name).meta;
    assert.match(meta(KIMI_ROW.name), / · Main chat$/);
    assert.equal(meta(PLAIN_ROW.name), 'No role uses it');
    const key = await world.mount('accounts/key/openai-compatible/kimi-code');
    assert.equal(world.find('[data-key-lead]').textContent, 'Main chat.');
    key.unmount();
    world.state.values.OUROBOROS_MAIN_CHAT_MODEL += ' (local)';
    assert.match(meta(KIMI_ROW.name), / · No role uses it$/);
    // The explicit network lane wins even when the native model ID ends in the same text.
    Object.assign(world.state.values, { USE_LOCAL_MAIN: false, OUROBOROS_MODEL: 'openai-compatible@plain::native (local)' });
    assert.equal(meta(PLAIN_ROW.name), 'Main');
});

test('one Kimi page: each link preselects its plan, a new key switches plan in place, and each plan saves its own key that keeps it', async (t) => {
    const { KIMI_CODE } = await import('../modules/kimi_code_preset.js');
    const { KIMI_PAYG } = await import('../modules/kimi_payg_preset.js');
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [KIMI_ROW] } });
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const plans = () => world.container.querySelectorAll('[data-kimi-plan-value]');
    const press = async (target) => { await world.container.fire('click', { target }); await settle(); };
    const form = () => [plans().filter((plan) => plan.getAttribute('aria-pressed') === 'true').map((plan) => plan.dataset.kimiPlanValue),
        world.find('[data-connection-label]').value, field('base_url').value, field('base_url').readOnly, world.find('[data-key-lead]').textContent];
    // The pay-as-you-go link opens on its plan: its address, key, words, and no Test before the key is saved.
    const draft = await world.mount('accounts/key/new/kimi-payg');
    assert.deepEqual(plans().map((plan) => [plan.textContent, plan.disabled]), [['Membership', false], ['Pay as you go', false]]);
    assert.deepEqual(form(), [['kimi-payg'], 'Kimi Open Platform', KIMI_PAYG.baseUrl, true, 'Connect your Kimi Open Platform API key.']);
    const says = (...words) => words.forEach((word) => assert.ok(world.container.textContent.includes(word), word));
    says('Billed per token on Kimi Open Platform.', 'Open Platform API key', 'Test makes one request billed per token', 'Kimi Code membership keys do not work here.');
    assert.equal(world.find('[data-connection-test]'), null);
    // Another plan on the new key: its own address, name and words; the key typed for the other plan is not carried over.
    field('api_key').value = 'synthetic-platform-key';
    await world.container.fire('input', { target: field('api_key') });
    await press(plans()[0]);
    assert.deepEqual(form(), [['kimi-code'], 'Kimi Code', KIMI_CODE.baseUrl, true, 'Connect your Kimi Code membership key.']);
    assert.equal(field('api_key').value, '', 'a key typed for one plan never goes to the other');
    says('Uses your Kimi Code membership and its usage limits.', 'Membership key', 'Test makes one request on your membership', 'official terms');
    assert.doesNotMatch(world.container.textContent, /billed per token/i);
    await press(plans()[1]);
    assert.deepEqual([form()[0], field('api_key').value], [['kimi-payg'], '']);
    assert.equal(world.posts().length, 0, 'choosing a plan writes nothing');
    field('api_key').value = 'synthetic-platform-key';
    await world.container.fire('input', { target: field('api_key') });
    await press(world.find('[data-editor-save]'));
    const [code, payg] = world.state.values.OUROBOROS_CONNECTIONS;
    assert.deepEqual(code, KIMI_ROW, 'the membership key is untouched');
    assert.deepEqual([payg.profile, payg.base_url, payg.label, payg.api_key], ['kimi-payg', KIMI_PAYG.baseUrl, 'Kimi Open Platform', 'synthetic-platform-key']);
    assert.notEqual(payg.name, code.name);
    draft.unmount();
    // The list says what pays for each key, whatever its name.
    const list = await world.mount('accounts');
    const heads = world.find('[data-key-rows]').children;
    assert.match(heads.find((head) => head.dataset.entryId === `openai-compatible@${code.name}`).textContent, /Kimi membership key/);
    assert.match(heads.find((head) => head.dataset.entryId === `openai-compatible@${payg.name}`).textContent, /Kimi pay as you go/);
    list.unmount();
    // A saved key keeps its plan: the strip says so and a press changes nothing; its Test names that plan's profile.
    const saved = await world.mount(`accounts/key/openai-compatible/${payg.name}`);
    assert.deepEqual(plans().map((plan) => plan.disabled), [true, true]);
    assert.match(world.container.textContent, /A saved key keeps its plan\. For the other, add another Kimi key\./);
    await press(plans()[0]);
    assert.deepEqual(form().slice(0, 4), [['kimi-payg'], 'Kimi Open Platform', KIMI_PAYG.baseUrl, true]);
    world.state.testAnswer = () => ({ ok: true, model: 'kimi-k3' });
    await press(world.find('[data-connection-test]'));
    assert.deepEqual(world.state.askedTests.at(-1).overrides, { profile: 'kimi-payg' });
    assert.match(world.find('[data-editor-result]').textContent, /^Works.*· model tested: kimi-k3$/);
    saved.unmount();
});

test('a Hopscotch key: its page holds the fixed address and no plan, an empty key stops Save, the saved row names its profile and so does its Test', async (t) => {
    const { HOPSCOTCH } = await import('../modules/hopscotch_preset.js');
    const world = server(t);
    const field = (name) => world.find(`[data-connection-field="${name}"]`);
    const press = async (target) => { await world.container.fire('click', { target }); await settle(); };
    const draft = await world.mount('accounts/key/new');
    const provider = world.find('[data-key-kind]');
    provider.value = HOPSCOTCH.choice;
    await world.container.fire('change', { target: provider });
    assert.equal(world.find('[data-key-kind]').querySelector('[selected]')?.attrs.value, HOPSCOTCH.choice);
    assert.equal(world.find('[data-kimi-plan-value]'), null);
    assert.deepEqual([world.find('[data-connection-label]').value, field('base_url').value, field('base_url').readOnly], ['Hopscotch', HOPSCOTCH.baseUrl, true]);
    const help = () => world.find('details[data-hopscotch-more]');
    const link = world.container.querySelectorAll('a').find((node) => node.getAttribute('href') === 'https://platform.hopscotchlabs.ai/keys');
    assert.ok(link && !help().contains(link), 'where the key comes from is visible');
    assert.equal(help().hasAttribute('open'), false);
    assert.match(help().querySelector('summary').textContent, /More: effort, cache and Test order/);
    assert.match(help().textContent, /GLM-5\.3.*Flash.*Low.*None.*Minimal.*High.*Medium.*Max.*X-High.*Ultra/);
    assert.equal(world.find('[data-connection-test]'), null);
    const next = world.find('[data-key-next]');
    assert.equal(help().contains(next), false);
    assert.match(next.textContent, /Save.*Settings › Models.*Test.*first model.*charges/);
    await press(world.find('[data-editor-save]'));
    assert.equal(world.posts().length, 0, 'an empty key saves nothing');
    assert.equal(field('api_key').getAttribute('aria-invalid'), 'true', 'the field that stopped it is marked');
    assert.match(world.find('[data-editor-result]').textContent, /^Not saved\..*API key/);
    field('api_key').value = 'synthetic-hopscotch-key';
    await world.container.fire('input', { target: field('api_key') });
    await press(world.find('[data-editor-save]'));
    const { name, ...row } = world.state.values.OUROBOROS_CONNECTIONS.at(-1);
    assert.match(name, /^hopscotch-[a-z0-9]{6}$/);
    assert.deepEqual(row, { kind: 'openai-compatible', label: 'Hopscotch', base_url: HOPSCOTCH.baseUrl, profile: 'hopscotch', api_key: 'synthetic-hopscotch-key' });
    draft.unmount();
    const list = await world.mount('accounts');
    assert.match(world.find('[data-key-rows]').children.find((head) => head.dataset.entryId === `openai-compatible@${name}`).textContent, /Hopscotch key/);
    list.unmount();
    const saved = await world.mount(`accounts/key/openai-compatible/${name}`);
    assert.equal(field('base_url').readOnly, true);
    assert.equal(world.find('[data-key-next]'), null);
    const more = help();
    assert.ok(more.classList.contains('ui-disclosure'));
    assert.equal(more.hasAttribute('open'), false);
    assert.match(more.textContent, /composer.*Fallback.*API agents.*Second check/, 'Test order lives in More');
    const visibleNotes = world.container.querySelectorAll('.settings-card-note').filter((node) => !more.contains(node));
    assert.ok(visibleNotes.some((node) => /first model.*charges/.test(node.textContent)));
    assert.ok(visibleNotes.every((node) => !/Second check|five minutes/.test(node.textContent)));
    const counts = [world.state.askedTests.length, world.posts().length];
    more.setAttribute('open', '');  // native disclosure state, as after opening More in a browser
    await readSettings();
    assert.equal(help(), more, 'a passive read keeps the opened note mounted');
    assert.equal(more.hasAttribute('open'), true);
    assert.deepEqual([world.state.askedTests.length, world.posts().length], counts, 'the disclosure sends and saves nothing');
    world.state.testAnswer = () => ({ ok: true, model: 'z-ai/glm-5.3' });
    await press(world.find('[data-connection-test]'));
    assert.deepEqual(world.state.askedTests.at(-1).overrides, { profile: 'hopscotch' });
    assert.match(world.find('[data-editor-result]').textContent, /^Works.*· model tested: z-ai\/glm-5\.3$/);
    saved.unmount();
});

// The row the shared table (fixtures/profiled_keys.json) holds with blanks around its kind and name, as an environment may give it.
const PADDED = JSON.parse(readFileSync(new URL('./fixtures/profiled_keys.json', import.meta.url), 'utf8')).find((entry) => /blanks/.test(entry.case)).rows[0];

test('a profiled key saved with blanks around its kind and name opens, is renamed, is turned off and is removed', async (t) => {
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [PADDED, PLAIN_ROW] } });
    const press = async (selector) => { await world.container.fire('click', { target: world.find(selector) }); await settle(); };
    const saved = () => world.state.values.OUROBOROS_CONNECTIONS;
    const page = await world.mount('accounts/key/openai-compatible/own');
    const label = world.find('[data-connection-label]');
    assert.ok(label, 'the page of a listed key is its form');
    label.value = 'Team';
    await world.container.fire('input', { target: label });
    await press('[data-editor-save]');
    assert.deepEqual(saved(), [{ ...PADDED, kind: 'openai-compatible', name: 'own', label: 'Team' }, PLAIN_ROW], 'the kept secret stays its own');
    page.unmount();
    world.state.values.OUROBOROS_CONNECTIONS = [PADDED, PLAIN_ROW];
    const again = await world.mount('accounts/key/openai-compatible/own');
    await press('[data-key-toggle]');
    assert.deepEqual(saved().map((row) => [row.name, row.enabled, row.api_key]), [['own', false, PADDED.api_key], ['plain', undefined, PLAIN_ROW.api_key]]);
    await press('[data-editor-remove]');
    assert.deepEqual(saved(), [PLAIN_ROW]);
    again.unmount();
});

test('setup keeps a saved Hopscotch key with its profile and fixed address, blanks around its name or not', async (t) => {
    const { createConnectionsEditor } = await import('../modules/settings_connections.js');
    const { HOPSCOTCH } = await import('../modules/hopscotch_preset.js');
    server(t);
    const element = globalThis.Element;
    globalThis.Element = NodeStub;
    t.after(() => { globalThis.Element = element; });
    const root = new Stub('div');
    const compatible = PROVIDER_CARDS.find((card) => card.kind === HOPSCOTCH.kind);
    root.innerHTML = `<div data-settings-panel="providers">${providerSettingsCard(compatible)}</div>`;
    const row = { kind: HOPSCOTCH.kind, name: 'hopscotch-abc123', label: 'Hopscotch', base_url: HOPSCOTCH.baseUrl, api_key: MASK, profile: HOPSCOTCH.profile };
    const editor = createConnectionsEditor({ root, onChange: () => {}, test: async () => ({ ok: true }) });
    t.after(() => editor.destroy());
    const padded = { ...row, kind: ` ${row.kind} `, name: ` ${row.name} ` };
    editor.load({ OUROBOROS_CONNECTIONS: [padded] }, { modelSlots: [], saved: [padded] });
    const own = root.querySelector('[data-connection-row][data-profile="hopscotch"]');
    assert.equal(own.querySelector('[data-connection-field="base_url"]').readOnly, true);
    assert.equal(own.dataset.unsaved, undefined, 'a saved key is not a new one');
    assert.deepEqual(editor.collect(), {}, 'an untouched key writes nothing');
    own.querySelector('[data-connection-label]').value = 'Hopscotch work';
    assert.deepEqual(editor.collect().OUROBOROS_CONNECTIONS, [{ ...row, label: 'Hopscotch work' }], 'a renamed key keeps its profile and address');
});

test('setup keeps an untouched disabled Hopscotch row without a key, saved normally or by the launch', async (t) => {
    const { createConnectionsEditor } = await import('../modules/settings_connections.js');
    const { HOPSCOTCH } = await import('../modules/hopscotch_preset.js');
    server(t);
    const element = globalThis.Element;
    globalThis.Element = NodeStub;
    t.after(() => { globalThis.Element = element; });
    const root = new Stub('div');
    const compatible = PROVIDER_CARDS.find((card) => card.kind === HOPSCOTCH.kind);
    root.innerHTML = `<div data-settings-panel="providers">${providerSettingsCard(compatible)}</div>`;
    const held = { kind: HOPSCOTCH.kind, name: 'hopscotch-held', label: 'Spare', base_url: HOPSCOTCH.baseUrl,
        enabled: false, profile: HOPSCOTCH.profile };
    let tests = 0;
    const mount = () => createConnectionsEditor({ root, test: async () => { tests += 1; return { ok: true }; } });
    let editor = mount();
    t.after(() => editor.destroy());
    const own = () => root.querySelector('[data-connection-row][data-profile="hopscotch"]');
    const panel = root.querySelector('[data-settings-panel="providers"]');
    const click = (selector) => panel.fire('click', { target: own().querySelector(selector) });
    const settings = (row) => ({ OUROBOROS_CONNECTIONS: [row, PLAIN_ROW] });
    const load = (row, saved = [row, PLAIN_ROW], launched = []) =>
        editor.load(settings(row), { saved, launchBacked: launched });
    const errors = () => editor.validate().map(({ input }) => input.dataset.connectionField);
    const needsKey = ['api_key'];
    load(held, [held, PLAIN_ROW], [`${held.kind}@${held.name}`]);
    assert.equal(editor.connections().find(({ name }) => name === 'plain').configured, true, 'another key serves');
    assert.equal(own().querySelector('[data-connection-remove]').hidden, true, 'launch provenance reaches this saved row');
    assert.deepEqual(errors(), [], 'an unchanged disabled launch row does not stop Next');
    load(held);
    assert.equal(own().querySelector('[data-connection-remove]').hidden, false, 'the ordinary saved row can still be removed');
    await click('[data-connection-test]');
    assert.equal(tests, 0, 'explicit Test is still refused before sending');
    assert.match(own().querySelector('[data-connection-test-status]').textContent, /Hopscotch/);
    load({ ...held, base_url: 'https://wrong.example/v1' });
    assert.deepEqual(errors(), ['base_url'], 'a wrong address still fails validation');
    load(held);
    assert.deepEqual(editor.collect(), {}, 'the unchanged rows would not be written');
    assert.deepEqual(errors(), [], 'this row does not stop Next');
    own().querySelector('[data-connection-label]').value = 'Renamed';
    assert.deepEqual(errors(), needsKey, 'editing the disabled row still checks the key');
    load({ ...held, label: 'Renamed' }, [held, PLAIN_ROW]);
    assert.deepEqual(errors(), needsKey, 'an edit survives Back to Accounts and still needs a key');
    load(held);
    await click('[data-connection-toggle]');
    assert.deepEqual(errors(), needsKey, 'enabling the row still checks the key');
    load(held, [PLAIN_ROW]);
    assert.deepEqual(errors(), needsKey, 'an unsaved row is still checked');
    for (const launched of [[], [`${held.kind}@${held.name}`]]) {
        const padded = { ...held, base_url: ` ${held.base_url} `, label: ' Spare ', ollama_keep_alive: '15M' };
        const saved = [padded, PLAIN_ROW];
        load(padded, saved, launched);
        const neighbor = root.querySelector('[data-connection-row][data-name="plain"]').querySelector('[data-connection-label]');
        neighbor.value = 'Renamed neighbor';
        const draft = editor.collect();
        const carried = draft.OUROBOROS_CONNECTIONS.find(({ name }) => name === held.name);
        assert.deepEqual(carried, padded, 'editing another row preserves the disabled key as read');
        editor.destroy();
        editor = mount();
        editor.load(draft, { saved, launchBacked: launched });
        assert.deepEqual(errors(), [], `Next after a remount with ${launched.length ? 'a launch' : 'an ordinary'} key`);
        assert.equal(own().querySelector('[data-connection-remove]').hidden, Boolean(launched.length));
        await click('[data-connection-toggle]');
        assert.deepEqual(errors(), needsKey, 'activation after normalization still needs a key');
        load({ ...carried, label: 'Renamed Hopscotch' }, saved, launched);
        assert.deepEqual(errors(), needsKey, 'the same URL does not excuse a real edit of this row');
    }
});

test('Hopscotch Test keeps missing-model guidance in the editor and actual verdicts on the key', async (t) => {
    const row = { kind: 'openai-compatible', name: 'hopscotch-test-key', label: 'Hopscotch',
        base_url: '  https://api.hopscotchlabs.ai/v1  ', api_key: 'fixture-test-key', profile: 'hopscotch' };
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [row, PLAIN_ROW] } });
    const route = `openai-compatible@${row.name}`;
    const model = 'z-ai/glm-5.3';
    const missing = 'No model chosen';
    const head = (id) => keyHeads(world.state.document()).keys.find((key) => key.id === id);
    const show = (id) => head(id).chip;
    const result = () => world.find('[data-editor-result]').textContent;
    const testKey = async () => { await world.container.fire('click', { target: world.find('[data-connection-test]') }); await settle(); };
    const page = await world.mount(keyPath(row.kind, row.name));
    world.state.testAnswer = () => ({ ok: false, error: missing });
    await testKey();
    assert.match(result(), /No model chosen/, 'the editor tells the owner what to do');
    const document = world.state.document;
    let roster;
    world.state.document = () => {
        const read = document();
        if (roster) read._meta.available_subagents = roster;
        return read;
    };
    const candidate = { enabled: true, items: [{ enabled: true,
        route: { kind: 'api_model', target_id: `${route}::${model}` } }] };
    roster = { source: 'undecided', candidate };
    await readSettings();
    assert.match(result(), /No model chosen/, 'an unaccepted Agents draft does not invalidate Test guidance');
    roster = { source: 'legacy_migrated', candidate };
    await readSettings();
    assert.equal(result(), '', 'effective legacy rows already count as saved model choices');
    roster = undefined;
    await readSettings();
    await testKey();
    const revision = world.state.document()._meta.connections.find(({ id }) => id === route).edit_revision;
    world.state.values.OUROBOROS_MODEL = 'openai-compatible@plain::lab-model';
    const calls = world.state.calls.length;
    await readSettings();  // standard reconnect, the editor stayed mounted
    assert.deepEqual([result(), show(route)], ['Not ready — No model chosen', null]);
    assert.deepEqual(world.state.calls.slice(calls).map(({ path }) => path), ['/api/settings'], 'no extra read or probe');
    world.state.values.OUROBOROS_MODEL = `${route}::${model}`;
    await readSettings();
    assert.equal(world.state.document()._meta.connections.find(({ id }) => id === route).edit_revision, revision);
    assert.deepEqual([result(), show(route), world.state.askedTests.length], ['', null, 2], 'model-only save clears the guidance, does not retest');
    world.state.testAnswer = () => ({ ok: false, error: 'Provider refused the key', model });
    await testKey();
    assert.match(result(), /Provider refused the key.*model tested/);
    await readSettings();
    assert.equal(show(route).text, 'Not ready — Provider refused the key');
    world.state.testAnswer = () => ({ ok: true, model });
    await testKey();
    await readSettings();
    assert.equal(show(route).text, 'Works');
    assert.match(result(), /Works.*model tested/);
    assert.equal(world.state.askedTests.length, 4);
    world.state.values.OUROBOROS_MODEL = `${route}::${model}-flash`;
    await readSettings();
    assert.equal(world.state.document()._meta.connections.find(({ id }) => id === route).edit_revision, revision);
    assert.equal(show(route).text, 'Works');
    assert.match(head(route).meta, /^Last Test model: z-ai\/glm-5\.3 ·.*Main\b/, 'the old verdict identifies GLM next to the newly assigned roles');
    assert.equal(world.state.askedTests.length, 4, 'reassigning a role did not retest the key');
    world.state.testAnswer = () => ({ ok: false, error: 'Provider refused the request' });
    await testKey();
    assert.match(result(), /Provider refused the request/);
    assert.equal(show(route), null, 'a fresh test without a shown model removes an older chip');
    await readSettings();
    assert.match(result(), /Provider refused the request/, 'preserve any model-less verdict while its scope is unchanged');
    // An earlier model-less reply should not reappear after a model for this key is selected in Agents.
    world.state.values.OUROBOROS_MODEL = 'openai-compatible@plain::lab-model';
    const agent = { enabled: false, review_eligible: true, route: { kind: 'api_model', target_id: `${route}::${model}` } };
    world.state.values.OUROBOROS_SUBAGENTS = { enabled: false, items: [agent] };
    await readSettings();
    let answer;
    world.state.testAnswer = () => new Promise((resolve) => { answer = resolve; });
    await testKey();
    agent.enabled = true; // marked reviewers are model choices even when delegation is off
    await readSettings();
    answer({ ok: false, error: missing });
    await settle();
    assert.deepEqual([result(), show(route), world.state.askedTests.length], ['', null, 6]);
    page.unmount();
    const other = await world.mount(keyPath(PLAIN_ROW.kind, PLAIN_ROW.name));
    world.state.testAnswer = () => ({ ok: false, error: 'No model chosen by the provider' });
    await testKey();
    await readSettings();
    assert.equal(show('openai-compatible@plain').text, 'Not ready — No model chosen by the provider');
    other.unmount();
});

test('a saved Hopscotch page shows cache refusal learned for the key as read, once', async (t) => {
    const row = { ...PLAIN_ROW, name: 'hopscotch', profile: 'hopscotch', base_url: 'https://api.hopscotchlabs.ai/v1' };
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: [row] } });
    const doc = world.state.document;
    let cacheHints;
    world.state.document = () => {
        const read = doc();
        if (cacheHints) read._meta.connections.find(({ name }) => name === row.name).cache_hints = cacheHints;
        return read;
    };
    const page = await world.mount(keyPath(row.kind, row.name));
    t.after(() => page.unmount());
    const note = () => world.find('[data-connection-cache]');
    assert.equal(note().hidden, true);
    cacheHints = { refused: true, learned_at: '2026-10-20T10:00:00Z' };
    await readSettings();
    assert.equal(world.container.querySelectorAll('[data-connection-cache]').length, 1);
    assert.equal(note().hidden, false);
    const edit = async (input, value) => {
        input.value = value;
        await world.container.fire('input', { target: input });
    };
    const key = world.find('[data-connection-field="api_key"]');
    await edit(key, 'replacement-fixture-key');
    assert.deepEqual([note().hidden, note().textContent], [true, '']);
    await edit(key, MASK);
    assert.equal(note().hidden, false, 'restoring the binding restores its note');
    world.state.bindingVersion += 1; // masked strings stay equal; the dirty form no longer has this read's key
    await readSettings();
    assert.deepEqual([note().hidden, note().textContent], [true, '']);
    assert.equal(world.state.askedTests.length, 0);
});

// Two keys are never one: routes still name keys removed before (a role, Main's chat, an agent; a Project's or Safety's
// would not show here at all). A key added later takes a name of its own, so none of them lands on it and its billing.
test('a new Kimi key takes a name of its own, never one a route may still hold', async (t) => {
    const { connectionNameFor } = await import('../modules/settings_connections.js');
    const world = server(t, { values: { OUROBOROS_MODEL: 'openai-compatible@kimi-code::k3.1-pro', OUROBOROS_MAIN_CHAT_MODEL: 'openai-compatible@kimi-open-platform::kimi-k3',
        OUROBOROS_SUBAGENTS: { enabled: true, items: [
            { subagent_id: 'scout', recommended_use: 'Research.', route: { kind: 'api_model', target_id: 'openai-compatible@kimi-code-2::kimi-k3' } }] } } });
    const names = [];
    // A second Membership key needs a label of its own (Save refuses a twin): `Kími Code` is one, and its name has the same stem.
    for (const [path, stem, label] of [['accounts/key/new/kimi-payg', 'kimi-open-platform'], ['accounts/key/new/kimi-code', 'kimi-code'],
        ['accounts/key/new/kimi-code', 'kimi-code', 'Kími Code']]) {
        const page = await world.mount(path);
        if (label) { world.find('[data-connection-label]').value = label; await world.container.fire('input', { target: world.find('[data-connection-label]') }); }
        world.find('[data-connection-field="api_key"]').value = 'synthetic-key';
        await world.container.fire('input', { target: world.find('[data-connection-field="api_key"]') });
        await world.container.fire('click', { target: world.find('[data-editor-save]') });
        await settle();
        names.push(world.state.values.OUROBOROS_CONNECTIONS.at(-1).name);
        assert.match(names.at(-1), new RegExp(`^${stem}-[a-z0-9]{6}$`), path);
        page.unmount();
    }
    assert.deepEqual(world.state.values.OUROBOROS_CONNECTIONS.filter((row) => row.kind === 'openai-compatible').map((row) => [row.label, row.name]),
        [['Kimi Open Platform', names[0]], ['Kimi Code', names[1]], ['Kími Code', names[2]]], 'each Save added its own key');
    assert.equal(new Set(names).size, 3, 'two keys of one plan are two names');
    // Within the server's 32 characters the suffix stays whole, and a name already in the list is never taken.
    assert.equal(connectionNameFor('x'.repeat(60), [], 'abc123'), `${'x'.repeat(25)}-abc123`);
    assert.equal(connectionNameFor('Kimi Code', ['kimi-code-abc123'], 'abc123'), 'kimi-code-abc123-2');
});

/** A server whose read marks the named keys `launch_backed`, as the settings read does for a key the launch holds. */
function launchServer(t, rows, launched = []) {
    const world = server(t, { values: { OUROBOROS_CONNECTIONS: rows } });
    const plain = world.state.document;
    world.state.launched = new Set(launched);
    world.state.document = () => {
        const doc = plain();
        return { ...doc, _meta: { ...doc._meta, connections: doc._meta.connections.map((entry) =>
            (world.state.launched.has(entry.id) ? { ...entry, launch_backed: true } : entry)) } };
    };
    return world;
}

test('a saved Kimi Code key\'s Test carries the profile of the form and shows the model the server says it asked, only when it says so', async (t) => {
    const world = launchServer(t, [KIMI_ROW]);
    const page = await world.mount('accounts/key/openai-compatible/kimi-code');
    const press = async () => {
        await world.container.fire('click', { target: world.find('[data-connection-test]') });
        await settle();
        return world.find('[data-editor-result]').textContent;
    };
    // The server names the provider-native model it probed: the line says it, after the verdict.
    world.state.testAnswer = () => ({ ok: true, model: 'k3.1-pro' });
    const said = await press();
    assert.deepEqual(world.state.askedTests.at(-1), { provider_id: 'openai-compatible', connection: 'kimi-code', connection_edit: editRevision('openai-compatible@kimi-code'), overrides: { profile: 'kimi-code' } },
        'a saved Kimi row is tested as the profile the form shows, with no other change sent');
    assert.match(said, /^Works.*· model tested: k3\.1-pro$/, said);
    // No model in the answer (an older server, or a refusal before any request): nothing is supposed.
    world.state.testAnswer = () => ({ ok: true });
    const bare = await press();
    assert.doesNotMatch(bare, /model tested/);
    assert.match(bare, /^Works/);
    world.state.testAnswer = () => ({ ok: false, error: 'No credits', model: '   ' });
    assert.doesNotMatch(await press(), /model tested/, 'a blank model is no model');
    // A typed key and address edit still travel with the profile.
    world.find('[data-connection-field="api_key"]').value = 'fixture-new-key';
    await world.container.fire('input', { target: world.find('[data-connection-field="api_key"]') });
    world.state.testAnswer = () => ({ ok: true, model: 'k3.1-pro' });
    await press();
    assert.equal(world.state.askedTests.at(-1).overrides.profile, 'kimi-code');
    assert.equal(world.state.askedTests.at(-1).overrides.api_key, 'fixture-new-key');
    page.unmount();

    // An ordinary compatible key is not reclassified: no profile, and a model in the answer is not drawn.
    const plain = launchServer(t, [PLAIN_ROW]);
    const other = await plain.mount('accounts/key/openai-compatible/plain');
    plain.state.testAnswer = () => ({ ok: true, model: 'some-model' });
    await plain.container.fire('click', { target: plain.find('[data-connection-test]') });
    await settle();
    assert.deepEqual(plain.state.askedTests, [{ provider_id: 'openai-compatible', connection: 'plain', connection_edit: editRevision('openai-compatible@plain'), overrides: {} }]);
    assert.doesNotMatch(plain.find('[data-editor-result]').textContent, /model tested/);
    other.unmount();
});

test('a key the launch holds has no Remove, says why and keeps Turn off; a normal key and a new draft keep Remove; a stale form removes nothing', async (t) => {
    const { LAUNCH_KEY_NOTE } = await import('../modules/settings_connections.js');
    const rows = [KIMI_ROW, PLAIN_ROW];
    const world = launchServer(t, rows, ['openai-compatible@kimi-code']);
    // The launch-backed named key: no Remove, the reason on the page, Turn off stays.
    let page = await world.mount('accounts/key/openai-compatible/kimi-code');
    assert.equal(world.find('[data-editor-remove]'), null);
    assert.equal(world.find('[data-key-launch]').textContent, LAUNCH_KEY_NOTE);
    assert.doesNotMatch(LAUNCH_KEY_NOTE, /can be (removed|deleted)|delete/i, 'the reason never offers what is not there');
    assert.ok(world.find('[data-key-toggle]'));
    page.unmount();
    // A normal named key keeps Remove and has no such note.
    page = await world.mount('accounts/key/openai-compatible/plain');
    assert.ok(world.find('[data-editor-remove]'));
    assert.equal(world.find('[data-key-launch]'), null);
    page.unmount();
    // A new draft (nothing saved) keeps its way out, whatever the launch holds under that name.
    page = await world.mount('accounts/key/new/kimi-code');
    assert.equal(world.find('[data-key-launch]'), null);
    page.unmount();

    // The form was drawn before the launch marked this key: the fresh read decides, nothing is written, the page is redrawn.
    world.state.launched = new Set();
    page = await world.mount('accounts/key/openai-compatible/plain');
    assert.ok(world.find('[data-editor-remove]'));
    world.state.launched = new Set(['openai-compatible@plain']);
    const written = world.posts().length;
    world.state.answer = true;
    await world.container.fire('click', { target: world.find('[data-editor-remove]') });
    await settle();
    assert.equal(world.posts().length, written, 'no write for a key the launch holds');
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS.some((row) => row.name === 'plain'), true);
    assert.match(world.find('[data-editor-result]').textContent, /^Not removed\. This key comes from how Ouroboros was launched/);
    assert.equal(world.find('[data-editor-remove]'), null, 'and the redrawn page no longer offers it');
    assert.deepEqual(world.opened, [], 'the page stays; it did not report a removal');
    page.unmount();

    // A normal key removes as before.
    world.state.launched = new Set();
    page = await world.mount('accounts/key/openai-compatible/plain');
    await world.container.fire('click', { target: world.find('[data-editor-remove]') });
    await settle();
    assert.equal(world.state.values.OUROBOROS_CONNECTIONS.some((row) => row.name === 'plain'), false);
    page.unmount();
});

test('setup\'s key rows: a named key the launch holds has no Remove and says why; a draft, a key only this setup saved and an unmarked key keep it', async (t) => {
    const { createConnectionsEditor, LAUNCH_KEY_NOTE } = await import('../modules/settings_connections.js');
    const { KIMI } = await import('../modules/kimi_code_preset.js');
    server(t);
    const element = globalThis.Element;
    globalThis.Element = NodeStub;
    t.after(() => { globalThis.Element = element; });
    const compatible = PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible');
    const mount = (rows, held, launchBacked, answer) => {
        const root = new Stub('div');
        root.innerHTML = `<div data-settings-panel="providers">${providerSettingsCard({ ...compatible, presets: [KIMI] })}</div>`;
        const sent = [];
        const editor = createConnectionsEditor({ root, test: async (body) => { sent.push(body); return answer; } });
        editor.load({ OUROBOROS_CONNECTIONS: rows }, { modelSlots: [], saved: held, launchBacked });
        const rowOf = (name) => root.querySelectorAll('[data-connection-row]').find((row) => row.dataset.name === name);
        return { root, editor, sent, rowOf, panel: root.querySelector('[data-settings-panel="providers"]') };
    };
    const rows = [KIMI_ROW, PLAIN_ROW];
    const launched = mount(rows, rows, ['openai-compatible@kimi-code']);
    const kimi = launched.rowOf('kimi-code');
    const plain = launched.rowOf('plain');
    assert.equal(kimi.querySelector('[data-connection-remove]').hidden, true);
    assert.equal(kimi.querySelector('[data-connection-launch]').textContent, LAUNCH_KEY_NOTE);
    assert.equal(kimi.querySelector('[data-connection-launch]').hidden, false);
    assert.ok(kimi.querySelector('[data-connection-toggle]'), 'Disable stays');
    assert.equal(kimi.querySelector('.secret-clear').hasAttribute('hidden'), true, 'no Clear on the one key the row cannot go on without');
    assert.equal(plain.querySelector('.secret-clear').hasAttribute('hidden'), false, 'another key keeps Clear');
    assert.equal(kimi.querySelector('[data-connection-keep-saved]')?.hidden, true, 'Keep saved key waits for an edit of the held key');
    assert.equal(plain.querySelector('[data-connection-keep-saved]'), null, 'an unprofiled key has none');
    const heldKey = kimi.querySelector('[data-connection-field="api_key"]');
    const kept = heldKey.value;
    Object.assign(heldKey, { value: '' });
    await launched.panel.fire('input', { target: heldKey });
    assert.equal(kimi.querySelector('[data-connection-keep-saved]').hidden, false, 'an erased held key can be dropped explicitly');
    await launched.panel.fire('click', { target: kimi.querySelector('[data-connection-keep-saved]') });
    assert.equal(heldKey.value, kept);
    await launched.panel.fire('input', { target: heldKey });  // the stub's dispatchEvent does not bubble; a browser's does
    assert.equal(kimi.querySelector('[data-connection-keep-saved]').hidden, true);
    assert.equal(plain.querySelector('[data-connection-remove]').hidden, false, 'an unmarked saved key keeps Remove');
    assert.equal(plain.querySelector('[data-connection-launch]').hidden, true);
    // A draft added in this setup keeps Remove (Discard), even beside a launch-held name.
    await launched.panel.fire('click', { target: launched.root.querySelectorAll('[data-connection-add="openai-compatible"]').find((button) => !button.dataset.connectionPreset) });
    const draft = launched.root.querySelector('[data-connection-row][data-draft="1"]');
    assert.equal(draft.querySelector('[data-connection-remove]').hidden, false);
    assert.equal(draft.querySelector('[data-connection-launch]').hidden, true);
    launched.editor.destroy();
    // A key typed in this setup and not among the saved rows is no launch key either.
    const unsaved = mount(rows, [PLAIN_ROW], ['openai-compatible@kimi-code']);
    assert.equal(unsaved.rowOf('kimi-code').querySelector('[data-connection-remove]').hidden, false);
    unsaved.editor.destroy();
    // Nothing marked, as before the seam existed: Remove stays.
    const none = mount(rows, rows, []);
    assert.equal(none.rowOf('kimi-code').querySelector('[data-connection-remove]').hidden, false);
    none.editor.destroy();

    // The setup Test result names the model the server says it asked, and nothing when it says none.
    for (const [answer, shown] of [[{ ok: true, model: 'k3.1-pro' }, /· model tested: k3\.1-pro$/], [{ ok: true }, null]]) {
        const world = mount(rows, rows, [], answer);
        await world.panel.fire('click', { target: world.rowOf('kimi-code').querySelector('[data-connection-test]') });
        await settle();
        const line = world.rowOf('kimi-code').querySelector('[data-connection-test-status]').textContent;
        if (shown) assert.match(line, shown, line); else assert.doesNotMatch(line, /model tested/, line);
        assert.deepEqual(world.sent.at(-1), { provider_id: 'openai-compatible', connection: 'kimi-code', overrides: { profile: 'kimi-code' } });
        world.editor.destroy();
    }
});

test('the Accounts section never titles paid APIs "Membership keys": membership keys change the lead and count, paid-only keeps its own', async (t) => {
    const world = server(t);
    const base = world.state.document;
    const withKimi = (on) => { world.state.document = () => {
        const doc = base();
        if (!on) return doc;
        return { ...doc, OUROBOROS_CONNECTIONS: [...doc.OUROBOROS_CONNECTIONS, { kind: 'openai-compatible', name: 'member', profile: 'kimi-code', api_key: MASK }],
            _meta: { ...doc._meta, connections: [...doc._meta.connections,
                { id: 'openai-compatible@member', kind: 'openai-compatible', name: 'member', configured: true, enabled: true }] } };
    }; };
    withKimi(false);
    let list = await world.mount('accounts');
    const title = () => world.find('[data-model-keys-title]').textContent;
    const lead = () => world.find('[data-model-keys-lead]').textContent;
    assert.equal(title(), 'API keys');
    assert.equal(lead(), 'Paid by use. A role or an agent names the key it uses.', 'paid keys alone keep the pay cue');
    list.unmount();
    withKimi(true);
    list = await world.mount('accounts');
    assert.equal(title(), 'API and membership keys', 'paid APIs offered beside a membership are not titled as membership keys');
    assert.notEqual(title(), 'Membership keys');
    assert.match(lead(), /API keys are billed by use; a membership key uses your plan\./);
    assert.match(lead(), /a Fallback you chose is tried first; with none, the work waits until you try again after the reset/);
    list.unmount();
});

test('links in the key page\'s note and in setup\'s note take the theme ink, not the browser\'s blue, in both themes', async () => {
    const { readFileSync } = await import('node:fs');
    const css = readFileSync(new URL('../settings.css', import.meta.url), 'utf8');
    const rule = css.match(/:is\(\.connection-note, \.settings-card-note\) a:not\(\.btn\) \{([^}]*)\}/)?.[1] || '';
    assert.match(rule, /color: var\(--text-primary\)/, 'one token for both themes: dark text on light, light on dark');
    assert.match(rule, /font-weight: 600/);
    assert.match(css, /:is\(\.connection-note, \.settings-card-note\) a:not\(\.btn\):focus-visible \{[^}]*outline: 2px solid var\(--focus-accent-border\)/);
    assert.doesNotMatch(rule, /#[0-9a-f]{3,8}\b|rgb\(/i, 'no literal colour that could fail in one theme');
    const { KIMI } = await import('../modules/kimi_code_preset.js');
    const compatible = PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible');
    assert.ok(providerSettingsCard({ ...compatible, presets: [KIMI] }).includes('connection-note'), 'setup\'s card draws its note in the container the rule names');
});
