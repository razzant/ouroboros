// The plain pages of Settings (settings_ui.js; docs/DESIGN.md "Settings"): Permissions and checks, Your rules,
// Appearance, Notifications, Voice and calls, Host computer with its Advanced and About. Their rows as data
// (settings_rows.js), the `choices` control they add to the row helper (settings_controls.js), and each page mounted
// the way the shell mounts it, against a fake settings server that answers like the server with its receipt.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import { SAFETY_LEVELS } from '../modules/consciousness_words.js';
import { getNotifier } from '../modules/notifications.js';
import { createSectionLevels } from '../modules/section_levels.js';
import { forgetSettingRows, outcomeLine, readSettings, settingsRow } from '../modules/settings_controls.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { policyValueLabel } from '../modules/settings_policy.js';
import { HOME_ROWS, ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { forgetUnsavedRules, mountRulesPage, rulesSaveWords, spareWords } from '../modules/settings_safety.js';
import { tunePermissionRows, voiceFacts } from '../modules/settings_ui.js';
import { pendingMisses } from '../modules/i18n.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { ENGLISH, RUSSIAN, overlaid, speak } from './helpers/overlay_page.js';

const MY_PAGES = ['permissions', 'permissions/second-check', 'rules', 'appearance', 'notifications', 'voice', 'computer', 'computer/advanced', 'computer/about'];
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 10) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };
const EFFECTS = { OUROBOROS_RUNTIME_MODE: 'restart', OUROBOROS_SERVER_HOST: 'restart', OUROBOROS_SAFETY_MODE: 'next_task',
    OUROBOROS_CONSCIOUSNESS_SAFETY_MODE: 'next_task', OUROBOROS_TASK_REVIEW_MODE: 'next_task', OUROBOROS_NETWORK_PASSWORD: 'now',
    OUROBOROS_SAFETY_OWNER_RULES: 'next_task', OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS: 'now', OUROBOROS_UI_DIR: 'restart',
    OUROBOROS_MAX_WORKERS: 'now', OUROBOROS_EXTRA_CA_BUNDLE: 'next_task_engine' };

/** A settings server: the document (the password masked, as the server masks it), the owner endpoints with their
 *  receipts (a secret's withheld), what a read derives from them, and Show's read of the stored password. */
function fakeServer(routes, values = {}) {
    const server = { posts: [], refuse: new Map(), running: { OUROBOROS_RUNTIME_MODE: 'pro', OUROBOROS_SERVER_HOST: '127.0.0.1', OUROBOROS_UI_DIR: '' },
        values: { OUROBOROS_RUNTIME_MODE: 'pro', OUROBOROS_SAFETY_MODE: 'full', OUROBOROS_CONSCIOUSNESS_SAFETY_MODE: 'light',
            OUROBOROS_SAFETY_OWNER_RULES: 'Ask before paying.', OUROBOROS_TASK_REVIEW_MODE: 'auto',
            OUROBOROS_REVIEW_MAX_CYCLES: '2', OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS: 'false', OUROBOROS_SERVER_HOST: '127.0.0.1',
            OUROBOROS_NETWORK_PASSWORD: '', OUROBOROS_MAX_WORKERS: '', OUROBOROS_UI_DIR: '', OUROBOROS_EXTRA_CA_BUNDLE: '', ...values } };
    server.document = () => {
        const { values: now, running } = server;
        const pending = Object.keys(running).filter((key) => String(now[key]) !== String(running[key])).sort();
        return { ...structuredClone(now), OUROBOROS_NETWORK_PASSWORD: now.OUROBOROS_NETWORK_PASSWORD ? '***set***' : '',
            _meta: { effects: EFFECTS, bind_host: running.OUROBOROS_SERVER_HOST, reachability: 'loopback_only',
            policy_state: { access: { configured: now.OUROBOROS_RUNTIME_MODE, current_process: running.OUROBOROS_RUNTIME_MODE,
                effective: running.OUROBOROS_RUNTIME_MODE, restart_required: now.OUROBOROS_RUNTIME_MODE !== running.OUROBOROS_RUNTIME_MODE } },
            restart_state: { restart_keys: pending, running: Object.fromEntries(pending.map((key) => [key, running[key]])) } } };
    };
    const write = (changed) => Object.fromEntries(Object.entries(changed).filter(([key, value]) => String(server.values[key]) !== String(value))
        .map(([key, value]) => {
            const old = server.values[key];
            server.values[key] = value;
            return [key, key === 'OUROBOROS_NETWORK_PASSWORD' ? { withheld: 'secret' } : { old, new: value }];
        }));
    const route = (path, answer) => routes.set(path, async (_url, init = {}) => {
        if (init.method !== 'POST') return response(server.document());
        const body = JSON.parse(init.body);
        server.posts.push([path, body]);
        if (server.refuse.has(path)) { const refusal = server.refuse.get(path); server.refuse.delete(path); return response(...refusal); }
        return response(answer(body));
    });
    route('/api/settings', (body) => ({ status: 'saved', changes: write(body) }));
    route('/api/owner/runtime-mode', ({ mode }) => ({ ok: true, runtime_mode: mode, changes: write({ OUROBOROS_RUNTIME_MODE: mode }) }));
    route('/api/owner/safety-mode', ({ mode, kind }) => ({ ok: true, safety_mode: mode,
        changes: write({ [kind === 'consciousness' ? 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE' : 'OUROBOROS_SAFETY_MODE']: mode }) }));
    route('/api/owner/safety-rules', ({ rules }) => ({ ok: true, rules, changes: write({ OUROBOROS_SAFETY_OWNER_RULES: rules }) }));
    route('/api/owner/safety-model', ({ settings, role_options }) => {
        if (role_options === 'safety_recheck') server.fastProof = 'confirmed';
        if (settings && 'OUROBOROS_MODEL_SAFETY_RECHECK' in settings && server.values.OUROBOROS_SUBAGENTS) {
            const raw = server.values.OUROBOROS_SUBAGENTS;
            const parsed = typeof raw === 'string' ? JSON.parse(raw) : structuredClone(raw);
            if (Array.isArray(parsed?.items)) {
                parsed.items = parsed.items.map(({ rechecks_flags, ...rest }) => rest);
                server.values.OUROBOROS_SUBAGENTS = typeof raw === 'string' ? JSON.stringify(parsed) : parsed;
            }
        }
        return { ok: true, changes: write(settings || {}) };
    });
    route('/api/owner/auto-grant', ({ enabled }) => ({ ok: true, enabled, changes: write({ OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS: String(enabled) }) }));
    server.revealed = [];
    routes.set('/api/settings/secret', async (_url, init) => {
        server.revealed.push(JSON.parse(init.body));
        return response({ value: server.values[JSON.parse(init.body).key] });
    });
    routes.set('/api/logs/events?limit=2000&view=compact', response({ entries: [] }));
    routes.set('/api/desktop/autostart', response({ state: 'on' }));
    routes.set('/api/desktop/background', response({ state: 'off' }));
    routes.set('/api/state', response({ served_ui: { source: 'builtin' } }));
    routes.set('/api/extensions', response({ live: { settings_sections: [] }, skills: [] }));
    server.writes = (path) => server.posts.filter(([posted]) => posted === path).map(([, body]) => body);
    return server;
}

/** Mount `path` the way the shell does and show it; `asked` collects the questions the page asked first. */
async function open(t, path, { values = {}, answer = true, routes = {}, configure = () => {} } = {}) {
    forgetSettingRows();
    forgetUnsavedRules();
    const env = setup(t);
    const server = fakeServer(env.routes, values);
    for (const [route, body] of Object.entries(routes)) env.routes.set(route, response(body));
    configure(server, env.routes);
    const asked = [];
    const opened = [];
    const container = new NodeStub();
    const ctx = { readSettings, openSettings: (to) => opened.push(to), ask: async (dialog) => { asked.push(dialog); return answer; } };
    const handle = await settingsPageFor(path).mount(container, { path, row: '', ctx });
    const shown = async () => { env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } })); await settle(); };
    await shown();
    t.after(() => handle?.unmount?.());
    const row = (id) => container.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === id);
    return { ...env, server, asked, opened, container, ctx, handle, shown, row,
        meta: (id) => row(id).querySelector('[data-setting-meta]').textContent,
        line: (id) => row(id).querySelector('[data-setting-result]').textContent,
        option: (id, value) => row(id).querySelectorAll('[data-setting-value]').find((button) => button.dataset.settingValue === value),
        async press(target) { await container.fire('click', { target }); await settle(); } };
}

test('every key of the plain pages has exactly one row, on a page that is registered, and the module stays data', () => {
    const mine = ROWS.filter((row) => MY_PAGES.includes(row.page));
    const keys = mine.flatMap((row) => row.keys);
    assert.deepEqual(keys.filter((key, i) => keys.indexOf(key) !== i), [], 'no key is written by two rows');
    for (const key of ['OUROBOROS_RUNTIME_MODE', 'OUROBOROS_SAFETY_MODE', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE', 'OUROBOROS_SAFETY_OWNER_RULES',
        'OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS', 'OUROBOROS_TASK_REVIEW_MODE', 'OUROBOROS_REVIEW_MAX_CYCLES',
        'OUROBOROS_UI_LANGUAGE', 'OUROBOROS_DESKTOP_KEEP_RUNNING', 'OUROBOROS_SERVER_HOST', 'OUROBOROS_NETWORK_PASSWORD', 'OUROBOROS_MAX_WORKERS',
        'OUROBOROS_UI_DIR', 'OUROBOROS_EXTRA_CA_BUNDLE']) {
        assert.equal(ROWS.filter((row) => row.keys.includes(key)).length, 1, `${key} has one row in the whole module`);
        assert.ok(MY_PAGES.includes(ROWS.find((row) => row.keys.includes(key)).page), key);
    }
    for (const path of MY_PAGES) {
        assert.equal(settingsPageFor(path)?.prefix, path, `${path} is a registered page of its own`);
        assert.ok(rowsOf(path).length, `${path} has rows`);
    }
    // Every door of these pages leads to a page that exists here, to a page of another lane's family, or out by a door id.
    const families = new Set(['models', 'agents', 'skill']);
    for (const row of mine.filter((each) => each.control.kind === 'door')) {
        const to = row.control.to;
        assert.ok(MY_PAGES.includes(to) || families.has(to.split('/')[0]) || /^(dashboard|page|main):/.test(to), `${row.id} leads to ${to}`);
    }
    // The owner writers: each key takes its own endpoint, and what asks first is named.
    assert.deepEqual(['OUROBOROS_RUNTIME_MODE', 'OUROBOROS_SAFETY_MODE', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE', 'OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS',
        'OUROBOROS_SERVER_HOST'].map((id) => [rowById(id).writer, rowById(id).confirm]),
    [['runtimeMode', 'raiseAccess'], ['safetyMode', 'lowerSafety'], ['safetyMode', 'lowerSafety'], ['autoGrant', 'autoGrantOn'], ['generic', 'openNetwork']]);
    assert.deepEqual(JSON.parse(JSON.stringify(ROWS)), ROWS);
    // A page's rare rows sit behind its one fold: the fold rows of each page are few and named.
    assert.deepEqual(mine.filter((row) => row.fold).map((row) => row.id), ['appearance:translations', 'computer:reset']);
});

test('the Safety scale reads Off, Outgoing, + Commands wherever it is drawn, and stores off, light, full', async (t) => {
    const words = SAFETY_LEVELS.map(({ value, label, note }) => ({ value, label, note }));
    assert.deepEqual(words.map((level) => [level.value, level.label]), [['off', 'Off'], ['light', 'Outgoing'], ['full', '+ Commands']]);
    // The rows restate the scale as data: the same values, labels and lines, for both levels.
    for (const id of ['OUROBOROS_SAFETY_MODE', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE']) assert.deepEqual(rowById(id).control.options, words, id);
    assert.deepEqual(['off', 'light', 'full'].map((value) => policyValueLabel(value, 'coverage')), ['Off', 'Outgoing', '+ Commands']);
    // Drawn: the strip's words, and the chosen level's line as the row's one line.
    const page = await open(t, 'permissions');
    for (const id of ['OUROBOROS_SAFETY_MODE', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE']) {
        assert.deepEqual(page.row(id).querySelectorAll('[data-setting-value]').map((button) => button.textContent), ['Off', 'Outgoing', '+ Commands']);
    }
    assert.equal(page.meta('OUROBOROS_SAFETY_MODE'), 'Also checks selected commands and edits, including some hooks, skill files and agent instructions. Routine reads, test runs and ordinary edits in your workspace or home usually need no model check. It does not inspect files a command loads or restrict program access.');
    assert.equal(page.meta('OUROBOROS_CONSCIOUSNESS_SAFETY_MODE'), 'Messages, posts, skills, connectors and starting work are read first.');
    // No module of the client spells the old labels of this scale beside its stored values.
    for (const name of fs.readdirSync(new URL('../modules/', import.meta.url)).filter((file) => file.endsWith('.js'))) {
        const source = fs.readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8');
        assert.doesNotMatch(source, /label: 'Full'|full: 'Full'|Off · Light · Full|Light or Full|Light \/ Full/, name);
    }
    // The Access levels and the autonomy words keep their names.
    assert.deepEqual(rowById('OUROBOROS_RUNTIME_MODE').control.options.map((option) => option.label), ['Light', 'Advanced', 'Pro', 'Cyber Pro']);
});

test('Permissions paints both Safety sources, drops the old source on press, and waits for a missing level', async (t) => {
    const own = 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE';
    const owner = 'OUROBOROS_SAFETY_MODE';
    const route = '/api/owner/safety-mode';
    const write = deferred();
    let known = true;
    const page = await open(t, 'permissions', { values: { [owner]: 'light', [own]: 'full' },
        configure(server, routes) {
            const document = server.document;
            server.document = () => {
                const data = document();
                data._meta.policy_state.supervisor = { next_task: data[owner], source: data[owner] === 'light' ? 'environment' : 'saved' };
                data._meta.policy_state.consciousness_supervisor = known
                    ? { next_task: data[own], source: 'saved' } : { source: 'unknown' };
                if (!known) delete data[own];
                return data;
            };
            const send = routes.get(route);
            routes.set(route, async (...args) => { await write.promise; return send(...args); });
        } });
    assert.match(page.meta(owner), /read first\. From the launch environment\.$/);
    assert.match(page.meta(own), /or restrict program access\. Saved in Settings\.$/);
    known = false;
    await page.shown();
    assert.equal(page.meta(own), 'Could not read the Safety level. Reopen Settings to try again.');
    assert.equal(page.option(own, 'full').disabled, true);
    assert.equal(page.option(owner, 'full').disabled, false);
    known = true;
    await page.shown();
    assert.equal(page.option(own, 'full').disabled, false);

    const press = page.press(page.option(owner, 'full'));
    await settle();
    try {
        assert.match(page.meta(owner), /^Also checks selected commands and edits,/);
        assert.doesNotMatch(page.meta(owner), /From the launch environment/);
    } finally {
        write.resolve();
        await press;
    }
    assert.deepEqual(page.server.writes(route), [{ mode: 'full' }]);
    assert.match(page.meta(owner), /Saved in Settings\.$/);
});

test('Permissions lets the owner settle a readable pending level and still asks before a possible lowering', async (t) => {
    const own = 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE';
    const route = '/api/owner/safety-mode';
    const page = await open(t, 'permissions', { answer: false, values: { [own]: undefined },
        configure(server) {
            const document = server.document;
            server.document = () => {
                const data = document();
                if (data[own] === undefined) {
                    delete data[own];
                    data._meta.policy_state.consciousness_supervisor = {
                        source: 'unknown', after_legacy_upgrade: 'light', without_legacy_upgrade: 'off' };
                } else {
                    data._meta.policy_state.consciousness_supervisor = { source: 'saved', next_task: data[own] };
                }
                return data;
            };
        } });
    assert.match(page.meta(own), /Outgoing if Settings initializes this level, otherwise Off\. Choose a level for new tasks\./);
    assert.deepEqual(page.row(own).querySelectorAll('[data-setting-value]')
        .map((button) => [button.getAttribute('aria-pressed'), button.disabled]),
        [['false', false], ['false', false], ['false', false]]);
    await page.press(page.option(own, 'off'));
    assert.equal(page.asked.length, 1);
    assert.equal(page.asked[0].danger, true);
    assert.match(page.asked[0].body, /could be Outgoing.*may lower coverage/);
    assert.deepEqual(page.server.writes(route), [], 'declining leaves the existing coverage unchanged');
    await page.press(page.option(own, 'full'));
    assert.equal(page.asked.length, 1, 'the stronger level needs no lower-level confirmation');
    assert.equal(page.server.writes(route).length, 1);
    assert.equal(page.server.writes(route)[0].mode, 'full');
    assert.equal(page.option(own, 'full').getAttribute('aria-pressed'), 'true');
    assert.match(page.meta(own), /Saved in Settings\.$/);
});

test('Permissions explains why a failed policy projection has no operable Safety level', async (t) => {
    const own = 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE';
    const page = await open(t, 'permissions', { configure(server) {
        const document = server.document;
        server.document = () => {
            const data = document();
            delete data._meta.policy_state;
            delete data[own];
            return data;
        };
    } });
    assert.equal(page.meta(own), 'Could not read the Safety level. Reopen Settings to try again.');
    assert.equal(page.option(own, 'full').disabled, true);
    await page.press(page.option(own, 'full'));
    assert.deepEqual(page.server.writes('/api/owner/safety-mode'), []);
});

test('Access is four choices, each with its line; its meta says both values while a restart waits and one line otherwise', async (t) => {
    const page = await open(t, 'permissions');
    const access = page.row('OUROBOROS_RUNTIME_MODE');
    assert.equal(access.dataset.kind, 'choices');
    const options = access.querySelectorAll('[role="radio"]');
    assert.deepEqual(options.map((button) => button.querySelector('.settings-choice-name').textContent), ['Light', 'Advanced', 'Pro', 'Cyber Pro']);
    assert.equal(options[3].querySelector('.settings-choice-note').textContent, 'Full say over itself and this computer. Asks for reviews when it judges.');
    assert.equal(access.querySelector('[role="radiogroup"]').getAttribute('aria-labelledby'), 'setting-OUROBOROS_RUNTIME_MODE-name');
    assert.deepEqual(options.map((button) => button.getAttribute('aria-checked')), ['false', 'false', 'true', 'false']);
    assert.deepEqual(options.map((button) => button.tabIndex), [-1, -1, 0, -1], 'one tab stop: the chosen level');
    assert.equal(page.meta('OUROBOROS_RUNTIME_MODE'), 'How far it reaches into its own code and this computer.');
    assert.deepEqual(access.querySelectorAll('[data-setting-mark]').map((mark) => mark.textContent), ['', '', '', ''], 'nothing waits: no mark');
    // The setup wizard says the same four sentences: its contract, as the server builds it for a fresh install.
    const { contract } = JSON.parse(fs.readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));
    assert.deepEqual(contract.runtimeModes.map((mode) => [mode.value, mode.label, mode.copy]),
        rowById('OUROBOROS_RUNTIME_MODE').control.options.map((option) => [option.value, option.label, option.note]));

    // Raising asks first; declined, nothing is sent and nothing changes.
    page.asked.length = 0;
    const declined = await open(t, 'permissions', { answer: false });
    await declined.press(declined.option('OUROBOROS_RUNTIME_MODE', 'cyber_pro'));
    assert.equal(declined.asked[0].title, 'Raise Access');
    assert.deepEqual(declined.server.writes('/api/owner/runtime-mode'), []);
    assert.equal(declined.option('OUROBOROS_RUNTIME_MODE', 'pro').getAttribute('aria-checked'), 'true');

    const raised = await open(t, 'permissions');
    await raised.press(raised.option('OUROBOROS_RUNTIME_MODE', 'cyber_pro'));
    assert.match(raised.asked[0].body, /^Raise Access from Pro to Cyber Pro\?/);
    assert.deepEqual(raised.server.writes('/api/owner/runtime-mode'), [{ mode: 'cyber_pro' }]);
    assert.equal(raised.meta('OUROBOROS_RUNTIME_MODE'), 'Running: Pro · after restart: Cyber Pro', 'both values, from the read after the write');
    assert.equal(raised.line('OUROBOROS_RUNTIME_MODE'), 'Saved · applies after restart');
    const marks = raised.row('OUROBOROS_RUNTIME_MODE').querySelectorAll('[data-setting-mark]').map((mark) => mark.textContent);
    assert.deepEqual(marks, ['', '', 'Now', 'After restart'], 'the level in force and the chosen one, in words');
    assert.equal(raised.option('OUROBOROS_RUNTIME_MODE', 'cyber_pro').getAttribute('aria-checked'), 'true');
    // Lowering back to the level in force asks nothing, and nothing waits any more.
    raised.asked.length = 0;
    await raised.press(raised.option('OUROBOROS_RUNTIME_MODE', 'pro'));
    assert.deepEqual(raised.asked, []);
    assert.equal(raised.meta('OUROBOROS_RUNTIME_MODE'), 'How far it reaches into its own code and this computer.');
    assert.deepEqual(raised.row('OUROBOROS_RUNTIME_MODE').querySelectorAll('[data-setting-mark]').map((mark) => mark.textContent), ['', '', '', '']);
});

test('a choices group is one radio group: the arrows, Home and End move between its options and only a press chooses', async (t) => {
    const page = await open(t, 'permissions');
    const key = async (from, name) => {
        let prevented = false;
        await page.container.fire('keydown', { target: from, key: name, preventDefault: () => { prevented = true; } });
        return [page.document.activeElement?.dataset?.settingValue, prevented];
    };
    const option = (value) => page.option('OUROBOROS_RUNTIME_MODE', value);
    assert.deepEqual(await key(option('pro'), 'ArrowDown'), ['cyber_pro', true]);
    assert.deepEqual(await key(option('cyber_pro'), 'ArrowDown'), ['light', true], 'it wraps');
    assert.deepEqual(await key(option('light'), 'ArrowUp'), ['cyber_pro', true]);
    assert.deepEqual(await key(option('pro'), 'Home'), ['light', true]);
    assert.deepEqual(await key(option('pro'), 'End'), ['cyber_pro', true]);
    page.document.activeElement = null;
    assert.deepEqual(await key(option('pro'), 'a'), [undefined, false], 'any other key is left alone');
    // A strip is not a radio group: its buttons take no arrows.
    assert.deepEqual(await key(page.option('OUROBOROS_SAFETY_MODE', 'full'), 'ArrowDown'), [undefined, false]);
    assert.deepEqual(page.server.posts, [], 'moving the focus writes nothing');
    // The control carries no hover title and no inline style, like the strip.
    const html = settingsRow(rowById('OUROBOROS_RUNTIME_MODE'));
    assert.doesNotMatch(html, / title=| style=/);
});

test('lowering a Safety level asks first and raising one does not', async (t) => {
    const page = await open(t, 'permissions');
    await page.press(page.option('OUROBOROS_SAFETY_MODE', 'light'));
    assert.deepEqual(page.asked.map((dialog) => [dialog.title, dialog.danger]), [['Lower a safety level', true]]);
    assert.match(page.asked[0].body, /not every unchecked step has a log entry/, 'the question promises no fuller log than its row');
    assert.match(page.asked[0].body, /^Lower the safety level for work you gave it from \+ Commands to Outgoing\?/);
    assert.deepEqual(page.server.writes('/api/owner/safety-mode'), [{ mode: 'light' }]);
    assert.equal(page.line('OUROBOROS_SAFETY_MODE'), 'Saved · applies to new tasks · was + Commands');
    assert.equal(page.meta('OUROBOROS_SAFETY_MODE'), 'Messages, posts, skills, connectors and starting work are read first.', 'the line follows the level');
    // Raising: the other level goes from Outgoing to + Commands with no question.
    page.asked.length = 0;
    await page.press(page.option('OUROBOROS_CONSCIOUSNESS_SAFETY_MODE', 'full'));
    assert.deepEqual(page.asked, []);
    assert.deepEqual(page.server.writes('/api/owner/safety-mode')[1], { mode: 'full', kind: 'consciousness' });
    // A lowering the owner declines sends nothing and leaves the level.
    const declined = await open(t, 'permissions', { answer: false });
    await declined.press(declined.option('OUROBOROS_SAFETY_MODE', 'off'));
    assert.equal(declined.asked.length, 1);
    assert.deepEqual(declined.server.writes('/api/owner/safety-mode'), []);
    assert.equal(declined.option('OUROBOROS_SAFETY_MODE', 'full').getAttribute('aria-pressed'), 'true');
});

test('Permissions and checks: three questions and what it is trusted with, doors that say their fact, the review cap in sight, no hover title', async (t) => {
    const page = await open(t, 'permissions', { values: { OUROBOROS_MODEL_SAFETY: 'anthropic::claude-opus-5.5' } });
    assert.deepEqual(page.container.querySelectorAll('.settings-card-title').map((title) => title.textContent),
        ['What it may change', 'Who watches its actions', 'Who checks its results', 'Trust it without asking']);
    // Shown whatever level is chosen: reading a step is not confining it.
    const supervisorCard = page.row('OUROBOROS_SAFETY_MODE').closest('.settings-card');
    assert.equal(supervisorCard.querySelector('.settings-card-lead').textContent,
        'The Safety Supervisor is a second model that checks selected actions before they run. It does not limit what a running program can access.');
    assert.equal(page.meta('permissions:rules'),
        'Ouroboros reads them every time; the Supervisor reads them when it checks an action.');
    assert.deepEqual(page.container.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow), [
        'OUROBOROS_RUNTIME_MODE', 'OUROBOROS_SAFETY_MODE', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE', 'permissions:rules', 'permissions:supervisor',
        'permissions:second-check', 'OUROBOROS_TASK_REVIEW_MODE', 'OUROBOROS_REVIEW_MAX_CYCLES', 'permissions:reviewers',
        'OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS']);
    // The cap on paid review rounds stands in the card of what it limits, in sight: this page folds nothing away.
    assert.deepEqual(page.container.querySelectorAll('.settings-card')
        .find((each) => each.querySelector('.settings-card-title')?.textContent === 'Who checks its results')
        .querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow),
    ['OUROBOROS_TASK_REVIEW_MODE', 'OUROBOROS_REVIEW_MAX_CYCLES', 'permissions:reviewers']);
    assert.equal(page.container.querySelectorAll('details[data-settings-fold]').length, 0);
    assert.equal(page.meta('permissions:supervisor'), 'claude-opus-5.5');
    assert.equal(page.meta('permissions:second-check'), 'Off');
    assert.equal(page.container.querySelector('[data-safety-skips]').textContent, 'No safety checks let through in the last 24 h.',
        'the counter is read when the page is shown');
    assert.equal(page.container.querySelector('[data-safety-spares]').textContent,
        'No safety check went to a spare model in the last 24 h. 0 checks with a recorded verdict in the same span.',
        'the spare-model line is read from the same tail');
    for (const [id, to] of [['permissions:rules', 'rules'], ['permissions:supervisor', 'models/role/safety'], ['permissions:second-check', 'permissions/second-check'],
        ['permissions:reviewers', 'agents']]) {
        await page.press(page.row(id));
        assert.equal(page.opened.at(-1), to, id);
    }
    // The cap is changed where it stands: one press writes its one key, and the pressed option is the chosen one.
    const CAP = 'OUROBOROS_REVIEW_MAX_CYCLES';
    const offered = (shown) => shown.row(CAP).querySelectorAll('[data-setting-value]').map((button) => button.dataset.settingValue);
    assert.deepEqual([page.row(CAP).querySelector('.ui-row-title').textContent, page.meta(CAP)], ['Max review cycles', 'Paid cycles per task and kind of review; code review across its copies, repositories and Continue.']);
    assert.deepEqual(offered(page), ['1', '2', '3', '5', 'unlimited']);
    assert.equal(page.option(CAP, '2').getAttribute('aria-pressed'), 'true');
    await page.press(page.option(CAP, 'unlimited'));
    assert.deepEqual(page.server.writes('/api/settings'), [{ [CAP]: 'unlimited' }]);
    assert.equal(page.option(CAP, 'unlimited').getAttribute('aria-pressed'), 'true');
    // Turning the grant on asks first; turning it off does not.
    await page.press(page.row('OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS'));
    const grant = page.row('OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS').querySelector('[data-setting-control]');
    grant.checked = true;
    await page.container.fire('change', { target: grant });
    await settle();
    assert.equal(page.asked.at(-1).title, 'Give reviewed skills their keys?');
    assert.deepEqual(page.server.writes('/api/owner/auto-grant'), [{ enabled: true }]);
    assert.doesNotMatch(settingsPageSource(), / title="/, 'what a row needs to say is in its meta or its result line');
    // (A page opened anew: it comes last, since opening it forgets the first one's rows.)
    // A stored number the strip does not offer is shown as the chosen one, and stays offered after another choice.
    const kept = await open(t, 'permissions', { values: { [CAP]: '4' } });
    assert.deepEqual(offered(kept), ['1', '2', '3', '4', '5', 'unlimited']);
    assert.equal(kept.option(CAP, '4').getAttribute('aria-pressed'), 'true');
    await kept.press(kept.option(CAP, '5'));
    assert.deepEqual(offered(kept), ['1', '2', '3', '4', '5', 'unlimited'], 'the way back stays');
    assert.equal(kept.option(CAP, '5').getAttribute('aria-pressed'), 'true');
    assert.match(kept.line(CAP), /^Saved.*was 4/, 'and the row still says what the press did: the page was not drawn again');
    await kept.press(kept.option(CAP, '4'));
    assert.deepEqual(kept.server.writes('/api/settings'), [{ [CAP]: '5' }, { [CAP]: '4' }]);
});

async function openHeldSecondCheck(t, { initial = {}, connections, withheld = [], subagentsFast } = {}) {
    const { Stub, world, settle } = await import('./helpers/settings_dom.js');
    const { mountSecondCheckPage } = await import('../modules/settings_safety.js');
    const { createModelCatalogStore } = await import('../modules/model_catalog_store.js');
    const { env } = world(t);
    const host = new Stub(); env.document.body.append(host);
    const catalog = createModelCatalogStore();
    const ceiling = deferred();
    const server = fakeServer(env.routes, initial);
    server.connections = connections;
    server.subagentsFast = subagentsFast;
    const calls = [];
    env.routes.set('/api/model-catalog?view=sources', () => {
        calls.push('/api/model-catalog?view=sources');
        return ceiling.promise;
    });
    const editor = mountSecondCheckPage(host, { ctx: { readSettings: async () => {
        const doc = server.document();
        if (server.connections) doc._meta.connections = structuredClone(server.connections);
        doc._meta.role_fast_withheld = [...withheld];
        doc._meta.setup_contract = { scopedModelCatalogs: true };
        doc._meta.tokens = Object.fromEntries(Object.keys(secondCheckSettings()).map(key => [key, `read-${doc[key] || ''}`]));
        if (doc.OUROBOROS_SUBAGENTS !== undefined) {
            const rawSub = typeof doc.OUROBOROS_SUBAGENTS === 'string' ? doc.OUROBOROS_SUBAGENTS : JSON.stringify(doc.OUROBOROS_SUBAGENTS);
            doc._meta.tokens.OUROBOROS_SUBAGENTS = `read-${rawSub}`;
        }
        if (server.subagentsFast) doc._meta.available_subagents = { fast: structuredClone(server.subagentsFast) };
        if (server.fastProof) doc._meta.tokens.OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING += '-' + server.fastProof;
        return doc;
    } }, catalog });
    t.after(() => editor.unmount());
    await settle();
    const find = (selector) => host.querySelector(`[data-${selector}]`);
    return { editor, host, catalog, server, ceiling, calls, writes: () => server.writes('/api/owner/safety-model').map(({ settings }) => settings),
        source: find('recheck-source'), model: find('recheck-model'), account: find('recheck-account'),
        tier: find('recheck-processing'), save: find('editor-save'), off: find('recheck-off') };
}

function secondCheckSettings(model, account, tier) {
    return { OUROBOROS_MODEL_SAFETY_RECHECK: model, OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: account,
        OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: tier };
}

test('Second check keeps Fast within a key, restores it on return and clears it on a new source', async (t) => {
    const { source, model, tier, host, save, writes, server } = await openHeldSecondCheck(t, {
        initial: secondCheckSettings('openai@one::a', '', 'fast'),
    });
    const note = host.querySelector('[data-fast-reset]');
    for (const [value, expected] of [['b', 'fast'], ['openai@two::b', ''], ['openai@one::c', 'fast']]) {
        model.value = value;
        await model.fire('input', { target: model });
        assert.deepEqual([tier.value, note.hidden], [expected, Boolean(expected)]);
    }
    model.value = 'c';
    await model.fire('input', { target: model });
    source.value = 'anthropic';
    await source.fire('change', { target: source });
    assert.equal(tier.value, '');
    assert.equal(note.hidden, false);
    await save.fire('click');
    assert.deepEqual(writes(), [secondCheckSettings('anthropic::c', '', '')]);
    assert.ok(!('role_options' in server.writes('/api/owner/safety-model')[0]));
    assert.equal(note.hidden, true);
});

test('Second check shows the pasted key before Fast is picked again on it', async (t) => {
    const connections = ['one', 'two'].map(name => ({ id: 'openai@' + name, kind: 'openai', name, configured: true,
        revision: 'openai@' + name + '#' + 'a'.repeat(24) }));
    const { source, model, tier, host, save, server } = await openHeldSecondCheck(t, {
        initial: secondCheckSettings('openai@one::a', '', 'fast'), connections,
    });
    model.value = 'openai@two::b';
    await model.fire('input', { target: model, inputType: 'insertFromPaste' });
    assert.deepEqual([source.value, model.value, tier.value], ['openai@two', 'b', '']);
    tier.value = 'fast';
    await tier.fire('change', { target: tier });
    assert.ok(host.querySelector('[data-fast-reset]').hidden);
    globalThis.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'permissions/second-check' } }));
    await settle();
    await save.fire('click');
    const endpoint = '/api/owner/safety-model';
    assert.deepEqual(server.writes(endpoint), [{
        settings: secondCheckSettings('openai@two::b', '', 'fast'), role_options: 'safety_recheck',
        if_unchanged: { ...secondCheckSettings('read-openai@one::a', 'read-', 'read-fast'), connection: connections[1].revision },
    }]);
    model.value = 'c';
    await model.fire('input', { target: model });
    await save.fire('click');
    assert.deepEqual(server.writes(endpoint)[1], {
        settings: secondCheckSettings('openai@two::c', '', 'fast'),
        if_unchanged: { ...secondCheckSettings('read-openai@two::b', 'read-', 'read-fast-confirmed'), connection: connections[1].revision },
    });
});

test('Second check marks Fast picked from Default on a subscription with only the three field guards', async (t) => {
    const route = 'claudexor::codex=fixture';
    const { tier, save, server, ceiling } = await openHeldSecondCheck(t, {
        initial: secondCheckSettings(route, 'first', ''),
    });
    ceiling.resolve(response({ items: [], model_sources_complete: true, model_sources: [{ id: 'codex', processingPreferences: ['fast'] }] }));
    await settle();
    tier.value = 'fast';
    await tier.fire('change', { target: tier });
    await save.fire('click');
    assert.deepEqual(server.writes('/api/owner/safety-model'), [{
        settings: secondCheckSettings(route, 'first', 'fast'), role_options: 'safety_recheck',
        if_unchanged: secondCheckSettings('read-' + route, 'read-first', 'read-'),
    }]);
});

test('an unchanged active Fast cannot settle a lost Second check reselection', async t => {
    const { tier, save, server, editor, host } = await openHeldSecondCheck(t, {
        initial: secondCheckSettings('openai::a', '', 'fast'),
        connections: [{ id: 'openai', kind: 'openai', configured: true, revision: 'openai#' + 'a'.repeat(24) }],
    });
    for (const value of ['', 'fast']) {
        tier.value = value;
        await tier.fire('change', { target: tier });
    }
    server.refuse.set('/api/owner/safety-model', [{ saved: null, error: 'reply lost' }, 502]);
    await save.fire('click');
    assert.equal(server.writes('/api/owner/safety-model')[0].role_options, 'safety_recheck');
    assert.match(host.querySelector('[data-editor-result]').textContent, /Outcome unknown/);
    assert.ok(editor.unsaved());
});

test('a stale Second check save keeps the draft and its original guards until Discard', async (t) => {
    const key = { id: 'openai', kind: 'openai', configured: true, revision: 'openai#' + 'a'.repeat(24) };
    const { host, editor, server, model, tier, save } = await openHeldSecondCheck(t, {
        initial: secondCheckSettings('openai::a', '', 'fast'), connections: [key],
    });
    const endpoint = '/api/owner/safety-model';
    model.value = 'b';
    await model.fire('input', { target: model });
    Object.assign(server.values, secondCheckSettings('anthropic::other', '', 'economy'));
    globalThis.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'permissions/second-check' } }));
    await settle();
    server.refuse.set(endpoint, [{ error: 'changed', code: 'settings_changed_elsewhere', saved: false }, 409]);
    await save.fire('click');
    assert.deepEqual(server.writes(endpoint)[0].if_unchanged, { ...secondCheckSettings('read-openai::a', 'read-', 'read-fast'),
        connection: key.revision });
    assert.deepEqual([editor.unsaved(), model.value, tier.value], [true, 'b', 'fast']);
    assert.match(host.querySelector('[data-editor-result]').textContent, /Changed elsewhere/);
    server.connections = [{ ...key, revision: 'openai#' + 'b'.repeat(24) }];
    globalThis.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'permissions/second-check' } }));
    await settle();
    await save.fire('click');
    assert.match(host.querySelector('[data-editor-result]').textContent, /API key changed/);
    assert.deepEqual([editor.unsaved(), model.value, tier.value], [true, 'b', 'fast']);
    await host.querySelector('[data-editor-discard]').fire('click');
    assert.deepEqual([editor.unsaved(), model.value, tier.value], [false, 'other', 'economy']);
    assert.equal(server.writes(endpoint).length, 1);
});

test('Second check uses fresh subscription source evidence at selection and at Save', async (t) => {
    const { source, model, tier, save, ceiling, calls, writes } = await openHeldSecondCheck(t);
    source.value = 'subscription:claude';
    await source.fire('change', { target: source });
    assert.ok(tier.querySelector('option[value="fast"]'), 'unknown evidence does not exclude Fast');
    model.value = 'fixture';
    await model.fire('input', { target: model });
    assert.deepEqual(calls, ['/api/model-catalog?view=sources']);
    tier.value = 'fast';
    const attempt = save.fire('click');
    assert.deepEqual(writes(), [], 'Save waits for the already requested ceiling');
    ceiling.resolve(response({ items: [], model_sources_complete: true, model_sources: [{ id: 'claude', processingPreferences: [] }] }));
    await attempt;
    assert.deepEqual(writes(), [], 'even a stale field value cannot save an unsupported tier');
    assert.equal(model.value, 'fixture');
    assert.equal(tier.querySelector('option[value="fast"]').hasAttribute('disabled'), true, 'the incompatible draft remains visible');
    tier.value = 'standard';
    await tier.fire('change', { target: tier });
    assert.deepEqual(tier.querySelectorAll('option').map((item) => item.getAttribute('value')), ['', 'standard']);
    await save.fire('click');
    assert.deepEqual(writes(), [secondCheckSettings('claudexor::claude=fixture', '', 'standard')]);
});

for (const change of ['none', 'account', 'clear', 'edit and revert', 'read', 'off', 'unmount']) {
    test(`Second check binds a pending Save to its press: ${change}`, async (t) => {
        const route = 'claudexor::codex=fixture';
        const { account, tier, save, off, ceiling, calls, writes, editor, catalog, server } = await openHeldSecondCheck(t, {
            initial: secondCheckSettings(route, 'first', 'fast'),
        });
        const attempt = save.fire('click');
        assert.deepEqual(writes(), [], 'no POST before the requested source evidence arrives');
        const editAccount = async (value) => { account.value = value; await account.fire('input', { target: account }); };
        if (change === 'account') await editAccount('second');
        if (change === 'clear') await editAccount('');
        if (change === 'edit and revert') { await editAccount('second'); await editAccount('first'); }
        if (change === 'read') {
            server.values.OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT = 'second';
            globalThis.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'permissions/second-check' } }));
            await settle();
            assert.equal(account.value, 'second', 'the clean editor adopted a different saved account');
        }
        if (change === 'off') await off.fire('click');
        if (change === 'unmount') editor.unmount();
        const known = change !== 'clear';
        const sources = [{ id: 'codex', ...(known ? { processingPreferences: ['fast'] } : {}) }];
        ceiling.resolve(response({ items: [], model_sources_complete: true, model_sources: sources }));
        await attempt;
        assert.deepEqual(catalog.index().tiers({ model: route, use_local: false })?.ceiling ?? null, known ? ['fast'] : null);
        if (change === 'off') assert.deepEqual(writes(), [secondCheckSettings('', '', '')]);
        else if (change === 'none') assert.deepEqual(writes(), [secondCheckSettings(route, 'first', 'fast')]);
        else {
            assert.deepEqual(writes(), [], 'a different draft or a closed page cannot turn the old press into a write');
            if (change !== 'unmount') {
                assert.equal(tier.value, 'fast');
                await save.fire('click');
                const expected = { account: 'second', clear: '', 'edit and revert': 'first', read: 'second' }[change];
                assert.deepEqual(writes(), [secondCheckSettings(route, expected, 'fast')]);
            }
        }
        assert.deepEqual(calls, ['/api/model-catalog?view=sources'], 'every allowed press uses the same source read');
    });
}

test('Second check says its state in one phrase and opens the dedicated permissions/second-check page', async (t) => {
    const page = await open(t, 'permissions', { values: { OUROBOROS_SUBAGENTS: { enabled: true, items: [] } } });
    const door = page.row('permissions:second-check');
    assert.equal(page.meta('permissions:second-check'), 'Off');
    // A door row is one press, so its More is the element right after it, never inside the button.
    const more = door.nextElementSibling;
    assert.deepEqual([more?.tagName?.toLowerCase(), more?.classList?.contains('settings-row-more'), door.querySelector('details')],
        ['details', true, null]);
    assert.equal(more.querySelector('summary').textContent, 'More');
    assert.equal(more.querySelector('.settings-row-copy').textContent,
        'Runs blind on the same masked call only when the Safety Supervisor flags an action (zero cost on SAFE calls), and replaces the first verdict.');
    await page.press(door);
    assert.equal(page.opened.at(-1), 'permissions/second-check');
    // A door without a More draws none after it.
    assert.equal(page.row('permissions:supervisor').nextElementSibling, door);

    // Mount the dedicated Second check page: Source picker composes provider routes, no Ultrafast option,
    // sends app origin + if_unchanged tokens, distinguishes dormant legacy marks, and Turn off clears it.
    const recheckPage = await open(t, 'permissions/second-check', { values: { OUROBOROS_MODEL_SAFETY_RECHECK: '' } });
    const sourceSelect = recheckPage.container.querySelector('[data-recheck-source]');
    const modelInput = recheckPage.container.querySelector('[data-recheck-model]');
    const procSelect = recheckPage.container.querySelector('[data-recheck-processing]');
    assert.doesNotMatch(procSelect.innerHTML, /ultrafast/, 'Processing never offers Main-only Ultrafast');
    sourceSelect.value = 'anthropic';
    await sourceSelect.fire('change', { target: sourceSelect });
    modelInput.value = 'claude-opus-5.5';
    await modelInput.fire('input', { target: modelInput });
    procSelect.value = 'standard';
    await procSelect.fire('change', { target: procSelect });
    const saveBtn = recheckPage.container.querySelector('[data-editor-save]');
    const offBtn = recheckPage.container.querySelector('[data-recheck-off]');
    await saveBtn.fire('click');
    await settle();
    const firstWrite = recheckPage.server.writes('/api/owner/safety-model').at(-1);
    assert.deepEqual(firstWrite.settings, {
        OUROBOROS_MODEL_SAFETY_RECHECK: 'anthropic::claude-opus-5.5',
        OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: '',
        OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: 'standard',
    });
    await offBtn.fire('click');
    await settle();
    const secondWrite = recheckPage.server.writes('/api/owner/safety-model').at(-1);
    assert.deepEqual(secondWrite.settings, {
        OUROBOROS_MODEL_SAFETY_RECHECK: '',
        OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: '',
        OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: '',
    });

    // A dormant legacy mark (disabled row) is NOT pre-filled as active or called "Currently using".
    const dormant = await open(t, 'permissions/second-check', { values: {
        OUROBOROS_MODEL_SAFETY_RECHECK: '',
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'old', enabled: false, rechecks_flags: true, delivery: 'packet',
            route: { kind: 'api_model', target_id: 'openai/gpt-5.6-sol' },
        }] }),
    } });
    assert.equal(dormant.container.querySelector('[data-recheck-model]').value, '');
    assert.match(dormant.container.querySelector('[data-recheck-legacy]').textContent, /currently off/i);
    assert.doesNotMatch(dormant.container.querySelector('[data-recheck-legacy]').textContent, /Currently using/);

    // Flat OUROBOROS_SUBAGENT_COMPUTERS remote placement marks legacy subscription row off (never pre-filled).
    const remoteLegacy = await open(t, 'permissions/second-check', { values: {
        OUROBOROS_MODEL_SAFETY_RECHECK: '',
        OUROBOROS_SUBAGENT_COMPUTERS: JSON.stringify({ second: 'vps' }),
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'second', enabled: true, rechecks_flags: true, delivery: 'packet',
            route: { kind: 'api_model', target_id: 'claudexor::codex=gpt-6.3-astra' },
        }] }),
    } });
    assert.equal(remoteLegacy.container.querySelector('[data-recheck-model]').value, '');
    assert.match(remoteLegacy.container.querySelector('[data-recheck-legacy]').textContent, /remote engine/i);

    // Subscription harness picker composes claudexor::<harness>=<model>, and xhigh legacy effort is disclosed.
    const xhighLegacy = await open(t, 'permissions/second-check', { values: {
        OUROBOROS_MODEL_SAFETY_RECHECK: '',
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'deep', enabled: true, rechecks_flags: true, delivery: 'packet', effort: 'xhigh',
            route: { kind: 'api_model', target_id: 'claudexor::codex=gpt-6.3-astra' },
        }] }),
    } });
    assert.match(xhighLegacy.container.querySelector('[data-recheck-legacy]').textContent, /xhigh effort.*High effort/);
    assert.equal(xhighLegacy.container.querySelector('[data-recheck-source]').value, 'subscription:codex');
    assert.equal(xhighLegacy.container.querySelector('[data-recheck-model]').value, 'gpt-6.3-astra');
    await xhighLegacy.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(xhighLegacy.server.writes('/api/owner/safety-model').at(-1).settings.OUROBOROS_MODEL_SAFETY_RECHECK,
        'claudexor::codex=gpt-6.3-astra');
    // A mark without effort runs at low on the host (safety_evidence reads none as low): the note says so and that Save
    // makes it High; Save writes the dedicated route as for any other mark.
    const lowLegacy = await open(t, 'permissions/second-check', { values: {
        OUROBOROS_MODEL_SAFETY_RECHECK: '',
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'deep', enabled: true, rechecks_flags: true, delivery: 'packet',
            route: { kind: 'api_model', target_id: 'claudexor::codex=gpt-6.3-astra' },
        }] }),
    } });
    assert.match(lowLegacy.container.querySelector('[data-recheck-legacy]').textContent, /low effort.*High effort/);
    await lowLegacy.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(lowLegacy.server.writes('/api/owner/safety-model').at(-1).settings.OUROBOROS_MODEL_SAFETY_RECHECK,
        'claudexor::codex=gpt-6.3-astra');
    // A level in the model's name is the one sent, now and after Save (`@default` is this computer's engine): the note
    // names it instead of a switch from low to High.
    const namedLegacy = await open(t, 'permissions/second-check', { values: {
        OUROBOROS_MODEL_SAFETY_RECHECK: '',
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'fast', enabled: true, rechecks_flags: true, delivery: 'packet',
            route: { kind: 'api_model', target_id: 'claudexor@default::cursor =grok-4.7-xhigh-fast' },
        }] }),
    } });
    const namedNote = namedLegacy.container.querySelector('[data-recheck-legacy]').textContent;
    assert.match(namedNote, /model name.*xhigh effort/i);
    assert.doesNotMatch(namedNote, /low effort|switches to High/);
    assert.equal(namedLegacy.container.querySelector('[data-recheck-source]').value, 'subscription:cursor');
    await namedLegacy.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(namedLegacy.server.writes('/api/owner/safety-model').at(-1).settings.OUROBOROS_MODEL_SAFETY_RECHECK,
        'claudexor::cursor=grok-4.7-xhigh-fast');

    // Error envelope handling: 500 with body.saved=true never claims "Not saved.", 409 reloads, unknown stays unknown,
    // and a background read arriving while dirty does NOT overwrite draftBaseline tokens.
    const sentOpts = [];
    let readIdx = 0;
    const reads = [
        { OUROBOROS_MODEL_SAFETY_RECHECK: 'openai/a', _meta: { tokens: { OUROBOROS_MODEL_SAFETY_RECHECK: 'tok-A' } } },
        { OUROBOROS_MODEL_SAFETY_RECHECK: 'openai/b', _meta: { tokens: { OUROBOROS_MODEL_SAFETY_RECHECK: 'tok-B' } } },
    ];
    let saveBehavior = () => Promise.resolve({ ok: true });
    const customBox = new NodeStub();
    const customHandle = settingsPageFor('permissions/second-check').mount(customBox, {
        path: 'permissions/second-check', row: '',
        ctx: { readSettings: async () => reads[Math.min(readIdx++, reads.length - 1)] },
        save: (payload, opts) => { sentOpts.push({ payload, opts }); return saveBehavior(payload, opts); },
    });
    t.after(() => customHandle.unmount());
    await settle();
    const cModel = customBox.querySelector('[data-recheck-model]');
    cModel.value = 'openai/draft';
    await cModel.fire('input', { target: cModel });
    // Trigger background page-shown read returning tok-B while dirty -> Save must still send tok-A!
    globalThis.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'permissions/second-check' } }));
    await settle();
    const err500 = Object.assign(new Error('HTTP 500'), { status: 500, body: { saved: true, error: 'projection failed' } });
    saveBehavior = () => Promise.reject(err500);
    await customBox.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(sentOpts.at(-1).opts.ifUnchanged.OUROBOROS_MODEL_SAFETY_RECHECK, 'tok-A');
    assert.match(customBox.querySelector('[data-editor-result]').textContent, /Saved, with a follow-up error/);
    const err409 = Object.assign(new Error('HTTP 409'), { status: 409, body: { code: 'settings_changed_elsewhere', error: 'changed' } });
    saveBehavior = () => Promise.reject(err409);
    await customBox.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.match(customBox.querySelector('[data-editor-result]').textContent, /Changed elsewhere/);
    // Lost response reconciles against the re-read: when the saved read matches the submitted payload, settles Saved.
    reads.push({ OUROBOROS_MODEL_SAFETY_RECHECK: 'openai/lost-ok', OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: '',
        OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: '', _meta: { tokens: { OUROBOROS_MODEL_SAFETY_RECHECK: 'tok-C' } } });
    readIdx = reads.length - 1;
    cModel.value = 'openai/lost-ok';
    await cModel.fire('input', { target: cModel });
    saveBehavior = () => Promise.reject(new TypeError('network dropped'));
    await customBox.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.match(customBox.querySelector('[data-editor-result]').textContent, /Saved · applies from the next task/);
    // Lost Turn off must NOT claim Saved when a legacy rechecks_flags row still survives on disk.
    const survivingLegacy = {
        OUROBOROS_MODEL_SAFETY_RECHECK: '', OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: '', OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: '',
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'leg', enabled: true, rechecks_flags: true, delivery: 'packet',
            route: { kind: 'api_model', target_id: 'openai/gpt-5.6-sol' },
        }] }),
        _meta: { tokens: { OUROBOROS_MODEL_SAFETY_RECHECK: 'tok-L', OUROBOROS_SUBAGENTS: 'tok-S' } },
    };
    reads.push(survivingLegacy);
    readIdx = reads.length - 1;
    globalThis.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'permissions/second-check' } }));
    await settle();
    await customBox.querySelector('[data-recheck-off]').fire('click');
    await settle();
    assert.match(customBox.querySelector('[data-editor-result]').textContent, /Outcome unknown/);
    // Once the legacy mark is actually cleared on disk, a lost Turn off reconciles as Saved.
    reads.push({
        OUROBOROS_MODEL_SAFETY_RECHECK: '', OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: '', OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: '',
        OUROBOROS_SUBAGENTS: JSON.stringify({ enabled: true, items: [{
            subagent_id: 'leg', enabled: true, rechecks_flags: false, delivery: 'packet',
            route: { kind: 'api_model', target_id: 'openai/gpt-5.6-sol' },
        }] }),
        _meta: { tokens: { OUROBOROS_MODEL_SAFETY_RECHECK: 'tok-L2', OUROBOROS_SUBAGENTS: 'tok-S2' } },
    });
    readIdx = reads.length - 1;
    await customBox.querySelector('[data-recheck-off]').fire('click');
    await settle();
    assert.match(customBox.querySelector('[data-editor-result]').textContent, /Saved · Second check is off from the next task/);
});

test('Second check left half made comes back as it was left, and so does what became of its Save meanwhile', async (t) => {
    forgetSettingRows();
    const env = setup(t), server = fakeServer(env.routes, { OUROBOROS_MODEL_SAFETY_RECHECK: '' });
    const path = 'permissions/second-check', pane = new NodeStub(), save = '/api/owner/safety-model';
    const levels = createSectionLevels({ pane, shown: () => true, ctx: { readSettings } });
    t.after(() => levels.destroy());
    const show = async () => { levels.open(path); levels.showTop(); levels.announce(); await settle(); };
    const leave = () => levels.closeLevels(0);
    const part = (hook) => pane.querySelector(`[data-${hook}]`);
    const typed = { 'recheck-source': 'anthropic', 'recheck-model': 'claude-opus-5.5', 'recheck-account': 'team', 'recheck-processing': 'standard' };
    const shown = () => [Object.fromEntries(Object.keys(typed).map((hook) => [hook, part(hook).value])), part('editor-result').textContent];
    await show();
    leave();
    assert.equal(levels.handleFor(path), undefined, 'a page nobody typed in is drawn anew');
    await show();
    for (const [hook, value] of Object.entries(typed)) {
        part(hook).value = value;
        await part(hook).fire(part(hook).tagName === 'select' ? 'change' : 'input', { target: part(hook) });
    }
    leave();
    assert.equal(part('recheck-model'), null);
    await show();
    assert.deepEqual([shown(), server.posts], [[typed, 'Not saved yet'], []]);
    // Its Save goes on without the page.
    server.refuse.set(save, [{ error: 'The file is locked.', saved: false }, 400]);
    for (const line of ['Not saved. The file is locked.', 'Saved · applies from the next task']) {
        const out = part('editor-save').fire('click');
        leave();
        await out;
        await show();
        assert.deepEqual(shown(), [typed, line]);
    }
    assert.equal(server.writes(save).length, 2);
    leave();
    assert.equal(levels.handleFor(path), undefined, 'nothing keeps a saved page');
    // Typed and typed back by hand nothing is unsaved: the page opens with what was saved elsewhere meanwhile.
    await show();
    for (const value of ['claude-opus-6', 'claude-opus-5.5']) {
        part('recheck-model').value = value;
        await part('recheck-model').fire('input', { target: part('recheck-model') });
    }
    leave();
    server.values.OUROBOROS_MODEL_SAFETY_RECHECK = 'openai::gpt-6';
    await show();
    assert.deepEqual([part('recheck-model').value, part('editor-result').textContent], ['gpt-6', '']);
});

test('Second check\'s More waits for a read: none after a failed one, shown in place by a later one, none under an organization\'s Supervisor', async (t) => {
    forgetSettingRows();
    forgetUnsavedRules();
    const env = setup(t);
    const server = fakeServer(env.routes, { OUROBOROS_SUBAGENTS: { enabled: true, items: [] } });
    const held = holdReads(env.routes);
    const container = new NodeStub();
    const handle = settingsPageFor('permissions').mount(container, { path: 'permissions', row: '', ctx: { readSettings, openSettings() {}, ask: async () => true } });
    t.after(() => handle.unmount());
    const door = () => container.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === 'permissions:second-check');
    const more = () => (door().nextElementSibling?.classList.contains('settings-row-more') ? door().nextElementSibling : null);
    const read = async (status, event = 'ouro:settings-updated') => {
        held.status = status;
        held.next();
        env.window.dispatchEvent(new CustomEvent(event, { detail: { path: 'permissions', source: 'settings-row', page: 'permissions' } }));
        await settle();
        held.gate.resolve();
        await settle();
    };
    // Shown with nothing read, and its read fails: the door, no state, and no guidance meant for one kind of install.
    await read(503, 'ouro:settings-page-shown');
    assert.deepEqual([door().querySelector('[data-setting-meta]').textContent, more()?.hidden], ['', true]);
    const skips = container.querySelector('[data-safety-skips]');
    const drawn = door();
    assert.equal(skips.textContent, 'No safety checks let through in the last 24 h.');
    // A later read finds an ordinary install: the More is shown on the drawn page, which keeps its door and counters.
    const words = 'Runs blind on the same masked call only when the Safety Supervisor flags an action '
        + '(zero cost on SAFE calls), and replaces the first verdict.';
    await read(200);
    assert.deepEqual([door() === drawn, container.querySelector('[data-safety-skips]') === skips, skips.textContent],
        [true, true, 'No safety checks let through in the last 24 h.']);
    assert.deepEqual([door().querySelector('[data-setting-meta]').textContent, more().hidden, more().querySelector('.settings-row-copy').textContent],
        ['Off', false, words]);
    // Each read says its own words there: a paragraph drawn from an earlier read is replaced in place.
    more().querySelector('.settings-row-copy').textContent = 'From an earlier read.';
    await read(200);
    assert.deepEqual([door() === drawn, more().querySelector('.settings-row-copy').textContent], [true, words]);
    // A read that finds an organization's Supervisor: the row is a fact, and nothing waits behind a More.
    const ordinary = server.document;
    server.document = () => {
        const document = ordinary();
        document._meta.policy_state.deployment = { access_max: 'pro', min_coverage: 'full', checker: { model: 'anthropic@safety::checker' } };
        return document;
    };
    await read(200);
    assert.deepEqual([door().querySelector('[data-setting-meta]').textContent, door().matches('[data-setting-door]'), more()],
        ['None. Your organization’s Supervisor decides alone.', false, null]);
});

const settingsPageSource = () => fs.readFileSync(new URL('../modules/settings_ui.js', import.meta.url), 'utf8')
    + fs.readFileSync(new URL('../modules/settings_safety.js', import.meta.url), 'utf8');

test('what a managed deployment locks is said in its row, an unmanaged one leaves the rows as described, and the review cap keeps a stored number', () => {
    const rows = () => rowsOf('permissions').map((row) => structuredClone(row));
    const row = (list, id) => list.find((each) => each.id === id);
    const managed = tunePermissionRows(rows(), { OUROBOROS_MODEL_SAFETY: '', _meta: { policy_state: {
        access: { configured: 'pro', current_process: 'pro' },
        deployment: { access_max: 'pro', min_coverage: 'full', checker: { model: 'anthropic@safety::checker' } } } } });
    assert.equal(row(managed, 'OUROBOROS_RUNTIME_MODE').meta, 'Your organization allows up to Pro');
    assert.deepEqual(row(managed, 'OUROBOROS_RUNTIME_MODE').control.options.map((option) => option.value), ['light', 'advanced', 'pro']);
    assert.equal(row(managed, 'OUROBOROS_SAFETY_MODE').meta, 'Set by your organization: + Commands');
    assert.equal(row(managed, 'permissions:supervisor').meta, 'checker · Set by your organization');
    assert.deepEqual([row(managed, 'permissions:supervisor').control.kind, row(managed, 'permissions:second-check').control.kind], ['custom', 'custom'],
        'an organization\'s Supervisor is said, never offered for change');
    // Cyber Pro in force and saved, unmanaged: the Supervisor stays a door and no review row is drawn.
    const cyber = tunePermissionRows(rows(), { _meta: { policy_state: { access: { configured: 'cyber_pro', current_process: 'cyber_pro' } } } });
    assert.equal(row(cyber, 'permissions:supervisor').control.kind, 'door');
    assert.equal(row(cyber, 'OUROBOROS_REVIEW_ENFORCEMENT'), undefined);
    // Unmanaged and not Cyber Pro: the rows as described.
    const plain = tunePermissionRows(rows(), { _meta: { policy_state: { access: { configured: 'pro', current_process: 'pro' } } } });
    assert.deepEqual(row(plain, 'OUROBOROS_TASK_REVIEW_MODE').control, rowById('OUROBOROS_TASK_REVIEW_MODE').control);
    assert.deepEqual(row(plain, 'OUROBOROS_RUNTIME_MODE').control, rowById('OUROBOROS_RUNTIME_MODE').control);
    // The review cap: a stored positive number its strip does not offer is one more option in its numeric place; a value
    // the strip offers, no value and text the settings endpoint never stores leave the strip as described.
    const CAP = 'OUROBOROS_REVIEW_MAX_CYCLES';
    const caps = (list) => row(list, CAP).control.options.map((option) => option.value);
    assert.deepEqual(row(plain, CAP).control, rowById(CAP).control);
    for (const stored of ['2', 'unlimited', '', '0', '04', ' 4 ', 'abc']) {
        assert.deepEqual(row(tunePermissionRows(rows(), { [CAP]: stored }), CAP).control, rowById(CAP).control, `stored "${stored}"`);
    }
    assert.deepEqual(caps(tunePermissionRows(rows(), { [CAP]: '4' })), ['1', '2', '3', '4', '5', 'unlimited']);
    assert.deepEqual(caps(tunePermissionRows(rows(), { [CAP]: 10 })), ['1', '2', '3', '5', '10', 'unlimited']);
    // While the page is open it stays offered after another choice; a newer such number takes its place.
    const shown = tunePermissionRows(rows(), { [CAP]: '4' });
    assert.deepEqual(caps(tunePermissionRows(shown, { [CAP]: '5' })), ['1', '2', '3', '4', '5', 'unlimited']);
    assert.deepEqual(caps(tunePermissionRows(shown, { [CAP]: '7' })), ['1', '2', '3', '5', '7', 'unlimited']);
    // The page's options are its own: writing to them never reaches the described row.
    for (const stored of ['2', '4']) {
        const mine = row(tunePermissionRows(rows(), { [CAP]: stored }), CAP).control.options;
        mine.forEach((option) => { option.label = 'changed'; });
        mine.length = 0;
    }
    assert.deepEqual(rowById(CAP).control.options.map((option) => [option.value, option.label]),
        [['1', '1'], ['2', '2'], ['3', '3'], ['5', '5'], ['unlimited', '∞']], 'the described row is not changed');
});

test('Permissions and checks: under an organization\'s Supervisor the spare-model line is hidden; the ordinary page shows it', async (t) => {
    const page = await open(t, 'permissions');
    const spares = () => page.container.querySelector('[data-safety-spares]');
    assert.equal(spares().hidden, false);
    assert.match(spares().textContent, /^No safety check went to a spare model in the last 24 h\. /);
    // Its checker lists a route of its own without a credential before any ask, and its own answer is then a walk's.
    const ordinary = page.server.document;
    page.server.document = () => {
        const document = ordinary();
        document._meta.policy_state.deployment = { access_max: 'pro', min_coverage: 'full', checker: { model: 'anthropic@safety::checker' } };
        return document;
    };
    await page.shown();
    assert.equal(page.meta('permissions:supervisor'), 'checker · Set by your organization');
    assert.equal(spares().hidden, true, 'no count of the checker\'s own answers as a spare\'s');
    page.server.document = ordinary;
    await page.shown();
    assert.equal(spares().hidden, false);
});

test('Your rules: its own Save, the server\'s refusal on the page with the text kept, and what a saved text applies to', async (t) => {
    const page = await open(t, 'rules');
    const field = page.container.querySelector('#settings-rules');
    const save = page.container.querySelector('[data-editor-save]');
    const result = page.container.querySelector('[data-editor-result]');
    const type = async (text) => { field.value = text; await field.fire('input', { target: field }); };
    assert.equal(field.value, 'Ask before paying.');
    assert.equal(page.row('OUROBOROS_SAFETY_OWNER_RULES').querySelector('.settings-card-lead').textContent,
        'Standing rules in your own words. Ouroboros reads them every time; the Safety Supervisor reads them when it checks an action.');
    assert.match(page.container.textContent, /Running work keeps the text it started with\./);
    await type('Ask before paying.\nNever email my clients.');
    assert.deepEqual(page.server.posts, [], 'typing sends nothing');
    page.server.refuse.set('/api/owner/safety-rules', [{ error: 'Rules are limited to 64,000 bytes.', saved: false }, 400]);
    await save.fire('click', { target: save });
    await settle();
    assert.equal(result.textContent, 'Not saved. Rules are limited to 64,000 bytes.');
    assert.equal(result.dataset.tone, 'danger');
    assert.equal(field.value, 'Ask before paying.\nNever email my clients.', 'the refused text stays in the field');
    assert.equal(page.server.values.OUROBOROS_SAFETY_OWNER_RULES, 'Ask before paying.');
    // A refused text survives leaving the page, and says it is not saved.
    page.handle.unmount();
    const again = new NodeStub();
    const handle = await settingsPageFor('rules').mount(again, { path: 'rules', row: '', ctx: { readSettings } });
    await settle();
    assert.equal(again.querySelector('#settings-rules').value, 'Ask before paying.\nNever email my clients.');
    assert.equal(again.querySelector('[data-editor-result]').textContent, 'Not saved yet');
    await again.querySelector('[data-editor-save]').fire('click', {});
    await settle();
    assert.equal(again.querySelector('[data-editor-result]').textContent, 'Saved · applies from the next task or turn');
    assert.deepEqual(page.server.writes('/api/owner/safety-rules').at(-1), { rules: 'Ask before paying.\nNever email my clients.' });
    handle.unmount();
    // The words of every outcome: an unknown one is never called saved.
    assert.deepEqual(rulesSaveWords({ state: 'unknown', message: 'timeout' }), { text: 'Not confirmed yet', tone: 'warn', details: '' });
    assert.equal(rulesSaveWords({ state: 'saved_then_failed', message: 'The audit step failed afterwards.' }).text, 'Saved. The audit step failed afterwards.');
});

test('Your rules: the window asks before it reloads over a text not saved yet, also from another page, and at no other time', async (t) => {
    const page = await open(t, 'rules');
    const asks = () => {
        let asked = false;
        page.window.dispatchEvent({ type: 'beforeunload', preventDefault: () => { asked = true; } });
        return asked;
    };
    const type = async (container, text) => {
        const field = container.querySelector('#settings-rules');
        field.value = text;
        await field.fire('input', { target: field });
    };
    assert.equal(asks(), false);
    await type(page.container, 'Ask before paying.\nNever email my clients.');
    assert.equal(asks(), true);
    page.handle.unmount();
    assert.equal(asks(), true, 'the text outlives its page');
    const again = new NodeStub(), handle = await settingsPageFor('rules').mount(again, { path: 'rules', row: '', ctx: { readSettings } });
    t.after(() => handle.unmount());
    await settle();
    await type(again, 'Ask before paying.');
    assert.equal(asks(), false, 'typed back to the saved text');
    await type(again, 'Ask twice.');
    await again.querySelector('[data-editor-save]').fire('click', {});
    await settle();
    assert.deepEqual([page.server.values.OUROBOROS_SAFETY_OWNER_RULES, asks()], ['Ask twice.', false]);
});

test('Your rules: a Save that answers late clears the text it sent, never what was typed since', async (t) => {
    let answer;
    const save = () => new Promise((resolve) => { answer = () => resolve({ state: 'saved', message: '' }); });
    const page = await open(t, 'rules'), saved = 'Ask before paying.';
    page.handle.unmount();
    const mounted = () => {
        const container = new NodeStub(), handle = mountRulesPage(container, { ctx: { readSettings }, save });
        t.after(() => { handle.unmount(); forgetUnsavedRules(); });
        const field = container.querySelector('#settings-rules');
        return { handle, field, type: async (text) => { field.value = text; await field.fire('input', { target: field }); },
            press: () => container.querySelector('[data-editor-save]').fire('click', {}) };
    };
    const asks = () => {
        let asked = false;
        page.window.dispatchEvent({ type: 'beforeunload', preventDefault: () => { asked = true; } });
        return asked;
    };
    // The page is left while its Save is out, opened anew and typed in.
    const first = mounted();
    await settle();
    await first.type('Save A.');
    const out = first.press();
    first.handle.unmount();
    const second = mounted();
    await settle();
    await second.type('New draft B.');
    answer();
    await out;
    assert.equal(asks(), true);
    second.handle.unmount();
    const third = mounted();
    await settle();
    assert.equal(third.field.value, 'New draft B.');
    // Typed back to the text saved before while the Save is out: that is no longer what is saved.
    const again = third.press();
    await third.type(saved);
    answer();
    await again;
    assert.equal(asks(), true);
    await third.type('New draft B.');
    assert.equal(asks(), false);
});

test('Notifications keeps the notifier\'s own switches, as switches that act at once, and its two status lines', async (t) => {
    const page = await open(t, 'notifications');
    const prefs = page.container.querySelectorAll('[data-notify-pref]');
    assert.deepEqual(prefs.map((input) => input.dataset.notifyPref), ['enabled', 'needs_answer', 'task_done', 'important', 'main_reply', 'sound', 'show_text']);
    for (const input of prefs) assert.deepEqual([input.getAttribute('role'), input.parentElement.className], ['switch', 'ui-switch']);
    assert.equal(page.container.querySelectorAll('.ui-checkbox').length, 0);
    for (const hook of ['[data-notify-volume]', '[data-notify-volume-value]', '[data-notify-preview]', '[data-notify-test]']) {
        assert.equal(page.container.querySelectorAll(hook).length, 1, hook);
    }
    // The first row's line is the notifier's sentence about this system; the test row's is its attention line.
    assert.ok(page.row('notify:enabled').querySelector('[data-setting-meta]').hasAttribute('data-notify-status'));
    assert.match(page.meta('notify:enabled'), /^Off\. Turn it on to get alerts on this device\.$|This device blocks storage/);
    assert.ok(page.row('notify:test').querySelector('[data-setting-meta]').hasAttribute('data-notify-attention-status'));
    // Off, the test row has no attention line and its row says so (settings.css: one line); turned on, the notifier writes
    // the line through the rows' one writer, and the row has words again (in WebKit a `:has()` kept the line hidden).
    const bare = () => ['notify:enabled', 'notify:test'].map((id) => page.row(id).hasAttribute('data-no-meta'));
    assert.deepEqual([page.meta('notify:test'), ...bare()], ['', false, true]);
    const notifier = getNotifier();
    t.after(() => notifier.setPref('enabled', false));
    await notifier.setPref('enabled', true);
    notifier.mountSettings(page.container);
    assert.ok(page.meta('notify:test'));
    assert.deepEqual(bare(), [false, false]);
    assert.deepEqual(page.container.querySelectorAll('.settings-card-title').map((title) => title.textContent), ['Notify me about', 'How']);
    await page.container.querySelector('[data-notify-doors]').fire('click', { target: page.row('notify:places') });
    assert.deepEqual(page.opened, ['page:circles'], 'what a place is sent is set in Circles');
    assert.deepEqual(page.server.posts, [], 'nothing of this page is a server setting');
});

test('Voice and calls says the saved choices and opens the form of whoever registered a live conversation', async (t) => {
    const hub = ({ engine = { key: '' }, reader = null, voice = '' }) => ({ selected: () => engine, readAloud: () => reader, voiceId: () => voice });
    const store = (items) => ({ providers: (kind) => items.filter((item) => item.provides === kind) });
    const title = (skill) => ({ some_call_skill: 'Calls (beta)' }[skill] || skill);
    assert.deepEqual(voiceFacts({ speech: hub({}), store: store([]), forms: [], title }),
        { dictation: 'Not chosen', dictationNote: '', readAloud: 'No voice on this device', readAloudNote: '', calls: [] });
    const voices = [{ id: 'milena', label: 'Milena' }];
    const talking = store([{ provides: 'conversation', skill: 'some_call_skill', skill_label: 'some_call_skill', label: 'Live Conversation' },
        { provides: 'conversation', skill: 'some_call_skill', label: 'A second entry of the same skill' }, { provides: 'stt', skill: 'whisper-voice' },
        { provides: 'conversation', skill: 'formless_skill', label: 'Talks, with no form of its own' }]);
    const facts = voiceFacts({
        speech: hub({ engine: { key: 'whisper-voice:stt', label: 'Whisper', available: true }, voice: 'milena',
            reader: { key: 'device:tts', label: 'This device', available: true, impl: { voices: () => voices } } }),
        store: talking, forms: [{ skill: 'some_call_skill' }, { skill: 'whisper-voice' }], title,
    });
    assert.deepEqual([facts.dictation, facts.readAloud], ['Whisper', 'Milena · This device']);
    // A person names a voice of their own: the word beside it is translated, the name is never asked for.
    const own = overlaid(() => `<p>${voiceFacts({ speech: hub({ voice: 'milena', reader: { key: 'device:tts', label: 'This device', available: true,
        impl: { voices: () => voices } } }), store: store([]), forms: [], title }).readAloud}</p>`, { ...RUSSIAN, entries: { 'This device': { text: 'Это устройство' } } });
    assert.deepEqual([own.page.textContent, own.asked], ['Milena · Это устройство', []]);
    assert.deepEqual(facts.calls, [{ skill: 'some_call_skill', name: 'Calls (beta)' }],
        'one door per skill that registered a live conversation and a form, named by the form\'s own title');
    assert.deepEqual(voiceFacts({ speech: hub({}), store: talking, forms: [], title }).calls, [], 'no form known, no door to open');
    // An engine that cannot run here says so, with the reason as the row's line.
    const broken = voiceFacts({ speech: hub({ engine: { key: 'x:stt', label: 'Whisper', available: false, reason: 'The chosen engine has not started.' },
        reader: { key: 'y:tts', label: 'Cloud voice', available: false, reason: 'Read aloud is unavailable here.' } }), store: store([]), forms: [], title });
    assert.deepEqual([broken.dictation, broken.dictationNote, broken.readAloud, broken.readAloudNote],
        ['Whisper · not ready here', 'The chosen engine has not started.', 'Cloud voice · not ready here', 'Read aloud is unavailable here.']);
    // The page has no control of its own, and core code names no skill: the door's target comes from the two stores.
    const page = await open(t, 'voice');
    assert.deepEqual(page.container.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow), ['voice:dictation', 'voice:read-aloud']);
    assert.equal(page.container.querySelectorAll('[data-setting-control], input, select').length, 0);
    assert.equal(page.meta('voice:dictation'), 'Chosen at the message field: +, then Add dictation.');
    // Each row says its value and leads to Main, where the choice is made; a row of another page stays a row.
    for (const id of ['voice:dictation', 'voice:read-aloud']) {
        assert.equal(page.row(id).dataset.kind, 'door', id);
        assert.ok(page.row(id).querySelector(`[data-fact="${id}"]`), `${id} says its value`);
        await page.press(page.row(id));
        assert.equal(page.opened.at(-1), 'main:context', id);
    }
    assert.ok(page.calls.includes('/api/extensions'), 'the skills are read when the page is shown');
    assert.doesNotMatch(settingsPageSource(), /live_conversation|skill\/[a-z]/, 'no skill id is written in the page');
});

test('Host computer: the host\'s two switches, who can reach it once its password is saved, and doors to its pages', async (t) => {
    const page = await open(t, 'computer');
    assert.deepEqual(page.container.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow), ['computer:autostart',
        'OUROBOROS_DESKTOP_KEEP_RUNNING', 'OUROBOROS_SERVER_HOST', 'OUROBOROS_NETWORK_PASSWORD', 'computer:address', 'computer:advanced', 'computer:about']);
    // The host switches are the host's: read from it, each saying its state in its own row.
    const startup = page.row('computer:autostart');
    assert.equal(page.container.querySelector('[data-autostart-settings]').hidden, false);
    assert.equal(startup.querySelector('[data-autostart-toggle]').checked, true);
    assert.ok(startup.querySelector('[data-setting-result]').hasAttribute('data-autostart-status'));
    assert.equal(page.row('OUROBOROS_DESKTOP_KEEP_RUNNING').hidden, false);
    assert.equal(page.row('OUROBOROS_DESKTOP_KEEP_RUNNING').querySelector('[data-background-toggle]').checked, false);
    // Only this computer reaches it: no address row, and the password row says none is set.
    assert.deepEqual(page.row('OUROBOROS_SERVER_HOST').querySelectorAll('[data-setting-value]').map((b) => [b.dataset.settingValue, b.textContent]),
        [['127.0.0.1', 'Only here'], ['0.0.0.0', 'My network']]);
    assert.equal(page.meta('OUROBOROS_SERVER_HOST'), 'Only this computer.');
    assert.equal(page.row('computer:address').hidden, true);
    assert.match(page.meta('OUROBOROS_NETWORK_PASSWORD'), /^Not set\./);
    // The password typed here is saved as its field is left; the opening asks first and says nothing more of it.
    const password = page.row('OUROBOROS_NETWORK_PASSWORD').querySelector('[data-setting-control]');
    await page.press(page.row('OUROBOROS_NETWORK_PASSWORD').querySelector('[data-secret-open]'));
    password.value = 'correct horse battery';
    await page.container.fire('input', { target: password });
    await page.container.events.get('change').reduce((done, fn) => done.then(() => fn({ target: password })), Promise.resolve());
    await settle();
    await page.press(page.option('OUROBOROS_SERVER_HOST', '0.0.0.0'));
    assert.equal(page.asked.at(-1).title, 'Open to the network');
    const hostWrites = page.server.writes('/api/settings').filter((body) => 'OUROBOROS_SERVER_HOST' in body);
    assert.deepEqual(hostWrites, [{ OUROBOROS_SERVER_HOST: '0.0.0.0' }]);
    assert.equal(page.server.values.OUROBOROS_NETWORK_PASSWORD, 'correct horse battery');
    assert.equal(page.meta('OUROBOROS_SERVER_HOST'), 'Running: Only here · after restart: My network');
    assert.equal(page.line('OUROBOROS_SERVER_HOST'), 'Saved · applies after restart');
    assert.equal(page.meta('OUROBOROS_NETWORK_PASSWORD'), 'Asked on every other device.');
    assert.equal(page.row('OUROBOROS_NETWORK_PASSWORD').querySelector('[data-secret-state]').textContent, 'Saved');
    // Closing it again asks nothing and carries no password.
    page.asked.length = 0;
    await page.press(page.option('OUROBOROS_SERVER_HOST', '127.0.0.1'));
    assert.deepEqual(page.asked, []);
    assert.deepEqual(page.server.writes('/api/settings').at(-1), { OUROBOROS_SERVER_HOST: '127.0.0.1' });
    for (const [id, to] of [['computer:advanced', 'computer/advanced'], ['computer:about', 'computer/about']]) {
        await page.press(page.row(id));
        assert.equal(page.opened.at(-1), to);
    }
});

// The opening of the network carries the text that stands unsaved in the password's open field, and nothing the page does
// not show. How that request ended is the password row's outcome too, said with no request of its own.
const HOST = 'OUROBOROS_SERVER_HOST', PASSWORD = 'OUROBOROS_NETWORK_PASSWORD';
const LOCKED = [{ saved: false, error: 'The file is locked.' }, 400];
async function passwordPage(t, stored = '', answer = true) {
    const page = await open(t, 'computer', { values: { [PASSWORD]: stored }, answer });
    const sent = [], { fetch } = globalThis;  // every write as it goes out, answered or not
    globalThis.fetch = (url, init) => { if (init?.method === 'POST') sent.push(JSON.parse(init.body)); return fetch(url, init); };
    const part = (hook) => page.row(PASSWORD).querySelector(hook);
    const type = async (text, events = ['input']) => {
        const field = part('[data-setting-control]');
        field.value = text;
        for (const each of events) await page.container.fire(each, { target: field });
        await settle();
    };
    const leave = (text) => type(text, ['input', 'change']);
    // The page left and opened again.
    const back = async () => {
        page.handle.unmount();
        page.handle = await settingsPageFor('computer').mount(page.container, { path: 'computer', row: '', ctx: page.ctx });
        t.after(() => page.handle.unmount());
        await page.shown();
    };
    return { page, sent, part, type, leave, back, toNetwork: () => page.press(page.option(HOST, '0.0.0.0')),
        hosts: () => page.server.writes('/api/settings').filter((body) => HOST in body),
        says: () => [page.line(PASSWORD), part('[data-setting-control]').value, part('[data-secret-field]').hidden] };
}
/** Hold one kind of request of the settings route: `answer(real)` answers it instead, `real()` being the server's own. */
function onRequest(page, method, answer) {
    const server = page.routes.get('/api/settings');
    page.routes.set('/api/settings', (url, init = {}) => ((init.method || 'GET') === method ? answer(() => server(url, init)) : server(url, init)));
    return () => page.routes.set('/api/settings', server);
}

for (const [how, stored, act] of [
    ['erased by hand after a refusal', '', async ({ page, leave }) => {
        page.server.refuse.set('/api/settings', LOCKED);
        await leave('left horse');
        await leave('');
    }],
    ['refused and put away with its field', '', async ({ page, part, leave }) => {
        page.server.refuse.set('/api/settings', LOCKED);
        await leave('left horse');
        await page.press(part('[data-secret-open]'));
        assert.equal(part('[data-secret-field]').hidden, true);
    }],
    ['saved and then removed here', 'old horse', async ({ page, part, leave }) => {
        await leave('left horse');
        await page.press(part('[data-secret-open]'));
        await page.press(part('[data-secret-remove]'));
    }],
    ['saved and then removed here, as only a later read says', 'old horse', async ({ page, part, leave }) => {
        await leave('left horse');
        await page.press(part('[data-secret-open]'));
        // The server takes the Remove, its answer is lost, and the read that asks after it fails.
        const answerAgain = onRequest(page, 'POST', async (real) => { await real(); throw new TypeError('Failed to fetch'); });
        const readAgain = onRequest(page, 'GET', () => response({ error: 'settings unavailable' }, 500));
        await page.press(part('[data-secret-remove]'));
        assert.equal(page.line(PASSWORD), 'Not confirmed yet');
        readAgain();
        answerAgain();
        await page.shown();
        assert.equal(page.line(PASSWORD), 'Saved');
    }],
    ['saved here and then removed on another device', '', async ({ page, leave }) => {
        await leave('left horse');
        page.server.values[PASSWORD] = '';
        await page.shown();
    }],
    ['saved here and then replaced on another device', '', async ({ page, leave }) => {
        await leave('left horse');
        page.server.values[PASSWORD] = 'their horse';
        await page.shown();
    }],
    ['typed as the server\'s own mask', '', async ({ page, leave }) => {
        page.server.refuse.set('/api/settings', LOCKED);
        await leave(' ***set*** ');
        page.server.refuse.delete('/api/settings');  // a page that refuses the mask itself has sent nothing
    }],
    ['left in a row that is hidden', '', async ({ page, leave }) => {
        page.server.refuse.set('/api/settings', LOCKED);
        await leave('left horse');
        page.row(PASSWORD).hidden = true;
    }],
]) {
    test(`a network password ${how} does not travel with the opening of the network`, async (t) => {
        const at = await passwordPage(t, stored);
        await at.page.press(at.part('[data-secret-open]'));
        await act(at);
        const standing = at.page.server.values[PASSWORD];
        assert.equal(at.part('[data-secret-state]').textContent, standing ? 'Saved' : '');
        await at.toNetwork();
        assert.deepEqual(at.hosts(), [{ [HOST]: '0.0.0.0' }]);
        assert.equal(at.page.server.values[PASSWORD], standing);
    });
}

test('a network password not saved yet travels with the opening, again after a refused one, and is then a saved one', async (t) => {
    const at = await passwordPage(t), { server } = at.page;
    await at.page.press(at.part('[data-secret-open]'));
    server.refuse.set('/api/settings', LOCKED);
    await at.leave('new horse');
    server.refuse.set('/api/settings', LOCKED);
    await at.toNetwork();
    assert.deepEqual([at.page.line(HOST), ...at.says()], ['Not saved. The file is locked.', 'Not saved. The file is locked.', 'new horse', false]);
    assert.equal(server.values[HOST], '127.0.0.1');
    await at.toNetwork();
    const both = { [HOST]: '0.0.0.0', [PASSWORD]: 'new horse' };
    assert.deepEqual(server.writes('/api/settings'), [{ [PASSWORD]: 'new horse' }, both, both], 'the outcome costs no write more');
    assert.deepEqual([server.values[HOST], server.values[PASSWORD], ...at.says()], ['0.0.0.0', 'new horse', 'Saved', '', true]);
    assert.equal(at.part('[data-setting-undo]'), null);
    // Closed and removed on another device while the page is away: nothing of it is left to show or to send.
    Object.assign(server.values, { [HOST]: '127.0.0.1', [PASSWORD]: '' });
    await at.back();
    await at.page.press(at.part('[data-secret-open]'));
    assert.deepEqual(at.says(), ['', '', false]);
    await at.toNetwork();
    assert.deepEqual(at.hosts().slice(2), [{ [HOST]: '0.0.0.0' }]);
});

// One request at a time carries the password: the opening goes out once the password's own save is answered.
const ANSWERS = { accepted: (real) => real(), refused: () => response(...LOCKED),
    lost: async (real) => { await real(); throw new TypeError('Failed to fetch'); } };
for (const [own, opening, says] of [
    ['accepted', 'accepted', 'Saved'],
    ['accepted', 'lost', 'Saved'],
    ['refused', 'accepted', 'Saved'],
    ['refused', 'lost', 'Not confirmed yet'],
    ['refused', 'refused', 'Not saved. The file is locked.'],
    ['lost', 'accepted', 'Saved'],
    ['lost', 'refused', 'Not confirmed yet'],
]) {
    test(`the opening (${opening}) waits for the network password's own save (${own}), which then says "${says}"`, async (t) => {
        const at = await passwordPage(t), answer = deferred(), typed = { [PASSWORD]: 'new horse' };
        await at.page.press(at.part('[data-secret-open]'));
        const free = onRequest(at.page, 'POST', async (real) => { await answer.promise; return ANSWERS[own](real); });
        await at.leave('new horse');
        free();
        onRequest(at.page, 'POST', ANSWERS[opening]);
        await at.toNetwork();
        assert.deepEqual(at.sent, [typed], 'the opening waits');
        answer.resolve();
        await settle();
        assert.deepEqual(at.sent, [typed, { [HOST]: '0.0.0.0', ...(own === 'accepted' ? {} : typed) }]);
        assert.deepEqual(at.says(), says === 'Saved' ? [says, '', true] : [says, 'new horse', false]);
    });
}

for (const [opening, says] of [['accepted', ['Saved', '', true]], ['refused', ['Not saved. The file is locked.', 'new horse', false]]]) {
    test(`a network password typed and not left travels with the opening, ${opening}`, async (t) => {
        const at = await passwordPage(t);
        await at.page.press(at.part('[data-secret-open]'));
        await at.type('new horse');
        onRequest(at.page, 'POST', ANSWERS[opening]);
        await at.toNetwork();
        assert.deepEqual(at.sent, [{ [HOST]: '0.0.0.0', [PASSWORD]: 'new horse' }]);
        assert.deepEqual(at.says(), says);
    });
}

test('an accepted opening settles a network password whose own save was lost, while nothing can be read', async (t) => {
    const at = await passwordPage(t);
    await at.page.press(at.part('[data-secret-open]'));
    onRequest(at.page, 'GET', () => response({ error: 'settings unavailable' }, 500));
    const free = onRequest(at.page, 'POST', ANSWERS.lost);
    await at.leave('new horse');
    assert.equal(at.page.line(PASSWORD), 'Not confirmed yet');
    free();
    await at.toNetwork();
    assert.deepEqual(at.says(), ['Saved', '', true]);
});

test('a refused opening does not call the typed network password saved after a Remove was', async (t) => {
    const at = await passwordPage(t, 'old horse'), { server } = at.page;
    await at.page.press(at.part('[data-secret-open]'));
    server.refuse.set('/api/settings', LOCKED);
    await at.leave('left horse');
    await at.page.press(at.part('[data-secret-remove]'));
    assert.deepEqual(at.says(), ['Saved', 'left horse', false]);
    server.refuse.set('/api/settings', LOCKED);
    await at.toNetwork();
    assert.deepEqual(at.says(), ['Not saved. The file is locked.', 'left horse', false]);
});

test('a declined opening sends nothing and leaves the typed network password', async (t) => {
    const at = await passwordPage(t, '', false);
    await at.page.press(at.part('[data-secret-open]'));
    await at.type('new horse');
    await at.toNetwork();
    assert.equal(at.page.asked.length, 1);
    assert.deepEqual([at.sent, ...at.says()], [[], '', 'new horse', false]);
});

// What stood there as My network was pressed goes with the yes, never what came after the press.
for (const [what, before, after] of [['typed', '', 'late horse'], ['edited', 'new horse', 'late horse'], ['erased', 'new horse', '']]) {
    const stand = async (at) => {
        await at.page.press(at.part('[data-secret-open]'));
        if (!before) return;
        at.page.server.refuse.set('/api/settings', LOCKED);
        await at.leave(before);
    };
    const alone = (at) => {
        assert.deepEqual(at.sent.at(-1), { [HOST]: '0.0.0.0' });
        assert.deepEqual(at.says(), ['', after, false]);
    };
    test(`a network password ${what} while the opening is asked about does not travel with it`, async (t) => {
        const yes = deferred(), at = await passwordPage(t, '', yes.promise);
        await stand(at);
        await at.toNetwork();
        await at.type(after);
        yes.resolve(true);
        await settle();
        alone(at);
    });
    test(`a network password ${what} while a lost opening is read again does not travel with the next one`, async (t) => {
        const at = await passwordPage(t);
        await stand(at);
        const free = onRequest(at.page, 'POST', () => { throw new TypeError('Failed to fetch'); });
        await at.toNetwork();
        free();
        const read = deferred();
        onRequest(at.page, 'GET', async (real) => { await read.promise; return real(); });
        await at.toNetwork();
        await at.type(after);
        read.resolve();
        await settle();
        alone(at);
    });
}

test('a network password saved while a lost opening is read again is not written over by the next one being typed', async (t) => {
    const at = await passwordPage(t);
    await at.page.press(at.part('[data-secret-open]'));
    await at.type('new horse');
    const free = onRequest(at.page, 'POST', () => { throw new TypeError('Failed to fetch'); });
    await at.toNetwork();
    free();
    // Pressed again, the opening waits for its own read; the reads after that one are answered.
    const read = deferred(), answerReads = onRequest(at.page, 'GET', async (real) => { await read.promise; return real(); });
    await at.toNetwork();
    answerReads();
    await at.leave('late horse');
    assert.deepEqual(at.says(), ['Saved', '', true]);
    await at.page.press(at.part('[data-secret-open]'));
    await at.type('new horse');  // the next one so far: it reads as the text of that press did
    read.resolve();
    await settle();
    assert.deepEqual(at.sent, [{ [HOST]: '0.0.0.0', [PASSWORD]: 'new horse' }, { [PASSWORD]: 'late horse' }, { [HOST]: '0.0.0.0' }]);
    assert.deepEqual([at.page.server.values[PASSWORD], ...at.says()], ['late horse', '', 'new horse', false]);
});

test('an older network password that comes back with its page does not travel with the opening', async (t) => {
    const yes = deferred(), at = await passwordPage(t, '', yes.promise);
    await at.page.press(at.part('[data-secret-open]'));
    at.page.server.refuse.set('/api/settings', LOCKED);
    await at.leave('left horse');
    await at.type('new horse');
    await at.toNetwork();
    await at.back();
    await at.page.press(at.part('[data-secret-open]'));
    assert.deepEqual(at.says(), ['', 'left horse', false]);
    yes.resolve(true);
    await settle();
    assert.deepEqual(at.sent, [{ [PASSWORD]: 'left horse' }, { [HOST]: '0.0.0.0' }]);
});

/** The opening on its way with a password whose own save was refused; answers what lets it land. */
async function openingOut(at) {
    await at.page.press(at.part('[data-secret-open]'));
    at.page.server.refuse.set('/api/settings', LOCKED);
    await at.leave('new horse');
    const answer = deferred(), free = onRequest(at.page, 'POST', async (real) => { await answer.promise; return real(); });
    await at.toNetwork();
    free();
    return async () => { answer.resolve(); await settle(); };
}

for (const again of [false, true]) {
    for (const [newer, ends] of [['accepted', ['newer horse', 'Saved', '', true]],
        ['refused', ['new horse', 'Not saved. The file is locked.', 'newer horse', false]]]) {
        test(`a newer network password goes out after the opening's answer, ${newer}${again ? ', on its page opened again too' : ''}`, async (t) => {
            const at = await passwordPage(t), land = await openingOut(at), opening = { [HOST]: '0.0.0.0', [PASSWORD]: 'new horse' };
            if (again) {
                await at.back();
                await at.page.press(at.part('[data-secret-open]'));
            }
            onRequest(at.page, 'POST', ANSWERS[newer]);
            await at.leave('newer horse');
            assert.deepEqual(at.sent.slice(1), [opening]);
            await land();
            assert.deepEqual(at.sent.slice(1), [opening, { [PASSWORD]: 'newer horse' }]);
            assert.deepEqual([at.page.server.values[PASSWORD], ...at.says()], ends);
        });
    }
}

for (const [when, act] of [
    ['while its page is away', async (at, land) => { at.page.handle.unmount(); await land(); await at.back(); }],
    ['on its page opened again', async (at, land) => { await at.back(); await land(); }],
    ['on an address opened elsewhere since', async (at, land) => { at.page.server.values[HOST] = '0.0.0.0'; await land(); }],
]) {
    test(`an opening that lands ${when} leaves no typed password there`, async (t) => {
        const at = await passwordPage(t);
        await act(at, await openingOut(at));
        assert.deepEqual([at.page.server.values[PASSWORD], ...at.says()], ['new horse', 'Saved', '', true]);
    });
}

for (const [from, to] of [['127.0.0.1', '0.0.0.0'], ['0.0.0.0', '127.0.0.1']]) {
    test(`Undo of ${to} sends the address alone, past a refused network password`, async (t) => {
        const at = await passwordPage(t, 'old horse'), { page } = at;
        Object.assign(page.server.values, { [HOST]: from });
        await page.shown();
        // The server's token for each write of the address.
        onRequest(page, 'POST', async (real) => {
            const answer = await real(), receipt = await answer.json();
            if (receipt.changes?.[HOST]) receipt.changes[HOST].token = `token of ${receipt.changes[HOST].new}`;
            return answer.ok ? response(receipt) : answer;
        });
        await page.press(page.option(HOST, to));
        await page.press(at.part('[data-secret-open]'));
        page.server.refuse.set('/api/settings', LOCKED);
        await at.leave('left horse');
        await page.press(page.row(HOST).querySelector('[data-setting-undo]'));
        assert.deepEqual(at.hosts(), [{ [HOST]: to }, { [HOST]: from, if_unchanged: { [HOST]: `token of ${to}` } }]);
        assert.deepEqual([page.server.values[PASSWORD], ...at.says()], ['old horse', 'Not saved. The file is locked.', 'left horse', false]);
    });
}

test('a refused network password outlives the Remove of the saved one, and is saved on leaving its field after an edit', async (t) => {
    const page = await open(t, 'computer', { values: { OUROBOROS_NETWORK_PASSWORD: 'old horse' } });
    const part = (hook) => page.row('OUROBOROS_NETWORK_PASSWORD').querySelector(hook), field = part('[data-setting-control]');
    const leave = async (text) => {
        field.value = text;
        for (const type of ['input', 'change']) await page.container.fire(type, { target: field });
        await settle();
    };
    await page.press(part('[data-secret-open]'));
    page.server.refuse.set('/api/settings', [{ saved: false, error: 'The file is locked.' }, 400]);
    await leave('left horse');
    await page.press(part('[data-secret-remove]'));
    assert.deepEqual([page.server.values.OUROBOROS_NETWORK_PASSWORD, field.value, part('[data-secret-field]').hidden, part('[data-secret-asks]').hidden],
        ['', 'left horse', false, true], 'this page asks nothing');
    await leave('left horses');
    assert.deepEqual([page.server.values.OUROBOROS_NETWORK_PASSWORD, part('[data-secret-field]').hidden], ['left horses', true]);
});

test('a stored network password is a stored key\'s row: Replace, Show the stored value, Remove asked first; a refusal is said', async (t) => {
    const page = await open(t, 'computer', { values: { OUROBOROS_NETWORK_PASSWORD: 'old horse' } });
    const part = (hook, at = page) => at.row('OUROBOROS_NETWORK_PASSWORD').querySelector(hook);
    assert.deepEqual([part('[data-secret-state]').textContent, part('[data-secret-open]').textContent], ['Saved', 'Replace']);
    assert.equal(part('[data-secret-field]').hidden, true);
    assert.equal(part('[data-setting-control]').value, '', 'the stored value is never put into the field');
    // Replace opens the field: Show and Remove stand beside it. Show reads the stored value on the press.
    await page.press(part('[data-secret-open]'));
    assert.equal(part('[data-secret-field]').hidden, false);
    assert.deepEqual([part('[data-secret-show]').hidden, part('[data-secret-remove]').hidden], [false, false]);
    await part('[data-secret-show]').fire('click', {});
    await settle();
    assert.deepEqual(page.server.revealed, [{ key: 'OUROBOROS_NETWORK_PASSWORD' }]);
    assert.equal(part('.settings-secret-value').textContent, 'old horse');
    // A typed new one replaces it, says Saved alone, offers no Undo, and puts the field away.
    const field = part('[data-setting-control]');
    field.value = 'new horse';
    await page.container.fire('input', { target: field });
    await page.container.fire('change', { target: field });
    await settle();
    assert.deepEqual(page.server.writes('/api/settings'), [{ OUROBOROS_NETWORK_PASSWORD: 'new horse' }]);
    assert.equal(page.server.values.OUROBOROS_NETWORK_PASSWORD, 'new horse');
    assert.equal(page.line('OUROBOROS_NETWORK_PASSWORD'), 'Saved');
    assert.equal(part('[data-setting-undo]'), null);
    assert.equal(part('[data-secret-field]').hidden, true);

    // Remove asks first; declined, nothing is sent.
    const declined = await open(t, 'computer', { values: { OUROBOROS_NETWORK_PASSWORD: 'new horse' }, answer: false });
    await declined.press(part('[data-secret-open]', declined));
    await declined.press(part('[data-secret-remove]', declined));
    assert.deepEqual(declined.asked.map((dialog) => dialog.title), ['Remove Password?']);
    assert.deepEqual(declined.server.posts, []);
    // Still open to the network, the server refuses to clear it: its sentence is the row's line, and the password stays.
    const shut = await open(t, 'computer', { values: { OUROBOROS_NETWORK_PASSWORD: 'new horse' } });
    const refusal = 'Cannot clear Network Password while the running server is still bound to a non-localhost interface.';
    await shut.press(part('[data-secret-open]', shut));
    shut.server.refuse.set('/api/settings', [{ saved: false, error: refusal }, 400]);
    await shut.press(part('[data-secret-remove]', shut));
    assert.deepEqual(shut.server.writes('/api/settings'), [{ OUROBOROS_NETWORK_PASSWORD: '' }], 'Remove writes the empty value');
    assert.equal(shut.line('OUROBOROS_NETWORK_PASSWORD'), `Not saved. ${refusal}`);
    assert.equal(shut.server.values.OUROBOROS_NETWORK_PASSWORD, 'new horse');
    // Accepted, it is cleared, and the row offers Add.
    await shut.press(part('[data-secret-remove]', shut));
    assert.equal(shut.server.values.OUROBOROS_NETWORK_PASSWORD, '');
    assert.equal(shut.line('OUROBOROS_NETWORK_PASSWORD'), 'Saved');
    assert.deepEqual([part('[data-secret-open]', shut).textContent, part('[data-secret-remove]', shut).hidden], ['Add', true]);
    assert.match(shut.meta('OUROBOROS_NETWORK_PASSWORD'), /^Not set\./);
});

test('a stored network password starts neutral until its first settings read', async (t) => {
    forgetSettingRows();
    forgetUnsavedRules();
    const env = setup(t);
    const server = fakeServer(env.routes, { OUROBOROS_NETWORK_PASSWORD: 'old horse' });
    const originalSettings = env.routes.get('/api/settings');
    const held = deferred();
    env.routes.set('/api/settings', async (url, init = {}) => init.method ? originalSettings(url, init) : held.promise);
    const container = new NodeStub();
    const ctx = { readSettings, openSettings() {}, ask: async () => true };
    const handle = await settingsPageFor('computer').mount(container, { path: 'computer', row: '', ctx });
    t.after(() => {
        const previousWindow = globalThis.window;
        globalThis.window = env.window;
        handle?.unmount?.();
        globalThis.window = previousWindow;
    });
    env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'computer' } }));
    await settle();
    const row = () => container.querySelector('[data-setting-row="OUROBOROS_NETWORK_PASSWORD"]');
    const part = (hook) => row().querySelector(hook);
    const hostRow = () => container.querySelector('[data-setting-row="OUROBOROS_DESKTOP_KEEP_RUNNING"]');
    assert.deepEqual([part('[data-secret-state]').textContent, part('[data-secret-open]').hidden,
        part('[data-secret-open]').disabled, part('[data-secret-show]').disabled, part('[data-secret-remove]').hidden],
    ['', true, true, true, true]);
    assert.equal(part('[data-setting-meta]').textContent, 'Reading…');
    assert.equal(row().textContent.match(/Reading…/g)?.length, 1, 'only the row line says it is reading');
    assert.equal(hostRow().querySelector('[data-background-toggle]').disabled, false, 'the host-owned switch stays usable');
    assert.equal(hostRow().querySelector('[data-setting-meta]').textContent, rowById('OUROBOROS_DESKTOP_KEEP_RUNNING').meta);
    assert.doesNotMatch(hostRow().textContent, /Reading|Could not be read/);
    held.resolve(response({ error: 'settings unavailable' }, 500));
    await settle();
    assert.deepEqual([part('[data-secret-state]').textContent, part('[data-secret-open]').hidden,
        part('[data-secret-open]').disabled, part('[data-secret-remove]').hidden],
    ['', true, true, true]);
    assert.equal(row().textContent.match(/Could not be read/g)?.length, 1);
    assert.equal(hostRow().querySelector('[data-background-toggle]').disabled, false, 'a failed settings read does not lock the host switch');
    env.routes.set('/api/settings', originalSettings);
    env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'computer' } }));
    await settle();
    assert.deepEqual([part('[data-secret-state]').textContent, part('[data-secret-open]').textContent,
        part('[data-secret-open]').disabled, part('[data-secret-show]').disabled, part('[data-secret-remove]').hidden],
    ['Saved', 'Replace', false, false, false]);
    assert.equal(part('[data-secret-open]').hidden, false);
    assert.equal(server.values.OUROBOROS_NETWORK_PASSWORD, 'old horse');
    // Both replacing and removing own this row's busy state. Its saved-key painter must not unlock the actions.
    await container.fire('click', { target: part('[data-secret-open]') });
    const actions = () => ['[data-secret-show]', '[data-secret-remove]'].map((hook) => [part(hook).disabled, part(hook).getAttribute('aria-busy')]);
    assert.deepEqual(actions(), [[false, null], [false, null]]);
    for (const action of ['replace', 'remove']) {
        const write = deferred();
        env.routes.set('/api/settings', (url, init = {}) => init.method === 'POST' ? write.promise : originalSettings(url, init));
        const input = part('[data-setting-control]');
        input.value = action === 'replace' ? 'new horse' : '';
        const pending = container.fire(action === 'replace' ? 'change' : 'click',
            { target: action === 'replace' ? input : part('[data-secret-remove]') });
        await settle();
        assert.deepEqual(actions(), [[true, 'true'], [true, 'true']], `${action}: both actions wait for the write`);
        await readSettings();
        assert.deepEqual(actions(), [[true, 'true'], [true, 'true']], `${action}: a read cannot unlock them either`);
        write.resolve(response({ saved: false, error: 'refused' }, 500));
        await pending;
        await settle();
        assert.deepEqual(actions(), [[false, null], [false, null]], `${action}: both actions return after the refusal`);
    }
});

test('Advanced holds what an installation rarely changes, and About the reset in its fold, asked first', async (t) => {
    const advanced = await open(t, 'computer/advanced');
    assert.match(advanced.container.textContent, /^Most installations never change these\./);
    assert.deepEqual(advanced.container.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow),
        ['OUROBOROS_MAX_WORKERS', 'OUROBOROS_TOOL_TIMEOUT_SEC', 'OUROBOROS_UI_DIR', 'OUROBOROS_EXTRA_CA_BUNDLE']);
    for (const [key, page] of [['OUROBOROS_TOOL_TIMEOUT_SEC', 'computer/advanced'], ['MCP_TOOL_TIMEOUT_SEC', 'tools']]) {
        assert.deepEqual(ROWS.filter((row) => row.keys.includes(key)).map((row) => row.page), [page], `${key} has one home`);
    }
    await advanced.shown();
    assert.equal(advanced.meta('OUROBOROS_UI_DIR'), 'Empty serves the built-in interface.');
    const served = advanced.row('OUROBOROS_UI_DIR').querySelector('[data-served-ui]');
    assert.deepEqual([served.textContent, served.dataset.tone], ['Serving now: the built-in interface.', 'muted'],
        'what the core serves now stands in the row, after its line');
    // A folder the core refused is a warning with the core's own sentence.
    advanced.routes.set('/api/state', response({ served_ui: { source: 'builtin', error: "OUROBOROS_UI_DIR '/srv/ui' was not applied: no index.html" } }));
    await advanced.shown();
    assert.deepEqual([served.textContent, served.dataset.tone],
        ["Serving now: the built-in interface. OUROBOROS_UI_DIR '/srv/ui' was not applied: no index.html", 'warn']);
    // An empty value is said in the row's own word, in the line that says what it replaced and in the two-value meta.
    const type = async (id, text) => {
        const field = advanced.row(id).querySelector('[data-setting-control]');
        field.value = text;
        await advanced.container.fire('input', { target: field });
        await advanced.container.fire('change', { target: field });
        await settle();
    };
    const bundle = 'OUROBOROS_EXTRA_CA_BUNDLE';
    const path = '/etc/ssl/extra.pem';
    const caMore = advanced.row(bundle).querySelector('.settings-row-more');
    assert.equal(caMore?.tagName, 'details');
    assert.ok(caMore.querySelector('.settings-row-copy')?.textContent.trim(), 'More contains the CA help');
    await type(bundle, path);
    assert.deepEqual(advanced.server.writes('/api/settings').at(-1), { [bundle]: path });
    // The real row must forward the server effect through the save path, not fall back to the older next_task default.
    const saveLine = (effect) => outcomeLine(rowById(bundle), { state: 'saved', old: '', effect }).text;
    const caLine = advanced.line(bundle);
    assert.equal(caLine, saveLine('next_task_engine'));
    assert.notEqual(caLine, saveLine('next_task'), 'the engine start effect must remain visible');
    await type('OUROBOROS_UI_DIR', '/srv/ui');
    assert.equal(advanced.line('OUROBOROS_UI_DIR'), 'Saved · applies after restart');
    assert.equal(advanced.meta('OUROBOROS_UI_DIR'), 'Running: the built-in interface · after restart: /srv/ui');
    // The cap on acting tasks is optional and acts at once: the server's blank is the row's No limit, both ways.
    const cap = advanced.row('OUROBOROS_MAX_WORKERS');
    const noLimit = cap.querySelector('[data-setting-no-limit]');
    assert.deepEqual([cap.querySelector('[data-setting-control]').value, noLimit.getAttribute('aria-pressed')], ['', 'true']);
    const sent = advanced.server.writes('/api/settings').length;
    await type('OUROBOROS_MAX_WORKERS', '0');  // its declared lower bound refuses here: a zero is no number
    assert.equal(advanced.server.writes('/api/settings').length, sent);
    assert.match(advanced.line('OUROBOROS_MAX_WORKERS'), /Enter a number, 1 or more\./);
    await type('OUROBOROS_MAX_WORKERS', '4');
    assert.deepEqual(advanced.server.writes('/api/settings').at(-1), { OUROBOROS_MAX_WORKERS: 4 });
    assert.equal(advanced.line('OUROBOROS_MAX_WORKERS'), 'Saved · was no limit');
    assert.equal(noLimit.getAttribute('aria-pressed'), 'false');
    await advanced.press(noLimit);
    assert.deepEqual(advanced.server.writes('/api/settings').at(-1), { OUROBOROS_MAX_WORKERS: '' }, 'No limit is sent as the server\'s blank');
    assert.equal(advanced.line('OUROBOROS_MAX_WORKERS'), 'Saved · was 4');
    assert.deepEqual([cap.querySelector('[data-setting-control]').value, noLimit.getAttribute('aria-pressed')], ['', 'true']);
    const about = await open(t, 'computer/about');
    assert.ok(about.container.querySelector('#about-version'));
    const fold = about.container.querySelector('details[data-settings-fold]');
    assert.equal(fold.querySelector('summary').textContent, 'More: reset all data');
    assert.ok(fold.querySelector('[data-reset-all]'));
    assert.deepEqual(about.server.posts, []);
    assert.equal(about.meta('computer:reset'),
        'Clears saved conversations, memory and settings. Earlier Project notes are set aside. Code and working folders stay.');
});

test('a Reset result is one short line with the path of the earlier Project notes to copy; what was removed, kept or went wrong waits behind Details', async (t) => {
    // A dot folder is hidden in a file manager, so the line carries the whole path under this data folder.
    const path = '/Users/example/Ouroboros/data/projects/.before-reset-20260101-0123abcd';
    const folder = { projects_set_aside: 'projects/.before-reset-20260101-0123abcd', projects_set_aside_path: path };
    const result = async (answer) => {
        const about = await open(t, 'computer/about', { routes: { '/api/reset': answer } });
        await settle();
        return about.row('computer:reset').querySelector('[data-setting-result]');
    };
    const behind = (node) => node.querySelector('details')?.querySelector('.ui-result-details').textContent ?? null;
    const done = await result({ status: 'complete', deleted: ['memory', 'settings.json'], retained_logs: ['server.log'], ...folder });
    const shown = done.querySelector('[data-reset-notes-path]');
    assert.deepEqual([shown.textContent, shown.className], [path, 'ui-result-details']);
    assert.equal(done.children[0], shown, 'the path follows its sentence, before Details');
    assert.ok(done.textContent.startsWith('Reset complete. Earlier Project notes are in this folder:' + path + 'Details'));
    assert.equal(behind(done), 'Removed: memory, settings.json\nKept for diagnostics: server.log');
    const none = await result({ status: 'complete', deleted: ['memory'], retained_logs: [], projects_set_aside: null,
        projects_set_aside_path: null });
    assert.deepEqual([none.textContent, none.querySelector('[data-reset-notes-path]'), behind(none)],
        ['Reset complete.DetailsRemoved: memory', null, 'Removed: memory']);
    // An interrupted Reset names what it already removed and where moved notes wait, all behind Details.
    const cut = await result({ status: 'interrupted', error: '[Errno 18] Cross-device link', deleted: ['memory'], ...folder });
    assert.equal(cut.dataset.tone, 'warn');
    assert.ok(cut.textContent.startsWith('Reset was interrupted. To finish, confirm Reset all data again.Details'));
    assert.equal(behind(cut), '[Errno 18] Cross-device link\nAlready removed: memory\n'
        + 'Project notes moved before the interruption are in ' + path);
    assert.equal(cut.querySelector('[data-reset-notes-path]'), null);
    const asked = await result({ status: 'requested' });
    assert.deepEqual([asked.textContent, behind(asked)], ['Reset requested. Waiting for restart.', null]);
});

test('the home opens every one of these pages by the path its row names', () => {
    for (const path of ['rules', 'permissions', 'appearance', 'notifications', 'voice', 'computer']) {
        assert.ok(HOME_ROWS.some((row) => row.to === path), path);
        assert.equal(settingsPageFor(path).prefix, path);
    }
    assert.equal(settingsPageFor('computer/advanced').prefix, 'computer/advanced', 'the longest prefix serves a page under Host computer');
});

test('Appearance: how size works on this surface is said once, in the Size row after its one line', async (t) => {
    // #4375 item 2 (owner 27.11.2026): where the browser keeps the size, its keys are named where the size is looked for;
    // where the app or the screen sets it, the slider stays beside the same note.
    const page = await open(t, 'appearance');
    const size = page.row('appearance:size');
    const notes = page.container.querySelectorAll('[data-interface-size-note]');
    assert.equal(notes.length, 1, 'one note on the page');
    assert.equal(size.querySelector('.ui-row-meta').querySelector('[data-interface-size-note]'), notes[0]);
    assert.equal(page.container.querySelectorAll('.settings-card-note').some((node) => node.matches('[data-interface-size-note]')), false);
    // This test's window is a browser on a computer: no slider, so the row keeps no end column.
    assert.equal(size.querySelector('[data-interface-size-row]').hidden, true);
    assert.equal(size.hasAttribute('data-no-actions'), true);
    assert.match(notes[0].textContent, /^This browser sets the size of the page/);
    assert.equal(page.row('appearance:theme').hasAttribute('data-no-actions'), false, 'the strip beside Theme keeps its place');
    // Where the slider stands, it is described by the row's caption and this note, as Language's select by its own.
    const described = (size.querySelector('[data-interface-size-input]').getAttribute('aria-describedby') || '').split(/\s+/);
    assert.deepEqual(described.map((id) => page.container.querySelector(`[id="${id}"]`)),
        [size.querySelector('[data-setting-meta]'), notes[0]]);
});

test('a switch a page draws by hand is stamped as a switch, so a narrow row keeps it at its end', async (t) => {
    // settings.css keeps a door, a switch, a stored key and a short number at a narrow row's end; a custom row's
    // control goes under its words. A page that draws its own switch says so in the row's description (`as`).
    const notifications = await open(t, 'notifications');
    for (const id of ['notify:enabled', 'notify:needs_answer', 'notify:task_done', 'notify:important', 'notify:main_reply', 'notify:sound', 'notify:show_text']) {
        assert.equal(notifications.row(id).dataset.kind, 'switch', id);
    }
    assert.equal(notifications.row('notify:test').dataset.kind, 'custom', 'a button of a page stays a custom row');
    const computer = await open(t, 'computer');
    for (const id of ['computer:autostart', 'OUROBOROS_DESKTOP_KEEP_RUNNING']) assert.equal(computer.row(id).dataset.kind, 'switch', id);
    const css = fs.readFileSync(new URL('../settings.css', import.meta.url), 'utf8');
    assert.match(css, /@container \(max-width: 28rem\) \{\s*\.settings-row:is\(\[data-kind="door"\], \[data-kind="switch"\]/);
});

test('Permissions and checks: the checks a spare model answered are counted by model, beside the misses and the checks with a verdict', () => {
    const walk = (model) => ({ type: 'safety_route_fallback', answered: model ? { model, role: 'fallback:0' } : null });
    assert.equal(spareWords([], 7, 'in the last 24 h'),
        'No safety check went to a spare model in the last 24 h. 7 checks with a recorded verdict in the same span.');
    assert.equal(spareWords([walk('openrouter@openrouter-anthropic::anthropic/claude-opus-5.5'), walk('anthropic/claude-opus-5.5'),
        walk('anthropic/claude-fable-5.2'), walk(null)], 412, 'since 09:12 (the latest 2,000 events)'),
    '3 safety checks were answered by a spare model since 09:12 (the latest 2,000 events), because the Supervisor\'s own'
        + ' model gave no answer: anthropic/claude-opus-5.5 ×2, anthropic/claude-fable-5.2 ×1. 1 check went to the spare'
        + ' models and got no answer. 412 checks with a recorded verdict in the same span.');
    assert.equal(spareWords([walk(null)], 1, 'in the last 24 h'),
        '1 check went to the spare models in the last 24 h and got no answer. 1 check with a recorded verdict in the same span.');
});

// A read held until the test lets it answer: what a page shows meanwhile it shows without its own read.
function holdReads(routes) {
    const answer = routes.get('/api/settings');
    const held = { status: 200, gate: null };
    held.next = () => { let resolve; held.gate = { promise: new Promise((done) => { resolve = done; }) }; held.gate.resolve = resolve; return held.gate; };
    routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') return answer(url, init);
        await held.gate.promise;
        return held.status === 200 ? answer(url, init) : response({ error: 'offline' }, held.status);
    });
    return held;
}

test('Your rules: inert and saying so until a read answers, "Could not be read" after a failed first one, and the last read at once', async (t) => {
    forgetSettingRows();
    forgetUnsavedRules();
    const env = setup(t);
    fakeServer(env.routes);
    const held = holdReads(env.routes);
    const mount = () => {
        const container = new NodeStub();
        const handle = settingsPageFor('rules').mount(container, { path: 'rules', row: '', ctx: { readSettings } });
        t.after(() => handle.unmount());
        const field = container.querySelector('#settings-rules');
        return () => [field.value ?? '', field.disabled, container.querySelector('[data-editor-save]').disabled, container.querySelector('[data-editor-result]').textContent];
    };
    held.next();
    const cold = mount();
    assert.deepEqual(cold(), ['', true, true, 'Reading…']);
    held.status = 500;
    held.gate.resolve();
    await settle();
    assert.deepEqual(cold(), ['', true, true, 'Could not be read']);
    // Shown again, it reads again: reading, then the stored text, which may be edited.
    held.status = 200;
    held.next();
    env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'rules' } }));
    await settle();
    assert.deepEqual(cold(), ['', true, true, 'Reading…']);
    held.gate.resolve();
    await settle();
    assert.deepEqual(cold(), ['Ask before paying.', false, false, '']);
    // Opened again: the last read at once, before its own read answers.
    held.next();
    const warm = mount();
    assert.deepEqual(warm(), ['Ask before paying.', false, false, '']);
    held.gate.resolve();
    await settle();
});

test('a page opened after a read paints its own facts and tunes its choices from that read before its own read answers', async (t) => {
    const page = await open(t, 'computer', { values: { OUROBOROS_NETWORK_PASSWORD: 'old horse' } });
    page.handle.unmount();
    // This installation is reached on its network, and an organization holds Access at Pro.
    const document = page.server.document;
    page.server.document = () => {
        const read = document();
        Object.assign(read._meta, { reachability: 'lan_reachable', recommended_url: 'http://192.0.2.1:8000' });
        read._meta.policy_state.deployment = { access_max: 'pro', min_coverage: 'full', checker: { model: 'anthropic@safety::checker' } };
        return read;
    };
    await readSettings();
    const held = holdReads(page.routes);
    held.next();
    const mount = (path) => {
        const container = new NodeStub();
        const handle = settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings } });
        t.after(() => handle.unmount());
        return container;
    };
    const computer = mount('computer');
    const password = computer.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === 'OUROBOROS_NETWORK_PASSWORD');
    assert.deepEqual([password.querySelector('[data-secret-state]').textContent, password.querySelector('[data-secret-open]').textContent], ['Saved', 'Replace']);
    assert.match(computer.querySelector('[data-lan-address]').textContent, /^http:\/\/192\.0\.2\.1:8000/);
    const permissions = mount('permissions');
    const access = () => permissions.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === 'OUROBOROS_RUNTIME_MODE')
        .querySelectorAll('[data-setting-value]').map((button) => button.dataset.settingValue);
    const before = access();
    assert.equal(before.includes('cyber_pro'), false, 'what the organization closes is not offered');
    held.gate.resolve();
    await settle();
    assert.deepEqual(access(), before);
});

for (const path of ['computer', 'permissions']) {
    test(`${path}: a page of rows opened cold applies the first read that lands, whoever made it: its own failed, a neighbour's answered`, async (t) => {
        forgetSettingRows();
        const env = setup(t);
        const server = fakeServer(env.routes);
        const document = server.document;
        server.document = () => {
            const read = document();
            Object.assign(read._meta, { reachability: 'lan_reachable', recommended_url: 'http://192.0.2.1:8000' });
            read._meta.policy_state.deployment = { access_max: 'pro', min_coverage: 'full', checker: { model: 'anthropic@safety::checker' } };
            return read;
        };
        const answer = env.routes.get('/api/settings');
        const gates = [];
        env.routes.set('/api/settings', async (url, init = {}) => {
            if (init.method === 'POST') return answer(url, init);
            const gate = deferred();
            gates.push(gate);
            return (await gate.promise) ? answer(url, init) : response({ error: 'offline' }, 500);
        });
        const neighbour = readSettings().catch(() => null);  // another page's read, made first and still out
        const container = new NodeStub();
        const handle = settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings } });
        env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
        await settle();
        gates.slice(1).forEach((gate) => gate.resolve(false));  // the page's own read fails
        await settle();
        gates[0].resolve(true);
        await neighbour;
        await settle();
        const row = (id) => container.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === id);
        if (path === 'computer') {
            assert.match(container.querySelector('[data-lan-address]').textContent, /^http:\/\/192\.0\.2\.1:8000/, 'This computer says the address for other devices');
        } else {
            const offered = row('OUROBOROS_RUNTIME_MODE').querySelectorAll('[data-setting-value]').map((button) => button.dataset.settingValue);
            assert.equal(offered.includes('cyber_pro'), false, 'Permissions offers nothing the organization closes');
        }
        handle.unmount();
    });
}

for (const path of ['computer', 'permissions']) {
    test(`${path}: a page of rows ends on the document the reader accepted when its own read answers late with an older one`, async (t) => {
        forgetSettingRows();
        const env = setup(t);
        const server = fakeServer(env.routes);
        const document = server.document;
        let newer = false;  // the newer document: reached on the network, an organization holding Access at Pro
        server.document = () => {
            const read = document();
            if (!newer) return read;
            Object.assign(read._meta, { reachability: 'lan_reachable', recommended_url: 'http://192.0.2.1:8000' });
            read._meta.policy_state.deployment = { access_max: 'pro', min_coverage: 'full', checker: { model: 'anthropic@safety::checker' } };
            return read;
        };
        const answer = env.routes.get('/api/settings');
        const gates = [];
        env.routes.set('/api/settings', async (url, init = {}) => {
            if (init.method === 'POST') return answer(url, init);
            const gate = deferred();
            gates.push(gate);
            await gate.promise;
            return answer(url, init);
        });
        const container = new NodeStub();
        const handle = settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings } });
        env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
        await settle();
        const own = gates.slice();
        assert.ok(own.length > 0, 'the page made its own read');
        newer = true;
        const neighbour = readSettings();  // made elsewhere after the page's own, and answered first
        await settle();
        gates.at(-1).resolve();
        await neighbour;
        await settle();
        const row = (id) => container.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === id);
        const facts = () => (path === 'computer' ? container.querySelector('[data-lan-address]').textContent
            : row('OUROBOROS_RUNTIME_MODE').querySelectorAll('[data-setting-value]').map((button) => button.dataset.settingValue).includes('cyber_pro'));
        const landed = facts();
        if (path === 'computer') assert.match(landed, /^http:\/\/192\.0\.2\.1:8000/, 'This computer says the address the newer read gives');
        else assert.equal(landed, false, 'Permissions offers nothing the organization closes');
        // The page's own read answers last with what the server held before: the page keeps the newer document.
        newer = false;
        own.forEach((gate) => gate.resolve());
        await settle();
        assert.deepEqual(facts(), landed, 'an overtaken answer puts no older document on the page');
        handle.unmount();
    });
}

test('Your rules follows the reads made anywhere: its own fails while a newer one runs, then says what that one and the next find', async (t) => {
    forgetSettingRows();
    forgetUnsavedRules();
    const env = setup(t);
    fakeServer(env.routes);
    const answer = env.routes.get('/api/settings');
    const gates = [];
    env.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') return answer(url, init);
        const gate = {};
        gate.promise = new Promise((done) => { gate.resolve = done; });
        gates.push(gate);
        return (await gate.promise) === 200 ? answer(url, init) : response({ error: 'offline' }, 500);
    });
    const container = new NodeStub();
    const handle = settingsPageFor('rules').mount(container, { path: 'rules', row: '', ctx: { readSettings } });
    t.after(() => handle.unmount());
    const field = container.querySelector('#settings-rules');
    const facts = () => [field.value ?? '', field.disabled, container.querySelector('[data-editor-result]').textContent];
    const newer = readSettings().catch(() => 'failed');  // the list's, made after the page's own
    await settle();
    gates[0].resolve(500);
    await settle();
    assert.deepEqual(facts(), ['', true, 'Reading…'], 'its own read failed, a newer one still runs');
    gates[1].resolve(500);
    await newer;
    assert.deepEqual(facts(), ['', true, 'Could not be read']);
    const elsewhere = readSettings();  // made for another page
    assert.equal(facts()[2], 'Reading…');
    await settle();
    gates[2].resolve(200);
    await elsewhere;
    assert.deepEqual(facts(), ['Ask before paying.', false, ''], 'the read that lands is the page\'s too');
});

test('a refused or lost Reset shows the server\'s own words as written and never asks the translator for them', async (t) => {
    const about = await open(t, 'computer/about', { routes: { '/api/reset': { status: 'none' } } });
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    const press = async (answer) => {
        about.routes.set('/api/reset/v1', answer);
        about.container.querySelector('[data-reset-all]').fire('click');
        await settle();
        const confirm = globalThis.document.body.querySelector('[role="dialog"]');
        await confirm.parentElement.fire('click', { target: confirm.querySelector('[data-confirm-ok]') });
        await settle();
    };
    await press(async () => response({ error: 'Quill holds /Users/quill/data' }, 409));
    const alert = globalThis.document.body.querySelector('[role="dialog"]'), body = alert.querySelector('[data-confirm-body]');
    assert.deepEqual([body.textContent, body.dataset.i18nFmt], ['Quill holds /Users/quill/data', '{error}'], 'marked: the page never reads it');
    await alert.parentElement.fire('click', { target: alert.querySelector('[data-confirm-ok]') });
    await press(async () => { throw new Error('Quill hung up'); });
    assert.match(globalThis.document.body.textContent, /Reset was not confirmed\. Check the app before trying again\. Quill hung up/);
    assert.ok(pendingMisses().includes('Reset was not confirmed. Check the app before trying again. {error}'));
    assert.deepEqual(pendingMisses().filter((key) => /quill/i.test(key)), []);
});

test('About takes up the Reset it accepted on the page-shown event, and holds every other answer off it', async (t) => {
    const about = await open(t, 'computer/about', { routes: { '/api/reset': { status: 'complete', deleted: ['memory'],
        retained_logs: [], projects_set_aside: null, projects_set_aside_path: null } } });
    const result = () => about.row('computer:reset').querySelector('[data-setting-result]');
    assert.equal(result().textContent, 'Reset complete.DetailsRemoved: memory', 'the receipt a read answered stands');
    let reads = 0, posts = 0, next = null;
    about.routes.set('/api/reset', async () => { reads += 1; return response(next || { status: 'none' }); });
    about.routes.set('/api/reset/v1', async () => { posts += 1;
        return response({ status: 'requested', restarting: true, reset_id: 'reset-7' }); });
    const pressed = about.container.querySelector('[data-reset-all]').fire('click');
    await settle();
    const confirm = globalThis.document.body.querySelector('[role="dialog"]');
    await confirm.parentElement.fire('click', { target: confirm.querySelector('[data-confirm-ok]') });
    await settle();
    // The durable write has answered: the acceptance already stands in the row, with the receipt it replaced kept
    // apart as the previous one, while the informational dialog is still open.
    const alert = globalThis.document.body.querySelector('[role="dialog"]');
    assert.match(globalThis.document.body.textContent, /Ouroboros is restarting/);
    assert.equal(result().textContent,
        'Reset requested. Waiting for restart.DetailsPrevious receipt:\nReset complete.\nRemoved: memory');
    assert.equal(reads, 1, 'one read after the acceptance');
    // A matching `requested` is the acknowledgement, not an outcome: the binding and the receipt kept beside it stay.
    next = { status: 'requested', reset_id: 'reset-7' };
    await about.shown();
    assert.equal(result().textContent,
        'Reset requested. Waiting for restart.DetailsPrevious receipt:\nReset complete.\nRemoved: memory');
    // After it, an answer naming another Reset still cannot stand as this Reset's outcome.
    next = { status: 'interrupted', error: 'processes_unconfirmed:1', deleted: [], reset_id: 'another-reset' };
    await about.shown();
    assert.equal(result().textContent,
        'Reset requested. Waiting for restart.DetailsPrevious receipt:\nReset complete.\nRemoved: memory');
    // A real none is an answer for an unbound open, never a completion of the Reset this page accepted.
    next = { status: 'none' };
    await about.shown();
    assert.equal(result().textContent,
        'Reset requested. Waiting for restart.DetailsPrevious receipt:\nReset complete.\nRemoved: memory');
    // An answer naming this Reset establishes its outcome, and that outcome stands: no request line and no other
    // answer replaces what this Reset did.
    next = { status: 'complete', deleted: ['memory', 'uploads'], retained_logs: ['server.log'], reset_id: 'reset-7' };
    await about.shown();
    assert.equal(result().textContent, 'Reset complete.DetailsRemoved: memory, uploads\nKept for diagnostics: server.log');
    next = { status: 'requested', reset_id: 'reset-7' };
    await about.shown();
    assert.equal(result().textContent, 'Reset complete.DetailsRemoved: memory, uploads\nKept for diagnostics: server.log');
    next = { status: 'complete', deleted: ['archive'], retained_logs: [], reset_id: 'another-reset' };
    await about.shown();
    assert.equal(result().textContent, 'Reset complete.DetailsRemoved: memory, uploads\nKept for diagnostics: server.log');
    next = { status: 'unknown' };
    await about.shown();
    assert.equal(result().textContent, 'Reset complete.DetailsRemoved: memory, uploads\nKept for diagnostics: server.log');
    assert.equal(posts, 1, 'reading the outcome never resends the request');
    await alert.parentElement.fire('click', { target: alert.querySelector('[data-confirm-ok]') });
    await pressed;
});

test('About lets no read sent before the acceptance, and no failed read, take the accepted Reset\'s row', async (t) => {
    const about = await open(t, 'computer/about', { routes: { '/api/reset': { status: 'complete', deleted: ['memory'],
        retained_logs: [], projects_set_aside: null, projects_set_aside_path: null } } });
    const result = () => about.row('computer:reset').querySelector('[data-setting-result]');
    const gates = [];
    about.routes.set('/api/reset', async () => { const gate = deferred(); gates.push(gate); return gate.promise; });
    about.routes.set('/api/reset/v1', async () => response({ status: 'requested', restarting: true, reset_id: 'reset-9' }));
    const before = about.shown();  // a read the page sent before the acceptance
    await settle();
    assert.equal(gates.length, 1);
    const pressed = about.container.querySelector('[data-reset-all]').fire('click');
    await settle();
    const confirm = globalThis.document.body.querySelector('[role="dialog"]');
    await confirm.parentElement.fire('click', { target: confirm.querySelector('[data-confirm-ok]') });
    await settle();
    const alert = globalThis.document.body.querySelector('[role="dialog"]');
    assert.equal(gates.length, 2, 'one read after the acceptance');
    // Even naming the same Reset, an answer sent before the acceptance cannot certify it: its place is the older one.
    gates[0].resolve(response({ status: 'complete', deleted: ['archive'], retained_logs: [], reset_id: 'reset-9' }));
    await before;
    await settle();
    assert.equal(result().textContent,
        'Reset requested. Waiting for restart.DetailsPrevious receipt:\nReset complete.\nRemoved: memory');
    gates[1].resolve(response({ status: 'interrupted', error: 'processes_unconfirmed:1', deleted: [], reset_id: 'reset-9' }));
    await settle();
    assert.equal(result().textContent,
        'Reset was interrupted. To finish, confirm Reset all data again.Detailsprocesses_unconfirmed:1');
    // A failed read never clears the receipt the row already holds.
    about.routes.set('/api/reset', async () => { throw new Error('offline'); });
    await about.shown();
    assert.equal(result().textContent,
        'Reset was interrupted. To finish, confirm Reset all data again.Detailsprocesses_unconfirmed:1');
    await alert.parentElement.fire('click', { target: alert.querySelector('[data-confirm-ok]') });
    await pressed;
});

test('About takes a bare none for what an ordinary open may read, and names an unreadable witness as unknown', async (t) => {
    const about = await open(t, 'computer/about', { routes: { '/api/reset': { status: 'none' } } });
    const result = () => about.row('computer:reset').querySelector('[data-setting-result]');
    assert.equal(result().textContent, '', 'none: nothing about a Reset is on record');
    about.routes.set('/api/reset', async () => response({ status: 'unknown' }));
    await about.shown();
    assert.equal(result().textContent, 'The last Reset could not be confirmed.',
        'an unreadable witness is a different answer, and it is shown as unknown rather than as that none');
});
test('Safety says its models, accounts and refusals inside its own sentences: the translator is asked for those, never for a name', async (t) => {
    const { mountSecondCheckPage, safetyFacts, secondCheckWords } = await import('../modules/settings_safety.js');
    const { Stub, world } = await import('./helpers/settings_dom.js');
    const { env } = world(t);
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    const roster = (row) => JSON.stringify({ enabled: true, items: [{ subagent_id: 'quill', enabled: true, rechecks_flags: true, delivery: 'packet',
        route: { kind: 'api_model', target_id: 'quill/quill-large' }, ...row }] });
    const lines = [safetyFacts({ OUROBOROS_MODEL_LIGHT: 'quill/quill-small' }).supervisor, safetyFacts({ OUROBOROS_MODEL: 'quill/quill-big', USE_LOCAL_MAIN: true }).supervisor,
        safetyFacts({ OUROBOROS_SUBAGENTS: roster({}) }).secondCheck,
        safetyFacts({ OUROBOROS_SUBAGENTS: roster({ processing_preference: 'fast' }), _meta: { available_subagents: { fast: { quill: 'active' } } } }).secondCheck,
        safetyFacts({ OUROBOROS_SUBAGENTS: roster({ processing_preference: 'fast' }), _meta: { available_subagents: { fast: { quill: 'held' } } } }).secondCheck,
        secondCheckWords(null, { OUROBOROS_MODEL_SAFETY_RECHECK: 'openai::quill-1', OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: 'quill-01', OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: 'flex' }),
        spareWords([{ answered: { model: 'quill/quill-spare' } }, { answered: null }], 4, 'in the last 24 h'),
        rulesSaveWords({ state: 'saved', message: 'Quill could not write its audit.' }).text];
    assert.deepEqual(lines.slice(0, 6), [
        'Uses Light: quill/quill-small',
        'Uses Main (via Light): quill/quill-big (local)',
        'quill/quill-large (from Agents)',
        'quill/quill-large · Fast (from Agents)',
        'quill/quill-large · Fast · inactive (from Agents)',
        'quill-1 · account quill-01 · flex',
    ]);
    const host = new Stub();
    env.document.body.append(host);
    const settings = { OUROBOROS_SUBAGENTS: roster({ effort: 'medium', processing_preference: 'fast' }),
        _meta: { tokens: {}, available_subagents: { fast: { quill: 'active' } } } };
    let answer = null;
    const editor = mountSecondCheckPage(host, { ctx: { readSettings: async () => settings }, save: async () => { throw answer; },
        catalog: { index: () => ({ tiers: () => null, omits: () => false }), subscribe: () => () => {}, readSources: async () => {} } });
    t.after(() => editor.unmount());
    await settle();
    lines.push(host.querySelector('[data-recheck-legacy]').textContent);
    assert.match(lines.at(-1), /^Currently using legacy Agents mark \(quill\/quill-large, Fast, medium effort\)/);
    for (const [status, body] of [[400, { error: 'No key named quill' }], [409, { error: 'quill saved first', code: 'settings_changed_elsewhere' }], [500, { error: 'quill is read-only', saved: true }]]) {
        answer = Object.assign(new Error(body.error), { status, body });
        await host.querySelector('[data-editor-save]').fire('click');
        await settle();
        lines.push(host.querySelector('[data-editor-result]').textContent);
    }
    assert.deepEqual(lines.slice(-3), ['Not saved. No key named quill', 'Changed elsewhere. quill saved first', 'Saved, with a follow-up error: quill is read-only']);
    const templates = pendingMisses();
    assert.deepEqual(templates.filter((said) => /quill/i.test(said)), []);
    for (const words of ['Uses Light: {model}', 'Uses Main (via Light): {model} (local)', '{agent} (from Agents)',
        '{agent} · Fast (from Agents)', '{agent} · Fast · inactive (from Agents)',
        '{model} · account {account} · flex', 'Not saved. {message}',
        'Changed elsewhere. {message}', 'Saved, with a follow-up error: {message}']) assert.ok(templates.includes(words), words);
    // What reaches the page is one finished phrase each: the overlay asks for its words alone, never for the line.
    assert.deepEqual(overlaid(() => lines.map((words) => `<p>${words}</p>`).join('')).asked.filter((said) => !templates.includes(said)), []);
});


test('Second check can reconfirm the same Fast and keeps that draft after a conflict', async t => {
    const key = { id: 'openai', kind: 'openai', configured: true, revision: 'openai#' + 'a'.repeat(24) };
    const initial = secondCheckSettings('openai::a', '', 'fast');
    const { editor, server, tier, save } = await openHeldSecondCheck(t, { initial, connections: [key], withheld: ['safety_recheck'] });
    assert.equal(tier.value, 'withheld');
    tier.value = 'fast';
    await tier.fire('change', { target: tier });
    const endpoint = '/api/owner/safety-model';
    server.refuse.set(endpoint, [{ error: 'changed', code: 'settings_changed_elsewhere', saved: false }, 409]);
    await save.fire('click');
    const sent = server.writes(endpoint)[0];
    assert.equal(sent.role_options, 'safety_recheck');
    assert.deepEqual(sent.settings, initial);
    assert.equal(sent.if_unchanged.connection, key.revision);
    assert.deepEqual([editor.unsaved(), tier.value], [true, 'fast']);
});

for (const proven of [false, true]) test(`Second check reads back Fast after saved:true, confirmed: ${proven}`, async t => {
    const key = { id: 'openai', kind: 'openai', configured: true, revision: 'openai#' + 'a'.repeat(24) };
    const initial = secondCheckSettings('openai::a', '', 'fast'), withheld = ['safety_recheck'];
    const { editor, host, server, tier, save } = await openHeldSecondCheck(t, { initial, connections: [key], withheld });
    tier.value = 'fast';
    await tier.fire('change', { target: tier });
    const endpoint = '/api/owner/safety-model';
    server.refuse.set(endpoint, [{ error: 'Follow-up failed', status: 'saved_with_post_commit_error', post_commit_failed: 'Fast confirmation', saved: true }, 500]);
    if (proven) {
        server.fastProof = 'confirmed';
        withheld.length = 0;
    }
    await save.fire('click');
    const sent = server.writes(endpoint)[0];
    assert.deepEqual(sent.if_unchanged, { ...secondCheckSettings('read-openai::a', 'read-', 'read-fast'), connection: key.revision });
    assert.equal(editor.unsaved(), !proven);
    assert.match(host.querySelector('[data-editor-result]').textContent, proven
        ? /Saved, with a follow-up error/ : /Settings saved.*Fast could not be confirmed/);
    if (!proven) {
        assert.equal(tier.value, 'fast');
        withheld.length = 0;
        await save.fire('click');
        assert.deepEqual(server.writes(endpoint)[1], sent);
        assert.equal(editor.unsaved(), false);
        assert.match(host.querySelector('[data-editor-result]').textContent, /Saved · applies from the next task/);
    }
});

test('Second check shows active confirmed Fast on a legacy Agents mark and requires reselecting Fast for dedicated', async (t) => {
    const { recheckFromSettings } = await import('../modules/consciousness_api.js');
    const { secondCheckWords } = await import('../modules/settings_safety.js');
    const route = 'claudexor::codex=gpt-6.3-astra';
    const legacyRoster = JSON.stringify({ enabled: true, items: [{
        subagent_id: 'checker', enabled: true, rechecks_flags: true, delivery: 'packet', effort: 'high',
        processing_preference: 'fast', route: { kind: 'api_model', target_id: route, credential_profile_id: 'work' },
    }] });
    const initial = { ...secondCheckSettings('', '', ''), OUROBOROS_SUBAGENTS: legacyRoster };
    const { editor, host, server, tier, save, ceiling } = await openHeldSecondCheck(t, {
        initial, subagentsFast: { checker: 'active' },
    });
    const doc = { ...server.document(), _meta: { available_subagents: { fast: { checker: 'active' } } } };
    assert.equal(secondCheckWords(recheckFromSettings(doc), doc), 'gpt-6.3-astra · Fast (from Agents)');
    const legacyNote = host.querySelector('[data-recheck-legacy]');
    assert.match(legacyNote.textContent, /^Currently using legacy Agents mark \(gpt-6\.3-astra, Fast\)\./);
    assert.doesNotMatch(legacyNote.textContent, /inactive/i);
    assert.equal(tier.value, 'withheld');
    assert.equal(tier.querySelector('option[value="withheld"]').textContent, 'Fast · saved');
    const resetNote = host.querySelector('[data-fast-reset]');
    assert.equal(resetNote.hidden, false);
    assert.equal(resetNote.textContent, 'Choose Fast again to use it on a dedicated Second check.');

    ceiling.resolve(response({ items: [], model_sources_complete: true, model_sources: [{ id: 'codex', processingPreferences: ['fast'] }] }));
    await settle();
    tier.value = 'fast';
    await tier.fire('change', { target: tier });
    assert.equal(resetNote.hidden, true);
    assert.equal(editor.unsaved(), true);
    await save.fire('click');
    const sent = server.writes('/api/owner/safety-model')[0];
    assert.deepEqual(sent, {
        settings: secondCheckSettings(route, 'work', 'fast'),
        role_options: 'safety_recheck',
        if_unchanged: { ...secondCheckSettings('read-', 'read-', 'read-'), OUROBOROS_SUBAGENTS: `read-${legacyRoster}` },
    });
    assert.equal(editor.unsaved(), false);
    assert.equal(tier.value, 'fast');
    assert.equal(legacyNote.hidden, true);
    assert.equal(host.querySelector('[data-editor-result]').textContent, 'Saved · applies from the next task');
});

for (const fastState of ['held', 'unbound']) {
    test(`Second check marks withheld legacy Fast (${fastState}) as inactive`, async (t) => {
        const { recheckFromSettings } = await import('../modules/consciousness_api.js');
        const { secondCheckWords } = await import('../modules/settings_safety.js');
        const legacyRoster = JSON.stringify({ enabled: true, items: [{
            subagent_id: 'checker', enabled: true, rechecks_flags: true, delivery: 'packet',
            processing_preference: 'fast', route: { kind: 'api_model', target_id: 'openai::gpt-5.6' },
        }] });
        const { host, server, tier } = await openHeldSecondCheck(t, {
            initial: { ...secondCheckSettings('', '', ''), OUROBOROS_SUBAGENTS: legacyRoster },
            subagentsFast: { checker: fastState },
        });
        const doc = { ...server.document(), _meta: { available_subagents: { fast: { checker: fastState } } } };
        assert.equal(secondCheckWords(recheckFromSettings(doc), doc), 'gpt-5.6 · Fast · inactive (from Agents)');
        assert.match(host.querySelector('[data-recheck-legacy]').textContent, /gpt-5\.6, Fast · inactive, low effort/);
        assert.equal(tier.value, 'withheld');
        assert.equal(tier.querySelector('option[value="withheld"]').textContent, 'Fast · inactive');
        const resetNote = host.querySelector('[data-fast-reset]');
        assert.equal(resetNote.hidden, false);
        assert.equal(resetNote.textContent, 'Choose Fast again to use it on this connection.');
    });
}

test('Second check retains a scoped Fast draft on 409 when a legacy mark is added after an initially empty roster', async (t) => {
    const emptyRoster = JSON.stringify({ enabled: true, items: [] });
    const { editor, host, server, source, model, tier, save, ceiling } = await openHeldSecondCheck(t, {
        initial: { ...secondCheckSettings('', '', ''), OUROBOROS_SUBAGENTS: emptyRoster },
    });
    ceiling.resolve(response({ items: [], model_sources_complete: true, model_sources: [{ id: 'codex', processingPreferences: ['fast'] }] }));
    await settle();
    source.value = 'subscription:codex';
    await source.fire('change', { target: source });
    model.value = 'gpt-6.3-astra';
    await model.fire('input', { target: model });
    tier.value = 'fast';
    await tier.fire('change', { target: tier });

    const lateRoster = JSON.stringify({ enabled: true, items: [{
        subagent_id: 'late', enabled: true, rechecks_flags: true, delivery: 'packet',
        processing_preference: 'fast', route: { kind: 'api_model', target_id: 'openai::gpt-5.6' },
    }] });
    server.values.OUROBOROS_SUBAGENTS = lateRoster;
    server.subagentsFast = { late: 'active' };
    const endpoint = '/api/owner/safety-model';
    server.refuse.set(endpoint, [{
        error: 'Reload Settings before saving the second checker.',
        code: 'settings_changed_elsewhere',
        saved: false,
    }, 409]);

    await save.fire('click');
    const sent = server.writes(endpoint)[0];
    assert.equal(sent.role_options, 'safety_recheck');
    assert.equal('OUROBOROS_SUBAGENTS' in sent.if_unchanged, false);
    assert.deepEqual([editor.unsaved(), source.value, model.value, tier.value],
        [true, 'subscription:codex', 'gpt-6.3-astra', 'fast']);
    assert.equal(host.querySelector('[data-editor-result]').textContent,
        'Changed elsewhere. Discard changes to see the saved settings.');
    assert.match(host.querySelector('[data-recheck-legacy]').textContent,
        /^Currently using legacy Agents mark \(gpt-5\.6, Fast, low effort\)/);

    await host.querySelector('[data-editor-discard]').fire('click');
    assert.deepEqual([editor.unsaved(), source.value, model.value, tier.value],
        [false, 'openai', 'gpt-5.6', 'withheld']);
    assert.equal(tier.querySelector('option[value="withheld"]').textContent, 'Fast · saved');
});

test('Second check guards non-Fast, Default and Turn off saves against a concurrent legacy mark while avoiding false conflicts', async (t) => {
    const unmarkedRoster = (extra = []) => JSON.stringify({ enabled: true, items: [
        { subagent_id: 'rev1', enabled: true, review_eligible: true, delivery: 'packet', route: { kind: 'api_model', target_id: 'openai::gpt-5.6' } },
        ...extra,
    ] });
    const { editor, host, server, model, tier, save, off } = await openHeldSecondCheck(t, {
        initial: { ...secondCheckSettings('openai::a', '', 'standard'), OUROBOROS_SUBAGENTS: unmarkedRoster() },
    });
    const endpoint = '/api/owner/safety-model';

    // Unmarked roster changes elsewhere do not reject dedicated Default saves when originally unmarked.
    tier.value = '';
    await tier.fire('change', { target: tier });
    server.values.OUROBOROS_SUBAGENTS = unmarkedRoster([
        { subagent_id: 'rev2', enabled: true, review_eligible: true, delivery: 'packet', route: { kind: 'api_model', target_id: 'anthropic::claude-a' } },
    ]);
    await save.fire('click');
    assert.equal('OUROBOROS_SUBAGENTS' in server.writes(endpoint)[0].if_unchanged, false);
    assert.equal(editor.unsaved(), false);
    assert.equal(host.querySelector('[data-editor-result]').textContent, 'Saved · applies from the next task');

    // Clear dedicated to Off so a concurrent legacy mark becomes visible on 409 conflict while preserving draft.
    await off.fire('click');
    assert.equal(editor.unsaved(), false);

    model.value = 'b';
    await model.fire('input', { target: model });
    tier.value = 'standard';
    await tier.fire('change', { target: tier });
    const markedRoster = JSON.stringify({ enabled: true, items: [{
        subagent_id: 'late', enabled: true, rechecks_flags: true, delivery: 'packet',
        route: { kind: 'api_model', target_id: 'anthropic::claude-checker' },
    }] });
    server.values.OUROBOROS_SUBAGENTS = markedRoster;
    for (const control of [save, off]) {
        server.refuse.set(endpoint, [{
            error: 'Reload Settings before saving the second checker.',
            code: 'settings_changed_elsewhere',
            saved: false,
        }, 409]);
        await control.fire('click');
        const sent = server.writes(endpoint).at(-1);
        assert.equal('role_options' in sent, false);
        assert.equal('OUROBOROS_SUBAGENTS' in sent.if_unchanged, false);
        assert.deepEqual(Object.keys(sent.if_unchanged).sort(), Object.keys(secondCheckSettings()).sort());
        assert.deepEqual([editor.unsaved(), model.value, tier.value], [true, 'b', 'standard']);
        assert.equal(host.querySelector('[data-editor-result]').textContent,
            'Changed elsewhere. Discard changes to see the saved settings.');
        assert.match(host.querySelector('[data-recheck-legacy]').textContent,
            /^Currently using legacy Agents mark \(claude-checker, low effort\)/);
    }
});

test('Second check confirms Fast across a minted connection revision only from a verified writer receipt', async (t) => {
    const revA = 'openai#' + 'a'.repeat(24);
    const revB = 'openai#' + 'b'.repeat(24);
    const revC = 'openai#' + 'c'.repeat(24);
    const { mountSecondCheckPage } = await import('../modules/settings_safety.js');
    const { createModelCatalogStore } = await import('../modules/model_catalog_store.js');
    const { Stub, world } = await import('./helpers/settings_dom.js');

    for (const mode of ['unknown', 'noop', 'concurrent_destination', 'mismatched_tier_token', 'verified']) {
        const { env } = world(t);
        const host = new Stub();
        env.document.body.append(host);
        let values = secondCheckSettings('openai::a', '', 'fast');
        let currentRev = revA;
        let withheld = ['safety_recheck'];
        let tierStamp = '0';
        const posted = [];
        const editor = mountSecondCheckPage(host, {
            catalog: createModelCatalogStore(),
            ctx: {
                readSettings: async () => ({
                    ...structuredClone(values),
                    _meta: {
                        connections: [{ id: 'openai', kind: 'openai', configured: true, revision: currentRev }],
                        role_fast_withheld: [...withheld],
                        setup_contract: { scopedModelCatalogs: true },
                        tokens: {
                            OUROBOROS_MODEL_SAFETY_RECHECK: `m-${values.OUROBOROS_MODEL_SAFETY_RECHECK}`,
                            OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT: `a-${values.OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT}`,
                            OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: `p-${tierStamp}`,
                        },
                    },
                }),
            },
            save: async (payload, options) => {
                posted.push({ payload, options });
                if (mode === 'unknown') {
                    currentRev = revB;
                    withheld = [];
                    tierStamp = '1';
                    throw Object.assign(new Error('reply lost'), { status: 502, body: { saved: null, error: 'reply lost' } });
                }
                if (mode === 'noop') {
                    currentRev = revB;
                    withheld = [];
                    tierStamp = '1';
                    return {
                        ok: true,
                        no_changes: true,
                        changes: {},
                        connection_revisions: { openai: { old: revA, new: revB } },
                    };
                }
                values = { ...payload };
                tierStamp = mode === 'mismatched_tier_token' ? '2' : '1';
                withheld = [];
                currentRev = mode === 'concurrent_destination' ? revC : revB;
                return {
                    ok: true,
                    changes: { OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING: { old: 'fast', new: 'fast', token: 'p-1' } },
                    connection_revisions: { openai: { old: revA, new: revB } },
                };
            },
        });
        t.after(() => editor.unmount());
        await settle();
        const tier = host.querySelector('[data-recheck-processing]');
        const model = host.querySelector('[data-recheck-model]');
        const save = host.querySelector('[data-editor-save]');
        tier.value = 'fast';
        await tier.fire('change', { target: tier });
        await save.fire('click');
        await settle();
        assert.equal(posted[0].options.ifUnchanged.connection, revA, mode);
        if (mode === 'verified') {
            assert.equal(editor.unsaved(), false, mode);
            assert.equal(host.querySelector('[data-editor-result]').textContent, 'Saved · applies from the next task');
            model.value = 'next';
            await model.fire('input', { target: model });
            await save.fire('click');
            await settle();
            assert.equal(posted[1].options.ifUnchanged.connection, revB, 'subsequent edits use the minted revision');
        } else {
            assert.equal(editor.unsaved(), true, mode);
            assert.match(host.querySelector('[data-editor-result]').textContent,
                mode === 'unknown' ? /Outcome unknown/ : /Fast could not be confirmed/, mode);
        }
    }
});
