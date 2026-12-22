// A settings write says where it came from (CLIENT_CONTRACT "Declared settings origin"): the app's own pages declare
// `app` and the owner, so the server records their change without a row in Main; nothing else declares by default.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { APP_SETTINGS_ORIGIN, apiClient } from '../modules/api_client.js';
import { initCosts } from '../modules/costs.js';
import { sendModelWaitDecision } from '../modules/model_wait.js';
import { forgetSettingRows, writeConsent } from '../modules/settings_controls.js';
import { setup } from './dashboard_dom_fixture.js';

test('context, model, tier and silent-period writes declare the owner app while effort, subagents and generic saves carry only JSON headers', async () => {
    const seen = [];
    const previous = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
        seen.push([url, init.headers]);
        return { ok: true, status: 200, json: async () => ({ ok: true }) };
    };
    try {
        await apiClient.ownerContextMode('low');
        await apiClient.ownerChatModel({ kind: 'main', project_id: 'fixture' });
        await apiClient.ownerChatProcessing({ processing: 'fast' });
        await apiClient.engineConnectionSilentPeriod('build box', { period_sec: 3600, if_unchanged: {} });
        await apiClient.ownerEffortRange({ min: 'low', recommended: 'high', max: 'high' });
        await apiClient.ownerSubagentsMode({ mode: 'auto' });
        await apiClient.saveSettings({ TOTAL_BUDGET: 25 });
    } finally { globalThis.fetch = previous; }
    const jsonHeaders = { 'Content-Type': 'application/json' };
    const appHeaders = { ...jsonHeaders, ...APP_SETTINGS_ORIGIN };
    assert.deepEqual(seen, [
        ['/api/owner/context-mode', appHeaders],
        ['/api/owner/chat-model', appHeaders],
        ['/api/owner/chat-processing', appHeaders],
        ['/api/engine-connections/build%20box/silent-period', appHeaders],
        ['/api/owner/effort-range', jsonHeaders],
        ['/api/owner/subagents-mode', jsonHeaders],
        ['/api/settings', jsonHeaders],
    ]);
});

test('the generic save carries the declaration only when its caller passes one', async () => {
    const seen = [];
    const previous = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        seen.push(init.headers);
        return { ok: true, status: 200, json: async () => ({ status: 'saved' }) };
    };
    try {
        await apiClient.saveSettings({ TOTAL_BUDGET: 25 });
        await apiClient.saveSettings({ TOTAL_BUDGET: 25 }, { headers: APP_SETTINGS_ORIGIN });
    } finally { globalThis.fetch = previous; }
    assert.deepEqual(APP_SETTINGS_ORIGIN, { 'X-Ouroboros-Surface': 'app', 'X-Ouroboros-Actor': 'owner' });
    assert.deepEqual(seen, [{ 'Content-Type': 'application/json' }, { 'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN }]);
});

test('a Costs limit row declares the app on its settings write', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const posts = [];
    env.routes.set('/api/cost-breakdown', { ok: false, status: 503, json: async () => ({}) });
    env.routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') return { ok: true, status: 200, json: async () => ({ TOTAL_BUDGET: 100 }) };
        posts.push(init.headers);
        return { ok: true, status: 200, json: async () => ({ status: 'saved' }) };
    });
    initCosts({ mount: env.mount, state: {} });
    const field = env.mount.querySelector('#setting-TOTAL_BUDGET');
    field.value = '200';
    await env.mount.querySelector('.costs-budget').fire('change', { target: field });
    for (let round = 0; round < 8; round += 1) await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(posts, [{ 'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN }]);
});

test('a model-wait card declares the app on its decision, which may save the chosen model in Settings', async () => {
    const seen = [];
    const previous = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        seen.push([url, init.headers]);
        return { ok: true, status: 202, json: async () => ({ ok: true, wait: { wait_id: 'w' } }) };
    };
    try {
        await sendModelWaitDecision({ request_id: 'r', decision_id: 'model_wait:t:w', action: 'switch',
            persist_role: true });
    } finally { globalThis.fetch = previous; }
    assert.deepEqual(seen, [['/api/decisions', { 'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN }]]);
});

test('the one Settings writer passes the declaration to its generic save', () => {
    // Every Settings row writes through settings_controls.js (the Costs row above drives it by behavior); the shell
    // in settings.js keeps no Save of its own.
    const writer = readFileSync(new URL('../modules/settings_controls.js', import.meta.url), 'utf8');
    assert.match(writer, /apiClient\.saveSettings\(body, \{ headers: APP_SETTINGS_ORIGIN \}\)/);
    const shell = readFileSync(new URL('../modules/settings.js', import.meta.url), 'utf8');
    assert.doesNotMatch(shell, /saveSettings|\/api\/settings/);
});

test('engine consent posts only the answer, in order and with the app origin', async () => {
    const calls = [];
    let started, release;
    const firstStarted = new Promise((resolve) => { started = resolve; });
    const previous = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        calls.push(['start', url, init.headers, JSON.parse(init.body)]);
        if (calls.length === 1) { started(); await new Promise((resolve) => { release = resolve; }); }
        calls.push(['end']);
        return { ok: true, status: 200, json: async () => ({ status: 'saved' }) };
    };
    try {
        const first = writeConsent({ recipient_confirmation: { preview: true, engine: 'build' }, TOTAL_BUDGET: 1 });
        const second = writeConsent({ recipient_confirmation: { fingerprint: 'f', engine: 'build' } });
        await firstStarted;
        await new Promise((resolve) => setImmediate(resolve));
        assert.deepEqual(calls.map(([kind]) => kind), ['start']);
        release();
        await Promise.all([first, second]);
    } finally { globalThis.fetch = previous; }
    assert.deepEqual(calls.map(([kind]) => kind), ['start', 'end', 'start', 'end']);
    const appHeaders = { 'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN };
    assert.deepEqual(calls.filter(([kind]) => kind === 'start').map(([, url, headers, body]) => [url, headers, body]), [
        ['/api/settings', appHeaders, { recipient_confirmation: { preview: true, engine: 'build' } }],
        ['/api/settings', appHeaders, { recipient_confirmation: { fingerprint: 'f', engine: 'build' } }],
    ]);
});
