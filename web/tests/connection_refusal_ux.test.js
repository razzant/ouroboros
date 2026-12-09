import assert from 'node:assert/strict';
import test from 'node:test';

import { keyHeadChip, keyRefusalBannerHtml } from '../modules/connection_server_check.js';
import { routePreferencesPresentation } from '../modules/costs.js';
import { connectionSettingsPath, createModelWaitController } from '../modules/model_wait.js';
import { connectionRowFacts, keyHeads } from '../modules/settings_connections.js';

test('keyHeads surfaces active refusal_episode on both owner and fixed org-managed keys without breaking door anatomy', () => {
    const refusal = {
        status_code: 404,
        words: 'No endpoints available matching your guardrail',
        failing_since: '2026-12-09T10:00:00Z',
        count: 3,
        upstream: [['Anthropic', 400]],
    };
    const settings = {
        OPENROUTER_API_KEY: 'sk-or-****',
        OUROBOROS_CONNECTIONS: [{ kind: 'openrouter', name: 'or-anth', label: 'Claude credits', api_key: 'sk-or-****' }],
        _meta: {
            connections: [
                { id: 'openrouter', kind: 'openrouter', name: '', builtin: true, enabled: true, configured: true, source: 'settings', display: 'OpenRouter', refusal_episode: refusal },
                { id: 'openrouter@or-anth', kind: 'openrouter', name: 'or-anth', builtin: false, enabled: true, configured: true, source: 'settings', display: 'OpenRouter · Claude credits', refusal_episode: refusal },
            ],
            policy_state: { deployment: { checker: { connections: ['openrouter'], fields: [] } } },
        },
    };
    const { keys } = keyHeads(settings);
    const fixedHead = keys.find((k) => k.id === 'openrouter');
    const namedHead = keys.find((k) => k.id === 'openrouter@or-anth');
    assert.deepEqual(fixedHead.chip, { text: 'Set by your organization · Refusing', tone: 'warn' });
    assert.deepEqual(namedHead.chip, { text: 'Refusing · HTTP 404', tone: 'warn' });

    // Clean fixed key preserves neutral org chip unchanged.
    assert.deepEqual(keyHeadChip({ fixed: true, configured: true, refused: null }), { text: 'Set by your organization', tone: 'neutral' });
});

test('keyRefusalBannerHtml escapes verbatim provider words, renders disclosure details, and adapts copy for fixed org keys', () => {
    const refused = {
        status_code: 402,
        words: 'Credit balance <low> & exhausted',
        failing_since: '2026-12-09T10:00:00Z',
        count: 2,
        model: 'openrouter@or-anth::anthropic/claude-opus-5.5',
        upstream: [['Anthropic', 400]],
    };
    const ownerHtml = keyRefusalBannerHtml(refused, false);
    assert.match(ownerHtml, /data-connection-refusal/);
    assert.match(ownerHtml, /settings-key-refusal/);
    assert.match(ownerHtml, /Last requests refused \(HTTP 402\)\./);
    assert.match(ownerHtml, /Clears automatically on the next accepted request or key update\./);
    assert.match(ownerHtml, /Credit balance &lt;low&gt; &amp; exhausted/);
    assert.match(ownerHtml, /<details class="ui-disclosure"/);
    assert.match(ownerHtml, /Anthropic \(400\)/);
    assert.doesNotMatch(ownerHtml, /contact your administrator/);

    const fixedHtml = keyRefusalBannerHtml(refused, true);
    assert.match(fixedHtml, /Managed by your organization — contact your administrator\./);
    assert.match(fixedHtml, /Clears automatically once requests succeed again\./);
    assert.equal(keyRefusalBannerHtml(null, false), '');
});

test('setup wizard connectionRowFacts shows warn Refusing instead of green Ready when refusalEpisode is active', () => {
    const facts = connectionRowFacts({
        enabled: true,
        configured: true,
        source: 'settings',
        usedBy: ['Main'],
        refusalEpisode: { status_code: 401, words: 'Invalid API key' },
    });
    assert.equal(facts.tone, 'warn');
    assert.equal(facts.label, 'Refusing · HTTP 401');
    assert.match(facts.meta, /Invalid API key/);
});

test('routePreferencesPresentation surfaces active observed_refusal inside preference body data without altering clean rows', () => {
    const rows = routePreferencesPresentation([
        {
            route: 'openrouter@or-anth::anthropic/claude-opus-5.5',
            options: { ignore: ['Anthropic'] },
            by: 'mind',
            why: 'avoid 400',
            updated_at: '2026-12-09T10:00:00Z',
            observed_refusal: { status: 404, words: 'No endpoints available matching your guardrail' },
        },
        {
            route: 'openrouter::z-ai/glm-5.3',
            options: { ignore: ['baidu'] },
            by: 'mind',
            updated_at: '2026-12-09T10:00:00Z',
        },
    ]);
    assert.equal(rows[0].refusalStatus, 'Yielding · HTTP 404');
    assert.equal(rows[0].refusalWords, 'No endpoints available matching your guardrail');
    assert.equal('refusalStatus' in rows[1], false);
});

test('connectionSettingsPath and failed task card render deep-linking Open Accounts and keys button (and org-fixed variant)', () => {
    assert.equal(connectionSettingsPath('openrouter'), 'accounts/key/openrouter');
    assert.equal(connectionSettingsPath('openrouter@or-anth'), 'accounts/key/openrouter/or-anth');
    assert.equal(connectionSettingsPath('claudexor::codex'), '');

    // Minimal DOM stub for failed task card terminal refusal paint.
    const makeEl = (tag) => {
        const listeners = {};
        const el = {
            tagName: tag.toUpperCase(),
            className: '',
            textContent: '',
            dataset: {},
            children: [],
            parentElement: null,
            attrs: {},
            setAttribute(k, v) { this.attrs[k] = v; },
            addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
            click() { (listeners.click || []).forEach((fn) => fn()); },
            append(...nodes) { for (const n of nodes) { n.parentElement = this; this.children.push(n); } },
            replaceChildren(...nodes) { this.children = []; this.append(...nodes); },
            before(node) { if (this.parentElement) { node.parentElement = this.parentElement; this.parentElement.children.unshift(node); } },
            remove() { if (this.parentElement) { this.parentElement.children = this.parentElement.children.filter((c) => c !== this); this.parentElement = null; } },
        };
        return el;
    };
    const origDoc = globalThis.document;
    globalThis.document = { createElement: makeEl, activeElement: null, body: null };
    try {
        const opened = [];
        const root = makeEl('div');
        const timelineEl = makeEl('div');
        root.append(timelineEl);
        const record = { root, timelineEl, finished: true };
        const ctrl = createModelWaitController({
            getRecord: () => record,
            openSettings: (path) => { opened.push(path); },
            onDomWrite: (fn) => fn(),
        });
        ctrl.observe('t-fail', {
            type: 'task_done',
            task_attempt: 1,
            status: 'failed',
            reason_code: 'provider_unavailable',
            completion_notice: {
                connection_refusal: {
                    connection_id: 'openrouter@or-anth',
                    connection_display: 'OpenRouter · Claude credits',
                    status_code: 404,
                    words: 'No endpoints available matching your guardrail',
                    org_fixed: false,
                },
            },
        });
        let host = root.children.find((c) => c.dataset.terminalConnectionRefusal === '1');
        assert.ok(host, 'failed card with task_attempt=1 should mount terminal connection refusal host');
        const row = host.children[0];
        const btn = row.children.flatMap((c) => c.children).find((c) => c.dataset.terminalRefusalSettings);
        assert.ok(btn, 'owner key refusal should render Open Accounts and keys button');
        assert.equal(btn.textContent, 'Open Accounts and keys');
        btn.click();
        assert.deepEqual(opened, ['accounts/key/openrouter/or-anth']);

        // Retry (task_attempt=2) failing again on org-managed fixed key still mounts (not wiped by attemptChanged) and omits edit button.
        ctrl.observe('t-fail', {
            type: 'task_done',
            task_attempt: 2,
            status: 'failed',
            reason_code: 'provider_unavailable',
            completion_notice: {
                connection_refusal: {
                    connection_id: 'openrouter',
                    connection_display: 'OpenRouter',
                    status_code: 402,
                    words: 'Insufficient credits',
                    org_fixed: true,
                },
            },
        });
        host = root.children.find((c) => c.dataset.terminalConnectionRefusal === '1');
        assert.ok(host, 'retry attempt=2 terminal refusal should still mount host');
        const orgRow = host.children[0];
        const orgBtn = orgRow.children.flatMap((c) => c.children).find((c) => c.dataset.terminalRefusalSettings);
        assert.equal(orgBtn, undefined);
        assert.ok(orgRow.children.some((c) => /contact your administrator/.test(c.textContent)));

        // Transition from a live model_wait host -> terminal refusal must replace the host cleanly (never strip [data-wait-rows] from a live host).
        const liveHost = makeEl('section');
        liveHost.className = 'model-waits';
        root.append(liveHost);
        const ctrl2 = createModelWaitController({
            getRecord: () => ({ root, timelineEl, finished: true }),
            openSettings: (path) => { opened.push(path); },
            onDomWrite: (fn) => fn(),
        });
        ctrl2.observe('t-live-to-fail', {
            type: 'task_done',
            task_attempt: 1,
            status: 'failed',
            reason_code: 'provider_unavailable',
            completion_notice: {
                connection_refusal: {
                    connection_id: 'openrouter@or-anth',
                    connection_display: 'OpenRouter · Claude credits',
                    status_code: 404,
                    words: 'No endpoints available',
                    org_fixed: false,
                },
            },
        });
        const host2 = root.children.find((c) => c.dataset.terminalConnectionRefusal === '1');
        assert.ok(host2 && host2 !== liveHost, 'terminal refusal must mark its own host with terminalConnectionRefusal=1');
        ctrl2.destroy();
        ctrl.destroy();
    } finally {
        globalThis.document = origDoc;
    }
});
