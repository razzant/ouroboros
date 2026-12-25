import assert from 'node:assert/strict';
import test from 'node:test';

import { keyHeadChip, keyRefusalBannerHtml } from '../modules/connection_server_check.js';
import { routePreferencesPresentation } from '../modules/costs.js';
import { connectionSettingsPath, createModelWaitController } from '../modules/model_wait.js';
import { connectionRowFacts, keyHeads } from '../modules/settings_connections.js';
import { escapeHtmlAttr } from '../modules/utils.js';
import { domDouble } from './dom_double.js';
import { overlaid } from './helpers/overlay_page.js';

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

    const { doc, el } = domDouble();
    const opened = [];
    const timelineEl = el();
    const root = el('div', {}, timelineEl);
    const record = { root, timelineEl, finished: true };
    const ctrl = createModelWaitController({
        doc, getRecord: () => record,
        openSettings: (path) => { opened.push(path); },
    });
    try {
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
        assert.equal(host.getAttribute('aria-label'), 'Connection refusal');
        assert.equal(host.querySelector('[data-wait-refusal-status]').textContent, 'Refusing · HTTP 404');
        const btn = host.querySelector('[data-terminal-refusal-settings]');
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
        assert.equal(host.querySelector('[data-terminal-refusal-settings]'), null);
        assert.equal(host.querySelector('[data-wait-refusal-status]').textContent, 'Refusing · HTTP 402');
        assert.equal(host.querySelector('[data-wait-refusal-managed]').textContent, 'Managed by your organization — contact your administrator.');
    } finally {
        ctrl.destroy();
    }
});

test('an address, a provider\'s words and a key\'s route are never asked of the translator; the facts beside them are', () => {
    const refused = { status_code: 402, words: 'Quill has no credit', failing_since: '2026-12-09T10:00:00Z', count: 2,
        model: 'openrouter@quill::vendor/quill-1', upstream: [['Quill Cloud', 400]] };
    const address = 'https://quill.private.test/v1';
    const settings = { OPENAI_BASE_URL: address, OPENAI_API_KEY: 'sk-***', _meta: { connections: [{ id: 'openai-compatible', kind: 'openai-compatible',
        name: '', builtin: true, enabled: true, configured: true, source: 'settings' }] } };
    const { page, asked } = overlaid(() => [
        ...[{ usedBy: ['Main'], legacyAddress: address, refusalEpisode: refused }, { usedBy: ['Light'], refusalEpisode: { ...refused, words: 'Settings' } }, {}]
            .map((facts) => connectionRowFacts({ configured: true, ...facts }).meta),
        keyHeads(settings).keys[0].meta,
    ].map((line) => `<p>${escapeHtmlAttr(line)}</p>`).join('') + keyRefusalBannerHtml(refused));
    const [first, second] = page.querySelectorAll('p').map((line) => line.textContent);
    assert.equal(first, `Quill has no credit · Legacy OpenAI Base URL ${address} with the OpenAI API key · change the address in Settings → Accounts and keys · used by Main`);
    assert.equal(second, 'Settings · Enabled · used by Light', 'a provider may answer with a word the page knows');
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Legacy OpenAI Base URL {address} with the OpenAI API key · change the address in Settings → Accounts and keys', 'used by Main', 'used by Light',
        'Enabled', 'Legacy address {address}', 'Route: {model}', 'Upstream attempts: {attempts}', 'Refusals in this episode: {n}',
        'Last requests refused (HTTP {n}). {words}. Clears automatically on the next accepted request or key update.']) assert.ok(asked.includes(key), `${key} is asked for`);
    assert.ok(asked.some((key) => key.endsWith('not used by any role')), 'a line with nobody\'s words is asked for as before');
});
