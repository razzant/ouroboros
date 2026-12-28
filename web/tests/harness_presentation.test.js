import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { familyLabel } from '../modules/claudexor_status_store.js';
import { accountGroups } from '../modules/harness_accounts.js';
import { createLoginCardController, loginCardHtml } from '../modules/harness_login_cards.js';
import {
    GENERIC_HARNESS_MARK,
    HARNESS_MARKS,
    META_PART_SEPARATOR,
    identityPartsHtml,
    executorIdentityMarkup,
    formatCoordinatorProvenance,
    harnessAccountIdentityMarkup,
    harnessIdentityMarkup,
    harnessPresentation,
    joinMetaParts,
    planLabel,
    sourcePresentation,
    failureSentence,
    saidMetaParts,
} from '../modules/harness_presentation.js';
import { executorModelText } from '../modules/executor_card_facts.js';
import { fmt } from '../modules/i18n.js';
import { RUSSIAN, overlaid } from './helpers/overlay_page.js';
import {
    ROUTE_KIND_AGENT_SESSION,
    ROUTE_KIND_API_MODEL,
    serializeRouteSpec,
} from '../modules/route_editor_primitives.js';
import { availableSubagentRowMarkup } from '../modules/subagents_settings.js';

const OFFICIAL_PATH_SHA256 = Object.freeze({
    codex: '0ca6f41e3579cc59746a5b6b92b558f403bdc28ebf08f42be7943ce282700e1c',
    claude: '0442033dcc3824e52ffb0a07849c46becbeeacd75d1287f9081c00510e3bbf84',
    cursor: '85eaa79be69a55d712a4843bf8d65a217d0e5b648177c8e5f2ad67fe9a46d9ad',
    opencode: 'f4f11e1603a4a49ca387925840ed9ebb4505786d6db512225205e076e54b4676',
    // Google's one-colour Antigravity mark (antigravity-icon__one-color.svg), path bytes as published.
    agy: 'cbc9e89e57b6ec9d4a155a53e84b722edc8f4ffcf9e33f6765bbd04cbca77422',
});

test('official Claudexor vector geometry stays exact', () => {
    assert.deepEqual(Object.keys(HARNESS_MARKS), ['codex', 'claude', 'cursor', 'opencode', 'agy']);
    assert.equal(HARNESS_MARKS.codex.viewBox, '0 0 256 260');
    assert.equal(HARNESS_MARKS.agy.viewBox, '0 0 180 180');
    for (const id of ['claude', 'cursor', 'opencode']) {
        assert.equal(HARNESS_MARKS[id].viewBox, '0 0 24 24');
    }
    for (const [id, expected] of Object.entries(OFFICIAL_PATH_SHA256)) {
        assert.equal(createHash('sha256').update(HARNESS_MARKS[id].path).digest('hex'), expected);
    }
});

test('identity markup is local, monochrome, decorative, and text-always', () => {
    const html = harnessIdentityMarkup('claude');
    assert.match(html, /<svg\b[^>]*fill="currentColor"/);
    assert.match(html, /aria-hidden="true"/);
    assert.match(html, /focusable="false"/);
    assert.match(html, /<span class="harness-identity-label">Claude Code<\/span>/);
    assert.doesNotMatch(html, /(?:https?:|data:|url\()/i);
});

test('named account identity reuses the mark and escapes its visible profile', () => {
    const html = harnessAccountIdentityMarkup('codex', {
        label: 'Codex Live', profile: 'work<&"',
    });
    assert.match(html, /data-harness-identity="codex"/);
    assert.match(html, />Codex Live<\/span><\/span> \(work&lt;&amp;&quot;\)$/);
});

test('the app and setup share the mark and long-label contract from the one sheet both load first', () => {
    const css = readFileSync(new URL('../ui.css', import.meta.url), 'utf8');
    assert.match(css, /\.harness-identity\s*\{[^}]*display:\s*inline-flex;/s);
    assert.match(css, /\.harness-identity\s*\{[^}]*gap:\s*var\(--space-1\);/s);
    assert.match(css, /\.harness-identity-mark\s*\{[^}]*flex:\s*0 0 1em;/s);
    assert.match(css, /\.harness-identity-mark\s*\{[^}]*fill:\s*currentColor;/s);
    assert.match(css, /\.harness-identity-label\s*\{[^}]*overflow-wrap:\s*anywhere;/s);
    assert.match(css, /\.available-subagent-route-identity-wrap\s*\{[^}]*min-width:\s*0;/s);
    // No page sheet draws a copy that could drift from it (tests/test_design_system_css_static.py holds the general rule).
    for (const page of ['../style.css', '../onboarding.css']) {
        const sheet = readFileSync(new URL(page, import.meta.url), 'utf8');
        assert.doesNotMatch(sheet, /^\.(?:harness-identity(?:-mark|-label)?|available-subagent-route-identity-wrap)\s*\{/m, page);
    }
});

test('Antigravity has its own mark; an unknown identity the generic vector with readable escaped text', () => {
    const agy = harnessPresentation('agy');
    const future = harnessPresentation('future<&"');
    assert.deepEqual([agy.label, agy.generic, agy.known, agy.path], ['Antigravity', false, true, HARNESS_MARKS.agy.path]);
    // The same model on two programs is two marks; an API key stays the neutral channel.
    assert.notEqual(harnessPresentation('claude').path, agy.path);
    assert.match(harnessIdentityMarkup('agy'), /data-harness-identity="agy"[^]*viewBox="0 0 180 180"[^]*>Antigravity<\/span>/);
    assert.equal(harnessPresentation('api').path, GENERIC_HARNESS_MARK.path);
    assert.equal(future.label, 'future<&"');
    assert.equal(future.known, false);
    assert.equal(future.path, GENERIC_HARNESS_MARK.path);

    const html = harnessIdentityMarkup('future<&"');
    assert.match(html, /future&lt;&amp;&quot;/);
    assert.doesNotMatch(html, /future<&"/);
});

test('direct API is a neutral channel presentation, never a harness identity', () => {
    const api = harnessPresentation('api_model');
    assert.deepEqual({ kind: api.kind, harnessId: api.harnessId, label: api.label }, {
        kind: 'channel', harnessId: null, label: 'API',
    });
    const html = harnessIdentityMarkup('api_model');
    assert.match(html, /data-presentation-kind="channel"/);
    assert.match(html, />API<\/span>/);
    const native = harnessPresentation('native', { label: 'API · native tool rounds' });
    assert.deepEqual({ kind: native.kind, harnessId: native.harnessId, label: native.label }, {
        kind: 'channel', harnessId: null, label: 'API · native tool rounds',
    });
});

test('a saved subscription source has one visual answer: the record\'s, else its own exact mark entry', () => {
    // A held descriptor is the record: its label is authoritative and its binding names the program whose mark
    // presents the source — an explicitly empty one names none, and an unbound source keeps its id as its name.
    const bound = sourcePresentation('codex', [{ id: 'codex', label: 'Codex Live', credentialHarness: 'codex' }]);
    assert.deepEqual([bound.label, bound.path, bound.generic], ['Codex Live', HARNESS_MARKS.codex.path, false]);
    const unbound = sourcePresentation('claude', [{ id: 'claude', credentialHarness: '' }]);
    assert.deepEqual([unbound.label, unbound.path, unbound.generic], ['claude', GENERIC_HARNESS_MARK.path, true]);
    // No descriptor held (not read, late, or a read that no longer lists this saved source): the source keeps its
    // own exact mark entry's name and vector; any other id the neutral mark beside its own name.
    for (const sources of [[], undefined, [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }]]) {
        const claude = sourcePresentation('claude', sources);
        assert.deepEqual([claude.label, claude.path, claude.known], ['Claude Code', HARNESS_MARKS.claude.path, true],
            'the saved source stays recognizable beside whatever the read lists');
        const future = sourcePresentation('future', sources);
        assert.deepEqual([future.label, future.path, future.generic], ['future', GENERIC_HARNESS_MARK.path, true]);
    }
    // The exact key is the whole rule: a case variant or a reserved channel word is a spelling, not a record. It keeps
    // its own name and the neutral vector, and claims no program, so a consumer drawing the mark from `harnessId`
    // (model_source_mark.ownSourceMark) cannot re-resolve it into one; a prototype property gains no mark either.
    assert.equal(sourcePresentation('claude', []).harnessId, 'claude');
    for (const id of ['CLAUDE', 'Claude', 'native', 'toString', 'constructor']) {
        const shown = sourcePresentation(id, []);
        assert.deepEqual([shown.label, shown.path, shown.generic, shown.harnessId],
            [id, GENERIC_HARNESS_MARK.path, true, ''], `${id} stays itself, unbranded`);
    }
    // A bound record with no label of its own keeps the program's own name; one binding another program wears it.
    assert.equal(sourcePresentation('opaque', [{ id: 'opaque', credentialHarness: 'agy' }]).label, 'Antigravity');
    assert.equal(sourcePresentation('claude', [{ id: 'claude', label: 'Claude Code', credentialHarness: 'codex' }]).path,
        HARNESS_MARKS.codex.path);
});

test('Chat renders the executor evidence chip through the shared identity SSOT', () => {
    const chatSource = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8');
    const activitySource = readFileSync(new URL('../modules/chat_activity.js', import.meta.url), 'utf8');
    const logSource = readFileSync(new URL('../modules/executor_card_facts.js', import.meta.url), 'utf8');  // executorChip
    assert.match(chatSource, /renderLiveCardMeta/);
    assert.match(activitySource, /const chip = record\.executorChip;/);
    assert.match(activitySource, /executorIdentityMarkup\(chip, \{ model: fact, face \}\)/);
    const identitySource = readFileSync(new URL('../modules/harness_presentation.js', import.meta.url), 'utf8');
    assert.match(identitySource, /harnessIdentityMarkup\(chip\.harness/);
    assert.match(logSource, /harnessPresentation\(harness\)\.label/);
    assert.doesNotMatch(logSource, /HARNESS_CHIP_(?:ICON|NAME)/);
    assert.doesNotMatch(chatSource, /record\.executorChip\.icon/);
});

test('live daemon display names override catalog fallbacks without changing the mark', () => {
    const payload = { harnesses: [{ id: 'claude', display_name: 'Claude Code CLI' }] };
    assert.equal(familyLabel('claude', payload, { catalogKnown: true }), 'Claude Code CLI');
    const presentation = harnessPresentation('claude', {
        label: familyLabel('claude', payload, { catalogKnown: true }),
    });
    assert.equal(presentation.label, 'Claude Code CLI');
    assert.equal(presentation.path, HARNESS_MARKS.claude.path);
});

test('Agents and login surfaces use the shared identity markup with visible labels', () => {
    // Settings puts the provider's identity on its list head and page title; the account card is simply Accounts.
    const group = accountGroups({ harnesses: [{ id: 'codex', display_name: 'Codex Live' }] }, { catalogKnown: true })[0];
    assert.equal(group.label, 'Codex Live');
    assert.equal(harnessPresentation(group.harness).path, HARNESS_MARKS.codex.path);

    const loginHtml = loginCardHtml({
        harness: 'cursor', familyLabel: 'Cursor Live', profile: '',
        envelope: null, error: 'offline', verdict: null,
    });
    assert.match(loginHtml, /data-harness-identity="cursor"/);
    assert.match(loginHtml, />Cursor Live<\/span>/);
});

test('an active login identity trusts only a currently proven catalog label', async () => {
    let catalogKnown = false;
    let snapshot = { harnesses: [{ id: 'codex', display_name: 'Stale daemon label' }] };
    const store = {
        get catalogKnown() { return catalogKnown; },
        get snapshot() { return snapshot; },
        holdPolling: () => () => {},
    };
    const host = {
        innerHTML: '', contains: () => false, querySelector: () => null,
        querySelectorAll: () => [],
    };
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async () => ({ ok: false, status: 503, json: async () => ({ error: 'offline' }) }),
    });
    await ctl.start('codex', '');
    assert.match(host.innerHTML, />Codex<\/span>/);
    assert.doesNotMatch(host.innerHTML, /Stale daemon label/);

    snapshot = { harnesses: [{ id: 'codex', display_name: 'Codex Live' }] };
    catalogKnown = true;
    ctl.render();
    assert.match(host.innerHTML, />Codex Live<\/span>/);

    catalogKnown = false;
    ctl.render();
    assert.match(host.innerHTML, />Codex<\/span>/);
    assert.doesNotMatch(host.innerHTML, /Codex Live/);
    ctl.detach();
});

test('configured subagent marks surround native text controls without changing saved bytes', () => {
    const sessionRow = {
        subagent_id: 'builder', name: 'Builder', recommended_use: 'Implement changes.',
        route: {
            kind: ROUTE_KIND_AGENT_SESSION,
            target_id: 'codex=gpt-5.6-sol-high',
            credential_profile_id: 'work',
        },
    };
    const before = JSON.stringify(sessionRow);
    const state = {
        catalogKnown: true, accountsKnown: true, quotaKnown: true, statusError: '',
        snapshot: {
            harnesses: [{
                id: 'codex', display_name: 'Codex Live', status: 'ok', enabled: true,
                models: [{ id: 'gpt-5.6-sol-high' }],
            }],
            profiles: { profiles: [{
                profile: { harness_id: 'codex', profile_id: 'work', enabled: true },
                status: { verification: 'passed' },
            }] },
            quota: [],
        },
    };
    const html = availableSubagentRowMarkup(sessionRow, state);
    assert.match(html, /data-harness-identity="codex"/);
    // The chip names the source: the agent, not the channel (decision 4A).
    assert.match(html, />Codex Live · agent<\/span>/);
    assert.match(html, /<select[^>]*data-subagent-field="route"/);
    assert.equal(JSON.stringify(sessionRow), before);
    assert.deepEqual(serializeRouteSpec(sessionRow.route, {
        apiKind: ROUTE_KIND_API_MODEL,
        credentialField: 'credential_profile_id',
    }), sessionRow.route);

    const apiRow = {
        ...sessionRow,
        route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai/gpt-5.6-sol' },
    };
    const apiHtml = availableSubagentRowMarkup(apiRow, {
        ...state, snapshot: { harnesses: [], profiles: {}, quota: [] },
    });
    assert.match(apiHtml, /data-presentation-kind="channel"/);
    assert.match(apiHtml, /aria-label="API model for Subagent 1"/);
});

test('a subagent row offers its account under the name the Accounts tab gives it', () => {
    // The real consumer of the pin index. A unified engine's migrated default
    // login carries its login email as the registry display name, so a select
    // that named the row `codex-default` alone read as a missing account beside
    // an Accounts tab listing the email. The stored id rides the label and
    // stays the option value — it is what pins the route.
    const row = {
        subagent_id: 'builder', name: 'Builder', recommended_use: 'Implement changes.',
        route: {
            kind: ROUTE_KIND_AGENT_SESSION,
            target_id: 'codex=gpt-5.6-sol-high',
            credential_profile_id: 'codex-default',
        },
    };
    const html = availableSubagentRowMarkup(row, {
        catalogKnown: true, accountsKnown: true, quotaKnown: true, statusError: '',
        snapshot: {
            harnesses: [{
                id: 'codex', display_name: 'Codex Live', status: 'ok', enabled: true,
                models: [{ id: 'gpt-5.6-sol-high' }],
            }],
            profiles: { profiles: [{
                profile: {
                    harness_id: 'codex', profile_id: 'codex-default', enabled: true,
                    display_name: 'native@example.com',
                },
                status: { verification: 'passed' },
                identity: { email: 'native@example.com' },
            }] },
            quota: [],
        },
    });
    const option = html.match(/<option value="codex-default"[^>]*>([^<]*)<\/option>/);
    assert.ok(option, 'the pinned account is offered');
    // The field is labelled Account, so the option names the account alone.
    assert.equal(option[1], 'native@example.com · codex-default (pinned)');
});

test('configured identity ignores stale daemon labels until the catalog read is proven', () => {
    const row = {
        subagent_id: 'builder', recommended_use: 'Implement changes.',
        route: {
            kind: ROUTE_KIND_AGENT_SESSION,
            target_id: 'codex=gpt-5.6-sol-high',
            credential_profile_id: '',
        },
    };
    const snapshot = {
        harnesses: [{
            id: 'codex', display_name: 'Stale daemon label',
            models: [{ id: 'gpt-5.6-sol-high' }],
        }],
        profiles: { harnessAccounts: [], profiles: [] },
        quota: [],
    };
    const gapHtml = availableSubagentRowMarkup(row, {
        catalogKnown: false, accountsKnown: false, quotaKnown: false,
        statusError: '', snapshot,
    });
    assert.match(gapHtml, />Codex · agent<\/span>/);
    assert.doesNotMatch(gapHtml, /Stale daemon label/);

    const provenHtml = availableSubagentRowMarkup(row, {
        catalogKnown: true, accountsKnown: false, quotaKnown: false,
        statusError: '', snapshot,
    });
    assert.match(provenHtml, />Stale daemon label · agent<\/span>/);
});

test('Chat, Logs and the subagent catalog consume the same mark owner', () => {
    const modules = ['chat_activity.js', 'logs.js', 'subagents_settings.js'];  // setup names every account in words alone
    for (const name of modules) {
        const source = readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8');
        assert.match(source, name === 'chat_activity.js' ? /executorIdentityMarkup/ : /harnessIdentityMarkup/, `${name} bypasses harness presentation SSOT`);
    }
    const chip = readFileSync(new URL('../modules/executor_card_facts.js', import.meta.url), 'utf8');  // executorChip
    assert.match(chip, /harnessPresentation/);
    for (const name of ['log_events.js', 'executor_card_facts.js']) {
        const events = readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8');
        assert.doesNotMatch(events, /HARNESS_CHIP_(?:ICON|NAME)/, name);
        assert.doesNotMatch(events, /['"](?:◇|✳|▸|◆)['"]/, name);
    }
});

test('#516 the card meta line separates its parts with real text, not a CSS gap', (t) => {
    // The source identity: a static word is chrome the overlay may translate, the owner's name is
    // authored, and each separator is one skipped element — never a bare dot looked up as a key.
    assert.equal(identityPartsHtml([{ kind: 'static', text: 'API' }, { kind: 'authored', text: 'OpenRouter' }]),
        `<span>API</span><span class="harness-identity-sep" data-i18n-skip>${META_PART_SEPARATOR}</span><span data-i18n-authored>OpenRouter</span>`);
    assert.equal(identityPartsHtml([{ kind: 'authored', text: 'Antigravity' }, { kind: 'static', text: 'model' }]),
        `<span data-i18n-authored>Antigravity</span><span class="harness-identity-sep" data-i18n-skip>${META_PART_SEPARATOR}</span><span>model</span>`);
    assert.equal(identityPartsHtml([]), '');
    // The browser's text serializer, as utils.escapeHtmlText reads it back.
    const priorDocument = globalThis.document;
    globalThis.document = { createElement: () => ({ set textContent(value) {
        this.innerHTML = String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
    } }) };
    t.after(() => { globalThis.document = priorDocument; });
    const chip = { harness: 'claudexor', label: 'Claudexor', title: 'route', settledRunModel: 'opus' };
    const markup = executorIdentityMarkup(chip, { model: executorModelText(chip) });
    // The chip and the executor's own model are two parts of one line, and the
    // boundary between them carries the separator itself — a copied line and a
    // screen reader get it, which a flex gap never provided. The chip's detail
    // sentence (#360 A) is the `Executor` row of the card's details, so the line
    // never reflows when the card opens; the coordinating model is a details row too.
    assert.equal([...markup.matchAll(/ · /g)].length, 1);
    assert.match(markup, /<\/span><\/span> · <span class="chat-live-meta-text">opus<\/span>$/);
    assert.doesNotMatch(markup, /executor-detail|Coordinator|Agent model|sonnet/);
    // The chip's title stays escaped attribute text; a model is text-mode escaped, so the line round-trips.
    assert.match(executorIdentityMarkup({ harness: 'codex', label: 'Codex', title: '<b>x</b> & "y"' }),
        /title="&lt;b&gt;x&lt;\/b&gt; &amp; &quot;y&quot;"/);
    assert.match(executorIdentityMarkup({ harness: 'codex', label: 'Codex' }, { model: 'a "quoted" <id>' }),
        /<span class="chat-live-meta-text">a "quoted" &lt;id&gt;<\/span>$/);
    // A missing part takes its separator with it: no leading or doubled dots, and no chip, no block.
    assert.doesNotMatch(executorIdentityMarkup({ harness: 'codex', label: 'Codex' }), / · /);
    assert.equal(executorIdentityMarkup(null, { model: 'sonnet' }), '');
    assert.equal(joinMetaParts(['a', '', 'b']), `a${META_PART_SEPARATOR}b`);
    assert.equal(META_PART_SEPARATOR, ' · ');

    // The renderer joins the executor block with the rest through the meta line's one joiner (each separator
    // rides inside the part before it), instead of concatenating it onto the first fact.
    const activitySource = readFileSync(new URL('../modules/chat_activity.js', import.meta.url), 'utf8');
    const start = activitySource.indexOf('export function renderLiveCardMeta');
    const end = activitySource.indexOf('export function ensureLiveActionsEl', start);
    assert.ok(start >= 0 && end > start);
    const renderer = activitySource.slice(start, end);
    assert.match(renderer, /metaLineHtml\(\[\s*chip \? executorIdentityMarkup\(/);
    assert.doesNotMatch(renderer, /\.join\(' · '\)/);
    // The visual-only spacing that stood in for the separator is gone.
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    const chipRule = css.slice(css.indexOf('.chat-live-executor-chip {'), css.indexOf('.chat-live-executor-chip {') + 400);
    assert.doesNotMatch(chipRule, /margin-right/);

    // S2: Coordinator provenance comes from the recorded snapshot only (inherited / chosen by the
    // delegator (<row>) / parent's fallback); a bare role or model records nothing. The chip line
    // never carries it: it is the Coordinator row of the card details (chat_activity.renderLiveCardMeta).
    assert.equal(formatCoordinatorProvenance('inherited'), 'inherited');
    assert.equal(formatCoordinatorProvenance({ parent_cognitive_route: {
        model: 'sonnet', chosen_by: 'delegator', supervisor_subagent_id: 'claude=sonnet' } }),
    'chosen by the delegator (claude=sonnet)');
    assert.equal(formatCoordinatorProvenance({ parent_cognitive_route: {
        model: 'sonnet', source_role: 'fallback', chosen_by: 'parent_fallback' } }), "parent's fallback");
    assert.equal(formatCoordinatorProvenance({ parent_cognitive_route: { model: 'sonnet', source_role: 'fallback' } }), '');
    assert.doesNotMatch(executorIdentityMarkup(chip, { model: 'sonnet' }), /Coordinator|inherited|fallback/);
});

// A single confirmed settled model can own the line; a progress report keeps its source.
test('the executor model fact keeps observed, requested and unknown apart', () => {
    assert.equal(executorModelText(null), '');
    assert.equal(executorModelText({ harness: 'claude', settledRunModel: 'claude-opus-5-5[1m]' }), 'claude-opus-5-5[1m]');
    const report = (model, source) => ({ harness: 'cursor', observation: { model, model_source: source } });
    assert.equal(executorModelText(report('cursor-grok-4.6-xhigh-fast', 'observed')), 'cursor-grok-4.6-xhigh-fast');
    assert.equal(executorModelText(report('cursor-grok-4.6-xhigh-fast', 'requested')), 'requested cursor-grok-4.6-xhigh-fast');
    assert.equal(executorModelText(report('cursor-grok', 'inferred')), '', 'an unconfirmed source names no model');
    assert.equal(executorModelText(report('', 'observed')), '');
    assert.equal(executorModelText(report('openai/gpt-6', 'observed')), 'gpt-6', 'the shared compactor only drops a provider prefix');
    assert.equal(executorModelText({ harness: 'codex', label: 'Codex' }), '', 'a dispatch alone proves no model');
});

test('a vendor plan id is said in the owner words; an id the table does not know stays itself', () => {
    assert.equal(planLabel('claude_max'), 'Max');
    assert.equal(planLabel('promax'), 'Pro Max');
    assert.equal(planLabel('prolite'), 'Pro Lite');
    assert.equal(planLabel('self_serve_business_usage_based'), 'Business usage-based');
    assert.equal(planLabel(' Team '), 'Team');
    assert.equal(planLabel('future_plan_x'), 'future_plan_x', 'never a guessed name');
    assert.equal(planLabel(''), '');
    // A program id without a brand mark still reads as a name (U106).
    assert.equal(harnessPresentation('copilot').label, 'GitHub Copilot');
});

test('a line that names a thing among the page\'s words asks for the words one by one and never for the name', () => {
    assert.equal(saidMetaParts(['Local', { raw: 'quill  .gguf' }, '', undefined, 'Auto rotation']), 'Local · quill  .gguf · Auto rotation', 'a name keeps its spaces');
    assert.deepEqual([saidMetaParts(['Local']), saidMetaParts([{ raw: 'quill.gguf' }]), saidMetaParts([])], ['Local', 'quill.gguf', '']);
    const { page, asked } = overlaid(() => [saidMetaParts(['Local', { raw: 'Settings' }, 'Auto rotation']), saidMetaParts([{ raw: 'quill' }, { raw: 'Quill box' }]), saidMetaParts(['It stopped.', { raw: 'quill: exit 1' }], ' ')]
        .map((line) => `<p>${line}</p>`).join(''));
    assert.deepEqual(page.querySelectorAll('p').map((line) => line.textContent), ['Local · Settings · Auto rotation', 'quill · Quill box', 'It stopped. quill: exit 1']);
    assert.deepEqual(asked, ['Local', 'Auto rotation', 'It stopped.']);
});

test('a failure quoted in a phrase says the page\'s own reason in the interface\'s language and the server\'s as it came', () => {
    const server = Object.assign(new Error('409'), { status: 409, body: { error: 'quill refused it' } });
    assert.deepEqual([failureSentence(new TypeError('x')), failureSentence(server)], ["Couldn't reach Ouroboros.", 'Quill refused it.']);
    const { page, asked, server: said } = overlaid(() => [new TypeError('x'), server].map((error) => `<p>${fmt('Not read: {reason}', { reason: failureSentence(error) })}</p>`).join(''),
        { ...RUSSIAN, entries: { "Couldn't reach Ouroboros.": { text: 'Ouroboros не отвечает.' } } });
    assert.deepEqual(page.querySelectorAll('p').map((line) => line.textContent), ['Not read: Ouroboros не отвечает.', 'Not read: Quill refused it.']);
    assert.deepEqual([asked, said], [['Not read: {reason}'], ['Quill refused it.']], 'whose words they are goes with them');
});
