// The first-run Summary (owner 2026-11-23, after the side-by-side: both screens as proposed): the choices that shape
// the first hour lead, one row each in the rail's order, and every assignment Start saves waits behind one disclosure.
// The rows are built from the real setup contract and the subscription fixture the wizard walks use; the wizard's own
// walks (onboarding_wizard_render.test.js) prove the same rows reach the page and the completion request.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { createConsciousnessStep } from '../modules/onboarding_consciousness.js';
import { onboardingSettingsDraft } from '../modules/onboarding_agents_step.js';
import { startSeat } from '../modules/agent_computer_field.js';
import { createSummaryStep } from '../modules/onboarding_summary.js';
import { overlaid } from './helpers/overlay_page.js';

const BOOTSTRAP = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));
const SUBSCRIPTION = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
const SOURCES = SUBSCRIPTION.catalog.model_sources;
const CODEX = 'claudexor::codex=gpt-test';
const CODEX_WAIT = 'In Auto, Ouroboros tries accounts with subscription quota for the same model first. Where supported, it can then use available Codex credits for that model with your permission. If no account can run the model, it waits for the reset.';
const ACCESS = Object.fromEntries(BOOTSTRAP.contract.runtimeModes.map((mode) => [mode.value, mode.label]));
const PACKET = { enabled: true, items: [{ subagent_id: 'packet', review_eligible: true, delivery: 'packet',
    route: { kind: 'api_model', target_id: 'openai/gpt-5.6-sol' } }] };

const seatsOf = (catalog, computers) => new Map((catalog?.items || []).map((row) => [row.subagent_id, startSeat(row, computers)]));

/** A Summary over a draft: by default a fresh Codex-only setup (no API key), as Review & start reaches it. */
function summaryOf(draft = {}, read = {}, { offer = BOOTSTRAP.consciousnessOffer, local = [], computers, answered = {} } = {}) {
    const state = { agentsConnected: ['codex'], runtimeMode: 'advanced', modelAccounts: {}, modelContextWindows: {},
        mainModel: CODEX, lightModel: CODEX, totalBudget: 10, perTaskCostUsd: 5, ...draft };
    const reads = () => {
        const held = { api: false, subscription: true, local: false, profile: 'openrouter', connected: SOURCES, sources: SOURCES,
            draft: onboardingSettingsDraft({ state, providerFields: BOOTSTRAP.contract.providerFields, modelSlots: BOOTSTRAP.contract.modelSlots }),
            catalog: SUBSCRIPTION.preview.available_subagents, agents: { snapshot: null, catalogKnown: false }, mainBinding: 'main-now',
            ...read };
        return { ...held, agents: { ...held.agents, seats: seatsOf(held.catalog, computers) } };  // as the wizard reads them from the editor
    };
    const step = createSummaryStep({ contract: BOOTSTRAP.contract, state, consciousness: createConsciousnessStep(offer),
        localSlot: (slot) => local.includes(slot), accessLabel: (mode) => ACCESS[mode] || 'Advanced',
        keyWords: (key) => (key === 'openaiKey' ? ['Responses'] : []), keySaid: (key) => answered[key] || '', reads });
    return { step, state };
}

/** One part's rows as `[label, value]`, from the host that holds them; `null` when the page has no such part. */
function rows(html, part) {
    const body = html.match(new RegExp(`data-summary-part="${part}">((?:<div class="summary-kv">[\\s\\S]*?</div>)*)</div>`))?.[1];
    return body === undefined ? null : [...body.matchAll(/<strong>([^<]*)<\/strong><span(?: data-i18n-authored)?>([^<]*)<\/span>/g)].map(([, label, value]) => [label, value]);
}
const labels = (list) => list.map(([label]) => label);

test('the choices lead in the rail\'s order, then the Skills row and the limits; every assignment waits behind one closed disclosure', () => {
    const html = summaryOf().step.html();
    assert.deepEqual(rows(html, 'choices'), [['Connected access', 'Codex subscription · no API key'], ['Main model', 'Codex · gpt-test'],
        ['Access level', 'Advanced'], ['Consciousness', 'On · Also on its own']]);
    assert.deepEqual(rows(html, 'limits'), [['When quota runs out', CODEX_WAIT]]);
    const assignments = rows(html, 'assignments');
    assert.deepEqual(labels(assignments), ['Main', 'Light', 'Safety Supervisor', 'Vision', 'Consciousness model', 'Fallback', 'Agents', 'Reviewers'],
        'every role Start saves, then the agents and the reviewers');
    assert.deepEqual(assignments[0], ['Main', 'Codex · gpt-test · Auto rotation · Processing: Route default (inherited)'], 'Main whole');
    assert.equal(assignments[2][1], 'Uses Light · Codex · gpt-test · Auto rotation · Processing: Route default (inherited)');
    assert.equal(assignments[7][1], 'codex=gpt-test · Computer: This computer · Auto rotation · Effort: Auto · Processing: Route default (inherited)');
    // The parts stand in that order in one card: the Skills row (the starter list's own) between the choices and the
    // limits, the disclosure last, closed, with a summary a keyboard reaches and a screen reader names.
    assert.match(html, /<div class="summary-card">\s*<div class="summary-card-rows" data-summary-part="choices">[\s\S]*<\/div>\s*<div data-starter-skills="row"><\/div>\s*<div class="summary-card-rows" data-summary-part="limits">[\s\S]*<details class="ui-disclosure summary-assignments" data-summary-assignments>\s*<summary>Models, agents and reviewers<\/summary>/);
    assert.match(html, /<\/details>\s*<\/div>[\s\S]*?<div class="form-section" data-i18n-settings/, 'then the Language control');
});

test('the step says Start begins the first conversation only where a first state is still to come', () => {
    const first = summaryOf().step.html();
    const lead = BOOTSTRAP.consciousnessOffer.words.summaryLead;
    assert.match(lead, /begins your first conversation/);
    assert.ok(first.includes(`<p class="step-copy">${lead.replace(/'/g, '&#39;')}</p>`), first.match(/<p class="step-copy">[^<]*/)?.[0]);
    const summaryStep = BOOTSTRAP.contract.steps.find((step) => step.id === 'summary');
    for (const offer of [{ ...BOOTSTRAP.consciousnessOffer, offered: false }, null]) {
        const later = summaryOf({}, {}, { offer }).step.html();  // a state exists (or an older host): no promise, no row
        assert.ok(later.includes(`<p class="step-copy">${summaryStep.copy}</p>`));
        assert.doesNotMatch(later, /first conversation/);
        assert.equal(labels(rows(later, 'choices')).includes('Consciousness'), false);
    }
});

test('Main among the choices names its source, its model and a pinned account; its whole row keeps the rest', () => {
    const pinned = summaryOf({ modelAccounts: { main: 'work' }, modelContextWindows: { main: 200000 } }).step.html();
    assert.deepEqual(rows(pinned, 'choices')[1], ['Main model', 'Codex · gpt-test · Account: work']);
    assert.deepEqual(rows(pinned, 'assignments')[0],
        ['Main', 'Codex · gpt-test · Account: work · Processing: Route default (inherited) · 200,000 tokens, set by you']);
    // An API Main, with its key: the connection rows say the key, the limits say the money.
    const api = summaryOf({ mainModel: 'google/gemini-3.8-flash', lightModel: '', openaiKey: 'sk-test-not-a-secret', openrouterKey: 'sk-or-test' },
        { api: true, subscription: false, profile: 'openrouter' }).step.html();
    assert.deepEqual(rows(api, 'choices').slice(0, 4), [['Connected access', 'OpenRouter'], ['OpenAI', 'configured · Responses'],
        ['OpenRouter', 'configured'], ['Main model', 'OpenRouter · google/gemini-3.8-flash']]);
    assert.deepEqual(rows(api, 'limits'), [['Total API budget', '$10.00'], ['Per-task API cap', '$5.00']]);
    // A key its provider did not take is not "configured": the row says what was heard, beside what the key would use.
    const unproven = summaryOf({ mainModel: 'zai::glm-5.3', zaiKey: 'zai-test', zaiPlan: 'coding', openaiKey: 'sk-test', anthropicKey: 'sk-ant-test' },
        { api: true, subscription: false }, { answered: { zaiKey: 'This key has no credits', openaiKey: 'Could not reach OpenAI' } }).step.html();
    assert.deepEqual(rows(unproven, 'choices').slice(1, 4), [['Anthropic', 'configured'], ['Z.ai (GLM)', 'This key has no credits · coding plan'],
        ['OpenAI', 'Could not reach OpenAI · Responses']]);
    // GigaChat has one row, for the way of signing in that is active; a user without a password is none.
    const gigachat = { mainModel: 'gigachat::GigaChat-3-Ultra', gigachatUser: 'user' };
    for (const [typed, said] of [[{}, null], [{ gigachatPassword: 'x' }, 'No access'], [{ gigachatPassword: 'x', gigachatCredentials: 'y' }, 'This key has no credits']]) {
        const html = summaryOf({ ...gigachat, ...typed }, { api: true, subscription: false },
            { answered: { gigachatPassword: 'No access', gigachatCredentials: 'This key has no credits' } }).step.html();
        assert.deepEqual(rows(html, 'choices').filter(([label]) => label === 'GigaChat'), said ? [['GigaChat', said]] : []);
    }
    // A blank budget is said as unknown, never $0.00.
    assert.deepEqual(rows(summaryOf({ totalBudget: '' }, { api: true }).step.html(), 'limits')[0], ['Total API budget', '—']);
});

test('a repository model beside a subscription names the GGUF, not the cloud id, and does not use its quota', () => {
    const { step } = summaryOf({ localSource: 'fixture-labs/Local-GGUF', localFilename: 'quant/repository-test.gguf',
        localRoutingMode: 'all', mainModel: CODEX, lightModel: '', fallbackModel: CODEX },
        { local: true }, { local: ['main', 'light', 'consciousness', 'fallback'] });
    const html = step.html();
    assert.deepEqual(rows(html, 'choices').slice(0, 3), [['Connected access', 'Codex subscription · no API key'],
        ['Local source', 'fixture-labs/Local-GGUF / quant/repository-test.gguf'], ['Main model', 'Local · repository-test.gguf']]);
    const assignments = Object.fromEntries(rows(html, 'assignments'));
    assert.equal(assignments['Local routing'], 'All active models local');
    assert.match(assignments.Fallback, /^Local · repository-test\.gguf · Processing:/);
    assert.deepEqual(rows(html, 'limits'), [], 'no subscription serves a role and no API is set: no limit row');
    assert.match(html, /data-summary-part="limits"><\/div>/, 'an empty part is empty (its CSS takes no gap)');
});

test('every local or inherited role ignores the leftover repository filename for direct paths', () => {
    for (const source of ['/fixtures/example.gguf', '~/fixtures/example.gguf', 'W:/fixtures/example.gguf',
        String.raw`W:\fixtures\example.gguf`, String.raw`\\fixture-host\share\example.gguf`]) {
        const html = summaryOf({ agentsConnected: [], localSource: source, localFilename: 'quant/old-repo.gguf',
            localRoutingMode: 'all', mainModel: '', lightModel: '' }, { local: true, subscription: false, profile: 'local' },
        { local: ['main', 'light', 'consciousness', 'fallback'] }).step.html();
        assert.deepEqual(rows(html, 'choices').slice(0, 3), [['Connected access', 'Local-first'],
            ['Local source', source], ['Main model', 'Local · example.gguf']]);
        const assignments = Object.fromEntries(rows(html, 'assignments'));
        assert.match(assignments.Main, /^Local · example\.gguf/);
        for (const role of ['Light', 'Vision', 'Consciousness model']) assert.match(assignments[role], /^Uses Main · Local · example\.gguf/);
        assert.match(assignments['Safety Supervisor'], /^Uses Light · Local · example\.gguf/);
        assert.equal(assignments.Fallback, 'None');
        assert.doesNotMatch(html, /old-repo\.gguf/);
    }
});

test('the built-in OpenAI key names its legacy destination even when the compatible endpoint has its own address', () => {
    const legacy = 'https://legacy.example.invalid/v1';
    for (const compatibleBaseUrl of ['', 'https://dedicated.example.invalid/v1']) {
        const html = summaryOf({ openaiKey: '[fixture-key]', compatibleApiKey: '[fixture-compatible-key]',
            legacyCompatibleBaseUrl: legacy, compatibleBaseUrl }).step.html();
        assert.equal(Object.fromEntries(rows(html, 'choices')).OpenAI, `configured for the legacy address ${legacy} · Responses`);
        assert.doesNotMatch(html, /dedicated\.example|\[fixture-(?:compatible-)?key\]/);
    }
});

test('Empty following roles inherit ordinary tier and user-set window along their effective chain while keeping account scope', () => {
    const draft = { lightModel: '', safetyModel: '',
        modelAccounts: { main: 'fixture-studio' }, modelContextWindows: { main: 200000 },
        modelProcessingPreferences: { main: 'fast' } };
    const assignments = (state) => Object.fromEntries(rows(summaryOf(state).step.html(), 'assignments'));
    const throughMain = assignments(draft);
    assert.match(throughMain['Safety Supervisor'], /^Uses Light · Codex · gpt-test · Account: fixture-studio · Processing: Fast .* · 200,000 tokens, window setting from Main$/);
    assert.match(throughMain.Light, /Auto rotation · Processing: Fast \(from Models\) · 200,000 tokens, window setting from Main/,
        'Light keeps Auto rotation while inheriting Main ordinary tier and manual window');
    assert.match(assignments({ ...draft, lightModel: CODEX })['Safety Supervisor'],
        /^Uses Light · Codex · gpt-test · Auto rotation · Processing: Route default \(inherited\)$/, 'an explicit Light cuts off Main');
    assert.match(assignments({ ...draft, modelAccounts: { ...draft.modelAccounts, safety: 'checker' } })['Safety Supervisor'],
        /Account: checker · Processing: Fast/, 'a Safety pin wins without changing the inherited tier');
});

test('a named subscription shows its computer, model and account before Start', () => {
    const main = 'claudexor@studio-server::codex=gpt-remote';
    const html = summaryOf({ mainModel: main, lightModel: '', modelAccounts: { main: 'work' } }).step.html();
    const assignments = Object.fromEntries(rows(html, 'assignments'));
    assert.equal(Object.fromEntries(rows(html, 'choices'))['Main model'], 'studio-server · Codex · gpt-remote · Account: work');
    assert.match(assignments.Light, /^Uses Main · studio-server · Codex · gpt-remote · Auto rotation/);
    assert.match(assignments['Safety Supervisor'], /^Uses Light · studio-server · Codex · gpt-remote · Account: work/);
    assert.deepEqual(rows(html, 'limits'), [['When quota runs out', 'Waits for the reset, then continues']]);
});

test('each reviewer names the computer its seat runs on and its account or Auto, as the Agents editor reads the row', () => {
    const entry = (id, route, extra = {}) => ({ subagent_id: id, review_eligible: true, route, ...extra });
    const worker = (id, pin) => entry(id, { kind: 'agent_session', target_id: 'codex=gpt-test', ...(pin ? { credential_profile_id: pin } : {}) });
    const catalog = { enabled: true, items: [worker('home', 'mac-pin'), worker('moved', 'mac-pin'), worker('auto'),
        entry('key', { kind: 'api_model', target_id: 'openai/gpt-5.6-sol' }, { effort: 'high' }),
        entry('lane', { kind: 'api_model', target_id: 'claudexor@test-box::codex=gpt-test (local)', credential_profile_id: 'mac-pin' }),
        entry('legacy', { kind: 'api_model', target_id: 'claudexor@old-box::codex=a::b', credential_profile_id: 'old-pin' })] };
    const computers = { agents: { moved: 'test-box', legacy: 'kept-box' }, new_sessions: 'other-box' };
    const tail = 'Effort: Auto · Processing: Route default (inherited)';
    assert.equal(rows(summaryOf({}, { catalog }, { computers }).step.html(), 'assignments').at(-1)[1], [
        `codex=gpt-test · Computer: This computer · Account: mac-pin · ${tail}`,  // its own pin, on this computer
        `codex=gpt-test · Computer: test-box · Auto rotation · ${tail}`,  // a pin of this computer asks Auto on another
        `codex=gpt-test · Computer: This computer · Auto rotation · ${tail}`,  // the default for new sessions seats no reviewer
        'openai/gpt-5.6-sol · Effort: high · Processing: Route default (inherited)',  // a key names no computer and no account
        `claudexor@test-box::codex=gpt-test (local) · ${tail}`,  // a local lane has neither facet, despite the head
        `claudexor::codex=a::b · Computer: kept-box · Auto rotation · ${tail}`].join('; '));
});

test('Setup summary shows the effort named by a saved Cursor context selector', () => {
    const target = 'cursor=context/1m/gemini-4-neon-xhigh';
    const catalog = { enabled: true, items: [{ subagent_id: 'cursor-1m', review_eligible: true,
        route: { kind: 'agent_session', target_id: target } }] };
    const summary = Object.fromEntries(rows(summaryOf({}, { catalog }).step.html(), 'assignments'));
    assert.match(summary.Reviewers, /cursor=context\/1m\/gemini-4-neon-xhigh .*Effort: X-High/);
    assert.doesNotMatch(summary.Reviewers, /Effort: Auto/);
});

test('the assignments open by themselves when a note starts asking to check them, and otherwise stay as the owner left them', () => {
    const owner = { open: true, isConnected: true, listener: null, addEventListener(type, fn) { if (type === 'toggle') this.listener = fn; } };
    const root = { querySelector: (selector) => (selector === '[data-summary-assignments]' ? owner : null) };
    // A packet-only pool: its warning asks to check the reviewers, so they open once, the warning under the card.
    const packet = summaryOf({}, { catalog: PACKET }).step;
    let html = packet.html();
    assert.match(html, /data-summary-assignments open>/);
    assert.match(html, /<\/details>\s*<\/div>\s*<div class="wizard-inline-note" data-tone="warn" data-review-pool-warning>Every reviewer is a Packet row/);
    packet.bind(root);
    owner.open = false;
    owner.listener();  // the owner closes them
    html = packet.html();
    assert.doesNotMatch(html, /data-summary-assignments open/, 'the same note asking again does not reopen what the owner closed');
    assert.match(html, /data-review-pool-warning/, 'the warning itself stays');
    // A recovery the owner pressed: the note says what happened and asks to check; the assignments open with it.
    const { step, state } = summaryOf();
    assert.doesNotMatch(step.html(), /data-summary-assignments open|data-recovery-note>/);
    Object.assign(state, { recoveryPrepared: true, recoveryMain: 'main-now', skipSubscriptionPresets: true });
    html = step.html();
    assert.match(html, /data-summary-assignments open>/);
    assert.match(html, /<div class="wizard-inline-note" data-recovery-note>Automatic subscription presets were skipped\. Skipping kept the assigned reviewers if there was a saved list, and otherwise chose the Main model for them\. Check the assignments/);
    assert.match(html, /data-recovery-note>[\s\S]*<div class="form-section" data-i18n-settings/, 'before the Language control');
    assert.match(rows(html, 'assignments').at(-2)[1], /automatic subscription preset skipped$/);
    state.recoveryMain = 'main-before';  // Main changed after the recovery
    assert.match(step.html(), /Main changed; reviewers keep the assignments shown above\./);
});

test('the recovery note is true of a fresh list moved onto Main and of a saved one it kept', () => {
    const fresh = { enabled: true, items: [{ subagent_id: 'reviewer', review_eligible: true, route: { kind: 'api_model', target_id: CODEX } }] };
    const kept = { enabled: true, items: [{ subagent_id: 'saved', review_eligible: true, route: { kind: 'agent_session', target_id: 'codex=gpt-saved' } }] };
    const rest = 'Check the assignments, then Start Ouroboros to save this draft. Later changes in Settings are manual.';
    for (const [catalog, reviewer] of [[fresh, CODEX], [kept, 'codex=gpt-saved']]) {
        const { step, state } = summaryOf({ recoveryPrepared: true, recoveryMain: 'main-now', skipSubscriptionPresets: true }, { catalog });
        const note = () => step.html().match(/data-recovery-note>([^<]*)</)?.[1];
        assert.ok(rows(step.html(), 'assignments').at(-1)[1].startsWith(reviewer), 'the list the note points at is the one Start saves');
        assert.match(rows(step.html(), 'assignments').at(-1)[1], /^\S+ · Computer: This computer · Auto rotation · Effort: Auto/, 'and says where each of its seats runs');
        assert.equal(note(), `Automatic subscription presets were skipped. Skipping kept the assigned reviewers if there was a saved list, and otherwise chose the Main model for them. ${rest}`);
        state.recoveryMain = 'main-before';  // Main changed after Skip agent defaults: no list of either kind moves with it
        assert.equal(note(), `Automatic subscription presets were skipped. Main changed; reviewers keep the assignments shown above. ${rest}`);
        assert.doesNotMatch(note(), /assigned to Main|again|update them/);
    }
});

test('late reads paint the live warning and its rows without re-opening a manually closed disclosure', () => {
    const read = {}, { step, state } = summaryOf({}, read);
    step.html();
    const details = { open: false }, warning = { hidden: true, textContent: '' };
    const hosts = Object.fromEntries(['choices', 'limits', 'assignments'].map((part) => [part, { innerHTML: '' }]));
    const nodes = { '[data-summary-assignments]': details, '[data-review-pool-warning]': warning,
        ...Object.fromEntries(Object.entries(hosts).map(([part, host]) => [`[data-summary-part="${part}"]`, host])) };
    const root = { querySelector: (selector) => nodes[selector] };
    read.catalog = PACKET;
    state.fallbackModel = 'openai/gpt-5.6-luna';
    step.refresh(root);
    assert.equal(details.open, true);
    assert.equal(warning.hidden, false);
    assert.match(warning.textContent, /Every reviewer is a Packet row/);
    assert.match(hosts.assignments.innerHTML, /openai\/gpt-5\.6-sol/);
    assert.match(hosts.limits.innerHTML, /When quota runs out<\/strong><span>In Auto, .* available Codex credits .* with your permission\. .*tries the Fallback models before waiting for the reset/);
    assert.match(hosts.assignments.innerHTML, /<strong>Fallback<\/strong><span>OpenRouter · openai\/gpt-5\.6-luna · Processing/);
    assert.match(hosts.choices.innerHTML, /<strong>Main model<\/strong><span>Codex · gpt-test<\/span>/);
    details.open = false;
    step.refresh(root);
    assert.equal(details.open, false);
    assert.equal(warning.hidden, false);
    delete read.catalog;
    step.refresh(root);
    assert.equal(warning.hidden, true);
    assert.equal(warning.textContent, '');
    assert.equal(details.open, false);
    details.open = true;
    step.refresh(root);
    assert.equal(details.open, true, 'a fresh read never closes a manually opened disclosure');
});

test('a Main on a Kimi Code key is named by its key and how it is paid, with no OpenRouter in the setup', () => {
    const route = 'openai-compatible@kimi-code::k3.1-pro';
    const html = summaryOf({ agentsConnected: [], mainModel: route, lightModel: '', fallbackModel: '',
        connections: [{ kind: 'openai-compatible', name: 'kimi-code', label: 'Kimi Code', profile: 'kimi-code',
            base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixture-membership-key' }] },
    { api: true, subscription: false, profile: 'openai-compatible', connected: [] }).step.html();
    const choices = Object.fromEntries(rows(html, 'choices'));
    assert.equal(choices['Main model'], 'OpenAI-compatible endpoint · Kimi Code · membership key · k3.1-pro');
    assert.equal(Object.keys(choices).some((label) => label === 'OpenRouter'), false, 'no OpenRouter key row');
    assert.match(rows(html, 'assignments')[0][1], /^OpenAI-compatible endpoint · Kimi Code · membership key · k3\.1-pro · Processing/);
});

// R4: a membership key is quota, not a bill by use. Where it is the only access the API budget rows are not asked; the
// wait is said as it is (the owner tries again after the reset), never as an automatic continuation.
test('Kimi Code alone hides the API budget and says the owner tries again; a Fallback goes first; a subscription keeps its own wording', () => {
    const route = 'openai-compatible@kimi-code::k3.1-pro';
    const kimi = { kind: 'openai-compatible', name: 'kimi-code', label: 'Kimi Code', profile: 'kimi-code',
        base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixture-membership-key' };
    const only = { api: true, subscription: false, profile: 'openai-compatible', connected: [], quota: true };
    const kimiDraft = { agentsConnected: [], mainModel: route, lightModel: '', fallbackModel: '', connections: [kimi] };
    const limits = (draft, read) => rows(summaryOf(draft, read).step.html(), 'limits');
    assert.deepEqual(limits(kimiDraft, only), [['When quota runs out', 'Waits for you to try again after the reset']]);
    assert.deepEqual(limits({ ...kimiDraft, fallbackModel: 'openrouter::fixture/owner-fallback' }, only),
        [['When quota runs out', 'Tries the Fallback, then waits for you to try again after the reset']]);
    for (const [, text] of limits(kimiDraft, only)) assert.doesNotMatch(text, /continues/, 'no automatic continuation is claimed for a membership key');
    // Kimi beside a real API key: metered, so the budget rows stay and no quota line is claimed for the paid roles.
    const mixed = { ...only, quota: false };
    assert.deepEqual(labels(limits(kimiDraft, mixed)), ['Total API budget', 'Per-task API cap', 'When quota runs out']);
    // Claude Code alone still keeps the subscription wait; no Codex credit language.
    assert.deepEqual(limits({ agentsConnected: ['claude'], mainModel: 'claudexor::claude=claude-test', lightModel: '' }, {}),
        [['When quota runs out', 'Waits for the reset, then continues']]);
    // A subscription Main and a Kimi key on the Light role: each is said as it is.
    const both = limits({ ...kimiDraft, mainModel: CODEX, lightModel: route },
        { ...only, subscription: true, connected: SOURCES, catalog: SUBSCRIPTION.preview.available_subagents });
    assert.deepEqual(both, [['When quota runs out',
        `Subscriptions: ${CODEX_WAIT.replace('In Auto', 'in Auto')} Kimi Code key: waits for you to try again after the reset`]]);
});

// A reviewer on a Kimi key, here the key's only use: named by the key and what pays, as a role on it is, and its effort
// as the Agents editor says it (the setup contract's table): what its call sends, an older pin kept in view.
test('a reviewer on a Kimi key names its plan and the effort its call sends, keeping an older pin in view', () => {
    const kimi = { kind: 'openai-compatible', name: 'kimi-code', label: 'Kimi Code', profile: 'kimi-code',
        base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixture-membership-key' };
    const entry = (id, model, extra = {}) => ({ subagent_id: id, review_eligible: true,
        route: { kind: 'api_model', target_id: `openai-compatible@kimi-code::${model}` }, ...extra });
    const catalog = { enabled: true, items: [entry('older', 'k3', { effort: 'medium' }), entry('auto', 'k3.1-pro'),
        entry('fixed', 'kimi-for-coding-highspeed'), entry('level', 'k3', { effort: 'max' }), entry('lane', 'k3 (local)', { effort: 'medium' })] };
    const plan = 'OpenAI-compatible endpoint · Kimi Code · membership key';
    const tail = 'Processing: Route default (inherited)';
    assert.equal(rows(summaryOf({ connections: [kimi] }, { catalog }).step.html(), 'assignments').at(-1)[1], [
        `${plan} · k3 · Effort: Medium (saved; sends High) · ${tail}`,
        `${plan} · k3.1-pro · Effort: Auto · ${tail}`,
        `${plan} · kimi-for-coding-highspeed · Effort: Fixed by the model · ${tail}`,
        `${plan} · k3 · Effort: Max · ${tail}`,
        `openai-compatible@kimi-code::k3 (local) · Effort: medium · ${tail}`,  // the local lane is not the key's
    ].join('; '));
});

// Before the first preview answers, or once it was refused, the list is a placeholder: no count and no "reviews alone",
// as the Access note says. A read list, empty included, is said as before; a late read repaints the rows in place.
test('a list not read yet is said in words on Summary, never as a zero', () => {
    const empty = { enabled: true, items: [] };
    const refused = 'Automatic assignments unavailable.';
    const assignments = (agents) => Object.fromEntries(rows(summaryOf({}, { catalog: empty,
        agents: { snapshot: null, catalogKnown: false, ...agents } }).step.html(), 'assignments'));
    for (const [agents, said] of [[{ loaded: false }, /being prepared/i], [{ loaded: false, previewError: refused }, /could not be prepared/i]]) {
        const { Agents, Reviewers } = assignments(agents);
        assert.match(Agents, said);
        assert.match(Reviewers, said);
        assert.doesNotMatch(`${Agents} ${Reviewers}`, /\d+ Available subagent|reviews alone/);
    }
    for (const agents of [{ loaded: true }, { loaded: true, previewError: refused }, {}]) {  // read; a later preview refused; a caller without it
        const { Agents, Reviewers } = assignments(agents);
        assert.match(Agents, /^0 Available subagents /);
        assert.match(Reviewers, /reviews alone/);
    }
    const read = { catalog: empty, agents: { snapshot: null, catalogKnown: false, loaded: false } };
    const { step } = summaryOf({}, read);
    step.html();
    const hosts = Object.fromEntries(['choices', 'limits', 'assignments'].map((part) => [part, { innerHTML: '' }]));
    const nodes = { '[data-summary-assignments]': { open: false },
        ...Object.fromEntries(Object.entries(hosts).map(([part, host]) => [`[data-summary-part="${part}"]`, host])) };
    read.agents = { ...read.agents, previewError: refused };
    step.refresh({ querySelector: (selector) => nodes[selector] });
    assert.match(hosts.assignments.innerHTML, /<strong>Reviewers<\/strong><span>Could not be prepared/);
    read.agents = { ...read.agents, loaded: true, previewError: '' };
    step.refresh({ querySelector: (selector) => nodes[selector] });
    assert.match(hosts.assignments.innerHTML, /<strong>Agents<\/strong><span>0 Available subagents /);
    assert.match(hosts.assignments.innerHTML, /<strong>Reviewers<\/strong><span>[^<]*reviews alone/);
});

test('a path, an account and a model on Summary are never asked of the translator; the words beside them are', () => {
    const { step } = summaryOf({ skillsRepoPath: 'Settings', modelAccounts: { main: 'quill@private.test' }, mainModel: 'claudexor::codex=quill-1', fallbackModel: 'openai::quill-2, openai::quill-3',
        openaiKey: 'sk-test', legacyCompatibleBaseUrl: 'https://quill.test/v1' }, { api: true });
    const { page, asked } = overlaid(() => step.html());
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    const value = (label) => page.querySelectorAll('.summary-kv').find((row) => row.querySelector('strong').textContent === label).querySelector('span').textContent;
    assert.equal(value('Skills repo'), 'Settings', 'a folder may be called Settings');
    assert.equal(value('Main model'), 'Codex · quill-1 · Account: quill@private.test');
    for (const key of ['Skills repo', 'Account: {name}', 'configured for the legacy address {address}', 'Uses Main', 'Processing: Route default (inherited)']) assert.ok(asked.includes(key), `${key} is asked for`);
});
