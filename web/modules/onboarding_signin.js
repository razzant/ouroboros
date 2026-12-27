// The sign-in step of first-run setup: the person's own accounts, a provider's key, a server or a model on this computer.
// What is there first, in the order the draft always read it (a key, a plan, a local model), thinks for Ouroboros.
import { apiClient, fetchJson } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { localModelDiagnostic, localModelStatusWords } from './local_model_status.js';
import { ENGINE_WAIT_REASON, accessRowState, agentsStepHtml, createAgentsStep, mainSourceReason } from './onboarding_agents_step.js';
import { createKeyChecks, providerFieldHtml } from './onboarding_key_check.js';
import { planName } from './onboarding_way.js';
import { KIMI } from './kimi_code_preset.js';
import { apiConnections, apiProviderLabel, configuredApiProviders, isLocalFilesystemSource } from './route_editor_primitives.js';
import { catalogReadState, summarizeReadErrors } from './settings_catalog.js';
import { connectionRows, createConnectionsEditor } from './settings_connections.js';
import { checkerFieldsNote, checkerReads } from './settings_policy.js';
import { PROVIDER_CARDS, providerSettingsCard } from './settings_provider_cards.js';
import { bindSecretInputs } from './settings_secrets.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const LOCAL_FIELDS = [
    ['local-source', 'localSource', 'Model Source', 'unsloth/Qwen3.5-9B-GGUF or /absolute/path/model.gguf', 'Use either a HuggingFace repo ID or a local absolute GGUF path.', 'field field-full'],
    ['local-filename', 'localFilename', 'GGUF Filename', 'Qwen3.5-9B-Q4_K_M.gguf', 'Required only for HuggingFace repo IDs. Leave empty when the source is a direct filesystem path.', 'field field-full'],
    ['local-context', 'localContextLength', 'Context Length', '', '', 'field', 'number', '2048', '1'],
    ['local-gpu-layers', 'localGpuLayers', 'GPU Layers', '', '-1: every layer on the GPU when the runtime finds one. 0: the processor only.', 'field', 'number', '', '1'],
    ['local-chat-format', 'localChatFormat', 'Chat Format', 'Leave empty for auto-detect', '', 'field field-full'],
];

export function createSigninStep(env) {
    const { bootstrap, contract, state, initial, saved, root, keyChoices, discovery, draft: draftSettings } = env;
    const PROVIDER_FIELDS = contract.providerFields || [];
    const PROVIDER_PROFILES = contract.providerProfiles || {};
    const LOCAL_ROUTING_MODES = contract.localRoutingModes || [];
    const LOCAL_PRESETS = bootstrap.localPresets || {};
    const LOCAL_RUNTIME_CONTROLS = Boolean(bootstrap.supportsLocalRuntimeControls);
    const compatibleCard = PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible');
    // The built-in compatible key's consent is a field of the draft beside its address (the setup contract's `providerFields`).
    const consentState = PROVIDER_FIELDS.find((entry) => entry.settingKey === compatibleCard.consent?.settingKey)?.stateKey;
    const trim = (value) => String(value || '').trim();
    const el = (id) => document.getElementById(id);
    Object.assign(state, { localSourceOpen: Boolean(initial.localSource), localStatusText: tx('Status: Offline'), localDiagnostic: '',
        localStatusTone: 'muted', localTestResult: '', localTestTone: 'muted', localTestRuntime: '', localRuntimeReady: false,
        moreProvidersOpen: PROVIDER_FIELDS.some((field) => field.group === 'more' && field.inputType === 'password'
            && !field.settingKey.startsWith('OPENAI_COMPATIBLE_') && Boolean(initial[field.stateKey])) });
    let destroyed = false;
    let connectionsEditor = null;
    let localStatusTimer = null;
    let localStatusSequence = 0;  // a Start's or Stop's generation: a read begun before either, or answered after the reply of one it began in, never shows
    let localStatusReads = 0, localStatusShown = 0;  // every status read's number, and the newest shown: an older one never
    let localRefused = null;  // a Start's 412: its pip line, for the first status read begun after it (`updateLocalStatus`)
    let localChanges = 0;
    function beginLocalChange() { localChanges += 1; localStatusSequence += 1; }
    function endLocalChange() { localChanges -= 1; if (!localChanges && !destroyed) void updateLocalStatus(); }
    const agents = createAgentsStep({ ...env.agentsOptions,
        onChange(connected, models) { env.agentsOptions.onChange(connected, models); follow(); } });
    // What each provider said of a key typed here, under its field; only a refused key holds a way forward.
    const keyChecks = createKeyChecks({ root, providerFields: PROVIDER_FIELDS, saved, draft: draftSettings,
        elsewhere: initial.ownAddressKinds, changed: () => { if (!destroyed) env.sync(); } });
    const hasLocalModel = () => trim(state.localSource).length > 0;
    const hasApiAccess = () => configuredApiProviders(draftSettings(), PROVIDER_PROFILES).length > 0;

    // Who is there to think: the first key, else a connected plan the engine serves models for, else the local model.
    let followed = '';
    function there() {
        const [key] = configuredApiProviders(draftSettings(), PROVIDER_PROFILES);
        if (key) return { kind: key.id.startsWith('openai-compatible') ? 'server' : 'key', source: key.id, name: apiProviderLabel(key.id, PROVIDER_PROFILES) };
        const harness = state.modelsConnected[0];
        const { sources } = env.facts();
        const plan = harness && (sources.find((source) => source.credentialHarness === harness) || { id: harness });
        if (plan) return { kind: 'subscription', source: plan.id, name: planName(plan.id, sources) };
        return hasLocalModel() ? { kind: 'local', source: 'local', name: trim(state.localFilename) || trim(state.localSource) } : null;
    }
    const nameOf = (way) => (way ? `${way.kind}:${way.source}` : '');
    function follow() {
        const way = there(), next = nameOf(way);
        if (next === followed) return;
        followed = next;
        if (env.fresh || state.way || !env.thinking()) void env.think(way);
    }
    followed = nameOf(there());

    // "group" comes from the shared setup contract: "more" fields live in the collapsed "More options" disclosure,
    // the rest in the always-visible access grid, the compatible servers' fields in their own card; all stay mounted.
    function providerFields(more) {
        return PROVIDER_FIELDS.filter((field) => (field.group === 'more') === more && !field.settingKey.startsWith('OPENAI_COMPATIBLE_') && !keyChoices.owns(field));
    }

    // "Configured" stands for access that answered or was saved: a key typed here counts once its provider took it.
    const provenApi = (settings = draftSettings()) => configuredApiProviders(settings, PROVIDER_PROFILES)
        .map(({ id }) => id).filter((id) => keyChecks.stands(id)).join();

    // Any typed value holds the section open; its badge needs a credential that makes an enabled connection ready,
    // which a region or plan next to no key does not.
    function moreProvidersConfigured() {
        const draft = draftSettings();
        return provenApi(draft) !== provenApi({ ...draft, ...Object.fromEntries(providerFields(true).map((field) => [field.settingKey, ''])) });
    }


    function applyPresetSelection(presetId) {
        state.localPreset = presetId;
        state.localSourceOpen = Boolean(presetId);
        if (!presetId) {
            state.localSource = '';
            state.localFilename = '';
            state.localContextLength = 80000;
            state.localGpuLayers = -1;
            state.localChatFormat = '';
            state.localRoutingMode = 'cloud';
            return;
        }
        if (presetId === 'custom') {
            if (!trim(state.localSource)) {
                state.localSource = '';
                state.localFilename = '';
            }
            return;
        }
        const preset = LOCAL_PRESETS[presetId];
        if (!preset) return;
        state.localSource = preset.source;
        state.localFilename = preset.filename;
        state.localContextLength = preset.contextLength;
        state.localChatFormat = preset.chatFormat || '';
        if (activeProviderProfile() === 'local') {
            state.localRoutingMode = 'all';
        } else if (state.localRoutingMode === 'cloud') {
            state.localRoutingMode = 'fallback';
        }
    }

    function detectLocalPresetSelection() {
        const source = trim(state.localSource);
        const filename = trim(state.localFilename);
        if (!source && !filename) return '';
        for (const [presetId, preset] of Object.entries(LOCAL_PRESETS)) {
            if (source === trim(preset.source) && filename === trim(preset.filename)) return presetId;
        }
        return 'custom';
    }

    // Our slots take the profile's defaults on the key the draft's proposals name, Main's own once the owner set it.

    function activeProviderProfile() { return env.facts().profile; }

    function hold() {
        const connectionError = connectionsEditor?.validate()[0];
        if (connectionError) return connectionError.message;
        const refusedKey = keyChecks.refusal();
        if (refusedKey) return refusedKey;
        const localSource = trim(state.localSource);
        const { subscription, sources } = env.facts();
        if (!hasApiAccess() && !localSource && !subscription && !env.thinking()) {
            return mainSourceReason(state.agentsConnected, sources,
                { models: state.modelsConnected, snapshot: agents.snapshot, catalogKnown: agents.catalogKnown, recovering: agents.recovering });
        }
        if (trim(state.minimaxRegion) && !['global_en', 'cn_zh'].includes(trim(state.minimaxRegion).toLowerCase())) {
            return 'MiniMax Region must be global_en or cn_zh.';
        }
        if (localSource && localSource.includes('/') && !isLocalFilesystemSource(localSource) && !trim(state.localFilename)) return 'Local HuggingFace sources need a GGUF filename.';
        if (localSource && (!Number.isInteger(Number(state.localContextLength)) || Number(state.localContextLength) <= 0)) {
            return 'Local context length must be a positive integer.';
        }
        if (localSource && !Number.isInteger(Number(state.localGpuLayers))) return 'Local GPU layers must be an integer.';
        return '';
    }

    function renderLocalStatus() {
        const statusEl = document.getElementById('wizard-local-status');
        const stopButton = document.getElementById('wizard-local-stop');
        const testButton = document.getElementById('wizard-local-test');
        const resultEl = document.getElementById('wizard-local-test-result');
        const diagnostic = document.getElementById('wizard-local-diagnostics');
        const raw = diagnostic && document.getElementById('wizard-local-diagnostic-text');
        if (diagnostic) diagnostic.hidden = !state.localDiagnostic;
        if (raw && raw.textContent !== state.localDiagnostic) raw.textContent = state.localDiagnostic || '';
        if (statusEl) {
            statusEl.textContent = state.localStatusText || 'Status: Offline';
            statusEl.dataset.tone = state.localStatusTone || 'muted';
        }
        if (stopButton) stopButton.disabled = !state.localRuntimeRunning;  // loading or ready: Stop ends either
        if (testButton) testButton.disabled = !state.localRuntimeReady;
        if (resultEl) {
            resultEl.hidden = !state.localTestResult;
            resultEl.dataset.tone = state.localTestTone || 'muted';
            resultEl.textContent = state.localTestResult || '';
        }
    }

    function setLocalTestResult(text, tone = 'muted', runtime = '') {
        state.localTestResult = text || '';
        state.localTestTone = tone;
        state.localTestRuntime = text ? runtime : '';
        renderLocalStatus();
    }

    async function updateLocalStatus() {
        if (!LOCAL_RUNTIME_CONTROLS) return;
        const mine = ++localStatusReads, stops = localStatusSequence;
        // Shown when no Start or Stop began after the read and no newer read's answer is on screen: a slow answer still lands.
        const shows = () => {
            if (destroyed || stops !== localStatusSequence || mine < localStatusShown) return false;
            localStatusShown = mine;
            return true;
        };
        try {
            const data = await fetchJson('/api/local-model/status', { cache: 'no-store' });
            if (!shows()) return;
            const isReady = data.status === 'ready';
            const words = localModelStatusWords(data, { setup: true });
            state.localRuntimeReady = isReady;
            state.localRuntimeRunning = isReady || data.status === 'loading' || data.runtime_status === 'installing'
                || !!data.pending_start || data.stoppable === true;  // still its own, also a process a Stop could not end
            state.localStatusText = fmt('Status: {state}', { state: words.text });
            state.localStatusTone = words.tone === 'danger' ? 'error' : words.tone;
            state.localDiagnostic = localModelDiagnostic(data);
            // The first read begun after a Start's 412 shows its pip line, only while that read still says what the 412 said.
            if (localRefused && mine > localRefused.after) {
                if (localRefused.hint && data.runtime_status === 'missing' && data.runtime_install === 'offered'
                    && !data.runtime_check_error) {
                    Object.assign(state, { localTestResult: localRefused.hint, localTestTone: 'error', localTestRuntime: 'missing' });
                }
                localRefused = null;
            }
            // The pip line stands while the runtime is missing, its install offered and its check answered (else Start checks).
            if (state.localTestRuntime && (state.localTestRuntime !== data.runtime_status || data.runtime_install !== 'offered'
                || data.runtime_check_error)) {
                state.localTestResult = state.localTestRuntime = '';
            }
            renderLocalStatus();
        } catch (error) {
            if (!shows()) return;
            state.localRuntimeReady = state.localRuntimeRunning = false;
            state.localStatusText = fmt('Status unavailable: {reason}', { reason: error.message });
            state.localDiagnostic = '';
            state.localStatusTone = 'error';
            renderLocalStatus();
        }
    }

    function readLocalModelBody() {
        return {
            source: trim(state.localSource),
            filename: trim(state.localFilename),
            port: saved.LOCAL_MODEL_PORT,
            n_gpu_layers: Number.isNaN(parseInt(state.localGpuLayers, 10)) ? -1 : parseInt(state.localGpuLayers, 10),
            n_ctx: parseInt(state.localContextLength, 10) || 80000,
            chat_format: trim(state.localChatFormat),
        };
    }

    function startLocalStatusPolling() {
        if (!LOCAL_RUNTIME_CONTROLS || localStatusTimer !== null) return;
        updateLocalStatus();
        localStatusTimer = setInterval(updateLocalStatus, 3000);
    }

    function renderLocalControls() {
        if (!LOCAL_RUNTIME_CONTROLS) return '';
        return `
            <div class="wizard-runtime-strip">
                <button type="button" class="btn btn-ghost" id="wizard-local-start">Start local runtime</button>
                <button type="button" class="btn btn-ghost" id="wizard-local-stop" disabled>Stop</button>
                <button type="button" class="btn btn-ghost" id="wizard-local-test" disabled>Test tool calling</button>
                <span id="wizard-local-status" class="wizard-runtime-status" data-i18n-skip role="status">Status: Offline</span>
            </div>
            <details class="ui-disclosure" id="wizard-local-diagnostics" hidden><summary>Details</summary>
                <pre class="ui-result-details" id="wizard-local-diagnostic-text"></pre></details>
            <div id="wizard-local-test-result" class="wizard-test-result" data-i18n-skip role="status"></div>
        `;
    }

        const providerKeyField = (field) => providerFieldHtml(field, { value: state[field.stateKey], choices: keyChoices.html(field.settingKey),
            fixed: checkerFieldsNote(checkerReads(bootstrap.deployment, field.settingKey) ? [field.label] : []) });

        function localInputField([id, stateKey, label, placeholder, note, className, type = 'text', min = '', step = '']) {
            const clear = ['local-source', 'local-filename', 'local-chat-format'].includes(id)
                ? `<button class="field-clear" data-clear="${id}" type="button" aria-label="Clear ${label}">Clear</button>`
                : '';
            return `
                <div class="${className} ui-field">
                    <div class="field-label-row"><label for="${id}">${label}</label>${clear}</div>
                    <input id="${id}" class="ui-control" type="${type}" ${note ? `aria-describedby="${id}-help"` : ''} ${min ? `min="${min}"` : ''} ${step ? `step="${step}"` : ''} placeholder="${placeholder}" value="${escapeHtml(state[stateKey])}">
                    ${note ? `<div id="${id}-help" class="field-note ui-field-help">${note}</div>` : ''}
                </div>
            `;
        }

        // The provider fields, compatible servers and local model inside Accounts' API disclosure.
        function renderProvidersStep() {
        const localPreset = trim(state.localPreset);
        const localSourceOpen = state.localSourceOpen || hasLocalModel();
        const moreFields = providerFields(true);
        const moreProvidersOpen = state.moreProvidersOpen || moreFields.some((field) => trim(state[field.stateKey]));
        return `
                <div class="field-grid">
                    ${providerFields(false).map(providerKeyField).join('')}
                </div>
            <div data-settings-panel="providers">
                ${providerSettingsCard({ ...compatibleCard, title: 'Custom OpenAI-compatible servers', presets: [KIMI],
                    open: Boolean(state.compatibleBaseUrl || state.legacyCompatibleBaseUrl || state.connections?.length) })}
            </div>
            <details class="wizard-collapse" data-collapse="more-providers" ${moreProvidersOpen ? 'open' : ''}>
                <summary>
                    <span>More options</span>
                    <span id="wizard-more-providers-badge" class="selection-badge">${moreProvidersConfigured() ? 'Configured' : 'Optional'}</span>
                </summary>
                <div class="wizard-collapse-body">
                    <div class="field-grid">
                        ${moreFields.map(providerKeyField).join('')}
                    </div>
                </div>
            </details>
            <details class="wizard-collapse" data-collapse="local-model" ${localSourceOpen ? 'open' : ''}>
                <summary>
                    <span>Local model settings</span>
                    <span id="wizard-local-model-badge" class="selection-badge">${hasLocalModel() ? 'Configured' : 'Optional'}</span>
                </summary>
                <div class="wizard-collapse-body">
                    <div class="field-grid">
                        <div class="field ui-field">
                            <div class="field-label-row">
                                <label for="local-preset">Preset</label>
                                <button class="field-clear" data-clear="local-preset" type="button" aria-label="Clear local preset">Clear</button>
                            </div>
                                <select id="local-preset" class="ui-control" aria-describedby="local-preset-help">
                                    <option value="" ${localPreset === '' ? 'selected' : ''}>None</option>
                                    ${Object.entries(LOCAL_PRESETS).map(([id, preset]) => `<option value="${escapeHtml(id)}" ${localPreset === id ? 'selected' : ''}>${escapeHtml(preset.label)}</option>`).join('')}
                                    <option value="custom" ${localPreset === 'custom' ? 'selected' : ''}>Custom source</option>
                                </select>
                            <div id="local-preset-help" class="field-note ui-field-help">Most people can ignore this. Open it only if you want local GGUF routing.</div>
                        </div>
                        <div class="field ui-field">
                                <div class="field-label-row"><label id="local-routing-label">Local routing</label></div>
                                <div class="selection-row" role="group" aria-labelledby="local-routing-label" aria-describedby="local-routing-help">
                                    ${LOCAL_ROUTING_MODES.map((mode) => `<button class="selection-pill ${state.localRoutingMode === mode.value ? 'active' : ''}" data-local-mode="${escapeHtml(mode.value)}" aria-pressed="${state.localRoutingMode === mode.value}" type="button">${escapeHtml(mode.buttonLabel || mode.label)}</button>`).join('')}
                                </div>
                                <div id="local-routing-help" class="field-note ui-field-help">Ignored unless a local model source is configured below.</div>
                            </div>
                            ${LOCAL_FIELDS.map(localInputField).join('')}
                        </div>
                    ${renderLocalControls()}
                </div>
            </details>
        `;
    }

    function html() {
        const { agents: read, ...facts } = env.facts();
        return `
            <h2 class="step-title">${escapeHtml((contract.steps || []).find((step) => step.id === 'accounts')?.title || 'Sign in')}</h2>
            ${agentsStepHtml()}
            <div id="onboarding-access-row" class="wizard-access-row" hidden>
                <div id="onboarding-access-note" class="wizard-inline-note" role="status" hidden></div>
                <button id="onboarding-access-retry" class="btn btn-default" type="button" hidden>Retry model discovery</button>
            </div>
            <details class="wizard-collapse" data-collapse="api-access" ${state.apiAccessOpen || facts.api || facts.local ? 'open' : ''}>
                <summary><span>API keys and local models</span><span class="selection-badge">${provenApi() || facts.local ? 'Configured' : 'Optional'}</span></summary>
                <div class="wizard-collapse-body">${renderProvidersStep()}</div>
            </details>`;
    }

        function bindClearButtons() {
            const clearActions = Object.fromEntries(PROVIDER_FIELDS.map((field) => [
                field.id,
                () => { state[field.stateKey] = ''; },
            ]));
            Object.assign(clearActions, {
                'local-preset': () => {
                    state.localPreset = '';
                    state.localSource = '';
                state.localFilename = '';
                state.localRoutingMode = 'cloud';
                state.localSourceOpen = false;
            },
            'local-source': () => {
                state.localSource = '';
                state.localPreset = detectLocalPresetSelection();
            },
            'local-filename': () => {
                state.localFilename = '';
                state.localPreset = detectLocalPresetSelection();
                },
                'local-chat-format': () => { state.localChatFormat = ''; },
                            });
        root.querySelectorAll('[data-clear]').forEach((button) => {
            button.addEventListener('click', () => {
                const target = button.getAttribute('data-clear');
                if (clearActions[target]) clearActions[target]();
                state.error = '';
                env.edited();
                env.repaint();
            });
        });
    }

    function bindStateInput(id, key, after) {
        const input = document.getElementById(id);
        input?.addEventListener('input', () => {
            state[key] = input.value;
            after?.();
            env.edited();
        });
    }

    function bindChoices(attribute, stateKey) {
        const buttons = root.querySelectorAll(`[${attribute}]`);
        buttons.forEach((button) => button.addEventListener('click', () => {
            state[stateKey] = button.getAttribute(attribute);
            buttons.forEach((choice) => {
                const selected = choice.getAttribute(attribute) === state[stateKey];
                choice.classList.toggle('active', selected);
                choice.setAttribute('aria-pressed', String(selected));
            });
            env.edited();  // its sync says again what a tick means under the mode just chosen
        }));
    }


    function bindProvidersStep() {
        keyChoices.bind(root);
        const panel = root.querySelector('[data-settings-panel="providers"]');
        if (panel) {
            const mountedConnections = JSON.stringify(state.connections || []);
            const mountedConsent = consentState ? state[consentState] || '' : '';
            const changed = () => {
                // collect() is a mount-relative patch; undo must restore that baseline too.
                state.connections = connectionsEditor?.collect().OUROBOROS_CONNECTIONS ?? JSON.parse(mountedConnections);
                for (const field of compatibleCard.fields) {
                    const input = panel.querySelector(`#${field.id}`);
                    const stateKey = PROVIDER_FIELDS.find((entry) => entry.settingKey === field.settingKey)?.stateKey;
                    if (input && stateKey) state[stateKey] = input.value;
                }
                // A consent edit names the address shown; none leaves the draft as it was mounted (like the rows above).
                if (consentState) state[consentState] = connectionsEditor?.consent(compatibleCard.kind) ?? mountedConsent;
                env.edited();
            };
            connectionsEditor = createConnectionsEditor({ root, onChange: changed, test: (draft) => apiClient.providerTest({
                ...draft, connections_if_unchanged: draft.connection ? initial.connections_if_unchanged : undefined,
            }) });
            for (const field of compatibleCard.fields) {
                const input = panel.querySelector(`#${field.id}`);
                input.value = draftSettings()[field.settingKey] || '';
                const stateKey = PROVIDER_FIELDS.find((entry) => entry.settingKey === field.settingKey)?.stateKey;
                input.dataset.appliedValue = initial[stateKey] || '';
            }
            // The card's own fields first, as Settings does: load() binds each row it mounts.
            bindSecretInputs(panel);
            connectionsEditor.load({ ...draftSettings(), _meta: { policy_state: { deployment: bootstrap.deployment } } }, { modelSlots: contract.modelSlots || [], saved: initial.connections || [], launchBacked: initial.launchBackedConnections || [] });
            // Show and Test use edited values locally rather than look up an unsaved row's key.
            panel.querySelectorAll('[data-connection-row][data-uid]').forEach((row) => {
                const saved = connectionRows(initial.connections).find((entry) => entry.kind === row.dataset.kind && entry.name === row.dataset.name);
                row.querySelectorAll('[data-connection-field]').forEach((input) => {
                    input.dataset.appliedValue = saved?.[input.dataset.connectionField] || '';
                });
            });
            // Back shows draft consent; Test sends only its changes against the saved projection in settings keys.
            connectionsEditor.rebaseConsent(saved);
        }
        const localPreset = document.getElementById('local-preset');

        PROVIDER_FIELDS.forEach(({ id, stateKey }) => bindStateInput(id, stateKey));
        if (localPreset) localPreset.addEventListener('change', () => {
            applyPresetSelection(localPreset.value);
            state.error = '';
            env.edited();
            env.repaint();
        });
        // The local inputs are LOCAL_FIELDS' own; a typed Source or Filename names its preset again.
        const followPreset = () => { state.localPreset = detectLocalPresetSelection(); if (localPreset) localPreset.value = state.localPreset || ''; };
        const after = { localFilename: followPreset, localSource: () => {
            followPreset();
            state.localSourceOpen = true;
            if (trim(state.localSource) && activeProviderProfile() === 'local' && trim(state.localRoutingMode) === 'cloud') {
                state.localRoutingMode = 'all';
            }
        } };
        LOCAL_FIELDS.forEach(([id, key]) => bindStateInput(id, key, after[key]));
        bindChoices('data-local-mode', 'localRoutingMode');
        if (LOCAL_RUNTIME_CONTROLS) {
            startLocalStatusPolling();
            document.getElementById('wizard-local-start')?.addEventListener('click', async () => {
                const body = readLocalModelBody();
                if (!body.source) {
                    state.error = 'Enter a local model source before starting the local runtime.';
                    env.repaint();
                    return;
                }
                beginLocalChange();
                setLocalTestResult('', 'muted');
                localRefused = null;
                try {
                    const resp = await fetch('/api/local-model/start', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(body),
                    });
                    const data = await resp.json().catch(() => ({}));
                    if (resp.status === 412 && data.error === 'runtime_missing') {
                        // The next status read tells it, a pip line only where this server may run pip and its check answered.
                        localRefused = { hint: data.hint || '', after: localStatusReads };
                    } else if (data.error) {
                        setLocalTestResult(fmt('Start failed: {reason}', { reason: data.error }), 'error');
                    }
                } catch (error) {
                    setLocalTestResult(fmt('Start failed: {reason}', { reason: error.message }), 'error');
                } finally {
                    localStatusSequence += 1;  // a read begun while the server started it answers for the state before
                    endLocalChange();  // the last change to end reads the status
                }
            });
            document.getElementById('wizard-local-stop')?.addEventListener('click', async () => {
                beginLocalChange();  // a read begun before the press answers for the state before it
                localRefused = null;  // Stop clears the result line: a 412's pip line not yet shown stays unshown
                try {
                    await fetchJson('/api/local-model/stop', { method: 'POST' });
                    localStatusSequence += 1;  // and one begun while the server stopped it
                    setLocalTestResult('', 'muted');
                } catch (error) {
                    localStatusSequence += 1;
                    setLocalTestResult(fmt('Stop failed: {reason}', { reason: error.message }), 'error');
                } finally {
                    endLocalChange();
                }
            });
            document.getElementById('wizard-local-test')?.addEventListener('click', async () => {
                setLocalTestResult(tx('Running tests...'), 'muted');
                try {
                    const result = await fetchJson('/api/local-model/test', { method: 'POST' });
                    const lines = [];
                    lines.push(`${result.chat_ok ? '✓' : '✗'} ${tx('Basic chat')}${result.tokens_per_sec ? fmt(' ({speed} tok/s)', { speed: result.tokens_per_sec }) : ''}`);
                    lines.push(`${result.tool_call_ok ? '✓' : '✗'} ${tx('Tool calling')}`);
                    if (result.details && !result.success) lines.push(result.details);
                    setLocalTestResult(lines.join('\n'), result.success ? 'ok' : 'warn');
                } catch (error) {
                    setLocalTestResult(fmt('Test failed: {reason}', { reason: error.message }), 'error');
                }
            });
        }
        env.sync();
    }

    function mount() {
        root.querySelectorAll('[data-collapse]').forEach((details) => {
            const key = { 'api-access': 'apiAccessOpen', 'more-providers': 'moreProvidersOpen', 'local-model': 'localSourceOpen' }[details.dataset.collapse];
            if (key) details.addEventListener('toggle', () => { state[key] = details.open; });
        });
        bindClearButtons();
        bindProvidersStep();
        renderLocalStatus();
        el('onboarding-access-retry')?.addEventListener('click', () => {
            void Promise.allSettled([agents.refreshStatus(), discovery.sources({ force: true }), agents.refreshSubagentsPreview({ force: true })]);
        });
        agents.mount();
    }

    function sync() {
        const { sources, sourceRead } = env.facts();
        const facts = { connected: state.agentsConnected, models: state.modelsConnected, sources, read: catalogReadState(sourceRead),
            checking: discovery.pending, readErrors: summarizeReadErrors(sourceRead.errors), previewError: agents.previewError, continueBlocked: Boolean(hold()) };
        const access = accessRowState({ ...facts, configured: hasApiAccess() || hasLocalModel(), proven: Boolean(provenApi()) || hasLocalModel() });
        const note = el('onboarding-access-note');
        if (note) Object.assign(note, { textContent: access.note, hidden: !access.note });
        const retry = el('onboarding-access-retry');
        if (retry) Object.assign(retry, { hidden: access.retryHidden });
        const optional = root.querySelector('[data-collapse="api-access"] > summary .selection-badge');
        if (optional) Object.assign(optional, { textContent: access.badge, hidden: !access.badge });
        for (const [id, set] of [['wizard-more-providers-badge', moreProvidersConfigured()], ['wizard-local-model-badge', hasLocalModel()]]) {
            Object.assign(el(id) || {}, { textContent: set ? 'Configured' : 'Optional' });
        }
        const row = el('onboarding-access-row');
        if (row) row.hidden = Boolean(note?.hidden && retry?.hidden);
        keyChecks.paint();
    }

    return {
        agents, html, mount, sync, hold,
        leave() { connectionsEditor?.destroy(); connectionsEditor = null; keyChecks.release(); },
        edited() { keyChecks.release(); connectionsEditor?.refresh(draftSettings()); follow(); },
        waits: (then) => keyChecks.holds(then),
        waiting: () => keyChecks.waiting,
        keySaid: (key) => keyChecks.said(key),
        rail: () => env.thinking()?.name || '',
        destroy() { destroyed = true; clearInterval(localStatusTimer); },
    };
}
