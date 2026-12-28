// The served wizard shares the SPA's escaping, request, login and status owners.
import { apiClient, fetchJson } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { startSurface } from './client_surface.js';
import { localModelDiagnostic, localModelStatusWords } from './local_model_status.js';
import {
    CHOOSE_ABOVE, ENGINE_WAIT_REASON, accessRowState, agentsStepHtml, mainSourceReason,
    EARLIER_SAVE_KEPT_TEXT,
    EARLIER_SAVE_OTHER_VALUES_TEXT,
    completionAttemptId,
    completionFailureNotice,
    createAgentsStep,
    followKeptFallback, heldModelPreview, keptLocalFallback, onboardingSettingsDraft,
    postCompletion, programRowsHtml, subscriptionDeclaration,
    ownChanges, readCompletionAttempt,
} from './onboarding_agents_step.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { bindLanguageSettings, saveLanguageChoice } from './settings_language.js';
import { bindScrollFade } from './scroll_fade.js';
import { installAltMenuSuppression, installDesktopShellLinkInterceptor } from './ui_helpers.js';
import { createModelRolesEditor, modelRolesHost, modelRoleMap, parseModelSource } from './model_roles.js';
import { setupTiers, tierMapKey } from './model_role_values.js';
import { ALLOW_EMPTY_REVIEW_POOL, availableSubagentsEditorHost, reviewPoolRows, reviewerTickCaption } from './subagents_settings.js';
import { MODEL_PROCESSING_PREFERENCES_KEY,
    apiConnections, configuredApiProviders, apiProviderLabel, connectionDefaults, isLocalFilesystemSource, isSubscriptionSource, setupProviderProfile,
    spendGapsWords, subscriptionSlotDefaults, fixedKeyPreset } from './route_editor_primitives.js';
import { mergeModelCatalog, catalogReadState, summarizeReadErrors } from './settings_catalog.js';
import { bindCompatibleModelLoader, createOnboardingCatalog, localCapabilityHold, setupCapabilityHold } from './onboarding_catalog.js';
import { quotedHtml } from './account_resources.js';
import { createKeyChecks, providerFieldHtml } from './onboarding_key_check.js';
import { accountRows } from './claudexor_status_store.js';
import { accountRowFacts } from './harness_accounts.js';
import { sourcePresentation } from './harness_presentation.js';
import { createStarterSkillsStep, starterDraftHasKey } from './onboarding_starter_skills.js';
import { createConsciousnessStep } from './onboarding_consciousness.js';
import { createSummaryStep, subscriptionQuotaNote } from './onboarding_summary.js';
import { connectionRows, createConnectionsEditor } from './settings_connections.js';
import { KIMI, KIMI_CODE } from './kimi_code_preset.js';
import { PROVIDER_CARDS, createFlatKeyChoices, providerSettingsCard } from './settings_provider_cards.js';
import { bindSecretInputs, resetSecretReveals } from './settings_secrets.js';
import { checkerFieldsNote, checkerReads, checkerUses, deploymentNote } from './settings_policy.js';
import { CONFIRMATION_FIELD, withRecipients } from './recipient_disclosure.js';

(() => {
        // The served wizard document needs its own menu-key binding.
        installAltMenuSuppression();
        // Shell interception makes sign-in links work inside the embedded WebView.
        // When framed, the pywebview bridge lives on the PARENT window; the
        // installer resolves it lazily and stays inert in ordinary browsers.
        installDesktopShellLinkInterceptor();
        const bootstrap = window.__OURO_ONBOARDING_BOOTSTRAP__ || {};
        const SETUP_CONTRACT = bootstrap.contract || {};
        const LOCAL_RUNTIME_CONTROLS = Boolean(bootstrap.supportsLocalRuntimeControls);
        const STEP_ORDER = bootstrap.stepOrder || (SETUP_CONTRACT.steps || []).map((step) => step.id);
        const STEP_META = Object.fromEntries((SETUP_CONTRACT.steps || []).map((step) => [step.id, step]));
        const PROVIDER_FIELDS = SETUP_CONTRACT.providerFields || [];
        const PROVIDER_PROFILES = SETUP_CONTRACT.providerProfiles || {};
        // The backend contract exports active slots only. Heavy remains a
        // bounded stored-value migration input and never enters this editor.
        const MODEL_SLOTS = SETUP_CONTRACT.modelSlots || [];
        const RUNTIME_MODES = SETUP_CONTRACT.runtimeModes || [];
        // The setup contract owns the access ladder (a deployment's ceiling included): one column per choice.
        const RUNTIME_MODE_GRID_CLASS = ['one', 'two', 'three', 'four'][Math.min(RUNTIME_MODES.length, 4) - 1] || 'four';
        const LOCAL_ROUTING_MODES = SETUP_CONTRACT.localRoutingModes || [];
        const BUDGET_FIELDS = SETUP_CONTRACT.budgetFields || [];
        const LOCAL_FIELDS = [
            ['local-source', 'localSource', 'Model Source', 'unsloth/Qwen3.5-9B-GGUF or /absolute/path/model.gguf', 'Use either a HuggingFace repo ID or a local absolute GGUF path.', 'field field-full'],
            ['local-filename', 'localFilename', 'GGUF Filename', 'Qwen3.5-9B-Q4_K_M.gguf', 'Required only for HuggingFace repo IDs. Leave empty when the source is a direct filesystem path.', 'field field-full'],
            ['local-context', 'localContextLength', 'Context Length', '', '', 'field', 'number', '2048', '1'],
            ['local-gpu-layers', 'localGpuLayers', 'GPU Layers', '', '-1: every layer on the GPU when the runtime finds one. 0: the processor only.', 'field', 'number', '', '1'],
            ['local-chat-format', 'localChatFormat', 'Chat Format', 'Leave empty for auto-detect', '', 'field field-full'],
        ];
        const MODEL_DEFAULTS = bootstrap.modelDefaults || {};
        const LOCAL_PRESETS = bootstrap.localPresets || {};
        const INITIAL_STATE = bootstrap.initialState || {};
        const root = document.getElementById('root');

    const state = Object.assign({
        currentStep: STEP_ORDER[0],
        error: '',
        saving: false,
        modelAccounts: {},
        modelContextWindows: {},
        apiAccessOpen: false,
        apiBudgetOpen: false,
        subagentsOpen: false,
        localSourceOpen: Boolean(INITIAL_STATE.localSource),
        moreProvidersOpen: PROVIDER_FIELDS.some((field) => field.group === 'more' && field.inputType === 'password'
            && !field.settingKey.startsWith('OPENAI_COMPATIBLE_') && Boolean(INITIAL_STATE[field.stateKey])),
        localStatusText: tx('Status: Offline'),
        localDiagnostic: '',
        localStatusTone: 'muted',
        localTestResult: '',
        localTestTone: 'muted',
        localTestRuntime: '',  // the runtime state a result belongs to ('missing' for the 412's pip line), '' if none
        localRuntimeReady: false,
        // Agents step: what the step OBSERVED (never a guess) and the owner's explicit
        // choices to finish without agent defaults, whole or for the programs left out.
        agentsConnected: [],
        modelsConnected: [],  // of them, the families whose account a model can use
        availableSubagents: null,
        skipSubscriptionPresets: false, leftOut: [],
        preparingRecovery: false,
        assignmentsMoved: false,  // Start was refused: saved agents or engines changed after setup read them
        // The id of the last save whose outcome is unknown (503 `settings_save_timeout`, a lost or
        // unreadable answer): "Check status" reads back exactly that attempt instead of a blind retry
        // (a second write over an unknown first). Any new explicit save replaces it; one refused before
        // writing anything hands it back. `saveAttemptDraft` is the values that attempt carried.
        saveAttempt: '',
        saveAttemptDraft: '',
        // Set once completion SUCCEEDED but the receipt says the saved runtime
        // mode needs a restart, in the one shell that cannot restart anything.
        completedRestartMode: '',
    }, INITIAL_STATE);

    // The role tiers as setup read them: Start is bound to that read (`role_tiers_if_unchanged`). Beside a kept old tier
    // the roles start from the map its reader fills after (`retainedTier.launch`); `tierChoices`: the roles the owner
    // picked a tier for since, Default too (model_role_values.setupTiers).
    // A Start refused for tiers changed since (`tiers_changed_elsewhere`) keeps this read: only a reload reads them anew.
    state.tierChoices = [];
    if (state.retainedTier) state.modelProcessingPreferences = modelRoleMap(state.retainedTier.launch);
    const tierBase = tierMapKey(state.modelProcessingPreferences);
    const keptTier = () => state.retainedTier && { ...state.retainedTier,
        chosen: [...(state.retainedTier.chosen || []), ...state.tierChoices] };
    const sentTiers = (draft) => setupTiers(ownChanges(draft, savedSettings, starts), MODEL_SLOTS, localSlot, { token: state.role_tiers_if_unchanged,
        base: tierBase, retained: state.retainedTier, chosen: state.tierChoices });
    let localStatusPollStarted = false;
    const savedSettings = { ...onboardingSettingsDraft({ state: INITIAL_STATE, providerFields: PROVIDER_FIELDS, budgetFields: BUDGET_FIELDS, trim }), LOCAL_MODEL_PORT: INITIAL_STATE.localPort };
    const starts = [];  // what each Start of this page sent: a key typed for one and taken out before the next is still cleared
    let localHold = localCapabilityHold(), localChanges = 0;
    let localStatusSequence = 0;  // a Start's or Stop's generation: a read begun before either, or answered after the reply of one it began in, never shows
    let localStatusReads = 0, localStatusShown = 0;  // every status read's number, and the newest shown: an older one never
    let localRefused = null;  // a Start's 412: its pip line, for the first status read begun after it (`updateLocalStatus`)
    let agentsStep = null;
    let modelSources = [];
    let sourceRead = {};
    let modelCatalog = {};
    let rereadRoleCatalogs = false;
    let disposed = false;
    let disposeLanguage = null;
    const stepScrollPositions = new Map();
    // What we proposed, per slot: seeded with the slots no document or operator variable sets (#2969); a slot the
    // owner edits leaves it, and only one still holding it takes a later proposal: saved values and blanks stay.
    const proposedModels = Object.fromEntries((INITIAL_STATE.automaticModels || []).map((key) => [key, INITIAL_STATE[key]]));
    const ours = (key) => key in proposedModels && state[key] === proposedModels[key];
    let followsSubscription = false;  // the service rows last took a subscription Main's defaults (followSubscriptionDefaults)
    const previewed = {};  // what a preview put into a slot: one still holding it is asked again (an updated catalog proposes anew); editing one role leaves the others eligible
    const asked = (slot) => ours(slot.stateKey) && previewed[slot.stateKey] === state[slot.stateKey];
    const mayProposeModel = (slot) => ours(slot.stateKey) && (slot.slot !== 'vision' || !localSlot('main'));
    let connectionsEditor = null;
    let footerObserver = null;
    let disposeErrorFade = null;
    let compatibleCatalogs = {};
    const compatibleCard = PROVIDER_CARDS.find((card) => card.kind === 'openai-compatible');
    // The built-in compatible key's consent is a field of the draft beside its address (the setup contract's `providerFields`).
    const consentState = PROVIDER_FIELDS.find((entry) => entry.settingKey === compatibleCard.consent?.settingKey)?.stateKey;
    const starterSkills = createStarterSkillsStep({ offered: STEP_ORDER.includes('skills'), open: () => navigateStep('skills', { restorePosition: true }),
        keyLabels: Object.fromEntries(PROVIDER_FIELDS.map((field) => [field.settingKey, field.label])),
        draftHasKey: (key) => starterDraftHasKey(key, state, PROVIDER_FIELDS, bootstrap.secretPlaceholder) });
    const waitingForPreview = 'Available subagents are still updating. Try Start again when the list is ready.';
    const unsavedChoice = `Nothing was saved. ${CHOOSE_ABOVE}`;
    const declaration = () => agentsStep?.declaration() || subscriptionDeclaration();
    const QUICK = STEP_ORDER.filter((id) => ['consciousness', 'skills', 'summary'].includes(id));  // Review & start's own steps, in order
    const consciousness = createConsciousnessStep(bootstrap.consciousnessOffer); // its position rides the one completion request
    const summary = createSummaryStep({ contract: SETUP_CONTRACT, state, consciousness, localSlot, accessLabel: runtimeModeLabel,
        keyWords: (key) => keyChoices.words(key), keySaid: (key) => keyChecks.said(key),
        reads: () => ({ api: hasApiAccess(), subscription: hasModelSubscription(), quota: quotaOnly(), local: hasLocalModel(), profile: activeProviderProfile(),
            connected: modelSources, sources: sourceRead.model_sources || [], draft: draftSettings(), catalog: catalogDraft(),
            agents: { snapshot: agentsStep?.snapshot, accountsKnown: agentsStep?.accountsKnown, catalogKnown: Boolean(agentsStep?.catalogKnown), seats: agentsStep?.seats,
                loaded: subagentsRead(), previewError: agentsStep?.previewError || '' }, tiers: keptTier() }) });
    const supportsScopes = () => SETUP_CONTRACT.scopedModelCatalogs === true;
    const discovery = createOnboardingCatalog({ draftSettings, providerFields: PROVIDER_FIELDS, supportsScopes,
        onSources(data) {
            sourceRead = mergeModelCatalog(sourceRead, data);
            adoptSources(); refreshSummary();
        },
        onFull(data) {
            adoptModelCatalog(data);
            let reread;  // the shown roles reading what this answer backs; a role's Read again settles once they have
            if (state.currentStep === 'models') reread = refreshShownCatalogs();
            else rereadRoleCatalogs = true;
            refreshSummary();
            return reread;
        },
        onReset() {
            modelRoles.resetCatalogs(); agentsStep?.resetCatalogs(); compatibleCatalogs = {};
            modelCatalog = {};
        }, changed: syncCurrentStepActionState });
    // A role's Read again asks this draft's own discovery again for what it supplied and could not read.
    const modelRoles = createModelRolesEditor({ hostId: 'onboarding-model-roles', localSlot, supportsScopes, legacyCatalog: () => modelCatalog,
        responseHold: (binding, draft) => setupCapabilityHold(binding, draft, savedSettings, localHold),
        readHostCatalog: ({ sources, catalog }) => Promise.allSettled([sources && discovery.sources({ force: true }), catalog && discovery.full()]),
        onOptionsMoved: (draft) => { state.modelAccounts = modelRoleMap(draft.OUROBOROS_MODEL_ACCOUNTS); state.modelContextWindows = modelRoleMap(draft.OUROBOROS_MODEL_CONTEXT_WINDOWS); },  // empty roles left them on the old source
        readApiCatalog: discovery.readApi, apiCatalogAllowed: discovery.allowed, onChange: (settings, { slot, route, tier } = {}) => {
        if (tier && !state.tierChoices.includes(slot)) state.tierChoices.push(slot);  // picked, Default too: no old tier fills it
        delete proposedModels[MODEL_SLOTS.find((entry) => entry.slot === slot)?.stateKey];  // edited: the owner's now
        adoptModelSettings(settings); if (route && slot === 'fallback') state.localFallbackOnly = false;  // keptLocalFallback
        if (slot === 'main') followSubscriptionDefaults();  // the untouched service rows follow the new Main at once
        markStepEdited({ refreshPreview: true });
    } });

    // A built-in key's choice (OpenAI's API) stands under its field and joins the draft (settings_provider_cards.js).
    const keyChoices = createFlatKeyChoices({ state, initial: INITIAL_STATE, providerFields: PROVIDER_FIELDS, onChange: () => markStepEdited(),
        held: (kind, key) => checkerUses(bootstrap.deployment, kind) || checkerReads(bootstrap.deployment, key) });
    function draftSettings() {
        return { ...onboardingSettingsDraft({ state, providerFields: PROVIDER_FIELDS,
            budgetFields: BUDGET_FIELDS, modelSlots: MODEL_SLOTS, trim }), ...keyChoices.draft() };
    }
    // What each provider said of a key typed here, under its field; only a refused key holds Continue.
    const keyChecks = createKeyChecks({ root, providerFields: PROVIDER_FIELDS, saved: savedSettings, draft: draftSettings,
        elsewhere: INITIAL_STATE.ownAddressKinds, changed: () => { if (!disposed) syncCurrentStepActionState(); }, settled: () => agentsStep?.accessMoved() });
    function previewDraft() {
        const draft = draftSettings(), main = MODEL_SLOTS.find((slot) => slot.slot === 'main');
        const slots = MODEL_SLOTS.filter(mayProposeModel);
        // Ask again only when the declaration will request live presets. An API/local-only read must see the held Main.
        if (declaration().subscriptionsConnected && !state.skipSubscriptionPresets && main && (!draft[main.settingKey] || asked(main)))
            slots.filter(asked).forEach((slot) => { draft[slot.settingKey] = ''; });
        return sentTiers({ ...draft, propose_models: [...slots.map((slot) => slot.settingKey), ...keptLocalFallback(state)] });
    }

    // The tiers go as Start sends them on the routes the proposals leave: filled anew from the map the roles editor holds.
    const heldPreview = (request, answer) => heldModelPreview(request, answer,
        Object.fromEntries(MODEL_SLOTS.map(({ settingKey, stateKey }) => [settingKey, trim(state[stateKey])])),
        new Set(MODEL_SLOTS.filter(mayProposeModel).map(({ settingKey }) => settingKey)), keptLocalFallback(state),
        (draft) => sentTiers({ ...draft, [MODEL_PROCESSING_PREFERENCES_KEY]: state.modelProcessingPreferences }));

    // `settings` is the roles editor's whole draft (collect()): a map it leaves out is empty, never unchanged, so an
    // override cleared to Auto, a pin removed or a tier cleared leaves this draft too.
    function adoptModelSettings(settings = {}) {
        MODEL_SLOTS.forEach((slot) => {
            if (slot.settingKey in settings) state[slot.stateKey] = settings[slot.settingKey];
        });
        state.modelAccounts = modelRoleMap(settings.OUROBOROS_MODEL_ACCOUNTS);
        state.modelContextWindows = modelRoleMap(settings.OUROBOROS_MODEL_CONTEXT_WINDOWS);
        if (MODEL_PROCESSING_PREFERENCES_KEY in settings || state.modelProcessingPreferences !== undefined) {
            state.modelProcessingPreferences = modelRoleMap(settings[MODEL_PROCESSING_PREFERENCES_KEY]);
        }
    }

    function hasApiAccess() {
        return configuredApiProviders(draftSettings(), PROVIDER_PROFILES).length > 0;
    }

    const hasModelSubscription = () => modelSources.length > 0;
    const includedSource = (source) => source.credentialHarness && !state.leftOut.includes(source.credentialHarness);

    // Models are reached through subscriptions and Kimi Code membership keys alone: no key that bills by use, so
    // Consciousness spends quota (a Kimi key is told apart by its profile, never by its name).
    function quotaOnly() {
        const keys = apiConnections(draftSettings(), PROVIDER_PROFILES).filter((row) => row.enabled && row.configured);
        return keys.every((row) => row.profile === KIMI_CODE.profile) && (keys.length > 0 || hasModelSubscription());
    }

    function clearFreshSubscriptionDefaults() {
        if (!hasModelSubscription() || hasApiAccess() || hasLocalModel()) return;
        const defaults = MODEL_DEFAULTS.openrouter || {};
        for (const [key, name] of [['mainModel', 'main'], ['lightModel', 'light'], ['fallbackModel', 'fallback']]) {
            if (ours(key) && state[key] === defaults[name]) state[key] = proposedModels[key] = '';
        }
    }

    // A subscription Main (owned or a named engine's) proposes no paid service role (subscriptionSlotDefaults) and drops the
    // Vision its key proposed, never a subscription's own; a Main back on a key takes its key's defaults again. Only rows
    // still ours move: an edited row and a typed Fallback stay.
    function followSubscriptionDefaults() {  // true when it moved a row or Main is a subscription's (no key defaults then)
        const defaults = subscriptionSlotDefaults(state.mainModel, state.lightModel, { localMain: localSlot('main'),
            localFallback: localSlot('fallback'), connections: apiConnections(draftSettings(), PROVIDER_PROFILES) });
        if (!trim(state.mainModel) || (!defaults && !followsSubscription)) return false;
        followsSubscription = Boolean(defaults);
        const values = defaults || keyDefaults(state.mainModel).defaults;
        const moves = isSubscriptionSource(parseModelSource(state.visionModel).source) ? ['light', 'fallback'] : ['light', 'vision', 'fallback'];
        return proposeModels(({ slot }) => (moves.includes(slot) ? values[slot] || '' : undefined)) || followsSubscription;
    }

    // A proposal lands only in a slot still ours (a saved or edited slot, blank included, is kept: #2969), in place in the
    // shown roles editor: focus, an open list and other rows stay. `valueOf` gives it (undefined: none); `seen` notes a preview's.
    function proposeModels(valueOf, seen = {}) {
        const patch = {};
        for (const slot of MODEL_SLOTS.filter(mayProposeModel)) {
            const value = valueOf(slot);
            if (value === undefined || value === state[slot.stateKey]) continue;
            patch[slot.settingKey] = state[slot.stateKey] = proposedModels[slot.stateKey] = seen[slot.stateKey] = value;
        }
        return Object.keys(patch).length > 0 && (modelRoles.adoptProposal(patch, { mainConnectionChoice: mainConnectionChoice() }), true);
    }

    // Reviewers arrive in the previewed catalog (rows marked Reviewer), which the Available subagents editor itself adopts.
    function applySetupPreview(response) {
        if (response.model_settings) {
            proposeModels((slot) => response.model_settings[slot.settingKey], previewed);
            followSubscriptionDefaults();  // a late proposal of a subscription Main moves our Light and Fallback too
        }
        if (Array.isArray(response.items)) adoptModelCatalog(response);
        state.spendGaps = response.known_spend_gaps;  // what this draft's limits cannot count, said on the limits step
        state.partlyCounted = response.partly_counted_spend;
        refreshSummary();
    }

    // Keep deliberate choices. Only the source descriptor can place an automatic subscription model
    // outside an omission. Skip all keeps the selected Main and lets its other automatic roles follow it.
    function withdrawLeftOut() {
        if (!state.leftOut.length && !state.skipSubscriptionPresets) return;
        const allowed = (sourceRead.model_sources || []).filter(includedSource).map(({ id }) => `subscription:${id}`);
        const withdrew = proposeModels(({ slot, stateKey }) => {
            const { source } = parseModelSource(state[stateKey]);
            if (!source.startsWith('subscription:')) return;
            if (state.skipSubscriptionPresets ? slot !== 'main' : !allowed.includes(source)) return '';
        });
        if (withdrew && (hasApiAccess() || hasLocalModel())) applyModelDefaults();
    }

    function mainConnectionChoice() {  // a Main still on a key that does not serve, among several named ones, asks which (#2969)
        return ours('mainModel') ? keyDefaults(state.mainModel).choice : null;
    }

    function loadModelRoles() {
        modelRoles.load({ ...draftSettings(), _meta: { main_connection_choice: mainConnectionChoice(),
            ...(state.retainedTier ? { retained_tier: keptTier() } : {}) } }, { ...SETUP_CONTRACT,
            modelSlots: MODEL_SLOTS.map((slot) => ({ ...slot, settingsToggleId: '' })) });
    }

    function adoptSources() {
        modelSources = (sourceRead.model_sources || []).filter(source => state.modelsConnected.includes(source.credentialHarness));
        clearFreshSubscriptionDefaults();
        withdrawLeftOut();
        const filtered = { ...sourceRead, model_sources: modelSources, sourceDescriptors: sourceRead.model_sources };
        modelRoles.adoptSources(filtered);
        agentsStep?.adoptSources(filtered);
    }

    function adoptModelCatalog(data) {
        if (data) modelCatalog = mergeModelCatalog(modelCatalog, data);
        adoptSources();
        modelRoles.adoptCatalog({ ...modelCatalog, model_sources: modelSources }, { connectionCatalogs: compatibleCatalogs });
        if (modelCatalog.read_state) agentsStep?.adoptCatalog(modelCatalog);
    }

    // A role's or an agent row's own read that answered stays when the draft's list comes back (only what it backs, and what
    // came short, is read again); accounts that changed are read anew. One policy for both editors (#4594).
    function refreshShownCatalogs(options = {}, force = options.accounts ? true : 'unanswered') {
        agentsStep?.refreshCatalogs({ ...options, force });
        return modelRoles.refreshCatalogs({ descriptors: false, subscriptionsOnly: Boolean(options.accounts), force });
    }

    function trim(value) {
        return String(value || '').trim();
    }

    function hasLocalModel() {
        return trim(state.localSource).length > 0;
    }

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

    function activeProviderProfile() {
        return setupProviderProfile(draftSettings(), PROVIDER_PROFILES, hasLocalModel());
    }

        function runtimeModeLabel(mode) {
            return RUNTIME_MODES.find((item) => item.value === mode)?.label || 'Advanced';
        }

    // Accounts and Models say why Continue is held for as long as it is: a press there keeps no copy that would outlive it.
    const saysWhy = () => ['accounts', 'models'].includes(state.currentStep);

    function nextButtonShouldBeDisabled() {
        if (state.saving || state.preparingRecovery || keyChecks.waiting) return true;
        if (state.currentStep === 'summary') return false;
        return Boolean(validateCurrentStep());
    }

    // The limits step's line: what the last answered preview of this draft could not count; none while a preview failed.
    const gapsShown = () => (agentsStep?.previewError ? '' : spendGapsWords(state.spendGaps, state.partlyCounted));

    // Its words are composed (data-i18n-fmt): a language change says them again, as Dashboard › Costs does.
    function paintGaps() {
        const gaps = document.getElementById('budget-gaps');
        if (gaps) Object.assign(gaps, { textContent: gapsShown(), hidden: !gapsShown() });
    }

    function syncCurrentStepActionState() {  // after each edit and paint: a kept local-only Fallback shows Main and mode now
        followKeptFallback(state, localSlot('fallback'), (patch) => modelRoles.adoptProposal(patch, { mainConnectionChoice: mainConnectionChoice() }));
        const next = document.getElementById('next-btn');
        if (next) next.disabled = nextButtonShouldBeDisabled();
        paintGaps(); agentsStep?.paintPrograms();
        const quick = document.getElementById('quick-start-btn');
        if (quick) quick.hidden = !hasModelSubscription();
        const error = root.querySelector('.wizard-error');
        if (error) {
            const said = state.error || (keyChecks.waiting ? 'Checking the key…' : saysWhy() ? validateCurrentStep() : ''), text = said.raw ?? said;
            if (error.firstElementChild.textContent !== text) error.firstElementChild.textContent = text;
            error.firstElementChild.toggleAttribute('data-i18n-server', Boolean(said.raw));
            error.toggleAttribute('data-empty', !text);
            error.toggleAttribute('data-waits', keyChecks.waiting || text === ENGINE_WAIT_REASON);
        }
        const access = accessRowState({ connected: state.agentsConnected, models: state.modelsConnected, sources: sourceRead.model_sources || [],
            read: catalogReadState(sourceRead), checking: discovery.pending, readErrors: summarizeReadErrors(sourceRead.errors),
            previewError: agentsStep?.previewError, named: Boolean(agentsStep?.failedPrograms.length), continueBlocked: Boolean(next?.disabled),
            omitted: state.skipSubscriptionPresets || state.leftOut.length > 0, configured: hasApiAccess() || hasLocalModel(), proven: Boolean(provenApi()) || hasLocalModel() });
        const note = document.getElementById('onboarding-access-note');
        if (note) Object.assign(note, { textContent: access.note, hidden: !access.note });
        const retry = document.getElementById('onboarding-access-retry');
        if (retry) Object.assign(retry, { hidden: access.retryHidden, disabled: false });
        const optional = root.querySelector('[data-collapse="api-access"] > summary .selection-badge');
        if (optional) Object.assign(optional, { textContent: access.badge, hidden: !access.badge });
        keyChecks.paint();
        for (const [id, set] of [['wizard-more-providers-badge', moreProvidersConfigured()], ['wizard-local-model-badge', hasLocalModel()]]) {
            Object.assign(document.getElementById(id) || {}, { textContent: set ? 'Configured' : 'Optional' });
        }
        const accessRow = document.getElementById('onboarding-access-row');
        if (accessRow) accessRow.hidden = Boolean(note?.hidden && retry?.hidden);
        const recover = document.getElementById('skip-presets-btn');
        if (recover) {
            recover.hidden = !state.preparingRecovery && !shouldOfferPresetSkip();
            recover.disabled = state.saving || state.preparingRecovery;
            recover.textContent = state.preparingRecovery ? 'Preparing reviewer assignments…' : 'Skip agent defaults';
        }
        const back = document.getElementById('back-btn');
        if (back) back.disabled = state.saving || state.preparingRecovery || STEP_ORDER.indexOf(state.currentStep) === 0;
        const reviewers = root.querySelector('[data-reviewers-note]'), said = reviewers && reviewersNote();  // a late preview, the mode
        if (reviewers && reviewers.textContent !== said) reviewers.textContent = said;
    }

    function markStepEdited({ refreshPreview = false } = {}) {
        state.error = '';
        keyChecks.release();
        // After the preview refused this draft, a model edit asks again while Main awaits its first proposal: Continue cannot
        // ask then. A provider's failure waits for its Retry, a status change or a finished access edit, never for each edit.
        const askAgain = refreshPreview && agentsStep?.previewFailure?.code === 'invalid_onboarding_settings'
            && ours('mainModel') && !trim(state.mainModel);
        // The preview owns generated rows only. Invalidate any response that
        // started against the previous provider/local/model/settings draft;
        // an owner-edited actor list ignores this through its own dirty gate.
        agentsStep?.invalidateGeneratedPreview({ refresh: refreshPreview });
        // Key rows read their facts from this draft: a legacy pair's row follows the OpenAI key beside it.
        connectionsEditor?.refresh(draftSettings());
        syncCurrentStepActionState();
        if (askAgain) void agentsStep.refreshSubagentsPreview();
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
    const keyDefaults = (main) => connectionDefaults(MODEL_DEFAULTS, activeProviderProfile(), draftSettings(), PROVIDER_PROFILES, main, keyChoices.profileOf);
    function applyModelDefaults() {
        if (localSlot('main') && ours('visionModel')) state.visionModel = proposedModels.visionModel = '';  // Vision follows a local Main
        if (followSubscriptionDefaults() || modelSources.some(includedSource)) return;
        const { defaults } = keyDefaults(ours('mainModel') ? '' : state.mainModel);
        proposeModels(({ slot }) => (['main', 'light', 'vision', 'fallback'].includes(slot) ? defaults[slot] || '' : undefined));
    }

        function validateProvidersStep() {
            const connectionError = connectionsEditor?.validate()[0];
            if (connectionError) return connectionError.message;
            const refusedKey = keyChecks.refusal();
            if (refusedKey) return refusedKey;
            const localSource = trim(state.localSource);
            const localFilename = trim(state.localFilename);
            const hasRemote = hasApiAccess();
            if (!hasRemote && !localSource && !hasModelSubscription()) {
                return mainSourceReason(state.agentsConnected, sourceRead.model_sources || [],
                    { models: state.modelsConnected, snapshot: agentsStep?.snapshot, catalogKnown: agentsStep?.catalogKnown, recovering: agentsStep?.recovering });
            }
            if (trim(state.minimaxRegion) && !['global_en', 'cn_zh'].includes(trim(state.minimaxRegion).toLowerCase())) {
                return 'MiniMax Region must be global_en or cn_zh.';
            }
            if (localSource && !hasRemote && trim(state.localRoutingMode) === 'cloud') return 'Local-only setups must route at least one model to the local runtime.';
        if (localSource && localSource.includes('/') && !isLocalFilesystemSource(localSource) && !localFilename) return 'Local HuggingFace sources need a GGUF filename.';
        if (localSource && (!Number.isInteger(Number(state.localContextLength)) || Number(state.localContextLength) <= 0)) {
            return 'Local context length must be a positive integer.';
        }
        if (localSource && !Number.isInteger(Number(state.localGpuLayers))) return 'Local GPU layers must be an integer.';
        return '';
    }

    function validateModelsStep() {
        // Only Main is required; the remaining active slots are optional or
        // already carry a default. Don't force the owner to fill every slot.
        if (!trim(state.mainModel)) return 'Confirm the Main model before starting Ouroboros.';
        const { source } = parseModelSource(state.mainModel);  // a remote engine's Main is configured access there (server_runtime.has_remote_provider)
        const remote = source.startsWith('remote:'), subscription = source.startsWith('subscription:');
        const connection = remote || subscription ? null : apiConnections(draftSettings(), PROVIDER_PROFILES).find(({ id }) => id === source);
        const supported = remote || (subscription
            ? modelSources.some((entry) => entry.id === source.slice(13) && state.modelsConnected.includes(entry.credentialHarness))
            : connection?.enabled && connection.configured);
        if (!supported && !localSlot('main')) {
            // The unsupported source is named by the one visual answer every summary row draws (sourcePresentation
            // over the FULL sources read, held records included) — never its raw id's spelling.
            const name = subscription
                ? sourcePresentation(source.slice(13), sourceRead.model_sources || []).label
                : connection?.choiceLabel || apiProviderLabel(source, PROVIDER_PROFILES);
            return `Main uses ${name}, which has no configured access in this setup.`;
        }
        if (state.currentStep !== 'models') return '';
        return modelRoles.validate();
    }

    function validateBudgetStep() {
        for (const field of BUDGET_FIELDS) {
            if (quotaOnly() && state[field.stateKey] === '') continue;  // quota pays alone (subscriptions, Kimi membership keys): a blank limit takes the server's default
            const value = Number(state[field.stateKey]);
            const min = Number(field.min || 0.01);
            if (!Number.isFinite(value) || value < min) return `${field.title || field.label || 'Budget'} must be greater than zero.`;
        }
        return '';
    }

    function validateCurrentStep() {
        if (state.currentStep === 'accounts') return validateProvidersStep();
        if (state.currentStep === 'models') return validateModelsStep();
        if (state.currentStep === 'budget') return validateBudgetStep();
        return '';
    }

    function nextStep() {
        const error = validateCurrentStep();
        state.error = saysWhy() ? '' : error;
        if (error || (state.currentStep === 'accounts' && keyChecks.holds(nextStep))) return syncCurrentStepActionState();
        if (state.currentStep === 'accounts' || state.currentStep === 'models') applyModelDefaults();
        // Walking through the steps can overlap a read. Only Start needs its answer.
        if (agentsStep) void agentsStep.refreshSubagentsPreview({ force: true });
        const index = STEP_ORDER.indexOf(state.currentStep);
        if (index >= 0 && index < STEP_ORDER.length - 1) {
            navigateStep(state.quickStarted && QUICK.includes(state.currentStep) ? QUICK[QUICK.indexOf(state.currentStep) + 1] : STEP_ORDER[index + 1]);
        }
    }

    function previousStep() {
        const index = STEP_ORDER.indexOf(state.currentStep);
        state.quickStarted = false;  // walking back returns to the ordinary order
        if (index > 0) navigateStep(STEP_ORDER[index - 1], { restorePosition: true });
    }

    // Navigation owns the viewport. Status/catalog repaints never reset it or
    // take focus from an edited field; Back returns to the retained step draft.
    function navigateStep(stepId, { restorePosition = false } = {}) {
        if (stepId === state.currentStep) return;
        stepScrollPositions.set(state.currentStep, window.scrollY);
        state.currentStep = stepId;
        state.error = '';
        render();
        const heading = root.querySelector('.step-title');
        heading?.setAttribute('tabindex', '-1');
        heading?.focus({ preventScroll: true });
        window.scrollTo({ top: restorePosition ? stepScrollPositions.get(stepId) || 0 : 0, left: 0, behavior: 'instant' });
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

    function adoptLocalStatus(report) {
        const next = localCapabilityHold(localChanges ? null : report);
        if (next === localHold) return;
        localHold = next;
        if (!disposed && state.currentStep === 'models') modelRoles.refreshResponseBindings();
    }

    function beginLocalChange() {
        localChanges++;
        localStatusSequence++;
        adoptLocalStatus(null);
    }

    function endLocalChange() {
        if (--localChanges === 0 && !disposed) void updateLocalStatus();
    }

    async function updateLocalStatus() {
        if (!LOCAL_RUNTIME_CONTROLS) return;
        const mine = ++localStatusReads, stops = localStatusSequence;
        // Shown when no Start or Stop began after the read and no newer read's answer is on screen: a slow answer still lands.
        const shows = () => {
            if (disposed || stops !== localStatusSequence || mine < localStatusShown) return false;
            localStatusShown = mine;
            return true;
        };
        try {
            const data = await fetchJson('/api/local-model/status', { cache: 'no-store' });
            if (!shows()) return;
            adoptLocalStatus(data);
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
            adoptLocalStatus(null);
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
            port: savedSettings.LOCAL_MODEL_PORT,
            n_gpu_layers: Number.isNaN(parseInt(state.localGpuLayers, 10)) ? -1 : parseInt(state.localGpuLayers, 10),
            n_ctx: parseInt(state.localContextLength, 10) || 80000,
            chat_format: trim(state.localChatFormat),
        };
    }

    function startLocalStatusPolling() {
        if (!LOCAL_RUNTIME_CONTROLS || localStatusPollStarted) return;
        localStatusPollStarted = true;
        updateLocalStatus();
        setInterval(updateLocalStatus, 3000);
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

    function localSlot(slot, mode = state.localRoutingMode, source = state.localSource) {
        const index = ['main', 'light', 'consciousness', 'fallback'].indexOf(slot);
        return Boolean(trim(source)) && LOCAL_ROUTING_MODES.find((entry) => entry.value === mode)?.flags?.[index] === true;
    }

    function catalogDraft() { return agentsStep?.availableSubagents || state.availableSubagents; }
    // Whether that list was read (a preview answered; before the Agents step binds, a saved one): else a placeholder, no zero.
    function subagentsRead() { return agentsStep?.subagentsLoaded ?? Boolean(state.availableSubagents); }
    // Everything one explicit save sends but its attempt id (the staged language is applied after, on its own): Start
    // posts it, and a confirmed attempt completes the wizard only while this still equals what that attempt sent.
    function completionPayload() {
        return {
            // Observations are not authority: the endpoint re-proves eligibility.
            ...declaration(),
            ...sentTiers(draftSettings()),  // the roles still our proposal stay unsaved where they follow the access
            propose_models: [...MODEL_SLOTS.filter((slot) => ours(slot.stateKey)).map((slot) => slot.settingKey), ...keptLocalFallback(state)],
            // Completion validates this visible draft and never replaces it.
            OUROBOROS_SUBAGENTS: catalogDraft(),
            ...(agentsStep?.allowEmptyReviewPool ? { [ALLOW_EMPTY_REVIEW_POOL]: true } : {}),
            ...starterSkills.payload(),
            ...consciousness.payload(),
        };
    }

    function shouldOfferPresetSkip() {
        // Explicit recovery from failed assignments; healthy presets keep their normal path.
        return !state.skipSubscriptionPresets && Boolean(agentsStep?.startRefused || agentsStep?.failedPrograms.length
            || (declaration().subscriptionsConnected && agentsStep?.previewError));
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

    function bindAgentsStep() {
        if (!agentsStep) {
            agentsStep = createAgentsStep({
                isVisible: () => ['accounts', 'models', 'budget'].includes(state.currentStep),
                onChange: (connected, models) => {
                    Object.assign(state, { agentsConnected: connected, modelsConnected: models });
                    adoptSources();
                    syncCurrentStepActionState();
                },
                previewPayload: previewDraft, heldPreview, onRetry: retryAccess,
                setup: () => ({ byHand: !validateProvidersStep(), busy: state.saving || state.preparingRecovery, saving: state.saving,
                    access: (hasLocalModel() && trim(state.localRoutingMode) !== 'cloud') || keyChecks.carries() }),
                onIncluded: ({ skipPresets, leftOut }) => { Object.assign(state, { skipSubscriptionPresets: skipPresets, leftOut }); withdrawLeftOut(); },
                setupContract: SETUP_CONTRACT,
                supportsScopes, readApiCatalog: discovery.readApi, apiCatalogAllowed: discovery.allowed,
                onSubagentsChange: (setting) => { state.availableSubagents = setting; },
                onSetupPreview: applySetupPreview,
                onPreviewStatus: refreshSummary,  // pending or refused: Summary's agents rows say so, in place
                onStatus: ({ catalogChanged } = {}) => {
                    if (catalogChanged && state.agentsConnected.length) void discovery.sources({ force: true });
                    if (catalogChanged && state.currentStep === 'models' && discovery.allowed()) refreshShownCatalogs({ accounts: true });
                    const quota = document.getElementById('wizard-subscription-quota');
                    if (quota && state.currentStep === 'budget') quota.innerHTML = subscriptionQuotaHtml();
                    if (state.currentStep === 'accounts') syncCurrentStepActionState();  // the reason beside Continue follows the engine
                },
            });
        }
        agentsStep.mount();
        syncCurrentStepActionState();
    }

    function renderAccountsStep() {
        return `
            ${stepHeader({ title: 'Accounts', copy: null })}
            ${agentsStepHtml()}${programRowsHtml()}
            <div id="onboarding-access-row" class="wizard-access-row" hidden>
                <div id="onboarding-access-note" class="wizard-inline-note" role="status" hidden></div>
                <button id="onboarding-access-retry" class="btn btn-default" type="button" hidden>Retry model discovery</button>
            </div>
            <details class="wizard-collapse" data-collapse="api-access" ${state.apiAccessOpen || hasApiAccess() || hasLocalModel() ? 'open' : ''}>
                <summary><span>API keys and local models</span><span class="selection-badge">${provenApi() || hasLocalModel() ? 'Configured' : 'Optional'}</span></summary>
                <div class="wizard-collapse-body">${renderProvidersStep()}</div>
            </details>
        `;
    }

    async function reviewAndStart() {
        state.error = '';
        if (validateProvidersStep() || keyChecks.holds(reviewAndStart)) return syncCurrentStepActionState();
        applyModelDefaults();
        const originStep = state.currentStep;
        const ready = await agentsStep.refreshSubagentsPreview({ force: true });
        if (disposed || state.currentStep !== originStep) return;
        if (!ready) {
            state.error = agentsStep.previewSaid || 'Setup suggestions could not be prepared. Try again or choose your models manually.';
            syncCurrentStepActionState(); return agentsStep.revealRefusal();
        }
        state.quickStarted = true;
        navigateStep(QUICK[0]);  // Consciousness, then Skills, where offered: their Continue goes on to Summary
    }

    // A Kimi Code membership key pays from its plan and waits by hand: said beside the subscriptions' quota, never as a price.
    function membershipQuotaHtml() {
        const keys = apiConnections(draftSettings(), PROVIDER_PROFILES).filter((row) => row.enabled && row.configured && row.profile === KIMI_CODE.profile);
        return keys.length ? `<div class="panel-card"><h3>${escapeHtml(KIMI_CODE.title)} membership</h3>
            <p class="field-note">${escapeHtml(`The key uses your membership; Ouroboros knows no price or remaining quota for it. If its usage limit is reached, ${trim(state.fallbackModel) ? 'the Fallback models go first, then ' : ''}the work waits and you try again after the reset.`)}</p>
            </div>` : '';
    }

    function subscriptionQuotaHtml() {
        if (!state.agentsConnected.length) return membershipQuotaHtml();
        const snapshot = agentsStep?.snapshot;
        const accountRead = agentsStep?.reads?.accounts || 'unread';
        const quotaRead = agentsStep?.reads?.quota || 'unread';
        const lines = accountRows(snapshot).filter((row) => row.enabled !== false).map((row) => {
            const { name, badge, quota } = accountRowFacts(row, snapshot, { accountsRead: accountRead, quotaRead });
            return `<div class="subscription-quota-row"><strong data-i18n-authored>${escapeHtml(name)}</strong><span>${quotedHtml([row.location_refusal ? badge.label : '', quota.label].filter(Boolean).join(' · '), quota.quoted)}</span></div>`;
        }).join('');
        const note = subscriptionQuotaNote({ codex: state.agentsConnected.includes('codex'), fallback: Boolean(trim(state.fallbackModel)) });
        return `<div class="panel-card"><h3>Subscription quota</h3>${lines}
            <p class="field-note">${escapeHtml(note)}</p>
            </div>
        ${membershipQuotaHtml()}`;
    }

    // The servers this loader asks by the address typed. A fixed-address key (Kimi, Hopscotch) is not one: its role's catalog reads it by profile.
    function compatibleSources() {
        return apiConnections(draftSettings(), PROVIDER_PROFILES)
            .filter((key) => key.enabled && key.configured && key.kind === 'openai-compatible' && !fixedKeyPreset(key));
    }

    function renderCompatibleModelLoader(sources) {
        return `
            <div class="panel-card" id="compatible-model-loader">
                <h3>Models from your server</h3>
                <div class="compatible-model-actions">
                    <label class="ui-field">Server
                        <select class="ui-control" id="compatible-model-source">${sources.map((entry) =>
                            `<option value="${escapeHtml(entry.id)}"${entry.id.includes('@') ? ' data-i18n-authored' : ''}>${escapeHtml(entry.label)}</option>`).join('')}</select>
                    </label>
                    <button type="button" class="btn btn-default" id="load-compatible-models">Load models</button>
                </div>
                <div id="compatible-load-status" class="field-note compatible-load-status" role="status">Choose a source for each role below. You can also type any model ID.</div>
            </div>`;
    }

    function stepHeader({ title, copy }) {
        return `<div class="step-header"><div>
            <h2 class="step-title">${escapeHtml(title)}</h2>
            ${copy === null ? '' : `<p class="step-copy">${escapeHtml(copy)}</p>`}
        </div></div>`;
    }

    function renderModelsStep() {
        const sources = compatibleSources();
        return `
                ${stepHeader(STEP_META.models)}${programRowsHtml()}
                ${sources.length ? renderCompatibleModelLoader(sources) : ''}
                ${modelRolesHost('onboarding-model-roles')}
                <details class="wizard-collapse" data-collapse="subagents" ${state.subagentsOpen ? 'open' : ''}><summary>Available subagents</summary>
                    <div class="wizard-collapse-body">${availableSubagentsEditorHost('onboarding-available-subagents')}</div>
                </details>
        `;
    }

    function reviewersNote() {  // a list not read yet is no zero; a read one, emptied too, is saved as shown
        const count = subagentsRead() && reviewPoolRows(catalogDraft()).length;
        if (count) return `Reviewers: ${count} — the rows marked Reviewer under Models → Available subagents. ${reviewerTickCaption(state.runtimeMode)}`;
        if (agentsStep?.previewError) return 'Automatic reviewers are unavailable.' + (shouldOfferPresetSkip() && !agentsStep.failedPrograms.length ? ' Press Skip agent defaults on the summary.' : '');  // the list may be empty or still unread: no row is asked for
        return subagentsRead() ? 'The main model reviews alone. To get a second opinion, enable an agent and mark it Reviewer under Models → Available subagents.'
            : 'Reviewers will be prepared from your connected access.';
    }

    function renderReviewModeStep() {
        const runtimeMode = trim(state.runtimeMode) || 'advanced';
        const runtimeModeCopy = 'How far Ouroboros reaches into its own code and this computer.';
        const accessBound = deploymentNote(bootstrap.deployment, 'access');  // a constraint, kept on compact screens too
        return `
                ${stepHeader(STEP_META.review_mode)}${programRowsHtml()}
                <div class="wizard-inline-note" data-reviewers-note>${escapeHtml(reviewersNote())}</div>
            <div class="panel-card runtime-mode-card">
                <h3>Access level</h3>
                    <p class="field-note">${escapeHtml(runtimeModeCopy)}</p>
                    ${accessBound ? `<div class="wizard-inline-note" data-access-bound>${escapeHtml(accessBound)}</div>` : ''}
                    <div class="wizard-choice-grid ${RUNTIME_MODE_GRID_CLASS}">
                        ${RUNTIME_MODES.map((mode) => `
                            <button type="button" class="wizard-choice ${escapeHtml(mode.className || mode.value)} ${runtimeMode === mode.value ? 'active' : ''}" data-runtime-mode="${escapeHtml(mode.value)}" aria-pressed="${runtimeMode === mode.value}">
                                <span class="tone">${escapeHtml(mode.tone)}</span>
                                <h3>${escapeHtml(mode.label)}</h3>
                                <p>${escapeHtml(mode.copy)}</p>
                            </button>
                        `).join('')}
                    </div>
                <div class="field ui-field">
                    <div class="field-label-row">
                        <label for="skills-repo-path">Folder of your own skills (optional)</label>
                        <button class="field-clear" data-clear="skills-repo-path" type="button" aria-label="Clear the skills folder">Clear</button>
                    </div>
                    <input id="skills-repo-path" class="ui-control" type="text" placeholder="~/Ouroboros/skills or /absolute/path/to/skills" value="${escapeHtml(state.skillsRepoPath || '')}">
                </div>
            </div>
        `;
    }

        function renderBudgetStep() {
            const budgetNote = BUDGET_FIELDS.map((field) => String(field.note || '').trim()).find(Boolean) || '';
            return `
                ${stepHeader(STEP_META.budget)}
                <div id="wizard-subscription-quota">${subscriptionQuotaHtml()}</div>
                <details class="wizard-collapse" data-collapse="api-budget" ${!quotaOnly() || state.apiBudgetOpen ? 'open' : ''}>
                <summary><span>API spending limits</span><span class="selection-badge">${!quotaOnly() ? 'Required' : hasModelSubscription() ? 'Optional with subscriptions' : 'Optional with a membership key'}</span></summary>
                <div class="wizard-collapse-body grid two">
                    ${BUDGET_FIELDS.map((field) => `
                        <div class="panel-card">
                            <h3>${escapeHtml(field.title)}</h3>
                            <div class="field ui-field">
                                <label for="${escapeHtml(field.inputId)}">${escapeHtml(field.label)}</label>
                                <input id="${escapeHtml(field.inputId)}" class="ui-control" type="number" aria-describedby="budget-fields-help" min="${escapeHtml(field.min || '0.01')}" step="${escapeHtml(field.step || 'any')}" value="${escapeHtml(state[field.stateKey])}">
                            </div>
                        </div>
                    `).join('')}
                </div>
                <div id="budget-gaps" class="field-note ui-field-help" data-i18n-fmt="spend gaps"${gapsShown() ? '' : ' hidden'}>${escapeHtml(gapsShown())}</div>
                ${budgetNote ? `<div id="budget-fields-help" class="field-note ui-field-help">${escapeHtml(budgetNote)}</div>` : ''}
                </details>
            `;
        }

    function refreshSummary() {
        if (state.error === waitingForPreview && !agentsStep?.previewPending) state.error = agentsStep?.previewSaid || '';
        if ([CHOOSE_ABOVE, unsavedChoice].includes(state.error) && !agentsStep?.failedPrograms.length) state.error = '';
        summary.refresh(root);
        syncCurrentStepActionState();
    }

    function renderRestartRequiredScreen() {
        return `
            ${stepHeader({ title: 'Setup saved — restart to apply it',
                copy: 'Everything you entered is on disk. One choice needs a fresh start before it is live.' })}
            <div class="panel-card">
                <h3>${escapeHtml(runtimeModeLabel(state.completedRestartMode))} access applies from the next start</h3>
                <div class="wizard-inline-note">Until you restart Ouroboros, it keeps the access level it started with.</div>
                <div class="wizard-runtime-strip">
                    <button type="button" class="btn btn-primary" id="open-app-btn">Open Ouroboros now</button>
                </div>
            </div>
        `;
    }

    function renderStepContent() {
        if (state.currentStep === 'accounts') return renderAccountsStep();
        if (state.completedRestartMode) return renderRestartRequiredScreen();
        if (state.currentStep === 'consciousness') return consciousness.html({ title: STEP_META.consciousness.title, subscriptionOnly: quotaOnly() });
        if (state.currentStep === 'skills') return starterSkills.html(STEP_META.skills);
        if (state.currentStep === 'models') return renderModelsStep();
        if (state.currentStep === 'review_mode') return renderReviewModeStep();
        if (state.currentStep === 'budget') return renderBudgetStep();
        return summary.html();
    }

    function stepCards() {
        return STEP_ORDER.map((stepId, index) => {
            const active = stepId === state.currentStep;
            const done = STEP_ORDER.indexOf(state.currentStep) > index;
            const meta = STEP_META[stepId];
            return `
                <div class="wizard-step ${active ? 'active' : ''} ${done ? 'done' : ''}"${active ? ' aria-current="step"' : ''}>
                    <div class="wizard-step-index"><span class="wizard-step-word">Step&nbsp;</span>${index + 1}<span class="wizard-step-of">&nbsp;of ${STEP_ORDER.length}</span></div>
                    <p class="wizard-step-title">${escapeHtml(meta.railTitle || meta.title)}</p>
                    <p class="wizard-step-copy">${escapeHtml(meta.railCopy || '')}</p>
                </div>
            `;
        }).join('');
    }

    function render() {
        keyChecks.release();
        disposeErrorFade?.();
        connectionsEditor?.destroy();
        connectionsEditor = null;
        resetSecretReveals(root);
        const meta = STEP_META[state.currentStep];
        const index = STEP_ORDER.indexOf(state.currentStep);
        // After an unknown save the primary action checks that attempt. Only Retry save posts again.
        const saveUnknown = state.currentStep === 'summary' && Boolean(state.saveAttempt);
        const nextLabel = state.currentStep === 'summary'
            ? (state.saving ? 'Saving...' : (saveUnknown ? 'Retry save' : 'Start Ouroboros'))
            : 'Continue';
        root.innerHTML = `
            <div class="wizard-shell">
                <div class="wizard-steps" role="group" aria-label="Step ${index + 1} of ${STEP_ORDER.length}">${stepCards()}</div>
                <div class="wizard-content">
                    ${renderStepContent()}
                    ${state.completedRestartMode ? '' : `
                    <div class="wizard-footer">
                        <div class="wizard-error scroll-fade-y"${state.error ? '' : ' data-empty'}><div role="status"${state.error?.raw ? ' data-i18n-server' : ''}>${escapeHtml(state.error?.raw ?? state.error)}</div></div>
                        <div class="footer-copy${saveUnknown ? ' footer-warning' : ''}">${escapeHtml(saveUnknown ? 'The last save did not return a confirmed result.' : meta.footer)}</div>
                        <div class="footer-actions">
                            <button class="btn btn-default" id="back-btn" type="button" ${index === 0 || state.saving || state.preparingRecovery ? 'disabled' : ''}>Back</button>
                            ${state.currentStep === 'accounts' ? `<button class="btn btn-default" id="quick-start-btn" type="button" ${hasModelSubscription() ? '' : 'hidden'}>Review &amp; start</button>` : ''}
                            ${state.currentStep === 'summary' ? `
                                <button class="btn btn-default" id="skip-presets-btn" type="button" ${shouldOfferPresetSkip() ? '' : 'hidden'} ${state.saving || state.preparingRecovery ? 'disabled' : ''}>Skip agent defaults</button>
                                ${assignmentsMoved() ? `<button class="btn btn-default" id="reload-agents-btn" type="button" ${state.saving ? 'disabled' : ''}>Reload saved agents</button>` : ''}
                            ` : ''}
                            <button class="btn ${saveUnknown ? 'btn-default' : 'btn-primary'}" id="next-btn" type="button" ${nextButtonShouldBeDisabled() ? 'disabled' : ''}>${escapeHtml(nextLabel)}</button>
                            ${saveUnknown ? `
                                <button class="btn btn-primary" id="check-save-btn" type="button" ${state.saving ? 'disabled' : ''}>Check status</button>
                            ` : ''}
                        </div>
                    </div>
                    `}
                </div>
            </div>
        `;
        bindEvents();
        disposeErrorFade = bindScrollFade(root.querySelector('.wizard-error'), { region: 'Setup status' });
        starterSkills.mount(root.querySelector('[data-starter-skills]'));
        disposeLanguage?.();   // the Language block lives on the summary step only; its binder owns its listeners
        disposeLanguage = state.currentStep === 'summary' && !state.completedRestartMode ? bindLanguageSettings(root, { staged: state.languageChoice, stage: (value) => { state.languageChoice = value; } }) : null;
        renderLocalStatus();
        observeFooter();
    }

    // The page's scroll padding clears the pinned footer by its real height, which a wrapped reason changes.
    function observeFooter() {
        footerObserver?.disconnect();
        const footer = root.querySelector('.wizard-footer');
        const measure = () => document.documentElement.style.setProperty('--wizard-footer-height', `${footer?.getBoundingClientRect().height || 0}px`);
        measure();
        footerObserver = footer ? new ResizeObserver(measure) : null;
        footerObserver?.observe(footer);
    }

    // WebKit's own reveal of a keyboard-focused control ignores the page's scroll padding and can stop under the
    // footer; this one honours it. A pointer's click on a button never moves it out from under the pointer.
    function clearFooterOnFocus(event) {
        const target = event.target;
        if (target instanceof Element && target.matches(':focus-visible') && !target.closest('.wizard-footer')) target.scrollIntoView({ block: 'nearest' });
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
                'skills-repo-path': () => { state.skillsRepoPath = ''; },
            });
        root.querySelectorAll('[data-clear]').forEach((button) => {
            button.addEventListener('click', () => {
                const target = button.getAttribute('data-clear');
                if (clearActions[target]) clearActions[target]();
                state.error = '';
                agentsStep?.invalidateGeneratedPreview();
                render();
            });
        });
    }

    function bindStateInput(id, key, after) {
        const input = document.getElementById(id);
        input?.addEventListener('input', () => {
            state[key] = input.value;
            after?.();
            markStepEdited();
        });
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
                compatibleCatalogs = {};
                markStepEdited();
            };
            connectionsEditor = createConnectionsEditor({ root, onChange: changed, test: (draft) => apiClient.providerTest({
                ...draft, connections_if_unchanged: draft.connection ? INITIAL_STATE.connections_if_unchanged : undefined,
            }) });
            for (const field of compatibleCard.fields) {
                const input = panel.querySelector(`#${field.id}`);
                input.value = draftSettings()[field.settingKey] || '';
                const stateKey = PROVIDER_FIELDS.find((entry) => entry.settingKey === field.settingKey)?.stateKey;
                input.dataset.appliedValue = INITIAL_STATE[stateKey] || '';
            }
            // The card's own fields first, as Settings does: load() binds each row it mounts.
            bindSecretInputs(panel);
            connectionsEditor.load({ ...draftSettings(), _meta: { policy_state: { deployment: bootstrap.deployment } } }, { modelSlots: MODEL_SLOTS, saved: INITIAL_STATE.connections || [], launchBacked: INITIAL_STATE.launchBackedConnections || [] });
            // Show and Test use edited values locally rather than look up an unsaved row's key.
            panel.querySelectorAll('[data-connection-row][data-uid]').forEach((row) => {
                const saved = connectionRows(INITIAL_STATE.connections).find((entry) => entry.kind === row.dataset.kind && entry.name === row.dataset.name);
                row.querySelectorAll('[data-connection-field]').forEach((input) => {
                    input.dataset.appliedValue = saved?.[input.dataset.connectionField] || '';
                });
            });
            // Back shows draft consent; Test sends only its changes against the saved projection in settings keys.
            connectionsEditor.rebaseConsent(savedSettings);
        }
        const localPreset = document.getElementById('local-preset');

        PROVIDER_FIELDS.forEach(({ id, stateKey }) => bindStateInput(id, stateKey));
        if (localPreset) localPreset.addEventListener('change', () => {
            applyPresetSelection(localPreset.value);
            state.error = '';
            agentsStep?.invalidateGeneratedPreview();
            render();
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
                    render();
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
        syncCurrentStepActionState();
    }

    function bindModelsStep() {
        if (hasLocalModel()) startLocalStatusPolling();
        discovery.accept();
        if (!supportsScopes()) void discovery.full();
        bindCompatibleModelLoader(draftSettings, (source, items) => {
            compatibleCatalogs[source] = items;
            adoptModelCatalog();
        });
        loadModelRoles();
        modelRoles.mount();
        adoptModelCatalog();
        if (rereadRoleCatalogs) {
            rereadRoleCatalogs = false;
            refreshShownCatalogs();
        }
        if (state.agentsConnected.length) void discovery.sources();
        agentsStep?.mount();
        syncCurrentStepActionState();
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
            markStepEdited();  // its sync says again what a tick means under the mode just chosen
        }));
    }

    function bindReviewModeStep() {
        bindChoices('data-runtime-mode', 'runtimeMode');
        bindStateInput('skills-repo-path', 'skillsRepoPath');
        syncCurrentStepActionState();
    }

    function bindBudgetStep() {
        BUDGET_FIELDS.forEach(({ inputId, stateKey }) => bindStateInput(inputId, stateKey));
        syncCurrentStepActionState();
    }

    // One atomic completion on every host (D-8); only shell notification differs.
    // Separate settings/runtime-mode writes could leave a half-saved installation.

    const ONBOARDING_COMPLETE_ENDPOINT = '/api/onboarding/complete';

    function announceCompletion(result) {
        const restartRequired = Boolean(result?.restart_required);
        const runtimeMode = trim(result?.runtime_mode) || trim(state.runtimeMode) || 'advanced';
        if (window.parent && window.parent !== window) {
            // Target our own origin explicitly (paired with the receiver's
            // origin check) instead of broadcasting to any embedding page.
            const targetOrigin = window.location.origin === 'null'
                ? (window.parent?.location?.origin ?? '*')
                : window.location.origin;
            window.parent.postMessage({
                type: 'ouroboros:onboarding-complete',
                restart_required: restartRequired,
                runtime_mode: runtimeMode,
                runtime_label: runtimeModeLabel(runtimeMode),
                restart_offered: Boolean(result?.offeredAccess),
            }, targetOrigin);
            return;
        }
        if (window.pywebview?.api?.onboarding_finished) {
            // An older desktop app's setup window: that launcher owns both this
            // window and the managed server process, so it closes the window and
            // recycles the server itself. A current app has no such method.
            window.pywebview.api.onboarding_finished({
                ok: true,
                restart_required: restartRequired,
                runtime_mode: runtimeMode,
            });
            return;
        }
        // PLAIN BROWSER TAB. The main page carries out the restart a first setup is
        // offered (onboarding_overlay.js). Without the offer navigating cannot discharge
        // it: the owner would land in an app running another Access than the one just
        // chose, with nothing saying so.
        if (restartRequired && !result.offeredAccess) {
            Object.assign(state, { saving: false, completedRestartMode: runtimeMode });
            render();
            return;
        }
        window.location.replace('/');
    }

    let checkOwner = 0;   // the newest "Check status"; an older one's answer is never acted on

    async function checkSaveStatus() {
        // The completion's answer did not say what happened (503 `settings_save_timeout`, `saved: null`, a lost or unreadable
        // reply). Read back THIS attempt by the id the wizard sent, never the readiness probe a provider saved earlier already
        // passes: only its own receipt completes, exactly as the reply would have; a recorded failure shows as that reply
        // would have; stored-but-finishing and unconfirmed keep the draft and send nothing.
        if (state.saving || !state.saveAttempt) return;
        const owner = ++checkOwner;
        const attempt = state.saveAttempt;
        state.error = '';
        render();
        const outcome = await readCompletionAttempt(attempt);
        // Retry save (a new attempt), a newer check or leaving the page retired this answer: it touches nothing of theirs.
        if (disposed || owner !== checkOwner || attempt !== state.saveAttempt) return;
        if (!['completed', 'failed'].includes(outcome.state)) { state.error = outcome.text; return render(); }
        if (outcome.state === 'completed' && state.saveAttemptDraft !== JSON.stringify(completionPayload())) {
            // That save is confirmed, but the values shown changed after it was sent: its receipt does not complete them.
            Object.assign(state, { saveAttempt: '', saveAttemptDraft: '', error: EARLIER_SAVE_OTHER_VALUES_TEXT });
            return render();
        }
        // Acted on as the save's own reply is: Start/Retry stay held, as in saveWizard, until it has settled.
        state.saving = true;
        render();
        if (outcome.state === 'failed') return showCompletionFailure(outcome.failure);
        // Its staged language needs the settings lock the finishing save may still hold: while that writer answers busy, stay with the draft so the next check applies it.
        if (!(await applyStagedLanguage())) {
            state.saving = false;
            state.error = 'Setup is saved. The interface language is still being applied — check again in a moment. If this repeats, choose English or a code such as pt-BR in the control above and check again.';
            return render();
        }
        state.saveAttempt = '';
        await agentsStep?.disposeForCompletion();
        agentsStep = null;
        if (!disposed) announceCompletion(outcome.receipt);
    }

    async function completeOnboardingAtomically(payload) {
        // The atomic completion (D-8): server-side fresh-install proof, the
        // structural provider gate, optional agent-preset compilation, a single
        // persist, then supervisor start. ONE reader for every answer — typed
        // refusal, success envelope, a body that will not parse (unknown, never
        // `{}`), none at all — node-tested in onboarding_agents_step.js.
        // A Main on a server engine: what goes there is confirmed in the shared dialog (recipient_disclosure.js reads
        // the refusal's own code and preview), and the same Start goes again with the answer; Cancel sends nothing.
        return withRecipients(async (confirmation) => {
            const answer = await postCompletion(ONBOARDING_COMPLETE_ENDPOINT,
                confirmation ? { ...payload, [CONFIRMATION_FIELD]: confirmation } : payload);
            if (answer.failure) throw Object.assign(new Error(answer.failure.message), answer.failure);
            return answer.receipt;
        });
    }

    // The summary step's Language control stages its choice (a write before completion would create settings.json ahead of the
    // transaction and disqualify the fresh-install defaults); it goes through the one writer once the save is KNOWN to have landed.
    // Answers false only when that writer was busy (HTTP 503: another save holds the settings document) — the one failure a retry fixes.
    async function applyStagedLanguage() {
        const choice = trim(state.languageChoice);
        if (!choice) return true;
        try { await saveLanguageChoice(choice); state.languageChoice = ''; return true; } catch (error) { console.warn('onboarding: language not applied yet; choose it in Settings → Appearance', error); return error?.status !== 503; }
    }

    async function saveWizardPayload(payload) {
        const result = await completeOnboardingAtomically(payload);
        await applyStagedLanguage();
        await agentsStep?.disposeForCompletion();
        agentsStep = null;
        announceCompletion(result);
    }

    async function skipAgentDefaults() {
        if (state.saving || state.preparingRecovery) return;
        const error = validateModelsStep();
        if (error) { navigateStep('models'); state.error = error; return syncCurrentStepActionState(); }
        Object.assign(state, { preparingRecovery: true, error: '' });
        syncCurrentStepActionState();
        const ready = await agentsStep?.setSkipPresets(true);
        if (disposed) return;
        state.preparingRecovery = false;
        if (!ready) { // a failed recovery must not latch the wizard (no reload in the desktop window): keep Finish and the Skip agent defaults retry
            state.error = agentsStep?.previewSaid || 'Reviewer assignments could not be prepared. Retry before saving.';
            void agentsStep?.setSkipPresets(false);
        }
        refreshSummary(); // Show the list without agent defaults; only the next explicit Start saves.
    }

    async function saveWizard() {
        if (state.saving || state.preparingRecovery) return;
        const providersError = validateProvidersStep();
        const modelsError = validateModelsStep();
        const budgetError = validateBudgetStep();
        agentsStep?.noteSaveAttempt?.();
        const needsPreview = agentsStep && !agentsStep.generatedPreviewReady;
        state.error = providersError || modelsError || budgetError
            || (needsPreview && (agentsStep.previewPending ? waitingForPreview : agentsStep.failedPrograms.length && CHOOSE_ABOVE)) || agentsStep?.validateSubagents?.()?.[0] || (needsPreview
                ? fmt(`Available subagents could not be refreshed from your latest setup choices${agentsStep.previewError ? ': {error}' : '.'}`, { error: agentsStep.previewError }) : '');
        if (state.error) { syncCurrentStepActionState(); return agentsStep?.revealRefusal(); }
        state.saving = true;
        agentsStep?.retirePreview();
        // This save supersedes an earlier unknown one, so a late answer to that never confirms this one,
        // and it retires a check still reading that one.
        const earlier = { attempt: state.saveAttempt, draft: state.saveAttemptDraft };
        state.saveAttempt = '';
        checkOwner += 1;
        render();
        const attempt = completionAttemptId();
        const sent = completionPayload();
        starts.push(sent);
        const draft = JSON.stringify(sent);
        const payload = { ...sent, ...agentsStep?.assignmentGuard, ...agentsStep?.generatedRoster, attempt_id: attempt, client_surface: startSurface(state.languageChoice) };  // not in `sent`: a re-read is no owner edit
        try {
            await saveWizardPayload(payload);
            starterSkills.destroy();
        } catch (error) {
            await showCompletionFailure(error, { attempt, draft }, earlier);
        }
    }

    const assignmentsMoved = () => state.assignmentsMoved || agentsStep?.previewFailure?.code === 'settings_changed_elsewhere';
    async function reloadSavedAgents() {  // the one press that drops the agent draft; Start then waits for the fresh read
        const ready = await agentsStep?.reloadSavedAgents();
        if (disposed) return;
        Object.assign(state, { assignmentsMoved: !ready,
            error: ready ? 'Saved agents reloaded. Check them under Models → Available subagents, then start.' : agentsStep?.previewSaid || '' });
        render();
    }

    // The wizard STAYS OPEN with the real reason. A typed preset refusal wrote nothing, so the offered escape is
    // honest: finish without the agent defaults and keep everything editable in Settings. An unknown outcome keeps
    // its attempt for "Check status"; a refusal that wrote nothing keeps the earlier unknown one, and says so.
    async function showCompletionFailure(error, sent = {}, earlier = {}) {
        const notice = completionFailureNotice(error);
        if (notice.saved) await applyStagedLanguage();   // the settings landed (a later step failed): the staged language goes with them
        state.saving = false;
        const named = agentsStep?.noteStartRefusal(error), text = named ? unsavedChoice : notice.text;
        if (notice.code === 'settings_changed_elsewhere') state.assignmentsMoved = true;
        const kept = notice.saveUnknown ? sent : (notice.saved === false && earlier.attempt ? earlier : {});
        state.saveAttempt = kept.attempt || '';
        state.saveAttemptDraft = kept.draft || '';
        if (notice.code === 'starter_source_changed') void starterSkills.reconfirm(error?.items);
        state.error = kept === earlier ? fmt('{error} — {kept}', { error: text, kept: { own: EARLIER_SAVE_KEPT_TEXT } }) : notice.authored && !named ? { raw: text } : text;
        render();
        if (named) agentsStep.revealRefusal();
    }

    // The one press that reads accounts, model sources, models and the preview again; it saves nothing.
    async function retryAccess() {
        await Promise.allSettled([agentsStep?.refreshStatus(), discovery.sources({ force: true }), discovery.full(),
            agentsStep?.refreshSubagentsPreview({ force: true })]);
        if (!disposed) syncCurrentStepActionState();
    }

    function bindEvents() {
        if (state.completedRestartMode) {
            document.getElementById('open-app-btn')?.addEventListener('click', () => {
                window.location.replace('/');
            });
            return;
        }
        bindClearButtons();
        // Bind every disclosure independently; keeping only the first one
        // loses later groups and the position of their draft on Back.
        const collapseStateKeys = {
            'api-access': 'apiAccessOpen', 'api-budget': 'apiBudgetOpen',
            'more-providers': 'moreProvidersOpen', 'local-model': 'localSourceOpen',
            subagents: 'subagentsOpen',
        };
        root.querySelectorAll('[data-collapse]').forEach((details) => {
            const key = collapseStateKeys[details.dataset.collapse];
            if (key) details.addEventListener('toggle', () => { state[key] = details.open; });
        });
        document.getElementById('back-btn')?.addEventListener('click', previousStep);
        document.getElementById('next-btn')?.addEventListener('click', () => {
            if (state.currentStep === 'summary') saveWizard();
            else nextStep();
        });
        document.getElementById('skip-presets-btn')?.addEventListener('click', skipAgentDefaults);
        document.getElementById('check-save-btn')?.addEventListener('click', checkSaveStatus);
        document.getElementById('reload-agents-btn')?.addEventListener('click', reloadSavedAgents);
        document.getElementById('quick-start-btn')?.addEventListener('click', reviewAndStart);
        document.getElementById('onboarding-access-retry')?.addEventListener('click', retryAccess);
        if (state.currentStep === 'accounts') { bindProvidersStep(); bindAgentsStep(); }
        if (state.currentStep === 'models') bindModelsStep();
        if (state.currentStep === 'review_mode') bindReviewModeStep();
        if (state.currentStep === 'consciousness') consciousness.bind(root);
        if (state.currentStep === 'budget') bindBudgetStep();
        if (state.currentStep === 'summary') summary.bind(root);
        agentsStep?.bindPrograms();
        syncCurrentStepActionState();
    }

    applyModelDefaults();
    root.addEventListener('focusin', clearFooterOnFocus);
    window.addEventListener('ouro:language-changed', paintGaps);
    window.addEventListener('pagehide', (event) => {
        if (event.persisted) return;
        disposed = true;
        root.removeEventListener('focusin', clearFooterOnFocus);
        window.removeEventListener('ouro:language-changed', paintGaps);
        disposeLanguage?.();
        discovery.dispose();
        modelRoles.destroy();
        connectionsEditor?.destroy();
        disposeErrorFade?.();
        footerObserver?.disconnect();
        resetSecretReveals(root);
        starterSkills.destroy();
    });
    render();
})();
