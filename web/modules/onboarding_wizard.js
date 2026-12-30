// First-run setup: the draft, the order of its four steps, the checks a way forward runs, the model proposals nobody
// sees, and the one Start. The sheet draws what stands around a step (onboarding_sheet.js); each step draws its own body
// (onboarding_signin.js, onboarding_starter_skills.js, onboarding_limits.js, onboarding_summary.js) and shares `env`.
import { accountRows } from './claudexor_status_store.js';
import { startSurface } from './client_surface.js';
import {
    EARLIER_SAVE_KEPT_TEXT, EARLIER_SAVE_OTHER_VALUES_TEXT, WITH_HELPERS, completionAttemptId, completionFailureNotice,
    heldModelPreview, onboardingSettingsDraft, postCompletion, readCompletionAttempt,
} from './onboarding_agents_step.js';
import { createLimitsStep } from './onboarding_limits.js';
import { createSheet } from './onboarding_sheet.js';
import { createSigninStep } from './onboarding_signin.js';
import { createStarterSkillsStep, starterDraftHasKey } from './onboarding_starter_skills.js';
import { createSummaryStep } from './onboarding_summary.js';
import { planName, startDraft, wayOfMain, withoutOtherWays } from './onboarding_way.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { saveLanguageChoice } from './settings_language.js';
import { fmt, tx } from './i18n.js';
import { installAltMenuSuppression, installDesktopShellLinkInterceptor } from './ui_helpers.js';
import { modelRoleMap, setupTiers, tierMapKey } from './model_role_values.js';
import { ALLOW_EMPTY_REVIEW_POOL } from './subagents_settings.js';
import { MODEL_PROCESSING_PREFERENCES_KEY, apiConnections, configuredApiProviders, connectionDefaults, connectionParts,
    isSubscriptionSource, kindServesModels, parseModelSource, setupProviderProfile, subscriptionSlotDefaults } from './route_editor_primitives.js';
import { createScopedModelCatalog, mergeModelCatalog, summarizeReadErrors } from './settings_catalog.js';
import { KIMI_CODE } from './kimi_code_preset.js';
import { createFlatKeyChoices } from './settings_provider_cards.js';
import { resetSecretReveals } from './settings_secrets.js';
import { checkerReads, checkerUses } from './settings_policy.js';
import { withRecovery } from './processing_recovery.js';

// One model of one source, however its route is spelled.
const sameModel = (a, b) => { const [one, other] = [a, b].map(parseModelSource); return one.source === other.source && one.model === other.model; };

/** The four bodies; a test hands in its own. */
const BODIES = { signin: createSigninStep, skills: createStarterSkillsStep, limits: createLimitsStep, summary: createSummaryStep };

/** Run setup in `root` from the served `bootstrap`; it ends by leaving the page. */
export function startSetup({ bootstrap, root, bodies = BODIES, ask }) {
    // The served document needs its own menu-key binding, and sign-in links must work inside the embedded WebView:
    // when framed, the pywebview bridge lives on the PARENT window; the installer finds it lazily.
    installAltMenuSuppression();
    installDesktopShellLinkInterceptor();
    const contract = bootstrap.contract || {};
    const FRESH = bootstrap.freshInstall === true;
    // A settings file can stand before the first setup (a language or a window chosen, a container's own): nothing has run
    // there yet, so the helpers' list is still this setup's to save, or the first start would make one up by itself.
    const FIRST = FRESH || bootstrap.consciousnessOffer?.offered === true;
    const served = bootstrap.stepOrder || (contract.steps || []).map((step) => step.id);
    const ORDER = ['accounts', 'skills', 'budget', 'summary'].filter((id) => served.includes(id));
    const META = Object.fromEntries((contract.steps || []).map((step) => [step.id, step]));
    const PROVIDER_FIELDS = contract.providerFields || [];
    const PROFILES = contract.providerProfiles || {};
    const SLOTS = contract.modelSlots || [];
    const INITIAL = bootstrap.initialState || {};
    const trim = (value) => String(value || '').trim();

    const state = {
        ...INITIAL,
        currentStep: ORDER[0],
        error: '',
        saving: false,
        way: null,  // the way that succeeded last in this run; null: who thinks is what setup opened with
        modelAccounts: modelRoleMap(INITIAL.modelAccounts),
        modelContextWindows: modelRoleMap(INITIAL.modelContextWindows),
        // What the sign-in step OBSERVED (never a guess): the connected programs, and of them those a model can use.
        agentsConnected: [],
        modelsConnected: [],
        allowNoReviewers: false,
        failure: null,  // the last refused Start, `{ code, text }`
        listProposed: false,  // the helpers' list is a proposal of the preview, no saved one
        assignmentsMoved: false,  // Start was refused: saved agents or engines changed after setup read them
        // The id of the last save whose outcome is unknown (503 `settings_save_timeout`, a lost or
        // unreadable answer): "Check status" reads back exactly that attempt instead of a blind retry
        // (a second write over an unknown first). Any new explicit save replaces it; one refused before
        // writing anything hands it back. `saveAttemptDraft` is the values that attempt carried.
        saveAttempt: '',
        saveAttemptDraft: '',
        saveAttemptEdited: false,  // the person changed something since: a list that only came late is no edit
        receipt: null,  // the save is known to have landed and only its language still waits for the settings' writer
        // Set once completion SUCCEEDED but the receipt says the saved Access needs a restart, in the one shell that
        // cannot restart anything.
        completedRestartMode: '',
        // The role tiers as setup read them: Start is bound to that read (`role_tiers_if_unchanged`). Beside a kept old
        // tier the roles start from the map its reader fills after (`retainedTier.launch`).
        tierChoices: [],
    };
    if (state.retainedTier) state.modelProcessingPreferences = modelRoleMap(state.retainedTier.launch);
    const tierBase = tierMapKey(state.modelProcessingPreferences);

    // A built-in key's own choice (OpenAI's API) joins the draft beside its key (settings_provider_cards.js).
    // The sign-in step draws them over its own form (`choicesOf`): what is pressed there is the draft's only once used.
    const choicesOf = (form, onChange = () => {}) => createFlatKeyChoices({ state: form, initial: INITIAL, providerFields: PROVIDER_FIELDS, onChange,
        held: (kind, key) => checkerUses(bootstrap.deployment, kind) || checkerReads(bootstrap.deployment, key) });
    const keyChoices = choicesOf(state);
    function draftSettings() {
        const { OUROBOROS_SKILLS_REPO_PATH: _folder, ...draft } = onboardingSettingsDraft({ state, providerFields: PROVIDER_FIELDS, modelSlots: SLOTS, trim });
        return { ...draft, ...keyChoices.draft() };  // the folder of own skills is Settings'
    }
    const opened = { ...draftSettings(), LOCAL_MODEL_PORT: INITIAL.localPort };
    const starts = [];  // what each Start of this page sent: a key typed for one and taken out before the next is still cleared

    let sheet = null, signin = null;  // made below, once everything they are given stands
    const agents = () => signin?.agents;

    // ---- The roles nobody sees -------------------------------------------------------------------------------------
    // What we proposed, per slot: seeded with the slots no document or operator variable sets (#2969). Only one still
    // holding it takes a later proposal: a saved value, blank included, stays. A new way makes Main ours again.
    const automatic = new Set(INITIAL.automaticModels || []);
    let proposed = Object.fromEntries([...automatic].map((key) => [key, INITIAL[key]]));
    let previewed = {};  // what a preview put into a slot: one still holding it is asked again (an updated catalog proposes anew)
    const ours = (key) => key in proposed && state[key] === proposed[key];
    const asked = ({ stateKey }) => ours(stateKey) && previewed[stateKey] === state[stateKey];
    const proposing = () => FRESH || Boolean(state.way);  // where setup ran before nothing moves by itself until a way is chosen
    const mayPropose = (slot) => proposing() && ours(slot.stateKey) && (slot.slot !== 'vision' || !localSlot('main'));
    const flags = (mode) => (contract.localRoutingModes || []).find((entry) => entry.value === mode)?.flags || [];
    const hasLocalModel = () => trim(state.localSource).length > 0;
    function localSlot(slot) {
        return hasLocalModel() && flags(state.localRoutingMode)[['main', 'light', 'consciousness', 'fallback'].indexOf(slot)] === true;
    }
    const connections = () => apiConnections(draftSettings(), PROFILES);
    const profile = () => setupProviderProfile(draftSettings(), PROFILES, hasLocalModel());

    function proposeModels(valueOf, seen = {}) {
        for (const slot of SLOTS.filter(mayPropose)) {
            const value = valueOf(slot);
            if (value !== undefined) state[slot.stateKey] = proposed[slot.stateKey] = seen[slot.stateKey] = value;
        }
    }

    // The roles beside Main: a plan's Main (or a membership key's) brings in no paid role, any other takes its own
    // connection's defaults. A Light or Vision on Main's own source stays.
    function followMain() {
        const main = state.mainModel;
        const plan = subscriptionSlotDefaults(main, state.lightModel, { localMain: localSlot('main'), localFallback: localSlot('fallback'), connections: connections() });
        const kind = state.way?.kind === 'key' || state.way?.kind === 'server' ? connectionParts(state.way.source).kind : profile();
        const defaults = plan || connectionDefaults(bootstrap.modelDefaults, kind, draftSettings(), PROFILES, main, keyChoices.profileOf).defaults;
        const visionStays = plan && isSubscriptionSource(parseModelSource(state.visionModel).source);
        proposeModels(({ slot }) => (['light', 'fallback', ...(visionStays ? [] : ['vision'])].includes(slot) ? defaults[slot] || '' : undefined));
    }

    // Main as it was saved, where it runs on `source`; '' where nobody has chosen one there.
    const savedMain = (source) => (!automatic.has('mainModel') && parseModelSource(INITIAL.mainModel).source === source ? trim(INITIAL.mainModel) : '');
    // Main on another source than the saved one: what was pinned for that (an account, a window) goes, also from the
    // roles that follow Main. `chosen`: a person's own choice, the saved one or a model picked here; no proposal replaces it.
    function takeMain(value, chosen = false) {
        if (parseModelSource(value).source !== parseModelSource(INITIAL.mainModel).source) {
            for (const { slot, stateKey } of SLOTS) {
                if (slot === 'main' || !trim(state[stateKey])) { delete state.modelAccounts[slot]; delete state.modelContextWindows[slot]; }
            }
        }
        state.mainModel = value;
        delete proposed.mainModel;
        delete previewed.mainModel;
        if (chosen) return;
        proposed.mainModel = value;
        if (automatic.has('mainModel')) previewed.mainModel = value;
    }

    // ---- The one choice of who thinks -----------------------------------------------------------------------------
    // What the engine offers: which plans think here, and one plan's own list of models.
    const catalog = createScopedModelCatalog({ onUpdate(query, data) {
        if (query !== 'view=sources') return;
        sourceRead = mergeModelCatalog(sourceRead, data);
        adoptSources();
        sync();
    } });
    const readSources = () => catalog.read('view=sources', { force: true });
    // Each plan's own list as it was last read, `{ rows, error }`; `rows` null while it is out or could not be read.
    const lists = {};
    async function readList(source) {
        lists[source] ??= { rows: null, error: '' };
        const read = await catalog.read(`source_id=${encodeURIComponent(source)}`, { force: true });
        const rows = (read?.items || []).filter((row) => row.value && parseModelSource(row.value).source === `subscription:${source}`);
        const error = summarizeReadErrors(read?.errors);
        lists[source] = { rows: rows.length || !error ? rows : null, error };
    }
    const harnessOf = (source) => (sourceRead.model_sources || []).find((entry) => entry.id === source)?.credentialHarness || source;  // the program a plan signs in through
    // Of that list, what an account that is signed in here and switched on offers: another account's models are not his.
    function offered(source) {
        const harness = harnessOf(source), accounts = accountRows(agents()?.snapshot).filter((row) => row.harness === harness);
        const on = new Set(accounts.filter((row) => row.enabled && row.status?.verification === 'passed' && kindServesModels(row.credential_kind)).map((row) => row.profile_id));
        return (lists[source]?.rows || []).filter(({ credential_profile_id: at }) => !at || !accounts.length || on.has(at));
    }
    const offers = (source, model, pin = '') => Boolean(model) && offered(source).some((row) => sameModel(row.value, model)
        && (!pin || !row.credential_profile_id || row.credential_profile_id === pin));
    let thinkRun = 0;
    // The way that thought last. Another one that has come begins with every helper again; one that was only tried, or
    // another model of the same way, leaves what was left out.
    let came = null;
    const wayKey = () => { const now = thinking(); return now ? `${now.kind} ${now.source || ''}` : ''; };
    async function think(way) {
        const run = ++thinkRun;
        came ??= wayKey();
        Object.assign(state, withoutOtherWays(state, INITIAL, way, PROVIDER_FIELDS));
        state.localRoutingMode = way?.kind === 'local' ? 'all' : !way || !flags(INITIAL.localRoutingMode)[0] ? INITIAL.localRoutingMode : 'cloud';
        proposed = Object.fromEntries([...automatic].map((key) => [key, state[key] = INITIAL[key]]));
        previewed = {};
        Object.assign(state, { mainModel: INITIAL.mainModel, modelAccounts: modelRoleMap(INITIAL.modelAccounts), modelContextWindows: modelRoleMap(INITIAL.modelContextWindows),
            way: way && { ...way, state: 'ready', error: '' } });
        const settled = (error = '') => {
            if (state.way) Object.assign(state.way, { state: error ? 'failed' : 'ready', error });
            edited();
            const before = came;
            if (!error) came = wayKey();
            void agents()?.setWithout(came === before ? {} : WITH_HELPERS);
            return { ok: !error, error };
        };
        if (!way) return settled();
        if (way.kind === 'subscription') {
            state.mainModel = proposed.mainModel = '';  // the pins stay until it is known what Main moves to
            state.way.state = 'reading';
            edited();
            await Promise.all([readList(way.source), readSources(), agents()?.refreshStatus?.()]);
            // The accounts may have been read before the one that was just signed in: once more.
            if (lists[way.source].rows?.length && !offered(way.source).length) await agents()?.refreshStatus?.();
            if (disposed || run !== thinkRun) return { ok: false, error: '' };
            // One whose limit is reached offers its models too, after those that can answer now.
            const all = offered(way.source), free = all.filter((row) => row.availability !== 'unavailable'), rows = free.length ? free : all;
            const names = [...new Map(rows.map((row) => [row.value, row.name || row.id || row.value]))];
            const own = [way.model, savedMain(`subscription:${way.source}`)].find((value) => offers(way.source, value));
            const model = own || rows.find((row) => row.is_default)?.value || (names.length === 1 ? names[0][0] : '');
            if (!model) {
                if (names.length) state.way.choices = names;
                return settled(names.length ? 'Pick the model I should think with.' : lists[way.source].error || `${way.name || planName(way.source)} lists no model yet. Try again.`);
            }
            takeMain(model, Boolean(own));
            if (!offers(way.source, model, state.modelAccounts.main)) delete state.modelAccounts.main;
        } else if (way.kind === 'local') {
            proposeModels(({ slot }) => (slot === 'main' ? bootstrap.modelDefaults?.local?.main || state.mainModel : undefined));
        } else {
            const { kind } = connectionParts(way.source);
            const own = way.model || savedMain(way.source);
            takeMain(own || connectionDefaults(bootstrap.modelDefaults, kind, draftSettings(), PROFILES, `${way.source}::`, keyChoices.profileOf).defaults.main || '', Boolean(own));
            if (!state.mainModel) return settled('Name the model to use.');
        }
        followMain();
        return settled();
    }

    /** Who thinks now; `state` is 'ready' only while that way can really answer. */
    function thinking() {
        const localName = trim(state.localFilename) || trim(state.localSource).split(/[\\/]/).at(-1);
        const read = { localName, sources: sourceRead.model_sources || [], profiles: PROFILES, connections: connections() };
        const opening = wayOfMain(INITIAL.mainModel, { ...read, local: hasLocalModel() && flags(INITIAL.localRoutingMode)[0] === true });
        const before = FRESH || automatic.has('mainModel') ? null : opening;
        if (!state.way) {
            const error = opening ? mainProblem() : '';
            // Where nobody has named a Main it is the shipped route: he thinks at once only by a key that is there already.
            if (!opening || (automatic.has('mainModel') && error)) return null;
            // A saved plan stays as it is while its account or its list is not read; only what was read is a word on it.
            const plan = opening.kind === 'subscription' && !opening.remote, away = plan && agents()?.accountsKnown === false;
            const list = lists[opening.source], open = away || (plan && !error && !list?.rows);
            return { ...opening, state: open ? 'reading' : error ? 'failed' : 'ready', error, before: null,
                unread: open && (away ? accountsFailed() : Boolean(list?.error)), unlisted: !open && Boolean(error) && plan && signedPlan(opening.source) };
        }
        const shown = state.way.kind === 'local' ? { name: localName } : { name: planName(state.way.source, read.sources) };
        const error = state.way.error || (state.way.state === 'ready' ? mainProblem() : '');
        // Signed in, its account not read yet; a read that failed is said, and asked for again.
        const unread = error && !state.way.error && state.way.kind === 'subscription' && agents()?.accountsKnown === false;
        const failed = unread && accountsFailed() && fmt('I could not read your {name} account just now.', { name: shown.name });
        return { ...shown, ...state.way, model: state.mainModel, state: unread && !failed ? 'reading' : error ? 'failed' : state.way.state, error: unread ? failed || '' : error,
            before: before && (before.kind !== state.way.kind || before.source !== state.way.source) ? before : null };
    }

    const accountsFailed = () => !['ok', 'unread'].includes(agents()?.reads?.accounts || 'unread');  // it was asked and there is no answer
    const signedPlan = (source) => modelSources.some((entry) => entry.id === source);

    // Why the chosen Main cannot answer: its plan is not signed in or does not offer that model, its key is off or gone.
    function mainProblem() {
        if (localSlot('main')) return '';
        if (!trim(state.mainModel)) return 'Choose how I think first.';
        const way = wayOfMain(state.mainModel, { sources: sourceRead.model_sources || [], profiles: PROFILES, connections: connections() });
        if (way.remote) return '';  // another computer's engine answers for itself (server_runtime.has_remote_provider)
        const { source } = parseModelSource(state.mainModel);
        if (way.kind === 'subscription' && signedPlan(way.source) && lists[way.source]?.rows && !offers(way.source, state.mainModel, state.modelAccounts.main)) {
            return fmt('{name} does not offer {model} here now.', { name: way.name, model: parseModelSource(state.mainModel).model });
        }
        const ready = way.kind === 'subscription' ? signedPlan(way.source)
            : connections().some((entry) => entry.id === source && entry.enabled && entry.configured);
        return ready ? '' : `${way.name} is not connected here.`;
    }

    // ---- The preview: helpers, reviewers and roles for this draft, asked in the background -------------------------
    function sentTiers(draft) {
        const token = state.role_tiers_if_unchanged;
        const tiers = setupTiers(draft, SLOTS, localSlot, { token, base: tierBase, retained: state.retainedTier, chosen: state.tierChoices });
        const sent = startDraft(tiers, opened, starts, { fresh: FRESH });
        // A key replacement or a switch to Local can end Fast without changing any model id.
        if (typeof token === 'string' && ('OUROBOROS_CONNECTIONS' in sent || 'LOCAL_ROUTING_MODE' in sent
            || PROVIDER_FIELDS.some(({ settingKey }) => settingKey in sent))) sent.role_tiers_if_unchanged = token;
        return sent;
    }
    const proposals = () => (proposing() ? { propose_models: SLOTS.filter((slot) => ours(slot.stateKey)).map((slot) => slot.settingKey) } : {});
    function previewDraft() {
        const draft = draftSettings(), slots = SLOTS.filter(mayPropose), { skip, leftOut } = agents()?.without || WITH_HELPERS;
        // Asked for anew only where the request will read Main's own plan: a key's or a local model's sees the held Main,
        // and so does a plan left out as a helper, which proposes nothing.
        if (state.way?.kind === 'subscription' && agents()?.declaration().subscriptionsConnected && !skip && !leftOut.includes(harnessOf(state.way.source))) {
            slots.filter(asked).forEach((slot) => { draft[slot.settingKey] = ''; });
        }
        return sentTiers({ ...draft, ...(proposing() ? { propose_models: slots.map((slot) => slot.settingKey) } : {}) });
    }
    // Main is the way chosen here, whatever a preview proposes: a plan signed in for the helpers never becomes it, and
    // proposals made around another model of the same plan are not his either. A local model is Main under the shipped
    // route, which the host takes for one nobody chose.
    const foreign = (settings) => Boolean(settings?.OUROBOROS_MODEL) && (!state.way || state.way.kind === 'local'
        || settings.OUROBOROS_MODEL !== state.mainModel);
    function heldPreview(request, answer) {
        const held = Object.fromEntries(SLOTS.map(({ settingKey, stateKey }) => [settingKey, trim(state[stateKey])]));
        const open = foreign(answer?.model_settings) ? [] : SLOTS.filter(mayPropose).map(({ settingKey }) => settingKey);
        return heldModelPreview({ ...held, ...request }, answer, held, new Set(open), [],
            (draft) => sentTiers({ ...draft, [MODEL_PROCESSING_PREFERENCES_KEY]: state.modelProcessingPreferences }));
    }
    function adoptPreview(response) {
        state.listProposed = response.source === 'onboarding_default';  // else the install's own, shown and kept as it is
        state.assignmentsMoved = false;  // this answer read the saved agents anew
        const settings = response.model_settings;
        if (settings && !foreign(settings)) {
            proposeModels((slot) => settings[slot.settingKey], previewed);
            if (state.way?.kind === 'subscription') followMain();
        }
        state.spendGaps = response.known_spend_gaps;  // what this draft's limits cannot count
        state.partlyCounted = response.partly_counted_spend;
    }

    // ---- What was read --------------------------------------------------------------------------------------------
    let disposed = false;
    let sourceRead = {};
    let modelSources = [];
    function adoptSources() {
        modelSources = (sourceRead.model_sources || []).filter((source) => state.modelsConnected.includes(source.credentialHarness));
        // The plan that is saved as Main is asked for its list once: whether it still offers that model.
        const saved = !state.way && !automatic.has('mainModel') && !localSlot('main') && wayOfMain(state.mainModel);
        if (saved && saved.kind === 'subscription' && !saved.remote && signedPlan(saved.source) && !lists[saved.source]) void readList(saved.source).then(sync);
    }
    const hasApi = () => configuredApiProviders(draftSettings(), PROFILES).length > 0;
    // Models are reached through plans and Kimi Code membership keys alone: no key that bills by use, so Consciousness
    // spends quota (a Kimi key is told apart by its profile, never by its name).
    function quotaOnly() {
        const keys = connections().filter((row) => row.enabled && row.configured);
        return keys.every((row) => row.profile === KIMI_CODE.profile) && (keys.length > 0 || modelSources.length > 0);
    }
    const roster = () => agents()?.availableSubagents;
    const helpersAreOurs = () => FIRST || proposing();  // else setup ran before and nothing here touched them
    /** What about the helpers waits for a word before Start (`refusal`, onboarding_agents_step.js); null for nothing. A Main
     *  without access is no such question: going on without helpers does not mend it. */
    function question() {
        const refused = helpersAreOurs() && agents()?.refusal;
        return refused && refused.code !== NO_MAIN ? refused : null;
    }

    // ---- The steps ------------------------------------------------------------------------------------------------
    const env = {
        bootstrap, contract, state, initial: INITIAL, fresh: FRESH, saved: opened, root, choicesOf, readSources, localSlot,
        draft: draftSettings, edited, sync, think, thinking, harnessOf,
        repaint: (move = '') => show(move),
        go: (id) => press('step', id),
        failure: () => state.failure,
        facts: () => ({ api: hasApi(), subscription: modelSources.length > 0, quota: quotaOnly(), local: hasLocalModel(), profile: profile(),
            sources: sourceRead.model_sources || [], draft: draftSettings(), catalog: roster(),
            agents: { snapshot: agents()?.snapshot, catalogKnown: Boolean(agents()?.catalogKnown), previewError: agents()?.previewError || '', unchecked: Boolean(agents()?.unchecked),
                question: question(), without: agents()?.without || WITH_HELPERS, asking: trying || Boolean(agents()?.previewPending), ready: Boolean(agents()?.generatedPreviewReady) },
            thinks: thinking() }),
        recover: {
            goWithout, askAgain,
            allowNoReviewers(on = true) { state.allowNoReviewers = Boolean(on); state.failure = null; edited(); },
            mainAtDefaultSpeed() {
                state.modelProcessingPreferences = { ...state.modelProcessingPreferences };
                delete state.modelProcessingPreferences.main;
                if (!state.tierChoices.includes('main')) state.tierChoices.push('main');
                state.failure = null;
                edited();
                return agents()?.refreshSubagentsPreview({ force: true });
            },
        },
        agentsOptions: {
            isVisible: () => ['accounts', 'budget'].includes(state.currentStep),
            held: () => state.saving,
            onChange(connected, models) {
                Object.assign(state, { agentsConnected: connected, modelsConnected: models });
                adoptSources();
                sync();
            },
            onStatus({ catalogChanged } = {}) {
                if (catalogChanged && state.agentsConnected.length) void readSources();
                sync();
            },
            previewPayload: previewDraft, heldPreview, setupContract: contract,
            onSetupPreview: adoptPreview,
            onPreviewStatus() {
                sync();
                if (owed && !agents()?.previewPending) { owed = false; void saveWizard({ answered: true }); }
            },
        },
    };
    signin = bodies.signin(env);
    const limits = bodies.limits(env);
    const skills = bodies.skills({ ...env, offered: ORDER.includes('skills'), open: () => press('step', 'skills'),
        keyLabels: Object.fromEntries(PROVIDER_FIELDS.map((field) => [field.settingKey, field.label])),
        draftHasKey: (key) => starterDraftHasKey(key, state, PROVIDER_FIELDS, bootstrap.secretPlaceholder) });
    const summary = bodies.summary({ ...env, limitsRows: limits.summaryRows, reads: env.facts, keySaid: (key) => signin.keySaid?.(key) || '' });
    // The list of skills and Review's row of it paint into the node a body leaves for them.
    const mountSkills = (body) => skills.mount(body.querySelector('[data-starter-skills]'));
    const STEPS = {
        accounts: signin,
        skills: { html: () => skills.html(META.skills), mount: mountSkills, rail: () => skills.rail?.() },
        budget: limits,
        summary: { html: () => summary.html(), mount: (body) => { summary.bind(body); mountSkills(body); }, sync: () => summary.refresh(sheet.body) },
    };
    const here = () => STEPS[state.currentStep];
    const each = (name) => ORDER.map((id) => STEPS[id][name]?.());

    // ---- The sheet ------------------------------------------------------------------------------------------------
    sheet = createSheet({ root, press, steps: ORDER.map((id) => ({ id, title: META[id]?.railTitle || META[id]?.title || id })),
        language: { staged: () => trim(state.languageChoice), stage: (value) => { state.languageChoice = value; } } });
    const scrolled = new Map();

    function show(move = '', { back = false } = {}) {
        each('leave');
        resetSecretReveals(root);
        const face = here().face?.() || {};
        const over = state.completedRestartMode ? restartHtml() : state.receipt ? '<h2 class="step-title">Setup is saved</h2>' : '';  // nothing here is edited any more
        sheet.show(over || here().html(), { move, back, hero: Boolean(face.hero || over),
            top: back ? scrolled.get(state.currentStep) || 0 : 0,
            mount() {
                if (state.completedRestartMode) document.getElementById('open-app-btn')?.addEventListener('click', () => { window.location.replace('/'); });
                else if (!over) here().mount(sheet.body);
            } });
        sync();
    }

    // Everything around the body follows the draft: after each edit and each late read.
    let syncing = false;
    function sync() {
        if (disposed || syncing || !sheet) return;
        syncing = true;
        try {
            if (!state.completedRestartMode) here().sync?.();
            paint();
        } finally { syncing = false; }
    }

    function paint() {
        const { currentStep } = state, index = ORDER.indexOf(currentStep), last = currentStep === 'summary';
        const face = here().face?.() || {}, forward = face.forward ?? !face.hero;
        const reached = !blocked(ORDER[1]);
        const busy = state.saving, unknown = last && Boolean(state.saveAttempt);
        const awaited = signin.waiting?.() || (owed ? fmt('Getting ready to start…') : ''), waits = Boolean(awaited);
        const text = state.error || (unknown ? 'The last save did not return a confirmed result.' : awaited);
        const foot = state.completedRestartMode ? {} : state.receipt ? {
            next: { disabled: busy, primary: true, label: 'Try again' },
            check: { disabled: busy, primary: false, label: 'Open without it' },
        } : {
            back: (index > 0 || face.back) && { disabled: busy },
            skip: forward && index < ORDER.length - 2 && { disabled: busy || waits },
            reloadAgents: last && assignmentsMoved() && { disabled: busy },
            next: forward && { disabled: busy || waits, primary: !unknown,
                label: !last ? 'Continue' : state.saving ? 'Saving...' : unknown ? 'Retry save' : 'Start Ouroboros' },
            check: unknown && { disabled: state.saving, primary: true, label: 'Check status' },
        };
        sheet.paint({ current: currentStep, foot,
            mood: state.completedRestartMode ? 'awake' : index > 0 ? currentStep : face.mood || (reached ? 'in' : 'home'),
            facts: Object.fromEntries(ORDER.map((id) => [id, id === 'accounts' && !STEPS[id].rail ? thinking()?.name : STEPS[id].rail?.()])),
            open: busy || state.receipt || state.completedRestartMode ? [] : reached ? ORDER : ORDER.slice(0, index),
            done: reached ? ORDER.slice(0, index) : [],
            said: { text: text.raw ?? text, server: Boolean(text.raw), waits } });
    }

    function restartHtml() {
        const level = (contract.runtimeModes || []).find((item) => item.value === state.completedRestartMode)?.label || 'Advanced';
        return `<div class="sheet-act">
            <h2 class="step-title">Setup saved — restart to apply it</h2>
            <p class="step-copy">${escapeHtml(level)} access applies from the next start. Until you restart Ouroboros, it keeps the access level it started with.</p>
            <button type="button" class="btn btn-primary" id="open-app-btn">Open Ouroboros now</button></div>`;
    }

    // ---- Ways forward ---------------------------------------------------------------------------------------------
    // Why `target` cannot be reached: the steps before it answer for themselves, and somebody has to think.
    function blocked(target) {
        for (const id of ORDER.slice(0, ORDER.indexOf(target))) {
            const why = STEPS[id].hold?.() || (id === 'accounts' && thinkHold());
            if (why) return { id, why };
        }
        return null;
    }
    function thinkHold() {
        const thinks = thinking();
        if (!thinks) return 'Choose how I think first.';
        // What thought before setup was opened again stays while its account is unread: nothing about it was asked here.
        // One his plan no longer lists is said and left to him: a list can be short of a model that still answers.
        if (thinks.state === 'ready' || (!state.way && (thinks.state === 'reading' || thinks.unlisted))) return '';
        return thinks.error || `Asking ${thinks.name} for its models…`;
    }

    /** The one door of every way forward: Continue, Skip to review and a step in the rail. */
    function forward(target) {
        const stop = blocked(target);
        if (stop) {
            if (stop.id !== state.currentStep) navigate(stop.id);
            state.error = stop.why;
            return sync();
        }
        if (signin.waits?.(() => forward(target))) return sync();
        // Preview is enrichment, never a gate here: it is asked in the background and Start waits for its answer.
        void agents()?.refreshSubagentsPreview({ force: true });
        navigate(target);
    }

    function navigate(id) {
        if (id === state.currentStep) return;
        owed = false;
        const back = ORDER.indexOf(id) < ORDER.indexOf(state.currentStep);
        scrolled.set(state.currentStep, sheet.body.scrollTop);
        Object.assign(state, { currentStep: id, error: '' });
        show('step', { back });
        const heading = sheet.body.querySelector('.step-title');
        heading?.setAttribute('tabindex', '-1');
        heading?.focus({ preventScroll: true });
    }

    function press(name, id) {
        if (state.saving) return undefined;
        if (state.receipt) return { next: () => land(state.receipt), check: () => land(state.receipt, { language: false }) }[name]?.();
        const index = ORDER.indexOf(state.currentStep);
        if (name === 'step') return ORDER.indexOf(id) > index ? forward(id) : navigate(id);
        if (name === 'skip') return forward('summary');
        if (name === 'next') return state.currentStep === 'summary' ? saveWizard() : forward(ORDER[index + 1]);
        if (name === 'back') { const own = here().face?.()?.back; return own ? own() : navigate(ORDER[index - 1]); }
        if (name === 'check') return checkSaveStatus();
        return reloadSavedAgents();
    }

    function edited() {
        if (!sheet) return;
        Object.assign(state, { error: '', failure: null, saveAttemptEdited: true });
        owed = false;
        each('edited');
        // A key's own choice (which OpenAI API) moves the models it proposes; Main typed or picked stays.
        if (state.way?.kind === 'key' && !state.way.model && ours('mainModel')) {
            const main = connectionDefaults(bootstrap.modelDefaults, connectionParts(state.way.source).kind, draftSettings(), PROFILES, state.mainModel, keyChoices.profileOf).defaults.main;
            if (main && main !== state.mainModel) takeMain(main);
            followMain();
        }
        agents()?.invalidateGeneratedPreview();
        sync();
    }

    // ---- Start ----------------------------------------------------------------------------------------------------
    // Everything one explicit save sends but its attempt id (the staged language is applied after, on its own): Start
    // posts it, and a confirmed attempt completes setup only while this still equals what that attempt sent.
    function completionPayload() {
        const { propose_models: _asked, ...draft } = sentTiers(draftSettings());
        const { skip, leftOut } = agents()?.without || WITH_HELPERS;
        // Completion validates this list and never replaces it. Where Ouroboros was set up before it is not this run's to
        // say, unless something about the helpers was left out here. The host's own proposal it checks once more.
        const list = (FRESH || (state.listProposed && (FIRST || skip || leftOut.length > 0)))
            && { OUROBOROS_SUBAGENTS: roster(), ...(state.listProposed && { generatedSubagents: true }) };
        return {
            ...agents()?.declaration(),  // observations are not authority: the endpoint re-proves eligibility
            ...draft,
            ...proposals(),
            ...list,
            ...(state.allowNoReviewers ? { [ALLOW_EMPTY_REVIEW_POOL]: true } : {}),
            ...limits.payload?.(), ...signin.payload?.(), ...skills.payload(),
        };
    }

    // One atomic completion on every host (D-8); only shell notification differs.
    async function announceCompletion(result) {
        const restartRequired = Boolean(result?.restart_required);
        const runtimeMode = trim(result?.runtime_mode) || trim(state.runtimeMode) || 'advanced';
        const framed = window.parent && window.parent !== window, older = window.pywebview?.api?.onboarding_finished;
        // PLAIN BROWSER TAB. The main page carries out the restart a first setup is offered (onboarding_overlay.js).
        // Without the offer navigating cannot discharge it: the owner would land in an app running another Access than
        // the one just chosen, with nothing saying so.
        if (!framed && !older && restartRequired && !result.offeredAccess) {
            Object.assign(state, { saving: false, completedRestartMode: runtimeMode });
            return show('rise');
        }
        await sheet.wake();
        if (framed) {
            // Target our own origin explicitly (paired with the receiver's origin check) instead of broadcasting to
            // any embedding page.
            const targetOrigin = window.location.origin === 'null'
                ? (window.parent?.location?.origin ?? '*')
                : window.location.origin;
            window.parent.postMessage({
                type: 'ouroboros:onboarding-complete',
                restart_required: restartRequired,
                runtime_mode: runtimeMode,
                runtime_label: (contract.runtimeModes || []).find((item) => item.value === runtimeMode)?.label || 'Advanced',
                restart_offered: Boolean(result?.offeredAccess),
            }, targetOrigin);
            return undefined;
        }
        // An older desktop app's setup window: that launcher owns both this window and the managed server process, so it
        // closes the window and recycles the server itself. A current app has no such method.
        if (older) return window.pywebview.api.onboarding_finished({ ok: true, restart_required: restartRequired, runtime_mode: runtimeMode });
        return window.location.replace('/');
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
        say('');
        const outcome = await readCompletionAttempt(attempt);
        // Retry save (a new attempt), a newer check or leaving the page retired this answer: it touches nothing of theirs.
        if (disposed || owner !== checkOwner || attempt !== state.saveAttempt) return;
        if (!['completed', 'failed'].includes(outcome.state)) return say(outcome.text);
        if (outcome.state === 'completed' && state.saveAttemptEdited && state.saveAttemptDraft !== JSON.stringify(completionPayload())) {
            // That save is confirmed, but the values shown changed after it was sent: its receipt does not complete them.
            Object.assign(state, { saveAttempt: '', saveAttemptDraft: '' });
            return say(EARLIER_SAVE_OTHER_VALUES_TEXT);
        }
        // Acted on as the save's own reply is: Start/Retry stay held, as in saveWizard, until it has settled.
        state.saving = true;
        sync();
        if (outcome.state === 'failed') return showCompletionFailure(outcome.failure);
        await land(outcome.receipt);
    }
    const say = (text) => { state.error = text; sync(); };

    /** The save is known to have landed. A staged language goes with it; its writer can be busy with another save for a
     *  moment, and then that one write is tried again, never the save. */
    async function land(receipt, { language = true } = {}) {
        Object.assign(state, { saving: true, saveAttempt: '', saveAttemptDraft: '' });
        say('');
        if (language && !(await applyStagedLanguage())) {
            Object.assign(state, { receipt, saving: false });
            show('rise');
            return say('My settings are busy, so I could not switch the language yet.');
        }
        await finish(receipt);
    }

    async function finish(receipt) {
        await agents()?.disposeForCompletion();
        if (disposed) return;
        await announceCompletion(receipt);
        skills.destroy();
    }

    // Setup's language chip stages its choice (a write before completion would create settings.json ahead of the
    // transaction and disqualify the fresh-install defaults); it goes through the one writer once the save is KNOWN to have landed.
    // Answers false only when that writer was busy (HTTP 503: another save holds the settings document) — the one failure a retry fixes.
    async function applyStagedLanguage() {
        const choice = trim(state.languageChoice);
        if (!choice) return true;
        try { await saveLanguageChoice(choice); state.languageChoice = ''; return true; } catch (error) { console.warn('onboarding: language not applied yet; choose it in Settings → Appearance', error); return error?.status !== 503; }
    }

    /** Go on without programs (`{ leftOut, skip }`), and the way back from it. Nothing is saved: the list follows, Review
     *  says what stands, and only Start saves. */
    async function goWithout(change) {
        if (state.saving) return undefined;
        edited();
        const answer = agents()?.setWithout(change);
        summary.lead(sheet.body);
        await answer;
        return agents()?.previewFailure?.code === NO_MAIN ? sayNoMain() : undefined;
    }

    let trying = false;
    /** Try again is one act: the accounts, what their plans offer now, then the helpers for both. The question and Start
     *  wait for the last of them, and a Main that is gone by then is said on the first step. */
    async function askAgain() {
        if (trying || state.saving) return undefined;
        const { kind, source } = thinking() || {}, plan = kind === 'subscription' ? source : '';
        trying = true;
        say('');
        await Promise.allSettled([agents()?.refreshStatus()]);  // first: a change it brings asks for the sources by itself
        await Promise.allSettled([readSources(), plan && readList(plan)]);
        if (plan && lists[plan]?.rows) reopenLost(plan);
        if (!disposed) await agents()?.refreshSubagentsPreview({ force: true });
        const waited = owed;
        trying = owed = false;
        if (disposed) return undefined;
        sync();
        if (state.currentStep !== 'summary') return undefined;
        if (blocked('summary') || agents()?.previewFailure?.code === NO_MAIN) return leadToMind();
        return waited ? saveWizard({ answered: true }) : undefined;
    }
    // A role proposed here from a model its plan does not list any more is open again; a model somebody chose stays.
    function reopenLost(plan) {
        for (const { slot, stateKey } of SLOTS.filter(mayPropose)) {
            if (slot === 'main' || parseModelSource(state[stateKey]).source !== `subscription:${plan}` || offers(plan, state[stateKey])) continue;
            state[stateKey] = proposed[stateKey] = previewed[stateKey] = '';
        }
    }

    let owed = false;  // Start was pressed while the helpers were still being asked for: it goes on once they answered

    /** `answered`: the helpers were asked for by this very press. */
    async function saveWizard({ answered = false } = {}) {
        if (state.saving) return;
        const stop = blocked('summary');
        if (stop) { navigate(stop.id); return say(stop.why); }
        if (signin.waits?.(() => saveWizard())) return sync();
        const ours = helpersAreOurs();
        if (ours && (trying || agents()?.previewPending)) { owed = true; return sync(); }
        if (question()) return chooseAbove();
        // Nothing is sent that was not shown. Helpers that did not come are asked for anew by the press itself; a second
        // failure is said, not asked again.
        if (ours && !agents()?.generatedPreviewReady) {
            if (agents()?.previewFailure?.code === NO_MAIN) return sayNoMain();
            if (answered) return say(agents()?.previewSaid || 'I could not get my helpers ready for what you chose. Try again.');
            owed = true;
            say('');
            return void agents()?.refreshSubagentsPreview({ force: true });
        }
        // This save supersedes an earlier unknown one, so a late answer to that never confirms this one,
        // and it retires a check still reading that one.
        const earlier = { attempt: state.saveAttempt, draft: state.saveAttemptDraft, edited: state.saveAttemptEdited };
        Object.assign(state, { saving: true, saveAttempt: '', saveAttemptEdited: false, failure: null });
        checkOwner += 1;
        say('');
        const attempt = completionAttemptId();
        const sent = completionPayload();
        starts.push(sent);
        const guard = 'OUROBOROS_SUBAGENTS' in sent ? agents()?.assignmentGuard : {};  // the read a sent list goes with
        const payload = { ...sent, ...guard, attempt_id: attempt, client_surface: startSurface(state.languageChoice) };  // not in `sent`: a re-read is no owner edit
        const drafted = JSON.stringify(sent);
        // After a question the same Start goes again only while setup still reads as it was sent: the draft and the
        // read it goes with, by edit or by a late answer alike.
        const reading = () => {
            const now = completionPayload();
            return JSON.stringify({ ...now, ...('OUROBOROS_SUBAGENTS' in now ? agents()?.assignmentGuard : {}) });
        };
        const submitted = reading();  // read as later ones are, with this Start already among those this page sent
        const stands = () => !disposed && reading() === submitted;
        try {
            await land(await complete(payload, stands));
        } catch (error) {
            await showCompletionFailure(error, { attempt, draft: drafted }, earlier);
        }
    }

    // The atomic completion (D-8): server-side fresh-install proof, the structural provider gate, optional agent-preset
    // compilation, a single persist, then supervisor start. ONE reader for every answer — typed refusal, success envelope,
    // a body that will not parse (unknown, never `{}`), none at all — node-tested in onboarding_agents_step.js.
    // A Main on a server engine: what goes there is confirmed in the shared dialog (recipient_disclosure.js reads
    // the refusal's own code and preview), and the same Start goes again with the answer; Cancel sends nothing.
    // A Start held back for an unfinished update asks its own question there too (processing_recovery.js), then goes
    // again with the same attempt and whatever was already confirmed.
    const post = async (sent) => {
        const answer = await postCompletion('/api/onboarding/complete', sent);
        if (answer.failure) throw Object.assign(new Error(answer.failure.message), answer.failure);
        return answer.receipt;
    };
    const complete = (payload, current) => withRecovery(post, payload, { current, ask });

    const assignmentsMoved = () => state.assignmentsMoved || agents()?.previewFailure?.code === 'settings_changed_elsewhere';
    async function reloadSavedAgents() {  // Start then waits for the fresh read
        const ready = await agents()?.setWithout(WITH_HELPERS);
        if (disposed) return;
        state.assignmentsMoved = !ready;
        if (question()) return chooseAbove();
        say(ready ? 'Saved agents reloaded. You can start now.' : agents()?.previewSaid || '');
    }

    /** Start stopped at the question over Review's rows: the eye and the focus go there, nothing is saved. */
    const CHOOSE_ABOVE = 'Choose above how to go on.';
    function chooseAbove() {
        say(CHOOSE_ABOVE);
        summary.lead(sheet.body);
    }
    /** The host finds no access for the chosen Main: the first step says what is missing, once it has read the accounts too. */
    const NO_MAIN = 'main_without_access';
    async function sayNoMain() {
        await agents()?.refreshStatus();
        if (!disposed && state.currentStep === 'summary') leadToMind();
    }
    function leadToMind() {
        navigate(ORDER[0]);
        say(thinkHold() || fmt('{name} is not connected here.', { name: thinking().name }));
    }
    /** Start checks the host's own list once more. Refused for it, in a sentence about a setting nobody here knows, the page
     *  asks for the list anew by itself. The words that say so, or why there is no list now; '' for any other refusal. */
    async function listMoved({ code, saved, text }) {
        if (!starts.at(-1)?.generatedSubagents || saved !== false || code !== 'invalid_onboarding_settings' || !text.includes('OUROBOROS_SUBAGENTS')) return '';
        return await agents().refreshSubagentsPreview({ force: true }) ? tx('My helpers changed while I was starting. Look once more, then start.') : agents().previewSaid;
    }

    // The wizard STAYS OPEN with the real reason, and the outcome of the save comes before an older question. A refusal
    // about helpers wrote nothing and says so once; what it asks stands over Review's rows. An unknown outcome keeps
    // its attempt for "Check status"; a refusal that wrote nothing keeps the earlier unknown one, and says so.
    async function showCompletionFailure(error, sent = {}, earlier = {}) {
        const notice = completionFailureNotice(error);
        if (notice.saved) await applyStagedLanguage();   // the settings landed (a later step failed): the staged language goes with them
        const moved = await listMoved(notice);
        if (disposed) return;
        const kept = notice.saveUnknown ? sent : (notice.saved === false && earlier.attempt ? earlier : {});
        Object.assign(state, { saving: false, receipt: null, saveAttempt: kept.attempt || '', saveAttemptDraft: kept.draft || '', saveAttemptEdited: Boolean(kept.edited),
            failure: { code: notice.code || '', text: notice.text } });
        if (notice.code === 'settings_changed_elsewhere') state.assignmentsMoved = true;
        if (notice.code === 'starter_source_changed') void skills.reconfirm(error?.items);
        if (notice.code === NO_MAIN) return sayNoMain();
        if (notice.saved === false) agents()?.refusedAtStart(error);
        const asks = question();
        const own = asks ? fmt('{saved} {next}', { saved: { own: 'Nothing was saved.' }, next: { own: CHOOSE_ABOVE } }) : moved;
        say(kept === earlier ? fmt('{error} — {kept}', { error: own?.raw || own || notice.text, kept: { own: EARLIER_SAVE_KEPT_TEXT } })
            : own || (notice.authored ? { raw: notice.text } : notice.text));
        if (asks) summary.lead(sheet.body);
    }

    window.addEventListener('ouro:language-changed', sync);
    window.addEventListener('pagehide', (event) => {
        if (event.persisted) return;
        disposed = true;
        window.removeEventListener('ouro:language-changed', sync);
        each('leave');
        each('destroy');
        catalog.dispose?.();
        skills.destroy();
        sheet.destroy();
        resetSecretReveals(root);
    });
    show();
}

if (globalThis.window?.__OURO_ONBOARDING_BOOTSTRAP__) {
    startSetup({ bootstrap: window.__OURO_ONBOARDING_BOOTSTRAP__, root: document.getElementById('root') });
}
