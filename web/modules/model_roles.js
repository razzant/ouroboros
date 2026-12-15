// The shared Models editor for Settings and onboarding. Model strings remain
// the routing authority; account and context choices belong to the exact role.
// Catalog arrival only enriches choices. It never authors an assignment.
import { apiClient, fetchJson } from './api_client.js';
import { SAFETY_MODEL_KEYS } from './consciousness_api.js';
import { sourcePresentation } from './harness_presentation.js';
import { bindSourcePickers } from './source_picker.js';
import { accountCatalogRefreshKey, createScopedModelCatalog, modelSlotCatalogQuery, catalogReadNote, catalogReadRetryable, invalidateModelCatalogReads, mergeModelCatalog, refreshModelCatalog, summarizeReadErrors, watchAccountModelCatalog, withConnectionCatalogs } from './settings_catalog.js';
import { CODECS, CONFIRMS, bindSettingRows, commitSetting, doorSign, landed, outcomeLine, paintWithRow, setButtonBusy, settingsRow, searchModelAfterSourceSwitch, searchModelForKey, settingsReadMessage, settingsSnapshot, syncSearchKey, truthy, webSearchPreviewWords } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { bindMainMemoryMeter, mainMemoryDisclosure } from './settings_main_memory.js';
import { HAND_WRITTEN, rowById, rowsOf } from './settings_rows.js';
import { setResult } from './ui_primitives.js';
import { accountRows, bindStatusSurface, claudexorStatus } from './claudexor_status_store.js';
import { parseModelSource, composeModelSource, catalogEntryIdentity, apiConnections, configuredApiProviders, indexProfilesByHarness,
    profileOptionsFor, routeChoiceGroups, selectHtml, optionsOf, mintStableId, unavailableConnectionState, sourceChoice,
    sourceFromChoice, MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ACCOUNTS_KEY, PROCESSING_CHOICES,
    processingSelectHtml, processingIntentLabel, catalogModelOptions, catalogRouteModelOption, routeCatalogPick,
    modelPriceWords, withoutPrice, tierPriced, KEY_PROBLEM_WORDS, PRICE_UNKNOWN, routeKeyProblem, keyProblemLine,
    apiProviderLabel, isSubscriptionSource, remoteCatalogItems, remoteProfileOptions } from './route_editor_primitives.js';
import { buildModelIndex, describeRoute, modelContextNote, routeMark, routeNoteInto, routeWords, windowWords } from './chat_model_routes.js';
import { CONNECTION_CONDITION, dropTransport, modelCatalog, revisionIn, watchModelCatalog } from './model_catalog_store.js';
import { canChooseTier, confirmMainUltrafast, redundantStandard, routeTiers, tierBinding, tierChoices, tierNamed, tierWord } from './processing_choice.js';
import { fmt, translateString } from './i18n.js';
import { revealNewRow } from './ui_helpers.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { catalogPrograms } from './model_program.js';
import { engineConnectionRows, readRemoteEngines } from './settings_engine_connections.js';
import { MAC_NAME, mainFallbackWords } from './computers.js';
import { modelChooserHtml, bindModelChoosers, updateModelChooser } from './model_chooser.js';
import { SHELL_ICONS } from './page_icons.js';
import { AUTO_ROUTE_FIELDS, MAP_KEYS, MODEL_CONTEXT_KEY, autoKeySource, autoRouteOf, autoSourceGroups, autoSourceProblem, bindWindowField, fallbackBody, fallbackEntries, followerOptions, inheritTargetOf, modelRoleLocal,
    localFallbackValue, modelRoleMap, modelRoleOption, modelRoleRow, modelRoleRows, modelRoleTarget, modelRoleValue, moveRoleOptions,
    markChosenTiers, modelRolesDraft, modelWindowDraft, retainedTierOf, roleBody, roleBreaksFollow, roleSummaryWords,
    safetyChain, tickLocal, usesLocalSuffix, LOCAL_FALLBACK_ONLY_KEY } from './model_role_values.js';

export { MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, fallbackBody, fallbackEntries, inheritTargetOf, modelContextNote, modelRoleMap, roleBody, routeWords, safetyChain, usesLocalSuffix };
export { resolveModelRoleAssignments } from './model_role_values.js';
export { parseModelSource, composeModelSource, sourceChoice, sourceFromChoice } from './route_editor_primitives.js';

/**
 * The Models source select. One vocabulary with Agents: the same groups, the
 * same order, the same configured-only API list; only the "Uses Main" entry and
 * the absent agent-session group are specific to a model role.
 * @param {{sources?: Array, providers?: Array<{id:string,label?:string}>, connections?: Array, current?: string, sourcesState?: string,
 *   catalogKnown?: boolean, accountsKnown?: boolean, retryHere?: boolean, providerProfiles?: object}} args
 *   `providers` is `configuredApiProviders()` output, `connections` `apiConnections()` output,
 *   `current` a stored row source; `sourcesState` the sources' read state (routeChoiceGroups).
 */
export function modelSourceGroups({ sources = [], sourceDescriptors = sources, providers = [], connections = [], current = '', inheritLabel = 'Uses Main',
    sourcesState = '', catalogKnown = sourcesState === 'ok', accountsKnown = false, providerProfiles = {}, hasConfiguredAccounts = false, offerInherit = false, retryHere = false,
    remoteEngines = [] } = {}) {
    return [
        ...(current === 'inherit' || offerInherit ? [{ options: [{ value: 'inherit', label: inheritLabel }] }] : []),
        ...routeChoiceGroups({ modelSources: sources, sourceDescriptors, providers, connections, providerProfiles,
            currentChoice: current === 'inherit' ? '' : sourceChoice(current),
            catalogKnown, accountsKnown, hasConfiguredAccounts, retryHere, sourcesState, includeSessions: false, remoteEngines }),
    ];
}

export function modelRolesHost(id) {
    return `<div id="${escapeHtml(id)}" class="model-role-editor"></div>`;
}

/** Settings shows this under Main, before Save: what a new Main does to work already running (owner, 2026-11-03),
 *  in one sentence (owner 04.11, 1A: work with its own model is the work's own fact). */
export const MAIN_FOLLOW_NOTE = 'Running work that follows Main switches at its next call.';

/** In-memory form controller; refreshes have no settings or login side effects. `mainNote`: Settings' Main note.
 *  `only` (`{ slot, index }`) draws one role alone, as a form of labelled fields (a role's page in Settings): its
 *  source may always return to the role it follows, and a fallback past the saved ones is a new, unsaved one.
 *  A row's Processing offers what its own route says where it is bound (its source, model and account; DESIGN
 *  "Composer owner controls"); `tierStore` holds a key model's own endpoints, asked for a role's page alone, and
 *  `askUltrafast` is the question before Main's draft takes Ultrafast, which only Main's page offers. A host that
 *  supplies the sources and the general catalog (setup's draft discovery) reads them again with
 *  `readHostCatalog({ sources, catalog })` when a row's Read again finds one of them failed. `accounts: false`: a host
 *  that stores a route alone (Auto in Main) offers no account to pin; `autoSources`: which of its
 *  routes this editor holds, offering that route's sources alone (autoSourceGroups); '' for every other host. */
export function createModelRolesEditor({ hostId, store = claudexorStatus,
    doc = () => document, onChange = () => {}, catalogFetch = fetchJson, supportsScopes, legacyCatalog = () => modelCatalog.catalog(), readApiCatalog = null, apiCatalogAllowed = () => true, showContext = true, accounts: pinsAccounts = true, autoSources = '', mainNote = false, only = null,
    tierStore = modelCatalog, askUltrafast = confirmMainUltrafast, localSlot = () => false, readHostCatalog = null, responseHold = null, onOptionsMoved = () => {} } = {}) {
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    let slots = [];
    let offeredSlots = [];  // every slot in contract order; a `managed` one (a deployment's checker) is shown, never a row
    let rows = [];
    let settings = {};
    let retained = null;  // `_meta.retained_tier`: the old tier a role without its own takes where it serves itself
    let providerProfiles = {};
    let apiProviders = [];
    let connections = [];
    let settingsRevisions = [];  // each API connection's revision as the loaded read gives it (`_meta.connections`)
    let mainChoice = [];  // `_meta.main_connection_choice`: an unauthored Main waits for the owner's key
    let catalog = { items: [], model_sources: [], read_state: 'not_read' };
    let remoteEngines = [];  // saved remote engines and a connected one's catalog (settings_engine_connections.js)
    let remoteEnginesKnown = false;  // until this page has read them, nothing is claimed about one
    let loaded = false;
    let destroyed = false;
    let disposeStatus = null;
    const chooserDisposers = new Map();
    function disposeChoosers() {
        for (const dispose of chooserDisposers.values()) dispose();
        chooserDisposers.clear();
    }
    function bindRoleControls(element) {
        bindRows(element);
        const unbindModels = bindModelChoosers(element);
        const unbindSources = bindSourcePickers(element);
        chooserDisposers.set(element, () => { unbindModels(); unbindSources(); });
    }
    let disposeTiers = null;
    let validationAttempted = false;
    let sources = null;
    let connectionLists = {};

    const catalogs = createScopedModelCatalog({
        supportsScopes: () => supportsScopes?.(settings) ?? true,
        legacyCatalog,
        fetchCatalog: (url, init) => url.includes('?provider_id=') && readApiCatalog
            ? readApiCatalog(url, init) : catalogFetch(url, init),
        onUpdate(query, data) {
            if (destroyed) return;
            if (query === 'view=sources') sources = data;
            else if (!visibleRows().some(row => catalogKey(row) === query || (query === 'provider_id=local' && heldLocal(row)))) return;
            updateCatalogViews();
        },
    });
    const descriptors = () => sources?.model_sources ?? catalog.model_sources;
    const visibleRows = () => only ? [soleRow()].filter(Boolean) : rows;
    // The last read shown for a field, including the saved maximum ('' for Auto) and the effective note.
    const responseSaved = new WeakMap();
    // The routes held by an Apply from its press to settlement, and the read clock at each route's last confirmation.
    // Both are per fingerprint, whichever role shows the route.
    const responseWriting = new Set(), responseLanded = new Map();
    let responseClock = 0;
    const responseBinding = (row) => {
        const model = responseModel(row), local = heldLocal(row);
        return { model, local, account: hasAccount(row) ? heldOption(row, 'account') : '', ...(!model && { source: effectiveSource(row) }) };
    };
    const holdOf = binding => responseHold?.(binding, settings) || '';
    const routeOf = (row, binding = responseBinding(row), hold = holdOf(binding)) => JSON.stringify([binding, sourceRevision(row, binding), hold]);
    const host = () => getDoc()?.getElementById(hostId);

    const withId = (row) => ({ ...row, id: row.slot.slot === 'fallback' ? mintStableId('fallback', rows.map((entry) => entry.id)) : row.slot.slot });
    // A row the person adds (or a role's page past the saved fallbacks holds): no route, nor options of its own yet, on its neighbours' lane (alone, unticked).
    const newRow = (slot) => Object.assign(withId(modelRoleRow(settings, slot, '')), { account: '', context: 0, processing_preference: '', local: rows.some((row) => row.slot === slot && row.local) });

    const collect = () => loaded ? modelRolesDraft(settings, slots, rows, savedAccount, showContext) : {};

    // `route`: the edit typed, picked, reordered, added or removed a route (an account, window or tier alone is none).
    function changed(slot = '', route = false, tier = false) { onChange(collect(), { slot, route, tier }); }
    function rowErrors(row) {
        const errors = [];
        if (row.processing_preference && !tierBase(row).includes(row.processing_preference)) errors.push({ field: '[data-model-role-processing]', message: `${row.slot.label}: choose Standard, Fast, Flex or inherited processing.` });
        if (['main', 'fallback'].includes(row.slot.slot) && !row.model.trim() && !localFallbackValue(row, rows, connections)) {
            errors.push({ field: '[data-model-role-model]', message: `${row.slot.label}: choose a model${row.slot.slot === 'fallback' ? ' or remove this fallback' : ''}.` });
        }
        const contextInput = getDoc()?.getElementById(`${inputIdFor(row)}-context`);
        if (contextInput?.validity?.badInput || !Number.isSafeInteger(Number(row.context || 0)) || Number(row.context || 0) < 0) {
            errors.push({ field: '[data-model-role-context]', message: `${row.slot.label}: context window must be a positive whole number, or Auto.` });
        }
        return errors;
    }
    function validateAll() { return rows.flatMap((row) => rowErrors(row).map(({ message }) => message)); }
    const inheritedRow = (row) => modelRoleTarget(row, rows);
    const inheritName = (row) => {
        const target = slots.find((slot) => slot.slot === inheritTargetOf(row.slot));
        return String(target?.label || 'Main').replace(/ Model$/, '');
    };
    // An empty role says the route it uses; the line below the field shows the window once read.
    const emptyUsesText = (row) => {
        const used = inheritedRow(row);
        const name = used?.model ? String(used.model).slice(String(used.model).lastIndexOf('/') + 1) : '';
        const account = row.slot.slot === 'safety' && hasAccount(row) ? heldOption(row, 'account') : '';
        const tier = heldOption(row, 'processing_preference');
        const facts = [heldLocal(row) ? 'local' : '', account && `account ${account}`,
            tierNamed(tier) ? tierWord(tier) : ''].filter(Boolean);
        const head = inheritTargetOf(row.slot) === 'main' ? 'Empty uses Main' : `Empty uses the ${inheritName(row)} model`;
        return name ? `${head}: ${[name, ...facts].join(' · ')}` : head;
    };
    const modelPlaceholder = (row) => ['main', 'fallback'].includes(row.slot.slot) ? 'Choose a model' : emptyUsesText(row);
    function effectiveSource(row) { return row.source === 'inherit' ? inheritedRow(row)?.source || 'openrouter' : row.source; }
    const following = (edited) => followerOptions(rows, effectiveSource, edited, (entry) => host()?.querySelector(`[data-model-role="${entry.id}"] [data-model-role-context]`), () => getDoc()?.activeElement);
    const heldOption = (row, field) => modelRoleOption(row, rows, field, localSlot, retained);
    const tierOf = (row) => row.processing_preference || retainedTierOf(row, rows, retained, localSlot);  // as a Save keeps it
    const heldLocal = (row) => modelRoleLocal(row, rows, localSlot, inheritedRow(row));
    const hasAccount = row => pinsAccounts && !heldLocal(row) && isSubscriptionSource(effectiveSource(row));
    const savedAccount = row => heldLocal(row) || hasAccount(row) ? row.account : '';  // a local toggle keeps a dormant choice
    // The revision of the API connection the row's route sends to, as this page read it ('' none, null not named).
    const sourceRevision = (row, { model, local } = responseBinding(row)) => revisionIn(settings, { model, use_local: local });
    function responseModel(row) {
        const selected = row.source === 'inherit' ? inheritedRow(row) : row;
        return selected ? modelRoleValue(selected) : '';
    }
    function sourceId(row) { const source = effectiveSource(row); return source.startsWith('subscription:') ? source.slice(13) : ''; }
    const sourceDeclared = (source) => (sources?.read_state === 'ok' ? descriptors().some((entry) => `subscription:${entry.id}` === source) : null);
    // ``{engine, source}`` of a row on a named remote engine (its pins are that engine's accounts), else null.
    function remoteOf(row, selected = row.source) {
        const [kind, engine, source] = String(selected || '').split(':');
        return kind === 'remote' ? { engine, source } : null;
    }
    function catalogKey(row) {
        return remoteOf(row) ? '' : modelSlotCatalogQuery(effectiveSource(row), heldOption(row, 'account'));
    }
    // Where a remote row's requests go and what that means, said under the row itself (docs/DESIGN.md §3).
    function remoteNote(row) {
        if (autoSources) return !row.model || keyNote(row) ? '' : autoSourceProblem(autoSources, row.source, sourceDeclared(row.source))
            || (autoKeySource(autoSources, row.source) ? 'Every judged request is paid from this key. Answers stay on subscriptions.' : '');
        const remote = remoteOf(row);
        if (!remote) return '';
        const entry = remoteEngines.find((item) => item?.name === remote.engine);
        const where = entry?.label || remote.engine;
        const state = !remoteEnginesKnown ? '' : !entry ? ' It is not among the connected computers, so nothing is sent.'
            : entry.state === 'connected' ? '' : ' Check it in Settings › Claudexor engines to list its models.';
        if (row.slot.slot !== 'main') return `Only Main may answer on another computer: choose another source for ${row.slot.label}.`;
        const fallbacks = rows.filter((entry) => entry.slot.slot === 'fallback').map((entry) => composeModelSource(entry.source, entry.model));
        return `Answers on ${where}: its requests go to that computer under its accounts while the tools it calls `
            + `run on ${MAC_NAME}. It is never moved to another computer, ${MAC_NAME} included; an Emergency Stop here may `
            + `leave a request running there until it ends. ${mainFallbackWords(where, fallbacks)}${state}`;
    }
    // A saved source whose key is gone stays selectable and labelled; discovery
    // only widens the list, it never rewrites the owner's assignment. A computer's engine is offered to Main alone (the
    // server refuses it for any other role, `remote_route_role_invalid`); another role's saved one stays, said.
    function sourceGroupsFor(row, facts = {}) {
        return (autoSources ? (args) => autoSourceGroups(autoSources, args) : modelSourceGroups)({ sources: descriptors(), choice: sourceChoice(row.source), saved: Boolean(row.savedRouteValue), chosen: Boolean(row.sourceChosen || row.model || row.savedRouteValue), sourceDescriptors: sources?.sourceDescriptors,
            providers: apiProviders, connections, providerProfiles, current: row.source,
            inheritLabel: `Uses ${inheritName(row)}`, offerInherit: Boolean(only) && !['main', 'fallback'].includes(row.slot.slot),
            remoteEngines: row.slot.slot === 'main' ? remoteEngines : [], ...facts });
    }
    // A saved API source that cannot send says why under its row; the select keeps it chosen. A remote engine has no key.
    function keyNote(row) {
        if (heldLocal(row) || !row.model || row.source === 'inherit' || sourceId(row) || remoteOf(row)
            || apiProviders.some((provider) => provider.id === row.source)) return '';
        return choiceNote(row) || KEY_PROBLEM_WORDS[unavailableConnectionState(row.source, connections)];
    }
    // Several keys of Main's provider and no built-in one: the owner picks Main's, nothing is guessed (#2969).
    function choiceNote(row) {
        const keys = row.slot.slot === 'main' ? mainChoice.map((id) => connections.find((entry) => entry.id === id)?.label || id) : [];
        return keys.length > 1 ? `Main is not set yet. Choose the key it uses: ${keys.slice(0, -1).join(', ')} or ${keys.at(-1)}.` : '';
    }
    function refreshCatalogs({ force = true, descriptors = true, subscriptionsOnly = false, joinPending = false } = {}) {
        if (destroyed) return;
        const reads = descriptors ? [catalogs.read('view=sources', { force, joinPending })] : [];
        const shown = new Map(visibleRows().map(row => [catalogKey(row), row]));
        for (const row of shown.values()) {
            if (!subscriptionsOnly || sourceId(row)) reads.push(refreshRow(row, { force, joinPending }));
        }
        return Promise.all(reads);
    }
    const onMaintenanceSettled = () => refreshCatalogs({ descriptors: Boolean(only) || !showContext, subscriptionsOnly: true });
    function itemsFor(row) {
        if (row.source.startsWith('remote:')) {  // that engine's own models, never local ones
            return remoteCatalogItems(remoteEngines).filter((item) => parseModelSource(item.value).source === row.source);
        }
        const source = effectiveSource(row);
        const scoped = catalogs.get(catalogKey(row));
        if (!row.local && Object.hasOwn(connectionLists, source)) return connectionLists[source];
        if (row.source === 'inherit' && !sourceId(row)) return [];
        const items = scoped?.items ?? catalog.items;
        return items.filter(item => !item.use_local && catalogEntryIdentity(item).source === source
            && (!sourceId(row) || !row.account || item.credential_profile_id === row.account
                || (scoped && !item.credential_profile_id)));
    }
    // A fallback with no tier of its own keeps its caller's (model_slots.task_processing_preference): Main's or a lead's.
    const mainTier = () => (mainRow() ? tierOf(mainRow()) : modelRoleMap(settings[MODEL_PROCESSING_PREFERENCES_KEY]).main) || '';
    const roleTier = (row, held = heldOption(row, 'processing_preference')) => held || (row.slot.slot === 'fallback' ? mainTier() : '');
    // What a row's route says of each tier where it is bound (processing_choice.js `routeTiers`); null for a local
    // role or one without a model. A key's row is told by the general catalog. A subscription row's accounts are told
    // by the read of its own source and account alone, and only while that read is this moment's: it answered, it is
    // of the engine store the general catalog names, and no account both reads know has another fingerprint in one
    // than in the other (whichever answered later). Otherwise nothing is told of its accounts; what its transport
    // cannot carry stays the general read's word, never a guess here.
    const tierBase = (row) => (row.slot.slot === 'main' ? [...PROCESSING_CHOICES, 'ultrafast'] : PROCESSING_CHOICES);
    const indexes = new WeakMap();
    const indexOf = (read) => { if (!indexes.has(read)) indexes.set(read, buildModelIndex({ catalog: read })); return indexes.get(read); };
    let remoteTierIndex = null;
    const transports = new WeakMap();  // a general catalog → its transports' word alone, no account's
    const transportsOf = (read) => {
        const said = 'current' in read ? read.current : read;
        if (!transports.has(read)) transports.set(read, { current: said ? { store_id: said.store_id, model_sources: said.model_sources } : null });
        return indexOf(transports.get(read));
    };
    const prints = (index, route) => new Map((index.tiers(route)?.accounts || []).filter((entry) => entry.fingerprint).map((entry) => [entry.id, entry.fingerprint]));
    function rowTiers(row) {
        if (heldLocal(row)) {  // the local model: its adapter says what it can send, whatever model it loads
            const route = { model: responseModel(row) || 'local', use_local: true };
            const index = indexOf(catalog);
            const said = describeRoute(index, route);
            return { index, route, account: '', said, ...routeTiers({ index, route, account: '', sourceLabel: said.sourceLabel }) };
        }
        const model = responseModel(row);
        if (!model || model.endsWith('::')) return null;
        const [route, account, general] = [{ model, use_local: false }, hasAccount(row) ? heldOption(row, 'account') : '', indexOf(catalog)];
        let index = general;
        if (remoteOf(row, effectiveSource(row))) index = remoteTierIndex ||= buildModelIndex({ remoteEngines });
        else if (sourceId(row)) {
            const own = catalogs.get(catalogKey(row));
            const scoped = own?.current ? indexOf(own) : null;
            const known = scoped && prints(general, route);
            index = scoped && !(scoped.storeId && general.storeId && scoped.storeId !== general.storeId)
                && [...prints(scoped, route)].every(([id, print]) => (known.get(id) || print) === print) ? scoped : transportsOf(catalog);
        } else {
            // A single-role page may have only the API connection's scoped read, not a whole-catalog read.
            const own = catalogs.get(catalogKey(row));
            if (own?.current) index = indexOf(own);
        }
        const said = describeRoute(sourceId(row) ? general : index, route);
        return { index, route, account, said, ...routeTiers({
            index, route, account, detail: tierStore.detail(route), sourceLabel: said.sourceLabel, media: row.slot.slot === 'vision',
        }) };
    }
    // What a question about Main's Ultrafast is asked for: the row's route and account, with the store and the
    // account's fingerprint where its read names them.
    const rowBinding = (row) => {
        const tiers = rowTiers(row);
        return tiers ? tierBinding(tiers.index, tiers.route, tiers.account, indexOf(catalog)) : '';
    };
    const tierIdentity = (row) => JSON.stringify([rowBinding(row), sourceRevision(row)]);
    // Main's page alone offers Ultrafast, beyond one already stored; any other row keeps what it holds.
    const tierOptions = (row, said = null) => tierChoices(only && row.slot.slot === 'main' ? tierBase(row) : PROCESSING_CHOICES, said, tierOf(row));
    const drawnTiers = new WeakMap();  // a Processing select → the options last written into it
    /** The question before Main's draft takes Ultrafast, for the route it has now. A yes stands only for the binding
     *  it was asked for, and only while the row still has it when the answer comes. */
    async function confirmUltrafast(row, carry = false) {
        const before = row && rowTiers(row);
        if (!only || !before || !rowBinding(row)) return false;
        const asked = tierIdentity(row);
        const revision = row.bindingRevision;
        const processing = row.processing_preference;
        const current = () => !destroyed && soleRow() === row && revision === row.bindingRevision
            && processing === row.processing_preference && asked === tierIdentity(row);
        // Reuse the role's addressed detail read, including one already started by the picker. Never show that
        // answer under a model that replaced the one this press asked about (even if it later came back).
        if (before.said.lane === 'api') await tierStore.readDetail(before.route);
        if (!current()) return false;
        const tiers = rowTiers(row);
        if (!carry && !canChooseTier('ultrafast', tiers)) return false;
        const yes = await askUltrafast({ model: tiers.said.short, source: [tiers.said.sourceLabel, tiers.accountLabel].filter(Boolean).join(' · '),
            explain: tiers.explain('ultrafast'), priceSaid: Boolean(tiers.priceOf('ultrafast')), pinned: Boolean(tiers.account), doc: getDoc() });
        const confirmed = Boolean(yes) && current() && (carry || canChooseTier('ultrafast', rowTiers(row) || {}));
        if (confirmed) row.ultrafastFor = asked;
        return confirmed;
    }
    function currentItem(row) {
        const model = row.source === 'inherit' ? inheritedRow(row)?.model : row.model;
        // An account pins a subscription's rows; an API source's rows name none, so a stale pin never hides them.
        const matches = itemsFor(row).filter((item) => catalogEntryIdentity(item).model === model
            && (!row.account || !sourceId(row) || item.credential_profile_id === row.account));
        return matches.length === 1 ? matches[0] : undefined;
    }

    function inputIdFor(row) {
        return row.slot.slot === 'fallback' && rows.find((entry) => entry.slot === row.slot) !== row
            ? `${hostId}-${row.id}` : row.slot.inputId;
    }

    const mainRow = () => rows.find((entry) => entry.slot.slot === 'main') || null;
    const inheritedProcessingLabel = (row) => (row.slot.slot === 'fallback' ? 'The work\'s tier'
        : row.source === 'inherit' && !roleBreaksFollow(row, mainRow(), localSlot) ? `Follow ${inheritName(row)}` : 'Route default');

    function detailsHtml(row) {
        if (!showContext) return '';
        const effectiveTier = roleTier(row);
        return `<details class="model-role-details ui-disclosure"><summary><span>${only ? 'More: processing, context window, max output' : 'Context &amp; processing'} · <span data-processing-summary>${escapeHtml(processingIntentLabel(row.processing_preference, effectiveTier))}</span></span></summary>
            <label class="ui-field" data-processing-field>Processing ${processingSelectHtml(`data-model-role-processing aria-label="${escapeHtml(row.slot.label)} processing" aria-describedby="${escapeHtml(inputIdFor(row))}-processing-note"`, tierOf(row), { inheritedLabel: inheritedProcessingLabel(row), choices: tierOptions(row) })}</label>
            <div class="ui-field-help">Uses the same model and reasoning effort. An explicit native service choice takes precedence.</div>
            <div class="ui-field-help" id="${escapeHtml(inputIdFor(row))}-processing-note" data-processing-capability></div>
            <div class="model-role-context">
                <label class="ui-field">Context window <input id="${escapeHtml(inputIdFor(row))}-context" class="ui-control" data-model-role-context type="number" min="0" step="1"
                    placeholder="Auto" value="${escapeHtml(row.context || '')}" aria-label="${escapeHtml(row.slot.label)} context window">
                    <span class="ui-field-help" id="${escapeHtml(inputIdFor(row))}-window-note" data-model-context-note>${escapeHtml(modelContextNote(row.windowPreview))}</span></label>
                <button type="button" class="btn btn-default" data-window-clear hidden>Clear confirmation</button>
            </div>
            <div class="model-role-context">
                <label class="ui-field">Max output tokens <input class="ui-control" data-response-limit type="number" min="0" step="1" placeholder="Auto" aria-label="${escapeHtml(row.slot.label)} max output tokens">
                    <span class="ui-field-help" data-response-note>Auto. Applies to this exact model and server; blank restores metadata.</span></label>
                <button type="button" class="btn btn-default" data-response-apply>Apply maximum</button>
            </div></details>`;
    }

    // A role the deployment fixes: its model said in its place, no control to edit and nothing collected.
    const fixedGroupHtml = (slot) => `<section class="model-role-group" data-model-role-group="${escapeHtml(slot.slot)}" data-model-role-fixed>
        <div class="model-role-head"><h4>${escapeHtml(slot.label.replace(/ Model$/, ''))}</h4><span class="ui-chip skills-chip" data-tone="neutral">Set by your organization</span></div>
        <p class="model-role-copy">${escapeHtml(parseModelSource(settings[slot.settingKey]).model || String(settings[slot.settingKey] || ''))}. Its administrator changes it.</p>
    </section>`;

    function rowHtml(row, index, total) {
        const isFallback = row.slot.slot === 'fallback';
        const inputId = inputIdFor(row);
        const described = mainNote && row.slot.slot === 'main' ? ` aria-describedby="${escapeHtml(hostId)}-main-note"` : '';
        // Alone on its page a role is a form: each control under its own word.
        const field = (label, control) => (only ? `<div class="ui-field model-role-field"><span>${label}</span>${control}</div>` : control);
        const source = selectHtml(`data-model-role-source aria-label="${escapeHtml(row.slot.label)} source"`, sourceGroupsFor(row), sourceChoice(row.source));
        const model = modelChooserHtml(`id="${escapeHtml(inputId)}" data-model-role-model aria-label="${escapeHtml(row.slot.label)}${isFallback ? ` ${index + 1}` : ''}"${described}`, row.model, `${hostId}-${row.id}-models`, [], { placeholder: modelPlaceholder(row) });
        const account = `<select class="ui-control" data-model-role-account aria-label="${escapeHtml(row.slot.label)} account" ${hasAccount(row) ? '' : 'hidden'}></select>`;
        const local = only && row.slot.settingsToggleId ? `<label class="local-toggle ui-field ui-field-inline"><input class="ui-checkbox" id="${escapeHtml(row.slot.settingsToggleId)}" type="checkbox" data-model-local ${row.local ? 'checked' : ''}> Use the local model for this role</label>` : '';
        const statusId = escapeHtml(`${hostId}-${row.id}-status`);
        // Order arrows only where there is an order to change; Remove wears the danger tone every entry's Remove wears.
        const order = total > 1 ? `<button type="button" class="btn btn-default" data-model-up aria-label="Move fallback up" ${index === 0 ? 'disabled' : ''}>${SHELL_ICONS.orderUp}</button><button type="button" class="btn btn-default" data-model-down aria-label="Move fallback down" ${index === total - 1 ? 'disabled' : ''}>${SHELL_ICONS.orderDown}</button>` : '';
        return `<div class="model-role-row" data-model-role="${escapeHtml(row.id)}"${only ? ' data-solo' : ''}>
            <div class="model-role-controls">
                ${field('Source', source)}${field('Model', model)}${only ? `<div class="ui-field model-role-field" data-model-role-account-field ${hasAccount(row) ? '' : 'hidden'}><span>Account</span>${account}</div>` : account}
                ${isFallback && !only ? `<span class="model-role-order">${order}<button type="button" class="btn btn-danger" data-model-remove aria-label="Remove fallback">Remove</button></span>` : ''}
            </div>${local}
            <div class="model-role-notes"><span id="${statusId}" class="model-role-meta ui-field-help" data-model-role-status></span><button type="button" class="btn btn-default btn-sm" data-model-role-retry aria-describedby="${statusId}" hidden>Read again</button><span class="model-role-meta ui-field-help" data-model-route-note></span>${only ? '' : detailsHtml(row)}</div>
            <div class="ui-status ui-field-help" id="${escapeHtml(hostId)}-${escapeHtml(row.id)}-error" data-model-role-error data-tone="error" hidden></div>
            ${only ? `${mainNote && row.slot.slot === 'main' ? `<p class="model-role-copy" id="${escapeHtml(hostId)}-main-note" data-main-follow-note>${escapeHtml(MAIN_FOLLOW_NOTE)}</p>` : ''}${only.actions || ''}${detailsHtml(row)}` : ''}
        </div>`;
    }

    // The one row a role's page draws: the slot's own, or the fallback at `only.index`.
    const soleRow = () => rows.filter((row) => row.slot.slot === only.slot)[only.index || 0] || null;

    function groupBodyHtml(slot) {
        const matching = rows.filter((row) => row.slot.slot === slot.slot);
        const local = matching[0]?.local || false;
        // What the role does, said once and visibly under its name (the contract's note; Fallback's own sentence).
        const note = slot.slot === 'fallback' ? 'Tried in this order when the acting model refuses, cannot be reached or loses its answer. A wait starts only when none of them answers.' : slot.note;
        return `<div class="model-role-head"><h4>${escapeHtml(slot.label.replace(/ Model$/, ''))}</h4>
                ${slot.settingsToggleId ? `<label class="local-toggle ui-field ui-field-inline"><input class="ui-checkbox" id="${escapeHtml(slot.settingsToggleId)}" type="checkbox" data-model-local aria-label="${escapeHtml(slot.label)} local runtime" ${local ? 'checked' : ''}> Local</label>` : ''}
                ${slot.slot === 'fallback' ? '<button type="button" class="btn btn-default" data-model-add>Add fallback</button>' : ''}
            </div>
            ${note ? `<p class="model-role-copy ui-field-help" data-model-role-note>${escapeHtml(note)}</p>` : ''}
            ${matching.map((row, index) => rowHtml(row, index, matching.length)).join('')}
            ${mainNote && slot.slot === 'main' ? `<p class="model-role-copy" id="${escapeHtml(hostId)}-main-note" data-main-follow-note>${escapeHtml(MAIN_FOLLOW_NOTE)}</p>` : ''}
        `;
    }

    function render() {
        const element = host();
        if (!element || destroyed || !loaded) return;
        disposeChoosers();
        if (only) {
            const slot = offeredSlots.find((entry) => entry.slot === only.slot);
            const row = slot && !slot.managed ? soleRow() : null;
            element.innerHTML = slot?.managed ? fixedGroupHtml(slot) : row ? rowHtml(row, only.index || 0, 1) : '';
        } else element.innerHTML = offeredSlots.map(slot => slot.managed ? fixedGroupHtml(slot)
            : `<section class="model-role-group" data-model-role-group="${escapeHtml(slot.slot)}">${groupBodyHtml(slot)}</section>`).join('');
        if (only) bindRoleControls(element);
        else for (const slot of slots) bindGroup(element.querySelector(`[data-model-role-group="${slot.slot}"]`), slot);
        updateCatalogViews();
        for (const row of visibleRows()) void refreshRow(row);
    }

    function updateCatalogViews() {
        const element = host();
        if (!element || destroyed) return;
        const profiles = indexProfilesByHarness(store.snapshot);
        let asked = null;  // the one route whose own endpoints this pass asks for, once per model, after the paint
        const whole = Boolean(sources?.errors?.some(error => error.code === 'scoped_catalog_unsupported'));
        const sourcesFailed = !whole && ['failed', 'transport'].includes(sources?.read_state);
        for (const row of rows) {
            const node = element.querySelector(`[data-model-role="${row.id}"]`);
            if (!node) continue;
            const binding = responseBinding(row), hold = holdOf(binding);
            const responseIdentity = routeOf(row, binding, hold);
            const engineSource = sourceId(row), credentialHarness = descriptors().find(entry => entry.id === engineSource)?.credentialHarness || '';
            const accountRead = showContext && engineSource && !binding.local
                ? accountCatalogRefreshKey(store, { harness: credentialHarness || engineSource, profile: binding.account }) : undefined;
            const accountMoved = row.accountRead !== undefined && row.accountRead !== accountRead;
            row.accountRead = accountRead;
            const context = modelWindowDraft(row, rows, localSlot);
            const windowIdentity = JSON.stringify([responseIdentity, context, accountRead]);
            if (row.responseIdentity && (row.responseIdentity !== responseIdentity || accountMoved)) {
                row.bindingRevision = (row.bindingRevision || 0) + 1;
                if (row.ultrafastFor !== tierIdentity(row)) row.ultrafastFor = null;
                row.responseApplying = 0;  // the previous route's Apply cannot hold this route's read
                const field = node.querySelector('[data-response-limit]');
                if (only && row.responseIdentity !== responseIdentity) delete row.responseEdit;
                else if (hold && row.responseEdit) row.responseEdit = { ...row.responseEdit }; // a prior Apply cannot retire the held entry
                if (field && !row.responseEdit) field.value = '';
                if (field) responseSaved.delete(field);
                const note = node.querySelector('[data-response-note]');
                if (note) note.textContent = 'Route changed; open details to read its maximum, or apply a new value.';
            }
            row.responseIdentity = responseIdentity;
            if (row.windowIdentity !== windowIdentity) {
                row.windowPreview = null;
                row.windowIdentity = element.offsetParent === null ? undefined : windowIdentity;
                if (showContext) {
                    node.querySelector('[data-window-clear]').hidden = true;
                    if (row.windowIdentity && (!accountMoved || accountRead !== null)) void responseLimit(row, node);
                }
            }
            const rowCatalog = catalogs.get(catalogKey(row));
            const read = rowCatalog || catalog;  // the read the line speaks of: the row's own, else the general one
            const local = heldLocal(row);
            // Read again reads again what the line says failed, by the reader it came from (and the source list points to it when
            // it reads the sources): on a core that lists all models together the sources and a key's list are views of its one
            // general read (settings_catalog.js fetchScope), read again with the views it backs; a subscription's list is its own.
            const failed = !local && !keyNote(row) && !remoteOf(row) && catalogReadRetryable(read), legacy = whole || !(supportsScopes?.(settings) ?? true);
            const general = whole || (legacy && sourcesFailed) || (failed && (!rowCatalog || (legacy && !sourceId(row))));
            const ownSources = sourcesFailed && !legacy;
            row.reads = [failed && rowCatalog && !(legacy && general) && (() => refreshRow(row, { force: true })),
                readHostCatalog ? (ownSources || general) && (() => readHostCatalog({ sources: ownSources, catalog: general }))
                    : ownSources ? () => catalogs.read('view=sources', { force: true }) : legacy && general && (() => refreshModelCatalog().then(() => refreshCatalogs({ force: 'unanswered' })))].filter(Boolean);
            node.querySelector('[data-model-role-retry]').hidden = local || !row.reads.length;
            const source = node.querySelector('[data-model-role-source]');
            const options = optionsOf(selectHtml('', sourceGroupsFor(row, {
                sourcesState: sources?.read_state ?? catalog.sources_read_state, accountsKnown: store.accountsKnown,
                hasConfiguredAccounts: accountRows(store.snapshot || {}).length > 0, retryHere: ownSources || (legacy && general),
            }), sourceChoice(row.source)));
            if (source.innerHTML !== options) source.innerHTML = options;
            const account = node.querySelector('[data-model-role-account]');
            const remote = remoteOf(row, effectiveSource(row));
            account.hidden = !hasAccount(row);
            const accountField = node.querySelector('[data-model-role-account-field]');
            if (accountField) accountField.hidden = account.hidden;
            // A remote engine's row pins one of that engine's own accounts, never this computer's.
            const remoteHarness = remote ? (remoteEngines.find((entry) => entry.name === remote.engine)?.sources || [])
                .find((entry) => entry.id === remote.source)?.credentialHarness || '' : '';
            const accountOptions = account.hidden ? '' : optionsOf(selectHtml('', [{ options: remote ? remoteProfileOptions(remoteEngines, remote.engine, remoteHarness, row.account, { labelled: Boolean(only) })
                : profileOptionsFor(profiles[credentialHarness], row.account, { accountsKnown: store.accountsKnown && Boolean(credentialHarness), labelled: Boolean(only) }) }], row.account));
            if (account.innerHTML !== accountOptions) account.innerHTML = accountOptions;
            const modelInput = node.querySelector('[data-model-role-model]');
            modelInput?.setAttribute('placeholder', modelPlaceholder(row));
            const heldTier = heldOption(row, 'processing_preference');  // its own or kept old tier, else along ROLE_FOLLOWS
            const effectiveTier = roleTier(row, heldTier);
            updateModelChooser(modelInput, catalogModelOptions(itemsFor(row).map(item =>
                catalogRouteModelOption(withoutPrice(item, { tiered: tierPriced(effectiveTier), media: row.slot.slot === 'vision' })))),
            local ? [] : catalogPrograms(rowCatalog, {source: sourceId(row), profile: row.account, sources: descriptors()}));
            if (showContext) node.querySelector('[data-model-context-note]').textContent = modelContextNote(row.windowPreview);
            routeNoteInto(node.querySelector('[data-model-route-note]'), row.windowPreview);  // what its server showed of its template
            if (showContext) {
                const tiers = rowTiers(row);
                const select = node.querySelector('[data-model-role-processing]');
                const field = node.querySelector('[data-processing-field]');
                const focused = select === getDoc()?.activeElement;
                const hidden = Boolean(only && redundantStandard(tierOf(row), [effectiveTier], tiers || undefined));
                if (hidden && focused) field.closest('details')?.querySelector('summary')?.focus();
                field.hidden = hidden;
                // a kept old tier reads as the Models-wide tier it was; the select shows it as the tier a Save keeps
                node.querySelector('[data-processing-summary]').textContent = processingIntentLabel(row.processing_preference, effectiveTier);
                // A role's page offers what its route says; the whole list of roles keeps each role's tiers as they are.
                const options = optionsOf(processingSelectHtml('', tierOf(row), { inheritedLabel: inheritedProcessingLabel(row), choices: tierOptions(row, only ? tiers : null) }));
                if (drawnTiers.get(select) !== options) { drawnTiers.set(select, options); select.innerHTML = options; }
                if (!focused) select.value = tierOf(row);  // a kept old tier moves with the route that takes it
                // The tier the role runs on, its own or the one it inherits, as its route says it (and its price by key).
                const note = node.querySelector('[data-processing-capability]');
                note.textContent = field.hidden ? translateString('Standard is the only listed tier for this route.')
                    : tiers && (effectiveTier || tiers.said.lane === 'api') ? tiers.explain(effectiveTier) : '';
                note.dataset.i18nSkip = '';  // composed through tr()/fmt(): it names a model and its source
                // Asked again when the held answers were dropped for another connection under the same value.
                const asking = `${tiers?.route.model}|${tierStore.detailEpoch?.() ?? ''}`;
                if (only && tiers && currentItem(row) && row.tierAsked !== asking) asked = [row, tiers.route, asking];
            }
            const status = node.querySelector('[data-model-role-status]');
            // A source's own read is detailed on its page. Beside the other roles an API row keeps its price.
            const note = catalogReadNote(read, { compact: !sourceId(row) && (!only || whole), retryHere: true });
            const cause = only && !note && summarizeReadErrors(sources?.errors);
            const sourceIssue = local ? '' : whole ? 'This core lists all models together. ' : sourcesFailed ? `Subscription sources could not be read${cause ? `: ${cause}` : ''}. ` : '';
            const choosing = !local && Boolean(choiceNote(row)) && keyNote(row) === choiceNote(row);
            status.classList.toggle('ui-status', choosing);
            if (choosing) status.dataset.tone = 'warn'; else delete status.dataset.tone;
            const accessNote = remoteNote(row) || keyNote(row);
            const ownRoute = !local && !accessNote && Boolean(row.model);  // the line is about the model's own route
            const routed = ownRoute && !note;
            const subscription = sourceId(row), provider = effectiveSource(row), kind = provider.split('@')[0];
            const listedPrice = routed && !subscription && !tierPriced(effectiveTier);
            // Without a listed rate, a ready key's replies can still state a price (`pricing.price_source`: `reported`).
            let price = ownRoute && !subscription && (listedPrice || apiProviders.some(({ id }) => id === provider))
                ? modelPriceWords(listedPrice ? withoutPrice(currentItem(row), { media: row.slot.slot === 'vision' }) : null,
                    { unit: true, kind }) : '';
            if (showContext && listedPrice && price && !effectiveTier && kind === 'openrouter') price = fmt('Catalog rate · {price}', { price });
            const unlisted = rowCatalog?.read_state === 'ok' && !rowCatalog.items.length;
            // A local role may keep a cloud id in its slot: its window is the local model's own row, never that id's.
            const listed = local ? (catalogs.get('provider_id=local')?.items ?? catalog.items).find(item => item.use_local) : currentItem(row);
            // A retained suggestion cannot stand in for a subscription preview whose account moved.
            const previewAccount = row.windowPreview?.window_route?.options?.account_fingerprint;
            const catalogWindow = accountRead === undefined || (previewAccount && previewAccount === listed?.account_fingerprint)
                ? listed?.max_context_window || listed?.context_window : 0;
            const size = !hold && (local || (routed && !(subscription && unlisted))) ? windowWords(row.windowPreview?.window?.tokens
                || catalogWindow) : '';
            const sized = size && fmt('{window} window', { window: size });
            const sameLaneInherit = !row.model && row.source === 'inherit' && !roleBreaksFollow(row, mainRow(), localSlot);
            const inheritedSize = windowWords(row.windowPreview?.window?.tokens ?? (!hasAccount(row) && context.window));
            const inheritFacts = sameLaneInherit && (local || (!accessNote && !note))
                ? [tierNamed(heldTier) ? tierWord(heldTier) : '',
                   inheritedSize && inheritedSize !== size ? fmt('{window} window', { window: inheritedSize }) : ''].filter(Boolean) : [];
            const inheritLine = inheritFacts.length ? `${fmt('Uses {name}', { name: inheritName(row) })} · ${inheritFacts.join(' · ')}` : `Uses ${inheritName(row)}.`;
            const localLine = local && inheritFacts.length ? `Uses the local runtime · ${inheritFacts.join(' · ')}` : 'Uses the local runtime.';
            const plain = !row.model && row.slot.slot === 'fallback' && !localFallbackValue(row, rows, connections) ? 'Choose a model or remove this fallback.'
                : local ? localLine
                : accessNote || (note && price ? `${translateString(note)} ${price}` : note) || (!row.model ? (row.slot.slot === 'main' ? 'Choose a model to continue.' : inheritLine)
                    : subscription ? (unlisted ? 'No models were listed for this source. Your selection is kept.'
                        : 'Uses your subscription. No API key required.') : price || PRICE_UNKNOWN);
            // The model's window beside how it is paid, in the model list's words (DESIGN "Onboarding density"): the
            // window this route is sized with when the server knows one, else the one its catalog publishes; an
            // unknown window is omitted. Where it comes from stays in the fold below.
            const modelFacts = !sized ? plain : routed && !subscription ? `${price || translateString(PRICE_UNKNOWN)} · ${sized}`
                : `${translateString(plain)}${local && inheritFacts.length ? ' · ' : ' '}${sized}.`;
            status.textContent = (translateString(sourceIssue.trim()) + ' ' + modelFacts).trim();
            // A price or a window is composed through the translation seam: the overlay leaves such a line alone.
            if (price || sized || inheritFacts.length) status.dataset.i18nFmt = 'model price'; else delete status.dataset.i18nFmt;
            const errors = validationAttempted ? rowErrors(row) : [];
            const message = node.querySelector('[data-model-role-error]');
            Object.assign(message, { textContent: errors.map((error) => error.message).join(' '), hidden: !errors.length });
            for (const selector of ['[data-model-role-model]', '[data-model-role-context]']) {
                const field = node.querySelector(selector);
                const windowNote = selector === '[data-model-role-context]' ? ` ${inputIdFor(row)}-window-note` : '';
                field?.setAttribute('aria-describedby', `${status.id} ${message.id}${windowNote}`);
                field?.setAttribute('aria-invalid', String(errors.some((error) => error.field === selector)));
            }
        }
        if (asked) { asked[0].tierAsked = asked[2]; void tierStore.readDetail(asked[1]); }
    }

    function refreshRow(row, { force = false, joinPending = false } = {}) {
        if (destroyed) return;
        const key = catalogKey(row);
        if (!key) return;
        if (heldLocal(row) && readApiCatalog && apiCatalogAllowed())
            void catalogs.read('provider_id=local', { force, joinPending });
        if (!sourceId(row) && (!readApiCatalog || !apiCatalogAllowed()
            || !apiProviders.some(provider => provider.id === effectiveSource(row)))) return;
        return catalogs.read(key, { force, joinPending });
    }

    // Read again runs `row.reads`; nothing is drawn anew, so what the owner typed, chose and opened stays.
    async function readAgain(row, button, node) {
        const doc = getDoc();
        const focused = doc?.activeElement === button;
        setButtonBusy(button, true);
        await Promise.allSettled((row.reads || []).map((read) => read()));
        if (destroyed || !button.isConnected) return;
        setButtonBusy(button, false);
        updateCatalogViews();
        // An answered read takes its button away: the caret moves to the row's first field (its picker's face where one is
        // drawn over the select), never to the page.
        if (focused && [null, doc.body, button].includes(doc.activeElement)) (button.hidden ? node.querySelector('[data-source-picker], [data-model-role-source]') : button).focus?.();
    }

    // A remounted row can still hold the very edit this Apply confirmed.
    function routeWritten(fp, writerField, edit) {
        if (destroyed) return;
        responseLanded.set(fp, responseClock);
        for (const other of visibleRows()) {
            const node = host()?.querySelector(`[data-model-role="${other.id}"]`);
            const field = node?.querySelector('[data-response-limit]'), shown = responseSaved.get(field);
            const retired = edit && other.responseEdit === edit;
            if (retired) {
                delete other.responseEdit;
                if (field && edit.route !== routeOf(other)) {
                    field.value = shown?.value ?? '';
                    if (shown) node.querySelector('[data-response-note]').textContent = shown.fact;
                }
            }
            if (field && field !== writerField && (retired || shown?.fp === fp)) void responseLimit(other, node);
        }
    }

    async function responseLimit(row, node, apply = false) {
        // A queued disclosure preview must not supersede an explicit Apply.
        if (!apply && row.responseApplying) return;
        const field = node.querySelector('[data-response-limit]');
        const note = node.querySelector('[data-response-note]');
        const binding = responseBinding(row), { model } = binding, hold = holdOf(binding);
        field.disabled = node.querySelector('[data-response-apply]').disabled = Boolean(hold);
        if (hold) {
            field.value = row.responseEdit?.value ?? '';
            field.removeAttribute('aria-invalid');
            node.querySelector('[data-window-clear]').hidden = true;
            note.textContent = (row.responseEdit ? 'Your entry is kept here. ' : '') + hold + ' After Start, set max output tokens in Settings › Models.';
            return;
        }
        const value = Number(field.value || 0);
        if (apply && (field.validity.badInput || !Number.isSafeInteger(value) || value < 0)) {
            note.textContent = 'Max output tokens must be a positive whole number, or Auto.';
            field.setAttribute('aria-invalid', 'true'); return;
        }
        if (!model || model.endsWith('::')) { note.textContent = 'Choose a model to check its max output tokens.'; return; }
        const identity = routeOf(row, binding, hold), visit = row.bindingRevision, windowIdentity = row.windowIdentity;
        const draft = field.value;
        const edit = row.responseEdit;
        const shownBefore = responseSaved.get(field);
        const expectedFp = edit ? edit.fp : shownBefore?.fp;
        // Apply confirms a number the field shows, typed or read, and clears only a saved number the
        // owner was shown and deliberately emptied. An unread or untouched blank writes nothing: it waits for the read.
        const write = apply && (!edit || edit.route === identity) && (draft !== '' || (edit && Boolean(shownBefore?.value)));
        // An Apply that may write holds its route from the press; a later press of that route waits and sends nothing.
        if (write && expectedFp && responseWriting.has(expectedFp)) {
            note.textContent = 'An earlier Apply of this route is still saving. Apply again when it finishes.'; return;
        }
        if (!shownBefore) note.textContent = 'Reading…';
        const sequence = row.responseSequence = (row.responseSequence || 0) + 1, begun = ++responseClock;
        if (apply) row.responseApplying = sequence;
        const holding = write && Boolean(expectedFp);
        if (holding) responseWriting.add(expectedFp);
        const current = () => !destroyed && sequence === row.responseSequence && node.isConnected
            && identity === routeOf(row) && visit === row.bindingRevision && windowIdentity === row.windowIdentity;
        let saved = false, again = false;
        try {
            const data = await apiClient.responseLimitPreview({ ...binding, role: row.slot.slot, ...modelWindowDraft(row, rows, localSlot) });
            if (!current()) return;
            if (!data.response_limit || !data.route) throw new Error('Max output tokens are not checked');
            // A read begun before a write of its route landed says the number before it: read again, adopting nothing.
            if (responseLanded.get(data.response_ceiling?.route_fp || data.response_limit.route_fp) >= begun) { again = true; return; }
            row.windowPreview = data;
            updateCatalogViews();  // both the role line and its Details say this window
            node.querySelector('[data-window-clear]').hidden = !data.window_ack;
            let evidence = data.response_limit;
            // The owner's saved number, apart from the effective maximum (smaller metadata may govern the send).
            let ceiling = data.response_ceiling || (['owner_ack', 'legacy_owner_ceiling'].includes(evidence.source)
                ? evidence : { max_output_tokens: 0, source: 'none' });
            const { provider, model: routeModel, base_url, options } = data.route;
            const liveEndpoint = provider === 'openrouter';
            const fp = ceiling.route_fp || evidence.route_fp;
            const moved = Boolean(shownBefore?.fp && fp && shownBefore.fp !== fp);
            const exact = Boolean(expectedFp && fp && expectedFp === fp);
            if (holding && exact && !moved && current() && row.responseEdit === edit && field.value === draft) {
                // OpenRouter Apply targets the connection as it stands at POST, but only at the previewed fingerprint.
                // An explicitly named URL would instead edit that old route even if the connection had since moved.
                const result = await apiClient.ownerCapabilityAck({ provider, model: routeModel, options,
                    ...(!liveEndpoint && { base_url }), route_fp: fp, max_output_tokens: value });
                if (!result.ok) throw new Error(result.error || 'Max output tokens could not be saved');
                if (result.ack?.route_fp !== fp || result.ack.max_output_tokens !== value)
                    throw new Error('The saved maximum could not be confirmed for this route.');
                routeWritten(fp, field, edit);
                if (!current()) { again = responseSaved.get(field)?.fp === fp; return; }
                evidence = ceiling = result.ack;
                saved = true;
            }
            const shown = String(ceiling.max_output_tokens || '');
            if (moved && row.responseEdit === edit) delete row.responseEdit;
            const pending = row.responseEdit;
            // First typing can precede the first read. Show the identity before allowing Apply, and
            // never lend this read to an unbound edit that has already left this visit.
            if (pending?.route === identity && pending.visit === visit && !pending.fp && fp) pending.fp = fp;
            const foreign = pending && (pending.route !== identity
                || (pending.fp ? fp && pending.fp !== fp : pending.visit !== visit));
            if (!pending) field.value = shown;
            field.setAttribute('aria-invalid', 'false');
            const words = (count) => `${count.toLocaleString('en-US')} tokens`;
            const source = evidence.source === 'owner_ack' ? 'your maximum'
                : evidence.source === 'legacy_owner_ceiling' ? 'previous cap kept; confirm for this server' : 'model metadata';
            const kept = ceiling.source === 'legacy_owner_ceiling' && evidence.source !== 'legacy_owner_ceiling'
                ? ` Previous cap ${words(ceiling.max_output_tokens)} kept; confirm for this server.` : '';
            const endpoint = base_url ? new URL(base_url) : null;
            const server = endpoint ? ` Server: ${endpoint.host}${endpoint.pathname}.` : '';
            const hint = foreign ? 'Route changed. The number shown was typed for the previous route; edit it to apply it here. '
                : moved ? 'Route changed. Check the new maximum before applying. '
                : write && !exact ? 'Check this route before applying. ' : '';
            const advice = provider === 'claudexor' ? 'Planning allowance only; the native engine controls its response.'
                : 'Stay within the server’s output limit.' + (row.slot.slot === 'main' && provider !== 'local'
                    ? ' Going above the automatic reply cap requires a known context window with room after input.' : '');
            const fact = `${evidence.max_output_tokens && !evidence.stale ? `${words(evidence.max_output_tokens)} · ${source}` : 'Auto: max output tokens unknown'}.${kept}${server} ${advice}`;
            responseSaved.set(field, { value: shown, fp, fact });
            note.textContent = hint + fact;
        } catch (error) {
            if (current()) note.textContent = responseSaved.has(field) ? error.message : `Could not be read. ${error.message}`;
        } finally {
            if (row.responseApplying === sequence) row.responseApplying = 0;
            if (holding) responseWriting.delete(expectedFp);
            if ((saved && current()) || (again && !destroyed && node.isConnected)) void responseLimit(row, node);
        }
    }

    function bindRows(element) {
        for (const row of rows) {
            const node = element.querySelector(`[data-model-role="${row.id}"]`);
            if (!node) continue;  // a role's page draws one row
            if (responseHold) {
                row.windowIdentity = null;
                const field = node.querySelector('[data-response-limit]');
                if (field && row.responseEdit) field.value = row.responseEdit.value;
            } else delete row.responseEdit;
            node.querySelector('[data-model-local]')?.addEventListener('change', (event) => {
                tickLocal(rows.filter((entry) => entry.slot === row.slot), event.target.checked);
                changed(row.slot.slot); updateCatalogViews(); void refreshRow(row);
            });
            node.querySelector('[data-model-role-source]').addEventListener('change', (event) => {
                const followers = following([row]); row.source = sourceFromChoice(event.target.value); row.sourceChosen = true; row.model = ''; row.routeValue = ''; row.account = ''; row.context = 0;
                followers(); changed(row.slot.slot, true); render();
                host()?.querySelector(`[data-model-role="${row.id}"] [data-model-role-model]`)?.focus();
            });
            node.querySelector('.model-role-details')?.addEventListener('toggle', (event) => {
                if (event.target.open) void responseLimit(row, node);
            });
            node.querySelector('[data-window-clear]')?.addEventListener('click', async () => {
                const preview = row.windowPreview;
                if (!preview?.window_route || holdOf(responseBinding(row))) return;
                try {
                    const result = await apiClient.ownerCapabilityAck({ ...preview.window_route, window_tokens: 0 });
                    if (!result.ok) throw new Error(result.error || 'Confirmation could not be cleared');
                    if (!destroyed && node.isConnected && row.windowPreview === preview) await responseLimit(row, node);
                } catch (error) {
                    if (!destroyed && node.isConnected && row.windowPreview === preview) node.querySelector('[data-model-context-note]').textContent = error.message;
                }
            });
            node.querySelector('[data-response-apply]')?.addEventListener('click', () => { void responseLimit(row, node, true); });
            const retry = node.querySelector('[data-model-role-retry]');
            retry?.addEventListener('click', () => { void readAgain(row, retry, node); });
            // A typed maximum is a draft of the route it was typed for until Apply. In the whole list (setup) it is an edit
            // of its role if the role has a route; under a blank Main it claims nothing, so Main still takes its first proposal.
            node.querySelector('[data-response-limit]')?.addEventListener('input', (event) => {
                if (event.target.disabled) return;
                const route = routeOf(row);
                const fp = row.responseIdentity === route ? responseSaved.get(event.target)?.fp : '';
                row.responseEdit = { route, fp, visit: row.bindingRevision, value: event.target.value };
                if (!only && responseModel(row)) changed(row.slot.slot);
            });
            const input = getDoc().getElementById(inputIdFor(row));
            input.addEventListener('input', (event) => {
                const before = effectiveSource(row), followers = following([row]);  // the empty roles that use this one
                const picked = routeCatalogPick(event, modelRoleValue(row), before, row.savedRouteValue);
                if (picked === null) return;
                row.anchor = picked ?? row.anchor ?? modelRoleValue(row);  // its route before the first edit, a pick or a route spelled in full
                row.model = input.value;
                row.routeValue = '';
                const cap = node.querySelector('[data-response-limit]');
                if (!responseHold) delete row.responseEdit;
                if (cap && !row.responseEdit) cap.value = '';
                if (cap) responseSaved.delete(cap);
                const capNote = node.querySelector('[data-response-note]');
                if (capNote && !responseHold) capNote.textContent = 'Route changed; open details to read its maximum, or apply a new value.';
                if (row.source === 'inherit' && row.model) row.source = before;
                if (!row.model && !['main', 'fallback'].includes(row.slot.slot)) row.source = 'inherit';
                // A head its anchor's id carries stays part of its subscription's or engine's id: typing never moves its source (#3404).
                const own = picked === undefined && row.model.includes('::') ? composeModelSource(row.source, row.model, row.anchor) : '';
                if (own && own !== row.model.trim()) row.routeValue = own;
                else if (picked !== undefined || row.model.includes('::')) {
                    const route = (picked ?? row.model).trim();
                    const parsed = parseModelSource(route);
                    Object.assign(row, parsed);
                    if (parsed.valid !== false && parsed.model) row.routeValue = row.anchor = route;
                }
                const size = node.querySelector('[data-model-role-context]');
                if (moveRoleOptions(row, before, effectiveSource(row)) && size) size.value = row.context || '';
                followers(); changed(row.slot.slot, true); updateCatalogViews();
                for (const item of visibleRows()) void refreshRow(item);
            });
            // An explicitly typed route stays stored as typed; show its native name after editing.
            input.addEventListener('change', () => {
                if (row.routeValue && input.value.trim() === row.routeValue) input.value = row.model;
            });
            node.querySelector('[data-model-role-account]').addEventListener('change', (event) => {
                row.account = event.target.value; changed(row.slot.slot); updateCatalogViews(); void refreshRow(row);
            });
            bindWindowField(row, node.querySelector('[data-model-role-context]'), () => { changed(row.slot.slot); updateCatalogViews(); });
            node.querySelector('[data-model-role-processing]')?.addEventListener('change', async (event) => {
                const picked = event.target.value;
                if (picked && !tierOptions(row, only ? rowTiers(row) : null).some((option) => option.value === picked && !option.disabled)) {
                    event.target.value = tierOf(row);
                    return;
                }
                // Main's Ultrafast asks first; a cancel leaves the draft, and its select, as they were.
                if (picked === 'ultrafast' && row.slot.slot === 'main' && !(await confirmUltrafast(row))) {
                    if (!destroyed) event.target.value = tierOf(row);
                    return;
                }
                // The owner's pick, Default too: no kept old tier fills this role any more.
                Object.assign(row, { processing_preference: picked, tierChosen: true }); changed(row.slot.slot, false, true); updateCatalogViews();
            });
            for (const [selector, delta] of [['[data-model-up]', -1], ['[data-model-down]', 1]]) {
                node.querySelector(selector)?.addEventListener('click', () => {
                    const index = rows.indexOf(row);
                    [rows[index], rows[index + delta]] = [rows[index + delta], rows[index]];
                    changed(row.slot.slot, true); render();
                    host()?.querySelector(`[data-model-role="${row.id}"] ${selector}`)?.focus();
                });
            }
            node.querySelector('[data-model-remove]')?.addEventListener('click', () => {
                const siblings = rows.filter((entry) => entry.slot === row.slot);
                const next = siblings[siblings.indexOf(row) + 1] || siblings[siblings.indexOf(row) - 1];
                rows = rows.filter((entry) => entry !== row); changed(row.slot.slot, true); render();
                // The caret moves to the fallback now in this place, else to Add (DESIGN "List editors").
                const shown = next && host()?.querySelector(`[data-model-role="${next.id}"]`);
                if (shown) revealNewRow(shown, shown.querySelector('[data-model-role-model]'));
                else host()?.querySelector('[data-model-add]')?.focus();
            });
        }
    }

    function bindGroup(group, slot) {
        if (!group) return;
        bindRoleControls(group);
        group.querySelector('[data-model-local]')?.addEventListener('change', (event) => {
            tickLocal(rows.filter((row) => row.slot === slot), event.target.checked);
            changed(slot.slot); updateCatalogViews(); for (const row of visibleRows()) void refreshRow(row);
        });
        group.querySelector('[data-model-add]')?.addEventListener('click', () => {
            const row = newRow(slot);
            rows.push(row); changed(slot.slot, true); render();
            const added = host()?.querySelector(`[data-model-role="${row.id}"]`);
            revealNewRow(added, added?.querySelector('[data-model-role-model]'));
        });
    }

    return {
        // `keep`: a role's page holding typed fields keeps that role as typed; the rest follows the read (keys, Main, processing).
        load(value, contract = {}, { keep = false } = {}) {
            const kept = keep && only && loaded ? soleRow() : null;
            validationAttempted = false;
            settings = { ...value }; offeredSlots = contract.modelSlots || offeredSlots;
            // A kept old tier fills roles on the routes they get (retainedTierOf): the rows hold the map it fills after.
            retained = settings._meta?.retained_tier?.tier ? settings._meta.retained_tier : null;
            if (retained?.launch) settings[MODEL_PROCESSING_PREFERENCES_KEY] = retained.launch;
            slots = offeredSlots.filter((slot) => !slot.managed);
            providerProfiles = contract.providerProfiles || providerProfiles;
            // A connection read anew under another revision: the transport limits held for it are not this one's.
            const revisionsBefore = loaded ? JSON.stringify(settingsRevisions) : null;
            settingsRevisions = (Array.isArray(settings._meta?.connections) ? settings._meta.connections : []).map((row) => [row?.id, row?.revision]);
            if (revisionsBefore !== null && revisionsBefore !== JSON.stringify(settingsRevisions)) {
                const before = new Map(JSON.parse(revisionsBefore));
                const changed = new Set(settingsRevisions.filter(([id, revision]) => before.get(id) !== revision).map(([id]) => id)
                    .concat([...before.keys()].filter((id) => !settingsRevisions.some(([seen]) => seen === id))));
                catalog = dropTransport(catalog, changed);
                for (const id of changed) catalogs.invalidate(modelSlotCatalogQuery(id));
                // A read already out answers for the earlier source and is not adopted; a role's page reads anew.
                invalidateModelCatalogReads();
                if (only) void refreshModelCatalog();
            }
            connections = apiConnections(settings, providerProfiles);
            mainChoice = Array.isArray(settings._meta?.main_connection_choice) ? settings._meta.main_connection_choice : [];
            apiProviders = configuredApiProviders(settings, providerProfiles);
            const previous = responseHold ? rows.filter(row => row.slot.slot !== 'fallback' || modelRoleValue(row)) : [];
            rows = [];
            for (const fresh of modelRoleRows(settings, slots)) {
                const row = withId(fresh), index = previous.findIndex(old => old.slot.slot === row.slot.slot);
                if (index >= 0) {
                    const old = previous.splice(index, 1)[0];
                    row.responseEdit = old.responseEdit;
                    row.responseIdentity = old.responseIdentity;
                    row.bindingRevision = (old.bindingRevision || 0) + 1;
                }
                rows.push(row);
            }
            markChosenTiers(rows, retained);
            // A role's page past the saved fallbacks holds a new one, unsaved until its Save.
            const fallback = only?.slot === 'fallback' && slots.find((slot) => slot.slot === 'fallback');
            if (fallback && !soleRow()) rows.push(newRow(fallback));
            const at = kept ? rows.indexOf(soleRow()) : -1;
            if (at >= 0) rows[at] = Object.assign(kept, { slot: rows[at].slot, savedRouteValue: rows[at].savedRouteValue });
            loaded = true;
            // A kept draft includes the browser's unfinished number, selection and open Details, not just row values.
            if (at >= 0 && host()?.querySelector(`[data-model-role="${kept.id}"]`)) {
                updateCatalogViews();
                void refreshRow(kept);
            } else render();
        },
        mount() {
            getDoc()?.addEventListener?.('harness-maintenance:settled', onMaintenanceSettled);
            // The prices are composed words the overlay leaves alone: a language change says them again.
            globalThis.window?.addEventListener?.('ouro:language-changed', updateCatalogViews);
            if (!disposeStatus) disposeStatus = bindStatusSurface(store, { elementId: hostId, doc: getDoc,
                listener: updateCatalogViews });
            // A role's page hears its model's own endpoints arrive.
            if (only && showContext && !disposeTiers) disposeTiers = tierStore.subscribe(updateCatalogViews);
            if (!responseHold || !host()?.querySelector('[data-model-role]')) render();
        },
        refreshCatalogs,
        resetCatalogs() { catalogs.reset(); sources = null; connectionLists = {}; },
        adoptSources(data) { sources = data; updateCatalogViews(); },
        adoptCatalog(data = {}, { connectionCatalogs } = {}) {
            // The wizard supplies its already-merged general snapshot plus explicitly read connection lists.
            connectionLists = connectionCatalogs || {};
            catalog = connectionCatalogs ? withConnectionCatalogs(data, connectionCatalogs) : mergeModelCatalog(catalog, data);
            // An updated general read cannot stand in for the selected account. Re-read just the visible
            // subscription scope when its own evidence failed or belongs to another identity.
            if (Array.isArray(data.items)) {
                for (const row of visibleRows()) {
                    const own = catalogs.get(catalogKey(row));
                    if (!sourceId(row) || !own) continue;
                    const tiers = rowTiers(row);
                    if (!own.current || (tiers && tiers.index !== indexOf(own)))
                        void refreshRow(row, { force: true, joinPending: true });
                }
            }
            updateCatalogViews();
        },
        /** A rejected pinned binding retires that scope's held evidence, not the saved assignment. A request
         *  started before the refusal cannot put it back; the next visit to the scope reads it again. */
        invalidateAccountCatalog({ value, account }) {
            const key = modelSlotCatalogQuery(parseModelSource(value).source, account);
            if (catalogs.invalidate(key)) {
                const row = visibleRows().find(candidate => catalogKey(candidate) === key);
                if (row) void refreshRow(row);
            }
            updateCatalogViews();
        },
        /** What the saved remote engines serve (``settings_engine_connections.readRemoteEngines``): their models and
         *  accounts join the choices; the rows and what is typed in them stay as they are. */
        adoptRemoteEngines(list = []) { remoteEngines = Array.isArray(list) ? list : []; remoteTierIndex = null; remoteEnginesKnown = true; updateCatalogViews(); },
        /** The wizard names only slots still owned by the proposal; every other row stays as drafted. A named one-row role takes its values in its
         *  own bound controls (focus, an open Source list and Details stay); a Fallback list is redrawn; an empty role moved to another source leaves its options on the old one (`onOptionsMoved(draft)`). */
        adoptProposal(patch = {}, { mainConnectionChoice = null } = {}) {
            if (destroyed || !loaded || only) return false;
            const named = slots.filter(slot => slot.settingKey in patch);
            if (!named.length) return false;
            mainChoice = Array.isArray(mainConnectionChoice) ? mainConnectionChoice : [];
            const element = host(), followers = following(rows.filter((entry) => named.includes(entry.slot)));
            for (const slot of named) {
                settings[slot.settingKey] = patch[slot.settingKey];
                const group = element?.querySelector(`[data-model-role-group="${slot.slot}"]`);
                const row = slot.slot !== 'fallback' && rows.find(entry => entry.slot === slot);
                if (row) {  // the object its controls are bound to; its kept route identity tells the next paint of the move
                    delete row.anchor; delete row.valid;
                    Object.assign(row, modelRoleRow(settings, slot, settings[slot.settingKey]));
                    const input = group?.querySelector(`[data-model-role="${row.id}"]`)?.querySelector('[data-model-role-model]');
                    if (input) input.value = row.model;
                    continue;
                }
                rows = rows.filter(entry => entry.slot !== slot);
                for (const fresh of modelRoleRows(settings, [slot])) rows.push(withId(fresh));
                if (!group) continue;
                // A field merely entered there keeps the caret: its replacement has the same id.
                const focused = group.contains(getDoc().activeElement) ? getDoc().activeElement.id : '';
                chooserDisposers.get(group)?.();
                group.innerHTML = groupBodyHtml(slot);
                bindGroup(group, slot);
                if (focused) getDoc().getElementById(focused)?.focus({ preventScroll: true });
            }
            if (followers().length) onOptionsMoved(collect());  // the draft holds the options the moved empty roles have now
            updateCatalogViews(); if (element) for (const row of visibleRows()) void refreshRow(row);
            return true;
        },
        refreshResponseBindings: updateCatalogViews,
        retainedTier: () => retained && { tier: retained.tier, launch: retained.launch },  // the kept old tier shown, or null
        collect, sourceDeclared, modelListed: () => rows.every((row) => (catalogs.get(catalogKey(row))?.current?.items || []).some((item) => catalogEntryIdentity(item).source === row.source && catalogEntryIdentity(item).model === row.model.trim())),
        validateAll,
        /** The one role of `only` as its Save writes it, its refusals, the slot a deployment fixes, its `localLane` (localFallbackValue);
         *  `processing` its own tier, `tier` the one it shows (a kept old tier fills it), `tierChosen` a pick, Default too. */
        entry() {
            const row = only && loaded ? soleRow() : null;
            return row && { value: modelRoleValue(row), account: savedAccount(row), tier: tierOf(row), tierChosen: Boolean(row.tierChosen),
                context: Number(row.context || 0), processing: row.processing_preference, local: Boolean(row.local),
                errors: rowErrors(row).map(({ message }) => message), slot: row.slot, localLane: Boolean(localFallbackValue(row, rows, connections)),
                // the revision of the key its route sends to, as this page shows it ('' none, null not named)
                revision: sourceRevision(row), tierBinding: row.processing_preference === 'ultrafast' ? rowBinding(row) : '' };
        },
        /** Whether a Save must first ask about Main's Ultrafast: the draft holds it for a route nobody was asked about
         *  (the model or the account changed since the question, or it came past it), unless it is the stored one,
         *  left as `read` (the role's `entry()` as read) had it. `confirmUltrafast()` is that question. */
        ultrafastUnasked(read = null) {
            const row = only && loaded ? soleRow() : null;
            if (!row || row.slot.slot !== 'main' || row.processing_preference !== 'ultrafast') return false;
            const entry = this.entry();
            if (read && ['value', 'account', 'local', 'processing'].every((key) => read[key] === entry[key])) return false;
            return row.ultrafastFor !== tierIdentity(row) || (read?.processing !== 'ultrafast' && !canChooseTier('ultrafast', rowTiers(row) || {}));
        },
        confirmUltrafast: (carry = false) => confirmUltrafast(soleRow(), carry),
        /** Whether the role's route now offers Ultrafast to be asked about (so `confirmUltrafast()` opens its
         *  question), and what that route says of it. */
        ultrafastOffered: () => Boolean(only && loaded && soleRow() && canChooseTier('ultrafast', rowTiers(soleRow()) || {})),
        ultrafastWords: () => (only && loaded && soleRow() && rowTiers(soleRow())?.explain('ultrafast')) || '',
        noteSaveAttempt() { validationAttempted = true; updateCatalogViews(); },
        validate() {
            return validateAll()[0] || '';
        },
        destroy() {
            getDoc()?.removeEventListener?.('harness-maintenance:settled', onMaintenanceSettled);
            globalThis.window?.removeEventListener?.('ouro:language-changed', updateCatalogViews);
            destroyed = true; disposeStatus?.(); disposeStatus = null;
            disposeTiers?.(); disposeTiers = null;
            disposeChoosers();
            catalogs.dispose();
        },
    };
}

/* ---- Settings › Models (docs/DESIGN.md "Settings") ----------------------------------------------------------------
   The list (`models`): the Main model, the fallbacks in their order, a line per other role with the route it uses
   now, then the rows around them and the fold. A role's page (`models/role/<slot>`, `models/role/fallback/<n>`): its
   form with its own Save. The words of a role are its hand-written row (settings_rows.js). A Save changes the role's
   own keys on a fresh read: the checker's keys (consciousness_api.js SAFETY_MODEL_KEYS) go through the owner's checker
   transaction and the rest through the generic save, each with the tokens of that read. */

const ROLE_ORDER = ['light', 'vision', 'consciousness', 'safety'];
const IMAGES = rowById('OUROBOROS_IMAGE_INPUT_MODE');
const canon = (key, value) => {
    if (MAP_KEYS.includes(key)) {
        const map = modelRoleMap(value);
        return JSON.stringify(map, key === MODEL_PROCESSING_PREFERENCES_KEY ? Object.keys(map).sort() : null);
    }
    return JSON.stringify(key.startsWith('USE_LOCAL_') || key === LOCAL_FALLBACK_ONLY_KEY ? truthy(value) : String(value ?? ''));
};
CODECS.modelKeys = {
    // Effective tiers can confirm a write only with a saved map, never from a partial Main projection.
    read: (settings, row) => settings && !row.projectRetainedMainTier ? row.keys.map((key) => key === MODEL_PROCESSING_PREFERENCES_KEY
        && settings._meta?.role_tiers_saved !== true ? null : canon(key, settings[key])) : undefined,
    body: (value, row) => Object.fromEntries(row.keys.map((key, i) => [key, JSON.parse(value[i])])),
};
const settledAs = (state, message = '') => ({ state, effect: 'now', withheld: '', message, code: '' });  // an Outcome no write answered

/** Write the keys of `body` that differ from the read `fresh`: the checker's first, then the rest. Answers the
 *  Outcome of the last write; `partly` marks a second write that did not land after the first did. `unless` names
 *  keys that are not written and must still be as `fresh` read them (their tokens go as conditions of each write,
 *  ARCHITECTURE §7: a condition is checked per key under the lock): changed meanwhile, the write is refused. `held`
 *  are conditions the page showed (such as the confirmed connection). `chooseTier` authors the tier map even if it reads equal. */
export async function writeModelKeys(id, body, fresh, { ask, unless = [], held = {}, chooseTier = false, projectRetainedMainTier = false } = {}) {
    const changed = Object.keys(body).filter((key) => (chooseTier && key === MODEL_PROCESSING_PREFERENCES_KEY)
        || canon(key, body[key]) !== canon(key, fresh[key]));
    const parts = [['checker', changed.filter((key) => SAFETY_MODEL_KEYS.includes(key))], ['generic', changed.filter((key) => !SAFETY_MODEL_KEYS.includes(key))]];
    let last = null;
    for (const [writer, keys] of parts) {
        if (!keys.length) continue;
        const tokens = Object.fromEntries([...keys, ...unless.filter((key) => !changed.includes(key))]
            .map((key) => [key, fresh._meta?.tokens?.[key]]).filter(([, token]) => token).concat(Object.entries(held)));
        const outcome = await commitSetting({ id: `${id}#${writer}`, keys, writer, codec: 'modelKeys', control: { kind: 'custom' }, projectRetainedMainTier },
            keys.map((key) => canon(key, body[key])), { ifUnchanged: Object.keys(tokens).length ? tokens : '', ask });
        if (!landed(outcome)) return last ? { ...outcome, partly: true } : outcome;
        last = outcome;
    }
    return last || settledAs('unchanged');
}

// What a Save says (PINS section 5, an editor's line): when it applies, a refusal, another device's change.
export function saveWords(outcome, saved = 'Saved') {
    if (outcome.state === 'unchanged') return { text: 'Nothing to save.', tone: 'muted' };
    const line = outcomeLine({ id: 'models', keys: [], control: { kind: 'custom' } }, { ...outcome, old: undefined, withheld: 'structure' });
    const words = line ? { text: line.note ? `${line.text}. ${line.note}` : line.text, tone: line.tone, details: line.details } : { text: 'Saved', tone: 'ok' };
    if (outcome.partly) return { ...words, text: `Partly saved. ${words.text}`, tone: 'danger' };
    return landed(outcome) && saved !== 'Saved' ? { ...words, text: words.text.replace(/^Saved/, saved) } : words;
}

const slotsOf = (settings) => (Array.isArray(settings?._meta?.setup_contract?.modelSlots) ? settings._meta.setup_contract.modelSlots : []);
const wordsOf = (id) => HAND_WRITTEN.find((row) => row.id === id) || { id, keys: [], name: id, meta: '' };

const CONTEXT_WORDS = { nano: 'Nano', low: 'Low', max: 'Max' };
const SEARCH_SOURCES = [['auto', 'Auto'], ['openai', 'OpenAI'], ['openrouter', 'OpenRouter'], ['anthropic', 'Anthropic'],
    ['ddgs', 'DuckDuckGo'], ['deepseek', 'DeepSeek']];

function mountModels(container, { path, ctx }) {
    const custom = (row) => `<button type="button" class="btn btn-default btn-sm" id="btn-refresh-model-catalog" data-models-action>${escapeHtml(row.control.label)}</button>`;
    const doors = [...ROLE_ORDER, 'websearch'].map((slot) => ({ ...wordsOf(`models:${slot}`), control: { kind: 'door', to: `models/role/${slot}` } }));
    const door = (row) => settingsRow(row).replace('data-setting-door', `data-setting-door data-entry-id="${row.id.split(':')[1]}"`);
    // How images reach a model stands right under the model that describes them: two rows, one writer each.
    const roles = doors.map((row) => door(row) + (row.id === 'models:vision' ? settingsRow(IMAGES) : '')).join('');
    doors.push({ ...wordsOf('models:auto'), control: { kind: 'door', to: 'models/auto' } });  // not a role: its own card under Main
    const plain = rowsOf('models', { fold: false }).filter((row) => row !== IMAGES).map((row) => settingsRow(row, { custom })).join('');
    // The catalogue a model sheet already holds: its descriptors brand the routes they name, and no read of its
    // own starts for a mark (the home's Models door reads the same held list, settings_home.js).
    const heldSources = () => {
        const sources = modelCatalog.catalog()?.model_sources;
        return Array.isArray(sources) ? sources : [];
    };
    // A subscription's name is an authored label (a product's or the owner's); the words around it are chrome.
    // Two elements, never one text beside a child: a translation may rewrite the words, never the name.
    // With `live`, the authored span carries the escaped source id and `paintCatalogMeta` fills its text so the
    // surrounding row markup stays descriptor-independent.
    const sourceWordsHtml = (words, { live = false } = {}) => (words.label
        ? `<span data-i18n-authored${live && words.mark ? ` data-source-id="${escapeHtml(words.mark)}"` : ''}>${live && words.mark ? '' : escapeHtml(words.label)}</span><span>${escapeHtml(words.source.slice(words.label.length))}</span>`
        : escapeHtml(words.source));
    container.innerHTML = `<section class="ui-card settings-card" data-setting-row="models:main">
            <h3 class="settings-card-title">${escapeHtml(wordsOf('models:main').name)}</h3>
            <p class="settings-card-lead">${escapeHtml(wordsOf('models:main').meta)}</p>
            <div class="settings-rows models-main" data-entry-id="main"></div>
            <p class="settings-card-note">${escapeHtml(MAIN_FOLLOW_NOTE)}</p>
            ${mainMemoryDisclosure}
        </section>
        <section class="ui-card settings-card"><div class="settings-rows">${settingsRow(doors.at(-1))}</div></section>
        <section class="ui-card settings-card" data-setting-row="models:fallbacks">
            <div class="settings-card-head"><h3 class="settings-card-title">Fallback models</h3>
                <span class="ui-result" data-entry-result role="status" aria-live="polite"></span>
                <div class="ui-section-actions"><button type="button" class="btn btn-default btn-sm" data-fallback-add>Add fallback</button></div></div>
            <p class="settings-card-lead">${escapeHtml(wordsOf('models:fallbacks').meta)}</p>
            <div class="settings-rows" data-models-fallbacks></div>
        </section>
        <section class="ui-card settings-card"><h3 class="settings-card-title">Other roles</h3>
            <p class="settings-card-lead">Each uses Main until you give it a model of its own.</p>
            <div class="settings-rows">${roles}</div></section>
        <section class="ui-card settings-card"><div class="settings-rows">${plain}</div></section>
        <section class="ui-card settings-card"><details class="ui-disclosure" data-settings-fold>
            <summary>More: processing, prompt cache, requests at once</summary>
            <div class="settings-rows" data-models-fold></div></details></section>`;
    // The catalogue's own result (settings_catalog.js writes it by this id) stands under its row's words and door, as
    // every row's result does (settings.css "A row's result").
    container.querySelector('[data-setting-row="models:catalogue"]')
        ?.appendChild(Object.assign(container.ownerDocument.createElement('span'), { id: 'settings-model-catalog-status', className: 'ui-result settings-row-result' }));
    const bound = bindSettingRows(container, { rows: doors, ask: ctx.ask, custom, openDoor: (row) => ctx.openSettings(row.control.to) });
    const foldHost = container.querySelector('[data-models-fold]');
    const entryResult = container.querySelector('[data-entry-result]');
    let fold = null;
    let shown = '', drawnFallbacks = '';   // the fallbacks as drawn: a press acts on these, never on a list that changed meanwhile
    let mainPainted = null;                // Main's route as last drawn: { value, account, local, note }
    let mainMetaShown = null;              // the meta line last given to the DOM (a late descriptor compares against it)
    // A row's value at its end, before its chevron: made once, then only its words change.
    const say = (id, text, follows = false) => {
        const node = container.querySelector(`[data-setting-row="${id}"]`);
        let span = node?.querySelector('[data-row-value]');
        if (node && !span) {
            span = Object.assign(container.ownerDocument.createElement('span'), { className: 'settings-row-value' });
            span.setAttribute('data-row-value', '');
            const box = node.querySelector('.ui-row-actions');
            box.insertBefore(span, box.firstChild);
        }
        if (span && span.textContent !== text) span.textContent = text;
        if (span && follows) span.setAttribute('data-follows', ''); else span?.removeAttribute('data-follows');
    };
    // A role whose key cannot send says so in its line, in place of its description, until it can again: the door's
    // own words, so the row painter paints them; the tone is the line's mark.
    const plainMeta = new Map(doors.map((row) => [row.id, row.meta]));
    const warn = (id, text) => {
        const door = doors.find((row) => row.id === id);
        if (door) door.meta = text || plainMeta.get(id);
        const meta = container.querySelector(`[data-setting-row="${id}"]`)?.querySelector('[data-setting-meta]');
        if (text) meta?.setAttribute('data-tone', 'warn'); else meta?.removeAttribute('data-tone');
    };
    // Main's two catalogue-decided slots and each fallback's authored source name: only these change when a descriptor
    // arrives late; an unchanged result writes nothing (and no row or focused button is redrawn for it).
    const mainMetaHtml = (value, account, local, note, sources = heldSources(), connections = mainPainted?.connections) => {
        if (note) return `<span>${escapeHtml(note)}</span>`;
        const words = routeWords(value, { account, local, modelSources: sources, connections });
        return `${routeMark(value, { local, modelSources: sources })}<span>${sourceWordsHtml(words)}</span>`;
    };
    function paintCatalogMeta() {
        const sources = heldSources();
        if (mainPainted) {
            const meta = container.querySelector('.models-main-meta');
            const html = meta ? mainMetaHtml(mainPainted.value, mainPainted.account, mainPainted.local, mainPainted.note, sources) : null;
            if (meta && html !== mainMetaShown) meta.innerHTML = mainMetaShown = html;
        }
        container.querySelector('[data-models-fallbacks]')?.querySelectorAll('[data-source-id]').forEach((node) => {
            const label = sourcePresentation(node.dataset.sourceId, sources).label;
            if (node.textContent !== label) node.textContent = label;
        });
    }
    const paint = (settings) => {
        const slots = Object.fromEntries(slotsOf(settings).map((slot) => [slot.slot, slot]));
        const accounts = modelRoleMap(settings[MODEL_ACCOUNTS_KEY]);
        const local = (slot) => (Boolean(slots[slot]?.settingsToggleId) && truthy(settings[`USE_LOCAL_${slot.toUpperCase()}`]))
            || usesLocalSuffix(slot, settings[slots[slot]?.settingKey]);
        const engines = engineConnectionRows(settings.OUROBOROS_ENGINE_CONNECTIONS);
        const profiles = settings._meta?.setup_contract?.providerProfiles || {};
        const connections = apiConnections(settings, profiles);
        const route = (slot, follows) => routeWords(settings[slots[slot]?.settingKey], { follows, account: accounts[slot],
            local: local(slot), modelSources: heldSources(), engines, connections });
        const keyWords = (value, onLocal) => {
            const problem = onLocal ? '' : routeKeyProblem(value, settings, profiles);
            return problem ? keyProblemLine(problem, apiProviderLabel(parseModelSource(value).source, profiles, connections)) : '';
        };
        const mainValue = String(settings[slots.main?.settingKey] || '');
        const mainLocal = local('main');
        // Several keys of Main's provider and no built-in one: Main waits for the owner's choice (#2969), said here too.
        const choice = !mainLocal && Array.isArray(settings._meta?.main_connection_choice) ? settings._meta.main_connection_choice : [];
        const labels = choice.length > 1 ? choice.map((id) => connections.find((entry) => entry.id === id)?.label || id) : [];
        const main = route('main');
        const pageRows = modelRoleRows(settings, Object.values(slots));
        const roleSummary = (slot) => roleSummaryWords(slot, { settings, slots, pageRows, local, mainLocal, route,
            routeWords, tierNamed, tierWord, windowWords, sources: heldSources(), engines });
        const mainNote = labels.length ? `Choose the key it uses: ${labels.slice(0, -1).join(', ')} or ${labels.at(-1)}.`
            : keyWords(mainValue, local('main'));
        mainPainted = { value: mainValue, account: accounts.main || '', local: local('main'), note: mainNote, connections };
        mainMetaShown = mainMetaHtml(mainPainted.value, mainPainted.account, mainPainted.local, mainPainted.note);
        // The answer is one row: the model, under it the source with its own mark (or what is wrong with its key), and
        // the chevron of a row that opens a level. The role's name is the object's title above.
        container.querySelector('.models-main').innerHTML = `<button type="button" class="ui-row settings-row models-main-row" data-kind="door" data-entry-open${mainNote || main.source ? '' : ' data-no-meta'}>
            <span class="ui-row-title models-main-name">${escapeHtml(main.follows || labels.length ? 'Not chosen yet' : main.name)}</span>
            <span class="ui-row-meta models-main-meta"${mainNote ? ' data-tone="warn"' : ''}>${mainMetaShown}</span>
            <span class="ui-row-actions">${doorSign('models/role/main')}</span></button>`;
        const list = fallbackEntries(settings);
        shown = list.map((entry) => entry.value).join(',');
        const localFallback = truthy(settings.USE_LOCAL_FALLBACK);
        const fallbackHtml = list.map((entry, index) => {
            const note = keyWords(entry.value, localFallback);
            const words = routeWords(entry.value, { account: entry.account, local: localFallback, modelSources: heldSources(), engines, connections });
            // A lone fallback has no order to change: its head keeps its chevron and Remove (owner decision, 27.11.2026).
            const order = list.length > 1 ? `<button type="button" class="btn btn-ghost btn-sm" data-fallback-move="-1" aria-label="Move fallback ${index + 1} up" ${index ? '' : 'disabled'}>${SHELL_ICONS.orderUp}</button>
                    <button type="button" class="btn btn-ghost btn-sm" data-fallback-move="1" aria-label="Move fallback ${index + 1} down" ${index < list.length - 1 ? '' : 'disabled'}>${SHELL_ICONS.orderDown}</button>` : '';
            return `<div class="ui-row settings-head" data-entry-id="fallback/${index + 1}" data-actions>
                <span class="settings-head-glyph settings-head-order" aria-hidden="true">${index + 1}</span>
                <button type="button" class="settings-head-open ui-hit-area" data-entry-open><span class="ui-row-title">${escapeHtml(words.name)}</span><span class="ui-row-meta"${note ? ' data-tone="warn"' : ''}>${note ? escapeHtml(note) : sourceWordsHtml(words, { live: true })}</span></button>
                <div class="ui-row-actions">${order}<button type="button" class="btn btn-danger btn-sm" data-fallback-remove>Remove</button>${doorSign()}</div></div>`;
        }).join('') || '<p class="settings-card-lead">No fallback yet.</p>';
        if (fallbackHtml !== drawnFallbacks) container.querySelector('[data-models-fallbacks]').innerHTML = drawnFallbacks = fallbackHtml;
        paintCatalogMeta();
        for (const slot of ROLE_ORDER) {
            const words = roleSummary(slot);
            say(`models:${slot}`, words.name, words.follows);
            warn(`models:${slot}`, keyWords(settings[slots[slot]?.settingKey], local(slot)));
        }
        const auto = autoRouteOf(settings);
        say('models:auto', auto.enabled ? 'On' : 'Off');
        warn('models:auto', auto.enabled ? AUTO_ROUTE_FIELDS.map((field) => keyWords(auto[field], false)).find(Boolean) : '');
        say('models:websearch', Object.fromEntries(SEARCH_SOURCES)[settings.OUROBOROS_WEBSEARCH_BACKEND || 'auto'] || String(settings.OUROBOROS_WEBSEARCH_BACKEND));
        say('models:context', CONTEXT_WORDS[String(settings.OUROBOROS_CONTEXT_MODE || '').toLowerCase()] || String(settings.OUROBOROS_CONTEXT_MODE || ''));
        // The fold's rows are drawn once their values are read.
        if (!fold) {
            const rows = rowsOf('models', { fold: true });
            foldHost.innerHTML = rows.map((row) => settingsRow(row)).join('');
            fold = bindSettingRows(foldHost, { rows, ask: ctx.ask });
        }
        fold.paint();
        bound.paint();
        return mainLocal || parseModelSource(mainValue).source.startsWith('openai-compatible');
    };
    const { read, dispose: disposeMemoryMeter } = bindMainMemoryMeter(container, { path, ctx, paint });
    // The fallbacks as one write: `change` answers the next list from the fresh one, or null to leave it.
    const writeFallbacks = async (button, change, saved) => {
        setResult(entryResult, {});
        setButtonBusy(button, true);
        let outcome = settledAs('changed_elsewhere');
        try {
            const fresh = await ctx.readSettings();
            const list = fallbackEntries(fresh);
            if (list.map((entry) => entry.value).join(',') === shown) outcome = await writeModelKeys('models:fallbacks', fallbackBody(fresh, change(list)), fresh, { ask: ctx.ask });
        } catch (error) { outcome = settledAs('refused', error?.message || String(error)); }
        await read();
        setButtonBusy(button, false);
        setResult(entryResult, saveWords(outcome, saved));
    };
    const onClick = async (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        if (hit('[data-models-action]')) { void refreshModelCatalog({ button: hit('[data-models-action]') }); return; }
        if (hit('[data-fallback-add]')) { ctx.openSettings(`models/role/fallback/${(shown ? shown.split(',').length : 0) + 1}`); return; }
        const head = hit('[data-entry-id]');
        const index = head?.dataset.entryId.startsWith('fallback/') ? Number(head.dataset.entryId.split('/')[1]) - 1 : -1;
        const move = hit('[data-fallback-move]');
        if (move) {
            const to = index + Number(move.dataset.fallbackMove);
            await writeFallbacks(move, (list) => { [list[index], list[to]] = [list[to], list[index]]; return list; }, 'Order saved');
            container.querySelector(`[data-entry-id="fallback/${to + 1}"] [data-fallback-move="${move.dataset.fallbackMove}"]:not([disabled])`)?.focus?.();
        } else if (hit('[data-fallback-remove]')) {
            const name = `fallback ${index + 1}, ${head.querySelector('.ui-row-title')?.textContent || ''}`;
            if (!(await CONFIRMS.removeEntry({ name }, null, null, ctx.ask))) return;
            await writeFallbacks(hit('[data-fallback-remove]'), (list) => list.filter((_, i) => i !== index), 'Removed');
            (container.querySelector(`[data-entry-id="fallback/${index + 1}"] [data-entry-open]`)
                || [...container.querySelectorAll('[data-entry-id^="fallback/"] [data-entry-open]')].at(-1)
                || container.querySelector('[data-fallback-add]'))?.focus?.();
        } else if (head && !hit('[data-setting-door]')) ctx.openSettings(`models/role/${head.dataset.entryId}`);
    };
    container.addEventListener('click', onClick);
    // A descriptor adopted after the rows were drawn (a model sheet's read, Read again) brands the Main and
    // fallback routes it names in place: only those meta slots change, keeping buttons and focus intact, and the
    // routes drawn from the same settings stay the ones compared, so settings changes still arrive through `read`.
    const offCatalog = watchModelCatalog(paintCatalogMeta);
    void read();
    return { unmount() {
        disposeMemoryMeter();
        container.removeEventListener('click', onClick);
        offCatalog();
        bound.dispose(); fold?.dispose();
    } };
}

// Where a settings document has a role bound: each field of the role's form (`entry()`) beside the key that stores
// it, and that key's stored value for the role.
const ROUTE_FIELDS = [['value', (slot) => slot.settingKey], ['local', (slot) => `USE_LOCAL_${slot.slot.toUpperCase()}`], ['account', () => MODEL_ACCOUNTS_KEY]];
const boundRoute = (settings, slot) => ({ value: String(settings[slot.settingKey] ?? ''),
    local: truthy(settings[`USE_LOCAL_${slot.slot.toUpperCase()}`]), account: String(modelRoleMap(settings[MODEL_ACCOUNTS_KEY])[slot.slot] || '') });

export const SAVE_ROW = `<div class="ui-action-row"><button type="button" class="btn btn-save" data-editor-save>Save</button>
    <button type="button" class="btn btn-default" data-editor-discard hidden>Discard changes</button>
    <span class="ui-result" data-editor-result role="status" aria-live="polite"></span></div>`;
let hosts = 0;

/** A role's page: the shared editor drawing that one role, read when the page is shown and whenever it is shown again
 *  without unsaved text; its Save writes the role's keys on a fresh read. */
function mountRole(container, { path, ctx }, slot, index) {
    const hostId = `settings-model-role-${++hosts}`;
    container.innerHTML = `<p class="settings-page-lead">${escapeHtml(wordsOf(`models:${slot === 'fallback' ? 'fallbacks' : slot}`).meta)}</p>
        <section class="ui-card settings-card models-role">${modelRolesHost(hostId)}</section>`;
    let dirty = false;
    let readFallbacks = '';
    const editor = createModelRolesEditor({ hostId, supportsScopes: doc => doc._meta?.setup_contract?.scopedModelCatalogs === true, readApiCatalog: fetchJson, mainNote: true, only: { slot, index, actions: SAVE_ROW },
        // The page's own confirming seam (the shared dialog), as its other questions use.
        askUltrafast: (facts) => confirmMainUltrafast({ ...facts, dialog: ctx.ask ? (question) => ctx.ask(question) : undefined }),
        onChange: () => { dirty = true; container.querySelector('[data-editor-discard]')?.removeAttribute('hidden'); setResult(container.querySelector('[data-editor-result]'), {}); } });
    const say = (words) => setResult(container.querySelector('[data-editor-result]'), words);
    // A typed form keeps its fields while the page around them follows the read (a key added in Accounts, a new Main);
    // the fallback list a Save checks stays the one the typing began from. Nothing is drawn while the owner is in it.
    const typing = () => dirty && container.contains(globalThis.document?.activeElement);
    let asRead = null;  // the role as read when the typing began: a Save writes only what the owner changed from it
    let readRoute = null;  // and where that read had the role bound (`boundRoute`)
    let readTiers = '', readRetained = false;  // freeze the tier inputs with the draft's other read conditions
    let engineReads = 0;  // what the saved remote engines serve, read by this page itself; only the newest answer counts
    const readEngines = (settings) => {
        const mine = ++engineReads;
        void readRemoteEngines({ settings }).then((list) => { if (mine === engineReads) editor.adoptRemoteEngines(list); });
    };
    const read = async () => {
        if (typing()) return;
        let settings;
        try { settings = await ctx.readSettings(); } catch { return; }
        readEngines(settings);
        if (typing()) return;
        if (!dirty) readFallbacks = fallbackEntries(settings).map((entry) => entry.value).join(',');
        editor.load(settings, { ...settings._meta?.setup_contract, modelSlots: slotsOf(settings).map((each) => ({ ...each, inputId: each.settingsInputId })) }, { keep: dirty });
        if (dirty) container.querySelector('[data-editor-discard]')?.removeAttribute('hidden');  // drawn again, still unsaved
        else {
            asRead = editor.entry(); readRoute = asRead && boundRoute(settings, asRead.slot);
            readTiers = settings._meta?.tokens?.[MODEL_PROCESSING_PREFERENCES_KEY] || ''; readRetained = Boolean(editor.retainedTier());
        }
    };
    const save = async (button) => {
        editor.noteSaveAttempt();
        const entry = editor.entry();
        if (!entry || !asRead || entry.errors.length) { say({ text: entry?.errors[0] || 'This role is not shown yet.', tone: 'danger' }); return; }
        // Main's Ultrafast is asked for the route it is saved with: once at its choice, and here only when the model
        // or the account changed since; one stored and left as read never asks.
        setButtonBusy(button, true);
        let outcome = settledAs('changed_elsewhere');
        let moved = '';  // why the save was not sent: Main moved under this page (its words)
        try {
            if (editor.ultrafastUnasked(asRead)) {
                const carry = asRead.processing === 'ultrafast';
                const stop = !carry && !editor.ultrafastOffered()
                    ? { text: `Not saved: Ultrafast is not offered for this model here. ${editor.ultrafastWords()} Choose another tier for Main, or Default.`.replace(/\s+/g, ' '), tone: 'warn' }
                    : !(await editor.confirmUltrafast(carry)) && { text: 'Not saved: Ultrafast was not confirmed.', tone: 'muted' };
                if (stop) { setButtonBusy(button, false); say(stop); return; }
            }
            const fresh = await ctx.readSettings();
            // A key the typing left as it was read keeps what is stored now: a Main chosen in the composer meanwhile stays. The Local box is read as stored: a lone new fallback shows none.
            const mine = roleBody(fresh, entry, index, readFallbacks);
            const before = mine && asRead ? roleBody(fresh, { ...asRead, local: readRoute.local }, index, readFallbacks) : null;
            const body = mine && Object.fromEntries(Object.entries(mine).filter(([key, value]) => !before || canon(key, value) !== canon(key, before[key])));
            // A tier picked here is written even where it equals the read: Default then stops the kept old tier.
            if (body && entry.tierChosen && mine[MODEL_PROCESSING_PREFERENCES_KEY]) body[MODEL_PROCESSING_PREFERENCES_KEY] = mine[MODEL_PROCESSING_PREFERENCES_KEY];
            // Main's model, Local switch, account and tier are one binding: a save that writes any of them stands on all
            // of them as this page showed them (its read), and on their tokens under the lock (fresh read), so a tier
            // or model chosen elsewhere meanwhile is never carried along unasked. Ultrafast binds its connection too.
            const routeKeys = ROUTE_FIELDS.map(([, keyOf]) => keyOf(entry.slot));
            const binds = Boolean(body) && slot === 'main' && [...routeKeys, MODEL_PROCESSING_PREFERENCES_KEY].some((key) => key in body);
            const ultrafast = entry.processing === 'ultrafast';
            // A route change can move the old tier's fill; a tier pick, Default included, can materialize it for other roles.
            const freshTier = fresh._meta?.retained_tier;
            const kept = slot !== 'fallback' && Boolean(body && (readRetained || freshTier))
                && (entry.tierChosen || routeKeys.slice(0, 2).some((key) => key in body));
            if (kept && (fresh._meta?.tokens?.[MODEL_PROCESSING_PREFERENCES_KEY] || '') !== readTiers)
                moved = 'Not saved. Processing tiers changed on another device. Check them, then save again.';
            const chooseTier = slot !== 'fallback' && entry.tierChosen && Boolean(freshTier?.tier);
            const currentTier = modelRoleMap(fresh[MODEL_PROCESSING_PREFERENCES_KEY]).main || '';  // a kept old tier filled in
            // Let the locked writer fill the other roles after their routes are proposed for the new Main.
            const projectRetainedMainTier = chooseTier && slot === 'main' && Boolean(body)
                && routeKeys.slice(0, 2).some((key) => key in body && canon(key, body[key]) !== canon(key, fresh[key]));
            if (projectRetainedMainTier) body[MODEL_PROCESSING_PREFERENCES_KEY] = { main: entry.processing || '' };
            const unless = binds ? [...routeKeys, MODEL_PROCESSING_PREFERENCES_KEY] : kept || chooseTier ? [MODEL_PROCESSING_PREFERENCES_KEY] : [];
            // The key the Ultrafast was shown and confirmed on: its revision as this page showed it, never the fresh
            // read's, so a key, base or surface changed since is refused here or under the lock (CONNECTION_CONDITION).
            const shownSource = binds && ultrafast ? entry.revision : '';
            if (binds && !moved) {
                const now = boundRoute(fresh, entry.slot);
                const draft = editor.entry();
                if (currentTier !== asRead.tier && currentTier !== entry.tier) {
                    moved = `Not saved. Main's processing is ${tierWord(currentTier)} now, set on another device. Check it, then save again.`;
                } else if (!draft || ROUTE_FIELDS.some(([field]) => draft[field] !== entry[field]
                        || (now[field] !== readRoute[field] && now[field] !== entry[field]))) {
                    moved = 'Not saved. Main changed on another device. Check the current model and account, then save again.';
                } else if (ultrafast && (draft.processing !== entry.processing || draft.tierBinding !== entry.tierBinding || editor.ultrafastUnasked(asRead))) {
                    moved = 'Not saved. Main changed after confirmation. Check the current model and account, then choose its tier again.';
                } else if (shownSource === null) {
                    moved = 'Not saved. The key this model goes through could not be verified. Reopen the page, then save again.';
                } else if (shownSource && revisionIn(fresh, { model: entry.value, use_local: false }) !== shownSource) {
                    moved = 'Not saved. The key this model goes through changed on another device. Its tiers are read again: check them, then save again.';
                }
            }
            // A field edited here can already equal the fresh GET. It then drops out of the POST body,
            // but its token must still protect the binding, along with the tokens of the fields we write.
            if (!moved && !unless.every((key) => fresh._meta?.tokens?.[key])) {
                throw new Error(binds ? 'Could not verify Main’s settings. Reopen the page before saving.'
                    : 'Could not verify the processing tiers. Reopen the page before saving.');
            }
            if (body && !moved) {
                const held = { ...(shownSource ? { [CONNECTION_CONDITION]: shownSource } : {}), ...(binds && ultrafast ? { ultrafast: entry.tierBinding } : {}) };
                outcome = await writeModelKeys(`models:${slot}`, body, fresh, { ask: ctx.ask, chooseTier,
                    unless: entry.localLane ? [entry.slot.settingKey] : unless, held, projectRetainedMainTier });
                if (binds && ultrafast && entry.account && outcome.state === 'changed_elsewhere') {
                    editor.invalidateAccountCatalog(entry);
                    await refreshModelCatalog();  // refreshes the general evidence and tells the role to reread its scope
                }
            }
        } catch (error) { outcome = settledAs('refused', error?.message || String(error)); }
        if (landed(outcome) || outcome.state === 'changed_elsewhere' || outcome.state === 'unchanged') { dirty = false; await read(); }
        setButtonBusy(button, false);
        say(moved ? { text: moved, tone: 'warn' } : saveWords(outcome));
    };
    const onClick = (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        if (hit('[data-editor-save]')) void save(hit('[data-editor-save]'));
        else if (hit('[data-editor-discard]')) { dirty = false; void read(); }
    };
    const accountCatalog = watchAccountModelCatalog(({ firstConfirmation }) =>
        editor.refreshCatalogs({ subscriptionsOnly: true, joinPending: firstConfirmation }));
    let reading = null, shownOnce = false;
    // The shell announces the first opening as it mounts. Join that read; on return or reconnect
    // read settings again even if a catalog from the previous showing is still answering.
    const catchUp = (force = false) => (reading ||= read().then(() => {
        accountCatalog.arm();
        void editor.refreshCatalogs({ force });
    }).finally(() => { reading = null; }));
    const onShown = (event) => {
        if (event.detail?.path !== path) return;
        void catchUp(shownOnce);
        shownOnce = true;
    };
    container.addEventListener('click', onClick);
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    editor.mount();
    void catchUp();
    return { unsaved: () => dirty, unmount() {
        container.removeEventListener('click', onClick);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        accountCatalog.dispose();
        editor.destroy();
    } };
}

/** Web search's page: its source and model with their own Save, and the sources a search would try, in order. */
function mountWebSearch(container, { path, ctx }) {
    container.innerHTML = `<p class="settings-page-lead">${escapeHtml(wordsOf('models:websearch').meta)}</p>
        <section class="ui-card settings-card models-role"><div class="models-form">
            <label class="ui-field"><span>Source</span><select id="s-websearch-source" class="ui-control">${SEARCH_SOURCES.map(([value, label]) => `<option value="${value}">${label}</option>`).join('')}</select></label>
            <label class="ui-field"><span>Model</span><input id="s-websearch-model" class="ui-control" type="text" placeholder="Recommended for each source" autocomplete="off" spellcheck="false">
                <span class="ui-field-help">Only the built-in web search uses it. Empty follows the model Ouroboros recommends for each source.</span></label>
            <label class="ui-field" hidden><span>Key</span><select id="s-websearch-key" class="ui-control" hidden></select>
                <span class="ui-field-help">DeepSeek search takes no model: choose the key it uses.</span></label></div>
            <div class="ui-field-help" data-websearch-preview role="status"></div>
            ${SAVE_ROW}</section>`;
    const [source, model, preview, save, discard] = ['#s-websearch-source', '#s-websearch-model', '[data-websearch-preview]', '[data-editor-save]', '[data-editor-discard]'].map((selector) => container.querySelector(selector));
    // DeepSeek takes no model: under it the Key field, with its own help, stands in for Model (owner decision, 11 Nov 2026).
    const key = container.querySelector('#s-websearch-key');
    let searchKeys = {};  // the DeepSeek keys of Accounts the Key select offers
    let dirty = false;
    let previews = 0;
    const formControls = [source, model, key, save, discard];
    const paintReadState = (settings = null) => {
        const unread = settings ? '' : settingsReadMessage();
        formControls.forEach((control) => { control.disabled = Boolean(unread); });
        if (unread && !dirty) preview.textContent = unread;
    };
    // An edited native Anthropic id takes the routed spelling, so dispatch recognizes the new intent.
    const selection = () => {
        const text = model.value.trim();
        return { backend: source.value, model: dirty && source.value === 'anthropic' && text && !text.includes('::') && !text.startsWith('anthropic/') ? `anthropic::${text}` : text };
    };
    const showPreview = async () => {
        const mine = ++previews;
        try {
            const data = await apiClient.webSearchPreview(dirty ? selection() : {});
            if (mine !== previews) return;
            const { main, details } = webSearchPreviewWords(data, (id) => Object.fromEntries(SEARCH_SOURCES)[id] || id);
            preview.innerHTML = `${escapeHtml(main)}${details ? ` <details class="ui-disclosure"><summary>Details</summary>${escapeHtml(details)}</details>` : ''}`;
        } catch { if (mine === previews) preview.textContent = 'Search routes could not be checked. Your choices are kept.'; }
    };
    let asRead = null;  // the choice as read when the typing began (null before a read): a Save writes only what changed
    const adopt = (settings) => {
        if (!settings) { source.value = ''; paintReadState(); return; }
        // A typed choice stays, one begun while this read was pending too; the routes it would take and the keys of
        // Accounts (where the Key select's pointer leads) are read again for it. Only the first read fills the fields
        // under typing, so a Save never writes a Source the owner was not shown.
        if (!dirty || !asRead) {
            source.value = settings.OUROBOROS_WEBSEARCH_BACKEND || 'auto';
            model.value = String(settings.OUROBOROS_WEBSEARCH_MODEL || '');
            asRead = { OUROBOROS_WEBSEARCH_BACKEND: source.value, OUROBOROS_WEBSEARCH_MODEL: model.value };
        }
        const profiles = settings?._meta?.setup_contract?.providerProfiles || {};
        searchKeys = { connections: apiConnections(settings, profiles), providers: configuredApiProviders(settings, profiles),
            providerProfiles: profiles };
        syncSearchKey(source, model, key, searchKeys);
        paintReadState(settings);
        void showPreview();
    };
    const read = async () => {
        await ctx.readSettings().catch(() => null);
        adopt(settingsSnapshot());  // the document the reader accepted, never this read's return that a newer one overtook
    };
    // Until a read has filled the form, it follows every read: one that lands, whoever made it, is adopted.
    const follow = () => { if (!asRead) adopt(settingsSnapshot()); };
    const say = (words) => setResult(container.querySelector('[data-editor-result]'), words);
    const edited = () => { dirty = true; syncSearchKey(source, model, key, searchKeys);
        discard.hidden = false; say({}); void showPreview(); };
    const onClick = async (event) => {
        const button = event.target.closest?.('[data-editor-save]');
        if (event.target.closest?.('[data-editor-discard]')) { dirty = false; discard.hidden = true; void read(); return; }
        if (!button) return;
        setButtonBusy(button, true);
        let outcome;
        try {
            const fresh = await ctx.readSettings();
            const wanted = { OUROBOROS_WEBSEARCH_BACKEND: selection().backend, OUROBOROS_WEBSEARCH_MODEL: selection().model };
            const body = Object.fromEntries(Object.entries(wanted).filter(([key, value]) => value !== asRead?.[key]));
            outcome = await writeModelKeys('models:websearch', body, fresh, { ask: ctx.ask });
            if (landed(outcome)) asRead = wanted;  // the new baseline before the reread, for typing that reread keeps
        } catch (error) { outcome = settledAs('refused', error?.message || String(error)); }
        setButtonBusy(button, false);
        if (landed(outcome) || outcome.state === 'unchanged') { dirty = false; discard.hidden = true; await read(); }
        say(saveWords(outcome));
    };
    const onShown = (event) => { if (event.detail?.path === path) void read(); };
    // Leaving DeepSeek drops only the key spelling written for it; the Key select spells the chosen one.
    source.addEventListener('change', () => { model.value = searchModelAfterSourceSwitch(source.value, model.value); edited(); });
    key?.addEventListener('change', () => { model.value = searchModelForKey(key.value, model.value); edited(); });
    model.addEventListener('input', edited);
    container.addEventListener('click', onClick);
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    follow();  // the last read at once, else it says it is reading; this page's own read follows
    const offRead = paintWithRow('models:websearch', follow);
    void read();
    return { unsaved: () => dirty, unmount() { offRead(); container.removeEventListener('click', onClick); globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown); } };
}

registerSettingsPage('models', {
    title: (path) => {
        const [, , slot, n] = path.split('/');
        return !slot ? 'Models' : slot === 'fallback' ? `Fallback model ${n || ''}`.trim() : `${wordsOf(`models:${slot}`).name.replace(/ model$/, '')} model`;
    },
    mount: (container, page) => {
        const [, , slot, n] = page.path.split('/');
        return !slot ? mountModels(container, page) : slot === 'websearch' ? mountWebSearch(container, page)
            : mountRole(container, page, slot, slot === 'fallback' ? Math.max(0, Number(n || 1) - 1) : 0);
    },
});
