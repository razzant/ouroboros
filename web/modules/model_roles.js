// The Models editor for Settings and model waits. Model strings remain
// the routing authority; account and context choices belong to the exact role.
// Catalog arrival only enriches choices. It never authors an assignment.
import { apiClient, fetchJson } from './api_client.js';
import { bindSourcePickers } from './source_picker.js';
import { accountCatalogRefreshKey, catalogAwaitsEngine, createScopedModelCatalog, modelSlotCatalogQuery, catalogReadNote, catalogReadState, catalogReadRetryable, invalidateModelCatalogReads, mergeModelCatalog, refreshModelCatalog, summarizeReadErrors, withConnectionCatalogs } from './settings_catalog.js';
import { setButtonBusy } from './settings_controls.js';
import { accountRows, bindStatusSurface, claudexorStatus, enginePhase } from './claudexor_status_store.js';
import { ENGINE_AWAITED, parseModelSource, composeModelSource, catalogEntryIdentity, apiConnections, configuredApiProviders, indexProfilesByHarness,
    profileOptionsFor, routeChoiceGroups, selectHtml, optionsOf, mintStableId, unavailableConnectionState, sourceChoice,
    sourceFromChoice, MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ACCOUNTS_KEY, PROCESSING_CHOICES,
    processingSelectHtml, processingIntentLabel, catalogModelOptions, catalogRouteModelOption, routeCatalogPick, moveDraftFast, FAST_RESET_NOTE,
    modelPriceWords, withoutPrice, tierPriced, KEY_PROBLEM_WORDS, PRICE_UNKNOWN,
    isSubscriptionSource, subscriptionDraftBinding, refusedModelPin, engineModelSources, remoteCatalogItems, remoteProfileOptions, remoteProfiles } from './route_editor_primitives.js';
import { buildModelIndex, describeRoute, modelContextNote, routeNoteInto, routeWords, shortSourceLabel, smallMainWindow, windowWords } from './chat_model_routes.js';
import { sourcePresentation } from './harness_presentation.js';
import { CLAUDE_SOURCE_ID, CLAUDE_SOURCE_KEY, claudeMainStep } from './claude_model_source.js';
import { rowById } from './settings_rows.js';
import { dropTransport, modelCatalog, revisionIn } from './model_catalog_store.js';
import { canChooseTier, confirmMainUltrafast, redundantStandard, routeTiers, tierBinding, tierChoices, tierNamed, tierWord } from './processing_choice.js';
import { fmt, translateString, tx } from './i18n.js';
import { revealNewRow } from './ui_helpers.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { catalogPrograms } from './model_program.js';
import { MAC_NAME, mainFallbackWords } from './computers.js';
import { modelChooserHtml, bindModelChoosers, updateModelChooser } from './model_chooser.js';
import { SHELL_ICONS } from './page_icons.js';
import { MODEL_CONTEXT_KEY, bindWindowField, fallbackBody, fallbackEntries, followerOptions, inheritTargetOf, modelRoleLocal,
    localFallbackValue, markChosenTiers, modelRoleMap, modelRoleOption, modelRoleRow, modelRoleRows, modelRoleTarget, modelRoleValue, modelRolesDraft, modelWindowDraft, moveRoleOptions,
    retainedTierOf, roleBody, roleBreaksFollow, tickLocal, roleFormRoute, roleOptionSource, writeModelKeys } from './model_role_values.js';
import { writeHtml, writeText } from './kept_rows.js';

export { MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, fallbackBody, fallbackEntries, inheritTargetOf, modelContextNote, modelRoleMap, roleBody, routeWords, writeModelKeys };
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
    remoteEngines = [], sourcesComplete } = {}) {
    return [
        ...(current === 'inherit' || offerInherit ? [{ options: [{ value: 'inherit', label: inheritLabel }] }] : []),
        ...routeChoiceGroups({ modelSources: sources, sourceDescriptors, providers, connections, providerProfiles,
            currentChoice: current === 'inherit' ? '' : sourceChoice(current),
            catalogKnown, accountsKnown, hasConfiguredAccounts, retryHere, sourcesState, sourcesComplete, includeSessions: false, remoteEngines }),
    ];
}

export function modelRolesHost(id) {
    return `<div id="${escapeHtml(id)}" class="model-role-editor"></div>`;
}

/** Settings shows this under Main, before Save: what a new Main does to work already running (owner, 2026-11-03),
 *  in one sentence (owner 04.11, 1A: work with its own model is the work's own fact). */
export const MAIN_FOLLOW_NOTE = 'Running work that follows Main switches at its next call.';

/** Settings also says this under Main, before Save, while Main's source is Claude Code on this computer (not a key,
 *  another source, another computer's engine or the local runtime): what its requests go through and whose limits they
 *  spend. It claims nothing about the engine now, so it stands while the catalogue is unread or the source refused. */
export const CLAUDE_MAIN_NOTE = 'This source uses Claude Code. Main, agents and reviews share your plan limits. '
    + 'With Usage credits on, going over those limits can cost extra. Check Settings › Usage on claude.ai.';
// Its conditions are Claude Code's own row (settings_rows.js, Accounts and keys › Claude Code), quoted in a fold in
// place, so reading them leaves the draft where it is.
function claudeMainNoteHtml() {
    const { meta, more } = rowById(CLAUDE_SOURCE_KEY);
    const said = ['From Settings › Accounts and keys › Claude Code:', meta, ...more.split('\n\n')];
    return `<span>${escapeHtml(CLAUDE_MAIN_NOTE)}</span><details class="ui-disclosure"><summary>Conditions and limitations</summary>${
        said.map((part) => `<p class="model-role-copy">${escapeHtml(part)}</p>`).join('')}</details>`;
}

/** In-memory form controller; refreshes have no settings or login side effects. `mainNote`: Settings' Main note.
 *  `only` (`{ slot, index, actions }`) draws one role alone, as a form of labelled fields (a role's page in Settings)
 *  with the page's `actions` among them, drawn anew with the form, after which `onDrawn()` lets the page paint them: its
 *  source may always return to the role it follows, and a fallback past the saved ones is a new, unsaved one.
 *  A row's Processing offers what its own route says where it is bound (its source, model and account; DESIGN
 *  "Composer owner controls"); `tierStore` holds a key model's own endpoints, asked for a role's page alone, and
 *  `askUltrafast` is the question before Main's draft takes Ultrafast, which only Main's page offers. */
export function createModelRolesEditor({ hostId, store = claudexorStatus,
    doc = () => document, onChange = () => {}, catalogFetch = fetchJson, supportsScopes, legacyCatalog = () => modelCatalog.catalog(), readApiCatalog = null, apiCatalogAllowed = () => true, showContext = true, mainNote = false, only = null,
    tierStore = modelCatalog, askUltrafast = confirmMainUltrafast, localSlot = () => false, onDrawn = () => {} } = {}) {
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
    const routeOf = (row, binding = responseBinding(row)) => JSON.stringify([binding, sourceRevision(row, binding)]);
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
        if (row.tierPickedHere && row.processing_preference && row.processing_preference !== 'standard' && rowTiers(row)?.standardOnly) {
            errors.push({ field: '[data-model-role-processing]', message: `${row.slot.label}: choose Standard or inherited processing for this source.` });
        }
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
        const facts = [heldLocal(row) ? tx('local') : '', account && fmt('account {name}', { name: account }),
            tierNamed(tier) ? tierWord(tier) : ''].filter(Boolean);
        const head = inheritTargetOf(row.slot) === 'main' ? 'Empty uses Main' : `Empty uses the ${inheritName(row)} model`;
        return name ? fmt('{head}: {model}', { head: { own: head }, model: [name, ...facts].join(' · ') }) : head;
    };
    const modelPlaceholder = (row) => ['main', 'fallback'].includes(row.slot.slot) ? 'Choose a model' : emptyUsesText(row);
    function effectiveSource(row) { return row.source === 'inherit' ? inheritedRow(row)?.source || 'openrouter' : row.source; }
    // In Settings a refresh may change the route described around a draft, never the source its options were chosen on.
    const currentOptionSource = (row) => roleOptionSource(row, rows, localSlot);
    const draftOptionSource = (row) => row.optionSource ?? currentOptionSource(row);
    // Fast follows the paying connection, including Local. A dormant account still belongs to its network source.
    function followingFast(skip) {
        const before = rows.filter(row => row !== skip && (row.processing_preference === 'fast' || row._uiFastSource))
            .map(row => [row, draftOptionSource(row)]);
        return () => { for (const [row, from] of before) moveDraftFast(row, from, currentOptionSource(row)); };
    }
    function following(edited) {
        const options = followerOptions(rows, effectiveSource, edited, (entry) => host()?.querySelector(`[data-model-role="${entry.id}"] [data-model-role-context]`), () => getDoc()?.activeElement);
        const fast = followingFast();
        return () => { fast(); return options(); };
    }
    const heldOption = (row, field) => modelRoleOption(row, rows, field, localSlot, retained, inactive);
    const tierOf = (row) => row.processing_preference || retainedTierOf(row, rows, retained, localSlot);  // as a Save keeps it
    const heldLocal = (row) => modelRoleLocal(row, rows, localSlot, inheritedRow(row));
    const hasAccount = row => !heldLocal(row) && isSubscriptionSource(effectiveSource(row));
    // The local lane keeps a dormant pin. A saved form judges its pin against the source it was drafted on.
    const savedAccount = (row) => draftOptionSource(row) === 'local' || isSubscriptionSource(row.accountSource ?? effectiveSource(row)) ? row.account : '';
    // The revision of the API connection the row's route sends to, as this page read it ('' none, null not named).
    const sourceRevision = (row, { model, local } = responseBinding(row)) => revisionIn(settings, { model, use_local: local });
    function responseModel(row) {
        const selected = row.source === 'inherit' ? inheritedRow(row) : row;
        return selected ? modelRoleValue(selected) : '';
    }
    function sourceId(row) { const source = effectiveSource(row); return source.startsWith('subscription:') ? source.slice(13) : ''; }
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
        const remote = remoteOf(row);
        if (!remote) return '';
        const entry = remoteEngines.find((item) => item?.name === remote.engine);
        const where = entry?.label || remote.engine;
        const state = !remoteEnginesKnown ? '' : !entry ? tx('It is not among the connected computers, so nothing is sent.')
            : entry.state === 'connected' ? '' : tx('Check it in Settings › Claudexor engines to list its models.');
        if (row.slot.slot !== 'main') return fmt('Only Main may answer on another computer: choose another source for {role}.', { role: { own: row.slot.label } });
        const fallbacks = rows.filter((entry) => entry.slot.slot === 'fallback').map(modelRoleValue);
        return fmt('Answers on {computer}: its requests go to that computer under its accounts while the tools it calls '
            + 'run on {here}. It is never moved to another computer, {here} included; an Emergency Stop here may '
            + `leave a request running there until it ends. {fallback}${state && ' {state}'}`, { computer: where, here: MAC_NAME, fallback: mainFallbackWords(where, fallbacks), state });
    }
    // A saved source whose key is gone stays selectable and labelled; discovery
    // only widens the list, it never rewrites the owner's assignment. A computer's engine is offered to Main alone (the
    // server refuses it for any other role, `remote_route_role_invalid`); another role's saved one stays, said.
    function sourceGroupsFor(row, facts = {}) {
        return modelSourceGroups({ sources: descriptors(), sourceDescriptors: sources?.sourceDescriptors,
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
        return keys.length > 1 ? fmt('Main is not set yet. Choose the key it uses: {keys} or {last}.', { keys: keys.slice(0, -1).join(', '), last: keys.at(-1) }) : '';
    }
    // Why a saved subscription choice cannot answer: this engine lists no such source, or its pinned account (another
    // computer's for its engine) cannot serve a model. Said under the row, since a narrow screen cuts the select's own words.
    // `stepped`: Main's own line already says the next step for Claude Code (claudeMainStep).
    function blockedNote(row, read, profiles, stepped = false) {
        const source = sourceId(row);
        if (heldLocal(row) || !(source || remoteOf(row))) return '';
        if (source && read?.errors?.some((error) => error?.code === 'model_source_unavailable' && error.source_id === source)) {
            const name = sourcePresentation(source, descriptors()).label;
            return source === CLAUDE_SOURCE_ID && !stepped
                ? fmt('This engine does not offer {name}. See Settings › Accounts and keys › {name}. Your selection is kept.', { name })
                : fmt('This engine does not offer {name}. Your selection is kept.', { name });
        }
        const pin = refusedModelPin(profiles, row.account);
        return pin ? fmt('{name} is not signed in through Claudexor, so a model cannot use it. Choose another account.',
            { name: pin.name }) : '';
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
    // Main's Fast follows the payer. Ultrafast also requires the confirmed model and subscription pin.
    function mainTierOn(row) {
        const main = mainRow() || modelRoleRow(settings, { slot: 'main' }, settings.OUROBOROS_MODEL);
        const tier = inactive(main) ? '' : tierOf(main);
        if (tier === 'ultrafast' && (modelRoleValue(main) !== modelRoleValue(row) || (hasAccount(row) && main.account !== row.account))) return '';
        return ['fast', 'ultrafast'].includes(tier) && (!main.model || !row.model || currentOptionSource(main) !== currentOptionSource(row)) ? '' : tier;
    }
    const inactive = row => tierOf(row) === 'ultrafast' ? row.ultrafastWithheld
        : tierOf(row) === 'fast' && (row.fastWithheld || (Boolean(row.fastPick) && row.fastPick !== currentOptionSource(row)));
    const tierSummary = (row, effective) => inactive(row) ? (row.ultrafastWithheld ? 'Ultrafast · inactive' : 'Fast · inactive')
        : processingIntentLabel(row.processing_preference, effective);
    const roleTier = (row, held = heldOption(row, 'processing_preference')) => inactive(row) ? '' : held || (row.slot.slot === 'fallback' ? mainTierOn(row) : '');
    // What a row's route says of each tier (processing_choice.js `routeTiers`); a subscription draft without a model
    // reads only its transport. A key's row is told by the general catalog. A subscription row's accounts are told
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
    const sourceTransport = () => transportsOf(sources?.current ? sources : catalog);
    const prints = (index, route) => new Map((index.tiers(route)?.accounts || []).filter((entry) => entry.fingerprint).map((entry) => [entry.id, entry.fingerprint]));
    function acceptsAccountCatalog(model, own) {
        if (!own?.current) return false;
        const scoped = indexOf(own), general = indexOf(catalog);
        const storeId = sourceTransport().storeId || general.storeId;
        if (scoped.storeId && storeId && scoped.storeId !== storeId) return false;
        if (!model) return true;
        const route = { model, use_local: false }, known = prints(general, route);
        return [...prints(scoped, route)].every(([id, print]) => (known.get(id) || print) === print);
    }
    function rowTiers(row) {
        if (heldLocal(row)) {  // the local model: its adapter says what it can send, whatever model it loads
            const route = { model: responseModel(row) || 'local', use_local: true };
            const index = indexOf(catalog);
            const said = describeRoute(index, route);
            return { index, route, account: '', said, ...routeTiers({ index, route, account: '', sourceLabel: said.sourceLabel }) };
        }
        const model = responseModel(row);
        if (!model) {
            const selected = effectiveSource(row), route = subscriptionDraftBinding(selected);
            if (!route) return null;
            const index = remoteOf(row, selected) ? remoteTierIndex ||= buildModelIndex({ remoteEngines })
                : sourceTransport();
            if (!index.tiers(route)?.ceiling) return null;
            const said = describeRoute(index, route);
            return { index, route, account: null, said, ...routeTiers({ index, route, account: null, sourceLabel: said.sourceLabel }) };
        }
        if (model.endsWith('::')) return null;
        const [route, account, general] = [{ model, use_local: false }, hasAccount(row) ? heldOption(row, 'account') : '', indexOf(catalog)];
        let index = general;
        if (remoteOf(row, effectiveSource(row))) index = remoteTierIndex ||= buildModelIndex({ remoteEngines });
        else if (sourceId(row)) {
            const own = catalogs.get(catalogKey(row)), transport = sourceTransport();
            index = transport.tiers(route)?.ceiling?.length !== 0 && acceptsAccountCatalog(model, own) ? indexOf(own) : transport;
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
        return tiers && responseModel(row) ? tierBinding(tiers.index, tiers.route, tiers.account, indexOf(catalog)) : '';
    };
    const tierIdentity = (row) => JSON.stringify([rowBinding(row), sourceRevision(row),
        remoteOf(row) && settings._meta?.tokens?.[MODEL_PROCESSING_PREFERENCES_KEY]]);
    // Main's page alone offers Ultrafast, beyond one already stored; any other row keeps what it holds.
    const tierOptions = (row, said = rowTiers(row)) => tierChoices(only && row.slot.slot === 'main' ? tierBase(row) : PROCESSING_CHOICES,
        only || said?.standardOnly ? said : null, tierOf(row));
    function processingSelect(row, attrs = '', tiers = rowTiers(row)) {
        const choices = tierOptions(row, tiers);
        const held = inactive(row) && row.ultrafastWithheld;
        if (held) {
            choices.unshift({ value: 'withheld', label: tierSummary(row), disabled: true });
            if (!rowBinding(row)) choices.find(option => option.value === 'ultrafast').disabled = true;
        }
        return processingSelectHtml(attrs, held ? 'withheld' : tierOf(row), {
            withheld: !held && inactive(row), inheritedLabel: inheritedProcessingLabel(row), choices });
    }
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
        const source = tiers.said.lane === 'remote' ? shortSourceLabel(tiers.said) : tiers.said.sourceLabel;
        const yes = await askUltrafast({ model: tiers.said.short, source: [source, tiers.accountLabel].filter(Boolean).join(' · '),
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
        return `<details class="model-role-details ui-disclosure"><summary><span>${only ? 'More: processing, context window, max output' : 'Context &amp; processing'} · <span data-processing-summary>${escapeHtml(tierSummary(row, effectiveTier))}</span></span></summary>
            <label class="ui-field" data-processing-field>Processing ${processingSelect(row, `data-model-role-processing aria-label="${escapeHtml(row.slot.label)} processing" aria-describedby="${escapeHtml(inputIdFor(row))}-processing-note"`)}</label>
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
        <p class="model-role-copy">${escapeHtml(fmt('{model}. Its administrator changes it.', { model: parseModelSource(settings[slot.settingKey]).model || String(settings[slot.settingKey] || '') }))}</p>
    </section>`;

    function rowHtml(row, index, total) {
        const isFallback = row.slot.slot === 'fallback';
        const inputId = inputIdFor(row);
        const described = mainNote && row.slot.slot === 'main' ? ` aria-describedby="${escapeHtml(hostId)}-main-note"` : '';
        // Filled by updateCatalogViews: what a Claude Code turned on still waits for, and, while Main's source is this
        // computer's Claude Code, its note.
        const claude = mainNote && row.slot.slot === 'main' ? '<div class="ui-status ui-field-help" data-model-claude-step hidden></div><div class="ui-field-help" data-model-claude-note hidden></div>' : '';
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
            <div class="model-role-notes">
                ${only && showContext ? '<span class="model-role-meta ui-field-help" role="status" data-fast-reset hidden></span>' : ''}
                <span id="${statusId}" class="model-role-meta ui-field-help" data-model-role-status></span><button type="button" class="btn btn-default btn-sm" data-model-role-retry aria-describedby="${statusId}" hidden>Read again</button><span class="model-role-meta ui-field-help" data-model-route-note></span>${only ? '' : detailsHtml(row)}</div>
            <div class="ui-status ui-field-help" id="${escapeHtml(hostId)}-${escapeHtml(row.id)}-error" data-model-role-error data-tone="error" hidden></div>${claude}
            ${only ? `${mainNote && row.slot.slot === 'main' ? `<p class="model-role-copy" id="${escapeHtml(hostId)}-main-note" data-main-follow-note>${escapeHtml(MAIN_FOLLOW_NOTE)}</p>` : ''}${only.actions || ''}${detailsHtml(row)}` : ''}
        </div>`;
    }

    // A draft whose position went away still owns its node and actions, but never becomes a gap in the saved list.
    let detachedFallback = null;
    const soleRow = () => rows.filter(row => row.slot.slot === only.slot)[only.index || 0] || detachedFallback;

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
            element.innerHTML = slot?.managed ? fixedGroupHtml(slot) : row ? rowHtml(row, only.index || 0, 1)
                : slot && only.slot === 'fallback' ? '<p class="ui-field-help">This fallback is no longer in the list. Go back to Models to add one.</p>' : '';
        } else element.innerHTML = offeredSlots.map(slot => slot.managed ? fixedGroupHtml(slot)
            : `<section class="model-role-group" data-model-role-group="${escapeHtml(slot.slot)}">${groupBodyHtml(slot)}</section>`).join('');
        if (only) { bindRoleControls(element); onDrawn(); }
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
        // What the recovering engine refused is read again when it serves (settings_models.js): no press is offered for it.
        const recovers = !store.error && enginePhase(store.snapshot) === 'recovers';
        const held = (read) => recovers && catalogAwaitsEngine(read);
        const sourcesFailed = !whole && !held(sources) && ['failed', 'transport'].includes(sources?.read_state);
        for (const row of rows) {
            const node = element.querySelector(`[data-model-role="${row.id}"]`);
            if (!node) continue;
            const binding = responseBinding(row);
            const responseIdentity = routeOf(row, binding);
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
            const latest = rowCatalog || catalog;  // the read the line speaks of: the row's own, else the general one
            // Only a recovery this client still sees is waited for: past it a read it refused is one that came short.
            const read = catalogAwaitsEngine(latest) && !recovers ? { ...latest, errors: [] } : latest;
            const local = heldLocal(row);
            // Read again reads again what the line says failed, by the reader it came from (and the source list points to it when
            // it reads the sources): on a core that lists all models together the sources and a key's list are views of its one
            // general read (settings_catalog.js fetchScope), read again with the views it backs; a subscription's list is its own.
            const failed = !local && !keyNote(row) && !remoteOf(row) && !held(read) && catalogReadRetryable(read), legacy = whole || !(supportsScopes?.(settings) ?? true);
            const general = whole || (legacy && sourcesFailed) || (failed && (!rowCatalog || (legacy && !sourceId(row))));
            const ownSources = sourcesFailed && !legacy;
            row.reads = [failed && rowCatalog && !(legacy && general) && (() => refreshRow(row, { force: true })),
                ownSources ? () => catalogs.read('view=sources', { force: true }) : legacy && general && (() => refreshModelCatalog().then(() => refreshCatalogs({ force: 'unanswered' })))].filter(Boolean);
            node.querySelector('[data-model-role-retry]').hidden = local || !row.reads.length;
            const stepNode = node.querySelector('[data-model-claude-step]');
            // `catalogs.get` first drops a former engine's list, so the step never speaks from it.
            const said = stepNode && !local ? claudeMainStep({ settings, daemon: store.snapshot?.daemon, statusError: store.error,
                sources: catalogs.get('view=sources')?.current }) : null;
            const step = said?.tone === 'muted' && (held(sources) || held(read)) ? null : said;  // the row's own line says that wait
            if (stepNode) {
                stepNode.hidden = !step;
                writeText(stepNode, step?.text || '');
                if (step) stepNode.dataset.tone = step.tone;
            }
            const claudeNote = node.querySelector('[data-model-claude-note]');
            if (claudeNote) {
                claudeNote.hidden = local || sourceId(row) !== CLAUDE_SOURCE_ID;
                writeHtml(claudeNote, claudeNote.hidden ? '' : claudeMainNoteHtml());  // a repaint keeps its open fold
            }
            const source = node.querySelector('[data-model-role-source]');
            const options = optionsOf(selectHtml('', sourceGroupsFor(row, {
                sourcesState: held(sources ?? catalog) ? 'awaited' : (sources ?? catalog).sources_read_state, sourcesComplete: (sources ?? catalog).current?.model_sources_complete,
                accountsKnown: store.accountsKnown,
                hasConfiguredAccounts: accountRows(store.snapshot || {}).length > 0, retryHere: ownSources || (legacy && general),
            }), sourceChoice(row.source)));
            // Written only when they say something new, never compared with the engine's serialization: a list stays open (#3345).
            writeHtml(source, options);
            const account = node.querySelector('[data-model-role-account]');
            const remote = remoteOf(row, effectiveSource(row));
            account.hidden = !hasAccount(row);
            const accountField = node.querySelector('[data-model-role-account-field]');
            if (accountField) accountField.hidden = account.hidden;
            // A remote engine's row pins one of that engine's own accounts, never this computer's.
            const remoteHarness = remote && engineModelSources(remoteEngines.find((entry) => entry?.name === remote.engine))
                ?.find((entry) => entry?.id === remote.source)?.credentialHarness || '';
            const accountOptions = account.hidden ? '' : optionsOf(selectHtml('', [{ options: remote ? remoteProfileOptions(remoteEngines, remote.engine, remoteHarness, row.account, { labelled: Boolean(only), modelSource: true })
                : profileOptionsFor(profiles[credentialHarness], row.account, { accountsKnown: store.accountsKnown && Boolean(credentialHarness), labelled: Boolean(only), modelSource: true }) }], row.account));
            writeHtml(account, accountOptions);
            const modelInput = node.querySelector('[data-model-role-model]');
            modelInput?.setAttribute('placeholder', modelPlaceholder(row));
            const heldTier = heldOption(row, 'processing_preference');  // its own or kept old tier, else along ROLE_FOLLOWS
            const effectiveTier = roleTier(row, heldTier);
            updateModelChooser(modelInput, catalogModelOptions(itemsFor(row).map(item =>
                catalogRouteModelOption(withoutPrice(item, { tiered: tierPriced(effectiveTier), media: row.slot.slot === 'vision' })))),
            local ? [] : catalogPrograms(rowCatalog, {source: sourceId(row), profile: row.account, sources: descriptors()}));
            if (showContext) Object.assign(node.querySelector('[data-model-context-note]'), { textContent: modelContextNote(row.windowPreview) }).removeAttribute('data-i18n-authored');
            routeNoteInto(node.querySelector('[data-model-route-note]'), row.windowPreview);  // what its server showed of its template
            const tiers = showContext ? rowTiers(row) : null;
            if (showContext) {
                const select = node.querySelector('[data-model-role-processing]');
                const field = node.querySelector('[data-processing-field]');
                const focused = select === getDoc()?.activeElement;
                const hidden = Boolean(only && redundantStandard(tierOf(row), [effectiveTier], tiers || undefined));
                if (only) {
                    const reset = node.querySelector('[data-fast-reset]');
                    const cleared = entry => entry._uiFastSource && !entry.processing_preference;
                    let message = '';
                    if (inactive(row) && row.ultrafastWithheld) {
                        const check = local ? 'Choose a source that offers Ultrafast.'
                            : remote ? 'Check the server and account in Claudexor engines.'
                                : sourceId(row) ? 'Check the selected subscription account.' : 'Check the API connection in Accounts and keys.';
                        message = 'Main uses the route default. Ultrafast needs confirmation for this exact destination. '
                            + (canChooseTier('ultrafast', tiers || {}) && rowBinding(row)
                                ? 'Under More › Processing, choose Ultrafast again or clear it with Route default, then save.'
                                : `${check} Under More › Processing, choose Route default to clear Ultrafast, then save.`);
                    }
                    else if (inactive(row)) message = 'Fast is inactive. Choose Fast again under More › Processing to use it on this connection.';
                    else if (cleared(row)) {
                        message = FAST_RESET_NOTE;
                        if (!hidden && canChooseTier('fast', tiers || {})) message += ' You can choose Fast again under More › Processing.';
                    } else if (rows.some(cleared)) message = 'Fast was reset for other models that changed connections.';
                    reset.hidden = !message;
                    writeText(reset, message);
                }
                if (hidden && focused) field.closest('details')?.querySelector('summary')?.focus();
                field.hidden = hidden;
                // a kept old tier reads as the Models-wide tier it was; the select shows it as the tier a Save keeps
                node.querySelector('[data-processing-summary]').textContent = tierSummary(row, effectiveTier);
                // A role's page offers what its route says; the whole list of roles keeps each role's tiers as they are,
                // but on a source that says it sends none.
                const options = optionsOf(processingSelect(row, '', tiers));
                writeHtml(select, options);
                if (!focused || inactive(row) || select.value === 'withheld') select.value = inactive(row) ? 'withheld' : tierOf(row);  // a kept old tier moves with the route that takes it
                // The tier the role runs on, its own or the one it inherits, as its route says it (and its price by key).
                const note = node.querySelector('[data-processing-capability]');
                note.textContent = field.hidden ? translateString('Standard is the only listed tier for this route.')
                    : tiers && (effectiveTier || tiers.said.lane === 'api') ? tiers.explain(effectiveTier) : '';
                if (!field.hidden && tiers && row.source === 'inherit' && settings._meta?.role_fast_withheld && inheritedRow(row)?.model) {
                    note.textContent = [fmt('Applies to {connection}.', { connection: { own: shortSourceLabel(tiers.said, { connections }) } }), note.textContent].filter(Boolean).join(' ');
                }
                note.dataset.i18nSkip = '';  // composed through tr()/fmt(): it names a model and its source
                // Asked again when the held answers were dropped for another connection under the same value.
                const asking = `${tiers?.route.model}|${tierStore.detailEpoch?.() ?? ''}`;
                if (only && tiers && currentItem(row) && row.tierAsked !== asking) asked = [row, tiers.route, asking];
            }
            const status = node.querySelector('[data-model-role-status]');
            // A source's own read is detailed on its page. Beside the other roles an API row keeps its price.
            const awaited = held(sources);
            // A subscription's list not asked for yet waits with its source list: one sentence says both.
            const note = awaited && sourceId(row) && catalogReadState(read) === 'not_read' ? ENGINE_AWAITED
                : catalogReadNote(read, { compact: !sourceId(row) && (!only || whole), retryHere: true });
            const cause = only && !note && !catalogAwaitsEngine(sources) && summarizeReadErrors(sources?.errors);
            const sourceIssue = local ? '' : whole ? 'This core lists all models together.' : awaited ? (note === ENGINE_AWAITED ? '' : ENGINE_AWAITED) : !sourcesFailed ? ''
                : cause ? fmt('Subscription sources could not be read: {cause}.', { cause }) : 'Subscription sources could not be read.';
            const choosing = !local && Boolean(choiceNote(row)) && keyNote(row) === choiceNote(row);
            const blocked = blockedNote(row, read, remote ? remoteProfiles(remoteEngines, remote.engine, remoteHarness) : profiles[credentialHarness], Boolean(step));
            status.classList.toggle('ui-status', choosing || Boolean(blocked));
            if (choosing || blocked) status.dataset.tone = 'warn'; else delete status.dataset.tone;
            const away = remoteNote(row);
            const accessNote = away && blocked ? `${blocked} ${translateString(away)}` : away || keyNote(row);
            const ownRoute = !local && !accessNote && Boolean(row.model);  // the line is about the model's own route
            const routed = ownRoute && !note && !blocked;
            const subscription = sourceId(row), provider = effectiveSource(row), kind = provider.split('@')[0];
            const listedPrice = routed && !subscription && !tierPriced(effectiveTier);
            // Without a listed rate, a ready key's replies can still state a price (`pricing.price_source`: `reported`).
            let price = ownRoute && !subscription && (listedPrice || apiProviders.some(({ id }) => id === provider))
                ? modelPriceWords(listedPrice ? withoutPrice(currentItem(row), { media: row.slot.slot === 'vision' }) : null,
                    { unit: true, kind }) : '';
            // The same endpoint quote as More › Processing, never the ordinary model rate for a special tier.
            if (only && routed && kind === 'openrouter' && tierPriced(effectiveTier) && tiers && !tiers.unsent(effectiveTier)) {
                price = tiers.priceOf(effectiveTier).replace(/\.$/, '');
            }
            if (showContext && listedPrice && price && !effectiveTier && kind === 'openrouter') price = fmt('Catalog rate · {price}', { price });
            const unlisted = rowCatalog?.read_state === 'ok' && !rowCatalog.items.length;
            // A local role may keep a cloud id in its slot: its window is the local model's own row, never that id's.
            const listed = local ? (catalogs.get('provider_id=local')?.items ?? catalog.items).find(item => item.use_local) : currentItem(row);
            // A retained suggestion cannot stand in for a subscription preview whose account moved.
            const previewAccount = row.windowPreview?.window_route?.options?.account_fingerprint;
            const catalogWindow = accountRead === undefined || (previewAccount && previewAccount === listed?.account_fingerprint)
                ? listed?.max_context_window || listed?.context_window : 0;
            const sizable = local || (routed && !(subscription && unlisted));
            const size = sizable ? windowWords(row.windowPreview?.window?.tokens
                || catalogWindow) : '';
            // Before Start, not after: a window stated for Main under what it needs. An unsaved server or file holds the
            // host's own reading; what its list or its Context Length says of this very model still stands.
            // An accepted size (`accepted`) proves the listing too low and names no limit: nothing to warn of.
            const measured = row.windowPreview?.window, known = Number(measured?.tokens || catalogWindow) || 0;
            const short = (row.slot.role || row.slot.slot) === 'main' && sizable && measured?.source !== 'accepted';
            const small = short ? smallMainWindow(known) : '';
            const sized = size && !small && fmt('{window} window', { window: size });
            const sameLaneInherit = !row.model && row.source === 'inherit' && !roleBreaksFollow(row, mainRow(), localSlot);
            const inheritedSize = windowWords(row.windowPreview?.window?.tokens ?? (!hasAccount(row) && context.window));
            const inheritFacts = sameLaneInherit && (local || (!accessNote && !note))
                ? [tierNamed(heldTier) ? tierWord(heldTier) : '',
                   inheritedSize && inheritedSize !== size ? fmt('{window} window', { window: inheritedSize }) : ''].filter(Boolean) : [];
            const inheritLine = inheritFacts.length ? `${fmt('Uses {name}', { name: inheritName(row) })} · ${inheritFacts.join(' · ')}` : `Uses ${inheritName(row)}.`;
            const localLine = local && inheritFacts.length ? `Uses the local runtime · ${inheritFacts.join(' · ')}` : 'Uses the local runtime.';
            const plain = !row.model && row.slot.slot === 'fallback' && !localFallbackValue(row, rows, connections) ? 'Choose a model or remove this fallback.'
                : local ? localLine
                : accessNote || blocked || (note && price ? `${translateString(note)} ${price}` : note) || (!row.model ? (row.slot.slot === 'main' ? 'Choose a model to continue.' : inheritLine)
                    : subscription ? (unlisted ? 'No models were listed for this source. Your selection is kept.'
                        : 'Uses your subscription. No API key required.') : price || PRICE_UNKNOWN);
            // The model's window beside how it is paid, in the model list's words (DESIGN "Onboarding density"): the
            // window this route is sized with when the server knows one, else the one its catalog publishes; an
            // unknown window is omitted. Where it comes from stays in the fold below.
            const modelFacts = !sized ? plain : routed && !subscription ? `${price || translateString(PRICE_UNKNOWN)} · ${sized}`
                : `${translateString(plain)}${local && inheritFacts.length ? ' · ' : ' '}${sized}.`;
            if (small) Object.assign(status.dataset, { tone: 'warn' }), status.classList.add('ui-status');
            status.textContent = [translateString(sourceIssue), small, small ? translateString(modelFacts).replace(/[.]?$/, '.') : cause ? tx(modelFacts) : modelFacts].filter(Boolean).join(' ').trim();
            // A price, a window, a key's label or an error is composed through the translation seam: the overlay leaves such a line alone.
            if (price || sized || small || inheritFacts.length || blocked || choosing || cause) status.dataset.i18nFmt = 'model price'; else delete status.dataset.i18nFmt;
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
        if (only) onDrawn();
    }

    async function responseLimit(row, node, apply = false) {
        // A queued disclosure preview must not supersede an explicit Apply.
        if (!apply && row.responseApplying) return;
        const field = node.querySelector('[data-response-limit]'), note = node.querySelector('[data-response-note]');
        note.removeAttribute('data-i18n-authored');  // it may hold an earlier refusal, in the server's own words
        const binding = responseBinding(row), { model } = binding;
        const value = Number(field.value || 0);
        if (apply && (field.validity.badInput || !Number.isSafeInteger(value) || value < 0)) {
            note.textContent = 'Max output tokens must be a positive whole number, or Auto.';
            field.setAttribute('aria-invalid', 'true'); return;
        }
        if (!model || model.endsWith('::')) { note.textContent = 'Choose a model to check its max output tokens.'; return; }
        const identity = routeOf(row, binding), visit = row.bindingRevision, windowIdentity = row.windowIdentity;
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
            if (!data.response_limit || !data.route) throw new Error(tx('Max output tokens are not checked'));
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
                if (!result.ok) throw new Error(result.error || tx('Max output tokens could not be saved'));
                if (result.ack?.route_fp !== fp || result.ack.max_output_tokens !== value)
                    throw new Error(tx('The saved maximum could not be confirmed for this route.'));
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
            const at = base_url ? new URL(base_url) : null, hint = foreign ? 'Route changed. The number shown was typed for the previous route; edit it to apply it here.'
                : moved ? 'Route changed. Check the new maximum before applying.'
                : write && !exact ? 'Check this route before applying.' : '';
            const advice = provider === 'claudexor' ? 'Planning allowance only; the native engine controls its response.'
                : 'Stay within the server’s output limit.' + (row.slot.slot === 'main' && provider !== 'local'
                    ? ' Going above the automatic reply cap requires a known context window with room after input.' : '');
            const limit = `${evidence.max_output_tokens && !evidence.stale ? `${words(evidence.max_output_tokens)} · ${source}` : 'Auto: max output tokens unknown'}.${kept}`;
            const fact = at ? fmt('{limit} Server: {server}. {advice}', { limit: { own: limit }, server: `${at.host}${at.pathname}`, advice: { own: advice } }) : `${limit} ${advice}`;
            responseSaved.set(field, { value: shown, fp, fact });
            note.textContent = hint ? fmt('{hint} {fact}', { hint: { own: hint }, fact: at ? fact : { own: fact } }) : fact;
        } catch (error) {
            if (current()) Object.assign(note, { textContent: responseSaved.has(field) ? error.message : fmt('Could not be read. {error}', { error: error.message }) }).setAttribute('data-i18n-authored', '');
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
            if (row.responseEdit) {
                row.windowIdentity = null;
                const field = node.querySelector('[data-response-limit]');
                if (field) field.value = row.responseEdit.value;
            }
            node.querySelector('[data-model-local]')?.addEventListener('change', (event) => {
                const before = draftOptionSource(row), followers = following([row]);
                tickLocal(rows.filter((entry) => entry.slot === row.slot), event.target.checked);
                followers();
                if (only && before !== (row.optionSource = currentOptionSource(row))) {
                    // A lane toggle is not a choice of another network source or a reset of the stored window.
                    row.bySource = { ...row.bySource, [before]: [row.account, row.context] };
                    row.context = row.bySource[row.optionSource]?.[1]
                        ?? (row.accountSource === row.savedAccountSource ? row.savedContext : 0);
                    const field = node.querySelector('[data-model-role-context]');
                    if (field) field.value = row.context || '';
                }
                changed(row.slot.slot); updateCatalogViews(); void refreshRow(row);
            });
            node.querySelector('[data-model-role-source]').addEventListener('change', (event) => {
                const before = draftOptionSource(row), followers = following([row]);
                row.bySource = { ...row.bySource, [before]: [row.account, row.context] };
                row.source = sourceFromChoice(event.target.value); row.model = ''; row.routeValue = ''; row.account = ''; row.context = 0;
                delete row.anchor;
                const after = currentOptionSource(row);
                if (only) Object.assign(row, { optionSource: after, accountSource: effectiveSource(row) });
                delete row.bySource[after];
                row.windowSources?.delete(after);
                followers(); changed(row.slot.slot, true); render();
                host()?.querySelector(`[data-model-role="${row.id}"] [data-model-role-model]`)?.focus();
            });
            node.querySelector('.model-role-details')?.addEventListener('toggle', (event) => {
                if (event.target.open) void responseLimit(row, node);
            });
            node.querySelector('[data-window-clear]')?.addEventListener('click', async () => {
                const preview = row.windowPreview;
                if (!preview?.window_route) return;
                try {
                    const result = await apiClient.ownerCapabilityAck({ ...preview.window_route, window_tokens: 0 });
                    if (!result.ok) throw new Error(result.error || tx('Confirmation could not be cleared'));
                    if (!destroyed && node.isConnected && row.windowPreview === preview) await responseLimit(row, node);
                } catch (error) {
                    if (!destroyed && node.isConnected && row.windowPreview === preview) Object.assign(node.querySelector('[data-model-context-note]'), { textContent: error.message }).setAttribute('data-i18n-authored', '');
                }
            });
            node.querySelector('[data-response-apply]')?.addEventListener('click', () => { void responseLimit(row, node, true); });
            const retry = node.querySelector('[data-model-role-retry]');
            retry?.addEventListener('click', () => { void readAgain(row, retry, node); });
            // The maximum is separate from Save.
            node.querySelector('[data-response-limit]')?.addEventListener('input', (event) => {
                const route = routeOf(row);
                const fp = row.responseIdentity === route ? responseSaved.get(event.target)?.fp : '';
                row.responseEdit = { route, fp, visit: row.bindingRevision, value: event.target.value };
                if (only) onDrawn(); else if (responseModel(row)) changed(row.slot.slot);
            });
            const input = getDoc().getElementById(inputIdFor(row));
            input.addEventListener('input', (event) => {
                const before = effectiveSource(row), followers = following([row]);  // the empty roles that use this one
                const previousOptions = only ? draftOptionSource(row) : before;
                const picked = routeCatalogPick(event, modelRoleValue(row), before, row.savedRouteValue);
                if (picked === null) return;
                row.anchor = picked ?? row.anchor ?? modelRoleValue(row);  // its route before the first edit, a pick or a route spelled in full
                row.model = input.value;
                row.routeValue = '';
                const cap = node.querySelector('[data-response-limit]');
                delete row.responseEdit;
                if (cap) cap.value = '';
                if (cap) responseSaved.delete(cap);
                const capNote = node.querySelector('[data-response-note]');
                if (capNote) capNote.textContent = 'Route changed; open details to read its maximum, or apply a new value.';
                if (row.source === 'inherit' && row.model) row.source = before;
                if (!row.model && !['main', 'fallback'].includes(row.slot.slot)) row.source = 'inherit';
                // A head already in the model id stays part of that id while typing (#3404).
                const own = picked === undefined && row.model.includes('::') ? composeModelSource(row.source, row.model, row.anchor) : '';
                if (own && own !== row.model.trim()) row.routeValue = own;
                else if (picked !== undefined || row.model.includes('::')) {
                    const route = (picked ?? row.model).trim();
                    const parsed = parseModelSource(route);
                    Object.assign(row, parsed);
                    if (parsed.valid !== false && parsed.model) row.routeValue = row.anchor = route;
                }
                const size = node.querySelector('[data-model-role-context]');
                const nextOptions = only ? (row.optionSource = currentOptionSource(row)) : effectiveSource(row);
                if (moveRoleOptions(row, previousOptions, nextOptions) && size) size.value = row.context || '';
                if (only) {
                    // Local may hide the pin, but it cannot make a different network source own it.
                    if (previousOptions === nextOptions && row.accountSource !== effectiveSource(row)) row.account = '';
                    row.accountSource = effectiveSource(row);
                }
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
            bindWindowField(row, node.querySelector('[data-model-role-context]'), () => {
                (row.windowSources ??= new Set()).add(row.typedFor || draftOptionSource(row));  // sources whose window was typed in this draft
                changed(row.slot.slot); updateCatalogViews();
            });
            node.querySelector('[data-model-role-processing]')?.addEventListener('change', async (event) => {
                const picked = event.target.value;
                if ((picked === 'fast' && (draftOptionSource(row) !== currentOptionSource(row) || !modelRoleTarget(row, rows)?.model))
                    || (picked && !tierOptions(row).some((option) => option.value === picked && !option.disabled))) {
                    event.target.value = inactive(row) ? 'withheld' : tierOf(row);
                    return;
                }
                // Main's Ultrafast asks first; a cancel leaves the draft, and its select, as they were.
                if (picked === 'ultrafast' && row.slot.slot === 'main' && !(await confirmUltrafast(row))) {
                    if (!destroyed) event.target.value = inactive(row) ? 'withheld' : tierOf(row);
                    return;
                }
                // The owner's pick, Default too: no kept old tier fills this role any more.
                delete row._uiFastSource;
                row.fastPick = picked === 'fast' ? currentOptionSource(row) : '';
                Object.assign(row, { processing_preference: picked, fastWithheld: false, ultrafastWithheld: false, tierChosen: true, tierPickedHere: true });
                changed(row.slot.slot, false, true); updateCatalogViews();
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
            const followers = following([]);
            tickLocal(rows.filter((row) => row.slot === slot), event.target.checked);
            followers();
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
        // A role's page keeps the row it drew while typed (`keep`) or while it says what the read stores (then with the read's tier pick), so a read
        // never takes the caret, a selection, an open Details or list from it (#3345); a Discard (`reset`) draws it anew, holding nothing typed since.
        load(value, contract = {}, { keep = false, reset = false } = {}) {
            const drawn = only && loaded && !reset ? soleRow() : null;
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
            rows = []; detachedFallback = null;
            for (const fresh of modelRoleRows(settings, slots)) rows.push(withId(fresh));
            markChosenTiers(rows, retained);
            const fallback = only?.slot === 'fallback' && slots.find((slot) => slot.slot === 'fallback');
            if (fallback && !soleRow()) {
                if (keep && drawn) rows.push(detachedFallback = drawn);
                else if (only.index === rows.filter(row => row.slot === fallback).length) rows.push(newRow(fallback));
            }
            const current = only && soleRow();
            const sameResponse = drawn?.responseEdit && current && drawn.responseEdit.route === routeOf(current);
            if (sameResponse && !keep) Object.assign(current, { responseEdit: drawn.responseEdit, bindingRevision: drawn.bindingRevision });
            const kept = drawn && current && (keep || roleFormRoute(drawn) === roleFormRoute(current)) ? drawn : null;
            // A read under this draft rebuilds its siblings. Keep showing the effect of this edit on their Fast.
            const siblings = keep && kept && followingFast(current);
            if (keep && kept && !kept.tierPickedHere && kept.processing_preference === 'ultrafast'
                && current.processing_preference === 'ultrafast' && roleFormRoute(kept) === roleFormRoute(current)) {
                kept.ultrafastWithheld = current.ultrafastWithheld;
            }
            if (kept) rows[rows.indexOf(current)] = Object.assign(kept, { slot: current.slot }, keep ? {} : { ...current, id: kept.id, anchor: undefined, tierChosen: current.tierChosen });
            if (siblings) {
                if (fallback) tickLocal(rows.filter(row => row !== kept && row.slot === fallback), kept.local);
                siblings();
            }
            if (!keep && current) Object.assign(kept || current, { optionSource: currentOptionSource(kept || current), _uiFastSource: undefined, fastPick: '', tierPickedHere: false, ultrafastFor: null,
                accountSource: effectiveSource(kept || current), savedAccountSource: effectiveSource(kept || current), savedContext: current.context, bySource: undefined, windowSources: undefined });
            loaded = true;
            const node = kept && host()?.querySelector(`[data-model-role="${kept.id}"]`);
            if (node) {
                const field = node.querySelector('[data-model-role-context]');
                if (!keep && field && field.value !== String(kept.context || '')) field.value = kept.context || '';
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
            render();
        },
        refreshCatalogs,
        resetCatalogs() { catalogs.reset(); sources = null; connectionLists = {}; },
        adoptSources(data) { sources = data; updateCatalogViews(); },
        adoptCatalog(data = {}, { connectionCatalogs } = {}) {
            // The wizard supplies its already-merged general snapshot plus explicitly read connection lists.
            connectionLists = connectionCatalogs || {};
            if (data.sources_read_state === 'stale') sources = null;
            catalog = connectionCatalogs ? withConnectionCatalogs(data, connectionCatalogs) : mergeModelCatalog(catalog, data);
            // An updated general read cannot stand in for the selected account. Re-read just the visible
            // subscription scope when its own evidence failed or belongs to another identity.
            if (Array.isArray(data.items)) {
                for (const row of visibleRows()) {
                    const own = catalogs.get(catalogKey(row));
                    if (!sourceId(row) || !own) continue;
                    if (!acceptsAccountCatalog(responseModel(row), own))
                        void refreshRow(row, { force: true, joinPending: true });
                }
            }
            updateCatalogViews();
        },
        /** A rejected pinned binding retires that scope's held evidence, not the saved assignment. A request
         *  started before the refusal cannot put it back; the next visit to the scope reads it again. The sources are
         *  read again too: a scope is accepted only for the engine they name. */
        invalidateAccountCatalog({ value, account }) {
            void catalogs.read('view=sources', { force: true });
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
        hasResponseDraft: () => Boolean(only && soleRow()?.responseEdit),
        savedWindow({ accountSource, context }) {
            if (only && soleRow()) Object.assign(soleRow(), { savedAccountSource: accountSource, savedContext: context });
        },
        retainedTier: () => retained && { tier: retained.tier, launch: retained.launch },  // the kept old tier shown, or null
        collect,
        validateAll,
        /** The one role of `only` as its Save writes it, its refusals, the slot a deployment fixes, its `localLane` (localFallbackValue);
         *  `processing` its own tier, `tier` the one it shows (a kept old tier fills it), `tierChosen` a pick, Default too, `windowChosen` a window typed for this source. */
        entry() {
            const row = only && loaded ? soleRow() : null;
            if (!row) return null;
            const optionSource = draftOptionSource(row);
            // A saved choice over a retired tier cannot itself renew an acceleration.
            const tierChosen = ['fast', 'ultrafast'].includes(row.processing_preference) ? row.tierPickedHere && !inactive(row) : row.tierChosen;
            return { value: modelRoleValue(row), account: savedAccount(row), accountSource: row.accountSource, tier: tierOf(row), tierChosen: Boolean(tierChosen),
                ultrafastWithheld: row.ultrafastWithheld,
                context: Number(row.context || 0), processing: row.processing_preference, local: Boolean(row.local), optionSource, windowChosen: Boolean(row.windowSources?.has(optionSource)),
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
            if (read && !row.tierPickedHere && ['value', 'account', 'local', 'processing'].every((key) => read[key] === entry[key])) return false;
            return row.ultrafastFor !== tierIdentity(row) || ((read?.processing !== 'ultrafast' || read.ultrafastWithheld)
                && !canChooseTier('ultrafast', rowTiers(row) || {}));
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
