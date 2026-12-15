// Decode saved role values, resolve inherited assignments and build patches for a role's Save.
import { DEFAULT_API_PROVIDER, MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, apiProviderLabel, composeModelSource, isSubscriptionSource, parseModelSource,
    routeChoiceGroups, subscriptionSlotDefaults } from './route_editor_primitives.js';

/** Role facts for a read-only summary of the current draft, including when the Models editor has not mounted.
 *  `retained`: the old tier its reader still fills (retainedTierOf), `chosen` naming the roles whose tier was picked. */
export function resolveModelRoleAssignments(settings, slots, localSlot, retained = null) {
    const rows = markChosenTiers(modelRoleRows(settings, slots), retained);
    return rows.map((row) => {
        const target = modelRoleTarget(row, rows);
        const { source = DEFAULT_API_PROVIDER, model = '' } = target || {};
        const local = modelRoleLocal(row, rows, localSlot, target);
        const { window: context, window_from: contextFrom = '' } = modelWindowDraft(row, rows, localSlot);
        // Safety's own label names its lane, never its model (route_choice.following_route).
        return { slot: row.slot.slot, source, model: row.slot.slot === 'safety' && local ? model.replace(/ \(local\)$/, '') : model,
            local, inherits: row.source === 'inherit' ? inheritTargetOf(row.slot) : '',
            account: !local && isSubscriptionSource(source) ? modelRoleOption(row, rows, 'account', localSlot) : '',
            context, contextFrom, processing: row.processing_preference,
            // The kept old tier (`retained`, its `chosen` roles excepted) reads as the Models-wide tier it was.
            inheritedProcessing: modelRoleOption(row, rows, 'processing_preference', localSlot, retained) || '' };
    });
}

export const MODEL_CONTEXT_KEY = 'OUROBOROS_MODEL_CONTEXT_WINDOWS';

export function modelRoleMap(value) {
    if (typeof value === 'string') {
        try { value = JSON.parse(value); } catch (_) { return {}; }
    }
    return value && typeof value === 'object' && !Array.isArray(value) ? { ...value } : {};
}

/** Auto in Main (Settings › Models › Auto in Main): an evaluator chooses, for a new request without a model of its own,
 *  which model answers. One setting of exactly these fields; a route is spelled as every model setting is. `simple` is
 *  optional (auto_route.OPTIONAL_FIELDS): blank, the evaluator chooses between routine and complex alone. */
export const AUTO_ROUTE_KEY = 'OUROBOROS_AUTO_ROUTE';
export const AUTO_ROUTE_FIELDS = ['evaluator', 'simple', 'routine', 'complex'];
export const AUTO_ROUTE_OPTIONAL = ['simple'];

/** Whether `source` is an API connection, built-in or named: the evaluator alone may be paid by key (auto_route._evaluator_route). */
export const autoKeySource = (field, source) => field === 'evaluator' && Boolean(source) && !/^(?:subscription|remote|session|agent|inherit|local)(?::|$)/.test(source);
/** An OpenRouter id that is not one exact model: its own routers pick, and charge for, another one. */
export const autoKeyModelProblem = (source, model) => (/^openrouter(?:@|$)/.test(source) && (!model.includes('/') || model.includes('::') || model.startsWith('openrouter/'))
    ? 'choose one exact OpenRouter model, spelled vendor/model. A router would choose and charge for another.' : '');

/** The saved value in its one shape, from an object or its JSON text; nothing saved, or text that cannot be read, is off.
 *  On only as the runtime reads it (auto_route.normalize_auto_route): `enabled` exactly true, with every required route. */
export function autoRouteOf(settings) {
    const saved = modelRoleMap(settings?.[AUTO_ROUTE_KEY]);
    const routes = Object.fromEntries(AUTO_ROUTE_FIELDS.map((field) => [field, typeof saved[field] === 'string' ? saved[field].trim() : '']));
    return { enabled: saved.enabled === true && AUTO_ROUTE_FIELDS.every((field) => routes[field] || AUTO_ROUTE_OPTIONAL.includes(field)), ...routes };
}

/** Why Auto cannot use the source of one `field`'s route, '' when it can: the server takes this computer's subscription
 *  models alone (auto_route._subscription_route), and any API connection for the evaluator (autoKeySource).
 *  `declared`: whether the engine lists the source, null until that list is read. */
export function autoSourceProblem(field, source, declared = null) {
    if (autoKeySource(field, source)) return '';
    if (source.startsWith('remote:')) return 'Auto in Main does not use models on another computer. Choose another source.';
    if (!/^subscription:./.test(source)) return `Auto in Main uses only this computer’s subscription models${field === 'evaluator'
        ? ', or a model on one of your API keys for the Evaluator' : ''}. Choose a source from the list.`;
    return declared === false ? 'This computer’s engine does not offer this source, so Auto cannot choose: Main answers without a paid fallback, or Complex where Main itself is paid. Choose another source.' : '';
}

/** The sources one of Auto's routes (`field`) offers: the subscriptions the engine declares and, for the evaluator, the
 *  API keys that can send (a saved one that cannot stays, said); no other computer or agent. A route that
 *  Auto cannot use (`saved`), or none yet, is the first choice, named and not selectable: nothing is chosen for the owner. */
export function autoSourceGroups(field, { sources = [], providers = [], current = '', choice = '', saved = false, chosen = true, connections = [], providerProfiles = {},
    sourcesState = '', accountsKnown = false, hasConfiguredAccounts = false, retryHere = false } = {}) {
    const usable = chosen && !autoSourceProblem(field, current);  // an empty route reads as OpenRouter: not the owner's choice
    const keys = providers.filter((provider) => autoKeySource(field, provider.id));
    const offered = routeChoiceGroups({ modelSources: sources, currentChoice: usable ? choice : '', catalogKnown: sourcesState === 'ok',
        sourcesState, accountsKnown, hasConfiguredAccounts, retryHere, includeSessions: false,
        providers: keys, connections, providerProfiles, includeApi: keys.length > 0 || autoKeySource(field, current) });
    if (usable) return offered;
    const name = current.startsWith('remote:') ? 'Another computer' : apiProviderLabel(current, providerProfiles, connections);
    return [{ options: [{ value: choice, disabled: true, label: saved ? `${name} · not available in Auto` : 'Choose a source' }] }, ...offered];
}

export const MAP_KEYS = [MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, MODEL_PROCESSING_PREFERENCES_KEY];
const MAP_FIELDS = { [MODEL_ACCOUNTS_KEY]: ['account', ''], [MODEL_CONTEXT_KEY]: ['context', 0], [MODEL_PROCESSING_PREFERENCES_KEY]: ['processing', ''] };
const FALLBACKS_KEY = 'OUROBOROS_MODEL_FALLBACKS';

// An empty role follows Main except Safety, which follows Light first. The contract can name its own target.
export const inheritTargetOf = (slot) => String(slot?.inherits || (slot?.slot === 'safety' ? 'light' : 'main'));

// Empty single-model roles that follow another role when blank (matching model_slots.ROLE_FOLLOWS).
const FOLLOW_ROLES = new Set(['light', 'vision', 'consciousness', 'safety']);

/** An empty Safety Supervisor's option as the runtime reads it (model_slots.model_role_option): from Safety, Light and
 *  Main in turn the first one stated, the chain ending at the first role whose model is set (`set`) or local break (`localBreak`). */
export function safetyChain(entries, valueOf) {
    for (const slot of ['safety', 'light', 'main']) {
        const entry = entries.find((each) => each.slot === slot);
        if (!entry) continue;
        const value = valueOf(entry);
        if (value) return value;
        if (entry.set || entry.localBreak || slot === 'main') return '';
    }
    return '';
}

export const modelRoleValue = (row) => row.routeValue || composeModelSource(row.source, row.model);

/** The local lane a person chooses by ticking "Use the local model" (`row.localChosen`) on the only fallback, a new one
 *  still without a model, while Main runs on a subscription: the label that Main's proposal gives the chain while the box
 *  is ticked (subscriptionSlotDefaults). It is never saved as the chain: the role's Save writes the box and that choice
 *  (LOCAL_FALLBACK_ONLY_KEY) beside the empty chain it read, which stays as it is, a saved blank or none, so clearing the
 *  box later leaves that chain rather than the label read as a network id. '' for every other row: an unticked or
 *  unfinished one stays a choice still to make, and a read value, a saved fallback whose model was erased
 *  (`savedRouteValue`) or a second fallback never takes it. */
export function localFallbackValue(row, rows, connections = []) {
    if (row.slot.slot !== 'fallback' || row.model || row.savedRouteValue || !row.local || !row.localChosen
        || rows.filter((entry) => entry.slot.slot === 'fallback').length !== 1) return '';
    const main = rows.find((entry) => entry.slot.slot === 'main');
    return (main && subscriptionSlotDefaults(modelRoleValue(main), '', { localMain: main.local, localFallback: true, connections })?.fallback) || '';
}

/** The settings document's own record of that choice, read by the server (server_runtime.local_fallback_only). */
export const LOCAL_FALLBACK_ONLY_KEY = '_local_fallback_only';

/** A Local box the person changes on `entries`: ticked, it is their choice of the local lane (localFallbackValue). */
export const tickLocal = (entries, checked) => entries.forEach((entry) => { entry.local = checked; entry.localChosen = checked; });

/** A row's account and window are facts of the source they were chosen on. Text that moves the row to another one (a
 *  route of another engine, vendor or key) starts without them; the row finds them again when its text returns there. */
export function moveRoleOptions(row, from, to) {
    if (from === to) return false;
    row.bySource = { ...row.bySource, [from]: [row.account, row.context] };
    [row.account, row.context] = row.bySource[to] || ['', 0];
    return true;
}

/** Before an edit of the `edited` rows: each other empty role and the source it follows. Called after the edit, the result
 *  moves the options of each one it took to another source as moveRoleOptions does for a typed route, so an account or
 *  window chosen on the route it followed never names another engine's same-spelled one, and returns with that source.
 *  `fieldOf(row)` is its window field, written anew unless it is `active()`: one being typed in keeps its node, text and
 *  caret, and its edit stays the number of the source it began on (`row.typedFor`, bindWindowField) until the person
 *  leaves the field or the row returns to that source. Returns the rows it moved. */
export function followerOptions(rows, sourceOf, edited, fieldOf = () => null, active = () => null) {
    const before = rows.filter((row) => row.source === 'inherit' && !edited.includes(row)).map((row) => [row, sourceOf(row)]);
    return () => before.filter(([row, from]) => moveRoleOptions(row, from, sourceOf(row))).map(([row, from]) => {
        const field = fieldOf(row);
        if (field && field === active()) row.typedFor = (row.typedFor || from) === sourceOf(row) ? undefined : row.typedFor || from;
        else if (field) field.value = row.context || '';
        return row;
    });
}

/** Binds a row's window field, drawn anew: an edit open in an earlier field ended with it. A typed number is the row's
 *  own or, while an edit begun before its source moved is still open (`row.typedFor`, followerOptions), that source's;
 *  leaving the field ends that edit and shows the row's own number. `edited()` follows each typed change. */
export function bindWindowField(row, field, edited) {
    row.typedFor = undefined;
    field?.addEventListener('input', () => {
        if (row.typedFor) row.bySource[row.typedFor][1] = field.value;
        else row.context = field.value;
        edited();
    });
    field?.addEventListener('blur', () => {
        if (row.typedFor) [row.typedFor, field.value] = [undefined, row.context || ''];
    });
}

export function modelRoleRow(settings, slot, value, index = -1) {
    const option = (key) => {
        const held = modelRoleMap(settings[key])[slot.slot];
        return index < 0 ? held : held?.[index];
    };
    const parsed = parseModelSource(value);
    if (!parsed.model && !['main', 'fallback'].includes(slot.slot)) parsed.source = 'inherit';
    const local = settings[`USE_LOCAL_${slot.slot.toUpperCase()}`];
    const routeValue = parsed.valid !== false && parsed.model ? String(value).trim() : '';
    return { slot, ...parsed, routeValue, savedRouteValue: routeValue,
        account: String(option(MODEL_ACCOUNTS_KEY) || ''), context: option(MODEL_CONTEXT_KEY) || 0,
        processing_preference: String(option(MODEL_PROCESSING_PREFERENCES_KEY) || ''), local: local === true || local === 'true' };
}

export function modelRoleRows(settings, slots) {
    return slots.flatMap((slot) => slot.slot === 'fallback'
        ? String(settings[slot.settingKey] || '').split(',').map((entry) => entry.trim()).filter(Boolean)
            .map((entry, index) => modelRoleRow(settings, slot, entry, index))
        : [modelRoleRow(settings, slot, settings[slot.settingKey])]);
}

/** Serialize what the editor's rows hold, not what the preview or tier inheritance resolves for them. Wait pickers
 *  omit processing; the editor supplies the account applicable to the shown lane (including dormant local pins). */
export function modelRolesDraft(settings, slots, rows, accountOf, includeProcessing) {
    const result = {};
    const maps = [[MODEL_ACCOUNTS_KEY, accountOf, ''], [MODEL_CONTEXT_KEY, (row) => Number(row.context || 0), 0],
        ...(includeProcessing ? [[MODEL_PROCESSING_PREFERENCES_KEY, (row) => row.processing_preference, '']] : [])]
        .map(([key, held, blank]) => ({ key, held, blank, map: modelRoleMap(settings[key]) }));
    for (const slot of slots) {
        const matching = rows.filter((row) => row.slot.slot === slot.slot);
        const fallback = slot.slot === 'fallback';
        const values = matching.map(modelRoleValue);
        result[slot.settingKey] = fallback ? values.join(', ') : values[0] || '';
        for (const { held, blank, map } of maps) {
            const options = matching.map((row) => held(row));
            if (options.some(Boolean) || slot.slot in map) map[slot.slot] = fallback ? options : options[0] || blank;
        }
        if (slot.settingsToggleId) result[`USE_LOCAL_${slot.slot.toUpperCase()}`] = matching[0]?.local || false;
    }
    for (const { key, map } of maps) if (Object.keys(map).length) result[key] = map;
    return result;
}

// The row an empty role resolves to along its inherit chain (Safety → Light → Main).
export function modelRoleTarget(row, rows) {
    let current = row;
    for (let step = 0; step < 4 && current?.source === 'inherit'; step += 1) {
        const target = inheritTargetOf(current.slot);
        current = rows.find((entry) => entry.slot.slot === target && entry !== current)
            || rows.find((entry) => entry.slot.slot === 'main');
    }
    return current;
}

// Whether `entry` stops following its target role: explicit model, or local box ticked under a cloud Main
// (matching Python `model_slots._role_breaks_follow` / `route_choice.model_role_slot_override`).
export function roleBreaksFollow(entry, main, localSlot = null) {
    if (entry.source !== 'inherit' && Boolean(entry.model)) return true;
    const isLocal = (row) => Boolean(row && (row.local || localSlot?.(row.slot.slot)));
    const mainLocal = Boolean(main && (main.source === 'local' || isLocal(main)));
    return Boolean(!['safety', 'vision'].includes(entry.slot.slot) && isLocal(entry) && !mainLocal);
}

/** The old global tier a reader still fills (`retained.tier`, Settings' `_meta.retained_tier`, setup's `retainedTier`)
 *  on a role with no tier of its own and none picked here (`row.tierChosen`): Main, and a single-model role that serves
 *  itself (model_slots._fill_retired_processing); never a Fallback, nor a checker a deployment manages, whose entry is
 *  its policy's (deployment_policy._keep_raw_entry). The launch map takes precedence. */
export function retainedTierOf(row, rows, retained, localSlot = null) {
    const slot = row.slot.slot;
    if (!retained?.tier || row.processing_preference || row.tierChosen || row.slot.managed) return '';
    return slot === 'main' || ((FOLLOW_ROLES.has(slot) || slot === 'websearch')
        && roleBreaksFollow(row, rows.find((entry) => entry.slot.slot === 'main'), localSlot)) ? retained.tier : '';
}

/** `rows` with the roles `retained.chosen` names marked as picked (`tierChosen`): no old tier fills them. */
export function markChosenTiers(rows, retained) {
    for (const row of rows) if (retained?.chosen?.includes(row.slot.slot)) row.tierChosen = true;
    return rows;
}

/** The role tier map that keeps what `rows` show once it is saved as a choice: each single role's own tier, else the
 *  old one its reader would fill (retainedTierOf); `map`'s Fallback lists as they are. */
function retainedRoleTiers(map, rows, retained, localSlot = null) {
    const tiers = { ...modelRoleMap(map) };
    for (const row of markChosenTiers(rows, retained)) {
        const tier = row.slot.slot !== 'fallback' && retainedTierOf(row, rows, retained, localSlot);
        if (tier) tiers[row.slot.slot] = tier;
    }
    return tiers;
}

/** A Fallback list of a per-role map without its trailing blanks: no fallback holds an entry past them. */
function trimmedList(list) {
    const kept = Array.isArray(list) ? [...list] : [];
    while (kept.length && !kept.at(-1)) kept.pop();
    return kept;
}

/** A role tier map as a choice compares it: blank entries and a Fallback list's trailing blanks are none, so the blank
 *  an added fallback pads the list with is no choice, and a tier moved or removed with a fallback is one. */
export function tierMapKey(value) {
    const kept = Object.entries(modelRoleMap(value)).sort(([a], [b]) => (a < b ? -1 : 1))
        .map(([role, tier]) => [role, Array.isArray(tier) ? trimmedList(tier.map((entry) => String(entry || ''))) : String(tier || '')])
        .filter(([, tier]) => tier.length);
    return JSON.stringify(kept);
}

/** `draft` as setup sends it beside its tier read (`token`, the bootstrap's `role_tiers_if_unchanged`): the role tier
 *  map only once the owner chose one (`chosen` roles picked a tier, or the map moved from `base`, its `tierMapKey`),
 *  then holding the kept old tier (`retained`) on each role it fills; left out, Start reads the saved one. */
export function setupTiers(draft, slots, localSlot, { token, base, retained, chosen = [] }) {
    if (typeof token !== 'string') return draft;  // a bootstrap without the token: the map goes as drafted
    const { [MODEL_PROCESSING_PREFERENCES_KEY]: map, ...rest } = draft;
    if (!chosen.length && tierMapKey(map) === base) return { ...rest, role_tiers_if_unchanged: token };
    const kept = retained?.tier ? { tier: retained.tier, chosen } : null;
    return { ...rest, [MODEL_PROCESSING_PREFERENCES_KEY]: retainedRoleTiers(map,
        modelRoleRows(draft, slots), kept, localSlot), role_tiers_if_unchanged: token };
}

// Resolve value and provenance together. A kept tier participates only in processing; pins stay role-owned except
// Safety, and explicit models/local-lane breaks stop following (model_slots.model_role_option).
function resolveRoleOption(row, rows, field, localSlot, retained = null) {
    const stated = (entry) => field === 'context' ? Number(entry.context)
        : entry[field] || (field === 'processing_preference' ? retainedTierOf(entry, rows, retained, localSlot) : '');
    const own = stated(row);
    if (own) return { owner: row, value: own };
    const slot = row.slot.slot;
    if (!FOLLOW_ROLES.has(slot) || (field === 'account' && slot !== 'safety')) return null;
    const main = rows.find((entry) => entry.slot.slot === 'main');
    const seen = new Set([slot]);
    let current = row;
    for (let step = 0; step < 4 && current; step += 1) {
        const value = stated(current);
        if (value && !(field === 'processing_preference' && current !== row && slot !== 'safety' && value === 'ultrafast')) {
            return { owner: current, value };
        }
        if (current.slot.slot === 'main' || roleBreaksFollow(current, main, localSlot)) break;
        const target = inheritTargetOf(current.slot);
        if (seen.has(target)) break;
        seen.add(target);
        current = rows.find((entry) => entry.slot.slot === target && entry !== current)
            || rows.find((entry) => entry.slot.slot === 'main');
    }
    return null;
}

export function modelRoleOption(row, rows, field, localSlot = null, retained = null) {
    return resolveRoleOption(row, rows, field, localSlot, retained)?.value ?? (field === 'context' ? 0 : '');
}

/** Preview the declaration, never decide the effective window from a draft or an account's catalog in the browser. */
export function modelWindowDraft(row, rows, localSlot) {
    const { owner, value: window = 0 } = resolveRoleOption(row, rows, 'context', localSlot) || {};
    return { window, ...(owner && owner !== row && {
        window_from: owner.slot.slot, window_account: owner.account,
    }) };
}

// Unlike chat slots, Vision and the Safety checker's model accept a labelled route at their input boundary.
export const usesLocalSuffix = (slot, value) => (slot === 'vision' || slot === 'safety')
    && / \(local\)$/.test(String(value || '').trim());

// An empty role follows Main's lane or its own local box; Safety follows Light's lane, box included.
export function modelRoleLocal(row, rows, localSlot, target) {
    // Only a role's own labelled value names its lane: one it follows keeps that role's lane, and a network id there
    // that ends in the label stays a network id (route_choice.following_route).
    if (target?.source === 'local' || (row.source !== 'inherit' && usesLocalSuffix(row.slot.slot, modelRoleValue(row)))) return true;
    const local = (entry) => Boolean(entry && (entry.local || localSlot?.(entry.slot.slot)));
    if (row.source !== 'inherit') return local(row);
    const main = rows.find((entry) => entry.slot.slot === 'main');
    if (row.slot.slot !== 'safety') return local(row) || local(main);
    const light = rows.find((entry) => entry.slot.slot === 'light');
    return local(light) || (!(light && light.source !== 'inherit' && light.model) && local(main));
}

/** The fallbacks of a read, each with its entries of the per-role maps. */
export function fallbackEntries(settings) {
    const maps = MAP_KEYS.map((key) => modelRoleMap(settings[key]).fallback);
    return String(settings[FALLBACKS_KEY] || '').split(',').map((value) => value.trim()).filter(Boolean).map((value, index) => ({
        value, ...Object.fromEntries(MAP_KEYS.map((key, i) => [MAP_FIELDS[key][0], (Array.isArray(maps[i]) ? maps[i][index] : '') || MAP_FIELDS[key][1]])),
    }));
}

/** The keys that hold `list` as the fallbacks: the order, and each per-role map whose fallback entries `list` changes,
 *  moves or takes away with a fallback (a blank past the last one is none, so removing an untiered fallback leaves the
 *  maps as read). An emptied list clears the Local box too: no lane is left for the next fallback to start on. */
export function fallbackBody(fresh, list) {
    const body = { [FALLBACKS_KEY]: list.map((entry) => entry.value).join(', '), ...(list.length ? {} : { USE_LOCAL_FALLBACK: false }) };
    for (const key of MAP_KEYS) {
        const map = modelRoleMap(fresh[key]);
        const values = list.map((entry) => entry[MAP_FIELDS[key][0]] || MAP_FIELDS[key][1]);
        if (JSON.stringify(trimmedList(values)) !== JSON.stringify(trimmedList(map.fallback))) body[key] = { ...map, fallback: values };
    }
    return body;
}

/** One role's keys with its form's values (`entry`: the editor's), every other role's entry as the read `fresh` has
 *  it. A fallback is the one at `index`, with the local-only choice its `localLane` makes; null when the fallbacks are
 *  no longer the ones the form was read from. */
export function roleBody(fresh, entry, index = 0, readFallbacks = '') {
    const slot = entry.slot.slot;
    const body = entry.slot.settingsToggleId ? { [`USE_LOCAL_${slot.toUpperCase()}`]: entry.local } : {};
    if (slot === 'fallback') {
        const list = fallbackEntries(fresh);
        if (index > list.length || list.map((item) => item.value).join(',') !== readFallbacks) return null;
        list[index] = entry;
        return { ...body, ...fallbackBody(fresh, list), ...(entry.localLane ? { [LOCAL_FALLBACK_ONLY_KEY]: true } : {}) };
    }
    body[entry.slot.settingKey] = entry.value;
    for (const key of MAP_KEYS) {
        const map = modelRoleMap(fresh[key]);
        const value = entry[MAP_FIELDS[key][0]] || MAP_FIELDS[key][1];
        // Default is a choice too, even when this role had no entry.
        if (value || slot in map || (key === MODEL_PROCESSING_PREFERENCES_KEY && entry.tierChosen)) body[key] = { ...map, [slot]: value };
    }
    const retained = fresh._meta?.retained_tier, slots = fresh._meta?.setup_contract?.modelSlots;
    if (entry.tierChosen && retained?.tier && Array.isArray(slots)) {
        // Retiring the old tier keeps its fill on the routes this Save installs, not on the routes of the GET.
        // Start with the launch map (it already carries Web search, which the role editor cannot move).
        const key = MODEL_PROCESSING_PREFERENCES_KEY;
        const tiers = { ...modelRoleMap(retained.launch), [slot]: entry.processing || '' };
        body[key] = retainedRoleTiers(tiers, modelRoleRows({ ...fresh, ...body, [key]: tiers }, slots),
            { tier: retained.tier, chosen: [slot] });
    }
    return body;
}

/** Inline summary text for one Settings › Models role row (no hover): surfaces inherited tier and manual window. */
export function roleSummaryWords(slot, { settings, slots, pageRows, local, mainLocal, route, routeWords, tierNamed, tierWord, windowWords, sources, engines }) {
    const row = pageRows.find((entry) => entry.slot.slot === slot);
    const windowSetting = (source, onLocal) => {
        const draft = row && modelWindowDraft(row, pageRows, local);
        const win = windowWords(draft?.window);
        return win ? `${win} window${!onLocal && isSubscriptionSource(source) ? ' setting' : ''}` : '';
    };
    if (slot === 'safety') {
        const valueOf = (key) => String(settings[slots[key]?.settingKey] ?? '').trim();
        if (valueOf('safety')) return route('safety');
        const lightBreaks = Boolean(valueOf('light')) || (local('light') && !mainLocal);
        const targetValue = valueOf(lightBreaks ? 'light' : 'main') || valueOf('main');
        const onLocal = local('light') || (!lightBreaks && mainLocal);
        const words = routeWords(targetValue, { local: onLocal, modelSources: sources, engines });
        const [account, tier] = row ? [modelRoleOption(row, pageRows, 'account', local), modelRoleOption(row, pageRows, 'processing_preference', local)] : ['', ''];
        return { follows: true, name: [words.name, account && !onLocal && isSubscriptionSource(parseModelSource(targetValue).source)
            ? `account ${account}` : '', tierNamed(tier) ? tierWord(tier) : '', windowSetting(parseModelSource(targetValue).source, onLocal),
            lightBreaks ? 'as Light' : 'as Main, via Light'].filter(Boolean).join(' · ') };
    }
    const base = route(slot, 'Main');
    if (!row || row.source !== 'inherit' || (local(slot) && !mainLocal)) return base;
    const tier = modelRoleOption(row, pageRows, 'processing_preference', local);
    const extra = [tierNamed(tier) ? tierWord(tier) : '', windowSetting(modelRoleTarget(row, pageRows)?.source || '', mainLocal)].filter(Boolean);
    return extra.length ? { ...base, name: [base.name, ...extra].join(' · ') } : base;
}
