// Decode saved role values, resolve inherited assignments and build patches for a role's Save.
import { DEFAULT_API_PROVIDER, MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, apiConnections, composeModelSource, isSubscriptionSource, parseModelSource, subscriptionSlotDefaults } from './route_editor_primitives.js';
import { SAFETY_MODEL_KEYS } from './consciousness_api.js';
import { CODECS, WRITERS, SettingsComparisonError, commitSetting, landed, modelWritePending, readSettings, receiptConnectionRevisions, truthy } from './settings_controls.js';
import { searchChoiceFits } from './web_search_choice.js';
import { CONNECTION_CONDITION, revisionIn } from './model_catalog_store.js';
import { tierWord } from './processing_choice.js';

export const MODEL_CONTEXT_KEY = 'OUROBOROS_MODEL_CONTEXT_WINDOWS';

export function modelRoleMap(value) {
    if (typeof value === 'string') {
        try { value = JSON.parse(value); } catch (_) { return {}; }
    }
    return value && typeof value === 'object' && !Array.isArray(value) ? { ...value } : {};
}

export const MAP_KEYS = [MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, MODEL_PROCESSING_PREFERENCES_KEY];
const MAP_FIELDS = { [MODEL_ACCOUNTS_KEY]: ['account', ''], [MODEL_CONTEXT_KEY]: ['context', 0], [MODEL_PROCESSING_PREFERENCES_KEY]: ['processing', ''] };
const FALLBACKS_KEY = 'OUROBOROS_MODEL_FALLBACKS';
const SEARCH_SOURCE = 'OUROBOROS_WEBSEARCH_BACKEND', SEARCH_MODEL = 'OUROBOROS_WEBSEARCH_MODEL';

// An empty role follows Main except Safety, which follows Light first. The contract can name its own target.
export const inheritTargetOf = (slot) => String(slot?.inherits || (slot?.slot === 'safety' ? 'light' : 'main'));

// Empty single-model roles that follow another role when blank (matching model_slots.ROLE_FOLLOWS).
const FOLLOW_ROLES = new Set(['light', 'vision', 'consciousness', 'safety']);
const SOURCE_OPTIONS = [MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY];

const bindingSlots = slots => slots.filter(({ slot }) => slot === 'main' || FOLLOW_ROLES.has(slot));
const optionMaps = settings => Object.fromEntries(SOURCE_OPTIONS.map(key => [key, modelRoleMap(settings[key])]));
const roleTiers = settings => modelRoleMap(settings._meta?.retained_tier?.launch ?? settings[MODEL_PROCESSING_PREFERENCES_KEY]);
export const roleOptionsRead = (settings, slots = bindingSlots(settings._meta?.setup_contract?.modelSlots || [])) => ({
    maps: optionMaps(settings), authored: settings._meta?.role_models_authored, saved: settings._meta?.role_options_saved,
    tiers: roleTiers(settings), withheld: settings._meta?.role_fast_withheld, revisions: settings._meta?.connections,
    connections: apiConnections(settings, settings._meta?.setup_contract?.providerProfiles),
    routes: Object.fromEntries(slots.flatMap(slot => ROUTE_FIELDS.slice(0, 2).map(([, key]) => [key(slot), settings[key(slot)]]))) });

export const modelRoleValue = (row) => row.routeValue || composeModelSource(row.source, row.model, row.anchor ?? '');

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
    const fastRole = index < 0 ? slot.slot : `fallback:${index}`;
    return { slot, ...parsed, routeValue, savedRouteValue: routeValue,
        fastWithheld: Boolean(settings._meta?.role_fast_withheld?.includes(fastRole)),
        ultrafastWithheld: slot.slot === 'main' && settings._meta?.main_ultrafast_withheld === true
            && option(MODEL_PROCESSING_PREFERENCES_KEY) === 'ultrafast',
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
    if (!retained?.tier || row.processing_preference || row.tierChosen || row._uiFastSource || row.slot.managed || retained.chosen?.includes(slot)) return '';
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

/** Review can reset Main's Ultrafast. Keep the original read and the other roles' retained tiers. */
export function setupTiers(draft, slots, localSlot, { token, base, retained, chosen = [] }) {
    if (typeof token !== 'string') return draft;  // a bootstrap without the token: the map goes as drafted
    const { [MODEL_PROCESSING_PREFERENCES_KEY]: map, ...rest } = draft;
    if (!chosen.length && tierMapKey(map) === base) return { ...rest, role_tiers_if_unchanged: token };
    const kept = retained?.tier ? { tier: retained.tier, chosen: [...(retained.chosen || []), ...chosen] } : null;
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

export function modelRoleOption(row, rows, field, localSlot = null, retained = null, inactive = owner => owner.fastWithheld) {
    const option = resolveRoleOption(row, rows, field, localSlot, retained);
    if (field === 'processing_preference' && (option?.value === 'fast' && inactive(option.owner)
        || option?.value === 'ultrafast' && option.owner.ultrafastWithheld)) return '';
    return option?.value ?? (field === 'context' ? 0 : '');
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

export function roleOptionSource(row, rows, localSlot = null) {
    const target = modelRoleTarget(row, rows);
    return modelRoleLocal(row, rows, localSlot, target) ? 'local' : target?.source || DEFAULT_API_PROVIDER;
}

/** The fallbacks of a read, each with its entries of the per-role maps. */
export function fallbackEntries(settings) {
    const maps = MAP_KEYS.map((key) => modelRoleMap(settings[key]).fallback);
    return String(settings[FALLBACKS_KEY] || '').split(',').map((value) => value.trim()).filter(Boolean).map((value, index) => ({
        value, ...Object.fromEntries(MAP_KEYS.map((key, i) => [MAP_FIELDS[key][0], (Array.isArray(maps[i]) ? maps[i][index] : '') || MAP_FIELDS[key][1]])),
    }));
}

/** The choices a press or a form acts on: the named entries with options, their lane and the local-only choice.
 *  The server includes that last choice in the chain's token; it is not a separate required condition. */
export const FALLBACK_KEYS = [FALLBACKS_KEY, 'USE_LOCAL_FALLBACK', ...MAP_KEYS];
const PROOF_KEYS = [MODEL_PROCESSING_PREFERENCES_KEY, FALLBACKS_KEY];
export const fallbackConditions = tokens => Object.fromEntries(PROOF_KEYS.map(key => [key, tokens?.[key]]));
export const fallbackState = (settings) => JSON.stringify([truthy(settings.USE_LOCAL_FALLBACK), truthy(settings[LOCAL_FALLBACK_ONLY_KEY]), fallbackEntries(settings)]);

// The chain token covers existing connections under lock. The first revision guards the edited API row.
export function fastConnectionGuard(connections, models) {
    const shown = { _meta: { connections } };
    const keys = models.map(model => [model, revisionIn(shown, { model })]).filter(([, revision]) => revision !== '');
    if (!keys.length) return;
    const guard = { revision: keys[0][1], matches: read => (connections === undefined && read?._meta?.connections === undefined && !read?._meta?.role_fast_withheld)
        || keys.every(([model, revision]) => revision && revisionIn(read, { model }) === revision),
        withReceipt: (receipt, options) => { const next = receiptConnectionRevisions(connections, receipt, options); return next === connections ? guard : fastConnectionGuard(next, models); } };
    return guard;
}

export function fallbackFastGuard(connections, fresh, body, index) {
    if (!(FALLBACKS_KEY in body || MODEL_PROCESSING_PREFERENCES_KEY in body)) return;
    const next = { ...fresh, ...body };
    if (truthy(next.USE_LOCAL_FALLBACK)) return;
    const before = fallbackEntries(fresh), moved = [], rest = [];
    fallbackEntries(next).forEach(({ value, processing }, i) => {
        if (processing !== 'fast') return;
        if (i === index) moved.unshift(value);
        else if (before[i]?.value !== value) moved.push(value);
        else if (MODEL_PROCESSING_PREFERENCES_KEY in body) rest.push(value);
    });
    return fastConnectionGuard(connections, [...moved, ...rest]);
}
// A change confined to the fallback entry skips the Safety writer.
export const fallbackEntryOnly = (key, value, read) => MAP_KEYS.includes(key)
    && sameModelKey(key, { ...modelRoleMap(value), fallback: 0 }, { ...modelRoleMap(read), fallback: 0 });

// Send changed positional maps with the order. An empty list also clears the Local box.
export function fallbackBody(fresh, list, moving = false) {
    const body = { [FALLBACKS_KEY]: list.map((entry) => entry.value).join(', '), ...(list.length ? {} : { USE_LOCAL_FALLBACK: false }) };
    const before = fallbackEntries(fresh);
    const rebound = list.map((entry, i) => parseModelSource(entry.value).source !== parseModelSource(before[i]?.value).source);
    for (const key of MAP_KEYS) {
        const map = modelRoleMap(fresh[key]);
        const values = list.map((entry) => entry[MAP_FIELDS[key][0]] || MAP_FIELDS[key][1]);
        // Moving two Fast rows can leave the array identical. The writer needs their tiers beside the new order.
        const rebind = values.some((value, i) => SOURCE_OPTIONS.includes(key) ? value && rebound[i]
            : value === 'fast' && (rebound[i] || list[i].tierChosen));
        if (moving || rebind || JSON.stringify(trimmedList(values)) !== JSON.stringify(trimmedList(map.fallback))) body[key] = { ...map, fallback: values };
    }
    return body;
}

// Patch one role over a fresh read. A fallback stays tied to the list shown when editing started.
export function roleBody(fresh, entry, index = 0, readFallbacks = '') {
    const slot = entry.slot.slot;
    const body = entry.slot.settingsToggleId ? { [`USE_LOCAL_${slot.toUpperCase()}`]: entry.local } : {};
    if (slot === 'fallback') {
        const list = fallbackEntries(fresh);
        if (index > list.length || fallbackState(fresh) !== readFallbacks) return null;
        const localOnly = entry.localLane && !list.length;
        // Local switches the entire chain. An explicit array must not re-author another row's old Fast.
        if (Boolean(entry.local) !== truthy(fresh.USE_LOCAL_FALLBACK)) {
            for (const other of list) if (other.processing === 'fast') other.processing = '';
        }
        list[index] = entry;
        return { ...body, ...fallbackBody(fresh, list), ...(localOnly ? { [LOCAL_FALLBACK_ONLY_KEY]: true } : {}) };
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
            { tier: retained.tier, chosen: [...(retained.chosen || []), slot] });
    }
    return body;
}

// A key's value as one text: what is sent, and what a read is compared with when an answer never came. The role tier map
// is spelled in sorted member order, so a read that holds it in another order still confirms a lost write.
export const canon = (key, value) => {
    if (key === SEARCH_SOURCE) return JSON.stringify(normalizeSearchSource(value));
    if (!MAP_KEYS.includes(key)) return JSON.stringify(key.startsWith('USE_LOCAL_') || key === LOCAL_FALLBACK_ONLY_KEY ? truthy(value) : String(value ?? ''));
    const map = modelRoleMap(value);
    return JSON.stringify(map, key === MODEL_PROCESSING_PREFERENCES_KEY ? Object.keys(map).sort() : null);
};
// Map keys have no order. Compare them without rewriting their spelling/order on the wire; fallback arrays remain positional.
export function sameModelKey(key, left, right) {
    if (!MAP_KEYS.includes(key)) return canon(key, left) === canon(key, right);
    const a = modelRoleMap(left), b = modelRoleMap(right), keys = Object.keys(a);
    return keys.length === Object.keys(b).length && keys.every(name => JSON.stringify(a[name]) === JSON.stringify(b[name]));
}

const modelKeysCodec = {
    // `extra` is a request field that is no setting (a search source's confirmation token): it travels with the write.
    body: (value, row) => ({ ...Object.fromEntries(row.keys.map((key, i) => {
        const decoded = JSON.parse(value[i]);
        return [key, row.roleOptions && MAP_KEYS.includes(key) ? { [row.roleOptions]: decoded[row.roleOptions] } : decoded];
    })), ...row.extra }),
};

export const modelSaveOutcome = (state, message = '') => ({ state, effect: 'now', withheld: '', message, code: '' });
// A manual pick creates a new proof even for Fast → Fast and retires any temporary binding.
export function fastConfirmed(read, role, before, key = MODEL_PROCESSING_PREFERENCES_KEY) {
    const meta = read?._meta, old = before?._meta, token = meta?.tokens?.[key], bindings = meta?.fast_bind_ids?.roles;
    return Boolean(token && old?.tokens?.[key] && token !== old.tokens[key] && Array.isArray(meta.role_fast_withheld)
        && !meta.role_fast_withheld.includes(role) && !bindings?.[role]
        && (!old.fast_bind_ids?.roles?.[role] || (bindings && typeof bindings === 'object' && !Array.isArray(bindings))));
}
export const fastWarning = (saved, details) => ({ tone: 'warn', details, text: saved
    ? 'Settings saved. Fast could not be confirmed. Check the connection.'
    : 'Could not confirm Fast. Check the saved connection.' });
export function modelSaveFailure(id, error) {
    const comparison = error instanceof SettingsComparisonError, pending = Boolean(modelWritePending(id));
    return { ...modelSaveOutcome(!comparison && pending ? 'unknown' : 'refused', error?.message || String(error)),
        ...(comparison && { details: error.details, earlierUnknown: pending }) };
}

function fallbackLabel(settings) {
    return subscriptionSlotDefaults(settings.OUROBOROS_MODEL, '', { localMain: truthy(settings.USE_LOCAL_MAIN),
        localFallback: true, connections: apiConnections(settings, settings._meta?.setup_contract?.providerProfiles) })?.fallback || '';
}

function fallbackAfter(fresh, body) {
    const expected = { ...fresh, ...body };
    if (body[LOCAL_FALLBACK_ONLY_KEY]) {
        expected[FALLBACKS_KEY] = fallbackLabel(fresh);
    } else if (FALLBACKS_KEY in body || !truthy(expected.USE_LOCAL_FALLBACK)) {
        expected[LOCAL_FALLBACK_ONLY_KEY] = false;
        if (!(FALLBACKS_KEY in body) && fresh[LOCAL_FALLBACK_ONLY_KEY]) expected[FALLBACKS_KEY] = '';
    }
    return expected;
}

/** A Web search Source an installed skill offers (`plugin:<slug>`). It takes no model. */
export const isSkillSource = (source) => String(source ?? '').trim().startsWith('plugin:');
// Older clients could save surrounding whitespace. Keep the case of the slug and the spelling of built-in sources.
export const normalizeSearchSource = (source) => isSkillSource(source) ? String(source).trim() : String(source ?? '');

/** Compatibility of the whole submitted search selection, even when the built-in DeepSeek key is spelled as a blank. A
 *  skill source leaves any saved model unapplied, so nothing there can clash with it. */
export const searchSaveFits = (backend, model, keyChoice) => (!keyChoice || backend === 'deepseek')
    && (isSkillSource(backend) || searchChoiceFits(backend, model));

export const SEARCH_KEYS = [SEARCH_SOURCE, SEARCH_MODEL];

// Auto resolves on the server. Keep the connection and the conditions of the displayed leg together. A saved Fast that no
// available primary would send is offered as `spare`: only to clear, never on the source that stands in for it.
export function searchTierOffer(settings, data, backend, savedModel, tokens) {
    const leg = data?.legs?.[0], meta = settings?._meta;
    if (!Array.isArray(data?.legs) || data.error || !Array.isArray(meta?.role_fast_withheld)) return null;
    const saved = { tokens, withheld: meta.role_fast_withheld.includes('websearch'),
        tier: modelRoleMap(settings[MODEL_PROCESSING_PREFERENCES_KEY]).websearch || '' };
    const spare = saved.tier === 'fast' ? { ...saved, spare: true, id: String(data.primary || '').split('::')[0] } : null;
    if (!leg?.source || !leg.model || data.unapplied_model) return spare;
    const id = leg.source + (leg.connection && leg.connection !== 'default' ? '@' + leg.connection : '');
    const route = id + '::' + leg.model;
    if ('primary' in data ? data.primary !== route : savedModel && backend === 'auto' && (leg.model_source !== 'selection'
        || !Array.isArray(data.unavailable) || data.unavailable.some(item => item?.model_source !== 'provider_default'))) return spare;
    return { ...saved, id, fast: fastConnectionGuard(meta.connections, [route]) };
}

// Merge before asking for confirmation. A skill leaves the built-in model alone.
export function searchChanges(selected, was, priorModel, fresh) {
    const skill = isSkillSource(selected[SEARCH_SOURCE]);
    const prior = key => key === SEARCH_MODEL ? priorModel : was?.[key];
    const touched = SEARCH_KEYS.filter(key => !(skill && key === SEARCH_MODEL) && selected[key] !== prior(key));
    const theirs = SEARCH_KEYS.some(key => !touched.includes(key) && canon(key, prior(key)) !== canon(key, fresh[key]));
    const keyChoice = touched.includes(SEARCH_MODEL) && selected[SEARCH_SOURCE] === 'deepseek';
    const resulting = key => touched.includes(key) ? selected[key] : fresh[key];
    const clash = Boolean(touched.length && theirs && !searchSaveFits(resulting(SEARCH_SOURCE), resulting(SEARCH_MODEL), keyChoice));
    return { touched, clash };
}

export function writeSearch(id, body, fresh, { ask, onObserved, observer, current, tierPick, approval, clash, bound }) {
    const tierKey = MODEL_PROCESSING_PREFERENCES_KEY;
    const options = { ask, current, roleOptions: 'websearch', unless: SEARCH_KEYS, replyFirst: true };
    const held = (keys, tokens) => Object.fromEntries(keys.map(key => [key, tokens[key]]));
    if (approval.refused) return modelSaveOutcome('refused', approval.refused);
    if (tierPick) {
        if (tierPick.withheld !== fresh._meta?.role_fast_withheld?.includes('websearch')) return modelSaveOutcome('changed_elsewhere');
        const tiers = { ...modelRoleMap(fresh[tierKey]), websearch: tierPick.value };
        return writeModelKeys(id, { [tierKey]: tiers }, fresh, { ...options, onObserved, observer, chooseTier: true,
            ...(tierPick.value === 'fast' && { roleFast: 'websearch', fast: tierPick.fast }),
            held: held([...SEARCH_KEYS, tierKey], tierPick.tokens) });
    }
    if (clash) return modelSaveOutcome('changed_elsewhere');
    // Guard edits on the original read and the unedited peer on the comparison read. An unchanged
    // source's confirmation has no observer because its tokens may not move.
    const sent = Object.keys(body).filter(key => canon(key, body[key]) !== canon(key, fresh[key]));
    if (sent.length && fresh._meta?.role_fast_withheld) sent.push(tierKey);
    return writeModelKeys(id, body, fresh, { ...options, held: held(sent, bound),
        ...(!approval.resend && { onObserved, observer }), resend: approval.resend ? [SEARCH_SOURCE] : [],
        extra: approval.token ? { websearch_confirmation_token: approval.token } : null });
}

// A comparison, proving GET and display receipt use the same selection and its dependencies. Maps compare one role,
// except a retained tier whose fill was explicitly saved; fallback arrays are inseparable from the whole order.
function modelSelection(fresh, body, scope, guards, conditions, retiringTier, resets, fast, roleFast) {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY;
    const fallback = scope === 'fallback', search = scope === 'websearch';
    const role = !fallback && !search && fresh._meta?.setup_contract?.modelSlots?.find(slot => slot.slot === scope);
    const main = role && scope === 'main' && guards.includes(tiers);
    const expected = fallback ? fallbackAfter(fresh, body) : { ...fresh, ...body };
    const remoteConfirmation = conditions.ultrafast && !truthy(expected.USE_LOCAL_MAIN)
        && parseModelSource(expected.OUROBOROS_MODEL).source.startsWith('remote:');
    for (const { key, slot } of resets) {
        const map = modelRoleMap(expected[key]);
        delete map[slot];
        expected[key] = map;
    }
    const clearsBox = fallback && body.USE_LOCAL_FALLBACK === false && !Object.hasOwn(body, FALLBACKS_KEY);
    const mayRepropose = clearsBox && !fresh[LOCAL_FALLBACK_ONLY_KEY] && Boolean(fresh[FALLBACKS_KEY])
        && fresh[FALLBACKS_KEY] === fallbackLabel(fresh);
    const readChain = fallback && (Boolean(body[LOCAL_FALLBACK_ONLY_KEY]) || (clearsBox && (mayRepropose || fresh[LOCAL_FALLBACK_ONLY_KEY])));
    const same = (key, a, b) => {
        if (!scope || !MAP_KEYS.includes(key) || (retiringTier && key === tiers)) return sameModelKey(key, a[key], b[key]);
        return modelRoleMap(a[key])[scope] === modelRoleMap(b[key])[scope];
    };
    const binding = (read) => {
        if (main) return JSON.stringify([boundRoute(read, role), modelRoleMap(read[tiers]).main || '',
            conditions[CONNECTION_CONDITION] ? revisionIn(read, { model: read[role.settingKey], use_local: false }) : '']);
        return role && savedOptionBinding(read, role);
    };
    const matches = (read, other = expected) => {
        if (!read || (fast && !fast.matches(read))) return false;
        if (other === expected && roleFast && !fastConfirmed(read, roleFast, fresh)) return false;
        // A lost reply cannot be proved by the same declaration, or by a confirmation on a replacement engine.
        if (other === expected && remoteConfirmation && (read._meta?.main_ultrafast_withheld !== false
            || !read._meta.tokens?.[tiers] || read._meta.tokens[tiers] === conditions[tiers]
            || ['OUROBOROS_ENGINE_TRUST', 'OUROBOROS_ENGINE_CONNECTIONS'].some(key => read._meta.tokens[key] !== fresh._meta.tokens[key]))) return false;
        if (fallback) {
            if (other !== expected) return fallbackState(read) === fallbackState(other);
            // Clearing Local can replace an absent chain's proposal with none. A literal label keeps its chain token;
            // an empty read must show a moved token. Neither the label nor the checkbox supplies that provenance.
            if (mayRepropose) {
                const token = read._meta?.tokens?.[FALLBACKS_KEY], before = fresh._meta?.tokens?.[FALLBACKS_KEY];
                return Boolean(token && before) && fallbackState(read) === fallbackState(token === before
                    ? expected : { ...expected, [FALLBACKS_KEY]: '' });
            }
            // An absent chain follows the box with no marker, unlike a saved blank. Confirm the exact selection;
            // rebasing uses the observed marker (or its absence), never this expected spelling.
            const absent = body[LOCAL_FALLBACK_ONLY_KEY] && expected[FALLBACKS_KEY] && read[LOCAL_FALLBACK_ONLY_KEY] === undefined;
            return fallbackState(read) === fallbackState(absent ? { ...expected, [LOCAL_FALLBACK_ONLY_KEY]: false } : expected);
        }
        return binding(read) === binding(other)
            && (other !== expected || resets.every(({ key, slot }) => !modelRoleMap(read[key])[slot]))
            && (!search || [SEARCH_SOURCE, SEARCH_MODEL].every(key => same(key, read, other)))
            && Object.keys(body).every(key => same(key, read, other));
    };
    return { matches, readChain, remoteConfirmation, resetTiers: resets.filter(reset => reset.key === tiers).map(reset => reset.slot) };
}

function modelWriteProof(selection, wrote, equal, conditions, scope, fresh, chooseOptions) {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY;
    const stored = (read, key) => read._meta?.role_options_saved?.[key]?.includes(scope);
    const retained = fresh._meta?.retained_tier;
    const alreadyStoredTier = () => (!retained || retained.chosen?.includes(scope)) && stored(fresh, tiers)
        && sameModelKey(tiers, fresh[tiers], wrote[tiers]);
    const equalStill = (read, key, before) => Boolean(before && read._meta.tokens[key]) && (scope && scope !== 'fallback'
        && MAP_KEYS.includes(key) ? !stored(fresh, key) || stored(read, key) : read._meta.tokens[key] === before);
    return read => {
        const tokens = read?._meta?.tokens;
        if (!tokens || !selection.matches(read) || !Object.entries(equal).every(([key, token]) => equalStill(read, key, token))) return false;
        return Object.keys(wrote).every(key => {
            const guarded = key === LOCAL_FALLBACK_ONLY_KEY ? FALLBACKS_KEY : key;
            if (scope && MAP_KEYS.includes(key) && !stored(read, key)) return false; // a launch entry is not a saved choice
            return conditions[guarded] && tokens[guarded]
                && (tokens[guarded] !== conditions[guarded] || (key === tiers && scope && alreadyStoredTier())
                    || (chooseOptions.includes(key) && stored(fresh, key) && sameModelKey(key, fresh[key], wrote[key])));
        });
    };
}

/** Publish a coherent selection or wait for a full read. Never lend a new map token to earlier sibling entries. */
function projectModelWrite(view, changes, after, fresh, selection, wrote, guards, conditions, scope) {
    const current = view?._meta?.tokens || {};
    const tokens = { ...current }, values = {}, stored = { ...view?._meta?.role_options_saved };
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY;
    const needsRead = { needsRead: true };
    // An accepted full read with another relevant selection remains what the screen shows.
    if (after && !selection.matches(after) && !selection.matches(after, fresh)) return { newerChoice: true };
    // A withheld map can include other roles whose Fast the server just cleared.
    if (!changes || selection.readChain || selection.resetTiers.length) return needsRead;
    const slots = fresh._meta?.setup_contract?.modelSlots || [];
    const dependencies = slots.flatMap(slot => [slot.settingKey, `USE_LOCAL_${slot.slot.toUpperCase()}`]);
    const own = slots.find(slot => slot.slot === scope);
    const resulting = { ...fresh, ...wrote };
    // Unauthored Light and Fallbacks may change with Main's lane or key; a local fallback can take Main's model as
    // its label. The writer deliberately omits these proposals from the receipt. Leave their values and tokens to GET.
    if (scope === 'main' && own) {
        const before = fresh[own.settingKey], next = resulting[own.settingKey];
        const localLabel = truthy(fresh.USE_LOCAL_FALLBACK) && (truthy(fresh[LOCAL_FALLBACK_ONLY_KEY])
            || (fresh[FALLBACKS_KEY] && fresh[FALLBACKS_KEY] === fallbackLabel(fresh)));
        if (parseModelSource(before).source !== parseModelSource(next).source
            || truthy(fresh.USE_LOCAL_MAIN) !== truthy(resulting.USE_LOCAL_MAIN) || (localLabel && next !== before)) return needsRead;
    }
    const remote = read => optionScope(read, own).source.match(/^remote:[^:]+/)?.[0] || '';
    const mayChangeOtherOptions = () => dependencies.some(key => key in changes && !(key in wrote))
        || (own && scope !== 'fallback' && remote(fresh) !== remote(resulting));
    // Consent can install Safety's previous route or change inherited options in the same transaction.
    const affected = [...new Set([...Object.keys(wrote), ...[...guards, ...dependencies, ...MAP_KEYS].filter(key => key in changes)])];
    for (const key of affected) {
        const change = changes[key];
        if (!change?.token) { if (change) return needsRead; continue; }
        if (current[key] === change.token) continue;
        const bound = conditions[key] || fresh._meta?.tokens?.[key];
        if (!bound || current[key] !== bound || (key === tiers && view._meta?.retained_tier)) return needsRead;
        if (!conditions[key] && (!Object.hasOwn(change, 'old') || !sameModelKey(key, view[key], change.old))) return needsRead;
        if (Object.hasOwn(change, 'new')) values[key] = change.new;
        else if (change.withheld === 'structure' && scope && MAP_KEYS.includes(key) && key in wrote && !mayChangeOtherOptions()) {
            values[key] = { ...modelRoleMap(view[key]), [scope]: modelRoleMap(wrote[key])[scope] };
            stored[key] = [...new Set([...(stored[key] || []), scope])];
        } else return needsRead;
        tokens[key] = change.token;
    }
    // This chooser is only for an unauthored Main; a receipt for an explicit Main route ends it.
    const mainChoice = 'OUROBOROS_MODEL' in values ? { main_connection_choice: [] } : {};
    const projected = { ...view, ...values, _meta: { ...view?._meta, ...mainChoice, tokens, role_options_saved: stored } };
    if (!selection.matches(projected)) return needsRead;
    return Object.keys(values).length ? { projected } : {};
}

// The fallback chain token already covers its local-only marker, which is not a separate setting token.
const modelWriteGuards = (keys, unless) => [...new Set([...keys.filter(key => key !== LOCAL_FALLBACK_ONLY_KEY), ...unless,
    ...(keys.includes(LOCAL_FALLBACK_ONLY_KEY) ? [FALLBACKS_KEY] : [])])];

// A successful confirmation installs approval even when the Source has no change receipt. Settle it in the row writer.
WRITERS.webSearchApproval = async (...args) => {
    const outcome = await WRITERS.generic(...args);
    return outcome.state === 'unchanged' && outcome.code === 'no_changes' ? { ...outcome, state: 'saved', code: '' } : outcome;
};

/** Route and selected option entries travel in one write; unchanged sibling entries describe only the draft view.
 *  `resend` names keys written although unchanged, and `extra` adds request fields that are no settings. */
export async function writeModelKeys(id, body, fresh, { ask, unless = [], held = {}, fast, chooseTier = false, chooseOptions = [], resets = [], roleOptions = '', roleFast = '', replyFirst = false, onObserved, observer, current, resend = [], extra = null } = {}) {
    CODECS.modelKeys ??= modelKeysCodec;
    if (roleOptions === 'fallback') chooseOptions = MAP_KEYS.filter(key => Object.hasOwn(body, key));
    const chosen = (key) => chooseOptions.includes(key) || (chooseTier && key === MODEL_PROCESSING_PREFERENCES_KEY) || resend.includes(key);
    const keys = Object.keys(body), tokens = fresh._meta?.tokens || {};
    if (PROOF_KEYS.some(key => key in held && (!held[key] || held[key] !== tokens[key]))) return modelSaveOutcome('changed_elsewhere');
    const changed = keys.filter((key) => chosen(key) || !sameModelKey(key, body[key], fresh[key]));
    const equal = Object.fromEntries(keys.filter(key => !changed.includes(key)).map(key => [key, tokens[key]]));
    if (!changed.length) return modelWritePending(id) ? modelSaveOutcome('unknown')
        : { ...modelSaveOutcome('unchanged'), settled: body, token: equal };
    const scoped = roleOptions && changed.some((key) => MAP_KEYS.includes(key)) ? roleOptions : '';
    if (scoped && !fresh._meta?.role_options_saved) {
        return modelSaveOutcome('refused', 'This server cannot save the role on its own. Reload Settings before saving.');
    }
    const checked = roleOptions !== 'websearch' && changed.some((key) => SAFETY_MODEL_KEYS.includes(key)
        && ((roleOptions !== 'fallback' && chosen(key)) || !fallbackEntryOnly(key, body[key], fresh[key])));
    const reconfirming = resend.includes(SEARCH_SOURCE);
    const writer = reconfirming ? 'webSearchApproval' : checked ? 'checker' : 'generic';
    if (roleFast && !checked) extra = { ...extra, role_fast: roleFast };
    const guards = modelWriteGuards(keys, unless);
    const conditions = { ...Object.fromEntries(guards.filter(key => tokens[key]).map(key => [key, tokens[key]])), ...held };
    if (fast && !fast.matches(fresh)) {
        return modelSaveOutcome('refused', id === 'models:fallbacks'
            ? 'The API key changed or could not be verified. Check the connection before changing the list.'
            : 'The API key changed or could not be verified. Discard changes and check the connection.');
    }
    if (fast?.revision) conditions[CONNECTION_CONDITION] = fast.revision;
    if (guards.some(key => !conditions[key])) {
        return { ...modelSaveOutcome('refused', 'Could not verify the settings to save together. Reopen the page before saving.'), code: 'receipt_missing' };
    }
    const wrote = Object.fromEntries(changed.map(key => [key, body[key]]));
    const retained = chooseTier && Boolean(fresh._meta?.retained_tier);
    const selection = modelSelection(fresh, body, roleOptions, guards, conditions, retained, resets, fast, roleFast);
    const settle = (answer, read = answer.observedRead) => {
        const marker = answer.changes?.[LOCAL_FALLBACK_ONLY_KEY];
        const fallbackChoice = roleOptions === 'fallback' && answer.needsRead ? read => selection.matches(read)
            && (!marker || truthy(read[LOCAL_FALLBACK_ONLY_KEY]) === truthy(marker.new)) : undefined;
        const changes = answer.changes || {};
        const cleared = new Set(resets.filter(({ key, slot }) => read ? !modelRoleMap(read[key])[slot]
            : changes[key] && !(slot === 'safety' && changes.OUROBOROS_MODEL_SAFETY)).map(({ key }) => key));
        const sourceNote = cleared.size ? `Cleared ${[...(cleared.has(MODEL_ACCOUNTS_KEY) ? ['account'] : []),
            ...(cleared.has(MODEL_CONTEXT_KEY) ? ['manual window'] : []), ...(cleared.has(MODEL_PROCESSING_PREFERENCES_KEY) ? ['Fast'] : [])].join(' and ')} choices for the previous source.` : '';
        return { ...answer, wrote, settled: { ...body }, token: { ...equal, ...answer.token }, fallbackChoice, resetTiers: selection.resetTiers,
            // Another window can confirm the same remote destination while this Save's reply is missing.
            ...(selection.remoteConfirmation && answer.observed && { state: 'observed' }),
            ...(sourceNote && !answer.message && { message: sourceNote }) };
    };
    // For confirmation alone, a full read can settle the current choice when the selected skill is ready.
    // It cannot prove which confirmation made it ready; a moved Source token alone proves neither fact.
    const observedWrite = reconfirming ? (read) => sameModelKey(SEARCH_SOURCE, read[SEARCH_SOURCE], body[SEARCH_SOURCE])
        && Array.isArray(read.websearch_sources) && read.websearch_sources.some((item) => item?.status === 'ready'
            && sameModelKey(SEARCH_SOURCE, item.id, body[SEARCH_SOURCE]))
        : modelWriteProof(selection, wrote, equal, conditions, roleOptions, fresh, chooseOptions);
    const reread = extra?.fallback_from || roleFast || selection.remoteConfirmation || (roleOptions === 'main' && fresh._meta?.main_ultrafast_withheld)
        || (fresh._meta?.role_fast_withheld?.length && changed.includes(MODEL_PROCESSING_PREFERENCES_KEY));
    const outcome = await commitSetting({ id, keys: changed, receiptKeys: guards, writer,
        codec: 'modelKeys', control: { kind: 'custom' }, roleOptions: scoped, roleFast, replyFirst, observer, extra, processingRecovery: { current },
        observedWrite,
        writeProjection: (view, changes, after) => reread
            ? { needsRead: true } : projectModelWrite(view, changes, after, fresh, selection, wrote, guards, conditions, roleOptions),
        onObserved: onObserved && ((seen, read) => onObserved(settle(seen, read), read)) },
        changed.map(key => canon(key, body[key])), { ifUnchanged: conditions, ask, coalesce: false });
    // Even an unchanged map can have a new binding. Only the subsequent read can show it.
    if ((roleFast || selection.remoteConfirmation) && (landed(outcome) || outcome.code === 'no_changes') && !outcome.observedRead) {
        const proof = await readSettings({ acceptedOnly: true }).catch(() => null);
        const tierKey = MODEL_PROCESSING_PREFERENCES_KEY, opts = roleFast ? { proof, tierKey, beforeToken: tokens[tierKey] } : null;
        const nextConns = opts ? receiptConnectionRevisions(fresh._meta?.connections, outcome, opts) : fresh._meta?.connections;
        const verified = opts ? modelSelection(nextConns === fresh._meta?.connections ? fresh
            : { ...fresh, _meta: { ...fresh._meta, connections: nextConns } },
            body, roleOptions, guards, conditions, retained, resets, fast?.withReceipt(outcome, opts), roleFast) : selection;
        const installed = selection.remoteConfirmation && outcome.token?.[tierKey];
        if (!verified.matches(proof) || (installed && installed !== proof._meta.tokens[tierKey])) {
            const details = outcome.details || outcome.message;
            return { ...modelSaveOutcome('unknown'), tierWarning: roleFast ? fastWarning(landed(outcome), details)
                : { tone: 'warn', details, text: 'Ultrafast was not confirmed. Check the saved server and account before choosing again.' } };
        }
        // A binding alone can advance the tier token without a change receipt; a minted connection revision can also
        // advance the unchanged fallback chain token verified by this read.
        const tokenKeys = FALLBACKS_KEY in conditions ? [...new Set([...changed, FALLBACKS_KEY])] : changed;
        const token = { ...outcome.token, ...Object.fromEntries(tokenKeys.map(key => [key, proof._meta.tokens?.[key]])) };
        return settle({ ...outcome, ...(outcome.state === 'unchanged' && { state: 'saved', code: '' }),
            token, observedRead: proof, needsRead: false });
    }
    return landed(outcome) ? settle(outcome) : outcome;
}
// Each field of a role's form (`entry()`) beside the key that stores it, its route's first; where a document has the route.
export const ROUTE_FIELDS = [['value', (slot) => slot.settingKey], ['local', (slot) => `USE_LOCAL_${slot.slot.toUpperCase()}`], ['account', () => MODEL_ACCOUNTS_KEY]];
// `tier` is the tier the role shows: its own, or the kept old tier that fills it (model_roles `entry()`).
export const ENTRY_FIELDS = [...ROUTE_FIELDS, ['context', () => MODEL_CONTEXT_KEY], ['processing', () => MODEL_PROCESSING_PREFERENCES_KEY],
    ['tier', () => MODEL_PROCESSING_PREFERENCES_KEY]];
export const boundRoute = (settings, slot) => ({ value: String(settings[slot.settingKey] ?? ''),
    local: truthy(settings[`USE_LOCAL_${slot.slot.toUpperCase()}`]), account: String(modelRoleMap(settings[MODEL_ACCOUNTS_KEY])[slot.slot] || '') });

/** The effective source and route settings a window or account choice depends on. A model change on the same
 *  provider is fine on the comparison read; the tokens protect that read while the save is in flight. */
function optionScope(settings, slot) {
    const rows = modelRoleRows(settings, settings._meta?.setup_contract?.modelSlots || [slot]);
    const row = rows.find((entry) => entry.slot.slot === slot.slot);
    const target = row && modelRoleTarget(row, rows);
    const dependencies = [slot, ...rows.filter((entry) => row?.source === 'inherit' && (entry.slot.slot === 'main'
        || (slot.slot === 'safety' && entry.slot.slot === 'light'))).map((entry) => entry.slot)];
    return { source: row ? roleOptionSource(row, rows) : DEFAULT_API_PROVIDER,
        accountSource: target?.source || DEFAULT_API_PROVIDER, targetModel: target ? modelRoleValue(target) : '',
        targetAccount: row ? modelRoleOption(row, rows, 'account') : '',
        keys: dependencies.flatMap((role) => [role.settingKey, ...(role.settingsToggleId ? [ROUTE_FIELDS[1][1](role)] : [])]) };
}

function savedOptionBinding(settings, slot) {
    const { source, accountSource, targetModel, targetAccount } = optionScope(settings, slot);
    return JSON.stringify([boundRoute(settings, slot), source, accountSource, targetModel, targetAccount]);
}

/** Compare network routes as the writer does: without Local boxes, even when they changed the Light proposal on GET. */
function sourceOptionMoves({ routes, authored, connections }, body, slots) {
    const light = 'OUROBOROS_MODEL_LIGHT';
    const sources = changes => {
        const settings = { ...routes, ...changes };
        if (Array.isArray(authored) && !authored.includes(light) && !Object.hasOwn(changes, light)
            && subscriptionSlotDefaults(settings.OUROBOROS_MODEL, '', { connections })) settings[light] = '';
        const rows = modelRoleRows(settings, slots);
        return rows.map(row => modelRoleTarget(row, rows)?.source || DEFAULT_API_PROVIDER);
    };
    const before = sources({}), after = sources(body);
    return slots.filter((slot, i) => before[i] !== after[i]).map(({ slot }) => slot);
}

function roleOptionConditions(fresh, body, base, entry, routeEdited) {
    if (!routeEdited && !MAP_KEYS.some(key => key in body)) return {};
    const current = optionScope(fresh, entry.slot), proposed = optionScope({ ...fresh, ...body }, entry.slot);
    // A model on the same source is fine; the decision to choose a different source is the owner's, never a GET's.
    const scopeMoved = (field, entryField = field) => proposed[field] !== entry[entryField] || (routeEdited
        && current[field] !== base[entryField] && current[field] !== entry[entryField]);
    // Another window can already have installed this route and chosen Fast there. Our reset was for the old route.
    const staleReset = routeEdited && base.optionSource !== current.source && base.processing === 'fast'
        && !entry.processing && roleTiers(fresh)[entry.slot.slot] === 'fast';
    const moved = staleReset || scopeMoved('source', 'optionSource') || ((routeEdited || MODEL_ACCOUNTS_KEY in body) && scopeMoved('accountSource'));
    const sourceEdit = routeEdited && (base.optionSource !== entry.optionSource || current.source !== proposed.source
        || base.accountSource !== entry.accountSource || current.accountSource !== proposed.accountSource);
    return { moved, sourceEdit, targetModel: proposed.targetModel, keys: [...current.keys, ...proposed.keys, ...(sourceEdit ? MAP_KEYS : [])] };
}

/** Identity of the route shown by the form. Window, tier and the typed versus stored spelling of the same route are not a new form. */
export const roleFormRoute = row => JSON.stringify([row.slot.slot, row.source, modelRoleValue(row), row.account, Boolean(row.local)]);

/** Compare later typing to the fields this press saved, on its own receipt. The retained fill may move the visible
 *  tier without saving a tier choice; a subsequent explicit Default still compares to that visible tier. */
export function roleSaveBase(shown, entry, fresh, outcome, proof = null) {
    const { wrote = {}, settled = wrote, token, fallbackChoice, resetTiers = [] } = outcome;
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY, installed = token?.[tiers];
    const sent = Object.fromEntries(ENTRY_FIELDS.filter(([, keyOf]) => keyOf(entry.slot) in settled).map(([field]) => [field, entry[field]]));
    const route = ROUTE_FIELDS.slice(0, 2).map(([, keyOf]) => keyOf(entry.slot)).filter(key => Object.hasOwn(settled, key));
    return { asRead: { ...shown.asRead, ...sent, ...(route.length && { optionSource: entry.optionSource, accountSource: entry.accountSource }),
            ...(proof && entry.slot.slot === 'main' && { ultrafastWithheld: proof._meta?.main_ultrafast_withheld === true }),
            ...(installed && { tier: entry.tier }) },
        readRoute: { ...shown.readRoute, ...sent }, readFallbacks: fallbackChoice ? null : fallbackState(proof || fallbackAfter(fresh, wrote)), fallbackChoice,
        readRetained: proof ? Boolean(proof._meta?.retained_tier) : shown.readRetained, confirmedTier: tiers in settled && Boolean(installed),
        optionsRead: shown.optionsRead && { ...shown.optionsRead,
            ...(proof && { withheld: proof._meta?.role_fast_withheld, revisions: receiptConnectionRevisions(shown.optionsRead.revisions, outcome, { proof, tierKey: tiers, beforeToken: fresh._meta?.tokens?.[tiers] }) }),
            // A follower reset by this Save can have Fast again only after another pick.
            tiers: { ...shown.optionsRead.tiers, ...(installed && { [entry.slot.slot]: entry.processing }), ...Object.fromEntries(resetTiers.map(name => [name, ''])) },
            routes: { ...shown.optionsRead.routes, ...Object.fromEntries(route.map(key => [key, settled[key]])) },
            authored: Array.isArray(shown.optionsRead.authored) && entry.slot.settingKey in wrote
                ? [...new Set([...shown.optionsRead.authored, entry.slot.settingKey])] : shown.optionsRead.authored,
            maps: Object.fromEntries(SOURCE_OPTIONS.map(key => [key, {
                ...shown.optionsRead.maps[key], ...(key in settled && { [entry.slot.slot]: entry[MAP_FIELDS[key][0]] }),
            }])) },
        tokens: { ...shown.tokens, ...Object.fromEntries(Object.keys(wrote).map(key => [key, undefined])), ...token } };
}

/** Compare just the role's fields being written, not the other entries of the maps we carry from the fresh read. A read's
 *  tier map holds the fill of a kept old tier, so its entry is compared with the tier shown, never the role's own blank. */
function roleFieldsChangedElsewhere(fresh, body, base, entry, sourceEdit) {
    const read = { ...boundRoute(fresh, entry.slot), context: Number(modelRoleMap(fresh[MODEL_CONTEXT_KEY])[entry.slot.slot] || 0),
        tier: String(modelRoleMap(fresh[MODEL_PROCESSING_PREFERENCES_KEY])[entry.slot.slot] || '') };
    return ENTRY_FIELDS.some(([field, keyOf]) => {
        const key = keyOf(entry.slot);
        return field in read && (Object.hasOwn(body, key) || (sourceEdit && MAP_KEYS.includes(key)))
            && read[field] !== base[field] && read[field] !== entry[field];
    });
}

/** Main can re-propose unauthored Light and the chain. A displayed model is not proof of an independent slot. */
function proposedOptionRoles(fresh, slots) {
    const mayRepropose = key => !fresh._meta?.role_models_authored?.includes(key);
    const light = slots.find(slot => slot.slot === 'light')?.settingKey;
    const safety = slots.find(slot => slot.slot === 'safety')?.settingKey;
    return [...(light && mayRepropose(light) ? ['light', ...(!fresh[safety] ? ['safety'] : [])] : []),
        ...(mayRepropose(FALLBACKS_KEY) ? ['fallback'] : [])];
}

/** The single guarded payload for the draft as pressed. Fresh unrelated fields stay; only that draft defines its source. */
export function prepareRoleSave(fresh, shown, entry, { index, draft, ultrafastUnasked }) {
    const { asRead, readRoute, tokens, readRetained, fallbackChoice } = shown;
    const { slot } = entry.slot;
    const readFallbacks = fallbackChoice?.(fresh) ? fallbackState(fresh) : shown.readFallbacks;
    const mine = roleBody(fresh, entry, index, readFallbacks);
    if (!mine) return {};  // the fallback chain has already changed
    // Clearing Local may have removed the proposed entry while this form kept later typing. Compare a replacement to
    // the actual empty position, and never save options alone for the stale label still in the form.
    const vanished = slot === 'fallback' && asRead.value && !fallbackEntries(fresh)[index];
    if (vanished && entry.value === asRead.value && !entry.localLane) {
        return { moved: 'Not saved. This fallback is no longer in the list. Choose a model to save.' };
    }
    const previous = vanished ? { ...asRead, value: '', account: '', context: 0, processing: '', localLane: false } : asRead;
    const before = roleBody(fresh, { ...previous, local: readRoute.local }, index, readFallbacks);
    const body = Object.fromEntries(Object.entries(mine).filter(([key, value]) => !sameModelKey(key, value, before[key])));
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY;
    // A tier picked here, including Default, stops the old fill even when the map reads equal.
    if (entry.tierChosen && mine[tiers]) body[tiers] = mine[tiers];
    const name = slot === 'fallback' ? `fallback:${index}` : slot;
    const roleFast = entry.tierChosen && entry.processing === 'fast' ? name : '';
    const withheld = roles => (roles || []).filter(role => slot === 'fallback' ? role.startsWith('fallback:') : role === name).sort().join(',');
    if (withheld(shown.optionsRead?.withheld) !== withheld(fresh._meta?.role_fast_withheld)) {
        return { moved: 'Not saved. Fast changed on another device. Discard changes to see it.' };
    }
    if (slot === 'fallback') {
        if (FALLBACKS_KEY in body) for (const key of MAP_KEYS) if (key in mine) body[key] = mine[key];
        const guarded = Array.isArray(shown.optionsRead?.withheld) || Array.isArray(fresh._meta?.role_fast_withheld);
        const order = guarded && body[FALLBACKS_KEY] && !entry.localLane && fallbackEntries(fresh).map((_, i) => i);
        if (order && index === order.length) order.push(-1);
        return { body, unless: FALLBACK_KEYS, roleOptions: slot, roleFast,
            ...(order && { extra: { fallback_from: order } }),
            ...(guarded && (tiers in body || FALLBACKS_KEY in body || 'USE_LOCAL_FALLBACK' in body) && { held: fallbackConditions(tokens) }),
            fast: fallbackFastGuard(shown.optionsRead?.revisions, fresh, body, index) };
    }

    const routeKeys = ROUTE_FIELDS.map(([, keyOf]) => keyOf(entry.slot));
    const routeEdited = routeKeys.slice(0, 2).some(key => key in body);
    // A route edit cannot silently accept Fast selected by a second window on this connection.
    const guardFast = routeEdited && Array.isArray(fresh._meta?.role_fast_withheld);
    if (guardFast && (roleTiers(fresh)[slot] === 'fast') !== (shown.optionsRead?.tiers?.[slot] === 'fast')) {
        return { moved: 'Not saved. Fast changed on another device. Discard changes to see it.' };
    }
    const binds = slot === 'main' && [...routeKeys, tiers].some(key => key in body);
    const ultrafast = binds && entry.processing === 'ultrafast' && (entry.tierChosen || routeKeys.some(key => key in body));
    const freshTier = fresh._meta?.retained_tier;
    const kept = (readRetained || freshTier) && (entry.tierChosen || routeEdited);
    if (kept && fresh._meta?.tokens?.[tiers] !== tokens[tiers]) {
        return { moved: 'Not saved. Processing tiers changed on another device. Check them, then save again.' };
    }
    const chooseTier = entry.tierChosen;
    const option = roleOptionConditions(fresh, body, asRead, entry, routeEdited);
    if (option.moved) return { moved: 'Not saved. This role uses another source now. Discard changes to see it.' };
    // The editor starts a new network source with blank options. A nonblank choice there can equal the old value by
    // coincidence; send it as an explicit scoped choice regardless of that equality.
    const rebind = routeEdited && asRead.accountSource !== entry.accountSource;
    const slots = bindingSlots(fresh._meta?.setup_contract?.modelSlots || [entry.slot]);
    const currentOptions = roleOptionsRead(fresh, slots), { maps, authored } = currentOptions;
    const moved = routeEdited ? sourceOptionMoves(currentOptions, body, slots) : [];
    // Under Local Main an unsaved Light still follows Main's network source. Retyping its window is a choice too.
    const edited = key => key in body || (key === MODEL_CONTEXT_KEY && entry.windowChosen);
    const chooseOptions = SOURCE_OPTIONS.filter(key => modelRoleMap(mine[key])[slot] && ((moved.includes(slot) && edited(key))
        || (rebind && (entry.optionSource !== 'local' || key === MODEL_ACCOUNTS_KEY))));
    for (const key of chooseOptions) body[key] = mine[key];
    const proposed = slot === 'main' && moved.includes('main') ? proposedOptionRoles(fresh, slots) : [];
    const resets = SOURCE_OPTIONS.flatMap(key => moved.filter(name => maps[key][name] && !proposed.includes(name)
        && !(name === slot && key in body))
        .map(name => ({ key, slot: name, value: maps[key][name] })));
    const firstMoves = resets.length && shown.optionsRead ? sourceOptionMoves(shown.optionsRead, body, slots) : [];
    const staleProposal = SOURCE_OPTIONS.some(key => proposed.some(name => {
        const before = shown.optionsRead?.maps[key]?.[name], now = maps[key][name];
        if (![before, now].some(value => Array.isArray(value) ? value.some(Boolean) : Boolean(value))) return false;
        if (!Array.isArray(shown.optionsRead?.authored) || !Array.isArray(fresh._meta?.role_models_authored)) {
            return tokens[key] !== fresh._meta?.tokens?.[key];
        }
        return JSON.stringify(before) !== JSON.stringify(now)
            || Boolean(shown.optionsRead.saved?.[key]?.includes(name)) !== Boolean(fresh._meta?.role_options_saved?.[key]?.includes(name));
    }));
    if (staleProposal || resets.some(({ key, slot: name, value }) => shown.optionsRead
        ? !firstMoves.includes(name) || shown.optionsRead.maps[key]?.[name] !== value
        : tokens[key] !== fresh._meta?.tokens?.[key])) {
        return { moved: 'Not saved. An account or manual window this source change would clear was changed on another device. Discard changes to see it.' };
    }

    if (binds) {
        const now = boundRoute(fresh, entry.slot);
        if (ultrafast && entry.optionSource.startsWith('remote:') && routeKeys.some(key => !tokens[key] || tokens[key] !== fresh._meta?.tokens?.[key])) {
            return { moved: 'Not saved. Main changed on another device. Discard changes and confirm the current server and account.' };
        }
        const currentTier = modelRoleMap(fresh[tiers]).main || '';
        if (currentTier !== asRead.tier && currentTier !== entry.tier) {
            return { moved: `Not saved. Main's processing is ${tierWord(currentTier)} now, set on another device. Check it, then save again.` };
        }
        if (ROUTE_FIELDS.some(([field]) => (ultrafast && draft?.[field] !== entry[field])
            || (now[field] !== readRoute[field] && now[field] !== entry[field]))) {
            return { moved: 'Not saved. Main changed on another device. Check the current model and account, then save again.' };
        }
        if (ultrafast && entry.revision === null) {
            return { moved: 'Not saved. The key this model goes through could not be verified. Reopen the page, then save again.' };
        }
        if (ultrafast && entry.revision && revisionIn(fresh, { model: entry.value, use_local: false }) !== entry.revision) {
            return { moved: 'Not saved. The key this model goes through changed on another device. Its tiers are read again: check them, then save again.' };
        }
        if (ultrafast && (draft.processing !== entry.processing || draft.tierBinding !== entry.tierBinding || ultrafastUnasked())) {
            return { moved: 'Not saved. Main changed after confirmation. Check the current model and account, then choose its tier again.' };
        }
    }
    if (roleFieldsChangedElsewhere(fresh, body, { ...asRead, ...readRoute }, entry, option.sourceEdit)) {
        return { moved: 'Not saved. It changed on another device. Discard changes to see it.' };
    }
    const networkMove = rebind || moved.length > 0;
    const dependentRoutes = networkMove ? slots.filter(follower => slot === 'main' ? FOLLOW_ROLES.has(follower.slot)
        : slot === 'light' && follower.slot === 'safety').map(follower => follower.settingKey) : [];
    // The writer can clear an empty follower's own Fast, even from the launch map. Guard the lane as well as the model.
    if (option.sourceEdit && (slot === 'main' || slot === 'light')) {
        for (const follower of slots) {
            const name = follower.slot;
            if (!(slot === 'main' ? FOLLOW_ROLES.has(name) : name === 'safety') || currentOptions.tiers[name] !== 'fast') continue;
            const current = optionScope(fresh, follower);
            dependentRoutes.push(...current.keys, tiers);
            if (current.source === optionScope({ ...fresh, ...body }, follower).source) continue;
            if (shown.optionsRead?.tiers?.[name] !== 'fast'
                || Boolean(shown.optionsRead.withheld?.includes(name)) !== Boolean(currentOptions.withheld?.includes(name))
                || current.source !== optionScope({ ...fresh, ...shown.optionsRead.routes }, follower).source) {
                return { moved: 'Not saved. Another device changed a Fast setting this would reset. Discard changes to see it.' };
            }
            resets.push({ key: tiers, slot: name, value: 'fast' });
        }
    }
    const proposalMain = routeEdited && slot === 'light' && Array.isArray(authored) && !authored.includes(entry.slot.settingKey)
        ? ['OUROBOROS_MODEL'] : [];
    const unless = [...(option.keys || []), ...(networkMove ? SOURCE_OPTIONS : []), ...dependentRoutes, ...proposalMain,
        ...(proposed.includes('fallback') ? [FALLBACKS_KEY] : []),
        ...(binds ? [...routeKeys, tiers] : kept || chooseTier || guardFast ? [tiers] : [])];
    const held = ultrafast ? { ultrafast: entry.tierBinding, ...(entry.revision && { [CONNECTION_CONDITION]: entry.revision }) } : {};
    if (tiers in body || ultrafast || (binds && asRead.processing === 'ultrafast') || (guardFast && asRead.processing === 'fast')
        || resets.some(reset => reset.key === tiers)
        || proposed.some(name => [shown.optionsRead?.tiers?.[name], currentOptions.tiers[name]].flat().includes('fast'))) held[tiers] = tokens[tiers];
    const fast = entry.processing === 'fast' && entry.optionSource !== 'local' && (routeEdited || tiers in body)
        ? fastConnectionGuard(shown.optionsRead?.revisions, [option.targetModel]) : undefined;
    // An ordinary route pick needs no second GET when the full read still supports every condition of that press.
    const keys = Object.keys(body);
    const route = routeKeys.slice(0, 2), guards = modelWriteGuards(keys, unless);
    const direct = !ultrafast && keys.length > 0 && keys.every(key => route.includes(key))
        && (slot === 'main' || slot === 'consciousness' || guards.every(key => route.includes(key)))
        && guards.every(key => tokens[key] && tokens[key] === fresh._meta?.tokens?.[key]);
    return { body, unless, held, fast, chooseTier, chooseOptions, resets, roleOptions: slot, roleFast, ultrafast, direct };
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
