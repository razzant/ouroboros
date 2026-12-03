// Decode saved role values, resolve inherited assignments and build patches for a role's Save.
import { DEFAULT_API_PROVIDER, PROCESSING_PREFERENCE_KEY, MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, composeModelSource, parseModelSource } from './route_editor_primitives.js';

/** Role facts for a read-only summary of the current draft, including when the Models editor has not mounted. */
export function resolveModelRoleAssignments(settings, slots, localSlot) {
    const rows = modelRoleRows(settings, slots);
    return rows.map((row) => {
        const target = modelRoleTarget(row, rows);
        const { source = DEFAULT_API_PROVIDER, model = '' } = target || {};
        const local = modelRoleLocal(row, rows, localSlot, target);
        return { slot: row.slot.slot, source, model, local, inherits: row.source === 'inherit' ? inheritTargetOf(row.slot) : '',
            account: !local && source.startsWith('subscription:') ? modelRoleOption(row, rows, 'account') : '',
            context: Number(modelRoleOption(row, rows, 'context') || 0), processing: row.processing_preference,
            inheritedProcessing: modelRoleOption(row, rows, 'processing_preference') || settings[PROCESSING_PREFERENCE_KEY] || '' };
    });
}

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

// An empty role follows Main except Safety, which follows Light first. The contract can name its own target.
export const inheritTargetOf = (slot) => String(slot?.inherits || (slot?.slot === 'safety' ? 'light' : 'main'));

/** An empty Safety Supervisor's option as the runtime reads it (model_slots.model_role_option): from Safety, Light and
 *  Main in turn the first one stated, the chain ending at the first role whose model is set (`set`). */
export function safetyChain(entries, valueOf) {
    for (const slot of ['safety', 'light', 'main']) {
        const entry = entries.find((each) => each.slot === slot);
        if (!entry) continue;
        const value = valueOf(entry);
        if (value) return value;
        if (entry.set || slot === 'main') return '';
    }
    return '';
}

export const modelRoleValue = (row) => row.routeValue || composeModelSource(row.source, row.model);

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

// An empty Safety Supervisor inherits its route's authored options, per model_slots.model_role_option.
export function modelRoleOption(row, rows, field) {
    if (row.slot.slot !== 'safety' || row[field]) return row[field];
    return safetyChain(rows.map((entry) => ({ slot: entry.slot.slot, set: entry.source !== 'inherit' && Boolean(entry.model),
        value: entry[field] })), (entry) => entry.value);
}

// Unlike chat slots, Vision and the Safety checker's model accept a labelled route at their input boundary.
export const usesLocalSuffix = (slot, value) => (slot === 'vision' || slot === 'safety')
    && / \(local\)$/.test(String(value || '').trim());

// An empty role follows Main's lane or its own local box; Safety follows Light's lane, box included.
export function modelRoleLocal(row, rows, localSlot, target) {
    if (target?.source === 'local' || usesLocalSuffix(row.slot.slot, target && modelRoleValue(target))) return true;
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

/** The keys that hold `list` as the fallbacks: the order, and the fallback entry of each per-role map that has one. */
export function fallbackBody(fresh, list) {
    const body = { [FALLBACKS_KEY]: list.map((entry) => entry.value).join(', ') };
    for (const key of MAP_KEYS) {
        const map = modelRoleMap(fresh[key]);
        const values = list.map((entry) => entry[MAP_FIELDS[key][0]] || MAP_FIELDS[key][1]);
        if (values.some(Boolean) || 'fallback' in map) body[key] = { ...map, fallback: values };
    }
    return body;
}

/** One role's keys with its form's values (`entry`: the editor's), every other role's entry as the read `fresh` has
 *  it. A fallback is the one at `index`; null when the fallbacks are no longer the ones the form was read from. */
export function roleBody(fresh, entry, index = 0, readFallbacks = '') {
    const slot = entry.slot.slot;
    const body = entry.slot.settingsToggleId ? { [`USE_LOCAL_${slot.toUpperCase()}`]: entry.local } : {};
    if (slot === 'fallback') {
        const list = fallbackEntries(fresh);
        if (index > list.length || list.map((item) => item.value).join(',') !== readFallbacks) return null;
        list[index] = entry;
        return { ...body, ...fallbackBody(fresh, list) };
    }
    body[entry.slot.settingKey] = entry.value;
    for (const key of MAP_KEYS) {
        const map = modelRoleMap(fresh[key]);
        const value = entry[MAP_FIELDS[key][0]] || MAP_FIELDS[key][1];
        if (value || slot in map) body[key] = { ...map, [slot]: value };
    }
    return body;
}
