// Which saved roles and Agents rows name each API key: a pure read over the settings document, which the key
// editors in settings_connections.js draw (and re-export) as their rows' "used by" words.
import { isSubscriptionSource, parseModelSource } from './route_editor_primitives.js';
import { truthy } from './settings_controls.js';

const slotLocal = (settings, slot) => slot.settingsToggleId ? truthy(settings?.[`USE_LOCAL_${slot.slot.toUpperCase()}`]) : undefined;

function readRoster(raw) {
    if (typeof raw !== 'string') return raw;
    try { return JSON.parse(raw); } catch { return null; }
}

// Only invalidate an editor's model-less Test when its key's applicable saved choices move. The server still
// chooses and reports the actual model (llm_probe.profile_test_model); this is a comparison, not a Test request.
export function connectionTestChoices(settings, id) {
    const models = new Set();
    const note = (value, local) => {
        const raw = String(value || '').trim();
        if (local ?? raw.endsWith(' (local)')) return;
        const { source, model, valid } = parseModelSource(raw);
        if (valid !== false && source === id && model) models.add(model);
    };
    for (const slot of settings?._meta?.setup_contract?.modelSlots || []) {
        const local = slotLocal(settings, slot), value = settings[slot.settingKey];
        if (slot.slot === 'fallback') {
            for (const chain of [value, settings.OUROBOROS_MODEL_FALLBACK]) String(chain || '').split(',').forEach((each) => note(each, local));
        } else if (slot.slot !== 'websearch' && slot.slot !== 'deep_review') note(value, local);
    }
    note(settings?.OUROBOROS_MAIN_CHAT_MODEL);
    note(settings?.OUROBOROS_MODEL_SAFETY_RECHECK);
    // A proposed Agents roster is not in effect until saved. The legacy resolver can already supply choices.
    const raw = settings?.OUROBOROS_SUBAGENTS, draft = settings?._meta?.available_subagents;
    const roster = readRoster((raw == null || raw === '') && draft?.source === 'legacy_migrated' ? draft.candidate : raw);
    for (const row of Array.isArray(roster?.items) ? roster.items : []) {
        if (row?.enabled !== false && row?.route?.kind === 'api_model' && (roster.enabled || row.review_eligible)) note(row.route.target_id);
    }
    return JSON.stringify([...models].sort());
}

/**
 * Which saved roles and Agents rows name each API source (`kind` or `kind@name`), in the owner's words:
 * the roles by name ("Main", "Fallback 2"), then the Agents rows as a count ("3 agents"). A role left
 * empty uses another role and names nothing itself.
 */
export function connectionUsage(settings = {}, slots = []) {
    const used = new Map();
    const subagents = new Map();
    const sourceOf = (value, useLocal) => {
        const raw = String(value || '').trim();
        if (!raw || (useLocal ?? raw.endsWith(' (local)'))) return '';
        const { source } = parseModelSource(raw);
        return isSubscriptionSource(source) ? '' : source;
    };
    const note = (value, label, useLocal) => {
        const source = sourceOf(value, useLocal);
        if (!source) return;
        if (!used.has(source)) used.set(source, []);
        used.get(source).push(label);
    };
    for (const slot of slots || []) {
        const value = settings?.[slot.settingKey];
        // Settings model slots with a Local box carry their lane separately; boxless routes read the suffix.
        const useLocal = slotLocal(settings, slot);
        if (slot.slot !== 'fallback') { note(value, String(slot.label || slot.slot || '').replace(/ Model$/, ''), useLocal); continue; }
        String(value || '').split(',').map((entry) => entry.trim()).filter(Boolean)
            .forEach((entry, index) => note(entry, `Fallback ${index + 1}`, useLocal));
    }
    note(settings?.OUROBOROS_MAIN_CHAT_MODEL, 'Main chat');
    note(settings?.OUROBOROS_MODEL_SAFETY_RECHECK, 'Second check');
    const roster = readRoster(settings?.OUROBOROS_SUBAGENTS);
    for (const row of Array.isArray(roster?.items) ? roster.items : []) {
        const source = row?.route?.kind === 'agent_session' ? '' : sourceOf(row?.route?.target_id);
        if (source) subagents.set(source, (subagents.get(source) || 0) + 1);
    }
    for (const [source, count] of subagents) {
        if (!used.has(source)) used.set(source, []);
        used.get(source).push(`${count} agent${count === 1 ? '' : 's'}`);
    }
    return used;
}
