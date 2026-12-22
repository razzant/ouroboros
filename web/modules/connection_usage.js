// Which saved roles and Agents rows name each API key: a pure read over the settings document, which the key
// editors in settings_connections.js draw (and re-export) as their rows' "used by" words.
import { isSubscriptionSource, parseModelSource } from './route_editor_primitives.js';
import { truthy } from './settings_controls.js';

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
        const useLocal = slot.settingsToggleId ? truthy(settings?.[`USE_LOCAL_${slot.slot.toUpperCase()}`]) : undefined;
        if (slot.slot !== 'fallback') { note(value, String(slot.label || slot.slot || '').replace(/ Model$/, ''), useLocal); continue; }
        String(value || '').split(',').map((entry) => entry.trim()).filter(Boolean)
            .forEach((entry, index) => note(entry, `Fallback ${index + 1}`, useLocal));
    }
    note(settings?.OUROBOROS_MAIN_CHAT_MODEL, 'Main chat');
    note(settings?.OUROBOROS_MODEL_SAFETY_RECHECK, 'Second check');
    let roster = settings?.OUROBOROS_SUBAGENTS;
    if (typeof roster === 'string') {
        try { roster = JSON.parse(roster); } catch { roster = null; }
    }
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
