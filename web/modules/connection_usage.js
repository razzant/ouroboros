// Which saved routes name each API key: a pure read over the settings document, which the key
// editors in settings_connections.js draw (and re-export) as their rows' "used by" words.
import { parseModelSource } from './route_editor_primitives.js';
import { rowById } from './settings_rows.js';

const VIDEO_CHOICES = ['OUROBOROS_VIDEO_ANALYSIS_MODEL', 'OUROBOROS_VIDEO_GENERATION_MODEL'].map(rowById);

/**
 * Which saved roles, video choices and Agents rows name each API source (`kind` or `kind@name`):
 * roles and video choices by name, then Agents rows as a count ("3 agents"). A blank names no key.
 */
export function connectionUsage(settings = {}, slots = []) {
    const used = new Map();
    const subagents = new Map();
    const sourceOf = (value) => {
        const raw = String(value || '').trim();
        const { source } = parseModelSource(raw);
        return raw && !/^(subscription|remote):/.test(source) ? source : '';  // a remote engine's route names no key
    };
    const note = (value, label) => {
        const source = sourceOf(value);
        if (!source) return;
        if (!used.has(source)) used.set(source, []);
        used.get(source).push(label);
    };
    for (const slot of slots || []) {
        const value = settings?.[slot.settingKey];
        if (slot.slot !== 'fallback') { note(value, String(slot.label || slot.slot || '').replace(/ Model$/, '')); continue; }
        String(value || '').split(',').map((entry) => entry.trim()).filter(Boolean)
            .forEach((entry, index) => note(entry, `Fallback ${index + 1}`));
    }
    for (const { id, name } of VIDEO_CHOICES) note(settings?.[id], name);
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
