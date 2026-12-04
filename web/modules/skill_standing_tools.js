// Per-skill "Schemas from task start" control, backed by the install-wide OUROBOROS_STANDING_TOOLS setting.
// Writes exclusively through settings_controls.js (commitSetting) so the one-writer invariant holds.
import { commitSetting, readSettings } from './settings_controls.js';
import { rowById } from './settings_rows.js';

export function parseStandingTools(raw) {
    if (Array.isArray(raw)) return raw.map((item) => String(item || '').trim()).filter(Boolean);
    const text = String(raw || '').trim();
    if (!text) return [];
    if (text.startsWith('[')) {
        try {
            const parsed = JSON.parse(text);
            if (Array.isArray(parsed)) return parsed.map((item) => String(item || '').trim()).filter(Boolean);
        } catch {
            // Fall through to comma-separated parsing.
        }
    }
    const seen = new Set();
    const out = [];
    for (const part of text.split(/[,\n]+/)) {
        const name = part.trim();
        if (name && !seen.has(name)) {
            seen.add(name);
            out.push(name);
        }
    }
    return out;
}

export async function readStandingSkills() {
    try {
        const doc = await readSettings();
        return new Set(parseStandingTools(doc?.OUROBOROS_STANDING_TOOLS));
    } catch {
        return null;
    }
}

export async function toggleSkillStanding(skillName, wantsStanding) {
    const name = String(skillName || '').trim();
    if (!name) return { ok: false, set: null };
    const doc = await readSettings();
    const current = parseStandingTools(doc?.OUROBOROS_STANDING_TOOLS);
    const next = wantsStanding
        ? (current.includes(name) ? current : [...current, name])
        : current.filter((item) => item !== name);
    const row = rowById('OUROBOROS_STANDING_TOOLS');
    const token = doc?._meta?.tokens?.OUROBOROS_STANDING_TOOLS || '';
    const outcome = await commitSetting(row, next.join(', '), token ? { ifUnchanged: token } : {});
    if (outcome?.state === 'saved' || outcome?.state === 'unchanged') {
        return { ok: true, set: new Set(next) };
    }
    throw new Error(outcome?.error || 'Could not save standing tools setting.');
}

export async function handleStandingToggle(target, { onSaved, showToast } = {}) {
    const name = target?.dataset?.skill;
    if (!name) return;
    const wantsStanding = Boolean(target.checked);
    target.disabled = true;
    target.dataset.skillPending = 'true';
    try {
        const res = await toggleSkillStanding(name, wantsStanding);
        target.setAttribute('aria-checked', wantsStanding ? 'true' : 'false');
        if (res?.set && typeof onSaved === 'function') onSaved(res.set);
        if (typeof showToast === 'function') {
            showToast(`${name}: ${wantsStanding ? 'schemas loaded from task start (Low/Max, next task)' : 'schemas on demand via call_tool (next task)'}`, 'ok');
        }
    } catch (err) {
        target.checked = !wantsStanding;
        target.setAttribute('aria-checked', (!wantsStanding).toString());
        if (typeof showToast === 'function') showToast(`${name}: ${err?.message || err}`, 'danger');
    } finally {
        delete target.dataset.skillPending;
        target.disabled = false;
    }
}
