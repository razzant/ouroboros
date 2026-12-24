// Per-skill "Schemas from task start" control, backed by the install-wide OUROBOROS_STANDING_TOOLS setting.
// Writes exclusively through settings_controls.js (commitSetting) so the one-writer invariant holds.
import { commitSetting, landed, outcomeLine, readSettings } from './settings_controls.js';
import { fmt } from './i18n.js';
import { quotingWords } from './skill_presentation.js';
import { rowById } from './settings_rows.js';

let _writeChain = Promise.resolve();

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

function _enqueueStandingWrite(fn) {
    const next = _writeChain.then(fn, fn);
    _writeChain = next.catch(() => {});
    return next;
}

export function toggleSkillStanding(skillName, wantsStanding, { pinToken = '', nameCollides = false } = {}) {
    const name = String(skillName || '').trim();
    const token = String(pinToken || '').trim() || name;
    if (!name) return Promise.resolve({ ok: false, set: null, outcome: null });
    return _enqueueStandingWrite(async () => {
        const doc = await readSettings();
        const current = parseStandingTools(doc?.OUROBOROS_STANDING_TOOLS);
        // Never remove a bare skill name that collides with a built-in tool or reserved namespace:
        // that bare entry belongs to the owner's built-in pin, not this skill.
        const aliases = new Set(nameCollides ? [token] : [token, name].filter(Boolean));
        const without = current.filter((item) => !aliases.has(item));
        const next = wantsStanding ? [...without, token] : without;
        const row = rowById('OUROBOROS_STANDING_TOOLS');
        const readToken = doc?._meta?.tokens?.OUROBOROS_STANDING_TOOLS || '';
        const outcome = await commitSetting(row, next.join(', '), readToken ? { ifUnchanged: readToken } : {});
        const saved = landed(outcome) || outcome?.state === 'unchanged';
        const line = outcomeLine(row, outcome);
        if (saved) {
            return { ok: true, set: new Set(next), outcome, line };
        }
        const message = line?.text || outcome?.message || 'Could not save standing tools setting.';
        const err = new Error(message);
        err.outcome = outcome;
        err.line = line;
        throw err;
    });
}

export function applyStandingSnapshot(snapshot, { name, wantsStanding }) {
    const rows = Array.isArray(snapshot?.rawSkills) ? snapshot.rawSkills
        : Array.isArray(snapshot?.skills) ? snapshot.skills : [];
    for (const row of rows) {
        if (row.name === name) row.schemas_at_start = wantsStanding;
    }
}

export async function handleStandingToggle(target, { onSaved, onConflict, showToast } = {}) {
    const name = target?.dataset?.skill;
    if (!name) return;
    const pinToken = target?.dataset?.standingToken || '';
    const nameCollides = target?.dataset?.standingCollides === 'true';
    const wantsStanding = Boolean(target.checked);
    target.disabled = true;
    target.setAttribute('aria-busy', 'true');
    target.dataset.skillPending = 'true';
    let res = null;
    let failed = null;
    try {
        res = await toggleSkillStanding(name, wantsStanding, { pinToken, nameCollides });
        target.setAttribute('aria-checked', wantsStanding ? 'true' : 'false');
    } catch (err) {
        failed = err;
        target.checked = !wantsStanding;
        target.setAttribute('aria-checked', (!wantsStanding).toString());
    } finally {
        delete target.dataset.skillPending;
        target.removeAttribute('aria-busy');
        target.disabled = false;
    }
    if (res?.ok) {
        if (typeof onSaved === 'function') onSaved({ name, pinToken: pinToken || name, wantsStanding, set: res.set });
        if (typeof showToast === 'function') {
            if (res.outcome?.state === 'saved_then_failed' && res.line?.text) {
                showToast(fmt('{name}: {outcome}', { name, outcome: quotingWords(res.line.text, res.outcome.message) }), 'warn');
            } else {
                showToast(fmt(wantsStanding ? '{name}: schemas loaded from task start (Low/Max, next task)' : '{name}: schemas on demand via call_tool (next task)', { name }), 'ok');
            }
        }
        return;
    }
    if (failed) {
        const tone = failed.outcome?.state === 'changed_elsewhere' ? 'warn' : 'danger';
        if (typeof showToast === 'function') showToast(fmt('{name}: {error}', { name, error: quotingWords(failed.message, failed.outcome ? failed.outcome.message : failed.message) }), tone);
        if (failed.outcome?.state === 'changed_elsewhere' && typeof onConflict === 'function') onConflict();
    }
}
