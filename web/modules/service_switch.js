/** One press for a whole service (docs/DESIGN.md §10 "A section with pages"): its parts are turned by the switches they already
 *  have, one write at a time. Off: its MCP servers in one write of their list, then its skills, for a server whose skill is off
 *  reads as broken. On, and Undo of an Off: its skills first. A part that is there already is left alone, one whose switch does
 *  not move (`lock`) too, and the first refusal stops the walk: what was done stays done. */
import { apiClient } from './api_client.js';
import { getContributions } from './contributions.js';
import { fmt, tx } from './i18n.js';
import { canonicalServerId, serverIdentity, settingFlagOn } from './mcp_header_fields.js';
import { landed, readSettings, settingsSnapshot, writeEntry } from './settings_controls.js';
import { onSkillsRead, readSkills } from './settings_extension_forms.js';

const KEY = 'MCP_SERVERS';
const ENDS = new Set(['succeeded', 'failed', 'cancelled']);
const sameId = (id) => (entry) => canonicalServerId(serverIdentity(entry)) === id;

/** The parts a turn to `on` would move. */
export const partsToTurn = (parts, on) => parts.filter((part) => part.on !== on && !part.lock);

// `shown` is the revision of the saved list the parts were drawn from. A list that changed since, or one where an ID names no
// entry or several, is not written: which server the press meant is then for the owner to see first.
async function turnServers(parts, on, shown) {
    let moved = false;
    const outcome = await writeEntry(KEY, null, null, { edit(saved, fresh) {
        const found = parts.map(({ id }) => saved.filter(sameId(id)));
        moved = Boolean(shown && fresh._meta?.tokens?.[KEY] !== shown) || found.some((entries) => entries.length !== 1);
        const turned = moved ? [] : found.flat().filter((entry) => settingFlagOn(entry.enabled) !== on);
        return turned.length ? saved.map((entry) => (turned.includes(entry) ? { ...entry, enabled: on } : entry)) : saved;
    } });
    if (moved || outcome.state === 'changed_elsewhere') throw new Error(tx('The saved servers changed elsewhere. Here they are as they stand now.'));
    if (outcome.state === 'saved_then_failed') return outcome.message;
    if (landed(outcome) || outcome.code === 'no_changes') return '';
    if (outcome.state === 'unknown') {  // the reply was lost: the list itself says whether the write landed
        await readSettings().catch(() => null);
        const now = settingsSnapshot()?.[KEY];
        if (Array.isArray(now) && parts.every(({ id }) => settingFlagOn(now.find(sameId(id))?.enabled) === on)) return '';
    }
    throw new Error(outcome.message || tx('Not confirmed yet'));
}

/** The end of one queued skill job: its row of the queue, null once the queue no longer lists it. Asked again only when a
 *  lifecycle job ended or the installed skills were read, never by a clock. */
async function jobEnds(id) {
    let wake = () => {};
    const offs = [getContributions().onLifecycle(() => wake()), onSkillsRead(() => wake())];
    try {
        for (;;) {
            const heard = new Promise((resolve) => { wake = resolve; });
            const queue = await apiClient.skillLifecycleQueue().catch(() => null);
            const job = [...(queue?.events || []), queue?.active].filter((each) => each?.id === id).at(-1);
            if (queue && (!job || ENDS.has(job.status))) return job || null;
            await heard;
        }
    } finally { offs.forEach((off) => off?.()); }
}

async function turnSkill(part, on, { turn, ask, tell }) {
    const told = [];
    const result = await turn(part.name, on, { ask, say: (words, tone) => { if (tone !== 'ok' && tone !== 'muted') told.push(words); } });
    if (!result?.pending) return told.at(-1) || '';
    tell(String(result.message || ''));
    // A queued answer is no switch yet: its job ends first, and the listing read after it says where the switch stands.
    const job = await jobEnds(result.job_id), listed = (await readSkills())?.skills?.find((skill) => skill.name === part.name);
    if ((listed?.enabled === true) !== on) throw new Error(job?.error || tx('It did not finish.'));
    return '';
}

/**
 * Turn `parts` to `on`. `revision()` names the saved server list they were drawn from, `turn` is the skills' own switch
 * (skills.js), `ask` its question bound to the page of the press, and `tell(words)` hears what a queued job says of itself.
 * Answers `{ done, warning, failed }`: the parts that stand at `on` now, a warning the host gave with a turn that was made, and
 * the refusal that stopped the walk, `{ part, words }`, with `words` empty where the owner cancelled.
 */
export async function turnParts(parts, on, { revision = () => '', turn, ask, tell = () => {} }) {
    const moving = partsToTurn(parts, on), servers = moving.filter((part) => part.kind === 'server');
    const skills = moving.filter((part) => part.kind === 'skill').map((part) => [part]), done = [];
    let warning = '';
    for (const step of (on ? [...skills, servers] : [servers, ...skills])) {
        if (!step.length) continue;
        const [part] = step;
        tell('');
        try {
            warning = (part.kind === 'server' ? await turnServers(step, on, revision()) : await turnSkill(part, on, { turn, ask, tell })) || warning;
        } catch (error) {
            return { done, warning, failed: { part, words: error.cancelled ? '' : String(error.message || error) } };
        }
        done.push(...step);
    }
    return { done, warning, failed: null };
}

/** What of a service stays as it is because its switch does not move, in one sentence each: `{part} stays on: {why}`. */
export const partsHeld = (parts, on) => parts.filter((part) => part.on !== on && part.lock).map((part) => fmt(on ? '{part} stays off: {why}' : '{part} stays on: {why}', {
    part: part.title || part.name || part.id, why: { own: part.lock === 'shared' ? 'several saved servers use its ID.' : part.lock } }));
