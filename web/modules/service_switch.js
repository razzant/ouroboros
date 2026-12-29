/** One press for a whole service (docs/DESIGN.md §10 "A section with pages"): its parts are turned by the switches they already
 *  have, one write at a time. Off: its MCP servers in one write of their list, then its skills, for a server whose skill is off
 *  reads as broken. On, and Undo of an Off: its skills first. A part that is there already is left alone, one whose switch does
 *  not move (`lock`, `busy`) too, and the first refusal stops the walk: what was done stays done.
 *
 *  A press means what stood on the screen: a step names the revision it was pressed on, and where something else stands by then,
 *  nothing is turned (`moved`); a skill's Off alone names none, for it starts nothing. A part is turned when the host shows it
 *  so, never because an answer was not a refusal. */
import { apiClient } from './api_client.js';
import { getContributions } from './contributions.js';
import { fmt, tx } from './i18n.js';
import { canonicalServerId, serverIdentity, settingFlagOn } from './mcp_header_fields.js';
import { landed, readSettings, settingsSnapshot, writeEntry } from './settings_controls.js';

const KEY = 'MCP_SERVERS';
const ENDS = new Set(['succeeded', 'failed', 'cancelled']);
const ASK_AGAIN_MS = 3000;  // a queue that could not be read, or whose word was lost on the way, is asked again
const sameId = (id) => (entry) => canonicalServerId(serverIdentity(entry)) === id;

/** The parts a turn to `on` would move. */
export const partsToTurn = (parts, on) => parts.filter((part) => part.on !== on && !part.lock && !part.busy);

// `shown` is the revision of the saved list the parts were pressed on. A list that changed since, or one where an ID names no
// entry or several, is not written: which server the press meant is then for the owner to see first. Answers the warning a
// save landed with, and the revision the list has now (`token`), which an Undo is held to.
async function turnServers(parts, on, shown) {
    let moved = false;
    const outcome = await writeEntry(KEY, null, null, { edit(saved, fresh) {
        const found = parts.map(({ id }) => saved.filter(sameId(id)));
        moved = Boolean(shown && fresh._meta?.tokens?.[KEY] !== shown) || found.some((entries) => entries.length !== 1);
        const turned = moved ? [] : found.flat().filter((entry) => settingFlagOn(entry.enabled) !== on);
        return turned.length ? saved.map((entry) => (turned.includes(entry) ? { ...entry, enabled: on } : entry)) : saved;
    } });
    if (moved || outcome.state === 'changed_elsewhere') throw Object.assign(new Error(tx('The saved servers changed elsewhere. Here they are as they stand now.')), { moved: true });
    if (landed(outcome) || outcome.code === 'no_changes') return { warning: outcome.state === 'saved_then_failed' ? outcome.message : '', token: outcome.token || shown };
    if (outcome.state === 'unknown') {  // the reply was lost: the list itself says whether the write landed
        await readSettings().catch(() => null);
        const saved = settingsSnapshot(), now = saved?.[KEY];
        if (Array.isArray(now) && parts.every(({ id }) => settingFlagOn(now.find(sameId(id))?.enabled) === on)) return { warning: '', token: saved._meta?.tokens?.[KEY] || '' };
    }
    throw Object.assign(new Error(outcome.message || tx('Not confirmed yet')), { lost: outcome.state === 'unknown' });
}

/** The end of one queued skill job (`of` knows it among the queue's rows): its row, null once the queue lists none. Asked again
 *  when a lifecycle job ends, or in a few seconds. */
async function jobEnds(of) {
    let wake = () => {}, timer = 0;
    const off = getContributions().onLifecycle(() => wake());
    try {
        for (;;) {
            const heard = new Promise((resolve) => { wake = resolve; });
            const queue = await apiClient.skillLifecycleQueue().catch(() => null);
            const job = [...(queue?.events || []), queue?.active].filter((each) => each && of(each)).at(-1);
            if (queue && (!job || ENDS.has(job.status))) return job || null;
            timer = setTimeout(wake, ASK_AGAIN_MS);
            await heard;
            clearTimeout(timer);
        }
    } finally { off?.(); }
}

async function turnSkill(part, on, { turn, read, ask, tell }) {
    const told = [];
    let result, lost = null;
    try { result = await turn(part.name, on, { ask, shown: part.shown, say: (words, tone) => { if (tone !== 'ok' && tone !== 'muted') told.push(words); } }); }
    catch (error) { if (!error.lost) throw error; lost = error; }
    if (result?.enabled === on) return told.at(-1) || '';
    if (result?.pending) tell(String(result.message || ''));
    // A queued answer is no switch yet, and a lost one says nothing: the job ends first, its own or whichever runs for this skill,
    // and the listing read after it says where the switch stands.
    const job = await jobEnds((each) => (result?.pending ? each.id === result.job_id : each.target === part.name && !ENDS.has(each.status)));
    if (job && job.status !== 'succeeded') throw new Error(job.error || tx('It did not finish.'));
    const rows = await read(), listed = rows?.find((skill) => skill.name === part.name);
    if (rows && !listed) throw Object.assign(new Error(tx('Skill not found in the current list.')), { moved: true });
    if (listed?.enabled !== on) throw lost || new Error(tx(rows ? 'It did not finish.' : 'Not confirmed yet'));
    return told.at(-1) || '';
}

/**
 * Turn `parts` to `on`. `token` names the saved server list they were pressed on and a skill's own `shown` its revision; `turn`
 * is the skills' own switch and `read` their listing read anew (skills.js), `ask` the switch's question bound to the page of the
 * press, and `tell(words)` hears what a queued job says of itself. Answers `{ done, warning, failed, token }`: the parts that
 * stand at `on` now, a warning the host gave with a turn that was made, what stopped the walk, `{ part, parts, words }`, with
 * `words` empty where the owner cancelled, `moved` where something else stands there now and `lost` where nobody said whether
 * the step was made, and the revision of the list as this turn left it.
 */
export async function turnParts(parts, on, { token = '', turn, read, ask, tell = () => {} }) {
    const moving = partsToTurn(parts, on), servers = moving.filter((part) => part.kind === 'server');
    const skills = moving.filter((part) => part.kind === 'skill').map((part) => [part]), done = [];
    let warning = '', failed = null;
    for (const step of (on ? [...skills, servers] : [servers, ...skills])) {
        if (!step.length) continue;
        const [part] = step;
        tell('');
        try {
            if (part.kind === 'server') {
                const saved = await turnServers(step, on, token);
                warning = saved.warning || warning;
                token = saved.token;
            } else warning = await turnSkill(part, on, { turn, read, ask, tell }) || warning;
        } catch (error) {
            failed = { part, parts: step, words: error.cancelled ? '' : String(error.message || error), moved: Boolean(error.moved), lost: Boolean(error.lost) };
            break;
        }
        done.push(...step);
    }
    return { done, warning, failed, token };
}

const LOCKED = { shared: 'several saved servers use its ID.', unread: 'its settings are not read yet.' };
/** What of a service stays as it is because its switch does not move, in one sentence each: `{part} stays on: {why}`. */
export const partsHeld = (parts, on) => parts.filter((part) => part.on !== on && part.lock).map((part) => fmt(on ? '{part} stays off: {why}' : '{part} stays on: {why}', {
    part: part.title || part.name || part.id, why: { own: LOCKED[part.lock] || part.lock } }));
