// Preflight observations and the restart's fixed effect on tasks: the server's pin rule owns the restart decision.
// Every paragraph is said here in the interface's language (`tx`: its versions and counts are slots), the server's engine
// sentences too; its lines about connected computers name rooms, models and computers and stay as written. So the
// confirmation that shows them opens `composed`.
import { tx } from './i18n.js';

// What an acknowledged Update or Replace restart does to this installation's own tasks: one rule, the same on
// every surface that shows the dialog (ARCHITECTURE §9 "Shutdown doors", §10 invariant 31;
// supervisor/restart_retention.py). Static on purpose: the returns are named at the stop and decided at boot,
// so a count taken here would be a prediction.
const TASK_EFFECTS = [
    'Running tasks stop and continue by themselves after the restart, from their last saved step; waiting and '
    + 'sleeping tasks and the runnable queue return too, and schedules are kept, so there is no need to pause '
    + 'anything first.',
    'Tasks already paused or held stay so until they are resumed. Not continued: a place conversation cut '
    + 'mid-turn, a task with nothing saved to continue from, and services that tasks started. A task the restart holds '
    + 'instead of continuing waits for Resume.',
];

const saidLines = (lines) => (Array.isArray(lines) ? lines.filter((line) => typeof line === 'string' && line.trim()) : []);

export function updateEffectsText(preflight, { replace = false } = {}) {
    const effects = preflight?.effects?.target_sha === preflight?.merge_plan?.target_sha
        ? preflight?.effects || {} : {};
    const engine = (replace ? effects.replacement_engine : effects.engine) || {};
    const version = (pin) => pin?.version || 'unknown';
    const parts = [...TASK_EFFECTS, `Claudexor: ${version(engine.serving)} → ${version(engine.target)}.`].map((words) => tx(words));
    const say = (words) => parts.push(tx(words));
    // A lower pin: the server's one sentence (ouroboros/engine_pin_policy.py), the words Restore's dialog says too,
    // whenever the server sends it: for a stopped or recovering engine it stands on the record of what served the data.
    const lower = saidLines(engine.lines);
    if (engine.action === 'replace') {
        say('Restart will replace the shared engine and end all its active runs, including other work.');
    } else if (engine.action !== 'keep') {
        say('The engine transition could not be confirmed; active runs may end.');
    } else if (!lower.length) {
        say('This pin keeps the serving engine running.');
    }
    if (lower.length) parts.push(lower.map((line) => tx(line)).join(' '));
    const active = effects.active_work;
    say(active?.status === 'known'
        ? `Currently active engine work: ${active.model} model call(s), ${active.non_model} other job(s).`
        : 'Currently active engine work: unknown.');
    if (!lower.length) {  // an older core sends no server sentence: its versions still name the cold-start remedy
        say(engine.direction === 'backward'
            ? `Engine data is forward-only. After this engine stops, cold start needs a body pinning ${version(engine.serving)} or newer.`
            : 'Engine data is forward-only; restoring code does not downgrade it.');
    }
    if (effects.provisional && !replace) say('The final pin may change during reviewed resolution.');
    const runtime = effects.runtime || {};
    say(`This install: Python ${runtime.installed?.python || 'unknown'}, SQLite ${runtime.installed?.sqlite || 'unknown'}.`);
    say(`Bundle described by this update: Python ${runtime.bundle?.python || 'unknown'}, SQLite ${runtime.bundle?.sqlite || 'unknown'}.`);
    say('In-app Update keeps the interpreter and SQLite. Install a newer runtime separately to change them.');
    return parts.join('\n\n');
}

/** The headings the confirmation gives what a version change does to connected computers and to this computer's engine. */
export const REMOTE_IMPACT_HEADING = 'Connected computers after this change';
export const ENGINE_IMPACT_HEADING = 'Claudexor on this computer after this change';
export const REMOTE_IMPACT_UNREAD = 'Effect on connected computers could not be read';
export const ENGINE_IMPACT_UNREAD = 'Effect on Claudexor and on connected computers could not be read';
/** What Restore says when the server answered without an engine paragraph (a core older than this page). */
export const ENGINE_IMPACT_UNCHECKED = 'The server did not check this computer\'s Claudexor for this change. Engine data is '
    + 'forward-only: going back does not downgrade it, and an older engine may refuse data a newer one used.';

/**
 * Restore's engine paragraph under its heading: the server's one sentence of what the target pin does to this
 * computer's own engine, or that it could not be checked (`engine.lines`, ouroboros/engine_pin_policy.py), never
 * Apply's task, Python or SQLite lines; '' when it says nothing.
 */
export function engineImpactText(engine) {
    const lines = saidLines(engine?.lines);
    return lines.length ? `\n\n${tx(ENGINE_IMPACT_HEADING)}\n${lines.map((line) => tx(line)).join('\n')}` : '';
}

/**
 * What Restore, Replace or Update does to sessions on connected computers (GET /api/update/remote-impact,
 * `{supported, lines}`), as the paragraph the confirmation adds after its body: '' when the target keeps them
 * (`supported`) or says nothing, the heading and the server's plain lines otherwise, and a failed read said, never
 * blocking. `target` is a ref or sha; '' lets the server use the update's own target. `engine` (Restore) asks the
 * server for this computer's engine too and puts that paragraph first; Update and Replace say the engine in their own
 * effects and never ask for it (no second handshake). `records` (Restore and Replace, which land on that version exactly;
 * an update merges and keeps what reads them) says the saved calls it cannot read.
 */
export async function remoteImpactText(api, target = '', { engine = false, records = engine } = {}) {
    let answer;
    try { answer = await api.updateRemoteImpact(target, { engine }); } catch { return `\n\n${tx(`${engine ? ENGINE_IMPACT_UNREAD : REMOTE_IMPACT_UNREAD}.`)}`; }
    const calls = !records ? '' : saidLines(answer?.records?.lines).map((line) => `\n\n${tx(line)}`).join('');
    const said = (!engine ? '' : answer && typeof answer === 'object' && 'engine' in answer
        ? engineImpactText(answer.engine) : `\n\n${tx(ENGINE_IMPACT_HEADING)}\n${tx(ENGINE_IMPACT_UNCHECKED)}`) + calls;
    const lines = saidLines(answer?.lines);
    if (answer?.supported !== false || !lines.length) return said;
    return `${said}\n\n${tx(REMOTE_IMPACT_HEADING)}\n${lines.join('\n')}`;
}
