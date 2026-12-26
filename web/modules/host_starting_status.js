// The host's start as the Main and Project headers read it from /api/state: Starting… until the
// body states readiness, and the boot phases that say which part of the start runs or failed.
import { catalogChrome, chromeAttributeSource, fmt, sentence, tr } from './i18n.js';

// В9: one /api/state body's `supervisor_ready`, null when it states nothing. Only
// true ends Starting…; a `supervisor_error` is not readiness and is not read here.
export function supervisorReady(data) {
    return typeof data?.supervisor_ready === 'boolean' ? data.supervisor_ready : null;
}

// The host's boot phases (the `boot` object of /api/state, the same one /api/health carries), null
// when the body states none: `phase`, `dialogue_ready`, `tasks_ready`, `steps`, `error`.
export function bootPhase(data) {
    const boot = data?.boot;
    return boot && typeof boot === 'object' && typeof boot.phase === 'string' ? boot : null;
}

// The start's words for a boot phase, one producer for the room bars, their lists and Settings. `text` is the bar's
// word, Starting… until the chat accepts messages and Chat ready from then on; `step` the first named start step that
// still runs (the supervisor's startup sub-steps and the coordinator's long ones, in their order), said beside the word
// and dropped before it on a short bar, as a preparing turn's step is (work_status.js); `title` every running step and
// a fail-soft step's error, an extra for a pointer; `detail` the same in sentences where no hover is needed (the room's
// list, Settings): whether a message sent now is saved, what runs, what failed. A failed start is its own state (U001):
// the failure's tone, so the room's capsule draws the red dot and stays pressable; its cause is the step, the title and
// the Details of the room's list and of Settings. Nothing known about the phase keeps the plain Starting….
// A start step that waits (its `wait`: a closed code, its cause, and the owner's step; the queue restore for a saved queue
// it cannot decide, it or the delegated work's restore for the restart's records, #5136) is the step the bar names first;
// the list says why and the owner's step, and that a message sent then needs sending again if Ouroboros restarts first.
export const START_FAILED_LEAD = 'Ouroboros could not finish starting.';
const QUEUE_WAITS = {
    saved_work: 'Work saved before the restart cannot be read yet; Ouroboros tries again.',
    unreadable: 'The saved task queue cannot be read yet; it stays unchanged, tasks wait and Ouroboros retries.',
    unpreserved: 'The saved task queue is damaged and a copy could not be kept yet; it stays unchanged, tasks wait and Ouroboros retries.',
    damaged: 'The saved task queue is damaged and Emergency Stop could not be confirmed. Work waits. With Ouroboros stopped, restore the queue from a working backup and keep the current file. Some work may not return.',
    ambiguous: 'The saved task queue contains an unresolved reference. Work waits. With Ouroboros stopped, restore the queue from a working backup and keep the current file. Some work may not return.',
    unreported: 'An exact copy of the damaged queue is kept. Work waits until its warning can be saved.',
    newer: 'The saved task queue was written by a newer version of Ouroboros; it stays unchanged and tasks wait until Ouroboros is updated.',
    // Update refuses while the update this start finishes is pending; only this start could finish it (#5136).
    newer_updating: 'The saved task queue was written by a newer version of Ouroboros, and the update now finishing waits for it. With Ouroboros stopped, restore the queue from a working backup and keep the current file. Some work may not return.',
    // A deployment its administrator replaces takes no Update here; its administrator installs the newer version.
    newer_managed: 'The saved task queue was written by a newer version of Ouroboros; it stays unchanged and tasks wait. Ask the administrator of this deployment for a newer version of Ouroboros.',
    // An installed package takes no Update here either; its package installer brings the newer version.
    newer_packaged: 'The saved task queue was written by a newer version of Ouroboros; it stays unchanged and tasks wait. Stop Ouroboros and upgrade its package. If you used uv, run uv tool upgrade ouroboros in a terminal. Then start Ouroboros again.',
    restart_record: "The restart's records cannot be read or saved yet; tasks wait and Ouroboros retries.",
    other: 'The start waits for the saved task queue.',
};
const NEWER_STEPS = { restore_saved_queue: 'newer_updating', deploy_newer_ouroboros: 'newer_managed',
    upgrade_ouroboros_package: 'newer_packaged' };
const START_STEPS = [
    ['skills', 'preparing skills'],
    ['extensions', 'loading extensions'],
    ['startup:event_queue', 'preparing task transport'],
    ['startup:bootstrap', 'checking program files'],
    ['startup:workers_init', 'preparing executors'],
    ['startup:queue_restore', 'restoring the queue'],
    ['startup:old_workers_stop', 'settling previous executors'],
    ['startup:worker_spawn', 'starting executors'],
    ['startup:delegate_pre_adopt', 'restoring delegated work'],
    ['startup:custody', 'checking saved processes'],
    ['startup:task_recovery', 'restoring saved work'],
    ['startup:prune', 'releasing finished work folders'],
    ['startup:resume', 'resuming saved work'],
];
export function startingStatus(boot) {
    const steps = Array.isArray(boot?.steps) ? boot.steps : [];
    const failedStep = steps.find((step) => step?.state === 'failed');
    const failure = String(boot?.error || (failedStep ? `${failedStep.name}: ${failedStep.error || ''}` : '') || '');
    if (boot?.phase === 'failed') return { kind: 'failed', text: 'Start failed', tone: 'failed', step: failure, title: failure, detail: failure };
    const running = (name) => steps.some((step) => step?.name === name && step.state === 'running');
    const held = steps.find((step) => step?.state === 'running' && step.wait && typeof step.wait === 'object');
    const wait = held?.wait;
    const records = wait?.code === 'restart_record';
    const waitLabel = wait && catalogChrome(tr => records ? tr('host_start.step.records_wait', 'waiting for the restart records')
        : tr('host_start.step.queue_wait', 'waiting for the saved queue'));
    const waiting = waitLabel?.text || '';
    const active = START_STEPS.filter(([name]) => running(name) && name !== held?.name);
    const activeLabels = active.map(([name, label]) => catalogChrome(tr => tr(`host_start.step.${name}`, label)));
    const labels = activeLabels.map(({ text }) => text);
    const code = wait?.code === 'newer' ? NEWER_STEPS[wait.step] || 'newer' : wait?.code;
    const reason = waiting ? (Object.hasOwn(QUEUE_WAITS, code) ? code : 'other') : '';
    const title = [failure, waiting, ...labels].filter(Boolean).join(' · ');
    // Do not offer a whole-phrase override for a title that carries any raw diagnostic.
    const titleSource = failure ? '' : [waitLabel?.source, ...active.map(([, label]) => label)].filter(Boolean).join(' · ');
    const titleCatalog = titleSource && (wait ? !active.length && waitLabel.catalog : active.length === 1 && activeLabels[0].catalog);
    const chat = boot?.dialogue_ready === true;
    const detail = !boot ? '' : [
        reason ? tr(`host_start.wait.${reason}`, QUEUE_WAITS[reason]) : '',
        !chat ? tr('host_start.unsaved', 'The chat opens once the data store is ready; a message sent before that is not saved.')
            : waiting ? tr('host_start.saved_waiting', 'Messages sent now are saved and answered once the start finishes; if Ouroboros restarts first, send them again.')
                : tr('host_start.saved', 'Messages are saved and answered once the start finishes.'),
        labels.length ? fmt('Now: {steps}.', { steps: labels.join(', ') }) : '',
        failure ? fmt('A start step failed and the start goes on: {failure}', { failure }) : '',
    ].filter(Boolean).join(' ');
    const current = waiting ? waitLabel : labels[0] ? activeLabels[0]
        : chat ? catalogChrome(tr => tr('host_start.step.finishing', 'finishing startup')) : null;
    const step = current?.text ?? '', stepSource = current?.source;
    return { kind: 'starting', text: chat ? 'Chat ready' : 'Starting…', step, ...(step ? { stepSource } : {}),
        title, ...(titleSource ? { titleSource } : {}), ...(titleCatalog ? { titleCatalog } : {}), detail };
}

/** The cause of a failed start a room's list says (U003), null when the start did not fail: the bar's own failure
 * (`badge`, the status setStatus writes), or, where the room's work words outrank the start's word in the bar, the same
 * producer over the latest snapshot's boot, so the list never says "starting" for a start that failed. */
export function startFailureCause({ badge, ready, latest }) {
    if (badge?.dataset?.tone === 'failed') return String(chromeAttributeSource(badge, 'title') || '');
    const view = !ready && startingStatus(bootPhase(latest));
    return view?.kind === 'failed' ? view.title : null;
}

/** Whether the start is held for its owner (an interrupted Reset, settings nobody could read; server_liveness.HELD_STEPS):
 * its reason is a sentence that tells what to do before a Restart can help. Any other failed start is one it may help. */
export function startHeld(boot) {
    return boot?.phase === 'failed' && (Array.isArray(boot.steps) ? boot.steps : [])
        .some((step) => ['reset', 'settings'].includes(step?.name) && step.state === 'failed');
}

/** A held start's cause: the words for its owner, in their language, and the technical line below them
 *  (server_liveness.HELD_WORDS). */
export function heldWords(cause) {
    const [plain, ...why] = String(cause || '').split('\n');
    return { words: sentence(plain) ?? plain, why: why.join('\n') };
}

/**
 * The first line of a room's Shade while its start failed (U001/U003): the capsule and the Shade read the same state
 * (the badge setStatus writes from startingStatus), so the Shade says the failure, never "starting", with Restart
 * beside it and the cause behind Details. `restart` runs the shared confirmation. `paint(cause, held)`: null hides it;
 * a held start's cause is the line itself.
 */
export function createStartFailure(doc, { restart }) {
    const make = (tag, className, text = '') => Object.assign(doc.createElement(tag), { className, textContent: text });
    const el = make('div', 'rw-failure');
    const row = make('div', 'ui-action-row');
    const button = make('button', 'btn btn-default btn-sm');
    button.type = 'button';
    button.dataset.primary = '';
    button.addEventListener('click', () => restart?.());
    const lead = make('p', 'rw-failure-lead');
    row.append(lead, button);
    const details = make('details', 'ui-disclosure');
    const cause = make('pre', 'ui-result-details');
    const summary = make('summary', '');
    details.append(summary, cause);
    el.append(row, details);
    el.hidden = true;
    return {
        el,
        paint(text, held = false) {
            el.hidden = text === null;
            const { words: first, why: behind } = held ? heldWords(text)
                : { words: tr('room_work.failed.lead', START_FAILED_LEAD), why: text || '' };
            if (text !== null) {
                for (const [node, words] of [[lead, first],
                    [button, tr('room_work.failed.restart', 'Restart')], [summary, tr('room_work.failed.details', 'Details')]]) {
                    if (node.textContent !== words) node.textContent = words;
                }
            }
            if (cause.textContent !== behind) cause.textContent = behind;
            details.hidden = !behind;
        },
    };
}

// One chat instance's view of the start: the readiness and phases the last snapshot that stated
// them said, both forgotten on a disconnect and again at the reconnect, since a snapshot polled
// between them may be the server's from before a restart (the reconnect's snapshot proves them again).
// `status()` is the header reducer's input; `ready()` answers the room's readiness question.
export function createHostStart() {
    let ready = false;
    let boot = null;
    return {
        read(data) {
            ready = supervisorReady(data) ?? ready;
            boot = bootPhase(data) ?? boot;
        },
        forget() {
            ready = false;
            boot = null;
        },
        ready: () => ready,
        status: () => ({ supervisorStarting: !ready, bootPhase: boot }),
    };
}
