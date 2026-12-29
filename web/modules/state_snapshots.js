import { readState } from './api_client.js';
import { carryOpenQuestions } from './question_presentation.js';
import { nextRevisionOrder } from './chat_timeline_order.js';

/**
 * The page's state reads: one request/apply clock for every /api/state consumer
 * (app.js navigation, each chat's header, Evolution) and the reader they share.
 *
 * Responses may finish in either order; once generation N applies, an older
 * generation can no longer mutate any projection. requestedAt stays the
 * wall-clock stamp of admission for existing live-observation barriers.
 * Main orders question evidence, including unavailable reads, by actual dispatch
 * against its look and other question sources, not by admission or arrival time.
 *
 * `gate(force, openEvent, showEvent)` is the page-wide single-flight admission for readers: it
 * resolves to a request when the caller may read now. A periodic tick that
 * lands while a read is in flight is never queued: it resolves to null once
 * that read settles, so a caller that only needs some fresh read to have
 * landed may await it. A forced
 * caller shares ONE follow-up starting when the in-flight read settles — the
 * first forced caller receives that request, the others resolve to null once
 * the follow-up has applied or failed. Only listeners of the actual socket open can also join
 * an undispatched read of the current generation. `readForOpen()` observes that flight's wire outcome;
 * its waiters (including joiners) all receive the outcome, or null if the flight is retired.
 * The shell and room replay of one actual window show share the first caller's forced read by event identity.
 * An earlier flight, even before dispatch, and unrelated forced reads keep their ordinary admission rules.
 * `readForRecovery(signal, socketOpen)` neither joins nor holds the gate; only its successful
 * body can publish. The offered read and its retries publish only while their socket is still open.
 * Only `fail` fans out `onUnavailable`; socket changes and confirmed mutations `retire()` older bodies.
 * A reader outside the apply callback that follows `latest()` (Settings' card) `watch`es it: it is told after every
 * change, an applied body, a failed read or a retire, each watcher on its own.
 *
 * A gated request carries the `signal` of its read. `retire()` detaches the
 * read in flight: it aborts that signal, releases everyone waiting on the read
 * without a failure, and lets the coalesced forced follow-up start at once.
 * Nothing the detached read does later reaches the gate or a newer read. A read
 * that never answers ends as a failed read once its lifetime runs out
 * (`readState`), so no one stuck request holds the page's state.
 *
 * Each request names its `path`: once a full `task_bindings` map arrived with its revision, the
 * next read asks `bindings_since=<revision>`, and a body answering `task_bindings_unchanged` is
 * filled with that held map for that exact revision only; any other answer drops the held map,
 * so the read after it asks for the whole map again. The revision is the map's own digest, so the
 * held map outlives `retire()`: whether it still stands is the server's answer to the next read.
 * A map sent with an empty revision (a failed read) reaches no consumer: what they show stays, and
 * the next read asks for the whole map. A body with no revision field (an older server) applies.
 */
// A feed the server could not read (`project_listable_count: null` with no rows) is unknown, never empty: the page
// keeps the rows it showed and the message revision they were read at, so a room that is the owner's turn keeps its
// row, until a read names them. Rows a body carries are the feed, whatever its count says. `onApply` is told those
// rows apart (its fourth argument): a row held here, or carried for an open question, was heard in an earlier body.
const heldFeed = (prior, data) => (data?.project_listable_count === null && Array.isArray(data.projects)
    && !data.projects.length && Array.isArray(prior?.projects) ? { ...data, projects: prior.projects,
        project_messages_revision: prior.project_messages_revision ?? null } : data);
// Transport custody stays off the public request. Only the actual reader can mark it dispatched.
const reads = new WeakMap();

export function createStateSnapshotSequencer(onApply, now = () => Date.now(), onUnavailable = () => {}) {
    let requestedGeneration = 0;
    let appliedGeneration = 0;
    // Newest applied body until a failed read or retire() clears it (late-mount seed).
    let latest = null;
    let failed = false;  // it was a failed read that cleared it: a retired body is followed by a read, this one may not be
    let held = null;  // {revision, bindings}: the last full task_bindings map this page applied
    // The rooms (and the feed rows) of the last body that carried them: an open question its successor does not
    // vouch against stays in its room, with its row, for every reader (question_presentation.carryOpenQuestions),
    // across a failed read or a retire too, as Main's pill keeps it.
    let asked = null;
    let inflight = null;
    let followUp = null;
    const shownReads = new WeakMap();
    // Told after `latest()` changed; a watcher that throws neither skips another nor fails the read that changed it,
    // and says so in the console (as ws.js does for a message handler).
    const watchers = new Set();
    const tell = () => watchers.forEach((watcher) => {
        try { watcher(); } catch (error) { console.error('A state snapshot watcher failed:', error); }
    });
    const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };
    const begin = () => ({ generation: ++requestedGeneration, requestedAt: now(),
        path: held ? `/api/state?bindings_since=${encodeURIComponent(held.revision)}` : '/api/state' });
    const withBindings = (data) => {
        if (!data || typeof data !== 'object') return data;
        const revision = typeof data.task_bindings_revision === 'string' ? data.task_bindings_revision : '';
        if (data.task_bindings_unchanged === true && held && revision === held.revision) {
            return { ...data, task_bindings: held.bindings };
        }
        held = revision && data.task_bindings && typeof data.task_bindings === 'object'
            ? { revision, bindings: data.task_bindings } : null;
        // A present empty revision is a failed bindings read: its map is unknown, never applied as empty.
        return data.task_bindings_revision === '' ? { ...data, task_bindings: null } : data;
    };
    const open = () => {
        const controller = new AbortController();
        const request = { ...begin(), signal: controller.signal };
        inflight = { request, controller, done: deferred(), dispatched: false, discard: () => settle(request) };
        reads.set(request, inflight);
        return inflight;
    };
    const settle = (request, wire = null) => {
        if (!inflight || request !== inflight.request) return;
        const done = inflight.done;
        const next = followUp;
        inflight = followUp = null;
        reads.delete(request);
        if (next) next.resolve(open());
        done.resolve(wire);
    };
    const admit = (force, opening) => {
        if (!inflight) return { flight: open(), owns: true };
        if (!force || (opening && !inflight.dispatched && inflight.request.generation === requestedGeneration)) {
            return { flight: inflight, owns: false };
        }
        const owns = !followUp;
        followUp ||= deferred();
        return { flight: followUp.promise, owns };
    };
    const snapshots = {
        begin,
        retire() {
            appliedGeneration = begin().generation; latest = null; failed = false;
            const previous = inflight;
            settle(previous?.request);
            previous?.controller.abort();
            tell();
        },
        gate(force = false, openEvent, showEvent) {
            if (showEvent && shownReads.has(showEvent)) return shownReads.get(showEvent);
            // WS removes its offer before a held or resumed room can replay the open.
            const { flight, owns } = admit(force, typeof openEvent?.offerStateRead === 'function');
            if (showEvent) shownReads.set(showEvent, Promise.resolve(flight).then(({ done }) => done.promise).then(() => null));
            if (owns && flight.request) return Promise.resolve(flight.request);
            return Promise.resolve(flight).then(({ request, done }) => owns ? request : done.promise.then(() => null));
        },
        async readForOpen(socketOpen) {
            const { flight, owns } = admit(true, true);
            const reading = await flight;
            if (socketOpen) reading.socketOpen = socketOpen;
            const { request, done } = reading;
            if (owns) void readStateSnapshot(snapshots, request);
            return done.promise;
        },
        readForRecovery(signal, socketOpen) {
            return readStateSnapshot(snapshots, { ...begin(), signal }, { publishFailure: false, socketOpen });
        },
        apply(request, data, wire, dispatchOrder) {
            let changed = false;
            try {
                const generation = Number(request?.generation) || 0;
                if (!generation || generation <= appliedGeneration) return false;
                appliedGeneration = generation;
                const own = withBindings(data);  // the body as it came: the Project rows it carries itself
                data = carryOpenQuestions(asked, heldFeed(asked, own));
                latest = { data, dispatchOrder };
                failed = false;
                changed = true;
                if (data?.rooms && Array.isArray(data.works)) {
                    const fed = Array.isArray(data.projects);
                    asked = { rooms: data.rooms, projects: fed ? data.projects : asked?.projects,
                        project_messages_revision: fed ? data.project_messages_revision : asked?.project_messages_revision };
                }
                onApply(data, request.requestedAt, generation, Array.isArray(own?.projects) ? own.projects : [], dispatchOrder);
                return true;
            } finally {
                settle(request, wire);
                if (changed) tell();  // a consumer that threw while painting does not keep the watchers on the old body
            }
        },
        isCurrent(request) {
            return (Number(request?.generation) || 0) > appliedGeneration;
        },
        fail(request, wire, dispatchOrder) {
            let changed = false;
            try {
                const generation = Number(request?.generation) || 0;
                if (!generation || generation <= appliedGeneration) return false;
                appliedGeneration = generation;
                latest = null;
                changed = failed = true;
                onUnavailable(request.requestedAt, generation, dispatchOrder);
                return true;
            } finally {
                settle(request, wire);
                if (changed) tell();
            }
        },
        latest: () => latest?.data ?? null,
        failed: () => failed,
        latestSnapshot: () => latest,
        watch(watcher) {
            watchers.add(watcher);
            return () => { watchers.delete(watcher); };
        },
    };
    return snapshots;
}

const LISTS_COMPLETE = ['supervisor_ready', 'works_complete', 'active_chat_activities_complete'];
/** Whether a body may leave out a work that goes on, by the host's own word (an older host says nothing of it). */
export const mayOmitWorks = (data) => LISTS_COMPLETE.some((said) => data[said] === false);

const namesWork = (data) => Boolean(data?.works?.length || data?.active_chat_activities?.length || data?.running_count > 0 || data?.pending_count > 0);

/** For a page left open: `look` at every state the page reads while something works, and once more after it stopped. A failed
 *  read does not say that it stopped, nor does a body that may leave works out. `stands` answers whether the page itself
 *  still shows a work. Answers the disposer. */
export function whileWorking(snapshots, look, stands = () => false) {
    let working = namesWork(snapshots.latest());
    return snapshots.watch(() => {
        const data = snapshots.latest(), before = working || stands();
        if (!data) return;
        working = namesWork(data) || (working && mayOmitWorks(data));
        if (working || before) look();
    });
}

/**
 * The complete Project room set a state body leaves the page holding (`page.projectChatIds`). A body's
 * `project_chat_ids` replaces it; one whose field is null (the registry could not be read) or absent keeps a
 * complete set the page holds, never an empty set or the capped `projects` rows in its place (#3067). A page that
 * never held a complete set answers undefined while the body has rows: the caller falls back to those rows.
 */
export function heldProjectChatIds(data, page) {
    if (Array.isArray(data?.project_chat_ids)) {
        page.projectChatIdsComplete = true;
        return data.project_chat_ids;
    }
    return page.projectChatIdsComplete || !data?.projects ? Array.from(page.projectChatIds || []) : undefined;
}

/**
 * Answer one admitted request: read the state within its lifetime, then apply
 * the body or fail the read. A non-OK answer, a body that does not parse and an
 * expired or unreachable ordinary read fail it; a retired request is inert.
 * Keep the wire facts before any projection, even when its consumer throws;
 * `publishFailure: false` lets socket recovery offer only a successful census.
 */
export async function readStateSnapshot(snapshots, request, { publishFailure = true, socketOpen } = {}) {
    const reading = reads.get(request);
    if (reading) reading.dispatched = true;
    const dispatchOrder = nextRevisionOrder();
    let result;
    try {
        result = await readState(request.path || '/api/state', { signal: request.signal });
    } catch { result = { response: null }; }
    // CLOSING can precede onclose and its abort. Check at publication and let the page's waiters go
    // even if the socket has not emitted an end yet. An ordinary page read has no socket predicate.
    if (request.signal?.aborted || (reading?.socketOpen ?? socketOpen)?.() === false) {
        reading?.discard();
        return null;
    }
    const { response, state } = result;
    const wire = { response, state: state && { sha: state.sha,
        served_ui: state.served_ui && { ...state.served_ui } } };
    try {
        if (response?.ok && state !== undefined) snapshots.apply(request, state, wire, dispatchOrder);
        else if (publishFailure) snapshots.fail?.(request, wire, dispatchOrder);
    } catch { /* a painter's exception is not a second transport outcome */ }
    return wire;
}
