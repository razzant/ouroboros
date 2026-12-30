import { nextRevisionOrder } from './chat_timeline_order.js';
import { clearChatPreviews, documentScope, provenScope } from './chat_preview.js';

/** The browser's gateway client. Keep transport here and give UI modules named helpers. */
export async function apiFetch(url, init = {}) {
    return fetch(url, init);
}

/** Owner admission uses the ordinary authenticated gateway and canonical ingress. */
export function openLiveConversation(payload) {
    return fetchJson('/api/call/open', { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) },
        { rejectOkFalse: true });
}

export function liveConversationSocket(path) {
    if (!/^\/ws\/call\/[a-f0-9]+$/.test(path)) throw new Error('Invalid call address');
    const url = new URL(path, window.location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    return new WebSocket(url.href);
}

/** How long one `/api/state` read may take, request and body together: an engineering tolerance, not a target. */
export const STATE_READ_LIFETIME_MS = 60_000;

const stateReadEnded = (reason) => Object.assign(new Error(`state read ${reason}`), { name: 'StateReadEnded', reason });

/** Run `read(transportSignal)`, request and body, within one lifetime: the caller's `signal` ends it with
 * `aborted()` (an already aborted one sends nothing), the lifetime with a `StateReadEnded` `expired`. Either end
 * cancels the transport and settles the caller even when transport ignores cancellation. This never undoes
 * an effect a write may already have sent; its caller must retain an unknown outcome. */
export function withinRequestLifetime(read, { signal = null, lifetimeMs = STATE_READ_LIFETIME_MS,
    aborted = () => stateReadEnded('aborted') } = {}) {
    if (signal?.aborted) return Promise.reject(aborted());
    const transport = new AbortController();
    let end;
    const ended = new Promise((_, reject) => {
        end = (error) => { transport.abort(); reject(error); };
    });
    const onAbort = () => end(aborted());
    signal?.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => end(stateReadEnded('expired')), lifetimeMs);
    return Promise.race([read(transport.signal), ended]).finally(() => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
    });
}

// The `task_bindings_revision` the newest state body this page read was answered with ('' until one names it, after
// a failed bindings read and for a server without the field). A reader that opens nothing in the bindings map names
// it, as the contract lets it (CLIENT_CONTRACT "Task bindings"), so every such read stays a fresh read of the other
// fields without the map riding along; the map's own reader (state_snapshots.js) names the revision of the map it
// holds in its own path. This is the server's token, not a kept answer: an outdated one costs one whole map.
let bindingsSeen = '';
const noteBindings = (state) => {
    if (state && typeof state === 'object') {
        bindingsSeen = typeof state.task_bindings_revision === 'string' ? state.task_bindings_revision : '';
    }
    return state;
};
const statePath = () => (bindingsSeen ? `/api/state?bindings_since=${encodeURIComponent(bindingsSeen)}` : '/api/state');

/**
 * One `/api/state` read that settles within its lifetime: `{response, state}`, where `state` is the parsed body
 * of an OK answer and `undefined` for a non-OK answer or a body that does not parse. It rejects with the
 * transport's own error, or with a `StateReadEnded` whose `reason` is `expired` (the lifetime ran out, request or
 * body) or `aborted` (the caller's `signal`; an already aborted one sends nothing). Without a `path` the read names
 * the bindings revision this page last saw, so its body may carry `task_bindings: null`: a reader of the map passes
 * its own path.
 */
export function readState(path = statePath(), { signal = null, lifetimeMs = STATE_READ_LIFETIME_MS } = {}) {
    return withinRequestLifetime(async (transport) => {
        const response = await apiFetch(path, { cache: 'no-store', signal: transport });
        if (!response.ok) return { response, state: undefined };
        try {
            return { response, state: noteBindings(await response.json()) };
        } catch (error) {
            if (transport.aborted) throw error;
            return { response, state: undefined };
        }
    }, { signal, lifetimeMs });
}

/**
 * `fetchJson` of `/api/state` within the same lifetime, for readers that keep its contract: the body, or its typed
 * error (`status`, `body`, `payload`; `isStoreMigrating`) for a non-OK answer. The caller's `init.signal` ends it
 * as fetch would (its abort reason, an `AbortError`); a read that outlives the lifetime is a `StateReadEnded`. It
 * names the bindings revision this page last saw (see `readState`): a fresh read of every other field, for readers
 * that open nothing in `task_bindings`.
 */
export function readStateJson(init = {}) {
    const { signal = null, ...rest } = init;
    return withinRequestLifetime((transport) => fetchJson(statePath(), { cache: 'no-store', ...rest, signal: transport })
        .then(noteBindings),
        { signal, aborted: () => signal.reason ?? new DOMException('This operation was aborted', 'AbortError') });
}

/**
 * The core's own same-origin sign-in, returning to this page. Only its network
 * gate answers 401 on the readiness and state reads that send a page here: a
 * separately hosted interface never passes through the gate's login page at load,
 * and a page whose session expired keeps showing until such a read is refused.
 * Every other failure keeps its own presentation, and nothing the page had queued
 * or failed to save is resent after signing in — the return is a fresh load. A
 * refused session takes this browser's saved conversation text with it (chat_preview.js).
 */
export function signInUrl(href = window.location.href) {
    const here = new URL(href);
    here.searchParams.delete('_ouro_refresh');
    here.searchParams.delete('_ouro_reason');
    return `/auth/login?next=${encodeURIComponent(`${here.pathname}${here.search}${here.hash}`)}`;
}

export function openSignIn() {
    clearChatPreviews();
    window.location.replace(signInUrl());
}

export const isStoreMigrating = error => error?.status === 503 && error?.body?.reason_code === 'migrating';

/**
 * Read an owner-visible sentence out of a gateway error body. Several routes
 * answer with a STRUCTURED error (`{error: {code, message, ...}}`), and
 * interpolating that object straight into an Error message produced the
 * literal `[object Object]` in a toast — the owner saw an alarm carrying no
 * fact at all. Prefer the object's own sentence, then its code, and serialize
 * only as a last resort so nothing is silently swallowed.
 */
function errorText(data) {
    for (const value of [data?.error, data?.message]) {
        if (typeof value === 'string' && value.trim()) return value;
        if (value && typeof value === 'object') {
            const inner = value.message || value.detail || value.code;
            if (typeof inner === 'string' && inner.trim()) return inner;
            try { return JSON.stringify(value); } catch { /* fall through */ }
        }
    }
    return '';
}

export async function fetchJson(url, init = {}, options = {}) {
    const response = await (options.fetchImpl || apiFetch)(url, init);
    let data = null;
    try {
        data = await response.json();
    } catch (error) {
        // Cancellation yields no reply: a placeholder once turned an aborted Widgets list into empty, stopping kept-running frames.
        if (error?.name === 'AbortError' || init?.signal?.aborted) throw error;
        // An unreadable OK body (e.g. after Storage started an action) gives no outcome or HTTP status to act on.
        if (options.requireBody && response.ok) {
            // Its sentence stays empty: the consumer says it in its own words (and language).
            throw Object.assign(new Error(''), { unreadable: true, responseStatus: response.status });
        }
        data = { error: `non-json response (HTTP ${response.status})` };
    }
    if (!response.ok || (options.rejectOkFalse && data && data.ok === false)) {
        throw Object.assign(new Error(errorText(data) || `HTTP ${response.status}`),
            { status: response.status, body: data, payload: data });
    }
    return data;
}

/** One request about a switch of the desktop app, within the request lifetime: `enabled` sets it, without one it is read.
 *  Only a body that names the switch's `state` answers it; any other is `unreadable`, as in `fetchJson`. */
const desktopSwitch = (url, { signal = null, enabled } = {}) => withinRequestLifetime(async (transport) => {
    const init = enabled === undefined ? { cache: 'no-store' }
        : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled }) };
    const answer = await fetchJson(url, { ...init, signal: transport }, { requireBody: true });
    if (typeof answer?.state !== 'string') throw Object.assign(new Error(''), { unreadable: true });
    return answer;
}, { signal });

/** What the app's own pages declare on a settings write (CLIENT_CONTRACT "Declared settings origin"): the server
 *  records it and posts no Main row for the owner's own Save. Never a default of the shared fetch helpers. */
export const APP_SETTINGS_ORIGIN = Object.freeze({ 'X-Ouroboros-Surface': 'app', 'X-Ouroboros-Actor': 'owner' });

export function jsonPost(url, payload = {}, options = {}) {
    return fetchJson(url, {
        method: 'POST', ...(options.keepalive && { keepalive: true }),  // a request that outlives its page
        headers: { 'Content-Type': 'application/json', ...options.headers },
        body: JSON.stringify(payload),
    }, options);
}

/** Exact-profile refresh; omitted target keeps the existing full refresh. */
export function refreshAccountResources(target, options = {}) {
    return jsonPost('/api/claudexor/quota/refresh', target ? { target } : {}, options);
}

/** The caller retains BOTH request and key until this logical operation settles. */
export function createAccountReset(request, key, options = {}) {
    return fetchJson('/api/claudexor/account-resets', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
        body: JSON.stringify(request),
    }, options);
}

export function getAccountReset(operationId, options = {}) {
    return fetchJson(`/api/claudexor/account-resets/${encodeURIComponent(operationId)}`,
        { cache: 'no-store' }, options);
}

/** Passive inspection; the host never starts an engine for this read. */
export function harnessMaintenanceInventory({ harness = '', fresh = false, checkLatest = false } = {}) {
    const params = new URLSearchParams();
    if (harness) params.set('harness', harness);
    if (fresh) params.set('fresh', 'true');
    if (checkLatest) params.set('checkLatest', 'true');
    return fetchJson(`/api/claudexor/maintenance/harnesses${params.size ? `?${params}` : ''}`, { cache: 'no-store' });
}

/** Reuse both key and body when the reply to an accepted request was lost. */
export function startHarnessMaintenance(payload, idempotencyKey) {
    return fetchJson('/api/claudexor/maintenance/operations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Idempotency-Key': idempotencyKey },
        body: JSON.stringify(payload),
    });
}

export function harnessMaintenanceOperation(operationId) {
    return fetchJson(`/api/claudexor/maintenance/operations/${encodeURIComponent(operationId)}`, { cache: 'no-store' });
}

export function cancelHarnessMaintenance(operationId) {
    return fetchJson(`/api/claudexor/maintenance/operations/${encodeURIComponent(operationId)}/cancel`, { method: 'POST' });
}

/**
 * Run the read-only publication preflight for one selected skill and the
 * destination the owner chose (omitted = the skill's origin, else the hub); the
 * answer's `repository` is the one the publish task binds.
 * Domain states, including repairable findings, remain successful JSON
 * responses; only transport/admission refusals reject through fetchJson.
 * @param {string} skill
 * @param {Object|null} [destination] — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillPublishDestinationChoice`.
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::SkillPublishPreflightResponse`.
 */
export function skillPublishPreflight(skill, destination = null) {
    return jsonPost(`/api/skills/${encodeURIComponent(skill)}/publish-preflight`, destination ? { destination } : {});
}

/**
 * Create one ordinary managed task through the shared task gateway.
 * @param {Object} payload — Python contract: `ouroboros/gateway/contracts.py::TaskCreateRequest`.
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::TaskCreateResponse`.
 */
export function createTask(payload) {
    return jsonPost('/api/tasks', payload);
}

/**
 * Cancel a task. The server records the durable Stop first, then drives it;
 * with {cascade:true} the task's live subtree is torn down too. Without
 * options no body is sent (headless compat). Every answer with ok:true is an
 * accepted Stop: 200 once the teardown settled, 202 cancel_state "pending"
 * while it is still being finished — the soft finalize-then-stop episode of
 * stopPolicy "finalize_then_cancel" (S3, Q1/Q2), or an "immediate" (or
 * absent) Stop whose teardown is not confirmed yet (reason_code
 * "teardown_unconfirmed"); the supervisor finishes it and task detail shows
 * the pending state. 404 means there is nothing to stop.
 * Shared by the Chat live-card stop control and the Activity tab.
 * @param {string} taskId
 * @param {{cascade?: boolean, stopPolicy?: string, stopActionId?: string}} [options]
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::TaskCancelResponse`.
 */
export function cancelTask(taskId, { cascade = false, stopPolicy = '', stopActionId = '' } = {}) {
    const url = `/api/tasks/${encodeURIComponent(taskId)}/cancel`;
    const policy = String(stopPolicy || '');
    /** @type {Object} — Python contract: `ouroboros/gateway/work_contracts.py::TaskCancelRequest`. */
    const body = {
        ...(cascade ? { cascade: true } : {}),
        ...(policy && policy !== 'immediate' ? { stop_policy: policy } : {}),
        ...(stopActionId ? { stop_action_id: stopActionId } : {}),
    };
    return Object.keys(body).length ? jsonPost(url, body) : fetchJson(url, { method: 'POST' });
}

/** Exact parked Close; old bodies reject the policy instead of treating it as a Stop.
 * @param {string} taskId
 * @param {string} closeExpired
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::TaskCancelResponse`. */
export function closeExpiredTask(taskId, closeExpired) {
    /** @type {Object} — Python contract: `ouroboros/gateway/work_contracts.py::TaskCancelRequest`. */
    const body = { stop_policy: 'close_expired', close_expired: closeExpired };
    return jsonPost(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, body);
}

const TASK_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const LONE_SURROGATE = /[\uD800-\uDFFF]/u;
const plainSegments = (text) => typeof text === 'string' && !!text && !text.includes('\\') && !text.includes('\0')
    && !LONE_SURROGATE.test(text) && text.split('/').every((part) => part && part !== '.' && part !== '..');
// Python quote(safe='') spelling of one path segment.
const encodeSegment = (text) => encodeURIComponent(text).replace(/[!'()*]/g, char => `%${char.charCodeAt(0).toString(16).toUpperCase()}`);

/**
 * Canonical task-file address shared by live delivery, replay and source links. A nested
 * result file (`relpath` = its store-relative path, ending in `name`) is addressed exactly
 * with `?relpath=`; the bare name only ever selects a top-level file.
 */
export function taskArtifactDownloadUrl(taskId, name, relpath = '') {
    if (!TASK_ID_RE.test(String(taskId || ''))
        || typeof name !== 'string' || !name || name.startsWith('.') || /[/\\]/.test(name)
        || LONE_SURROGATE.test(name)) return '';
    const url = `/api/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeSegment(name)}`;
    if (!relpath || relpath === name) return url;
    if (!plainSegments(relpath) || relpath.split('/').at(-1) !== name) return '';
    return `${url}?relpath=${encodeURIComponent(relpath)}`;
}

/**
 * Address of the on-demand ZIP of one recorded result directory (store-relative, plain
 * segments): `{basename}.zip?archive={directory}` on the task-file route; '' for a
 * directory the route would refuse.
 */
export function taskArtifactArchiveUrl(taskId, directory) {
    if (!TASK_ID_RE.test(String(taskId || '')) || !plainSegments(directory)) return '';
    const name = `${directory.split('/').at(-1)}.zip`;
    return `/api/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeSegment(name)}?archive=${encodeURIComponent(directory)}`;
}

/**
 * Address of Wrap up's saved-work document, which the task-file route writes on read: the
 * detail's `wrap_up_document` name with `?wrap_up={request_id}`; '' when the host named none.
 */
export function taskWrapUpDocumentUrl(taskId, wrapUp) {
    const url = typeof wrapUp?.request_id === 'string' ? taskArtifactDownloadUrl(taskId, wrapUp.name) : '';
    return url && `${url}?wrap_up=${encodeURIComponent(wrapUp.request_id)}`;
}

/**
 * Address of the whole words of one part of a letter the task wrote, read on demand from that side's own records
 * where its card carries none (`peer_letter_card` `text: null` beside `text_chars`, `answer: null` beside
 * `answer_chars`): `{letter_id}.{part}.txt?letter={letter_id}` on the task-file route, `part` 'letter' or 'answer';
 * '' for anything the route would refuse. Read it with `apiFetch`: 200 is the exact text, a refusal is JSON.
 */
export function taskLetterWordsUrl(taskId, letterId, part) {
    if (!['letter', 'answer'].includes(part) || typeof letterId !== 'string'
        || !/^(?!\.{1,2}$)[A-Za-z0-9_.-]{1,64}$/.test(letterId)) return '';
    const url = taskArtifactDownloadUrl(taskId, `${letterId}.${part}.txt`);
    return url && `${url}?letter=${encodeURIComponent(letterId)}`;
}

/** URL for one published immutable source handle (a delegated run's journal range included). */
export function taskSourceDownloadUrl(taskId, ref) {
    const path = typeof ref?.path === 'string' ? ref.path : '';
    if (!taskId || ref?.root !== 'artifact_store' || ref?.kind !== 'task_source'
        || !/^[0-9a-f]{64}$/.test(ref?.sha256 || '')
        || !/^source_handles\/(tool_results|context_checkpoints|delegated_activity)\/[A-Za-z0-9][A-Za-z0-9._-]*$/.test(path)
        || !Number.isSafeInteger(ref?.size) || ref.size < 0) return '';
    const name = path.split('/').at(-1);
    const url = taskArtifactDownloadUrl(taskId, name);
    if (!url) return '';
    return `${url}?source=${encodeURIComponent(path)}`;
}

/**
 * Owner Resume can name a refusal's exact `acceptable_unknown` IDs with a reason. A delegated
 * start stays open for lookup and its original request cannot be sent again. The Panic selection
 * names only the stop it chose (`expected_panic_hold_id`) and passes its lifetime's `signal`
 * (`withinRequestLifetime`), which cancels the request, never an effect it may already have had.
 * @param {string} taskId
 * @param {Object|null} [body] — Python contract: `ouroboros/gateway/client_contracts.py::TaskResumeRequest`.
 * @param {{signal?: AbortSignal|null}} [options]
 */
export async function resumeTask(taskId, body = null, { signal = null } = {}) {
    const url = `/api/tasks/${encodeURIComponent(taskId)}/resume`;
    const init = body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
        : { method: 'POST' };
    return fetchJson(url, signal ? { ...init, signal } : init);
}

/**
 * Owner hurry (S3, HQ1): the text-free typed task-local acceleration control.
 * The body carries ONLY the client-generated stable request_id (reuse the same
 * id on retry — the acknowledgement is idempotent). This path never creates a
 * chat message anywhere; the durable facts are the typed owner-mailbox control
 * and the owner_hurry task-result projection.
 * @param {string} taskId
 * @param {string} requestId
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::TaskHurryResponse`.
 */
export function hurryTask(taskId, requestId) {
    return jsonPost(
        `/api/tasks/${encodeURIComponent(taskId)}/hurry`,
        { request_id: String(requestId || '') },
        { rejectOkFalse: true },
    );
}

/**
 * One act on a work's model: `set` a model for it, `follow` Main again, or leave a fallback by `return`, `wait` or
 * `keep`. The answer says when it applies (`applied`) and carries the work's fact (`lead`); a refusal rejects with
 * the server's `reason_code` and status on the error (card_model.js says it in the owner's words).
 * @param {string} taskId
 * @param {string} requestId  // a retry of the same act carries the same id
 * @param {Omit<Object, 'request_id'>} act — Python contract: `ouroboros/gateway/work_contracts.py::TaskModelRequest`.
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/work_contracts.py::TaskModelResponse`.
 */
export function taskModel(taskId, requestId, act) {
    return jsonPost(
        `/api/tasks/${encodeURIComponent(taskId)}/model`,
        { request_id: String(requestId || ''), ...act },
        { rejectOkFalse: true },
    );
}

/**
 * Owner Pause of a whole task tree (Batch4): the body is the stable request_id
 * (the same id on retry is idempotent) and this client's declaration that the
 * owner pressed it (`actor: "owner"`, no text), which the card words as "You
 * paused it" and which grants no power. Every shell that opens the core's own
 * page (a browser, the desktop window, the Telegram Mini App) sends it here. The answer
 * arrives after the root's durable fence landed; its `state` is `requested`
 * while members still settle, `paused` once saved, or `released` on replay
 * after that action was resumed. A 202 `latch_pending` answer is accepted
 * (the fence is durable) and the SAME id completes its queue latch. An
 * intentional new Pause uses a fresh id.
 * @param {string} taskId
 * @param {string} requestId
 */
export function pauseTask(taskId, requestId) {
    return jsonPost(
        `/api/tasks/${encodeURIComponent(taskId)}/pause`,
        { request_id: String(requestId || ''), actor: 'owner' },
        { rejectOkFalse: true },
    );
}

/**
 * Owner Continue of an interrupted root (Batch4): the body is ONLY the action
 * nonce the caller keeps across retries and reloads, so the same press answers
 * the same admission; a different nonce is a new press.
 * @param {string} taskId
 * @param {string} actionNonce
 */
export function continueTask(taskId, actionNonce) {
    return jsonPost(
        `/api/tasks/${encodeURIComponent(taskId)}/continue`,
        { action_nonce: String(actionNonce || '') },
        { rejectOkFalse: true, headers: APP_SETTINGS_ORIGIN },
    );
}

/**
 * Fetch one task's durable detail record, or null when unreachable — the
 * shared reconcile read used by the cancel/stop card flows.
 * @param {string} taskId
 * @returns {Promise<Object|null>} — Python contract: `ouroboros/gateway/contracts.py::TaskDetailResponse`.
 */
export async function fetchTaskDetail(taskId) {
    const resp = await apiFetch(`/api/tasks/${encodeURIComponent(taskId)}`);
    return (resp && typeof resp.json === 'function' && resp.ok !== false) ? resp.json() : null;
}

/**
 * Strict task-detail read: a genuinely absent record (404) is null and a failed read rejects, where the lenient
 * fetchTaskDetail above answers every failure with null for the reconcile flows that treat all misses alike.
 * `quizId` asks for that one question alone, with its room and wait.
 * @param {string} taskId
 * @returns {Promise<Object|null>} — Python contract: `ouroboros/gateway/contracts.py::TaskDetailResponse`.
 */
export async function fetchTaskDetailStrict(taskId, { signal, quizId } = {}) {
    const url = `/api/tasks/${encodeURIComponent(taskId)}`;
    const resp = await apiFetch(quizId ? `${url}?quiz_id=${encodeURIComponent(quizId)}` : url, signal ? { signal } : {});
    if (resp && typeof resp.json === 'function') {
        if (resp.ok !== false) return resp.json();
        if (resp.status === 404) return null;
    }
    const error = new Error(`task detail read failed (HTTP ${resp?.status ?? 'no response'})`);
    error.status = resp?.status;
    try { error.body = await resp.json(); } catch { /* Retain the HTTP failure without a readable body. */ }
    throw error;
}

export function cleanExtensionRoute(value) {
    const route = String(value || '').trim().replace(/^\/+/, '');
    const parts = route.split('/').filter(Boolean);
    if (!route || route.includes('\\') || parts.some((part) => part === '.' || part === '..')) {
        return '';
    }
    return parts.map(encodeURIComponent).join('/');
}

export function extensionRoutePrefix(skill) {
    return `/api/extensions/${encodeURIComponent(skill)}/`;
}

export function extensionRoutePath(skill, route, params = null) {
    const cleanRoute = cleanExtensionRoute(route);
    if (!cleanRoute) return '';
    const query = params instanceof URLSearchParams && String(params) ? `?${params}` : '';
    return `${extensionRoutePrefix(skill)}${cleanRoute}${query}`;
}

/**
 * Skill sources and their catalogs (one lifecycle for every source kind). The
 * catalog is served from the host's per-source cache and never waits for the
 * network; `refresh` asks the host to re-read its sources in the background.
 * Shapes: ouroboros/gateway/skill_source_contracts.py (fixtures: web/tests/fixtures/skills_v4/).
 */
const sourcePath = (id) => `/api/skill-sources/${encodeURIComponent(id)}`;
// Writes answer {ok:false, code, error} on refusal; the callers read that as a thrown error
// whose `body` keeps the typed refusal.
const STRICT = { rejectOkFalse: true };
/** @typedef {Object} SkillSourceChangeResponse — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillSourceChangeResponse`. */
export const skillSourcesApi = {
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillSourcesResponse`. */
    list: () => fetchJson('/api/skill-sources', { cache: 'no-store' }),
    /**
     * @param {Object} target — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillSourceProbeRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillSourceProbeResponse`.
     */
    probe: (target) => jsonPost('/api/skill-sources/probe', target),
    /**
     * @param {Object} source — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillSourceAddRequest`.
     * @returns {Promise<SkillSourceChangeResponse>}
     */
    add: (source) => jsonPost('/api/skill-sources', source, STRICT),
    /** Create or connect the owner's private GitHub repository (only on an explicit click). */
    mySkills: () => jsonPost('/api/skill-sources/my-skills', {}, STRICT),
    /**
     * @param {string} id
     * @param {Object} changes — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillSourceChangeRequest`.
     * @returns {Promise<SkillSourceChangeResponse>}
     */
    update: (id, changes) => jsonPost(sourcePath(id), changes, STRICT),
    /** @returns {Promise<SkillSourceChangeResponse>} */
    remove: (id) => jsonPost(`${sourcePath(id)}/remove`, {}, STRICT),
    /** @returns {Promise<SkillSourceChangeResponse>} */
    refresh: (id) => jsonPost(`${sourcePath(id)}/refresh`, {}, STRICT),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillCatalogResponse`. */
    catalog: ({ refresh = false } = {}) => fetchJson(`/api/skill-catalog${refresh ? '?refresh=1' : ''}`, { cache: 'no-store' }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillCatalogSearchResponse`. */
    search: ({ q = '', source = '', sort = '', cursor = '' } = {}, init = {}) => fetchJson(`/api/skill-catalog/search?${new URLSearchParams({ q, ...(source ? { source } : {}), ...(sort ? { sort } : {}), ...(cursor ? { cursor } : {}) })}`, { cache: 'no-store', ...init }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillCatalogItemDetailResponse`. */
    item: (sourceId, name, init = {}) => fetchJson(`/api/skill-catalog/item/${encodeURIComponent(sourceId)}/${encodeURIComponent(name)}`, { cache: 'no-store', ...init }),
    /**
     * `replace` confirms replacing the other skill of the same name.
     * The optional facts name the source and release shown on the card; `version` pins a registry release.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillCatalogInstallResponse`.
     */
    install: (id, { turnOnWhenReady = true, replace = false, expectedSourceKey, expectedDigest, version } = {}) => jsonPost('/api/skill-catalog/install', {
        id, turn_on_when_ready: turnOnWhenReady, ...(replace ? { replace: true } : {}),
        ...(expectedSourceKey ? { expected_source_key: expectedSourceKey } : {}),
        ...(expectedDigest ? { expected_digest: expectedDigest } : {}),
        ...(version ? { version } : {}),
    }, STRICT),
    /**
     * The exact candidate the owner saw (`digest`) against the local revision it was shown with
     * (`localDigest`): either one changing makes the host refuse instead of acting on a stale dialog.
     * @param {'replace'|'keep'|'merge'} mode
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillUpdateResponse`.
     */
    updateSkill: (name, mode, digest, localDigest = '', { skipReview = false, author = '', version = '' } = {}) => jsonPost(`/api/skills/${encodeURIComponent(name)}/update`,
        { mode, digest, ...(localDigest ? { local_digest: localDigest } : {}), ...(skipReview ? { skip_review: true } : {}), ...(author ? { author } : {}), ...(version ? { version } : {}) }, STRICT),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::SkillUninstallResponse`. */
    uninstallSkill: (name, shown = '') => jsonPost(`/api/skills/${encodeURIComponent(name)}/uninstall`, shown ? { expected_content_hash: shown } : {}, { ...STRICT, keepalive: true }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_source_contracts.py::StarterSkillsResponse`. */
    starterSkills: () => fetchJson('/api/onboarding/starter-skills', { cache: 'no-store' }),
};

export function updateStrategyForPlan(plan = {}) {
    if (!plan.available) return '';
    const kind = String(plan.kind || '');
    if (!['clean', 'conflicting'].includes(kind)) return '';
    return kind === 'clean' ? 'auto_merge' : 'assisted';
}

/** Storage actions may have started when the answer is cut: an unreadable OK body is an error, not a reply. */
const STORAGE_READ = { requireBody: true };

const updateCheckInFlight = new Map();

function hasUpdateStatus(body) {
    return typeof body?.available === 'boolean' || body?.managed === false || typeof body?.check_ok === 'boolean'
        || body?.update_tx?.active === true || body?.update_progress?.active === true;
}

function readUpdateStatus(body) {
    if (hasUpdateStatus(body)) return body;
    throw Object.assign(new Error('No update status in the response'), { unreadable: true });
}

function descriptionReply(body, latest) {
    const hasTask = typeof body?.task_id === 'string' && body.task_id.trim();
    if (hasTask && (body.status === 'queued' || (latest && body.status === 'writing'))) {
        // The task receipt stands on its own even if the accompanying status cannot refresh the page.
        return latest && !hasUpdateStatus(body.update) ? { ...body, update: null } : body;
    } else if (latest && ['check_failed', 'current', 'no_update'].includes(body?.status) && hasUpdateStatus(body.update)) {
        return body;
    }
    throw Object.assign(new Error('No usable description outcome in the response'), { unreadable: true });
}

export const apiClient = {
    harnessMaintenanceInventory,
    startHarnessMaintenance,
    harnessMaintenanceOperation,
    cancelHarnessMaintenance,
    /** Read a recent window, replay a room-bound page, or read around a task or exact row address.
     * Independently of socket readiness, a scoped document consumes only a match from the serving generation.
     * `requestedAt` is Date.now() at request time; later live question deliveries outrank these rows (chat_decision observe).
     * `tags` explain the read (`reason`, `mode`, `decision`, `detail`); the server only counts them. */
    chatHistory: async ({ chatId = 1, cursor = null, around = null, limit = null, repair = '', signal, tags = null } = {}) => {
        const requestedAt = Date.now();
        const readOrder = nextRevisionOrder();
        const scope = documentScope(globalThis.document);
        const params = new URLSearchParams();
        if (chatId !== 1) params.set('chat_id', String(chatId));
        if (cursor) params.set('cursor', cursor);
        if (around) params.set('around', around);  // `task:<id>` or canonical `row:…`
        if (limit !== null) for (const key of ['n_human', 'n_progress']) params.set(key, String(limit));
        if (repair) params.set('repair', repair);  // the `repairs` its caller applies (CLIENT_CONTRACT "Reading history")
        for (const name of ['reason', 'mode', 'decision', 'detail']) if (tags?.[name]) params.set(name, tags[name]);
        const query = params.toString();
        const data = await fetchJson(`/api/chat/history${query ? `?${query}` : ''}`, { cache: 'no-store', signal });
        const servingScope = provenScope(data?.profile_scope);
        if (scope && servingScope !== scope) {
            throw Object.assign(new Error('History does not belong to this data profile.'), { foreignProfile: true, servingScope });
        }
        return { ...data, requestedAt, readOrder };
    },
    /** While Main's history refuses for the Project registry: one read-only page of a saved room (`room_archive.py`),
     * oldest first; `before` is a page's `next_cursor`. Reads only: it acknowledges nothing.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/history_contracts.py::ChatArchiveResponse`. */
    chatArchive: ({ room = 'main', before = null, signal } = {}) => {
        const params = new URLSearchParams({ room: String(room) });
        if (before) params.set('before', before);
        return fetchJson(`/api/chat/archive?${params}`, { cache: 'no-store', signal });
    },
    /** One bounded read of a room's saved messages as candidates for the words `q`, newest first; `cursor` continues older.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/history_contracts.py::ChatSearchResponse`. */
    chatSearch: ({ chatId = 1, q = '', cursor = null, signal } = {}) => {
        const params = new URLSearchParams({ chat_id: String(chatId), q: String(q) });
        if (cursor) params.set('cursor', cursor);
        return fetchJson(`/api/chat/search?${params}`, { cache: 'no-store', signal });
    },
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/health_contracts.py::HealthResponse`. */
    health: () => fetchJson('/api/health', { cache: 'no-store' }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::StateResponse`. */
    state: () => readStateJson(),
    /** One composer file into the upload store. @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::UploadResponse`. */
    uploadChatAttachment: (file) => {
        const body = new FormData();
        body.append('file', file);
        return fetchJson('/api/chat/upload', { method: 'POST', body }, { rejectOkFalse: true });
    },
    settings: async (signal, read = fetchJson) => {
        const data = await read('/api/settings', { cache: 'no-store', signal }, { requireBody: true });
        if (data?._meta?.unreadable === true) throw Object.assign(new Error('Settings could not be read.'), { unreadable: true });
        return data;
    },
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/model_route_contracts.py::WebSearchRoute`. */
    webSearchPreview: (selection = {}) => fetchJson(
        `/api/settings?${new URLSearchParams({ websearch_preview: '1', ...selection })}`, { cache: 'no-store' }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/model_route_contracts.py::ResponseLimitPreview`. */
    responseLimitPreview: ({ model, local = false, account = '', role = 'main', window, window_from = '', window_account = '' }) => fetchJson(
        `/api/settings?${new URLSearchParams({ response_limit_preview: '1', model, local: String(Boolean(local)), account, role, ...(window === undefined ? {} : { window, window_from, window_account }) })}`,
        { cache: 'no-store' }),
    /** @param {{key: string}|{mcp_server_id: string, header_name?: string}} selector @returns {Promise<{value: string}>} */
    revealSettingsSecret: (selector) => jsonPost('/api/settings/secret', selector),
    /**
     * The integration-secret form's save (showSecretHitl's form): the owner's values go in this one
     * body to Settings and nowhere else, with `observed` (whether the form showed each key as set).
     * Reuse `request_id` only for unchanged values; an OK reply it cannot read is an unknown outcome.
     * @param {Object} payload — Python contract: `ouroboros/gateway/decision_contracts.py::SecretDecisionRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/decision_contracts.py::SecretDecisionResponse`.
     */
    saveSecretToken: (payload, options = {}) => jsonPost('/api/decisions/secret', payload, { requireBody: true, ...options }),
    /** Cancel the request: this request saves nothing and the waiting task learns secret_cancelled. */
    cancelSecretRequest: ({ request_id, decision_id }, options = {}) => jsonPost('/api/decisions/secret',
        { request_id, decision_id, action: 'cancel' }, options),
    /** What the form shows: whether each asked key is set (never a value), its readers and the request's state. */
    secretRequestStatus: ({ decision_id }, options = {}) => jsonPost('/api/decisions/secret',
        { decision_id, action: 'status' }, options),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contributions.py::UiPreferencesResponse`. */
    uiPreferences: (init = {}) => fetchJson('/api/ui/preferences', { cache: 'no-store', ...init }),
    saveUiPreferences: (payload) => jsonPost('/api/ui/preferences', payload),
    /** Live skill contributions (CLIENT_CONTRACT §11). @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contributions.py::UiContributionsResponse`. */
    uiContributions: (init = {}) => fetchJson('/api/ui/contributions', { cache: 'no-store', ...init }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/ui_i18n_contracts.py::UiI18nResponse`. */
    // `last`: the tag this window last showed, for a start that cannot read the settings which hold the choice.
    uiI18n: (last = '') => fetchJson('/api/ui/i18n', { cache: 'no-store', ...(last ? { headers: { 'X-Ouroboros-Language': last } } : {}) }, { requireBody: true }),
    /** @param {string|Object} payload — Python contract: `ouroboros/gateway/ui_i18n_contracts.py::UiI18nLanguageRequest`. */
    saveUiLanguage: (payload) => jsonPost('/api/ui/i18n/language', typeof payload === 'string' ? { language: payload } : payload),
    /** @param {Object} payload — Python contract: `ouroboros/gateway/ui_i18n_contracts.py::UiI18nMissingRequest`. */
    reportI18nMissing: (payload) => jsonPost('/api/ui/i18n/missing', payload),
    /** The holds this page found (holds.js). @param {Object} payload — Python contract: `ouroboros/gateway/card_contracts.py::UiHoldsRequest`. */
    reportUiHolds: (payload) => jsonPost('/api/ui/holds', payload),
    /** A running module widget's fault (widget_module.js). @param {Object} payload — Python contract: `ouroboros/gateway/widgets.py::WidgetFaultRequest`. */
    reportWidgetFault: (payload) => jsonPost('/api/widgets/fault', payload),
    importI18n: (memoryDocument) => jsonPost('/api/ui/i18n/import', memoryDocument),
    exportI18nUrl: (language = '') => `/api/ui/i18n/export${language ? `?language=${encodeURIComponent(language)}` : ''}`,
    regenerateI18n: (payload = {}) => jsonPost('/api/ui/i18n/regenerate', payload),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::DesktopAutostartResponse`. */
    desktopAutostart: (init = {}) => desktopSwitch('/api/desktop/autostart', init),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::DesktopAutostartResponse`. */
    setDesktopAutostart: (enabled) => desktopSwitch('/api/desktop/autostart', { enabled: Boolean(enabled) }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::DesktopAutostartResponse`. */
    desktopBackground: () => desktopSwitch('/api/desktop/background'),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::DesktopAutostartResponse`. */
    setDesktopBackground: (enabled) => desktopSwitch('/api/desktop/background', { enabled: Boolean(enabled) }),
    /** Windows hosting readiness on Settings → Host computer; `{supported: false}` off Windows. */
    windowsHostingStatus: (init = {}) => fetchJson('/api/windows-hosting/status', { cache: 'no-store', ...init }),
    /** Changes name `approval`: the preview (`windowsHostingPreview`, passive) the owner approved (desktop app on that PC, or a passkey). */
    setWindowsHosting: (enabled, force = false, approval = '') => jsonPost('/api/windows-hosting/enable', { enabled: Boolean(enabled), ...(force ? { force: true } : {}), approval: String(approval || '') }),
    /** 202 `{operation_id}`: one UAC prompt runs in the background; poll `windowsHostingStatus().operation`. */
    windowsHostingSetup: (payload = {}) => jsonPost('/api/windows-hosting/setup', payload),
    windowsHostingUndo: (approval = '') => jsonPost('/api/windows-hosting/undo', { approval: String(approval || '') }),
    windowsHostingAuthorizeKey: (key, approval = '') => jsonPost('/api/windows-hosting/authorize-key', { key: String(key || ''), approval: String(approval || '') }),
    windowsHostingPreview: (payload = {}) => jsonPost('/api/windows-hosting/preview', payload),
    windowsHostingPreviewState: (id) => fetchJson(`/api/windows-hosting/preview/${encodeURIComponent(String(id || ''))}`, { cache: 'no-store' }),
    windowsHostingCommands: (payload = {}) => jsonPost('/api/windows-hosting/commands', payload),
    githubOrigin: () => fetchJson('/api/settings/github-origin', { cache: 'no-store' }),
    githubOriginChange: (payload) => jsonPost('/api/settings/github-origin', payload, { headers: APP_SETTINGS_ORIGIN }),
    /** `headers`: the caller's declared origin (`APP_SETTINGS_ORIGIN` from the app's own pages). */
    saveSettings: (payload, { headers = {} } = {}) => fetchJson('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...headers },
        body: JSON.stringify(payload),
    }, { requireBody: true, rejectOkFalse: true }).then(data => {
        if (data?.saved === false) throw Object.assign(new Error(data.error || 'Settings were not saved.'), { body: data });
        if (data?.status === 'saved' || data?.ok === true || data?.no_changes === true || data?.receipt === 'unavailable'
                || (data?.changes && typeof data.changes === 'object' && !Array.isArray(data.changes))) return data;
        throw new Error('Unrecognized settings save reply.');
    }),
    /**
     * @param {Object} payload — Python contract: `ouroboros/gateway/contracts.py::OnboardingCompleteRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::OnboardingSubagentsPreviewResponse`.
     */
    previewOnboardingSubagents: (payload) => jsonPost('/api/onboarding/subagents/preview', payload),
    ownerRuntimeMode: (mode) => jsonPost('/api/owner/runtime-mode', { mode }),
    ownerAutoGrant: (enabled) => jsonPost('/api/owner/auto-grant', { enabled: Boolean(enabled) }),
    ownerContextMode: (mode) => jsonPost('/api/owner/context-mode', { mode }, { headers: APP_SETTINGS_ORIGIN }),
    /** Save room primary effort and ordered helper bounds. @param {Object} range — Python contract: `ouroboros/gateway/client_contracts.py::OwnerEffortRangeRequest`. */
    ownerEffortRange: (range) => jsonPost('/api/owner/effort-range', range),
    /** @param {Object} choice — Python contract: `ouroboros/gateway/client_contracts.py::OwnerSubagentsModeRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::OwnerSubagentsModeResponse`. */
    ownerSubagentsMode: (choice) => jsonPost('/api/owner/subagents-mode', choice),
    /** The room's model for new owner work. @param {Object} choice — Python contract: `ouroboros/gateway/work_contracts.py::OwnerChatModelRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/work_contracts.py::OwnerChatModelResponse`. */
    ownerChatModel: (choice) => jsonPost('/api/owner/chat-model', choice, { headers: APP_SETTINGS_ORIGIN }),
    /** Save the room's tier, or Main's own. Forward Main Ultrafast's confirmation-time read tokens with the tier.
     * @param {Object} choice — Python contract: `ouroboros/gateway/work_contracts.py::OwnerChatProcessingRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/work_contracts.py::OwnerChatProcessingResponse`. */
    ownerChatProcessing: (choice) => jsonPost('/api/owner/chat-processing', choice, { headers: APP_SETTINGS_ORIGIN }),
    /** A log's newest rows; `view` 'compact' bounds each row and keeps its `ts` and `type` (ouroboros/gateway/logs.py). */
    logsTail: (name, limit = 2000, view = '') => fetchJson(`/api/logs/${encodeURIComponent(name)}?limit=${encodeURIComponent(limit)}${view ? `&view=${encodeURIComponent(view)}` : ''}`, { cache: 'no-store' }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/model_route_contracts.py::ResponseLimitAckResponse`. */
    ownerCapabilityAck: (payload) => jsonPost('/api/owner/capability-ack', payload),
    /**
     * @param {Object} payload — Python contract: `ouroboros/gateway/contracts.py::ProviderTestRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::ProviderTestResponse`.
     */
    providerTest: (payload, { signal } = {}) => fetchJson('/api/providers/test',
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal }),
    /** Saved remote engines with this installation's last observation of each; no host contact, no token. `runs`: the
     *  run ids a room's cards show, each answered by id with where its recorded run runs and its own session. */
    engineConnections: ({ runs = [], signal = null } = {}) => fetchJson(`/api/engine-connections${runs.length
        ? `?${new URLSearchParams({ runs: runs.join(',') })}` : ''}`, { cache: 'no-store', ...(signal ? { signal } : {}) }),
    /** Attach-only Check of one saved remote engine; a refusal answers `ok: false` with its typed code. */
    engineConnectionCheck: (name) => jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/check`, {}),
    /** One tiny read-only session there: the owner's trust goes with it, bound to the store and SSH principal it proved. */
    engineConnectionTestSession: (name, harness, store, principal) => jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/test-session`,
        { harness, trusted: true, store, principal }),
    /** Claudexor's own read of an install there: empty (with what it would install), installed or blocked. */
    engineConnectionPreflight: (name) => jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/preflight`, {}),
    /** Install Claudexor on an empty server: the owner's explicit press for the preflight shown (its digest). */
    engineConnectionInstall: (name, digest) => jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/install`,
        { confirm: true, digest }),
    /** A trusted computer's silence interval for NEW sessions: `{period_sec, if_unchanged: {three settings tokens}}`; answers `{period_sec}`. */
    engineConnectionSilentPeriod: (name, payload) => jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/silent-period`,
        payload, { headers: APP_SETTINGS_ORIGIN }),
    /** Request closure of the local tunnel without asking the remote engine or its runs to stop. */
    engineConnectionDisconnect: (name) => jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/disconnect`, {}),
    /** A connected remote engine's sources, models and agent harnesses (`state: offline` while no tunnel is open). */
    engineConnectionCatalog: (name) => fetchJson(`/api/engine-connections/${encodeURIComponent(name)}/catalog`, { cache: 'no-store' }),
    /** Concrete Host aliases of this computer's ~/.ssh/config, for Add computer's Host field. */
    engineSshHosts: () => fetchJson('/api/engine-connections/ssh-hosts', { cache: 'no-store' }),
    /** "If MacBook Pro goes silent" for one running remote session: `{policy, finish_until?}`, applied at once. */
    remoteSessionPermission: (invocation, payload) => jsonPost(`/api/remote-sessions/${encodeURIComponent(invocation)}/permission`, payload),
    /** Let a remote session's files still on its computer go. */
    remoteSessionReleaseCopy: (invocation) => jsonPost(`/api/remote-sessions/${encodeURIComponent(invocation)}/release-copy`, {}),
    extensions: (init = {}) => fetchJson('/api/extensions', { cache: 'no-store', ...init }),
    /**
     * Widgets page cards: live extension UI tabs projected from the loader
     * snapshot (no skill discovery), each stamped with the owning skill's
     * payload `revision`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/widgets.py::WidgetsResponse`.
     */
    widgets: (init = {}) => fetchJson('/api/widgets', { cache: 'no-store', ...init }),
    skillPublishPreflight,
    createTask,
    skillLifecycleQueue: ({ signal } = {}) => withinRequestLifetime(
        (transport) => fetchJson('/api/skills/lifecycle-queue', { cache: 'no-store', signal: transport }), { signal }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::SkillDeleteResponse`. */
    deleteSkill: (skill, payloadRoot, expectedContentHash = '') => jsonPost(`/api/skills/${encodeURIComponent(skill)}/delete`, {
        payload_root: payloadRoot,
        ...(expectedContentHash ? { expected_content_hash: expectedContentHash } : {}),
    }, { headers: { Prefer: 'respond-async' } }),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_mcp_contracts.py::SkillMcpConnectPreviewResponse`. */
    skillMcpConnectPreview: (skill) => fetchJson(`/api/skills/${encodeURIComponent(skill)}/mcp-connect`, { cache: 'no-store' }),
    /**
     * @param {string} skill
     * @param {Object} body — Python contract: `ouroboros/gateway/skill_mcp_contracts.py::SkillMcpConnectRequest`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/skill_mcp_contracts.py::SkillMcpConnectResponse` or `ouroboros/gateway/skill_mcp_contracts.py::SkillMcpConnectPending`.
     */
    skillMcpConnect: (skill, body) => jsonPost(`/api/skills/${encodeURIComponent(skill)}/mcp-connect`, body,
        { headers: { Prefer: 'respond-async' } }),
    skillGrants: (skill, items, expectedContentHash = '', enableAfterGrant = false) => jsonPost(`/api/skills/${encodeURIComponent(skill)}/grants`, {
        items, ...(expectedContentHash ? { expected_content_hash: expectedContentHash } : {}),
        ...(enableAfterGrant ? { enable_after_grant: true } : {}),
    }, { headers: { Prefer: 'respond-async' } }),
    /** Every active and deleting Project (Costs, Show all and older servers).
     *  @returns {Promise<Object>} — Python contract: `ouroboros/gateway/client_contracts.py::ProjectListResponse`. */
    projectList: ({ signal } = {}) => fetchJson('/api/projects?all=1', { cache: 'no-store', signal }),
    /** ProjectPageRequest → ProjectPageResponse. Refuse redirects so only this endpoint can signal an older server. */
    projectPage: (request, { signal } = {}) => fetchJson('/api/projects/page', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request), signal, redirect: 'error',
    }, { requireBody: true }),
    /** Daily spend and span total for project:<id>, main or unassigned (7 or 30 days), independent of page totals.
     *  @returns {Promise<Object>} — Python contract: `ouroboros/gateway/management_contracts.py::CostProjectDaysResponse`. */
    costProjectDays: (selector, days, { signal } = {}) => fetchJson(`/api/cost-breakdown?${new URLSearchParams({
        view: 'project_days', project_days: selector, days: String(days) })}`, { cache: 'no-store', signal }),
    /** One Project by its id while active or deleting; an empty list when it is neither.
     *  @returns {Promise<Object>} — Python contract: `ouroboros/gateway/client_contracts.py::ProjectListResponse`. */
    projectById: (projectId) => fetchJson(`/api/projects?id=${encodeURIComponent(projectId)}`, { cache: 'no-store' }),
    /** `id` and `name` are optional; the server owns the default destination (leave `id` out for it).
     *  @param {string} taskId @param {string=} id @param {string=} name */
    projectFromTask: (taskId, id, name) => jsonPost('/api/projects/from-task',
        { task_id: taskId, ...(id ? { id } : {}), ...(name ? { name } : {}) }),
    /** @param {Object} payload — Python contract: `ouroboros/gateway/contracts.py::ProjectCreateRequest`. */
    projectCreate: (payload) => jsonPost('/api/projects', payload),
    projectUpdate: (projectId, update) => jsonPost(`/api/projects/${encodeURIComponent(projectId)}/update`,
        typeof update === 'string' ? { name: update } : update),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::ProjectDeleteResponse`. */
    projectDelete: (projectId) => jsonPost(`/api/projects/${encodeURIComponent(projectId)}/delete`, {}),
    /** One Project's working folder as one look finds it (the only read that inspects a folder).
     *  @returns {Promise<Object>} — Python contract: `ouroboros/gateway/project_folder_contracts.py::ProjectFolderResponse`. */
    projectFolder: (projectId) => fetchJson(`/api/projects/${encodeURIComponent(projectId)}/folder`, { cache: 'no-store' }),
    /** @param {Object} change — Python contract: `ouroboros/gateway/project_folder_contracts.py::ProjectFolderRequest`.
     *  @returns {Promise<Object>} — Python contract: `ouroboros/gateway/project_folder_contracts.py::ProjectFolderResponse`. */
    projectFolderChange: (projectId, change) => jsonPost(`/api/projects/${encodeURIComponent(projectId)}/folder`, change),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/project_folder_contracts.py::FsDirsResponse`. */
    fsDirs: (path = '') => fetchJson(`/api/fs/dirs${path ? `?path=${encodeURIComponent(path)}` : ''}`, { cache: 'no-store' }),
    /**
     * Dashboard storage: the saved count, the running count's progress and fresh free space, read
     * passively (no walk, no write); `count` names the finished count this client already holds.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    storage: ({ count = '', ...init } = {}) => fetchJson(
        `/api/storage${count ? `?count=${encodeURIComponent(count)}` : ''}`, { cache: 'no-store', ...init }, STORAGE_READ,
    ),
    /**
     * Start one complete count in the server's child, or join the running one (202 either way).
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    measureStorage: () => jsonPost('/api/storage/measure', {}, STORAGE_READ),
    /**
     * Stop the running count; the saved count stays.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    cancelStorageMeasure: () => jsonPost('/api/storage/measure/cancel', {}, STORAGE_READ),
    /**
     * List, without sizes or side effects, the finished work the app's own retirers would remove now (202; a second
     * preview joins the running one).
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    previewStorageFree: () => jsonPost('/api/storage/free/preview', {}, STORAGE_READ),
    /** Count just this plan's sizes (202; see `started` and `reason`). The next `revision` keeps ids and choices.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`. */
    measureStorageFree: (plan) => jsonPost('/api/storage/free/measure', { plan }, STORAGE_READ),
    /**
     * Free exactly what the named plan previewed and the owner chose (202; `started` and `reason` say whether it ran),
     * in one of two forms: `{groups}`, the chosen whole groups, or `{items}`, these items of the ordinary pool by their
     * ids (one bad id refuses the whole request). Never resent after a dropped connection.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    freeStorage: (plan, { groups, items }) => jsonPost('/api/storage/free', groups ? { plan, groups } : { plan, items }, STORAGE_READ),
    /**
     * Discard, whole, exactly these finished copies of the plan's `view=manual` list, each chosen by the owner (202;
     * `started` and `reason` say whether it ran). The form is its own: it carries no `items` or `groups`. `acceptLoss`
     * is `true` only after the owner was told the whole copy goes with whatever is not proven saved in it; the server
     * refuses anything else as `loss_not_accepted`, and a `version` other than that of the `view=manual` page the
     * confirmation read (`free.version`; none to a server without it) as `view_changed`. Never resent after a dropped connection.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    freeStorageManual: (plan, manual, acceptLoss, version = '') => jsonPost('/api/storage/free',
        { plan, manual, accept_loss: acceptLoss === true, ...(version ? { version } : {}) }, STORAGE_READ),
    /**
     * One page of a plan's list: the pool, what it leaves out, the finished copies discarded by hand, or the outcomes of its run. `version` comes from
     * the first page and goes on every next one; a 409 `view_changed` means start again from `cursor=0`.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage_free_view.py::StorageFreeItemsResponse`.
     */
    storageFreeItems: ({ plan, view, cursor = 0, limit = 100, version = '', ...init }) => {
        const query = new URLSearchParams({ plan, view, cursor: String(cursor), limit: String(limit) });
        if (version) query.set('version', version);
        return fetchJson(`/api/storage/free/items?${query}`, { cache: 'no-store', ...init }, STORAGE_READ);
    },
    /**
     * Stop the listing, the size count (the plan stays) or the run; what was freed stays freed. `operation` is the
     * `free.operation` this page saw, so a late Stop never reaches a later one; without it the Stop is unqualified.
     * @returns {Promise<Object>} — Python contract: `ouroboros/storage.py::StorageResponse`.
     */
    cancelStorageFree: (operation = '') => jsonPost('/api/storage/free/cancel', operation ? { operation } : {}, STORAGE_READ),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/management_contracts.py::UpdateStatusResponse`. */
    updateStatus: (init = {}) => fetchJson('/api/update/status', { cache: 'no-store', ...init }, { requireBody: true }).then(readUpdateStatus),
    /**
     * The dashboard and sidebar share an in-flight check for the same selection; a different selection fetches its own answer.
     * @param {string} [selection] — the caller's last observed `update_channel`, or '' if unknown.
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/management_contracts.py::UpdateStatusResponse`.
     */
    updateCheck: (selection = '') => {
        const key = String(selection || '');
        let pending = updateCheckInFlight.get(key);
        if (!pending) {
            pending = jsonPost('/api/update/check', {}, { requireBody: true })
                .then(readUpdateStatus).finally(() => updateCheckInFlight.delete(key));
            updateCheckInFlight.set(key, pending);
        }
        return pending;
    },
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/update_contracts.py::UpdatePreflightResponse`. */
    updatePreflight: () => jsonPost('/api/update/preflight', {}),
    /** What a version change does to sessions on connected computers: `{supported, lines}`; no `target` = the update's.
     *  `engine` (Restore only) adds this computer's own engine: one attach-only handshake Update and Replace never pay. */
    updateRemoteImpact: (target = '', { engine = false } = {}) => {
        const query = new URLSearchParams({ ...(target ? { target } : {}), ...(engine ? { engine: '1' } : {}) }).toString();
        return fetchJson(`/api/update/remote-impact${query ? `?${query}` : ''}`, { cache: 'no-store' });
    },
    /**
     * Write/Rewrite asks one ordinary Main task for this exact range. An unreadable answer has no HTTP status;
     * the press reports an unknown outcome because the server may already have admitted the writer.
     * @param {'write'|'rewrite'} mode
     * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/update_contracts.py::UpdateDescriptionResponse`.
     */
    updateDescription: (mode, key = {}) => jsonPost('/api/update/description', {
        mode, base_sha: String(key.base_sha || ''), target_sha: String(key.target_sha || ''),
    }, { requireBody: true }).then(body => descriptionReply(body, false)),
    /**
     * Check and describe: the server checks the channel, then asks for the range that check found at most once.
     * A usable task receipt survives an unreadable update snapshot; only its update field becomes null.
     * @returns {Promise<Omit<Object, 'update'> & {update: Object|null}>} — Python contract: `ouroboros/gateway/update_contracts.py::UpdateDescriptionLatestResponse`.
     */
    updateDescribeLatest: () => jsonPost('/api/update/description', { mode: 'latest' }, { requireBody: true })
        .then(body => descriptionReply(body, true)),
    /**
     * Describe this update: the offer the page shows, by its four fields, with no fetch (works offline). Answers
     * as Check and describe does; 409 `offer_changed` once that offer is no longer the last check's.
     * @returns {Promise<Omit<Object, 'update'> & {update: Object|null}>} — Python contract: `ouroboros/gateway/update_contracts.py::UpdateDescriptionLatestResponse`.
     */
    updateDescribeOffer: (key = {}) => jsonPost('/api/update/description', {
        mode: 'offer', ...Object.fromEntries(['base_sha', 'target_sha', 'update_channel', 'target_ref']
            .map(name => [name, String(key[name] || '')])),
    }, { requireBody: true }).then(body => descriptionReply(body, true)),
    /** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/update_contracts.py::UpdateApplySuccessResponse`. */
    updateApply: (strategy, plan = {}, { confirmRecovery = false } = {}) => jsonPost('/api/update/apply', {
        strategy,
        expected_base_sha: String(plan.base_sha || ''),
        expected_target_sha: String(plan.target_sha || ''),
        ...(confirmRecovery ? { confirm_recovery: true } : {}),
    }, { requireBody: true, rejectOkFalse: true }).then(body => {
        if (body?.status === 'manual' && strategy === 'manual') return body;
        if (body?.status === 'restart_required' || (body?.status === 'ok' && body.restarting === true)) return body;
        if (body?.status === 'assisted_started' && strategy !== 'replace') return body;
        throw Object.assign(new Error('No usable update outcome in the response'), { unreadable: true });
    }),
};

/** Read-only import preview. Values return only to this Settings draft; this never saves or connects.
 * @param {Object} payload — Python contract: `ouroboros/gateway/mcp_import_contracts.py::MCPImportPreviewRequest`.
 * @param {AbortSignal=} signal
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/mcp_import_contracts.py::MCPImportPreviewResponse`.
 */
export function previewMcpImport(payload, signal) {
    return fetchJson('/api/mcp/import/preview', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload), signal,
    });
}

/** Passive saved review history; no review or regeneration is dispatched. */
export function getTaskReviewHistory(taskId, offset = 0) {
    return fetchJson(`/api/tasks/${encodeURIComponent(taskId)}/reviews?offset=${Number(offset) || 0}`);
}

/** Exact saved source selected by the owning task/record/seat, never a file path. */
export function taskReviewSourceUrl(taskId, recordId, seatId, source = {}) {
    const query = new URLSearchParams({ role: source.role || 'response', part: source.part || '', sha256: source.sha256 || '', domain: source.domain || 'ledger' });
    return `/api/tasks/${encodeURIComponent(taskId)}/reviews/${encodeURIComponent(recordId)}/${encodeURIComponent(seatId)}?${query}`;
}

/** A task's saved Skill review as normalized text: Read and Download share it; the server checks the task owns it. */
export function taskSkillReviewSourceUrl(taskId, jobOrRecordId, skill) {
    const query = new URLSearchParams({ skill: String(skill || ''), format: 'text' });
    return `/api/tasks/${encodeURIComponent(taskId)}/reviews/skill/${encodeURIComponent(jobOrRecordId)}?${query}`;
}
