// Task-local model access recovery. The host owns waits, revisions and the
// application of an action; this view only preserves and presents those facts.
import { APP_SETTINGS_ORIGIN, apiClient, fetchJson, fetchTaskDetailStrict, jsonPost } from './api_client.js';
import { claudexorStatus } from './claudexor_status_store.js';
import { resourceSettingsRow } from './account_resources.js';
import { startLogin } from './harness_accounts.js';
import { createModelRolesEditor, MODEL_ACCOUNTS_KEY, modelRolesHost, parseModelSource } from './model_roles.js';
import { API_PROVIDER_CREDENTIAL_KEYS, apiProviderLabel, MODEL_PROCESSING_PREFERENCES_KEY, routeModelFields } from './route_editor_primitives.js';
import { adoptConnectionLabels, connectionLabel, routeConnectionId } from './connection_labels.js';
import { desiredLiveCardPhase, setLiveCardPhase } from './task_phase_chip.js';
import { taskDoneIsTerminal } from './log_events.js';
import { CONFIRMATION_FIELD, confirmRecipients, withRecipients } from './recipient_disclosure.js';
import { CONNECTIONS_KEY, connectionRows, keyPath } from './settings_connections.js';
import { enginePath } from './settings_engine_connections.js';
import { KIMI_CODE, kimiPlan } from './kimi_code_preset.js';
import { fmt, tx, withPassiveLookups } from './i18n.js';
import { linkify } from './chat_markdown.js';

/** Settings deep-link path for an API ``connection_id`` (``openrouter`` or ``openrouter@name``); empty for non-API rows. */
export function connectionSettingsPath(connectionId = '') {
    const raw = String(connectionId || '').trim();
    if (!raw || raw.startsWith('claudexor')) return '';
    const at = raw.indexOf('@');
    const kind = at > 0 ? raw.slice(0, at) : raw;
    const name = at > 0 ? raw.slice(at + 1) : '';
    return kind ? keyPath(kind, name) : '';
}

function quotaSettings(row) {
    if (row.reason !== 'quota' || (row.access_reason ?? row.reason) !== 'quota'
        || row.availability_observation === 'unavailable' || row.managed === true || !row.credential_harness
        || !parseModelSource(row.model).source.startsWith('subscription:')) return null;
    return { path: `accounts/${encodeURIComponent(row.credential_harness)}`,
        row: row.pinned_credential_profile_id ? resourceSettingsRow(row.pinned_credential_profile_id) : '' };
}

/** Named rows supply plan labels without credentials or addresses. The already-masked flat fields support older
 *  reads without connection metadata. The call's captured tier is for prices only, never saved. */
export function pickerDocument(settings = {}, row = {}) {
    const rows = settings[CONNECTIONS_KEY];
    return { ...Object.fromEntries(API_PROVIDER_CREDENTIAL_KEYS.filter(key => key in settings).map(key => [key, settings[key]])),
        _meta: { connections: settings._meta?.connections },
        [CONNECTIONS_KEY]: rows === undefined ? undefined : connectionRows(rows)
            .map(({ kind, name, label, enabled, profile }) => ({ kind, name, label, enabled, profile })),
        model: row.model, [MODEL_ACCOUNTS_KEY]: { main: row.credential_profile_id || '' },
        [MODEL_PROCESSING_PREFERENCES_KEY]: { main: String(row.processing_preference || '') } };
}

export function modelWaitRoleLabel(role = '', localize = false) {
    // `lead` is a work on a model of its own (its room's, or one the owner gave it): no Settings slot (CLIENT_CONTRACT §5).
    const labels = { main: 'Main', light: 'Light', vision: 'Vision', consciousness: 'Consciousness',
        safety: 'Safety Supervisor', deep_review: 'Deep self-review', websearch: 'Web search', lead: 'This work\'s model' };
    if (Object.hasOwn(labels, role)) return localize ? tx(labels[role]) : labels[role];
    const [kind, ...identity] = String(role).split(':');
    const suffix = identity.join(':');
    if (kind === 'fallback' && /^\d+$/.test(suffix)) return localize ? fmt('Fallback {index}', { index: Number(suffix) + 1 }) : `Fallback ${Number(suffix) + 1}`;
    if (kind === 'reviewer') return localize ? fmt('Reviewer · {name}', { name: suffix }) : `Reviewer · ${suffix}`;
    if (kind === 'subagent') return localize ? fmt('Subagent · {name}', { name: suffix }) : `Subagent · ${suffix}`;
    return role ? String(role) : localize ? tx('Model') : 'Model';
}

/** A typed API key refusal's words (a wait's `refusal_code`, a fallback's `cause`); '' for any other code. */
export function apiKeyRefusalLabel(code) {
    return code === 'api_key_auth' ? 'API key rejected' : code === 'api_key_billing' ? 'Provider declined billing' : '';
}

/** A wait's reason as its row names it; `''` proves no cause, and `observesAccess` false watches no access
 *  return: both wait on provider access. A work's card says a fallback's cause in the same words (card_model.js). */
export function modelWaitReasonLabel(reason, observesAccess = true) {
    return reason === 'connection_unavailable' ? 'Key unavailable' : !reason || !observesAccess ? 'Waiting for provider access'
        : reason === 'auth_quota' ? 'Waiting for access' : reason === 'unavailable' ? 'Waiting for an account'
            : reason === 'auth' ? 'Sign-in required' : 'Waiting for quota';
}

/** Host wait reasons: `unavailable` is an engine-dated pool refusal, neither quota nor sign-in;
 *  `connection_unavailable`: the API key the route names is turned off or removed in Accounts. */
export const MODEL_WAIT_REASONS = ['quota', 'auth', 'auth_quota', 'unavailable', 'connection_unavailable'];

const sameWait = (left, right) => left?.wait_id === right.wait_id && left.task_attempt === right.task_attempt
    && (left.model_wait_owner_id || '') === (right.model_wait_owner_id || '')
    && left.review_operation?.retry_key === right.review_operation?.retry_key
    && left.review_operation?.slot_id === right.review_operation?.slot_id;

/** A late snapshot cannot rewind a row or reopen a resolved wait episode. */
export function mergeModelWaits(previous = {}, incoming = {}) {
    const result = { ...previous };
    for (const [id, row] of Object.entries(incoming || {})) {
        if (!row || row.wait_id !== id || !Number.isInteger(row.revision) || row.revision < 1
            || !Number.isInteger(row.task_attempt) || row.task_attempt < 1
            || !['waiting', 'resolved'].includes(row.state) || !MODEL_WAIT_REASONS.includes(row.reason)) continue;
        const prior = result[id];
        if (prior && (!sameWait(prior, row) || prior.revision > row.revision)) continue;
        if (prior?.state === 'resolved') {
            // A review can apply before its Settings write lands. Learn only that receipt, never reopen the wait.
            if (row.state === 'resolved' && row.revision === prior.revision && row.saved_request_id
                && row.saved_request_id === prior.applied_request_id && row.saved_request_id !== prior.saved_request_id) {
                result[id] = { ...prior, saved_request_id: row.saved_request_id };
            }
            continue;
        }
        if (prior?.revision === row.revision) {
            // Acceptance adds a pending action without pretending the worker
            // applied it. An equal-revision stale snapshot cannot erase it.
            if ((!prior.pending_action && row.pending_action?.request_id)
                || (row.saved_request_id && prior.pending_action?.request_id === row.saved_request_id
                    && row.pending_action?.request_id === row.saved_request_id)) result[id] = { ...row };
            continue;
        }
        result[id] = { ...row };
    }
    return result;
}

const liveReviewWait = (row) => row?.review_operation?.owner_id
    && row.review_operation.owner_id === row.model_wait_owner_id
    && row.review_operation.retry_key && row.review_operation.slot_id;

const liveWait = (row, finished, attempt) => row.state === 'waiting' && row.task_attempt === attempt
    && (!finished || liveReviewWait(row));

const sameWaitingRow = (row, current) => Boolean(row && current?.state === 'waiting'
    && sameWait(row, current) && row.revision === current.revision);

// Inert holds the same editor, including the keyboard's place. Restore focus only if the hold took
// it and no other field or control now has it. Hidden copies never take back focus.
const heldFocus = new WeakMap();
const waitNotices = new WeakMap();
export function setWaitInert(node, inert) {
    if (node.inert === inert) return false;
    const doc = node.ownerDocument || document;
    if (inert && node.contains(doc.activeElement)) heldFocus.set(node, doc.activeElement);
    node.inert = inert;
    if (!inert) {
        const focused = heldFocus.get(node);
        heldFocus.delete(node);
        if (!node.hidden && focused?.isConnected && doc.activeElement === doc.body) focused.focus({ preventScroll: true });
    }
    waitNotices.get(node)?.();
    return true;
}

export function activeModelWaits(waits = {}, finished = false, currentAttempt = 0) {
    const rows = Object.values(waits);
    const attempt = currentAttempt || Math.max(0, ...rows.map((row) => row.task_attempt));
    return rows.filter(row => liveWait(row, finished, attempt));
}

export function modelWaitAction(taskId, row, action, fields, requestId) {
    const body = { request_id: requestId, decision_id: `model_wait:${taskId}:${row.wait_id}`,
        revision: row.revision, action };
    if (action === 'auto_continue') {
        if (typeof fields.auto_continue !== 'boolean') throw new Error('Choose whether to continue automatically.');
        body.auto_continue = fields.auto_continue;
    } else if (action === 'switch') {
        if (!String(fields.model || '').trim()) throw new Error('Choose a replacement model.');
        Object.assign(body, { model: String(fields.model).trim(),
            credential_profile_id: String(fields.credential_profile_id || ''),
            use_local: fields.use_local === true, persist_role: fields.persist_role === true });
    } else if (action !== 'retry') throw new Error('Unknown subscription recovery action.');
    return body;
}

/** A reload or another tab repeats the accepted request exactly. Its recipient is held and rechecked by the host. */
export function pendingRequest(taskId, row) {
    const body = { ...row.pending_action, decision_id: `model_wait:${taskId}:${row.wait_id}` };
    delete body.recipient;
    return body;
}

/** The card's own decision POST declares the app (api_client.APP_SETTINGS_ORIGIN): a model it saves in Settings is
 *  recorded like the Settings page's own Save, without a row in Main. */
export const sendModelWaitDecision = (body) => jsonPost('/api/decisions', body,
    { rejectOkFalse: true, headers: APP_SETTINGS_ORIGIN });

/** One decision POST. A switch to a model on a server engine is first refused with what would go there; the owner's
 *  answer in the shared dialog sends the same decision again with it (recipient_disclosure.js), and a declined one
 *  sends nothing more. `remember(sent)` keeps the request actually sent, for its own retry. */
export function sendDecision(body, { send = sendModelWaitDecision, confirm, remember = () => {} } = {}) {
    return withRecipients((confirmation) => {
        const sent = confirmation ? { ...body, [CONFIRMATION_FIELD]: confirmation } : body;
        remember(sent);
        return send(sent);
    }, confirm ? { ask: confirm } : {});
}

const requestIdentity = () => globalThis.crypto?.randomUUID?.()
    || `model-wait-${Date.now()}-${Math.random().toString(16).slice(2)}`;

// A named engine's account belongs to that computer, even when the same name is saved here.
const signInEngine = row => routeModelFields({ target_id: row.model }).engine;

/** The wait card changes only the model. Moving Main's Ultrafast needs a confirmed destination. */
export const MAIN_KEEPS_TIER = "Changing connections clears Main's Fast setting. To move Ultrafast to another model or account, confirm it in Settings › Models. Uncheck this option to leave Settings unchanged.";

const CHOICE_NOT_ACCEPTED = 'Your choice was not accepted.';
const CHOICE_NOT_SENT = 'Your choice was not sent.';
const SENDING_CHOICE = 'Sending your choice…';

const savedFor = (row, id, outcome) => id && row.saved_request_id === id ? true
    : id && outcome?.request_id === id ? outcome.saved : undefined;

/** A failed or unconfirmed Settings save, told when the wait ends; '' otherwise. */
export function unsavedPersistenceNotice(row, outcome, ended = row?.state === 'resolved') {
    if (!row || !outcome || !ended || savedFor(row, outcome.request_id, outcome) === true) return '';
    const applied = Boolean(outcome.request_id) && row.applied_request_id === outcome.request_id;
    return `${modelWaitRoleLabel(row.role)}: ${applied ? 'model change applied' : 'model wait ended'}; `
        + (outcome.saved === false ? 'it was not saved in Settings.' : outcome.saved === null
            ? 'whether it was saved in Settings is unconfirmed.' : 'no Settings save confirmation was received.');
}

function pendingChoice(row) {
    const action = row.pending_action;
    return action?.request_id && action.request_id !== row.applied_request_id ? action : null;
}

function competingChoiceWords(row, choice) {
    const failure = choice.failure;
    if (failure?.declined && !choice.persisted) return null;
    if (choice.sending) return () => tx(SENDING_CHOICE);
    const saved = savedFor(row, choice.body.request_id, choice.persisted);
    const refused = failure?.winnerId || failure?.refused;
    const lines = [refused ? CHOICE_NOT_ACCEPTED : saved == null && 'Your choice is unconfirmed.',
        saved === true && 'Your choice was saved in Settings.',
        saved === false && !refused && 'Your choice was not saved in Settings.',
        refused && saved === null && 'Its Settings save is unconfirmed.'].filter(Boolean);
    const detail = refused && !failure.winnerId && failure.message;
    return lines.length || detail ? () => [...lines.map((line) => tx(line)), noticeWords(detail)].filter(Boolean).join(' ') : null;
}

const noticeWords = (words) => (typeof words === 'function' ? words() : words);

/** The live row owns what's owed; a POST failure speaks only for its own request and observed revision. */
function decisionView(taskId, row, view) {
    const pending = pendingChoice(row);
    const { choice, replay } = view;
    const request = replay || choice;
    const { body: sent, failure, persisted } = request || {};
    const same = pending && pending.request_id === sent?.request_id;
    const sending = Boolean(request?.sending && sent.request_id !== row.applied_request_id && (same || row.revision <= sent.revision));
    const currentFailure = failure && sent.request_id !== row.applied_request_id
        && (same || (!pending && row.revision <= failure.revision)) ? failure : null;
    const id = pending?.request_id || (currentFailure ? sent.request_id : '');
    const saved = savedFor(row, id, persisted);
    const saveWords = saved === true ? 'Settings saved.' : sending ? '' : saved === false ? 'Settings were not saved.'
        : saved === null ? 'Settings save is unconfirmed.' : id && id === persisted?.request_id
            ? 'No Settings save confirmation was received.' : '';
    const unconfirmed = currentFailure?.reason === 'model_wait_settings_unconfirmed';
    const repeat = unconfirmed && saved !== true ? null
        : pending ? (!same ? pendingRequest(taskId, row) : currentFailure ? sent : null)
            : currentFailure?.retry && row.revision === sent.revision ? sent : null;
    // The local refusal to send and the host's acceptance can arrive in either order.
    const withheld = view.withheld?.revision === row.revision ? view.withheld : null;
    const notSent = withheld?.choice ? CHOICE_NOT_SENT : '';
    const winnerId = choice?.failure?.winnerId;
    const competing = pending && choice && pending.request_id !== choice.body.request_id
        && choice.body.request_id !== row.applied_request_id
        && (winnerId ? pending.request_id === winnerId : pending.revision === choice.body.revision)
        ? competingChoiceWords(row, choice) : null;
    const earlier = notSent && pending?.revision === row.revision ? () => tx(notSent) : competing;
    const warning = ((unconfirmed && saved === true) || currentFailure?.winnerId ? '' : currentFailure?.message) || view.error;
    return { pending, repeat, sent, sending, warning, saveWords, withheld, notSent, earlier, retryingEarlier: earlier && same && sending };
}

export function isModelWaitReference(value) {
    return value?.type === 'task_model_wait' || value?.system_type === 'task_model_wait';
}

/**
 * One controller per chat; one keyed view per wait inside the existing card.
 * A wait can materialize its real task card, never an invented identity; its open/closed state feeds the block predicate.
 * No polling, timer, login job or task lifecycle is owned by this component.
 */
export function createModelWaitController({ chatId, getRecord, onDomWrite = (fn) => fn(),
    onChange = () => {}, openSettings = () => {}, login = startLogin, notify = () => {},
    includeWait = () => true,
    read = fetchJson, readDetail = fetchTaskDetailStrict, send = sendModelWaitDecision,
    // What a switch to a model on a server engine would send there is confirmed before the claim (remote_recipients).
    confirm = (preview) => confirmRecipients({ preview, confirmLabel: 'Confirm and switch' }),
    store = claudexorStatus, doc = () => document } = {}) {
    const tasks = new Map();
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    let destroyed = false;
    let serial = 0;
    let settingsPromise = null;
    const readAbort = new AbortController();
    const inProject = chatId > 1;
    let roomActivities = new Map(), roomMembers = new Map();
    const reviewPortal = (taskId, row) => chatId === 1 && liveReviewWait(row)
        && getRecord(taskId, false)?.root?.dataset.portal === '1';

    // Labels written once into a row's markup, said again when the interface language changes.
    const STATIC_LABELS = [['[data-wait-change]', 'Change model or account'], ['[data-wait-retry]', 'Try again'],
        ['[data-wait-persist-label]', 'Also save this role in Settings'], ['[data-wait-apply]', 'Apply to this task'],
        ['[data-wait-repeat]', 'Retry request']];
    // Another interface language: every mounted wait says its host words again in place. The owner's open
    // picker, pending choice and checkboxes keep their state, and a resay reports no missing entry.
    const say = (node, text) => {
        if (!node || node.textContent === text) return false;
        node.textContent = text;
        return true;
    };
    const paintStatic = (node) => STATIC_LABELS.reduce((changed, [selector, english]) =>
        say(node.querySelector(selector), tx(english)) || changed, false);
    const resay = () => onDomWrite(() => withPassiveLookups(() => {
        let changed = false;
        if (destroyed) return changed;
        for (const [taskId, task] of tasks) {
            if (!task.host) continue;
            changed = paintHostWords(task.host, task.terminalRefusal) || changed;
            for (const view of task.views.values()) {
                changed = paintStatic(view.node) || changed;
                changed = updateView(taskId, view, view.row, true) || changed;
            }
        }
        return changed;
    }));
    const languageWindow = typeof globalThis.window?.addEventListener === 'function' ? globalThis.window : null;
    languageWindow?.addEventListener('ouro:language-changed', resay);

    function projectControls(taskId, task) {
        if (!inProject) return false;
        const activity = roomActivities.get(taskId);
        // The activity list contains roots, not helpers. A room member's owner-action ids identify
        // its wait but not its revision; its own addressed task detail completes that evidence.
        const member = getRecord(taskId, false)?.isSubagent ? roomMembers.get(taskId) : null;
        const forMember = row => member?.queue_attempt === row.task_attempt && member.turn?.some(turn =>
            turn.kind === 'action' && turn.code === 'model_access' && turn.task_id === taskId && turn.wait_id === row.wait_id);
        if (task.projectDetail) task.projectDetail = Object.fromEntries(Object.entries(task.projectDetail)
            .filter(([, row]) => forMember(row)));
        if (task.projectRead?.rows.some(row => !forMember(row))) task.projectRead = null;
        const needDetail = [];
        let changed = false;
        for (const { row, node } of task.views.values()) {
            if (!apiKeyRefusalLabel(row.refusal_code)) continue;
            const named = forMember(row);
            const proof = activity?.task_attempt === row.task_attempt ? activity.model_waits?.[row.wait_id]
                : named ? task.projectDetail?.[row.wait_id] : null;
            const current = proof?.requires_owner_action === true && sameWaitingRow(row, proof);
            changed = setWaitInert(node, !current) || changed;
            if (named && !current) needDetail.push(row);
        }
        if (!needDetail.length) return changed;
        const signature = JSON.stringify(needDetail.map(row => [row.wait_id, row.task_attempt, row.revision]));
        if (task.projectRead?.signature === signature) return changed;
        const reading = task.projectRead = { signature, rows: needDetail };
        const readIsCurrent = () => !destroyed && tasks.get(taskId) === task && task.projectRead === reading;
        void readDetail(taskId, { signal: readAbort.signal }).then(detail => {
            if (!readIsCurrent()) return;
            const rows = Object.fromEntries(needDetail.map(row => [row.wait_id, detail?.model_waits?.[row.wait_id]])
                .filter(([, row]) => row && forMember(row)));
            task.projectDetail = { ...task.projectDetail, ...rows };
            if (!adopt(taskId, rows)) onDomWrite(() => projectControls(taskId, task));
        }).catch(() => { if (readIsCurrent()) task.projectRead = null; });
        return changed;
    }

    // `waiting`: an admitted wait of the task's current attempt is open; `ownerAction`: one of them needs the owner
    // (the host's own revision-bound `requires_owner_action`, never read from its words).
    function syncPhase(taskId, { waiting, ownerAction = false }) {
        const record = getRecord(taskId, false);
        if (record && !record.finished) {
            record.modelWaiting = waiting;
            record.modelOwnerAction = waiting && ownerAction;
            record.root.dataset.modelWaiting = waiting ? '1' : '0';
            // A block without work carries no title placeholder while it waits: the chrome
            // follows the work it stands on, never the lane (and no lane is always shown).
            const phase = desiredLiveCardPhase(record);
            setLiveCardPhase(record, phase.phase, phase.text, phase.className, phase.secondary);
        }
        onChange(taskId, waiting);
    }

    function taskEntry(taskId) {
        if (!tasks.has(taskId)) tasks.set(taskId, { waits: {}, views: new Map(), finished: false, host: null, attempt: 0, terminalRefusal: null });
        return tasks.get(taskId);
    }

    function clearViews(task) {
        for (const view of task.views.values()) { view.editor?.destroy(); view.node.remove(); }
        task.views.clear();
        task.host?.remove();
        task.host = null;
    }

    function paintHostWords(host, ref) {
        const terminal = host.dataset.terminalConnectionRefusal === '1';
        const label = tx(terminal ? 'Connection refusal' : 'Model access');
        let changed = host.getAttribute('aria-label') !== label;
        if (changed) host.setAttribute('aria-label', label);
        if (terminal && ref) {
            changed = say(host.querySelector('[data-wait-refusal-status]'), Number.isInteger(ref.status_code)
                ? fmt('Refusing · HTTP {status}', { status: ref.status_code }) : tx('Refusing')) || changed;
            if (ref.org_fixed === true) changed = say(host.querySelector('[data-wait-refusal-managed]'),
                tx('Managed by your organization — contact your administrator.')) || changed;
            else changed = say(host.querySelector('[data-terminal-refusal-settings]'), tx('Open Accounts and keys')) || changed;
        } else if (!terminal) {
            changed = say(host.querySelector('[data-wait-slot]'), tx(host.dataset.slotHeld === '1'
                ? 'This task keeps its worker slot. Queued tasks may wait. Completed steps are kept.'
                : 'Completed steps are kept. Continuation is available while Ouroboros remains running.')) || changed;
        }
        return changed;
    }

    function paintTerminalRefusal(taskId, task, record) {
        const ref = task.terminalRefusal;
        const card = record || getRecord(taskId, false);
        if (!ref || !ref.connection_id || !card?.root) { clearViews(task); return Boolean(record); }
        for (const view of task.views.values()) { view.editor?.destroy(); view.node.remove(); }
        task.views.clear();
        if (task.host?.parentElement !== card.root || task.host.dataset.terminalConnectionRefusal !== '1') {
            task.host?.remove();
            task.host = getDoc().createElement('section');
            task.host.className = 'model-waits';
            task.host.dataset.terminalConnectionRefusal = '1';
            card.timelineEl.before(task.host);
        }
        const row = getDoc().createElement('div');
        row.className = 'model-wait-row';
        const head = getDoc().createElement('div');
        head.className = 'model-wait-heading';
        const title = getDoc().createElement('strong');
        title.textContent = String(ref.connection_display || ref.connection_id);
        const badge = getDoc().createElement('span');
        badge.className = 'ui-status';
        badge.dataset.tone = 'warn';
        badge.setAttribute('data-wait-refusal-status', '');
        head.append(title, badge);
        row.append(head);
        if (ref.words) {
            const words = getDoc().createElement('div');
            words.className = 'model-wait-meta settings-key-refusal';
            words.toggleAttribute('data-i18n-skip', true);
            words.innerHTML = linkify(String(ref.words));  // the provider's sentence, as the wait's card says it
            row.append(words);
        }
        if (ref.org_fixed === true) {
            const note = getDoc().createElement('div');
            note.className = 'model-wait-meta';
            note.setAttribute('data-wait-refusal-managed', '');
            row.append(note);
        } else {
            const path = connectionSettingsPath(ref.connection_id) || 'accounts';
            const actions = getDoc().createElement('div');
            actions.className = 'model-wait-actions';
            const btn = getDoc().createElement('button');
            btn.className = 'btn btn-default ui-hit-area';
            btn.type = 'button';
            btn.dataset.terminalRefusalSettings = path;
            btn.addEventListener('click', () => { void openSettings(path); });
            actions.append(btn);
            row.append(actions);
        }
        task.host.replaceChildren(row);
        paintHostWords(task.host, ref);
        return true;
    }

    function paintDecisionNotice(taskId, view, decision = decisionView(taskId, view.row, view), wordsOnly = false) {
        const { node, row } = view;
        const movedReview = reviewPortal(taskId, row);
        // A losing press is history; whether this exact editor is vouched for now is not.
        const unavailable = decision.withheld && !canSend(view) ? (movedReview
            ? tx('Review status is unconfirmed. Check it in the project.', 'model_wait.review_unconfirmed_project') : tx('Status unavailable')) : '';
        const outcome = unavailable ? '' : movedReview
            ? tx('Check its outcome in the project.', 'model_wait.review_earlier_project') : tx('Waiting for the task to apply it.');
        const stateWords = decision.pending ? (unavailable ? tx('Request accepted.') : movedReview
            ? tx('Request accepted. Check its outcome in the project.', 'model_wait.review_pending_project') : tx('Request accepted; waiting for the task to apply it.'))
            : decision.sending ? tx(SENDING_CHOICE) : '';
        const notice = node.querySelector('[data-wait-notice]');
        const words = (decision.earlier
            ? [decision.earlier(), tx(decision.pending.action === 'retry' ? 'Earlier accepted request: Try again.' : 'Earlier accepted request:'),
                tx(decision.saveWords), outcome, decision.retryingEarlier ? tx('Retrying the earlier request…')
                    : !unavailable && decision.repeat && tx('Retry resends the earlier request.'), noticeWords(decision.warning), unavailable]
            : [tx(decision.notSent), tx(decision.saveWords), stateWords, noticeWords(decision.warning), unavailable]).filter(Boolean).join(' ');
        const changed = say(notice, words);
        const tone = decision.notSent || decision.earlier || decision.warning || unavailable ? 'warn' : 'neutral';
        if (!wordsOnly && notice.dataset.tone !== tone) notice.dataset.tone = tone;
        return changed;
    }

    function updateView(taskId, view, row, wordsOnly = false) {
        if (!wordsOnly) {
            view.row = row;
            if (view.withheld?.revision < row.revision) view.withheld = null;
        }
        const node = view.node;
        let changed = false;
        const sayAt = (selector, text) => { changed = say(node.querySelector(selector), text) || changed; };
        const decision = decisionView(taskId, row, view);
        const pending = decision.sending || Boolean(decision.pending);
        const observesAccess = row.availability_observation !== 'unavailable';
        const mixedWait = row.reason === 'auth_quota';
        const poolWait = row.reason === 'unavailable';
        // `reason` admits the wait; `access_reason` is the access its refusal proved. An old row from before
        // the field keeps its original cause; an empty string promises no remedy. Automatic
        // continuation follows the wait the host polls, independent of confirmed access.
        const reason = row.access_reason ?? row.reason;
        const remoteSignIn = reason === 'auth' && observesAccess && signInEngine(row);
        const mixed = reason === 'auth_quota';
        const pool = reason === 'unavailable';
        const keyOff = reason === 'connection_unavailable';
        const apiRefusal = apiKeyRefusalLabel(row.refusal_code);
        const quota = reason === 'quota';
        // A wait whose refusal proved both causes carries its quota window too; the row's own evidence.
        const quotaClock = quota || mixed;
        const timed = (row.reason === 'quota' || mixedWait || poolWait) && observesAccess;
        const plan = kimiPlan(row.connection_profile), membership = plan === KIMI_CODE;
        // The host's typed fact: the membership's usage window is spent. Its direct route watches no reset.
        const windowSpent = membership && row.refusal_code === 'subscription_window_exhausted';
        sayAt('[data-wait-role]', modelWaitRoleLabel(row.role, true));
        sayAt('[data-wait-reason]', tx(windowSpent ? 'Membership usage limit reached' : apiRefusal || modelWaitReasonLabel(reason, observesAccess)));
        const route = parseModelSource(row.model);
        const key = routeConnectionId(row.model);
        const access = keyOff || apiRefusal ? [key ? connectionLabel(key) : apiProviderLabel(route.source),
            plan && tx(plan.pay, membership ? 'model.pay.membership' : 'model.pay.payg')].filter(Boolean).join(' · ')
            : windowSpent ? tx('Kimi Code membership key') : !observesAccess ? tx('Configured API access')
                : row.credential_profile_id ? fmt('Account: {id}', { id: row.credential_profile_id }) : tx('Auto rotation');
        sayAt('[data-wait-model]', fmt('{model} · {access}', { model: route.model || row.model || { own: 'Model' }, access }));
        const own = node.querySelector('[data-wait-words]'), said = String(row.refusal_words || '');  // the provider's sentence, its links live
        if (own.dataset.said !== said) { Object.assign(own, { innerHTML: linkify(said), hidden: !said }); own.dataset.said = said; changed = true; }
        const reset = row.reset_at ? new Date(row.reset_at) : null;
        const at = reset && Number.isFinite(reset.getTime()) ? reset.toLocaleString() : '';
        // The organization's Supervisor (deployment_policy, projected on every served row) is never switched here:
        // no branch offers another model or a key its Accounts row cannot turn back on.
        const managed = row.managed === true;
        const resetWords = keyOff ? tx(membership
            ? (managed ? 'This membership key is turned off or removed in Accounts. Retry once it is back, or stop.'
                : 'This membership key is turned off or removed in Accounts. Turn it back on, choose another model, or stop.')
            : (managed ? 'This API key is turned off or removed in Accounts. Retry once it is back, or stop.'
                : 'This API key is turned off or removed in Accounts. Turn it back on, choose another model, or stop.'))
            : apiRefusal ? tx(managed ? 'Retry after access is restored, or stop.'
                : 'Check the key or billing in Accounts, then try again, change model, or stop.')
            : windowSpent ? [at ? fmt('The limit resets {at}.', { at }) : tx('Reset time not reported; check it in Kimi Code Console.'),
                tx(managed ? 'Try again after the reset, or stop.' : 'Try again after the reset, choose another model, or stop.')].filter(Boolean).join(' ')
                : !observesAccess ? tx(managed ? 'Automatic access checks are unavailable. Retry after access is restored, or stop.'
                    : 'Automatic access checks are unavailable. Retry after access is restored, choose another model, or stop.')
                    : remoteSignIn ? tx('Sign in on the remote computer, then retry here.') : [
                        mixed && tx('Some accounts need sign-in; others are waiting for quota.'),
                        pool ? (at ? fmt('No account can serve this model now. The engine reported a reset at {at}; availability is unconfirmed.', { at })
                            : tx('No account can serve this model now. The reset time is not known.'))
                            : quotaClock && (at ? fmt('Quota resets {at}.', { at }) : tx('Quota reset time is not known.')),
                    ].filter(Boolean).join(' ');
        sayAt('[data-wait-reset]', [resetWords, managed && tx('Your organization sets this model; only its administrator changes it.')]
            .filter(Boolean).join(' '));
        // Only a proved quota window is a quota reset; other waits name the access to restore.
        if (timed) sayAt('[data-wait-auto-label]', tx(quota ? 'Continue automatically when quota resets' : 'Continue automatically when access is restored'));
        if (reason === 'auth' && observesAccess) sayAt('[data-wait-login]', tx(remoteSignIn ? 'Remote sign-in' : 'Sign in again'));
        sayAt('[data-wait-settings]', tx(mixedWait || keyOff || apiRefusal ? 'Accounts' : 'Settings'));
        changed = paintDecisionNotice(taskId, view, decision, wordsOnly) || changed;
        if (wordsOnly) {
            sayAt('[data-wait-scope]', tx(view.scopeWords || ''));
            return changed;
        }
        // Amber only while the host's revision-bound fact says the owner needs to act.
        const owner = row.requires_owner_action === true;
        if (node.dataset.owner !== (owner ? '1' : '0')) node.dataset.owner = owner ? '1' : '0';
        node.querySelector('[data-wait-reason]').dataset.tone = owner ? 'warn' : 'neutral';
        node.querySelector('[data-wait-change]').hidden = managed;
        if (managed) node.querySelector('[data-wait-picker]').hidden = true;
        const automatic = node.querySelector('[data-wait-auto]');
        automatic.parentElement.hidden = !timed;
        const requested = decision.pending || (decision.sending ? decision.sent : null);
        automatic.checked = pending && requested?.action === 'auto_continue'
            ? requested.auto_continue : row.auto_continue !== false;
        const auth = node.querySelector('[data-wait-login]');
        auth.hidden = reason !== 'auth' || !observesAccess;
        node.querySelector('[data-wait-repeat]').hidden = !decision.repeat;
        node.querySelectorAll('button, input, select').forEach((el) => { el.disabled = pending; });
        node.querySelector('[data-wait-repeat]').disabled = decision.sending;
        // Settings remain reachable even when the task is applying a control.
        node.querySelector('[data-wait-settings]').disabled = false;
        node.querySelector('[data-wait-apply]').disabled = pending || !view.editor;
        const taskOnlyLocal = view.editor && row.role.startsWith('fallback:')
            && view.editor.collect().USE_LOCAL_MAIN !== view.sharedFallbackLocal;
        // A work's own model is no role of Settings: saving it there is not offered (owner 10.11).
        const ownModel = row.role === 'lead';
        const persist = node.querySelector('[data-wait-persist]');
        node.querySelector('[data-wait-persist-offer]').hidden = ownModel;
        persist.disabled = pending || taskOnlyLocal || ownModel;
        if (taskOnlyLocal || ownModel) persist.checked = false;
        const keepsTier = (row.role === 'main' || row.role === 'reviewer:main') && persist.checked && !persist.disabled;
        view.scopeWords = pending ? '' : ownModel ? 'This changes this work\'s model only; a room\'s own model is set in its composer.' : taskOnlyLocal
            ? 'Local applies to all fallbacks in Settings. This change is task-only; edit Models for a permanent change.'
            : keepsTier ? MAIN_KEEPS_TIER : row.review_operation ? 'This role changes for this review operation.'
                : 'This role changes until the task ends.';
        sayAt('[data-wait-scope]', tx(view.scopeWords));
    }

    // Keep the exact wait's ending for a POST that settles after its view is removed.
    function tellUnsaved(task, view) {
        const row = task.waits[view.row.wait_id];
        if (!row || !sameWait(view.row, row)) return;
        view.ended ||= row.state === 'resolved'
            || (task.finished && row.task_attempt === task.attempt && !liveReviewWait(row));
        for (const request of [view.choice, view.replay]) {
            if (!request || request.sending || (request.failure?.winnerId && request.persisted?.saved === false)) continue;
            const notice = unsavedPersistenceNotice(row, request.persisted, view.ended);
            if (notice) { request.persisted = null; notify(notice, 'warn'); }
        }
    }

    function paint(taskId) {
        if (destroyed) return false;
        const task = tasks.get(taskId);
        if (!task) return false;
        const record = getRecord(taskId, false);
        const active = activeModelWaits(task.waits, task.finished || record?.finished, task.attempt)
            .filter(row => includeWait(taskId, row));
        const activeIds = new Set(active.map((row) => row.wait_id));
        for (const [id, view] of task.views) if (!activeIds.has(id)) tellUnsaved(task, view);
        if (!active.length) {
            syncPhase(taskId, { waiting: false });
            if (task.terminalRefusal) return paintTerminalRefusal(taskId, task, record);
            clearViews(task);
            return true;
        }
        if (task.host?.dataset.terminalConnectionRefusal === '1') { task.host.remove(); task.host = null; }
        const card = record || getRecord(taskId);
        if (!card?.root) { clearViews(task); return false; }
        if (task.host?.parentElement !== card.root) {
            if (!task.host) {
                task.host = getDoc().createElement('section');
                task.host.className = 'model-waits';
                task.host.innerHTML = '<div data-wait-rows></div><div class="model-wait-footnote" data-wait-slot></div>';
                // The System door can hold the entire section rather than one editor.
                waitNotices.set(task.host, () => {
                    for (const view of task.views.values()) if (view.withheld) paintDecisionNotice(taskId, view);
                });
            }
            card.timelineEl.before(task.host);
            const focused = task.focused;
            task.focused = null;
            if (focused) requestAnimationFrame(() => {
                if (!destroyed && focused.isConnected && getDoc().activeElement === getDoc().body) focused.focus({ preventScroll: true });
            });
        }
        for (const [id, view] of task.views) {
            if (activeIds.has(id)) continue;
            view.editor?.destroy(); view.node.remove(); task.views.delete(id);
        }
        for (const row of active) {
            let view = task.views.get(row.wait_id);
            if (!view) {
                view = createView(taskId, row);
                if (chatId === 1 && card.root.dataset.portal === '1'
                        && (row.requires_owner_action === true || liveReviewWait(row))) view.node.hidden = true;
                task.views.set(row.wait_id, view);
                task.host.querySelector('[data-wait-rows]').append(view.node);
            } else if (chatId === 1 && liveReviewWait(row) && !sameWaitingRow(view.row, row)) {
                setWaitInert(view.node, true); // A new offer needs its own proof; keep the same draft.
            }
            updateView(taskId, view, row);
        }
        projectControls(taskId, task);
        task.host.dataset.slotHeld = active.some((row) => row.worker_slot_held === true) ? '1' : '0';
        paintHostWords(task.host);
        syncPhase(taskId, { waiting: true, ownerAction: active.some((row) => row.requires_owner_action === true) });
        return true;
    }

    function finish(taskId, refusal) {
        const task = tasks.get(taskId);
        if (!task) return false;
        task.finished = true;
        if (refusal?.connection_id) task.terminalRefusal = refusal;
        return onDomWrite(() => paint(taskId));
    }

    function adopt(taskId, rows, currentAttempt = 0, ending = null) {
        if (destroyed || !taskId || !rows || typeof rows !== 'object') return false;
        const task = taskEntry(taskId);
        const next = mergeModelWaits(task.waits, rows);
        const nextAttempt = Math.max(task.attempt, currentAttempt,
            ...Object.values(next).map((row) => row.task_attempt));
        const attemptChanged = nextAttempt > task.attempt;
        if (attemptChanged) { task.attempt = nextAttempt; task.finished = false; task.terminalRefusal = null; }
        if (!ending && !attemptChanged && task.host?.isConnected && Object.keys(next).every((id) => next[id] === task.waits[id])) return false;
        task.waits = next;
        // Adopt the frame's receipts before paint can retire the views.
        return ending ? finish(taskId, ending.completion_notice?.connection_refusal) : onDomWrite(() => paint(taskId));
    }

    const canSend = ({ node, row }) => !destroyed && node.isConnected && !node.hidden && !node.inert
        && !node.closest('.model-waits')?.inert && row.state === 'waiting';

    async function submit(taskId, view, action, fields = {}, retry = false) {
        const task = tasks.get(taskId);
        const row = task?.waits[view.row.wait_id];
        if (!canSend(view) || !sameWaitingRow(view.row, row)) return;
        const stillHeld = () => !destroyed && tasks.get(taskId) === task;
        const decision = decisionView(taskId, row, view);
        if (decision.sending || (retry ? !decision.repeat : decision.pending)) return;
        let body;
        try { body = retry ? decision.repeat : modelWaitAction(taskId, row, action, fields, requestIdentity()); }
        catch (error) { view.error = error.message; onDomWrite(() => paint(taskId)); return; }
        // A fresh choice replaces the draft's previous outcome. An exact retry updates only its own request.
        const previous = retry && [view.choice, view.replay].find((entry) => entry?.body.request_id === body.request_id);
        let request = previous;
        if (!request) {
            request = { body, persisted: null };
            if (retry) view.replay = request;
            else { view.choice = request; view.replay = null; view.withheld = null; }
        }
        if (request.sending) return;
        const persisted = (saved) => {
            if (body.persist_role !== true || request.persisted?.saved === true) return;
            request.persisted = { request_id: body.request_id, saved: typeof saved === 'boolean' || saved === null
                ? saved : undefined }; // This attempt may have saved even if the prior attempt did not.
        };
        const ownsRequest = () => stillHeld() && task.views.get(row.wait_id) === view
            && (view.choice === request || view.replay === request);
        const previousFailure = request.failure;
        let withheld;
        request.sending = true;
        view.error = '';
        request.failure = null;
        onDomWrite(() => paint(taskId));
        try {
            const answer = await sendDecision(body, { confirm, send: async (sent) => {
                // Both the confirmation and the addressed proof can outlive this view or claim.
                const available = () => ownsRequest() && request.sending && canSend(view);
                const proved = available() && (!view.reviewGuard || await view.reviewGuard());
                const latest = task.waits[row.wait_id];
                const pending = latest && pendingChoice(latest);
                const current = sameWaitingRow(view.row, latest) && sameWait(row, latest);
                const authorized = proved && available() && current;
                if (!authorized
                    || (pending ? (!retry || pending.request_id !== sent.request_id || pending.revision !== sent.revision)
                        : decision.pending || latest.revision !== sent.revision || latest.applied_request_id === sent.request_id)) {
                    withheld = true;
                    throw new Error(CHOICE_NOT_SENT);
                }
                request.body = sent; // retain only the payload actually handed to the transport, including confirmation
                return send(sent);
            } });
            if (!stillHeld()) return;
            if (answer?.ok !== true || !answer.wait || !sameWait(row, answer.wait)) {
                throw new Error('The request was not confirmed. Check the task state before retrying.');
            }
            persisted(answer.saved);
            adopt(taskId, { [answer.wait.wait_id]: answer.wait });
        } catch (error) {
            if (!stillHeld()) return;
            if (withheld) {
                // Nothing was submitted on this attempt (a recipient preview saves nothing).
                // Withholding is not a lost reply and cannot replace evidence about a prior send.
                request.failure = previousFailure;
                if (ownsRequest()) {
                    if (!previous) view[retry ? 'replay' : 'choice'] = null;
                    if (sameWaitingRow(row, view.row) && (!retry || view.withheld?.revision !== row.revision)) {
                        view.withheld = { revision: row.revision, choice: !retry };
                    }
                }
                return;
            }
            const failure = error?.body || error?.payload || {};
            const latest = failure.wait;
            const observed = latest && sameWait(row, latest) && Number.isInteger(latest.revision) && latest.revision >= 1;
            const reason = failure.reason_code;
            const winner = observed && reason === 'model_wait_action_pending' && pendingChoice(latest);
            const declined = error?.declined === true;
            if (!declined) persisted(failure.saved);
            request.failure = { reason, declined, winnerId: winner && winner.request_id !== body.request_id ? winner.request_id : '',
                refused: failure.applied === false && (reason === 'main_binding_invalid' || (error?.status >= 400 && error.status < 500)),
                message: reason === 'mailbox_write_failed' ? () => tx('Delivery to the task could not be confirmed.')
                    : reason === 'stale_model_wait' ? () => tx('This wait has changed. Check its current state before trying again.')
                        : String(error?.message || error),
                revision: observed ? latest.revision : body.revision, retry: !observed && !declined,
            };
            if (observed) adopt(taskId, { [latest.wait_id]: latest });
        } finally {
            request.sending = false;
            if (stillHeld()) {
                if (task.views.get(row.wait_id) !== view) tellUnsaved(task, view);
                onDomWrite(() => paint(taskId));
            }
        }
    }

    async function openPicker(taskId, view) {
        const panel = view.node.querySelector('[data-wait-picker]');
        panel.hidden = false;
        if (view.editor || view.loading) return;
        view.loading = true;
        try {
            // Share only the pending read. Each new editor loads the Settings seen at its opening.
            settingsPromise ||= apiClient.settings(readAbort.signal, read).finally(() => { settingsPromise = null; });
            const settings = await settingsPromise;
            if (destroyed || !view.node.isConnected || view.row.state !== 'waiting') return;
            adoptConnectionLabels(settings?._meta?.connections);
            const id = view.editorId;
            onDomWrite(() => {
                view.error = '';
                view.sharedFallbackLocal = settings.USE_LOCAL_FALLBACK === true || settings.USE_LOCAL_FALLBACK === 'true';
                view.editor = createModelRolesEditor({ hostId: id, store, doc: getDoc, catalogFetch: read, readApiCatalog: read, showContext: false,
                    supportsScopes: () => settings._meta?.setup_contract?.scopedModelCatalogs === true,
                    onChange: () => onDomWrite(() => paint(taskId)) });
                view.editor.load(pickerDocument(settings, view.row),
                { providerProfiles:settings?._meta?.setup_contract?.providerProfiles || {}, modelSlots: [
                    { slot: 'main', role: view.row.role, settingKey: 'model', inputId: `${id}-model`, settingsToggleId: `${id}-local`, label: modelWaitRoleLabel(view.row.role) },
                ] });
                view.editor.mount();
                panel.querySelector('[data-model-role-model]')?.focus();
                return true;
            });
            onDomWrite(() => paint(taskId));
            await view.editor?.refreshCatalogs({ force: false });
        } catch (error) {
            if (!destroyed) { view.error = String(error?.message || error); onDomWrite(() => paint(taskId)); }
        } finally { view.loading = false; }
    }

    function createView(taskId, row) {
        const node = getDoc().createElement('div');
        node.className = 'model-wait-row';
        node.dataset.waitId = row.wait_id;
        // A frame can show the wait, but Main needs a census offer or a live review proof to act on it.
        if ((chatId === 1 && liveReviewWait(row))
                || (chatId && row.requires_owner_action === true && apiKeyRefusalLabel(row.refusal_code))) node.inert = true;
        node.tabIndex = -1;  // Main's pill lands keyboard focus on this wait (main_waiting.js), beside its controls
        const editorId = `model-wait-editor-${++serial}-${requestIdentity()}`;
        const view = { node, row, editorId, editor: null, loading: false, ended: false, error: '', choice: null, replay: null };
        node.innerHTML = `<div class="model-wait-heading"><strong data-wait-role></strong><span class="ui-status" data-tone="neutral" data-wait-reason></span></div>
            <div class="model-wait-meta" data-wait-model></div><div class="model-wait-meta settings-key-refusal" data-wait-words data-i18n-skip hidden></div><div class="model-wait-meta" data-wait-reset></div>
            <label class="model-wait-auto"><input class="ui-checkbox" type="checkbox" data-wait-auto> <span data-wait-auto-label></span></label>
            <div class="model-wait-actions"><button class="btn btn-default" type="button" data-wait-change></button>
                <button class="btn btn-default" type="button" data-wait-login></button>
                <button class="btn btn-default" type="button" data-wait-retry></button>
                <button class="btn btn-default" type="button" data-wait-settings></button></div>
            <div class="model-wait-picker" data-wait-picker hidden>${modelRolesHost(editorId)}
                <label class="model-wait-auto" data-wait-persist-offer><input class="ui-checkbox" type="checkbox" data-wait-persist> <span data-wait-persist-label></span></label>
                <div class="model-wait-actions"><button class="btn btn-default" type="button" data-wait-apply disabled></button>
                    <span class="model-wait-meta" data-wait-scope></span></div></div>
            <div class="model-wait-notice ui-status" data-wait-notice role="status" aria-live="polite"></div>
            <button class="btn btn-default" type="button" data-wait-repeat hidden></button>`;
        paintStatic(node);
        waitNotices.set(node, () => { if (view.withheld) paintDecisionNotice(taskId, view); });
        node.querySelector('[data-wait-auto]').addEventListener('change', (event) => {
            void submit(taskId, view, 'auto_continue', { auto_continue: event.target.checked });
        });
        node.querySelector('[data-wait-retry]').addEventListener('click', () => { void submit(taskId, view, 'retry'); });
        node.querySelector('[data-wait-persist]').addEventListener('change', () => { onDomWrite(() => paint(taskId)); });
        node.querySelector('[data-wait-repeat]').addEventListener('click', () => { void submit(taskId, view, '', {}, true); });
        node.querySelector('[data-wait-settings]').addEventListener('click', event => {
            const row = view.row;
            const current = () => !destroyed && node.isConnected && row === view.row
                && (node.getClientRects?.().length ?? 1) > 0;
            if (!current()) return;
            const target = quotaSettings(row);
            const engine = row.reason === 'auth_quota' && signInEngine(row);
            const directPath = connectionSettingsPath(row.connection) || (engine ? enginePath(engine) : '');
            void openSettings(directPath || target?.path || 'accounts', { row: directPath ? '' : target?.row || '',
                current, opener: event.currentTarget });
        });
        node.querySelector('[data-wait-login]').addEventListener('click', async () => {
            // Keep the pressed account through navigation. The remote page shows that computer's accounts.
            const engine = signInEngine(view.row);
            if (engine) return openSettings(enginePath(engine));
            const { credential_harness: harness, credential_profile_id: profile } = view.row;
            if (!harness || !profile) return openSettings('accounts');
            if (await openSettings(`accounts/${encodeURIComponent(harness)}`) !== false) await login(harness, profile);
        });
        node.querySelector('[data-wait-change]').addEventListener('click', () => { onDomWrite(() => {
            void openPicker(taskId, view); return true;
        }); });
        node.querySelector('[data-wait-apply]').addEventListener('click', () => {
            const error = view.editor?.validate();
            if (error) { view.error = error; onDomWrite(() => paint(taskId)); return; }
            const choice = view.editor?.collect();
            if (choice) void submit(taskId, view, 'switch', { model: choice.model,
                credential_profile_id: choice[MODEL_ACCOUNTS_KEY]?.main || '',
                use_local: choice.USE_LOCAL_MAIN, persist_role: node.querySelector('[data-wait-persist]').checked });
        });
        return view;
    }

    return {
        adopt,
        refresh(taskId) { return onDomWrite(() => paint(taskId)); },
        roomSnapshot(data, connected) {
            const activities = Array.isArray(data?.active_chat_activities) ? data.active_chat_activities : data?.active_direct_turns;
            if (!inProject) return activities;
            // An exact wait can be published during preparing or thinking. A lane still awaiting its carrier
            // has no live owner; a connected, ready census must name the wait itself, not just an activity phase.
            const current = connected && data?.supervisor_ready === true;
            roomActivities = new Map((current && Array.isArray(activities) ? activities : []).filter(row => Number(row.chat_id) === chatId
                && (row.phase === 'preparing' ? row.carrier !== 'awaiting' : ['thinking', 'working', 'finalizing'].includes(row.phase)))
                .map(row => [row.activity_id, row]));
            roomMembers = new Map((current && Array.isArray(data.works) ? data.works : [])
                .filter(work => String(work.room) === String(chatId))
                .flatMap(work => Object.entries(work.members?.states || {}).filter(([, member]) => member.confirmed === true)));
            onDomWrite(() => {
                let changed = false;
                for (const [id, task] of tasks) changed = projectControls(id, task) || changed;
                return changed;
            });
            return activities;
        },
        observeActivity(activity, room = chatId) {
            const id = activity.activity_id;
            if (Number(activity.chat_id ?? 1) === room) return this.observe(id, activity);
            const task = tasks.get(id);
            // The portal has already matched this activity to its room. Feed only its retained editors:
            // Main's waiting navigator places them and uses main_attention for any new System door.
            if (!task || getRecord(id, false)?.portalActivity !== activity) return false;
            const rows = Object.entries(activity.model_waits || {}).filter(([key]) => task.views.has(key));
            const attempt = Number.isInteger(activity.task_attempt) ? activity.task_attempt : 0;
            return (rows.length > 0 || attempt > task.attempt)
                && this.observe(id, { task_attempt: attempt, model_waits: Object.fromEntries(rows) });
        },
        observe(taskId, value) {
            const attempt = Number.isInteger(value?.task_attempt) ? value.task_attempt : 0;
            if (attempt && attempt < (tasks.get(taskId)?.attempt || 0)) return false;
            if (taskId && value?.outcome_final !== false && !['finalizing', 'unfinished'].includes(value?.task_phase)
                && taskDoneIsTerminal(value)) {
                return adopt(taskId, value.model_waits || (isModelWaitReference(value) && value.wait_id
                    ? { [value.wait_id]: value } : {}), attempt, value);
            }
            if (value?.model_waits) return adopt(taskId, value.model_waits, attempt);
            if (isModelWaitReference(value) && value.wait_id) return adopt(taskId, { [value.wait_id]: value }, attempt);
            if (attempt) return adopt(taskId, {}, attempt);
            return false;
        },
        waiting(taskId) { const task = tasks.get(taskId); return Boolean(task && activeModelWaits(task.waits, task.finished, task.attempt).length); },
        // The row this controller keeps for that exact wait (kept through a history rebuild), or null: one wait, one editor.
        shownAt(taskId, waitId) { return tasks.get(taskId)?.views.get(waitId)?.node || null; },
        *mountedWaits(taskId) {
            for (const { row, node } of tasks.get(taskId)?.views.values() || []) yield { row, node };
        },
        matchesAt(taskId, evidence) {
            const row = tasks.get(taskId)?.views.get(evidence?.wait_id)?.row;
            return sameWaitingRow(row, evidence);
        },
        reviewAt(taskId, waitId) {
            const row = tasks.get(taskId)?.views.get(waitId)?.row;
            return liveReviewWait(row) ? row : null;
        },
        guardReviewAt(taskId, waitId, guard) {
            const view = tasks.get(taskId)?.views.get(waitId);
            if (view) view.reviewGuard = guard;
        },
        // Main has already selected and vouched for this mounted editor. Take an equal-revision receipt
        // in place: painting the task would re-enter Main's placement from syncPhase's onChange.
        mergeAttentionAt(taskId, evidence) {
            const task = tasks.get(taskId), id = evidence.wait_id;
            const view = task?.views.get(id), row = view?.row;
            if (!(evidence.requires_owner_action === true || (evidence.requires_owner_action === false && liveReviewWait(row)))
                    || !sameWaitingRow(row, evidence) || task.waits[id] !== row) return;
            const next = mergeModelWaits({ [id]: row }, { [id]: evidence })[id];
            if (next === row) return;
            const node = view.node, focused = heldFocus.get(node) || getDoc().activeElement;
            task.waits[id] = next;
            updateView(taskId, view, next);
            // A claimed request disables the old form. Keep its reading/focus place on the same row.
            if (focused?.disabled && node.contains(focused)) {
                if (node.inert) heldFocus.set(node, node);
                else node.focus({ preventScroll: true });
            }
        },
        *quietPortalWaits(id) {
            for (const [taskId, task] of id ? [[id, tasks.get(id)]] : tasks) {
                if (!task?.views.size) continue;
                const card = getRecord(taskId, false);
                if (card?.root?.dataset.portal !== '1') continue;
                for (const { row, node } of task.views.values()) if (row.requires_owner_action === false) {
                    yield { taskId, row, node, activity: card.portalActivity };
                }
            }
        },
        // The reader still has a draft, focus, confirmation or exact request here. Moving the door would discard it.
        engagedAt(taskId, waitId) {
            const view = tasks.get(taskId)?.views.get(waitId);
            const decision = view && decisionView(taskId, view.row, view);
            return Boolean(view && (view.choice?.sending || view.replay?.sending || view.loading || decision.earlier
                || (decision.sent && (decision.warning || decision.pending?.request_id === decision.sent.request_id))
                || (view.editor && !view.node.querySelector('[data-wait-picker]').hidden)
                || heldFocus.has(view.node) || view.node.contains(getDoc().activeElement)));
        },
        // Newer card facts may withdraw an old census row; neither an unmounted view nor absence says it ended.
        withdrawsAttention(taskId, said) {
            const task = tasks.get(taskId);
            const known = task?.waits[said.wait_id];
            return Boolean(task && (task.attempt > said.task_attempt || (known && known.revision >= said.revision
                && (!liveWait(known, task.finished, task.attempt) || known.requires_owner_action === false))));
        },
        finish,
        forget(taskId) { const task = tasks.get(taskId); if (task) clearViews(task); tasks.delete(taskId); },
        // History replaces task cards, not the owner's unsubmitted form or
        // pending action. Reattach the same keyed DOM/editor on the next paint.
        resetViews() { for (const task of tasks.values()) {
            const focused = getDoc().activeElement;
            task.focused = task.host?.contains(focused) ? focused : null;
            task.host?.remove();
        } },
        retainCards(records) {
            for (const [id, task] of tasks) {
                if (task.finished && !records.has(id)) { clearViews(task); tasks.delete(id); }
            }
        },
        destroy() {
            languageWindow?.removeEventListener('ouro:language-changed', resay);
            destroyed = true; readAbort.abort(); for (const task of tasks.values()) clearViews(task); tasks.clear();
        },
    };
}
