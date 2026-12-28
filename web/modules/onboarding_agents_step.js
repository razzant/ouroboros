// Shared onboarding account connection and install-preview controller.
// Login and account truth remain in the same controller/store as Settings;
// draft compilation is read-only and completion is one atomic transaction.

import { apiClient } from './api_client.js';
import { ACCOUNTS_UNSUPPORTED_STATUS, claudexorStatus, accountRows, engineUnanswered, familyLabel, nextUpAccount } from './claudexor_status_store.js';
import { LOGIN_CARD_FULL, SIGN_IN_SCOPE_NOTE, createLoginCardController } from './harness_login_cards.js';
import { BOOTSTRAP_HARNESSES, familyStatus } from './harness_accounts.js';
import { harnessIdentityMarkup, saidMetaParts } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import { bindFamilyPrograms } from './model_program.js';
import {
    ALLOW_EMPTY_REVIEW_POOL,
    createAvailableSubagentsEditor,
} from './subagents_settings.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { MODEL_PROCESSING_PREFERENCES_KEY, ROUTE_KIND_AGENT_SESSION, kindServesModels, splitSessionTarget } from './route_editor_primitives.js';
import { offeredAccess } from './setup_restart.js';
import { tierMapKey } from './model_role_values.js';
import { PROVIDER_CARDS } from './settings_provider_cards.js';

// Every supported task harness in the linear Available-subagents compiler; reviewer policy stays a separate core-only projection (Agy is task-only, never omitted here).
export const AGENT_FAMILIES = BOOTSTRAP_HARNESSES.map((harness) => ({ harness }));

const REVIEW_CAPABLE_AGENT_HARNESSES = new Set(['claude', 'codex', 'cursor']);

// Completion must not hang on an engine that is down: three attempts over roughly 1.2 seconds convert a
// transport blip into a proven cancel; anything longer stops being a blip.
const LOGIN_RELEASE_RETRIES = 2;
const LOGIN_RELEASE_RETRY_MS = 600;

// A preview the engine did not answer (the store's `engineUnanswered`) judged no model draft:
// it stands for a draft edited while it was out, and only a status change or Retry asks again.

// ---------------------------------------------------------------------------
// Pure helpers.
// ---------------------------------------------------------------------------

export function connectedHarnesses(snapshot, { models = false } = {}) {
    // Which preset families the engine vouches a signed-in account for, in family order, from `accountRows` — the SSOT
    // projection — so this step and the accounts panel never disagree about "connected"; an OFF account is skipped, absent fail-open.
    // `models`: of them, the families with an account of a kind a model source admits (a token or an API key runs agents only).
    const passed = new Set(
        accountRows(snapshot)
            .filter((row) => row?.enabled !== false
                && String(row?.status?.verification || '') === 'passed'
                && (!models || kindServesModels(row.credential_kind)))
            .map((row) => String(row.harness || '')),
    );
    return AGENT_FAMILIES.map((f) => f.harness).filter((harness) => passed.has(harness));
}

// As in subscription_routable_harnesses, the pool must exist but spent quota does not disqualify a seat.
// If the program read failed, ask the server to check it instead of silently dropping its subscription.
function presetHarnesses(snapshot, catalogRead) {
    const seats = new Set(accountRows(snapshot, { subscriptionSeats: true }).map((row) => row.harness));
    return BOOTSTRAP_HARNESSES.filter((id) => seats.has(id) && nextUpAccount(snapshot, id)
        && (catalogRead !== 'ok' || snapshot.harnesses?.some((row) => row?.id === id && row.enabled)));
}

export function familyLabels(harnesses, snapshot, { catalogKnown = false } = {}) {
    // ONE authority, shared with the Agents tab: prefer the engine's own display_name, fall back to
    // the bootstrap product names. Passing the snapshot keeps this pure and node-testable; without
    // it the wizard would print a raw `claude` the day the engine renames a family or adds a fourth.
    return (harnesses || []).map(
        (harness) => familyLabel(harness, snapshot, { catalogKnown }),
    );
}

function joinLabels(labels) {
    if (labels.length <= 1) return labels[0] || '';
    return `${labels.slice(0, -1).join(', ')} and ${labels[labels.length - 1]}`;
}

/**
 * The declaration the wizard posts with the completion payload.
 *
 * `subscriptionsConnected` is a REQUEST ("go look at the daemon"), never an authority: the endpoint
 * re-reads live account state. A program may be named by that read before the page's own poll sees it.
 * Keep every explicit omission through Start, including while the roster is unread.
 */
export function subscriptionDeclaration({ connected = [], skipPresets = false, leftOut = [] } = {}) {
    return {
        subscriptionsConnected: (connected || []).some((name) => !leftOut.includes(name)),
        skipSubscriptionPresets: Boolean(skipPresets),
        ...(leftOut.length ? { skipSubscriptionPresetsFor: [...leftOut] } : {}),
    };
}

/** The programs a typed refusal names (`OnboardingPresetFailureResponse`) and whether the others make a set without
 *  them. A refusal about the engine or its accounts names none. */
const namedPrograms = (body) => (Array.isArray(body?.programs) && body.programs.length && body.programs.every(
    (row) => typeof row?.harness === 'string' && Object.hasOwn(PROGRAM_FAILURES, row.reason))
    ? { programs: body.programs, canExclude: body.can_exclude === true } : {});

const PROGRAM_FAILURES = {
    empty: '{names} listed no models.',
    unreadable: 'Could not read the models of {names}.',
    // The preview found no model there for the defaults; at Start a model of the shown agents is no longer listed.
    incompatible: 'A model the agents need is missing from {names}.',
};

/** What a refusal that names programs means for setup: each cause once with its programs, then what waits for it.
 *  `labels(harnesses)` says their names; `alone`: nothing is left to set up without them, so the way on is by hand. */
export function programFailureWords(programs, labels, { alone = false } = {}) {
    const causes = Object.entries(PROGRAM_FAILURES)
        .map(([reason, words]) => [words, programs.filter((row) => row.reason === reason).map((row) => row.harness)])
        .filter(([, harnesses]) => harnesses.length);
    return saidMetaParts([...causes.map(([words, harnesses]) => fmt(words, { names: labels(harnesses) })),
        'Agents and reviewers are not set up yet.',
        alone && 'Try again, or choose models yourself and skip agent defaults under Review.'], ' ');
}

/** A refusal that names programs stands in its own row with the ways on: beside the buttons goes only where to look. */
export const CHOOSE_ABOVE = 'Choose above how to continue.';

/** What setup goes on without: the programs `left` out, or agent defaults whole (`skipPresets`). `unmarked`: those whose
 *  agents stopped reviewing in the owner's edited list for it. */
export function leftOutWords(left, labels, { skipPresets = false, unmarked = [], missingAccess = false } = {}) {
    return saidMetaParts([skipPresets ? 'Agent defaults are skipped.' : fmt('Setup adds no agents for {names}.', { names: labels(left) }),
        unmarked.length > 0 && fmt('In your edited list, the Reviewer mark was removed from enabled agents of {names}.', { names: labels(unmarked) }),
        missingAccess && 'The Reviewer mark was removed from enabled agents without configured model access.',
        'You stay signed in and can add agents later in Settings › Agents.'], ' ');
}

/** Say only what changed in the returned list. A saved or operator list may have kept every mark. */
function removedMarks(before, after) {
    const still = new Set(after.items.filter((row) => row.review_eligible).map((row) => row.subagent_id));
    const removed = before.items.filter((row) => row.review_eligible && !still.has(row.subagent_id));
    const sessions = removed.filter((row) => row.route.kind === ROUTE_KIND_AGENT_SESSION);
    return { unmarked: [...new Set(sessions.map((row) => splitSessionTarget(row.route.target_id).harness))],
        missingAccess: sessions.length < removed.length };
}

/** Two rows: the programs setup can make no agents for, with the ways on, and what it goes on without, with the way
 *  back. Every step that shows agents or reviewers carries them (`paintPrograms` fills them). */
export function programRowsHtml() {
    return `
        <div id="onboarding-programs-row" class="wizard-access-row" hidden>
            <div id="onboarding-programs-note" class="wizard-inline-note" data-tone="warn" role="status" tabindex="-1"></div>
            <button id="onboarding-programs-retry" class="btn btn-default" type="button">Try again</button>
            <button id="onboarding-programs-skip" class="btn btn-default" type="button" hidden></button>
            <details class="ui-disclosure"><summary>Details</summary><pre id="onboarding-programs-raw" data-i18n-server class="ui-result-details"></pre></details>
        </div>
        <div id="onboarding-left-out-row" class="wizard-access-row" hidden>
            <div id="onboarding-left-out-note" class="wizard-inline-note" role="status" tabindex="-1"></div>
            <button id="onboarding-left-out-undo" class="btn btn-default" type="button"></button>
        </div>
    `;
}

/**
 * True when the engine's declared model sources (the catalog's `model_sources`) are known and none of
 * the connected accounts can serve one: these accounts run agents, and no model discovery can change that.
 * `models`: the connected families whose account a model can use (`connectedHarnesses`), all of them unless told.
 * An empty list is unknown, never "none".
 */
export function agentsOnlyAccess(connected = [], sources = [], models = connected) {
    const serving = new Set((sources || []).map((source) => String(source?.credentialHarness || '')));
    return connected.length > 0 && serving.size > 0 && !models.some((harness) => serving.has(harness));
}

const READ_WORDS = { not_read: 'is not available yet', partial: 'is incomplete', stale: 'is out of date' };

/**
 * What the Accounts step's access row and its API section badge say for the current reads: facts in, words out.
 * `continueBlocked` is the Continue button's own state, so the note never offers a step the button refuses; `proven`:
 * the `configured` access answered or was saved, which alone the badge calls so.
 */
export function accessRowState({ connected = [], models = connected, sources = [], read = 'ok', checking = false, readErrors = '',
    previewError = '', named = false, omitted = false, configured = false, proven = configured, continueBlocked = false } = {}) {
    const agentsOnly = agentsOnlyAccess(connected, sources, models);
    const list = `The model list ${READ_WORDS[read] || 'could not be read'}. ${readErrors && '{errors}'} Your choices are kept.`;
    const note = [checking ? 'Checking model sources…' : '',
        !checking && read !== 'ok' && connected.length ? (readErrors ? fmt(list, { errors: readErrors }) : list) : '',
        previewError && !named ? fmt(`Automatic assignments could not be prepared: {error} ${continueBlocked ? 'Retry.'
            : 'Retry, or Continue to choose models yourself.'}`, { error: previewError }) : ''];
    return {
        note: saidMetaParts(note, ' '),
        // A healthy read that names the connected accounts agents only leaves discovery nothing to retry; one refused for
        // `named` programs is tried again from their own row, and agents `omitted` from setup return from theirs.
        retryHidden: named ? read === 'ok' : (!connected.length || (read === 'ok' && (omitted || (!configured && agentsOnly)))) && !previewError,
        // Accounts the engine names agents only leave this section the way forward, not "Optional"; while the list is
        // unread it stays one of the ways the reason beside Continue names, as with nothing connected.
        badge: proven ? 'Configured' : agentsOnly ? '' : 'Optional',
    };
}

/** Why Accounts cannot continue while the engine still recovers: a wait, no fault of the draft. */
export const ENGINE_WAIT_REASON = 'Wait until Claudexor is ready, enter an API key, or choose a local model before continuing.';

/** Why Accounts cannot continue while nothing connected can serve a model role, with the way forward. */
export function mainSourceReason(connected = [], sources = [], { models = connected, snapshot, catalogKnown = false, recovering = false } = {}) {
    if (recovering) return ENGINE_WAIT_REASON;
    if (!connected.length) return 'Connect Codex, enter an API key, or choose a local model before continuing.';
    if (!agentsOnlyAccess(connected, sources, models)) {
        return 'Could not confirm that a connected account can run Ouroboros’s own model. '
            + 'Retry model discovery, add an API key, or choose a local model.';
    }
    const serving = sources.map((source) => String(source.label || source.id)).join(' or ');
    // A connected family the engine does serve models for has no account of the kind a model needs.
    const barred = familyLabels(connected.filter((harness) => sources.some((source) => source?.credentialHarness === harness)),
        snapshot, { catalogKnown }).join(' or ');
    return `${joinLabels(familyLabels(connected, snapshot, { catalogKnown }))} can run agents; `
        + `Ouroboros itself still needs a model. ${barred ? `No ${barred} account here is signed in through Claudexor, which a model needs. ` : ''}`
        + `Connect ${serving}, add an API key, or choose a local model.`;
}

/** Open provider/local/model draft shared by preview and final completion. */
export function onboardingSettingsDraft({
    state = {}, providerFields = [], budgetFields = [], modelSlots = [],
    trim = (value) => String(value || '').trim(),
} = {}) {
    const clean = (value) => trim(value);
    return {
        OUROBOROS_CONNECTIONS: state.connections || [],
        ...(state.connections_if_unchanged !== undefined ? { connections_if_unchanged: state.connections_if_unchanged } : {}),
        ...Object.fromEntries(providerFields.map(
            (field) => [field.settingKey, clean(state[field.stateKey])],
        )),
        // The saved legacy address, so readiness and discovery read the pair the runtime reads;
        // no wizard field edits it, and completion keeps the saved value.
        ...(clean(state.legacyCompatibleBaseUrl) ? { OPENAI_BASE_URL: clean(state.legacyCompatibleBaseUrl) } : {}),
        ...Object.fromEntries(budgetFields.map(  // a limit blanked here asks for the default; one left out keeps the saved
            (field) => [field.settingKey, state[field.stateKey] === '' ? '' : Number(state[field.stateKey] || 0)],
        )),
        OUROBOROS_SKILLS_REPO_PATH: clean(state.skillsRepoPath),
        LOCAL_MODEL_SOURCE: clean(state.localSource),
        LOCAL_MODEL_FILENAME: clean(state.localFilename),
        LOCAL_MODEL_CONTEXT_LENGTH: Number(state.localContextLength || 0),
        LOCAL_MODEL_N_GPU_LAYERS: String(state.localGpuLayers ?? '').trim() === '' ? -1 : Number(state.localGpuLayers),
        LOCAL_MODEL_CHAT_FORMAT: clean(state.localChatFormat),
        LOCAL_ROUTING_MODE: clean(state.localSource)
            ? (clean(state.localRoutingMode) || 'cloud') : 'cloud',
        ...Object.fromEntries(modelSlots.map(
            (slot) => [slot.settingKey, clean(state[slot.stateKey])],
        )),
        OUROBOROS_MODEL_ACCOUNTS: state.modelAccounts || {},
        OUROBOROS_MODEL_CONTEXT_WINDOWS: state.modelContextWindows || {},
        ...(state.modelProcessingPreferences !== undefined ? { [MODEL_PROCESSING_PREFERENCES_KEY]: state.modelProcessingPreferences } : {}),
        OUROBOROS_RUNTIME_MODE: clean(state.runtimeMode) || 'advanced',
    };
}

const RIGHTS_AND_LIMITS = ['OUROBOROS_RUNTIME_MODE', 'TOTAL_BUDGET', 'OUROBOROS_PER_TASK_COST_USD', 'OUROBOROS_SKILLS_REPO_PATH'];

/** The draft as setup sends it, without what neither it nor an earlier Start of this page changed from the form as it
 *  `opened`: that says nothing of a choice saved meanwhile in another window, and the server keeps what is saved for a
 *  field the body does not name. So go the access level, the limits, the skills folder and a provider's blank fields. */
export function ownChanges(draft, opened, starts) {
    const text = (form, key) => String(form[key] ?? '').trim();
    const untouched = (keys) => keys.every((key) => [draft, ...starts].every((form) => !(key in form) || text(form, key) === text(opened, key)));
    const left = [...RIGHTS_AND_LIMITS.filter((key) => untouched([key])),
        ...PROVIDER_CARDS.map((card) => [...card.fields, card.consent].flatMap((field) => field?.settingKey ?? []))
            .filter(untouched).flat().filter((key) => !text(draft, key))];
    return Object.fromEntries(Object.entries(draft).filter(([key]) => !left.includes(key)));
}

/** Settings' local-only Fallback (`initialState.localFallbackOnly`) reads as Main's local label, which is no saved chain:
 *  a draft names it untouched in `propose_models` until an edit types, picks, adds or removes a Fallback route (the roles
 *  editor's `route`). From then on its text is the owner's, that very label included; it is never told by the text. */
export const keptLocalFallback = (state) => (state.localFallbackOnly === true ? ['OUROBOROS_MODEL_FALLBACKS'] : []);

/** Accept an answer for the draft plus the proposals the wizard will actually take. If some differ, or the role tier
 *  map Start sends on those final routes (`tiersOf`: a kept old tier fills a role a proposal leaves serving itself)
 *  differs from the one asked with, ask once for the held draft, keeping the existing preview generation check and
 *  the request's tier read and choice. */
export function heldModelPreview(request, answer, held, mayPropose, kept, tiersOf = (draft) => draft) {
    const proposed = answer?.model_settings || {};
    const final = Object.fromEntries(Object.entries(held).map(([key, value]) => [key, mayPropose.has(key) && key in proposed ? proposed[key] : value]));
    const next = tiersOf({ ...request, ...final });
    return Object.entries(final).some(([key, value]) => value !== (key in proposed ? proposed[key] : request[key]))
        || tierMapKey(next[MODEL_PROCESSING_PREFERENCES_KEY]) !== tierMapKey(request[MODEL_PROCESSING_PREFERENCES_KEY])
        ? { ...next, propose_models: kept } : null;
}

/** While it is kept, the Fallback shown is what the server reads from the choice (server_runtime.local_fallback_only):
 *  Main's local label while the Fallback lane runs local (`localOn`), the saved blank once it does not, never a key's
 *  default. `adopt(patch)` puts a changed one into the shown roles editor. */
export function followKeptFallback(state, localOn, adopt) {
    if (state.localFallbackOnly !== true) return;
    const main = String(state.mainModel || '').trim();
    const value = main && localOn ? (main.endsWith(' (local)') ? main : `${main} (local)`) : '';
    if (value !== state.fallbackModel) adopt({ OUROBOROS_MODEL_FALLBACKS: (state.fallbackModel = value) });
}

export const UNCONFIRMED_COMPLETION_TEXT =
    'Onboarding was not confirmed: the server answered without the completion receipt.';

export const MALFORMED_RECEIPT_CODE = 'malformed_completion_receipt';
export const COMPLETION_REPLY_LOST_CODE = 'completion_reply_lost';

// What "Check status" says about the attempt it read back (docs/CLIENT_CONTRACT.md §4).
export const SAVE_NOT_CONFIRMED_TEXT = 'This save is not confirmed. Your draft remains here. '
    + 'You can check again or choose Retry save.';
export const SAVE_STORED_TEXT = 'This save is stored. Setup completion and restart requirements are not yet confirmed.';
// A retry refused before writing anything, while an earlier save's outcome was still open.
export const EARLIER_SAVE_KEPT_TEXT = 'This retry was not saved. The earlier save may still be finishing; Check status reads that save.';
// That earlier save is confirmed, but the owner changed the values since it was sent.
export const EARLIER_SAVE_OTHER_VALUES_TEXT = 'The earlier save is confirmed, but it does not contain the values shown now. '
    + 'Start Ouroboros to save them.';

/**
 * How the wizard READS the completion endpoint's answer. Pure, so every branch is asserted without a transport.
 *
 * A 2xx is NOT a completion by itself: the success envelope carries the saved runtime mode and whether a restart is
 * needed, so a shape-blind `ok` would announce a finished setup while discarding them. A body that will not parse is
 * UNKNOWN, not empty — substituting `{}` made a 200 carrying HTML (a proxy error page, a login redirect) look like
 * success, because `{}` is truthy. Neither that body nor an error page the endpoint did not write says whether the
 * save landed: both read as `saved: null`, which only this attempt's read-back settles.
 *
 * @returns {{receipt: object}|{failure: object}}
 */
export function readCompletionAnswer({ status = 0, ok = false, parsed = false, data = null } = {}) {
    const body = data && typeof data === 'object' ? data : {};
    if (!ok) {
        // TYPED refusals (daemon unreachable, a program with nothing to run,
        // an install that stopped being first-run) keep their code, the engine's
        // own sentence, the programs it names, the skip offer, and whether bytes reached disk.
        return {
            failure: {
                message: String(body.error || `HTTP ${status}`),
                status,
                code: String(body.code || ''),
                detail: String(body.detail || ''),
                canSkip: Boolean(body.can_skip),
                ...namedPrograms(body),
                // Tri-state, as the server sends it: `null` is the typed 503
                // `settings_save_timeout` — the save body kept running in the
                // server past its bound, so whether the bytes landed is
                // genuinely UNKNOWN. Collapsing it to `false` would offer a
                // blind re-save over a transaction that may already be on disk.
                saved: parsed && typeof body.saved === 'boolean' ? body.saved : null,
                // `post_commit_failed` is what the server actually sends (see
                // the gateway contract); `stage` was a name this reader made up,
                // so a real post-commit envelope parsed to '' and the owner lost
                // the one word saying WHICH step failed after their settings had
                // already landed. Both spellings are read so a stored or proxied
                // older body is not silently dropped.
                stage: String(body.post_commit_failed || body.stage || ''),
                // What a server engine would receive, to confirm on the same Start (remote_recipients).
                ...(body.recipients && typeof body.recipients === 'object' ? { recipients: body.recipients } : {}),
                // The ticks whose source changed since the page showed them (409 `starter_source_changed`).
                ...(Array.isArray(body.items) ? { items: body.items.filter((item) => typeof item === 'string') } : {}),
            },
        };
    }
    if (!parsed
        || body.ok !== true
        || typeof body.runtime_mode !== 'string'
        || typeof body.restart_required !== 'boolean') {
        return {
            failure: {
                message: tx(UNCONFIRMED_COMPLETION_TEXT),
                status,
                code: MALFORMED_RECEIPT_CODE,
                detail: '',
                canSkip: false,
                saved: null,
                stage: '',
            },
        };
    }
    return { receipt: body };
}

/** A fresh id for ONE explicit save, made before sending so a lost answer can still be asked about. */
export function completionAttemptId(cryptoImpl = globalThis.crypto) {
    const bytes = cryptoImpl.getRandomValues(new Uint8Array(16));
    return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

/** POST the completion and read its answer; a request that got no answer at all is unknown, too. */
export async function postCompletion(endpoint, payload, fetchImpl = fetch) {
    let response;
    try {
        response = await fetchImpl(endpoint, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
        });
    } catch (error) {
        return { failure: { message: fmt('The answer to this save did not arrive ({error}).', { error: String(error?.message || error) }),
            status: 0, code: COMPLETION_REPLY_LOST_CODE, detail: '', canSkip: false, saved: null, stage: '' } };
    }
    let data = null;
    try { data = await response.json(); } catch { data = null; }
    const parsed = Boolean(data) && typeof data === 'object';
    return withOffer(response, readCompletionAnswer({ status: response.status, ok: response.ok, parsed, data: parsed ? data : {} }));
}

/** An answer that confirms the save says in its header whether the first setup's restart is offered (setup_restart.js). */
const withOffer = (response, answer) => (answer.receipt && offeredAccess(response)
    ? { ...answer, receipt: { ...answer.receipt, offeredAccess: offeredAccess(response) } } : answer);

/**
 * What became of ONE attempt (`OnboardingAttemptResponse`), as the wizard acts on it: only its own
 * receipt completes; a recorded failure is shown like the POST answer it was; stored and unconfirmed
 * keep the draft. Readiness is never asked: a provider saved earlier already passes it.
 */
export function completionAttemptOutcome(data) {
    const body = data && typeof data === 'object' ? data : {};
    const receipt = body.saved === true && body.receipt
        ? readCompletionAnswer({ status: 200, ok: true, parsed: true, data: body.receipt }).receipt : null;
    if (receipt) return { state: 'completed', receipt };
    if (body.saved === false || (body.saved === true && body.post_commit_failed)) {
        return { state: 'failed', failure: { message: String(body.error || tx('The save did not complete.')), status: 200,
            code: String(body.code || ''), detail: '', canSkip: false, saved: body.saved, stage: String(body.post_commit_failed || '') } };
    }
    return body.saved === true ? { state: 'stored', text: SAVE_STORED_TEXT } : { state: 'unconfirmed', text: SAVE_NOT_CONFIRMED_TEXT };
}

/** Read back one attempt by its id; an unreadable answer stays unknown and claims nothing. */
export async function readCompletionAttempt(attemptId, fetchImpl = fetch) {
    const unread = (error) => ({ state: 'unreadable', text: fmt('Could not check the save status: {error}. Try again in a moment.', { error: String(error) }) });
    let response, data = null;
    try {
        response = await fetchImpl(`/api/onboarding/complete?attempt=${encodeURIComponent(attemptId)}`,
            { cache: 'no-store', headers: { Accept: 'application/json' } });
        data = await response.json();
    } catch (error) {
        if (!response) return unread(error?.message || error);
    }
    if (!response.ok || !data || typeof data !== 'object') {
        return unread(data?.error || `HTTP ${response.status}`);
    }
    return withOffer(response, completionAttemptOutcome(data));
}

export function completionFailureNotice(error) {
    // What the wizard SHOWS when completion did not succeed, and whether the finish-without-agent-defaults escape is
    // genuinely on offer. A typed refusal (engine unreachable, no seat satisfying a live model id, an install that
    // stopped being first-run) carries its own sentence in `detail`, and collapsing it into one generic "failed to
    // save" would leave the owner with a wizard that will not finish and no way to know why.
    //
    // `saved` is read HONESTLY: a refusal persisted nothing and a post-commit failure did persist, so the escape hatch
    // is offered only when nothing is on disk. `saved === null` is the third state (503 `settings_save_timeout`, or an
    // answer that never arrived or was not the endpoint's): the wizard offers "Check status" there rather than a retry — a second write over an unknown first is what it forbids.
    const message = String(error?.message || error || tx('Failed to save onboarding settings.'));
    const detail = String(error?.detail || '').trim();
    const saved = error?.saved === null ? null : Boolean(error?.saved);
    const parts = [{ raw: message }, { raw: detail }];  // the server's words, beside the page's own below
    if (saved) {
        parts.push(fmt(`Your settings WERE written${error?.stage ? ' — the step that failed afterwards was {stage}' : ''}`
            + '. Restart Ouroboros to pick them up rather than filling this in again.', { stage: error?.stage }));
    } else if (saved === null) {
        parts.push('The save result is unknown. Your draft has not been discarded. '
            + 'Use "Check status" to read the result of this save.');
    }
    return {
        code: String(error?.code || ''),
        saved,
        saveUnknown: saved === null,
        canSkip: Boolean(error?.canSkip) && saved === false,
        text: saidMetaParts(parts, ' — '),
        authored: parts.filter((part) => typeof part === 'string' || part.raw).length < 2,  // the server's sentence alone
    };
}

export function agentsOutcomeText(connected = [], {
    accountsKnown = true,
    accountsUnsupported = false,
    recovering = false,
    catalogKnown = false,
    suggested = connected,
    snapshot,
    models = connected,
} = {}) {
    // What the owner is told BEFORE finishing: the preview proposes the rows before Start, and Start saves the
    // list as shown, an emptied one included (`keeps_posted`), so no addition is promised for later. A program not
    // `suggested` has no rows there to check; the row beneath the card says why (`programRowsHtml`).
    if (accountsUnsupported) {
        return 'Subscriptions can’t be connected until a newer Claudexor runs. Your draft is kept; '
            + 'configure API access to continue.';
    }
    // The note above says that the engine recovers, the reason beside Continue what to do meanwhile.
    if (!accountsKnown && recovering) return 'Your draft is kept.';
    // Any other gap has its one sentence in that note; with nothing connected the rows and that reason say what to do.
    if (!accountsKnown || !connected.length) return '';
    const labels = joinLabels(familyLabels(connected, snapshot, { catalogKnown }));
    const reviewerHarnesses = suggested.filter(
        (harness) => REVIEW_CAPABLE_AGENT_HARNESSES.has(harness),
    );
    const taskOnlyHarnesses = suggested.filter(
        (harness) => !REVIEW_CAPABLE_AGENT_HARNESSES.has(harness),
    );
    const clauses = [`Signed in to ${labels}.${suggested.length
        ? ' Check the suggestions under Models → Available subagents. Start saves the list you leave there.' : ''}`];
    if (reviewerHarnesses.length) {
        const reviewerLabels = familyLabels(reviewerHarnesses, snapshot, { catalogKnown });
        clauses.push(`${joinLabels(reviewerLabels)} can `
            + 'also move commit, plan, skill and result review.');
    }
    if (taskOnlyHarnesses.length) {
        const taskOnlyLabels = familyLabels(taskOnlyHarnesses, snapshot, { catalogKnown });
        clauses.push(`${joinLabels(taskOnlyLabels)} `
            + `${taskOnlyHarnesses.length === 1 ? 'is task-only and does' : 'are task-only and do'} `
            + 'not change reviewer routes.');
    }
    // What Main still needs is said once, beside Continue, and only while it is true (`mainSourceReason`).
    if (models.includes('codex')) clauses.push('Codex can also supply your model roles without an API key.');
    clauses.push(SIGN_IN_SCOPE_NOTE);
    return clauses.join(' ');
}

export function familyStatusText(snapshot, harness, { accountsKnown = true, accountsUnsupported = false } = {}) {
    if (accountsUnsupported) return { tone: 'muted', text: ACCOUNTS_UNSUPPORTED_STATUS };
    if (!accountsKnown) return { tone: 'muted', text: 'Not checked' };
    const status = familyStatus(accountRows(snapshot).filter((row) => row.harness === harness));
    return { tone: status.tone, text: status.label };
}

export function subagentPreviewStatusSignature(view, snapshot, subscriptions) {
    return JSON.stringify([
        view?.reads?.catalog || '',
        view?.reads?.accounts || '',
        subscriptions,
        (snapshot?.harnesses || []).map((harness) => [
            String(harness?.id || ''),
            String(harness?.models_error || ''),
            (harness?.models || []).map((model) => String(model?.id || model?.value || model || '')),
        ]),
        accountRows(snapshot).map((row) => [
            String(row?.harness || ''),
            String(row?.profileId || row?.profile_id || row?.id || ''),
            row?.enabled !== false,
            String(row?.status?.verification || ''),
        ]),
    ]);
}

// ---------------------------------------------------------------------------
// View.
// ---------------------------------------------------------------------------

export function familyRowHtml(family, { status, connected = false, connectable = true, program = '', missing = null, profile = '', choices = null, picked = '', newAccount = false, models = false }) {
    // Equivalent rows (docs/DESIGN.md §6): only status text and action differ; a missing program is said and its press installs it first.
    // `choices` is the explicit pick of an existing saved account (§7): no profile is guessed onto the one press, a switched-off account,
    // or one Google refuses where it runs (`away`, said beside its name, #793), is listed as a disabled option — never used or
    // re-enabled — and an empty choice cannot act; `newAccount` is the row's one press that starts a NEW unnamed sign-in instead.
    // A fresh row starts on the placeholder, never on the first option.
    const absent = Boolean(missing) && !connected;
    const said = absent ? { tone: 'muted', text: 'Not installed where Claudexor runs' } : status;
    const action = connected || newAccount ? 'Add another' : absent ? (missing.installable ? 'Install & connect' : '') : 'Connect';
    const pick = choices?.some((choice) => choice.id === picked && !choice.disabled) ? picked : '';
    const accountSelect = choices?.length ? `<select class="ui-control agent-account-choice" data-agent-account aria-label="Account">`
        + `${pick ? '' : '<option value="" disabled selected>Account…</option>'}`
        + `${choices.map((choice) => `<option value="${escapeHtml(choice.id)}"${choice.disabled ? ' disabled' : ''}${choice.id === pick ? ' selected' : ''}${choice.away ? '' : ' data-i18n-authored'}>${escapeHtml(choice.away ? fmt('{account} · unavailable in this location', { account: choice.id }) : choice.id)}</option>`).join('')}</select>` : '';
    return `
        <div class="agent-family-row" data-agent-family="${escapeHtml(family.harness)}">
            <span class="agent-family-identity">
                <span class="agent-family-heading">
                ${harnessIdentityMarkup(family.harness, { label: family.label, className: 'agent-family-name' })}
                <span class="agent-family-purpose">${family.harness === 'codex' ? 'Models + agents · Recommended' : models ? 'Models + agents' : 'Agents'}</span>
                </span>
                <span class="agent-family-status" data-tone="${escapeHtml(said.tone)}">${escapeHtml(said.text)}</span>
                ${program}
            </span>
            ${connectable && action ? `${accountSelect}<button type="button" class="btn btn-default"${accountSelect && !pick && !newAccount ? ' disabled' : ''} data-agent-connect="${escapeHtml(family.harness)}"${newAccount ? ' data-agent-new' : ''}${!connected && profile ? ` data-agent-profile="${escapeHtml(profile)}"` : ''}>
                ${escapeHtml(action)}
            </button>` : ''}
        </div>
    `;
}

export function familyListHtml(snapshot, {
    accountsKnown = true,
    accountsUnsupported = false,
    catalogKnown = false,
    programLine = () => '',
    programMissing = () => null,
    others = '',  // the engine's other programs it lacks, each installed by its own press (model_program.js `others`)
    chosen = {},  // the account each family's row is standing on (§7), so a rebuild re-renders the same pick
    modelFamilies = [],  // families whose accounts the engine declares a model source for (the catalog's sources)
} = {}) {
    const connected = new Set(accountsKnown ? connectedHarnesses(snapshot) : []);
    return AGENT_FAMILIES.map((family) => {
        const own = accountRows(snapshot).filter((row) => row.harness === family.harness), missing = programMissing(family.harness);
        const connectedFamily = connected.has(family.harness);
        // The one press may carry a named profile only from a CURRENT roster read, and only for a
        // single account the owner has not switched off and Google does not refuse where it runs (#793):
        // a remembered row is no one's choice, and a disabled account is installed for, never silently
        // signed back in (§7). Elsewhere the saved accounts become an explicit choice; a missing program
        // installs from the row's press only where that single usable account (or a read empty) leaves
        // nothing to choose between.
        // The shortcut is NATURAL only on a fresh row: an answer the owner gave that this roster no
        // longer offers must not turn the sole survivor into the press's silent profile — the survivor
        // renders as that explicit choice (placeholder until the owner names it), never as a substitute.
        const remembered = String(chosen?.[family.harness] || '');
        const sole = own.length === 1 ? String(own[0].profile_id || '') : '';
        const profile = accountsKnown && own.length === 1 && own[0].enabled !== false && !own[0].location_refusal
            && (!remembered || remembered === sole) ? sole : '';
        const row = Boolean(missing) && !connectedFamily && accountsKnown && own.length <= 1 && (own.length === 0 || profile);
        // The picker names every saved account, the switched-off and refused ones among them as disabled options (§7).
        const choices = accountsKnown && !connectedFamily && !profile && own.length && !missing
            ? own.map((candidate) => ({ id: String(candidate.profile_id || ''), away: Boolean(candidate.location_refusal),
                disabled: candidate.enabled === false || Boolean(candidate.location_refusal) })).filter((choice) => choice.id) : null;
        // A remembered pick survives only while the CURRENT roster still offers it ENABLED — never a removed or switched-off stand-in.
        const picked = choices?.some((choice) => choice.id === chosen?.[family.harness] && !choice.disabled)
            ? chosen[family.harness] : '';
        // Nothing usable left to choose with the program installed: the ordinary Add another is the separate step to a NEW account (§7).
        const newAccount = Boolean(choices) && !choices.some((choice) => !choice.disabled);
        // The press is withheld for an absent program the engine cannot install, and while the program is missing
        // with saved accounts but no single usable default: the line installs only, and a Connect there would
        // start an unnamed second account (§7). A connected family keeps its Add another — its sign-in proved the program runs.
        const pressable = !accountsUnsupported && !(missing && !missing.installable)
            && !(Boolean(missing) && !connectedFamily && !row && own.length > 0);
        return familyRowHtml({ ...family, label: familyLabel(family.harness, snapshot, { catalogKnown }) }, { connectable: pressable,
            status: familyStatusText(snapshot, family.harness, { accountsKnown, accountsUnsupported }), connected: connectedFamily,
            program: programLine(family.harness, { install: Boolean(missing) && !row }),
            missing: row ? missing : null, profile, choices, picked, newAccount, models: modelFamilies.includes(family.harness),
        });
    }).join('') + others;
}

export function agentsStepHtml() {
    // The static skeleton. Everything that moves (family rows, the service note, the outcome
    // sentence) is patched in place afterwards, so a status tick never rebuilds the login card.
    return `
        <div class="panel-card" id="agents-accounts">
            <h3>Subscriptions</h3>
            <div id="agents-status-row" class="wizard-access-row" hidden>
                <div id="agents-status-note" class="wizard-inline-note agent-service-note"></div>
                <button id="agents-retry" class="btn btn-default" type="button" hidden>Try again</button>
            </div>
            <div id="agents-family-list" class="agent-family-list"></div>
            <div class="wizard-inline-note agent-limits-note">Subscription limits still apply. This connection does not enable paid credits or change your provider's spending limits.</div>
            <div id="agents-login-host"></div>
            <div id="agents-outcome" class="agent-outcome"></div>
        </div>
    `;
}

// ---------------------------------------------------------------------------
// The controller.
// ---------------------------------------------------------------------------

/**
 * @param {object} options
 * @param {Function} [options.doc]        `document`, or a getter for it
 * @param {object}   [options.store]      the shared Claudexor status store
 * @param {Function} [options.fetchImpl]  transport for the login card
 * @param {Function} [options.isVisible]  is the Agents step on screen right now
 * @param {Function} [options.onChange]   called with the connected harness list and, of it, the families a model can use
 * @param {Function} [options.previewPayload] current open provider/local draft
 * @param {Function} [options.previewTransport] injectable preview request
 * @param {Function} [options.heldPreview] (request, answer) → the request to ask instead for roster and limits, or null
 * @param {Function} [options.onIncluded] called with `{ skipPresets, leftOut }` before the list is made anew for them
 * @param {Function} [options.onRetry] the one press that reads accounts, models and the preview again
 * @param {Function} [options.setup]   `{ byHand, busy, saving, access }`: can the owner choose models, are presses held,
 *   is Start saving, can setup run without a subscription (null: no key or local model, false: a key refused or not answered yet)
 * @param {Function} [options.onSubagentsChange] receives the editable canonical list
 * @param {object}   [options.setupContract] provider names and native session account scope
 * @returns {object} controller
 */
export function createAgentsStep({
    doc = () => (typeof document === 'undefined' ? null : document),
    store = claudexorStatus,
    fetchImpl = null,
    isVisible = () => true,
    onChange = () => {},
    previewPayload = () => ({}),
    previewTransport = (payload) => apiClient.previewOnboardingSubagents(payload),
    heldPreview = () => null, onIncluded = () => {}, onRetry = () => {}, setup = () => ({ byHand: true, busy: false }),
    onSubagentsChange = () => {}, readApiCatalog, apiCatalogAllowed, supportsScopes,
    setupContract = {},
    onSetupPreview = () => {},
    onPreviewStatus = () => {},
    onStatus = () => {},
    maintenanceApi = apiClient,
} = {}) {
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    const state = {
        connected: [],
        subscriptions: [],  // an unanswered poll does not cancel an earlier request to check subscriptions
        models: [],
        skipPresets: false,
        leftOut: [],  // the programs the owner goes on without, kept while one is signed out
        named: null,  // the last refusal that named programs, from the preview or from Start, until either answers otherwise
        startRefused: false,  // Start refused the agent defaults, and no preview has answered since
        rebuild: false,  // the owner changed what setup includes, and the list does not show it yet
        ownList: null,  // an edited list before that change and after it, and the programs that lost their reviewers in it
        generated: false,  // the list shown came from agent defaults, not from what is saved
        disposed: false,
        unsubscribe: null,
        pageHideBound: null,
        pageHideTarget: null,
        listHtml: null,
        previewGeneration: 0,
        accountChoice: {},
        previewAppliedSignature: '',
        previewPending: false,
        previewRetryAfter: null,
        previewFailure: null,
        previewStatusSignature: '',
        modelFamilies: [],
    };

    function el(id) {
        return getDoc()?.getElementById(id) || null;
    }

    function accountsKnown() {
        return Boolean(store.accountsKnown);
    }

    // FULL, not compact (phase 2 disclosed the gap): compact omits the paste-code entry and the
    // collapsed terminal fallback, so a Claude login whose localhost callback cannot complete —
    // exactly the remote/headless first run — would have no way to finish. Onboarding mounts the
    // same card Settings mounts.
    function createLogin() {
        return createLoginCardController({
            host: () => el('agents-login-host'),
            store,
            mode: LOGIN_CARD_FULL,
            doc: getDoc,
            ...(fetchImpl ? { fetchImpl } : {}),
            ...programs.loginHooks(),
            // The rows' own decision (§7), honoured inside the card too — an open name face's submit included.
            signInWithheld: (harness) => {
                const missing = programs.missing(harness);
                const family = familyLabel(harness, store.snapshot || {}, { catalogKnown: Boolean(store.catalogKnown) });
                if (missing && !missing.installable) {
                    return fmt('{family} is not installed where Claudexor runs and cannot be installed here.', { family });
                }
                // The competing-install fence lives HERE, at the one boundary every sign-in of this
                // step passes (Connect, Add another, the name form, a retry): while this family's
                // install is unresolved and its program is not observed installed, a new create would
                // orphan one of the two jobs.
                if (programs.competingInstall?.(harness)) {
                    return fmt('{family} is still being installed. Connect once that install finishes.', { family });
                }
                return '';
            },
            refuseDisabled: true,
            // Another sign-in the card found running answers later (#5499): revealed once above the pinned footer
            // (the page's scroll padding), unless the page has moved meanwhile.
            reveal: () => {
                const win = getDoc()?.defaultView;
                const top = win?.scrollY;
                return (node) => { if (win && win.scrollY === top) node?.scrollIntoView?.({ block: 'nearest' }); };
            },
            onSettled: () => { void programs.read(); paint(); },
        });
    }

    // Each family's program line (docs/DESIGN.md §7), the same one an opened model chooser shows.
    const programs = bindFamilyPrograms({ harnesses: AGENT_FAMILIES.map((f) => f.harness), store, api: maintenanceApi,
        visible: () => isVisible() && Boolean(el('agents-family-list')), onChange: () => paint() });
    let login = createLogin();
    const subagents = createAvailableSubagentsEditor({
        hostId: 'onboarding-available-subagents',
        doc: getDoc,
        win: () => getDoc()?.defaultView,
        store,
        onChange: onSubagentsChange,
        readApiCatalog, apiCatalogAllowed, supportsScopes,
        baseline: 'generated', nativeSessionAccountScope: setupContract.nativeSessionAccountScope,
    });

    // A draft goes with the read of the saved agents it descends from: the server refuses once those moved.
    const assignmentGuard = () => (subagents.assignmentsRead ? { assignments_if_unchanged: subagents.assignmentsRead } : {});

    const declaration = () => subscriptionDeclaration({ connected: state.subscriptions, skipPresets: state.skipPresets, leftOut: state.leftOut });
    const failedPrograms = () => (state.skipPresets ? []
        : (state.named?.programs || []).filter((row) => !state.leftOut.includes(row.harness)));
    const labelsOf = (harnesses) => familyLabels(harnesses, store.snapshot, { catalogKnown: Boolean(store.catalogKnown) }).join(', ');
    // With the access setup had then: the server judged for that one whether it can go on without the programs named.
    const nameRefusal = (failure) => { state.named = failure.programs ? { ...failure, access: setup().access } : null; };

    // The list as the owner edited it; '' while it is untouched, for the server then makes it anew and is never sent it.
    const editedList = () => (subagents.dirty || subagents.allowEmptyReviewPool ? JSON.stringify(subagents.setting) : '');

    // Whether it is still as the last change of `include` left it. Setup chose its reviewers then, so like a generated
    // list it is made anew for every later draft, from what the owner had written, until the owner edits it.
    const recovered = () => Boolean(state.ownList) && state.ownList.shown === editedList();

    // A roster sent goes with its confirmed empty pool, as Start sends it: the preview then picks no reviewer for it.
    function previewRequest() {
        return {
            ...(previewPayload() || {}),
            ...(editedList() ? { OUROBOROS_SUBAGENTS: recovered() ? state.ownList.before : subagents.setting, ...assignmentGuard(),
                ...(subagents.allowEmptyReviewPool ? { [ALLOW_EMPTY_REVIEW_POOL]: true } : {}) } : {}),
            ...declaration(),
        };
    }

    function currentPreviewSignature() {
        return JSON.stringify(previewRequest());
    }

    function previewMoved() {
        paintPrograms();
        onPreviewStatus();
    }

    /** The one change of what setup includes: the list follows at once, an edited one too, and nothing is saved. */
    function include(change) {
        Object.assign(state, change, { rebuild: true });
        onIncluded({ skipPresets: state.skipPresets, leftOut: [...state.leftOut] });
        paint();
        return refreshSubagentsPreview({ force: true });
    }

    // A remount or second press can ask for the same draft while it is being read. A status
    // change supersedes the read. Navigation then follows the new answer, never a stale refusal.
    let latest;
    function refreshSubagentsPreview({ force = false } = {}) {
        if (state.disposed || setup().saving) return Promise.resolve(false);
        const payload = previewRequest();
        const signature = JSON.stringify(payload);
        if (state.previewPending && latest?.signature === signature && latest.status === state.previewStatusSignature) return latest.answer;
        if (!force && !state.rebuild && !state.previewFailure && !state.startRefused && subagents.loaded
                && signature === state.previewAppliedSignature) return Promise.resolve(true);
        const request = { signature, status: state.previewStatusSignature };
        latest = request;
        request.answer = readPreview(payload, request);
        return request.answer;
    }

    async function readPreview(payload, request) {
        const edited = editedList();
        const newer = () => !state.disposed && latest && latest !== request ? latest.answer : false;
        state.previewPending = true;
        state.previewRetryAfter = null;
        state.previewFailure = null;
        const generation = ++state.previewGeneration;
        subagents.previewStarted();
        previewMoved();
        try {
            let response = await previewTransport(payload);
            if (state.disposed || generation !== state.previewGeneration) return newer();
            // A different compiled draft supplies proposals only. Ask once for the held draft, keeping the same
            // generation, and adopt the original proposals only together with a roster and limits for that draft.
            const held = heldPreview(payload, response);
            if (held) {
                const final = await previewTransport(held);
                if (state.disposed || generation !== state.previewGeneration) return newer();
                if (Object.entries(final.model_settings || {}).some(([key, value]) => key in held && held[key] !== value)) {
                    throw new Error(tx('Setup suggestions no longer match the models shown. Try again.'));
                }
                response = { ...final, model_settings: response.model_settings };
            }
            // A list edited while it was made anew is the owner's: that one is asked for.
            const remade = state.rebuild || recovered();
            if (remade && editedList() !== edited) {
                latest = null;  // undo may send the very same bytes for a different edit
                return refreshSubagentsPreview({ force: true });
            }
            Object.assign(state, { named: null, startRefused: false });
            const result = remade && edited ? subagents.applyOwnerPreview(response)
                : subagents.dirty ? { applied: true } : subagents.applyGeneratedPreview(response);
            if (!result.applied) {
                state.previewFailure = { detail: result.error || tx('Available subagents preview was not applied.') };
                return false;
            }
            if (!subagents.dirty) state.generated = response.source === 'onboarding_default';
            // With everything included again the list is the owner's own, and no later draft changes it.
            if (remade) Object.assign(state, { rebuild: false, ownList: edited && (state.skipPresets || state.leftOut.length)
                ? { before: payload.OUROBOROS_SUBAGENTS, shown: editedList(), changes: removedMarks(payload.OUROBOROS_SUBAGENTS, subagents.setting) } : null });
            state.previewAppliedSignature = request.signature;
            onSubagentsChange(subagents.setting);
            onSetupPreview(response);
            state.previewAppliedSignature = currentPreviewSignature();
            return true;
        } catch (error) {
            if (state.disposed) return false;
            const failure = { code: error?.body?.code || '', canSkip: Boolean(error?.body?.can_skip),
                detail: String(error?.body?.detail || error?.message || error), ...namedPrograms(error?.body) };
            // A refusal that settles after a model edit is dropped and the edited draft asked again, unless the engine did
            // not answer: that one stands for the edited draft too (engineUnanswered), and nothing is asked on its account.
            const standing = generation !== state.previewGeneration;
            if (standing && (state.previewRetryAfter !== generation || !engineUnanswered(failure.code))) return newer();
            if (standing) state.previewRetryAfter = null;
            state.previewFailure = failure;
            nameRefusal(failure);
            subagents.setPreviewFailure(failure.programs ? { message: programFailureWords(failure.programs, labelsOf) } : error);
            if (standing) previewMoved();
            return false;
        } finally {
            if (generation === state.previewGeneration) {
                state.previewPending = false;
                if (!state.disposed) previewMoved();
            } else if (!state.disposed && state.previewRetryAfter === generation) {
                state.previewRetryAfter = null;
                if (isVisible()) void refreshSubagentsPreview();
            }
        }
    }

    // An edited list can go straight to Start. Retire the outstanding read and any deferred retry,
    // keeping the shown list and its signature for a refused save or a Check status read.
    function retirePreview({ refresh = false } = {}) {
        // Never adopt roster/limits calculated from the old draft. An edit while a preview was in flight asks once more
        // when it settles, unless a newer preview, another kind of draft edit or an engine that did not answer stands.
        if (!refresh) state.previewRetryAfter = null;
        else if (state.previewPending) state.previewRetryAfter = state.previewGeneration;
        state.previewGeneration += 1;
        latest = null;
        state.previewPending = false;
    }

    function invalidateGeneratedPreview(options) {
        retirePreview(options);
        state.previewAppliedSignature = '';
        state.previewFailure = null;
        previewMoved();
    }

    function ensureLogin() {
        if (!login || login.disposed) login = createLogin();
        return login;
    }

    function paint() {
        if (state.disposed) return;
        const snapshot = store.snapshot;
        const known = accountsKnown();
        const unsupported = Boolean(store.accountsUnsupported);
        // The note above the rows names a gap once for the whole step: a recovery, and a failed read with its Try again.
        const unavailable = store.unavailableNote('accounts');
        const recovering = Boolean(unavailable?.recovering);
        const list = el('agents-family-list');
        if (list) {
            // The standing rows hold the owner's own account picks: read them BEFORE the list is replaced, so a later rebuild renders that same account (§7).
            list.querySelectorAll('[data-agent-account]').forEach((select) => {
                const row = select.closest?.('[data-agent-family]');
                if (row && select.value) state.accountChoice[row.getAttribute('data-agent-family')] = select.value;
            });
            // Rebuild ONLY on a real change: the store settles every few seconds, and replacing unchanged rows is churn.
            const html = familyListHtml(snapshot, {
                accountsKnown: known,
                accountsUnsupported: unsupported,
                catalogKnown: Boolean(store.catalogKnown),
                programLine: programs.line,
                programMissing: programs.missing,
                others: programs.others({ waitSaid: recovering }),
                chosen: state.accountChoice,
                modelFamilies: state.modelFamilies,
            });
            if (html !== state.listHtml) {
                state.listHtml = html;
                rebuildList(list, html);
            }
        }
        const noted = el('agents-status-row');
        if (noted) noted.hidden = !unavailable;
        const note = el('agents-status-note');
        if (note) {
            note.textContent = unavailable ? unavailable.text : '';
            if (unavailable) note.dataset.tone = unavailable.tone;
        }
        const retry = el('agents-retry');
        if (retry) retry.hidden = unsupported || !unavailable || unavailable.tone === 'muted';
        paintPrograms();
        login?.render();
    }

    // The rows of `programRowsHtml` on the step that is shown, and what the accounts card says of the same programs. A
    // refusal stays in words while it is asked about again, and words that did not change are not written over themselves.
    const painted = new WeakMap();
    function paintPrograms() {
        const failed = failedPrograms(), left = state.leftOut, without = state.skipPresets || left.length > 0, { byHand, busy, access } = setup();
        const { detail = '', canExclude = false, access: judged = null } = (failed.length && state.named) || {};
        // The server counts a key as the form spells it. With no other program included, one refused or gone carries nothing.
        const goesOn = canExclude && (judged === null || (judged && access)
            || state.subscriptions.some((harness) => !left.includes(harness) && !failed.some((row) => row.harness === harness)));
        const set = (id, said, facts = {}) => {
            const node = el(id);
            if (node && painted.get(node) !== said) { painted.set(node, said); node.textContent = said; }
            return node && Object.assign(node, facts);
        };
        const press = (id, said) => set(id, said, { hidden: !said, disabled: busy || state.previewPending });
        set('agents-outcome', agentsOutcomeText(state.connected, {
            accountsKnown: accountsKnown(), accountsUnsupported: Boolean(store.accountsUnsupported), recovering: Boolean(store.unavailableNote('accounts')?.recovering),
            catalogKnown: Boolean(store.catalogKnown), snapshot: store.snapshot, models: state.models,
            suggested: state.skipPresets || failed.length ? [] : state.subscriptions.filter((harness) => !left.includes(harness)),
        }));
        const focused = getDoc()?.activeElement;
        const refusal = set('onboarding-programs-note', failed.length ? programFailureWords(failed, labelsOf, { alone: !canExclude && byHand }) : '');
        set('onboarding-programs-raw', detail);
        const kept = set('onboarding-left-out-note', without ? leftOutWords(left, labelsOf, { skipPresets: state.skipPresets,
            ...(subagents.dirty && state.ownList?.changes) }) : '');
        const presses = [press('onboarding-programs-retry', failed.length ? 'Try again' : ''),
            press('onboarding-programs-skip', goesOn ? fmt('Continue without {names}', { names: labelsOf(failed.map((row) => row.harness)) }) : ''),
            press('onboarding-left-out-undo', state.skipPresets ? 'Use agent defaults' : without ? fmt('Include {names}', { names: labelsOf(left) }) : '')];
        for (const [id, shown] of [['onboarding-programs-row', failed.length > 0], ['onboarding-left-out-row', without]]) {
            Object.assign(el(id) || {}, { hidden: !shown });
        }
        // A focused press that is gone or waits hands the focus to the words that stand there now.
        if (focused && presses.includes(focused) && (focused.hidden || focused.disabled)) (failed.length ? refusal : kept)?.focus?.({ preventScroll: true });
    }

    /** Bring a row into view after a press elsewhere, its words first for a keyboard or a screen reader. */
    function reveal(id) {
        const note = el(id);
        note?.scrollIntoView?.({ block: 'nearest' });
        note?.focus?.({ preventScroll: true });
    }

    /** The presses of the rows a step just drew. */
    function bindPrograms() {
        el('onboarding-programs-retry')?.addEventListener('click', () => onRetry());
        el('onboarding-programs-skip')?.addEventListener('click', () => include({
            leftOut: [...new Set([...state.leftOut, ...failedPrograms().map((one) => one.harness)])] }));
        el('onboarding-left-out-undo')?.addEventListener('click', () => include(state.skipPresets ? { skipPresets: false } : { leftOut: [] }));
        paintPrograms();
    }

    // A rebuild keeps the focused control of the same family (docs/DESIGN.md principle 6).
    function rebuildList(list, html) {
        const active = getDoc()?.activeElement;
        const control = list.contains(active) && ['data-agent-connect', 'data-program-action', 'data-agent-account'].find((name) => active.hasAttribute(name));
        const home = control && active.closest('[data-program], [data-agent-family], [data-programs-unknown]');
        const where = home && ['program', 'agentFamily'].map((key) => home.dataset[key] && `[data-${key === 'program' ? 'program' : 'agent-family'}="${home.dataset[key]}"]`).find(Boolean);
        list.innerHTML = html;
        // Naming the account opens the row's own press, and the answer is remembered the moment it is given: a
        // rebuild that replaces the step's DOM cannot read the standing row, so the pick would fall back to
        // whatever an earlier paint saved; the new-account press is never the named pick's gate (§7).
        list.querySelectorAll('[data-agent-account]').forEach((select) => select.addEventListener('change', () => {
            const row = select.closest?.('[data-agent-family]');
            if (row) state.accountChoice[row.getAttribute('data-agent-family')] = select.value;
            const press = row?.querySelector('[data-agent-connect]');
            if (press && !press.hasAttribute('data-agent-new')) press.disabled = !select.value;
        }));
        list.querySelectorAll('[data-agent-connect]').forEach((button) => button.addEventListener('click', () => {
            if (state.disposed) return;
            // The competing-install fence is the card's own `signInWithheld` boundary above, so
            // every press of this row (Connect, Add another) meets it and none can bypass it.
            // An explicit account choice names the profile the press starts with; the remembered single
            // default (data-agent-profile) is the other path. No choice and no default ever starts an unnamed
            // login — the press waits; the separate new-account press is the one unnamed sign-in this row offers.
            const pick = button.closest?.('[data-agent-family]')?.querySelector('[data-agent-account]')?.value;
            if (pick === '' && !button.hasAttribute('data-agent-new')) return;
            ensureLogin().start(button.getAttribute('data-agent-connect'), pick || button.dataset?.agentProfile || '');
        }));
        programs.bind(list);
        if (home) list.querySelector(control === 'data-agent-account' && where
            ? `${where} [data-agent-account]` : `${where || '[data-programs-unknown]'} [${control}="${active.getAttribute(control)}"]`)?.focus({ preventScroll: true });
    }

    function adopt(view) {
        const read = view && view.reads && view.reads.accounts === 'ok';
        const next = read ? connectedHarnesses(store.snapshot) : [];
        if (read) state.subscriptions = presetHarnesses(store.snapshot, view.reads.catalog);
        const models = read ? connectedHarnesses(store.snapshot, { models: true }) : [];
        const changed = [next, models].join('|') !== [state.connected, state.models].join('|');
        const statusSignature = subagentPreviewStatusSignature(view, store.snapshot, state.subscriptions);
        const statusChanged = statusSignature !== state.previewStatusSignature;
        state.previewStatusSignature = statusSignature;
        Object.assign(state, { connected: next, models });
        programs.observe();
        paint();
        if (changed) onChange([...next], [...models]);
        onStatus({ catalogChanged: changed || statusChanged });
        if (changed || statusChanged) refreshSubagentsPreview({ force: statusChanged });
    }

    /** Mount into the step DOM the wizard just rendered. */
    function mount() {
        if (state.disposed) return;
        if (!state.unsubscribe) {
            state.unsubscribe = store.subscribe(adopt, { visible: isVisible });
            const pageHideTarget = getDoc()?.defaultView;
            if (pageHideTarget?.addEventListener) {
                // The wizard never unmounts itself, so this ONE listener is released on a real
                // unload as well as by dispose(). A bfcache hide (`persisted`) is NOT an unload:
                // the page can come back, and tearing down here would restore a wizard whose
                // Agents step no longer reads anything.
                state.pageHideTarget = pageHideTarget;
                state.pageHideBound = (event) => {
                    if (event?.persisted !== true) detach();
                };
                pageHideTarget.addEventListener('pagehide', state.pageHideBound);
            }
        }
        // A remount rebuilds the DOM the wizard just replaced.
        state.listHtml = null;
        el('agents-retry')?.addEventListener('click', async ({ currentTarget: press }) => {
            press.disabled = true;
            await store.refresh();
            press.disabled = false;
        });
        programs.observe({ remount: true });
        paint();
        subagents.mount();
        // The wizard's API keys are typed on the Accounts step, so the provider list is re-derived
        // on every entry into a step that shows these rows — never at construction, when no key exists yet.
        applySourceContext();
        refreshSubagentsPreview();
        store.refresh();
    }

    /** The roster editor offers the providers the current draft has keys for. */
    function applySourceContext() {
        subagents.setSourceContext({
            settings: previewPayload() || {},
            providerProfiles: setupContract.providerProfiles,
        });
    }

    /**
     * Ask the login controller for its exact custody result: cleanup and local departure are deliberately separate,
     * `retained` means another cancel is pointless, and `unknown` stays retryable within the wizard's bounded window.
     *
     * @returns {Promise<'released'|'retained'|'unknown'>}
     */
    async function dispose() {
        if (state.disposed) return 'unknown';
        // The controller remains the custody SSOT even after its own recovery-face Close:
        // repeated dispose returns its remembered honest detach status without another request.
        return login ? login.dispose() : 'released';
    }

    /** Resolve sign-in custody as far as the bounded completion window proves. */
    async function disposeForCompletion() {
        // A known retained job cannot be improved by repeating cancel; only an unknown transport
        // result remains retryable. Local detach still makes no claim the daemon released custody.
        let custody = await dispose();
        for (let attempt = 0; custody === 'unknown' && attempt < LOGIN_RELEASE_RETRIES; attempt += 1) {
            await new Promise((resolve) => setTimeout(resolve, LOGIN_RELEASE_RETRY_MS));
            custody = await dispose();
        }
        if (custody === 'retained') {
            console.warn('onboarding: the agent engine could not confirm that the sign-in process stopped.');
        } else if (custody === 'unknown') {
            console.warn('onboarding: sign-in cleanup remained unknown after '
                + `${LOGIN_RELEASE_RETRIES + 1} attempts; a sign-in process may still be running.`);
        }
        detach();
        return custody;
    }

    /** Leave locally without claiming the daemon released process custody. */
    function detach() {
        if (state.disposed) return;
        state.disposed = true;
        login?.detach();
        subagents.destroy();
        programs.dispose();
        if (state.unsubscribe) state.unsubscribe();
        state.unsubscribe = null;
        if (state.pageHideBound && state.pageHideTarget?.removeEventListener) {
            state.pageHideTarget.removeEventListener('pagehide', state.pageHideBound);
        }
        state.pageHideBound = null;
        state.pageHideTarget = null;
        state.listHtml = null;
        login = null;
    }

    return {
        mount,
        paint,
        dispose,
        disposeForCompletion,
        detach,
        get connected() { return [...state.connected]; },
        // The payload the family names are spoken from. The wizard's review step renders the SAME
        // families one screen later, and without this it fell back to the bootstrap product names —
        // so an engine rename showed up here and silently un-renamed itself in the summary.
        get snapshot() { return store?.snapshot || null; },
        get catalogKnown() { return Boolean(store?.catalogKnown); },
        get accountsKnown() { return accountsKnown(); },
        get recovering() { return Boolean(store.unavailableNote('accounts')?.recovering); },
        get reads() { return store.reads; },
        refreshStatus() { return store.refresh(); },
        adoptCatalog: subagents.adoptCatalog, refreshCatalogs: subagents.refreshCatalogs,
        // The declared sources also name which families serve model roles, for their rows.
        adoptSources(data) {
            state.modelFamilies = (data?.sourceDescriptors || data?.model_sources || []).map((source) => source.credentialHarness);
            subagents.adoptSources(data);
            paint();
        },
        resetCatalogs() { subagents.resetCatalogs(); },
        get availableSubagents() { return subagents.setting; },
        get subagentsLoaded() { return subagents.loaded && !state.rebuild; },  // an old list is no count for a new choice
        get seats() { return subagents.seats; },  // each reviewer's seat, from the editor's rows and its one preview
        get assignmentGuard() { return assignmentGuard(); },  // Start sends it beside the draft
        reloadSavedAgents() { state.ownList = null; subagents.discardDraft(); return refreshSubagentsPreview({ force: true }); },
        get allowEmptyReviewPool() { return subagents.allowEmptyReviewPool; },
        setProcessingPreference(value) { subagents.setProcessingPreference(value); },
        /** Re-derive the provider list after the owner edits Accounts. */
        setSourceContext(context) {
            if (context) subagents.setSourceContext(context);
            else applySourceContext();
        },
        /** Start names an untouched list of agent defaults with subscription agents: the server checks those once more. */
        get generatedRoster() {
            return state.generated && !editedList() && subagents.setting.items.some((row) => row.route.kind === ROUTE_KIND_AGENT_SESSION)
                ? { generatedSubagents: true } : {};
        },
        get generatedPreviewReady() {
            if (subagents.dirty && !recovered()) return !state.rebuild;
            try {
                return subagents.loaded && !state.previewPending && !state.previewFailure
                    && state.previewAppliedSignature === currentPreviewSignature();
            } catch (error) {
                return false;
            }
        },
        get previewPending() { return state.previewPending; },
        get previewError() { return state.previewFailure?.detail || ''; },
        // For a line beside the buttons: the server's words as they came, or where the programs it names stand.
        get previewSaid() { return failedPrograms().length ? CHOOSE_ABOVE : this.previewError && { raw: this.previewError }; },
        get previewFailure() { return state.previewFailure; },
        get failedPrograms() { return failedPrograms(); },  // the rows name them, with the ways on
        get startRefused() { return state.startRefused; },
        retirePreview,
        /** Start's own refusal of the agent defaults stands in the rows until a preview answers. A later Start that
         *  saved, or may have, retires every earlier refusal: its ways on were about a list nobody had saved. */
        noteStartRefusal(failure) {
            retirePreview();  // Check status can also settle a save after a new read began.
            state.startRefused = failure?.saved === false && Boolean(failure.canSkip);
            if (state.startRefused) nameRefusal(failure);
            else if (failure?.saved || failure?.saved === null) Object.assign(state, { named: null, previewFailure: null });
            paintPrograms();
            return state.startRefused && failedPrograms().length > 0;  // the rows name what to choose about
        },
        bindPrograms, paintPrograms,  // again when what `setup` answers moved
        /** A finished access edit: what a refusal offers is asked for anew when setup gained or lost an access of its own,
         *  and not of a form that Accounts itself still holds. */
        accessMoved() {
            const { byHand, access } = setup();
            if (byHand && failedPrograms().length && Boolean(state.named.access) !== Boolean(access)) void refreshSubagentsPreview({ force: true });
        },
        revealRefusal() { if (failedPrograms().length) reveal('onboarding-programs-note'); },
        validateSubagents() { return subagents.validate(); },
        // Finish is the wizard's commit: the roster then shows its own errors
        // beside the rows they name when the owner steps back here.
        noteSaveAttempt() { subagents.noteSaveAttempt(); },
        refreshSubagentsPreview,
        invalidateGeneratedPreview,
        async setSkipPresets(value) {
            if (Boolean(value) !== state.skipPresets) {
                const ready = await include({ skipPresets: Boolean(value) });
                if (ready && value) reveal('onboarding-left-out-note');  // pressed in the footer, said above
                return ready;
            }
            return true;
        },
        declaration,
    };
}
