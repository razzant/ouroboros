// Shared onboarding account connection and install-preview controller.
// Login and account truth remain in the same controller/store as Settings;
// draft compilation is read-only and completion is one atomic transaction.

import { apiClient } from './api_client.js';
import { ACCOUNTS_UNSUPPORTED_STATUS, claudexorStatus, accountRows, familyLabel, nextUpAccount } from './claudexor_status_store.js';
import { LOGIN_CARD_FULL, createLoginCardController, loginCardHtml } from './harness_login_cards.js';
import { jobStateSummary } from './harness_login_facts.js';
import { waitHtml } from './harness_login_steps.js';
import { BOOTSTRAP_HARNESSES, familyStatus } from './harness_accounts.js';
import { saidMetaParts } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import { bindFamilyPrograms } from './model_program.js';
import { controlIcon } from './page_icons.js';
import { createAvailableSubagentsEditor } from './subagents_settings.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { MODEL_PROCESSING_PREFERENCES_KEY, kindServesModels } from './route_editor_primitives.js';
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

// A preview the engine did not answer (the store's own word) judged no model draft:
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

/**
 * The declaration the preview and Start both send (`declaration` below, their one maker).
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

// Why a signed-in program gives no helper (`OnboardingProgramFailure`), as its row says it; Review has the sentences.
const PROGRAM_TROUBLE = { empty: 'No models listed', unreadable: 'Models not read', incompatible: 'No model that fits' };

/** The programs a typed refusal names (`OnboardingPresetFailureResponse`), in the order their causes are said, and
 *  whether the others make a set without them. A refusal about the engine or its accounts names none. */
const namedPrograms = (body) => (Array.isArray(body?.programs) && body.programs.length && body.programs.every(
    (row) => typeof row?.harness === 'string' && Object.hasOwn(PROGRAM_TROUBLE, row.reason))
    ? { programs: Object.keys(PROGRAM_TROUBLE).flatMap((reason) => body.programs.filter((row) => row.reason === reason)), canExclude: body.can_exclude === true } : {});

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

/** What stands at the end of a row that is ready: the tick and its word. */
export const readyHtml = (words) => `<span class="signin-ready"><i>${controlIcon('check', 13)}</i><span>${words}</span></span>`;

/**
 * How a press signs a family in, from the roster as it was last read: `profile` names the one saved account a single press
 * may use, `choices` the accounts the person has to pick between (`picked`: the pick that stands), `newAccount` that none of
 * them can be used, so the press starts a new one; `installs`: it installs the missing program first; `withheld`: no press.
 *
 * The one press may carry a named profile only from a CURRENT roster read, and only for a single account the owner has not
 * switched off and Google does not refuse where it runs (#793): a remembered row is no one's choice, and a disabled account
 * is never silently signed back in (docs/DESIGN.md §7). The shortcut is natural only on a fresh row: a pick this roster no
 * longer offers must not turn the sole survivor into the press's silent profile. The press is withheld for an absent program
 * the engine cannot install, and while it is missing beside saved accounts with no single usable one: a Connect there would
 * start an unnamed second account.
 */
export function familyPress(snapshot, harness, { accountsKnown = true, missing = null, remembered = '', connected = false } = {}) {
    const own = accountRows(snapshot).filter((row) => row.harness === harness);
    const sole = own.length === 1 ? String(own[0].profile_id || '') : '';
    const profile = accountsKnown && own.length === 1 && own[0].enabled !== false && !own[0].location_refusal
        && (!remembered || remembered === sole) ? sole : '';
    const installs = Boolean(missing) && !connected && accountsKnown && own.length <= 1 && (own.length === 0 || Boolean(profile));
    // Every saved account is named, the switched-off and refused ones among them as disabled options.
    const choices = accountsKnown && !connected && !profile && own.length && !missing
        ? own.map((candidate) => ({ id: String(candidate.profile_id || ''), away: Boolean(candidate.location_refusal),
            disabled: candidate.enabled === false || Boolean(candidate.location_refusal) })).filter((choice) => choice.id) : null;
    return { own, profile, installs, choices,
        picked: choices?.some((choice) => choice.id === remembered && !choice.disabled) ? remembered : '',
        newAccount: Boolean(choices) && !choices.some((choice) => !choice.disabled),
        withheld: Boolean(missing) && (!missing.installable || (!connected && !installs && own.length > 0)) };
}

const accountWords = (choice) => (choice.away ? fmt('{account} · unavailable in this location', { account: choice.id }) : choice.id);

/** One helper: its name in words, what it does and what is wrong, and at the end its state or its one press. */
function familyRowHtml({ harness, label, status, connected, press, waits = '', busy = false, unsupported = false, program = '', here = true, trouble = '' }) {
    const { choices, picked, newAccount, installs, profile, own } = press;
    const action = newAccount ? 'Add another' : installs ? 'Install & connect' : 'Connect';
    const work = REVIEW_CAPABLE_AGENT_HARNESSES.has(harness) ? 'Does tasks and checks the work' : 'Does tasks';
    // The row says a state only where there is something to know: an account that needs attention, a program not here yet.
    const fact = !connected && installs ? (here ? 'Not on this computer yet' : 'Not on this server yet')
        : unsupported || (own.length && (!connected || status.tone !== 'ok')) ? status.text : '';
    const accounts = choices?.length ? `<select class="ui-control agent-account-choice" data-agent-account aria-label="Account">`
        + `${picked ? '' : '<option value="" disabled selected>Account…</option>'}`
        + `${choices.map((choice) => `<option value="${escapeHtml(choice.id)}"${choice.disabled ? ' disabled' : ''}${choice.id === picked ? ' selected' : ''}${choice.away ? '' : ' data-i18n-authored'}>${escapeHtml(accountWords(choice))}</option>`).join('')}</select>` : '';
    const end = waits ? `<button type="button" class="btn btn-ghost" data-agent-cancel${busy ? ' disabled' : ''}>Cancel</button>`
        : connected ? (trouble ? `<span class="signin-ready" data-tone="muted">${trouble}</span>` : readyHtml('Signed in'))
            : !unsupported && !press.withheld ? `${accounts}<button type="button" class="btn btn-default"${accounts && !picked && !newAccount ? ' disabled' : ''} data-agent-connect="${escapeHtml(harness)}"${newAccount ? ' data-agent-new' : ''}${profile ? ` data-agent-profile="${escapeHtml(profile)}"` : ''}>${escapeHtml(action)}</button>` : '';
    return `<div class="sheet-row agent-family-row" data-agent-family="${escapeHtml(harness)}"${accounts ? ' data-choice' : ''}>
        <span class="signin-words"><b class="agent-family-name" data-i18n-skip>${escapeHtml(label)}</b>
        ${waits ? waitHtml(waits) : `<small class="agent-family-status" data-tone="${escapeHtml(fact ? status.tone : 'muted')}" data-i18n-fmt>${escapeHtml(saidMetaParts([work, fact]))}</small>`}${program}</span>${end}</div>`;
}

/** The helpers' rows. `omit`: the family that thinks, which stands above them; `nameOf(harness, label)`: its name in setup;
 *  `waiting`: the sign-in under way, `{ harness, words, busy }`; `here`: the page and the host are one computer;
 *  `trouble(harness)`: why a signed-in one is no helper now, in place of the tick. */
export function familyListHtml(snapshot, {
    accountsKnown = true,
    accountsUnsupported = false,
    catalogKnown = false,
    programLine = () => '',
    programMissing = () => null,
    others = '',  // the engine's other programs it lacks, each installed by its own press (model_program.js `others`)
    chosen = {},  // the account each family's row is standing on (§7), so a rebuild re-renders the same pick
    omit = '', nameOf = (_harness, label) => label, waiting = null, here = true, trouble = () => '',
} = {}) {
    const signedIn = new Set(accountsKnown ? connectedHarnesses(snapshot) : []);
    return AGENT_FAMILIES.filter(({ harness }) => harness !== omit).map(({ harness }) => {
        const missing = programMissing(harness), connected = signedIn.has(harness);
        const press = familyPress(snapshot, harness, { accountsKnown, missing, connected, remembered: String(chosen?.[harness] || '') });
        return familyRowHtml({ harness, connected, press, here, trouble: trouble(harness), unsupported: accountsUnsupported,
            label: nameOf(harness, familyLabel(harness, snapshot, { catalogKnown })),
            status: familyStatusText(snapshot, harness, { accountsKnown, accountsUnsupported }),
            waits: waiting?.harness === harness ? waiting.words : '', busy: Boolean(waiting?.busy),
            program: programLine(harness, { install: Boolean(missing) && !press.installs }) });
    }).join('') + others;
}

// ---------------------------------------------------------------------------
// The controller.
// ---------------------------------------------------------------------------

/** Nothing left out: where every new way to think begins. */
export const WITH_HELPERS = Object.freeze({ skip: false, leftOut: Object.freeze([]) });

/**
 * @param {object} options
 * @param {Function} [options.doc]        `document`, or a getter for it
 * @param {object}   [options.store]      the shared Claudexor status store
 * @param {Function} [options.fetchImpl]  transport for the login card
 * @param {Function} [options.isVisible]  is the Agents step on screen right now
 * @param {Function} [options.held]  is a save of this draft under way
 * @param {Function} [options.onChange]   called with the connected harness list and, of it, the families a model can use
 * @param {Function} [options.previewPayload] current open provider/local draft
 * @param {Function} [options.previewTransport] injectable preview request
 * @param {Function} [options.heldPreview] (request, answer) → the request to ask instead for roster and limits, or null
 * @param {Function} [options.loginView]  (active, facts) → the sign-in as this host draws it, '' for the ordinary card
 * @param {Function} [options.onLogin]    called when the sign-in took another state, or its card is gone
 * @param {Function} [options.nameOf]     (harness, the engine's name) → the family's name on this page
 * @param {object}   [options.setupContract] provider names and native session account scope
 * @returns {object} controller
 */
export function createAgentsStep({
    doc = () => (typeof document === 'undefined' ? null : document),
    store = claudexorStatus,
    fetchImpl = null,
    isVisible = () => true,
    held = () => false,
    onChange = () => {},
    previewPayload = () => ({}),
    previewTransport = (payload) => apiClient.previewOnboardingSubagents(payload),
    heldPreview = () => null,
    setupContract = {},
    onSetupPreview = () => {},
    onPreviewStatus = () => {},
    onStatus = () => {},
    maintenanceApi = apiClient,
    loginView = () => '', onLogin = () => {}, nameOf = (_harness, label) => label, here = () => true, omit = () => '',
    loginWords = () => '',
} = {}) {
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    const state = {
        connected: [],
        subscriptions: [],  // of them, those that can give a helper; an unanswered poll does not cancel an earlier request to check
        models: [],
        without: WITH_HELPERS,  // the programs setup goes on without, `leftOut`; `skip`: the host is told all of them. Nobody else holds it
        refused: null,  // the last refusal about helpers, of the preview or of Start, until a preview answers otherwise
        disposed: false,
        unsubscribe: null,
        pageHideBound: null,
        pageHideTarget: null,
        listHtml: null,
        accountChoice: {},
        previewAppliedSignature: '',
        previewPending: false,
        previewFailure: null,
        previewStatusSignature: '',
        loginSaid: '',
        leaving: null,  // the sign-in that was given up: it ends once its start has answered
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
            cardHtml: drawLogin,
            ...programs.loginHooks(),
            // The rows' own decision (§7), honoured inside the card too — an open name face's submit included.
            signInWithheld: (harness) => {
                const missing = programs.missing(harness);
                const family = named(harness);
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
            onSettled: () => { void programs.read(); paint(); noticeLogin(); },
        });
    }

    const named = (harness) => nameOf(harness, familyLabel(harness, store.snapshot || {}, { catalogKnown: Boolean(store.catalogKnown) }));

    // The host's own drawing, else the ordinary card with the family named in this page's words and without a mark.
    function drawLogin(active, now, facts) {
        noticeLogin();
        const shown = { ...active, familyLabel: named(active.harness) };
        return loginView(shown, { ...facts, now, name: shown.familyLabel })
            || loginCardHtml(shown, now, { ...facts, heading: (_harness, { label, profile }) => escapeHtml(profile ? `${label} (${profile})` : label) });
    }

    // The card repaints by itself on every poll; the rows and the page hear only of another state. After the paint under way.
    function noticeLogin() {
        void Promise.resolve().then(() => {
            if (state.disposed) return;
            const active = login?.active, job = jobStateSummary(active?.envelope);
            const said = active ? JSON.stringify([active.harness, active.jobId, job.state, job.phase, active.verdict?.kind, active.error, active.opened,
                active.confirming, active.preparingRuntime, active.closing, active.switching, Boolean(active.needsProfile), loginWords(active, named(active.harness), store.snapshot)]) : '';
            if (said === state.loginSaid) return;
            state.loginSaid = said;
            paint();
            onLogin();
            // Pressed from its row, it may open below what is seen: each new state is brought into view once.
            const host = el('agents-login-host');
            if (active && el('agents-family-list')?.contains?.(host)) host.firstElementChild?.scrollIntoView?.({ block: 'nearest' });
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
        baseline: 'generated', nativeSessionAccountScope: setupContract.nativeSessionAccountScope,
    });

    // A list Start sends goes with the read of the saved agents it descends from: the server refuses once those moved.
    const assignmentGuard = () => (subagents.assignmentsRead ? { assignments_if_unchanged: subagents.assignmentsRead } : {});

    const declaration = () => subscriptionDeclaration({ connected: state.subscriptions, skipPresets: state.without.skip, leftOut: state.without.skip ? [] : state.without.leftOut });
    const failedPrograms = () => (state.without.skip ? [] : (state.refused?.programs || []).filter((row) => !state.without.leftOut.includes(row.harness)));
    /** Whether `harness`, signed in, gives a helper as far as is known: it is not left out, and no refusal names it. */
    const helps = (harness) => !state.without.skip && !state.without.leftOut.includes(harness) && !failedPrograms().some((row) => row.harness === harness);

    /** What going on without the refused programs is, `{ names, change }`; null where the host offers none. By name while
     *  another program still gives a helper, else all that are signed in; Main's own plan is one of them only if it is
     *  refused itself or is alone. */
    function wayOn(programs) {
        const { canExclude, canSkip } = state.refused, named = programs.map((row) => row.harness);
        if (named.length && canExclude && state.subscriptions.some(helps)) return { names: named, change: { leftOut: [...state.without.leftOut, ...named] } };
        const rest = state.subscriptions.filter((harness) => !named.includes(harness)), others = rest.filter((harness) => harness !== omit());
        const names = [...named, ...(named.length || others.length ? others : rest)];
        return canSkip && names.length ? { names, change: { skip: true, leftOut: names } } : null;
    }

    /** The one change of what setup goes on without, `{ skip, leftOut }`: the list is asked for anew at once, nothing is saved. */
    function setWithout(change = {}) {
        state.without = { ...state.without, ...change };
        paint();
        return refreshSubagentsPreview({ force: true });
    }

    // The list itself is never sent here: setup has no editor of it, so the server makes it anew for every draft.
    const previewRequest = () => ({ ...(previewPayload() || {}), ...declaration() });

    function currentPreviewSignature() {
        return JSON.stringify(previewRequest());
    }

    const refuse = (failure) => { state.refused = failure.programs || failure.canSkip ? failure : null; };
    let latest = null;  // the newest read, `{ signature, status, answer }`; null once the draft moved from under it
    /** Ask for this draft's list. A press for the draft that is being read joins that read, unless the accounts moved since. */
    function refreshSubagentsPreview({ force = false } = {}) {
        if (state.disposed) return Promise.resolve(false);
        const payload = previewRequest(), signature = JSON.stringify(payload), status = state.previewStatusSignature;
        if (state.previewPending && latest.signature === signature && latest.status === status) return latest.answer;
        if (!force && signature === state.previewAppliedSignature && subagents.loaded) return Promise.resolve(true);
        const request = latest = { signature, status };
        return request.answer = readPreview(payload, request);
    }

    async function readPreview(payload, request) {
        const stale = () => state.disposed || latest !== request;
        const newer = () => (!state.disposed && latest ? latest.answer : false);  // whoever waited hears of the newer draft
        Object.assign(state, { previewPending: true, previewFailure: null });
        subagents.previewStarted();
        onPreviewStatus();
        try {
            let response = await previewTransport(payload);
            if (stale()) return newer();
            // A different compiled draft supplies proposals only. Ask once for the held draft within the same read,
            // and adopt the original proposals only together with a roster and limits for that draft.
            const held = heldPreview(payload, response);
            if (held) {
                const final = await previewTransport(held);
                if (stale()) return newer();
                if (Object.entries(final.model_settings || {}).some(([key, value]) => key in held && held[key] !== value)) {
                    throw new Error(tx('Setup suggestions no longer match the models shown. Try again.'));
                }
                response = { ...final, model_settings: response.model_settings };
            }
            state.refused = null;
            const result = subagents.applyGeneratedPreview(response);
            if (!result.applied) {
                state.previewFailure = { detail: result.error || tx('Available subagents preview was not applied.') };
                return false;
            }
            onSetupPreview(response);
            state.previewAppliedSignature = currentPreviewSignature();
            return true;
        } catch (error) {
            if (stale()) return newer();  // it refused a draft that is not this one any more
            const failure = { code: error?.body?.code || '', canSkip: Boolean(error?.body?.can_skip),
                detail: String(error?.body?.detail || error?.message || error), ...namedPrograms(error?.body) };
            state.previewFailure = failure;
            refuse(failure);
            subagents.setPreviewFailure(error);
            return false;
        } finally {
            if (latest === request) {
                state.previewPending = false;
                paint();
                if (!state.disposed) onPreviewStatus();
            }
        }
    }

    // Never adopt roster/limits calculated from the old draft; the next way forward asks for this one. An edit that left
    // the draft as it was asked for, or as its answer completed it, retires nothing.
    function invalidateGeneratedPreview() {
        if ([latest?.signature, state.previewAppliedSignature].includes(currentPreviewSignature())) return;
        latest = null;
        state.previewAppliedSignature = '';
        state.previewPending = false;
        state.previewFailure = null;
        onPreviewStatus();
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
                omit: omit(), nameOf, here: here(), waiting: waitingRow(),
                trouble: (harness) => (state.without.leftOut.includes(harness) ? 'Left out'
                    : PROGRAM_TROUBLE[failedPrograms().find((row) => row.harness === harness)?.reason] || ''),
            });
            if (html !== state.listHtml) {
                state.listHtml = html;
                rebuildList(list, html);
            }
        }
        // Before anybody has pressed anything a list that was not asked for yet is nothing to report.
        const noted = el('agents-status-row');
        const tell = unavailable && (recovering || unavailable.tone !== 'muted') ? unavailable : null;
        if (noted) noted.hidden = !tell;
        const note = el('agents-status-note');
        if (note) {
            note.textContent = tell ? tell.text : '';
            if (tell) note.dataset.tone = tell.tone;
        }
        const retry = el('agents-retry');
        if (retry) retry.hidden = unsupported || !tell || tell.tone === 'muted';
        placeLogin();
        login?.render();
    }

    // The row of a helper whose sign-in is under way says what it waits for and offers Cancel; what the person has to do
    // stands right under it. A failure or a name to give is the card's own to say, and the row keeps its press.
    function waitingRow() {
        const active = login?.active;
        if (!active || active.error || active.needsProfile || active.observed || (active.verdict && active.verdict.kind !== 'success')) return null;
        const ending = active.closing || active === state.leaving;
        return { harness: active.harness, words: ending ? fmt('Ending the sign-in') : loginWords(active, named(active.harness), store.snapshot), busy: ending };
    }
    function giveUp() {
        const active = login?.active;
        if (!active) return Promise.resolve('released');
        state.leaving = active;
        paint();
        return login.close(active);
    }
    function placeLogin() {
        const list = el('agents-family-list'), host = el('agents-login-host');
        const row = list && login?.active && list.querySelector(`[data-agent-family="${login.active.harness}"]`);
        if (row && host && row.nextElementSibling !== host) row.after?.(host);
    }

    // A rebuild keeps the focused control of the same family (docs/DESIGN.md principle 6), and the sign-in under a row
    // steps aside while the rows are replaced: a code being typed there stays.
    function rebuildList(list, html) {
        const active = getDoc()?.activeElement;
        const host = el('agents-login-host'), within = Boolean(host && list.contains(host)), typing = within && host.contains(active);
        if (within) list.after(host);
        const control = list.contains(active) && ['data-agent-connect', 'data-agent-cancel', 'data-program-action', 'data-agent-account'].find((name) => active.hasAttribute(name));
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
        list.querySelectorAll('[data-agent-cancel]').forEach((button) => button.addEventListener('click', () => { void giveUp(); }));
        programs.bind(list);
        placeLogin();
        if (typing) active.focus?.({ preventScroll: true });
        if (home && !typing) list.querySelector(control === 'data-agent-account' && where
            ? `${where} [data-agent-account]` : `${where || '[data-programs-unknown]'} [${control}="${active.getAttribute(control)}"]`)?.focus({ preventScroll: true });
    }

    // While a save is out the draft it sent stands: what is read meanwhile is taken in once that save was refused.
    let missed = null;
    function adopt(view) {
        missed = null;
        if (held()) { missed = view; return; }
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
        refreshSubagentsPreview();
        store.refresh();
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
        // A start the host has not answered (its engine is still being installed) names no sign-in to stop yet. Setup, which
        // is saved, does not wait for that; the cancel still goes out if the answer finds this page.
        const unanswered = Boolean(login?.active?.preparingRuntime);
        // A known retained job cannot be improved by repeating cancel; only an unknown transport
        // result remains retryable. Local detach still makes no claim the daemon released custody.
        const ending = dispose();
        if (unanswered) return 'unknown';
        let custody = await ending;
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
        // What the family names are spoken from: Review names the same families one screen later.
        get snapshot() { return store?.snapshot || null; },
        get catalogKnown() { return Boolean(store?.catalogKnown); },
        get accountsKnown() { return accountsKnown(); },
        get login() { return login?.active || null; },
        /** How a press on one of the page's own buttons signs `harness` in (`familyPress`). */
        pressOf: (harness) => familyPress(store.snapshot, harness, { accountsKnown: accountsKnown(), missing: programs.missing(harness) }),
        /** Sign `harness` in: `profile` a saved account, '' a new one. */
        signIn(harness, profile = '') { if (!state.disposed) return ensureLogin().start(harness, profile); return undefined; },
        /** Give the running sign-in up: 'released' once it is proved stopped (the controller's own word). */
        leaveLogin: giveUp,
        repaintLogin: () => login?.render(),
        get reads() { return store.reads; },
        refreshStatus() { return store.refresh(); },
        get availableSubagents() { return subagents.setting; },
        get assignmentGuard() { return assignmentGuard(); },  // Start sends it beside the draft
        get without() { return state.without; },
        setWithout, declaration,
        helps,
        /** The refusal about helpers that stands, `{ code, detail, programs, way }`: the programs it names that are not left
         *  out yet, none where it names nobody, and the way on (`wayOn`). Null for none, or for one with neither. */
        get refusal() {
            const { refused, without } = state, programs = failedPrograms();
            const way = refused && !without.skip && (programs.length || !refused.programs) ? wayOn(programs) : null;
            return programs.length || way ? { code: refused.code, detail: refused.detail, programs, way } : null;
        },
        /** Start's refusal stands as that of a preview does; what was read under the save is taken in now. */
        refusedAtStart(failure) {
            if (missed) adopt(missed);
            if (failure?.programs || failure?.canSkip) refuse(failure);
            paint();
        },
        /** The accounts were asked for and have not answered, or not yet. A stopped engine was asked nothing. */
        get unchecked() {
            const note = store.unavailableNote('accounts');
            return store.reads.accounts === 'unread' || Boolean(note && (note.recovering || note.tone !== 'muted'));
        },
        get generatedPreviewReady() {
            try {
                return subagents.loaded && !state.previewPending && !state.previewFailure
                    && state.previewAppliedSignature === currentPreviewSignature();
            } catch (error) {
                return false;
            }
        },
        get previewPending() { return state.previewPending; },
        get previewError() { return state.previewFailure?.detail || ''; },
        get previewSaid() { return this.previewError && { raw: this.previewError }; },  // for a line that shows it as it came
        get previewFailure() { return state.previewFailure; },
        refreshSubagentsPreview,
        invalidateGeneratedPreview,
    };
}
