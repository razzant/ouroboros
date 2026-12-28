// The one agents catalog; a switched-on row marked Reviewer is in the review pool. A card is a head and a form: setup draws both
// for every row and saves them with its Finish; Settings draws the heads as a list and one form on an agent's page,
// where every change is one write of the roster (settings_controls.js writeEntry).

import { apiClient, apiFetch } from './api_client.js';
import {
    FILTERS, createReviewersChoice, createRosterPresses, namedSentence, patchAgentsList, projectAgentsList, renderAgentsListHtml,
    renderListAboveHtml, renderListBelowHtml, renderListFactsHtml, rosterId, rosterResult, storedRoster, toggleHtml,
} from './agents_list_view.js';
import {
    FACET_ACCOUNTS, FACET_CATALOG, FACET_QUOTA, READ_OK, accountRows,
    bindStatusSurface, boundedStatusRefresh, claudexorStatus,
} from './claudexor_status_store.js';
import { markRecheckRow, recheckFromSettings } from './consciousness_api.js';
import { harnessIdentityMarkup, identityPartsHtml } from './harness_presentation.js';
import {
    EFFORT_CHOICES, ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL,
    compoundSessionEffortConflict, isModelContextSelector, modelContextSelectorError, modelFamilySelectorError, apiConnections, configuredApiProviders, changeRouteChoice, routeModelFields,
    routeModelInputHtml, routeCatalogPick, routeTargetFromModel, routeSupportsAccount,
    encodeRouteChoice, indexProfilesByHarness, mintStableId, profileOptionsFor,
    routeChoiceGroups, selectHtml, serializeRouteSpec, sessionModelOptions, subagentHandle, updateRouteControlOptions,
    PROCESSING_CHOICES, processingDetailsHtml, processingIntentLabel, accountScopedModelCatalog,
    splitSessionTarget, tierPriced, withoutPrice, ENGINE_AWAITED } from './route_editor_primitives.js';
import { catalogPrograms } from './model_program.js';
import { modelChooserHtml, bindModelChoosers } from './model_chooser.js';
import { createAgentModelCatalog, legacySessionAnswered } from './agent_model_catalog.js';
import {
    bindReasoningFacets, contextDraftError, contextFieldHtml, editContextModel, effortFieldHtml, modelPicked, shownModel as shownSessionModel, syncReasoningFacets,
} from './agent_reasoning_facets.js';
import { modelCatalog, watchModelCatalog } from './model_catalog_store.js';
import { mergeModelCatalog, catalogReadNote, mergeHarnessModelCatalog, sourcesReadProblem, watchAccountModelCatalog } from './settings_catalog.js';
import { bindSourcePickers } from './source_picker.js';
import {
    harnessMap, lastReviewRunText, modelTariffText, reviewCostText, reviewMoneyLine, reviewTwinAllowed, rowIdentity, rowMeta, rowStatus, rowStatusReason, rowTaskRun,
    sessionRouteVerdict, reviewPoolRows, reviewPoolCopies, reviewCopiesText,
} from './subagent_status_primitives.js';
import { bindRecheckMarks, recheckMarkHtml, syncRecheckState } from './safety_recheck.js';
import { CODECS, CONFIRMS, bindSettingRows, landed, paintWithRow, settingsReadMessage, settingsRow, settingsSnapshot, writeEntry } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { agentShowsEngine, awayAccountHtml, awayEngine, awayModels, bindComputerField, comparisonRow, computerFieldHtml, draftedComputerSettings, fieldComputers, keepLegacyEngine, legacyPins, patchModelNote, readFieldEngines, sameAgentEngineAs as sameEngineAs, saveAgentSettings, startSeat, withoutLegacyPin } from './agent_computer_field.js';
import { AGENT_COMPUTERS_KEY, NEW_SESSIONS_KEY } from './computers.js';
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { rowById, rowsOf } from './settings_rows.js';
import { revealNewRow } from './ui_helpers.js';
import { createHint } from './ui_hint.js';
import { setResult, setRowMeta } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { currentLanguage, dictionaryRevision, fmt, tx } from './i18n.js';

export const MAX_AVAILABLE_SUBAGENTS = 50;  // = ouroboros/configured_subagents.py MAX_CONFIGURED_SUBAGENTS
const KEY = 'OUROBOROS_SUBAGENTS';
export const SUBAGENT_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
export const ALLOW_EMPTY_REVIEW_POOL = 'allow_empty_review_pool';
const ASK_PURPOSE = 'When should Ouroboros choose this subagent?';  // setup asks it under the field, Settings inside it
const MINTED_FROM = { review_lane: 'From a former review lane', factory_default: 'Factory reviewer' };

const SETTING_KEYS = new Set(['enabled', 'items']);
const ROW_KEYS = new Set([
    'subagent_id', 'name', 'recommended_use', 'route', 'effort', 'processing_preference', 'access', 'enabled',
    'review_eligible', 'delivery', 'minted_from', 'rechecks_flags',
]);
const ROUTE_KEYS = new Set(['kind', 'target_id', 'credential_profile_id', 'engine', 'workspace']);  // the last two: agent_computer_field.js

function ownUnknownKeys(value, allowed) {
    return Object.keys(value || {}).filter((key) => !allowed.has(key));
}

function canonicalRow(row) {
    const route = serializeRouteSpec(row?.route || {}, { apiKind: ROUTE_KIND_API_MODEL, credentialField: 'credential_profile_id' });
    route.target_id = String(route.target_id || '').trim();
    if (route.credential_profile_id !== undefined) {
        route.credential_profile_id = String(route.credential_profile_id || '').trim();
        if (!route.credential_profile_id) delete route.credential_profile_id;
    }
    // `name` is retired (owner decision 1=A): a legacy value parses and is
    // DROPPED — a row is named by its route-derived handle, subagent_id is a
    // hidden stored join key, and recommended_use is the one semantic field.
    // `enabled` and the review fields are written only when they differ from
    // the default: an untouched roster keeps its exact canonical bytes and
    // fingerprint.
    const marked = row?.review_eligible === true;
    return {
        subagent_id: String(row?.subagent_id || '').trim(),
        recommended_use: String(row?.recommended_use || ''),
        route,
        ...(row?.effort ? { effort: String(row.effort).trim().toLowerCase() } : {}),
        ...(row?.processing_preference ? { processing_preference: String(row.processing_preference).trim().toLowerCase() } : {}),
        ...(route.kind === ROUTE_KIND_AGENT_SESSION ? { access: row?.access ?? 'full' } : {}),
        ...(row?.enabled === false ? { enabled: false } : {}),
        ...(marked ? { review_eligible: true } : {}),
        ...(route.kind === ROUTE_KIND_API_MODEL && row?.delivery === 'packet' ? { delivery: 'packet' } : {}),
        ...(row?.minted_from ? { minted_from: String(row.minted_from) } : {}),
        // The second check's mark is the owner's (written only by its owner endpoint): kept as loaded.
        ...(row?.rechecks_flags === true ? { rechecks_flags: true } : {}),
    };
}

function attachUiKeys(setting, previousItems = []) {
    const previous = new Map((previousItems || []).map((row) => [String(row.subagent_id || ''), row._uiKey]));
    const taken = new Set();
    setting.items = setting.items.map((row) => {
        let key = previous.get(String(row.subagent_id || '')) || '';
        if (!key || taken.has(key)) key = mintStableId('actor_row', taken);
        taken.add(key);
        return { ...row, _uiKey: key };
    });
    return setting;
}

// The SHAPE verdict for one saved row, in the owner's words (`row N …`), or ''
// when the bytes can be canonicalized. Semantic and list-wide rules (stable ID
// spelling, route completeness, effort conflicts) belong to `rowErrors` below,
// which judges the live draft; this one answers only "can this be loaded".
function rowParseError(row, index) {
    const at = `row ${index + 1}`;
    if (!row || typeof row !== 'object' || Array.isArray(row)) return `${at} must be an object`;
    const rowUnknown = ownUnknownKeys(row, ROW_KEYS);
    if (rowUnknown.length) return fmt('row {n} has unknown field: {field}', { n: index + 1, field: rowUnknown[0] });
    if (typeof row.subagent_id !== 'string') return `${at} stable ID must be a string`;
    if (row.name !== undefined && typeof row.name !== 'string') return `${at} name must be a string`;
    if (typeof row.recommended_use !== 'string') return `${at} recommended use must be a string`;
    // Absent means enabled; anything other than a real boolean is refused
    // rather than coerced, so a typo can never read as "switched off".
    if (row.enabled !== undefined && typeof row.enabled !== 'boolean') return `${at} enabled must be true or false`;
    if (row.effort != null && typeof row.effort !== 'string') return `${at} effort must be a string`;
    if (row.processing_preference != null && typeof row.processing_preference !== 'string') return `${at} processing must be a string`;
    if (!row.route || typeof row.route !== 'object' || Array.isArray(row.route)) return `${at} needs a route object`;
    const routeUnknown = ownUnknownKeys(row.route, ROUTE_KEYS);
    if (routeUnknown.length) return fmt('row {n} route has unknown field: {field}', { n: index + 1, field: routeUnknown[0] });
    if (typeof row.route.kind !== 'string') return `${at} route kind must be a string`;
    if (typeof row.route.target_id !== 'string') return `${at} route target must be a string`;
    if (row.route.credential_profile_id != null && typeof row.route.credential_profile_id !== 'string') return `${at} account pin must be a string`;
    const routeKind = row.route.kind.trim().toLowerCase();
    if (![ROUTE_KIND_API_MODEL, ROUTE_KIND_AGENT_SESSION].includes(routeKind)) return `${at} has unsupported route kind`;
    if (row.access !== undefined && !['readonly', 'workspace_write', 'full'].includes(row.access)) return `${at} access must be readonly, workspace_write or full`;
    if (row.access !== undefined && routeKind !== ROUTE_KIND_AGENT_SESSION) return `${at} access requires an Agent session`;
    if (!routeSupportsAccount({ ...row.route, kind: routeKind })
        && String(row.route.credential_profile_id || '').trim()) return `${at} has an account pin on an API route`;
    if (row.review_eligible !== undefined && typeof row.review_eligible !== 'boolean') return `${at} reviewer mark must be true or false`;
    if (row.delivery !== undefined && !['native', 'packet'].includes(row.delivery)) return `${at} delivery must be native or packet`;
    if (row.delivery !== undefined && routeKind !== ROUTE_KIND_API_MODEL) return `${at} delivery requires an API model`;
    if (row.minted_from !== undefined && !Object.prototype.hasOwnProperty.call(MINTED_FROM, row.minted_from)) return `${at} has an unknown origin`;
    if (row.rechecks_flags !== undefined && typeof row.rechecks_flags !== 'boolean') return `${at} second-check mark must be true or false`;
    return '';
}

/** Parse without replacing malformed saved bytes with an empty list. */
export function parseAvailableSubagentsSetting(value) {
    if (value === undefined || value === null || value === '') return { setting: null, error: 'Available subagents configuration was not loaded' };
    let input = value;
    const refuse = (error) => ({ setting: null, error });
    if (typeof input === 'string') {
        try { input = JSON.parse(input); } catch (error) { return refuse(fmt('saved value is not valid JSON: {error}', { error: error.message || error })); }
    }
    if (!input || typeof input !== 'object' || Array.isArray(input)) return refuse('saved value must be an object');
    const settingUnknown = ownUnknownKeys(input, SETTING_KEYS);
    if (settingUnknown.length) return refuse(fmt('saved value has unknown field: {field}', { field: settingUnknown[0] }));
    if (typeof input.enabled !== 'boolean' || !Array.isArray(input.items)) return refuse('saved value needs a boolean enabled flag and an items list');
    if (input.items.length > MAX_AVAILABLE_SUBAGENTS) return refuse(`saved value has more than ${MAX_AVAILABLE_SUBAGENTS} rows`);
    const canonicalItems = [];
    for (const [index, row] of input.items.entries()) {
        const rowError = rowParseError(row, index);
        if (rowError) return refuse(rowError);
        canonicalItems.push(keepLegacyEngine(row, canonicalRow({ ...row, route: { ...row.route, kind: row.route.kind.trim().toLowerCase() } })));
    }
    const setting = { enabled: input.enabled, items: canonicalItems };
    const errors = validateAvailableSubagentsSetting(setting);
    if (errors.length) return refuse(fmt('saved value is invalid: {error}', { error: { own: namedSentence(errors[0]) } }));
    return { setting, error: '' };
}

// One row's owner-facing errors, named the way the card is ("Subagent N"); the
// list validator and the per-row display read this one source. `ids` accumulates
// in list order, so a repeated stable ID blames the later row. `rows` ride only
// on the save of an EDITED roster: twins saved earlier load and re-save.
function rowErrors(row, index, ids, rows = null, inherited = '', computers) {
    const errors = [];
    const id = String(row?.subagent_id || '').trim();
    if (!SUBAGENT_ID_PATTERN.test(id)) {
        errors.push('needs a stable ID using letters, numbers, ., _ or - (maximum 64 characters).');
    } else if (ids.has(id)) {
        errors.push(`repeats stable ID “${id}”.`);
    }
    ids.add(id);
    const route = row?.route || {};
    if (row?.access !== undefined && !['readonly', 'workspace_write', 'full'].includes(row.access)) {
        errors.push('access must be Read only, Workspace write or Full system access.');
    } else if (row?.access !== undefined && route.kind !== ROUTE_KIND_AGENT_SESSION) {
        errors.push('can select access only with an Agent session.');
    }
    if (![ROUTE_KIND_API_MODEL, ROUTE_KIND_AGENT_SESSION].includes(route.kind)) errors.push('must use API model or Agent session.');
    if (!routeModelFields(route).model.trim() && route.kind !== ROUTE_KIND_AGENT_SESSION
        || !String(route.target_id || '').trim()) errors.push('needs a model or agent-session route.');
    // A hidden pin can still belong to an unfinished draft; canonicalRow drops it from the saved choice.
    if (route.kind === ROUTE_KIND_AGENT_SESSION) {
        const target = String(route.target_id || '');
        const parts = target.split('=');
        if (/\s|:/.test(target) || parts.length > 2
            || !SUBAGENT_ID_PATTERN.test(parts[0] || '')
            || (parts.length === 2 && !parts[1])) {
            errors.push('needs its agent-session target as harness or harness=model, without whitespace or legacy :effort.');
        }
        const split = splitSessionTarget(target);
        const family = modelFamilySelectorError(split.model) || modelContextSelectorError(split.harness, split.model);
        if (family) errors.push(`${family}.`);
        if (contextDraftError(row)) errors.push(contextDraftError(row));
    }
    if (row?.effort && !EFFORT_CHOICES.includes(String(row.effort))) errors.push('has an unsupported reasoning effort.');
    if (row?.processing_preference && !PROCESSING_CHOICES.includes(row.processing_preference)) errors.push('needs Standard, Fast, Flex or inherited processing.');
    // A session slug's level refuses a contradicting pin, as the server does. An API-wrapped `claudexor::cursor=…` row keeps a stored pin readable: the name wins when it runs.
    const encodedEffort = route.kind === ROUTE_KIND_AGENT_SESSION
        ? compoundSessionEffortConflict(route.target_id, row?.effort) : '';
    if (encodedEffort) errors.push(`effort “${row.effort}” conflicts with compound route effort “${encodedEffort}”.`);
    const twin = rows && String(route.target_id || '').trim() ? sameEngineAs(rows, index, inherited, computers) : -1;
    if (twin >= 0 && !reviewTwinAllowed(rows[twin], row)) {
        errors.push(`runs the same engine as Subagent ${twin + 1} — change its model, effort, access, account or processing, mark both as Reviewer for a repeated review, or remove it.`);
    }
    return errors.map((text) => `Subagent ${index + 1} ${text}`);
}

const listLevelErrors = (setting) => (setting.items.length > MAX_AVAILABLE_SUBAGENTS ? [`Available subagents supports at most ${MAX_AVAILABLE_SUBAGENTS} rows.`] : []);
// A full list holds Add and Duplicate (aria-disabled: still reached by mouse,
// finger and keyboard) and the one hint of each (DESIGN "Hints") says why in
// one shared fact: switched-off rows hold their places too.
const atLimit = (state) => Boolean(state?.loaded) && (state.setting?.items?.length || 0) >= MAX_AVAILABLE_SUBAGENTS;
const held = (state) => (atLimit(state) ? ' aria-disabled="true"' : '');

export { reviewPoolRows, reviewPoolCopies, reviewCopiesText };

/** `subagent_runtime.PACKET_ONLY_POOL_WARNING`, the save warning of a pool no row of which reads the repository. */
export const PACKET_ONLY_POOL_WARNING = 'Every reviewer is a Packet row, so none reads the repository and the coupling question (how the change fits the rest of the code) goes unanswered: every review of a commit to Ouroboros itself ends without a verdict. Mark a reviewer that reads the work itself.';

/** A non-empty pool whose every row is Packet (`subagent_runtime.coupling_unanswerable`). */
export function packetOnlyReviewPool(setting) {
    const pool = reviewPoolRows(setting);
    return pool.length > 0 && pool.every((row) => row?.route?.kind === ROUTE_KIND_API_MODEL && row?.delivery === 'packet');
}

/** The empty-pool refusal of a judged catalog draft (the server applies the same rule). */
export function reviewPoolErrors(setting, { judged = false, allowEmpty = false } = {}) {
    const items = setting?.items || [];
    if (!judged || allowEmpty || !items.length || reviewPoolRows(setting).length) return [];
    return [items.some((row) => row?.review_eligible === true)
        ? 'Every row marked Reviewer is switched off. Switch one on, or tick “Save without reviewers”.'
        : 'No row is marked Reviewer. Mark at least one row, or tick “Save without reviewers”.'];
}

const reviewCostKey = (row, inherited) => JSON.stringify([
    row?.route?.kind || '', String(row?.route?.target_id || ''), row?.processing_preference || inherited || '',
]);
const UNKNOWN_COST = Object.freeze({ usd_per_review: null, basis: 'unknown' });

// Each review fact has the one place its meaning gives it (docs/DESIGN.md §6):
// the mark itself is the checkbox; a marked row switched off is a current
// exception under the head; a marked twin's repeat stays visible; the measured
// price or seat is the row's Review cost in Details, the model's published
// tariff its Model tariff there, and a marked API row says one of them beside
// its delivery choice (the measured cost once it has one); the last review is
// history in Details.
function reviewCost(row, state, { line = false } = {}) {
    const cost = state.reviewCosts?.get(reviewCostKey(row, state.processingPreference)) || null;
    return line ? reviewMoneyLine(row, cost, modelTariff(row, state)) : reviewCostText(row, cost);
}
const catalogForRow = (row, state) => state.rowCatalog?.(row) ?? state.modelCatalog;
const modelTariff = (row, state) => modelTariffText(row, catalogForRow(row, state) || {}, state.processingPreference);
// The delivery line shows the tariff: composed words the translation overlay leaves alone.
const tariffMark = (row, state) => (modelTariff(row, state) && reviewCost(row, state, { line: true }) === modelTariff(row, state)
    ? ' data-i18n-fmt="model price"' : '');

function reviewException(row) {
    return row.review_eligible === true && row.enabled === false ? 'Switched off, so not in the review pool.' : '';
}

function reviewRepeat(row, state, index) {
    const items = state.setting?.items || [];
    const twin = row.review_eligible === true && row.enabled !== false
        ? sameEngineAs(items, index, state.processingPreference, state.computers, {
            review: true, accept: (i) => items[i].review_eligible === true && items[i].enabled !== false,
        }) : -1;
    return twin >= 0
        ? `Repeat of Subagent ${twin + 1}: another independent run of the same model, not a different reviewer.` : '';
}

function lastReview(row, state) {
    const pool = state.reviewPool || {};
    return lastReviewRunText((pool.pool || []).find((item) => item?.subagent_id === row.subagent_id)?.last_execution
        || pool.last_executions?.[row.subagent_id]);
}

/**
 * The lanes-to-pool migration receipt that decided the shown document
 * (`GET /api/review-pool` `migration`), split by meaning: `current` is what
 * still acts (a failed migration, an environment catalog in force), `history`
 * the conversion receipt kept behind "Reviewer origin". A `history` receipt
 * describes an earlier document the owner has since re-saved, so it says nothing.
 */
function migrationNote(migration) {
    if (!migration || migration.source === 'history') return { current: '', history: '' };
    const snapshot = migration.snapshot ? fmt('snapshot {file}', { file: migration.snapshot }) : { own: 'no snapshot was written' };
    if (migration.outcome === 'error') {
        return { current: fmt('Review migration failed: {error}; your lanes were kept; {snapshot}. Mark reviewers here and save to finish.', { error: migration.error || { own: 'reason not recorded' }, snapshot }), history: '' };
    }
    const current = migration.source === 'environment' ? tx('The catalog from the environment runs instead of these rows.') : '';
    if (migration.outcome === 'factory') {
        return { current, history: fmt('This install had no review settings, so factory reviewers were set up (rows whose origin is “{origin}”); {snapshot}.', { origin: { own: MINTED_FROM.factory_default }, snapshot }) };
    }
    return { current, history: fmt('Rows whose origin is “{origin}” were converted from your review lanes; {snapshot} keeps their previous value.', { origin: { own: MINTED_FROM.review_lane }, snapshot }) };
}

/** The pool rows whose model has no credentials in this install (`pool_without_credentials`); every row is the loud fact. */
function credentialsNote(payload) {
    const missing = payload.pool_without_credentials || [];
    const pool = payload.pool || [];
    if (!missing.length) return '';
    if (pool.length && missing.length === pool.length) {
        return tx(`No pool row has credentials: none of the ${pool.length} reviewer model${pool.length === 1 ? '' : 's'} has an API key in this install, so every review will fail until a key is added or a reviewer with one is marked.`);
    }
    return fmt('No credentials in this install for {models}: those seats cannot answer.', { models: missing.join(', ') });
}

function reviewPoolSummary(state, settings = false) {
    const items = state.setting?.items || [];
    const pool = reviewPoolRows(state.setting).length;
    const marked = items.filter((row) => row?.review_eligible === true).length;
    // An empty pool, no rows at all included, reviews on the main model alone (`review_pool_slots`).
    const why = marked ? 'Every row marked Reviewer is switched off' : 'No row is marked Reviewer';
    const empty = state.loaded && !pool ? `${why}, so the main model reviews alone: one model, no second opinion.` : '';
    const groups = state.loaded ? reviewPoolCopies(state.setting, state.processingPreference, state.computers) : [];
    const payload = state.reviewPool || {};
    const migration = migrationNote(payload.migration);
    const trouble = payload.load_error || (payload.config_error ? fmt('The saved review pool has an error: {error}', { error: payload.config_error }) : '');
    const [first = '', ...rest] = [trouble, migration.current, credentialsNote(payload)].filter(Boolean);
    const note = rest.length ? fmt('{first} {rest}', { first, rest: rest.join(' ') }) : first;
    return {
        count: state.loaded ? `Reviewers: ${pool}` : '',
        // Said when it matters: Delegation off leaves review on for the rows a review asks (none where nothing is saved yet).
        stays: !pool || state.proposed || state.setting?.enabled ? '' : settings ? 'Subagents are off; agents marked Reviewer still review.'
            : 'Delegation is off; rows marked Reviewer still review.',
        // Settings asks in a dialog when the server refuses (writeEntry); setup ticks the box before its Finish.
        empty, confirm: Boolean(items.length && !pool) && !settings, note, history: migration.history,
        copies: reviewCopiesText(groups, pool),
        keepOne: groups.length > 0 && reviewPoolCopies(state.setting, state.processingPreference, state.computers, { removable: true }).length > 0,
    };
}

// Saved/draft intent is ONE editor fact of setup (docs/DESIGN.md §6): the cards carry availability only.
// Its slot stays in the toolbar in every state, so the first edit never re-wraps what sits above the rows.
const INTENT = {
    draft: { label: 'Unsaved changes', tone: 'neutral' },
    generated: { label: 'Generated draft', tone: 'neutral' },
    automatic: { label: 'Automatic', tone: 'neutral' },
    saved: { label: 'Saved', tone: 'ok' },
};

function editorIntent(state) {
    if (!state.loaded) return { label: '', title: '', tone: 'neutral' };  // nothing loaded claims no intent
    // The read says what is unsaved: an undecided candidate, or its own catalog following Main (`automatic`).
    const word = state.dirty ? 'draft' : state.source === 'undecided' ? 'generated' : state.automatic ? 'automatic' : state.baseline;
    const intent = INTENT[word] || INTENT.saved;
    return { ...intent, title: intent.label };
}

function reviewDeliveryHtml(row, state, index) {
    if (row.route.kind !== ROUTE_KIND_API_MODEL) return '';
    // Rendered for every API row and shown while it is marked: the mark toggles it in place.
    return `<div class="ui-field available-subagent-field" data-subagent-delivery-field${row.review_eligible === true ? '' : ' hidden'}>
                    <label class="ui-field">Review delivery ${selectHtml(`data-subagent-field="delivery" aria-label="Review delivery for Subagent ${index + 1}"`, [{ label: '', options: [
                        { value: 'native', label: 'Reads the work itself' },
                        { value: 'packet', label: 'Packet — for models without tool calling' },
                    ] }], row.delivery === 'packet' ? 'packet' : 'native')}</label>
                    <span class="ui-field-help" data-subagent-delivery-cost${tariffMark(row, state)}>${escapeHtml(reviewCost(row, state, { line: true }))}</span>
                </div>`;
}

export function validateAvailableSubagentsSetting(setting, { uniqueEngines = false, processingPreference = '', computers } = {}) {
    if (!setting || typeof setting.enabled !== 'boolean' || !Array.isArray(setting.items)) return ['Available subagents configuration is not loaded.'];
    const ids = new Set();
    const rows = uniqueEngines ? setting.items : null;
    return [...listLevelErrors(setting), ...setting.items.flatMap((row, index) => rowErrors(row, index, ids, rows, processingPreference, computers))];
}

export function buildAvailableSubagentsSetting(setting) {
    return { enabled: Boolean(setting?.enabled), items: (setting?.items || []).map(canonicalRow) };
}

function sameSaved(a, b) {  // canonicalRow leaves each row's engine to agent_computer_field.js
    return JSON.stringify(buildAvailableSubagentsSetting(a)) === JSON.stringify(buildAvailableSubagentsSetting(b));
}

export function availableSubagentsSavePayload({ loaded = false, parseError = '', setting, allowEmptyReviewPool = false } = {}) {
    if (!loaded || parseError) return {};
    const built = buildAvailableSubagentsSetting(setting);
    // The owner's explicit "Save without reviewers": a request flag, never a stored setting.
    const emptyPool = built.items.length > 0 && !reviewPoolRows(built).length;
    return { OUROBOROS_SUBAGENTS: built, ...(allowEmptyReviewPool && emptyPool ? { [ALLOW_EMPTY_REVIEW_POOL]: true } : {}) };
}

export function generatedPreviewCanReplace({ dirty = false, parsedSetting = null } = {}) {
    return !dirty && Boolean(parsedSetting);
}

// Every sentence of a diagnostics value, however it is nested; a coded one leads with its code.
function diagnosticsText(diagnostics, out = []) {
    if (typeof diagnostics === 'string') { if (diagnostics.trim()) out.push(diagnostics.trim()); return out; }
    if (!diagnostics || typeof diagnostics !== 'object') return out;
    const message = Array.isArray(diagnostics) ? '' : diagnostics.message || diagnostics.detail || diagnostics.error;
    const code = String(diagnostics.code || '').trim();
    if (message) out.push(`${code ? `${code}: ` : ''}${String(message)}`);
    else Object.values(diagnostics).forEach((item) => diagnosticsText(item, out));
    return out;
}

function connectedHarnessIds(snapshot) {
    return new Set(accountRows(snapshot).filter((row) => row?.enabled !== false && String(row?.status?.verification || '') === 'passed')
        .map((row) => String(row.harness || '')));
}

// The row disclosures whose open state outlives a repaint, by kind.
const DISCLOSURES = { details: 'data-subagent-details', processing: 'data-processing-details' };
const disclosureKind = (node) => Object.keys(DISCLOSURES).find((kind) => node?.hasAttribute?.(DISCLOSURES[kind])) || '';

function focusSnapshot(host, doc) {
    const active = doc?.activeElement;
    if (!active || !host?.contains?.(active)) return null;
    const row = active.closest?.('[data-subagent-row]');
    return {
        rowId: row?.dataset?.subagentRow || '', field: active.matches?.('[data-source-picker]') ? 'route' : active.dataset?.subagentField || '',
        summary: active.tagName === 'SUMMARY' ? disclosureKind(active.parentElement) : '',
        action: ['data-subagent-remove', 'data-subagent-duplicate', 'data-editor-discard', 'data-editor-save'].find(key => active.hasAttribute?.(key)),
        start: typeof active.selectionStart === 'number' ? active.selectionStart : null, end: typeof active.selectionEnd === 'number' ? active.selectionEnd : null,
    };
}

function restoreFocus(host, saved) {
    const row = saved.rowId ? host.querySelector?.(`[data-subagent-row="${saved.rowId}"]`) : host;  // a control of the list itself stands in no row
    let field = saved.field ? row?.querySelector?.(`[data-subagent-field="${saved.field}"]`)
        : saved.summary ? row?.querySelector?.(`[${DISCLOSURES[saved.summary]}] > summary`) : saved.action && row?.querySelector?.(`[${saved.action}]`);
    if (saved.action === 'data-editor-discard' && field?.hidden) field = row.querySelector('[data-editor-save]');
    if (field?.focus) restoreFocusWithoutReveal(field);
    if (saved.start !== null && field?.setSelectionRange) field.setSelectionRange(saved.start, saved.end);
}

// Session access choices; one list, so a further native profile lands in one place.
const ACCESS_CHOICES = [{ value: 'full', label: 'Full system access' }, { value: 'workspace_write', label: 'Workspace write' }, { value: 'readonly', label: 'Read only' }];
const ACCESS_HELP = 'Full system access (the default) can reach outside the working folder. The selected agent must support it. Explicit task restrictions still apply.';

// History, provenance and the row's secondary facts, behind one explicit disclosure
// (docs/DESIGN.md §6): Last review and Last task run are different events.
function rowDetailsHtml(row, state, rowKey) {
    const session = row.route.kind === ROUTE_KIND_AGENT_SESSION;
    const review = lastReview(row, state);
    const task = rowTaskRun(row, state);
    const stored = session ? '' : String(row.route.target_id || '').trim();
    const minted = MINTED_FROM[row.minted_from] || '';
    // A record (what ran, the stored id) is shown as written, never translated; `words` are the interface's own.
    const fact = (label, value, attrs, words = false) => `<div${value ? '' : ' hidden'}${attrs ? ` ${attrs}` : ''}><dt>${label}</dt><dd${words ? '' : ' data-i18n-authored'}>${escapeHtml(value)}</dd></div>`;
    return `<details class="model-role-details available-subagent-details ui-disclosure" data-subagent-details>
                <summary>Details &amp; history</summary>
                <dl class="available-subagent-facts">
                    <div${reviewCost(row, state) ? '' : ' hidden'}><dt>Review cost</dt><dd data-subagent-review-facts>${escapeHtml(reviewCost(row, state))}</dd></div>
                    <div${modelTariff(row, state) ? '' : ' hidden'} data-subagent-tariff><dt>Model tariff</dt><dd data-i18n-fmt="model price">${escapeHtml(modelTariff(row, state))}</dd></div>
                    ${fact('Last review', review, 'data-subagent-last-review')}
                    ${fact('Last task run', task, 'data-subagent-last-task')}
                    ${session ? '' : fact('Stored as', stored, 'data-subagent-stored')}
                    ${minted ? fact('Origin', minted, 'data-subagent-minted', true) : ''}
                    ${session ? `<div><dt>Access</dt><dd id="actor-${escapeHtml(rowKey)}-access-help">${ACCESS_HELP}</dd></div>` : ''}
                </dl>
            </details>`;
}

/** An agent's name where rows carry no number: its model in short, then the facets its handle spells (effort, access, pin). */
export function agentName(row, state = {}) {
    const target = String(row?.route?.target_id || '').trim();
    const model = String(routeModelFields(row?.route || {}, state.modelSources).model || '').trim();
    const { harness, model: named } = splitSessionTarget(target);  // a window is part of the name: `<model>/1m`
    const window = row?.route?.kind === ROUTE_KIND_AGENT_SESSION && isModelContextSelector(harness, named) ? `/${named.trim().split('/')[1]}` : '';
    const short = model.slice(model.lastIndexOf('/') + 1) + window || (row?.route?.kind === ROUTE_KIND_AGENT_SESSION ? target : '');
    return short ? short + subagentHandle(comparisonRow(row, state.computers), state.processingPreference).slice(target.length) : 'New agent';
}
// Sentences number the cards of setup ("Subagent 2"); a page of Settings has no numbers and names the agent instead, as the
// rows beside it do (`seat`: agents_list_view.js projectAgentsList).
const namedRows = (text, state, seat = (row) => row) => namedSentence(text, (card) => agentName(seat(state.setting.items[card - 1]), state));

function headMarkHtml(row, state) {
    const identity = rowIdentity(row, state);  // its label and channel are the mark's own options
    return harnessIdentityMarkup(identity.harnessId, { ...identity, className: 'available-subagent-route-identity' });
}

/** A card's head in setup; Settings › Agents draws list heads via agents_list_view.js. */
function subagentHeadHtml(row, state, index) {
    const ordinal = index + 1;
    const status = rowStatus(row, state);
    const rowKey = row._uiKey || row.subagent_id;
    const reason = rowStatusReason(status);
    // The title side wraps within itself; the Reviewer mark and the actions own
    // the end slot, so no fact of any length moves them (docs/DESIGN.md §6).
    return `<div class="available-subagent-head">
                <div class="available-subagent-title">
                    <label class="available-subagent-enable" title="Owner switch: a switched-off subagent keeps its configuration and stays editable; no new delegation selects it and it does not review."><input class="ui-checkbox" type="checkbox" data-subagent-field="enabled" aria-label="Subagent ${ordinal} enabled for new work"${row.enabled === false ? '' : ' checked'}></label>
                    <h4 class="available-subagent-heading" id="available-subagent-${escapeHtml(rowKey)}-heading">Subagent ${ordinal}</h4>
                    <div class="available-subagent-route-identity-wrap">${headMarkHtml(row, state)}</div>
                    <span class="settings-inline-status" data-subagent-status data-tone="${escapeHtml(status.tone)}" title="${escapeHtml(status.text)}">${escapeHtml(status.label)}</span>
                </div>
                <div class="available-subagent-actions">
                    <label class="available-subagent-reviewer"><input class="ui-checkbox" type="checkbox" data-subagent-field="review_eligible" aria-label="Subagent ${ordinal} reviews"${row.review_eligible === true ? ' checked' : ''}> Reviewer</label>${recheckMarkHtml(row, ordinal)}
                    <span class="ui-hint-host" data-full-hint><button type="button" class="btn btn-default" data-subagent-duplicate aria-label="Duplicate Subagent ${ordinal}"${held(state)}>Duplicate</button></span>
                    <button type="button" class="btn btn-default" data-subagent-remove aria-label="Remove Subagent ${ordinal}">Remove</button>
                </div>
            </div>
            <div class="available-subagent-status-reason" data-subagent-status-reason${reason ? '' : ' hidden'}>${escapeHtml(reason)}</div>
            ${reviewLinesHtml(row, state, index)}`;
}

// What the marks mean for this row now: a marked row switched off, a marked twin's repeat.
function reviewLinesHtml(row, state, index) {
    const exception = reviewException(row);
    const repeat = reviewRepeat(row, state, index);
    return `<div class="available-subagent-status-reason" data-subagent-review-exception${exception ? '' : ' hidden'}>${escapeHtml(exception)}</div>
            <div class="available-subagent-meta" data-subagent-review-notes${repeat ? '' : ' hidden'}>${escapeHtml(repeat)}</div>`;
}

/** Setup stacks an agent's form parts; Settings lays them out in cards. */
function subagentFormParts(row, state, index) {
    const ordinal = index + 1;
    const rowKey = row._uiKey || row.subagent_id;
    const session = row.route.kind === ROUTE_KIND_AGENT_SESSION;
    const split = routeModelFields(row.route, state.modelSources);
    const showEngine = agentShowsEngine(row.route, split);
    const harnesses = harnessMap(state.snapshot), away = showEngine ? awayEngine(row, state.computers) : '';
    const there = away ? awayModels(row, state.computers, state.remoteEngines, { session, ...split, label: session ? harnesses[split.harness]?.display_name || split.harness : split.source }) : null;
    const catalog = away ? null : catalogForRow(row, state), items = there?.items ?? catalog?.items ?? state.apiModels;
    // A session can switch to a model source on the same engine. Its own session-model suggestions stay separate.
    const remoteSources = there ? there.sources ?? [] : null;
    const routeGroups = routeChoiceGroups({
        harnesses: state.sessionSources?.(state.catalogKnown ? state.snapshot : null) ?? (state.catalogKnown ? state.snapshot?.harnesses : []),
        modelSources: remoteSources ?? state.modelSources, sourceDescriptors: remoteSources ?? state.sourceDescriptors,
        providers: state.providers, connections: state.connections,
        providerProfiles: state.providerProfiles, currentChoice: encodeRouteChoice(row),
        catalogKnown: state.catalogKnown && !(session && state.workHarness?.(split.harness)), accountsKnown: state.accountsKnown,
        sourcesKnown: there ? there.sources !== null : state.sourcesKnown, sourcesComplete: there ? there.sources !== null : state.sourcesComplete,
        hasConfiguredAccounts: accountRows(state.snapshot || {}).length > 0,
        sourcesState: !there && state.sourceProblem === ENGINE_AWAITED ? 'awaited' : undefined,
    });
    // Work catalog IDs do not join the owned Accounts roster, even when their spellings match.
    const work = state.cursorCatalog?.(row), pin = row.route.credential_profile_id || '';
    const native = work ? work.session : session && !away && (state.sessionCatalog?.(row) || harnesses[split.harness]);
    const shownModel = shownSessionModel(split.harness, split.model, state);  // on a page a window is chosen under Context
    const modelOptions = away ? [] : sessionModelOptions(accountScopedModelCatalog(native, pin), shownModel,
        { catalogKnown: work ? Boolean(native) : state.catalogKnown, snapshot: !work && state.accountsKnown ? state.snapshot : null, pin });
    const profiles = work ? work.profiles : indexProfilesByHarness(state.snapshot)[split.harness];
    const profileOptions = profileOptionsFor(profiles, pin, { accountsKnown: work ? work.accountsKnown : state.accountsKnown && Boolean(split.harness), labelled: true, modelSource: !session && !work });
    const meta = rowMeta(row, state, rowErrors(row, index, new Set()));
    const field = (label, control) => `<label class="ui-field available-subagent-field">${label} ${control}</label>`;
    return {
        route: `<div class="available-subagent-route">
                ${field('Source', selectHtml(`data-subagent-field="route" aria-label="Source for Subagent ${ordinal}"`, routeGroups, encodeRouteChoice(row)))}
                ${state.computers?.engines && showEngine ? computerFieldHtml(row, state.computers, ordinal, field) : ''}
                <div class="ui-field available-subagent-field available-subagent-field-model">Model ${session
                    ? modelChooserHtml(`data-subagent-field="model" aria-label="Agent session model for Subagent ${ordinal}"`, shownModel, `actor-${rowKey}-models`, modelOptions, { placeholder: 'Engine default model', programs: away || work ? [] : catalogPrograms(native, {harness: split.harness, profile: pin}) })
                    : routeModelInputHtml(`data-subagent-field="model" aria-label="${showEngine ? 'Subscription' : 'API'} model for Subagent ${ordinal}"`, row.route, tierPriced(row.processing_preference || state.processingPreference)
                        ? items.map((item) => withoutPrice(item, { tiered: true })) : items, `actor-${rowKey}-models`, {programs: split.subscription && !away ? catalogPrograms(catalog, {source: split.source, profile: row.route.credential_profile_id, sources: state.modelSources}) : []})}</div>${there ? there.noteHtml : ''}
                ${away ? awayAccountHtml(row, state.computers, ordinal, field) : showEngine
                    ? field('Account', selectHtml(`data-subagent-field="account" aria-label="Account for Subagent ${ordinal}"`, [{ label: '', options: profileOptions }], row.route.credential_profile_id || ''))
                    : ''}
                ${contextFieldHtml(row, ordinal, state)}${effortFieldHtml(row, ordinal, state, field)}
                ${session ? field('Access', selectHtml(`id="actor-${escapeHtml(rowKey)}-access" data-subagent-field="access" aria-label="Access for Subagent ${ordinal}" aria-describedby="actor-${escapeHtml(rowKey)}-meta actor-${escapeHtml(rowKey)}-access-help"`, [{ label: '', options: ACCESS_CHOICES }], row.access || 'full')) : ''}
                ${reviewDeliveryHtml(row, state, index)}
            </div>`,
        purpose: (label, asked = false) => `<label class="available-subagent-purpose ui-field">${label}
                <textarea class="ui-control" data-subagent-field="recommended_use" rows="1" aria-label="Description for Subagent ${ordinal}"${asked ? ` aria-describedby="actor-${escapeHtml(rowKey)}-meta actor-${escapeHtml(rowKey)}-recommended_use-help"` : ` placeholder="${ASK_PURPOSE}"`}>${escapeHtml(row.recommended_use)}</textarea>
                ${asked ? `<span class="ui-field-help" id="actor-${escapeHtml(rowKey)}-recommended_use-help">${ASK_PURPOSE}</span>` : ''}</label>`,
        meta: `<div id="actor-${escapeHtml(rowKey)}-meta" class="available-subagent-meta ui-field-help" data-subagent-meta${meta.qualifier ? ' data-availability-qualifier' : ''}${meta.tone ? ` data-tone="${escapeHtml(meta.tone)}"` : ''}${meta.text ? '' : ' hidden'}>${escapeHtml(meta.text)}</div>`,
        more: `${processingDetailsHtml(`data-subagent-field="processing_preference" aria-label="Processing for Subagent ${ordinal}"`, row.processing_preference, state.processingPreference, { helper: true, source: there ? there.descriptor : !session && split.subscription && state.sourcesKnown && (state.sourceDescriptors ?? state.modelSources)?.find((entry) => entry.id === split.source) })}
            ${rowDetailsHtml(row, state, rowKey)}`,
    };
}

/** Setup's card: the head, then the form. */
export function availableSubagentRowMarkup(row, state, index = 0) {
    const rowKey = row._uiKey || row.subagent_id;
    const invalid = Boolean(row._uiAttempted) && rowErrors(row, index, new Set()).length > 0;
    const form = subagentFormParts(row, state, index);
    return `
        <article class="available-subagent-row" data-subagent-row="${escapeHtml(rowKey)}" aria-labelledby="available-subagent-${escapeHtml(rowKey)}-heading"${invalid ? ' data-invalid' : ''}>
            ${subagentHeadHtml(row, state, index)}
            ${form.route}
            ${form.purpose('Description', true)}
            ${form.meta}
            ${form.more}
        </article>`;
}

/**
 * One agent's page in Settings: what is switched at once, what it is for, how it runs with the
 * form's Save, and its removal. `live` is a saved agent; in an unsaved one the on/off and the mark
 * are fields of the form.
 */
function agentPageHtml(row, state, index, live) {
    const form = subagentFormParts(row, state, index);
    const status = rowStatus(row, state);
    const saved = state.loadedItems.find((item) => item.subagent_id === row.subagent_id);
    // Dedicated Second check lives in Permissions › Second check; only an already-marked legacy row stays clearable here.
    const recheck = saved?.rechecks_flags === true;
    const use = (field, title, meta, checked) => {
        const id = `actor-${escapeHtml(row._uiKey || row.subagent_id)}`;
        const box = toggleHtml(field, title, checked, live, field === 'rechecks_flags' ? row.subagent_id : '', `${id}-meta ${id}-${field}-help`);
        const tag = live ? 'div' : 'label';  // a draft's box is a field of the form, so its whole row is its label
        return `<${tag} class="ui-row settings-row agent-use" data-kind="switch"${meta ? '' : ' data-no-meta'}><span class="ui-row-title">${title}</span>
            <span class="ui-row-meta" id="${id}-${field}-help"><span>${escapeHtml(meta)}</span></span>${live ? `<div class="ui-row-actions">${box}</div>` : box}</${tag}>`;
    };
    const card = (title, body, lead = '') => `<section class="ui-card settings-card"><h3 class="settings-card-title agents-card-title">${title}</h3>
        ${lead ? `<p class="settings-card-lead">${lead}</p>` : ''}${body}</section>`;
    return `<p class="settings-page-lead">${identityPartsHtml(rowIdentity(row, state).parts)}</p>
        <div class="settings-stack agent-page" data-subagent-row="${escapeHtml(row._uiKey || row.subagent_id)}" data-entry-id="${escapeHtml(row.subagent_id)}">
            ${card('In use', `<div class="settings-rows">
                ${use('enabled', 'Available', 'Off keeps the agent and its notes; Ouroboros does not call it.', row.enabled !== false)}
                ${use('review_eligible', 'Reviewer', state.tickCaption, row.review_eligible === true)}
                ${live && recheck ? use('rechecks_flags', 'Re-checks flagged actions', 'The second look at a step the Safety Supervisor flags. One agent holds it.', saved.rechecks_flags === true) : ''}
            </div>
            <p class="ui-status agent-status" data-subagent-status data-tone="${escapeHtml(status.tone)}">${escapeHtml(status.pageText || status.text)}</p>
            ${reviewLinesHtml(row, state, index)}`)}
            ${card('What it is good at', form.purpose(''), 'Ouroboros reads this when it chooses a subagent.')}
            ${card('Runs on', `${form.route}${form.meta}${form.more}
            <div data-subagents-validation class="available-subagents-diagnostics" data-tone="error" hidden></div>
            <div class="ui-action-row"><button type="button" class="btn btn-save" data-editor-save>Save</button>
                ${live ? `<button type="button" class="btn btn-default" data-editor-discard${state.dirty ? '' : ' hidden'}>Discard changes</button>` : ''}
                <span class="ui-result" data-editor-result role="status" aria-live="polite"></span></div>`)}
            <div class="ui-action-row settings-foot">${live ? `<span class="ui-hint-host" data-full-hint><button type="button" class="btn btn-default" data-subagent-duplicate${held(state)}>Duplicate</button></span>` : ''}
                <button type="button" class="btn ${live ? 'btn-danger' : 'btn-default'}" data-subagent-remove data-editor-remove>${live ? 'Remove' : 'Discard'}</button></div>
        </div>`;
}

export function availableSubagentsRenderSignature(state, nowMs = Date.now()) {
    return JSON.stringify([
        state.loaded, state.parseError, state.setting, state.saveAttempted, state.baseline, state.automatic, state.source,
        diagnosticsText(state.diagnostics), state.statusError, state.catalogKnown, state.accountsKnown, state.quotaKnown,
        state.snapshot?.harnesses || [], accountRows(state.snapshot), state.snapshot?.quota || [],
        state.snapshot?.subagent_last_delegation || null,
        (state.setting?.items || []).map((row) => row?.route?.kind === ROUTE_KIND_AGENT_SESSION
            ? sessionRouteVerdict(row, state, nowMs).text : ''),
        state.apiModels, state.sourceDescriptors, state.modelSources, state.sourcesKnown, state.sourcesComplete, state.modelCatalog, state.modelCatalogNote, state.processingPreference,
        state.providers, state.connections, state.providerProfiles, state.reviewPool, state.allowEmptyReviewPool,
        state.filter, state.choice?.changes, state.tickCaption, state.unsavedId, state.computers, state.remoteEngines,
        currentLanguage(), dictionaryRevision(),  // prices and tariffs are composed words: another language, or its dictionary arriving, is another paint
    ]);
}

// App-lifetime agent drafts, page titles, the Duplicate seed and the list's pending focus.
const DRAFTS = new Map();
const NAMES = new Map();
const titleByName = ({ entry, ctx }) => { if (NAMES.has(entry)) ctx?.setLiteralTitle?.(NAMES.get(entry)); };  // it may name an account
let seed = null;
let reveal = '';
const GONE = new Error('The agent is no longer on the list.');
const LIVE_FLAGS = ['enabled', 'review_eligible', 'rechecks_flags'];

/**
 * One editor instance. Setup draws every card (head and form) and saves with its Finish; with
 * `page` (Settings: `{ entry, ctx, reload }`) it draws the list of heads (`entry` '') or one
 * agent's page ('new', or its id). `page.adopted` hears that a roster is loaded; `page.release`
 * lets a level that stayed aside for the reviewers' choice go.
 */
export function createAvailableSubagentsEditor({
    hostId = 'available-subagents-editor',
    doc = () => (typeof document === 'undefined' ? null : document),
    win = () => (typeof window === 'undefined' ? null : window),
    store = claudexorStatus,
    onChange = () => {},
    previewGenerated = null,
    baseline = 'saved',
    page = null, readApiCatalog, apiCatalogAllowed = () => true, supportsScopes, nativeSessionAccountScope,
} = {}) {
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    const getWin = typeof win === 'function' ? win : () => win;
    let disposeChoosers = () => {};
    let disposeCatalogWatch = null;
    let hints = [];
    const disposeHints = () => { hints.forEach((hint) => hint.destroy()); hints = []; };
    const state = {
        loaded: false, destroyed: false, parseError: '', setting: { enabled: true, items: [] }, source: '', diagnostics: [],
        dirty: false, saveAttempted: false, baseline: baseline === 'generated' ? 'generated' : 'saved', automatic: false,
        statusError: '', catalogKnown: false, accountsKnown: false, quotaKnown: false, snapshot: null, nativeSessionAccountScope,
        apiModels: [], modelSources: [], sourcesKnown: false, sourceProblem: '', modelCatalogNote: '', processingPreference: '',
        // Sources with a stored key, and every connection for a saved one's label (setSourceContext).
        providers: [], connections: [], providerProfiles: {},
        signature: '', statusDisposer: null, previewSignature: '', previewGeneration: 0,
        // GET /api/review-pool facts about the SAVED catalog; prices are keyed by
        // the loaded route so an edited row never shows its old route's price.
        reviewPool: null, reviewCosts: new Map(), loadedItems: [], loadedFingerprint: '', allowEmptyReviewPool: false,
        // `${_uiKey}:${kind}` of each open row disclosure: a repaint or a reload re-opens it.
        openDisclosures: new Set(),
        // Settings: the list's filter, the Reviewer caption of the saved strictness, the agent this
        // page edits (an unsaved one by `unsavedId`), and the last write's result, which stays
        // through a repaint.
        filter: FILTERS.some(([key]) => key === page?.filter) ? page.filter : 'all', tickCaption: '', entryId: '', unsavedId: '', result: null,
        listProjection: null,
    };
    const listView = Boolean(page) && !page.entry;
    const reviewers = listView ? createReviewersChoice({ state, host: () => host(), paint, write, release: () => page.release?.() }) : null;
    const presses = createRosterPresses({ state, host: () => host(), begun: () => reviewers?.ended() });
    function adoptSources(data) {
        state.sourcesKnown = data.sources_read_state === 'ok';
        state.sourcesComplete = (data.current ?? data).model_sources_complete;
        state.modelSources = data.model_sources || [];
        state.sourceDescriptors = data.sourceDescriptors;
        state.sourceProblem = sourcesReadProblem(data);
        state.signature = ''; paint({ discoveryOnly: true });
    }
    const hasScopes = () => supportsScopes?.() ?? Boolean(state.supportsScopes);
    const scoped = createAgentModelCatalog({ state, saved: Boolean(page), readApiCatalog, apiCatalogAllowed, supportsScopes: hasScopes, editCursor: Boolean(page?.entry),
        readLegacySessions: () => store.refresh({ includeModels: true }),
        legacyAnswered: ({ route }) => legacySessionAnswered(harnessMap(state.snapshot)[routeModelFields(route).harness], route, Boolean(store.includesModels && state.catalogKnown)),
        rows: () => page?.entry ? [current()].filter(Boolean) : state.setting.items,
        changed: () => { state.signature = ''; paint({ discoveryOnly: true }); }, adoptSources });
    // The saved Settings list on a core without scoped catalogues reads the window's one catalogue read as it is now.
    state.rowCatalog = row => (listView && !hasScopes() && !scoped.usesWorkCursor(row) ? modelCatalog.catalog() : scoped.get(row));
    Object.assign(state, { cursorCatalog: scoped.cursorEditor, workHarness: scoped.workHarness, sessionSources: scoped.sessionSources });
    if (page?.entry) {
        state.contextOffers = scoped.contexts;
        state.readContextOffers = scoped.retryContexts;
    }
    state.sessionCatalog = row => {
        if (scoped.usesWorkCursor(row)) return;
        const harness = harnessMap(state.snapshot)[routeModelFields(row.route).harness];
        if (!hasScopes() || !harness) return harness;
        const selected = scoped.session(row);
        return selected ? { ...harness, ...selected, model_catalog: selected.model_catalog, models_error: selected.models_error }
            : { ...harness, models: [], model_catalog: undefined, models_error: 'Session model catalog not read.' };
    };
    const onMaintenance = event => {
        const shown = page?.shown ? page.shown() : host()?.offsetParent != null;
        if (shown) scoped.refresh({ harness: event.detail?.harness, list: listView });
        else if (event.detail?.harness === 'cursor') scoped.retireContexts();  // its windows are no choice offscreen either
    };
    const current = () => state.setting.items.find((row) => row.subagent_id === state.entryId) || null;
    // In Settings a saved agent's on/off and marks write at once; an unsaved one keeps them as fields of its form.
    const live = (row) => Boolean(page) && row.subagent_id !== state.unsavedId;
    const said = (text, seat) => (page ? namedRows(text, state, seat) : namedSentence(text));

    let root = null;  // a page of Settings keeps its root: a level put aside leaves the document (section_levels.js), and its write settles there
    const host = () => (root = getDoc()?.getElementById?.(hostId) || (page && root) || null);

    function adoptStatus() {
        state.statusError = store?.error || '';
        state.catalogKnown = store?.facet?.(FACET_CATALOG) === READ_OK;
        state.accountsKnown = store?.facet?.(FACET_ACCOUNTS) === READ_OK;
        state.quotaKnown = store?.facet?.(FACET_QUOTA) === READ_OK;
        const snapshot = store?.snapshot;
        state.snapshot = snapshot ? { ...snapshot, harnesses: snapshot.harnesses?.map((harness) =>
            mergeHarnessModelCatalog(state.snapshot?.harnesses?.find((old) => old.id === harness.id), harness)) } : null;
        if (scoped.observeContextAccounts(store)) state.signature = '';
    }

    function validationErrors() {
        // Malformed saved bytes and a preview that has not arrived are both said, never saved over.
        if (!state.loaded || state.parseError) return [state.parseError || 'The list of available subagents is still loading.'];
        return [
            ...validateAvailableSubagentsSetting(state.setting, { uniqueEngines: state.dirty, processingPreference: state.processingPreference, computers: state.computers }),
            ...poolErrors(),
        ];
    }

    // Judged like the server: a generated draft, or one that differs from what was loaded. A write
    // of Settings is judged by the server itself, whose refusal asks (writeEntry).
    function poolErrors() {
        if (page) return [];
        const judged = state.baseline === 'generated'
            || JSON.stringify(buildAvailableSubagentsSetting(state.setting)) !== state.loadedFingerprint;
        return reviewPoolErrors(state.setting, { judged, allowEmpty: state.allowEmptyReviewPool });
    }

    function renderPoolSummary(container) {
        const summary = reviewPoolSummary(state, Boolean(page));
        const intent = editorIntent(state);
        // Each line of the pool: its words where it has any, and whether it shows.
        for (const [name, text, shown] of [['count', summary.count], ['stays', summary.stays, summary.stays],
            ['empty', null, summary.empty], ['empty-text', summary.empty], ['confirm', null, summary.confirm],
            ['copies', null, summary.copies], ['copies-text', said(summary.copies)], ['keep-one', null, summary.keepOne], ['note', summary.note, summary.note],
            ['history', null, summary.history], ['history-text', summary.history]]) {
            const node = container.querySelector(`[data-review-pool-${name}]`);
            if (!node) continue;
            if (text !== null) node.textContent = text;
            if (shown !== undefined) node.hidden = !shown;
        }
        const allow = container.querySelector('[data-review-pool-allow-empty]');
        if (allow) allow.checked = state.allowEmptyReviewPool;
        const intentEl = container.querySelector('[data-subagents-intent]');
        if (intentEl) {
            Object.assign(intentEl, { textContent: intent.label, title: intent.title });
            intentEl.dataset.tone = intent.tone;
        }
    }

    // Patch in place to preserve the caret. Structural errors always show; row errors follow a save attempt.
    function renderValidation() {
        const container = host();
        if (!container) return 0;
        const structural = !state.loaded || Boolean(state.parseError);
        const shown = structural ? validationErrors()
            : (state.saveAttempted ? [...listLevelErrors(state.setting), ...poolErrors()] : []);
        if (listView) return shown.length;  // a head holds no form: its facts and the pool's lines are drawn with it
        renderPoolSummary(container);
        const ids = new Set();
        state.setting.items.forEach((row, index) => {
            const rowErrs = state.loaded ? rowErrors(row, index, ids, state.dirty ? state.setting.items : null, state.processingPreference, state.computers) : [];
            const judged = Boolean(row._uiAttempted) && rowErrs.length > 0;
            if (judged && !structural) shown.push(...rowErrs);
            const el = container.querySelector(`[data-subagent-row="${row._uiKey || row.subagent_id}"]`);
            if (!el) return;
            const processingSummary = el.querySelector('[data-processing-summary]');
            if (processingSummary) processingSummary.textContent = processingIntentLabel(row.processing_preference, state.processingPreference, { helper: true });
            el.toggleAttribute('data-invalid', judged);
            syncReasoningFacets(el, row, index, state, { markDirty, paint });  // a replacement control gets the same validation wiring
            el.querySelectorAll('[data-subagent-field]').forEach((field) => {
                if (!field.hasAttribute('aria-describedby')) field.setAttribute('aria-describedby', `actor-${row._uiKey || row.subagent_id}-meta`);  // a field with words of its own names them and the meta where it is rendered
                if (field.dataset.subagentField !== 'recommended_use') field.setAttribute('aria-invalid', String(judged));
            });
            const status = rowStatus(row, state);
            const statusEl = el.querySelector('[data-subagent-status]');
            if (statusEl) {
                // A page of Settings has room for the sentence; a card's head keeps the word, the sentence its title.
                Object.assign(statusEl, page ? { textContent: status.pageText || status.text } : { textContent: status.label, title: status.text });
                statusEl.dataset.tone = status.tone;
            }
            // Every line below the head is patched in place: a Reviewer or row switch never rebuilds the card.
            const show = (selector, text) => {
                const node = el.querySelector(selector);
                if (node) Object.assign(node, { textContent: text, hidden: !text });
            };
            show('[data-subagent-status-reason]', rowStatusReason(status));
            show('[data-subagent-review-exception]', reviewException(row));
            show('[data-subagent-review-notes]', said(reviewRepeat(row, state, index)));
            const delivery = el.querySelector('[data-subagent-delivery-field]');
            if (delivery) delivery.hidden = row.review_eligible !== true;
            const money = el.querySelector('[data-subagent-delivery-cost]');
            if (money) money.textContent = reviewCost(row, state, { line: true });
            if (money?.dataset) { if (tariffMark(row, state)) money.dataset.i18nFmt = 'model price'; else delete money.dataset.i18nFmt; }
            const measured = el.querySelector('[data-subagent-review-facts]');
            if (measured) measured.textContent = reviewCost(row, state);
            if (measured?.parentElement) measured.parentElement.hidden = !reviewCost(row, state);
            for (const [selector, text] of [['[data-subagent-tariff]', modelTariff(row, state)],
                ['[data-subagent-last-review]', lastReview(row, state)],
                ['[data-subagent-last-task]', rowTaskRun(row, state)],
                ['[data-subagent-stored]', String(row.route.target_id || '').trim()]]) {
                const fact = el.querySelector(selector);
                if (!fact) continue;
                fact.hidden = !text;
                const value = fact.querySelector?.('dd');
                if (value) value.textContent = text;
            }
            const meta = rowMeta(row, state, rowErrs);
            const metaEl = el.querySelector('[data-subagent-meta]');
            if (!metaEl) return;
            Object.assign(metaEl, { hidden: !meta.text, textContent: said(meta.text) });
            metaEl.toggleAttribute('data-availability-qualifier', Boolean(meta.qualifier));
            if (meta.tone) metaEl.dataset.tone = meta.tone;
            else delete metaEl.dataset.tone;
        });
        const box = container.querySelector('[data-subagents-validation]');
        if (box) Object.assign(box, { hidden: !shown.length, textContent: said(shown[0] || '') });
        return shown.length;
    }

    function noteSaveAttempt() {
        state.saveAttempted = true;
        state.setting.items.forEach((row) => { row._uiAttempted = true; });
        renderValidation();
        state.signature = availableSubagentsRenderSignature(state);
    }

    function markDirty({ structural = false } = {}) {
        state.dirty = true;
        // Text and fixed choices hold their draft; status keeps the same nodes.
        state.signature = structural ? '' : availableSubagentsRenderSignature(state);
        presses.say(null);  // an edit starts a new subject: the last result goes
        host()?.querySelector?.('[data-editor-discard]')?.removeAttribute('hidden');  // an agent's page says it holds unsaved text
        renderValidation();
        onChange(buildAvailableSubagentsSetting(state.setting));
    }

    // A new row's hidden keys are neutral: a label copied from its source would rot with the route.
    const mintRowKeys = () => ({
        subagent_id: mintStableId('subagent', state.setting.items.map((item) => item.subagent_id)),
        _uiKey: mintStableId('actor_row', state.setting.items.map((item) => item._uiKey)),
    });

    // Settings: one write of the roster. A fresh read, the one entry changed, and the same body
    // again after the last-reviewer question (writeEntry); every write is the checker's
    // transaction, and `edit` changes what no single entry holds (the roster's own switch, the one
    // re-check mark, the copies, who reviews), guarded by what else it reads (`dependencies`). A
    // list never saved is written as shown, without an agent page's unsaved form. The list then
    // shows what the write left, or found already so, and the page what the server holds. What it
    // says is told where it was asked (`tell`), else in the list's or the page's own line (`presses`).
    async function write(id, change, { edit = null, name = '', busy = null, settle = null, tell = null, companions = null, dependencies = [AGENT_COMPUTERS_KEY] } = {}) {
        const doc = getDoc(), choosing = Boolean(settle) && listView;
        const held = busy && doc?.activeElement === busy ? focusSnapshot(host(), doc) || busy : null;  // disabling drops its focus
        const press = presses.begin(busy, tell);
        let outcome, found = null;  // what the read said of a list it found already so; one that is sent is the owner's from then on
        try {
            outcome = await writeEntry(KEY, id, change, { name, ask: page.ctx.ask, companions,
                list: (value) => (parseAvailableSubagentsSetting(value).error ? null : storedRoster(value)),
                shown: () => (page.entry ? JSON.parse(state.loadedFingerprint || 'null') : buildAvailableSubagentsSetting(state.setting)),
                checker: (input) => { found = null; return saveAgentSettings(input, edit ? dependencies : []); },
                edit: edit && ((stored, fresh) => { found = fresh._meta?.available_subagents; return edit(stored, fresh); }) });
        } catch (error) { if (error !== GONE) throw error; outcome = { state: 'changed_elsewhere' }; }
        finally { press.answered(); }  // from here on a redraw shows it as it is stored
        const accepted = landed(outcome) || outcome.code === 'no_changes';
        if (!choosing) { state.html = ''; state.listProjection = null; }  // live switches return to their stored values
        if (accepted) { settle?.(); if (listView) load(outcome.list, rosterFacts(found)); }
        // A choice or a list already drawn from its accepted write is free with this answer, before the next read.
        if (choosing || (listView && accepted)) void page.reload();
        else if (!settle || accepted) await page.reload();  // a failed form Save leaves this exact draft in place
        press.free(accepted || outcome.state === 'unknown');  // turned down, it goes back to what is stored, even where that read failed
        if (held && doc.activeElement === doc.body) { if (held === busy) busy.focus?.(); else restoreFocus(host(), held); }
        press.tell(rosterResult(settle && outcome.state === 'changed_elsewhere'
            ? { state: 'refused', message: tx('Settings changed elsewhere. Your draft is still here.') } : outcome));
        return outcome;
    }

    // An agent page's Save: the form goes into its own entry of the list read afresh. A saved
    // agent keeps the on/off and the marks the server holds (its switches write those); a new one
    // brings its own.
    async function saveEntry(button) {
        const row = current();
        state.saveAttempted = row._uiAttempted = true;
        if (renderValidation()) return;
        const [fresh, next] = [!live(row), canonicalRow(row)];
        const outcome = await write(row.subagent_id, (before) => {
            if (Boolean(before) === fresh) throw GONE;  // removed elsewhere, or its new id was taken: nothing is put back
            if (before) for (const flag of LIVE_FLAGS) { delete next[flag]; if (before[flag] !== undefined) next[flag] = before[flag]; }
            return next;
        }, { busy: button, companions: draftedComputerSettings(row), settle: () => { state.dirty = false; } });
        if (!fresh || !landed(outcome) || state.destroyed) return;
        reveal = row.subagent_id;
        page.ctx.openSettings('agents');
    }

    function bindRows(container) {
        container.querySelectorAll?.('[data-subagent-row]').forEach((rowElement) => {
            if (rowElement.dataset.subagentBound) return;  // a row that is already bound keeps one listener
            rowElement.dataset.subagentBound = '1';
            const row = state.setting.items.find((item) => (item._uiKey || item.subagent_id) === rowElement.dataset.subagentRow);
            if (!row) return;
            const open = () => page.ctx.openSettings(`agents/${row.subagent_id}`);
            rowElement.querySelector('[data-subagent-field="model"]')?.addEventListener('model-chooser:opened', () => scoped.open(row));
            rowElement.querySelector('[data-subagent-field="open"]')?.addEventListener('click', open);
            if (listView && !state.choice.open) rowElement.addEventListener('click', (event) => { if (!event.target.closest?.('button, .ui-switch')) open(); });
            rowElement.querySelector('[data-subagent-field="recommended_use"]')?.addEventListener('input', (event) => {
                row.recommended_use = String(event.target.value || '');
                markDirty();
            });
            // The switch and the Reviewer mark: setup holds each as a draft like every other field
            // (stored only when it is not the default); in Settings a saved agent's is one write of
            // that entry, never of a form.
            for (const [field, base] of [['enabled', true], ['review_eligible', false]]) {
                rowElement.querySelector(`[data-subagent-field="${field}"]`)?.addEventListener('change', (event) => {
                    const on = Boolean(event.target.checked);
                    if (live(row)) return void write(row.subagent_id, { [field]: on }, { busy: event.target });
                    if (on === base) delete row[field];
                    else row[field] = on;
                    if (field === 'review_eligible' && page) scoped.openContexts(row, false);  // read only if the local seat changed
                    return markDirty();
                });
            }
            rowElement.querySelector('[data-subagent-field="rechecks_flags"]')?.addEventListener('change', (event) => {
                const mark = event.target.checked ? row.subagent_id : '';
                void write(row.subagent_id, {}, { busy: event.target, edit: (roster) => markRecheckRow(roster, mark) });
            });
            rowElement.querySelectorAll('details').forEach((details) => {
                const kind = disclosureKind(details);
                if (!kind) return;
                const key = `${rowElement.dataset.subagentRow}:${kind}`;
                details.open = state.openDisclosures.has(key);
                details.addEventListener('toggle', () => {
                    if (details.open) state.openDisclosures.add(key);
                    else state.openDisclosures.delete(key);
                });
            });
            rowElement.querySelector('[data-subagent-field="route"]')?.addEventListener('change', (event) => {
                row.route = changeRouteChoice(row.route, event.target.value);
                if (row.route.kind !== ROUTE_KIND_AGENT_SESSION) delete row.access;
                modelPicked(row);  // the owner's pick of a named model retires the pin, a window draft goes
                scoped.read(row);
                markDirty({ structural: true });
                paint();
            });
            rowElement.querySelector('[data-subagent-field="model"]')?.addEventListener('input', (event) => {
                const contextEdit = editContextModel(row, state, event.target.value);
                if (contextEdit !== null) { if (contextEdit) markDirty(); return; }
                const saved = state.loadedItems.find((item) => item.subagent_id === row.subagent_id);
                const picked = routeCatalogPick(event, row.route.target_id, undefined, saved?.route.target_id);
                if (picked === null) return;
                const previous = encodeRouteChoice(row), showedEngine = agentShowsEngine(row.route);
                row.route.target_id = picked ?? routeTargetFromModel(row.route, event.target.value, undefined, row._uiAnchor ??= row.route.target_id);
                // Its anchor: the route before its first edit, a pick from the list or a route spelled in full; typing never moves it (#3404).
                if (picked || row.route.target_id === event.target.value.trim()) row._uiAnchor = row.route.target_id;
                modelPicked(row);  // the owner's pick of a named model retires the pin, a window draft goes
                const sourceChanged = previous !== encodeRouteChoice(row);
                if (sourceChanged) { delete row.route.credential_profile_id; scoped.read(row); }
                const structural = sourceChanged || showedEngine !== agentShowsEngine(row.route);
                markDirty({ structural });
                if (structural) paint(); else renderValidation(); // keeps the disclosed id current, caret intact
            });
            rowElement.querySelector('[data-subagent-field="model"]')?.addEventListener('change', () => delete row._uiContextModelEdit);
            rowElement.querySelector('[data-subagent-field="account"]')?.addEventListener('change', (event) => {
                const pin = String(event.target.value || '');
                if (pin) row.route.credential_profile_id = pin;
                else delete row.route.credential_profile_id;
                delete row._uiContextModelEdit;
                scoped.read(row);
                markDirty({ structural: true });
                paint();
            });
            bindComputerField(rowElement, row, () => { delete row._uiContextModelEdit; scoped.read(row); markDirty({ structural: true }); paint(); });
            // Processing, Access and Delivery: a plain choice, stored unless it is the default (inherit; Reads the work itself).
            for (const field of ['processing_preference', 'access', 'delivery']) {
                rowElement.querySelector(`[data-subagent-field="${field}"]`)?.addEventListener('change', (event) => {
                    const value = String(event.target.value || '');
                    if (value && value !== 'native') row[field] = value;
                    else delete row[field];
                    markDirty();
                    if (field === 'processing_preference') paint();  // its suggestions' prices follow the tier
                });
            }
            bindReasoningFacets(rowElement, row, state, { markDirty, paint });
            rowElement.querySelector('[data-subagent-duplicate]')?.addEventListener('click', () => {
                if (state.setting.items.length >= MAX_AVAILABLE_SUBAGENTS) return;
                // A copy IS the same engine, so it is born a judged draft: its card names the twin
                // until one engine field changes. The owner made the copy, so it carries no
                // factory or migration origin.
                const { minted_from: _origin, rechecks_flags: _recheck, ...source } = withoutLegacyPin(row, canonicalRow(row));
                const copy = { ...source, ...mintRowKeys(), _uiAttempted: true };
                if (page) { seed = copy; page.ctx.openSettings('agents/new'); return; }  // an unsaved agent's own page
                state.setting.items.splice(state.setting.items.indexOf(row) + 1, 0, copy);
                markDirty({ structural: true });
                paint();
                revealRow(copy._uiKey);
            });
            rowElement.querySelector('[data-subagent-remove]')?.addEventListener('click', async (event) => {
                if (page) {  // Settings asks first (writeEntry), removes at once and returns to the list
                    const beside = [1, -1].map((step) => state.setting.items[state.setting.items.indexOf(row) + step]).find(Boolean);
                    const next = live(row) ? beside || { subagent_id: '+' } : null;
                    if (next && !landed(await write(row.subagent_id, null, { name: agentName(row, state), busy: event.target }))) return;
                    state.dirty = false;
                    reveal = next?.subagent_id || '';  // the caret goes to the agent now in its place, else to Add
                    page.ctx.openSettings('agents');
                    return;
                }
                const index = state.setting.items.indexOf(row);
                if (index >= 0) state.setting.items.splice(index, 1);
                markDirty({ structural: true });
                paint();
                // The caret moves to the entry now in this place, else to Add (DESIGN "List editors").
                const next = state.setting.items[Math.min(index, state.setting.items.length - 1)];
                if (next) revealRow(next._uiKey || next.subagent_id);
                else host()?.querySelector('[data-subagent-add]')?.focus();
            });
        });
        presses.hold(container);  // a switch whose write is still out, drawn anew
    }

    function paint({ discoveryOnly = false } = {}) {
        const container = host();
        if (!container || state.destroyed) return false;
        const nextSignature = availableSubagentsRenderSignature(state);
        if (nextSignature === state.signature || (page && !state.loaded && !state.parseError)) return false;
        state.signature = nextSignature;
        if (!state.loaded && state.baseline === 'generated') {
            container.innerHTML = !state.parseError ? LOADING_AGENTS : `<div class="available-subagents-empty">Could not prepare agent suggestions. Check your access under Accounts, then continue to try again.</div>
                <details class="ui-disclosure"><summary>Details</summary><span data-i18n-authored>${escapeHtml(state.parseError)}</span></details>`;
            return true;
        }
        const focused = focusSnapshot(container, getDoc());
        const errors = validationErrors();
        const diagnostics = diagnosticsText(state.diagnostics);
        const entry = page?.entry ? current() : null, managed = scoped.usesWorkCursor(entry);
        const ordinary = entry && !managed ? state.rowCatalog(entry) : null;
        const readProblem = [state.statusError && !managed
            ? 'Live agent availability could not be read. Saved rows remain unchanged.' : '',
            state.sourceProblem,
            managed ? '' : ordinary ? catalogReadNote(ordinary) : state.modelCatalogNote]
            .filter((said, index, all) => said && all.indexOf(said) === index).join(' ');
        const pool = reviewPoolSummary(state, Boolean(page));
        const intent = editorIntent(state);
        const items = state.setting.items;
        const unloaded = '<div class="available-subagents-empty">The saved configuration could not be loaded, so this editor will not replace it.</div>';
        const selectFilter = (key) => {
            Object.assign(state, { filter: key, signature: '' });
            paint();
            host()?.querySelector(`[data-agents-filter="${state.filter}"]`)?.focus({ preventScroll: true });
        };
        const listProjection = listView ? projectAgentsList(state, {
            readProblem, diagnostics, pool, errors, atLimit: atLimit(state), said, agentName, unloadedHtml: unloaded,
        }) : null;
        const listMarkup = listProjection ? renderAgentsListHtml(listProjection) : '';
        if (listView) {
            if (listMarkup === state.html) return true;  // nothing in view changed (a status tick, the pool read): focus and listeners stay
            if (discoveryOnly && patchAgentsList(container, listProjection, {
                previous: state.listProjection, doc: getDoc(), onSelectFilter: selectFilter, bindNewRows: bindRows,
            })) {
                Object.assign(state, { html: listMarkup, listProjection });
                return true;
            }
        } else if (discoveryOnly && container.querySelector('.agent-page, .available-subagents-toolbar')) {
            // A read-only change patches what it read into the rows that are already drawn:
            // the row, its switch, the open disclosures and the controls around the list stay.
            state.setting.items.forEach((row, index) => {
                const el = container.querySelector(`[data-subagent-row="${row._uiKey || row.subagent_id}"]`);
                if (!el) return;
                const template = getDoc().createElement('template');
                template.innerHTML = availableSubagentRowMarkup(row, state, index);
                const desired = template.content.firstElementChild;
                updateRouteControlOptions(el, desired, (field) => !['context', 'effort'].includes(field.dataset.subagentField));
                patchModelNote(el, desired);
                const identity = el.querySelector('.available-subagent-route-identity-wrap');
                if (identity) identity.innerHTML = headMarkHtml(row, state);
            });
            // An agent's page names its source in the lead: a descriptor that arrived late says it
            // there, and the form below it keeps its own fields and its caret.
            const lead = container.querySelector('.settings-page-lead');
            if (lead && current()) lead.innerHTML = identityPartsHtml(rowIdentity(current(), state).parts);
            const readEl = container.querySelector('[data-subagents-read-problem]');
            if (readEl) Object.assign(readEl, { textContent: readProblem, hidden: !readProblem });
            const diagEl = container.querySelector('[data-subagents-diagnostics]');
            if (diagEl) Object.assign(diagEl, { textContent: diagnostics.join(' · '), hidden: !diagnostics.length });
            renderValidation();
            return true;
        }
        disposeChoosers();
        const scroller = container.closest?.('.settings-page'), top = scroller?.scrollTop;  // Settings scrolls in the level: a redraw keeps the place
        if (page?.entry) {
            const row = current();
            container.innerHTML = !state.loaded ? unloaded : !row ? '<p class="available-subagents-empty">This agent is no longer on the list.</p>'
                : `${agentPageHtml(row, state, items.indexOf(row), live(row))}${renderListFactsHtml({ readProblem, diagnostics: diagnostics.join(' · ') })}`;
            container.querySelector('[data-editor-save]')?.addEventListener('click', (event) => void saveEntry(event.target));
            container.querySelector('[data-editor-discard]')?.addEventListener('click', () => { state.dirty = false; void page.reload(); });
        } else if (page) {
            container.innerHTML = state.html = listMarkup;
            state.listProjection = listProjection;
            container.querySelectorAll('[data-agents-filter]').forEach((button) =>
                button.addEventListener('click', () => selectFilter(button.dataset.agentsFilter)));
        } else {
            container.innerHTML = `
            <div class="available-subagents-toolbar">
                <label class="local-toggle ui-field ui-field-inline" title="Off: new tasks do not delegate to these rows; rows marked Reviewer still review.">
                    <input class="ui-checkbox" type="checkbox" data-subagents-enabled aria-label="Delegation to these subagents" ${state.setting.enabled ? 'checked' : ''} ${state.loaded ? '' : 'disabled'}>
                    Delegation
                </label>
                <span class="available-subagents-count">${state.loaded ? `${items.length}/${MAX_AVAILABLE_SUBAGENTS}` : ''}</span>
                <span class="available-subagents-count" data-review-pool-count>${escapeHtml(pool.count)}</span>
                <span class="settings-inline-status available-subagents-intent" data-subagents-intent data-tone="${intent.tone}" title="${escapeHtml(intent.title)}">${intent.label}</span>
                <span class="ui-hint-host" data-full-hint><button type="button" class="btn btn-default" data-subagent-add ${state.loaded ? '' : 'disabled'}${held(state)}>Add subagent</button></span>
            </div>
            ${renderListAboveHtml({ ...pool, readProblem, diagnostics: diagnostics.join(' · ') })}
            <div class="available-subagents-list">
                ${state.loaded
                    ? items.map((row, index) => availableSubagentRowMarkup(row, state, index)).join('')
                        || '<div class="available-subagents-empty">No subagents configured, so the main model is the one agent. Add one to choose others.</div>'
                    : unloaded}
            </div>
            ${renderListBelowHtml({ ...pool, allowEmpty: state.allowEmptyReviewPool, validation: said(errors[0] || '') })}`;
        }
        container.querySelector('[data-subagents-enabled]')?.addEventListener('change', (event) => {
            state.setting.enabled = Boolean(event.target.checked);
            markDirty();
        });
        container.querySelector('[data-review-pool-allow-empty]')?.addEventListener('change', (event) => {
            state.allowEmptyReviewPool = Boolean(event.target.checked);
            state.signature = availableSubagentsRenderSignature(state);
            renderValidation();
            onChange(buildAvailableSubagentsSetting(state.setting));
        });
        // Only offered IDs still equivalent in both roles in fresh Settings may leave.
        container.querySelector('[data-review-pool-keep-one]')?.addEventListener('click', async (event) => {
            const copiesOf = (roster, computers, preference = state.processingPreference) => new Set(
                reviewPoolCopies(roster, preference, computers, { removable: true })
                    .flatMap((group) => group.copies.map((index) => roster.items[index].subagent_id)));
            const copies = copiesOf(state.setting, state.computers);
            if (!copies.size) return;
            const without = (roster, gone) => ({ ...roster, items: roster.items.filter((row) => !(copies.has(rosterId(row)) && gone.has(rosterId(row)))) });
            if (page) {
                const button = event.target;
                if (await CONFIRMS.removeEntry({ name: copies.size === 1 ? '1 copy' : `${copies.size} copies` }, null, null, page.ctx.ask)) {
                    void write(null, null, { busy: button, dependencies: [AGENT_COMPUTERS_KEY, NEW_SESSIONS_KEY],
                        edit: (roster, fresh) => without(roster, copiesOf(parseAvailableSubagentsSetting(roster).setting, fieldComputers(fresh), '')) });
                }
                return;
            }
            state.setting.items = without(state.setting, copies).items;
            markDirty({ structural: true });
            paint();
        });
        container.querySelector('[data-subagent-add]')?.addEventListener('click', () => {
            if (items.length >= MAX_AVAILABLE_SUBAGENTS) return;
            if (page) { page.ctx.openSettings('agents/new'); return; }
            const row = { recommended_use: '', route: { kind: ROUTE_KIND_API_MODEL, target_id: '' }, ...mintRowKeys() };
            state.setting.items.push(row);
            markDirty({ structural: true });
            paint();
            revealRow(row._uiKey);
        });
        if (scroller) scroller.scrollTop = top;
        bindRows(container);
        reviewers?.bind(container);
        const disposeModels = bindModelChoosers(container), disposeSources = bindSourcePickers(container);
        disposeChoosers = () => { disposeModels(); disposeSources(); };
        bindFullHints(container);
        if (focused) restoreFocus(container, focused);
        renderValidation();
        setResult(container.querySelector('[data-entry-result], [data-editor-result]'), state.result || {});
        const added = listView && reveal ? items.find((row) => row.subagent_id === reveal) : null;
        if (added) { reveal = ''; revealRow(added._uiKey); }
        else if (listView && reveal === '+' && state.loaded && !items.length) { reveal = ''; container.querySelector('[data-subagent-add]')?.focus(); }
        return true;
    }

    // At the limit each held Add and Duplicate carries the one hint (ui_hint.js) in its host, all saying the one fact, inside the box that clips it: the Settings page's scroller, or onboarding's collapse (overflow hidden).
    function bindFullHints(container) {
        disposeHints();
        if (!atLimit(state)) return;
        const said = { text: `The list holds at most ${MAX_AVAILABLE_SUBAGENTS} ${page ? 'agents' : 'subagents'}, including those switched off.`,
            rule: 'Remove one to add another.' };
        for (const host of container.querySelectorAll?.('[data-full-hint]') || []) {
            const hint = createHint(host, { doc: getDoc(), boundary: host.closest?.('.settings-page, .wizard-collapse'), dismissOutside: true });
            hint.say(said);
            host.querySelector('button')?.setAttribute('aria-describedby', hint.el.id);
            for (const type of ['pointerenter', 'focusin', 'click']) host.addEventListener(type, () => hint.show());
            for (const type of ['pointerleave', 'focusout']) host.addEventListener(type, () => hint.hide());
            hints.push(hint);
        }
    }

    // Reveal the new row after the painter restores previous focus.
    function revealRow(uiKey) {
        const row = host()?.querySelector?.(`[data-subagent-row="${uiKey}"]`);
        revealNewRow(row, row?.querySelector?.('[data-subagent-field="recommended_use"], [data-subagent-field="open"], [data-subagent-field="reviews"]'));
    }

    // An agent's page over the list just read: its unsaved form stays (this page's, or the one kept when it was left); a new agent takes keys the list does not hold.
    function openEntry(draft) {
        const items = state.setting.items;
        if (page.entry === 'new') {
            const { subagent_id: _id, _uiKey: _key, ...form } = seed || draft || { recommended_use: '', route: { kind: ROUTE_KIND_API_MODEL, target_id: '' } };
            seed = null;
            items.push({ ...form, ...mintRowKeys() });
            Object.assign(state, { entryId: items.at(-1).subagent_id, unsavedId: items.at(-1).subagent_id, dirty: true });
            return;
        }
        state.entryId = page.entry;
        const at = items.findIndex((row) => row.subagent_id === page.entry);
        if (at < 0 || !draft) return;
        const stored = Object.fromEntries(LIVE_FLAGS.filter((flag) => items[at][flag] !== undefined).map((flag) => [flag, items[at][flag]]));
        const { enabled: _on, review_eligible: _mark, rechecks_flags: _recheck, ...form } = draft;
        items[at] = { ...form, ...stored, _uiKey: items[at]._uiKey };
        state.dirty = true;
    }

    // The roster this editor stands on now: read, or left by a write. `proposed` is a list the server only suggests, none saved.
    function load(value, { source = '', diagnostics = [], automatic = false, proposed = false } = {}) {
        // Invalidate a preview launched for the previous settings document. A late response must never overwrite a freshly loaded configured row.
        state.previewGeneration += 1;
        state.previewSignature = '';
        if (proposed && state.proposed && state.choice?.open && state.loaded) return { loaded: true, error: '' };  // the offer being chosen stays
        const draft = page?.entry && state.dirty ? current() : null;
        const parsed = parseAvailableSubagentsSetting(value);
        const wasLoaded = state.loaded;
        state.loaded = Boolean(parsed.setting);
        state.parseError = parsed.error;
        if (parsed.setting) state.setting = attachUiKeys(parsed.setting, state.setting.items);
        const loadedSetting = parsed.setting ? buildAvailableSubagentsSetting(parsed.setting) : null;
        const loadedFingerprint = loadedSetting ? JSON.stringify(loadedSetting) : '';
        const keepPool = Boolean(state.html && wasLoaded && state.loaded && loadedFingerprint === state.loadedFingerprint);
        Object.assign(state, {
            loadedItems: loadedSetting?.items || [], loadedFingerprint,
            reviewPool: keepPool ? state.reviewPool : null,
            reviewCosts: keepPool ? state.reviewCosts : new Map(),
            allowEmptyReviewPool: false, source: String(source || ''), proposed: proposed === true,
            automatic: automatic === true, diagnostics, dirty: false, saveAttempted: false, signature: '',
        });
        if (page) { state.setting.items.forEach((row) => NAMES.set(row.subagent_id, agentName(row, state))); titleByName(page); }
        if (page?.entry && state.loaded) { openEntry(draft || DRAFTS.get(page.entry)); DRAFTS.delete(page.entry); }  // the form lives in this page now
        paint();
        page?.adopted?.();
        return { loaded: state.loaded, error: state.parseError };
    }

    function adoptPreviewComparison(response) {
        if (!page) {
            state.computers = response?.computers;  // only the assignment map; Settings' engine catalogue is not in setup
            state.processingPreference = String(response?.processing_preference || '');
            if (response?.assignments_if_unchanged) Object.assign(state, { assignmentsRead: response.assignments_if_unchanged, savedPins: legacyPins(response.available_subagents) });  // only a read of the saved roster carries one, with its old pins
        }
    }

    // An answer that brings the very list shown keeps its rows as drawn.
    const sameRows = (setting) => Boolean(setting) && state.loaded && sameSaved(setting, state.setting)
        && setting.items.every((row, index) => row.route.engine === state.setting.items[index].route.engine);

    function applyGeneratedPreview(response) {
        const parsed = parseAvailableSubagentsSetting(response?.available_subagents);
        state.source = String(response?.source || state.source || 'onboarding_default');
        state.diagnostics = response?.diagnostics || [];
        const canApply = generatedPreviewCanReplace({ dirty: state.dirty || state.choice?.open, parsedSetting: parsed.setting });
        const sameAssignment = sameRows(parsed.setting);
        if (canApply) {
            adoptPreviewComparison(response);
            Object.assign(state, { loaded: true, parseError: '', saveAttempted: false, allowEmptyReviewPool: sameAssignment && state.allowEmptyReviewPool });
            if (!sameAssignment) state.setting = attachUiKeys(parsed.setting, state.setting.items);
        } else if (!parsed.setting && !state.loaded) state.parseError = parsed.error;
        state.signature = '';
        paint({ discoveryOnly: state.loaded && (!canApply || sameAssignment) });
        // An adopted roster can price a helper no startup read covered. Read its scope now, reusing what is done or in flight (never one read per row), and never past teardown.
        if (!state.destroyed) scoped.refresh({ list: listView, force: false });
        return { applied: canApply, error: parsed.error };
    }

    function setPreviewFailure(error) {
        const message = String(error?.body?.detail || error?.body?.error || error?.message || error);
        const code = String(error?.body?.code || '').trim();
        state.diagnostics = [`${code ? `${code}: ` : ''}${message}`, ...diagnosticsText(error?.body?.diagnostics)];
        if (!state.loaded) state.parseError = fmt('Available subagents preview failed: {error}', { error: state.diagnostics.join(' · ') });
        state.signature = '';
        paint({ discoveryOnly: state.loaded });
    }

    async function reloadStatus() {
        await boundedStatusRefresh(store, { includeModels: false });
        adoptStatus();
        paint({ discoveryOnly: true });
        // Generated rows are enrichment, never a second unbounded gate on the Settings critical path. The response is generation- and clean-gated.
        void maybeRefreshGeneratedPreview({ force: true });
    }

    async function maybeRefreshGeneratedPreview({ force = false } = {}) {
        if (typeof previewGenerated !== 'function' || state.source !== 'undecided' || state.dirty || state.choice?.open) return false;
        const connected = state.accountsKnown ? [...connectedHarnessIds(state.snapshot)].sort() : [];
        const signature = JSON.stringify([state.accountsKnown, connected]);
        if (!force && signature === state.previewSignature) return false;
        state.previewSignature = signature;
        const generation = ++state.previewGeneration;
        try {
            const response = await previewGenerated({ subscriptionsConnected: state.accountsKnown && connected.length > 0 });
            if (generation !== state.previewGeneration) return false;
            // Retain migration provenance for later clean refreshes; onboarding keeps the endpoint source.
            const result = applyGeneratedPreview({ ...response, source: state.source });
            if (!result.applied) state.previewSignature = '';
            return result.applied;
        } catch (error) {
            if (generation !== state.previewGeneration) return false;
            setPreviewFailure(error);
            return false;
        }
    }

    function adoptCatalog(data) {
        const catalog = mergeModelCatalog(state.modelCatalog || {items: state.apiModels, model_sources: state.modelSources}, data);
        state.modelCatalog = catalog;
        state.apiModels = catalog.items;
        state.modelCatalogNote = catalog.read_state === 'not_read' ? '' : catalogReadNote(catalog);
        state.signature = '';
        paint({discoveryOnly: true});
    }

    // The suggestions' prices are composed words the overlay leaves alone: a language change paints them again.
    const onLanguageChanged = () => { if (!state.destroyed) paint(); };

    function mount({ bindStatus = true } = {}) {
        getWin()?.addEventListener?.('ouro:language-changed', onLanguageChanged);
        getDoc()?.addEventListener?.('harness-maintenance:settled', onMaintenance);
        adoptStatus();
        if (bindStatus && !state.statusDisposer) {
            state.statusDisposer = bindStatusSurface(store, { elementId: hostId, doc: getDoc, win: getWin,
                listener: () => {
                    adoptStatus();
                    paint({ discoveryOnly: true });
                    void maybeRefreshGeneratedPreview();
                } });
        }
        state.signature = '';
        paint();
    }

    function destroy() {
        // An agent page that is left keeps its unsaved form for the next opening; a clean one keeps nothing.
        if (page?.entry) {
            const row = current();
            if (row && state.dirty) { delete row._uiContextModelEdit; DRAFTS.set(page.entry, row); }
            else DRAFTS.delete(page.entry);
        }
        Object.assign(state, { destroyed: true, previewGeneration: state.previewGeneration + 1 });
        disposeCatalogWatch?.();
        scoped.reset();
        getDoc()?.removeEventListener?.('harness-maintenance:settled', onMaintenance);
        getWin()?.removeEventListener?.('ouro:language-changed', onLanguageChanged);
        disposeChoosers();
        disposeHints();
        reviewers?.dispose();
        state.statusDisposer?.(); state.statusDisposer = null;
    }

    function setSourceContext({ settings = {}, providerProfiles = {} } = {}) {
        state.providerProfiles = providerProfiles || {};
        state.connections = apiConnections(settings, state.providerProfiles);
        state.providers = configuredApiProviders(settings, state.providerProfiles);
        paint({ discoveryOnly: true });
    }

    return {
        mount, destroy, load, paint, write, reloadStatus,
        previewStarted() {
            if (state.loaded || !state.parseError) return;
            Object.assign(state, { parseError: '', diagnostics: [], signature: '' });
            paint();
        },
        refreshGeneratedPreview: maybeRefreshGeneratedPreview,
        applyGeneratedPreview,
        applyOwnerPreview(response) {
            const parsed = parseAvailableSubagentsSetting(response?.available_subagents);
            if (!parsed.setting) return { applied: false, error: parsed.error };
            const same = sameRows(parsed.setting), confirmed = state.allowEmptyReviewPool && sameSaved(parsed.setting, state.setting);  // the tick holds for the list it was given for
            adoptPreviewComparison(response);
            if (!same) load(parsed.setting, { source: 'configured_by_owner' });
            Object.assign(state, { allowEmptyReviewPool: confirmed, diagnostics: response?.diagnostics || [] });
            markDirty({ structural: true }); paint({ discoveryOnly: same });
            return { applied: true, error: '' };
        },
        /** Settings: the document just read. A never-saved roster shows the candidate the server proposes. */
        adopt(settings) {
            state.supportsScopes = settings?._meta?.setup_contract?.scopedModelCatalogs === true;
            state.nativeSessionAccountScope = settings?._meta?.setup_contract?.nativeSessionAccountScope;
            state.processingPreference = '';
            state.tickCaption = reviewerTickCaption(settings?.OUROBOROS_RUNTIME_MODE);
            setSourceContext({ settings, providerProfiles: settings?._meta?.setup_contract?.providerProfiles });
            if (page) { state.computers = fieldComputers(settings); if (page.entry) readFieldEngines(state, settings, () => paint({ discoveryOnly: true })); }  // the Engine field and what that engine serves: Settings only
            const loaded = load(availableSubagentsLoadValue(settings), {
                ...rosterFacts(settings?._meta?.available_subagents), proposed: ['', null, undefined].includes(settings?.[KEY]) });
            if (page?.entry && loaded.loaded) scoped.openContexts(current(), false);
            // The saved list on a core without scoped catalogues: its head's rate and mark follow the window's one catalogue read.
            if (loaded.loaded && listView && !hasScopes() && !disposeCatalogWatch) {
                adoptSources(modelCatalog.catalog() || {});
                disposeCatalogWatch = watchModelCatalog(adoptSources);
            }
            return loaded;
        },
        setPreviewFailure, adoptCatalog, adoptSources,
        refreshCatalogs(options) { scoped.refresh({ ...options, list: listView }); },
        resetCatalogs() { scoped.reset(); },
        validate: validationErrors, noteSaveAttempt,
        /** Adopt GET /api/review-pool for the catalog loaded last. */
        setReviewPool(payload) {
            state.reviewPool = payload && typeof payload === 'object' ? payload : null;
            const costs = state.reviewPool?.row_costs || {};
            // A saved row the read did not price (it failed, or the pool has an error) is unknown, never free.
            state.reviewCosts = new Map(state.reviewPool ? state.loadedItems.map((row) => [
                reviewCostKey(row, state.processingPreference), costs[row.subagent_id] || UNKNOWN_COST]) : []);
            paint({ discoveryOnly: true });
        },
        get allowEmptyReviewPool() { return ALLOW_EMPTY_REVIEW_POOL in availableSubagentsSavePayload(state); },
        get setting() { return buildAvailableSubagentsSetting(state.setting); },
        get assignmentsRead() { return state.assignmentsRead; },
        get seats() { return new Map(state.setting.items.map((row) => [row.subagent_id, startSeat(canonicalRow(row), state.computers, state.savedPins?.get(row.subagent_id))])); },  // Setup's Summary: each row's seat as Start saves it
        discardDraft() { Object.assign(state, { dirty: false, signature: '', allowEmptyReviewPool: false }); },  // Reload drops the draft and its confirmation
        get loaded() { return state.loaded; }, get destroyed() { return state.destroyed; },
        get dirty() { return state.dirty; }, get parseError() { return state.parseError; },
        get unsavedChoice() { return Boolean(reviewers?.changed); },
        setProcessingPreference(value) { state.processingPreference = String(value || ''); paint({ discoveryOnly: true }); },
        setSourceContext,
    };
}

const LOADING_AGENTS = '<div class="available-subagents-empty">Loading Available subagents…</div>';
export function availableSubagentsEditorHost(hostId = 'available-subagents-editor') {
    return `<div id="${escapeHtml(hostId)}" class="available-subagents-editor">${LOADING_AGENTS}</div>`;
}

// What the Reviewer tick means under the SAVED Access, one line each (IMPL_SPEC §5): Cyber Pro
// composes freely (review_helpers.cyber_review_authority).
export const REVIEWER_TICK_CAPTIONS = Object.freeze({
    advisory: 'Counts when chosen: for each check Ouroboros asks one, several or all reviewers and writes why; it never skips a check that is owed.',
    cyber_pro: 'Trusted to judge: Ouroboros decides whom to ask, if anyone; reviews inform and never block.',
});
export const reviewerTickCaption = (access) => REVIEWER_TICK_CAPTIONS[String(access || '').trim().toLowerCase() === 'cyber_pro'
    ? 'cyber_pro' : 'advisory'];

export function availableSubagentsLoadValue(settings) {
    const raw = settings?.OUROBOROS_SUBAGENTS;
    if (raw !== undefined && raw !== null && raw !== '') return raw;
    return settings?._meta?.available_subagents?.candidate ?? raw;
}

// What a read says of the roster beside it, as `load` takes it.
const rosterFacts = (meta) => ({ source: String(meta?.source || 'configured'), automatic: meta?.automatic === true, diagnostics: meta?.diagnostics || meta?.diagnostic || [] });

/** Price, last-run and pool facts for the saved catalog; a failed read is said, never guessed. */
export async function readReviewPool() {
    try {
        const resp = await apiFetch('/api/review-pool', { cache: 'no-store' });
        const payload = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(payload.error || `HTTP ${resp.status}`);
        return payload;
    } catch (error) { return { load_error: fmt('Review pool facts could not be read: {error}', { error: error.message || error }) }; }
}

// The last-reviewer question of every roster write, in the owner's words (the server's sentence names a request flag).
CONFIRMS.emptyReviewPool = (row, refused, current, ask) => ask({ title: 'Save without reviewers?', confirmLabel: 'Save without reviewers',
    danger: true, body: 'No agent marked Reviewer would be on, so the main model reviews alone: one model, no second opinion.' });
// Auto ('auto' or the resolved legacy blank) follows Access; older yes/no spellings still read as On/Off.
CODECS.helperMutation = { read(settings, row) {
    const text = String(settings?.[row.keys[0]] ?? '').trim().toLowerCase();
    return !settings ? undefined : /^(1|true|yes|on)$/.test(text) ? 'true' : /^(0|false|no|off)$/.test(text) ? 'false' : '';
} };

let roots = 0;
/**
 * Settings › Agents (settings_pages.js): the list (`agents`), or one agent's page (`agents/<id>`,
 * `agents/new`). It reads when it is opened and whenever the shell says it is shown again; an
 * unsaved form survives each read. A door's `view` is the list's first filter (Permissions'
 * Reviewers: `reviewers`).
 */
function mountAgents(container, { path, view = '', ctx }) {
    const entry = path.split('/')[1] || '', hostId = `agents-root-${++roots}`; titleByName({ entry, ctx });
    const root = `<div id="${hostId}" class="settings-stack agents-root"></div>`;
    container.innerHTML = entry ? root : `<section class="ui-card settings-card">${settingsRow({ ...rowById(KEY), control: { kind: 'switch' } })}</section>
        ${root}
        <section class="ui-card settings-card"><details class="ui-disclosure" data-settings-fold>
            <summary>More: subagent limits and folders</summary>
            <div class="settings-rows" data-agents-fold></div>
        </details></section>`;
    const unbindRechecks = bindRecheckMarks(container);
    const foldRows = container.querySelector('[data-agents-fold]');
    let fold = null;
    const roster = container.querySelector(`[data-setting-row="${KEY}"]`);
    const delegation = roster?.querySelector('[data-setting-control]');
    // The roster's switch says the stored value, or, until a read answers, that it is being read
    // (or could not be): not operable, never "off".
    const paintSwitch = () => {
        if (!delegation || delegation.hasAttribute('aria-busy')) return;  // its own write is still out: it stands as pressed
        const on = editor.loaded && editor.setting.enabled;
        Object.assign(delegation, { checked: on, disabled: !editor.loaded }).setAttribute('aria-checked', String(on));
        setRowMeta(roster.querySelector('[data-setting-meta]'), (!editor.loaded && settingsReadMessage()) || rowById(KEY).meta);
    };
    const adopt = (settings) => {
        syncRecheckState(recheckFromSettings(settings), container);
        editor.adopt(settings);  // the roster's switch with it (page.adopted)
        // The fold's rows are drawn once their values are read: a row the page was opened for takes the focus filled.
        if (foldRows && !fold) foldRows.innerHTML = rowsOf('agents', { fold: true }).map((row) => settingsRow(row)).join('');
        fold = fold || (foldRows ? bindSettingRows(foldRows) : null);
        fold?.paint();
    };
    // Until it has loaded, the page follows every read: one that lands is adopted, the switch says what the others say.
    const follow = () => { if (editor.loaded) return; if (settingsSnapshot()) adopt(settingsSnapshot()); else paintSwitch(); };
    let reading = null, outdated = null, poolAsk = null;
    const read = async () => {
        let settings;
        // A failed read keeps what the page showed (the next showing reads again); with nothing shown yet it says so.
        try { settings = await ctx.readSettings(); } catch { if (!editor.loaded) editor.load(undefined); return; }
        if (editor.destroyed || reading === outdated) return;  // the page was left, or a write landed, while the read was out
        adopt(settings);
        editor.refreshCatalogs({ descriptors: Boolean(entry) });
        const ask = poolAsk = {};  // a reply that a newer list (page.adopted) or a later read overtook is dropped
        void readReviewPool().then((payload) => { if (ask === poolAsk) editor.setReviewPool(payload); });
        void editor.reloadStatus().then(() => accountCatalog?.arm());
    };
    // One read at a time: opening a page and the shell's "shown" for it are one read. A write's read starts after the
    // write: one that was out before it may hold the list as it stood then, and is not adopted.
    const reload = () => (reading ||= read().finally(() => { reading = null; }));
    const reread = () => { outdated = reading; return reading ? reading.then(reload) : reload(); };
    const shown = () => !ctx.state || (ctx.state.activePage === 'settings' && ctx.state.settingsPath === path);
    const editor = createAvailableSubagentsEditor({
        hostId, page: { entry, ctx, reload: reread, shown, filter: view, adopted: () => { poolAsk = null; paintSwitch(); }, release: () => ctx.releaseAside?.(path) },
        previewGenerated: entry ? null : ({ subscriptionsConnected }) => apiClient.previewOnboardingSubagents({ subscriptionsConnected }),
    });
    delegation?.addEventListener('change', async () => {
        const enabled = delegation.checked;
        const tell = (result) => setResult(roster.querySelector('[data-setting-result]'), result || {});
        await editor.write(null, null, { busy: delegation, tell, edit: (stored) => ({ ...stored, enabled }) });
        paintSwitch();  // what is stored, even where nothing was saved and no read came after
    });
    const onShown = (event) => { if (event.detail?.path === path) void reload(); };
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    editor.mount();
    follow();  // the last read at once, else the switch says it is reading; this page's own read follows
    const offRead = paintWithRow(KEY, follow);
    // A sign-in that settles while an agent's form is open renews its model list, as on a role's
    // page. The watch is armed by the form's first account read, so the answer the form opened
    // with is not a change.
    const accountCatalog = watchAccountModelCatalog(() => { if (shown()) editor.refreshCatalogs({ descriptors: Boolean(entry), accounts: true }); });
    void reload();
    return { unsaved: () => editor.unsavedChoice, unmount() {
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        accountCatalog?.dispose();
        offRead(); unbindRechecks(); fold?.dispose(); editor.destroy();
    } };
}

registerSettingsPage('agents', {
    title: (path) => { const id = path.split('/')[1]; return !id ? 'Agents' : id === 'new' ? 'New agent' : NAMES.get(id) || 'Agent'; },
    mount: mountAgents,
});
