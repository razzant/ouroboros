// Neutral route-editor primitives shared by the agents catalog, Models, setup and
// the composer's model list. An agent's row is saved as `api_model` or
// `agent_session`, a pinned account as `credential_profile_id`; the older
// `api_chat` and `profile_id` are only read.

import { accountRows, accountName, accountModelUnsupported } from './claudexor_status_store.js';
import { formatRelativeAge } from './ui_helpers.js';
import { API_PROVIDER_LABELS, META_PART_SEPARATOR, apiRouteParts, harnessPresentation, sourcePresentation } from './harness_presentation.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { fmt, tr, translateString, tx } from './i18n.js';
import { modelChooserHtml, updateModelChooserOptions } from './model_chooser.js';
import { isQwenCloudRow, qwenCloudRefusal } from './qwencloud_preset.js';
import { HOPSCOTCH, isHopscotchRow } from './hopscotch_preset.js';
import { KIMI, isKimiCodeRow, kimiCodeSource, kimiEffortRules, kimiRowPlan } from './kimi_code_preset.js';

export const ROUTE_KIND_API_MODEL = 'api_model';
export const ROUTE_KIND_AGENT_SESSION = 'agent_session';
// Legacy single API choice. Retained as an accepted input spelling; every
// encoder now emits the provider-qualified `api:<provider>` form instead.
export const API_ROUTE_CHOICE = 'api';
export const API_CHOICE_PREFIX = 'api:';
export const DEFAULT_API_PROVIDER = 'openrouter';
export const EFFORT_CHOICES = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'];
export const PROCESSING_PREFERENCE_KEY = 'OUROBOROS_PROCESSING_PREFERENCE';
export const MODEL_PROCESSING_PREFERENCES_KEY = 'OUROBOROS_MODEL_PROCESSING_PREFERENCES';
export const MODEL_ACCOUNTS_KEY = 'OUROBOROS_MODEL_ACCOUNTS';
// The tiers a role or the global setting may hold. Main alone may also hold Ultrafast, asked first (an older version
// cannot read it): its page and its sheet offer it where its route lists it (processing_choice.js).
export const PROCESSING_CHOICES = ['standard', 'fast', 'economy'];
/** Fast, Ultrafast and Flex (`economy`) send another processing tier, which its own endpoint prices: a catalog's row is not that call's price. */
export const tierPriced = (preference) => preference === 'fast' || preference === 'economy' || preference === 'ultrafast';

/** Keep a draft's Fast on the source where it was picked. A new tier pick replaces that draft. */
export function moveDraftFast(row, from, to) {
    if (from === to) return;
    if (row.processing_preference === 'fast') row._uiFastSource = from;
    if (row._uiFastSource !== undefined) row.processing_preference = to && row._uiFastSource === to ? 'fast' : '';
}
export const FAST_RESET_NOTE = 'Fast was reset because the connection changed.';

export function processingLabel(value) {
    return { standard: 'Standard', fast: 'Fast', ultrafast: 'Ultrafast', economy: 'Flex', mixed: 'Mixed', unknown: 'Unknown' }[value] || 'Route default';
}

/** A row's tier as its summary says it. `helper`: an Agents row, whose new helper without a tier of its own takes the
 *  tier of the work that starts it, the global one otherwise (a review seat on it). */
export function processingIntentLabel(value, inherited = '', { helper = false } = {}) {
    if (value) return `${processingLabel(value)} (override)`;
    const global = inherited ? `${processingLabel(inherited)} (from Models)` : 'Route default (inherited)';
    return helper ? `The work's tier, else ${global}` : global;
}

// Claudexor's Claude Code source submits no processing preference, and its explicitly empty list says so (#859).
const NO_TIER_SOURCES = new Set(['claude']);
/** The tiers a model source's descriptor says its engine can send, for every picker: `[]` where it says none past
 *  Standard, null where it says nothing (no list, or another source's empty one). */
export function sourceCeiling(entry) {
    const list = entry?.processingPreferences;
    if (!Array.isArray(list)) return null;
    if (!list.length) return NO_TIER_SOURCES.has(entry.id) ? [] : null;
    const said = list.filter((tier) => typeof tier === 'string');
    return said.length ? said : null;
}

/** `choices`: the tiers to offer as `{ value, label }` (a role's own route decides them, processing_choice.js `tierChoices`). */
export function processingSelectHtml(attrs, selected, { global = false, helper = false, inheritedLabel = '', withheld = false,
    choices = PROCESSING_CHOICES.map((value) => ({ value, label: processingLabel(value) })) } = {}) {
    const emptyLabel = inheritedLabel || (global ? 'Keep route defaults' : helper ? 'The work\'s tier, else route default' : 'Route default');
    return selectHtml(attrs, [{ options: [
        { value: '', label: emptyLabel },
        ...(withheld ? [{ value: 'withheld', label: withheld === 'saved' ? 'Fast · saved' : 'Fast · inactive', disabled: true }] : []),
        ...choices,
    ] }], withheld ? 'withheld' : selected || '');
}

/** A source that sends no tier offers Standard alone. Keep an unlisted choice readable. */
export function processingDetailsHtml(attrs, selected, inherited = '', { helper = false, source = null,
    withheld = false, summary = '', note = '', noteId = '' } = {}) {
    const choices = sourceCeiling(source)?.length !== 0 ? undefined
        : PROCESSING_CHOICES.filter((tier) => tier === 'standard' || (!withheld && tier === selected)).map((tier) => (tier === 'standard'
            ? { value: tier, label: processingLabel(tier) }
            : { value: tier, label: `${processingLabel(tier)} · ${tr('processing.option.unlisted', 'not listed')}`, disabled: true }));
    const title = summary || processingIntentLabel(selected, inherited, { helper });
    return `<details class="model-role-details ui-disclosure" data-processing-details><summary><span>Processing · <span data-processing-summary>${escapeHtml(title)}</span></span></summary>
        <label class="ui-field">Processing ${processingSelectHtml(attrs, selected, { helper, choices, withheld })}</label>
        ${note ? `<div class="ui-field-help" id="${escapeHtml(noteId)}" data-agent-processing-note data-i18n-fmt="agent processing" role="status">${escapeHtml(note)}</div>` : ''}
        <div class="ui-field-help">An explicit native service choice takes precedence.${helper
            ? ' Without its own tier, an agent uses the work’s tier where it applies. Reviewers use the route default.' : ''}</div></details>`;
}

/** Display only an existing execution receipt, keeping requested and observed separate. */
export function processingExecutionText(processing) {
    if (!processing || !('observed' in processing)) return '';
    const parts = [processing.observed === 'unknown' ? 'Applied processing not reported'
        : `Applied processing: ${processingLabel(processing.observed)}`];
    if (processing.requested) parts.push(`requested ${processingLabel(processing.requested)}`);
    if (processing.submittedNative) parts.push(`submitted service ${processing.submittedNative}`);
    if (processing.reason) parts.push(String(processing.reason));
    return parts.join(' · ');
}

export function parseModelSource(value) {
    const raw = String(value || '').trim();
    const parts = apiRouteParts(raw);
    if (parts.kind === 'claudexor' && parts.valid) {
        const split = parts.model.indexOf('=');
        // Match provider_models.parse_claudexor_model for the editor's identity, not the stored route spelling.
        const source = (split < 0 ? parts.model : parts.model.slice(0, split)).trim();
        const engine = parts.named && parts.connection !== 'default' ? parts.connection : '';
        return { source: `${engine ? `remote:${engine}` : 'subscription'}:${source}`, model: split < 0 ? '' : parts.model.slice(split + 1).trim() };
    }
    // A source is a provider kind, or `kind@name` for a key added under Accounts; `kind@default`
    // is the built-in key's long spelling (provider_models.parse_model_route canonicalizes it too).
    // A head that names no known kind is NOT a connection: the runtime reads the whole spelling as one opaque
    // OpenRouter id (the shared grammar apiRouteParts), so `vendor::family/model` is OpenRouter's model and
    // never a `vendor` key. A known kind stays its own lane; a head the resolver refuses (a malformed key or
    // engine name) says `valid: false` and keeps its exact spelling through composeModelSource, so the editor never
    // rewrites a stored route.
    const { kind, connection: name, named, model, valid, opaque } = parts;
    const refused = valid ? {} : { valid: false };
    if (opaque || kind === 'claudexor') return { source: DEFAULT_API_PROVIDER, model: raw, ...refused };
    return { source: named && !(valid && name === 'default') ? `${kind}@${name}` : kind, model, ...refused };
}

/** A subscription's source, on this computer's engine or a named one (parseModelSource): no key pays for its calls. */
export const isSubscriptionSource = (source) => /^(?:subscription|remote):/.test(source);

/** A UI-only binding for a selected subscription source before its Model is entered. */
export function subscriptionDraftBinding(source) {
    if (!isSubscriptionSource(source)) return null;
    const [lane, id, remoteSource] = source.split(':');
    return { model: lane === 'remote' ? `claudexor@${id}::${remoteSource}=` : `claudexor::${id}=`, use_local: false };
}

/**
 * A catalog entry's exact identity: the `provider_id` and opaque `id` the catalog states (the wire shape of
 * `gateway/models._build_model_catalog_entry`), else the legacy value read by the route grammar. The explicit pair
 * is authoritative: a legacy OpenRouter row can list an opaque id containing `::` bare, where reparsing would name
 * another connection's model. A subscription's entry names its source, not the engine; the local lane's entry
 * names the local lane, never a provider.
 */
export function catalogEntryIdentity(entry) {
    const provider = String(entry?.provider_id || '').trim();
    const id = String(entry?.id || '').trim();
    if (provider && id) {
        if (provider === 'claudexor') return { source: `subscription:${String(entry?.source_id || '').trim()}`, model: id };
        return { source: provider.endsWith('@default') ? provider.slice(0, -'@default'.length) : provider, model: id };
    }
    return parseModelSource(typeof entry === 'string' ? entry : String(entry?.value || entry?.id || ''));
}

export function composeModelSource(source, model, anchor = null) {
    const value = String(model || '').trim();
    if (!value) return '';
    if (value.includes('::') && anchor === null && !isSubscriptionSource(source)) return value;
    // An opaque head, or one the id already carried on this source, belongs to the model (#3404).
    // A different known head names an explicit route. Even OpenRouter needs a prefix to keep such an id.
    if (value.includes('::') && !apiRouteParts(value).opaque) {
        const own = parseModelSource(anchor);
        if (own.source !== source || !own.model.startsWith(value.slice(0, value.indexOf('::') + 2))) return value;
        if (source === DEFAULT_API_PROVIDER) return `${source}::${value}`;
    }
    if (source.startsWith('subscription:')) return `claudexor::${source.slice(13)}=${value}`;
    if (source.startsWith('remote:')) {
        const [, engine, harness] = source.split(':');
        return `claudexor@${engine}::${harness}=${value}`;
    }
    return source === 'openrouter' ? value : `${source}::${value}`;
}

/** Explicit file paths in a local-model draft, independent of the browser's OS (the host checks existence). */
export const isLocalFilesystemSource = (value) => /^(?:[/~]|\\|[a-z]:[/\\]|\.\.?[/\\])/i.test(String(value || '').trim());

// Owner-facing order of the direct API providers. OpenRouter first because an
// unprefixed model id routes through it; the rest follow the settings order.
export const API_PROVIDER_ORDER = ['openrouter', 'openai', 'anthropic', 'deepseek',
    'zai', 'minimax', 'aimlapi', 'cloudru', 'gigachat', 'openai-compatible'];


// Credential shapes that make a provider usable, mirroring the runtime's
// PROVIDER_CREDENTIAL_GROUPS: any ONE group whose every key is present counts.
// Only the fields the transport cannot start without are listed here; optional
// region/scope/base-url companions are not evidence of a missing key. The
// compatible endpoint is `compatible_endpoint_configured`: its own address (key
// optional), or the legacy address with the OpenAI key it travels with.
const API_PROVIDER_CREDENTIALS = {
    openrouter: [['OPENROUTER_API_KEY']],
    openai: [['OPENAI_API_KEY']],
    anthropic: [['ANTHROPIC_API_KEY']],
    deepseek: [['DEEPSEEK_API_KEY']],
    zai: [['ZAI_API_KEY']],
    minimax: [['MINIMAX_API_KEY']],
    aimlapi: [['AIMLAPI_API_KEY']],
    cloudru: [['CLOUDRU_FOUNDATION_MODELS_API_KEY']],
    gigachat: [['GIGACHAT_CREDENTIALS'], ['GIGACHAT_USER', 'GIGACHAT_PASSWORD']],
    'openai-compatible': [['OPENAI_COMPATIBLE_BASE_URL'], ['OPENAI_BASE_URL', 'OPENAI_API_KEY']],
};

/**
 * The built-in compatible connection's one pair, the twin of `provider_models.compatible_endpoint`:
 * the dedicated address with its own key (blank = no auth), else the legacy `OPENAI_BASE_URL` with
 * `OPENAI_API_KEY`. Neither pair borrows the other's key. `legacy` says which pair a draft reaches and
 * `apiKeySetting` the setting its key is read from, which discovery names for a kept (masked) key.
 * @returns {{baseUrl: string, apiKey: string, apiKeySetting: string, legacy: boolean}}
 */
export function compatibleEndpoint(settings = {}) {
    const value = (key) => String(settings?.[key] ?? '').trim();
    const legacy = !value('OPENAI_COMPATIBLE_BASE_URL');
    const [url, key] = legacy ? ['OPENAI_BASE_URL', 'OPENAI_API_KEY'] : ['OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_COMPATIBLE_API_KEY'];
    return { baseUrl: value(url), apiKey: value(key), apiKeySetting: key, legacy };
}

/** Every settings key that can make an API provider selectable. */
export const API_PROVIDER_CREDENTIAL_KEYS = [...new Set(
    API_PROVIDER_ORDER.flatMap((id) => API_PROVIDER_CREDENTIALS[id].flat()),
)];

/** A source id is a provider kind, or `kind@name` for a key added under Accounts. */
export function connectionParts(id) {
    const raw = String(id || '');
    const at = raw.indexOf('@');
    return at < 0 ? { kind: raw, name: '' } : { kind: raw.slice(0, at), name: raw.slice(at + 1) };
}

/** A known connection's own label, else the provider's name (and an added key's stored name). */
export function apiProviderLabel(id, providerProfiles = {}, connections = []) {
    const key = String(id || '');
    const listed = (connections || []).find((entry) => entry?.id === key)?.label;
    if (listed) return String(listed);
    const { kind, name } = connectionParts(key);
    const base = String(providerProfiles?.[kind]?.label || API_PROVIDER_LABELS[kind] || kind);
    return name ? `${base} · ${name}` : base;
}

/** `apiProviderLabel` without what pays, for a line that says it itself (the model list's facts): a Kimi key's label
 *  ends with its plan's payment words (`apiConnections`), which such a line must not say twice. */
export function apiBareLabel(id, providerProfiles = {}, connections = []) {
    const bare = (connections || []).find((entry) => entry?.id === String(id || ''))?.bareLabel;
    return bare ? String(bare) : apiProviderLabel(id, providerProfiles, connections);
}

/** The preset of a key with one fixed address (a Kimi plan or Hopscotch), by its profile; null for any other key. */
export const fixedKeyPreset = (row) => kimiRowPlan(row) || (isHopscotchRow(row) ? HOPSCOTCH : null);

/** Whether a saved row can serve, as provider_connections.py judges it: a profile this build does not know never does. */
export function namedConnectionConfigured(row) {
    const preset = fixedKeyPreset(row);
    if (preset) return row.base_url?.trim() === preset.baseUrl && Boolean(row.api_key?.trim());
    if (row.kind === 'openai-compatible') return isQwenCloudRow(row) ? !qwenCloudRefusal({ baseUrl: row.base_url, apiKey: row.api_key })
        : !String(row.profile ?? '').trim() && Boolean(row.base_url?.trim());
    if (row.kind === 'gigachat') return Boolean(row.credentials?.trim() || (row.user?.trim() && row.password?.trim()));
    return Boolean(row.api_key?.trim());
}

/**
 * Every API connection the settings document names, in owner-facing order: each provider's
 * built-in key, then the keys added under Accounts (`_meta.connections`; `id` is the source the
 * editor stores, `display` its label). A draft without that list (the first-run wizard's flat
 * keys) names the built-in connections from the stored credential fields; a masked placeholder
 * such as `***set***` is a stored credential, an absent or blank value is not.
 * @returns {Array<{id:string, kind:string, name:string, label:string, builtin:boolean,
 *   enabled:boolean, configured:boolean, source:string}>} `source`: where the credential comes from
 *   (`settings`, `environment`, `none`; '' when the document does not say). A Kimi key's `label` ends with what pays;
 *   its `bareLabel` is the same label without it.
 */
export function apiConnections(settings = {}, providerProfiles = {}) {
    const listed = settings?._meta?.connections;
    const rows = connectionRows(settings?.OUROBOROS_CONNECTIONS);
    if (Array.isArray(listed)) {
        return listed.filter((entry) => entry && entry.id).map((entry) => {
            const id = String(entry.id);
            const name = String(entry.name || '');
            const kind = String(entry.kind || connectionParts(id).kind);
            const stored = rows.find((row) => row?.kind === kind && row.name === (name || 'default'));
            // On a confirmed switch the Settings cache can have the new array before read-back refreshes its metadata.
            const enabled = typeof stored?.enabled === 'boolean' ? stored.enabled
                : !name && Array.isArray(settings.OUROBOROS_CONNECTIONS) && !stored ? true : entry.enabled !== false;
            return { id, kind, name, builtin: entry.builtin === true || !name, enabled,
                configured: entry.configured === true, source: String(entry.source || ''),
                ...(entry.refusal_episode && typeof entry.refusal_episode === 'object' ? { refusal_episode: entry.refusal_episode } : {}),
                ...profiledKey(name ? stored : null, providerProfiles, String(entry.display || '') || apiProviderLabel(id, providerProfiles)) };
        });
    }
    const present = (key) => String(settings?.[key] ?? '').trim() !== '';
    return API_PROVIDER_ORDER.flatMap((id) => [{ id, kind: id, name: '', builtin: true,
        enabled: !rows.some((row) => row?.kind === id && row.name === 'default' && row.enabled === false),
        configured: API_PROVIDER_CREDENTIALS[id].some((group) => group.every(present)), source: '',
        label: apiProviderLabel(id, providerProfiles) }, ...rows.filter((row) => row?.kind === id && row.name && row.name !== 'default')
        .map((row) => ({ id: `${id}@${row.name}`, kind: id, name: row.name, builtin: false,
            enabled: row.enabled !== false, configured: namedConnectionConfigured(row), source: '',
            ...profiledKey(row, providerProfiles, `${apiProviderLabel(id, providerProfiles)} · ${row.label || row.name}`) }))]);
}

// A Kimi key carries its plan and the setup contract's effort rules. `label` ends with what pays; `bareLabel` leaves
// that fact to the model list. `choiceLabel` leads with the plan so the compact Source control can clip the name last.
// Lead with Hopscotch in that control too, eliding the lead only for the exact default label.
function profiledKey(row, providerProfiles, label) {
    const plan = kimiRowPlan(row), effort = plan && kimiEffortRules(providerProfiles, plan.profile);
    if (plan) return { profile: plan.profile, ...(effort ? { effort } : {}), label: `${label} · ${plan.pay}`, bareLabel: label,
        choiceLabel: `${KIMI.title} ${plan.plan} · ${row.label || row.name}` };
    if (!isHopscotchRow(row)) return { label };
    const own = String(row.label ?? '').trim() || row.name;
    return { profile: HOPSCOTCH.profile, label, choiceLabel: own === HOPSCOTCH.title ? own : `${HOPSCOTCH.title} · ${own}` };
}

/** The rows of `OUROBOROS_CONNECTIONS`: its list, or that list's JSON text; [] for anything else. A profiled
 *  key's kind and name are read without surrounding blanks, as provider_connections.find_row / connection_routes read
 *  them, so its id here is the server's (`_meta.connections`); every other row is as saved. */
export function connectionRows(value) {
    let rows = value;
    if (typeof rows === 'string') {
        try { rows = JSON.parse(rows.trim() || '[]'); } catch { rows = []; }
    }
    return (Array.isArray(rows) ? rows : []).filter((row) => row && typeof row === 'object' && !Array.isArray(row))
        .map((row) => (isQwenCloudRow(row) || fixedKeyPreset(row)
            ? { ...row, kind: String(row.kind).trim(), name: String(row.name ?? '').trim() } : row));
}

export function modelKeyCounts(settings) {
    const rows = settings?._meta?.connections;
    if (!Array.isArray(rows)) return null;
    // Keep the count of configured rows even when one lacks an address; only a mapped row names a profile.
    const membership = apiConnections(settings).filter((row) => row.configured && isKimiCodeRow(row)).length;
    return { api: rows.filter((row) => row?.configured).length - membership, membership };
}

/** The sources the owner can send to: one per enabled connection that holds its credential. */
export function configuredApiProviders(settings = {}, providerProfiles = {}) {
    return apiConnections(settings, providerProfiles)
        .filter((connection) => connection.enabled && connection.configured)
        .map(({ id, label }) => ({ id, label }));
}

/**
 * The setup wizard's `profile` defaults (`modelDefaults[profile]`, slot → model) on the key a proposal names in the
 * draft `settings`, by the server's rule (provider_models.proposal_connection, server_runtime._proposal_connection;
 * #2969): the built-in key when it serves or no key of that provider does, else the only named one, else the named
 * key `main` already runs on. Before that choice they keep the shipped spelling, and `choice` lists the keys a Main
 * still on it waits for (Settings' `main_connection_choice`). The defaults are those of the key a proposal lands on:
 * `profileOf(kind, name)` names the profile its own choice selects (an OpenAI key on Responses), as
 * provider_connections.direct_provider_defaults does on the server; '' keeps the kind's own.
 */
export function connectionDefaults(modelDefaults, profile, settings = {}, providerProfiles = {}, main = '', profileOf = () => '') {
    const keys = configuredApiProviders(settings, providerProfiles).map(({ id }) => id)
        .filter((id) => connectionParts(id).kind === profile);
    const names = keys.map((id) => connectionParts(id).name);
    const own = parseModelSource(main).source;
    const name = !names.length || names.includes('') ? '' : names.length === 1 ? names[0]
        : keys.includes(own) ? connectionParts(own).name : null;
    // Each entry of a list spelled on that key, as provider_models.route_on_connection spells one route.
    const onKey = (value) => String(value || '').split(',').map((entry) => entry.trim()).filter(Boolean).map((entry) => {
        const { source, model } = parseModelSource(entry);
        return name && source === profile ? `${profile}@${name}::${model}` : entry;
    }).join(', ');
    const keyProfile = name === null ? '' : profileOf(profile, name);
    const defaults = (keyProfile && modelDefaults[keyProfile]) || modelDefaults[profile] || modelDefaults.openrouter || {};
    return { defaults: Object.fromEntries(Object.entries(defaults).map(([slot, value]) => [slot, onKey(value)])),
        choice: name === null && own === profile ? keys : [] };
}

/** The setup contract's profile of a draft's access (settings_setup_contract.derive_provider_profile): OpenRouter, then
 *  a compatible endpoint, several direct kinds, the one direct kind, a local model alone, else OpenRouter's shipped
 *  defaults. Its defaults are what `connectionDefaults` places. A profiled key counts only when
 *  no other key serves, as provider_models.exclusive_direct_kind counts it, so a direct provider keeps its defaults. */
export function setupProviderProfile(settings = {}, providerProfiles = {}, hasLocalModel = false) {
    const profiled = new Set(connectionRows(settings?.OUROBOROS_CONNECTIONS).filter((row) => isQwenCloudRow(row) || fixedKeyPreset(row))
        .map((row) => `openai-compatible@${row.name}`));
    const served = configuredApiProviders(settings, providerProfiles).map((entry) => entry.id);
    const counted = served.filter((id) => !profiled.has(id));
    const kinds = [...new Set((counted.length ? counted : served).map((id) => id.split('@')[0]))];
    if (kinds.includes('openrouter')) return 'openrouter';
    if (kinds.includes('openai-compatible')) return 'openai-compatible';
    if (kinds.length > 1) return 'direct-multi';
    return kinds[0] || (hasLocalModel ? 'local' : 'openrouter');
}

/**
 * What an unauthored Light and Fallback take on a subscription Main, this computer's or a named engine's, or a Kimi Code
 * key's (`connections` name it by profile; server_runtime.subscription_slot_defaults): no paid service role. Light follows Main unless it already runs on Main's
 * own source (a subscription preset's catalog Light, as gateway/onboarding._offered_models keeps it); Fallback stays
 * empty, or takes the local lane's one label when its box is ticked (model_slots.local_lane_label). null when Main is
 * empty, runs on the local runtime or on another key: those keep the key's defaults.
 */
export function subscriptionSlotDefaults(main, light = '', { localMain = false, localFallback = false, connections = [] } = {}) {
    const route = String(main || '').trim(), { source } = parseModelSource(route);
    if (!route || localMain || !(isSubscriptionSource(source) || kimiCodeSource(source, connections))) return null;
    return { light: parseModelSource(light).source === source ? light : '',
        fallback: localFallback ? (route.endsWith(' (local)') ? route : `${route} (local)`) : '' };
}

/** Why a saved API source is not offered: its key is turned off, was removed, or holds no credential. */
export function unavailableConnectionState(id, connections = []) {
    const known = (connections || []).find((entry) => entry?.id === id);
    if (known) return known.enabled === false ? 'off' : 'no key';
    return connectionParts(id).name ? 'removed' : 'no key';
}

/** What a route whose key cannot send says, on a role's page, the Models list and the home. */
export const KEY_PROBLEM_WORDS = Object.freeze({ off: 'This key is turned off in Accounts; nothing is sent through it.',
    removed: 'This key was removed in Accounts; nothing is sent through it.', 'no key': 'This source has no key in Accounts.' });

/** The same fact where the key is not beside it (the Models list): the key named, then why it cannot send. */
export function keyProblemLine(problem, label) {
    return { off: `${label} is turned off in Accounts; nothing is sent through it.`,
        removed: `${label} was removed in Accounts; nothing is sent through it.`, 'no key': `${label} has no key in Accounts.` }[problem] || '';
}

/** Why a saved route's API key cannot send now (`unavailableConnectionState`), or '' when it can or the route is
 *  empty, a subscription's or a remote engine's (no key: that engine answers for itself). A local route is the
 *  caller's to skip. */
export function routeKeyProblem(value, settings = {}, providerProfiles = {}) {
    const raw = String(value || '').trim();
    const { source } = raw ? parseModelSource(raw) : { source: '' };
    if (!source || source.startsWith('subscription:') || source.startsWith('remote:')) return '';
    if (configuredApiProviders(settings, providerProfiles).some((provider) => provider.id === source)) return '';
    return unavailableConnectionState(source, apiConnections(settings, providerProfiles));
}

const REFERENCE_ROLE_LABELS = Object.freeze({
    OUROBOROS_MODEL: 'Main', OUROBOROS_MAIN_CHAT_MODEL: 'Main chat', OUROBOROS_MODEL_LIGHT: 'Light',
    OUROBOROS_MODEL_SAFETY: 'Safety Supervisor', OUROBOROS_MODEL_SAFETY_RECHECK: 'Second check',
    OUROBOROS_MODEL_VISION: 'Vision', OUROBOROS_MODEL_CONSCIOUSNESS: 'Consciousness',
    OUROBOROS_MODEL_FALLBACKS: 'Fallback', OUROBOROS_MODEL_FALLBACK: 'Fallback', OUROBOROS_WEBSEARCH_MODEL: 'Web search',
    OUROBOROS_MODEL_DEEP_SELF_REVIEW: 'Deep review', OUROBOROS_SUBAGENTS: 'Agents',
});

/** The rows a save's answer names as still pointing at a key that cannot send (`connection_references`). */
export function connectionReferencesText(references, connections = []) {
    const named = (Array.isArray(references) ? references : []).map((reference) => {
        if (typeof reference === 'string') return reference.trim();
        if (!reference || typeof reference !== 'object') return '';
        const setting = String(reference.setting || '').trim();
        const role = tx(String(reference.label || REFERENCE_ROLE_LABELS[setting] || setting).trim());
        const entry = String(reference.entry || '').trim();
        const where = !entry ? role : setting === 'OUROBOROS_SUBAGENTS' ? `${role} · ${entry}` : `${role} ${entry}`;
        const route = String(reference.route || '').trim();
        const { source } = route ? parseModelSource(route) : { source: '' };
        const id = source && !source.startsWith('subscription:') ? source : String(reference.connection || '').trim();
        return [where, id ? `(${apiProviderLabel(id, {}, connections)})` : ''].filter(Boolean).join(' ');
    }).filter(Boolean);
    return named.length ? fmt('Still naming a key that was removed or turned off, so they cannot send: {roles}', { roles: named.join(', ') }) : '';
}

/** An account belongs to a session or a managed API route, never to the exact local lane. */
export function routeSupportsAccount(route, fields = routeModelFields(route)) {
    return route?.kind === ROUTE_KIND_AGENT_SESSION
        || (['api_model', 'api_chat'].includes(route?.kind) && fields.subscription && !fields.local);
}

/** The value of the unselectable line that says a remote roster is not known (never a pin). */
export const REMOTE_ROSTER_UNKNOWN = '__remote_roster_unknown__';

export const engineModelSources = (engine) => engine?.state === 'connected' && Array.isArray(engine.sources) ? engine.sources : null;
const remoteAccountRows = (entry, harness) => entry?.state === 'connected' && entry.accounts_state === 'ok'
    ? (entry.accounts || []).filter((account) => !harness || account.harness_id === harness) : null;

/**
 * A remote engine's own accounts as pin options for one harness (``/api/engine-connections/<name>/catalog``):
 * automatic rotation first, then that engine's rows with their disabled / not-verified facts, the saved pin kept and
 * named when the roster lacks it, and, while the roster is unread or the engine not connected, one disabled line
 * that says so. This computer's accounts are never offered for another host's engine. `modelSource`: the pins of a
 * model: only the named credential harness can offer them; an engine that names no credential kind rules none out.
 */
export function remoteProfileOptions(remoteEngines, engine, harness, savedPin, { labelled = true, modelSource = false } = {}) {
    const entry = (remoteEngines || []).find((item) => item?.name === engine);
    const where = entry?.label || engine;
    const say = (value, words, names = {}) => namedOption(value, `${labelled ? '' : 'Account: '}${words}`, { engine: where, ...names });
    const options = [say('', 'automatic on {engine}')];
    const unbound = modelSource && !harness;
    const roster = unbound ? null : remoteAccountRows(entry, harness);
    for (const account of roster || []) {
        const refused = modelSource && !kindServesModels(account.credential_kind);
        if (refused && account.profile_id !== savedPin) continue;
        // Google's refusal of the account where that engine runs (#793) is its one fact; the pin choice stays the owner's.
        const facts = refused ? [PIN_REFUSED] : [account.enabled === false ? 'disabled' : '', account.location_refused === true ? 'unavailable in that location'
            : account.verification && account.verification !== 'passed' ? 'not verified' : ''].filter(Boolean);
        const name = account.label && account.label !== account.profile_id ? `${account.label} · ${account.profile_id}` : account.profile_id;
        options.push(say(account.profile_id, `{account}${facts.length ? ` (${facts.join(', ')})` : ''}`, { account: name }));
    }
    if (savedPin && !options.some((option) => option.value === savedPin)) {
        options.push(say(savedPin, `{account} · ${roster ? 'not on {engine}' : 'not checked'}`, { account: savedPin }));
    }
    if (!roster && !unbound) {
        options.push({ ...namedOption(REMOTE_ROSTER_UNKNOWN, entry?.accounts_state === 'unread' ? 'Accounts on {engine} could not be read ({code})'
            : 'Accounts on {engine}: check it in Settings › Claudexor engines', { engine: where, code: entry?.accounts_code || 'engine' }), disabled: true });
    }
    return options;
}

/** That engine's own accounts of one harness as the pin rules read them (`profileEntry`); none while they are unread. */
export const remoteProfiles = (remoteEngines, engine, harness) => (!harness ? [] : remoteAccountRows((remoteEngines || [])
    .find((item) => item?.name === engine), harness) || [])
    .map((account) => ({ id: account.profile_id, enabled: account.enabled, name: account.label, credentialKind: account.credential_kind }));

/**
 * Source ids are opaque; only the model-sources envelope names their credential owner.
 * `modelSources` names subscription sources, the options object names API providers.
 * @param {object} route
 * @param {Array<{id:string,label?:string,credentialHarness?:string}>} [modelSources]
 * @param {{providerProfiles?: object, connections?: Array}} [options] setup-contract provider
 *   profiles and `apiConnections()` output, for labels
 * @returns {{source:string, sourceLabel:string, subscription:boolean, model:string,
 *   harness:string, provider:string, providerLabel:string}} `model` is always the model
 *   part alone: the `openai::`/`claudexor::<source>=` prefix lives in `provider`/`source`.
 */
export function routeModelFields(route, modelSources = [], { providerProfiles = {}, connections = [] } = {}) {
    if (route?.kind === ROUTE_KIND_AGENT_SESSION) {
        return { ...splitSessionTarget(route.target_id), subscription: false,
            provider: '', providerLabel: '' };
    }
    const parsed = parseModelSource(route?.target_id);
    // The runtime checks the exact suffix before the route head (provider_models.parse_model_route).
    const local = String(route?.target_id || '').trim().endsWith(' (local)');
    if (parsed.source.startsWith('remote:')) {  // a target written with a named engine's head
        const [, engine, source] = parsed.source.split(':');
        return { source, sourceLabel: source, subscription: true, remote: true, engine, model: parsed.model, local,
            provider: '', providerLabel: '', harness: '' };
    }
    const subscription = parsed.source.startsWith('subscription:');
    const source = subscription ? parsed.source.slice(13) : '';
    const descriptor = modelSources.find((entry) => entry.id === source);
    const provider = subscription ? '' : (parsed.source || DEFAULT_API_PROVIDER);
    return { source, sourceLabel: descriptor?.label || source, subscription,
        model: parsed.model, local,
        provider, providerLabel: provider ? apiProviderLabel(provider, providerProfiles, connections) : '',
        harness: subscription ? String(descriptor?.credentialHarness || '') : '' };
}

function catalogTarget(current, source, model, selectionValue, saved) {
    const { source: pickedSource, model: pickedModel, valid } = parseModelSource(selectionValue);
    if (valid === false || pickedSource !== source || pickedModel !== model) return current;
    // Filtering changes the editable draft, not the spelling of the route we loaded.
    const matches = (value) => {
        const before = parseModelSource(value);
        return before.valid !== false && before.source === source && before.model === model;
    };
    return matches(saved) ? saved : matches(current) ? current : selectionValue;
}

/** Catalog input: undefined for typing; null for a stale or unchanged pick, restoring the field's native text. */
export function routeCatalogPick(event, current, source = parseModelSource(current).source, saved) {
    const selection = event.detail?.selectionValue;
    if (!selection) return undefined;
    const target = catalogTarget(current, source, event.target.value, selection, saved);
    if (target !== current) return target;
    event.target.value = parseModelSource(current).model;
    return null;
}

/** The editor composes the stored spelling for manual input, including explicitly typed routes. `anchor`: the route
 *  the row holds (composeModelSource) where its editor keeps one; else the draft itself. */
export function routeTargetFromModel(route, model, selectionValue, anchor = route?.target_id) {
    if (route?.kind === ROUTE_KIND_AGENT_SESSION) {
        return composeSessionTarget(splitSessionTarget(route.target_id).harness, model);
    }
    const { source, subscription, provider, remote, engine } = routeModelFields(route);
    const modelSource = remote ? `remote:${engine}:${source}` : subscription ? `subscription:${source}` : provider;
    if (selectionValue) return catalogTarget(route.target_id, modelSource, model, selectionValue);
    if (remote) return composeModelSource(modelSource, model, anchor) || `claudexor@${engine}::${source}=`;
    if (subscription) {
        return composeModelSource(`subscription:${source}`, model, anchor) || `claudexor::${source}=`;
    }
    return composeModelSource(provider, model) || emptyApiTarget(provider);
}

/** The transient draft of an API route whose model is still empty. */
function emptyApiTarget(provider) {
    return !provider || provider === DEFAULT_API_PROVIDER ? '' : `${provider}::`;
}

/** A source change clears only source-bound fields, never the caller's delivery kind. */
export function changeRouteChoice(route, choice, { apiKind = ROUTE_KIND_API_MODEL } = {}) {
    if (encodeRouteChoice({ route }) === choice) return { ...route };
    const decoded = decodeRouteChoice(choice, { apiKind });
    if (decoded.engine) return { kind: decoded.kind, target_id: `claudexor@${decoded.engine}::${decoded.source}=` };
    return { kind: decoded.kind, target_id: decoded.harness || (decoded.source
        ? `claudexor::${decoded.source}=` : emptyApiTarget(decoded.provider)) };
}

/** Catalog values are provider-tagged the same way routes are; scope to this route's own. */
function routeCatalogItems(route, items = []) {
    const fields = routeModelFields(route);
    const pin = route?.credential_profile_id || route?.profile_id || '';
    // A remote engine's route offers that engine's models only, never this computer's same-named source.
    const wanted = fields.remote ? `remote:${fields.engine}:${fields.source}`
        : fields.subscription ? `subscription:${fields.source}` : fields.provider;
    // The Local row is a model with no route: `use_local` reaches it, never a spelling a route could store, so a
    // route's chooser never offers it — whatever its value happens to parse to.
    return items.filter((item) => !item?.use_local
        && (!wanted || catalogEntryIdentity(item).source === wanted)
        && (!pin || !item?.credential_profile_id || item.credential_profile_id === pin));
}

/** Said where a route paid by key has no published price that it pays (docs/DESIGN.md "Onboarding density"). */
export const PRICE_UNKNOWN = 'Price unknown';

// The conditions a published entry prices a call under (`pricing.price_source`): in the limits line, then under a role.
// `off_peak_usd` prices text input alone: a call carrying an image stays unknown.
// `reported`: AI/ML API prices no model in a table; a call counts when its reply states its own price.
const PRICE_CONDITIONS = { off_peak_usd: 'text only, off-peak, USD only', usd: 'USD only', reported: 'when AI/ML API reports a price' };
const ROLE_CONDITIONS = { off_peak_usd: 'Estimated for text, off-peak · USD only', reported: 'Counted when AI/ML API reports a price' };
// A kind `pricing.price_source` answers `reported` for whatever model it names, so its catalog's row or absence says nothing.
const REPORTED_KINDS = new Set(['aimlapi']);
// Beside a group's reply-priced routes its unpriced ones; others in it may be counted at a listed price.
const UNPRICED_GAP = 'not counted where the price is unknown';

/** What the limits cannot count, in the one line said under them (Dashboard › Costs, and the setup wizard's limits
 *  step for its draft), from `pricing.spend_coverage`: the names with no known price (`known_spend_gaps`), then
 *  those counted only under a condition (`partly_counted_spend`); a condition this client does not know is said
 *  as not counted. '' when neither names any. */
export function spendGapsWords(gaps, partial = []) {
    const unknown = (Array.isArray(gaps) ? gaps : []).map((name) => tx(String(name)));
    const conditions = new Map();  // a name under two conditions (an entry each) says both, once
    for (const entry of Array.isArray(partial) ? partial : []) {
        const name = tx(String(entry?.name || ''));
        const condition = PRICE_CONDITIONS[entry?.condition];
        if (!condition) unknown.push(name);
        else conditions.set(name, [...(conditions.get(name) || []), condition]);
    }
    // A name in both lists (unpriced routes beside ones whose reply states a price) is partly counted, its gap said.
    for (const [name, said] of conditions) if (unknown.includes(name)) said.push(UNPRICED_GAP);
    const notCounted = unknown.filter((name) => !conditions.has(name));
    const byCondition = new Map();
    for (const [name, said] of conditions) {
        const key = said.join('\n');
        byCondition.set(key, [...(byCondition.get(key) || []), name]);
    }
    const groups = [...byCondition].map(([key, names]) => `${names.join(', ')} (${key.split('\n').map((words) => tx(words)).join(' · ')})`);
    return [notCounted.length ? fmt('Not counted: {roles} (price unknown).', { roles: notCounted.join(', ') }) : '',
        groups.length ? fmt('Partly counted: {groups}.', { groups: groups.join('; ') }) : ''].filter(Boolean).join(' ');
}

/** A model's price in a list's or a role line's words: its catalog's published figures (`priceWords`), else the
 *  condition its published entry prices it under (`ModelCatalogItem.price_condition`: `Estimated for text, off-peak ·
 *  USD only`, never a figure, since the rate depends on the hour) or, on a route of `kind` its replies price, listed or
 *  not, `Counted when AI/ML API reports a price`; '' with none. */
export function modelPriceWords(item, options = {}) {
    const condition = ROLE_CONDITIONS[item?.price_condition || (REPORTED_KINDS.has(options.kind) ? 'reported' : '')];
    return priceWords(item?.price, options) || (condition ? tx(condition) : '');
}

const MEDIA_CONDITIONAL_METERS = new Set([
    'image', 'image_token', 'image_output', 'audio', 'audio_output', 'input_audio_cache', 'video',
]);

export function hasMediaConditionalCharge(row) {
    return Array.isArray(row?.conditional_charges) && row.conditional_charges.some((k) => MEDIA_CONDITIONAL_METERS.has(k));
}

/** A catalog item as a route that does not pay its stated price sees it: on a Fast or Flex tier (`tiered`) neither
 *  its figures nor its condition; for a role whose every call carries an image (`media`: Vision), no text-only
 *  condition and no text-only tariff that carries an extra media charge. Any other item is returned as it is. */
export function withoutPrice(item, { tiered = false, media = false } = {}) {
    const mediaUnpriced = media && hasMediaConditionalCharge(item);
    if (!item || !(tiered || mediaUnpriced || (media && item.price_condition))) return item;
    return { ...item, ...((tiered || mediaUnpriced) ? { price: null } : {}), price_condition: '' };
}

// A dollar figure as the catalog states it, to four decimals and in cents at least: $4, $2.50, $0.075.
function usd(value) {
    const [whole, fraction = ''] = String(Math.round(value * 1e4) / 1e4).split('.');
    return `$${whole}${fraction ? `.${fraction.padEnd(2, '0')}` : ''}`;
}

/** What writing 1M tokens to the prompt cache costs on the install's cache tier, as the catalog states it
 *  (`ModelPrice.cache_write`): `Cache write: $16 per 1M tokens.`; '' when it states none, when the figure would print
 *  as zero, or when `tier` (the settings' `OUROBOROS_PROMPT_CACHE_TTL`) is not the tier the figure is of
 *  (`ModelPrice.cache_write_ttl`): however late, or from whichever reader, a catalog came, another tier's figure is
 *  never said. Words only, never a forecast: how much a call writes is not known before it is sent. */
export function cacheWriteWords(price, tier) {
    const figure = price?.cache_write;
    const named = typeof tier === 'string' && tier.trim().toLowerCase();
    if (!named || price?.cache_write_ttl !== named) return '';
    if (!Number.isFinite(figure) || figure <= 0 || usd(figure) === '$0') return '';
    return fmt('Cache write: {price} per 1M tokens.', { price: usd(figure) });
}

/**
 * A catalog's published price (`ModelCatalogItem.price`) in the owner's words, USD per 1M tokens: `$4 in / $20 out`;
 * where input length changes it, each figure's range (`$2–4 in / $10–15 out`); `free` when every figure is zero;
 * '' when the catalog states none, or a figure cannot be read or would print a charge as zero. `unit` names the unit.
 * The words go through the translation seam. Words only: a price never sorts, filters or admits a model.
 */
export function priceWords(price, { unit = false } = {}) {
    const tiers = Array.isArray(price?.tiers) ? price.tiers : [];
    const figures = [price?.input, price?.output, ...tiers.flatMap((tier) => [tier?.input, tier?.output])];
    if (!figures.every((figure) => Number.isFinite(figure) && figure >= 0 && !(figure > 0 && usd(figure) === '$0'))) return '';
    if (figures.every((figure) => figure === 0)) return tr('model.price.free', 'free');
    const span = (key) => {
        const own = [price[key], ...tiers.map((tier) => tier[key])];
        const [low, high] = [usd(Math.min(...own)), usd(Math.max(...own))];
        return low === high ? low : `${low}–${high.slice(1)}`;
    };
    const params = { input: span('input'), output: span('output') };
    return unit ? fmt('{input} in / {output} out per 1M tokens', params) : fmt('{input} in / {output} out', params);
}

/**
 * What connected remote engines serve (`/api/engine-connections/<name>/catalog`, published by the Accounts editor)
 * as catalog items whose value is the stored route (`claudexor@<engine>::<source>=<model>`); `engine` and `source`
 * narrow it. An engine that is not connected contributes nothing: its saved choices stay "not checked".
 */
export function remoteCatalogItems(remoteEngines = [], { engine = '', source = '' } = {}) {
    return (remoteEngines || []).filter((entry) => entry?.name && (!engine || entry.name === engine))
        .flatMap((entry) => (entry.sources || []).filter((row) => !source || row?.id === source))
        .flatMap((row) => (row.models || []).filter((model) => model?.id && model.value)
            .map((model) => ({ id: model.id, value: model.value, label: model.label || model.id })));
}

/**
 * One suggestion per model: the label names the model and makes no account claim
 * (DESIGN.md §7). Availability, the reading account and its observation time are
 * account facts, so they never travel on a model option. Two row facts do: what an
 * alias resolves to (`resolved_model`, shown only while every supplying row agrees)
 * and a row known only from the engine's frozen list (`origin: "hint"` on every
 * supplying row; absent origin is live). The value stays the row id either way.
 * The catalog's price travels apart from the label, as `meta`, while every
 * supplying row states that same price.
 */
export function catalogModelOptions(items = []) {
    const values = new Map();
    for (const item of items) {
        const value = String(item?.value || item?.id || item);
        const name = String(item?.name || item?.label || '');
        if (!values.has(value)) values.set(value, { value, label: value, named: false, live: false, resolved: new Set(),
            prices: new Set(), selectionValue: item?.selectionValue });
        const current = values.get(value);
        if (name && !current.named) Object.assign(current, { label: name, named: true });
        if (item?.origin !== 'hint') current.live = true;
        const resolved = item?.resolved_model;
        if (typeof resolved === 'string' && resolved && resolved !== value) current.resolved.add(resolved);
        current.prices.add(modelPriceWords(item));
    }
    return [...values.values()].map(({ value, label, live, resolved, prices, selectionValue }) => {
        const named = resolved.size === 1 ? `${value} → ${[...resolved][0]}` : label;
        const meta = prices.size === 1 ? [...prices][0] : '';
        return { value, label: live ? named : `${named} (shipped list)`, ...(meta ? { meta } : {}),
            ...(selectionValue ? { selectionValue } : {}) };
    });
}

/** Native names shown under the selected source. */
export function routeModelSuggestions(route, items = []) {
    return routeCatalogItems(route, items).map((item) => catalogEntryIdentity(item).model);
}

/** A route editor displays the native name; a catalog pick carries the exact binding beside it. */
export function catalogRouteModelOption(item) {
    const value = String(item?.value || item?.id || item);
    const { source, model } = catalogEntryIdentity(item);
    const parsed = parseModelSource(value);
    const selectionValue = parsed.valid !== false && parsed.source === source && parsed.model === model
        ? value : source.startsWith('subscription:') ? `claudexor::${source.slice(13)}=${model}` : `${source}::${model}`;
    return { ...(typeof item === 'object' ? item : {}), value: model, selectionValue };
}

/** Catalog suggestions, not an entitlement or context claim for the selected account. */
export function routeModelInputHtml(attrs, route, items, listId, { placeholder = 'Choose a model', programs = [] } = {}) {
    const values = routeCatalogItems(route, items).map(catalogRouteModelOption);
    return modelChooserHtml(attrs, routeModelFields(route).model, listId, catalogModelOptions(values), { placeholder, programs });
}

/** Catalog repaint patches native options only where the form delegates their ownership to it. */
export function updateRouteControlOptions(current, desired, ownsOptionList = () => true) {
    for (const field of current.querySelectorAll('select')) {
        if (!ownsOptionList(field)) continue;
        const marker = [...field.attributes].find((attr) => attr.name.startsWith('data-'));
        if (!marker) continue;
        const next = [...desired.querySelectorAll('select')]
            .find((node) => node.getAttribute(marker.name) === marker.value);
        if (next && field.innerHTML !== next.innerHTML) {
            const value = field.value;
            field.innerHTML = next.innerHTML;
            field.value = value;
        }
    }
    updateModelChooserOptions(current, desired);
}

export function mintStableId(prefix, takenIds) {
    const taken = new Set(takenIds || []);
    for (let attempt = 0; attempt < 1000; attempt += 1) {
        const candidate = `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
        if (!taken.has(candidate)) return candidate;
    }
    return `${prefix}_${Date.now().toString(36)}`;
}

// A roster row is NAMED by a projection of its route, never by a stored label
// (which rots once the owner re-points the row). JS twin of
// ouroboros/configured_subagents.py — engine_identity / subagent_handle /
// roster_handles / validate_unique_engines — held together by one parity table,
// web/tests/fixtures/subagent_handle_parity.json. Facts are EFFECTIVE, exactly
// what a task snapshot freezes: `inherited` is the global processing preference
// a row without its own value runs under, and an omitted session access is full.
function engineIdentity(row, inherited = '') {
    const route = row?.route || {};
    const engine = String(route.engine || '').trim();
    return [
        String(route.kind || ''), String(route.target_id || '').trim(),
        String(route.credential_profile_id || '').trim(), String(row?.effort || ''),
        String(row?.processing_preference || inherited || ''),
        route.kind === ROUTE_KIND_AGENT_SESSION ? String(row?.access || 'full') : '',
        engine ? `on:${engine}${route.workspace ? `:${route.workspace}` : ''}` : '',
    ];
}

/** Route target plus THIS row's facets, each omitted at its baseline (owned engine, full access, standard processing). */
export function subagentHandle(row, inherited = '') {
    const [, target, pin, effort, processing, access, place] = engineIdentity(row, inherited);
    return [target, place, effort, access === 'full' ? '' : access, pin ? `@${pin}` : '',
        processing === 'standard' ? '' : processing].filter(Boolean).join('/');
}

/** Stored id -> the label the live roster shows; twins are told apart by their stored key. */
export function rosterHandles(rows, inherited = '') {
    const base = (rows || []).map((row) => subagentHandle(row, inherited));
    return new Map((rows || []).map((row, index) => [
        String(row?.subagent_id || ''),
        base.indexOf(base[index]) === base.lastIndexOf(base[index])
            ? base[index] : `${base[index]}~${String(row?.subagent_id || '')}`,
    ]));
}

/** The canonical comparison key; the Agents editor supplies the route's effective placement first. */
export const subagentEngineKey = (row, inherited) => `${row?.route?.kind || ''}\n${subagentHandle(row, inherited)}`;

/** Index of the EARLIER row of the same kind sharing this row's handle, else -1 — a save-time rule; reads stay tolerant. */
export function sameEngineAs(rows, index, inherited = '', accept = () => true) {
    const key = subagentEngineKey(rows?.[index], inherited);
    return (rows || []).findIndex((row, other) => other < index && accept(other) && subagentEngineKey(row, inherited) === key);
}

export function composeSessionTarget(harness, model) {
    const h = String(harness || '').trim();
    const m = String(model || '').trim();
    return m ? `${h}=${m}` : h;
}

export function splitSessionTarget(target) {
    const raw = String(target || '');
    const eq = raw.indexOf('=');
    if (eq < 0) return { harness: raw, model: '' };
    return { harness: raw.slice(0, eq), model: raw.slice(eq + 1) };
}

/** Claudexor's family selector (`family/<key>`, `route_spec.MODEL_FAMILY_SELECTOR_PREFIX`): a model chosen apart
 *  from its effort. Only the engine resolves it, to a listed native id of the running account; this page never reads
 *  a level from it, never builds a native id from it and never strips its prefix. */
export const MODEL_FAMILY_PREFIX = 'family/';
/** The engine's own reading: the namespace after leading whitespace (`trimStart`), as `route_spec`; a native id is
 *  never trimmed. */
export const isModelFamilySelector = (model) => typeof model === 'string'
    && model.trimStart().startsWith(MODEL_FAMILY_PREFIX);
/** Why a selector cannot be saved ('' when it is well formed or no selector), as `route_spec.model_family_selector_error`:
 *  a clause after the row's name. Whitespace refuses it at its edges too, so the server never saves what this page
 *  refuses to reopen. */
export function modelFamilySelectorError(model) {
    if (!isModelFamilySelector(model)) return '';
    const key = model.startsWith(MODEL_FAMILY_PREFIX) ? model.slice(MODEL_FAMILY_PREFIX.length) : '';
    return key && !/\s/.test(key) ? '' : `names model “${model}”, which is not a family selector (family/<key> without whitespace)`;
}
/** Claudexor's context offer (`context/<window>/<model>`, `route_spec.MODEL_CONTEXT_SELECTOR_PREFIX`): one model at its
 *  level in one window, as a Cursor account lists it (`modelContexts`). Only the engine resolves it; this page saves
 *  a selector the engine offered and never composes one. Its level is read from its model name like any slug's.
 *  Engine vocabulary only on Cursor: on any other harness the same string is an ordinary model id (engine INV-104). */
export const MODEL_CONTEXT_PREFIX = 'context/';
export const isModelContextSelector = (harness, model) => String(harness || '').trim().toLowerCase() === 'cursor'
    && typeof model === 'string' && model.trimStart().startsWith(MODEL_CONTEXT_PREFIX);
/** Why a context selector cannot be saved ('' when well formed or no selector), as the engine's codec
 *  (`parseModelContextSelector`) reads it: a lowercase window value, then ONE id whose last `-` token is its single level
 *  and that carries no character of the composed vendor id. Whitespace refuses it at its edges too, as a family's. */
export function modelContextSelectorError(harness, model) {
    if (!isModelContextSelector(harness, model)) return '';
    const rest = model.startsWith(MODEL_CONTEXT_PREFIX) && model === model.trim() ? model.slice(MODEL_CONTEXT_PREFIX.length) : '';
    const slash = rest.indexOf('/'), id = rest.slice(slash + 1), tokens = id.split('-');
    const levels = tokens.filter((token) => EFFORT_CHOICES.includes(token));
    return slash > 0 && /^[a-z0-9][a-z0-9._-]*$/.test(rest.slice(0, slash)) && !/[\s[\]=,]/.test(id) && levels.length === 1
        && tokens.length > 1 && tokens.at(-1) === levels[0] && tokens.slice(0, -1).join('-') ? ''
        : `names model “${model}”, which is not a context selector (context/<window>/<model>-<level>)`;
}
/** The model a context selector names (after its window), only to show it and to leave the window for it. */
export const contextSelectorModel = (harness, model) => (isModelContextSelector(harness, model)
    && !modelContextSelectorError(harness, model) ? model.split('/').slice(2).join('/') : String(model || ''));

/** Effort already encoded in a Cursor/Agy compound model slug, if any: a session target
 *  (`cursor=<slug>`) or the API-wrapped Claudexor model (`claudexor::cursor=<slug>`). A family selector is an agent-
 *  session contract: there it carries none, whatever its key says (its level is the row's effort or the chat's); a
 *  raw API model keeps the name's reading (`route_spec.session_model_named_effort`). */
export function compoundSessionEffort(target) {
    const raw = String(target || '');
    const api = raw.startsWith('claudexor::');
    const { harness, model } = splitSessionTarget(api ? raw.slice('claudexor::'.length) : raw);
    if (!['cursor', 'agy'].includes(String(harness || '')) || !model || (!api && isModelFamilySelector(model))) return '';
    const compound = model.toLowerCase().endsWith('-fast') ? model.slice(0, -5) : model;
    const encoded = compound.slice(compound.lastIndexOf('-') + 1).toLowerCase();
    return EFFORT_CHOICES.includes(encoded) ? encoded : '';
}

/** Return the encoded effort only when a separate field contradicts it. */
export function compoundSessionEffortConflict(target, effort) {
    const encoded = compoundSessionEffort(target);
    const requested = String(effort || '').trim().toLowerCase();
    return encoded && requested && encoded !== requested ? encoded : '';
}

/** Choice values never contain `::`; the editor composes that spelling itself. */
export function encodeRouteChoice(row) {
    if (row?.route?.kind === ROUTE_KIND_AGENT_SESSION) {
        return `session:${splitSessionTarget(row.route.target_id).harness}`;  // a PR-era `route.engine` is no source
    }
    const { source, subscription, provider, remote, engine } = routeModelFields(row?.route);
    if (remote) return `remote:${engine}:${source}`;
    return subscription ? `subscription:${source}` : `${API_CHOICE_PREFIX}${provider}`;
}

/** Convert a stored model source to a chooser value, without changing its stored spelling. */
export function sourceChoice(source) {
    const raw = String(source || '');
    if (!raw || raw === 'inherit' || raw.startsWith('subscription:') || raw.startsWith('remote:')) return raw;
    return `${API_CHOICE_PREFIX}${raw}`;
}

export function sourceFromChoice(choice) {
    const raw = String(choice || '');
    return raw.startsWith(API_CHOICE_PREFIX)
        ? raw.slice(API_CHOICE_PREFIX.length) || DEFAULT_API_PROVIDER : raw;
}

export function decodeRouteChoice(value, { apiKind = ROUTE_KIND_API_MODEL } = {}) {
    const raw = String(value || '');
    if (raw.startsWith('remote:')) {
        const [, engine, source] = raw.split(':');
        return { kind: apiKind, source, engine };
    }
    if (raw.startsWith('session:')) {
        return { kind: ROUTE_KIND_AGENT_SESSION, harness: raw.slice('session:'.length) };
    }
    if (raw.startsWith('subscription:')) return { kind: apiKind, source: raw.slice(13) };
    // The bare legacy `api` choice is the OpenRouter lane it always meant.
    return { kind: apiKind, provider: (raw.startsWith(API_CHOICE_PREFIX)
        && raw.slice(API_CHOICE_PREFIX.length)) || DEFAULT_API_PROVIDER };
}

/** The chip's parts, each named for the interface's i18n: the owner's name (`authored`) is the
 *  only part a translation must never touch, and interface words (`static`) stay translatable.
 *  The list head renders each part in its own element, so no separator fuses into a name. A remote engine is named
 *  by its saved name (`remoteEngines`, when the caller read them). */
export function sourceIdentityParts(route, {
    modelSources = [], providerProfiles = {}, harnesses = [], connections = [], remoteEngines = [],
} = {}) {
    const where = (engine) => (remoteEngines || []).find((entry) => entry?.name === engine)?.label || engine;
    if (route?.kind === ROUTE_KIND_AGENT_SESSION) {
        const { harness } = splitSessionTarget(route?.target_id);
        const descriptor = (harnesses || []).find((entry) => entry?.id === harness);
        return [{ kind: 'authored', text: descriptor?.display_name || harness }, { kind: 'static', text: 'agent' }];
    }
    const fields = routeModelFields(route, modelSources, { providerProfiles, connections });
    // The local lane names neither a provider nor a server, whatever the saved head.
    if (fields.local) return [{ kind: 'static', text: 'Local' }, { kind: 'static', text: 'model' }];
    // The computer's saved name is the owner's own, so `On <computer>` is one authored part.
    if (fields.remote) {
        const source = engineModelSources((remoteEngines || []).find((entry) => entry?.name === fields.engine))
            ?.find((entry) => entry?.id === fields.source);
        return [{ kind: 'authored', text: `On ${where(fields.engine)}` }, { kind: 'authored', text: source?.label || fields.source },
            { kind: 'static', text: 'model' }];
    }
    return fields.subscription
        // The source's name is the one visual answer (harness_presentation.sourcePresentation): the record's label
        // when one is held, else its own known name — the id's spelling alone never picks a brand.
        ? [{ kind: 'authored', text: sourcePresentation(fields.source, modelSources).label }, { kind: 'static', text: 'model' }]
        : [{ kind: 'static', text: 'API' }, { kind: 'authored', text: fields.providerLabel }];
}

/** The chip text for a route's source: who serves it, in the owner's words. */
export function sourceIdentityLabel(route, options = {}) {
    return sourceIdentityParts(route, options).map(({ text }) => text).join(META_PART_SEPARATOR);
}

export function normalizeRouteSpec(route, {
    apiKind = ROUTE_KIND_API_MODEL,
    apiAliases = ['api_model', 'api_chat', 'api'],
} = {}) {
    const input = route && typeof route === 'object' ? route : {};
    const kind = input.kind === ROUTE_KIND_AGENT_SESSION
        ? ROUTE_KIND_AGENT_SESSION
        : (apiAliases.includes(String(input.kind || '')) ? apiKind : String(input.kind || apiKind));
    return {
        kind,
        target_id: String(input.target_id || ''),
        credential_pin: String(input.credential_pin
            || input.credential_profile_id || input.profile_id || ''),
        // A PR-era row's `engine`/`workspace` is never written back: where an agent runs is its own Computer
        // (OUROBOROS_SUBAGENT_COMPUTERS), and an older Ouroboros refuses a roster whose row names one.
    };
}

export function serializeRouteSpec(route, {
    apiKind = ROUTE_KIND_API_MODEL,
    credentialField = 'credential_profile_id',
} = {}) {
    const normalized = normalizeRouteSpec(route, { apiKind });
    const out = {
        kind: normalized.kind === ROUTE_KIND_AGENT_SESSION
            ? ROUTE_KIND_AGENT_SESSION : apiKind,
        target_id: normalized.target_id,
    };
    if (routeSupportsAccount(out) && normalized.credential_pin) {
        out[credentialField] = normalized.credential_pin;
    }
    return out;
}

/** A saved family on an engine (or program) whose catalogs carry no families: it is kept as saved, and the way out
 *  is the engine, the Accounts page's own words for an older Claudexor (`ACCOUNTS_UNSUPPORTED_STATUS`). */
export const FAMILY_NOT_OFFERED = 'model families need a newer Claudexor';

const undiscovered = (known) => (known ? 'not in discovery' : 'not checked');

/** An option that names an account, a computer, a key or a model: the words around the name are said here, and a name
 *  alone (`authored`) is shown as written, never asked for as a word of the page. */
function namedOption(value, words, names) {
    const label = fmt(words, names);
    return { value, label, ...(Object.values(names).includes(label) ? { authored: true } : {}) };
}

/**
 * The one grouped source select every editor draws: Models and Available subagents
 * (reviewers included). Group vocabulary and order are identical everywhere;
 * a surface that cannot deliver a group omits it instead of renaming it.
 * @param {object} args
 * @param {Array} [args.harnesses] discovered agent harnesses
 * @param {Array} [args.modelSources] subscription model sources offered for selection
 * @param {Array} [args.sourceDescriptors] held records for presentation, including sources not offered here
 * @param {Array<{id:string,label?:string}>} [args.providers] configuredApiProviders() output
 * @param {Array} [args.connections] apiConnections() output, naming a saved choice that cannot send
 * @param {string} [args.currentChoice] the saved choice, so it survives a read gap
 * @param {boolean} [args.catalogKnown] whether discovery actually answered
 * @param {boolean} [args.accountsKnown] whether the accounts store actually answered
 * @param {boolean} [args.retryHere] the editor's own Read again under the row reads the sources again
 * @param {string} [args.sourcesState] the sources' read state, so a list not read whole says how far it was read
 * @param {boolean} [args.includeSessions] false where an agent session cannot be delivered
 * @param {boolean} [args.includeSubscriptions] false where a subscription model cannot be delivered
 * @param {object} [args.providerProfiles] setup-contract profiles, for a saved provider's label
 */
/** A complete list proves omissions; older answers without a completeness fact must list something first. */
export const leavesOut = (sources, id, complete) => Array.isArray(sources) && (complete ?? sources.length > 0)
    && !sources.some((entry) => entry?.id === id);

/** What a page of models says while the engine recovers: the end of the recovery reads them, with no press. */
export const ENGINE_AWAITED = 'Subscription models are read here once Claudexor is ready.';

// A source list not read whole, as far as its read went; a read still out, or not started, is "not read yet".
const SOURCES_UNREAD = { failed: 'Model sources could not be read', transport: 'Model sources could not be read',
    partial: 'Some model sources could not be read', stale: 'Model sources are last known' };

export function routeChoiceGroups({
    harnesses = [], modelSources = [], sourceDescriptors = modelSources, providers = [], connections = [], currentChoice = '',
    catalogKnown = true, sourcesKnown = catalogKnown, accountsKnown = true, includeSessions = true,
    includeSubscriptions = true, providerProfiles = {}, hasConfiguredAccounts = false, retryHere = false, sourcesState = '', sourcesComplete, remoteEngines = [],
} = {}) {
    const sessionValues = (harnesses || [])
        .filter((harness) => harness && harness.id)
        .map((harness) => ({
            value: `session:${harness.id}`,
            label: `${harness.display_name || harnessPresentation(harness.id).label} (agent)${harness.unchecked ? ' · not checked' : ''}`,
            disabled: harness.status && harness.status !== 'ok' && !harness.enabled,
        }));
    const savedChoice = String(currentChoice || '');
    if (savedChoice.startsWith('session:')
        && !sessionValues.some((option) => option.value === savedChoice)) {
        // The saved harness keeps its display name (the catalog's own table), with the check's state after it.
        sessionValues.push({
            value: savedChoice,
            label: `${harnessPresentation(savedChoice.slice('session:'.length)).label} (agent) · ${catalogKnown ? 'not in discovery' : 'not checked'}`,
        });
    }
    // A source option is named by the one visual answer (harness_presentation.sourcePresentation): the held record's
    // label, else, for a saved source no record lists, its own exact mark entry. An opaque id's spelling never picks
    // a brand and never borrows the API channel word (a session id above is a program's own name, not an opaque id).
    const sourceName = (id) => sourcePresentation(id, sourceDescriptors).label;
    const modelValues = modelSources.map((source) => ({
        value: `subscription:${source.id}`, label: `${sourceName(source.id)} (model)`,
    }));
    if (savedChoice.startsWith('subscription:')
        && !modelValues.some((option) => option.value === savedChoice)) {
        // Why the saved source is not offered, only as far as it was read: the engine's answered list leaves it out
        // (Claude Code's switch off, an older engine), or the engine names it and no account here can serve it (setup
        // offers what an account can). Else nobody has asked. The saved choice stays every way.
        const id = savedChoice.slice(13);
        const why = sourcesKnown && leavesOut(sourceDescriptors, id, sourcesComplete) ? 'not offered by this engine'
            : sourcesKnown && accountsKnown && sourceDescriptors.some((entry) => entry?.id === id) ? 'no usable account' : 'not checked';
        modelValues.push({ value: savedChoice, label: `${sourceName(id)} (model) · ${why}` });
    }
    // One entry per enabled connection that holds its key. A saved choice that
    // cannot send stays selectable and says why, so a save cannot silently
    // rewrite the assignment to another listed source.
    const apiLabel = (id, fallback) => (connections || []).find((entry) => entry?.id === id)?.choiceLabel
        || fallback || apiProviderLabel(id, providerProfiles, connections);
    const apiValues = (providers || []).filter((provider) => provider && provider.id)
        .map((provider) => ({ value: `${API_CHOICE_PREFIX}${provider.id}`, label: apiLabel(provider.id, provider.label),
            ...(String(provider.id).includes('@') ? { authored: true } : {}) }));
    const savedApi = savedChoice.startsWith(API_CHOICE_PREFIX) ? savedChoice.slice(API_CHOICE_PREFIX.length) : '';
    if (savedApi && !apiValues.some((option) => option.value === savedChoice)) {
        apiValues.push(namedOption(savedChoice, `{key} (${unavailableConnectionState(savedApi, connections)})`, { key: apiLabel(savedApi) }));
    }
    apiValues.push({ value: '', disabled: true, label: 'Add a key in Accounts for more' });
    const remoteGroup = includeSubscriptions ? remoteChoiceGroup(remoteEngines, savedChoice) : null;
    return [
        ...(remoteGroup ? [remoteGroup] : []),
        ...(includeSubscriptions ? [{ label: 'Subscriptions · models', options: modelValues.length
            ? modelValues
            : [{ value: '', disabled: true, label: sourcesKnown && accountsKnown
                ? (hasConfiguredAccounts
                    ? 'No model sources listed: press Read again in Models'
                    : 'No model sources listed: connect one in Accounts')
                : sourcesKnown ? 'No model sources listed; accounts have not been checked'
                    : sourcesState === 'awaited' ? ENGINE_AWAITED : `${SOURCES_UNREAD[sourcesState] || 'Model sources not read yet'}: press Read again ${retryHere ? 'below' : 'in Models'}` }] }] : []),
        { label: 'API keys', options: apiValues },
        ...(includeSessions ? [sessionValues.length
            ? { label: 'Agents · sessions', options: sessionValues }
            : { label: 'Agents · sessions', options: [{
                value: '',
                disabled: true,
                label: catalogKnown
                    ? 'None available — no agent sources were listed'
                    : 'Could not be listed — see the service banner above',
            }] }] : []),
    ];
}

/**
 * "Remote engines": per trusted computer (`{name, label, state, sources:[{id,label}]}`, its engine's catalog read
 * through an open tunnel), its models as choices that name where they answer; a role is their one home (an agent's
 * computer is its own Computer, never its route). A computer not connected keeps a saved choice selectable and says
 * so; availability, or a catalog arriving late, never rewrites a selection.
 */
function remoteChoiceGroup(remoteEngines, savedChoice) {
    const options = [];
    for (const engine of remoteEngines || []) {
        if (!engine?.name) continue;
        const where = engine.label || engine.name;
        for (const source of engine.sources || []) {
            options.push(namedOption(`remote:${engine.name}:${source.id}`, 'On {engine} · {source} (model)', { engine: where, source: source.label || source.id }));
        }
        if (engine.state && engine.state !== 'connected' && !options.some((option) => option.value.includes(`:${engine.name}:`))) {
            options.push({ ...namedOption('', 'On {engine} · not connected — check it in Settings › Claudexor engines', { engine: where }), disabled: true });
        }
    }
    if (savedChoice.startsWith('remote:') && !options.some((option) => option.value === savedChoice)) {
        // The computer's saved name and the source's own word, as a connected computer's choice reads (and the local
        // saved fallback above): one computer is never named two ways on one page.
        const [, engine, source] = savedChoice.split(':');
        const entry = (remoteEngines || []).find((item) => item?.name === engine);
        const why = entry?.state === 'connected' && leavesOut(entry.sources, source) ? 'not offered there' : 'not checked';
        options.push(namedOption(savedChoice, `On {engine} · {source} (model) · ${why}`, { engine: entry?.label || engine, source: harnessPresentation(source).label }));
    }
    return options.length ? { label: 'Remote engines', options } : null;
}

// The PIN-SIDE projection of `accountRows`: one payload, one reader, so the
// select that pins a route and the Accounts tab that lists the same account
// call it one name. A second walk over `profiles.profiles` is how the pin
// option came to say `codex-default` for the row Accounts calls by its email.
// A refused pre-unified roster offers nothing: the rows beside that refusal are
// the last unified read, served again, not this engine's accounts. A saved pin
// still shows as a not-checked option (`profileOptionsFor`).
export function indexProfilesByHarness(payload) {
    const byHarness = {};
    if (accountModelUnsupported(payload)) return byHarness;
    for (const row of accountRows(payload)) {
        if (row.kind !== 'profile' || !row.profile_id) continue;
        (byHarness[row.harness] = byHarness[row.harness] || []).push({
            id: row.profile_id,
            enabled: row.enabled,
            name: accountName(row),
            credentialKind: row.credential_kind,  // a model source serves only a Claudexor sign-in (profileOptionsFor)
        });
    }
    return byHarness;
}

export function profileEntry(entry) {
    if (typeof entry === 'string') return { id: entry, enabled: true, name: entry, credentialKind: '' };
    const id = String(entry?.id || '');
    return { id, enabled: entry?.enabled !== false, name: String(entry?.name || '') || id, credentialKind: String(entry?.credentialKind || '') };
}

// The one credential kind Claudexor admits for any model source (its model-account admission): an account signed in
// through Claudexor into its own folder. Another kind (an API key) stays a session's account, never a model's.
export const MODEL_SOURCE_CREDENTIAL_KIND = 'config_dir_login';
/** Whether an account of this kind can serve a model source; a kind the engine did not name rules nothing out. */
export const kindServesModels = (kind) => !kind || kind === MODEL_SOURCE_CREDENTIAL_KIND;
const servesModels = (profile) => kindServesModels(profile.credentialKind);
const PIN_REFUSED = 'not signed in through Claudexor: a model cannot use it';
/** The saved pin whose account no model source can serve, or null. */
export const refusedModelPin = (profiles, savedPin) => (profiles || []).map(profileEntry)
    .find((profile) => profile.id && profile.id === savedPin && !servesModels(profile)) || null;

/** Native model discovery is per account; an unread account is not an empty catalog. */
export function accountScopedModelCatalog(harness, pin = '') {
    const envelope = harness?.model_catalog;
    if (!Array.isArray(envelope?.accounts)) return pin && harness?.models?.some((item) => item.credential_profile_id)
        ? { ...harness, models: harness.models.filter((item) => !item.credential_profile_id || item.credential_profile_id === pin) } : harness;
    const accounts = envelope.accounts.filter((account) => !pin || account.credentialProfileId === pin);
    const gaps = accounts.filter((account) => !account.catalog);
    const error = gaps.map((account) => account.problem?.message || 'Account model list could not be read').join('; ')
        || ((!pin || !accounts.length) && envelope.partial ? 'Some account model lists could not be read' : '');
    return { ...harness, models: (harness.models || []).filter((item) => !pin || item.credential_profile_id === pin),
        models_error: harness.models_error || error };
}

export function harnessModelsKnown(harness, catalogKnown = true) {
    return Boolean(catalogKnown) && !String(harness?.models_error || '');
}

export function modelsGapNote(harness, catalogKnown = true) {
    return catalogKnown && String(harness?.models_error || '')
        ? 'model list could not be read' : '';
}

/**
 * The family selectors a session catalog's accounts offer, as the engine published them (`modelFamilies` on each
 * account catalog, asked only where the engine declares it: the row's `model_families`, the server's
 * `model_families_declaration`). `state`: `offered` when a read account in scope carries the field (even empty),
 * `unsupported` when the engine's catalog declares no families (an older engine), else `unread`: the operations
 * were not read, or no account in scope answered with the field, so nothing is known about this family. `complete`:
 * every account in scope answered with the field, so a family missing from them all is absent (a manifest catalog
 * without the field leaves that account unknown: its offer is positive evidence only). `profiles` narrows the
 * scope to those accounts (Auto's usable ones); one of them with no catalog entry is unknown too. A family keeps the
 * label the engine gave, its levels in the engine's order, and `everywhere`: true when every account in scope lists
 * it, false when an answering account does not, null when only unknown accounts could still lack it; members stay
 * the engine's.
 */
export function sessionModelFamilies(harness, pin = '', { profiles = null } = {}) {
    const profileOf = (account) => String(account?.credentialProfileId || '');
    const accounts = (Array.isArray(harness?.model_catalog?.accounts) ? harness.model_catalog.accounts : [])
        .filter((account) => (!pin || account?.credentialProfileId === pin)
            && (!profiles || profiles.includes(profileOf(account))));
    const offering = accounts.filter((account) => account?.catalog && typeof account.catalog === 'object'
        && Array.isArray(account.catalog.modelFamilies));
    const families = new Map();
    for (const account of offering) {
        for (const family of account.catalog.modelFamilies) {
            if (!isModelFamilySelector(family?.selector) || modelFamilySelectorError(family.selector)) continue;
            const entry = families.get(family.selector)
                || { selector: family.selector, label: '', levels: [], accounts: new Set() };
            if (!entry.label && typeof family.label === 'string' && family.label.trim()) entry.label = family.label.trim();
            for (const level of Array.isArray(family.effortLevels) ? family.effortLevels : []) {
                if (typeof level === 'string' && !entry.levels.includes(level)) entry.levels.push(level);
            }
            entry.accounts.add(profileOf(account));
            families.set(family.selector, entry);
        }
    }
    const rank = (level) => { const at = EFFORT_CHOICES.indexOf(level); return at < 0 ? EFFORT_CHOICES.length : at; };
    const complete = offering.length > 0 && offering.length === accounts.length
        && (!profiles || profiles.every((profile) => accounts.some((account) => profileOf(account) === profile)));
    return {
        state: offering.length ? 'offered' : harness?.model_families === 'undeclared' ? 'unsupported' : 'unread',
        complete,
        families: [...families.values()].map(({ accounts: listed, levels, ...family }) => ({
            ...family, name: family.label || family.selector.slice(MODEL_FAMILY_PREFIX.length),
            levels: [...levels].sort((a, b) => rank(a) - rank(b)),
            everywhere: listed.size < offering.length ? false : complete ? true : null,
        })),
    };
}

/** The levels the engine lists for a family row, as listed: which one a run gets is the engine's choice at start
 *  (it may step to a listed level or refuse) and its receipt's to report, never this page's promise. */
export function familyLevelsText(family) {
    const levels = family?.levels || [];
    if (!levels.length) return '';
    const said = levels.length === 1 ? `Listed level: ${levels[0]} only` : `Listed levels: ${levels.join(', ')}`;
    return family.everywhere === false ? `${said} · not on every account`
        : family.everywhere === null ? `${said} · other accounts not checked` : said;
}

/**
 * The context offers a Cursor session catalog's accounts list for `model` (`modelContexts`, asked only by an explicit
 * read: the row's `model_contexts` is the server's `model_contexts_declaration`). An offer is the model's only by the
 * same account's own lists, never by its name: its `modelId` is the model, or a member (that level) of the family
 * that `modelFamilies` lists as the model or holding it. `state` as `sessionModelFamilies`: `offered` when an account
 * in scope answered with the field (even empty), `unsupported` when the engine declares no offers, else `unread`. Auto
 * (`profiles`, its usable accounts) is offered only what EVERY one of them lists alike, never a window glued from
 * different accounts; `hasOffers` says at least one account listed a compatible window. `complete` says each of
 * them answered, its families too for a family. An offer keeps the
 * engine's fields.
 */
export function sessionModelContexts(harness, pin = '', { profiles = null, model = '' } = {}) {
    const profileOf = (account) => String(account?.credentialProfileId || '');
    const accounts = (Array.isArray(harness?.model_catalog?.accounts) ? harness.model_catalog.accounts : [])
        .filter((account) => (!pin || profileOf(account) === pin) && (!profiles || profiles.includes(profileOf(account))));
    const answered = accounts.filter((account) => Array.isArray(account?.catalog?.modelContexts));
    const wanted = String(model || '').trim(), family = isModelFamilySelector(wanted);
    // The level ids `model` stands for on one account, each with the level its family gives it ('' for the model
    // itself, listed in no family read); null where its families, which alone name a family's members, are unread.
    const idsOf = (catalog) => {
        if (!Array.isArray(catalog.modelFamilies)) return family ? null : new Map([[wanted, '']]);
        const ids = new Map(family ? [] : [[wanted, '']]);
        for (const entry of catalog.modelFamilies) {
            const members = (Array.isArray(entry?.members) ? entry.members : [])
                .filter((member) => typeof member?.id === 'string' && typeof member.effort === 'string');
            if (family ? entry?.selector === wanted : members.some((member) => member.id === wanted)) {
                members.forEach((member) => ids.set(member.id, member.effort));
            }
        }
        return ids;
    };
    const text = (value) => typeof value === 'string' && value !== '' && !/\s/.test(value);
    const same = (a, b) => ['modelId', 'context', 'effort'].every((key) => a[key] === b[key]);
    const lists = answered.map((account) => {
        const ids = wanted ? idsOf(account.catalog) : null;
        // Only a well-formed selector at an explicit level of its own: a level-less offer is none (engine model-context.ts).
        return new Map(account.catalog.modelContexts.filter((offer) => isModelContextSelector('cursor', offer?.selector)
            && !modelContextSelectorError('cursor', offer.selector) && text(offer.modelId) && text(offer.context)
            && EFFORT_CHOICES.includes(offer.effort) && offer.modelId.endsWith(`-${offer.effort}`)
            && offer.selector === `${MODEL_CONTEXT_PREFIX}${offer.context}/${offer.modelId}`
            && (!wanted || [offer.effort, ''].includes(ids?.get(offer.modelId)))).map((offer) => [offer.selector, offer]));
    });
    const offers = (lists[0] ? [...lists[0].values()] : []).filter((offer) => lists.every((list) => list.has(offer.selector)
        && same(list.get(offer.selector), offer))).map(({ selector, modelId, context, effort, label }) => ({
        selector, modelId, context, effort, label: typeof label === 'string' && label.trim() ? label.trim() : context }));
    const complete = answered.length > 0 && answered.length === accounts.length
        && (!profiles || profiles.every((profile) => accounts.some((account) => profileOf(account) === profile)))
        && (!family || answered.every((account) => Array.isArray(account.catalog.modelFamilies)));
    return { state: answered.length ? 'offered' : harness?.model_contexts === 'undeclared' ? 'unsupported' : 'unread',
        complete, offers, hasOffers: lists.some((list) => list.size > 0) };
}

// Auto's rotation as a read Accounts list names it (enabled, verified); null while that list is not read.
export const usableProfilesOf = (snapshot, harness) => (snapshot ? accountRows(snapshot).filter((account) => account.harness
    === harness?.id && account.enabled !== false && account.status?.verification === 'passed')
    .map((account) => String(account.profile_id || '')) : null);

/** Catalog evidence, per supplying account. Never rewrites the selected route. */
export function sessionModelMatches(harness, model, { snapshot = null, pin = '' } = {}) {
    const selected = String(model || '');
    const usableProfiles = () => usableProfilesOf(snapshot, harness);
    if (isModelFamilySelector(selected)) {
        // A family is the engine's per-account offer, never a row of the native list and never matched by its key.
        const usable = usableProfiles();
        return (Array.isArray(harness?.model_catalog?.accounts) ? harness.model_catalog.accounts : []).flatMap((account) => {
            const profile = String(account?.credentialProfileId || '');
            if ((pin && profile !== pin) || (usable && !usable.includes(profile))) return [];
            const offered = account?.catalog?.modelFamilies;
            const entry = Array.isArray(offered) ? offered.find((family) => family?.selector === selected) : null;
            return entry ? [{ entry, basis: 'family', profile }] : [];
        });
    }
    const claude = harness?.id === 'claude';
    // Claude documents only this terminal modifier as case insensitive.
    const spelling = (value) => claude ? String(value || '').replace(/\[1m\]$/i, '[1m]') : String(value || '');
    const target = spelling(selected);
    const base = claude && target.endsWith('[1m]') ? target.slice(0, -4) : '';
    const usable = usableProfiles();
    return (harness?.models || []).flatMap((entry) => {
        const profile = String(entry?.credential_profile_id || '');
        if (profile && ((pin && profile !== pin) || (usable && !usable.includes(profile)))) return [];
        const id = spelling(entry?.id || entry?.value || entry);
        const resolved = spelling(entry?.resolved_model);
        const basis = id === target ? 'exact' : resolved && resolved === target ? 'resolved'
            : base && (id === base || resolved === base) ? 'claude_1m_base' : '';
        return basis ? [{ entry, basis, profile }] : [];
    });
}

export const CLAUDE_BASE_QUALIFIER = 'Base model listed; access to the [1m] variant is checked by the engine at session start';

export function sessionModelOptions(harness, currentModel, { catalogKnown = true, snapshot = null, pin = '' } = {}) {
    const models = harness?.models || [];
    // Families as the card's status and effort caption judge them: the pin, else Auto's usable accounts. A read
    // list with none usable offers no family; an unread one lets the whole catalog name its families, no levels.
    const usable = pin ? null : usableProfilesOf(snapshot, harness);
    const offer = sessionModelFamilies(harness, pin, usable ? { profiles: usable } : {});
    const levelled = Boolean(pin) || Boolean(usable);
    // A family first, under its own name: its effort is the row's or the chat's. Every listed variant stays
    // choosable beneath it, for a level pinned in the model itself.
    const options = [
        { value: '', label: 'Engine default model' },
        ...offer.families.map((family) => ({ value: family.selector, label: family.name, meta: levelled
            && family.levels.length ? fmt('effort: {levels}', { levels: family.levels.join(' · ') }) : '' })),
        ...catalogModelOptions(models),
    ];
    if (isModelFamilySelector(currentModel) && (offer.state !== 'offered' || !offer.complete)
        && !options.some((option) => option.value === currentModel)) {
        options.push({ ...namedOption(currentModel, `{model} (${offer.state === 'unsupported' ? FAMILY_NOT_OFFERED : 'not checked'})`,
            { model: currentModel }), custom: true });
        return options;
    }
    if (currentModel) {
        const matches = sessionModelMatches(harness, currentModel, { snapshot, pin });
        const existing = options.find((option) => option.value === currentModel);
        const baseOnly = matches.length && matches.every((match) => match.basis === 'claude_1m_base');
        const known = harnessModelsKnown(harness, catalogKnown), state = !(known && matches.length) ? undiscovered(known)
            : baseOnly ? 'base model listed; variant checked at start' : '';
        const named = namedOption(currentModel, `{model}${state && ` (${state})`}`, { model: currentModel });
        if (existing && baseOnly && known) existing.label = named.label;
        if (!existing) options.push({ ...named, custom: !matches.length });
    }
    return options;
}

/** `labelled`: the select sits under a visible Account label, so options name the account alone. */
export function profileOptionsFor(profiles, savedPin, { accountsKnown = true, labelled = false, modelSource = false } = {}) {
    const say = (value, words, name) => namedOption(value, `${labelled ? '' : 'Account: '}${words}`, { account: name });
    const entries = (profiles || []).map(profileEntry).filter((profile) => profile.id);
    // A model source offers no new pin to an account it cannot serve; a saved one stays, saying why it cannot.
    const refused = modelSource ? refusedModelPin(entries, savedPin) : null;
    const options = [
        { value: '', label: labelled ? 'Automatic rotation' : 'Account: automatic rotation' },
        // The VALUE stays the id — it is what the setting stores and what pins the route. Only the label
        // speaks the owner's name for the account, with the stored id appended when they differ.
        ...entries.filter((profile) => !modelSource || servesModels(profile)).map((profile) => say(profile.id,
            `{account} (pinned)${profile.enabled ? '' : ' (disabled)'}`, `${profile.name}${profile.name !== profile.id ? ` · ${profile.id}` : ''}`)),
    ];
    if (savedPin && !options.some((option) => option.value === savedPin)) {
        options.push(say(savedPin, `{account} (${refused ? PIN_REFUSED : undiscovered(accountsKnown)})`, refused ? refused.name : savedPin));
    }
    return options;
}

export function selectHtml(attrs, groups, selected) {
    const options = (groups || []).map((group) => {
        const body = (group.options || []).map((option) => {
            const isSelected = option.value === selected ? ' selected' : '';
            const disabled = option.disabled ? ' disabled' : '';
            return `<option${option.authored ? ' data-i18n-authored' : ''} value="${escapeHtml(option.value)}"${isSelected}${disabled}>${escapeHtml(option.label)}</option>`;
        }).join('');
        return group.label
            ? `<optgroup label="${escapeHtml(group.label)}">${body}</optgroup>` : body;
    }).join('');
    return `<select class="ui-control" ${attrs}>${options}</select>`;
}

/** The options of a drawn select (`selectHtml`), to repaint one already on the page: its attributes and listeners stay. */
export const optionsOf = (html) => html.slice(html.indexOf('>') + 1, html.lastIndexOf('</select>'));

export function effortSelectHtml(attrs, selected, surfaceDefault = 'the chat range', defaultLabel = 'Auto (chat range)') {
    const options = [
        { value: '', label: defaultLabel },
        ...EFFORT_CHOICES.map((effort) => ({ value: effort, label: effort })),
    ];
    return selectHtml(
        `${attrs} title="Preferred reasoning effort — default: ${escapeHtml(surfaceDefault)}"`,
        [{ label: '', options }],
        selected || '',
    );
}

export function describeExecutionEvidence(entry) {
    if (!entry || typeof entry !== 'object') return '';
    if ('requested_model' in entry || 'applied_model' in entry) {
        const parts = [];
        const route = String(entry.route || '');
        if (route) parts.push(route === 'api_model' ? tx('API model') : fmt('{program} session', { program: route }));
        // Last-actual evidence is APPLIED telemetry only. Older receipts may
        // retain the requested route while omitting what the harness actually
        // served; never dress that requested value up as execution truth.
        const model = String(entry.applied_model || '');
        if (model) parts.push(model);
        else if (entry.requested_model) parts.push(tx('model not disclosed'));
        const account = String(entry.applied_profile || '');
        if (account) parts.push(fmt('account {account}', { account }));
        const when = formatRelativeAge(Date.parse(entry.ts || ''), 'just now');
        const processing = processingExecutionText(entry.processing);
        if (processing) parts.push(tx(processing));
        if (when) parts.push(tx(when));
        if (entry.outcome) parts.push(`${tx(entry.outcome)}${entry.failure_code ? ` (${entry.failure_code})` : ''}`);
        if (entry.fallback?.model) parts.push(fmt('fallback replied: {model}', { model: entry.fallback.model }));
        if ('occurred_at' in entry) parts.push(entry.occurred_at || `observed ${entry.observed_at || entry.ts}; occurrence time unknown`);
        return parts.join(' · ');
    }
    const effective = entry.effective || entry;
    const parts = [];
    const route = String(effective.route || effective.kind || '');
    if (route.startsWith(ROUTE_KIND_AGENT_SESSION)) {
        const harness = route.slice(ROUTE_KIND_AGENT_SESSION.length).replace(/^:/, '')
            || splitSessionTarget(effective.target_id || '').harness;
        parts.push(harness ? fmt('{program} session', { program: harness }) : tx('agent session'));
    } else if (route) {
        parts.push(tx('API model'));
    }
    if (effective.model) parts.push(String(effective.model));
    const account = effective.credential_profile_id || effective.profile_id;
    if (account) parts.push(fmt('account {account}', { account }));
    if (effective.access) parts.push(tx(`access ${effective.access}`));
    const when = formatRelativeAge(Date.parse(entry.ts || ''), 'just now');
    const processing = processingExecutionText(effective.processing || entry.processing);
    if (processing) parts.push(tx(processing));
    if (when) parts.push(tx(when));
    return parts.join(' · ');
}
