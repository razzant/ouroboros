import { APP_SETTINGS_ORIGIN, apiClient, withinRequestLifetime } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { saveCheckerSettings, saveSafetyLevel, saveSafetyRules } from './consciousness_api.js';
import { CONFIRMATION_FIELD, confirmRecipients, withRecipients } from './recipient_disclosure.js';
import { isDoorId, settingsDoorName } from './settings_pages.js';
import { doorSignHtml } from './page_icons.js';
import { CLAUDE_USAGE_NOTICE, rowById } from './settings_rows.js';
import { errorWords, escapeHtmlAttr, setResult, setRowMeta } from './ui_primitives.js';
import { fmt, tx } from './i18n.js';
import { API_CHOICE_PREFIX, connectionParts, optionsOf, parseModelSource, routeChoiceGroups, selectHtml } from './route_editor_primitives.js';
import { apiRouteParts, failureSentence } from './harness_presentation.js';

/** Read the complete custom-key draft, including blank and removed rows. No paint. */
export function readCustomSecretDraft(root) {
    return Array.from(root.querySelectorAll('[data-custom-secret-row]'), (row) => {
        const input = row.querySelector('[data-custom-secret-value]');
        return {
            key: row.querySelector('[data-custom-secret-key]')?.value || '',
            value: input?.value || '',
            appliedValue: input?.dataset.appliedValue || '',
            originalKey: row.dataset.originalKey || '',
            clear: input?.dataset.forceClear === '1',
            removed: row.dataset.removeCustomSecret === '1',
        };
    });
}

/** Compile the existing custom-key wire shape and return every local error. */
export function collectCustomSecretDraft(rows, knownKeys = []) {
    const values = {};
    const errors = [];
    const known = new Set(knownKeys);
    const seen = new Map();
    rows.forEach((row, index) => {
        const key = row.key.trim().toUpperCase();
        const fail = (message, field = 'key') => errors.push({ index, field, message });
        if (row.removed) {
            if (row.originalKey) values[row.originalKey] = '';
            return;
        }
        if (!key) fail('Enter a key name, or remove this row.');
        else if (!/^[A-Z][A-Z0-9_]{2,}$/.test(key)) fail('Use at least three letters, numbers or underscores, starting with a letter.');
        else if (key.startsWith('OUROBOROS_') || known.has(key)) fail('This name is a built-in setting. Use its existing field.');
        else if (seen.has(key)) {
            fail(`Duplicate key ${key}. Keep one row for this key.`);
            errors.push({ index: seen.get(key), field: 'key', message: `Duplicate key ${key}. Keep one row for this key.` });
        } else if (row.originalKey && key !== row.originalKey && row.value === row.appliedValue && !row.clear) {
            fail('Enter a value for the new key, or keep the saved name.', 'value');
        } else if (row.clear) values[key] = '';
        else if (row.value && row.value !== row.appliedValue) values[key] = row.value;
        else if (!row.originalKey) fail('Enter a value for this key, or remove this row.', 'value');
        if (key) seen.set(key, index);
    });
    return { values, errors };
}

/** A Settings action in flight: disabled and announced busy, the same for Save and a key's Test. */
export function setButtonBusy(button, busy) {
    if (!button) return;
    button.disabled = busy;
    if (busy) button.setAttribute('aria-busy', 'true');
    else button.removeAttribute('aria-busy');
}

/** Saved/unsaved/unknown are server receipts, never inferred from HTTP success. */
export function settingsWriteFailure(error, label = 'Settings') {
    const receipt = error?.body || error?.payload;
    const detail = error?.message || String(error);
    if (receipt?.saved === true) return { unknown: false, text: `${label} was saved, but a later step failed: ${detail}` };
    if (receipt?.saved === false) return { unknown: false, text: `${label} was not changed: ${detail}` };
    return { unknown: true, text: `${label} outcome is unknown: ${detail}` };
}

const SEARCH_GAPS = { no_credentials: 'no API key', package_missing: 'package not installed', legacy_openai_base_url: 'OPENAI_BASE_URL is set' };

/** The web search preview in owner words: the sources in the order they are tried (each named by `name`, the
 *  Source select's own word for its id) and a saved model a source ignores stay in the main line; the models, the
 *  sources not available now and the credential note are Details. */
export function webSearchPreviewWords(data, name = (id) => id) {
    if (data?.error) return { main: String(data.error), details: '' };
    const legs = data?.legs || [];
    const deepseekKey = (leg) => (leg.connection ? `connection ${leg.connection}` : 'built-in key');
    const unapplied = data?.source === 'deepseek'
        ? ` ${name('deepseek')} takes no model, so the saved model ${data.unapplied_model} is not applied.`
        : ` No built-in search serves the saved model ${data?.unapplied_model}; Auto uses the recommended models.`;
    const ignored = data?.ignored_legacy_model ? ` Anthropic does not apply the saved model ${data.ignored_legacy_model}; edit Source or Model to change it.`
        : data?.unapplied_model ? unapplied : '';
    // provider_default names the source's recommended model (search_routes.SEARCH_MODELS), not the owner's.
    // DeepSeek takes no model, so its leg names the key it uses instead: a named connection, or the built-in key.
    const models = legs.filter((leg) => leg.model || leg.source === 'deepseek')
        .map((leg) => (leg.source === 'deepseek' ? `${name(leg.source)} · ${deepseekKey(leg)}`
            : `${name(leg.source)} · ${leg.model}${leg.model_source === 'provider_default' ? ' (recommended)' : ''}`));
    const unavailable = (data?.unavailable || [])
        .map((leg) => (leg.source === 'deepseek' && leg.unavailable_reason === 'no_credentials'
            ? `${name(leg.source)} ${deepseekKey(leg)} (not configured)`
            : `${name(leg.source)} (${SEARCH_GAPS[leg.unavailable_reason] || 'not ready'})`));
    return {
        main: `${legs.length ? `Uses ${legs.map((leg) => name(leg.source)).join(', then ')}.` : 'No search source is ready.'}${ignored}`,
        details: [models.length ? `${models.join('; ')}.` : '', unavailable.length ? `Not available now: ${unavailable.join(', ')}.` : '',
            'Uses saved account credentials.'].filter(Boolean).join(' '),
    };
}

/* The one Settings section recipe (DESIGN.md principle 7; the 06.11 convergence): a title, one authored lead in
   owner words, right under it the one Details disclosure that holds the section's former copy unchanged (so it opens
   next to the line it explains, not screens below in a long section), then the controls. Quiet actions dock in the title row. Every page's sections come from here, so they
   read as one scheme. `titleId` lets a lone control name itself by the title; `card: false` is a section
   that already sits inside a card (setup's step), which a second card would outline (DESIGN principle 2). */
export function settingsSection({ title, lead = '', details = '', body = '', actions = '', id = '', titleId = '', className = '', attrs = '', card = true }) {
    const h3 = `<h3${titleId ? ` id="${titleId}"` : ''}>${title}</h3>`;
    const head = actions ? `<div class="settings-section-head">${h3}<div class="settings-toolbar">${actions}</div></div>` : h3;
    return `
        <div class="form-section${card ? ' ui-card' : ''}${className ? ` ${className}` : ''}"${id ? ` id="${id}"` : ''}${attrs ? ` ${attrs}` : ''}>
            ${head}
            ${lead ? `<p class="settings-section-lead">${lead}</p>` : ''}
            ${details ? `<details class="ui-disclosure settings-section-details"><summary>Details</summary><div class="settings-section-copy">${details}</div></details>` : ''}
            ${body}
        </div>`;
}

/* ---- Rows that save themselves (settings_rows.js describes a row; this draws it and is its one writer) ------------
   A row's write in flight, the value waiting behind it and its last outcome live here, keyed by row id, never in the
   page's DOM: a page torn down before the answer and bound again shows what happened and sends nothing twice. */

let lastSettings = null;         // the last GET /api/settings with landed row receipts projected in place
let lastSettingsRead = null;     // the accepted GET alone: a form needs its values and revisions from the same read
let requestOrder = 0, acceptedReadOrder = 0;
let settingsEpoch = 0;           // a read that started before a newer read or write never puts an old document back
let settingsFlight = null;       // only an in-flight read of the shared document, never a page-owned signal
let readFailed = false;          // the newest shared read failed; only cold rows return to Reading… on another attempt
const ROW_STATES = new Map();    // row id -> write queue, outcome and draft
const BOUND = new Map();         // row id -> the painters of that row on screen
const ENTRY_QUEUES = new Map();  // list key -> the tail of its entry writes
const HOST_STATES = new Map();   // host codec -> its last snapshot (`state`: on, off, or why it is neither)
const SETTINGS_READS = new Set();
const INTERVAL_WRITES = new Map();  // saved subject -> latest interval press and the timed-out choices still able to land

/** Follow accepted full reads, optionally retiring facts on a genuine failure of the latest shared read. */
export function onSettingsRead(listener, failed) {
    const subscription = { listener, failed };
    SETTINGS_READS.add(subscription);
    if (readFailed) failed?.();
    return () => SETTINGS_READS.delete(subscription);
}

// A settled Models row is metadata. Only an unresolved job needs the write proof and a live editor's callback.
const rowDescriptor = (row) => row.codec === 'modelKeys' ? { id: row.id, keys: row.keys, receiptKeys: row.receiptKeys,
    codec: row.codec, roleOptions: row.roleOptions } : row;

function rowState(row) {
    if (!ROW_STATES.has(row.id)) {
        ROW_STATES.set(row.id, { row: rowDescriptor(row), busy: false, job: null, waiting: null, outcome: null, seen: false, typed: null, unit: null, reread: false, sent: undefined });
    }
    return ROW_STATES.get(row.id);
}
const repaintRow = (id) => BOUND.get(id)?.forEach((paint) => paint());
const repaintAll = () => BOUND.forEach((paints) => paints.forEach((paint) => paint()));

// The composer's list and the circle and place Model fields learn the tiers and keys from the newest document
// (model_catalog_store.js): a read, or a row's landed write.
const announce = (data) => globalThis.document?.dispatchEvent?.(new CustomEvent('settings-document:applied', { detail: data }));

const getDocument = (signal) => apiClient.settings(signal);
// Costs owns its read's lifetime and sees the transport's own error. Shared and comparison reads have no page owner.
const fetchSettings = (signal) => signal ? getDocument(signal) : withinRequestLifetime(getDocument);

/** A comparison could not be made; no write was attempted on this read. */
export class SettingsComparisonError extends Error {
    constructor(cause) {
        super('Settings could not be read. Save again.', { cause });
        const { text, details } = errorWords(cause);
        this.details = details || text;
    }
}

/** A writer's comparison observation, not a new display document. Its own response and tokens are inseparable;
 *  only a later-started accepted GET can supersede it. The conditional writer checks the tokens at commit. */
async function readSettingsForWrite() {
    const start = ++requestOrder;
    const newer = () => acceptedReadOrder > start ? lastSettingsRead : null;
    try {
        const comparison = await fetchSettings();
        return newer() || comparison;
    } catch (error) {
        const accepted = newer();
        if (accepted) return accepted;
        throw new SettingsComparisonError(error);
    }
}

/** A fresh read by default; passive displays can join the latest in-flight read of the same document. A signal owns
 *  its request, never joins, and an explicit read can supersede a pending passive read. */
export async function readSettings({ signal = null, acceptedOnly = false, join = false } = {}) {
    if (join && !signal && settingsFlight?.epoch === settingsEpoch) {
        const { data, accepted } = await settingsFlight.result;
        return acceptedOnly && !accepted ? null : data;
    }
    const epoch = signal ? settingsEpoch : ++settingsEpoch;  // `signal`: a page's own end of this read; it takes its place in the order only when it lands
    const result = readSettingsDocument(epoch, ++requestOrder, signal);
    if (!signal) settingsFlight = { epoch, result };
    try {
        const { data, accepted } = await result;
        return acceptedOnly && !accepted ? null : data;
    } finally { if (settingsFlight?.result === result) settingsFlight = null; }
}

async function readSettingsDocument(epoch, order, signal) {
    if (readFailed && !signal) { readFailed = false; if (!lastSettings) repaintAll(); }
    const data = await fetchSettings(signal).catch((error) => {
        // A page-owned failure can answer a cold row, but cannot retire another page's accepted facts.
        if (!signal?.aborted && error?.name !== 'AbortError' && epoch === settingsEpoch) {
            if (!lastSettings || !signal) readFailed = true;
            if (!lastSettings) repaintAll();
            if (!signal) SETTINGS_READS.forEach(({ failed }) => failed?.());
        }
        throw error;
    });
    if (signal && (signal.aborted || epoch !== settingsEpoch)) throw signal.reason ?? new DOMException('A newer read or write came first', 'AbortError');
    // A failure supplies no document. Cold pages still take the first successful read, whoever started it.
    if (epoch !== settingsEpoch && lastSettings) return { data, accepted: false };
    if (signal) settingsEpoch += 1;
    readFailed = false;
    lastSettings = lastSettingsRead = data;
    acceptedReadOrder = order;
    announce(data);
    ROW_STATES.forEach((state) => {
        if (state.readbackUnknown && confirmsRowRead(data, state.row)) state.readbackUnknown = false;
        if (state.row.codec === 'modelKeys') {
            if (state.outcome?.needsRead) state.outcome.needsRead = false;
            if (!state.busy) confirmModelWrite(state.row.id, data);
            return;
        }
        if (state.busy || state.outcome?.state !== 'unknown' || !showsWrite(data, state.sent)) return;
        settlePair(state, state.sent.pair);
        Object.assign(state, { outcome: { ...state.outcome, state: 'saved', message: '', details: '' }, reread: false, typed: null, seen: false });
    });
    repaintAll();
    SETTINGS_READS.forEach(({ listener }) => listener(data));
    return { data, accepted: true };
}
let firstRead = null;  // writes that come before any read wait on one read
const ensureRead = () => (firstRead ||= readSettings().catch(() => null).finally(() => { firstRead = null; }));

/** Settings for ordinary row painters, including landed row receipts; null before any read. */
export const settingsSnapshot = () => lastSettings;
/** The last accepted full read, without the row writer's later projections. */
export const settingsReadSnapshot = () => lastSettingsRead;
export const settingReadbackUnknown = (id) => Boolean(ROW_STATES.get(id)?.readbackUnknown);
/** Keep a failed confirmation read actionable even when a previous document still supplies the visible settings. */
export const settingsReadMessage = (needsRead = false, pendingWrite = false) => {
    if (readFailed && (!lastSettings || needsRead || pendingWrite)) return 'Could not be read';
    return lastSettings && !needsRead ? '' : 'Reading…';
};
/** Paint `paint` with the bound rows of `id`, for a row a page draws by hand (the Agents switch, Your rules): when a
 *  read lands, when the newest first read fails, when a read starts again. Answers its disposer. */
export function paintWithRow(id, paint) {
    if (!BOUND.has(id)) BOUND.set(id, new Set());
    BOUND.get(id).add(paint);
    return () => BOUND.get(id)?.delete(paint);
}

/** Forget every row's standing and the last read (a signed-out page, a test). */
export function forgetSettingRows() {
    lastSettings = lastSettingsRead = null;
    settingsEpoch += 1;
    settingsFlight = null;
    readFailed = false;
    firstRead = null;
    [ROW_STATES, BOUND, ENTRY_QUEUES, HOST_STATES, SETTINGS_READS, INTERVAL_WRITES].forEach((map) => map.clear());
}

/** What the setup contract already says about a row's control (`control.from: 'setup:<name>'`): an option list such
 *  as `runtimeModes`, or the bounds of a field such as `totalBudget`. The row's own words win. */
function contractOf(from) {
    const name = String(from || '').replace(/^setup:/, '');
    const contract = lastSettings?._meta?.setup_contract || {};
    if (!name) return {};
    if (Array.isArray(contract[name])) {
        return { options: contract[name].map((option) => ({ value: option.value, label: option.buttonLabel || option.label })) };
    }
    const field = Object.values(contract).flat().find((item) => item?.stateKey === name);
    return field ? { min: field.min, max: field.max, step: field.step } : {};
}
const controlOf = (row) => ({ ...contractOf(row.control?.from), ...row.control });
const isTyped = (row) => ['number', 'text', 'secret', 'pair'].includes(row.control?.kind);
/** The unit a row's fields read in. A row that declares `units` (the largest first, the stored unit last, each with its
 *  factor and its fields' names) shows the first in which every value is whole, so nothing is rounded for the eye; a
 *  value not read yet shows in the first. Its value, write, receipt and Undo stay in the stored unit. */
function unitOf(control, values) {
    const whole = ({ factor }) => [].concat(values).every((value) => value === undefined || value === null || value === ''
        || Number.isInteger(Number(value) / factor));
    return control.units?.find(whole) || control.units?.at(-1) || null;
}
/** A stored value as a field's text in `unit` (as stored without one). */
const inUnit = (unit, value) => (unit && unit.factor !== 1 && value !== '' && value !== null && Number.isFinite(Number(value))
    ? String(+(Number(value) / unit.factor).toFixed(2)) : String(value ?? ''));
export const truthy = (value) => value === true || /^(true|1|yes|on)$/i.test(String(value ?? '').trim());
const isUnlimited = (value) => String(value ?? '').trim().toLowerCase() === 'unlimited';
const showsUnlimitedBudget = (control, value) => control.nonPositiveIsUnlimited && Number.isFinite(value) && value <= 0;

function currentValue(row, settings = lastSettings) {
    const codec = CODECS[row.codec];
    if (codec?.read) return codec.read(settings, row);
    if (!settings) return undefined;
    return row.keys.length > 1 ? row.keys.map((key) => settings[key]) : settings[row.keys[0]];
}

/** The keys a row writes: `only` keeps the edited bounds, or the keys an Undo receipt names. */
function bodyOf(row, value, only = null) {
    const codec = CODECS[row.codec];
    const body = codec?.body ? codec.body(value, row)
        : row.keys.length > 1 ? Object.fromEntries(row.keys.map((key, i) => [key, value?.[i]])) : { [row.keys[0]]: value };
    (only ? row.keys.filter((key) => !only.includes(key)) : []).forEach((key) => { delete body[key]; });
    return body;
}

/** Whether a read shows the value a write sent. An entry of a list or a map is the same when every field is: a field a
 *  read masks (a key's secret) never equals the value typed, so such a write stays unconfirmed. */
function sameValue(a, b) {
    if (Array.isArray(a) || Array.isArray(b)) {
        return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((value, i) => sameValue(value, b[i]));
    }
    if (a === undefined || a === null || b === undefined || b === null) return a === b;
    if (typeof a === 'object' || typeof b === 'object') {
        return typeof a === 'object' && typeof b === 'object'
            && [...new Set([...Object.keys(a), ...Object.keys(b)])].every((key) => sameValue(a[key], b[key]));
    }
    const [x, y] = [String(a).trim(), String(b).trim()];
    return x === y || (x !== '' && y !== '' && Number(x) === Number(y));
}

// When a change applies is the server's fact (`_meta.effects`); the client keeps no table of keys. A key the map does
// not name (an older server) applies to new tasks, the server's own default; several keys take the latest of them.
const EFFECT_ORDER = ['now', 'next_call', 'next_wake', 'next_task', 'next_task_engine', 'local_model', 'restart'];
const EFFECT_WORDS = {
    next_call: 'applies from the next model call', next_wake: 'applies from the next wake', next_task: 'applies to new tasks',
    next_task_engine: 'applies to new tasks and when Ouroboros next starts Claudexor (Restart Claudexor or quit and reopen)',
    restart: 'applies after restart', local_model: 'applies when the local model is restarted',
};
function effectOf(row) {
    const effects = lastSettings?._meta?.effects || {};
    const ranks = row.keys.map((key) => (EFFECT_ORDER.includes(effects[key]) ? EFFECT_ORDER.indexOf(effects[key]) : 3));
    return EFFECT_ORDER[ranks.length ? Math.max(...ranks) : 3];
}

/** The server's answer to a write that landed, as an Outcome. `changes` is the receipt (old, new, token per key);
 *  without it (an older server, `receipt: 'unavailable'`) the outcome carries no old value and no token. */
function savedOutcome(row, value, data = {}) {
    const base = { effect: effectOf(row), withheld: '', message: (data?.warnings || []).join(' '), code: '',
        references: Array.isArray(data?.connection_references) ? data.connection_references : [] };
    const ignored = data?.ignored_keys;
    if (row.keys.some((key) => (Array.isArray(ignored) ? ignored.includes(key) : Boolean(ignored && Object.hasOwn(ignored, key))))) {
        return { ...base, state: 'refused', code: 'ignored_key', message: tx('This setting is not changed from here.') };
    }
    const changes = data?.changes && typeof data.changes === 'object' ? data.changes : null;
    const entries = row.keys.map((key) => changes?.[key] || null);
    const receipt = entries.some(Boolean);
    const noChange = data?.no_changes === true || (changes && !receipt && data.receipt !== 'unavailable');
    const outcome = { ...base, state: noChange ? 'unchanged' : 'saved', code: noChange ? 'no_changes' : '',
        withheld: entries.find((entry) => entry?.withheld)?.withheld || '' };
    if (row.codec === 'modelKeys') outcome.changes = changes;
    if (typeof data.connection_edit === 'string') outcome.connectionEdit = data.connection_edit;
    if (receipt && !outcome.withheld) {
        // A key the receipt does not name did not change: it was what the last read showed, and nothing of it landed.
        const now = currentValue(row);
        const side = (name) => entries.map((entry, i) => (entry ? entry[name] : name === 'old' ? now?.[i] ?? value?.[i] : undefined));
        [outcome.old, outcome.new] = row.keys.length > 1 ? [side('old'), side('new')] : [entries[0].old, entries[0].new];
        outcome.unset = row.keys.filter((_, i) => entries[i]?.undo_unset ?? (entries[i]?.old_absent === true));
    }
    // A guarded dependency can move without being in the POST (a retained tier's fill, for example).
    const tokens = Object.fromEntries((row.receiptKeys || row.keys).map((key) => [key, changes?.[key]?.token])
        .filter(([, token]) => typeof token === 'string' && token));
    if (Object.keys(tokens).length) outcome.token = (row.receiptKeys || row.keys.length > 1) ? tokens : tokens[row.keys[0]];
    // The proof of this change's inverse, where its old value is one no new save may write (Undo sends it back).
    const proofs = Object.fromEntries(row.keys.map((key, i) => [key, entries[i]?.undo]).filter(([, proof]) => proof));
    if (Object.keys(proofs).length) outcome.undo = proofs;
    const running = data?.restart_state?.running;
    if (running && Object.hasOwn(running, row.keys[0])) outcome.running = running[row.keys[0]];
    return outcome;
}

/** A write that threw, through `settingsWriteFailure`: saved with a failed after-step, refused, or unknown; a 409
 *  `settings_changed_elsewhere` is its own state. The raw text is kept only where it says more than the sentence. */
function failureOutcome(row, value, error) {
    const body = error?.body || error?.payload || {};
    const code = String(body.code || body.reason_code || '');
    const words = errorWords(error), said = failureSentence(error);
    const bare = (text) => String(text || '').replace(/[.\s]+$/, '');
    const details = bare(words.details) && bare(words.details) !== bare(words.text) ? words.details : '';
    const base = { effect: effectOf(row), withheld: '', message: said, details, code };
    if (error?.status === 409 && code === 'settings_changed_elsewhere') return { ...base, state: 'changed_elsewhere',
        code: body.reason_code || code, refusedBeforeWrite: body.saved === false };
    if (settingsWriteFailure(error).unknown) return { ...base, state: 'unknown' };
    if (body.saved !== true) return { ...base, state: 'refused' };
    const failed = body.post_commit_failed ? fmt('The {step} step failed afterwards.', { step: body.post_commit_failed }) : said;
    return { ...savedOutcome(row, value, body), state: 'saved_then_failed', message: failed, details: words.details || words.text, code };
}

const refusal = (row, message, code = 'invalid_value') => ({ state: 'refused', effect: effectOf(row), withheld: '', message, code });  // `message` is said already
const unchanged = (row) => ({ state: 'unchanged', effect: effectOf(row), withheld: '', message: '', code: '' });
// A declined confirmation cannot retire the fields of an explicit form.
const declined = (row) => row.codec === 'modelKeys' || row.keepDraftOnDecline
    ? refusal(row, tx('Confirmation was cancelled.'), 'confirmation_declined') : unchanged(row);

async function attempt(row, value, call) {
    try { return savedOutcome(row, value, await call()); } catch (error) {
        return error?.declined ? declined(row) : failureOutcome(row, value, error);
    }
}
// A save the server answers with what it sends to a server engine asks with its preview, then goes again with the
// owner's answer (recipient_disclosure.js); `ask` is the shared confirm dialog.
const answered = (send, ask) => withRecipients(send, { ask: (preview) => confirmRecipients({ preview, dialog: ask }) });
const saveAsApp = (body) => apiClient.saveSettings(body, { headers: APP_SETTINGS_ORIGIN });

// An owner endpoint (or the desktop's bridge) answers `ok: true` once it wrote; any other answer wrote nothing.
function ownerResult(result, fallback) {
    if (result?.ok === true) return result;
    throw Object.assign(new Error(result?.error || fallback), { body: { saved: false, ...(result || {}) } });
}

/** The owner's Access write: every surface writes through the one owner endpoint (it asks in CONFIRMS.raiseAccess). */
export async function saveRuntimeMode(mode) {
    return ownerResult(await apiClient.ownerRuntimeMode(mode), 'Access could not be changed.');
}

/** Reviewed-skill auto-grant: the desktop's own bridge asks and writes where it exists, else the owner endpoint. */
export async function saveAutoGrant(enabled) {
    const bridge = globalThis.window?.pywebview?.api?.request_auto_grant_reviewed_skills_change;
    return ownerResult(bridge ? await bridge(Boolean(enabled)) : await apiClient.ownerAutoGrant(Boolean(enabled)),
        'Reviewed-skill auto-grant change was cancelled.');
}

/** Main's context mode, through its owner endpoint. */
export async function saveContextMode(mode) {
    return ownerResult(await apiClient.ownerContextMode(mode), 'Context mode change failed.');
}

// A host control answers its own snapshot; the row shows the last one it saw.
const hostCodec = (get, set) => ({
    host: true, get, set,
    read: (settings, row) => { const snapshot = HOST_STATES.get(row.codec); return snapshot ? snapshot.state === 'on' : undefined; },
});

/** How a row's value is read and sent when it is not "one key equals one value". */
export const CODECS = {
    bool: { read: (settings, row) => (settings ? truthy(settings[row.keys[0]]) : undefined), body: (value, row) => ({ [row.keys[0]]: truthy(value) }) },
    autostart: hostCodec(() => apiClient.desktopAutostart(), (on) => apiClient.setDesktopAutostart(on)),
    background: hostCodec(() => apiClient.desktopBackground(), (on) => apiClient.setDesktopBackground(on)),
};

async function readHost(row) {
    try { HOST_STATES.set(row.codec, await CODECS[row.codec].get()); } catch { /* the row stays as it was drawn */ }
    repaintRow(row.id);
}

// A failed host write reads the host again, because a refusal may land between two writes (settings_autostart.js).
async function hostWrite(row, value) {
    const codec = CODECS[row.codec];
    const wanted = value ? 'on' : 'off';
    const outcome = (snapshot) => {
        HOST_STATES.set(row.codec, snapshot);
        return snapshot?.state === wanted ? { state: 'saved', effect: 'now', withheld: '', new: Boolean(value), message: '', code: '' }
            : { ...refusal(row, tx(snapshot?.reason || 'This computer did not change it.'), 'host_refused'), effect: 'now' };
    };
    try { return outcome(await codec.set(Boolean(value))); } catch (error) {
        try {
            const after = outcome(await codec.get());
            return after.state === 'saved' ? after : { ...after, message: failureSentence(error) };
        } catch { return { state: 'unknown', effect: 'now', withheld: '', message: failureSentence(error), code: '' }; }
    }
}

const preconditionOf = (row, token) => (!token ? null : typeof token === 'string' ? { [row.keys[0]]: token } : token);

/** Every way a row is written. Each answers an Outcome and never throws. */
export const WRITERS = {
    generic(row, value, { ifUnchanged = '', unset = [], only = null, undo = null, ask = openConfirmDialog } = {}) {
        const precondition = preconditionOf(row, ifUnchanged);
        const body = { ...bodyOf(row, value, only), ...(precondition ? { if_unchanged: precondition } : {}) };
        if (row.roleOptions) body.role_options = row.roleOptions;
        if (unset.length) {
            unset.forEach((key) => { delete body[key]; });
            body.unset = unset;
        }
        const proofs = Object.entries(undo || {}).filter(([key]) => Object.hasOwn(body, key));
        if (proofs.length) body.undo = Object.fromEntries(proofs);
        return attempt(row, value, () => answered((answer) => saveAsApp(answer ? { ...body, [CONFIRMATION_FIELD]: answer } : body), ask));
    },
    // Checker keys and their companions use the owner transaction. A change that leaves no reviewer asks first,
    // then the same settings go again with the owner's confirmation.
    async checker(row, value, { ifUnchanged = '', only = null, ask = openConfirmDialog } = {}) {
        const send = (allowEmptyReviewPool) => attempt(row, value, () => answered((answer) => saveCheckerSettings(
            bodyOf(row, value, only), { allowEmptyReviewPool, ifUnchanged: preconditionOf(row, ifUnchanged),
                headers: APP_SETTINGS_ORIGIN, recipientConfirmation: answer, roleOptions: row.roleOptions }), ask));
        const outcome = await send(false);
        if (outcome.code !== 'empty_review_pool') return outcome;
        return (await CONFIRMS.emptyReviewPool(row, outcome, null, ask)) ? send(true) : declined(row);
    },
    runtimeMode: (row, value) => attempt(row, value, () => saveRuntimeMode(value)),
    autoGrant: (row, value) => attempt(row, value, () => saveAutoGrant(truthy(value))),
    contextMode: (row, value) => attempt(row, value, () => saveContextMode(value)),
    safetyMode: (row, value) => attempt(row, value, () => saveSafetyLevel(value,
        row.keys[0] === 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE' ? 'consciousness' : 'your_work', { headers: APP_SETTINGS_ORIGIN })),
    // Your rules: the owner's text through its own audited endpoint (the page's Save, settings_safety.js).
    safetyRules: (row, value) => attempt(row, value, () => saveSafetyRules(value, { headers: APP_SETTINGS_ORIGIN })),
    language: (row, value) => attempt(row, value, () => apiClient.saveUiLanguage(String(value ?? ''))),
    host: hostWrite,
    // A device-local store (theme, size, notifications): its codec's `write` applies at once on this device.
    async device(row, value) {
        try {
            await CODECS[row.codec].write(value, row);
            return { state: 'saved', effect: 'now', withheld: '', new: value, message: '', code: '' };
        } catch (error) { return { ...refusal(row, failureSentence(error), 'device_refused'), effect: 'now' }; }
    },
};
// Only these writers' endpoints take `if_unchanged`, so only their rows offer Undo.
export const GUARDED_WRITERS = new Set(['generic', 'checker']);

/** Rows a page leaves out: each reads the last settings document. */
export const HIDDEN_WHEN = {
    managedDeployment: (settings) => Boolean(settings?._meta?.policy_state?.deployment),
};

const optionRank = (row, value) => (controlOf(row).options || []).findIndex((option) => String(option.value) === String(value));
/** The word an empty field says its state in, of a pair by its side; '' for a field that may not be left empty. */
const emptyOf = (control, index = 0) => (Array.isArray(control.empty) ? control.empty[index] : control.empty) || '';

function valueWords(row, value) {
    const control = controlOf(row);
    if (showsUnlimitedBudget(control, value)) return 'no limit';
    const unit = unitOf(control, value);
    if (unit) {  // "5 to 120 min", "5 min to no limit"
        const parts = [].concat(value).map((part) => inUnit(unit, part));
        return parts.every(Boolean) ? `${parts.join(' to ')} ${unit.unit}`
            : parts.map((part, i) => part ? `${part} ${unit.unit}` : emptyOf(control, i) || 'empty').join(' to ');
    }
    if (Array.isArray(value)) return value.map((part) => valueWords(row, part)).join(' to ');
    if (control.noLimit && isUnlimited(value)) return 'no limit';
    const words = (control.options || []).find((option) => String(option.value) === String(value))?.label ?? String(value ?? '');
    // An empty value is said in a word, the row's own (`control.empty`) where it has one: "was none", never "was ".
    return words === '' ? control.empty || 'empty' : words;
}

/** A former free-text setting belongs to raw Details, not to a sentence sent for translation. */
function rawValueWords(row, value) {
    const control = controlOf(row);
    if (control.kind !== 'text' || value == null || value === '' || optionRank(row, value) >= 0
            || (control.noLimit && isUnlimited(value))) return null;
    return valueWords(row, value);
}

/** The changes that ask first. Each answers whether to go on; a change that needs no question answers true at once. */
export const CONFIRMS = {
    async raiseAccess(row, next, current, ask = openConfirmDialog) {
        if (optionRank(row, next) <= optionRank(row, current)) return true;
        // The desktop's bridge is confirmation only; every surface then writes through the one owner endpoint.
        const native = globalThis.window?.pywebview?.api?.confirm_runtime_mode_change;
        if (native) return (await native(next))?.confirmed === true;
        return ask({ title: 'Raise Access',
            body: `Raise Access from ${valueWords(row, current)} to ${valueWords(row, next)}? The change takes effect after restart.`,
            confirmLabel: 'Raise Access' });
    },
    lowerSafety(row, next, current, ask = openConfirmDialog) {
        // A pending initialization can go either way. Anything below either known level still asks first.
        const held = (row.pendingCoverage || []).reduce((high, value) => optionRank(row, value) > optionRank(row, high) ? value : high, current);
        if (optionRank(row, next) >= optionRank(row, held)) return true;
        const name = String(row.name || '').toLowerCase();
        const choice = row.pendingCoverage
            ? `The level for ${name} could be ${valueWords(row, held)}. Set it to ${valueWords(row, next)}? This may lower coverage.`
            : `Lower the safety level for ${name} from ${valueWords(row, current)} to ${valueWords(row, next)}?`;
        return ask({ title: 'Lower a safety level',
            body: `${choice}\n\n`
                + 'It changes which steps a second model reads first; what Ouroboros may edit is set by Access. Logs can show when a check is skipped, but not every unchecked step has a log entry.',
            confirmLabel: 'Lower the level', danger: true });
    },
    openNetwork(row, next, current, ask = openConfirmDialog) {
        const host = String((Array.isArray(next) ? next[0] : next) ?? '').trim();
        if (!host || /^(localhost|127\.|::1$|\[::1\]$)/i.test(host)) return true;
        return ask({ title: 'Open to the network',
            body: 'Other devices on your network will reach Ouroboros with the network password. The change takes effect after restart.',
            confirmLabel: 'Open to the network' });
    },
    autoGrantOn(row, next, current, ask = openConfirmDialog) {
        // The desktop's bridge asks in its own dialog when it writes (saveAutoGrant).
        if (!truthy(next) || globalThis.window?.pywebview?.api?.request_auto_grant_reviewed_skills_change) return true;
        return ask({ title: 'Give reviewed skills their keys?',
            body: 'A skill gets the keys and permissions it asks for after a review of exactly that version.',
            confirmLabel: 'Turn on' });
    },
    claudeSourceOn(row, next, current, ask = openConfirmDialog) {
        if (!truthy(next) || truthy(current)) return true;
        // One paragraph per condition: the dialog's body keeps its line breaks.
        return ask({ title: 'Offer Claude Code as a model source?', body: [
            'For your own use on this computer, only if Anthropic\'s terms allow it for your account: Ouroboros has '
                + 'no confirmation that they do.',
            'Main shares your plan limits with Claude Code agents and reviews. Claude Code may retry and use more '
                + 'quota. ' + CLAUDE_USAGE_NOTICE,
            'Every client of this Claudexor with its token can use it, through a tunnel too.',
            'Chats and roles without a model of their own use it when the Main model does (Safety follows Light). '
                + 'It applies when Ouroboros next starts Claudexor.',
        ].join('\n\n'), confirmLabel: 'Turn on' });
    },
    removeEntry(row, next, current, ask = openConfirmDialog) {
        return ask({ title: fmt('Remove {name}?', { name: row?.name || { own: 'this entry' } }), body: 'It is removed at once. There is no Undo.', confirmLabel: 'Remove', danger: true });
    },
    // `refused` is the server's empty_review_pool refusal; its sentence says what would be left.
    emptyReviewPool(row, refused, current, ask = openConfirmDialog) {
        return ask({ title: 'Save without reviewers?', body: refused?.message || 'No agent is left to review.',
            confirmLabel: 'Save without reviewers', danger: true });
    },
};

const confirmsRowRead = (data, row) => data && !data._meta?.unreadable && row.keys.every((key) => Object.hasOwn(data, key));

async function reconcileLaunchChoice(row) {
    const before = lastSettingsRead;
    await readSettings({ join: true, acceptedOnly: true }).catch(() => null);
    // A later full read may have overtaken ours; neither a stale GET nor a receipt projection proves the current layer.
    rowState(row).readbackUnknown = before === lastSettingsRead || !confirmsRowRead(lastSettingsRead, row);
}

async function patchSettings(row, value, outcome, { before = null, sent = null, only = null, unset = [] } = {}) {
    settingsEpoch += 1;
    if (row.readBack) return;  // the editor rereads; don't publish a draft as a Settings document
    if (!lastSettings || !row.keys.length || CODECS[row.codec]?.host || row.control?.kind === 'secret' || outcome.withheld === 'secret') return;
    const receipt = typeof outcome.token === 'string' ? { [row.keys[0]]: outcome.token } : outcome.token || {};
    const fromEnvironment = lastSettings._meta?.from_environment;
    if (row.launchOrigin && ((outcome.state === 'unchanged' && !sameValue(currentValue(row), value))
        || row.keys.some((key) => unset.includes(key) || (!receipt[key] && fromEnvironment?.includes(key))))) {
        // Unset can uncover a launch choice. A pin can return no receipt, even if this tab still shows the old value.
        return reconcileLaunchChoice(row);
    }
    if (outcome.state === 'unchanged') return;
    if (lastSettingsRead === lastSettings) {
        lastSettings = { ...lastSettings, _meta: { ...lastSettings._meta, tokens: { ...lastSettings._meta?.tokens } } };
    }
    const tokens = lastSettings._meta?.tokens || {};
    const body = sent || bodyOf(row, value, only);
    const values = outcome.new === undefined ? row.keys.map((key) => body[key]) : row.keys.length === 1 ? [outcome.new] : outcome.new;
    let unordered = false;
    row.keys.forEach((key, i) => {
        if (values?.[i] === undefined) return;
        if (before && tokens[key] !== before[key]) {
            // A different opaque token can be from either side of this commit. Don't erase it or treat it as newer.
            unordered ||= tokens[key] !== receipt[key];
            return;
        }
        lastSettings[key] = values[i];
        if (lastSettings._meta?.tokens && receipt[key]) tokens[key] = receipt[key];
        if (row.launchOrigin && receipt[key] && fromEnvironment?.includes(key)) {
            lastSettings._meta.from_environment = lastSettings._meta.from_environment.filter((name) => name !== key);
        }
    });
    if (row.launchOrigin && !unordered && row.keys.every((key, i) => !unset.includes(key) && receipt[key] && values?.[i] !== undefined)) {
        rowState(row).readbackUnknown = false;
    }
    announce(lastSettings);
    if (unordered && !row.replyFirst) {
        try { await readSettings(); } catch { return false; }
    }
}

// A partial write can be observed without matching the unedited half of the row.
function showsWrite(settings, job) {
    if (!settings || !job) return false;
    if (job.observedWrite) return job.observedWrite(settings);
    const { row, value, options } = job;
    const current = currentValue(row, settings);
    return options.only && row.keys.length > 1
        ? row.keys.every((key, i) => !options.only.includes(key) || sameValue(current?.[i], value[i])) : sameValue(current, value);
}

function seenWrite({ row, options }, settings) {
    // The tokens bind what is shown, including launch values. Only a scoped map entry can also be proved stored by this GET.
    const { roleOptions, keys } = row, stored = settings._meta?.role_options_saved;
    const changed = keys.some(key => settings._meta?.tokens?.[key] !== options.ifUnchanged[key]);
    const state = roleOptions && changed && keys.every(key => stored?.[key]?.includes(roleOptions)) ? 'saved' : 'observed';
    return { state, observed: true, effect: effectOf(row), withheld: 'structure', message: '', code: '',
        token: Object.fromEntries(row.receiptKeys.map(key => [key, settings._meta?.tokens?.[key]])) };
}

export const modelWritePending = (id) => ROW_STATES.get(id)?.sent?.row.codec === 'modelKeys';
export const modelNeedsRead = (id) => id ? Boolean(ROW_STATES.get(id)?.outcome?.needsRead)
    : [...ROW_STATES.values()].some(state => state.outcome?.needsRead);

// The observer is optional; its proof survives unmount and any write already pressed can still finish.
export function forgetModelObserver(id, observer) {
    observer.disposed = true;
    const pending = ROW_STATES.get(id)?.sent;
    if (pending?.observer === observer) pending.onObserved = null;
}

/** Confirms only from a complete GET, not a local receipt projection. The original form, if still kept, rebases its own draft. */
function confirmModelWrite(id, settings) {
    const state = ROW_STATES.get(id), comparison = state?.sent?.comparison;
    if (comparison && (comparison.pending || acceptedReadOrder < comparison.order)) return false;
    return settleModelWrite(state, settings);
}

function settleModelWrite(state, settings) {
    const job = state?.sent;
    if (job?.row.codec !== 'modelKeys' || !showsWrite(settings, job)) return false;
    const outcome = seenWrite(job, settings);
    Object.assign(state, { outcome, sent: null, reread: false });
    job.onObserved?.(outcome, settings);
    return true;
}

/** A retry reconciles its earlier unknown write on its own ordered comparison. Passive reads can still paint,
 *  but cannot settle that write during the comparison, or afterwards if they started before it. */
export async function readModelSettingsForWrite(id) {
    const state = ROW_STATES.get(id), job = state?.sent;
    if (job?.row.codec !== 'modelKeys') return readSettingsForWrite();
    const comparison = job.comparison = { order: requestOrder + 1, pending: true };
    try {
        const read = await readSettingsForWrite();
        const fresh = acceptedReadOrder > comparison.order ? lastSettingsRead : read;
        if (state.sent === job && job.comparison === comparison) settleModelWrite(state, fresh);
        return fresh;
    } finally { comparison.pending = false; }
}

function settlePair(state, edits) {
    if (!edits) return;
    edits.forEach((edit) => { if (edit) edit.settled = true; });
    const remaining = state.pairDraft?.map((edit) => edit?.settled ? undefined : edit);
    state.pairDraft = remaining?.some(Boolean) ? remaining : null;
}

async function writeOnce(state, job) {
    const { row, options, pair } = job;
    // Models reconcile on the new press's comparison before calling the writer. A declined or failed read sends nothing.
    if (state.reread && row.codec !== 'modelKeys') {
        // An unknown outcome may still commit (a timed-out worker goes on): read before anything else is sent.
        try { await readSettings(); } catch (error) {
            return { state: 'unknown', effect: effectOf(row), withheld: '', message: failureSentence(error), code: '' };
        }
        state.reread = false;
        if (showsWrite(lastSettingsRead, state.sent)) settlePair(state, state.sent.pair);
        if (!pair && showsWrite(lastSettingsRead, job)) return { state: 'saved', observed: true, effect: effectOf(row), withheld: '', message: '', code: '' };
    }
    if (pair) {
        const current = currentValue(row);
        options.only = row.keys.filter((_, i) => pair[i] && !pair[i].settled && !sameValue(current?.[i], job.value[i]));
        if (!options.only.length) return unchanged(row);
    }
    state.before = { ...lastSettings?._meta?.tokens };  // the tokens as the write is sent (patchSettings)
    const { value } = job;
    let outcome = await (WRITERS[row.writer || 'generic'] || WRITERS.generic)(row, value, options);
    if (row.codec === 'modelKeys' && landed(outcome)) Object.assign(state, { reread: false, sent: null });
    if (outcome.state === 'unknown' || (outcome.state === 'changed_elsewhere' && !row.replyFirst)) {
        state.reread = outcome.state === 'unknown';
        if (state.reread) state.sent = row.codec === 'modelKeys' ? { row: state.row, observedWrite: row.observedWrite,
            options: { ifUnchanged: options.ifUnchanged },
            observer: row.observer, onObserved: row.observer?.disposed ? null : row.onObserved } : job;
        const before = lastSettingsRead;
        await readSettings({ acceptedOnly: true }).catch(() => null);
        // A reconnect or neighbour may have answered while this row was busy. Use that accepted full read,
        // not the overtaken GET's result, a receipt projection, or a snapshot that predates recovery.
        const fresh = before !== lastSettingsRead ? lastSettingsRead : null;
        // An unresolved launch switch owes a fresh Settings read. Its old value cannot tell the owner what Restart does.
        if (row.launchOrigin && state.reread) state.readbackUnknown = !confirmsRowRead(fresh, row);
        if (state.reread && fresh && showsWrite(fresh, state.sent)) {
            Object.assign(state, { reread: false, sent: null });
            outcome = row.codec === 'modelKeys' ? { ...seenWrite(job, fresh), observedRead: fresh }
                : { ...outcome, state: 'saved', observed: true, message: '', details: '' };
        }
        if (pair && outcome.state === 'changed_elsewhere') outcome = refusal(row, outcome.message, outcome.code);
    }
    return outcome;
}

/** Whether a row can adopt the choice, from a save or, for Models, a matching current value. */
export const landed = (outcome) => outcome?.state === 'saved' || outcome?.state === 'saved_then_failed' || outcome?.state === 'observed';

async function drain(state, first) {
    let job = first;
    while (job) {
        const { row } = job;
        const beforeRead = lastSettingsRead;
        Object.assign(state, { row: rowDescriptor(row), busy: true, job });
        repaintRow(row.id);
        state.before = null;
        let outcome;
        try { outcome = job.local || await writeOnce(state, job); }
        catch (error) { outcome = refusal(row, failureSentence(error)); }  // e.g. a codec refused before the request
        const saved = landed(outcome);
        if ((saved && !outcome.observed) || (row.launchOrigin && outcome.state === 'unchanged')) {
            if (row.writeProjection) {
                settingsEpoch += 1; // a GET still out when this commit was acknowledged cannot replace its receipt
                const { projected, ...display } = row.writeProjection(lastSettings, outcome.changes,
                    beforeRead !== lastSettingsRead ? lastSettingsRead : null);
                if (projected) announce(lastSettings = projected);
                outcome = { ...outcome, ...display };
            } else if (await patchSettings(row, job.value, outcome,
                { before: state.before, only: job.options.only, unset: job.options.unset }) === false) {
                outcome = { ...outcome, message: outcome.message || 'The current value could not be read again.' };
            }
        }
        if (saved || outcome.state === 'unchanged') settlePair(state, job.pair);
        // The answer stands as the row's result unless a newer value is already on its way.
        if (!state.waiting) {
            // Only the form rebasing this press needs the exact proof document; the settled row keeps its words.
            const { observedRead, ...retained } = outcome;
            Object.assign(state, { outcome: retained, seen: false });
            if (saved || outcome.state === 'unchanged' || outcome.state === 'changed_elsewhere') state.typed = null;
        }
        job.settle.forEach((settle) => settle(outcome));
        if (saved && outcome.state !== 'observed') {
            globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:settings-updated',
                { detail: { reason: 'setting saved', source: 'settings-row', row: row.id, page: row.page, keys: row.keys } }));
        }
        job = state.waiting;
        state.waiting = null;
    }
    Object.assign(state, { busy: false, job: null });
    repaintRow(first.row.id);
}

// One row is one queue: a write in flight is never doubled, and a newer value replaces the one waiting behind it.
function enqueue(row, job) {
    const state = rowState(row);
    return new Promise((settle) => {
        job.row = row;
        job.settle = [settle];
        if (!state.busy) { void drain(state, job); return; }
        if (state.waiting) job.settle.push(...state.waiting.settle);
        state.waiting = job;
    });
}

/**
 * Write one row and answer its Outcome. While a write of the row is in flight a newer value waits and is sent after
 * it, alone. `confirmed` skips the row's question (Undo); `ifUnchanged` is the token Undo sends as its precondition;
 * `only` names the keys to write, `undo` the receipt's proofs it presents; `ask` stands in for the confirm dialog.
 * Explicit forms use `coalesce: false`: each press waits its turn and receives only its own result.
 */
export async function commitSetting(row, value, { confirmed = false, ifUnchanged = '', unset = [], only = null, undo = null,
    ask = openConfirmDialog, coalesce = true } = {}) {
    if (!lastSettings) await ensureRead();  // effects, tokens and a contract field's bounds
    const question = CONFIRMS[row.confirm];
    if (question && !confirmed) {
        const answer = question(row, value, currentValue(row), ask);
        // A switch flips itself when pressed: while a question is open it shows the value still in force.
        if (answer !== true) repaintRow(row.id);
        if (!(await answer)) {
            repaintRow(row.id);
            return unchanged(row);
        }
    }
    const submit = () => enqueue(row, { value, options: { ifUnchanged, unset, only, undo, ask } });
    return coalesce ? submit() : fifo(row.id, submit);
}

const fifo = (key, run) => {
    const queued = (ENTRY_QUEUES.get(key) || Promise.resolve()).then(run);
    const release = () => { if (ENTRY_QUEUES.get(key) === tail) ENTRY_QUEUES.delete(key); };
    const tail = queued.then(release, release);
    ENTRY_QUEUES.set(key, tail);
    return queued;
};

/** Send only the recipient answer; the caller receives the server's preview refusal unchanged. */
export const writeConsent = (body) => fifo(CONFIRMATION_FIELD, () => saveAsApp({ [CONFIRMATION_FIELD]: body?.[CONFIRMATION_FIELD] }));

/* ---- A computer's silence interval (CLIENT_CONTRACT §13; silent_period.js draws its strip) -----------------------------
   One write per saved subject (the computer's name, destination and trust): what was pressed, whether its answer came
   and what it said live here, never in a page. A page left before the answer and opened again holds still while the
   write is out, then reads the settings again and says how it ended, once. The write is sent once, with the three
   tokens of the read it was pressed on: no retry, no replay on a return and no Undo (the answer carries no receipt).
   A later press can be refused while an earlier save can still land. Keep those facts separately. */

/** The last interval write of a saved subject, or null. `tokens` are the conditions it was sent with.
 *  `done` never rejects; `seen` means the page has handled the reply and its readback once. */
export const intervalWrite = (subject) => INTERVAL_WRITES.get(subject)?.latest || null;

/** The page has handled this press. Keep at most one unresolved write condition per offered interval. */
export function settleIntervalWrite(write, mayLand) {
    const state = INTERVAL_WRITES.get(write.subject);
    if (state?.latest !== write) return;
    state.latest = null;
    if (mayLand) state.timeouts.set(write.sec, write.tokens);
    if (!state.timeouts.size) INTERVAL_WRITES.delete(write.subject);
}

/** Read unresolved choices: a matching value or changed token settles its warning; null retires a replaced subject. */
export function pendingIntervalChoices(subject, read = {}) {
    const state = INTERVAL_WRITES.get(subject);
    if (!state) return [];
    for (const [sec, conditions] of state.timeouts) {
        if (!read || read.value === sec || Object.entries(conditions).some(([key, old]) => {
            const token = read.tokens?.[key];
            return typeof token === 'string' && token !== '' && token !== old;
        })) state.timeouts.delete(sec);
    }
    if (!state.latest && !state.timeouts.size) INTERVAL_WRITES.delete(subject);
    return [...state.timeouts.keys()];
}

/** Send one interval press of a saved subject with the tokens of the read it was pressed on. Answers the write, or null
 *  when nothing was sent because a press of the same subject is still out. */
export function writeInterval({ subject, name, sec, tokens }, api = apiClient) {
    if (!subject || intervalWrite(subject)?.answered === false) return null;
    const state = INTERVAL_WRITES.get(subject) || { latest: null, timeouts: new Map() };
    const write = { subject, name, sec, tokens, answered: false, seen: false };
    write.done = new Promise((resolve) => resolve(api.engineConnectionSilentPeriod(name, { period_sec: sec, if_unchanged: tokens })))
        .then((answer) => { write.answer = answer; }, (error) => { write.error = error; })
        .then(() => {
            settingsEpoch += 1;  // a read that left before this answer never puts the old interval back
            write.answered = true;
            return write;
        });
    state.latest = write;
    INTERVAL_WRITES.set(subject, state);
    return write;
}

// A list value as a write reads it: an array or an `items` list, each entry known by its id, slug or name.
function entryList(document) {
    let parsed = document;
    if (typeof parsed === 'string') { try { parsed = JSON.parse(parsed || 'null'); } catch { return null; } }
    const list = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.items) ? parsed.items : null;
    return list ? { list, id: entryId, wrap: (next) => (Array.isArray(parsed) ? next : { ...parsed, items: next }) } : null;
}
const entryId = (entry) => String(entry?.id || entry?.subagent_id || entry?.slug || entry?.name || '');

/**
 * Change one entry of a list setting (`MCP_SERVERS`, `OUROBOROS_SUBAGENTS`, ...): a fresh read, the one entry
 * changed (`change`: fields to merge, a function of the entry and observed token, or null to remove it), then that key posted with the
 * read's token as `if_unchanged`. A list that changed meanwhile is refused and never retried here. The
 * `empty_review_pool` refusal asks the owner and repeats the same body with the flag.
 * `edit(document, fresh)` changes what no single entry holds (the list's own switch, several entries at once; with `id`
 * null no entry is looked up) before anything is sent, so one value is sent, cached and announced. It answers the very
 * list it was given when that holds the change already: with no entry and no other setting to change, nothing is posted
 * then (`no_changes`).
 * `list(value)` is the key's own reading (`{ list, id, wrap }`: entries as stored, an entry's id as matched, the value
 * around them), null for a value no write goes into; by default an array or an `items` list.
 * `shown` is the list on screen, or a function that answers it as it stands when the write runs. It is written whole,
 * and only where the read says the key holds no list yet: an empty value under its own token. A read cut short or
 * malformed says no such thing and is refused, since the screen's list could undo another window's.
 * `checker` is the editor's adapter for a roster change that must go through the Safety checker's transaction: given the
 * body, it answers the server's answer, or null to leave it to the generic save. That endpoint takes a list without a
 * token, so with `checker` or `edit` none goes without one.
 * `companions(fresh)` adds settings to that same transaction, guarded by the same read.
 * A write that lands, or finds the list as it would leave it (its own read, or the server's answer), also answers that
 * list (`list`).
 */
export function writeEntry(key, id, change, { confirmed = false, ask = openConfirmDialog, name = '', shown = null, checker = null, companions = null, edit = null, list = entryList } = {}) {
    const row = { id: key, keys: [key], name };
    const run = async () => {
        if (change === null && id !== null && !confirmed && !(await CONFIRMS.removeEntry(row, null, null, ask))) return unchanged(row);
        let fresh;
        try { fresh = await readSettings(); } catch (error) { return refusal(row, failureSentence(error), 'settings_unread'); }
        const read = list(fresh?.[key]), token = fresh?._meta?.tokens?.[key];
        const unsaved = !read && ['', null].includes(fresh?.[key]) && Boolean(token);
        const stored = read || (unsaved ? list(typeof shown === 'function' ? shown() : shown) : null);
        if (!stored || ((edit || checker) && !token)) return refusal(row, tx('This list could not be read.'), 'settings_unread');
        let next = stored.list;
        if (id !== null) {
            const index = stored.list.findIndex((entry) => stored.id(entry) === String(id));
            const before = index < 0 ? null : stored.list[index];
            if (!before && typeof change !== 'function') return { ...unchanged(row), state: 'changed_elsewhere' };
            const after = typeof change === 'function' ? await change(before, token) : change === null ? null : { ...before, ...change };
            next = after === null || after === undefined ? stored.list.filter((_, i) => i !== index)
                : index < 0 ? [...stored.list, after] : stored.list.map((entry, i) => (i === index ? after : entry));
        }
        const whole = stored.wrap(next), written = edit ? edit(whole, fresh) : whole;
        const values = { ...companions?.(fresh), [key]: written };
        const keys = [key, ...Object.keys(values).filter((other) => other !== key)];
        if (id === null && read && written === whole && keys.length === 1) return { ...unchanged(row), code: 'no_changes', list: whole };
        const ifUnchanged = Object.fromEntries(keys.flatMap((name) => {
            const observed = fresh._meta?.tokens?.[name];
            return observed ? [[name, observed]] : [];
        }));
        if (keys.length > 1 && keys.some((name) => !ifUnchanged[name])) {
            return refusal(row, tx('Reload Settings before saving these values together.'), 'settings_unread');
        }
        const body = { ...values, ...(Object.keys(ifUnchanged).length ? { if_unchanged: ifUnchanged } : {}) };
        const value = keys.length === 1 ? values[key] : keys.map((name) => values[name]);
        const send = (sent, answer = null) => checker?.({ key, id, body: sent, fresh, answer })
            ?? saveAsApp(answer ? { ...sent, [CONFIRMATION_FIELD]: answer } : sent);
        const post = (sent) => attempt({ ...row, keys }, value,
            () => checker ? answered((answer) => send(sent, answer), ask) : send(sent));
        let outcome = await post(body);
        if (outcome.state === 'refused' && outcome.code === 'empty_review_pool') {
            if (!(await CONFIRMS.emptyReviewPool(row, outcome, null, ask))) return unchanged(row);
            outcome = await post({ ...body, allow_empty_review_pool: true });  // the same roster, never a newer one
        }
        if (outcome.code === 'no_changes') return { ...outcome, list: written };  // the server already held what was sent
        if (!landed(outcome)) return outcome;
        if (keys.length === 1) await patchSettings(row, null, { ...outcome, new: undefined }, { sent: { [key]: written } });
        else settingsEpoch += 1;  // the page rereads both keys; do not publish a partial or guessed document
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:settings-updated',
            { detail: { reason: 'entry saved', source: 'settings-row', row: key, keys } }));
        return { ...outcome, list: written };
    };
    return fifo(key, run);
}

/** What a row says after a write (the one wording of every row): `{ text, tone, undo, note, details }`, or null for
 *  nothing. A switch, strip or select that acts now is its own confirmation; a refusal, an unknown outcome and a
 *  warning always speak. Without a receipt (an older server, a receipt that could not be taken) it is `Saved`, with no
 *  Undo; Undo also needs the installed value's token and a writer whose endpoint checks it. */
export function outcomeLine(row, outcome) {
    if (!outcome || outcome.state === 'unchanged') return null;
    const say = (text, tone, more = {}) => ({ text, tone, undo: false, note: '', details: '', ...more });
    if (outcome.state === 'refused') return say(fmt('Not saved. {message}', { message: outcome.message }), 'danger', { details: outcome.details || '' });
    if (outcome.state === 'unknown') return say('Not confirmed yet', 'warn');
    if (outcome.state === 'observed') return say('Current choice confirmed. The Save reply was lost.', 'neutral');
    if (outcome.state === 'changed_elsewhere') return say(outcome.code === 'settings_undo_unavailable' ? outcome.message
        : 'Changed on another device. This is the current value.', 'warn');
    if (outcome.state === 'saved_then_failed') return say(fmt('Saved. {message}', { message: outcome.message }), 'warn', { details: outcome.details || '' });
    if (!isTyped(row) && outcome.effect === 'now' && !outcome.message) return null;
    const known = outcome.old !== undefined || Boolean(outcome.unset?.length);
    const parts = ['Saved'];
    // A confirmed save can still owe an engine start even when no former value or Undo is available.
    // A row whose key only one consumer reads names it in its own words (`effectWords`: the engine's next start); an
    // empty word says that moment is no longer owed (claude_model_source.js: the running engine has the choice).
    const later = row.effectWords?.[outcome.effect] ?? EFFECT_WORDS[outcome.effect];
    if ((known || outcome.withheld || ['next_task_engine', 'restart'].includes(outcome.effect)) && later) parts.push(later);
    const undo = known && !outcome.withheld && Boolean(outcome.token) && GUARDED_WRITERS.has(row.writer || 'generic');
    const tone = outcome.message || outcome.effect === 'restart' ? 'warn' : 'ok';
    // A switch has one other value and a restart row says both values in its meta: neither repeats it here. Never spell a secret.
    const named = known && !['switch', 'secret'].includes(controlOf(row).kind) && outcome.effect !== 'restart';
    const raw = named ? rawValueWords(row, outcome.old) : null;
    if (named && raw === null) parts.push(`was ${valueWords(row, outcome.old)}`);
    // Details is a pre the overlay never walks. Undo reads the original receipt, not the displayed value.
    return say(parts.join(' · '), tone, { undo, note: outcome.message || '', details: raw === null ? '' : [outcome.details, raw].filter(Boolean).join('\n') });
}

/* A form with its own Save (Settings › Models: a role's page, Web search): its row, held while that Save is out, and what it says. */
export const SAVE_ROW = `<div class="ui-action-row"><button type="button" class="btn btn-save" data-editor-save>Save</button>
    <button type="button" class="btn btn-default" data-editor-discard hidden>Discard changes</button>
    <span class="ui-result" data-editor-result role="status" aria-live="polite"></span></div>`;
// Its Save and Discard while its Save is out: held, so neither is pressed again before that Save answers (#3345).
export const holdActions = (form, held) => ['[data-editor-save]', '[data-editor-discard]'].forEach((selector) => setButtonBusy(form.querySelector(selector), held));
// Discard draws the document already read at once, so a Save before its reread answers writes nothing discarded (#3345); this says that reread failed.
export const STALE_DISCARD = { text: 'Discarded. Settings could not be read again: this shows them as last read.', tone: 'warn' };
// What a Save says (PINS section 5, an editor's line): when it applies, a refusal, another device's change.
export function saveWords(outcome, saved = 'Saved') {
    if (outcome.state === 'unchanged') return outcome.partly ? { text: 'Partly saved. The rest was not sent.', tone: 'danger' } : { text: 'Nothing to save.', tone: 'muted' };
    if (outcome.state === 'unknown' && !outcome.partly) return { text: 'Save not confirmed', tone: 'warn', details: outcome.details };
    if (outcome.newerChoice) return { text: 'Saved. Settings now show a different choice. Check it in Settings.', tone: 'warn', details: outcome.message };
    if (outcome.earlierUnknown) return { text: fmt('This Save was not sent. The earlier Save is still unconfirmed. {message}', { message: outcome.message }),
        tone: 'warn', details: outcome.details };
    const line = outcomeLine({ id: 'models', keys: [], control: { kind: 'custom' } }, { ...outcome, old: undefined, withheld: 'structure' }) || { text: 'Saved', tone: 'ok' };
    const said = landed(outcome) ? line.text.replace(/^Saved/, saved) : line.text, words = { text: line.note ? fmt('{line}. {message}', { line: { own: said }, message: line.note }) : said, tone: line.tone, details: line.details };
    if (outcome.partly) return { ...words, text: fmt('Partly saved. {rest}', { rest: outcome.state === 'refused' ? outcome.message : { own: words.text } }), tone: 'danger',
        details: outcome.state === 'unknown' ? outcome.details || '' : words.details };
    return words;
}
// What a Save says to typing that went on past it (#3345): not saved yet; another device's change under it is said, never shown as the value.
export const sinceWords = (outcome, typed, words = saveWords(outcome)) => (!typed ? words : outcome.state === 'changed_elsewhere'
    ? { text: 'Not saved. It changed on another device. Discard changes to see it, or save again.', tone: 'warn' } : { ...words, text: fmt('{line}. Changes made since are not saved yet.', { line: { own: words.text.replace(/\.$/, '') } }) });

const rowDomId = (row) => `setting-${row.id}`;
const NUMBER_RULE = (min, max) => (min !== null && max !== null ? `Enter a number from ${min} to ${max}.`
    : min !== null ? `Enter a number, ${min} or more.` : max !== null ? `Enter a number, ${max} or less.` : 'Enter a number.');
const bound = (value) => (value === undefined || value === null || value === '' || !Number.isFinite(Number(value)) ? null : Number(value));

/** A decimal literal's exact value when that is an integer a double holds exactly, else null: digits, a zero-only
 *  fraction (`8888.0`) or an exponent (`8.888e3`). Hex, words and a fraction a double rounds away
 *  (`65535.000000000001e0`) are none. The local model's port reads this way, in its row and in Start's body. */
export function exactInteger(text) {
    const literal = /^[+-]?(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/.exec(text);
    if (!literal) return null;
    const [, whole, fraction = '', exponent = '0'] = literal;
    // An integer exactly when the point, moved by the exponent, stands at or after the last non-zero digit (or none is).
    const significant = (whole + fraction).replace(/0+$/, '');
    const n = Number(text);
    return (!significant || Number(exponent) + whole.length >= significant.length) && Number.isSafeInteger(n) ? n : null;
}

/** Typed text as the value to send, or the sentence that refuses it here. A bound that may be `unlimited` goes to
 *  the server as typed: it refuses a blank, a zero or a word and says why; one with declared bounds refuses here.
 *  Text typed in a larger `unit` (minutes) is read in it, its bounds too, and goes as a whole number of the stored one.
 *  `integer: 'exact'` reads the text by `exactInteger`, so no other text becomes a number it does not name. */
function parseTyped(row, text, unit = null) {
    const control = controlOf(row);
    if (control.kind === 'pair') {
        const sides = text.map((part, i) => part === undefined ? null
            : parseTyped({ ...row, control: { ...control, kind: 'number', empty: emptyOf(control, i) } }, part, unit));
        return sides.find((side) => side?.refuse) || { value: sides.map((side) => side?.value) };
    }
    if (control.kind !== 'number') return { value: text };
    const trimmed = String(text ?? '').trim();
    const factor = unit?.factor || 1;
    // In a larger unit one decimal comma reads as the point (a phone's decimal key types it in many languages), so
    // every second stays reachable by its keypad; a field in its stored unit reads its text as before.
    const number = trimmed === '' ? NaN : control.integer === 'exact' ? exactInteger(trimmed) ?? NaN
        : Number(factor !== 1 && /^[^.,]*,[^.,]*$/.test(trimmed) ? trimmed.replace(',', '.') : trimmed);
    const [min, max] = [bound(control.min), bound(control.max)].map((limit) => (limit === null ? null : limit / factor));
    const unbounded = trimmed === '' || ['unlimited', 'inf', '\u221e'].includes(trimmed.toLowerCase());  // settings_scales.UNLIMITED_ALIASES
    if (control.noLimit && (unbounded || (min === null && max === null))) return { value: Number.isFinite(number) ? number : trimmed };
    if (trimmed === '' && control.empty) return { value: '' };  // a number its row names when empty may be left blank
    if (!Number.isFinite(number) || (control.integer && !Number.isInteger(number)) || (min !== null && number < min) || (max !== null && number > max)) return { refuse: NUMBER_RULE(min, max) };
    return { value: factor === 1 ? number : Math.round(number * factor) };
}

/** The sign at the end of a row that leads somewhere, the shared door sign (ui.css .ui-door-sign): the chevron opens a
 *  page of Settings, ↗ leaves Settings. `to` is a Settings path or a door id. */
export const doorSign = (to = '') => doorSignHtml(isDoorId(to));

function controlHtml(row, control, ctx) {
    const id = rowDomId(row);
    const described = [`${id}-meta`, `${id}-result`, ctx.describedBy?.(row) || ''].filter(Boolean).join(' ');
    // An empty text/number field says its state in its own word ("None"); a `noLimit` field has its adjacent "No limit" button instead.
    const wordOf = (index) => ['text', 'number', 'pair'].includes(control.kind) ? emptyOf(control, index).replace(/^./, (letter) => letter.toUpperCase()) : '';
    const input = (index, label = '', emptyWord = wordOf(index)) => `<input ${index ? '' : `id="${id}" `}class="ui-control" data-setting-control autocomplete="off"`
        + ` type="${control.kind === 'secret' ? 'password' : 'text'}"`
        + `${control.kind === 'number' || control.kind === 'pair' ? ` inputmode="${control.noLimit ? 'numeric' : 'decimal'}"` : ''}`
        + `${!control.noLimit && emptyWord ? ` placeholder="${escapeHtmlAttr(emptyWord)}"` : ''}`
        + `${control.kind !== 'text' && emptyWord && !control.noLimit ? ` size="${emptyWord.length + 1}"` : ''}`  // room for its own word
        + `${label ? ` aria-label="${escapeHtmlAttr(label)}"` : ''} aria-describedby="${described}">`;
    const shown = control.units && unitOf(control, currentValue(row));  // the unit its fields read in (paintRow keeps it)
    const word = shown?.unit ?? control.unit;
    const unit = word ? `<span class="settings-row-unit"${shown ? ` data-setting-unit="${escapeHtmlAttr(shown.unit)}"` : ''}>${escapeHtmlAttr(word)}</span>` : '';
    const labels = shown?.labels || control.labels;
    const field = (body) => `<span class="settings-row-field">${control.unit === '$' ? unit + body : body + unit}</span>`;
    const named = `aria-labelledby="${id}-name" aria-describedby="${described}"`;
    const options = control.options || [];
    switch (control.kind) {
    case 'number': return field(input(0))
        + (control.noLimit ? '<button type="button" class="ui-segment settings-row-no-limit" data-setting-no-limit aria-pressed="false">No limit</button>' : '');
    case 'text': case 'secret': return input(0);
    case 'pair': return field(input(0, labels?.[0] || `${row.name}, first`) + '<span class="settings-row-unit">to</span>'
        + input(1, labels?.[1] || `${row.name}, second`));
    case 'select': return `<select id="${id}" class="ui-control" data-setting-control aria-describedby="${described}">${options.map((option) =>
        `<option value="${escapeHtmlAttr(option.value)}">${escapeHtmlAttr(option.label ?? option.value)}</option>`).join('')}</select>`;
    case 'switch': return `<label class="ui-switch"><input type="checkbox" role="switch" id="${id}" data-setting-control aria-checked="false" ${named}>`
        + '<span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>';
    case 'strip': return `<div class="ui-segment-group" role="group" ${named}>${options.map((option) =>
        `<button type="button" class="ui-segment" data-setting-value="${escapeHtmlAttr(option.value)}" aria-pressed="false">${escapeHtmlAttr(option.label ?? option.value)}</button>`).join('')}</div>`;
    // Options that each need a line of meaning: one under another, a radio group; the chosen one is `aria-checked`.
    case 'choices': return `<div class="settings-choices" role="radiogroup" ${named}>${options.map((option) =>
        `<button type="button" class="settings-choice" role="radio" aria-checked="false" data-setting-value="${escapeHtmlAttr(option.value)}">`
        + `<span class="settings-choice-name"><span class="settings-choice-label">${escapeHtmlAttr(option.label ?? option.value)}</span><span class="settings-choice-mark" data-setting-mark></span></span>`
        + `<span class="settings-choice-note">${escapeHtmlAttr(option.note || '')}</span></button>`).join('')}</div>`;
    case 'door': return `${ctx.doorValue?.(row) || ''}${doorSign(control.to)}`;  // a door may say its value before its sign
    default: return ctx.custom?.(row) || '';
    }
}

/** One row as HTML: its name, one meta line, its control at the end, the row's result under them, and its More.
 *  `ctx.describedBy(row)` adds ids to the control's description; `ctx.custom(row)` draws a `custom` control and
 *  `ctx.fact(row)` a status of the row's own after its one line (Interface size's note). */
export function settingsRow(row, ctx = {}) {
    const control = controlOf(row);
    const id = rowDomId(row);
    const name = escapeHtmlAttr(row.name);
    const meta = `<span id="${id}-meta" data-setting-meta>${escapeHtmlAttr(row.meta || '')}</span>`;
    // A long More is written in paragraphs (a blank line between them), one <p> each.
    const more = row.more ? `<details class="ui-disclosure settings-row-more"><summary>More</summary>${String(row.more).split('\n\n')
        .map((part) => `<p class="settings-row-copy">${escapeHtmlAttr(part)}</p>`).join('')}</details>` : '';
    // A wide control (a strip, a list, a longer field, a number that names "No limit", a row's own buttons) goes under
    // the words sooner than a door, a switch, a key's state or a short number (settings.css `[data-wide]`).
    const kind = control.as || control.kind || 'custom';
    const wide = !['door', 'switch', 'secret', 'choices'].includes(kind) && (kind !== 'number' || control.noLimit);
    const attrs = `class="ui-row settings-row" data-setting-row="${escapeHtmlAttr(row.id)}" data-kind="${escapeHtmlAttr(kind)}"${control.noLimit ? ' data-no-limit' : ''}${wide ? ' data-wide' : ''}${row.meta ? '' : ' data-no-meta'}`;
    if (control.kind === 'door') {  // the whole row is the press: phrasing content only, so its More stands under it
        return `<button type="button" ${attrs} data-setting-door${isDoorId(control.to) ? ` aria-label="${escapeHtmlAttr(settingsDoorName(row.name, control.to))}"` : ''}><span class="ui-row-title">${name}</span>`
            + `<span class="ui-row-meta">${meta}</span><span class="ui-row-actions">${controlHtml(row, control, ctx)}</span></button>${more}`;
    }
    const labelled = ['number', 'text', 'secret', 'select'].includes(control.kind);
    return `<div ${attrs}>
        ${labelled ? `<label class="ui-row-title" for="${id}">${name}</label>` : `<p class="ui-row-title" id="${id}-name">${name}</p>`}
        <div class="ui-row-meta">${meta}${ctx.fact?.(row) || ''}</div>
        <div class="ui-row-actions">${controlHtml(row, control, ctx)}</div>
        <span class="ui-result settings-row-result" id="${id}-result" data-setting-result role="status" aria-live="polite"></span>
        ${more}
    </div>`;
}

// The row's result line: the sentence, then Undo as a link inside it, then a warning the server sent. No timer ends it.
function paintResult(result, line) {
    const signature = line ? `${line.tone}|${line.undo}|${line.text}|${line.note}|${line.details}` : '';
    if (!result || (result.dataset.settingLine || '') === signature) return;
    result.dataset.settingLine = signature;
    setResult(result, line ? { ...line, text: line.undo ? `${line.text} · ` : line.note ? fmt('{line}. {message}', { line: { own: line.text }, message: line.note }) : line.text } : {});
    if (!line?.undo) return;
    const doc = result.ownerDocument;
    const undo = doc.createElement('button');
    undo.setAttribute('type', 'button');
    undo.className = 'consciousness-inline-link ui-hit-area';
    undo.setAttribute('data-setting-undo', '');
    undo.textContent = 'Undo';
    const disclosure = result.querySelector('details');
    result.insertBefore(undo, disclosure);
    if (!line.note) return;
    const warning = doc.createElement('span');  // the server's own words
    warning.setAttribute('data-i18n-authored', '');
    warning.textContent = `. ${line.note}`;
    result.insertBefore(warning, disclosure);
}

function paintRow(node, row, ctx) {
    const state = rowState(row);
    const control = controlOf(row);
    const stored = currentValue(row);
    const shown = state.busy && !state.job.local ? state.job.value : stored;
    const forced = Boolean(state.outcome && !state.seen && state.outcome.state === 'changed_elsewhere');
    const doc = node.ownerDocument || globalThis.document;
    const controls = node.querySelectorAll('[data-setting-control]');
    // The value still in force while a restart waits: the write's answer, the row's codec, else the server's list.
    const running = state.outcome?.running ?? CODECS[row.codec]?.running?.(lastSettings, row)
        ?? lastSettings?._meta?.restart_state?.running?.[row.keys[0]];
    const waits = running !== undefined && stored !== undefined && !sameValue(running, stored);
    const unread = (state.readbackUnknown ? 'Could not read the current value' : '')
        || (row.keys.length && row.writer !== 'host' ? settingsReadMessage() : '')  // host rows read separately
        || (row.writer === 'safetyMode' && stored === undefined && !row.pendingCoverage ? row.meta : '');
    if (row.hiddenWhen) node.hidden = Boolean(HIDDEN_WHEN[row.hiddenWhen]?.(lastSettings));
    if (isTyped(row)) {
        // A field the owner is in, or has typed into, is never rewritten under them, nor is the unit its row reads in:
        // typed text keeps the unit it was typed in until it is saved and the row is left.
        const held = (input) => !forced && (doc?.activeElement === input || input.dataset.settingDirty === '1');
        if (forced || (state.typed === null && !state.pairDraft && ![...controls].some(held))) state.unit = unitOf(control, shown);
        const text = (value) => (value === undefined ? undefined : control.kind === 'secret' || (control.noLimit && isUnlimited(value)) ? '' : inUnit(state.unit, value));
        const texts = control.kind === 'pair' ? (stored || []).map((value, i) => state.pairDraft?.[i]?.text ?? text(value))
            : state.typed !== null ? [].concat(state.typed) : [].concat(Array.isArray(shown) ? shown.map(text) : text(shown));
        controls.forEach((input, i) => {
            if (!held(input) && texts[i] !== undefined && input.value !== texts[i]) input.value = texts[i];
        });
        // The fields' names and the unit word are written when the unit changes (the word keeps its English key), never
        // compared as text: another language's overlay translates them in place, and a write would undo it every paint.
        const unitWord = node.querySelector('[data-setting-unit]');
        if (unitWord && state.unit && unitWord.dataset.settingUnit !== state.unit.unit) {
            unitWord.dataset.settingUnit = state.unit.unit;
            unitWord.textContent = state.unit.unit;
            controls.forEach((input, i) => input.setAttribute('aria-label', state.unit.labels[i]));
        }
        const none = node.querySelector('[data-setting-no-limit]');
        if (none && shown !== undefined) {
            none.setAttribute('aria-pressed', String(isUnlimited(shown)));
            none.classList.toggle('active', isUnlimited(shown));
        }
    } else if (control.kind === 'select') {
        if (shown !== undefined && controls[0] && controls[0].value !== String(shown ?? '')) controls[0].value = String(shown ?? '');
    } else if (control.kind === 'switch') {
        if (shown !== undefined && controls[0]) {
            controls[0].checked = truthy(shown);
            controls[0].setAttribute('aria-checked', String(truthy(shown)));
        }
    } else if (control.kind === 'strip') {
        node.querySelectorAll('[data-setting-value]').forEach((button) => {
            const chosen = shown !== undefined && String(button.dataset.settingValue) === String(shown ?? '');
            button.classList.toggle('active', chosen);
            button.setAttribute('aria-pressed', String(chosen));
        });
    } else if (control.kind === 'choices') {
        // One tab stop, on the chosen option (the first while none is); while a restart waits the option in force
        // and the one chosen say so in words.
        const options = [...node.querySelectorAll('[data-setting-value]')];
        const at = options.findIndex((button) => shown !== undefined && String(button.dataset.settingValue) === String(shown ?? ''));
        options.forEach((button, i) => {
            button.setAttribute('aria-checked', String(i === at));
            button.tabIndex = i === Math.max(at, 0) ? 0 : -1;
            const words = !waits ? '' : sameValue(button.dataset.settingValue, running) ? 'Now' : i === at ? 'After restart' : '';
            const mark = button.querySelector('[data-setting-mark]');
            if (mark && mark.textContent !== words) mark.textContent = words;
        });
    }
    // A write in flight holds controls, except a pair whose bounds can still be corrected. Disabling moves the
    // focus away, so a control that had it takes it back when the answer comes, unless the owner has moved on.
    [...controls, ...node.querySelectorAll('[data-setting-value]'), ...node.querySelectorAll('[data-setting-no-limit], [data-secret-show], [data-secret-remove]')].forEach((element) => {
        if (state.busy && control.kind !== 'pair') {
            if (!element.dataset.settingBusy && doc?.activeElement === element) element.dataset.settingRefocus = '1';
            element.disabled = true;
            element.dataset.settingBusy = '1';
            element.setAttribute('aria-busy', 'true');
        } else if (element.dataset.settingBusy) {
            element.disabled = false;
            delete element.dataset.settingBusy;
            element.removeAttribute('aria-busy');
            if (element.dataset.settingRefocus) {
                delete element.dataset.settingRefocus;
                const active = doc?.activeElement;
                if (!active || active === doc.body || active === element) element.focus?.();
            }
        }
        // Not read yet: not operable. The lock is marked as this helper's, so only it is lifted when the value comes
        // and a control its own module disabled stays as that module left it.
        if (unread && !element.disabled) Object.assign(element, { disabled: true }).dataset.settingUnread = '1';
        else if (!unread && element.dataset.settingUnread) { element.disabled = Boolean(element.dataset.settingBusy); delete element.dataset.settingUnread; }
    });
    // A strip or a select whose options carry a line of meaning says the chosen one's (a `choices` row and a page's own
    // `custom` control draw each option's line themselves).
    const noted = ['strip', 'select'].includes(control.kind)
        && (control.options || []).find((option) => String(option.value) === String(shown ?? ''))?.note;
    const note = showsUnlimitedBudget(control, stored) ? 'No limit set' : noted || row.meta || '';
    const meta = unread || (waits ? `Running: ${valueWords(row, running)} · after restart: ${valueWords(row, stored)}` : note);
    setRowMeta(node.querySelector('[data-setting-meta]'), meta);
    paintResult(node.querySelector('[data-setting-result]'), state.readbackUnknown ? null : outcomeLine(row, state.outcome));
    if (state.outcome) state.seen = true;
    const settled = !state.outcome || ['saved', 'saved_then_failed', 'unchanged', 'changed_elsewhere'].includes(state.outcome.state);
    if (control.kind !== 'custom' || (!state.busy && state.typed === null && settled)) ctx.onPaint?.(lastSettings, row, node);
}

// A value from a control: the value already there (or already on its way) sends nothing.
function commitValue(row, value, ctx) {
    const state = rowState(row);
    const base = state.busy ? state.job.value : currentValue(row);
    if (row.writer === 'safetyMode' && base === undefined && !row.pendingCoverage) return Promise.resolve(unchanged(row));
    if (lastSettings && !state.reread && sameValue(base, value)) {
        if (state.busy && state.waiting) {
            state.job.settle.push(...state.waiting.settle);
            state.waiting = null;
        } else if (!state.busy) Object.assign(state, { outcome: null, typed: null });
        repaintRow(row.id);
        return Promise.resolve(unchanged(row));
    }
    return commitSetting(row, value, { ask: ctx.ask });
}

function commitTyped(row, text, ctx) {
    const state = rowState(row);
    const parsed = parseTyped(row, text, state.unit);
    if (row.control?.kind === 'secret' && text === '') return Promise.resolve(unchanged(row));
    state.typed = text;  // kept here, not in the page: a refusal after the page is gone restores it
    if (parsed.refuse) return enqueue(row, { value: undefined, options: {}, local: refusal(row, tx(parsed.refuse)) });
    return commitValue(row, parsed.value, ctx);
}

function commitPair(row, inputs, target, { ask }) {
    const state = rowState(row);
    // Keep refused bounds in the draft. A later edit replaces only its own bound, even during a write.
    const pair = inputs.map((input, i) => input === target || input.dataset.settingDirty === '1'
        ? { text: input.value } : state.pairDraft?.[i]);
    state.pairDraft = pair.slice();
    const parsed = parseTyped(row, pair.map((edit) => edit?.text), state.unit);
    const local = parsed.refuse ? refusal(row, tx(parsed.refuse)) : null;
    return enqueue(row, { pair, value: parsed.value, options: { ask }, local });
}

/**
 * Wire the rows drawn in `container`: a typed value, a switch and a select commit on `change` (for a field: leaving it
 * or Enter); a strip option and "No limit" on the press. Each row shows its result line and its Undo. `ctx.rows` names
 * descriptors that are not in settings_rows.js; `ctx.ask` stands in for the confirm dialog; `ctx.openDoor(row, opener)` takes
 * a door's press; `ctx.onPaint(settings, row, node)` paints the row's own control and words from the document whenever
 * it holds no pending custom choice or draft. Answers `{ paint, leave, dispose }`: `paint()` after a fresh read (it never
 * touches a focused or typed field), `leave()` when the page is left (a result the owner saw ends there), `dispose()`
 * when it is torn down.
 */
export function bindSettingRows(container, ctx = {}) {
    const find = (id) => ctx.rows?.find((row) => row.id === id) || rowById(id);
    const bindings = [];
    container.querySelectorAll('[data-setting-row]').forEach((node) => {
        const row = find(node.dataset.settingRow);
        if (!row) return;
        const paint = () => {
            if (node.isConnected === false) return;  // away (a level kept for a return): its painter until dispose()
            paintRow(node, row, ctx);
        };
        paintWithRow(row.id, paint);
        bindings.push({ row, node, paint });
        paint();
        if (CODECS[row.codec]?.host && !HOST_STATES.has(row.codec)) void readHost(row);
    });
    const of = (event) => {
        const node = event.target?.closest?.('[data-setting-row]');
        return node ? bindings.find((binding) => binding.node === node) : null;
    };
    const onInput = (event) => {
        const binding = of(event);
        if (!binding || !(isTyped(binding.row) || binding.row.control?.kind === 'custom') || !event.target.matches?.('[data-setting-control]')) return;
        event.target.dataset.settingDirty = '1';
        if (binding.row.control?.kind === 'custom') rowState(binding.row).typed = event.target.value;
        // An edit of the row starts a new subject: its last result goes.
        rowState(binding.row).outcome = null;
        binding.paint();
    };
    const onChange = (event) => {
        const binding = of(event);
        if (!binding || !event.target.matches?.('[data-setting-control]')) return;
        const { row, node } = binding;
        if (row.control?.kind === 'custom') return;  // its page commits the value assembled from its fields
        if (row.control?.kind === 'switch') { void commitValue(row, Boolean(event.target.checked), ctx); return; }
        if (!isTyped(row)) { void commitValue(row, event.target.value, ctx); return; }
        const inputs = [...node.querySelectorAll('[data-setting-control]')];
        if (row.control.kind === 'pair') void commitPair(row, inputs, event.target, ctx);
        inputs.forEach((input) => { delete input.dataset.settingDirty; });
        if (row.control.kind !== 'pair') void commitTyped(row, event.target.value, ctx);
    };
    // Leaving the fields of a row that reads in a unit shows the unit its stored values call for (it held while in use).
    const onFocusout = (event) => {
        const binding = of(event);
        const next = event.relatedTarget;
        if (binding?.row.control?.units && !(next?.matches?.('[data-setting-control]') && binding.node.contains(next))) binding.paint();
    };
    const onClick = (event) => {
        const binding = of(event);
        if (!binding) return;
        const { row, node } = binding;
        const state = rowState(row);
        const hit = (selector) => event.target.closest?.(selector);
        if (hit('[data-setting-undo]')) {
            // The inverse of what the receipt changed: its keys alone, each on the token it installed.
            const { old, unset, token, undo } = state.outcome || {};
            const only = typeof token === 'string' ? row.keys : Object.keys(token || {});
            state.typed = null;
            if ((old !== undefined || unset?.length) && token) void commitSetting(row, old, { confirmed: true, ifUnchanged: token,
                unset: unset?.filter((key) => only.includes(key)), only, undo, ask: ctx.ask });
        } else if (hit('[data-setting-no-limit]')) {
            state.typed = null;
            node.querySelectorAll('[data-setting-control]').forEach((input) => { delete input.dataset.settingDirty; });
            void commitValue(row, 'unlimited', ctx);
        } else if (hit('[data-setting-value]')) {
            void commitValue(row, hit('[data-setting-value]').dataset.settingValue, ctx);
        } else if (hit('[data-setting-door]')) ctx.openDoor?.(row, hit('[data-setting-door]'));
    };
    // A `choices` group as a radio group: the arrows, Home and End move between its options. A press chooses, never
    // the arrow itself: a choice is written at once and may ask first.
    const onKeydown = (event) => {
        const option = event.target?.closest?.('[role="radio"][data-setting-value]');
        const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
        if (!option || !of(event) || !(step || event.key === 'Home' || event.key === 'End')) return;
        const options = [...option.parentElement.querySelectorAll('[data-setting-value]')].filter((each) => !each.disabled);
        const next = event.key === 'Home' ? options[0] : event.key === 'End' ? options[options.length - 1]
            : options[(options.indexOf(option) + step + options.length) % options.length];
        event.preventDefault();
        next?.focus?.();
    };
    container.addEventListener('input', onInput);
    container.addEventListener('change', onChange);
    container.addEventListener('focusout', onFocusout);
    container.addEventListener('click', onClick);
    container.addEventListener('keydown', onKeydown);
    const leave = () => bindings.forEach(({ row, paint }) => {
        const state = rowState(row);
        if (!state.busy && !state.pairDraft && (state.seen || row.control?.kind === 'custom')) Object.assign(state, { outcome: null, typed: null });
        paint();
    });
    return {
        paint: () => bindings.forEach(({ paint }) => paint()),
        leave,
        dispose() {
            leave();
            bindings.forEach(({ row, paint }) => BOUND.get(row.id)?.delete(paint));
            container.removeEventListener('input', onInput);
            container.removeEventListener('change', onChange);
            container.removeEventListener('focusout', onFocusout);
            container.removeEventListener('click', onClick);
            container.removeEventListener('keydown', onKeydown);
        },
    };
}

// A named key's stored name, the twin of provider_models._CONNECTION_NAME: the resolver refuses any other.
const CONNECTION_NAME = /^[a-z0-9][a-z0-9_-]{0,31}$/;

/** The DeepSeek key a saved web search Model chooses: `deepseek` (the built-in key) for a blank value or another
 *  source's model (not applied), `deepseek@name` for `deepseek@name::`; null for a misspelt head or a name outside
 *  the key grammar as written, before `@default` reads as the built-in key (`deepseek@::`, `deepseek@Work::`,
 *  `deepseek@work@default::`), which the resolver refuses too (search_routes) instead of sending it on another key:
 *  the Key select shows it as not readable, never as an off or removed key. */
export function deepseekSearchKey(saved) {
    const text = String(saved || '').trim();
    const { source, model } = parseModelSource(text);
    const head = text.includes('::') ? text.slice(0, text.indexOf('::')) : '';
    const { kind, name } = connectionParts(head);
    if (kind === 'deepseek' && !model) return head === kind || CONNECTION_NAME.test(name) ? source : null;
    return /^deepseek\s*[@:]/i.test(text) ? null : 'deepseek';
}

/** The saved Model a chosen DeepSeek key writes (blank for the built-in key, `deepseek@name::` for a named one), or
 *  the saved value itself for its not-readable entry: the owner chooses a key, this editor spells it (DESIGN.md). */
export function searchModelForKey(choice, saved) {
    if (!String(choice || '').startsWith(API_CHOICE_PREFIX)) return saved;
    const id = choice.slice(API_CHOICE_PREFIX.length);
    return id === 'deepseek' ? '' : `${id}::`;
}

/** After a Source switch away from DeepSeek, the key spelling written for it is dropped; any other model stays. */
export function searchModelAfterSourceSwitch(source, saved) {
    const { source: head, model } = parseModelSource(saved);
    return source !== 'deepseek' && String(saved || '').trim() && connectionParts(head).kind === 'deepseek' && !model ? '' : saved;
}

/** Can these fields merge without losing a bound choice? Route grammar only; never tests credential/model availability. */
export function searchChoiceFits(source, saved) {
    const text = String(saved || '').trim();
    source = String(source || 'auto').trim().toLowerCase();
    if (searchModelAfterSourceSwitch(source, text) !== text) return false;  // a named DeepSeek key cannot follow a different Source
    if (!text || source === 'auto' || source === 'ddgs') return true;
    if (source === 'deepseek') return deepseekSearchKey(text) !== null
        && !(/^deepseek\s*[@:]/i.test(text) && text.endsWith(' (local)'));
    if (!['openai', 'openrouter', 'anthropic'].includes(source)) return false;
    if (!text.includes('::')) return source === 'openai' ? !text.includes('/')
        : source === 'openrouter' || /^anthropic\/[^/]+$/.test(text);  // saved bare IDs do not apply to Anthropic
    const { kind, model, valid, opaque } = apiRouteParts(text);
    return !opaque && valid && kind === source && Boolean(model) && !text.endsWith(' (local)')
        && (source === 'openrouter' || !model.includes('/'));
}

const searchKeyOptionsShown = new WeakMap();  // key select -> the English options it was last given here

/** Under DeepSeek, which takes no model, the Model field gives way to the key it uses: one entry per DeepSeek key of
 *  Accounts, labelled as every source select labels keys (`keys`: apiConnections()/configuredApiProviders() output),
 *  and a saved key that cannot send stays chosen and says why, so a save never moves the search to another key. */
export function syncSearchKey(source, field, select, keys = {}) {
    if (!source || !field || !select) return;
    const deepseek = source.value === 'deepseek';
    [[field, deepseek], [select, !deepseek]].forEach(([el, hidden]) => [el, ...(el.labels || [])].forEach((target) => { target.hidden = hidden; }));
    const key = deepseekSearchKey(field.value);
    const choice = key ? `${API_CHOICE_PREFIX}${key}` : 'saved';
    const [group] = routeChoiceGroups({ ...keys, currentChoice: key ? choice : '', includeSessions: false,
        includeSubscriptions: false, providers: (keys.providers || []).filter(({ id }) => connectionParts(id).kind === 'deepseek') });
    if (!key) group.options.unshift({ value: 'saved', label: 'Saved choice (not readable)' });
    const options = optionsOf(selectHtml('', [group], choice));
    if (searchKeyOptionsShown.get(select) !== options) {
        searchKeyOptionsShown.set(select, options);
        select.innerHTML = options;
    }
    select.value = choice;
}
