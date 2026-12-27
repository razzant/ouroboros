// API keys (docs/DESIGN.md §6 account-row anatomy, "Settings"). A provider holds its built-in key ("Default": today's
// flat settings) and the keys added beside it, which are rows of OUROBOROS_CONNECTIONS: kind, a name derived once
// from the label and never changed, the label, `enabled`, the kind's fields. Turning a built-in key off writes the
// secret-free row `{kind, name: "default", enabled: false}`. GET masks a row's secrets and the save keeps an
// untouched mask by row identity, so a row travels with its fields as shown. A role names the key it uses: nothing
// here picks, orders or rotates keys. Two hosts: setup draws every key of a provider as a row with its form in the
// provider's card and collects them with its other answers (`createConnectionsEditor`);
// Settings › Accounts and keys draws a head per key in its list and one key's form on that key's own page, and each
// of them writes at once (`keyHeads`, `mountKeyPage`, below).
import { apiClient } from './api_client.js';
import { adoptConnectionLabels, connectionLabel } from './connection_labels.js';
import { connectionTestChoices, connectionUsage } from './connection_usage.js';
import { saidMetaParts } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import { API_PROVIDER_ORDER, apiConnections, apiProviderLabel, compatibleEndpoint, connectionReferencesText, connectionRows, fixedKeyPreset } from './route_editor_primitives.js';
import { QWENCLOUD, QWENCLOUD_NOTE, QWENCLOUD_TEST_NOTE, isQwenCloudRow, qwenCloudAddress, qwenCloudDraftProblem, qwenCloudTestHint, withQwenCloudChoice } from './qwencloud_preset.js';
import { KIMI, KIMI_PLANS, kimiDraftProblem, kimiFormCard, kimiPlan, kimiRowPlan } from './kimi_code_preset.js';
import { HOPSCOTCH, hopscotchDraftProblem, hopscotchFormCard, isHopscotchRow } from './hopscotch_preset.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { CONFIRMS, MASKED, STALE_DISCARD, bindSettingRows, commitSetting, isKeyMask, onSettingsRead, outcomeLine, readSettings, setButtonBusy,
    settingsReadSnapshot, settingsRow, sinceWords } from './settings_controls.js';
import { checkerFieldsNote, checkerReads, checkerUses, deploymentOf } from './settings_policy.js';
import { rowById } from './settings_rows.js';
import { bindSecretInputs, resetSecretReveals } from './settings_secrets.js';
import { CONSENT_REVOKED, consentEdit, guardChip, keyHeadChip, keyRefusalBannerHtml, markTestCode, nextOutcome, paintServerCheck, providerTestNetworkErrorStatus,
    providerTestStatusText, providerTestTone, restoreConsent, retargetConsent, testVerdict } from './connection_server_check.js';
import { PROVIDER_CARDS, choiceWords, connectionConsentHtml, connectionFieldsHtml, connectionRowHtml, paintConnectionChoices, pressConnectionChoice,
    optionShown, seedConnectionChoices } from './settings_provider_cards.js';
import { revealNewRow, setInlineStatus } from './ui_helpers.js';
import { setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

// A key of one fixed address (`fixedKeyPreset`) takes its form, checks and profile from its preset.
const presetOf = (profile) => (profile === HOPSCOTCH.profile ? HOPSCOTCH : kimiPlan(profile));
const presetForm = (card, preset) => (preset === HOPSCOTCH ? hopscotchFormCard(card) : preset ? kimiFormCard(card, preset) : card);
const presetLacks = (preset, ...typed) => (preset === HOPSCOTCH ? hopscotchDraftProblem(...typed) : kimiDraftProblem(preset, ...typed));
// Its new key's name ends in six random characters its draft keeps until saved (`connectionNameFor`): a route left on a
// removed key of the same label, by a role, an agent, a Project or Safety's check, never reaches the new key.
const freshSuffix = () => Array.from(crypto.getRandomValues(new Uint8Array(6)), (byte) => (byte % 36).toString(36)).join('');

export const CONNECTIONS_KEY = 'OUROBOROS_CONNECTIONS';
export { connectionRows, connectionUsage };

/** Why Remove is not offered on a key the launch holds: the settings read marks it `launch_backed` (its saved overlay keeps the
 *  mark), and a removed row would be exposed again from the launch value. Turning it off stays. */
export const LAUNCH_KEY_NOTE = 'This key comes from how Ouroboros was launched, so it cannot be removed here. Turn it off to stop sending through it.';
/** Whether the settings read (or setup's list of ids) marks the named key `id` as backed by the launch. */
const launchBacked = (listed, id) => (Array.isArray(listed) ? listed : []).some((item) => item?.id === id && item.launch_backed === true);

/** An added key's stored name, derived once from its label: lower-case words joined by `-` and, given one, `-suffix`, unique in its card. */
export function connectionNameFor(label, taken = [], suffix = '') {
    const end = suffix ? `-${suffix}` : '';
    const base = (String(label || '').normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase()
        .replace(/[^a-z0-9]+/g, '-').replace(/^-+/, '').slice(0, 32 - end.length).replace(/-+$/, '') || 'key') + end;
    const used = new Set(['default', ...taken]);
    if (!used.has(base)) return base;
    for (let n = 2; ; n += 1) {
        const candidate = `${base.slice(0, 32 - String(n).length - 1).replace(/-+$/, '')}-${n}`;
        if (!used.has(candidate)) return candidate;
    }
}

/** A row's status word and meta line: what is true of this key now (docs/DESIGN.md §6). `legacyAddress`: the built-in compatible
 * row is served by the legacy OPENAI_BASE_URL pair, which only Settings edits. An address and a provider's words are never translated. */
export function connectionRowFacts({ draft = false, enabled = true, configured = false, source = '', usedBy = [], legacyAddress = '', fixed = false, refusalEpisode = null } = {}) {
    if (draft) return { tone: 'neutral', label: 'Not saved', meta: '' };
    const users = usedBy.join(', ');
    if (!enabled) return { tone: 'neutral', label: 'Disabled', meta: `${users ? `Named by ${users}` : 'Not used by any role'} · nothing is sent through it` };
    const use = users ? `used by ${users}` : 'not used by any role';
    const legacy = legacyAddress ? fmt(`Legacy OpenAI Base URL {address} with the OpenAI API key${fixed ? '' : ' · change the address in Settings → Accounts and keys'}`, { address: legacyAddress }) : '';
    if (!configured) return { tone: 'neutral', label: 'No key', meta: legacy ? `${legacy} · ${use}` : `${use[0].toUpperCase()}${use.slice(1)}` };
    const state = source === 'environment' ? 'Provided by environment' : legacy || 'Enabled', words = String(refusalEpisode?.words || '').trim();
    const meta = words ? saidMetaParts([{ raw: words }, state, use]) : `${state} · ${use}`;
    if (!refusalEpisode || typeof refusalEpisode !== 'object') return { tone: 'ok', label: 'Ready', meta };
    return { tone: 'warn', label: `Refusing${Number.isInteger(refusalEpisode.status_code) ? ` · HTTP ${refusalEpisode.status_code}` : ''}`, meta };
}

/** The legacy address a document's built-in compatible connection reads, or '' while it has its own. */
function legacyAddressOf(settings) {
    const endpoint = compatibleEndpoint(settings);
    return endpoint.legacy ? endpoint.baseUrl : '';
}

/** A compatible endpoint's learned refusal of prompt-cache hints, when the server reports one; else ''. */
export function cacheHintsNote(entry) {
    const fact = entry?.cache_hints;
    if (!fact || fact.refused !== true) return '';
    const when = new Date(fact.learned_at || fact.since || '');
    return `Cache hints: refused by this server${Number.isFinite(when.getTime())
        ? ` since ${when.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}` : ''}`;
}

function paintCacheHints(scope, entry) {
    const slot = scope.querySelector('[data-connection-cache]');
    if (!slot) return;
    const text = cacheHintsNote(entry);
    Object.assign(slot, { textContent: text, hidden: !text });
}

export function providerTestResultIsCurrent({
    sentGeneration, currentGeneration, sentFingerprint, currentFingerprint,
} = {}) {
    return sentGeneration === currentGeneration && sentFingerprint === currentFingerprint;
}

/**
 * A built-in key's Test request from its changed fields. The built-in compatible key reaches one of two
 * pairs (`compatibleEndpoint` over the page's flat draft `flat`): the request names it in `api_key_setting`,
 * and the legacy pair, edited outside the row, travels as the page holds it (a kept key stays masked), so
 * the probe is the pair a save would run.
 */
export function builtinTestRequest(kind, overrides, flat = {}) {
    if (kind !== 'openai-compatible') return { provider_id: kind, overrides };
    const pair = compatibleEndpoint(flat);
    return { provider_id: kind, api_key_setting: pair.apiKeySetting,
        overrides: pair.legacy ? { ...overrides, OPENAI_BASE_URL: pair.baseUrl, OPENAI_API_KEY: pair.apiKey } : overrides };
}

/**
 * Whether the built-in compatible key's draft reaches another pair (`compatibleEndpoint`, the pair its Test sends)
 * than the settings whose facts its row shows: another address, another key as the page holds it (a kept key stays
 * masked) or the other pair. While it does, those facts are not about what the row would send.
 */
export function reachesAnotherPair(facts = {}, draft = {}) {
    return JSON.stringify(compatibleEndpoint(draft)) !== JSON.stringify(compatibleEndpoint(facts));
}

/** The Accounts API-key rows of one Settings page: load, draft edits, collect, validate, Test. */
export function createConnectionsEditor({ root, onChange = () => {}, test = (body) => apiClient.providerTest(body) } = {}) {
    const cards = new Map(PROVIDER_CARDS.filter((card) => root.querySelector(`[data-connection-rows="${card.kind}"]`))
        .map((card) => [card.kind, card]));
    const kinds = API_PROVIDER_ORDER.filter((kind) => cards.has(kind));
    const panel = root.querySelector('[data-settings-panel="providers"]');
    let entries = [];
    let listed = [];            // the document's own `_meta.connections` entries (facts the picker does not read)
    let launched = new Set();   // ids of saved named keys the launch holds (setup's own read): they keep Disable, never Remove
    let usage = new Map();
    let slots = [];
    let pageSettings = {};      // the page's flat settings as last loaded or refreshed
    let legacyAddress = '';     // the built-in compatible row's legacy OPENAI_BASE_URL, when that pair serves it
    let builtinOff = new Set();
    let deployment = null;      // a managed deployment's checker connections are shown, never edited (settings_policy.js)
    let originals = new Map();  // uid → the loaded row: fields this page does not show travel unchanged
    let savedRows = new Map();  // id → the row as saved, which Back to Accounts may have loaded with draft edits
    let foreign = [];           // loaded rows of a kind this page has no card for, kept as they are
    let baseline = '[]';        // the rows as loaded: the setting travels only when they differ
    let serial = 0;
    const touched = new Set();  // cards the owner opened or closed: a reload never overrides that
    const generations = new Map();
    const inFlight = new Set();
    const asked = new WeakMap();  // row → the request its Test status answers (or awaits)
    const outcomes = new WeakMap();  // row → what its Test was withheld for (`guardCode`), until the address changes
    const addressed = new WeakMap();  // row → the address its consent box last stood for
    let rowBaselines = new WeakMap();

    const cardNode = (kind) => root.querySelector(`[data-provider-card="${cards.get(kind)?.id}"]`);
    const rowsHost = (kind) => root.querySelector(`[data-connection-rows="${kind}"]`);
    const addedRows = (kind) => [...(rowsHost(kind)?.querySelectorAll('[data-connection-row][data-uid]') || [])];
    const rowKey = (row) => (row.dataset.builtin === '1' ? row.dataset.kind : row.dataset.uid);
    const fieldInput = (row, field) => row.querySelector(`[data-connection-field="${field.rowField}"]`);
    const consentBox = (row) => row.querySelector('[data-connection-consent]');
    // The address a row's consent box stands for: its base URL as it would be saved, the built-in key's pair as the page holds it.
    const consentUrl = (row) => (row.dataset.builtin === '1' ? compatibleEndpoint(flatDraft()).baseUrl : fieldInput(row, { rowField: 'base_url' })?.value.trim() || '');
    const consentOf = (row, against) => (cards.get(row.dataset.kind)?.consent ? consentEdit(consentBox(row), consentUrl(row), against) : null);
    // A fixed-address key (setup's Add Kimi, or a loaded row of such a profile): saved and tested with its profile, at its
    // own address, and refused without its key, as on its own page (`mountKeyPage`).
    const fixedRow = (row) => presetOf(row?.dataset.profile);
    const keyMissing = (row) => {
        const input = fixedRow(row) ? fieldInput(row, { rowField: 'api_key' }) : null;
        const said = input && presetLacks(fixedRow(row), consentUrl(row), input.value);
        return said ? { input: fieldInput(row, { rowField: said.field }), ...said } : null;
    };

    function setCardOpen(kind, open) {
        const node = cardNode(kind);
        if (!node) return;
        node.querySelector('[data-provider-toggle]')?.setAttribute('aria-expanded', String(open));
        const body = node.querySelector('.settings-provider-body');
        if (body) body.hidden = !open;
    }

    // A draft takes the first free name of its card, after every saved one, in the order shown; a Kimi draft's ends in its own suffix.
    function names(kind) {
        const rows = addedRows(kind);
        const taken = rows.filter((row) => row.dataset.draft !== '1').map((row) => row.dataset.name);
        return new Map(rows.map((row) => {
            if (row.dataset.draft !== '1') return [row, row.dataset.name];
            const name = connectionNameFor(row.querySelector('[data-connection-label]')?.value, taken, row.dataset.nameSuffix);
            taken.push(name);
            return [row, name];
        }));
    }

    // Keep a disabled key as read when another row travels. Rebuilding it from the controls would turn
    // presentation changes (URL padding, label or keep-alive spelling) into edits after Back to Accounts.
    function parkedHopscotch(row, original) {
        return fixedRow(row) === HOPSCOTCH && row.dataset.enabled === '0' && original?.enabled === false
            && rowFingerprint(row) === rowBaselines.get(row)
            && JSON.stringify(original) === JSON.stringify(savedRows.get(`${row.dataset.kind}@${row.dataset.name}`));
    }

    function rowValue(row, name) {
        const card = cards.get(row.dataset.kind);
        const original = originals.get(row.dataset.uid) || {};
        if (parkedHopscotch(row, original)) return { ...original };
        const value = { ...original, kind: card.kind, name };
        const consent = consentOf(row, 'mounted');  // an edit of the draft `original` was loaded from, not of what is stored
        if (consent !== null) value[card.consent.rowField] = consent;
        const label = row.querySelector('[data-connection-label]')?.value.trim() || '';
        if (label || 'label' in original) value.label = label;
        const enabled = row.dataset.enabled !== '0';
        if (!enabled || 'enabled' in original) value.enabled = enabled;
        for (const field of card.fields) {
            const input = fieldInput(row, field);
            if (!input) continue;  // the built-in row draws no choice: its stored word travels as loaded
            const text = field.secret ? input.value || '' : (input.value || '').trim();
            if (text || field.rowField in original) value[field.rowField] = text;
        }
        if (fixedRow(row)) value.profile = fixedRow(row).profile;
        return value;
    }

    function collectRows() {
        const rows = [];
        for (const kind of kinds) {
            if (builtinOff.has(kind)) rows.push({ kind, name: 'default', enabled: false });
            for (const [row, name] of names(kind)) rows.push(rowValue(row, name));
        }
        return [...rows, ...foreign];
    }

    function paintRow(row) {
        const kind = row.dataset.kind;
        const card = cards.get(kind);
        const builtin = row.dataset.builtin === '1';
        const draft = row.dataset.draft === '1';
        const id = builtin ? kind : `${kind}@${row.dataset.name}`;
        const entry = draft ? null : entries.find((item) => item.id === id);
        const enabled = builtin ? !builtinOff.has(kind) : row.dataset.enabled !== '0';
        const legacy = builtin && kind === 'openai-compatible' ? legacyAddress : '';
        // The built-in compatible row's pair is also edited beside it (Settings' legacy address, the OpenAI key a
        // legacy pair travels with): the facts loaded or refreshed stand only while the draft still reaches their pair.
        const moved = builtin && kind === 'openai-compatible' && reachesAnotherPair(pageSettings, flatDraft());
        const unsaved = draft || row.dataset.unsaved === '1';  // typed in this setup: a Kimi key says Not saved, as its hint does, until Start
        const changed = (fixedRow(row) ? unsaved : draft) || moved || rowFingerprint(row) !== rowBaselines.get(row);
        const fixed = !draft && checkerUses(deployment, id);
        const facts = connectionRowFacts({ draft: changed, enabled, fixed,
            configured: Boolean(entry?.configured), source: entry?.source, usedBy: usage.get(id) || [], legacyAddress: legacy,
            refusalEpisode: entry?.refusal_episode || null });
        const status = row.querySelector('[data-connection-status]');
        Object.assign(status, { textContent: facts.label, hidden: false });
        status.dataset.tone = facts.tone;
        const meta = row.querySelector('[data-connection-meta]');
        Object.assign(meta, { textContent: facts.meta, hidden: !facts.meta });
        if (!builtin) {
            const label = row.querySelector('[data-connection-label]')?.value.trim();
            row.querySelector('[data-connection-title]').textContent = label || (draft ? `New ${fixedRow(row)?.title || card.title} key` : row.dataset.name);
        }
        const toggle = row.querySelector('[data-connection-toggle]');
        Object.assign(toggle, { textContent: enabled ? 'Disable' : 'Enable', hidden: draft,
            title: enabled ? 'Keep the key; nothing is sent through it until you enable it again'
                : 'Let the roles that name this key send through it again' });
        const remove = row.querySelector('[data-connection-remove]');
        // The built-in key's Remove clears its stored credential; a key the environment provides is turned off
        // instead, and a legacy pair keeps nothing in this row to clear.
        remove.hidden = builtin && !(entry?.configured && entry.source !== 'environment' && !legacy);
        remove.title = builtin ? 'Clear this key when you save' : draft ? 'Discard this key' : 'Forget this key when you save';
        // A saved named key the launch holds is exposed again from the launch value once forgotten: Remove is not offered
        // (a draft or a key only this setup saved keeps it), and the row says why. Disable stays.
        const launch = !builtin && !draft && row.dataset.unsaved !== '1' && (launched.has(id) || launchBacked(listed, id));
        if (launch) remove.hidden = true;
        // A Kimi row cannot go on without its one key: held by the launch, its field offers no Clear (its own page has
        // none). A replacement typed over the stored mask, or erased, is dropped by Keep saved key, which shows only then.
        const heldKey = launch && fixedRow(row) && fieldInput(row, { rowField: 'api_key' });
        if (heldKey) {
            heldKey.closest('.form-field')?.querySelector('.secret-clear')?.setAttribute('hidden', '');
            heldKey.closest('.secret-input-row')?.setAttribute('data-launch-held', '');
            const keep = row.querySelector('[data-connection-keep-saved]');
            if (keep) keep.hidden = heldKey.value === (heldKey.dataset.appliedValue ?? '');
        }
        const launchNote = row.querySelector('[data-connection-launch]');
        if (launchNote) Object.assign(launchNote, { textContent: launch ? LAUNCH_KEY_NOTE : '', hidden: !launch });
        paintCacheHints(row, changed ? null : listed.find((item) => item?.id === id));
        // The organization's Supervisor sends through this key: it keeps Test, and nothing here changes it. A built-in
        // key it only borrows a field of (the legacy compatible pair's OpenAI key) keeps its row: only that field is fixed.
        row.querySelector('[data-connection-fixed]').hidden = !fixed;
        const hint = row.querySelector('[data-connection-test-hint]');  // no chosen model yet: a Test could only fail
        if (hint) {
            hint.hidden = !unsaved;
            row.querySelector('[data-connection-test]').hidden = unsaved;
        }
        const read = builtin && !fixed ? card.fields.filter((field) => checkerReads(deployment, field.settingKey)) : [];
        Object.assign(row.querySelector('[data-connection-fixed-fields]'), {
            textContent: checkerFieldsNote(read.map((field) => field.label)), hidden: !read.length });
        if (read.some((field) => field.secret || field.credential)) remove.hidden = true;
        const inputs = fixed ? [...row.querySelectorAll('.connection-fields input')]
            : [...read.map((field) => fieldInput(row, field)), fixedRow(row) && fieldInput(row, { rowField: 'base_url' })];  // Kimi Code's fixed address
        for (const input of inputs.filter(Boolean)) {
            input.readOnly = true;
            input.closest('.form-field')?.querySelector('.secret-clear')?.setAttribute('hidden', '');
        }
        if (fixed) { toggle.hidden = true; remove.hidden = true; }
        paintConnectionChoices(row);  // a held key's choice is shown, never pressed
        const box = consentBox(row);
        if (box) {  // the box stands for the address shown: a new one starts it unticked, whatever a Test asked at the last
            const url = consentUrl(row);
            if (addressed.has(row) && addressed.get(row) !== url) { retargetConsent(box, url); outcomes.delete(row); }
            addressed.set(row, url);
            box.disabled = fixed || (builtin && checkerReads(deployment, card.consent.settingKey));  // the organization's key keeps its consent too
            paintServerCheck(row, { outcome: outcomes.get(row) || '' });
        }
    }

    function paintAll() {
        root.querySelectorAll('[data-connection-row]').forEach(paintRow);
    }

    // Field edits withdraw saved readiness without duplicating provider credential rules.
    // Toggle status remains independent, and restoring the loaded fields restores their facts.
    function rowFingerprint(row) {
        return JSON.stringify([row.querySelector('[data-connection-label]')?.value.trim() || '', consentBox(row)?.checked ? 1 : 0,
            ...cards.get(row.dataset.kind).fields.map((field) => {
                const input = fieldInput(row, field);
                return [field.secret ? input?.value || '' : (input?.value || '').trim(), input?.dataset.forceClear || ''];
            })]);
    }

    function expire(row) {
        const key = rowKey(row);
        generations.set(key, (generations.get(key) || 0) + 1);
        asked.delete(row);
        setInlineStatus(row.querySelector('[data-connection-test-status]'), '', 'muted');
        markTestCode(row.querySelector('[data-connection-test-status]'), '');
    }

    // A row's box as the loaded draft holds it: ticked while a consent is stored for the address the row has.
    function readConsent(row) {
        const card = cards.get(row.dataset.kind);
        const box = consentBox(row);
        if (!card?.consent || !box) return;
        const stored = row.dataset.builtin === '1' ? pageSettings[card.consent.settingKey] : originals.get(row.dataset.uid)?.[card.consent.rowField];
        const word = String(stored ?? '').trim();  // the revocation word reads as no consent, as everywhere
        restoreConsent(box, { stands: Boolean(word) && word !== CONSENT_REVOKED, url: consentUrl(row) });
        addressed.set(row, consentUrl(row));
        outcomes.delete(row);
    }

    // `saved`: setup's saved rows; a row not among them was typed in this setup and is not saved yet.
    function load(settings = {}, { modelSlots = [], saved = null, launchBacked = [] } = {}) {
        slots = modelSlots;
        launched = new Set((Array.isArray(launchBacked) ? launchBacked : []).map(String));
        savedRows = new Map(connectionRows(saved).map((row) => [`${row.kind}@${row.name}`, row]));
        pageSettings = settings;
        deployment = deploymentOf(settings?._meta);
        entries = apiConnections(settings);
        listed = Array.isArray(settings?._meta?.connections) ? settings._meta.connections : [];
        adoptConnectionLabels(settings?._meta?.connections);
        usage = connectionUsage(settings, modelSlots);
        legacyAddress = legacyAddressOf(settings);
        const rows = connectionRows(settings?.[CONNECTIONS_KEY]);
        builtinOff = new Set([
            ...rows.filter((row) => row.name === 'default' && row.enabled === false).map((row) => row.kind),
            ...entries.filter((entry) => entry.builtin && !entry.enabled).map((entry) => entry.kind),
        ]);
        foreign = rows.filter((row) => !cards.has(row.kind));
        originals = new Map();
        for (const card of PROVIDER_CARDS) {
            const host = rowsHost(card.kind);
            if (!host) continue;
            addedRows(card.kind).forEach((row) => { resetSecretReveals(row); row.remove(); });
            const added = rows.filter((row) => row.kind === card.kind && row.name !== 'default');
            host.insertAdjacentHTML('beforeend', added.map((row) => {
                const uid = `${card.id}-${serial += 1}`;
                originals.set(uid, row);
                return connectionRowHtml(presetForm(card, fixedKeyPreset(row)), { uid, name: row.name, label: row.label, enabled: row.enabled !== false, values: row,
                    unsaved: Boolean(saved) && !savedRows.has(`${row.kind}@${row.name}`) });
            }).join(''));
            addedRows(card.kind).forEach((row) => { bindSecretInputs(row); paintConnectionChoices(row); });
            if (added.length && !touched.has(card.kind)) setCardOpen(card.kind, true);
        }
        root.querySelectorAll('[data-connection-row]').forEach(expire);
        root.querySelectorAll('[data-connection-row]').forEach(readConsent);  // a field of the draft: before its baseline
        rowBaselines = new WeakMap([...root.querySelectorAll('[data-connection-row]')].map((row) => [row, rowFingerprint(row)]));
        paintAll();
        baseline = JSON.stringify(collectRows());
    }

    // `plan`: a Kimi key (the card's Add Kimi, or a Plan pressed on a key not saved yet, whose place it takes with nothing of
    // `replaced`: no typed key, reveal, Test or stored name, so a role chosen for that key is not moved). Its name and fixed
    // address stand filled as typed, not as stored, so a Test sends them; the caret goes to its key, or stays on the Plan.
    function addRow(kind, plan, replaced = null) {
        const card = cards.get(kind);
        const host = rowsHost(kind);
        if (!card || !host) return;
        host.insertAdjacentHTML('beforeend', connectionRowHtml(presetForm(card, plan), { uid: `${card.id}-${serial += 1}`, draft: true }));
        const row = host.lastElementChild;
        if (replaced) { resetSecretReveals(replaced); originals.delete(replaced.dataset.uid); replaced.before(row); replaced.remove(); }  // a plan press swaps the draft in place, dropping what it was loaded from (its typed key)
        if (plan) {
            row.dataset.nameSuffix = freshSuffix();
            row.querySelector('[data-connection-label]').value = plan.label;
            fieldInput(row, { rowField: 'base_url' }).value = plan.baseUrl;
        }
        bindSecretInputs(row);
        seedConnectionChoices(row);  // a new key starts on the word the server would seed and stores it
        readConsent(row);  // and without consent: nothing was given for an address it has not got
        paintRow(row);
        setCardOpen(kind, true);
        revealNewRow(row, row.querySelector(replaced ? `[data-kimi-plan-value="${plan.profile}"]` : plan ? '[data-connection-field="api_key"]' : '[data-connection-label]'));
        onChange();
    }

    function toggleRow(row) {
        const kind = row.dataset.kind;
        if (row.dataset.builtin !== '1') row.dataset.enabled = row.dataset.enabled === '0' ? '1' : '0';
        else if (builtinOff.has(kind)) builtinOff.delete(kind);
        else builtinOff.add(kind);
        paintRow(row);
        onChange();
    }

    function removeRow(row) {
        const card = cards.get(row.dataset.kind);
        if (row.dataset.builtin === '1') {
            // The built-in key stays where it is typed; Remove clears what makes it usable.
            for (const field of card.fields.filter((item) => item.secret || item.credential)) {
                const input = fieldInput(row, field);
                if (!input) continue;
                input.value = '';
                if (field.secret) input.dataset.forceClear = '1';
                input.dispatchEvent(new Event('input', { bubbles: true }));
            }
            const box = consentBox(row);
            if (box && !box.disabled && box.checked) box.checked = false;  // a removed key takes its draft consent with it
            onChange();
            return;
        }
        // The caret moves to the key now in this place, else to the one before (docs/DESIGN.md "List editors").
        const rows = [...rowsHost(card.kind).querySelectorAll('[data-connection-row]')];
        const next = rows[rows.indexOf(row) + 1] || rows[rows.indexOf(row) - 1];
        resetSecretReveals(row);
        row.remove();
        if (next) revealNewRow(next, next.querySelector('input'));
        else cardNode(card.kind)?.querySelector('[data-connection-add]')?.focus();
        onChange();
    }

    // The page's flat draft: the settings last loaded or refreshed under the built-in rows' current fields,
    // so a pair edited partly outside its row (the OpenAI key of a legacy compatible pair) reads as typed.
    function flatDraft() {
        const values = { ...pageSettings };
        root.querySelectorAll('[data-connection-row][data-builtin="1"]').forEach((row) => {
            for (const field of cards.get(row.dataset.kind).fields) {
                const input = fieldInput(row, field);
                if (input) values[field.settingKey] = input.value;
            }
        });
        return values;
    }

    // One short model request against the row's draft; only owner-edited fields travel, because a saved
    // secret arrives MASKED: an untouched field tests the saved value server-side, an emptied one the draft.
    function testRequest(row) {
        const card = cards.get(row.dataset.kind);
        const builtin = row.dataset.builtin === '1';
        const overrides = {};
        for (const field of card.fields) {
            const input = fieldInput(row, field);
            const value = (input?.value || '').trim();
            if (value !== (input?.dataset.appliedValue ?? '').trim()) overrides[builtin ? field.settingKey : field.rowField] = value;
        }
        const consent = consentOf(row);  // what the draft would allow; a Test saves none of it
        if (consent !== null) overrides[builtin ? card.consent.settingKey : card.consent.rowField] = consent;
        if (fixedRow(row)) overrides.profile = fixedRow(row).profile;
        return builtin ? builtinTestRequest(card.kind, overrides, flatDraft())
            : { provider_id: card.kind, connection: names(card.kind).get(row), overrides };
    }

    // A Test status answers one request: an edit outside the row that changes it clears it too.
    function settle() {
        root.querySelectorAll('[data-connection-row]').forEach((row) => {
            if (asked.has(row) && asked.get(row) !== JSON.stringify(testRequest(row))) expire(row);
        });
    }

    async function testRow(row) {
        const key = rowKey(row);
        if (inFlight.has(key)) return;
        const status = row.querySelector('[data-connection-test-status]');
        const button = row.querySelector('[data-connection-test]');
        const lacking = keyMissing(row);  // nothing is sent without a Kimi Code membership key
        if (lacking) { setInlineStatus(status, `Not tested. ${lacking.message}`, 'danger'); return; }
        const sent = testRequest(row);
        const sentGeneration = generations.get(key) || 0;
        const current = () => row.isConnected && providerTestResultIsCurrent({ sentGeneration,
            currentGeneration: generations.get(key) || 0,
            sentFingerprint: JSON.stringify(sent), currentFingerprint: JSON.stringify(testRequest(row)) });
        asked.set(row, JSON.stringify(sent));
        inFlight.add(key);
        setButtonBusy(button, true);
        setInlineStatus(status, 'Testing…', 'muted');
        try {
            const data = await test(sent);
            if (current()) {
                setInlineStatus(status, providerTestStatusText(data), providerTestTone(data));
                markTestCode(status, testVerdict(data).code);  // what the check withheld for decides the box, as on a key's page
                outcomes.set(row, nextOutcome(data, outcomes.get(row)));
                paintServerCheck(row, { outcome: outcomes.get(row) });
            }
        } catch (error) {
            if (current()) setInlineStatus(status, providerTestNetworkErrorStatus(error), 'danger');
        } finally {
            inFlight.delete(key);
            setButtonBusy(button, false);
        }
    }

    // The press that drops a replacement over a launch-held key: the stored mask shows again, as the edit that follows any
    // field change (a verdict expires, the row repaints). Nothing is looked up or sent.
    function keepSavedKey(row) {
        const input = fieldInput(row, { rowField: 'api_key' });
        if (!input) return;
        input.value = input.dataset.appliedValue ?? '';
        delete input.dataset.forceClear;
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.focus();
    }

    function onClick(event) {
        const target = event.target instanceof Element ? event.target : null;
        const toggle = target?.closest('[data-provider-toggle]');
        if (toggle) {
            const kind = toggle.closest('[data-provider-card]')?.querySelector('[data-connection-add]')?.dataset.connectionAdd;
            touched.add(kind);
            setCardOpen(kind, toggle.getAttribute('aria-expanded') !== 'true');
            return;
        }
        const add = target?.closest('[data-connection-add]');
        if (add) { addRow(add.dataset.connectionAdd, kimiPlan(add.dataset.connectionPreset)); return; }
        const row = target?.closest('[data-connection-row]');
        if (!row) return;
        const plan = kimiPlan(target.closest('[data-kimi-plan-value]')?.dataset.kimiPlanValue);
        if (plan) { if ((row.dataset.draft === '1' || row.dataset.unsaved === '1') && plan.profile !== row.dataset.profile) addRow(row.dataset.kind, plan, row); return; }
        const option = target.closest('[data-connection-choice-value]');
        if (option) { if (pressConnectionChoice(option)) onInput({ target: option }); return; }
        if (target.closest('[data-connection-keep-saved]')) keepSavedKey(row);
        else if (target.closest('[data-connection-test]')) void testRow(row);
        else if (target.closest('[data-connection-toggle]')) toggleRow(row);
        else if (target.closest('[data-connection-remove]')) removeRow(row);
    }

    // A displayed verdict is only good for the draft it tested: any edit of the row clears it,
    // and so does an edit beside the rows that changes what it asked (Settings' legacy address).
    // Every row repaints: an edit beside a row, or in another one, can move the pair it describes.
    function onInput(event) {
        const row = event.target instanceof Element ? event.target.closest('[data-connection-row]') : null;
        if (row) expire(row);
        paintAll();
        settle();
        if (row) onChange();
    }

    panel?.addEventListener('click', onClick);
    panel?.addEventListener('input', onInput);

    return {
        load,
        /** Re-read a draft's facts (which keys it holds, who names them) without remounting: an edit outside
         * the rows, such as the OpenAI key a legacy pair travels with, repaints them; drafts and baselines stay. */
        refresh(settings = {}) {
            pageSettings = settings;
            entries = apiConnections(settings);
            usage = connectionUsage(settings, slots);
            legacyAddress = legacyAddressOf(settings);
            paintAll();
            settle();
        },
        /** Re-base the boxes' stored reading (`applied`) onto `saved`, setup's saved state in the draft's own settings keys: a box
         *  SHOWS the draft and a Test adds only what differs from what is stored, while `collect` and `consent` stay edits of the draft as loaded. */
        rebaseConsent(saved = {}) {
            const savedRows = connectionRows(saved[CONNECTIONS_KEY]);
            for (const row of root.querySelectorAll('[data-connection-row]')) {
                const card = cards.get(row.dataset.kind), box = consentBox(row), builtin = row.dataset.builtin === '1';
                if (!card?.consent || !box) continue;
                const savedRow = builtin ? null : savedRows.find((entry) => entry.kind === card.kind && entry.name === row.dataset.name);
                const word = String((builtin ? saved[card.consent.settingKey] : savedRow?.[card.consent.rowField]) ?? '').trim();
                box.dataset.applied = word && word !== CONSENT_REVOKED ? '1' : '0';
                box.dataset.appliedUrl = builtin ? compatibleEndpoint(saved).baseUrl : String(savedRow?.base_url ?? '').trim();
            }
            paintAll();  // a withdrawal the draft holds of a stored consent is offered from the first paint
        },
        /** The built-in key's consent as the flat setting the draft saves with its fields (`null` while it stands as loaded). */
        consent(kind) {
            const row = root.querySelector(`[data-connection-row][data-builtin="1"][data-kind="${kind}"]`);
            return row ? consentOf(row, 'mounted') : null;
        },
        /** The setting travels only when the rows differ from the loaded ones. */
        collect() {
            const rows = collectRows();
            return JSON.stringify(rows) === baseline ? {} : { [CONNECTIONS_KEY]: rows };
        },
        /** `{input, message}` per field a save would refuse; painted by the page after a save attempt. */
        validate() {
            const errors = [];
            for (const card of PROVIDER_CARDS) {
                const seen = new Set();
                for (const row of addedRows(card.kind)) {
                    const labelInput = row.querySelector('[data-connection-label]');
                    const label = labelInput.value.trim();
                    const named = label || row.dataset.name || '';
                    const title = fixedRow(row)?.title || card.title;
                    if (row.dataset.draft === '1' && !label) errors.push({ input: labelInput, message: `${title}: name the new key.` });
                    const lacking = keyMissing(row);
                    if (lacking && !(lacking.field === 'api_key' && parkedHopscotch(row, originals.get(row.dataset.uid)))) errors.push(lacking);
                    for (const field of card.fields.filter((item) => item.required)) {
                        const input = fieldInput(row, field);
                        if (!input.value.trim()) errors.push({ input, message: fmt(`${title} · ${named ? '{name}' : 'new key'}: enter the ${field.label}.`, { name: named }) });
                    }
                    if (named && seen.has(named.toLowerCase())) errors.push({ input: labelInput,
                        message: fmt(`${title}: two keys are named {name}. Give each its own name.`, { name: named }) });
                    seen.add(named.toLowerCase());
                }
            }
            return errors;
        },
        connections: () => entries,
        destroy() {
            panel?.removeEventListener('click', onClick);
            panel?.removeEventListener('input', onInput);
        },
    };
}

/* ---- Settings › Accounts and keys: a head per key in the list, one key on its own page -----------------------------
   settings_accounts.js composes the list and hands a key's page its body. A head's switch and a key's Save, Turn off
   and Remove each write at once, through the row helper (settings_controls.js commitSetting). A built-in key is its
   flat settings: only the fields that changed travel, and a kept secret never does. A key added beside it is one row
   of the list, written from a fresh read with that read's token: a list that changed meanwhile is refused and shown,
   never retried. A secret is never shown back by a save: it has no "was" and no Undo. */

const LIST_ROW = { id: CONNECTIONS_KEY, keys: [CONNECTIONS_KEY], page: 'accounts', name: 'API keys', control: { kind: 'custom' }, writer: 'generic', keepDraftOnDecline: true };
const cardOf = (kind) => PROVIDER_CARDS.find((card) => card.kind === kind) || null;
const KEY_REREAD = 'The key’s settings could not be verified. Discard changes to read them again.';
const KEY_CONFLICT = { text: `Not saved. ${KEY_REREAD}`, tone: 'warn' };
const KEY_UNREAD = { text: 'The current connection could not be checked. Read Settings again before saving or removing this key.', tone: 'warn' };
const KEY_LAST_READ = { text: 'This shows the key as last read.', tone: 'warn' };
const landed = (outcome) => outcome?.state === 'saved' || outcome?.state === 'saved_then_failed';
const TESTS = new Map();         // key id → verdict tied to the edit revision tested
let keyWrites = Promise.resolve();  // one key write at a time: each starts from its own fresh read
let pageSerial = 0;

export const keyPath = (kind, name = '') => `accounts/key/${kind}${name ? `/${encodeURIComponent(name)}` : ''}`;
const keyId = (kind, name = '') => (name ? `${kind}@${name}` : kind);
const keyFacts = (doc, id) => doc?._meta?.connections?.find?.((row) => row.id === id);

/** `accounts/key/<kind>[/<name>]` as `{ kind, name }`, `accounts/key/new` as `{ fresh: true }`; null for neither. */
export function parseKeyPath(path) {
    const preset = [...KIMI_PLANS, HOPSCOTCH].find((each) => path === each.path);  // its own link starts a new key of it
    if (preset) return { kind: preset.kind, name: '', fresh: true, preset };
    const [family, word, kind = '', ...rest] = String(path || '').split('/');
    if (family !== 'accounts' || word !== 'key') return null;
    if (kind === 'new' && !rest.length) return { kind: '', name: '', fresh: true };
    let name = rest.join('/');
    try { name = decodeURIComponent(name); } catch { /* a name with a stray percent is read as written */ }
    return cardOf(kind) ? { kind, name, fresh: false } : null;
}

/** A key's name, in the list and as its page's title: its provider as the pickers name it, then the key's own name. */
const keyName = (kind, name = '') => `${apiProviderLabel(kind)} · ${name ? connectionLabel(keyId(kind, name)) : 'Default'}`;
export function keyTitle(path) {
    const key = parseKeyPath(path);
    return !key ? 'API key' : key.fresh ? (key.preset === HOPSCOTCH ? HOPSCOTCH.title : key.preset ? KIMI.title : 'New key') : keyName(key.kind, key.name);
}

/** Who names a key, as one line: its roles and agents, or that none does. */
const usedWords = (users = []) => (users.length ? users.join(', ') : 'No role uses it');

/**
 * The keys of a settings document as the list shows them: `keys`, a head for every key that exists (switched off or
 * not), and `more`, the provider cards that have none yet. A head says what the key was set to among its kind's
 * choices (OpenAI's API) and who names it; its chip speaks only of what stands in the way or was just proved: no key,
 * the organization's key, or what the last Test here said.
 */
export function keyHeads(settings = {}, { tests = TESTS } = {}) {
    const deployment = deploymentOf(settings?._meta);
    const usage = connectionUsage(settings, settings?._meta?.setup_contract?.modelSlots || []);
    const legacy = legacyAddressOf(settings);
    adoptConnectionLabels(settings?._meta?.connections);
    const rows = connectionRows(settings?.[CONNECTIONS_KEY]);
    const keys = [];
    const more = [KIMI, HOPSCOTCH];
    for (const entry of apiConnections(settings)) {
        const card = cardOf(entry.kind);
        if (!card) continue;
        if (entry.builtin && !entry.configured && entry.enabled) { more.push(card); continue; }
        const fixed = checkerUses(deployment, entry.id);
        const revision = keyFacts(settings, entry.id)?.edit_revision;
        const address = entry.source !== 'environment' && entry.builtin && entry.kind === 'openai-compatible' ? legacy : '';
        const lastTest = tests.get(entry.id);
        const test = lastTest?.revision === revision ? lastTest : null;
        const chip = keyHeadChip({ fixed, test, configured: entry.configured, refused: entry.refusal_episode || null });
        // Put the exact dispatched model first in the head's meta text so it travels with the verdict without widening its chip.
        const tested = test?.model && chip?.text === test.text ? fmt('Last Test model: {model}', { model: test.model }) : '';
        const stored = entry.builtin ? settings : rows.find((row) => row.kind === entry.kind && row.name === entry.name);
        const chosen = choiceWords(card, (field) => stored?.[entry.builtin ? field.settingKey : field.rowField]);
        const from = entry.source === 'environment' ? 'From the environment' : address && fmt('Legacy address {address}', { address });
        keys.push({
            id: entry.id, kind: entry.kind, name: entry.builtin ? '' : entry.name, card, enabled: entry.enabled, fixed, revision,
            path: keyPath(entry.kind, entry.builtin ? '' : entry.name),
            title: keyName(entry.kind, entry.builtin ? '' : entry.name),
            meta: [tested, from, kimiRowPlan(entry) && `${KIMI.title} ${kimiRowPlan(entry).pay}`, isHopscotchRow(entry) && `${HOPSCOTCH.title} key`, ...chosen, usedWords(usage.get(entry.id))].filter(Boolean).join(' · '),
            chip,
        });
    }
    return { keys, more };
}

/** An editor's result line for an Outcome: the shared sentences, and `Saved` with when it applies for a landed write
 *  (never the value: a key is a secret). */
export function editorLine(outcome, saved = 'Saved', connections = []) {
    if (!outcome) return {};
    if (outcome.state === 'unchanged') return { text: 'Nothing changed.', tone: 'muted' };
    const line = outcomeLine({ keys: [], control: { kind: 'secret' } }, { ...outcome, old: undefined, withheld: outcome.withheld || 'structure' });
    if (!line) return {};
    const text = outcome.state === 'saved' ? line.text.replace(/^Saved/, saved) : line.text;
    const and = (said, message) => fmt('{line}. {message}', { line: { own: said }, message });
    const words = { text: line.note ? and(text, line.note) : text, tone: line.tone, details: line.details }, references = referencesLine(outcome, connections);
    return references.text ? { ...words, text: and(words.text, references.text), tone: 'warn' } : words;
}

/** A key saved, turned off or removed: the rows that still name a key which cannot send, as the save's answer lists
 *  them (`connection_references`), or nothing. */
export function referencesLine(outcome, connections = []) {
    const text = connectionReferencesText(outcome?.references, connections);
    return text ? { text, tone: 'warn' } : {};
}

/** Write the list of added keys from a fresh read: `change(rows, fresh)` answers the next list, or null when the key
 *  it meant is no longer there. One write at a time. */
function writeKeyList(change, { ask, switchOnly = false } = {}) {
    const run = async () => {
        let fresh;
        try { fresh = await readSettings(); } catch (error) { return { state: 'refused', effect: 'now', withheld: '', message: String(error?.message || error), code: 'settings_unread' }; }
        const conditions = {};
        const next = change(connectionRows(fresh[CONNECTIONS_KEY]), fresh, conditions);
        if (!next) return { state: 'changed_elsewhere', effect: 'now', withheld: '', message: '', code: '' };
        const token = fresh._meta?.tokens?.[CONNECTIONS_KEY];
        if (!token) return { state: 'refused', effect: 'now', withheld: '', message: tx('Read Settings again before writing this list.'), code: 'settings_unread' };
        return commitSetting({ ...LIST_ROW, readBack: !switchOnly }, next,
            { confirmed: true, ifUnchanged: { ...conditions, [CONNECTIONS_KEY]: token }, ask });
    };
    const queued = keyWrites.then(run);
    keyWrites = queued.catch(() => {});
    return queued;
}

/** Turn on only the binding the control displayed. Off still follows identity; a matching editor can get its own receipt. */
export function setKeyEnabled({ kind, name = '' }, enabled, { ask, revision, editor = false } = {}) {
    if (enabled && !revision) return { state: 'refused', message: tx(KEY_UNREAD.text), code: 'settings_unread' };
    const stored = name || 'default';
    return writeKeyList((rows, fresh, conditions) => {
        const at = rows.findIndex((row) => row.kind === kind && row.name === stored);
        const same = revision && revision === keyFacts(fresh, keyId(kind, name))?.edit_revision;
        if (enabled && !same) return null;
        if (same && (enabled || editor)) conditions.connection_edit = revision;
        if (name) return at < 0 ? null : rows.map((row, i) => (i === at ? { ...row, enabled: Boolean(enabled) } : row));
        const rest = rows.filter((_, i) => i !== at);
        return enabled ? rest : [...rest, { kind, name: 'default', enabled: false }];
    }, { ask, switchOnly: true });
}

/**
 * Mount one key's page: `accounts/key/<kind>` (the built-in key), `accounts/key/<kind>/<name>` (a key added beside
 * it) or `accounts/key/new`. Its form is the key's own fields with Test and its own Save; Turn off and Remove stand
 * under it, and Remove asks first. `ctx` is the shell's (`readSettings`, `openSettings`, `ask`); `test` sends one
 * short model request; `left(note, added, warning)` is called after the key was added or removed, with the sentence
 * for the list and the roles that still name a key which cannot send.
 */
export function mountKeyPage(container, { path, ctx = {}, test = (body) => apiClient.providerTest(body), left = () => {} } = {}) {
    const key = parseKeyPath(path) || { kind: '', name: '', fresh: true };
    const uid = `key-${pageSerial += 1}`;
    const read = ctx.readSettings || readSettings;
    let settings = null;
    let latestRead = null, paintedRead = null;
    let asRead = '';        // the stored row this form was drawn from: a save over a newer one is refused
    let kind = key.kind || PROVIDER_CARDS[0].kind;
    let preset = key.preset || null;  // QwenCloud's choice or Kimi Code's page: an OpenAI Compatible draft it fills, checks and saves with its profile
    let rows = null, suffix = freshSuffix();  // a new Kimi key's name ends in `suffix`, drawn again for the next key once one is added
    let generation = 0;     // an edit ends the Test in flight
    let dirty = false, conflicted = false, pending = '';
    let switchOn = true, switchRevision = '', fieldFacts = '', refusalBanner = '';
    const lifetime = new AbortController();
    const readTokens = () => settings?._meta?.tokens || {};
    const keepRead = (next) => ({ ...next, _meta: { ...next._meta, tokens: { ...next._meta?.tokens } } });
    let gone = false;
    let said = null, testLine = false, testing = null, awaitingSaveRead = null;
    let withheld = '';      // what a Test of this draft was withheld for (`guardCode`), until its address changes
    const builtin = !key.fresh && !key.name;
    const id = () => keyId(kind, key.name);
    const card = () => cardOf(kind);
    const find = (selector) => container.querySelector(selector);
    const paintActions = () => {
        const discard = find('[data-editor-discard]');
        const doc = container.ownerDocument, save = find('[data-editor-save]');
        const handoff = conflicted && !pending && save && doc?.activeElement === save;
        discard?.toggleAttribute('hidden', !dirty);
        for (const action of ['editor-save', 'editor-discard', 'key-toggle', 'editor-remove']) {
            const button = find(`[data-${action}]`);
            if (!button) continue;
            if (pending === action) button.setAttribute('aria-busy', 'true');
            else button.removeAttribute('aria-busy');
            button.disabled = (action === 'editor-save' && conflicted) || Boolean(pending && pending !== action);
        }
        // Discard cannot take focus until the pending Save has released it.
        if (handoff && discard && !discard.hidden && !discard.disabled && shown()
            && (doc.activeElement === save || doc.activeElement === doc.body)) discard.focus({ preventScroll: true });
        for (const section of ['.accounts-key-form', '[data-settings-fold]']) {
            find(section)?.toggleAttribute('inert', pending === 'editor-remove');
        }
        const test = find('[data-connection-test]');
        if (test) {
            setButtonBusy(test, Boolean(testing));
            if (conflicted || pending) test.disabled = true;
        }
        const provider = find('[data-key-kind]');
        if (provider) provider.disabled = pending === 'editor-save';
        if (key.fresh) container.querySelectorAll('[data-kimi-plan-value]').forEach((plan) => { plan.disabled = pending === 'editor-save'; });
    };
    const fieldInput = (field) => find(`[data-connection-field="${field.rowField}"]`);
    const fieldOf = (name) => card().fields.find((field) => field.rowField === name);
    const qwen = () => preset === QWENCLOUD || isQwenCloudRow(storedRow());  // this key is QwenCloud's: its own checks and words
    // A fixed-address key's preset: a new key's (its link, Provider choice or Plan) or the saved key's own, which never changes.
    const fixedKey = () => (preset && preset !== QWENCLOUD ? preset : fixedKeyPreset(storedRow()));
    const typed = (field) => { const input = fieldInput(field); return field.secret ? input?.value || '' : (input?.value || '').trim(); };
    const changed = (field) => {
        const input = fieldInput(field), applied = input?.dataset.appliedValue ?? '';
        return input?.dataset.forceClear === '1' || typed(field) !== (field.secret ? applied : applied.trim());
    };
    const shownValue = (field, stored) => {
        const value = String((builtin ? settings[field.settingKey] : stored?.[field.rowField]) ?? '');
        return field.options ? optionShown(field, value) : value;
    };
    const say = (line, probe = false) => {
        said = line;
        testLine = probe;
        const result = find('[data-editor-result]');
        setResult(result, line || {});
        markTestCode(result, line?.code || '');
    };
    // A built-in key's write: the flat settings of the fields that travel, as one row of the helper.
    const flatRow = (fields) => ({ id: `accounts:key:${kind}`, keys: fields.map((field) => field.settingKey), page: 'accounts',
        name: card().title, control: { kind: 'custom' }, writer: 'generic', readBack: true, keepDraftOnDecline: true });
    const storedRow = () => (key.name ? connectionRows(settings?.[CONNECTIONS_KEY]).find((row) => row.kind === kind && row.name === key.name) || null : null);
    const keys = () => apiConnections(settings || {});     // the read's keys, so a sentence names a key by its label
    const entry = () => keys().find((item) => item.id === id()) || null;
    const factsIn = (doc) => keyFacts(doc, id());
    const listed = () => factsIn(settings);
    const revisionIn = (doc) => factsIn(doc)?.edit_revision;
    const binding = () => switchRevision || revisionIn(settings);
    function writeFlat(fields, values) {
        const revision = binding();
        if (!revision) return { state: 'refused', message: tx(KEY_UNREAD.text), code: 'settings_unread' };
        const tokens = Object.fromEntries(fields.flatMap(({ settingKey }) => readTokens()[settingKey] ? [[settingKey, readTokens()[settingKey]]] : []));
        return commitSetting(flatRow(fields), fields.length > 1 ? values : values[0],
            { confirmed: true, ifUnchanged: { ...tokens, connection_edit: revision }, ask: ctx.ask, coalesce: false });
    }
    const switchText = (on) => on ? 'Turn off' : 'Turn on';
    const keyLead = (doc, on) => `${usedWords(connectionUsage(doc, doc?._meta?.setup_contract?.modelSlots || []).get(id()))}.${on ? '' : ' It is off: nothing is sent through it.'}`;
    const matchesRead = (row, doc, comparison, revision) => row && JSON.stringify(row) === comparison && (!revision || revisionIn(doc) === revision);
    const legacy = builtin && kind === 'openai' && { ...rowById('OPENAI_BASE_URL') };
    const shown = () => !gone && (ctx.onScreen?.(path) ?? true);

    function draw(reset = false) {
        const stored = storedRow();
        asRead = JSON.stringify(stored);
        switchRevision = '';
        const deployment = deploymentOf(settings?._meta);
        if (!find('[data-key-editor]')) {
            container.innerHTML = `<div class="settings-stack" data-key-editor></div>${legacy ? `<section class="ui-card settings-card"><details class="ui-disclosure" data-settings-fold>
                <summary>More: legacy base address</summary><div class="settings-rows">${settingsRow(legacy)}</div></details></section>` : ''}
                <div class="settings-stack" data-key-foot></div>`;
            if (legacy) rows = bindSettingRows(find('[data-settings-fold]'), { rows: [legacy], ask: ctx.ask });
        }
        if (legacy) {
            const fixed = checkerReads(deployment, legacy.id);
            legacy.meta = fixed ? checkerFieldsNote(['Legacy OpenAI Base URL']) : rowById(legacy.id).meta;
            find('[data-settings-fold]').querySelector('[data-setting-control]').readOnly = fixed;
            rows.paint();
        }
        const editor = find('[data-key-editor]'), foot = find('[data-key-foot]');
        if (key.name && !stored) {
            resetSecretReveals(editor);
            editor.innerHTML = '<p class="settings-page-lead">This key is no longer saved.</p>';
            foot.innerHTML = '';
            delete foot.dataset.keyFacts;
            fieldFacts = '';
            return;
        }
        const fixed = !key.fresh && checkerUses(deployment, id());
        switchOn = entry()?.enabled !== false;
        paintFoot(settings);
        const fields = [...card().fields, card().consent].filter(Boolean);
        const signature = JSON.stringify([kind, preset?.choice, preset?.profile, fixed, stored?.profile, stored?.label,
            !builtin && fields.map((field) => stored?.[field.rowField]),
            builtin && fields.map((field) => [settings[field.settingKey], checkerReads(deployment, field.settingKey)]),
            builtin && !entry()?.configured && card().fields.map((field) => field.older && settings[field.older.settingKey])]);
        if (reset || signature !== fieldFacts) {
            fieldFacts = signature;
            drawForm(editor, stored, fixed, deployment);
        }
        paintLead(settings, switchOn);
        paintRefusal(fixed);
        paintServer();
        paintActions();
    }

    function paintRefusal(fixed) {
        const banner = keyRefusalBannerHtml(!key.fresh && listed()?.refusal_episode, fixed);
        if (banner !== refusalBanner) find('[data-key-refusal-host]').innerHTML = refusalBanner = banner;
    }

    function paintFoot(doc) {
        const foot = find('[data-key-foot]'), deployment = deploymentOf(doc?._meta);
        const launched = !builtin && launchBacked(doc?._meta?.connections, id());
        const current = apiConnections(doc).find((item) => item.id === id());
        const canRemove = !launched && (!builtin || (!card().fields.some((field) => checkerReads(deployment, field.settingKey))
            && current?.configured && current.source !== 'environment' && !(kind === 'openai-compatible' && legacyAddressOf(doc))));
        const actions = !key.fresh && !checkerUses(deployment, id());
        const signature = `${actions}:${Boolean(canRemove)}:${launched}`;
        if (foot.dataset.keyFacts === signature) return;
        foot.dataset.keyFacts = signature;
        foot.innerHTML = !actions ? '' : `<div class="ui-action-row settings-foot">
            <button type="button" class="btn btn-default" data-key-toggle></button>
            ${canRemove ? '<button type="button" class="btn btn-danger" data-editor-remove>Remove</button>' : ''}</div>
            ${launched ? `<p class="settings-card-note" data-key-launch>${LAUNCH_KEY_NOTE}</p>` : ''}`;
    }

    function paintLead(doc, on) {
        const button = find('[data-key-toggle]');
        if (button && button.dataset.keyOn !== String(on)) {
            button.dataset.keyOn = String(on);
            button.textContent = switchText(on);
        }
        const node = find('[data-key-lead]');
        if (!node) return;
        const lead = key.fresh ? (fixedKey() ? presetForm(card(), fixedKey()).lead : 'A second key of a provider, under a name of its own. A role or an agent names the key it uses.') : keyLead(doc, on);
        if (node.dataset.keyLead !== lead) {
            node.dataset.keyLead = lead;
            node.textContent = lead;
        }
    }

    function drawForm(editor, stored, fixed, deployment) {
        resetSecretReveals(editor);
        refusalBanner = '';
        const formCard = presetForm(card(), fixedKey());
        const form = connectionFieldsHtml(formCard, builtin ? {} : { uid, name: key.name, label: stored?.label, values: stored || {}, draft: key.fresh }, { choices: true });
        withheld = '';
        const provider = key.fresh && !key.preset ? `<div class="form-field ui-field"><label for="${uid}-kind">Provider</label><select id="${uid}-kind" class="ui-control" data-key-kind>${
            withQwenCloudChoice(PROVIDER_CARDS).flatMap((pair) => (pair[0] === QWENCLOUD.choice ? [pair, [KIMI.choice, KIMI.title], [HOPSCOTCH.choice, HOPSCOTCH.title]] : [pair]))
                .map(([value, title]) => `<option value="${value}"${value === (KIMI_PLANS.includes(preset) ? KIMI.choice : preset?.choice || kind) ? ' selected' : ''}>${escapeHtml(title)}</option>`).join('')}</select></div>` : '';
        editor.innerHTML = `<p class="settings-page-lead" data-key-lead></p>
            <section class="ui-card settings-card accounts-key" data-connection-row data-kind="${kind}"${builtin ? ` data-builtin="1" data-setting-row="accounts:key:${kind}"` : ` data-uid="${uid}" data-name="${escapeHtml(key.name)}"${key.fresh ? ' data-draft="1"' : ''}`}>
                <div class="accounts-key-form">${provider}${form}${connectionConsentHtml(card())}</div>
                <p class="settings-card-note" data-connection-unidentified hidden></p>
                ${!key.fresh && formCard.profile === HOPSCOTCH.profile ? '<p class="settings-card-note" data-connection-cache hidden></p>' : ''}
                <p class="settings-card-note" data-key-fixed${fixed ? '' : ' hidden'}>Set by your organization: its Safety Supervisor sends through this key.</p>
                <p class="settings-card-note" data-connection-fixed-fields hidden></p>
                <div data-key-refusal-host></div>
                <div class="ui-action-row">
                    ${fixed ? '' : '<button type="button" class="btn btn-save" data-editor-save>Save</button>'}
                    ${fixed ? '' : '<button type="button" class="btn btn-default" data-editor-discard hidden>Discard changes</button>'}
                    ${key.fresh && formCard.unsavedTestNote ? '' : '<button type="button" class="btn btn-default" data-connection-test>Test</button>'}
                    <span class="ui-result" data-editor-result role="status" aria-live="polite"></span>
                </div>
                ${key.fresh && formCard.unsavedTestNote ? `<p class="settings-card-note">${formCard.note}</p><p class="settings-card-note" data-key-next>${formCard.unsavedTestNote}</p>`
                    : `<p class="settings-card-note">${qwen() ? QWENCLOUD_TEST_NOTE : formCard.testNote || 'Test sends one short model request. Provider charges may apply.'}</p>
                ${qwen() || formCard.note ? `<p class="settings-card-note" ${qwen() ? 'data-qwencloud-note' : ''}>${qwen() ? QWENCLOUD_NOTE : formCard.note}</p>` : ''}`}
                ${formCard.more || ''}
            </section>`;
        for (const field of card().fields) {
            const input = fieldInput(field);
            if (!input) continue;
            // The fields show what is stored: a secret as its mask, which never travels unless it is replaced.
            input.value = shownValue(field, stored);
            input.dataset.appliedValue = input.value;
            const held = fixed || (fixedKey() && field.rowField === 'base_url') || (builtin && checkerReads(deployment, field.settingKey));
            input[field.options ? 'disabled' : 'readOnly'] = held;
            if (held) input.closest('.form-field')?.querySelector('.secret-clear')?.setAttribute('hidden', '');
        }
        if (preset) [find('[data-connection-label]').value, fieldInput(fieldOf('base_url')).value] = [preset.label, preset.baseUrl];
        const borrowed = builtin && !fixed ? card().fields.filter((field) => checkerReads(deployment, field.settingKey)) : [];
        Object.assign(find('[data-connection-fixed-fields]'), { textContent: checkerFieldsNote(borrowed.map((field) => field.label)), hidden: !borrowed.length });
        if (fixed) container.querySelectorAll('.accounts-key-form input').forEach((input) => { input.readOnly = true; });
        const box = find('[data-connection-consent]');
        if (box) {  // ticked while the stored consent covers the address this key has now
            restoreConsent(box, { stands: !key.fresh && listed()?.unidentified?.admission === 'consent', url: consentUrl() });
            box.disabled = fixed || (builtin && checkerReads(deployment, card().consent.settingKey));
        }
        // A key that is not saved yet starts each choice as the server would seed it (the built-in key of an older
        // setup on the earlier word); a saved one shows what it stores.
        (key.fresh || (builtin && !entry()?.configured) ? seedConnectionChoices : paintConnectionChoices)(container,
            (field) => (builtin ? settings?.[field.older?.settingKey] : ''));
        // A key with one secret has nothing to clear that Remove does not: its field keeps Show alone.
        if (card().fields.filter((field) => field.secret).length < 2) container.querySelectorAll('.secret-clear').forEach((button) => { button.hidden = true; });
        bindSecretInputs(editor);
        if (said) say(said, testLine);
    }

    // The address the consent box speaks of: the base URL as it would be saved, the built-in key's pair as the page holds it.
    const consentUrl = () => (builtin ? compatibleEndpoint(flatDraft()).baseUrl : typed(card().fields.find((field) => field.rowField === 'base_url')).trim());
    // The box as an edit (connection_server_check.js `consentEdit`); null while it stands as read or the kind has none.
    const consentValue = () => (card().consent ? consentEdit(find('[data-connection-consent]'), consentUrl()) : null);
    // The draft's address is not the one the saved key and its facts have: they say nothing of it, and a Test of it is not the key's.
    const moved = () => Boolean(card().consent) && !key.fresh && consentUrl() !== find('[data-connection-consent]')?.dataset.appliedUrl;
    // The box, the note and the Test's word, painted from what is known now; a moved draft offers the box only for what a Test of it found.
    const paintServer = () => {
        paintServerCheck(container, { entry: key.fresh ? null : listed(), outcome: withheld, moved: moved() });
        if (key.fresh || fixedKey() !== HOPSCOTCH) return;
        const latest = factsIn(latestRead || settings), revision = binding();
        paintCacheHints(container, revision && latest?.edit_revision === revision && !card().fields.some(changed) ? latest : null);
    };

    // What this form would send as one row of the list: the stored row under the fields as shown.
    function rowValue(name) {
        const original = storedRow() || {};
        const value = { ...original, kind, name };
        const consent = consentValue();
        if (consent !== null) value[card().consent.rowField] = consent;
        const label = find('[data-connection-label]')?.value.trim() || '';
        if (label || 'label' in original) value.label = label;
        for (const field of card().fields) {
            if (!key.fresh && !changed(field)) continue;
            const text = typed(field);
            if (text || (field.rowField in original && !field.options)) value[field.rowField] = text; else delete value[field.rowField];  // no choice, no word
        }
        // A QwenCloud key is saved with its profile, at its endpoint's one spelling (the server's `canonical_row`).
        if (qwen()) Object.assign(value, { profile: QWENCLOUD.profile, base_url: qwenCloudAddress(value.base_url) || value.base_url });
        if (fixedKey()) value.profile = fixedKey().profile;
        return value;
    }

    // The page's flat draft: the document under the built-in key's fields as typed (the pair its Test would reach).
    function flatDraft() {
        const values = { ...settings };
        if (builtin) for (const field of card().fields) values[field.settingKey] = fieldInput(field)?.value ?? '';
        return values;
    }

    // Only owner-edited fields travel: a saved secret arrives masked, so an untouched field tests the saved value.
    function testRequest() {
        const overrides = {};
        for (const field of card().fields) if (changed(field)) overrides[builtin ? field.settingKey : field.rowField] = typed(field).trim();
        const consent = consentValue();  // Test checks what a save of this form would allow, and saves none of it
        if (consent !== null) overrides[builtin ? card().consent.settingKey : card().consent.rowField] = consent;
        // The profile of the form as shown, saved or not: a Kimi key's Test is checked against its fixed address on the server,
        // so no edit of the stored row can send the key anywhere else. A preset's draft not saved yet is tested as its own.
        if (fixedKey()) overrides.profile = fixedKey().profile;
        else if (preset) overrides.profile = preset.profile;
        const request = builtin ? builtinTestRequest(kind, overrides, flatDraft())
            : { provider_id: kind, connection: key.name || newName(find('[data-connection-label]')?.value), overrides };
        return key.fresh ? { ...request, draft_only: true } : { ...request, connection_edit: binding() };
    }
    // A new key's name, unique in its kind of `list`; a fixed-address key's ends in this draft's `suffix` (`freshSuffix`).
    const newName = (label, list = connectionRows(settings?.[CONNECTIONS_KEY])) => connectionNameFor(label,
        list.filter((row) => row.kind === kind).map((row) => row.name), fixedKey() ? suffix : '');

    async function runTest() {
        const button = find('[data-connection-test]');
        if (button.disabled) return;
        if (!key.fresh && !binding()) { say({ text: 'Not tested. Read Settings again to check the current key.', tone: 'warn' }); return; }
        const lacking = presetProblem();  // nothing is sent while the draft has no key or no QwenCloud region's address
        if (lacking) { lacking.input?.setAttribute('aria-invalid', 'true'); say({ text: `Not tested. ${lacking.message}`, tone: 'danger' }); return; }
        const sent = generation, request = testRequest();
        const choices = fixedKey() === HOPSCOTCH ? connectionTestChoices(latestRead || settings, id()) : '';
        const asSaved = !key.fresh && !card().fields.some(changed) && consentValue() === null;  // no typed key, address or consent
        testing = request;
        setButtonBusy(button, true);
        say({ text: 'Testing…', tone: 'muted' }, true);
        let verdict;
        let answered = null;
        try {
            answered = await test(request);
            verdict = testVerdict(answered);
        } catch (error) {
            verdict = error?.status === 409 && error.body?.code === 'settings_changed_elsewhere'
                ? { text: `Not tested. ${KEY_REREAD}`, tone: 'warn', code: 'settings_changed_elsewhere' }
                : { ...(['settings_unreadable', 'draft_connection_occupied'].includes(error?.body?.code)
                    ? { text: error.body.error, authored: true } : { text: providerTestNetworkErrorStatus(error) }), tone: 'danger', code: '' };
        }
        if (gone || testing !== request) return;
        testing = null;
        setButtonBusy(button, false);
        const current = sent === generation && (key.fresh || binding() === request.connection_edit);
        if (current && verdict.code === 'settings_changed_elsewhere') conflicted = dirty = true;
        paintActions();
        if (!current) return;
        if (conflicted) { say(verdict); return; }
        // The list's head says it short, of the key as saved alone (a draft's verdict stays here); the key's own line carries the server's words.
        // For Hopscotch only a verdict with a model belongs to the key. The other outcomes are advice for this editor.
        const model = fixedKey() === HOPSCOTCH && typeof answered?.model === 'string' ? answered.model.trim() : '';
        const editorOnly = fixedKey() === HOPSCOTCH && !model;
        if (editorOnly && choices !== connectionTestChoices(latestRead || settings, id())) { say(null); return; }
        if (asSaved && !moved()) {
            if (editorOnly) TESTS.delete(id());
            else TESTS.set(id(), { text: verdict.code ? guardChip(verdict.code) : verdict.text, tone: verdict.tone, revision: request.connection_edit, model });
        }
        const refusalBanner = find('[data-connection-refusal]');
        if (refusalBanner && verdict.tone === 'ok') refusalBanner.hidden = true;
        withheld = nextOutcome(answered, withheld);  // what the check withheld for decides the box (connection_server_check.js)
        const hint = qwen() ? qwenCloudTestHint(answered) : '';
        // A profiled key's line adds the model the server says it asked (the head chip above stays the short verdict).
        say(hint ? { ...verdict, text: `${verdict.text}. ${hint}` } : fixedKey() && answered ? { ...verdict, text: providerTestStatusText(answered) } : verdict,
            editorOnly ? 'editor' : true);
        paintServer();
    }

    /** What a QwenCloud or Kimi draft lacks before a Save or Test sends anything (its preset's `…DraftProblem`), as `{ input, message }`; null. */
    function presetProblem() {
        if (!fixedKey() && !qwen()) return null;
        const [address, secret] = [fieldOf('base_url'), fieldOf('api_key')];
        const said = fixedKey() ? presetLacks(fixedKey(), typed(address), typed(secret)) : qwenCloudDraftProblem({ profile: true, before: (fieldInput(address)?.dataset.appliedValue ?? '').trim(),
            after: typed(address), apiKey: typed(secret), kept: !key.fresh && Boolean(fieldInput(secret)?.dataset.appliedValue) && !changed(secret) });
        return said ? { input: fieldInput(fieldOf(said.field)), message: said.message } : null;
    }

    /** What a save would refuse here, as `{ input, message }` (`text`: the whole line, where it names a key); null when it may go. */
    function refusal() {
        const label = find('[data-connection-label]');
        if (key.fresh && !label.value.trim()) return { input: label, message: `${card().title}: name the new key.` };
        const lacking = presetProblem();  // QwenCloud's own checks (qwencloud_preset.js)
        if (lacking) return lacking;
        const mask = card().fields.find((field) => field.secret && changed(field) && isKeyMask(field.settingKey, typed(field)));
        if (mask) return { input: fieldInput(mask), message: MASKED };
        for (const field of builtin ? [] : card().fields.filter((item) => item.required)) {
            if (!typed(field).trim()) return { input: fieldInput(field), message: `${card().title}: enter the ${field.label}.` };
        }
        const named = label?.value.trim().toLowerCase();
        const twin = named && connectionRows(settings?.[CONNECTIONS_KEY]).some((row) => row.kind === kind && row.name !== key.name
            && String(row.label || row.name || '').trim().toLowerCase() === named);
        return twin ? { input: label, text: fmt(`Not saved. ${card().title}: two keys are named {name}. Give each its own name.`, { name: label.value.trim() }) } : null;
    }

    function draftInputs() {
        return [...container.querySelectorAll('[data-connection-field], [data-connection-label], [data-connection-consent]')];
    }
    const draftValue = (input) => input.matches('[data-connection-consent]') ? input.checked : [input.value, input.dataset.forceClear].join('\0');

    // Keep the form's policy locks as drawn. The checker can change which flat fields it uses even in one process.
    function sameFlatControls(next) {
        const before = deploymentOf(settings._meta), after = deploymentOf(next._meta);
        return checkerUses(before, id()) === checkerUses(after, id())
            && [...card().fields.map((field) => field.settingKey), card().consent?.settingKey, legacy?.id].filter(Boolean)
                .every((key) => checkerReads(before, key) === checkerReads(after, key));
    }

    const savedRevision = (outcome) => outcome.observed ? null
        : builtin ? outcome.connectionEdit : typeof outcome.token === 'string' ? outcome.token : outcome.token?.[CONNECTIONS_KEY];
    // A Save can rebase a continuing form only on its own receipt, never on another device's later value.
    function rebase(next, sent, outcome) {
        const token = savedRevision(outcome);
        if (!token || token !== (builtin ? revisionIn(next) : next?._meta?.tokens?.[CONNECTIONS_KEY])) return false;
        if (builtin && !sameFlatControls(next)) return false;
        const box = find('[data-connection-consent]');
        const keepConsent = builtin && box && (sent.url !== consentUrl() || box.checked !== sent.get(box));
        settings = keepRead(next);
        switchRevision = '';
        const stored = storedRow();
        asRead = JSON.stringify(stored);
        const seed = builtin && !entry()?.configured;
        for (const field of card().fields) {
            const input = fieldInput(field);
            if (!input) continue;
            const base = shownValue(field, stored);
            if (draftValue(input) === sent.get(input)) {
                if (input.value !== base) input.value = base;
                delete input.dataset.forceClear;
            }
            input.dataset.appliedValue = base;
            if (builtin && field.choices) {
                delete input.dataset.fresh;
                delete input.dataset.seeded;
            }
        }
        const label = find('[data-connection-label]');
        if (label && draftValue(label) === sent.get(label) && label.value !== String(stored?.label || '')) label.value = stored?.label || '';
        if (box && (builtin || (sent.url === consentUrl() && box.checked === sent.get(box)))) {
            const checked = box.checked;
            restoreConsent(box, { stands: listed()?.unidentified?.admission === 'consent', url: builtin ? compatibleEndpoint(settings).baseUrl : sent.url });
            if (keepConsent) box.checked = checked;
        }
        if (builtin) {
            switchOn = entry()?.enabled !== false;
            paintFoot(settings);
            paintLead(settings, switchOn);
            paintRefusal(checkerUses(deploymentOf(settings._meta), id()));
        }
        resetSecretReveals(container);
        if (seed) seedConnectionChoices(container, (field) => settings[field.older?.settingKey]);
        else paintConnectionChoices(container);
        paintServer();
        return true;
    }

    // Retire the fields that travelled, not edits made while the write was out. A submitted secret is never a new draft.
    function retireAdd(sent) {
        const later = draftInputs().filter((input) => draftValue(input) !== sent.get(input));
        for (const field of card().fields) {
            const input = fieldInput(field);
            if (!later.includes(input)) {
                input.value = field.rowField === 'base_url' && preset ? preset.baseUrl : input.dataset.appliedValue;
                delete input.dataset.forceClear;
            }
        }
        const label = find('[data-connection-label]'), box = find('[data-connection-consent]');
        if (!later.includes(label)) label.value = preset?.label || '';
        if (box && !later.includes(box)) restoreConsent(box, { stands: false, url: consentUrl() });
        resetSecretReveals(container);
        [withheld, suffix] = ['', freshSuffix()];  // the next key added here is another one, with a name of its own
        paintConnectionChoices(container);
        paintServer();
        dirty = later.length > 0;
    }

    async function save() {
        const refused = refusal();
        if (refused) {
            refused.input?.setAttribute('aria-invalid', 'true');
            refused.input?.focus?.();
            say({ text: refused.text || `Not saved. ${refused.message}`, tone: 'danger' });
            return;
        }
        const pressed = generation, sent = new Map(draftInputs().map((input) => [input, draftValue(input)]));
        const label = find('[data-connection-label]')?.value.trim();
        const comparison = asRead, revision = binding(), pressedKind = kind, switched = switchRevision;
        if (card().consent) sent.url = consentUrl();
        let outcome;
        let name = key.name;
        if (builtin) {
            // A choice the form only proposed (a key not saved yet, no option pressed) is stored with the key, never alone.
            const edits = card().fields.filter(changed);
            const fields = edits.some((field) => fieldInput(field).dataset.seeded !== '1') ? edits : [];
            const values = fields.map((field) => (fieldInput(field).dataset.forceClear === '1' ? '' : typed(field)));
            const consent = consentValue();
            if (consent !== null) { fields.push(card().consent); values.push(consent); }
            outcome = !fields.length ? { state: 'unchanged' } : await writeFlat(fields, values);
        } else {
            const wanted = rowValue(name);
            outcome = !key.fresh && JSON.stringify(wanted) === comparison ? { state: 'unchanged' } : await writeKeyList((list, fresh) => {
                const at = list.findIndex((row) => row.kind === pressedKind && row.name === key.name);
                if (key.fresh) {
                    name = newName(wanted.label, list);
                    return [...list, { ...wanted, name }];
                }
                // A masked row can look the same after a credential rotation. Its observed binding must still stand.
                const ownSwitch = switched && switched === revisionIn(fresh);
                if (at < 0 || !revision || (!ownSwitch && !matchesRead(list[at], fresh, comparison, revision))) return null;
                return list.map((row, i) => {
                    if (i !== at) return row;
                    if (!ownSwitch) return wanted;
                    const next = { ...wanted, enabled: row.enabled };
                    if (!Object.hasOwn(row, 'enabled')) delete next.enabled;
                    return next;
                });
            }, { ask: ctx.ask });
        }
        if (gone) return;
        if (landed(outcome) && key.fresh) {
            const note = fmt('Added {provider} · {name}.', { provider: cardOf(pressedKind).title, name: label });
            retireAdd(sent);
            if (!dirty && shown()) {
                pending = '';  // the section must see a clean page when navigation closes it
                left(note, keyId(pressedKind, name), referencesLine(outcome, keys()).text || '');
            } else say(dirty ? { text: fmt('{note} The new draft is not saved.', { note }), tone: 'warn' } : { text: note, tone: 'ok' });
            return;
        }
        if (outcome.state === 'changed_elsewhere' || (key.fresh && outcome.state === 'unknown') || (builtin && outcome.code === 'settings_unread')) {
            conflicted = dirty = true;
            say(outcome.state === 'unknown' ? editorLine(outcome, 'Saved', keys())
                : outcome.code === 'settings_unread' ? { text: 'Not saved. Discard changes to check the current key.', tone: 'warn' } : KEY_CONFLICT);
            return;
        }
        // A rename can land beside a refused key. Rebase on our own receipt, keeping that input as a continuing edit.
        const partial = outcome.masks && savedRevision(outcome);
        if (partial) for (const field of card().fields) {
            if (field.secret && outcome.masks.some((path) => builtin ? path === field.settingKey : path.endsWith(`].${field.rowField}`))) {
                sent.delete(fieldInput(field));
            }
        }
        // A pin can change the connection revision without an effective-value change receipt.
        const wrote = partial || landed(outcome) || (builtin && outcome.state === 'unchanged' && outcome.connectionEdit);
        const next = wrote ? await readCurrent() : null;
        if (gone) return;
        const stillTyping = generation !== pressed;
        const savedLine = () => say(sinceWords(outcome, generation !== pressed, editorLine(outcome, 'Saved', keys())));
        if (!partial && !stillTyping && (next || (!wrote && outcome.state === 'unchanged'))) adopt(next || settings, true);
        else if (wrote) {
            if (rebase(next, sent, outcome)) { dirty = true; savedLine(); return; }
            for (const field of card().fields.filter((item) => item.secret)) {
                const input = fieldInput(field);
                if (sent.get(input) === draftValue(input)) {
                    input.value = '';
                    sent.set(input, draftValue(input));
                } else sent.delete(input); // a late read never needs the submitted secret bytes
            }
            resetSecretReveals(container);
            // A missing read may still arrive. An observed mismatch cannot be repaired by a later equal-looking read.
            if (!next && savedRevision(outcome)) awaitingSaveRead = (doc) => {
                if (!rebase(doc, sent, outcome)) return;
                conflicted = false;
                if (!partial && generation === pressed) adopt(doc, true);
                savedLine();
                paintActions();
            };
            conflicted = dirty = true;
            say(partial ? KEY_CONFLICT : { text: 'Saved. Check the current key before saving again. Discard changes to read it.', tone: 'warn' });
            return;
        }
        savedLine();
    }

    async function toggle() {
        const enabled = !switchOn, pressed = generation, revision = binding();
        const outcome = await setKeyEnabled({ kind, name: key.name }, enabled, { ask: ctx.ask, revision, editor: true });
        if (gone) return;
        const saved = landed(outcome);
        // The switch touched only Enabled and compared the form's binding under the write lock. Only its receipt
        // may advance the draft's binding, even if the read-back fails or finds a later credential rotation.
        if (saved && !outcome.observed && outcome.connectionEdit) switchRevision = outcome.connectionEdit;
        const next = await readCurrent();
        if (gone) return;
        if (next && !dirty && pressed === generation) adopt(next);
        else {
            const readEntry = next && apiConnections(next).find((item) => item.id === id());
            switchOn = readEntry?.enabled ?? (saved ? enabled : switchOn);
            paintLead(next || settings, switchOn);
        }
        const references = referencesLine(outcome, next ? apiConnections(next) : keys());
        // Turning a key on/off is separate from the form's Save: a prior refusal still explains the draft.
        const line = outcome.state === 'saved' ? references : outcome.state === 'changed_elsewhere'
            ? { text: `The key was not switched. Its settings no longer matched the last read.${next ? '' : ' Its current state could not be read.'}`, tone: 'warn' } : editorLine(outcome, 'Saved', keys());
        if (conflicted) {
            if (line.text && said?.text) say({ ...line, text: fmt('{said} {line}', { said: { own: said.text }, line: { own: line.text } }) });
        } else if (line.text || !dirty) say(line);
    }

    async function remove() {
        const title = key.name ? keyTitle(path) : tx(keyTitle(path)), comparison = asRead, revision = binding(), pressed = generation;
        const ask = (words) => (ctx.ask || openConfirmDialog)({ ...words, signal: lifetime.signal });
        if (!(await CONFIRMS.removeEntry({ name: title }, null, null, ask)) || !shown() || generation !== pressed) return;
        let outcome;
        let held = null;  // the fresh read says the launch holds this key
        if (builtin) {
            // The built-in key stays where it is typed: Remove clears what makes it usable — and the stored consent
            // with it, so a recreated key never inherits a grant nobody shows; a checker-read consent stays out.
            const fields = [...card().fields.filter((field) => field.secret || field.credential),
                ...(card().consent && !checkerReads(deploymentOf(settings?._meta), card().consent.settingKey) ? [card().consent] : [])];
            outcome = await writeFlat(fields, fields.map(() => ''));
        } else {
            // The fresh read decides, not the form drawn earlier: a key the launch holds would come back from the launch value.
            outcome = await writeKeyList((list, fresh) => {
                if (launchBacked(fresh?._meta?.connections, id())) { held = fresh; return null; }
                const row = list.find((item) => item.kind === kind && item.name === key.name);
                const ownSwitch = switchRevision && switchRevision === revisionIn(fresh);
                return row && (ownSwitch || matchesRead(row, fresh, comparison, revision))
                    ? list.filter((row) => !(row.kind === kind && row.name === key.name)) : null;
            }, { ask: ctx.ask });
        }
        if (gone) return;
        if (held) {
            pending = '';
            if (!dirty) adopt(held);
            else {
                const remove = find('[data-editor-remove]');
                const focused = container.ownerDocument?.activeElement === remove;
                paintFoot(held);
                paintLead(held, switchOn);
                if (focused && shown()) find('[data-key-toggle]')?.focus({ preventScroll: true });
            }
            say({ text: `Not removed. ${LAUNCH_KEY_NOTE}`, tone: 'warn' });
            return;
        }
        if (landed(outcome)) {
            TESTS.delete(id());
            dirty = conflicted = false;
            resetSecretReveals(container);
            if (shown()) {
                pending = '';
                left(fmt('Removed {name}.', { name: title }), '', referencesLine(outcome, keys()).text || '');
            } else container.textContent = 'This key is no longer saved.';
            return;
        }
        const changed = outcome.state === 'changed_elsewhere';
        const fresh = changed ? await readCurrent() : null;
        if (gone) return;
        if (changed && dirty) conflicted = true;
        if (fresh && !dirty) adopt(fresh);
        say(changed ? { text: dirty ? `Not removed. ${KEY_REREAD}`
            : 'Not removed. The key’s settings could not be verified.', tone: 'warn' } : editorLine(outcome, 'Saved', keys()));
    }

    const readCurrent = async () => {
        const before = latestRead;
        let next = null;
        try {
            next = await read({ acceptedOnly: true });
        } catch { /* another concurrent read can still have landed */ }
        return latestRead !== before ? latestRead : next;
    };
    function retireKeyObservations(next, before) {
        if (testLine === 'editor' && connectionTestChoices(next, id()) !== connectionTestChoices(before, id())) say(null);
        if (key.fresh || !before || revisionIn(next) === revisionIn(before)) return;
        if (TESTS.get(id())?.revision !== revisionIn(next)) TESTS.delete(id());
        testing = null;
        if (testLine) say(null);
        resetSecretReveals(container);
        withheld = '';
    }
    function adopt(next, reset = false) {
        if (!next || gone) return;
        const at = container.ownerDocument?.activeElement;
        const action = at && container.contains(at) && ['editor-save', 'editor-discard', 'connection-test', 'key-toggle', 'editor-remove']
            .find((name) => at.hasAttribute(`data-${name}`));
        paintedRead = next;
        settings = keepRead(next); // the common writer patches its cached document in place
        adoptConnectionLabels(settings?._meta?.connections);
        if (reset) dirty = conflicted = false;
        draw(reset);
        if (!shown() || !at || (container.contains(at) && !at.hidden && !at.hasAttribute('hidden'))) return;
        const doc = container.ownerDocument;
        if (doc.activeElement !== at && doc.activeElement !== doc.body) return;
        const target = action ? find(`[data-${action}]`) : at.id && doc.getElementById(at.id);
        if (target && !target.hidden && !target.disabled) target.focus({ preventScroll: true });
        else if (action) [...container.querySelectorAll('[data-key-toggle], [data-editor-save]')]
            .find((button) => !button.disabled)?.focus({ preventScroll: true });
    }
    function refreshClean(next) {
        if (!next || gone || dirty || pending) return false;
        if (paintedRead !== next) adopt(next);
        if (said === STALE_DISCARD || said === KEY_LAST_READ) say(null);
        return true;
    }
    const stopFollowing = onSettingsRead((next) => {
        retireKeyObservations(next, latestRead || settings);
        latestRead = keepRead(next);
        const resume = awaitingSaveRead;
        awaitingSaveRead = null;
        resume?.(latestRead);
        if (!settings || shown()) refreshClean(latestRead);
        if (dirty || pending) { paintActions(); paintServer(); }
    });
    async function reload() {
        const pressed = generation, next = await readCurrent();
        return pressed === generation && refreshClean(next);
    }

    // An edit ends what the last Test said: the verdict was about the draft it tested.
    const edited = () => {
        generation += 1;
        dirty = true;
        TESTS.delete(id());
        paintActions();
        if (!conflicted && said !== STALE_DISCARD && said !== KEY_LAST_READ) say(null);
    };
    const onClick = (event) => {
        const hit = (selector) => event.target?.closest?.(selector);
        const run = (action, work) => {
            awaitingSaveRead = null;
            pending = action;
            generation += 1;
            paintActions();
            void work().finally(() => { pending = ''; if (!gone) paintActions(); });
        };
        if (pending === 'editor-remove') return;
        // A new Kimi key's Plan: the form becomes that plan's (address, name, key field, notes); what was typed, its reveal
        // and a Test in flight stay with the plan left, whose answer no longer lands here.
        const plan = kimiPlan(hit('[data-kimi-plan-value]')?.dataset.kimiPlanValue);
        if (plan) {
            if (key.fresh && pending !== 'editor-save' && plan !== fixedKey()) { [preset, testing] = [plan, null]; draw(true); edited(); find(`[data-kimi-plan-value="${plan.profile}"]`)?.focus?.(); }
            return;
        }
        const option = hit('[data-connection-choice-value]');
        if (option) { if (pressConnectionChoice(option)) edited(); }
        else if (hit('[data-connection-test]')) void runTest();
        else if (pending) return;
        else if (hit('[data-editor-save]')) {
            if (!conflicted) run('editor-save', save);
        } else if (hit('[data-editor-discard]')) {
            awaitingSaveRead = null;
            const pressed = ++generation;
            if (key.fresh) { kind = key.kind || PROVIDER_CARDS[0].kind; preset = key.preset || null; }
            say(null); adopt(settings, true);
            void reload().then((now) => { if (!now && !gone && pressed === generation) say(STALE_DISCARD); });
        } else if (hit('[data-key-toggle]')) run('key-toggle', toggle);
        else if (hit('[data-editor-remove]')) run('editor-remove', remove);
    };
    const onInput = (event) => {
        if (!event.target?.closest?.('.accounts-key-form')) return;
        event.target.removeAttribute?.('aria-invalid');
        // A consent was given for an address: the box stands for the one shown, and what a Test found at the last one is gone.
        const box = find('[data-connection-consent]');
        if (box && event.target.dataset?.connectionField === 'base_url') { retargetConsent(box, consentUrl()); withheld = ''; }
        edited();
        if (box) paintServer();
    };
    const onChange = (event) => {
        if (pending || !event.target?.matches?.('[data-key-kind]')) return;
        preset = event.target.value === QWENCLOUD.choice ? QWENCLOUD : event.target.value === KIMI.choice ? kimiPlan(KIMI.profile) : event.target.value === HOPSCOTCH.choice ? HOPSCOTCH : null;
        kind = preset?.kind || event.target.value;
        draw();
        edited();
        find('[data-key-kind]')?.focus?.();
    };
    container.addEventListener('click', onClick);
    container.addEventListener('input', onInput);
    container.addEventListener('change', onChange);
    let shownOnce = false;
    const onShown = (event) => {
        if (event.detail?.path !== path) return;
        if (shownOnce && !pending && (!dirty || awaitingSaveRead)) void reload();
        shownOnce = true;
    };
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    container.innerHTML = '<p class="settings-page-lead">Reading the key…</p>';
    const ready = reload().then(() => {
        if (gone || settings) return;
        // Only opening may fall back. A Save, Test or Discard cannot use an old read to confirm its result.
        if (refreshClean(settingsReadSnapshot())) say(KEY_LAST_READ);
        else container.querySelector('.settings-page-lead').textContent = 'Could not read the key. Reopen this page to try again.';
    });
    return { ready, unsaved: () => dirty || Boolean(pending), unmount() {
        gone = true;
        stopFollowing();
        lifetime.abort();
        rows?.dispose();
        resetSecretReveals(container);
        container.removeEventListener('click', onClick);
        container.removeEventListener('input', onInput);
        container.removeEventListener('change', onChange);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
    } };
}
