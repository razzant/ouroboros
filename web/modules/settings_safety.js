// The Safety Supervisor in Settings. Permissions and checks, "Who watches its actions": the two levels are rows that
// save themselves (settings_rows.js; settings_controls.js writes them through the owner endpoint and asks before a
// level is lowered); this module says the facts beside them: which model checks, who re-checks, what a managed
// deployment closes, and how many checks were let through. Your rules is its own page: one text with its own Save,
// written by the row helper through the owner endpoint (its writer `safetyRules`) and read again by Ouroboros and the
// Supervisor from the next task or turn.
import { APP_SETTINGS_ORIGIN, apiClient } from './api_client.js';
import { parseRoster, recheckFromSettings, saveCheckerSettings } from './consciousness_api.js';
import { API_PROVIDER_LABELS } from './harness_presentation.js';
import { API_PROVIDER_ORDER, FAST_RESET_NOTE, PROCESSING_CHOICES, composeModelSource, compoundSessionEffort, moveDraftFast, optionsOf, parseModelSource, processingSelectHtml, subscriptionDraftBinding } from './route_editor_primitives.js';
import { CONNECTION_CONDITION, modelCatalog } from './model_catalog_store.js';
import { fastConfirmed, fastConnectionGuard, fastWarning } from './model_role_values.js';
import { canChooseTier, routeTiers, tierChoices } from './processing_choice.js';
import { commitSetting, outcomeLine, paintWithRow, settingsReadMessage, settingsSnapshot } from './settings_controls.js';
import { deploymentOf, safetyExitsNote } from './settings_policy.js';
import { fmt } from './i18n.js';
import { rowById } from './settings_rows.js';
import { setResult } from './ui_primitives.js';

export const SAFETY_RULES_KEY = 'OUROBOROS_SAFETY_OWNER_RULES';
export const SAFETY_MODEL_KEY = 'OUROBOROS_MODEL_SAFETY';
export const SAFETY_RECHECK_MODEL_KEY = 'OUROBOROS_MODEL_SAFETY_RECHECK';
export const SAFETY_RECHECK_ACCOUNT_KEY = 'OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT';
export const SAFETY_RECHECK_PROCESSING_KEY = 'OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING';

const modelName = (value) => parseModelSource(value).model || String(value || '');

const isChecked = (value) => value === true || String(value ?? '').trim().toLowerCase() === 'true' || String(value ?? '').trim() === '1';

/** The effective primary Safety Supervisor model across the full inheritance chain (own -> Light -> Main). */
export function effectiveSupervisorWords(settings = {}) {
    const own = String(settings?.[SAFETY_MODEL_KEY] ?? '').trim();
    if (own) return modelName(own);
    const light = String(settings?.OUROBOROS_MODEL_LIGHT ?? '').trim();
    const localLight = isChecked(settings?.USE_LOCAL_LIGHT);
    const localMain = isChecked(settings?.USE_LOCAL_MAIN);
    const main = String(settings?.OUROBOROS_MODEL ?? '').trim();
    if (light) return fmt(localLight ? 'Uses Light: {model} (local)' : 'Uses Light: {model}', { model: modelName(light) });
    if (main) return fmt(localLight || localMain ? 'Uses Main (via Light): {model} (local)' : 'Uses Main (via Light): {model}', { model: modelName(main) });
    return 'The Light model';
}

function legacyAgentRow(rowId, settings = {}) {
    const id = String(rowId || '').trim();
    if (!id) return null;
    return parseRoster(settings?.OUROBOROS_SUBAGENTS)?.items.find((item) => String(item?.subagent_id || '').trim() === id) || null;
}

function legacyRowFastState(rowId, row, settings = {}) {
    const id = String(rowId || '').trim();
    const metaState = id ? settings?._meta?.available_subagents?.fast?.[id] : undefined;
    if (metaState === 'active' || metaState === 'held' || metaState === 'unbound') return metaState;
    return String(row?.processing_preference || '').trim() === 'fast' ? 'unbound' : '';
}

/** An Agents row by the handle the roster shows (its route's model), else its stored id. */
export function agentRowHandle(rowId, settings = {}, row = legacyAgentRow(rowId, settings)) {
    return row?.route?.target_id ? modelName(row.route.target_id) : rowId;
}

// The second check's More (settings_controls.js draws a door row's More under its press): blind second opinion on flags.
const SECOND_CHECK_MORE = 'Runs blind on the same masked call only when the Safety Supervisor flags an action '
    + '(zero cost on SAFE calls), and replaces the first verdict.';

/** Who re-checks a flagged action: the dedicated Safety recheck setting first, else any legacy Agents mark. */
export function secondCheckWords(recheck, settings = {}) {
    const dedicated = String(settings?.[SAFETY_RECHECK_MODEL_KEY] ?? '').trim();
    if (dedicated) {
        const account = String(settings?.[SAFETY_RECHECK_ACCOUNT_KEY] ?? '').trim();
        const tier = String(settings?.[SAFETY_RECHECK_PROCESSING_KEY] ?? '').trim();
        return fmt(['{model}', account && 'account {account}',
            tier === 'fast' && settings._meta?.role_fast_withheld?.includes('safety_recheck') ? 'Fast · inactive' : tier].filter(Boolean).join(' · '), { model: modelName(dedicated), account });
    }
    if (!recheck?.rowId) return 'Off';
    if (recheck.offReason === 'row_disabled') return 'Off: the legacy marked agent is disabled';
    if (recheck.offReason === 'delegation_off') return 'Off: Delegation is off in Agents';
    if (recheck.offReason === 'remote_engine') return 'Off: the legacy marked agent runs on a remote engine';
    if (recheck.offReason === 'placement_unreadable') return 'Off: engine placement map is unreadable';
    const row = legacyAgentRow(recheck.rowId, settings);
    const agent = agentRowHandle(recheck.rowId, settings, row);
    const fastState = legacyRowFastState(recheck.rowId, row, settings);
    if (fastState === 'active') return fmt('{agent} · Fast (from Agents)', { agent });
    if (fastState) return fmt('{agent} · Fast · inactive (from Agents)', { agent });
    return fmt('{agent} (from Agents)', { agent });
}

/**
 * The facts beside the two levels, from one settings document: `supervisor` (the effective model that checks),
 * `secondCheck` and the paragraph behind its More (`secondCheckMore`), and a managed deployment's part.
 */
export function safetyFacts(settings = {}) {
    const deployment = deploymentOf(settings?._meta);
    if (deployment?.checker) {
        return { fixed: true, supervisor: fmt('{model} · Set by your organization', { model: modelName(deployment.checker.model) }),
            secondCheck: 'None. Your organization’s Supervisor decides alone.', secondCheckMore: '',
            exits: safetyExitsNote(deployment), organizationRules: Boolean(deployment.organization_rules) };
    }
    const recheck = recheckFromSettings(settings);
    return { fixed: false, supervisor: effectiveSupervisorWords(settings), secondCheck: secondCheckWords(recheck, settings),
        secondCheckMore: SECOND_CHECK_MORE,
        exits: safetyExitsNote(deployment), organizationRules: Boolean(deployment?.organization_rules) };
}

const SKIP_TAIL = 2000;

/** Waved-through checks among the inspected recent events (the audit of a level below + Commands) and the checks a
 * spare model answered (``spareWords``), counted within 24 h; a full tail younger than a day says the span it read,
 * never a day it did not inspect. The read is an event tail in the compact view: the page asks for it when it is shown
 * (`ouro:settings-page-shown`). */
export async function refreshSafetySkipCounter(root, { logsTail = apiClient.logsTail, now = Date.now() } = {}) {
    const el = root?.querySelector?.('[data-safety-skips]');
    const spares = root?.querySelector?.('[data-safety-spares]');
    if (!el && !spares) return;
    try {
        const data = await logsTail('events', SKIP_TAIL, 'compact');
        const entries = data?.entries || [];
        const cutoff = now - 24 * 3600 * 1000;
        const times = entries.map((entry) => Date.parse(String(entry?.ts || ''))).filter(Number.isFinite);
        const recent = (type) => entries.filter((entry) => {
            if (String(entry?.type || '') !== type) return false;
            const time = Date.parse(String(entry?.ts || ''));
            return Number.isFinite(time) && time >= cutoff;
        });
        const n = recent('safety_mode_skip').length;
        const oldest = times.length ? Math.min(...times) : null;
        const span = entries.length >= SKIP_TAIL && oldest !== null && oldest > cutoff
            ? `since ${new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', hour12: false }).format(oldest)} (the latest ${SKIP_TAIL.toLocaleString('en-US')} events)`
            : 'in the last 24 h';
        if (el) {
            el.textContent = n > 0
                ? `${n} safety ${n === 1 ? 'check' : 'checks'} let through ${span}.`
                : `No safety checks let through ${span}.`;
        }
        if (spares) spares.textContent = spareWords(recent('safety_route_fallback'), recent('safety_verdict').length, span);
    } catch {
        if (el) el.textContent = '';
        if (spares) spares.textContent = '';
    }
}

/** The checks a spare model answered because the Supervisor's own model gave none (``safety_route_fallback`` events,
 * by the model that answered), the walks no spare answered, and the checks with a recorded verdict in the same span
 * (``safety_verdict`` events; one holds both verdicts when the second check is on): counts of events, never a share
 * (a walk is written before its reply is read). */
export function spareWords(walks, verdicts, span) {
    const checked = `${verdicts} ${verdicts === 1 ? 'check' : 'checks'} with a recorded verdict in the same span.`;
    if (!walks.length) return `No safety check went to a spare model ${span}. ${checked}`;
    const byModel = new Map();
    for (const walk of walks) {
        const model = walk?.answered?.model;
        if (model) byModel.set(modelName(model), (byModel.get(modelName(model)) || 0) + 1);
    }
    const answered = [...byModel.values()].reduce((sum, count) => sum + count, 0);
    const missed = walks.length - answered;
    const unanswered = missed === 1 ? 'check went to the spare models' : 'checks went to the spare models';
    if (!answered) return `${missed} ${unanswered} ${span} and got no answer. ${checked}`;
    // A line that names models is one phrase: its names, counts and span are values.
    return fmt([`{answered} safety ${answered === 1 ? 'check was' : 'checks were'} answered by a spare model {span}, because the Supervisor's own model gave no answer: {models}.`,
        missed ? `{missed} ${unanswered} and got no answer.` : '', '{checked}'].filter(Boolean).join(' '),
    { answered, span: { own: span }, models: [...byModel].map(([name, count]) => `${name} ×${count}`).join(', '), missed, checked: { own: checked } });
}

const RULES_SAVED = 'Saved · applies from the next task or turn';
const NOT_SAVED = { text: 'Not saved yet', tone: 'warn' };
let unsavedRules = null;  // text typed and not saved survives leaving the page, in this window
// A reload of the window would lose it, whichever page is open then: the browser asks first.
const askBeforeUnload = (event) => {
    if (unsavedRules === null) return;
    event.preventDefault();
    event.returnValue = '';
};

/** What Save says: the page's own sentence once saved, else the row helper's words (a refusal, an unknown outcome,
 *  a failed after-step); `{ text, tone, details }`. */
export function rulesSaveWords(outcome, row = rowById(SAFETY_RULES_KEY)) {
    if (outcome?.state === 'saved' || outcome?.state === 'unchanged') {
        return { text: outcome.message ? fmt('{line}. {message}', { line: { own: RULES_SAVED }, message: outcome.message }) : RULES_SAVED, tone: outcome.message ? 'warn' : 'ok', details: '' };
    }
    const line = outcomeLine(row, outcome);
    return { text: line?.text || 'Not saved.', tone: line?.tone || 'danger', details: line?.details || '' };
}

/** Your rules, as a page: the text, Save and its result. `mount(container, { ctx })` of settings_pages.js. */
export function mountRulesPage(container, { ctx, save = commitSetting } = {}) {
    const row = rowById(SAFETY_RULES_KEY);
    container.innerHTML = `<section class="ui-card settings-card" data-setting-row="${SAFETY_RULES_KEY}">
            <p class="settings-card-lead">Standing rules in your own words. Ouroboros reads them every time; the Safety Supervisor reads them when it checks an action.</p>
            <textarea id="settings-rules" class="ui-control settings-rules-text" rows="10" spellcheck="false" aria-label="Your rules"
                aria-describedby="settings-rules-note settings-rules-result" data-setting-control></textarea>
            <div class="ui-action-row">
                <button type="button" class="btn btn-save" data-editor-save>Save</button>
                <span class="ui-result" id="settings-rules-result" data-editor-result role="status" aria-live="polite"></span>
            </div>
            <p class="settings-card-note" id="settings-rules-note">Running work keeps the text it started with. Rules for one chat or channel live with that place, in Circles.</p>
            <p class="settings-card-note" data-rules-organization hidden>Your organization’s rules apply too; its administrator sets them.</p>
        </section>`;
    const field = container.querySelector('#settings-rules');
    const button = container.querySelector('[data-editor-save]');
    const result = container.querySelector('[data-editor-result]');
    let stored = null;  // the saved text as last read; null until a read answers
    let gone = false;
    let locked = false;
    const say = (words) => setResult(result, words || {});
    const unsaved = () => (unsavedRules === null ? null : NOT_SAVED);
    // Until a read answers the text is no value: not operable, and it says it is being read or could not be.
    const lock = () => {
        const words = stored === null ? settingsReadMessage() : '';
        if (!words && !locked) return;
        locked = Boolean(words);
        field.disabled = button.disabled = locked;
        say(locked ? { text: words } : unsaved());
    };
    const adopt = (settings) => {
        stored = String(settings?.[SAFETY_RULES_KEY] ?? '');
        container.querySelector('[data-rules-organization]').hidden = !deploymentOf(settings?._meta)?.organization_rules;
        if (unsavedRules === null && field.value !== stored) field.value = stored;
    };
    // Until a read answers, the text follows every read: one that lands is adopted, the others say what they found.
    const follow = () => { if (stored === null && settingsSnapshot()) adopt(settingsSnapshot()); lock(); };
    if (unsavedRules !== null) {
        field.value = unsavedRules;
        say(unsaved());
    }
    follow();  // the last read at once, else it says it is reading; this page's own read follows
    const offRead = paintWithRow(SAFETY_RULES_KEY, follow);
    async function read() {
        let settings;
        try { settings = await ctx.readSettings(); } catch { settings = settingsSnapshot(); }  // failed: the last read, if any
        if (gone) return;
        if (settings) adopt(settings);
        lock();
    }
    const onInput = () => {
        unsavedRules = stored !== null && field.value === stored ? null : field.value;
        say(null);  // an edit starts a new subject: the last result goes
    };
    const onSave = async () => {
        if (button.disabled) return;
        const text = field.value;
        button.disabled = true;
        button.setAttribute('aria-busy', 'true');
        const outcome = await save(row, text);
        const landed = outcome.state === 'saved' || outcome.state === 'saved_then_failed' || outcome.state === 'unchanged';
        if (landed) {
            stored = text;
            const now = gone ? unsavedRules : field.value;  // what was typed since, here or on the page opened anew, stays unsaved
            unsavedRules = now === text ? null : now;
        }
        if (gone) return;
        button.disabled = false;
        button.removeAttribute('aria-busy');
        // A refusal leaves the text in the field: nothing here rewrites it.
        say(rulesSaveWords(outcome, row));
    };
    const onShown = (event) => { if (event.detail?.path === 'rules') void read(); };
    field.addEventListener('input', onInput);
    button.addEventListener('click', onSave);
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onShown);
    globalThis.window?.addEventListener?.('beforeunload', askBeforeUnload);  // the same one each time, and it stays: the text does
    void read();
    return { unmount() {
        gone = true;
        offRead();
        field.removeEventListener('input', onInput);
        button.removeEventListener('click', onSave);
        globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onShown);
    } };
}

/** Forget the unsaved text (a test). */
export function forgetUnsavedRules() { unsavedRules = null; }

const SECOND_CHECK_SOURCES = [
    ...API_PROVIDER_ORDER.map((id) => ({ value: id, label: API_PROVIDER_LABELS[id] || id })),
    { value: 'subscription:claude', label: 'Claude Code (subscription)' },
    { value: 'subscription:codex', label: 'Codex (subscription)' },
    { value: 'subscription:cursor', label: 'Cursor (subscription)' },
    { value: 'subscription:gemini', label: 'Gemini / Antigravity (subscription)' },
    { value: 'local', label: 'Local model' },
];

function splitSecondCheckRoute(rawValue) {
    const raw = String(rawValue || '').trim();
    if (!raw) return { source: 'openrouter', model: '' };
    if (raw.endsWith(' (local)')) return { source: 'local', model: raw.slice(0, -' (local)'.length).trim() };
    const parsed = parseModelSource(raw);
    if (parsed.source.startsWith('subscription:')) return { source: parsed.source, model: parsed.model };
    if (parsed.source && !parsed.source.startsWith('remote:')) return { source: parsed.source, model: parsed.model };
    return { source: 'openrouter', model: raw };
}

function buildSecondCheckRoute(source, modelInput, anchor = '') {
    const value = String(modelInput || '').trim();
    if (!value) return '';
    if (source === 'local') return value.endsWith(' (local)') ? value : `${value} (local)`;
    return composeModelSource(source, value, anchor);
}

/** Dedicated Second check page (`permissions/second-check`): one optional blind model route, Off by default,
 *  saved via POST /api/owner/safety-model with app origin and optimistic read tokens (atomically clears any legacy
 *  Agents mark). */
export function mountSecondCheckPage(container, { ctx, save = saveCheckerSettings, catalog = modelCatalog } = {}) {
    const sourceOptions = SECOND_CHECK_SOURCES.map(({ value, label }) => `<option value="${value}">${label}</option>`).join('');
    container.innerHTML = `<section class="ui-card settings-card" data-setting-row="${SAFETY_RECHECK_MODEL_KEY}">
            <p class="settings-card-lead">A second model checks only actions flagged by the Safety Supervisor, without seeing the first verdict. Its verdict replaces the first; both stay recorded. Saving here requests High effort unless the model name sets the level.</p>
            <p class="settings-card-note" data-recheck-legacy hidden></p>
            <p class="settings-card-note" data-recheck-fixed hidden>Managed by your organization: its Safety Supervisor decides alone.</p>
            <label class="ui-field"><span>Source</span>
                <select id="settings-safety-recheck-source" class="ui-control" data-recheck-source disabled>${sourceOptions}</select>
            </label>
            <label class="ui-field"><span>Model</span>
                <input id="settings-safety-recheck-model" type="text" class="ui-control" spellcheck="false" disabled
                    placeholder="Off (empty disables second check)" data-recheck-model />
                <span class="ui-field-help">Pick the provider, subscription harness, or local lane and enter its model ID (or paste a full route). Runs on this computer’s engine or an API key, without tools.</span>
            </label>
            <label class="ui-field"><span>Account (optional)</span>
                <input id="settings-safety-recheck-account" type="text" class="ui-control" spellcheck="false" disabled
                    placeholder="Auto" data-recheck-account />
            </label>
            <label class="ui-field"><span>Processing</span>
                ${processingSelectHtml('id="settings-safety-recheck-processing" data-recheck-processing disabled', '', { inheritedLabel: 'Default' })}
                <span class="ui-field-help" role="status" data-fast-reset hidden>${FAST_RESET_NOTE}</span>
            </label>
            <div class="ui-action-row">
                <button type="button" class="btn btn-save" data-editor-save disabled>Save</button>
                <button type="button" class="btn btn-default" data-editor-discard hidden>Discard changes</button>
                <button type="button" class="btn btn-default" data-recheck-off hidden disabled>Turn off</button>
                <span class="ui-result" data-editor-result role="status" aria-live="polite"></span>
            </div>
            <p class="settings-card-note">Applies from the next task; running tasks keep their captured checker.</p>
        </section>`;
    const sourceSelect = container.querySelector('[data-recheck-source]');
    const modelInput = container.querySelector('[data-recheck-model]');
    const accountInput = container.querySelector('[data-recheck-account]');
    const procSelect = container.querySelector('[data-recheck-processing]');
    const saveBtn = container.querySelector('[data-editor-save]');
    const discardBtn = container.querySelector('[data-editor-discard]');
    const offBtn = container.querySelector('[data-recheck-off]');
    const result = container.querySelector('[data-editor-result]');
    const legacyNote = container.querySelector('[data-recheck-legacy]');
    const fixedNote = container.querySelector('[data-recheck-fixed]');
    let gone = false;
    let dirty = false;
    let fixed = false;
    let saving = false;
    let baseline = null;
    let draftBaseline = null, opened = [];  // the document the fields were filled from and what they said: a read beneath an edit changes neither
    const fields = () => [sourceSelect, modelInput, accountInput, procSelect].map((field) => field.value);
    let anchor = '';
    let readSeq = 0, intentSeq = 0;
    let lastSource = '', pendingSources = null;
    const tierDraft = {};
    let fastPickedOn = null;
    const say = (words) => setResult(result, words || {});
    const currentSource = () => {
        const composed = buildSecondCheckRoute(sourceSelect.value, modelInput.value, anchor);
        return composed ? splitSecondCheckRoute(composed).source : sourceSelect.value;
    };
    const sourceTiers = (source = currentSource()) => {
        const route = subscriptionDraftBinding(source), index = catalog.index();
        return route && index.tiers(route)?.ceiling ? routeTiers({ index, route, account: null }) : null;
    };
    const readSources = ({ again = false } = {}) => {
        const source = currentSource();
        if (!again && source === lastSource) return;
        lastSource = source;
        if (!fixed && draftBaseline?._meta?.setup_contract?.scopedModelCatalogs === true
            && subscriptionDraftBinding(source) && !sourceTiers(source) && !catalog.index().omits(source) && !pendingSources) {
            pendingSources = catalog.readSources().finally(() => { pendingSources = null; });
        }
    };
    const tierValue = () => procSelect.value === 'withheld' ? 'fast' : procSelect.value;
    const syncProcessing = (selected = tierValue()) => {
        const withheld = selected === 'fast' ? tierDraft.withheld : false;
        const options = optionsOf(processingSelectHtml('', selected, {
            withheld, inheritedLabel: 'Default', choices: tierChoices(PROCESSING_CHOICES, sourceTiers(), selected),
        }));
        if (procSelect.innerHTML !== options) procSelect.innerHTML = options;
        procSelect.value = withheld ? 'withheld' : selected;
        const note = container.querySelector('[data-fast-reset]');
        note.hidden = !withheld && (!tierDraft._uiFastSource || Boolean(selected));
        note.textContent = withheld === 'saved'
            ? 'Choose Fast again to use it on a dedicated Second check.'
            : withheld ? 'Choose Fast again to use it on this connection.' : FAST_RESET_NOTE;
    };
    const ensureSourceOption = (value) => {
        if (!value || [...(sourceSelect.options || [])].some((o) => o.value === value)) return;
        if (typeof globalThis.document?.createElement === 'function') {
            const opt = globalThis.document.createElement('option');
            opt.value = value;
            opt.textContent = value;
            opt.setAttribute('data-i18n-authored', '');  // a key someone named
            sourceSelect.appendChild(opt);
        }
    };
    const locked = () => gone || fixed || saving || !baseline;
    const syncDisabled = () => {
        const on = locked();
        sourceSelect.disabled = modelInput.disabled = accountInput.disabled = procSelect.disabled = saveBtn.disabled = offBtn.disabled = on;
        discardBtn.disabled = saving;
    };
    const syncOff = () => {
        const hasLegacy = Boolean(baseline && !String(baseline[SAFETY_RECHECK_MODEL_KEY] ?? '').trim()
            && recheckFromSettings(baseline).rowId);
        offBtn.hidden = fixed || !baseline || (!modelInput.value.trim() && !hasLegacy);
        discardBtn.hidden = !dirty;
    };
    const adopt = (settings) => {
        baseline = settings;
        fixed = Boolean(deploymentOf(settings?._meta)?.checker);
        fixedNote.hidden = !fixed;
        const dedicated = String(settings?.[SAFETY_RECHECK_MODEL_KEY] ?? '').trim();
        const recheck = recheckFromSettings(settings || {});
        const legacyRow = !fixed && !dedicated && recheck.rowId ? legacyAgentRow(recheck.rowId, settings) : null;
        const legacyActive = Boolean(legacyRow && !recheck.offReason);
        const legacyFastState = legacyActive ? legacyRowFastState(recheck.rowId, legacyRow, settings) : '';
        legacyNote.hidden = !legacyRow;
        if (legacyRow) {
            const agent = agentRowHandle(recheck.rowId, settings, legacyRow);
            const eff = String(legacyRow.effort || '').trim() || 'low';  // as the host runs the mark: no effort is low (safety_evidence)
            const fastTag = legacyFastState === 'active' ? ', Fast' : legacyFastState ? ', Fast · inactive' : '';
            // A level the model's name carries is the one sent, now and after Save; the route grammar reads `@default` as `claudexor::`.
            const { source, model } = splitSecondCheckRoute(legacyRow.route?.target_id);
            const named = source.startsWith('subscription:') && compoundSessionEffort(`claudexor::${source.slice(13)}=${model}`);
            if (legacyActive && !named && eff !== 'high') {
                legacyNote.textContent = fmt(`Currently using legacy Agents mark ({agent}${fastTag}, {effort} effort). Saving here switches to High effort; leave unsaved to keep your current Agents mark, or choose Turn off.`, { agent, effort: { own: eff } });
            } else if (legacyActive) {
                legacyNote.textContent = fmt(`Currently using legacy Agents mark ({agent}${fastTag}). ${named ? 'The model name sets {effort} effort. ' : ''}Save here to manage it directly, or choose Turn off.`, { agent, effort: { own: named } });
            } else {
                legacyNote.textContent = fmt('Legacy Agents mark ({agent}) is currently off ({why}). Save a model here to turn Second check on, or choose Turn off to clear the mark.', { agent, why: { own: secondCheckWords(recheck, settings) } });
            }
        }
        if (!dirty) {
            draftBaseline = settings;
            const initialRaw = dedicated || (legacyActive ? String(legacyRow?.route?.target_id || '') : '');
            anchor = initialRaw;
            const split = splitSecondCheckRoute(initialRaw);
            ensureSourceOption(split.source);
            sourceSelect.value = split.source;
            modelInput.value = split.model;
            accountInput.value = dedicated ? String(settings?.[SAFETY_RECHECK_ACCOUNT_KEY] ?? '')
                : (legacyActive ? String(legacyRow?.route?.credential_profile_id || '') : '');
            const proc = dedicated ? String(settings?.[SAFETY_RECHECK_PROCESSING_KEY] ?? '')
                : (legacyActive ? (legacyFastState ? 'fast' : String(legacyRow?.processing_preference || '')) : '');
            delete tierDraft._uiFastSource;
            fastPickedOn = null;
            tierDraft.withheld = dedicated
                ? Boolean(settings._meta?.role_fast_withheld?.includes('safety_recheck'))
                : (legacyFastState === 'active' ? 'saved' : Boolean(legacyFastState));
            syncProcessing(PROCESSING_CHOICES.includes(proc) ? proc : '');
            opened = fields();
        } else syncProcessing();
        readSources();
        syncDisabled();
        syncOff();
    };
    async function read() {
        const seq = ++readSeq;
        if (!baseline) say({ text: settingsReadMessage(), tone: 'muted' });
        let settings = null;
        try {
            settings = await ctx.readSettings();
        } catch {
            if (gone || seq !== readSeq) return null;
            if (!baseline) say({ text: 'Could not be read', tone: 'danger' });
            return null;
        }
        if (gone || seq !== readSeq || !settings) return null;
        if (!baseline) say(null);
        adopt(settings);
        return settings;
    }
    const guardKeys = () => {
        const keys = [SAFETY_RECHECK_MODEL_KEY, SAFETY_RECHECK_ACCOUNT_KEY, SAFETY_RECHECK_PROCESSING_KEY];
        if (recheckFromSettings(draftBaseline).rowId) keys.push('OUROBOROS_SUBAGENTS');
        return keys;
    };
    const buildIfUnchanged = () => {
        const tokens = draftBaseline?._meta?.tokens;
        if (!tokens || typeof tokens !== 'object') return null;
        const keys = guardKeys();
        const map = Object.fromEntries(keys.filter((k) => tokens[k]).map((k) => [k, tokens[k]]));
        return Object.keys(map).length ? map : null;
    };
    const write = async (payload, ifUnchanged = buildIfUnchanged()) => {
        if (locked()) return;
        const model = payload[SAFETY_RECHECK_MODEL_KEY];
        const source = splitSecondCheckRoute(model).source;
        const isFast = payload[SAFETY_RECHECK_PROCESSING_KEY] === 'fast';
        const chosen = isFast && fastPickedOn === source;
        if (Array.isArray(draftBaseline?._meta?.role_fast_withheld) && guardKeys().some((k) => !ifUnchanged?.[k])) {
            say({ text: 'Could not verify the settings to save together. Reopen the page before saving.', tone: 'warn' });
            return;
        }
        if (chosen && source !== sourceSelect.value) {
            say({ text: 'Check the source and choose Fast again.', tone: 'warn' });
            return;
        }
        const fast = isFast && source !== 'local'
            ? fastConnectionGuard(draftBaseline?._meta?.connections, [model]) : undefined;
        if (fast && !fast.matches(baseline)) {
            say({ text: 'Not saved. The API key changed or could not be verified. Discard changes and check the connection.', tone: 'warn' });
            return;
        }
        const matches = (latest, guard = fast) => Boolean(latest)
            && (!chosen || fastConfirmed(latest, 'safety_recheck', draftBaseline, SAFETY_RECHECK_PROCESSING_KEY))
            && (!guard || guard.matches(latest)) && !recheckFromSettings(latest).rowId
            && Object.keys(payload).every(k => String(latest[k] ?? '').trim() === String(payload[k] ?? '').trim());
        if (fast?.revision) ifUnchanged = { ...ifUnchanged, [CONNECTION_CONDITION]: fast.revision };
        const finish = async (receipt = null, error = '') => {
            if (!chosen) dirty = false;
            const current = await read();
            if (gone) return;
            const verifiedFast = chosen && fast ? fast.withReceipt(receipt, {
                proof: current,
                tierKey: SAFETY_RECHECK_PROCESSING_KEY,
                beforeToken: draftBaseline?._meta?.tokens?.[SAFETY_RECHECK_PROCESSING_KEY] || '',
            }) : fast;
            if (chosen && !matches(current, verifiedFast)) return say(fastWarning(true, error));
            fastPickedOn = null;
            dirty = false;
            if (chosen) adopt(current);
            say(error ? { text: fmt('Saved, with a follow-up error: {message}', { message: error }), tone: 'warn' }
                : { text: payload[SAFETY_RECHECK_MODEL_KEY]
                ? 'Saved · applies from the next task'
                : 'Saved · Second check is off from the next task', tone: 'ok' });
        };
        saving = true;
        syncDisabled();
        saveBtn.setAttribute('aria-busy', 'true');
        try {
            const answer = await save(payload, { ifUnchanged, headers: APP_SETTINGS_ORIGIN,
                ...(chosen ? { roleOptions: 'safety_recheck' } : {}) });
            if (!gone) await finish(answer);
        } catch (err) {
            if (gone) return;
            const body = err?.body || err?.payload || {};
            const code = body.code || err?.code || '';
            const saved = body.saved === true || err?.saved === true;
            const msg = body.error || err?.message || String(err);
            if (saved) {
                await finish(body, msg);
            } else if (err?.status === 409 && code === 'settings_changed_elsewhere') {
                await read();
                if (gone) return;
                say({ text: dirty ? 'Changed elsewhere. Discard changes to see the saved settings.'
                    : fmt('Changed elsewhere. {message}', { message: msg }), tone: 'danger' });
            } else if ((!err?.status && !body.error) || body.saved === null) {
                say({ text: 'Outcome unknown — checking saved settings…', tone: 'warn' });
                const latest = await read();
                if (gone) return;
                if (matches(latest)) {
                    dirty = false;
                    adopt(latest);
                    say({ text: payload[SAFETY_RECHECK_MODEL_KEY]
                        ? 'Saved · applies from the next task'
                        : 'Saved · Second check is off from the next task', tone: 'ok' });
                } else {
                    say({ text: latest
                        ? 'Outcome unknown — saved settings differ; review and retry if needed.'
                        : 'Outcome unknown — could not confirm saved settings; review and retry if needed.', tone: 'warn' });
                }
            } else {
                say({ text: fmt('Not saved. {message}', { message: msg }), tone: 'danger' });
            }
        } finally {
            saving = false;
            if (!gone) {
                saveBtn.removeAttribute('aria-busy');
                syncDisabled();
                syncOff();
            }
        }
    };
    const onInput = (event) => {
        if (event.target === sourceSelect) anchor = '';
        // Show the payer of a full route before a new tier pick. Leave typing and the caret alone until change.
        if (event.target === modelInput && (event.type === 'change' || event.inputType === 'insertFromPaste')) {
            const route = buildSecondCheckRoute(sourceSelect.value, modelInput.value, anchor);
            if (route && route === modelInput.value.trim()) {
                const { source, model } = splitSecondCheckRoute(route);
                if (model && model !== route) {
                    ensureSourceOption(source);
                    sourceSelect.value = source;
                    modelInput.value = model;
                    anchor = route;
                }
            }
        }
        if (event.target === procSelect) {
            if (procSelect.value === 'fast' && currentSource() !== sourceSelect.value) {
                syncProcessing(tierDraft.processing_preference || '');
                say({ text: 'Check the source and choose Fast again.', tone: 'warn' });
                return;
            }
            tierDraft.withheld = false;
            delete tierDraft._uiFastSource;
            fastPickedOn = procSelect.value === 'fast' ? currentSource() : null;
        }
        tierDraft.processing_preference = tierValue();
        moveDraftFast(tierDraft, lastSource, currentSource());
        syncProcessing(tierDraft.processing_preference);
        ++intentSeq; dirty = Boolean(fastPickedOn) || fields().some((value, i) => value !== opened[i]); say(null); syncOff(); readSources();
    };
    const readDraft = () => [buildSecondCheckRoute(sourceSelect.value, modelInput.value, anchor), accountInput.value.trim(), tierValue()];
    const onSave = async () => {
        if (locked()) return;
        const intent = ++intentSeq;
        const draft = readDraft();
        const [composed, account, tier] = draft;
        const ifUnchanged = buildIfUnchanged();
        if (composed && pendingSources && subscriptionDraftBinding(currentSource()) && !['', 'standard'].includes(tier)) {
            await pendingSources;
            // Edits and later presses supersede this press; a settings read can also replace a clean draft.
            if (locked() || intent !== intentSeq || readDraft().some((value, i) => value !== draft[i])) return;
        }
        if (composed && !canChooseTier(tier, sourceTiers() || {})) {
            say({ text: 'Choose a listed processing tier or Default for this source.', tone: 'danger' });
            return;
        }
        return write({
            [SAFETY_RECHECK_MODEL_KEY]: composed,
            [SAFETY_RECHECK_ACCOUNT_KEY]: composed ? account : '',
            [SAFETY_RECHECK_PROCESSING_KEY]: composed ? tier : '',
        }, ifUnchanged);
    };
    const onOff = () => {
        if (locked()) return;
        ++intentSeq;
        return write({ [SAFETY_RECHECK_MODEL_KEY]: '', [SAFETY_RECHECK_ACCOUNT_KEY]: '', [SAFETY_RECHECK_PROCESSING_KEY]: '' });
    };
    const onDiscard = async () => {
        if (saving || !dirty) return;
        const intent = ++intentSeq, latest = await read();
        if (gone || intent !== intentSeq) return;
        if (!latest) return say({ text: 'Could not read the saved settings. Try again.', tone: 'danger' });
        dirty = false;
        adopt(latest);
        say(null);
    };
    const onShown = (event) => {
        if (event.detail?.path !== 'permissions/second-check') return;
        if (dirty && !result.textContent) say(NOT_SAVED);  // kept as it was left
        void read().then(() => { if (!gone) readSources({ again: true }); });
    };
    sourceSelect.addEventListener('change', onInput);
    modelInput.addEventListener('input', onInput);
    modelInput.addEventListener('change', onInput);
    accountInput.addEventListener('input', onInput);
    procSelect.addEventListener('change', onInput);
    saveBtn.addEventListener('click', onSave);
    discardBtn.addEventListener('click', onDiscard);
    offBtn.addEventListener('click', onOff);
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onShown);
    const disposeTiers = catalog.subscribe(() => syncProcessing());
    if (settingsSnapshot()) adopt(settingsSnapshot());
    void read();
    return { unsaved: () => dirty, unmount() {
        gone = true;
        disposeTiers();
        sourceSelect.removeEventListener('change', onInput);
        modelInput.removeEventListener('input', onInput);
        modelInput.removeEventListener('change', onInput);
        accountInput.removeEventListener('input', onInput);
        procSelect.removeEventListener('change', onInput);
        saveBtn.removeEventListener('click', onSave);
        discardBtn.removeEventListener('click', onDiscard);
        offBtn.removeEventListener('click', onOff);
        globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onShown);
    } };
}
