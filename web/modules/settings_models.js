// Settings › Models: the overview and its explicit Save forms. Setup and Wait use the shared role editor directly.
import { apiClient, fetchJson } from './api_client.js';
import { saidMetaParts, sourcePresentation } from './harness_presentation.js';
import { refreshModelCatalog, watchAccountModelCatalog } from './settings_catalog.js';
import { CONFIRMS, SAVE_ROW, STALE_DISCARD, bindSettingRows, doorSign, holdActions, landed, onSettingsRead, paintWithRow,
    saveWords, setButtonBusy, settingsRow,
    forgetModelObserver, modelNeedsRead, modelWritePending, readModelSettingsForWrite,
    settingsReadMessage, settingsReadSnapshot, settingsSnapshot,
    sinceWords, truthy } from './settings_controls.js';
import { searchModelAfterSourceSwitch, searchModelForKey, syncSearchKey, webSearchPreviewWords } from './web_search_choice.js';
import { registerSettingsPage } from './settings_pages.js';
import { bindMainMemoryMeter, mainMemoryDisclosure } from './settings_main_memory.js';
import { HAND_WRITTEN, rowById, rowsOf } from './settings_rows.js';
import { MODEL_RULES_CARD, bindModelRulesCard } from './settings_model_rules.js';
import { READ_STATE, bindReadState } from './settings_read_state.js';
import { setResult } from './ui_primitives.js';
import { MODEL_PROCESSING_PREFERENCES_KEY, processingSelectHtml, optionsOf, parseModelSource, apiConnections, configuredApiProviders, MODEL_ACCOUNTS_KEY, routeKeyProblem,
    keyProblemLine, apiProviderLabel } from './route_editor_primitives.js';
import { routeMark, routeWords, windowWords } from './chat_model_routes.js';
import { modelCatalog, watchModelCatalog } from './model_catalog_store.js';
import { confirmMainUltrafast, searchTierWords, tierNamed, tierWord } from './processing_choice.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { engineConnectionRows, readRemoteEngines } from './settings_engine_connections.js';
import { SHELL_ICONS } from './page_icons.js';
import { MODEL_CONTEXT_KEY, FALLBACK_KEYS, fallbackBody, fallbackConditions, fallbackEntries, fallbackFastGuard, fallbackState, modelRoleMap, modelRoleRows, roleSaveBase,
    roleSummaryWords, usesLocalSuffix, boundRoute, prepareRoleSave, modelSaveFailure, modelSaveOutcome,
    SEARCH_KEYS as settingsKeys, searchChanges, searchTierOffer, writeSearch, roleOptionsRead, writeModelKeys, isSkillSource, normalizeSearchSource } from './model_role_values.js';
import { createModelRolesEditor, modelRolesHost, MAIN_FOLLOW_NOTE } from './model_roles.js';
import { patchMarkupRows, writeHtml, writeText } from './kept_rows.js';
import { restoreFocusWithoutReveal, revealPastFade } from './scroll_fade.js';
import { fmt, translateString, tx } from './i18n.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { showToast } from './toast.js';

/* ---- Settings › Models (docs/DESIGN.md "Settings") ----------------------------------------------------------------
   The list (`models`): the Main model, the fallbacks in their order, a line per other role with the route it uses
   now, then the rows around them and the fold. A role's page (`models/role/<slot>`, `models/role/fallback/<n>`): its
   form with its own Save. A Save sends one conditional transaction using the displayed binding or a separate comparison
   read for a coupled choice. The checker's keys use its owner door. Navigation reads own only presentation. */

const ROLE_ORDER = ['light', 'vision', 'consciousness', 'safety'];
const IMAGES = rowById('OUROBOROS_IMAGE_INPUT_MODE'), RETURN = rowById('OUROBOROS_RETURN_AFTER_OVERLOAD');
const slotsOf = (settings) => (Array.isArray(settings?._meta?.setup_contract?.modelSlots) ? settings._meta.setup_contract.modelSlots : []);
const wordsOf = (id) => HAND_WRITTEN.find((row) => row.id === id) || { id, keys: [], name: id, meta: '' };

const CONTEXT_WORDS = { nano: 'Nano', low: 'Low', max: 'Max' };
const SEARCH_SOURCES = [['auto', 'Auto'], ['openai', 'OpenAI'], ['openrouter', 'OpenRouter'], ['anthropic', 'Anthropic'],
    ['ddgs', 'DuckDuckGo'], ['deepseek', 'DeepSeek']];
const BUILT_IN_OPTIONS = SEARCH_SOURCES.map(([value, label]) => `<option value="${value}">${label}</option>`).join('');
// Web search sources installed skills offer (`plugin:<slug>`), listed by the settings read beside the built-in ones.
const skillSources = (settings) => (Array.isArray(settings?.websearch_sources) ? settings.websearch_sources : [])
    .filter((item) => isSkillSource(item?.id)).map((item) => ({ ...item, id: normalizeSearchSource(item.id) }));
const skillSlug = ({ id }) => id.slice('plugin:'.length);
const skillTitle = (item) => item.title || skillSlug(item);
function skillName(item, listed) {
    const title = skillTitle(item);
    return listed.some(other => other.id !== item.id && skillTitle(other) === title) ? `${title} · ${skillSlug(item)}` : title;
}
// The preview's sentences with the models and the keys they name as values (`webSearchPreviewWords` says them inside its own).
function searchPreviewWords(data) {
    const values = {};
    const slot = (name, value) => { values[name] = value; return value && `{${name}}`; };
    const legs = (list = [], at = '') => list.map((leg, n) => ({ ...leg, model: slot(`${at}model${n + 1}`, leg.model), connection: slot(`${at}key${n + 1}`, leg.connection) }));
    const { main, details } = webSearchPreviewWords({ ...data, unapplied_model: slot('saved', data?.unapplied_model), ignored_legacy_model: slot('earlier', data?.ignored_legacy_model),
        legs: legs(data?.legs), unavailable: legs(data?.unavailable, 'other_') }, (id) => Object.fromEntries(SEARCH_SOURCES)[id] || id);
    return { main: fmt(main, values), details: fmt(details, values) };
}
// The host's own sentence about a search source; the setting it names is a value of it.
const hostReason = (text) => { const [setting] = /\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b/.exec(text) || []; return setting ? fmt(text.replace(setting, '{setting}'), { setting }) : text; };
// The followed model and its account in Safety's value (`roleSummaryWords`) are names; the facts beside them are the page's words.
const followedWords = ([model, ...facts]) => saidMetaParts([/^(?:Local|Main) model$/.test(model) ? model : { raw: model },
    ...facts.map((fact) => (fact.startsWith('account ') ? fmt('account {name}', { name: fact.slice('account '.length) }) : fact))]);
const MAIN_SCOPE = 'Main model is the default. A pick in the Main chat changes that chat’s choice. Consciousness keeps its own model if set.';

function bindSaveNotice(container, ctx, path, name) {
    // A late notice can outlive its form. The toast stack owns its lifetime; a return to the same path can retire it.
    return (words) => {
        const stack = container.ownerDocument?.getElementById?.('toast-stack');
        [...(stack?.children || [])].find((node) => node.dataset.modelSaveNotice === path)?.dispose();
        if (words && ['danger', 'warn'].includes(words.tone) && (!container.isConnected || ctx.onScreen?.(path) === false)) {
            const toast = showToast(fmt('{name}: {result}', { name: translateString(name), result: translateString(words.text) }), words.tone, { translate: false });
            toast.dataset.modelSaveNotice = path;
        }
    };
}

const SAVING = 'Saving…';
const editorStatus = (state, dirty) => state === 'saving' ? SAVING : state === 'unknown' ? saveWords({ state }).text : dirty ? 'Not saved yet' : '';
// Neither the comparison nor a 409 proves which order the page now shows.
const LIST_MOVED = { text: 'Changed on another device. Check the fallback list and try again.', tone: 'warn' };
// The section keeps editor forms by path. Keep only their row bindings here, across mounts of the overview.
const fallbackDrafts = new WeakMap();

function mountModels(container, { path, ctx }) {
    const custom = (row) => `<button type="button" class="btn btn-default btn-sm" id="btn-refresh-model-catalog" data-models-action>${escapeHtml(row.control.label)}</button>`;
    const doors = [...ROLE_ORDER, 'websearch'].map((slot) => ({ ...wordsOf(`models:${slot}`), control: { kind: 'door', to: `models/role/${slot}` } }));
    const door = (row) => settingsRow(row).replace('data-setting-door', `data-setting-door data-entry-id="${row.id.split(':')[1]}"`);
    // Images and automatic return stand under the roles they affect.
    const roles = doors.map((row) => door(row) + (row.id === 'models:vision' ? settingsRow(IMAGES) : '')).join('');
    const plain = rowsOf('models', { fold: false }).filter(row => row !== IMAGES && row !== RETURN).map(row => settingsRow(row, { custom })).join('');
    // The catalogue a model sheet already holds: its descriptors brand the routes they name, and no read of its
    // own starts for a mark (the home's Models door reads the same held list, settings_home.js).
    const heldSources = () => {
        const sources = modelCatalog.catalog()?.model_sources;
        return Array.isArray(sources) ? sources : [];
    };
    // A subscription's name is an authored label (a product's or the owner's); the words around it are chrome.
    // Two elements, never one text beside a child: a translation may rewrite the words, never the name.
    // With `live`, the authored span carries the escaped source id and `paintCatalogMeta` fills its text so the
    // surrounding row markup stays descriptor-independent.
    const sourceWordsHtml = (words, { live = false } = {}) => (words.label
        ? `<span data-i18n-authored${live && words.mark ? ` data-source-id="${escapeHtml(words.mark)}"` : ''}>${live && words.mark ? '' : escapeHtml(words.label)}</span><span>${escapeHtml(words.source.slice(words.label.length))}</span>`
        : escapeHtml(words.source));
    container.innerHTML = `<section class="ui-card settings-card" data-setting-row="models:main">
            <h3 class="settings-card-title">${escapeHtml(wordsOf('models:main').name)}</h3>
            <p class="settings-card-lead">${escapeHtml(wordsOf('models:main').meta)}</p>
            ${READ_STATE}<div class="settings-rows models-main" data-entry-id="main"></div>
            <p class="settings-card-note"><span>${escapeHtml(MAIN_SCOPE)}</span> <span>${escapeHtml(MAIN_FOLLOW_NOTE)}</span></p>
            ${mainMemoryDisclosure}
        </section>
        <section class="ui-card settings-card" data-setting-row="models:fallbacks">
            <div class="settings-card-head"><h3 class="settings-card-title">Fallback models</h3>
                <span class="ui-result" data-entry-result role="status" aria-live="polite"></span>
                <div class="ui-section-actions"><button type="button" class="btn btn-default btn-sm" data-fallback-add disabled>Add fallback</button>
                    <span class="ui-status" data-add-status role="status"></span></div></div>
            <p class="settings-card-lead">${escapeHtml(wordsOf('models:fallbacks').meta)}</p>
            <div class="settings-rows" data-models-fallbacks></div>
            <div class="settings-rows">${settingsRow(RETURN)}</div></section>
        <section class="ui-card settings-card"><h3 class="settings-card-title">Other roles</h3>
            <p class="settings-card-lead">Each uses Main until you give it a model of its own.</p>
            <div class="settings-rows">${roles}</div></section>
        ${MODEL_RULES_CARD}
        <section class="ui-card settings-card"><div class="settings-rows">${plain}</div></section>
        <section class="ui-card settings-card"><details class="ui-disclosure" data-settings-fold>
            <summary>More: processing, prompt cache, requests at once</summary>
            <div class="settings-rows" data-models-fold></div></details></section>`;
    // The catalogue's own result (settings_catalog.js writes it by this id) stands under its row's words and door, as
    // every row's result does (settings.css "A row's result").
    container.querySelector('[data-setting-row="models:catalogue"]')
        ?.appendChild(Object.assign(container.ownerDocument.createElement('span'), { id: 'settings-model-catalog-status', className: 'ui-result settings-row-result' }));
    const bound = bindSettingRows(container, { rows: doors, ask: ctx.ask, custom,
        openDoor: (row, opener) => ctx.openSettings(row.control.to, { opener }) });
    const foldHost = container.querySelector('[data-models-fold]');
    const entryResult = container.querySelector('[data-entry-result]');
    let fold = null;
    let shown = {}, ids = [];   // the fallbacks as drawn: a press acts on the list it was made on
    const drafts = fallbackDrafts.get(ctx) || new Map();
    fallbackDrafts.set(ctx, drafts);
    const addId = () => `fallback/${ids.length + 1}`;
    const identityAt = (id) => ids[Number(id.split('/')[1]) - 1];
    const addButton = container.querySelector('[data-fallback-add]');  // unlit until a read has told how long the list is
    const addStatus = container.querySelector('[data-add-status]');
    let addTarget, shownPath = '';
    // A head's control, or the one a read drew in its place (a Move whose number changed); none once that head is gone (#3345).
    const inHead = (control, row) => {
        const selector = ['[data-fallback-move="-1"]', '[data-fallback-move="1"]', '[data-fallback-remove]'].find((each) => control?.matches?.(each));
        return container.contains(control) ? control : selector && container.contains(row) ? row.querySelector(selector) : null;
    };
    let mainPainted = null;                // Main's route as last drawn: { value, account, local, note }
    let mainMetaShown = null;              // the meta line last given to the DOM (a late descriptor compares against it)
    // A row's value at its end, before its chevron: made once, then only its words change.
    const say = (id, text, follows = false, authored = false) => {
        const node = container.querySelector(`[data-setting-row="${id}"]`);
        let span = node?.querySelector('[data-row-value]');
        if (node && !span) {
            span = Object.assign(container.ownerDocument.createElement('span'), { className: 'settings-row-value' });
            span.setAttribute('data-row-value', '');
            const box = node.querySelector('.ui-row-actions');
            box.insertBefore(span, box.firstChild);
        }
        if (span && span.textContent !== text) span.textContent = text;
        if (span && follows) span.setAttribute('data-follows', ''); else span?.removeAttribute('data-follows');
        span?.toggleAttribute('data-i18n-authored', authored);
    };
    // A role whose key cannot send says so in its line, in place of its description, until it can again: the door's
    // own words, so the row painter paints them; the tone is the line's mark.
    const plainMeta = new Map(doors.map((row) => [row.id, row.meta]));
    const warn = (id, text) => {
        const door = doors.find((row) => row.id === id);
        if (door) door.meta = text || plainMeta.get(id);
        const meta = container.querySelector(`[data-setting-row="${id}"]`)?.querySelector('[data-setting-meta]');
        if (text) meta?.setAttribute('data-tone', 'warn'); else meta?.removeAttribute('data-tone');
    };
    // Main's two catalogue-decided slots and each fallback's authored source name: only these change when a descriptor
    // arrives late; an unchanged result writes nothing (and no row or focused button is redrawn for it).
    const mainMetaHtml = (value, account, local, note, sources = heldSources(), connections = mainPainted?.connections) => {
        if (note) return `<span>${escapeHtml(note)}</span>`;
        const words = routeWords(value, { account, local, modelSources: sources, connections, engines: mainPainted?.engines });
        return `${routeMark(value, { local, modelSources: sources })}<span>${sourceWordsHtml(words)}</span>`;
    };
    function paintCatalogMeta() {
        const sources = heldSources();
        if (mainPainted) {
            const meta = container.querySelector('.models-main-meta');
            const html = meta ? mainMetaHtml(mainPainted.value, mainPainted.account, mainPainted.local, mainPainted.note, sources) : null;
            if (meta && html !== mainMetaShown) meta.innerHTML = mainMetaShown = html;
        }
        container.querySelector('[data-models-fallbacks]')?.querySelectorAll('[data-source-id]').forEach((node) => {
            const label = sourcePresentation(node.dataset.sourceId, sources).label;
            if (node.textContent !== label) node.textContent = label;
        });
        paintEditorStates();
    }
    const statusFor = id => ctx.pageHandle?.(`models/role/${id}`)?.saveStatus?.() || '';
    function paintStatus(note, status) {
        writeText(note, status);
        const tone = status === SAVING ? 'neutral' : 'warn';
        if (status && note.getAttribute('data-tone') !== tone) note.setAttribute('data-tone', tone);
        if (!status && note.hasAttribute('data-tone')) note.removeAttribute('data-tone');
    }
    function paintEditorStates() {
        const entries = [...container.querySelectorAll('[data-entry-id]')];
        const showing = shownPath.slice(`${path}/role/`.length);
        const fallbackIds = new Set([...drafts.keys(), ...ids.map((_, at) => `fallback/${at + 1}`), addId()]);
        if (shownPath.startsWith(`${path}/role/fallback/`)) fallbackIds.add(showing);
        let detached;
        for (const id of fallbackIds) {
            const status = statusFor(id), identity = identityAt(id);
            if (!status) drafts.delete(id);
            else {
                if (!drafts.has(id)) drafts.set(id, identity);
                if (!detached && (drafts.get(id) !== identity || (identity === undefined && id !== addId()))) detached = id;
            }
        }
        addTarget = detached || addId();
        for (const entry of entries) {
            const id = entry.dataset.entryId;
            const mismatch = id.startsWith('fallback/') && drafts.has(id) && drafts.get(id) !== identityAt(id);
            // The parked form still owns this path. A different model must not open it as its own editor.
            const opener = id.startsWith('fallback/') && entry.querySelector('[data-entry-open]');
            if (opener && mismatch && !opener.hasAttribute('aria-disabled')) opener.setAttribute('aria-disabled', 'true');
            else if (opener && !mismatch) opener.removeAttribute('aria-disabled');
            const status = mismatch ? '' : statusFor(id);
            const actions = entry.querySelector('.ui-row-actions');
            if (!actions) continue;
            if (actions.hasAttribute('data-has-save-state') !== Boolean(status)) {
                actions.toggleAttribute('data-has-save-state', Boolean(status));
            }
            let note = actions.querySelector('[data-model-save-state]');
            if (!note && status) {
                note = container.ownerDocument.createElement('span');
                note.setAttribute('data-model-save-state', '');
                note.className = 'ui-status'; note.setAttribute('role', 'status');
                actions.insertBefore(note, actions.firstChild);
            }
            if (note) paintStatus(note, status);
        }
        // Reuse Add's place for a displaced draft until it is resolved; never attach it to a new occupant of its slot.
        writeText(addButton, detached ? 'Open fallback draft' : 'Add fallback');
        paintStatus(addStatus, addButton.disabled ? '' : statusFor(addTarget));
    }
    function revealReturnedStatus({ detail }) {
        const left = shownPath;
        shownPath = detail?.path || '';
        // A direct link opens the parent and its child in one turn. Only the destination was on screen.
        if (shownPath === path) queueMicrotask(() => {
            if (mounted && ctx.onScreen?.(path) !== false) notice();
        });
        // Only Back from an editor can move the list, and only by the distance needed to clear its fade.
        // The section has already restored its scroll position and opener; catalogue or status repaints never reveal.
        if (shownPath !== path || !left.startsWith(`${path}/role/`)) return;
        const scroller = container.closest('.settings-page');
        const entry = [...container.querySelectorAll('[data-entry-id]')].find((node) => `${path}/role/${node.dataset.entryId}` === left);
        const adding = left === `${path}/role/${addTarget}`;
        const note = adding ? addStatus : entry?.querySelector('[data-model-save-state]');
        const row = note?.closest(adding ? '.settings-card-head' : '.ui-row');
        if (scroller?.clientHeight && row && note.textContent) revealPastFade(scroller, row);
    }
    const paint = (settings) => {
        const slots = Object.fromEntries(slotsOf(settings).map((slot) => [slot.slot, slot]));
        const accounts = modelRoleMap(settings[MODEL_ACCOUNTS_KEY]);
        const local = (slot) => (Boolean(slots[slot]?.settingsToggleId) && truthy(settings[`USE_LOCAL_${slot.toUpperCase()}`]))
            || usesLocalSuffix(slot, settings[slots[slot]?.settingKey]);
        const engines = engineConnectionRows(settings.OUROBOROS_ENGINE_CONNECTIONS);
        const profiles = settings._meta?.setup_contract?.providerProfiles || {};
        const connections = apiConnections(settings, profiles);
        const route = (slot, follows) => routeWords(settings[slots[slot]?.settingKey], { follows, account: accounts[slot],
            local: local(slot), modelSources: heldSources(), engines, connections });
        const keyWords = (value, onLocal) => {
            const problem = onLocal ? '' : routeKeyProblem(value, settings, profiles);
            return problem ? fmt(keyProblemLine(problem, '{key}'), { key: apiProviderLabel(parseModelSource(value).source, profiles, connections) }) : '';
        };
        const mainValue = String(settings[slots.main?.settingKey] || '');
        const mainLocal = local('main');
        // Several keys of Main's provider and no built-in one: Main waits for the owner's choice (#2969), said here too.
        const choice = !mainLocal && Array.isArray(settings._meta?.main_connection_choice) ? settings._meta.main_connection_choice : [];
        const labels = choice.length > 1 ? choice.map((id) => connections.find((entry) => entry.id === id)?.label || id) : [];
        const main = route('main');
        const pageRows = modelRoleRows(settings, Object.values(slots));
        const roleSummary = (slot) => roleSummaryWords(slot, { settings, slots, pageRows, local, mainLocal, route,
            routeWords, tierNamed, tierWord, windowWords, sources: heldSources(), engines });
        const inactiveNote = role => role === 'main' && settings._meta?.main_ultrafast_withheld ? 'Route default · Ultrafast needs confirmation'
            : settings._meta?.role_fast_withheld?.includes(role) ? 'Fast · inactive' : '';
        const mainNote = labels.length ? fmt('Choose the key it uses: {keys} or {last}.', { keys: labels.slice(0, -1).join(', '), last: labels.at(-1) })
            : keyWords(mainValue, local('main')) || inactiveNote('main');
        mainPainted = { value: mainValue, account: accounts.main || '', local: mainLocal, note: mainNote, connections, engines };
        mainMetaShown = mainMetaHtml(mainPainted.value, mainPainted.account, mainPainted.local, mainPainted.note);
        // The answer is one row: the model, under it the source with its own mark (or what is wrong with its key), and
        // the chevron of a row that opens a level. The role's name is the object's title above. Its node outlives reads (#3345).
        patchMarkupRows(container.querySelector('.models-main'), [`<button type="button" class="ui-row settings-row models-main-row" data-row-key="main" data-kind="door" data-entry-open${mainNote || main.source ? '' : ' data-no-meta'}>
            <span class="ui-row-title models-main-name"${main.follows || labels.length || mainLocal ? '' : ' data-i18n-authored'}>${escapeHtml(main.follows || labels.length ? 'Not chosen yet' : main.name)}</span>
            <span class="ui-row-meta models-main-meta"${mainNote ? ' data-tone="warn"' : ''}>${mainMetaShown}</span>
            <span class="ui-row-actions">${doorSign('models/role/main')}</span></button>`]);
        const list = fallbackEntries(settings), twins = new Map();
        ids = list.map((entry) => JSON.stringify(entry)).map((id) => `${id}#${twins.set(id, (twins.get(id) ?? -1) + 1).get(id)}`);
        shown = { state: fallbackState(settings), withheld: settings._meta?.role_fast_withheld,
            revisions: settings._meta?.connections, tokens: settings._meta?.tokens };
        // Until a read says how many fallbacks there are, Add would open the place of the first of them: it stays unlit
        // until the first list is drawn (DESIGN principle 5: what is not yet known is not faded into a guess).
        addButton.disabled = false;
        const localFallback = truthy(settings.USE_LOCAL_FALLBACK);
        // Each head is its entry's (its key, kept here and never in the page: the entry, and which of its equal ones): its nodes go with it (#3345).
        const heads = list.map((entry, index) => {
            const note = keyWords(entry.value, localFallback) || inactiveNote(`fallback:${index}`);
            const words = routeWords(entry.value, { account: entry.account, local: localFallback, modelSources: heldSources(), engines, connections });
            // A lone fallback has no order to change: its head keeps its chevron and Remove (owner decision, 27.11.2026).
            const order = list.length > 1 ? `<button type="button" class="btn btn-ghost btn-sm" data-fallback-move="-1" aria-label="Move fallback ${index + 1} up" ${index ? '' : 'disabled'}>${SHELL_ICONS.orderUp}</button>
                    <button type="button" class="btn btn-ghost btn-sm" data-fallback-move="1" aria-label="Move fallback ${index + 1} down" ${index < list.length - 1 ? '' : 'disabled'}>${SHELL_ICONS.orderDown}</button>` : '';
            return `<div class="ui-row settings-head" data-entry-id="fallback/${index + 1}" data-actions>
                <span class="settings-head-glyph settings-head-order" aria-hidden="true">${index + 1}</span>
                <button type="button" class="settings-head-open ui-hit-area" data-entry-open><span class="ui-row-title"${localFallback ? '' : ' data-i18n-authored'}>${escapeHtml(words.name)}</span><span class="ui-row-meta"${note ? ' data-tone="warn"' : ''}>${note ? escapeHtml(note) : sourceWordsHtml(words, { live: true })}</span></button>
                <div class="ui-row-actions models-fallback-actions"><div class="ui-row-actions models-fallback-controls">${order}<button type="button" class="btn btn-danger btn-sm" data-fallback-remove>Remove</button>${doorSign()}</div>
                    <span class="ui-status" data-model-save-state role="status"></span></div></div>`;
        });
        const fallbacks = container.querySelector('[data-models-fallbacks]'), active = container.ownerDocument?.activeElement;
        const row = fallbacks.contains(active) ? active.closest('[data-entry-id]') : null;
        patchMarkupRows(fallbacks, heads.length ? heads : ['<p class="settings-card-lead">No fallback yet.</p>'], ids);
        if (row && !fallbacks.contains(active)) restoreFocusWithoutReveal(inHead(active, row));
        for (const slot of ROLE_ORDER) {
            const words = roleSummary(slot);
            say(`models:${slot}`, slot === 'safety' && words.follows ? followedWords(words.name.split(' · ')) : words.name, words.follows, !words.follows && !local(slot));
            warn(`models:${slot}`, keyWords(settings[slots[slot]?.settingKey], local(slot)) || inactiveNote(slot));
        }
        const searchSource = normalizeSearchSource(settings.OUROBOROS_WEBSEARCH_BACKEND) || 'auto', listed = skillSources(settings);
        const skill = isSkillSource(searchSource), skillItem = listed.find(item => item.id === searchSource);
        const gone = skill && (!skillItem || skillItem.status === 'unavailable');
        const name = skill ? skillName(skillItem || { id: searchSource }, listed) : Object.fromEntries(SEARCH_SOURCES)[searchSource] || searchSource;
        say('models:websearch', gone ? fmt('{name} (not available)', { name }) : name, false, skill);
        warn('models:websearch', gone ? 'This source is not available now. Open it to see why.'
            : skillItem?.status === 'needs_confirmation' ? 'Needs your confirmation before it gets search queries.' : inactiveNote('websearch'));
        say('models:context', CONTEXT_WORDS[String(settings.OUROBOROS_CONTEXT_MODE || '').toLowerCase()] || String(settings.OUROBOROS_CONTEXT_MODE || ''));
        // The fold's rows are drawn once their values are read.
        if (!fold) {
            const rows = rowsOf('models', { fold: true });
            foldHost.innerHTML = rows.map((row) => settingsRow(row)).join('');
            fold = bindSettingRows(foldHost, { rows, ask: ctx.ask });
        }
        fold.paint();
        bound.paint();
        paintCatalogMeta();
        return mainLocal || parseModelSource(mainValue).source.startsWith('openai-compatible');
    };
    const { read, dispose: disposeMemoryMeter } = bindMainMemoryMeter(container, { path, ctx, paint });
    const offStatus = bindReadState(container, path, read, modelNeedsRead);
    // A later read can settle a lost reply while the originating list is still mounted.
    const observer = {};
    const notice = bindSaveNotice(container, ctx, path, 'Fallback models');
    let mounted = true;  // `false` once this page left: a press that was out then finishes its write, and reads nothing more here
    let latestPress = 0;
    // The fallbacks as one write onto the list as pressed (`seen`, under the lock too); true when it landed, else a fresh press.
    const writeFallbacks = async (button, { state: seen, revisions, withheld, tokens }, change, saved) => {
        const press = ++latestPress, stillPressed = () => press === latestPress && mounted;
        const [local, , list] = JSON.parse(seen), selected = change([...list]);
        const wanted = JSON.stringify([Boolean(selected.length && local), false, selected]);
        const onObserved = (observed) => {
            if (press !== latestPress) return;
            notice();
            if (mounted && container.isConnected) setResult(entryResult, saveWords(observed, saved));
        };
        notice();
        setResult(entryResult, {});
        setButtonBusy(button, true);
        let outcome = modelSaveOutcome('changed_elsewhere');
        try {
            const pending = modelWritePending('models:fallbacks');
            const fresh = await readModelSettingsForWrite('models:fallbacks');
            const recovered = pending && !modelWritePending('models:fallbacks');
            const current = fresh && fallbackState(fresh);
            if (recovered && current === wanted) outcome = modelSaveOutcome('observed');
            else if (current === seen && (!withheld || list.every((_, i) =>
                withheld.includes(`fallback:${i}`) === fresh._meta?.role_fast_withheld?.includes(`fallback:${i}`)))) {
                const body = fallbackBody(fresh, selected, Boolean(withheld));
                outcome = await writeModelKeys('models:fallbacks', body, fresh,
                    { ask: ctx.ask, unless: FALLBACK_KEYS, roleOptions: 'fallback', replyFirst: true, observer, current: stillPressed, onObserved,
                        ...(withheld && { extra: { fallback_from: selected.map(row => list.indexOf(row)) }, resend: ['OUROBOROS_MODEL_FALLBACKS'],
                            held: fallbackConditions(tokens) }),
                        fast: fallbackFastGuard(revisions, fresh, body) });
            }
        } catch (error) { outcome = modelSaveFailure('models:fallbacks', error); }
        const words = outcome.state === 'changed_elsewhere' ? LIST_MOVED : saveWords(outcome, saved);
        if (press === latestPress) { setResult(entryResult, words); notice(words); }
        setButtonBusy(button, false);
        // The page shows the list from a read of its own, never the writer's comparison (which may be older than a
        // change that landed meanwhile). A landed write already started that read on `ouro:settings-updated`
        // (settings_main_memory.js): this press joins it. A refused or moved one forces a fresh one, since the shown
        // list may be stale; an observed write still needs it if the comparison alone saw the new list.
        if (mounted && (outcome.state !== 'observed' || shown.state !== wanted)) await read({ fresh: !landed(outcome) });
        return press === latestPress && shown.state === wanted && landed(outcome);
    };
    let pressed = null;  // where a pointer's press began: one a read replaced meanwhile lands its click on an ancestor, no one's
    const onPress = (event) => { pressed = event.target; };
    const onClick = async (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        if (event.detail && pressed && !container.contains(pressed)) return;  // never acted on as the head's door (#3345)
        if (hit('[data-models-action]')) { void refreshModelCatalog({ button: hit('[data-models-action]') }); return; }
        if (hit('[data-fallback-add]')) { if (!addButton.disabled) ctx.openSettings(`models/role/${addTarget}`, { opener: addButton }); return; }
        const head = hit('[data-entry-id]'), seen = shown;  // the list as pressed, taken before any wait (the confirm's too)
        const index = head?.dataset.entryId.startsWith('fallback/') ? Number(head.dataset.entryId.split('/')[1]) - 1 : -1;
        const move = hit('[data-fallback-move]'), remove = hit('[data-fallback-remove]');
        // Don't steal focus if the owner moved it during the read. A refused press keeps its head; a landed one hands it on.
        const canReturnFocus = () => {
            const active = container.ownerDocument?.activeElement;
            return mounted && ctx.onScreen?.(path) !== false && (!active || active === container.ownerDocument.body || head?.contains(active));
        };
        if (move) {
            const to = index + Number(move.dataset.fallbackMove);
            const done = await writeFallbacks(move, seen, (list) => { [list[index], list[to]] = [list[to], list[index]]; return list; }, 'Order saved');
            const control = inHead(move, head);
            if (canReturnFocus()) (done && control?.disabled ? head.querySelector('[data-entry-open]') : control)?.focus?.();
        } else if (remove) {
            const name = fmt('fallback {n}, {model}', { n: index + 1, model: head.querySelector('.ui-row-title')?.textContent || '' });
            if (!(await CONFIRMS.removeEntry({ name }, null, null, ctx.ask))) return;
            const done = await writeFallbacks(remove, seen, (list) => list.filter((_, i) => i !== index), 'Removed');
            if (canReturnFocus()) ((!done && inHead(remove, head)) || container.querySelector(`[data-entry-id="fallback/${index + 1}"] [data-entry-open]`)
                || [...container.querySelectorAll('[data-entry-id^="fallback/"] [data-entry-open]')].at(-1)
                || container.querySelector('[data-fallback-add]'))?.focus?.();
        } else if (head && !hit('[data-setting-door]')) {
            if (head.querySelector('[data-entry-open]')?.getAttribute('aria-disabled') === 'true') { addButton.focus(); return; }
            ctx.openSettings(`models/role/${head.dataset.entryId}`, { opener: head.querySelector('[data-entry-open]') });
        }
    };
    container.addEventListener('click', onClick);
    container.addEventListener('pointerdown', onPress, true);
    // A descriptor adopted after the rows were drawn (a model sheet's read, Read again) brands the Main and
    // fallback routes it names in place: only those meta slots change, keeping buttons and focus intact, and the
    // routes drawn from the same settings stay the ones compared, so settings changes still arrive through `read`.
    const offCatalog = watchModelCatalog(paintCatalogMeta);
    const offRules = bindModelRulesCard(container, { ctx });  // the rules and skills' own models (settings_model_rules.js)
    globalThis.window?.addEventListener('ouro:model-draft-changed', paintEditorStates);
    globalThis.window?.addEventListener('ouro:settings-page-shown', revealReturnedStatus);
    void read();
    return { unmount() {
        offStatus(); disposeMemoryMeter(); offRules();
        container.removeEventListener('click', onClick);
        container.removeEventListener('pointerdown', onPress, true);
        globalThis.window?.removeEventListener('ouro:model-draft-changed', paintEditorStates);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', revealReturnedStatus);
        mounted = false;
        forgetModelObserver('models:fallbacks', observer);
        offCatalog();
        bound.dispose(); fold?.dispose();
    } };
}

let hosts = 0;

const readModels = (ctx, { fresh = false } = {}) => ctx.readSettings({ join: !fresh, acceptedOnly: true }).catch(() => null);
const discardRead = (read, still, say) => {
    const before = settingsReadSnapshot();
    return read({ fresh: true }).then((now) => {
        if (!now && before === settingsReadSnapshot() && still()) say(STALE_DISCARD);
    });
};
const MODEL_DRAFT_CHANGED = 'ouro:model-draft-changed';
const draftChanged = () => globalThis.window?.dispatchEvent?.(new Event(MODEL_DRAFT_CHANGED));
const NOT_SAVED = { text: 'Not saved yet. Use Save to apply your changes.', tone: 'muted' };

function mountRole(container, { path, ctx }, slot, index) {
    const hostId = `settings-model-role-${++hosts}`;
    const words = wordsOf(`models:${slot === 'fallback' ? 'fallbacks' : slot}`);
    const notice = bindSaveNotice(container, ctx, path, words.name);
    const resultLine = () => container.querySelector('[data-editor-result]');
    container.innerHTML = `<p class="settings-page-lead">${escapeHtml(slot === 'main' ? MAIN_SCOPE : words.meta)}</p>
        <section class="ui-card settings-card models-role">${READ_STATE}${modelRolesHost(hostId)}</section>`;
    let dirty = false, edits = 0, saves = 0, discarded = 0, saving = null, stale = false; // `stale`: Discard's reread failed (#3345)
    let resultState = '', resultWords = {}, resultNode = null;
    const observer = {};
    const unsaved = () => dirty || editor.hasResponseDraft();
    const needsRead = () => modelNeedsRead(path);
    const paint = () => {
        container.querySelector('[data-editor-discard]')?.toggleAttribute('hidden', !unsaved());
        holdActions(container, Boolean(saving));
        if (needsRead() && !dirty) container.querySelector('[data-editor-save]')?.setAttribute('disabled', '');
        const node = resultLine();
        if (node !== resultNode) setResult(resultNode = node, resultWords);
    };
    const editor = createModelRolesEditor({ hostId, supportsScopes: doc => doc._meta?.setup_contract?.scopedModelCatalogs === true, readApiCatalog: fetchJson, mainNote: true, only: { slot, index, actions: SAVE_ROW },
        // The page's own confirming seam (the shared dialog), as its other questions use.
        askUltrafast: (facts) => confirmMainUltrafast({ ...facts, dialog: ctx.ask ? (question) => ctx.ask(question) : undefined }),
        onDrawn: paint, onChange: () => { dirty = true; edits += 1; paint(); if (!saving && resultState !== 'unknown') say(NOT_SAVED); draftChanged(); } });
    const say = (words) => { stale = words === STALE_DISCARD; setResult(resultNode = resultLine(), resultWords = words); };
    const report = (result, state) => { resultState = state; say(result); notice(result); draftChanged(); };
    let base = {}, readback = null, observed = null;
    let engineReads = 0, drawn = null;
    const draw = (settings, reset = false, force = false) => {
        if (!settings || observer.disposed || !container.isConnected || (!reset && !force
            && (drawn === settings || readback === settings))) return;
        if (needsRead() && !reset && !force && base.asRead) { paint(); return; }
        drawn = settings;
        editor.load(settings, { ...settings._meta?.setup_contract, modelSlots: slotsOf(settings).map((each) => ({ ...each, inputId: each.settingsInputId })) }, { keep: dirty, reset });
        paint();  // a kept row: still unsaved, or saved
        if (stale) say({});  // what Discard could not reread is read now
        if (settings === settingsReadSnapshot()) readback = null;
        // Missing receipt facts leave the last coherent choice on screen; they cannot rebase later typing.
        if (!dirty && (!needsRead() || reset || !base.asRead)) {
            const asRead = editor.entry(), readFallbacks = fallbackState(settings);
            const changedChoice = slot === 'fallback' ? (base.fallbackChoice ? !base.fallbackChoice(settings)
                : ['value', 'local', 'account', 'context', 'processing'].some(field => base.asRead?.[field] !== asRead?.[field]))
                : ['value', 'local', 'account', 'context', 'processing', 'tier', 'optionSource', 'accountSource', 'ultrafastWithheld']
                .some(field => base.asRead?.[field] !== asRead?.[field]);
            if (changedChoice && landed({ state: resultState })) { resultState = ''; say({}); notice(); }
            base = { asRead, readRoute: asRead && boundRoute(settings, asRead.slot), readFallbacks,
                readRetained: Boolean(editor.retainedTier()), tokens: settings._meta?.tokens || {}, optionsRead: roleOptionsRead(settings) };
        }
    };
    const offRead = onSettingsRead(draw);
    const read = (options) => readModels(ctx, options);
    const offStatus = bindReadState(container, path, read, needsRead, () => modelWritePending(path));
    const save = async () => {
        const pressed = ++saves;
        editor.noteSaveAttempt();
        // The form as pressed, taken before any wait: a read that lands meanwhile rebinds the page, never this press (#3345).
        let entry = editor.entry(), shown = { ...base, edits };
        const openedDraft = discarded;
        if (!entry || !shown.asRead || entry.errors.length) { say({ text: entry?.errors[0] || 'This role is not shown yet.', tone: 'danger' }); return; }
        const remoteUltrafast = entry.processing === 'ultrafast' && entry.optionSource.startsWith('remote:');
        // A retained tier may already be marked chosen on load. An untouched form has made no new pick.
        if (!dirty && entry.tierChosen) entry = { ...entry, tierChosen: false };
        notice();
        resultState = 'saving'; say({ text: 'Saving…' }); draftChanged();
        // Main's Ultrafast is asked for the route it is saved with: once at its choice, and here only when the model
        // or the account changed since; one stored and left as read never asks.
        let outcome = modelSaveOutcome('changed_elsewhere'), confirmedEarlier = null;
        let moved = '';  // why the save was not sent: its binding moved under this page
        const typed = () => edits !== shown.edits, stillPressed = () => !typed() && openedDraft === discarded;
        const applied = (answer, settings, proof = null) => {
            base = roleSaveBase(shown, entry, settings, answer, proof);
            if (MODEL_CONTEXT_KEY in (answer.settled || answer.wrote || {})) editor.savedWindow(base.asRead);
            dirty &&= typed();
            readback = proof && settingsReadSnapshot() !== proof ? settingsReadSnapshot() : null;
            // If a read is still needed, keep the input the owner just used. A reopened editor/Discard takes the last
            // coherent display with the read status until a complete document replaces it.
            if (!dirty && !answer.needsRead) draw(answer.newerChoice ? settingsSnapshot() : proof || settingsSnapshot(), false, true);
        };
        const compare = async () => {
            const previous = observed;
            const fresh = await readModelSettingsForWrite(path);
            if (previous !== observed) {
                confirmedEarlier = observed;
                if (!dirty && !typed()) {
                    report(sinceWords(observed, false), observed.state);
                    void read(); return null;
                }
                shown = { ...base, edits: shown.edits };
            }
            return fresh;
        };
        try {
            let comparison = null;
            if (modelWritePending(path)) {
                comparison = await compare();
                if (!comparison) return;
            }
            // A receipt for Fast on one connection cannot confirm a pick on another made while Save was pending.
            if (shown.confirmedTier && entry.processing === shown.asRead.processing
                && (entry.processing !== 'fast' || entry.optionSource === shown.asRead.optionSource)) entry = { ...entry, tierChosen: false };
            if (entry.processing === 'ultrafast' && editor.ultrafastUnasked(shown.asRead)) {
                const carry = shown.asRead.processing === 'ultrafast' && !shown.asRead.ultrafastWithheld;
                const no = carry || editor.ultrafastOffered()
                    ? !(await editor.confirmUltrafast(carry)) && { text: 'Not saved: Ultrafast was not confirmed.', tone: 'muted' }
                    : { text: `Not saved: Ultrafast is not offered for this model here. ${editor.ultrafastWords()} Choose another tier for Main, or Default.`.replace(/\s+/g, ' '), tone: 'warn' };
                if (no) { report({ ...no, tone: 'warn' }, 'refused'); return; }
            }
            const prepare = (settings) => prepareRoleSave(settings, shown, entry, {
                index, draft: editor.entry(), ultrafastUnasked: () => editor.ultrafastUnasked(shown.asRead),
            });
            let fresh = comparison || settingsReadSnapshot(), planned = fresh && prepare(fresh);
            const direct = !comparison && planned?.direct;
            if (!direct && !comparison) { fresh = await compare(); if (!fresh) return; planned = prepare(fresh); }
            const send = ({ body, moved: conflict, ultrafast, direct: _direct, ...guards } = {}, fresh) => {
                moved = conflict || '';
                if (!body) return modelSaveOutcome('changed_elsewhere');
                const onObserved = (answer, proof) => {
                    if (openedDraft !== discarded) return;
                    observed = answer;
                    applied(answer, proof, proof);
                    if (pressed === saves || (!saving && (resultState === 'unknown' || !dirty))) report(sinceWords(answer, dirty), answer.state);
                    else draftChanged();
                    if (!saving) ctx.releaseAside?.(path);
                };
                return writeModelKeys(path, body, fresh, { ...guards, ask: ctx.ask, replyFirst: true, onObserved, observer, current: stillPressed });
            };
            // A settings read can reconcile a sibling edit, but only the catalog can verify the pinned account.
            const pinnedUltrafast = planned?.ultrafast && entry.account;
            outcome = await send(planned, fresh);
            if (slot !== 'fallback' && !planned?.roleFast && !pinnedUltrafast && !remoteUltrafast && outcome.refusedBeforeWrite) {
                fresh = await compare();
                if (!fresh) return;
                planned = prepare(fresh);
                outcome = await send(planned, fresh);
            }
            if (landed(outcome) || Object.keys(outcome.settled || {}).length) {
                const proof = outcome.observedRead || (outcome.wrote ? null : fresh);
                applied(outcome, proof || fresh, proof);
            }
            if (pinnedUltrafast && !remoteUltrafast && outcome.state === 'changed_elsewhere' && !observer.disposed) {
                editor.invalidateAccountCatalog(entry);
                void refreshModelCatalog();  // refreshes the general evidence and tells the role to reread its scope
            }
        } catch (error) { outcome = modelSaveFailure(path, error); }
        // A fresh read may improve what is known, never settle a draft the writer refused. Only the landed fields rebase it.
        if (landed(outcome) || outcome.state === 'unchanged') dirty &&= typed();
        if (confirmedEarlier && outcome.state === 'unchanged') outcome = confirmedEarlier;
        if (!moved && outcome.state === 'changed_elsewhere' && dirty) moved = slot === 'fallback'
            ? 'Not saved. The fallbacks changed on another device. Discard changes to see them.'
            : 'Not saved. It changed on another device. Discard changes to see it.';
        const result = () => moved ? { text: moved, tone: 'warn' } : sinceWords(outcome, dirty && typed(), outcome.tierWarning);
        report(result(), outcome.earlierUnknown ? 'unknown' : outcome.state);
        if (remoteUltrafast && outcome.state === 'changed_elsewhere' && !observer.disposed) void catchUp(true);
        else if (!(remoteUltrafast && outcome.observedRead) && !['refused', 'unknown'].includes(outcome.state)) void read();
    };
    const onClick = (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        if (saving) return;  // the Save out answers first: none is sent behind it on its conditions, nor Discard read over the typing
        if (hit('[data-editor-save]') && (!needsRead() || dirty)) {
            saving = save().finally(() => { saving = null; paint(); ctx.releaseAside?.(path); });
            paint();
        } else if (hit('[data-editor-discard]') && settingsSnapshot()) {  // Discard can show confirmed writes even if their follow-up GET failed
            discarded += 1;
            const mine = ++edits, when = saves;
            dirty = false; readback = null; resultState = ''; say({}); notice(); draw(settingsSnapshot(), true); draftChanged();
            void discardRead(read, () => mine === edits && when === saves, say);
        }
    };
    const accountCatalog = watchAccountModelCatalog(({ firstConfirmation }) =>
        editor.refreshCatalogs({ subscriptionsOnly: true, joinPending: firstConfirmation }));
    let reading = null, shownOnce = false;
    // The shell announces the first opening as it mounts. Join that read; on return or reconnect
    // read settings again even if a catalog from the previous showing is still answering.
    const catchUp = (force = false) => (reading ||= read().then(() => {
        if (!container.isConnected) return;
        const mine = ++engineReads;
        void readRemoteEngines({ settings: settingsReadSnapshot() }).then(list => {
            if (mine === engineReads && container.isConnected) editor.adoptRemoteEngines(list);
        });
        accountCatalog.arm();
        void editor.refreshCatalogs({ force });
    }).finally(() => { reading = null; }));
    const onShown = (event) => {
        if (event.detail?.path !== path) return;
        if (ctx.onScreen?.(path) !== false) notice();
        draw(settingsSnapshot());  // includes what a Save proved while this role was away
        void catchUp(shownOnce);
        shownOnce = true;
    };
    container.addEventListener('click', onClick);
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    editor.mount();
    draw(settingsSnapshot());
    void catchUp();
    return { unsaved: () => Boolean(saving) || unsaved(), saveStatus: () => editorStatus(resultState, unsaved()), unmount() {
        forgetModelObserver(path, observer);
        offRead(); offStatus();
        container.removeEventListener('click', onClick);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        accountCatalog.dispose();
        editor.destroy();
    } };
}

// The Source select's group for what installed skills offer. Their names are their authors', never translated.
function skillOptions(listed) {
    if (!listed.length) return '';
    const option = (item) => {
        const name = skillName(item, listed);
        const words = item.status === 'unavailable' ? fmt('{name} (not available)', { name }) : name;
        return `<option value="${escapeHtml(item.id)}" data-i18n-authored>${escapeHtml(words)}</option>`;
    };
    return `<optgroup label="${escapeHtml(fmt('From skills'))}">${listed.map(option).join('')}</optgroup>`;
}

// A skill's source in the preview: whether it can be used, why not, and where each query would go. The composed
// sentences carry its name and destination, so they are said here and the overlay leaves them as they are.
function skillPreview(found, listed) {
    const said = (template, params) => `<span data-i18n-fmt="websearch">${escapeHtml(fmt(template, params))}</span>`;
    const name = skillName(found, listed), recipient = String(found.recipient || '');
    const reason = escapeHtml(hostReason(String(found.reason || '')));
    const where = (template) => (recipient ? said(template, { recipient }) : '');
    const lines = found.status === 'ready' ? [said('Uses {name}.', { name }), where('Web search queries go to {recipient}.')]
        : found.status === 'needs_confirmation'
            ? [said('Save asks you to confirm {name}.', { name }), reason,
                where('Web search queries would then go to {recipient}.')]
            : [said('{name} is not available.', { name }), reason];
    return lines.filter(Boolean).join(' ');
}

/* A skill's search source gets queries only after the owner confirms its destination. A saved approval still applies
   when returning to that source with the same publication and address. `resend` writes an unchanged Source again. */
async function approveSkillSource(backend, stored, listed, ask, signal, onScreen) {
    if (!isSkillSource(backend)) return {};
    let data = null;
    try { data = await apiClient.webSearchPreview({ backend }); } catch { /* said below */ }
    const found = data?.extension_source;
    if (found?.id !== backend) return { refused: String(data?.error || tx('The search source could not be checked. Try again.')) };
    const switching = backend !== stored, name = skillName(found, listed), why = tx(hostReason(String(found.reason || '')));
    if (found.status === 'ready') return {};
    if (found.status !== 'needs_confirmation') {
        return switching ? { refused: why || fmt('{name} is not available.', { name }) } : {};
    }
    if (!found.recipient || !found.confirmation_token) {
        return { refused: why || fmt('{name} cannot be confirmed now.', { name }) };
    }
    if (signal.aborted || !onScreen()) return { deferred: true };
    // The recipient shows no more than the host: the words say the answer covers the whole address. A second
    // confirmation says what changed, since a changed hidden part leaves the recipient reading the same.
    const changed = String(found.reason || ''), recipient = String(found.recipient);
    const confirmed = await ask({ titleParams: { name }, signal, confirmLabel: 'Confirm and save', ...(changed
        ? { title: 'Confirm {name} again?',
            body: '{reason} Each web search query goes to {recipient}. You confirm the full address, including any part not shown.',
            bodyParams: { reason: changed, recipient } }
        : { title: 'Send web search queries to {name}?',
            body: 'Each web search query goes to {recipient}. You confirm the full address, including any part not shown.',
            bodyParams: { recipient } }) });
    if (!confirmed) return { refused: tx('Confirmation was cancelled.') };
    return { token: String(found.confirmation_token), resend: !switching };
}

/** Web search's page: its source and model with their own Save, and the sources a search would try, in order. */
function mountWebSearch(container, { path, ctx }) {
    const [sourceKey, modelKey] = settingsKeys;
    const id = 'models:websearch', observer = {};
    const lifetime = new AbortController(); observer.signal = lifetime.signal;  // ends an open question with the page
    const onScreen = () => container.isConnected && ctx.onScreen?.(path) !== false;
    const notice = bindSaveNotice(container, ctx, path, 'Web search');
    container.innerHTML = `<p class="settings-page-lead">${escapeHtml(wordsOf('models:websearch').meta)}</p>
        <section class="ui-card settings-card models-role">${READ_STATE}<div class="models-form">
            <label class="ui-field"><span>Source</span><select id="s-websearch-source" class="ui-control">${BUILT_IN_OPTIONS}</select>
                <span class="ui-field-help" data-websearch-model-unused hidden></span></label>
            <label class="ui-field"><span>Model</span><input id="s-websearch-model" class="ui-control" type="text" placeholder="Recommended for each source" autocomplete="off" spellcheck="false">
                <span class="ui-field-help" data-websearch-model-help>Only the built-in web search uses it. Empty follows the model Ouroboros recommends for each source.</span></label>
            <label class="ui-field" hidden><span>Key</span><select id="s-websearch-key" class="ui-control" hidden></select>
                <span class="ui-field-help">DeepSeek search takes no model: choose the key it uses.</span></label>
            <label class="ui-field" hidden><span>Processing</span>
                ${processingSelectHtml('id="s-websearch-processing" disabled', '')}
                <span class="ui-field-help" data-search-connection></span></label></div>
            <div class="ui-field-help" data-websearch-preview role="status"></div>
            ${SAVE_ROW}</section>`;
    const [source, model, preview, save, discard] = ['#s-websearch-source', '#s-websearch-model', '[data-websearch-preview]', '[data-editor-save]', '[data-editor-discard]'].map((selector) => container.querySelector(selector));
    const modelUnused = container.querySelector('[data-websearch-model-unused]'), modelField = model.closest('label');
    // DeepSeek takes no model: under it the Key field, with its own help, stands in for Model (owner decision, 11 Nov 2026).
    const key = container.querySelector('#s-websearch-key');
    const tierKey = MODEL_PROCESSING_PREFERENCES_KEY;
    const processing = container.querySelector('#s-websearch-processing');
    const connection = container.querySelector('[data-search-connection]');
    let offered = null, picked = null;
    // Search resolves Auto on the server. Bind a choice to the displayed leg until Save or Discard.
    const offerTier = data => {
        if (picked) return;
        offered = dirty ? null : searchTierOffer(drawn, data, source.value, savedModel, readTokens);
        processing.closest('label').hidden = !offered;
        if (!offered) return;
        const { tier, spare } = offered, inactive = Boolean(offered.withheld || spare);
        writeHtml(processing, optionsOf(processingSelectHtml('', tier, { withheld: inactive, ...(spare && { choices: [] }) })));
        Object.assign(processing, { value: inactive ? 'withheld' : tier, disabled: Boolean(saving) });
        sayConnection(inactive);
    };
    const sayConnection = (inactive) => { connection.textContent = searchTierWords(offered, inactive, apiProviderLabel(offered.id, searchKeys.providerProfiles, searchKeys.connections)); };
    let searchKeys = {};  // the DeepSeek keys of Accounts the Key select offers
    let dirty = false, edits = 0, saves = 0, discarded = 0, saving = null, stale = false;  // `stale`: Discard's reread failed (#3345)
    let resultState = '', observed = null, acknowledged = null;
    const needsRead = () => modelNeedsRead(id);
    let previews = 0;  // the newest preview read; the same words keep their nodes, and an open Details stays open (DESIGN "A repaint keeps the reading place")
    const paintReadState = (settings = null) => {
        const unread = settings ? '' : settingsReadMessage();
        holdActions(container, Boolean(saving));  // held while a Save is out, else released; unread stays disabled in the same paint
        [source, model, key, ...(saving ? [] : [save, discard])].forEach((control) => { control.disabled = Boolean(unread); });
        if (picked) source.disabled = model.disabled = key.disabled = true;
        processing.disabled = Boolean(unread || saving || !offered);
        if (needsRead() && !dirty) save.disabled = true;
        preview.hidden = Boolean(unread);
    };
    // Keep shown text and installed spelling separate, including a deliberate re-entry of a legacy bare Anthropic ID.
    let asRead = null, readTokens = {}, savedModel = '', modelEdited = 0;
    const draft = () => ({ [sourceKey]: source.value, [modelKey]: model.value.trim() });
    const selection = (choice = draft(), modelEdit = modelEdited, base = asRead, wire = savedModel) => {
        const backend = choice[sourceKey], text = choice[modelKey];
        const explicit = modelEdit || backend !== base?.[sourceKey];
        return { backend, model: explicit && backend === 'anthropic' && text && !text.includes('/') && !text.includes('::')
            ? `anthropic::${text}` : !modelEdit && text === base?.[modelKey] ? wire : text };
    };
    // A skill's source takes no model: the Model field stands aside and its saved words stay for the built-in sources.
    const syncFields = () => {
        syncSearchKey(source, model, key, searchKeys);
        const skill = isSkillSource(source.value);
        if (skill) model.hidden = true;
        modelField.hidden = model.hidden;
        modelUnused.hidden = !skill;
        if (skill) writeText(modelUnused, savedModel ? 'This source takes no model. Your saved model is kept.' : 'This source takes no model.');
    };
    // Built-in sources first, then skills'. A drafted or saved skill source stays listed when its skill is gone, so a
    // read never moves the search somewhere else.
    const paintSources = (settings) => {
        const chosen = source.value, listed = [...skillSources(settings)];
        for (const each of [chosen, normalizeSearchSource(settings[sourceKey])]) {
            if (isSkillSource(each) && !listed.some((item) => item.id === each)) listed.push({ id: each, status: 'unavailable' });
        }
        if (writeHtml(source, `${BUILT_IN_OPTIONS}${skillOptions(listed)}`)) source.value = chosen;
    };
    const showPreview = async () => {
        const mine = ++previews;
        if (picked) return;
        if (dirty || needsRead() || (offered && [...settingsKeys, tierKey].some(k => offered.tokens[k] !== readTokens[k]))) offerTier(null);
        if (needsRead() && !dirty) { writeText(preview, ''); return; }
        try {
            const choice = selection(), skill = isSkillSource(choice.backend);
            // A skill source takes no model, so under one only a drafted source asks about something not saved.
            const drafted = dirty && (choice.backend !== asRead?.[sourceKey] || (!skill && choice.model !== savedModel));
            const data = await apiClient.webSearchPreview(!drafted ? {} : skill ? { backend: choice.backend } : choice);
            if (mine !== previews) return;
            offerTier(data);
            if (data?.extension_source) { writeHtml(preview, skillPreview(data.extension_source, skillSources(drawn))); return; }
            const open = preview.querySelector('details')?.open, { main, details } = data?.error ? { main: String(data.error) } : searchPreviewWords(data);
            if (writeHtml(preview, `${data?.error ? `<span data-i18n-authored>${escapeHtml(main)}</span>` : escapeHtml(main)}${details ? ` <details class="ui-disclosure"><summary>Details</summary>${escapeHtml(details)}</details>` : ''}`) && open) preview.querySelector('details')?.setAttribute('open', '');
        } catch { if (mine === previews) { offerTier(null); writeText(preview, 'Search routes could not be checked. Your choices are kept.'); } }
    };
    const adopt = (settings, reset = false, refresh = true) => {
        if (!settings) { source.value = ''; paintReadState(); return; }
        // A typed choice stays, one begun while this read was pending too; the routes it would take and the keys of
        // Accounts (where the Key select's pointer leads) are read again for it. Only the first read fills the fields
        // under typing, so a Save never writes a Source the owner was not shown.
        paintSources(settings);
        if (reset || !asRead || (!dirty && !needsRead())) {
            const backend = normalizeSearchSource(settings[sourceKey]) || 'auto', text = String(settings[modelKey] || '');
            if (acknowledged && (acknowledged[0] !== backend || acknowledged[1] !== text)) { resultState = ''; acknowledged = null; say({}); notice(); }
            if (source.value !== backend) source.value = backend;
            if (model.value !== text) model.value = text;
            [asRead, readTokens, savedModel] = [draft(), { ...settings._meta?.tokens }, model.value];
        }
        const profiles = settings?._meta?.setup_contract?.providerProfiles || {};
        searchKeys = { connections: apiConnections(settings, profiles), providers: configuredApiProviders(settings, profiles),
            providerProfiles: profiles };
        syncFields();
        paintReadState(settings);
        if (refresh) void showPreview();
    };
    const read = (options) => readModels(ctx, options);
    let drawn;
    const follow = (settings) => { if (container.isConnected) { if (settings !== drawn && stale) say({}); adopt(drawn = settings); } };
    const say = (words) => { stale = words === STALE_DISCARD; setResult(container.querySelector('[data-editor-result]'), words); };
    const edited = () => { dirty = true; edits += 1; syncFields();
        discard.hidden = false; paintReadState(drawn); if (!saving && resultState !== 'unknown') say(NOT_SAVED); draftChanged(); void showPreview(); };
    const write = async () => {
        const press = ++saves;
        notice();
        acknowledged = null;
        resultState = 'saving'; say({ text: 'Saving…' }); draftChanged();
        const pressed = edits, wanted = draft(), tierPick = picked, openedDraft = discarded, previous = observed, stillPressed = () => edits === pressed && openedDraft === discarded;
        let modelEdit = modelEdited;
        let was = asRead, bound = readTokens, priorModel = savedModel;
        let outcome;
        try {
            const fresh = await readModelSettingsForWrite(id);
            if (previous !== observed) {
                if (!dirty && edits === pressed) {
                    resultState = observed.answer.state;
                    say(sinceWords(observed.answer, false));
                    draftChanged(); void read(); return;
                }
                if (modelEdit <= observed.pressed) modelEdit = 0;
                [was, bound, priorModel] = [asRead, readTokens, savedModel];
            }
            const selected = { ...wanted, [modelKey]: selection(wanted, modelEdit, was, priorModel).model };
            const { touched, clash } = searchChanges(selected, was, priorModel, fresh);
            // A skill's source gets queries only once its destination is confirmed, when chosen or saved again.
            const stored = normalizeSearchSource(fresh[sourceKey]);
            const approval = !tierPick && !clash && (touched.includes(sourceKey) || selected[sourceKey] === stored)
                ? await approveSkillSource(selected[sourceKey], stored, skillSources(fresh), ctx.ask || openConfirmDialog, lifetime.signal, onScreen) : {};
            if (approval.deferred) {
                resultState = modelWritePending(id) ? 'unknown' : '';
                say(resultState ? saveWords({ state: resultState }) : dirty ? NOT_SAVED : {});
                draftChanged(); return;
            }
            // A confirmed source that did not change is written again, alone, so the owner writer takes the confirmation.
            const changed = approval.resend ? [sourceKey] : touched;
            const body = Object.fromEntries(changed.map(key => [key, selected[key]]));
            const backend = body[sourceKey] ?? stored;
            // Rebase only the pressed fields, never a neighbour still shown as before, nor later typing.
            const applied = (answer, proof) => {
                if (landed(answer)) acknowledged = [normalizeSearchSource(proof?.[sourceKey] ?? backend), proof?.[modelKey] ?? body[modelKey] ?? fresh[modelKey] ?? ''];
                asRead = { ...asRead, ...Object.fromEntries(changed.map((key) => [key, wanted[key]])) };
                readTokens = { ...readTokens, ...Object.fromEntries(changed.map((key) => [key, answer.token?.[key] ?? fresh._meta?.tokens?.[key]])) };
                if (modelKey in body) savedModel = body[modelKey];
                // Under a skill's source the hidden Model can still hold words drafted for another source. Unless
                // typed since the press, it takes the saved model now: a later read may be slow or fail.
                if (isSkillSource(backend) && modelEdited <= pressed) {
                    const kept = String(proof?.[modelKey] ?? fresh[modelKey] ?? '');
                    model.value = isSkillSource(source.value) ? kept : searchModelAfterSourceSwitch(source.value, kept);
                    asRead = { ...asRead, [modelKey]: kept };
                    readTokens = { ...readTokens, [modelKey]: (proof || fresh)._meta?.tokens?.[modelKey] };
                    savedModel = kept;
                    syncFields();
                }
                if (modelEdited <= pressed) modelEdited = 0;
                if (tierPick && tierPick === picked) { picked = null; offerTier(null); }
                dirty &&= edits !== pressed; discard.hidden = !dirty;
                // Recovery already read the full pair. Once clean, show its actual peer and bind both tokens,
                // even if the display refresh fails. The usual preview/read path still owns its requests.
                if (proof && !dirty && container.isConnected) adopt(proof, true, false);
            };
            const onObserved = (answer, proof) => {
                if (openedDraft !== discarded) return;
                observed = { answer, pressed };
                applied(answer, proof);
                if (press === saves || (!saving && (resultState === 'unknown' || !dirty))) { notice(); resultState = answer.state; say(sinceWords(answer, dirty)); }
                draftChanged();
                if (!saving) ctx.releaseAside?.(path);
            };
            outcome = await writeSearch(id, body, fresh, { ask: ctx.ask, onObserved, observer, current: stillPressed, tierPick, approval, clash, bound });
            // A read can show that the source is ready without establishing which confirmation took effect.
            if (approval.resend && outcome.observed) outcome = modelSaveOutcome('unknown');
            if (landed(outcome) || outcome.state === 'unchanged') {
                applied(outcome, outcome.observedRead || (outcome.newerChoice ? settingsSnapshot() : null));
            }
            if (previous !== observed && outcome.state === 'unchanged') {
                outcome = observed.answer;
                if (!dirty && container.isConnected) adopt(fresh, true, false);
            }
        } catch (error) { outcome = modelSaveFailure(id, error); }
        const words = outcome.state === 'changed_elsewhere'
            ? { text: dirty ? 'Not saved. It changed on another device. Discard changes to see it.' : 'Not saved. It changed on another device.', tone: 'warn' }
            : sinceWords(outcome, dirty && edits !== pressed, outcome.tierWarning);
        resultState = outcome.earlierUnknown ? 'unknown' : outcome.state;
        say(words); notice(words);
        if (landed(outcome) && !dirty) void showPreview();
        if (!['refused', 'unknown'].includes(outcome.state)) void read();
        draftChanged();
    };
    const onClick = (event) => {
        if (saving) return;  // the Save out answers first: none is sent behind it on its conditions, nor Discard read over the typing
        if (event.target.closest?.('[data-editor-discard]') && settingsSnapshot()) {
            discarded += 1;
            const mine = ++edits, when = saves;
            dirty = false; picked = null; resultState = ''; acknowledged = null; modelEdited = 0; discard.hidden = true;
            say({}); notice(); adopt(settingsSnapshot(), true); draftChanged();
            return void discardRead(read, () => mine === edits && when === saves, say);
        }
        if (!event.target.closest?.('[data-editor-save]') || (needsRead() && !dirty)) return;
        saving = write().finally(() => { saving = null; paintReadState(settingsReadSnapshot()); ctx.releaseAside?.(path); });
        processing.disabled = true;
        holdActions(container, true);
        return saving;
    };
    const onShown = (event) => {
        if (event.detail?.path !== path) return;
        if (ctx.onScreen?.(path) !== false) notice();
        if (settingsSnapshot() !== drawn) follow(settingsSnapshot());
        void read();
    };
    // Leaving DeepSeek drops only the key spelling written for it; the Key select spells the chosen one. A skill's
    // source takes no model and leaves the field's words as they are.
    const editModel = (text) => { if (model.value !== text) { model.value = text; modelEdited = edits + 1; } edited(); };
    const onSource = () => editModel(isSkillSource(source.value) ? model.value : searchModelAfterSourceSwitch(source.value, model.value));
    const onKey = () => editModel(searchModelForKey(key.value, model.value));
    const onModel = () => { modelEdited = edits + 1; edited(); };
    const onTier = () => {
        if (!offered || processing.disabled || processing.value === 'withheld') return;
        picked = { ...offered, value: processing.value };
        sayConnection(false); edited();
    };
    processing.addEventListener('change', onTier);
    source.addEventListener('change', onSource);
    key?.addEventListener('change', onKey);
    model.addEventListener('input', onModel);
    container.addEventListener('click', onClick);
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    follow(settingsSnapshot());
    const offRead = onSettingsRead(follow), offStatus = paintWithRow('models:websearch', () => { if (!asRead) paintReadState(); });
    const offRetry = bindReadState(container, path, read, needsRead, () => modelWritePending(id));
    void read();
    return { unsaved: () => Boolean(saving) || dirty, saveStatus: () => editorStatus(resultState, dirty), unmount() {
        discarded += 1;
        lifetime.abort();
        forgetModelObserver(id, observer);
        processing.removeEventListener('change', onTier);
        source.removeEventListener('change', onSource); key?.removeEventListener('change', onKey); model.removeEventListener('input', onModel);
        offRead(); offStatus(); offRetry(); ++previews; container.removeEventListener('click', onClick); globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
    } };
}

registerSettingsPage('models', {
    title: (path) => {
        const [, , slot, n] = path.split('/');
        return !slot ? 'Models' : slot === 'fallback' ? `Fallback model ${n || ''}`.trim() : `${wordsOf(`models:${slot}`).name.replace(/ model$/, '')} model`;
    },
    mount: (container, page) => {
        const [, , slot, n] = page.path.split('/');
        return !slot ? mountModels(container, page) : slot === 'websearch' ? mountWebSearch(container, page)
            : mountRole(container, page, slot, slot === 'fallback' ? Math.max(0, Number(n || 1) - 1) : 0);
    },
});
