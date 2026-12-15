/** Settings › Models › Auto in Main (docs/DESIGN.md "Settings"): for a new request in Main without a model of its own, an
 *  evaluator chooses which model answers: Routine or Complex, or Simple where the owner gave Simple a model (an empty
 *  Simple is no third tier and is not sent). Off until the owner turns it on; a model the owner chooses comes first,
 *  and turning it off returns Main to its own model with the routes kept. The whole page is one setting,
 *  `OUROBOROS_AUTO_ROUTE` (`autoRouteOf`): the switch writes it at once, the routes have their own Save, and each
 *  write sends the whole value on a fresh read under its token, so neither undoes the other; a Save marks saved only the
 *  edits it sent, and one made while it was in flight stays as typed. The routes are the shared
 *  model pickers, one per route, offering this computer's subscription sources alone and, for the Evaluator, the API
 *  keys that can send with their own models (autoKeySource), as the server accepts; the setting holds a route alone, so no
 *  account, window or tier is offered here. A saved route is never replaced by the page. */
import { AUTO_ROUTE_FIELDS, AUTO_ROUTE_KEY, AUTO_ROUTE_OPTIONAL, MODEL_CONTEXT_KEY, autoKeyModelProblem, autoKeySource, autoRouteOf, autoSourceProblem } from './model_role_values.js';
import { SAVE_ROW, createModelRolesEditor, modelRolesHost, saveWords } from './model_roles.js';
import { KEY_PROBLEM_WORDS, MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, parseModelSource, routeKeyProblem } from './route_editor_primitives.js';
import { watchAccountModelCatalog } from './settings_catalog.js';
import { CODECS, WRITERS, bindSettingRows, commitSetting, landed, readSettings, setButtonBusy, settingsRow } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { setResult } from './ui_primitives.js';

const PAGE = 'models/auto';
const ROLES = {
    evaluator: { label: 'Evaluator', note: 'Chooses which model below answers and how deeply it reasons, and does not answer you. It is sent only your current request, never the chat history. If it cannot choose, Main answers without a paid fallback, or Complex where Main itself is paid; no other evaluator is tried. One of your API keys can serve here too, with any text model, paid per request.' },
    simple: { label: 'Simple', note: 'Optional. Answers only what is self-evident and without risk, such as a greeting or a one-line fact. With no model here, the evaluator chooses between Routine and Complex alone.' },
    routine: { label: 'Routine', note: 'Answers everyday requests: a question, a lookup, a small well-defined edit.' },
    complex: { label: 'Complex', note: 'Answers design, debugging, research and multi-step work, and every request the evaluator is unsure about.' },
};
const optional = (field) => AUTO_ROUTE_OPTIONAL.includes(field);
// What is sent: an optional route left empty is no tier, so it is left out (auto_route.normalize_auto_route).
const stored = (value) => Object.fromEntries(Object.entries(value).filter(([field, route]) => route || !optional(field)));

CODECS.autoRouteEnabled = { read: (settings) => (settings ? autoRouteOf(settings).enabled : undefined) };
CODECS.autoRoute = { read: (settings) => (settings ? autoRouteOf(settings) : undefined), body: (value) => ({ [AUTO_ROUTE_KEY]: stored(value) }) };

const SWITCH_ROW = { id: AUTO_ROUTE_KEY, keys: [AUTO_ROUTE_KEY], page: PAGE, name: 'Choose a model for each request',
    meta: 'Off by default: the Main model answers. A model you choose yourself always comes first.',
    control: { kind: 'switch' }, codec: 'autoRouteEnabled', writer: 'autoRoute' };
const ROUTES_ROW = { id: `${AUTO_ROUTE_KEY}#routes`, keys: [AUTO_ROUTE_KEY], page: PAGE, name: 'Models', meta: '',
    control: { kind: 'custom' }, codec: 'autoRoute', writer: 'generic' };

const refused = (message) => ({ state: 'refused', effect: 'now', withheld: '', message, code: '' });
const tokenOf = (settings) => settings._meta?.tokens?.[AUTO_ROUTE_KEY] || '';

/** The switch: `enabled` alone changes, beside the routes as a fresh read has them. It never turns on without the
 *  evaluator, routine and complex routes; Simple may stay empty. */
WRITERS.autoRoute = async (row, enabled, options = {}) => {
    let fresh;
    try { fresh = await readSettings(); } catch (error) { return refused(error?.message || String(error)); }
    const next = { ...autoRouteOf(fresh), enabled: Boolean(enabled) };
    if (next.enabled && AUTO_ROUTE_FIELDS.some((field) => !next[field] && !optional(field))) return refused('Choose and save the Evaluator, Routine and Complex models first.');
    const wrong = next.enabled && AUTO_ROUTE_FIELDS.map((field) => routeRefusal(field, next[field], fresh)).find(Boolean);
    if (wrong) return refused(wrong);
    const outcome = await WRITERS.generic({ ...row, codec: 'autoRoute' }, next, { ...options, ifUnchanged: tokenOf(fresh) });
    return { ...outcome, new: next };  // what the settings document holds now is the whole value, not the switch's
};

// Why a route cannot be saved, '' when it can: the picker offers none of these, so only a typed or an older route is refused.
// `settings`: a read that must hold the key of a metered route, for a new choice and for the switch. `editor`: the picker
// of a new choice, which the engine's own lists must name; a list that is not read confirms nothing.
function routeRefusal(field, value, settings = null, editor = null) {
    if (!value && optional(field)) return '';  // no third tier
    const { source, model, valid } = parseModelSource(value);
    if (valid === false) return `${ROLES[field].label}: this model’s address cannot be read. Choose it again.`;
    if (autoKeySource(field, source)) {  // no engine lists it: its spelling and its key are what can be checked
        const wrong = autoKeyModelProblem(source, model) ? autoKeyModelProblem(source, model)
            : settings ? KEY_PROBLEM_WORDS[routeKeyProblem(value, settings)] : '';
        return wrong ? `${ROLES[field].label}: ${wrong}` : '';
    }
    const declared = editor ? editor.sourceDeclared(source) : null;
    const problem = autoSourceProblem(field, source, declared)
        || (editor && declared === null ? 'the list of subscription sources is not read, so a new choice cannot be checked. Press Read again, then Save.' : '')
        || (editor && !editor.modelListed() ? 'this model is not confirmed by its source’s list. Choose one from the list, or press Read again if it could not be read.' : '');
    return problem && `${ROLES[field].label}: ${problem}`;
}

let hosts = 0;

function mountAutoRoute(container, { path, ctx }) {
    const hostId = `settings-auto-route-${++hosts}`;
    container.innerHTML = `<p class="settings-page-lead">For each new request in Main, an evaluator decides which model answers: Routine or Complex, or Simple once you give it a model. The models that answer are subscription models on this computer.</p>
        <section class="ui-card settings-card"><div class="settings-rows">${settingsRow(SWITCH_ROW)}</div></section>
        <section class="ui-card settings-card"><h3 class="settings-card-title">Models</h3>
            ${AUTO_ROUTE_FIELDS.map((field) => modelRolesHost(`${hostId}-${field}`)).join('')}
            ${SAVE_ROW}</section>`;
    const bound = bindSettingRows(container, { rows: [SWITCH_ROW], ask: ctx.ask });
    const discard = container.querySelector('[data-editor-discard]');
    const say = (words) => setResult(container.querySelector('[data-editor-result]'), words);
    const touched = new Set();  // the pickers holding unsaved edits
    const edits = new Map();  // each picker's count of edits: a Save clears only the ones it sent and nothing typed since
    // Each route as read before its edit began (an untouched one follows every read): a Save writes only the routes changed from it.
    let asRead = null;
    let shown = null;  // the settings the pickers were last drawn from, their keys included
    // Each picker is one role that must hold a model (`main`): it follows no other role and has no Local box here.
    const pickers = AUTO_ROUTE_FIELDS.map((field) => [field, createModelRolesEditor({ hostId: `${hostId}-${field}`, showContext: false, accounts: false, autoSources: field,
        supportsScopes: (doc) => doc._meta?.setup_contract?.scopedModelCatalogs === true,
        onChange: () => { touched.add(field); edits.set(field, (edits.get(field) || 0) + 1); discard.hidden = false; say({}); } })]);
    const drawn = () => Object.fromEntries(pickers.map(([field, editor]) => [field, editor.collect()[field] || '']));
    const typing = () => touched.size && container.contains(globalThis.document?.activeElement);
    // A picker the owner is in is never redrawn under them, edited or not: its value is sent only once edited.
    const focusedIn = (field) => { const at = globalThis.document?.activeElement;
        return Boolean(at && globalThis.document?.getElementById?.(`${hostId}-${field}`)?.contains?.(at)); };
    const read = async ({ discarding = false } = {}) => {
        let settings;
        try { settings = await ctx.readSettings(); } catch { return; }  // the page keeps what it shows
        const busy = typing();  // the pickers holding edits stay exactly as they are while the owner types; the rest follow
        // Not redrawn now: an edited picker while the owner types, and the one the owner is in. Each keeps the baseline
        // it shows, so an edit made there is measured from what the owner saw.
        const held = (field) => !discarding && (focusedIn(field) || (busy && touched.has(field)));  // Discard redraws all
        shown = settings;
        const kept = AUTO_ROUTE_FIELDS.filter((field) => (touched.has(field) || held(field)) && asRead && field in asRead);
        asRead = { ...autoRouteOf(settings), ...Object.fromEntries(kept.map((field) => [field, asRead[field]])) };
        if (!touched.size) discard.hidden = true;
        const typed = touched.size ? drawn() : {};
        // Main's own choices say nothing of these routes. Unsaved routes stay as typed; the others and the sources around them follow the read.
        const document = { ...settings, [MODEL_ACCOUNTS_KEY]: {}, [MODEL_CONTEXT_KEY]: {}, [MODEL_PROCESSING_PREFERENCES_KEY]: {}, USE_LOCAL_MAIN: false,
            _meta: { ...settings._meta, main_connection_choice: [] }, ...asRead, ...Object.fromEntries([...touched].map((field) => [field, typed[field]])) };
        for (const [field, editor] of pickers) {
            if (held(field) || (touched.has(field) && !document[field])) continue;  // also a source chosen, its model not yet
            editor.load(document, { providerProfiles: settings._meta?.setup_contract?.providerProfiles || {},
                modelSlots: [{ slot: 'main', settingKey: field, inputId: `${hostId}-${field}-model`, ...ROLES[field] }] });
        }
    };
    const save = async (button) => {
        const draft = asRead && drawn();
        const sent = new Map([...touched].map((field) => [field, edits.get(field)]));  // the edits this Save carries
        // An empty Simple is no third tier, not a missing model: it is neither checked nor marked.
        const checked = pickers.filter(([field]) => !optional(field) || draft?.[field]);
        checked.forEach(([, editor]) => editor.noteSaveAttempt());
        // A new choice must be in the engine's lists as read now; a route already saved stays, its problem said under its field.
        const wrong = !draft ? 'The models are not shown yet.' : checked.flatMap(([field, editor]) => [...editor.validateAll(),
            draft[field] === asRead[field] ? routeRefusal(field, draft[field]) : routeRefusal(field, draft[field], shown, editor)]).find(Boolean);
        if (wrong) { say({ text: wrong, tone: 'danger' }); return; }
        setButtonBusy(button, true);
        let outcome, fresh = null;
        const base = asRead;
        // Only an edit is sent: a picker no edit holds is never written, whatever it still shows.
        const changed = AUTO_ROUTE_FIELDS.filter((field) => touched.has(field) && draft[field] !== base[field]);
        try {
            fresh = await ctx.readSettings();
            const now = autoRouteOf(fresh);
            const next = { ...now, ...Object.fromEntries(changed.map((field) => [field, draft[field]])) };
            const state = changed.some((field) => now[field] !== base[field] && now[field] !== draft[field]) ? 'changed_elsewhere'
                : AUTO_ROUTE_FIELDS.every((field) => next[field] === now[field]) ? 'unchanged' : '';
            outcome = state ? { ...refused(''), state } : await commitSetting(ROUTES_ROW, next, { ifUnchanged: tokenOf(fresh), ask: ctx.ask });
        } catch (error) { outcome = refused(error?.message || String(error)); }
        if (landed(outcome) || ['changed_elsewhere', 'unchanged'].includes(outcome.state)) {
            // A route edited while this Save was in flight stays as typed and unsaved, measured from what was saved.
            if (landed(outcome)) asRead = { ...asRead, ...Object.fromEntries(changed.map((field) => [field, draft[field]])) };
            sent.forEach((count, field) => { if (edits.get(field) === count) touched.delete(field); });
            // One typed after this Save met another device's change, up to the end of the read below, is measured from the
            // document that conflict was read as (the write's own read after a refusal, else this Save's): any change
            // elsewhere after it is still one.
            const seen = landed(outcome) ? null : autoRouteOf(outcome.read || fresh);
            await read();
            if (seen) asRead = { ...asRead, ...Object.fromEntries([...touched].map((field) => [field, seen[field]])) };
        }
        setButtonBusy(button, false);
        const words = saveWords(outcome);
        say(landed(outcome) && touched.size ? { ...words, text: `${words.text}. A change made while saving is not saved yet.` } : words);
    };
    const onClick = (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        if (hit('[data-editor-save]')) void save(hit('[data-editor-save]'));
        else if (hit('[data-editor-discard]')) { touched.clear(); say({}); void read({ discarding: true }); }
    };
    const refresh = (options) => pickers.forEach(([, editor]) => { void editor.refreshCatalogs(options); });
    const accountCatalog = watchAccountModelCatalog(({ firstConfirmation }) => refresh({ subscriptionsOnly: true, joinPending: firstConfirmation }));
    let reading = null, shownOnce = false;
    // The shell announces the first opening as it mounts: that joins the read below, a return reads again.
    const catchUp = (force = false) => (reading ||= read().then(() => { accountCatalog.arm(); refresh({ force }); }).finally(() => { reading = null; }));
    const onShown = (event) => {
        if (event.detail?.path !== path) return;
        void catchUp(shownOnce);
        shownOnce = true;
    };
    // A switch confirmed only by a later read leaves its own on or off in the held document: the next read restores it.
    const onSaved = (event) => { if (event.detail?.row === SWITCH_ROW.id) void ctx.readSettings().catch(() => {}); };
    container.addEventListener('click', onClick);
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    globalThis.window?.addEventListener('ouro:settings-updated', onSaved);
    pickers.forEach(([, editor]) => editor.mount());
    void catchUp();
    return { unsaved: () => touched.size > 0, unmount() {
        container.removeEventListener('click', onClick);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        globalThis.window?.removeEventListener('ouro:settings-updated', onSaved);
        accountCatalog.dispose();
        pickers.forEach(([, editor]) => editor.destroy());
        bound.dispose();
    } };
}

registerSettingsPage(PAGE, { title: 'Auto in Main', mount: mountAutoRoute });
