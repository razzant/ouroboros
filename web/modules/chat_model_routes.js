// What the composer's Model capsule knows (DESIGN "Composer owner controls"), as data: the room's choice, the
// sources that can lead a work and their models as the catalog lists them, one row per (source, model), and a search
// across them. composer_model.js draws it. The catalog suggests and never admits: a saved or typed route no catalog
// lists stays a route of its own source, never dropped or rewritten. A route's identity is its whole string, source
// included, so one model through two sources is two rows.
import {
    API_PROVIDER_ORDER, apiBareLabel, apiProviderLabel, cacheWriteWords, composeModelSource, connectionParts, leavesOut, parseModelSource,
    modelPriceWords, sourceCeiling, unavailableConnectionState,
} from './route_editor_primitives.js';
import { fmt, tx } from './i18n.js';
import { API_PROVIDER_LABELS, sourcePresentation } from './harness_presentation.js';
import { ownSourceMark, sourceMark } from './model_source_mark.js';
import { KIMI_CODE_PAY, kimiPayment } from './kimi_code_preset.js';
import { HOPSCOTCH, isHopscotchRow } from './hopscotch_preset.js';

export const MAIN_CHOICE = Object.freeze({ kind: 'main' });
/** The owner's model rules as a chat's choice (model_routing.js): no model of its own until a task starts. Saved, it
 *  keeps the chat's ordinary choice beside it (`fallback`), which is what a new room copies. */
export const RULES_CHOICE = Object.freeze({ kind: 'rules' });
export const LOCAL_SOURCE = 'local';
const SUBSCRIPTION = 'subscription:';
// A subscription model on a named remote engine (`remote:<engine>:<source>`, route_editor_primitives.parseModelSource):
// that engine's own accounts pay for it and no key of this computer does. Its sources and models come from that
// computer's own catalog (`remoteEngines`, computers.js `readRemoteEngines`), never from this computer's.
const REMOTE = 'remote:';
// How a source is paid for, in the owner's words (a local model is neither).
export const PAY_WORDS = Object.freeze({ subscription: 'subscription', remote: 'subscription', api: 'paid by key', local: 'on this computer',
    unknown: 'payment plan unknown' });

/** Only a named compatible key can carry a payment plan that the catalog does not publish. */
export const settingsPlanSource = (id) => id.startsWith('openai-compatible@');

function paymentFacts(id, lane, connections, plansKnown = Array.isArray(connections)) {
    const fromSettings = settingsPlanSource(id);
    const payment = fromSettings && !plansKnown ? '' : kimiPayment(id, connections);
    const payKind = payment === KIMI_CODE_PAY ? 'membership' : payment ? 'payg' : fromSettings && !plansKnown ? 'unknown' : lane;
    return { payment, payKind, pay: payment || PAY_WORDS[payKind] };
}

/** The canonical room choice; anything unreadable follows Main, which is what the room then runs as. */
export function normalizeChoice(raw) {
    if (raw?.kind === 'model' && typeof raw.model === 'string' && raw.model.trim()) {
        return { kind: 'model', model: raw.model.trim(), use_local: raw.use_local === true };
    }
    if (raw?.kind === 'rules') return { ...RULES_CHOICE, fallback: normalizeChoice(raw.fallback?.kind === 'model' ? raw.fallback : null) };
    return { ...MAIN_CHOICE };
}

/** A route as the contract carries it (`{model, use_local}`), or null. */
export function normalizeRoute(raw) {
    const model = typeof raw?.model === 'string' ? raw.model.trim() : '';
    return model ? { model, use_local: raw.use_local === true } : null;
}

/** The configured local artifact as a concrete pick; a following route may name a different model with Local on. */
export const catalogLocalRoute = (index) => index?.rows.find((entry) => entry.lane === 'local')?.route || null;

export const sameRoute = (a, b) => Boolean(a && b) && a.model === b.model && Boolean(a.use_local) === Boolean(b.use_local);
/** One string per route, for a DOM attribute and a set. */
export const routeKey = (route) => (route ? `${route.use_local ? 'local' : 'route'}|${route.model}` : '');

/** The source a route is reached through: `subscription:<id>`, `remote:<engine>:<id>`, an API connection (`kind`,
 *  `kind@name`) or local. */
export function routeSource(route) {
    if (route?.use_local) return LOCAL_SOURCE;
    return parseModelSource(route?.model).source || 'openrouter';
}

const laneOf = (source) => (source === LOCAL_SOURCE ? 'local' : source.startsWith(SUBSCRIPTION) ? 'subscription'
    : source.startsWith(REMOTE) ? 'remote' : 'api');
// A remote source's engine and its subscription source (`remote:vps:codex` reads `{ engine: 'vps', sub: 'codex' }`).
const remoteParts = (source) => { const [, engine = '', sub = ''] = String(source).split(':'); return { engine, sub }; };
const modelPart = (route) => (route.use_local ? route.model : parseModelSource(route.model).model || route.model);
/** The model's own name without its vendor path: `z-ai/glm-5.3` reads `glm-5.3`. */
export const shortName = (route) => { const id = route ? modelPart(route) : ''; return id.slice(id.lastIndexOf('/') + 1) || id; };

/** A window in the owner's words (872K, 1M); '' when unknown: an unknown window is omitted, never printed. */
export function windowWords(tokens) {
    const n = Number(tokens) || 0;
    if (n <= 0) return '';
    return n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : `${Math.max(1, Math.round(n / 1000))}K`;
}

// ouroboros/context_budget.py MAIN_WINDOW_STARTS and MAIN_WINDOW_PROMISED (tests/test_model_window_words.py holds them equal).
const MAIN_WINDOW = { starts: 45000, works: 80000 };
/** What a stated window means for Main when it is under what Ouroboros needs; '' when it is enough or unknown. */
export function smallMainWindow(tokens) {
    const known = Number(tokens) || 0;
    if (known <= 0 || known >= MAIN_WINDOW.works) return '';
    const sizes = { window: windowWords(known), starts: windowWords(MAIN_WINDOW.starts), works: windowWords(MAIN_WINDOW.works) };
    return known < MAIN_WINDOW.starts
        ? fmt('Too small for Ouroboros: its context window is {window}, it needs about {starts} to start and {works} to work.', sizes)
        : fmt('Its context window is {window}. Ouroboros works best from about {works}.', sizes);
}

// A window source as the owner says it: where the value comes from, and who says another value.
const WINDOW_SOURCES = { user_setting: ['set in Settings', 'Settings say'], owner_ack: ['your confirmation', 'your confirmation says'],
    provider_metadata: ['from the server', 'the server says'], local_health: ['the local serving window', 'the local server says'] };
// A size refusal's window by how its number was known (the projection's `basis`, `context_window.WindowLimit.basis`).
// `exact_local_count`: a local instance counted the request Ouroboros refused before sending, no server answered;
// `anchored_estimate`: Ouroboros derived it from a numberless refusal, an anchored estimate of the refused request or a
// declared total the refusal confirmed. A projection that names no basis, or one not in this table, claims none.
const REFUSAL_BASES = { provider_stated: 'stated by the provider in a refusal',
    exact_local_count: 'derived from an exact local count before sending',
    anchored_estimate: 'derived from a refusal that stated no number', unrecorded: 'from an earlier refusal, basis not recorded' };
const sourceWords = (window) => (window.source !== 'refusal' ? WINDOW_SOURCES[window.source]?.[0] || window.source
    : Object.hasOwn(REFUSAL_BASES, window.basis) ? REFUSAL_BASES[window.basis] : 'from a refusal, basis unknown');
const tokenWords = (n) => (n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : String(n));
// The day of a stored instant in owner words; '' when it cannot be read.
const shortDay = (stamp) => {
    const date = new Date(stamp);
    return Number.isNaN(date.getTime()) ? '' : tx(date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }));
};

/** The route's window in owner words, from the projection's typed fields (never catalogue arithmetic): the window,
 *  where it comes from (a refusal's number: stated by the provider, derived, or its basis not recorded), the usable
 *  input, a source that disagrees and an old confirmation no longer used. A window a sign-in's last reply stated
 *  names that reply's day; other observation stamps stay in the projection's record. */
export function modelContextNote(preview) {
    const window = preview?.window;
    // A read that named no window (Claude Code before a reply has stated one): the role's own number is the one way to say it.
    if (!window?.tokens) return `Context limit not known for this route.${preview ? ' Enter it here and this role sizes its requests by it.' : ''}`;
    const usable = Number.isFinite(window.usable) ? window.usable : window.tokens - (window.reserve || 0);
    const other = window.contradiction;
    const retired = Number(window.retired_ack?.window_tokens) || 0;
    const inheritance = preview.window_inheritance;
    const role = inheritance?.role === 'main' ? 'Main' : inheritance?.role === 'light' ? 'Light' : '';
    const day = window.from_reply ? shortDay(window.observed_at) : '';
    const source = role && window.source === 'user_setting' ? 'inherited from {role}'
        : window.from_reply ? (day ? 'from a reply on {day}' : 'from a reply') : sourceWords(window);
    // One sentence for the translator, whatever it names: never a translated part inside an English line.
    const said = `Window ${tokenWords(window.tokens)} tokens (${source}) · ${tokenWords(usable)} usable for input`
        + (role && inheritance.limited_by_account ? ` · ${window.from_reply
            ? '{role} is set to {window}; the reply stated a smaller one' : window.source === 'provider_metadata'
            ? '{role} is set to {window}; this account has a smaller confirmed window'
            : '{role} is set to {window}; this account uses a smaller window'}` : '')
        + (other ? ` · ${WINDOW_SOURCES[other.source]?.[1] || `${other.source} says`} ${tokenWords(other.tokens)}` : '')
        + (retired ? ` · old confirmation ${tokenWords(retired)} not used` : '');
    return said.includes('{') ? fmt(said, { role, day, window: tokenWords(inheritance?.tokens) }) : said;
}

// What a route's server showed of its chat template (the preview's `route_notes`, ouroboros/local_role_order.py): a
// rebuilt request as what was seen, no promised result of changing the template; a `tools` fact's evidence in the
// line's words, by its `source`, then the step that exists on that kind of server.
const REBUILT = 'Ouroboros rebuilt a request this template refused (seen {seen}). A template that accepts the ordinary '
    + 'turn order can avoid this extra request.';
const TOOL_STEPS = { server: 'For tools, use a model or build whose chat template supports them.',
    ollama: 'For tools on this route, choose an Ollama model or tag that lists tool support.',
    built_in: 'For tasks that need tools, choose a file with a tool-capable chat template.' };
// By evidence: what the server stated or Ouroboros measured, as it is; "usually" only for a lone refusal.
const TOOL_SOURCES = {
    refusal: 'A tool call and its result were refused in every form Ouroboros can send (seen {seen}). '
        + 'Usually the chat template has no tool support, so here the model can only converse.',
    server: 'The server reports that this chat template does not include tool definitions (seen {seen}). '
        + 'Expect conversation only with this setup.',
    ollama: 'Ollama reports that this model supports chat without tools (seen {seen}).',
    count: 'Adding tools did not change the prompt for the request Ouroboros checked with this model file (seen {seen}).',
};

/** The line under a model in Settings › Models about its route's chat template, written into `element` (the overlay
 *  leaves the composed words alone): each fact dated, then its step; empty without one. */
export function routeNoteInto(element, preview) {
    const said = (preview?.route_notes || []).map((note) => {
        const seen = shortDay(note.seen);
        const fact = note.fact === 'turns' ? REBUILT : note.fact === 'tools' && TOOL_SOURCES[note.source];
        const step = note.fact === 'tools' && TOOL_STEPS[note.path];
        return fact && seen ? [fmt(fact, { seen }), step ? fmt(step) : ''].filter(Boolean).join(' ') : '';
    });
    element.textContent = said.filter(Boolean).join(' ');
    element.dataset.i18nFmt = 'route note';
}

const shortModel = (model) => String(model || '').slice(String(model || '').lastIndexOf('/') + 1);

/** A stored route in the owner's words: `{ name, source, mark, label }`; an empty one follows another role
 *  (`follows`). A subscription's name is the one visual answer of its source
 *  (harness_presentation.sourcePresentation): the held descriptor's when one exists, else the source's own known
 *  name — and `label` is that name alone, so a caller can mark it authored (`data-i18n-authored`) while the
 *  interface words around it stay translatable. A route on a named engine names that engine by its saved label
 *  (`engines`: the OUROBOROS_ENGINE_CONNECTIONS rows). What names a key, an account or a computer is one phrase
 *  (`fmt`). No read starts here. */
export function routeWords(value, { local = false, account = '', follows = 'Main', modelSources = [], engines = [], connections = [] } = {}) {
    if (local) return { name: 'Local model', source: 'On this computer', mark: '', label: '' };
    const { source, model } = parseModelSource(value);
    if (!String(value || '').trim()) return { name: `${follows} model`, source: '', mark: '', label: '', follows: true };
    if (source.startsWith('remote:')) {
        const [, engine, harness] = source.split(':');
        const where = (engines || []).find((row) => row?.name === engine)?.label || engine;
        return { name: shortModel(model), mark: harness, label: '', source: fmt(`On {computer} · {source} subscription · ${account ? 'account {account}' : 'its accounts in turn'}`,
            { computer: where, source: sourcePresentation(harness, []).label, account }) };
    }
    const harness = source.startsWith('subscription:') ? source.slice(13) : '';
    const [kind, added] = source.split('@'), own = kimiPayment(source, connections) && apiBareLabel(source, {}, connections);
    if (!harness) {
        const choice = connections?.find((entry) => entry?.id === source)?.choiceLabel, provider = API_PROVIDER_LABELS[kind] || kind;
        return { name: shortModel(model), mark: '', label: '',
            // A Kimi key's label says what pays after its name.
            source: own ? fmt(`{key}${apiProviderLabel(source, {}, connections).slice(own.length)}`, { key: own })
                : choice ? fmt('{key} · by API key', { key: choice })
                    : added === undefined ? `${provider} · by API key` : fmt('{provider} ({key}) · by API key', { provider, key: added }) };
    }
    // The one visual answer of the source's name (harness_presentation.sourcePresentation); the id's spelling
    // alone never picks a brand.
    const label = sourcePresentation(harness, modelSources).label;
    return { name: shortModel(model), mark: harness, label,
        source: `${label} ${account ? fmt('subscription · account {account}', { account }) : 'subscription · your accounts in turn'}` };
}

// The mark of the source a route goes through: a subscription's program's (harness_presentation.sourcePresentation:
// its record, else its own exact mark entry), a provider's own, else the generic harness mark — never a letter
// (owner 22.11) or a globe (read as "the internet", owner 13.11); a local model and an unset route have none.
export function routeMark(value, { local = false, modelSources = [] } = {}) {
    if (local || !String(value || '').trim()) return '';
    const { source } = parseModelSource(value);
    if (source.startsWith('subscription:')) {
        return sourceMark({ lane: 'subscription', harness: sourcePresentation(source.slice(13), modelSources).harnessId });
    }
    return sourceMark({ kind: source.split('@')[0] });
}

// Newer models first (owner 30.10). No catalog states a release date, so the order reads the version a name states:
// a name compares part by part, its words A to Z and its numbers high to low, a dotted version as one number (6.1
// before 6 before 5.6, 6.10 before 6.9), so within one family (the words before its first number) the higher
// version comes first and families follow each other by name. A name that states no number claims no age and
// follows. A presentation convention only: it never claims a release date and never filters.
const NAME_PARTS = /(\d+(?:\.\d+)*)|(\D+)/gu;
const nameParts = (name) => [...String(name || '').toLocaleLowerCase().matchAll(NAME_PARTS)]
    .map(([, number, words]) => (number !== undefined ? number.split('.').map(Number)
        : words.replace(/[^\p{L}\p{N}]+/gu, ' ').trim()));

/** Two model names in newer-first order (negative: `a` first). */
export function compareNewerFirst(a, b) {
    const x = nameParts(a);
    const y = nameParts(b);
    const stated = (parts) => parts.some(Array.isArray);
    if (stated(x) !== stated(y)) return stated(x) ? -1 : 1;
    for (let at = 0; at < Math.max(x.length, y.length); at += 1) {
        const [p, q] = [x[at], y[at]];
        if (p === undefined || q === undefined) return p === undefined ? -1 : 1;
        if (Array.isArray(p) !== Array.isArray(q)) return Array.isArray(p) ? -1 : 1;
        if (Array.isArray(p)) {
            for (let k = 0; k < Math.max(p.length, q.length); k += 1) {
                if ((p[k] || 0) !== (q[k] || 0)) return (q[k] || 0) - (p[k] || 0);
            }
        } else {
            const order = p.localeCompare(q);
            if (order) return order;
        }
    }
    return String(a || '').localeCompare(String(b || ''));
}

/**
 * Read one `/api/model-catalog` answer into the capsule's index. The sources are the ones Settings offers the Main
 * role (model_roles.js `modelSourceGroups`, never agent sessions): the catalog's own subscription `model_sources`,
 * the API connections the server names (older answers name them through items and errors), and the local model
 * when one is configured. One row per (source, model): a subscription model many
 * accounts list is one row, available when any of them can serve it, and it never names an account.
 * `connections` (`apiConnections()` of a settings read, when one was made) names an API source that cannot send.
 * A row keeps the catalog's own price (Standard's): who shows a row decides what its context pays (`describeRoute`'s
 * tier). What the read says of processing tiers is `tiers(route)`, for processing_choice.js `tierSupport`: the
 * route's transport ceiling (a subscription source's `processingPreferences`, an API source's `processing_transport`;
 * null when unsaid) and, for a subscription, each account's own list for that model. That evidence is this read's
 * alone (`catalog.current`, settings_catalog.js `mergeModelCatalog`; an answer given as it came is its own): a row a
 * gap kept from an earlier read, or from another engine store, stays in the list and proves nothing. An account
 * that was not read, listed nothing, or whose list is one a program ships says nothing either way, and an empty
 * transport list is no list.
 * `connectionPlansKnown` says whether the settings' payment plans still stand; other connection facts stay in view.
 * `cacheTier` is the cache tier the settings name: a row's cache-write figure is said only for that tier.
 * @param {{catalog?: object, connections?: ?Array, connectionPlansKnown?: boolean, cacheTier?: ?string, remoteEngines?: Array}} input
 */
export function buildModelIndex({ catalog = {}, connections = null, connectionPlansKnown = Array.isArray(connections),
    cacheTier = null, remoteEngines = [] } = {}) {
    const sources = new Map();
    const rows = new Map();
    const descriptors = Array.isArray(catalog.model_sources) ? catalog.model_sources : [];
    const items = Array.isArray(catalog.items) ? catalog.items : [];
    const errors = Array.isArray(catalog.errors) ? catalog.errors : [];
    const problems = [];
    const current = 'current' in catalog ? catalog.current : catalog;
    const evidence = tierEvidence(current);
    const hopscotchLabels = new Map((connections || []).filter(isHopscotchRow).map(({ id, choiceLabel }) => [id, choiceLabel]));

    // A connected computer's own sources, by their ids there (`remote:<engine>:<id>`): its descriptor names and brands
    // one; a source this computer happens to hold under the same id says nothing of it.
    const remote = new Map();
    for (const engine of Array.isArray(remoteEngines) ? remoteEngines : []) {
        if (engine?.state !== 'connected' || !engine.name) continue;
        for (const entry of Array.isArray(engine.sources) ? engine.sources : []) {
            if (entry?.id) remote.set(`${REMOTE}${engine.name}:${entry.id}`, { engine, entry });
        }
    }

    function source(id, extra = {}) {
        if (!sources.has(id)) {
            const lane = laneOf(id);
            const sub = lane === 'subscription' ? id.slice(SUBSCRIPTION.length) : lane === 'remote' ? remoteParts(id).sub : '';
            // The one visual answer of a subscription source's name and mark (harness_presentation.sourcePresentation):
            // a remote engine's by that engine's own descriptor; an API or local lane has no program to present.
            const presented = lane === 'subscription' ? sourcePresentation(sub, descriptors)
                : lane === 'remote' ? sourcePresentation(sub, [remote.get(id)?.entry].filter(Boolean)) : null;
            const { kind, name } = connectionParts(id);
            const branded = lane === 'subscription' || lane === 'remote';
            sources.set(id, {
                id, lane, ...paymentFacts(id, lane, connections, connectionPlansKnown),
                leads: false, count: 0, problems: [],
                // The source's name, never what pays: the list's facts say that once, from `pay`, whoever named the source.
                label: lane === 'local' ? 'Local' : presented ? presented.label : apiBareLabel(id, {}, connections || []),
                // The program whose mark presents it: never the id's spelling.
                harness: presented ? presented.harnessId : '',
                kind: lane === 'api' ? kind : '', named: lane === 'api' && Boolean(name),
                // The computer whose engine answers (drawn with the server glyph) and its saved name, remote only.
                computer: lane === 'remote' ? remoteParts(id).engine : '',
                computerLabel: lane === 'remote' ? String(remote.get(id)?.engine?.label || remoteParts(id).engine) : '',
            });
        }
        const choiceLabel = hopscotchLabels.get(id);
        return Object.assign(sources.get(id), extra, choiceLabel ? { label: choiceLabel, profile: HOPSCOTCH.profile } : {});
    }
    for (const entry of descriptors) if (entry?.id) source(`${SUBSCRIPTION}${entry.id}`, { leads: true });
    for (const id of remote.keys()) source(id, { leads: true });
    for (const [id, { label }] of evidence.apiSources) source(id, { leads: true, ...(label ? { label } : {}) });

    // Each connected computer's models: their routes are `claudexor@<engine>::<source>=<model>` as that computer lists
    // them (`gateway/engine_connections.py`), read like a catalog row of their own source.
    const remoteItems = [...remote.values()].flatMap(({ entry }) => (Array.isArray(entry.models) ? entry.models : [])
        .filter((model) => model?.value).map((model) => ({ value: String(model.value), name: String(model.label || model.id || '') })));
    for (const item of [...items, ...remoteItems]) {
        // A local model's row names its artifact in `id`; its `value` is a label, never a route (gateway/models.py).
        const local = item?.use_local === true;
        const model = String((local ? item.id : item?.value) || '');
        if (!model) continue;
        const route = { model, use_local: local };
        const key = routeKey(route);
        const own = source(routeSource(route), { leads: true });
        if (own.named && !own.profile && item?.provider_label && !evidence.apiSources.get(own.id)?.label) own.label = String(item.provider_label);
        if (!rows.has(key)) {
            rows.set(key, { key, route, id: modelPart(route), name: String(item?.name || '') || modelPart(route),
                source: own.id, lane: own.lane, window: 0, available: null, states: new Set(), prices: new Map(),
                conditions: new Set() });
            own.count += 1;
        }
        const row = rows.get(key);
        row.window = Math.max(row.window, Number(item?.max_context_window) || Number(item?.context_window) || 0);
        if (typeof item?.availability === 'string' && (own.lane !== 'subscription'
            || (!(catalog.sources_read_state && catalog.sources_read_state !== 'ok') && current?.model_sources_complete !== false)
            || current?.model_sources?.some((entry) => `${SUBSCRIPTION}${entry?.id}` === own.id))) row.states.add(item.availability);
        row.prices.set(JSON.stringify(item?.price ?? null), item?.price ?? null);
        row.conditions.add(String(item?.price_condition || ''));
    }
    let priced = false;  // whether the catalog states any price
    let cacheFigures = false;  // whether any row states a cache-write figure: only the settings' cache tier says it
    for (const row of rows.values()) {
        // Any account that can serve it makes the row available; unavailable only when every account says so.
        row.available = row.states.has('available') ? true
            : row.states.size === 1 && row.states.has('unavailable') ? false : null;
        // The catalog's price, while every item of the row states that same one (only OpenRouter's rows state any);
        // kept as the figures, so its words follow the language of each paint. It is Standard's price.
        row.price = row.prices.size === 1 ? [...row.prices.values()][0] : null;
        priced ||= Boolean(row.price);
        cacheFigures ||= Boolean(row.price?.cache_write_ttl);
        // The condition a published entry prices it under (`price_condition`), on the same terms as the figures.
        row.price_condition = row.conditions.size === 1 ? [...row.conditions][0] : '';
        delete row.states;
        delete row.prices;
        delete row.conditions;
    }
    for (const error of errors) {
        const id = error?.source_id ? `${SUBSCRIPTION}${error.source_id}`
            : (error?.provider_id && !['claudexor', 'catalog', 'extra_ca_bundle'].includes(error.provider_id)
                ? String(error.provider_id) : '');
        const text = String(error?.error || error?.code || '').split(/\s*For more information check:/)[0].trim();
        if (id) source(id, { leads: true }).problems.push(text);
        else if (text) problems.push(text);
    }

    // Subscriptions in the catalog's own order, then API connections in the owner-facing provider order (a named
    // key after its built-in one), then the local model.
    const rank = (entry) => {
        if (entry.lane === 'subscription') {
            const at = descriptors.findIndex((item) => `${SUBSCRIPTION}${item?.id}` === entry.id);
            return at < 0 ? descriptors.length : at;
        }
        if (entry.lane === 'remote') return 500 + Math.max(0, [...remote.keys()].indexOf(entry.id));  // after this computer's
        if (entry.lane === 'local') return 9999;
        const at = API_PROVIDER_ORDER.indexOf(entry.kind);
        return 1000 + (at < 0 ? 900 : at) * 2 + (entry.named ? 1 : 0);
    };
    const sorted = [...sources.values()].filter((entry) => entry.leads)
        .sort((a, b) => rank(a) - rank(b) || a.label.localeCompare(b.label));
    const place = new Map(sorted.map((entry, at) => [entry.id, at]));
    const ordered = [...rows.values()].sort((a, b) => place.get(a.source) - place.get(b.source)
        || compareNewerFirst(a.id, b.id) || a.key.localeCompare(b.key));
    return {
        problems, connections, connectionPlansKnown, priced, cacheFigures, cacheTier,
        modelSources: descriptors,
        sources: sorted,
        source: (id) => sources.get(id) || null,
        rows: ordered,
        row: (route) => rows.get(routeKey(route)) || null,
        sourceRows: (id) => ordered.filter((entry) => entry.source === id),
        /** Whether the engine behind source `id` answered this very read without it: this computer's by the merged
         *  catalog's own last answer (`current`, never the rows a gap keeps nor setup's list by account), a connected
         *  computer's by its list. A failed read and an engine nobody has asked leave it unknown. */
        omits(id) {
            const lane = laneOf(id);
            if (lane === 'subscription') return (current?.model_sources_complete === true || catalog.sources_read_state === 'ok')
                && leavesOut(current?.model_sources, id.slice(SUBSCRIPTION.length), current?.model_sources_complete);
            if (lane !== 'remote') return false;
            const { engine, sub } = remoteParts(id);
            return leavesOut((Array.isArray(remoteEngines) ? remoteEngines : [])
                .find((entry) => entry?.name === engine && entry.state === 'connected')?.sources, sub);
        },
        storeId: evidence.storeId,
        /** What this read says of `route`'s tiers: `{ lane, ceiling, complete, accounts: [{ id, fingerprint, modes,
         *  absent }] }`. `modes` is an account's own list for the model (a Set), null when nothing of it can be told;
         *  `absent` an account whose live list, read whole, does not hold the model (a shipped or partial list that
         *  lacks it stays an account nothing is known of); `complete` whether every account of the source is here. */
        tiers(raw) {
            const route = normalizeRoute(raw);
            if (!route) return null;
            const id = routeSource(route);
            const lane = laneOf(id);
            if (lane === 'remote') {
                const own = remote.get(id);
                const storeId = own?.engine?.store_id || '';
                const source = storeId ? own.entry : null;
                const model = modelPart(route);
                const accounts = Array.isArray(source?.account_tiers) ? source.account_tiers : [];
                return { lane, storeId, complete: false, ceiling: sourceCeiling(source),
                    accounts: accounts.filter((account) => account?.profile_id && account?.fingerprint)
                        .map((account) => ({ id: account.profile_id, fingerprint: account.fingerprint,
                            modes: new Set(tierList(account.modes?.[model]) || []), absent: false })) };
            }
            if (lane !== 'subscription') {
                const api = evidence.apiSources.get(id);
                const ceiling = lane === 'local' ? evidence.local : api ? api.ceiling : evidence.rows.get(routeKey(route));
                return { lane, ceiling: ceiling || null, complete: false, accounts: [] };
            }
            const own = evidence.sources.get(id);
            const model = modelPart(route);
            return { lane, ceiling: evidence.ceilings.get(id) || null, complete: Boolean(own?.complete),
                accounts: [...(own?.accounts || [])].map(([account, said]) => ({ id: account, fingerprint: said.fingerprint,
                    modes: said.models.get(model) || null, absent: said.whole && !said.models.has(model) })) };
        },
    };
}

// A list a program ships or guesses is no account's word (the engine's `provenance`, `processing.source`, `origin`).
const SHIPPED = /bundled|hint|static/i;
// A list of tiers as it was said; an empty one says nothing (never "only the ordinary service").
const tierList = (list) => {
    const said = Array.isArray(list) ? list.filter((tier) => typeof tier === 'string') : [];
    return said.length ? said : null;
};

/**
 * One catalog answer as tier evidence: each subscription source's transport ceiling, its accounts with what each
 * lists per model (`models`: model id to a Set, null for a model whose list is empty, shipped or marked not eligible),
 * whether an account's list is a live one read whole (`whole`) and whose it is (`fingerprint`), whether those are
 * every account of the source (its own envelope, not marked partial), and each API source's transport ceiling
 * (only the exact model row on an older answer with no source descriptor). An
 * answer without account envelopes (an older engine) names only the accounts of its own rows: never the whole of a
 * source.
 */
function tierEvidence(answer) {
    const found = { storeId: typeof answer?.store_id === 'string' ? answer.store_id : '', ceilings: new Map(),
        sources: new Map(), apiSources: new Map(), rows: new Map(), local: null };
    if (!answer || typeof answer !== 'object') return found;
    for (const entry of Array.isArray(answer.api_sources) ? answer.api_sources : []) {
        const id = entry?.id;
        if (typeof id === 'string' && id && laneOf(id) === 'api') found.apiSources.set(id,
            { label: typeof entry.label === 'string' ? entry.label : '', ceiling: tierList(entry.processing_transport) });
    }
    for (const entry of Array.isArray(answer.model_sources) ? answer.model_sources : []) {
        const ceiling = sourceCeiling(entry);
        if (entry?.id && ceiling) found.ceilings.set(`${SUBSCRIPTION}${entry.id}`, ceiling);
    }
    const modesOf = (model, shipped) => {
        const said = model?.processing;
        const modes = shipped || SHIPPED.test(String(said?.source || '')) || model?.origin === 'hint' || said?.eligible === false
            ? null : tierList(said?.modes);
        return modes ? new Set(modes) : null;
    };
    for (const envelope of Array.isArray(answer.account_catalogs) ? answer.account_catalogs : []) {
        if (!envelope?.source) continue;
        const accounts = new Map();
        for (const account of Array.isArray(envelope.accounts) ? envelope.accounts : []) {
            const inner = account?.catalog;
            const catalog = (inner?.source && inner.source !== envelope.source)
                || (inner?.credentialProfileId && inner.credentialProfileId !== account?.credentialProfileId) ? null : inner;
            const listed = Array.isArray(catalog?.models) ? catalog.models : [];
            const shipped = SHIPPED.test(String(catalog?.provenance || ''));
            accounts.set(String(account?.credentialProfileId || ''), {
                fingerprint: String(catalog?.accountFingerprint || ''),
                whole: listed.length > 0 && !shipped && catalog.partial !== true,
                models: new Map(listed.filter((model) => model?.id).map((model) => [String(model.id), modesOf(model, shipped)])),
            });
        }
        found.sources.set(`${SUBSCRIPTION}${envelope.source}`, { complete: envelope.partial !== true, accounts });
    }
    for (const item of Array.isArray(answer.items) ? answer.items : []) {
        const model = String(item?.value || '');
        if (item?.use_local === true) {  // what the local adapter can send, said once for every local route
            found.local ||= tierList(item.processing_transport);
            continue;
        }
        if (!model) continue;
        const route = { model, use_local: false };
        const id = routeSource(route);
        if (laneOf(id) !== 'subscription') {
            const ceiling = tierList(item.processing_transport);
            if (ceiling && !found.apiSources.has(id)) found.rows.set(routeKey(route), ceiling);
        } else if (!Array.isArray(answer.account_catalogs)) {
            const own = found.sources.get(id) || { complete: false, accounts: new Map() };
            found.sources.set(id, own);
            const account = String(item.credential_profile_id || '');
            if (!own.accounts.has(account)) own.accounts.set(account, { fingerprint: String(item.account_fingerprint || ''), whole: false, models: new Map() });
            own.accounts.get(account).models.set(modelPart(route), modesOf(item, SHIPPED.test(String(item.provenance || ''))));
        }
    }
    return found;
}

/**
 * What a route is called wherever the capsule names it: its short name, its source by its own label and how that
 * source is paid, the catalog's price in words when it states one and the context pays it (`price`: `tier` is the
 * processing tier this context's work would run on; a catalog price is Standard's, so Fast and Flex name none), its
 * window when the catalog knows one. A source that leads nothing keeps Settings' own words:
 * "(no key)", "(off)" or "(removed)" for an API key that cannot send, "(not offered)" for a subscription source its
 * engine leaves out, whose models are then unavailable whatever an earlier read listed.
 */
export function describeRoute(index, raw, { tier } = {}) {
    const route = normalizeRoute(raw);
    if (!route) return null;
    const id = routeSource(route);
    const lane = laneOf(id);
    // This is a published route: its flag, not the spelling of the model ID, says which transport runs it.
    const own = index?.source(id);
    const { payment, payKind, pay } = own || paymentFacts(id, lane, index?.connections, index?.connectionPlansKnown);
    const listed = index?.row(route) || null;
    // The one visual answer of a subscription source's name and mark (harness_presentation.sourcePresentation),
    // read from whatever the index holds; an API source keeps its connection's own label.
    const presented = lane === 'subscription' ? sourcePresentation(id.slice(SUBSCRIPTION.length), index?.modelSources)
        : lane === 'remote' && !own?.label ? sourcePresentation(remoteParts(id).sub, []) : null;  // an engine's own source word
    const namedCompatible = settingsPlanSource(id);
    const keysKnown = Array.isArray(index?.connections) && (!namedCompatible || index.connectionPlansKnown);
    // Settings' own decision (model_roles.js keyNote): a source no enabled key holding its credential serves.
    const cannotSend = lane === 'api' && keysKnown
        && !index.connections.some((entry) => entry.id === id && entry.enabled && entry.configured);
    // Only an exact, explicitly disabled entry can keep its earlier warning. An omission from an unconfirmed
    // document tells nothing; the warning describes the last observation, without deciding current availability.
    const lastOff = !keysKnown && namedCompatible
        && index?.connections?.some((entry) => entry.id === id && entry.enabled === false);
    const hopscotch = !own && index?.connections?.find((entry) => entry.id === id && isHopscotchRow(entry));
    const base = lane === 'local' ? 'Local' : presented ? presented.label
        : own?.label || hopscotch?.choiceLabel || apiBareLabel(id, {}, index?.connections || []);
    // An engine's source is its own source's word (`Codex`) with the engine beside it, never a key that cannot send.
    const remote = lane === 'remote' ? remoteParts(id) : null;
    const leftOut = Boolean(index?.omits?.(id));
    // Details and the capsule use sourceLabel alone. The list translates the plan separately. Both keep key status.
    const bareLabel = cannotSend ? `${base} (${unavailableConnectionState(id, index.connections)})`
        : leftOut ? fmt('{source} (not offered)', { source: base })
        : lastOff ? fmt('{source} (last seen off)', { source: base }) : base;
    const sourceLabel = payment ? `${bareLabel} · ${payment}` : bareLabel;
    const window = windowWords(listed?.window);
    // A catalog figure is Standard's: a context on another tier is told neither its price, nor the condition its
    // published entry prices it under, nor its cache write.
    const tierPriced = tier === 'fast' || tier === 'economy' || tier === 'ultrafast';
    const showCatalogRate = lane !== 'local' && !tierPriced;
    // On Standard a kind whose replies price its calls says so, listed or not, for a key known to send: the settings'
    // connections once read, else the current catalog's own source; a saved route's name alone promises nothing.
    const sends = keysKnown ? !cannotSend : Boolean(own?.leads);
    const priceKind = lane === 'api' && showCatalogRate && sends ? connectionParts(id).kind : '';
    const listedPrice = showCatalogRate ? modelPriceWords(listed, { kind: priceKind }) : '';
    const omitted = tier === '' && connectionParts(id).kind === 'openrouter';
    const price = omitted && listedPrice ? fmt('Catalog rate · {price}', { price: listedPrice }) : listedPrice;
    return {
        route, key: routeKey(route), id: modelPart(route), short: shortName(route), source: id, lane,
        // Said only while the settings name the cache tier the figure is of (`cacheTier`, model_catalog_store.js).
        sourceLabel, bareLabel, cannotSend, pay, payKind, price,
        cacheWrite: !showCatalogRate || omitted ? '' : cacheWriteWords(listed?.price, index?.cacheTier),
        window, listed: Boolean(listed),
        available: leftOut ? false : listed?.available ?? null,
        // The program whose mark presents it, from the index's descriptors and the source's own mark entry.
        // An engine's source is branded only by that engine's own descriptor (its catalog), never by this Mac's.
        harness: lane === 'remote' ? own?.harness || '' : presented ? presented.harnessId : own?.harness || '',
        kind: lane === 'api' ? own?.kind || connectionParts(id).kind : '',
        computer: remote?.engine || '', computerLabel: own?.computerLabel || remote?.engine || '',
        facts: [sourceLabel, price || (payment ? '' : pay), window ? `${window} window` : '', own?.computerLabel || remote?.engine || '']
            .filter(Boolean).join(' · '),
    };
}

/** Concise connection or source label used when disambiguating two routes with the same short model name. */
export function shortSourceLabel(said, index = null) {
    if (!said) return '';
    if (said.lane === 'remote') {
        const where = said.computerLabel || said.computer;
        return where ? `${said.sourceLabel} (${where})` : said.sourceLabel || '';
    }
    if (said.lane === 'api') {
        const parts = connectionParts(said.source);
        if (parts.name) {
            const conn = Array.isArray(index?.connections) ? index.connections.find((entry) => entry?.id === said.source) : null;
            return (isHopscotchRow(conn) && conn.choiceLabel) || String(conn?.label || parts.name).trim() || said.sourceLabel;
        }
    }
    return said.sourceLabel || '';
}

const laneGroup = (lane) => (lane === 'remote' ? 'subscription' : lane);
function markCollidesAcrossLanes(said, index, own) {
    if (!own || !index) return false;
    const myGroup = laneGroup(said.lane);
    const entries = Array.isArray(index.sources) ? index.sources : [];
    if (entries.some((entry) => laneGroup(entry.lane) !== myGroup && ownSourceMark(entry)?.body === own.body)) return true;
    if (myGroup !== 'api' && Array.isArray(index.connections)) {
        return index.connections.some((entry) => entry?.enabled && entry?.configured
            && ownSourceMark({ lane: 'api', kind: entry.kind || connectionParts(entry.id).kind })?.body === own.body);
    }
    return false;
}

/**
 * Source words for a collapsed work card's model face: empty when the brand mark alone uniquely identifies
 * the provider and access lane; explicit words when there is no unique brand mark (Local, custom
 * openai-compatible gateways, icon-less built-in providers, unknown harnesses), when two different access
 * lanes share a brand mark (e.g., OpenAI API and Codex subscription), when the connection cannot send, or
 * when two routes on the same line share the same short model name (`forceDisambiguate`).
 */
export function cardFaceSourcePrefix(said, index = null, { forceDisambiguate = false } = {}) {
    if (!said) return '';
    if (said.cannotSend || said.lane === 'local' || said.kind === 'openai-compatible') return said.sourceLabel;
    const own = ownSourceMark(said);
    if (!own || markCollidesAcrossLanes(said, index, own)) return said.sourceLabel;
    if (!forceDisambiguate) return '';
    // Remote cards render the computer glyph beside the model name, so avoid repeating the computer in the prefix.
    return said.lane === 'remote' ? said.sourceLabel : shortSourceLabel(said, index);
}

/** Whether the route's API source is none this catalog read listed: the settings read then says why. */
export function sourceUnlisted(index, raw) {
    const route = normalizeRoute(raw);
    if (!route || !index) return false;
    const id = routeSource(route);
    return laneOf(id) === 'api' && !index.source(id)?.leads;
}

// How well a row answers the last word typed: its name (or its id) starts with it, a word inside starts with it,
// or it only holds it.
function matchRank(row, word) {
    if (!word) return 3;
    const id = row.id.toLocaleLowerCase();
    const tail = id.slice(id.lastIndexOf('/') + 1);
    if (tail.startsWith(word) || id.startsWith(word)) return 0;
    for (let at = id.indexOf(word); at > 0; at = id.indexOf(word, at + 1)) {
        if (!/[\p{L}\p{N}]/u.test(id[at - 1])) return 1;
    }
    return 2;
}

/**
 * Rows whose model or source hold every word of the query: across the sources (each model once per provider), or
 * the rows of `only`. Best match first, then the sources' order, each source's models newer first.
 */
export function searchModels(index, query, only = '') {
    const words = String(query || '').trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
    const last = words.at(-1) || '';
    const found = [];
    const matched = new Set();
    index.rows.forEach((row, order) => {
        if (only && row.source !== only) return;
        const own = index.source(row.source);
        const text = `${own.label} ${row.id} ${row.name}`.toLocaleLowerCase();
        if (!words.every((word) => text.includes(word))) return;
        // Collapse repeated listings only after matching: the query can name a particular key.
        const provider = own.profile || (own.lane === 'api' ? own.kind : own.id);
        const listing = `${provider}|${row.id}`;
        if (matched.has(listing)) return;
        matched.add(listing);
        found.push({ row, rank: matchRank(row, last), order });
    });
    return found.sort((a, b) => a.rank - b.rank || a.order - b.order).map((entry) => entry.row);
}

/**
 * The route a typed id names: through the chosen source, else the only source there is, else as the route grammar
 * reads it (a bare id is OpenRouter's) when that source can lead here. Null when the owner has to pick a source first.
 */
export function typedRoute(index, typed, only = '') {
    const text = String(typed || '').trim();
    if (!text) return null;
    const through = only || (index.sources.length === 1 ? index.sources[0].id : '');
    if (through === LOCAL_SOURCE) return { model: text, use_local: true };
    if (through) return { model: composeModelSource(through, text), use_local: false };
    const route = { model: text, use_local: false };
    return index.source(routeSource(route)) ? route : null;
}
