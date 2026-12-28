/** The interface language in the browser: overlay, catalog seam, composed strings, misses.
 *
 * The SPA is authored in English at every call site and stays that way. An install that
 * chose another language (the `OUROBOROS_UI_LANGUAGE` setting; `GET /api/ui/i18n`) paints
 * from a translation memory the install generated or imported — never from a dictionary in
 * the repository, so `git merge managed/ouroboros` sees no translation diff and no language
 * is enumerated in code.
 *
 * Three seams, one memory:
 *
 * - **Static chrome** (navigation, headers, tabs, labels, help copy, placeholders, titles,
 *   `aria-label`, `<option>` labels) is rewritten after the fact by a DOM overlay keyed by the
 *   rendered English string, with an optional DOM scope for the same word in two places
 *   ("Light" the theme vs "Light" the review lane). Unknown strings stay English and are
 *   reported as misses for the generator.
 * - **Host sentences** minted by closed code→sentence tables (task headline words, cause
 *   sentences, question status, notification titles) go through `tr(code, english)` at the
 *   place the table is read, so the chat transcript is never walked and model prose is
 *   never touched; the code survives an upstream reword of the English.
 * - **Composed strings** (`3 notes`, `New task in {name}`) go through `fmt(key, params,
 *   template)` at the producer; the memory's stored plural map chooses the form, then `Intl.PluralRules`.
 *
 * Excluded from the overlay by construction: every chat transcript (model prose and the
 * host rows, which translate through `tr` instead), logs, code, inputs, owner-supplied
 * names, menus portaled to `document.body` from excluded roots, and authored content
 * portaled there (`data-i18n-authored`).
 */
import { apiClient } from './api_client.js';
import { anyNumbers, fill, fillNumbers, keyText, looksVolatile, missKeyFor, numberSlots } from './i18n_keys.js';
import { makePluralRules } from './i18n_locale.js';
import { factsOf, madeOf, noteFinished } from './i18n_phrases.js';

export { engineKnowsLocale, localeDirection, pluralSelectMap } from './i18n_locale.js';
export { keyText, missKeyFor };

// NodeFilter.SHOW_TEXT, spelled numerically: the hermetic no-undef walker
// (web/tests/no_undef.test.js) does not carry NodeFilter in its browser-global list.
const SHOW_TEXT = 4;
const TEXT_NODE = 3;
const ELEMENT_NODE = 1;
const ATTRS = ['placeholder', 'title', 'aria-label'];
const INLINE_TAGS = new Set(['CODE', 'STRONG', 'EM', 'B', 'I', 'KBD', 'A', 'BR', 'ABBR', 'SMALL', 'SUP', 'SUB']);
const IMMUTABLE_INLINE = new Set(['CODE', 'KBD']);
const MISS_FLUSH_MS = 1500;
const MISS_BATCH = 200;

export const CODE_PREFIX = 'code:';
export const SCOPE_SEPARATOR = '\u001f';
export const LANGUAGE_STORAGE_KEY = 'ouro.language';

/** Content whose text is data, code, or user input — never translated. */
export const EXCLUDE_SELECTOR = [
    '.chat-bubble .message', '.chat-bubble .msg-time', '[data-chat-markdown-enhanced]',
    '.ui-rich-content', '.md-code-block', '.md-mermaid-stage', '.md-table-wrap', 'pre', 'code',
    '.log-raw', '.log-body', '.log-pill', '.log-ts', '.log-repeat', '.log-task-summary',
    '.log-task-timeline', '.files-editor', '.files-preview-content', '.files-preview-path',
    '.files-preview-meta', '.chat-live-line-body', '.chat-live-line-time',
    '.chat-live-line-repeat', '.chat-live-meta', 'input', 'textarea',
    '[contenteditable="true"]', '[data-i18n-fmt]', '[data-i18n-skip]',
].join(',');

/** Subtrees the overlay never enters: every chat transcript (Main's `#chat-messages` and
 *  the Project instances, whose ids are namespaced but carry the mirror class), live cards,
 *  logs, file views, the owner's empty-Main copy, the menus chat portals to <body>, and
 *  `[data-i18n-authored]`: authored content shown outside a transcript (a delivered
 *  document's text, name and size line), whose text and attributes are never chrome. */
export const SKIP_ROOTS = [
    '#chat-messages', '.chat-messages', '.chat-live-card', '#log-entries', '.log-entries',
    '.files-preview-content', '.files-editor', '.chat-empty-welcome', '.chat-photo-menu',
    '.task-control-menu', '[data-i18n-authored]',
].join(',');

/** Roots where a BARE owner-supplied name lands (a project title, a path segment). Gated
 *  whole, like SKIP_ROOTS: the name reaches `.nav-project-row` as the `title` attribute as
 *  well as its label's text. Composed strings that merely embed a name are a `fmt` job. */
export const USER_CONTENT = [
    '.nav-project-row', '.nav-project-kebab', '.nav-project-pin', '#project-panel-title', '.chat-live-project-name',
    '.files-entry-name', '.files-crumb',
].join(',');

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------

const state = {
    language: '', english: true, plain: true, revision: 0, entries: Object.create(null), scopes: [],
    plural: null, pluralMap: null, profile: null, stats: null, languages: [], payload: null,
    values: new Set(), scopedSources: new Set(),
};
// The SPA's boot read of the memory, so a control that mounts before it answers waits for it
// instead of reading the gateway a second time.
let bootRead = null;
let bootReading = false;
export function markBootRead(promise) {
    const read = Promise.resolve(promise).catch(() => null);
    bootRead = read;
    bootReading = promise != null;
    if (bootReading) read.then(() => { if (bootRead === read) bootReading = false; });
    return bootRead;
}
export function pendingBootRead() { return bootRead; }
/** Whether that boot read has not answered yet: the page's words are not known, whatever it paints meanwhile. */
export function bootReadUnanswered() { return bootReading; }
let translator = null;
// Every switch runs on ONE chain: two concurrent setLanguage calls cannot each build a
// translator and leave the loser's MutationObserver attached and unreachable.
let switching = Promise.resolve();

export function englishTag(tag) {
    const text = String(tag || '').trim();
    return !text || /^en(-|$)/i.test(text);
}

export function currentLanguage() { return state.language; }
export function isEnglish() { return state.plain; }  // with nothing pinned: an owner's pins make English a dictionary of those alone
export function dictionaryRevision() { return state.revision; }
export function languageProfile() { return state.profile; }
export function languageStats() { return state.stats; }
export function knownLanguages() { return state.languages.slice(); }
/** The last gateway payload applied (GET /api/ui/i18n or a language POST), or null before boot. */
export function currentPayload() { return state.payload; }

// ---------------------------------------------------------------------------
// lookup
// ---------------------------------------------------------------------------

function pluralCategory(n, storedOnly = false) {
    if (typeof n !== 'number' || !Number.isFinite(n)) return 'other';
    // The memory's own rules first — the same map Python selects with (an imported pack may
    // carry its own); then this engine's CLDR rules; `other` for a language nobody has rules for.
    const stored = state.pluralMap;
    const value = Math.abs(n);
    if (stored && stored.map && typeof stored.map === 'object' && Number.isInteger(value)) {
        // The exact entry first, then the periodic one — the order Python selects in.
        const period = Number(stored.period) || 0;
        const exact = stored.map[String(value)];
        const picked = typeof exact === 'string' ? exact : (period ? stored.map[String(value % period)] : undefined);
        if (typeof picked === 'string') return picked;
    }
    if (storedOnly || !state.plural) return 'other';
    try { return state.plural.select(value); } catch { return 'other'; }
}

/** The text an entry yields: `text`, or the plural form `n` selects (then `other`, `many`, first). */
export function entryText(entry, n, { storedOnly = false } = {}) {
    if (!entry || typeof entry !== 'object') return null;
    if (typeof entry.text === 'string') return entry.text;
    const forms = entry.forms;
    if (!forms || typeof forms !== 'object') return null;
    const category = pluralCategory(n, storedOnly);
    const pick = forms[category] ?? forms.other ?? forms.many ?? Object.values(forms)[0];
    return typeof pick === 'string' ? pick : null;
}

function matchesScope(element, scope) {
    return Boolean(element && typeof element.closest === 'function' && element.closest(scope));
}

/**
 * Translate one rendered string, or return it unchanged. Leading/trailing whitespace is
 * preserved around the core; `element` resolves DOM-scoped keys. A string with numbers tries its
 * template (`numberSlots`); an only number selects the plural form.
 */
export function translateString(text, element = null, entries = state.entries) {
    return lookupString(text, element, entries).text;
}

// A door's sign is drawn after its words, never typed into them (#4373 item 8; page_icons.js doorSignHtml). A memory
// saved while a door's English still ended in a typed › keeps that mark in its keys and texts: a translation whose
// English has no such mark is shown without it, so the drawn sign is the only one.
const TYPED_SIGN_RE = /\s+›\s*$/;
const unsigned = (text, english) => (typeof text === 'string' && TYPED_SIGN_RE.test(text) && !TYPED_SIGN_RE.test(String(english ?? ''))
    ? text.replace(TYPED_SIGN_RE, '') : text);
// The owner's and an import's words outrank a generated translation (i18n_memory.py _PRECEDENCE).
const PINNED = { owner: 3, imported: 2 };
const pinned = (entry) => PINNED[entry?.provenance] || 0;

/** A pinned entry saved under a door label's earlier form (its English and a typed ›) also answers the label without
 *  the mark, unless the memory holds that label from a source as strong; a generated one is left to go stale, so the
 *  door shows its English and asks for it, as any reworded English does. */
function withEarlierDoorLabels(entries) {
    for (const [key, entry] of Object.entries(entries)) {
        const [core, ...scope] = key.split(SCOPE_SEPARATOR);
        if (key.startsWith(CODE_PREFIX) || !TYPED_SIGN_RE.test(core) || !pinned(entry)) continue;
        const bare = [keyText(core.replace(TYPED_SIGN_RE, '')), ...scope].join(SCOPE_SEPARATOR);
        if (pinned(entries[bare]) >= pinned(entry)) continue;
        const forms = entry.forms && typeof entry.forms === 'object'
            ? Object.fromEntries(Object.entries(entry.forms).map(([name, form]) => [name, unsigned(form, bare)])) : entry.forms;
        entries[bare] = { ...entry, ...(typeof entry.text === 'string' ? { text: unsigned(entry.text, bare) } : {}), ...(forms ? { forms } : {}) };
    }
    return entries;
}

/** An entry equal to its source is still found. A usable pin on a preferred fixed template can
 *  suppress weaker unscoped renderings; the caller then fills that template. Scoped matches stand. */
export function lookupString(text, element = null, entries = state.entries, preferred = null) {
    const entry = preferred && entries[preferred.key], rank = pinned(entry);
    return lookupRenderedString(text, element, entries, '', null, rank && entryText(entry, preferred.n) !== null ? rank : 0);
}

function textForKeys(current, earlier, n) {
    const text = entryText(current, n);
    if (!earlier) return text;
    const previous = entryText(earlier, n);
    return previous !== null && (text === null || pinned(earlier) > pinned(current))
        ? previous : text;
}

const scopedKey = (core, scope) => core + SCOPE_SEPARATOR + scope;

const CONTEXT_MODE_STRIP = '.chat-context-strip';
const contextModeOption = (core) => /^(Max|Low|Nano)$/.test(core) ? `[data-mode="${core.toLowerCase()}"]` : '';

// The two supported scopes of the same mode label use the same order on the live selector
// and in a detached notice. An arbitrary CSS selector still needs the real element.
function contextModeScopedEntry(entries, core, option) {
    const specific = option && entries[scopedKey(core, option)];
    return specific && !staleCatalog(specific, core) && entryText(specific) !== null
        ? specific : entries[scopedKey(core, CONTEXT_MODE_STRIP)];
}

// An earlier rendering of the same chrome competes within each scope, never across
// scopes. Within that pair, provenance wins; equal sources keep the current key.
const atLeast = (entry, floor) => !floor || pinned(entry) >= floor ? entry : undefined;
function lookupRenderedString(text, element, entries = state.entries, earlier = '', catalog = null, floor = 0) {
    if (typeof text !== 'string') return { text, found: false };
    const parts = /^(\s*)([\s\S]*?)(\s*)$/.exec(text);
    const core = keyText(parts[2]);
    if (!core) return { text, found: false };
    if (element && (entries !== state.entries || state.scopedSources.has(core) || state.scopedSources.has(earlier))) {
        const option = contextModeOption(core);
        for (const scope of state.scopes) {
            const previous = earlier && entries[scopedKey(earlier, scope)];
            let scoped = textForKeys(entries[scopedKey(core, scope)], previous);
            if (scoped === null || !matchesScope(element, scope)) continue;
            const partner = option && (scope === option ? CONTEXT_MODE_STRIP : scope === CONTEXT_MODE_STRIP ? option : '');
            if (partner && matchesScope(element, partner)) {
                const entry = contextModeScopedEntry(entries, core, option);
                scoped = textForKeys(staleCatalog(entry, core) ? null : entry, previous);
            }
            if (typeof scoped === 'string') return { text: parts[1] + unsigned(scoped, core) + parts[3], found: true };
        }
    }
    const exact = catalog ? textForKeys(catalog, entries[core]) : textForKeys(atLeast(entries[core], floor), earlier && entries[earlier]);
    if (typeof exact === 'string') return { text: parts[1] + unsigned(exact, core) + parts[3], found: true };
    const slotted = numberSlots(core);
    if (slotted) {
        const { key, values } = slotted;
        const value = values.length === 1 ? Number(values[0].replace(/,(?=\d{3}(?!\d))/g, '').replace(',', '.')) : undefined;  // 1,231 is a count, 12,5 a fraction
        const templated = textForKeys(atLeast(entries[key], floor), earlier && entries[numberSlots(earlier)?.key], value);
        if (typeof templated === 'string') return { text: parts[1] + fillNumbers(unsigned(templated, key), values) + parts[3], found: true };
    }
    return { text, found: false };
}

/** A phrase `fmt` made, and any phrase inside it, in the words the memory holds now, with the edges and the last stop
 *  the line around it gave it; any other text as it is. */
function sayAgain(text) {
    const line = text.trim(), core = madeOf(line) ? line : line.replace(/[.!?…:]$/, ''), [key, params, template] = madeOf(core) || [];
    if (key === undefined) return text;
    const again = ([name, value]) => {
        const words = value?.own ?? value;
        if (typeof words !== 'string' || keyText(words) === keyText(core)) return [name, value];
        return [name, value === words ? sayAgain(words) : { ...value, own: sayAgain(words) }];
    };
    return text.replace(core, () => fmt(key, Object.fromEntries(Object.entries(params).map(again)), template).trim());
}

/** As the overlay reads what stands on the page: a string the memory knows whole, else a line fact by fact. */
function lookupLine(text, element = null) {
    const whole = lookupString(text, element);
    const facts = whole.found ? [] : factsOf(text).map((fact) => (fact.finished ? { ...fact, text: sayAgain(fact.text) } : lookupString(fact.text, element)));
    if (facts.length < 2 && !facts[0]?.finished) return whole;
    const said = facts.map((fact) => fact.text).join(' · ').trim();
    return { text: said === keyText(text) ? text : text.replace(/\S(?:[\s\S]*\S)?/, () => said),
        found: facts.some((fact) => fact.found) && facts.every((fact) => fact.finished || fact.found) };
}

// ---------------------------------------------------------------------------
// misses → generator
// ---------------------------------------------------------------------------

const misses = new Map();
const reportedAtRevision = new Set();
let missTimer = null;
let missTransport = (payload) => apiClient.reportI18nMissing(payload);
let passiveLookups = 0;

/** Redraw mounted UI synchronously without registering misses. Nested redraws and exceptions restore the caller's scope. */
export function withPassiveLookups(fn) {
    passiveLookups++;
    try { return fn(); } finally { passiveLookups--; }
}

/** Test seam: replace the transport (default: POST /api/ui/i18n/missing). */
export function setMissTransport(fn) { missTransport = typeof fn === 'function' ? fn : missTransport; }

/** A rendered string the memory does not know: asked for by its number template, a line fact by fact, unless `fmt` made it. */
function noteUnknown(text, context, element = null) {
    if (element?.closest?.('[data-i18n-server]')) context.said = 'server';
    for (const { text: fact, finished } of factsOf(text)) if (!finished && !lookupString(fact, element).found) noteMiss(missKeyFor(fact), context);
}

function noteMiss(key, context = {}) {
    if (passiveLookups || state.english || !key || reportedAtRevision.has(key) || misses.has(key)) return;
    const source = key.startsWith(CODE_PREFIX) ? key : key.split(SCOPE_SEPARATOR)[0];
    if (!key.startsWith(CODE_PREFIX) && (looksVolatile(source) || state.values.has(anyNumbers(source)))) return;  // already a translation
    misses.set(key, { key, context: { ...context, page: pageContext() } });
    reportedAtRevision.add(key);
    if (misses.size >= MISS_BATCH) flushMisses();
    else if (!missTimer) missTimer = setTimeout(flushMisses, MISS_FLUSH_MS);
}

function pageContext() {
    if (typeof document === 'undefined') return '';
    const active = document.querySelector?.('.page.active, .app-page.active, [data-page].active');
    return active?.id || (typeof location !== 'undefined' ? String(location.hash || '').replace(/^#/, '') : '');
}

/** Send the collected misses now (also called by the timer). Never throws. */
export function flushMisses() {
    if (missTimer) { clearTimeout(missTimer); missTimer = null; }
    if (!misses.size || state.english) { misses.clear(); return Promise.resolve(null); }
    const items = Array.from(misses.values()).slice(0, MISS_BATCH);
    for (const item of items) misses.delete(item.key);
    let result;
    try { result = missTransport({ language: state.language, items }); } catch { result = null; }
    return Promise.resolve(result).catch(() => null);
}

/** What would leave for the translator now: the page's own words, or (`'server'`) the sentences the server said. */
export function pendingMisses(said = '') { return [...misses].filter(([, miss]) => (miss.context.said || '') === said).map(([key]) => key); }

// ---------------------------------------------------------------------------
// tr / fmt — the seams host sentences and composed strings use
// ---------------------------------------------------------------------------

const staleCatalog = (entry, english) => entry?.provenance === 'generated' && typeof entry.source === 'string'
    && keyText(entry.source) !== keyText(english);
const codeEntry = (code, english) => state.entries[CODE_PREFIX + code] || (state.english ? state.entries[keyText(english)] : undefined);

/** A catalog sentence by stable code; under English a pin of its words is its pin too. `missing` may distinguish a miss from a pin equal to `english`. */
export function tr(code, english = '', missing = english, { passive = false } = {}) {
    if (state.plain) return english;
    const entry = codeEntry(code, english);
    const text = entryText(entry);
    // A generated entry remembers the English it translated; a reworded source is a stale
    // miss and the English shows until the generator catches up. An owner's or an import's
    // pin keeps rendering whatever the English says: a pin survives an upstream reword.
    const stale = typeof text === 'string' && staleCatalog(entry, english);
    if (typeof text === 'string' && !stale) return unsigned(text, english);
    if (!passive) noteMiss(CODE_PREFIX + code, { source: english, ...(stale ? { stale: true } : {}) });
    return missing;
}

/** Keep a chrome producer's English and the catalog code that supplied its word (even an identity pin). */
export function catalogChrome(render) {
    let source, catalog;
    const text = render((code, english) => {
        source = english;
        const value = tr(code, english, null);
        if (!state.plain && value !== null) catalog = code;
        return value ?? english;
    });
    return { source, text, catalog };
}

/**
 * A sentence the host composed in English from its own closed tables and this client merely
 * shows (a routing refusal, a Continue cause): translated when the memory knows the exact
 * sentence, otherwise shown as it is and reported, so the next one of its kind reads translated.
 * A differently worded label of a shared catalogue code may read that code's pin (even an
 * empty one) or its translation of this exact English. The stronger exact pin wins; a miss
 * is for the sentence, never the code shared with the other labels.
 * Never for model prose or owner-supplied names. `passive` (a row said again in another language) reports no
 * miss: saying a mounted row again never queues work for the generator.
 */
export function tx(text, sharedCode = '', { passive = false, said: whose = '' } = {}) {
    const source = keyText(text);
    if (!source || state.plain) return source;
    let code = sharedCode ? state.entries[CODE_PREFIX + sharedCode] : undefined;
    if (code && !PINNED[code.provenance] && keyText(code.source) !== source) code = undefined;
    const { text: said, found } = code ? lookupRenderedString(source, null, state.entries, '', code) : lookupLine(source);
    if (!found && !passive) noteUnknown(source, { role: 'host-text', ...(whose && { said: whose }) });
    return said;
}

/** A composed string: the translated template (plural form by `params.n`) or `template`,
 *  with `{name}` placeholders filled. The key IS the English template unless `template` is given.
 *  A value is a name, a number or a phrase already said, shown as it is; one given as `{ own: 'today' }` is a word of
 *  the page, said in the interface's language (`tx`) and said again with the phrase; `said: 'server'` beside it marks
 *  the server's sentence.
 *  A generated entry translates its `source`, else its text key: one written for another English
 *  under this key (a phone's sentence where this template is keyed) is a stale miss, as in `tr`. */
export function fmt(key, params = {}, template = key, { passive = false } = {}) {
    let chosen = template;
    if (!state.plain) {
        const entry = key.startsWith(CODE_PREFIX) ? codeEntry(key.slice(CODE_PREFIX.length), template) : state.entries[key];
        const text = entryText(entry, params.n);
        const english = typeof entry?.source === 'string' ? entry.source
            : key.startsWith(CODE_PREFIX) ? template : key.split(SCOPE_SEPARATOR)[0];
        const other = typeof text === 'string' && entry.provenance === 'generated'
            && keyText(english) !== keyText(template);
        if (typeof text === 'string' && !other) chosen = unsigned(text, template);
        else if (!passive) noteMiss(key, { source: template, params: Object.keys(params), ...(other ? { stale: true } : {}) });
    }
    const values = Object.fromEntries(Object.entries(params).map(([name, value]) => [name, value && typeof value === 'object' && 'own' in value ? (value.own ? tx(value.own, '', { passive, said: value.said }) : '') : value]));
    const said = fill(chosen, values);
    if (said !== chosen) noteFinished(said, Object.values(values), [key, params, template]);
    return said;
}

/** «a», «a and b», «a, b and c». */
export function listWords(words) {
    const list = words.filter(Boolean);
    return list.length < 2 ? list.join('') : fmt('{head} and {last}', { head: list.slice(0, -1).join(', '), last: list.at(-1) });
}

/** Exact, passive host sentence lookup. A miss can lock the whole notice to English. */
export function sentence(english, { code, scope, n } = {}) {
    if (state.plain) return english;
    const core = keyText(english);
    const entry = state.entries[code ? CODE_PREFIX + code : core];
    // A stable code selects the catalog; CSS scopes apply to text keys only.
    const scopedEntry = !code && scope && (scope === CONTEXT_MODE_STRIP
        ? contextModeScopedEntry(state.entries, core, contextModeOption(core)) : state.entries[scopedKey(core, scope)]);
    const scoped = staleCatalog(scopedEntry, english) ? null : entryText(scopedEntry);
    if (typeof scoped === 'string') return unsigned(scoped, english) || null;
    const text = staleCatalog(entry, english) ? null : entryText(entry, n, { storedOnly: true });
    return text ? unsigned(text, english) : state.english ? english : null;  // English is its own words
}

/** `fmt` written into an element, marked so the overlay leaves the rendered result alone. */
export function fmtInto(element, key, params = {}, template = key) {
    const text = fmt(key, params, template);
    if (element) {
        element.textContent = text;
        if (element.dataset) element.dataset.i18nFmt = key;
    }
    return text;
}

// ---------------------------------------------------------------------------
// the DOM overlay
// ---------------------------------------------------------------------------

// EXTERNAL_LINK_MARK (page_icons.js) replaced the typed ↗. Consult the earlier spelling
// only at marked links (including numbered slots), without aliasing dictionary keys globally.
function externalLinkLabel(element) {
    const nodes = element?.childNodes;
    return element?.tagName === 'A' && nodes?.length === 2 && nodes[0].nodeType === TEXT_NODE
        && nodes[1].closest?.('.external-link-mark[aria-hidden="true"]') === nodes[1] ? nodes[0] : null;
}

const externalLinkKey = (text) => `${text.trimEnd()} ↗`;
const EDGE_ARROWS = /^(?:[\s\p{Bidi_Control}]*↗[\uFE0E\uFE0F]?)+[\s\p{Bidi_Control}]*|(?:[\s\p{Bidi_Control}]*↗[\uFE0E\uFE0F]?)+[\s\p{Bidi_Control}]*$/gu;

/** Let the shared SVG draw the edge sign. Keep direction controls and meaningful inner arrows. */
export function stripExternalLinkDecoration(text) {
    return text.replace(EDGE_ARROWS, (edge) => edge.replace(/[^\p{Bidi_Control}]/gu, ''));
}

/** A marked piece of a sentence (a name, a path, words its producer already said): its place is in the key, its text is not.
 *  What the server said (`data-i18n-server`) is a text of its own: the page cannot tell a sentence of the program from one
 *  with a name in it, so it is asked for as the server's, and the server buys it only if the program itself spells it. */
const opaque = (slot) => slot.closest?.('[data-i18n-authored],[data-i18n-skip],[data-i18n-fmt],[data-i18n-server]') === slot;

const externalLinkWords = (translated, source) => stripExternalLinkDecoration(translated) + source.slice(source.trimEnd().length);

function isInlineComposite(element) {
    if (!element || element.nodeType !== ELEMENT_NODE || !element.childNodes) return false;
    let textCount = 0;
    let inlineCount = 0;
    for (const child of element.childNodes) {
        if (child.nodeType === TEXT_NODE) {
            if (String(child.nodeValue).trim()) textCount += 1;
            if (madeOf(textSource(child))) return false;  // `fmt` made it: what stands beside it is another phrase
        } else if (child.nodeType === ELEMENT_NODE) {
            if (!INLINE_TAGS.has(child.tagName)) return false;
            if (child.tagName !== 'BR' && child.childNodes && !externalLinkLabel(child)
                && [...child.childNodes].some((n) => n.nodeType !== TEXT_NODE)) return false;
            inlineCount += 1;
        } else {
            return false;
        }
    }
    return textCount > 0 && inlineCount > 0;
}

function inlineKey(element, typedExternalArrow = false) {
    let key = '';
    const slots = [];
    for (const child of element.childNodes) {
        if (child.nodeType === TEXT_NODE) key += child.nodeValue;
        else {
            slots.push(child);
            const label = externalLinkLabel(child);
            const inner = opaque(child) ? '' : label ? (typedExternalArrow ? externalLinkKey(label.nodeValue) : label.nodeValue.trimEnd())
                : child.tagName === 'BR' ? '' : [...(child.childNodes || [])].map((n) => n.nodeValue || '').join('');
            key += `<${slots.length}>${inner}</${slots.length}>`;
        }
    }
    return { key: keyText(key), slots };
}

function slotTextNode(slot) {
    const first = slot.childNodes?.[0];
    return slot.childNodes?.length === 1 && first.nodeType === TEXT_NODE ? first : externalLinkLabel(slot);
}

function restoreSlotTexts(slots, texts) {
    slots.forEach((slot, index) => {
        const node = slotTextNode(slot);
        if (node && typeof texts?.[index] === 'string') node.nodeValue = texts[index];
    });
}

function rebuildInline(element, translated, slots, doc) {
    const nodes = [];
    const re = /<(\d+)>([\s\S]*?)<\/\1>/g;
    let last = 0;
    let match;
    while ((match = re.exec(translated)) !== null) {
        if (match.index > last) nodes.push(doc.createTextNode(translated.slice(last, match.index)));
        const slot = slots[Number(match[1]) - 1];
        if (slot) {
            const inner = match[2];
            const node = slotTextNode(slot);
            if (!IMMUTABLE_INLINE.has(slot.tagName) && slot.tagName !== 'BR' && inner && node && !opaque(slot)) {
                node.nodeValue = externalLinkLabel(slot) ? externalLinkWords(inner, node.nodeValue) : inner;
            }
            nodes.push(slot);
        } else {
            nodes.push(doc.createTextNode(match[0]));
        }
        last = re.lastIndex;
    }
    if (last < translated.length) nodes.push(doc.createTextNode(translated.slice(last)));
    element.replaceChildren(...nodes);
}

function textSource(node) {
    return node.__ouroOut !== undefined && node.nodeValue === node.__ouroOut ? node.__ouroSrc : node.nodeValue;
}

/** Original chrome attribute when its overlay translation is still in place. */
export function chromeAttributeSource(el, attr, current = attr === 'title' ? el.title : el.getAttribute(attr)) {
    const stash = el.__ouroAttrs?.[attr];
    return stash && current === stash.out ? stash.src ?? stash.fallback : current;
}

/** The source of a plain-text chrome label, not the overlay's rendered words. */
export function chromeTextSource(el) {
    if (el.__ouroCodeText) return el.__ouroCodeText.english;
    const node = el.firstChild;
    return node?.nodeType === TEXT_NODE && node === el.lastChild ? textSource(node) : el.textContent;
}

/** Resolve a mounted label and report the catalog miss. Text keys include the sign; catalog words gain it. */
export function catalogLabel(el, code, source, sign = '') {
    if (state.plain) return source + sign;
    const words = tr(code, source, null);
    const catalog = words === null ? null : { text: words + sign, provenance: codeEntry(code, source).provenance };
    return lookupRenderedString(source + sign, el, state.entries, '', catalog).text;
}

function chromeOverride(source, el, code) {
    if (state.plain || !source) return undefined;
    const entry = code && state.entries[CODE_PREFIX + code];
    const result = lookupRenderedString(source, el, state.entries, '', staleCatalog(entry, source) ? null : entry);
    return result.found ? result.text : undefined;
}

/** Patch a plain label in place; a catalog-backed label resolves its own scope without overlaying translated text. */
export function patchChromeText(el, source, code, english = source) {
    const coded = Boolean(code);
    const wasCoded = el.hasAttribute('data-i18n-skip');
    if (wasCoded !== coded) el.toggleAttribute('data-i18n-skip', coded);
    if (coded) {
        const prior = el.__ouroCodeText;
        if (prior?.english !== english || prior?.code !== code) el.__ouroCodeText = { english, code };
        if (el.firstChild?.__ouroSrc !== undefined) {
            delete el.firstChild.__ouroSrc;
            delete el.firstChild.__ouroOut;
        }
        const out = chromeOverride(english, el, code) ?? english;
        if (el.textContent !== out) el.textContent = out;
        return;
    }
    if (wasCoded) delete el.__ouroCodeText;
    if (chromeTextSource(el) !== source) el.textContent = source;
    if (wasCoded) translateNow(el);
}

/** Patch chrome at its English source. A supplied fallback has already been rendered by its producer:
 * a whole literal may override a composition; a single catalog word wins on equal provenance and loses
 * to a matching scope or stronger literal. A null source is opaque, never reported as a miss. */
export function patchChromeAttribute(el, attr, source, fallback, code) {
    const current = attr === 'title' ? el.title : el.getAttribute(attr);
    const prior = el.__ouroAttrs?.[attr];
    let out = source;
    if (fallback !== undefined) {
        out = chromeOverride(source, el, code) ?? (code ? source : fallback);
        if (!prior || prior.src !== source || prior.out !== out || prior.fallback !== fallback || prior.code !== code) {
            (el.__ouroAttrs ||= {})[attr] = { src: source, out, fallback, code };
        }
        if (current === out) return;
    } else {
        if (prior?.fallback === undefined && chromeAttributeSource(el, attr, current) === source) return;
        // A new source can spell the old translation; it still needs an overlay pass.
        if (prior) delete el.__ouroAttrs[attr];
    }
    if (attr === 'title') el.title = out;
    else el.setAttribute(attr, out);
}

/**
 * DOM side of the overlay. `applyTo` is idempotent: the English original is stashed on each
 * rewritten node/attribute/composite, so a second pass (a dictionary update, a switch back)
 * starts from the source string, never from a translation.
 */
export function createTranslator({
    excludeSelector = EXCLUDE_SELECTOR, skipRoots = SKIP_ROOTS, userContent = USER_CONTENT,
    requestFrame = (fn) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(fn) : setTimeout(fn, 16)),
} = {}) {
    let observer = null;
    let pending = null;
    const roots = [skipRoots, userContent].filter(Boolean).join(',');
    const blocked = (el) => Boolean(roots && el && el.closest && el.closest(roots));
    const excluded = (el) => blocked(el) || Boolean(excludeSelector && el && el.closest && el.closest(excludeSelector))
        || Boolean(el && el.dataset && el.dataset.i18nFmt !== undefined);

    function applyTextNode(node) {
        const current = node.nodeValue;
        // Our own last output still in place → retranslate from the stored English;
        // anything else means the app rewrote the node, so that value is the source.
        const source = textSource(node);
        const external = externalLinkLabel(node.parentElement) === node;
        const key = external ? keyText(externalLinkKey(source)) : source;
        const { text: translated, found } = external
            ? lookupRenderedString(source.trimEnd(), node.parentElement, state.entries, key)
            : lookupLine(source, node.parentElement);
        const out = external ? (found ? externalLinkWords(translated, source) : source) : translated;
        if (!found && String(source).trim()) noteUnknown(key, { role: roleOf(node.parentElement) }, node.parentElement);
        if (out === source) {
            delete node.__ouroSrc;
            delete node.__ouroOut;
            if (current !== source) node.nodeValue = source;
            return;
        }
        node.__ouroSrc = source;
        node.__ouroOut = out;
        if (current !== out) node.nodeValue = out;
    }

    function roleOf(el) {
        if (!el) return '';
        const tag = String(el.tagName || '').toLowerCase();
        if (tag === 'button' || tag === 'option' || tag === 'label' || tag === 'h1' || tag === 'h2' || tag === 'h3') return tag;
        return el.getAttribute?.('role') || tag;
    }

    function applyAttr(el, attr) {
        const current = el.getAttribute(attr);
        if (current === null) return;
        const prior = el.__ouroAttrs?.[attr];
        if (prior?.fallback !== undefined && current === prior.out) {
            patchChromeAttribute(el, attr, prior.src, prior.fallback, prior.code);
            return;
        }
        const source = chromeAttributeSource(el, attr, current);
        const { text: out, found } = lookupLine(source, el);
        if (!found && String(source).trim()) noteUnknown(source, { role: attr }, el);
        if (out === source) {
            if (el.__ouroAttrs) delete el.__ouroAttrs[attr];
            if (current !== source) el.setAttribute(attr, source);
            return;
        }
        el.__ouroAttrs = el.__ouroAttrs || {};
        el.__ouroAttrs[attr] = { src: source, out };
        if (current !== out) el.setAttribute(attr, out);
    }

    function applyElementAttrs(el) {
        // Inputs are excluded as content but their placeholder/title/aria-label are chrome,
        // so attributes are gated by the blocked roots only, and by the mark of an element that names a
        // person's thing in one (a dialog labelled by its file) while the words inside it are chrome.
        if (blocked(el) || el.closest?.('[data-i18n-skip-attrs]') === el) return;
        for (const attr of ATTRS) applyAttr(el, attr);
    }

    function applyInline(el) {
        const doc = el.ownerDocument || (typeof document !== 'undefined' ? document : null);
        if (!doc || typeof doc.createTextNode !== 'function' || typeof el.replaceChildren !== 'function') return;
        const { key, slots } = inlineKey(el);
        const prior = el.__ouroInline;
        // Our own output still in place → the source is the stashed English. Otherwise the app
        // rewrote the composite: what stands now IS the source, and the stash (the nodes and slots
        // of the sentence that was there before) is dropped — never put back over the app's update.
        const stash = prior && key === prior.out ? prior : null;
        if (prior && !stash) delete el.__ouroInline;
        const source = stash ? stash.src : key;
        const earlier = stash ? stash.earlier : (slots.some(externalLinkLabel) ? inlineKey(el, true).key : '');
        const { text: translated, found } = lookupRenderedString(source, el, state.entries, earlier);
        // Idempotent: our output stands and the translation has not changed → not one DOM write
        // (a write here would wake the observer, which would bring the node back here, forever).
        if (stash && translated === stash.text) return;
        if (stash) restoreSlotTexts(stash.slots, stash.slotTexts);  // the slots' English back before any rebuild
        if (translated === source || (earlier && translated === earlier)) {
            if (stash) {
                el.replaceChildren(...stash.nodes);
                delete el.__ouroInline;
            } else if (!found && source) {
                noteUnknown(earlier || source, { role: 'inline', tags: slots.length }, el);
            }
            return;
        }
        const originals = stash ? stash.nodes : [...el.childNodes];
        const originalSlots = stash ? stash.slots : slots;
        const originalTexts = stash ? stash.slotTexts : slots.map((slot) => (opaque(slot) ? null : slotTextNode(slot)?.nodeValue ?? null));
        if (stash) el.replaceChildren(...stash.nodes);
        rebuildInline(el, translated, originalSlots, doc);
        el.__ouroInline = { src: source, earlier, out: inlineKey(el).key, text: translated, nodes: originals, slots: originalSlots, slotTexts: originalTexts };
    }

    /** The composite a text node belongs to: its parent, or — for the text of an inline
     *  element such as <strong> — the grandparent that holds the sentence. */
    function compositeOf(node) {
        const parent = node.parentElement;
        if (!parent) return null;
        if (parent.__ouroInline || isInlineComposite(parent)) return parent;
        const holder = INLINE_TAGS.has(parent.tagName) && !opaque(parent) ? parent.parentElement : null;
        if (holder && !excluded(holder) && (holder.__ouroInline || isInlineComposite(holder))) return holder;
        return null;
    }

    function applyTo(root) {
        if (!root) return;
        if (root.nodeType === TEXT_NODE) {
            const parent = root.parentElement;
            if (!parent || excluded(parent)) return;
            const composite = compositeOf(root);
            if (composite) applyInline(composite);
            else applyTextNode(root);
            return;
        }
        if (!root.querySelectorAll) return;  // comment, attribute, detached text
        if (root.nodeType === ELEMENT_NODE && blocked(root)) return;
        const doc = root.ownerDocument || root;
        const composites = new Set();
        const walker = doc.createTreeWalker(root, SHOW_TEXT);
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            const parent = node.parentElement;
            if (!parent || parent.tagName === 'SCRIPT' || parent.tagName === 'STYLE') continue;
            if (excluded(parent)) continue;
            const composite = compositeOf(node);
            if (composite) { composites.add(composite); continue; }
            applyTextNode(node);
        }
        for (const el of composites) applyInline(el);
        if (root.nodeType === ELEMENT_NODE) applyElementAttrs(root);
        root.querySelectorAll('[placeholder],[title],[aria-label]').forEach(applyElementAttrs);
    }

    function restore(root) {
        if (!root || !root.querySelectorAll) return;
        const doc = root.ownerDocument || root;
        const walker = doc.createTreeWalker(root, SHOW_TEXT);
        const texts = [];
        for (let node = walker.nextNode(); node; node = walker.nextNode()) texts.push(node);
        for (const node of texts) {
            if (node.__ouroSrc === undefined) continue;
            if (node.nodeValue === node.__ouroOut) node.nodeValue = node.__ouroSrc;
            delete node.__ouroSrc;
            delete node.__ouroOut;
        }
        const elements = [root, ...root.querySelectorAll('*')];
        for (const el of elements) {
            if (el.__ouroInline) {
                if (inlineKey(el).key === el.__ouroInline.out) {
                    restoreSlotTexts(el.__ouroInline.slots, el.__ouroInline.slotTexts);
                    el.replaceChildren(...el.__ouroInline.nodes);
                }
                delete el.__ouroInline;
            }
            if (el.__ouroAttrs) {
                for (const [attr, stash] of Object.entries(el.__ouroAttrs)) {
                    // The language-change event asks the producer for a new fallback. Do not restore over it.
                    if (stash.fallback !== undefined && el.getAttribute(attr) === stash.out) continue;
                    // Only take back an attribute that still holds OUR translation, never one
                    // the app rewrote since.
                    if (el.getAttribute(attr) === stash.out) el.setAttribute(attr, stash.src);
                    delete el.__ouroAttrs[attr];
                }
                if (!Object.keys(el.__ouroAttrs).length) delete el.__ouroAttrs;
            }
        }
    }

    function flush() {
        const batch = pending;
        pending = null;
        if (!batch) return;
        for (const node of batch) {
            if (node.isConnected === false) continue;
            applyTo(node);
        }
    }

    function queue(records) {
        if (!pending) {
            pending = new Set();
            requestFrame(flush);
        }
        for (const record of records) {
            if (record.type === 'childList') record.addedNodes.forEach((node) => pending.add(node));
            else pending.add(record.target);
        }
    }

    function observe(root) {
        if (observer || !root || typeof MutationObserver !== 'function') return;
        observer = new MutationObserver(queue);
        observer.observe(root, {
            childList: true, subtree: true, characterData: true,
            attributes: true, attributeFilter: ATTRS,
        });
    }

    function disconnect() {
        if (observer) observer.disconnect();
        observer = null;
        pending = null;
    }

    return { applyTo, observe, disconnect, restore, applyAttribute(el, attr) {
        if (!blocked(el)) applyAttr(el, attr);
    } };
}

// ---------------------------------------------------------------------------
// language lifecycle
// ---------------------------------------------------------------------------

function collectScopes(entries) {
    const scopes = new Map();
    const scopedSources = new Set();
    const parser = typeof document === 'undefined' ? null : document.documentElement;
    for (const key of Object.keys(entries)) {
        const at = key.indexOf(SCOPE_SEPARATOR);
        if (at < 0) continue;
        const scope = key.slice(at + 1);
        if (!scopes.has(scope)) {
            // Reuse the browser's selector parser without searching the document. A match is not required.
            try {
                parser?.matches?.(scope);
                scopes.set(scope, Boolean(scope));
            } catch (error) {
                if (error.name !== 'SyntaxError') throw error;
                scopes.set(scope, false);
            }
        }
        if (scopes.get(scope)) scopedSources.add(key.slice(0, at));
    }
    return { scopes: [...scopes.keys()].filter(scope => scopes.get(scope)), scopedSources };
}

/**
 * Take a `GET /api/ui/i18n` (or language POST) payload into effect: entries, plural rules,
 * `<html lang>`/`dir`, the overlay on or off. Synchronous; safe without a document.
 */
export function applyPayload(payload) {
    const data = payload && typeof payload === 'object' ? payload : {};
    state.language = String(data.language || '');
    state.english = typeof data.english === 'boolean' ? data.english : englishTag(state.language);
    state.revision = Number(data.revision) || 0;
    state.entries = withEarlierDoorLabels(Object.assign(Object.create(null), data.entries && typeof data.entries === 'object' ? data.entries : {}));
    state.plain = state.english && !Object.keys(state.entries).length;
    Object.assign(state, collectScopes(state.entries));
    // Every translated text the memory holds: a producer that already read its label through
    // `tr` may sit where the overlay walks, and what it wrote is a translation, not a new key.
    // A door's words saved with a typed sign are shown without it (`unsigned`): that form is a translation too.
    state.values = new Set();
    const known = (text) => {
        state.values.add(anyNumbers(text));
        if (TYPED_SIGN_RE.test(text)) state.values.add(anyNumbers(text.replace(TYPED_SIGN_RE, '')));
    };
    for (const entry of Object.values(state.entries)) {
        if (entry && typeof entry.text === 'string') known(entry.text);
        else if (entry && entry.forms && typeof entry.forms === 'object') for (const form of Object.values(entry.forms)) if (typeof form === 'string') known(form);
    }
    const stored = data.plural_select;
    state.pluralMap = !state.plain && stored && typeof stored === 'object' && stored.map && typeof stored.map === 'object' ? stored : null;
    state.plural = state.plain ? null : makePluralRules(state.language || 'en');
    state.profile = data.profile && typeof data.profile === 'object' ? data.profile : null;
    state.stats = data.stats && typeof data.stats === 'object' ? data.stats : null;
    state.languages = Array.isArray(data.languages) ? data.languages : [];
    state.payload = payload && typeof payload === 'object' ? payload : null;
    reportedAtRevision.clear();
    misses.clear();
    try {
        localStorage.setItem(LANGUAGE_STORAGE_KEY, state.english ? '' : state.language);
    } catch {
        // Private mode / blocked storage: the gateway is the SSOT anyway.
    }
    if (typeof document === 'undefined' || !document.body) return state;
    if (state.plain) {
        if (translator) {
            translator.disconnect();
            backToEnglish(document.body);
        }
    } else {
        translator = translator || createTranslator();
        translator.applyTo(document.body);
        translator.observe(document.body);
    }
    document.documentElement.lang = state.english ? 'en' : state.language;
    if (state.profile?.direction === 'rtl') document.documentElement.dir = 'rtl';
    else document.documentElement.removeAttribute('dir');
    if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
        window.dispatchEvent(new CustomEvent('ouro:language-changed', {
            detail: { language: state.language, english: state.english, revision: state.revision },
        }));
    }
    return state;
}

/** The overlay's own words go back to their source, and phrases their producers said in the last language are said again. */
function backToEnglish(root) { translator.restore(root); translator.applyTo(root); }

/** Chrome put under <body> and measured at once (a menu placed against its row): the overlay translates it now, as its own,
 *  not at the next frame. A `returning` control also takes back what an English switch missed while it was out. */
export function translateNow(root, { returning = false } = {}) {
    if (!state.plain && translator && root) translator.applyTo(root);
    else if (returning && translator && root) backToEnglish(root);
}

/** Recheck a small mounted control whose scope can change without a mutation the overlay observes. */
export function refreshScopedChrome(root, attr) {
    if (!state.scopedSources.size || !translator || !root) return;
    const catalog = attr ? null : root.__ouroCodeText;
    const source = attr ? chromeAttributeSource(root, attr) : catalog?.english ?? chromeTextSource(root);
    if (!state.scopedSources.has(keyText(source))) return;
    if (attr) translator.applyAttribute(root, attr);
    else if (catalog) patchChromeText(root, catalog.english, catalog.code);
    else if (root.firstChild?.nodeType === TEXT_NODE) translator.applyTo(root.firstChild);
}

/** Last tag this browser painted; the gateway is the SSOT when it answers. */
export function storedLanguage() {
    try {
        return localStorage.getItem(LANGUAGE_STORAGE_KEY) || '';
    } catch {
        return '';
    }
}

/** The gateway's answer, or null when it brought no dictionary and the words in force stay. The server answers this read even
 *  when it could not read its file (`memory_error` beside an empty dictionary); another language it names is followed. */
async function fetchPayload(fallbackTag) {
    try {
        const read = await apiClient.uiI18n(fallbackTag);
        const unread = read.memory_error && (!read.chosen || read.language === state.language);
        return unread && Object.keys(state.entries).length ? null : read;
    } catch {
        // Offline or pre-gateway. With nothing in force yet: paint nothing new, remember the tag so the next read wins.
        return state.payload ? null : { language: fallbackTag || '', english: englishTag(fallbackTag), entries: {}, revision: 0 };
    }
}

/**
 * Switch the document to `tag`. With `payload` (a POST/GET body) nothing is fetched;
 * without it the gateway is read. Serialized: concurrent calls apply in order.
 */
export function setLanguage(tag, payload = null) {
    const run = async () => {
        const read = payload || await fetchPayload(tag);
        return read ? applyPayload(read) : state;
    };
    switching = switching.then(run, run);
    return switching;
}

/** Re-read the gateway (after a `ui_language_changed` / `ui_i18n_updated` frame, on reconnect). */
export function refreshDictionary() {
    return setLanguage(state.language, null);
}

/** Boot: paint from the last known tag immediately, then let the gateway decide. */
export function bootLanguage() {
    return setLanguage(storedLanguage(), null);
}
