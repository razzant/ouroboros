/** How a rendered English string becomes a key of the translation memory (i18n.js). Pure text rules. */

// A key is the text as the reader sees it: runs of ASCII whitespace (a template literal's line
// breaks and indentation) collapse to one space, so the same sentence has one key in every
// source layout and in every client. The memory applies the same rule to reported keys.
const KEY_WHITESPACE_RE = /[ \t\n\r\f\v]+/g;
export function keyText(text) { return String(text ?? '').replace(KEY_WHITESPACE_RE, ' ').trim(); }

// One value however it is written: 7, -3, 12.3, 1,234,567, 09:30, 3/20, 7.14.9, 2026-12-24. The digits of a slot
// (`<1>`, `{n2}`) are no value.
const VALUES_RE = /<\/?\d+>|\{[^{}]*\}|-?\d+(?:[.,:/-]\d+)*/g;
const isSlot = (found) => found[0] === '<' || found[0] === '{';

/** A rendered string with its numbers as slots: the only one is `{n}` (it selects the plural form), several are
 *  `{n1}`, `{n2}`… in their order. Null without a number, or when a string says nothing but numbers. */
export function numberSlots(core) {
    const values = (core.match(VALUES_RE) || []).filter((found) => !isSlot(found));
    if (!values.length) return null;
    let at = 0;
    const key = core.replace(VALUES_RE, (found) => (isSlot(found) ? found : values.length === 1 ? '{n}' : `{n${at += 1}}`));
    return /\p{L}/u.test(key.replace(/\{n\d*\}/g, '')) ? { key, values } : null;
}

/** A translated number template with the rendered string's own numbers back in their places. */
export const fillNumbers = (text, values) => text.replace(/\{n(\d*)\}/g, (slot, at) => values[at ? at - 1 : 0] ?? slot);

const PLACEHOLDER_RE = /\{([A-Za-z_][A-Za-z0-9_]*)\}/g;
/** A template with its `{name}` places filled. */
export const fill = (template, params) => String(template).replace(PLACEHOLDER_RE, (match, name) => (name in params ? String(params[name]) : match));

// A web address, a path or a timestamp: no words, whatever letters it has.
const ADDRESS_RE = /^(?:https?:\/\/|\/|~\/|[A-Za-z]:\\)|^\d{4}-\d{2}-\d{2}[T ]/;

/** The template a rendered string reports as its miss ("12.3 KB" → "{n} KB", "41% used · resets in 3d" →
 *  "{n1}% used · resets in {n2}d"), or the string itself. One memory entry then covers every value. */
export function missKeyFor(text) {
    const core = keyText(text);
    return (ADDRESS_RE.test(core) ? null : numberSlots(core))?.key ?? core;
}

/** The same phrase whatever its numbers and wherever it stands in a line: every number is one `{n}`. */
export const anyNumbers = (text) => missKeyFor(text).replace(/\{n\d+\}/g, '{n}');

const ENTITIES = { '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'" };
/** The texts a page reads back from a string written as HTML: markup in it parts it, escaped characters come back. */
export function asRead(html) {
    const text = String(html);
    return /[<&]/.test(text) ? [text, ...text.split(/<[^<>]*>/).map((part) => part.replace(/&(?:amp|lt|gt|quot|#39);/g, (code) => ENTITIES[code]))] : [text];
}

// The memory's own bound on a key (ouroboros/i18n_memory.py MAX_KEY_CHARS): a Settings help
// paragraph of several sentences is an ordinary key; the gateway refuses anything longer.
const MAX_KEY_CHARS = 2000;

/** Shape, not meaning: what can never translate (numbers, addresses, paths, timestamps, a single letter, a template
 *  whose words are all values, a text with no Latin letter: the page's own English has one, the names of its slots
 *  do not count). */
export function looksVolatile(text) {
    const value = String(text || '').trim();
    if (!value || value.length > MAX_KEY_CHARS || ADDRESS_RE.test(value)) return true;
    const words = value.replace(/\{[^{}]*\}/g, '');
    return /^[\W\d_]*$/.test(words) || (words.match(/\p{L}/gu) || []).length < (words === value ? 2 : 1);
}
