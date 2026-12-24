// What the Files page says about its own actions, kept as facts: a fixed English template and the values it was said
// with. The words are filled from the translation memory on every paint, so another interface language rewrites a
// line already on screen in place (the page is not read again, the editor, selection and focus stay), and the memory
// is asked for the template, never for the name, path or diagnostic someone else wrote: those stand in it as written.
import { fmt, isEnglish, lookupString, missKeyFor, withPassiveLookups } from './i18n.js';
import { formatBytes, isSize, number } from './storage_format.js';
import { setInlineStatus } from './ui_primitives.js';

/** The code the writers answer 409 with when the target exists (gateway/files.py PATH_ALREADY_EXISTS). */
export const PATH_ALREADY_EXISTS = 'path_already_exists';

/** One sentence: `template` is the English the memory is keyed by, `params` its values; a value that is itself a fact
 *  is said first and stands in the sentence like any other value. */
export const say = (template, params = {}) => ({ template, params });
const isFact = (value) => Boolean(value) && typeof value === 'object' && (typeof value.template === 'string' || Array.isArray(value.parts));

/** A dotted line (`9 bytes · editable`): the file's size, read again each time the line is said (a small size is words
 *  with a unit), then notes that are facts or text kept as it came (a media type). A part that is a function is given the
 *  element the line is painted in. */
export const sizeLine = (bytes, ...notes) => ({ parts: [(element) => sizeWords(bytes, element), ...notes] });

// The size as the English reads it, which is what the number-aware entries an earlier memory holds (`{n} bytes`,
// `{n} KB`) are keyed by. Below a thousand `formatBytes` says it through a translated template; above, it is English.
const englishSize = (bytes) => (bytes < 1e3 ? `${number(bytes)} ${Number(bytes) === 1 ? 'byte' : 'bytes'}` : formatBytes(bytes));

/**
 * A file's size in the language now in force. The overlay read the rendered size before these cells were said from facts, so
 * an entry saved for it (`{n} KB`, `{n} bytes`, an owner's or an import's, scoped to the element or not) still answers first,
 * its `{n}` filled with the figure as written. A stronger pin on today's key outranks an older unscoped entry.
 * Otherwise a small size is said by `formatBytes`'s own template, and a larger one is asked for as its fixed unit template
 * (`{n} KB`, the key the overlay used): the memory is asked for that template only, never for the figure, a name or content.
 */
export function sizeWords(bytes, element = null) {
    if (!isSize(bytes)) return '';
    if (!isEnglish()) {
        const english = englishSize(bytes), larger = bytes >= 1e3;
        const n = larger ? english.slice(0, english.indexOf(' ')) : bytes;
        const current = larger ? missKeyFor(english) : Number(bytes) === 1 ? '{n} byte' : '{count} bytes';
        const { text, found } = lookupString(english, element, undefined, { key: current, n: Number(n) });
        if (found) return text;
        if (larger) return fmt(current, { n });
    }
    return formatBytes(bytes);
}

const HOLDS_A_VALUE = /\{[A-Za-z_][A-Za-z0-9_]*\}/;

/**
 * A sentence with nothing to fill in (`Saved.`) is read where it is painted, as the page overlay read it before the line
 * was said from a fact: an entry the memory scopes to that element (`Saved.` under `#files-preview-status`, an owner's or
 * an import's pin) answers first, then the plain one. A sentence the memory lacks falls to `fmt`, which asks for it. A
 * template that holds a value is never looked up as text: its value is a name or a diagnostic someone wrote.
 */
function fixedWords(template, element) {
    if (element && !isEnglish() && !HOLDS_A_VALUE.test(template)) {
        const { text, found } = lookupString(template, element);
        if (found) return text;
    }
    return fmt(template);
}

/** A fact, or several said one after another, as text. `element` is where the words are painted: it scopes the
 *  sentences that have nothing to fill in. */
export function factText(fact, element = null) {
    if (Array.isArray(fact)) return fact.map((one) => factText(one, element)).join(' ');
    if (Array.isArray(fact.parts)) {
        return fact.parts.map((part) => (typeof part === 'function' ? part(element) : typeof part === 'string' ? part : factText(part, element))).filter(Boolean).join(' · ');
    }
    const named = Object.entries(fact.params || {});
    if (!named.length) return fixedWords(fact.template, element);
    const params = {};
    for (const [name, value] of named) params[name] = isFact(value) || Array.isArray(value) ? factText(value, element) : value;
    return fmt(fact.template, params);
}

const firstTemplate = (fact) => (Array.isArray(fact) ? firstTemplate(fact[0]) : fact?.template);

const detailOf = (err) => (err instanceof Error ? err.message : String(err));  // a diagnostic is shown as it came

/** What a finished action says when the folder it changed could not be read again: its own words, then the failure. */
export const refreshFailed = (done, err) => [done, say('Folder refresh failed: {detail}', { detail: detailOf(err) })];

/**
 * The words of an action that failed. A writer that found its target there answers 409 with `code` and the
 * `name` it met: the action's own sentence, `collision`, says that and is the whole answer. An older or other answer, a
 * lost connection or an unknown code reads as it came inside the static wrapper, never parsed for its English.
 */
export function requestFailed(err, collision = '') {
    const body = err?.status === 409 && err.body && typeof err.body === 'object' ? err.body : null;
    const name = collision && body?.code === PATH_ALREADY_EXISTS && typeof body.name === 'string' && body.name ? body.name : '';
    return name ? say(collision, { name }) : say('Request failed: {detail}', { detail: detailOf(err) });
}

/**
 * The status line, the preview's path and meta lines and each file row's size, said from facts. Anything else that writes a
 * line (`text`, a file's path, an unrelated meta) takes the fact away, so a language change never paints over words this
 * page did not say. A change says them again only while `page` is in sight: put away, the page owes one pass, paid by
 * `returned` when the shell shows it again, however many changes came between. The pass paints what the page already holds
 * and reads nothing.
 */
export function bindFilesWords({ page = null, statusEl, pathEl = null, metaEl, listEl = null, notesEl = null, entries = () => [] }) {
    let status = null;
    let path = null;
    let meta = null;
    let owed = false;
    function paintStatus() {
        if (!status) {
            delete statusEl.dataset.i18nFmt;
            setInlineStatus(statusEl, '', 'muted');
            statusEl.hidden = true;
            return;
        }
        // The overlay never reads these words, whatever they hold: a name or a diagnostic in them is not interface text
        // (i18n.js EXCLUDE_SELECTOR). The mark stands before a word is written and for every line, whatever it is made of.
        statusEl.dataset.i18nFmt = firstTemplate(status.fact) ?? '';
        // The line is what its scoped entries describe (`Saved.` on `#files-preview-status[data-tone="ok"]`): its tone and
        // its visibility stand before the words are looked up, never the previous line's.
        setInlineStatus(statusEl, statusEl.textContent, status.tone);
        statusEl.hidden = false;
        setInlineStatus(statusEl, factText(status.fact, statusEl), status.tone);
    }
    function paintPreview() {
        if (!notesEl) return;
        sayNotes(notesEl);
        sayFields(notesEl);
    }
    function paint() {
        withPassiveLookups(() => {  // a line said again reports nothing to the generator
            if (status) paintStatus();
            if (path) pathEl.textContent = factText(path, pathEl);
            if (meta) metaEl.textContent = factText(meta, metaEl);
            if (listEl) sayRowSizes(listEl, entries());
            paintPreview();
        });
    }
    return {
        /** `what`: a template, a fact or several facts; empty clears the line. */
        status(what, tone = 'muted', params = {}) {
            status = what ? { fact: typeof what === 'string' ? say(what, params) : what, tone } : null;
            paintStatus();
        },
        /** The next letter clears what was said, except a warning: it is about the file, and stands until that is read or saved. */
        typed() { if (status?.tone !== 'warn') this.status(''); },
        /** `what`: a file's own path or name as text, never looked up, or a fact (the nameless draft's `New file`). */
        path(what) {
            path = what && typeof what === 'object' ? what : null;
            pathEl.textContent = path ? factText(path, pathEl) : what || '';
        },
        /** `what`: plain text (another producer's, kept as it is) or a fact. */
        meta(what) {
            meta = what && typeof what === 'object' ? what : null;
            metaEl.textContent = meta ? factText(meta, metaEl) : what || '';
        },
        /** The size cells of the rows just drawn, said in the language now in force once they stand in the list. A size
         *  whose template the memory lacks reports it (`{count} bytes`, `{n} KB`); a language change says them again
         *  passively and reports nothing. */
        sizes() {
            if (listEl) sayRowSizes(listEl, entries());
        },
        // First say the preview's words once its notes and controls are mounted and scoped entries can match.
        preview: paintPreview,
        /** A language change: the same facts said again in place, or, with the page put away, owed. */
        repaint() {
            owed = Boolean(page) && !page.classList.contains('active');
            if (!owed) paint();
        },
        /** The page is shown again: the one pass owed, if a language changed while it was away. */
        returned() {
            if (!owed) return;
            owed = false;
            paint();
        },
    };
}

/**
 * The size each file row of the folder shows, said again in the language now in force (a small size is words with a
 * unit, the rest a figure and a unit): only the cell's text is written, so the rows, the selection and the focus stay.
 * The cell is marked `data-i18n-fmt` where the row is drawn (files.js `renderList`), so the overlay leaves it alone.
 */
function sayRowSizes(listEl, entries) {
    const sizes = new Map();
    for (const entry of entries) if (entry.type === 'file') sizes.set(entry.path, entry.size);
    for (const row of listEl.children) {
        const path = row.dataset?.path;
        const cell = sizes.has(path) ? row.querySelector('.files-entry-size') : null;
        if (!cell) continue;
        const words = sizeWords(sizes.get(path), cell);
        if (cell.textContent !== words) cell.textContent = words;
    }
}

/** A preview note carries its source words; only the mounted note has the scope in which to look them up. */
export function markNote(note, template) {
    note.setAttribute('data-files-note', template);
    note.textContent = template;
    return note;
}

function sayNotes(root) {
    for (const note of root.querySelectorAll('[data-files-note]')) {
        const words = factText(say(note.getAttribute('data-files-note')), note);
        if (note.textContent !== words) note.textContent = words;
    }
}

/** A control's fixed label or placeholder, which the overlay never reads in the editor: it keeps the English it is said
 *  from, and `preview` says it where the control stands. An empty template is written as it is and has nothing to say. */
export function markField(control, attr, template) {
    if (template) control.setAttribute(`data-files-${attr}`, template);
    control.setAttribute(attr, template);
}

/** Only the attribute is written, when its words change: the control's text, selection and focus stay. */
function sayFields(root) {
    for (const attr of ['aria-label', 'placeholder']) {
        for (const control of root.querySelectorAll(`[data-files-${attr}]`)) {
            const words = factText(say(control.getAttribute(`data-files-${attr}`)), control);
            if (control.getAttribute(attr) !== words) control.setAttribute(attr, words);
        }
    }
}
