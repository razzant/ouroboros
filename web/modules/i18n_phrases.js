/** What `fmt` filled is a finished phrase, never a label: its template is what gets asked for. The overlay and `tx`
 *  meet the phrase again wherever its producer put it (text, a title, an aria-label, a toast) and never ask for it; one
 *  that stands there whole they say again when its template's translation arrives (i18n.js). */
import { anyNumbers, asRead, keyText } from './i18n_keys.js';

const KEPT = 20000;  // a few megabytes at most: a page open for weeks lets go of what was said longest ago
const heard = new Map();    // the very strings `fmt` made: what it was given, and the runs kept for each
const runs = new Map();     // their runs of pieces, for a line that holds a phrase among other words
const around = new Map();   // the words around the marked names of a phrase written as markup, in their order
const keep = (kept, text, what = null) => {
    kept.delete(text);
    kept.set(text, what);
    if (kept.size > KEPT) kept.delete(kept.keys().next().value);
};
let longest = 1;  // pieces in the longest run kept: no longer run of a line's pieces can be one
/** The pieces a line is joined of: facts parted by a dot, also where markup left it at the edge, and sentences. A link's
 *  arrow, a sentence's last mark and its capital are no part of the words: the line around a phrase may give it either. */
const pieces = (text) => keyText(text).replace(/ ↗$/, '').split(/(?:^| )·(?= |$)|(?<=[.!?…:]) /)
    .map((piece) => piece.trim().replace(/[.!?…:]$/, '').replace(/^\p{Lu}/u, (first) => first.toLowerCase())).filter(Boolean);
const orderOf = (texts) => anyNumbers(texts.map(keyText).filter(Boolean).join(' <> '));

/** `values`: what was filled in. One said alone may spell a label (a place called Settings), so it is not kept. A run that
 *  holds a word of them is kept without its numbers (a clock adds one and not one a minute); counts alone ("3 files") are
 *  kept as they stand, since another screen may show such a label without `fmt`, with its own number.
 *  `made`: the arguments of `fmt`, to say the phrase again. */
export function noteFinished(said, values, made) {
    const text = keyText(said), again = heard.get(text);
    const kept = again?.kept || [];
    if (!again) {
        const alone = new Set(values.flatMap((value) => asRead(String(value))).map(keyText).filter(Boolean));
        if (alone.has(text)) return;
        const worded = [...alone].some((value) => /\p{L}/u.test(value));
        const [whole, ...parts] = asRead(said).map(keyText);
        const [holding, bare] = [true, false].map((holds) => parts.filter((part) => part && !alone.has(part) && holds === [...alone].some((value) => part.includes(value))));
        for (const words of parts.length ? holding : [whole]) {
            const run = pieces(words);
            if (!worded && !words.includes(' · ')) continue;  // known by its very text
            longest = Math.max(longest, run.length);
            kept.push(worded ? anyNumbers(run.join(' · ')) : run.join(' · '));
        }
        if (parts.length > 1 && bare.length + holding.length) keep(around, orderOf(parts.filter((part) => !alone.has(part))));
    }
    keep(heard, text, again || { made, kept });
    for (const run of kept) keep(runs, run);
}
const known = (run) => runs.has(run) || runs.has(anyNumbers(run));

/** The facts of a line joined by a dot, each looked up and asked for by itself; those one finished phrase holds stay
 *  together (`finished`). Any other text is its own only fact, and so is one with slots of markup or several paragraphs. */
export function factsOf(text) {
    const facts = /[<\n]/.test(String(text).trim()) ? [keyText(text)] : keyText(text).split(/(?:^| )·(?: |$)/), said = [];
    for (let from = 0, to; from < facts.length; from = to) {
        to = Math.min(facts.length, from + longest);
        while (to > from + 1 && !known(pieces(facts.slice(from, to).join(' · ')).join(' · '))) to -= 1;
        const fact = facts.slice(from, to).join(' · ');
        said.push({ text: fact, finished: !fact || heard.has(fact) || isFinished(fact) });
    }
    return said;
}

/** Whether the texts that stand between an element's marked names are, in this order, the words of a phrase. */
export const aroundNames = (texts) => around.has(orderOf(texts));

/** What `fmt` was given for this very text; nothing for any other. */
export const madeOf = (text) => heard.get(keyText(text))?.made || null;

/** Whether `fmt` made this text, or pieces that stand next to each other in it. */
function isFinished(text) {
    const line = pieces(text);
    for (let from = 0; from < line.length; from += 1) {
        for (let to = from + 1; to <= Math.min(line.length, from + longest); to += 1) {
            if (known(line.slice(from, to).join(' · '))) return true;
        }
    }
    return false;
}
