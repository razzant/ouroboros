/** What `fmt` filled is a finished phrase, never a label: its template is what gets asked for. The overlay and `tx`
 *  meet the phrase again wherever its producer put it (text, a title, an aria-label, a toast) and never ask for it; one
 *  that stands there whole they say again when its template's translation arrives (i18n.js). */
import { anyNumbers, asRead, keyText } from './i18n_keys.js';

const KEPT = 20000;  // a few megabytes at most: a page open for weeks lets go of what was said longest ago
const phrases = new Map();  // without their numbers: a clock adds one phrase and not one a minute
const between = new Map();  // a phrase's own words between two pieces of markup ("Open <b>…</b>"): they may spell a label
const heard = new Map();    // the very strings taken in: what `fmt` was given, and the phrases kept for each
const keep = (kept, text, what = null) => {
    kept.delete(text);
    kept.set(text, what);
    if (kept.size > KEPT) kept.delete(kept.keys().next().value);
};
let longest = 1;  // pieces in the longest phrase taken in: no longer run of a line's pieces can be one
/** The pieces a line is joined of: facts parted by a dot, also where markup left it at the edge, and sentences. A link's
 *  arrow, a sentence's last mark and its capital are no part of the words: the line around a phrase may give it either. */
const pieces = (text) => keyText(text).replace(/ ↗$/, '').split(/(?:^| )·(?= |$)|(?<=[.!?…:]) /)
    .map((piece) => piece.trim().replace(/[.!?…:]$/, '').replace(/^\p{Lu}/u, (first) => first.toLowerCase())).filter(Boolean);

/** `values`: what was filled in. One said alone may spell a label (a place called Settings), so it is not kept. A count
 *  ("3 files") is known by its very text alone: another screen may show such a label without `fmt`, with its own number.
 *  `made`: the arguments of `fmt`, to say the phrase again. */
export function noteFinished(said, values = [], made = null) {
    const text = keyText(said), again = heard.get(text);
    const kept = again?.kept || [];
    if (!again) {
        const alone = new Set(values.flatMap((value) => asRead(String(value))).map(keyText).filter(Boolean));
        if (alone.has(text)) return;
        const worded = [...alone].some((value) => /\p{L}/u.test(value)) || !values.length;
        for (const [at, words] of asRead(said).map(keyText).entries()) {
            if (alone.has(words) || !words) continue;
            if (at && ![...alone].some((value) => words.includes(value))) { keep(between, anyNumbers(words)); continue; }
            const parts = pieces(words);
            if (!worded && parts.length < 2) continue;
            longest = Math.max(longest, parts.length);
            kept.push(anyNumbers(parts.join(' · ')));
        }
    }
    keep(heard, text, again || { made, kept });
    for (const phrase of kept) keep(phrases, phrase);
}

/** The facts of a line joined by a dot, each looked up and asked for by itself; those one finished phrase holds stay
 *  together (`finished`). Any other text is its own only fact, and so is one with slots of markup or several paragraphs. */
export function factsOf(text) {
    const facts = /[<\n]/.test(String(text).trim()) ? [keyText(text)] : keyText(text).split(/(?:^| )·(?: |$)/), said = [];
    for (let from = 0, to; from < facts.length; from = to) {
        to = Math.min(facts.length, from + longest);
        while (to > from + 1 && !phrases.has(anyNumbers(pieces(facts.slice(from, to).join(' · ')).join(' · ')))) to -= 1;
        const fact = facts.slice(from, to).join(' · ');
        said.push({ text: fact, finished: !fact || heard.has(fact) || isFinished(fact) });
    }
    return said;
}

/** Whether a text is all words that stood between the marked names of a phrase (`<1></1>` where the name stands). */
export function betweenMarkup(text) {
    const words = String(text).split(/<\/?\d+>/).map(keyText).filter((part) => /\p{L}/u.test(part));
    return words.length > 0 && words.every((part) => between.has(anyNumbers(part)));
}

/** What `fmt` was given for this very text; nothing for any other. */
export const madeOf = (text) => heard.get(keyText(text))?.made || null;

/** Whether `fmt` made this text, or pieces that stand next to each other in it. */
function isFinished(text) {
    const line = pieces(text);
    for (let from = 0; from < line.length; from += 1) {
        for (let to = from + 1; to <= Math.min(line.length, from + longest); to += 1) {
            if (phrases.has(anyNumbers(line.slice(from, to).join(' · ')))) return true;
        }
    }
    return false;
}
