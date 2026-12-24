/** What `fmt` filled is a finished phrase, never a label: its template is what gets asked for. The overlay and `tx`
 *  meet the phrase again wherever its producer put it (text, a title, an aria-label, a toast) and never ask for it; one
 *  that stands there whole they say again when its template's translation arrives (i18n.js). */
import { anyNumbers, asRead, keyText } from './i18n_keys.js';

const KEPT = 5000;  // a page open for weeks lets the oldest go
const phrases = new Map();  // without their numbers: a clock adds one phrase and not one a minute
const heard = new Map();    // the very strings taken in, each with what `fmt` was given: a repaint says the same ones again
const keep = (kept, text, made = null) => {
    kept.delete(text);
    kept.set(text, made);
    if (kept.size > KEPT) kept.delete(kept.keys().next().value);
};
let longest = 1;  // pieces in the longest phrase taken in: no longer run of a line's pieces can be one
/** The pieces a line is joined of: facts parted by a dot, also where markup left it at the edge, and sentences. A link's
 *  arrow is no part of its words. */
const pieces = (text) => keyText(text).replace(/ ↗$/, '').split(/(?:^| )·(?= |$)|(?<=[.!?…:]) /).map((piece) => piece.trim()).filter(Boolean);

/** `values`: what was filled in. One said alone may spell a label (a place called Settings), so it is not kept.
 *  `made`: the arguments of `fmt`, to say the phrase again. */
export function noteFinished(said, values = [], made = null) {
    const text = keyText(said);
    if (heard.has(text)) return;
    keep(heard, text, made);
    const alone = new Set(values.flatMap((value) => asRead(String(value))).map(keyText));
    for (const words of asRead(said)) {
        if (alone.has(keyText(words))) continue;
        const parts = pieces(words);
        longest = Math.max(longest, parts.length);
        keep(phrases, anyNumbers(parts.join(' · ')));
    }
}

/** The facts of a line joined by a dot, each looked up and asked for by itself; those one finished phrase holds stay
 *  together (`finished`). Any other text is its own only fact, and so is one with slots of markup or several paragraphs. */
export function factsOf(text) {
    const facts = /[<\n]/.test(String(text).trim()) ? [keyText(text)] : keyText(text).split(/(?:^| )·(?: |$)/), said = [];
    for (let from = 0, to; from < facts.length; from = to) {
        to = Math.min(facts.length, from + longest);
        while (to > from + 1 && !phrases.has(anyNumbers(pieces(facts.slice(from, to).join(' · ')).join(' · ')))) to -= 1;
        const fact = facts.slice(from, to).join(' · ');
        said.push({ text: fact, finished: !fact || isFinished(fact) });
    }
    return said;
}

/** What `fmt` was given for this very text; nothing for any other. */
export const madeOf = (text) => heard.get(keyText(text)) || null;

/** Whether `fmt` made this text, or pieces that stand next to each other in it. */
export function isFinished(text) {
    const line = pieces(text);
    for (let from = 0; from < line.length; from += 1) {
        for (let to = from + 1; to <= Math.min(line.length, from + longest); to += 1) {
            if (phrases.has(anyNumbers(line.slice(from, to).join(' · ')))) return true;
        }
    }
    return false;
}
