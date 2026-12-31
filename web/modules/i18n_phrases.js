/** What `fmt` filled is a finished phrase, never a label: its template is what gets asked for. The overlay and `tx`
 *  meet the phrase again wherever its producer put it (text, a title, an aria-label, a toast) and never ask for it; one
 *  that stands there whole they say again when its template's translation arrives (i18n.js). */
import { anyNumbers, asRead, keyText } from './i18n_keys.js';

const KEPT = 20000;  // a few megabytes at most: a page open for weeks lets go of what was said longest ago
const heard = new Map();    // the very strings `fmt` made: what it was given, and the runs kept for each
const runs = new Map();     // their runs of pieces, for a line that holds a phrase among other words
const starts = new Map();   // the first piece of a run, and how many pieces such runs have
const keep = (kept, text, what = null) => {
    kept.delete(text);
    kept.set(text, what);
    if (kept.size > KEPT) kept.delete(kept.keys().next().value);
};
/** The pieces a line is joined of: facts parted by a dot, also where markup left it at the edge, sentences, and what stands
 *  between the tags of a sentence with markup (`<1></1>`). A link's
 *  arrow, a sentence's last mark and its capital are no part of the words: the line around a phrase may give it either. */
const pieces = (text) => keyText(text).replace(/ ↗$/, '').split(/(?:^| )·(?= |$)|(?<=[.!?…:]) |<\/?\d+>/)
    .map((piece) => piece.trim().replace(/[.!?…:]$/, '').replace(/^\p{Lu}/u, (first) => first.toLowerCase())).filter(Boolean);
const firstOf = (text) => anyNumbers(pieces(text)[0] || '');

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
        const [whole, ...parts] = asRead(said).map(keyText);  // of a phrase with markup, the parts that hold a value
        for (const words of parts.length ? parts.filter((part) => !alone.has(part) && [...alone].some((value) => part.includes(value))) : [whole]) {
            const run = pieces(words);
            if (!run.length || (!worded && !words.includes(' · '))) continue;  // known by its very text
            kept.push([worded ? anyNumbers(run.join(' · ')) : run.join(' · '), anyNumbers(run[0]), run.length]);
        }
    }
    keep(heard, text, again || { made, kept });
    for (const [run, first, size] of kept) {
        keep(runs, run);
        keep(starts, first, (starts.get(first) || new Set()).add(size));
    }
}
const known = (run) => runs.has(run) || runs.has(anyNumbers(run));

/** The facts of a line joined by a dot, each looked up and asked for by itself; those one finished phrase holds stay
 *  together (`finished`). Any other text is its own only fact, and so is one with slots of markup or several paragraphs. */
export function factsOf(text) {
    const facts = /[<\n]/.test(String(text).trim()) ? [keyText(text)] : keyText(text).split(/(?:^| )·(?: |$)/), said = [];
    for (let from = 0, to; from < facts.length; from = to) {
        to = starts.has(firstOf(facts[from])) ? facts.length : from + 1;
        while (to > from + 1 && !known(pieces(facts.slice(from, to).join(' · ')).join(' · '))) to -= 1;
        const fact = facts.slice(from, to).join(' · ');
        said.push({ text: fact, finished: !fact || heard.has(fact) || isFinished(fact) });
    }
    return said;
}

/** What `fmt` was given for this very text; nothing for any other. */
export const madeOf = (text) => heard.get(keyText(text))?.made || null;

/** Whether `fmt` made this text, or pieces that stand next to each other in it. */
function isFinished(text) {
    const line = pieces(text);
    return line.some((piece, from) => [...(starts.get(anyNumbers(piece)) || [])].some((size) => known(line.slice(from, from + size).join(' · '))));
}
