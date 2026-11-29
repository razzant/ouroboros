// A button as a renderer drew it, read the way the owner meets it: its tone, its words and its accessible name, each
// apart, so the order of its classes or attributes (or a size class beside the tone) can change freely. The tone is every
// tone class it carries, so a second tone beside the expected one (whichever wins in the sheet) is a mismatch too.
const TONES = ['btn-default', 'btn-ghost', 'btn-primary', 'btn-save', 'btn-danger'];
const toneIn = (classes) => String(classes || '').split(/\s+/).filter((name) => TONES.includes(name)).join(' ');

/** Every button carrying `attribute` in `html`, in drawing order: `{ tone, words, name }`. */
export function buttonsIn(html, attribute) {
    return [...String(html).matchAll(new RegExp(`<button\\b([^>]*\\s${attribute}(?=[\\s=>])[^>]*)>([^<]*)</button>`, 'g'))]
        .map(([, attrs, words]) => {
            const attr = (name) => new RegExp(`\\s${name}="([^"]*)"`).exec(attrs)?.[1] ?? null;
            return { tone: toneIn(attr('class')), words: words.trim(), name: attr('aria-label') };
        });
}

/** The tone of a drawn element (`btn-save`, `btn-danger`, …; every tone class it carries), whatever else its class list holds. */
export const toneOf = (element) => toneIn(element?.className);
