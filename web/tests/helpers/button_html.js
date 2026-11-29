// A button as a renderer drew it, read the way the owner meets it: its tone, its words and its accessible name, each
// apart, so the order of its classes or attributes (or a size class beside the tone) can change freely.
const TONES = ['btn-default', 'btn-ghost', 'btn-primary', 'btn-save', 'btn-danger'];
const toneIn = (classes) => String(classes || '').split(/\s+/).find((name) => TONES.includes(name)) || '';

/** Every button carrying `attribute` in `html`, in drawing order: `{ tone, words, name }`. */
export function buttonsIn(html, attribute) {
    return [...String(html).matchAll(new RegExp(`<button\\b([^>]*\\s${attribute}(?=[\\s=>])[^>]*)>([^<]*)</button>`, 'g'))]
        .map(([, attrs, words]) => {
            const attr = (name) => new RegExp(`\\s${name}="([^"]*)"`).exec(attrs)?.[1] ?? null;
            return { tone: toneIn(attr('class')), words: words.trim(), name: attr('aria-label') };
        });
}

/** The tone of a drawn element (`btn-save`, `btn-danger`, …), whatever else its class list holds. */
export const toneOf = (element) => toneIn(element?.className);
