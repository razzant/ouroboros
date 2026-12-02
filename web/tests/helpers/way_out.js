// A sheet's or a dialog's way out as the owner meets it (docs/DESIGN.md "Layers and dismissal"; #4373 item 7), read from
// the button its producer drew, whichever DOM double drew it: its accessible name, its tooltip, its visible words,
// whether the shared × (page_icons.js SHELL_ICONS.close) is all it holds, and its round capsule (.btn-glyph).
import { SHELL_ICONS } from '../../modules/page_icons.js';

const pathOf = (markup) => /\sd="([^"]+)"/.exec(markup)?.[1] ?? null;
const DISMISS = pathOf(SHELL_ICONS.close);

/** `{ name, tip, words, glyph, round }` of a rendered button; null when there is none. */
export function wayOut(button) {
    if (!button) return null;
    const words = String(button.textContent ?? '').trim();
    const kids = [...(button.children ?? [])];
    // A double that builds markup into nodes holds the glyph as one svg child; one that keeps markup as written, its text.
    const glyph = kids.length
        ? (kids.length === 1 && /^svg$/i.test(kids[0].tagName) ? kids[0].querySelector('path')?.getAttribute('d') ?? null : 'more than one glyph')
        : String(button.innerHTML ?? '').trim() === SHELL_ICONS.close ? DISMISS : null;
    const tip = button.getAttribute('title') ?? (typeof button.title === 'string' && button.title ? button.title : null);
    return {
        name: button.getAttribute('aria-label') || words || null,
        tip,
        words,
        glyph: glyph === DISMISS ? 'the shared ×' : glyph,
        round: Boolean(button.classList?.contains('btn-glyph')),
    };
}

/** What `wayOut` reads from the way out named `name`: no words, the shared × alone, the name also its tooltip. */
export const sharedClose = (name) => ({ name, tip: name, words: '', glyph: 'the shared ×', round: true });
