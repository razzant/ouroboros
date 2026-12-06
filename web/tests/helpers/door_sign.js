// A door as a renderer drew it in markup (#4373 item 8; ui.css .ui-door-sign), read the way the owner meets it: its
// words, then its sign read apart (whether it leads out of its place, whether it is hidden from screen readers, and
// that a drawing is inside), so neither the order of the sign's attributes nor its glyph's markup decides a test.
const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** The door in `html` whose button carries `hook` (an attribute, `name` or `name="value"`), or null. */
export function doorIn(html, hook) {
    const button = new RegExp(`<button\\b[^>]*\\s${escape(hook)}(?=[\\s>])[^>]*>([\\s\\S]*?)</button>`).exec(String(html));
    if (!button) return null;
    const inner = button[1];
    const sign = /<span\b([^>]*\sclass="[^"]*\bui-door-sign\b[^"]*"[^>]*)>([\s\S]*?)<\/span>/.exec(inner);
    const words = (sign ? inner.slice(0, sign.index) : inner).replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
    if (!sign) return { words, sign: null };
    return {
        words,
        sign: { out: /\sdata-out(?=[\s=>]|$)/.test(sign[1]), hidden: /\saria-hidden="([^"]*)"/.exec(sign[1])?.[1] ?? null,
            drawn: /^\s*<svg\b[\s\S]*<\/svg>\s*$/.test(sign[2]) },
        after: inner.slice(sign.index + sign[0].length).trim(),
    };
}

/** What `doorIn` reads from a door whose words are `words`: its sign after them, out of its place or not. */
export const drawnDoor = (words, out) => ({ words, sign: { out, hidden: 'true', drawn: true }, after: '' });
