// What the page overlay (web/modules/i18n.js) does with something a producer drew, for that producer's home test: a small
// non-English memory, then one pass over the drawn nodes. Both directions are read off it: a name, an id or someone's own
// words are never asked for and stay as written (a thing called Settings stays Settings), while the page's words beside
// them are asked for or translated. `overlayPage` keeps the memory for the whole test, `overlaid` for one drawing.
import { EXCLUDE_SELECTOR, SKIP_ROOTS, USER_CONTENT, applyPayload, createTranslator, currentPayload, flushMisses, pendingMisses, setMissTransport } from '../../modules/i18n.js';
import { TextNode, installCardDom } from './card_dom.js';

export const ENGLISH = { language: '', english: true, revision: 0, entries: {} };
/** A memory that knows one label: a person's thing may bear the same name. */
export const RUSSIAN = { language: 'ru', english: false, revision: 1, entries: { Settings: { text: 'Настройки' } } };

// The page's own lists of what the overlay leaves alone, less the roots named by an id, which the card double cannot read.
const parsed = (selectors) => selectors.split(',').filter((part) => !part.startsWith('#')).join(',');
const LISTS = { excludeSelector: parsed(EXCLUDE_SELECTOR), skipRoots: parsed(SKIP_ROOTS), userContent: parsed(USER_CONTENT) };

// The text nodes of either double: the card double's own, or the one field where the dashboard's keeps an element's words.
function textNodes(node) {
    if (node.nodeType === 3) {
        Object.defineProperty(node, 'parentElement', { configurable: true, get: () => node.parentNode });
        return [node];
    }
    const own = node._text ? [{ nodeType: 3, parentElement: node, get nodeValue() { return node._text; }, set nodeValue(words) { node._text = words; } }] : [];
    return [...own, ...[...(node.childNodes || [])].flatMap(textNodes)];
}

/** Gives a double what the overlay needs and it lacks: a walk over its texts and, in the card double, new texts. */
function walkable(page, card) {
    page.documentElement ??= page.createElement('html');
    page.createTreeWalker = (root) => { const nodes = textNodes(root); return { nextNode: () => nodes.shift() || null }; };
    if (card) page.createTextNode = (words) => new TextNode(words, page);
    return page;
}

const read = (root) => { createTranslator(LISTS).applyTo(root); return root; };

/** Puts a memory in force for the producers alone: a document of the test's own is not walked. */
export function speak(payload) {
    const { document } = globalThis;
    globalThis.document = undefined;
    try {
        applyPayload(payload);
        if (payload?.english !== false) flushMisses();  // no send is left waiting behind an English page
    } finally { if (document) globalThis.document = document; else delete globalThis.document; }
}

/** Until the test ends the interface speaks Russian (`entries` beside `Settings`). `doc` is the test's own document double
 *  (dashboard_dom_fixture.js); without one the card double is installed, which parses the markup handed to `draw`. */
export function overlayPage(t, { entries = {}, doc = null } = {}) {
    const dom = doc ? null : installCardDom();
    const page = walkable(doc || dom.doc, dom);
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ ...RUSSIAN, entries: { ...RUSSIAN.entries, ...entries } });
    t.after(() => { applyPayload(ENGLISH); dom?.restore(); });
    return {
        doc: page,
        /** One pass of the overlay over nodes already drawn. */
        read,
        /** Markup a producer returned, parsed and read. */
        draw(html) { const root = page.createElement('div'); root.innerHTML = html; return read(root); },
        /** What would leave for the translator now. */
        asked: pendingMisses,
    };
}

/** Draws once while the interface speaks Russian and reads the drawn markup: the page (`page`) and what the memory is asked
 *  for: the page's words (`asked`) and the server's sentences (`server`). The language in force before is back afterwards. */
export function overlaid(draw, payload = RUSSIAN) {
    const before = currentPayload();
    speak(payload);
    const dom = installCardDom();
    try {
        const page = walkable(dom.doc, dom).createElement('div');
        page.innerHTML = draw();
        return { page: read(page), asked: pendingMisses(), server: pendingMisses('server') };
    } finally {
        dom.restore();
        speak(before);
    }
}

/** What the text-only DOM of the Settings tests (dashboard_dom_fixture.js) holds, as markup again. */
export function markupOf(node) {
    const open = `<${node.tagName}${Object.entries(node.attrs).map(([name, value]) => ` ${name}="${value}"`).join('')}>`;
    return /^(?:input|img|br|hr)$/.test(node.tagName) ? open : `${open}${node._text}${node.children.map(markupOf).join('')}</${node.tagName}>`;
}
