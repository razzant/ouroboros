/** Rich, sanitized markdown rendering for assistant and system chat messages; linked plain text for the owner's. */

import { safeExternalHrefAttr, safeExternalUrl } from './utils.js';
import { copyTextToClipboard } from './ui_helpers.js';
import { tr, tx } from './i18n.js';
import { isRestoringFocus, measureEdges, restoreFocusWithoutReveal, revealPastFade, syncFoldTabIndex } from './scroll_fade.js';
import { applyChartTheme, onThemeChange } from './theme_palette.js';
import { writeUnselected } from './selection_lifecycle.js';
import { measure } from './layout_batch.js';
import {
    MAX_RICH_BLOCK_SOURCE_LENGTH, MERMAID_CONFIG, mermaidReading, prepareMarkdownSource,
    protectLatexDelimiters, richSourceTooLong, sourceReaders,
} from './chat_markdown_source.js';

export { prepareMarkdownSource };

const CHART_TYPES = new Set([
    'bar', 'line', 'pie', 'doughnut', 'polarArea', 'radar', 'scatter', 'bubble',
]);
const MAX_CHART_DATASETS = 24;
const MAX_CHART_POINTS = 500;
const MERMAID_SCRIPT_ID = 'chat-mermaid-library';
const ROOT_STATE = new WeakMap();
const CHART_AUTHORED = new WeakMap();
const CHART_THEMED = new WeakMap();
const writeDirectly = (mutate) => mutate();

// One parser per line-break reading: chat keeps every newline (`breaks: true`),
// a delivered document reads a single newline as a soft break.
const markdownParsers = new Map();
let mermaidLoadPromise = null;
let mermaidInitialized = false;
let mermaidDrawings = 0;

function escapeText(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
}

// Attribute text in marked's own manner: an entity (including `lessThan`) stays
// an entity for the browser to read, everything else that could end the value is
// escaped.
function attributeText(value) {
    return String(value ?? '').replace(/&(?!#?\w+;)/g, '&amp;').replace(/"/g, '&quot;').replace(/>/g, '&gt;');
}

// A forbidden image keeps its words and its address (#1368). Nothing loads: the
// renderer writes an inert placeholder (a link would nest inside a linked image
// and break it), and the link pass decides what it becomes. The address is
// encoded exactly as marked encodes a link's.
function renderImageReference({ href, title, tokens, text }) {
    const alt = tokens ? this.parser.parseInline(tokens) : attributeText(text);
    let address = '';
    try { address = encodeURI(String(href ?? '')).replace(/%25/g, '%'); } catch { address = ''; }
    const titleAttr = title ? ` title="${attributeText(title)}"` : '';
    return `<span class="md-image-ref" data-md-image-href="${attributeText(address)}"${titleAttr}>`
        + `<span class="md-image-label"${alt ? ' data-has-alt' : ''}>${escapeText(imageReferenceLabel(Boolean(alt)))}</span>${alt}</span>`;
}
const imageReferenceLabel = hasAlt => `${tx('Image')}${hasAlt ? ': ' : ''}`;

// `[words](row:<chat>@<ts>#<hex>)`: a saved row by memory_read's address (chat_chain.parse_address), kept as written:
// a longer digest names one once the host's read matched it all (chat_history_reveal.js `exact`); only a room follows it.
const ROW_LINK = /^row:-?\d+@[^\s#]*#[0-9a-f]{12,64}$/;

function renderRowLink({ href, tokens, text }) {
    const address = String(href ?? '').trim();  // any other destination is marked's own link (`false`)
    return ROW_LINK.test(address) && `<span data-md-row-href="${attributeText(address)}">${tokens ? this.parser.parseInline(tokens) : attributeText(text)}</span>`;
}

// A fence's language reaches the page as the author wrote it, the word the server's Mermaid check reads (`isDiagram`):
// marked keeps a reference in the class it writes and the page would decode it, drawing `&#109;ermaid` unchecked.
function literalLanguage(token) {
    if (token.type === 'code' && token.lang) token.lang = String(token.lang).replace(/&/g, '&amp;');
}

function getMarkdownParser(breaks = true) {
    if (markdownParsers.has(breaks)) return markdownParsers.get(breaks);
    const Marked = globalThis.marked?.Marked;
    if (typeof Marked !== 'function') return null;
    const parser = new Marked({
        gfm: true, breaks, renderer: { image: renderImageReference, link: renderRowLink }, walkTokens: literalLanguage,
    });
    markdownParsers.set(breaks, parser);
    return parser;
}

function validDownloadPath(path) {
    const value = String(path ?? '');
    if (!value || value.length > 4096 || value.startsWith('/') || /[\\\u0000-\u001f\u007f]/.test(value)) return false;
    const segments = value.split('/');
    return segments.every((segment) => segment && segment !== '.' && segment !== '..');
}

/** Chat-only URL policy: external links, the exact relative file-download route and a task's delivered file as send_file
 * names it (core_artifacts.py): `/api/tasks/<task>/artifacts/<name>`, both quoted, with no selector, one plain file name. */
export function chatMarkdownUrl(value) {
    const text = String(value ?? '').trim();
    if (!text) return '';
    if (text.startsWith('/')) {
        try {
            const parsed = new URL(text, 'https://chat.invalid');
            const params = [...parsed.searchParams.entries()];
            const file = /^\/api\/tasks\/([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\/artifacts\/([^/]+)$/.exec(parsed.pathname);
            const name = file && !parsed.search && decodeURIComponent(file[2]);  // the task id as the server accepts it
            if (parsed.origin !== 'https://chat.invalid' || parsed.hash) return '';
            if (file) return name && validDownloadPath(name) && !name.includes('/') ? `/api/tasks/${file[1]}/artifacts/${encodeURIComponent(name)}` : '';
            if (parsed.pathname !== '/api/files/download'
                || params.length !== 1
                || params[0][0] !== 'path'
                || !validDownloadPath(params[0][1])) return '';
            return `/api/files/download?${new URLSearchParams({ path: params[0][1] })}`;
        } catch {
            return '';
        }
    }
    const safe = safeExternalUrl(text);
    return safe === '#' ? '' : safe;
}

// An explicit http(s) address in plain text: it follows no letter, digit or underscore and runs to a
// blank, quote, angle bracket, backtick, backslash or an invisible control or format character.
const PLAIN_TEXT_ADDRESS = /(?<![\p{L}\p{N}_])https?:\/\/(?![/\\])[^\s<>"`\\\p{Cc}\p{Cf}]+/giu;
// Punctuation that ends a sentence or closes a quotation is not part of the address before it; a
// closing bracket is, while it closes one opened inside the address (`wiki/Foo_(bar)`).
const ADDRESS_TRAIL = new Set([...'.,:;!?…\'’”»›。、，；：！？']);
const ADDRESS_CLOSERS = { ')': '(', ']': '[', '}': '{' };

function addressEnd(candidate) {
    const count = { '(': 0, '[': 0, '{': 0, ')': 0, ']': 0, '}': 0 };
    for (const char of candidate) if (char in count) count[char] += 1;
    let end = candidate.length;
    while (end) {
        const char = candidate[end - 1];
        const opener = ADDRESS_CLOSERS[char];
        if (opener && count[char] > count[opener]) count[char] -= 1;
        else if (!ADDRESS_TRAIL.has(char)) break;
        end -= 1;
    }
    return end;
}

/**
 * The owner's words exactly as written, every character literal (Markdown, HTML and code marks
 * included), with each explicit http(s) address a chat link to its parsed destination. Nothing
 * else is read as structure, and the shown text is never rewritten: only the href is normalized.
 */
export function linkify(text) {
    const source = String(text ?? '');
    let html = '';
    let from = 0;
    for (const match of source.matchAll(PLAIN_TEXT_ADDRESS)) {
        const address = match[0].slice(0, addressEnd(match[0]));
        const href = safeExternalHrefAttr(address);
        if (!href) continue;
        html += `${escapeText(source.slice(from, match.index))}<a class="md-link" href="${href}"`
            + ` target="_blank" rel="noopener noreferrer">${escapeText(address)}</a>`;
        from = match.index + address.length;
    }
    return html + escapeText(source.slice(from));
}

/** Parse and bound an untrusted JSON chart configuration. */
export function parseChartConfig(source) {
    const parsed = JSON.parse(String(source ?? ''));
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('chart configuration must be an object');
    }
    if (!CHART_TYPES.has(parsed.type)) throw new Error('unsupported chart type');
    if (!parsed.data || typeof parsed.data !== 'object' || Array.isArray(parsed.data)) {
        throw new Error('chart data must be an object');
    }
    if (!Array.isArray(parsed.data.datasets)) throw new Error('chart data.datasets must be an array');
    if (parsed.data.datasets.length > MAX_CHART_DATASETS) throw new Error('too many chart datasets');
    const datasets = parsed.data.datasets.map((dataset) => {
        if (!dataset || typeof dataset !== 'object' || Array.isArray(dataset) || !Array.isArray(dataset.data)) {
            throw new Error('each chart dataset must contain a data array');
        }
        if (dataset.data.length > MAX_CHART_POINTS) throw new Error('too many chart points');
        const safeDataset = { data: [...dataset.data] };
        for (const key of ['label', 'backgroundColor', 'borderColor', 'borderWidth', 'fill', 'tension']) {
            if (Object.hasOwn(dataset, key)) safeDataset[key] = dataset[key];
        }
        return safeDataset;
    });
    if (parsed.data.labels !== undefined && !Array.isArray(parsed.data.labels)) {
        throw new Error('chart labels must be an array');
    }
    if (parsed.data.labels?.length > MAX_CHART_POINTS) throw new Error('too many chart labels');
    const userOptions = parsed.options && typeof parsed.options === 'object' && !Array.isArray(parsed.options)
        ? parsed.options
        : {};
    const config = {
        type: parsed.type,
        data: {
            datasets,
            ...(parsed.data.labels === undefined ? {} : { labels: [...parsed.data.labels] }),
        },
        options: {
            ...userOptions,
            responsive: true,
            maintainAspectRatio: false,
        },
    };
    // What the message author actually wrote, kept beside the config rather than
    // inside it: a repaint has to know which colours are the author's to leave
    // alone, and Chart.js resolves its own defaults over everything else.
    CHART_AUTHORED.set(config, userOptions);
    return config;
}

function codeLanguage(code) {
    const languageClass = Array.from(code.classList || [])
        .find((name) => name.startsWith('language-')) || '';
    return languageClass.replace(/^language-/, '');
}

function sayCodeCopy(button) {
    const label = tr('code.copy_code', 'Copy code');
    if (button.title !== label) button.title = label;
    if (button.getAttribute('aria-label') !== label) button.setAttribute('aria-label', label);
    if (button.classList.contains('is-copied')) return;
    const words = button.dataset.codeCopyFailed ? tr('code.copy_failed', 'Copy failed') : tr('code.copy', 'Copy');
    if (button.textContent !== words) button.textContent = words;
}

function createCodeBlock(source, language = '') {
    const block = document.createElement('div');
    block.className = 'md-code-block';
    const label = document.createElement('span');
    label.className = 'md-code-language';
    label.textContent = language || 'text';
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'btn btn-ghost btn-sm md-code-copy';
    copy.dataset.codeCopy = '';
    sayCodeCopy(copy);
    const pre = document.createElement('pre');
    pre.className = 'scroll-fade-x';
    const code = document.createElement('code');
    code.className = `language-${language || 'plain'}`;
    code.textContent = String(source ?? '');
    pre.appendChild(code);
    block.append(label, copy, pre);
    return block;
}

function transformRenderedMarkdown(fragment, literal, rowLinks = false) {
    // Levels 4+ carry the smallest label class, as the compact renderMarkdown
    // demotes them; chat bubbles still size h4-h6 by element (DESIGN.md §5).
    fragment.querySelectorAll('h1, h2, h3, h4, h5, h6').forEach((heading) => {
        heading.classList.add(`md-h${Math.min(Number(heading.tagName.slice(1)), 3)}`);
    });
    fragment.querySelectorAll('blockquote').forEach((quote) => quote.classList.add('md-quote'));
    fragment.querySelectorAll('.md-image-ref').forEach((reference) => {
        const address = chatMarkdownUrl(reference.getAttribute('data-md-image-href') || '');
        reference.removeAttribute('data-md-image-href');
        // A refused address stays plain text, never a link-styled anchor without
        // a destination. Inside an authored link, or around one in its own words,
        // that link is already the destination: anchors never nest.
        if (!address || reference.closest('a, [data-md-row-href]') || reference.querySelector('a')) return;
        const link = document.createElement('a');
        link.className = 'md-image-ref';
        link.setAttribute('href', address);
        if (reference.title) link.title = reference.title;
        link.append(...reference.childNodes);
        reference.replaceWith(link);
    });
    fragment.querySelectorAll('a').forEach((link) => {
        const safe = chatMarkdownUrl(link.getAttribute('href') || '');
        if (!safe) { link.replaceWith(...link.childNodes); return; }  // refused: its words, as a refused image reference's
        link.setAttribute('href', safe);
        link.classList.add('md-link');
        Object.assign(link, { target: '_blank', rel: 'noopener noreferrer' });
    });
    fragment.querySelectorAll('[data-md-row-href]').forEach((reference) => {
        // Not a URL (`#` names a page here): keyboard and pointer reach it as a link, answered by its room's jump.
        const control = Object.assign(document.createElement('a'), { className: 'md-link md-row-link', tabIndex: 0 });
        control.setAttribute('role', 'link');
        control.dataset.rowLink = reference.getAttribute('data-md-row-href');
        control.append(...reference.childNodes);
        reference.replaceWith(...(rowLinks ? [control] : control.childNodes));  // anywhere else, its words alone
    });
    fragment.querySelectorAll('code:not(pre code)').forEach((code) => {
        code.textContent = literal(code.textContent);
        code.classList.add('inline-code');
    });
    fragment.querySelectorAll('input[type="checkbox"]').forEach((input) => {
        const item = input.closest('li');
        if (item) item.classList.add('task-list-item');
        item?.closest('ul, ol')?.classList.add('task-list');
        const marker = document.createElement('span');
        marker.className = `ui-checkbox md-checkbox${input.checked ? ' is-checked' : ''}`;
        marker.setAttribute('aria-hidden', 'true');
        marker.textContent = input.checked ? '✓' : '';
        input.replaceWith(marker);
    });
    fragment.querySelectorAll('table').forEach((table) => {
        table.classList.add('md-table');
        const wrap = document.createElement('div');
        wrap.className = 'md-table-wrap scroll-fade-x';
        table.replaceWith(wrap);
        wrap.appendChild(table);
    });
    fragment.querySelectorAll('pre > code').forEach((code) => {
        const language = literal(codeLanguage(code));  // its `<` came back as its stand-in, like the code's text
        const source = literal(code.textContent || '');
        if (language === 'mermaid' || language === 'chart') {
            const richBlock = document.createElement('div');
            richBlock.className = `md-${language}`;
            richBlock.textContent = source;
            code.parentElement.replaceWith(richBlock);
            return;
        }
        code.parentElement.replaceWith(createCodeBlock(source, language));
    });
}

/** Return sanitized, presentation-ready HTML for a chat message, or with `softBreaks` for a delivered document
 * (DESIGN "Document reading"); `rowLinks`: a room's own message, whose links to saved rows are its jumps. */
export function renderChatMarkdown(text, { softBreaks = false, onPlain = null, rowLinks = false } = {}) {
    // Without the parser the message reads as the author's exact text; `onPlain` tells the caller it was not rendered.
    const plain = () => { onPlain?.(); return escapeText(text).replace(/\n/g, '<br>'); };
    const parser = getMarkdownParser(!softBreaks);
    if (!parser || !globalThis.DOMPurify || typeof document === 'undefined') return plain();
    try {
        const prepared = prepareMarkdownSource(text);
        const { authorText, literal } = sourceReaders(prepared);
        const latex = protectLatexDelimiters(prepared.source, parser, authorText);
        const parsed = latex.restore(parser.parse(latex.protectedSource, { async: false }));
        const safe = globalThis.DOMPurify.sanitize(parsed, {
            USE_PROFILES: { html: true },
            // 'input' stays sanitizable so the task-list post-pass can swap checkboxes for inert glyphs; raw HTML cannot open upstream (no author `<` reaches the parser).
            FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form', 'img', 'video', 'audio', 'source'],
            FORBID_ATTR: ['style', 'src', 'srcset', 'srcdoc', 'onerror', 'onload'],
        });
        const template = document.createElement('template');
        template.innerHTML = safe;
        // Code text still holds `lessThan` where the author wrote `<` and
        // `escapedLessThan` where they wrote `\<`, and only there.
        transformRenderedMarkdown(template.content, literal, rowLinks);
        return template.innerHTML;
    } catch (error) {
        console.warn('renderChatMarkdown: markdown render failed', error);
        return plain();
    }
}

/** Mount blocks with their CSS contract; the bubble/card owns enhancement. */
export function mountChatMarkdown(host, text, options = {}) {
    host.classList.add('ui-rich-content');
    host.innerHTML = renderChatMarkdown(text, options);
}

function highlightCodeIn(root, state, onDomWrite) {
    const api = globalThis.hljs;
    const codeNodes = api && root.querySelectorAll?.('.md-code-block pre > code');
    if (!codeNodes?.length) return;
    // The selection read lays the document out in Chromium: inside a viewport batch (a page of history) it joins the
    // batch's one read phase, so every bubble's highlight is served by one layout, not one per bubble (layout_batch.js).
    measure(() => {
        const selection = root.ownerDocument?.getSelection?.();
        return !selection?.isCollapsed && selection?.rangeCount
            ? Array.from({ length: selection.rangeCount }, (_, i) => selection.getRangeAt(i)) : [];
    }, (ranges) => codeNodes.forEach((code) => {
        const source = code.textContent || '';
        if (source.length > MAX_RICH_BLOCK_SOURCE_LENGTH) return;
        // A fence the reader has selected keeps its plain text only while that
        // selection lives: the highlight waits in the same bounded deferral a
        // hidden document uses (selection_lifecycle) and paints, through the
        // caller's viewport writer, once the selection clears.
        const paint = () => {
            const language = codeLanguage(code);
            try {
                const result = language && api.getLanguage(language)
                    ? api.highlight(source, { language, ignoreIllegals: true }) : api.highlightAuto(source);
                code.innerHTML = result.value;
                code.classList.add('hljs');
            } catch { code.textContent = source; }
        };
        if (ranges.some(range => range.intersectsNode?.(code))) writeUnselected(code, state, onDomWrite, paint);
        else paint();
    }));
}

/** Math in `root`'s text drawn by the vendored KaTeX auto-render, as a mounted message is enhanced; a formula it cannot
 * parse stays its source text. The room's search (chat_search_words.js) reads a message's math the same way. */
export function renderLatexIn(root) {
    if (typeof globalThis.renderMathInElement !== 'function') return;
    globalThis.renderMathInElement(root, {
        delimiters: [
            { left: '$$', right: '$$', display: true },
            { left: '\\[', right: '\\]', display: true },
            { left: '\\(', right: '\\)', display: false },
        ],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
        ignoredClasses: ['md-mermaid', 'md-chart', 'md-code-block', 'chat-quiz-answer-files'],
        throwOnError: false,
        strict: false,
    });
}

function loadMermaid() {
    if (globalThis.mermaid?.initialize && globalThis.mermaid?.render) {
        return Promise.resolve(globalThis.mermaid);
    }
    if (mermaidLoadPromise) return mermaidLoadPromise;
    mermaidLoadPromise = new Promise((resolve, reject) => {
        const existing = document.getElementById(MERMAID_SCRIPT_ID);
        const script = existing || document.createElement('script');
        const rejectLoad = (message) => {
            mermaidLoadPromise = null;
            script.remove();
            reject(new Error(message));
        };
        const loaded = () => {
            if (globalThis.mermaid?.initialize && globalThis.mermaid?.render) resolve(globalThis.mermaid);
            else rejectLoad('diagram library did not initialize');
        };
        const failed = () => rejectLoad('diagram library failed to load');
        script.addEventListener('load', loaded, { once: true });
        script.addEventListener('error', failed, { once: true });
        if (!existing) {
            script.id = MERMAID_SCRIPT_ID;
            script.src = '/static/mermaid.min.js';
            script.async = true;
            document.head.appendChild(script);
        }
    });
    return mermaidLoadPromise;
}

function hardenMermaidLinks(node) {
    node.querySelectorAll?.('a').forEach((link) => {
        const href = link.getAttribute('href')
            || link.getAttribute('xlink:href')
            || link.getAttributeNS?.('http://www.w3.org/1999/xlink', 'href')
            || '';
        const safe = chatMarkdownUrl(href);
        if (!safe) {
            link.removeAttribute('href');
            link.removeAttribute('xlink:href');
            link.removeAttributeNS?.('http://www.w3.org/1999/xlink', 'href');
            return;
        }
        if (link.hasAttribute('href')) link.setAttribute('href', safe);
        if (link.hasAttribute('xlink:href')) link.setAttribute('xlink:href', safe);
        if (!link.hasAttribute('href') && !link.hasAttribute('xlink:href')) link.setAttribute('href', safe);
        link.setAttribute('target', '_blank');
        link.setAttribute('rel', 'noopener noreferrer');
    });
}

/** Mermaid's theme variables from the page's diagram tokens, each colour as `colour(value, fallback)` writes it. */
function diagramVariables(colour = (value) => value) {
    const rootStyle = typeof getComputedStyle === 'function' && typeof document !== 'undefined'
        ? getComputedStyle(document.documentElement)
        : null;
    const diagramToken = (name, fallback) => rootStyle?.getPropertyValue(name).trim() || fallback;
    const diagramColour = (name, fallback) => colour(diagramToken(name, fallback), fallback);
    return {
        fontFamily: diagramToken('--diagram-font', 'Inter, system-ui, sans-serif'),
        background: diagramColour('--diagram-bg', '#131415'),
        primaryColor: diagramColour('--diagram-primary', '#212223'),
        primaryTextColor: diagramColour('--diagram-primary-text', '#efeff2'),
        primaryBorderColor: diagramColour('--diagram-border', '#717171'),
        lineColor: diagramColour('--diagram-line', '#989898'),
        secondaryColor: diagramColour('--diagram-secondary', '#28292a'),
        tertiaryColor: diagramColour('--diagram-tertiary', '#151617'),
    };
}

// The colours themselves, not the theme's name: a skill's stylesheet moves them within one theme.
const diagramInk = () => JSON.stringify(diagramVariables());

// Mermaid reads hex, rgb(), hsl() and names. Any other colour a skill's stylesheet may name (oklch(), color-mix()) the
// browser paints as one pixel; one it cannot read either stays the shipped dark value.
function pixelColour(value, fallback) {
    const pixel = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
    for (const colour of [fallback, value]) pixel.fillStyle = colour;
    pixel.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = pixel.getImageData(0, 0, 1, 1).data;
    return `rgba(${r}, ${g}, ${b}, ${a / 255})`;
}

/** Set the library up in the page's diagram colours; answers which (`diagramInk`), throws when it takes none. */
function initializeMermaid(api) {
    const ink = diagramInk();
    if (mermaidInitialized === ink) return ink;
    mermaidInitialized = false;  // until the library took them
    const set = (themeVariables) => api.initialize({ ...MERMAID_CONFIG, themeVariables });
    try { set(diagramVariables()); } catch { set(diagramVariables(pixelColour)); }
    mermaidInitialized = ink;
    return ink;
}

const diagramFailureWords = reason => reason === 'library'
    ? tx('Diagram library failed to load.') : tx('Diagram could not be rendered.');

export function resayMarkdownChrome(root) {
    for (const note of root.querySelectorAll('.md-diagram-error-note[data-diagram-failure]')) {
        const words = diagramFailureWords(note.dataset.diagramFailure);
        if (note.textContent !== words) note.textContent = words;
    }
    for (const label of root.querySelectorAll('.md-image-ref > .md-image-label')) {
        const words = imageReferenceLabel(label.hasAttribute('data-has-alt'));
        if (label.textContent !== words) label.textContent = words;
    }
    for (const button of root.querySelectorAll('.md-code-copy')) sayCodeCopy(button);
}

function degradeMermaid(node, source, reason) {
    const block = createCodeBlock(source, 'mermaid');
    block.classList.add('md-mermaid-error');
    const note = document.createElement('div');
    note.className = 'md-diagram-error-note';
    note.dataset.diagramFailure = reason;
    note.textContent = diagramFailureWords(reason);
    block.prepend(note);
    node.replaceWith(block);
}

/* Mermaid replaces a diagram's text with its SVG, so after the first mount the
   node no longer knows what it draws. The source is parked on the node (and
   survives the clone, which is what actually lands in the document) purely so a
   palette switch can redraw the same diagram instead of losing it. */
function mermaidSourceOf(node) {
    const stored = node.dataset?.mermaidSource;
    return typeof stored === 'string' ? stored : (node.textContent || '');
}

async function renderMermaidNodes(root, state, onDomWrite, repaint = false) {
    const epoch = state.epoch;
    const stale = () => state.destroyed || state.epoch !== epoch || root.isConnected === false;
    const selector = repaint ? '.md-mermaid[data-mermaid-source]' : '.md-mermaid';
    const foundNodes = Array.from(root.querySelectorAll?.(selector) || []);
    if (root.matches?.(selector)) foundNodes.unshift(root);
    const nodes = [];
    const fail = (node, source, message) => writeUnselected(node, state, onDomWrite, () => {
        degradeMermaid(node, source, message);
        return true;
    }, stale);
    for (const node of foundNodes) {
        const source = mermaidSourceOf(node);
        if (richSourceTooLong(source)) {
            // Park before the guarded degrade: a theme event while the fallback
            // waits on a selection must leave the repaint selector a fence to
            // find, or the epoch it discards takes the fallback with it.
            node.dataset.mermaidSource = source;
            fail(node, source, 'render');
        } else {
            // Park before awaiting the library: a theme event during its first
            // load must discover this fence and schedule a replacement pass.
            node.dataset.mermaidSource = source;
            nodes.push(node);
        }
    }
    if (!nodes.length) return;
    let api;
    try {
        api = await loadMermaid();
    } catch {
        for (const node of nodes) fail(node, mermaidSourceOf(node), 'library');
        return;
    }
    if (stale()) return;
    try {
        state.diagramInk = initializeMermaid(api);
    } catch {
        // A drawing already on the page stays as it is; the rest reads as its source.
        for (const node of nodes) if (!node.classList.contains('is-rendered')) fail(node, mermaidSourceOf(node), 'render');
        return;
    }
    for (const node of nodes) {
        if (stale()) return;
        if (node.isConnected === false) continue;
        const source = mermaidSourceOf(node);
        node.dataset.mermaidSource = source;
        // Reset only a new stage node. The mounted source or SVG stays readable/selectable until replacement.
        const rendered = node.cloneNode(false);
        rendered.classList.remove('is-rendered');
        const stage = document.createElement('div');
        stage.className = 'md-mermaid-stage';
        stage.setAttribute('aria-hidden', 'true');
        // A collapsed/hidden fence measures 0 wide; fall back to the nearest
        // visible ancestor before the 320px floor so the diagram is laid out
        // for the container it will actually mount into.
        const stageWidth = node.getBoundingClientRect?.().width
            || node.closest?.('.message')?.getBoundingClientRect?.().width
            || root.getBoundingClientRect?.().width
            || 0;
        stage.style.setProperty('--md-mermaid-stage-width', `${Math.max(stageWidth, 320)}px`);
        stage.append(rendered);
        document.body.append(stage);
        try {
            // A rejected diagram throws (no error picture is drawn: MERMAID_CONFIG): it reads as its source, as code.
            // Each drawing gets a name this page gives once: run names it mermaid-<Date.now()> and Mermaid draws into
            // the page's first element of that name, so two passes in one millisecond painted into each other.
            const name = `md-mermaid-${++mermaidDrawings}`;
            const drawing = await api.render(name, mermaidReading(source, document), rendered);
            if (drawing.diagramType === 'error') throw new Error('Mermaid drew its own error diagram');  // never mounted
            rendered.innerHTML = drawing.svg;
            drawing.bindFunctions?.(rendered);
            hardenMermaidLinks(rendered);
            stage.remove();
            // A theme switch during this await started a fresh pass; drop the old palette's SVG.
            if (stale() || node.isConnected === false) return;
            if (rendered.childNodes?.length) {
                const scroll = document.createElement('div');
                scroll.className = 'md-mermaid-scroll scroll-fade-x';
                scroll.append(...rendered.childNodes);
                rendered.classList.add('is-rendered');
                rendered.replaceChildren(scroll);
            }
            writeUnselected(node, state, onDomWrite, () => {
                const [held, drawn] = [node, rendered].map((el) => el.querySelector('.md-mermaid-scroll'));
                if (!held || !drawn) { node.replaceWith(rendered); return true; }
                // A redraw changes the ink alone: the reader keeps the place in the scroller and the keyboard's.
                const link = [...held.querySelectorAll('a')].indexOf(document.activeElement);
                held.replaceChildren(...drawn.childNodes);
                restoreFocusWithoutReveal(held.querySelectorAll('a')[link]);
                return true;
            }, stale);
        } catch {
            stage.remove();
            fail(node, source, 'render');
        }
    }
}

function renderChartNodes(root, state, onDomWrite) {
    const nodes = Array.from(root.querySelectorAll?.('.md-chart') || []);
    if (root.matches?.('.md-chart')) nodes.unshift(root);
    for (const node of nodes) writeUnselected(node, state, onDomWrite, () => {
        const source = node.textContent || '';
        try {
            if (source.length > MAX_RICH_BLOCK_SOURCE_LENGTH) throw new Error('chart source is too long');
            if (typeof globalThis.Chart !== 'function') throw new Error('chart library is unavailable');
            const config = parseChartConfig(source);
            const authored = CHART_AUTHORED.get(config) || {};
            const canvas = document.createElement('canvas');
            node.replaceChildren(canvas);
            const chart = new globalThis.Chart(canvas, config);
            state.charts.add(chart);
            CHART_THEMED.set(chart, authored);
            applyChartTheme(chart, authored);
        } catch {
            node.classList.add('md-chart-error');
            node.textContent = source;
        }
        node.dataset.processed = 'true';
        return true;
    });
}

const COMPACT_BINDINGS = new WeakMap();
const RENDERED_BINDINGS = new WeakMap();
const OWNED_REGIONS = new WeakMap();
const SCROLL_ATTRS = ['tabindex', 'data-scroll-start', 'data-scroll-end', 'data-scroll-rtl'];
const COMPACT_SELECTORS = ['.md-table-wrap', '.md-compact-code'];
const RICH_SELECTORS = ['.md-table-wrap', '.scroll-fade-x'];

function regionLabel(el) {
    if (el.classList?.contains?.('md-table-wrap')) return tr('code.scrollable_table', 'Scrollable table');
    if (el.classList?.contains?.('katex-display')) return tr('code.scrollable_formula', 'Scrollable formula');
    if (el.classList?.contains?.('md-mermaid-scroll')) return tr('code.scrollable_diagram', 'Scrollable diagram');
    return tr('code.scrollable_code', 'Scrollable code');
}

// Measured apart from the marks: a batch measures every scroller first, then
// marks every one, so a write never makes the next scroller's read lay the page out again.
function measureOverflow(el) {
    if (!el || el.isConnected === false) return null;
    const style = (el.ownerDocument?.defaultView || globalThis).getComputedStyle?.(el);
    return { el, ...measureEdges(el, style, true) };
}

function applyOverflow({ el, scrolls, start, end, rtl }) {
    el.toggleAttribute?.('data-scroll-start', start);
    el.toggleAttribute?.('data-scroll-end', end);
    if (rtl || el.hasAttribute?.('data-scroll-rtl')) el.toggleAttribute?.('data-scroll-rtl', scrolls && rtl);
    const folded = Boolean(el.closest?.('.project-answer.is-folded'));
    let owned = OWNED_REGIONS.get(el);
    const held = el.getAttribute?.('aria-label') ?? null;
    if (!scrolls) {
        if (!owned) return;
        if (owned.role) el.removeAttribute?.('role');
        if (held !== null && held === owned.label) el.removeAttribute?.('aria-label');
        if (owned.tabindex) syncFoldTabIndex(el, null, { folded, owned: true });
        OWNED_REGIONS.delete(el);
        return;
    }
    if (!owned) OWNED_REGIONS.set(el, owned = { role: !el.hasAttribute?.('role'), label: held === null ? '' : null, tabindex: undefined });
    if (owned.role && !el.hasAttribute?.('role')) el.setAttribute?.('role', 'region');
    // `owned.label` is what this wrote (null: a caller's name). It follows the node, which a keyed patch may reuse as another wrapper.
    if (owned.label === null || (held !== null && held !== owned.label)) owned.label = null;
    else if (held !== (owned.label = regionLabel(el))) el.setAttribute?.('aria-label', owned.label);
    owned.tabindex = syncFoldTabIndex(el, '0', { folded, owned: owned.tabindex });
}

const markOverflow = (el) => { const seen = measureOverflow(el); if (seen) applyOverflow(seen); };
const hasAny = (rootEl, selectors) => selectors.some((sel) => Boolean(rootEl.matches?.(sel) || rootEl.querySelector?.(sel)));

function findScrollers(node, selectors) {
    if (node?.nodeType !== 1 && typeof node?.querySelectorAll !== 'function') return [];
    const found = new Set();
    for (const sel of selectors) {
        if (node.matches?.(sel)) found.add(node);
        for (const item of node.querySelectorAll?.(sel) || []) found.add(item);
    }
    return [...found];
}

function bindMarkdownScrollers(rootEl, selectors, bindings = null, marker = '') {
    if (!rootEl || typeof ResizeObserver !== 'function') return () => {};
    const existing = bindings?.get(rootEl);
    if (existing) return existing;
    const tracked = new Map();
    // A box resized or scrolled has its overflow measured and marked on its frame, once (where there are frames).
    // Measured inside the observer's delivery, WebKit lays out the scrollbar the box just gained: the row it sits in grows
    // after the reading owner heard it in that delivery (a ResizeObserver loop, the line read kept a frame late). Laid out
    // inside its scroll event, WebKit can drop that box's own scroll anchoring.
    const due = new Set();
    let dueFrame = null, focusFrame = null;
    const hostOf = (target) => tracked.has(target) ? target
        : selectors.map((sel) => target?.closest?.(sel)).find((host) => host && tracked.has(host)) || null;
    const markDue = () => {
        dueFrame = null;
        const boxes = [...due].filter((el) => tracked.has(el));
        due.clear();
        boxes.map(measureOverflow).filter(Boolean).forEach(applyOverflow);
    };
    const mark = (boxes) => {
        for (const el of boxes) due.add(el);
        if (due.size) dueFrame ??= globalThis.requestAnimationFrame?.(markDue) ?? markDue();
    };
    const sizes = new ResizeObserver((entries) => mark(entries.map((entry) => hostOf(entry.target)).filter(Boolean)));
    const observe = (el) => {
        const child = el.firstElementChild || null;
        if (tracked.has(el)) {
            const prior = tracked.get(el);
            if (prior === child) return;
            if (prior) sizes.unobserve(prior);
        } else sizes.observe(el);
        if (child) sizes.observe(child);
        tracked.set(el, child);
    };
    const release = (el) => {
        if (!tracked.has(el)) return;
        const child = tracked.get(el);
        tracked.delete(el); sizes.unobserve(el);
        if (child) sizes.unobserve(child);
        applyOverflow({ el, scrolls: false, start: false, end: false, rtl: false });
    };
    for (const el of findScrollers(rootEl, selectors)) observe(el);
    const matchesScroller = (node) => selectors.some((sel) => node?.matches?.(sel));
    const writes = typeof MutationObserver === 'function' ? new MutationObserver((records) => {
        for (const record of records) {
            if (record.type === 'attributes') { if (tracked.has(record.target)) markOverflow(record.target); continue; }
            // A keyed patch can reuse an outer div whose class becomes a scroller, or stop being one.
            if (matchesScroller(record.target) && (!rootEl.contains || rootEl.contains(record.target))) observe(record.target);
            else if (tracked.has(record.target)) release(record.target);
            for (const node of record.removedNodes || []) for (const el of findScrollers(node, selectors)) if (!rootEl.contains?.(el)) release(el);
            for (const node of record.addedNodes || []) for (const el of findScrollers(node, selectors)) if (!rootEl.contains || rootEl.contains(el)) observe(el);
        }
    }) : null;
    writes?.observe(rootEl, { childList: true, subtree: true, attributeFilter: SCROLL_ATTRS });
    const onScroll = ({ target } = {}) => { if (tracked.has(target)) mark([target]); };
    const onFocus = (event) => {
        const row = event.target;
        const scroller = hostOf(row);
        if (!scroller || row === scroller || isRestoringFocus(row) || !row.matches?.(':focus-visible')) return;
        revealPastFade(scroller, row, { axis: 'x' });
        // WebKit may finish its own focus scroll after focusin; settle clearance once that write lands.
        if (typeof requestAnimationFrame !== 'function') return;
        if (focusFrame !== null) cancelAnimationFrame(focusFrame);
        focusFrame = requestAnimationFrame(() => {
            focusFrame = null; if (tracked.has(scroller) && row.ownerDocument?.activeElement === row) revealPastFade(scroller, row, { axis: 'x' });
        });
    };
    rootEl.addEventListener?.('scroll', onScroll, true);
    rootEl.addEventListener?.('focusin', onFocus);
    const dispose = () => {
        if (bindings && bindings.get(rootEl) !== dispose) return;
        // A frame still due lets its boxes go unmeasured.
        for (const frame of [dueFrame, focusFrame]) if (frame != null) globalThis.cancelAnimationFrame?.(frame);
        dueFrame = null;
        due.clear();
        bindings?.delete(rootEl); sizes.disconnect(); writes?.disconnect(); tracked.clear();
        rootEl.removeEventListener?.('scroll', onScroll, true);
        rootEl.removeEventListener?.('focusin', onFocus);
        if (marker) rootEl.removeAttribute?.(marker);
    };
    bindings?.set(rootEl, dispose);
    if (marker) rootEl.setAttribute?.(marker, '');
    return dispose;
}

/** The chat column supplies overflow affordances to tables and compact fences,
 * including later content. It does not enhance the author's literal code. */
export function bindCompactMarkdown(rootEl) {
    return bindMarkdownScrollers(rootEl, COMPACT_SELECTORS, COMPACT_BINDINGS, 'data-md-compact');
}

/** Bind horizontal overflow regions on render-only rich Markdown without executing diagrams or charts. */
export function bindRenderedMarkdown(rootEl) {
    if (!rootEl) return () => {};
    RENDERED_BINDINGS.get(rootEl)?.();
    return hasAny(rootEl, RICH_SELECTORS) ? bindMarkdownScrollers(rootEl, RICH_SELECTORS, RENDERED_BINDINGS, 'data-md-rendered') : () => {};
}

function cleanupState(root, state) {
    if (!state || state.destroyed) return;
    state.destroyed = true;
    for (const stop of state.deferred) stop();
    state.unsubscribeTheme?.(); state.unsubscribeTheme = null;
    state.disposeScrollers?.(); state.disposeScrollers = null;
    root.removeEventListener('click', state.clickHandler);
    for (const chart of state.charts) { try { chart.destroy(); } catch {} }
    state.charts.clear();
    for (const timer of state.timers) clearTimeout(timer);
    state.timers.clear();
    if (state.frame !== null && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(state.frame);
    state.frame = null;
    root.removeAttribute('data-chat-markdown-enhanced');
    ROOT_STATE.delete(root);
}

/** Enhance mounted markdown and return a disposer for resources acquired here. */
export function enhanceChatMarkdown(rootEl, { onDomWrite = writeDirectly, onThemeDomWrite = onDomWrite, keptSelection } = {}) {
    if (!rootEl) return () => {};
    destroyChatMarkdown(rootEl);
    const state = {
        charts: new Set(), timers: new Set(), deferred: new Set(), clickHandler: null, frame: null, destroyed: false,
        // Bumped by every repaint so a diagram render still awaiting mermaid from
        // the previous palette discards its result instead of racing this one in.
        epoch: 0, unsubscribeTheme: null, disposeScrollers: null, keptSelection,
        diagramInk: null,  // the colours its diagrams are drawn in; none without a diagram
    };
    state.clickHandler = async (event) => {
        const button = event.target?.closest?.('[data-code-copy]');
        if (!button || !rootEl.contains(button)) return;
        const code = button.closest('.md-code-block')?.querySelector('pre > code');
        if (!code) return;
        try {
            // The code block is the anchor: inside the document reader's modal it names the dialog that owns the selection.
            await copyTextToClipboard(code.textContent || '', { anchor: code });
            if (state.destroyed) return;
            delete button.dataset.codeCopyFailed;
            button.classList.add('is-copied');
            button.textContent = tr('code.copied', 'Copied');
            const timer = setTimeout(() => {
                state.timers.delete(timer);
                if (state.destroyed || button.isConnected === false) return;
                button.classList.remove('is-copied');
                sayCodeCopy(button);
            }, 1200);
            state.timers.add(timer);
        } catch {
            if (!state.destroyed) {
                button.dataset.codeCopyFailed = '1';
                button.textContent = tr('code.copy_failed', 'Copy failed');
            }
        }
    };
    ROOT_STATE.set(rootEl, state);
    rootEl.setAttribute('data-chat-markdown-enhanced', 'true');
    rootEl.addEventListener('click', state.clickHandler);
    // The palette moved under an already-mounted message. Charts keep their
    // instances (and therefore their data); diagrams redraw from the source they
    // parked at mount. Nothing re-reads the markdown or rebuilds the bubble.
    state.unsubscribeTheme = onThemeChange(() => {
        if (state.destroyed || rootEl.isConnected === false) return;
        for (const chart of state.charts) applyChartTheme(chart, CHART_THEMED.get(chart) || {});
        // A repaint that moved no colour of a diagram (a skill's stylesheet with others) leaves the drawings as they are.
        if (!state.diagramInk || state.diagramInk === diagramInk()) return;
        state.epoch += 1;
        void renderMermaidNodes(rootEl, state, onThemeDomWrite, true);
    });
    const bindScrollers = () => {
        state.disposeScrollers ??= bindMarkdownScrollers(rootEl, RICH_SELECTORS);
    };
    const start = () => {
        if (state.destroyed || rootEl.isConnected === false) return;
        if (hasAny(rootEl, ['.md-code-block'])) {
            const highlight = () => { highlightCodeIn(rootEl, state, onDomWrite); return true; };
            if (rootEl.ownerDocument?.hidden || keptSelection?.()) writeUnselected(rootEl, state, onDomWrite, highlight);
            else onDomWrite(highlight);
        }
        if (typeof globalThis.renderMathInElement === 'function' && /\$\$|\\[[(]/.test(rootEl.textContent || '')) {
            writeUnselected(rootEl, state, onDomWrite, () => {
                renderLatexIn(rootEl);
                rootEl.querySelectorAll('.katex-display').forEach(formula => formula.classList.add('scroll-fade-x'));
                if (hasAny(rootEl, RICH_SELECTORS)) bindScrollers();
                return true;
            });
        }
        if (hasAny(rootEl, [...RICH_SELECTORS, '.md-mermaid'])) bindScrollers();
        void renderMermaidNodes(rootEl, state, onDomWrite);
        const mountCharts = () => {
            state.frame = null;
            if (!state.destroyed && rootEl.isConnected !== false) {
                renderChartNodes(rootEl, state, onDomWrite);
            }
        };
        if (typeof requestAnimationFrame === 'function') state.frame = requestAnimationFrame(mountCharts);
        else mountCharts();
    };
    if (rootEl.isConnected === false) queueMicrotask(start); else start();
    return () => cleanupState(rootEl, state);
}

/** Call before bubble removal: Chart.js keeps rendered charts registered until destroy(). */
export function destroyChatMarkdown(rootEl) {
    if (!rootEl) return;
    for (const root of new Set([rootEl, ...(rootEl.querySelectorAll?.('[data-chat-markdown-enhanced]') || [])])) {
        cleanupState(root, ROOT_STATE.get(root));
    }
    for (const root of [rootEl, ...(rootEl.querySelectorAll?.('[data-md-rendered]') || [])]) RENDERED_BINDINGS.get(root)?.();
    for (const root of [rootEl, ...(rootEl.querySelectorAll?.('[data-md-compact]') || [])]) COMPACT_BINDINGS.get(root)?.();
}
