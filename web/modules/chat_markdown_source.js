/** The text the chat renderer parses, read without a page: the browser's `chat_markdown.js` and the server's Mermaid
 * check (`ouroboros/mermaid_env/check.mjs`) share it, so both find the same code blocks and the same diagrams. It
 * reads a Marked instance's lexer; only a diagram's reading is given a document. */

/**
 * Parser input whose raw HTML stays literal. `<` is the only character that
 * opens HTML in marked's grammar, so it becomes `lessThan`: a decimal reference
 * the message does not already contain. Prose therefore still reads `<`, and
 * code maps each one back to the author's byte. `&` stays the author's: marked
 * decodes one entity layer in prose (the legacy stored-entity reading) and keeps
 * fenced and inline code literal. An entity never creates Markdown structure.
 * The one `<` kept opens an autolink to an address a link may carry
 * (`<https://…>`, `<mailto:…>`): it opens no HTML, and without it marked's bare
 * URL rule would take the closing `>` into the destination.
 * An escaped `\<` (backslashes paired left to right, as marked pairs them)
 * becomes `escapedLessThan`, a second unused reference that takes the backslash
 * too: a `\` left before a reference escapes its `&`, and prose would show the
 * reference. Prose reads `<` there, as marked reads `\<`; code maps it back.
 */
export function prepareMarkdownSource(text) {
    const raw = String(text ?? '');
    const unused = (reference) => {
        while (raw.includes(reference)) reference = reference.replace('&#', '&#0');
        return reference;
    };
    const lessThan = unused('&#60;');
    const escapedLessThan = unused(lessThan.replace('&#', '&#0'));
    const source = raw.replace(/(\\?<)(?!(?:https?|mailto):[^\s<>]*>)|\\[\s\S]/gi, (match, opener) => (
        opener === '<' ? lessThan : opener ? escapedLessThan : match));
    return { source, lessThan, escapedLessThan };
}

// Inside a block marked did not read as code, its one code construct: marked's own
// code span, from a whole run of backticks (its first not escaped) to the next run
// of the same length, across lines. The caller cuts the text where a span must end.
const INLINE_CODE = /(?<!(?<!\\)(?:\\\\)*[\\`])(`+)(?!`)(?:[^`]|[^`][\s\S]*?[^`])\1(?!`)/g;
// A line whose ``` could still open a fence: the run leads it, after only a quote's or
// list item's marks (marked reads a task box's text as inline), and no backtick follows.
const FENCE_LEAD = /^(?:[ \t]*(?:>|(?:[-+*]|\d{1,9}[.)])[ \t]))*[ \t]*`{3,}[^`]*$/;
// The code elements marked writes; their text holds no raw `<`.
const RENDERED_CODE = /(<code\b[^>]*>[\s\S]*?<\/code>)/;
const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

// Code marked read inside a quote or list item, as [first line, its lines, its token] of the
// top-level block's raw; every other block in it, and each table row, as [first
// line], since a code span never leaves one. marked strips a container's marks
// line by line and lexes what is left, so the children spell that text and its
// line N is raw line N. false when a child cannot be placed so: a caller without
// `starts` then keeps the whole block literal, and the walk stops there. With it the
// walk goes on: what it placed before that child stays placed, and so does a later
// sibling whose place is still proved, where marked's own loop took it or right after
// a child whose own text was spelled though its inside was not.
// A task item's text has lost its `[ ] ` box, which marked keeps as the first child
// (a loose item's first paragraph starts with it): the children spell box + text.
// `starts(children, text, tail)`, when given, may name where marked's own block loop took each
// child (a caller tracing it); text read without a token (a repeated link definition)
// then lies between children. A task item's loop read its box before marked took it out
// of the item's text: `tail` is the text it left, so only what the loop took past the box
// is named, and the box and its first block are read contiguously.
export function nestedCode(token, line, found, starts) {
    const children = token.type === 'list' ? token.items
        : token.type === 'blockquote' || token.type === 'list_item' ? token.tokens : [];
    const box = token.type === 'list_item' && token.task
        ? [children?.[0], children?.[0]?.tokens?.[0]].find((child) => child?.type === 'checkbox') : null;
    const text = String(box?.raw ?? '') + String((token.type === 'list' ? token.raw : token.text) ?? '');
    if (token.type === 'table') token.raw.split('\n').forEach((_, row) => found.push([line + row]));
    const began = starts?.(children, text, box ? String(token.text ?? '') : undefined);
    let offset = 0;
    let counted = 0;
    let whole = true;
    let gap = false; // an unplaced child's end is unknown: only marked's own start places the next
    for (const [index, child] of (children || []).entries()) {
        const at = began?.[index] ?? (gap ? -1 : offset);
        if (typeof child?.raw !== 'string' || at < offset || !text.startsWith(child.raw, at)) {
            if (!starts) return false;
            whole = false;
            gap = true;
            continue;
        }
        for (; counted < at; counted += 1) line += text[counted] === '\n' ? 1 : 0;
        if (child.type === 'code') {
            found.push([line, child.raw.replace(/\n+$/, '').split('\n'), child]);
        } else {
            found.push([line]);
            if (!nestedCode(child, line, found, starts)) {
                if (!starts) return false;
                whole = false; // its own text was spelled: the next sibling still follows it
            }
        }
        offset = at + child.raw.length;
        gap = false;
    }
    return whole;
}

// The author's text split into [text, isCode] runs: every code block (fenced or
// indented, top-level or nested in a quote or list item) as marked's own lexer
// reads it, then the code spans inside the rest, each within its own block. Adjacent
// prose runs join, so math may still span them, but never across a code block.
function splitAuthorCode(source, parser) {
    const blocks = typeof parser?.lexer === 'function' ? parser.lexer(source) : [{ raw: source }];
    const runs = [];
    const push = (text, code) => {
        if (!code && runs.length && !runs.at(-1)[1]) runs.at(-1)[0] += text;
        else runs.push([text, code]);
    };
    const pushProse = (text) => {
        let last = 0;
        for (const match of text.matchAll(INLINE_CODE)) {
            push(text.slice(last, match.index), false);
            push(match[0], true);
            last = match.index + match[0].length;
        }
        push(text.slice(last), false);
    };
    for (const block of blocks) {
        if (block.type === 'code') { push(block.raw, true); continue; }
        const found = [];
        const lines = block.raw.split('\n');
        // Each nested code line must end its raw line (after the container's marks).
        if (!nestedCode(block, 0, found)
            || found.some(([at, code = []]) => code.some((text, k) => !lines[at + k]?.endsWith(text)))) {
            push(block.raw, true);
            continue;
        }
        const starts = [0];
        for (const text of lines) starts.push(starts.at(-1) + text.length + 1);
        let last = 0;
        for (const [at, code = []] of found) {
            if (starts[at] < last) continue; // it opens on the last line of the code before it
            pushProse(block.raw.slice(last, starts[at]));
            last = code.length ? starts[at + code.length] - 1 : starts[at];
            if (code.length) push(block.raw.slice(starts[at], last), true);
        }
        pushProse(block.raw.slice(last));
    }
    return runs;
}

// Math is parked only outside the author's code, and each block comes back as
// marked would write that same text where it landed: code encodes every `&`,
// prose keeps an entity an entity (the one layer it reads). No `<` returns raw.
// Parked math skips marked's escapes, so `authorText` gives it back its `\<`.
export function protectLatexDelimiters(source, parser, authorText = (text) => text) {
    const rawSource = String(source).replace(/\r\n?/g, '\n'); // marked's own first step
    let tokenStem = 'OUROBOROSLATEX';
    while (rawSource.includes(tokenStem)) tokenStem += 'X';
    const replacements = [
        ['\\(', `${tokenStem}OPENINLINE`],
        ['\\)', `${tokenStem}CLOSEINLINE`],
        ['\\[', `${tokenStem}OPENBLOCK`],
        ['\\]', `${tokenStem}CLOSEBLOCK`],
    ];
    const displayBlocks = [];
    // Without a math delimiter there is nothing to park and no second lex to pay.
    const runs = /\$\$|\\[()[\]]/.test(rawSource) ? splitAuthorCode(rawSource, parser) : [[rawSource, true]];
    // What marked will read of the line being written: the code before it and the
    // math already parked on it count, since a code span or math may cross lines.
    let line = '';
    const write = (text) => {
        const end = text.lastIndexOf('\n');
        line = end < 0 ? line + text : text.slice(end + 1);
        return text;
    };
    const protectedSource = runs
        .map(([part, code]) => {
            if (code) return write(part);
            let last = 0;
            const withProtectedBlocks = part.replace(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/g, (block, at) => {
                write(part.slice(last, at));
                last = at + block.length;
                // After a ``` that could open a fence, math keeps that line's backticks in view:
                // marked read the line as text for one of them, and parking it would open a fence.
                if (/^[^\n]*`/.test(block) && FENCE_LEAD.test(line)) return write(block);
                const token = `${tokenStem}DISPLAY${displayBlocks.length}`;
                displayBlocks.push([token, authorText(block)]);
                return write(token);
            });
            write(part.slice(last));
            return replacements.reduce(
                (value, [delimiter, token]) => value.split(delimiter).join(token),
                withProtectedBlocks,
            );
        })
        .join('');
    return {
        protectedSource,
        restore: (html) => String(html).split(RENDERED_CODE).map((part, index) => {
            const escape = index % 2 === 1 ? /[&<>"']/g : /[<>"']|&(?!#?\w+;)/g;
            return displayBlocks.reduceRight(
                (value, [token, block]) => value.split(token).join(block.replace(escape, (char) => HTML_ESCAPES[char])),
                replacements.reduce((value, [delimiter, token]) => value.split(token).join(delimiter), part),
            );
        }).join(''),
    };
}

/** What the author wrote where code holds `lessThan` / `escapedLessThan`: `authorText` gives back an escaped `\<`,
 * `literal` every `<` too (a code block's text, a diagram's source). */
export function sourceReaders({ lessThan, escapedLessThan }) {
    const authorText = (value) => String(value).split(escapedLessThan).join(`\\${lessThan}`);
    return { authorText, literal: (value) => authorText(value).split(lessThan).join('<') };
}

// Every code block marked read, in the order it writes their `pre > code`: top level, then inside quotes and list
// items, depth first.
export function codeTokens(tokens, found = []) {
    for (const token of tokens || []) {
        if (token?.type === 'code') found.push(token);
        else codeTokens(token?.type === 'list' ? token.items : token?.tokens, found);
    }
    return found;
}

/** A diagram or chart source longer than this is shown as code, never drawn (the server's check skips it). */
export const MAX_RICH_BLOCK_SOURCE_LENGTH = 32768;

/** Whether a diagram's source is too long to draw, counted as marked's code text on both sides: the page's rendered
 * code ends with one newline more than the server's token, so one trailing newline is not counted. */
export function richSourceTooLong(source) {
    return String(source ?? '').replace(/\n$/, '').length > MAX_RICH_BLOCK_SOURCE_LENGTH;
}

/** Mermaid's settings shared by the page (which adds its palette) and the server's check: no script, no start on load,
 * and a rejected diagram throws instead of drawing an error picture. */
export const MERMAID_CONFIG = Object.freeze({
    startOnLoad: false, securityLevel: 'strict', theme: 'base', suppressErrorRendering: true,
});

/** A diagram's source as Mermaid reads a node holding it (11.16.1 `run`: utils.entityDecode, then ts-dedent, trim
 * and the <br> spelling), in `doc`: the text the page draws and the server's check parses. */
export function mermaidReading(source, doc) {
    const holder = doc.createElement('div');
    holder.textContent = source;
    const decoder = doc.createElement('div');
    decoder.innerHTML = escape(holder.innerHTML).replace(/%26/g, '&').replace(/%23/g, '#').replace(/%3B/g, ';');
    let value = unescape(decoder.textContent).replace(/\r?\n([\t ]*)$/, '');
    const indents = (value.match(/\n([\t ]+|(?!\s).)/g) || []).map((match) => (match.match(/[\t ]/g) || []).length);
    if (indents.length) value = value.replace(new RegExp(`\n[\t ]{${Math.min(...indents)}}`, 'g'), '\n');
    return value.replace(/^\r?\n/, '').trim().replace(/<br\s*\/?>/gi, '<br/>');
}

const FENCE_RUN = /^ {0,3}(`{3,}|~{3,})/;
const CLOSING_RUN = /^ {0,3}([`~]+) *$/;

/** The checker reads fenced blocks whose language is literally `mermaid` (marked's first word of the info string)
 * and whose final line repeats the opening run at least as long. A finished text can still draw a block that marked
 * ended at the end of its input or container, without an optional repair. */
export function isDiagram(token) {
    if (token?.type !== 'code' || String(token.lang ?? '').match(/^\S*/)[0] !== 'mermaid') return false;
    const lines = String(token.raw ?? '').replace(/\n+$/, '').split('\n');
    const open = FENCE_RUN.exec(lines[0]);
    const close = lines.length > 1 ? CLOSING_RUN.exec(lines.at(-1)) : null;
    return Boolean(open && close && close[1].startsWith(open[1]));
}
