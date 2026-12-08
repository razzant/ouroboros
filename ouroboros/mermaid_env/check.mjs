// The server's Mermaid check, one short process per authored text (ouroboros/mermaid_check.py starts it).
// Usage: node check.mjs <env-dir> <web-dir>; one JSON request on stdin, one JSON answer on stdout.
//   {"op": "check", "text": ...}  -> {"diagrams": [{"index", "source", "placed", "verdict", "message"}], "consistent"}
//   {"op": "repair", "text": ..., "replacements": {"<index>": "<source>"}}
//                                 -> {"text", "applied": [index], "rejected": {"<index>": reason}}
// The diagrams are the chat's own (web/modules/chat_markdown_source.js over the vendored Marked): closed `mermaid`
// fences. Only when there is one does it load jsdom from <env-dir>/node_modules (and nothing from elsewhere: `confine`)
// and the vendored web/mermaid.min.js into a window (with Node's own structuredClone, which jsdom lacks) and parse each
// source as the page draws it.
// A verdict is "ok", "error" (whatever the diagram's own parse throws, with Mermaid's message; Mermaid's own error
// diagram is one, and so are a Gantt whose data Mermaid's own check refuses, a Sankey whose links run in a cycle, which
// its layout refuses, and a layout the page's Mermaid does not carry where its diagram type has no fallback), "too_long" (the chat shows it as code unparsed) or "unknown" (the runtime itself did not
// start or parse a known diagram: every diagram is unknown then).
// A replacement is kept only when it parses as the same diagram type (Mermaid's own detectors) as the source it
// replaces, where that type is known.
import { createRequire, isBuiltin, registerHooks } from 'node:module';
import { existsSync, readFileSync, realpathSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const MAX_MESSAGE = 2000;
const [envDir, webDir] = process.argv.slice(2);
let shared;
let reader = '';  // the chat's reader as the one `data:` module `load` imports, and `confine` alone lets load
let parser;
let page = null;
let broken = '';
let turns = null;  // while diagramsOf lexes, at each block turn: [tokens, their count, the remainder, the last token]
                   // and, as each pass of that loop begins, [tokens, undefined, the text it reads]

// What this process loads, decided before it loads anything (one resolve hook sees every require and import): Node's
// own modules, the chat's reader (imported as text: `reader`, the one `data:` module) and files of the verified tree
// unpacked at <env-dir>. A package the tree lacks (jsdom's optional canvas) is absent, never looked up beside or above
// the folder or in a global one, where another account may have written one; a resolution that lands outside the
// tree, another `data:` module among them, loads nothing.
function confine() {
    const roots = [...new Set([path.resolve(envDir), realpathSync(envDir)])];
    const inside = (file) => roots.some((root) => {
        const rest = path.relative(root, file);
        return rest !== '' && !path.isAbsolute(rest) && rest.split(path.sep)[0] !== '..';
    });
    registerHooks({
        resolve(specifier, context, nextResolve) {
            if (isBuiltin(specifier) || (reader && specifier === reader)) return nextResolve(specifier, context);
            const bare = !/^(?:\.{1,2}(?:[\\/]|$)|[\\/]|[a-z][a-z\d+.-]*:)/i.test(specifier);
            const name = specifier.split('/').slice(0, specifier.startsWith('@') ? 2 : 1).join('/');
            const resolved = bare && !existsSync(path.join(roots.at(-1), 'node_modules', name, 'package.json'))
                ? null : nextResolve(specifier, context);
            if (resolved?.url.startsWith('node:')
                    || (resolved?.url.startsWith('file:') && inside(fileURLToPath(resolved.url)))) return resolved;
            throw Object.assign(new Error(`Cannot find module '${specifier}': only Node's own and the unpacked tree load`),
                { code: context.conditions?.includes('require') ? 'MODULE_NOT_FOUND' : 'ERR_MODULE_NOT_FOUND' });
        },
    });
}

async function load() {
    vm.runInThisContext(readFileSync(path.join(webDir, 'marked.min.js'), 'utf8'), { filename: 'marked.min.js' });
    parser = new globalThis.marked.Marked({ gfm: true, breaks: true });
    // Marked asks a block extension first on each turn of its block loop (Lexer.blockTokens), with the real remainder.
    // This one takes no token, so the reading stays the chat's; it notes where each turn began, so a block's place
    // counts what marked consumed without a token too (a repeated link definition).
    parser.use({ extensions: [{ name: 'remainder', level: 'block',
        tokenizer(src, tokens) { turns?.push([tokens, tokens.length, src, tokens.at(-1)]); } }] });
    // A quote is read in passes, one loop over the same tokens per run of its lines (Tokenizer.blockquote): each
    // pass is noted with the text it reads, so a turn's remainder counts from that pass's own end.
    const { blockTokens } = globalThis.marked.Lexer.prototype;
    globalThis.marked.Lexer.prototype.blockTokens = function pass(src, tokens = [], ...rest) {
        turns?.push([tokens, undefined, src]);
        return blockTokens.call(this, src, tokens, ...rest);
    };
    // As text, so no package.json beside the installed web tree decides how Node reads it.
    const source = readFileSync(path.join(webDir, 'modules', 'chat_markdown_source.js'), 'utf8');
    reader = `data:text/javascript;charset=utf-8;base64,${Buffer.from(source).toString('base64')}`;
    shared = await import(reader);
}

// The author's text as lines with their own endings, so a splice rewrites only the lines it names.
function splitLines(text) {
    const parts = String(text).split(/(\r\n|\r|\n)/);
    const lines = [];
    for (let at = 0; at < parts.length; at += 2) lines.push([parts[at], parts[at + 1] ?? '']);
    return lines;
}

// What a container put before a row marked read on an author's line: the line minus the row, or, where marked read
// each tab as four spaces (a list item's lines), the line so expanded minus the row; null when it is not there.
function rowPrefix(line, row) {
    if (line === undefined) return null;
    const expanded = line.replace(/\t/g, '    ');
    return line.endsWith(row) ? line.slice(0, line.length - row.length)
        : expanded.endsWith(row) ? expanded.slice(0, expanded.length - row.length) : null;
}

// The author's own characters at the start of `line` that marked reads as `lead` (each tab as four spaces), so a
// rewritten row keeps its container's tabs; `lead` itself when no start of the line reads so.
function written(line, lead) {
    let read = '';
    for (let k = 0; k <= line.length && lead.startsWith(read); k += 1) {
        if (read === lead) return line.slice(0, k);
        read += line[k] === '\t' ? '    ' : line[k] ?? '\n';
    }
    return lead;
}

// The closed mermaid fences the chat would draw, each with its source and, when it can be placed in the author's
// lines, where: its first line, its own lines (as marked read them) and the prefix its container puts before each
// content line. A block's first line is where the lexer's turn that took it began, at the top level and inside a quote
// or list item (``nestedCode``) whose text is what marked's block loop read: in one pass, or in the passes of a quote
// with a lazy line, joined as marked joins them. Elsewhere (a task item's box, a quote whose continuation marked
// folded into a nested list or quote, rewriting both) a container's children must spell its text; a diagram they do
// not place is placed where its own rows fit the author's lines (``rowPrefix``) at exactly one start clear of the
// blocks proved around it, and stays unplaced at none or several; the siblings proved around it keep their places.
// `codes` are every code block's text in order (the neighbours a splice must keep); `consistent` is false when the
// chat's read (math parked) finds other diagrams than this one.
function diagramsOf(text) {
    const { codeTokens, isDiagram, nestedCode, prepareMarkdownSource, protectLatexDelimiters, sourceReaders } = shared;
    const prepared = prepareMarkdownSource(text);
    const { authorText, literal } = sourceReaders(prepared);
    const normalized = prepared.source.replace(/\r\n?/g, '\n');
    turns = [];
    const tokens = parser.lexer(normalized);
    // Per token list, the text each pass of its loop read; per token, its pass and the remainder's length at the turn
    // that took it: the turn before the first one to find it last in its list (a turn that consumes without a token
    // adds none), or, for the last token taken, the loop's last turn. Known by the token itself, it survives a task
    // item's checkbox, which marked puts before the tokens its loop took.
    const lexed = new Map();
    const took = new Map();
    for (const [list, count, rest, last] of turns) {
        const seen = lexed.get(list) ?? lexed.set(list, { inputs: [] }).get(list);
        if (count === undefined) seen.inputs.push(rest);
        else {
            if (count > seen.count && last && !took.has(last)) took.set(last, [seen.pass, seen.rest]);
            Object.assign(seen, { count, rest: rest.length, pass: seen.inputs.length - 1 });
        }
    }
    for (const [list, seen] of lexed) {
        const last = list.at(-1);
        if (last && seen.count !== undefined && !took.has(last)) took.set(last, [seen.pass, seen.rest]);
    }
    turns = null;
    // Where each token of `list` begins in `from`, when its loop's passes, joined as marked joins a quote's, read
    // exactly `from`; or, for a task item, whose loop read its box and then the text marked left it (`tail`), for the
    // tokens it took past the box. Each pass ends where the next begins less the line break joining them; the last
    // ends with `from`.
    const starts = (list, from, tail) => {
        const read = lexed.get(list)?.inputs;
        const whole = read?.join('\n');
        if (whole === undefined || (tail === undefined ? whole !== from : !whole.endsWith(tail))) return undefined;
        const ends = read.map(() => 0);
        for (let pass = read.length - 1, end = from.length; pass >= 0; end -= read[pass].length + 1, pass -= 1) {
            ends[pass] = end;
        }
        const end = (tail ?? from).length;
        return list.map((token) => {
            const [pass, rest] = took.get(token) ?? [];
            return rest <= end ? ends[pass] - rest : undefined;
        });
    };
    const began = starts(tokens, normalized) ?? [];
    const lines = normalized.split('\n');
    const where = new Map();
    let read = 0;
    let line = 0;
    tokens.forEach((block, index) => {
        if (began[index] === undefined) return;
        for (; read < began[index]; read += 1) line += normalized[read] === '\n' ? 1 : 0;
        if (block.type === 'code') {
            where.set(block, line);
        } else {
            // What the walk proves stays placed, around a child it could not place too (``nestedCode``).
            const found = [];
            nestedCode(block, line, found, starts);
            for (const [at, , token] of found) if (token) where.set(token, at);
        }
    });
    const code = codeTokens(tokens);
    const rowsOf = (token) => token.raw.replace(/\n+$/, '').split('\n');
    const fits = (own, at, clear) => own.every((row, k) => clear(at + k) && rowPrefix(lines[at + k], row) !== null);
    const proved = new Set();
    for (const token of code) {
        const at = where.get(token);
        if (at !== undefined && fits(rowsOf(token), at, () => true)) rowsOf(token).forEach((_, k) => proved.add(at + k));
    }
    const diagrams = code.filter(isDiagram).map((token, index) => {
        const own = rowsOf(token);
        let at = where.get(token);
        if (at === undefined || !fits(own, at, () => true)) {
            const starts = lines.map((_, k) => k).filter((k) => fits(own, k, (line) => !proved.has(line)));
            at = starts.length === 1 ? starts[0] : undefined;
        }
        const prefixes = own.map((row, k) => (at === undefined ? null : rowPrefix(lines[at + k], row)));
        const placed = prefixes.every((prefix) => prefix !== null);
        return {
            index, source: literal(token.text), placed, line: placed ? at : -1, own, code: code.indexOf(token),
            prefix: placed ? prefixes.at(-1) : '',
            indent: /^(\s+)```/.exec(own[0])?.[1] ?? '',
        };
    });
    const shown = codeTokens(parser.lexer(protectLatexDelimiters(prepared.source, parser, authorText).protectedSource))
        .filter(isDiagram).map((token) => literal(token.text));
    const consistent = shown.length === diagrams.length && shown.every((source, k) => source === diagrams[k].source);
    return { diagrams, codes: code.map((token) => literal(token.text)), consistent };
}

const body = (source) => String(source).replace(/\r\n?/g, '\n').replace(/\n+$/, '');

// The text with each replaced diagram's content lines rewritten (its fences, container marks and every other line
// unchanged), or null when its re-reading is not exactly the same code blocks in the same order: the replaced
// diagrams with their new sources, every other block (diagram or not) as it was.
function splice(text, { diagrams, codes }, replacements) {
    const lines = splitLines(text);
    const edits = Object.entries(replacements).map(([index, source]) => [diagrams[Number(index)], body(source)]);
    if (edits.some(([diagram]) => !diagram?.placed)) return null;
    edits.sort((a, b) => b[0].line - a[0].line);
    for (const [diagram, source] of edits) {
        const open = diagram.line;
        const close = open + diagram.own.length - 1;
        const ending = lines[open][1] || '\n';
        // A quote's bare `>` takes its optional space too, so marked strips only the marks from a written row.
        const lead = written(lines[close]?.[0] ?? '', diagram.prefix.replace(/>$/, '> ') + diagram.indent);
        const fresh = source === '' ? [] : source.split('\n').map((row) => [row ? lead + row : lead.trimEnd(), ending]);
        lines.splice(open + 1, close - open - 1, ...fresh);
    }
    const next = lines.map(([row, ending]) => row + ending).join('');
    const after = diagramsOf(next);
    const expected = [...codes];
    for (const [diagram, source] of edits) expected[diagram.code] = source;
    const same = (a, b, key) => a.length === b.length && a.every((item, k) => key(item) === key(b[k]));
    return after.consistent && same(after.codes, expected, (source) => source)
        && same(after.diagrams, diagrams, (diagram) => diagram.code) ? next : null;
}

// The page and its Mermaid, ready only once a known diagram parses through the page's own reading: a failure here is
// the runtime's, never a diagram's.
async function openPage() {
    const require = createRequire(path.join(path.resolve(envDir), 'package.json'));
    const { JSDOM } = require('jsdom');
    const dom = new JSDOM('<!doctype html><html><head><meta charset="utf-8"></head><body></body></html>',
        { runScripts: 'outside-only', pretendToBeVisual: true });
    dom.window.structuredClone = structuredClone;
    new vm.Script(readFileSync(path.join(webDir, 'mermaid.min.js'), 'utf8'), { filename: 'mermaid.min.js' })
        .runInContext(dom.getInternalVMContext());
    dom.window.mermaid.initialize({ ...shared.MERMAID_CONFIG });
    await dom.window.mermaid.parse(shared.mermaidReading('flowchart LR\n  A --> B', dom.window.document));
    return dom;
}

// A diagram that names its layout, drawn once: only drawing asks the page's layout registry (its Mermaid carries dagre,
// swimlane and cose-bilkent), and a diagram type with no fallback there refuses another ("Unknown layout algorithm").
// Only that refusal counts: the window measures no text, so its other drawing errors say nothing about the diagram.
let drawings = 0;
async function drawn(mermaid, reading) {
    try {
        await mermaid.render(`mermaid-check-${drawings += 1}`, reading);
    } catch (error) {
        if (/layout algorithm/i.test(String(error?.message ?? error))) throw error;
    } finally {
        page.window.document.body.replaceChildren();
    }
}

// Mermaid's parsed Sankey graph, refused as its layout (d3-sankey) refuses it: when its links, a node's link to itself
// included, return to a node they left. The message names one such cycle.
function oneWay({ nodes, links }) {
    const next = new Map(nodes.map(({ id }) => [id, []]));
    for (const { source, target } of links) next.get(source)?.push(target);
    const done = new Set();
    for (const start of next.keys()) {
        const path = [[start, 0]];
        const open = new Set([start]);
        while (path.length && !done.has(start)) {
            const top = path.at(-1);
            const to = next.get(top[0])[top[1]++];
            if (to === undefined) { done.add(top[0]); open.delete(top[0]); path.pop(); continue; }
            if (open.has(to)) {
                const cycle = [...path.slice(path.findIndex(([id]) => id === to)).map(([id]) => id), to];
                throw new Error(`circular link: ${cycle.map((id) => JSON.stringify(id)).join(' -> ')}`);
            }
            if (!done.has(to)) { open.add(to); path.push([to, 0]); }
        }
    }
}

async function verdict(source) {
    if (shared.richSourceTooLong(source)) return { verdict: 'too_long', message: '' };
    if (!page && !broken) {
        try {
            page = await openPage();
        } catch (error) {
            broken = `environment: ${error?.name || 'Error'}: ${String(error?.message ?? error).slice(0, MAX_MESSAGE)}`;
        }
    }
    if (broken) return { verdict: 'unknown', message: broken };
    try {
        const { mermaid } = page.window;
        const reading = shared.mermaidReading(source, page.window.document);
        const { diagramType, config } = await mermaid.parse(reading);
        // Mermaid's own error picture parses too; the chat never mounts it (chat_markdown.js).
        if (diagramType === 'error') {
            return { verdict: 'error', message: "Mermaid reads this as its own error diagram ('error')." };
        }
        // A Gantt's dates are read only when it is drawn: its own data check, without drawing ("Invalid date:…").
        if (diagramType === 'gantt') (await mermaid.mermaidAPI.getDiagramFromText(reading)).db.getTasks();
        // A Sankey's flow is laid out only when it is drawn, and its layout refuses a cycle ("circular link").
        if (diagramType === 'sankey') oneWay((await mermaid.mermaidAPI.getDiagramFromText(reading)).db.getGraph());
        if (config?.layout) await drawn(mermaid, reading);
        return { verdict: 'ok', message: '' };
    } catch (error) {  // the diagram's own (an edge style past its edges is a TypeError); the next is parsed afresh
        return { verdict: 'error', message: String(error?.message ?? error).slice(0, MAX_MESSAGE) };
    }
}

// A source's diagram type as Mermaid's own detectors read it under the page's settings; undefined when none does.
function typeOf(source) {
    try {
        const { mermaid } = page.window;
        return mermaid.detectType(shared.mermaidReading(source, page.window.document), mermaid.mermaidAPI.getConfig());
    } catch {
        return undefined;
    }
}

async function main(request) {
    confine();
    await load();
    const text = String(request.text ?? '');
    const reading = diagramsOf(text);
    const { diagrams, consistent } = reading;
    if (request.op === 'check') {
        const rows = [];
        for (const { index, source, placed } of diagrams) rows.push({ index, source, placed, ...await verdict(source) });
        return { diagrams: rows, consistent };
    }
    if (request.op !== 'repair') throw new Error(`unknown op ${request.op}`);
    const rejected = {};
    const kept = {};
    for (const [index, source] of Object.entries(request.replacements || {})) {
        if (typeof source !== 'string' || !consistent || !diagrams[Number(index)]?.placed) rejected[index] = 'unplaced';
        else if (splice(text, reading, { [index]: source }) === null) rejected[index] = 'structure';
        else {
            const { verdict: judged } = await verdict(body(source));
            const was = judged === 'ok' ? typeOf(diagrams[Number(index)].source) : undefined;
            if (judged !== 'ok') rejected[index] = judged;
            else if (was !== undefined && was !== typeOf(body(source))) rejected[index] = 'type';
            else kept[index] = source;
        }
    }
    const repaired = Object.keys(kept).length ? splice(text, reading, kept) : text;
    if (repaired === null) {
        for (const index of Object.keys(kept)) rejected[index] = 'structure';
        return { text, applied: [], rejected };
    }
    return { text: repaired, applied: Object.keys(kept).map(Number), rejected };
}

let answer;
try {
    answer = await main(JSON.parse(readFileSync(0, 'utf8')));
} catch (error) {
    answer = { error: `${error?.name || 'Error'}: ${String(error?.message ?? error).slice(0, MAX_MESSAGE)}` };
}
answer.jsdom = page ? 'loaded' : 'not_loaded';
process.stdout.write(JSON.stringify(answer), () => {
    page?.window.close();
    process.exit(0);
});
