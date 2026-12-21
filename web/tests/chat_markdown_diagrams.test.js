import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

// Which fenced blocks the server checks, read by the real vendored Marked (ouroboros/mermaid_env/check.mjs, #4927).
const priorMarked = globalThis.marked;
vm.runInThisContext(readFileSync(new URL('../marked.min.js', import.meta.url), 'utf8'));
const { MAX_RICH_BLOCK_SOURCE_LENGTH, MERMAID_CONFIG, codeTokens, isDiagram, prepareMarkdownSource } = await import(
    '../modules/chat_markdown_source.js');
const parser = new globalThis.marked.Marked({ gfm: true, breaks: true });
test.after(() => { globalThis.marked = priorMarked; });

const diagrams = (text) => codeTokens(parser.lexer(prepareMarkdownSource(text).source)).filter(isDiagram)
    .map((token) => token.text);

test('a diagram is a closed fence whose first word is literally mermaid, in any container', () => {
    const body = 'flowchart LR\n  A --> B';
    assert.deepEqual(diagrams(`\`\`\`mermaid\n${body}\n\`\`\``), [body]);
    assert.deepEqual(diagrams(`~~~~mermaid wide\n${body}\n~~~~~`), [body], 'a longer closing run closes it');
    assert.deepEqual(diagrams(`> \`\`\`mermaid\n> flowchart LR\n>   A --> B\n> \`\`\``), [body]);
    assert.deepEqual(diagrams(`- item\n\n  \`\`\`mermaid\n  flowchart LR\n    A --> B\n  \`\`\``), [body]);
    for (const lang of ['mermaid-x', 'Mermaid', '&#109;ermaid', 'm\\ermaid', '']) {
        assert.deepEqual(diagrams(`\`\`\`${lang}\n${body}\n\`\`\``), [], lang);
    }
    assert.deepEqual(diagrams(`    \`\`\`mermaid\n    ${body}\n    \`\`\``), [], 'indented code is code');
});

test('a fence still being written is code until its own closing fence arrives', () => {
    const open = '```mermaid\nflowchart LR\n  A --> B';
    assert.deepEqual(diagrams(open), []);
    assert.deepEqual(diagrams(`${open}\n\`\``), [], 'a shorter run does not close it');
    assert.deepEqual(diagrams(`> ${open.replaceAll('\n', '\n> ')}\n\nafter`), [], 'nor does its container ending');
    assert.equal(diagrams(`${open}\n\`\`\``).length, 1);
});

test('the page and the server share one Mermaid setting: strict, no start on load, no error picture', () => {
    assert.equal(MAX_RICH_BLOCK_SOURCE_LENGTH, 32768);
    assert.deepEqual({ ...MERMAID_CONFIG }, {
        startOnLoad: false, securityLevel: 'strict', theme: 'base', suppressErrorRendering: true });
    assert.ok(Object.isFrozen(MERMAID_CONFIG));
});

test('a quiz card hands its stake to the chat Markdown as written, so a fence opening it is a diagram', async () => {
    const { WS_MSG, fixture } = await import('./chat_decision_fixture.js');
    const fence = '```mermaid\nflowchart LR\n  A --> B\n```';
    for (const stake of [fence, `A diagram follows.\n\n${fence}`]) {
        const mounted = [];
        const fx = fixture({ renderMarkdown: (text) => { mounted.push(text); return ''; } });
        try {
            const card = fx.decision.buildQuizCard({ ...WS_MSG, stake });
            assert.deepEqual(diagrams(mounted.at(-1)), ['flowchart LR\n  A --> B'], stake);  // the stake is mounted last
            assert.equal(card.querySelector('.chat-quiz-stake-label').textContent, 'At stake:');
        } finally { fx.restore(); }
    }
});
