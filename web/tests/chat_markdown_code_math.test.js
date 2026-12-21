import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

// The real vendored parser: whether a block is code, or a link names a saved row, is marked's reading, not a guess.
// The sanitizer and the DOM post-pass are the browser's (test_markdown_reading_browser); here the post-pass meets only
// the nodes a test hands it by selector (`found`): just enough of a DOM to watch its own moves on them.
const priorMarked = globalThis.marked;
const priorDocument = globalThis.document;
const priorPurify = globalThis.DOMPurify;
vm.runInThisContext(readFileSync(new URL('../marked.min.js', import.meta.url), 'utf8'));
class Node {
    constructor(tag, attributes = {}, children = []) {
        Object.assign(this, { tagName: tag.toUpperCase(), attributes: { ...attributes }, dataset: {}, className: '', childNodes: [] });
        this.classList = { add: (name) => { this.className = `${this.className} ${name}`.trim(); },
            contains: name => this.className.split(/\s+/).includes(name) };
        this.append(...children);
    }
    getAttribute(name) { return this.attributes[name] ?? null; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    removeAttribute(name) { delete this.attributes[name]; }
    append(...nodes) { for (const node of nodes) { node.parent?.childNodes.splice(node.parent.childNodes.indexOf(node), 1); node.parent = this; this.childNodes.push(node); } }
    appendChild(node) { this.append(node); return node; }
    replaceWith(...nodes) {
        const siblings = this.parent.childNodes, at = siblings.indexOf(this);
        for (const node of nodes) { if (node.parent) node.parent.childNodes.splice(node.parent.childNodes.indexOf(node), 1); node.parent = this.parent; }
        siblings.splice(at, 1, ...nodes);
        this.parent = null;
    }
}
let found = {};
globalThis.document = {
    createElement: (tag) => (tag === 'template' ? {
        content: { querySelectorAll: (selector) => found[selector] || [] },
        get innerHTML() { return this.value; },
        set innerHTML(value) { this.value = String(value); },
    } : new Node(tag)),
};
globalThis.DOMPurify = { sanitize: (html) => html };
const { prepareMarkdownSource, renderChatMarkdown } = await import('../modules/chat_markdown.js');
test.after(() => {
    globalThis.marked = priorMarked;
    globalThis.document = priorDocument;
    globalThis.DOMPurify = priorPurify;
});

const plainMarked = new globalThis.marked.Marked({ gfm: true, breaks: true });
const markedAlone = (text) => plainMarked.parse(prepareMarkdownSource(text).source);
const MATHLIKE = '$$ a &amp; b <https://x.test/?q=1> \\(c\\) \\[d\\] $$';

test('code holding math-like text is exactly the code marked writes, with its URL and entity literal', () => {
    const cases = [
        `~~~\n${MATHLIKE}\n~~~`,
        `~~~~tex\n~~~\n${MATHLIKE}\n~~~~`,
        `    ${MATHLIKE}`,
        `\t${MATHLIKE}`,
        `\`\`\`\n${MATHLIKE}\n\`\`\``,
        `Span \`\`${MATHLIKE} \` tick\`\` done`,
        `> quote\n>\n>     ${MATHLIKE}`,
        `- item\n\n      ${MATHLIKE}`,
        `- item\n\n  ~~~\n  ${MATHLIKE}\n  ~~~`,
    ];
    for (const source of cases) {
        const html = renderChatMarkdown(source);
        assert.equal(html, markedAlone(source), source);
        assert.match(html, /&lt;https:\/\/x\.test\/\?q=1&gt;/, source);
        assert.match(html, /&amp;amp;/, source);
        assert.doesNotMatch(html, /<https:|<a\b|OUROBOROSLATEX/, source);
    }
});

test('a $$ in one code block never pairs with one outside it', () => {
    for (const fence of [['~~~sh\n', '\n~~~'], ['    ', ''], ['```sh\n', '\n```']]) {
        const block = `${fence[0]}echo $$${fence[1]}`;
        const source = `${block}\n\nmiddle **prose** $$x_1$$\n\n${block}`;
        const html = renderChatMarkdown(source);
        assert.equal(html.match(/<pre><code[^>]*>echo \$\$\n<\/code><\/pre>/g)?.length, 2, source);
        assert.match(html, /<p>middle <strong>prose<\/strong> \$\$x_1\$\$<\/p>/, source);
    }
});

test('prose math stays the author text and never restores a raw tag', () => {
    const html = renderChatMarkdown('see $$ a <https://x.test> &amp; b_1 *c* $$ and \\(x_1 * y\\)');
    assert.equal(html, '<p>see $$ a &lt;https://x.test&gt; &amp; b_1 *c* $$ and \\(x_1 * y\\)</p>\n');
    // Display math may still span a blank line when no code lies between.
    assert.equal(renderChatMarkdown('$$a_1\n\nb_2$$'), '<p>$$a_1\n\nb_2$$</p>\n');
    assert.equal(renderChatMarkdown('$$ "q" \'s\' $$'), '<p>$$ &quot;q&quot; &#39;s&#39; $$</p>\n');
});

test('an escaped < reads as < in prose and keeps its backslash in parked math', () => {
    // The browser reads `&#060;` as `<` (test_markdown_reading_browser checks the page); marked keeps
    // references as written, so the prose here shows the stand-in, never `&amp;` before it.
    assert.equal(renderChatMarkdown('\\<tag> 5 \\< 6 a\\\\<b>'), '<p>&#060;tag&gt; 5 &#060; 6 a\\&#60;b&gt;</p>\n');
    assert.equal(renderChatMarkdown('$$a \\< b$$ \\<t>'), '<p>$$a \\&#60; b$$ &#060;t&gt;</p>\n');
});

test('a $$ in code nested in a quote or list item never pairs with the prose after it', () => {
    // The nested code keeps marked's literal bytes (its URL, image and delimiters inert);
    // the prose after it keeps its Markdown and its math, parked so marked cannot read `*c*`.
    const code = 'echo $$ <https://x.test> ![i](https://x.test/i.png) \\(';
    const prose = 'after **bold** $$b_1 *c*$$';
    for (const source of [
        `>     ${code}\n> ${prose}`,
        `> quote\n> > deep\n> >\n> >     ${code}\n> ${prose}`,
        `- item\n\n      ${code}\n\n  ${prose}`,
        `- [ ] task\n\n      ${code}\n\n  ${prose}`,
        `1. [x] task\n\n   ~~~\n   ${code}\n   ~~~\n\n   ${prose}`,
    ]) {
        const html = renderChatMarkdown(source);
        assert.equal(html, markedAlone(source).replace('$$b_1 <em>c</em>$$', () => '$$b_1 *c*$$'), source);
        assert.match(html, /<pre><code>echo \$\$ &lt;https:\/\/x\.test&gt; !\[i\]\(https:\/\/x\.test\/i\.png\) \\\(\n<\/code><\/pre>/, source);
        assert.match(html, /<p>after <strong>bold<\/strong> \$\$b_1 \*c\*\$\$<\/p>/, source);
        assert.doesNotMatch(html, /<img|<a\b|<https:|OUROBOROSLATEX/, source);
    }
});

test('a quote whose blocks do not spell its text stays marked\'s own reading, its math with it', () => {
    // A repeated link definition is read without a token, so the page cannot place the code in it (`nestedCode`
    // without marked's trace stops there): the whole quote stays the author's code to the math reader.
    const source = '> [q]: https://e.test/1\n>\n> [q]: https://e.test/2\n>\n>     echo $$ <https://x.test> \\(\n>\n'
        + '> after **bold** $$b_1 *c*$$';
    assert.equal(renderChatMarkdown(source), markedAlone(source));
    assert.match(renderChatMarkdown(source), /<pre><code>echo \$\$ &lt;https:\/\/x\.test&gt; \\\(\n<\/code><\/pre>/);
    assert.match(renderChatMarkdown(source), /\$\$b_1 <em>c<\/em>\$\$/);
});

test('a task item keeps its checkbox and its prose, and its math stays the author text', () => {
    // marked moves a task's `[ ] ` out of the item's text into a checkbox child.
    const box = (checked) => `<input ${checked ? 'checked="" ' : ''}disabled="" type="checkbox">`;
    for (const [source, html] of [
        ['- [ ] Compute \\(x_1 + 1\\)', `<ul>\n<li>${box(false)} Compute \\(x_1 + 1\\)</li>\n</ul>\n`],
        ['- [x] Compute \\(x_1 + 1\\)', `<ul>\n<li>${box(true)} Compute \\(x_1 + 1\\)</li>\n</ul>\n`],
        ['- [ ] Compute $$x_1 *c*$$', `<ul>\n<li>${box(false)} Compute $$x_1 *c*$$</li>\n</ul>\n`],
        // A loose item carries its box inside its first paragraph.
        ['- [X] **one** \\[a_1\\]\n\n- [ ] two $$b *c*$$',
            `<ul>\n<li><p>${box(true)} <strong>one</strong> \\[a_1\\]</p>\n</li>\n<li><p>${box(false)} two $$b *c*$$</p>\n</li>\n</ul>\n`],
        ['> 1. [x] quoted \\(q\\)\n>    - [ ] nested `\\(c\\)` $$i *c*$$',
            `<blockquote>\n<ol>\n<li>${box(true)} quoted \\(q\\)<ul>\n<li>${box(false)} nested <code>\\(c\\)</code> $$i *c*$$</li>\n</ul>\n</li>\n</ol>\n</blockquote>\n`],
    ]) {
        assert.equal(renderChatMarkdown(source), html, source);
    }
});

// Display math marked alone would read as Markdown; the renderer parks it as the author wrote it.
const parked = (html) => html.replace(/\$\$([xy])_1 <em>c<\/em>\$\$/, (_, name) => `$$${name}_1 *c*$$`);

test('a code span marked reads across lines keeps its $$ from pairing with the prose math after it', () => {
    // Each span holds one $$ and runs of other lengths; only a run of its own length ends it.
    for (const n of [1, 2, 3, 4]) {
        const [run, shorter, longer] = [n, n - 1, n + 1].map((length) => '`'.repeat(length));
        const code = `echo $$ ${shorter} <https://x.test/?q=1> &amp; ![i](https://x.test/i.png)`;
        for (const source of [
            `Run ${run}${code}\nnext ${longer} $$ tail${run} then $$x_1 *c*$$`,
            `> Run ${run}${code}\n> next ${longer} $$ tail${run} then $$x_1 *c*$$`,
            `- Run ${run}${code}\n  next ${longer} $$ tail${run} then $$x_1 *c*$$`,
            `Run ${run}${code}\nnext ${longer} $$ tail${run} then $$x_1 *c*$$\n---`,
        ]) {
            const html = renderChatMarkdown(source);
            assert.equal(html, parked(markedAlone(source)), source);
            assert.ok(html.includes(`<code>echo $$ ${shorter} &lt;https://x.test/?q=1&gt; &amp;amp; `
                + `![i](https://x.test/i.png) next ${longer} $$ tail</code> then $$x_1 *c*$$`), source);
            assert.doesNotMatch(html, /<a\b|<img|<em>|OUROBOROSLATEX/, source);
        }
    }
});

test('a code span ends with its paragraph, list item or table row, so math after an open run is parked', () => {
    for (const source of [
        'a `x $$y_1 *c*$$\n\nb` z',
        '- a `x $$y_1 *c*$$\n- b` z',
        '> a `x $$y_1 *c*$$\n>\n> b` z',
        '| a | `x $$y_1 *c*$$ |\n| - | - |\n| b` | z |',
    ]) {
        const html = renderChatMarkdown(source);
        assert.equal(html, parked(markedAlone(source)), source);
        assert.doesNotMatch(html, /<code>|<em>/, source);
    }
});

test('an escaped backtick opens no span, and math that is a ``` line\'s last backtick stays in view', () => {
    assert.equal(renderChatMarkdown('\\``a $$` then $$x_1 *c*$$'), '<p>`<code>a $$</code> then $$x_1 *c*$$</p>\n');
    assert.equal(renderChatMarkdown('\\\\`a $$\nb` then $$x_1 *c*$$'), '<p>\\<code>a $$ b</code> then $$x_1 *c*$$</p>\n');
    // marked reads the first line as text: parking its `$$`$$` away would open a fence over the rest.
    assert.equal(renderChatMarkdown('``` $$`$$\n**bold** $$x_1 *c*$$'),
        '<p>``` $$`$$<br><strong>bold</strong> $$x_1 *c*$$</p>\n');
});

test('only a ``` that could open a fence keeps its line\'s math in view', () => {
    for (const [source, html] of [
        // It leads the line marked reads, after a quote's or list's marks or a code span's end.
        ['> ``` $$`$$\n> **bold** $$x_1 *c*$$',
            '<blockquote>\n<p>``` $$`$$<br><strong>bold</strong> $$x_1 *c*$$</p>\n</blockquote>\n'],
        ['1) ``` $$a$$ \\[`\\]\n   **bold** $$x_1 *c*$$',
            '<ol>\n<li>``` $$a$$ \\[`\\]<br><strong>bold</strong> $$x_1 *c*$$</li>\n</ol>\n'],
        ['x ```a\n``` $$`$$\n**bold** $$x_1 *c*$$',
            '<p>x <code>a </code> $$`$$<br><strong>bold</strong> $$x_1 *c*$$</p>\n'],
        // Anywhere else it is text however the math is parked: mid-line, after a code span or
        // parked math, or in a task box's text, which marked reads inline.
        ['Mention ``` literally; compute $$x_1 *c* + \\text{`q\'}$$',
            '<p>Mention ``` literally; compute $$x_1 *c* + \\text{`q&#39;}$$</p>\n'],
        ['`a` ``` $$x_1 *c* `$$', '<p><code>a</code> ``` $$x_1 *c* `$$</p>\n'],
        ['$$a\n``` b$$ $$x_1 *c* `$$', '<p>$$a\n``` b$$ $$x_1 *c* `$$</p>\n'],
        ['- [ ] ``` \\[x_1 *c* `\\]',
            '<ul>\n<li><input disabled="" type="checkbox"> ``` \\[x_1 *c* `\\]</li>\n</ul>\n'],
    ]) {
        assert.equal(renderChatMarkdown(source), html, source);
    }
});

// A link to one saved chat row (`[words](row:<chat>@<ts>#<hex>)`, the address memory_read prints): the parser keeps its
// words and address for the post-pass, which makes them a room's jump control or plain words.
const ADDRESS = 'row:7@2025-01-02T03:04:05+00:00#0123456789ab';

test('a link to a saved row keeps its exact address and words; any other destination stays marked\'s own link', () => {
    assert.equal(renderChatMarkdown(`The post: [full text](${ADDRESS}).`),
        `<p>The post: <span data-md-row-href="${ADDRESS}">full text</span>.</p>\n`);
    // Its words keep their Markdown; a negative chat id (a private contact's room) is an address too. A longer digest
    // stays as written, right or wrong past its first 12 hex: only the host's read of all of it names a row.
    assert.match(renderChatMarkdown('[the **quiz**](row:-5@2026-01-01T00:00:00+00:00#0123456789abcdef)'),
        /<span data-md-row-href="row:-5@2026-01-01T00:00:00\+00:00#0123456789abcdef">the <strong>quiz<\/strong><\/span>/);
    assert.match(renderChatMarkdown('[near](row:7@2025-01-02T03:04:05+00:00#0123456789abf)'),
        /data-md-row-href="row:7@2025-01-02T03:04:05\+00:00#0123456789abf"/);
    // A row saved without a time has an address too (chat_chain.row_slot); nothing near an address is read as one:
    // no prefix, no short digest, no blank, and none in angle brackets, which no author `<` opens here.
    assert.match(renderChatMarkdown('[x](row:5@#0123456789ab)'), /data-md-row-href="row:5@#0123456789ab"/);
    for (const href of ['row:abc', 'row:5@t#0123', 'row:5@a b#0123456789ab', 'final:task:0123456789abcdef', ADDRESS]) {
        assert.doesNotMatch(renderChatMarkdown(`[words](<${href}>)`), /data-md-row-href/, href);
    }
    assert.match(renderChatMarkdown('[site](https://example.com/a)'), /<a href="https:\/\/example.com\/a">site<\/a>/);
});

test('in a room\'s message the row link is a link its room follows; anywhere else it reads as its words', () => {
    const placeholder = () => {
        const host = new Node('p');
        const reference = new Node('span', { 'data-md-row-href': ADDRESS }, [new Node('strong')]);
        host.append(reference);
        found = { '[data-md-row-href]': [reference] };
        return host;
    };
    const room = placeholder();
    renderChatMarkdown(`[x](${ADDRESS})`, { rowLinks: true });
    const [link] = room.childNodes;
    assert.equal(link.tagName, 'A');
    assert.equal(link.className, 'md-link md-row-link');
    assert.equal(link.dataset.rowLink, ADDRESS);
    assert.equal(link.attributes.role, 'link');
    assert.equal(link.tabIndex, 0, 'keyboard reaches it');
    assert.equal(link.getAttribute('href'), null, 'no destination the page could follow: `#` names a page here');
    assert.equal(link.getAttribute('target'), null);
    assert.deepEqual(link.childNodes.map(node => node.tagName), ['STRONG'], 'its words, as written');

    const elsewhere = placeholder();
    renderChatMarkdown(`[x](${ADDRESS})`);
    assert.deepEqual(elsewhere.childNodes.map(node => node.tagName), ['STRONG'], 'a document or a Place shows the words');
    found = {};
});

test('a finished text draws closed and EOF-terminated mermaid fences', () => {
    const body = 'flowchart LR\n  A --> B';
    const drawn = (text, options) => {
        const host = new Node('div');
        const pre = new Node('pre');
        const code = Object.assign(new Node('code'), { classList: ['language-mermaid'], textContent: `${body}\n` });
        pre.append(code);
        host.append(pre);
        code.parentElement = pre;
        found = { 'pre > code': [code] };
        renderChatMarkdown(text, options);
        found = {};
        // A diagram holds its source; otherwise inspect the fallback source to make a regression legible.
        return host.childNodes.map((node) => [node.className, node.textContent ?? node.childNodes[2].childNodes[0].textContent]);
    };
    const diagram = [['md-mermaid', `${body}\n`]];
    for (const text of [`\`\`\`mermaid\n${body}\n\`\`\``, `\`\`\`mermaid\n${body}`, `> \`\`\`mermaid\n> ${body.replace('\n', '\n> ')}\n\nafter`]) {
        assert.deepEqual(drawn(text), diagram, text);
        assert.deepEqual(drawn(text, { rowLinks: true }), diagram, `a room's message: ${text}`);
        assert.deepEqual(drawn(text, { softBreaks: true }), diagram, `history or a document: ${text}`);
    }
});

// The page reads a fence's language from the class marked writes, and an HTML parser turns each reference there into
// its character: only an `&` written `&amp;` reaches the page as the author's `&`. So the page draws exactly the fences
// whose first word is literally `mermaid`, the ones the server's check reads (`isDiagram`, #4927).
test('a fence language reaches the page as written, so an entity never makes a block a diagram', () => {
    const classOf = (lang) => renderChatMarkdown(`\`\`\`${lang}\nflowchart LR\n  A --> B\n\`\`\``)
        .match(/<code class="([^"]*)"/)[1];
    assert.equal(classOf('mermaid'), 'language-mermaid');
    assert.equal(classOf('&#109;ermaid'), 'language-&amp;#109;ermaid', 'the page reads &#109;ermaid, not mermaid');
    assert.equal(classOf('mermaid&#32;wide'), 'language-mermaid&amp;#32;wide', 'a reference to a space splits no class');
    assert.equal(classOf('a<b'), 'language-a&amp;#60;b', '`<` travels as its stand-in');
    const shown = (text, read) => {
        const host = new Node('div');
        const pre = new Node('pre');
        const code = Object.assign(new Node('code'), { classList: [`language-${read}`], textContent: 'flowchart LR\n' });
        pre.append(code);
        host.append(pre);
        code.parentElement = pre;
        found = { 'pre > code': [code] };
        renderChatMarkdown(text);
        found = {};
        const [block] = host.childNodes;
        return [block.className, block.childNodes[0]?.textContent];
    };
    assert.deepEqual(shown('```&#109;ermaid\nflowchart LR\n```', '&#109;ermaid'), ['md-code-block', '&#109;ermaid']);
    assert.deepEqual(shown('```a<b\nflowchart LR\n```', 'a&#60;b'), ['md-code-block', 'a<b'], 'its label reads the `<`');
    assert.deepEqual(shown('```mermaid\nflowchart LR\n```', 'mermaid'), ['md-mermaid', undefined]);
});

// An address a message may not follow (a relative path, a script, a near miss of a row's) leaves no anchor to look
// like an action: the link's words stand in its place, as a refused image reference's do. A web address stays a link.
test('a link whose address is refused reads as its words; a web address stays a link that opens outside', () => {
    const host = new Node('p');
    const relative = new Node('a', { href: 'notes/next.md' }, [new Node('em')]);
    const script = new Node('a', { href: 'javascript:alert(1)' }, [new Node('strong'), new Node('code')]);
    const site = new Node('a', { href: 'https://example.com/a' }, [new Node('b')]);
    host.append(relative, script, site);
    found = { a: [relative, script, site] };
    renderChatMarkdown('x', { rowLinks: true });
    found = {};
    assert.deepEqual(host.childNodes.map(node => node.tagName), ['EM', 'STRONG', 'CODE', 'A']);
    assert.deepEqual([site.getAttribute('href'), site.className, site.target, site.rel, site.childNodes.map(node => node.tagName)],
        ['https://example.com/a', 'md-link', '_blank', 'noopener noreferrer', ['B']]);
});
