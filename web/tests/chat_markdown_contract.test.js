import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync, readdirSync } from 'node:fs';
import { enhanceChatMarkdown, mountChatMarkdown, resayMarkdownChrome } from '../modules/chat_markdown.js';
import { applyPayload, currentPayload, withPassiveLookups } from '../modules/i18n.js';
import { installDomDouble } from './dom_double.js';

test('mounting Markdown carries presentation without wrapping the content or owning enhancement', () => {
    const classes = new Set(['card-body']);
    const host = { classList: { add: (name) => classes.add(name) }, innerHTML: 'old content' };
    // The renderer fallback also gets the contract; loading libraries cannot
    // determine whether a host has the CSS needed to display its output.
    mountChatMarkdown(host, '<tag>\nsecond line');
    assert.deepEqual([...classes], ['card-body', 'ui-rich-content']);
    assert.equal(host.innerHTML, '&lt;tag&gt;<br>second line');
    mountChatMarkdown(host, '');
    assert.equal(host.innerHTML, '', 'clearing content leaves no old rendered blocks');
    assert.equal(classes.size, 2, 'reusing a host does not grow a wrapper or another CSS role');
});

test('rich Markdown mounts use the seam or the existing message template contract', () => {
    const modules = new URL('../modules/', import.meta.url);
    // The existing message factory (a text row's bubble) builds one HTML template, preserving its
    // direct-child layout. Its explicit host is the one string-rendering seam.
    const bubble = readFileSync(new URL('chat_text_bubble.js', modules), 'utf8');
    assert.ok(bubble.includes("message${richMarkdown ? ' ui-rich-content' : ''}"));
    // A room's own message: its links to saved rows are the room's jump controls (chat_markdown.js `rowLinks`).
    assert.match(bubble, /: renderChatMarkdown\(painted, \{ rowLinks: true, onPlain: \(\) => \{ unparsed = true; \} \}\);/);
    assert.equal([...bubble.matchAll(/\brenderChatMarkdown\s*\(/g)].length, 1,
        'a second raw render must not bypass the mounting seam inside chat_text_bubble.js');
    for (const file of readdirSync(modules).filter((name) => name.endsWith('.js') && !['chat_markdown.js', 'chat_text_bubble.js'].includes(name))) {
        const source = readFileSync(new URL(file, modules), 'utf8');
        assert.doesNotMatch(source, /\brenderChatMarkdown\b/,
            `${file}: mountChatMarkdown must attach the content contract with the HTML`);
    }
});

test('mounted code Copy repaints in place, preserving a live copy acknowledgement until its timer ends', async (t) => {
    const f = installDomDouble();
    const previous = currentPayload(), navigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const copied = [];
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: {
        clipboard: { writeText: async text => { copied.push(text); } },
    } });
    f.doc.documentElement = f.el('html');
    f.doc.createTreeWalker = () => ({ nextNode: () => null });
    applyPayload(null);
    const makeButton = () => f.el('button', { className: 'md-code-copy', dataset: { codeCopy: '' }, text: 'Copy' });
    const pending = makeButton(), idle = makeButton();
    const source = f.el('code', { text: 'literal  code' });
    const root = f.el('div', {}, f.el('div', { className: 'md-code-block' }, pending, f.el('pre', {}, source)), idle);
    f.doc.body.append(root);
    const stop = enhanceChatMarkdown(root);
    t.after(() => {
        stop(); f.restore(); applyPayload(previous);
        if (navigator) Object.defineProperty(globalThis, 'navigator', navigator); else delete globalThis.navigator;
    });
    t.mock.timers.enable({ apis: ['setTimeout'] });
    pending.focus();
    pending.click();
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(copied, ['literal  code']);
    assert.equal(pending.textContent, 'Copied');
    applyPayload({ language: 'ru', revision: 4, entries: {
        'code:code.copy': { text: 'Копировать' }, 'code:code.copy_code': { text: 'Копировать код' },
        'code:code.copied': { text: 'Скопировано' },
    } });
    withPassiveLookups(() => resayMarkdownChrome(root));
    assert.equal(idle.textContent, 'Копировать');
    assert.equal(idle.title, 'Копировать код');
    assert.equal(idle.getAttribute('aria-label'), 'Копировать код');
    assert.equal(pending.textContent, 'Copied');
    assert.equal(pending.getAttribute('aria-label'), 'Копировать код');
    assert.equal(f.doc.activeElement, pending);
    assert.equal(root.querySelector('pre > code'), source);
    assert.equal(source.textContent, 'literal  code');
    t.mock.timers.tick(1200);
    assert.equal(pending.classList.contains('is-copied'), false);
    assert.equal(pending.textContent, 'Копировать');
});
