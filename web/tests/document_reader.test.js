import assert from 'node:assert/strict';
import test from 'node:test';

import {
    DOCUMENT_READER_MAX_BYTES,
    DOCUMENT_READER_TIMEOUT_MS,
    DocumentReadError,
    createDocumentReader,
    decodeDocumentText,
    documentReaderKind,
    readDocumentBytes,
} from '../modules/document_reader.js';
import { renderChatMarkdown } from '../modules/chat_markdown.js';
import { createChatMedia } from '../modules/chat_media.js';
import { stampNodeTimestamp } from '../modules/chat_activity.js';
import { syncQuestionMaterials } from '../modules/result_files.js';
import { SHELL_ICONS } from '../modules/page_icons.js';
import { uploadView } from './helpers/attachment_views.js';
import { shellStack } from './helpers/shell_stack.js';
import { sharedClose, wayOut } from './helpers/way_out.js';
import { FLUENT } from '../modules/fluent_glyphs.js';

const encoder = new TextEncoder();
const URL_SOURCE = { url: '/api/tasks/task-1/artifacts/report.md' };
// A control holding one shared glyph: its words, accessible name, tooltip, the glyph's geometry and whether it is round.
const glyphPath = (html) => /\sd="([^"]+)"/.exec(html)?.[1];
const glyphOf = (button) => ({ words: button.textContent, name: button.getAttribute('aria-label'), tip: button.getAttribute('title'),
    glyph: button.querySelector('svg')?.querySelector('path')?.getAttribute('d') ?? null, round: button.classList.contains('btn-glyph') });

// A real fetch Response over a stream that records how much the reader pulled.
function streamed(bytes, { status = 200, headers = {}, chunk = 1024, stallAfter = Infinity, failAfter = Infinity } = {}) {
    const pulls = { chunks: 0, cancelled: false };
    let offset = 0;
    const body = new ReadableStream({
        pull(controller) {
            if (pulls.chunks >= failAfter) { controller.error(new TypeError('network connection lost')); return; }
            if (pulls.chunks >= stallAfter) return new Promise(() => {});
            if (offset >= bytes.length) { controller.close(); return; }
            controller.enqueue(bytes.subarray(offset, offset + chunk));
            offset += chunk;
            pulls.chunks += 1;
        },
        cancel() { pulls.cancelled = true; },
    }, { highWaterMark: 0 });
    return { response: new Response(body, { status, headers }), pulls };
}

function recordingFetch(response) {
    const calls = [];
    const fetchImpl = async (url, init) => { calls.push({ url, init }); return response; };
    return { calls, fetchImpl };
}

test('the reader opens Markdown and plain text only, by extension first', () => {
    assert.equal(documentReaderKind('report.md', 'application/octet-stream'), 'markdown');
    assert.equal(documentReaderKind('NOTES.MARKDOWN', ''), 'markdown');
    assert.equal(documentReaderKind('log.txt', 'text/plain'), 'text');
    // A named non-text type is never read, whatever MIME it was sent with.
    assert.equal(documentReaderKind('page.html', 'text/plain'), '');
    assert.equal(documentReaderKind('icon.svg', 'image/svg+xml'), '');
    assert.equal(documentReaderKind('report.pdf', 'application/pdf'), '');
    assert.equal(documentReaderKind('README', 'text/markdown; charset=utf-8'), 'markdown');
    assert.equal(documentReaderKind('LICENSE', 'text/plain'), 'text');
    assert.equal(documentReaderKind('blob', 'application/octet-stream'), '');
    // Raster images open in the reader's image view; SVG stays a file whatever it is called.
    assert.deepEqual(['a.png', 'b.JPG', 'c.jpeg', 'd.gif', 'e.webp', 'f.avif'].map((name) => documentReaderKind(name, '')),
        Array(6).fill('image'));
    assert.equal(documentReaderKind('chart', 'image/png'), 'image');
    assert.equal(documentReaderKind('vector', 'image/svg+xml'), '');
    assert.equal(documentReaderKind('photo.heic', 'image/heic'), '');
});

test('inline delivered bytes decode whole or as an explicit bounded prefix', async () => {
    const small = await readDocumentBytes({ base64: Buffer.from('# Title\nbody').toString('base64') });
    assert.equal(new TextDecoder().decode(small.bytes), '# Title\nbody');
    assert.deepEqual([small.total, small.partial], [12, false]);
    const large = Buffer.alloc(100, 'a');
    const prefix = await readDocumentBytes({ base64: large.toString('base64') }, { limit: 10 });
    assert.deepEqual([prefix.bytes.length, prefix.total, prefix.partial], [10, 100, true]);
});

test('a known small file is fetched whole; an unknown size asks only for the bounded prefix', async () => {
    const whole = recordingFetch(new Response('# Hi', { headers: { 'content-length': '4' } }));
    const result = await readDocumentBytes(URL_SOURCE, { knownSize: 4, fetchImpl: whole.fetchImpl });
    assert.deepEqual(whole.calls[0].init.headers, {}, 'no Range for a file known to fit');
    assert.deepEqual([new TextDecoder().decode(result.bytes), result.total, result.partial], ['# Hi', 4, false]);

    const bytes = encoder.encode('x'.repeat(16));
    const ranged = recordingFetch(new Response(bytes, {
        status: 206, headers: { 'content-range': 'bytes 0-15/5000', 'content-length': '16' },
    }));
    const prefix = await readDocumentBytes(URL_SOURCE, { limit: 16, fetchImpl: ranged.fetchImpl });
    assert.equal(ranged.calls[0].url, URL_SOURCE.url);
    assert.deepEqual(ranged.calls[0].init.headers, { Range: 'bytes=0-15' });
    assert.deepEqual([prefix.bytes.length, prefix.total, prefix.partial], [16, 5000, true]);
    assert.equal(DOCUMENT_READER_MAX_BYTES, 1024 * 1024);
});

test('a server that ignores Range is read only to the cap and then cancelled', async () => {
    const { response, pulls } = streamed(new Uint8Array(64 * 1024).fill(97), { chunk: 1024 });
    const result = await readDocumentBytes(URL_SOURCE, { limit: 4096, fetchImpl: async () => response });
    assert.deepEqual([result.bytes.length, result.total, result.partial], [4096, null, true]);
    assert.ok(pulls.chunks <= 6, `pulled ${pulls.chunks} chunks for a 4 KiB cap`);
    assert.equal(pulls.cancelled, true, 'the rest of the body is cancelled, not drained');
});

test('an empty delivered file is read as empty; other 416 answers stay errors', async () => {
    const empty = await readDocumentBytes(URL_SOURCE, {
        fetchImpl: async () => new Response(null, { status: 416, headers: { 'content-range': 'bytes */0' } }),
    });
    assert.deepEqual([empty.bytes.length, empty.total, empty.partial], [0, 0, false]);
    // Only the exact empty-file answer: another size, or any other form ending in /0, is a refusal.
    for (const contentRange of ['bytes */10', 'bytes 0-9/0', 'bytes */00', 'items */0', '']) {
        await assert.rejects(readDocumentBytes(URL_SOURCE, {
            fetchImpl: async () => new Response(null, { status: 416, headers: contentRange ? { 'content-range': contentRange } : {} }),
        }), (error) => error instanceof DocumentReadError && error.status === 416, contentRange);
    }
});

test('a body that cannot be streamed is refused, never read whole', async () => {
    let wholeReads = 0;
    const unstreamed = {
        status: 200, headers: new Headers({ 'content-length': '5' }), body: null,
        arrayBuffer: async () => { wholeReads += 1; return new ArrayBuffer(5); },
        text: async () => { wholeReads += 1; return 'hello'; },
    };
    await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => unstreamed }),
        (error) => error instanceof DocumentReadError && error.code === 'unsupported');
    // A refusal without a stream keeps its status; its reason is simply unknown.
    await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => ({ ...unstreamed, status: 503 }) }),
        (error) => error.code === 'http' && error.status === 503 && error.reason === '');
    assert.equal(wholeReads, 0, 'no unbounded arrayBuffer() or text()');
});

test('an overflowing chunk is cut to the bound and the rest of the body cancelled', async () => {
    const { response, pulls } = streamed(new Uint8Array(64 * 1024).fill(98), { chunk: 64 * 1024 });
    const result = await readDocumentBytes(URL_SOURCE, { limit: 4096, fetchImpl: async () => response });
    assert.deepEqual([result.bytes.length, result.partial], [4096, true]);
    assert.equal(result.bytes.buffer.byteLength, 4096, 'the result holds the bound, not a view of the 64 KiB chunk');
    assert.equal(pulls.cancelled, true);
});

test('a refusal is read only as far as its bounded reason prefix', async () => {
    const huge = encoder.encode(JSON.stringify({ reason_code: 'artifact_unavailable', padding: 'p'.repeat(256 * 1024) }));
    const { response, pulls } = streamed(huge, { status: 503, chunk: 1024 });
    await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => response }),
        (error) => error.code === 'http' && error.status === 503 && error.reason === '');
    assert.ok(pulls.chunks <= 6, `pulled ${pulls.chunks} chunks of a refusal`);
    assert.equal(pulls.cancelled, true, 'the rest of the refusal is cancelled');
});

test('a body that fails part-way is a broken transfer and its stream is released', async () => {
    const { response } = streamed(new Uint8Array(8192).fill(97), { chunk: 1024, failAfter: 2 });
    await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => response }),
        (error) => error.code === 'incomplete');
    assert.equal(response.bodyUsed, true);
});

// Timers of the reader's own bound, recorded; the bound itself shortened to a few ms.
function boundTimers() {
    const real = { set: globalThis.setTimeout, clear: globalThis.clearTimeout };
    const live = new Set();
    globalThis.setTimeout = (callback, ms, ...args) => {
        if (ms !== DOCUMENT_READER_TIMEOUT_MS) return real.set(callback, ms, ...args);
        const id = real.set(() => { live.delete(id); callback(...args); }, 5);
        live.add(id);
        return id;
    };
    globalThis.clearTimeout = (id) => { live.delete(id); real.clear(id); };
    return { live, restore: () => Object.assign(globalThis, { setTimeout: real.set, clearTimeout: real.clear }) };
}

test('one bound covers the answer and the body; an owner abort stays an abort', async () => {
    const timers = boundTimers();
    try {
        const silent = (_url, init) => new Promise((_resolve, reject) => {
            init.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        });
        await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: silent }),
            (error) => error instanceof DocumentReadError && error.code === 'timeout', 'no answer');
        const stalled = streamed(new Uint8Array(8192).fill(97), { chunk: 1024, stallAfter: 2 });
        await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => stalled.response }),
            (error) => error.code === 'timeout', 'a body that stops arriving');
        assert.equal(stalled.pulls.cancelled, true, 'the stalled body is cancelled');
        const owner = new AbortController();
        const pending = readDocumentBytes(URL_SOURCE, { signal: owner.signal, fetchImpl: silent });
        owner.abort();
        await assert.rejects(pending, (error) => error.name === 'AbortError');
        await readDocumentBytes(URL_SOURCE, { fetchImpl: async () => new Response('ok', { headers: { 'content-length': '2' } }) });
        assert.equal(timers.live.size, 0, 'every read clears its bound, however it ended');
    } finally {
        timers.restore();
    }
});

test('refusals keep their status and reason code and never try another address', async () => {
    for (const [status, reason] of [[404, 'artifact_unverified'], [409, 'artifact_identity_changed'], [503, 'artifact_unavailable']]) {
        const { calls, fetchImpl } = recordingFetch(new Response(JSON.stringify({ error: 'x', reason_code: reason }), { status }));
        await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl }), (error) => (
            error instanceof DocumentReadError && error.code === 'http' && error.status === status && error.reason === reason));
        assert.equal(calls.length, 1, `${status}: exactly one request, to the delivered copy`);
    }
    await assert.rejects(readDocumentBytes({}, {}), (error) => error.code === 'unavailable');
});

test('a body shorter than its declared length is a broken transfer, not a partial document', async () => {
    const { response } = streamed(encoder.encode('hello'), { headers: { 'content-length': '10' } });
    await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => response }),
        (error) => error.code === 'incomplete');
});

test('network failures are typed while an abort stays an abort', async () => {
    await assert.rejects(readDocumentBytes(URL_SOURCE, { fetchImpl: async () => { throw new TypeError('Failed to fetch'); } }),
        (error) => error.code === 'network');
    const controller = new AbortController();
    const pending = readDocumentBytes(URL_SOURCE, {
        signal: controller.signal,
        fetchImpl: (_url, init) => new Promise((_resolve, reject) => {
            init.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        }),
    });
    controller.abort();
    await assert.rejects(pending, (error) => error.name === 'AbortError');
});

test('UTF-8 decoding separates a cut trailing character from malformed bytes and binary', () => {
    const text = encoder.encode('Привет, мир');
    const cut = text.subarray(0, 3); // 'П' and the first byte of 'р'
    assert.deepEqual(decodeDocumentText(cut, { partial: true }), { text: 'П', binary: false, malformed: false });
    // The same cut in a complete file is a malformed ending.
    assert.equal(decodeDocumentText(cut, { partial: false }).malformed, true);
    const interior = new Uint8Array([0x61, 0xff, 0x62]);
    assert.deepEqual(decodeDocumentText(interior, { partial: true }), { text: 'a�b', binary: false, malformed: true });
    assert.equal(decodeDocumentText(new Uint8Array([0x61, 0x00, 0x62])).binary, true);
    assert.equal(decodeDocumentText(new Uint8Array([0xef, 0xbb, 0xbf, 0x68, 0x69])).text, 'hi', 'a BOM is not content');
});

test('document Markdown reads a single newline as a soft break while chat keeps it', () => {
    const prior = { document: globalThis.document, marked: globalThis.marked, purify: globalThis.DOMPurify };
    const made = [];
    globalThis.marked = {
        Marked: class {
            constructor(options) { this.options = options; made.push(options); }
            lexer() { return []; }
            parse(source) { return `<p data-breaks="${this.options.breaks}">${source}</p>`; }
        },
    };
    globalThis.DOMPurify = { sanitize: (html) => html };
    globalThis.document = {
        createElement: () => ({
            content: { querySelectorAll: () => [] },
            get innerHTML() { return this.value; },
            set innerHTML(value) { this.value = String(value); },
        }),
    };
    try {
        assert.match(renderChatMarkdown('one\ntwo'), /data-breaks="true"/);
        assert.match(renderChatMarkdown('one\ntwo', { softBreaks: true }), /data-breaks="false"/);
        assert.match(renderChatMarkdown('again'), /data-breaks="true"/, 'chat keeps its own parser');
        assert.deepEqual(made.map((options) => options.breaks), [true, false], 'one parser per reading');
    } finally {
        globalThis.document = prior.document;
        globalThis.marked = prior.marked;
        globalThis.DOMPurify = prior.purify;
    }
});

// A small DOM, enough for the reader's own markup and the shared dialog focus
// helper, so the controller's lifecycle runs for real without a browser.
class FakeElement {
    constructor(doc, tag) {
        Object.assign(this, { ownerDocument: doc, tagName: tag.toUpperCase(), childNodes: [], parentNode: null,
            attrs: new Map(), listeners: new Map(), dataset: {}, hidden: false, open: false, scrollTop: 0, id: '' });
        const names = new Set();
        this.classList = {
            add: (...values) => values.forEach((value) => names.add(value)),
            remove: (...values) => values.forEach((value) => names.delete(value)),
            contains: (value) => names.has(value),
            toggle: (value, force = !names.has(value)) => { if (force) names.add(value); else names.delete(value); return force; },
        };
    }
    set className(value) { String(value).split(/\s+/).filter(Boolean).forEach((name) => this.classList.add(name)); }
    get children() { return this.childNodes.filter((node) => node instanceof FakeElement); }
    get isConnected() { let node = this; while (node.parentNode) node = node.parentNode; return node === this.ownerDocument.root; }
    get textContent() { return this.childNodes.map((node) => (node instanceof FakeElement ? node.textContent : node.text)).join(''); }
    set textContent(value) { this.replaceChildren({ text: String(value) }); }
    // Read back only from a text-only element, as `escapeHtmlText` does.
    get innerHTML() { return this.textContent.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
    set innerHTML(html) {
        this.replaceChildren();
        const stack = [this];
        for (const [, close, tag, attrs, text] of String(html).matchAll(/<(\/?)([a-z0-9-]+)([^>]*)>|([^<]+)/gi)) {
            if (text !== undefined) { if (text.trim()) stack.at(-1).append({ text }); continue; }
            if (close) { stack.pop(); continue; }
            const node = this.ownerDocument.createElement(tag);
            for (const [, name, value = ''] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) node.setAttribute(name, value);
            stack.at(-1).append(node);
            // A void element, or one closed in its own tag (an SVG glyph's `<path …/>`), holds nothing.
            if (!['br', 'input', 'img'].includes(tag.toLowerCase()) && !attrs.trimEnd().endsWith('/')) stack.push(node);
        }
    }
    get tabIndex() { return this.attrs.has('tabindex') ? Number(this.attrs.get('tabindex')) : this.tagName === 'BUTTON' ? 0 : -1; }
    set tabIndex(value) { this.attrs.set('tabindex', String(value)); }
    setAttribute(name, value) {
        if (name === 'class') this.className = value;
        else if (name === 'hidden') this.hidden = true;
        else if (name.startsWith('data-')) this.dataset[name.slice(5).replace(/-([a-z])/g, (_all, char) => char.toUpperCase())] = String(value);
        else this.attrs.set(name, String(value));
    }
    getAttribute(name) { return this.attrs.has(name) ? this.attrs.get(name) : null; }
    removeAttribute(name) { this.attrs.delete(name); if (name === 'open') this.open = false; }
    hasAttribute(name) { return this.attrs.has(name); }
    append(...nodes) { for (const node of nodes) { node.parentNode?.childNodes?.splice(node.parentNode.childNodes.indexOf(node), 1); node.parentNode = this; this.childNodes.push(node); } }
    appendChild(node) { this.append(node); return node; }
    before(node) { node.remove?.(); node.parentNode = this.parentNode; this.parentNode.childNodes.splice(this.parentNode.childNodes.indexOf(this), 0, node); }
    replaceChildren(...nodes) { this.childNodes.forEach((node) => { node.parentNode = null; }); this.childNodes = []; this.append(...nodes); }
    remove() { if (this.parentNode) { this.parentNode.childNodes.splice(this.parentNode.childNodes.indexOf(this), 1); this.parentNode = null; } }
    contains(node) { for (let current = node; current; current = current.parentNode) if (current === this) return true; return false; }
    matches(selector) {
        return selector.split(',').some((part) => {
            const match = part.trim().match(/^([a-z]*)((?:\.[\w-]+|\[[^\]]+\])*)$/i);
            if (!match || (match[1] && match[1].toUpperCase() !== this.tagName)) return false;
            return [...match[2].matchAll(/\.([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]/g)].every(([, name, attr, value]) => {
                if (name) return this.classList.contains(name);
                const key = attr.startsWith('data-') ? attr.slice(5).replace(/-([a-z])/g, (_all, char) => char.toUpperCase()) : null;
                const actual = attr === 'hidden' ? (this.hidden ? '' : null) : key ? this.dataset[key] ?? null : this.getAttribute(attr);
                return actual !== null && (value === undefined || actual === value);
            });
        });
    }
    closest(selector) { for (let node = this; node instanceof FakeElement; node = node.parentNode) if (node.matches(selector)) return node; return null; }
    querySelectorAll(selector) {
        const found = [];
        const visit = (node) => node.children.forEach((child) => { if (child.matches(selector)) found.push(child); visit(child); });
        visit(this);
        return found;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    getClientRects() { return [{}]; }
    focus() { this.ownerDocument.activeElement = this; }
    addEventListener(type, handler) { if (!this.listeners.has(type)) this.listeners.set(type, new Set()); this.listeners.get(type).add(handler); }
    removeEventListener(type, handler) { this.listeners.get(type)?.delete(handler); }
    dispatch(type, init = {}) {
        const event = { type, target: this, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, stopPropagation() {}, ...init };
        for (let node = this; node instanceof FakeElement; node = node.parentNode) for (const handler of [...(node.listeners.get(type) || [])]) handler(event);
        return event;
    }
    click() { return this.dispatch('click'); }
    showModal() { this.open = true; }
    close() { if (!this.open) return; this.open = false; this.dispatch('close'); }  // as a real dialog: shut, it is silent
}

function fakeDocument() {
    const doc = { activeElement: null, defaultView: { getComputedStyle: () => ({ visibility: 'visible' }) } };
    doc.createElement = (tag) => new FakeElement(doc, tag);
    doc.root = doc.createElement('html');
    doc.body = doc.createElement('body');
    doc.root.append(doc.body);
    doc.activeElement = doc.body;
    return doc;
}

// fetch answers the test releases by hand, recording each request's signal.
function heldFetch() {
    const pending = [];
    const fetchImpl = (url, init) => new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        pending.push({ url, signal: init.signal, answer: (body, options) => resolve(new Response(body, options)) });
    });
    return { pending, fetchImpl };
}

async function settle() { for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); }

function readerFixture() {
    const doc = fakeDocument();
    const held = heldFetch();
    const priorFetch = globalThis.fetch;
    globalThis.fetch = held.fetchImpl;
    const chat = doc.createElement('div');
    doc.body.append(chat);
    const item = (name) => {
        const node = doc.createElement('div');
        const card = doc.createElement('button');
        node.append(card);
        chat.append(node);
        return { node, card, file: { filename: name, meta: 'TXT · 5 B', kind: 'text', size: 5, canOpen: true,
            reader: { url: `/api/tasks/task-1/artifacts/${name}` } } };
    };
    const reader = createDocumentReader({ doc, actions: { open() {}, download() {} } });
    const dialog = () => doc.body.querySelector('.document-reader');
    const view = () => ({
        title: dialog()?.querySelector('.document-reader-title').textContent ?? null,
        status: dialog()?.querySelector('.document-reader-status')?.textContent ?? null,
        source: dialog()?.querySelector('.document-reader-source')?.textContent ?? null,
    });
    return { doc, held, chat, item, reader, dialog, view, restore: () => { reader.destroy(); globalThis.fetch = priorFetch; } };
}

test('the reader paints only its current file and a closed or superseded read paints nothing', async () => {
    const fx = readerFixture();
    try {
        const a = fx.item('a.txt');
        const b = fx.item('b.txt');
        assert.equal(fx.reader.open(a.file, { owner: a.node, returnFocus: a.card }), true);
        assert.equal(fx.dialog().getAttribute('aria-modal'), 'true', 'the shared focus helper handles keys inside it');
        assert.equal(fx.doc.activeElement, fx.dialog().querySelector('.document-reader-body'));
        assert.equal(fx.view().status, 'Loading the document…');
        // Opening another file replaces the dialog and aborts the first read.
        fx.reader.open(b.file, { owner: b.node, returnFocus: b.card });
        assert.equal(fx.held.pending[0].signal.aborted, true);
        assert.equal(fx.doc.body.querySelectorAll('.document-reader').length, 1);
        fx.held.pending[0].answer('first file', { headers: { 'content-length': '10' } });
        await settle();
        assert.deepEqual(fx.view(), { title: 'b.txt', status: 'Loading the document…', source: null });
        fx.held.pending[1].answer('second', { headers: { 'content-length': '6' } });
        await settle();
        assert.deepEqual(fx.view(), { title: 'b.txt', status: null, source: 'second' });

        // Closing returns focus to the card and leaves nothing behind.
        fx.dialog().querySelector('[data-reader-action="close"]').click();
        assert.equal(fx.dialog(), null);
        assert.equal(fx.doc.activeElement, b.card);
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.dialog().dispatch('keydown', { key: 'Escape' });
        assert.equal(fx.dialog(), null, 'Escape closes');
        assert.equal(fx.held.pending[2].signal.aborted, true, 'closing aborts the pending read');
        fx.held.pending[2].answer('late', { headers: { 'content-length': '4' } });
        await settle();
        assert.equal(fx.dialog(), null, 'a late answer reopens nothing');
    } finally {
        fx.restore();
    }
});

test('the reader closes with the message that opened it and with its chat', async () => {
    const fx = readerFixture();
    try {
        const a = fx.item('a.txt');
        const other = fx.item('other.txt');
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.reader.release(other.node);
        assert.ok(fx.dialog(), 'releasing another message keeps the reader');
        fx.reader.release(fx.chat);
        assert.equal(fx.dialog(), null, 'releasing an ancestor of the opening message closes it');
        assert.equal(fx.held.pending[0].signal.aborted, true);
        assert.notEqual(fx.doc.activeElement, a.card, 'a released message is not refocused');

        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.dialog().click(); // the backdrop is the dialog box itself
        assert.equal(fx.dialog(), null, 'a backdrop click closes');
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.reader.destroy();
        assert.equal(fx.dialog(), null);
        assert.equal(fx.reader.open(a.file, { owner: a.node }), false, 'a destroyed reader opens nothing');
    } finally {
        fx.restore();
    }
});

test('the reader is one layer over the chat: Back closes it to its card, and no way out leaves a layer', (t) => {
    const layers = shellStack(t);
    const fx = readerFixture();
    t.after(fx.restore);
    const [a, b] = ['a.txt', 'b.txt'].map((name) => fx.item(name));
    const open = ({ node, card, file }) => {
        fx.reader.open(file, { owner: node, returnFocus: card });
        assert.deepEqual([layers.size(), layers.get(layers.top())?.el === fx.dialog()], [1, true]);
    };
    open(a);
    open(b);  // another file takes its place, and its layer's
    layers.back('host-back');
    assert.deepEqual([fx.dialog(), layers.size(), fx.doc.activeElement === b.card], [null, 0, true]);
    for (const leave of [() => fx.dialog().querySelector('[data-reader-action="close"]').click(),
        () => fx.dialog().dispatch('keydown', { key: 'Escape' }), () => fx.reader.release(fx.chat), () => fx.reader.destroy()]) {
        open(a);
        leave();
        assert.deepEqual([fx.dialog(), layers.size()], [null, 0]);
    }
});

test('a read that outlasts its bound says so, waits for Retry, and close clears its timer', async () => {
    const timers = boundTimers();
    const fx = readerFixture();
    try {
        const a = fx.item('a.txt');
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        assert.equal(timers.live.size, 1);
        await new Promise((resolve) => setTimeout(resolve, 30));
        await settle();
        assert.equal(fx.view().status, `The document did not arrive within ${DOCUMENT_READER_TIMEOUT_MS / 1000} seconds, so loading stopped.Retry`);
        assert.equal(fx.held.pending[0].signal.aborted, true, 'the timed-out request is stopped');
        await new Promise((resolve) => setTimeout(resolve, 30));
        assert.equal(fx.held.pending.length, 1, 'nothing retries by itself');
        fx.dialog().querySelector('[data-reader-action="retry"]').click();
        assert.equal(fx.held.pending.length, 2);
        assert.equal(timers.live.size, 1);
        fx.reader.close();
        await settle();
        assert.equal(timers.live.size, 0, 'closing clears the bound of the pending read');
        assert.equal(fx.held.pending[1].signal.aborted, true);
    } finally {
        fx.restore();
        timers.restore();
    }
});

test('a refused copy says why, and Retry reads the same address again', async () => {
    const fx = readerFixture();
    try {
        const a = fx.item('a.txt');
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.held.pending[0].answer(JSON.stringify({ reason_code: 'artifact_unavailable' }), { status: 503 });
        await settle();
        // The status line, then its Retry button.
        assert.equal(fx.view().status, 'This device cannot read the delivered copy right now.Retry');
        const retry = fx.dialog().querySelector('[data-reader-action="retry"]');
        retry.focus();
        retry.click();
        assert.equal(fx.held.pending[1].url, a.file.reader.url, 'Retry asks the delivered copy, nothing else');
        assert.equal(fx.doc.activeElement, fx.dialog().querySelector('.document-reader-body'),
            'the replaced Retry hands focus to the reading region, not to a detached button');
        fx.held.pending[1].answer('hello', { headers: { 'content-length': '5' } });
        await settle();
        assert.equal(fx.view().source, 'hello');
        fx.reader.close();
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.held.pending[2].answer(JSON.stringify({ reason_code: 'artifact_unverified' }), { status: 404 });
        await settle();
        assert.match(fx.view().status, /did not pass its integrity check/);
        assert.equal(fx.dialog().querySelector('[data-reader-action="retry"]'), null, 'no Retry where it cannot help');
    } finally {
        fx.restore();
    }
});

// The real chat media controller over the small DOM, with fetch held by hand.
function mediaFixture() {
    const doc = fakeDocument();
    const held = heldFetch();
    const prior = { document: globalThis.document, window: globalThis.window, fetch: globalThis.fetch };
    Object.assign(globalThis, { document: doc, window: { open() {} }, fetch: held.fetchImpl });
    const feed = doc.createElement('div');
    doc.body.append(feed);
    const media = createChatMedia({
        chatSessionId: 'session', durableChatMediaUrl: (value) => String(value || ''), formatMsgTime: () => null,
        insertMessageNode: (node) => feed.append(node), senderLabel: () => 'Ouroboros', stampNodeTimestamp,
    });
    const delivered = (filename, second, taskId = 'task-g') => ({
        type: 'document', role: 'assistant', task_id: taskId, filename, mime: 'text/plain', size_bytes: 5,
        download_url: `/api/tasks/${taskId}/artifacts/${encodeURIComponent(filename)}`, ts: `2026-10-07T00:00:0${second}Z`,
    });
    const restore = () => { media.destroy(); Object.assign(globalThis, prior); };
    return { doc, held, feed, media, delivered, reader: () => doc.body.querySelector('.document-reader'), restore };
}

test('a grouped file evicted with the earlier bubble that holds it closes its reader', async () => {
    const { doc, held, feed, media, delivered, restore } = mediaFixture();
    try {
        const bubbles = [delivered('a.txt', 1), delivered('b.txt', 2)].map((msg) => {
            const bubble = media.buildDocumentBubble(msg);
            assert.equal(media.buildGallery('files', msg, bubble), true);
            return bubble;
        });
        // One task's files share the first bubble's grid; the second bubble is never inserted.
        assert.deepEqual([feed.children.length, bubbles[1].isConnected], [1, false]);
        const [wrapper] = feed.children;
        wrapper.querySelectorAll('.chat-file-card')[1].click();
        const reader = () => doc.body.querySelector('.document-reader');
        assert.equal(reader().querySelector('.document-reader-title').textContent, 'b.txt');
        media.release(bubbles[1]);
        assert.ok(reader(), 'the emptied bubble that never reached the feed owns nothing');
        media.release(wrapper);
        assert.equal(reader(), null, 'evicting the wrapper that holds the file closes its reader');
        assert.equal(held.pending[0].signal.aborted, true);
    } finally {
        restore();
    }
});

test('closeTransient closes the reader and the file dialog and keeps the chat as it was', async () => {
    const fx = mediaFixture();
    try {
        const notes = fx.media.buildDocumentBubble(fx.delivered('notes.txt', 1, 'task-n'));
        const archive = fx.media.buildDocumentBubble({ ...fx.delivered('data.bin', 2, 'task-b'), mime: 'application/octet-stream' });
        fx.feed.append(notes, archive);
        notes.querySelector('.chat-file-card').click();
        assert.ok(fx.reader(), 'the reader is open with its read pending');
        fx.media.closeTransient();
        assert.equal(fx.reader(), null, 'the reader is gone');
        assert.equal(fx.held.pending[0].signal.aborted, true, 'and its read stopped');
        archive.querySelector('.chat-file-card').click();
        const dialog = fx.doc.body.querySelector('.chat-file-dialog');
        assert.equal(dialog.open, true);
        fx.media.closeTransient();
        assert.equal(dialog.open, false, 'the file dialog closes too');
        // Nothing was released: the same cards open again.
        assert.deepEqual([notes.isConnected, archive.isConnected], [true, true]);
        notes.querySelector('.chat-file-card').click();
        assert.equal(fx.reader().querySelector('.document-reader-title').textContent, 'notes.txt');
        fx.held.pending[1].answer('hello', { headers: { 'content-length': '5' } });
        await settle();
        assert.equal(fx.reader().querySelector('.document-reader-source').textContent, 'hello');
    } finally {
        fx.restore();
    }
});

// The owner's attachments and Ouroboros's deliveries share one media controller: an uploaded
// Markdown or text file reads from its own upload like a delivered one, a PDF keeps the file
// dialog, and each modal ends with the message that holds its card, a grouped card's earlier bubble too.
test("owner uploads read beside the delivered reader, other files keep the dialog, and each modal ends with its own card", () => {
    const fx = mediaFixture();
    try {
        const owner = (caption, views) => {
            const bubble = fx.doc.createElement('div');
            bubble.innerHTML = `<div class="sender">You</div><div class="message">${caption}</div>`;
            fx.feed.append(bubble);
            assert.equal(fx.media.mountAttachments(bubble, views, caption), true);
            return bubble;
        };
        const earlier = owner('Earlier', [uploadView('sheet.pdf', 'file')]);
        const own = owner('Files', [uploadView('notes.md', 'file', { mime: 'application/octet-stream' }),
            uploadView('log.txt', 'file', { mime: 'application/octet-stream' }), uploadView('plan.pdf', 'file')]);
        // Two tasks each deliver two files; the second card of each joins its first bubble's grid.
        const group = (taskId, messages) => {
            const bubbles = messages.map((msg) => {
                const bubble = fx.media.buildDocumentBubble({ ...fx.delivered(msg.filename, msg.second, taskId), ...msg });
                assert.equal(fx.media.buildGallery('files', { ...fx.delivered(msg.filename, msg.second, taskId), ...msg }, bubble), true);
                return bubble;
            });
            assert.equal(bubbles[1].isConnected, false, `${messages[1].filename} joined ${messages[0].filename}`);
            return { wrapper: fx.feed.children.at(-1), dropped: bubbles[1] };
        };
        const report = group('task-r', [{ filename: 'report.pdf', second: 1, mime: 'application/pdf' }, { filename: 'report.md', second: 2 }]);
        const brief = group('task-b', [{ filename: 'data.pdf', second: 3, mime: 'application/pdf' }, { filename: 'brief.md', second: 4 }]);
        assert.equal(fx.feed.children.length, 4);
        const card = (root, name) => root.querySelectorAll('.chat-file-card')
            .find((node) => node.querySelector('.chat-file-name').textContent === name);
        const dialog = () => fx.doc.body.querySelector('.chat-file-dialog');
        const title = () => (dialog()?.open ? dialog().querySelector('.chat-file-dialog-title').textContent : null);
        // Read where the reader opens it; exactly the shell's More (no text) where the file opens the dialog, and
        // the set's document as the file's own glyph, in the owner's cards (chat_attachments.js) and the delivered
        // ones (chat_media.js) alike. A path is compared whole: an empty svg or another glyph is named, not passed.
        const pathOf = (key) => FLUENT[key].match(/ d="([^"]+)"/)[1];
        const [MORE, DOCUMENT] = [pathOf('more-horizontal-20-regular'), pathOf('document-20-filled')];
        // The small DOM has no combinators: the svg children of the holder, then their path children, by tag.
        const tagged = (node, tag) => (node?.children || []).filter((child) => child.tagName?.toLowerCase() === tag);
        const drawn = (root, selector) => tagged(root.querySelector(selector), 'svg')
            .flatMap((svg) => tagged(svg, 'path').map((path) => path.getAttribute('d')));
        const end = (root, name) => {
            const node = card(root, name);
            assert.deepEqual(drawn(node, '.chat-file-glyph'), [DOCUMENT], `${name} wears the set's document`);
            const more = node.querySelector('.chat-file-more');
            if (!more) return '';
            const words = more.textContent.trim();
            const paths = drawn(node, '.chat-file-more');
            if (words) return paths.length ? `words and a glyph: ${words}` : words;
            return paths.length === 1 && paths[0] === MORE ? 'more' : `drawn ${JSON.stringify(paths)}`;
        };
        assert.deepEqual(['notes.md', 'log.txt', 'plan.pdf'].map((name) => end(own, name)), ['Read', 'Read', 'more']);
        assert.deepEqual(['report.md', 'report.pdf'].map((name) => end(report.wrapper, name)), ['Read', 'more']);
        assert.deepEqual(['report.md', 'report.pdf'].map((name) => Boolean(card(report.wrapper, name).querySelector('.is-read'))), [true, false]);
        // A file nothing can open (its download failed) has no end at all, yet wears the same document.
        const lost = owner('Lost', [uploadView('lost.pdf', 'file', { available: false, unavailable: 'download_failed' })]);
        assert.equal(end(lost, 'lost.pdf'), '');
        assert.equal(card(lost, 'lost.pdf').querySelector('.chat-file-meta').textContent.includes('could not be downloaded'), true);

        // The owner's own Markdown and text read in the same reader, from the upload the card names.
        for (const name of ['notes.md', 'log.txt']) {
            card(own, name).click();
            assert.equal(title(), null, `${name} opens no file dialog`);
            assert.deepEqual(['.document-reader-title', '.document-reader-meta'].map((selector) => fx.reader().querySelector(selector).textContent),
                [name, `${name.split('.')[1].toUpperCase()} · 2.0 KB`]);
            assert.equal(fx.held.pending.at(-1).url, uploadView(name, 'file').url, 'read from its own upload, no other address');
            assert.equal(fx.reader().querySelector('[data-reader-action="open"]').hidden, false, 'Open stays explicit');
        }
        fx.media.closeTransient();
        const later = owner('Later', [uploadView('draft.md', 'file', { mime: 'application/octet-stream' })]);
        card(later, 'draft.md').click();
        fx.media.release(own);
        assert.ok(fx.reader(), "another message's release leaves this reader open");
        fx.media.release(later);
        assert.equal(fx.reader(), null, "releasing the owner's message closes the reader its card opened");
        assert.equal(fx.held.pending.at(-1).signal.aborted, true, 'and stops its read');
        card(later, 'draft.md').click();
        assert.equal(fx.reader(), null, 'a released card opens nothing');
        card(report.wrapper, 'report.pdf').click();
        assert.equal(title(), 'report.pdf');
        // Its head is the file's name and the way out, the shared × alone and named (#4373 item 7); its actions follow.
        assert.deepEqual(wayOut(dialog().querySelector('[data-file-action="close"]')), sharedClose('Close'));
        assert.deepEqual(dialog().querySelector('.chat-file-dialog-actions').children.map((button) => button.dataset.fileAction),
            ['open', 'download']);
        const part = (node) => ['chat-file-dialog-title', 'chat-file-dialog-actions', 'chat-file-dialog-close'].find((name) => node.classList.contains(name));
        assert.deepEqual(dialog().querySelector('.chat-file-dialog-panel').children.map(part),
            ['chat-file-dialog-title', 'chat-file-dialog-actions', 'chat-file-dialog-close'], 'the keys reach the file\'s actions first, as in the reader');
        fx.media.release(report.dropped);
        assert.equal(title(), 'report.pdf', 'the emptied bubble that never reached the feed owns nothing');
        fx.media.release(report.wrapper);
        assert.equal(title(), null, 'releasing the group that holds report.pdf closes its file dialog');

        card(brief.wrapper, 'brief.md').click();
        assert.equal(fx.reader().querySelector('.document-reader-title').textContent, 'brief.md');
        fx.media.release(earlier);
        assert.ok(fx.reader(), "releasing an owner's message leaves the delivered reader open");
        fx.media.release(brief.wrapper);
        assert.equal(fx.reader(), null, 'releasing the group that holds brief.md closes its reader');
        assert.equal(fx.held.pending.at(-1).signal.aborted, true, 'and stops its read');

        const kept = owner('Kept', [uploadView('plan.pdf', 'file')]);
        card(kept, 'plan.pdf').click();
        assert.equal(title(), 'plan.pdf');
        fx.media.release(brief.wrapper);
        assert.equal(title(), 'plan.pdf', "another message's release leaves the owner's file dialog open");
        fx.media.release(kept);
        assert.equal(title(), null, "releasing the owner's message closes the dialog its card opened");
        card(kept, 'plan.pdf').click();
        assert.deepEqual([title(), fx.reader()], [null, null], 'a released card opens nothing');
    } finally {
        fx.restore();
    }
});

test('the whole delivered name decides readability; only its display is cut to 200 characters', () => {
    const fx = mediaFixture();
    try {
        const long = `${'a'.repeat(202)}.md`;
        const disguised = `${'b'.repeat(197)}.md.html`;
        assert.deepEqual([long.length, disguised.length], [205, 205]);
        const [markdown, html] = [[long, 1], [disguised, 2]].map(([name, second]) => {
            const bubble = fx.media.buildDocumentBubble(fx.delivered(name, second, `task-${second}`));
            fx.feed.append(bubble);
            return bubble;
        });
        const card = (bubble) => ({
            name: bubble.querySelector('.chat-file-name').textContent,
            meta: bubble.querySelector('.chat-file-meta').textContent,
            read: Boolean(bubble.querySelector('.chat-file-more.is-read')),
        });
        assert.deepEqual(card(markdown), { name: long.slice(0, 200), meta: 'MD · 5 B', read: true });
        // Cut to 200, this name would end in `.md`; it is HTML and is not read.
        assert.equal(disguised.slice(0, 200).endsWith('.md'), true);
        assert.deepEqual(card(html), { name: disguised.slice(0, 200), meta: 'HTML · 5 B', read: false });
        html.querySelector('.chat-file-card').click();
        assert.equal(fx.reader(), null, 'the disguised HTML keeps the file dialog');
        assert.equal(fx.doc.body.querySelector('.chat-file-dialog').open, true);
        fx.media.closeTransient();
        markdown.querySelector('.chat-file-card').click();
        assert.equal(fx.reader().querySelector('.document-reader-title').textContent, long.slice(0, 200));
    } finally {
        fx.restore();
    }
});

test('the document name, size line and text are marked authored; the reader chrome is not', async () => {
    const fx = readerFixture();
    try {
        const a = fx.item('a.txt');
        fx.reader.open(a.file, { owner: a.node, returnFocus: a.card });
        fx.held.pending[0].answer('hello', { headers: { 'content-length': '5' } });
        await settle();
        const authored = (selector) => fx.dialog().querySelector(selector).closest('[data-i18n-authored]') !== null;
        assert.deepEqual(['.document-reader-title', '.document-reader-meta', '.document-reader-source'].map(authored),
            [true, true, true]);
        assert.deepEqual(['.document-reader-body', '[data-reader-action="close"]', '[data-reader-view="source"]'].map(authored),
            [false, false, false]);
    } finally {
        fx.restore();
    }
});

// --- Images (DESIGN "Document reading"): the same reader shows the source a tile displays ---

const ARTIFACT_PNG = '/api/tasks/task-1/artifacts/chart.png';
const imageFile = (src, extra = {}) => ({ kind: 'image', src, filename: 'chart.png', meta: 'PNG', canOpen: true, ...extra });

// Every <img> the reader creates, in order: a load is one detached image the test settles by hand.
function imageCapture(doc) {
    const images = [];
    const make = doc.createElement;
    doc.createElement = (tag) => {
        const node = make(tag);
        if (tag === 'img') images.push(node);
        return node;
    };
    return images;
}

test('an image opens fitted, zooms through scene controls, and returns focus without scrolling the chat', async () => {
    const fx = readerFixture();
    const images = imageCapture(fx.doc);
    try {
        const tile = fx.item('chart.png');
        const returned = [];
        tile.card.focus = (options) => { returned.push(options); fx.doc.activeElement = tile.card; };
        assert.equal(fx.reader.open(imageFile(ARTIFACT_PNG, { title: 'Quarterly chart' }),
            { owner: tile.node, returnFocus: tile.card, pointer: true }), true);
        const body = fx.dialog().querySelector('.document-reader-body');
        assert.deepEqual([fx.view().title, fx.view().status, body.getAttribute('aria-label'), body.getAttribute('aria-busy')],
            ['Quarterly chart', 'Loading the image…', 'Image', 'true']);
        assert.equal(fx.held.pending.length, 0, 'an image is not read as document bytes');
        assert.deepEqual(images.map((img) => [img.getAttribute('src'), img.getAttribute('alt')]), [[ARTIFACT_PNG, 'Quarterly chart']]);
        images[0].dispatch('load');
        await settle();
        const stage = body.children[0];
        assert.deepEqual([stage.classList.contains('document-reader-image-stage'), stage.children[0], body.getAttribute('aria-busy')],
            [true, images[0], 'false']);
        assert.deepEqual([body.classList.contains('is-image'), body.classList.contains('is-actual')], [true, false]);
        const zoom = fx.dialog().querySelector('.document-reader-zoom');
        assert.equal(zoom.hidden, false);
        zoom.querySelector('[data-reader-zoom="in"]').click();
        zoom.querySelector('[data-reader-zoom="reset"]').click();
        assert.equal(zoom.querySelector('[data-reader-zoom="reset"]').textContent, 'Reset');
        // + and − zoom the picture; with ⌘ or Ctrl (or Alt) they are the window's, and one the app already took for the
        // window's size (its capture listener prevented it) is not the picture's too.
        const values = new Map();
        stage.style = { setProperty: (name, value) => values.set(name, value), getPropertyValue: (name) => values.get(name) || '' };
        zoom.querySelector('[data-reader-zoom="reset"]').click();
        const scale = () => stage.style.getPropertyValue('--image-scale');
        const fitted = scale();
        assert.notEqual(fitted, '');
        const press = (init) => fx.dialog().dispatch('keydown', init).defaultPrevented;
        // Fitted, each of these would zoom the picture in or reset it (a key it takes) if it were the picture's.
        assert.deepEqual([{ key: '+', metaKey: true }, { key: '+', ctrlKey: true }, { key: '0', altKey: true },
            { key: '+', defaultPrevented: true }].map(press), [false, false, false, true]);
        assert.equal(scale(), fitted, 'the picture keeps its zoom');
        assert.equal(press({ key: '+' }), true);
        const zoomed = scale();
        assert.notEqual(zoomed, fitted, 'a plain + zooms the picture');
        // A question over the picture has its own keys: its select's arrows and what is typed in it never move the picture.
        const question = fx.doc.createElement('div'), choice = fx.doc.createElement('select');
        question.setAttribute('aria-modal', 'true');
        question.append(choice);
        fx.dialog().append(question);
        assert.deepEqual(['ArrowDown', '+', '0'].map((key) => choice.dispatch('keydown', { key }).defaultPrevented), [false, false, false]);
        assert.equal(scale(), zoomed);
        question.remove();
        // Zoomed in, ⌘− and Ctrl− (the window's smaller size) would zoom it out if they were the picture's.
        assert.deepEqual([{ key: '-', metaKey: true }, { key: '-', ctrlKey: true }].map(press), [false, false]);
        assert.equal(scale(), zoomed, 'the window\'s − leaves the picture as it is');
        assert.equal(press({ key: '0' }), true);
        assert.equal(scale(), fitted);
        assert.deepEqual([body.children[0], stage.children[0], images.length], [stage, images[0], 1], 'the decoded image is kept, nothing loads again');
        fx.dialog().dispatch('keydown', { key: 'Escape' });
        assert.equal(fx.dialog(), null);
        // In place before showModal (the engine's own close restores it) and back after close: never scrolled.
        assert.deepEqual(returned, [{ preventScroll: true }, { preventScroll: true }], 'the chat keeps its place');
        assert.equal(fx.doc.activeElement, tile.card, 'focus is back on the tile');
    } finally {
        fx.restore();
    }
});

// The reader's head (#4373 item 7, owner decision 27.11.2026): its view is the shared strip, the chosen view `.active`
// on every paint (the strip's fill follows that) and pressed for a reader; its way out is the shared ×, its zoom the
// shared − and +, each named by its accessible name, which is also its tooltip: no word Close and no typed mark.
test("the reader's head: the view is the shared strip, the way out and the zoom are the shared glyphs, named", async () => {
    const fx = readerFixture();
    const images = imageCapture(fx.doc);
    try {
        const notes = fx.item('notes.md');
        fx.reader.open({ ...notes.file, filename: 'notes.md', kind: 'markdown' }, { owner: notes.node, returnFocus: notes.card });
        fx.held.pending[0].answer('# Notes', { headers: { 'content-length': '7' } });
        await settle();
        const strip = fx.dialog().querySelector('.document-reader-views');
        const views = () => strip.querySelectorAll('[data-reader-view]').map((button) => [button.dataset.readerView,
            button.classList.contains('ui-segment') && !button.classList.contains('btn'), button.classList.contains('active'),
            button.getAttribute('aria-pressed')]);
        assert.deepEqual([strip.hidden, strip.classList.contains('ui-segment-group')], [false, true]);
        assert.deepEqual(views(), [['formatted', true, true, 'true'], ['source', true, false, 'false']]);
        strip.querySelector('[data-reader-view="source"]').click();
        assert.deepEqual(views(), [['formatted', true, false, 'false'], ['source', true, true, 'true']], 'the choice moves with the press');
        assert.equal(fx.view().source, '# Notes');
        strip.querySelector('[data-reader-view="formatted"]').click();
        assert.deepEqual(views(), [['formatted', true, true, 'true'], ['source', true, false, 'false']], 'and back, on every paint');
        assert.deepEqual(wayOut(fx.dialog().querySelector('[data-reader-action="close"]')), sharedClose('Close document'));
        fx.dialog().querySelector('[data-reader-action="close"]').click();

        const tile = fx.item('chart.png');
        fx.reader.open(imageFile(ARTIFACT_PNG), { owner: tile.node, returnFocus: tile.card });
        images[0].dispatch('load');
        await settle();
        const zoom = [...fx.dialog().querySelectorAll('[data-reader-zoom]')].map(glyphOf);
        assert.deepEqual(zoom, [
            { words: '', name: 'Zoom out', tip: 'Zoom out', glyph: glyphPath(SHELL_ICONS.minus), round: true },
            { words: 'Reset', name: null, tip: null, glyph: null, round: false },
            { words: '', name: 'Zoom in', tip: 'Zoom in', glyph: glyphPath(SHELL_ICONS.plus), round: true },
        ]);
        assert.notEqual(glyphPath(SHELL_ICONS.minus), glyphPath(SHELL_ICONS.plus), 'two marks, never one twice');
        assert.equal(fx.dialog().querySelector('.document-reader-views').hidden, true, 'an image has no view to choose');
    } finally {
        fx.restore();
    }
});

test('a phone image scene toggles existing chrome without changing the image, while text stays ordinary', async () => {
    const fx = readerFixture();
    const images = imageCapture(fx.doc);
    const matchMedia = fx.doc.defaultView.matchMedia;
    fx.doc.defaultView.matchMedia = (query) => ({ matches: query.includes('pointer: coarse') || query.includes('max-width: 620px') });
    try {
        const tile = fx.item('chart.png');
        fx.reader.open(imageFile(ARTIFACT_PNG), { owner: tile.node, returnFocus: tile.card });
        const dialog = fx.dialog();
        const head = dialog.querySelector('.document-reader-head');
        assert.equal(dialog.classList.contains('is-image-scene'), true);
        assert.equal(head.hidden, false, 'scene chrome starts visible');
        images[0].dispatch('load');
        await settle();
        const body = dialog.querySelector('.document-reader-body');
        const stage = body.querySelector('.document-reader-image-stage');
        stage.dispatch('pointerdown', { pointerId: 1, pointerType: 'touch', clientX: 20, clientY: 20, isPrimary: true });
        stage.dispatch('pointerup', { pointerId: 1, pointerType: 'touch', clientX: 20, clientY: 20, isPrimary: true });
        stage.dispatch('click', { detail: 1 });
        assert.deepEqual([head.hidden, dialog.classList.contains('is-scene-chrome-hidden'), images[0].getAttribute('src')],
            [true, true, ARTIFACT_PNG]);
        // Its heading hidden, the dialog is named by its file: that name is the file's, while the words inside it translate.
        assert.deepEqual([dialog.getAttribute('aria-label'), dialog.dataset.i18nSkipAttrs], ['chart.png', '']);
        stage.dispatch('pointerdown', { pointerId: 2, pointerType: 'touch', clientX: 20, clientY: 20, isPrimary: true });
        stage.dispatch('pointermove', { pointerId: 2, pointerType: 'touch', clientX: 40, clientY: 20 });
        stage.dispatch('pointerup', { pointerId: 2, pointerType: 'touch', clientX: 40, clientY: 20, isPrimary: true });
        stage.dispatch('click', { detail: 1 });
        assert.equal(head.hidden, true, 'a pan does not toggle the scene');
        body.dispatch('keydown', { key: 'Tab' });
        assert.equal(head.hidden, false, 'keyboard reveals hidden chrome');
        dialog.querySelector('[data-reader-zoom="in"]').click();
        assert.equal(head.hidden, false, 'action clicks do not hide chrome');
        fx.reader.close();

        const text = fx.item('notes.txt');
        fx.reader.open(text.file, { owner: text.node, returnFocus: text.card });
        assert.equal(fx.dialog().classList.contains('is-image-scene'), false, 'text has no scene class');
    } finally {
        fx.doc.defaultView.matchMedia = matchMedia;
        fx.restore();
    }
});

test('a superseded, closed or released image load paints nothing and its late events find no listener', async () => {
    const fx = readerFixture();
    const images = imageCapture(fx.doc);
    try {
        const a = fx.item('a.png');
        const b = fx.item('b.png');
        fx.reader.open(imageFile('data:image/png;base64,AAAA'), { owner: a.node, returnFocus: a.card });
        fx.reader.open(imageFile(ARTIFACT_PNG, { filename: 'b.png' }), { owner: b.node, returnFocus: b.card });
        assert.equal(fx.doc.body.querySelectorAll('.document-reader').length, 1);
        assert.deepEqual([images[0].getAttribute('src'), images[0].listeners.get('load').size], [null, 0],
            'the superseded load is dropped with its listeners');
        images[0].dispatch('load');
        await settle();
        assert.deepEqual([fx.view().title, fx.view().status], ['b.png', 'Loading the image…']);
        fx.reader.release(a.node);
        assert.ok(fx.dialog(), "another message's release keeps it");
        fx.reader.release(b.node);
        assert.equal(fx.dialog(), null, 'the message that opened it takes it along');
        assert.equal(images[1].getAttribute('src'), null);
        for (const type of ['load', 'error']) images[1].dispatch(type);
        await settle();
        assert.equal(fx.dialog(), null, 'a late load or error reopens nothing');
        fx.reader.open(imageFile(ARTIFACT_PNG), { owner: a.node, returnFocus: a.card });
        fx.reader.destroy();
        assert.equal(images[2].getAttribute('src'), null, 'destroy drops the pending load too');
    } finally {
        fx.restore();
    }
});

test('a failed image says so; Retry loads the same source, and refused inline bytes offer no Retry', async () => {
    const fx = readerFixture();
    const images = imageCapture(fx.doc);
    try {
        const tile = fx.item('chart.png');
        fx.reader.open(imageFile(ARTIFACT_PNG), { owner: tile.node, returnFocus: tile.card });
        images[0].dispatch('error');
        await settle();
        assert.equal(fx.view().status, 'Could not load the image. Retry, or download it to open it in another app.Retry');
        fx.dialog().querySelector('[data-reader-action="retry"]').click();
        assert.deepEqual(images.map((img) => img.getAttribute('src')), [null, ARTIFACT_PNG], 'the same source, no other address');
        assert.equal(fx.doc.activeElement, fx.dialog().querySelector('.document-reader-body'));
        images[1].dispatch('load');
        await settle();
        assert.equal(fx.dialog().querySelector('.document-reader-body').children[0]
            .querySelector('.document-reader-image'), images[1]);
        fx.reader.close();
        fx.reader.open(imageFile('data:image/heic;base64,AAAA'), { owner: tile.node, returnFocus: tile.card });
        images[2].dispatch('error');
        await settle();
        assert.equal(fx.view().status, 'This app cannot show the image. Download it to open it in another app.');
        assert.equal(fx.dialog().querySelector('[data-reader-action="retry"]'), null, 'no Retry where it cannot help');
        assert.equal(fx.dialog().querySelector('[data-reader-action="download"]').hidden, false);
    } finally {
        fx.restore();
    }
});

test('an image that outlasts the bound stops, says so and waits for Retry; close clears the bound', async () => {
    const timers = boundTimers();
    const fx = readerFixture();
    const images = imageCapture(fx.doc);
    try {
        const tile = fx.item('chart.png');
        fx.reader.open(imageFile(ARTIFACT_PNG), { owner: tile.node, returnFocus: tile.card });
        assert.equal(timers.live.size, 1);
        await new Promise((resolve) => setTimeout(resolve, 30));
        await settle();
        assert.equal(fx.view().status,
            `The image did not arrive within ${DOCUMENT_READER_TIMEOUT_MS / 1000} seconds, so loading stopped.Retry`);
        assert.deepEqual([images.length, images[0].getAttribute('src')], [1, null], 'the stopped load is dropped; nothing retries by itself');
        fx.dialog().querySelector('[data-reader-action="retry"]').click();
        assert.deepEqual([images.length, timers.live.size], [2, 1]);
        fx.reader.close();
        assert.equal(timers.live.size, 0, 'closing clears the bound of the pending load');
    } finally {
        fx.restore();
        timers.restore();
    }
});

test('a delivered photo tile previews in the chat; Open stays explicit; the tile closes with the bubble holding it', async () => {
    const fx = mediaFixture();
    const images = imageCapture(fx.doc);
    const outside = [];
    globalThis.window = {
        open: (...args) => outside.push(['window.open', ...args]),
        pywebview: { api: { show_file() {}, open_file_with_default_app: async (url, name) => { outside.push(['bridge', url, name]); return { ok: true, edited: true, path: `/data/${name}` }; } } },
    };
    try {
        const photo = (second, extra = {}) => ({ type: 'photo', role: 'assistant', task_id: 'task-p', mime: 'image/png',
            download_url: `/api/tasks/task-p/artifacts/chat-media-${second}.png`, ts: `2026-10-18T00:00:0${second}Z`, ...extra });
        const bubbles = [photo(1), photo(2, { caption: 'The second chart' })].map((msg) => {
            const bubble = fx.media.buildMediaBubble(msg);
            assert.equal(fx.media.buildGallery('photos', msg, bubble), true);
            return bubble;
        });
        // One task's photos share the first bubble's grid; the second bubble is never inserted.
        assert.deepEqual([fx.feed.children.length, bubbles[1].isConnected], [1, false]);
        const [wrapper] = fx.feed.children;
        const [first, second] = wrapper.querySelectorAll('.chat-gallery-item');
        const tile = second.querySelector('.chat-photo-open');
        assert.equal(tile.querySelector('img.chat-photo').getAttribute('alt'), 'Photo attachment', 'the image names its button');
        tile.click();
        assert.deepEqual(outside, [], 'the tile opens nothing outside the app');
        const reader = fx.reader();
        assert.deepEqual(['.document-reader-title', '.document-reader-meta'].map((selector) => reader.querySelector(selector).textContent),
            ['The second chart', 'PNG']);
        assert.equal(images.at(-1).getAttribute('src'), '/api/tasks/task-p/artifacts/chat-media-2.png', 'the source the tile shows');
        reader.querySelector('[data-reader-action="open"]').click();
        await settle();
        assert.deepEqual(outside, [['bridge', '/api/tasks/task-p/artifacts/chat-media-2.png', 'image.png']], "the reader's Open goes out on purpose");
        assert.equal(reader.querySelector('.toast-action')?.textContent, 'Show file', 'its notice stands in the reader with the way to the copy');
        fx.media.release(bubbles[1]);
        assert.ok(fx.reader(), 'the emptied bubble that never reached the feed owns nothing');
        fx.media.release(wrapper);
        assert.equal(fx.reader(), null, 'evicting the bubble that now holds the tile closes its preview');
        images.at(-1).dispatch('load');
        await settle();
        tile.click();
        assert.equal(fx.reader(), null, 'a late load and a released tile open nothing');
        // The ••• menu keeps Open in new tab for a fresh photo, an inline one through window.open.
        const inline = fx.media.buildMediaBubble({ type: 'photo', role: 'assistant', mime: 'image/png', image_base64: 'AAAA' });
        fx.feed.append(inline);
        inline.querySelector('[data-photo-action="open"]').click();
        assert.deepEqual(outside.at(-1), ['window.open', 'data:image/png;base64,AAAA', '_blank', 'noopener']);
        inline.querySelector('.chat-photo-open').click();
        const open = fx.reader().querySelector('[data-reader-action="open"]');
        assert.equal(open.hidden, false, "an inline photo keeps the menu's explicit Open");
        open.click();
        await settle();
        assert.deepEqual(outside.at(-1), ['window.open', 'data:image/png;base64,AAAA', '_blank', 'noopener'], 'the same Open as its menu');
        assert.equal(first.isConnected, true);
    } finally {
        fx.restore();
    }
});

// A tiny photo's always-present ••• covers its centre, so its menu names View too: the tile's own
// opener, never a second viewer. The reader keeps the menu's explicit Copy and Open, and an inline
// photo's Open is the menu's window.open of its own bytes.
test("a photo's ••• menu views it in the same reader, focus back on •••; the reader keeps the menu's Copy and Open", async () => {
    const fx = mediaFixture();
    const images = imageCapture(fx.doc);
    const outside = [];
    const writes = [];
    const prior = { item: globalThis.ClipboardItem, navigator: Object.getOwnPropertyDescriptor(globalThis, 'navigator'),
        timeout: globalThis.setTimeout };
    globalThis.window = { open: (...args) => outside.push(args) };
    fx.doc.getElementById = () => null;
    Object.defineProperty(globalThis, 'navigator', { configurable: true,
        value: { clipboard: { write: async (items) => { writes.push(...items); } } } });
    globalThis.ClipboardItem = class { constructor(values) { this.values = values; } };
    // A toast's own dismissal timer does not keep the test alive.
    globalThis.setTimeout = (handler, delay, ...rest) => {
        const timer = prior.timeout(handler, delay, ...rest);
        if (delay >= 1000) timer.unref?.();
        return timer;
    };
    try {
        const bubble = fx.media.buildMediaBubble({ type: 'photo', role: 'assistant', mime: 'image/png', image_base64: 'aGVsbG8=' });
        fx.feed.append(bubble);
        assert.deepEqual(bubble.querySelectorAll('[data-photo-action]').map((node) => [node.dataset.photoAction, node.textContent]),
            [['view', 'View'], ['open', 'Open in new tab'], ['download', 'Download'], ['copy', 'Copy to clipboard']]);
        const trigger = bubble.querySelector('summary');
        const returned = [];
        trigger.focus = (options) => { returned.push(options); fx.doc.activeElement = trigger; };
        bubble.querySelector('[data-photo-action="view"]').dispatch('click', { detail: 1 });
        assert.deepEqual(outside, [], 'View opens nothing outside the app');
        assert.deepEqual(['.document-reader-title', '.document-reader-meta'].map((selector) => fx.reader().querySelector(selector).textContent),
            ['image.png', 'PNG']);
        assert.equal(images.at(-1).getAttribute('src'), 'data:image/png;base64,aGVsbG8=', 'the very source the tile shows');
        assert.equal(fx.reader().querySelector('.document-reader-body').classList.contains('is-quiet-focus'), true, 'opened by a pointer');
        fx.reader().dispatch('keydown', { key: 'Escape' });
        assert.equal(fx.reader(), null);
        assert.equal(fx.doc.activeElement, trigger, 'focus is back on the ••• that opened it');
        assert.deepEqual(returned.at(-1), { preventScroll: true }, 'the chat keeps its place');

        bubble.querySelector('.chat-photo-open').click();
        const actions = [...fx.reader().querySelectorAll('[data-reader-action]')].filter((node) => !node.hidden)
            .map((node) => node.dataset.readerAction);
        assert.deepEqual(actions, ['copy', 'open', 'download', 'close']);
        fx.reader().querySelector('[data-reader-action="copy"]').click();
        await settle();
        assert.equal(writes.length, 1, "the reader's Copy is the menu's");
        assert.equal(await writes[0].values['image/png'].text(), 'hello');
        bubble.querySelector('[data-photo-action="copy"]').click();
        await settle();
        assert.equal(writes.length, 2);
        fx.reader().querySelector('[data-reader-action="open"]').click();
        await settle();
        assert.deepEqual(outside, [['data:image/png;base64,aGVsbG8=', '_blank', 'noopener']], "the menu's Open of its own bytes");
        assert.ok(fx.reader(), 'an explicit action leaves the reader open');
        // A document has no Copy: its card's actions only.
        fx.media.closeTransient();
        const card = fx.media.buildDocumentBubble(fx.delivered('notes.txt', 1));
        fx.feed.append(card);
        card.querySelector('.chat-file-card').click();
        assert.equal(fx.reader().querySelector('[data-reader-action="copy"]').hidden, true);
    } finally {
        fx.restore();
        globalThis.ClipboardItem = prior.item;
        Object.defineProperty(globalThis, 'navigator', prior.navigator);
        globalThis.setTimeout = prior.timeout;
    }
});

test("an owner's uploaded image previews from its upload route and its preview closes when the tile becomes a card", async () => {
    const fx = mediaFixture();
    const images = imageCapture(fx.doc);
    try {
        const bubble = fx.doc.createElement('div');
        bubble.innerHTML = '<div class="sender">You</div><div class="message">Look</div>';
        fx.feed.append(bubble);
        const view = uploadView('shot.png', 'image');
        assert.equal(fx.media.mountAttachments(bubble, [view], 'Look'), true);
        bubble.querySelector('.chat-photo-open').click();
        assert.deepEqual(['.document-reader-title', '.document-reader-meta'].map((selector) => fx.reader().querySelector(selector).textContent),
            ['shot.png', 'PNG · 2.0 KB']);
        assert.equal(images.at(-1).getAttribute('src'), view.url);
        images.at(-1).dispatch('load');
        await settle();
        assert.equal(fx.reader().querySelector('.document-reader-body').children[0]
            .querySelector('.document-reader-image'), images.at(-1));
        // The tile's own thumbnail then fails: the HEAD says the file is there, so it becomes an honest card.
        globalThis.fetch = async (_url, init) => ({ ok: true, status: 200, method: init?.method });
        bubble.querySelector('img.chat-photo').dispatch('error');
        await settle();
        assert.equal(fx.reader(), null, 'the tile became a card, and its preview went with it');
        assert.equal(bubble.querySelector('.chat-photo-open'), null);
        assert.match(bubble.querySelector('.chat-file-meta').textContent, /Preview unavailable/);
    } finally {
        fx.restore();
    }
});

test('a delivered raster card and a question image preview; SVG and a current-path image keep the file dialog', () => {
    const fx = mediaFixture();
    const images = imageCapture(fx.doc);
    try {
        const card = (msg) => {
            const bubble = fx.media.buildDocumentBubble(msg);
            fx.feed.append(bubble);
            return bubble.querySelector('.chat-file-card');
        };
        const dialog = () => fx.doc.body.querySelector('.chat-file-dialog');
        const svg = card({ ...fx.delivered('vector.svg', 1, 'task-s'), mime: 'image/svg+xml' });
        svg.click();
        assert.deepEqual([dialog().open, fx.reader()], [true, null], 'SVG keeps Open/Download');
        const png = card({ ...fx.delivered('chart.png', 2, 'task-i'), mime: 'image/png' });
        assert.equal(png.querySelector('.chat-file-more').textContent, 'View');
        png.click();
        assert.equal(dialog().open, false, 'one transient at a time');
        assert.equal(fx.reader().querySelector('.document-reader-title').textContent, 'chart.png');
        assert.deepEqual([images.at(-1).getAttribute('src'), fx.held.pending.length], ['/api/tasks/task-i/artifacts/chart.png', 0]);
        fx.media.closeTransient();
        const current = card({ ...fx.delivered('shot.png', 3, 'task-c'), mime: 'image/png', download_url: '/api/files/download?path=shot.png' });
        assert.notEqual(current.querySelector('.chat-file-more').textContent, 'View');
        current.click();
        assert.deepEqual([dialog().open, fx.reader()], [true, null], 'a current file path is not the delivered copy');
        fx.media.closeTransient();
        // A question's image material is the same card (result_files.syncQuestionMaterials).
        const question = fx.doc.createElement('div');
        fx.feed.append(question);
        syncQuestionMaterials(question, [{ task_id: 'task-q', name: 'comparison.png', sha256: 'x' }], fx.media.buildDocumentBubble);
        question.querySelector('.chat-file-card').click();
        assert.deepEqual([fx.reader().querySelector('.document-reader-title').textContent, images.at(-1).getAttribute('src')],
            ['comparison.png', '/api/tasks/task-q/artifacts/comparison.png']);
        fx.media.release(question);
        assert.equal(fx.reader(), null, 'the question that holds the material takes its preview along');
        // The host's label is display text: a projected name byte reads as a literal backslash and `udcff` and shows as
        // stored, while the retained name stays the only address.
        const projected = fx.doc.createElement('div');
        fx.feed.append(projected);
        syncQuestionMaterials(projected, [{ task_id: 'task-q', name: 'material-0.png', label: String.raw`fixture-\udcff.png`, sha256: 'x' }],
            fx.media.buildDocumentBubble);
        projected.querySelector('.chat-file-card').click();
        assert.deepEqual([fx.reader().querySelector('.document-reader-title').textContent, images.at(-1).getAttribute('src')],
            [String.raw`fixture-\udcff.png`, '/api/tasks/task-q/artifacts/material-0.png']);
        fx.media.release(projected);
        // A normal label with a different extension than the retained copy: the copy's extension
        // selects the reader (Markdown here, a read it offers), the label shows in its place, and
        // the read stays on the copy's canonical address — unawaited, like the ordinary card.
        const typed = fx.doc.createElement('div');
        fx.feed.append(typed);
        syncQuestionMaterials(typed, [{ task_id: 'task-q', name: 'material-0.md', label: 'Design.txt', sha256: 'x' }],
            fx.media.buildDocumentBubble);
        const typedCard = typed.querySelector('.chat-file-card');
        assert.equal(typedCard.querySelector('.chat-file-more').textContent, 'Read');
        assert.equal(typedCard.querySelector('.chat-file-name').textContent, 'Design.txt');
        typedCard.click();
        assert.equal(fx.reader().querySelector('.document-reader-title').textContent, 'Design.txt');
        assert.equal(fx.held.pending.at(-1).url, '/api/tasks/task-q/artifacts/material-0.md');
        fx.media.release(typed);
    } finally {
        fx.restore();
    }
});
