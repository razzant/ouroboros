// Plain-text render contract for system rows without markdown:true (owner bug
// report 2026-08-31): a Project lifecycle card must render as escaped plain
// dashboard text — no markdown parsing, no enhancement (Mermaid/Chart/KaTeX
// live only behind enhanceChatMarkdown) — identically live and after reload,
// while assistant rows and markdown:true system rows keep the rich path and
// skill_review keeps its dedicated renderer.
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';

import { createChatInstance } from '../modules/chat.js';
import { bubbleWords } from '../modules/chat_text_bubble.js';
import { fluentIcon } from '../modules/page_icons.js';
import { applyPayload, flushMisses, setMissTransport } from '../modules/i18n.js';
import { PREVIEW_SCOPE, TextStub, installDom as installHistoryDom } from './chat_dom_fixture.js';

// Source pins below match across line breaks; normalize CRLF so a Windows
// checkout (core.autocrlf) reads the same bytes the regexes were written for.
// A text row's bubble is drawn by chat_text_bubble.js (chat.js keeps its identity and place).
const bubbleSource = readFileSync(new URL('../modules/chat_text_bubble.js', import.meta.url), 'utf8')
    .replace(/\r\n?/g, '\n');
const styleSource = readFileSync(new URL('../style.css', import.meta.url), 'utf8')
    .replace(/\r\n?/g, '\n');

// --- DOM harness (same stub family as chat_instance_dom.test.js) ---

class ClassList {
    constructor(node) { this.node = node; this.names = new Set(); }
    add(...names) { names.forEach((name) => this.names.add(name)); this.sync(); }
    remove(...names) { names.forEach((name) => this.names.delete(name)); this.sync(); }
    contains(name) { return this.names.has(name); }
    toggle(name, force) {
        const enabled = force === undefined ? !this.names.has(name) : Boolean(force);
        if (enabled) this.names.add(name); else this.names.delete(name);
        this.sync();
        return enabled;
    }
    sync() { this.node._className = [...this.names].join(' '); }
    from(value) { this.names = new Set(String(value || '').split(/\s+/).filter(Boolean)); this.sync(); }
}

class ElementStub {
    constructor(tag = 'div', doc = null) {
        this.tagName = tag.toUpperCase();
        this.ownerDocument = doc;
        this.dataset = {};
        this.style = { setProperty() {} };
        this.attributes = new Map();
        this.children = [];
        this.listeners = new Map();
        this.classList = new ClassList(this);
        this._className = '';
        this._innerHTML = '';
        this._textContent = '';
        this.value = '';
        this.hidden = false;
        this.disabled = false;
        this.isConnected = true;
        this.offsetParent = {};
        this.offsetHeight = 0;
        this.scrollTop = 0;
        this.scrollHeight = 0;
        this.clientHeight = 400;
    }
    set className(value) { this.classList.from(value); }
    get className() { return this._className; }
    set textContent(value) {
        this._textContent = String(value ?? '');
        this._innerHTML = this._textContent
            .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
    }
    get textContent() { return this._textContent + this.children.filter((child) => child.nodeType === 3).map((child) => child.data).join(''); }
    set innerHTML(value) {
        this._innerHTML = String(value || '');
        if (!this.ownerDocument) return;
        this.children = [];
        for (const match of this._innerHTML.matchAll(/<([a-z0-9-]+)([^>]*)>/gi)) {
            const node = new ElementStub(match[1], this.ownerDocument);
            const attrs = match[2];
            const idMatch = attrs.match(/\sid="([^"]+)"/i);
            if (idMatch) node.id = idMatch[1];
            const classMatch = match[0].match(/\sclass="([^"]*)"/i);
            if (classMatch) node.className = classMatch[1];
            for (const data of attrs.matchAll(/\sdata-([a-z0-9-]+)(?:="([^"]*)")?/gi)) {
                const key = data[1].replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
                node.dataset[key] = data[2] ?? '';
            }
            node.parentNode = this;
            node.parentElement = this;
            this.children.push(node);
            if (node.id) this.ownerDocument.byId.set(node.id, node);
        }
    }
    get innerHTML() { return this._innerHTML; }
    addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
    }
    removeEventListener() {}
    setAttribute(name, value) { this.attributes.set(name, String(value)); }
    getAttribute(name) { return this.attributes.get(name) || ''; }
    removeAttribute(name) { this.attributes.delete(name); }
    hasAttribute(name) { return this.attributes.has(name); }
    toggleAttribute(name, force = !this.hasAttribute(name)) {
        if (!force) this.removeAttribute(name);
        else if (!this.hasAttribute(name)) this.setAttribute(name, '');
        return Boolean(force);
    }
    appendChild(node) { return this.insertBefore(node, null); }
    append(...nodes) { nodes.forEach((node) => this.appendChild(node)); }
    prepend(...nodes) { const before = this.children[0] || null; nodes.forEach((node) => this.insertBefore(node, before)); }
    after(node) {
        const parent = this.parentNode;
        if (parent) parent.insertBefore(node, parent.children[parent.children.indexOf(this) + 1] || null);
    }
    insertAdjacentElement(position, node) {
        switch (position.toLowerCase()) {
        case 'beforebegin': return this.parentNode?.insertBefore(node, this) || null;
        case 'afterbegin': return this.insertBefore(node, this.children[0] || null);
        case 'beforeend': return this.appendChild(node);
        case 'afterend':
            if (!this.parentNode) return null;
            this.after(node);
            return node;
        default: throw new Error(`Unsupported insertion position: ${position}`);
        }
    }
    insertBefore(node, before) {
        if (node?.isDocumentFragment) {
            for (const child of [...node.children]) this.insertBefore(child, before);
            return node;
        }
        node.parentNode?.removeChild?.(node);
        const index = before ? this.children.indexOf(before) : -1;
        if (index >= 0) this.children.splice(index, 0, node); else this.children.push(node);
        node.parentNode = this;
        node.parentElement = this;
        node.isConnected = true;
        this.scrollHeight = this.children.length * 20;
        return node;
    }
    removeChild(node) {
        const index = this.children.indexOf(node);
        if (index >= 0) this.children.splice(index, 1);
        node.parentNode = null;
        node.parentElement = null;
    }
    remove() { this.parentNode?.removeChild?.(this); this.isConnected = false; }
    get firstElementChild() { return this.children.find((child) => child.nodeType !== 3) || null; }
    get firstChild() { return this.children[0] || null; }
    get lastChild() { return this.children.at(-1) || null; }
    replaceChildren(...nodes) { this.children = []; nodes.forEach((node) => this.appendChild(node)); }
    contains(node) {
        if (node === this) return true;
        return this.children.some((child) => child.contains(node));
    }
    querySelector(selector) {
        const id = selector.match(/^\[id="([^"]+)"\]$/)?.[1];
        if (id) return this.ownerDocument?.byId.get(id) || null;
        const data = selector.match(/^\[data-([a-z0-9-]+)\]$/i)?.[1];
        if (data) {
            const key = data.replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
            return this.children.find((child) => Object.hasOwn(child.dataset, key)) || null;
        }
        if (selector === '.typing-bubble') return this.children.find((child) => child.classList.contains('typing-bubble')) || null;
        if (selector.startsWith('.')) {
            const className = selector.slice(1).split(/[ :>\[]/)[0];
            return this.children.find((child) => child.classList.contains(className)) || null;
        }
        return null;
    }
    querySelectorAll(selector) {
        if (selector === '[id]') return this.children.filter((child) => child.id);
        const data = selector.match(/^\[data-([a-z0-9-]+)\]$/i)?.[1];
        if (data) {
            const key = data.replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
            return this.children.filter((child) => Object.hasOwn(child.dataset, key));
        }
        if (selector.startsWith('.')) {
            const className = selector.slice(1).split(/[ :>\[]/)[0];
            return this.children.filter((child) => child.classList.contains(className));
        }
        return [];
    }
    closest(selector) {
        if (selector === '.page.active' && this.classList.contains('page') && this.classList.contains('active')) return this;
        return this.parentElement?.closest?.(selector) || null;
    }
    getBoundingClientRect() { return { top: 0, bottom: 20, left: 0, right: 100, width: 100, height: 20 }; }
    getClientRects() { return [this.getBoundingClientRect()]; }
    focus() { if (this.ownerDocument) this.ownerDocument.activeElement = this; }
    click() {}
}

function installDom(fetchImpl = async () => ({ ok: true, json: async () => ({ active_direct_turns: [] }) })) {
    const prior = {
        document: globalThis.document, window: globalThis.window,
        sessionStorage: globalThis.sessionStorage, fetch: globalThis.fetch,
        WebSocket: globalThis.WebSocket,
        ResizeObserver: globalThis.ResizeObserver,
        requestAnimationFrame: globalThis.requestAnimationFrame,
        getComputedStyle: globalThis.getComputedStyle,
    };
    const document = {
        byId: new Map(), hidden: false, activeElement: null,
        createElement(tag) { return new ElementStub(tag, document); },
        createTextNode(data) { return new TextStub(data); },
        createDocumentFragment() {
            const fragment = new ElementStub('#document-fragment', document);
            fragment.isDocumentFragment = true;
            return fragment;
        },
        getElementById(id) { return document.byId.get(id) || null; },
        addEventListener() {}, removeEventListener() {},
    };
    const mount = new ElementStub('div', document);
    document.byId.set('content', mount);
    // The page's notices (toast.js) land in the body, as a failed history read's does.
    document.body = new ElementStub('body', document);
    const storage = new Map();
    globalThis.getComputedStyle = () => ({ lineHeight: '24px', height: '168px', getPropertyValue: () => '7' });
    globalThis.document = document;
    globalThis.window = {
        document, location: { href: 'http://local/' }, history: { replaceState() {} },
        addEventListener() {}, removeEventListener() {}, dispatchEvent() {},
        getSelection: () => null, innerHeight: 800, CSS: { escape: (value) => value },
    };
    globalThis.sessionStorage = {
        getItem: (key) => storage.get(key) || null,
        setItem: (key, value) => storage.set(key, String(value)),
        removeItem: (key) => storage.delete(key),
    };
    globalThis.fetch = fetchImpl;
    globalThis.WebSocket = { OPEN: 1 };
    globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
    globalThis.requestAnimationFrame = (fn) => { fn(); return 1; };
    return { prior, mount };
}

function restoreDom(prior) {
    Object.assign(globalThis, prior);
}

function makeInstance(mount, options = {}) {
    const handlers = new Map();
    const ws = {
        on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
        isConnected: () => true,
        send() {},
    };
    let generation = 0;
    const stateSnapshots = {
        begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
        isCurrent: () => true,
        apply() {},
    };
    const instance = createChatInstance({
        ws,
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {},
        stateSnapshots,
        chatId: 2,
        idPrefix: 'chat',
        mountEl: mount,
        asPanel: true,
        ...options,
    });
    return { instance, handlers };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

function findBubble(role) {
    const messages = globalThis.document.byId.get('chat-messages');
    return messages.children.find((node) => node.classList.contains('chat-bubble')
        && node.classList.contains(role) && !node.classList.contains('typing-bubble'));
}

const PLAIN_ROW = {
    chat_id: 2,
    role: 'system',
    system_type: 'project_completion_summary',
    markdown: false,
    content: 'Launch › Ship · Done with warnings\nThe reviewers did not reach a verdict on this answer.',
    project_id: 'launch',
    project_name: 'Launch',
    ts: '2026-08-31T00:00:00Z',
};

// The stub DOM does not aggregate descendant text, so a reference is read by its own parts; the arrow is a glyph.
const referenceShape = (node) => ({
    intent: node?.dataset?.intent,
    pill: Boolean(node?.classList?.contains('chat-quiz-project')),
    parts: (node?.children || []).map((child) => child.textContent),
    arrow: node?.children?.[2]?.innerHTML === fluentIcon('arrow-up-right', 14, 'regular'),
    spoken: node?.getAttribute?.('aria-label'),
});
const LAUNCH_REFERENCE = { intent: 'open-project', pill: true, parts: ['', 'Launch', ''], arrow: true, spoken: 'Open project Launch' };

for (const systemType of ['project_handoff', 'project_started']) {
    for (const missing of ['task_id', 'project_id']) {
        test(`an incomplete ${systemType} without ${missing} keeps plain text and Copy`, () => {
            const { prior, mount } = installHistoryDom();
            let instance;
            try {
                const made = makeInstance(mount, { chatId: 1, asPanel: false });
                instance = made.instance;
                const row = { chat_id: 1, role: 'system', system_type: systemType,
                    task_id: 'legacy-task', project_id: 'launch', project_name: 'Launch',
                    content: 'Retained entry **as written**', ts: '2026-10-08T13:58:00Z' };
                delete row[missing];
                made.handlers.get('chat')(row);
                const bubble = findBubble('system');
                assert.ok(bubble);
                assert.equal(bubble.classList.contains('project-handoff'), false);
                assert.match(bubble.innerHTML, /Retained entry \*\*as written\*\*/);
                const copy = bubble.querySelector('.chat-message-copy');
                assert.ok(copy, 'declining compact rendering does not remove plain-message Copy');
                assert.equal(copy.listeners.get('click').length, 1);
            } finally {
                instance?.destroy();
                restoreDom(prior);
            }
        });
    }
}

test('plain project row renders escaped text with the Project reference and no markdown machinery', async () => {
    const { prior, mount } = installDom();
    let instance;
    try {
        const made = makeInstance(mount);
        instance = made.instance;
        made.handlers.get('chat')(PLAIN_ROW);
        const bubble = findBubble('system');
        assert.ok(bubble, 'the plain system row rendered a bubble');
        // Escaped plain text: the raw newline survives (pre-wrap), so the row
        // did NOT pass through the markdown renderer (whose no-parser fallback
        // rewrites \n to <br>) and produced no heading elements.
        assert.match(bubble.innerHTML, /Launch › Ship · Done with warnings\nThe reviewers did not reach a verdict on this answer\./);
        assert.doesNotMatch(bubble.innerHTML, /<br>|<h1|<h2|md-h1|md-h2/);
        // Bug report #9: no enhancement pass — Mermaid/Chart/KaTeX/code-copy
        // only ever activate behind enhanceChatMarkdown's enhanced stamp.
        assert.equal(bubble.getAttribute('data-chat-markdown-enhanced'), '');
        // The host action is beside prose, so Markdown margins cannot erase its gap.
        const message = bubble.querySelector('.message');
        const actions = bubble.children.find((node) => node.classList.contains('system-message-actions'));
        assert.equal(message.contains(actions), false);
        // Right after the prose: the row's one time line is its own time, not a note between (owner 17.10, Q7 A).
        assert.equal(bubble.children.indexOf(actions), bubble.children.indexOf(message) + 1);
        assert.ok(actions, 'system-message-actions container present');
        // The row points at its Project with the one reference, never a button of its own.
        assert.deepEqual(referenceShape(actions.children[0]), LAUNCH_REFERENCE);
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

// Project completion mirror (docs/DESIGN.md): a Project root that ended with
// Ouroboros's own final answer reaches Main as an ORDINARY Ouroboros message —
// the answer through the chat markdown path, folded by CSS, with the Project
// chip under it. The wire row is still role="system"; the typed key decides.
const MIRROR_ROW = {
    ...PLAIN_ROW,
    completion_answer: '**Done: PR #7 merged.**\n\nSecond paragraph.',
};

test('a nonclean final keeps one factual limitation, Project reference, and one logical delivery across retries', () => {
    const { prior, mount } = installDom();
    let instance;
    try {
        const made = makeInstance(mount);
        instance = made.instance;
        const row = { ...MIRROR_ROW, task_id: 'partial-task', delivery_id: 'completion:partial-task',
            completion_reason: 'Partial result · Windows validation was not completed.' };
        made.handlers.get('chat')(row);
        made.handlers.get('chat')({ ...row, ts: '2026-09-01T00:00:00Z' });
        const messages = document.byId.get('chat-messages');
        const finals = messages.children.filter(node => node.dataset.deliveryId === row.delivery_id);
        assert.equal(finals.length, 1, 'physical retry timestamps do not create another outcome');
        const final = finals[0];
        assert.equal(final.dataset.ts, String(Date.parse(row.ts)), 'the outcome keeps its original time');
        const limitation = final.querySelector('.project-answer-limitation');
        assert.equal(limitation.textContent, row.completion_reason);
        assert.equal(limitation.title, row.completion_reason);
        const actions = final.querySelector('.system-message-actions');
        assert.equal(actions.children.length, 1);
        assert.equal(actions.children[0].dataset.intent, 'open-project');
        assert.match(final.innerHTML, /Done: PR #7 merged/);
        made.handlers.get('chat')({ ...PLAIN_ROW, task_id: 'stopped-task', completion_reason: 'Stopped.' });
        assert.equal(findBubble('system').querySelector('.project-answer-limitation'), null,
            'the System fallback already carries its outcome and adds no duplicate limitation');
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('a completion row carrying the answer renders as an ordinary Ouroboros message with the Project chip', async () => {
    const { prior, mount } = installDom();
    let instance;
    try {
        const made = makeInstance(mount);
        instance = made.instance;
        made.handlers.get('chat')(MIRROR_ROW);
        assert.equal(findBubble('system'), undefined, 'no yellow System bubble for an answered ending');
        const bubble = findBubble('assistant');
        assert.ok(bubble, 'the answer is an assistant bubble');
        assert.ok(bubble.classList.contains('project-answer'));
        assert.equal(bubble.dataset.systemType, 'project_completion_summary');
        assert.match(bubble.innerHTML, /<div class="sender">Ouroboros<\/div>/);
        // His words, through the markdown path — and none of the host's pointer text.
        assert.match(bubble.innerHTML, /Done: PR #7 merged\./);
        assert.doesNotMatch(bubble.innerHTML, /Done with warnings|did not reach a verdict/);
        const message = bubble.querySelector('.message');
        const actions = bubble.children.find((node) => node.classList.contains('system-message-actions'));
        assert.equal(bubble.children.indexOf(actions), bubble.children.indexOf(message) + 1);
        // The SAME reference the System row carries: the voice of a row never chooses how the
        // UI points at its Project. The mirror has no second route into the result.
        assert.equal(actions.children.length, 1);
        const chip = actions.children[0];
        assert.deepEqual(referenceShape(chip), LAUNCH_REFERENCE);
        // The stub DOM has no event loop: run the chip's own click listener and
        // capture what it hands to the window.
        let opened = null;
        const priorDispatch = globalThis.window.dispatchEvent;
        const priorCustomEvent = globalThis.CustomEvent;
        globalThis.CustomEvent = class { constructor(type, init) { this.type = type; this.detail = init?.detail; } };
        globalThis.window.dispatchEvent = (event) => { opened = { type: event.type, detail: event.detail }; };
        try {
            [].concat(chip.listeners.get('click') || []).forEach((fn) => fn({}));
        } finally {
            globalThis.window.dispatchEvent = priorDispatch;
            globalThis.CustomEvent = priorCustomEvent;
        }
        assert.deepEqual(opened, {
            type: 'ouro:open-project', detail: { project: { id: 'launch', name: 'Launch' }, task_id: '', quiz_id: '', pointer: false },
        });
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

test('the mirrored answer replays from history exactly as it arrived live', async () => {
    // The dominant path: Main hydrates from /api/chat/history, where the row is still
    // role="system" and carries the typed key.
    let liveHtml = '';
    {
        const { prior, mount } = installDom();
        let instance;
        try {
            const made = makeInstance(mount);
            instance = made.instance;
            made.handlers.get('chat')(MIRROR_ROW);
            liveHtml = findBubble('assistant').innerHTML;
        } finally {
            instance?.destroy();
            restoreDom(prior);
        }
    }
    const historyRow = {
        text: MIRROR_ROW.content, role: 'system', ts: MIRROR_ROW.ts, is_progress: false,
        system_type: MIRROR_ROW.system_type, markdown: false,
        project_id: MIRROR_ROW.project_id, project_name: MIRROR_ROW.project_name,
        completion_answer: MIRROR_ROW.completion_answer,
    };
    const { prior, mount } = installDom(async (url) => {
        if (String(url).startsWith('/api/chat/history')) {
            return { ok: true, json: async () => ({ messages: [historyRow] }) };
        }
        return { ok: true, json: async () => ({ active_direct_turns: [] }) };
    });
    let instance;
    try {
        ({ instance } = makeInstance(mount));
        await settle();
        await settle();
        assert.equal(findBubble('system'), undefined, 'history never falls back to the pointer when the key is present');
        const bubble = findBubble('assistant');
        assert.ok(bubble, 'history replay rendered the mirrored answer');
        assert.ok(bubble.classList.contains('project-answer'));
        assert.equal(bubble.innerHTML, liveHtml, 'live DOM and reload DOM are byte-identical for the mirror');
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

test('the fold is CSS over the complete answer: clamp always, the shared fade only when clipped, tokens only', () => {
    const block = styleSource.slice(styleSource.indexOf('"Project completion mirror"'));
    const rules = block.slice(0, block.indexOf('A block that exists only for open attention'));
    assert.match(rules, /\.chat-bubble\.project-answer > \.message \{ max-height: var\(--project-answer-fold\); overflow: hidden; \}/);
    // The fade is the shared clipped fold (ui.css [data-fold-clipped]), two lines deep; no local mask of its own.
    assert.match(rules, /\.chat-bubble\.project-answer > \.message\[data-fold-clipped\] \{ --scroll-fade-edge: calc\(var\(--project-answer-line\) \* 2\); \}/);
    assert.doesNotMatch(rules, /mask-image|--project-answer-tail|--project-answer-compensation/);
    // The Project is the route to the complete answer; the mirror never expands in place.
    assert.doesNotMatch(rules, /\.project-answer\.is-expanded/);
    assert.doesNotMatch(rules, /user-select|font-size: \d|#[0-9a-fA-F]{3,6}\b/);
    // The text bubble stays a caller: the decoration lives in its own module.
    assert.match(bubbleSource, /decorateProjectRow\(bubble, \{ \.\.\.meta, \.\.\.opts, role,/);
});

test('plain system row renders identically live and after history reload', async () => {
    // Live pass.
    let liveHtml = '';
    {
        const { prior, mount } = installDom();
        let instance;
        try {
            const made = makeInstance(mount);
            instance = made.instance;
            made.handlers.get('chat')(PLAIN_ROW);
            liveHtml = findBubble('system').innerHTML;
        } finally {
            instance?.destroy();
            restoreDom(prior);
        }
    }
    // Reload pass: the same row replayed from /api/chat/history.
    const historyRow = {
        text: PLAIN_ROW.content,
        role: 'system',
        ts: PLAIN_ROW.ts,
        is_progress: false,
        system_type: PLAIN_ROW.system_type,
        markdown: false,
        project_id: PLAIN_ROW.project_id,
        project_name: PLAIN_ROW.project_name,
    };
    const { prior, mount } = installDom(async (url) => {
        if (String(url).startsWith('/api/chat/history')) {
            return { ok: true, json: async () => ({ messages: [historyRow] }) };
        }
        return { ok: true, json: async () => ({ active_direct_turns: [] }) };
    });
    let instance;
    try {
        ({ instance } = makeInstance(mount));
        await settle();
        await settle();
        const bubble = findBubble('system');
        assert.ok(bubble, 'history replay rendered the plain system row');
        assert.equal(bubble.innerHTML, liveHtml,
            'live DOM and reload DOM are byte-identical for the plain row');
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

test('assistant rows and markdown:true system rows keep the rich markdown path', async () => {
    const { prior, mount } = installDom();
    let instance;
    try {
        const made = makeInstance(mount);
        instance = made.instance;
        const handlers = made.handlers;
        handlers.get('chat')({
            chat_id: 2, role: 'assistant', markdown: true,
            content: 'Assistant line one\nline two',
            ts: '2026-08-31T00:00:01Z',
        });
        const assistant = findBubble('assistant');
        // The markdown renderer ran (no-parser fallback rewrites \n to <br>)
        // and the enhancement pass stamped the bubble.
        assert.match(assistant.innerHTML, /Assistant line one<br>line two/);
        assert.equal(assistant.getAttribute('data-chat-markdown-enhanced'), 'true');

        // Bug report #7: a system row that DOES carry markdown:true (e.g. a
        // markdown terminal_incident projection) still renders rich.
        handlers.get('chat')({
            chat_id: 2, role: 'system', system_type: 'terminal_incident',
            markdown: true, content: 'Incident line one\nline two',
            ts: '2026-08-31T00:00:02Z',
        });
        const incident = findBubble('system');
        assert.match(incident.innerHTML, /Incident line one<br>line two/);
        assert.equal(incident.getAttribute('data-chat-markdown-enhanced'), 'true');
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

test('system row without a markdown flag renders plain (cancel_receipt class)', async () => {
    const { prior, mount } = installDom();
    let instance;
    try {
        const made = makeInstance(mount);
        instance = made.instance;
        // Owner D14: the salvage text arrives VERBATIM (markers preserved) and
        // renders as escaped plain text — literal markers, no elements.
        made.handlers.get('chat')({
            chat_id: 2, role: 'system', system_type: 'cancel_receipt',
            content: 'Task cancelled. Preserved below.\n## Heading **bold** `code`',
            ts: '2026-08-31T00:00:03Z',
        });
        const bubble = findBubble('system');
        assert.match(bubble.innerHTML, /Task cancelled\. Preserved below\.\n## Heading \*\*bold\*\* `code`/);
        assert.doesNotMatch(bubble.innerHTML, /<br>|<h2|md-h2|<strong/);
        assert.equal(bubble.getAttribute('data-chat-markdown-enhanced'), '');
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

// Host-refusal placement: an owner-initiated refusal is ONE typed
// system row bound to the target task's id, with plain `<title> · <cause>`
// text — `task_not_started` for a confirmed refusal («Not started: …») and
// `task_start_unconfirmed` when the host cannot tell («Not confirmed: …»).
// A typed keyed row is neither a terminal fact nor a plain untyped final, so it
// renders as an ordinary plain system bubble and mints/finishes no live card —
// live or on replay. Admission and steering get the same assertions.
const ORIGIN_ADDRESSED_NOTICE_ROWS = [
    {
        chat_id: 2,
        role: 'system',
        system_type: 'task_not_started',
        task_id: 'abc123',
        content: 'Аудит · Not started: the working folder can\'t be used',
        ts: '2026-09-16T00:00:04Z',
    },
    {
        chat_id: 2,
        role: 'system',
        system_type: 'task_start_unconfirmed',
        task_id: 'def456',
        content: 'Аудит · Not confirmed: the task may or may not have started',
        ts: '2026-09-16T00:00:05Z',
    },
    {
        chat_id: 2,
        role: 'system',
        system_type: 'steer_not_delivered',
        task_id: 'ghi789',
        content: 'Аудит · Not delivered: the task is in another chat',
        ts: '2026-09-18T00:00:06Z',
    },
];

function findCard(node, taskId) {
    if (node?.dataset?.taskId === taskId && node.classList?.contains('chat-live-card')) return node;
    for (const child of node?.children || []) {
        const hit = findCard(child, taskId);
        if (hit) return hit;
    }
    return null;
}

function liveCards() {
    const messages = globalThis.document.byId.get('chat-messages');
    return messages.children.filter((node) => node.classList.contains('chat-live-card'));
}

for (const noticeRow of ORIGIN_ADDRESSED_NOTICE_ROWS) {
    test(`${noticeRow.system_type} renders as a plain system bubble and mints no card, live and after reload`, async () => {
        const expectedText = new RegExp(noticeRow.content.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
        let liveHtml = '';
        {
            const { prior, mount } = installDom();
            let instance;
            try {
                const made = makeInstance(mount);
                instance = made.instance;
                made.handlers.get('chat')(noticeRow);
                const bubble = findBubble('system');
                assert.ok(bubble, 'the notice row rendered a system bubble');
                assert.match(bubble.innerHTML, /<div class="sender">System<\/div>/);
                assert.match(bubble.innerHTML, expectedText);
                assert.doesNotMatch(bubble.innerHTML, /<br>|<h1|<h2|md-h1|md-h2|<strong/);
                assert.equal(bubble.getAttribute('data-chat-markdown-enhanced'), '');
                assert.equal(bubble.dataset.taskId, noticeRow.task_id, 'the row keeps its target identity');
                const messages = globalThis.document.byId.get('chat-messages');
                assert.equal(findCard(messages, noticeRow.task_id), null, 'a refusal mints no live card');
                assert.equal(liveCards().length, 0);
                liveHtml = bubble.innerHTML;
            } finally {
                instance?.destroy();
                restoreDom(prior);
            }
        }
        const historyRow = {
            text: noticeRow.content,
            role: 'system',
            ts: noticeRow.ts,
            is_progress: false,
            system_type: noticeRow.system_type,
            task_id: noticeRow.task_id,
            markdown: false,
        };
        const { prior, mount } = installDom(async (url) => {
            if (String(url).startsWith('/api/chat/history')) {
                return { ok: true, json: async () => ({ messages: [historyRow] }) };
            }
            return { ok: true, json: async () => ({ active_direct_turns: [] }) };
        });
        let instance;
        try {
            ({ instance } = makeInstance(mount));
            await settle();
            await settle();
            const bubble = findBubble('system');
            assert.ok(bubble, 'history replay rendered the notice row');
            assert.equal(bubble.innerHTML, liveHtml,
                'live DOM and reload DOM are byte-identical for the notice row');
            const messages = globalThis.document.byId.get('chat-messages');
            assert.equal(findCard(messages, noticeRow.task_id), null,
                'replay does not mint a card for the refusal');
            assert.equal(liveCards().length, 0);
        } finally {
            instance?.destroy();
            restoreDom(prior);
        }
    });
}

test('a refused steer leaves the running target card open', () => {
    const { prior, mount } = installDom();
    let instance;
    try {
        const made = makeInstance(mount);
        instance = made.instance;
        const notice = ORIGIN_ADDRESSED_NOTICE_ROWS.find((row) => row.system_type === 'steer_not_delivered');
        made.handlers.get('chat')({
            chat_id: 2, role: 'assistant', is_progress: true, content: 'Reviewing the change',
            ts: '2026-09-18T00:00:01Z', task_id: notice.task_id, cancelable: true,
        });
        const messages = globalThis.document.byId.get('chat-messages');
        const card = findCard(messages, notice.task_id);
        assert.ok(card, 'the target already has a live card');
        assert.equal(card.dataset.finished, '0');
        made.handlers.get('chat')(notice);
        assert.equal(card.dataset.finished, '0', 'a refused message is no terminal task fact');
        assert.equal(liveCards().length, 1);
        assert.match(findBubble('system').innerHTML, /<div class="sender">System<\/div>/);
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

test('render arm order and enhancement guard are pinned in source', () => {
    // The plain-system arm sits between the dedicated skill_review renderer
    // and the rich arm, whose template carries the content contract.
    const ternary = bubbleSource.slice(
        bubbleSource.indexOf("const rendered = role === 'user'"),
        bubbleSource.indexOf('const timeFmt =', bubbleSource.indexOf("const rendered = role === 'user'")),
    );
    assert.match(ternary, /renderSkillReviewDisclosure\(text, review \|\| null\)/);
    assert.match(ternary, /role === 'system' && markdown !== true\n\s+\? escapeHtml\(painted\)/);
    assert.match(bubbleSource, /: renderChatMarkdown\(painted, \{ rowLinks: true, onPlain: \(\) => \{ unparsed = true; \} \}\);/);
    // `painted` is render-only (host_notice_text.js); Copy keeps the pre-cleanup `shown`. The words are `bubbleWords`'s,
    // which the bubble and the room's search (chat_search_words.js) share.
    const { prior } = installDom();
    try {
        const original = '⚠️ Command ignored: <test>';
        const legacy = bubbleWords(original, 'system', { systemType: 'command_reply' });
        assert.equal(legacy.rendered, 'Command ignored: &lt;test&gt;');
        assert.equal(legacy.shown, original);
    } finally {
        restoreDom(prior);
    }
    // Copy after a language change is exercised at the actual button in test_context_notice_localization_browser.
    // The enhancement pass skips exactly the plain-system case: the bubble says whether its words are rich, and
    // the room enhances only those once mounted.
    assert.match(
        bubbleSource,
        /const rich = role !== 'user' && !skillReview && \(role !== 'system' \|\| markdown === true\);/,
    );
    assert.match(bubbleSource, /const \{ rendered, rich: richMarkdown, shown, skillReview, unparsed, hostRow, noticePhrase \} = bubbleWords\(/);
    assert.match(bubbleSource, /return \{ bubble, rich: richMarkdown \};/);
    const chatSource = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
    assert.match(chatSource, /const \{ bubble, rich \} = drawTextBubble\(/);
    assert.match(chatSource, /if \(rich\) enhanceMountedMarkdown\(bubble\);/);
});

test('chat bubble heading ladder is scoped in style.css', () => {
    // Only a full rich answer (`.message.ui-rich-content`) follows the reading
    // ladder (DESIGN.md §1, §5), sharing its rules with a delivered document in
    // the reader (DESIGN "Document reading"); compact Markdown in a bubble (a Skill Review
    // report) keeps every heading a body-size semibold label; the global md-h1
    // page-size rule stays for non-chat surfaces, and the live-card timeline
    // carries its own inline clamp.
    assert.match(styleSource, /\.chat-bubble \.message \.md-h1,\n\.chat-bubble \.message \.md-h2,\n\.chat-bubble \.message \.md-h3 \{\n\s+font-size: var\(--type-body\);\n\s+font-weight: 600;\n\}/);
    assert.match(styleSource, /\n\.chat-bubble \.message:where\(\.ui-rich-content\) :is\(\.md-h1, \.md-h2\),\n\.document-reader-markdown :is\(\.md-h1, \.md-h2\) \{ font-size: var\(--md-heading-major\); \}\n\.chat-bubble \.message:where\(\.ui-rich-content\) \.md-h3,\n\.document-reader-markdown \.md-h3 \{ font-size: var\(--md-heading-minor\); \}\n/);
    // The timeline label follows its row's size: collapsed rows are meta size,
    // an expanded row is body size (DESIGN.md §5, "summary outranks details").
    // Unambiguous block scan (indent, then a non-space start): the `(\s+[^\n]+\n)*`
    // shape backtracks exponentially when an earlier same-named indented rule
    // (the @container copy of .chat-live-line-title) has no such declaration.
    const decl = (selector, declaration) => new RegExp(`\\n${selector} \\{\\n(?:[ \\t]+\\S[^\\n]*\\n)*?[ \\t]+${declaration}`);
    assert.match(styleSource, decl('\\.chat-live-line-body \\.md-h3', 'display: inline;'));
    assert.match(styleSource, decl('\\.chat-live-line-body \\.md-h3', 'font-size: inherit;'));
    assert.match(styleSource, decl('\\.chat-live-line-title', 'font-size: var\\(--type-meta\\);'));
    assert.match(styleSource, decl('\\.chat-live-line\\[data-expanded="1"\\] \\.chat-live-line-body', 'font-size: var\\(--type-body\\);'));
    assert.match(styleSource, decl('\\.chat-live-activity', 'font-size: var\\(--type-body\\);'));
    // The rich bubble renderer gives h4-h6 the smallest label class, as the compact one demotes them.
    const richSource = readFileSync(new URL('../modules/chat_markdown.js', import.meta.url), 'utf8');
    assert.match(richSource, /querySelectorAll\('h1, h2, h3, h4, h5, h6'\)[\s\S]{0,160}Math\.min\(Number\(heading\.tagName\.slice\(1\)\), 3\)/);
});

for (const unfinished of [false, true]) test(`untyped System replay keeps markdown and ${unfinished ? 'preserves known unfinished work' : 'concludes a legacy card'}`, async () => {
    // The legacy host final has no system_type; a saved nonterminal task fact
    // prevents that shape from falsely settling work. Both retain rich System text.
    const messages = [
        { role: 'assistant', is_progress: true, text: 'Reading the task sources', ts: '2026-09-03T00:00:00Z' },
        { role: 'system', markdown: true, text: 'Host notice line one\nline two', ts: '2026-09-03T00:00:01Z' },
    ].map(row => ({ ...row, chat_id: 2, task_id: 'notice-task', ...(unfinished ? { task_phase: 'unfinished' } : {}) }));
    const { prior, mount } = installHistoryDom(async url => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages, window: { complete: true } } : { active_direct_turns: [] } }));
    let instance;
    try {
        ({ instance } = makeInstance(mount));
        await instance.refreshHistory({ revision: 1 });
        const card = findCard(globalThis.document.byId.get('chat-messages'), 'notice-task');
        assert.ok(card, 'the real replay creates the task card from its recorded progress');
        assert.equal(card.dataset.finished, unfinished ? '0' : '1');
        const bubble = findBubble('system');
        assert.match(bubble.innerHTML, /Host notice line one<br>line two/);
        assert.equal(bubble.getAttribute('data-chat-markdown-enhanced'), 'true');
    } finally {
        instance?.destroy();
        restoreDom(prior);
    }
});

// The one-time legacy-memory notice is a host sentence relayed as written (owner answer 2=A:
// "route it through localization"): a non-English install shows it through the translation
// memory by its exact text. Missing translations fall back to English; only the sender offers new
// templates. Opening a room never offers the dates or counts from old records to the generator.
const LEGACY_NOTICE = '🧠 Memory: what Ouroboros remembered before this update is kept in its previous format — '
    + '3 pieces over 2 periods (2026-08-01 to 2026-09-05). It works as it is and is folded into the new format '
    + 'gradually, part by part. You can ask Ouroboros to keep folding it; it will tell you how much is left.';
const LEGACY_NOTICE_RU = '🧠 Память: то, что Уроборос помнил до обновления, хранится в прежнем формате.';

test('the legacy-memory notice reads in the install language; other plain system rows keep theirs', async () => {
    const sent = [];
    setMissTransport((payload) => { sent.push(payload); return null; });
    const render = (row) => {
        const { prior, mount } = installDom();
        let instance;
        try {
            const made = makeInstance(mount);
            instance = made.instance;
            made.handlers.get('chat')(row);
            return findBubble('system').innerHTML;
        } finally {
            instance?.destroy();
            restoreDom(prior);
        }
    };
    const notice = {
        chat_id: 2, role: 'system', system_type: 'legacy_memory_notice', markdown: false,
        content: LEGACY_NOTICE, ts: '2026-10-04T20:00:00Z',
    };
    const plainKey = PLAIN_ROW.content.replace(/\s+/g, ' ').trim();
    try {
        applyPayload({ language: '', english: true, entries: {} });
        assert.match(render(notice), /Memory: what Ouroboros remembered before this update/);
        applyPayload({
            language: 'ru', english: false,
            entries: { [LEGACY_NOTICE]: { text: LEGACY_NOTICE_RU }, [plainKey]: { text: 'Запуск › Готово' } },
        });
        const translated = render(notice);
        assert.match(translated, /Память: то, что Уроборос помнил до обновления/);
        assert.doesNotMatch(translated, /Memory: what Ouroboros remembered/);
        // The same row replayed from /api/chat/history reads the same way.
        const historyRow = { text: LEGACY_NOTICE, role: 'system', ts: notice.ts, is_progress: false,
            system_type: 'legacy_memory_notice', markdown: false };
        const { prior, mount } = installDom(async (url) => (String(url).startsWith('/api/chat/history')
            ? { ok: true, json: async () => ({ messages: [historyRow] }) }
            : { ok: true, json: async () => ({ active_direct_turns: [] }) }));
        let replayed;
        try {
            ({ instance: replayed } = makeInstance(mount));
            await settle();
            await settle();
            assert.match(findBubble('system').innerHTML, /Память: то, что Уроборос помнил до обновления/);
        } finally {
            replayed?.destroy();
            restoreDom(prior);
        }
        // Not every System row: a plain Project row stays as the host wrote it.
        assert.match(render(PLAIN_ROW), /Launch › Ship · Done with warnings/);
        assert.doesNotMatch(render(PLAIN_ROW), /Запуск/);
        applyPayload({ language: 'ru', english: false, entries: {} });
        // A room drawn first with a plain row reports what its chrome reads (codes, fmt templates and labels such as
        // the composer's effort button, the room's list and the row's time line), once for this revision, whichever
        // chrome it draws; the notice is judged by what its own row adds.
        sent.length = 0;
        render(PLAIN_ROW);
        await flushMisses();
        const room = new Set(sent.flatMap((payload) => payload.items).map((item) => item.key));
        sent.length = 0;
        assert.match(render(notice), /Memory: what Ouroboros remembered before this update/);
        await flushMisses();
        // The bubble's own chrome (time, copy) reports its codes too; the old sentence is read-only.
        const reported = sent.flatMap((payload) => payload.items)
            .filter((item) => !room.has(item.key) && !item.key.startsWith('code:') && !/\{\w+\}/.test(item.key));
        assert.deepEqual(reported, []);
    } finally {
        applyPayload({ language: '', english: true, entries: {} });
        setMissTransport(() => null);
    }
});


// Owner 1A/2A (21.10; docs/DESIGN.md "Project completion mirror"): Main's row for a Project ending with no authored
// answer reads as the work, its true outcome and its cause on one line, then the labelled preserved output; the Project is named
// once, by its reference; a typed cause with no sentence yet says so and keeps its exact code in the row's details.
const ENDING_NOTICE = { neutral: false, detail: 'example_new_reason.', phase: 'cancelled',
    salvage: 'Preserved intermediate output (not a final answer): Two update scenarios remain unchecked.',
    cause: 'The recorded reason has no description yet.', undescribed: ['example_new_reason'] };
const ENDING_ROW = { ...PLAIN_ROW, task_id: 'ended-root', delivery_id: 'project-completion:ended-root', task_name: 'Ship release',
    status: 'failed', completion_reason: 'example_new_reason.', completion_notice: ENDING_NOTICE,
    content: `Launch › Ship release · Stopped\nexample_new_reason. ${ENDING_NOTICE.salvage}` };
const elements = (node) => node.children.filter((child) => child.nodeType !== 3);
// Its one reference opens the work it ended there (DESIGN "Project completion mirror"; app.js `landOnAnswer`).
const LAUNCH_WORK = { ...LAUNCH_REFERENCE, spoken: 'Open this work in Launch' };

function renderEnding(row, role = 'system') {
    const { prior, mount } = installDom();
    const made = makeInstance(mount);
    made.handlers.get('chat')(row);
    return { prior, instance: made.instance, bubble: findBubble(role) };
}

test('a no-answer ending reads as its work, true outcome and cause on one line; the Project once; the exact code in details', () => {
    const { prior, instance, bubble } = renderEnding(ENDING_ROW);
    try {
        const message = bubble.querySelector('.message');
        assert.ok(message.classList.contains('project-ending'));
        const [head, details, salvage] = elements(message);
        const [title, outcome, cause] = elements(head);
        assert.deepEqual([title.textContent, outcome.textContent, outcome.dataset.tone], ['Ship release', 'Stopped', 'neutral']);
        assert.equal(head.children.map((node) => node.textContent).join(''), `Ship release Stopped · ${ENDING_NOTICE.cause}`);
        assert.ok(outcome.classList.contains('ui-status'), 'the status sentence: its word and dot');
        assert.equal(cause.textContent, ENDING_NOTICE.cause);
        assert.equal(details.tagName, 'DETAILS');
        assert.deepEqual(elements(details).map((node) => [node.tagName, node.textContent]),
            [['SUMMARY', 'Recorded details'], ['P', 'Recorded reason: example_new_reason']]);
        assert.equal(salvage.textContent, ENDING_NOTICE.salvage, 'preserved output stays labelled, never an answer');
        const words = [head, ...elements(head), ...elements(details), salvage].map((node) => node.textContent).join('\n');
        assert.doesNotMatch(words, /Launch/, 'the Project is named once, by its reference');
        assert.doesNotMatch(cause.textContent, /example_new_reason/, 'the line never shows the raw code');
        const actions = bubble.children.find((node) => node.classList.contains('system-message-actions'));
        assert.equal(bubble.children.indexOf(actions), bubble.children.indexOf(message) + 1);
        assert.deepEqual(referenceShape(actions.children[0]), LAUNCH_WORK);
        // Display only: the bubble was built from the canonical text, which Copy keeps.
        assert.match(bubble.innerHTML, /Launch › Ship release · Stopped\nexample_new_reason\./);
        assert.ok(bubble.querySelector('.chat-message-copy'));
    } finally { instance.destroy(); restoreDom(prior); }
});

test('an ending without the typed view keeps its retained text, never re-read into fields', () => {
    for (const row of [
        { ...ENDING_ROW, completion_notice: { neutral: false, detail: 'example_new_reason.', phase: 'cancelled', salvage: ENDING_NOTICE.salvage } },
        { ...ENDING_ROW, task_name: '' },
        { ...ENDING_ROW, completion_notice: { ...ENDING_NOTICE, phase: 'working' } },
    ]) {
        const { prior, instance, bubble } = renderEnding(row);
        try {
            assert.equal(bubble.querySelector('.message').classList.contains('project-ending'), false);
            assert.match(bubble.innerHTML, /Launch › Ship release · Stopped\nexample_new_reason\./);
            assert.equal(bubble.querySelector('.project-ending-details'), null);
            const actions = bubble.children.find((node) => node.classList.contains('system-message-actions'));
            assert.deepEqual(referenceShape(actions.children[0]), LAUNCH_WORK);
        } finally { instance.destroy(); restoreDom(prior); }
    }
});

test('an authored final keeps its answer; its limitation says an undescribed cause neutrally, the code in details', () => {
    const { prior, instance, bubble } = renderEnding({ ...ENDING_ROW, completion_answer: 'The audit is complete.',
        completion_notice: { ...ENDING_NOTICE, salvage: '' } }, 'assistant');
    try {
        assert.equal(bubble.querySelector('.message').classList.contains('project-ending'), false, 'the answer is untouched');
        const limitation = bubble.querySelector('.project-answer-limitation');
        assert.deepEqual([limitation.textContent, limitation.title], [ENDING_NOTICE.cause, ENDING_NOTICE.cause]);
        const details = bubble.querySelector('.project-ending-details');
        assert.equal(bubble.children.indexOf(details), bubble.children.indexOf(limitation) + 1);
        assert.equal(elements(details)[1].textContent, 'Recorded reason: example_new_reason');
    } finally { instance.destroy(); restoreDom(prior); }
});
