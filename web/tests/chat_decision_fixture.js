// Shared by chat_decision.test.js, question_mirrors.test.js and chat_attachment_values.test.js: a small
// DOM stub (descendant lookup by class), the chat-decision fixture and one quiz frame.
import { createChatDecision } from '../modules/chat_decision.js';

class Classes {
    constructor() { this.values = new Set(); }
    set(value) { this.values = new Set(String(value || '').split(/\s+/).filter(Boolean)); }
    add(...values) { values.forEach((value) => this.values.add(value)); }
    remove(...values) { values.forEach((value) => this.values.delete(value)); }
    contains(value) { return this.values.has(value); }
    toggle(value, force = !this.contains(value)) {
        if (force) this.add(value); else this.remove(value);
        return Boolean(force);
    }
}

function detach(node) {
    const siblings = node.parentNode?.children;
    const at = siblings ? siblings.indexOf(node) : -1;
    if (at >= 0) siblings.splice(at, 1);
}

export class NodeStub {
    constructor(tag = 'div') {
        this.tagName = tag.toUpperCase();
        this.children = [];
        this.dataset = {};
        this.classList = new Classes();
        this.disabled = false;
        this.listeners = new Map();
        this.type = '';
        this._text = '';
    }
    // Inline custom properties (a settlement slot's measured extent): `style.props`.
    get style() { return this._style ||= { props: new Map(), setProperty(key, value) { this.props.set(key, value); } }; }
    set style(value) { this._style = value; }
    set className(value) { this.classList.set(value); }
    get className() { return [...this.classList.values].join(' '); }
    set textContent(value) { this._text = String(value ?? ''); }
    get textContent() { return this._text; }
    // Like the DOM, inserting a node moves it: it leaves its old parent first.
    append(...nodes) { nodes.forEach((node) => { detach(node); node.parentNode = this; this.children.push(node); }); }
    appendChild(node) { this.append(node); return node; }
    // The stub has no text nodes: a string given to prepend (a separating space) is left out.
    prepend(...nodes) {
        nodes.filter((node) => typeof node !== 'string').reverse()
            .forEach((node) => { detach(node); node.parentNode = this; this.children.unshift(node); });
    }
    // A parentless node stands in for a mounted root until it is removed.
    get isConnected() { return this.parentNode ? this.parentNode.isConnected : !this.detached; }
    remove() {
        const parent = this.parentNode;
        this.detached = true;
        if (!parent) return;
        const i = parent.children.indexOf(this);
        if (i >= 0) parent.children.splice(i, 1);
        this.parentNode = null;
    }
    before(node) {
        const parent = this.parentNode;
        if (!parent) return;
        detach(node);
        node.parentNode = parent;
        parent.children.splice(parent.children.indexOf(this), 0, node);
    }
    after(node) {
        const parent = this.parentNode;
        if (!parent) return;
        detach(node);
        node.parentNode = parent;
        parent.children.splice(parent.children.indexOf(this) + 1, 0, node);
    }
    replaceWith(node) {
        const parent = this.parentNode;
        if (!parent) return;
        node.parentNode = parent;
        parent.children.splice(parent.children.indexOf(this), 1, node);
        this.parentNode = null;
        this.detached = true;
    }
    get nextElementSibling() {
        const siblings = this.parentNode?.children || [];
        return siblings[siblings.indexOf(this) + 1] || null;
    }
    // Like a browser, :focus-visible follows the last input modality, not the element.
    matches(selector) {
        return selector === ':focus-visible' && globalThis.document.activeElement === this && !globalThis.document.pointerModality;
    }
    addEventListener(type, handler) {
        const previous = this.listeners.get(type);
        this.listeners.set(type, previous ? event => { previous(event); handler(event); } : handler);
    }
    click(event = {}) {
        const handler = this.listeners.get('click');
        if (handler) handler({ target: this, detail: 0, stopPropagation() {}, preventDefault() {}, ...event });
    }
    setAttribute(name, value) { (this.attributes ||= {})[name] = String(value); }
    getAttribute(name) { return this.attributes?.[name] ?? null; }
    removeAttribute(name) { delete this.attributes?.[name]; }
    toggleAttribute(name, force) { if (force) this.setAttribute(name, ''); else this.removeAttribute(name); return Boolean(force); }
    contains(node) { return node === this || this.children.some((child) => child.contains(node)); }
    closest() {
        for (let node = this; node; node = node.parentNode)
            if (node.tagName === 'BUTTON' || node.attributes?.role === 'button') return node;
        return null;
    }
    focus() { globalThis.document.activeElement = this; }
    matchesClass(name) { return this.classList.contains(name); }
    collect(name, out = []) {
        if (this.matchesClass(name)) out.push(this);
        this.children.forEach((child) => child.collect(name, out));
        return out;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    querySelectorAll(selector) { return this.collect(selector.replace(/^\./, '')); }
}

// Match chat_media.bubbleFrameNode: sender/optional Project reference, card, then time alone.
export function frameBubble(msg, card, { voice = [] } = {}) {
    const node = (className, text = '') => { const el = new NodeStub(); el.className = className; el.textContent = text; return el; };
    const line = (className, anchor, parts) => {
        if (!parts.length) return anchor;
        const wrap = node(className); wrap.append(anchor, ...parts); return wrap;
    };
    const bubble = new NodeStub();
    bubble.append(line('chat-bubble-voice', node('sender', 'Ouroboros'), voice), card, node('msg-time', '10:00'));
    // As the real frame (chat_media.bubbleFrame): the message's own row address is on the bubble from the first draw.
    if (msg?.row_address) bubble.dataset.rowAddress = String(msg.row_address);
    return bubble;
}

// A browser's box for a stub node in a laid-out feed (chat_decision.holdSlot measures what a settlement takes away).
export const laidOutFeed = () => ({ getBoundingClientRect: () => ({ top: 0, bottom: 600, height: 600 }), offsetHeight: 600 });
export function layOut(node, top, bottom, feed) {
    Object.assign(node, { getClientRects: () => [{}], getBoundingClientRect: () => ({ top, bottom, height: bottom - top }),
        closest: () => feed });
    return node;
}

export function countPropertyWrites(target, key) {
    let value = target[key];
    let writes = 0;
    Object.defineProperty(target, key, {
        configurable: true,
        get: () => value,
        set: (next) => { writes += 1; value = next; },
    });
    return () => writes;
}

export function fixture({ fetchImpl, renderMarkdown, enhanceMarkdown, onDomWrite, fetchDetail, isMain = false,
    frameNode = (_msg, node) => node, insertMessageNode = null, removeMessageNode = null, focusAfterRemoval = null,
    onQuestionsChanged, rawDetail = false, storage = null, events = null, projectId = '', chatId = 1, reading, stampReply = null,
    mountMarkdown = null, foreignProfile, feed } = {}) {
    const prior = { document: globalThis.document, crypto: globalThis.crypto, window: globalThis.window, localStorage: globalThis.localStorage };
    const saved = new Map();
    globalThis.localStorage = storage || { getItem: key => saved.get(key) || null,
        setItem: (key, value) => saved.set(key, value), removeItem: key => saved.delete(key) };
    globalThis.document = { createElement: (tag) => new NodeStub(tag) };
    const opened = [];
    globalThis.window = events || { dispatchEvent: (event) => opened.push(event.detail) };
    if (!globalThis.crypto?.randomUUID) Object.defineProperty(globalThis, 'crypto', {
        configurable: true, value: { randomUUID: () => 'fixed-request-id' },
    });
    const toasts = [];
    const calls = [];
    const decision = createChatDecision({
        apiFetch: async (url, init) => {
            calls.push({ url, init });
            if (fetchImpl) return fetchImpl(url, init);
            const sent = JSON.parse(init.body);
            return { ok: true, status: 200, json: async () => ({ ok: true, state: 'answered',
                ...(Number.isInteger(sent.option_index) ? { answered_index: sent.option_index } : {}),
                ...(sent.comment ? { comment: sent.comment } : {}) }) };
        },
        frameNode,
        mountMarkdown: mountMarkdown || (renderMarkdown ? (host, text) => { host.innerHTML = renderMarkdown(text); } : null),
        enhanceMarkdown: enhanceMarkdown || (renderMarkdown ? () => {} : null),
        showToast: (text, tone) => toasts.push({ text, tone }),
        onDomWrite, reading,
        // Legacy unit mocks declare their room with project_id/chat_id. Emit the additive wire
        // projection for them; real producer and absent-proof tests opt out with rawDetail.
        fetchDetail: !fetchDetail || rawDetail ? fetchDetail : async (...args) => {
            const detail = await fetchDetail(...args);
            if (!detail || Object.hasOwn(detail, 'question_rooms')) return detail;
            const room = detail.project_id ? { state: 'known', project_id: detail.project_id, chat_id: 23 }
                : Number.isInteger(detail.chat_id) ? { state: 'known', project_id: '', chat_id: detail.chat_id }
                    : { state: 'unknown' };
            return { ...detail, question_rooms: Object.fromEntries(Object.keys(detail.owner_quiz || {}).map(id => [id, room])) };
        },
        isMain, projectId, chatId, foreignProfile, feed,
        insertMessageNode,
        removeMessageNode,
        focusAfterRemoval,
        onQuestionsChanged,
        stampReply,
    });
    return { decision, toasts, calls, opened, restore: () => {
        decision.destroy();
        globalThis.localStorage = prior.localStorage;
        globalThis.document = prior.document;
        globalThis.window = prior.window;
        Object.defineProperty(globalThis, 'crypto', { configurable: true, value: prior.crypto });
    } };
}

export const WS_MSG = {
    type: 'quiz', role: 'assistant', quiz_id: 'qz-1', task_id: 't-1',
    question: 'Merge now?', stake: 'release timing',
    assumption: 'continuing with the merge', state: 'open',
    options: [{ label: 'Yes' }, { label: 'No', detail: 'wait for CI' }],
    ts: '2026-08-31T10:00:00Z',
};
export const turn = () => new Promise((resolve) => setImmediate(resolve));
