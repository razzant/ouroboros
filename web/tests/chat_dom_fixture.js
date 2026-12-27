import { backrefs } from './dom_backrefs.js';
import { ResizeObserverStub } from './helpers/resize_observer.js';
import { createDatasetProxy, domDouble, matchSelector } from './dom_double.js';

// The proven data profile a core-served document names before the chat mounts (server_web.chat_preview_scope):
// the saved preview keys its rooms by this fact, so a test document that never says it opens cold.
export const PREVIEW_SCOPE = '0123456789abcdef';
// The key a room keeps its session record (reply, unconfirmed sends, draft) under once its document proves that
// profile (chat_preview.roomStoreKey): Main's is `base:scope`, another room's `base:scope:chatId`; `base` is the bare name.
export const roomKey = (base, chatId = 1) => (chatId === 1 ? `${base}:${PREVIEW_SCOPE}` : `${base}:${PREVIEW_SCOPE}:${chatId}`);

export class ClassList {
    constructor(node) { this.node = node; this.names = new Set(); }
    add(...names) {
        if (!names.length) return;
        names.forEach((name) => this.names.add(name));
        this.sync();
    }
    remove(...names) {
        let changed = false;
        for (const name of names) if (this.names.delete(name)) changed = true;
        if (changed) this.sync();
    }
    contains(name) { return this.names.has(name); }
    toggle(name, force) {
        const enabled = force === undefined ? !this.names.has(name) : Boolean(force);
        const had = this.names.has(name);
        if (enabled) this.names.add(name); else this.names.delete(name);
        if (enabled !== had) this.sync();
        return enabled;
    }
    sync() { this.node._className = [...this.names].join(' '); }
    from(value) { this.names = new Set(String(value || '').split(/\s+/).filter(Boolean)); this.sync(); }
}
// A text node: a task chip keeps its words in one beside its status mark (task_phase_chip.paintTaskPhase).
export class TextStub {
    constructor(data = '') {
        backrefs(this, ['parentNode', 'parentElement']);  // insertBefore/removeChild assign them on any node
        this.nodeType = 3; this.data = String(data); this.children = []; this.dataset = {};
    }
    get nodeValue() { return this.data; }
    set nodeValue(value) { this.data = String(value ?? ''); }
    get textContent() { return this.data; }
    set textContent(value) { this.data = String(value ?? ''); }
    get classList() { return { contains: () => false }; }
    contains(node) { return node === this; }
    querySelector() { return null; }
    querySelectorAll() { return []; }
    matches() { return false; }
    getAttribute() { return null; }
    hasAttribute() { return false; }
    remove() { this.parentNode?.removeChild?.(this); }
}
export class ElementStub {
    constructor(tag = 'div', doc = null) {
        backrefs(this, ['ownerDocument', 'parentNode', 'parentElement']);
        this.tagName = tag.toUpperCase();
        this.ownerDocument = doc;
        this.dataset = {};
        const styleValues = new Map();
        this.style = { setProperty: (name, value) => styleValues.set(name, String(value)),
            removeProperty: (name) => styleValues.delete(name), getPropertyValue: (name) => styleValues.get(name) || '' };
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
        // Detached until mounted under the connected mount (insertBefore /
        // innerHTML propagate): a stub that reports every fresh node as
        // connected hides the history-rebuild card path, whose pass 2 mounts a
        // replayed root card only when `!rec.root.isConnected`.
        this.isConnected = false;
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
        const stack = [this];
        for (const match of this._innerHTML.matchAll(/<(\/?)([a-z0-9-]+)([^>]*)>/gi)) {
            if (match[1]) {
                const index = stack.findLastIndex((node) => node.tagName === match[2].toUpperCase());
                if (index > 0) stack.length = index;
                continue;
            }
            const node = this.ownerDocument.createElement(match[2]);
            const attrs = match[3];
            const idMatch = attrs.match(/\sid="([^"]+)"/i);
            if (idMatch) node.id = idMatch[1];
            const classMatch = match[0].match(/\sclass="([^"]*)"/i);
            if (classMatch) node.className = classMatch[1];
            for (const data of attrs.matchAll(/\sdata-([a-z0-9-]+)(?:="([^"]*)")?/gi)) {
                const key = data[1].replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
                node.dataset[key] = data[2] ?? '';
            }
            stack.at(-1).appendChild(node);
            if (node.id) this.ownerDocument.byId.set(node.id, node);
            // Preserve the subtrees the client queries: media actions, checkbox labels and the latest button's dot.
            if ((stack.length > 1 || ['FIGURE', 'LABEL'].includes(node.tagName) || node.classList.contains('chat-scroll-bottom-btn'))
                && !/\/\s*$/.test(attrs)
                && !['AREA', 'BASE', 'BR', 'COL', 'EMBED', 'HR', 'IMG', 'INPUT', 'LINK', 'META',
                    'PARAM', 'SOURCE', 'TRACK', 'WBR'].includes(node.tagName)) stack.push(node);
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
    toggleAttribute(name, force) {
        const on = force === undefined ? !this.hasAttribute(name) : Boolean(force);
        if (on) { if (!this.hasAttribute(name)) this.setAttribute(name, ''); }
        else this.removeAttribute(name);
        return on;
    }
    scrollTo({ top }) { this.scrollTop = top; }
    appendChild(node) { return this.insertBefore(node, null); }
    // As in a browser, each string becomes one text node, mounted in the given order.
    append(...nodes) { nodes.forEach((node) => this.appendChild(typeof node === 'string' ? new TextStub(node) : node)); }
    prepend(...nodes) { const before = this.children[0] || null; nodes.forEach((node) => this.insertBefore(node, before)); }
    before(node) { return this.parentNode?.insertBefore(node, this); }
    after(node) { const list = this.parentNode?.children || []; return this.parentNode?.insertBefore(node, list[list.indexOf(this) + 1] || null); }
    insertAdjacentElement(_position, node) { const list = this.parentNode?.children || []; return this.parentNode?.insertBefore(node, list[list.indexOf(this) + 1] || null); }
    insertBefore(node, before) {
        if (node === before) return node;  // as in a DOM: a node put before itself stays where it is
        if (node?.isDocumentFragment) {
            for (const child of [...node.children]) this.insertBefore(child, before);
            return node;
        }
        node.parentNode?.removeChild?.(node);
        const index = before ? this.children.indexOf(before) : -1;
        if (index >= 0) this.children.splice(index, 0, node); else this.children.push(node);
        node.parentNode = this;
        node.parentElement = this;
        const connect = (el, value) => { el.isConnected = value; for (const child of el.children || []) connect(child, value); };
        connect(node, this.isConnected);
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
    get previousElementSibling() { return this.#sibling(-1); }
    get nextElementSibling() { return this.#sibling(1); }
    #sibling(step) {
        const list = (this.parentNode?.children || []).filter((child) => child.nodeType !== 3);
        const index = list.indexOf(this);
        return index < 0 ? null : list[index + step] || null;
    }
    get firstElementChild() { return this.children.find((child) => child.nodeType !== 3) || null; }
    get lastElementChild() { return this.children.findLast((child) => child.nodeType !== 3) || null; }
    get childNodes() { return this.children; }  // the fixture's backing list includes text nodes
    get firstChild() { return this.children[0] || null; }
    get lastChild() { return this.children.at(-1) || null; }
    replaceChild(next, current) { this.insertBefore(next, current); this.removeChild(current); return current; }
    replaceWith(next) { this.parentNode?.replaceChild(next, this); }
    replaceChildren(...nodes) { this.children = []; nodes.forEach((node) => this.appendChild(node)); }
    contains(node) {
        if (node === this) return true;
        return this.children.some((child) => child.contains(node));
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    querySelectorAll(selector) {
        // Document order, including a figure's descendants. Attribute filters
        // matter too: clearing pending receipts must not clear settled ones.
        const descendants = this.children.filter((child) => child.nodeType !== 3)
            .flatMap((child) => [child, ...child.querySelectorAll('*')]);
        if (selector === '*') return descendants;
        if (selector === '[id]') return descendants.filter((child) => child.id);
        const id = selector.match(/^\[id="([^"]+)"\]$/)?.[1] || selector.match(/^#([\w-]+)$/)?.[1];
        if (id) return descendants.filter((child) => child.id === id);
        const data = selector.match(/\[data-([a-z0-9-]+)(?:="([^"]*)")?\]/i);
        const classes = selector.startsWith('.') ? selector.slice(1).split(/[ :>\[]/)[0].split('.') : [];
        // Match simple tag lists (e.g. the waiting card's controls) in document order.
        const tags = /^[a-z][a-z0-9-]*(?:,\s*[a-z][a-z0-9-]*)*$/i.test(selector)
            ? selector.toUpperCase().split(/,\s*/) : [];
        return descendants.filter((child) => {
            if (classes.some((name) => !child.classList.contains(name))) return false;
            if (data) {
                const key = data[1].replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
                if (!Object.hasOwn(child.dataset, key) || (data[2] !== undefined && child.dataset[key] !== data[2])) return false;
            }
            return classes.length > 0 || Boolean(data) || tags.includes(child.tagName);
        });
    }
    matches(selector) { return selector.split(',').some((part) => part.trim().startsWith('.')
        && this.classList.contains(part.trim().slice(1))); }
    closest(selector) {
        if (selector === '.page.active' && this.classList.contains('page') && this.classList.contains('active')) return this;
        return this.parentElement?.closest?.(selector) || null;
    }
    // Every box is drawn the same (20 px high, the feed's too, for its 400 px client height) at any scroll, but the rows of
    // a feed laid out (layOut): a scroll since moves them by as much, in its drawn px, and a take-back drawn (style.css
    // `--feed-owed`) the other way.
    getBoundingClientRect() {
        const rect = { top: 0, bottom: 20, left: 0, right: 100, width: 100, height: 20 };
        const laid = this.ownerDocument?.laidOut;
        if (!laid || laid.feed === this || !laid.feed.contains(this)) return rect;
        const drawn = parseFloat(laid.feed.style.getPropertyValue('--feed-owed')) || 0;
        const shift = (laid.feed.scrollTop - laid.top - drawn) * rect.height / laid.feed.clientHeight;
        return { ...rect, top: rect.top - shift, bottom: rect.bottom - shift };
    }
    getClientRects() { return [this.getBoundingClientRect()]; }
    focus() { if (this.ownerDocument) this.ownerDocument.activeElement = this; }
    select() {}
    // Like a browser, a disabled button dispatches no click.
    click() { if (!this.disabled) for (const fn of this.listeners.get('click') || []) fn({ target: this }); }
}
/** A browser's animation frames. A callback asked for runs after the code that asked has finished, so its handle (never
 *  0, never reused) is kept by then; a handle given back cancels it; a callback asked for by a frame runs in the next.
 *  Frames run by themselves once the asking code is done, or when a test runs the next one (`flush`). A page that asks a
 *  frame from every frame fails loudly instead of holding the test's thread. The frames of a page taken down
 *  (`restoreDom`) are dropped, as a browser drops an unloaded document's. A callback's error is reported once the
 *  frame's other callbacks have run. */
export function frameQueue(limit = 100) {
    const waiting = new Map();
    let last = 0, queued = false, chained = 0;
    const flush = () => {
        queued = false;
        let failure = null;
        for (const id of [...waiting.keys()]) {
            const fn = waiting.get(id);
            if (!fn) continue;  // cancelled by a callback before it in this frame
            waiting.delete(id);
            try { fn(performance.now()); } catch (error) { failure ??= error; }
        }
        if (failure) throw failure;
    };
    // Frames running by themselves run back to back until the test's thread is free again (a task later).
    const due = () => {
        if (!queued) return;
        if (chained++ === 0) setImmediate(() => { chained = 0; });
        if (chained > limit) {
            waiting.clear(); queued = false;
            throw new Error(`the page asked for a frame from each of ${limit} frames`);
        }
        flush();
    };
    return {
        request(fn) {
            waiting.set(++last, fn);
            if (!queued) { queued = true; queueMicrotask(due); }
            return last;
        },
        cancel(id) { waiting.delete(id); },
        flush,
        drop() { waiting.clear(); queued = false; },
        get size() { return waiting.size; },
    };
}
/** Lays the rows of `feed` out where they are drawn now: a scroll since moves them by as much, as a browser draws what it
 *  scrolls. Without it a reader's scroll reads to the reading owner as the rows moving, taken back as any. */
export function layOut(feed) { feed.ownerDocument.laidOut = { feed, top: feed.scrollTop }; }
let installed = null;  // the frames of the page installDom stands up
/** The standing page's next frame: what a test reads after it is what that frame painted. */
export function nextFrame() { installed?.flush(); }

// Give the chrome under test real text nodes and a reflected title; do not model the whole browser's mutation stream.
export function modelChromeOverlay(doc, controls, textControls = []) {
    const select = doc.body.querySelectorAll.bind(doc.body);
    doc.body.querySelectorAll = selector => selector === '[placeholder],[title],[aria-label]'
        ? controls.filter(el => ['placeholder', 'title', 'aria-label'].some(attr => el.hasAttribute(attr))) : select(selector);
    for (const el of controls) {
        el.nodeType = 1;
        const hadTitle = el.title;
        el.getAttribute = key => el.attributes.get(key) ?? null;
        Object.defineProperty(el, 'title', { configurable: true,
            get() { return this.getAttribute('title') ?? ''; }, set(value) { this.setAttribute('title', value); } });
        if (hadTitle !== undefined) el.title = hadTitle;
    }
    for (const el of textControls) {
        const first = el.textContent;
        Object.defineProperty(el, 'textContent', { configurable: true,
            get() { return this.firstChild?.nodeValue || ''; },
            set(value) {
                const node = doc.createTextNode(value);
                Object.defineProperty(node, 'nodeValue', { get() { return this.data; }, set(text) { this.data = text; } });
                this.replaceChildren(node);
            } });
        el.textContent = first;
    }
}

// Only timeline rows need text nodes for the keyed patcher. Keep the flat fixture's other markup as before.
function includeTimelineText(document) {
    const { doc } = domDouble({ parseHtml: true });
    const create = document.createElement;
    const html = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
    const normAttr = (name) => String(name).toLowerCase();
    const descendants = (root) => root.children.filter((child) => child.nodeType !== 3)
        .flatMap((child) => [child, ...descendants(child)]);
    function bindNode(node) {
        node.dataset = createDatasetProxy(node.attributes);
        node.classList.sync = () => { node.attributes.set('class', [...node.classList.names].join(' ')); };
        // The keyed painter reconciles attributes on the existing node. Reflect class, boolean flags,
        // id and data-* in one attributes store, just as a browser does.
        node.setAttribute = (name, value) => {
            const key = normAttr(name);
            if (key === 'class') {
                const text = String(value ?? '');
                node.classList.names = new Set(text.split(/\s+/).filter(Boolean));
                node.attributes.set('class', text);
                return;
            }
            node.attributes.set(key, String(value));
        };
        node.getAttribute = (name) => node.attributes.get(normAttr(name)) ?? null;
        node.hasAttribute = (name) => node.attributes.has(normAttr(name));
        node.removeAttribute = (name) => {
            const key = normAttr(name);
            node.attributes.delete(key);
            if (key === 'class') node.classList.names.clear();
        };
        node.toggleAttribute = (name, force) => {
            const key = normAttr(name);
            const on = force === undefined ? !node.hasAttribute(key) : Boolean(force);
            if (on) { if (!node.hasAttribute(key)) node.setAttribute(key, ''); }
            else node.removeAttribute(key);
            return on;
        };
        node.matches = (selector, scope = node) => matchSelector(node, selector, scope);
        node.closest = (selector, scope = node) => {
            for (let cur = node; cur; cur = cur.parentElement) if (matchSelector(cur, selector, scope)) return cur;
            return null;
        };
        node.querySelectorAll = (selector) => descendants(node).filter((child) => matchSelector(child, selector, node));
        node.querySelector = (selector) => node.querySelectorAll(selector)[0] || null;
        node.attributes[Symbol.iterator] = function* () { for (const [name, value] of this.entries()) yield { name, value }; };
        Object.defineProperties(node, {
            nodeType: { configurable: true, value: 1 },
            nodeName: { configurable: true, value: node.tagName },
            localName: { configurable: true, value: node.tagName.toLowerCase() },
            hidden: { configurable: true, get: () => node.attributes.has('hidden'),
                set: (value) => { if (value) node.attributes.set('hidden', ''); else node.attributes.delete('hidden'); } },
            disabled: { configurable: true, get: () => node.attributes.has('disabled'),
                set: (value) => { if (value) node.attributes.set('disabled', ''); else node.attributes.delete('disabled'); } },
            id: { configurable: true, get: () => node.attributes.get('id') ?? '',
                set: (value) => { node.attributes.set('id', String(value)); } },
            className: { configurable: true, get: () => node.attributes.get('class') ?? '',
                set: (value) => { node.setAttribute('class', value); } },
        });
        return node;
    }
    function copy(source) {
        const node = bindNode(create(source.tagName));
        for (const [key, value] of source.attrs) node.setAttribute(key, value);
        Object.defineProperties(node, {
            outerHTML: { get: () => JSON.stringify([node.tagName, node.className, node.dataset, [...node.attributes],
                node.childNodes.map(child => child.outerHTML ?? child.nodeValue)]) },
            textContent: { configurable: true, get: () => node.childNodes.map(child => child.textContent).join('') },
        });
        if (source._text) node.appendChild(document.createTextNode(source._text));
        node.append(...source.children.map(copy));
        return node;
    }
    document.createElement = tag => {
        const el = bindNode(create(tag));
        Object.defineProperty(el, 'innerHTML', { ...html, set(source) {
            if (!/^\s*<div\b[^>]*\bclass="chat-live-line(?:\s|")/.test(source)) return html.set.call(this, source);
            const box = doc.createElement('div');
            box.innerHTML = source;
            this.replaceChildren(...box.children.map(copy));
        } });
        return el;
    };
}

export function installDom(fetchImpl = async () => ({ ok: true, json: async () => ({ active_direct_turns: [] }) }), { windowEvents = false, timelineText = false } = {}) {
    const prior = {
        document: globalThis.document, window: globalThis.window,
        sessionStorage: globalThis.sessionStorage, localStorage: globalThis.localStorage, fetch: globalThis.fetch,
        ResizeObserver: globalThis.ResizeObserver,
        requestAnimationFrame: globalThis.requestAnimationFrame, cancelAnimationFrame: globalThis.cancelAnimationFrame,
        getComputedStyle: globalThis.getComputedStyle,
    };
    const frames = installed = frameQueue();
    Object.defineProperty(prior, 'frames', { value: frames });  // not copied back by restoreDom: its frames are dropped
    const document = {
        byId: new Map(), hidden: false, activeElement: null,
        createElement(tag) { return new ElementStub(tag, document); },
        createTextNode(data) { return new TextStub(data); },
        // The core's own index carries the profile meta and, for theme, the installation scope; a document
        // model without them would be a page the core never serves.
        querySelector(selector) {
            if (selector === 'meta[name="ouroboros-chat-preview-scope"]') return { content: PREVIEW_SCOPE };
            if (selector === 'meta[name="ouroboros-appearance-scope"]') return { content: 'fedcba9876543210' };
            return null;
        },
        createComment() {
            const comment = new TextStub();
            comment.nodeType = 8;
            // This fixture's children array also stores non-elements; an origin marker has no geometry.
            comment.getBoundingClientRect = () => ({ top: 0, bottom: 0, width: 0, height: 0 });
            comment.replaceWith = (node) => comment.parentNode?.replaceChild(node, comment);
            return comment;
        },
        createTreeWalker(root) {
            const texts = [];
            const collect = node => { for (const child of node.children || []) {
                if (child.nodeType === 3) texts.push(child); else collect(child);
            } };
            collect(root);
            let index = 0;
            return { nextNode: () => texts[index++] || null };
        },
        createDocumentFragment() {
            const fragment = new ElementStub('#document-fragment', document);
            fragment.isDocumentFragment = true;
            return fragment;
        },
        getElementById(id) { return document.byId.get(id) || null; },
        addEventListener() {}, removeEventListener() {},
    };
    // A mounted chat has a body (room visibility/toasts) and a document root
    // (language changes). The overlay walks text nodes, not the HTML strings.
    if (timelineText) includeTimelineText(document);
    document.documentElement = new ElementStub('html', document);
    document.documentElement.isConnected = true;
    document.body = new ElementStub('body', document);
    document.documentElement.appendChild(document.body);
    const mount = new ElementStub('div', document);
    document.body.appendChild(mount);
    document.byId.set('content', mount);
    const storage = new Map();
    const events = windowEvents ? new EventTarget() : null;
    globalThis.getComputedStyle = () => ({ lineHeight: '24px', height: '168px', getPropertyValue: () => '7' });
    globalThis.document = document;
    globalThis.window = {
        document, location: { href: 'http://local/' }, history: { replaceState() {} },
        addEventListener: events ? events.addEventListener.bind(events) : () => {},
        removeEventListener: events ? events.removeEventListener.bind(events) : () => {},
        dispatchEvent: events ? events.dispatchEvent.bind(events) : () => {},
        // An engine that supports what the page asks. This stub has no layout (every box is drawn the same at any scroll):
        // the reading owner, which keeps the reader's place in every engine (chat_reading_position.js), reads a row's place
        // as where it is drawn plus the scroll, so a test whose reader scrolls a feed with a place kept lays it out first.
        getSelection: () => null, innerHeight: 800, CSS: { escape: (value) => value, supports: () => true },
        requestAnimationFrame: frames.request, cancelAnimationFrame: frames.cancel,
    };
    globalThis.sessionStorage = {
        getItem: (key) => storage.get(key) || null,
        setItem: (key, value) => storage.set(key, String(value)),
        removeItem: (key) => storage.delete(key),
    };
    // The origin's persistent store (the saved preview, chat_preview.js), apart from the tab's.
    globalThis.localStorage = memoryStorage();
    globalThis.fetch = fetchImpl;
    globalThis.ResizeObserver = ResizeObserverStub;
    globalThis.requestAnimationFrame = frames.request;
    globalThis.cancelAnimationFrame = frames.cancel;
    return { prior, mount, frames };
}
export function restoreDom(prior) {
    prior.frames?.drop();
    if (installed === prior.frames) installed = null;
    Object.assign(globalThis, prior);
}

/** A browser's Storage over `values`: the saved preview lists its keys (length, key) as well as reading them. */
export function memoryStorage(values = new Map()) {
    return {
        values,
        get length() { return values.size; },
        key: (index) => [...values.keys()][index] ?? null,
        getItem: (key) => values.get(key) ?? null,
        setItem: (key, value) => { values.set(key, String(value)); },
        removeItem: (key) => { values.delete(key); },
    };
}

// The chat double's textContent does not include nested elements. Read the notice's words,
// not its action labels; a room notice without controls writes directly on the toast.
export function toastMessages(root) {
    return root.querySelectorAll('.toast').map((toast) => (toast.querySelector('.toast-words') || toast).textContent);
}

export function walkCard(node, taskId) {
    if (node?.dataset?.taskId === taskId && node.classList?.contains('chat-live-card')) return node;
    for (const child of node?.children || []) {
        const hit = walkCard(child, taskId);
        if (hit) return hit;
    }
    return null;
}
