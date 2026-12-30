import { TextStub } from './chat_dom_fixture.js';

// DOM bookkeeping only: the production initializers, HTTP client, status helper,
// stream subscription and log deduplication all run unchanged. Layout/AT behavior
// remains a browser check; this fixture does not pretend to measure either.
export class NodeStub {
    constructor(tag = 'div') {
        this.tagName = tag;
        this.children = [];
        this.attrs = {};
        this.dataset = {};
        this.events = new Map();
        this.scrollHeight = this.scrollTop = this.clientHeight = 0;
        this.hidden = this.disabled = false;
        this._text = '';
        this.classList = {
            contains: (name) => this.className.split(/\s+/).includes(name),
            toggle: (name, force) => {
                const names = new Set(this.className.split(/\s+/).filter(Boolean));
                const enabled = force ?? !names.has(name);
                if (enabled) names.add(name); else names.delete(name);
                this.className = [...names].join(' ');
                return enabled;
            },
            add: (name) => this.classList.toggle(name, true),
            remove: (...names) => names.forEach((name) => this.classList.toggle(name, false)),
        };
    }
    get id() { return this.attrs.id || ''; }
    set id(value) { this.attrs.id = value; }
    get ownerDocument() { return globalThis.document; }
    get isConnected() { return true; }
    get tabIndex() { return this.attrs.tabindex === undefined ? 0 : Number(this.attrs.tabindex); }
    set tabIndex(value) { this.attrs.tabindex = String(value); }
    getClientRects() { return [{ width: 1, height: 1 }]; }
    get className() { return this.attrs.class || ''; }
    set className(value) { this.attrs.class = value; }
    setAttribute(key, value) {
        this.attrs[key] = String(value);
        if (key.startsWith('data-')) this.dataset[key.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = String(value);
        if (key === 'disabled' || key === 'hidden') this[key] = true;
    }
    getAttribute(key) { return this.attrs[key] ?? null; }
    getAttributeNames() { return Object.keys(this.attrs); }
    // As the engine's: the same tag, attributes and words, and children equal one by one.
    isEqualNode(other) {
        const attrs = (node) => JSON.stringify(Object.entries(node.attrs).sort());
        return other instanceof NodeStub && other.tagName === this.tagName && attrs(other) === attrs(this) && other._text === this._text
            && other.children.length === this.children.length && this.children.every((child, at) => child.isEqualNode?.(other.children[at]));
    }
    hasAttribute(key) { return key in this.attrs; }
    toggleAttribute(key, force) {
        const on = force ?? !this.hasAttribute(key);
        if (on) this.setAttribute(key, ''); else this.removeAttribute(key);
        return on;
    }
    removeAttribute(key) { delete this.attrs[key]; }
    toggleAttribute(key, force = !this.hasAttribute(key)) {
        if (force) this.setAttribute(key, this.getAttribute(key) ?? ''); else this.removeAttribute(key);
        return Boolean(force);
    }
    get firstElementChild() { return this.children.find((child) => child.nodeType !== 3); }
    get childNodes() { return this.children; }  // moving a popup's contents uses the existing append/remove path
    get firstChild() { return this.children[0] || null; }
    get lastChild() { return this.children.at(-1) || null; }
    get nextElementSibling() { return this.parentElement?.children[this.parentElement.children.indexOf(this) + 1]; }
    get previousElementSibling() { return this.parentElement?.children[this.parentElement.children.indexOf(this) - 1]; }
    get textContent() { return this._text + this.children.map((child) => child.textContent).join(''); }
    set textContent(text) { this._text = String(text); this.children = []; }
    // escapeHtmlText's round trip (text written as textContent reads back escaped); markup
    // children are not serialized back.
    get innerHTML() { return this.textContent.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
    set innerHTML(html) {
        this.textContent = '';
        const stack = [this];
        for (const token of String(html).match(/<[^>]+>|[^<]+/g) || []) {
            if (token.startsWith('</')) { stack.pop(); continue; }
            if (!token.startsWith('<')) { stack.at(-1)._text += token; continue; }
            const tag = token.match(/^<([\w-]+)/)?.[1];
            if (!tag) continue;
            const node = new NodeStub(tag);
            for (const attr of token.slice(tag.length + 1, -1).matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
                const value = (attr[2] ?? '').replace(/&quot;|&#39;|&lt;|&gt;|&amp;/g,
                    (entity) => ({ '&quot;': '"', '&#39;': "'", '&lt;': '<', '&gt;': '>', '&amp;': '&' })[entity]);
                node.setAttribute(attr[1], value);
            }
            stack.at(-1).appendChild(node);
            // SVG icon elements honor `/>`; ordinary non-void HTML elements ignore the slash.
            const closesSvg = token.endsWith('/>') && (tag === 'svg' ||
                stack.at(-1).closest('svg, foreignObject, desc, title')?.tagName === 'svg');
            if (!closesSvg && !['input', 'br', 'hr', 'img', 'meta', 'link', 'wbr'].includes(tag)) stack.push(node);
        }
    }
    appendChild(node) { node.remove(); node.parentElement = this; this.children.push(node); return node; }
    insertBefore(node, before) {
        node.remove();
        node.parentElement = this;
        this.children.splice(before ? this.children.indexOf(before) : this.children.length, 0, node);
        return node;
    }
    append(...nodes) { nodes.forEach((node) => this.appendChild(node)); }
    prepend(...nodes) { nodes.forEach((node, at) => this.insertBefore(node, this.children[at] || null)); }
    replaceChildren(...nodes) {
        this.children.forEach((child) => { child.parentElement = null; });
        this.children = [];
        this.append(...nodes);
    }
    after(node) { this.parentElement.insertBefore(node, this.nextElementSibling); }
    before(node) { this.parentElement.insertBefore(node, this); }
    remove() {
        if (this.parentElement) this.parentElement.children.splice(this.parentElement.children.indexOf(this), 1);
        this.parentElement = null;
    }
    contains(node) { return this === node || this.children.some((child) => child.contains(node)); }
    matches(selector) {
        if (selector.includes(',')) return selector.split(',').some((part) => this.matches(part.trim()));
        const tagged = selector.match(/^([a-z][\w-]*)(\[.+\])$/);  // `details[data-key="…"]`: the tag, then its brackets
        if (tagged) return this.tagName === tagged[1] && this.matches(tagged[2]);
        if (selector.includes('][')) return (selector.match(/\[[^\]]+\]/g) || []).every((part) => this.matches(part));
        if (selector.startsWith('#')) return this.id === selector.slice(1);
        if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
        const attr = selector.match(/^\[([\w-]+)(?:="([^"]*)")?\]$/);
        return attr ? this.hasAttribute(attr[1]) && (attr[2] === undefined || this.getAttribute(attr[1]) === attr[2]) : this.tagName === selector;
    }
    querySelectorAll(selector) {
        return this.children.flatMap((child) => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    closest(selector) { return this.matches(selector) ? this : this.parentElement?.closest(selector) || null; }
    focus() { globalThis.document.activeElement = this; }
    addEventListener(type, fn) {
        if (!this.events.has(type)) this.events.set(type, []);
        this.events.get(type).push(fn);
    }
    // As in a browser, a listener removed while its event is dispatched (a repaint disposing its controls) is not called.
    async fire(type, event = {}) {
        for (const fn of this.events.get(type) || []) {
            if (this.events.get(type)?.includes(fn)) await fn({ currentTarget: this, ...event });
        }
    }
    dispatchEvent(event) { for (const fn of this.events.get(event.type) || []) fn(event); }
    removeEventListener(type, fn) { this.events.set(type, (this.events.get(type) || []).filter((listener) => listener !== fn)); }
}

export function setup(t) {
    const mount = new NodeStub();
    const body = new NodeStub('body');
    const documentEvents = new NodeStub('#document');
    const document = {
        body,
        hidden: false,
        activeElement: null,
        // A window a bound control may listen to (a model chooser closes its list on the window's blur).
        defaultView: { getComputedStyle: () => ({ visibility: 'visible' }), addEventListener() {}, removeEventListener() {} },
        createElement: (tag) => new NodeStub(tag),
        createTextNode: (data) => new TextStub(data),
        getElementById: (id) => mount.querySelector(`#${id}`) || body.querySelector(`#${id}`),
        addEventListener: (type, fn) => documentEvents.addEventListener(type, fn),
        removeEventListener: (type, fn) => documentEvents.removeEventListener(type, fn),
        dispatchEvent: (event) => documentEvents.dispatchEvent(event),
    };
    const window = new NodeStub();
    const routes = new Map();
    const calls = [];
    const wsHandlers = new Map();
    const ws = {
        on: (type, fn) => { wsHandlers.set(type, fn); },
        send() {},
        emit: (type, data = {}) => wsHandlers.get(type)?.(data),
    };
    const previous = Object.fromEntries(['document', 'window', 'fetch', 'requestAnimationFrame', 'setTimeout'].map((key) => [key, globalThis[key]]));
    // Timers still fire during the test; the handles are tracked so a toast's
    // dismissal timeout cannot keep the runner's event loop alive after it.
    const timers = new Set();
    const realSetTimeout = globalThis.setTimeout;
    Object.assign(globalThis, {
        document, window, requestAnimationFrame: (fn) => fn(),
        setTimeout: (fn, ms, ...rest) => {
            const handle = realSetTimeout(fn, ms, ...rest);
            timers.add(handle);
            return handle;
        },
        fetch: async (url, init) => {
            calls.push(url);
            if (!routes.has(url)) throw new Error(`Unexpected request ${url}`);
            const value = routes.get(url);
            if (typeof value === 'function') return value(url, init);
            if (value instanceof Error) throw value;
            return value;
        },
    });
    t.after(() => {
        timers.forEach((handle) => clearTimeout(handle));
        Object.assign(globalThis, previous);
    });
    const toasts = () => body.querySelectorAll('.toast').map((node) => node.textContent);
    return { mount, window, document, ws, routes, calls, toasts };
}

// An engine keeps an element's words as text nodes, in order beside its child elements; the bookkeeping DOM keeps them in
// one field. For a test's duration its elements keep that order, so a word said again in place is seen to keep its text
// node, and a name beside it its own.
export function orderedText(t) {
    const proto = NodeStub.prototype, names = ['childNodes', 'firstChild', 'lastChild', 'textContent', 'innerHTML',
        'isEqualNode', 'removeChild', 'remove', 'insertBefore', 'appendChild', 'append', 'prepend', 'replaceChildren', 'after'];
    const kept = names.map((name) => [name, Object.getOwnPropertyDescriptor(proto, name)]);
    t.after(() => kept.forEach(([name, was]) => (was ? Object.defineProperty(proto, name, was) : delete proto[name])));
    const isText = (node) => node.nodeType === 3;
    // Kept out of enumeration: an assertion that prints a node then walks each child once, as on the stub itself.
    const hidden = (el, name, value) => Object.defineProperty(el, name, { value, writable: true, configurable: true });
    const link = (child, parent) => { hidden(child, 'parentNode', parent); child.parentElement = parent; return child; };
    const nodesOf = (el) => el._nodes
        || hidden(el, '_nodes', [...(el._text ? [new TextStub(el._text)] : []), ...el.children].map((child) => link(child, el)))._nodes;
    const sync = (el) => { el.children = nodesOf(el).filter((node) => !isText(node)); };
    const node = (item) => (typeof item === 'string' ? new TextStub(item) : item);
    const decode = (text) => text.replace(/&quot;|&#39;|&lt;|&gt;|&amp;/g,
        (entity) => ({ '&quot;': '"', '&#39;': "'", '&lt;': '<', '&gt;': '>', '&amp;': '&' })[entity]);
    Object.defineProperties(proto, {
        childNodes: { configurable: true, get() { return nodesOf(this); } },
        firstChild: { configurable: true, get() { return nodesOf(this)[0] || null; } },
        lastChild: { configurable: true, get() { return nodesOf(this).at(-1) || null; } },
        textContent: { configurable: true, get() { return nodesOf(this).map((child) => child.textContent).join(''); },
            set(text) { this.replaceChildren(...(String(text ?? '') ? [String(text)] : [])); } },
        // The stub's own parse, each run of words a text node where it stands.
        innerHTML: { configurable: true, get: kept.find(([name]) => name === 'innerHTML')[1].get, set(html) {
            this.replaceChildren();
            const stack = [this];
            for (const token of String(html).match(/<[^>]+>|[^<]+/g) || []) {
                if (token.startsWith('</')) { stack.pop(); continue; }
                if (!token.startsWith('<')) { stack.at(-1).append(decode(token)); continue; }
                const tag = token.match(/^<([\w-]+)/)?.[1];
                if (!tag) continue;
                const el = new NodeStub(tag);
                for (const attr of token.slice(tag.length + 1, -1).matchAll(/([\w-]+)(?:="([^"]*)")?/g)) el.setAttribute(attr[1], decode(attr[2] ?? ''));
                stack.at(-1).appendChild(el);
                const closesSvg = token.endsWith('/>') && (tag === 'svg' || stack.at(-1).closest('svg, foreignObject, desc, title')?.tagName === 'svg');
                if (!closesSvg && !['input', 'br', 'hr', 'img', 'meta', 'link', 'wbr'].includes(tag)) stack.push(el);
            }
        } },
    });
    Object.assign(proto, {
        isEqualNode(other) {
            const attrs = (el) => JSON.stringify(Object.entries(el.attrs).sort());
            const [mine, theirs] = [this, other].map((el) => (el instanceof NodeStub ? nodesOf(el) : null));
            return Boolean(theirs) && other.tagName === this.tagName && attrs(other) === attrs(this) && mine.length === theirs.length
                && mine.every((child, at) => (isText(child) ? isText(theirs[at]) && theirs[at].data === child.data : child.isEqualNode(theirs[at])));
        },
        removeChild(child) {
            const nodes = nodesOf(this), at = nodes.indexOf(child);
            if (at >= 0) nodes.splice(at, 1);
            link(child, null);
            sync(this);
            return child;
        },
        remove() { this.parentElement?.removeChild(this); },
        insertBefore(child, before) {
            if (child === before) return child;
            (child.parentElement || child.parentNode)?.removeChild(child);
            const nodes = nodesOf(this), at = before ? nodes.indexOf(before) : -1;
            nodes.splice(at < 0 ? nodes.length : at, 0, link(child, this));
            sync(this);
            return child;
        },
        appendChild(child) { return this.insertBefore(child, null); },
        append(...items) { items.forEach((item) => this.appendChild(node(item))); },
        prepend(...items) { const first = nodesOf(this)[0] || null; items.forEach((item) => this.insertBefore(node(item), first)); },
        replaceChildren(...items) { [...nodesOf(this)].forEach((child) => this.removeChild(child)); this.append(...items); },
        after(item) { const nodes = nodesOf(this.parentElement); this.parentElement.insertBefore(node(item), nodes[nodes.indexOf(this) + 1] || null); },
    });
}
