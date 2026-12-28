import { backrefs } from './dom_backrefs.js';

// A small DOM double for row-level chat modules (chat_reply.js, chat_row_menu.js): bubbling events, focus,
// geometry, and the selector grammar those modules use — tags, *, #id, classes, attributes ([a], [a="v"], [a='v'], [a^="v"]),
// (values may be quoted or bare identifiers), :is(…), :not(…), :disabled, :modal (showModal/close), :focus-visible (focus(), cleared with focus({ focusVisible: false })), :scope, the descendant and child combinators and selector lists. Real engines, hit
// testing and layout are checked in the browser lane. `appendHtml` builds a module's markup into nodes.
// A passive listener cannot cancel its event, as in a browser: its preventDefault() does nothing.
function call(listener, event, passive) {
    if (!passive) return listener(event);
    const prevent = event.preventDefault;
    event.preventDefault = () => {};
    try { return listener(event); } finally { event.preventDefault = prevent; }
}

class Events {
    listeners = new Map();
    passive = new Map();  // type → the listeners added with { passive: true }
    addEventListener(type, listener, options) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type).add(listener);
        if (!this.passive.has(type)) this.passive.set(type, new Set());
        if (options?.passive) this.passive.get(type).add(listener); else this.passive.get(type).delete(listener);
    }
    removeEventListener(type, listener) { this.listeners.get(type)?.delete(listener); this.passive.get(type)?.delete(listener); }
    listenerCount() { return [...this.listeners.values()].reduce((n, set) => n + set.size, 0); }
    emit(type, event = {}) {
        event.type = type;
        event.target ??= this;
        event.preventDefault ??= () => { event.defaultPrevented = true; };
        event.stopPropagation ??= () => { event.stopped = true; };
        // Capture on the document first (the modules' capture listeners live there), then bubble.
        const doc = this.ownerDocument;
        if (doc && this !== doc) for (const listener of [...(doc.captures.get(type) || [])]) listener(event);
        if (event.stopped) return event;
        for (let node = this; node && !event.stopped; node = node.parent || (node !== doc ? doc : null)) {
            const passive = node.passive.get(type);
            for (const listener of [...(node.listeners.get(type) || [])]) call(listener, event, passive?.has(listener));
            if (node === doc) break;
        }
        return event;
    }
}

function isEscaped(text, index) {
    let slashes = 0;
    for (let i = index - 1; i >= 0 && text[i] === '\\'; i -= 1) slashes += 1;
    return slashes % 2 === 1;
}

function splitTopLevel(text) {
    const parts = [];
    let quote = '', depth = 0, start = 0;
    for (let i = 0; i < text.length; i += 1) {
        const ch = text[i];
        if (quote) { if (ch === quote && !isEscaped(text, i)) quote = ''; continue; }
        if (ch === '"' || ch === "'") quote = ch;
        else if (ch === '(' || ch === '[') depth += 1;
        else if (ch === ')' || ch === ']') { if (depth === 0) return null; depth -= 1; }
        else if (depth === 0 && ch === ',') { parts.push(text.slice(start, i)); start = i + 1; }
    }
    if (quote || depth !== 0) return null;
    parts.push(text.slice(start));
    return parts;
}

function splitTokens(part) {
    const tokens = [];
    let quote = '', depth = 0, buf = '';
    for (let i = 0; i < part.length; i += 1) {
        const ch = part[i];
        if (quote) { buf += ch; if (ch === quote && !isEscaped(part, i)) quote = ''; continue; }
        if (ch === '"' || ch === "'") { quote = ch; buf += ch; }
        else if (ch === '(' || ch === '[') { depth += 1; buf += ch; }
        else if (ch === ')' || ch === ']') { if (depth === 0) return null; depth -= 1; buf += ch; }
        else if (depth === 0 && (ch === '>' || /\s/.test(ch))) {
            if (buf) { tokens.push(buf); buf = ''; }
            if (ch === '>') tokens.push('>');
        } else buf += ch;
    }
    if (quote || depth !== 0) return null;
    if (buf) tokens.push(buf);
    return tokens;
}

function readPseudoArg(rest, prefix) {
    if (!rest.startsWith(prefix)) return null;
    let quote = '', depth = 0;
    for (let i = prefix.length - 1; i < rest.length; i += 1) {
        const ch = rest[i];
        if (quote) { if (ch === quote && !isEscaped(rest, i)) quote = ''; continue; }
        if (ch === '"' || ch === "'") quote = ch;
        else if (ch === '(') depth += 1;
        else if (ch === ')') {
            depth -= 1;
            if (depth === 0) return { arg: rest.slice(prefix.length, i).trim(), nextPos: i + 1 };
        }
    }
    return { invalid: true };
}

const unescapeCssStr = (text) => text.replace(/\\(.)/g, '$1');

function compound(part) {
    if (!part) return { invalid: true };
    let pos = 0, tag = '', disabled = false, modal = false, focusVisible = false, scope = false;
    const ids = [], classes = [], attrs = [], not = [], isList = [];
    if (part[0] === '*') pos = 1;
    else {
        const tagMatch = /^[a-z][a-z0-9-]*/i.exec(part);
        if (tagMatch) { tag = tagMatch[0].toLowerCase(); pos = tagMatch[0].length; }
    }
    while (pos < part.length) {
        const rest = part.slice(pos);
        const pseudo = readPseudoArg(rest, ':not(') || readPseudoArg(rest, ':is(');
        if (pseudo) {
            if (pseudo.invalid) return { invalid: true };
            const inner = parseSelector(pseudo.arg);
            if (!inner) return { invalid: true };
            (rest.startsWith(':not(') ? not : isList).push(inner);
            pos += pseudo.nextPos;
            continue;
        }
        const m = /^#((?:--|-?[a-z_])[\w-]*)|^\.((?:--|-?[a-z_])[\w-]*)|^\[((?:--|-?[a-z_])[\w-]*)(?:(\^?=)(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|((?:--|-?[a-z_])[\w-]*)))?\]|^:(disabled|modal|focus-visible|scope)(?![\w-])/i.exec(rest);
        if (!m) return { invalid: true };
        if (m[1]) ids.push(m[1]);
        else if (m[2]) classes.push(m[2]);
        else if (m[3]) {
            const value = m[5] !== undefined ? unescapeCssStr(m[5]) : m[6] !== undefined ? unescapeCssStr(m[6]) : m[7];
            attrs.push({ key: normAttr(m[3]), op: m[4], value });
        } else {
            const pseudoName = m[8].toLowerCase();
            if (pseudoName === 'disabled') disabled = true;
            else if (pseudoName === 'modal') modal = true;
            else if (pseudoName === 'focus-visible') focusVisible = true;
            else if (pseudoName === 'scope') scope = true;
        }
        pos += m[0].length;
    }
    return { tag, ids, classes, attrs, disabled, modal, focusVisible, scope, not, is: isList, invalid: false };
}

const normAttr = (key) => String(key).toLowerCase();
const parentOf = (node) => node?.parent ?? node?.parentNode ?? null;
const hasClass = (node, name) => Boolean(node.classList?.contains?.(name));
const idOf = (node) => node.getAttribute?.('id') ?? '';
const dataAttrName = (key) => `data-${String(key).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`;
const dataPropName = (key) => key.slice(5).replace(/-([a-z])/g, (_all, c) => c.toUpperCase());

export function createDatasetProxy(attrs) {
    return new Proxy({}, {
        get: (_t, key) => (typeof key === 'string' && attrs.has(dataAttrName(key)) ? attrs.get(dataAttrName(key)) : undefined),
        set: (_t, key, value) => { attrs.set(dataAttrName(key), String(value)); return true; },
        deleteProperty: (_t, key) => { attrs.delete(dataAttrName(key)); return true; },
        has: (_t, key) => typeof key === 'string' && attrs.has(dataAttrName(key)),
        ownKeys: () => [...attrs.keys()].filter((name) => name.startsWith('data-')).map(dataPropName),
        getOwnPropertyDescriptor: (_t, key) => (typeof key === 'string' && attrs.has(dataAttrName(key))
            ? { enumerable: true, configurable: true, value: attrs.get(dataAttrName(key)) } : undefined),
    });
}

function attrValue(node, key) {
    return node.hasAttribute?.(key) ? node.getAttribute(key) : null;
}

function matchesCompound(node, c, scope) {
    if (c.invalid) return false;
    if (c.scope && node !== scope) return false;
    if (c.tag && c.tag !== node.tagName?.toLowerCase()) return false;
    if (c.disabled && !node.disabled) return false;
    if (c.modal && !(node.tagName?.toUpperCase() === 'DIALOG' && attrValue(node, 'open') !== null && node._modal === true)) return false;
    if (c.focusVisible && !(node.isConnected !== false && node === node.ownerDocument?.activeElement && node === node.ownerDocument?.focusVisibleElement)) return false;
    if (!c.ids.every((id) => idOf(node) === id)) return false;
    if (!c.classes.every((name) => hasClass(node, name))) return false;
    if (!c.attrs.every(({ key, op, value }) => {
        const actual = attrValue(node, key);
        return op === '^=' ? Boolean(value && actual?.startsWith(value)) : op === '=' ? actual === value : actual !== null;
    })) return false;
    if (!c.is.every((inner) => matchesParsed(node, inner, scope))) return false;
    return !c.not.some((inner) => matchesParsed(node, inner, scope));
}

function parseSelector(selector) {
    if (!selector) return null;
    const parts = splitTopLevel(String(selector));
    if (!parts) return null;
    const branches = [];
    for (const part of parts) {
        const tokens = splitTokens(part.trim());
        if (!tokens || !tokens.length) return null;
        const steps = [];
        let combinator = ' ';
        for (let i = 0; i < tokens.length; i += 1) {
            const token = tokens[i];
            if (token === '>') {
                if (!steps.length || combinator === '>' || i === tokens.length - 1) return null;
                combinator = '>';
                continue;
            }
            const parsed = compound(token);
            if (parsed.invalid) return null;
            steps.push({ compound: parsed, combinator });
            combinator = ' ';
        }
        branches.push(steps);
    }
    return branches;
}

function matchChainAt(node, steps, index, scope) {
    const step = steps[index];
    if (!matchesCompound(node, step.compound, scope)) return false;
    if (index === 0) return true;
    if (step.combinator === '>') {
        const parent = parentOf(node);
        return Boolean(parent && parent.nodeType === 1 && matchChainAt(parent, steps, index - 1, scope));
    }
    for (let anc = parentOf(node); anc; anc = parentOf(anc)) {
        if (anc.nodeType === 1 && matchChainAt(anc, steps, index - 1, scope)) return true;
    }
    return false;
}

const matchesParsed = (node, branches, scope) => branches.some((steps) => matchChainAt(node, steps, steps.length - 1, scope));

/** Match a node (from domDouble or an ElementStub double) against the supported selector grammar. */
export function matchSelector(node, selector, scope = node) {
    if (!node || node.nodeType !== 1 || !selector) return false;
    const branches = parseSelector(selector);
    return branches ? matchesParsed(node, branches, scope ?? node) : false;
}

class Node extends Events {
    constructor(doc, tag = 'div', attrs = {}) {
        super();
        this.nodeType = 1;
        backrefs(this, ['ownerDocument', 'parent']);
        this.ownerDocument = doc;
        this.tagName = tag.toUpperCase();
        this.attrs = new Map();
        this.children = [];
        this._text = '';
        this._modal = false;
        this.dataset = createDatasetProxy(this.attrs);
        this.classes = new Set();
        const syncClasses = () => { this.attrs.set('class', [...this.classes].join(' ')); };
        this.classList = {
            add: (...names) => {
                if (!names.length) return;
                names.forEach((n) => this.classes.add(n));
                syncClasses();
            },
            remove: (...names) => {
                let changed = false;
                for (const n of names) if (this.classes.delete(n)) changed = true;
                if (changed) syncClasses();
            },
            contains: (n) => this.classes.has(n),
            toggle: (n, force) => {
                const on = force === undefined ? !this.classes.has(n) : Boolean(force);
                const had = this.classes.has(n);
                if (on) this.classes.add(n); else this.classes.delete(n);
                if (on !== had) syncClasses();
                return on;
            },
        };
        for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
        this.css = new Map();
        this.style = { setProperty: (key, value) => this.css.set(key, value), removeProperty: (key) => this.css.delete(key),
            getPropertyValue: (key) => this.css.get(key) ?? '' };
        this.rect = { left: 0, top: 0, right: 100, bottom: 30, width: 100, height: 30 };
    }
    get localName() { return this.tagName.toLowerCase(); }
    get parentElement() { return this.parent; }
    get isConnected() { return this.parent ? this.parent.isConnected : this === this.ownerDocument.body; }
    get className() { return this.attrs.get('class') ?? ''; }
    set className(value) { this.setAttribute('class', String(value ?? '')); }
    get hidden() { return this.attrs.has('hidden'); }
    set hidden(value) { if (value) this.attrs.set('hidden', ''); else this.attrs.delete('hidden'); }
    get disabled() { return this.attrs.has('disabled'); }
    set disabled(value) { if (value) this.attrs.set('disabled', ''); else this.attrs.delete('disabled'); }
    get open() { return this.attrs.has('open'); }
    set open(value) { if (value) this.attrs.set('open', ''); else { this._modal = false; this.attrs.delete('open'); } }
    get tabIndex() {
        if (this.hasAttribute('tabindex')) { const n = Number.parseInt(this.getAttribute('tabindex'), 10); return Number.isNaN(n) ? 0 : n; }
        return ['BUTTON', 'INPUT', 'SELECT', 'TEXTAREA', 'A', 'SUMMARY', 'IFRAME'].includes(this.tagName) ? 0 : -1;
    }
    set tabIndex(value) { this.setAttribute('tabindex', String(Number(value) || 0)); }
    get id() { return this.attrs.get('id') || ''; }
    set id(value) { this.attrs.set('id', String(value)); }
    get nodeValue() { return this.nodeType === 3 ? this._text : null; }
    set nodeValue(value) { if (this.nodeType === 3) this._text = String(value ?? ''); }
    get data() { return this.nodeType === 3 ? this._text : undefined; }
    set data(value) { if (this.nodeType === 3) this._text = String(value ?? ''); }
    get textContent() { return this._text + this.children.map((child) => child.textContent).join(''); }
    set textContent(value) { for (const child of [...this.children]) this.removeChild(child); this._text = String(value ?? ''); }
    set innerHTML(value) {
        // A document made with `parseHtml` builds the markup into nodes, as a browser would (appendHtml below).
        for (const child of [...this.children]) this.removeChild(child);
        this._text = '';
        this.html = String(value);
        if (this.ownerDocument?.parseHtml) appendHtml(this, this.html);
    }
    get innerHTML() { return this.html || ''; }
    insertAdjacentHTML(where, html) {  // the two places inside the element: 'afterbegin', else at its end
        const before = where === 'afterbegin' ? this.children[0] || null : null;
        for (const child of [...appendHtml(new Node(this.ownerDocument), html).children]) this.insertBefore(child, before);
    }
    setAttribute(key, value) {
        const name = normAttr(key);
        if (name === 'class') {
            const text = String(value ?? '');
            this.classes = new Set(text.split(/\s+/).filter(Boolean));
            this.attrs.set('class', text);
            return;
        }
        this.attrs.set(name, String(value));
    }
    getAttribute(key) { return this.attrs.get(normAttr(key)) ?? null; }
    hasAttribute(key) { return this.attrs.has(normAttr(key)); }
    removeAttribute(key) {
        const name = normAttr(key);
        this.attrs.delete(name);
        if (name === 'class') this.classes.clear();
        if (name === 'open') this._modal = false;
    }
    toggleAttribute(key, force) {
        const name = normAttr(key);
        const on = force === undefined ? !this.hasAttribute(name) : Boolean(force);
        if (on) { if (!this.hasAttribute(name)) this.setAttribute(name, ''); }
        else this.removeAttribute(name);
        return on;
    }
    matches(selector, scope = this) { return matchSelector(this, selector, scope); }
    closest(selector, scope = this) { return this.matches(selector, scope) ? this : this.parent?.closest?.(selector, scope) || null; }
    showModal() { this._modal = this.tagName === 'DIALOG'; this.setAttribute('open', ''); }
    close() { this._modal = false; this.removeAttribute('open'); }
    contains(node) { return this === node || this.children.some((child) => child.contains(node)); }
    descendants() { return this.children.flatMap((child) => [child, ...child.descendants()]); }
    querySelectorAll(selector) { return this.descendants().filter((node) => node.matches(selector, this)); }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    append(...nodes) {  // a string becomes a text node, as in a browser
        for (const node of nodes) this.insertBefore(typeof node === 'string' ? this.ownerDocument.createTextNode(node) : node, null);
    }
    appendChild(node) { return this.insertBefore(node, null); }
    prepend(...nodes) { const first = this.children[0] || null; for (const node of nodes) this.insertBefore(node, first); }
    insertBefore(node, before) {
        if (node === before) return node;  // as the DOM: a node inserted before itself stays where it is
        node.parent?.removeChild(node);
        const index = before ? this.children.indexOf(before) : -1;
        if (index >= 0) this.children.splice(index, 0, node); else this.children.push(node);
        node.parent = this;
        return node;
    }
    removeChild(node) {
        const index = this.children.indexOf(node);
        if (index >= 0) this.children.splice(index, 1);
        const doc = this.ownerDocument;
        if (doc && doc.focusVisibleElement && node.contains?.(doc.focusVisibleElement)) doc.focusVisibleElement = null;
        const clearModal = (el) => { el._modal = false; for (const ch of el.children || []) clearModal(ch); };
        clearModal(node);
        node.parent = null;
    }
    remove() { this.parent?.removeChild(this); }
    before(node) { this.parent?.insertBefore(node, this); }
    after(node) { const list = this.parent?.children || []; this.parent?.insertBefore(node, list[list.indexOf(this) + 1] || null); }
    replaceWith(node) { this.parent?.insertBefore(node, this); this.remove(); }
    replaceChildren(...nodes) { for (const child of [...this.children]) this.removeChild(child); this._text = ''; this.append(...nodes); }
    get previousElementSibling() { const list = this.parent?.children || []; return list[list.indexOf(this) - 1] || null; }
    get nextElementSibling() { const list = this.parent?.children || []; return list[list.indexOf(this) + 1] || null; }
    get childNodes() { return this.children; }
    get firstElementChild() { return this.children[0] || null; }
    getClientRects() { return this.isConnected && !this.closest('[hidden]') && !this.hidden ? [this.rect] : []; }
    getBoundingClientRect() { return this.rect; }
    get offsetWidth() { return this.rect?.width ?? 0; }
    get offsetHeight() { return this.rect?.height ?? 0; }
    focus(options = {}) {
        const doc = this.ownerDocument;
        if (doc && this === doc.body) {
            doc.activeElement = this;
            doc.focusVisibleElement = null;
            return;
        }
        const focusable = !this.disabled && !this.closest('[hidden]') && (['BUTTON', 'INPUT', 'SELECT', 'TEXTAREA', 'SUMMARY', 'IFRAME'].includes(this.tagName)
            || (this.tagName === 'A' && this.attrs.has('href'))
            || this.attrs.has('tabindex')
            || (this.attrs.has('contenteditable') && this.attrs.get('contenteditable') !== 'false'));
        if (!this.isConnected || !focusable) return;
        if (doc.activeElement === this) return;
        doc.activeElement = this;
        doc.focusVisibleElement = options?.focusVisible === false ? null : this;
    }
    select() { this.selected = true; }
    click() { if (!this.disabled) this.emit('click', { target: this }); }
    dispatchEvent(event) { return !this.emit(event.type, { native: event }).defaultPrevented; }
}

/** A document with a body, focus, selection, capture listeners and a window for popup geometry. With `parseHtml` an
 *  `innerHTML` assignment builds its markup into nodes (appendHtml), for a module that queries what it wrote (a grid's
 *  cells, a strip's segments); without it the markup is only kept as the string, as before. */
export function domDouble({ parseHtml = false } = {}) {
    const doc = new Events();
    doc.parseHtml = parseHtml;
    doc.captures = new Map();
    const bubble = doc.addEventListener.bind(doc);
    doc.addEventListener = (type, listener, options) => {
        const capture = typeof options === 'object' ? Boolean(options?.capture) : Boolean(options);
        if (!capture) return bubble(type, listener, options);
        if (!doc.captures.has(type)) doc.captures.set(type, new Set());
        doc.captures.get(type).add(listener);
        return undefined;
    };
    const unbubble = doc.removeEventListener.bind(doc);
    doc.removeEventListener = (type, listener, options) => ((typeof options === 'object' ? options?.capture : options)
        ? doc.captures.get(type)?.delete(listener) : unbubble(type, listener));
    doc.ownerDocument = doc;
    doc.defaultView = Object.assign(new Events(), {
        innerWidth: 1024, innerHeight: 768,
        getComputedStyle: (node) => ({ visibility: node.visibility || 'visible', whiteSpace: 'normal', lineHeight: '20px' }),
    });
    doc.selection = null;
    doc.getSelection = () => doc.selection;
    doc.createElement = (tag) => new Node(doc, tag);
    doc.body = new Node(doc, 'body');
    doc.getElementById = (id) => doc.body.descendants().find((node) => node.id === id) || null;
    doc.querySelectorAll = (selector) => doc.body.querySelectorAll(selector);
    doc.createTextNode = (text) => Object.assign(new Node(doc, '#text'), { nodeType: 3, _text: String(text ?? '') });
    doc.activeElement = doc.body;
    doc.focusVisibleElement = null;
    return { doc, el: (tag = 'div', { className = '', attrs = {}, dataset = {}, text = '' } = {}, ...children) => {
        const node = new Node(doc, tag, attrs);
        if (className) node.className = className;
        for (const [k, v] of Object.entries(dataset)) if (v !== null && v !== undefined) node.dataset[k] = v;
        if (text) node.textContent = text;
        node.append(...children);
        return node;
    } };
}

const VOID_TAGS = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', '#39': "'", '#96': '`' };
const decodeEntities = (text) => text.replace(/&(amp|lt|gt|quot|#39|#96);/g, (_all, name) => ENTITIES[name]);

/** The markup a module writes (tags, quoted attributes, text, escapeHtmlAttr's entities) built under `parent`, as an
 *  `innerHTML` assignment would build it: `data-*` fills the dataset, an input's `value` its value, and text joins the
 *  element's own text, so `textContent` reads it (text before and after a child is not kept apart). */
export function appendHtml(parent, html) {
    const stack = [parent];
    for (const [, closing, tag, attrs, text] of String(html).matchAll(/<(\/?)([a-z][\w-]*)([^>]*)>|([^<]+)/gi)) {
        if (text !== undefined) { stack.at(-1)._text += decodeEntities(text); continue; }
        const name = tag.toLowerCase();
        if (closing) {
            const at = stack.findLastIndex((node) => node.tagName.toLowerCase() === name);
            if (at > 0) stack.length = at;
            continue;
        }
        const node = new Node(parent.ownerDocument, name);
        for (const [, key, value = ''] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
            node.setAttribute(key, decodeEntities(value));
        }
        if (name === 'input') node.value = node.getAttribute('value') ?? '';
        stack.at(-1).append(node);
        if (!VOID_TAGS.has(name)) stack.push(node);
    }
    return parent;
}

/** Install the double as the global document/window for modules that read them at call time. */
export function installDomDouble(options = {}) {
    const prior = { document: globalThis.document, window: globalThis.window, sessionStorage: globalThis.sessionStorage };
    const env = domDouble(options);
    const storage = new Map();
    globalThis.document = env.doc;
    globalThis.window = Object.assign(env.doc.defaultView, { document: env.doc, dispatchEvent() {} });
    globalThis.sessionStorage = { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, String(v)),
        removeItem: (k) => storage.delete(k) };
    return { ...env, storage, restore() { Object.assign(globalThis, prior); } };
}
