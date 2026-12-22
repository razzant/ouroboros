import './fixtures/call_modules.js';
// The call's words across a language change, through the real modules on the DOM double with the host overlay itself
// (i18n.js's translator) running over them on a small text layer: what the overlay reads, what this page says again in
// place, and what is never looked up (what a catalog, a browser, a server or the owner wrote). Every such name below
// carries ZEBRA, so one look at the missing queue shows whether any of it became a key or a key's context.
// The mounted browser lane checks the same pages against a real engine (tests/test_live_conversation_browser.py).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { domDouble, installDomDouble } from './dom_double.js';
import { applyPayload, flushMisses, setMissTransport, translateNow } from '../modules/i18n.js';
const { createCallCapsule, callPresentation } = await import('../../skills/live_conversation/ui/call_capsule.js');
const { CALL_VISUAL } = await import('../../skills/live_conversation/ui/call_aura.js');
const { CallSession } = await import('../../skills/live_conversation/ui/call.js');
const { mountCallSettings } = await import('../../skills/live_conversation/ui/call_settings.js');

// --- A text layer for the double: an element's own text is one text node, replaced whenever that text is written. ---
const TEXT = new WeakMap();
const proto = Object.getPrototypeOf(domDouble().doc.body);
function ownText(el) {
    if (!el._text) return null;
    if (!TEXT.has(el)) TEXT.set(el, { nodeType: 3, get parentElement() { return el; }, get isConnected() { return el.isConnected; },
        get nodeValue() { return el._text; }, set nodeValue(value) { el._text = String(value); } });
    return TEXT.get(el);
}
const own = name => Object.getOwnPropertyDescriptor(proto, name);
const text = own('textContent'), html = own('innerHTML');
const { replaceChildren, matches } = proto;
const reflected = name => ({ configurable: true, get() { return this.getAttribute(name) ?? ''; }, set(value) { this.setAttribute(name, value); } });
Object.defineProperties(proto, {
    textContent: { configurable: true, get: text.get, set(value) { TEXT.delete(this); text.set.call(this, value); } },
    innerHTML: { configurable: true, get: html.get, set(value) { TEXT.delete(this); html.set.call(this, value); } },
    firstChild: { configurable: true, get() { return ownText(this) || this.children[0] || null; } },
    lastChild: { configurable: true, get() { return this.children.at(-1) || ownText(this); } },
    childNodes: { configurable: true, get() { const node = ownText(this); return node ? [node, ...this.children] : this.children; } },
    title: reflected('title'),
    placeholder: reflected('placeholder'),
    options: { configurable: true, get() { return this.tagName === 'SELECT' ? this.querySelectorAll('option') : undefined; } },
    value: { configurable: true,
        get() {
            if (this.tagName === 'OPTION') return this.getAttribute('value') ?? this.textContent;
            if (this.tagName === 'SELECT' && this._value === undefined) {
                const options = this.querySelectorAll('option');
                return (options.find(option => option.hasAttribute('selected')) || options[0])?.value ?? '';
            }
            return this._value ?? '';
        },
        set(value) { if (this.tagName === 'OPTION') this.setAttribute('value', value); else this._value = String(value); } },
});
proto.replaceChildren = function (...nodes) { TEXT.delete(this); return replaceChildren.apply(this, nodes); };
// The overlay's skip roots name ids (#chat-messages): the double reads them as attributes.
proto.matches = function (selector, scope = null) { return matches.call(this, String(selector).replace(/#([\w-]+)/g, '[id="$1"]'), scope); };

function textual(doc) {
    doc.documentElement = { lang: '', dataset: {}, setAttribute() {}, removeAttribute() {} };
    doc.createTreeWalker = root => {
        const nodes = [];
        const visit = el => { const node = ownText(el); if (node) nodes.push(node); el.children.forEach(visit); };
        visit(root);
        let at = 0;
        return { nextNode: () => nodes[at++] || null };
    };
    return doc;
}

/** A language switch as the page lives it: queued misses go out (a switch clears the queue), the overlay redraws, the
 * page hears `ouro:language-changed`, and the overlay's next frame reads whatever the listeners wrote. */
async function speak(doc, env, payload) {
    await flushMisses();
    applyPayload(payload);
    env.emit('ouro:language-changed', {});
    await new Promise(resolve => setImmediate(resolve));
    translateNow(doc.body);
}
const settle = () => new Promise(resolve => setImmediate(resolve));

const REFUSED = 'The call could not start on {engine}: the engine accepted the call\'s setup, then refused its input before its '
    + 'first answer.';  // realtime_setup.py's _REFUSED_INPUT[True], the room row's phrase
const FAILURE = 'Call settings could not be read. Open this page again to retry.';
const ENGLISH = { language: 'en' };
const RU = { language: 'ru', entries: {
    Working: { text: 'Работаю' },
    'Screen on · {work}': { text: 'Экран включён · {work}' },
    'Video sharing was not allowed.': { text: 'Показ видео не разрешён.' },
    'Calls (beta) are off.': { text: 'Звонки (бета) выключены.' },
    [REFUSED]: { text: 'Звонок не начался на {engine}: движок принял настройку звонка, затем отказался от ввода.' },
    'Engine’s default model': { text: 'Модель движка по умолчанию' },
    'System default': { text: 'Системное по умолчанию' },
    '{engine}: a declared window of about {tokens} provider tokens.': { text: '{engine}: заявленное окно около {tokens} токенов провайдера.' },
    'Saved.': { text: 'Сохранено.' },
    [FAILURE]: { text: 'Настройки звонков не прочитаны. Откройте эту страницу снова.' },
} };

// --- The capsule, as call_big.test.js mounts it, with markup built into nodes. ---------------------------------------
const VOID = new Set(['path', 'rect', 'circle', 'br', 'input']);
function readable(doc) {
    const make = doc.createElement;
    const dress = (node) => {
        const css = node.css;
        node.style = Object.assign(Object.create(null), {
            setProperty: (key, value) => css.set(key, value),
            getPropertyValue: key => css.get(key) ?? '',
            removeProperty: (key) => { css.delete(key); delete node.style[key]; },
        });
        node.cloneNode = (deep = false) => {
            const copy = doc.createElement(node.tagName);
            copy.className = node.className;
            Object.assign(copy.dataset, node.dataset);
            if (deep) copy.innerHTML = node.innerHTML;
            return copy;
        };
        Object.defineProperty(node, 'innerHTML', {
            configurable: true,
            get() { return this.html || ''; },
            set(value) {
                for (const child of [...this.children]) this.removeChild(child);
                TEXT.delete(this);
                this._text = '';
                this.html = String(value);
                const stack = [this];
                for (const m of this.html.matchAll(/<(\/?)([a-zA-Z][\w-]*)((?:\s+[\w:-]+(?:="[^"]*")?)*)\s*(\/?)>|([^<]+)/g)) {
                    const [, closing, tag, attrs, selfClosing, words] = m;
                    if (words !== undefined) { if (words.trim()) stack.at(-1)._text += words; continue; }
                    if (closing) { stack.pop(); continue; }
                    const child = dress(make(tag));
                    for (const [, key, raw] of attrs.matchAll(/([\w:-]+)(?:="([^"]*)")?/g)) {
                        const value = raw ?? '';
                        if (key === 'class') child.className = value;
                        else if (key === 'hidden') child.hidden = true;
                        else if (key.startsWith('data-')) child.dataset[key.slice(5).replace(/-([a-z])/g, (_a, c) => c.toUpperCase())] = value;
                        else child.setAttribute(key, value);
                    }
                    stack.at(-1).append(child);
                    if (!selfClosing && !VOID.has(tag)) stack.push(child);
                }
            },
        });
        return node;
    };
    doc.createElement = tag => dress(make(tag));
}

function capsuleHarness() {
    const dom = installDomDouble();
    const doc = textual(dom.doc);
    readable(doc);
    globalThis.MutationObserver = class { observe() {} disconnect() {} };
    const counts = { modes: 0, intervals: 0 };
    const env = Object.assign(doc.defaultView, {
        innerWidth: 1280, innerHeight: 900, devicePixelRatio: 1,
        setTimeout: () => 0, clearTimeout() {}, setInterval: () => { counts.intervals += 1; return 1; }, clearInterval() {},
        requestAnimationFrame: () => 0, cancelAnimationFrame() {},
        matchMedia: () => ({ matches: false }), getComputedStyle: () => ({ getPropertyValue: () => '' }), performance: { now: () => 0 },
    });
    const page = doc.createElement('div');
    page.innerHTML = '<div class="chat-input-wrap"><div class="chat-attachment-preview"></div><div class="chat-text-row">'
        + '<button class="chat-attach-btn"></button><textarea id="chat-input"></textarea>'
        + '<div class="chat-send-group"><button class="chat-send-inline">Send</button></div></div></div>';
    doc.body.append(page);
    const field = page.querySelector('textarea');
    Object.assign(field, { value: '', placeholder: 'Message Ouroboros...' });
    let session = { state: 'idle', muted: false, sharing: '', activity: { working: false, label: '' }, liveSince: 0, active: false };
    const calls = [];
    const light = { heard: () => false, speaking: () => false, setMode() { counts.modes += 1; } };
    const capsule = createCallCapsule({ page, env, visual: CALL_VISUAL, light, view: () => session,
        talk: () => calls.push('talk'), mute: () => calls.push('mute'), show: kind => calls.push(`show:${kind}`),
        vision: () => ({ screen: true, camera: true }), end: () => calls.push('end'), dismiss: () => calls.push('dismiss'),
        act: () => calls.push('act') });
    return { doc, env, field, calls, counts, wrap: page.querySelector('.chat-input-wrap'), $: selector => page.querySelector(selector),
        set(facts) {
            session = { ...session, ...facts };
            session.active = ['permission', 'admission', 'preparing', 'connecting', 'live', 'reconnecting', 'closing'].includes(session.state);
            capsule.render();
            translateNow(doc.body);  // the overlay's next frame over what changed
        },
        done() { capsule.destroy(); dom.restore(); delete globalThis.MutationObserver; } };
}

test('the overlay reads the call’s fixed words; names, a server’s own sentences and the draft never reach the missing queue', async () => {
    const h = capsuleHarness();
    const sent = [];
    setMissTransport(payload => { sent.push(...payload.items); return null; });
    try {
        await speak(h.doc, h.env, RU);
        h.set({ state: 'live', liveSince: 1, activity: { working: true, label: 'Searching ZEBRA-ACTIVITY-9241' } });
        assert.equal(h.$('.call-state').textContent, 'Работаю');
        assert.equal(h.$('.call-sub').textContent, 'Searching ZEBRA-ACTIVITY-9241');  // the tool's own label
        h.set({ sharing: 'screen' });
        assert.equal(h.$('.call-sub').textContent, 'Экран включён · Searching ZEBRA-ACTIVITY-9241');
        h.set({ sharing: 'camera' });  // not translated yet: its template is the key, the label only a value
        assert.equal(h.$('.call-sub').textContent, 'Camera on · Searching ZEBRA-ACTIVITY-9241');
        // A known video error beside a running tool: the error is the line, read in this language; Working stays.
        h.set({ sharing: '', visionError: 'Video sharing was not allowed.' });
        assert.equal(h.$('.call-state').textContent, 'Работаю');
        assert.equal(h.$('.call-sub').textContent, 'Показ видео не разрешён.');
        h.field.value = 'ZEBRA draft 4419';
        // Refusals: a known host sentence reads translated; one this page does not know is shown as sent.
        h.set({ state: 'failed', visionError: '', activity: { working: false, label: '' }, code: 'calls_disabled',
            words: 'Calls (beta) are off.' });
        assert.equal(h.$('.call-state').textContent, 'Звонки (бета) выключены.');
        h.set({ code: 'engine_refused', words: 'ZEBRA-ADMISSION-6120 refused this call.' });
        assert.equal(h.$('.call-state').textContent, 'ZEBRA-ADMISSION-6120 refused this call.');
        h.set({ state: 'closed', words: '', code: 'input_refused', action: 'settings',
            detail: 'The call could not start on ZEBRA Engine 8842: the engine accepted the call\'s setup, then refused its input.',
            endingNotice: { code: 'input_refused', template: REFUSED, values: { engine: 'ZEBRA Engine 8842' } } });
        assert.match(h.$('.call-state').textContent, /^Звонок не начался на ZEBRA Engine 8842: /);
        h.set({ code: 'zebra_close', action: '', endingNotice: null, detail: 'ZEBRA-PROVIDER-5531 closed the session.' });
        assert.equal(h.$('.call-state').textContent, 'ZEBRA-PROVIDER-5531 closed the session.');
        h.set({ code: 'provider_closed', detail: 'ZEBRA-PROVIDER-7781 went away' });
        assert.equal(h.$('.call-state').textContent, 'The voice service closed the call: “ZEBRA-PROVIDER-7781 went away”');
        await speak(h.doc, h.env, ENGLISH);
        await speak(h.doc, h.env, RU);
        await flushMisses();
        const keys = sent.map(item => item.key);
        assert.doesNotMatch(JSON.stringify(sent), /zebra/i, JSON.stringify(keys));
        for (const key of ['Mute', 'End', 'Expand the call', 'Show Ouroboros your screen or camera', 'Camera on · {work}',
            'The voice service closed the call: “{detail}”']) assert.ok(keys.includes(key), key);
        assert.deepEqual(sent.find(item => item.key === 'Camera on · {work}').context.params, ['work']);
    } finally { applyPayload(ENGLISH); await flushMisses(); h.done(); }
});

test('a language change says the call’s composed words again where they stand and moves nothing else', async () => {
    const h = capsuleHarness();
    const sent = [];
    setMissTransport(payload => { sent.push(...payload.items); return null; });
    try {
        await speak(h.doc, h.env, RU);
        h.set({ state: 'live', liveSince: 1, sharing: 'camera', activity: { working: true, label: 'Searching ZEBRA-ACTIVITY-9241' } });
        h.$('.call-keyboard').click();  // the keyboard view: the field shares the call's row
        h.field.value = 'half-typed words';
        const before = { state: h.$('.call-state'), sub: h.$('.call-sub'), focus: h.doc.activeElement, dataset: { ...h.wrap.dataset },
            placeholder: h.field.placeholder, counts: { ...h.counts }, calls: [...h.calls] };
        assert.equal(before.focus, h.field);
        await speak(h.doc, h.env, ENGLISH);
        assert.equal(h.$('.call-sub').textContent, 'Camera on · Searching ZEBRA-ACTIVITY-9241');
        await speak(h.doc, h.env, RU);
        assert.equal(h.$('.call-state'), before.state);
        assert.equal(h.$('.call-state').textContent, 'Работаю');
        assert.equal(h.$('.call-sub'), before.sub);
        assert.equal(h.$('.call-sub').textContent, 'Camera on · Searching ZEBRA-ACTIVITY-9241');
        assert.equal(h.doc.activeElement, before.focus);
        assert.equal(h.field.value, 'half-typed words');
        assert.equal(h.field.placeholder, before.placeholder);
        assert.deepEqual({ ...h.wrap.dataset }, before.dataset);
        assert.deepEqual(h.counts, before.counts);  // no new light mode, no new clock
        assert.deepEqual(h.calls, before.calls);    // no Talk, Mute, Show or End
        // Saying them again is passive: the missing template was asked for once, at its render, not at every switch.
        await flushMisses();
        assert.equal(sent.filter(item => item.key === 'Camera on · {work}').length, 1);

        // The Show menu stays open, the same node, across a switch.
        h.set({ sharing: '', activity: { working: false, label: '' } });
        h.$('.call-show').click();
        const menu = h.doc.body.querySelector('.call-show-menu');
        assert.ok(menu);
        const focus = h.doc.activeElement;
        await speak(h.doc, h.env, ENGLISH);
        await speak(h.doc, h.env, RU);
        assert.equal(h.doc.body.querySelector('.call-show-menu'), menu);
        assert.equal(h.$('.call-show').getAttribute('aria-expanded'), 'true');
        assert.equal(h.doc.activeElement, focus);

        // An engine's refusal with its typed phrase: said in each language in place, its tooltip the same words.
        h.set({ state: 'closed', code: 'input_refused', action: 'settings',
            detail: 'The call could not start on ZEBRA Engine 8842: the engine accepted the call\'s setup, then refused its input.',
            endingNotice: { code: 'input_refused', template: REFUSED, values: { engine: 'ZEBRA Engine 8842' } } });
        const title = h.$('.call-state'), step = h.$('.call-action');
        const ru = title.textContent;
        assert.match(ru, /^Звонок не начался на ZEBRA Engine 8842: /);
        assert.equal(title.getAttribute('title'), ru);
        const modes = h.counts.modes;
        await speak(h.doc, h.env, ENGLISH);
        assert.equal(title.textContent, REFUSED.replace('{engine}', 'ZEBRA Engine 8842'));
        assert.equal(title.getAttribute('title'), title.textContent);
        await speak(h.doc, h.env, RU);
        assert.equal(title.textContent, ru);
        assert.equal(h.$('.call-state'), title);
        assert.equal(h.$('.call-action'), step);
        assert.equal(step.hidden, false);
        assert.equal(h.counts.modes, modes);
    } finally { applyPayload(ENGLISH); await flushMisses(); h.done(); }
});

test('a refusal’s typed phrase falls back to its English line until its translation exists', () => {
    applyPayload({ language: 'ru', entries: {} });
    try {
        const view = { state: 'closed', code: 'input_refused', action: 'settings', detail: 'English detail line.',
            endingNotice: { code: 'input_refused', template: REFUSED, values: { engine: 'Engine' } } };
        assert.equal(callPresentation(view).title, REFUSED.replace('{engine}', 'Engine'));
        assert.equal(callPresentation({ ...view, endingNotice: null }).title, 'English detail line.');
        assert.deepEqual(callPresentation(view).actions.map(action => action.path), ['skill/live_conversation']);
    } finally { applyPayload(ENGLISH); }
});

test('a closed state keeps only a well-formed typed phrase beside its English line', () => {
    const session = new CallSession({ env: { clearInterval() {}, clearTimeout() {} } });
    const close = (notice) => {
        session.state = 'live';
        session.receiveState({ type: 'state', state: 'closed', reason: 'input_refused', detail: 'English line.', action: 'settings',
            ...(notice === undefined ? {} : { notice }) });
        return session.view();
    };
    const typed = { code: 'input_refused', template: 'The call could not start on {engine}.', values: { engine: 'Engine' } };
    // Its step, Details and line stay in the room's row; the sheet keeps the phrase and the English line beside it.
    const view = close({ ...typed, step: 'open_calls', details: '1007 raw close', line: 'The call could not start on Engine.' });
    assert.deepEqual(view.endingNotice, typed);
    assert.deepEqual([view.detail, view.action], ['English line.', 'settings']);
    assert.equal(close(undefined).endingNotice, null);
    assert.equal(close('The call could not start.').endingNotice, null);
    assert.equal(close({ template: typed.template, values: typed.values }).endingNotice, null);
    assert.equal(close({ ...typed, values: { engine: 7 } }).endingNotice, null);
    const parts = { code: 'composed', parts: [{ template: 'A {x}.', values: { x: '1' } }, { template: 'B {t}.', terms: { t: { text: 'T', code: 'c' } } }] };
    assert.deepEqual(close(parts).endingNotice, { code: 'composed', parts: [{ template: 'A {x}.', values: { x: '1' } },
        { template: 'B {t}.', values: {}, terms: { t: { text: 'T', code: 'c' } } }] });
    assert.equal(close({ code: 'composed', parts: [{ template: 'A.' }, { values: {} }] }).endingNotice, null);
    session.dismiss();
    assert.equal(session.view().endingNotice, null);  // the next attempt starts with none
});

// --- Calls in Settings: the declared form, its catalog and this browser's devices. ------------------------------------
const catalog = { id: 'zebra:voice', label: 'ZEBRA Engine 8842', models: [{ id: 'zebra-model-1167', label: 'ZEBRA Realtime 5530',
    default: true, vision: true, voices: [{ id: 'zebra-voice', label: 'Zebra Voice 3310' }], honours: ['thinking'],
    thinking_levels: ['zebra-low', 'zebra-high'], notes: [['thinking', 'This model thinks before it answers.']],
    facts: { conversation_window_tokens: 80000, basis: 'provider', source: 'ZEBRA measured source 7765.' } }] };
const config = { provider: catalog.id, catalogs: [catalog], enabled: true, model: '', voice: 'zebra-gone-voice', thinking: '',
    instructions: 'ZEBRA saved instructions 9902' };

function settingsHarness() {
    const dom = installDomDouble();
    const doc = textual(dom.doc);
    doc.parseHtml = true;
    const env = Object.assign(doc.defaultView, { setTimeout: () => 0, clearTimeout() {}, requestAnimationFrame: () => 0,
        cancelAnimationFrame() {}, localStorage: { getItem: () => JSON.stringify({ camera: 'zebra-gone-camera' }), setItem() {} },
        navigator: { mediaDevices: { enumerateDevices: async () => [
            { kind: 'audioinput', deviceId: 'zebra-mic', label: 'ZEBRA Mic 2206' },
            { kind: 'audioinput', deviceId: 'mic-2', label: '' },
            { kind: 'videoinput', deviceId: 'cam-1', label: '' }] } } });
    const form = doc.createElement('form');
    form.innerHTML = '<div class="form-grid two"><input name="provider"></div>'
        + '<div class="settings-extension-actions"><button type="submit">Save</button></div>'
        + '<p class="settings-inline-note" data-extension-settings-status role="status"></p>';
    form.elements = { namedItem: name => form.querySelector(`[name="${name}"]`) };
    doc.body.append(form);
    return { doc, env, form, $: selector => form.querySelector(selector), done() { dom.restore(); } };
}

test('Calls settings keep catalog and device names as given, say their own words again in place, and leave choices and status', async () => {
    const h = settingsHarness();
    const sent = [];
    setMissTransport(payload => { sent.push(...payload.items); return null; });
    let mounted;
    try {
        await speak(h.doc, h.env, RU);
        mounted = mountCallSettings(h.form, { env: h.env, read: async () => structuredClone(config) });
        await mounted.ready;
        await settle();  // the device list
        translateNow(h.doc.body);
        const select = name => h.form.elements.namedItem(name);
        const texts = node => node.options.map(option => option.textContent);
        const device = kind => h.form.querySelector(`[data-call-device="${kind}"]`);
        for (const name of ['provider', 'model', 'voice', 'thinking']) assert.ok(select(name).hasAttribute('data-i18n-skip'), name);
        assert.deepEqual(texts(select('provider')), ['ZEBRA Engine 8842']);
        assert.deepEqual(texts(select('model')), ['Модель движка по умолчанию', 'ZEBRA Realtime 5530']);
        assert.deepEqual(texts(select('voice')), ['Engine’s default voice', 'Zebra Voice 3310', 'zebra-gone-voice (not available)']);
        assert.deepEqual(texts(select('thinking')), ['Default (zebra-low)', 'zebra-low', 'zebra-high']);
        const memory = h.$('[data-call-memory-words]');
        assert.match(memory.textContent, /^ZEBRA Engine 8842: заявленное окно около 80\s000 токенов провайдера\.$/u);
        const help = select('provider').nextElementSibling;
        assert.ok(help.hasAttribute('data-i18n-fmt'));
        assert.match(help.textContent, /^ZEBRA Engine 8842 receives call audio, the frames you show/);
        assert.deepEqual(texts(device('mic')), ['Системное по умолчанию', 'ZEBRA Mic 2206', 'Microphone 2']);
        assert.deepEqual(texts(device('camera')), ['Системное по умолчанию', 'Camera 1', 'Camera not connected']);

        // The owner is mid-edit: a choice made, words half-typed, focus in the field, the host's Save line shown.
        select('voice').value = 'zebra-voice';
        device('mic').value = 'zebra-mic';
        const instructions = select('instructions');
        instructions.value = 'ZEBRA draft 4419';
        instructions.focus();
        const status = h.$('[data-extension-settings-status]');
        status.textContent = 'Saved.';
        translateNow(h.doc.body);
        assert.equal(status.textContent, 'Сохранено.');  // the host's line: the overlay's to read
        const nodes = [select('provider'), select('voice'), memory, help, device('mic'), status];
        await speak(h.doc, h.env, ENGLISH);
        assert.deepEqual(texts(select('model')), ['Engine’s default model', 'ZEBRA Realtime 5530']);
        assert.equal(memory.textContent, 'ZEBRA Engine 8842: a declared window of about 80,000 provider tokens.');
        assert.deepEqual(texts(device('mic')), ['System default', 'ZEBRA Mic 2206', 'Microphone 2']);
        assert.equal(status.textContent, 'Saved.');
        await speak(h.doc, h.env, RU);
        assert.deepEqual(texts(select('model')), ['Модель движка по умолчанию', 'ZEBRA Realtime 5530']);
        assert.match(memory.textContent, /80\s000/u);
        assert.deepEqual(texts(device('mic')), ['Системное по умолчанию', 'ZEBRA Mic 2206', 'Microphone 2']);
        assert.equal(status.textContent, 'Сохранено.');
        assert.deepEqual([select('voice').value, device('mic').value, instructions.value], ['zebra-voice', 'zebra-mic', 'ZEBRA draft 4419']);
        assert.equal(h.doc.activeElement, instructions);
        assert.deepEqual([select('provider'), select('voice'), h.$('[data-call-memory-words]'), select('provider').nextElementSibling,
            device('mic'), h.$('[data-extension-settings-status]')], nodes);
        assert.equal(h.form.dataset.extensionSettingsBlocked, undefined);
        await flushMisses();
        const keys = sent.map(item => item.key);
        assert.doesNotMatch(JSON.stringify(sent), /zebra/i, JSON.stringify(keys));
        for (const key of ['Engine', 'Engine’s default voice', '{value} (not available)', 'Default ({level})',
            'This model thinks before it answers.', 'Microphone {number}', 'Camera {number}', 'Camera not connected', 'Test camera'])
            assert.ok(keys.includes(key), key);
        assert.deepEqual(sent.find(item => item.key === '{value} (not available)').context.params, ['value']);
        await speak(h.doc, h.env, { language: 'ru', entries: {
            'Microphone {n}': { text: 'Микрофон {n}', provenance: 'owner' },
            'Camera {n}': { text: 'Камера {n}' }, 'Camera {number}': { text: 'Камера №{number}', provenance: 'owner' },
            'zebra-low': { text: 'Would replace an arbitrary label.' },
        } });
        assert.deepEqual(texts(device('mic')), ['System default', 'ZEBRA Mic 2206', 'Микрофон 2']);
        assert.deepEqual(texts(device('camera')), ['System default', 'Камера №1', 'Camera not connected']);
        assert.deepEqual(texts(select('thinking')), ['Default (zebra-low)', 'zebra-low', 'zebra-high']);
    } finally { applyPayload(ENGLISH); await flushMisses(); mounted?.dispose(); h.done(); }
});

test('the stock thinking words show existing translations without changing their submitted values', async () => {
    const h = settingsHarness();
    setMissTransport(() => null);
    const stocked = { ...catalog, models: [{ ...catalog.models[0], thinking_levels: ['low', 'high'] }] };
    const mounted = mountCallSettings(h.form, { env: h.env,
        read: async () => structuredClone({ ...config, catalogs: [stocked], thinking: 'high' }) });
    try {
        await mounted.ready;
        const select = h.form.elements.namedItem('thinking');
        await speak(h.doc, h.env, { language: 'ru', entries: {
            'Default (low)': { text: 'Низкий по умолчанию' }, low: { text: 'Низкий' }, high: { text: 'Высокий' },
        } });
        assert.deepEqual(select.options.map(option => option.textContent), ['Низкий по умолчанию', 'Низкий', 'Высокий']);
        assert.deepEqual(select.options.map(option => option.value), ['', 'low', 'high']);
        assert.equal(select.value, 'high');
    } finally { applyPayload(ENGLISH); await flushMisses(); mounted.dispose(); h.done(); }
});

test('a translation pinned to one Calls select answers our own option word there, through a language change', async () => {
    const h = settingsHarness();
    setMissTransport(() => null);
    const scoped = { language: 'ru', entries: {
        'System default': { text: 'Системное по умолчанию' },
        'System default\u001f[data-call-device="mic"]': { text: 'Микрофон системы', provenance: 'owner' },
        'Engine’s default voice\u001f[name="voice"]': { text: 'Голос движка', provenance: 'owner' },
    } };
    let mounted;
    try {
        await speak(h.doc, h.env, scoped);
        mounted = mountCallSettings(h.form, { env: h.env, read: async () => structuredClone(config) });
        await mounted.ready;
        await settle();  // the device list
        const first = node => node.options[0].textContent;
        const device = kind => h.form.querySelector(`[data-call-device="${kind}"]`);
        const voice = h.form.elements.namedItem('voice');
        assert.deepEqual([first(device('mic')), first(device('camera')), first(voice)],
            ['Микрофон системы', 'Системное по умолчанию', 'Голос движка']);
        await speak(h.doc, h.env, ENGLISH);
        assert.deepEqual([first(device('mic')), first(voice)], ['System default', 'Engine’s default voice']);
        await speak(h.doc, h.env, scoped);
        assert.deepEqual([first(device('mic')), first(device('camera')), first(voice)],
            ['Микрофон системы', 'Системное по умолчанию', 'Голос движка']);
    } finally { applyPayload(ENGLISH); await flushMisses(); mounted?.dispose(); h.done(); }
});

test('a Calls form kept for Back says a word scoped to its page again when that page returns', async () => {
    const h = settingsHarness();
    setMissTransport(() => null);
    let reads = 0, scans = 0;
    const enumerate = h.env.navigator.mediaDevices.enumerateDevices;
    h.env.navigator.mediaDevices.enumerateDevices = () => { scans += 1; return enumerate(); };
    const section = h.doc.createElement('div'), level = h.doc.createElement('section');
    section.id = 'page-skills';
    level.dataset.settingsPage = 'skill/live_conversation';
    level.append(h.form); section.append(level); h.doc.body.append(section);
    let mounted;
    try {
        await speak(h.doc, h.env, ENGLISH);
        mounted = mountCallSettings(h.form, { env: h.env, read: async () => { reads += 1; return structuredClone(config); } });
        await mounted.ready;
        await settle();  // the device list
        const device = kind => h.form.querySelector(`[data-call-device="${kind}"]`);
        const first = kind => device(kind).options[0].textContent;
        const shown = path => h.env.emit('ouro:settings-page-shown', { detail: { path } });
        device('mic').value = 'zebra-mic';
        device('mic').focus();
        level.remove();  // Back holds the page aside: the same nodes, with their bindings
        await speak(h.doc, h.env, { language: 'ru', entries: {
            'System default': { text: 'Системное по умолчанию' },
            'System default\u001f#page-skills [data-call-device="mic"]': { text: 'Микрофон системы', provenance: 'owner' },
        } });
        assert.equal(first('mic'), 'Системное по умолчанию');  // nothing scoped to its page can answer out there
        section.append(level);
        shown('accounts');
        assert.equal(first('mic'), 'Системное по умолчанию');
        shown('skill/live_conversation');
        assert.deepEqual([first('mic'), first('speaker')], ['Микрофон системы', 'Системное по умолчанию']);
        assert.deepEqual([device('mic').value, h.doc.activeElement === device('mic'), reads, scans],
            ['zebra-mic', true, 1, 1]);
    } finally { applyPayload(ENGLISH); await flushMisses(); mounted?.dispose(); h.done(); }
});

test('an unread Calls form stays blocked through a language change: nothing is painted over its failure line', async () => {
    const h = settingsHarness();
    setMissTransport(() => null);
    let mounted;
    try {
        mounted = mountCallSettings(h.form, { env: h.env, read: async () => { throw new Error('ZEBRA read failure'); } });
        await mounted.ready;
        const status = h.$('[data-extension-settings-status]');
        assert.equal(status.textContent, FAILURE);
        await speak(h.doc, h.env, RU);
        assert.equal(status.textContent, RU.entries[FAILURE].text);  // read by the overlay, never rewritten here
        await speak(h.doc, h.env, ENGLISH);
        assert.equal(status.textContent, FAILURE);
        assert.equal(h.form.dataset.extensionSettingsBlocked, '1');
        assert.equal(h.$('button[type="submit"]').disabled, true);
        assert.ok(h.$('.form-grid').querySelectorAll('input, select, textarea').every(field => field.disabled));
        assert.equal(h.$('[data-call-devices]'), null);
    } finally { applyPayload(ENGLISH); await flushMisses(); mounted?.dispose(); h.done(); }
});

// --- A saved model the engine no longer offers: the host's typed refusal at Talk (contracts/realtime.py). ----------------
// The bodies the real doors answer, pinned by tests/test_realtime_room_server.py (Talk) and
// tests/test_live_conversation_config.py (the Calls Save).
const MODEL_GONE = JSON.parse(readFileSync(new URL('./fixtures/model_unavailable_refusal.json', import.meta.url), 'utf8'));
const GONE = MODEL_GONE.talk.body;
const GONE_RU = 'Модели {model} нет в каталоге этого движка';

/** A session whose admission POST answers `open()`'s error: just enough page for `start()` to reach the door. */
function admissionSession(open) {
    const tracks = [Object.assign(new EventTarget(), { enabled: true, stop() {} })];
    const media = { getTracks: () => tracks, getAudioTracks: () => tracks };
    class AudioContext {
        constructor() { this.sampleRate = 48000; this.destination = {}; }
        get audioWorklet() { return { addModule: async () => {} }; }
        resume() { return Promise.resolve(); }
        close() { return Promise.resolve(); }
        createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    }
    class AudioWorkletNode {
        constructor() { this.port = { postMessage() {}, close() {} }; }
        connect() {}
        disconnect() {}
    }
    const env = { isSecureContext: true, navigator: { mediaDevices: { getUserMedia: async () => media } },
        AudioContext, AudioWorkletNode, WebSocket: class {}, crypto: { randomUUID: () => 'call-request' },
        setTimeout: () => 0, clearTimeout() {}, clearInterval() {} };
    const session = new CallSession({ chatId: 71, env, socket: () => ({}), model: () => ({ vision: false }), open: async () => open() });
    const start = session.start.bind(session);
    // The shared page lease reads the page environment, as the session does; the test's globals come back after.
    session.start = async (...args) => {
        const prior = { navigator: Object.getOwnPropertyDescriptor(globalThis, 'navigator'),
            secure: Object.getOwnPropertyDescriptor(globalThis, 'isSecureContext') };
        Object.defineProperty(globalThis, 'navigator', { configurable: true, value: env.navigator });
        globalThis.isSecureContext = true;
        try { return await start(...args); } finally {
            for (const [name, descriptor] of [['navigator', prior.navigator], ['isSecureContext', prior.secure]]) {
                if (descriptor) Object.defineProperty(globalThis, name, descriptor); else delete globalThis[name];
            }
        }
    };
    return session;
}
const refusedWith = body => () => { throw Object.assign(new Error(body.error), { status: 409, body }); };

test('a refused Talk keeps the door’s code and English and its typed phrase only when it is well formed', async () => {
    const admitted = async body => {
        const session = admissionSession(refusedWith(body));
        try { await session.start(); return session.view(); } finally { session.stop(); }
    };
    const view = await admitted(GONE);
    assert.deepEqual([view.state, view.code, view.words], ['failed', 'model_unavailable', GONE.error]);
    assert.deepEqual(view.endingNotice, GONE.notice);
    // Anything else the door says is its English alone: no phrase, and nothing of it becomes one.
    for (const notice of [undefined, 'a sentence', { template: GONE.notice.template, values: GONE.notice.values },
        { ...GONE.notice, values: { model: 7 } }, { ...GONE.notice, template: 'Unknown engine {model}' },
        { code: 'unknown', parts: [{ template: 'Unrecognized {model}', values: GONE.notice.values }] }]) {
        const plain = await admitted({ ...GONE, ...(notice === undefined ? { notice: undefined } : { notice }) });
        assert.deepEqual([plain.code, plain.words, plain.endingNotice], ['model_unavailable', GONE.error, null], JSON.stringify(notice));
    }
    const other = await admitted({ ok: false, code: 'calls_disabled', error: 'Calls (beta) are off.' });
    assert.deepEqual([other.code, other.words, other.endingNotice], ['calls_disabled', 'Calls (beta) are off.', null]);
    assert.equal((await admitted({ ...GONE, code: 'other_refusal' })).endingNotice, null);
});

test('Talk says a saved model the engine no longer offers in the reader’s language, the model as written, and offers Try again as before', async () => {
    const view = { state: 'failed', code: GONE.code, words: GONE.error, endingNotice: GONE.notice };
    const step = presented => presented.actions.map(action => [action.kind, action.label, action.path]);
    // English: the phrase is the door's sentence, unchanged. The next step is the one every refusal without a table entry
    // had before the typed phrase: Try again, pressed by the owner (the table sends no one to Settings on its own).
    assert.equal(callPresentation(view).title, GONE.error);
    assert.deepEqual(step(callPresentation(view)), [['retry', 'Try again', undefined]]);
    // Without the phrase the same refusal keeps its English and the same step.
    assert.equal(callPresentation({ ...view, endingNotice: null }).title, GONE.error);
    assert.deepEqual(step(callPresentation({ ...view, endingNotice: null })), [['retry', 'Try again', undefined]]);
    // A server that does send its own next step still wins.
    assert.deepEqual(step(callPresentation({ ...view, action: 'settings' })).map(([kind]) => kind), ['settings']);

    const h = capsuleHarness();
    const sent = [];
    setMissTransport(payload => { sent.push(...payload.items); return null; });
    try {
        await speak(h.doc, h.env, { language: 'ru', entries: {} });
        h.set(view);
        const title = h.$('.call-state');
        assert.equal(title.textContent, GONE.error, 'an untranslated template says its English');
        await flushMisses();
        // The template is offered for translation, with its slot's name; the model never is.
        assert.deepEqual(sent.filter(item => item.key === GONE.notice.template).map(item => item.context.params), [['model']]);
        assert.doesNotMatch(JSON.stringify(sent), /zebra/i);
        assert.equal(sent.some(item => item.key === GONE.error), false);

        await speak(h.doc, h.env, { language: 'ru', entries: { [GONE.notice.template]: { text: GONE_RU } } });
        assert.equal(h.$('.call-state'), title, 'said again in place');
        assert.equal(title.textContent, GONE_RU.replace('{model}', GONE.notice.values.model));
        assert.equal(title.getAttribute('title'), title.textContent);
        await speak(h.doc, h.env, ENGLISH);
        assert.equal(title.textContent, GONE.error);
        // Changing the language only said the words again: nothing acted. The owner's own press is the one retry.
        const retry = h.$('.call-action');
        assert.equal(retry.textContent, 'Try again');
        assert.deepEqual(h.calls, []);
        retry.click();
        assert.deepEqual(h.calls, ['act']);

        // A refusal the host does not word stays the door's English in any language, never looked up.
        await speak(h.doc, h.env, { language: 'ru', entries: { [GONE.notice.template]: { text: GONE_RU } } });
        h.set({ code: 'engine_refused', words: 'ZEBRA-ADMISSION-6120: zebra-gone-4417 is not in this engine\'s catalog',
            endingNotice: null });
        assert.equal(h.$('.call-state').textContent, 'ZEBRA-ADMISSION-6120: zebra-gone-4417 is not in this engine\'s catalog');
        await flushMisses();
        assert.doesNotMatch(JSON.stringify(sent), /zebra/i);
    } finally { applyPayload(ENGLISH); await flushMisses(); h.done(); }
});

// The host's other fixed admission sentences (tests/test_realtime_room_server.py pins these bodies to the call door).
const REFUSALS = JSON.parse(readFileSync(new URL('./fixtures/call_refusals.json', import.meta.url), 'utf8'));
const ADMISSION = REFUSALS.admission;

test('a host sentence reads in the reader’s language from an earlier core’s bare response and from a typed one', async () => {
    // The bare rows: what an earlier core sends (tests/test_live_conversation_config.py pins them to their producers).
    const { calls_disabled, credential, unavailable } = ADMISSION;
    const rows = [...[calls_disabled, credential, unavailable].map(({ code, error }) => ({ code, words: error })),
        ...Object.values(REFUSALS.bare)];
    const sentenceOf = row => row.words ?? row.detail;
    const said = (row, endingNotice) => callPresentation({ state: row.words ? 'failed' : 'closed', ...row, endingNotice }).title;
    setMissTransport(() => null);
    try {
        const entries = Object.fromEntries(rows.map((row, at) => [sentenceOf(row), { text: `Перевод ${at}` }]));
        applyPayload({ language: 'ru', entries });
        for (const [at, row] of rows.entries()) {
            const typed = { code: row.code, template: sentenceOf(row), values: {} };
            assert.deepEqual([said(row, null), said(row, typed)], [`Перевод ${at}`, `Перевод ${at}`], sentenceOf(row));
        }
        applyPayload({ language: 'ru', entries: {} });
        for (const row of rows) assert.equal(said(row, null), sentenceOf(row), 'untranslated: exactly the English sent');
    } finally { applyPayload(ENGLISH); await flushMisses(); }
});

test('a refused Talk says each fixed host sentence from its template, the values as written', async () => {
    const h = capsuleHarness();
    const sent = [];
    setMissTransport(payload => { sent.push(...payload.items); return null; });
    const refused = async body => {
        const session = admissionSession(refusedWith(body));
        try { await session.start(); return session.view(); } finally { session.stop(); }
    };
    const title = () => h.$('.call-state').textContent;
    try {
        await speak(h.doc, h.env, { language: 'ru', entries: {} });
        for (const body of Object.values(ADMISSION)) {
            const view = await refused(body);
            assert.deepEqual([view.code, view.endingNotice], [body.code, body.notice]);
            h.set(view);
            assert.equal(title(), body.error, 'untranslated: exactly the door’s English');
        }
        const { replacement } = ADMISSION, key = replacement.notice.template;
        await speak(h.doc, h.env, { language: 'ru', entries: { [key]: { text: '{skill} обновляется.' } } });
        h.set(await refused(replacement));
        assert.equal(title(), 'fixture обновляется.');
        await speak(h.doc, h.env, { language: 'ru', entries: { [key]: { text: '' } } });
        assert.equal(title(), replacement.error, 'an empty translation keeps the English');
        await flushMisses();
        for (const body of Object.values(ADMISSION)) assert.ok(sent.some(item => item.key === body.notice.template), body.code);
        assert.doesNotMatch(JSON.stringify(sent), /fixture/);
    } finally { applyPayload(ENGLISH); await flushMisses(); h.done(); }
});

test('a closed call says its typed host sentence in the reader’s language, the owner’s own End included', () => {
    // A closing carries the same kind of typed sentence (realtime_setup.sheet_sentence).
    const { notice, error } = ADMISSION.replacement;
    applyPayload({ language: 'ru', entries: { [notice.template]: { text: '{skill} обновляется.' } } });
    try {
        for (const code of ['finished', 'call_ended']) {
            const view = { state: 'closed', code, detail: error, endingNotice: notice };
            assert.equal(callPresentation(view).title, 'fixture обновляется.', code);
            assert.equal(callPresentation({ ...view, endingNotice: null }).title, error, code);
        }
    } finally { applyPayload(ENGLISH); }
});
