// A declarative extension settings form used to render the bare schema: every
// select showed its FIRST option and every text field was empty, so pressing
// Save posted that blank form over the stored values (the bundled Telegram
// skill unbound its owner chat id that way). The host now reads the current
// values from the same route it posts to; these pin the outcomes of that read
// against the real renderer. A route without a GET (404/405) cannot say what is
// stored (#1552): its form starts locked until the owner chooses Edit anyway.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { callModelRefusal } from '../modules/host_notice_text.js';
import { applyPayload, flushMisses, setMissTransport } from '../modules/i18n.js';
import { readExtensionFormValues, renderExtensionSettingsSections } from '../modules/settings_extension_forms.js';
import { settingsPageFor } from '../modules/settings_pages.js';

const UNREADABLE_NOTE = 'Current values could not be read; Save is disabled so it does not overwrite them. '
    + 'Open this page again to retry.';
const UNAVAILABLE_NOTE = 'Current values are unavailable. These are defaults. Sending this form may change saved settings.';

const FORM = {
    type: 'form',
    id: 'settings-form',
    route: 'save',
    submit_label: 'Save',
    fields: [
        {
            name: 'mode', label: 'Mode', type: 'select', default: 'safe',
            options: [{ label: 'Safe', value: 'safe' }, { label: 'Fast', value: 'fast' }],
        },
        { name: 'chat_id', label: 'Chat ID', type: 'text' },
        { name: 'token', label: 'Token', type: 'password' },
    ],
};

const sections = (component = FORM) => [{
    skill: 'demo', section_id: 'config', key: 'demo:config', title: 'Demo', render: { components: [component] },
}];

/** Minimal render target: the renderer only writes innerHTML and binds forms. */
function fakeHost() {
    const host = { innerHTML: '', querySelectorAll: () => [] };
    return { host, root: { querySelector: (sel) => (sel === '#extension-settings-sections' ? host : null) } };
}

function stubFetch(handler) {
    const calls = [];
    const prior = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
        calls.push({ url, init });
        return handler(url, init);
    };
    return { calls, restore: () => { globalThis.fetch = prior; } };
}

const jsonResponse = (body, status = 200) => ({
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
});

async function render(handler, { component = FORM, isCurrent } = {}) {
    const { host, root } = fakeHost();
    const fetcher = stubFetch(handler);
    try {
        await renderExtensionSettingsSections(root, sections(component), isCurrent ? { isCurrent } : undefined);
    } finally {
        fetcher.restore();
    }
    return { html: host.innerHTML, calls: fetcher.calls };
}

test('(a) a stored document hydrates the form, and a password never comes back', async () => {
    const { html, calls } = await render(() => jsonResponse({ mode: 'fast', chat_id: '42', token: 'leaked-secret' }));

    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/api/extensions/demo/save');
    assert.ok(!calls[0].init?.method, 'the hydration read is a plain GET on the POST route');
    assert.match(html, /<option value="fast" selected>Fast<\/option>/);
    assert.doesNotMatch(html, /<option value="safe" selected>/);
    assert.match(html, /name="chat_id"[^>]* value="42"/);
    // Passwords are never hydrated by renderSafeField; nothing may leak into the DOM.
    assert.doesNotMatch(html, /leaked-secret/);
    assert.match(html, /type="submit">Save<\/button>/);
    assert.doesNotMatch(html, /data-extension-settings-blocked/);
    assert.doesNotMatch(html, new RegExp(UNREADABLE_NOTE.slice(0, 30)));
});

test('(b) a route with no GET handler reads as UNKNOWN: defaults shown locked, Save withheld until Edit anyway', async () => {
    for (const status of [404, 405]) {
        const { html } = await render(() => jsonResponse({ error: 'nope' }, status));
        assert.match(html, /data-extension-settings-blocked="1"/, `status ${status}`);
        assert.ok(html.includes(`data-extension-settings-read data-tone="warn">${UNAVAILABLE_NOTE}</div>`), `status ${status}`);
        assert.ok(html.indexOf(UNAVAILABLE_NOTE) < html.indexOf('name="mode"'), 'the warning comes before the values it qualifies');
        // The declared defaults are shown, never as the owner's values: every field is locked.
        assert.match(html, /<select class="ui-control" name="mode"[^>]* disabled>/, `status ${status}`);
        assert.match(html, /name="chat_id"[^>]* value="" disabled>/, `status ${status}`);
        assert.match(html, /type="submit" disabled>Save<\/button>/, `status ${status}`);
        assert.match(html, /type="button" data-extension-settings-edit-anyway>Edit anyway<\/button>/, `status ${status}`);
        assert.doesNotMatch(html, new RegExp(UNREADABLE_NOTE.slice(0, 30)), `status ${status}`);
    }
});

test('a successful empty object is a real empty document, and an action with fields is read like a form', async () => {
    const { html } = await render(() => jsonResponse({}));
    assert.match(html, /<option value="safe" selected>Safe<\/option>/);
    assert.match(html, /type="submit">Save<\/button>/);
    assert.doesNotMatch(html, /data-extension-settings-blocked|data-extension-settings-read|Edit anyway/);

    // `action` with fields is configuration too: no GET handler is the same unknown, not "stateless".
    const action = await render(() => jsonResponse({}, 405), { component: { ...FORM, type: 'action', submit_label: 'Apply' } });
    assert.equal(action.calls.length, 1);
    assert.match(action.html, /type="submit" disabled>Apply<\/button>/);
    assert.match(action.html, /Edit anyway/);
});

test('a fieldless action is never read and stays a plain enabled button', async () => {
    const { html, calls } = await render(() => jsonResponse({}, 405), {
        component: { type: 'action', id: 'refresh', route: 'refresh', label: 'Refresh status' },
    });
    assert.deepEqual(calls, [], 'an action route is a side effect, never probed');
    assert.match(html, /type="submit">Refresh status<\/button>/);
    assert.doesNotMatch(html, /data-extension-settings-blocked|data-extension-settings-read|Edit anyway/);
});

test('(c) an unreadable read disables Save and says why, in the shared warn tone', async () => {
    const unreadable = [
        ['5xx', () => jsonResponse({}, 500)],
        ['other 4xx', () => jsonResponse({}, 403)],
        ['non-JSON body', () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('not json'); } })],
        ['non-object body', () => jsonResponse([1, 2, 3])],
        ['network error', () => { throw new TypeError('Failed to fetch'); }],
    ];
    for (const [label, handler] of unreadable) {
        const { html } = await render(handler);
        assert.match(html, /data-extension-settings-blocked="1"/, label);
        assert.match(html, /type="submit" disabled>Save<\/button>/, label);
        assert.match(html, /data-extension-settings-status data-tone="warn">/, label);
        assert.ok(html.includes(UNREADABLE_NOTE), label);
        // The form still renders, but defaults cannot start a draft before a successful read.
        assert.match(html, /<option value="safe" selected>Safe<\/option>/, label);
        assert.match(html, /<select class="ui-control" name="mode"[^>]* disabled>/, label);
        assert.match(html, /name="chat_id"[^>]* value="" disabled>/, label);
        assert.match(html, /name="token"[^>]* value="" disabled/, label);
        assert.doesNotMatch(html, /Edit anyway|data-extension-settings-read/, label);
    }
});

test('the page retries a failed first field read when shown again', async () => {
    const { host, root } = fakeHost();
    host.contains = () => false;
    const container = { ...root, replaceChildren(node) { node.parentElement = this; } };
    host.remove = () => { host.parentElement = null; };
    const path = 'skill/demo', win = new EventTarget();
    const prior = { window: globalThis.window, document: globalThis.document };
    Object.assign(globalThis, { window: win, document: { createElement: () => host, activeElement: null } });
    let reads = 0, page;
    const fetcher = stubFetch((url, init) => {
        assert.notEqual(init?.method, 'POST');
        if (url === '/api/extensions') return jsonResponse({ live: { settings_sections: sections() } });
        assert.equal(url, '/api/extensions/demo/save');
        return ++reads === 1 ? jsonResponse({}, 500) : jsonResponse({ mode: 'fast', chat_id: 'stored' });
    });
    try {
        page = await settingsPageFor(path).mount(container, { path, ctx: { onScreen: () => true } });
        assert.match(host.innerHTML, /type="submit" disabled>Save/);
        assert.equal(page.unsaved(), false);
        win.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path, place: 'skills' } }));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(reads, 2);
        assert.match(host.innerHTML, /name="chat_id"[^>]* value="stored"/);
        assert.match(host.innerHTML, /type="submit">Save/);
        assert.doesNotMatch(host.innerHTML, /data-extension-settings-blocked| value="stored" disabled/);
    } finally {
        page?.unmount();
        fetcher.restore();
        Object.assign(globalThis, prior);
    }
});

test('a stale load never overwrites a newer render', async () => {
    const { html, calls } = await render(() => jsonResponse({ mode: 'fast' }), { isCurrent: () => false });
    assert.equal(calls.length, 1, 'the read still happens; only the write is withheld');
    assert.equal(html, '');
});

test('a component without a usable route is never read from', async () => {
    const { html, calls } = await render(() => jsonResponse({}), {
        component: { ...FORM, route: '../escape' },
    });
    assert.deepEqual(calls, []);
    assert.match(html, /Invalid extension settings route/);
});

test('readExtensionFormValues classifies every outcome of the read', async () => {
    const outcomes = [
        [jsonResponse({ mode: 'fast' }), { values: { mode: 'fast' }, read: 'ok' }],
        [jsonResponse({}), { values: {}, read: 'ok' }],
        [jsonResponse({}, 404), { values: {}, read: 'unsupported' }],
        [jsonResponse({}, 405), { values: {}, read: 'unsupported' }],
        [jsonResponse({}, 500), { values: {}, read: 'failed' }],
        [jsonResponse(null), { values: {}, read: 'failed' }],
    ];
    for (const [response, expected] of outcomes) {
        const fetcher = stubFetch(() => response);
        try {
            assert.deepEqual(await readExtensionFormValues('demo', 'save'), expected);
        } finally {
            fetcher.restore();
        }
    }
});

/** One rendered form as the handlers see it: its controls, named fields and listeners (no layout). */
function formDouble(fieldNames) {
    const control = (extra = {}) => ({
        disabled: true, dataset: {}, textContent: '', listeners: {},
        addEventListener(type, fn) { this.listeners[type] = fn; }, ...extra,
    });
    const inputs = Object.fromEntries(fieldNames.map((name) => [name, control({ name, value: `typed ${name}` })]));
    const parts = {
        '[data-extension-settings-edit-anyway]': control({ disabled: false }),
        'button[type="submit"]': control(),
        '[data-extension-settings-read]': control(),
        '[data-extension-settings-status]': control(),
    };
    const form = control({
        dataset: { extensionSettingsKey: 'demo:config:settings-form', skill: 'demo', route: 'save', extensionSettingsBlocked: '1' },
        elements: { namedItem: (name) => inputs[name] || null },
        querySelector: (selector) => parts[selector] || null,
    });
    return { form, inputs, parts };
}

test('Edit anyway is the owner\'s explicit choice: it unlocks the form, and only then does Save send every field', async () => {
    const component = { ...FORM, fields: [...FORM.fields, { name: 'fixed', label: 'Fixed', type: 'text', disabled: true }] };
    const { form, inputs, parts } = formDouble(['mode', 'chat_id', 'token', 'fixed']);
    const host = { innerHTML: '', querySelectorAll: (selector) => (selector === '[data-extension-settings-form]' ? [form] : []) };
    const root = { querySelector: (selector) => (selector === '#extension-settings-sections' ? host : null) };
    const posts = [];
    const fetcher = stubFetch((url, init) => {
        if (init?.method === 'POST') { posts.push(JSON.parse(init.body)); return jsonResponse({}); }
        return jsonResponse({ error: 'Method Not Allowed' }, 405);   // a POST-only legacy route
    });
    try {
        await renderExtensionSettingsSections(root, sections(component));
        await form.listeners.submit({ preventDefault() {} });
        assert.deepEqual(posts, [], 'locked: Save sends nothing before the owner chooses');

        const editAnyway = parts['[data-extension-settings-edit-anyway]'];
        editAnyway.listeners.click({ currentTarget: editAnyway });
        assert.deepEqual(Object.fromEntries(Object.entries(inputs).map(([name, input]) => [name, input.disabled])),
            { mode: false, chat_id: false, token: false, fixed: true }, 'a field the schema disables stays disabled');
        assert.equal(parts['button[type="submit"]'].disabled, false);
        assert.equal(editAnyway.disabled, true);
        assert.equal(form.dataset.extensionSettingsBlocked, undefined);
        const note = parts['[data-extension-settings-read]'];
        assert.equal(note.textContent, 'You chose to edit without reading the saved values. Review every field before sending.');
        assert.equal(note.dataset.tone, 'warn');

        await form.listeners.submit({ preventDefault() {} });
        assert.deepEqual(posts, [{ mode: 'typed mode', chat_id: 'typed chat_id', token: 'typed token', fixed: 'typed fixed' }],
            'every displayed field is sent, as an explicit replacement of what nobody could read');
        assert.equal(parts['[data-extension-settings-status]'].textContent, 'Saved.');
    } finally {
        fetcher.restore();
    }
});

test('a form of read-only fields is a status: its check refreshes those fields in place and saves nothing', async () => {
    const component = {
        type: 'form', id: 'connection', route: 'connection', method: 'POST', submit_label: 'Refresh status',
        fields: ['token_status', 'bridge_status', 'miniapp_status'].map((name) => ({ name, label: name, type: 'text', disabled: true })),
    };
    const reads = [
        { token_status: 'Not set (Settings → Accounts and keys)', bridge_status: 'Waiting for a bot token', miniapp_status: 'Waiting for a bot token' },
        { token_status: 'Saved', bridge_status: 'Connected', miniapp_status: 'Ready' },
        { token_status: "Can't read saved settings now; the current token stays in use", bridge_status: 'Connected', miniapp_status: 'Ready' },
    ];
    const { html } = await render(() => jsonResponse(reads[0]), { component });
    assert.match(html, /class="btn btn-default" type="submit">Refresh status<\/button>/, 'a neutral check, not the green Save');
    assert.match(html, /name="bridge_status"[^>]* value="Waiting for a bot token"[^>]* disabled/);

    const { form, inputs, parts } = formDouble(['token_status', 'bridge_status', 'miniapp_status']);
    form.dataset = { extensionSettingsKey: 'demo:config:connection', skill: 'demo', route: 'connection' };
    const host = { innerHTML: '', querySelectorAll: (selector) => (selector === '[data-extension-settings-form]' ? [form] : []) };
    const root = { querySelector: (selector) => (selector === '#extension-settings-sections' ? host : null) };
    const events = [];
    const priorWindow = globalThis.window;
    globalThis.window = { dispatchEvent: (event) => events.push(event.type) };
    let answer = 0;
    const busy = [];
    const fetcher = stubFetch((url, init) => {
        if (init?.method !== 'POST') return jsonResponse(reads[0]);
        busy.push([parts['button[type="submit"]'].textContent, parts['[data-extension-settings-status]'].textContent]);
        answer += 1;
        return jsonResponse(reads[answer]);
    });
    try {
        await renderExtensionSettingsSections(root, sections(component));
        for (const expected of [reads[1], reads[2]]) {
            await form.listeners.submit({ preventDefault() {} });
            for (const name of ['token_status', 'bridge_status', 'miniapp_status']) assert.equal(inputs[name].value, expected[name]);
            assert.equal(parts['[data-extension-settings-status]'].textContent, 'Status checked.');
            assert.equal(parts['button[type="submit"]'].textContent, 'Refresh status');
        }
        assert.deepEqual(busy, [['Checking…', 'Checking…'], ['Checking…', 'Checking…']], 'never “Saving…”');
        assert.deepEqual(events.filter((type) => type === 'ouro:settings-updated'), [], 'a check announces no save');
    } finally {
        fetcher.restore();
        globalThis.window = priorWindow;
    }
});

test('an editable form still saves, keeps what the owner typed and announces the save', async () => {
    const { form, inputs } = formDouble(['mode', 'chat_id', 'token']);
    form.dataset = { extensionSettingsKey: 'demo:config:settings-form', skill: 'demo', route: 'save' };
    const host = { innerHTML: '', querySelectorAll: (selector) => (selector === '[data-extension-settings-form]' ? [form] : []) };
    const root = { querySelector: (selector) => (selector === '#extension-settings-sections' ? host : null) };
    const events = [];
    const priorWindow = globalThis.window;
    globalThis.window = { dispatchEvent: (event) => events.push(event.type) };
    const fetcher = stubFetch((url, init) => jsonResponse(init?.method === 'POST' ? { chat_id: 'server' } : {}));
    try {
        await renderExtensionSettingsSections(root, sections());
        await form.listeners.submit({ preventDefault() {} });
        assert.equal(inputs.chat_id.value, 'typed chat_id', 'an editable field is never overwritten by the answer');
        assert.ok(events.includes('ouro:settings-updated'));
    } finally {
        fetcher.restore();
        globalThis.window = priorWindow;
    }
});

test('only a submitted field can dirty the form or replace its Save result', async () => {
    const { form, inputs, parts } = formDouble(['mode', 'chat_id', 'token', 'local_only']);
    delete form.dataset.extensionSettingsBlocked;
    Object.values(inputs).forEach(input => { input.disabled = false; });
    inputs.token.matches = () => true; // a text-like input reports its edit before blur
    const host = { innerHTML: '', querySelectorAll: () => [form] };
    const root = { querySelector: () => host };
    const status = parts['[data-extension-settings-status]'];
    const edits = new Map();
    let reply, posted;
    const fetcher = stubFetch((url, init) => {
        if (init?.method !== 'POST') return jsonResponse({});
        posted = JSON.parse(init.body);
        return new Promise(resolve => { reply = resolve; });
    });
    const edit = (type, target) => form.listeners[type]({ type, target });
    const submit = () => form.listeners.submit({ preventDefault() {} });
    try {
        await renderExtensionSettingsSections(root, sections(), { edits });
        edit('input', inputs.token);
        const sent = edits.get(form);
        assert.ok(sent, 'a real password edit is retained');
        const saving = submit();
        const device = { name: '', dataset: { callDevice: 'mic' } };
        edit('input', device);
        edit('change', device);
        edit('change', inputs.local_only);
        assert.equal(edits.get(form), sent);
        assert.equal(status.textContent, 'Saving…');
        assert.equal('local_only' in posted, false);
        reply(jsonResponse({}));
        await saving;
        assert.equal(edits.size, 0);
        edit('change', inputs.token);
        assert.equal(edits.size, 0, 'text blur is not a new edit');
        assert.equal(status.textContent, 'Saved.');

        const earlier = submit();
        inputs.token.value = 'next synthetic value';
        edit('input', inputs.token);
        reply(jsonResponse({}));
        await earlier;
        assert.ok(edits.has(form), 'the earlier Save cannot acknowledge the newer draft');
        assert.match(status.textContent, /Your latest edits are unsaved/);
    } finally { fetcher.restore(); }
});

test('a rejected extension save preserves its draft and keeps the extension’s reason out of translation', async () => {
    const { form, inputs, parts } = formDouble(['mode', 'chat_id', 'token']);
    delete form.dataset.extensionSettingsBlocked;
    const host = { innerHTML: '', querySelectorAll: () => [form] };
    const root = { querySelector: () => host };
    const status = parts['[data-extension-settings-status]'];
    const doc = { createElement: (tag) => ({ tag, dataset: {}, children: [], append(...nodes) { this.children.push(...nodes); } }) };
    Object.assign(status, { ownerDocument: doc, children: [], append(...nodes) { this.children.push(...nodes); } });
    const marker = 'call-model-Literal7';
    const error = `Unknown model ${marker}.`;
    const edits = new Map();
    const fetcher = stubFetch((_url, init) => init?.method === 'POST' ? jsonResponse({ error }, 400) : jsonResponse({}));
    try {
        await renderExtensionSettingsSections(root, sections(), { edits });
        inputs.token.disabled = false;
        form.listeners.input({ type: 'input', target: inputs.token });
        const draft = edits.get(form);
        assert.ok(draft);
        await form.listeners.submit({ preventDefault() {} });
        assert.equal(edits.get(form), draft);
        assert.equal(inputs.token.value, 'typed token');
        assert.equal(status.textContent, '');
        const [reason, details] = status.children;
        assert.equal(reason.dataset.i18nAuthored, '');
        assert.equal(reason.textContent, error);
        assert.equal(details.children[1].textContent, error);
        assert.equal(status.dataset.tone, 'danger');
        assert.equal(fetcher.calls.length, 2, 'one hydration and one Save, no follow-up read');
    } finally { fetcher.restore(); }
});

test('Telegram\'s Connection shows each long production sentence whole, posts what it shows and refreshes in place', async () => {
    const long = "Restoring the previous owner's menu button: Telegram did not confirm the restored menu button.";
    const names = ['token_status', 'bridge_status', 'miniapp_status'];
    // The schema skills/telegram/lib/telegram_connection.py registers: read-only multiline values.
    const component = {
        type: 'form', id: 'connection', route: 'connection', method: 'POST', submit_label: 'Refresh status', busy_label: 'Checking…',
        fields: [['token_status', 'Bot token'], ['bridge_status', 'Text bridge'], ['miniapp_status', 'Mini App']]
            .map(([name, label]) => ({ name, label, type: 'textarea', disabled: true })),
    };
    const reads = [
        { token_status: "Can't read saved settings now; the current token stays in use",
          bridge_status: 'Stopped: Telegram refused this token; save a new one in Settings → Accounts and keys', miniapp_status: long },
        { token_status: 'Saved', bridge_status: 'Connecting with the saved token…',
          miniapp_status: 'Applying the token once the old Mini App has stopped' },
    ];
    const { html } = await render(() => jsonResponse(reads[0]), { component });
    for (const name of names) {
        const label = component.fields.find((field) => field.name === name).label;
        const whole = reads[0][name].replace(/'/g, '&#39;');
        assert.ok(html.includes(`<span class="ui-control ui-control-readonly"><output class="ui-readonly-body scroll-fade-y" name="${name}" aria-label="${label}" tabindex="0" data-i18n-skip>${whole}</output></span>`), name);
    }
    assert.doesNotMatch(html, /<textarea|resize|rows=/);

    const { form, inputs, parts } = formDouble(names);
    const status = resultLine(parts['[data-extension-settings-status]']);
    for (const name of names) Object.assign(inputs[name], { type: 'output', value: reads[0][name] });
    form.dataset = { extensionSettingsKey: 'demo:config:connection', skill: 'demo', route: 'connection' };
    const host = { innerHTML: '', querySelectorAll: (selector) => (selector === '[data-extension-settings-form]' ? [form] : []) };
    const root = { querySelector: (selector) => (selector === '#extension-settings-sections' ? host : null) };
    const events = [];
    const posts = [];
    const priorWindow = globalThis.window;
    globalThis.window = { dispatchEvent: (event) => events.push(event.type) };
    let reply = { ...reads[1], message: 'Status checked.' };
    const fetcher = stubFetch((url, init) => {
        if (init?.method !== 'POST') return jsonResponse(reads[0]);
        posts.push(JSON.parse(init.body));
        return jsonResponse(reply);
    });
    try {
        await renderExtensionSettingsSections(root, sections(component));
        await form.listeners.submit({ preventDefault() {} });
        assert.deepEqual(posts, [{ token_status: reads[0].token_status, bridge_status: reads[0].bridge_status, miniapp_status: long }],
            'the check posts exactly the status it showed, as the textareas did');
        for (const name of names) assert.equal(inputs[name].value, reads[1][name], `${name} refreshed in place`);
        assert.equal(status.textContent, 'Status checked.', 'the overlay sees the fixed acknowledgement');
        reply = { ...reads[1], message: 'Status checked. Synthetic detail.' };
        await form.listeners.submit({ preventDefault() {} });
        assert.deepEqual(posts[1], reads[1]);
        assert.equal(status.children[0].textContent, reply.message);
        assert.equal(status.children[0].dataset.i18nAuthored, '');
        assert.deepEqual(events.filter((type) => type === 'ouro:settings-updated'), [], 'a check announces no save');
    } finally {
        fetcher.restore();
        globalThis.window = priorWindow;
    }
});

test('extension settings share one scroll-fade owner for json and readonly output and emit one mounted signal', async () => {
    const { Stub, settle } = await import('./helpers/settings_dom.js');
    const { createWidgetScrollFades } = await import('../modules/widget_render.js');
    const prior = { window: globalThis.window, document: globalThis.document };
    const win = new EventTarget();
    const observers = [], frames = new Map();
    let nextFrame = 0;
    class Observer {
        constructor(cb) { this.cb = cb; this.disconnected = false; observers.push(this); }
        observe() { this.disconnected = false; }
        disconnect() { this.disconnected = true; }
    }
    Object.assign(win, {
        ResizeObserver: Observer, MutationObserver: Observer,
        requestAnimationFrame: (fn) => (frames.set(++nextFrame, fn), nextFrame),
        cancelAnimationFrame: (id) => frames.delete(id),
        getComputedStyle: () => ({ overflowY: 'auto', overflowX: 'auto' }),
    });
    const doc = { activeElement: null, defaultView: win, createElement: (tag) => new Stub(tag) };
    Object.assign(globalThis, { window: win, document: doc });
    const mounted = [];
    win.addEventListener('ouro:extension-settings-mounted', (e) => mounted.push(e.detail?.root));
    const host = new Stub('div');
    host.id = 'extension-settings-sections';
    const container = new Stub('div');
    container.appendChild(host);
    const scrollFades = createWidgetScrollFades(host);
    const readonly = { type: 'form', id: 'ro', route: 'ro', fields: [{ name: 'out', label: 'Out', type: 'textarea', disabled: true }] };
    const json = { type: 'json', label: 'Data', value: { ok: true } };
    const fetcher = stubFetch(async () => jsonResponse({}, 500));
    try {
        // Empty sections: one mounted signal, no bindings.
        await renderExtensionSettingsSections(container, [], { scrollFades });
        assert.equal(mounted.length, 1);
        assert.equal(mounted[0], host);

        // Failed hydration read: still emits one mounted signal and binds both scrollers once.
        await renderExtensionSettingsSections(container, [
            { skill: 'demo', section_id: 's', title: 'S', render: { components: [readonly, json] } },
        ], { scrollFades });
        assert.equal(mounted.length, 2);
        const outNode = host.querySelector('.ui-readonly-body');
        const jsonNode = host.querySelector('[data-widget-scroll-region]');
        assert.ok(outNode && jsonNode);
        outNode.scrollHeight = 400; outNode.clientHeight = 100;
        jsonNode.scrollHeight = 400; jsonNode.clientHeight = 100;
        for (const fn of [...frames.values()]) fn();
        frames.clear();
        assert.equal(outNode.getAttribute('tabindex'), '0');
        assert.equal(outNode.getAttribute('role'), null, 'readonly output keeps implicit role without region overwrite');
        assert.equal(outNode.getAttribute('aria-label'), 'Out');
        assert.equal(outNode.hasAttribute('data-scroll-below'), true);
        assert.equal(jsonNode.getAttribute('role'), 'region');
        assert.equal(jsonNode.hasAttribute('data-scroll-below'), true);
        const initialObservers = observers.length;

        // Re-enter with empty sections: disposes old bindings and emits one mounted signal.
        await renderExtensionSettingsSections(container, [], { scrollFades });
        assert.equal(mounted.length, 3);
        assert.equal(observers.slice(0, initialObservers).every((o) => o.disconnected), true);
        assert.equal(outNode.hasAttribute('data-scroll-below'), false);
        assert.equal(jsonNode.hasAttribute('data-scroll-below'), false);

        // Re-enter with readonly + json again, then unmount dispose releases all.
        await renderExtensionSettingsSections(container, [
            { skill: 'demo', section_id: 's', title: 'S', render: { components: [readonly, json] } },
        ], { scrollFades });
        assert.equal(mounted.length, 4);
        scrollFades.dispose();
        assert.equal(observers.every((o) => o.disconnected), true);
        await settle();
    } finally {
        fetcher.restore();
        Object.assign(globalThis, prior);
    }
});

// --- What a Save answers: the host's own words, a skill's words, and the one refusal the host words itself. -----------
// The body the Calls Save answers for a saved model the engine no longer offers, pinned to the real route by
// tests/test_live_conversation_config.py.
const MODEL_GONE = JSON.parse(readFileSync(new URL('./fixtures/model_unavailable_refusal.json', import.meta.url), 'utf8'));
const GONE = MODEL_GONE.settings.body;
const GONE_PHRASE = "'zebra-gone-4417' is not in this engine's catalog";
const GONE_RU = 'Модели {model} нет в каталоге этого движка';

/** A result line as setResult writes it: its own words, then its parts (an authored or composed span, Details). */
function resultLine(node) {
    let text = '';
    const doc = { createElement: (tag) => ({ tag, dataset: {}, children: [], textContent: '', append(...nodes) { this.children.push(...nodes); } }) };
    Object.assign(node, { ownerDocument: doc, children: [], append(...nodes) { this.children.push(...nodes); } });
    Object.defineProperty(node, 'textContent', { configurable: true, get: () => text, set(value) { text = String(value); node.children = []; } });
    return node;
}

/** One editable form with a pending draft and a Save whose answer the test gives. */
async function savingForm({ skill = 'live_conversation', route = 'config' } = {}) {
    const { form, inputs, parts } = formDouble(['mode', 'chat_id', 'token']);
    delete form.dataset.extensionSettingsBlocked;
    const key = `${skill}:config`;
    Object.assign(form.dataset, { extensionSettingsKey: `${key}:settings-form`, skill, route });
    Object.values(inputs).forEach((input) => { input.disabled = false; });
    inputs.token.matches = () => true;
    const host = { innerHTML: '', querySelectorAll: () => [form] };
    const root = { querySelector: () => host };
    const status = resultLine(parts['[data-extension-settings-status]']);
    const edits = new Map();
    let answer = () => jsonResponse({});
    const fetcher = stubFetch((_url, init) => (init?.method === 'POST' ? answer() : jsonResponse({})));
    await renderExtensionSettingsSections(root, [{ ...sections({ ...FORM, route })[0], key, skill }], { edits });
    const edit = () => form.listeners.input({ type: 'input', target: inputs.token });
    return {
        form, inputs, status, edits, edit, fetcher,
        save: async (reply) => { answer = reply; edit(); const draft = edits.get(form); await form.listeners.submit({ preventDefault() {} }); return draft; },
    };
}

test('a refused Save for a missing model says the host’s phrase in the interface language, the model as written', async () => {
    const sent = [];
    setMissTransport((payload) => { sent.push(...payload.items); return null; });
    const f = await savingForm();
    try {
        // English: the phrase is the answer's own sentence, its English and code behind Details, the draft kept.
        const draft = await f.save(() => jsonResponse(GONE, MODEL_GONE.settings.status));
        assert.equal(f.edits.get(f.form), draft, 'the refused draft stays the form’s');
        assert.equal(f.inputs.token.value, 'typed token');
        assert.equal(f.status.textContent, '');
        assert.equal(f.status.dataset.tone, 'danger');
        const [phrase, details] = f.status.children;
        assert.equal(phrase.textContent, GONE_PHRASE);
        assert.equal(phrase.dataset.i18nFmt, GONE.notice.template, 'composed: the overlay leaves it, a language change keys it');
        assert.equal('i18nAuthored' in phrase.dataset, false);
        assert.equal(details.children[1].textContent, GONE.error, 'the unchanged English stays behind Details');

        // Russian before the template is translated: its English, and only the template asked for, with its slot's name.
        applyPayload({ language: 'ru', entries: {} });
        await f.save(() => jsonResponse(GONE, MODEL_GONE.settings.status));
        assert.equal(f.status.children[0].textContent, GONE_PHRASE);
        await flushMisses();
        assert.deepEqual(sent.filter((item) => item.key === GONE.notice.template).map((item) => item.context.params), [['model']]);
        assert.doesNotMatch(JSON.stringify(sent), /zebra/i, 'the model is never a key');

        applyPayload({ language: 'ru', entries: { [GONE.notice.template]: { text: GONE_RU } } });
        await f.save(() => jsonResponse(GONE, MODEL_GONE.settings.status));
        assert.equal(f.status.children[0].textContent, GONE_RU.replace('{model}', "'zebra-gone-4417'"));
        assert.equal(f.status.children[1].children[1].textContent, GONE.error);
    } finally {
        applyPayload({ language: 'en' });
        await flushMisses();
        f.fetcher.restore();
    }
});

test('Settings says a known validation refusal without needing the producing skill or its route name', async () => {
    const f = await savingForm({ skill: 'demo', route: 'save' });
    const sent = [];
    setMissTransport((payload) => { sent.push(...payload.items); return null; });
    const template = 'instructions must be text up to 8000 characters';
    const error = `configuration: ${template}`;
    const notice = { code: 'call_instructions_invalid', template, values: {} };
    try {
        applyPayload({ language: 'ru', entries: {} });
        const draft = await f.save(() => jsonResponse({ ok: false, error, notice }, 400));
        assert.equal(f.edits.get(f.form), draft);
        assert.equal(f.status.children[0].textContent, template);
        await flushMisses();
        assert.deepEqual(sent.map((item) => item.key), [template]);
        const text = 'В инструкциях не больше 8000 знаков.';
        applyPayload({ language: 'ru', entries: { [template]: { text } } });
        await f.save(() => jsonResponse({ ok: false, error, notice }, 400));
        assert.equal(f.status.children[0].textContent, text);
        assert.equal(f.status.children[1].children[1].textContent, error);
        const changedFacts = { ...notice, values: { draft: 'synthetic-private-draft' } };
        await f.save(() => jsonResponse({ ok: false, error, notice: changedFacts }, 400));
        assert.equal(f.status.children[0].dataset.i18nAuthored, '');
    } finally {
        applyPayload({ language: 'en' });
        await flushMisses();
        f.fetcher.restore();
    }
});

test('a refusal that is not exactly the host’s stays the extension’s words, never looked up', async () => {
    const said = 'Zebra refused ZEBRA-9.';
    const forged = [
        { ...GONE.notice, template: 'Zebra {model} refused.' },
        { ...GONE.notice, code: 'voice_unavailable' },
        { ...GONE.notice, values: { model: "'zebra'", other: 'zebra' } },
        { ...GONE.notice, values: { model: 7 } },
        { ...GONE.notice, values: ["'zebra'"] },
        GONE.notice.template,
    ];
    for (const notice of forged) assert.equal(callModelRefusal({ ok: false, error: said, notice }), null, JSON.stringify(notice));
    assert.deepEqual(callModelRefusal(GONE), GONE.notice);
    const f = await savingForm();
    try {
        for (const notice of [undefined, ...forged]) {
            await f.save(() => jsonResponse({ ok: false, error: said, ...(notice === undefined ? {} : { notice }) }, 400));
            const [words, details] = f.status.children;
            assert.equal(words.dataset.i18nAuthored, '', JSON.stringify(notice));
            assert.equal('i18nFmt' in words.dataset, false);
            assert.equal(words.textContent, said);
            assert.equal(details.children[1].textContent, said);
            assert.equal(f.status.dataset.tone, 'danger');
        }
    } finally { f.fetcher.restore(); }
});

// The Calls Save refusals in the host's fixed words, pinned to the real route by tests/test_live_conversation_config.py.
const CALL_SAVE_REFUSALS = Object.values(
    JSON.parse(readFileSync(new URL('./fixtures/call_refusals.json', import.meta.url), 'utf8')).settings);

test('each fixed Calls Save refusal is said in the interface language, and only its template is ever asked', async () => {
    const sent = [];
    setMissTransport((payload) => { sent.push(...payload.items); return null; });
    const f = await savingForm();
    const templates = CALL_SAVE_REFUSALS.map((body) => body.notice.template);
    const said = async (body) => {
        await f.save(() => jsonResponse(body, 400));
        return f.status.children;
    };
    try {
        applyPayload({ language: 'ru', entries: {} });
        for (const body of CALL_SAVE_REFUSALS) {
            const [words, details] = await said(body);
            assert.equal(words.dataset.i18nFmt, body.notice.template, body.error);
            assert.equal(words.textContent, body.notice.template, 'English until it is translated');
            assert.equal(details.children[1].textContent, body.error);
        }
        await flushMisses();
        assert.deepEqual(sent.map((item) => item.key).sort(), [...templates].sort());
        applyPayload({ language: 'ru', entries: Object.fromEntries(templates.map((key, at) => [key, { text: `Отказ ${at}` }])) });
        for (const [at, body] of CALL_SAVE_REFUSALS.entries()) {
            assert.equal((await said(body))[0].textContent, `Отказ ${at}`, body.error);
        }
        // An empty stored translation keeps the English phrase, so a later language still has a line to say again.
        applyPayload({ language: 'ru', entries: { [templates[0]]: { text: '' } } });
        const [kept] = await said(CALL_SAVE_REFUSALS[0]);
        assert.equal(kept.textContent, templates[0]);
        assert.equal(kept.dataset.i18nFmt, templates[0]);
        // Only that exact shape: another error, phrase code, value or field stays the extension's own words.
        for (const real of CALL_SAVE_REFUSALS) {
            for (const body of [
                { ...real, error: `${real.error} ZEBRA-9` },
                { ...real, notice: { ...real.notice, code: 'zebra' } },
                { ...real, notice: { ...real.notice, values: { zebra: 'x' } } },
                { ...real, notice: { ...real.notice, step: 'restart' } },
            ]) {
                const [words] = await said(body);
                assert.equal(words.dataset.i18nAuthored, '', JSON.stringify(body));
                assert.equal('i18nFmt' in words.dataset, false, JSON.stringify(body));
            }
        }
        await flushMisses();
        assert.doesNotMatch(JSON.stringify(sent), /zebra/i);
    } finally {
        applyPayload({ language: 'en' });
        await flushMisses();
        f.fetcher.restore();
    }
});

test('a Save’s answer in the skill’s own words stands as written beside the host’s framing', async () => {
    const f = await savingForm();
    const priorWindow = globalThis.window;
    globalThis.window = { dispatchEvent() {} };
    const authored = (expected, tone) => {
        const [words] = f.status.children;
        assert.equal(f.status.children.length, 1);
        assert.equal(words.dataset.i18nAuthored, '');
        assert.equal(words.textContent, expected);
        assert.equal(f.status.dataset.tone, tone);
    };
    try {
        // A success that names an account and an address (Telegram's own words): the skill's, as written.
        await f.save(() => jsonResponse({ message: 'Connected to @zebra_bot at https://zebra.example/hook' }));
        assert.equal(f.status.textContent, '');
        authored('Connected to @zebra_bot at https://zebra.example/hook', 'ok');
        // States the skill reports: its words too, said as one line.
        await f.save(() => jsonResponse({ bridge: { state: 'connected', message: 'as @zebra_bot' } }));
        authored('bridge: connected (as @zebra_bot)', 'muted');
        // A refusal answered with 200: the skill's reason, and the draft stays.
        const draft = await f.save(() => jsonResponse({ ok: false, message: 'Zebra refused @zebra_bot.' }));
        authored('Zebra refused @zebra_bot.', 'danger');
        assert.equal(f.edits.get(f.form), draft);
        // The host's own fallbacks stay plain words the overlay reads.
        await f.save(() => jsonResponse({ ok: false }));
        assert.deepEqual([f.status.textContent, f.status.children.length, f.status.dataset.tone], ['Request failed.', 0, 'danger']);
        await f.save(() => jsonResponse({}));
        assert.deepEqual([f.status.textContent, f.status.children.length], ['Saved.', 0]);
        // Identical words from the extension still belong to the extension.
        await f.save(() => jsonResponse({ message: 'Saved.' }));
        authored('Saved.', 'ok');
        await f.save(() => jsonResponse({ ok: false, message: 'Request failed.' }));
        authored('Request failed.', 'danger');
    } finally {
        f.fetcher.restore();
        globalThis.window = priorWindow;
    }
});

test('an earlier Save’s answer keeps the host’s note plain and the skill’s words as written', async () => {
    const f = await savingForm();
    const priorWindow = globalThis.window;
    globalThis.window = { dispatchEvent() {} };
    try {
        let reply;
        const saving = f.save(() => new Promise((resolve) => { reply = resolve; }));
        await new Promise((resolve) => setImmediate(resolve));
        f.inputs.token.value = 'next synthetic value';
        f.edit();  // a newer draft than the one sent
        reply(jsonResponse({ message: 'Connected to @zebra_bot' }));
        await saving;
        assert.equal(f.status.textContent, 'Earlier changes saved. Your latest edits are unsaved.');
        const [words] = f.status.children;
        assert.equal(words.dataset.i18nAuthored, '');
        assert.equal(words.textContent, ' Connected to @zebra_bot');
        assert.equal(f.status.dataset.tone, 'warn');
        // A bare "Saved." only repeats the host's lead.
        const again = f.save(() => new Promise((resolve) => { reply = resolve; }));
        await new Promise((resolve) => setImmediate(resolve));
        f.inputs.token.value = 'yet another synthetic value';
        f.edit();
        reply(jsonResponse({ message: 'Saved.' }));
        await again;
        assert.deepEqual([f.status.textContent, f.status.children.length],
            ['Earlier changes saved. Your latest edits are unsaved.', 0]);
    } finally {
        f.fetcher.restore();
        globalThis.window = priorWindow;
    }
});
