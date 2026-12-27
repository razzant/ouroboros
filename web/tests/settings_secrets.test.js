import assert from 'node:assert/strict';
import test from 'node:test';
import { apiClient } from '../modules/api_client.js';
import { applyPayload, flushMisses, setMissTransport, translateNow } from '../modules/i18n.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import { bindSecretReveal, bindSecretRows, mountCustomKeyPage, resetSecretReveals, secretRowHtml, storedKeyRow } from '../modules/settings_secrets.js';
import { setup } from './dashboard_dom_fixture.js';
import { overlayPage } from './helpers/overlay_page.js';
import { Stub } from './helpers/settings_dom.js';

class Node {
    constructor(doc) {
        this.ownerDocument = doc;
        this.dataset = {};
        this.attributes = new Map();
        this.listeners = new Map();
        this.children = [];
        this.isConnected = true;
        this.textContent = '';
        this.hidden = false;
    }
    set innerHTML(_value) { throw new Error('Secret disclosure must not parse HTML'); }
    setAttribute(key, value) { this.attributes.set(key, String(value)); }
    getAttribute(key) { return this.attributes.get(key) ?? null; }
    removeAttribute(key) { this.attributes.delete(key); }
    addEventListener(type, handler) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(handler);
    }
    async emit(type) { await Promise.all((this.listeners.get(type) || []).map((handler) => handler())); }
    append(...nodes) { this.children.push(...nodes); }
    after(...nodes) { this.following = nodes; }
}

function fixture({ value = 'sk-ant-a...', applied = value, savedSelector = () => ({ key: 'ANTHROPIC_API_KEY' }), ...options } = {}) {
    const doc = { createElement: () => new Node(doc) };
    const row = new Node(doc);
    const label = new Node(doc);
    const input = new Node(doc);
    input.id = 'test-secret';
    input.value = value;
    input.type = 'password';
    input.dataset.appliedValue = applied;
    input.labels = [label];
    input.closest = () => row;
    const button = new Node(doc);
    const root = { querySelectorAll: () => [input] };
    const controller = bindSecretReveal(input, button, { savedSelector, ...options });
    const [source, status] = row.children;
    const [preview] = input.following;
    return { input, button, root, label, source, preview, status, controller,
        snapshot: () => JSON.stringify({ value: input.value, type: input.type, dataset: input.dataset }) };
}

const longValue = 'sk-ant-api03-' + 'A1b2'.repeat(35) + '-distinct-tail<&"\nsecond line';

test('selected saved reveal is complete plain text and leaves the draft byte-identical', async (t) => {
    const selectors = [];
    t.mock.method(apiClient, 'revealSettingsSecret', async (selector) => {
        selectors.push(selector);
        return { value: longValue };
    });
    const f = fixture();
    const before = f.snapshot();
    await f.button.emit('click');
    assert.deepEqual(selectors, [{ key: 'ANTHROPIC_API_KEY' }]);
    assert.equal(f.preview.textContent, longValue);
    assert.equal(f.preview.hidden, false);
    assert.equal(f.input.hidden, true, 'the value stands in the masked input\'s own place');
    assert.equal(f.snapshot(), before);
    assert.equal(f.button.textContent, 'Hide');
    assert.equal(f.button.getAttribute('aria-expanded'), 'true');
    assert.equal(f.button.getAttribute('aria-controls'), f.preview.id);
    assert.equal(f.preview.getAttribute('aria-labelledby'), f.label.id);
    assert.equal(f.preview.tabIndex, 0);
    await f.button.emit('click');
    assert.equal(f.preview.textContent, '');
    assert.equal(f.preview.hidden, true);
    assert.equal(f.input.hidden, false);
    assert.equal(f.button.getAttribute('aria-expanded'), 'false');
    assert.equal(f.snapshot(), before);
    assert.equal(selectors.length, 1);
});

test('new, changed, empty and cleared drafts use the same full preview without reading an old value', async (t) => {
    const read = t.mock.method(apiClient, 'revealSettingsSecret', async () => { throw new Error('unexpected read'); });
    for (const [value, applied, clear] of [[longValue, '', false], [longValue, 'sk-ant-a...', false], ['', 'sk-ant-a...', true], ['', '', false]]) {
        const f = fixture({ value, applied });
        if (clear) f.input.dataset.forceClear = '1';
        const before = f.snapshot();
        await f.button.emit('click');
        assert.equal(f.preview.textContent, value);
        assert.equal(f.preview.hidden, false);
        await f.button.emit('click');
        assert.equal(f.snapshot(), before);
    }
    assert.equal(read.mock.callCount(), 0);
});

test('a renamed field reads its saved identity and names that source without copying it into the draft', async (t) => {
    const identity = new Node();
    identity.value = 'RENAMED_KEY';
    const selectors = [];
    t.mock.method(apiClient, 'revealSettingsSecret', async (selector) => { selectors.push(selector); return { value: longValue }; });
    const f = fixture({ savedSelector: () => ({ key: 'ORIGINAL_KEY' }),
        savedLabel: () => 'Saved value for ORIGINAL_KEY', identityInputs: [identity] });
    const before = f.snapshot();
    await f.button.emit('click');
    assert.deepEqual(selectors, [{ key: 'ORIGINAL_KEY' }]);
    assert.equal(f.source.textContent, 'Saved value for ORIGINAL_KEY');
    assert.equal(f.preview.getAttribute('aria-describedby'), f.source.id);
    assert.equal(f.snapshot(), before);
    identity.value = 'ANOTHER_KEY';
    await identity.emit('input');
    assert.equal(f.preview.textContent, '');
    assert.equal(f.source.textContent, '');
});

for (const action of ['hide', 'type', 'clear', 'identity', 'reload', 'detach']) {
    test(`a late saved response cannot restore disclosure after ${action}`, async (t) => {
        let resolve;
        const identity = new Node();
        identity.value = 'saved-server';
        t.mock.method(apiClient, 'revealSettingsSecret', () => new Promise((done) => { resolve = done; }));
        const f = fixture({ savedSelector: () => ({ mcp_server_id: 'saved-server' }), identityInputs: [identity] });
        const pending = f.button.emit('click');
        assert.equal(f.button.getAttribute('aria-busy'), 'true');
        assert.equal(f.input.hidden, false, 'a pending read keeps the masked input in place');
        if (action === 'hide') await f.button.emit('click');
        if (action === 'type' || action === 'clear') {
            f.input.value = action === 'type' ? 'newly typed value' : '';
            await f.input.emit('input');
        }
        if (action === 'identity') { identity.value = 'another-server'; await identity.emit('input'); }
        if (action === 'reload') resetSecretReveals(f.root);
        if (action === 'detach') f.input.isConnected = false;
        resolve({ value: longValue });
        await pending;
        assert.equal(f.preview.textContent, '');
        assert.equal(f.preview.hidden, true);
        assert.equal(f.input.hidden, false);
        assert.notEqual(f.input.value, longValue);
        if (action !== 'detach') {
            assert.equal(f.button.textContent, 'Show');
            assert.equal(f.status.textContent, '');
        }
    });
}

test('a superseded response cannot replace the newly requested value', async (t) => {
    const replies = [];
    t.mock.method(apiClient, 'revealSettingsSecret', () => new Promise((done) => replies.push(done)));
    const f = fixture();
    const first = f.button.emit('click');
    await f.button.emit('click');
    const second = f.button.emit('click');
    replies[1]({ value: 'new saved value' });
    await second;
    replies[0]({ value: 'stale saved value' });
    await first;
    assert.equal(f.preview.textContent, 'new saved value');
    assert.equal(f.button.textContent, 'Hide');
});

test('failure and malformed success remain retryable, never a partial Show or a changed credential', async (t) => {
    const outcomes = [new Error('Synthetic read failure'), { error: 'not a value' }, { value: longValue }];
    t.mock.method(apiClient, 'revealSettingsSecret', async () => {
        const next = outcomes.shift();
        if (next instanceof Error) throw next;
        return next;
    });
    const f = fixture();
    const before = f.snapshot();
    for (let attempt = 0; attempt < 2; attempt += 1) {
        await f.button.emit('click');
        assert.equal(f.preview.textContent, '');
        assert.equal(f.input.hidden, false);
        assert.equal(f.button.textContent, 'Show');
        assert.equal(f.status.hidden, false);
        assert.match(f.status.textContent, /Could not show this value/);
        assert.equal(f.button.getAttribute('aria-busy'), null);
        assert.equal(f.snapshot(), before);
    }
    await f.button.emit('click');
    assert.equal(f.preview.textContent, longValue);
    assert.equal(f.status.hidden, true);
});

test('a surface the overlay never walks passes its own Show and Hide; Settings keeps the English it translates', async (t) => {
    const read = t.mock.method(apiClient, 'revealSettingsSecret', async () => { throw new Error('unexpected read'); });
    const localized = fixture({ value: 'typed draft', applied: '', copy: { show: 'Afficher', hide: 'Masquer' } });
    assert.equal(localized.button.textContent, 'Afficher', 'the binding reset keeps the localized word');
    await localized.button.emit('click');
    assert.equal(localized.button.textContent, 'Masquer');
    assert.equal(localized.preview.textContent, 'typed draft');
    localized.controller.reset();
    assert.equal(localized.button.textContent, 'Afficher');
    const settings = fixture({ value: 'typed draft', applied: '' });
    assert.equal(settings.button.textContent, 'Show');
    await settings.button.emit('click');
    assert.equal(settings.button.textContent, 'Hide');
    assert.equal(read.mock.callCount(), 0);
});

test('gateway client sends only the selected identifier to the read endpoint', async (t) => {
    const requests = [];
    t.mock.method(globalThis, 'fetch', async (url, init) => {
        requests.push({ url, method: init.method, body: JSON.parse(init.body) });
        return { ok: true, json: async () => ({ value: longValue }) };
    });
    for (const selector of [{ key: 'CUSTOM_KEY' }, { mcp_server_id: 'saved-server' }]) {
        assert.deepEqual(await apiClient.revealSettingsSecret(selector), { value: longValue });
        assert.deepEqual(requests.at(-1), { url: '/api/settings/secret', method: 'POST', body: selector });
    }
});

test('a question over typed text stands before its words, describes its field and offers its two answers after them', async (t) => {
    const { document } = setup(t), host = new Stub('div'), said = [], row = storedKeyRow('TEAM_HOOK', '');
    let stored = 'syn…mask';
    document.createElement = (tag) => new Stub(tag);
    document.body.replaceChildren(host);
    forgetSettingRows();
    t.after(forgetSettingRows);
    t.mock.method(apiClient, 'settings', async () => ({ TEAM_HOOK: stored, _meta: {} }));
    await readSettings();
    host.innerHTML = secretRowHtml(row);
    const rows = bindSecretRows(host, { rowOf: () => row, dropped() {} });
    const [input, asks, question, keep, discard] = ['input', '[data-secret-asks]', '[data-secret-question]', '[data-secret-keep]', '[data-secret-discard]']
        .map((hook) => host.querySelector(hook));
    await host.fire('click', { target: host.querySelector('[data-secret-open]') });
    input.value = 'typed';
    Object.defineProperty(question, 'textContent', { set(words) { said.push([words, asks.hidden]); } });
    stored = '';
    await readSettings();
    assert.deepEqual(said.map(([words, hidden]) => [Boolean(words), hidden]), [[true, false]], 'a screen reader says what changes in a line that stands');
    assert.ok(question.id && input.getAttribute('aria-describedby').split(' ').includes(question.id), 'the field is read with the question');
    const read = asks.querySelectorAll('[data-secret-question], button');  // in the order they are read
    assert.deepEqual([question, keep, discard].map((part) => read.indexOf(part)), [0, 1, 2]);
    assert.deepEqual([keep.disabled, discard.disabled, host.querySelector('[data-secret-open]').hidden], [false, false, true], 'only the two answers are offered');
    await host.fire('click', { target: discard });
    assert.deepEqual([input.value, asks.hidden, host.querySelector('[data-secret-open]').hidden], ['', true, false]);
    rows.dispose();
});

// The real overlay runs here, over a small text layer (this DOM keeps an element's own words in one field). A miss is
// posted to /api/ui/i18n/missing for the generator, so a shown secret must never be one.
test('a shown value stays out of the page translation in every form that reveals one, while Show and Hide are translated', async (t) => {
    const { document } = setup(t), texts = new WeakMap(), reported = [];
    const textOf = (el) => texts.get(el) ?? texts.set(el, { nodeType: 3, parentElement: el,
        get nodeValue() { return el._text; }, set nodeValue(words) { el._text = words; } }).get(el);
    const textsIn = (el) => [...(el._text ? [textOf(el)] : []), ...el.children.flatMap(textsIn)];
    document.documentElement = new Stub('html');
    document.createElement = (tag) => new Stub(tag);
    document.createTreeWalker = (root) => { const nodes = textsIn(root); return { nextNode: () => nodes.shift() || null }; };
    setMissTransport(async ({ items }) => { reported.push(...items.map(({ key }) => key)); });
    t.after(() => applyPayload({ language: 'en', entries: {} }));
    let stored = '';
    forgetSettingRows();
    t.after(forgetSettingRows);
    t.mock.method(apiClient, 'settings', async () => ({ TEAM_HOOK: 'syn…mask', _meta: {} }));
    const read = t.mock.method(apiClient, 'revealSettingsSecret', async () => ({ value: stored }));
    await readSettings();
    const forms = {
        'a new key': (host) => { mountCustomKeyPage(host); },
        // A saved value is read on the press of Show; its field stays empty.
        'a stored key': async (host) => {
            host.innerHTML = secretRowHtml(storedKeyRow('TEAM_HOOK', ''));
            const rows = bindSecretRows(host);
            rows.paint();
            await host.fire('click', { target: host.querySelector('[data-secret-open]') });
            return rows;
        },
        'any other field': (host) => {
            host.innerHTML = '<div class="secret-input-row"><input id="header" type="password"><button>Show</button></div>';
            bindSecretReveal(host.querySelector('input'), host.querySelector('button'));
        },
    };
    // One value is a word the memory knows, so it would be rewritten; the other it does not know, so it would be reported.
    for (const [form, mount] of Object.entries(forms)) for (const value of ['Settings', 'synthetic unsaved value']) {
        const host = new Stub('div');
        document.body.replaceChildren(host);
        stored = value;
        const rows = await mount(host);
        applyPayload({ language: 'fr', english: false, entries: { Show: { text: 'Afficher' }, Hide: { text: 'Masquer' }, Settings: { text: 'Réglages' } } });
        const preview = host.querySelector('.settings-secret-value'), row = preview.closest('.secret-input-row');
        const button = row.querySelector('button'), input = row.querySelectorAll('input').at(-1), typed = rows ? '' : value;
        input.value = typed;
        await button.fire('click');
        translateNow(document.body);
        translateNow(textOf(preview));  // as the observer hands over the text Show wrote
        assert.deepEqual([preview.textContent, preview.hidden, button.textContent, input.value], [value, false, 'Masquer', typed], form);
        host.appendChild(Object.assign(new Stub('p'), { textContent: 'An unknown word' }));
        await button.fire('click');
        translateNow(document.body);
        assert.deepEqual([preview.textContent, preview.hidden, button.textContent], ['', true, 'Afficher'], form);
        await flushMisses();
        assert.ok(reported.includes('An unknown word'), 'the overlay did read the page');
        assert.deepEqual(reported.splice(0).filter((key) => key.includes(value)), [], form);
        rows?.dispose();
    }
    assert.deepEqual(read.mock.calls.map(({ arguments: [selector] }) => selector), [{ key: 'TEAM_HOOK' }, { key: 'TEAM_HOOK' }], 'the stored key alone is read, once for each value');
});

test('a stored key\'s name, an organization\'s program and a refusal are never asked of the translator; the sentences that hold them are', async (t) => {
    const { document } = setup(t);
    const page = overlayPage(t, { doc: document });
    t.mock.method(apiClient, 'revealSettingsSecret', async () => { throw new Error('quill@private.test refused'); });
    const stored = new Stub('div'), fresh = new Stub('div');
    stored.innerHTML = secretRowHtml(storedKeyRow('QUILL_TOKEN', ''));
    const rows = bindSecretRows(stored);
    rows.paint({ QUILL_TOKEN: '***', _meta: { policy_state: { deployment: { extensions: { required: [{ name: 'Quill guard', settings: ['QUILL_TOKEN'] }] } } } } });
    assert.equal(stored.querySelector('[data-secret-state]').textContent, 'Set by your organization for Quill guard');
    await stored.querySelector('[data-secret-show]').fire('click');
    const left = [];
    const form = mountCustomKeyPage(fresh, { ctx: { readSettings: async () => ({ _meta: { custom_secret_keys: ['QUILL_HOOK'] } }) }, left: (note) => left.push(note) });
    const said = async (name) => {
        fresh.querySelector('[data-custom-secret-key]').value = name;
        fresh.querySelector('[data-custom-secret-value]').value = 'x';
        await fresh.querySelector('[data-editor-save]').fire('click');
        page.read(fresh);
        return fresh.querySelector('[data-editor-result]').textContent;
    };
    page.read(stored);
    assert.equal(await said('quill_hook'), 'Not saved. Duplicate key QUILL_HOOK. Keep one row for this key.');
    assert.equal(await said('q'), 'Not saved. Use at least three letters, numbers or underscores, starting with a letter.');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Set by your organization for {name}', 'Could not show this value: {error}', 'Not saved. Duplicate key {name}. Keep one row for this key.',
        'Not saved. Use at least three letters, numbers or underscores, starting with a letter.']) assert.ok(asked.includes(key), `${key} is asked for`);
    form.unmount();
    rows.dispose();
});
