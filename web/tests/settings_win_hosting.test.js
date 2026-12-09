import assert from 'node:assert/strict';
import test from 'node:test';

import { apiClient } from '../modules/api_client.js';
import {
    bindWindowsHosting, outcomeLine, pendingLines, plannedActions, setupDialogText, windowsHostingCardHtml,
} from '../modules/settings_win_hosting.js';

const settle = () => new Promise((resolve) => setImmediate(resolve));

function fakeWindow() {
    const listeners = new Map();
    return {
        addEventListener: (type, fn) => listeners.set(type, fn),
        removeEventListener: (type, fn) => { if (listeners.get(type) === fn) listeners.delete(type); },
        fire: (type, event) => listeners.get(type)?.(event),
        has: (type) => listeners.has(type),
    };
}

function fakeNode() {
    const listeners = new Map();
    return {
        hidden: false, disabled: false, checked: false, textContent: '', innerHTML: '', dataset: {}, attrs: {},
        addEventListener: (type, fn) => listeners.set(type, fn),
        removeEventListener: (type, fn) => { if (listeners.get(type) === fn) listeners.delete(type); },
        setAttribute(key, value) { this.attrs[key] = String(value); },
        removeAttribute(key) { delete this.attrs[key]; },
        fire: (type, event = {}) => listeners.get(type)?.(event),
        bound: (type) => listeners.has(type),
    };
}

const SELECTORS = ['summary', 'list', 'toggle', 'toggle-note', 'setup', 'copy', 'undo', 'status', 'first-connect',
    'manual'];

function fakePage() {
    const nodes = Object.fromEntries(SELECTORS.map((name) => [name, fakeNode()]));
    const section = { ...fakeNode(), hidden: true };
    section.querySelector = (selector) => {
        const name = /^\[data-win-hosting-([a-z-]+)\]$/.exec(selector)?.[1];
        return (name && nodes[name]) || null;
    };
    const page = { querySelector: (selector) => (selector === '[data-win-hosting]' ? section : null) };
    return { page, section, nodes };
}

function withApi(t, api) {
    const names = ['windowsHostingStatus', 'setWindowsHosting', 'windowsHostingSetup', 'windowsHostingUndo',
        'windowsHostingAuthorizeKey', 'windowsHostingCommands'];
    const original = Object.fromEntries(names.map((name) => [name, apiClient[name]]));
    for (const name of names) apiClient[name] = api[name] || (async () => { throw new Error(`unexpected ${name}`); });
    const win = fakeWindow();
    const previousWindow = globalThis.window;
    globalThis.window = win;
    t.after(() => {
        Object.assign(apiClient, original);
        globalThis.window = previousWindow;
    });
    return win;
}

const ACCOUNT = { sid: 'S-1-5-21-1-2-3-1001', name: 'anton', is_admin_target: true, uac_admin: true, elevation_type: 3 };

function view(items, extra = {}) {
    return {
        supported: true, account: ACCOUNT, items, hosting: false, receipt_present: false, operation: null,
        server: { ownership: 'ours', own_install: true }, first_connect: null,
        door: { listening: false, door_port: 0, error_code: 'peer_door_not_running' }, ...extra,
    };
}

const MIXED = [
    { id: 'server_installed', state: 'ready', code: 'installed' },
    { id: 'service_running_auto', state: 'missing', code: 'not_running' },
    { id: 'firewall_rule', state: 'missing', code: 'open_on_public' },
    { id: 'network_category', state: 'missing', code: 'public_network',
        offer: [{ index: 7, alias: 'Wi-Fi', name: 'Cafe Guest', to: 'Private' }] },
    { id: 'account_allowed', state: 'unknown_needs_admin', code: 'include' },
    { id: 'password_login_off', state: 'not_applicable', code: 'adopted_server' },
    { id: 'starts_at_sign_in', state: 'not_applicable', code: 'not_packaged_desktop' },
    { id: 'hosting_on', state: 'missing', code: 'off' },
];

test('the card stays hidden unless the host says it can accept connections', async (t) => {
    assert.match(windowsHostingCardHtml(), /data-win-hosting hidden/);
    for (const read of [async () => ({ supported: false }), async () => { throw new Error('offline'); }]) {
        withApi(t, { windowsHostingStatus: read });
        const block = fakePage();
        const dispose = bindWindowsHosting(block.page, { ask: async () => false, copy: async () => {} });
        await settle();
        assert.equal(block.section.hidden, true);
        dispose();
    }
});

test('only the items that are not ready or not applicable are listed', async (t) => {
    const lines = pendingLines(view(MIXED));
    assert.deepEqual(lines.map((line) => line.id), [
        'service_running_auto', 'firewall_rule', 'network_category', 'account_allowed', 'hosting_on']);
    assert.match(lines.find((line) => line.id === 'network_category').text, /Cafe Guest/);
    assert.equal(lines.find((line) => line.id === 'account_allowed').tone, 'warn');
    withApi(t, { windowsHostingStatus: async () => view(MIXED) });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async () => false, copy: async () => {} });
    await settle();
    assert.equal(block.section.hidden, false);
    for (const line of lines) assert.ok(block.nodes.list.innerHTML.includes(line.text.split('<')[0].slice(0, 20)));
    assert.ok(!/OpenSSH Server is installed|Password login/.test(block.nodes.list.innerHTML));
    // Nothing missing: one line and the switch.
    const done = view(MIXED.map((item) => (item.state === 'missing' || item.state.startsWith('unknown')
        ? { ...item, state: 'ready' } : item)), { hosting: true });
    assert.deepEqual(pendingLines(done), []);
    withApi(t, { windowsHostingStatus: async () => done });
    const ready = fakePage();
    bindWindowsHosting(ready.page, { ask: async () => false, copy: async () => {} });
    await settle();
    assert.match(ready.nodes.summary.textContent, /This computer accepts connections from your other Ouroboros/);
    assert.equal(ready.nodes.list.innerHTML, '');
    assert.equal(ready.nodes.toggle.checked, true);
});

test('the setup dialog names the Windows PowerShell prompt and lists only what it changes', async (t) => {
    const text = setupDialogText(view(MIXED), { actions: ['service', 'firewall', 'network_private'] });
    assert.match(text.notice, /window titled Windows PowerShell \(not Ouroboros\)/);
    assert.match(text.notice, /flashing shield on the taskbar/);
    assert.match(text.warning, /Port 22 opens for this whole computer, on home and work networks only/);
    assert.equal(text.actions.length, 3);
    const standard = setupDialogText(view(MIXED, { account: { ...ACCOUNT, is_admin_target: false, uac_admin: false } }),
        { actions: ['add_585'] });
    assert.match(standard.notice, /administrator’s password|administrator's password/);
    const asked = [];
    withApi(t, { windowsHostingStatus: async () => view(MIXED) });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async (options) => { asked.push(options); return false; }, copy: async () => {} });
    await settle();
    await block.nodes.setup.fire('click');
    assert.equal(asked.length, 1);
    const shown = JSON.stringify({ title: asked[0].title, body: asked[0].body, details: asked[0].details });
    assert.match(shown, /Windows PowerShell/);
});

test('outcomes say what happened in the owner’s words', () => {
    assert.equal(outcomeLine({ state: 'failed', outcome: 'uac_cancelled' }).tone, 'warn');
    assert.equal(outcomeLine({ state: 'failed', outcome: 'policy_blocked' }).copy, true);
    assert.match(outcomeLine({ state: 'failed', outcome: 'capability_install_failed' }).text, /Windows Update|WSUS/);
    assert.equal(outcomeLine({ state: 'failed', outcome: 'script_tampered' }).tone, 'danger');
    assert.equal(outcomeLine({ state: 'done', outcome: 'applied' }).tone, 'ok');
    assert.match(outcomeLine({ state: 'running', outcome: '' }).text, /Waiting for Windows/);
});

test('page hide disposes the card: no listeners, no reads afterwards', async (t) => {
    let reads = 0;
    const win = withApi(t, { windowsHostingStatus: async () => { reads += 1; return view(MIXED); } });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async () => false, copy: async () => {} });
    await settle();
    assert.equal(reads, 1);
    win.fire('ouro:settings-page-shown', { detail: { path: 'permissions' } });
    await settle();
    assert.equal(reads, 1, 'another Settings page does not trigger a read');
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(reads, 2);
    assert.ok(block.nodes.setup.bound('click') && block.nodes.toggle.bound('change'));
    win.fire('pagehide', { persisted: false });
    assert.equal(win.has('ouro:settings-page-shown'), false);
    assert.equal(win.has('pagehide'), false);
    assert.equal(block.nodes.setup.bound('click'), false);
    assert.equal(block.nodes.toggle.bound('change'), false);
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(reads, 2);
});

// A document just big enough for the Set up dialog's own controls.
function fakeDocument() {
    const doc = {
        createElement(tag) {
            const listeners = new Map();
            return {
                tag, ownerDocument: doc, children: [], className: '', textContent: '', innerHTML: '', value: '',
                checked: false, type: '', placeholder: '', rows: 0, spellcheck: true, hidden: false,
                append(...nodes) { this.children.push(...nodes); },
                addEventListener: (type, fn) => listeners.set(type, fn),
                fire: (type) => listeners.get(type)?.({}),
            };
        },
    };
    return doc;
}

const walk = (node) => [node, ...(node.children || []).flatMap(walk)];

test('the list of what Set up changes follows the key and the ticked networks (Neon N8.4)', async (t) => {
    const items = [
        { id: 'network_category', state: 'missing', code: 'public_network',
            offer: [{ id: '{7}', index: 7, alias: 'Wi-Fi', name: 'Cafe Guest', to: 'Private' }] },
        { id: 'key_authorized', state: 'missing', code: 'no_keys' },
    ];
    const asked = [];
    let sent = null;
    withApi(t, {
        windowsHostingStatus: async () => view(items, { account: { ...ACCOUNT, key_file: 'administrators' } }),
        windowsHostingSetup: async (body) => { sent = body; return { operation_id: '' }; },
    });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async (options) => {
        asked.push(options);
        const container = fakeDocument().createElement('div');
        options.content.mount(container);
        const nodes = walk(container);
        const list = () => nodes.map((node) => node.innerHTML).join('');
        assert.doesNotMatch(list(), /Let the key you paste/);
        const area = nodes.find((node) => node.tag === 'textarea');
        area.value = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl';
        area.fire('input');
        assert.match(list(), /What Set up changes/);
        assert.match(list(), /every administrator account on this computer/);
        const box = nodes.find((node) => node.tag === 'input');
        box.checked = true;
        box.fire('change');
        assert.match(list(), /Mark the network you tick as a home or work network/);
        return true;
    }, copy: async () => {} });
    await settle();
    await block.nodes.setup.fire('click');
    await settle();
    assert.equal(asked.length, 1);
    assert.equal(asked[0].details, null);
    assert.deepEqual(sent?.interfaces, ['{7}']);
});

test('a key file Set up does not write is named instead of offered (Astra A3)', () => {
    const items = [{ id: 'key_authorized', state: 'missing', code: 'custom_key_file' }];
    const custom = view(items, { account: { ...ACCOUNT, key_file: 'custom', key_file_value: 'C:/keys/%u' } });
    assert.deepEqual(plannedActions(custom, { key: true }), []);
    assert.match(pendingLines(custom)[0].text, /Copy commands/);
    const unknown = view([{ id: 'key_authorized', state: 'unknown_needs_admin', code: 'key_file_unknown' }]);
    assert.match(pendingLines(unknown)[0].text, /administrator/);
    assert.match(outcomeLine({ state: 'failed', outcome: 'changed_since_check' }).text, /changed/);
});

const PASTED = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl';

test('a pasted key Set up does not write is said in the dialog and never sent stripped (Carbon RR1 N3)', async (t) => {
    const items = [{ id: 'key_authorized', state: 'missing', code: 'custom_key_file' }];
    const sent = [];
    withApi(t, {
        windowsHostingStatus: async () => view(items, { account: { ...ACCOUNT, key_file: 'custom', key_file_value: 'C:/keys/%u' } }),
        windowsHostingSetup: async (body) => { sent.push(body); return { operation_id: 'x' }; },
    });
    const block = fakePage();
    let said = '';
    bindWindowsHosting(block.page, { ask: async (options) => {
        const container = fakeDocument().createElement('div');
        options.content.mount(container);
        const nodes = walk(container);
        const area = nodes.find((node) => node.tag === 'textarea');
        area.value = PASTED;
        area.fire('input');
        said = nodes.map((node) => node.innerHTML).join('');
        return true;
    }, copy: async () => {} });
    await settle();
    await block.nodes.setup.fire('click');
    await settle();
    assert.doesNotMatch(said, /A key you paste or a network you tick shows here/);
    assert.match(said, /not written/);
    assert.match(said, /C:\/keys\/%u/);
    assert.deepEqual(sent, [], 'nothing else to change: no request goes out with the key taken off');
    assert.match(block.nodes.status.textContent, /Copy commands/);
    assert.doesNotMatch(block.nodes.status.textContent, /applied every step/);
});

test('a press that changes nothing never reads as every step applied (Carbon RR1 N3)', () => {
    const line = outcomeLine({ state: 'done', kind: 'setup', outcome: 'nothing_to_do', actions: [] });
    assert.doesNotMatch(line.text, /applied every step/);
    assert.match(line.text, /[Nn]othing/);
});

test('one network on two connections is one tick naming both (Carbon RR1 N1)', async (t) => {
    const items = [{ id: 'network_category', state: 'missing', code: 'public_network',
        offer: [{ id: '{7}', index: 7, alias: 'Ethernet, Wi-Fi', name: 'Home LAN', to: 'Private' }] }];
    withApi(t, { windowsHostingStatus: async () => view(items) });
    const block = fakePage();
    let labels = [];
    bindWindowsHosting(block.page, { ask: async (options) => {
        const container = fakeDocument().createElement('div');
        options.content.mount(container);
        labels = walk(container).filter((node) => node.tag === 'span' && /Mark/.test(node.textContent)).map((node) => node.textContent);
        return false;
    }, copy: async () => {} });
    await settle();
    await block.nodes.setup.fire('click');
    await settle();
    assert.equal(labels.length, 1);
    assert.match(labels[0], /Home LAN/);
    assert.match(labels[0], /Ethernet, Wi-Fi/);
});
