import assert from 'node:assert/strict';
import test from 'node:test';

import { apiClient } from '../modules/api_client.js';
import {
    bindWindowsHosting, outcomeLine, pendingLines, plannedActions, setupDialogText, windowsHostingCardHtml,
} from '../modules/settings_win_hosting.js';
import { keyRemovedLine, passkeysApi } from '../modules/settings_win_hosting_passkeys.js';
import { fmt } from '../modules/i18n.js';
import { overlayPage } from './helpers/overlay_page.js';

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
    let own = '';
    return {
        hidden: false, disabled: false, checked: false, innerHTML: '', dataset: {}, attrs: {},
        // Its words are its own, or the host's in a span marked as written (ui_primitives.js setResult).
        get textContent() { return own + this.children.filter((child) => 'i18nServer' in child.dataset || 'i18nAuthored' in child.dataset).map((child) => child.textContent).join(''); },
        set textContent(words) { own = String(words ?? ''); this.children.length = 0; },
        children: [], ownerDocument: fakeDocument(),
        append(...nodes) { this.children.push(...nodes); },
        addEventListener: (type, fn) => listeners.set(type, fn),
        removeEventListener: (type, fn) => { if (listeners.get(type) === fn) listeners.delete(type); },
        setAttribute(key, value) { this.attrs[key] = String(value); },
        removeAttribute(key) { delete this.attrs[key]; },
        fire: (type, event = {}) => listeners.get(type)?.(event),
        bound: (type) => listeners.has(type),
    };
}

const SELECTORS = ['summary', 'list', 'toggle', 'toggle-note', 'setup', 'copy', 'undo', 'status', 'first-connect',
    'manual', 'keys', 'passkeys'];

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
        'windowsHostingAuthorizeKey', 'windowsHostingCommands', 'windowsHostingPreview', 'windowsHostingPreviewState'];
    const original = Object.fromEntries(names.map((name) => [name, apiClient[name]]));
    for (const name of names) apiClient[name] = api[name] || (async () => { throw new Error(`unexpected ${name}`); });
    const originalPasskeys = { ...passkeysApi };
    for (const name of Object.keys(passkeysApi)) {
        passkeysApi[name] = api.passkeys?.[name] || (name === 'view' ? async () => ({ available: true, passkeys: [], pending: [] })
            : async () => { throw new Error(`unexpected passkeys.${name}`); });
    }
    const win = fakeWindow();
    const previousWindow = globalThis.window;
    globalThis.window = win;
    t.after(() => {
        Object.assign(apiClient, original);
        Object.assign(passkeysApi, originalPasskeys);
        globalThis.window = previousWindow;
    });
    return win;
}

const ACCOUNT = { sid: 'S-1-5-21-1-2-3-1001', name: 'example', is_admin_target: true, uac_admin: true, elevation_type: 3 };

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
                tag, ownerDocument: doc, children: [], dataset: {}, className: '', textContent: '', innerHTML: '', value: '',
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

const PREVIEW_ID = 'ab'.repeat(16);

// The host's preview of a change, read back approved: what the desktop app's private channel leads to.
function approvedHere(previews = [], state = 'approved') {
    return {
        windowsHostingPreview: async (body) => { previews.push(body); return { preview_id: PREVIEW_ID, lines: ['Windows account: example'], state: 'pending' }; },
        windowsHostingPreviewState: async () => ({ preview_id: PREVIEW_ID, state }),
    };
}

// The desktop app's bridge on this PC; `approve` stands for its native dialog and private channel.
function desktopApp(win, approve) {
    win.pywebview = { api: approve ? { request_windows_hosting_approval: approve } : {} };
}

test('the list of what Set up changes follows the key and the ticked networks (Neon N8.4)', async (t) => {
    const items = [
        { id: 'network_category', state: 'missing', code: 'public_network',
            offer: [{ id: '{7}', index: 7, alias: 'Wi-Fi', name: 'Cafe Guest', to: 'Private' }] },
        { id: 'key_authorized', state: 'missing', code: 'no_keys' },
    ];
    const asked = [];
    let sent = null;
    const win = withApi(t, {
        windowsHostingStatus: async () => view(items, { account: { ...ACCOUNT, key_file: 'administrators' } }),
        windowsHostingSetup: async (body) => { sent = body; return { operation_id: '' }; },
        ...approvedHere(),
    });
    desktopApp(win, async () => ({ submitted: true }));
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
    assert.equal(sent?.approval, PREVIEW_ID);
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

test('a change is approved in the desktop app on this PC and the press names that approval', async (t) => {
    const previews = [];
    const asked = [];
    const sent = [];
    const win = withApi(t, {
        windowsHostingStatus: async () => view(MIXED, { receipt_present: true }),
        setWindowsHosting: async (...args) => { sent.push(['enable', ...args]); return view(MIXED, { hosting: true }); },
        windowsHostingUndo: async (approval) => { sent.push(['undo', approval]); return { operation_id: '' }; },
        ...approvedHere(previews),
    });
    desktopApp(win, async (id) => { asked.push(id); return { submitted: true }; });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async () => true, copy: async () => {} });
    await settle();
    block.nodes.toggle.checked = true;
    await block.nodes.toggle.fire('change');
    await settle();
    assert.deepEqual(previews[0], { operation: 'enable', enabled: true });
    assert.deepEqual(sent[0], ['enable', true, false, PREVIEW_ID]);
    assert.deepEqual(asked, [PREVIEW_ID]);
    await block.nodes.undo.fire('click');
    await settle();
    assert.deepEqual(previews[1], { operation: 'undo' });
    assert.deepEqual(sent[1], ['undo', PREVIEW_ID]);
});

test('a switch whose saved state could not be read says it was not turned on', async (t) => {
    const previews = [];
    const win = withApi(t, {
        windowsHostingStatus: async () => view(MIXED),
        setWindowsHosting: async () => view(MIXED, { hosting: false,
            steps: { hosting: { state: 'failed', error: 'the hosting state file could not be read: locked' } } }),
        ...approvedHere(previews),
    });
    desktopApp(win, async () => ({ submitted: true }));
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async () => true, copy: async () => {} });
    await settle();
    block.nodes.toggle.checked = true;
    await block.nodes.toggle.fire('change');
    await settle();
    assert.equal(block.nodes.status.textContent, 'Not turned on: the saved switch: the hosting state file could not be read: locked.');
    assert.equal(block.nodes.toggle.checked, false);
    block.nodes.toggle.checked = false;  // off: nothing was saved, so the screen never says it was turned off
    await block.nodes.toggle.fire('change');
    await settle();
    assert.equal(block.nodes.status.textContent, 'Not turned off: the saved switch: the hosting state file could not be read: locked. Turning off was not saved; once that file can be read again, turn this off again.');
    assert.doesNotMatch(block.nodes.status.textContent, /Turned off\.|refused|accepted/);
});

const LOCAL_ONLY_WORDS = 'a passkey approves only adding or removing this account’s own SSH keys and adding or removing passkeys; approve this change in the Ouroboros app on the Windows computer itself';
const MANAGED = { keys: [{ sha: 'ab'.repeat(32), type: 'ssh-ed25519', fingerprint: 'SHA256:example', comment: 'example-laptop' }], admin: false, error: '' };
const keyRemoveClick = (sha = 'ab'.repeat(32)) => ({ target: { closest: () => ({ disabled: false, hasAttribute: (name) => name === 'data-win-hosting-key-remove', getAttribute: () => sha }) } });

test('a browser without the desktop app or a usable passkey changes nothing and says why', async (t) => {
    const previews = [];
    const sent = [];
    let elevated = false;
    let remote = false;
    const win = withApi(t, {
        windowsHostingStatus: async () => view(MIXED, { receipt_present: true, managed_keys: MANAGED }),
        setWindowsHosting: async () => { sent.push('enable'); return {}; },
        windowsHostingUndo: async () => { sent.push('undo'); return {}; },
        windowsHostingSetup: async () => { sent.push('setup'); return {}; },
        windowsHostingPreview: async (body) => { previews.push(body); return { preview_id: PREVIEW_ID, lines: ['Windows account: example'], state: 'pending', elevated, remote, local_only: remote ? '' : LOCAL_ONLY_WORDS }; },
        windowsHostingPreviewState: async () => ({ preview_id: PREVIEW_ID, state: 'pending' }),
        passkeys: { revokeKey: async () => { sent.push('revoke'); return {}; } },
    });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async () => true, copy: async () => {} });
    await settle();
    block.nodes.toggle.checked = true;  // the switch (CLI, start at sign-in) is never approved from another device
    await block.nodes.toggle.fire('change');
    await settle();
    assert.equal(block.nodes.toggle.checked, false, 'the switch goes back: nothing was changed');
    assert.match(block.nodes.status.textContent, /A passkey approves only adding or removing this account’s own SSH keys/);
    assert.match(block.nodes.status.textContent, /Nothing was changed/);
    const shownLines = walk(block.nodes.status).map((node) => node.textContent).join('\n');
    assert.match(shownLines, /Windows account: example/, 'the host’s words for the change stay readable');
    elevated = true;  // Undo of server changes needs administrator rights: never approved from another device
    await block.nodes.undo.fire('click');
    await settle();
    assert.match(block.nodes.status.textContent, /needs Windows administrator rights, so it is approved only in the Ouroboros app/);
    assert.doesNotMatch(block.nodes.status.textContent, /Waiting for Windows|Done/);
    elevated = false;
    remote = true;  // removing an own key may be approved with a passkey, but not on a page without https
    await block.section.fire('click', keyRemoveClick());
    await settle();
    assert.match(block.nodes.status.textContent, /https address with a host name/);
    assert.deepEqual(sent, [], 'no press goes out without an approval');
    assert.equal(previews.length, 3, 'the host still words each change');
    desktopApp(win, null);  // an app window older than the running version
    block.nodes.toggle.checked = true;
    await block.nodes.toggle.fire('change');
    await settle();
    assert.match(block.nodes.status.textContent, /older than the running version/);
    assert.deepEqual(sent, []);
});

// A browser on another device at the computer's https address, with a passkey; `get` stands for its passkey prompt.
function remoteBrowser(win, get) {
    Object.assign(win, {
        isSecureContext: true,
        location: { protocol: 'https:', hostname: 'pc.example.test', origin: 'https://pc.example.test' },
        PublicKeyCredential: { parseRequestOptionsFromJSON: (options) => ({ parsed: options }), parseCreationOptionsFromJSON: (options) => ({ parsed: options }) },
        navigator: { credentials: { get, create: get } },
    });
}

test('on another device a passkey approves removing an own key after its words are shown; the switch stays on the PC', async (t) => {
    const sent = [];
    const asked = [];
    const calls = [];
    let remote = true;
    const win = withApi(t, {
        windowsHostingStatus: async () => view(MIXED, { managed_keys: MANAGED }),
        setWindowsHosting: async (...args) => { sent.push(['enable', ...args]); return view(MIXED, { hosting: false }); },
        windowsHostingPreview: async () => ({ preview_id: PREVIEW_ID, lines: ['Windows account: example'], state: 'pending', elevated: false, remote, local_only: remote ? '' : LOCAL_ONLY_WORDS }),
        windowsHostingPreviewState: async () => ({ preview_id: PREVIEW_ID, state: 'approved' }),
        passkeys: {
            view: async () => ({ available: true, passkeys: [{ id: 'cred', origin: 'https://pc.example.test', name: 'Example phone' }], pending: [] }),
            approveBegin: async (id) => { calls.push(['begin', id]); return { token: 'tok', options: { challenge: 'c' } }; },
            approveFinish: async (token, credential) => { calls.push(['finish', token, credential]); return { approved: true, preview_id: PREVIEW_ID }; },
            revokeKey: async (...args) => { sent.push(['revoke', ...args]); return { removed: 'SHA256:example', keys: [] }; },
        },
    });
    let answer = () => ({ toJSON: () => ({ id: 'cred', response: {} }) });
    remoteBrowser(win, async (options) => answer(options));
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async (options) => { asked.push(options); return true; }, copy: async () => {} });
    await settle();
    await block.section.fire('click', keyRemoveClick());
    await settle();
    assert.match(fmt(asked[0].body, asked[0].bodyParams), /Windows account: example/, 'the host’s own words come before the passkey');
    assert.equal(asked[0].confirmLabel, 'Approve with passkey');
    assert.deepEqual(calls.map((call) => call[0]), ['begin', 'finish']);
    assert.deepEqual(calls[1][2], { id: 'cred', response: {} });
    assert.deepEqual(sent[0], ['revoke', 'ab'.repeat(32), PREVIEW_ID]);
    answer = () => { throw Object.assign(new Error('The operation either timed out or was not allowed.'), { name: 'NotAllowedError' }); };
    await block.section.fire('click', keyRemoveClick());
    await settle();
    assert.match(block.nodes.status.textContent, /Not approved, so nothing was changed/);
    assert.equal(sent.length, 1, 'a cancelled passkey sends no press');
    remote = false;
    const begun = calls.length;
    block.nodes.toggle.checked = false;
    await block.nodes.toggle.fire('change');
    await settle();
    assert.match(block.nodes.status.textContent, /approve this change in the Ouroboros app on the Windows computer itself/);
    assert.equal(calls.length, begun, 'no passkey is asked for the switch');
    assert.equal(sent.length, 1, 'and no press goes out');
});

test('on another device a key pasted into Set up for a standard account is added with a passkey', async (t) => {
    const previews = [];
    const added = [];
    const win = withApi(t, {
        windowsHostingStatus: async () => view([{ id: 'key_authorized', state: 'missing', code: 'no_keys' }],
            { account: { ...ACCOUNT, is_admin_target: false, uac_admin: false, elevation_type: 1, key_file: 'own' } }),
        windowsHostingPreview: async (body) => { previews.push(body); return { preview_id: PREVIEW_ID, lines: ['Windows account: example'], state: 'pending', elevated: false, remote: true, local_only: '' }; },
        windowsHostingAuthorizeKey: async (...args) => { added.push(args); return { written: true, comment_dropped: false, needs_setup: false }; },
        passkeys: {
            view: async () => ({ available: true, passkeys: [{ id: 'cred', origin: 'https://pc.example.test', name: 'Example phone' }], pending: [] }),
            approveBegin: async () => ({ token: 'tok', options: { challenge: 'c' } }),
            approveFinish: async () => ({ approved: true, preview_id: PREVIEW_ID }),
        },
    });
    remoteBrowser(win, async () => ({ toJSON: () => ({ id: 'cred', response: {} }) }));
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async (options) => {
        if (options.content) {
            const container = fakeDocument().createElement('div');
            options.content.mount(container);
            const area = walk(container).find((node) => node.tag === 'textarea');
            area.value = PASTED;
            area.fire('input');
        }
        return true;
    }, copy: async () => {} });
    await settle();
    await block.nodes.setup.fire('click');
    await settle();
    await settle();
    assert.deepEqual(previews, [{ operation: 'authorize_key', key: PASTED }], 'a key alone is the authorize_key change');
    assert.deepEqual(added, [[PASTED, PREVIEW_ID]]);
    assert.match(block.nodes.status.textContent, /Key added to your own key file/);
});

test('a key Ouroboros added is listed with Remove, and removing it is approved first', async (t) => {
    const revoked = [];
    const asked = [];
    const sha = 'ab'.repeat(32);
    const win = withApi(t, {
        windowsHostingStatus: async () => view(MIXED, { account: { ...ACCOUNT, is_admin_target: false, key_file: 'own' },
            managed_keys: { keys: [{ sha, type: 'ssh-ed25519', fingerprint: 'SHA256:example', comment: 'example-laptop' }], admin: false, error: '' } }),
        ...approvedHere(),
        passkeys: { revokeKey: async (...args) => { revoked.push(args); return { removed: 'SHA256:example', elsewhere: [], keys: [], keys_error: '' }; } },
    });
    desktopApp(win, async (id) => { asked.push(id); return { submitted: true }; });
    const block = fakePage();
    bindWindowsHosting(block.page, { ask: async () => true, copy: async () => {} });
    await settle();
    assert.match(block.nodes.keys.innerHTML, /SHA256:example/);
    assert.match(block.nodes.keys.innerHTML, /data-win-hosting-key-remove="abab/);
    assert.match(block.nodes.keys.innerHTML, /needs no administrator rights/);
    const button = { disabled: false, hasAttribute: (name) => name === 'data-win-hosting-key-remove', getAttribute: () => sha };
    await block.section.fire('click', { target: { closest: () => button } });
    await settle();
    assert.deepEqual(asked, [PREVIEW_ID]);
    assert.deepEqual(revoked, [[sha, PREVIEW_ID]]);
    assert.match(block.nodes.status.textContent, /Removed the line Ouroboros added for key SHA256:example/);
    assert.match(block.nodes.status.textContent, /Circles/);
});

test('a removed key is described by what was done, with the same key’s other lines named when there are any', () => {
    const clean = keyRemovedLine({ removed: 'SHA256:example', elsewhere: [], keys_error: '' });
    assert.equal(clean.tone, 'ok');
    assert.match(clean.text, /Removed the line Ouroboros added for key SHA256:example/);
    assert.match(clean.text, /Other ways of signing in and connections already open are unchanged/);
    assert.doesNotMatch(clean.text, /refused|denied/);
    const other = keyRemovedLine({ removed: 'SHA256:example', elsewhere: ['1 other line with the same key'], keys_error: '' });
    assert.equal(other.tone, 'warn');
    assert.match(other.text, /The file still has 1 other line with the same key, as it was/);
    const unread = keyRemovedLine({ removed: 'SHA256:example', elsewhere: [], keys_error: 'access denied' });
    assert.equal(unread.tone, 'warn');
    assert.match(unread.text, /could not be read again: access denied/);
});

test('a standard account’s key needs no Windows administrator rights, in those words', () => {
    const standard = view([{ id: 'network_category', state: 'missing', code: 'public_network', offer: [] }],
        { account: { ...ACCOUNT, is_admin_target: false, key_file: 'own' } });
    const text = setupDialogText(standard, { actions: ['user_key'] });
    assert.match(text.notice, /Adding a key needs no Windows administrator rights/);
    assert.doesNotMatch(JSON.stringify(text), /needs no approval|no approval needed/);
    assert.match(text.actions.find((row) => row.label === 'Key').value, /needs no Windows administrator rights/);
});

test('a cancelled or lost approval sends no press', async (t) => {
    const sent = [];
    for (const [answer, state, words] of [[{ cancelled: true }, 'approved', /Not approved/],
        [{ submitted: false, error: 'The desktop app could not send the approval.' }, 'approved', /could not send/],
        [{ submitted: true }, 'stale', /did not reach Ouroboros/]]) {
        const win = withApi(t, {
            windowsHostingStatus: async () => view(MIXED),
            setWindowsHosting: async () => { sent.push('enable'); return {}; },
            ...approvedHere([], state),
        });
        desktopApp(win, async () => answer);
        const block = fakePage();
        const dispose = bindWindowsHosting(block.page, { ask: async () => true, copy: async () => {} });
        await settle();
        block.nodes.toggle.checked = true;
        await block.nodes.toggle.fire('change');
        await settle();
        assert.match(block.nodes.status.textContent, words);
        assert.equal(block.nodes.toggle.checked, false);
        dispose();
    }
    assert.deepEqual(sent, []);
});

test('the card asks the translator for its own words, never for a network, an account, a key, a path or an error', async (t) => {
    const page = overlayPage(t, { entries: { 'this network': { text: 'эта сеть' } } });
    const custom = { ...ACCOUNT, is_admin_target: false, key_file: 'custom', key_file_value: 'C:\\quill\\keys' };
    const pending = [{ id: 'network_category', state: 'missing', code: 'public_network', offer: [{ id: 7, alias: 'Wi-Fi', name: 'Quill home' }] },
        { id: 'key_authorized', state: 'missing', code: 'custom_key_file' }, { id: 'service_running_auto', state: 'missing', code: 'not_running' }];
    const asked = [];
    let answer = async () => { throw Object.assign(new Error('x'), { status: 500, body: { error: 'quill holds the port' } }); };
    const win = withApi(t, {
        windowsHostingStatus: async () => view(pending, { account: custom, hosting: true, door: { listening: false, error: 'port 22 is held by quill.exe' },
            managed_keys: { keys: [{ sha: 'ab', type: 'ssh-ed25519', comment: 'quill@laptop', fingerprint: 'SHA256:quillprint' }] },
            first_connect: { user: 'quill', computer: 'QUILL-PC', fingerprints: ['SHA256:quillhost'] } }),
        windowsHostingPreview: async () => ({ preview_id: PREVIEW_ID, title: 'Turn off?', lines: ['Windows account: quill'], remote: true }),
        setWindowsHosting: (...args) => answer(...args),
        ...approvedHere([], 'approved'),
        passkeys: { view: async () => ({ available: true, passkeys: [{ id: 'c1', name: 'Quill phone', origin: 'https://quill.example.test', fingerprint: 'AA quill', last_used: '2026-12-24T10:00:00Z' }],
            pending: [{ pending_id: 'p1', name: 'Quill tablet', origin: 'https://quill.example.test', code: 'QUILL7' }] }) },
    });
    desktopApp(win, async () => ({ submitted: true }));
    const block = fakePage();
    const dispose = bindWindowsHosting(block.page, { ask: async (options) => { asked.push(options); return false; }, copy: async () => {} });
    await settle();
    await settle();
    const { nodes } = block, said = [nodes['toggle-note'].textContent];
    await nodes.setup.fire('click');
    const container = fakeDocument().createElement('section');
    asked[0].content.mount(container);
    const choices = walk(container).map((node) => node.textContent).filter(Boolean);
    // A switch refused by the host, one saved in part, and an outcome that names what went wrong.
    nodes.toggle.checked = false;
    await nodes.toggle.fire('change');
    assert.equal(nodes.status.textContent, 'Quill holds the port.');
    assert.equal(nodes.status.children.some((child) => 'i18nServer' in child.dataset), true, 'the host answered: its sentence is marked as its own');
    answer = async () => ({ hosting: true, steps: { cli: { state: 'failed', error: 'quill.exe is open' } } });
    nodes.toggle.checked = true;
    await nodes.toggle.fire('change');
    said.push(nodes.status.textContent, outcomeLine({ state: 'failed', outcome: 'incomplete', error: 'quill denied' }).text,
        outcomeLine({ state: 'failed', outcome: 'undo_incomplete', differences: ['the network Quill home'] }).text, outcomeLine({ state: 'failed', error: 'quill denied' }).text,
        keyRemovedLine({ removed: 'SHA256:quillprint', elsewhere: ['a line from quill'], keys_error: 'quill holds it' }).text, ...choices);
    assert.match(said[1], /^Turned on, but not every part: the ouroboros command: quill\.exe is open\.$/);
    assert.ok(choices.includes('Mark “Quill home” (Wi-Fi) as a home or work network'), choices.join(' | '));
    const drawn = page.draw([...['list', 'keys', 'passkeys', 'first-connect'].map((name) => nodes[name].innerHTML), ...said.map((words) => `<p>${words}</p>`)].join(''));
    assert.match(drawn.textContent, /Windows treats “Quill home” \(Wi-Fi\) as a public network.*keys from C:\\quill\\keys, which Set up does not write/s);
    assert.match(drawn.textContent, /quill@laptop.*Quill phone.*https:\/\/quill\.example\.test · AA quill · last used 2026-12-24 10:00 UTC.*Quill tablet \(waiting to be added\).*match code QUILL7/s);
    const templates = page.asked();
    assert.deepEqual(templates.filter((words) => /quill/i.test(words)), []);
    for (const words of ['Not running. Set up starts it and makes it start with Windows.', 'Mark {network} as a home or work network', '{name} (waiting to be added)', 'Undo could not put everything back: {differences}',
        'Turned on, but not every part: {steps}.', 'the ouroboros command', 'On, but Ouroboros is not listening for linked computers yet: {error}',
        'On your other computer, introduce this one by the SSH name <1></1> (or put this computer’s address after the @).']) assert.ok(templates.includes(words), words);
    assert.ok(templates.some((words) => /^(?:· )?match code$/.test(words)));
    dispose();
});
