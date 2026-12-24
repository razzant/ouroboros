import assert from 'node:assert/strict';
import test from 'node:test';

import { apiClient } from '../modules/api_client.js';
import { bindAutostartControl } from '../modules/settings_autostart.js';
import { ENGLISH, RUSSIAN, overlaid, speak } from './helpers/overlay_page.js';

function fakeWindow() {
    const listeners = new Map();
    return {
        addEventListener: (type, fn) => listeners.set(type, fn),
        removeEventListener: (type, fn) => { if (listeners.get(type) === fn) listeners.delete(type); },
        fire: (type, event) => listeners.get(type)?.(event),
        has: (type) => listeners.has(type),
    };
}

function fakeBlock() {
    let onChange = null;
    const box = {
        checked: false,
        disabled: false,
        addEventListener: (type, fn) => { if (type === 'change') onChange = fn; },
        removeEventListener: (type, fn) => { if (onChange === fn) onChange = null; },
    };
    const status = { textContent: '', dataset: {} };
    const section = {
        hidden: true,
        querySelector: (selector) => ({ '[data-autostart-toggle]': box, '[data-autostart-status]': status })[selector] || null,
    };
    const page = { querySelector: (selector) => (selector === '[data-autostart-settings]' ? section : null) };
    const click = (checked) => { box.checked = checked; return onChange?.(); };
    return { page, section, box, status, click, bound: () => onChange !== null };
}

function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((ok, fail) => { resolve = ok; reject = fail; });
    return { promise, resolve, reject };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

function withApi(t, { read, write }) {
    const original = { read: apiClient.desktopAutostart, write: apiClient.setDesktopAutostart };
    apiClient.desktopAutostart = read;
    apiClient.setDesktopAutostart = write || (async () => { throw new Error('unexpected write'); });
    const win = fakeWindow();
    const previousWindow = globalThis.window;
    globalThis.window = win;
    t.after(() => {
        apiClient.desktopAutostart = original.read;
        apiClient.setDesktopAutostart = original.write;
        globalThis.window = previousWindow;
    });
    return win;
}

test('unknown states stay hidden; unavailable hosts show a disabled explanation', async (t) => {
    for (const state of ['something_newer', undefined]) {
        withApi(t, { read: async () => ({ state }) });
        const block = fakeBlock();
        bindAutostartControl(block.page);
        await settle();
        assert.equal(block.section.hidden, true, `state ${state} keeps the block hidden`);
        assert.equal(block.box.checked, false);
    }
});

test('the OS state paints the toggle and explains entries it does not own', async (t) => {
    let state = 'on';
    const win = withApi(t, { read: async () => ({ state }) });
    const block = fakeBlock();
    bindAutostartControl(block.page);
    await settle();
    assert.equal(block.section.hidden, false);
    assert.equal(block.box.checked, true);
    assert.equal(block.status.textContent, '');

    state = 'disabled_by_os'; // switched off in Windows Startup apps meanwhile
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(block.box.checked, false);
    assert.match(block.status.textContent, /Turned off in the host operating system/);
    assert.equal(block.status.dataset.tone, 'warn');

    state = 'other_copy';
    win.fire('ouro:settings-page-shown', { detail: { path: 'permissions' } });
    await settle();
    assert.match(block.status.textContent, /host operating system/, 'another Settings page does not trigger a read');
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.match(block.status.textContent, /from a different entry \(another copy/);
});

test('a click applies at once and a refused change shows what the OS now holds', async (t) => {
    const writes = [];
    let server = 'off';
    let refuse = false;
    let partial = false;
    withApi(t, {
        read: async () => ({ state: server }),
        write: async (enabled) => {
            writes.push(enabled);
            if (partial) server = enabled ? 'on' : 'off'; // the Run value landed, the switch clear did not
            if (refuse || partial) throw new Error('access denied');
            server = enabled ? 'on' : 'off';
            return { state: server };
        },
    });
    const block = fakeBlock();
    bindAutostartControl(block.page);
    await settle();
    await block.click(true);
    assert.deepEqual(writes, [true]);
    assert.equal(block.box.checked, true);
    assert.equal(block.box.disabled, false);

    refuse = true;
    await block.click(false);
    assert.deepEqual(writes, [true, false]);
    assert.equal(block.box.checked, true, 'the entry is still there, so the toggle says so');
    assert.match(block.status.textContent, /Could not change the host startup entry: access denied/);
    assert.equal(block.status.dataset.tone, 'danger');

    refuse = false;
    partial = true;
    await block.click(false);
    assert.equal(block.box.checked, false, 'a refusal after the first write is read back, not guessed');
    assert.equal(block.box.disabled, false);
    assert.equal(block.status.dataset.tone, 'danger');
});

test('a read that started before a click cannot repaint over the owner choice', async (t) => {
    const slowRead = deferred();
    withApi(t, {
        read: () => slowRead.promise,
        write: async () => ({ state: 'on' }),
    });
    const block = fakeBlock();
    block.section.hidden = false;
    bindAutostartControl(block.page);
    await block.click(true);
    slowRead.resolve({ state: 'off' });
    await settle();
    assert.equal(block.box.checked, true);
});

test('a failed write and failed read never assert a guessed host state', async (t) => {
    let unreadable = false;
    const win = withApi(t, {
        read: async () => {
            if (unreadable) throw new Error('read failed');
            return { state: 'off' };
        },
        write: async () => { unreadable = true; throw new Error('write failed'); },
    });
    const block = fakeBlock();
    bindAutostartControl(block.page);
    await settle();
    await block.click(true);
    assert.equal(block.box.disabled, true);
    assert.match(block.status.textContent, /Current host state could not be read/);
    assert.equal(block.status.dataset.tone, 'danger');
    unreadable = false;
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(block.box.checked, false);
    assert.equal(block.box.disabled, false);
});

test('a failed first read shows the block with the error and retries when the page is shown again', async (t) => {
    let failing = true;
    const win = withApi(t, {
        read: async () => {
            if (failing) throw new Error('systemctl did not answer');
            return { state: 'off' };
        },
    });
    const block = fakeBlock();
    bindAutostartControl(block.page);
    await settle();
    assert.equal(block.section.hidden, false, 'a lasting read error is explained, not hidden');
    assert.equal(block.box.disabled, true);
    assert.equal(block.status.textContent, 'Could not read the host startup entry: systemctl did not answer');
    assert.equal(block.status.dataset.tone, 'danger');
    failing = false;
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(block.box.disabled, false);
    assert.equal(block.status.textContent, '');
});

test('pagehide releases every listener the block took', async (t) => {
    const win = withApi(t, { read: async () => ({ state: 'off' }) });
    const block = fakeBlock();
    bindAutostartControl(block.page);
    await settle();
    win.fire('pagehide', { persisted: true });
    assert.equal(block.bound(), true, 'a bfcache hide keeps the page alive');
    win.fire('pagehide', { persisted: false });
    assert.equal(block.bound(), false);
    assert.equal(win.has('ouro:settings-page-shown'), false);
    assert.equal(win.has('pagehide'), false);
});

for (const reason of ['Sign-in startup needs a newer app build (7.2.0 or later).', 'Move Ouroboros to Applications before enabling sign-in startup.']) {
    test(reason, async (t) => {
        withApi(t, { read: async () => ({ state: 'unavailable', reason }) });
        const block = fakeBlock();
        bindAutostartControl(block.page);
        await settle();
        assert.equal(block.section.hidden, false);
        assert.equal(block.box.disabled, true);
        assert.equal(block.status.textContent, reason);
    });
}

function fakeSection() {
    const handlers = new Map();
    const control = (name) => ({
        checked: false,
        disabled: false,
        addEventListener: (type, fn) => { if (type === 'change') handlers.set(name, fn); },
        removeEventListener: (type, fn) => { if (handlers.get(name) === fn) handlers.delete(name); },
    });
    const startup = control('startup');
    const background = control('background');
    const startupStatus = { textContent: '', dataset: {} };
    const backgroundStatus = { textContent: '', dataset: {} };
    const row = { hidden: true };
    const section = {
        hidden: true,
        querySelector: (selector) => ({
            '[data-autostart-toggle]': startup, '[data-autostart-status]': startupStatus,
            '[data-background-row]': row, '[data-background-toggle]': background, '[data-background-status]': backgroundStatus,
        })[selector] || null,
    };
    const page = { querySelector: (selector) => (selector === '[data-autostart-settings]' ? section : null) };
    const click = (box, name, checked) => { box.checked = checked; return handlers.get(name)?.(); };
    return { page, section, row, startup, background, backgroundStatus, handlers, click };
}

function withBothApis(t, { background, setBackground }) {
    const saved = { read: apiClient.desktopBackground, write: apiClient.setDesktopBackground };
    apiClient.desktopBackground = background;
    apiClient.setDesktopBackground = setBackground || (async () => { throw new Error('unexpected write'); });
    t.after(() => {
        apiClient.desktopBackground = saved.read;
        apiClient.setDesktopBackground = saved.write;
    });
    return withApi(t, { read: async () => ({ state: 'off' }) });
}

test('the keep-running control applies at once and reads back what the host holds', async (t) => {
    let server = 'off';
    let refuse = false;
    const writes = [];
    withBothApis(t, {
        background: async () => ({ state: server }),
        setBackground: async (enabled) => {
            writes.push(enabled);
            if (refuse) throw new Error('settings locked');
            server = enabled ? 'on' : 'off';
            return { state: server };
        },
    });
    const block = fakeSection();
    bindAutostartControl(block.page);
    await settle();
    assert.equal(block.row.hidden, false);
    assert.equal(block.background.checked, false);
    await block.click(block.background, 'background', true);
    assert.deepEqual(writes, [true]);
    assert.equal(block.background.checked, true);
    refuse = true;
    await block.click(block.background, 'background', false);
    assert.equal(block.background.checked, true, 'a refused change shows the choice the host still holds');
    assert.match(block.backgroundStatus.textContent, /Could not change the background setting: settings locked/);
});

test('hosts without background mode show the reason on a disabled control', async (t) => {
    const reason = 'Not available on Linux yet: closing the window quits Ouroboros.';
    withBothApis(t, { background: async () => ({ state: 'unavailable', reason }) });
    const block = fakeSection();
    bindAutostartControl(block.page);
    await settle();
    assert.equal(block.row.hidden, false);
    assert.equal(block.background.disabled, true);
    assert.equal(block.backgroundStatus.textContent, reason);
});

test('one showing of the page re-reads both host controls and one pagehide releases both', async (t) => {
    let reads = 0;
    let server = 'off';
    const win = withBothApis(t, { background: async () => { reads += 1; return { state: server }; } });
    const block = fakeSection();
    bindAutostartControl(block.page);
    await settle();
    server = 'on'; // the desktop's first-close answer landed meanwhile
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(reads, 2);
    assert.equal(block.background.checked, true);
    win.fire('pagehide', { persisted: false });
    assert.equal(block.handlers.size, 0);
    assert.equal(win.has('ouro:settings-page-shown'), false);
});

function sharedSection() {
    const block = fakeSection();
    const attrs = (box) => {
        box.attrs = new Map();
        box.setAttribute = (name, value) => box.attrs.set(name, value);
        box.removeAttribute = (name) => box.attrs.delete(name);
    };
    attrs(block.startup);
    attrs(block.background);
    const note = { id: 'settings-autostart-note', hidden: true, textContent: '' };
    const startupStatus = block.section.querySelector('[data-autostart-status]');
    const lookup = block.section.querySelector;
    block.section.querySelector = (selector) => (selector === '[data-autostart-shared-note]' ? note : lookup(selector));
    return { ...block, note, startupStatus };
}

function withHostReads(t, { startup, background }) {
    const saved = { read: apiClient.desktopBackground };
    apiClient.desktopBackground = background;
    t.after(() => { apiClient.desktopBackground = saved.read; });
    return withApi(t, { read: startup });
}

test('an environment fact is a plain note, and two rows that share it say it once for both', async (t) => {
    const reason = 'Available only when the host runs the packaged desktop app.';
    let background = { state: 'unavailable', reason };
    const win = withHostReads(t, { startup: async () => ({ state: 'unavailable', reason }), background: async () => background });
    const block = sharedSection();
    bindAutostartControl(block.page);
    await settle();
    assert.equal(block.startupStatus.dataset.tone, undefined, 'a fact about the host is not a warning: no tone, no dot');
    assert.equal(block.backgroundStatus.dataset.tone, undefined);
    assert.equal(block.note.hidden, false);
    assert.equal(block.note.textContent, reason, 'one sentence for both rows');
    assert.equal(block.startupStatus.hidden, true);
    assert.equal(block.backgroundStatus.hidden, true);
    assert.equal(block.startup.attrs.get('aria-describedby'), 'settings-autostart-note');
    assert.equal(block.background.attrs.get('aria-describedby'), 'settings-autostart-note');
    // Different reasons stay under their own rows.
    background = { state: 'unavailable', reason: 'Not available on Linux yet: closing the window quits Ouroboros.' };
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(block.note.hidden, true);
    assert.equal(block.startupStatus.hidden, false);
    assert.equal(block.backgroundStatus.hidden, false);
    assert.match(block.backgroundStatus.textContent, /Not available on Linux yet/);
    assert.equal(block.startup.attrs.has('aria-describedby'), false);
    // A state the owner can change keeps its warning.
    background = { state: 'on' };
    win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await settle();
    assert.equal(block.note.hidden, true);
    assert.equal(block.startupStatus.textContent, reason);
    assert.equal(block.startupStatus.hidden, false);
});

test('what the operating system answered is a value of the line; the host’s own fact is a sentence to translate', async (t) => {
    const replies = [new Error('/Users/quill/Library: denied'), { state: 'unavailable', reason: 'Available only when the host runs the packaged desktop app.' }];
    let reply = null;
    withApi(t, { read: async () => { if (reply instanceof Error) throw reply; return reply; } });
    speak(RUSSIAN);
    t.after(() => speak(ENGLISH));
    const lines = [];
    for (reply of replies) {
        const block = fakeBlock();
        bindAutostartControl(block.page);
        await settle();
        lines.push(block.status.textContent);
    }
    assert.deepEqual(lines, ['Could not read the host startup entry: /Users/quill/Library: denied', replies[1].reason]);
    assert.deepEqual(overlaid(() => lines.map((line) => `<p>${line}</p>`).join('')).asked, ['Could not read the {setting}: {reason}', 'host startup entry', replies[1].reason]);
});
