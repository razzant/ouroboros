import assert from 'node:assert/strict';
import test from 'node:test';

import { STATE_READ_LIFETIME_MS, apiClient } from '../modules/api_client.js';
import { pendingMisses } from '../modules/i18n.js';
import { initSettings } from '../modules/settings.js';
import { bindAutostartControl, onAutostartRead, readAutostart } from '../modules/settings_autostart.js';
import { ENGLISH, RUSSIAN, overlaid, speak } from './helpers/overlay_page.js';
import { world } from './helpers/settings_dom.js';
import { clock, observe } from './state_read_fixture.js';

function fakeWindow() {
    const listeners = new Map();
    return {
        addEventListener: (type, fn) => listeners.set(type, fn),
        removeEventListener: (type, fn) => { if (listeners.get(type) === fn) listeners.delete(type); },
        fire: (type, event) => listeners.get(type)?.(event),
        has: (type) => listeners.has(type),
    };
}

function fakeBlock(kind = 'autostart') {
    let onChange = null;
    let disabled = false;
    const box = {
        checked: false,
        taken: 0,  // how often it was disabled: a browser drops the focus from it then
        get disabled() { return disabled; },
        set disabled(value) { if (value && !disabled) box.taken += 1; disabled = value; },
        addEventListener: (type, fn) => { if (type === 'change') onChange = fn; },
        removeEventListener: (type, fn) => { if (onChange === fn) onChange = null; },
    };
    const status = { textContent: '', dataset: {} };
    const section = {
        hidden: true,
        querySelector: (selector) => ({
            [`[data-${kind}-toggle]`]: box, [`[data-${kind}-status]`]: status, '[data-background-row]': section,
        })[selector] || null,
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
        // The form leaves with its page, in its own window (the test may have made another), and hears no later test.
        globalThis.window = win;
        win.fire('pagehide', { persisted: false });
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
    const startupRow = { hidden: false };  // as the page draws it
    const section = {
        hidden: true,
        querySelector: (selector) => ({
            '[data-setting-row="computer:autostart"]': startupRow, '[data-autostart-toggle]': startup, '[data-autostart-status]': startupStatus,
            '[data-background-row]': row, '[data-background-toggle]': background, '[data-background-status]': backgroundStatus,
        })[selector] || null,
    };
    const page = { querySelector: (selector) => (selector === '[data-autostart-settings]' ? section : null) };
    const click = (box, name, checked) => { box.checked = checked; return handlers.get(name)?.(); };
    return { page, section, row, startupRow, startup, background, startupStatus, backgroundStatus, handlers, click };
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

test('Settings opens the page and says that it is shown: one visit, each switch read once; shown again, both are read anew', async (t) => {
    const { env, state, layers, showPage } = world(t);
    const reads = [];
    let server = 'off';
    // The list beside the page asks for the startup entry too, under its own signal: that read is not the page's.
    t.mock.method(apiClient, 'desktopAutostart', async (init) => { if (!init?.signal) reads.push('startup'); return { state: server }; });
    t.mock.method(apiClient, 'desktopBackground', async () => { reads.push('background'); return { state: server }; });
    const shell = initSettings({ state, layers, ws: env.ws, showPage });
    await shell.open('computer');
    await settle();
    assert.deepEqual(reads, ['startup', 'background']);
    const box = (name) => env.document.body.querySelector(`[data-${name}-toggle]`);
    assert.deepEqual([box('autostart').checked, box('background').checked], [false, false]);
    server = 'on';  // changed on the host while the owner was in Main
    await showPage('chat');
    await showPage('settings');
    await settle();
    assert.deepEqual(reads, ['startup', 'background', 'startup', 'background']);
    assert.deepEqual([box('autostart').checked, box('background').checked], [true, true]);
});

for (const [first, second] of [['startup', 'background'], ['background', 'startup']]) {
    test(`each switch is shown by its own answer, one still asked or in a state unknown here hides its own row alone: ${first} first`, async (t) => {
        const asked = { startup: [], background: [] };
        const ask = (name) => () => { asked[name].push(deferred()); return asked[name].at(-1).promise; };
        const win = withHostReads(t, { startup: ask('startup'), background: ask('background') });
        const block = fakeSection();
        bindAutostartControl(block.page);
        const rows = { startup: block.startupRow, background: block.row };
        const shown = () => (block.section.hidden ? [] : [first, second].filter((name) => !rows[name].hidden));
        const answer = async (name, state) => { asked[name].at(-1).resolve({ state }); await settle(); };
        const again = () => win.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
        await settle();
        assert.deepEqual(shown(), []);
        await answer(first, 'on');
        assert.deepEqual([shown(), block[first].checked], [[first], true]);
        await answer(second, 'something_newer');
        assert.deepEqual(shown(), [first]);
        again();
        asked[second].at(-1).reject(new Error('offline'));
        await settle();
        assert.deepEqual(shown(), [first, second], 'a failed read is explained in its row');
        assert.match(block[`${second}Status`].textContent, /^Could not read the .*: offline$/);
        await answer(first, 'something_newer');
        assert.deepEqual(shown(), [second]);
        again();
        await answer(second, 'something_newer');
        assert.deepEqual(shown(), [], 'nothing to say about either: no empty group');
    });
}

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

test('why the host refused is the server’s sentence inside the line; the host’s own fact is a sentence to translate', async (t) => {
    const replies = [new Error('/Users/quill/Library: denied'), new Error('Host startup entry could not be read'), { state: 'unavailable', reason: 'Available only when the host runs the packaged desktop app.' }];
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
    const [denied, fixed, { reason }] = replies;
    assert.deepEqual(lines, [`Could not read the host startup entry: ${denied.message}`, `Could not read the host startup entry: ${fixed.message}`, reason]);
    assert.deepEqual(pendingMisses('server').filter((key) => key !== denied.message), [fixed.message], 'the page asks for it as the server’s');
    assert.deepEqual(pendingMisses(), ['Could not read the {setting}: {reason}', 'host startup entry']);
    assert.deepEqual(overlaid(() => lines.map((line) => `<p>${line}</p>`).join('')).asked, ['Could not read the {setting}: {reason}', 'host startup entry', reason]);
});

// The startup entry is one fact for the switch and for the row of Settings' list beside it (settings_home.js), which
// hears the host's answers here and reads through the same door. Reads and changes the test answers itself, of whichever
// switch its block holds.
function heldHost(t) {
    const host = { reads: [], writes: [], heard: [] };
    const hold = (list) => (...args) => { list.push(Object.assign(deferred(), { args })); return list.at(-1).promise; };
    const [read, write] = [hold(host.reads), hold(host.writes)];
    host.window = withApi(t, { read, write });
    t.mock.method(apiClient, 'desktopBackground', read);
    t.mock.method(apiClient, 'setDesktopBackground', write);
    t.after(onAutostartRead((snapshot) => host.heard.push(snapshot?.state ?? 'unknown')));
    return host;
}

test('a change the host confirmed is heard at once, and a read asked before it never speaks over it', async (t) => {
    const host = heldHost(t);
    const block = fakeBlock();
    bindAutostartControl(block.page);
    host.reads[0].resolve({ state: 'off' });
    await settle();
    const list = readAutostart();  // the list's own read, still out when the owner presses
    const pressed = block.click(true);
    host.writes[0].resolve({ state: 'on' });
    await pressed;
    assert.deepEqual(host.heard, ['off', 'on']);
    host.reads[1].resolve({ state: 'off' });  // what the host held when it was asked
    await list;
    assert.deepEqual([host.heard, block.box.checked], [['off', 'on'], true]);
    assert.equal(host.reads.length, 2, 'nothing is read for a confirmed change');
});

test('a read that fails after a confirmed change lets no older one speak over that change; one asked after the change still does', async (t) => {
    const host = heldHost(t);
    const block = fakeBlock();
    bindAutostartControl(block.page);
    const pressed = block.click(true);  // the switch's own first read is still out
    host.writes[0].resolve({ state: 'on' });
    await pressed;
    const after = readAutostart(), failed = readAutostart();
    host.reads[2].reject(new Error('offline'));
    await assert.rejects(failed, /offline/);
    host.reads[0].resolve({ state: 'off' });  // what the host held before the change
    await settle();
    assert.deepEqual([host.heard, block.box.checked], [['on', 'unknown'], true]);
    host.reads[1].resolve({ state: 'other_copy' });
    await after;
    assert.deepEqual([host.heard, block.box.checked], [['on', 'unknown', 'other_copy'], false]);
});

test('a form left before its answer came still tells it: the confirmed change, or what a refusal left in place', async (t) => {
    const host = heldHost(t);
    const leave = async (wanted) => {
        const block = fakeBlock();
        const dispose = bindAutostartControl(block.page);
        host.reads.at(-1).resolve({ state: wanted ? 'off' : 'on' });
        await settle();
        const pressed = block.click(wanted);
        dispose();
        host.heard.length = 0;
        return { block, pressed };
    };
    const confirmed = await leave(true);
    host.writes[0].resolve({ state: 'on' });
    await confirmed.pressed;
    assert.deepEqual(host.heard, ['on']);
    assert.equal(confirmed.block.box.disabled, true, 'the form that was left is not painted');

    const refused = await leave(false);
    host.writes[1].reject(new Error('access denied'));
    await settle();
    host.reads.at(-1).resolve({ state: 'on' });
    await refused.pressed;
    assert.deepEqual(host.heard, ['on'], 'read again after the refusal: the entry is still there');

    const unreadable = await leave(false);
    host.writes[2].reject(new Error('access denied'));
    await settle();
    host.reads.at(-1).reject(new Error('offline'));
    await unreadable.pressed;
    assert.deepEqual(host.heard, ['unknown'], 'and nobody knows it when that read fails too');
});

const LANDS = {
    read: (host) => host.reads.at(-1).resolve({ state: 'off' }),  // asked before the host applied the change
    failure: (host) => host.reads.at(-1).reject(new Error('offline')),
    change: (host) => host.writes.at(-1).resolve({ state: 'on' }),
};
const ORDERS = [['read', 'then', 'change'], ['change', 'then', 'read'], ['change', 'then', 'failure'],
    ['read', 'in one tick with', 'change'], ['failure', 'in one tick with', 'change']];
for (const kind of ['autostart', 'background']) for (const [first, how, second] of ORDERS) {
    test(`the page opened again takes the change its earlier form was still making, its switch never disabled: ${kind}, ${first} ${how} ${second}`, async (t) => {
        const host = heldHost(t);
        const left = fakeBlock(kind);
        const dispose = bindAutostartControl(left.page);
        LANDS.read(host);
        await settle();
        void left.click(true);
        dispose();
        const again = fakeBlock(kind);
        bindAutostartControl(again.page);
        LANDS[first](host);
        if (how === 'then') {
            await settle();
            assert.equal(again.box.checked, first === 'change');
        }
        LANDS[second](host);
        await settle();
        assert.deepEqual([again.box.checked, again.box.taken, again.status.textContent], [true, 0, '']);
    });
}

for (const kind of ['autostart', 'background']) for (const first of ['confirmed', 'refused']) {
    test(`changes reach the host one at a time, in the order they were pressed, also by forms left since: ${kind}, the first ${first} late`, async (t) => {
        const host = heldHost(t);
        const press = async (wanted) => {  // the page is opened, its switch read and pressed
            const block = fakeBlock(kind);
            const dispose = bindAutostartControl(block.page);
            host.reads.at(-1).resolve({ state: wanted ? 'off' : 'on' });
            await settle();
            void block.click(wanted);
            await settle();
            return { ...block, dispose };
        };
        (await press(true)).dispose();
        (await press(false)).dispose();  // the host has applied On and not answered it yet
        const { box, status } = await press(false);  // opened once more, the page still says On
        const sent = () => host.writes.map(({ args }) => args[0]);
        assert.deepEqual(sent(), [true], 'two at once the host may apply, and answer, in either order');
        if (first === 'confirmed') host.writes[0].resolve({ state: 'on' });
        else host.writes[0].reject(new Error('access denied'));
        await settle();
        assert.deepEqual([sent(), box.checked, box.disabled], [[true, false], false, true], 'the switch holds its own press, not the earlier answer');
        host.writes[1].resolve({ state: 'off' });
        await settle();
        assert.deepEqual(sent(), [true, false, false]);
        host.writes[2].resolve({ state: 'off' });
        await settle();
        if (first === 'refused') host.reads.at(-1).resolve({ state: 'on' });  // read back for the refusal, before the changes after it
        await settle();
        assert.deepEqual([box.checked, box.disabled, box.taken, status.textContent], [false, false, 1, ''], 'the last press stands');
        if (kind === 'autostart') assert.equal(host.heard.at(-1), 'off', 'and the list\'s row says the same');
    });
}

test('a failed read leaves the entry unknown and outranks no answer; one its own signal ended says nothing', async (t) => {
    const host = heldHost(t);
    const older = readAutostart(), newer = readAutostart();
    host.reads[1].reject(new Error('offline'));
    await assert.rejects(newer, /offline/);
    host.reads[0].resolve({ state: 'on' });
    await older;
    assert.deepEqual(host.heard, ['unknown', 'on'], 'the answer asked before the failure stands when it comes');
    const list = new AbortController();
    const dropped = readAutostart({ signal: list.signal });
    assert.equal(host.reads[2].args[0].signal, list.signal, 'the list ends its own read');
    list.abort();
    host.reads[2].reject(new DOMException('ended', 'AbortError'));
    await assert.rejects(dropped, { name: 'AbortError' });
    assert.deepEqual(host.heard, ['unknown', 'on']);
});

test('a switch that could not be read takes the next answer another reader is given; a refused change keeps its words over it', async (t) => {
    const host = heldHost(t);
    const block = fakeBlock();
    bindAutostartControl(block.page);
    host.reads[0].reject(new Error('offline'));
    await settle();
    assert.deepEqual([block.box.disabled, block.status.textContent], [true, 'Could not read the host startup entry: offline']);
    const list = async (state) => { const read = readAutostart(); host.reads.at(-1).resolve({ state }); await read; };
    await list('on');
    assert.deepEqual([block.box.checked, block.box.disabled, block.status.textContent], [true, false, ''], 'the list read it: so does the switch');
    const pressed = block.click(false);
    await list('on');
    assert.equal(block.box.disabled, true, 'a change on its way holds the switch over a read');
    host.writes[0].reject(new Error('access denied'));
    await settle();
    host.reads.at(-1).resolve({ state: 'on' });  // read back for the refusal; the list is given a newer answer in the same tick
    await Promise.all([list('off'), pressed]);
    assert.equal(block.box.checked, false, 'the refusal stands over the newest answer');
    await list('on');
    assert.deepEqual([block.box.checked, block.box.disabled, block.status.textContent],
        [true, false, 'Could not change the host startup entry: access denied'], 'a later answer moves the switch under them');
    host.window.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    host.reads.at(-1).resolve({ state: 'on' });
    await settle();
    assert.equal(block.status.textContent, '', 'shown again, the page says what the host holds');
});

test('after a failed change that could not be read back, no read asked before it failed tells anything, one asked while it was out included; a fresh one gives the switch its state and leaves the refusal\'s words', async (t) => {
    const host = heldHost(t);
    const block = fakeBlock();
    bindAutostartControl(block.page);
    LANDS.read(host);
    await settle();
    const before = readAutostart();  // the list's own read, still out when the owner presses
    const pressed = block.click(true);
    const during = readAutostart();  // asked while the change is out, as another page or a reconnect does
    host.writes[0].reject(new Error('access denied'));
    await settle();
    LANDS.failure(host);  // read back for the refusal
    await pressed;
    const says = () => [host.heard.at(-1), block.box.checked, block.box.disabled, block.status.textContent, block.status.dataset.tone];
    const refusal = 'Could not change the host startup entry: access denied';
    const unknown = ['unknown', false, true, `${refusal}. Current host state could not be read; open this page again to retry.`, 'danger'];
    assert.deepEqual(says(), unknown);
    for (const [at, read] of [[1, before], [2, during]]) {
        host.reads[at].resolve({ state: 'off' });  // what the host held when it was asked: it may have applied the change since
        await read;
        assert.deepEqual(says(), unknown);
    }
    const failed = readAutostart();
    LANDS.failure(host);
    await assert.rejects(failed, /offline/);
    assert.deepEqual(says(), unknown, 'another reader\'s failure leaves the refusal its words');
    const fresh = readAutostart();
    host.reads.at(-1).resolve({ state: 'on' });
    await fresh;
    assert.deepEqual(says(), ['on', true, false, refusal, 'danger']);
});

for (const [kind, noun] of [['autostart', 'host startup entry'], ['background', 'background setting']]) for (const lands of ['before', 'after']) {
    test(`a page opened while a change was out does not keep the state it read then, once that change failed and could not be read back; a fresh read restores it: ${kind}, its own read landing ${lands} the two failures`, async (t) => {
        const host = heldHost(t);
        const left = fakeBlock(kind);
        const dispose = bindAutostartControl(left.page);
        LANDS.read(host);
        await settle();
        const pressed = left.click(true);
        dispose();
        const { page, section, box, status } = fakeBlock(kind);
        bindAutostartControl(page);
        const says = () => [section.hidden, box.checked, box.disabled, status.textContent];
        const own = async () => { host.reads[1].resolve({ state: 'off' }); await settle(); };  // it reached the host before the change
        if (lands === 'before') {
            await own();
            assert.deepEqual(says(), [false, false, false, '']);
        }
        host.writes[0].reject(new Error('connection lost'));
        await settle();
        LANDS.failure(host);  // read back by the form that was left
        await pressed;
        if (lands === 'after') await own();
        assert.deepEqual(says(), [false, false, true, `Could not read the ${noun}: offline`]);
        assert.equal(host.reads.length, 3, 'one read for each page and the read-back');
        host.window.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
        host.reads.at(-1).resolve({ state: 'on' });
        await settle();
        assert.deepEqual(says(), [false, true, false, '']);
    });
}

test('a refusal is said in the language the page speaks when it is painted, also over each later answer', async (t) => {
    const host = heldHost(t);
    const block = fakeBlock();
    bindAutostartControl(block.page);
    LANDS.read(host);
    await settle();
    const russian = { ...RUSSIAN, entries: { 'Could not change the {setting}: {reason}': { text: 'Не удалось изменить {setting}: {reason}' },
        'host startup entry': { text: 'автозапуск' }, 'Host startup entry could not be changed': { text: 'хост отказал' } } };
    speak(russian);
    t.after(() => speak(ENGLISH));
    const pressed = block.click(true);
    host.writes[0].reject(new Error('access denied'));
    await settle();
    speak(ENGLISH);  // chosen by another client while the state is read back
    LANDS.read(host);
    await pressed;
    assert.equal(block.status.textContent, 'Could not change the host startup entry: access denied');
    speak(russian);
    const list = readAutostart();
    LANDS.read(host);
    await list;
    assert.equal(block.status.textContent, 'Не удалось изменить автозапуск: access denied', 'a detail nobody translated stays as it came');
    const again = block.click(true);
    host.writes[1].reject(new Error('Host startup entry could not be changed'));
    await settle();
    LANDS.read(host);
    await again;
    assert.equal(block.status.textContent, 'Не удалось изменить автозапуск: хост отказал');
});

// The page over the app's real client: each request is held until the test answers it. A body that does not parse is
// one the connection cut short.
const CUT = Symbol('cut short');
const CLIENT = Object.fromEntries(['desktopAutostart', 'setDesktopAutostart', 'desktopBackground', 'setDesktopBackground'].map((name) => [name, apiClient[name]]));
function wire(t) {
    for (const [name, call] of Object.entries(CLIENT)) t.mock.method(apiClient, name, call);
    const net = { sent: [], window: fakeWindow() };
    const previousWindow = globalThis.window;
    globalThis.window = net.window;
    t.mock.method(globalThis, 'fetch', (url, init = {}) => {
        const request = Object.assign(deferred(), { method: init.method || 'GET', body: init.body, signal: init.signal });
        net.sent.push(request);
        return request.promise;
    });
    net.answer = async (body, at = -1) => {
        net.sent.at(at).resolve({ ok: true, status: 200, json: async () => { if (body === CUT) throw new SyntaxError('Unexpected end of JSON input'); return body; } });
        await settle();
    };
    net.posts = () => net.sent.filter(({ method }) => method === 'POST').map(({ body }) => JSON.parse(body).enabled);
    t.after(() => { net.window.fire('pagehide', { persisted: false }); globalThis.window = previousWindow; });
    return net;
}
const UNCONFIRMED = /did not confirm.*may still take effect/;

for (const kind of ['autostart', 'background']) {
    test(`a change the host never answers ends: its outcome is said to be unknown, the host's state is read and shown, and the next press goes out: ${kind}`, async (t) => {
        const net = wire(t), advance = clock(t, STATE_READ_LIFETIME_MS);
        const block = fakeBlock(kind);
        bindAutostartControl(block.page);
        await net.answer({ state: 'off' });
        void block.click(true);
        await settle();
        const [, stalled] = net.sent;
        await advance(STATE_READ_LIFETIME_MS);
        assert.equal(stalled.signal?.aborted, true);
        assert.deepEqual(net.sent.map(({ method }) => method), ['GET', 'POST', 'GET'], 'the change is not sent again; the host is asked what it holds');
        await net.answer({ state: 'on' });
        assert.deepEqual([block.box.checked, block.box.disabled], [true, false]);
        assert.match(block.status.textContent, UNCONFIRMED);
        void block.click(false);
        await settle();
        await net.answer({ state: 'off' });
        assert.deepEqual([net.posts(), block.box.checked, block.box.disabled, block.status.textContent], [[true, false], false, false, '']);
    });
}

test('a form opened again while a change of the one before it hangs is not held by it for good', async (t) => {
    const net = wire(t), advance = clock(t, STATE_READ_LIFETIME_MS);
    const left = fakeBlock();
    const dispose = bindAutostartControl(left.page);
    await net.answer({ state: 'off' });
    void left.click(true);
    dispose();
    const { page, box, click } = fakeBlock();
    bindAutostartControl(page);
    await net.answer({ state: 'on' });
    void click(false);
    await settle();
    assert.deepEqual(net.posts(), [true]);
    await advance(STATE_READ_LIFETIME_MS);
    assert.deepEqual(net.posts(), [true, false]);
    await net.answer({ state: 'off' }, net.sent.findLastIndex(({ method }) => method === 'POST'));
    assert.deepEqual([box.checked, box.disabled], [false, false]);
});

test('when the read after an unanswered change hangs too, the switch says that nothing is known and lets go of the press', async (t) => {
    const net = wire(t), advance = clock(t, STATE_READ_LIFETIME_MS);
    const { page, box, status, click } = fakeBlock();
    bindAutostartControl(page);
    await net.answer({ state: 'off' });
    void click(true);
    await advance(2 * STATE_READ_LIFETIME_MS);
    assert.equal(box.disabled, true);
    assert.match(status.textContent, UNCONFIRMED);
    assert.match(status.textContent, /Current host state could not be read; open this page again to retry\./);
    net.window.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
    await net.answer({ state: 'on' });
    assert.deepEqual([box.checked, box.disabled, status.textContent], [true, false, '']);
});

for (const [what, body] of [['cut short', CUT], ['that names no state', { error: 'proxy' }], ['of null', null]]) {
    test(`a reply ${what} is no answer of the host: it takes no state away, leaves a change unconfirmed and is explained on a first read`, async (t) => {
        const net = wire(t), heard = [];
        t.after(onAutostartRead((snapshot) => heard.push(snapshot?.state ?? 'unknown')));
        const { page, section, box, status, click } = fakeBlock();
        bindAutostartControl(page);
        await net.answer(body);
        assert.deepEqual([section.hidden, box.disabled], [false, true]);
        assert.match(status.textContent, /^Could not read the host startup entry: \w/);
        net.window.fire('ouro:settings-page-shown', { detail: { path: 'computer' } });
        await net.answer({ state: 'on' });
        const list = observe(readAutostart());
        await net.answer(body);
        assert.ok(list.error, 'the reader is told that nothing was read');
        assert.deepEqual([section.hidden, box.checked, box.disabled, status.textContent], [false, true, false, '']);
        assert.deepEqual(heard, ['unknown', 'on', 'unknown']);
        void click(false);
        await settle();
        await net.answer(body);
        await net.answer({ state: 'off' });
        assert.deepEqual([section.hidden, box.checked, box.disabled], [false, false, false]);
        assert.match(status.textContent, UNCONFIRMED);
    });
}

test('every state the host documents is an answer', async (t) => {
    const net = wire(t);
    for (const state of ['unavailable', 'off', 'on', 'other_copy', 'disabled_by_os']) {
        const read = readAutostart();
        await net.answer({ state });
        await read;
    }
});
