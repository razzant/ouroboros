import test from 'node:test';
import assert from 'node:assert/strict';
import { createTelegramHost, hostCall, isTelegramHost, KEYBOARD_COLLAPSE_PX } from '../modules/host_telegram.js';
import { bindDialogLayer, createLayerStack } from '../modules/layers.js';

// The Telegram adapter (P3) against a fake SDK: present at boot, arriving late through the async tag, and an old
// client without the newer methods. Every host call goes through one gate; binding is idempotent; dispose releases.

function fakeSdk({ version = '8.0', scheme = 'light', methods = null } = {}) {
    const calls = [];
    const events = new Map();
    const all = ['ready', 'expand', 'disableVerticalSwipes', 'setHeaderColor', 'setBackgroundColor', 'setBottomBarColor', 'hideKeyboard',
        'requestFullscreen'];
    const app = {
        version, initData: 'query_id=1', colorScheme: scheme,
        safeAreaInset: { top: 0, bottom: 34, left: 0, right: 0 },
        contentSafeAreaInset: { top: 46, bottom: 0, left: 0, right: 0 },
        // Segment-wise, like the real SDK: 7.10 is newer than 7.7.
        isVersionAtLeast: (v) => {
            const a = String(version).split('.').map(Number), b = String(v).split('.').map(Number);
            for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
                if ((a[i] || 0) !== (b[i] || 0)) return (a[i] || 0) > (b[i] || 0);
            }
            return true;
        },
        onEvent(name, fn) { events.set(name, fn); calls.push(['onEvent', name]); },
        offEvent(name) { events.delete(name); calls.push(['offEvent', name]); },
        BackButton: {
            isVisible: false, handler: null,
            show() { this.isVisible = true; calls.push(['BackButton.show']); },
            hide() { this.isVisible = false; calls.push(['BackButton.hide']); },
            onClick(fn) { this.handler = fn; calls.push(['BackButton.onClick']); },
            offClick() { this.handler = null; calls.push(['BackButton.offClick']); },
        },
    };
    for (const name of methods || all) app[name] = (...args) => calls.push([name, ...args]);
    return { app, calls, events, fire: (name, detail) => events.get(name)?.(detail) };
}

function fakeWorld({ sdk = null, host = true, color = '#ffffff' } = {}) {
    const rootStyle = new Map();
    const timers = [];
    const listeners = new Map();
    const script = { handlers: new Map(), addEventListener(t, fn) { this.handlers.set(t, fn); }, removeEventListener(t) { this.handlers.delete(t); } };
    const doc = {
        documentElement: { dataset: host ? { ouroborosHost: 'telegram' } : {}, style: { setProperty: (k, v) => rootStyle.set(k, v) } },
        body: {}, activeElement: null,
        querySelector: (sel) => (sel.includes('telegram-web-app') ? script : null),
    };
    doc.activeElement = doc.body;
    const win = {
        Telegram: sdk ? { WebApp: sdk.app } : undefined,
        innerHeight: 800, visualViewport: { height: 800, listeners: new Map(), addEventListener(t, fn) { this.listeners.set(t, fn); }, removeEventListener(t) { this.listeners.delete(t); } },
        addEventListener(t, fn) { listeners.set(t, fn); }, removeEventListener(t) { listeners.delete(t); },
        setTimeout(fn, ms) { timers.push({ fn, ms }); return timers.length; }, clearTimeout() { timers.length = 0; },
        getComputedStyle: () => ({ getPropertyValue: () => color }),
    };
    const stack = { count: 0, popped: [], listeners: new Set(), size() { return this.count; },
        onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); },
        pop(reason) { this.popped.push(reason); this.count = Math.max(0, this.count - 1); this.emit(); },
        back(reason) { this.pop(reason); },
        emit() { this.listeners.forEach((fn) => fn({ size: this.count })); } };
    const theme = { source: null, refreshed: 0, setSystemSource(fn) { this.source = fn; return () => { this.source = null; }; }, refreshSystem() { this.refreshed += 1; } };
    return { doc, win, rootStyle, timers, listeners, script, stack, theme };
}

test('outside Telegram the adapter is a no-op; the host stamp or initData makes it active', () => {
    assert.equal(isTelegramHost({ win: {}, doc: { documentElement: { dataset: {} } } }), false);
    assert.equal(isTelegramHost({ win: { Telegram: { WebApp: { initData: '' } } }, doc: { documentElement: { dataset: {} } } }), false);
    assert.equal(isTelegramHost({ win: { Telegram: { WebApp: { initData: 'x' } } }, doc: { documentElement: { dataset: {} } } }), true);
    assert.equal(isTelegramHost({ win: {}, doc: { documentElement: { dataset: { ouroborosHost: 'telegram' } } } }), true);
    const sdk = fakeSdk();
    const w = fakeWorld({ sdk, host: false });
    sdk.app.initData = '';
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    assert.equal(adapter.bind(), false);
    assert.equal(sdk.calls.length, 0, 'a browser tab never calls the SDK');
    adapter.dispose();
});

test('the SDK present at boot: ready, expand, swipes off, chrome painted, insets mirrored, Back follows the stack', () => {
    const sdk = fakeSdk({ version: '7.7' });
    const w = fakeWorld({ sdk, color: 'rgb(13, 11, 15)' });
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    assert.equal(adapter.bind(), true);
    assert.equal(adapter.bind(), true, 'binding twice binds once');
    const names = sdk.calls.map((c) => c[0]);
    assert.deepEqual(names.slice(0, 3), ['ready', 'expand', 'disableVerticalSwipes']);
    assert.equal(names.filter((n) => n === 'ready').length, 1);
    assert.deepEqual(sdk.calls.find((c) => c[0] === 'setHeaderColor'), ['setHeaderColor', '#0d0b0f']);
    assert.ok(sdk.calls.find((c) => c[0] === 'setBackgroundColor'));
    assert.equal(sdk.calls.some((c) => c[0] === 'setBottomBarColor'), false, '7.10 is newer than this client');
    assert.equal(w.rootStyle.get('--tg-safe-area-inset-bottom'), '34px');
    assert.equal(w.rootStyle.get('--tg-content-safe-area-inset-top'), '46px');
    assert.equal(w.rootStyle.get('--tg-safe-area-inset-left'), '0px', 'all four edges are mirrored');
    assert.equal(sdk.calls.some((c) => c[0] === 'requestFullscreen'), false, 'fullscreen is 8.0, newer than this client');
    assert.equal(w.doc.documentElement.dataset.telegramFullscreen, 'expanded');
    // The insets move: the tokens follow.
    sdk.app.safeAreaInset.bottom = 0;
    sdk.fire('safeAreaChanged');
    assert.equal(w.rootStyle.get('--tg-safe-area-inset-bottom'), '0px');
    // Back is hidden with an empty stack, shown while a layer is open, and its click is the stack's Back.
    assert.equal(sdk.app.BackButton.isVisible, false);
    assert.equal(w.doc.documentElement.dataset.telegramBack, 'close');
    assert.equal(w.doc.documentElement.dataset.hostBack, '', 'it answers: what it closes draws no × of its own');
    w.stack.count = 2; w.stack.emit();
    assert.equal(sdk.app.BackButton.isVisible, true);
    assert.equal(w.doc.documentElement.dataset.telegramBack, 'back', 'a return is a layer: Telegram owns its visible Back');
    sdk.app.BackButton.handler();
    assert.deepEqual(w.stack.popped, ['host-back']);
    assert.equal(sdk.app.BackButton.isVisible, true, 'one layer left');
    w.stack.pop('scrim');
    assert.equal(sdk.app.BackButton.isVisible, false);
    assert.equal(w.doc.documentElement.dataset.telegramBack, 'close');
    // Telegram's scheme is the System source; its change re-settles the theme and repaints the chrome.
    assert.equal(w.theme.source(), 'light');
    sdk.app.colorScheme = 'dark';
    const before = sdk.calls.length;
    sdk.fire('themeChanged');
    assert.equal(w.theme.refreshed, 1);
    assert.equal(w.theme.source(), 'dark');
    assert.ok(sdk.calls.slice(before).some((c) => c[0] === 'setHeaderColor'));
    // The page's own theme change (Light/Dark picked) repaints the chrome too.
    w.listeners.get('ouro:theme-changed')();
    assert.ok(sdk.calls.length > before + 2);
    adapter.dispose();
    assert.equal(w.doc.documentElement.dataset.telegramBack, undefined);
    assert.equal(w.doc.documentElement.dataset.hostBack, undefined);
    assert.equal(w.theme.source, null, 'dispose releases the System source');
    assert.equal(sdk.app.BackButton.handler, null);
    assert.equal(sdk.app.BackButton.isVisible, false);
    assert.equal(sdk.events.size, 0, 'every SDK event is released');
    assert.equal(w.listeners.size, 0);
    assert.equal(w.win.visualViewport.listeners.size, 0);
    adapter.dispose();
});

test('a window opened straight from the chat brings Telegram\'s Back: one press closes one window, then Close returns', () => {
    const sdk = fakeSdk();
    const w = fakeWorld({ sdk });
    const layers = createLayerStack({ win: null, doc: null });  // the shell's own stack, not the fake one
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers, theme: w.theme });
    adapter.bind();
    const open = [];
    let saving = false;
    const openWindow = (name) => {
        const release = bindDialogLayer({}, () => { if (saving) return; release(); open.pop(); }, layers);
        open.push(name);
    };
    const seen = () => [open.join(' + '), sdk.app.BackButton.isVisible, w.doc.documentElement.dataset.telegramBack];
    assert.deepEqual(seen(), ['', false, 'close']);
    openWindow('sheet');
    openWindow('question');
    assert.deepEqual(seen(), ['sheet + question', true, 'back']);
    sdk.app.BackButton.handler();
    assert.deepEqual(seen(), ['sheet', true, 'back'], 'the question alone');
    saving = true;
    sdk.app.BackButton.handler();
    assert.deepEqual(seen(), ['sheet', true, 'back'], 'a window that is saving stays, and Telegram\'s Back with it');
    saving = false;
    sdk.app.BackButton.handler();
    assert.deepEqual(seen(), ['', false, 'close'], 'back in the chat, where Close leaves the app');
    openWindow('document');
    assert.deepEqual(seen(), ['document', true, 'back'], 'and again at the next opening');
    adapter.dispose();
    layers.destroy();
});

test('a client whose Back does not answer the shell draws none, and what it would close keeps its own ×', () => {
    const sdk = fakeSdk({ version: '6.0' });  // BackButton is 6.1
    const w = fakeWorld({ sdk });
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    adapter.bind();
    w.stack.count = 1; w.stack.emit();
    assert.equal(sdk.app.BackButton.isVisible, false);
    assert.deepEqual([w.doc.documentElement.dataset.telegramBack, w.doc.documentElement.dataset.hostBack], ['close', undefined]);
    adapter.dispose();
});

test('an SDK arriving late binds on the tag load or the poll, once', () => {
    const sdk = fakeSdk();
    const w = fakeWorld({ sdk: null });
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    assert.equal(adapter.bind(), false, 'not yet: the async tag is still loading');
    assert.equal(adapter.bound(), false);
    assert.equal(w.timers.length, 1, 'one poll armed');
    // The global appears before the load event fires (loaded first): the poll catches it.
    w.win.Telegram = { WebApp: sdk.app };
    w.timers[0].fn();
    assert.equal(adapter.bound(), true);
    assert.equal(sdk.calls.filter((c) => c[0] === 'ready').length, 1);
    w.script.handlers.get('load')?.();
    assert.equal(sdk.calls.filter((c) => c[0] === 'ready').length, 1, 'the load event binds nothing twice');
    adapter.dispose();
    // The other order: the load event first.
    const sdk2 = fakeSdk();
    const w2 = fakeWorld({ sdk: null });
    const adapter2 = createTelegramHost({ win: w2.win, doc: w2.doc, layers: w2.stack, theme: w2.theme });
    adapter2.bind();
    w2.win.Telegram = { WebApp: sdk2.app };
    w2.script.handlers.get('load')();
    assert.equal(adapter2.bound(), true);
    adapter2.dispose();
    // Disposed while waiting: the poll is cancelled and nothing binds later.
    const w3 = fakeWorld({ sdk: null });
    const adapter3 = createTelegramHost({ win: w3.win, doc: w3.doc, layers: w3.stack, theme: w3.theme });
    adapter3.bind();
    adapter3.dispose();
    assert.equal(w3.timers.length, 0);
    w3.win.Telegram = { WebApp: fakeSdk().app };
    assert.equal(adapter3.bind(), false);
});

test('an old client without the newer methods gets only what it has, and never a throw', () => {
    const sdk = fakeSdk({ version: '6.0', methods: ['ready', 'expand'] });
    delete sdk.app.BackButton;
    const w = fakeWorld({ sdk });
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    assert.equal(adapter.bind(), true);
    assert.deepEqual(sdk.calls.filter((c) => !String(c[0]).includes('Event')).map((c) => c[0]), ['ready', 'expand']);
    w.stack.count = 1; w.stack.emit();  // no BackButton: nothing to show, nothing thrown
    adapter.dispose();
    // The gate itself: presence, version, and a throwing method.
    const target = { isVersionAtLeast: (v) => Number(v) <= 7, works: () => true, breaks: () => { throw new Error('x'); } };
    assert.equal(hostCall(target, 'missing'), false);
    assert.equal(hostCall(target, 'works', '7.0'), true);
    assert.equal(hostCall(target, 'works', '7.7'), false);
    assert.equal(hostCall(target, 'breaks'), false);
});

test('a collapsed visual viewport with a focused field blurs it and asks the host to hide the keyboard', () => {
    const sdk = fakeSdk({ version: '9.1' });
    const w = fakeWorld({ sdk });
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    adapter.bind();
    let blurred = 0;
    const field = { matches: () => true, blur: () => { blurred += 1; w.doc.activeElement = w.doc.body; } };
    w.doc.activeElement = field;
    w.win.visualViewport.height = KEYBOARD_COLLAPSE_PX + 200;
    w.win.visualViewport.listeners.get('resize')();
    assert.equal(blurred, 0, 'a normal viewport is left alone');
    w.win.document = w.doc;
    w.doc.documentElement.clientWidth = 390;
    w.win.visualViewport.width = 195;
    w.win.visualViewport.height = 1;
    w.win.visualViewport.listeners.get('resize')();
    assert.equal(blurred, 0, 'a magnified viewport keeps the keyboard');
    w.win.visualViewport.width = 390;
    const heights = [];
    w.win.Event = Event;
    w.win.dispatchEvent = event => {
        if (event.type === 'ouro:host-viewport') heights.push(w.win.visualViewport.height);
    };
    sdk.fire('viewportChanged', { isStateStable: false });
    assert.equal(blurred, 1);
    assert.ok(sdk.calls.some((c) => c[0] === 'hideKeyboard'));
    w.win.visualViewport.height = 844;
    sdk.fire('viewportChanged', { isStateStable: true });
    assert.deepEqual(heights, [1, 844], 'the room sees the restored height even without a DOM resize');
    w.win.visualViewport.height = 1;
    // Nothing focused: no recovery, however small the viewport.
    w.win.visualViewport.listeners.get('resize')();
    assert.equal(blurred, 1);
    adapter.dispose();
});

test('fullscreen is requested once, after its listeners; only Telegram\'s own state acknowledges it', () => {
    const sdk = fakeSdk({ version: '8.0' });
    const w = fakeWorld({ sdk });
    sdk.app.requestFullscreen = () => {
        assert.ok(sdk.events.has('fullscreenChanged') && sdk.events.has('fullscreenFailed'), 'listeners first');
        sdk.calls.push(['requestFullscreen']);
    };
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    adapter.bind(); adapter.bind();
    const requests = () => sdk.calls.filter((c) => c[0] === 'requestFullscreen').length;
    assert.equal(requests(), 1);
    assert.equal(w.doc.documentElement.dataset.telegramFullscreen, 'expanded', 'a dispatched request is not success');
    sdk.app.isFullscreen = true;
    sdk.app.safeAreaInset.left = 44;
    sdk.fire('fullscreenChanged');
    assert.equal(w.doc.documentElement.dataset.telegramFullscreen, 'active');
    assert.equal(w.rootStyle.get('--tg-safe-area-inset-left'), '44px', 'the edges are read again with the mode');
    sdk.app.isFullscreen = false;  // the owner leaves fullscreen
    sdk.fire('fullscreenChanged');
    assert.equal(w.doc.documentElement.dataset.telegramFullscreen, 'expanded');
    assert.equal(requests(), 1, 'an exit the owner made is never undone');
    adapter.dispose();
    assert.equal(sdk.events.size, 0);
    assert.equal(w.doc.documentElement.dataset.telegramFullscreen, undefined);
});

test('already fullscreen asks nothing; a failure never manufactures success', () => {
    for (const already of [true, false]) {
        const sdk = fakeSdk();
        sdk.app.isFullscreen = already;
        const w = fakeWorld({ sdk });
        const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
        adapter.bind();
        assert.equal(sdk.calls.filter((c) => c[0] === 'requestFullscreen').length, already ? 0 : 1);
        sdk.fire('fullscreenFailed', { error: 'UNSUPPORTED' });
        assert.equal(w.doc.documentElement.dataset.telegramFullscreen, already ? 'active' : 'expanded');
        // The SDK sets its flag before it reports ALREADY_FULLSCREEN.
        sdk.app.isFullscreen = true;
        sdk.fire('fullscreenFailed', { error: 'ALREADY_FULLSCREEN' });
        assert.equal(w.doc.documentElement.dataset.telegramFullscreen, 'active');
        adapter.dispose();
    }
});

test('an old, missing or throwing fullscreen keeps the expanded fallback and the keyboard recovery', () => {
    for (const mode of ['old', 'missing', 'throws']) {
        const sdk = fakeSdk({ version: mode === 'old' ? '7.10' : '9.1' });
        if (mode === 'missing') delete sdk.app.requestFullscreen;
        if (mode === 'throws') sdk.app.requestFullscreen = () => { throw new Error('unsupported platform'); };
        const w = fakeWorld({ sdk });
        const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
        assert.doesNotThrow(() => adapter.bind());
        assert.equal(adapter.bound(), true);
        assert.equal(w.doc.documentElement.dataset.telegramFullscreen, 'expanded');
        assert.ok(sdk.calls.some((c) => c[0] === 'expand'));
        assert.equal(sdk.calls.filter((c) => c[0] === 'requestFullscreen').length, 0);
        let blurred = 0;
        w.doc.activeElement = { matches: () => true, blur: () => { blurred += 1; } };
        w.win.visualViewport.height = KEYBOARD_COLLAPSE_PX - 40;
        assert.equal(adapter.recoverKeyboard(), true, 'the collapse recovery still works');
        assert.equal(blurred, 1);
        adapter.dispose();
    }
});

test('four edges: nonfinite insets read as 0, and a late SDK requests fullscreen once', () => {
    const sdk = fakeSdk();
    const w = fakeWorld();
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    assert.equal(adapter.bind(), false);
    w.win.Telegram = { WebApp: sdk.app };
    w.timers[0].fn();
    assert.equal(sdk.calls.filter((c) => c[0] === 'requestFullscreen').length, 1);
    sdk.app.contentSafeAreaInset.right = 22;
    sdk.fire('contentSafeAreaChanged');
    assert.equal(w.rootStyle.get('--tg-content-safe-area-inset-right'), '22px');
    sdk.app.contentSafeAreaInset.right = 0;
    sdk.app.safeAreaInset.left = Infinity;
    sdk.app.safeAreaInset.top = Number.NaN;
    sdk.fire('safeAreaChanged');
    assert.equal(w.rootStyle.get('--tg-content-safe-area-inset-right'), '0px');
    assert.equal(w.rootStyle.get('--tg-safe-area-inset-left'), '0px');
    assert.equal(w.rootStyle.get('--tg-safe-area-inset-top'), '0px');
    adapter.dispose();
});

test('a page without the stamp waits for a late SDK tag but binds only on Telegram launch data', () => {
    for (const telegram of [true, false]) {
        const w = fakeWorld({ host: false });
        const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
        assert.equal(adapter.bind(), false);
        assert.equal(w.timers.length, 1, 'the tag is there: wait for it');
        const sdk = fakeSdk();
        if (!telegram) sdk.app.initData = '';  // an ordinary browser loads the same script
        w.win.Telegram = { WebApp: sdk.app };
        w.script.handlers.get('load')();
        w.timers[0].fn();
        assert.equal(adapter.bound(), telegram);
        assert.equal(sdk.calls.filter((c) => c[0] === 'requestFullscreen').length, telegram ? 1 : 0);
        assert.equal(sdk.calls.filter((c) => c[0] === 'disableVerticalSwipes').length, telegram ? 1 : 0);
        assert.equal(w.doc.documentElement.dataset.telegramFullscreen, telegram ? 'expanded' : undefined);
        adapter.dispose();
    }
    // No tag and no SDK: an ordinary page arms nothing.
    const w = fakeWorld({ host: false });
    w.doc.querySelector = () => null;
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    assert.equal(adapter.bind(), false);
    assert.equal(w.timers.length, 0);
    adapter.dispose();
});

test('a change of Telegram\'s fullscreen tells the page (ouro:host-chrome), so the room\'s bar can join or leave its row', () => {
    const sdk = fakeSdk({ version: '8.0' });
    const w = fakeWorld({ sdk });
    const told = [];
    w.win.Event = class { constructor(type) { this.type = type; } };
    w.win.dispatchEvent = (event) => { told.push(event.type); return true; };
    const adapter = createTelegramHost({ win: w.win, doc: w.doc, layers: w.stack, theme: w.theme });
    adapter.bind();
    const before = told.filter((type) => type === 'ouro:host-chrome').length;
    sdk.app.isFullscreen = true;
    sdk.fire('fullscreenChanged');
    assert.equal(told.filter((type) => type === 'ouro:host-chrome').length, before + 1, 'fullscreen on is told');
    sdk.app.isFullscreen = false;
    sdk.fire('fullscreenChanged');
    assert.equal(told.filter((type) => type === 'ouro:host-chrome').length, before + 2, 'and fullscreen off');
    adapter.dispose();
});
