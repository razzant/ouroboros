/** The Telegram Mini App host adapter (docs/DESIGN.md "Shell", plan P3).
 *
 * Active only inside Telegram: `html[data-ouroboros-host="telegram"]` (stamped by the sidecar proxy) or a non-empty
 * `Telegram.WebApp.initData`. The SDK's script tag is `async`, so the adapter binds when the global is there and
 * otherwise waits for the tag's load (and polls briefly, in case it loaded first). Every host call goes through one
 * gate, `call(target, method, minVersion, ...args)`: method presence and `isVersionAtLeast`, never a version
 * number in a screen. Binding is idempotent and `dispose()` releases every listener.
 *
 * What it does, once: `ready()`, `expand()`, then `requestFullscreen()` (8.0) unless already fullscreen: a request is
 * not success, so `html[data-telegram-fullscreen]` says `active` or `expanded` from the SDK's own `isFullscreen`
 * (`fullscreenChanged`, `fullscreenFailed`), and an exit the owner makes is never undone; `disableVerticalSwipes()`
 * (7.7, owner Q5=A: nested scrollers on every screen would otherwise minimise the app on a drag at the top);
 * Telegram's BackButton is visible while the layer stack is non-empty and its click pops one layer; the header,
 * background and bottom bar take the room colour (again on every theme change); the four safe-area edges are
 * mirrored to `--tg-safe-area-inset-*` and `--tg-content-safe-area-inset-*` (ui.css combines them with `env()` into
 * `--inset-*`); Telegram's
 * `colorScheme` is the "System" appearance source through theme.js's one hook; and when the visual viewport
 * collapses under ~100px while a field is focused (Telegram-iOS #2235) the field is blurred and `hideKeyboard()`
 * (9.1) asked for. An SDK viewport event also asks the shell to sample its visual viewport. In fullscreen a page's name
 * and its one action share Telegram's row; the row is fitted to that action as drawn (style.css "A section shares
 * Telegram's row"). */

import { pinchMagnified } from './layout.js';

export const KEYBOARD_COLLAPSE_PX = 100;
const SDK_SCRIPT = 'script[src*="telegram-web-app.js"]';
const LATE_POLL_MS = 250;
const LATE_POLL_LIMIT_MS = 10000;
const SIDES = ['top', 'bottom', 'left', 'right'];
// Telegram's shared row: a page's header, its name and its one action (style.css "A section shares Telegram's row").
const ROW_HEADER = '#content > .page:not(#page-chat) > .app-page-header';
const ROW_TITLE = '.app-page-title, .app-page-lead-title';
const ROW_ACTION = '.app-page-toolbar > button:last-child, .logs-clear-list, .costs-refresh';
const NAME_LEAST_REM = 4;  // the name keeps at least this beside the action (DESIGN "Telegram")

/** Inside Telegram: the host stamp, or launch data the SDK only carries there. */
export function isTelegramHost({ win = globalThis.window, doc = globalThis.document } = {}) {
    if (doc?.documentElement?.dataset?.ouroborosHost === 'telegram') return true;
    return Boolean(win?.Telegram?.WebApp?.initData);
}

/** One gate for every host method: present, new enough, and never throwing into the page. */
export function hostCall(target, method, minVersion, ...args) {
    const fn = target?.[method];
    if (typeof fn !== 'function') return false;
    if (minVersion && typeof target?.isVersionAtLeast === 'function' && !target.isVersionAtLeast(minVersion)) return false;
    try { fn.apply(target, args); return true; } catch { return false; }
}

const hexColor = (value) => {
    const text = String(value || '').trim();
    if (/^#[0-9a-f]{6}$/i.test(text)) return text.toLowerCase();
    if (/^#[0-9a-f]{3}$/i.test(text)) return `#${[...text.slice(1)].map((c) => c + c).join('')}`.toLowerCase();
    const rgb = text.match(/^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i);
    if (rgb) return `#${rgb.slice(1, 4).map((n) => Number(n).toString(16).padStart(2, '0')).join('')}`;
    return '';
};

export function createTelegramHost({
    win = globalThis.window,
    doc = globalThis.document,
    layers = null,
    theme = win?.ouroTheme,
    roomColor = () => win?.getComputedStyle?.(doc.documentElement).getPropertyValue('--bg-primary'),
} = {}) {
    const disposers = [];
    let app = null;
    let bound = false;
    let disposed = false;
    let pollTimer = 0;
    let pollSince = 0;

    const webApp = () => win?.Telegram?.WebApp || null;
    const call = (method, minVersion, ...args) => hostCall(app, method, minVersion, ...args);
    const callOn = (member, method, minVersion, ...args) => {
        // A member (BackButton) is gated by the app's own version.
        if (minVersion && typeof app?.isVersionAtLeast === 'function' && !app.isVersionAtLeast(minVersion)) return false;
        return hostCall(app?.[member], method, '', ...args);
    };
    const on = (event, handler) => {
        if (typeof app?.onEvent !== 'function') return;
        try { app.onEvent(event, handler); } catch { return; }
        disposers.push(() => { try { app.offEvent?.(event, handler); } catch { /* gone */ } });
    };

    // ---- the room colour on Telegram's chrome: header (6.9 for a hex), background (6.1), bottom bar (7.10)
    function paintChrome() {
        const color = hexColor(roomColor());
        if (!color) return;
        call('setHeaderColor', '6.9', color);
        call('setBackgroundColor', '6.1', color);
        call('setBottomBarColor', '7.10', color);
    }

    // ---- safe areas: the SDK's objects mirrored once into the tokens ui.css combines with env()
    function mirrorInsets() {
        const root = doc?.documentElement;
        if (!root?.style?.setProperty) return;
        for (const [prefix, inset] of [['--tg-safe-area-inset-', app?.safeAreaInset], ['--tg-content-safe-area-inset-', app?.contentSafeAreaInset]]) {
            for (const side of SIDES) {
                const value = Number(inset?.[side]);
                root.style.setProperty(`${prefix}${side}`, `${Number.isFinite(value) ? Math.max(0, value) : 0}px`);
            }
        }
    }

    // ---- Telegram's shared row: a page's name and its one action stand in the host's row. The action is as wide as its
    // label, which a translation sets, so the row is fitted to it as drawn: the name's track ends a gap before it, and
    // where the name would keep less than its least width there the action takes the line below. A fit lands on the
    // next frame: one inside the observer's delivery would resize what it watches.
    let rowFrame = 0;
    const fitSoon = () => { if (!rowFrame && win?.requestAnimationFrame) rowFrame = win.requestAnimationFrame(fitRows); };
    const rowSizes = typeof win?.ResizeObserver === 'function' ? new win.ResizeObserver(fitSoon) : null;
    const drawn = (node) => Boolean(node?.getClientRects().length);
    function fitRow(header) {
        const actions = [...header.querySelectorAll(ROW_ACTION)];
        // Each one is watched, drawn or not: a page's action that appears (its tab chosen) or relabels resizes it alone.
        for (const node of [header, ...header.querySelectorAll('.app-page-toolbar'), ...actions]) rowSizes?.observe(node);
        const name = [...header.querySelectorAll(ROW_TITLE)].find(drawn);
        const action = actions.find(drawn);
        if (!name || !action) {  // no action in the row: the name keeps the whole slot
            header.style.removeProperty('--telegram-row-action');
            header.removeAttribute('data-telegram-row-full');
            return;
        }
        const style = win.getComputedStyle(header);
        const width = action.getBoundingClientRect().width;
        const room = header.getBoundingClientRect().right - (parseFloat(style.getPropertyValue('--telegram-header-end')) || 0)
            - width - (parseFloat(style.columnGap) || 0) - name.getBoundingClientRect().left;
        const rem = parseFloat(win.getComputedStyle(doc.documentElement).fontSize) || 16;
        header.style.setProperty('--telegram-row-action', `${width}px`);
        header.toggleAttribute('data-telegram-row-full', room < NAME_LEAST_REM * rem);
    }
    function fitRows() {
        rowFrame = 0;
        if (doc?.documentElement?.dataset?.telegramFullscreen !== 'active') return;
        for (const header of doc.querySelectorAll?.(ROW_HEADER) || []) fitRow(header);
    }

    // Insets can move fixed controls without changing any observed border box (for example, a short host row).
    function syncHostChrome() {
        mirrorInsets();
        fitSoon();
        if (win?.Event) win.dispatchEvent?.(new win.Event('ouro:host-chrome'));
    }

    // ---- fullscreen as Telegram reports it: dispatching the request proves nothing
    function syncFullscreen() {
        if (doc?.documentElement?.dataset) doc.documentElement.dataset.telegramFullscreen = app?.isFullscreen === true ? 'active' : 'expanded';
        syncHostChrome();
    }

    // ---- the host's Back control follows the layer stack and closes one layer
    const onBack = () => { layers?.back?.('host-back'); };
    function syncBack(snapshot = { size: layers?.size?.() || 0 }) {
        const back = snapshot.size > 0;
        callOn('BackButton', back ? 'show' : 'hide', '6.1');
        // Which control Telegram draws at the start of its row (its Back or its Close): the room's bar keeps clear of it
        // (style.css "Telegram's shared row").
        if (doc?.documentElement?.dataset) doc.documentElement.dataset.telegramBack = back ? 'back' : 'close';
    }

    // ---- keyboard recovery: a visual viewport under ~100px with a focused field (Telegram-iOS #2235)
    const editable = () => {
        const active = doc?.activeElement;
        return active && active !== doc.body && typeof active.blur === 'function'
            && (active.matches?.('input, textarea, select, [contenteditable]:not([contenteditable="false"])')) ? active : null;
    };
    function recoverKeyboard() {
        const height = Number(win?.visualViewport?.height ?? win?.innerHeight) || 0;
        if (height <= 0 || height >= KEYBOARD_COLLAPSE_PX || pinchMagnified(win)) return false;
        const field = editable();
        if (!field) return false;
        field.blur();
        call('hideKeyboard', '9.1');
        return true;
    }

    // ---- the "System" appearance source: Telegram's colour scheme, not the OS's
    function bindTheme() {
        if (typeof theme?.setSystemSource !== 'function') return;
        const scheme = () => (app?.colorScheme === 'dark' ? 'dark' : app?.colorScheme === 'light' ? 'light' : '');
        const release = theme.setSystemSource(scheme);
        if (typeof release === 'function') disposers.push(release);
        on('themeChanged', () => { theme.refreshSystem?.(); paintChrome(); });
    }

    function attach() {
        if (bound || disposed) return bound;
        app = webApp();
        if (!app) return false;
        bound = true;
        call('ready');
        call('expand');
        call('disableVerticalSwipes', '7.7');
        on('fullscreenChanged', syncFullscreen);
        on('fullscreenFailed', syncFullscreen);  // UNSUPPORTED keeps expanded; ALREADY_FULLSCREEN has set isFullscreen
        syncFullscreen();
        if (app.isFullscreen !== true) call('requestFullscreen', '8.0');
        on('safeAreaChanged', syncHostChrome);
        on('contentSafeAreaChanged', syncHostChrome);
        paintChrome();
        const onThemePaint = () => paintChrome();
        win?.addEventListener?.('ouro:theme-changed', onThemePaint);
        disposers.push(() => win?.removeEventListener?.('ouro:theme-changed', onThemePaint));
        bindTheme();
        if (callOn('BackButton', 'onClick', '6.1', onBack)) {
            disposers.push(() => callOn('BackButton', 'offClick', '6.1', onBack));
        }
        if (layers?.onChange) disposers.push(layers.onChange(syncBack));
        syncBack();
        disposers.push(() => callOn('BackButton', 'hide', '6.1'));
        disposers.push(() => { rowSizes?.disconnect(); if (rowFrame) win.cancelAnimationFrame?.(rowFrame); rowFrame = 0; });
        const vv = win?.visualViewport;
        if (vv?.addEventListener) {
            vv.addEventListener('resize', recoverKeyboard);
            disposers.push(() => vv.removeEventListener('resize', recoverKeyboard));
        }
        on('viewportChanged', () => {
            recoverKeyboard();
            if (win?.Event) win.dispatchEvent?.(new win.Event('ouro:host-viewport'));
        });
        return true;
    }

    function stopWaiting() {
        if (pollTimer) { win?.clearTimeout?.(pollTimer); pollTimer = 0; }
    }
    function waitForSdk() {
        // The async tag may still be loading: bind on its load, and poll in case it loaded before we looked.
        const script = doc?.querySelector?.(SDK_SCRIPT);
        if (script?.addEventListener) {
            const onLoad = () => { if (isTelegramHost({ win, doc })) attach(); };
            script.addEventListener('load', onLoad, { once: true });
            disposers.push(() => script.removeEventListener('load', onLoad));
        }
        pollSince = Date.now();
        const poll = () => {
            pollTimer = 0;
            if (disposed || (isTelegramHost({ win, doc }) && attach())) return;
            if (Date.now() - pollSince < LATE_POLL_LIMIT_MS) pollTimer = win.setTimeout(poll, LATE_POLL_MS);
        };
        pollTimer = win.setTimeout(poll, LATE_POLL_MS);
    }

    /** Bind once; outside Telegram this is a no-op that reports `false`. */
    function bind() {
        if (disposed) return false;
        if (!isTelegramHost({ win, doc })) {
            // A selected interface without the proxy's stamp loads the SDK in any browser: wait for its late tag, but
            // bind only on Telegram's launch data, never on the script alone.
            if (!webApp() && !pollTimer && doc?.querySelector?.(SDK_SCRIPT)) waitForSdk();
            return false;
        }
        if (attach()) return true;
        if (!pollTimer) waitForSdk();
        return false;
    }

    function dispose() {
        if (disposed) return;
        disposed = true;
        stopWaiting();
        while (disposers.length) { try { disposers.pop()(); } catch { /* already gone */ } }
        bound = false;
        if (doc?.documentElement?.dataset) {
            delete doc.documentElement.dataset.telegramFullscreen;
            delete doc.documentElement.dataset.telegramBack;
        }
    }

    return { bind, dispose, bound: () => bound, active: () => isTelegramHost({ win, doc }), recoverKeyboard, paintChrome, mirrorInsets };
}
