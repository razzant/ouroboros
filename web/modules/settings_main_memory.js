// Settings → Models owns the placement; this disclosure owns its facts and request lifetime.
import { fetchJson } from './api_client.js';
import { fmt, translateString } from './i18n.js';
import { onSettingsRead, settingsReadSnapshot, settingsSnapshot } from './settings_controls.js';

export const mainMemoryDisclosure = `<details class="ui-disclosure" data-main-memory hidden>
    <summary class="settings-card-note" data-setting-meta aria-live="polite"></summary>
    <p class="settings-card-note"></p>
</details>`;

const CANNOT_CHAT = 'The model loaded in the built-in server cannot chat, so it is not Main.';
const UNMEASURED = { unknown_window: 'The serving context window is unknown.',
    measurement_running: 'An earlier measurement is still finishing. Reopen Models to check again.',  // one capture runs at a time
    count_busy: 'The local model is busy with a reply. Reopen Models to check again.',
    selected_model_not_loaded: 'The chat model for Main is not loaded.',
    no_weights: CANNOT_CHAT, no_decoder: CANNOT_CHAT, embedding_or_pooling_mode: CANNOT_CHAT,
    unverified_template: 'The serving tokenizer or chat template could not be verified.',
    reference_mismatch: 'The model did not match a verified Nano tokenizer and chat template.',
    server_template_unverified: 'This server does not provide a verified tokenizer and chat template here.',
    non_loopback_counter: 'This connection is not on this computer.',
    counter_unavailable: 'The local server did not provide a verified count.',
    incomparable_renders: 'The local token counter did not return three comparable counts.',
    memory_snapshot_unavailable: 'The Main memory snapshot could not be read.',
    memory_snapshot_changed: 'Main memory changed during the measurement.',
    route_changed: 'The local model changed during the measurement.',
    settings_unavailable: 'The settings could not be read.',
    settings_changed: 'The settings changed while Models was reading them.' };

function budgetLine(fact) {
    if (fact.status !== 'measured') {
        return { summary: translateString('Main memory: measurement unavailable'),
            detail: translateString(UNMEASURED[fact.reason] || UNMEASURED.counter_unavailable), warn: false };
    }
    const tokens = (n) => new Intl.NumberFormat().format(n);
    const used = tokens(fact.used_tokens), available = tokens(Math.max(0, fact.available_tokens));
    const count = fmt('Main memory: {used} of {available} tokens', { used, available });
    const budget = fact.excess_tokens > 0 ? fmt('{count} · {excess} tokens over budget', { count, excess: tokens(fact.excess_tokens) }) : count;
    const summary = fact.too_small ? fmt('{budget} · increase the context window', { budget })
        : fact.low_headroom && !fact.excess_tokens ? fmt('{budget} · little room to grow', { budget }) : budget;
    const detail = fmt('Measured on a reference web request in the compact Main Nano layout, before chat history or an assignment. Your browser, the current lists of projects and work, and the task’s budget can change the actual size. This installation adds {extra} tokens; {work} tokens are reserved for work and {reply} for the reply. Ouroboros does not stop memory writes at this limit: they go on past it. Projects, Presence and calls are not measured.',
        { extra: tokens(fact.installation_tokens), work: tokens(fact.work_reserve_tokens), reply: tokens(fact.reply_reserve_tokens) });
    return { summary: fmt('{summary} · writes unrestricted', { summary }), warn: fact.too_small || fact.excess_tokens > 0 || fact.low_headroom,
        detail: fact.available_tokens < 0 ? fmt('{detail} The frame and reserves exceed the window by {deficit} tokens before memory.',
            { detail, deficit: tokens(-fact.available_tokens) }) : detail };
}

// A figure belongs to the page only when the capture carried a token for a key of the settings it shows, and each equals.
const sameSettings = (shown, tokens) => Boolean(tokens && Object.keys(tokens).length)
    && Object.entries(tokens).every(([key, token]) => shown[key] === token);

function bindMainMemoryDisclosure(container, onScreen) {
    const disclosure = container.querySelector('[data-main-memory]');
    const [summary, detail] = disclosure.children;
    let flight = null;
    const paint = (words) => {
        summary.textContent = words.summary;
        detail.textContent = words.detail || '';
        if (words.warn) summary.dataset.tone = 'warn'; else delete summary.dataset.tone;
    };
    const retire = () => { const previous = flight; flight = null; previous?.controller.abort(); };
    const unavailable = (reason) => { retire(); if (!disclosure.hidden) paint(budgetLine({ reason })); };
    return {
        settingsUnavailable() { unavailable('settings_unavailable'); },
        settingsMoved() { unavailable('settings_changed'); },
        /** Measures for `settings`, the revision the page shows now; `null` hides and reads nothing. Resolves true
         * when the reply does not belong to the shown settings: such a figure is never painted. */
        async refresh(settings) {
            disclosure.hidden = !settings;
            if (!settings) { retire(); paint({ summary: '' }); return false; }
            const shown = settings._meta?.tokens;
            if (!shown || !Object.keys(shown).length) { unavailable('settings_unavailable'); return false; }
            const keys = JSON.stringify(Object.entries(shown).sort());
            // The latest settings read must also get this capture's outcome, including a mismatch.
            if (flight?.keys === keys) return flight.result;
            retire();
            const controller = new AbortController();
            const current = flight = { keys, controller };
            paint({ summary: translateString('Main memory: reading…') });
            return current.result = fetchJson('/api/settings?main_memory_budget=1', { signal: controller.signal, cache: 'no-store' })
                .catch(() => ({ status: 'unavailable', reason: 'counter_unavailable' }))
                .then((fact) => {
                    if (current !== flight) return false;
                    flight = null;
                    if (!onScreen()) return false;
                    if (fact.reason === 'settings_changed' || ((fact.status === 'measured' || fact.settings_tokens)
                        && !sameSettings(shown, fact.settings_tokens))) return true;
                    paint(budgetLine(fact));
                    return false;
                });
        },
        dispose: retire,
    };
}

// Models paints its settings and tells us whether that revision has a local route to measure.
// Only the on-screen page reads; an answer for a different revision triggers at most one recheck.
export function bindMainMemoryMeter(container, { path, ctx, paint }) {
    const onScreen = () => ctx.onScreen?.(path) ?? true;
    const memoryBudget = bindMainMemoryDisclosure(container, onScreen);
    let measuredRead, requestedRead;
    let rechecked = false;
    const adopt = async (settings) => {
        if (!onScreen()) return;
        const ticket = measuredRead = {};
        const moved = await memoryBudget.refresh(paint(settings) ? settings : null);
        if (ticket !== measuredRead) return;
        if (moved && !rechecked) { rechecked = true; void read({ fresh: true }); return; }
        if (moved) memoryBudget.settingsMoved();
        rechecked = false;
    };
    const offRead = onSettingsRead(adopt);
    async function read({ fresh = false } = {}) {
        if (!onScreen()) return;
        const ticket = requestedRead = {}, before = settingsReadSnapshot();
        const display = settingsSnapshot();
        if (display) {
            const local = paint(display);  // include guarded receipts, but measure only a matching full read
            if (display !== before) {
                measuredRead = undefined;
                if (local) memoryBudget.settingsMoved(); else void memoryBudget.refresh(null);
            }
        }
        try {
            await ctx.readSettings({ join: !fresh, acceptedOnly: true });
        } catch {
            if (ticket === requestedRead && before === settingsReadSnapshot() && onScreen()) {
                rechecked = false;
                memoryBudget.settingsUnavailable();
            }
        }
    }
    const hideMeter = () => {
        if (onScreen()) return;
        measuredRead = requestedRead = undefined;
        rechecked = false;
        void memoryBudget.refresh(null);
    };
    const onShown = (event) => { if (event.detail?.path === path && (!event.detail.place || event.detail.place === 'settings')) void read(); else hideMeter(); };
    const onSaved = (event) => { if (event.detail?.source === 'settings-row') void read(); };
    const listeners = [
        [globalThis.window, 'ouro:settings-page-shown', onShown],
        [globalThis.window, 'ouro:settings-updated', onSaved],
        [globalThis.window, 'ouro:page-shown', hideMeter],
        [globalThis.document, 'visibilitychange', hideMeter],
    ];
    for (const [target, name, handler] of listeners) target?.addEventListener(name, handler);
    return { read, dispose() {
        measuredRead = requestedRead = undefined;
        offRead();
        memoryBudget.dispose();
        for (const [target, name, handler] of listeners) target?.removeEventListener(name, handler);
    } };
}
