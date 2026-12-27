import { apiFetch, openSignIn } from './api_client.js';
import { fmt } from './i18n.js';
import { rowById } from './settings_rows.js';
import { firstAccessOf, restartIntoAccess } from './setup_restart.js';
import { statusMarkHtml } from './status_mark.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { pageOwnedByCore } from './ws.js';

export const OVERLAY_ID = 'onboarding-overlay';

// Pause before an unanswered readiness check repeats on its own; it grows 1.5x
// per attempt up to the cap, the curve the socket's state reads use. A core that
// is down when the page loads comes back without the owner pressing anything.
export const READINESS_RETRY_MS = 2000;
const READINESS_RETRY_MAX_MS = 30000;

// The framed wizard's sandbox policy, in one place: it is a security boundary
// AND the thing that has to change when a wizard step needs a new capability,
// so it should be one edit rather than a token buried in markup.
//
// `allow-popups` + `allow-popups-to-escape-sandbox` are LOAD-BEARING, not
// hygiene: the Agents step's primary action is the agent's own sign-in link,
// opened with target="_blank". Without them the browser blocks that click
// SILENTLY — the owner presses "Open sign-in link" and nothing happens, and
// copying the URL by hand is the only way through. The escape variant is
// required too: a popup that inherits this sandbox lands on the vendor's OAuth
// page without same-origin or scripts, which no sign-in survives. Both apply
// only to windows the framed page opens, never to the frame's own authority
// over this document.
export const FRAME_SANDBOX = 'allow-same-origin allow-scripts allow-forms '
    + 'allow-popups allow-popups-to-escape-sandbox';

function removeOverlay() {
    document.getElementById(OVERLAY_ID)?.remove();
}

/**
 * Mount the blocking shell. Called BEFORE the readiness probe, because the
 * decision this app is blocked on has not been made yet: only a configured
 * install or a Reset needing Settings should pass the overlay. Mounting only
 * after a successful probe meant a transport failure — a headless first run, a
 * server still coming up, a dropped connection — left the owner in the ordinary
 * UI with no onboarding and no way back to it, which contradicts what the
 * cancelled-wizard path promises ("the blocking overlay stays available").
 *
 * The shell starts WITHOUT its backdrop: `.onboarding-overlay` is already a
 * full-viewport fixed layer, so it intercepts the ordinary UI while transparent.
 * The dark scrim arrives with the answer, so a configured install (204) never
 * flashes a dimmed screen on its way to the app.
 */
function mountOverlayShell() {
    removeOverlay();
    const overlay = document.createElement('div');
    overlay.id = OVERLAY_ID;
    overlay.className = 'onboarding-overlay';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'Ouroboros setup');
    document.body.appendChild(overlay);
    return overlay;
}

function setOverlayContent(overlay, node) {
    if (!overlay.querySelector('.onboarding-overlay-backdrop')) {
        const backdrop = document.createElement('div');
        backdrop.className = 'onboarding-overlay-backdrop';
        overlay.appendChild(backdrop);
    }
    overlay.querySelector('[data-onboarding-content]')?.remove();
    node.setAttribute('data-onboarding-content', '');
    overlay.appendChild(node);
    return node;
}

function showSetupFrame(overlay) {
    const surface = document.createElement('div');
    surface.className = 'onboarding-surface';
    const frame = document.createElement('iframe');
    frame.className = 'onboarding-frame';
    frame.title = 'Ouroboros Setup';
    frame.setAttribute('sandbox', FRAME_SANDBOX);
    // ONE onboarding host: frame the real /onboarding page rather than an
    // inlined srcdoc document. A srcdoc string cannot import web/modules/*,
    // and the wizard's steps need those ordinary ES modules.
    frame.src = '/onboarding';
    surface.appendChild(frame);
    if (!pageOwnedByCore()) {
        const actions = document.createElement('div');
        actions.className = 'onboarding-recovery';
        const recovery = document.createElement('button');
        recovery.type = 'button';
        recovery.className = 'btn btn-default';
        recovery.textContent = 'Open built-in setup';
        recovery.setAttribute('data-onboarding-recovery', '');
        recovery.addEventListener('click', () => { frame.src = '/onboarding?builtin=1'; });
        actions.appendChild(recovery);
        surface.appendChild(actions);
    }
    return setOverlayContent(overlay, surface);
}

/**
 * The readiness probe failed. This is NOT "no onboarding is due" — that answer
 * is a 204 and nothing else. The overlay stays up and says what happened, with
 * the only action that can resolve it. A repeated failure updates the same card,
 * so a focused Try again keeps its focus.
 */
function showReadinessFailure(overlay, detail, onRetry) {
    const text = fmt('Could not check whether Ouroboros is configured ({detail}). Setup stays blocked until that check succeeds; it is checked again automatically.',
        { detail });
    const shown = overlay.querySelector('[data-onboarding-failure]');
    if (shown) {
        shown.querySelector('p').textContent = text;
        return shown;
    }
    const card = document.createElement('section');
    card.className = 'onboarding-restart-card';
    card.setAttribute('data-onboarding-failure', '');
    const heading = document.createElement('h2');
    heading.textContent = 'Setup unavailable';
    const copy = document.createElement('p');
    copy.setAttribute('role', 'status');
    copy.textContent = text;
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.className = 'btn btn-primary';
    retry.setAttribute('data-onboarding-retry', '');
    retry.textContent = 'Try again';
    retry.addEventListener('click', onRetry);
    card.appendChild(heading);
    card.appendChild(copy);
    card.appendChild(retry);
    return setOverlayContent(overlay, card);
}

function showRestartRequiredOverlay(runtimeLabel) {
    const level = escapeHtml(runtimeLabel || 'The chosen');
    const overlay = document.getElementById(OVERLAY_ID) || document.createElement('div');
    overlay.id = OVERLAY_ID;
    overlay.className = 'onboarding-overlay';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'Ouroboros restart required');
    overlay.innerHTML = `
        <div class="onboarding-overlay-backdrop"></div>
        <section class="onboarding-restart-card">
            <h2>Restart Required</h2>
            <p>${level} access applies from the next start. Until you restart Ouroboros, it keeps the access level it started with.</p>
            <button type="button" class="btn btn-primary" data-onboarding-continue>Open Ouroboros now</button>
        </section>
    `;
    if (!overlay.parentElement) document.body.appendChild(overlay);
    overlay.querySelector('[data-onboarding-continue]')?.addEventListener('click', () => {
        removeOverlay();
        window.location.reload();
    });
}

const accessLabel = (access) => rowById('OUROBOROS_RUNTIME_MODE').control.options.find(({ value }) => value === access)?.label || access;

/** The restart a first setup asks for by itself (setup_restart.js), in one sentence and, when it does not come, its way on. */
function showFirstRestart(overlay, access, state, { again, open }) {
    const said = { access: accessLabel(access) };
    const card = document.createElement('section');
    card.className = 'onboarding-restart-card';
    card.setAttribute('data-onboarding-restart', state);
    const copy = document.createElement('p');
    copy.setAttribute('role', 'status');
    copy.textContent = state === 'asking' ? fmt('Restarting once to apply {access} access', said)
        : state === 'refused' ? fmt('Setup is saved. I could not restart to apply {access} access.', said)
            : 'Setup is saved. I am not back from the restart yet; this page keeps checking.';
    card.appendChild(copy);
    if (state === 'asking') {
        const mark = document.createElement('span');
        mark.innerHTML = statusMarkHtml('', { shape: 'moving' });
        copy.appendChild(mark);
    }
    const actions = document.createElement('div');
    actions.className = 'onboarding-restart-actions';
    const button = (name, label, look, press) => {
        const node = document.createElement('button');
        node.type = 'button';
        node.className = `btn ${look}`;
        node.setAttribute(name, '');
        node.textContent = label;
        node.addEventListener('click', press);
        actions.appendChild(node);
    };
    if (state !== 'asking') card.appendChild(actions);
    if (state !== 'asking') button('data-onboarding-retry', 'Try again', 'btn-primary', again);
    if (state === 'refused') button('data-onboarding-continue', 'Open Ouroboros now', 'btn-default', open);
    setOverlayContent(overlay, card);
}

export async function initOnboardingOverlay({ onReady } = {}) {
    let framed = false;    // this page showed setup, so the app under it started without a provider
    let finished = null;   // the completion message of a setup that needs a restart
    let restart = null;

    function handleMessage(event) {
        // Same-origin only: any web page can postMessage into this window;
        // without the origin check a foreign page could dismiss onboarding or
        // spoof restart prompts.
        if (event.origin !== window.location.origin) return;
        if (event?.data?.type !== 'ouroboros:onboarding-complete') return;
        if (event.data.restart_required) {
            finished = event.data;
            void probeReadiness();  // the server says whether this is a first setup, which restarts by itself
            return;
        }
        removeOverlay();
        window.location.reload();
    }

    window.addEventListener('message', handleMessage);

    // Blocked first, answered second. The shell exists before the request, so
    // no outcome of the request can leave the app unblocked by accident — only
    // a verified 204 or the host's explicit Reset recovery response takes it down.
    const overlay = mountOverlayShell();
    let retryTimer = null;
    let retryDelay = READINESS_RETRY_MS;
    let probing = false;
    let disposed = false;
    const clearRetry = () => {
        clearTimeout(retryTimer);
        retryTimer = null;
    };

    function restartInto(access) {
        const open = () => {
            restart.dispose();
            if (framed) return window.location.reload();
            removeOverlay();
            onReady?.();
        };
        restart ||= restartIntoAccess(access, {
            show: (state) => (state === 'pending' ? showRestartRequiredOverlay(accessLabel(access))
                : showFirstRestart(overlay, access, state, { again: () => restart.again(), open })),
            done: () => { removeOverlay(); window.location.reload(); },
            signIn: openSignIn,
        });
    }

    async function probeReadiness() {
        // One check at a time: Try again during a pending check joins it.
        if (probing || disposed) return;
        probing = true;
        clearRetry();
        try {
            // Readiness probe only: 204 means the install is structurally
            // configured and no blocking overlay is due. The wizard itself is
            // served by the /onboarding page the frame loads.
            const response = await apiFetch('/api/onboarding', { cache: 'no-store' });
            if (disposed) return;
            if (response.status === 204) {
                const access = firstAccessOf(response);
                if (access) return restartInto(access);
                if (finished) return showRestartRequiredOverlay(finished.runtime_label);
                removeOverlay();
                onReady?.();
                return;
            }
            // Only the core's network gate answers 401 here: this page reached
            // the app without signing in (a separately hosted interface, or an
            // expired session). Its sign-in returns to this page.
            if (response.status === 401) {
                openSignIn();
                return;
            }
            if (response.status === 409 && (await response.json()).reason_code === 'reset_interrupted') {
                if (!disposed) {
                    removeOverlay();
                    onReady?.();
                }
                return;
            }
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            framed = true;
            showSetupFrame(overlay);
        } catch (error) {
            if (disposed) return;
            console.error('Failed to load onboarding overlay:', error);
            showReadinessFailure(overlay, String(error?.message || error || 'unknown error'), probeReadiness);
            retryTimer = setTimeout(probeReadiness, retryDelay);
            retryDelay = Math.min(Math.round(retryDelay * 1.5), READINESS_RETRY_MAX_MS);
        } finally {
            probing = false;
        }
    }

    await probeReadiness();
    return () => {
        disposed = true;
        clearRetry();
        restart?.dispose();
        window.removeEventListener('message', handleMessage);
    };
}
