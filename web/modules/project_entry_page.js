// Versioned same-origin entry page (/static/project-entry-v1.html).
// Older builtin servers return 404 for this path instead of silently falling back to Main.
// Read-only verification runs here first: failures remain on this URL with Retry + explicit Open server home.
import { apiClient, apiFetch, openSignIn } from './api_client.js';
import { bootLanguage, fmtInto, translateNow } from './i18n.js';
import { captureObserverMode, ownerReads } from './read_ahead.js';
import {
    buildRootEntryPath,
    buildSignInReturnHref,
    parseProjectBootIntent,
    resolveProjectPermalink,
} from './server_projects.js';

function readObserverParams(href) {
    try { return new URL(String(href || '')).searchParams.getAll('observer'); } catch { return []; }
}

export async function runProjectEntryPage({
    win = globalThis.window,
    doc = globalThis.document,
    fetchImpl = apiFetch,
    client = apiClient,
    signIn = openSignIn,
} = {}) {
    const entryHref = String(win?.location?.href || '');
    const initialObserver = readObserverParams(entryHref);
    captureObserverMode(win?.location, win?.history);
    const observerFlag = initialObserver.includes('1')
        ? '1'
        : (initialObserver.includes('0') ? '0' : (ownerReads() ? '' : '1'));

    const titleEl = doc.querySelector('[data-entry-title]');
    const statusEl = doc.querySelector('[data-entry-status]');
    const actionsEl = doc.querySelector('[data-entry-actions]');
    const homeLink = doc.querySelector('[data-entry-home]');
    const retryBtn = doc.querySelector('[data-entry-retry]');
    const setupLink = doc.querySelector('[data-entry-setup]');

    const intent = parseProjectBootIntent(entryHref);
    const validIntent = intent && intent.kind !== 'invalid' ? intent : null;
    homeLink?.setAttribute?.('href', buildRootEntryPath(null, { observer: observerFlag === '1' ? '1' : '' }));
    setupLink?.setAttribute?.('href', buildRootEntryPath(validIntent, { observer: observerFlag }));

    let lastState = null;
    const paintText = (el, text, params = null) => {
        if (!el) return;
        if (params) {
            fmtInto(el, text, params);
        } else {
            el.removeAttribute?.('data-i18n-fmt');
            el.textContent = text;
            translateNow(el);
        }
    };

    const showState = ({ title, status, statusParams = null, retry = false, setup = false, showActions = true }) => {
        lastState = { title, status, statusParams };
        paintText(titleEl, title);
        paintText(statusEl, status, statusParams);
        if (retryBtn) retryBtn.hidden = !retry;
        if (setupLink) setupLink.hidden = !setup;
        if (actionsEl) actionsEl.hidden = !showActions;
        const primary = setup ? setupLink : (retry ? retryBtn : homeLink);
        for (const control of [homeLink, retryBtn, setupLink]) {
            control?.toggleAttribute?.('data-primary', showActions && control === primary);
        }
        if (showActions && actionsEl) translateNow(actionsEl);
    };

    const repaint = () => {
        if (!lastState) return;
        paintText(titleEl, lastState.title);
        paintText(statusEl, lastState.status, lastState.statusParams);
    };
    win?.addEventListener?.('ouro:language-changed', repaint);
    win?.addEventListener?.('pagehide', () => win?.removeEventListener?.('ouro:language-changed', repaint));

    if (!intent) {
        showState({
            title: 'No project link specified',
            status: 'This entry page expects a project link from Copy project link or a new-project link.',
        });
        return { ok: false, reason: 'missing_intent' };
    }
    if (intent.kind === 'invalid') {
        showState({
            title: 'Project link could not be used',
            status: intent.message,
        });
        return { ok: false, reason: intent.reason };
    }

    const rootTargetUrl = () => new URL(buildRootEntryPath(intent, { observer: observerFlag }), win.location.origin).toString();
    const requestSignIn = () => signIn(buildSignInReturnHref(entryHref, observerFlag === '1'));

    let inFlight = false;
    async function verify() {
        if (inFlight) return null;
        inFlight = true;
        const host = String(win?.location?.host || '').trim();
        showState({
            title: intent.kind === 'new_project' ? 'Opening new project…' : 'Verifying project…',
            status: host ? 'Checking {host}…' : 'Checking this server…',
            statusParams: host ? { host } : null,
            showActions: false,
        });
        try {
            const readyRes = await fetchImpl('/api/onboarding', { cache: 'no-store' });
            if (readyRes.status === 401) {
                requestSignIn();
                return { ok: false, reason: 'auth_required' };
            }
            if (readyRes.status === 200) {
                setupLink?.setAttribute?.('href', buildRootEntryPath(intent, { observer: observerFlag }));
                showState({
                    title: 'Server setup is not finished',
                    status: 'Finish setup on this Ouroboros server before opening or creating a project.',
                    retry: true,
                    setup: true,
                });
                return { ok: false, reason: 'setup_required' };
            }
            const resetInterrupted = readyRes.status === 409
                && (await readyRes.json().catch(() => null))?.reason_code === 'reset_interrupted';
            if (readyRes.status !== 204 && !resetInterrupted) {
                throw new Error(`HTTP ${readyRes.status}`);
            }

            if (intent.kind === 'new_project') {
                const target = rootTargetUrl();
                win.location.replace(target);
                return { ok: true, kind: 'new_project', target };
            }

            const result = await resolveProjectPermalink(intent, { apiClient: client, doc });
            if (!result.ok) {
                showState({
                    title: 'Project could not be opened',
                    status: result.messageKey || result.message || 'This project could not be verified on this server.',
                    statusParams: result.messageParams || null,
                    retry: result.retryable !== false,
                });
                return result;
            }

            const target = rootTargetUrl();
            win.location.replace(target);
            return { ok: true, kind: 'project', project: result.project, target };
        } catch (err) {
            if (err?.status === 401) {
                requestSignIn();
                return { ok: false, reason: 'auth_required' };
            }
            const detail = String(err?.message || '').trim();
            showState({
                title: 'Could not reach this server',
                status: detail ? 'Verification failed: {error}' : 'Verification failed before the project could be checked.',
                statusParams: detail ? { error: detail } : null,
                retry: true,
            });
            return { ok: false, reason: 'error' };
        } finally {
            inFlight = false;
        }
    }

    retryBtn?.addEventListener('click', () => { void verify(); });
    return verify();
}

if (globalThis.document?.querySelector?.('[data-entry-root]')) {
    void bootLanguage();
    void runProjectEntryPage();
}
