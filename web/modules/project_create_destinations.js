/** Destination/server/engine controller for the New Project dialog (project_create.js).
 *  Owns the Where `.ui-segment-group` radio strip, configured SSH engine panel, manual "Another server"
 *  bookmarks, fresh-binding verification on click, and focus recovery when a selected engine is removed. */
import { fmt, fmtInto, translateNow, tx } from './i18n.js';
import { controlIcon, fluentIcon } from './page_icons.js';
import {
    buildProjectPermalink,
    buildServerNewProjectUrl,
    hasDesktopShellObject,
    loadSavedDestinations,
    openServerDestination,
    parseDestinationInput,
    projectEngineDestinations,
    readInAppServerViewState,
    removeDestination,
    sameHostText,
    saveDestination,
    verifyEngineDestinationFresh,
} from './server_projects.js';
import { errorWords, escapeHtmlAttr, setResult } from './ui_primitives.js';

export const SERVER_HELP_EXTERNAL = 'Open the server over HTTPS or your local SSH tunnel, then press + there to create a project. On newer servers you can also open the creation form directly or paste a link from Copy project link.';
const SERVER_HELP_IN_APP = 'Opens inside this app in an isolated view; your work and draft on this Mac stay as you left them. Use HTTPS or your local SSH tunnel, then press + there to create a project. On newer servers you can also open the creation form directly or paste a link from Copy project link.';
const ENGINE_HELP_EXTERNAL = 'Opens this server\'s Ouroboros interface so you can create and work on projects there.';
const ENGINE_HELP_IN_APP = 'Opens inside this app in an isolated view; your work and draft on this Mac stay as you left them.';

const cloneComputers = (value) => (value && typeof value === 'object'
    ? { ...value, engines: Array.isArray(value.engines) ? value.engines.map((entry) => ({ ...entry })) : [] }
    : null);
const engineModeName = (mode) => (String(mode || '').startsWith('engine:') ? String(mode).slice(7) : '');

export function createNewProjectDestinations({
    backdrop,
    q,
    hostLabel = '',
    storage,
    openDestination = openServerDestination,
    inAppServerView = null,
    initialLocation = 'local',
    computers = null,
    subscribeComputers = null,
    refreshComputers = null,
    stateSnapshots = null,
    readComputers = null,
    refreshState = null,
    openEngineSettings = null,
    win = globalThis.window,
    setError,
    isSettled,
    finish,
}) {
    const openGlyph = fluentIcon('open', 14, 'regular');
    const readFromState = () => (stateSnapshots && typeof readComputers === 'function'
        ? readComputers(stateSnapshots.latest?.()) : null);
    const effectiveSubscribe = subscribeComputers || (stateSnapshots && typeof readComputers === 'function'
        ? (listener) => stateSnapshots.watch?.(() => {
            const next = readFromState();
            if (next) listener(next);
        })
        : null);
    const effectiveRefresh = refreshComputers || (typeof refreshState === 'function' && stateSnapshots && typeof readComputers === 'function'
        ? async () => { await refreshState(); return readFromState(); }
        : null);
    let computersState = cloneComputers(computers ?? readFromState());
    let unsubscribeComputers = () => {};
    let engineBusy = false;
    let inAppMode = inAppServerView === true;
    let shellState = inAppServerView === true
        ? 'supported'
        : inAppServerView === false
            ? 'unsupported'
            : (hasDesktopShellObject(win) ? 'pending' : 'none');
    let bridgeReady = false;
    let savedState = loadSavedDestinations(storage);
    const sameHostNativeApp = () => shellState === 'supported';
    const engineList = () => projectEngineDestinations(computersState, { sameHostNativeApp: sameHostNativeApp() });
    const normalizeLocation = (mode) => {
        if (mode === 'server') return 'server';
        const engineName = engineModeName(mode);
        if (engineName && engineList().some((entry) => entry.engineName === engineName)) return `engine:${engineName}`;
        return 'local';
    };
    let locationMode = normalizeLocation(initialLocation);
    let renderedSegmentsKey = '';
    let renderedEnginePanelKey = '';
    let engineActionSeq = 0;

    const actionTail = () => (inAppMode || shellState === 'pending' ? '' : ` ${openGlyph}`);
    const selectedEngine = () => {
        const name = engineModeName(locationMode);
        return name ? engineList().find((entry) => entry.engineName === name) || null : null;
    };

    const setServerError = (result, { formatted = false } = {}) => {
        const el = q('[data-sp-error]');
        if (el) {
            if (formatted) el.dataset.i18nFmt = '1';
            else el.removeAttribute?.('data-i18n-fmt');
        }
        setResult(el, typeof result === 'string' ? { text: result, tone: 'danger' } : result || {});
    };
    const setEngineError = (result, { formatted = false } = {}) => {
        const el = q('[data-np-engine-error]');
        if (el) {
            if (formatted) el.dataset.i18nFmt = '1';
            else el.removeAttribute?.('data-i18n-fmt');
        }
        setResult(el, typeof result === 'string' ? { text: result, tone: 'danger' } : result || {});
    };

    function currentParsed() {
        const raw = (q('[data-sp-input]')?.value || '').trim();
        return raw ? parseDestinationInput(raw) : null;
    }

    function syncLocationHeading() {
        const titleEl = q('[data-np-title]');
        const contextEl = q('[data-np-server-context]');
        const showServerContext = locationMode === 'local' && Boolean(hostLabel);
        if (titleEl) {
            if (showServerContext) {
                fmtInto(titleEl, 'New project on {host}', { host: hostLabel });
            } else {
                titleEl.removeAttribute?.('data-i18n-fmt');
                titleEl.textContent = 'New project';
                translateNow(titleEl);
            }
        }
        if (contextEl) {
            contextEl.hidden = !showServerContext;
            if (showServerContext) {
                fmtInto(contextEl, 'This project will be created on {host}. Files, tasks and history stay on this server, not on another device.', { host: hostLabel });
            }
        }
    }

    function locationSegmentsKey(engines) {
        return JSON.stringify([hostLabel, engines.map((eng) => [eng.engineName, eng.label])]);
    }

    function enginePanelKey(eng) {
        if (!eng) return '';
        return JSON.stringify([
            eng.engineName,
            eng.label,
            eng.linked,
            eng.reachable,
            eng.origin,
            eng.host,
            eng.thisComputer,
            inAppMode,
            shellState,
        ]);
    }

    function hasEngineControlFocus() {
        const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
        if (!activeEl) return false;
        return Boolean(
            q('[data-np-engine]')?.contains?.(activeEl)
            || activeEl === q('[data-sp-primary]')
            || activeEl === q('[data-sp-secondary]'),
        );
    }

    function syncLocationSegmentSelection(strip) {
        strip.querySelectorAll('[data-np-where]').forEach((btn) => {
            const active = btn.dataset.npWhere === locationMode;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-checked', active ? 'true' : 'false');
            btn.setAttribute('tabindex', active ? '0' : '-1');
        });
    }

    function renderLocationSegments({ force = false } = {}) {
        const strip = q('[data-np-location]');
        if (!strip) return;
        const engines = engineList();
        const key = locationSegmentsKey(engines);
        if (!force && key === renderedSegmentsKey) {
            syncLocationSegmentSelection(strip);
            return;
        }
        const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
        const focusedWhere = activeEl && strip.contains?.(activeEl) ? (activeEl.dataset?.npWhere || '') : '';
        const engineSegmentsHtml = engines.map((eng) => {
            const value = `engine:${eng.engineName}`;
            const active = locationMode === value;
            return `<button type="button" class="ui-segment${active ? ' active' : ''}" role="radio" aria-checked="${active ? 'true' : 'false'}" tabindex="${active ? '0' : '-1'}" data-np-where="${escapeHtmlAttr(value)}">${controlIcon('server', 14)}<span data-i18n-skip>${escapeHtmlAttr(eng.label)}</span></button>`;
        }).join('');
        const localActive = locationMode === 'local';
        const serverActive = locationMode === 'server';
        strip.innerHTML = `
            <button type="button" class="ui-segment${localActive ? ' active' : ''}" role="radio" aria-checked="${localActive ? 'true' : 'false'}" tabindex="${localActive ? '0' : '-1'}" data-np-where="local">${controlIcon('monitor', 14)}<span>${hostLabel ? 'This server' : 'This computer'}</span></button>
            ${engineSegmentsHtml}
            <button type="button" class="ui-segment${serverActive ? ' active' : ''}" role="radio" aria-checked="${serverActive ? 'true' : 'false'}" tabindex="${serverActive ? '0' : '-1'}" data-np-where="server">${controlIcon('server', 14)}<span>Another server</span></button>
        `;
        renderedSegmentsKey = key;
        translateNow(strip);
        if (focusedWhere) {
            const buttons = Array.from(strip.querySelectorAll('[data-np-where]'));
            const restored = buttons.find((btn) => btn.dataset.npWhere === focusedWhere)
                || buttons.find((btn) => btn.dataset.npWhere === locationMode)
                || buttons[0];
            restored?.focus?.();
        }
    }

    function syncServerActions() {
        const isServer = locationMode === 'server';
        const eng = selectedEngine();
        const isEngine = Boolean(eng);
        const isLocal = !isServer && !isEngine;
        const parsed = currentParsed();
        const isProjectLink = Boolean(parsed?.ok && parsed.kind === 'project');
        const primary = q('[data-sp-primary]');
        const secondary = q('[data-sp-secondary]');
        const localCreate = q('[data-np-create]');
        const actions = q('.ui-modal-actions');
        localCreate.hidden = !isLocal;
        localCreate.toggleAttribute('data-primary', isLocal);
        if (isLocal) {
            primary.hidden = true;
            primary.removeAttribute('data-primary');
            primary.disabled = false;
            secondary.hidden = true;
            secondary.removeAttribute('data-primary');
            secondary.disabled = false;
            return;
        }
        const tail = actionTail();
        if (isEngine) {
            if (eng.linked && eng.reachable) {
                primary.hidden = false;
                primary.toggleAttribute('data-primary', true);
                primary.disabled = engineBusy;
                primary.innerHTML = `<span>Open server</span>${tail}`;
                primary.dataset.spAction = 'engine-open';
                secondary.hidden = false;
                secondary.removeAttribute('data-primary');
                secondary.disabled = engineBusy;
                secondary.innerHTML = `<span>New project on server</span>${tail}`;
                secondary.dataset.spAction = 'engine-new';
            } else {
                primary.hidden = true;
                primary.removeAttribute('data-primary');
                primary.disabled = false;
                secondary.hidden = true;
                secondary.removeAttribute('data-primary');
                secondary.disabled = false;
            }
            translateNow(actions);
            return;
        }
        primary.hidden = false;
        primary.toggleAttribute('data-primary', true);
        primary.disabled = false;
        secondary.hidden = false;
        secondary.removeAttribute('data-primary');
        secondary.disabled = false;
        primary.innerHTML = isProjectLink ? `<span>Reopen project</span>${tail}` : `<span>Open server</span>${tail}`;
        primary.dataset.spAction = isProjectLink ? 'reopen' : 'open';
        secondary.innerHTML = isProjectLink ? 'Save' : `<span>New project on server</span>${tail}`;
        secondary.dataset.spAction = isProjectLink ? 'save' : 'new';
        const helpEl = q('[data-sp-help]');
        if (helpEl) {
            const desiredHelp = inAppMode ? SERVER_HELP_IN_APP : SERVER_HELP_EXTERNAL;
            if (helpEl.textContent !== desiredHelp) {
                helpEl.textContent = desiredHelp;
                translateNow(helpEl);
            }
        }
        translateNow(actions);
    }

    function renderEnginePanel({ force = false } = {}) {
        const panel = q('[data-np-engine]');
        const eng = selectedEngine();
        if (!panel || !eng) return;
        const key = enginePanelKey(eng);
        if (!force && key === renderedEnginePanelKey) {
            syncServerActions();
            return;
        }
        renderedEnginePanelKey = key;
        const settingsBtn = (label) => (typeof openEngineSettings === 'function'
            ? `<button type="button" class="btn btn-ghost btn-sm" data-np-engine-settings="${escapeHtmlAttr(eng.engineName)}">${escapeHtmlAttr(label)}</button>`
            : '');
        if (eng.linked && eng.reachable) {
            panel.innerHTML = `
                <div class="new-project-engine-card">
                    <div class="new-project-engine-head">
                        <div class="new-project-engine-id">
                            <strong class="new-project-engine-name" data-i18n-skip>${escapeHtmlAttr(eng.label)}</strong>
                            <span class="new-project-engine-host" data-i18n-skip title="${escapeHtmlAttr(eng.origin)}">${escapeHtmlAttr(eng.host)}</span>
                        </div>
                        ${settingsBtn('Change in Settings')}
                    </div>
                    <p class="ui-field-help" data-np-engine-help>${escapeHtmlAttr(inAppMode ? ENGINE_HELP_IN_APP : ENGINE_HELP_EXTERNAL)}</p>
                </div>
                <div class="new-project-error ui-result" data-np-engine-error role="alert"></div>
            `;
        } else if (eng.linked) {
            const computerName = eng.thisComputer || tx('the host computer');
            const localityMsg = fmt(
                '{host} is a host-local tunnel address and can only open inside the Ouroboros desktop app on {computer}. Open it there, or set an https:// address in Settings.',
                { host: eng.host, computer: computerName },
            );
            panel.innerHTML = `
                <div class="new-project-engine-card">
                    <div class="new-project-engine-head">
                        <div class="new-project-engine-id">
                            <strong class="new-project-engine-name" data-i18n-skip>${escapeHtmlAttr(eng.label)}</strong>
                            <span class="new-project-engine-host" data-i18n-skip title="${escapeHtmlAttr(eng.origin)}">${escapeHtmlAttr(eng.host)}</span>
                        </div>
                        ${settingsBtn('Change in Settings')}
                    </div>
                    <p class="new-project-trust-note" data-np-engine-locality data-i18n-fmt>${escapeHtmlAttr(localityMsg)}</p>
                </div>
                <div class="new-project-error ui-result" data-np-engine-error role="alert"></div>
            `;
        } else {
            const leadMsg = fmt(
                '{name} is configured as an SSH Claudexor engine, which does not include a web address. Set its Ouroboros server address once in Settings to open it here.',
                { name: eng.label },
            );
            panel.innerHTML = `
                <div class="new-project-engine-card">
                    <div class="new-project-engine-head">
                        <div class="new-project-engine-id">
                            <strong class="new-project-engine-name" data-i18n-skip>${escapeHtmlAttr(eng.label)}</strong>
                        </div>
                        ${settingsBtn('Set address in Settings')}
                    </div>
                    <p class="ui-field-help" data-np-engine-lead data-i18n-fmt>${escapeHtmlAttr(leadMsg)}</p>
                </div>
                <div class="new-project-error ui-result" data-np-engine-error role="alert"></div>
            `;
        }
        translateNow(panel);
        syncServerActions();
    }

    function renderSavedList() {
        const wrap = q('[data-sp-saved-wrap]');
        const list = q('[data-sp-saved-list]');
        const entries = savedState.entries || [];
        const tail = actionTail();
        wrap.hidden = !entries.length;
        list.innerHTML = entries.map((entry) => {
            const isProject = entry.kind === 'project';
            const name = entry.label || (isProject ? entry.projectId : entry.host);
            const hostInName = sameHostText(name, entry.host);
            const meta = isProject
                ? (hostInName ? tx('Project') : fmt('Project · {host}', { host: entry.host }))
                : (hostInName ? tx('Server') : fmt('Server · {host}', { host: entry.host }));
            const tip = isProject ? `${entry.origin} · ${entry.projectId}` : entry.origin;
            return `
                <div class="ui-row" data-sp-entry-key="${escapeHtmlAttr(entry.key)}">
                    <span class="ui-row-title" data-i18n-authored title="${escapeHtmlAttr(tip)}">${escapeHtmlAttr(name)}</span>
                    <span class="ui-row-meta" data-i18n-fmt>${escapeHtmlAttr(meta)}</span>
                    <div class="ui-row-actions">
                        ${isProject
                            ? `<button type="button" class="btn btn-default btn-sm" data-sp-row-reopen="${escapeHtmlAttr(entry.key)}"><span>Reopen</span>${tail}</button>`
                            : `<button type="button" class="btn btn-default btn-sm" data-sp-row-new="${escapeHtmlAttr(entry.origin)}" data-sp-row-label="${escapeHtmlAttr(entry.label || '')}"><span>New project</span>${tail}</button>
                               <button type="button" class="btn btn-default btn-sm" data-sp-row-open="${escapeHtmlAttr(entry.origin)}" data-sp-row-label="${escapeHtmlAttr(entry.label || '')}"><span>Open</span>${tail}</button>`}
                        <button type="button" class="btn btn-default btn-sm" data-sp-row-remove="${escapeHtmlAttr(entry.key)}">Remove</button>
                    </div>
                </div>
            `;
        }).join('');
        translateNow(list);
        syncServerActions();
    }

    function setLocation(mode) {
        const prevMode = locationMode;
        locationMode = normalizeLocation(mode);
        if (prevMode !== locationMode) {
            engineActionSeq += 1;
            engineBusy = false;
            renderedEnginePanelKey = '';
        }
        const isServer = locationMode === 'server';
        const isEngine = Boolean(selectedEngine());
        const strip = q('[data-np-location]');
        if (strip) syncLocationSegmentSelection(strip);
        q('[data-np-local]').hidden = isServer || isEngine;
        q('[data-np-engine]').hidden = !isEngine;
        q('[data-np-server]').hidden = !isServer;
        syncLocationHeading();
        setError('');
        setServerError(isServer && !savedState.ok && savedState.unreadable ? { text: savedState.error, tone: 'warn' } : '');
        if (isEngine) renderEnginePanel();
        else {
            renderedEnginePanelKey = '';
            renderSavedList();
        }
    }

    function fallBackToLocalAfterRemoval(removedName, { restoreFocus = false } = {}) {
        renderedEnginePanelKey = '';
        setLocation('local');
        renderLocationSegments();
        if (restoreFocus) {
            const localRadio = q('[data-np-where="local"]');
            if (localRadio && typeof document !== 'undefined' && document.activeElement !== localRadio) {
                localRadio.focus?.();
            }
        }
        setError(
            { text: fmt('{name} was removed. Choose another destination.', { name: removedName }), tone: 'warn' },
            { formatted: true },
        );
    }

    function applyComputersUpdate(nextComputers) {
        if (isSettled() || !nextComputers) return;
        const prevMode = locationMode;
        const prevSelected = selectedEngine();
        const hadEngineFocus = hasEngineControlFocus();
        computersState = cloneComputers(nextComputers);
        if (prevMode.startsWith('engine:') && !selectedEngine()) {
            const removedName = prevSelected?.label || engineModeName(prevMode);
            fallBackToLocalAfterRemoval(removedName, { restoreFocus: hadEngineFocus });
            return;
        }
        renderLocationSegments();
        if (selectedEngine()) renderEnginePanel();
    }

    async function launchServerUrl(url, trigger, {
        label = '', storageWarning = '', storageWarningFormatted = false, requireInApp = false, reportError = setServerError,
    } = {}) {
        try {
            const outcome = await openDestination(url, { win, from: trigger, label, ready: bridgeReady, requireInApp });
            if (isSettled()) return;
            const warningText = storageWarning ? (storageWarningFormatted ? storageWarning : tx(storageWarning)) : '';
            if (outcome?.ok) {
                if (warningText) {
                    reportError({ text: fmt('{warning} Opened without saving.', { warning: warningText }), tone: 'warn' }, { formatted: true });
                } else {
                    finish(null);
                }
            } else if (outcome?.degraded === 'copy-link') {
                if (warningText) {
                    reportError({ text: fmt('{warning} Link copied — open it in your browser.', { warning: warningText }), tone: 'info' }, { formatted: true });
                } else {
                    reportError({ text: 'Link copied — open it in your browser.', tone: 'info' });
                }
            } else if (outcome?.error) {
                reportError(outcome.error);
            }
        } catch (err) {
            if (isSettled()) return;
            reportError(err?.message ? errorWords(err) : 'Could not open the server link.');
        }
    }

    async function handleEngineAction(action, trigger) {
        const eng = selectedEngine();
        if (!eng || engineBusy || !eng.linked || !eng.reachable) return;
        setEngineError('');
        const requestedMode = locationMode;
        const seq = ++engineActionSeq;
        const selected = {
            engineName: eng.engineName,
            label: eng.label,
            origin: eng.origin,
            binding: eng.binding,
            loopback: eng.loopback,
        };
        let current = eng;
        if (typeof effectiveRefresh === 'function') {
            engineBusy = true;
            syncServerActions();
            const verified = await verifyEngineDestinationFresh({
                engineName: selected.engineName,
                expectedOrigin: selected.origin,
                expectedBinding: selected.binding,
                refreshComputers: effectiveRefresh,
                sameHostNativeApp: sameHostNativeApp(),
            });
            if (seq === engineActionSeq) engineBusy = false;
            if (isSettled()) return;
            const stillSelected = seq === engineActionSeq && locationMode === requestedMode;
            if (verified.reason === 'refresh_failed') {
                if (!stillSelected) return;
                syncServerActions();
                setEngineError(verified.error);
                return;
            }
            const prevCurrentSelected = selectedEngine();
            const hadEngineFocus = hasEngineControlFocus();
            computersState = cloneComputers(verified.fresh);
            if (!stillSelected) {
                if (locationMode.startsWith('engine:') && !selectedEngine()) {
                    const removedName = prevCurrentSelected?.label || engineModeName(locationMode);
                    fallBackToLocalAfterRemoval(removedName, { restoreFocus: hadEngineFocus });
                } else {
                    renderLocationSegments();
                    if (selectedEngine()) renderEnginePanel();
                }
                return;
            }
            if (verified.reason === 'removed') {
                fallBackToLocalAfterRemoval(selected.label, { restoreFocus: hadEngineFocus });
                return;
            }
            renderLocationSegments();
            if (!verified.ok) {
                renderEnginePanel();
                setEngineError(verified.error);
                return;
            }
            current = verified.current;
            syncServerActions();
        }
        if (isSettled() || seq !== engineActionSeq || locationMode !== requestedMode) return;
        const targetUrl = action === 'engine-new'
            ? (() => {
                try { return buildServerNewProjectUrl(current.origin); } catch (err) {
                    setEngineError(err?.message || 'Invalid server address.');
                    return '';
                }
            })()
            : `${current.origin}/`;
        if (!targetUrl) return;
        await launchServerUrl(targetUrl, trigger, {
            label: current.label,
            requireInApp: current.loopback,
            reportError: setEngineError,
        });
    }

    async function handleServerInputAction(action, trigger) {
        setServerError('');
        const input = q('[data-sp-input]')?.value || '';
        const label = q('[data-sp-label]')?.value || '';
        const parsed = parseDestinationInput(input);
        if (!parsed.ok) {
            setServerError(parsed.error);
            q('[data-sp-input]')?.focus?.();
            return;
        }
        const saved = saveDestination({ input, label }, { storage });
        if (saved.ok) {
            savedState = { ok: true, entries: saved.entries, unreadable: false, error: '' };
            if (action === 'save') {
                if (q('[data-sp-input]')) q('[data-sp-input]').value = '';
                if (q('[data-sp-label]')) q('[data-sp-label]').value = '';
                renderSavedList();
                return;
            }
            renderSavedList();
        } else if (action === 'save') {
            setServerError(saved.error, { formatted: Boolean(saved.formatted) });
            return;
        }
        const targetUrl = parsed.kind === 'project'
            ? parsed.url
            : action === 'new' ? buildServerNewProjectUrl(parsed.origin) : parsed.url;
        await launchServerUrl(targetUrl, trigger, {
            label: saved.entry?.label || label,
            storageWarning: saved.ok ? '' : saved.error,
            storageWarningFormatted: Boolean(saved.formatted),
        });
    }

    q('[data-sp-input]')?.addEventListener('input', () => { setServerError(''); syncServerActions(); });
    q('[data-np-location]')?.addEventListener('keydown', (event) => {
        if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(event.key)) return;
        const buttons = Array.from(backdrop.querySelectorAll('[data-np-where]'));
        if (!buttons.length) return;
        event.preventDefault();
        const currentIdx = Math.max(0, buttons.findIndex((btn) => btn.dataset.npWhere === locationMode));
        let nextIdx = currentIdx;
        if (event.key === 'Home') nextIdx = 0;
        else if (event.key === 'End') nextIdx = buttons.length - 1;
        else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') nextIdx = (currentIdx - 1 + buttons.length) % buttons.length;
        else nextIdx = (currentIdx + 1) % buttons.length;
        const targetBtn = buttons[nextIdx];
        if (!targetBtn) return;
        setLocation(targetBtn.dataset.npWhere);
        targetBtn.focus?.();
    });

    const onLanguageChanged = () => {
        syncLocationHeading();
        renderLocationSegments({ force: true });
        if (selectedEngine()) renderEnginePanel({ force: true });
        else renderSavedList();
    };
    const probeInApp = async () => {
        if (isSettled() || typeof inAppServerView === 'boolean') return;
        const cap = await readInAppServerViewState({ win, ready: bridgeReady });
        const nextInApp = cap.state === 'supported' || cap.state === 'unavailable';
        if (isSettled() || (nextInApp === inAppMode && cap.state === shellState)) return;
        inAppMode = nextInApp;
        shellState = cap.state;
        if (selectedEngine()) renderEnginePanel();
        else renderSavedList();
    };
    const onPywebviewReady = () => {
        bridgeReady = true;
        void probeInApp();
    };
    const eventWin = win || (typeof window !== 'undefined' ? window : null);
    eventWin?.addEventListener?.('ouro:language-changed', onLanguageChanged);
    eventWin?.addEventListener?.('pywebviewready', onPywebviewReady);
    if (typeof effectiveSubscribe === 'function') {
        unsubscribeComputers = effectiveSubscribe(applyComputersUpdate) || (() => {});
    }
    void probeInApp();

    function handleClick(target) {
        const whereBtn = target.closest('[data-np-where]');
        if (whereBtn) { setLocation(whereBtn.dataset.npWhere); return true; }
        const primaryBtn = target.closest('[data-sp-primary]');
        if (primaryBtn) {
            if (primaryBtn.disabled) return true;
            const action = primaryBtn.dataset.spAction || 'open';
            if (action.startsWith('engine-')) void handleEngineAction(action, primaryBtn);
            else void handleServerInputAction(action, primaryBtn);
            return true;
        }
        const secondaryBtn = target.closest('[data-sp-secondary]');
        if (secondaryBtn) {
            if (secondaryBtn.disabled) return true;
            const action = secondaryBtn.dataset.spAction || 'new';
            if (action.startsWith('engine-')) void handleEngineAction(action, secondaryBtn);
            else void handleServerInputAction(action, secondaryBtn);
            return true;
        }
        const engineSettingsBtn = target.closest('[data-np-engine-settings]');
        if (engineSettingsBtn) {
            const targetName = engineSettingsBtn.dataset.npEngineSettings || '';
            finish(null);
            if (targetName) openEngineSettings?.(targetName);
            return true;
        }
        const rowNew = target.closest('[data-sp-row-new]');
        if (rowNew) {
            try { void launchServerUrl(buildServerNewProjectUrl(rowNew.dataset.spRowNew), rowNew, { label: rowNew.dataset.spRowLabel || '' }); }
            catch (err) { setServerError(err?.message || 'Invalid server address.'); }
            return true;
        }
        const rowOpen = target.closest('[data-sp-row-open]');
        if (rowOpen) {
            void launchServerUrl(`${rowOpen.dataset.spRowOpen}/`, rowOpen, { label: rowOpen.dataset.spRowLabel || '' });
            return true;
        }
        const rowReopen = target.closest('[data-sp-row-reopen]');
        if (rowReopen) {
            const entry = (savedState.entries || []).find((item) => item.key === rowReopen.dataset.spRowReopen);
            if (!entry) return true;
            try { void launchServerUrl(buildProjectPermalink(entry), rowReopen, { label: entry.label || '' }); }
            catch (err) { setServerError(err?.message || 'Invalid project link.'); }
            return true;
        }
        const rowRemove = target.closest('[data-sp-row-remove]');
        if (rowRemove) {
            const res = removeDestination(rowRemove.dataset.spRowRemove, { storage });
            if (!res.ok) {
                setServerError(res.error);
                return true;
            }
            savedState = { ok: true, entries: res.entries, unreadable: false, error: '' };
            setServerError('');
            renderSavedList();
            return true;
        }
        return false;
    }

    function mount() {
        renderLocationSegments();
        if (locationMode !== 'local') setLocation(locationMode);
        else {
            syncLocationHeading();
            renderSavedList();
        }
    }

    function initialFocusTarget() {
        if (locationMode === 'server') return q('[data-sp-input]');
        if (selectedEngine()) return q('[data-sp-primary]') || q('[data-np-engine-settings]') || q('[data-np-cancel]');
        return q('[data-np-name]');
    }

    function dispose() {
        unsubscribeComputers();
        eventWin?.removeEventListener?.('ouro:language-changed', onLanguageChanged);
        eventWin?.removeEventListener?.('pywebviewready', onPywebviewReady);
    }

    return {
        isLocal: () => locationMode === 'local',
        handleClick,
        mount,
        initialFocusTarget,
        dispose,
    };
}
