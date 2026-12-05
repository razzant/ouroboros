/**
 * Compact sidebar access to saved remote server destinations (and any parked macOS in-app view).
 * Renders below `#nav-projects-list` inside `#nav-projects` without a second scroller or polling.
 */
import { fmt, translateNow, tx } from './i18n.js';
import { SHELL_ICONS, controlIcon, fluentIcon } from './page_icons.js';
import {
    REMOTE_VIEW_STATE_EVENT,
    SERVER_DESTINATIONS_CHANGED_EVENT,
    SERVER_PROJECTS_STORAGE_KEY,
    buildProjectPermalink,
    hasDesktopShellObject,
    loadSavedDestinations,
    openServerDestination,
    parseDestinationInput,
    projectEngineDestinations,
    readInAppServerViewState,
    sameHostText,
    verifyEngineDestinationFresh,
} from './server_projects.js';
import { showToast } from './toast.js';
import { shellBridgeApi } from './ui_helpers.js';
import { escapeHtmlAttr } from './ui_primitives.js';

export const MAX_SIDEBAR_SERVERS = 4;

export function mountServerNav(projectsSection, onManage, { computers = null, refreshComputers = null, refreshState = null } = {}) {
    if (!projectsSection) return { refresh() {}, setComputers() {}, followState() {}, dispose() {} };
    const host = projectsSection.ownerDocument.createElement('div');
    host.id = 'nav-server-destinations';
    host.className = 'nav-server-destinations';
    host.hidden = true;
    projectsSection.append(host);
    let stateSource = null;
    let readStateComputers = null;
    let unwatch = () => {};
    const readLatest = () => (stateSource && readStateComputers ? readStateComputers(stateSource.latest?.()) : null);
    const effectiveRefresh = refreshComputers || (typeof refreshState === 'function'
        ? async () => { await refreshState(); return readLatest(); }
        : null);
    const nav = createServerNav({ container: host, onManage, computers, refreshComputers: effectiveRefresh });
    return {
        ...nav,
        followState(stateSnapshots, readComputers) {
            unwatch();
            stateSource = stateSnapshots || null;
            readStateComputers = typeof readComputers === 'function' ? readComputers : null;
            if (!stateSource || !readStateComputers) { unwatch = () => {}; return; }
            const initial = readLatest();
            if (initial) nav.setComputers(initial);
            unwatch = stateSource.watch?.(() => {
                const next = readLatest();
                if (next) nav.setComputers(next);
            }) || (() => {});
        },
        dispose() {
            unwatch();
            unwatch = () => {};
            nav.dispose();
        },
    };
}

const entryUrl = (entry) => (entry.kind === 'project' ? buildProjectPermalink(entry) : `${entry.origin}/`);
const EMPTY_REMOTE = Object.freeze({ open: false, active: false, phase: '', origin: '', host: '', entry_url: '', label: '', project_id: '' });

export function createServerNav({
    container,
    storage,
    win = globalThis.window,
    doc = container?.ownerDocument || globalThis.document,
    openDestination = openServerDestination,
    onManage = null,
    showNotice = showToast,
    computers = null,
    refreshComputers = null,
} = {}) {
    if (!container || !doc) return { refresh() {}, setComputers() {}, dispose() {} };

    let disposed = false;
    let inAppMode = false;
    let shellState = hasDesktopShellObject(win) ? 'pending' : 'none';
    let bridgeReady = false;
    let remote = { ...EMPTY_REMOTE };
    let currentComputers = computers;
    let lastEnginesSignature = '';
    const readApi = () => shellBridgeApi(win);

    function reachableEngines() {
        const list = projectEngineDestinations(currentComputers, { sameHostNativeApp: shellState === 'supported' });
        const seenOrigins = new Set();
        const unique = [];
        for (const entry of list) {
            if (!entry.linked || !entry.reachable) continue;
            if (seenOrigins.has(entry.origin)) continue;
            seenOrigins.add(entry.origin);
            unique.push(entry);
        }
        return unique;
    }

    function enginesSignature() {
        return JSON.stringify([shellState, reachableEngines().map((entry) => [entry.engineName, entry.label, entry.origin, entry.binding])]);
    }

    function collectRows() {
        const loaded = loadSavedDestinations(storage);
        const saved = loaded.ok ? loaded.entries : [];
        const engines = reachableEngines();
        const engineOrigins = new Set(engines.map((entry) => entry.origin));
        const rawRemoteUrl = String(remote.entry_url || '').trim();
        const remoteFallbackOrigin = String(remote.origin || '').replace(/\/+$/, '');
        const remoteUrl = rawRemoteUrl || (remoteFallbackOrigin ? `${remoteFallbackOrigin}/` : '');
        const parsedRemote = remoteUrl ? parseDestinationInput(remoteUrl) : null;
        const remoteOrigin = remoteFallbackOrigin || (parsedRemote?.ok ? parsedRemote.origin : '');
        const hasOpen = Boolean(inAppMode && remote.open && remoteOrigin);
        const remoteProjectId = String(
            (parsedRemote?.ok && parsedRemote.kind === 'project' ? parsedRemote.projectId : '')
            || remote.project_id
            || '',
        );
        const remoteIsExactProject = Boolean(parsedRemote?.ok && parsedRemote.kind === 'project');

        let openRow = null;
        const rows = [];
        for (const engine of engines) {
            rows.push({
                key: engine.key,
                kind: 'server',
                origin: engine.origin,
                host: engine.host,
                label: engine.label,
                projectId: '',
                url: engine.url,
                isOpen: false,
                engineName: engine.engineName,
                binding: engine.binding,
                loopback: engine.loopback,
            });
        }
        for (const entry of saved) {
            if (entry.kind === 'server' && engineOrigins.has(entry.origin)) continue;
            const url = entryUrl(entry);
            // A server without project permalinks may be editing any room at '/'.
            // Keep Resume (no navigation) separate from an explicit visit to its home.
            const isOpen = hasOpen && entry.kind === 'project' && remoteIsExactProject && entry.key === parsedRemote.key;
            const row = {
                key: entry.key,
                kind: entry.kind,
                origin: entry.origin,
                host: entry.host,
                label: entry.label || (isOpen ? remote.label || '' : ''),
                projectId: entry.projectId || '',
                url,
                isOpen,
            };
            if (isOpen && !openRow) openRow = row;
            else rows.push(row);
        }
        const totalDestinations = rows.length + (openRow ? 1 : 0);
        if (hasOpen) {
            if (!openRow) {
                const isProject = Boolean(remoteIsExactProject || remoteProjectId);
                const host = remote.host || (parsedRemote?.ok ? parsedRemote.host : '') || remoteOrigin;
                openRow = {
                    key: `open|${parsedRemote?.ok ? parsedRemote.key : remoteUrl}`,
                    kind: isProject ? 'project' : 'server',
                    origin: remoteOrigin,
                    host,
                    label: remote.label || '',
                    projectId: remoteProjectId,
                    url: parsedRemote?.ok ? parsedRemote.url : remoteUrl,
                    isOpen: true,
                };
            }
            rows.unshift(openRow);
        }
        return { rows, totalSaved: totalDestinations };
    }

    function render() {
        if (disposed) return;
        const { rows, totalSaved } = collectRows();
        if (!rows.length) {
            container.hidden = true;
            container.innerHTML = '';
            return;
        }
        const visible = rows.slice(0, MAX_SIDEBAR_SERVERS);
        const ext = inAppMode || shellState === 'pending' ? '' : fluentIcon('open', 12, 'regular');
        const icon = controlIcon('server', 16);
        container.hidden = false;
        container.innerHTML = `
            <div class="nav-server-heading" data-i18n-fmt>${escapeHtmlAttr(tx('Other servers'))}</div>
            <div class="nav-server-list">
                ${visible.map((row) => {
                    const name = row.label || (row.kind === 'project' ? row.projectId : row.host);
                    const hostInName = sameHostText(name, row.host);
                    const meta = row.isOpen
                        ? (hostInName ? tx('Open') : fmt('Open · {host}', { host: row.host }))
                        : row.kind === 'project'
                            ? (hostInName ? tx('Project') : fmt('Project · {host}', { host: row.host }))
                            : (hostInName ? '' : row.host);
                    const metaI18n = row.isOpen || row.kind === 'project' ? 'data-i18n-fmt' : 'data-i18n-skip';
                    const tip = row.kind === 'project' ? `${row.origin} · ${row.projectId}` : row.origin;
                    return `
                        <div class="nav-server-item${row.isOpen ? ' is-open' : ''}" data-sn-key="${escapeHtmlAttr(row.key)}">
                            <button type="button" class="nav-server-row" ${row.isOpen ? 'data-sn-resume' : `data-sn-open="${escapeHtmlAttr(row.url)}"`}${row.engineName ? ` data-sn-engine="${escapeHtmlAttr(row.engineName)}" data-sn-origin="${escapeHtmlAttr(row.origin)}" data-sn-binding="${escapeHtmlAttr(row.binding || '')}" data-sn-loopback="${row.loopback ? '1' : '0'}"` : ''} data-sn-label="${escapeHtmlAttr(row.label)}" data-i18n-skip title="${escapeHtmlAttr(tip)}">
                                <span class="nav-server-icon" aria-hidden="true">${icon}</span>
                                <span class="nav-server-text">
                                    <span class="nav-server-name" data-i18n-skip>${escapeHtmlAttr(name)}</span>
                                    ${meta ? `<span class="nav-server-meta" ${metaI18n}>${escapeHtmlAttr(meta)}</span>` : ''}
                                </span>
                                ${ext ? `<span class="nav-server-ext" aria-hidden="true">${ext}</span>` : ''}
                            </button>
                            ${row.isOpen ? `<button type="button" class="nav-server-close" data-sn-close aria-label="Close remote server view" title="Close remote server view">${SHELL_ICONS.close}</button>` : ''}
                        </div>
                    `;
                }).join('')}
                ${rows.length > visible.length && onManage
                    ? `<button type="button" class="nav-projects-more nav-server-more" data-sn-manage data-i18n-fmt>${escapeHtmlAttr(fmt('More servers ({n})', { n: totalSaved }))}</button>`
                    : ''}
            </div>
        `;
        translateNow(container);
    }

    async function syncShellState() {
        if (disposed) return;
        const cap = await readInAppServerViewState({ win, ready: bridgeReady });
        if (disposed) return;
        shellState = cap.state;
        inAppMode = cap.state === 'supported' || cap.state === 'unavailable';
        const api = readApi();
        if (cap.state === 'supported' && typeof api?.server_view_status === 'function') {
            try {
                const status = await api.server_view_status();
                if (!disposed && status && typeof status === 'object') remote = { ...EMPTY_REMOTE, ...status };
            } catch (err) {
                if (!disposed) showNotice(err?.message || 'Could not read remote server view status.', 'warn');
            }
        } else if (!inAppMode) {
            remote = { ...EMPTY_REMOTE };
        }
        lastEnginesSignature = enginesSignature();
        render();
    }

    const onClick = async (event) => {
        const target = event.target;
        if (!target || typeof target.closest !== 'function') return;
        if (target.closest('[data-sn-resume]')) {
            event.stopPropagation();
            try {
                const res = await readApi()?.resume_server_view?.();
                if (!disposed && !res?.ok) showNotice(res?.error || 'Could not resume the remote server view.', 'warn');
            } catch (err) {
                if (!disposed) showNotice(err?.message || 'Could not resume the remote server view.', 'error');
            }
            return;
        }
        if (target.closest('[data-sn-close]')) {
            event.stopPropagation();
            const api = readApi();
            if (typeof api?.close_server_view !== 'function') return;
            try {
                const res = await api.close_server_view();
                if (!disposed && res && typeof res === 'object') {
                    if (res.ok === false && res.error) showNotice(res.error, 'error');
                    if (typeof res.open === 'boolean') {
                        remote = res.open ? { ...EMPTY_REMOTE, ...res } : { ...EMPTY_REMOTE };
                        render();
                    } else if (res.ok !== false) {
                        remote = { ...EMPTY_REMOTE };
                        render();
                    }
                }
            } catch (err) {
                if (!disposed) showNotice(err?.message || 'Could not close remote server view.', 'error');
            }
            return;
        }
        if (target.closest('[data-sn-manage]')) { event.stopPropagation(); onManage?.(); return; }
        const openBtn = target.closest('[data-sn-open]');
        if (!openBtn) return;
        event.stopPropagation();
        const url = openBtn.dataset?.snOpen || '';
        if (!url) return;
        const label = openBtn.dataset?.snLabel || '';
        const engineName = openBtn.dataset?.snEngine || '';
        const expectedOrigin = openBtn.dataset?.snOrigin || '';
        const expectedBinding = openBtn.dataset?.snBinding || '';
        const requireInApp = openBtn.dataset?.snLoopback === '1';
        if (engineName && typeof refreshComputers === 'function') {
            const verified = await verifyEngineDestinationFresh({
                engineName,
                expectedOrigin,
                expectedBinding,
                refreshComputers,
                sameHostNativeApp: shellState === 'supported',
            });
            if (disposed) return;
            if (verified.fresh) {
                currentComputers = verified.fresh;
                lastEnginesSignature = enginesSignature();
            }
            if (!verified.ok) {
                if (verified.fresh) render();
                showNotice(verified.error, 'warn');
                return;
            }
        }
        try {
            const outcome = await openDestination(url, { win, doc, from: openBtn, label, ready: bridgeReady, requireInApp });
            if (disposed) return;
            if (outcome?.ok && outcome?.inApp) {
                inAppMode = true;
                shellState = 'supported';
                const parsedOpened = parseDestinationInput(outcome.entry_url || url);
                remote = {
                    ...EMPTY_REMOTE,
                    open: true,
                    active: true,
                    phase: outcome.phase || 'preparing',
                    origin: outcome.origin || (parsedOpened.ok ? parsedOpened.origin : ''),
                    host: outcome.host || (parsedOpened.ok ? parsedOpened.host : ''),
                    entry_url: outcome.entry_url || url,
                    label: outcome.label ?? label,
                    project_id: outcome.project_id || (parsedOpened.ok && parsedOpened.kind === 'project' ? parsedOpened.projectId : ''),
                };
                render();
            } else if (outcome?.ok === false && outcome?.error) {
                showNotice(outcome.error, outcome.pending ? 'warn' : 'error');
            }
        } catch (err) {
            if (!disposed) showNotice(err?.message || 'Could not open the server link.', 'error');
        }
    };

    const onChanged = () => render();
    const onStorage = (e) => { if (!e?.key || e.key === SERVER_PROJECTS_STORAGE_KEY) render(); };
    const onRemoteState = (e) => {
        const d = e?.detail;
        if (!d || typeof d !== 'object') return;
        if (typeof d.supported === 'boolean') {
            inAppMode = d.supported;
            shellState = d.supported ? (d.ready === false ? 'unavailable' : 'supported') : 'unsupported';
        }
        remote = d.open ? { ...EMPTY_REMOTE, ...d } : { ...EMPTY_REMOTE };
        lastEnginesSignature = enginesSignature();
        render();
    };
    const onReady = () => {
        bridgeReady = true;
        void syncShellState();
    };

    container.addEventListener('click', onClick);
    win?.addEventListener?.(SERVER_DESTINATIONS_CHANGED_EVENT, onChanged);
    win?.addEventListener?.('storage', onStorage);
    win?.addEventListener?.(REMOTE_VIEW_STATE_EVENT, onRemoteState);
    win?.addEventListener?.('pywebviewready', onReady);
    win?.addEventListener?.('ouro:language-changed', onChanged);

    lastEnginesSignature = enginesSignature();
    render();
    void syncShellState();

    return {
        refresh: render,
        setComputers(nextComputers) {
            currentComputers = nextComputers || null;
            const nextSignature = enginesSignature();
            if (nextSignature === lastEnginesSignature) return;
            lastEnginesSignature = nextSignature;
            render();
        },
        dispose() {
            if (disposed) return;
            disposed = true;
            container.removeEventListener('click', onClick);
            win?.removeEventListener?.(SERVER_DESTINATIONS_CHANGED_EVENT, onChanged);
            win?.removeEventListener?.('storage', onStorage);
            win?.removeEventListener?.(REMOTE_VIEW_STATE_EVENT, onRemoteState);
            win?.removeEventListener?.('pywebviewready', onReady);
            win?.removeEventListener?.('ouro:language-changed', onChanged);
        },
    };
}
