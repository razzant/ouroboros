// Separate Ouroboros server Project entry and exact read-only reconnect links.
//
// Versioned entry path (/static/project-entry-v1.html) is owned by the served UI and returns 404 on older builtin
// servers instead of silently opening Main. Manual "Open server" uses "/" explicitly. Nothing here performs
// cross-origin fetches, exchanges credentials, proxies admin APIs, copies folders, or creates work on reconnect.
import { documentScope, forgetProjectPreviews, provenScope } from './chat_preview.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { readShellInfo, shellCapability } from './desktop_shell.js';
import { fmt, tx } from './i18n.js';
import { modalNotice, showToast } from './toast.js';
import { copyTextToClipboard, openExternalViaHostBridge, shellBridgeApi } from './ui_helpers.js';

export const SERVER_PROJECTS_STORAGE_KEY = 'ouroboros.server-projects.v1';
export const SERVER_PROJECTS_SCHEMA_VERSION = 1;
export const PROJECT_ENTRY_PATH = '/static/project-entry-v1.html';
export const SERVER_DESTINATIONS_CHANGED_EVENT = 'ouro:server-destinations-changed';
export const REMOTE_VIEW_STATE_EVENT = 'ouro:remote-view-state';

export const BOOT_PARAM_PROJECT = 'ouro_project';
export const BOOT_PARAM_ROOM = 'ouro_room';
export const BOOT_PARAM_SCOPE = 'ouro_scope';
export const BOOT_PARAM_NEW_PROJECT = 'ouro_new_project';

const BOOT_PARAMS = [BOOT_PARAM_PROJECT, BOOT_PARAM_ROOM, BOOT_PARAM_SCOPE, BOOT_PARAM_NEW_PROJECT];
const MAX_SAVED_DESTINATIONS = 64;
const MAX_LABEL_LENGTH = 80;

// Mirrors ouroboros/project_facts.py::explicit_project_id_ok + sanitize_project_id.
const PROJECT_ID_PATTERN = /^[a-z0-9_](?:[a-z0-9_.-]{0,62}[a-z0-9_])?$/;
const RESERVED_PROJECT_STEMS = new Set([
    'con', 'prn', 'aux', 'nul',
    ...Array.from({ length: 9 }, (_, i) => `com${i + 1}`),
    ...Array.from({ length: 9 }, (_, i) => `lpt${i + 1}`),
]);
const POSITIVE_INT = /^[1-9]\d*$/;
const IPV4_LOOPBACK = /^127\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$/;
const IPV6_MAPPED_LOOPBACK = /^\[::ffff:7f[0-9a-f]{2}:[0-9a-f]{1,4}\]$/;

export function isValidExplicitProjectId(value) {
    if (typeof value !== 'string' || !value || value !== value.trim() || value.length > 64) return false;
    if (!PROJECT_ID_PATTERN.test(value)) return false;
    return !RESERVED_PROJECT_STEMS.has(value.split('.', 1)[0]);
}

export function parseProjectRoomId(value) {
    const raw = typeof value === 'number' ? (Number.isSafeInteger(value) ? String(value) : '') : String(value ?? '');
    if (!POSITIVE_INT.test(raw)) return 0;
    const n = Number(raw);
    return Number.isSafeInteger(n) && n > 1 ? n : 0;
}

/** Strict plain-HTTP loopback check on a URL-normalized canonical hostname: localhost, ::1/[::1], or canonical IPv4
 *  127.0.0.0/8. Does not widen plain http:// admission to localhost., *.localhost, or IPv4-mapped IPv6. */
export function isLoopbackHostname(hostname) {
    const host = String(hostname || '').toLowerCase();
    return host === 'localhost' || host === '::1' || host === '[::1]' || IPV4_LOOPBACK.test(host);
}

function canonicalUrlHostname(hostname) {
    const raw = String(hostname || '');
    if (!raw || /[\s/?#@\\]/.test(raw)) return '';
    const isBracketed = raw.startsWith('[') && raw.endsWith(']');
    const looksBareV6 = !isBracketed && raw.includes(':');
    if (looksBareV6 && (raw.match(/:/g) || []).length < 2) return '';
    const authority = looksBareV6 ? `[${raw}]` : raw;
    try {
        const parsed = new URL(`http://${authority}/`);
        if (parsed.port || parsed.username || parsed.password) return '';
        return parsed.hostname.toLowerCase();
    } catch {
        return '';
    }
}

/** Host-local navigation locality check consistent with ordinary URL semantics: canonical loopback plus localhost.,
 *  *.localhost, *.localhost., numerical IPv4/IPv6 loopback forms, and IPv4-mapped ::ffff:127.0.0.0/104. */
export function isHostLocalHostname(hostname) {
    const canonical = canonicalUrlHostname(hostname);
    if (!canonical) return false;
    if (isLoopbackHostname(canonical) || IPV6_MAPPED_LOOPBACK.test(canonical)) {
        return true;
    }
    const dns = canonical.endsWith('.') ? canonical.slice(0, -1) : canonical;
    if (!dns || dns.endsWith('.')) return false;
    if (dns === 'localhost') return true;
    if (!dns.endsWith('.localhost')) return false;
    const labels = dns.split('.');
    return labels.length >= 2 && labels.every((label) => label.length > 0);
}

/** True when a URL origin points at the host computer's loopback (only meaningful on the host computer itself). */
export function isLoopbackOrigin(origin) {
    try { return isHostLocalHostname(new URL(String(origin || '')).hostname); } catch { return false; }
}

/** Validate a bare host-configured server origin; loopback origins require an established native same-host desktop shell
 *  (never `window.location.hostname`, UA, or a pending/unproven bridge). */
export function checkOriginReachabilityOnClient(origin, { sameHostNativeApp = false } = {}) {
    const checked = normalizeServerUiUrl(origin);
    if (!checked.ok) {
        return { reachable: false, reason: 'invalid', error: checked.error, loopback: false, origin: '', host: '' };
    }
    const loopback = isLoopbackOrigin(checked.origin);
    if (loopback && sameHostNativeApp !== true) {
        return {
            reachable: false,
            reason: 'native_shell_required',
            error: '',
            loopback: true,
            origin: checked.origin,
            host: checked.host,
        };
    }
    return { reachable: true, reason: '', error: '', loopback, origin: checked.origin, host: checked.host };
}

/** Project configured SSH engines from `/api/state` `computers` into named server destinations for this client. */
export function projectEngineDestinations(computers, { sameHostNativeApp = false } = {}) {
    const engines = Array.isArray(computers?.engines) ? computers.engines : [];
    const thisComputer = String(computers?.this_computer || '').trim();
    const out = [];
    const seenNames = new Set();
    for (const engine of engines) {
        const name = String(engine?.name || '').trim();
        if (!name || seenNames.has(name)) continue;
        seenNames.add(name);
        const label = cleanLabel(engine.label || name) || name;
        const rawOrigin = typeof engine.ui_origin === 'string' ? engine.ui_origin.trim() : '';
        const binding = typeof engine.ui_binding === 'string' ? engine.ui_binding.trim() : '';
        const checked = rawOrigin ? checkOriginReachabilityOnClient(rawOrigin, { sameHostNativeApp }) : null;
        const linked = Boolean(checked && checked.reason !== 'invalid' && checked.origin);
        out.push({
            key: `engine|${name}`,
            source: 'engine',
            engineName: name,
            label,
            enabled: engine.enabled !== false,
            trusted: engine.trusted === true,
            linked,
            origin: linked ? checked.origin : '',
            host: linked ? checked.host : '',
            binding: linked ? binding : '',
            url: linked ? `${checked.origin}/` : '',
            loopback: Boolean(linked && checked.loopback),
            reachable: Boolean(linked && checked.reachable),
            unreachableReason: linked && !checked.reachable ? checked.reason : '',
            thisComputer,
        });
    }
    return out;
}

const cleanLabel = (value) => String(value ?? '').replace(/\s+/g, ' ').trim().slice(0, MAX_LABEL_LENGTH);

function checkOriginPolicy(parsed) {
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        return 'Only https:// or loopback http:// server addresses are allowed.';
    }
    if (parsed.username || parsed.password) {
        return 'Do not put credentials in the server address. Sign in on the server page instead.';
    }
    if (!parsed.hostname) return 'Enter a server address with a valid host.';
    if (parsed.protocol === 'http:' && !isLoopbackHostname(parsed.hostname)) {
        return 'Plain http:// is only allowed for a loopback SSH tunnel (localhost, 127.0.0.1, or [::1]). Use https:// for remote hosts.';
    }
    return '';
}

/** Validate a bare private server UI origin: trusted HTTPS or actual loopback HTTP, root path only, no query/hash/creds. */
export function normalizeServerUiUrl(raw) {
    const text = String(raw ?? '').trim();
    if (!text) return { ok: false, error: 'Enter a server address or copied project link.' };
    let parsed;
    try { parsed = new URL(text); } catch {
        return { ok: false, error: 'Enter a full https:// or loopback http:// address.' };
    }
    const policyError = checkOriginPolicy(parsed);
    if (policyError) return { ok: false, error: policyError };
    if (parsed.pathname && parsed.pathname !== '/') {
        return { ok: false, error: 'Enter the server root address without a path (or paste a copied project link).' };
    }
    if (parsed.search || parsed.hash) {
        return { ok: false, error: 'A bare server address must not include a query string or fragment.' };
    }
    return { ok: true, origin: parsed.origin, host: parsed.host };
}

/** Versioned server-addressable URL for starting native New project on that server (404 on older builtin servers). */
export function buildServerNewProjectUrl(origin) {
    const checked = normalizeServerUiUrl(origin);
    if (!checked.ok) throw new Error(checked.error);
    const url = new URL(`${checked.origin}${PROJECT_ENTRY_PATH}`);
    url.searchParams.set(BOOT_PARAM_NEW_PROJECT, '1');
    return url.toString();
}

/** Versioned exact read-only permalink bound to { origin, projectId, roomId, scope } (404 on older builtin servers). */
export function buildProjectPermalink({ origin, projectId, roomId, scope }) {
    const checked = normalizeServerUiUrl(origin);
    if (!checked.ok) throw new Error(checked.error);
    if (!isValidExplicitProjectId(projectId)) throw new Error('Invalid project id.');
    const room = parseProjectRoomId(roomId);
    if (!room) throw new Error('Invalid project room id.');
    const proven = provenScope(scope);
    if (!proven) throw new Error('Server data-profile scope is not proven.');
    const url = new URL(`${checked.origin}${PROJECT_ENTRY_PATH}`);
    url.searchParams.set(BOOT_PARAM_PROJECT, projectId);
    url.searchParams.set(BOOT_PARAM_ROOM, String(room));
    url.searchParams.set(BOOT_PARAM_SCOPE, proven);
    return url.toString();
}

/** Parse project boot parameters from a page URL; returns null when absent, or a strict typed intent / invalid object. */
export function parseProjectBootIntent(href) {
    let url;
    try { url = new URL(String(href || '')); } catch { return null; }
    const params = url.searchParams;
    const present = BOOT_PARAMS.filter((key) => params.has(key));
    if (!present.length) return null;

    if (present.some((key) => params.getAll(key).length > 1)) {
        return { kind: 'invalid', reason: 'duplicate_params', message: 'This project link is malformed (duplicate parameters). Nothing was opened.' };
    }
    const hasNew = params.has(BOOT_PARAM_NEW_PROJECT);
    const hasProjectAny = params.has(BOOT_PARAM_PROJECT) || params.has(BOOT_PARAM_ROOM) || params.has(BOOT_PARAM_SCOPE);
    if (hasNew && hasProjectAny) {
        return { kind: 'invalid', reason: 'conflicting_intent', message: 'This link mixes new-project and open-project parameters. Nothing was opened.' };
    }
    if (hasNew) {
        if (params.get(BOOT_PARAM_NEW_PROJECT) !== '1') {
            return { kind: 'invalid', reason: 'invalid_new_project', message: 'This new-project link is malformed. Nothing was opened.' };
        }
        return { kind: 'new_project' };
    }

    const projectId = params.get(BOOT_PARAM_PROJECT) || '';
    const roomRaw = params.get(BOOT_PARAM_ROOM) || '';
    const scopeRaw = params.get(BOOT_PARAM_SCOPE) || '';
    if (!projectId || !roomRaw || !scopeRaw) {
        return {
            kind: 'invalid',
            reason: 'incomplete_identity',
            message: 'This project link is missing its server profile, project id, or room id. Nothing was opened.',
        };
    }
    if (!isValidExplicitProjectId(projectId)) {
        return { kind: 'invalid', reason: 'invalid_project_id', message: 'This project link has an invalid project id. Nothing was opened.' };
    }
    const roomId = parseProjectRoomId(roomRaw);
    if (!roomId) {
        return { kind: 'invalid', reason: 'invalid_room_id', message: 'This project link has an invalid room id. Nothing was opened.' };
    }
    const scope = provenScope(scopeRaw);
    if (!scope) {
        return { kind: 'invalid', reason: 'invalid_scope', message: 'This project link has an invalid server data-profile identity. Nothing was opened.' };
    }
    return { kind: 'project', projectId, roomId, scope };
}

/** Recognize either a bare private server UI origin OR a canonical versioned server Project permalink. */
export function parseDestinationInput(raw) {
    const text = String(raw ?? '').trim();
    if (!text) return { ok: false, error: 'Enter a server address or copied project link.' };
    let parsed;
    try { parsed = new URL(text); } catch {
        return { ok: false, error: 'Enter a full https:// or loopback http:// address, or paste a copied project link.' };
    }
    const policyError = checkOriginPolicy(parsed);
    if (policyError) return { ok: false, error: policyError };

    if (parsed.pathname === PROJECT_ENTRY_PATH) {
        if (parsed.hash) return { ok: false, error: 'A project link must not include a fragment.' };
        const intent = parseProjectBootIntent(parsed.toString());
        if (!intent || intent.kind !== 'project') {
            return { ok: false, error: intent?.message || 'Paste a full link from Copy project link on that server.' };
        }
        const url = buildProjectPermalink({
            origin: parsed.origin,
            projectId: intent.projectId,
            roomId: intent.roomId,
            scope: intent.scope,
        });
        return {
            ok: true,
            kind: 'project',
            key: `project|${parsed.origin}|${intent.scope}|${intent.projectId}|${intent.roomId}`,
            origin: parsed.origin,
            host: parsed.host,
            projectId: intent.projectId,
            roomId: intent.roomId,
            scope: intent.scope,
            url,
        };
    }

    if (parsed.pathname && parsed.pathname !== '/') {
        return { ok: false, error: 'Enter the server root address without a path, or paste a link from Copy project link.' };
    }
    if (parsed.search || parsed.hash) {
        return { ok: false, error: 'A bare server address must not include a query string or fragment. Use Copy project link for a project permalink.' };
    }
    return {
        ok: true,
        kind: 'server',
        key: `server|${parsed.origin}`,
        origin: parsed.origin,
        host: parsed.host,
        url: `${parsed.origin}/`,
    };
}

/** Clear one-shot boot params (or reset a retained entry URL back to '/' when leaving a reopened Project). */
export function clearProjectBootParams(win = globalThis.window, { resetEntryPath = false } = {}) {
    try {
        const url = new URL(win.location.href);
        let changed = false;
        for (const key of BOOT_PARAMS) {
            if (url.searchParams.has(key)) {
                url.searchParams.delete(key);
                changed = true;
            }
        }
        if (resetEntryPath && url.pathname === PROJECT_ENTRY_PATH) {
            url.pathname = '/';
            changed = true;
        }
        if (changed) win.history?.replaceState?.(win.history.state, '', url.toString());
        return changed;
    } catch {
        return false;
    }
}

/** Retain the versioned permalink in the browser address bar while a verified server Project is open, preserving unrelated query context. */
export function retainProjectPermalinkAddress(intent, win = globalThis.window) {
    try {
        const url = new URL(win.location.href);
        url.pathname = PROJECT_ENTRY_PATH;
        url.searchParams.delete(BOOT_PARAM_NEW_PROJECT);
        url.searchParams.set(BOOT_PARAM_PROJECT, intent.projectId);
        url.searchParams.set(BOOT_PARAM_ROOM, String(intent.roomId));
        url.searchParams.set(BOOT_PARAM_SCOPE, intent.scope);
        const target = `${url.pathname}${url.search}`;
        const current = `${win.location.pathname}${win.location.search}${win.location.hash || ''}`;
        if (current !== target) win.history?.replaceState?.(win.history.state, '', target);
        return true;
    } catch {
        return false;
    }
}

export function hasProjectBootIntent(win = globalThis.window) {
    return parseProjectBootIntent(win?.location?.href) !== null;
}

/** Build the validated native root ('/?...') handoff path for a boot intent, preserving observer mode when active. */
export function buildRootEntryPath(intent, { observer = '' } = {}) {
    const url = new URL('https://local.invalid/');
    if (intent?.kind === 'new_project') {
        url.searchParams.set(BOOT_PARAM_NEW_PROJECT, '1');
    } else if (intent?.kind === 'project') {
        url.searchParams.set(BOOT_PARAM_PROJECT, intent.projectId);
        url.searchParams.set(BOOT_PARAM_ROOM, String(intent.roomId));
        url.searchParams.set(BOOT_PARAM_SCOPE, intent.scope);
    }
    if (observer === '1' || observer === '0') url.searchParams.set('observer', observer);
    return `${url.pathname}${url.search}`;
}

// ---- Device-local persistence: one combined list, truthful errors, never silently overwriting unreadable data ----

function getStorage(storage) {
    if (storage !== undefined) return storage;
    try { return globalThis.localStorage || null; } catch { return null; }
}

function sanitizeStoredEntry(row) {
    if (!row || typeof row !== 'object') return null;
    if (row.kind === 'server') {
        const checked = normalizeServerUiUrl(row.origin);
        if (!checked.ok) return null;
        return {
            kind: 'server',
            key: `server|${checked.origin}`,
            origin: checked.origin,
            host: checked.host,
            label: cleanLabel(row.label),
            savedAt: Number.isFinite(Number(row.savedAt)) ? Number(row.savedAt) : 0,
        };
    }
    if (row.kind === 'project') {
        const checked = normalizeServerUiUrl(row.origin);
        const projectId = String(row.projectId || '');
        const roomId = parseProjectRoomId(row.roomId);
        const scope = provenScope(row.scope);
        if (!checked.ok || !isValidExplicitProjectId(projectId) || !roomId || !scope) return null;
        return {
            kind: 'project',
            key: `project|${checked.origin}|${scope}|${projectId}|${roomId}`,
            origin: checked.origin,
            host: checked.host,
            projectId,
            roomId,
            scope,
            label: cleanLabel(row.label),
            savedAt: Number.isFinite(Number(row.savedAt)) ? Number(row.savedAt) : 0,
        };
    }
    return null;
}

/** Read saved destinations without ever modifying or evicting storage on read. */
export function loadSavedDestinations(storage) {
    const store = getStorage(storage);
    if (!store) return { ok: false, entries: [], unreadable: false, error: 'Browser storage is unavailable on this device.' };
    let raw;
    try { raw = store.getItem(SERVER_PROJECTS_STORAGE_KEY); } catch {
        return { ok: false, entries: [], unreadable: false, error: 'Could not read browser storage on this device.' };
    }
    if (!raw) return { ok: true, entries: [], unreadable: false, error: '' };
    let parsed;
    try { parsed = JSON.parse(raw); } catch {
        return { ok: false, entries: [], unreadable: true, error: 'Saved server entries in browser storage could not be read; nothing was overwritten.' };
    }
    if (!parsed || typeof parsed !== 'object' || parsed.v !== SERVER_PROJECTS_SCHEMA_VERSION || !Array.isArray(parsed.destinations)) {
        return { ok: false, entries: [], unreadable: true, error: 'Saved server entries use an unrecognized format; nothing was overwritten.' };
    }
    const entries = [];
    const seen = new Set();
    for (const row of parsed.destinations) {
        const clean = sanitizeStoredEntry(row);
        if (clean && !seen.has(clean.key)) {
            seen.add(clean.key);
            entries.push(clean);
        }
    }
    return { ok: true, entries, unreadable: false, error: '' };
}

function writeDestinations(entries, storage) {
    const store = getStorage(storage);
    if (!store) return { ok: false, error: 'Browser storage is unavailable on this device.' };
    try {
        store.setItem(SERVER_PROJECTS_STORAGE_KEY, JSON.stringify({
            v: SERVER_PROJECTS_SCHEMA_VERSION,
            destinations: entries,
        }));
        return { ok: true, error: '' };
    } catch {
        return { ok: false, error: 'Could not save to browser storage on this device.' };
    }
}

function notifyDestinationsChanged(win = globalThis.window) {
    try {
        if (typeof win?.dispatchEvent === 'function' && typeof win?.CustomEvent === 'function') {
            win.dispatchEvent(new win.CustomEvent(SERVER_DESTINATIONS_CHANGED_EVENT));
        } else if (typeof win?.dispatchEvent === 'function' && typeof globalThis.CustomEvent === 'function') {
            win.dispatchEvent(new globalThis.CustomEvent(SERVER_DESTINATIONS_CHANGED_EVENT));
        }
    } catch { /* non-browser test harness */ }
}

export function saveDestination({ input, label = '' }, { storage, now = () => Date.now(), win } = {}) {
    const parsed = parseDestinationInput(input);
    if (!parsed.ok) return { ok: false, error: parsed.error };
    const current = loadSavedDestinations(storage);
    if (!current.ok) return { ok: false, error: current.error, parsed };
    const existing = current.entries.find((item) => item.key === parsed.key);
    if (!existing && current.entries.length >= MAX_SAVED_DESTINATIONS) {
        return {
            ok: false,
            formatted: true,
            error: fmt('You already have {n} saved destinations. Remove one before saving another.', { n: MAX_SAVED_DESTINATIONS }),
            entries: current.entries,
        };
    }
    const entry = parsed.kind === 'project'
        ? {
            kind: 'project',
            key: parsed.key,
            origin: parsed.origin,
            host: parsed.host,
            projectId: parsed.projectId,
            roomId: parsed.roomId,
            scope: parsed.scope,
            label: cleanLabel(label) || existing?.label || '',
            savedAt: now(),
        }
        : {
            kind: 'server',
            key: parsed.key,
            origin: parsed.origin,
            host: parsed.host,
            label: cleanLabel(label) || existing?.label || '',
            savedAt: now(),
        };
    const next = [entry, ...current.entries.filter((item) => item.key !== entry.key)];
    const saved = writeDestinations(next, storage);
    if (!saved.ok) return { ok: false, error: saved.error, entries: current.entries, entry };
    if (storage === undefined || win !== undefined) notifyDestinationsChanged(win);
    return { ok: true, error: '', entries: next, entry };
}

export function removeDestination(key, { storage, win } = {}) {
    const current = loadSavedDestinations(storage);
    if (!current.ok) return { ok: false, error: current.error, entries: current.entries };
    const next = current.entries.filter((item) => item.key !== key);
    const saved = writeDestinations(next, storage);
    if (!saved.ok) return { ok: false, error: saved.error, entries: current.entries };
    if (storage === undefined || win !== undefined) notifyDestinationsChanged(win);
    return { ok: true, error: '', entries: next };
}

// ---- Exact read-only destination verification and permalink copy ----

/**
 * Verify an exact read-only project permalink against a fresh GET /api/projects?id=… response.
 * Requires an affirmative fresh answer.profile_scope === intent.scope; never uses document scope alone when
 * answer.profile_scope is missing/invalid, and rejects mismatched document or WebSocket profile evidence.
 */
const fail = (reason, message, retryable = false, messageKey = '', messageParams = null) => ({
    ok: false,
    reason,
    message,
    messageKey: messageKey || (messageParams ? '' : message),
    messageParams: messageParams || null,
    retryable,
});
const failFmt = (reason, template, params, retryable = false) =>
    fail(reason, fmt(template, params), retryable, template, params);

export async function resolveProjectPermalink(intent, {
    apiClient,
    doc = globalThis.document,
    socketScope = '',
    foreignProfile = false,
    isCurrent = () => true,
    forgetPreviews = forgetProjectPreviews,
} = {}) {
    if (!intent || intent.kind !== 'project') return fail('invalid_intent', 'This project link is malformed.');
    const { projectId, roomId, scope } = intent;
    const docScope = documentScope(doc);
    const liveSocketScope = provenScope(socketScope);
    if (foreignProfile || (docScope && docScope !== scope) || (liveSocketScope && liveSocketScope !== scope)) {
        return fail('profile_mismatch', 'This project link belongs to a different server data profile. Nothing was opened.');
    }

    let answer = null;
    try { answer = await apiClient.projectById(projectId); } catch (err) {
        if (err?.status === 401) throw err;
        return failFmt('network_error', 'Could not verify project “{name}”: {error}', {
            name: projectId, error: err?.body?.error || err?.message || 'unknown error',
        }, true);
    }
    if (!isCurrent()) return fail('superseded', '');

    const answerScope = provenScope(answer?.profile_scope);
    if (!answerScope) {
        return fail('unproven_scope', 'This server did not confirm its data profile in the project lookup, so the link could not be verified. Open the project from the sidebar instead.', true);
    }
    if (answerScope !== scope) {
        return fail('profile_mismatch', 'This project link belongs to a different server data profile (recreated or another server). Nothing was opened.');
    }
    if ((docScope && docScope !== answerScope) || (liveSocketScope && liveSocketScope !== answerScope)) {
        return fail('profile_conflict', 'This page’s server data profile does not match the live project lookup. Reload and try again.', true);
    }

    const rows = answer?.projects;
    const row = Array.isArray(rows) && rows.length === 1 && rows[0]?.id === projectId ? rows[0] : null;
    if (Array.isArray(rows) && (!rows.length || row?.lifecycle === 'deleting')) forgetPreviews([projectId], answerScope);
    if (Array.isArray(rows) && rows.length === 0) return failFmt('not_found', 'Project “{name}” was not found on this server.', { name: projectId }, true);
    if (!row) return failFmt('unreadable', 'Could not verify “{name}”: the server response could not be read.', { name: projectId }, true);
    const displayName = row.name || row.id;
    if (row.lifecycle === 'deleting') return failFmt('deleting', '“{name}” is being deleted on this server.', { name: displayName });
    if (row.lifecycle !== 'active') return failFmt('inactive', '“{name}” is no longer active on this server.', { name: displayName });
    if (!(Number.isSafeInteger(row.chat_id) && row.chat_id > 1) || row.chat_id !== roomId) {
        return failFmt('room_mismatch', 'This project link does not match the current room for “{name}”. Nothing was opened.', { name: displayName });
    }
    return { ok: true, project: row, scope: answerScope };
}

/** Re-check a saved room and retry only its read when the owner asks. Never submit a task. */
export async function readProjectForEntry(intent, { apiClient, ws, isCurrent, signal = null, win = window, doc = document }) {
    // On a failed lookup stay at the versioned address until the owner chooses Retry or the server home.
    while (isCurrent() && !signal?.aborted) {
        const result = intent.kind === 'invalid' ? fail(intent.reason, intent.message) :
            await resolveProjectPermalink(intent, { apiClient, doc, isCurrent,
                socketScope: ws.servingProfileScope?.(), foreignProfile: ws.foreignProfile?.() });
        if (!isCurrent() || signal?.aborted || result.reason === 'superseded') return null;
        if (result.ok) return result.project;
        if (intent.kind === 'project') retainProjectPermalinkAddress(intent, win);
        const retry = await openConfirmDialog({
            title: intent.kind === 'invalid' ? 'Project link could not be used' : 'Project could not be opened',
            body: result.messageKey || result.message,
            bodyParams: result.messageParams || null,
            signal,
            ...(result.retryable ? { confirmLabel: 'Try again', cancelLabel: 'Open server home' } :
                { confirmLabel: 'Open server home', alert: true }),
        });
        if (!result.retryable || retry !== true) {
            if (isCurrent() && !signal?.aborted) clearProjectBootParams(win, { resetEntryPath: true });
            return null;
        }
    }
    return null;
}

/** Create a copyable address, not access to the Project. */
export async function copyProjectPermalink(project, {
    apiClient,
    win = globalThis.window,
    doc = globalThis.document,
    toast = showToast,
    copy = copyTextToClipboard,
    scope: providedScope = '',
    foreignProfile = false,
} = {}) {
    if (foreignProfile) {
        toast('Could not copy project link: this page belongs to an older server data profile. Reload first.', 'warn');
        return { ok: false, reason: 'foreign_profile' };
    }
    const projectId = String(project?.id || '');
    if (!isValidExplicitProjectId(projectId)) {
        toast('Could not copy project link: invalid project id.', 'error');
        return { ok: false, reason: 'invalid_project_id' };
    }
    const originCheck = normalizeServerUiUrl(win?.location?.origin || '');
    if (!originCheck.ok) {
        toast(fmt('Could not copy project link: {error}', { error: tx(originCheck.error) }), 'error');
        return { ok: false, reason: 'invalid_origin' };
    }

    let roomId = parseProjectRoomId(project?.chat_id);
    let scope = provenScope(providedScope) || documentScope(doc);
    if ((!roomId || !scope) && apiClient?.projectById) {
        let answer;
        try { answer = await apiClient.projectById(projectId); } catch (err) {
            toast(fmt('Could not copy project link: {error}', { error: err?.body?.error || err?.message || 'unknown error' }), 'error');
            return { ok: false, reason: 'lookup_failed' };
        }
        const rows = answer?.projects;
        const row = Array.isArray(rows) && rows.length === 1 && rows[0]?.id === projectId ? rows[0] : null;
        if (!row || row.lifecycle !== 'active') {
            toast(fmt('Could not copy project link: “{name}” is not active.', { name: project?.name || projectId }), 'warn');
            return { ok: false, reason: 'not_active' };
        }
        const answerScope = provenScope(answer?.profile_scope);
        if (scope && answerScope && scope !== answerScope) {
            toast('Could not copy project link: this server’s data profile changed.', 'warn');
            return { ok: false, reason: 'scope_conflict' };
        }
        scope = answerScope || '';
        roomId = parseProjectRoomId(row.chat_id);
    }

    if (!scope) {
        toast('Could not copy project link: this server did not confirm its data profile.', 'warn');
        return { ok: false, reason: 'unproven_scope' };
    }
    if (!roomId) {
        toast('Could not copy project link: project room id is unavailable.', 'warn');
        return { ok: false, reason: 'invalid_room_id' };
    }

    const url = buildProjectPermalink({ origin: originCheck.origin, projectId, roomId, scope });
    try {
        await copy(url, { win, doc });
    } catch (err) {
        toast(fmt('Could not copy project link: {error}', { error: err?.message || err }), 'error');
        return { ok: false, reason: 'clipboard_failed', url };
    }
    toast('Project link copied — paste it in New project › Another server or bookmark it.', 'ok');
    return { ok: true, url };
}

/** Classify desktop in-app server view support vs readiness using desktop_shell.js; pending/unknown/unavailable is never 'unsupported'. */
export async function readInAppServerViewState({ win = globalThis.window, api, ready = false } = {}) {
    const detectedApi = shellBridgeApi(win);
    const bridgeApi = api !== undefined ? api : detectedApi;
    const probeWin = api !== undefined && api !== null && api !== detectedApi
        ? { pywebview: { api } }
        : win;
    const read = await readShellInfo({ win: probeWin, ready });
    const cap = shellCapability(read, 'in_app_server_view');

    if (cap.state === 'none') return { state: 'none', ready: false, error: '' };
    if (cap.state === 'pending') {
        return {
            state: 'pending',
            ready: false,
            reason: 'bridge_pending',
            error: 'The desktop app is still starting up. Try again in a moment.',
        };
    }

    const interpret = (value) => {
        if (value === true) return { state: 'supported', ready: true, error: '' };
        if (value === false) return { state: 'unsupported', ready: false, error: '' };
        if (value && typeof value === 'object' && typeof value.supported === 'boolean') {
            if (!value.supported) return { state: 'unsupported', ready: false, error: '' };
            if (value.ready === false) {
                return {
                    state: 'unavailable',
                    ready: false,
                    reason: String(value.reason || 'not_ready'),
                    error: 'The macOS in-app server view is temporarily unavailable. Try again in a moment.',
                };
            }
            return { state: 'supported', ready: true, error: '' };
        }
        return null;
    };

    if (cap.state === 'unsupported') return { state: 'unsupported', ready: false, error: '' };
    if (cap.state === 'supported') {
        if (typeof bridgeApi?.open_server_view !== 'function') {
            return {
                state: 'unknown',
                ready: false,
                reason: 'bridge_error',
                error: 'Could not reach the macOS in-app server view.',
            };
        }
        const parsed = interpret(cap.value);
        if (parsed) return parsed;
    }

    // Injected bridge without open_server_view: deliberate older-launcher external path.
    if (typeof bridgeApi?.open_server_view !== 'function') {
        return { state: 'unsupported', ready: false, error: '' };
    }

    // Current launcher exposes open_server_view, but shell_info failed or omitted the field: probe server_view_status.
    if (typeof bridgeApi.server_view_status === 'function') {
        try {
            const parsed = interpret(await bridgeApi.server_view_status());
            if (parsed) return parsed;
        } catch { /* unknown */ }
    }
    return {
        state: 'unknown',
        ready: false,
        reason: 'capability_unknown',
        error: 'Could not verify whether the macOS in-app server view is ready.',
    };
}

/** True only when the running desktop shell reports the isolated macOS in-app remote WKWebView ready. */
export async function detectInAppServerView({ win = globalThis.window, api, ready = false } = {}) {
    return (await readInAppServerViewState({ win, api, ready })).state === 'supported';
}

export async function openServerDestination(url, {
    win = globalThis.window,
    doc = globalThis.document,
    from = null,
    label = '',
    toast = modalNotice(from),
    openExternal = openExternalViaHostBridge,
    api,
    inApp = null,
    ready = false,
    requireInApp = false,
} = {}) {
    const nativeRequiredError = {
        ok: false,
        inApp: true,
        native: false,
        reason: 'native_shell_required',
        error: 'This local tunnel address can only open inside the Ouroboros desktop app on the host computer.',
    };
    const bridgeApi = api !== undefined ? api : shellBridgeApi(win);
    const externalOpts = { win, doc, from, toast, ...(api !== undefined ? { api } : {}) };
    if (inApp === false && requireInApp) return nativeRequiredError;
    if (inApp !== false) {
        const cap = inApp === true
            ? { state: 'supported', ready: true, error: '' }
            : await readInAppServerViewState({ win, api, ready });
        if (cap.state === 'pending') {
            return {
                ok: false,
                inApp: false,
                native: true,
                pending: true,
                reason: cap.reason || 'bridge_pending',
                error: cap.error || 'The desktop app is still starting up. Try again in a moment.',
            };
        }
        if (cap.state === 'unavailable') {
            return { ok: false, inApp: true, native: true, reason: cap.reason || 'unavailable', error: cap.error };
        }
        if (cap.state === 'supported' || cap.state === 'unknown') {
            if (typeof bridgeApi?.open_server_view !== 'function') {
                return {
                    ok: false,
                    inApp: true,
                    native: true,
                    reason: 'bridge_error',
                    error: 'Could not reach the macOS in-app server view.',
                };
            }
            let result;
            try {
                result = await bridgeApi.open_server_view(String(url || ''), String(label || ''));
            } catch (err) {
                return {
                    ok: false,
                    inApp: true,
                    native: true,
                    reason: 'bridge_error',
                    error: err?.message || 'Could not reach the macOS in-app server view.',
                };
            }
            if (result?.ok) return { ...result, ok: true, inApp: true, native: true };
            if (result?.unsupported === true) {
                return requireInApp ? { ...nativeRequiredError, native: true } : openExternal(url, externalOpts);
            }
            return {
                ok: false,
                inApp: true,
                native: true,
                reason: result?.reason || 'open_failed',
                error: result?.error || 'Could not open the server inside the app.',
            };
        }
        if (requireInApp) return nativeRequiredError;
    }
    return openExternal(url, externalOpts);
}

/** Preserve `observer=1` on a sign-in return URL when requested (shared by app.js and project_entry_page.js). */
export function buildSignInReturnHref(href, includeObserver = false) {
    if (!includeObserver) return href;
    try {
        const url = new URL(href);
        if (!url.searchParams.getAll('observer').includes('1')) url.searchParams.set('observer', '1');
        return url.toString();
    } catch {
        return href;
    }
}

/** True when the top-level `win` carries a desktop pywebview host object (even before its API is injected). */
export function hasDesktopShellObject(win = globalThis.window) {
    try { return Boolean(win?.pywebview); } catch { return false; }
}

/** True when a display label already equals the destination host (case-insensitive). */
export function sameHostText(name, host) {
    return Boolean(host) && String(name || '').trim().toLowerCase() === String(host).trim().toLowerCase();
}

/** Re-read `/api/state` `computers` on click and verify that a linked engine's origin, binding, and client reachability
 *  still match what was shown. Never opens on failure or drift. */
export async function verifyEngineDestinationFresh({
    engineName,
    expectedOrigin = '',
    expectedBinding = '',
    refreshComputers,
    sameHostNativeApp = false,
} = {}) {
    let fresh = null;
    try { fresh = await refreshComputers(); } catch { fresh = null; }
    if (!fresh || typeof fresh !== 'object') {
        return {
            ok: false,
            reason: 'refresh_failed',
            fresh: null,
            current: null,
            error: 'Could not verify this server’s current settings. Try again.',
        };
    }
    const current = projectEngineDestinations(fresh, { sameHostNativeApp })
        .find((entry) => entry.engineName === engineName) || null;
    const changed = !current || !current.linked || current.origin !== expectedOrigin || current.binding !== expectedBinding;
    if (changed) {
        return {
            ok: false,
            reason: current ? 'changed' : 'removed',
            fresh,
            current,
            error: 'This server’s configuration changed. Review it and reopen if needed.',
        };
    }
    if (!current.reachable) {
        return {
            ok: false,
            reason: 'unreachable',
            fresh,
            current,
            error: 'This local tunnel address can only open inside the Ouroboros desktop app on the host computer.',
        };
    }
    return { ok: true, reason: '', fresh, current, error: '' };
}
