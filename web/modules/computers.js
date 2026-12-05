/** Where agent sessions run (docs/DESIGN.md "Claudexor engines"): Claudexor engines, This Mac's built-in one and each
 * saved server engine Ouroboros reaches over SSH (`/api/state` `computers`, remote_placement.state_view). One order
 * decides a new session's engine, said in one sentence wherever a level is chosen: a request in chat, then the
 * agent's own Engine, then Settings' default. A room keeps its model; no room or header switch moves sessions.
 *
 * - `computerMarkHtml`: an engine's glyph and name — the monitor for This Mac, the one server glyph for a server
 *   engine, never anywhere else.
 * - `agentComputerOptions`: an agent's own Engine field (OUROBOROS_SUBAGENT_COMPUTERS); a roster row itself never
 *   names an engine. */
import { apiClient } from './api_client.js';
import { controlIcon } from './page_icons.js';
import { escapeHtmlAttr as esc } from './utils.js';

export const LOCAL = 'local';
/** The built-in engine's name wherever an engine is named: "This computer" (the host's own name,
 *  `/api/state` `computers.this_computer`, stays the computer's, said where the computer itself is meant). */
export let THIS_COMPUTER = 'This computer';
export let MAC_NAME = 'this computer';
export function adoptThisComputer(name) {
    const text = String(name || '').trim();
    if (text) MAC_NAME = text;
}
/** `GET /api/engine-connections`' answer, after adopting the computer name it carries (Settings may draw before any
 *  room's state arrives). */
export const adoptListing = (answer) => { adoptThisComputer(answer?.this_computer); return answer; };
export const ORDER_SENTENCE = 'Who decides where it runs: a request in chat first, then the agent, then Settings.';
export const computersLead = () => 'An engine runs Claude Code, Codex, Cursor and subscription models with the sign-ins '
    + `of its own computer. Models paid by key (OpenRouter) use no engine: Ouroboros calls them from ${MAC_NAME}.`;
export const NEW_SESSIONS_KEY = 'OUROBOROS_NEW_SESSIONS_COMPUTER';
export const AGENT_COMPUTERS_KEY = 'OUROBOROS_SUBAGENT_COMPUTERS';
export const ENGINE_TRUST_KEY = 'OUROBOROS_ENGINE_TRUST';
export const ENGINE_WEB_ORIGINS_KEY = 'OUROBOROS_ENGINE_WEB_ORIGINS';
export const DEFAULT_ENGINE_HOME = '~/.claudexor/v3';

export const isLocal = (name) => !name || name === LOCAL;

/** `/api/state`'s `computers` with every field in its shape, or null while unread (never "this computer"). */
export function computersOf(state) {
    const raw = state?.computers;
    if (!raw || typeof raw !== 'object') return null;
    adoptThisComputer(raw.this_computer);
    return {
        this_computer: String(raw.this_computer || ''),
        new_sessions: String(raw.new_sessions || ''),
        agents: raw.agents && typeof raw.agents === 'object' ? raw.agents : {},
        engines: (Array.isArray(raw.engines) ? raw.engines : []).filter((entry) => entry?.name)
            .map((entry) => {
                const uiOrigin = typeof entry.ui_origin === 'string' ? entry.ui_origin.trim() : '';
                const uiBinding = typeof entry.ui_binding === 'string' ? entry.ui_binding.trim() : '';
                return {
                    name: String(entry.name),
                    label: String(entry.label || entry.name),
                    enabled: entry.enabled !== false,
                    trusted: entry.trusted === true,
                    ...(uiOrigin ? { ui_origin: uiOrigin } : {}),
                    ...(uiOrigin && uiBinding ? { ui_binding: uiBinding } : {}),
                };
            }),
        order: String(raw.order || ORDER_SENTENCE),
    };
}

const parsed = (value, empty) => {
    if (typeof value !== 'string') return value ?? empty;
    try { return JSON.parse(value.trim() || JSON.stringify(empty)); } catch { return empty; }
};

export function engineTrustMap(settings) {
    const value = parsed(settings?.[ENGINE_TRUST_KEY], null);
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
}

/** What the owner's trust is bound to: the store and SSH principal one check proved (`{store, principal}`), else null.
 *  A bare trusted flag, or a store saved without its principal (before principal binding), binds nothing. */
export function savedEngineTrust(settings, row) {
    const trust = engineTrustMap(settings);
    const pair = row?.trusted === true && trust && Object.hasOwn(trust, row.name) ? trust[row.name] : null;
    const [store, principal] = ['store', 'principal'].map((key) => (typeof pair?.[key] === 'string' ? pair[key].trim() : ''));
    return store && principal ? { store, principal } : null;
}

export function savedEngineStore(settings, row) {
    return savedEngineTrust(settings, row)?.store || '';
}

const validTrustPart = (value) => typeof value === 'string' && value.length > 0 && value.length <= 200
    && [...value].every((ch) => ch.charCodeAt(0) >= 33 && ch.charCodeAt(0) !== 127);
const validTargetPart = (value) => typeof value === 'string' && value.length > 0 && value === value.trim()
    && [...value].every((ch) => ch.charCodeAt(0) >= 32 && ch.charCodeAt(0) !== 127);

/** Exact stable target identity `{ ssh_host, engine_home, store, principal }` for one engine row. */
export function engineWebTarget(settings, row) {
    if (!row || typeof row !== 'object') return null;
    const sshHost = String(row.ssh_host || '').trim();
    if (!sshHost) return null;
    const engineHome = String(row.engine_home || DEFAULT_ENGINE_HOME).trim() || DEFAULT_ENGINE_HOME;
    const trust = savedEngineTrust(settings, row);
    return {
        ssh_host: sshHost,
        engine_home: engineHome,
        store: trust?.store || '',
        principal: trust?.principal || '',
    };
}

export const sameEngineWebTarget = (a, b) => Boolean(a && b
    && a.ssh_host === b.ssh_host && a.engine_home === b.engine_home
    && a.store === b.store && a.principal === b.principal);

function normalizeWebOriginTarget(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const keys = Object.keys(raw);
    if (keys.length !== 4 || keys.some((key) => !['ssh_host', 'engine_home', 'store', 'principal'].includes(key))) return null;
    const { ssh_host: sshHost, engine_home: engineHome, store, principal } = raw;
    if (!validTargetPart(sshHost) || !validTargetPart(engineHome)) return null;
    if (typeof store !== 'string' || typeof principal !== 'string') return null;
    if (store === '' && principal === '') return { ssh_host: sshHost, engine_home: engineHome, store: '', principal: '' };
    if (!validTrustPart(store) || !validTrustPart(principal)) return null;
    return { ssh_host: sshHost, engine_home: engineHome, store, principal };
}

/** Parsed `OUROBOROS_ENGINE_WEB_ORIGINS` object, `{}` when absent/empty, or `null` when malformed. */
export function engineWebOriginsMap(settings) {
    const raw = settings?.[ENGINE_WEB_ORIGINS_KEY];
    if (raw === undefined || raw === null || raw === '') return {};
    let value = raw;
    if (typeof value === 'string') {
        try { value = JSON.parse(value.trim() || '{}'); } catch { return null; }
    }
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
}

/** One engine's saved Ouroboros web UI origin; fails closed to `''` when unreadable or bound to another identity. */
export function savedEngineWebOrigin(settings, name, row = null) {
    const map = engineWebOriginsMap(settings);
    if (!map) return { origin: '', target: null, unreadable: true, mismatched: false };
    if (!name || !Object.hasOwn(map, name)) return { origin: '', target: null, unreadable: false, mismatched: false };
    const entry = map[name];
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
        return { origin: '', target: null, unreadable: true, mismatched: false };
    }
    if (Object.keys(entry).some((key) => key !== 'origin' && key !== 'target')) {
        return { origin: '', target: null, unreadable: true, mismatched: false };
    }
    const origin = typeof entry.origin === 'string' ? entry.origin.trim() : '';
    const target = normalizeWebOriginTarget(entry.target);
    if (!origin || !target) {
        return { origin: '', target: null, unreadable: true, mismatched: false };
    }
    const engineRow = row || savedRows(settings).find((each) => each.name === name) || null;
    const current = engineWebTarget(settings, engineRow);
    if (!current || !sameEngineWebTarget(target, current)) {
        return { origin: '', target, unreadable: false, mismatched: true };
    }
    return { origin, target, unreadable: false, mismatched: false };
}
/** The same shape from a settings document (Settings pages read no `/api/state`). */
export function computersFromSettings(settings = {}) {
    const rows = parsed(settings?.OUROBOROS_ENGINE_CONNECTIONS, []);
    return computersOf({ computers: { new_sessions: settings?.[NEW_SESSIONS_KEY],
        agents: parsed(settings?.[AGENT_COMPUTERS_KEY], {}),
        engines: (Array.isArray(rows) ? rows : []).filter((row) => row && typeof row === 'object')
            .map((row) => {
                const web = savedEngineWebOrigin(settings, row.name, row);
                return {
                    ...row,
                    trusted: Boolean(savedEngineStore(settings, row)),
                    ...(web.origin ? { ui_origin: web.origin } : {}),
                };
            }) } });
}

const savedRows = (settings) => { const rows = parsed(settings?.OUROBOROS_ENGINE_CONNECTIONS, []);
    return Array.isArray(rows) ? rows.filter((row) => row && typeof row === 'object') : []; };
export const engineOf = (computers, name) => (computers?.engines || []).find((entry) => entry.name === name) || null;
/** Connected: the owner trusted it with a session's context and it accepts new sessions. */
export const connected = (entry) => Boolean(entry?.trusted && entry.enabled);
export const computerLabel = (name, computers) => (isLocal(name) ? THIS_COMPUTER : engineOf(computers, name)?.label || name);

/** A computer's glyph and name: the monitor for this computer, the server glyph for a Claudexor-served one. */
export function computerMarkHtml(name, computers, { size = 14, className = 'computer-mark' } = {}) {
    return `<span class="${esc(className)}" data-computer="${esc(isLocal(name) ? LOCAL : name)}">`
        + `<span class="computer-mark-glyph" aria-hidden="true">${controlIcon(isLocal(name) ? 'monitor' : 'server', size)}</span>`
        + `<span class="computer-mark-name" data-i18n-skip>${esc(computerLabel(name, computers))}</span></span>`;
}

/** Every trusted computer accepting new sessions with its state, and a connected one's catalog (each model's value the
 *  stored route `claudexor@<engine>::<source>=<model>`) read through its open tunnel; one not connected is asked
 *  nothing. A status that could not be read keeps the saved rows of `settings`, said unread, never an empty list.
 *  Settings › Models and the composer's Model sheet read it.
 * @returns {Promise<Array<Object>>} */
export async function readRemoteEngines({ settings = null, api = apiClient } = {}) {
    const usable = (row) => row?.name && !row.removed && row.enabled !== false && row.trusted === true
        && !(row.observation?.state === 'connected' && row.observation.store && row.observation.store !== row.trusted_store);
    let connections;
    try {
        connections = adoptListing(await api.engineConnections())?.connections || [];
    } catch (error) {
        const message = String(error?.message || error);
        return savedRows(settings).filter((row) => usable(row) && savedEngineStore(settings, row))
            .map((row) => ({ name: row.name, label: row.label || row.name, state: 'unread', message }));
    }
    return Promise.all(connections.filter(usable).map(async (row) => {
        const base = { name: row.name, label: row.label || row.name, state: row.observation?.state || 'unknown' };
        if (base.state !== 'connected') return base;
        try {
            const catalog = await api.engineConnectionCatalog(row.name);
            return { ...base, state: catalog.state || base.state, sources: catalog.sources || [], harnesses: catalog.harnesses || [],
                accounts: catalog.accounts || [], accounts_state: catalog.accounts_state || 'unread',
                ...(catalog.accounts_code ? { accounts_code: catalog.accounts_code } : {}),
                ...(catalog.store_id && catalog.store_id === row.trusted_store ? { store_id: catalog.store_id } : {}) };
        } catch (error) {
            return { ...base, state: 'unread', message: String(error?.message || error) };  // never "connected, serving nothing"
        }
    }));
}

/** What Main does when the computer its model answers on is unreachable: its fallback routes from Settings
 *  (OUROBOROS_MODEL_FALLBACKS, a list or its comma-separated text), each by its model's own name, or a refusal. */
export function mainFallbackWords(where, fallbacks) {
    const list = (Array.isArray(fallbacks) ? fallbacks : String(fallbacks || '').split(',')).map((value) => String(value || '').trim()).filter(Boolean);
    const name = (value) => { const model = value.slice(value.lastIndexOf('=') + 1).replace(/^.*::/, ''); return model.slice(model.lastIndexOf('/') + 1) || value; };
    return list.length ? `If ${where} is unreachable, Main tries: ${list.map(name).join(', ')}.`
        : `If ${where} is unreachable, Main's next turn is refused (no fallback models set).`;
}

/** An agent's own Engine field: As in Settings (none of its own), This Mac, each saved engine; a saved name no engine
 *  has any more stays chosen and says so. */
export function agentComputerOptions(computers, saved = '') {
    const options = [{ value: '', label: `As in Settings · ${computerLabel(computers?.new_sessions, computers)}` },
        { value: LOCAL, label: THIS_COMPUTER },
        ...(computers?.engines || []).map((entry) => ({ value: entry.name,
            label: `${entry.label}${entry.trusted ? '' : ' · needs your trust'}${entry.enabled ? '' : ' · takes no new sessions'}` }))];
    if (saved && !options.some((option) => option.value === saved)) options.push({ value: saved, label: `${saved} · no longer saved` });
    return options;
}

/** A draft assignment: an explicit '' clears this choice even when a legacy roster still carries it. */
export function withAgentComputer(map, id, value) {
    return { ...(map && typeof map === 'object' ? map : {}), [id]: value };
}
