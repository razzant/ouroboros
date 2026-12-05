/** Per-engine Ouroboros web-origin persistence and identity helpers for
 *  Settings › Claudexor engines (settings_engine_connections.js). */
import {
    DEFAULT_ENGINE_HOME,
    ENGINE_TRUST_KEY,
    ENGINE_WEB_ORIGINS_KEY,
    engineTrustMap,
    engineWebOriginsMap,
    engineWebTarget,
    savedEngineTrust,
} from './computers.js';
import { normalizeServerUiUrl } from './server_projects.js';
import { commitSetting, readSettings } from './settings_controls.js';
import { HAND_WRITTEN } from './settings_rows.js';
import { errorWords } from './ui_primitives.js';

export const ENGINE_CONNECTIONS_KEY = 'OUROBOROS_ENGINE_CONNECTIONS';
export const ENGINE_CHANGED_OUTCOME = Object.freeze({ state: 'changed_elsewhere', effect: 'now', withheld: '', message: '', code: '' });
export const trustRefusal = (code, message) => ({ state: 'refused', effect: 'now', withheld: '', code, message });

const WEB_ORIGIN_ROW = HAND_WRITTEN.find((row) => row.id === ENGINE_WEB_ORIGINS_KEY)
    || { id: ENGINE_WEB_ORIGINS_KEY, keys: [ENGINE_WEB_ORIGINS_KEY], page: 'engines', name: 'Ouroboros web address' };

function canonicalJson(value) {
    if (value === undefined) return 'undefined';
    if (value === null || typeof value !== 'object') return JSON.stringify(value);
    if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`).join(',')}}`;
}

/** Displayed recipient identity for an engine row: address, engine home, and proven trust pair. */
export function engineRecipientIdentity(settings, row) {
    if (!row?.name) return null;
    const trust = savedEngineTrust(settings, row);
    return {
        name: String(row.name),
        ssh_host: String(row.ssh_host || ''),
        engine_home: String(row.engine_home || DEFAULT_ENGINE_HOME),
        trusted: Boolean(trust),
        store: trust?.store || '',
        principal: trust?.principal || '',
    };
}

/** Exact saved web-origin basis for one engine when editing begins (null when the web-origins map is unreadable). */
export function engineWebOriginBasis(settings, name) {
    if (!name) return null;
    const map = engineWebOriginsMap(settings);
    if (!map) return null;
    const has = Object.hasOwn(map, name);
    return {
        name: String(name),
        present: has,
        raw: has ? canonicalJson(map[name]) : '',
    };
}

/** Save or clear one engine's optional Ouroboros server web UI origin after explicit Save/Clear, guarded by the
 *  edit-start engine identity and previous saved origin basis, plus CAS tokens on connections, trust, and web origins. */
export async function setEngineWebOrigin(name, rawOrigin, label = '', { read = readSettings, expectedIdentity = null,
    expectedOrigin = null, stillShown = () => true } = {}) {
    const trimmed = String(rawOrigin ?? '').trim();
    let origin = '';
    if (trimmed) {
        const checked = normalizeServerUiUrl(trimmed);
        if (!checked.ok) return trustRefusal('engine_web_origins_invalid', checked.error);
        origin = checked.origin;
    }
    if (!expectedIdentity || typeof expectedIdentity !== 'object' || expectedIdentity.name !== name) {
        return trustRefusal('engine_identity_unproven', 'The saved engine could not be confirmed before saving.');
    }
    if (!expectedOrigin || typeof expectedOrigin !== 'object' || expectedOrigin.name !== name
        || typeof expectedOrigin.present !== 'boolean' || typeof expectedOrigin.raw !== 'string') {
        return trustRefusal('engine_web_origin_unproven', 'The saved web address could not be confirmed before saving.');
    }
    let fresh;
    let rawRows;
    try {
        fresh = await read();
        rawRows = fresh?.[ENGINE_CONNECTIONS_KEY];
        if (typeof rawRows === 'string') rawRows = JSON.parse(rawRows);
    } catch (error) { return trustRefusal('settings_unread', errorWords(error).text); }
    if (!stillShown()) return ENGINE_CHANGED_OUTCOME;
    const tokens = fresh?._meta?.tokens;
    const keys = [ENGINE_CONNECTIONS_KEY, ENGINE_TRUST_KEY, ENGINE_WEB_ORIGINS_KEY];
    const trust = engineTrustMap(fresh);
    const map = engineWebOriginsMap(fresh);
    if (!Array.isArray(rawRows) || !trust || !map || !tokens || keys.some((key) => typeof tokens[key] !== 'string' || !tokens[key])) {
        return trustRefusal('settings_unread', 'The saved engine settings and tokens could not be read together. Try again.');
    }
    const row = rawRows.find((each) => each && typeof each === 'object' && !Array.isArray(each) && each.name === name);
    const target = engineWebTarget(fresh, row);
    if (!row || !target) return ENGINE_CHANGED_OUTCOME;
    const freshIdentity = engineRecipientIdentity(fresh, row);
    const freshOrigin = engineWebOriginBasis(fresh, name);
    if (JSON.stringify(freshIdentity) !== JSON.stringify(expectedIdentity)
        || JSON.stringify(freshOrigin) !== JSON.stringify(expectedOrigin)) return ENGINE_CHANGED_OUTCOME;
    const next = { ...map };
    if (!origin) delete next[name];
    else next[name] = { origin, target };
    return commitSetting({ ...WEB_ORIGIN_ROW, name: label || name }, JSON.stringify(next), {
        confirmed: true,
        ifUnchanged: {
            [ENGINE_CONNECTIONS_KEY]: tokens[ENGINE_CONNECTIONS_KEY],
            [ENGINE_TRUST_KEY]: tokens[ENGINE_TRUST_KEY],
            [ENGINE_WEB_ORIGINS_KEY]: tokens[ENGINE_WEB_ORIGINS_KEY],
        },
    });
}
