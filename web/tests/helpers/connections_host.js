// A host for the pages of connections (extensions_sheet.js, service_page.js) and those pages on a bookkeeping DOM: its reads
// answer from `facts`, its writes change them, and `did` keeps what the presses asked of it, in order. Everything is invented.
import { refreshStatus } from '../../modules/mcp_settings.js';
import { paintExtensions, sayExtensions } from '../../modules/service_facts.js';
import { forgetSettingRows, readSettings } from '../../modules/settings_controls.js';
import { readSkills } from '../../modules/settings_extension_forms.js';
import { settingsPageFor } from '../../modules/settings_pages.js';
import { SIGN_IN_STATUS_EVENT, readSignInStatus } from '../../modules/skill_sign_in.js';
import { NodeStub, orderedText } from '../dashboard_dom_fixture.js';
import { settle, world } from './settings_dom.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });

export const skill = (name, more = {}) => ({ name, title: name, enabled: true, type: 'extension', permissions: [], connects: [], mcp_servers: [], ...more });
export const server = (id, more = {}) => ({ id, name: id, enabled: true, transport: 'streamable_http', url: `https://${id}.example.test/mcp`, ...more });
export const listed = (id, tool_count = 3, more = {}) => ({ id, name: id, enabled: true, tool_count, listed_at: '2026-12-28T10:00:00Z', latest_attempt: { ok: true, error: '' }, ...more });
export const stopped = (id, more = {}) => listed(id, 11, { latest_attempt: { ok: false, error: 'connect timed out' }, ...more });
export const connector = (name, label, more = {}) => ({ connector: name, contribution_id: 'place', label, destination: `vendor:${label}`, connect_mode: 'any',
    readiness: { text: 'Connector on', tone: 'ok' }, facts: ['any_message', 'direct_message'], ...more });
export const place = (id, name, more = {}) => ({ place_id: id, connector: name, contribution_id: 'place', provider: name, label: `Chat ${id}`, state: 'active', revision: 1, wakes: ['mention'], ...more });
export const google = (name, accounts = [], more = {}) => ({ skill: name, service: 'google', label: 'Google', issuer: 'https://accounts.example.test', optional: true, admission: '',
    scopes: [], clients: [], accounts, ...more });
export const signedIn = (label) => ({ key: label, label, state: 'signed_in', verified: true });
export const refused = (label) => ({ key: label, label, state: 'sign_in_required', reason: 'refresh_rejected' });

/** `facts`: `skills`, `servers` (saved), `rows` (their status), `places`, `connectors`, `circles` (null: a host without them),
 *  `services` (sign-ins), the shell's `layers` and what skills.js lends (`lent`). `open(path)` mounts a page and shows it; the
 *  others that were opened stay under it. */
export async function connections(t, facts = {}) {
    forgetSettingRows();
    const open = new Map();
    t.after(() => { open.forEach((page) => page.handle.unmount()); sayExtensions(null); });  // before the world's own end takes the window away
    const { env } = world(t), did = [], opened = [];
    orderedText(t);  // words and elements in their order, as an engine keeps them
    env.document.createElement = (tag) => new NodeStub(tag);
    const host = { skills: [], servers: [], rows: [], places: [], connectors: [], circles: [], services: [], enabled: true, sdk: true, revision: 1, statusRevision: null, fail: new Set(), ...facts };
    const token = () => `list@${host.revision}`;
    const route = (url, read, write) => env.routes.set(url, async (_url, init = {}) => {
        if ((init.method || 'GET') !== 'GET') return write(JSON.parse(init.body || '{}'));
        return host.fail.has(url) ? response({ error: 'away' }, 503) : response(read());
    });
    route('/api/settings', () => ({ MCP_SERVERS: host.servers, _meta: { tokens: { MCP_SERVERS: token() }, effects: { MCP_SERVERS: 'now' } } }), (body) => {
        did.push(['servers', ...body.MCP_SERVERS.map((entry) => `${entry.id}:${entry.enabled}`)]);
        if (body.if_unchanged.MCP_SERVERS !== token()) return response({ code: 'settings_changed_elsewhere', error: 'MCP_SERVERS changed' }, 409);
        host.servers = body.MCP_SERVERS;
        host.rows = host.rows.map((row) => ({ ...row, enabled: body.MCP_SERVERS.find((entry) => entry.id === row.id)?.enabled === true }));
        host.revision += 1;
        return response({ ok: true, status: 'saved', changes: { MCP_SERVERS: { withheld: 'structure', token: token() } } });
    });
    route('/api/mcp/status', () => ({ enabled: host.enabled, sdk_available: host.sdk, server_list_token: host.statusRevision ?? token(), servers: host.rows }));
    route('/api/mcp/refresh', null, (body) => { did.push(['ask', body.server_id]); return host.answer(body); });
    route('/api/extensions', () => ({ skills: host.skills, live: { settings_sections: host.forms || [] } }));
    route('/api/skills/lifecycle-queue', () => ({ events: [], active: null }));
    route('/api/places', () => ({ places: host.places, connectors: host.connectors, circles: host.circles }));
    route('/api/sign-in/status', () => ({ ok: true, services: host.services, return_address: 'http://127.0.0.1/return' }));
    host.answer = (body) => {
        host.rows = host.rows.map((row) => (row.id === body.server_id ? { ...listed(row.id, row.tool_count, { name: row.name }), listed_at: '2026-12-28T12:00:00Z' } : row));
        return response({ ok: true, complete: true, published: true, server_id: body.server_id, tool_count: 11 });
    };
    for (const each of host.places) {
        route(`/api/places/${each.place_id}`, null, (body) => {
            const now = host.places.find((other) => other.place_id === each.place_id);
            did.push(['place', now.place_id, body.state, body.expected_revision]);
            if (body.expected_revision !== now.revision) return response({ ok: false, code: 'place_revision_conflict', error: 'changed', place: now }, 409);
            Object.assign(now, { state: body.state, revision: now.revision + 1 });
            return response({ ok: true, place: now });
        });
    }
    // What skills.js lends: the listing and the sign-ins as last read, here with no job and nothing that waits to be removed, and
    // its switch, which answers at once and refuses a skill that is not the one it was pressed on.
    const heard = { skills: null, signIn: null, installedFailed: false, signInFailed: false, needs: 0, working: 0, sources: null };
    const readSignIn = async (options) => {
        try { Object.assign(heard, { signIn: await readSignInStatus(options), signInFailed: false }); }
        catch (error) { Object.assign(heard, { signIn: heard.signIn && { ...heard.signIn, stale: true }, signInFailed: true }); paintExtensions(); throw error; }
        env.window.dispatchEvent(new CustomEvent(SIGN_IN_STATUS_EVENT, { detail: heard.signIn }));
        paintExtensions();
        return heard.signIn;
    };
    const read = async () => {
        await readSkills().then((data) => Object.assign(heard, { skills: data.skills, installedFailed: false }), () => { heard.installedFailed = true; });
        paintExtensions();
        return heard.installedFailed ? null : heard.skills;
    };
    const lent = { facts: () => heard, read, readSignIn, shown() { void read(); void readSignIn().catch(() => {}); },
        turn: async (name, on, { shown = '' } = {}) => {
            did.push(['skill', name, on]);
            const now = host.skills.find((row) => row.name === name);
            if (shown && now.content_hash !== shown) throw Object.assign(new Error('The skill changed since it was shown here. Here it is as it stands now.'), { moved: true });
            host.skills = host.skills.map((row) => (row.name === name ? { ...row, enabled: on } : row));
            return { ok: true, enabled: on };
        },
        act: (...args) => did.push(['act', args[0], args[1]]), showSkill: (name) => opened.push(['skill card', name]), browseFor: (words) => opened.push(['browse', words]),
        showSide: (side) => opened.push(['side', side]), ...facts.lent };
    sayExtensions(lent);
    let screen = '';
    const ctx = { readSettings, layers: host.layers, openSettings: (path, options = {}) => { opened.push(['page', path, options.opener]); return true; }, onScreen: (path) => screen === path,
        ownsRoute: (path) => screen === path, setLiteralTitle: (name) => { host.title = name; } };
    const shown = async (path, passive = false) => { screen = path; env.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path, passive } })); await settle(); };
    await refreshStatus();  // the status is one memory of the whole page: this test's own stands in it from the start
    return { env, host, did, opened, ctx, shown, settle, heard, paint: paintExtensions,
        async open(path) {
            const root = env.document.createElement('div');
            env.document.body.appendChild(root);
            open.set(path, { root, handle: settingsPageFor(path).mount(root, { path, ctx }) });
            await shown(path);
            const press = async (node) => { await root.fire('click', { target: node }); await settle(); };
            return { root, press, find: (selector) => root.querySelector(selector), all: (selector) => root.querySelectorAll(selector),
                close() { open.get(path).handle.unmount(); open.delete(path); },
                type: async (words) => { const field = root.querySelector('[data-connections-search]'); field.value = words; await field.fire('input'); await settle(); return field; } };
        } };
}

const words = (node) => (node ? node.textContent.replace(/\s+/g, ' ').trim() : '');
const switchWords = (node) => (node ? `${node.getAttribute('aria-checked') === 'true' ? 'on' : 'off'}${node.hasAttribute('disabled') ? ', locked' : node.getAttribute('aria-busy') ? '…' : ''}` : '');
/** One row as a person reads it: its name, its fact (`!` before the owner's move) and its button or its switch. */
export const rowWordsOf = (row) => [words(row.querySelector('.connection-name')), `${row.querySelector('[data-owner]') ? '!' : ''}${words(row.querySelector('.connection-fact'))}`,
    words(row.children.find((node) => node.tagName === 'button' && !node.classList.contains('connection-door'))) || switchWords(row.querySelector('[role="switch"]'))];
/** The sheet as a person reads it: each group's title with its rows. */
export const groupsOf = (page) => page.find('[data-connection-groups]').querySelectorAll('.section-group').map((group) => [words(group.querySelector('.section-group-title')),
    group.querySelectorAll('.connections-row').map(rowWordsOf)]);
export const linesOf = (page) => page.all('[data-connection-line]').map((line) => [words(line.querySelector('.connection-line-said')), words(line.querySelector('.connection-line-why')), words(line.querySelector('[data-line-act]'))]);
export { words };
