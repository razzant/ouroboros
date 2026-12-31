/**
 * One header list per HTTP/SSE server. A saved legacy auth_header/auth_token
 * pair is shown as an ordinary row; its provenance stays in this module's
 * transient row state, so an untouched row saves back to the legacy fields with
 * their own mask and an unrelated Save rewrites nothing. A legacy row whose name
 * or value is deliberately edited becomes a header-map entry and the legacy
 * fields are cleared. Draft arrays keep duplicate names until validation.
 *
 * A masked value is kept only while its row keeps the saved header name
 * (case aside) and its server keeps its saved canonical identity. ***set*** is
 * the Settings "keep" marker: typed as a value it is a field error, never a literal.
 * The fields a transport uses, the saved flags and the canonical identity mirror the loader here too.
 */
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { bindSecretReveal } from './settings_secrets.js';
import { revealNewRow } from './ui_helpers.js';
import { fmt } from './i18n.js';

export const HEADER_PLACEHOLDER = '***set***';
const rowsByServer = new WeakMap();
const NAME = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;

const isMap = (value) => Boolean(value) && typeof value === 'object' && !Array.isArray(value);
const folded = (name) => String(name ?? '').toLowerCase();
/** The loader's identity expression (id, then slug, then name), before canonicalization. */
export const serverIdentity = (server) => String(server?.id || server?.slug || server?.name || '');

// Mirror of ``mcp_client.canonical_server_id``, the backend's identity authority
// (parity table: web/tests/fixtures/mcp_server_identity_parity.json).
const SERVER_SLUG_MAX = 24;
const PY_SPACE = '\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
const PY_STRIP = new RegExp(`^[${PY_SPACE}]+|[${PY_SPACE}]+$`, 'g');

/** SHA-1 hex of UTF-8 text (Python's ``errors="replace"`` for lone surrogates); only long identities reach it. */
function sha1Hex(text) {
    const data = new TextEncoder().encode(text.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, '?'));
    const padded = new Uint8Array(((data.length + 72) >> 6) << 6);
    padded.set(data);
    padded[data.length] = 0x80;
    const view = new DataView(padded.buffer);
    view.setUint32(padded.length - 8, Math.floor(data.length / 0x20000000));
    view.setUint32(padded.length - 4, (data.length * 8) >>> 0);
    const h = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0], w = new Uint32Array(80);
    for (let offset = 0; offset < padded.length; offset += 64) {
        for (let i = 0; i < 80; i += 1) {
            const x = i < 16 ? view.getUint32(offset + i * 4) : w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
            w[i] = i < 16 ? x : (x << 1) | (x >>> 31);
        }
        let [a, b, c, d, e] = h;
        for (let i = 0; i < 80; i += 1) {
            const f = i < 20 ? (b & c) | (~b & d) : i < 40 || i >= 60 ? b ^ c ^ d : (b & c) | (b & d) | (c & d);
            const k = [0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6][Math.floor(i / 20)];
            const t = (((a << 5) | (a >>> 27)) + f + e + k + w[i]) >>> 0;
            [e, d, c, b, a] = [d, c, ((b << 30) | (b >>> 2)) >>> 0, a, t];
        }
        [a, b, c, d, e].forEach((value, index) => { h[index] = (h[index] + value) >>> 0; });
    }
    return h.map((value) => value.toString(16).padStart(8, '0')).join('');
}

function slugify(value) {
    const text = String(value || '').replace(PY_STRIP, '');
    const safe = text.replace(/[^A-Za-z0-9_]/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '').toLowerCase();
    if (!safe || safe.length <= SERVER_SLUG_MAX) return safe;
    const digest = sha1Hex(text).slice(0, 12);
    return `${safe.slice(0, SERVER_SLUG_MAX - digest.length - 1)}_${digest}`;
}

/** The canonical server ID: two slug passes, exactly as the backend computes it. */
export const canonicalServerId = (value) => slugify(slugify(value));
const sameServer = (server, savedIdentity) => canonicalServerId(serverIdentity(server)) === canonicalServerId(savedIdentity);

export function resetHeaderRows(server) { rowsByServer.delete(server); }

function rowsFor(server) {
    if (!rowsByServer.has(server)) {
        const rows = [];
        const token = String(server.auth_token ?? '');
        if (token) {
            const name = String(server.auth_header || 'Authorization');
            rows.push({ source: 'legacy', name, value: token, savedName: name, savedValue: token, valueEdited: false, edits: 0 });
        }
        const unreadable = Object.hasOwn(server, 'headers') && server.headers !== null && !isMap(server.headers);
        if (isMap(server.headers)) {
            for (const [name, value] of Object.entries(server.headers)) {
                const text = typeof value === 'string' ? value : HEADER_PLACEHOLDER;
                rows.push({ source: 'map', name, value: text, savedName: name, savedValue: text, valueEdited: false, edits: 0 });
            }
        }
        rowsByServer.set(server, { touched: false, unreadable, rows, revision: Symbol() });
    }
    return rowsByServer.get(server);
}

/** Did these rows change after Save? The receipt needs no copy of their values. */
export const headerRevision = server => rowsFor(server).revision;

/**
 * What one Save sends from these rows: each row that carries a value of its own (not a kept mask), with the
 * count of value edits it had and the name it went under. A legacy row of an unreadable map goes to the legacy pair.
 */
export function headerSubmission(server) {
    const state = rowsFor(server);
    return { revision: state.revision, rows: state.rows.filter((row) => !keepsSavedValue(row)).map((row) => ({
        row, edits: row.edits, name: row.name, legacy: state.unreadable && row.source === 'legacy' })) };
}

/**
 * That Save landed and its entry was read back while other rows changed. A row whose value was not edited since
 * now keeps what the Save stored, under the name it was stored with: a later Save sends the mask, never the old
 * literal again, so it cannot overwrite a value changed elsewhere meanwhile. A row edited since keeps its draft
 * value, but a header the read-back lists under its name is a saved one all the same: its Remove deletes it.
 */
export function settleHeaderRows(server, sent, entry) {
    const state = rowsFor(server);
    const stored = isMap(entry.headers) ? entry.headers : {};
    for (const { row, edits, name, legacy } of sent.rows) {
        if (!state.rows.includes(row)) continue;
        const savedName = legacy ? String(entry.auth_header || 'Authorization')
            : Object.keys(stored).find((key) => folded(key) === folded(name)) ?? name;
        const raw = legacy ? entry.auth_token : stored[savedName];
        const savedValue = typeof raw === 'string' ? raw : HEADER_PLACEHOLDER;
        const saved = { source: legacy ? 'legacy' : 'map', savedName, savedValue };
        if (row.edits === edits) Object.assign(row, saved, { value: savedValue, valueEdited: false });
        else if (typeof raw === 'string') Object.assign(row, saved);
    }
}

/** Whether this row still asks Save/Test to keep its saved value. */
function keepsSavedValue(row) {
    return row.source !== 'new' && !row.valueEdited && row.value === row.savedValue
        && (row.source === 'legacy' || row.savedValue === HEADER_PLACEHOLDER);
}
function untouchedLegacy(row) {
    return row.source === 'legacy' && keepsSavedValue(row) && folded(row.name) === folded(row.savedName);
}

/** Why a kept saved value cannot travel with this row; '' when it can. */
function keptValueProblem(row, server, savedIdentity) {
    if (!keepsSavedValue(row)) return '';
    if (folded(row.name) !== folded(row.savedName)) {
        return fmt('The saved value belongs to header {header}. Restore that name, or enter a new value.', { header: row.savedName });
    }
    if (savedIdentity && !sameServer(server, savedIdentity)) {
        return fmt('The saved value belongs to server {server}. Restore its Server ID, or enter the value again.', { server: savedIdentity });
    }
    return '';
}

/**
 * Fields this server's header rows decide. Untouched rows send the loaded
 * fields unchanged; touched rows split back into the legacy pair (an
 * untouched legacy row only) and the literal headers map.
 */
export function credentialPayload(server) {
    const state = rowsFor(server);
    if (!state.touched) return {};
    if (state.unreadable) {
        // An unreadable saved map is kept whole until it is removed; a legacy
        // row then stays in its own fields even when edited.
        const row = state.rows.find((item) => item.source === 'legacy');
        return { auth_header: row ? row.name : String(server.auth_header || 'Authorization'),
            auth_token: row ? row.value : '', headers: server.headers };
    }
    const legacy = state.rows.find((row) => untouchedLegacy(row));
    const payload = legacy ? { auth_header: legacy.name, auth_token: legacy.value }
        : { auth_header: 'Authorization', auth_token: '' };
    const mapRows = state.rows.filter((row) => row !== legacy);
    if (mapRows.length || Object.hasOwn(server, 'headers')) {
        payload.headers = Object.fromEntries(mapRows.map(({ name, value }) => [name, value]));
    }
    return payload;
}

/** Whether Test must name the saved server so the backend can restore kept values. */
export function headerKeepsSavedValues(server) {
    const state = rowsFor(server);
    return state.unreadable || state.rows.some((row) => keepsSavedValue(row));
}

/** Names whose saved values this draft keeps (for endpoint-change disclosure). */
export function keptHeaderNames(server) {
    return rowsFor(server).rows.filter((row) => keepsSavedValue(row)).map((row) => row.name);
}

/** A Settings mask of a saved value ("***", or a value cut short with "..."), never a value of its own. */
export function looksMasked(value) {
    const text = String(value ?? '').trim();
    return text === '***' || (Boolean(text) && text.endsWith('...'));
}

/** An entry holding a saved value no page shows: a masked token, an address's credential or a kept header value. */
export const keepsHidden = (server) => looksMasked(server.auth_token) || String(server.url || '').includes('://***@') || keptHeaderNames(server).length > 0;

// Drop a literal mask, so a test without a saved identity never sends "***" as Bearer auth.
export const serverForTest = (server) => (looksMasked(server.auth_token) ? { ...server, auth_token: '' } : { ...server });

// The list token is the only revision for these values. A public mask can stay identical across many writes.
export function replacesMaskedValue(before, after) {
    if ((String(before.url).includes('//***@') || before.url === HEADER_PLACEHOLDER) && after.url !== before.url) return true;
    if (before.auth_token && after.auth_token !== before.auth_token) return true;
    if (before.headers === HEADER_PLACEHOLDER) return after.headers !== HEADER_PLACEHOLDER;
    const kept = new Set(Object.entries(after.headers || {}).filter(([, value]) => value === HEADER_PLACEHOLDER)
        .map(([name]) => name.toLowerCase()));
    return Object.entries(before.headers || {}).some(([name, value]) => value === HEADER_PLACEHOLDER && !kept.has(name.toLowerCase()));
}

/** One server as Save and Test send it; header rows decide headers and the legacy pair. */
export function collectServer(s) {
    return {
        ...s, id: String(s.id || '').trim(), name: String(s.name || '').trim(), enabled: settingFlagOn(s.enabled),
        transport: String(s.transport || 'streamable_http'), url: String(s.url || '').trim(), command: String(s.command || '').trim(),
        args: s.args ?? [], auth_header: String(s.auth_header || 'Authorization').trim() || 'Authorization',
        auth_token: String(s.auth_token || ''), allowed_tools: Array.isArray(s.allowed_tools) ? s.allowed_tools.map(String) : [],
        schemas_at_start: settingFlagOn(s.schemas_at_start), ...credentialPayload(s),
    };
}

/**
 * Raw rows for dirty tracking and import freshness: exact duplicates are not
 * collapsed, and an edited value differs from the untouched mask it may spell.
 */
export function headerDraftRows(server) {
    const state = rowsFor(server);
    return { unreadable: state.unreadable, rows: state.rows.map((row) => [row.source, row.name, row.value, row.valueEdited]) };
}

/** Matching metadata for an import preview: names and provenance, never values. */
export function headerImportFacts(server) {
    const state = rowsFor(server);
    const legacy = state.rows.find((row) => row.source === 'legacy');
    return {
        header_names: state.rows.map((row) => row.name),
        legacy_header: legacy ? legacy.name : null,
        ...(state.unreadable ? { unreadable_headers: true } : {}),
    };
}

export function renderHeaderFields(server, index) {
    const state = rowsFor(server);
    // A row added here and not saved yet is discarded (Discard row, neutral); a saved header is removed (Remove deletes it,
    // in the danger tone every Remove of a saved thing wears).
    const rows = state.rows.map((row, number) => `
        <div class="mcp-header-row" data-mcp-header-row="${number}">
            <div class="form-field ui-field">
                <label for="mcp-${index}-header-${number}-name">Header name</label>
                <input class="ui-control" type="text" id="mcp-${index}-header-${number}-name" data-mcp-header-field="name"
                    value="${escapeHtml(row.name)}" placeholder="Authorization" autocomplete="off" spellcheck="false">
            </div>
            <div class="form-field ui-field">
                <label for="mcp-${index}-header-${number}-value">Header value</label>
                <div class="secret-input-row">
                    <input class="ui-control" type="password" id="mcp-${index}-header-${number}-value" data-mcp-header-field="value"
                        value="${escapeHtml(row.value)}" autocomplete="off" spellcheck="false">
                    <button type="button" class="btn btn-default" data-mcp-header-toggle>Show</button>
                    <button type="button" class="btn btn-default" data-mcp-header-clear>Clear</button>
                </div>
            </div>
            ${row.source === 'new' ? `<button type="button" class="btn btn-default" data-mcp-header-remove aria-label="Discard row: header ${number + 1}">Discard row</button>`
        : `<button type="button" class="btn btn-danger" data-mcp-header-remove aria-label="Remove header ${number + 1}">Remove</button>`}
        </div>`).join('');
    return `<section class="mcp-headers-fields">
        <div class="settings-section-head"><h4>HTTP headers</h4><button type="button" class="btn btn-default" data-mcp-header-add ${state.unreadable ? 'disabled' : ''}>Add header</button></div>
        <p class="ui-field-help">Each value is sent exactly as written, for example Authorization with Bearer &lt;token&gt; or Basic &lt;value&gt;, or X-API-Key.
            No scheme is added. Values are masked here, not scrubbed from server replies. Clear keeps an empty value, which is not sent; Remove deletes it.
            ${server.transport === 'sse'
        ? 'SSE sets Accept and Cache-Control on its event stream; message requests send every row as written, so a Content-Type row replaces application/json and the server may refuse it.'
        : 'Streamable HTTP sets Accept and Content-Type on every request, and its session headers once known; those replace a row with the same name.'}</p>
        ${state.unreadable ? '<p class="ui-field-help">Saved headers are malformed. They are retained until you remove them; remove them before adding new headers.</p><button type="button" class="btn btn-default" data-mcp-header-reset>Remove malformed headers</button>' : ''}
        ${rows ? `<div class="mcp-header-rows">${rows}</div>` : ''}
    </section>`;
}

export function bindHeaderFields(card, { server, savedIdentity, onChange, render }) {
    const state = rowsFor(server);
    const changed = () => { state.touched = true; state.revision = Symbol(); onChange(); };
    card.querySelectorAll('[data-mcp-header-row]').forEach((node) => {
        const number = Number(node.dataset.mcpHeaderRow);
        const row = state.rows[number];
        const name = node.querySelector('[data-mcp-header-field="name"]');
        const value = node.querySelector('[data-mcp-header-field="value"]');
        const markEdited = () => { row.valueEdited = true; row.edits += 1; value.dataset.appliedValue = ''; };
        name.addEventListener('input', () => { row.name = name.value; changed(); });
        value.addEventListener('input', () => { markEdited(); row.value = value.value; changed(); });
        value.dataset.appliedValue = keepsSavedValue(row) ? row.savedValue : '';
        const reveal = bindSecretReveal(value, node.querySelector('[data-mcp-header-toggle]'), {
            // Show reads only the identity the value was saved under and labels
            // it once the row or server is renamed; Save and Test then ask for
            // the value again instead of keeping or substituting it.
            savedSelector: () => !savedIdentity ? null : row.source === 'legacy' ? { mcp_server_id: savedIdentity }
                : { mcp_server_id: savedIdentity, header_name: row.savedName },
            savedLabel: () => {
                const header = folded(name.value) !== folded(row.savedName) ? row.savedName : '';
                const owner = savedIdentity && !sameServer(server, savedIdentity) ? savedIdentity : '';
                return !header && !owner ? '' : fmt(header && owner ? 'Saved value for {header} on {server}' : 'Saved value for {name}', { header, server: owner, name: header || owner });
            },
            identityInputs: [name, ...['id', 'name'].map((field) => card.querySelector(`[data-mcp-field="${field}"]`)).filter(Boolean)],
        });
        node.querySelector('[data-mcp-header-clear]').addEventListener('click', () => {
            reveal.reset(); markEdited(); row.value = value.value = ''; changed();
        });
        node.querySelector('[data-mcp-header-remove]').addEventListener('click', () => {
            state.rows.splice(number, 1); changed(); render();
            // The caret moves to the header now in this place, else to Add (DESIGN "List editors").
            const host = document.querySelector(`[data-mcp-index="${card.dataset.mcpIndex}"]`);
            const next = host?.querySelector(`[data-mcp-header-row="${Math.min(number, state.rows.length - 1)}"]`);
            if (next) revealNewRow(next, next.querySelector('[data-mcp-header-field="name"]'));
            else host?.querySelector('[data-mcp-header-add]')?.focus();
        });
    });
    card.querySelector('[data-mcp-header-reset]')?.addEventListener('click', () => {
        state.rows = state.rows.filter((row) => row.source === 'legacy');
        state.unreadable = false;
        server.headers = {};
        changed(); render();
    });
    card.querySelector('[data-mcp-header-add]')?.addEventListener('click', () => {
        state.rows.push({ source: 'new', name: '', value: '', savedName: '', savedValue: '', valueEdited: false, edits: 0 });
        changed(); render();
        const host = document.querySelector(`[data-mcp-index="${card.dataset.mcpIndex}"]`);
        const row = host?.querySelector(`[data-mcp-header-row="${state.rows.length - 1}"]`);
        revealNewRow(row, row?.querySelector('[data-mcp-header-field="name"]'));
    });
}

/** Same structural errors as the backend; returns fields for Settings' existing validation painter. */
export function validateHeaderFields(card, server, savedIdentity = '') {
    if (server.transport === 'stdio') return [];
    const state = rowsFor(server), errors = [], seen = new Map();
    // An unrelated Save must preserve even an unreadable old header map; the
    // backend judges newly changed configuration after exact-mask restoration.
    const renamed = Boolean(savedIdentity) && !sameServer(server, savedIdentity);
    if (!state.touched && !renamed) return [];
    state.rows.forEach((row, number) => {
        const node = card.querySelector(`[data-mcp-header-row="${number}"]`);
        const nameInput = node?.querySelector('[data-mcp-header-field="name"]');
        const valueInput = node?.querySelector('[data-mcp-header-field="value"]');
        const name = String(row.name), key = folded(name);
        let error = !NAME.test(name) ? 'Enter one HTTP header name (letters, digits or token punctuation).' : '';
        if (!error && seen.has(key)) error = fmt('This name repeats header {header}; keep one.', { header: seen.get(key) });
        seen.set(key, name);
        if (error) errors.push({ input: nameInput, message: error });
        const kept = keptValueProblem(row, server, savedIdentity);
        if (kept) {
            errors.push({ input: valueInput, message: kept });
        } else if (keepsSavedValue(row)) {
            // An untouched saved value keeps its own admission rules, legacy prefix masks included.
        } else if (savedIdentity && row.source === 'legacy' && row.valueEdited && row.value === row.savedValue) {
            errors.push({ input: valueInput, message: "This is the saved token's mask. Enter the real value or press Discard changes." });
        } else if (row.value === HEADER_PLACEHOLDER) {
            errors.push({ input: valueInput, message: `${HEADER_PLACEHOLDER} is reserved for keeping a saved value. Enter the real value.` });
        } else if (typeof row.value !== 'string' || /[^\x20-\x7e]/.test(row.value) || row.value !== row.value.trim()) {
            errors.push({ input: valueInput, message: 'Enter a printable ASCII value without control characters or outer whitespace. It is sent literally.' });
        }
    });
    return errors.filter(({ input }) => input);
}

// What the loader (``normalize_server_config``) takes from a saved entry, by transport: the form refuses what it would.
export const TRANSPORTS = [{ value: 'streamable_http', label: 'Streamable HTTP' }, { value: 'sse', label: 'SSE (Server-Sent Events)' },
    { value: 'stdio', label: 'Local process (stdio)' }];
// task_session is an owner-selected stdio call lifetime; browser_policy stays an Import-set policy; a skill-bound
// row's skill sets both (shown read-only). Off stdio they are unsupported fields that Save refuses until removed.
const LIFETIME_FLAGS = ['task_session', 'browser_policy'];
// `skill`: written by a skill's Connect tools and kept as saved; such a stdio row runs that skill's declared server,
// whose command, arguments and folder the host derives each time it starts (no fields of their own here), so its
// transport is locked; on any other transport the loader refuses the row, and Save does too.
// `destination`: the service the server belongs to, as a skill's place says it; kept as saved, read by connections.js.
const SERVER_FIELDS = new Set(['id', 'slug', 'name', 'label', 'enabled', 'transport', 'url', 'command', 'args', 'auth_header', 'auth_token',
    'headers', 'allowed_tools', 'cwd', 'env', 'env_from_settings', 'schemas_at_start', 'skill', 'destination', ...LIFETIME_FLAGS]);

/** A saved flag (a server's switch, its pin or a call-lifetime flag) as the loader applies it (``normalize_server_config``'s
 *  ``setting_flag``): false or absent is off, and so is any text but ``1``/``true``/``yes``/``on`` and any list or object,
 *  never JS truthiness or JS's text of a list (``String([true])``). */
export const flagScalar = (value) => value == null || ['boolean', 'string', 'number'].includes(typeof value);
export function settingFlagOn(value) {
    return value === true || (typeof value !== 'boolean' && flagScalar(value)
        && ['1', 'true', 'yes', 'on'].includes(String(value ?? '').trim().toLowerCase()));
}

/** Flags that are on while the transport is not stdio: the loader refuses such a server, so Save does too. */
function remoteLifetimeFlags(server) {
    return server.transport === 'stdio' ? [] : LIFETIME_FLAGS.filter((key) => settingFlagOn(server[key]));
}

/**
 * Why Save refuses this card, or ''. The loader (``normalize_server_config``) refuses a server whose known
 * fields its transport does not use (a URL left from another transport included), not one with unknown fields,
 * which it keeps with a warning; ``unsupportedFields`` already lists both, so only its known names refuse.
 */
export function refusedFieldsMessage(server) {
    const refused = unsupportedFields(server).filter((key) => SERVER_FIELDS.has(key));
    if (!refused.length) return '';
    const flags = refused.filter((key) => LIFETIME_FLAGS.includes(key));
    const fields = refused.filter((key) => !LIFETIME_FLAGS.includes(key));
    const label = (TRANSPORTS.find((item) => item.value === server.transport) || TRANSPORTS[0]).label;
    return [
        fields.length ? `${fields.join(', ')} ${fields.length > 1 ? 'are' : 'is'} not used by ${label} servers, `
            + `so the server would not load with ${fields.length > 1 ? 'them' : 'it'}.` : '',
        flags.length ? `${flags.join(' and ')} ${flags.length > 1 ? 'apply' : 'applies'} only to Local process `
            + '(stdio) servers.' : '',
        'Choose a transport that uses these fields, or use Remove unsupported fields.',
    ].filter(Boolean).join(' ');
}

export function unsupportedFields(server) {
    const unused = server.transport === 'stdio' ? ['url', 'auth_token', 'headers']
        : ['command', 'args', 'cwd', 'env', 'env_from_settings', 'skill'];
    // Edited header rows live in the draft even when server.headers is absent.
    const draft = { ...server, ...credentialPayload(server) };
    const fields = Object.keys(draft).filter((key) => !SERVER_FIELDS.has(key)
        || (unused.includes(key) && !['', '[]', '{}', 'null'].includes(JSON.stringify(draft[key]))
            && draft[key] !== ''));
    if (server.transport === 'stdio' && draft.auth_header && draft.auth_header !== 'Authorization') {
        fields.push('auth_header');
    }
    return [...fields, ...remoteLifetimeFlags(server)];
}
