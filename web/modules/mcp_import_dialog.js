/** Import an MCP client file on the MCP servers page of Extensions: preview, select, then Apply saves the chosen ones. */
import { previewMcpImport } from './api_client.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { bindDialogFocus } from './ui_interactions.js';
import { bindDialogLayer } from './layers.js';
import { SHELL_ICONS } from './page_icons.js';
import { fmt } from './i18n.js';
import { authored } from './skill_presentation.js';

const TRANSPORT_LABELS = { streamable_http: 'Streamable HTTP', sse: 'SSE', stdio: 'Local process (stdio)' };

function endpoint(value) {
    try {
        const url = new URL(String(value || '').trim());
        return ['http:', 'https:'].includes(url.protocol) ? url : null;
    } catch {
        return null;
    }
}

/** An address change as origins only: never userinfo, path or query. Null when unchanged or unreadable. */
export function endpointChange(fromUrl, toUrl) {
    const from = endpoint(fromUrl), to = endpoint(toUrl);
    if (!from || !to || String(fromUrl).trim() === String(toUrl).trim()) return null;
    return { from: from.origin, to: to.origin, sameOrigin: from.origin === to.origin };
}

const detailHtml = (html) => (html ? `<span class="mcp-tool-desc">${html}</span>` : '');
const detail = (text) => detailHtml(escapeHtml(text));

function headerLines(entry) {
    const legacy = entry.legacy_header ? String(entry.legacy_header).toLowerCase() : '';
    const label = (name) => (name.toLowerCase() === legacy ? fmt('{header} (saved single token)', { header: name }) : name);
    const changes = entry.header_changes;
    if (!changes) {
        return entry.action === 'add' && entry.header_names?.length ? [fmt('Headers: {names}', { names: entry.header_names.join(', ') })] : [];
    }
    const lines = ['The file’s headers replace this server’s whole header list.'];
    if (changes.added.length) lines.push(fmt('Adds: {names}', { names: changes.added.join(', ') }));
    if (changes.replaced.length) lines.push(fmt('Replaces: {names}', { names: changes.replaced.map(label).join(', ') }));
    if (changes.removed.length) lines.push(fmt('Removes: {names}', { names: changes.removed.map(label).join(', ') }));
    if (entry.unreadable_headers) lines.push('Removes the unreadable saved header list.');
    if (!changes.added.length && !changes.replaced.length && !changes.removed.length) lines.push('No headers remain.');
    return lines;
}

/** One previewed entry: names, counts and origins, never credential values, paths or queries. */
function renderEntry(entry, number, { checked, draftUrl }) {
    const blocked = !entry.action;
    const chip = blocked ? ['danger', 'Not applied'] : entry.action === 'add' ? ['ok', 'Add (off)'] : ['muted', 'Update'];
    const target = endpoint(entry.patch?.url);
    const where = entry.transport === 'stdio'
        ? (entry.arg_count ? `${entry.arg_count} argument${entry.arg_count === 1 ? '' : 's'}` : '')
        : (target ? authored(target.origin) : '');
    const summary = [entry.server_id ? `Server ID ${authored(entry.server_id)}` : '', TRANSPORT_LABELS[entry.transport] || '', where]
        .filter(Boolean).join(' · ');
    const change = entry.action === 'update' && Object.hasOwn(entry.patch || {}, 'url')
        ? endpointChange(draftUrl(entry.index), entry.patch.url) : null;
    const kept = change && !entry.header_changes ? (entry.kept_header_names || []) : [];
    // The host's problems and warnings quote the file's names; the address line is said whole below.
    const lines = (items, tone) => (items || []).map((text) => `<span class="settings-inline-status" data-tone="${tone}" data-i18n-authored>${
        escapeHtml(text.charAt(0).toUpperCase() + text.slice(1))}</span>`).join('');
    const id = `mcp-import-entry-${number}`;
    const title = blocked
        ? `<strong data-i18n-authored>${escapeHtml(entry.source_name)}</strong>`
        : `<label class="mcp-import-choice" for="${id}"><input class="ui-checkbox" type="checkbox" id="${id}" data-mcp-import-select="${number}" ${checked ? 'checked' : ''}>
            <strong data-i18n-authored>${escapeHtml(entry.source_name)}</strong></label>`;
    return `<li class="mcp-import-entry">
        <span class="mcp-import-entry-head">${title}
            <span class="mcp-server-status mcp-server-status-${chip[0]}">${escapeHtml(chip[1])}</span></span>
        ${detailHtml(summary)}
        ${headerLines(entry).map(detail).join('')}
        ${detail(entry.env_names?.length ? fmt('Environment: {names}', { names: entry.env_names.join(', ') }) : '')}
        ${detail(entry.patch?.task_session === true ? 'task_session: a task’s calls share one running server process until its tool loop ends, instead of one process per call.' : '')}
        ${detail(entry.patch?.browser_policy === true ? 'browser_policy: that process gets a private local address and token to ask Ouroboros’s browser rules about its requests. It does not limit the process otherwise.' : '')}
        ${detail(entry.action === 'update' ? fmt('Fields supplied: {names}', { names: Object.keys(entry.patch || {}).filter((key) => !['auth_header', 'auth_token'].includes(key)).join(', ') }) : '')}
        ${detail(entry.unsupported_keys?.length ? fmt('Not imported: {names}', { names: entry.unsupported_keys.join(', ') }) : '')}
        ${change ? lines([fmt(`Address ${change.sameOrigin ? 'changes on {to}' : 'changes from {from} to {to}'}.${
            kept.length ? ' Saved values of {names} stay and go to the new address.' : ''}`, { ...change, names: kept.join(', ') })], 'warn') : ''}
        ${lines(entry.problems, 'danger')}${lines(entry.warnings, 'warn')}
    </li>`;
}

/**
 * Open the dialog. ``draftServers()`` returns the matching metadata the
 * preview sends (identities, transports, header names — no values or
 * addresses); ``draftFreshness()`` is a local fingerprint of everything Apply
 * could overwrite; ``draftUrl(index)`` lets the preview name an address change
 * without sending the address. ``onApply(entries)`` applies the selected
 * entries to the draft and returns what it changed; the promise resolves with
 * that, or null when closed without applying.
 */
export function openMcpImportDialog({ draftServers, draftFreshness, draftUrl, onApply }) {
    return new Promise((resolve) => {
        const backdrop = document.createElement('div');
        backdrop.className = 'ui-modal-backdrop';
        backdrop.innerHTML = `
            <div class="ui-modal mcp-import-dialog" role="dialog" aria-modal="true" aria-labelledby="mcp-import-title">
                <div class="ui-modal-head">
                    <h3 id="mcp-import-title">Import mcp.json</h3>
                    <button type="button" class="btn btn-default btn-sm btn-glyph" data-mcp-import-cancel aria-label="Close" title="Close">${SHELL_ICONS.close}</button>
                </div>
                <div class="ui-modal-body">
                    <p class="settings-section-copy">Paste a document with a top-level <code>mcpServers</code> or <code>servers</code> object.
                        Preview shows what would change; choose the servers to apply. Apply saves the chosen servers.
                        Preview and Apply never connect or start anything; Test on a server's page checks it. New servers
                        start off. An existing server keeps its ID, its switch, its allowed tools and every field the document
                        does not name; a <code>headers</code> object replaces its whole header list.</p>
                    <div class="form-field ui-field">
                        <label for="mcp-import-text">mcp.json content</label>
                        <textarea class="ui-control" id="mcp-import-text" rows="10" spellcheck="false" autocomplete="off"
                            placeholder='{"mcpServers": {"docs": {"type": "http", "url": "https://example.com/mcp"}}}'></textarea>
                    </div>
                    <div class="settings-inline-status" data-mcp-import-status role="status" hidden></div>
                    <ul class="mcp-tools-list mcp-import-preview" data-mcp-import-preview hidden></ul>
                </div>
                <div class="ui-modal-actions">
                    <button type="button" class="btn btn-default" data-mcp-import-cancel>Cancel</button>
                    <button type="button" class="btn btn-default" data-mcp-import-preview-btn>Preview</button>
                    <button type="button" class="btn" data-primary data-mcp-import-apply disabled>Apply</button>
                </div>
            </div>`;
        const q = (selector) => backdrop.querySelector(selector);
        const text = q('#mcp-import-text');
        const statusEl = q('[data-mcp-import-status]');
        const list = q('[data-mcp-import-preview]');
        const apply = q('[data-mcp-import-apply]');
        let preview = null;
        let selected = new Set();
        let request = 0;
        let settled = false;
        let disposeFocus = () => {}, disposeLayer = () => {};
        let controller = null;
        // It belongs to the list of servers: another place or another page of Settings ends it.
        const pageChanged = (event) => { if (event.detail?.page !== 'settings') finish(null); };
        const levelChanged = (event) => { if (event.detail?.path !== 'tools') finish(null); };
        const pageHidden = () => finish(null);
        const setStatus = (message, tone = 'muted') => {
            statusEl.textContent = message || '';
            statusEl.dataset.tone = tone;
            statusEl.hidden = !message;
        };
        const chosen = () => (preview?.entries || []).filter((entry, number) => entry.action && selected.has(number));
        const syncApply = () => {
            const count = chosen().length;
            apply.disabled = !count;
            apply.textContent = count ? `Apply ${count}` : 'Apply';
        };
        const invalidate = () => {
            controller?.abort(); controller = null;
            request += 1;
            preview = null;
            selected = new Set();
            list.hidden = true;
            list.innerHTML = '';
            syncApply();
            setStatus('');
        };
        const finish = (value) => {
            if (settled) return;
            settled = true;
            request += 1;
            controller?.abort();
            disposeLayer();
            disposeFocus();
            window.removeEventListener('ouro:page-shown', pageChanged);
            window.removeEventListener('ouro:settings-page-shown', levelChanged);
            window.removeEventListener('pagehide', pageHidden);
            text.value = ''; preview = null;
            backdrop.remove();
            resolve(value);
        };
        async function runPreview() {
            invalidate();
            const ticket = request;
            const fingerprint = draftFreshness();
            setStatus('Checking the document…');
            try {
                controller = new AbortController();
                const data = await previewMcpImport({ text: text.value, servers: draftServers() }, controller.signal);
                if (settled || ticket !== request) return;
                if (!data?.ok) {
                    setStatus(data?.error || 'The document could not be read.', 'danger');
                    return;
                }
                const entries = data.entries || [];
                preview = { ...data, fingerprint };
                selected = new Set(entries.map((entry, number) => (entry.action ? number : -1)).filter((number) => number >= 0));
                list.innerHTML = entries.map((entry, number) => renderEntry(entry, number, { checked: true, draftUrl })).join('');
                list.hidden = !entries.length;
                list.querySelectorAll('[data-mcp-import-select]').forEach((box) => box.addEventListener('change', () => {
                    const number = Number(box.dataset.mcpImportSelect);
                    if (box.checked) selected.add(number); else selected.delete(number);
                    syncApply();
                }));
                const count = selected.size;
                const blocked = entries.length - count;
                const ignored = (data.ignored_keys || []).length ? ' Other top-level keys are not imported: {names}.' : '';
                setStatus(fmt(!entries.length ? `The {wrapper} object is empty.${ignored}`
                    : `{count} of {n} server${entries.length === 1 ? '' : 's'} can be applied`
                        + `${blocked ? `; {blocked} need${blocked === 1 ? 's' : ''} changes first` : ''}.${ignored}`,
                { wrapper: data.wrapper || 'mcpServers', count, n: entries.length, blocked, names: (data.ignored_keys || []).join(', ') }),
                count && !blocked ? 'ok' : 'warn');
                syncApply();
            } catch (error) {
                if (settled || ticket !== request) return;
                setStatus(fmt('Preview failed: {error}', { error: error?.message || error }), 'danger');
            }
        }
        text.addEventListener('input', invalidate);
        q('[data-mcp-import-preview-btn]').addEventListener('click', runPreview);
        apply.addEventListener('click', () => {
            if (!preview) return;
            if (draftFreshness() !== preview.fingerprint) {
                invalidate();
                setStatus('The servers changed after this preview. Preview again before applying.', 'warn');
                return;
            }
            const entries = chosen();
            if (!entries.length) return;
            const changed = onApply(entries);
            finish(changed);
        });
        backdrop.addEventListener('click', (event) => {
            if (event.target === backdrop || event.target.closest('[data-mcp-import-cancel]')) finish(null);
        });
        window.addEventListener('ouro:page-shown', pageChanged);
        window.addEventListener('ouro:settings-page-shown', levelChanged);
        window.addEventListener('pagehide', pageHidden);
        document.body.appendChild(backdrop);
        disposeFocus = bindDialogFocus(q('[role="dialog"]'), { initialFocus: text, onEscape: () => finish(null) });
        disposeLayer = bindDialogLayer(q('[role="dialog"]'), () => finish(null));
    });
}
