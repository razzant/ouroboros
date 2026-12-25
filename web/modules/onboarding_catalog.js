// The wizard's catalog reads use the access the owner has brought to Models (or explicitly retried).
// Passive account discovery only asks the engine which subscription sources exist.
import { compatibleEndpoint, connectionParts, isLocalFilesystemSource, namedConnectionConfigured, parseModelSource } from './route_editor_primitives.js';
import { PROVIDER_CARDS } from './settings_provider_cards.js';
import { connectionRows } from './settings_connections.js';
import { fetchJson } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { createScopedModelCatalog, readDraftCatalog } from './settings_catalog.js';

const localIdentityKeys = ['LOCAL_MODEL_SOURCE', 'LOCAL_MODEL_FILENAME', 'LOCAL_MODEL_PORT'];
const localUnknown = 'The local runtime has not confirmed which file and port it is using.';

export function localCapabilityHold(report) {
    const status = report?.status, app = report?.settings_application;
    if (!app || app.status !== status
        || !Array.isArray(app.pending_keys) || !Array.isArray(app.unknown_keys)) return localUnknown;
    if (status === 'offline' || status === 'error')
        return app.pending_keys.length === 0 && app.unknown_keys.length === 0 ? '' : localUnknown;
    if (status !== 'ready') return localUnknown;
    if (app.pending_keys.some(key => localIdentityKeys.includes(key)))
        return app.summary || 'The running local model uses a different file or port. Stop it, then start the saved model.';
    return app.unknown_keys.some(key => localIdentityKeys.includes(key)) ? localUnknown : '';
}

const text = value => String(value ?? '').trim();
function endpointChoice(kind, name, settings) {
    const row = connectionRows(settings.OUROBOROS_CONNECTIONS).find(entry => entry.kind === kind && entry.name === (name || 'default'));
    if (row?.enabled === false || (name && (!row || !namedConnectionConfigured(row)))) return null;
    const field = PROVIDER_CARDS.find(card => card.kind === kind)?.fields.find(f => ['base_url', 'region', 'plan'].includes(f.rowField));
    if (field?.rowField === 'region' || field?.rowField === 'plan')
        return text(name ? row[field.rowField] : settings[field.settingKey]).toLowerCase() || (field.rowField === 'region' ? 'global_en' : 'payg');
    let url = field && (name ? row.base_url : settings[field.settingKey]);
    if (kind === 'openrouter' && name) url = row.base_url;
    if (!name && (kind === 'openai' || (kind === 'openai-compatible' && !text(url)))) url = settings.OPENAI_BASE_URL;
    if (kind === 'openai-compatible' && !text(url)) return null;
    return text(url).replace(/\/+$/, '');
}

export function setupCapabilityHold({ model, local, source }, draft, saved, runtimeHold) {
    if (local) {
        const source = text(saved.LOCAL_MODEL_SOURCE), file = text(saved.LOCAL_MODEL_FILENAME);
        if (!source || source !== text(draft.LOCAL_MODEL_SOURCE)
            || (!isLocalFilesystemSource(source) && (!file || file !== text(draft.LOCAL_MODEL_FILENAME)))
            || text(draft.LOCAL_MODEL_PORT ?? saved.LOCAL_MODEL_PORT) !== text(saved.LOCAL_MODEL_PORT)) {
            const action = runtimeHold && runtimeHold !== localUnknown ? runtimeHold
                : 'If the old model is running, stop it and start the saved model after setup.';
            return 'The selected local file or port is not saved yet. ' + action;
        }
        return runtimeHold ?? localUnknown;
    }
    const route = !model && source ? { source } : parseModelSource(model);
    if (route.valid === false) return 'Choose a valid model connection.';
    if (route.source.startsWith('subscription:') || route.source.startsWith('remote:')) return '';
    const { kind, name } = connectionParts(route.source);
    const current = endpointChoice(kind, name, saved);
    return current !== null && current === endpointChoice(kind, name, draft) ? ''
        : 'This connection, address, region or plan is not saved yet.';
}

export function createOnboardingCatalog({ draftSettings, providerFields, supportsScopes, onReset, onSources, onFull, changed }) {
    let access = null, pendingFull = null, pendingSources = null, sourceRevision = 0;
    const descriptors = createScopedModelCatalog({ onUpdate: (_query, data) => onSources(data) });
    function identity(draft) {
        return JSON.stringify([draft.OUROBOROS_CONNECTIONS, providerFields.map(field => draft[field.settingKey]),
            draft.OPENAI_API_SURFACE, draft.LOCAL_MODEL_SOURCE, draft.LOCAL_MODEL_FILENAME, draft.LOCAL_MODEL_CONTEXT_LENGTH]);
    }
    function accept() {
        const next = identity(draftSettings());
        if (next === access) return;
        pendingFull?.abort(); pendingFull = null;
        access = next;
        onReset();
    }
    return {
        accept,
        allowed: () => access !== null && access === identity(draftSettings()),
        readApi(url, init) {
            const query = new URLSearchParams(url.split('?')[1]);
            if (!query.has('provider_id') || access !== identity(draftSettings())) throw new Error(tx('The model source has changed.'));
            return fetchJson(`/api/onboarding/model-catalog?${query}`, { ...init, method: 'POST',
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(draftSettings()) });
        },
        sources({ force = false } = {}) {
            if (force) sourceRevision++;
            if (!supportsScopes()) return;
            if (pendingSources && !force) return pendingSources;
            const read = descriptors.read('view=sources', { force });
            pendingSources = read;
            changed();
            return read.finally(() => { if (read === pendingSources) { pendingSources = null; changed(); } });
        },
        async full() {
            accept();
            pendingFull?.abort();
            const read = pendingFull = readDraftCatalog(draftSettings());
            const revision = sourceRevision;
            changed();
            const data = await read.promise;
            if (read !== pendingFull) return;
            pendingFull = null;
            let adopted;  // the host's own reads of what this answer backs: a caller that waits on this read waits on them too
            if (access === identity(draftSettings())) {
                if (!supportsScopes() && revision === sourceRevision) onSources(data);
                adopted = onFull(data);
            }
            changed();
            return adopted;
        },
        get pending() { return Boolean(pendingFull || pendingSources); },
        dispose() {
            descriptors.dispose(); pendingSources = null;
            pendingFull?.abort(); pendingFull = null;
        },
    };
}

export function bindCompatibleModelLoader(draftSettings, adopt) {
    const button = document.getElementById('load-compatible-models');
    const select = document.getElementById('compatible-model-source');
    const status = document.getElementById('compatible-load-status');
    if (!button) return;
    select.addEventListener('change', () => { status.textContent = 'Load this server’s models, or type a model ID below.'; });
    button.addEventListener('click', async () => {
        const source = select.value;
        const name = source.split('@')[1] || '';
        const row = name ? connectionRows(draftSettings().OUROBOROS_CONNECTIONS).find((entry) => entry.kind === 'openai-compatible' && entry.name === name) : null;
        // The built-in source sends the one pair the draft reaches, naming whose key a kept one is.
        const { baseUrl, apiKey, apiKeySetting } = name ? { baseUrl: row?.base_url, apiKey: row?.api_key || '' }
            : compatibleEndpoint(draftSettings());
        const payload = { baseUrl, apiKey, ...(name ? { connection: name } : { apiKeySetting }) };
        const sent = JSON.stringify(payload);
        status.textContent = 'Loading…';
        button.disabled = true;
        try {
            const data = await fetchJson('/api/openai-compatible/models', {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: sent, cache: 'no-store',
            });
            if (!button.isConnected) return;
            const models = (data.models || []).map(id => String(id || '').trim()).filter(Boolean).sort();
            adopt(source, models.map((id) => ({ value: `${source}::${id}`, label: id,
                ...(data.windows?.[id] ? { context_window: data.windows[id] } : {}) })));
            if (select.value === source) status.textContent = models.length
                ? `${models.length} model${models.length === 1 ? '' : 's'} listed for this server. Choose one in its role below.`
                : 'No models listed. You can type a model ID below.';
        } catch (error) {
            if (button.isConnected && select.value === source) status.textContent = fmt('Could not load models: {error}. You can type a model ID below.', { error: error.message });
        } finally {
            if (button.isConnected) button.disabled = false;
        }
    });
}
