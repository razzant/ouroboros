// Who thinks for Ouroboros after setup, and what Start says about it: the pure half of the wizard's core.
//
// A way is one of four kinds: a `subscription` of the engine, a provider's `key`, a `server` of the person's own, or a
// `local` model. The one that succeeded last in this run is Main. The others leave the draft again, so what was typed and
// abandoned is never sent, and a plan signed in afterwards for the helpers changes nothing here.
import { isLoopback } from './media_capture.js';
import { ownChanges } from './onboarding_agents_step.js';
import { apiProviderLabel, connectionParts, parseModelSource } from './route_editor_primitives.js';
import { sourcePresentation } from './harness_presentation.js';
import { PROVIDER_CARDS } from './settings_provider_cards.js';
import { shellBridgeApi } from './ui_helpers.js';

const LOCAL_STATE = ['localPreset', 'localSource', 'localFilename', 'localContextLength', 'localGpuLayers', 'localChatFormat'];
const same = (a, b) => JSON.stringify(a ?? '') === JSON.stringify(b ?? '');

/** Whether Ouroboros lives where this page is read: the desktop app and a page on the same computer say «this computer»,
 *  any other «this server» (the bootstrap cannot tell, it is served alike to both). */
export const here = () => Boolean(shellBridgeApi(globalThis.window)) || isLoopback(globalThis.window?.location?.hostname || '');

/** A plan in the words of setup: the engine knows ChatGPT's by its program's name, which a newcomer has never heard. */
export function planName(source, sources = []) {
    return source === 'codex' ? 'ChatGPT' : sourcePresentation(source, sources).label;
}

/** The way a Main route names, `{ kind, source, name, model }`; null for none. `local`: that role runs on this computer. */
export function wayOfMain(model, { local = false, localName = '', sources = [], profiles = {}, connections = [] } = {}) {
    if (local) return { kind: 'local', source: 'local', name: localName || 'Local model', model };
    if (!String(model || '').trim()) return null;
    const { source } = parseModelSource(model);
    const plan = source.startsWith('subscription:') ? source.slice(13) : source.startsWith('remote:') ? source.split(':').slice(2).join(':') : '';
    if (plan) return { kind: 'subscription', source: plan, name: planName(plan, sources), model, ...(source.startsWith('remote:') ? { remote: true } : {}) };
    const kind = connectionParts(source).kind === 'openai-compatible' ? 'server' : 'key';
    return { kind, source, name: apiProviderLabel(source, profiles, connections), model };
}

/** The state that takes back what the other ways put into this run and nobody saved: a typed key returns to what setup
 *  opened with, a row added here goes, a local model picked here too. `null` as the way takes back all of them. */
export function withoutOtherWays(state, opened, way, providerFields) {
    const { kind, name } = way?.kind === 'key' || way?.kind === 'server' ? connectionParts(way.source) : { kind: '', name: '' };
    const card = PROVIDER_CARDS.find((entry) => entry.kind === kind);
    const own = new Set(card && !name ? [...card.fields, card.consent].flatMap((field) => field?.settingKey ?? []) : []);
    const at = (row) => Boolean(name) && row.kind === kind && row.name === name;
    const saved = opened.connections || [], chosen = (state.connections || []).find(at);
    const connections = saved.map((row) => (chosen && at(row) ? chosen : row));
    if (chosen && !saved.some(at)) connections.push(chosen);
    return {
        ...Object.fromEntries(providerFields.filter((field) => !own.has(field.settingKey)).map(({ stateKey }) => [stateKey, opened[stateKey]])),
        connections,
        ...(way?.kind === 'local' ? {} : Object.fromEntries(LOCAL_STATE.map((key) => [key, opened[key]]))),
    };
}

// What is sent together or not at all: a provider's address without its key, or half of a local model, would be read as
// another choice than the one made here.
const LOCAL_MODEL = ['LOCAL_MODEL_SOURCE', 'LOCAL_MODEL_FILENAME', 'LOCAL_MODEL_CONTEXT_LENGTH', 'LOCAL_MODEL_N_GPU_LAYERS', 'LOCAL_MODEL_CHAT_FORMAT'];
const GROUPS = [
    ...PROVIDER_CARDS.map((card) => [...card.fields, card.consent].flatMap((field) => field?.settingKey ?? [])),
    ['OUROBOROS_CONNECTIONS', 'connections_if_unchanged'],
    LOCAL_MODEL,
];
const groupOf = (key) => GROUPS.find((group) => group.includes(key)) || [key];

/**
 * The draft as Start sends it. A new install sends the whole of it, as the first setup always did. Where Ouroboros was
 * set up before, only what this run changed goes, by whole groups: the server keeps what a body does not name, so a run
 * that changed nothing changes nothing. `opened` is the draft setup opened with, `starts` what this page sent before (a
 * key sent once and taken out since is still cleared).
 */
export function startDraft(draft, opened, starts, { fresh = false } = {}) {
    if (fresh) return ownChanges(draft, opened, starts);
    const moved = (key) => [draft, ...starts].some((form) => key in form && !same(form[key], opened[key]));
    const roles = Object.keys(draft).filter((key) => key.startsWith('OUROBOROS_MODEL') && moved(key));
    const goes = (key) => (key === 'role_tiers_if_unchanged' ? roles.length > 0  // the read a changed role goes with
        : groupOf(key).some(moved)
            || (key === 'LOCAL_ROUTING_MODE' && (roles.includes('OUROBOROS_MODEL') || LOCAL_MODEL.some(moved))));  // both go with where they run
    return Object.fromEntries(Object.entries(draft).filter(([key]) => goes(key)));
}
