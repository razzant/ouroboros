// The first step of first-run setup: how Ouroboros begins to think. One question at a time, each on a face of its own: the
// two big buttons, the sign-in through a program, "You're in." with the helpers under it, a helper without a mind, a key,
// a server of the person's own, a model on this computer.
//
// The step owns the forms and which face stands. A form is the person's until its button is pressed: only then does it
// enter the draft (`env.state`) and is the way named to the core (`env.think`), so a way left half-typed is neither sent
// nor lost. Who thinks, whether that is so and what Start sends are the core's (onboarding_wizard.js); accounts and their
// sign-ins are the controller's (onboarding_agents_step.js); what a provider says of a key is onboarding_key_check.js's.
import { apiClient, fetchJson } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { CONSENT_CODE, providerTestNetworkErrorStatus, testVerdict } from './connection_server_check.js';
import { loginWaitWords } from './harness_login_facts.js';
import { sheetLoginHtml, waitHtml } from './harness_login_steps.js';
import { smallMainWindow } from './chat_model_routes.js';
import { fmt } from './i18n.js';
import { KIMI, KIMI_CODE, kimiFormCard, kimiPlan, kimiPlanHtml, kimiRowPlan } from './kimi_code_preset.js';
import { createAgentsStep, readyHtml } from './onboarding_agents_step.js';
import { createKeyChecks, keyCheckHtml, providerFieldHtml, wrongKey } from './onboarding_key_check.js';
import { UPDATE_QUESTION } from './local_model_status.js';
import { createLocalRun, modelFile } from './onboarding_local_model.js';
import { here, planName } from './onboarding_way.js';
import { controlIcon, fluentIcon } from './page_icons.js';
import { apiConnections, isLocalFilesystemSource } from './route_editor_primitives.js';
import { connectionNameFor, connectionRows } from './settings_connections.js';
import { checkerFieldsNote, checkerReads } from './settings_policy.js';
import { PROVIDER_CARDS } from './settings_provider_cards.js';
import { copyTextToClipboard } from './ui_helpers.js';
import { bindMenu } from './ui_interactions.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const SERVER = 'openai-compatible';
const LOCAL_KEYS = ['localPreset', 'localSource', 'localFilename', 'localContextLength', 'localGpuLayers', 'localChatFormat'];
const FILE_FIELDS = [
    ['localSource', 'File or repository', 'text', '/absolute/path/model.gguf or unsloth/Qwen3.5-9B-GGUF', ''],
    ['localFilename', 'File in the repository', 'text', 'Qwen3.5-9B-Q4_K_M.gguf', 'Only for a Hugging Face repository.'],
    ['localContextLength', 'Context length', 'number', '', 'How much it reads at once. More takes more memory.'],
    ['localGpuLayers', 'GPU layers', 'number', '', '-1: every layer on the GPU when one is found. 0: the processor only.'],
    ['localChatFormat', 'Chat format', 'text', 'Found by itself', 'How it is spoken to. Fill it in only if its answers come out garbled.'],
];
const trim = (value) => String(value ?? '').trim();
const press = (words, attribute, { primary = false, icon = '', big = true, ghost = false } = {}) => `<button type="button" class="btn ${
    primary ? 'btn-primary' : ghost ? 'btn-ghost' : 'btn-default'}${big ? ' sheet-big' : ''}" ${attribute}>${icon}<span>${words}</span></button>`;
const hello = (title, copy) => `<h2 class="step-title" tabindex="-1" data-i18n-fmt>${escapeHtml(title)}</h2><p class="step-copy" data-i18n-fmt>${escapeHtml(copy)}</p>`;
const inputHtml = (name, label, type, value, { placeholder = '', note = '', more = '' } = {}) => `<div class="field ui-field"><label for="signin-${name}">${label}</label>
    <input id="signin-${name}" class="ui-control" type="${type}" data-form="${name}" value="${escapeHtml(value)}" placeholder="${escapeHtml(placeholder)}" autocomplete="off" spellcheck="false"${note ? ` aria-describedby="signin-${name}-help"` : ''}${more}>
    ${note ? `<div id="signin-${name}-help" class="field-note ui-field-help">${note}</div>` : ''}</div>`;

export function createSigninStep(env) {
    const { bootstrap, contract, state, initial, saved, root, harnessOf } = env;
    const FIELDS = contract.providerFields || [];
    const PRESETS = Object.entries(bootstrap.localPresets || {}).sort(([, a], [, b]) => (a.fileGb || 0) - (b.fileGb || 0));
    const el = (id) => document.getElementById(id);
    const form = {};  // what is typed and pressed on this step and not used yet, by the draft's own names
    const keyChoices = env.choicesOf(form, () => formChanged());

    // The menu's providers, the ones the contract names first on top. Each with its own fields; a key's own choice (which
    // OpenAI API) is drawn by its strip.
    const PROVIDERS = PROVIDER_CARDS.filter(({ kind }) => kind !== SERVER).map((card) => {
        const fields = card.fields.flatMap(({ settingKey, secret = false }) => FIELDS.filter((field) => field.settingKey === settingKey && !keyChoices.owns(field))
            .map((field) => ({ ...field, secret })));
        const owned = card.fields.flatMap(({ settingKey }) => FIELDS.filter((field) => field.settingKey === settingKey));
        return { kind: card.kind, title: card.title, key: fields.find(({ secret }) => secret), fields, owned };
    }).filter(({ key }) => key).sort((a, b) => (a.key.group === 'more') - (b.key.group === 'more'));

    let destroyed = false;
    let face = 'home';
    let from = 'home';        // the face the open form or sign-in was entered from
    let note = '';            // what the last way back did, under the two buttons
    let signing = '';         // the family whose sign-in stands on a face of its own
    let choosing = [];        // its saved accounts, when the person has to say which
    let held = null;          // the way that thought before the last change, with what it had typed: the way back to it
    let menu = null;
    // The key form opens on what was saved.
    Object.assign(form, { provider: PROVIDERS[0]?.kind || '', plan: KIMI_CODE.profile, kimiKey: '', kimiModel: '',
        url: connectionRows(state.connections || []).find((row) => row.kind === SERVER && !row.profile)?.base_url || '', serverKey: '', serverModel: '', consent: false,
        ...Object.fromEntries(PROVIDERS.flatMap(({ owned }) => owned.map(({ stateKey }) => [stateKey, state[stateKey] ?? '']))),
        ...Object.fromEntries(LOCAL_KEYS.map((key) => [key, state[key] ?? ''])) });
    // The server that is asked: `at` the address its key, permission, list and answer belong to, what it said and the
    // models it lists; `run` the request that is out (another one retires it); `untried` why the way that was used all the
    // same is not confirmed, `{ source, text, silent }`.
    const address = () => trim(form.url).replace(/\/+$/, '');
    const server = { at: address(), said: null, asked: '', busy: false, run: 0, models: [], windows: {}, listed: '', offersConsent: false, stands: '', untried: null };
    const suffix = Array.from(crypto.getRandomValues(new Uint8Array(6)), (byte) => (byte % 36).toString(36)).join('');  // a Kimi key's own name (settings_connections.js)

    const provider = () => PROVIDERS.find(({ kind }) => kind === form.provider) || null;
    const kimi = () => (face === 'key' && form.provider === KIMI.choice ? kimiPlan(form.plan) : null);

    // The draft as it would be with the open key form in it: what is asked about a key is exactly what would be saved.
    function formDraft() {
        const fields = face === 'key' && provider() ? provider().owned : [];
        const before = fields.map(({ stateKey }) => [stateKey, state[stateKey]]);
        for (const { stateKey } of fields) state[stateKey] = form[stateKey];
        try { return env.draft(); } finally { for (const [key, value] of before) state[key] = value; }
    }

    const agents = createAgentsStep({ ...env.agentsOptions,
        nameOf: (harness, label) => (harness === 'codex' ? planName('codex') : label), here,
        omit: () => { const way = env.thinking(); return way?.kind === 'subscription' ? harnessOf(way.source) : ''; },
        loginWords: (active, name, payload) => loginWaitWords(active, { name, statusPayload: payload }),
        loginView: (active, facts) => sheetLoginHtml(active, { ...facts, nowMs: facts.now, inline: face !== 'login' }),
        onLogin: () => { if (!destroyed) followLogin(); } });
    const keyChecks = createKeyChecks({ root, providerFields: FIELDS, saved, draft: formDraft, elsewhere: initial.ownAddressKinds,
        forms: [{ kind: KIMI.choice, provider: KIMI.title, id: 'signin-kimiKey', typed: () => (kimi() ? form.kimiKey : ''), ask: () => listModels(),
            placeholder: kimiFormCard(PROVIDER_CARDS.find(({ kind }) => kind === SERVER), KIMI_CODE).fields.find(({ rowField }) => rowField === 'api_key').placeholder }],
        changed: () => { if (!destroyed) env.sync(); },
        moved(source, target, key) {
            const [old, next] = [source, target].map((kind) => PROVIDERS.find((entry) => entry.kind === kind));
            if (old) form[old.key.stateKey] = state[old.key.stateKey] ?? ''; else form.kimiKey = '';
            if (next) form[next.key.stateKey] = key; else Object.assign(form, { kimiKey: key, plan: KIMI_CODE.profile, kimiModel: '' });
            form.provider = target;
            forgetServer();
            turn('key');
            if (next) keyChecks.ask(target);
        } });
    const local = createLocalRun({ offered: Boolean(bootstrap.supportsLocalRuntimeControls), changed: () => { if (!destroyed) followLocal(); } });

    // ---- Who thinks -----------------------------------------------------------------------------------------------
    const sources = () => env.facts().sources;
    // ONE place says which program may think for Ouroboros himself: ChatGPT's, and any other whose models the engine offers
    // here (Claude Code's, once the owner turned that on in Settings). Every other signs in as a helper.
    const mayThink = (harness) => harness === 'codex' || sources().some((entry) => entry.credentialHarness === harness);
    const localReady = () => !bootstrap.supportsLocalRuntimeControls || local.serves(modelFile({ source: state.localSource, filename: state.localFilename }));
    function inside() {  // whoever thinks can answer now
        const way = env.thinking();
        return way?.state === 'ready' && (way.kind !== 'local' || localReady());
    }
    const localWay = () => state.way?.kind === 'local';

    /** Why the way that thinks is not confirmed, `{ text, silent }` (`silent`: nobody answered); null for one that is, or
     *  that was here before this run. */
    function untried() {
        const way = state.way;
        if (server.untried && server.untried.source === way?.source) return server.untried;
        const said = way?.kind === 'key' && !way.source.startsWith(SERVER) ? keyChecks.about(way.source) : null;
        return said && said.state !== 'works' ? said : null;
    }

    /** Before another way takes over: the one that thinks now is held with what it had typed, so that a way that fails or is
     *  left again loses nothing. Several tries in a row keep the last one that worked. */
    function remember() {
        if (!inside()) return;
        const keys = [...FIELDS.map(({ stateKey }) => stateKey), 'connections', ...LOCAL_KEYS];
        held = { way: state.way && { kind: state.way.kind, source: state.way.source, name: state.way.name, model: state.way.model },
            typed: Object.fromEntries(keys.map((key) => [key, state[key]])) };
    }
    async function thinkAsBefore() {
        const back = held;
        held = null;
        if (back) Object.assign(state, back.typed);
        await env.think(back?.way || null);
    }

    // ---- The faces ------------------------------------------------------------------------------------------------
    /** Show another face. The new one takes the focus: its title, or the field to fill where no keyboard would jump up. */
    function turn(next, { origin, said = '', move = 'rise' } = {}) {
        menu?.close();
        if (next === 'in' && inside()) held = null;
        if (origin) from = origin;
        note = said;
        face = next;
        if (state.currentStep !== 'accounts') return env.sync();  // an answer that came while another step stands
        env.repaint(move);
        const field = ['key', 'server'].includes(next) && document.documentElement?.dataset?.pointer !== 'coarse' && root.querySelector('[data-first]');
        (field || root.querySelector('.step-title'))?.focus?.({ preventScroll: true });
        return undefined;
    }

    function homeHtml() {
        const way = inside() ? env.thinking() : null;
        const copy = way ? fmt('{name} thinks for me now. Pick another way or go back.', { name: way.name })
            : here() ? fmt('I live on this computer, do the work you give me and remember what we did.') : fmt('I live on this server, do the work you give me and remember what we did.');
        return `${hello(fmt('Hi, I’m Ouroboros.'), copy)}<div class="sheet-act">
            ${press('Continue with ChatGPT', 'data-sign-in="codex"', { primary: true })}${press('Continue with Claude Code', 'data-sign-in="claude"')}
            <p class="sheet-note signin-note" role="status" data-i18n-fmt>${escapeHtml(note || fmt('ChatGPT is enough to start, no key needed. Claude Code runs my helpers.'))}</p>
            <div class="signin-alt"><span class="sheet-note">No plan?</span>${keyDoor(false)}${localDoor(false)}</div></div>`;
    }
    const keyDoor = (big) => press('API key', 'data-turn="key"', { icon: fluentIcon('key', big ? 18 : 16), big });
    const localDoor = (big) => press('Local model', 'data-turn="local"', { icon: controlIcon('monitor', big ? 18 : 16), big });

    // Signed in, and still nobody to think: what the program is good for, and the three ways that are left.
    const helpersHtml = () => `${hello(fmt('{name} can run my helpers.', { name: state.agentsConnected.some((harness) => harness !== 'claude') ? nameOf(state.agentsConnected.find((harness) => harness !== 'claude')) : 'Claude' }), fmt('It’s signed in. To think myself I need ChatGPT, a key or a local model.'))}
        <div class="sheet-act">${press('Continue with ChatGPT', 'data-sign-in="codex"', { primary: true })}${keyDoor(true)}${localDoor(true)}</div>`;

    // The controller paints the sign-in into its host; until it has something to show the line under it says what is awaited.
    const loginHtml = () => `<div id="agents-login-host" class="signin-login"></div>
        <div class="signin-login signin-soon"><h2 class="step-title" data-i18n-fmt>${escapeHtml(fmt('Sign in to {name}', { name: nameOf(signing) }))}</h2><div class="sheet-act">${waitHtml(fmt('Getting the sign-in ready'))}</div></div>`;

    const accountsHtml = () => `${hello(fmt('Which {name} account?', { name: nameOf(signing) }), fmt('These are saved here and need a new sign-in.'))}
        <div class="sheet-act">${choosing.map((id, index) => press(`<span data-i18n-authored>${escapeHtml(id)}</span>`, `data-account="${escapeHtml(id)}"`, { primary: index === 0 })).join('')}${press('Another account', 'data-account=""')}</div>`;

    // Signed in; whether that plan lists a model for him is asked now, and "You're in." waits for the answer.
    let settling = false, asked = '';  // a fresh sign-in whose account the next read brings; the state this face was drawn for
    function askingHtml() {
        const way = env.thinking(), name = way?.name || nameOf(signing);
        asked = way?.state || '';
        if (!settling && way?.choices) return `${hello(fmt('Which model should I think with?'), fmt('Your {name} plan offers these.', { name }))}
            <div class="sheet-act">${way.choices.map(([value, label]) => press(`<span data-i18n-authored>${escapeHtml(label)}</span>`, `data-model-pick="${escapeHtml(value)}"`)).join('')}</div>`;
        if (settling || way?.state !== 'failed') return `${hello(fmt('Signed in to {name}.', { name }), fmt('One more look before I can start.'))}<div class="sheet-act">${waitHtml(fmt('Asking which models your plan has'))}</div>`;
        return `<span class="signin-alert">${fluentIcon('warning', 22)}</span>${hello(fmt('I can’t think with {name} yet', { name }), way.error)}
            <div class="sheet-act"><p class="sheet-note">Nothing is lost.</p>${press('Try again', 'data-again', { primary: true, icon: fluentIcon('arrow-clockwise', 18, 'regular') })}${press('Pick another way', 'data-other')}</div>`;
    }

    const kimiMembership = (source) => (state.connections || []).some((row) => `${row.kind}@${row.name}` === source && kimiRowPlan(row) === KIMI_CODE);
    const WORK = { subscription: 'Thinks for me and my helpers', key: 'Thinks for me, paid by use', server: 'Thinks for me, on your server', local: 'Thinks for me, free' };
    const helps = (way) => way?.kind !== 'subscription' || agents.helps(harnessOf(way.source));
    function inHtml() {
        const way = env.thinking() || {}, ready = inside(), open = ready && untried();
        const waits = (way.state === 'reading' && !way.unread) || (way.kind === 'local' && (under() || local.now.step === 'other'));
        const title = open ? (way.kind === 'server' ? fmt('Your server is saved.') : fmt('Your key is saved.')) : ready ? fmt('You’re in.') : waits ? fmt('One moment.')
            : way.unread ? fmt('I could not check {name}.', { name: way.name }) : fmt('I can’t think right now.');
        const reason = open ? open.text.replace(/[.\s]+$/, '') : '';
        const copy = open ? (!reason ? fmt('It is not tried yet. You can go on.') : open.silent ? fmt('{reason}, so it is not tried yet. You can go on.', { reason }) : fmt('{reason}. You can go on.', { reason }))
            : way.unread ? fmt('It stays as it was, and you can go on.') : ready ? (way.kind === 'local' ? (here() ? fmt('I think right on this computer now. That’s enough to start.') : fmt('I think right on this server now. That’s enough to start.'))
            : fmt('I think with {name} now. That’s enough to start.', { name: way.name }))
            : way.kind === 'local' ? localWords() : waits ? fmt('Asking {name}.', { name: way.name }) : way.error || '';
        const word = !ready ? '' : way.kind === 'subscription' ? 'Signed in' : way.kind === 'local' ? 'Ready'
            : open ? '' : (way.source || '').startsWith(SERVER) ? (server.stands === way.source ? (way.kind === 'server' ? 'It answers' : 'Key works') : '')
                : keyChecks.about(way.source) ? 'Key works' : 'Key saved';
        return `${hello(title, copy)}
            <div class="sheet-row signin-who" data-who="${escapeHtml(way.kind || '')}"><span class="signin-words"><b data-i18n-authored>${escapeHtml(way.name || '')}</b><small>${kimiMembership(way.source) ? 'Thinks for me, on your membership' : helps(way) ? WORK[way.kind] || '' : 'Thinks for me'}</small></span>${
            word ? readyHtml(word) : way.unread ? '<button type="button" class="btn btn-default" data-again>Try again</button>' : ''}<button type="button" class="btn btn-ghost" data-turn="home">Change</button></div>
            <section class="signin-helpers" aria-labelledby="signin-also"><h3 id="signin-also">My helpers can use your other plans too<small>Optional</small></h3>
                <div id="agents-status-row" class="wizard-access-row" hidden><div id="agents-status-note" class="wizard-inline-note agent-service-note"></div>
                    <button id="agents-retry" class="btn btn-default" type="button" hidden>Try again</button></div>
                <div id="agents-family-list" class="agent-family-list"></div><div id="agents-login-host"></div></section>`;
    }
    // ---- A key ----------------------------------------------------------------------------------------------------
    function keyHtml() {
        const plan = kimi(), entry = provider();
        const title = plan ? KIMI.title : entry.title;
        const pill = `<button type="button" class="btn btn-default signin-provider" data-provider aria-haspopup="menu" aria-expanded="false"><span data-i18n-skip>${escapeHtml(title)}</span>${controlIcon('chevron', 14)}</button>`;
        const start = hello(fmt('Use an API key'), plan ? fmt('Kimi has two plans, each with a key of its own.') : fmt('You pay the provider for what I use.'));
        if (plan) {
            return `${start}<div class="sheet-act signin-form"><div class="signin-key">${pill}
                <input id="signin-kimiKey" class="ui-control" type="password" data-form="kimiKey" data-first aria-label="${escapeHtml(fmt('{provider} key', { provider: title }))}" placeholder="${savedKimi(plan) ? 'Saved. Paste another to replace it' : 'Paste your key'}" value="${escapeHtml(form.kimiKey)}" autocomplete="off" spellcheck="false"></div>
                ${keyCheckHtml('signin-kimiKey')}<div class="signin-fields">${kimiPlanHtml(plan, { id: 'signin-kimi-plan' })}${modelHtml('kimiModel')}</div>${serverSaidHtml()}${press('Use this key', 'data-use="server"', { primary: true })}</div>`;
        }
        const { key } = entry, fixed = (field) => checkerReads(bootstrap.deployment, field.settingKey);
        const why = checkerFieldsNote(entry.fields.filter(fixed).map(({ label }) => label));
        return `${start}<div class="sheet-act signin-form"><div class="signin-key">${pill}
            <input id="${escapeHtml(key.id)}" class="ui-control" type="password" data-form="${escapeHtml(key.stateKey)}" data-first aria-label="${escapeHtml(key.label)}" placeholder="Paste your key" value="${escapeHtml(form[key.stateKey])}" autocomplete="off" spellcheck="false"${fixed(key) ? ' readonly' : ''}></div>
            <div class="signin-said">${keyCheckHtml(escapeHtml(key.id))}<p class="sheet-note" data-key-hint>I check it with one short request the moment you paste it.</p></div>
            <div class="signin-fields">${keyChoices.html(key.settingKey)}${entry.fields.filter((field) => field !== key).map((field) => providerFieldHtml(field, { value: form[field.stateKey], fixed: fixed(field) ? why : '' })).join('')}
                ${fixed(key) && why ? `<p class="sheet-note" data-checker-field="1">${escapeHtml(why)}</p>` : ''}${key.group === 'more' && key.note ? `<p class="sheet-note">${escapeHtml(key.note)}</p>` : ''}</div>
            ${press('Use this key', 'data-use="key"', { primary: true })}<p class="sheet-note" data-tone="error" data-key-error role="alert" hidden></p>${savedKeysHtml()}</div>`;
    }
    // The keys saved here under names of their own (Settings has several of one provider): any of them may think.
    const savedKeys = () => apiConnections(env.draft(), contract.providerProfiles || {}).filter((key) => !key.builtin && key.kind !== SERVER && key.enabled && key.configured
        && key.id !== env.thinking()?.source);
    const savedKeysHtml = () => (savedKeys().length ? `<div class="signin-saved"><p class="sheet-note">Saved here already</p>${savedKeys().map(({ id, label }) =>
        press(`<span data-i18n-authored>${escapeHtml(label)}</span>`, `data-saved-key="${escapeHtml(id)}"`, { big: false })).join('')}</div>` : '');
    async function useSaved(id) {
        const key = savedKeys().find((each) => each.id === id);
        if (!key) return undefined;
        remember();
        const { ok, error } = await env.think({ kind: 'key', source: key.id, name: key.label });
        if (destroyed || face !== 'key') return undefined;
        return ok ? turn('in') : keyError(error);
    }
    // What this provider needs is filled: a key, or the other way in it has (GigaChat's name and password).
    const complete = (entry) => apiConnections(formDraft(), contract.providerProfiles || {}).some(({ id, configured }) => id === entry.kind && configured);

    async function useKey() {
        const entry = provider();
        if (!entry || !complete(entry) || keyChecks.refusal()) return env.sync();
        const region = entry.fields.find(({ settingKey }) => settingKey === 'MINIMAX_REGION');
        if (region && trim(form[region.stateKey]) && !['global_en', 'cn_zh'].includes(trim(form[region.stateKey]).toLowerCase())) return keyError(fmt('MiniMax Region must be global_en or cn_zh.'));
        // The press waits for an answer still out and then goes on by itself; an edit or Back takes it back.
        if (keyChecks.holds(() => { void useKey(); })) return env.sync();
        remember();
        for (const { stateKey } of entry.owned) state[stateKey] = form[stateKey];
        const { ok, error } = await env.think({ kind: 'key', source: entry.kind, name: entry.title });
        if (destroyed || face !== 'key') return undefined;
        return ok ? turn('in') : keyError(error);
    }
    const keyError = (words) => { const line = root.querySelector('[data-key-error]'); if (line) Object.assign(line, { textContent: words, hidden: !words }); };

    // ---- A server of the person's own, and a Kimi key: one named connection each -----------------------------------
    const modelHtml = (name) => inputHtml(name, 'Model', 'text', form[name], { placeholder: 'The model’s name', more: ' list="signin-models"',
        note: '<span data-models-said></span>' }) + `<datalist id="signin-models">${server.models.map((id) => `<option value="${escapeHtml(id)}"></option>`).join('')}</datalist>`;
    const serverSaidHtml = () => `<div class="signin-said"><p class="ui-status" data-server-said role="status" hidden></p>
        <label class="signin-consent" data-server-consent hidden><input class="ui-checkbox" type="checkbox" data-consent${form.consent ? ' checked' : ''}> <span>Send to it anyway. A server that does not say which program it runs may shorten a long conversation without telling.</span></label></div>`;
    const serverHtml = () => `${hello(fmt('Use your own server'), fmt('Any server that speaks OpenAI’s language: Ollama, LM Studio, vLLM and others.'))}
        <div class="sheet-act signin-form"><div class="signin-fields">${inputHtml('url', 'Address', 'url', form.url, { placeholder: 'http://localhost:11434/v1', more: ' data-first' })}
            ${inputHtml('serverKey', 'Key', 'password', form.serverKey, { placeholder: 'Only if it asks for one' })}${modelHtml('serverModel')}</div>
        ${serverSaidHtml()}${press('Use this server', 'data-use="server"', { primary: true })}</div>`;

    // The connection the open form describes. An address the install already holds keeps its name and its saved key, and a
    // Kimi key it holds serves while no other is typed.
    const savedKimi = (plan) => connectionRows(state.connections || []).find((row) => row.kind === SERVER && row.profile === plan.profile && row.api_key);
    function serverRow() {
        const plan = kimi(), rows = connectionRows(state.connections || []);
        const url = plan ? plan.baseUrl : address(), key = trim(plan ? form.kimiKey : form.serverKey);
        const known = plan ? !key && savedKimi(plan) : rows.find((row) => row.kind === SERVER && !row.profile && trim(row.base_url).replace(/\/+$/, '') === url);
        let host = '';
        try { host = new URL(url).host; } catch { /* `serverProblem` says it */ }
        const label = plan ? plan.label : host;
        const own = known || rows.find((row) => plan && row.name?.endsWith(`-${suffix}`) && row.profile === plan.profile);
        return { ...(own || {}), kind: SERVER, name: own?.name || connectionNameFor(label, rows.filter((row) => row.kind === SERVER).map((row) => row.name), plan ? suffix : ''),
            label: own?.label || label, base_url: url, ...(key ? { api_key: key } : {}), ...(plan ? { profile: plan.profile } : {}),
            ...(form.consent && server.offersConsent ? { continue_unconfirmed: url } : {}) };
    }
    const model = () => trim(kimi() ? form.kimiModel : form.serverModel);
    function serverProblem() {
        const plan = kimi(), row = serverRow();
        if (!/^https?:\/\/[^/\s]+/i.test(row.base_url)) return fmt('Start the address with http:// or https://.');
        if (plan && !row.api_key) return fmt('Paste your key first.');
        return model() ? '' : fmt('Name the model I should use.');
    }
    // Key, permission, list, model and answer belong to one address: another one, once it is typed, starts clean.
    function settle() {
        const before = server.at, key = trim(form.serverKey);
        if (kimi() || before === address()) return;
        forgetServer();
        server.at = address();
        if (!before) return;
        Object.assign(form, { serverKey: '', serverModel: '', consent: false });
        for (const name of ['serverKey', 'serverModel']) if (el(`signin-${name}`)) el(`signin-${name}`).value = '';
        const consent = root.querySelector('[data-consent]');
        if (consent) consent.checked = false;
        if (key) server.said = { tone: 'muted', text: fmt('This is another address. If it asks for a key, enter it again.'), ok: false };
        paintServer();
    }
    // An address is worth a question once it is whole; the list only helps to name the model and nothing waits for it.
    async function listModels() {
        settle();
        if (kimi() && keyChecks.refusal()) return;  // whose key it is comes first
        const row = serverRow();
        const body = { baseUrl: row.base_url, apiKey: row.api_key || '', connection: row.name }, asked = JSON.stringify(body);
        if (asked === server.listed || !/^https?:\/\/[^/\s]+/i.test(row.base_url) || (row.profile && !row.api_key)) return;
        Object.assign(server, { listed: asked, models: [], windows: {}, words: '' });
        modelsSaid(fmt('Looking for its models'));
        let words = '';
        try {
            const data = await fetchJson('/api/openai-compatible/models', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: asked, cache: 'no-store' });
            if (server.listed !== asked) return;
            server.models = (data.models || []).map(trim).filter(Boolean).sort();
            server.windows = data.windows || {};
            words = server.models.length > 1 ? fmt('Pick one of its {n} models or type a name.', { n: server.models.length }) : server.models.length ? fmt('It lists this one.') : fmt('It lists none. Type the name.');
        } catch { words = fmt('It did not list its models. Type the name.'); }
        if (server.listed !== asked || destroyed) return;
        const list = el('signin-models'), name = kimi() ? 'kimiModel' : 'serverModel', input = el(`signin-${name}`);
        if (!list || !input) return;
        list.innerHTML = server.models.map((id) => `<option value="${escapeHtml(id)}"></option>`).join('');
        if (server.models.length === 1 && !trim(form[name])) input.value = form[name] = server.models[0];
        server.words = words;
        sayModel();
        paintServer();
    }
    const modelsSaid = (words, tone = '') => { const line = root.querySelector('[data-models-said]'); if (line) { line.textContent = words; line.dataset.tone = tone; } };
    // Under the name: the window its server states, where that is too small for him; else what is known of the list.
    function sayModel() {
        const small = smallMainWindow(server.windows[model()]);
        modelsSaid(small || server.words || '', small ? 'warn' : '');
    }

    /** Ask the server once whether it answers, then use it. Where no answer came the same button uses it all the same: the
     *  conversation may still work. A refusal says what to do, and the next press asks again. */
    async function useServer() {
        settle();
        if (server.busy) return;
        const problem = serverProblem(), row = serverRow(), plan = kimi();
        if (problem) { server.said = { tone: 'danger', text: problem }; return void paintServer(); }
        if (plan && keyChecks.refusal()) return void env.sync();
        const overrides = { base_url: row.base_url, api_key: row.api_key || '', ...(row.profile ? { profile: row.profile } : {}),
            ...(row.continue_unconfirmed ? { continue_unconfirmed: row.continue_unconfirmed } : {}) };
        const asked = JSON.stringify([row.name, overrides]);
        if (server.asked !== asked || !server.said || server.said.held) {
            const run = ++server.run;
            Object.assign(server, { asked, busy: true, said: { wait: true, text: plan ? fmt('Asking {name}', { name: plan.title }) : fmt('Asking your server') } });
            env.sync();
            let said;
            try {
                said = serverSaid(await apiClient.providerTest({ provider_id: SERVER, connection: row.name, overrides, connections_if_unchanged: initial.connections_if_unchanged }), row, plan);
            } catch (error) { said = { tone: 'danger', text: providerTestNetworkErrorStatus(error), ok: false, held: error?.status === 400, silent: true }; }
            if (destroyed || run !== server.run) return;
            Object.assign(server, { busy: false, said });
            if (said.code === CONSENT_CODE) server.offersConsent = true;
            if (!said.ok) return void env.sync();
        }
        const { said } = server, source = `${SERVER}@${row.name}`, chosen = model();
        remember();
        state.connections = [...connectionRows(state.connections || []).filter(({ kind, name }) => kind !== SERVER || name !== row.name), row];
        Object.assign(server, { stands: said.ok ? source : '', untried: said.ok ? null : { source, text: said.text, silent: said.silent } });
        const { ok, error } = await env.think({ kind: plan ? 'key' : 'server', source, name: row.label, model: `${source}::${chosen}` });
        if (destroyed || !['key', 'server'].includes(face)) return;
        if (ok) turn('in'); else { server.said = { tone: 'danger', text: error }; paintServer(); }
    }
    // What a Test's answer says here; `held`: it was refused for a reason the person can mend, so it is no way to go on.
    function serverSaid(answer, row, plan) {
        const said = { ...testVerdict(answer), ok: answer?.ok === true }, wrong = wrongKey(answer);
        if (said.ok) return said;
        const silent = ['Could not reach provider', 'Timed out'].includes(answer?.error);
        const text = said.code === CONSENT_CODE ? fmt('It does not say which program it runs, so I sent it nothing yet. Allow it below, or use another server.')
            : wrong ? (plan ? fmt('{provider} rejected this key. Copy it again or clear it.', { provider: plan.title })
                : row.api_key ? fmt('This server rejected the key. Check it and try again.') : fmt('This server asks for a key.'))
                : answer?.error === 'Could not reach provider' ? (plan ? fmt('Could not reach {provider}', { provider: plan.title }) : fmt('Nothing answers at this address.')) : said.text;
        return { ...said, text, silent, held: Boolean(said.code) || wrong };
    }
    function paintServer() {
        const line = root.querySelector('[data-server-said]'), use = root.querySelector('[data-use="server"]');
        if (!line) return;
        const { said } = server;
        line.hidden = !said;
        line.dataset.tone = said?.tone || 'muted';
        if (said?.wait) line.innerHTML = waitHtml(said.text); else line.textContent = said?.text || '';
        const consent = root.querySelector('[data-server-consent]');
        if (consent) consent.hidden = !server.offersConsent;
        if (use) {
            use.disabled = server.busy || Boolean(kimi() && (!serverRow().api_key || keyChecks.refusal()));
            use.firstElementChild.textContent = server.asked && said && !said.ok && !said.held && !said.wait && !serverProblem() ? fmt('Use it anyway') : kimi() ? fmt('Use this key') : fmt('Use this server');
        }
    }

    // ---- A model on this computer ---------------------------------------------------------------------------------
    const nameOf = (harness) => (harness === 'codex' ? planName('codex') : planName(harness, sources()));
    const gb = (value) => (Number.isInteger(value) ? String(value) : value.toFixed(1));
    // The memory was measured at one window; a model that opens at a larger one holds no less.
    function sizeWords({ fileGb, memoryGb, memoryContextLength, contextLength }) {
        const size = fmt('{size} GB to download', { size: gb(fileGb) });
        if (!memoryGb) return size;
        const more = memoryContextLength < contextLength;
        return `${size} · ${more ? fmt('at least {size} GB of memory', { size: Math.floor(memoryGb) }) : fmt('{size} GB of memory', { size: gb(memoryGb) })}`;
    }
    const presetOf = (file) => PRESETS.find(([, preset]) => preset.filename === file) || [];
    function localWords(file = modelFile({ source: state.localSource, filename: state.localFilename })) {
        const { step, share, text } = local.at(file), size = presetOf(file)[1]?.fileGb;
        if (step === 'installing') return fmt('Installing what runs it');
        if (step === 'downloading') return share === null || !size ? fmt('Downloading') : fmt('{done} of {all} GB', { done: (share * size).toFixed(1), all: gb(size) });
        if (step === 'loading') return fmt('Loading into memory');
        if (step === 'starting') return fmt('Getting ready');
        if (step === 'stopping') return fmt('Stopping');
        return text || (step === 'ready' ? fmt('Running here now') : fmt('It is not running.'));
    }
    const going = ({ step }) => ['starting', 'installing', 'downloading', 'loading'].includes(step);
    const under = () => going(local.now);
    // A model's row says what the host does with that very file, whoever asked for it, and holds what can be done now:
    // get it, let it think, stop it.
    function localRow(id, name, words, file) {
        const now = local.at(file), { step, share } = now, on = going(now), failed = step === 'failed', bar = step === 'downloading' && share !== null;
        const thinks = env.thinking()?.kind === 'local' && modelFile({ source: state.localSource, filename: state.localFilename }) === file;
        const said = localWords(file), idle = !step || failed;
        const small = on || step === 'stopping' ? (bar ? `<small>${escapeHtml(said)}</small>` : waitHtml(said))
            : `<small${failed ? ' data-tone="error" role="alert"' : ''}>${escapeHtml(step === 'ready' && !thinks || failed ? said : words)}</small>`;
        const update = failed && local.outdated;
        const buttons = idle ? (update ? '<button type="button" class="btn btn-default" data-local-update>Update</button>'
            : `<button type="button" class="btn btn-default" data-get="${escapeHtml(id)}"${local.stoppable || under() || local.now.step === 'stopping' ? ' disabled' : ''}>${failed ? 'Try again' : 'Get'}</button>`)
            : step === 'stopping' ? '' : `${thinks ? (step === 'ready' ? readyHtml('Ready') : '') : '<button type="button" class="btn btn-default" data-local-use>Use it</button>'}<button type="button" class="btn btn-ghost" data-stop>Stop</button>`;
        return `<div class="sheet-row" data-model="${escapeHtml(id)}"${on ? ' data-going' : ''}><span class="signin-words"><b data-i18n-skip>${escapeHtml(name)}</b>${small}</span>${
            bar ? `<span class="signin-bar" role="progressbar" aria-label="Download" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(share * 100)}"><i style="width:${(share * 100).toFixed(1)}%"></i></span>` : ''}${buttons}</div>`;
    }
    function localRowsHtml() {
        const { wanted, running } = local, { step, text, detail } = local.now;
        const others = [wanted && ['custom', modelFile(wanted)], running && ['running', modelFile(running)]].filter((row) => row && !presetOf(row[1])[0]);
        const rows = `${PRESETS.map(([id, preset]) => localRow(id, preset.label.split(' ')[0], sizeWords(preset), preset.filename)).join('')}${
            others.map(([id, file]) => localRow(id, file, '', file)).join('')}`;
        // What runs here and is in no row (a download somebody else began, a server its Stop could not end) is stopped here.
        const loose = local.stoppable && !rows.includes('data-stop');
        return `${rows}${loose ? `<div class="signin-other"><p class="sheet-note">${step === 'other' ? 'Another model is being started here.' : 'A model is still running here.'
            }</p><button type="button" class="btn btn-ghost" data-stop>Stop</button></div>` : ''}${
            !wanted && text ? `<p class="sheet-note" data-tone="error" role="alert">${escapeHtml(text)}</p>` : ''}${
            detail ? `<details class="ui-disclosure"><summary>Details</summary><pre class="ui-result-details" data-i18n-skip>${escapeHtml(detail)}</pre></details>` : ''}`;
    }
    function localHtml() {
        const custom = !(bootstrap.localPresets || {})[form.localPreset] && trim(form.localSource);
        return `${here() ? hello(fmt('Run a model on this computer'), fmt('Nothing to pay, nothing leaves this computer. It thinks slower and needs memory.'))
            : hello(fmt('Run a model on this server'), fmt('Nothing to pay, nothing leaves this server. It thinks slower and needs memory.'))}
            <div class="sheet-act signin-local"><div class="signin-models" data-models>${localRowsHtml()}</div>
            <details class="ui-disclosure signin-file"${custom ? ' open' : ''}><summary>Use a file or repository</summary><div class="signin-fields">${
            FILE_FIELDS.map(([name, label, type, placeholder, help]) => inputHtml(name, label, type, custom || !['localSource', 'localFilename'].includes(name) ? form[name] : '', { placeholder, note: help })).join('')}
                <p class="sheet-note" data-tone="error" data-file-said role="alert" hidden></p><button type="button" class="btn btn-default" data-get="custom">Start it</button></div></details>
            ${press('I already run a model server', 'data-turn="server"', { icon: controlIcon('server', 16), big: false, ghost: true })}</div>`;
    }
    function fileProblem(typed) {
        const source = trim(typed.localSource);
        if (!source) return fmt('Name a file or a repository first.');
        if (source.includes('/') && !isLocalFilesystemSource(source) && !trim(typed.localFilename)) return fmt('A repository also needs the name of its file.');
        if (!Number.isInteger(Number(typed.localContextLength)) || Number(typed.localContextLength) <= 0) return fmt('The context length is a whole number above zero.');
        return Number.isInteger(Number(typed.localGpuLayers)) ? '' : fmt('GPU layers are a whole number.');
    }

    /** Start `id` here and let it think: the other steps stay open while it comes, and Start waits for it. */
    async function get(id) {
        const preset = (bootstrap.localPresets || {})[id];
        const wanted = preset ? { localPreset: id, localSource: preset.source, localFilename: preset.filename, localContextLength: preset.contextLength,
            localGpuLayers: -1, localChatFormat: preset.chatFormat || '' } : { ...Object.fromEntries(LOCAL_KEYS.map((key) => [key, form[key]])), localPreset: 'custom' };
        const problem = fileProblem(wanted), line = root.querySelector('[data-file-said]');
        if (line) Object.assign(line, { textContent: preset ? '' : problem, hidden: Boolean(preset) || !problem });
        if (problem) return;
        const run = bootstrap.supportsLocalRuntimeControls && local.start({ source: trim(wanted.localSource), filename: trim(wanted.localFilename), port: saved.LOCAL_MODEL_PORT,
            n_gpu_layers: trim(wanted.localGpuLayers) === '' ? -1 : Number(wanted.localGpuLayers), n_ctx: Number(wanted.localContextLength), chat_format: trim(wanted.localChatFormat) });
        await thinkLocal(wanted);
        if (!run && !destroyed && face === 'local') return void turn('in');
        env.sync();
    }
    function thinkLocal(fields) {
        remember();
        Object.assign(state, fields);
        const file = modelFile({ source: fields.localSource, filename: fields.localFilename });
        return env.think({ kind: 'local', source: 'local', name: presetOf(file)[1]?.label.split(' ')[0] || file });
    }
    /** Let the model think that runs here or is on its way already: as it was asked for, else as it is saved, else as the
     *  host names it. */
    async function useLocal(file) {
        const body = [local.wanted, local.running].find((each) => each && modelFile(each) === file);
        if (!body) return;
        const [id, preset] = presetOf(file), known = modelFile({ source: initial.localSource, filename: initial.localFilename }) === file;
        local.adopt(body);
        await thinkLocal(known ? Object.fromEntries(LOCAL_KEYS.map((key) => [key, initial[key]]))
            : { localPreset: id || 'custom', localSource: preset?.source || body.source, localFilename: preset ? file : body.filename || '', localContextLength: preset?.contextLength || body.n_ctx || form.localContextLength,
                localGpuLayers: body.n_gpu_layers ?? -1, localChatFormat: preset?.chatFormat || body.chat_format || '' });
        if (!destroyed && face === 'local' && inside()) turn('in'); else env.sync();
    }
    async function updateRuntime() {
        const versions = local.outdated, body = local.wanted;
        if (!versions || (versions.installed && !(await openConfirmDialog({ ...UPDATE_QUESTION, bodyParams: versions })))) return;
        if (!destroyed && local.wanted === body) void local.start(body, { update: true });
    }
    async function stopLocal() {
        const mine = localWay();
        const stopped = local.stop();
        if (mine) await thinkAsBefore();
        await stopped;
        env.sync();
    }
    let lastStep = '';
    function followLocal() {
        const { step } = local.now;
        // The way arrived while its own face stood: the person sees it work. Anywhere else the rail says it.
        if (step === 'ready' && lastStep !== 'ready' && localWay() && inside() && face === 'local' && state.currentStep === 'accounts') { lastStep = step; return turn('in'); }
        lastStep = step;
        if (starting && !under()) { const go = starting; starting = null; go(); }
        return env.sync();
    }
    let starting = null;  // the Start that was pressed while the model was on its way: it goes on by itself

    // ---- A sign-in through a program ------------------------------------------------------------------------------
    // The account of a sign-in that could not be confirmed at once may come with a later read.
    function helperArrived() {
        const active = agents.login;
        if (!active?.verdict || !isIn(active.harness)) return;
        if (face === 'login') { if (active.harness === signing) void arrived(); } else void agents.leaveLogin();
    }
    const isIn = (harness) => (harness === 'codex' ? state.modelsConnected : state.agentsConnected).includes(harness);
    /** One of the two big buttons. A plan that is signed in already answers at once. */
    async function signIn(harness) {
        signing = harness;
        const origin = face === 'helpers' ? 'helpers' : 'home';
        if (isIn(harness)) return void arrived();
        turn('login', { origin });
        // Before the first read of the accounts nobody knows whether one is signed in: a new sign-in for it would be a second.
        if (!agents.accountsKnown && agents.reads?.accounts === 'unread') await agents.refreshStatus();
        if (destroyed || face !== 'login' || signing !== harness) return;
        if (isIn(harness)) return void arrived();
        const { profile, choices, newAccount } = agents.pressOf(harness);
        const open = (choices || []).filter((choice) => !choice.disabled).map(({ id }) => id);
        if (open.length && !newAccount) { choosing = open; return void turn('accounts', { origin }); }
        void agents.signIn(harness, profile);
    }

    /** `signing` is signed in: he thinks with it, or it is a helper and he still needs a mind of his own. */
    let arriving = '', arrival = 0;  // the family whose arrival is being settled; a way back takes it over
    async function arrived(model = '') {
        if (arriving === signing) return;
        const harness = arriving = signing, mine = ++arrival;
        try {
            // What the engine offers may have come with this very sign-in.
            if (!mayThink(harness) && (face === 'login' || !sources().length)) await env.readSources();
            if (destroyed || mine !== arrival) return;
            if (!mayThink(harness)) return void turn(inside() ? 'in' : 'helpers');
            const source = sources().find((entry) => entry.credentialHarness === harness)?.id || harness;
            remember();
            settling = true;
            const going = env.think({ kind: 'subscription', source, name: planName(source, sources()), ...(model && { model }) });
            turn('asking', { origin: 'home' });
            await going;
            // The read that crossed the sign-in may still be without its account: one more says it.
            if (mine === arrival && !state.modelsConnected.includes(harness)) await agents.refreshStatus();
        } finally {
            if (mine === arrival) { settling = seen = false; arriving = ''; }
            if (!destroyed && agents.login?.verdict?.kind === 'success') void agents.leaveLogin();
        }
        if (mine === arrival) settleAsking();
    }
    const noArrival = () => { arrival += 1; arriving = ''; settling = seen = false; };
    // The answer may come a read later than the sign-in: the face follows whatever is true now.
    function settleAsking() {
        if (destroyed || face !== 'asking') return;
        if (inside()) turn('in'); else if (env.thinking()?.state !== asked) turn('asking', { move: '' });
    }

    let seen = false;  // the sign-in this face was opened for has stood: without it now, its own Close ended it
    function followLogin() {
        const active = agents.login, verdict = active?.verdict?.kind;
        if (face === 'login') {
            if (active?.harness === signing && !seen) {
                seen = true;
                const at = document.activeElement;  // the line that stood here first is gone, the focus goes to what replaced it
                if (!at || at === document.body || at.closest?.('.signin-soon')) el('agents-login-host')?.querySelector('.step-title')?.focus?.({ preventScroll: true });
            }
            if (active?.harness === signing && (verdict === 'success' || (verdict && isIn(signing)))) return void arrived();
            if (!active && seen && !arriving) { seen = false; return void turn(from === 'helpers' ? 'helpers' : 'home'); }
        } else if (verdict === 'success' && isIn(active.harness)) void agents.leaveLogin();  // a helper's row says it from here
        return env.sync();
    }

    /** Back out of a sign-in: it is ended, and the line under the buttons says whether that is certain. */
    async function leaveLogin() {
        const active = agents.login, running = active && !active.verdict && !active.error;
        const back = from === 'helpers' ? 'helpers' : 'home', harness = signing;
        noArrival();
        signing = '';
        turn(back, { said: running ? fmt('Ending the sign-in…') : '' });
        const ended = await agents.leaveLogin();
        if (destroyed || !running || face !== back || signing) return;
        note = ended === 'released' ? fmt('Sign-in cancelled. Nothing changed.')
            : fmt('I could not confirm that the {name} sign-in ended. It may still be open.', { name: nameOf(harness) });
        const line = root.querySelector('.signin-note');
        if (line) line.textContent = note;
    }

    async function otherWay() {
        noArrival();
        await thinkAsBefore();
        if (!destroyed) turn('home');
    }

    // ---- What the core asks ---------------------------------------------------------------------------------------
    const HTML = { home: homeHtml, login: loginHtml, accounts: accountsHtml, asking: askingHtml, helpers: helpersHtml, in: inHtml, key: keyHtml, server: serverHtml, local: localHtml };
    const html = () => HTML[face]();

    function onPress({ target }) {
        const at = (name) => target?.closest?.(`[${name}]`);
        const door = at('data-turn')?.dataset.turn, model = at('data-model')?.dataset.model;
        if (at('data-sign-in')) return void signIn(at('data-sign-in').dataset.signIn);
        if (door === 'home') return void turn('home');
        if (door) return void turn(door, { origin: face });
        if (at('data-account')) { const id = at('data-account').dataset.account; turn('login', { origin: from }); return void agents.signIn(signing, id); }
        if (at('data-again')) { signing = harnessOf(env.thinking().source); return void arrived(); }
        if (at('data-model-pick')) { signing = harnessOf(state.way.source); return void arrived(at('data-model-pick').dataset.modelPick); }
        if (at('data-other')) return void otherWay();
        if (at('data-saved-key')) return void useSaved(at('data-saved-key').dataset.savedKey);
        if (at('data-local-update')) return void updateRuntime();
        if (at('data-local-use')) return void useLocal((bootstrap.localPresets || {})[model]?.filename || modelFile((model === 'custom' ? local.wanted : local.running) || {}));
        if (at('data-provider')) return void openProviders(at('data-provider'));
        if (at('data-use')) return void (at('data-use').dataset.use === 'key' ? useKey() : useServer());
        if (at('data-get')) return void get(at('data-get').dataset.get);
        if (at('data-stop')) return void stopLocal();
        const plan = at('data-kimi-plan-value')?.dataset.kimiPlanValue;
        if (plan && plan !== form.plan) { Object.assign(form, { plan, kimiKey: '', kimiModel: '' }); forgetServer(); turn('key', { move: '' }); }
        return undefined;
    }
    const forgetServer = () => Object.assign(server, { said: null, asked: '', busy: false, run: server.run + 1, models: [], windows: {}, words: '', listed: '', offersConsent: false });
    // A question that is out belongs to the form as it was: an edit or a way out of it retires the answer.
    const dropAsk = () => { if (server.busy) Object.assign(server, { said: null, asked: '', busy: false, run: server.run + 1 }); };

    function openProviders(anchor) {
        if (menu) return menu.close({ restoreFocus: true });
        const popup = document.createElement('div');
        popup.className = 'ui-popup sheet-language-menu signin-providers';
        popup.setAttribute('role', 'menu');
        popup.setAttribute('aria-label', 'Provider');
        const rows = [...PROVIDERS.map(({ kind, title }) => [kind, title]), [KIMI.choice, KIMI.title]];
        for (const [kind, title] of rows) {
            const item = document.createElement('button');
            item.type = 'button';
            item.setAttribute('role', 'menuitemradio');
            item.setAttribute('aria-checked', String(kind === form.provider));
            item.setAttribute('data-i18n-skip', '');
            item.textContent = title;
            item.addEventListener('click', () => { menu?.close(); if (kind !== form.provider) { form.provider = kind; forgetServer(); turn('key', { move: '' }); } });
            popup.append(item);
        }
        document.body.append(popup);
        anchor.setAttribute('aria-expanded', 'true');
        menu = bindMenu(popup, { anchor, align: 'start', onClose: () => { popup.remove(); menu = null; anchor.setAttribute('aria-expanded', 'false'); } });
        return undefined;
    }

    // The one press that opens the page also takes the code along. The copy starts first, while this page still has the
    // focus; the link's own handler opens the page in the same press.
    function openedPage(event) {
        const link = event.target?.closest?.('[data-open-signin]'), active = agents.login;
        if (!link || !active) return;
        const done = (word) => { active.opened = word; if (!destroyed) agents.repaintLogin(); };
        const code = link.hasAttribute('data-with-code') && link.closest('[data-login-card]')?.querySelector('[data-device-code]')?.textContent;
        const copied = code ? copyTextToClipboard(code, { anchor: link }).then(() => 'copied', () => 'open') : Promise.resolve('open');
        // The repaint replaces the link: after the press, not between its two listeners.
        void copied.then((word) => setTimeout(() => done(word), 0));
    }

    function mount(body) {
        // The body outlives its faces; each listener is bound once to what this face put into it.
        const act = [...body.children];
        for (const node of act) node.addEventListener('click', onPress);
        body.querySelectorAll('[data-form]').forEach((input) => {
            const name = input.dataset.form;
            input.addEventListener('input', () => write(name, input.value));
            if (['url', 'serverKey'].includes(name)) input.addEventListener('change', () => { void listModels(); });  // a Kimi key's own: onboarding_key_check.js
            input.addEventListener('keydown', (event) => {
                if (event.key !== 'Enter' || event.isComposing) return;
                event.preventDefault();
                (input.closest('.signin-file')?.querySelector('[data-get]') || body.querySelector('[data-use]'))?.click();
            });
        });
        const entry = provider();
        if (face === 'key' && entry) {
            for (const field of entry.fields.filter((each) => each !== entry.key)) el(field.id)?.addEventListener('input', ({ target }) => write(field.stateKey, target.value));
            body.querySelectorAll('[data-clear]').forEach((button) => button.addEventListener('click', () => {
                const field = entry.fields.find(({ id }) => id === button.dataset.clear), input = field && el(field.id);
                if (input) { input.value = ''; write(field.stateKey, ''); input.focus(); }
            }));
            keyChoices.bind(body);
            const strip = body.querySelector('[data-flat-key-choice]');
            if (strip) strip.hidden = !trim(form[entry.key.stateKey]);
        }
        body.querySelector('[data-consent]')?.addEventListener('change', ({ target }) => { dropAsk(); form.consent = target.checked; paintServer(); });
        body.querySelector('.signin-file')?.addEventListener('toggle', () => { showModels(); });
        showModels();
        el('agents-login-host')?.addEventListener('click', openedPage, true);
        if (face === 'local' || env.thinking()?.kind === 'local') local.watch();
        agents.mount();
        if ((face === 'server' || kimi()) && trim(kimi() ? serverRow().api_key : form.url)) void listModels();
        paintServer();
    }
    function write(name, value) {
        form[name] = value;
        dropAsk();
        if (LOCAL_KEYS.includes(name)) form.localPreset = 'custom';
        if (['url', 'serverKey', 'kimiKey'].includes(name)) Object.assign(server, { said: null, asked: '' });
        else if (server.said && !server.asked) server.said = null;
        if (['serverModel', 'kimiModel'].includes(name)) sayModel();
        formChanged();
    }
    function formChanged() {
        keyError('');
        keyChecks.release();
        env.sync();
    }

    // A file of one's own stands in the place of the offered models; what is on its way is always shown.
    function showModels() {
        const models = root.querySelector('[data-models]');
        if (models) models.hidden = Boolean(root.querySelector('.signin-file')?.open) && !local.wanted;
    }
    let drawn = '';  // the models' rows as they stand
    function sync() {
        if (face === 'asking' && !settling && (inside() || env.thinking()?.state !== asked)) return void Promise.resolve().then(settleAsking);
        if (!['asking', 'accounts'].includes(face) && agents.login?.verdict) void Promise.resolve().then(() => { if (!destroyed) helperArrived(); });
        const models = root.querySelector('[data-models]');
        if (models) {
            const next = localRowsHtml();
            if (next !== drawn || !models.firstElementChild) { drawn = next; swap(models, next); }
            showModels();
        }
        if (face === 'in') freshen();
        if (face === 'key') {
            keyChecks.paint();
            const entry = provider(), use = root.querySelector('[data-use="key"]');
            if (entry && use) {
                const waits = keyChecks.waiting;
                use.disabled = !complete(entry) || Boolean(keyChecks.refusal()) || waits;
                if (waits) use.setAttribute('aria-busy', 'true'); else use.removeAttribute('aria-busy');
                const hint = root.querySelector('[data-key-hint]'), line = root.querySelector(`[data-key-check="${entry.key.id}"]`);
                if (hint) hint.hidden = Boolean(line && !line.hidden && line.querySelector('.ui-status')?.textContent);
            }
        }
        paintServer();
        return undefined;
    }
    // A press inside the rows keeps its focus over a change of words.
    function swap(node, next) {
        const on = document.activeElement, stop = node.contains(on) && on.hasAttribute('data-stop'), got = node.contains(on) && on.dataset.get;
        node.innerHTML = next;
        (stop || got ? node.querySelector('[data-stop]') || (got && node.querySelector(`[data-get="${got}"]`)) : null)?.focus?.({ preventScroll: true });
    }
    // "You're in." stays true to what is true now: its words, the state of the row, never the helpers under them.
    let shownIn = '';
    function freshen() {
        const way = env.thinking(), said = JSON.stringify([way?.name, way?.kind, way?.state, way?.error, inside(), way?.unread, helps(way), way?.kind === 'local' && !inside() ? localWords() : '', untried()?.text]);
        if (said === shownIn) return;
        shownIn = said;
        const fresh = document.createElement('div');
        fresh.innerHTML = inHtml();
        for (const selector of ['.step-title', '.step-copy', '.signin-who']) {
            const old = root.querySelector(selector), next = fresh.querySelector(selector);
            if (!old || !next || old.innerHTML === next.innerHTML) continue;
            const on = old.contains(document.activeElement);
            old.innerHTML = next.innerHTML;
            if (on) old.querySelector('button')?.focus({ preventScroll: true });
        }
    }
    const back = () => {
        if (face === 'login') return () => { void leaveLogin(); };
        if (face === 'asking') return () => { void otherWay(); };
        if (face === 'home') return inside() ? () => turn('in') : null;
        if (['key', 'server', 'local', 'helpers', 'accounts'].includes(face)) return () => turn(face === 'server' ? 'local' : face === 'helpers' ? 'home' : from === 'helpers' ? 'helpers' : 'home');
        return null;
    };

    face = env.thinking() ? 'in' : 'home';
    let away = false;  // another step stands
    return {
        agents, html, mount, sync,
        leave() {
            keyChecks.release();
            dropAsk();
            starting = null;
            drawn = shownIn = '';
            // Whoever goes on to another step comes back to who thinks, not to a form he left; a running sign-in stays. A model
            // that became ready meanwhile is met the same way.
            const gone = state.currentStep !== 'accounts';
            if ((gone || away) && inside() && !(face === 'login' && agents.login)) { face = 'in'; held = null; }
            away = gone;
        },
        edited() { keyChecks.release(); starting = null; },
        // A press that goes on waits for a key still being asked about, and only for one that is in the draft. The other
        // steps are open while a model comes; Start waits for it, since its first words would go to nobody.
        waits(then) {
            if (state.currentStep !== 'summary' || !localWay() || !under()) return face !== 'key' && keyChecks.holds(then);
            starting = then;
            return true;
        },
        waiting: () => (starting ? fmt('I’ll start as soon as my model is ready: {state}.', { state: localWords() })
            : face !== 'key' && keyChecks.waiting ? fmt('Checking the key…') : ''),
        keySaid: (key) => keyChecks.said(key),
        hold() {
            // While a key or a server of the open form is being tried nobody goes on with the one before it.
            if (server.busy || (face === 'key' && (keyChecks.waiting || keyChecks.asking))) return fmt('Checking the key…');
            if (face !== 'key' && keyChecks.refusal()) return keyChecks.refusal();
            if (state.currentStep !== 'summary' || !localWay() || localReady() || under()) return '';
            return fmt('My model did not start: {reason}', { reason: localWords() });
        },
        face: () => ({ hero: face !== 'in', back: back(), forward: face === 'in' || (face === 'local' && localWay() && (under() || localReady())),
            mood: face === 'in' ? (inside() && !untried() ? 'in' : 'home') : face === 'asking' || (face === 'login' && agents.login?.opened) ? 'wait' : inside() ? 'in' : 'home' }),
        rail() {
            const way = env.thinking();
            if (!way) return '';
            const { step, share } = local.now;
            return way.kind === 'local' && step === 'downloading' && share !== null ? `${way.name} · ${Math.round(share * 100)}%` : way.name;
        },
        destroy() { destroyed = true; menu?.close(); local.destroy(); },
    };
}
