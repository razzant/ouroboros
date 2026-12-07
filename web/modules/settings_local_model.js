/** Settings › Models › Local model (docs/DESIGN.md "Settings"): what Start launches, as rows that save themselves, and
 *  the local model's own Start, Stop, Test and Install, which is also the update of a runtime that could not read the
 *  model file; the status says on every answer whether this server installs it (`runtime_install`). A first install
 *  takes the version Ouroboros is verified with; where a runtime is installed (`runtime_package_version`) the same press
 *  updates it to the newest release, and asks first (`UPDATE_QUESTION`). A saved change
 *  applies when the local model is stopped and started again (its row says so); nothing here asks for a restart of
 *  Ouroboros. The status is read while this page is on screen. The server owns any start requested with the install. */
import { apiFetch, fetchJson } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { bindSettingRows, exactInteger, paintWithRow, setButtonBusy, settingsRow, settingsSnapshot } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { checkerUses, deploymentOf } from './settings_policy.js';
import { rowsOf } from './settings_rows.js';
import { localModelDiagnostic, localModelRefusal, localModelStatusWords } from './local_model_status.js';
import { setResult } from './ui_primitives.js';

const PAGE = 'models/local';
const POLL_MS = 3000;
// The fields a deployment's checker binds when it answers from this model (`deployment_policy.local_launch_refusal`).
const FIXED_KEYS = ['LOCAL_MODEL_SOURCE', 'LOCAL_MODEL_FILENAME', 'LOCAL_MODEL_PORT', 'LOCAL_MODEL_CHAT_FORMAT'];

// Asked before an install that updates an installed runtime: pip then takes the newest llama-cpp-python release. That
// may be the verified one itself (`runtime_verified_version`, which Ouroboros's checks run against); only a newer
// one is unchecked, so the question says what follows in that case and claims nothing of the release it cannot see.
const UPDATE_QUESTION = { title: 'Update the local runtime?', confirmLabel: 'Update',
    body: 'This installs the newest llama-cpp-python release. Installed now: {installed}. Verified with Ouroboros: {verified}. If the newest release is newer than {verified}, Ouroboros has not checked it, and checks that depend on the version (the tool test’s reading in Setup, the loaded-model status) may be unavailable until an Ouroboros release names it.' };

/** A deployment checker answering locally binds this server's identity: those fields read only, its note shown
 *  (the Start endpoint refuses any other launch). */
export function applyLocalModelPolicy(root, fixed) {
    for (const key of FIXED_KEYS) {
        const input = root.querySelector(`[data-setting-row="${key}"] [data-setting-control]`);
        if (input) input.readOnly = fixed;
    }
    const note = root.querySelector('[data-local-model-fixed]');
    if (note) note.hidden = !fixed;
}

/** The GPU layers Start sends for the field's text: a cleared or malformed field is -1, the default (every layer where
 *  the runtime finds a GPU), never `null`. */
export function launchGpuLayers(text) {
    const layers = parseInt(text, 10);
    return Number.isNaN(layers) ? -1 : layers;
}

/** An empty port takes 8766; text that names an integer exactly goes as that number, as the Port row saves it
 *  (`exactInteger`). Any other text, hex or a fraction a double rounds away included, stays text for the server's 400. */
export function launchPort(text) {
    return text === '' ? 8766 : exactInteger(text) ?? text;
}

function mountLocalModel(container, { path, ctx }) {
    const rows = (fold) => rowsOf(PAGE, { fold }).map((row) => settingsRow(row)).join('');
    container.innerHTML = `<p class="settings-page-lead">A model file that runs on this computer. Fill this in only if you want one.</p>
        <section class="ui-card settings-card">
            <div class="settings-rows">${rows(false)}</div>
            <p class="settings-card-note" data-local-model-fixed hidden>Your organization’s Safety Supervisor answers from this model: its model, file, port and chat format are set by your organization. Start and Stop stay yours.</p>
        </section>
        <section class="ui-card settings-card">
            <h3 class="settings-card-title">Run it</h3>
            <p class="ui-status local-model-state" id="local-model-status" data-i18n-skip role="status" aria-live="polite" data-tone="muted">Offline</p>
            <p class="settings-card-lead" data-local-model-runtime-note="" data-i18n-skip hidden></p>
            <details class="ui-disclosure" id="local-model-diagnostics" hidden><summary>Details</summary>
                <pre class="ui-result-details" id="local-model-diagnostic-text"></pre></details>
            <p class="settings-card-lead" data-local-model-pending hidden></p>
            <div id="local-model-progress-wrap" class="local-model-progress-wrap" role="progressbar" aria-label="Download" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" hidden>
                <div id="local-model-progress-bar" class="local-model-progress-bar"></div></div>
            <div class="ui-action-row">
                <button type="button" class="btn" data-primary id="btn-local-start">Start</button>
                <button type="button" class="btn btn-default" id="btn-local-stop" disabled>Stop</button>
                <button type="button" class="btn btn-default" id="btn-local-test" disabled>Test tool calling</button>
                <button type="button" class="btn btn-default" id="btn-local-install-runtime" hidden>Install the local runtime</button>
                <span class="ui-result" id="local-model-action-status" role="status" aria-live="polite" aria-atomic="true"></span>
            </div>
            <pre class="ui-result-details" id="local-model-test-result" hidden></pre>
        </section>
        <section class="ui-card settings-card"><details class="ui-disclosure" data-settings-fold>
            <summary>More: GPU layers, port, chat format</summary>
            <div class="settings-rows">${rows(true)}</div></details></section>`;
    const el = (id) => container.querySelector(`#${id}`);
    const [start, stop, test, install] = ['btn-local-start', 'btn-local-stop', 'btn-local-test', 'btn-local-install-runtime'].map(el);
    const action = (text, tone = 'muted', details = '') => setResult(el('local-model-action-status'), { text, tone, details });
    const details = el('local-model-test-result');
    const testResult = (text, runtime = '') => {
        Object.assign(details, { textContent: text, hidden: !text });
        details.dataset.runtime = runtime;
    };
    let alive = true;
    let stopPending = false;
    let ready = false;
    let running = false;
    let installPending = false;  // this page's install request is unanswered: the button stays pressed
    let installKind = 'missing';
    let sequence = 0;  // Stop's and Install's generation: a status read begun before or during a press never answers
    let reads = 0;  // every status read's number: the newest answer that arrives is shown, an older one never
    let shown = 0;
    let refused = null;  // a Start's 412: its pip line, for the first status read begun after it (`readStatus`)
    let versions = { installed: '', verified: '' };  // the last status read's `runtime_package_version` and `runtime_verified_version`
    const onScreen = () => alive && ctx.state?.activePage === 'settings' && ctx.state?.settingsPath === path && !globalThis.document?.hidden;
    // What Start launches: the fields as they stand now (a field commits when it is left, so these are the saved ones).
    const typed = (key) => String(container.querySelector(`[data-setting-row="${key}"] [data-setting-control]`)?.value ?? '').trim();
    const launchBody = () => ({
        source: typed('LOCAL_MODEL_SOURCE'), filename: typed('LOCAL_MODEL_FILENAME'), port: launchPort(typed('LOCAL_MODEL_PORT')),
        n_gpu_layers: launchGpuLayers(typed('LOCAL_MODEL_N_GPU_LAYERS')), n_ctx: Number.parseInt(typed('LOCAL_MODEL_CONTEXT_LENGTH'), 10) || 0,
        chat_format: typed('LOCAL_MODEL_CHAT_FORMAT'),
    });

    async function readStatus() {
        if (!onScreen()) return;
        const mine = ++reads, presses = sequence;
        let d;
        try { d = await fetchJson('/api/local-model/status', { cache: 'no-store' }); } catch { return; }
        if (!alive || presses !== sequence || mine < shown) return;
        shown = mine;
        const installing = d.runtime_status === 'installing';
        const downloading = d.status === 'downloading';
        ready = d.status === 'ready';
        // `stoppable`: a process the manager started is still its own, also one a Stop could not end (Stop again).
        running = ready || d.status === 'loading' || installing || !!d.pending_start || d.stoppable === true;
        showStatus(d);
        // Saved settings the running model does not have yet, and facts it did not report: the server's own sentence.
        // While the server owns the next Start, the saved-settings suggestion is premature; beside a refused model file's
        // own advice, the reminder to start the model is noise (a difference from the running model still shows).
        const refusedFile = ['model_refused', 'model_refused_after_update'].includes(d.runtime_status)
            && !d.settings_application?.pending_keys?.length;
        const summary = installing || installPending || d.pending_start || d.status === 'stopping' || refusedFile ? ''
            : d.settings_application?.summary || '';
        const pending = el('local-model-status').parentElement.querySelector('[data-local-model-pending]');
        Object.assign(pending, { textContent: summary, hidden: !summary });
        const wrap = el('local-model-progress-wrap');
        wrap.hidden = !(downloading && d.download_progress != null);
        if (!wrap.hidden) {
            const share = Math.round(d.download_progress * 100);
            el('local-model-progress-bar').style.width = `${share}%`;
            wrap.setAttribute('aria-valuenow', String(share));
        }
        stop.disabled = stopPending || !running;
        test.disabled = !ready;
        start.disabled = running || downloading || d.status === 'stopping' || installPending;
        // The installed runtime could not read the model file: the same install, which upgrades. Where a deployment's
        // administrator provides the runtime (`managed`) nothing here installs or updates it; an answer that does not
        // say (`runtime_install` absent) offers neither until one does. A check that did not run or finish
        // (`runtime_check_error`) is checked again by Start, never upgraded on a guess.
        const runtime = d.runtime_status;
        const offer = d.runtime_install;
        versions = { installed: d.runtime_package_version || '', verified: d.runtime_verified_version || '' };
        const refusal = localModelRefusal(d);
        showNote(refusal);
        installWord(runtime === 'missing' && d.runtime_load_error ? 'unloadable' : runtime);
        install.hidden = offer !== 'offered' || !!d.runtime_check_error
            || !(refusal.kind === 'update' || runtime === 'missing' || runtime === 'install_error');
        install.disabled = start.disabled;
        // A Start's 412 is told by the first read begun after it, never painted over a newer answer: its pip line only
        // while that read still says the runtime is missing and offers its install (another window may install it first).
        if (refused && mine > refused.after) {
            if (refused.hint && runtime === 'missing' && !install.hidden) testResult(refused.hint, 'missing');
            refused = null;
        }
        if (details.dataset.runtime && (details.dataset.runtime !== runtime || offer !== 'offered' || d.runtime_check_error)) testResult('');
    }

    function showStatus(data) {
        const words = localModelStatusWords(data);
        Object.assign(el('local-model-status'), { textContent: words.text }).dataset.tone = words.tone;
        const diagnostic = localModelDiagnostic(data);  // Details of the snapshot the words say, never of an earlier one
        el('local-model-diagnostics').hidden = !diagnostic;
        const raw = el('local-model-diagnostic-text');
        if (raw.textContent !== diagnostic) raw.textContent = diagnostic;
    }

    function showNote({ kind, text }) {  // the phrase setup shows in its status (`localModelRefusal`)
        const node = container.querySelector('[data-local-model-runtime-note]');
        node.dataset.localModelRuntimeNote = kind;
        if (node.textContent !== text) node.textContent = text;
        node.hidden = !text;
    }

    function installWord(kind = installKind) {
        installKind = kind;
        const both = !!typed('LOCAL_MODEL_SOURCE');
        // A runtime that does not load is updated, as its status advises (`runtime_load_error`).
        install.textContent = kind === 'install_error' ? (both ? 'Retry installation and start model' : 'Retry runtime installation')
            : kind === 'model_refused' ? (both ? 'Update runtime and start model again' : 'Update the local runtime')
            : kind === 'unloadable' ? (both ? 'Update runtime and start model' : 'Update the local runtime')
            : (both ? 'Install runtime and start model' : 'Install the local runtime');
    }
    const bound = bindSettingRows(container, { ask: ctx.ask, onPaint: (_settings, row) => {
        if (row.id === 'LOCAL_MODEL_SOURCE') installWord();
    } });

    async function startModel(body = launchBody()) {
        if (!body.source) { action('Name a model first: a Hugging Face repository or a file on this computer.', 'danger'); return; }
        testResult('');
        action('');
        refused = null;
        try {
            const resp = await apiFetch('/api/local-model/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
            const data = await resp.json();
            if (resp.status === 412 && data.error === 'runtime_missing') {
                // The server recorded what its check found (`runtime_unusable`): the read after this answer says it, with
                // Install where this server offers it, unless something newer has replaced it.
                refused = { hint: data.hint || '', after: reads };
                void readStatus();
            } else if (data.error) action('The model could not start.', 'danger', data.error);
            else void readStatus();
        } catch (e) { action('The model could not start.', 'danger', e.message); }
    }

    start.addEventListener('click', () => void startModel());
    stop.addEventListener('click', async () => {
        if (!alive || stopPending) return;
        sequence += 1;
        stopPending = true;
        setButtonBusy(stop, true);
        action('Stopping…');
        try {
            const result = await fetchJson('/api/local-model/stop', { method: 'POST' }, { rejectOkFalse: true });
            if (!alive) return;
            if (result?.status !== 'stopped' || result?.error) throw new Error(result?.error || 'The server did not confirm Stop.');
            running = false;
            sequence += 1;
            action('');
            await readStatus();
        } catch (e) { if (alive) action('Stop failed. You can press Stop again.', 'danger', e.message); }
        stopPending = false;
        if (alive) { setButtonBusy(stop, false); stop.disabled = !running; }
    });
    test.addEventListener('click', async () => {
        action('Testing…');
        testResult('');
        try {
            const r = await (await apiFetch('/api/local-model/test', { method: 'POST' })).json();
            if (r.error) { action('Test failed.', 'danger', r.error); return; }
            action(r.success ? 'Chat and tool calling work.' : 'The test did not pass.', r.success ? 'ok' : 'warn');
            testResult([`${r.chat_ok ? 'Passed' : 'Failed'}: basic chat${r.tokens_per_sec ? ` (${r.tokens_per_sec} tokens a second)` : ''}`,
                `${r.tool_call_ok ? 'Passed' : 'Failed'}: tool calling`, r.details && !r.success ? r.details : ''].filter(Boolean).join('\n'));
        } catch (e) { action('Test failed.', 'danger', e.message); }
    });
    install.addEventListener('click', async () => {
        // A runtime is installed: this install updates it past the verified version, so the person is asked first.
        if (versions.installed && !(await (ctx.ask || openConfirmDialog)({ ...UPDATE_QUESTION, bodyParams: { ...versions } }))) return;
        if (!alive) return;
        const body = launchBody();  // what Start would launch now: nothing without a source
        installPending = install.disabled = start.disabled = true;
        sequence += 1;  // a status read begun before the press answers for the state before it
        testResult('');
        refused = null;
        action('Requesting installation…');
        try {
            const resp = await apiFetch('/api/local-model/install-runtime', { method: 'POST', keepalive: true,
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body.source ? { start_after_install: body } : {}) });
            const d = await resp.json();
            if (!alive) return;
            if (!resp.ok || d.error) throw new Error(d.error || resp.statusText);
            if (d.status === 'already_installing') action('An installation was already in progress. This request was not queued.');
            else if (d.status === 'installing') action('');
            else throw new Error('The server did not confirm installation.');
            sequence += 1;  // and one begun before the server took it
        } catch (e) {
            if (!alive) return;
            action('Installation failed.', 'danger', e.message);
            install.disabled = start.disabled = false;
        } finally {
            installPending = false;
        }
        void readStatus();
    });

    // What a deployment fixes follows the last read, whoever made it; a failed read leaves it as the last one said.
    const policy = () => { const settings = settingsSnapshot(); if (settings) applyLocalModelPolicy(container, checkerUses(deploymentOf(settings._meta), 'local')); };
    const read = async () => {
        await ctx.readSettings().catch(() => null);  // the rows keep what they show
        if (alive) { policy(); bound.paint(); }
        void readStatus();
    };
    const onShown = (event) => { if (event.detail?.path === path) void read(); };
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    policy();
    const offRead = paintWithRow(PAGE, policy);
    void read();
    const interval = setInterval(readStatus, POLL_MS);
    return { unmount() {
        alive = false;
        offRead();
        clearInterval(interval);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        bound.dispose();
    } };
}

registerSettingsPage(PAGE, { title: 'Local model', mount: mountLocalModel });
