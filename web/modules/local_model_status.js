/** Settings and setup show the same server snapshot. Translate only host templates. Paths, loader
 *  diagnostics and GPU probe output are inserted locally into translation-excluded status nodes. */
import { fmt, tx } from './i18n.js';

// Asked before an install that updates an installed runtime: pip then takes the newest llama-cpp-python release. That
// may be the verified one itself (`runtime_verified_version`, which Ouroboros's checks run against); only a newer
// one is unchecked, so the question says what follows in that case and claims nothing of the release it cannot see.
export const UPDATE_QUESTION = { title: 'Update the local runtime?', confirmLabel: 'Update',
    body: 'This installs the newest llama-cpp-python release pip finds. Installed now: {installed}. Verified with Ouroboros: {verified}. If it is newer than {verified}, Ouroboros has not checked it, and checks that depend on the version (the tool test’s reading in Setup, the loaded-model status) may be unavailable until an Ouroboros release names it.' };

const STATES = { offline: 'Offline', loading: 'Loading', downloading: 'Downloading', ready: 'Ready', error: 'Error',
    stopping: 'Stopping. Waiting for the current step to end.' };
// An install's own record outranks the last start's error, in its word, its text and its Details.
const INSTALL_RECORDS = ['installing', 'install_ok', 'install_error'];
// What every door says of a runtime the import check could not use (`runtime_missing_words`): not installed, or
// failing to load (`runtime_load_error`), and who installs or updates it, by `runtime_install`; or neither known,
// when the check itself did not run or finish (`runtime_check_error`).
const UNCHECKED = 'The local runtime could not be checked. Start the model to check it again.';
const RUNTIME_WORDS = {
    missing: { offered: 'The local runtime is not installed. Install it in Settings › Models › Local model.',
        managed: 'The local runtime is not installed. Only your organization’s administrator can install it.',
        '': 'The local runtime is not installed.' },
    unloadable: { offered: 'The local runtime could not be loaded. Updating it in Settings › Models › Local model may help.',
        managed: 'The local runtime could not be loaded. Only your organization’s administrator can update it.',
        '': 'The local runtime could not be loaded.' },
    unchecked: { offered: UNCHECKED, managed: UNCHECKED, '': UNCHECKED },
};
// What both screens say of a model file the installed loader could not read (`model_refused`): who may update the
// runtime, by `runtime_install` (an answer that does not say advises neither); after an install, the file itself.
// Where CONFIG_FILE chose the model (`config_file_override`), the file it names, which no field here changes.
const REFUSED = {
    update: 'The local runtime could not read this model file. Updating it in Settings › Models › Local model may help. If the file is incomplete, download it again.',
    managed: 'The local runtime could not read this model file. Only your organization’s administrator can update it. If the file is incomplete, download it again.',
    retried: 'After installation, the runtime could not read the selected model file. Check the file or choose another.',
};
const REFUSED_CONFIG_FILE = {
    update: 'The local runtime could not read the model file CONFIG_FILE names. Updating the runtime in Settings › Models › Local model may help. If that file is incomplete, download it again.',
    managed: 'The local runtime could not read the model file CONFIG_FILE names. Only your organization’s administrator can update the runtime. If that file is incomplete, download it again.',
    retried: 'After installation, the runtime could not read the model file CONFIG_FILE names. Check that file, or name another one in CONFIG_FILE.',
};

export function localModelStatusWords(d = {}, { setup = false } = {}) {
    const install = INSTALL_RECORDS.includes(d.runtime_status);
    const status = install && d.status === 'error' ? 'offline' : d.status || 'offline';
    const installing = d.runtime_status === 'installing';
    const parts = [tx(Object.hasOwn(STATES, status) ? STATES[status] : 'Unknown status')];
    if (status === 'ready' && d.context_length && !d.config_file_override) {
        const context = { length: d.context_length };
        if (setup) parts[0] = fmt('Ready (ctx: {length})', context);
        else parts.push(fmt('context {length}', context));
    }
    const gpu = d.gpu;
    // Setup explains a processor fallback. Settings also shows the layer count used.
    const showGpu = setup ? gpu?.note : gpu?.layers != null;
    if (showGpu && (status === 'ready' || (gpu.note && ['loading', 'error'].includes(status)))) {
        if (!setup && gpu.layers < 0) parts.push(tx('on the GPU'));
        else if (!setup && gpu.layers > 0) parts.push(fmt(gpu.layers === 1 ? 'started with {n} GPU layer' : 'started with {n} GPU layers', { n: gpu.layers }));
        else parts.push(gpu.note ? fmt('on the processor: {reason}', { reason: gpu.note }) : tx('on the processor'));
    }
    if (status === 'downloading' && d.download_progress != null) parts.push(Math.round(d.download_progress * 100) + '%');
    if (installing) parts.splice(0, parts.length, tx('Installing the local runtime…'));
    if (d.pending_start) {
        const { source, filename } = d.pending_start;
        if (d.config_file_override) {
            parts.push(tx('CONFIG_FILE sets the model and context window for this start.'));
        } else {
            const model = filename ? source + ' · ' + filename : source;
            if (installing) parts[0] = fmt('Installing the local runtime. Then starting {model}.', { model });
            else parts.push(model);
        }
    }
    // Which llama-cpp-python the install left, and the one Ouroboros's checks run against when it is another: said of
    // an install alone and of the start it asked for (`started_after_install`): while that model loads and runs, and
    // after the error when it did not start.
    const startedWith = d.started_after_install && d.runtime_package_version;
    const installedWords = () => {
        const facts = { version: d.runtime_package_version, verified: d.runtime_verified_version };
        const words = [facts.version ? fmt('runtime {version} installed', facts) : tx('runtime installed')];
        if (facts.version && facts.verified && facts.version !== facts.verified) words.push(fmt('Ouroboros is verified with {verified}', facts));
        return words;
    };
    if (d.runtime_status === 'install_ok' || (startedWith && ['loading', 'ready'].includes(status))) parts.push(...installedWords());
    if (d.runtime_status === 'install_error') parts.push(tx('the runtime install failed'));
    if (d.runtime_status === 'missing') {
        const offer = Object.hasOwn(RUNTIME_WORDS.missing, d.runtime_install) ? d.runtime_install : '';
        const kind = d.runtime_check_error ? 'unchecked' : d.runtime_load_error ? 'unloadable' : 'missing';
        parts.push(tx(RUNTIME_WORDS[kind][offer]));
    } else if (d.error && !install) {
        parts.push(d.error_summary || d.error.split('\n')[0]);
        if (status === 'error' && startedWith) parts.push(...installedWords());
    }
    const refusal = setup ? localModelRefusal(d).text : '';  // Settings says it beside its own Update
    if (refusal) parts.push(refusal);
    return { text: parts.join(' · '), tone: installing ? 'muted' : status === 'ready' ? 'ok'
        : status === 'error' || d.runtime_status === 'install_error' ? 'danger' : 'muted' };
}

/** The advice for a start the loader refused, one phrase on both screens: its `kind` (`update` where this server
 *  updates the runtime, `managed` where an administrator does, `retried` after an update to the newest release) and
 *  its words, or none. */
export function localModelRefusal(d = {}) {
    const kind = d.runtime_status === 'model_refused_after_update' ? 'retried' : d.runtime_status !== 'model_refused' ? ''
        : d.runtime_install === 'offered' ? 'update' : d.runtime_install === 'managed' ? 'managed' : '';
    return { kind, text: kind ? tx((d.config_file_override ? REFUSED_CONFIG_FILE : REFUSED)[kind]) : '' };
}

export function localModelDiagnostic(d) {
    if (d.runtime_status === 'install_error') return d.runtime_install_log || '';
    if (INSTALL_RECORDS.includes(d.runtime_status)) return '';
    const said = d.runtime_status === 'missing' && (d.runtime_check_error || d.runtime_load_error);
    if (said) return said;
    return d.error && ((d.error_summary && d.error_summary !== d.error) || d.error.includes('\n')) ? d.error : '';
}
