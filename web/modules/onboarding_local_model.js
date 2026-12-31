// The model that runs on this computer, as setup's sign-in step starts it: one press installs the runtime where it is
// missing, downloads the model file, loads it and says how far it is. The host does all of it (`/api/local-model/*`,
// the routes of Settings › Models › Local model, where testing the tools stays); this keeps what was asked for, reads
// the status while something is under way or shown, and tells one model from another by its file, so that a model the
// host already runs is never taken for the one that was asked for.
import { apiFetch, fetchJson } from './api_client.js';
import { fmt } from './i18n.js';
import { localModelDiagnostic, localModelRefusal, localModelStatusWords } from './local_model_status.js';

const POLL_MS = 3000;
const post = async (url, body) => {
    const response = await apiFetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    return { status: response.status, data: await response.json().catch(() => ({})) };
};

/** The file a model is known by: of a repository the file named beside it, of a path its last part. */
export const modelFile = ({ source, filename } = {}) => String(filename || source || '').trim().split(/[\\/]/).at(-1);

/** `offered`: this host lets setup start a model; `changed()` runs after each answer. */
export function createLocalRun({ offered = false, changed = () => {} } = {}) {
    let status = null;        // the last status read
    let wanted = null;        // what the last press asked for, until Stop
    let refused = '';         // why the host did not take that press, in its words
    let asking = false, stopping = null, timer = null, gone = false;
    let presses = 0;          // an answer to an earlier press, or a read begun before the last one, says nothing
    let reads = 0, shown = 0;

    async function read() {
        if (!offered || gone) return null;
        const mine = ++reads, at = presses;
        let answer = null;
        try { answer = await fetchJson('/api/local-model/status', { cache: 'no-store' }); } catch { return null; }
        if (gone || at !== presses || mine < shown) return null;
        shown = mine;
        status = answer;
        changed();
        return answer;
    }

    // What the host runs, loads or will start once its installer ends; '' where it does not say which (a download).
    const current = () => (status?.pending_start ? modelFile(status.pending_start)
        : ['loading', 'ready'].includes(status?.status) ? modelFile({ source: status.model_path }) : '');
    // Whether `file` is what is ready there. A CONFIG_FILE chooses the model whatever was asked for.
    const serves = (file) => status?.status === 'ready' && (current() === file || !status.model_path || Boolean(status.config_file_override));
    const underWay = () => ['downloading', 'loading'].includes(status?.status) || status?.runtime_status === 'installing' || Boolean(status?.pending_start);

    function watch() {
        if (!offered || timer !== null || gone) return;
        timer = setInterval(() => { void read(); }, POLL_MS);
        timer?.unref?.();
        void read();
    }

    // The runtime is installed by the press only where it is absent and this host installs it; one that is there and does
    // not load it, or not the file, is updated after a question (`update`).
    const absent = (answer) => (answer?.runtime_status === 'missing' || answer?.error === 'runtime_missing')
        && answer.runtime_install === 'offered' && !answer.runtime_check_error && !answer.runtime_load_error;

    function outdated() {
        const refusal = localModelRefusal(status || {}).kind === 'update';
        return Boolean(wanted) && !asking && !underWay() && status?.runtime_install === 'offered' && !status.runtime_check_error
            && (refusal || (status.runtime_status === 'missing' && Boolean(status.runtime_load_error)))
            && { installed: status.runtime_package_version || '', verified: status.runtime_verified_version || '', refusal };
    }

    async function start(body, { update = false } = {}) {
        const mine = ++presses, current = () => mine === presses && !gone;
        wanted = body; refused = ''; asking = true;
        watch();
        changed();
        try {
            const before = await read();
            if (!current()) return;
            let answer = update || absent(before) ? null : await post('/api/local-model/start', body);
            if (!current()) return;
            if (!answer || (answer.status === 412 && absent(answer.data))) {
                answer = await post('/api/local-model/install-runtime', { start_after_install: body });
                if (!current()) return;
                if (answer.data.status === 'already_installing') refused = fmt('Another installation is under way. Press again when it has ended.');
            }
            if (answer.data.error) refused = answer.data.message || answer.data.error;
        } catch (error) {
            // The request stays open while the file downloads: one that was cut off says nothing of the download.
            if (current() && !underWay() && status?.status !== 'ready') refused = String(error?.message || error);
        } finally {
            if (current()) { asking = false; await read(); changed(); }
        }
    }

    async function stop() {
        presses += 1;
        const mine = presses;
        stopping = { file: wanted ? modelFile(wanted) : current() };
        wanted = null; refused = ''; asking = false;
        changed();
        let error = '';
        try {
            const { data } = await post('/api/local-model/stop');
            error = data.error || '';
        } catch (failure) { error = String(failure?.message || failure); }
        stopping = null;
        if (mine !== presses || gone) return;
        refused = error && fmt('Stop failed: {reason}', { reason: error });
        await read();
        changed();
    }

    /** Where the model of `file` is: `step` is '' (not started), 'starting', 'installing', 'downloading' (`share` from 0 to 1
     *  once known), 'loading', 'ready', 'stopping' or 'failed' (`text`, and `detail` for its Details). */
    function at(file) {
        const answer = status || {};
        if (stopping) return { step: stopping.file === file ? 'stopping' : '' };
        const mine = Boolean(wanted) && modelFile(wanted) === file;
        if (!mine && (!file || current() !== file)) return { step: '' };
        const old = mine && outdated();
        if (old) return { step: 'failed', detail: localModelDiagnostic(answer), text: old.refusal ? fmt('What runs models here could not read this file. Updating it may help.')
            : fmt('What runs models here does not start. Updating it may help.') };
        if (mine && refused && !(answer.status === 'ready' && current() === file)) return { step: 'failed', text: refused, detail: '' };
        if (answer.runtime_status === 'installing') return { step: 'installing' };
        if (answer.status === 'downloading') return { step: 'downloading', share: answer.download_progress ?? null };
        if (answer.status === 'loading' || answer.pending_start) return { step: 'loading' };
        if (mine && asking) return { step: 'starting' };  // a model that is ready meanwhile is the one that ran before
        if (serves(file)) return { step: 'ready' };
        return { step: 'failed', text: answer.status === 'ready' ? fmt('Another model is running here. Stop it first.') : localModelStatusWords(answer, { setup: true }).text,
            detail: localModelDiagnostic(answer) };
    }

    return {
        start, stop, watch, read, at, serves,
        /** Take what the host already runs or fetches for the model that was asked for. */
        adopt(body) { wanted = body; refused = ''; },
        get wanted() { return wanted; },
        /** The model the host is at, as Start would name it; null where it does not say which. */
        get running() {
            if (!current() || wanted && modelFile(wanted) === current()) return null;
            const { pending_start: next, model_path: source, context_length: length } = status;
            return next || { source, filename: '', n_ctx: length || 0, n_gpu_layers: -1, chat_format: '' };
        },
        get stoppable() { return !stopping && (underWay() || status?.status === 'ready' || status?.stoppable === true); },
        /** The runtime that is here and cannot start the model asked for, where this host updates it: its versions. */
        get outdated() { return outdated(); },
        /** Where the last press stands: the model asked for (`at`), else what the host is at by itself ('other': on its way). */
        get now() {
            if (stopping) return { step: 'stopping' };
            if (wanted) return at(modelFile(wanted));
            return { step: status?.status === 'ready' ? 'ready' : underWay() ? 'other' : '', text: refused };
        },
        destroy() { gone = true; if (timer !== null) clearInterval(timer); timer = null; },
    };
}
