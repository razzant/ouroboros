// The model that runs on this computer, as setup's sign-in step starts it: one press installs the runtime where it is
// missing, downloads the model file, loads it and says how far it is. The host does all of it (`/api/local-model/*`,
// the routes of Settings › Models › Local model, where updating an installed runtime and testing the tools stay); this
// keeps what was asked for and reads the status while something is under way or shown.
import { fetchJson } from './api_client.js';
import { fmt } from './i18n.js';
import { localModelDiagnostic, localModelStatusWords } from './local_model_status.js';

const POLL_MS = 3000;
const post = async (url, body) => {
    const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    return { status: response.status, data: await response.json().catch(() => ({})) };
};

/** `offered`: this host lets setup start a model; `changed()` runs after each answer. */
export function createLocalRun({ offered = false, changed = () => {} } = {}) {
    let status = null;        // the last status read
    let wanted = null;        // what the last press asked for, until Stop
    let refused = '';         // why the host did not take that press, in its words
    let asking = false, stopping = false, timer = null, gone = false;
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

    const underWay = () => ['downloading', 'loading'].includes(status?.status) || status?.runtime_status === 'installing' || Boolean(status?.pending_start);

    function watch() {
        if (!offered || timer !== null || gone) return;
        timer = setInterval(() => { void read(); }, POLL_MS);
        timer?.unref?.();
        void read();
    }

    // The installed runtime is asked for only where it is absent and this host installs it; one that does not load is
    // updated in Settings, after a question of its own.
    const absent = (answer) => (answer?.runtime_status === 'missing' || answer?.error === 'runtime_missing')
        && answer.runtime_install === 'offered' && !answer.runtime_check_error && !answer.runtime_load_error;

    async function start(body) {
        const mine = ++presses, current = () => mine === presses && !gone;
        wanted = body; refused = ''; asking = true;
        watch();
        changed();
        try {
            const before = await read();
            if (!current()) return;
            let answer = absent(before) ? null : await post('/api/local-model/start', body);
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
        wanted = null; refused = ''; asking = false; stopping = true;
        changed();
        let error = '';
        try {
            const { data } = await post('/api/local-model/stop');
            error = data.error || '';
        } catch (failure) { error = String(failure?.message || failure); }
        stopping = false;
        if (mine !== presses || gone) return;
        refused = error && fmt('Stop failed: {reason}', { reason: error });
        await read();
        changed();
    }

    return {
        start, stop, watch, read,
        get wanted() { return wanted; },
        /** Where the model asked for is: `step` is '' (nothing asked; 'other': one not asked for here is on its way), 'starting', 'installing', 'downloading' (`share` from 0
         *  to 1 once known), 'loading', 'ready' or 'failed' (`text`, and `detail` for its Details). */
        get now() {
            const answer = status || {}, done = answer.status === 'ready';
            if (stopping) return { step: 'stopping' };
            if (!wanted) return { step: done ? 'ready' : underWay() ? 'other' : '', text: refused };
            if (refused) return { step: 'failed', text: refused, detail: '' };
            if (answer.runtime_status === 'installing') return { step: 'installing' };
            if (answer.status === 'downloading') return { step: 'downloading', share: answer.download_progress ?? null };
            if (answer.status === 'loading' || answer.pending_start) return { step: 'loading' };
            if (asking) return { step: 'starting' };  // a model that is ready meanwhile is the one that ran before
            if (done) return { step: 'ready' };
            return { step: 'failed', text: localModelStatusWords(answer, { setup: true }).text, detail: localModelDiagnostic(answer) };
        },
        destroy() { gone = true; if (timer !== null) clearInterval(timer); timer = null; },
    };
}
