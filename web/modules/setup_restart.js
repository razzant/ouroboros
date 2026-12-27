/**
 * The one restart setup asks for by itself: a first setup chose another Access than the running server has. The server
 * names that Access beside its 204 (`GET /api/onboarding`), and only while the install is still new; everything else
 * keeps the restart card.
 *
 * The end is proved by reading, never by a timer or by one failed read: another boot (`boot.since`), the chosen Access
 * in force, and a 204. An answer lost on the way is read back the same way and never sent again by itself. The owner of
 * the page (onboarding_overlay.js) draws each state and says what leaving means.
 */
import { apiFetch, withinRequestLifetime } from './api_client.js';

const FIRST_ACCESS_HEADER = 'X-Ouroboros-First-Access';
const READ_EVERY_MS = 1000;
const READ_LIFETIME_MS = 10_000;
// A new install is back within seconds. Past this the page says that it still waits, and goes on reading.
export const LONG_WAIT_MS = 60_000;

/** The Access a first setup still waits to run, as `GET /api/onboarding` names it; '' when none does. */
export const firstAccessOf = (response) => response?.headers?.get?.(FIRST_ACCESS_HEADER) || '';

/** Whether the setup just finished here is one the main page restarts by itself; an older server or no answer: no. */
export const mainPageRestarts = () => apiFetch('/api/onboarding', { cache: 'no-store' })
    .then((response) => Boolean(firstAccessOf(response)), () => false);

/**
 * Restart into `access`. `show(state)` draws `asking`, `refused` (this server did not restart), `slow` (nothing answers
 * yet) or `pending` (it restarted and still runs another Access); `done` runs once the end is proved, `signIn` on a 401.
 * Answers `{ again, dispose }`: `again` is the person's Try again.
 */
export function restartIntoAccess(access, { show, done, signIn }) {
    let before = '';  // the boot that still ran the old Access
    let run = 0;      // the newest press or read; an older one's answer changes nothing
    let timer = null;

    async function read(path, method = 'GET') {
        return withinRequestLifetime(async (signal) => {
            const response = await apiFetch(path, { method, cache: 'no-store', signal });
            const body = await response.json().catch(() => null);
            return { status: response.status, body };
        }, { lifetimeMs: READ_LIFETIME_MS });
    }

    async function boot() {
        const since = (await read('/api/health')).body?.boot?.since;
        if (!since) throw new Error('no boot named');
        return since;
    }

    // 'done', 'signIn', 'other' (another Access is in force) or '' (not known yet).
    async function outcome() {
        const settings = await read('/api/settings');
        if (settings.status === 401) return 'signIn';
        const running = settings.body?._meta?.policy_state?.access?.effective;
        if (!running) return '';
        if (running !== access) return 'other';
        const ready = await read('/api/onboarding');
        return ready.status === 401 ? 'signIn' : ready.status === 204 ? 'done' : '';
    }

    function wait(mine, since, said) {
        timer = setTimeout(async () => {
            let answered = false;
            let end = '';
            try {
                answered = (await boot()) === before;
                if (!answered) end = await outcome();
            } catch { /* down, or not serving yet: read again */ }
            if (mine !== run) return;
            if (end === 'done') return void done();
            if (end === 'signIn') return void signIn();
            if (end === 'other') return void show('pending');
            const late = Date.now() - since >= LONG_WAIT_MS ? (answered ? 'refused' : 'slow') : said;
            if (late !== said) show(late);
            wait(mine, since, late);
        }, READ_EVERY_MS);
    }

    async function ask() {
        const mine = ++run;
        clearTimeout(timer);
        show('asking');
        let next = '';
        try {
            const now = await boot();
            before ||= now;
            const end = await outcome();
            if (end === 'done' || end === 'signIn') next = end;
            else if (now === before && mine === run) {
                const { status } = await read('/api/onboarding/restart', 'POST');
                if (status === 401) next = 'signIn';
                else if (status !== 200) next = 'refused';
            }
        } catch {
            if (!before) next = 'refused';  // nothing was sent; past that point the answer is read back below
        }
        if (mine !== run) return;
        if (next === 'done') done();
        else if (next === 'signIn') signIn();
        else if (next) show(next);
        else wait(mine, Date.now(), 'asking');
    }

    void ask();
    return { again: ask, dispose() { run += 1; clearTimeout(timer); } };
}
