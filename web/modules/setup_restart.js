/**
 * The one restart setup asks for by itself: a first setup chose another Access than the running server has. The server
 * offers it in the answer that completes setup and, for a page opened again, beside the 204 of `GET /api/onboarding`.
 *
 * After the press there are two ends. This server's own word that it does not restart is a refusal while the same boot
 * answers. Everything else, a lost or foreign answer too, is settled by reading `boot.since`: another boot, and the page
 * opens itself anew, as at any start. The owner of the page (onboarding_overlay.js) draws the states.
 */
import { apiFetch, withinRequestLifetime } from './api_client.js';

const DOOR = '/api/onboarding/restart';
const READ_EVERY_MS = 1000;
const READ_LIFETIME_MS = 10_000;
// A new install is back within seconds. Past this the page says so, and goes on reading.
export const LONG_WAIT_MS = 60_000;

/** The Access an answer of setup offers to restart into; '' when it offers none. */
export const offeredAccess = (response) => response?.headers?.get?.('X-Ouroboros-First-Access') || '';

const read = (path, method = 'GET') => withinRequestLifetime(async (signal) => {
    const response = await apiFetch(path, { method, cache: 'no-store', signal });
    return { status: response.status, body: await response.json().catch(() => null) };
}, { lifetimeMs: READ_LIFETIME_MS });

/** The person goes on with the Access that runs: true once no page offers the restart again. A page signed out in the
 *  meantime opens anew too, to sign in. */
export const passRestartBy = () => read(DOOR, 'DELETE').then(({ status }) => status === 204 || status === 401);

/**
 * Ask for the restart once and wait for another boot. `show(state)` draws `asking`, `refused` (the same server still
 * runs) or `slow` (nothing answers); `reopen` opens the page anew. `again` is the person's Try again.
 */
export function restartOnce({ show, reopen }) {
    let before = '';  // the boot that is asked; any other one ends the wait
    let run = 0;      // the newest press; an older one's answers change nothing
    let timer = null;

    function ask() {
        const mine = ++run;
        const began = Date.now();
        let [asked, refused, shown] = [false, false, ''];
        const say = (state) => { if (state !== shown) show(shown = state); };
        async function step() {
            const now = await read('/api/health').then(({ body }) => body?.boot?.since || '', () => '');
            if (mine !== run) return;
            if (before && now && now !== before) return void reopen();
            before ||= now;
            if (now && !asked) {
                asked = true;
                say('asking');
                const answer = await read(DOOR, 'POST').catch(() => null);
                if (mine !== run) return;
                if (answer?.status === 401) return void reopen();  // signed out: the page's own start signs in
                refused = String(answer?.body?.reason_code || '').startsWith('setup_restart_');
                return void step();
            }
            const late = Date.now() - began >= LONG_WAIT_MS;
            if (now && (refused || late)) say('refused');
            else if (late) say('slow');
            timer = setTimeout(step, READ_EVERY_MS);
        }
        clearTimeout(timer);
        void step();
    }

    ask();
    return { again: ask, dispose() { run += 1; clearTimeout(timer); } };
}
