/** A Telegram window whose Ouroboros has restarted (docs/DESIGN.md "Telegram"). Every start of the bridge opens the
 * window at a new address, so one left open never reconnects, and what was typed in it stays at the old address. After
 * REOPEN_AFTER_MS without an answer, counted only while the page is shown and the device is online, one standing notice
 * says what to do. The connection's return takes the notice away; its × ends it until the next loss. */
import { isTelegramHost } from './host_telegram.js';
import { tx } from './i18n.js';
import { showToast } from './toast.js';
import { SERVER_ANSWERS_EVENT } from './ws.js';

// ws.js asks after 15 seconds whether the server answers at all and then tries the socket once more: by now a live server or
// an ended sign-in has been told its own way.
export const REOPEN_AFTER_MS = 25000;
/** Updates' line under "Restarting the server…" inside Telegram (updates.js). */
export const REOPEN_AFTER_RESTART = 'When it’s back, close this window and open Ouroboros again from the bot.';
const REOPEN = 'Ouroboros isn’t answering. If it has restarted, this window won’t reconnect. '
    + 'Copy any unsent text, close the window and open Ouroboros again from the bot.';

export function bindTelegramReopen({ ws, win = globalThis.window, doc = globalThis.document, toast = showToast } = {}) {
    if (!isTelegramHost({ win, doc })) return { dispose() {} };
    let timer = 0;
    let notice = null;
    let told = false;  // once for each loss

    const withdraw = () => { notice?.dispose?.(); notice = null; };
    function check() {
        const lost = !ws.isConnected() && !ws.serverAnswersWhileDown();
        if (!lost) { told = false; withdraw(); }
        if (lost && !told && !doc.hidden && win.navigator?.onLine !== false) {
            timer ||= setTimeout(() => {
                timer = 0;
                told = true;
                notice = toast(REOPEN, 'info', { ttl: 0 });
            }, REOPEN_AFTER_MS);
        } else {
            clearTimeout(timer);
            timer = 0;
        }
    }

    // These words are first needed when nothing can translate them any more: a missing one is asked for with every
    // dictionary the page takes, while the server still answers.
    const askForWords = () => { tx(REOPEN); tx(REOPEN_AFTER_RESTART); };
    const stops = [ws.on('open', check), ws.on('close', check), ws.on(SERVER_ANSWERS_EVENT, check)];
    for (const [target, event, listener] of [[doc, 'visibilitychange', check], [win, 'online', check], [win, 'offline', check],
        [win, 'ouro:language-changed', askForWords]]) {
        target.addEventListener(event, listener);
        stops.push(() => target.removeEventListener(event, listener));
    }
    return {
        dispose() {
            clearTimeout(timer);
            stops.splice(0).forEach((stop) => stop());
            withdraw();
        },
    };
}
