// A save the server holds back while an update is unfinished: rolling it back could use legacy Fast on the changed
// connection and cost more (409 `processing_recovery_confirmation_required`). Only a model connection's save and the
// first setup's Start come here, with both questions such a save may raise (the other is recipient_disclosure.js);
// every other save is left as it is. The server's token goes back only after the owner's own yes, on the request as
// pressed, once, and only while what was pressed stands.
import { openConfirmDialog } from './confirm_dialog.js';
import { CONFIRMATION_FIELD, confirmRecipients, withRecipients } from './recipient_disclosure.js';

const CODE = 'processing_recovery_confirmation_required';
const FIELD = 'processing_recovery_token';
const MOVED = 'Nothing was saved. The values changed while you were asked.';

/** The refusal that can be accepted: that status and code, nothing saved, the server's sentence and token not blank. */
function offerOf(error) {
    const body = error?.body || {};
    const { code, saved, message } = body, token = body[FIELD];
    return error?.status === 409 && code === CODE && saved === false && typeof message === 'string' && message.trim()
        && typeof token === 'string' && token.trim() ? { message, token } : null;
}

/**
 * One model connection save through `send`. `body` (a plain JSON object) is read once, and every send carries that
 * reading. Held back for the reason above, ask; on yes send it again with the token. A recipient question it raises
 * asks as usual, and its answer goes beside the same reading. Before any resend the press must still stand:
 * `current()` (no newer press or edit, its form not left) and `body` reading as it did; otherwise nothing more is
 * sent. `signal` ends the risk question with its page. Every question after the first opens on its refusing answer,
 * so a key held from one does not say yes to the next. A no throws the declined shape of recipient_disclosure.js, on
 * this question also `keepDraft`: what was typed stays typed. An error met after this question was asked carries
 * `riskAsked`: its caller sends nothing again by itself.
 */
export async function withRecovery(send, body, { ask = openConfirmDialog, current = () => true, signal = null } = {}) {
    const wire = JSON.stringify(body);
    const stands = () => current() && JSON.stringify(body) === wire;
    let asked = 0, sends = 0, risk = false;
    const dialog = (options) => ask(asked++ ? { ...options, focusCancel: true } : options);
    const attempt = async (answer) => {
        if (sends++ && !stands()) throw Object.assign(new Error(MOVED), { body: { saved: false } });
        const pressed = () => ({ ...JSON.parse(wire), ...(answer ? { [CONFIRMATION_FIELD]: answer } : {}) });
        try { return await send(pressed()); } catch (error) {
            const offer = offerOf(error);
            if (!offer || !stands()) throw error;
            risk = true;
            const yes = await dialog({ title: 'A rollback could cost more', body: '{message}',
                bodyParams: { message: { own: offer.message, said: 'server' } }, confirmLabel: 'Save with this risk',
                cancelLabel: 'Do not save', danger: true, focusCancel: true, signal });
            if (yes !== true) throw Object.assign(new Error('Nothing was saved.'), { declined: true, keepDraft: true, body: { saved: false } });
            if (!stands()) throw error;
            return send({ ...pressed(), [FIELD]: offer.token });
        }
    };
    try { return await withRecipients(attempt, { ask: (preview) => confirmRecipients({ preview, dialog }) }); }
    catch (error) {
        if (risk) error.riskAsked = true;
        throw error;
    }
}
