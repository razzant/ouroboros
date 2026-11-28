/**
 * What a change would newly send to a server engine, shown before it is saved (docs/DESIGN.md "What goes to a server
 * engine"; the rules: ouroboros/remote_recipients.py). The composition and its words are the server's preview, never
 * this page's guess: a change the server refuses with 409 `remote_recipient_unconfirmed` carries it, and so does one
 * asked only for its preview (`remote_recipient_preview`, nothing saved). Each recipient is one engine as this Mac
 * reaches it and the model source used there. The owner's answer goes back on the same request as
 * `recipient_confirmation` `{ fingerprint, checker }`: `keep` sets Safety's own slot to the checker it has now, `send`
 * sends its checks there too or with Main's new model, each only where the preview says it is open here and only as
 * the owner chose it (nothing is preselected). A composition that changed meanwhile
 * is refused again with the new one and shown again.
 *
 * - `recipientsOf(error)`: the preview a refusal carries, or null.
 * - `mountDisclosure(container, preview, { doc })`: its words; `{ answer(), blocked }` (`blocked`: Safety would move
 *   and neither answer is open here, with the reasons shown).
 * - `confirmRecipients({ preview, dialog, doc, title, confirmLabel })`: the shared confirm dialog around them; resolves
 *   the answer, or false (Cancel changes nothing; a blocked preview only explains).
 * - `withRecipients(send, { ask })`: `send(null)`; when the server names what to confirm, asks, then `send(answer)`
 *   with the same change. A declined question throws `{ declined: true }`: nothing was saved.
 */
import { openConfirmDialog } from './confirm_dialog.js';

export const CONFIRMATION_FIELD = 'recipient_confirmation';
export const UNCONFIRMED = 'remote_recipient_unconfirmed';
export const PREVIEWED = 'remote_recipient_preview';
// The two times a preview can change under one save are bounded: the first answer, then one look at a new preview.
const ROUNDS = 3;
const ROLE_WORDS = { main: 'Main', light: 'Light', safety: 'Safety checks', vision: 'Image reading',
    consciousness: 'Background consciousness', lead: 'This work' };
const READINESS_WORDS = {
    configured: 'its connection is set here',
    missing: 'its key or local runtime is not set, so it could not answer',
    unknown: 'whether it can answer is unknown here (an engine\'s accounts are its own)',
};

/** The preview an error (or a refusal body, or a failure that carries its own code) holds:
 *  `remote_recipient_unconfirmed` or `remote_recipient_preview`. */
export function recipientsOf(error) {
    const body = error?.body || error?.payload || error || {};
    const code = String(body.code || body.reason_code || '');
    const preview = body.recipients;
    return (code === UNCONFIRMED || code === PREVIEWED) && preview && typeof preview === 'object' ? preview : null;
}

const modelWords = (model) => String(model || '').replace(/^.*?=/, '');
function routeName(send) {
    if (send.scope === 'room') return send.room_name || send.room || 'This room';
    if (send.scope === 'main_chat') return 'Main chat';  // the chat's own model for its new work, never Main the role
    if (send.scope === 'work') return `This work · ${ROLE_WORDS[send.role] || send.role}`;
    if (send.scope === 'work_safety') return 'This work · Safety checks';
    return ROLE_WORDS[send.role] || send.role;
}

/** Whether Safety would move and neither answer is open here. */
export function blockedChecker(preview) {
    const checker = preview?.checker;
    return Boolean(checker && typeof checker === 'object' && checker.keep !== true && checker.send !== true);
}

/**
 * The preview's words in `container`, text only (no markup from the server). Returns `{ answer(), blocked }`: the
 * `recipient_confirmation` this preview's confirmation sends (its fingerprint, and Safety's choice where it has one).
 */
export function mountDisclosure(container, preview, { doc = globalThis.document } = {}) {
    const made = (tag, className, text) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    };
    const verbatim = (node) => { node.dataset.i18nSkip = ''; return node; };
    const recipients = Array.isArray(preview?.recipients) ? preview.recipients : [];
    const sends = recipients.flatMap((found) => (Array.isArray(found.sends) ? found.sends : []));
    for (const found of recipients) {
        const block = made('section', 'recipient-engine');
        block.dataset.engine = String(found.engine || '');
        block.dataset.source = String(found.source || '');
        const head = made('p', 'recipient-engine-head');
        const name = made('b', '', String(found.label || found.engine || ''));
        name.dataset.i18nAuthored = '';
        head.append(name, verbatim(made('span', 'recipient-engine-where',
            ` · ${[found.ssh_host, found.engine_home].filter(Boolean).join(' · ')}`)));
        const provider = made('p', 'recipient-engine-source', 'Provider there: ');
        provider.append(verbatim(made('code', '', String(found.source || ''))));
        // The store's full identity on request: the short form names it, the disclosure shows it whole.
        const store = made('details', 'recipient-engine-store ui-disclosure');
        store.append(made('summary', '', `Engine store …${String(found.store || '').slice(-6)}`),
            verbatim(made('code', 'recipient-engine-store-id', String(found.store || ''))));
        const list = made('ul', 'recipient-sends');
        for (const send of Array.isArray(found.sends) ? found.sends : []) {
            const item = made('li', 'recipient-send');
            item.dataset.scope = String(send.scope || '');
            const title = made('span', 'recipient-send-name', routeName(send));
            if (send.scope === 'room') title.dataset.i18nAuthored = '';
            const facts = [made('span', 'recipient-send-carries', String(send.carries || ''))];
            if (send.follows) facts.push(made('span', 'recipient-send-note', send.follows === 'light'
                ? 'It has no model of its own and uses Light\'s model.'
                : 'It has no model of its own and follows Main.'));
            if (Array.isArray(send.rooms_following) && send.rooms_following.length) {
                const rooms = made('span', 'recipient-send-note', `Rooms that follow Main now: ${send.rooms_following.join(', ')}.`);
                rooms.dataset.i18nAuthored = '';
                facts.push(rooms);
            }
            item.append(title, verbatim(made('span', 'recipient-send-model', ` · ${modelWords(send.model)}`)));
            // Data and notes ride as their own parts: the model name never runs into them, on screen or for a reader.
            for (const fact of facts) item.append(' · ', fact);
            list.append(item);
        }
        block.append(head, provider, store, list);
        container.append(block);
    }
    if (sends.some((send) => send.scope === 'room')) {
        container.append(made('p', 'recipient-note', 'Only this room is confirmed: other rooms, and checks of actions, stay where they are.'));
    }
    if (sends.some((send) => send.scope === 'main_chat')) {
        container.append(made('p', 'recipient-note', 'Only the Main chat is confirmed: Main in Settings › Models, rooms and checks of actions stay where they are. A new room copies this model but not this answer: it is confirmed in that room.'));
    }
    if (preview?.options_note) container.append(made('p', 'recipient-note', String(preview.options_note)));
    let chosen = null;
    const checker = preview?.checker;
    if (checker && typeof checker === 'object') {
        const previous = checker.previous || {};
        const set = made('fieldset', 'recipient-checker');
        set.append(made('legend', '', 'Where Safety checks actions'));
        const option = (value, words, open, model = '') => {
            const label = made('label', 'ui-field ui-field-inline');
            const input = made('input', 'ui-radio');
            input.setAttribute('type', 'radio');
            input.setAttribute('name', `recipient-checker-${String(preview.fingerprint || '')}`);
            input.setAttribute('value', value);
            input.dataset.checker = value;
            if (!open) input.setAttribute('disabled', '');
            const line = made('span', '', words);
            if (model) line.append(verbatim(made('span', 'recipient-checker-model', ` · ${model}`)));
            label.append(input, line);
            set.append(label);
            return input;
        };
        const named = (route) => String(route?.model || '').replace(/ \(local\)$/, '') + (route?.use_local ? ' (local runtime)' : '');
        const keep = option('keep', 'Keep the checker it has now', checker.keep === true, named(previous));
        // Its checks go to a recipient listed above, or (confirmed there already) only to another model of it.
        const sendWords = sends.some((item) => item.scope === 'safety') ? 'Send its checks there too' : 'Move its checks with this change';
        const send = option('send', sendWords, checker.send === true, checker.next ? named(checker.next) : '');
        if (READINESS_WORDS[previous.readiness]) {
            set.append(made('p', 'recipient-checker-why', `The checker it has now: ${READINESS_WORDS[previous.readiness]}.`));
        }
        for (const reason of [checker.keep_reason, checker.send_reason].filter(Boolean)) {
            set.append(made('p', 'recipient-checker-why', String(reason)));
        }
        // Nothing is preselected, even an only open answer: where Safety checks actions is the owner's own choice.
        chosen = () => (keep.checked ? 'keep' : send.checked ? 'send' : '');
        container.append(set);
    }
    return { blocked: blockedChecker(preview),
        answer: () => ({ fingerprint: String(preview?.fingerprint || ''), ...(chosen ? { checker: chosen() } : {}) }) };
}

/** The shared confirm dialog around a preview: resolves its answer, or false when cancelled or nothing needs it. */
export async function confirmRecipients({ preview, dialog = openConfirmDialog, doc = globalThis.document,
    title = 'What goes to a server engine', confirmLabel = 'Confirm and save' } = {}) {
    if (!preview?.fingerprint) return false;
    const blocked = blockedChecker(preview);
    // Confirming with Safety's question unanswered chooses nothing for the owner: the dialog asks again.
    for (let unchosen = false; ; unchosen = true) {
        let view = null;
        const confirmed = await dialog({
            title, confirmLabel: blocked ? 'OK' : confirmLabel, alert: blocked,
            body: blocked ? 'This change cannot be confirmed here. Nothing was saved.'
                : unchosen ? 'Choose where Safety checks actions, or Cancel: nothing is saved until you confirm.'
                    : 'Nothing is saved until you confirm. Cancel changes nothing.',
            content: { label: 'What goes there', mount(container) { view = mountDisclosure(container, preview, { doc }); } },
        });
        if (!confirmed || !view || view.blocked) return false;
        const answer = view.answer();
        if (answer.checker !== '') return answer;
    }
}

/** One save that may need the owner's answer about a server engine: `send(answer)` sends the same change with it. */
export async function withRecipients(send, { ask = (preview) => confirmRecipients({ preview }) } = {}) {
    let answer = null;
    for (let round = 1; ; round += 1) {
        try {
            return await send(answer);
        } catch (error) {
            const preview = recipientsOf(error);
            if (!preview || round >= ROUNDS) throw error;
            // An answer the server refused because what goes there changed is never sent on unasked: when the new
            // composition needs no answer, the owner chooses again (the change itself is not repeated here).
            if (answer && !preview.fingerprint) throw error;
            answer = preview.fingerprint ? await ask(preview) : null;  // a first preview that needs nothing: as it is
            if (preview.fingerprint && !answer) {
                throw Object.assign(new Error('Nothing was saved.'), { declined: true, body: { saved: false } });
            }
        }
    }
}
