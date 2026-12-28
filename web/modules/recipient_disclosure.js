/**
 * What a change would newly send to a server engine, or to any model the owner's model rules and skills may use
 * (model_routing.js), shown before it is saved (docs/DESIGN.md "What goes to a server engine"; the rules:
 * ouroboros/remote_recipients.py). The composition and its words are the server's preview, never this page's guess: a
 * change the server refuses with 409 `remote_recipient_unconfirmed` carries it, and so does one asked only for its
 * preview (`remote_recipient_preview`, nothing saved). Each recipient is one engine as this Mac reaches it and the
 * model source used there, or a direct source named in one line. The owner's answer goes
 * back on the same request as `recipient_confirmation` `{ fingerprint, checker }`: `keep` sets Safety's own slot to the
 * checker it has now, `send` sends its checks there too or with Main's new model, each only where the preview says it is
 * open here and only as the owner chose it (nothing is preselected). A composition that changed meanwhile is refused
 * again with the new one and shown again.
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
import { API_PROVIDER_LABELS, sourcePresentation } from './harness_presentation.js';
import { fmt, tr, translateString } from './i18n.js';

export const CONFIRMATION_FIELD = 'recipient_confirmation';
export const UNCONFIRMED = 'remote_recipient_unconfirmed';
export const PREVIEWED = 'remote_recipient_preview';
export const PICK_ORIGINAL_MODEL = 'To send the original video, audio or PDF, pick a model by name in the chat.';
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
    if (code !== UNCONFIRMED && code !== PREVIEWED) return null;
    return body.recipients && typeof body.recipients === 'object' ? body.recipients : null;
}

const sendsOf = (found) => (Array.isArray(found?.sends) ? found.sends : []);
const recipientsIn = (preview) => (Array.isArray(preview?.recipients) ? preview.recipients : []);
const isPluginSend = ({ scope }) => scope === 'router' || scope === 'lead' || scope === 'plugin_tool';
const isEngine = ({ engine, ssh_host, store }) => Boolean(engine || ssh_host || store);
const REMOTE_IDENTITY = ['engine', 'ssh_host', 'engine_home', 'store', 'principal', 'source'];  // remote_recipients.IDENTITY
// Keep the dot with the words it separates as the heading or model name wraps on a phone.
const PLUGIN_SEPARATOR = '\u00a0·\u00a0';
// The model itself, without the route it is reached through (`openai::`, `claudexor@vps::codex=`).
const modelWords = (model) => String(model || '').replace(/^(?:[^=]*?::)?(?:[\w.-]+=)?/, '');
/** The usual server-engine preview is grouped by the host. A plugin preview names one row per model; only the same
 *  recipient shares a block. At that destination, leads receiving the same data share a line. */
function gathered(recipients) {
    const blocks = [], told = new Map();
    for (const found of recipients) {
        let key = found;
        if (isEngine(found)) {
            const identity = REMOTE_IDENTITY.map((field) => found[field]);
            if (identity.every(Boolean) && sendsOf(found).some(isPluginSend)) key = JSON.stringify(identity);
        } else {
            key = JSON.stringify([found.label, found.source, found.target]);
        }
        if (!told.has(key)) {
            told.set(key, { ...found, sends: [] });
            blocks.push(told.get(key));
        }
        const { sends } = told.get(key);
        for (const send of sendsOf(found)) {
            const same = send.scope === 'lead' && sends.find((row) => row.scope === 'lead' && row.carries === send.carries);
            if (same) same.models.push(send.model);
            else sends.push({ ...send, models: [send.model] });
        }
    }
    return blocks;
}
/** The wire gives a plugin's API connection ID; display the known provider's name without losing its connection. */
function recipientName(found, plugin) {
    const label = String(found.label || found.engine || found.source || '');
    if (!plugin || isEngine(found)) return label;
    const [provider, connection] = label.split('@', 2);
    return Object.hasOwn(API_PROVIDER_LABELS, provider)
        ? [API_PROVIDER_LABELS[provider], connection].filter(Boolean).join(PLUGIN_SEPARATOR) : label;
}

// The locked writer names what would change, not whether any particular file can be sent. A single explicit
// media:true proposes adding permission; media:false proposes withdrawal. Absence proves neither.
export function mediaSharingChange(preview, scope = '', engine = '') {
    if (!preview?.fingerprint) return null;
    const choices = recipientsIn(preview).filter((recipient) => !engine || recipient?.engine === engine)
        .flatMap(sendsOf).filter((send) => (!scope || send?.scope === scope) && typeof send?.media === 'boolean');
    return choices.length === 1 ? choices[0].media : null;
}

const mediaPreview = (scope, engine = '') => ({ preview: true, media_scope: scope, ...(engine ? { engine } : {}) });

/** A no-save preview that answered with nothing to send: asked of a named engine, the choice's model does not reach
 *  it. A refusal, another shape or a failed request is not this answer. */
export function previewsNothing(error) {
    const body = error?.body || error?.payload || error;
    const preview = (body?.code || body?.reason_code) === PREVIEWED ? recipientsOf(error) : null;
    return preview?.needed === false && preview.fingerprint === ''
        && Array.isArray(preview.recipients) && preview.recipients.length === 0;
}

/** Observe the scope's recorded permission through its existing no-save preview. Discard the fingerprint. Answers
 *  true or false; `'unused'` when the named `engine` is not where that choice's model runs; else `null` (unread). */
export async function readMediaSharing(send, scope, engine = '') {
    try { await send(mediaPreview(scope, engine)); }
    catch (error) {
        if (engine && previewsNothing(error)) return 'unused';
        const body = error?.body || error?.payload || error;
        const change = (body?.code || body?.reason_code) === PREVIEWED
            ? mediaSharingChange(recipientsOf(error), scope, engine) : null;
        if (change !== null) return !change;
    }
    return null;
}

export function mediaSharingWords(allowed, label = 'Media sharing') {
    const status = allowed === true ? tr('media.sharing.on', 'On') : allowed === false ? tr('media.sharing.off', 'Off')
        : allowed === 'unused' ? tr('media.sharing.unused', 'Not used there')
            : allowed === undefined ? tr('media.sharing.checking', 'Checking…') : tr('media.sharing.unavailable', 'Status unavailable');
    return fmt('{label} · {status}', { label: translateString(label), status });
}

function routeName(send) {
    if (send.scope === 'room') return send.room_name || send.room || 'This room';
    if (send.scope === 'main_chat') return 'Main chat';  // the chat's own model for its new work, never Main the role
    if (typeof send.media === 'boolean' && send.scope === 'work') return 'This work';
    if (typeof send.media === 'boolean' && send.scope === 'vision') return 'Vision · Image reading';
    if (send.scope === 'work') return `This work · ${ROLE_WORDS[send.role] || send.role}`;
    if (send.scope === 'work_safety') return 'This work · Safety checks';
    // Model rules (model_routing.js): the model that applies them, a model they may choose, a skill's own requests.
    if (send.scope === 'router') return 'Router model';
    if (send.scope === 'lead') return 'May lead new tasks';
    if (send.scope === 'plugin_tool') return `Skill · ${send.title || send.skill || send.role}`;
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
    const recipients = gathered(recipientsIn(preview));
    const sends = recipients.flatMap((found) => found.sends);
    for (const found of recipients) {
        const engine = isEngine(found), plugins = found.sends.some(isPluginSend);
        const separator = plugins ? PLUGIN_SEPARATOR : ' · ';
        const block = made('section', 'recipient-engine');
        block.dataset.engine = String(found.engine || '');
        block.dataset.source = String(found.source || '');
        const head = made('p', 'recipient-engine-head');
        const name = made('b', '', recipientName(found, plugins));
        name.dataset.i18nAuthored = '';
        head.append(name);
        // Only an engine has a provider of its own behind it and a store: any other source stands beside its name.
        const where = [found.ssh_host, found.engine_home, found.target, engine || !found.label ? '' : found.source]
            .filter((part) => part && typeof part === 'string').join(separator);
        if (where) head.append(verbatim(made('span', 'recipient-engine-where', `${separator}${where}`)));
        block.append(head);
        if (engine) {
            const provider = made('p', 'recipient-engine-source', 'Provider there: ');
            const source = String(found.source || '');
            provider.append(verbatim(made('code', '', plugins && source ? sourcePresentation(source).label : source)));
            block.append(provider);
        }
        if (found.store) {
            // The store's full identity on request: the short form names it, the disclosure shows it whole.
            const store = made('details', 'recipient-engine-store ui-disclosure');
            store.append(made('summary', '', `Engine store …${String(found.store).slice(-6)}`),
                verbatim(made('code', 'recipient-engine-store-id', String(found.store))));
            block.append(store);
        }
        const list = made('ul', 'recipient-sends');
        if (plugins) {
            list.classList.add('recipient-model-sends');
            list.setAttribute('role', 'list');
        }
        for (const send of found.sends) {
            const item = made('li', 'recipient-send');
            item.dataset.scope = String(send.scope || '');
            const plugin = isPluginSend(send);
            const title = made(plugin ? 'strong' : 'span', 'recipient-send-name', routeName(send));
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
            const models = send.models.map(modelWords).filter(Boolean).join(', ');
            item.append(title);
            if (models) item.append(verbatim(made('span', 'recipient-send-model', `${plugin ? separator : ' · '}${models}`)));
            // Plugin roles give the recipient and contents separate lines. The exact data categories are the host's.
            for (const fact of facts) item.append(plugin ? ' ' : ' · ', fact);
            list.append(item);
        }
        block.append(list);
        container.append(block);
    }
    if (sends.some((send) => send.scope === 'room' && typeof send.media !== 'boolean')) {
        container.append(made('p', 'recipient-note', 'Only this room is confirmed: other rooms, and checks of actions, stay where they are.'));
    }
    if (sends.some((send) => send.scope === 'main_chat' && typeof send.media !== 'boolean')) {
        container.append(made('p', 'recipient-note', 'Only the Main chat is confirmed: Main in Settings › Models, rooms and checks of actions stay where they are. A new room copies this model but not this answer: it is confirmed in that room.'));
    }
    const router = sends.some((send) => send.scope === 'router');
    const tool = sends.some((send) => send.scope === 'plugin_tool');
    if (router) container.append(made('p', 'recipient-note', 'Routing can use code, one or more model requests, or both. The task pays for its requests.'));
    if (tool) container.append(made('p', 'recipient-note', 'The tool can make several model requests. The task pays for them.'));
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
    const plugin = recipientsIn(preview).some((found) => sendsOf(found).some(isPluginSend));
    const change = mediaSharingChange(preview);
    if (change !== null) {
        title = change ? 'Allow media sharing' : 'Withdraw media sharing';
        confirmLabel = change ? 'Allow sharing' : 'Withdraw permission';
    }
    // Confirming with Safety's question unanswered chooses nothing for the owner: the dialog asks again.
    for (let unchosen = false; ; unchosen = true) {
        let view = null;
        const confirmed = await dialog({
            title, confirmLabel: blocked ? 'OK' : confirmLabel, alert: blocked,
            body: blocked ? 'This change cannot be confirmed here. Nothing was saved.'
                : unchosen ? 'Choose where Safety checks actions, or Cancel: nothing is saved until you confirm.'
                    : plugin ? 'Confirm to allow these requests.'
                    : 'Nothing is saved until you confirm. Cancel changes nothing.',
            content: { label: 'What goes there', mount(container) { view = mountDisclosure(container, preview, { doc }); } },
        });
        if (!confirmed || !view || view.blocked) return false;
        const answer = view.answer();
        if (answer.checker !== '') return answer;
    }
}

/** One save that may need the owner's answer about a server engine: `send(answer)` sends the same change with it. */
export async function withRecipients(send, { ask = (preview) => confirmRecipients({ preview }), mediaScope = '', replay = false } = {}) {
    let answer = mediaScope ? mediaPreview(mediaScope) : null;
    for (let round = 1; ; round += 1) {
        try {
            const result = await send(answer);
            // The work writer can return the already-saved receipt of a retry with the original id before judging a
            // preview. A fresh media act needs a preview first; a bare success cannot stand for a new confirmation.
            if (mediaScope && answer?.preview && !replay) throw new Error('Media sharing could not be checked.');
            return result;
        } catch (error) {
            const preview = recipientsOf(error);
            if (!preview || round >= ROUNDS) throw error;
            if (mediaScope && mediaSharingChange(preview, mediaScope) === null) throw error;
            // An answer the server refused because what goes there changed is never sent on unasked: when the new
            // composition needs no answer, the owner chooses again (the change itself is not repeated here).
            if (answer && !preview.fingerprint) throw error;
            answer = preview.fingerprint ? await ask(preview) : null;  // a first preview that needs nothing: as it is
            if (preview.fingerprint && !answer) {
                throw Object.assign(new Error('Nothing was saved.'), { declined: true, body: { saved: false } });
            }
            if (mediaScope && answer) answer = { ...answer, media_scope: mediaScope };
        }
    }
}
