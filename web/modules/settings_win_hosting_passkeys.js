import { fetchJson, jsonPost } from './api_client.js';
import { fmt } from './i18n.js';
import { errorWords, escapeHtmlAttr as escapeHtml, setResult } from './ui_primitives.js';

/* Host computer › Connections › approval from another device, and the keys Ouroboros added for this account
   (Windows only; `ouroboros/win_hosting_passkeys.py`). A passkey the owner added approves, from a browser at this
   computer's https address, what the host marks `remote`: adding or removing this standard account's own SSH keys and
   adding or removing passkeys. The page first shows the host's own words for exactly that change (the preview), then
   the browser asks the passkey with user verification. Every other change (the switch, Setup, Undo, anything that
   needs administrator rights) is approved only in the Ouroboros app on that Windows computer, and the page says so.
   The first passkey is made here and added after the owner approves it in that app, comparing the match code (a check,
   not a secret). Removing a passkey or a key Ouroboros added is a change like the others. */

const ELEVATED = 'This change needs Windows administrator rights, so it is approved only in the Ouroboros app on that Windows computer, where Windows asks for an administrator. Nothing was changed.';
const LOCAL_ONLY = 'A passkey approves only adding or removing your own SSH keys and adding or removing passkeys. Approve this change in the Ouroboros app on that Windows computer. Nothing was changed.';
const NOT_HTTPS = 'To approve from this device, open this page at the computer’s https address with a host name (not plain HTTP or an IP address). Or approve in the Ouroboros app on that Windows computer. Nothing was changed.';
const NO_PASSKEY = 'No passkey is added for this address yet. Add one below; the first one is approved in the Ouroboros app on that Windows computer. Nothing was changed.';
const CANCELLED = 'Not approved, so nothing was changed.';
const LEAD = 'With a passkey you can approve, from a browser on another device, adding or removing your own SSH keys and adding or removing passkeys. Turning connections on or off, Setup, Undo and anything that needs administrator rights are approved only in the Ouroboros app on the Windows computer itself. A passkey proves that someone holding it unlocked it; a synced passkey works on every device it syncs to.';
const ADDED_WAITS = 'Made. Now open Ouroboros on the Windows computer, Host computer → Approval from another device, press Review and add, and check that it shows the match code {code}.';

export const passkeysApi = {
    view: () => fetchJson('/api/windows-hosting/passkeys', { cache: 'no-store' }),
    registerBegin: (name) => jsonPost('/api/windows-hosting/passkeys/register/begin', name ? { name } : {}),
    registerFinish: (token, credential) => jsonPost('/api/windows-hosting/passkeys/register/finish', { token, credential }),
    add: (pending, approval) => jsonPost('/api/windows-hosting/passkeys/add', { pending, approval }),
    remove: (id, approval) => jsonPost('/api/windows-hosting/passkeys/remove', id ? { id, approval } : { approval }),
    approveBegin: (previewId) => jsonPost('/api/windows-hosting/passkeys/approve/begin', { preview_id: previewId }),
    approveFinish: (token, credential) => jsonPost('/api/windows-hosting/passkeys/approve/finish', { token, credential }),
    revokeKey: (sha, approval) => jsonPost('/api/windows-hosting/revoke-key', { sha, approval }),
};

const refused = (text, kind, lines = []) => Object.assign(new Error(text), { approval: kind, lines });

/** Whether this browser can use passkeys at this page's address: a secure https page with a host name and a browser
 *  that reads WebAuthn options as JSON. */
export function passkeysUsableHere(win = globalThis.window) {
    const where = win?.location;
    const Credential = win?.PublicKeyCredential;
    return Boolean(where && where.protocol === 'https:' && win.isSecureContext && !/^[\d.]+$|^\[/.test(where.hostname || '')
        && Credential && typeof Credential.parseRequestOptionsFromJSON === 'function'
        && typeof Credential.parseCreationOptionsFromJSON === 'function' && win.navigator?.credentials);
}

const asJson = (credential) => (typeof credential?.toJSON === 'function' ? credential.toJSON() : credential);

/** Approve the open `preview` with a passkey of this address, after the owner read its lines (`ask`); the preview's
 *  id. Throws (nothing changed) with `approval` saying why it was not approved here. */
export async function approveWithPasskey(preview, { ask, api = passkeysApi, win = globalThis.window } = {}) {
    const lines = preview?.lines || [];
    if (preview?.elevated) throw refused(ELEVATED, 'elevated', lines);
    if (preview?.remote !== true) throw refused(preview?.local_only ? `${preview.local_only[0].toUpperCase()}${preview.local_only.slice(1)}. Nothing was changed.` : LOCAL_ONLY, 'local', lines);
    const listed = await api.view();
    if (!listed?.available) throw refused(`${listed?.unavailable_reason || 'Approval from another device is not available here'}. Approve in the Ouroboros app on that Windows computer; nothing was changed.`, 'unavailable', lines);
    if (!passkeysUsableHere(win)) throw refused(NOT_HTTPS, 'unavailable', lines);
    if (!(listed.passkeys || []).some((entry) => entry.origin === win.location.origin)) throw refused(NO_PASSKEY, 'unavailable', lines);
    const confirmed = await ask({ title: preview.title || 'Approve this change?', confirmLabel: 'Approve with passkey',
        body: '{change}\n\nYour browser then asks for your passkey.', bodyParams: { change: lines.join('\n') } });  // the host's words name computers and keys
    if (!confirmed) throw refused(CANCELLED, 'cancelled');
    const begun = await api.approveBegin(preview.preview_id);
    let credential;
    try {
        credential = await win.navigator.credentials.get({ publicKey: win.PublicKeyCredential.parseRequestOptionsFromJSON(begun.options) });
    } catch (error) {
        throw refused(error?.name === 'NotAllowedError' ? CANCELLED : fmt('The passkey did not answer: {error}', { error: error?.message || error }), 'cancelled');
    }
    const done = await api.approveFinish(begun.token, asJson(credential));
    if (!done?.approved) throw refused('The passkey’s approval did not reach Ouroboros, so nothing was changed. Try again.', 'failed');
    return preview.preview_id;
}

/** Make a passkey for this address in this browser; the pending one's `{pending_id, code, fingerprint}`. */
export async function makePasskey({ api = passkeysApi, win = globalThis.window, name = '' } = {}) {
    if (!passkeysUsableHere(win)) throw refused(NOT_HTTPS.replace('To approve', 'To add a passkey'), 'unavailable');
    const begun = await api.registerBegin(name);
    let credential;
    try {
        credential = await win.navigator.credentials.create({ publicKey: win.PublicKeyCredential.parseCreationOptionsFromJSON(begun.options) });
    } catch (error) {
        throw refused(error?.name === 'NotAllowedError' ? 'No passkey was made.' : fmt('The passkey was not made: {error}', { error: error?.message || error }), 'cancelled');
    }
    return api.registerFinish(begun.token, asJson(credential));
}

const own = (value) => `<span data-i18n-authored>${escapeHtml(value)}</span>`;  // a name or an address beside the page's words
/** `named`: the title is a name someone gave, shown as written. */
const row = (title, meta, action = '', named = false) => '<div class="ui-row settings-row"' + (action ? '' : ' data-no-actions') + '>'
    + `<p class="ui-row-title"${named ? ' data-i18n-authored' : ''}>${title}</p><div class="ui-row-meta"><span class="ui-status">${meta}</span></div>`
    + (action ? `<div class="ui-row-actions">${action}</div>` : '') + '</div>';
const button = (attr, value, words) => `<button type="button" class="btn btn-default btn-sm ui-hit-area" ${attr}="${escapeHtml(value)}">${words}</button>`;

/** The keys block: each key Ouroboros added to this account's own key file, with Remove. */
export function managedKeysHtml(managed) {
    if (managed?.admin) {
        return '<p class="settings-card-note">This account’s keys are in the administrators’ shared list. Removing one needs Windows administrator rights on this computer: Undo setup, or by hand.</p>';
    }
    const keys = managed?.keys || [];
    if (managed?.error) return `<p class="settings-card-note" data-tone="danger">${escapeHtml(fmt('Could not read your key file: {error}', { error: managed.error }))}</p>`;
    if (!keys.length) return '';
    return '<p class="ui-row-title">Keys Ouroboros added for your account</p>' + keys.map((key) => row(escapeHtml(key.comment || key.type),
        `<code>${escapeHtml(key.fingerprint)}</code>`, button('data-win-hosting-key-remove', key.sha, 'Remove'), true)).join('')
        + '<p class="settings-card-note">Removing a key takes the line Ouroboros added out of your own key file and needs no administrator rights; the SSH server, its firewall rule and your other keys stay. A linked computer keeps its link until you remove it in Circles.</p>';
}

/** The owner's words after a key was removed (`{removed, elsewhere, keys, keys_error}`). */
export function keyRemovedLine(answer = {}) {
    const elsewhere = answer.elsewhere || [];
    const text = ['Removed the line Ouroboros added for key {key} from your own key file.', elsewhere.length ? 'The file still has {lines}, as it was.' : '',
        'Other ways of signing in and connections already open are unchanged. A linked computer keeps its link until you remove it in Circles.',
        answer.keys_error ? 'The key list could not be read again: {error}' : ''].filter(Boolean).join(' ');
    return { tone: elsewhere.length || answer.keys_error ? 'warn' : 'ok', text: fmt(text, { key: answer.removed || '', lines: elsewhere.join('; '), error: answer.keys_error }) };
}

/** The approval-from-another-device block for the passkeys view `listed`. */
export function passkeysHtml(listed, { desktop = false, win = globalThis.window } = {}) {
    if (!listed) return '';
    if (!listed.available) return `<p class="settings-card-note">${escapeHtml(`Approval from another device is not available: ${listed.unavailable_reason}.`)}</p>`;
    const added = (listed.passkeys || []).map((entry) => row(escapeHtml(entry.name),
        `${own(`${entry.origin} · ${entry.fingerprint}`)}${entry.last_used ? ` · last used ${escapeHtml(`${String(entry.last_used).slice(0, 16).replace('T', ' ')} UTC`)}` : ''}`,
        button('data-win-hosting-passkey-remove', entry.id, 'Remove'), true));
    const waiting = (listed.pending || []).map((entry) => row(escapeHtml(fmt('{name} (waiting to be added)', { name: entry.name })),
        `${own(entry.origin)} · match code <strong data-i18n-authored>${escapeHtml(entry.code)}</strong>`,
        button('data-win-hosting-passkey-review', entry.pending_id, 'Review and add')));
    const canMake = !desktop && passkeysUsableHere(win);
    const make = canMake ? button('data-win-hosting-passkey-make', 'make', 'Add a passkey on this device') : '';
    const off = added.length ? button('data-win-hosting-passkey-off', 'all', 'Turn off approval from other devices') : '';
    const how = canMake ? '' : `<p class="settings-card-note">${desktop
        ? 'To add a passkey, open this computer’s https address in the browser of your other device and press Add a passkey there; then review it here.'
        : escapeHtml(NOT_HTTPS.replace('To approve from this device', 'To add a passkey').replace(' Nothing was changed.', ''))}</p>`;
    return `<p class="ui-row-title">Approval from another device</p><p class="settings-card-note">${escapeHtml(LEAD)}</p>`
        + added.join('') + waiting.join('') + how + (make || off ? `<div class="ui-action-row">${make}${off}</div>` : '');
}

/** Bind the blocks in `section`: `approve(operation, fields)` is the card's approval (desktop dialog or passkey),
 *  `show(line)` its status line, `refresh()` rereads the card. Returns the click handler to remove on dispose. */
export function bindPasskeyBlocks(section, { approve, show, refresh, api = passkeysApi, win = globalThis.window }) {
    const status = (line) => (show ? show(line) : setResult(section.querySelector('[data-win-hosting-status]'), line));
    const words = (error) => (error?.approval ? { tone: error.approval === 'failed' ? 'danger' : 'warn', text: error.message, authored: error.authored } : errorWords(error, { authored: 'server' }));
    const actions = {
        'key-remove': async (sha) => {
            const approval = await approve('revoke_key', { sha });
            const answer = await api.revokeKey(sha, approval);
            status(keyRemovedLine(answer));
        },
        'passkey-remove': async (id) => {
            const approval = await approve('remove_passkey', { id });
            await api.remove(id, approval);
            status({ tone: 'ok', ends: true, text: 'Passkey removed. Approvals it gave that were not used yet are withdrawn; your SSH keys stay.' });
        },
        'passkey-off': async () => {
            const approval = await approve('remove_passkey', {});
            await api.remove('', approval);
            status({ tone: 'ok', ends: true, text: 'Approval from other devices is off. Changes are now approved only in the Ouroboros app on the Windows computer.' });
        },
        'passkey-review': async (pending) => {
            const approval = await approve('add_passkey', { pending });
            await api.add(pending, approval);
            status({ tone: 'ok', ends: true, text: 'Passkey added. It approves changes that need no administrator rights from its website.' });
        },
        'passkey-make': async () => {
            const made = await makePasskey({ api, win });
            status({ tone: 'muted', text: fmt(ADDED_WAITS, { code: made.code }) });
            const listed = await api.view();
            if ((listed?.passkeys || []).some((entry) => entry.origin === win.location.origin)) await actions['passkey-review'](made.pending_id);
        },
    };
    const onClick = async (event) => {
        const target = event?.target?.closest?.('[data-win-hosting-key-remove],[data-win-hosting-passkey-remove],[data-win-hosting-passkey-off],[data-win-hosting-passkey-review],[data-win-hosting-passkey-make]');
        if (!target || target.disabled) return;
        const name = Object.keys(actions).find((key) => target.hasAttribute(`data-win-hosting-${key}`));
        target.disabled = true;
        try {
            await actions[name](target.getAttribute(`data-win-hosting-${name}`));
        } catch (error) {
            status(words(error));
        } finally {
            target.disabled = false;
            void refresh?.();
        }
    };
    section.addEventListener('click', onClick);
    return () => section.removeEventListener('click', onClick);
}
