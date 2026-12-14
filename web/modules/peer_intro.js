// Introduce an Ouroboros (DESIGN "Circles and Add", Your Ouroboroses): one sheet, the app's dialog, on each side of a
// new link between two of the owner's own computers. Invite names the other Ouroboros and shows the rule Ouroboros
// suggests, in its own words until the owner edits it. Who can log in to the other computer sets `may_start` here;
// its row's switch can change that direction later. The one-time invitation is valid for 15 minutes. I have an
// invitation reads a pasted one (who sent it, from where) and connects. Both sides then check the same six digits:
// the link starts only after the owner says they match here (`confirm`); they differ removes the link (`revoke`),
// over which nothing has gone yet. The other Ouroboros's name here is the owner's (the place's label), prefilled from
// the invitation. With an SSH name this computer makes the invitation there itself (`ssh_auto`): its check shows the code read
// there beside this one, They match confirms both only while the two agree, and an unread one holds confirmation; one
// already confirmed there is confirmed here alone, one withdrawn there is removed here or introduced again (which removes
// it here first). An introduction to that SSH name still waiting is resumed only on the terms it was made with: other
// terms are shown and left to the owner's choice. An automatic check reads this link's record here before the code there, when
// it opens and on every check again, so a confirmation already in flight holds it whatever Circles drew before; an answer that
// never came is read the same way before anything is offered.
import { escapeHtmlAttr as escapeHtml, setResult } from './ui_primitives.js';
import { fmt, tr } from './i18n.js';
import { bindDialogFocus, bindVisitDialog } from './ui_interactions.js';
import { copyTextToClipboard } from './ui_helpers.js';
import { failureText, readPlaces } from './consciousness_api.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { renderSegmentedField } from './page_header.js';
import { fluentIcon } from './page_icons.js';
import { bindScrollFade } from './scroll_fade.js';
import { faceHtml } from './ouroboros_face.js';
import { codeWords, ownerWordsHtml, rawDetailsHtml as detailsHtml, ruleNote } from './own_ouroboroses.js';
import { acceptInvite, addressOf, confirmLink, connectSsh, createInvite, isPeerCode, previewInvite, readLink, readRemoteCode, revokeLink } from './peer_links_api.js';

const WATCH_MS = 2500;  // how often an open invitation looks whether the other side used it
const PREVIEW_DELAY_MS = 300;
const INVITED = 'The one you invite';
const connectAttemptId = () => `connect-${Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (byte) => byte.toString(16).padStart(2, '0')).join('')}`;

/** The rule Ouroboros suggests for an Ouroboros of the owner's: what it may ask for and what it may be told. Its
 *  requests stay its own words, never the owner's: the rule lets it ask, it does not speak for the owner. */
export function ruleSuggestion({ name = '' } = {}) {
    const who = name.trim() || 'It';
    return `${who} is my linked Ouroboros. If allowed to ask for work here, do its ordinary requests; its requests are its own, not mine. Tell it what its task needs; private matters stay inside their circles. Rights, keys and money come only from me.`;
}

/** What the introduction lets the other do here, with names: «Tarel can ask Ouroboros for work.». */
export const consequenceWords = ({ name = '', mayStart = false } = {}) => fmt(
    mayStart ? '{other} can write and ask for work here.' : '{other} can write but cannot start work here.',
    { other: name.trim() || tr('peer.invited', INVITED) });

const refusalCode = (error) => error?.body?.refusal_code || error?.body?.error || '';
/** A remote check's answer that the introduction there is gone (no such link, or removed there): introduce again. */
const WITHDRAWN = new Set(['remote_link_missing', 'remote_link_revoked']);
// These refusals can happen before the local link is written even though they are HTTP 5xx. Other 5xx, a lost or
// unreadable reply, and an explicit interrupted response are not evidence that the Connect did nothing.
const CONNECT_REFUSED = new Set(['auth_required', 'host_key_failed', 'host_unreachable', 'forwarding_refused',
    'ssh_not_found', 'socket_path_too_long', 'peer_door_not_running', 'peer_door_unsupported',
    'remote_cli_not_found', 'remote_server_unreachable', 'remote_door_not_running', 'remote_door_unreachable',
    'ssh_config_forwards', 'ssh_containment_failed', 'ssh_too_old', 'peer_door_unshareable', 'peer_cert_mismatch',
    'peer_door_tls_invalid', 'peer_door_bind_failed']);
function connectUnconfirmed(error) {
    const code = error?.body?.refusal_code, status = error?.status;
    if (typeof code !== 'string' || !code || !Number.isInteger(status)) return true;
    if (['response_interrupted', 'introduce_unreachable', 'connect_attempt_recorded', 'link_connecting'].includes(code)
        || status === 408 || status === 504) return true;
    if (code === 'introduce_refused') return false;
    return !(status >= 400 && status < 500) && !CONNECT_REFUSED.has(code);
}
/** A write whose answer never came or was no typed refusal (a lost or unreadable reply, a gateway's own error): the host
 *  may have committed it, so the sheet reads what stands before it offers anything else. A typed refusal is an answer:
 *  the confirmation it refused was not written here. */
const answerLost = (error) => !Number.isInteger(error?.status) || typeof error?.body?.refusal_code !== 'string' || !error.body.refusal_code;

/** A refusal of an introduction door in the owner's words (never raw SSH stderr), the other computer by its SSH name. */
export function introFailure(error, { alias = '' } = {}) {
    return refusalWords(refusalCode(error), error, alias) || failureText(error);
}

/** The owner's words for a known refusal code, '' for any other. */
function refusalWords(code, error, alias) {
    const detail = error?.body?.detail || (error?.body?.error && error.body.error !== code ? error.body.error : '');
    const there = alias || tr('peer.there', 'the other computer');
    return {
        invite_invalid: tr('peer.invite.invalid', 'This is not an Ouroboros invitation.'),
        invite_expired: tr('peer.invite.expired', 'This invitation has expired. Ask for a new one.'),
        invite_used: tr('peer.invite.used', 'This invitation was already accepted here.'),
        same_install: tr('peer.invite.same', 'This invitation comes from this same Ouroboros.'),
        introduce_unreachable: tr('peer.invite.unreachable', 'The other Ouroboros did not answer. Is it running?'),
        introduce_refused: fmt('The other Ouroboros refused: {detail}', { detail: error?.body?.detail || code }),
        auth_required: detail || tr('peer.ssh.auth_required', 'SSH needs your sign-in. Unlock your SSH key (ssh-agent), then try again.'),
        host_key_failed: detail || tr('peer.ssh.host_key', 'SSH could not verify that computer’s host key. Check your SSH known_hosts file.'),
        forwarding_refused: detail || tr('peer.ssh.forwarding', 'That computer refused SSH forwarding (AllowTcpForwarding or AllowStreamLocalForwarding).'),
        remote_door_unreachable: detail || tr('peer.ssh.door_unreachable', 'The other Ouroboros is not running or its letters door is closed.'),
        host_unreachable: detail || tr('peer.ssh.unreachable', 'Cannot reach that computer over SSH.'),
        remote_cli_not_found: detail || tr('peer.ssh.cli_missing', 'Ouroboros CLI was not found on that computer; install it on PATH or use I have an invitation.'),
        remote_server_unreachable: detail || tr('peer.ssh.server_down', 'Ouroboros is not running on that computer.'),
        response_interrupted: detail || tr('peer.ssh.interrupted', 'The connection was interrupted before the reply finished; check status before retrying.'),
        remote_cli_failed: fmt('The ouroboros command on {alias} failed.', { alias: there }),
        remote_cli_output_too_large: fmt('The reply from {alias} was too long to read.', { alias: there }),
        remote_door_not_running: fmt('Ouroboros on {alias} is running, but its letters door is not. Restart Ouroboros there, then try again.', { alias: there }),
        remote_code_unreadable: fmt('Could not read the code on {alias}.', { alias: there }),
        remote_code_mismatch: tr('peer.code.mismatch.here_only', 'The codes differ, so this computer did not confirm the link.'),
        remote_link_missing: fmt('The introduction was withdrawn on {alias}.', { alias: there }),
        remote_link_revoked: fmt('The introduction was withdrawn on {alias}.', { alias: there }),
        remote_link_confirmed: fmt('Ouroboros on {alias} reported confirmation without a readable code.', { alias: there }),
        pairing_terms_unconfirmed: detail || tr('peer.pair.terms', 'Could not verify this link and both permissions.'),
        remote_confirm_unconfirmed: detail || tr('peer.confirm.unconfirmed', 'Could not confirm whether the link started.'),
        not_ssh_auto: tr('peer.code.no_auto_check', 'This link does not have an automatic code check on this computer.'),
        place_gone: 'The place for this link was disconnected on this computer.',
        link_not_pending: tr('peer.code.not_pending', 'This link is no longer waiting for its code check.'),
        ssh_not_found: tr('peer.ssh.missing', 'The ssh command (OpenSSH Client) was not found on this computer.'),
        socket_path_too_long: detail || tr('peer.ssh.socket_long', 'The data folder path is too long for an SSH Unix socket.'),
        invalid_ssh_alias: detail || tr('peer.ssh.alias_invalid', 'Enter a valid SSH host name from your SSH config.'),
        peer_door_not_running: tr('peer.door.down', 'The local letters door is not running.'),
        peer_door_bind_failed: tr('peer.door.down', 'The local letters door is not running.'),
        peer_door_tls_invalid: detail || tr('peer.door.tls_invalid', 'The key of this computer’s letters door cannot be used, so the link was not opened.'),
        peer_door_unsupported: detail || tr('peer.door.unsupported', 'This system cannot carry a link to another computer.'),
        ssh_config_forwards: detail || tr('peer.ssh.config_forwards', 'Your SSH config adds port forwards for this host; use a host entry without LocalForward, RemoteForward or DynamicForward.'),
        remote_shell_unsupported: detail || fmt('SSH on {alias} opens Git Bash, which changes the arguments of Windows programs. Set the OpenSSH DefaultShell there to cmd.exe or PowerShell, or create an invitation there and paste it here.', { alias: there }),
        peer_cert_mismatch: detail || fmt('The letters door on {alias} has another certificate than its invitation named. Introduce that Ouroboros again.', { alias: there }),
        ssh_containment_failed: detail || tr('peer.ssh.containment', 'Windows could not contain ssh.exe, so it was not started.'),
        peer_door_unshareable: detail || tr('peer.ssh.door_unshareable', 'Windows networking on this computer will not let ssh.exe keep the letters door open, so it was not started. A network add-on (an older VPN, firewall or antivirus layer) can cause this: update or remove it, then try again.'),
        ssh_too_old: detail || tr('peer.ssh.too_old', 'This computer’s OpenSSH Client is older than 7.7. Update Windows (Windows Update) or install the current Win32-OpenSSH release, then try again.'),
        gateway_ports_exposed: detail || fmt('The return port on {alias} may be open to the network, so SSH was stopped. Set GatewayPorts no for the SSH server on {alias}, then try again.', { alias: there }),
    }[code] || '';
}

/** Optional technical SSH stderr shown only behind a collapsed Details disclosure. */
export function introFailureDetail(error) {
    return String(error?.body?.ssh_detail || '').trim();
}

/** The rule's field is as tall as its words, so nothing in it is cut (a measured value in its own custom property). */
function fitRule(textarea) {
    if (!textarea) return;
    textarea.style.setProperty('--peer-rule-height', 'auto');
    textarea.style.setProperty('--peer-rule-height', `${textarea.scrollHeight + 2}px`);
}

/** A field with its label (the label names the control; its help describes it, under it). */
const field = (key, label, control, help = '', hook = '') => `<div class="ui-field"><label class="ui-field"><span class="peer-field-label"${hook}>${escapeHtml(label)}</span>${control}</label>${help
    ? `<span class="ui-field-help" id="peer-intro-${key}-help"${key === 'rule' ? ' data-intro-rule-help' : ''}>${escapeHtml(help)}</span>` : ''}</div>`;
const button = (attr, label, primary = false, small = false) => `<button type="button" class="btn${primary ? '' : ' btn-default'}${small ? ' btn-sm' : ''}"${primary ? ' data-primary' : ''} ${attr}>${escapeHtml(label)}</button>`;
/** Until the owner edits the rule it is Ouroboros's suggestion, in the field's own ink; edited, it is their words. */
const ruleHelp = (edited) => (edited ? tr('places.add.note', 'Your words become the place’s first note.') : tr('peer.rule.help', 'Suggested by Ouroboros. Edit it freely.'));

const computerQuestion = (name) => name
    ? fmt('Who can log in to {name}’s computer?', { name })
    : tr('peer.computer.question', 'Who can log in to the other Ouroboros’s computer?');
const requestChoiceMade = (form) => typeof form.mayStart === 'boolean';
const requestConsequence = (form, name) => requestChoiceMade(form)
    ? consequenceWords({ name, mayStart: form.mayStart })
    : tr('peer.computer.choose', 'Both of you can write. Choose whether the other Ouroboros can ask for work here.');

/** What Introduce lets this side ask of the other there: with an SSH name Connect itself allows it (connect-ssh sends
 *  `remote_may_start`), else the other side decides at its own introduction. */
const thereWords = (alias, name) => (alias
    ? fmt('Connect also lets this Ouroboros ask {other} for work there; you can turn that off in Circles on {alias}.',
        { other: name || tr('peer.other', 'the other Ouroboros'), alias })
    : tr('peer.intro.there', 'The other side decides whether you can ask for work there.'));

const sshFieldHelp = (inviting, alias) => {
    if (!inviting) return tr('peer.ssh.accept.help', 'Enter the host from your SSH config for the computer that created this invitation.');
    return alias
        ? fmt('Uses your SSH config for {alias}. Runs over your own ssh, no keys copied.', { alias })
        : tr('peer.ssh.invite.help', 'Optional. Leave empty for this computer, or enter a host from your SSH config to connect another computer.');
};

function composeHtml(form) {
    const inviting = form.mode === 'invite';
    const sshAlias = String(form.sshAlias || '').trim();
    const modes = renderSegmentedField({ target: 'peer-intro-mode', modifier: 'data-intro-mode', chosen: form.mode, label: tr('peer.intro', 'Introduce an Ouroboros'),
        options: [{ value: 'invite', label: tr('peer.mode.invite', 'Invite') }, { value: 'accept', label: tr('peer.mode.accept', 'I have an invitation') }] });
    const preview = form.preview;
    const isRemotePreview = !inviting && Boolean(preview?.remote);
    const fromHome = preview ? (preview.remote ? tr('peer.from.another_computer', 'Another computer') : addressOf(preview.peerUrl)) : '';
    const paste = inviting ? '' : field('paste', tr('peer.invitation', 'Invitation'),
        `<input class="ui-control peer-invite-field" type="text" spellcheck="false" autocomplete="off" data-intro-paste data-i18n-authored value="${escapeHtml(form.invite)}">`)
        + (preview ? `<div class="peer-from"><span class="peer-from-label">${escapeHtml(tr('peer.from', 'From'))}</span>${faceHtml(preview.peerInstallId, 36)}
            <span class="peer-from-words"><span class="peer-from-name" data-i18n-authored>${escapeHtml(preview.peerLabel || 'Ouroboros')}</span><span class="peer-from-home" data-i18n-authored>${escapeHtml(fromHome)}</span></span></div>`
            : form.previewError ? `<p class="ui-status" role="alert" data-i18n-skip data-tone="error">${escapeHtml(form.previewError)}</p>` : '');
    const sshField = inviting || isRemotePreview ? `<div class="ui-field"><label class="ui-field"><span class="peer-field-label">${escapeHtml(tr('peer.ssh.label', 'SSH name'))}</span>`
        + `<input class="ui-control" type="text" maxlength="255" spellcheck="false" autocomplete="off" data-intro-ssh data-i18n-authored aria-describedby="peer-intro-ssh-help" value="${escapeHtml(form.sshAlias || '')}" placeholder="${escapeHtml(tr('peer.ssh.placeholder', 'e.g. my-server'))}"></label>`
        + `<span class="ui-field-help" id="peer-intro-ssh-help" data-intro-ssh-help data-i18n-skip>${escapeHtml(sshFieldHelp(inviting, sshAlias))}</span></div>` : '';
    const nameHelp = inviting ? tr('peer.name.invite.help', 'What it is called here. Empty: the name it gives itself.')
        : tr('peer.name.help', 'What it is called here: in Circles and on its letters.');
    const name = inviting || preview ? field('name', tr('peer.name', 'Name'), `<input class="ui-control" type="text" maxlength="120" spellcheck="false" autocomplete="off" data-intro-name data-i18n-authored aria-describedby="peer-intro-name-help" value="${escapeHtml(form.name)}" placeholder="${escapeHtml(preview?.peerLabel || 'Ouroboros')}">`, nameHelp) : '';
    const shown = inviting ? form.name.trim() : form.name.trim() || preview?.peerLabel || '';
    const fromThere = preview ? `<p class="ui-field-help" data-i18n-skip>${escapeHtml(preview.remoteMayStart === true
        ? tr('peer.invite.reported.yes', 'This invitation says you may ask for work there.') : preview.remoteMayStart === false
            ? tr('peer.invite.reported.no', 'This invitation says you may write but not start work there.')
            : tr('peer.invite.reported.unknown', 'The invitation does not say whether you may start work there.'))}</p>`
        : inviting ? `<p class="ui-field-help" data-intro-there data-i18n-skip>${escapeHtml(thereWords(sshAlias, shown))}</p>` : '';
    const ruleLabel = inviting && !shown ? tr('peer.rule.invite', 'Your rule for the one you invite') : fmt('Your rule for {name}', { name: shown });
    const rule = inviting || preview ? field('rule', ruleLabel, `<textarea class="ui-control peer-rule-field${form.ruleEdited ? ' consciousness-owner-words' : ''}" rows="4" maxlength="2000" data-intro-rule data-i18n-authored spellcheck="false" aria-describedby="peer-intro-rule-help">${escapeHtml(form.rule)}</textarea>`,
        ruleHelp(form.ruleEdited), ' data-intro-rule-label data-i18n-skip') : '';
    const question = computerQuestion(shown);
    const requests = `<div class="ui-field"><span class="peer-field-label" data-intro-computer-label data-i18n-skip>${escapeHtml(question)}</span>${renderSegmentedField({
        target: 'peer-intro-computer', modifier: 'data-intro-computer', label: question,
        chosen: requestChoiceMade(form) ? (form.mayStart ? 'private' : 'shared') : '',
        options: [{ value: 'private', label: tr('peer.computer.private', 'Only me') },
            { value: 'shared', label: tr('peer.computer.shared', 'Other people too') }],
    })}</div>`;
    const then = `<p class="ui-field-help" data-intro-then data-i18n-skip>${escapeHtml(requestConsequence(form, shown))}</p>`;
    return modes + paste + (inviting || preview ? name + sshField + requests + then + fromThere + rule : '');
}

/** An invitation's two parts for its one line: all but its last 12 characters, which stay in view after the ellipsis.
 *  Together they are the whole value, character for character. */
export function inviteParts(invite) {
    const value = String(invite || '');
    return value.length > 24 ? [value.slice(0, -12), value.slice(-12)] : [value, ''];
}

function invitedHtml(state) {
    const { invitation, form } = state;
    const expired = state.expired;
    const status = expired ? tr('peer.invite.expired.own', 'Expired. Create a new invitation.') : tr('peer.invite.unused', 'Not used yet');
    const shown = form.name.trim();
    // The invitation is one read-only line with Copy beside it in an action row, Copy its primary: its start
    // ellipsized, its last characters kept, the value whole in the page, so selecting it takes all of it; Copy copies it
    // whole and writes its result under.
    const [head, tail] = inviteParts(invitation.invite);
    return `<div class="ui-field"><span class="peer-field-label" id="peer-intro-invite-label">${escapeHtml(tr('peer.invitation', 'Invitation'))}</span>
        <div class="ui-action-row peer-invite-row"><output class="ui-control ui-control-readonly peer-invite-field" tabindex="0" data-intro-token data-i18n-authored aria-labelledby="peer-intro-invite-label" aria-describedby="peer-intro-invite-help"><span class="peer-invite-head">${escapeHtml(head)}</span><span class="peer-invite-tail">${escapeHtml(tail)}</span></output>
        ${button(`data-intro-copy${expired ? ' disabled' : ''}`, tr('peer.copy', 'Copy'), !expired)}</div><span class="ui-result" data-intro-copied role="status"></span>
        <span class="ui-field-help" id="peer-intro-invite-help">${escapeHtml(tr('peer.invite.help', 'Works once, for the next 15 minutes. At the other Ouroboros open Circles, press Introduce an Ouroboros and paste it under I have an invitation.'))}</span></div>
        <p class="ui-status" role="status" data-intro-use data-tone="muted">${escapeHtml(status)}</p>
        <div class="own-rule"><p class="peer-field-label" data-i18n-skip>${escapeHtml(shown ? fmt('Your rule for {name}', { name: shown }) : tr('peer.rule.invite', 'Your rule for the one you invite'))}</p>
        ${ownerWordsHtml(form.rule)}</div>`;
}

/** A manual invitation is checked by the owner on each side. An automatic one needs a verified pair and a
 *  reported remote check before it can proceed. A recorded submission can only be completed from confirmation there. */
export function codeStanding(state) {
    const link = state.link || {};
    if (!link.autoSsh) return 'manual';
    if (['reading', 'refused', 'withdrawn'].includes(state.remoteRead)) return state.remoteRead;
    const waiting = state.confirmationUncertain || link.sshPendingStep === 'confirm';
    if (state.remoteRead === 'failed' || !isPeerCode(link.remoteCode)) return waiting || link.sshPendingStep ? 'unconfirmed' : 'failed';
    if (link.remoteCode !== link.code) return 'differ';
    if (waiting && link.remoteCodeCheck !== 'confirmed') return 'unconfirmed';
    if (link.remoteCodeCheck === 'confirmed') return 'confirmed';
    return link.remoteCodeCheck === 'pending' ? 'pair' : 'unreported';
}
const matchHeld = (standing) => !['manual', 'pair', 'confirmed'].includes(standing);
const removeHereOnly = (state, standing) => Boolean(state.link.sshPendingStep || state.confirmationUncertain)
    || (matchHeld(standing) && standing !== 'differ');

function codeHtml(state, standing) {
    const { link } = state;
    const pair = `<div class="peer-pairline">${faceHtml('', 36, { own: true })}<span class="peer-pair-link" aria-hidden="true">${fluentIcon('link', 16)}</span>${faceHtml(link.seed, 36)}</div>`;
    const codeRow = (label, code, skip = false) => `<div class="peer-code-row"><span class="peer-field-label"${skip ? ' data-i18n-skip' : ''}>${escapeHtml(label)}</span><span class="peer-code" data-i18n-authored>${escapeHtml(codeWords(code))}</span></div>`;
    const hereRow = codeRow(tr('peer.code.here', 'Code here'), link.code);
    const alias = link.sshAlias || link.name;
    const foot = `<p class="consciousness-foot">${escapeHtml(tr('peer.code.note', 'The link starts only after you say they match.'))}</p>`;
    const both = () => `<div class="peer-codes-pair">${hereRow}${codeRow(fmt('Code on {alias}', { alias }), link.remoteCode, true)}</div>`;
    if (standing === 'pair' || standing === 'differ' || standing === 'confirmed') {
        // Each code once; one sentence says what They match does, or, when they differ, not to confirm.
        const said = standing === 'differ'
            ? `<p class="ui-status" role="alert" data-i18n-skip data-tone="error">${escapeHtml(removeHereOnly(state, standing)
                ? tr('peer.code.mismatch.here', 'The codes differ. Do not confirm: choose Remove here to remove this side only.')
                : tr('peer.code.mismatch', 'The codes differ. Do not confirm: choose They differ to remove the link.'))}</p>`
            : `<p class="own-text" data-i18n-skip>${escapeHtml(standing === 'confirmed'
                ? fmt('{name} on {alias} already confirmed this link. Confirm here to start it.', { name: link.name, alias })
                : tr('peer.code.both', 'Choosing They match starts the link on both computers.'))}</p>`;
        return `${pair}${both()}${said}`;
    }
    if (standing === 'reading') {
        return `${pair}${hereRow}<p class="ui-status" role="status" data-i18n-skip data-tone="muted">${escapeHtml(fmt('Reading the code on {alias}…', { alias }))}</p>`;
    }
    if (standing === 'withdrawn') {
        return `${pair}<p class="ui-status" role="alert" data-i18n-skip data-tone="warn">${escapeHtml(fmt('The introduction was withdrawn on {alias}.', { alias }))}</p>${detailsHtml(state.remoteDetail)}`
            + `<p class="own-text" data-i18n-skip>${escapeHtml(fmt('Remove this link here, then introduce {name} again.', { name: link.name }))}</p>`;
    }
    if (standing === 'unconfirmed') {
        const reason = state.remoteError || (link.sshPendingStep === 'confirm'
            ? tr('peer.pair.unconfirmed', 'The other computer has not confirmed the result. Checking won’t send the request again.')
            : tr('peer.confirm.pending.next', 'Check this link again without sending a new confirmation.'));
        return `${pair}${hereRow}<p class="ui-status" role="status" data-tone="warn">${escapeHtml(reason)}</p>${detailsHtml(state.remoteDetail)}`
            + `<div class="ui-action-row">${button('data-intro-retry', tr('peer.check_again', 'Check again'))}</div>`;
    }
    if (standing === 'failed' || standing === 'refused' || standing === 'unreported') {
        const reason = state.remoteError || (standing === 'unreported'
            ? fmt('Ouroboros on {alias} did not report its code check.', { alias }) : fmt('Could not read the code on {alias}.', { alias }));
        const retry = `<div class="ui-action-row">${button('data-intro-retry', tr('peer.code.retry', 'Retry'), false, true)}</div>`;
        const reasonHtml = `<p class="ui-status" role="alert" data-i18n-skip data-tone="${standing === 'refused' ? 'error' : 'warn'}">${escapeHtml(reason)}</p>${detailsHtml(state.remoteDetail)}${retry}`;
        return `${pair}${standing === 'unreported' ? both() : hereRow}${reasonHtml}`;
    }
    const prompt = link.transport === 'channel' && link.linkId
        ? fmt('{name} shows a code too. Confirm there with ouroboros link confirm {id} and confirm here once both show {code}.',
            { name: link.name, id: link.linkId, code: codeWords(link.code) })
        : fmt('{name} shows a code too. Do both show {code}?', { name: link.name, code: codeWords(link.code) });
    return `${pair}${hereRow}<p class="own-text" data-i18n-skip>${escapeHtml(prompt)}</p>${foot}`;
}

/** The sheet's head, body and foot for its state; `error` is the last failed step's one alert. */
export function introView(state) {
    const detail = state.error ? detailsHtml(state.errorDetail, ' data-intro-error-detail') : '';
    const alert = state.error ? `<p class="ui-status" role="alert" data-i18n-skip data-tone="error">${escapeHtml(state.error)}</p>${detail}` : '';
    if (state.step === 'code') {
        const standing = codeStanding(state);
        const held = state.busy || standing === 'reading' ? ' disabled' : '';  // while it reads, nothing is confirmed or removed
        const actions = standing === 'withdrawn'
            ? button(`data-intro-remove${held}`, tr('peer.link.remove', 'Remove link')) + button(`data-intro-again${held}`, tr('peer.link.again', 'Introduce again'), true)
            : button(`data-intro-differ${held}`, removeHereOnly(state, standing) ? tr('peer.link.remove_here', 'Remove here') : tr('peer.code.differ', 'They differ')) + button(`data-intro-match${state.busy || state.removalUnconfirmed || matchHeld(standing) ? ' disabled' : ''}`,
                standing === 'confirmed' ? tr('peer.code.confirm_here', 'Confirm here') : tr('peer.code.match', 'They match'), true);
        return { title: tr('peer.code.title', 'Check the code'), body: codeHtml(state, standing) + alert, actions };
    }
    if (state.step === 'removed') {
        const alias = state.link.sshAlias || state.link.name;
        return { title: tr('peer.removed.title', 'Link removed here'),
            body: `<p class="ui-status" role="status" data-i18n-skip data-tone="warn">${escapeHtml(fmt('Removal on {alias} wasn’t confirmed.', { alias }))}</p>`
                + `<p class="own-text" data-i18n-skip>${escapeHtml(fmt('Check Circles on {alias} and remove the link if it is still listed.', { alias }))}</p>${detailsHtml(state.removedCode)}`,
            actions: button('data-intro-close', tr('peer.close', 'Close'), true) };
    }
    if (state.step === 'connect-unconfirmed' || state.step === 'confirm-unconfirmed') {
        const connecting = state.step === 'connect-unconfirmed';
        return { title: connecting ? tr('peer.intro', 'Introduce an Ouroboros') : tr('peer.code.title', 'Check the code'),
            body: `<p class="ui-status" role="status" data-i18n-skip data-tone="warn">${escapeHtml(connecting
                ? tr('peer.connect.unconfirmed', 'Could not confirm whether the link was created.')
                : tr('peer.confirm.unconfirmed', 'Could not confirm whether the link started.'))}</p>`
                + `<p class="own-text" data-i18n-skip>${escapeHtml(connecting
                    ? tr('peer.connect.pending.next', 'An invitation may still be pending on the other computer. You can check again or close this sheet and use Check the code in Circles if a link appears.')
                    : tr('peer.confirm.pending.next', 'Check this link again without sending a new confirmation.'))}</p>${detailsHtml(state.errorDetail)}` + alert,
            actions: button('data-intro-close', tr('peer.close', 'Close'))
                + ((!connecting || state.connectAttempt) ? button(`data-intro-check${state.busy ? ' disabled' : ''}`, tr('peer.check_again', 'Check again'), true) : '') };
    }
    if (state.step === 'resume') {
        // An introduction to this SSH name is already waiting, made on terms of its own: they are shown, never replaced.
        const { link, mayStart, rule } = state.earlier;
        const alias = link.sshAlias || String(state.form.sshAlias || '').trim();
        return { title: tr('peer.intro', 'Introduce an Ouroboros'),
            body: `<p class="ui-status" role="status" data-i18n-skip data-tone="warn">${escapeHtml(fmt('An introduction to {alias} is already waiting for its code check.', { alias }))}</p>`
                + `<p class="own-text" data-i18n-skip>${escapeHtml(mayStart === null ? tr('peer.resume.unread', 'Its terms could not be read now.')
                    : consequenceWords({ name: link.name, mayStart }))}</p>`
                + (link.remoteMayStart === false ? `<p class="own-text" data-i18n-skip>${escapeHtml(fmt('It was made so this Ouroboros cannot ask {name} for work there.', { name: link.name }))}</p>` : '')
                + (rule ? `<div class="own-rule"><p class="peer-field-label" data-i18n-skip>${escapeHtml(fmt('Your rule for {name}', { name: link.name }))}</p>${ownerWordsHtml(rule)}</div>` : '')
                + `<p class="own-text" data-i18n-skip>${escapeHtml(tr('peer.resume.note', 'It keeps the terms it was made with. To use the ones you entered now, remove it in Circles first.'))}</p>`,
            actions: button('data-intro-back', tr('peer.back', 'Back')) + button('data-intro-resume', tr('peer.resume', 'Resume'), true) };
    }
    if (state.step === 'invited') {
        // Expired, Close is the one way on, so it is the primary action and focus finds it.
        return { title: tr('peer.intro', 'Introduce an Ouroboros'), body: invitedHtml(state), actions: button('data-intro-close', tr('peer.close', 'Close'), Boolean(state.expired)) };
    }
    const inviting = state.form.mode === 'invite';
    const sshAlias = String(state.form.sshAlias || '').trim();
    const remoteConnect = inviting && Boolean(sshAlias);
    const needSsh = !inviting && Boolean(state.form.preview?.remote) && !sshAlias;
    const go = state.busy && state.busyLabel ? state.busyLabel
        : inviting && !remoteConnect ? tr('peer.invite.create', 'Create invitation') : tr('peer.connect', 'Connect');
    const disabled = state.busy || !requestChoiceMade(state.form) || (!inviting && !state.form.preview) || needSsh;
    return { title: tr('peer.intro', 'Introduce an Ouroboros'), body: composeHtml(state.form) + alert,
        actions: button('data-intro-cancel', tr('peer.cancel', 'Cancel')) + button(`data-intro-go${disabled ? ' disabled' : ''}`, go, true) };
}

function dialogShell() {
    const backdrop = document.createElement('div');
    backdrop.className = 'ui-modal-backdrop peer-intro-backdrop';
    backdrop.innerHTML = `<div class="ui-modal peer-intro" role="dialog" aria-modal="true" aria-labelledby="peer-intro-title">
        <div class="ui-modal-head"><h3 id="peer-intro-title"></h3></div>
        <div class="ui-modal-body scroll-fade-y" tabindex="-1" data-intro-body></div>
        <div class="ui-modal-actions" data-intro-actions></div></div>`;
    return backdrop;
}

/**
 * Open the sheet. `link` opens it at the code check (a row waiting for it); `name` prefills the name (Introduce
 * again). `onChanged(placeId)` opens the confirmed row; `refresh()` catches up the page without claiming an effect.
 * `returnFocus` may be a function, asked at close: the page repaints while the sheet is open.
 */
export function openIntroduction({ returnFocus = document.activeElement, link = null, name = '', onChanged = () => {}, refresh = () => {},
    api = { createInvite, previewInvite, acceptInvite, connectSsh, confirmLink, revokeLink, readLink, readRemoteCode, readPlaces }, askConfirm = openConfirmDialog } = {}) {
    const freshForm = (named, sshAlias = '') => ({ mode: 'invite', name: named, sshAlias, rule: ruleSuggestion({ name: named }), ruleEdited: false, mayStart: null,
        invite: '', preview: null, previewedInvite: '', previewError: '' });
    const state = { step: link ? 'code' : 'compose', link, invitation: null, expired: false, busy: false, busyLabel: '', removalUnconfirmed: false, error: '', errorDetail: '',
        remoteRead: '', remoteError: '', remoteDetail: '', removedCode: '', earlier: null, form: freshForm(name) };
    const backdrop = dialogShell();
    const dialog = backdrop.querySelector('[role="dialog"]');
    const body = backdrop.querySelector('[data-intro-body]');
    let closed = false, watch = 0, previewTimer = 0, previewAsk = 0, thereAsk = 0, disposeFocus = null;
    const disposeFade = bindScrollFade(body);
    const watching = new AbortController();

    function paint(focus = '') {
        const view = introView(state);
        backdrop.querySelector('#peer-intro-title').textContent = view.title;
        body.innerHTML = view.body;
        backdrop.querySelector('[data-intro-actions]').innerHTML = view.actions;
        dialog.dataset.step = state.step;
        fitRule(body.querySelector('[data-intro-rule]'));
        const target = focus && backdrop.querySelector(focus);  // a held (disabled) control cannot take focus
        (target && !target.disabled ? target : backdrop.querySelector('[data-primary]:not([disabled])') || body).focus?.({ preventScroll: true });
    }
    function close(options) {
        if (closed) return;
        closed = true;
        watching.abort(); clearTimeout(watch); clearTimeout(previewTimer);
        disposeVisit();
        disposeFocus?.(options);
        disposeFade();
        backdrop.remove();
    }
    function closeChangedLink(link) {
        onChanged(link.placeId);
        close();
    }
    const say = (selector, text, tone = 'muted') => setResult(backdrop.querySelector(selector), { text, tone });

    function retell() {  // the rule's suggestion and its consequence follow the name
        const form = state.form;
        const name = form.mode === 'invite' ? form.name.trim() : form.name.trim() || form.preview?.peerLabel || '';
        if (!form.ruleEdited) form.rule = ruleSuggestion({ name });
        const keep = document.activeElement?.matches?.('[data-intro-name]') ? '[data-intro-name]' : '';
        const caret = keep ? [document.activeElement.selectionStart, document.activeElement.selectionEnd] : null;
        paint(keep || '[data-intro-mode] .active');
        if (caret) backdrop.querySelector('[data-intro-name]')?.setSelectionRange(...caret);
    }

    async function readPreview(ask) {
        const form = state.form, text = form.invite.trim();
        const current = () => !closed && form.mode === 'accept' && ask === previewAsk && form.invite.trim() === text;
        if (!text || !current()) return;
        try {
            const preview = await api.previewInvite(text);
            if (!current()) return;
            form.preview = preview; form.previewedInvite = text; form.previewError = '';
        } catch (error) {
            if (!current()) return;
            form.preview = null; form.previewedInvite = ''; form.previewError = introFailure(error);
        }
        if (!form.ruleEdited) form.rule = ruleSuggestion({ name: form.name.trim() || form.preview?.peerLabel || '' });
        const input = body.querySelector('[data-intro-paste]');
        const caret = input === document.activeElement ? [input.selectionStart, input.selectionEnd] : null;
        paint(caret ? '[data-intro-paste]' : ownFocus());
        if (caret) body.querySelector('[data-intro-paste]')?.setSelectionRange(...caret);
    }

    // The other computer's code for a link this computer made with an SSH name, read there after this link's record here
    // (settleConfirm) each time the check opens and on Retry, never kept from an earlier sheet: only a code read now can be
    // compared. Focus stays on the control the owner holds; a failed read gives it to Retry.
    const heldKey = () => ['[data-intro-differ]', '[data-intro-match]', '[data-intro-retry]']
        .find((selector) => document.activeElement?.matches?.(selector)) || '';
    function recordPendingStep(link, step) {
        link.sshPendingStep = step;
        if (step === null) state.confirmationUncertain = true;
        else if (step !== 'confirm') state.confirmationUncertain = false;
    }
    async function readThere(priorRefusal = null) {
        const link = state.link;
        if (closed || !link?.autoSsh) return;
        const ask = ++thereAsk;
        state.remoteRead = 'reading'; state.remoteError = ''; state.remoteDetail = '';
        link.remoteCode = ''; link.remoteCodeCheck = '';
        paint(heldKey());
        try {
            const there = await api.readRemoteCode(link.linkId);
            if (closed || ask !== thereAsk) return;
            if (there && Object.hasOwn(there, 'sshPendingStep')) recordPendingStep(link, there.sshPendingStep);
            applyRemoteRead(link, there, !there?.remoteReadRefusal && !isPeerCode(there?.remoteCode) && !there?.remoteWithdrawn
                ? priorRefusal : undefined);
        } catch (error) {
            if (closed || ask !== thereAsk) return;
            if (error?.status === 409 && refusalCode(error) === 'link_not_pending') { closeChangedLink(link); return; }
            applyRemoteRead(link, null, refusalCode(error) ? error : priorRefusal || error);
        }
        if (state.remoteRead === 'withdrawn') onChanged(link.placeId);
        paint(heldKey() || (matchHeld(codeStanding(state)) ? '[data-intro-retry]' : ''));
    }
    // Connect and an explicit read show the same verified facts (or the same refusal), never both.
    function applyRemoteRead(link, there, error = there?.remoteReadRefusal ? { body: there.remoteReadRefusal } : null) {
        const code = refusalCode(error);
        link.remoteCode = !error && isPeerCode(there?.remoteCode) ? there.remoteCode : '';
        link.remoteCodeCheck = link.remoteCode ? there.remoteCodeCheck : '';
        state.remoteError = error ? introFailure(error, { alias: link.sshAlias }) : '';
        state.remoteDetail = introFailureDetail(error);
        state.remoteRead = there?.remoteWithdrawn || WITHDRAWN.has(code) ? 'withdrawn'
            : ['pairing_terms_unconfirmed', 'remote_code_mismatch', 'not_ssh_auto'].includes(code) ? 'refused'
                : link.remoteCode ? '' : 'failed';
    }

    // Poll just the invitation's local link; one outstanding read, with no reads after close or while hidden.
    function watchUse() {
        if (closed || state.step !== 'invited') return;
        watch = setTimeout(async () => {
            if (closed || state.step !== 'invited') return;
            if (Date.parse(state.invitation.expiresAt) <= Date.now()) { state.expired = true; paint(); return; }
            try {
                if (!document.hidden) {
                    const link = await api.readLink(state.invitation.linkId, watching.signal);
                    if (closed) return;
                    if (link?.placeId) {
                        onChanged(link.placeId);
                        if (link.codeCheck === 'confirmed' || link.revokedAt) { close(); return; }
                        state.step = 'code';
                        state.link = forCheck(link);
                        paint();
                        return;
                    }
                    say('[data-intro-use]', tr('peer.invite.unused', 'Not used yet'));
                }
            } catch {
                if (!closed) say('[data-intro-use]', tr('peer.invite.status.unread', 'Could not read whether the invitation was used. Checking again.'), 'warn');
            }
            watchUse();
        }, WATCH_MS);
    }

    const ownFocus = () => document.activeElement?.closest('[data-intro-mode]') ? '[data-intro-mode] .active' : '';
    const forCheck = (link) => ({ ...link, name: link.peerLabel || 'Ouroboros', seed: link.peerInstallId });
    function begin(busyLabel = '') {
        state.busy = true; state.busyLabel = busyLabel; state.error = ''; state.errorDetail = '';
        dialog.setAttribute('aria-busy', 'true');
        body.inert = true;
        const goButton = backdrop.querySelector('[data-intro-go]');
        if (goButton && busyLabel) goButton.textContent = busyLabel;
        for (const node of backdrop.querySelectorAll('[data-intro-actions] button')) node.disabled = true;
    }
    function end(focus) {
        state.busy = false; state.busyLabel = '';
        dialog.removeAttribute('aria-busy');
        body.inert = false;
        if (!closed) paint(focus);
    }
    // What the earlier introduction was made on, as its place keeps it: who may start work here and the owner's rule. Terms that
    // cannot be read now are `mayStart: null`, which no choice equals, so the owner decides knowing that.
    async function earlierTerms(placeId) {
        try {
            const place = (await api.readPlaces?.({ signal: watching.signal }))?.places?.find((entry) => entry.id === placeId);
            if (place?.peer) return { mayStart: place.peer.mayStart, rule: (ruleNote(place)?.text || '').trim() };
        } catch { /* not read: the terms stay unknown, below */ }
        return { mayStart: null, rule: '' };
    }
    async function resumeEarlier(earlier) {
        if (!earlier || closed) return;
        state.link = earlier; state.earlier = null;
        onChanged(earlier.placeId);
        await observe(earlier);
    }
    const pendingFor = (link, alias) => link?.linkId && link.placeId && link.sshAuto && link.transport === 'channel'
        && link.sshAlias === alias && link.codeCheck === 'pending' && !link.revokedAt && isPeerCode(link.code);

    async function considerEarlier(existing) {
        const earlier = forCheck({ ...existing, autoSsh: true }), terms = await earlierTerms(existing.placeId);
        if (closed) return;
        if (terms.mayStart === state.form.mayStart && terms.rule === String(state.form.rule || '').trim()
            && existing.remoteMayStart === true) await resumeEarlier(earlier);
        else { state.step = 'resume'; state.earlier = { link: earlier, ...terms }; }
    }

    async function checkConnect() {
        const alias = String(state.form.sshAlias || '').trim();
        const existing = state.connectAttempt && api.readLink
            ? await api.readLink(state.connectAttempt, watching.signal).catch(() => null) : null;
        if (closed) return;
        if (pendingFor(existing, alias)) await considerEarlier(existing);
        else if (existing?.linkId && existing.sshAlias === alias && (existing.revokedAt || existing.codeCheck === 'confirmed')) {
            onChanged(existing.placeId);
            close();
        }
    }
    async function recoverConnect(error, sshAlias) {
        if (error?.status === 409 && refusalCode(error) === 'link_already_pending') {
            const id = error.body.link_id;
            const existing = typeof id === 'string' && id && api.readLink
                ? await api.readLink(id, watching.signal).catch(() => null) : null;
            if (closed) return;
            // The pending record, not the failed request's form, says this is an automatic link and where its code is.
            if (existing?.linkId === id && pendingFor(existing, sshAlias)) {
                await considerEarlier(existing);
                return;
            }
            state.connectAttempt = '';  // that Connect did not run; the earlier row is the only available address
        } else if (!connectUnconfirmed(error)) {
            state.error = introFailure(error, { alias: sshAlias }); state.errorDetail = introFailureDetail(error);
            if (refusalCode(error) === 'gateway_ports_exposed') void refresh();
            return;
        }
        state.step = 'connect-unconfirmed';
        state.errorDetail = introFailureDetail(error);
        await checkConnect();
        // The sheet can close (Escape) while checkConnect's observation still reads this link: its late
        // completion must not catch up the page for a sheet nobody holds.
        if (!closed) void refresh();
    }
    async function go() {
        const form = state.form, inviting = form.mode === 'invite', invite = form.invite.trim();
        const sshAlias = String(form.sshAlias || '').trim();
        const isRemoteAccept = !inviting && Boolean(form.preview?.remote);
        if (state.step !== 'compose' || state.busy || !requestChoiceMade(form) || (!inviting && (!form.preview || form.previewedInvite !== invite)) || (isRemoteAccept && !sshAlias)) return;
        const autoSsh = inviting && Boolean(sshAlias);
        const connecting = autoSsh || isRemoteAccept;
        begin(connecting ? tr('peer.connecting', 'Connecting…') : '');  // the SSH name stays in its field above
        const choice = { mayStart: form.mayStart, note: form.rule, label: form.name.trim() || form.preview?.peerLabel || '' };
        try {
            if (autoSsh) {
                state.connectAttempt = connectAttemptId();
                const connected = await api.connectSsh({ ...choice, sshAlias, remoteMayStart: true, attemptId: state.connectAttempt });
                state.step = 'code';
                state.link = forCheck({ ...connected.link, sshAlias: connected.sshAlias || sshAlias, autoSsh: true });
                applyRemoteRead(state.link, connected);
                onChanged(connected.link.placeId);
            } else if (inviting) {
                state.invitation = await api.createInvite(choice);
                state.step = 'invited';
                watchUse();
            } else {
                const accepted = await api.acceptInvite({ ...choice, invite, ...(isRemoteAccept ? { sshAlias } : {}) });
                state.step = 'code';
                state.link = forCheck({ ...accepted, ...(isRemoteAccept ? { sshAlias } : {}) });
                onChanged(accepted.placeId);
            }
        } catch (error) {
            if (autoSsh) { await recoverConnect(error, sshAlias); return; }
            const code = refusalCode(error);
            if (!inviting && ['invite_invalid', 'invite_expired', 'invite_used', 'same_install'].includes(code)) {
                form.preview = null; form.previewedInvite = '';
            }
            state.error = introFailure(error, { alias: sshAlias });
            state.errorDetail = introFailureDetail(error);
            if (code === 'gateway_ports_exposed') void refresh();
        } finally {
            end(state.step === 'invited' ? '[data-intro-copy]' : state.step === 'compose' && !inviting && !form.preview ? '[data-intro-paste]'
                : state.step === 'code' && matchHeld(codeStanding(state)) ? '[data-intro-retry]' : '');
        }
    }

    async function match() {
        const { link } = state, standing = codeStanding(state);
        if (state.busy || state.removalUnconfirmed || matchHeld(standing)) return;
        // Ask the door to recompare any displayed pair. An already-confirmed peer needs no new write there.
        const both = standing === 'pair' || standing === 'confirmed';
        begin();
        try {
            await api.confirmLink(link.linkId, { confirmRemote: both });
            onChanged(link.placeId);
            close();
        } catch (error) {
            const code = refusalCode(error);
            // A lost answer or store failure needs an exact local read; it does not establish a persisted submission.
            if (answerLost(error) || code === 'link_not_pending' || error.status >= 500) {
                state.confirmationUncertain = answerLost(error) || ['remote_confirm_unconfirmed', 'peer_links_unreadable', 'store_unavailable'].includes(code);
                await settleConfirm(link, answerLost(error) || code === 'link_not_pending' ? null : error);
            } else if (both) {
                ++thereAsk;
                applyRemoteRead(link, null, error);
                if (state.remoteRead === 'withdrawn') onChanged(link.placeId);
            } else {
                state.error = introFailure(error, { alias: link.sshAlias });
                state.errorDetail = introFailureDetail(error);
            }
        } finally {
            end(matchHeld(codeStanding(state)) ? '[data-intro-retry]' : '[data-intro-match]');
        }
    }
    // One observation of this exact link that sends nothing: when an automatic check opens, on its Retry and Check again,
    // and after a confirmation whose answer did not settle it, so an open sheet and a reopened one offer the same choice.
    // Its record here comes first (a Circles row may be older): a link that started or was removed closes the sheet; one
    // that cannot be read, or is not the link, place, peer and code shown, offers only Check again. Local pending is not
    // evidence of a refusal there.
    async function settleConfirm(link, refusal = state.confirmRefusal || null, observed = undefined) {
        state.confirmRefusal = refusal;
        const ask = ++thereAsk, from = state.step;  // a newer read, or a step left meanwhile (a removal), owns the sheet
        const here = observed !== undefined ? observed : api.readLink ? await api.readLink(link.linkId, watching.signal).catch(() => null) : null;
        if (closed || ask !== thereAsk || state.step !== from) return;
        if (here?.linkId !== link.linkId || here.placeId !== link.placeId || here.code !== link.code
            || (link.peerInstallId && here.peerInstallId !== link.peerInstallId)) {
            state.step = 'confirm-unconfirmed';
            if (refusal) {
                state.error = introFailure(refusal, { alias: link.sshAlias });
                state.errorDetail = introFailureDetail(refusal);
            }
            void refresh();
        } else if (here.codeCheck === 'confirmed' || here.revokedAt) {
            closeChangedLink(link);
        } else {
            const uncertain = state.confirmationUncertain;
            // The host records a confirmation before sending it, and only this read says what stands now: `confirm` holds,
            // another reported step proves none is in flight, and a read that reports no step holds as an unanswered
            // confirmation does. A step an earlier Circles row drew is never used.
            recordPendingStep(link, here.sshPendingStep ?? null);
            if (link.autoSsh) {
                state.step = 'code';
                if (refusal && !uncertain) applyRemoteRead(link, null, refusal);
                else await readThere(refusal);
            } else {
                state.step = 'confirm-unconfirmed';
                if (refusal) {
                    state.error = introFailure(refusal, { alias: link.sshAlias });
                    state.errorDetail = introFailureDetail(refusal);
                }
            }
        }
    }

    async function checkAgain() {
        if (state.step === 'confirm-unconfirmed' && state.link.autoSsh) return observe(state.link);
        begin();
        try {
            if (state.step === 'connect-unconfirmed') await checkConnect();
            else if (state.step === 'confirm-unconfirmed') await settleConfirm(state.link);
        } finally { end(); }
    }
    // The one observation of an automatic check: when it opens, on Resume of an earlier introduction, on Retry and on Check
    // again of a held confirmation. This exact link here, then the code there, sending nothing, so each offers the same choice
    // from what stands now. While it reads nothing can be confirmed or removed, and the sheet is not held busy: Escape closes it.
    async function observe(link, observed) {
        if (closed) return;
        state.step = 'code'; state.remoteRead = 'reading'; state.remoteError = ''; state.remoteDetail = '';
        state.error = ''; state.errorDetail = '';
        end(heldKey());  // release any completed Connect before the read-only state takes over
        await settleConfirm(link, null, observed);
        if (!closed && state.step !== 'code') paint();
    }

    // Every sheet removal asks the owner door to check the pending introduction and the chosen scope.
    // A settled refusal ends a stale sheet, but after our own lost acknowledgement the local read can recover its outcome.
    async function revokeHere(link, remote) {
        let removed;
        try {
            removed = await api.revokeLink(link.linkId, { revokeRemote: remote, expectPending: true });
        } catch (error) {
            const code = error?.status === 409 ? refusalCode(error) : '';
            const retrying = state.removalUnconfirmed;
            if (code === 'link_not_pending' && !retrying) { closeChangedLink(link); return null; }
            removed = api.readLink ? await api.readLink(link.linkId, watching.signal).catch(() => null) : null;
            if (closed) return null;
            const sameLink = removed?.linkId === link.linkId;
            const conflict = code === 'link_not_pending' || code === 'revoke_scope_changed';
            if (sameLink && removed.revokedAt && (!conflict || retrying)) return removed;
            if (code === 'revoke_scope_changed' || (code === 'link_not_pending' && sameLink)) {
                state.removalUnconfirmed = false;
                await observe(link, removed);  // reuse the fresh local read, then read the code there if still pending
                return null;
            }
            throw error;
        }
        if (!removed?.revokedAt) throw new Error('Removal not confirmed');
        return removed;
    }

    // Remove the link after the app's confirmation: on this side, and on the other computer too when `remote` (this computer
    // made it there). Removed here while the other computer did not confirm its removal, the sheet says so.
    async function removeLink({ title, body: words, unconfirmed, remote, back }) {
        if (state.busy) return;
        const { link } = state;
        state.busy = true;
        backdrop.hidden = true;
        try {
            const remove = await askConfirm({ title, body: words, confirmLabel: tr('peer.link.remove', 'Remove link'),
                cancelLabel: tr('peer.back', 'Back'), danger: true });
            if (closed || !remove) return;
            backdrop.hidden = false;
            begin();
            const removed = await revokeHere(link, remote);
            if (!removed || closed) return;
            onChanged(link.placeId);
            if (remote && removed.remoteRevoked !== true) {
                state.step = 'removed'; state.removedCode = removed.remoteRefusalCode || '';
                return;
            }
            close();
        } catch {
            state.removalUnconfirmed = true;
            state.error = unconfirmed;
        } finally {
            backdrop.hidden = false;
            end(state.step === 'removed' ? '[data-intro-close]' : back);
        }
    }
    function differ() {
        const localOnly = removeHereOnly(state, codeStanding(state));
        return removeLink({ title: localOnly ? tr('peer.remove.confirm.title', 'Remove this link?') : tr('peer.code.differ.title', 'The codes differ'),
            body: localOnly ? tr('peer.remove.here.body', 'This removes the link on this computer only.')
                : tr('peer.code.differ.body', 'Nothing has gone over this link. Remove it and introduce the other Ouroboros again.'),
            unconfirmed: tr('peer.link.remove.unconfirmed.again', 'Removal was not confirmed. Choose Remove link to check or try again.'),
            remote: !localOnly && Boolean(state.link?.autoSsh), back: '[data-intro-differ]' });
    }
    // The introduction there is gone, so only this side's link is removed.
    const removeWithdrawn = () => removeLink({ title: tr('peer.remove.confirm.title', 'Remove this link?'),
        body: fmt('It was withdrawn on {alias}, and nothing has gone over it.', { alias: state.link?.sshAlias || state.link?.name }),
        unconfirmed: tr('peer.link.remove.unconfirmed.again', 'Removal was not confirmed. Choose Remove link to check or try again.'),
        remote: false, back: '[data-intro-remove]' });
    // A new introduction in the same sheet, its name and SSH name kept. Connect would find the withdrawn introduction's
    // pending record again by that SSH name and reopen its dead check, so this side's record is removed first (here only).
    async function again() {
        const { link } = state;
        ++thereAsk;
        begin();
        try {
            const removed = await revokeHere(link, false);
            if (!removed || closed) return;
            onChanged(link.placeId);
            Object.assign(state, { step: 'compose', link: null, remoteRead: '', remoteError: '', remoteDetail: '', error: '', errorDetail: '',
                confirmationUncertain: false, confirmRefusal: null, removalUnconfirmed: false, form: freshForm(link.name, link.sshAlias || '') });
        } catch {
            state.removalUnconfirmed = true;
            state.error = tr('peer.link.remove.unconfirmed.again', 'Removal was not confirmed. Choose Remove link to check or try again.');
        } finally {
            end(state.step === 'compose' ? '[data-intro-name]' : '[data-intro-again]');
        }
    }
    // The owner's own choice about an introduction that was already waiting: resume it with its terms, or not that one.
    const backToForm = () => { state.step = 'compose'; state.earlier = null; paint('[data-intro-go]'); };

    const onClick = (event) => {
        if (state.busy) return;
        if (event.target === backdrop) { close(); return; }
        const target = event.target.closest?.('button');
        if (!target || target.disabled) return;
        const mode = target.closest('[data-intro-mode]');
        if (mode && target.dataset.effortValue !== state.form.mode) {
            ++previewAsk; clearTimeout(previewTimer);
            state.form.mode = target.dataset.effortValue; state.form.previewError = ''; state.error = ''; state.errorDetail = '';
            state.form.ruleEdited = false; state.form.mayStart = null; state.form.sshAlias = ''; retell();
            if (state.form.mode === 'accept' && state.form.invite.trim() && !state.form.preview) void readPreview(previewAsk);
        } else if (target.closest('[data-intro-computer]')) {
            const choice = target.dataset.effortValue;
            if (choice === 'private' || choice === 'shared') {
                state.form.mayStart = choice === 'private';
                paint('[data-intro-computer] .active');
            }
        } else if (target.matches('[data-intro-cancel], [data-intro-close]')) close();
        else if (target.matches('[data-intro-go]')) void go();
        else if (target.matches('[data-intro-match]')) void match();
        else if (target.matches('[data-intro-differ]')) void differ();
        else if (target.matches('[data-intro-remove]')) void removeWithdrawn();
        else if (target.matches('[data-intro-again]')) void again();
        else if (target.matches('[data-intro-resume]')) void resumeEarlier(state.earlier?.link);
        else if (target.matches('[data-intro-back]')) backToForm();
        else if (target.matches('[data-intro-check]')) void checkAgain();
        else if (target.matches('[data-intro-retry]')) void observe(state.link);
        else if (target.matches('[data-intro-copy]')) {
            copyTextToClipboard(state.invitation.invite, { anchor: target })
                .then(() => say('[data-intro-copied]', tr('peer.copied', 'Copied'), 'ok'))
                .catch(() => {  // the line stands selected, its whole value, for the owner's own copy
                    const token = backdrop.querySelector('[data-intro-token]');
                    if (token) globalThis.getSelection?.()?.selectAllChildren(token);
                    say('[data-intro-copied]', tr('peer.copy.failed', 'Copy did not work: select the invitation and copy it.'), 'warn');
                });
        }
    };
    function retellNames(name) {  // the consequence and the rule's label follow the typed name
        const inviting = state.form.mode === 'invite';
        const set = (selector, text, attr = '') => {
            const node = body.querySelector(selector);
            if (!node) return;
            if (attr) node.setAttribute(attr, text); else if (node.textContent !== text) node.textContent = text;
        };
        set('[data-intro-then]', requestConsequence(state.form, name));
        set('[data-intro-computer-label]', computerQuestion(name));
        set('[data-intro-computer]', computerQuestion(name), 'aria-label');
        set('[data-intro-rule-label]', inviting && !name ? tr('peer.rule.invite', 'Your rule for the one you invite') : fmt('Your rule for {name}', { name }));
        if (inviting) set('[data-intro-there]', thereWords(String(state.form.sshAlias || '').trim(), name));
    }
    const onInput = (event) => {
        const form = state.form;
        if (event.target.matches('[data-intro-rule]')) {
            form.rule = event.target.value;
            if (!form.ruleEdited) {  // from the first edit the words are the owner's: their voice, and a help that says so
                form.ruleEdited = true;
                event.target.classList.add('consciousness-owner-words');
                const help = body.querySelector('[data-intro-rule-help]');
                if (help) help.textContent = ruleHelp(true);
            }
            fitRule(event.target);
            return;
        }
        if (event.target.matches('[data-intro-name]')) {
            form.name = event.target.value;
            const name = form.mode === 'invite' ? form.name.trim() : form.name.trim() || form.preview?.peerLabel || '';
            if (!form.ruleEdited) { form.rule = ruleSuggestion({ name }); const rule = body.querySelector('[data-intro-rule]'); if (rule) { rule.value = form.rule; fitRule(rule); } }
            retellNames(name);
            return;
        }
        if (event.target.matches('[data-intro-ssh]')) {
            const prevFilled = Boolean(String(form.sshAlias || '').trim());
            const caret = [event.target.selectionStart, event.target.selectionEnd];
            form.sshAlias = event.target.value;
            const alias = form.sshAlias.trim();
            const nowFilled = Boolean(alias);
            if (prevFilled !== nowFilled) {
                paint('[data-intro-ssh]');
                body.querySelector('[data-intro-ssh]')?.setSelectionRange(...caret);
            } else {
                const help = body.querySelector('[data-intro-ssh-help]');
                if (help) help.textContent = sshFieldHelp(form.mode === 'invite', alias);
                const there = body.querySelector('[data-intro-there]');
                if (there) there.textContent = thereWords(alias, form.name.trim());
            }
            return;
        }
        if (event.target.matches('[data-intro-paste]')) {
            const caret = [event.target.selectionStart, event.target.selectionEnd];
            form.invite = event.target.value;
            const ask = ++previewAsk;
            const repaint = form.preview || form.previewError || state.error;
            form.preview = null; form.previewedInvite = ''; form.previewError = ''; form.mayStart = null; state.error = ''; state.errorDetail = '';
            if (repaint) {
                paint('[data-intro-paste]');
                body.querySelector('[data-intro-paste]')?.setSelectionRange(...caret);
            }
            clearTimeout(previewTimer);
            if (form.invite.trim()) previewTimer = setTimeout(() => void readPreview(ask), PREVIEW_DELAY_MS);
        }
    };
    backdrop.addEventListener('click', onClick);
    backdrop.addEventListener('input', onInput);
    const disposeVisit = bindVisitDialog(document, close, () => {
        const form = state.form;
        // A code check opened from a pending link can be reopened from Circles. Keep a newly created invitation
        // (its token is in this sheet), unresolved writes, and an editable introduction the owner has worked on.
        return Boolean((state.busy && !backdrop.hidden) || state.removalUnconfirmed || ['invited', 'connect-unconfirmed'].includes(state.step)
            || (state.step === 'confirm-unconfirmed' && state.confirmationUncertain)
            || (['compose', 'resume'].includes(state.step)
                && (form.name !== name || form.sshAlias || form.invite || form.ruleEdited || requestChoiceMade(form))));
    });
    document.body.appendChild(backdrop);
    if (state.step === 'code' && link?.autoSsh) state.remoteRead = 'reading';
    paint();
    disposeFocus = bindDialogFocus(dialog, { initialFocus: dialog.querySelector('[data-primary]:not([disabled])') || dialog.querySelector('[data-intro-name]') || body, returnFocus, onEscape: () => { if (!state.busy) close(); } });
    // An automatic check opens with that same observation; a link unreadable here says so and offers Check again.
    if (state.step === 'code' && link?.autoSsh) void observe(link);
    return { close, get closed() { return closed; } };
}

/** A row waiting for its check opens the sheet at the code: the same six digits both installations show. A link this computer
 *  made with an SSH name (`sshAuto`, never inferred from an alias) reads its record here and then the other computer's code
 *  again; the step the row drew earlier is not carried, so only that read says whether a confirmation is in flight. */
export function openCodeCheck(place, options = {}) {
    const autoSsh = Boolean(place.link?.sshAuto);
    return openIntroduction({ ...options, link: { linkId: place.link?.linkId || '', code: place.link?.code || '',
        transport: place.link?.transport || '', sshAlias: place.link?.sshAlias || '', autoSsh,
        sshPendingStep: autoSsh ? null : place.link?.sshPendingStep ?? null, peerInstallId: place.link?.peerInstallId || '',
        name: place.label || 'Ouroboros', seed: place.accountId || place.link?.peerInstallId || '', placeId: place.id } });
}
