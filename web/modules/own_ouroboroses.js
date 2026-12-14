// Your Ouroboroses (DESIGN "Circles and Add"): the owner's own Ouroboroses on other computers, a card of their own on
// the Circles page above the circles. Each is a place of its own kind
// (peer_links: connector `ouroboros`, marked mine) with one row that opens in place, as a circle does, in the order
// they were introduced. Closed, the row says who it is (its face, its name, the time of its last captured event, as
// every place row) and the link's state with who may give whom work, in words; open, the owner's rule for it in their
// own voice with Edit, requests for work from it as this side's one switch, requests to it as the fact the other side
// gave at the introduction, the link's Active / Paused strip with its code, Open conversation (the place sheet, where
// every place's conversation opens; before anything has arrived, at the room this side wrote to it in) and Remove link
// through the app's confirmation. Requests are work: the switch
// never stops its other words. A link waiting for its code check, removed, or no longer known on the other
// side says that first, with its one next step. The facts are the place's (`/api/places`); the writes are the place's
// own (`updatePlace`) and the link doors (peer_links_api.js); each result is written beside its control (.ui-result).
// An address saved for a link with no place in the current list that still holds a host name a listed place's address
// needs can be removed locally after a fresh roster still leaves it unowned (peer_door.js).
import { escapeHtmlAttr as escapeHtml, errorWords, SAVE_ACK_MS, setResult } from './ui_primitives.js';
import { fmt, tr } from './i18n.js';
import { relativeAge } from './skill_presentation.js';
import { announcePlacesChange, readPlaces, updatePlace } from './consciousness_api.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { renderSegmentedField } from './page_header.js';
import { faceHtml } from './ouroboros_face.js';
import { isPeerPlace, reconnectLink, revokeLink } from './peer_links_api.js';
import { taskPresentation } from './log_events.js';
import { PLACE_STATES } from './consciousness_words.js';
import { ORIGINS_CHANGED, STORE, addressRefusal, eligibleLink, originChoice, originSnapshot, peerOrigin,
    removeRetiredOrigin, retiredOriginHolders, storeOrigin } from './peer_door.js';

/** This installation's own name in its interface (its card in the sidebar). */
export const HERE = 'Ouroboros';
const SEP = ' · ';
const STATES = {
    active: { word: 'Connected', tone: 'ok' },
    check: { word: 'Waiting for your check', tone: 'warn' },
    paused: { word: 'Paused', tone: 'muted' },
    silent: { word: 'Silent', tone: 'muted' },
    removed: { word: 'Link removed', tone: 'muted' },
    lost: { word: 'Needs a new introduction', tone: 'warn' },
    incomplete: { word: 'Introduction incomplete', tone: 'warn' },
    unknown: { word: 'State unknown', tone: 'muted' },
};
const pad = (n) => String(n).padStart(2, '0');
const dateOf = (iso) => { const date = new Date(iso); return Number.isFinite(date.getTime()) ? date : null; };

/** «14:40» today, «yesterday 14:40», else «Nov 21 14:40»; '' for no time. */
export function whenWords(iso, now = new Date()) {
    const date = dateOf(iso);
    if (!date) return '';
    const clock = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
    const day = (value) => new Date(value.getFullYear(), value.getMonth(), value.getDate()).getTime();
    const days = Math.round((day(now) - day(date)) / 86_400_000);
    if (days === 0) return fmt('today {clock}', { clock });
    if (days === 1) return fmt('yesterday {clock}', { clock });
    return `${date.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${clock}`;
}

/** The name a linked place goes by here: its label, else «Ouroboros». */
export const peerName = (place) => place?.label || 'Ouroboros';

/** The link's state on this side: removed, no longer known on the other side (`lost`), waiting for its code check,
 *  paused or active ('unknown' when no link names the place or its registry could not be read). */
export function linkStateOf(place) {
    const link = place?.link;
    if (!link) return place?.peerEffective?.reason === 'unlinked' ? 'incomplete' : 'unknown';
    if (link.revokedAt) return 'removed';
    if (link.remoteUnknownAt) return 'lost';
    if (link.codeCheck !== 'confirmed') return 'check';
    return ['paused', 'silent', 'active'].includes(place.state) ? place.state : 'unknown';
}

/** The block's order: as they were introduced, the oldest first (a later one never jumps above an earlier one); the
 *  place id keeps two introduced at once in one order, and one whose link could not be read comes last. */
export function ownOrder(places) {
    const at = (place) => place.link?.createdAt || '￿';
    return [...places].sort((a, b) => at(a).localeCompare(at(b)) || String(a.id).localeCompare(String(b.id)));
}

/** Whether its letters that assign work start work here now, as the letter door reads it (`peerEffective`,
 *  peer_links.effective_permissions): true | false | null (not known now). The switch keeps the owner's stored choice;
 *  these words never derive what the host did not say. */
export const startsWorkHere = (place) => {
    const effect = place?.peerEffective;
    return effect ? effect.assignments : null;
};

/** Current incoming work is independent of speech; the outgoing permission is reported separately. */
export function directionWords(place) {
    const from = startsWorkHere(place);
    return from === true ? tr('peer.direction.in.yes', 'Can ask for work here')
        : from === false ? tr('peer.direction.in.no', 'Cannot start work here')
            : tr('peer.direction.in.unknown', 'Permission to start work here is unknown');
}

/** The room this side wrote to it in while nothing has arrived from it (`peerRoom`, named by the host), else null. */
export const wroteRoom = (place) => (!place?.rooms?.length && place?.peerRoom?.roomChatId ? place.peerRoom : null);

/** The row's second line: when the link was made or removed while that is its news, else the time of its last captured
 *  event, as every place row says it (never «no activity»). */
export function rowLine(place, state = linkStateOf(place)) {
    const link = place.link || {};
    if (state === 'check') return fmt('introduced {when}', { when: whenWords(link.createdAt) });
    if (state === 'removed') return fmt('removed {when}', { when: whenWords(link.revokedAt) });
    if (place.lastActivityAt) return relativeAge(place.lastActivityAt) || tr('places.event.unknown', 'last event unknown');
    // With nothing captured, its news is what this side wrote to it (its time), else the work its letter started here:
    // who sent it (its record keeps no date).
    const wrote = wroteRoom(place), work = place.peerWork?.taskId ? place.peerWork : null;
    if (wrote?.wroteAt) return fmt('{here} wrote {when}', { here: HERE, when: relativeAge(wrote.wroteAt) || whenWords(wrote.wroteAt) });
    if (work) return fmt('work from {name}', { name: work.from || peerName(place) });
    return tr('places.no_event', 'no captured event');
}

/** The owner's rule for it: the newest of their notes on its place (the introduction wrote the first). */
export const ruleNote = (place) => [...(place.notes || [])].reverse().find((note) => ['owner', 'migration'].includes(note.author)) || null;

/** «418 207»: the six digits as both installations show them. */
export const codeWords = (code) => String(code || '').replace(/^(\d{3})(\d{3})$/, '$1 $2');

/** The owner's words, read whole in their voice (the circle's words' part: .place-note.is-owner). */
export const ownerWordsHtml = (text) => `<div class="place-note circle-words-text is-owner"><p data-i18n-authored>${escapeHtml(text)}</p></div>`;

/** Raw text (an SSH reply, a code) behind one collapsed Details, the shared part (ui.css .ui-disclosure,
 *  .ui-result-details), never in the words around it; '' when there is none. */
export const rawDetailsHtml = (raw, hook = '') => (raw ? `<details class="ui-disclosure"${hook}><summary>${escapeHtml(tr('peer.channel.details', 'Details'))}</summary><pre class="ui-result-details" data-i18n-skip>${escapeHtml(raw)}</pre></details>` : '');

const act = (name, place, label, tone = 'btn-default', attrs = '') => `<button type="button" class="btn ${tone} btn-sm" data-own-act="${name}" data-place="${escapeHtml(place.id)}"${attrs}>${escapeHtml(label)}</button>`;
/** The line an action's result is written in after the paint (setResult); in a row, a line of its own under it. */
const resultHtml = (key, row = false) => `<span class="ui-result${row ? ' settings-row-result' : ''}" data-own-result="${escapeHtml(key)}" role="status" aria-live="polite"></span>`;
/** While its write is out, a control shows the value it is writing (never the old one), held: disabled, aria-busy. */
const writing = (place, ui, field) => ui.busy === place.id && ui.pending?.field === field;
const shown = (place, ui, field, stored) => (writing(place, ui, field) ? ui.pending.value : stored);
const HELD = ' disabled aria-busy="true"';

function ruleHtml(place, ui, editable) {
    const name = peerName(place), note = ruleNote(place), label = fmt('Your rule for {name}', { name });
    if (editable && ui.editing === place.id) {
        const draft = ui.drafts[place.id];
        const value = draft?.value ?? note?.text ?? '';
        const concurrent = draft?.conflict
            ? `<p class="peer-field-label">${escapeHtml(tr('peer.rule.latest', 'Current rule'))}</p>${draft.base.text !== null
                ? ownerWordsHtml(draft.base.text) : `<p class="own-text">${escapeHtml(tr('peer.rule.removed', 'There is no saved rule now.'))}</p>`}` : '';
        return `<div class="own-rule"><label class="ui-field"><span class="peer-field-label" data-i18n-skip>${escapeHtml(label)}</span>
            <textarea class="ui-control consciousness-owner-words" rows="4" data-own-draft="${escapeHtml(place.id)}" data-i18n-authored spellcheck="false">${escapeHtml(value)}</textarea></label>
            <div class="ui-action-row">${act('save-rule', place, tr('peer.rule.save', 'Save'), 'btn-default', writing(place, ui, 'rule') ? HELD : '')}${act('cancel-rule', place, tr('peer.rule.cancel', 'Cancel'), 'btn-ghost')}${resultHtml(`${place.id}:rule`)}</div>${concurrent}</div>`;
    }
    const head = `<div class="own-rule-head"><p class="peer-field-label" data-i18n-skip>${escapeHtml(label)}</p>${editable
        ? act('edit-rule', place, tr('peer.rule.edit', 'Edit'), 'btn-ghost') : ''}</div>`;
    const words = note ? ownerWordsHtml(note.text) : `<p class="own-text">${escapeHtml(tr('peer.rule.none', 'No rule yet. Edit says what it may ask for and what it may be told.'))}</p>`;
    return `<div class="own-rule">${head}${words}${editable ? resultHtml(`${place.id}:rule`, true) : ''}</div>`;
}

function switchHtml(place, ui, locked, label) {
    const busy = writing(place, ui, 'mayStart'), on = shown(place, ui, 'mayStart', place.peer?.mayStart === true);
    return `<label class="ui-switch"><input type="checkbox" role="switch" data-own-switch="${escapeHtml(place.id)}" data-i18n-skip aria-label="${escapeHtml(label)}" aria-checked="${on}"${on ? ' checked' : ''}${busy ? HELD : locked ? ' disabled' : ''}><span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>`;
}

const rowHtml = (title, meta, actions = '', result = '') => `<div class="ui-row settings-row own-row"><p class="ui-row-title" data-i18n-skip>${escapeHtml(title)}</p>`
    + `<div class="ui-row-meta"><span data-i18n-skip>${escapeHtml(meta)}</span></div>${actions ? `<div class="ui-row-actions">${actions}</div>` : ''}${result}</div>`;

function toWords(place, link) {
    if (link === 'silent' || link === 'paused') return tr('peer.outgoing.held', 'This side sends nothing while the link is Silent or Paused.');
    const to = place.link?.remoteMayStart;
    if (to === true) return tr('peer.outgoing.reported.yes', 'Allowed at introduction. The current choice there may differ.');
    if (to === false) return tr('peer.outgoing.reported.no', 'Not allowed at introduction. The current choice there may differ.');
    return tr('peer.outgoing.unreported', 'No permission was reported by the other side.');
}

/** The latest accepted work and its room: title and sender are authored; only the state word is translated. */
export function workRowHtml(place) {
    const work = place?.peerWork;
    if (!work) return '';
    if (work.unknown) return rowHtml(fmt('Work from {name}', { name: peerName(place) }), tr('peer.work.unread', 'Its accepted work could not be read now.'));
    const state = work.phase === 'paused' ? tr('peer.work.paused', 'Paused')
        : work.phase ? taskPresentation(work.phase).headline : '';
    const door = work.roomChatId ? act('open-work', place, tr('peer.work.open', 'Open work')) : '';
    return rowHtml(fmt('Work from {name}', { name: work.from || peerName(place) }),
        [work.title, state || tr('peer.work.state.unknown', 'State unknown')].filter(Boolean).join(SEP), door);
}

/** What the letter door does now with its requests for work (its `peerEffective`), in words: the first fact that
 *  refuses them, as the host names it, else that they start work here. */
export function fromWords(place) {
    const name = peerName(place), effect = place?.peerEffective || null, names = { name, here: tr('peer.here', 'this Ouroboros') };
    if (!effect || effect.assignments === null) return fmt('Whether {name} can start work here is not known now.', { name });
    if (effect.assignments) return fmt('{name} can ask {here} for work.', names);
    return {
        paused: fmt('While the link is paused, requests from {name} are refused.', { name }),
        not_mine: fmt('{name} is not marked as yours here: its requests are refused.', { name }),
        silent: fmt('{name} is Silent here, so work it would start could not answer: its requests are refused.', { name }),
        panic: fmt('A Panic stopped {here}: requests from {name} are refused until you return.', names),
    }[effect.reason] || fmt('{name} cannot start work here.', { name });
}

/** This computer's own letters door did not start or stopped, as the host names it on a channel (`door_not_running`)
 *  and on a refusal (`peer_door_not_running`). */
const DOOR_DOWN = new Set(['door_not_running', 'peer_door_not_running']);
/** A channel's raw facts behind Details: the host's error code, then its words. */
const channelRaw = (ch) => [ch?.errorCode, ch?.detail].filter(Boolean).join(': ');
// Local link.codeCheck is a different fact. Old channel projections can prove pending by their explicit subreason;
// no such marker and no explicit remote report leave the other side's confirmation unknown.
const remoteConfirmation = (ch) => ch?.remoteCodeCheck || (ch?.subreason === 'awaiting_remote_confirm' ? 'pending' : 'unreported');
const verifiedChannel = (ch) => ch?.state === 'up' && ch.subreason === 'return_check_verified'
    && remoteConfirmation(ch) === 'confirmed' && ch.lastCheck !== 'failed';
function returnFailure(ch) {
    switch (ch?.subreason) {
        case 'channel_reverse_unavailable': return tr('peer.channel.return_unavailable', 'Return path unavailable');
        case 'channel_reverse_mismatch': return tr('peer.channel.return_mismatch', 'Return path did not match this link');
        case 'channel_reverse_unreadable': return tr('peer.channel.return_unreadable', 'Could not check the return path');
        case 'channel_return_unverified': return tr('peer.channel.return_unverified', 'Return path not verified');
        case 'gateway_ports_exposed': return tr('peer.channel.return_exposed', 'Return port may be open to the network');
        default: return '';
    }
}

/** Runtime status of a cross-machine SSH letter channel, or null for same-computer links. */
export function channelStatusWords(place) {
    const link = place?.link;
    if (!link || link.transport !== 'channel') return null;
    const ch = link.channel, role = link.channelRole, alias = link.sshAlias, state = linkStateOf(place);
    if (ch?.state === 'unknown') {
        return { word: tr('peer.channel.unknown', 'Reachability unknown'), tone: 'muted', detail: channelRaw(ch),
            reconnect: role === 'opener' && Boolean(alias),
            next: ch.reason === 'not_checked' ? tr('peer.channel.not_checked', 'No SSH name is saved here, so this computer does not check it.') : '' };
    }
    // This computer's letters door is not running: a receiver says so whenever it does not listen, an opener when the
    // host names it; Reconnect cannot help (its door refuses it), a restart of this Ouroboros opens it again.
    if (role === 'receiver' ? ch?.state !== 'listening' : ch?.state === 'stopped' && DOOR_DOWN.has(ch.reason)) {
        return { word: tr('peer.channel.door_down', 'Letters door not running'), tone: 'error', detail: channelRaw(ch), reconnect: false,
            next: tr('peer.channel.door_down.next', 'Restart Ouroboros to open it again.') };
    }
    if (role === 'receiver') return { word: tr('peer.channel.listening', 'Letters door listening'), tone: 'ok', detail: '', reconnect: false };
    if (ch?.state === 'up') {
        // The host's latest health check of this open channel got no answer. It keeps the channel and what it last observed,
        // which no longer stands: neither Connected nor a confirmation is claimed until a check answers again. The check's
        // own error is the row's detail; a host that does not send one leaves the channel's note to speak.
        if (ch.lastCheck === 'failed' && state !== 'check') {
            return { word: tr('peer.channel.check_failed', 'Last check failed'), tone: 'warn',
                detail: ch.lastCheckDetail || ch.detail || '', reconnect: true };
        }
        const confirmation = remoteConfirmation(ch);
        if (confirmation === 'pending') {
            return { word: tr('peer.channel.awaiting_confirm', 'Channel open · awaiting confirmation there'), tone: 'warn', detail: '', reconnect: true };
        }
        // The introduction may still have a holder; that observation says nothing about a confirmed link.
        if (state !== 'active' && state !== 'silent' && state !== 'paused') {
            return { word: tr('peer.channel.open', 'Channel open'), tone: 'muted', detail: '', reconnect: false };
        }
        if (verifiedChannel(ch)) {
            if (state === 'paused') return { word: tr('peer.channel.open', 'Channel open'), tone: 'muted', detail: '', reconnect: false };
            return { word: alias ? fmt('Connected via {alias}', { alias }) : tr('peer.channel.up', 'Connected'), tone: 'ok', detail: '', reconnect: false };
        }
        const word = confirmation !== 'confirmed' && ch.subreason !== 'channel_check_unsupported'
            ? tr('peer.channel.confirm_unknown', 'Channel open · confirmation there unknown')
            : tr('peer.channel.return_unknown', 'Channel open · return path not verified');
        return { word, tone: 'muted', detail: ch.detail || '', reconnect: true };
    }
    if (ch?.state === 'starting') {
        return { word: alias ? fmt('Connecting to {alias}…', { alias }) : tr('peer.channel.starting', 'Connecting…'), tone: 'muted', detail: '', reconnect: false };
    }
    if (ch?.state === 'waiting_owner') {
        return { word: alias ? fmt('SSH to {alias} needs sign-in', { alias }) : tr('peer.channel.auth', 'SSH needs sign-in'), tone: 'warn', detail: ch.detail || '', reconnect: true,
            next: tr('peer.ssh.auth_required', 'SSH needs your sign-in. Unlock your SSH key (ssh-agent), then try again.') };
    }
    if (ch?.state === 'failed') {
        const who = alias || peerName(place), returnWord = returnFailure(ch);
        if (returnWord) {
            return { word: returnWord, tone: 'warn', detail: ch.detail || '', reconnect: true, ...(ch.subreason === 'gateway_ports_exposed'
                ? { next: fmt('If it stays, set GatewayPorts no for the SSH server on {alias}.', { alias: who }) } : {}) };
        }
        if (ch.subreason === 'channel_session_exhausted') {
            return { word: tr('peer.channel.session_exhausted', 'Needs a new introduction'), tone: 'warn', detail: '', reconnect: false };
        }
        // What the probe saw is the letters door there: a running Ouroboros may serve its owner without it.
        if (ch.reason === 'remote_door_unreachable') {
            // A Windows host's door has a new port after each start; a host that could not be asked for it says what to do.
            const asked = Boolean(ch.detail) && ['remote_shell_unsupported', 'remote_cli_not_found'].includes(ch.subreason);
            return { word: fmt('Letters door on {alias} unreachable', { alias: who }), tone: 'warn', detail: asked ? '' : ch.detail || '', reconnect: true,
                next: asked ? ch.detail : fmt('Restart Ouroboros on {alias}, then Reconnect.', { alias: who }) };
        }
        if (ch.reason === 'peer_cert_mismatch') {
            return { word: fmt('Letters door on {alias} has another certificate', { alias: who }), tone: 'error', detail: ch.detail || '', reconnect: true,
                next: tr('peer.channel.introduce_again', 'Introduce that Ouroboros again.') };
        }
        const word = ch.reason === 'host_key_failed'
            ? (ch.subreason === 'changed' ? fmt('Host key changed for {alias}', { alias: who }) : fmt('Unknown host key for {alias}', { alias: who }))
            : ch.reason === 'forwarding_refused' ? tr('peer.channel.forwarding_refused', 'SSH forwarding refused')
                : ch.reason === 'host_unreachable' ? (alias ? fmt('Cannot reach {alias}', { alias }) : tr('peer.channel.unreachable', 'Cannot reach host'))
                    : ch.reason === 'ssh_not_found' ? tr('peer.channel.ssh_missing', 'ssh not found')
                    : ch.reason === 'ssh_too_old' ? tr('peer.channel.ssh_too_old', 'OpenSSH older than 7.7')
                        : ch.reason === 'socket_path_too_long' ? tr('peer.channel.socket_long', 'Socket path too long')
                            : ch.reason === 'ssh_config_forwards' ? (ch.subreason === 'forwards_unconfirmed'
                                ? tr('peer.channel.forwards_unconfirmed', 'SSH forwards unconfirmed')
                                : tr('peer.channel.config_forwards', 'SSH config adds forwards'))
                            : ch.reason === 'ssh_containment_failed' ? tr('peer.channel.containment', 'ssh.exe not contained')
                            : ch.reason === 'peer_door_unshareable' ? tr('peer.channel.door_unshareable', 'Letters door not shareable with ssh.exe')
                            : ch.subreason === 'peer_door_tls_invalid' ? tr('peer.channel.door_key', 'The key of this computer’s letters door cannot be used')
                            : ch.subreason === 'peer_door_bind_failed' ? tr('peer.channel.door_down', 'Letters door not running')
                            : tr('peer.channel.failed', 'Channel offline');
        return { word, tone: 'error', detail: ch.detail || '', reconnect: true };
    }
    if (ch?.reason === 'panic') return { word: tr('peer.channel.panic', 'Stopped by Panic'), tone: 'muted', detail: '',
        reconnect: Boolean(alias && (state === 'active' || state === 'silent')) };
    if (state === 'check' || ch?.reason === 'code_check_pending') return { word: tr('peer.channel.pending', 'Waiting for code check'), tone: 'warn', detail: '', reconnect: false };
    if (ch?.reason === 'no_ssh_alias') return { word: tr('peer.channel.no_alias', 'No SSH name saved'), tone: 'muted', detail: '', reconnect: false };
    // A Pause does not stop a confirmed link's channel, so a stopped one never points to Active: when its ordinary start did
    // not open it, Reconnect tries once more (refused in the owner's words while the switch cannot be read).
    return { word: tr('peer.channel.stopped', 'Channel stopped'), tone: 'muted', detail: ch?.detail || '',
        reconnect: Boolean(alias && ['active', 'silent', 'paused'].includes(state)) };
}

/** Reconnect refused, in the owner's words and its next step; null leaves the generic words (errorWords). */
export function reconnectRefusal(error, place) {
    const code = error?.body?.refusal_code || error?.body?.error || '';
    const name = peerName(place);
    const text = {
        panic_active: tr('peer.channel.refused.panic', 'Panic is still in effect here. Reconnect after you return from it.'),
        switch_unreadable: tr('peer.channel.refused.switch', 'Could not read whether Panic holds here. Try Reconnect again.'),
        place_gone: tr('peer.channel.refused.place_gone', 'The place for this link was disconnected here.'),
        link_unknown: tr('peer.channel.refused.removed', 'This link was removed here.'),
        link_remote_unknown: fmt('{name} no longer knows this link. Introduce it again.', { name }),
        link_unconfirmed: tr('peer.channel.refused.unconfirmed', 'Check the code before reconnecting.'),
        peer_channel_refused: tr('peer.channel.refused.busy', 'The channel is already starting or stopping. Try again in a moment.'),
        peer_door_not_running: tr('peer.door.down', 'The local letters door is not running.'),
        peer_door_unsupported: tr('peer.door.unsupported', 'This system cannot carry a link to another computer.'),
    }[code];
    // Panic, an unreadable switch, a removed or forgotten link wait for the owner's own step (amber); a door that does not run fails.
    const failed = code === 'peer_door_not_running' || code === 'peer_door_unsupported';
    return text ? { text, tone: failed ? 'error' : 'warn', details: [code, error?.body?.detail].filter(Boolean).join(': ') } : null;
}

/** What a completed Reconnect left the channel at. Pending only carries a prior observation. */
export function reconnectAnswer(answer) {
    const ch = answer?.link?.channel;
    const said = (text, tone, ends = false) => ({ text, tone, ends });
    if (answer?.check === 'pending') return said(tr('peer.channel.checking', 'Checking…'), 'muted');
    if (ch?.state === 'up') {
        if (ch.lastCheck === 'failed') return said(tr('peer.channel.check_failed.done', 'Last check failed.'), 'warn');
        const confirmation = remoteConfirmation(ch);
        if (confirmation === 'pending') return said(tr('peer.channel.awaiting.done', 'Channel open; awaiting confirmation there.'), 'warn');
        if (verifiedChannel(ch)) return said(tr('peer.channel.reconnected', 'Reconnected.'), 'ok', true);
        return confirmation !== 'confirmed' && ch.subreason !== 'channel_check_unsupported'
            ? said(tr('peer.channel.confirm_unknown.done', 'Channel open; confirmation there is unknown.'), 'muted')
            : said(tr('peer.channel.return_unknown.done', 'Channel open; return path not verified.'), 'muted');
    }
    if (ch?.state === 'starting') return said(tr('peer.channel.still_starting', 'Still connecting.'), 'muted', true);
    if (ch?.state === 'waiting_owner') return said(tr('peer.channel.needs_signin', 'Needs SSH sign-in.'), 'warn');
    if (ch?.state === 'failed') return said(returnFailure(ch) || tr('peer.channel.still_offline', 'Still offline.'), 'error');
    if (ch?.state === 'unknown') return said(tr('peer.channel.unknown.done', 'Reachability unknown.'), 'muted', true);
    if (ch?.state === 'stopped') {
        return said(ch.reason === 'panic' ? tr('peer.channel.panic.done', 'Stopped by Panic.')
            : tr('peer.channel.stopped.done', 'Channel stopped.'), 'muted', true);
    }
    return said(tr('peer.channel.unread', 'The channel state could not be read.'), 'warn');
}

/** The Channel status row for cross-machine links, placed above Link; empty string for same-computer links. Its raw
 *  facts sit behind one Details: while a Reconnect result with its own Details stands, that one holds them too
 *  (`painted`), so the row never shows two. */
export function channelRowHtml(place, ui = { busy: '', pending: null }) {
    const info = channelStatusWords(place);
    if (!info) return '';
    const state = linkStateOf(place);
    const busy = writing(place, ui, 'channel');
    // On Pause it retries only the channel that carries Stop of accepted work (after SSH asked for a sign-in, say):
    // letters and new work stay paused, and a Panic or an unreadable switch refuses it there.
    const canReconnect = info.reconnect && ['active', 'silent', 'paused'].includes(state) && Boolean(place.link?.linkId);
    const button = canReconnect ? act('reconnect', place, busy ? tr('peer.channel.reconnecting', 'Reconnecting…') : tr('peer.channel.reconnect', 'Reconnect'), 'btn-default', busy ? HELD : '') : '';
    const detail = ui.results?.[`${place.id}:channel`]?.details ? '' : rawDetailsHtml(info.detail);
    return `<div class="ui-row settings-row own-row"><p class="ui-row-title" data-i18n-skip>${escapeHtml(tr('peer.channel', 'Channel'))}</p>`
        + `<div class="ui-row-meta"><span class="ui-status" data-tone="${escapeHtml(info.tone)}" data-i18n-skip>${escapeHtml(info.word)}</span>${info.next ? `<span class="ui-field-help" data-i18n-skip>${escapeHtml(info.next)}</span>` : ''}${detail}</div>`
        + (button ? `<div class="ui-row-actions">${button}</div>` : '') + resultHtml(`${place.id}:channel`, true) + '</div>';
}

function directionRowsHtml(place, ui) {
    const name = peerName(place), link = shown(place, ui, 'state', linkStateOf(place));
    const paused = linkStateOf(place) === 'paused';
    const title = fmt('Requests from {name}', { name });
    // The place's own three states (the place sheet's strip): Silent keeps the link and its messages, sends nothing.
    const strip = renderSegmentedField({ target: `own-state-${place.id}`, modifier: 'data-own-state', chosen: link,
        label: tr('peer.link', 'Link'), busy: writing(place, ui, 'state'),
        options: PLACE_STATES.map(({ value, label }) => ({ value, label: tr(`peer.link.${value}`, label) })) });
    const code = place.link?.code ? fmt('Code {code}', { code: codeWords(place.link.code) }) : '';
    const introduced = place.link?.createdAt ? fmt('introduced {when}', { when: whenWords(place.link.createdAt) }) : '';
    // While a write is out, the words stay the host's last reading; the switch holds the value it writes.
    const said = fromWords(place);
    const messages = place.peerEffective?.messages;
    const message = messages === true ? tr('peer.messages.yes', 'Messages it writes are kept in this conversation.')
        : messages === false ? tr('peer.messages.no', 'Messages it writes are not accepted here.')
            : tr('peer.messages.unknown', 'Whether messages are accepted here is not known now.');
    return `<div class="own-rows">${rowHtml(title, said, switchHtml(place, ui, paused || !place.peer || !Number.isInteger(place.revision), title), resultHtml(`${place.id}:from`, true))}`
        + rowHtml(tr('peer.messages', 'Messages from it'), message)
        + workRowHtml(place)
        + rowHtml(fmt('Requests to {name}', { name }), toWords(place, linkStateOf(place)))
        + channelRowHtml(place, ui)
        + rowHtml(tr('peer.link', 'Link'), paused ? (place.link?.transport === 'channel'
            ? tr('peer.link.paused.channel', 'Letters are paused. If the channel is reachable, you can still stop work you sent and check whether it stopped.')
            : tr('peer.link.paused.note', 'Nothing goes either way until you choose Active. The keys stay.'))
            : linkStateOf(place) === 'silent' ? fmt('Silent: what {name} writes is saved here, nothing is sent to it. The keys stay.', { name })
                : [code, introduced].filter(Boolean).join(SEP), strip, resultHtml(`${place.id}:state`, true))
        + '</div>';
}

// Why an address cannot open from here (peer_door.addressRefusal), and what to type instead.
function originWords(reason) {
    switch (reason) {
        case 'self': return tr('peer.origin.self', 'That is the address of this Ouroboros.');
        case 'same-host': return tr('peer.origin.same_host', 'In a browser it needs a host name of its own: sign-ins are kept by host name, so one would replace the other.');
        case 'peer-host': return tr('peer.origin.peer_host', 'Another Ouroboros here has this host name. Use a different host name for this address. Changing only the port will not help. If the other address was saved by mistake, remove it.');
        default: return tr('peer.origin.invalid', 'Type the address its interface opens at, like https://name.example, or http://127.0.0.1:port on this computer.');
    }
}

/** The address of its interface, this device's own (peer_door.js; owner 13.12.2026, №9): with it, its face beside Main
 *  opens it in this window. An old address remains removable when the link can no longer open. */
function originHtml(place, ui, snapshot) {
    if (snapshot.host === 'none') return '';
    const { origin: saved, refusal } = originChoice(place, { snapshot });
    const clear = saved ? act('clear-origin', place, tr('peer.origin.clear', 'Remove address'), 'btn-ghost') : '';
    const result = resultHtml(`${place.id}:origin`);
    if (!eligibleLink(place)) return clear ? `<div class="ui-action-row">${clear}${result}</div>` : '';
    if (!snapshot.scope) return `<p class="own-line" data-i18n-skip>${escapeHtml(tr('peer.origin.profile_pending', 'Waiting for the current data profile before showing saved addresses.'))}</p>`;
    const name = peerName(place), id = place.link.linkId;
    const hint = refusal ? originWords(refusal) : saved ? fmt('Its face beside Main opens {name} here. Kept on this device.', { name })
        : fmt('With the address of its interface, the face of {name} beside Main opens it here. Kept on this device.', { name });
    const cancel = act('cancel-origin', place, tr('peer.rule.cancel', 'Cancel'), 'btn-ghost', ui.origins?.[id] === undefined ? ' hidden' : '');
    return `<div class="own-origin"><label class="ui-field"><span class="peer-field-label" data-i18n-skip>${escapeHtml(fmt('Address of {name}', { name }))}</span>`
        + `<input class="ui-control" type="url" inputmode="url" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="https://"`
        + ` data-peer-origin="${escapeHtml(id)}" data-place="${escapeHtml(place.id)}" value="${escapeHtml(ui.origins?.[id] ?? saved)}"></label>`
        + `<p class="own-line" data-i18n-skip>${escapeHtml(hint)}</p><div class="ui-action-row">${act('save-origin', place, tr('peer.origin.save', 'Save'))}`
        + `${cancel}${clear}${result}</div></div>`;
}

/** The block's leftover addresses (peer_door.retiredOriginHolders): saved addresses no place in this list owns that
 *  still hold a host name a listed place's address needs — the one typed in its row, else its saved one. Each is
 *  offered for removal here because no row can clear it; a listed link's own entry is never here (its row clears it). */
export function retiredOriginRows(places, ui, snapshot = originSnapshot()) {
    if (!snapshot.scope || snapshot.host !== 'browser') return [];
    const holders = [], seen = new Set();
    for (const place of ownOrder((places || []).filter(isPeerPlace))) {
        if (!eligibleLink(place) || !place.link?.linkId) continue;
        const id = place.link.linkId, typed = ui?.origins?.[id];
        // The address this row is working on: what Save would send (the typed draft), else the saved one.
        const choice = typed === undefined ? originChoice(place, { snapshot }) : null;
        const origin = typed === undefined ? choice.origin : peerOrigin(String(typed).trim());
        const refusal = typed === undefined ? choice.refusal
            : origin ? addressRefusal(place, origin, { snapshot }) : '';
        if (refusal !== 'peer-host' || !origin) continue;
        for (const holder of retiredOriginHolders(origin, places, { snapshot })) {
            if (seen.has(holder.linkId)) continue;
            seen.add(holder.linkId);
            holders.push(holder);
        }
    }
    return holders;
}

/** One leftover address: what it is, why it is here, and its removal — a row like the block's others. */
const retiredRowHtml = (holder) => rowHtml(tr('peer.origin.retired', 'A leftover address'),
    fmt('The Ouroboros it was saved for is no longer in this list, and its address still holds {host}.',
        { host: new URL(holder.origin).hostname }),
    `<button type="button" class="btn btn-ghost btn-sm" data-own-act="drop-retired-origin"
        data-link="${escapeHtml(holder.linkId)}" data-peer="${escapeHtml(holder.peer)}"
        data-origin="${escapeHtml(holder.origin)}">${escapeHtml(tr('peer.origin.clear', 'Remove address'))}</button>`,
    resultHtml(`retired:${holder.linkId}`, true));

function stateTextHtml(place, state) {
    const name = peerName(place), words = {
        check: fmt('The link with {name} starts after you check the code on both sides.', { name }),
        removed: fmt('The link is removed on this side: its keys are deleted and nothing goes either way. {name} may still list {here}: remove the link in {name}\'s Circles too.', { name, here: HERE }),
        lost: fmt('{name} no longer knows this link: it was removed there, or a data folder moved. Nothing is sent to {name} until you introduce it again.', { name }),
        incomplete: tr('peer.link.incomplete', 'The introduction did not complete. Introduce it again.'),
        unknown: tr('peer.link.unread', 'Its link could not be read now.'),
    }[state];
    return words ? `<p class="own-text" data-i18n-skip>${escapeHtml(words)}</p>` : '';
}

function bodyHtml(place, ui, state, snapshot) {
    const talk = (tone) => act('conversation', place, tr('places.rooms.open', 'Open conversation'), tone);
    const remove = act('remove', place, tr('peer.link.remove', 'Remove link'), 'btn-ghost place-danger', writing(place, ui, 'link') ? HELD : '');
    const again = act('introduce', place, tr('peer.link.again', 'Introduce again'));
    const actions = {
        check: act('check', place, tr('peer.code.check', 'Check the code')) + remove,
        removed: again + talk('btn-ghost'),
        lost: again + talk('btn-ghost') + remove,
        incomplete: again,
        unknown: talk('btn-ghost'),
    }[state] ?? talk('btn-default') + remove;
    const quiet = place.quiet?.note ? `<p class="consciousness-foot" data-i18n-skip>${escapeHtml(tr(place.quiet.note, place.quiet.note))}</p>` : '';
    const row = `<div class="ui-action-row">${actions}${resultHtml(`${place.id}:links`)}</div>`;
    const open = state === 'active' || state === 'paused' || state === 'silent';
    // Waiting for its code check, an opener whose introduction's tunnel is live (its holder's own state) shows it as it
    // stands; the sentence above says letters wait for the check.
    const live = place.link?.channelRole === 'opener' && ['starting', 'up', 'waiting_owner', 'failed'].includes(place.link.channel?.state);
    const tunnel = state === 'check' && live ? channelRowHtml(place, ui) : '';
    const address = originHtml(place, ui, snapshot);
    const parts = open ? [ruleHtml(place, ui, true), directionRowsHtml(place, ui), address, quiet, row]
        : [stateTextHtml(place, state), tunnel && `<div class="own-rows">${tunnel}</div>`, row, address, ruleHtml(place, ui, false)];
    return `<div class="own-body">${parts.join('')}</div>`;
}

/** One row of the block: its head is the one control that opens it. */
export function ownRowHtml(place, ui = { open: '', editing: '', drafts: {}, busy: '', pending: null }, snapshot = originSnapshot()) {
    place = withReconnectObservation(place, ui.results?.[`${place.id}:channel`]);
    const state = linkStateOf(place), view = STATES[state], open = ui.open === place.id, name = peerName(place);
    const direction = state === 'active' ? directionWords(place) : '';
    const line = rowLine(place, state);
    const isChannel = place.link?.transport === 'channel' && (state === 'active' || state === 'silent');
    const ch = isChannel ? place.link.channel : null;
    const chHealthy = !isChannel || (place.link.channelRole === 'receiver'
        ? ch?.state === 'listening'
        : verifiedChannel(ch));
    const chProblem = !chHealthy ? channelStatusWords(place) : null;
    // A receiver's listening door says nothing of the other computer: its row never claims Connected.
    const listening = isChannel && state === 'active' && place.link.channelRole === 'receiver';
    const word = chProblem ? chProblem.word
        : state === 'active' && place.quiet?.word ? tr(place.quiet.word, place.quiet.word)
            : listening ? tr('peer.channel.listening', 'Letters door listening')
                : tr(`peer.state.${state}`, view.word);
    const tone = chProblem ? chProblem.tone
        : state === 'active' && place.quiet ? 'muted'
            : view.tone;
    const label = fmt('{name}: {state}', { name, state: [word, direction, line].filter(Boolean).join('; ') });
    // The app's disclosure (as a circle opens): its summary is the one control; one row is open at a time.
    return `<li><details class="ui-disclosure own-link" data-own-row="${escapeHtml(place.id)}" data-state="${state}"${open ? ' open' : ''}>
        <summary class="own-head" data-i18n-skip aria-label="${escapeHtml(label)}">
            <span class="own-pic">${faceHtml(place.accountId || place.link?.peerInstallId || place.id, 36)}</span>
            <span class="circle-head-main"><span class="own-name" data-i18n-authored>${escapeHtml(name)}</span><span class="own-line">${escapeHtml(line)}</span></span>
            <span class="own-state"><span class="ui-status" data-tone="${escapeHtml(tone)}">${escapeHtml(word)}</span>${direction ? `<span class="own-dir">${escapeHtml(direction)}</span>` : ''}</span>
        </summary>${open ? bodyHtml(place, ui, state, snapshot) : ''}</details></li>`;
}

/** The block: its title, Introduce an Ouroboros, a row for each Ouroboros of the owner's (or what it is for), and the
 *  removal of a leftover address that holds a host name one of them needs. */
export function ownBlockHtml(places, ui, snapshot = originSnapshot()) {
    const rows = ownOrder((places || []).filter(isPeerPlace));
    const retired = retiredOriginRows(places, ui, snapshot);
    const list = rows.length ? `<ul class="place-rows">${rows.map((place) => ownRowHtml(place, ui, snapshot)).join('')}</ul>`
        : `<p class="consciousness-copy">${escapeHtml(tr('peer.none', 'None yet. Another Ouroboros of yours can write here and, if allowed, ask for work.'))}</p>`;
    return `<section class="ui-card consciousness-card" data-own-block aria-label="${escapeHtml(tr('peer.block', 'Your Ouroboroses'))}">
        <div class="consciousness-card-head"><h3 class="dashboard-card-title">${escapeHtml(tr('peer.block', 'Your Ouroboroses'))}</h3>
        <button type="button" class="btn btn-default btn-sm" data-own-act="introduce">${escapeHtml(tr('peer.introduce', 'Introduce an Ouroboros'))}</button></div>
        ${list}${retired.length ? `<div class="own-rows">${retired.map(retiredRowHtml).join('')}</div>` : ''}</section>`;
}

const rowKey = (id) => `[data-own-row="${CSS.escape(id)}"] > summary`;
const sameChannel = (a, b) => a?.state === b?.state && a?.since === b?.since && a?.reason === b?.reason
    && a?.subreason === b?.subreason && remoteConfirmation(a) === remoteConfirmation(b) && (a?.lastCheck || '') === (b?.lastCheck || '');

function newerChannel(observed, { before, reply }) {
    if (!observed?.state || observed.state === 'unknown' || sameChannel(observed, before) || sameChannel(observed, reply)) return false;
    const found = Date.parse(observed.since);
    // The first places read can still carry the observation from before the press. Compare host observations, never
    // the browser clock. Without timestamps the changed state/reason is all the page can compare.
    return ![before, reply].some((entry) => found < Date.parse(entry?.since));
}

/** A completed check is a host observation too. Don't paint it beside a places read known to predate it. */
function withReconnectObservation(place, result) {
    const seen = result?.seen, reply = seen?.reply;
    if (!seen?.completed || !reply?.state || reply.state === 'unknown' || place?.link?.linkId !== seen.linkId) return place;
    const channel = place.link.channel;
    const at = Date.parse(channel?.since), repliedAt = Date.parse(reply.since);
    if (channel?.state === 'unknown' || sameChannel(channel, reply) || at > repliedAt) return place;
    return !channel || sameChannel(channel, seen.before) || at < repliedAt
        ? { ...place, link: { ...place.link, channel: reply } } : place;
}
/** What the owner can press or focus: a press or focus on one of these elsewhere is their own choice of place. */
const CONTROL = 'a[href], button, input, select, textarea, summary, [tabindex], [contenteditable="true"]';

/** The control a repaint gives focus back to, by its stable attributes ('' when it is not the block's). */
export function ownFocusKey(node) {
    const draft = node?.closest?.('[data-own-draft]');
    if (draft) return `[data-own-draft="${CSS.escape(draft.dataset.ownDraft)}"]`;
    const origin = node?.closest?.('[data-peer-origin]');
    if (origin) return `[data-peer-origin="${CSS.escape(origin.dataset.peerOrigin)}"]`;
    const control = node?.closest?.('[data-own-switch]');
    if (control) return `[data-own-switch="${CSS.escape(control.dataset.ownSwitch)}"]`;
    const segment = node?.closest?.('[data-own-state] [data-effort-value]');
    const segmentRow = segment?.closest('[data-own-row]');
    if (segmentRow) return `[data-own-row="${CSS.escape(segmentRow.dataset.ownRow)}"] [data-own-state] [data-effort-value="${CSS.escape(segment.dataset.effortValue)}"]`;
    const row = node?.closest?.('[data-own-row] > summary');
    if (row) return rowKey(row.parentElement.dataset.ownRow);
    const button = node?.closest?.('[data-own-act]');
    if (!button) return '';
    return `[data-own-act="${button.dataset.ownAct}"]${button.dataset.place ? `[data-place="${CSS.escape(button.dataset.place)}"]` : ':not([data-place])'}`;
}

/**
 * The block's controller on the Circles page: `html(places)` is drawn inside the page's own paint and `painted()` runs
 * after it (the results, and focus a finished sheet or write sends to a row); `paint()` asks the page to repaint,
 * `refresh()` to read again. Its writes are the place's own and the link doors'; the sheets it opens are injected
 * (`openIntro`, `openCodeCheck`, `openConversation`: the place sheet) so a test can drive it without a server.
 */
export function createOwnOuroboroses(body, { places, paint, refresh, openIntro, openCodeCheck, openConversation, openWork = openConversation,
    readRoster = (init) => readPlaces(init, { peerHistory: false }),
    shown = () => body.isConnected !== false && !(typeof body.getClientRects === 'function' && !body.getClientRects().length),
    askConfirm = openConfirmDialog, writes = { updatePlace, revokeLink, reconnectLink } } = {}) {
    const ui = { open: '', editing: '', drafts: {}, origins: {}, busy: '', pending: null, results: {}, focusAfter: '', focusBack: '' };
    // Places whose pending Reconnect was completed by a host notice that arrived before the response (write's say):
    // the response stores no `Checking…` ticket for a check that is already over.
    const settledChecks = new Set();
    const find = (id) => (places() || []).find((place) => place.id === id) || null;
    const say = (key, result) => { ui.results[key] = { ...result, at: Date.now() }; };
    // A sheet gives focus back at close by name, for the block repaints meanwhile: where a finished check or removal
    // sends it (the row), else the control that opened it, else its row.
    const current = (selector, id) => () => {
        const after = ui.focusAfter && body.querySelector(ui.focusAfter);
        if (after) { ui.focusAfter = ''; return after; }
        return (selector && body.querySelector(selector)) || (id ? body.querySelector(rowKey(id)) : null);
    };

    // A held control is disabled, so the repaint that holds it drops its focus. The write gives focus back once the place
    // is read again: to where it sends it (`focusAfter`), else to the control that had it; never when the owner pressed
    // or focused another control meanwhile, or left the page (DESIGN principle 6: focus stays where the reader left it).
    let hold = null, dropping = null, talkSeq = 0;
    function holdFocus() {
        const doc = globalThis.document, key = ownFocusKey(doc?.activeElement);
        const mine = { key, moved: false };
        const elsewhere = (event) => {
            const target = event.target?.closest?.(CONTROL);
            if (target && ownFocusKey(target) !== key) mine.moved = true;
        };
        doc?.addEventListener?.('focusin', elsewhere, true);
        doc?.addEventListener?.('pointerdown', elsewhere, true);
        mine.release = () => { doc?.removeEventListener?.('focusin', elsewhere, true); doc?.removeEventListener?.('pointerdown', elsewhere, true); };
        return mine;
    }
    // One write at a time; its control holds the value it writes until the place is read again. A refusal says its own
    // words (`refused`, else errorWords); «Changed elsewhere» is only a place revision conflict.
    async function write(place, field, value, slot, run, done, refused = () => null) {
        if (ui.busy) return;
        hold = holdFocus();
        ui.busy = place.id; ui.pending = { field, value }; delete ui.results[slot];
        if (field === 'channel') settledChecks.delete(place.id);  // a new check starts; a notice before it stays in the set
        paint();
        try {
            const outcome = await run();
            const ack = typeof done === 'function' ? done(outcome) : { text: done, tone: 'ok', ends: true };
            if (ack?.text) {
                // A notice completed this check after its response was already out (or in flight): no `Checking…` ticket.
                const notice = field === 'channel' && settledChecks.has(place.id);
                const linkId = place.link?.linkId;
                const seen = field === 'channel' ? { placeId: place.id, linkId, before: place.link?.channel,
                    completed: outcome?.check !== 'pending',
                    reply: outcome?.link?.linkId === linkId ? outcome?.link?.channel : null } : null;
                if (!notice) say(slot, seen ? { ...ack, seen } : ack);
            }
        } catch (error) {
            const conflict = error?.status === 409 && error?.body?.code === 'place_revision_conflict';
            say(slot, conflict ? { text: tr('places.conflict', 'Changed elsewhere; your text is kept.'), tone: 'warn' }
                : refused(error) || errorWords(error));
        }
        try {
            await refresh({ invalidate: field === 'channel' });  // Reconnect does not announce a client-side write.
        } finally {
            const mine = hold; hold = null; mine?.release();
            ui.busy = ''; ui.pending = null;
            // Where this write gives focus back, for the next paint alone (`painted`); nowhere once the owner moved on.
            ui.focusBack = mine && !mine.moved && shown() ? ui.focusAfter || mine.key : '';
            ui.focusAfter = '';
            paint();
        }
    }

    async function remove(place, opener) {
        const back = current(ownFocusKey(opener), place.id);
        const ok = await askConfirm({ title: tr('peer.remove.confirm.title', 'Remove this link?'),
            body: tr('peer.remove.confirm.body', 'Nothing goes over this link after removal. The other side still lists it; remove it in Circles there too.'),
            confirmLabel: tr('peer.link.remove', 'Remove link'), danger: true });
        if (!ok) { back()?.focus({ preventScroll: true }); return; }
        ui.focusAfter = rowKey(place.id);
        await write(place, 'link', true, `${place.id}:links`, async () => {
            const outcome = await writes.revokeLink(place.link.linkId);
            if (!outcome?.revokedAt) throw new Error(tr('peer.link.remove.unconfirmed', 'Removal was not confirmed.'));
            announcePlacesChange({ placeId: place.id });
        }, tr('peer.link.removed', 'Link removed.'));
    }

    const editKey = (id) => `[data-own-act="edit-rule"][data-place="${CSS.escape(id)}"]`;
    const closeEditor = (id) => { ui.editing = ''; delete ui.drafts[id]; ui.focusAfter = editKey(id); };
    const ruleBase = (place) => {
        const note = ruleNote(place);
        return { noteId: note?.id ?? '', text: note?.text ?? null, revision: place.revision };
    };
    function saveRule(place) {
        const id = place.id, draft = ui.drafts[id];
        if (ui.editing !== id || !draft || ui.busy) return;
        const base = draft.base, submitted = draft.value, text = submitted.trim(), slot = `${id}:rule`;
        if (!Number.isInteger(base.revision)) {
            say(slot, { text: tr('peer.rule.revision.unread', 'The rule’s saved version could not be read.'), tone: 'warn' }); paint(); return;
        }
        if (text === (base.text ?? '')) { closeEditor(id); paint(); return; }
        const change = { ...(base.noteId ? { remove_note: base.noteId } : {}), ...(text ? { add_note: text } : {}),
            expected_revision: base.revision };
        void write(place, 'rule', text, slot, async () => {
            let saved;
            try {
                saved = await writes.updatePlace(id, change);
            } catch (error) {
                const current = error?.status === 409 && error.body?.place;
                if (ui.drafts[id] === draft && current && Number.isInteger(current.revision)) {
                    const note = [...(current.notes || [])].reverse().find((item) => ['owner', 'migration'].includes(item.author));
                    draft.base = { noteId: note?.note_id ?? '', text: note?.text ?? null, revision: current.revision };
                    draft.conflict = true;
                }
                throw error;
            }
            if (ui.drafts[id] !== draft) return;
            if (ui.editing === id && draft.value === submitted) closeEditor(id);
            else if (saved && Number.isInteger(saved.revision)) { draft.base = ruleBase(saved); draft.conflict = false; }
        }, tr('peer.rule.saved', 'Saved.'));
    }

    // The address is this browser's own, written at once; what it opens is checked when the face is pressed.
    const originKey = (id) => `[data-peer-origin="${CSS.escape(id)}"]`;
    const win = globalThis.window;
    let addressProfile = '';
    const discardOrigin = (place) => {
        const id = place.link.linkId;
        delete ui.origins[id]; delete ui.results[`${place.id}:origin`]; ui.focusAfter = originKey(id);
        paint();
    };
    function keepOrigin(place, origin) {
        const id = place.link.linkId, slot = `${place.id}:origin`;
        if (!storeOrigin(place, origin)) {
            say(slot, { text: tr('peer.origin.unsaved', 'This browser did not keep it.'), tone: 'error' });
        } else {
            delete ui.origins[id];
            say(slot, origin ? { text: tr('peer.rule.saved', 'Saved.'), tone: 'ok', ends: true }
                : { text: tr('peer.origin.removed', 'Address removed.'), tone: 'ok', ends: true });
            if (!origin) ui.focusAfter = originKey(id);
        }
        paint();
    }
    function saveOrigin(place) {
        if (!eligibleLink(place)) return;
        const snapshot = originSnapshot(win);
        if (!snapshot.scope || snapshot.scope !== addressProfile || snapshot.host === 'none') return;
        const id = place.link.linkId, typed = String(ui.origins[id] ?? body.querySelector(originKey(id))?.value ?? '').trim();
        if (!typed) {
            if (originChoice(place, { win, snapshot }).origin) keepOrigin(place, ''); else discardOrigin(place);
            return;
        }
        const origin = peerOrigin(typed), refusal = origin ? addressRefusal(place, origin, { win, snapshot }) : 'invalid';
        if (refusal) {
            say(`${place.id}:origin`, { text: originWords(refusal), tone: 'error' });
            paint();
            return;
        }
        keepOrigin(place, origin);
    }

    async function dropRetired(button) {
        const { link: linkId, peer, origin } = button.dataset;
        const scope = originSnapshot(win).scope, slot = `retired:${linkId}`;
        if (dropping || !scope || scope !== addressProfile) return;
        const pending = new AbortController(); dropping = pending;
        try {
            const fresh = await readRoster({ signal: pending.signal });
            if (!Array.isArray(fresh?.places) || fresh.places.some((place) => isPeerPlace(place) && place.peerEffective?.reason === 'unknown')) {
                throw new Error('Places unavailable');
            }
            if (dropping !== pending || !shown() || originSnapshot(win).scope !== scope) return;
            // The helper rereads the exact link/peer/origin entry and removes it only if the fresh roster leaves it unowned.
            if (!removeRetiredOrigin({ linkId, peer, origin }, fresh.places, { win })) {
                say(slot, { text: tr('peer.origin.retired.gone', 'That address is not there to remove any more.'), tone: 'warn' });
            }
        } catch {
            if (dropping === pending && shown() && originSnapshot(win).scope === scope) {
                say(slot, { text: tr('places.unavailable', 'Places could not be read.'), tone: 'error' });
            }
        } finally {
            if (dropping === pending) { dropping = null; if (shown()) paint(); }
        }
    }

    const actions = {
        introduce: (place, button) => openIntro({ returnFocus: current(ownFocusKey(button), place?.id), again: place }),
        check: (place, button) => openCodeCheck(place, { returnFocus: current(ownFocusKey(button), place.id) }),
        conversation: (place, button) => openConversation(place, { returnFocus: current(ownFocusKey(button), place.id) }),
        'open-work': (place, button) => openWork(place, { returnFocus: current(ownFocusKey(button), place.id) }),
        remove: (place, button) => remove(place, button),
        'edit-rule': (place) => {
            ui.editing = place.id;
            const base = ruleBase(place);
            ui.drafts[place.id] ??= { base, value: base.text ?? '' }; delete ui.results[`${place.id}:rule`]; paint();
            const field = body.querySelector(`[data-own-draft="${CSS.escape(place.id)}"]`);
            field?.focus({ preventScroll: true }); field?.setSelectionRange?.(field.value.length, field.value.length);
        },
        'cancel-rule': (place) => { closeEditor(place.id); paint(); },
        'save-rule': (place) => saveRule(place),
        'save-origin': (place) => saveOrigin(place),
        'cancel-origin': (place) => discardOrigin(place),
        'clear-origin': (place) => {
            const snapshot = originSnapshot(win);
            if (snapshot.scope === addressProfile && originChoice(place, { win, snapshot }).origin) keepOrigin(place, '');
        },
        'drop-retired-origin': (_place, button) => dropRetired(button),
        reconnect: (place) => {
            if (!place?.link?.linkId || !writes.reconnectLink) return;
            void write(place, 'channel', true, `${place.id}:channel`, () => writes.reconnectLink(place.link.linkId), reconnectAnswer,
                (error) => reconnectRefusal(error, place));
        },
    };

    const onClick = (event) => {
        const button = event.target.closest?.('[data-own-act]');
        if (button && body.contains(button) && !button.disabled) {
            ++talkSeq;
            const place = button.dataset.place ? find(button.dataset.place) : null;
            if (button.dataset.place && !place) return;
            void actions[button.dataset.ownAct]?.(place, button);
            return;
        }
        const segment = event.target.closest?.('[data-own-state] [data-effort-value]');
        if (!segment || !body.contains(segment) || segment.disabled || ui.busy) return;
        const place = find(segment.closest('[data-own-row]')?.dataset.ownRow);
        const state = segment.dataset.effortValue;
        if (place && state !== place.state) {
            void write(place, 'state', state, `${place.id}:state`, () => writes.updatePlace(place.id, { state }), {
                paused: tr('peer.link.paused.done', 'Link paused.'), silent: tr('peer.link.silent.done', 'Link silent.'),
            }[state] || tr('peer.link.active.done', 'Link active.'));
        }
    };
    const onChange = (event) => {
        const control = event.target.closest?.('[data-own-switch]');
        if (!control || !body.contains(control)) return;
        const place = find(control.dataset.ownSwitch);
        if (!place?.peer || !Number.isInteger(place.revision) || ui.busy) {  // pressed while another write is out: the switch goes back to what is stored
            control.checked = place ? place.peer?.mayStart === true : !control.checked;
            control.setAttribute('aria-checked', String(control.checked));
            return;
        }
        // The ack names the choice saved; what the letter door does with it is the row's words after the next read.
        const mayStart = control.checked;
        void write(place, 'mayStart', mayStart, `${place.id}:from`,
            () => writes.updatePlace(place.id, { peer: { mine: place.peer.mine, may_start: mayStart }, expected_revision: place.revision }), tr('peer.rule.saved', 'Saved.'));
    };
    // A typed address stays this view's draft until Save; an old result clears, as an edited rule's does.
    const typedOrigin = (typed) => {
        if (!typed) return;
        const id = typed.dataset.peerOrigin, place = find(typed.dataset.place);
        const dirty = place && typed.value !== originChoice(place, { win }).origin;
        if (dirty) ui.origins[id] = typed.value; else delete ui.origins[id];
        const cancel = typed.closest('[data-own-row]')?.querySelector('[data-own-act="cancel-origin"]');
        if (cancel) cancel.hidden = !dirty;
        const slot = `${typed.dataset.place}:origin`;
        if (ui.results[slot]) { delete ui.results[slot]; setResult(body.querySelector(`[data-own-result="${CSS.escape(slot)}"]`), {}); }
    };
    const onInput = (event) => {
        const field = event.target.closest?.('[data-own-draft]');
        if (!field) { typedOrigin(event.target.closest?.('[data-peer-origin]')); return; }
        const id = field.dataset.ownDraft;
        if (ui.drafts[id]) ui.drafts[id].value = field.value;
        if (ui.results[`${id}:rule`]) { delete ui.results[`${id}:rule`]; setResult(body.querySelector(`[data-own-result="${CSS.escape(`${id}:rule`)}"]`), {}); }
    };
    // Enter in the address saves it, as Save does.
    const onKeydown = (event) => {
        const field = event.target.closest?.('[data-peer-origin]');
        if (!field || event.key !== 'Enter' || event.isComposing) return;
        event.preventDefault();
        const place = find(field.dataset.place);
        if (place) saveOrigin(place);
    };
    // One row open at a time: opening one closes the other and draws its body; a fold inserted open echoes its own toggle.
    const onToggle = (event) => {
        const fold = event.target?.matches?.('[data-own-row]') ? event.target : event.target?.closest?.('[data-own-row]');
        if (!fold || !body.contains(fold)) return;
        if (event.target !== fold && event.target?.matches?.('details')) return;  // a Details inside an open row is not the row
        const id = fold.dataset.ownRow;
        if (fold.open && ui.open !== id) { ui.open = id; ui.editing = ''; ui.results = {}; paint(); } else if (!fold.open && ui.open === id) { ui.open = ''; ui.editing = ''; }
    };
    body.addEventListener('toggle', onToggle, true);
    body.addEventListener('click', onClick);
    body.addEventListener('change', onChange);
    body.addEventListener('input', onInput);
    body.addEventListener('keydown', onKeydown);
    const onBinding = (event) => { if (event.detail?.binding && shown()) paint(); };
    const onStorage = (event) => { if ((event.key === STORE || event.key === null) && shown()) paint(); };
    win?.addEventListener?.(ORIGINS_CHANGED, onBinding);
    win?.addEventListener?.('storage', onStorage);
    return {
        html(list) {
            for (const [key, { seen }] of Object.entries(ui.results)) {
                if (!seen) continue;
                const link = list?.find((place) => place.id === seen.placeId)?.link;
                if (link?.linkId !== seen.linkId || newerChannel(link?.channel, seen)) delete ui.results[key];
                // A read that has caught up with the completed outcome is the post-press channel: what stood before the press
                // is no longer a stale read to guard against, so a later return to it (Panic after a Reconnect) is news.
                else if (seen.completed && seen.reply && sameChannel(link?.channel, seen.reply)) seen.before = null;
            }
            const snapshot = originSnapshot(win);
            if (snapshot.scope && snapshot.scope !== addressProfile) {
                addressProfile = snapshot.scope;
                ui.origins = {};
                for (const key of Object.keys(ui.results)) if (key.endsWith(':origin') || key.startsWith('retired:')) delete ui.results[key];
            }
            return ownBlockHtml(list, ui, snapshot);
        },
        /** The host published a change of one place (a check ends with one even when the channel stayed as it was): that place's
         *  Reconnect still `Checking…` at its answer is over, so the read this notice asks for paints the channel without it. A
         *  notice that names no place ends every such check. The notice can arrive before the check's own response: it is
         *  remembered per place, so the response that still paints `Checking…` stores no ticket either way. */
        settleChecks(placeId = '') {
            for (const [key, { seen }] of Object.entries(ui.results)) {
                if (seen && !seen.completed && (!placeId || seen.placeId === placeId)) delete ui.results[key];
            }
            if (placeId) settledChecks.add(placeId); else settledChecks.clear();
        },
        /** After each paint of the page: the results the writes keep (an acknowledgement ends by itself), then focus
         *  where a finished sheet or write sent it, unless the owner has put it somewhere since. A write's return is
         *  this paint's alone, never a later one's. */
        painted() {
            const now = Date.now();
            for (const [key, result] of Object.entries(ui.results)) {
                if (result.ends && now - result.at >= SAVE_ACK_MS) { delete ui.results[key]; continue; }
                // A Channel result with Details of its own also holds the channel's (its row then draws none).
                const channel = result.details && key.endsWith(':channel')
                    ? channelStatusWords(withReconnectObservation(find(key.slice(0, -':channel'.length)), result))?.detail : '';
                setResult(body.querySelector(`[data-own-result="${CSS.escape(key)}"]`), channel ? { ...result, details: `${result.details}\n${channel}` } : result);
            }
            const back = ui.focusBack; ui.focusBack = '';
            const target = (back || ui.focusAfter) && body.querySelector(back || ui.focusAfter);
            if (!target) return;
            if (!back) ui.focusAfter = '';
            const active = document.activeElement;
            if (!active || active === document.body) target.focus({ preventScroll: true });
        },
        /** A face's Letters opens only the subject of the current request, from a successful full read. */
        async talk(placeId, current) {
            const request = ++talkSeq, fresh = await refresh();
            if (request !== talkSeq || !current(fresh) || !shown()) return false;
            const place = fresh?.places.find((item) => item.id === placeId && eligibleLink(item));
            if (!place) return false;
            ui.open = placeId; ui.results = {}; ui.focusAfter = rowKey(placeId);
            paint();
            actions.conversation(place, null);
            return true;
        },
        /** After an introduction or its check: its row opens, and focus comes back to it. */
        reveal(placeId) { if (placeId) { ui.open = placeId; ui.results = {}; ui.focusAfter = rowKey(placeId); } },
        holdsWork: () => Boolean(ui.busy || dropping || Object.keys(ui.origins).length
            || Object.values(ui.drafts).some(({ value, base }) => value !== (base.text ?? ''))),
        dispose() {
            ++talkSeq;
            dropping?.abort(); dropping = null;
            hold?.release(); hold = null; ui.focusBack = '';
            win?.removeEventListener?.(ORIGINS_CHANGED, onBinding);
            win?.removeEventListener?.('storage', onStorage);
            body.removeEventListener('toggle', onToggle, true);
            body.removeEventListener('click', onClick);
            body.removeEventListener('change', onChange);
            body.removeEventListener('input', onInput);
            body.removeEventListener('keydown', onKeydown);
        },
    };
}

/** The circles' own places: every place but the owner's Ouroboroses, which have their block. */
export const circlePlaces = (places) => (places || []).filter((place) => !isPeerPlace(place));
