// The browser client of my human's doors to a link with another Ouroboros of theirs (`POST /api/peer-links/*`,
// gateway/peer_letters_api.py) and the reader of a linked place's own facts on `/api/places` (place_projection.py:
// `peer`, `peer_effective`, `peer_facts`, `link`). Every JSON shape of this surface is read here, so a field the
// server renames is one fix in this file. Readers are tolerant (a missing field stays absent, never a guessed zero); writers send exactly
// the door's keys.
import { apiFetch, jsonPost } from './api_client.js';

export const PEER_CONNECTOR = 'ouroboros';
/** A place that is another Ouroboros of the owner's (peer_links: connector and provider `ouroboros`). */
export const isPeerPlace = (place) => place?.connector === PEER_CONNECTOR;

const text = (value) => (value === null || value === undefined ? '' : String(value));
const object = (value) => (value && typeof value === 'object' && !Array.isArray(value) ? value : null);
const bool = (value) => (value === true ? true : value === false ? false : null);
// The host's pending-step alphabet (peer_links._ssh_pending_step): 'confirm', 'introduce', or '' (none waiting).
// A word outside it (a newer host) or a reply that does not report the step is unknown (null), never an explicit ''.
const pendingStep = (value) => (value === 'confirm' || value === 'introduce' || value === '' ? value : null);
export const isPeerCode = (value) => typeof value === 'string' && value.length === 6 && /^[0-9]{6}$/.test(value);
const remoteCodeFacts = (data) => ({
    remoteCode: isPeerCode(data?.remote_code) ? data.remote_code : '',
    remoteCodeCheck: ['pending', 'confirmed'].includes(data?.code_check) ? data.code_check : 'unreported',
    sshAlias: text(data?.ssh_alias),
    // The other computer answered that it no longer holds this introduction (`revoked` there, or `missing`). A host that does not
    // say leaves it false, and an unread code stays the unread-code case.
    remoteWithdrawn: data?.remote_withdrawal === 'revoked' || data?.remote_withdrawal === 'missing',
    ...(typeof data?.remote_read_refusal?.refusal_code === 'string' && data.remote_read_refusal.refusal_code
        ? { remoteReadRefusal: data.remote_read_refusal } : {}),
});

/** Runtime status of a cross-machine SSH letter channel, or null when absent. `errorCode`: the host's code for this
 *  computer's own letters door that did not start (with its words in `detail`), '' otherwise. `lastCheck`: `failed` when
 *  the host's latest health check of the open channel got no answer (it keeps the channel and what it last observed),
 *  '' when it did or the host does not say; `lastCheckDetail`: the specific error that check returned ('' when the host
 *  does not say). */
export function normalizeChannel(raw) {
    const ch = object(raw);
    if (!ch) return null;
    return { state: text(ch.state), since: text(ch.since), reason: text(ch.reason), subreason: text(ch.subreason),
        remoteCodeCheck: text(ch.remote_code_check), lastCheck: ch.last_check === 'failed' ? 'failed' : '',
        lastCheckDetail: text(ch.last_check_detail),
        detail: text(ch.detail), errorCode: text(ch.error_code), nextRetryAt: ch.next_retry_at ? text(ch.next_retry_at) : null };
}

/** The facts of one linked place in the browser's names; `{}` for any other place, so its shape stays as it was. Its
 *  conversation is the place's own (`rooms`, the place sheet), read like any place's.
 *  Python contract: `ouroboros/gateway/client_contracts.py::PlaceSummary`. */
export function peerPlaceFacts(raw) {
    const place = object(raw) || {};
    if (place.connector !== PEER_CONNECTOR) return {};
    const peer = object(place.peer), link = object(place.link), effective = object(place.peer_effective);
    const work = object(place.peer_work), room = object(place.peer_room);
    return {
        peer: peer ? { mine: peer.mine === true, mayStart: peer.may_start === true } : null,
        // What the letter door accepts from it now (peer_links.effective_permissions), never derived here:
        // `messages` and `assignments` true | false | null (null: the link registry could not be read), and
        // `reason`, the first fact that refuses what is refused ('' when nothing is).
        peerEffective: effective ? { messages: bool(effective.messages), assignments: bool(effective.assignments),
            reason: text(effective.reason) } : null,
        peerFacts: text(place.peer_facts),
        // `remoteUnknownAt`: since when the other side answers that it does not know this link (it needs a new
        // introduction; nothing is sent until then). `sshAuto`: this Mac made it with an SSH name (connect-ssh), so its
        // code check reads the other computer's code and may confirm both; a link accepted by hand never says so.
        link: link ? { linkId: text(link.link_id), code: text(link.code), codeCheck: text(link.code_check),
            peerInstallId: text(link.peer_install_id), createdAt: text(link.created_at), revokedAt: text(link.revoked_at),
            remoteMayStart: bool(link.remote_may_start), remoteUnknownAt: text(link.remote_unknown_at),
            transport: text(link.transport), channelRole: text(link.channel_role), sshAlias: text(link.ssh_alias),
            sshAuto: link.ssh_auto === true, sshPendingStep: pendingStep(link.ssh_pending_step), channel: normalizeChannel(link.channel) } : null,
        // Its letters' work whose record changed last, as its acceptance record states it (place_projection
        // .peer_works, the owner's list read only): who sent it, its title, its stored status and the room it lives
        // in; no date (the record keeps no acceptance time). Absent: none was accepted; `unknown`: the store could not
        // be read now (never a guessed absence).
        peerWork: work?.unknown === true ? { unknown: true } : work && text(work.task_id) ? { taskId: text(work.task_id),
            title: text(work.title), status: text(work.status), phase: text(work.phase), from: text(work.from),
            roomChatId: Number.isSafeInteger(work.room_chat_id) ? work.room_chat_id : null } : null,
        // While nothing has arrived from it, the room this side wrote to it in and the time of its newest receipt there
        // (place_projection.peer_rooms, the owner's list read only); its words are read there like any room's.
        peerRoom: room?.unknown === true ? { unknown: true } : room && Number.isSafeInteger(room.room_chat_id)
            ? { roomChatId: room.room_chat_id, wroteAt: text(room.wrote_at) } : null,
    };
}

/** A link as the doors answer it (`peer_links.link_view`): never a key or a hash. */
export function normalizeLink(raw) {
    const link = object(raw) || {};
    return { linkId: text(link.link_id), placeId: text(link.place_id), peerLabel: text(link.peer_label),
        peerUrl: text(link.peer_url), peerInstallId: text(link.peer_install_id), code: text(link.code),
        // This installation's own id as the link records it: the face the other side draws for it (peer_faces.js).
        ownInstallId: text(link.own_install_id),
        codeCheck: text(link.code_check), createdAt: text(link.created_at), revokedAt: text(link.revoked_at),
        remoteMayStart: bool(link.remote_may_start), state: text(link.state),
        transport: text(link.transport), channelRole: text(link.channel_role), sshAlias: text(link.ssh_alias),
        // `sshPendingStep`: '' is this host's word that no step is waiting (it records one before sending it); null, a
        // reply that does not report it or a word outside the host's alphabet, is unknown (never read as '').
        sshAuto: link.ssh_auto === true, sshPendingStep: pendingStep(link.ssh_pending_step),
        channel: normalizeChannel(link.channel) };
}

/** My human's invitation: `mayStart` is their answer about the other computer, `note` the rule for its place, `label`
 *  what the coming Ouroboros is called here. `{invite, linkId, expiresAt}`; the invite works once, for 15 minutes. */
export async function createInvite({ mayStart, note = '', label = '' }) {
    const data = await jsonPost('/api/peer-links/invite', { may_start: mayStart === true,
        ...(note.trim() ? { note: note.trim() } : {}), ...(label.trim() ? { label: label.trim() } : {}) });
    return { invite: text(data?.invite), linkId: text(data?.link_id), expiresAt: text(data?.expires_at) };
}

/** What a pasted invitation says, read without accepting it: who sent it, from where, until when. */
export async function previewInvite(invite) {
    const data = await jsonPost('/api/peer-links/accept', { invite: String(invite || '').trim(), preview: true });
    return { linkId: text(data?.link_id), peerLabel: text(data?.peer_label), peerUrl: text(data?.peer_url),
        peerInstallId: text(data?.peer_install_id), remoteMayStart: bool(data?.remote_may_start),
        expiresAt: text(data?.expires_at), remote: data?.remote === true || text(data?.transport) === 'channel',
        transport: text(data?.transport), doorDir: text(data?.door_dir) };
}

/** Accept a pasted invitation: the link starts paused, its code unchecked (`confirmLink` starts it). */
export async function acceptInvite({ invite, mayStart, note = '', label = '', sshAlias = '' }) {
    return normalizeLink(await jsonPost('/api/peer-links/accept', { invite: String(invite || '').trim(),
        may_start: mayStart === true, ...(note.trim() ? { note: note.trim() } : {}),
        ...(label.trim() ? { label: label.trim() } : {}), ...(sshAlias.trim() ? { ssh_alias: sshAlias.trim() } : {}) }));
}

/** Connect to another computer's Ouroboros over the owner's SSH alias: invites there, opens channel, returns both codes. */
export async function connectSsh({ sshAlias, mayStart, remoteMayStart = true, note = '', label = '', attemptId = '' }) {
    const data = await jsonPost('/api/peer-links/connect-ssh', {
        ssh_alias: String(sshAlias || '').trim(),
        may_start: mayStart === true,
        remote_may_start: remoteMayStart !== false,
        ...(attemptId ? { attempt_id: attemptId } : {}),
        ...(note.trim() ? { note: note.trim() } : {}),
        ...(label.trim() ? { label: label.trim() } : {}),
    }, { requireBody: true, rejectOkFalse: true });
    const raw = data?.link || data;
    // A broken acknowledgement can follow a committed introduction. An empty sheet with a new Connect is not a reply.
    if (typeof raw?.link_id !== 'string' || !raw.link_id || typeof raw.place_id !== 'string' || !raw.place_id
        || !isPeerCode(raw.code) || raw.code_check !== 'pending' || raw.revoked_at) throw new Error('Unreadable introduction reply');
    return { link: normalizeLink(raw), ...remoteCodeFacts(data) };
}

export async function readLink(linkId, signal) {
    const response = await apiFetch(`/api/peer-links/${encodeURIComponent(linkId)}`, { signal });
    if (!response.ok) throw new Error('The link could not be read.');
    const value = await response.json();
    return value?.link ? normalizeLink(value.link) : null;
}

/** The other computer's code for a waiting link this Mac made with an SSH name, read there over that SSH name. */
export async function readRemoteCode(linkId) {
    const data = await jsonPost(`/api/peer-links/${encodeURIComponent(linkId)}/remote-code`, {}, { requireBody: true });
    // The code and check belong to this exact link there; the pending step belongs to that link here.
    if (data?.link_id !== linkId) throw new Error('Unreadable remote code reply');
    return { linkId, ...remoteCodeFacts(data),
        ...(Object.hasOwn(data, 'ssh_pending_step') ? { sshPendingStep: pendingStep(data.ssh_pending_step) } : {}) };
}

/** My human compared the six digits on both sides: this side's letters start (optionally confirming remote first). Its
 *  receipt is this exact link, confirmed and not removed: a reply that cannot be read, or says anything else, proves
 *  nothing about what was committed, so it is no answer and the caller reads the link. */
export async function confirmLink(linkId, { confirmRemote = false } = {}) {
    const data = await jsonPost(`/api/peer-links/${encodeURIComponent(linkId)}/confirm`,
        confirmRemote ? { confirm_remote: true } : {}, { requireBody: true });
    if (data?.link_id !== linkId || data.code_check !== 'confirmed' || data.revoked_at) throw new Error('Unreadable confirmation reply');
    return normalizeLink(data);
}

/** Remove the link on this side: its key leaves, letters stop both ways, the place pauses. With `revokeRemote` (a link
 *  made with an SSH name) it is removed here first, then there: `remoteRevoked` says whether that was confirmed (null
 *  when not asked), `remoteRefusalCode` why not. `expectPending` — a code-check sheet's removal, made while the
 *  link awaited its check — is refused without removing anything once the introduction was confirmed or removed
 *  meanwhile. */
export async function revokeLink(linkId, { revokeRemote = false, expectPending = false } = {}) {
    const body = { ...(revokeRemote ? { revoke_remote: true } : {}), ...(expectPending ? { expect_pending: true } : {}) };
    const data = await jsonPost(`/api/peer-links/${encodeURIComponent(linkId)}/revoke`, body, { requireBody: true });
    if (data?.link_id !== linkId || typeof data.revoked_at !== 'string' || !data.revoked_at) throw new Error('Unreadable removal reply');
    return { ...normalizeLink(data), remoteRevoked: bool(data?.remote_revoked), remoteRefusalCode: text(data?.remote_refusal_code) };
}

/** Wake or restart an opener SSH channel holder. `pending` means the response carries only its last observation. */
export async function reconnectLink(linkId) {
    const data = await jsonPost(`/api/peer-links/${encodeURIComponent(linkId)}/reconnect`, {});
    return { ok: data?.ok === true, check: data?.check === 'pending' ? 'pending' : 'completed',
        link: data?.link ? normalizeLink(data.link) : null };
}

/** `host:port` of an Ouroboros's address (its computer has no other name here), '' when it is not a URL. */
export function addressOf(url) {
    try {
        return new URL(String(url || '')).host;
    } catch {
        return '';
    }
}
