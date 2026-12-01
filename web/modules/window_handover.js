// The tab a renewed macOS window takes back (#2791; ouroboros/launcher_webview_renewal.py). A fresh web view after the
// owner's Restart or a completed Update, a launcher's exec included, is a new tab, so what this tab alone keeps would stay
// behind: the room on screen, a staged reply with its passage, words kept for the tab, a draft's uploads, the copies of
// sends not yet confirmed as saved. While the shell listens, each change those owners make (tab_state.js) sends it one
// record of this document's proven profile, reading again only the room that changed, so nothing is asked of a page that
// may no longer draw when the restart comes. The shell gives it only to a successor whose generation serves that same
// profile, in that page's own sessionStorage before it starts: `adoptWindowHandover` takes it there once, before any room
// reads those keys, and the owners restore them as after a reload; a room's key that storage then refuses stays in that
// page's memory for its owner (tab_state.holdTabValue), so its words and quote reach the room's field all the same, though
// the shell retires the old view once the fresh one shows. Every room goes whole and no room costs another its words or its
// quote: the only bound is what a tab's own storage can keep for the record, and the shell, which asks that storage, keeps
// the old page's view where it cannot (STORE_BYTES there). Composed words that were sent or cleared since never come back
// (composer_draft.js: proved in this origin, or at another port by the old page's own proof as it last stood, which the
// record carries), a quote never comes without its words, nothing is sent (Send again is the owner's: DESIGN "Chat
// attachments"), a Panic line never goes, and what could not come is said. A page at another port takes copies, and nothing
// the old origin saved is erased for it: that it opened does not show that it took a room's newest words and keeps them (a
// write refused, words changed after the record, or not durable here before the room opens). Only a Send, a clear or an
// edit there ends a draft there, and the tab itself, back at that port with the later words of that very revision
// (composer_draft.js). A page there may so show again a text that was sent or changed here meanwhile: words in a
// field, which nothing sends. A Send taken before the move is not among them: it ended its draft there as the socket or its
// queue took the frame, and came along as the unconfirmed copy of that frame and id.
// The room on screen is one more key of the tab, so a reload of the tab itself (ws.js after an Update) opens it again too;
// that reload goes only once the tab holds what the page alone held for a room's key, a refused one included, as it then
// stands, or that ended: sent, cleared or confirmed (tab_state.reloadWhenSaved).
// Files staged without an upload exist only in the old page; their names come back as badges to attach again in their own
// room (composer.js). An unsaved change of an editor (Files, a Settings or Extensions form) never travels: the shell stops
// the input of a page it is about to replace and only then asks whether one is held (only that and the words of its one
// native sheet, tab_state.js), and the owner chooses there to stay or to take a fresh window without it. While no
// generation the shell owns is confirmed at this page's address, its writes are held, never sent there or elsewhere. A
// browser, Telegram or another shell has no such port: nothing runs.
import { documentScope } from './chat_preview.js';
import { carriedTabText, provenTabText } from './composer_draft.js';
import { tr } from './i18n.js';
import { LEFT, SHELL_PORT as PORT, holdTabValue, listenToTab, readTabKeys, serverAway, tabValue, unsavedKind } from './tab_state.js';
import { showToast } from './toast.js';

// Its word that the port joined this document (`left`: what could not come; `away`: whether this document's writes are
// held, launcher_webview_renewal._AWAY), and its question before it replaces this page (_UNSAVED).
const READY = 'ouro:window-tab', ASKED = 'ouro:window-unsaved';
// The words of the shell's one sheet, in this interface's language, by the kind of editor that holds the change; never
// what the change is (launcher_webview_renewal._SHEET keeps the English ones).
const SHEET_TEXT = {
    files: () => tr('window_handover.sheet_files', 'This window has an unsaved change in Files. Stay to save it here, or open a fresh window without it.'),
    settings: () => tr('window_handover.sheet_settings', 'This window has an unsaved change in Settings. Stay to save it here, or open a fresh window without it.'),
    extensions: () => tr('window_handover.sheet_extensions', 'This window has an unsaved change in Extensions. Stay to save it here, or open a fresh window without it.'),
};
const sheetWords = (kind) => ({ title: tr('window_handover.sheet_title', 'Ouroboros restarted'), text: (SHEET_TEXT[kind] || SHEET_TEXT.files)(),
    stay: tr('window_handover.sheet_stay', 'Stay and save'), fresh: tr('window_handover.sheet_fresh', 'Open a fresh window without it'),
    later: tr('window_handover.sheet_later', 'The app itself updates at its next start.') });
export const STAGED = 'ouro_window_handover';  // launcher_webview_renewal.STAGED: whose profile's record waits here, '' for none
export const SESSION_KEY = 'ouro_chat_session_id';  // the tab's id, which its kept sends name (chat_activity.js)
export const ROOM_KEY = 'ouro_window_room';  // `${ROOM_KEY}:${profile}`: the Project room this tab shows; none on Main
// The room-scoped keys of the tab's small state owners (chat_preview.roomStoreKey); nothing else is carried.
const TEXT = 'ouro_chat_text_v1', UNCONFIRMED = 'ouro_chat_unconfirmed';
const OWNERS = [TEXT, 'ouro_chat_draft_version', 'ouro_chat_reply', UNCONFIRMED];
const STAYS = 'ouro_chat_draft';  // composer_draft.js keeps a Panic line only there

const roomKeys = (names, scope) => new RegExp(`^(${names.join('|')}):${scope}((?::[1-9][0-9]{0,15})?)$`);
const projectRoom = (room) => (typeof room?.id === 'string' && room.id ? { id: room.id, name: String(room.name || '').slice(0, 300) } : null);
const parsed = (text) => { try { return JSON.parse(text); } catch { return null; } };

/** Before any room starts: the record staged for this very document, taken once, or after a reload of this tab its own
 * room, the tab holding all that page held (tab_state.reloadWhenSaved). Only a new tab of the record's own proven profile
 * reads a record, and takes only its owners' keys, each into this tab's storage or, where it refuses one, into this page
 * for that key's owner; any other record is removed unread and said to be lost. `{room, lost}`, or null: nothing staged,
 * no room kept and nothing said to be lost. */
export function adoptWindowHandover({ doc = globalThis.document, storage = () => globalThis.sessionStorage,
    local = () => globalThis.localStorage, origin = globalThis.location?.origin } = {}) {
    const scope = documentScope(doc);
    let store = null, raw = null, unanswered = false;
    try {
        store = storage();
        const whose = store.getItem(STAGED);
        // The page before did not answer or lost an unsaved change (the shell's word): it may not all be here.
        unanswered = store.getItem(LEFT) !== null;
        store.removeItem(LEFT);
        if (whose === null) {
            const room = scope ? projectRoom(parsed(store.getItem(`${ROOM_KEY}:${scope}`))) : null;
            return room || unanswered ? { room, lost: unanswered } : null;
        }
        store.removeItem(STAGED);
        if (scope && whose === scope && store.getItem(SESSION_KEY) === null) raw = store.getItem(`${STAGED}:${scope}`);
        store.removeItem(`${STAGED}:${whose}`);
    } catch { return null; }
    const record = parsed(raw);
    if (record?.v !== 1 || record.scope !== scope) return { room: null, lost: true };
    // From another port: only what the old page proved still unsent comes, as this tab's own words (composer_draft.js).
    const moved = typeof record.origin === 'string' && record.origin !== String(origin || '');
    const pattern = roomKeys(OWNERS, scope), ended = new Set(), kept = [];
    let lost = record.lost === true || unanswered;
    for (const [key, value] of (Array.isArray(record.rooms) ? record.rooms : []).flatMap(room => Object.entries(room || {}))) {
        const [, owner, suffix] = typeof value === 'string' ? pattern.exec(key) || [] : [];
        if (!owner) continue;
        const here = owner === TEXT ? carriedTabText(key, value, moved, local) : value;
        if (here !== null) kept.push([key, here, owner, suffix]);
        else {
            ended.add(suffix);
            lost ||= moved;
        }
    }
    const room = projectRoom(record.room);
    if (typeof record.session === 'string' && record.session) kept.push([SESSION_KEY, record.session]);
    if (room) kept.push([`${ROOM_KEY}:${scope}`, JSON.stringify(room)]);
    for (const [key, value, owner, suffix] of kept) {
        if (owner && owner !== UNCONFIRMED && ended.has(suffix)) continue;  // sent, cleared or replaced since: not resurrected
        try { store.setItem(key, value); } catch {
            // Refused: a room's own value stays in this page, which its owner reads as it opens (tab_state.js), so its
            // words come with their quote and files and its unsaved sends with their ids. The tab's own id or room is said.
            if (owner) holdTabValue(key, value);
            else lost = true;
        }
    }
    return { room, lost };
}

/** After the shell's first page: the Project room the tab showed opens again (Main is the default), and what could not
 * come is said once, kept until closed. Settles once that room opened or did not. */
export function reopenWindowHandover(taken, { openProject, notify = showToast } = {}) {
    if (taken?.lost) {
        notify(tr('window_handover.lost', 'Some unsent words or unsaved changes may not have come into this window. Check what you were writing or editing before the restart.'),
            'warn', { ttl: 0, haptic: false });
    }
    if (!taken?.room || typeof openProject !== 'function') return Promise.resolve();
    // As a choice in the sidebar would open it (`map`): the room, with no Back to a page the owner never left.
    return Promise.resolve().then(() => openProject(taken.room, { openOnly: true, map: true }))
        .catch(() => { /* a room gone since: Main stays */ });
}

/** While the shell listens: the room on screen kept in the tab (`room()`: {id, name} or null), and one record at each
 * change its owners name, in the microtask after it, so a Send's several changes are one record and the last one stands.
 * Without the port (a browser, Telegram, another shell, a first page the shell has not joined yet) or a proven profile
 * nothing is kept or heard; the disposer stops it. */
export function keepWindowHandover({ room = () => null, win = globalThis.window, doc = globalThis.document,
    storage = () => globalThis.sessionStorage, local = () => globalThis.localStorage, notify = showToast,
    origin = globalThis.location?.origin } = {}) {
    const port = () => win?.webkit?.messageHandlers?.[PORT];
    const scope = documentScope(doc), pattern = roomKeys([...OWNERS, STAYS], scope), roomKey = `${ROOM_KEY}:${scope}`;
    // The proof that a room's words are unsent (composer_draft.js), when another document of this origin ends it.
    const proof = new RegExp(`^${TEXT}:${scope}((?::[1-9][0-9]{0,15})?):live:`);
    const proofChanged = (event) => {  // a cleared store (`key` null) ends every proof
        const suffix = event?.key === null ? null : proof.exec(String(event?.key ?? ''))?.[1];
        const ended = suffix === null ? [...(rooms?.keys() || [])] : suffix === undefined ? [] : [suffix];
        for (const room of ended) changed(`${TEXT}:${scope}${room}`);
    };
    const changedRooms = new Set();  // suffixes of rooms to read again
    let rooms = null;  // room suffix -> its owners' keys as JSON ('' for none), and whether something of it cannot go
    let queued = false, said = '', shown = null;  // shown: the room key as last written ('' for none)
    function read(suffix, store) {
        const kept = {};
        for (const owner of OWNERS) {
            const key = `${owner}:${scope}${suffix}`, value = tabValue(key, store);
            if (typeof value === 'string') kept[key] = owner === TEXT ? provenTabText(key, value, local) : value;
        }
        const json = Object.keys(kept).length ? JSON.stringify(kept) : '';
        const stays = store.getItem(`${STAYS}:${scope}${suffix}`) !== null;
        if (json || stays) rooms.set(suffix, { json, stays });
        else rooms.delete(suffix);
    }
    function record(store, on) {
        const kept = [...rooms.values()];
        const head = JSON.stringify({ v: 1, scope, origin: String(origin || ''), session: store.getItem(SESSION_KEY), room: on,
            ...(kept.some(({ stays }) => stays) ? { lost: true } : {}) });
        return `${head.slice(0, -1)},"rooms":[${kept.map(({ json }) => json).filter(Boolean).join(',')}]}`;
    }
    function keepRoom(store, on) {
        const value = on ? JSON.stringify(on) : '';
        if (value === shown) return;
        if (value) store.setItem(roomKey, value);
        else store.removeItem(roomKey);
        shown = value;
    }
    function say() {
        queued = false;
        if (!rooms) return;
        try {
            const store = storage(), here = room(), on = here?.id ? projectRoom({ id: String(here.id), name: here.name }) : null;
            for (const suffix of changedRooms) read(suffix, store);
            changedRooms.clear();
            try { keepRoom(store, on); } catch { /* a full store: the record still names the room */ }
            const text = record(store, on);
            if (text === said) return;
            port().postMessage({ scope, record: text, unsent: rooms.size > 0 });
            said = text;
        } catch { /* the shell or the storage is gone: the next change says it again */ }
    }
    function changed(key) {
        const suffix = pattern.exec(key)?.[2];
        if (suffix !== undefined) changedRooms.add(suffix);
        if (queued) return;
        queued = true;
        Promise.resolve().then(say);
    }
    function begin() {
        if (rooms || !scope || !port()) return;
        rooms = new Map();
        readTabKeys().forEach(changed);
        try {  // once: what the owners kept in this tab before now; from here each names its own key
            const store = storage();
            for (let index = 0; index < store.length; index += 1) changed(store.key(index));
        } catch { /* storage unavailable: the owners name their keys as they change */ }
        listenToTab(changed);
        win?.addEventListener?.('storage', proofChanged);
        say();
    }
    function joined(event) {
        begin();
        const detail = event?.detail || {};
        if (detail.left) void reopenWindowHandover({ lost: true }, { notify });
        // No generation the shell owns is confirmed at this document's address (a restart under way, or it answers at
        // another port): no write goes until it says so again (tab_state.serverAway; the editors keep their words).
        if (typeof detail.away === 'boolean') serverAway(detail.away);
    }
    // The shell's question once this page takes no more input: whether an editor holds an unsaved change, and the sheet's
    // words. The record as it then stands goes first, on the same way as the answer.
    function asked(event) {
        say();
        const kind = unsavedKind();
        if (event?.detail) event.detail.answer = kind ? `unsaved\n${JSON.stringify(sheetWords(kind))}` : 'clear';
    }
    begin();
    win?.addEventListener?.(READY, joined);
    win?.addEventListener?.(ASKED, asked);
    return () => {
        if (rooms) listenToTab(null);
        win?.removeEventListener?.('storage', proofChanged);
        rooms = null;
        win?.removeEventListener?.(READY, joined);
        win?.removeEventListener?.(ASKED, asked);
    };
}
