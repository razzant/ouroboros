// A room's small state owners (its words, staged reply, draft version and files, unconfirmed sends) keep their own keys in
// this tab's sessionStorage and say here, at the write itself, which key changed; what a renewed window brought for such
// a key and the storage refused, this page keeps for that owner. The editors that keep unsaved changes in the page alone
// (Files, a Settings or Extensions form) say here how to read whether they hold one, and when one may have ended. Only a
// macOS window that can be renewed listens and asks (window_handover.js), and only there is the page's own reload for new
// code this module's (ws.js): it waits for such a change, and until the tab holds what this page alone holds; anywhere
// else nobody does and nothing is copied. A leaf: it imports nothing.
let listener = null, waiting = null, away = false;
const readers = new Map();
const editors = new Map();  // an editor's word on whether it holds an unsaved change -> its kind
const brought = new Map();  // key -> what a renewed window brought for it that this tab's sessionStorage refused

export const SHELL_PORT = 'ouroborosWindowTab';  // the macOS shell's port (launcher_webview_renewal.HANDLER)
// The shell's word to the next page that the one before did not answer or lost an unsaved change (`${STAGED}:left`,
// launcher_webview_renewal._STAGE, read by window_handover.js); this page's own reload leaves nothing behind.
export const LEFT = 'ouro_window_handover:left';

/** The one listener, called with the key that changed ('' for the room on screen). */
export function listenToTab(fn) { listener = fn; }

/** An owner wrote or removed its `key`, which ends what a renewed window brought for it, or the room on screen changed
 * (no key); a reload that waits for this page's own copies looks again once that change is done (a Send's several steps
 * are one change), never in the middle of it. */
export function tabChanged(key = '') {
    brought.delete(key);
    listener?.(key);
    queueMicrotask(settle);
}

/** A renewed macOS window brought `value` for `key` and this tab's sessionStorage refused it (window_handover.js): this
 * page keeps it as the storage would have, for the key's owner as it opens (`broughtTabValue`), for the next renewal and
 * for this page's own reload (`reloadWhenSaved`), until that owner writes or removes the key. */
export function holdTabValue(key, value) { brought.set(key, value); }
export const broughtTabValue = (key) => brought.get(key) ?? null;

/** `read()` answers what `key` carries where sessionStorage cannot say it whole (the names of files only this page holds):
 * a string, or null for nothing. The disposer ends that: what the key itself keeps is then all it carries. */
export function readTabKey(key, read) {
    readers.set(key, read);
    return () => {
        if (readers.get(key) !== read) return;
        readers.delete(key);
        tabChanged(key);
    };
}

/** The keys answered by a reader or held for their owner, and a key's present value. */
export const readTabKeys = () => [...new Set([...readers.keys(), ...brought.keys()])];
export const tabValue = (key, storage) => (readers.has(key) ? readers.get(key)() : storage.getItem(key) ?? broughtTabValue(key));

/** An editor's own word on whether it holds a change not yet saved (its existing marker), and its `kind` ('files',
 * 'settings', 'extensions'); the disposer ends it. Only that it holds one, and of which kind, is ever read, never what. */
export function readUnsaved(holds, kind = 'files') {
    editors.set(holds, kind);
    return () => { editors.delete(holds); };
}

/** The kind of the first editor of this page that holds a change not yet saved, '' for none. */
export function unsavedKind() {
    for (const [holds, kind] of editors) {
        try { if (holds() === true) return kind; } catch { /* an editor that cannot say holds nothing here */ }
    }
    return '';
}
export const unsavedEdits = () => unsavedKind() !== '';

/** In a macOS window that can be renewed, the page's own `reload` for new code of the same installation (ws.js) is this
 * module's (true): it waits while an editor holds an unsaved change, and before it goes, each value this page alone holds
 * for a room's key (`readTabKeys`) is written under that key into the tab's own `storage`, which alone outlasts the
 * document, so the next one's owners open it as after any reload. While the storage refuses one, this document is its
 * only holder and stays: each owner's change tries again, and the reload goes, once, when the tab takes it or it ends
 * (sent, cleared, removed or confirmed). A browser keeps its own leave question. */
export function reloadWhenSaved(reload, win = globalThis.window, storage = () => globalThis.sessionStorage) {
    if (!win?.webkit?.messageHandlers?.[SHELL_PORT]) return false;
    waiting = { reload, storage };
    settle();
    return true;
}

/** True once each value this page alone holds is under its key in the tab's storage, as it stands now: an edit, clear or
 * Send since a renewal brought it is what goes, and a row the storage still keeps from before never stands for it. */
function keptForReload(storage) {
    try {
        const store = storage();
        let whole = true;
        for (const key of readTabKeys()) {
            const value = tabValue(key, store);
            if (typeof value !== 'string' || store.getItem(key) === value) continue;
            try { store.setItem(key, value); } catch { whole = false; }
        }
        return whole;
    } catch { return false; }
}

function settle() {
    if (!waiting || unsavedEdits() || !keptForReload(waiting.storage)) return;
    const { reload } = waiting;
    waiting = null;
    reload();
}

/** The macOS shell's word (window_handover.js): no generation it owns is confirmed at this document's address (a restart
 * under way, or it answers at another port), or (false) one is again. While it is away, the page's one gateway
 * (api_client.apiFetch) sends no write: none goes to an address the shell does not confirm as this installation's, nor
 * is any redirected to another origin; reads still go, and nothing is copied. */
export function serverAway(moved) { away = moved === true; }
export const writesHeld = () => away;

/** An editor's change may have ended: confirmed as saved by the server, or discarded by the owner. A reload that waited
 * for it goes once no editor holds one (`reloadWhenSaved`). */
export function editsChanged() { settle(); }
