// The cold selector names the last ordinary write. Displacement drops its old body, not the
// word-free proof that a tab's revision is still unsent. Send/clear remove that exact proof and
// body, never the selector. Displaced unsent drafts of closed tabs can leave a proof without words.
// Open fields are independent; tab-only text is not reconciled across windows or storage failures.
import { isPanicFrame } from './panic.js';
import { broughtTabValue, readTabKey, tabChanged } from './tab_state.js';

const tabOnly = text => isPanicFrame({ type: 'chat', content: text });
const read = (storage, key) => { try { return storage().getItem(key); } catch { return undefined; } };
const remove = (storage, key) => { try { storage().removeItem(key); } catch {} };
const write = (storage, key, value) => {
    try { storage().setItem(key, value); return true; } catch { return false; }
};
const nonce = () => globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`;

/** The tab record `value` of `head` as the window it goes from proves it at this moment (window_handover.js reads it
 * at each change of the record or of its proof): an exact revision this origin still keeps as unsent goes marked
 * `unsent`; anything else goes as it is. */
export function provenTabText(head, value, local = () => globalThis.localStorage) {
    try {
        const tab = JSON.parse(value);
        if (typeof tab?.id === 'string' && typeof tab.text === 'string' && read(local, `${head}:live:${tab.id}`) === '1') {
            return JSON.stringify({ id: tab.id, text: tab.text, from: tab.from, unsent: true });
        }
    } catch { /* not a record: it goes as it is and proves nothing */ }
    return value;
}

/** What a tab record carried into a renewed window (`head` is its key) is here, or null where it does not stand. In the
 * same origin (not `moved`): itself while its revision is still proven unsent here, a tab-only text (no proof) as it is.
 * From another origin: the words its window proved unsent last, `carried`, which `restore` publishes here as an ordinary
 * draft (so they outlive Quit as any). They are a copy: that origin keeps its own, whose revision is `from`; and other
 * words this one keeps for the room give way only where they are the very revision the carried ones once were here
 * (`was`). A revision sent, cleared or replaced since, or one never proven, brings nothing back. */
export function carriedTabText(head, value, moved, local = () => globalThis.localStorage) {
    try {
        const tab = JSON.parse(value);
        if (typeof tab?.text !== 'string') return null;
        if (tab.id === null) return value;
        if (typeof tab.id !== 'string') return null;
        if (moved) {
            return tab.unsent === true && tab.text && !tabOnly(tab.text)
                ? JSON.stringify({ id: null, text: tab.text, carried: true, from: tab.id, was: tab.from }) : null;
        }
        return read(local, `${head}:live:${tab.id}`) === '1' ? value : null;
    } catch { return null; }
}

export function createSavedDraft({ storeKey, durable,
    local = () => globalThis.localStorage, session = () => globalThis.sessionStorage }) {
    const legacy = storeKey('ouro_chat_draft');
    const head = storeKey('ouro_chat_text_v1');
    const body = id => `${head}:edit:${id}`;
    const live = id => `${head}:live:${id}`;
    let revision = null;
    let ownRevision = false;
    let from;  // the revision this tab's words were in the origin they came from
    let unkept = null, stopReading = null;  // the record sessionStorage refused: a renewed window takes it from this page

    function tabRecord() {
        try { return JSON.parse(unkept ?? read(session, head)); } catch { return null; }
    }

    // The tab's record of its words (null: none). True when sessionStorage has it as it is now; one it refused is read
    // from this page until it does, or the room closes.
    function keepRecord(value) {
        const kept = value !== null && write(session, head, value);
        if (value === null) remove(session, head);
        unkept = kept ? null : value;
        if (unkept !== null) stopReading ||= readTabKey(head, () => unkept);
        else { stopReading?.(); stopReading = null; }
        return kept;
    }

    function release(id) {
        if (id) {
            remove(local, live(id));
            remove(local, body(id));
            if (tabRecord()?.id === id) keepRecord(null);
        }
        if (revision === id) {
            revision = null;
            ownRevision = false;
        }
    }

    function clearTab(expected) {
        if (expected !== undefined && read(session, legacy) !== expected) return;
        remove(session, legacy);
        keepRecord(null);
    }

    function restore({ ordinary = true } = {}) {
        const oldText = read(session, legacy) ?? null;
        if (!durable || (oldText && tabOnly(oldText))) return oldText;
        const selected = read(local, head);
        const cold = selected && read(local, body(selected));
        if (oldText) {
            // The original buffer remains if publication fails. An unreadable store is not empty.
            if (ordinary && cold === null) publish(oldText);
            return oldText;
        }
        // A record a renewed window brought that this tab's storage refused (tab_state.js) is this tab's own from here:
        // written again, or read from this page as any record the storage refuses.
        const brought = broughtTabValue(head);
        if (brought !== null && unkept === null && read(session, head) == null) keepRecord(brought);
        const tab = tabRecord();
        if (typeof tab?.text === 'string' && tab.text && !tabOnly(tab.text)) {
            from = tab.from;
            if (tab.id === null) {
                // Carried from another origin (window_handover.js), where it was already the durable draft, reply or
                // files beside it or not: here it is that ordinary draft from now on, unless this origin keeps words the tab
                // never took. Opening the room erases none of those: the carried ones are this tab's until they are edited.
                if (tab.carried === true && (cold === null || cold === tab.text || selected === tab.was)) publish(tab.text);
                return tab.text;
            }
            if (typeof tab.id === 'string') {
                const liveState = read(local, live(tab.id));
                if (liveState === '1') {
                    revision = tab.id;
                    ownRevision = true;
                    return tab.text;
                }
                if (liveState === null) remove(session, head);
            }
        }
        if (ordinary && cold && read(local, live(selected)) === '1' && !tabOnly(cold)) {
            revision = selected;
            ownRevision = false;
            return cold;
        }
        return null;
    }

    function keepInTab(text) {
        revision = null;
        ownRevision = false;
        if (keepRecord(JSON.stringify({ id: null, text }))) remove(session, legacy);
    }

    function fork(text) {
        // A real quote/file change on borrowed words is a separate tab composition, not a cold write.
        if (revision && !ownRevision && text && !tabOnly(text)) keepInTab(text);
    }

    function save(text) {
        if (!text) {
            release(revision);
            clearTab();
            return;
        }
        if (!durable || tabOnly(text)) {
            if (write(session, legacy, text)) {
                // A tab-only replacement can supersede this tab's edit, not the cold draft it read.
                if (ownRevision) release(revision);
                revision = null;
                keepRecord(null);
            }
            return;
        }
        if (!publish(text)) keepInTab(text);
    }

    function publish(text) {
        const previous = read(local, head), id = nonce();
        if (!write(local, body(id), text)) return false;
        if (!write(local, live(id), '1') || !write(local, head, id)) {
            remove(local, body(id));
            remove(local, live(id));
            return false;
        }
        // Replace this tab's own edit. Another tab's exact revision has merely been displaced.
        if (ownRevision) release(revision);
        if (previous) remove(local, body(previous));
        revision = id;
        ownRevision = true;
        remove(session, legacy);
        if (!keepRecord(JSON.stringify({ id, text, from }))) remove(session, head);  // no older words stand for these
        return true;
    }

    // Each call that may change the tab's record says so once it is done (tab_state.js).
    const told = change => (...args) => { try { return change(...args); } finally { tabChanged(head); } };
    return { restore: told(restore), save: told(save), fork: told(fork), clearTab: told(clearTab), release: told(release),
        revision: () => revision, dispose() { unkept = null; stopReading?.(); stopReading = null; } };
}
