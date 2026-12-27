// A room's own news (its history read failed, a return landed inexactly, its project list was restored) is the page's
// ordinary notice (toast.js), told only while the room is the one the person looks at: shown, and not covered by its own
// work list, consciousness sheet or search. chat.js adds the room's own visibility; chat_render_batch.js and
// room_archive.js decide when a notice is owed and withdraw it when the room is left or covered. A blocking surface over
// the page (a dialog, the setup wizard) is toast.js's: the page's notices wait behind it, their time held.
import { showToast } from './toast.js';
import { tr } from './i18n.js';

/** The notice itself, its tone the event's own: a failed read is a failure, anything else plain news. */
export const roomNotice = (text, kind) => showToast(text, kind === 'failed' ? 'danger' : 'info',
    { haptic: false, dismissLabel: tr('toast.dismiss', 'Dismiss notice') });

const mediaSharingNotices = new WeakMap();
let sheetRoom = null;  // the room the desktop's open Model sheet hangs in (one sheet in the window)

/** One current media acknowledgement in the room, shared by the composer and work cards. */
export function showMediaSharingSaved(anchor, notify = showToast) {
    const host = anchor.closest('#page-chat.active, .chat-instance-panel:not([hidden])');
    if (!host?.isConnected || host.closest('[inert], [data-leaving]')) return;
    mediaSharingNotices.set(host, notify('Media sharing updated.', 'ok', { host, replace: mediaSharingNotices.get(host) }));
    if (host === sheetRoom) setWaiting(host, true);
}

// Hidden, its time does not run; shown again, it starts afresh (toast.js).
function setWaiting(room, waits) {
    const notice = mediaSharingNotices.get(room);
    if (!notice) return;
    notice.hidden = waits;
    notice.rearm?.();
}

/** The desktop's Model sheet is not modal, so toast.js holds nothing behind it, yet it hangs where its room's
 *  acknowledgement stands: that one alone, shown already or still to come, waits until the returned call. */
export function holdMediaSharingNotice(anchor) {
    const room = anchor?.closest?.('#page-chat, .chat-instance-panel') || null;
    sheetRoom = room;
    setWaiting(room, true);
    return () => { sheetRoom = null; setWaiting(room, false); };
}

export function clearMediaSharingNotice(feed) {
    const room = feed.closest?.('#page-chat, .chat-instance-panel');
    mediaSharingNotices.get(room)?.dispose();
    mediaSharingNotices.delete(room);
}

/** Whether the room is covered: `host` carries the open work list's marker, `bar` the open consciousness sheet's or
 *  search's (Main's bar is its host). */
export const roomCovered = (host, bar) => () => Boolean(host?.matches?.('[data-rw-open], [data-cx-shade]')
    || ['data-cx-shade', 'data-find-open'].some((name) => bar?.hasAttribute?.(name)));

/** Calls `changed` whenever a cover comes or goes, or the page's own layers move (its body's classes and children). */
export function watchRoomCover(host, bar, changed) {
    if (typeof MutationObserver !== 'function') return null;
    const watch = new MutationObserver(changed);
    if (host) watch.observe(host, { attributes: true, attributeFilter: ['data-rw-open', 'data-cx-shade', 'data-find-open'] });
    if (bar && bar !== host) watch.observe(bar, { attributes: true, attributeFilter: ['data-cx-shade', 'data-find-open'] });
    if (globalThis.document?.body) watch.observe(document.body, { attributes: true, attributeFilter: ['class'], childList: true });
    return watch;
}
