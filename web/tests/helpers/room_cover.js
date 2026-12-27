// A room as its own modules find it (`closest('.page, .chat-instance-panel')` from the feed or the composer), and what they
// hear at that root when something comes over the room or leaves it, said by its owner (room_retire.js `cover`). Over
// dom_double.js.
import { createRoomRetirement } from '../../modules/room_retire.js';
import { domDouble } from '../dom_double.js';

/** Main's root (`page`) or a Project's (`chat-instance-panel`) with its feed, for a module that takes only the feed. */
export function roomWithFeed(root = 'page active', { el } = domDouble()) {
    const feed = el('div', { className: 'chat-messages' });
    return { feed, room: el('div', { className: root }, feed) };
}

const { cover } = createRoomRetirement({ instances: new Map() });
export const coverRoom = (room, covered = true) => cover({ page: room }, covered);
