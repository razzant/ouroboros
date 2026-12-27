// The row menu of one chat feed (docs/DESIGN.md "Replies"): what a bubble, a work card, or an addressed timeline line
// offers, reached without hover — a right-click, Shift+F10 or the ContextMenu key on the focused row, a long press (no movement)
// on touch. Its items are the row's own doors, never second ones: Reply, Copy, Open project (when the row has
// one) and, on a work card, Resume / Pause / Stop… exactly when the card itself offers them (Pause is the item of
// the card's Stop… menu, offered by the same rule). A work card's Reply lives only here (owner 17.10, Q9 B): the
// card's action row holds commands over the work; a bubble then lists the registered message actions its control
// row shows (message_actions.js), in words. A timeline line without a row address or pending save is no row to quote: pressed,
// it opens its nearest card's menu without that card's Reply (the card's title is not the line), and its swipe
// does nothing. Esc and an outside press close it; keyboard focus enters the
// menu and returns to the row. A right-click on a link, a field or selected words keeps the browser's own menu,
// so selected text stays copyable. On touch the row answers the press (owner 19.10, 4A): it sinks a little while the
// finger holds, and when the menu opens it lifts over the dimmed feed, with a haptic (haptics.js), until the menu
// closes (style.css: an addressed line inside a card takes a colour step instead, since the card clips a lift);
// and a row that offers Reply can be swiped left to reply (chat_row_swipe.js), with the same Reply. A question card
// shown before its row was known (`addressRow`) opens its menu at once with its other doors and a Reply held inactive
// in its place; when the read settles, the same menu shows the named row's actions or drops Reply (open).
import { SHELL_ICONS } from './page_icons.js';
import { createRowSwipe } from './chat_row_swipe.js';
import { createGestureTail } from './gesture_tail.js';
import { haptic } from './haptics.js';
import { tr } from './i18n.js';
import { isStackLayout, onLayoutChange } from './layout.js';
import { bindMenu, popupScrollBody } from './ui_interactions.js';
import { ACTION_PAUSE, ACTION_RESUME, pauseTaskAction } from './task_control_menu.js';
import { copyTextWithToast } from './ui_helpers.js';
import { fullText } from './text_fit.js';
import { replyTileText } from './chat_reply.js';
import { getMessageActions, messageRow, presentAction, runMessageAction } from './message_actions.js';
import { cardControlGuard } from './work_status.js';

const LONG_PRESS_MS = 450;
const HOLD_MS = 150;  // a still finger this long starts the sink, so a tap or a scroll never shows it
const RELEASE_MS = 260;  // the lift's way back (style.css), after which the row is at rest
const MOVE_TOLERANCE_PX = 10;
// A photo or file of a delivered group is a row of its own (chat_media.js): its menu, long press, keys and swipe quote
// that tile, while its group's bubble answers the press as the row's face. The group's own frame is no row to quote.
const REPLY_TILE = '[data-reply-tile]';
const TILE = `.chat-bubble.is-multiple ${REPLY_TILE}`;
const GROUP = '.chat-bubble.is-multiple[data-media-group]';
const ROW = `.chat-bubble, .chat-live-card[data-task-id], .chat-live-line, [data-work-reply-row], ${TILE}`;
const BARE_LINE = '.chat-live-line:not([data-work-reply-row])';  // a timeline line the host gave no row address
// A member on a root's map (task_map.js), the way back from it (on the map or its card's `‹`) and its team's list are no row: no gesture there is about the
// root's card, a press only picks or goes back; nor is a lead's Team door, which lists that member's team. The root's own
// token, its own team's door and the map's empty place at home stay that card's; away from home (a member read, a list
// open) the whole map is the reader's way. A map belongs to the root it is for: an earlier Continue episode's map rides
// in its successor's card (task_episodes.js) and is none of that card's rows.
const MAP_PICK = '.task-map:not([data-kind="root"]), .task-map [data-kind]:not([data-kind="root"]), [data-team]:not([data-kind="root"]), [data-back]';
const mapOtherThan = (node, row) => {
    const owner = node.closest('.task-map')?.dataset.mapFor;
    return Boolean(owner) && owner !== row.dataset.taskId;
};
const NATIVE = 'a[href], input, textarea, select, [contenteditable="true"], video, audio';

const shown = (node) => Boolean(node?.isConnected && !node.hidden && !node.disabled);

/**
 * `feed` is the chat's transcript, `replies` its reply controller (chat_reply.js), `cardOf(taskId)` its root card
 * record, `readControls(record)` its current offer (the same facts as its Stop… menu and Resume button),
 * `afterAction()` the re-read once an action settled, `actions` the message-action registry (the page's own when
 * omitted), `addressRow(row)` the read that may name a row its address (chat_decision.addressRow: a promise of
 * whether the row still holds what was read, or null when there is nothing to read), `checkPending(row)` asks for
 * the pressed row's save, `afterRelease()` hears the end of a hold, `flowTop(node)` where a node
 * lies in the feed's view, untransformed (the reading owner's measure; without it a scroll ends a waiting press).
 * `anchor` exposes the mounted menu's exact opener to the feed's reading owner.
 */
export function createChatRowMenu({ feed, replies, cardOf, readControls, afterAction = () => {},
    actions = getMessageActions(), addressRow = () => null, checkPending = () => {}, afterRelease, flowTop = null }) {
    const doc = feed.ownerDocument;
    const win = doc.defaultView || globalThis.window;
    let current = null;  // { menu, binding, row }
    let press = null;  // a touch that may become (or became) a long press
    const tail = createGestureTail(doc, { mousedown: true });  // the lift must not take focus or activate an item
    let rightPress = null;  // what was selected when a right button went down, before its own default selected a word
    // A Reply item closes the menu before it reads its target. Reconcile any held twins only after that action.
    const released = () => { if (afterRelease) queueMicrotask(afterRelease); };

    const selectedIn = (row) => {
        const selection = doc.getSelection?.();
        return Boolean(selection && !selection.isCollapsed && row.contains(selection.anchorNode));
    };

    const rowOf = (node) => {
        const row = node?.closest?.(ROW);
        return row && feed.contains(row) && !node.closest(MAP_PICK) && !mapOtherThan(node, row) ? row : null;
    };

    const recordOf = (row) => row.matches('.chat-live-card') ? cardOf(row.dataset.taskId || '') : null;
    // An unregistered card does not borrow another row's Reply.
    const replyRef = (row, record = recordOf(row)) => row.matches('.chat-live-card')
        ? record && replies.cardRef(record) : replies.bubbleRef(row);
    // A lone delivery's bubble may become a group while its menu is open. Only the tile keeps that row.
    const replyRowOf = (row) => row.matches('.chat-bubble:not(.is-multiple)')
        ? row.querySelector(`:scope > .message ${REPLY_TILE}`) || row : row;
    // What a press on `row` is about: the row itself, or for a line with no address (tool evidence, a lifecycle note, the
    // files line) the card it stands in, the nearest one, so a child's line is never its root's. That card offers its
    // own doors, never its Reply: nothing quotes that line.
    const subjectOf = (row) => {
        const card = row?.matches?.(BARE_LINE) ? row.closest('.chat-live-card[data-task-id]') : null;
        return card && feed.contains(card) ? card : row;
    };
    // The element that shows a press on `row`: its group's bubble for a tile, else the row (or its card for a bare line).
    const faceOf = (row) => (row?.matches?.(TILE) ? row.closest('.chat-bubble') : subjectOf(row));
    const selectHost = (row) => (row?.matches?.(REPLY_TILE) ? row.closest('.chat-bubble') : row);
    const pendingReply = (row, source) => subjectOf(row) === row && Boolean(source.dataset.pendingRow) && !row.matches(GROUP);
    // The web echo already owns a client message ID; only adopt (chat_reply.js) can name its saved row.
    const unsavedEcho = (row, source) => row === source && row.matches('.chat-bubble.user') && Boolean(row.dataset.clientMessageId)
        && !row.dataset.rowAddress && !row.dataset.historyId && !row.dataset.originProjected;
    const echoReply = (row, source) => unsavedEcho(row, source)
        && row.querySelector(':scope > [data-pending-code]')?.dataset.pendingCode !== 'chat.pending.not_delivered'
        && !row.querySelector(':scope > [data-ingress-unconfirmed]');

    function actionRow(row) {
        if (!row.matches(REPLY_TILE)) return row.matches('.chat-bubble') && !row.matches(GROUP) ? messageRow(row) : null;
        const ref = replies.bubbleRef(row);
        if (!ref) return null;
        const { caption: content, text } = replyTileText(row);
        // Use the Reply's identity, but the entire caption; the tile is not the group's Share source or card.
        return { address: ref.address, role: ref.role, taskId: ref.task_id, text, content,
            answerWords: '', card: null, holdTransient: null };
    }

    function bubbleItems(row, source, point, touch, touchOrigin) {
        const items = [];
        // Ask the row’s Copy at activation: a spoken line can change its words while this menu stays open.
        const copy = () => row.querySelector(':scope > .chat-message-copy, :scope > .chat-message-actions > .chat-message-copy');
        if (copy()) items.push(['copy', tr('code.copy', 'Copy'), () => copy()?.click(), true]);
        // The tile keeps the selected words; the current wrapper only draws selecting (style.css).
        if (touch && replies.canSelect?.(source, touchOrigin)) items.push(['select-text', tr('chat.reply.select_text', 'Select text'),
            () => { tail.disarm(); replies.selectText(source, point, selectHost(source)); }]);
        // This is the row captured by the gesture. Its wrapper may start describing an entire album.
        const viewNow = () => feed.contains(row) && row.contains(source) ? actionRow(source) : null;
        const view = viewNow();
        for (const action of view ? actions.actionsFor(view) : []) {
            items.push([action.key, presentAction(action, view).label, () => {
                const now = viewNow();
                const offered = now && actions.actionsFor(now).find(({ key }) => key === action.key);
                if (offered) runMessageAction(offered, now, { anchor: source });
            }, true]);
        }
        return items;
    }

    function cardItems(record) {
        const items = [];
        const words = [record.titleEl?.textContent, fullText(record.activityEl)].map((text) => String(text || '').trim());
        if (words.some(Boolean)) items.push(['copy', tr('code.copy', 'Copy'),
            () => copyTextWithToast(words.filter(Boolean).join('\n')), true]);
        const { turnProjectBtn: convert, resumeRunBtn: resume, cancelRunBtn: stop } = record;
        const targetNow = cardControlGuard(record, readControls);
        // Beside a subagent map the door is its glyph alone, named by its words (work_portal.js paintConvertDoor).
        const convertWords = convert && (convert.textContent.trim() || convert.getAttribute('aria-label') || '');
        if (shown(convert)) items.push(['turn-into-project', convertWords, () => convert.click(), true,
            () => shown(convert)]);
        if (shown(resume)) items.push(['resume', tr('task.control.resume', 'Resume'), () => resume.click(), true,
            () => shown(resume) && targetNow(ACTION_RESUME)]);
        if (shown(stop)) {
            const pause = targetNow(ACTION_PAUSE);
            if (pause) {
                items.push(['pause', tr('task.control.pause', 'Pause'),
                    () => pauseTaskAction(pause).finally(afterAction), true, () => shown(stop) && targetNow(ACTION_PAUSE)]);
            }
            items.push(['stop', stop.textContent, () => stop.click(), false, () => shown(stop)]);
        }
        return items;
    }

    function itemsFor(target, source, point, touch, { refNow = () => replyRef(source), reserveReply = false, touchOrigin } = {}) {
        const row = subjectOf(target);
        const record = recordOf(row);
        const items = record ? cardItems(record) : bubbleItems(row, source, point, touch, touchOrigin);
        // Words and addresses can change under the open menu. Reply reads its original subject again at activation.
        if (row === target && (reserveReply || refNow())) items.unshift(['reply', tr('chat.reply.reply', 'Reply'), () => {
            const ref = refNow();
            if (ref) replies.start(ref);
        }]);
        // The row's own Project reference (a portal's footer, the reference under an answer or a receipt), where Reply
        // and Copy end: a card pressed through a line has no Reply, so it follows Copy.
        const reference = [...row.querySelectorAll('[data-intent="open-project"]')]
            .find((node) => shown(node) && rowOf(node) === row && !node.closest('.chat-live-card.subagent'));
        if (reference) items.splice(Math.min(items.length, row === target ? 2 : 1), 0,
            ['project', tr('chat.row.open_project', 'Open project'), () => reference.click()]);
        return items;
    }

    function close(options) {
        current?.binding.close(options);
    }

    // The row's answer to a touch press: `hold` while the finger rests, `lift` while its menu is open, `release` on
    // the way back.
    const pressOf = (row) => row?.dataset?.rowPress || '';
    const releases = new Map();  // row → the timer that puts it back at rest
    function setPress(row, phase) {
        if (!row?.dataset) return;
        clearTimeout(releases.get(row));
        releases.delete(row);
        if (phase) { row.dataset.rowPress = phase; return; }
        if (pressOf(row) !== 'lift') { delete row.dataset.rowPress; return; }
        row.dataset.rowPress = 'release';
        releases.set(row, setTimeout(() => {
            releases.delete(row);
            if (pressOf(row) === 'release') delete row.dataset.rowPress;
        }, RELEASE_MS));
    }

    /** Open the menu of the pressed `target`, at a pointer `point` or under the focused `anchor`. False when it offers
     * nothing. `lift`: a long press opened it, so what the menu is about lifts while it is open (the card, for a line
     * with no address of its own). A bubble that offers no quote yet, no address or no question text (`addressRow` returns its read) opens at once
     * with its other doors and an inactive Reply in the place Reply takes; the one read then enables that Reply, or
     * removes it when the read named no row, failed or found the bubble holding another question, never a guessed
     * row. A row awaiting its save (a pending name or web echo) holds that inactive Reply until `refresh` finds it saved.
     * An open echo menu keeps the slot even if the send becomes uncertain, without marking it busy. A menu already
     * closed stays closed, focus stays where the person left it, and a menu left with no item closes. */
    function open(target, { point, anchor = target, lift = false } = {}) {
        close();
        if (!feed.contains(target)) return false;
        const row = subjectOf(target);
        const quoteRow = replyRowOf(target);
        // Bare-line card actions never acquire that card's Reply. For a single delivery that becomes an album,
        // resolve the same tile, not whichever tile subsequently owns the group's frame.
        const refNow = () => row === target && feed.contains(target) && target.contains(quoteRow) ? replyRef(quoteRow) : null;
        if (point && anchor === row && quoteRow !== row) anchor = quoteRow;
        const touch = lift || doc.documentElement?.dataset.pointer === 'coarse';
        const touchOrigin = touch && (press?.target === quoteRow ? press.place : point && doc.elementFromPoint?.(point.x, point.y));
        const unsaved = unsavedEcho(target, quoteRow);
        const echo = unsaved && echoReply(target, quoteRow);
        const reading = !unsaved && row === target && quoteRow === row && row.matches('.chat-bubble') && !refNow() ? addressRow(row) : null;
        // A row whose save the host has not confirmed yet (its pending name, chat_media.js confirmRow) holds Reply's place
        // until the save names it (`refresh`); it never quotes another row meanwhile.
        const pending = pendingReply(target, quoteRow) && !refNow();
        let readingAddress = Boolean(reading);
        const awaiting = Boolean(reading || pending || echo);
        const items = itemsFor(target, quoteRow, point, touch, { refNow, reserveReply: awaiting, touchOrigin });
        if (!items.length) return false;
        // A question still without its text is redrawn by that read: keyboard focus then returns to its bubble.
        if (reading && anchor !== target && row.querySelector('[data-text-unread]')?.contains(anchor)) anchor = row;
        // Focus returns to the row: a bubble or card that is not itself focusable takes focus like a quote's target.
        if ((anchor === target || anchor === quoteRow) && anchor.tabIndex < 0 && !anchor.hasAttribute('tabindex')) anchor.tabIndex = -1;
        const menu = doc.createElement('div');
        menu.className = 'ui-popup chat-row-menu';
        menu.setAttribute('role', 'menu');
        menu.setAttribute('aria-label', row.matches('.chat-live-card') ? tr('chat.row.work_actions', 'Work actions')
            : tr('chat.row.message_actions', 'Message actions'));
        const makeItem = ([kind, label, run, keepFocus, canRun], pending = false) => {
            const item = doc.createElement('button');
            item.type = 'button';
            item.setAttribute('role', 'menuitem');
            item.dataset.rowAction = kind;
            item.textContent = label;
            if (pending) { item.disabled = true; item.setAttribute('aria-busy', 'true'); }
            item.addEventListener('click', (event) => {
                event.stopPropagation();
                if (kind === 'reply' && !refNow()) { mend(); return; }
                // An item that moves focus on its own (Reply to the composer, Stop… into its menu) is not given it back.
                const available = !canRun || canRun();
                close({ restoreFocus: !available || Boolean(keepFocus), reason: 'action' });
                if (available) run();
                else if (!anchor.isConnected && row.isConnected) {
                    if (!row.hasAttribute('tabindex')) row.tabIndex = -1;
                    row.focus({ preventScroll: true });
                }
            });
            return item;
        };
        const held = awaiting ? makeItem(items.shift(), true) : null;
        if (held) menu.append(held);
        for (const item of items) menu.append(makeItem(item));
        doc.body.append(menu);
        // A new finger on an item is a deliberate press, even just after the long press lifted.
        menu.addEventListener('pointerdown', () => tail.disarm());
        const face = faceOf(target);
        // A tile's menu is that tile's, as well as its group's press (chat_media.js keeps the copy a menu is open on).
        const marked = [face, quoteRow !== face && quoteRow.matches(REPLY_TILE) ? quoteRow : null].filter((node) => node?.dataset);
        for (const node of marked) node.dataset.rowMenuOpen = '1';
        if (lift) { setPress(face, 'lift'); haptic('press'); }
        let echoWatch;
        const binding = bindMenu(menu, { anchor, point, onClose: () => {
            echoWatch?.disconnect();
            menu.remove();
            for (const node of marked) delete node.dataset.rowMenuOpen;
            if (lift) setPress(face, '');
            if (current?.menu === menu) current = null;
            released();
        } });
        const focusMenu = () => {
            if (point) {
                menu.dataset.pointerFocus = '';
                menu.addEventListener('keydown', () => { delete menu.dataset.pointerFocus; }, { once: true });
            }
            menu.tabIndex = -1;
            menu.focus({ preventScroll: true });
        };
        // The row changed under its open menu: what it offers now joins the menu
        // where a fresh one shows it, though never above the first item (the one under the pointer or focused at the
        // opening), and every item already shown stays the same node. A row that left the feed takes its menu with it.
        const mend = () => {
            if (current?.menu !== menu) return;
            if (!feed.contains(target) || !row.contains(quoteRow)) { binding.close({ restoreFocus: true, reason: 'unavailable' }); return; }
            const body = popupScrollBody(menu);
            const drawn = new Map(Array.from(body.children, (item) => [item.dataset.rowAction, item]));
            const reply = drawn.get('reply'), ready = Boolean(refNow());
            const lostFocus = !ready && reply && doc.activeElement === reply;
            const stillWaiting = !ready && (readingAddress || pendingReply(target, quoteRow) || echoReply(target, quoteRow));
            // Keep the echo's held slot: removing it can shift Copy and a reconnect can still confirm this row.
            if (reply) {
                reply.disabled = !ready;
                if (stillWaiting) reply.setAttribute('aria-busy', 'true');
                else reply.removeAttribute('aria-busy');
            }
            for (const [index, item] of itemsFor(target, quoteRow, point, touch, { refNow, touchOrigin }).entries()) {
                // A save enables the held Reply without reflow. New secondary actions in a pointer menu can push a
                // clamped Copy away from the pointer even when its node and focus stay. Show them on the next opening.
                const existing = drawn.get(item[0]);
                if (existing) {
                    if (existing.textContent !== item[1]) existing.textContent = item[1];
                } else if (!(drawn.has('copy') && (echo || (point && pending)))) {
                    body.insertBefore(makeItem(item), body.children[Math.max(index, 1)] || null);
                }
            }
            if (!body.children.length) { binding.close({ restoreFocus: true, reason: 'unavailable' }); return; }
            binding.reposition();
            if (lostFocus || doc.activeElement === menu) {
                const next = body.querySelector('[role="menuitem"]:not(:disabled)');
                if (next) next.focus({ preventScroll: true });
                else if (lostFocus) focusMenu();
            }
        };
        current = { menu, binding, row: row === target ? quoteRow : target, anchor, mend };
        // The socket can drop or refuse the pressed echo while this menu is open. Hear only that echo's note;
        // a saved address is handled by onAdopt, and an ordinary menu needs no observer.
        if (echo && win?.MutationObserver) {
            echoWatch = new win.MutationObserver(() => {
                if (echoReply(target, quoteRow)) return;
                echoWatch.disconnect();
                if (!refNow()) mend();
            });
            echoWatch.observe(target, { subtree: true, childList: true, attributeFilter: ['data-pending-code', 'data-ingress-unconfirmed', 'data-row-address'] });
        }
        // If there is no usable item yet, Escape and Tab must still reach this menu. A later read or save may move
        // focus from the menu itself to Reply, never back from a field the person has since moved to.
        if (held && !items.length) focusMenu();
        if (reading) {
            Promise.resolve(reading).then((same) => same !== false && feed.contains(row) && Boolean(replyRef(row)),
                () => false).then((named) => {
                if (current?.menu !== menu) return;
                readingAddress = false;
                // A save confirmed meanwhile already gave the held Reply its row (`refresh`).
                if (named || !held.disabled || pendingReply(target, quoteRow)) {
                    // Use the same order and callbacks as a fresh menu; leave its original, possibly focused buttons in place.
                    mend();
                } else if (items.length) {
                    held.remove();
                    binding.reposition();
                } else binding.close({ restoreFocus: true, reason: 'unavailable' });
            });
        }
        if (pending) checkPending(quoteRow);
        return true;
    }

    function onContextMenu(event) {
        const row = rowOf(event.target);
        if (!row) return;
        // A long press already answered (Android also fires contextmenu for it).
        if (press?.fired || tail.armed || current?.row === replyRowOf(row)) { event.preventDefault(); return; }
        // Words the owner selected keep the browser's menu (Copy them). A right button on macOS selects the word under
        // it before this event; that selection is the gesture's own, not the owner's, and goes with the row menu.
        const owned = rightPress?.row === row ? rightPress.selected : selectedIn(row);
        rightPress = null;
        if (event.target.closest(NATIVE) || owned || (selectHost(row).dataset.selectText && event.target.closest('.message, [data-reply-caption]'))) return;
        // Android may fire it before the long press's time: it answers that touch and lifts the row as the press
        // would, so the touch's timer opens nothing more and the lifting finger's click is swallowed (onPointerEnd).
        const touch = press && !press.fired && rowOf(press.target) === row ? press : null;
        const point = { x: event.clientX, y: event.clientY };
        if (!open(row, { point, lift: Boolean(touch) })) return;
        event.preventDefault();
        if (touch) { clearTimeout(touch.timer); clearTimeout(touch.holdTimer); touch.fired = true; }
        if (selectedIn(row)) doc.getSelection().removeAllRanges();
    }

    function onKeydown(event) {
        if (event.key !== 'ContextMenu' && !(event.key === 'F10' && event.shiftKey)) return;
        const focused = doc.activeElement;
        const row = rowOf(focused);
        if (!row || focused.closest(NATIVE)) return;
        if (open(row, { anchor: focused })) event.preventDefault();
    }

    function cancelPress() {
        if (!press) return;
        clearTimeout(press.timer);
        clearTimeout(press.holdTimer);
        if (press.frame) win.cancelAnimationFrame?.(press.frame);
        if (pressOf(press.subject) === 'hold') setPress(press.subject, '');
        delete press.target.dataset.rowHeld;
        press = null;
        for (const [type, handler] of pointerListeners) doc.removeEventListener(type, handler, true);
        win?.removeEventListener('blur', cancelPress);
        win?.removeEventListener('pagehide', cancelPress);
        released();
    }

    function onPointerDown(event) {
        cancelPress();
        const row = rowOf(event.target);
        rightPress = (event.button === 2 || (event.ctrlKey && event.button === 0)) && row ? { row, selected: selectedIn(row) } : null;
        if (event.pointerType !== 'touch' || !event.isPrimary) return;
        if (!row || event.target.closest(NATIVE) || selectedIn(row) || (selectHost(row).dataset.selectText && event.target.closest('.message, [data-reply-caption]'))) return;
        const point = { x: event.clientX, y: event.clientY };
        const target = replyRowOf(row);
        // Keep this exact copy from contact, independently of the delayed sink on its visible face.
        target.dataset.rowHeld = '1';
        const touch = { id: event.pointerId, ...point, target, subject: faceOf(row), fired: false, frame: 0,
            place: event.target, top: flowTop?.(event.target) };
        touch.holdTimer = setTimeout(() => {
            const currentRow = rowOf(target);
            if (press === touch && currentRow && itemsFor(currentRow, target, point, true,
                { reserveReply: pendingReply(currentRow, target) || echoReply(currentRow, target), touchOrigin: touch.place }).length) {
                setPress(touch.subject, 'hold');
            }
        }, HOLD_MS);
        touch.timer = setTimeout(() => {
            if (touch.frame && moved(touch)) { cancelPress(); return; }  // a scroll whose frame has not come yet
            const currentRow = rowOf(target);  // the pressed single tile may since have joined an album
            touch.fired = Boolean(currentRow && open(currentRow, { point, lift: true }));
            if (!touch.fired) cancelPress();
        }, LONG_PRESS_MS);
        press = touch;
        for (const [type, handler] of pointerListeners) doc.addEventListener(type, handler, true);
        win?.addEventListener('blur', cancelPress);
        win?.addEventListener('pagehide', cancelPress);
    }

    function onPointerMove(event) {
        if (press && !press.fired && event.pointerId === press.id
            && Math.hypot(event.clientX - press.x, event.clientY - press.y) > MOVE_TOLERANCE_PX) cancelPress();
    }

    // Capture in the document while the touch is tracked: a portalled menu or a detached row can put the
    // release outside the feed. Only the finger that opened the menu can arm its release guard.
    function onPointerEnd(event) {
        if (!press || event.pointerId !== press.id) return;
        if (press.fired) tail.arm();
        cancelPress();
    }

    // Where the pressed place lies now, against where the finger found it: growth above it that the reading owner took
    // back (written or drawn) leaves it under the finger, the sinking row's scale aside.
    const moved = (touch) => !touch.place.isConnected || !(Math.abs(flowTop(touch.place) - touch.top) <= MOVE_TOLERANCE_PX);

    function onScroll() {
        const touch = press;
        // Reflow under a lifted row still owes its release guard.
        if (!touch || touch.fired) return;
        if (!flowTop) { cancelPress(); return; }
        // Read on the scroll's frame, once, never in the event itself (a layout read there would lay the page out again
        // at each scroll event).
        touch.frame ||= win?.requestAnimationFrame?.(() => {
            touch.frame = 0;
            if (press === touch && !touch.fired && moved(touch)) cancelPress();
        }) || 0;
    }

    const pointerListeners = [['pointermove', onPointerMove], ['pointerup', onPointerEnd], ['pointercancel', onPointerEnd]];
    const listeners = [['contextmenu', onContextMenu], ['keydown', onKeydown], ['pointerdown', onPointerDown],
        ['scroll', onScroll]];
    for (const [type, handler] of listeners) feed.addEventListener(type, handler);
    const disposeSwipe = createRowSwipe({ feed, rowOf, replyRowOf, faceOf: (row) => selectHost(row), icon: SHELL_ICONS.reply, replyRef,
        reply: (ref) => replies.start(ref), afterRelease: released, win, doc,
        isStack: () => isStackLayout(), isCoarse: () => Boolean(win?.matchMedia?.('(pointer: coarse)')?.matches),
        onLayout: (sync) => onLayoutChange(() => sync(), { w: win }) });

    return {
        open,
        get anchor() { return current?.anchor ?? null; },
        /** The open menu's row changed in place (its save confirmed, chat_media.js confirmRow, or a bubble's address
         * stamped): the actions it offers now join that menu, focus and every shown item staying as they are. */
        refresh(row = null) { if (!row || current?.row === row) current?.mend(); },
        destroy() {
            cancelPress();
            tail.disarm();
            close();
            for (const [row, timer] of releases) { clearTimeout(timer); delete row.dataset.rowPress; }
            releases.clear();
            disposeSwipe();
            for (const [type, handler] of listeners) feed.removeEventListener(type, handler);
        },
    };
}
