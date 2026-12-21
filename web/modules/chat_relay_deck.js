// Notes between works (DESIGN "Replies"): a relay row's bubble is the note card itself and keeps its row (address,
// history identity, actions, reading anchors). Its head is an address, sender → receiver · time, so a reader sees at
// once that this is not a reply and which room wrote to which. Consecutive notes lie as one stack the way grouped
// notifications do: the newest card in front, up to two older cards peeking BELOW it as ledges inside the card's own
// box, ordinary air above and below; a blue mark names the tucked cards with the owner's words. The capsule `N notes`
// fans the stack downward into a column and `Show less` on the column's first card folds it, while one more / less
// control opens a card's note as written and all its quotations together inside a stable-viewport write. In Main the
// open column is one group: a quiet head with the count, range and shared caret folds it, as
// do Escape and any plain press outside it, and the whole gesture moves every row the reader sees from where it is
// drawn to its new place.
import { fmt, tr } from './i18n.js';
import { formatMsgTime } from './utils.js';
import { fitText, fullText } from './text_fit.js';
import { motionMs, reducedMotion } from './motion.js';
import { projectReference } from './project_reference.js';
import { fetchJson } from './api_client.js';
import { RELAY_CARD_LINES } from './chat_reply_quote.js';
import { BLOCKING_SELECTOR, FIELD_SELECTOR } from './drawer_drag.js';
import { shellLayers } from './layers.js';

let nextNoteId = 0;
const EDGES = 2;        // at most two ledges behind the front card
const MAIN_CHAT = 1;
const LEDGE_INSET = 12; // one stack level: 12px narrower per side, 8px lower (style.css draws it; the fold animates it)
const LEDGE_DROP = 8;
// Everything that moves here rides the one sheet curve, the emerging cards of a fanned stack included (owner question
// 5, B: no overshoot anywhere).
const SHEET_CURVE = 'cubic-bezier(0.32, 0.72, 0, 1)';  // --ease-sheet's own value, should the stylesheet not answer
export const ARROW = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5"'
    + ' stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 8h11"></path>'
    + '<path d="M9.5 4.5 13.5 8l-4 3.5"></path></svg>';

const node = (tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    return el;
};
const control = (cls, text) => {
    const el = node('button', `ui-hit-area ${cls}`, text);
    el.type = 'button';
    return el;
};
const layer = (cls, level = 0) => {
    const el = node('span', cls);
    el.setAttribute('aria-hidden', 'true');
    if (level) el.dataset.level = String(level);
    return el;
};
const setData = (el, key, value) => {
    if (value == null || value === false) delete el.dataset[key];
    else el.dataset[key] = String(value);
};
const isNote = (el) => Boolean(el?.__relayNote);
const transparent = (el) => el.hidden
    || Boolean(el.classList?.contains('typing-bubble')
        || el.classList?.contains('chat-load-older')
        || el.classList?.contains('chat-empty-welcome')
        || el.dataset?.ephemeral === '1');
const thisWork = () => tr('chat.relay.this_work', 'this work');

/**
 * One instance per room feed (chat_reply.js creates it beside the replies). `chatId` is the room (Main is 1): it decides
 * how the address reads and allows clean completed background root cards (`.chat-live-card[data-bg-foldable="1"]`) to
 * stack beside relay notes in the same chronological run. `present()` says whether the room shows, even if it keeps
 * its box while away. Direct gestures need presence; an admitted departure fold keeps its own write. `onDomWrite`
 * is the room's stable-viewport seam: every change
 * that moves heights runs inside it. `reading()` is the room's reading-position owner, `clearance()` the height of what
 * covers the feed's top, `band()` the part of the feed a reader sees (its bottom is the composer's top where the composer
 * is drawn over the feed), `place(row, { follow })` the room's one explicit placement of a row under its header (or its
 * return to the newest message), and `hasOlderHistory()` whether older history remains above the loaded page (`+`).
 */
export function createRelayDecks({ feed, chatId = 0, present = () => true, onDomWrite = (write) => write(), formatTime = formatMsgTime,
    reading = null, clearance = () => 72, band = null, place = null, hasOlderHistory = () => false,
    lookupProject = async (room, signal) => {
        const data = await fetchJson(`/api/projects?chat_id=${encodeURIComponent(room)}`, { signal });
        return data?.projects?.length === 1 ? data.projects[0] : null;
    } } = {}) {
    const rooms = new Map(), lookup = new AbortController();
    const fresh = new Set();     // notes adopted since the last reconcile
    let scheduled = false, settled = false, destroyed = false;
    const inMain = Number(chatId) === MAIN_CHAT;
    const isBgCard = (el) => Boolean(inMain && el?.classList?.contains?.('chat-live-card') && el?.dataset?.bgFoldable === '1');
    const isMember = (el) => isNote(el) || isBgCard(el);
    const actOf = (el) => (isNote(el) ? el.__relayNote.head.act : el.__bgDeckCard?.act || null);
    // Main's open column is one group with a head; a work's room keeps `Show less`.
    const grouped = inMain;
    const heads = new Set();      // the heads of Main's open groups, one per group, each inside its group's first card
    const motions = new Set();    // the rows' running glides: a new gesture starts from where they are drawn
    const pictureLayers = new Set();
    const doc = feed.ownerDocument || globalThis.document;
    const frameStarts = new Set();
    let openSeq = 0;

    function selectionTouches(sel, el) {
        if (!sel || sel.isCollapsed) return false;
        if (el.contains?.(sel.anchorNode) || el.contains?.(sel.focusNode)) return true;
        if (typeof sel.containsNode === 'function') {
            try { if (sel.containsNode(el, true)) return true; } catch { /* detached/mock */ }
        }
        const count = Number(sel.rangeCount || 0);
        for (let i = 0; i < count; i += 1) {
            const range = sel.getRangeAt?.(i);
            if (!range) continue;
            if (typeof range.intersectsNode === 'function') {
                try { if (range.intersectsNode(el)) return true; } catch { /* detached/mock */ }
            }
            if (el.contains?.(range.startContainer) || el.contains?.(range.endContainer)) return true;
        }
        return false;
    }

    function memberBusy(el) {
        if (!el) return false;
        if (el.dataset?.rowPress || el.dataset?.rowMenuOpen === '1') return true;
        const active = globalThis.document?.activeElement;
        if (active && el.contains?.(active) && active !== actOf(el)) return true;
        if (selectionTouches(globalThis.document?.getSelection?.(), el)) return true;
        if (isNote(el)) return el.dataset?.raw === '1' && !el.__relayFoldedRaw;
        if (el.dataset?.expanded === '1') return true;
        return Boolean(el.querySelector?.('[data-live-review-summary][aria-expanded="true"], details[open]'));
    }

    function dressCard(card) {
        if (card.__bgDeckCard) return card.__bgDeckCard;
        card.classList.add('chat-bg-deck-card');
        card.prepend(layer('chat-relay-ledge', 2), layer('chat-relay-ledge', 1), layer('chat-relay-face'));
        const act = control('chat-relay-act btn btn-default btn-sm', '');
        act.hidden = true;
        const slot = card.querySelector?.(':scope > .chat-live-foot > .chat-live-foot-end')
            || card.querySelector?.(':scope > .chat-live-foot') || card;
        slot.append(act);
        const whenEl = card.querySelector?.('[data-live-when]');
        const spanEl = whenEl ? node('span', 'chat-live-when chat-bg-deck-span', '') : null;
        if (spanEl) {
            spanEl.hidden = true;
            whenEl.after(spanEl);
        }
        card.__bgDeckCard = { act, spanEl };
        card.addEventListener('click', (event) => {
            if (!present()) return;
            const run = card.__relayRun || [card];
            const open = card.dataset.deck === 'open';
            if (event.target?.closest?.('.chat-relay-act')) {
                event.stopPropagation();
                setOpen(run, !open);
                return;
            }
            // The drawn map owns its presses, including its curves and the gaps between its rows; its repaint may detach
            // the click target.
            if (run.length > 1 && !open
                && !event.target?.closest?.('button, a, .chat-quote, .chat-live-doors, .chat-message-actions')
                && !event.composedPath().some((el) => el.classList?.contains('task-map'))
                && !String(globalThis.document?.getSelection?.() || '')) {
                setOpen(run, true);
            }
        });
        return card.__bgDeckCard;
    }

    function undressCard(card) {
        if (!card?.__bgDeckCard) return false;
        const had = Boolean(card.dataset.deck || card.dataset.deckTucked || card.dataset.deckEdges || card.dataset.deckFirst || card.dataset.deckJoin);
        setData(card, 'deck', null);
        setData(card, 'deckTucked', null);
        setData(card, 'deckEdges', null);
        setData(card, 'deckFirst', null);
        setData(card, 'deckSpan', null);
        // Out of Main's group too: no joined spacing before a card that now asks for attention, and the group's head
        // stays with the members still in it (or leaves with the group).
        setData(card, 'deckJoin', null);
        card.__deckHead = null;
        card.__bgDeckCard.act.hidden = true;
        if (card.__bgDeckCard.spanEl) card.__bgDeckCard.spanEl.hidden = true;
        card.querySelector?.(':scope > .chat-relay-words-inside')?.remove();
        card.__relayPainted = '';
        card.__relayRun = null;
        card.__relayOpen = false;
        return had;
    }

    const timing = () => {
        let ease = '';
        try {
            ease = globalThis.window.getComputedStyle(globalThis.window.document.documentElement).getPropertyValue('--ease-sheet').trim();
        } catch { ease = ''; }
        return { open: motionMs('--motion-open'), close: motionMs('--motion-close'), ease: ease || SHEET_CURVE };
    };
    // Position and opacity only. Reduced motion keeps a short fade of what fades and lets nothing travel; no engine
    // plays nothing.
    const play = (el, frames, duration, { delay = 0, easing = '', fill = 'backwards' } = {}) => {
        if (!el || typeof el.animate !== 'function' || !duration) return null;
        let keyframes = frames;
        if (reducedMotion()) {
            keyframes = frames.filter((frame) => 'opacity' in frame).map(({ opacity, offset }) => (offset == null ? { opacity } : { opacity, offset }));
            duration = motionMs('--motion-fade');
            delay = 0;
            if (keyframes.length < 2 || !duration) return null;
        }
        try { return el.animate(keyframes, { duration, delay, easing: easing || timing().ease, fill }); } catch { return null; }
    };

    /* ---- a note: the relay bubble dressed as a card ------------------------------------------------------------- */
    function noteOf(row, quoted, hasPanel, bubble) {
        const relay = row?.relay && typeof row.relay === 'object' ? row.relay : {};
        const sender = relay.sender && typeof relay.sender === 'object' ? relay.sender : null;
        const target = relay.target && typeof relay.target === 'object' ? relay.target : null;
        // On a note carrying an input, source names that input's room, even if it is a selection with no words.
        const hasInput = hasPanel || (Array.isArray(relay.quotes) ? relay.quotes.length > 0 : Boolean(relay.source?.address));
        const fromMain = sender ? Number(sender.chat_id) === MAIN_CHAT : !hasInput && Number(relay.source?.chat_id) === MAIN_CHAT;
        const saved = String(sender?.name || '').trim();
        // A Main work writing where the reader is also in Main: the board's phrase, never `Main → Main`.
        const name = fromMain ? (inMain ? tr('chat.relay.another_main_work', 'Another Main work') : 'Main')
            : saved || tr('chat.relay.another_work', 'Another work');
        const time = formatTime(row?.ts) || null;
        return {
            quoted, chatId: Number(sender?.chat_id),
            words: String(row?.text ?? bubble.querySelector(':scope > .message')?.textContent ?? '').trim(),
            summary: String(relay.summary || '').trim(),
            name, kind: fromMain ? 'main' : 'project', time: time?.short || '', when: time?.full || '',
            // The work the note was written for, as the host stamped it (new rows; an old row says `this work`).
            targetId: String(target?.task_id || ''), targetTitle: String(target?.title || '').trim(),
            room: `${fromMain ? MAIN_CHAT : Number(sender?.chat_id) || ''}|${saved}`,
        };
    }

    // The receiver: `this work` in a work's room; in Main the work the note names. A closed stack says the count of
    // works when its notes name several, the shared name only when every note names that one work, else `this work`:
    // never one card's work as the stack's.
    const receiver = (note, stack = null) => {
        if (!inMain) return thisWork();
        if (stack) {
            if (stack.works > 1) return fmt('{n} works', { n: stack.works });
            if (!stack.shared) return thisWork();
        }
        return note.targetTitle || thisWork();
    };
    const worksOf = (run) => {
        const ids = run.map((bubble) => bubble.__relayNote.note.targetId);
        const known = new Set(ids.filter(Boolean));
        return { works: known.size, shared: known.size === 1 && ids.every(Boolean) };
    };

    function dress(bubble, note) {
        bubble.classList.add('chat-relay-note');
        bubble.dataset.kind = note.kind;
        bubble.dataset.raw = '0';
        // The card's material and the cards behind it: layers inside the row's own box (style.css draws them under the
        // content; nothing paints above the front card), never a second row.
        bubble.prepend(layer('chat-relay-ledge', 2), layer('chat-relay-ledge', 1), layer('chat-relay-face'));
        // The address: sender → receiver, with the time and the stack's control as one unit at the right edge.
        const head = node('div', 'chat-relay-card-head');
        const from = node('span', 'chat-relay-from', note.name);
        const extra = node('span', 'chat-relay-rooms');
        extra.hidden = true;
        const dest = node('span', 'chat-relay-dest');
        const arrow = node('span', 'chat-relay-arrow');
        arrow.setAttribute('aria-hidden', 'true');
        arrow.innerHTML = ARROW;
        const to = node('span', 'chat-relay-to', receiver(note));
        dest.append(arrow, to);
        const side = node('span', 'chat-relay-side');
        const time = node('time', 'chat-relay-time', note.time);
        if (note.when) time.title = note.when;
        const act = control('chat-relay-act btn btn-default btn-sm', '');
        act.hidden = true;
        side.append(time, act);
        head.append(from, extra, dest, side);
        bubble.__relayNote.head = { from, extra, to, time, act };
        // Only a host-resolved Project gets a reference. A missing/failed lookup stays an honest plain name.
        // Cache per room feed, and cancel pending reads when that feed is disposed.
        if (Number.isInteger(note.chatId) && note.chatId > 1) {
            if (!rooms.has(note.chatId)) rooms.set(note.chatId, Promise.resolve()
                .then(() => lookupProject(note.chatId, lookup.signal)).catch(() => null));
            rooms.get(note.chatId).then((project) => {
                if (destroyed || !project?.id || Number(project.chat_id) !== note.chatId) return;
                onDomWrite(() => { from.replaceWith(projectReference(project)); return true; });
            });
        }
        const sender = bubble.querySelector(':scope > .sender');
        bubble.insertBefore(head, sender || bubble.querySelector(':scope > .message'));
        const excerpt = node('div', 'chat-relay-excerpt');
        const gist = node('p', 'chat-relay-gist');
        if (!note.summary) gist.dataset.raw = '1';
        const more = control('chat-relay-more', tr('chat.relay.more', 'more'));
        more.setAttribute('aria-expanded', 'false');
        const id = `chat-relay-text-${++nextNoteId}`;
        gist.id = `${id}-gist`;
        const message = bubble.querySelector(':scope > .message');
        if (message) message.id ||= id;
        const quotes = [...bubble.querySelectorAll('.chat-quote[data-mode="relay"] > .chat-quote-text')];
        quotes.forEach((text, i) => { text.id ||= `${id}-quote-${i}`; });
        more.setAttribute('aria-controls', [gist.id, message?.id, ...quotes.map(text => text.id)].filter(Boolean).join(' '));
        bubble.__relayNote.more = more;
        excerpt.append(gist, more);
        const quote = bubble.querySelector(':scope > .chat-quote, :scope > .chat-relay-quotes');
        (quote || sender || head).after(excerpt);
        fitText(gist, note.summary || note.words, 3);
        if (message) bubble.insertBefore(node('div', 'chat-relay-raw-label', tr('chat.relay.as_written', 'Note as written')), message);
        bubble.addEventListener('click', (event) => onPress(bubble, event));
    }

    // `22:27–02:13` for a stack of today's notes; a shared day said once (`Oct 19, 22:27–23:13`), two days both
    // (`Oct 19, 22:27–Oct 20, 02:13`): the formatter's own compact clock, with its day before the comma.
    const cardTimeInfo = (el) => {
        const live = String(el.querySelector?.('[data-live-when]')?.textContent || '').trim();
        if (live) return { short: live, full: String(el.querySelector?.('[data-live-when]')?.title || '') };
        const ms = Number(el.dataset?.ts);
        if (Number.isFinite(ms) && ms > 0) return formatTime(new Date(ms).toISOString()) || { short: '', full: '' };
        return { short: '', full: '' };
    };
    const memberTime = (el) => (isNote(el) ? el.__relayNote.note.time : cardTimeInfo(el).short);
    const memberWhen = (el) => (isNote(el) ? el.__relayNote.note.when : cardTimeInfo(el).full);
    function range(run) {
        const a = memberTime(run[0]), b = memberTime(run[run.length - 1]);
        if (!a || !b || a === b) return b || a || '';
        const split = (clock) => { const at = clock.lastIndexOf(', '); return at < 0 ? ['', clock] : [clock.slice(0, at + 2), clock.slice(at + 2)]; };
        const [dayA, clockA] = split(a), [dayB, clockB] = split(b);
        return dayA === dayB ? `${dayA}${clockA}–${clockB}` : `${a}–${b}`;
    }

    const firstVisible = () => [...feed.children].find((el) => !transparent(el)) || null;

    // Everything that follows from a run and its state: who is in front, what is tucked, the ledges, the address, the
    // controls. It is idempotent: a member whose place and state did not change keeps every node, so ordinary reconciles
    // write nothing here.
    function paint(run, open, topVisible = firstVisible(), claimed = null) {
        const n = run.length;
        const deck = n > 1;
        const closed = deck && !open;
        const relayOnly = run.every(isNote);
        // `N+`: a stack with work cards that touches the loaded history's older edge may have more above it.
        const atTopEdge = deck && (closed || grouped) && !relayOnly && Boolean(hasOlderHistory?.()) && topVisible === run[0];
        const quoted = closed ? run.slice(0, -1).filter((el) => isNote(el) && el.__relayNote.note.quoted).length : 0;
        const span = closed ? range(run) : '';
        const noteRun = run.filter(isNote);
        const frontNote = isNote(run[n - 1]);
        const extraRooms = closed && frontNote && noteRun.length > 1
            ? new Set(noteRun.map((el) => el.__relayNote.note.room)).size - 1 : 0;
        const works = closed && inMain && frontNote && noteRun.length > 1 ? worksOf(noteRun) : null;
        // The keyboard's place inside the deck: its control, a group's head or anything in a card that is about to tuck.
        const active = globalThis.document?.activeElement;
        const held = Boolean(active && active !== globalThis.document?.body
            && run.some((el) => el.contains?.(active) || el.__deckHead === active));
        let changed = false;
        run.forEach((el, i) => {
            const front = i === n - 1;
            const noteMember = isNote(el);
            if (!noteMember) dressCard(el);
            el.__relayRun = run;
            if (deck) el.__relayOpen = open;  // a member split off on its own keeps its deck's intent for a later join
            const key = [n, i, deck && open ? 1 : 0, grouped ? 1 : 0, noteMember ? el.dataset.raw : 'c', relayOnly ? 1 : 0,
                atTopEdge ? 1 : 0, quoted, span, extraRooms, works ? `${works.works}/${works.shared}` : ''].join('|');
            if (el.__relayPainted === key) return;
            el.__relayPainted = key;
            changed = true;
            const tucked = closed && !front;
            setData(el, 'deck', deck ? (open ? 'open' : 'closed') : null);
            setData(el, 'deckTucked', tucked ? '1' : null);
            setData(el, 'deckEdges', closed && front ? Math.min(n - 1, EDGES) : null);
            setData(el, 'deckFirst', deck && open && i === 0 ? '1' : null);
            // Main's group joins its cards: a step closer, the inner corners eased (style.css).
            setData(el, 'deckJoin', grouped && deck && open ? (i === 0 ? 'first' : front ? 'last' : 'mid') : null);
            const stack = closed && front;
            const act = actOf(el);
            if (act) {
                if (stack) {
                    act.hidden = false;
                    act.textContent = relayOnly ? fmt('{n} notes', { n })
                        : atTopEdge ? fmt('{n}+ updates', { n }) : fmt('{n} updates', { n });
                    act.setAttribute('aria-label', relayOnly ? fmt('Show {n} notes', { n })
                        : atTopEdge ? fmt('Show at least {n} updates', { n }) : fmt('Show {n} updates', { n }));
                    act.setAttribute('aria-expanded', 'false');
                } else if (deck && open && i === 0 && !grouped) {
                    act.hidden = false;
                    act.textContent = tr('chat.relay.show_less', 'Show less');
                    act.removeAttribute('aria-label');
                    act.setAttribute('aria-expanded', 'true');
                } else act.hidden = true;
            }
            if (noteMember) {
                const { note, head, more } = el.__relayNote;
                head.extra.hidden = !(stack && extraRooms);
                if (stack && extraRooms) {
                    head.extra.textContent = extraRooms === 1 ? tr('chat.relay.more_rooms_one', 'and 1 more room')
                        : fmt('and {n} more rooms', { n: extraRooms });
                }
                head.to.textContent = receiver(note, stack ? works : null);
                head.time.textContent = stack && span ? span : note.time;
                const firstWhen = memberWhen(run[0]);
                head.time.title = stack && span && firstWhen ? `${firstWhen} – ${note.when}` : note.when;
                const raw = el.dataset.raw === '1';
                more.textContent = raw ? tr('chat.relay.less', 'less') : tr('chat.relay.more', 'more');
                more.setAttribute('aria-expanded', String(raw));
                more.setAttribute('aria-label', raw ? fmt('Collapse note from {name}', { name: note.name })
                    : fmt(note.quoted ? 'Read full note and quoted words from {name}' : 'Read full note from {name}', { name: note.name }));
            } else {
                const { spanEl } = el.__bgDeckCard || {};
                const showSpan = Boolean(stack && span && spanEl);
                if (spanEl) {
                    spanEl.hidden = !showSpan;
                    if (showSpan) {
                        spanEl.textContent = span;
                        const firstWhen = memberWhen(run[0]), lastWhen = memberWhen(el);
                        spanEl.title = firstWhen && lastWhen && firstWhen !== lastWhen ? `${firstWhen} – ${lastWhen}` : (lastWhen || firstWhen);
                    }
                }
                setData(el, 'deckSpan', showSpan ? '1' : null);
            }
            // His words in tucked cards: the blue mark on the closed front card (relay note or background work card).
            const oldMark = el.querySelector?.(':scope > .chat-relay-words-inside');
            if (stack && quoted) {
                const label = quoted === 1 ? tr('chat.relay.earlier_words_one', 'Your words in 1 earlier note')
                    : fmt('Your words in {n} earlier notes', { n: quoted });
                if (oldMark) oldMark.textContent = label;
                else {
                    const anchor = noteMember ? el.querySelector(':scope > .chat-relay-excerpt')
                        : el.querySelector?.(':scope > .chat-live-summary-button');
                    if (anchor) anchor.after(node('div', 'chat-relay-words-inside', label));
                    else el.append(node('div', 'chat-relay-words-inside', label));
                }
            } else oldMark?.remove();
        });
        changed = syncHead(run, open, { relayOnly, atTopEdge }, claimed) || changed;
        // A focus whose control or card left the view (an older member became the column's first card, a card tucked,
        // the head went) follows the deck's one control, so the keyboard reader is not dropped on the page.
        const now = doc?.activeElement;
        if (held && (now === active || !now || now === doc.body)
            && (now !== active || !active.isConnected || active.hidden || !active.getClientRects?.().length)) {
            takeFocus(deckControl(run, open), deck && !open ? run[n - 1] : run[0]);
        }
        return changed;
    }

    // The deck's one control: an open group's head (`Show less` in a Project), a closed stack's capsule; a card on its
    // own has none.
    const deckControl = (run, open) => (run.length < 2 ? null
        : open ? (grouped ? run[0].__deckHead : actOf(run[0])) : actOf(run[run.length - 1]));
    // Where the keyboard goes when what held it leaves the view: that control, else the card's own reading control (a
    // note's `more`), else the card itself, as a jump lands on it; never the page.
    function takeFocus(control, card) {
        if (grouped && !present()) return;
        const shown = (el) => Boolean(el?.isConnected && !el.hidden && el.getClientRects?.().length);
        const to = [control, isNote(card) ? card.__relayNote.more : null, card].find(shown);
        if (to && to === card && !(card.tabIndex >= 0)) card.tabIndex = -1;
        to?.focus({ preventScroll: true });
    }

    /* ---- Main's group: its head ---------------------------------------------------------------------------------- */
    // The head says the group as its closed capsule did, with the time range, and the shared caret turned open. It lies
    // inside the group's first card, above its face (style.css), so the feed gains no row: its anchors, timeline order
    // and history paging see the rows they always saw.
    function makeHead() {
        const head = control('chat-deck-head btn btn-ghost btn-sm', null);
        head.setAttribute('aria-expanded', 'true');
        const separator = layer('chat-deck-head-separator');
        separator.textContent = '·';
        head.append(node('span', 'chat-deck-head-count'), separator, node('span', 'chat-deck-head-span'), layer('ui-caret'));
        head.addEventListener('click', () => {
            const run = head.__deckRun;
            if (present() && run && head.isConnected) setOpen(run, false, { keep: keepFor(run, true) });
        });
        // A press on the head is the head's: it never starts the card's own row press or selection.
        head.addEventListener('pointerdown', (event) => event.stopPropagation());
        head.__openedAt = ++openSeq;
        return head;
    }

    // `claimed`: the heads a reconcile already gave a group, so a run that split keeps one head and the other half gets
    // its own; heads no group claimed go at the reconcile's end. A lone paint (a press) removes its own group's head.
    // Groups that join keep the head the keyboard is on.
    function syncHead(run, open, { relayOnly, atTopEdge }, claimed) {
        const n = run.length, owned = run.map((el) => el.__deckHead).filter((h) => h && !claimed?.has(h));
        let head = owned.find((h) => h === doc?.activeElement) || owned[0] || null;
        if (!(grouped && n > 1 && open)) {
            for (const el of run) el.__deckHead = null;
            if (!head || claimed) return false;
            head.remove();
            heads.delete(head);
            return true;
        }
        let changed = false;
        if (!head) { head = makeHead(); heads.add(head); }
        claimed?.add(head);
        head.__deckRun = run;
        for (const el of run) el.__deckHead = head;
        if (head.parentElement !== run[0]) { run[0].prepend(head); changed = true; }
        const count = relayOnly ? fmt('{n} notes', { n }) : atTopEdge ? fmt('{n}+ updates', { n }) : fmt('{n} updates', { n });
        const span = range(run);
        const key = `${count}|${span}`;
        if (head.__key !== key) {
            head.__key = key;
            const [countLabel, separator, rangeLabel] = head.children;
            countLabel.textContent = count;
            separator.hidden = rangeLabel.hidden = !span;
            rangeLabel.textContent = span;
            const first = memberWhen(run[0]), last = memberWhen(run[n - 1]);
            head.title = first && last && first !== last ? `${first} – ${last}` : (last || first || '');
            head.setAttribute('aria-label', fmt('Collapse {group}', { group: span ? `${count}, ${span}` : count }));
            changed = true;
        }
        return changed;
    }

    /* ---- presses ---------------------------------------------------------------------------------------------------- */
    function onPress(bubble, event) {
        if (!present()) return;
        const run = bubble.__relayRun || [bubble];
        const deck = run.length > 1;
        const open = bubble.dataset.deck === 'open';
        if (event.target.closest('.chat-relay-act')) {
            // Focus follows the deck's one control only when it had it (a keyboard reader): paint moves it.
            setOpen(run, !open);
            return;
        }
        if (event.target.closest('.chat-relay-more')) {
            setRaw(bubble, bubble.dataset.raw !== '1');
            return;
        }
        // The closed stack answers a press anywhere on its front card (never on its quote, a control, a link or a selection).
        if (deck && !open && !event.target.closest('.chat-quote, .chat-relay-quotes, button, a, .chat-message-actions')
            && !String(globalThis.document?.getSelection?.() || '')) {
            setOpen(run, true);
        }
    }

    function setRaw(bubble, on) {
        onDomWrite(() => {
            bubble.dataset.raw = on ? '1' : '0';
            if (on) delete bubble.__relayFoldedRaw;
            const { note, more } = bubble.__relayNote;
            const held = document.activeElement === more;
            fitText(bubble.querySelector('.chat-relay-gist'), note.summary || note.words, on ? 0 : 3);
            for (const text of bubble.querySelectorAll('.chat-quote[data-mode="relay"] > .chat-quote-text')) {
                setData(text, 'expanded', on ? '1' : null);
                fitText(text, fullText(text), on ? 0 : RELAY_CARD_LINES);
            }
            if (held) more.focus({ preventScroll: true });
            paint(bubble.__relayRun || [bubble], bubble.dataset.deck === 'open');
            return true;
        });
        if (on) {
            const { open } = timing();
            for (const part of bubble.querySelectorAll(':scope > .chat-relay-raw-label, :scope > .message, :scope > .chat-message-actions')) {
                play(part, [{ opacity: 0, transform: 'translateY(-4px)' }, { opacity: 1, transform: 'none' }], open);
            }
        }
    }

    /* ---- the stack fans out and folds back ----------------------------------------------------------------------- */
    // In a Project the older cards emerge behind the front, never from below their final places (that could extend
    // the scrollable end and falsely leave follow mode); only the ledges move on folding. Main moves the visible feed.
    // `keep`: the row whose place on the screen the write holds (an outside press holds the row pressed). `auto`: a fold
    // the reader did not ask of this group (a press elsewhere), which never moves the room to the stack.
    function setOpen(run, open, { instant = false, auto = false, keep = null, also = null } = {}) {
        if (run.length < 2) return;
        if (!open) for (const el of run) if (isNote(el) && el.dataset.raw === '1') el.__relayFoldedRaw = true;
        if (grouped && !instant) {
            // The press that asked for this also folds the groups open elsewhere: one gesture, one write, one clock.
            const folds = also || (auto ? [] : takePressFolds(run));
            for (const other of folds) for (const el of other) if (isNote(el) && el.dataset.raw === '1') el.__relayFoldedRaw = true;
            glide(run, open, { auto, keep, also: folds });
            return;
        }
        const front = run[run.length - 1];
        const before = front.getBoundingClientRect();
        const scrolled = feed.scrollTop || 0;
        const following = Boolean(reading?.()?.stick);
        onDomWrite(() => { if (grouped) settle(); paint(run, open); return true; });
        if (instant) return;
        // The reader is placed first, on the column's resting geometry: a card already on its way (its start transform
        // applied) would measure where it set out from, not where it lands.
        placeColumn(run, open, following);
        // Where the stack lay, in the feed as it now stands: placing the column scrolled the feed under it.
        if (open) emerge(run, before.top - ((feed.scrollTop || 0) - scrolled));
        else settleLedges(front, timing().close);
    }

    function emerge(run, stackTop) {
        const { open, ease } = timing();
        const front = run[run.length - 1];
        const landing = front.getBoundingClientRect();
        const glide = stackTop - landing.top;
        if (glide < 0) play(front, [{ transform: `translateY(${glide}px)` }, { transform: 'none' }], open, { easing: ease });
        run.slice(0, -1).forEach((card, i) => {
            const place = card.getBoundingClientRect();
            // From the stack's place, a step lower per card, and never past the front card's end nor below its own place.
            const from = Math.min(stackTop - place.top + i * LEDGE_DROP, landing.bottom - place.bottom, 0);
            // Shrunk toward its top edge, so the scale never lowers a card that sets out at its own place.
            play(card, [{ transform: `translateY(${from}px) scale(0.96)`, transformOrigin: '50% 0', opacity: 0 },
                { transform: 'none', transformOrigin: '50% 0', opacity: 1 }],
                open, { delay: Math.min(i, 4) * 24, easing: ease });
        });
    }

    /* ---- Main's group: one gesture for every row in sight -------------------------------------------------------- */
    // Opening and folding a group moves the feed in sight as one gesture (FLIP) on one clock: each row is read where it
    // is drawn now (a gesture under way included, so a reversal sets out from there), the new heights land in one
    // viewport write, and each row glides from there to its new place on the sheet curve. Cards that appear come out
    // from behind the stack's front card; cards that tuck away leave as pictures that slide under it and fade as they
    // arrive; the closed card's picture rides under the opening front card and fades as the column closes up below
    // it, so no strip of the room opens between rows. A picture still on its way when the next gesture starts goes on
    // from where it is drawn, on that gesture's clock. Nothing moves past the content's end (see `end`).
    const track = (animation) => {
        const done = () => motions.delete(animation);
        if (animation) { motions.add(animation); animation.finished?.then(done, done); }
    };
    const flying = new Set();  // the pictures on their way: { el, clone, front, opening, holder }
    // WebKit can spend the sheet curve between the gesture and its first frame. Hold at the inverted pose and start
    // all parts at that frame's time, not at the click or a guessed delay. Native animation runs from there.
    function startInFrame(animations) {
        const win = doc.defaultView;
        if (!animations.length || !win?.requestAnimationFrame) return;
        for (const a of animations) { a.pause(); a.currentTime = 0; }
        const frame = win.requestAnimationFrame((time) => {
            frameStarts.delete(frame);
            for (const a of animations.filter((x) => x.playState === 'paused')) {
                if (a.effect?.target?.isConnected) a.startTime = time; else a.cancel();
            }
        });
        frameStarts.add(frame);
    }
    // The gesture under way ends where it is: its glides stop and its pictures go; a ledge goes on settling under its
    // card, which no write moves inside it. A write runs it after the room has read what it carries on (the row it
    // holds, the rows and pictures in sight), so what the reader sees stays where it is drawn.
    function settle() {
        letGo();
        for (const animation of [...motions]) {
            if (animation.effect?.target?.parentElement !== feed) continue;
            try { animation.cancel(); } catch { /* gone */ }
            motions.delete(animation);
        }
        for (const holder of pictureLayers) for (const animation of holder.getAnimations?.({ subtree: true }) || []) animation.cancel();
        for (const holder of pictureLayers) holder.remove();
        pictureLayers.clear();
    }
    const opacityOf = (el) => { try { return Number(globalThis.getComputedStyle(el).opacity) || 0; } catch { return 1; } };
    const boxOf = (r, opacity = 1) => ({ top: r.top, bottom: r.bottom, left: r.left, width: r.width, height: r.height, opacity });
    // A picture on its way as drawn: its place in the layer, its ride with the feed included, and the transform and
    // opacity its animation has reached; `origin` is the layer's corner in the viewport.
    function pictureAt(clone, origin) {
        const px = (name) => parseFloat(clone.style.getPropertyValue(`--deck-picture-${name}`)) || 0;
        let style = null;
        try { style = globalThis.getComputedStyle(clone); } catch { style = null; }
        const top = origin.top + px('top') + px('ride'), height = px('height');
        return { top, bottom: top + height, left: origin.left + px('left'), width: px('width'), height,
            opacity: Number(style?.opacity ?? 1), transform: style?.transform || 'none' };
    }
    // Where the rows a gesture can move are drawn: its groups', those still gliding, the fronts its pictures on their
    // way slide under (`extra`), and the rows outward from each group near the view until one lies a view's height
    // beyond it; nothing farther is read. Read again after the write (`was` given), every row read before is read again,
    // and a row read only then sets out shifted as the nearest row read before it on its side was.
    function measure(runs, view, was = null, extra = []) {
        const at = new Map(), moving = new Set([...motions].map((animation) => animation.effect?.target));
        const read = (el, shift = null) => {
            const r = at.has(el) || el.hidden ? null : el.getBoundingClientRect();
            if (r?.height) at.set(el, boxOf(r, moving.has(el) ? opacityOf(el) : 1));
            const b = at.get(el);
            if (b && was && shift != null && !was.has(el)) was.set(el, { ...b, top: b.top - shift, bottom: b.bottom - shift, opacity: 1 });
            return b;
        };
        const near = (b) => Boolean(b) && b.bottom >= view.top - view.height && b.top <= view.bottom + view.height;
        for (const el of [...runs.flat(), ...moving, ...extra, ...(was?.keys() || [])]) if (el?.parentElement === feed) read(el);
        for (const run of runs) for (const [edge, step] of [[run[0], 'previousElementSibling'], [run[run.length - 1], 'nextElementSibling']]) {
            if (!run.some((el) => near(at.get(el)) || near(was?.get(el)))) break;
            let shift = null;
            for (let el = edge[step]; el; el = el[step]) {
                const b = read(el, shift);
                if (!b) continue;
                if (was?.has(el)) shift = b.top - was.get(el).top;
                if (b.bottom < view.top - view.height || b.top > view.bottom + view.height) break;
            }
        }
        return at;
    }
    const readBand = (box = feed.getBoundingClientRect()) => ({ top: box.top + clearance(), bottom: band ? band().bottom : box.bottom });
    const shows = (r, { top, bottom }) => Boolean(r) && r.height > 0 && r.bottom > top && r.top < bottom;
    const inSight = (run) => run.some((el) => shows(el.getBoundingClientRect(), readBand()));

    // The row a fold explicitly asked for (its head, Escape) holds the reader: the nearest row in sight above the group
    // (the head's place then shows the stack), else the stack's front card in sight, else the first row in sight below.
    // A press elsewhere prefers the front card. With none in sight the front card is kept and then placed.
    function keepFor(run, explicit = false) {
        const view = readBand(), front = run[run.length - 1];
        const sibling = (from, step) => {
            let el = from?.[step];
            while (el && transparent(el)) el = el[step];
            return el && shows(el.getBoundingClientRect(), view) ? el : null;
        };
        const above = () => sibling(run[0], 'previousElementSibling'), below = () => sibling(front, 'nextElementSibling');
        const own = () => (shows(front.getBoundingClientRect(), view) ? front : null);
        for (const pick of explicit ? [above, own, below] : [own, above, below]) { const el = pick(); if (el) return el; }
        return explicit ? front : null;
    }

    // The first row in sight that stays drawn through a write folding `closing`: what the reader sees holds still. Rows
    // drawn where they are laid lie in the feed's order, so halving them finds where the view begins. A row a gesture
    // moves is drawn between where it set out and where it lands, and those rows lie near the view: the ones just above
    // that point and every row from there are read as drawn. Nothing farther above is read.
    function steadyRow(closing) {
        const tucking = new Set(closing.flatMap((group) => group.slice(0, -1))), view = readBand(), rows = feed.children;
        const moving = new Set([...motions].map((animation) => animation.effect?.target));
        const laid = (el) => !transparent(el) && el.dataset?.deckTucked !== '1', fixed = (el) => laid(el) && !moving.has(el);
        let lo = 0, hi = rows.length;
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            let at = mid, r = null;
            while (at < hi && !(fixed(rows[at]) && (r = rows[at].getBoundingClientRect()).height)) at += 1;
            if (at < hi && r.bottom <= view.top) lo = at + 1; else hi = mid;
        }
        let el = rows[lo] || null;
        for (let prev = el ? el.previousElementSibling : rows[rows.length - 1];
            prev && !(fixed(prev) && prev.getBoundingClientRect().height); prev = prev.previousElementSibling) el = prev;
        for (; el; el = el.nextElementSibling) {
            const r = laid(el) ? el.getBoundingClientRect() : null;
            if (r?.height && !moving.has(el) && r.top >= view.bottom) return null;
            if (!tucking.has(el) && shows(r, view)) return el;
        }
        return null;
    }

    // `also`: the groups the same press folds, moved in this gesture's write and on its clock.
    function glide(run, open, { auto = false, keep = null, also = [] } = {}) {
        const front = run[run.length - 1];
        const changes = [{ run, open }, ...also.map((other) => ({ run: other, open: false }))];
        const paintAll = (stop) => {
            if (stop) settle();
            const top = firstVisible();
            for (const change of changes) paint(change.run, change.open, top);
            return true;
        };
        // A retained room can have a box while away. Its viewport owner already kept the reader's place.
        if (!present()) {
            onDomWrite(() => paintAll(true));
            for (const change of changes) for (const el of change.run) delete el.__relayPlaced;
            return;
        }
        const fronts = new Map();  // each member to its group's front card
        for (const change of changes) for (const el of change.run) fronts.set(el, change.run[change.run.length - 1]);
        const following = Boolean(reading?.()?.stick);
        const view = feed.getBoundingClientRect();
        if (view.height && !keep && also.length) keep = steadyRow(open ? also : [run, ...also]);
        // Pictures still on their way (another group's fold, a reversal's) go on; a card coming back replaces its own.
        const back = new Set(open ? run : []);
        const carried = [...flying].filter((item) => item.clone.isConnected && !back.has(item.el));
        const was = view.height ? measure(changes.map((change) => change.run), view, null, carried.map((item) => item.front)) : new Map();
        // A reopening card sets out from its picture, where the fold left it drawn: its place and its size.
        for (const el of open && view.height ? run : []) {
            if (el.__deckGhost?.isConnected) was.set(el, boxOf(el.__deckGhost.getBoundingClientRect(), opacityOf(el.__deckGhost)));
        }
        // A group out of sight changes at once, and leaves a gesture in sight running: the write holds what the reader
        // sees. Pictures are taken as drawn before the write: the cards that tuck away, or the closed card the opening
        // one replaces (reduced motion lets nothing ride under it), and those already on their way.
        const engine = changes.some((change) => change.run.some((el) => shows(was.get(el), view))) && typeof front.animate === 'function';
        const origin = { top: view.top + (feed.clientTop || 0), left: view.left + (feed.clientLeft || 0) };
        const leaving = !engine ? [] : [...changes.flatMap(({ run: group, open: opening }) => {
            const ahead = group[group.length - 1];
            return (opening ? (was.get(ahead) && !reducedMotion() ? [ahead] : [])
                : group.slice(0, -1).filter((el) => shows(was.get(el), view)))
                .map((el) => ({ el, at: was.get(el), clone: el.cloneNode(true), front: ahead, opening }));
        }), ...carried.map((item) => Object.assign(item, { at: pictureAt(item.clone, origin) }))];
        // The row held stays where it is drawn (a glide's transform included), not where it is laid out.
        const keepViewportTop = engine && keep ? was.get(keep)?.top : undefined;
        onDomWrite(() => paintAll(engine || !view.height), keep ? { keep, keepViewportTop } : undefined);
        const settling = new Set(motions);  // ledges still settling under their cards, each on its own clock
        for (const other of also) for (const el of other) delete el.__relayPlaced;
        if (auto) for (const el of run) delete el.__relayPlaced;
        else placeColumn(run, open, following);
        if (!open && !auto && !following && keep === front && place) {
            const sight = readBand(), r = front.getBoundingClientRect();
            if (r.top < sight.top || r.bottom > sight.bottom) place(front);
        }
        if (!engine) return;
        const { open: opening, close: closing, ease } = timing();
        const duration = open ? opening : closing;
        const box = feed.getBoundingClientRect();
        // A transform past the content's end would grow the room the newest message is followed to: only a room still
        // following it (after any placement above) keeps its rows' travel inside the content.
        const end = reading?.()?.stick ? box.top + (feed.clientTop || 0) + feed.scrollHeight - feed.scrollTop : Infinity;
        // Read all resting boxes before a transform can invalidate the following read's layout.
        const rest = measure(changes.map((change) => change.run), box, was, carried.map((item) => item.front)), landing = rest.get(front);
        if (!landing) return;
        const ways = [...rest].map(([el, r]) => {
            const from = was.get(el), ahead = fronts.get(el) || front;
            const dy = Math.min((from || was.get(ahead) || rest.get(ahead) || landing).top - r.top, end - r.bottom);
            return { el, r, from, dy, top: r.top + Math.min(0, dy), bottom: r.bottom + Math.max(0, dy) };
        });
        // A row moves when its way crosses the view widened by the farthest way in sight, so a reversal finds the rows
        // around it where they are drawn, not where a gesture left them unmoved.
        const far = Math.max(0, ...ways.filter((w) => w.bottom > box.top && w.top < box.bottom).map((w) => Math.abs(w.dy)));
        const within = (r) => Boolean(r) && r.bottom > box.top - far && r.top < box.bottom + far;
        for (const { el, r, from, dy, top, bottom } of ways) {
            if (bottom <= box.top - far || top >= box.bottom + far) continue;
            if (from) {
                // A card leaving its picture takes its width back about the middle of its top edge.
                const scale = from.width > 0 && r.width > 0 ? from.width / r.width : 1;
                const dx = from.left + from.width / 2 - r.left - r.width / 2;
                // A front card always rides a transform, so the cards coming out from behind it stay behind it.
                if (Math.abs(dy) < 0.5 && Math.abs(dx) < 0.5 && Math.abs(scale - 1) < 0.002 && from.opacity >= 1 && fronts.get(el) !== el) continue;
                track(play(el, [{ transform: `translate(${dx}px, ${dy}px) scale(${scale})`, transformOrigin: '50% 0', opacity: from.opacity },
                    { transform: 'none', transformOrigin: '50% 0', opacity: 1 }], duration, { easing: ease }));
            } else if (fronts.has(el)) {
                // Opaque early, on the front card's own clock: a card coming out from behind it covers the one before
                // it instead of showing its words through, and none waits behind as a hole.
                track(play(el, [{ transform: `translateY(${dy}px) scale(0.96)`, transformOrigin: '50% 0', opacity: 0 },
                    { opacity: 1, offset: 0.3 }, { transform: 'none', transformOrigin: '50% 0', opacity: 1 }], duration, { easing: ease }));
            }
        }
        for (const item of leaving) item.target = (rest.get(item.front) || item.at).top;
        const copies = leaving.length ? pictures(leaving, { duration, ease }) : [];
        for (const { run: group, open: opening } of changes) {
            const ahead = group[group.length - 1], at = rest.get(ahead);
            if (!opening && within(at)) for (const a of settleLedges(ahead, duration, at.width, ease)) track(a);
        }
        startInFrame([...[...motions].filter((animation) => !settling.has(animation)), ...copies]);
    }

    // The pictures are room chrome beside the feed, never inside its transcript: history, media and the translation
    // overlay see only the originals (the layer is authored before it is inserted). The view-sized layer clips them
    // without growing the scrollable content; their places are measured values in custom properties (style.css). They
    // ride with the content as drawn: a scroll, or a write that moves the rows, carries them as far as their card's
    // front (its layout box, never its transform), so a reader who scrolls mid-fold sees one feed.
    function pictures(leaving, { duration, ease }) {
        const holder = node('div', 'chat-deck-pictures');
        holder.setAttribute('aria-hidden', 'true');
        holder.dataset.i18nAuthored = '';
        holder.inert = true;
        const set = (el, { top, left, width, height }) => {
            el.style.setProperty('--deck-picture-top', `${top}px`); el.style.setProperty('--deck-picture-left', `${left}px`);
            el.style.setProperty('--deck-picture-width', `${width}px`); el.style.setProperty('--deck-picture-height', `${height}px`);
        };
        set(holder, { top: feed.offsetTop + feed.clientTop, left: feed.offsetLeft + feed.clientLeft,
            width: feed.clientWidth, height: feed.clientHeight });
        const view = feed.getBoundingClientRect();
        const top = view.top + (feed.clientTop || 0), left = view.left + (feed.clientLeft || 0);
        for (const item of leaving) {
            const { el, at, clone, opening } = item;
            clone.removeAttribute('id');
            for (const part of clone.querySelectorAll('[id]')) part.removeAttribute('id');
            set(clone, { top: at.top - top, left: at.left - left, width: at.width, height: at.height });
            holder.append(clone);
            item.holder = holder;
            flying.add(item);
            if (!opening) el.__deckGhost = clone;
        }
        feed.before(holder);
        pictureLayers.add(holder);
        const win = doc.defaultView;
        const rides = leaving.map((item) => ({ ...item, from: item.front.offsetTop - feed.scrollTop }));
        let frame = 0;
        const ride = () => {
            frame = 0;
            if (!holder.isConnected) return;
            for (const { clone, front, from } of rides) {
                const shift = front.isConnected ? front.offsetTop - feed.scrollTop - from : 0;
                clone.style.setProperty('--deck-picture-ride', `${Math.abs(shift) >= 0.5 ? shift : 0}px`);
            }
            frame = win?.requestAnimationFrame?.(ride) || 0;
        };
        ride();
        // Folding, a picture stays opaque (no words show through another's) while the front card covers it, and fades in
        // the last 5 % of its way; opening, the closed card's picture rides with the front card and fades as it goes. A
        // picture already on its way sets out from the transform it has reached.
        const anims = leaving.map(({ at, clone, opening, target }) => {
            const from = { transform: at.transform || 'none', transformOrigin: '50% 0', opacity: at.opacity };
            return play(clone, opening ? [from, { transform: `translateY(${target - at.top}px)`, transformOrigin: '50% 0', opacity: 0 }]
                : [from, { opacity: at.opacity, offset: 0.95 },
                    { transform: `translateY(${target - at.top}px) scale(0.96)`, transformOrigin: '50% 0', opacity: 0 }],
            duration, { easing: ease, fill: 'forwards' });
        }).filter(Boolean);
        // A picture carried into a later gesture is that gesture's to clear.
        const clear = () => { holder.remove(); pictureLayers.delete(holder);
            if (frame) win?.cancelAnimationFrame?.(frame);
            for (const item of leaving) {
                if (item.holder !== holder) continue;
                flying.delete(item);
                if (item.el.__deckGhost === item.clone) item.el.__deckGhost = null;
            } };
        if (anims.length) Promise.allSettled(anims.map((animation) => animation.finished)).then(clear);
        else clear();
        return anims;
    }

    // The ledges slide in under the front card as cards tucking back behind it: each from the width and place of the
    // level above it (the front card itself for the first), on the sheet curve.
    function settleLedges(front, duration, width = front.getBoundingClientRect().width || 1, ease = timing().ease) {
        const shown = Number(front.dataset.deckEdges || 0);
        const played = [];
        for (const ledge of front.querySelectorAll(':scope > .chat-relay-ledge')) {
            const level = Number(ledge.dataset.level || 1);
            if (level > shown) continue;
            const wider = (width - (level - 1) * 2 * LEDGE_INSET) / Math.max(1, width - level * 2 * LEDGE_INSET);
            played.push(play(ledge, [{ transform: `translateY(-${LEDGE_DROP}px) scaleX(${wider})`, opacity: 0 },
                { transform: 'none', opacity: 1 }], duration, { easing: ease }));
        }
        return played;
    }

    // Where the reader is once a stack fans out at the bottom of a room (owner question 6, A): a column that does not
    // fit, whose first card would stand above the read band, asks the room to place that card under the header (the
    // room's own navigation, which the reader's next gesture supersedes like a quote jump); folding asks for the
    // front card back, or for the newest message when the reader was following it. A column that fits asks nothing.
    // Option B is "the screen stays": return at once here.
    function placeColumn(run, open, following) {
        if (!place || typeof feed.getBoundingClientRect !== 'function') return;
        const first = run[0], front = run[run.length - 1];
        const box = feed.getBoundingClientRect();
        const top = box.top + clearance();
        const bottom = band ? band().bottom : box.bottom;
        if (open) {
            const head = first.getBoundingClientRect().top;
            const fits = front.getBoundingClientRect().bottom - head <= bottom - top;
            if (fits || head >= top) return;
            place(first);
            front.__relayPlaced = { following };
            return;
        }
        // The placement rides the card that was in front when the column opened; a note that arrived meanwhile is the
        // front now, and the reader it was following for comes back to it.
        const holder = run.find((bubble) => bubble.__relayPlaced);
        const placed = holder?.__relayPlaced;
        if (!placed) return;
        delete holder.__relayPlaced;
        const card = front.getBoundingClientRect();
        if (placed.following) place(front, { follow: true });
        else if (card.top < top || card.bottom > bottom) place(front);
    }

    /* ---- the feed ------------------------------------------------------------------------------------------------ */
    // Runs of consecutive notes and clean completed background cards in feed order: hidden, chrome, ephemeral, and
    // typing rows are transparent, any other row ends a run. The presence of the owner's words never splits a run.
    function runs() {
        const out = [];
        let run = [];
        const flush = () => { if (run.length) out.push(run); run = []; };
        for (const el of [...feed.children]) {
            if (transparent(el)) continue;
            if (isMember(el)) {
                run.push(el);
            } else flush();
        }
        flush();
        return out;
    }

    // A note arriving live lands at the newest end: no visible row after it.
    const atNewest = (bubble) => {
        for (let el = bubble.nextElementSibling; el; el = el.nextElementSibling) if (!transparent(el)) return false;
        return true;
    };

    function reconcile() {
        scheduled = false;
        if (destroyed) return;
        const arrived = [...fresh].filter((bubble) => bubble.parentElement === feed);
        fresh.clear();
        const stale = [...feed.children].filter((el) => el.__bgDeckCard && !isBgCard(el));
        const active = runs();
        // A group whose members all left the feed still leaves its head to release.
        if (!active.length && !stale.length && !heads.size) { settled = true; return; }
        // One note landing at the newest end of a room already drawn is an arrival; a history page is not.
        const live = settled && arrived.length === 1 && atNewest(arrived[0]) ? arrived[0] : null;
        settled = true;
        onDomWrite(() => {
            let changed = false;
            const topVisible = firstVisible();
            const claimed = new Set();
            for (const el of stale) changed = undressCard(el) || changed;
            for (const run of active) {
                // A deck stays open while any member was open, or while a visible member (singleton or exposed
                // front card/note being actively read or interacted with) would be tucked; Show less keeps it shut.
                const open = run.length > 1 && run.some((el, i) => el.__relayOpen
                    || ((!el.dataset.deck || (el.dataset.deck === 'closed' && el.dataset.deckTucked !== '1' && i < run.length - 1))
                        && memberBusy(el)));
                changed = paint(run, open, topVisible, claimed) || changed;
            }
            for (const head of [...heads]) {
                if (claimed.has(head)) continue;
                heads.delete(head);
                const card = head.parentElement, had = head === doc?.activeElement;
                head.remove();
                // A group a row split into cards on their own: the keyboard stays with the card its head lay in.
                if (had && card?.parentElement === feed) {
                    const run = card.__relayRun || [card];
                    takeFocus(deckControl(run, card.dataset.deck === 'open'), card.dataset.deckTucked === '1' ? run[run.length - 1] : card);
                }
                changed = true;
            }
            return changed;
        });
        if (!live) return;
        // A new note slides in from the side its room lies on (Main to the left of a Project panel, a Project to the
        // right of Main) and lands on the front; the card it covers settles behind it as a ledge.
        const { open, ease } = timing();
        const fromRight = live.__relayNote.note.kind === 'project' && inMain;
        play(live, [{ transform: `translateX(${fromRight ? 24 : -24}px)`, opacity: 0 }, { transform: 'none', opacity: 1 }], open, { easing: ease });
        if (live.dataset.deck === 'closed') settleLedges(live, open);
    }

    function schedule() {
        if (scheduled || destroyed) return;
        scheduled = true;
        queueMicrotask(reconcile);
    }

    /* ---- Main's group folds on a press outside it and on Escape --------------------------------------------------- */
    // Any plain press outside an open group folds it, as a popover does, and still reaches what it pressed: nothing here
    // stops or prevents it, and the row pressed holds its place on the screen. A press that ends a selection, closes a
    // menu or a dialog, drags, or comes from the keyboard folds nothing, nor does a quote's or a row link's jump: its
    // own navigation lands its row in sight, in a group or past one, until the next plain press. Read ownership before
    // the press moves focus, then fold only the groups that were already open, after the click has reached its target.
    // A press on the feed while it glides holds the gesture where it is drawn until the press ends, as a finger stops a
    // moving list: what it pressed stays under it and acts there, and the fold it asks for sets out from there.
    let press = null, foldTimer = 0, caught = null, letGoTimer = 0, upFrame = 0;
    const ownedKeys = new WeakSet();
    const playing = () => [...motions, ...[...pictureLayers].flatMap((holder) => holder.getAnimations?.({ subtree: true }) || [])]
        .filter((animation) => animation.playState === 'running' || animation.playState === 'paused');
    function hold() {
        const all = playing();
        if (!all.length) return;
        for (const frame of frameStarts) doc.defaultView?.cancelAnimationFrame?.(frame);
        frameStarts.clear();
        // A pause lands on the next frame; pinned to the time last drawn, the row stays exactly under the press.
        for (const animation of all) { animation.pause(); if (animation.currentTime != null) animation.currentTime = animation.currentTime; }
        caught = all;
    }
    function letGo() {
        const all = caught;
        caught = null;
        clearTimeout(letGoTimer);
        if (upFrame) doc.defaultView?.cancelAnimationFrame?.(upFrame);
        upFrame = 0;
        for (const animation of all || []) if (animation.playState === 'paused' && animation.effect?.target?.isConnected) animation.play();
    }
    const JUMPS = '.chat-quote-main, .chat-quote-excerpt-body > .chat-quote-text, .chat-quote-excerpt-body > .chat-quote-thumb, [data-row-link]';
    // Only what is drawn owns a press (a hidden menu, capsule strip or disclosure owns nothing).
    const drawnNow = (el) => Boolean(el.getClientRects?.().length) && !el.closest?.('[inert]');
    const popupShown = () => [...(doc?.querySelectorAll?.(BLOCKING_SELECTOR) || [])].some(drawnNow);
    const capsuleShown = () => [...(doc?.querySelectorAll?.('.chat-capsule[data-open="true"]') || [])].some(drawnNow);
    const selected = () => String(doc?.getSelection?.() || '');
    const roomPresent = () => present() && feed.isConnected && Boolean(feed.getClientRects?.().length);
    const roomInert = () => Boolean(feed.closest?.('[inert]'));
    const roomShown = () => roomPresent() && !roomInert();
    const openGroups = () => [...heads].filter((head) => head.isConnected && head.__deckRun?.[0]?.dataset.deck === 'open');
    const holds = (head, target) => Boolean(target && (head.contains(target) || head.__deckRun.some((el) => el.contains(target))));
    function protects(el) {
        if (el.dataset?.rowPress || el.dataset?.rowMenuOpen === '1') return true;
        if (selectionTouches(doc?.getSelection?.(), el)) return true;
        const active = doc?.activeElement;
        if (active && el.contains(active) && active.matches?.(FIELD_SELECTOR)) return true;
        if (isNote(el) && el.dataset.raw === '1' && !el.__relayFoldedRaw) return true;
        if (el.dataset?.expanded === '1') return true;
        return [...(el.querySelectorAll?.('details[open], [aria-expanded="true"]:not(.chat-relay-act):not(.chat-deck-head)') || [])].some(drawnNow);
    }
    function onPressStart(event) {
        letGo();
        press = null;
        if (event.button !== 0 || event.isPrimary === false || !roomShown() || popupShown() || capsuleShown() || selected()) return;
        const layers = shellLayers(), layer = layers?.get(layers.top());
        if (layer?.el?.contains(event.target)) return;
        if (feed.contains(event.target)) hold();
        // A drawn map (its rows, its list, its way back) and a Team door only navigate: their presses fold no group.
        const members = !heads.size
            || event.target.closest?.(`.project-panel-backdrop, .nav-drawer-backdrop, .chat-find, .chat-quote--composer, .task-map, [data-team], ${JUMPS}`) ? []
            : openGroups().filter((head) => !holds(head, event.target) && !head.__deckRun.some(protects))
                .flatMap((head) => head.__deckRun);
        if (members.length || caught) press = { id: event.pointerId, x: event.clientX, y: event.clientY, members, row: feedRow(event.target) };
    }
    const moved = (event, start) => Math.hypot(event.clientX - start.x, event.clientY - start.y) > 8;
    // A press that becomes a scroll or a drag lets go, as does one whose button went up where the page did not hear it
    // (the pointer is back with no button held, or the window lost the focus).
    const onPressMove = (event) => {
        if (press?.id === event.pointerId && (moved(event, press) || event.buttons === 0)) { press = null; letGo(); }
    };
    // A press no click ends (its target went, a drag began elsewhere) lets go once a frame has passed.
    const onPressUp = (event) => {
        if (!caught || press?.id !== event.pointerId || upFrame) return;
        upFrame = doc.defaultView?.requestAnimationFrame?.(() => { upFrame = 0; letGoTimer = setTimeout(letGo, 0); }) || 0;
        if (!upFrame) letGoTimer = setTimeout(letGo, 0);
    };
    // The press owns one gesture. A group the click itself opens or folds takes the press's folds into its own write
    // (takePressFolds), so nothing ends the motion it starts; otherwise they fold together once the click is done.
    let pressFolds = null;
    function takePressFolds(run) {
        const pending = pressFolds;
        pressFolds = null;
        clearTimeout(foldTimer);
        // The click may insert a dated row and split a group before the fold. Follow its members, not the reused head.
        const current = new Set(pending?.members.map((el) => el.parentElement === feed ? el.__deckHead : null));
        return [...current].filter((head) => head?.isConnected && head.__deckRun[0].dataset.deck === 'open'
            && !run.includes(head.__deckRun[0]) && !holds(head, pending.target) && !head.__deckRun.some(protects))
            .map((head) => head.__deckRun);
    }
    const feedRow = (el) => {
        let row = el;
        while (row && row.parentElement !== feed) row = row.parentElement;
        return row && !transparent(row) ? row : null;
    };
    function onPressOutside(event) {
        const started = press;
        press = null;
        clearTimeout(letGoTimer);
        if (upFrame) doc.defaultView?.cancelAnimationFrame?.(upFrame);
        upFrame = 0;
        if (started?.members.length && event.button === 0 && event.detail !== 0 && !moved(event, started)) {
            // The row pressed (held under the press while it glided), else the one the click reached.
            const row = started.row?.isConnected ? started.row : feedRow(event.composedPath().find((el) => el.parentElement === feed));
            // Read as the click is dispatched: a navigation its target makes (the waiting pill's landing) claims a new one.
            const generation = reading?.()?.generation;
            pressFolds = { members: started.members, target: event.target };
            // Capture observes clicks that stop propagation at their target, but a new task (not a microtask) lets the
            // full native dispatch and its default focus/action finish before the viewport write moves the target.
            clearTimeout(foldTimer);
            foldTimer = setTimeout(() => {
                const runs = takePressFolds([]);
                // A room the press took off the screen (another page, a room over it) folds at once where it lies: the
                // place it keeps for the reader's return and the focus of what is shown now stay as they are. A room a
                // menu, a dialog or a layer covers keeps the group for what the press opened.
                // A hidden window is not a navigation away from its room.
                if (!runs.length || doc?.hidden) return;
                const left = !roomPresent();
                if (!left && (roomInert() || popupShown() || selected())) return;
                // The view belongs to what the click placed: the row its navigation landed (the focus), else the rows in
                // sight; a plain press holds the row pressed.
                const navigated = !left && generation !== reading?.()?.generation;
                const focused = navigated ? feedRow(doc?.activeElement) : null;
                const tucking = new Set(runs.flatMap((group) => group.slice(0, -1)));
                const keep = left ? null : focused && !tucking.has(focused) && shows(focused.getBoundingClientRect(), readBand()) ? focused
                    : navigated ? steadyRow(runs) : row && !tucking.has(row) ? row : keepFor(runs[0]);
                setOpen(runs[0], false, { auto: true, keep, also: runs.slice(1) });
            }, 0);
        }
        if (caught) letGoTimer = setTimeout(letGo, 0);  // after the click and the fold it owes
    }
    const dropPress = () => { press = null; letGo(); };
    // Escape folds the group that holds the focus, else the one opened last; a field keeps its own Escape, and a menu, a
    // dialog or a layer above the room takes the key first (read as the key went down, before they close). What keeps a
    // group open against a press keeps it against Escape (a full note or another drawn disclosure in it, a field in
    // use, a selection). A group the reader left (out of sight, the keyboard elsewhere) folds where it lies, and the
    // view stays.
    function onKeyStart(event) {
        if (event.key === 'Escape' && heads.size
            && (!roomShown() || popupShown() || capsuleShown() || shellLayers()?.size() || selected())) ownedKeys.add(event);
    }
    function onKey(event) {
        if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing || ownedKeys.has(event) || !heads.size || !roomShown()) return;
        const at = doc?.activeElement;
        if (at?.matches?.(FIELD_SELECTOR)) return;
        const groups = openGroups();
        if (!groups.length) return;
        const head = groups.find((group) => holds(group, at)) || groups.reduce((a, b) => (b.__openedAt > a.__openedAt ? b : a));
        const run = head.__deckRun;
        if (run.some(protects)) return;
        event.preventDefault();
        setOpen(run, false, holds(head, at) || inSight(run) ? { keep: keepFor(run, true) } : { auto: true });
    }
    if (grouped && doc?.addEventListener) {
        doc.addEventListener('pointerdown', onPressStart, true);
        doc.addEventListener('pointermove', onPressMove, true);
        doc.addEventListener('pointerup', onPressUp, true);
        doc.addEventListener('pointercancel', dropPress, true);
        doc.defaultView?.addEventListener?.('blur', dropPress);
        doc.addEventListener('click', onPressOutside, true);
        doc.addEventListener('keydown', onKeyStart, true);
        doc.addEventListener('keydown', onKey);
    }

    // A row inserted, removed, or changing its background-foldable or history-edge state changes the runs.
    const watcher = typeof MutationObserver === 'function' ? new MutationObserver((records) => {
        if (records.some((m) => m.target === feed || m.target?.parentElement === feed
            || m.target?.parentElement?.classList?.contains?.('chat-load-older'))) schedule();
    }) : null;
    watcher?.observe(feed, { childList: true, subtree: true, attributes: true,
        attributeFilter: ['data-bg-foldable', 'data-portal', 'hidden'] });

    return {
        /** `row` is the history row or live frame. `quoted` counts owner words for the blue mark; `hasPanel` can
         * also name a submitted form with no owner words. The bubble lands already dressed and then joins its deck. */
        adopt(bubble, row, quoted, hasPanel = Boolean(quoted)) {
            if (!bubble || !row || bubble.__relayNote) return;
            const note = noteOf(row, Boolean(quoted), hasPanel, bubble);
            bubble.__relayNote = { note };
            dress(bubble, note);
            fresh.add(bubble);
            schedule();
        },
        schedule,
        /** A jump to a tucked member (or any line inside it) opens its deck first, so the landing node shows; else null.
         * A gesture under way ends first, where it is drawn, so every jump lands on rows at rest. */
        surface(target) {
            if (motions.size || pictureLayers.size) onDomWrite(() => { settle(); return true; });
            const member = target?.closest?.('[data-deck-tucked="1"]')
                || (target?.dataset?.deckTucked === '1' ? target : null);
            if (!member || !member.__relayRun) return null;
            setOpen(member.__relayRun, true, { instant: true });
            return target;
        },
        destroy() {
            destroyed = true;
            watcher?.disconnect();
            if (grouped && doc?.removeEventListener) {
                doc.removeEventListener('pointerdown', onPressStart, true);
                doc.removeEventListener('pointermove', onPressMove, true);
                doc.removeEventListener('pointerup', onPressUp, true);
                doc.removeEventListener('pointercancel', dropPress, true);
                doc.defaultView?.removeEventListener?.('blur', dropPress);
                doc.removeEventListener('click', onPressOutside, true);
                doc.removeEventListener('keydown', onKeyStart, true);
                doc.removeEventListener('keydown', onKey);
            }
            clearTimeout(foldTimer);
            for (const frame of frameStarts) doc.defaultView.cancelAnimationFrame(frame);
            frameStarts.clear();
            settle();
            for (const animation of motions) animation.cancel();
            motions.clear();
            for (const head of heads) head.remove();
            heads.clear();
            lookup.abort();
            rooms.clear();
            fresh.clear();
        },
    };
}
