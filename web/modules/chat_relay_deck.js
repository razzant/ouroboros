// Notes between works (DESIGN "Replies"): a relay row's bubble is the note card itself and keeps its row (address,
// history identity, actions, reading anchors). Its head is an address, sender → receiver · time, so a reader sees at
// once that this is not a reply and which room wrote to which. Consecutive notes lie as one stack the way grouped
// notifications do: the newest card in front, up to two older cards peeking BELOW it as ledges inside the card's own
// box, ordinary air above and below; a blue mark names the tucked cards with the owner's words. The capsule `N notes`
// fans the stack downward into a column and `Show less` on the column's first card folds it, while one more / less
// control opens a card's note as written and all its quotations together inside a stable-viewport write.
import { fmt, tr } from './i18n.js';
import { formatMsgTime } from './utils.js';
import { fitText, fullText } from './text_fit.js';
import { motionMs, reducedMotion } from './motion.js';
import { projectReference } from './project_reference.js';
import { fetchJson } from './api_client.js';
import { RELAY_CARD_LINES } from './chat_reply_quote.js';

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
 * stack beside relay notes in the same chronological run. `onDomWrite` is the room's stable-viewport seam: every change
 * that moves heights runs inside it. `reading()` is the room's reading-position owner, `clearance()` the height of what
 * covers the feed's top, `band()` the part of the feed a reader sees (its bottom is the composer's top where the composer
 * is drawn over the feed), `place(row, { follow })` the room's one explicit placement of a row under its header (or its
 * return to the newest message), and `hasOlderHistory()` whether older history remains above the loaded page (`+`).
 */
export function createRelayDecks({ feed, chatId = 0, onDomWrite = (write) => write(), formatTime = formatMsgTime,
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
            const run = card.__relayRun || [card];
            const open = card.dataset.deck === 'open';
            if (event.target?.closest?.('.chat-relay-act')) {
                event.stopPropagation();
                setOpen(run, !open);
                return;
            }
            // Doors vs. Containers (DESIGN): a closed stack opens on face press; an open card's body stays plain text.
            if (run.length > 1 && !open
                && !event.target?.closest?.('button, a, .chat-quote, .chat-live-doors, .chat-message-actions')
                && !String(globalThis.document?.getSelection?.() || '')) {
                setOpen(run, true);
            }
        });
        return card.__bgDeckCard;
    }

    function undressCard(card) {
        if (!card?.__bgDeckCard) return false;
        const had = Boolean(card.dataset.deck || card.dataset.deckTucked || card.dataset.deckEdges || card.dataset.deckFirst);
        setData(card, 'deck', null);
        setData(card, 'deckTucked', null);
        setData(card, 'deckEdges', null);
        setData(card, 'deckFirst', null);
        setData(card, 'deckSpan', null);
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
    const play = (el, frames, duration, { delay = 0, easing = '' } = {}) => {
        if (!el || typeof el.animate !== 'function' || !duration) return null;
        let keyframes = frames;
        if (reducedMotion()) {
            keyframes = frames.filter((frame) => 'opacity' in frame).map(({ opacity }) => ({ opacity }));
            duration = motionMs('--motion-fade');
            delay = 0;
            if (keyframes.length < 2 || !duration) return null;
        }
        try { return el.animate(keyframes, { duration, delay, easing: easing || timing().ease, fill: 'backwards' }); } catch { return null; }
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
    function paint(run, open, topVisible = firstVisible()) {
        const n = run.length;
        const deck = n > 1;
        const closed = deck && !open;
        const relayOnly = run.every(isNote);
        const atTopEdge = closed && !relayOnly && Boolean(hasOlderHistory?.()) && topVisible === run[0];
        const quoted = closed ? run.slice(0, -1).filter((el) => isNote(el) && el.__relayNote.note.quoted).length : 0;
        const span = closed ? range(run) : '';
        const noteRun = run.filter(isNote);
        const frontNote = isNote(run[n - 1]);
        const extraRooms = closed && frontNote && noteRun.length > 1
            ? new Set(noteRun.map((el) => el.__relayNote.note.room)).size - 1 : 0;
        const works = closed && inMain && frontNote && noteRun.length > 1 ? worksOf(noteRun) : null;
        const held = run.find((el) => actOf(el) && actOf(el) === globalThis.document?.activeElement);
        let changed = false;
        run.forEach((el, i) => {
            const front = i === n - 1;
            const noteMember = isNote(el);
            if (!noteMember) dressCard(el);
            el.__relayRun = run;
            if (deck) el.__relayOpen = open;  // a member split off on its own keeps its deck's intent for a later join
            const key = [n, i, deck && open ? 1 : 0, noteMember ? el.dataset.raw : 'c', relayOnly ? 1 : 0,
                atTopEdge ? 1 : 0, quoted, span, extraRooms, works ? `${works.works}/${works.shared}` : ''].join('|');
            if (el.__relayPainted === key) return;
            el.__relayPainted = key;
            changed = true;
            const tucked = closed && !front;
            setData(el, 'deck', deck ? (open ? 'open' : 'closed') : null);
            setData(el, 'deckTucked', tucked ? '1' : null);
            setData(el, 'deckEdges', closed && front ? Math.min(n - 1, EDGES) : null);
            setData(el, 'deckFirst', deck && open && i === 0 ? '1' : null);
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
                } else if (deck && open && i === 0) {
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
        // A focused control that left its card (an older member became the column's first card) follows the deck's one
        // control, so the keyboard reader is not dropped on the page.
        if (held && actOf(held)?.hidden) actOf(open ? run[0] : run[n - 1])?.focus({ preventScroll: true });
        return changed;
    }

    /* ---- presses ---------------------------------------------------------------------------------------------------- */
    function onPress(bubble, event) {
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
    // The new heights land at once inside one viewport write; then the cards move by position and opacity. Fanning
    // out, the front card glides from where the stack lay to its place at the column's end (only when that is above:
    // a card never starts below its place, since moving content would reach past the feed's end and a write in the
    // meantime would read the reader as having left the newest message) and the older cards emerge from the stack's
    // place behind it. Folding, no card travels: only the ledges settle under the front card.
    function setOpen(run, open, { instant = false } = {}) {
        if (run.length < 2) return;
        if (!open) for (const el of run) if (isNote(el) && el.dataset.raw === '1') el.__relayFoldedRaw = true;
        const front = run[run.length - 1];
        const before = front.getBoundingClientRect();
        const scrolled = feed.scrollTop || 0;
        const following = Boolean(reading?.()?.stick);
        onDomWrite(() => { paint(run, open); return true; });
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

    // The ledges slide in under the front card as cards tucking back behind it: each from the width and place of the
    // level above it (the front card itself for the first), on the sheet curve.
    function settleLedges(front, duration) {
        const width = front.getBoundingClientRect().width || 1;
        const shown = Number(front.dataset.deckEdges || 0);
        for (const ledge of front.querySelectorAll(':scope > .chat-relay-ledge')) {
            const level = Number(ledge.dataset.level || 1);
            if (level > shown) continue;
            const wider = (width - (level - 1) * 2 * LEDGE_INSET) / Math.max(1, width - level * 2 * LEDGE_INSET);
            play(ledge, [{ transform: `translateY(-${LEDGE_DROP}px) scaleX(${wider})`, opacity: 0 }, { transform: 'none', opacity: 1 }],
                duration, { easing: timing().ease });
        }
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
        if (!active.length && !stale.length) { settled = true; return; }
        // One note landing at the newest end of a room already drawn is an arrival; a history page is not.
        const live = settled && arrived.length === 1 && atNewest(arrived[0]) ? arrived[0] : null;
        settled = true;
        onDomWrite(() => {
            let changed = false;
            const topVisible = firstVisible();
            for (const el of stale) changed = undressCard(el) || changed;
            for (const run of active) {
                // A deck stays open while any member was open, or while a visible member (singleton or exposed
                // front card/note being actively read or interacted with) would be tucked; Show less keeps it shut.
                const open = run.length > 1 && run.some((el, i) => el.__relayOpen
                    || ((!el.dataset.deck || (el.dataset.deck === 'closed' && el.dataset.deckTucked !== '1' && i < run.length - 1))
                        && memberBusy(el)));
                changed = paint(run, open, topVisible) || changed;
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
        /** A jump to a tucked member (or any line inside it) opens its deck first, so the landing node shows; else null. */
        surface(target) {
            const member = target?.closest?.('[data-deck-tucked="1"]')
                || (target?.dataset?.deckTucked === '1' ? target : null);
            if (!member || !member.__relayRun) return null;
            setOpen(member.__relayRun, true, { instant: true });
            return target;
        },
        destroy() {
            destroyed = true;
            watcher?.disconnect();
            lookup.abort();
            rooms.clear();
            fresh.clear();
        },
    };
}
