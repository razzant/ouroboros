// A work's earlier message in Main (docs/DESIGN.md "One message in two rooms"). Once the same work has said something
// newer below it and the owner has written in Main since, the message stands as one line in its own place: when, which
// Project, its first words. The line and the message are one row, the same bubble with its address, history identity,
// actions and reading anchors: its one button is the line while the message is folded and its caret while it is open.
//
// `landed(row)` hears each row as it takes its place in the feed and keeps an account per work, never a pass over the
// feed: the place of a work's newest word, the place of the owner's last message, and the messages whose folding still
// waits for one of them. Both places outlive the rows that gave them: a page let go takes back nothing the reader saw.
// A row no frame has painted folds where it lands, inside the write that draws it; one he may have seen folds at the
// feed's rest, out of his sight.
import { askedWords } from './message_actions.js';
import { historyNodeIsHeld } from './chat_history_replay.js';
import { openedNow } from './chat_relay_deck.js';
import { replyLine } from './chat_reply_quote.js';
import { compareTimelineOrder } from './chat_timeline_order.js';
import { play, sheetTiming } from './motion.js';

const NOTICE = 'main_notice';  // what a work writes to the owner in Main; its ending there never folds
const WORDS = new Set([NOTICE, 'project_completion_summary']);
const DRAWN = '.md-mermaid, .md-chart';  // a message that draws a picture stays whole
const BAR_GAP = 4;

const placeOf = ({ dataset: { ts, tsTail, historySource, historyOffset } }) => ({ ts, tsTail, historySource, historyOffset });
const below = (place, other) => Boolean(place) && (!other || compareTimelineOrder(place, other) > 0);
const part = (tag, className) => Object.assign(document.createElement(tag), { className });

/**
 * One per Main feed (chat_reply.js). `reading()` is the room's reading-position owner; `kin(id)` the other attempts the
 * page knows to be the same work (Continue); `replying()` the address of the message he is answering now; `view()` the
 * part of the feed he sees (its top under the bar, its bottom above the composer); `follow()` returns him to the newest
 * message.
 */
export function createEarlierWords({ feed, reading, kin = () => [], replying = () => '', view, follow = () => {} }) {
    const works = new Map();      // each attempt's task id → its work's one account: { newest, last }
    const waiting = new Set();    // messages a newer word follows, still under his last message
    const due = new Set();        // messages that fold once out of his sight
    const known = new WeakSet(), unpainted = new Set();
    const lines = new WeakMap();  // a row → its button
    let answered = null;          // where his last message stands
    let open = null, openedAt = 0;
    let followed = null;          // he followed the newest message until he opened this one: whether he has not moved since

    // One work, whichever attempts the page knows: accounts it could not tie before join here.
    function workOf(id) {
        const attempts = [id, ...kin(id)].filter(Boolean);
        const [work = { newest: null, last: new Set() }, ...others] = new Set(attempts.map((task) => works.get(task)).filter(Boolean));
        for (const other of others) {
            for (const row of other.last) work.last.add(row);
            if (below(other.newest, work.newest)) work.newest = other.newest;
            for (const [task, account] of works) if (account === other) works.set(task, work);
        }
        for (const task of attempts) works.set(task, work);
        return work;
    }

    // A message stops being its work's last word once; from then on only his own next message decides.
    function settle(work) {
        for (const row of work.last) {
            if (!below(work.newest, row.dataset)) continue;
            work.last.delete(row);
            weigh(row);
        }
    }

    function weigh(row) {
        if (!below(answered, row.dataset)) { waiting.add(row); return; }
        waiting.delete(row);
        if (unpainted.has(row) && !held(row)) reading().mutate(() => { fold(row); return true; });
        else { due.add(row); reading().whenResting(leave); }
    }

    // What he does with a message, open or not: he answers it, or it is read aloud (its Stop is here).
    const used = (row) => (row.dataset.rowAddress && row.dataset.rowAddress === replying())
        || Boolean(row.querySelector('.chat-message-action[aria-pressed="true"]'));
    const held = (row) => historyNodeIsHeld(row) || used(row);

    function leave() {
        let room = 0;
        const rows = [...due].filter((row) => {
            const takes = room + (row.offsetHeight || 0);
            if (held(row) || !reading().unseen(row, takes)) return false;
            room = takes;
            return true;
        });
        if (rows.length) reading().mutate(() => { rows.forEach(fold); return true; });
        return !due.size;
    }

    function fold(row) {
        due.delete(row);
        shut(row);
    }

    /* ---- the line ------------------------------------------------------------------------------------------------ */
    function lineOf(row) {
        if (lines.has(row)) return lines.get(row);
        const line = part('button', 'chat-earlier-line ui-hit-area');
        line.type = 'button';
        line.append(part('span', 'chat-earlier-time'), part('span', 'chat-earlier-dot'), part('span', 'chat-earlier-name'),
            part('span', 'chat-earlier-words'), part('span', 'ui-caret'));
        line.addEventListener('click', () => turn(open === row ? null : row, row));
        lines.set(row, line);
        row.prepend(line);
        return line;
    }

    // Its words are the row's own: its time, its Project's (or place's) name as its reference says it, its first words.
    function say(row) {
        const line = lineOf(row), [time, dot, name, words] = line.children;
        const project = row.querySelector('.chat-live-project-name'), place = row.querySelector('[data-contact-source]');
        time.textContent = row.querySelector('.msg-time')?.textContent.trim() || '';
        name.textContent = (project || place)?.textContent.trim() || 'Ouroboros';
        if (project) delete dot.dataset.own; else dot.dataset.own = '1';
        words.textContent = replyLine(askedWords(row.querySelector('.message')).replace(/\s+/g, ' '));
        line.setAttribute('aria-label', `${time.textContent}, ${name.textContent}. ${words.textContent}`);
        return line;
    }

    function shut(row) {
        const line = say(row), active = row.ownerDocument.activeElement;
        row.classList.add('chat-earlier', 'is-folded');  // `is-folded`: its words are not shown (read_ahead.js)
        line.setAttribute('aria-expanded', 'false');
        if (open === row) open = null;
        if (active !== line && row.contains(active)) line.focus({ preventScroll: true });
    }

    function show(row) {
        row.classList.remove('is-folded');
        lines.get(row).setAttribute('aria-expanded', 'true');
        open = row;
        openedAt = openedNow();
    }

    // He reads this one now, not the newest message; shutting it where it stands takes him back, unless he moved on.
    function stay(position) {
        const following = position.stick || followed?.();
        const still = position.claim();
        position.stick = false;
        followed = following ? still : null;
    }

    // The rows near the view, outward from `row`, as they are drawn.
    function near(row, { top, bottom }) {
        const far = bottom - top, boxes = new Map();
        for (const step of ['previousElementSibling', 'nextElementSibling']) {
            for (let el = row; el; el = el[step]) {
                const box = el.getBoundingClientRect();
                if (!box.height) continue;
                boxes.set(el, box);
                if (box.bottom < top - far || box.top > bottom + far) break;
            }
        }
        return boxes;
    }

    // The height lands at once, inside the write; the rows around ride to their new places as a group of notes does, and
    // what changed fades in where it stands. A row not read before sets out as its neighbour does, and none rides past
    // the content's end, which would grow it.
    function ride(was, now, changed, duration) {
        const end = feed.getBoundingClientRect().top + feed.scrollHeight - feed.scrollTop;
        let way = 0;
        const ways = [...now].map(([el, box]) => {
            if (was.has(el)) way = was.get(el).top - box.top;
            return [el, Math.min(way, end - box.bottom)];
        });
        for (const [el, by] of ways) {
            const from = { transform: `translateY(${by}px)` };
            if (changed.includes(el)) play(el, [{ ...from, opacity: 0 }, { transform: 'none', opacity: 1 }], duration);
            else if (Math.abs(by) >= 0.5) play(el, [from, { transform: 'none' }], duration);
        }
    }

    // One write for both: what stood open folds as another opens. `keep`, the row pressed, holds its place; a message
    // shut from its middle leaves its line at the top of what he sees.
    function turn(next, keep = null) {
        const prior = open, position = reading();
        if (prior === next) return;
        const sight = view(), box = keep?.getBoundingClientRect();
        const pressed = Boolean(box) && box.bottom > sight.top && box.top < sight.bottom;
        const was = pressed ? near(keep, sight) : null;
        if (next && pressed && position.stick) stay(position);
        position.mutate(() => {
            if (prior) shut(prior);
            if (next) show(next);
            return true;
        }, pressed ? { keep, keepViewportTop: keep === prior ? Math.max(box.top, sight.top + BAR_GAP) : box.top } : undefined);
        if (!next) {
            const back = keep === prior && followed?.();
            followed = null;
            if (back) follow();
        } else if (pressed) {
            // Near the composer the message rises to be read whole, and never past the bar.
            const { top, bottom } = next.getBoundingClientRect(), by = Math.min(Math.max(0, bottom - sight.bottom), top - sight.top);
            if (Math.abs(by) > 1) {
                stay(position);
                feed.scrollTop += by;
                position.scroll();
                position.remember(true);
            }
        }
        if (was) ride(was, near(keep, sight), [prior, next], sheetTiming()[next ? 'open' : 'close']);
    }

    const isLine = (row) => Boolean(row && lines.has(row) && row.classList.contains('is-folded'));

    return {
        landed(row) {
            if (!row?.classList?.contains('chat-bubble')) return;
            const { taskId, systemType, rowAddress, historyId, declaredAuthor } = row.dataset;
            if (row.classList.contains('user')) {
                // A program's letter is no word of his, nor is a message the host has not saved.
                if (declaredAuthor || !(rowAddress || historyId) || !below(row.dataset, answered)) return;
                answered = placeOf(row);
                for (const notice of [...waiting]) weigh(notice);
                return;
            }
            if (!taskId || !WORDS.has(systemType)) return;
            const work = workOf(taskId);
            if (!known.has(row)) {
                known.add(row);
                if (!unpainted.size) globalThis.requestAnimationFrame?.(() => unpainted.clear());
                unpainted.add(row);
                if (systemType === NOTICE && !row.querySelector(DRAWN)) work.last.add(row);
            }
            if (below(row.dataset, work.newest)) work.newest = placeOf(row);
            settle(work);
        },
        /** The page learned that `id` continues another work: what stood as two is one. */
        joined(id) {
            if (new Set([id, ...kin(id)].filter(Boolean).map((task) => works.get(task))).size > 1) settle(workOf(id));
        },
        /** He is back in Main: what waited for him to look away is a line at once. */
        back() {
            const rows = [...due].filter((row) => !held(row));
            if (rows.length) reading().mutate(() => { rows.forEach(fold); return true; });
        },
        /** A landing (a quote, a row link, search) opens the message it comes to before it lands. */
        surface(node) {
            let row = node;
            while (row && row.parentElement !== feed) row = row.parentElement;
            if (isLine(row)) turn(row);
        },
        /** Back to a place he read in a message he had open (`opened`, chat_render_batch.js): it opens before the landing. */
        reopen(anchor) {
            if (!anchor?.opened) return;
            const row = anchor.node?.isConnected ? anchor.node
                : [...feed.children].find((node) => node.dataset?.historyId === anchor.historyId);
            if (isLine(row)) turn(row);
        },
        /** What stands open now, for the press and the Escape that fold it (chat_relay_deck.js). */
        standing: () => (open && !used(open) ? { row: open, at: openedAt, fold: (keep) => turn(null, keep) } : null),
        release(row) {
            works.get(row?.dataset?.taskId)?.last.delete(row);
            for (const rows of [waiting, due, unpainted]) rows.delete(row);
            if (open === row) open = null;
        },
        /** The dictionary changed: a line's time is said again. */
        retranslate() {
            for (const line of feed.querySelectorAll('.chat-earlier-line')) say(line.parentElement);
        },
    };
}
