// docs/DESIGN.md "A work's earlier message in Main": once the same work has said something newer below it and the owner
// has written in Main since, the message stands as one line in its own place. The line and the message are one row, the
// same bubble with its address, history identity, actions and reading anchors; its one button is the line while the
// message is folded and its caret while it is open.
//
// The account is kept per work, never by a pass over the feed, and in places, which outlive the rows that gave them: a
// page let go takes back nothing they saw. A row no frame has painted folds inside the write that draws it; one they may
// have seen folds at the feed's rest, out of their sight.
import { askedWords } from './message_actions.js';
import { historyNodeIsHeld } from './chat_history_replay.js';
import { authorOf, replyLine } from './chat_reply_quote.js';
import { compareTimelineOrder } from './chat_timeline_order.js';
import { play, sheetTiming } from './motion.js';

const NOTICE = 'main_notice';  // what a work writes to the owner in Main; its ending there never folds
const WORDS = new Set([NOTICE, 'project_completion_summary']);
const DRAWN = '.md-mermaid, .md-chart';  // a message that draws a picture stays whole
const BAR_GAP = 4;

const placeOf = ({ dataset: { ts, tsTail, historySource, historyOffset } }) => ({ ts, tsTail, historySource, historyOffset });
const below = (place, other) => Boolean(place) && (!other || compareTimelineOrder(place, other) > 0);

/**
 * One per Main feed (chat_reply.js). `reading()` is the room's reading-position owner; `kin(id)` the other attempts the
 * page knows to be the same work (Continue); `answering(row)` whether they are answering that message now; `retained()` the
 * selection kept for them while another room is in front; `view()` the part of the feed they see: its top under the bar,
 * its bottom above the composer.
 */
export function createEarlierWords({ feed, reading, kin = () => [], answering = () => false, retained = () => null, view }) {
    const works = new Map();      // each attempt's task id → its work's account: its newest word's `place`, and that word's
                                  // `row` where it is a message that may fold one day
    const waiting = new Set();    // messages a newer word follows, still under the owner's last message
    const due = new Set();        // messages that fold once out of sight
    const unpainted = new Set();
    const lines = new WeakMap();  // a row → its button
    let answered = null;          // where the owner's last message stands
    let open = null, rides = [];

    // One work, whichever attempts the page knows: accounts it could not tie before join here, with every attempt they hold.
    function workOf(id) {
        const attempts = [id, ...kin(id)].filter(Boolean);
        const [work = {}, ...others] = new Set(attempts.map((task) => works.get(task)).filter(Boolean));
        if (others.length) for (const [task, account] of works) if (others.includes(account)) works.set(task, work);
        for (const task of attempts) works.set(task, work);
        for (const { place, row } of others) hear(work, place, row);
        return work;
    }

    function hear(work, place, row) {
        if (below(work.place, place)) {
            if (row) weigh(row);
            return;
        }
        const before = work.row;
        Object.assign(work, { place, row });
        if (before && below(place, before.dataset)) weigh(before);
    }

    // A message a newer word follows: above the owner's last message too, it becomes a line. Nobody holds what no frame has
    // shown, and asking (the selection) would lay the page out for every row that lands.
    function weigh(row) {
        if (!below(answered, row.dataset)) { waiting.add(row); return; }
        waiting.delete(row);
        if (unpainted.has(row) && !answering(row)) {
            reading().mutate(() => { shut(row); return true; });
            return;
        }
        due.add(row);
        reading().whenResting(leave);
    }

    function tidy(may = () => true) {
        const rows = [...due].filter((row) => !historyNodeIsHeld(row, undefined, retained()) && !answering(row) && may(row));
        if (rows.length) reading().mutate(() => { for (const row of rows) { due.delete(row); shut(row); } return true; });
    }

    function leave() {
        let room = 0;
        tidy((row) => {
            const takes = room + row.offsetHeight, unseen = reading().unseen(row, takes);
            if (unseen) room = takes;
            return unseen;
        });
        return !due.size;
    }

    /* ---- the line ------------------------------------------------------------------------------------------------ */
    function lineOf(row) {
        const line = document.createElement('button');
        line.type = 'button';
        line.className = 'chat-earlier-line btn btn-ghost';
        line.append(...['chat-earlier-time', 'chat-earlier-dot', 'chat-earlier-name', 'chat-earlier-words', 'ui-caret']
            .map((className) => Object.assign(document.createElement('span'), { className })));
        line.addEventListener('click', () => turn(open === row ? null : row, row));
        lines.set(row, line);
        row.prepend(line);
        return line;
    }

    // Its words are the row's own: its time, its Project's (or place's) name as its reference says it, its first words.
    function say(row) {
        const line = lines.get(row) || lineOf(row), [time, dot, name, words] = line.children;
        const project = row.querySelector('.chat-live-project-name'), place = row.querySelector('[data-contact-source]');
        time.textContent = row.querySelector('.msg-time')?.textContent.trim() || '';
        name.textContent = (project || place)?.textContent.trim() || authorOf('assistant');
        if (!project) dot.dataset.own = '1';
        words.textContent = replyLine(askedWords(row.querySelector('.message')).replace(/\s+/g, ' '));
        line.setAttribute('aria-label', `${time.textContent}, ${name.textContent}. ${words.textContent}`);
        return line;
    }

    function shut(row) {
        const line = say(row);
        row.classList.add('chat-earlier', 'is-folded');  // `is-folded`: its words are not shown (read_ahead.js)
        line.setAttribute('aria-expanded', 'false');
        if (row.contains(row.ownerDocument.activeElement)) line.focus({ preventScroll: true });
    }

    // Only one stands open.
    function swap(next) {
        if (open) shut(open);
        open = next;
        next?.classList.remove('is-folded');
        if (next) lines.get(next).setAttribute('aria-expanded', 'true');
        return true;
    }

    // The rows drawn within a view's height of what shows, and where.
    const near = ({ top, bottom }) => new Map([...feed.children].map((row) => [row, row.getBoundingClientRect()])
        .filter(([, box]) => box.height && box.bottom > 2 * top - bottom && box.top < 2 * bottom - top));

    // The owner's press. The row pressed (`keep`), else the message that folds, holds its place while it shows; one shut
    // from its middle leaves its line at the top of what shows. The height lands at once, inside the write; the rows
    // around ride to their new places, and what changed fades in.
    function turn(next, keep) {
        const prior = open, position = reading(), sight = view(), was = near(sight);
        const held = [keep, prior].find((row) => was.get(row)?.bottom > sight.top && was.get(row).top < sight.bottom);
        if (next) position.stick = false;  // this one is read now, not the newest
        position.mutate(() => {
            for (const ride of rides) ride?.cancel();
            return swap(next);
        }, held && { keep: held, keepViewportTop: Math.max(was.get(held).top, held === prior ? sight.top + BAR_GAP : -Infinity) });
        if (next) {
            // Near the composer it rises to be read whole, and never past the bar.
            const { top, bottom } = next.getBoundingClientRect(), by = Math.min(bottom - sight.bottom, top - sight.top);
            if (by > 1) position.mutate(() => true, { keep: next, keepViewportTop: top - by });
        } else if (position.nearBottom(2)) position.stick = true;  // at the very end the feed follows the newest again
        const ms = sheetTiming()[next ? 'open' : 'close'];
        rides = [...near(sight)].map(([row, { top }]) => {
            const by = was.has(row) ? was.get(row).top - top : 0;
            if (row === prior || row === next) return play(row, [{ opacity: 0 }, { opacity: 1 }], ms);
            return Math.abs(by) > 0.5 ? play(row, [{ transform: `translateY(${by}px)` }, { transform: 'none' }], ms) : null;
        });
    }

    return {
        /** A row took its place in the feed; `fresh`: this write draws it, no frame has shown it yet. */
        landed(row, fresh = false) {
            if (!row) return;
            const { taskId, systemType, rowAddress, historyId, declaredAuthor } = row.dataset;
            if (row.classList.contains('user')) {
                // A program's letter is no word of the owner's, nor is a message the host has not saved.
                if (declaredAuthor || !(rowAddress || historyId) || !below(row.dataset, answered)) return;
                answered = placeOf(row);
                for (const notice of waiting) weigh(notice);
            } else if (taskId && WORDS.has(systemType)) {
                if (fresh && !unpainted.size) globalThis.requestAnimationFrame?.(() => unpainted.clear());
                if (fresh) unpainted.add(row);
                hear(workOf(taskId), placeOf(row),
                    systemType === NOTICE && !lines.has(row) && !row.querySelector(DRAWN) ? row : null);
            }
        },
        /** The page learned that `id` continues another work: what stood as two is one. */
        joined: workOf,
        /** Main is shown again: what waited for them to look away is a line at once. */
        back: () => tidy(),
        /** A landing (a quote, a row link, search, the way back) opens the message it comes to before it lands. */
        surface(node) {
            let row = node;
            while (row && row.parentElement !== feed) row = row.parentElement;
            if (lines.has(row) && row !== open) reading().mutate(() => swap(row));
        },
        /** Opens a message where its line stands, as a press on the line does: no landing follows to place it. */
        unfold(row) { if (lines.has(row) && row !== open) turn(row, row); },
        /** What stands open now, for the press and the Escape that fold it (chat_relay_deck.js). */
        standing: () => (open && !answering(open) ? { row: open, fold: (keep) => turn(null, keep) } : null),
        release(row) {
            const work = works.get(row?.dataset?.taskId);
            if (work?.row === row) work.row = null;
            for (const rows of [waiting, due, unpainted]) rows.delete(row);
            if (open === row) open = null;
        },
        /** The dictionary changed: a line's time is said again. */
        retranslate() { for (const line of feed.querySelectorAll('.chat-earlier-line')) say(line.parentElement); },
    };
}
