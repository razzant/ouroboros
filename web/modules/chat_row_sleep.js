// Rows that sleep (owner 20.10, 3A step 3). The browser skips a feed row far from the screen (content-visibility:
// auto under [data-laid], style.css) only once that row was laid out at the feed's width with everything in it: the
// size it keeps while skipped (contain-intrinsic-size: auto) is then its real size, and the passage being read never
// moves when it wakes (tests/test_chat_lazy_rows_browser.py). Skipped rows keep a long history cheap to move: the room
// card sliding under the drawer no longer restyles and repaints every row.
//
// A row sleeps a moment after it arrived, after it last changed, and after every picture in it has arrived (a picture
// still loading has no size yet, so its row stays awake until it loads or fails). A row that changes wakes at once and
// is laid out like any other row; inside the reading owner's write (chat_reading_position.js `mutate`) the owner
// settles it before it restores the passage (`flush`), so the place it restores is measured with the row's new size.
// A new width, new fonts, another theme, layout or language wake every row (a row's size can depend on any of them);
// they sleep again once the width has held.
// A feed that is not shown lays nothing out: its rows wait until it is.
// A room away (`suspend`: Main behind another page, its feed still laid out (style.css), or under a Project) reads,
// writes and counts nothing, and its rows keep their marks. Back (`resume`, before anything lays it out), only what
// changed meanwhile wakes: the rows written or put in, every row for a new theme, layout, language or fonts, and for a
// new width once the feed reports it; the observers report the rest afresh.
//
// A row holding a part sized by the window's height (a review's long detail or full body, a widget's JSON or chart, an
// open team list: style.css `vh`) never sleeps: only the window's height changes it, which wakes nothing else.
//
// Only message rows sleep (a bubble, a work card), and never within a screen of the feed's view: a skipped row is
// contained (layout, style and paint) and clips what reaches past it, such as a control's larger touch area. Near the
// view the browser renders every row anyway: nothing is lost there. What a row's size, asleep or awake, does to the
// passage read is the reading owner's to take back (chat_reading_position.js; the feed has no engine anchoring).
// Where a row is, only the IntersectionObserver says. Its first report about a row comes from the frame that first laid
// the row out, its size remembered by then; until that report the row is neither near nor far, and it stays awake.
// Counted frames prove neither: they can run back to back before the page is laid out (a driven clock catching up), and
// the report can come late. A row marked before its first layout is skipped at the placeholder size: the newest card,
// marked so at the end the reader followed, left that end 37 px short (a work card on a phone, WebKit).

const MARK = 'data-laid';
const ADDED_FRAMES = 2;     // a row added is laid out by the next frame; it sleeps after the one after
const CHANGED_FRAMES = 30;  // a row that changes often (a streaming answer, a live card) stays awake while it does
const HELD_FRAMES = 12;     // a width that held this long has stopped moving (chat_reading_position.js)
// What changes a row's size besides its text and children: its classes, a part hidden or opened, an inline size,
// a picture's source, a note a deck tucks away or brings back, the ledges a stack's front card reserves room for
// (chat_relay_deck.js), the member a team's map shows or puts away and the card's layout around its map and its band's
// form beside it (task_map.js).
const RESIZING = ['class', 'hidden', 'open', 'style', 'src', 'data-deck-tucked', 'data-deck-edges', 'data-map', 'data-map-place', 'data-task-map',
    'data-band'];
// What on the page's root restyles every row: the theme, the layout, the language and its direction.
const RESTYLING = ['data-theme', 'data-layout', 'lang', 'dir'];
const ROWS = '.chat-bubble, .chat-live-card';  // the rows that sleep; a history control or notice never does
const NEAR = '100% 0px';  // within the feed's own height above and below its view
const WINDOW_SIZED = '.review-facts[open] > .review-facts-body, .skill-review-full, .widget-json pre, .widget-chart-canvas, '
    + '.task-map-roster:not([hidden]) > .task-map-list';

// `onRestyle`: the room's reading owner places the passage again once a restyle (theme, layout, language, fonts) has
// woken every row: rows far from the view change size at once, in one layout.
export function createRowSleep({ feed, win = globalThis.window, onRestyle } = {}) {
    // Without an IntersectionObserver no row is ever known to be far from the view: none sleeps.
    if (!feed || typeof win?.requestAnimationFrame !== 'function' || typeof win.MutationObserver !== 'function'
        || typeof win.IntersectionObserver !== 'function') {
        return { wake() {}, flush() {}, suspend() {}, resume() {}, destroy() {} };
    }
    const doc = feed.ownerDocument;
    const due = new Map();  // row → the frame it may sleep at
    const waiting = new WeakSet();  // rows awake until a picture in them arrives
    // Start measuring width with the first batch of boxes, not the empty feed. WebKit can reserve a scrollbar on
    // filling it without notifying ResizeObserver until the room returns. Recheck at each batch as well as on resize.
    const observes = typeof win.ResizeObserver === 'function';
    let destroyed = false, frame = 0, ticking = false, held = HELD_FRAMES;
    let width = observes ? 0 : feed.clientWidth, shown = !observes;
    // Away: the rows written and the rows put in meanwhile (each once, however often), and whether the page restyled;
    // all answered on `resume`.
    let away = false, restyleOwed = false;
    let written = new WeakSet(), putIn = new WeakSet();

    const rowOf = (node) => {
        let el = node?.nodeType === 1 ? node : node?.parentElement;
        while (el && el.parentElement !== feed) el = el.parentElement;
        return el || null;
    };
    // A frame is asked for only while a row is due and the room is here.
    const askFrame = () => {
        if (ticking || away || !due.size) return;
        ticking = true;
        win.requestAnimationFrame(tick);
    };
    const queue = (row, frames) => {
        due.set(row, Math.max(due.get(row) || 0, frame + frames));
        askFrame();
    };
    const wakeRow = (row, frames = CHANGED_FRAMES) => {
        if (row.hasAttribute(MARK)) row.removeAttribute(MARK);
        queue(row, frames);
    };
    const wakeAll = () => { for (const row of feed.children) wakeRow(row, ADDED_FRAMES); };

    // WebKit keeps an offscreen range but exposes no selected text while its row sleeps. Keep the
    // rows the range crosses awake, including a selection restored when returning to this room.
    let selected = new Set();
    const selectionChanged = () => {
        if (away) return;  // read again on `resume`
        const selection = doc?.getSelection?.();
        if (!selected.size && (!selection || selection.isCollapsed)) return;
        const next = new Set();
        for (let i = 0; selection && !selection.isCollapsed && i < selection.rangeCount; i++) {
            const range = selection.getRangeAt(i);
            if (!range.intersectsNode(feed)) continue;
            const last = rowOf(range.endContainer);
            for (let row = rowOf(range.startContainer) || feed.firstElementChild; row; row = row.nextElementSibling) {
                if (range.intersectsNode(row)) {
                    next.add(row);
                    if (row.hasAttribute(MARK)) row.removeAttribute(MARK);
                }
                if (row === last) break;
            }
        }
        for (const row of selected) if (!next.has(row) && row.parentElement === feed) queue(row, ADDED_FRAMES);
        selected = next;
    };
    doc?.addEventListener?.('selectionchange', selectionChanged);
    selectionChanged();

    // The rows near the view, which never carry the mark; one that leaves may sleep again. `placed`: the rows the
    // observer has reported since they were put in the feed; the others are neither near nor far.
    const near = new Set();
    const placed = new WeakSet();
    const watch = new win.IntersectionObserver((entries) => {
        if (away || destroyed) return;
        for (const { target, isIntersecting } of entries) {
            const first = !placed.has(target);
            placed.add(target);
            if (isIntersecting) {
                near.add(target);
                if (target.hasAttribute(MARK)) target.removeAttribute(MARK);
            } else if (near.delete(target)) queue(target, ADDED_FRAMES);
            else if (first) queue(target, 1);  // laid out by now: it may sleep from the next frame
        }
    }, { root: feed, rootMargin: NEAR });
    // A row put in, or in again (a card moved), is unknown until the observer reports it where it now is. One that slept
    // wakes at once: the size it kept is not known to hold where it now stands, so it is laid out there first. One gone
    // again by then (heard late, or while away) is left alone.
    const arrived = (row) => {
        if (!row.matches?.(ROWS) || row.parentElement !== feed) return;
        if (row.hasAttribute(MARK)) row.removeAttribute(MARK);
        placed.delete(row);
        near.delete(row);
        watch.unobserve(row);
        watch.observe(row);
        queue(row, ADDED_FRAMES);
    };

    function sleep(row) {
        if (selected.has(row) || !placed.has(row) || near.has(row) || !row.matches?.(ROWS) || row.querySelector?.(WINDOW_SIZED)) return;
        // A picture or a video whose size has not arrived yet (a video's box is 300x150 until its metadata).
        const pictures = [...row.querySelectorAll('img, video')]
            .filter((media) => (media.tagName === 'VIDEO' ? media.readyState === 0 : !media.complete));
        if (!pictures.length) { row.setAttribute(MARK, ''); return; }
        if (waiting.has(row)) return;
        waiting.add(row);
        const loaded = () => {
            if (!waiting.delete(row) || destroyed || row.parentElement !== feed) return;
            queue(row, ADDED_FRAMES);
        };
        for (const media of pictures) {
            media.addEventListener(media.tagName === 'VIDEO' ? 'loadedmetadata' : 'load', loaded, { once: true });
            media.addEventListener('error', loaded, { once: true });
        }
    }

    function tick() {
        // A feed that is not shown lays nothing out: the count stops, and its observer starts it again when it shows.
        if (destroyed || away || !shown) { ticking = false; return; }
        frame += 1;
        // Nothing sleeps while the width moves (the reading owner's lazy rows): a row that was not laid out at this
        // width would keep a size that is not its own.
        const settled = !feed.hasAttribute('data-resizing') && ++held >= HELD_FRAMES;
        if (settled) {
            const ready = [];
            for (const [row, at] of due) {
                if (at > frame) continue;
                due.delete(row);
                if (row.parentElement === feed) ready.push(row);
            }
            // A row without a box (`display: none`, a deck's tucked note) has no size to remember: marked, it would wake at
            // the placeholder. Every box is read before any mark is written, so the batch costs one layout, not one per row.
            const boxed = ready.filter((row) => typeof row.getClientRects !== 'function' || row.getClientRects().length > 0);
            if (boxed.length && observes) checkWidth(true);
            if (shown && held >= HELD_FRAMES) for (const row of boxed) sleep(row);
        }
        if (due.size) win.requestAnimationFrame(tick);
        else ticking = false;
    }

    const settle = (records) => {
        for (const record of records) {
            if (record.target === feed) {
                for (const node of record.addedNodes) if (node.nodeType === 1) { if (away) putIn.add(node); else arrived(node); }
                continue;
            }
            const row = rowOf(record.target);
            if (row) { if (away) written.add(row); else wakeRow(row); }
        }
    };
    const changes = new win.MutationObserver(settle);
    changes.observe(feed, { childList: true, subtree: true, characterData: true, attributes: true,
        attributeFilter: RESIZING });
    const restyle = () => {
        if (away) { restyleOwed = true; return; }
        wakeAll(); onRestyle?.();
    };
    const restyled = doc?.documentElement ? new win.MutationObserver(restyle) : null;
    restyled?.observe(doc.documentElement, { attributes: true, attributeFilter: RESTYLING });

    // A new width wakes every row: each is laid out again at it. A hidden feed reads 0 and keeps its rows as they are;
    // shown again at its width, the rows that arrived meanwhile (never laid out) sleep once they have been.
    function checkWidth(measuring = false) {
        if (destroyed || away) return;
        const now = feed.clientWidth;
        shown = now > 0;
        if (!shown) return;
        if (width && now !== width) { width = now; held = 0; wakeAll(); onRestyle?.(); return; }
        if (measuring) width = now;
        askFrame();
    }
    const resized = observes ? new win.ResizeObserver(() => checkWidth()) : null;
    resized?.observe(feed);
    doc?.fonts?.addEventListener?.('loadingdone', restyle);

    for (const row of feed.children) arrived(row);

    return {
        // A jump can reach a row and pass it before its observer sees it near. Lay out the words
        // for the caret now and let the row sleep again even if that report never comes.
        wake(node) {
            if (destroyed || away) return;
            const row = rowOf(node);
            if (row?.hasAttribute(MARK)) wakeRow(row, ADDED_FRAMES);
        },
        // The changes written so far wake their rows now, not at the next microtask: a reader's place measured right
        // after a write sees every changed row at its new size.
        flush() { if (!destroyed) settle(changes.takeRecords()); },
        // The room leaves the screen. Its observers of place and width stop (their first reports on `resume` are fresh);
        // what writes or restyles it is only kept.
        suspend() {
            if (destroyed || away) return;
            away = true;
            shown = !observes;  // shown again once its observer reports a box
            watch.disconnect();
            resized?.disconnect();
        },
        // Back on screen, in the task that shows it: a row is near or far as the observer reports it there, a new width
        // wakes every row as that report comes; the rows written meanwhile, and every row after a restyle, wake now.
        resume() {
            if (destroyed || !away) return;
            settle(changes.takeRecords());
            if (restyled?.takeRecords().length) restyleOwed = true;
            away = false;
            for (const row of near) if (row.parentElement !== feed) near.delete(row);
            for (const row of feed.children) {
                if (putIn.has(row)) arrived(row);
                else if (row.matches?.(ROWS)) watch.observe(row);
                if (written.has(row)) wakeRow(row);
            }
            resized?.observe(feed);
            putIn = new WeakSet();
            written = new WeakSet();
            if (restyleOwed) { restyleOwed = false; wakeAll(); }
            selectionChanged();
            askFrame();
        },
        destroy() {
            if (destroyed) return;
            destroyed = true;
            changes.disconnect();
            restyled?.disconnect();
            watch.disconnect();
            resized?.disconnect();
            doc?.fonts?.removeEventListener?.('loadingdone', restyle);
            doc?.removeEventListener?.('selectionchange', selectionChanged);
            selected.clear();
            due.clear();
        },
    };
}
