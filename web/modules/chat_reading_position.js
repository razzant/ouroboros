/** The chat's one reading intent. Readiness comes from data/paint owners, not
 * a frame deadline. Frames only settle geometry after those owners are ready.
 * No fetch, pager, message cache or timer lives here.
 */
import { DRAG } from './drawer_drag.js';  // a touch's axis is decided by the drawer's own rule
import { batch, trackScrollRebase } from './layout_batch.js';  // deferred reads run before the place is restored
import { isCoarsePointer, isStackLayout } from './layout.js';
import { rowsStand } from './motion.js';  // a hand on the feed, or a landing, ends what its rows ride on
import { takesTyping } from './selection_lifecycle.js';

// A width that moves again within MOVE_FRAMES frames keeps moving (a drag, a live window resize). What then holds
// HELD_FRAMES frames (about 200ms at 60Hz) has stopped: a width, laid out once even by a drag paused that long, and a feed
// an engine scrolls by itself, whose position as a busy page knows it can stand still for several frames in the middle
// of that animation (WebKit) before it goes on.
const MOVE_FRAMES = 3, HELD_FRAMES = 12;
// A reader within NEAR_END px of the feed's end is at it (nearBottom): following begins there, and a move no gesture
// made that stays as near to where it stood at the end can be the end's own pull (readScroll).
const NEAR_END = 48;

export function createChatReadingPosition({ visible, alive, ready, feed, anchors, changed, afterWrite, activity, updateButton,
    band = () => null, afterScroll = () => {}, wakeRow = () => {}, viewportMoved = () => {}, onNavigate, menuAnchor = () => null }) {
    let generation = 0, scheduled = false;
    let mutationDepth = 0, reply = null;
    // A write by the reading owner can still move this frame after the read receipt took its view. Report it at the
    // write, not via the next scroll event (the reader's scroll also arrives there, after the preceding paint).
    const scrollWrite = (write) => {
        const before = feed.scrollTop;
        const result = write();
        if (feed.scrollTop !== before) viewportMoved();
        return result;
    };
    const put = (top) => scrollWrite(() => { feed.scrollTop = top; });
    // A position, never `scrollBy`: under a page zoom (the app's Interface size, Safari's own) WebKit scrolls the screen by
    // the unzoomed way and the page by the zoomed one, and paints for the page's place while the screen shows another.
    const shift = (by) => scrollWrite(() => feed.scrollTo({ top: feed.scrollTop + by }));
    const restore = (anchor, options) => {
        // Fit the landing whole, else the answer with its Send, else just the field or the landing's head.
        // Move only as far as needed, never a held answer.
        if (anchor?.pin !== 'press' && pinned(anchor) && !holding()) {
            const { top, bottom } = readArea(), first = topIn(feed, top);
            const lowest = (node) => topIn(feed, bottom - node.getBoundingClientRect().height);
            const form = anchor.node.contains(feed.ownerDocument.activeElement) && feed.ownerDocument.activeElement?.closest?.('.chat-quiz-comment-box');
            const node = [chosen?.node, form].find(box => box && lowest(box) >= first) || anchor.node;
            const last = lowest(node);
            const at = anchor.offset + flowTop(node) - flowTop(anchor.node);
            if (bottom > top) anchor.offset += Math.max(first, Math.min(at, last < first ? first + 12 : last)) - at;
        }
        return scrollWrite(() => anchors.restore(anchor, options));
    };
    // Where the feed is laid out in the page (its offsetTop up the offsetParent chain; a transform does not count): a
    // Project room's bar lies outside the feed's own offsetParent, so its offsetTop alone misses the bar entering the flow.
    const feedOrigin = () => {
        let y = 0;
        for (let node = feed; node; node = node.offsetParent) y += node.offsetTop || 0;
        return y;
    };
    let viewportAnchor = null, viewportTop = null, width = feed.clientWidth, anchorOrigin = feedOrigin();
    let anchorWindow = null;
    const desktopWindow = () => {
        const doc = feed.ownerDocument, view = doc?.defaultView;
        if (!view) return null;
        const surface = { root: doc.documentElement, w: view };
        if (isCoarsePointer(surface)) return null;
        const { innerWidth: width, innerHeight: height, visualViewport: visual } = view;
        // A narrow touch-capable window's keyboard can move both viewports together.
        if (isStackLayout(surface) && !(view.navigator?.maxTouchPoints === 0
                && visual?.scale === 1 && Math.ceil(visual.height) === height)) return null;
        return { width, height };
    };
    // Every room first opens following its newest message (owner decision 2026-10-05).
    let intent = null;
    // dragging: 'held'/'released' press on the feed itself (`grip`), or 'owed' to a gesture's animation (`owedDir`: its
    // direction; `owedBy`: its input, 'wheel', 'keydown', 'touchmove', or 'home', a key that lands on the feed's start).
    // returning: the claim of a ↓ still waiting for the present to be read (drawn busy on ↓).
    let approximate = false, dragging = '', claimed = null, scrolls = 0, arriving = null, returning = null, relayout = false;
    // owedShift: what the owner took back while that animation still moves the feed, drawn, not written (settle, pay).
    let owedShift = 0, owedBy = '', owedDir = 0, owedLimit = null;
    // The last press on the feed itself, its scrollbar or its background, until a newer gesture or navigation: where the
    // feed stood (`at`, moved along by the owner's own writes, `carry`) and whether the reader followed the newest message
    // (`follow`). Only a press that has since moved the feed (`dragged`) decides, about the place and about following; one
    // that moved nothing keeps both. `box`: the feed's box as it was let go, where the drag's own last scrolls arrive, a
    // resize's clamp in another; `placed`: where the app's own write then left the feed, whose scroll decides nothing.
    let grip = null;
    const dragged = () => Boolean(grip) && Math.abs(reached() - grip.at) > 1;
    const drags = () => (dragging === 'held' || dragging === 'released') && dragged();  // that drag still moves the feed
    const flight = () => dragging === 'owed' && owedBy === 'home';  // Home on its way to the feed's start
    // A gesture's motion, or a rubber band, moves the feed: what the owner takes back is drawn, not written (settle, mutate,
    // reflow). `entering`: the gesture being heard now, whose first step the engine may have scrolled before the page hears it.
    let entering = false;
    const travels = () => dragging === 'owed' || entering || Boolean(pulled());
    // The feed reaches from 0 to `end`. While the reader moves it, an engine also draws it pulled past either (a phone's or
    // a trackpad's rubber band), its scrollTop outside that range as the feed's scrolls report, and springs it back by
    // itself: no place it is scrolled to (`reached`), and a write would cut the spring short. A position past a limit no
    // scroll of that motion reported is none (an engine keeps what the page writes within the range; a page that keeps
    // nothing there, as a test's DOM, stands where it is written). A feed with nothing to scroll draws none. The start is
    // 0 to a pixel. The end is told by two sizes, each rounded to a whole pixel, so the engine's own can lie up to two
    // past it, where a feed stands as long as it likes: no band either.
    const end = () => Math.max(0, feed.scrollHeight - feed.clientHeight);
    // How far a scroll `top` is drawn past a limit with the feed's end at `limit` (reband reads it at another scroll).
    const pastAt = (top, limit) => {
        const past = (moving || touching) && scrolls > motion && limit > 0 ? top - Math.max(0, Math.min(top, limit)) : 0;
        return past < -1 || past > 2 ? past : 0;
    };
    const pulled = () => pastAt(feed.scrollTop, end());
    const reached = () => feed.scrollTop - pulled();
    // Rest: no finger on the page, no primary button held on what the feed shows, no press on the feed itself, and the
    // feed still since the reader's last gesture (`moving`, `watch`; `motion`: the feed's scrolls counted as it began).
    // Geometry nothing waits on (a settled form's height, a retired Main copy) changes only then (`whenResting`): under a
    // finger, a held press or a moving feed its write would move the passage or stop the motion.
    let touching = false, moving = false, motion = 0, watching = false, quiet = 0, restRunning = false;
    const presses = new Set();  // the mouse or pen pointers whose primary button is held on what the feed shows
    const restTasks = new Set();
    const resting = () => !touching && !presses.size && !moving && !dragging;
    // A portalled row menu still holds the feed after its press ends. Only its actual opener can be kept.
    const menuPlace = () => { const node = menuAnchor(); return drawn(node) ? node : null; };
    // A follower's end is kept only while nothing holds the feed (keepEdge, mutate): no finger, no press, no press on the
    // feed itself until its scrolls rest, no rubber band, no animation still on its way to a limit. Held, the passage is
    // kept as any reader's (settle), and the end once that lets go.
    const holding = () => touching || presses.size > 0 || dragging === 'held' || dragging === 'released'
        || (dragging === 'owed' && !spent()) || Boolean(pulled()) || Boolean(menuPlace());
    const following = () => sticking && !holding();
    // A press or jump chooses the place until the reader moves. A field focused since comes first while typing.
    let chosen = null, typing = null;
    // A hold reads the place of a follower whom a reflow left none (reflow), so what grows above it is taken back (settle),
    // and keeps what was chosen where it is drawn, so its click lands; elsewhere in the feed it ends that choice.
    const grasp = (at) => {
        const inFeed = feed.contains(at);
        if (inFeed) typing = takesTyping(at) ? { node: at, pin: 'field' } : null;
        if (inFeed && !chosen?.node.contains(at)) chosen = null;
        if (sticking ? !lastPlace && !intent : inFeed && (typing || viewportAnchor?.pin)) state.remember(true);
    };
    const runRest = () => {
        if (restRunning || !restTasks.size || !alive() || !visible() || intent || !resting()) return;
        restRunning = true;
        // A task that answers false waits for the next rest; the others are done.
        try { for (const task of [...restTasks]) { restTasks.delete(task); if (task() === false) restTasks.add(task); } }
        finally { restRunning = false; }
    };
    // A motion has ended once frames pass without a scroll, the last scroll's own frame not one of them: two, or HELD_FRAMES
    // of what the engine animates by itself after a gesture (a key's page, a wheel's or a fling's glide) unless it has run
    // into the feed's limit, with nothing left to move. No event tells: WebKit sends `scrollend` with every step of an
    // animation and none at an edge. A rubber band is no rest however long its apex stands still (a slow spring, a busy
    // page): a scroll ends it, its spring's or a write's, or what grows under it past where the feed stands, and each looks
    // again (observe, heardMove), so nothing is paid, followed or removed under it and no frame waits meanwhile. What
    // waits for a rest is not seen meanwhile, so it can wait.
    const spent = () => dragging === 'owed' && (owedDir < 0 ? reached() <= 0 : reached() >= end() - 1);
    const watch = () => {
        if (watching) return;
        watching = true; quiet = 0;
        let seen = scrollNoted ? scrolls - 1 : scrolls;  // begun in a scroll's own event: that scroll's frame is no quiet one
        const frame = () => {
            quiet = scrolls === seen ? quiet + 1 : 0; seen = scrolls;
            const band = Boolean(pulled());
            if (quiet < (band || (dragging === 'owed' && !spent()) ? HELD_FRAMES : 2)) { requestAnimationFrame(frame); return; }
            watching = false;
            if (!touching && !band) rest();  // a finger still on the page: its lift looks again; a band: its scroll
        };
        requestAnimationFrame(frame);
    };
    // The reader moves, and what the engine animates after it; a motion begun counts the scrolls that report it (pulled).
    // Steps that turn on against the feed's top move nothing: room taken back but still drawn above it (an older page landed
    // on the way there) is written as at any rest, and the next step goes on into it.
    const stir = () => {
        if (!moving) motion = scrolls;
        moving = true;
        if (!(owedShift > 0 && reached() <= 0)) quiet = 0;
        watch();
    };
    const rest = () => {
        moving = false;
        if (dragging !== 'held') dragging = '';
        if (!alive()) return;
        takeReveal();
        pay();
        if (relayout) { relayout = false; state.reflow(); }
        if (edgeOwed) keepEdge();
        runRest();
    };
    // The newest message a reader follows moved on while the feed was held (keepEdge).
    let edgeOwed = false;
    const restAgain = () => { if (moving || restTasks.size || edgeOwed || owedShift || relayout) watch(); };
    const feedBox = () => `${feed.clientWidth}x${feed.clientHeight}`;
    // The box the last reflow applied, or handed to a pending place. Until a changed box has had its reflow, a reader following the
    // newest message follows it still, whatever a write finds in between (mutate).
    let settledBox = feedBox();
    // A node's top as drawn, in the feed's own scroll pixels (a phone's drawer scales the room).
    const topIn = (node, viewportTop = node?.getBoundingClientRect?.().top) => {
        const box = feed.getBoundingClientRect?.();
        return box ? (viewportTop - box.top) / (box.height / (feed.offsetHeight || feed.clientHeight) || 1) : NaN;
    };
    const unappliedShift = (anchor) => {
        if (typeof anchor?.shift === 'function') return anchor.shift();
        if (!anchor?.node?.getBoundingClientRect || !feed.getBoundingClientRect || !Number.isFinite(anchor.offset)
            || !drawn(anchor.node)) return 0;
        return flowTop(anchor.node) - anchor.offset;
    };
    // Ordinary geometry (a picture that loads, any part that grows or shrinks, whatever the part) is this owner's alone:
    // the feed opts out of the engine's scroll anchoring (style.css), which would choose its own anchor, nothing at the
    // feed's top edge, and none at all in an engine without it. `lastPlace` is where the line read stood in the feed's
    // content when the owner last placed it, and whatever moved it since, beyond the feed's own scrolling, is geometry,
    // taken back by as much (`settle`): in the frame it happens (`listen`), or before the next read or write. While an
    // animation the engine runs for the reader (a key's page, a finger's drag and fling, a wheel) still moves the feed, the
    // take-back moves the feed's content instead (`owedShift`, style.css `--feed-owed`: its rows in the flow, its end with
    // them), for a write would stop that animation where it is (WebKit stops a key's page scroll at once). Once the feed
    // rests it is written into the feed's scroll in the task the content is put back (`pay`), so nothing moves on screen
    // (DESIGN "History edges").
    const view = feed.ownerDocument?.defaultView || globalThis.window;
    // `tookBack`: where the owner's last take-back (`settle`) left the feed, until its scroll is read. `scrolledTo`: where
    // the feed stood as its scroll was last read (readScroll), whatever else has written `state.top` since.
    let lastPlace = null, scrollNoted = false, scrollQueued = false, tookBack = null, scrolledTo = null;
    // `edge`: where a reader following the newest message began to follow or last stood at the feed's end or on its way
    // there (state.stick, see, keepEdge, readScroll), and `drawnPast`: how far past that end a rubber band drew the feed
    // there, where it stands too: what grows under the band leaves the feed where it is drawn, with no scroll to tell
    // (leftEnd).
    let edge = 0, drawnPast = 0, sticking = true;
    const stand = () => { edge = reached(); drawnPast = Math.max(0, pulled()); };
    // The owner's own move of the feed (a take-back, a write's place, a debt paid, the end's clamp under it): a follower's
    // edge and a press's start move with it, so neither reads it as the reader's.
    const carry = (px) => { if (!px) return; edge += px; if (grip) grip.at += px; };
    const scroller = (box) => box.scrollHeight > box.clientHeight + 1
        && /auto|scroll|overlay/.test(view?.getComputedStyle?.(box)?.overflowY || '');
    // A node still drawn in the feed: one taken out, or hidden (its all-zero box at the page's origin), has no place.
    const drawn = (node) => Boolean(node?.isConnected) && feed.contains(node) && node.getClientRects?.().length !== 0;
    // The line read, found by geometry alone, as an engine finds its anchor, whatever the part (no list of parts): from
    // the place's node on, the first box in the flow that reaches the read band, entered while it begins above the band's
    // top, so in a tall row it is the block at the band's top, not the row. A picture still loading across that top is
    // passed over, as it grows up out of the band (chat_render_batch.js; DESIGN "History edges"), and so is a box holding
    // nothing else that reaches the band (a photo's tile, an owner's attachments): the line is then the words or the time
    // after it. A box only its padding brings across the band's top (its last words and time end above it) shows nothing
    // there, as a margin: the line is what follows it. A box scrolled on its own (a card's timeline, a full output) is
    // never entered: it is the line, whose own scroll and inner growth move nothing in the feed's flow. `lineIn`: that
    // line among `kids` from `from` on; null when they hold only such a picture or padding, undefined when nothing of
    // them reaches the band (`area`: its top and bottom). Inline content (a link, an emphasis) is never a line of its
    // own: its box spans whatever lines it wraps over, wherever the words read lie; its block is the line, and the words
    // read in it are found by the engine's caret (wordAt). Nor is a box below the band, which shows nothing read.
    const lineIn = (kids, from, area, depth) => {
        let passed = false;
        for (let i = from; i < kids.length; i++) {
            const box = kids[i], rect = box.getBoundingClientRect();
            if (!(rect.height > 0) || rect.bottom <= area.top) continue;
            const style = view?.getComputedStyle?.(box);
            if (/absolute|fixed|sticky/.test(style?.position || '')) continue;
            if (rect.top >= area.bottom && area.bottom > area.top) break;
            if (box.complete === false && rect.top < area.top) { passed = true; continue; }
            if (style?.display === 'inline') continue;
            const pad = (parseFloat(style?.paddingBottom) || 0) + (parseFloat(style?.borderBottomWidth) || 0);
            if (rect.top < area.top && rect.bottom - pad <= area.top) { passed = true; continue; }
            if (rect.top >= area.top || depth >= 32 || scroller(box)) return box;
            if (depth === 0) wakeRow(box);
            const inner = lineIn(box.children || [], 0, area, depth + 1);
            if (inner) return inner;
            if (inner === undefined) {
                // A line's spacing can reach below the header when its words, including any inline
                // spans, end above it. Only a measured text box proves the next line is the one read.
                if (!box.textContent?.trim() || !box.ownerDocument?.createRange) return box;
                const text = box.ownerDocument.createRange();
                text.selectNodeContents(box);
                const words = text.getBoundingClientRect();
                if (!(words.width > 0 && words.height > 0 && words.bottom <= area.top)) return box;
            }
            passed = true;
        }
        return passed ? null : undefined;
    };
    // The first box after `node` in the flow that reaches the band, looked for among the boxes inside `within`.
    const after = (node, area, within) => {
        let line = null;
        for (let box = node; !line && box !== within && box.parentElement; box = box.parentElement) {
            const kids = box.parentElement.children || [];
            line = lineIn(kids, Array.prototype.indexOf.call(kids, box) + 1, area, 0);
        }
        return line;
    };
    const readArea = () => band() || feed.getBoundingClientRect();
    const veiled = () => Boolean(feed.closest?.('[data-covered]'));  // an open place lies over the room (room_retire.js)
    const placeOf = (node) => {
        let line = null;
        for (let box = node; box && box !== feed; box = box.parentElement) if (scroller(box)) line = box;
        if (line) return line;
        const area = readArea();
        return lineIn([node], 0, area, 0) || after(node, area, feed) || node;
    };
    // What follows the line in its row and shows in the read band, while the line begins above the band's top: the rest
    // of that passage once the line itself is replaced in place (a diagram redrawn, a block patched).
    const nextIn = (line) => {
        const area = readArea();
        let row = line;
        while (row.parentElement && row.parentElement !== feed) row = row.parentElement;
        if (row === line || !(line.getBoundingClientRect().top < area.top)) return null;
        const next = after(line, area, row);
        return next && next.getBoundingClientRect().top < area.bottom ? next : null;
    };
    // The words read in a line of text that begins above the band's `top` (a paragraph taller than the band): the
    // character the engine's caret finds just below that top, how far below the line's own top it lies (`dy`, wordTop)
    // and where it belongs as drawn (`y`, less what the feed's end `held` it below that). A width that wraps the line
    // anew moves them inside it (reflow). Null where no text is found there.
    const wordAt = (line, top, held) => {
        const doc = feed.ownerDocument;
        if (!doc?.caretPositionFromPoint && !doc?.caretRangeFromPoint) return null;
        wakeRow(line);
        const rect = line.getBoundingClientRect();
        if (!(rect.top < top)) return null;
        const x = rect.left + Math.min(16, rect.width / 2), y = top + 1;
        const caret = doc.caretPositionFromPoint?.(x, y) || doc.caretRangeFromPoint?.(x, y);
        const text = caret?.offsetNode || caret?.startContainer, at = caret?.offset ?? caret?.startOffset;
        if (text?.nodeType !== 3 || !(text.length > 0) || !line.contains?.(text)) return null;
        const word = { text, at: Math.min(at, text.length - 1) };
        word.dy = wordTop(line, word);
        word.y = topIn(line) + word.dy - held;
        return Number.isFinite(word.y) ? word : null;
    };
    const wordTop = (line, word) => {
        if (!word?.text?.isConnected || !line.contains?.(word.text) || !(word.at >= 0 && word.at < word.text.length)) return NaN;
        const range = feed.ownerDocument.createRange();
        range.setStart(word.text, word.at); range.setEnd(word.text, word.at + 1);
        return topIn(range) - topIn(line);
    };
    // The passage a place keeps: its line while drawn, else what followed it in its row, `gap` below where the line lay.
    const survivor = (place) => drawn(place?.node) ? { node: place.node, gap: 0 }
        : drawn(place?.next) ? { node: place.next, gap: place.gap } : null;
    // Where a node lies in the feed's flow, in feed px from its top edge: every place, hold and bookmark here (and the
    // bookmark's own, chat.js) is measured by it. A transform inside the feed (a row pressed, lifted under its menu,
    // swiped) moves where it is drawn, not where it lies: a 2D scale and translation on the node or a box around it is
    // taken out (outermost first); any other transform is read as drawn. A take-back drawn (`owedShift`) moves every row
    // in the flow, as a scroll would (contentTop).
    const flowTop = (node) => {
        const boxes = [];
        for (let box = node; box && box !== feed; box = box.parentElement) boxes.unshift(box);
        let flow = (y) => y;
        for (const box of boxes) {
            const style = view?.getComputedStyle?.(box);
            const m = /^matrix\((.*)\)$/.exec(style?.transform || '')?.[1]?.split(',').map(parseFloat);
            const origin = parseFloat(String(style?.transformOrigin).split(' ')[1]);
            if (!m || m[1] || m[2] || !(m[3] > 0) || !Number.isFinite(origin + m[5])) continue;
            const seen = flow(topIn(box)), at = seen - origin * (1 - m[3]) - m[5], outer = flow;
            flow = (y) => at + (outer(y) - seen) / m[3];
        }
        return flow(topIn(node)) + pulled();  // where a rubber band springs it back to
    };
    // Where a line lies in the feed's content: a take-back drawn stands in for that much scroll (`owedShift`).
    const contentTop = (node) => flowTop(node) + reached() + owedShift;
    // How much more can be drawn: no further than the feed reaches either way, as a write. The content moved takes the
    // feed's end with it: drawn past the end it would pull the scroll in, and past the top leave room above its first row
    // (`drawable(0)`: that room once the scroll runs into it, let go as it is read).
    const drawable = (px) => Math.round(Math.max(-(reached() + owedShift), Math.min(px, end() - reached())));
    const draw = (px) => {
        if (px === owedShift) return;
        owedShift = px;
        if (px) feed.style.setProperty('--feed-owed', `${-px}px`);
        else feed.style.removeProperty('--feed-owed');
        viewportMoved();
    };
    // What moved a row by `by` is drawn on top of what is drawn already, and written once the feed rests.
    const drawBack = (by) => {
        const more = drawable(by);
        if (more) { draw(owedShift + more); watch(); }
    };
    // While the owner keeps the place, every box whose size can move the line read is heard (one ResizeObserver: each
    // child of each of the line's ancestors inside its row, whatever lays them out, and the feed's rows, a column, up to
    // the line's: a row after it moves nothing before it) after layout and before paint, and a box put in or taken out
    // among them as it happens (one MutationObserver on those ancestors), settled on the next frame. While the reader
    // follows the newest message, the feed's rows are heard and the end is kept (keepEdge). Nothing is heard while a
    // place is pending, or in a room not shown. A ResizeObserver hears nothing handed to
    // it while it delivers (another one's write may place the passage then): what is to be heard is handed to it on a frame.
    let sizes = null, lists = null, levels = [], listening = false, heardFor = null, heardBelow = false, composed = true;
    // Each box heard, with its size when last heard: `px` its offsetHeight, `size` its border box to the fraction where
    // the engine reports one (offsetHeight keeps whole pixels).
    const heard = new Map();
    // Boxes handed over whose first report is still due: an observer reports each box at once, which is no layout unless
    // its height is already another one.
    const fresh = new Set();
    const unlisten = () => {
        sizes?.disconnect(); lists?.disconnect();
        sizes = lists = heardFor = null; levels = []; composed = true;
        heard.clear(); fresh.clear();
    };
    // What a box heard moved (a size, a box put in or out): the line taken back, then the end a follower keeps, and a look
    // at a motion not yet at rest (watch): what grew under a rubber band past where the feed stands ended it with no scroll
    // to tell. The take-back carries a held follower's edge by the end's pull too (settle): an edge stood at the pulled
    // scroll before it would count that pull twice.
    const heardMove = () => { if (!takeReveal()) settle(); if (sticking) keepEdge(); if (moving) watch(); };
    // A size heard again unchanged is no change: a box's first report against the whole pixels it was handed over at, a
    // later one to the fraction; without a fraction reported, every later report is a change. A batch with no change
    // finds where the line lies now (fold).
    const heardSizes = (entries) => {
        let grew = false;
        for (const entry of entries) {
            const target = entry.target, was = heard.get(target), size = entry.borderBoxSize?.[0]?.blockSize;
            if (!target.isConnected) {
                sizes?.unobserve(target); heard.delete(target); fresh.delete(target); grew = true;
            } else if (was) {
                // Its first report is spent whatever came before it in the batch.
                const first = fresh.delete(target);
                grew ||= first ? target.offsetHeight !== was.px : size === undefined || size !== was.size;
                heard.set(target, { px: target.offsetHeight, size });
            }
        }
        if (!alive() || !visible()) unlisten();
        else if (grew) heardMove();
        else fold();
    };
    const listen = () => {
        const line = lastPlace?.node, follow = sticking && !menuPlace();
        // While the feed's end holds the line below its place, the rows after it are heard too: room they make gives the
        // hold back (settle).
        const below = !follow && lastPlace?.held > 0.5;
        if (!view?.ResizeObserver || !alive() || !visible() || intent || !(follow || drawn(line))) {
            unlisten();
            return;
        }
        if (!sizes) {
            sizes = new view.ResizeObserver(heardSizes);
            lists = view.MutationObserver ? new view.MutationObserver(() => { composed = true; onFrame(true); }) : null;
        }
        // What is heard changes only with the line, following, the rows held below it, or a box put in or taken out among
        // the levels heard, which the MutationObserver tells as it happens; without one every look hands them over again.
        if (!composed && lists && heardFor === (follow ? null : line) && heardBelow === below) return;
        composed = false; heardBelow = below;
        heardFor = follow ? null : line;
        const next = [];
        if (follow) next.push(feed);
        else for (let box = line.parentElement; box; box = box === feed ? null : box.parentElement) next.push(box);
        if (next.length !== levels.length || next.some((box, i) => box !== levels[i])) {
            lists?.disconnect();
            for (const box of next) lists?.observe(box, { childList: true });
            levels = next;
        }
        const row = next.length > 1 ? next[next.length - 2] : line, wanted = new Set();
        for (const box of next) {
            for (const child of box.children || []) {
                wanted.add(child);
                if (!follow && !below && box === feed && child === row) break;
            }
        }
        for (const node of heard.keys()) {
            if (!wanted.has(node)) { sizes.unobserve(node); heard.delete(node); fresh.delete(node); }
        }
        for (const child of wanted) {
            if (heard.has(child)) continue;
            heard.set(child, { px: child.offsetHeight });
            fresh.add(child);
            sizes.observe(child, { box: 'border-box' });
        }
    };
    // `moved`: a box was put in or taken out, which moves the line in that layout with no size heard changing.
    let moved = false;
    // Whether the line moved, as `settle` would take it back, by a size a box heard changed (or a box put in or out, or
    // the line itself gone) that no frame has delivered yet: laid out already (a picture's bytes, then a gesture's own
    // reading at the start of that frame). A line moved with nothing heard changing (a margin) is no geometry (fold); one
    // not heard yet is still settled as it is found. An unmoved line reads one place, not every box heard.
    const unheard = () => {
        if (moved) return true;
        const was = lastPlace;
        if (!was) return false;
        if (!drawn(was.node)) return true;
        if (!Math.round(was.rest + contentTop(was.node) - was.at)) return false;
        if (heardFor !== was.node) return true;
        for (const [box, size] of heard) if (box.isConnected && box.offsetHeight !== size.px) return true;
        return false;
    };
    // A line moved with nothing heard changing (a margin) is no geometry: where it lies is the place from the owner's
    // next look that finds nothing heard changed (a batch of sizes, a write, a reflow, a gesture), as a write captures
    // it and a scroll read reads it. Nothing tells a margin from a size heard in the same layout: both are taken back.
    // A box that changed owes its reflow first, which keeps the passage read before it (a box sized by the viewport
    // changes with it).
    const fold = () => {
        reband();
        const was = lastPlace;
        if (!was || following() || viewportAnchor !== was.anchor || !drawn(was.node)
            || was.size !== feedBox() || settledBox !== was.size) return;
        const flow = flowTop(was.node), at = flow + reached() + owedShift;
        if (!Math.round(was.rest + at - was.at)) return;
        was.at = at; was.flow = flow; was.rest = 0;
        rebase(viewportAnchor);
    };
    function onFrame(put = false) {
        moved ||= put;
        if (listening) return;
        listening = true;
        requestAnimationFrame(() => {
            listening = false;
            if (!alive()) return;
            if (moved) { moved = false; heardMove(); }
            listen();
        });
    }
    // The place read: the line at the band's top, found from the bookmark, and where it lies in the feed's content.
    const see = () => {
        if (sticking && state.nearBottom()) stand();
        // A box that changed owes its reflow, which keeps the passage read before it: a scroll read meanwhile (a resize's
        // clamp) or a write reads no new place.
        if (lastPlace?.size === settledBox && feedBox() !== settledBox) { onFrame(); return; }
        const anchor = viewportAnchor, was = lastPlace;
        const line = menuPlace() || (drawn(anchor?.node) ? (anchor.pin ? anchor.node : placeOf(anchor.node)) : null);
        const flow = line ? flowTop(line) : NaN, at = flow + reached() + owedShift, next = line ? nextIn(line) : null;
        const held = heldByLimit(anchor) ? flowTop(anchor.node) - anchor.offset : 0;
        // The words read stay those while they lie where they were read (a reflow or a take-back put them back): a line
        // wrapped anew begins with other words than they, and found again each time the place would walk off a line at a
        // time (a handle dragged). A move of the reader's finds them anew at the band's top; under an open place nobody
        // reads on, and a point of the band shows the window over it: they stay the words read before.
        const dy = line && was?.node === line && was.word ? wordTop(line, was.word) : NaN;
        const word = !line ? null
            : Number.isFinite(dy) && Math.abs(topIn(line) + dy - held - was.word.y) < 1 ? { ...was.word, dy }
                : veiled() ? (Number.isFinite(dy) ? { ...was.word, dy, y: topIn(line) + dy - held } : null)
                    : wordAt(line, readArea().top, held);
        // The same line keeps the part of a pixel its take-backs left (settle); `held`: how far the feed's end keeps the
        // bookmark's rows below their place (heldByLimit); `flow`: where the line lies, `next` and `gap`: what follows it
        // in its row and how far below (survivor); `word`: the words read in it.
        lastPlace = Number.isFinite(at)
            ? { anchor, node: line, at, flow, top: reached(), size: feedBox(), rest: was?.node === line ? was.rest : 0,
                held, next, gap: next ? flowTop(next) - flow : 0, word } : null;
        note();
        if (lastPlace || sizes || (sticking && view?.ResizeObserver)) onFrame();
    };
    // A reader following the newest message keeps it as what is shown grows on its own (a video's size known, a diagram
    // drawn): no engine follows a feed's end. By as much as the end moved away (settle), never while the reader holds the
    // feed (`holding`), whose release looks again (`edgeOwed`); a gesture away has already ended following.
    // Following ends with a move away from where it last stood at the end (a rubber band's way past it included), never
    // with what grows at the end on its own, nor with the end pulled nearer or the feed's box changing: a gesture or a
    // scrollbar ends it at once (bindGestures), a focus brought into view above it as soon as it moved the feed
    // (takeReveal), any other move (find in page) once its scroll is read short of the end (readScroll), or by a write
    // before that; the end is no longer kept meanwhile. A move toward newer while the reader holds the feed (`holding`:
    // a finger's drag, a press's selection, a glide on its way) is that hold's own, on toward the end it holds the
    // follower short of: it leaves nothing, and the end is kept once the hold lets go.
    // A focus only takes over if the engine actually reveals an earlier passage. Use the place at focus, which may
    // include an unread forward step; a clamp to the end is not a reveal. Retire older placement and glide together
    // before a reflow can restore the old bookmark or a late scroll can renew the old follow.
    let focusFrom = null;
    function takeReveal() {
        if (focusFrom === null || intent || !visible() || reached() >= focusFrom - 1 || state.nearBottom(1)) return false;
        focusFrom = chosen = null;
        generation++;
        if (dragging !== 'held') dragging = '';
        state.stick = false;
        state.top = reached();
        state.remember(true);
        updateButton();
        return true;
    }
    const leftEnd = (continuingGlide = false) => {
        const off = reached() - edge;
        return (off < -1 || (off > drawnPast + 1 && !continuingGlide && !holding()))
            && !state.nearBottom() && feedBox() === settledBox;
    };
    // How far the boxes heard could have pulled the feed's end in since they were last reported: what shrank, and what
    // left (readScroll).
    const shrunk = () => {
        let px = 0;
        for (const [box, size] of heard) px += box.isConnected ? Math.max(0, size.px - box.offsetHeight) : size.px;
        return px;
    };
    const keepEdge = () => {
        if (!sticking || intent || !visible() || settledBox !== feedBox() || leftEnd()) return;
        edgeOwed = holding();
        // Held near the end, it stands where a scroll read finds it (see), with what grows under a rubber band.
        if (edgeOwed) { if (state.nearBottom()) stand(); return; }
        const gap = end() - reached();
        if (gap > 0.5) { shift(gap); state.top = reached(); updateButton(); }
        stand();  // the end it stands at, also where a shrink pulled it
    };
    // After a take-back the bookmark's rows are where they are now drawn (the line kept, the row it grew inside moved):
    // a reflow before that scroll is read keeps the passage, not where the line grew from. Rows the feed's end keeps
    // below their place stay held by as much. A box read is itself the line.
    // The place read moved by `by` in the feed's flow with no row laid out since (the feed's origin moved under it, or a
    // step read only after a resize, readScroll): what it is measured by moves with it, the words read too (see).
    const shiftAnchor = (anchor, by) => {
        anchor.offset -= by;
        if (Number.isFinite(anchor.topOffset)) anchor.topOffset -= by;
        for (const entry of anchor.cardChain || []) entry.offset -= by;
        for (const entry of anchor.fallbacks || []) entry.offset -= by;
    };
    const shiftPlace = (by) => {
        shiftAnchor(viewportAnchor, by);
        if (!lastPlace) return;
        lastPlace.flow -= by;
        if (lastPlace.word) lastPlace.word = { ...lastPlace.word, y: lastPlace.word.y - by };
    };
    // Whatever put in or took out past where a rubber band draws the feed (a reply arriving below it, the newest message
    // grown under it, the composer's room) moved the end the band springs back to, which every place is measured from
    // (flowTop), not what is drawn: the band it took in or gave is no move of the passage, nor the reader's of the feed.
    // The place kept, where the feed stood and the bookmark's rows are measured from the new end, as drawn where they
    // were (the words read are measured as drawn: they stay). `measured`: the scroll, the take-back drawn and the band
    // they were last measured at (see, rebase): the owner's own drawing since is none of it. A band measured is carried
    // at the scroll it was measured at, whatever moved the feed since (the spring, the finger, the engine's pull to the
    // new end); that move, as any scroll since (the reader's, the end's own pull), is read as one, its place read anew
    // (readScroll). A band an end that came nearer would draw longer is carried only while the feed still stands past
    // that limit: one the engine pulled in to the end is gone with that pull, which counts once (settle). Each look
    // carries them over first (readScroll, settle, fold); returns by how much the band changed.
    let measured = { top: 0, owed: 0, band: 0 };
    const note = () => { measured = { top: feed.scrollTop, owed: owedShift, band: pulled() }; };
    const reband = () => {
        const band = measured.band, at = pastAt(measured.top, end() + owedShift - measured.owed);
        const by = feed.scrollTop === measured.top
            || (band && (Math.abs(at) < Math.abs(band) || Math.sign(pulled()) === Math.sign(band))) ? at - band : 0;
        note();
        if (by && viewportAnchor) shiftAnchor(viewportAnchor, -by);
        if (by && lastPlace) { lastPlace.flow += by; lastPlace.top -= by; }
        return by;
    };
    const rebase = (anchor) => {
        if (!anchor || anchor.nested) return;
        const held = lastPlace?.anchor === anchor ? lastPlace.held : 0;
        for (const entry of [anchor, ...(anchor.cardChain || []), ...(anchor.fallbacks || [])]) {
            if (drawn(entry.node)) entry.offset = flowTop(entry.node) - held;
        }
        if (drawn(anchor.topNode)) anchor.topOffset = flowTop(anchor.topNode) - held;
        if (anchor.scrollBox) anchor.boxScrollTop = anchor.scrollBox.scrollTop;
        note();
    };
    // Whether it wrote (readScroll).
    const settle = () => {
        reband();
        const was = lastPlace;
        // A box that changed owes its reflow first; a reader following the newest message follows it, unless held.
        if (!was || intent || following() || viewportAnchor !== was.anchor
            || was.size !== feedBox() || settledBox !== was.size || !visible()) return false;
        // A drag on the feed itself decides exactly where it leaves the feed, and Home lands on its start: what moved on
        // their way is where it is read (fold).
        if (drags() || flight()) { fold(); return false; }
        // A line replaced in place (a diagram redrawn, a block patched) leaves what followed it in its row as the passage.
        const kept = survivor(was);
        if (kept && kept.node !== was.node) {
            Object.assign(was, { node: kept.node, at: was.at + kept.gap, flow: was.flow + kept.gap, next: null, word: null });
        }
        // A passage taken out or hidden (a widget's part patched in place) has no geometry to take back. At rest the
        // bookmark's rows still shown keep what was read, as an engine whose anchor is gone keeps nothing of it, and the
        // place is read again there, its live rows heard; under a gesture that has not moved the feed since, drawn as any
        // take-back. A scroll since that is not the end's pull (read with this, or still to be read), or a rubber band
        // still moving the feed, is the reader's: its place is read as any, where it is.
        if (!kept) {
            lastPlace = null;
            const before = reached(), clampedIn = before < was.top && before >= end() - 1;
            if (scrollNoted) return false;
            if ((Math.abs(before - was.top) > 0.5 && !clampedIn) || pulled()) {
                state.remember(true);
                return false;
            }
            if (travels()) drawBack(unappliedShift(viewportAnchor));
            else restore(viewportAnchor);
            carry(reached() - was.top);
            state.remember(true);
            listen();
            return reached() !== before;
        }
        const at = flowTop(was.node) + reached() + owedShift, grown = at - was.at;
        if (!Number.isFinite(grown)) { lastPlace = null; return false; }
        was.at = at;
        // A layout that took more from the content than lay below the view has already pulled the feed up to its new end
        // (every engine keeps a scroll within it) before anything could read it: that much of the line's move is taken
        // back. At rest that is all the feed moved. A reader's move the clamp ends at the same end has its length erased:
        // the place read is kept, the move lost (at most what the page had not read yet).
        const before = reached(), stood = was.top, limit = end();
        const clamped = before >= limit - 1 && stood > limit + 0.5 ? stood - before : 0;
        // The feed not where this owner left it, beyond the end's pull, is the reader's scroll (read with this, or still
        // to be read): its place is read as any, never kept as this take-back's, nor held by the end.
        const moved = Math.abs(before + clamped - stood) > 0.5;
        // What moved the line, with what earlier changes left (`rest`): an engine keeps a scroll in whole pixels (Chromium
        // rounds a part, WebKit floors it), so whole pixels are written and the part left is carried; changes of a
        // fraction (an eased box, a picture decoded in steps) then add up to no drift. Wanted with it: what the feed's
        // end still holds the line by (`held`), as far as the feed now reaches.
        const debt = was.rest + grown + clamped, hold = moved ? 0 : was.held, want = debt + hold;
        if (!Math.round(debt) && !clamped && !(hold > 0.5 && limit - before > 0.5)) { was.rest = debt; return false; }
        // While a gesture still moves the feed (a key's page, a finger's fling, a wheel's steps and a trackpad's glide,
        // which arrives as them), or a rubber band, what moved the line is drawn (the feed's content moved, not its
        // scroll) and written once the feed rests (pay). A write would stop the motion, or cross a step the engine has
        // already scrolled and the page has not heard of: WebKit then keeps the page's place and the screen's apart, a
        // blank band where nothing was painted, until the reader scrolls again (bugs.webkit.org 262287).
        const drawing = travels();
        // Taken back in the frame the growth is laid out, before it is painted, in whole pixels. No further than the feed
        // reaches: a write that moves nothing still stops a scroll the engine animates (chat_render_batch.js), and what is
        // drawn takes the end with it.
        const reach = drawing ? drawable(Math.round(want))
            : Math.round(Math.max(-before, Math.min(Math.round(want), limit - before)));
        if (reach && drawing) draw(owedShift + reach);
        else if (reach) shift(reach);
        // Where this owner leaves the feed, the next look's measure of a move (`stood`): what is drawn under a rubber
        // band moves the end, so it is where the band lets the feed reach once drawn.
        was.top = reached();
        // What the take-back left of what was wanted: what lies past the feed's end, to its last part of a pixel, holds the
        // bookmark's rows below their place (heldByLimit); of the rest a part of a pixel is carried, what the top cut
        // short is not.
        const after = drawing ? before + reach : reached(), short = want - (after - before);
        const cut = Math.max(0, short - Math.max(0, limit - after)), left = short - cut;
        carry((drawing ? before : after) - (moved ? before : stood));
        // Where the line lies now, held by `cut` below its place: a reflow puts it back from here (reflow).
        was.held = cut; was.flow = flowTop(was.node);
        was.rest = Math.abs(left) < 1 ? left : 0;
        rebase(viewportAnchor);
        if (drawing) { if (reach) watch(); }  // written once the feed rests (rest)
        else {
            // This scroll moved no passage: read, it keeps the bookmark (`viewportTop`), as a reflow's write.
            tookBack = moved ? null : after;
            if (!moved) viewportTop = after;
        }
        if ((cut > 0.5) !== (hold > 0.5)) listen();  // the rows after the line heard while it is held, no longer
        return !drawing && Boolean(reach);
    };
    // What was drawn under an animation (`owedShift`) is written into the feed's scroll once nothing moves it, or before
    // anything places or keeps the place (a navigation, the room left or its place captured), in the task the content is
    // put back: nothing moves on screen. The end moved with the content, so it always takes it; room drawn above the
    // first row is let go as the scroll reaches the top (readScroll), so the top takes the rest.
    function pay() {
        const owed = owedShift;
        // A feed not laid out (a room hidden by display) keeps it drawn: shown again, it is written then (request).
        if (!owed || !feed.clientHeight) return;
        const from = reached();
        draw(0);
        if (!alive()) return;
        // Put back, the content may end short of where the scroll stood (an engine then pulls it in at once): written
        // from where the reader was, by as much as was drawn, as far as the feed now reaches.
        const reach = Math.round(Math.max(0, Math.min(from + owed, end())) - feed.scrollTop);
        if (reach) shift(reach);
        const after = reached();
        carry(after - from);
        if (lastPlace) lastPlace.top = after;
        if (Math.abs(owed - (after - from)) > 0.5) rebase(viewportAnchor);
        // Its scroll, read, keeps the place (readScroll), as a take-back's.
        if (after !== from) { state.top = after; tookBack = viewportTop = after; }
    }
    // While the feed's width keeps moving, its rows off the screen keep their size (style.css: lazy rows under
    // [data-resizing]) and only those near the screen are laid out again. A width that moves once (a window
    // jump, a layout switch) is laid out at once, as before. Once a moving width has held, every row is laid out at
    // the final width and the place is re-applied in that frame. The feed's own box counts, not its content width:
    // a scrollbar appearing as history fills the feed is no move, and neither is a feed shown again.
    let rowsWidth = feed.offsetWidth, sinceMove = -1, lazy = false;
    const countFrames = () => requestAnimationFrame(() => {
        if (++sinceMove < (lazy ? HELD_FRAMES : MOVE_FRAMES)) { countFrames(); return; }
        sinceMove = -1;
        if (!lazy) return;
        lazy = false;
        feed.toggleAttribute?.('data-resizing', false);
        if (alive()) state.reflow();
        // Whatever measures rows on a resize waits for this (project_answer.js): a row the browser skipped while the
        // width moved would otherwise be laid out again just to be measured, on every frame of the move.
        feed.dispatchEvent?.(new Event('ouro:feed-width-settled', { bubbles: true }));
    });
    // A width the rows were not last laid out at (`rowsWidth`, noted by each reflow); a feed with no box has none.
    const widthMoved = (now = feed.offsetWidth) => Boolean(now && rowsWidth && now !== rowsWidth);
    const noteWidth = () => {
        const now = feed.offsetWidth;
        if (widthMoved(now)) {
            if (sinceMove < 0) countFrames();
            else if (!lazy) { lazy = true; feed.toggleAttribute?.('data-resizing', true); }
            sinceMove = 0;
        }
        rowsWidth = now;
    };
    // A jump identifies its row even without a history id, as a live text row does before reconciliation.
    const mountedRow = (anchor) => {
        const node = anchor?.node;
        return node?.isConnected && node.parentElement === feed && !anchor.cardChain?.length
            && (anchor.pin === 'jump' || anchor.historyId || node.matches?.('.chat-bubble:is(.user,.assistant):not(.progress):not([data-system-type])'));
    };
    // A nested/card bookmark, a missing row, or a clamp that moves it yields to the normal anchor owner.
    const rowStillPlaced = (anchor) => {
        if (anchor?.pin || !mountedRow(anchor)) return false;
        const node = anchor.node;
        const rect = node.getBoundingClientRect(), box = feed.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0 && rect.bottom > box.top && rect.top < box.bottom
            && Math.abs(flowTop(node) - anchor.offset) <= 0.5;
    };
    // A clamp doesn't choose a new reading place: a later reflow may reach the saved offset again. What the reader went
    // to waits so at the feed's start too: the first page can stand its row there before more comes above it.
    const heldByLimit = (anchor) => {
        const node = anchor?.node, off = () => flowTop(node) - anchor.offset;
        return (anchor?.pin ? pinned(anchor) : node?.isConnected && feed.contains(node)) && !anchor.nested
            && ((reached() >= end() - 1 && off() > 0.5) || (Boolean(anchor.pin) && reached() < 1 && off() < -0.5));
    };
    // A jump keeps its row through preview replacement, then while focused. A field loses its claim even
    // when focus leaves the feed entirely, so the feed sees no focusin. Check at use as well as capture.
    const pinned = anchor => anchor?.pin && drawn(anchor.node) && (anchor.pin === 'press'
        || anchor.node.contains(feed.ownerDocument.activeElement) || (anchor.pin === 'jump' && !ready()));
    const pin = jump => {
        if (jump) chosen = { node: jump, pin: 'jump' };  // focus may follow the landing
        else if (!pinned(chosen)) chosen = null;
        if (!pinned(typing)) typing = null;
        const rect = typing?.node.getBoundingClientRect(), { top, bottom } = rect ? readArea() : {};
        const held = rect && rect.bottom > top && rect.top < bottom && rect.height <= bottom - top ? typing : chosen;
        return held && { ...held, offset: flowTop(held.node) };
    };
    // A bounded box grown with the viewport (an expanded card timeline, style.css) can clamp its own scroll though its top
    // stays put: the passage read in it drops by the clamp. The outer feed lifts the box by that much instead (`shift`),
    // and a box left unmoved since gets its scroll back as far as it reaches once it can (the keyboard rising again).
    const keepPassage = anchor => {
        const box = anchor.node;
        if (anchor.shift && box.scrollTop === anchor.left && anchor.inner !== anchor.left) {
            box.scrollTop = anchor.inner;
            if (box.scrollTop !== anchor.left) viewportMoved();
        }
        const clamp = anchor.inner - box.scrollTop;
        anchor.shift = clamp > 0.5 && box.scrollTop >= box.scrollHeight - box.clientHeight - 1 ? clamp : 0;
        if (anchor.shift) put(feed.scrollTop + anchor.shift);
        anchor.left = box.scrollTop;
    };
    // The reader's own movement in that box; a clamp (below the last place, at the new limit) is geometry's.
    const noteInner = (anchor, box) => {
        const top = box.scrollTop;
        if (top < anchor.inner && top >= box.scrollHeight - box.clientHeight - 1) return;
        anchor.offset -= anchor.shift; anchor.shift = 0; anchor.inner = top;
    };
    // The feed moved toward its start since its last scroll was read, and onto its end: an end that came nearer pulled it.
    const endPull = (top) => scrolledTo !== null && top < scrolledTo - 0.5 && top >= end() - 0.5;
    // The feed's scrolls noted since its place was last read (`observe`): read before anything places or captures it.
    // `own`: the app's own move (a jump to a row), whose place is where it moved, never geometry taken back.
    function readScroll(own = false) {
        if (!scrollNoted) return;
        scrollNoted = false;
        if (!visible()) { focusFrom = null; return; }
        reband();
        // Room drawn above the first row (something above shrank) that the scroll has run into is let go as it is read:
        // the rows rest at the top as under a written scroll, nothing left for the rest to move (pay).
        const past = owedShift < 0 ? drawable(0) : 0;
        if (past) { draw(owedShift + past); rebase(viewportAnchor); }
        const reveal = !own && takeReveal();
        focusFrom = null;
        // The scroll of the owner's own take-back moves no line: the line it kept, with the part it carries, stays (a
        // search may find its neighbour at the band's edge and drop that part). The row a reflow puts back is read again,
        // as after any scroll: a take-back of what grew inside that row moved it.
        const kept = !own && !reveal && !dragging && !intent && reached() === tookBack ? lastPlace : null;
        tookBack = null;
        // Geometry taken back as another's scroll is read keeps the passage that scroll moved to, which is then read as
        // the place; the take-back's own scroll, read on the next frame, is this owner's.
        let wrote = false;
        if (!intent && !reveal) {
            if (!own && (!sizes || unheard())) wrote = settle();
            // A drag on the feed itself that moved it, and the scrolls it (or a downward gesture) still owes after its
            // release, follow exactly where it leaves the feed. A resize is no part of a released drag (reflow), even
            // when its clamped scroll arrives first; nor is the app's own write (mutate), whose clamp leaves the feed
            // where it put it. An upward gesture's first scrolls, still near the end, follow nothing; a downward one that
            // came near the end follows on, whatever grows there before it lands.
            if (dragging === 'released' && feedBox() !== grip?.box) dragging = '';
            // A scroll no gesture made that leaves the end can still be the end's own pull, read before the size that
            // caused it: HTML runs the scroll steps and the frame before it delivers resize observations, and a
            // ResizeObserver has no records to take before then, so a layout forced between frames that clamps the feed to
            // a shrunk end, with a growth laid out past it since, is read first. That pull is no farther up than the boxes
            // heard lost (shrunk), or than NEAR_END (one that shrank and grew again shows only its growth): following
            // stands where it pulled the feed, whose end the size delivered keeps (keepEdge). A hold's own move toward
            // newer stands where it carried the follower; a later backward reveal is measured from that place.
            if (drags() && (dragging === 'held' || reached() !== grip.placed)) state.stick = end() > 0 && state.nearBottom();
            else if (dragging === 'owed' && owedDir > 0) state.stick = sticking || (end() > 0 && state.nearBottom());
            else if (!own && !dragging && sticking) {
                const up = edge - reached();
                if (leftEnd()) {
                    if (up > 0 && up <= Math.max(NEAR_END, shrunk() + 1)) stand();
                    else state.stick = false;
                } else if (up < -1 && holding()) stand();
            }
            const top = reached();
            // A delayed wheel scroll can already be under a press. Compare with the press, before the gesture frame
            // updated state.top. A resize clamp or the jump's own scroll likewise chooses no new place.
            const nestedGeometry = dragging ? viewportAnchor?.pin === 'press' && top === lastPlace?.top
                : (viewportAnchor?.nested || pinned(viewportAnchor)) && (top === state.top || settledBox !== feedBox());
            // Nor does the scroll of a place a reflow wrote (`viewportTop`; a gesture forgets it), read only once the box
            // changed again (a resize before its frame): in its own event it moved nothing, and the next reflow keeps
            // the place without searching the rows for it.
            const echo = !dragging && viewportTop !== null && settledBox !== feedBox();
            // A resize waiting on an animation (`relayout`) leaves the rows where the new width wrapped them until the feed
            // rests. A scroll then that moved the feed nowhere since its last scroll was read, or only toward its start
            // onto an end that came nearer (the resize's own pull), is no move of the reader's: it reads no place there,
            // and the reflow puts back the passage read before the resize. The animation's own travel is the reader's,
            // read as any (reflow).
            const travel = scrolledTo === null ? NaN : top - scrolledTo;
            const pulled = endPull(top);
            const turned = relayout && (Math.abs(travel) <= 0.5 || pulled);
            // Rows a width wrapped anew that no reflow has laid out yet (chat.js hears the size a frame later) are read
            // nowhere. HTML runs a resize before the scroll steps, so a step the reader's gesture took before the width
            // moved is read only now: it moved the place read in the old rows by as much.
            const unlaid = (!own && lastPlace?.size === null) || (width !== feed.clientWidth && widthMoved());
            const across = unlaid && Boolean(dragging) && Math.abs(travel) > 0.5 && !pulled && Boolean(viewportAnchor);
            state.top = top;
            if (across) { viewportTop = null; shiftPlace(travel); if (lastPlace) lastPlace.top = top; }
            else if (!unlaid && !nestedGeometry && !echo && !turned && (dragging || viewportTop !== top || settledBox !== feedBox())
                && !heldByLimit(viewportAnchor)) { chosen = null; state.remember(relayout); }
            else viewportTop = null;
        }
        if (lastPlace?.size !== null || own || reveal) see();
        if (drawn(kept?.node) && lastPlace?.size === kept.size) lastPlace = { ...kept, anchor: lastPlace.anchor };
        if (wrote && !kept && !dragging && !intent) tookBack = viewportTop = reached();
        scrolledTo = reached();
        listen();
        updateButton();
    }
    // A scroll's frame (observe): its place, then the room's other readers (the bookmark, read receipts). A navigation, the
    // room left or its place captured first runs a frame still due: the passage the reader last scrolled to is the one
    // kept and read.
    const readFrame = () => { scrollQueued = false; if (alive()) { readScroll(); afterScroll(); } };
    let flushBoxes = () => {};
    // Before a write, a reflow or a gesture: a scroll still unread is read, and what an observer would still deliver
    // (unheard) is settled; a line moved with nothing heard changing (a margin) is where it lies (fold).
    const catchUp = () => {
        flushBoxes();
        if (scrollNoted) readScroll();
        else if (!takeReveal()) {
            if (!sizes || unheard()) settle(); else fold();
        }
    };
    const state = {
        top: 0,
        // Following the newest message: from where the feed stands as it begins (`edge`), so a move away ends it (leftEnd).
        // A reader who stops following owes no end (edgeOwed).
        get stick() { return sticking; },
        set stick(on) { if (on) stand(); else edgeOwed = false; sticking = Boolean(on); },
        // Whether the owner's own gesture moved the feed last, not the app's navigation (a waiting pill's jump to a
        // question, ↓, a quote): the phone composer folds only for the owner's own reading (composer_fold.js).
        ownMove: false,
        get generation() { return generation; },
        // The unread opening still owed (`claim(true)`): its claim's generation, else null.
        get arriving() { return arriving === generation ? arriving : null; },
        get returning() { return returning === generation; },
        get pending() { return Boolean(intent); },
        get target() { return intent; },
        get approximate() { return approximate; },
        get resting() { return resting(); },
        /** How much of the feed's content lies above what it shows, a take-back drawn included: history reads older
         * rows once a gesture nears it (chat.js). */
        get fromStart() { return reached() + owedShift; },
        /** Whether the feed's box is the one the last reflow laid out; if not, the room owes it a reflow, also for a box no
         * ResizeObserver hears: a scrollbar come or gone whose lane the rows give back (chat.js updateMessagesPadding). */
        get settled() { return feedBox() === settledBox; },
        /** Whether a picture's load owes the place no reflow: the owner hears what the load changes (`listen`), the boxes
         * around the line read (settle) or, for a reader following the newest message, the feed's rows, whose end is then
         * kept as a finger or a press allows (keepEdge). Without an observer, or with a place pending, the load reflows. */
        get held() { return !intent && Boolean(sizes) && (heardFor === null ? sticking : drawn(lastPlace?.node)); },
        /** `task` runs at the feed's next rest while the room shows and no place is pending; one answering false waits
         * for the rest after. Nothing else (a write, a press, a navigation) waits on it. */
        whenResting(task) { restTasks.add(task); watch(); return () => restTasks.delete(task); },
        releaseHold() { if (alive() && visible()) restAgain(); },
        /** Where `node` can change by up to `extent` feed px (default: its share of the flow) without moving a line in
         * the read band: 'above' it (a write keeping what follows it, `keep`), 'below' it (the feed's end need not rise
         * to fill it), else false while any of it shows. A node already gone is true. */
        unseen(node, extent = null) {
            if (!node?.isConnected || !feed.contains(node)) return true;
            const rect = node.getBoundingClientRect(), box = feed.getBoundingClientRect(), view = band() || box;
            if (!(rect.height > 0)) return true;
            if (rect.bottom > view.top && rect.top < view.bottom) return false;
            const scale = box.height / (feed.offsetHeight || feed.clientHeight) || 1;
            if (extent === null) {
                // Its going takes its share of the flow, the gap beside it included: up to the next drawn row's top,
                // or for the last, from the row before it.
                const drawn = (step) => { let row = step(node); while (row && !row.getClientRects?.().length) row = step(row); return row; };
                const next = drawn((row) => row.nextElementSibling), prev = drawn((row) => row.previousElementSibling);
                extent = (next ? next.getBoundingClientRect().top - rect.top
                    : rect.bottom - (prev ? prev.getBoundingClientRect().bottom : rect.top)) / scale;
            }
            // Above, the feed scrolls back by as much (never past its top); below, the feed's end keeps that much to spare.
            if (rect.bottom <= view.top) return reached() + owedShift >= extent ? 'above' : false;
            return end() - reached() >= extent ? 'below' : false;
        },
        remember(force = false, box = null, jump = null) {
            viewportTop = null;
            if (intent || !visible() || (!force && width !== feed.clientWidth)) return;
            const boxTop = box ? flowTop(box) : 0;
            if (box && !Number.isFinite(boxTop)) return;
            width = feed.clientWidth;
            anchorOrigin = feedOrigin();
            anchorWindow = desktopWindow();
            // `offset`: the box's place while it is scrolled to `inner`, where the reader last moved it; `shift`: the lift
            // standing in for its clamp (keepPassage).
            viewportAnchor = box ? { node: box, offset: boxTop, nested: true, inner: box.scrollTop, shift: 0 } : pin(jump) || anchors.capture();
            see();
        },
        reflow(writeGeometry) {
            catchUp();
            const previousRowsWidth = rowsWidth, from = reached();
            const pulledIn = endPull(from);
            // The resize already changed layout. Apply reserves and any resulting composer remeasure before the one
            // restoration, not as a second capture/rebase over the same feed. This callback writes geometry only.
            if (writeGeometry) {
                mutationDepth++;
                try { writeGeometry(); } finally { mutationDepth--; }
            }
            reband();  // the composer's room taken or given past a rubber band moved its end, no row
            noteWidth();
            // The animation a gesture still owes scrolls to, and a rubber band, are the reader's: a resize neither
            // writes under them (a write stops it short) nor ends them, so its own last scroll still decides following.
            // The resize lays out once the feed rests, no part of the gesture.
            if (travels()) {
                // The end a taller box brought nearer has pulled the feed in, and the room the composer takes past it then
                // leaves the feed short of that end. No step of the reader's: their travel is measured from here (readScroll).
                if (pulledIn) scrolledTo = reached();
                relayout = true; watch(); return;
            }
            if (dragging === 'released') dragging = ''; // a resize is no part of a released drag
            if (intent) { if (visible()) settledBox = feedBox(); state.position(); return; }
            if (!visible()) return;
            const nextOrigin = feedOrigin();
            if (nextOrigin !== anchorOrigin && viewportAnchor) shiftPlace(nextOrigin - anchorOrigin);
            anchorOrigin = nextOrigin;
            const heightOnly = writeGeometry && lastPlace?.size !== null && previousRowsWidth === rowsWidth
                && width === feed.clientWidth && !lazy && !dragging;
            // A follower held (a finger, a press) has the passage kept as any reader's, and the end once that lets go.
            const follow = following();
            const kept = heightOnly && !follow && rowStillPlaced(viewportAnchor);
            let keptNested = false;
            if (follow) {
                if (!heightOnly || !state.nearBottom(0)) put(feed.scrollHeight);
            } else if (!kept && (viewportAnchor?.pin !== 'field' || pinned(viewportAnchor))) {
                // A width that moved wraps every row anew: the passage read stays where it was read (less what the feed's
                // end held it below that), whatever wrapped above it in its row (DESIGN "Resizing"), and the words read in
                // it where they were, however it wraps them (wordAt); the bookmark puts back its own row, and its row once
                // that passage is gone.
                const line = !heightOnly && !viewportAnchor?.nested && lastPlace?.anchor === viewportAnchor
                    ? survivor(lastPlace) : null;
                const words = line && line.node === lastPlace.node ? wordTop(line.node, lastPlace.word) - lastPlace.word?.dy : NaN;
                const delta = line && line.node !== viewportAnchor.node
                    ? flowTop(line.node) - (lastPlace.flow - lastPlace.held) - line.gap + (Number.isFinite(words) ? words : 0) : NaN;
                if (Number.isFinite(delta)) {
                    const before = reached();
                    if (Math.abs(delta) > 0.5) put(feed.scrollTop + delta);
                    // What the feed's end kept of that move holds the passage below its place, as a take-back's (settle):
                    // the bookmark's rows are where they are now, held by as much.
                    lastPlace.held = reached() >= end() - 1 ? Math.max(0, delta - (reached() - before)) : 0;
                    rebase(viewportAnchor);
                } else keptNested = restore(viewportAnchor) && viewportAnchor?.nested === true;
            }
            if (keptNested) keepPassage(viewportAnchor);
            settledBox = feedBox(); state.top = reached();
            carry(state.top - from);
            // A drag that decided the place keeps it, not a row its clamp held from where it lay.
            const keptHeld = !(grip?.box && dragged()) && !follow && !kept && (pinned(viewportAnchor) || heldByLimit(viewportAnchor));
            // A later reflow still belongs to the box edge, not a line the reader can move inside it.
            // A box that is gone or hidden fails restore and is reselected by the ordinary anchor owner. A row put back
            // still stays the row read through a passing layout (a rotation): a fresh search there would pick another
            // row of the band, and the way back would land a line off.
            if (keptNested || keptHeld || (heightOnly && follow) || (!follow && rowStillPlaced(viewportAnchor))) {
                width = feed.clientWidth;
                if (follow) viewportAnchor = null; // an edge follower has no reading row to reselect
                viewportTop = state.top;
            } else { state.remember(true); viewportTop = state.top; }
            if (sticking && !follow) edgeOwed = true;
            see();
            updateButton();
            restAgain();
        },
        /** The feed's own scroll event only notes the move: an engine may send several a frame. Its place is read once,
         * on that event's frame, before the room's other readers (`afterScroll`), still before paint (readFrame). */
        observe() {
            scrolls++; scrollNoted = true;
            restAgain();  // a scroll no gesture made (a pill's landing, a reveal) still ends in a rest that looks again
            if (scrollQueued) return;
            scrollQueued = true;
            requestAnimationFrame(() => { if (scrollQueued) readFrame(); });
        },
        /** An app move (jump, Back). Keep its destination where it actually landed, even when the short preview
         * left it below the header. A second alignment on arrival would move the answers under the reader. */
        scroll(node = null) {
            scrolls++; scrollNoted = true;
            restAgain();
            readScroll(true);
            if (drawn(node)) state.remember(true, null, node);
        },
        nearBottom: (threshold = NEAR_END) => end() - reached() <= threshold,
        /** The chat calls this after drawing a new ordinary reply, never on a row update. */
        replyArrived(node) { if (mutationDepth) reply = node; },
        /** Where `node` lies in the feed's flow, in feed px from its top edge: the bookmark's measure too (chat.js). */
        flowTop,
        /** `keep` holds a node for one write. With `fromPress`, its control becomes the passage read while detail arrives.
         * A gesture retiring its transform may give `keepViewportTop` instead: the node's drawn top at the press,
         * in viewport CSS pixels, to restore in flow.
         * `remoteContent: true` uses the write result; a grouped write can report arrival separately with a predicate. */
        mutate(write, { forceFollow = false, remoteContent = false, excludeAnchorNode = null, keep = null, keepViewportTop, fromPress = false } = {}) {
            if (typeof write !== 'function') return undefined;
            if (!alive()) return false;
            if (mutationDepth) return write();
            const arrived = result => typeof remoteContent === 'function' ? remoteContent() : remoteContent && result;
            if (intent || !visible()) {
                // A pending bookmark owns placement. A hidden write keeps the live passage (words and fallbacks),
                // but invalidates its observed box: reflow, not a size report or a scroll echo, puts it back.
                if (intent) lastPlace = null;
                else if (lastPlace) lastPlace.size = null;
                mutationDepth++;
                try {
                    const result = batch(write, afterWrite); afterWrite();
                    if (!state.stick && arrived(result)) activity();
                    return result;
                } finally { mutationDepth--; reply = null; }
            }
            catchUp();
            // The native last step may be laid out before its scroll event. Test that step against the old end now,
            // before the write moves it. Only a confirmed feed gesture, still in its geometry, can lend that edge.
            if (!sticking && owedDir > 0 && owedLimit > 0 && !relayout && focusFrom === null
                    && settledBox === feedBox() && owedLimit === end() && spent() && !pulled()
                    && reached() > Math.max(edge, state.top, tookBack ?? 0) + 1) state.stick = true;
            // A follower held (a finger, a press, an animation on its way) has the passage kept as any reader's, and the
            // end once that lets go (keepEdge); Send and ↓ (`forceFollow`) go to the end at once.
            const staying = forceFollow || (sticking && !leftEnd()), follow = forceFollow || (staying && !holding());
            const opener = !keep && !dragging ? menuPlace() : null;
            if (opener && !excludeAnchorNode?.contains?.(opener)) keep = opener;
            const fixed = !follow && !keep?.isConnected && !dragging && !excludeAnchorNode
                && (heldByLimit(viewportAnchor) || (viewportAnchor?.pin === 'field' && pinned(viewportAnchor) && reached() === lastPlace?.top));
            const keepPlace = !follow && keep?.isConnected && !drags() && !flight() && !pulled();
            const anchor = follow ? null : keep?.isConnected ? { node: keep, offset: flowTop(keep) }
                : fixed ? viewportAnchor : anchors.capture(excludeAnchorNode, { duringWrite: true });
            // Capture before the write. Only a newly drawn reply chooses this alternative;
            // the window, unlike the feed, does not grow when its content or scrollbar does.
            const currentWindow = remoteContent && (fixed || travels()) && anchorWindow && mountedRow(viewportAnchor)
                && desktopWindow();
            const outgrown = currentWindow && (currentWindow.width !== anchorWindow.width
                || currentWindow.height > anchorWindow.height);
            const shown = fixed && outgrown ? anchors.capture() : null;
            // The line read (the words below a diagram that refits, a block a live part grows above, the row after one only
            // its padding brings into the band) is kept itself, else what followed it in its row (survivor); the
            // bookmark's row, its keys and the rows after it only once both are gone. The bookmark's node, and a box around
            // it (one the reader scrolls inside, kept by its own scroll: chat_render_batch.js), is no passage.
            const passable = (node) => {
                for (let box = anchor.node; box && box !== feed; box = box.parentElement) if (box === node) return false;
                return drawn(node) && !excludeAnchorNode?.contains?.(node);
            };
            const line = fixed || keep?.isConnected || !anchor?.node ? null
                : passable(lastPlace?.node) ? lastPlace.node : placeOf(anchor.node);
            const passage = line && passable(line) ? { node: line, flow: flowTop(line), next: nextIn(line), gap: 0 } : null;
            if (passage?.next) passage.gap = flowTop(passage.next) - passage.flow;
            const height = feed.scrollHeight, top = reached();
            const box = !follow && viewportAnchor?.nested ? viewportAnchor.node : null, stood = box ? flowTop(box) : 0;
            const finishRebase = !fixed && anchor?.scrollBox ? trackScrollRebase(anchor.scrollBox) : null;
            mutationDepth++;
            let result;
            // The write's deferred reads (layout_batch.js) run once its rows have settled, before the place is restored.
            try { result = batch(write, afterWrite); afterWrite(); return result; }
            finally {
                mutationDepth--;
                // Exclude only the scroll the box spent keeping its line. Following newer lines and other inner
                // movement still pass through restore as scroll. An older bookmark stays at its recorded position.
                if (finishRebase) anchor.boxScrollTop += finishRebase();
                const replied = reply?.parentElement === feed, keepShown = shown && replied;
                reply = null;
                if (visible()) {
                    // What the write put in or took out past a rubber band (a reply arriving below it) moved its
                    // end, no row as drawn (reband): the bookmarks taken before it are measured from that end too.
                    const unbanded = reband();
                    for (const mark of unbanded ? [anchor, shown] : []) {
                        if (mark && mark !== viewportAnchor) shiftAnchor(mark, -unbanded);
                    }
                    // Restore only the drawn delta left by the write. A surviving transform still draws its own
                    // share; the flow bookmark, clamps and scroll compensation otherwise keep their usual meaning.
                    if (keepPlace && Number.isFinite(keepViewportTop) && !pulled() && drawn(keep)) {
                        anchor.offset = flowTop(keep) + topIn(keep, keepViewportTop) - topIn(keep);
                    }
                    const kept = survivor(passage);
                    const moved = kept ? flowTop(kept.node) - passage.flow - kept.gap - unbanded : NaN;
                    if (follow) {
                        draw(0);  // the end is the place
                        if (forceFollow || height !== feed.scrollHeight) put(feed.scrollHeight);
                        else if (reached() !== top) put(top);
                    } else if (travels()) {
                        // Under an animation or a rubber band the write's shift is drawn, as geometry's (settle), and
                        // written once the feed rests; Home, landing on the feed's start, keeps nothing on its way.
                        if (!flight()) drawBack(Number.isFinite(moved) ? moved : unappliedShift(anchor));
                    } else if (keepShown || !Number.isFinite(moved)) restore(keepShown ? shown : anchor);
                    // As a bookmark's row is put back (chat_render_batch.js restoreNode).
                    else if (Math.abs(moved) > 0.5) put(feed.scrollTop + moved);
                    if (!staying && arrived(result)) activity();
                    // The write's own move carries a held follower's edge (carry), once: following is set only where it
                    // begins or ends, as setting it puts the edge where the feed now stands.
                    state.top = reached();
                    carry(state.top - top);
                    if (follow || staying !== sticking) state.stick = staying;
                    if (staying && !follow) edgeOwed = true;
                    if (grip && dragging === 'released' && state.top !== top) grip.placed = state.top;
                    // A write (a state poll, a live frame) captures whatever line is passing. A box the reader scrolls
                    // stays the place, moved by as far as the write moved the box itself (not by a lift the feed's limit
                    // may not have applied); so does a row the limit still holds back. A width not laid out yet (a resize
                    // waiting on an animation) is read nowhere: the place read before it is the one its reflow puts back.
                    // Nor is a height while the place is still the one read before it, unless this write chose another: a
                    // line it was told to keep, a reply in a desktop window that grew (as at rest).
                    const waits = travels() && settledBox !== feedBox() && lastPlace?.anchor === viewportAnchor
                        && !keep?.isConnected && !(outgrown && replied);
                    const boxKept = !dragging && box?.isConnected && feed.contains(box);
                    // A disclosure outside that box is what the reader went to: geometry can pick the timeline below it.
                    const pressed = fromPress && !staying && keepPlace && drawn(keep) && !box?.contains(keep);
                    if (staying) chosen = null; else if (pressed) chosen = { node: keep, pin: 'press' };
                    if (keepShown || pressed) state.remember(true);
                    else if (boxKept || (!follow && (waits || (!dragging && heldByLimit(viewportAnchor))))) {
                        if (boxKept) viewportAnchor.offset += flowTop(box) - stood - unbanded;
                        viewportTop = null;
                    } else state.remember();
                    see();
                    updateButton();
                    restAgain();
                }
            }
        },
        cancel(keepOwed = false) {
            // A scroll still unread is read (and what grew under it settled) first: a navigation or the room's leaving
            // starts where the reader is, with what that place reports (a read receipt) said. From rest only a size not
            // heard yet is settled: a change no size explains (a margin) is no debt of the reader's gesture, which keeps
            // the passage where it finds it.
            rowsStand(feed);
            if (!keepOwed && scrollQueued) readFrame();
            catchUp();
            const busy = state.returning;
            generation++; scheduled = false; intent = chosen = typing = null; dragging = ''; grip = null; owedLimit = null;
            // A navigation writes from the place shown: what is drawn is written first. A gesture going on keeps it drawn.
            if (!keepOwed) pay();
            const notify = approximate;
            approximate = false; state.remember(true);
            if (notify) changed(); else if (busy) updateButton();
        },
        /** One navigation (↓), including its later history load: the reader's
         * own gesture supersedes it, even one a bounded box absorbs. */
        claim(arrive = false, automatic = arrive) {
            // A return can precede the shared cursor: automatic, even with no known unread arrival.
            if (!automatic) onNavigate?.();
            state.cancel();
            state.ownMove = false;
            const token = claimed = generation;
            arriving = arrive ? token : null;
            return () => token === generation;
        },
        /** ↓ (`current`: its claim) waits while the present is read: drawn busy on ↓ until `wait(current, false)`
         * once that read has landed or failed, or until the reader's own gesture or another navigation supersedes
         * the claim. A superseded claim's end changes nothing of a newer one. */
        wait(current, waiting = true) {
            if (!alive() || !current()) return;
            returning = waiting ? generation : null;
            updateButton();
        },
        bindGestures(navigate) {
            // `held`: pressed element inside the feed (such as a nested box whose own scrollbar is dragged), distinct from
            // `dragging === 'held'` (the outer feed scrollbar).
            let touchY = null, pressed = null, latched = null, wheelAt = -Infinity, boxScrolled = null, gestures = 0, held = null;
            let touchStart = null, axis = null;  // where the touch began, and its axis once decided
            let forwardTouch = null;  // the frame that confirmed a downward feed swipe still following its end
            // A gesture toward newer begun at the live edge, its frame still due (`${generation} ${box}`): the next one,
            // nothing else between them, begins there too while it begins no farther back than that one stood (`edge`).
            let standing = '';
            const doc = feed.ownerDocument;
            // Keys scroll the focused control's scroller or, with nothing focused,
            // the one last pressed; neither sends keydown to the feed itself.
            const keyOrigin = ({ target, key }) => feed.contains(target)
                ? (key === ' ' && target.closest?.('button, a[href], summary, [role="button"]') ? null : target)
                : (target === doc.body || target === doc.documentElement ? pressed : null);
            // A bounded box (full output, Review detail, card timeline) that can
            // still move absorbs the gesture; only at its edge does the feed move.
            const nestedScroller = (node, direction) => {
                for (let box = node; box && box !== feed; box = box.parentElement) {
                    if (!(box.scrollHeight > box.clientHeight + 1)
                        || !/auto|scroll|overlay/.test(doc.defaultView?.getComputedStyle?.(box)?.overflowY || '')) continue;
                    if (!direction || (direction < 0 ? box.scrollTop > 0 : box.scrollTop + box.clientHeight < box.scrollHeight - 1)) return box;
                }
                return false;
            };
            // A native drag or a context menu takes a press over: WebKit then sends neither pointerup nor pointercancel
            // (a link dragged, a Ctrl+click on macOS), so either lets every press go.
            const takeover = ['dragstart', 'contextmenu'];
            // What the engine animates after a gesture owes it the feed's scrolls, a write would stop it short: down until
            // the feed's end, which then follows; up, while below the feed's top.
            const owes = (direction) => end() > 0 && (direction > 0 ? !state.nearBottom() : reached() > 0);
            const gesture = event => {
                if (event.type === 'pointerup' || event.type === 'pointercancel' || takeover.includes(event.type)) {
                    // Released, a press on the feed itself decides by where its drag leaves the feed, or keeps what it
                    // found; an animated gesture's `'owed'` state outlives touch `pointercancel`/`pointerup` until the
                    // feed rests (`watch`).
                    held = null;
                    // That pointer let go, or the engine took the press over: the rest looks again.
                    const pressing = presses.size;
                    if (takeover.includes(event.type)) presses.clear(); else presses.delete(event.pointerId);
                    if (presses.size < pressing) restAgain();
                    if (dragging === 'held') {
                        if (dragged()) state.stick = end() > 0 && state.nearBottom();
                        else { state.stick = grip.follow; edgeOwed ||= grip.follow; }
                        dragging = 'released'; grip.box = feedBox(); grip.placed = null;
                        stir();  // its last scrolls may still arrive
                    }
                    return;
                }
                if (event.type === 'pointerdown') {
                    pressed = feed.contains(event.target) ? event.target : null;
                    held = pressed !== feed ? pressed : null;
                    if (pressed) rowsStand(feed);
                    // A primary mouse or pen button held on what the feed shows (text being selected, a box's own
                    // scrollbar) holds the rest as a still finger does, until that same pointer lets go.
                    if (held && event.button === 0 && event.pointerType !== 'touch') { presses.add(event.pointerId); grasp(event.target); }
                    // A finger between rows is already held by touchstart, not a scrollbar drag.
                    if (event.target === feed && event.pointerType !== 'touch') {
                        const follow = sticking;
                        state.cancel(); state.stick = false; state.ownMove = true; dragging = 'held';
                        grip = { at: reached(), follow, box: null, placed: null };
                    } else if (dragging !== 'owed') dragging = '';
                    return; // a scrollbar drag owns position, not archive traversal
                }
                // A second finger makes the touch a pinch, which only magnifies: no reading, paging or keyboard
                // dismissal, until a new one-finger touch begins.
                if (event.type === 'touchstart' || event.type === 'touchmove') {
                    if (event.touches?.length > 1) axis = 'pinch';
                    if (axis === 'pinch' && (event.type === 'touchmove' || event.touches?.length > 1)) return;
                }
                if (event.type === 'touchstart') {
                    const t = event.touches?.[0];
                    touchY = t?.clientY; touchStart = { x: t?.clientX ?? 0, y: t?.clientY ?? 0 }; axis = null; latched = null;
                    return;
                }
                if (event.type === 'touchmove' && axis !== 'y') {
                    // The axis is decided once, as drawer_drag.js decides it: a sideways finger (the drawer, a swipe to
                    // reply) is not reading, nor is the drift before the axis is decided (it ended following).
                    const t = event.touches?.[0];
                    const dx = Math.abs((t?.clientX ?? touchStart?.x ?? 0) - (touchStart?.x ?? 0));
                    const dy = Math.abs((t?.clientY ?? 0) - (touchStart?.y ?? t?.clientY ?? 0));
                    if (axis === null && dy >= DRAG.slop && dy >= dx) axis = 'y';
                    else if (axis === null && dx >= DRAG.slop && dx > DRAG.axisRatio * dy) axis = 'x';
                    if (axis !== 'y') return;
                }
                const origin = event.type === 'keydown' ? keyOrigin(event) : event.target;
                if (event.type === 'keydown' && (event.defaultPrevented
                        || event.target?.closest?.('input, textarea, select, [contenteditable="true"]')
                        || !['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' '].includes(event.key)
                        || !origin || !visible() || veiled())) return;  // a key pressed elsewhere is no reading of a room left
                const y = event.touches?.[0]?.clientY;
                const direction = event.type === 'wheel' ? Math.sign(event.deltaY)
                    : event.type === 'keydown' ? (['ArrowUp', 'PageUp', 'Home'].includes(event.key) || (event.key === ' ' && event.shiftKey) ? -1 : 1)
                    : Math.sign((touchY ?? y) - y);
                if (event.type === 'touchmove') touchY = y;
                if (!direction) return;
                stir();  // the reader moves: what the engine animates after it, too
                // A browser keeps one wheel burst or touch on the scroller it began on,
                // even once that box reaches its edge; so does this reading.
                const continuing = latched !== null && (event.type === 'touchmove'
                    || (event.type === 'wheel' && event.timeStamp - wheelAt < 200));
                if (event.type === 'wheel') wheelAt = event.timeStamp;
                const nested = continuing ? latched : nestedScroller(origin, direction);
                latched = event.type === 'keydown' ? null : nested;
                takeReveal();  // retire an earlier reveal before this gesture borrows any remaining follow
                // The reader's own box scrolling supersedes a pending place or a ↓
                // still awaiting history, which must not override it later; other
                // layout stays. The feed pages nothing, and following can only
                // end: turning back or reading away from the live edge.
                // An unread opening can still be walking older pages after its first read. Its provisional end
                // belongs to that navigation: a gesture interrupts it, even if the page on its way lands this frame.
                const opening = state.arriving !== null;
                // A ↓ can set stick before its first layout even without a pending history read. Only the actual
                // place (or the gesture's own end below), not that claimed intent, can follow after supersession.
                const follow = state.stick && !state.returning && !opening
                    && (claimed !== generation || state.nearBottom(1));
                const unplaced = intent || state.returning || opening || (claimed === generation && !state.nearBottom(1));
                const absorb = box => {
                    state.stick = follow && direction > 0 && state.nearBottom();
                    // The outer feed may never send a scroll. Hand off to this scroller's edge once,
                    // even when already away from the live edge; its inner lines can still move.
                    if (!state.stick && !(viewportAnchor?.nested && viewportAnchor.node === box)
                            && box?.isConnected && feed.contains(box)) state.remember(true, box);
                };
                if (nested) {
                    // Box scrolling also ends an earlier feed gesture's queued frame and
                    // the scrolls it still owes, though not a scrollbar drag still held,
                    // and an unread opening still owed after its claim reached the present.
                    gestures++; standing = ''; if (dragging !== 'held') dragging = '';
                    if (intent || approximate || state.returning || claimed === generation || arriving === generation) state.cancel(true);
                    absorb(nested);
                    return;
                }
                // Home (and Cmd+Up) lands on the feed's start whatever moves on its way: what is drawn is written first.
                const by = event.type === 'keydown' && (event.key === 'Home' || (event.key === 'ArrowUp' && event.metaKey))
                    ? 'home' : event.type;
                const stood = direction > 0 && standing === `${generation} ${feedBox()}`;
                // cancel clears the old glide. Its forward travel before the scroll event still belongs to that gesture.
                const continuingGlide = direction > 0 && dragging === 'owed' && owedDir > 0 && !spent();
                // Another wheel toward newer can reach the old end before its own frame. Carry the confirmed limit
                // across cancellation only on unchanged geometry, outside any box whose own scroll may still be reported.
                const wheelLimit = !sticking && continuingGlide && by === 'wheel' && owedBy === 'wheel'
                    && owedLimit > 0 && !unplaced && !relayout && focusFrom === null
                    && settledBox === feedBox() && owedLimit === end() && reached() >= Math.max(edge, state.top) - 1
                    && !nestedScroller(origin, 0) ? owedLimit : null;
                entering = by !== 'home' && owes(direction);
                try { state.cancel(by !== 'home'); } finally { entering = false; }
                // A gesture toward an end already followed never leaves it. A reply can move that end
                // before the gesture's frame, even when the feed was too short to scroll at all.
                state.stick = direction > 0 && follow && sticking && !leftEnd(continuingGlide);
                // One toward newer stands where it begins (`edge`, carried by the owner's own writes): what arrives before
                // its frame moves the end, not the reader (below). It begins at the live edge when it follows, when it is as
                // near the end as a gesture's own end is read (nearBottom), or when the one it supersedes began there and it
                // begins no farther back than that one stood: a wheel's or a swipe's next step, a reply landed between them.
                const kept = stood && reached() >= edge - 1;
                if (direction > 0) stand();
                const atEnd = !opening && direction > 0 && feedBox() === settledBox
                    && (sticking || (end() > 0 && (kept || state.nearBottom()))) ? feedBox() : null;
                standing = atEnd ? `${generation} ${atEnd}` : '';
                state.ownMove = true;
                if (owes(direction)) {
                    dragging = 'owed'; owedBy = by; owedDir = direction; owedLimit = wheelLimit;
                }
                const token = generation, own = ++gestures, since = event.timeStamp;
                requestAnimationFrame(() => {
                    if (token !== generation || own !== gestures) return;
                    standing = '';
                    if (!alive() || !visible()) { if (dragging === 'owed') { dragging = ''; pay(); } return; }
                    if (takeReveal()) return;
                    // A browser may move the box before it reports the gesture: when the
                    // box under it scrolled, the gesture was that box's after all.
                    for (let box = origin; boxScrolled?.at >= since - 50 && box && box !== feed; box = box.parentElement) {
                        if (box === boxScrolled.box) {
                            if (dragging === 'owed') dragging = '';
                            latched = box; absorb(box); return;
                        }
                    }
                    // A move back since the gesture began cannot borrow its earlier place at the end.
                    const back = reached() < edge - 1 && !state.nearBottom(1);
                    if (!opening) {
                        state.stick = direction > 0 && ((sticking && !leftEnd()) || (!back && end() > 0 && state.nearBottom()));
                    }
                    // Begun at the live edge, its reader not gone back since and the box as it was, the gesture reached the
                    // end as if what arrived had come after this frame, however far its own first scrolls moved into it:
                    // following begins and keeps the end now, no scroll of the gesture being on its way (under a finger,
                    // once it lets go: keepEdge).
                    if (!state.stick && !back && atEnd === feedBox() && atEnd === settledBox && end() > 0) {
                        state.stick = true; keepEdge();
                    }
                    // A key, wheel or swipe the engine animates may still be moving the feed: like a released drag, its own
                    // later scrolls decide until the feed rests; one that has rested by now owes nothing (its rest may have
                    // written the room above the top this very gesture turned against).
                    if (moving && owes(direction)) {
                        if (dragging !== 'owed') { dragging = 'owed'; owedBy = by; owedDir = direction; }
                        if (direction > 0 && !unplaced && feedBox() === settledBox) owedLimit = end();
                    } else if (dragging === 'owed') dragging = '';
                    if (by === 'touchmove' && direction > 0 && !unplaced && state.stick) forwardTouch = { token, own };
                    state.top = reached();
                    navigate(direction);
                    // Following begun here, at the end with no scroll to read, hears the rows from this frame on.
                    if (state.stick) listen();
                });
            };
            const types = ['wheel', 'touchstart', 'touchmove'];
            for (const type of types) feed.addEventListener(type, gesture, { passive: true });
            // A box's scroll is read on its frame, as the feed's own (observe): a box laid out while its scroll event is
            // delivered can lose its own anchoring in WebKit. `boxScrolled` reads no layout.
            let boxes = null;
            flushBoxes = () => {
                const noted = boxes; boxes = null;
                for (const [box, pressedBox] of noted || []) {
                    if (viewportAnchor?.nested && viewportAnchor.node === box) noteInner(viewportAnchor, box);
                    // A box's own scrollbar dragged, or a box scrolling around a captured inner line: the box is the place.
                    else if (!state.stick && !intent && box.isConnected && feed.contains(box)
                        && (pressedBox || (!mutationDepth && settledBox === feedBox()
                            && box.contains?.(viewportAnchor?.node) && viewportAnchor?.node !== box))) {
                        state.remember(true, box);
                    }
                }
            };
            const noteBoxScroll = ({ target: box, timeStamp }) => {
                if (!box || box === feed) return;
                boxScrolled = { box, at: timeStamp };
                if (boxes) { boxes.set(box, boxes.get(box) || box === held); return; }
                boxes = new Map([[box, box === held]]);
                requestAnimationFrame(() => { if (alive()) flushBoxes(); });
            };
            feed.addEventListener('scroll', noteBoxScroll, { passive: true, capture: true });
            // A focus brought into the feed is revealed by the engine: its scroll, read on the next frame (scrolls are read
            // before frames run), is the reader's move (readScroll); a focus that moved nothing is forgotten then.
            const focused = ({ target }) => {
                // Chromium may already have moved the feed at focusin; WebKit can move it afterwards.
                focusFrom = Math.max(reached(), sticking ? edge : state.top);
                if (!mutationDepth && (takesTyping(target) || chosen?.pin !== 'jump')) grasp(target);  // a mere focus ends no jump
                requestAnimationFrame(() => {
                    if (scrollNoted) return;
                    if (alive()) takeReveal();
                    focusFrom = null;
                });
            };
            feed.addEventListener('focusin', focused, { passive: true });
            const pointer = ['pointerdown', 'pointerup', 'pointercancel', ...takeover];
            doc.addEventListener('keydown', gesture, { passive: true });
            for (const type of pointer) doc.addEventListener(type, gesture, { passive: true, capture: true });
            // A finger anywhere on the page, even a still one, holds the rest until the last finger lifts; a fling may
            // carry the feed on after it.
            // A replaced touch target can still receive touchend without reaching document (chat_row_swipe.js).
            const touchTargets = new Set();
            const endTypes = ['touchend', 'touchcancel'];
            const forgetTargets = () => {
                for (const target of touchTargets) for (const type of endTypes) target.removeEventListener(type, endTouch);
                touchTargets.clear();
            };
            const endTouch = event => {
                if (!touching || event.touches?.length > 0) return;
                // At the live edge the swipe may not have owed any scroll when its frame ran. A reply can then move
                // that edge under the finger, and the lift precede reading its last step. Let the normal glide settle it.
                if (event.type === 'touchend' && !dragging && axis === 'y' && latched === false && edgeOwed && sticking
                        && forwardTouch?.token === generation && forwardTouch.own === gestures && settledBox === feedBox()
                        && !pulled() && reached() >= Math.max(edge, state.top) - 1) {
                    dragging = 'owed'; owedBy = 'touchmove'; owedDir = 1;
                }
                forwardTouch = null;
                touching = false; forgetTargets(); stir();
            };
            // A finger begins a motion as it touches, whichever way it then goes (a sideways or a short one is no
            // drag read here, yet the engine may draw the feed past its end under it): the band it draws is that
            // motion's, through its lift and spring (pulled).
            const presence = event => {
                forwardTouch = null;
                touching = true; stir(); grasp(event.target);
                const target = event.target;
                if (target === doc || !target?.addEventListener || touchTargets.has(target)) return;
                touchTargets.add(target);
                for (const type of endTypes) target.addEventListener(type, endTouch, { passive: true });
            };
            doc.addEventListener('touchstart', presence, { passive: true, capture: true });
            for (const type of endTypes) doc.addEventListener(type, endTouch, { passive: true, capture: true });
            return () => {
                unlisten(); flushBoxes = () => {};
                for (const type of types) feed.removeEventListener(type, gesture);
                feed.removeEventListener('scroll', noteBoxScroll, true);
                feed.removeEventListener('focusin', focused);
                doc.removeEventListener('keydown', gesture);
                for (const type of pointer) doc.removeEventListener(type, gesture, true);
                doc.removeEventListener('touchstart', presence, true);
                for (const type of endTypes) doc.removeEventListener(type, endTouch, true);
                forgetTargets();
            };
        },
        // A place pending, or the room left (`suspend`, shown or not), hears nothing at once: the boxes are handed over
        // anew once the place is read again (`listen`), at their sizes then.
        request() {
            if (scrollQueued) readFrame();
            dragging = ''; grip = chosen = typing = null; pay();
            if (!intent) intent = { scrollTop: state.top, stick: state.stick, historyAnchor: anchors.serialize() };
            unlisten(); state.position();
        },
        capture() {
            if (scrollQueued) readFrame();
            pay();
            const saved = intent || { scrollTop: feed.scrollTop, stick: state.stick, historyAnchor: anchors.serialize() };
            return () => { state.cancel(); intent = saved; unlisten(); state.position(); };
        },
        suspend() { if (scrollQueued) readFrame(); pay(); unlisten(); },
        // Showing the mounted feed is not a saved-place request. Its live line and gesture still own layout.
        shown() {
            if (intent) return state.position();
            if (!visible()) return;
            catchUp(); keepEdge();
            // A hidden write may have moved the passage inside or above its row, or its words may have wrapped anew.
            if (!lastPlace?.size && !following()) state.reflow();
            listen(); restAgain();
        },
        /** An unread room opened (`claim(true)`) lands once on its newest message, `measure()`
         * px from the bottom, unless the reader moved first; `token` is that opening's
         * own claim, so a superseded one spends nothing. Nothing to move (on screen
         * there, unknown, never reached) leaves the claim's own navigation in charge. */
        land(measure, token) {
            if (arriving !== generation || token !== generation || takeReveal()) return;
            arriving = null;
            if (!visible()) return;
            if (scrollQueued) readFrame();  // the reader's last scroll is read where it was, not at the landing
            put(feed.scrollHeight);
            rowsStand(feed);
            const offset = measure();
            if (!offset) return;
            state.cancel();
            put(feed.scrollTop + offset);
            state.top = feed.scrollTop; state.stick = false; state.remember(true); updateButton();
        },
        /** Follows the newest message across the next layouts. `yielding`: a follow nobody asked for (an opening's saved
         * preview) gives way to a navigation that claimed this generation and left the newest message (a Reply). */
        followAfterLayout(yielding = false) {
            const token = generation;
            if (yielding && claimed === token && !state.stick) return;
            let passes = 0;
            const apply = () => {
                if (!alive() || token !== generation || takeReveal()) return;
                put(feed.scrollHeight); state.top = feed.scrollTop;
                state.stick = true; state.remember(); updateButton();
                restAgain();  // an explicit ↓ now wants the new, not the held, end
                if (++passes < 2) requestAnimationFrame(apply);
                else if (claimed === token) claimed = null; // the present is reached: box reading cancels no later layout
            };
            requestAnimationFrame(apply);
        },
        position() {
            if (!intent || scheduled || !visible() || !ready()) return;
            scheduled = true;
            const token = generation, target = intent;
            let passes = 0;
            const apply = () => {
                if (token !== generation) return;
                if (!visible() || !ready()) { scheduled = false; return; }
                // A passive return can meet a hold between its frames. Keep the passage now and let rest follow the end.
                const heldFollow = target.stick && holding();
                if (heldFollow) edgeOwed = true;
                else if (target.stick) put(feed.scrollHeight);
                else {
                    const exact = restore(target.historyAnchor, { exact: true });
                    approximate = !exact && Boolean(target.historyAnchor);
                    if (!exact) {
                        if (!restore(target.historyAnchor, { cardOnly: true })) {
                            put(Math.max(0, Math.min(target.scrollTop || 0, feed.scrollHeight - feed.clientHeight)));
                        }
                    }
                }
                if (!heldFollow && ++passes < 2) { requestAnimationFrame(apply); return; }
                state.top = feed.scrollTop;
                state.stick = target.stick !== false;
                intent = null; scheduled = false;
                // The place put back is heard from this frame on (in a frame, no observer delivering): what grows before
                // the next is taken back, not found there as a margin (fold).
                state.remember(true); listen();
                changed();
                restAgain();
            };
            requestAnimationFrame(apply);
        },
    };
    return state;
}
