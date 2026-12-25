/** The composer's row of capsules folds while the owner reads back through a room's history (owner 19.10, 2A;
 * docs/DESIGN.md "Composer owner controls"), and in a keyboard room too short for it (owner 9.11).
 *
 * On a phone (the stack layout) the row (☰, Swarm, Context, Effort) takes its own line above the field. While the
 * owner scrolls back through the history it folds away: the composer keeps only the field, and ☰, still the row's
 * first control, waits beside it on its last line, beside "+". Scrolling toward the latest, reaching it, focusing the field or opening a capsule
 * brings the row back, and so does any other layout. Like Safari's bars, a direction decides: FOLD.run px one way.
 * A press on ☰, ↓, 📎 or Send is that control's own: the row stays as it is, so nothing slides under the finger
 * before the tap lands. While the owner writes, or the field holds the focus, the row never folds, but in a short
 * keyboard room (measured room height below the bar under 164px, such as Telegram fullscreen's band over a tall keyboard,
 * or a phone held sideways, where the docked room follows a finger's keyboard: keyboard_viewport.js)
 * the row would leave the feed no line of a message: there it folds while the keyboard is up, the field keeping its
 * focus, until the keyboard goes down or the room grows. The room says so by resizing the feed, and the capsules' owner
 * once a capsule has settled closed; a capsule being worked keeps the row.
 *
 * Only the owner's own scroll is a step. It is read from where the newest row stands below the feed's visible
 * bottom, and only between two reads of the same content: older history paged in or let go, a message or a newer
 * page arriving, a row growing and the composer's own reserve change the feed's content height, so the read that
 * sees them starts again from there and neither folds the row nor brings it back by itself. Only while the owner's
 * own gesture has taken the room off its newest row (`readingBack`, chat_reading_position.js) is a scroll the owner
 * reading back: a swipe begun in a card's frame takes its touches away from the feed (a fold then would resize the
 * composer and lay the still-following feed out at its newest row again), and the app's own navigation (the waiting
 * pill's jump to a question) would fold the very pill the owner steps with.
 * style.css draws the fold from two facts on the composer: the row's measured height (`--fold-row-h`, so the line
 * collapses from what it was) and how far ☰ goes down to the field's last line, where "+" stands (`--fold-menu-dy`:
 * read at every fold, a reply staged inside the field making it taller, and again whenever the folded field's height
 * changes, as a draft of several lines wraps anew in the narrower field); `data-fold` holds from the fold until the row
 * is back, `data-folded` while it is folded. */

import { isStackLayout, onLayoutChange } from './layout.js';

export const FOLD = Object.freeze({
    run: 40,      // px read back (or forward) in one direction before the row folds (or comes back)
    away: 80,     // px the newest row lies below the visible bottom before the row may fold
    latest: 24,   // px from the scroll's end: the row is always there
    settle: 340,  // ms of the fold's own motion (style.css), after which an unfolded row lets go of its height
});

// The height a room leaves below its bar (a 56px bar until it is measured); null for a room with no box.
const belowBar = (el) => {
    const room = el?.closest?.('#page-chat, .project-panel') || el;
    const height = room?.getBoundingClientRect?.().height || 0;
    if (!height) return null;
    const bar = room?.querySelector?.('.chat-page-header, .project-panel-bar')?.getBoundingClientRect?.().height;
    return height - (bar > 0 ? bar : 56);
};

// A keyboard room whose measured height below its bar cannot hold the unfolded composer (104px) and 60px of feed.
export const shortRoom = (el) => {
    const below = belowBar(el);
    return below !== null && below < 164;
};

// A taller keyboard room is short for its staged files (a staged reply with them or not) when its composer, as laid out,
// cannot hold them in what it may take there: the room below the bar less the feed's 60px (DESIGN "keeps a line and
// 60 px of feed"). Files alone give way first: their strip keeps to what the bar, the unfolded composer and those 60px
// leave, down to one row of files (its 60px floor, style.css), so they make the room short only once their strip is at
// that row; a staged reply has no such give. The field gives way to its one line before the feed does (style.css), so
// the composer is read with its field at one line: what it then still needs beyond that room is the staged content's,
// and a field still settling to its cap (the room's chrome not yet measured) cannot mark the room. With no keyboard
// the field gives way first to what the files lack (filesLack), and the room is short for them once its one line
// still leaves them lacking. The short room's composer it then takes (style.css) can no longer show that need, so the
// room stays short for them while the files stay (a reply cancelled meanwhile changes nothing), until it has more room
// below the bar, a wider composer (a split screen widened) or fewer files: then the composer as laid out decides again
// (`data-short-room="staged"` while typing, `"rest"` without the keyboard).
const stagedHolds = new WeakMap();
const stagedOf = (room) => {
    const area = room.querySelector?.('#chat-input-area, .chat-input-area');
    return { area, strip: area?.querySelector?.('.chat-attachment-preview.visible'),
        reply: area?.querySelector?.('.chat-field > .chat-quote--composer:not([data-motion="shut"])') };
};
// At rest, how much the composer lacks to show its staged files' strip at its floor (60px, one row of files; the whole
// strip where lower) with nothing overflowing its box, less than nothing where the strip stands taller.
const filesLack = (area) => {
    const wrap = area.querySelector?.('.chat-input-wrap');
    const strip = area.querySelector?.('.chat-attachment-preview.visible');
    const over = wrap ? Math.max(0, (wrap.scrollHeight || 0) - (wrap.clientHeight || 0)) : 0;
    return over + (strip ? Math.min(strip.scrollHeight || 0, 60) - (strip.getBoundingClientRect?.().height || 0) : 0);
};
// What the room had when it became short for them: the height below its bar, its composer's width, its staged files.
const holdOf = (room, { area, strip }) => ({ below: belowBar(room), width: area.getBoundingClientRect().width || 0,
    files: strip.querySelectorAll?.('.attach-badge')?.length ?? 0 });
function shortForStaged(room, typing) {
    const staged = stagedOf(room);
    const { area, strip, reply } = staged;
    if (!strip) return false;
    const below = belowBar(room);
    if (below === null) return false;
    const kind = room.getAttribute('data-short-room');
    if (kind === 'staged' || kind === 'rest') {
        const held = stagedHolds.get(room), now = holdOf(room, staged);
        return Boolean(held) && now.below <= held.below + 1 && now.width <= held.width + 1 && now.files >= held.files;
    }
    const field = area.querySelector?.('textarea');
    const style = field && room.ownerDocument?.defaultView?.getComputedStyle?.(field);
    const px = (value) => parseFloat(value) || 0;
    const line = style ? parseFloat(style.lineHeight) + px(style.paddingTop) + px(style.paddingBottom)
        + px(style.borderTopWidth) + px(style.borderBottomWidth) : NaN;
    const beyondLine = Number.isFinite(line) ? Math.max(0, (field.offsetHeight || 0) - line) : 0;
    if (!typing) return filesLack(area) - beyondLine > 0.5;
    const give = reply ? 0 : Math.max(0, (strip.getBoundingClientRect?.().height || 0) - 60);
    return area.getBoundingClientRect().height - beyondLine - give > below - 60 + 1;
}

// The bottom of the room's bar, which what floats above the composer stays below.
const barBottomOf = (room) => (room.closest?.('#page-chat, .project-panel') || room)
    .querySelector?.('.chat-page-header, .project-panel-bar')?.getBoundingClientRect?.().bottom;

// What floats above a composer (↓, Back to reading on its baseline, a dictation's offer above it) needs ↓'s height and
// --space-2 above the composer's top, whichever box frames it (style.css). A short room, or a taller one whose staged
// reply takes that band, may leave it in the bar's band, where a press meets the bar's controls: '' then, or 'beside'
// where ↓ itself stands among a wide docked composer's capsules, below the bar; null while the band holds ↓.
const floatsInBar = (room, barBottom) => {
    const wrap = room.querySelector?.('.chat-input-wrap'), down = wrap?.querySelector?.('.chat-scroll-bottom-btn');
    if (!down || !Number.isFinite(barBottom)) return null;
    const gap = parseFloat(room.ownerDocument?.defaultView?.getComputedStyle?.(wrap)?.getPropertyValue?.('--space-2'));
    const own = down.getBoundingClientRect();
    if (!(wrap.getBoundingClientRect().top - gap - own.height < barBottom - 0.5)) return null;
    return own.top < barBottom - 0.5 ? '' : 'beside';
};

// A dictation's offer waiting above the composer is read in its ordinary sheet: where that would reach under the bar
// (the band a short room leaves, a field at its cap, or at rest the band left over staged files: style.css), it keeps
// to the band from the bar's bottom down to its own baseline, in one row (`data-offer-row` with that band as
// --float-band: style.css), typing or not. '' while the sheet holds. The sheet stands on the same baseline either way,
// so its height, read while it is laid out (and kept with the box it was laid out in and that box's width), says where
// its top would be: the row is laid out as a sheet again only for a new box or width, its words' scroll kept, so typing
// beside it never moves the place the reader scrolled its words to.
const sheets = new WeakMap();
const offerBand = (room, barBottom) => {
    const offer = room.querySelector?.('.voice-offer');
    if (!offer || !Number.isFinite(barBottom)) return '';
    const frame = offer.offsetParent, across = frame?.getBoundingClientRect?.().width || 0;
    const row = room.hasAttribute?.('data-offer-row');
    let sheet = sheets.get(offer);
    if (!row || !sheet || sheet.frame !== frame || Math.abs(sheet.across - across) > 0.5) {
        const words = row ? offer.querySelector?.('.voice-offer-text') : null, at = words?.scrollTop || 0;
        if (row) room.removeAttribute('data-offer-row');
        sheet = { frame, across, height: offer.getBoundingClientRect().height };
        sheets.set(offer, sheet);
        if (row) {
            room.setAttribute('data-offer-row', '');
            if (words) words.scrollTop = at;
        }
    }
    const { bottom } = offer.getBoundingClientRect();
    return bottom - sheet.height < barBottom - 0.5 ? `${Math.max(0, Math.floor(bottom - barBottom))}px` : '';
};

// Only a room that follows a soft keyboard (the stack layout, or docked under a finger) is ever keyboard-open; at rest
// a room is short only for its staged files, its keyboard's mark let go before its composer is read. A resting room
// not short says what its composer takes beside its field's text, its files' strip at its floor (--composer-chrome,
// which its field's cap leaves room for: style.css): the same whichever of the two has the height the other gives, so
// the cap moves only with what the composer holds; read with no reply's strip in motion and its row unfolded. A typing
// room, short or not, also says when what floats above its composer has no band under the bar (style.css does not show
// it there, until the room has the band again or the keyboard goes down); a room, typing or at rest, says where a waiting
// dictation's offer keeps to its band (its bar read only then). Returns whether the short mark or that chrome moved.
export const syncShortRoom = (room) => {
    if (!room?.setAttribute) return false;
    const typing = Boolean(room.ownerDocument?.body?.classList?.contains?.('keyboard-open'));
    const now = room.hasAttribute?.('data-short-room') ? room.getAttribute('data-short-room') : null;
    if (!typing && now === '') room.removeAttribute('data-short-room');
    const next = typing && shortRoom(room) ? '' : shortForStaged(room, typing) ? (typing ? 'staged' : 'rest') : null;
    let moved = now !== next;
    if (moved) {
        if (next && !now) stagedHolds.set(room, holdOf(room, stagedOf(room)));
        if (next === null) room.removeAttribute('data-short-room');
        else room.setAttribute('data-short-room', next);
    }
    const area = !typing && next === null && room.style ? stagedOf(room).area : null;
    const field = area?.querySelector?.('textarea');
    if (field && !area.querySelector('[data-motion], [data-fold]')) {
        const height = (el) => el.getBoundingClientRect().height;
        const chrome = `${Math.round(height(area) - height(field) + filesLack(area))}px`;
        if (room.style.getPropertyValue('--composer-chrome') !== chrome) {
            room.style.setProperty('--composer-chrome', chrome);
            moved = true;
        }
    }
    const barBottom = typing || room.querySelector?.('.voice-offer') ? barBottomOf(room) : NaN;
    const inBar = typing ? floatsInBar(room, barBottom) : null;
    if ((room.hasAttribute?.('data-floats-in-bar') ? room.getAttribute('data-floats-in-bar') : null) !== inBar) {
        if (inBar === null) room.removeAttribute('data-floats-in-bar');
        else room.setAttribute('data-floats-in-bar', inBar);
    }
    const band = offerBand(room, barBottom);
    if (room.style && room.style.getPropertyValue('--float-band') !== band) {
        if (band) room.style.setProperty('--float-band', band);
        else room.style.removeProperty('--float-band');
    }
    const row = Boolean(band);
    if (Boolean(room.hasAttribute?.('data-offer-row')) !== row) room.toggleAttribute?.('data-offer-row', row);
    return moved;
};

// The composer's rounded rest height across a reply strip's open/close motion (chat_reply.js `data-motion`), so the
// room's reserve moves once at the start of the motion and matches `offsetHeight` when the motion ends. A composer at
// its cap (style.css), its staged files' strip already giving way, keeps its height: that strip takes the reply's
// change, and the composer shrinks only by what the strip no longer lacks.
export function composerHeightAtRest(inputArea) {
    const strips = inputArea?.querySelectorAll?.('.chat-quote--composer[data-motion]');
    if (!strips?.length) return inputArea?.offsetHeight || 0;
    let change = 0;
    for (const strip of strips) {
        const { marginTop, marginBottom } = getComputedStyle(strip);
        const now = strip.getBoundingClientRect().height + (parseFloat(marginTop) || 0) + (parseFloat(marginBottom) || 0);
        const end = strip.dataset.motion === 'open' ? (parseFloat(strip.style.getPropertyValue('--reply-room')) || 0) : 0;
        change += end - now;
    }
    const files = inputArea.querySelector?.('.chat-attachment-preview.visible');
    const lacks = files ? Math.min(files.scrollHeight, parseFloat(getComputedStyle(files).maxHeight) || Infinity)
        - files.clientHeight : 0;
    if (lacks > 0.5) change = Math.min(0, change + lacks);
    return Math.round(inputArea.getBoundingClientRect().height + change);
}

export function createComposerFold({ feed, wrap, row, win = globalThis.window, doc = globalThis.document,
    isStack = () => isStackLayout(), onLayout = (sync) => onLayoutChange(() => sync(), { w: win }),
    readingBack = () => true, short = () => shortRoom(wrap) || Boolean(wrap?.closest?.('[data-short-room="staged"]')) } = {}) {
    if (!feed || !wrap || !row) return { destroy() {}, sync() {}, folded: () => false };
    let destroyed = false;
    let folded = false;
    // Folded for the short keyboard room, not for reading back: only the room's own change brings this fold back.
    let tight = false;
    // The last read: how far the newest row lay below the visible bottom, and the feed's content height then.
    let last = { away: null, height: 0 };
    let run = 0;
    let releaseTimer = 0;
    let frame = 0;
    let roomFrame = 0;
    let reserveDue = false;
    // ☰'s way down: the depth of ☰'s centre on the line, measured when the line is first held, and, read at every fold,
    // what lies between the line and the field and how far above the field's bottom its last line runs (the centre of
    // "+", which rides on it; the field holds a staged reply's strip, chat_reply.js).
    let aim = null;
    const area = wrap.closest?.('#chat-input-area, .chat-input-area');
    const files = wrap.querySelector?.('.chat-attachment-preview');
    const box = wrap.querySelector?.('.chat-field');
    const plus = wrap.querySelector?.('[data-composer-plus]');
    const field = wrap.querySelector?.('textarea');

    // Where the newest row with a box stands (the typing indicator sits last and is hidden most of the time): how far
    // it lies below the feed's visible bottom (negative: above it), and the feed's content height.
    function measure() {
        let newest = feed.lastElementChild;
        while (newest && !newest.getClientRects?.().length) newest = newest.previousElementSibling;
        const away = newest?.getBoundingClientRect
            ? newest.getBoundingClientRect().bottom - feed.getBoundingClientRect().bottom : null;
        return { away, height: feed.scrollHeight };
    }
    const atLatest = () => feed.scrollHeight - feed.clientHeight - feed.scrollTop < FOLD.latest;
    const keyboard = () => Boolean(doc?.body?.classList?.contains?.('keyboard-open'));
    // A capsule is worked: open (Model's sheet too), focused or with the line alone. ☰ stays in sight folded, so its focus (the drawer gives
    // it back on closing) keeps nothing.
    const working = () => {
        const focused = doc?.activeElement;
        const menu = row.querySelector?.(':scope > .composer-menu');
        return Boolean(focused && row.contains?.(focused) && !menu?.contains?.(focused))
            || Boolean(row.dataset?.ownerSolo) || Boolean(row.dataset?.ownerSheet) || Boolean(row.querySelector?.('[data-open="true"]'));
    };
    // While the owner writes or works a capsule the row stays: the keyboard still occupies the viewport, the field
    // holds the focus (with or without a keyboard), or a capsule is worked.
    const busy = () => keyboard() || Boolean(field && doc?.activeElement === field) || working();
    // But a short room with the keyboard up has no line of a message to spare for the row (owner 9.11), in either layout.
    const cramped = () => keyboard() && short() && !working();

    // Folded, the line starts where what lay between it and the field does (the wrap's gap goes with the line), and ☰
    // keeps its place on the line: it goes down by that, then by the field's height less the last line's rise above the
    // field's bottom and its own centre's depth on the line, to the field's last line beside "+".
    function aimMenu(fieldHeight) {
        if (aim) wrap.style.setProperty('--fold-menu-dy', `${Math.round(aim.between + fieldHeight - aim.rise - aim.depth)}px`);
    }

    function release() {
        const held = 'fold' in wrap.dataset;
        delete wrap.dataset.fold;
        aim = null;
        wrap.style.removeProperty('--fold-row-h');
        wrap.style.removeProperty('--fold-menu-dy');
        if (held) onReserve();
    }

    function fold(forRoom = false) {
        tight = forRoom;
        if (folded) return;
        folded = true;
        if (releaseTimer) { win?.clearTimeout?.(releaseTimer); releaseTimer = 0; }
        const line = row.getBoundingClientRect();
        const field = box?.getBoundingClientRect?.();
        // The line collapses from the height it has: measured and held before the fold starts.
        if (!('fold' in wrap.dataset)) {
            wrap.style.setProperty('--fold-row-h', `${Math.ceil(line.height)}px`);
            // ☰ counts where it has a box: docked it is not drawn (style.css), and a zero box is no place to go down from.
            const menu = row.querySelector?.(':scope > .composer-menu')?.getBoundingClientRect?.();
            aim = menu?.height > 0 ? { between: 0, rise: 0, depth: menu.top + menu.height / 2 - line.top } : null;
            wrap.dataset.fold = '';
            void wrap.offsetHeight;  // the held height is the transition's start
        }
        // A fold inside the hold (the row back for less than FOLD.settle) keeps the held line, but a reply staged or
        // cancelled meanwhile (each brings the row back first) has changed the field: it is read again at every fold.
        // Read past the line's height and margin as they stand now, it is the same mid-motion as at rest. The last
        // line's rise is "+"'s centre above the field's bottom (half the field without "+").
        if (aim && field) {
            const gap = parseFloat(win?.getComputedStyle?.(wrap)?.rowGap) || 0;
            const margin = parseFloat(win?.getComputedStyle?.(row)?.marginBottom) || 0;
            const mark = plus?.getBoundingClientRect?.();
            aim.between = Math.max(0, field.top - (line.top + line.height + margin) - gap);
            aim.rise = mark ? field.top + field.height - (mark.top + mark.height / 2) : field.height / 2;
            aimMenu(field.height);
        }
        wrap.dataset.folded = '';
    }

    function unfold() {
        tight = false;
        if (!folded) return;
        folded = false;
        delete wrap.dataset.folded;
        // Once back, the row lets go of its held height (a strip that opens, a longer name, a larger text).
        releaseTimer = win?.setTimeout?.(() => { releaseTimer = 0; if (!folded) release(); }, FOLD.settle) || 0;
    }

    function read() {
        frame = 0;
        if (destroyed) return;
        const now = measure();
        // Between two reads of the same content only the scroll moved the newest row; otherwise this read is a new
        // start (history paged in or let go, rows arriving or growing, the reserve), never the owner's step.
        const prev = now.height === last.height ? last.away : null;
        last = now;
        if (cramped()) { run = 0; fold(true); return; }
        if (!isStack?.() || busy()) { run = 0; unfold(); return; }
        if (atLatest() || !readingBack()) { run = 0; unfold(); return; }
        if (now.away === null || prev === null) return;
        const step = now.away - prev;  // > 0: the newest row went further down, the owner reads back
        if (!step) return;
        run = Math.sign(step) === Math.sign(run) ? run + step : step;
        if (run >= FOLD.run && now.away > FOLD.away) fold();
        else if (run <= -FOLD.run) unfold();
    }
    // One read per frame, however many scroll events the frame brings.
    const onScroll = () => {
        if (frame || destroyed) return;
        frame = typeof win?.requestAnimationFrame === 'function' ? win.requestAnimationFrame(read) : (read(), 0);
    };
    // The room itself changed (the keyboard up or down, the visual viewport): the feed's box resized. A short keyboard
    // room folds the row; a roomier one brings back the fold it made, never one of the owner's reading back. Neither is
    // a step of the owner's, so the next read starts from here.
    function sync() {
        roomFrame = 0;
        if (destroyed) return;
        if (reserveDue) {
            reserveDue = false;
            if (!keyboard()) area.dispatchEvent(new win.Event('ouro:composer-reserve'));
        }
        if (cramped()) fold(true);
        else if (tight) unfold();
        else return;
        run = 0;
        last = measure();
    }
    const onRoom = () => {
        if (roomFrame || destroyed) return;
        roomFrame = typeof win?.requestAnimationFrame === 'function' ? win.requestAnimationFrame(sync) : (sync(), 0);
    };
    // At the resting cap, the row, field and files can trade height without resizing the area or the feed.
    function onReserve() {
        if (!area || !files || destroyed || keyboard()) return;
        reserveDue = true;
        onRoom();
    }
    // Focusing the field (the owner is about to write; a folded row means it did not hold the focus) brings the row
    // back, but in a short keyboard room. The focus or press of another control in the composer is that control's own
    // and moves nothing.
    const onFocus = (event) => {
        if (!field || event?.target !== field) return;
        run = 0;
        if (cramped()) fold(true);
        else unfold();
    };

    feed.addEventListener('scroll', onScroll, { passive: true });
    wrap.addEventListener('focusin', onFocus);
    // The feed's box tells the room's changes. Folded, the field is narrower by ☰'s place, so a draft of several lines
    // may take one more (its bottom stays where it was), and the mic, a busy Send or words put in change its height
    // too: ☰ follows its last line.
    const resized = typeof win?.ResizeObserver === 'function' ? new win.ResizeObserver((entries) => {
        for (const entry of entries || []) {
            if (entry.target === feed) onRoom();
            else {
                if (entry.target === box && folded) aimMenu(box.offsetHeight);
                onReserve();
            }
        }
    }) : null;
    resized?.observe(feed);
    if (box) resized?.observe(box);
    if (files) resized?.observe(files);
    if (area && files) resized?.observe(row);
    // A room short for its staged files (and reply) says so on the room, its feed's box unchanged.
    const room = wrap.closest?.('#page-chat, .chat-instance-panel');
    const marked = room && typeof win?.MutationObserver === 'function' ? new win.MutationObserver(onRoom) : null;
    marked?.observe(room, { attributes: true, attributeFilter: ['data-short-room'] });
    // Another layout is another composer: the row comes back at once and lets go of what it held, so a fold there
    // measures its own line and ☰ afresh.
    const unwatchLayout = onLayout(() => {
        run = 0;
        unfold();
        if (releaseTimer) { win?.clearTimeout?.(releaseTimer); releaseTimer = 0; }
        release();
        last = measure();
    });

    return {
        folded: () => folded,
        // A capsule closed by a press the field keeps its focus through moves neither the feed nor the focus: the
        // capsules' owner asks again once it has settled closed (composer_owner_controls.js onSettled).
        sync: onRoom,
        destroy() {
            if (destroyed) return;
            destroyed = true;
            feed.removeEventListener('scroll', onScroll);
            wrap.removeEventListener('focusin', onFocus);
            resized?.disconnect();
            marked?.disconnect();
            if (typeof win?.cancelAnimationFrame === 'function') {
                if (frame) win.cancelAnimationFrame(frame);
                if (roomFrame) win.cancelAnimationFrame(roomFrame);
            }
            if (releaseTimer) win?.clearTimeout?.(releaseTimer);
            unwatchLayout?.();
            delete wrap.dataset.folded;
            release();
        },
    };
}
