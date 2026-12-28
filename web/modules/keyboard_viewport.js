import { syncShortRoom } from './composer_fold.js';
import { currentPointer, isStackLayout, onLayoutChange, pinchMagnified } from './layout.js';

const SETTLE_MS = 250;
const QUICK_REFOCUS_MS = 1000;
const POST_BLUR_READS = ['pointerdown', 'touchstart', 'scroll'];
const EDITABLE = [
    'textarea', 'select', 'input:not([type])', 'input[type="text"]', 'input[type="search"]',
    'input[type="email"]', 'input[type="url"]', 'input[type="tel"]', 'input[type="password"]',
    'input[type="number"]', '[contenteditable]:not([contenteditable="false"])',
].join(',');
const keyboardShort = (base, height) => base - height > Math.max(120, base * 0.25);
const hostMode = () => document.documentElement.dataset?.telegramFullscreen || '';
const nowMs = () => (typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now());
// The room follows a soft keyboard in the stack layout and, docked, where the primary input is a finger (a tablet, a phone
// held sideways): there the content column is the room and the sidebar keeps the window's height (style.css).
const followsKeyboard = () => isStackLayout() || currentPointer() === 'coarse';
// What a room holds under its bar for a field's first line: the line with what lies over it, the field's own border and
// padding and, for a composer's message field, the text row's padding and the composer's air above the field (the
// capsule row a short room folds is not counted). In the keyboard room these are its own; at rest the larger resting
// ones, so the room takes over only where the whole line fits and then keeps it down to its own measure. An input is one
// line whole, and a field whose line height the engine leaves `normal` is read as it stands.
function lineOf(field) {
    if (!field) return 0;
    const style = getComputedStyle(field), px = (value) => parseFloat(value) || 0, line = px(style.lineHeight);
    if (!line || field.matches?.('input')) return field.getBoundingClientRect?.().height || 0;
    const row = field.closest?.('.chat-text-row'), area = row?.closest?.('#chat-input-area, .chat-input-area');
    const over = area ? px(getComputedStyle(area).paddingTop) + px(getComputedStyle(row).paddingTop) : 0;
    return over + px(style.borderTopWidth) + px(style.paddingTop) + line;
}

// Phone viewport and soft-keyboard contract:
// - Room height (--vvh) is visualViewport.height where the room follows a keyboard (100dvh docked with a mouse or a
//   trackpad, or docked where the visible height cannot hold the room's bar and a line of its field; untouched while
//   pinch-zoomed; the layout height while a keyboard-short one has nothing focused and no keyboard close in flight),
//   with document scroll (window.scrollY) kept at 0 while the room is fixed.
// - keyboard-open is cosmetic only (composer air, short-room fold, the feed's end at the measured composer), derived
//   from coarse focus + shrink (docked, only the visual viewport's against the layout one), held across in-session
//   geometry resets and quick refocus while the viewport stays keyboard-short, and cleared on session end or
//   keyboard-sized viewport growth.
export function bindKeyboardViewport({ shownRoom = () => null } = {}) {
    const vvhStyle = document.createElement('style');
    vvhStyle.id = 'runtime-vvh';
    document.head.appendChild(vvhStyle);
    const vv = window.visualViewport;

    let keyboardOpen = false, touchStartX = 0, touchStartY = 0, focusHeight = 0, heldFloor = 0, recentOpen = null;
    let lastWidth = window.innerWidth, lastHeight = 0, lastMode = hostMode();
    let raf1 = 0, raf2 = 0, settleTimer = 0, watchingAfterBlur = false;

    function keyboardEditable(node) {
        if (!(node instanceof Element)) return null;
        const el = node.closest(EDITABLE);
        return el && !(el.matches('input, textarea, select') && (el.disabled || el.readOnly)) ? el : null;
    }

    const focusedEditable = () => keyboardEditable(document.activeElement);

    // A room under an open place keeps its box. The keyboard then is the place's: neither measure nor reflow the room.
    function activeRoom() {
        const room = shownRoom();
        return room?.page?.closest?.('[data-covered]') ? null : room;
    }

    // A room is at least its bar and the first line of its field with what lies over it (the focused field, else the
    // room's message field), as the room on screen lays them out, or an open place's page with the air around its window.
    // A visible height short of that holds no room (a sideways phone's Safari with several tabs leaves 16px over the
    // keyboard): there a docked page does not follow the keyboard; it stays as tall as the window and the browser pans to
    // the caret line, as before the room followed.
    function holdsARoom(h, focused) {
        const page = activeRoom()?.page;
        const shown = Boolean(page?.getClientRects?.().length);
        const place = shown ? (page.closest?.('#page-chat, .project-panel') || page)
            : document.querySelector?.('.page.active');
        const bar = place?.querySelector?.('.chat-page-header, .project-panel-bar, .app-page-header');
        const field = focused || (shown ? page.querySelector?.('.chat-field textarea') : null);
        // The air is a share of a low app's height (style.css --place-air): less of it stands over a keyboard.
        const box = place?.closest?.('.place-window'), app = box?.parentElement.clientHeight;
        const air = box ? (app - box.offsetHeight) * Math.min(1, h / app) : 0;
        return h - air >= (bar?.getBoundingClientRect?.().height || 0) + lineOf(field);
    }

    function viewportHeight() {
        const visual = window.visualViewport?.height;
        if (Number.isFinite(visual) && visual > 0) return visual;
        return Number.isFinite(window.innerHeight) && window.innerHeight > 0
            ? window.innerHeight
            : document.documentElement.clientHeight;
    }

    // A scroller that starts at its foot (column-reverse: a short room's staged reply and files above the field's line)
    // counts its offset up from there, negative.
    function scrollsThisWay(target, dy) {
        for (let el = target; dy && el && el !== document.body; el = el.parentElement) {
            const style = getComputedStyle(el);
            if (!['auto', 'scroll'].includes(style.overflowY) || el.scrollHeight <= el.clientHeight) continue;
            const travelled = /flex/.test(style.display) && style.flexDirection === 'column-reverse'
                ? el.scrollHeight - el.clientHeight + el.scrollTop : el.scrollTop;
            if (dy > 0 ? travelled > 0 : Math.ceil(travelled + el.clientHeight) < el.scrollHeight) return true;
        }
        return false;
    }

    // A sideways drag over a row that scrolls sideways (a short room's staged files, a wide code block) is that row's
    // own scroll toward its other end, in either writing direction; the boundary lock answers travel nothing takes.
    function scrollsSideways(target, dx) {
        for (let el = target; dx && el && el !== document.body; el = el.parentElement) {
            const style = getComputedStyle(el);
            if (!['auto', 'scroll'].includes(style.overflowX) || el.scrollWidth <= el.clientWidth) continue;
            const rtl = style.direction === 'rtl', travelled = rtl ? -el.scrollLeft : el.scrollLeft;
            const towardEnd = rtl ? dx > 0 : dx < 0;
            if (towardEnd ? Math.ceil(travelled + el.clientWidth) < el.scrollWidth : travelled > 0) return true;
        }
        return false;
    }

    const lockTouchStart = (e) => {
        if (!e.touches?.length) return;
        touchStartX = e.touches[0].clientX;
        touchStartY = e.touches[0].clientY;
    };

    const lockBoundaryTouch = (e) => {
        if (e.touches?.length !== 1 || pinchMagnified()) return;
        const dx = e.touches[0].clientX - touchStartX, dy = e.touches[0].clientY - touchStartY;
        if (Math.abs(dx) > Math.abs(dy) && scrollsSideways(e.target, dx)) return;
        if (!scrollsThisWay(e.target, dy)) e.preventDefault();
    };

    function applyKeyboardState(visible) {
        const next = Boolean(visible);
        if (next && !keyboardOpen) {
            window.scrollTo(0, 0);
            document.addEventListener('touchstart', lockTouchStart, { passive: true });
            document.addEventListener('touchmove', lockBoundaryTouch, { passive: false });
        } else if (!next && keyboardOpen) {
            document.removeEventListener('touchstart', lockTouchStart);
            document.removeEventListener('touchmove', lockBoundaryTouch);
        }
        document.documentElement.classList.toggle('keyboard-open', next);
        document.body.classList.toggle('keyboard-open', next);
        keyboardOpen = next;
    }

    // A scroll is read on its frame, still before paint: laid out inside a scroller's scroll event (any scroller's, heard
    // here in capture), the page can lose WebKit's scroll anchoring for that scroller (a box that keeps its own).
    // A scroll is no reader's touch (the feed scrolls itself, and the owner's drag can be what put the keyboard away): it
    // ends the watch once the room took a restore or the viewport is no keyboard short of the layout one. When both
    // heights shrink together they agree even halfway through a close. Look for the same rise that ends a quick refocus.
    let postBlurFrame = 0, pairedBlurHeight = 0;
    const onPostBlurInput = (event) => {
        if (event?.type !== 'scroll') { watchAfterBlur(false); updateVvh(); return; }
        if (!postBlurFrame) postBlurFrame = requestAnimationFrame(() => {
            postBlurFrame = 0;
            if (!watchingAfterBlur) return;
            const h = viewportHeight();
            const resized = updateVvh();
            if (pairedBlurHeight ? keyboardShort(h, pairedBlurHeight) : resized || !keyboardShort(window.innerHeight || h, h)) watchAfterBlur(false);
        });
    };

    function watchAfterBlur(on) {
        if (!on && postBlurFrame) {
            if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(postBlurFrame);
            postBlurFrame = 0;
        }
        if (on === watchingAfterBlur) return;
        watchingAfterBlur = on;
        const method = on ? 'addEventListener' : 'removeEventListener';
        for (const type of POST_BLUR_READS) document[method](type, onPostBlurInput, { capture: true, passive: true });
    }

    function cancelScheduled() {
        if (raf1) cancelAnimationFrame(raf1);
        if (raf2) cancelAnimationFrame(raf2);
        if (settleTimer) clearTimeout(settleTimer);
        raf1 = raf2 = settleTimer = 0;
    }

    function cancelChecks() {
        cancelScheduled();
        watchAfterBlur(false);
    }

    function commitRoomChange(write) {
        const room = activeRoom();
        if (room) {
            room.composer.remeasureInput(() => {
                write();
                syncShortRoom(room.page);
            });
            room.reflowViewport();
        } else {
            write();
        }
    }

    // A keyboard that closes while the room keeps its height (a pinch) leaves the feed's box as it was while the
    // composer's typing air and the feed's end let go: one room change, whose place the reading owner keeps (the feed
    // has no engine anchoring of its own, style.css).
    function closeKeyboardInPlace() {
        commitRoomChange(() => applyKeyboardState(false));
    }

    function updateVvh(event) {
        const h = viewportHeight();
        const layoutHeight = window.innerHeight || h;
        const width = window.innerWidth, mode = hostMode(), focused = focusedEditable();
        if (!followsKeyboard() || (!isStackLayout() && h < layoutHeight && !pinchMagnified() && !holdsARoom(h, focused))) {
            cancelChecks();
            focusHeight = heldFloor = 0;
            recentOpen = null;
            lastWidth = width;
            lastHeight = h || lastHeight;
            lastMode = mode;
            const css = ':root{--vvh:100dvh}';
            const resized = css !== vvhStyle.textContent, changed = keyboardOpen;
            if (resized || changed) {
                commitRoomChange(() => {
                    if (resized) vvhStyle.textContent = css;
                    if (changed) applyKeyboardState(false);
                });
            }
            return resized;
        }
        if (!h || pinchMagnified()) {
            if (h) cancelScheduled();
            if (!focused) {
                focusHeight = heldFloor = 0;
                if (keyboardOpen) closeKeyboardInPlace();
            }
            return false;
        }
        if (window.scrollY) window.scrollTo(0, 0);

        const soft = currentPointer() !== 'fine';
        const prevWidth = lastWidth, prevHeight = lastHeight || h;
        const geoReset = width !== lastWidth || mode !== lastMode || event?.type === 'pageshow';
        lastWidth = width;
        lastHeight = h;
        lastMode = mode;

        if (recentOpen && (
            !soft
            || nowMs() - recentOpen.at > QUICK_REFOCUS_MS
            || width !== recentOpen.width
            || mode !== recentOpen.mode
            || keyboardShort(h, recentOpen.h)
        )) {
            recentOpen = null;
        } else if (recentOpen && !focused) {
            recentOpen.h = Math.min(recentOpen.h, h);
        }

        if (!focused || !soft) {
            focusHeight = heldFloor = 0;
        } else if (recentOpen) {
            recentOpen = null;
            focusHeight = heldFloor = h;
        } else if (geoReset) {
            const closedOnReset = Math.abs(width - prevWidth) > 100
                ? !keyboardShort(prevWidth, h)
                : keyboardShort(h, heldFloor || prevHeight);
            heldFloor = keyboardOpen && !closedOnReset ? h : 0;
            focusHeight = h;
        } else {
            if (heldFloor) heldFloor = keyboardShort(h, heldFloor) ? 0 : Math.min(heldFloor, h);
            focusHeight = Math.max(focusHeight || h, h);
        }

        // Docked a keyboard is a visual viewport short of the layout one: a window that shrinks as a whole (a tablet's
        // with a hardware keyboard, made shorter) is none. The stack also reads a paired shrink (Android's resize).
        const open = Boolean(focused && soft && (isStackLayout()
            ? heldFloor > 0 || keyboardShort(layoutHeight, h) || keyboardShort(focusHeight, h)
            : keyboardShort(layoutHeight, h)));
        // WebKit can answer a rotation with a late visual-viewport resize to the keyboard's old height when no keyboard
        // can be up (iOS: a long draft, Done in the docked landscape, portrait again). Nothing focused means no keyboard
        // (an iframe or any other element may hold one): with no close in flight (its quick-refocus memory, settle frames
        // and timer, post-blur watch), the keyboard state closed and no pinch (that returned above), the room takes the
        // layout height.
        const active = document.activeElement;
        const stale = !keyboardOpen && !recentOpen && !raf1 && !raf2 && !settleTimer && !watchingAfterBlur
            && (!active || active === document.body || active === document.documentElement) && keyboardShort(layoutHeight, h);
        const roomHeight = stale ? layoutHeight : h;
        const cap = Math.max(28, Math.min(140, Math.floor(roomHeight / 4)));
        const css = `:root{--vvh:${Math.ceil(roomHeight)}px;--chat-viewport-input-cap:${cap}px}`;
        const resized = css !== vvhStyle.textContent, changed = open !== keyboardOpen;
        if (resized || changed) {
            commitRoomChange(() => {
                if (resized) vvhStyle.textContent = css;
                if (changed) applyKeyboardState(open);
            });
        }
        return resized;
    }

    function scheduleSettle(afterBlur = false) {
        cancelScheduled();
        raf1 = requestAnimationFrame(() => {
            raf1 = 0;
            updateVvh();
            raf2 = requestAnimationFrame(() => {
                raf2 = 0;
                updateVvh();
                settleTimer = setTimeout(() => {
                    settleTimer = 0;
                    updateVvh();
                    if (afterBlur && followsKeyboard() && !focusedEditable()) watchAfterBlur(true);
                }, SETTLE_MS);
            });
        });
    }

    function onFocusIn(event) {
        if (!keyboardEditable(event.target)) return;
        watchAfterBlur(false);
        updateVvh(event);
        if (followsKeyboard()) scheduleSettle(false);
    }

    function onFocusOut(event) {
        if (!keyboardEditable(event.target) || keyboardEditable(event.relatedTarget)) return;
        pairedBlurHeight = 0;
        if (keyboardOpen && followsKeyboard() && currentPointer() !== 'fine') {
            const h = viewportHeight();
            if (isStackLayout() && !keyboardShort(window.innerHeight || h, h)) pairedBlurHeight = h;
            if (h > 0) recentOpen = { h, width: window.innerWidth, mode: hostMode(), at: nowMs() };
        }
        // Defer clearing keyboard-open to frame 1 so tapping Send or "+" lands its click before padding shifts.
        if (followsKeyboard()) {
            watchAfterBlur(true);
            scheduleSettle(true);
        } else {
            focusHeight = heldFloor = 0;
            recentOpen = null;
            updateVvh(event);
        }
    }

    function releaseKeyboardForDrawer() {
        focusedEditable()?.blur?.();
        recentOpen = null;
        focusHeight = heldFloor = 0;
        if (keyboardOpen) commitRoomChange(() => applyKeyboardState(false));
        else applyKeyboardState(false);
    }

    const winEvents = ['resize', 'orientationchange', 'ouro:host-viewport', 'ouro:host-chrome'];
    document.addEventListener('focusin', onFocusIn);
    document.addEventListener('focusout', onFocusOut);
    window.addEventListener('pagehide', cancelChecks);
    window.addEventListener('pageshow', updateVvh);
    window.addEventListener('scroll', updateVvh, { passive: true });
    for (const type of winEvents) window.addEventListener(type, updateVvh);
    vv?.addEventListener('resize', updateVvh);
    vv?.addEventListener('scroll', updateVvh);
    // A layout switch (a turn across the docked width) lays the room out anew: a keyboard close in flight with nothing
    // focused ends there, as the docked layout ended it while only the stack followed a keyboard, so a late keyboard-short
    // viewport after the turn is still no keyboard (the layout height above).
    const stopLayoutWatch = onLayoutChange(() => {
        if (!focusedEditable()) cancelChecks();
        updateVvh();
    });

    function dispose() {
        cancelChecks();
        applyKeyboardState(false);
        syncShortRoom(activeRoom()?.page);
        document.removeEventListener('focusin', onFocusIn);
        document.removeEventListener('focusout', onFocusOut);
        window.removeEventListener('pagehide', cancelChecks);
        window.removeEventListener('pageshow', updateVvh);
        window.removeEventListener('scroll', updateVvh);
        for (const type of winEvents) window.removeEventListener(type, updateVvh);
        vv?.removeEventListener('resize', updateVvh);
        vv?.removeEventListener('scroll', updateVvh);
        stopLayoutWatch();
        vvhStyle.remove();
    }

    updateVvh();
    return Object.assign(releaseKeyboardForDrawer, { dispose });
}
