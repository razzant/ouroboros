/* Framed widget bootstrap scripts. The parent remains the route and lifecycle owner. */

// The child bridge is one classic file (also served to route pages); importing it publishes the function.
import './widget_frame_bridge.js';

// The parent hands every streamed body chunk to the frame as a transferred
// ArrayBuffer. A reader's Uint8Array may be a window onto a larger buffer, so
// transfer exactly the bytes the view covers and nothing beside them.
export function bridgeChunkBuffer(view) {
    if (view instanceof ArrayBuffer) return view;
    if (view.byteOffset === 0 && view.byteLength === view.buffer.byteLength) return view.buffer;
    return view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength);
}

// Child side of the one bridge grammar. The child posts one ouro-widget-hello {nonce | lease} to its
// parent window with a MessageChannel port; every message below then travels on that port only:
//   child → parent  ouro-widget-fetch {id, url, init} · ouro-widget-fetch-abort {id}
//                   ouro-widget-fetch-pull {id} · ouro-widget-download {id, name, source}
//                   ouro-widget-open-external {id, url}
//                   ouro-widget-events {op: subscribe | unsubscribe} · ouro-widget-disposed
//                   ouro-widget-theme {op: subscribe | unsubscribe}
//                   ouro-widget-error {kind: error | rejection | csp, message, source, line}
//                   ouro-widget-resize {height, held?, fit?}
//   parent → child  ouro-widget-ready {routeBase} · ouro-widget-fetch-chunk {id, phase: headers | data | end | error, …}
//                   ouro-widget-open-external-result {id, result}
//                   ouro-widget-event {event, data} · ouro-widget-theme {theme: light | dark}
//                   · ouro-widget-viewport {floor, ceiling, frame?, fit?, shown?, held?} (a Widgets card's self-sizing module)
//                   · ouro-widget-dispose
// Every bridged fetch streams: the child rebuilds a real Response over a
// ReadableStream fed by `data` frames (binary by default), so text/json/blob
// and incremental body reads all work. No default timeout — `init.timeoutMs`
// is the author's opt-in bound; `init.signal` aborts through the parent.
export function moduleBridgeScript(nonce, routeBase = '', initialTheme = '', assetBase = '', resourceBase = '') {
    const config = { mode: 'module', nonce, routeBase, assetBase, resourceBase, initialTheme };
    return `(${globalThis.ouroWidgetFrameBridge})(${JSON.stringify(config)});`;
}

// The size reporter of a self-sizing module. `frameFloor` and `maxHeight` are the outer frame's floor and ceiling as
// the parent applies them: the document's vertical scrollbar stays hidden below the ceiling, where the frame grows
// to fit, and is released at it, where the frame scrolls. A Widgets card's parent moves both with
// `ouro-widget-viewport` (the owner's height, Show all, Back); the reporter then decides again, even for a height it
// already reported. A frame in a message keeps its baked values: nothing is sent to it. `wholeDocument` (a Widgets
// card, whose frame has no 320 px floor under short content) measures the whole document, margins included, as it is
// laid out with its scrollbar hidden, and again whenever its frame resizes (see `measure`), and stops a frame that
// following its content would never end (see `followsItsFrame`); `frame` is the height the parent gives its frame and
// `heldExcess` the stop its card keeps there.
export function moduleResizeScript(frameFloor, maxHeight, borderReserve,
    { wholeDocument = false, frame = 0, heldExcess = 0 } = {}) {
    return `
        (() => {
            const root = document.getElementById('root');
            const wholeDocument = ${JSON.stringify(Boolean(wholeDocument))};
            let floor = ${JSON.stringify(frameFloor)};
            let ceiling = ${JSON.stringify(maxHeight)};
            const verticalOverflowState = [document.documentElement, document.body]
                .filter(Boolean)
                .map((element) => ({
                    element,
                    value: element.style.getPropertyValue('overflow-y'),
                    priority: element.style.getPropertyPriority('overflow-y'),
                }));
            let suppressingVerticalOverflow = false;
            let lastHeight = 0;
            let resizeFrame = null;
            let disposed = false;
            // A board document's changes (below), whose records of the reporter's own overflow writes are dropped.
            let mutations = null;
            // Reported again for such a change only when what the document measures moved since the last report: the
            // reporter's own scrollbar writes, and a widget answering them without moving anything, start no round.
            let seenMeasure = '';
            let changeFrame = null;
            const ownWrite = (record) => record.type === 'attributes' && record.attributeName === 'style'
                && (record.target === document.documentElement || record.target === document.body);
            const setVerticalOverflowSuppressed = (suppressed) => {
                if (suppressed === suppressingVerticalOverflow) return;
                suppressingVerticalOverflow = suppressed;
                verticalOverflowState.forEach(({ element, value, priority }) => {
                    if (suppressed) element.style.setProperty('overflow-y', 'hidden', 'important');
                    else if (value) element.style.setProperty('overflow-y', value, priority);
                    else element.style.removeProperty('overflow-y');
                });
                if (mutations?.takeRecords().some((record) => !ownWrite(record))) scheduleChange();
            };
            // A board frame keeps its loading height until the module's entry has run (the host marks it right after
            // the entry, a module entry's top-level await included) or its page has loaded, whichever is first (a
            // module entry may wait in its top-level await long after): before that its document is the host's empty
            // page or a widget still starting, not a measure of it, and scrolls in that height. A frame in a message
            // keeps its 320 px floor and reports from the start.
            let entryRan = !wholeDocument;
            setVerticalOverflowSuppressed(entryRan);
            // Nor is a document with nothing in it yet a measure: a classic entry that returned before drawing (its
            // await), an empty one, one that threw. Its loading height stays until something is drawn; once it has
            // been, anything may empty out again and is measured as such.
            let drawnYet = !wholeDocument;
            const px = (value) => {
                const number = Number.parseFloat(value);
                return Number.isFinite(number) ? number : 0;
            };
            // Whether the body's own height or min-height is set (100vh, 100%, a length). Typed computed values say so
            // where the engine has them (unset: auto, or a zero min-height); elsewhere every body counts as sized.
            const sizedBody = (body) => {
                const typed = body.computedStyleMap?.();
                if (!typed) return true;
                const unset = (value) => value?.value === 'auto' || value?.value === 0;
                return !unset(typed.get('height')) || !unset(typed.get('min-height'));
            };
            // A box's bottom edge with what overflows it there (its scrollable overflow: an absolutely placed box
            // inside it, text past a height it was given), unless it clips or scrolls what it holds.
            const extentOf = (element, style) => {
                const box = element.getBoundingClientRect();
                return style.overflowY === 'visible'
                    ? Math.max(box.bottom, box.top + element.clientTop + element.scrollHeight) : box.bottom;
            };
            const inFlow = (style) => style.display !== 'none' && style.position !== 'absolute' && style.position !== 'fixed';
            // An in-flow box with the bottom margin it ends with: its own, or that of its last in-flow descendant, each
            // counted at its own box (a margin that collapses through the boxes around it lies below them).
            const flowEnd = (element, style) => {
                let end = element.getBoundingClientRect().bottom + Math.max(0, px(style.marginBottom));
                for (let box = element, boxStyle = style; boxStyle.overflowY === 'visible';) {
                    let last = box.lastElementChild;
                    let lastStyle = null;
                    for (; last; last = last.previousElementSibling) {
                        lastStyle = getComputedStyle(last);
                        if (inFlow(lastStyle)) break;
                    }
                    if (!last) break;
                    box = last;
                    boxStyle = lastStyle;
                    end = Math.max(end, box.getBoundingClientRect().bottom + Math.max(0, px(boxStyle.marginBottom)));
                }
                return end;
            };
            // A box placed absolutely against the body or the page (no positioned box between it and the body) lies
            // where that containing block puts it, outside the flow and the overflow of the boxes around it in the
            // tree: a control at the bottom of a 500 px body is at 500. It counts there, with what overflows it (its
            // own placed boxes). A box placed inside any other positioned box is in that box's overflow; a fixed box
            // is the viewport's, not content; an SVG drawing's parts are its own geometry.
            const placedBottom = (body) => {
                let bottom = 0;
                const pending = Array.from(body.children);
                while (pending.length) {
                    const element = pending.pop();
                    const style = getComputedStyle(element);
                    if (style.display === 'none') continue;
                    if (style.position === 'absolute') bottom = Math.max(bottom, extentOf(element, style));
                    else if ((style.display === 'contents' || style.position === 'static')
                        && element.namespaceURI !== 'http://www.w3.org/2000/svg') pending.push(...element.children);
                }
                return bottom;
            };
            // Whether the body holds anything drawn: a box with height, overflow or a placed box of its own, or text.
            const hasDrawn = (body) => placedBottom(body) > 0 || Array.from(body.childNodes).some((node) => (
                node.nodeType === 3 ? node.textContent.trim() !== ''
                    : node.nodeType === 1 && (node.getBoundingClientRect().height > 0 || node.scrollHeight > 0)));
            // What the body holds, where its layout draws it (the author's sizes, containing blocks, flex and
            // positioning as rendered; nothing is changed to measure): the bottom of its content box, which a body
            // with no height of its own ends at; for a body sized by its own height or min-height (100vh, 100%, a
            // length), which is not content, the bottom of each in-flow box and text it holds with its margins; and
            // what overflows them, and every box placed against the body or the page.
            const heldBottom = (body, bodyStyle) => {
                const sized = sizedBody(body);
                let bottom = sized ? 0
                    : body.getBoundingClientRect().bottom - px(bodyStyle.paddingBottom) - px(bodyStyle.borderBottomWidth);
                for (const node of body.childNodes) {
                    if (node.nodeType === 3 && sized && node.textContent.trim()) {
                        const text = document.createRange();
                        text.selectNodeContents(node);
                        bottom = Math.max(bottom, text.getBoundingClientRect().bottom);
                    }
                    if (node.nodeType !== 1) continue;
                    const style = getComputedStyle(node);
                    if (!inFlow(style)) continue;
                    bottom = Math.max(bottom, extentOf(node, style), sized ? flowEnd(node, style) : 0);
                }
                return Math.max(bottom, placedBottom(body));
            };
            const measure = () => {
                const box = root.getBoundingClientRect();
                const body = document.body;
                const bodyTop = body?.getBoundingClientRect().top || 0;
                // The root's bottom edge captures collapsed child margins; body
                // bottom padding and border complete the measured body box.
                const bodyStyle = body ? getComputedStyle(body) : null;
                const bodyBottomSpacing = Math.max(0, px(bodyStyle?.paddingBottom) + px(bodyStyle?.borderBottomWidth));
                const rootHeight = Math.max(root.scrollHeight, box.height, box.bottom - bodyTop + bodyBottomSpacing);
                // A board document counts whole, from its top to the body's bottom margin, as it is with its scrollbar
                // hidden (the body then holds its children's margins): what the body holds, then its bottom padding,
                // border and margin.
                if (wholeDocument && body) {
                    const bottomMargin = Math.max(0, px(bodyStyle.marginBottom));
                    return Math.ceil(Math.max(rootHeight,
                        heldBottom(body, bodyStyle) + bodyBottomSpacing + bottomMargin + (window.scrollY || 0)));
                }
                // This also avoids treating a fixed 100vh body as small-module content.
                const bodyHeight = body?.scrollHeight || 0;
                const fixedViewportBody = bodyStyle && Math.abs(px(bodyStyle.height) - window.innerHeight) <= 1;
                const bodyContent = !fixedViewportBody || bodyHeight > (body?.clientHeight || 0) + 1 ? bodyHeight : 0;
                return Math.ceil(Math.max(rootHeight, bodyContent));
            };
            const reserve = ${JSON.stringify(borderReserve)};
            const fits = (height) => Math.min(ceiling, Math.max(floor, height + reserve)) < ceiling;
            window.__ouroWidgetEntryRan = () => {
                if (entryRan) return;
                entryRan = true;
                report();
            };
            // The frame stops growing when growing has stopped helping: a document laid out against its own window
            // (100vh with margins outside it, 110vh, a bar at the window's bottom) asks for at least as much extra in
            // every frame it is given, up to the ceiling otherwise. The sign is measured, not a CSS cause: the frame
            // has grown to exactly the height last asked for (an echo, in any width: one that keeps changing, the
            // sidebar dragged, must not grow it to its ceiling; never into the window it already had, where it asked a
            // height within a pixel of that window or had been given it before its page hid it), the document asks for
            // more than it asked then and below the ceiling (its own request, not that height drawn a pixel short), no
            // less than at the last echo (growing did not bring it nearer), and did so at its next measurement too,
            // unchanged. Then the reporter stops asking, says so, and lets the document scroll where it stands: a
            // conservative fallback, so what it places below the frame stays reachable. A look that finds nothing new
            // (the frame not given yet the height last asked, which the document still asks: its width changed, or it
            // was shown again) ends nothing; one at which the document asks another height (its content changed), a
            // confirmation it does not give, or an echo at which it fits, ends the episode. A stop is its window's:
            // another one (a page hiding the frame shrinks it by its zoom) is measured without it, and back there it
            // stands again; a different extra at that height (content that really changed), new bounds or a fresh
            // fit take it off, and it measures on. The parent keeps the stop it took with the frame's height and names
            // both to the next document and on showing the frame again (cardStop), so returning to the board does not
            // start the growth over. A document whose extra shrinks at each echo converges and is followed to its
            // height, an eased box among them, whose extra shrinks as it slows. Content that changes in the same frame
            // as an echo may look the same to this check: it is at worst held one step short, and scrolls.
            const near = (first, second) => Math.abs(first - second) <= 1;
            // Whether something in the document may still be moving it: a finite transition or animation is running
            // (one that never ends, a spinner, does not count). A stop made meanwhile stands while it runs, the frame
            // still and its document scrolling, and is looked at once more at the first layout cue in its window after
            // nothing moves (its end is one): the document then gets the height it asks for, once (probing), and stops
            // there for good if it still asks for more. An eased box, whose tail asks for a pixel or two at each echo
            // as a follower does, so ends whole; an animation that moves nothing costs a follower one step.
            const settling = () => (document.getAnimations?.() || []).some((animation) => animation.playState === 'running'
                && animation.effect?.getTiming?.().iterations !== Infinity);
            // The stop the parent keeps for the card, at the frame height it gives (the one it took the stop at): known
            // there while it still fits.
            const cardStop = (inner, excess) => (inner > 0 && excess > 0 && fits(inner + excess)
                ? { inner, excess, height: inner, known: true } : null);
            let held = cardStop(${JSON.stringify(Number(frame) || 0)}, ${JSON.stringify(Number(heldExcess) || 0)});
            let seenInner = 0;
            // The window the frame already had when last asked: the one it asked a height within a pixel of, or was
            // given by an answer. Never an echo again, until new bounds or a fresh fit start over.
            let received = 0;
            let echoed = null;
            let confirming = null;
            let awaitedFrame = 0;
            let probing = false;
            // The number of the parent's latest fit this document has heard (a fresh one, Natural height or Reset, or
            // Widgets showing the frame again), on every report from then on: the parent ignores a report from before
            // it, measured in the old window or the hidden page and still on its way when the fit started over. Until
            // a report carries it (untaken), the next measure is reported even unchanged; a stop the word showing the
            // frame does not carry (known) is said again.
            let fit = 0;
            let untaken = false;
            const post = (message) => {
                untaken = false;
                window.__ouroWidgetReport?.(fit ? { ...message, fit } : message);
            };
            const followsItsFrame = (height) => {
                const inner = window.innerHeight;
                const excess = height - inner;
                const moved = !near(inner, seenInner);
                const grew = inner > seenInner;
                seenInner = inner;
                if (held && near(inner, held.inner)) {
                    if (near(excess, held.excess)) {
                        setVerticalOverflowSuppressed(false);
                        lastHeight = held.height;
                        if (!held.known) {
                            held.known = true;
                            post({ type: 'ouro-widget-resize', height: held.height, held: held.excess });
                        }
                        return true;
                    }
                    held = null;
                    echoed = null;
                    confirming = null;
                }
                const asked = near(inner, lastHeight);
                const answers = asked && inner !== received;
                if (answers) received = inner;
                const echo = answers && grew;
                const asksAgain = asked && excess > 0 && height > lastHeight && fits(height)
                    && (echo || (confirming !== null && !moved));
                if (!asksAgain) {
                    if (moved || answers || confirming !== null || !near(height, lastHeight)) {
                        confirming = null;
                        echoed = null;
                    }
                    if (moved) probing = false;
                    return false;
                }
                if (echo) {
                    confirming = excess;
                    scheduleReport();
                    return true;
                }
                if (!near(confirming, excess)) {
                    confirming = null;
                    echoed = null;
                    return false;
                }
                confirming = null;
                if ((echoed !== null && excess >= echoed) || probing) {
                    held = { inner, excess, height: lastHeight, known: true, moving: !probing && settling() };
                    probing = false;
                    setVerticalOverflowSuppressed(false);
                    post({ type: 'ouro-widget-resize', height: lastHeight, held: excess });
                    return true;
                }
                echoed = excess;
                return false;
            };
            // The height the document measures as it is left, or null when that may differ from the last measure (a
            // scrollbar shown or hidden, a stop): its caller then measures again. measured is a measure just taken.
            const reportOnce = (measured) => {
                if (!root || disposed || !entryRan) return measured ?? null;
                if (awaitedFrame) {
                    if (!near(window.innerHeight, awaitedFrame)) return measured ?? null;
                    awaitedFrame = 0;
                }
                if (!drawnYet) {
                    if (!hasDrawn(document.body)) return measured ?? null;
                    drawnYet = true;
                }
                let height = measured ?? measure();
                // Released at the ceiling, a board document's margins collapse through its body and its scrollbar takes
                // width, so it can measure shorter than it is once hidden: whether it fits is decided, and its height
                // reported, in the geometry it has with the scrollbar hidden, as soon as it might fit.
                if (wholeDocument && !suppressingVerticalOverflow && fits(height)) {
                    setVerticalOverflowSuppressed(true);
                    height = measure();
                }
                if (wholeDocument && followsItsFrame(height)) return null;
                const hidden = suppressingVerticalOverflow;
                setVerticalOverflowSuppressed(fits(height));
                const settled = hidden === suppressingVerticalOverflow ? height : null;
                // An unchanged height is reported again after a fit (untaken).
                if (!height || (height === lastHeight && !untaken)) return settled;
                lastHeight = height;
                if (near(window.innerHeight, height)) received = window.innerHeight;
                // Through the bridge's channel (installed by the bootstrap that runs first).
                post({ type: 'ouro-widget-resize', height });
                return settled;
            };
            // What a change in the document can move: the height it measures (what its body holds, placed boxes
            // included, where its layout draws them) in the window it has now. Reading it changes nothing.
            const measuredNow = () => (root && document.body ? window.innerHeight + '/' + measure() : '');
            // Whether a board frame has something to measure in: a window and a box. One its page hides (Widgets left,
            // the frame kept running) may keep its window and have no box (Chromium): it is measured on its next cue,
            // the board showing it again among them, never as nothing, which would toggle its scrollbar.
            const measurable = () => Boolean(window.innerHeight && document.documentElement.getClientRects().length);
            const report = (measured) => {
                if (wholeDocument && !measurable()) return;
                const height = reportOnce(measured);
                if (wholeDocument) seenMeasure = height === null ? measuredNow() : window.innerHeight + '/' + height;
            };
            // report() toggles overflow-y, which can resize the observed root.
            // Inside ResizeObserver delivery that resize goes undelivered and the
            // browser fires a loop error on window, which the bridge's fault
            // channel reports as a widget script error. A microtask would still
            // run inside delivery; an animation frame runs before the next
            // observation pass and coalesces bursts into one measurement. A browser
            // may give a board frame out of view (below the fold) no animation
            // frames, so there a timer scheduled for 100 ms (not a deadline) races
            // it, also outside delivery: whichever runs first measures, once. The
            // timer reads nothing in a frame that is not measurable or while the
            // browser tab is hidden: it ends the attempt there (its callback hears
            // false), and the next cue measures it (the board's showing it again,
            // the tab's). Dispose cancels both.
            let owedToVisible = false;
            const nextFrame = (callback) => {
                let frame = 0;
                let timer = 0;
                const cancel = () => {
                    window.cancelAnimationFrame(frame);
                    window.clearTimeout(timer);
                };
                frame = window.requestAnimationFrame(() => { cancel(); callback(!wholeDocument || measurable()); });
                if (wholeDocument) {
                    timer = window.setTimeout(() => {
                        cancel();
                        if (document.hidden) owedToVisible = true;
                        callback(!document.hidden && measurable());
                    }, 100);
                }
                return cancel;
            };
            const scheduleReport = () => {
                if (disposed || resizeFrame !== null) return;
                resizeFrame = nextFrame((measurable) => {
                    resizeFrame = null;
                    if (measurable) report();
                });
            };
            // A change in a board document is measured once a frame (nextFrame), and reported only when it moved that;
            // the report goes on from that same measure.
            const scheduleChange = () => {
                if (disposed || changeFrame !== null) return;
                changeFrame = nextFrame((measurable) => {
                    changeFrame = null;
                    if (!measurable || !root || !document.body) return;
                    if (held?.moving && !settling() && near(window.innerHeight, held.inner)) {
                        held = null;
                        echoed = null;
                        confirming = null;
                        probing = true;
                        report();
                        return;
                    }
                    const height = measure();
                    if (window.innerHeight + '/' + height !== seenMeasure) report(height);
                });
            };
            // A return cue (the board showing a frame it kept running, the tab shown again) measures anew even where it
            // sees the dimensions it last saw: what it gave up while it could not measure (a confirmation, the refit
            // after its scrollbar, the module's entry) waits on it. Ordinary changes still compare with that measure.
            const refresh = () => {
                seenMeasure = '';
                scheduleChange();
            };
            const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(scheduleReport) : null;
            if (observer && root) observer.observe(root);
            const onLoad = () => {
                entryRan = true;
                report();
            };
            window.addEventListener('load', onLoad, { once: true });
            // A board document is measured as it is laid out, and what its layout places against the body or the page
            // (a bottom bar, centred content) moves when the frame resizes, with no change to the root's size. So does
            // a box placed in or beside the root, or overflowing it, that grows later: the document is measured again
            // whenever anything in it changes, when a transition or an animation ends or an image or a video gets its
            // size, and when the pointer or the focus moves, which a :hover or :focus-within rule may answer by
            // showing a box (a menu) without any change to the document.
            const layoutCues = ['transitionend', 'animationend', 'load', 'loadedmetadata', 'pointerover', 'pointerout',
                'focusin', 'focusout'];
            // A measurement the timer gave up in a hidden tab is taken once the tab is shown again.
            const onVisible = () => {
                if (document.hidden || !owedToVisible) return;
                owedToVisible = false;
                refresh();
            };
            if (wholeDocument) {
                window.addEventListener('resize', scheduleReport);
                document.addEventListener('visibilitychange', onVisible);
                layoutCues.forEach((type) => document.addEventListener(type, scheduleChange, true));
                if (typeof MutationObserver === 'function') {
                    mutations = new MutationObserver(scheduleChange);
                    mutations.observe(document.documentElement, { subtree: true, childList: true, attributes: true, characterData: true });
                }
            }
            // New bounds end a hold (the owner's height, Show all, Back). A fit (Natural height, Reset, or a height of
            // the parent's own choosing within the same bounds: shown, as when Widgets shows the frame again) carries
            // its number (fit) and that height (frame): the parent took no report from before it, so the next one is
            // measured once the window has that height and is sent even unchanged (untaken). Only Natural height and
            // Reset start what the document asked over (no echo of an older height): a page that hid the frame, or
            // chose its height, answered nothing it asked, so it goes on, with the stop its card keeps at that height
            // (held). A stop of its own there stands, said again unless the card keeps it; one in another window is not
            // the card's.
            window.__ouroWidgetOnViewport?.((viewport) => {
                const fresh = viewport.frame > 0 && !viewport.shown;
                const bounds = viewport.floor !== floor || viewport.ceiling !== ceiling;
                if (viewport.fit || viewport.frame || viewport.shown) {
                    fit = Number(viewport.fit) || fit;
                    untaken = true;
                }
                if (viewport.frame || bounds) awaitedFrame = viewport.frame || 0;
                if (fresh) lastHeight = 0;
                if (fresh || bounds) {
                    floor = viewport.floor;
                    ceiling = viewport.ceiling;
                    held = null;
                    received = 0;
                    echoed = null;
                    confirming = null;
                    probing = false;
                }
                if (viewport.shown) {
                    const own = held && near(held.inner, viewport.frame) ? held : null;
                    if (own) own.known = viewport.held > 0 && near(own.excess, viewport.held);
                    held = own || cardStop(viewport.frame, viewport.held);
                }
                // The same bounds again (Widgets shows a frame it kept running): measured anew as after a change, which a
                // stop made while something moved and whose end came while the frame had no box also takes off.
                if (fresh || bounds) report();
                else refresh();
            });
            window.__ouroWidgetOnDispose?.(() => {
                disposed = true;
                resizeFrame?.();
                resizeFrame = null;
                changeFrame?.();
                changeFrame = null;
                observer?.disconnect();
                mutations?.disconnect();
                mutations = null;
                if (wholeDocument) layoutCues.forEach((type) => document.removeEventListener(type, scheduleChange, true));
                document.removeEventListener('visibilitychange', onVisible);
                window.removeEventListener('load', onLoad);
                window.removeEventListener('resize', scheduleReport);
                setVerticalOverflowSuppressed(false);
            });
            report();
        })();
    `;
}
