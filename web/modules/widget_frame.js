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
//                   ouro-widget-back {reason: escape | shortcut}, a key the widget left unused
//                   ouro-widget-resize {height, window?, held?, echoed?, fit?}
//   parent → child  ouro-widget-ready {routeBase, input?} (`input`: the message card's object, a frame in a message only)
//                   · ouro-widget-fetch-chunk {id, phase: headers | data | end | error, …}
//                   ouro-widget-open-external-result {id, result}
//                   ouro-widget-event {event, data} · ouro-widget-theme {theme: light | dark}
//                   · ouro-widget-viewport {floor, ceiling, frame, fit?, shown?} (a Widgets card's self-sizing module)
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
// following its content would never end (see `followsItsFrame`); `frame` is the height the parent gives its frame,
// `asked` what its card keeps of the last document's reports: the last height, the window it was measured in (0 once
// said in two), the extra of the echo it followed and the stop made there (`{height, window, echoed, held}`).
export function moduleResizeScript(frameFloor, maxHeight, borderReserve,
    { wholeDocument = false, frame = 0, asked = null } = {}) {
    const request = Number(asked?.height) > 0 ? { height: Number(asked.height), window: Number(asked.window) || 0,
        echoed: Number(asked.echoed) || 0, held: Number(asked.held) || 0 } : null;
    return `
        (() => {
            const root = document.getElementById('root');
            const wholeDocument = ${JSON.stringify(Boolean(wholeDocument))};
            let floor = ${JSON.stringify(frameFloor)};
            let ceiling = ${JSON.stringify(maxHeight)};
            const asked = ${JSON.stringify(request)};
            const verticalOverflowState = [document.documentElement, document.body]
                .filter(Boolean)
                .map((element) => ({
                    element,
                    value: element.style.getPropertyValue('overflow-y'),
                    priority: element.style.getPropertyPriority('overflow-y'),
                }));
            let suppressingVerticalOverflow = false;
            let lastHeight = asked?.height || 0;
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
                // Separate records already queued by the document from the writes below. The author can
                // also change the style of the body or html, so the target alone is not proof of our write.
                const pending = mutations?.takeRecords();
                suppressingVerticalOverflow = suppressed;
                verticalOverflowState.forEach(({ element, value, priority }) => {
                    if (suppressed) element.style.setProperty('overflow-y', 'hidden', 'important');
                    else if (value) element.style.setProperty('overflow-y', value, priority);
                    else element.style.removeProperty('overflow-y');
                });
                const afterWrite = mutations?.takeRecords().filter((record) => !ownWrite(record));
                const changed = pending?.length ? pending : afterWrite;
                if (changed?.length) scheduleChange(changed);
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
            // (100vh with margins outside it, 110vh, a bar at its bottom) asks for at least as much extra in every
            // frame it is given, up to the ceiling. The sign is measured, not a CSS cause. An echo: the frame grew to
            // exactly the height last asked (in any width, so a sidebar dragged does not grow it to its ceiling; never
            // into a window it already had) and the document asks for more there, below the ceiling. Two echoes
            // running, the second asking no less extra than the first, each unchanged at its next measure (its
            // confirmation): the reporter stops asking, says so (held) and lets the document scroll where it stands, a
            // conservative fallback that keeps what it places below the frame reachable. Another height asked, an
            // unconfirmed echo or one at which the document fits ends the episode; a different extra in the stop's
            // window, new bounds or a fresh fit end the stop; a look that finds nothing new (the width changed, the
            // frame shown again, in its window or another) ends nothing. An extra that shrinks at each echo converges
            // and is followed, an eased box among them.
            // The card keeps only what its documents said: the last height, the window it was measured in, the stop
            // (held) and the extra of the echo it follows (echoed). A document says its first measure whole (its frame
            // is new to the page), then whatever differs from what it said (said), the window too until one height was
            // said in two (it is then the content's own); it takes nothing back from the card, whose words only bound
            // and size the frame. The next document (a frame stopped as Widgets is left, a Start) starts from what the
            // card keeps (asked): on a stop, which stands while it asks the same extra in its window; on a request that
            // follows an echo, whose echo its first measure is, stopping where it asks that extra again as that
            // document would have (goesOn); on anything else anew. Leaving the board at any point of the growth thus
            // neither starts it over nor goes on from what has ended.
            // Everything is measured in the board's window only (onBoard): the height a fit named, until the frame has
            // it; else the height named last, until something is measured on the board, the window last measured
            // there, the ceiling, or the height last asked as asked or as the parent lays it out (no word names an
            // echo: new bounds may cross a report). In another window (a page that hides the frame may leave it its
            // box divided by the zoom: WebKit) the document says and changes nothing; another height measured there is
            // changed content, which ends the episode and has a stop looked at once more back on the board.
            // Content that changes with no measurement between it and an echo looks like such a document. A stop that
            // followed the document's own changes is looked at once more (standing, below). Where none is seen here (a
            // font, a shadow root, an image's box open before its load, growth begun in another document) it is held at
            // the last height asked and scrolls, until its height changes again, new bounds come or the owner picks
            // Natural height. So does content changed at a stop to a height asking the stop's extra in its window (a
            // 368 px list where a follower stood at 352 px, 16 px outside its window, stands at 352 px), unless another
            // window measured the change.
            const near = (first, second) => Math.abs(first - second) <= 1;
            // How long finite motion running now still has by its clock (0: there is none). A spinner never ends and
            // a paused animation may never go on: neither defers the last look.
            const motionLeft = () => Math.max(0, ...(document.getAnimations?.() || []).map((animation) => {
                const end = animation.playbackRate > 0 ? animation.effect?.getComputedTiming?.().endTime : 0;
                const left = (end - animation.currentTime) / animation.playbackRate;
                return animation.playState === 'running' && Number.isFinite(left) ? left : 0;
            }));
            // A stop made by two changes of the document (like two late rows) stands as long again as they took.
            // Count visible time between changes; a hidden tab need not have missed a scheduled measurement.
            let hiddenAt = document.hidden ? window.performance.now() : null;
            let hiddenTime = 0;
            const visibleNow = () => (hiddenAt ?? window.performance.now()) - hiddenTime;
            let changedAt = null;
            let echoChangedAt = null;
            let shownAt = 0;
            let standing = 0;
            // The card's stop stands in the window it was made in, while it still fits below the ceiling.
            const bakedFrame = ${JSON.stringify(Number(frame) || 0)};
            let held = asked?.held > 0 && asked.window > 0 && fits(asked.height + asked.held)
                ? { inner: asked.window, excess: asked.held, height: asked.height } : null;
            // The one timer of a stop's wait: the time its rows get, then what the motion found running had left.
            const stand = (ms) => {
                standing = window.setTimeout(() => {
                    standing = 0;
                    scheduleChange();
                }, ms);
            };
            // Whether the stop is looked at once more now. Its rows have their time first; then finite motion found
            // running defers the look until a cue finds none, at most for the time it had left when found: no event
            // says that a script paused or slowed it. Motion that starts later adds no wait.
            const due = () => {
                if (!held?.moving || (standing && !held.motion)) return false;
                const left = motionLeft();
                if (left && !held.motion) {
                    held.motion = true;
                    stand(left);
                }
                return !left || !standing;
            };
            const clearHold = () => {
                window.clearTimeout(standing);
                standing = 0;
                held = null;
            };
            let said = null;
            // The window last measured on the board: at first the one the card's last height was measured in, else the
            // height the parent gives the frame.
            let seenInner = asked?.window || bakedFrame;
            // The window the frame already had when last asked: the one it asked a height within a pixel of, or was
            // given by an answer. Never an echo again, until new bounds or a fresh fit start over.
            let received = 0;
            // The extra of the episode's first echo, and whether it is the last document's (carried).
            let echoed = asked?.window > 0 && asked.echoed > 0 ? asked.echoed : null;
            let carried = echoed !== null;
            // No less extra than that echo, and for the last document's no more than it grows in proportion to the
            // window since it was asked (as 110vh grows it); content changed meanwhile asks another. So does a document
            // whose extra grows faster (calc(200vh - 100px)): every visit left between its first echo and its stop goes
            // one step further, up to the ceiling if each is, and a stop it reaches stands.
            const goesOn = (excess, inner) => excess >= echoed
                && (!carried || excess <= echoed * inner / asked.window + 1);
            let confirming = null;
            let movingEcho = false;
            // The height the parent last named (namedFrame), and the one a fit named, measured only there
            // (awaitedFrame).
            let namedFrame = 0;
            let awaitedFrame = 0;
            let probe = null;
            // The last measure in a window that is not the board's (above): that window, the height measured there,
            // and whether the document changed meanwhile.
            let elsewhere = null;
            // The number of the parent's latest fit this document has heard (a fresh one, Natural height or Reset, or
            // Widgets showing the frame again), carried by every report from then on: the parent ignores a report
            // without it, measured in the old window or the hidden page and still on its way when the fit started over.
            // A fit forgets what was said (the parent kept none of it, or heard none of it meanwhile): the next measure
            // is said whole. Every report of a board frame says the window it was measured in.
            let fit = 0;
            // Says a height through the bridge's channel (installed by the bootstrap that runs first), with the stop or
            // the extra of the echo it follows, unless it said just that (said), in that window or one a pixel away that
            // holds the height as that one did: a growth asked a pixel short of its height is said where it ends, else
            // its card keeps the request and the next document goes on from it. True when said. The same height said
            // in another window, more than a pixel away, is the content's own (window 0), as the card keeps it.
            const tell = (height, extra = {}) => {
                const next = { window: window.innerHeight, height, held: extra.held || 0, echoed: extra.echoed || 0 };
                if (said && said.height === height && said.held === next.held && said.echoed === next.echoed
                    && (!wholeDocument || !said.window || (near(said.window, next.window)
                        && (said.window >= height) === (next.window >= height)))) return false;
                const own = said && said.height === height && !said.held && !next.held && !near(said.window, next.window);
                said = { ...next, window: own ? 0 : next.window };
                window.__ouroWidgetReport?.({ ...(wholeDocument ? { window: next.window } : {}), type: 'ouro-widget-resize',
                    height, ...extra, ...(fit ? { fit } : {}) });
                return true;
            };
            const endEpisode = () => {
                echoed = null;
                confirming = null;
                movingEcho = false;
                probe = null;
            };
            // The last look, asked from the window there is now. The parent may unmount this document
            // after accepting it, before its frame answers: it carries the confirmed excess.
            const beginProbe = (excess) => {
                endEpisode();
                echoed = excess;
                carried = false;
                received = window.innerHeight;
                probe = { inner: received, grownTo: 0 };
            };
            // The board's window (above); the height last asked, as asked or as the parent lays it out.
            const onBoard = (inner) => (awaitedFrame ? near(inner, awaitedFrame)
                : [namedFrame, seenInner, ceiling, lastHeight, Math.min(ceiling, Math.max(floor, lastHeight + reserve))]
                    .some((height) => near(inner, height)));
            const followsItsFrame = (height) => {
                const inner = window.innerHeight;
                if (elsewhere?.changed && held) held.moving = true;
                elsewhere = null;
                const excess = height - inner;
                let moved = !near(inner, seenInner);
                const grew = inner > seenInner;
                seenInner = inner;
                // A stop made while something moved, in its window and due: looked at once more (above).
                let looked = false;
                if (held && near(inner, held.inner)) {
                    const same = near(excess, held.excess);
                    looked = same && due();
                    if (same && !looked) {
                        setVerticalOverflowSuppressed(false);
                        lastHeight = held.height;
                        tell(held.height, { held: held.excess });
                        return true;
                    }
                    if (looked) {
                        lastHeight = held.height;
                        moved = false;
                    }
                    clearHold();
                    if (looked) beginProbe(excess);
                    else endEpisode();
                }
                // Growth sampled before the reply (sampleGrowth) is the document's own, whatever the reply adds: the
                // look is asked again from here, each time, for all the document asks by now and on the same echo. A
                // change made at the new size alone cannot renew it.
                if (height > lastHeight && probe?.grownTo > lastHeight && fits(height)
                    && (inner === probe.inner || near(inner, lastHeight))) {
                    beginProbe(echoed);
                    return false;
                }
                const asked = near(inner, lastHeight);
                const answers = asked && inner !== received;
                if (answers) received = inner;
                const echo = answers && grew;
                const asksAgain = asked && excess > 0 && height > lastHeight && fits(height)
                    && (echo || (confirming !== null && !moved));
                if (!asksAgain) {
                    // A look once more ends where the document asks nothing more, or once the frame has answered it.
                    if (looked ? height <= lastHeight
                        : moved || answers || confirming !== null || !near(height, lastHeight)) endEpisode();
                    return false;
                }
                if (echo) {
                    confirming = excess;
                    if (!probe && !carried && echoed !== null) movingEcho ||= motionLeft() > 0;
                    scheduleReport();
                    return true;
                }
                if (!near(confirming, excess)) {
                    endEpisode();
                    return false;
                }
                confirming = null;
                if ((echoed !== null && goesOn(excess, inner)) || probe) {
                    const final = Boolean(probe || carried);
                    const since = !final && changedAt !== null ? echoChangedAt : null;
                    const left = final ? 0 : motionLeft();
                    const moving = since !== null || left > 0;
                    // A finite transition can end between the two echoes or before confirmation.
                    // Take its one last look now, while there is still a measurement to give it.
                    if (!final && movingEcho && !moving) {
                        beginProbe(excess);
                        return false;
                    }
                    clearHold();
                    held = { inner, excess, height: lastHeight, moving, final, motion: since === null && moving };
                    endEpisode();
                    setVerticalOverflowSuppressed(false);
                    tell(lastHeight, { held: excess });
                    if (moving) stand(since === null ? left : visibleNow() - Math.max(since, shownAt));
                    return true;
                }
                echoed = excess;
                echoChangedAt = changedAt;
                movingEcho = motionLeft() > 0;  // Only a confirmed echo carries motion to the next measure.
                carried = false;
                return false;
            };
            // The height the document measures as it is left, or null when that may differ from the last measure (a
            // scrollbar shown or hidden, a stop): its caller then measures again. measured is a measure just taken.
            const reportOnce = (measured) => {
                if (!root || disposed || !entryRan) return measured ?? null;
                if (!drawnYet) {
                    if (!hasDrawn(document.body)) return measured ?? null;
                    drawnYet = true;
                }
                let height = measured ?? measure();
                const inner = window.innerHeight;
                // Where the document asks no more than it already has, growth from then on is its own, also in a window
                // that only answers an older request.
                if (probe && height <= lastHeight) probe = { inner, grownTo: 0 };
                if (wholeDocument && !onBoard(inner)) {
                    const changed = Boolean(elsewhere && (elsewhere.changed
                        || (near(elsewhere.inner, inner) && !near(elsewhere.height, height))));
                    if (changed) endEpisode();
                    elsewhere = { inner, height, changed };
                    return height;
                }
                awaitedFrame = 0;
                namedFrame = 0;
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
                if (!height || !tell(height, echoed !== null ? { echoed } : {})) return settled;
                lastHeight = height;
                changedAt = null;
                if (near(inner, height)) received = inner;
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
            // The next animation frame may already see the new viewport. Sample the old one only while a last look
            // (probe) waits for its answer, and never treat a same-size rewrite as growth. A hidden tab is not
            // measured: what was drawn there is sampled as the tab is shown (onVisible), if still in the old window.
            const sampleGrowth = () => {
                if (probe?.inner === window.innerHeight && !document.hidden && measurable()) probe.grownTo = measure();
            };
            // A change in a board document is measured once a frame (nextFrame), and reported only when it moved that;
            // the report goes on from that same measure. A stop due its look once more is measured whatever moved
            // (followsItsFrame looks at it if this is its window).
            // A transition can pass between samples of getAnimations(). Match its own end to its
            // start before coalescing changes. A transition begun at an existing stop cannot reopen
            // that stop, and the stop after the final look stays final. Removed elements are not kept.
            const transitions = new WeakMap();
            const scheduleChange = (event) => {
                if (disposed) return;
                // Mutations come as their records.
                if (Array.isArray(event) || event?.type === 'load' || event?.type === 'loadedmetadata') {
                    changedAt ??= visibleNow();
                    sampleGrowth();
                }
                if (event?.type === 'transitionstart' || event?.type === 'transitionend' || event?.type === 'transitioncancel') {
                    const key = event.pseudoElement + '/' + event.propertyName;
                    const starts = transitions.get(event.target);
                    if (event.type === 'transitionstart') {
                        const active = starts || new Map();
                        active.set(key, held);
                        transitions.set(event.target, active);
                        return;
                    }
                    if (starts?.has(key)) {
                        const before = starts.get(key);
                        starts.delete(key);
                        if (held && held !== before && !held.final) held.moving = true;
                        else if (!held && !probe && !carried && echoed !== null) movingEcho = true;
                    }
                }
                if (changeFrame !== null) return;
                changeFrame = nextFrame((measurable) => {
                    changeFrame = null;
                    if (!measurable || !root || !document.body) return;
                    if (due()) {
                        report();
                        return;
                    }
                    const height = measure();
                    if (height === lastHeight) changedAt = null;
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
            const layoutCues = ['transitionstart', 'transitionend', 'transitioncancel', 'animationend',
                'load', 'loadedmetadata', 'pointerover', 'pointerout',
                'focusin', 'focusout'];
            // Account for the tab's time away and for what was drawn there (sampleGrowth), whether or not a timer had
            // to give up a measurement.
            const onVisible = () => {
                if (document.hidden) {
                    hiddenAt ??= window.performance.now();
                    return;
                }
                if (hiddenAt !== null) {
                    hiddenTime += window.performance.now() - hiddenAt;
                    hiddenAt = null;
                }
                sampleGrowth();
                if (!owedToVisible) return;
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
            // Every word names the height the parent gives the frame now (frame), one of the board's windows. New
            // bounds end a hold (the owner's height, Show all, Back). A fit (Natural height, Reset, or a height of the
            // parent's own choosing within the same bounds: shown, as when Widgets shows the frame again) carries its
            // number (fit): the parent took no report from before it, so the next one is measured once the window has
            // the height named (a word meanwhile names it anew) and said whole.
            // Only Natural height and Reset start what the document asked over (no echo of an older height): a page
            // that hid the frame, or chose its height, answered nothing it asked, so it goes on from what it has, a
            // stop of its own included where the frame is given the stop's window.
            window.__ouroWidgetOnViewport?.((viewport) => {
                const fresh = viewport.fit > 0 && !viewport.shown;
                const bounds = viewport.floor !== floor || viewport.ceiling !== ceiling;
                if (viewport.fit || viewport.shown) {
                    fit = Number(viewport.fit) || fit;
                    said = null;
                }
                if (viewport.frame) namedFrame = viewport.frame;
                if (viewport.fit || viewport.shown || awaitedFrame) awaitedFrame = viewport.frame || 0;
                if (fresh) lastHeight = 0;
                if (fresh || bounds) {
                    floor = viewport.floor;
                    ceiling = viewport.ceiling;
                    clearHold();
                    endEpisode();
                    received = 0;
                    elsewhere = null;
                }
                // The same bounds again (Widgets shows a frame it kept running): measured anew as after a change, where
                // a stop made while something moved, which ended while its page hid it, is looked at in its window.
                if (fresh || bounds) report();
                else {
                    shownAt = visibleNow();
                    refresh();
                }
            });
            window.__ouroWidgetOnDispose?.(() => {
                disposed = true;
                resizeFrame?.();
                resizeFrame = null;
                changeFrame?.();
                changeFrame = null;
                clearHold();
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
