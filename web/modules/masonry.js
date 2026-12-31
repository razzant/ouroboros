/* Absolute-position masonry for the Widgets board and the cards of Browse. `layout()` measures the
   container and its items, plans the columns (`planMasonryLayout`, pure) and
   writes the plan back ONLY as narrow custom properties — `--masonry-w/-x/-y`
   on each item, `--masonry-h` on the container — which one static rule set in
   web/style.css turns into width / transform / height. The visual order is the
   caller's explicit key order (`options.order`), never the DOM order: a reorder
   relayouts without moving a node, so a running <iframe> in a card is never
   reloaded by it. The owner's column spans (`options.spans`, docs/DESIGN.md
   "Widgets board") override the author's span class; a board without them is
   planned exactly as before. `applyMasonry` returns an idempotent disposer. */

// Nothing moves in the DOM, so tab order follows the DOM, not the visual order.

const bound = new WeakMap();
// An owner span this large or larger means every track the board has.
const FULL_SPAN = 12;

function shortestColumn(columns) {
    let index = 0;
    for (let i = 1; i < columns.length; i += 1) {
        if (columns[i] < columns[index]) index = i;
    }
    return index;
}

function bestPair(columns) {
    if (columns.length < 2) return 0;
    let index = 0;
    let best = Math.max(columns[0], columns[1]);
    for (let i = 1; i < columns.length - 1; i += 1) {
        const candidate = Math.max(columns[i], columns[i + 1]);
        if (candidate < best) {
            best = candidate;
            index = i;
        }
    }
    return index;
}

// The leftmost run of `span` adjacent tracks whose tallest track is lowest.
function bestRun(columns, span) {
    let index = 0;
    let best = Infinity;
    for (let i = 0; i + span <= columns.length; i += 1) {
        const top = Math.max(...columns.slice(i, i + span));
        if (top < best) {
            best = top;
            index = i;
        }
    }
    return index;
}

// The owner's span of one card (a column count), 0 when the owner chose none.
function ownerSpan(value) {
    const span = Math.trunc(Number(value));
    return span >= 1 ? Math.min(span, FULL_SPAN) : 0;
}

export function planMasonryLayout(width, itemSpecs, options = {}) {
    const gap = Number(options.gap ?? 14);
    const minColumnWidth = Number(options.minColumnWidth ?? 280);
    const denseMinColumnWidth = Number(options.denseMinColumnWidth ?? 240);
    // The owner's span replaces the author's. A full-width card takes every
    // track when it is placed, so it leaves the track count to its author's span.
    const owners = itemSpecs.map((item) => ownerSpan(item.owner));
    const spans = itemSpecs.map((item, index) => (
        owners[index] && owners[index] < FULL_SPAN ? owners[index] : (Number(item.span) >= 2 ? 2 : 1)
    ));
    const desiredColumns = spans.reduce((total, span) => total + span, 0);
    const availableColumns = Math.max(1, Math.floor((width + gap) / (minColumnWidth + gap)));
    let count = Math.min(desiredColumns, availableColumns);

    // Multiple wide cards cannot pack usefully into three tracks: every pair
    // overlaps an occupied track and leaves a tall visual void. When four
    // still-legible tracks fit, let wide cards sit side by side. One-wide and
    // narrow layouts retain the ordinary minimum width.
    const wideCount = spans.filter((span) => span >= 2).length;
    const denseAvailableColumns = Math.max(
        1,
        Math.floor((width + gap) / (denseMinColumnWidth + gap)),
    );
    if (wideCount >= 2 && denseAvailableColumns >= 4) {
        count = Math.min(desiredColumns, denseAvailableColumns);
    }

    // On the common four-track desktop layout, one narrow card between
    // multiple wide cards otherwise occupies only half of the right lane.
    // That leaves a persistent visual hole and needlessly squeezes long
    // readouts. Treat the lone narrow span as a responsive width hint and
    // give it the same readable lane width as its wide neighbours. An owner's
    // span is a choice, not a hint: it is never widened.
    const effectiveSpans = [...spans];
    const narrowIndexes = spans
        .map((span, index) => span === 1 ? index : -1)
        .filter((index) => index >= 0);
    if (count === 4 && wideCount >= 2 && narrowIndexes.length === 1 && !owners[narrowIndexes[0]]) {
        effectiveSpans[narrowIndexes[0]] = 2;
    }

    const columnWidth = Math.floor((width - gap * (count - 1)) / count);
    const heights = Array(count).fill(0);
    const placements = itemSpecs.map((item, index) => {
        const span = owners[index] >= FULL_SPAN ? count : Math.min(effectiveSpans[index], count);
        let column = span === 2 ? bestPair(heights) : shortestColumn(heights);
        if (span > 2) column = bestRun(heights, span);
        const top = Math.max(...heights.slice(column, column + span));
        const left = column * (columnWidth + gap);
        const itemWidth = span * columnWidth + (span - 1) * gap;
        const bottom = top + Math.max(0, Number(item.height) || 0) + gap;
        for (let i = column; i < column + span; i += 1) heights[i] = bottom;
        return { span, column, top, left, width: itemWidth };
    });
    return {
        columnCount: count,
        columnWidth,
        availableColumns,
        height: Math.max(0, Math.max(...heights, 0) - gap),
        placements,
    };
}

// Items in the caller's key order; keys the order does not name keep their
// relative DOM order after the named ones (the `sortTabsByWidgetOrder` rule).
function orderedItems(container, config) {
    const rank = new Map(config.order.map((key, index) => [key, index]));
    return Array.from(container.querySelectorAll(config.itemSelector))
        .map((item, index) => {
            const key = config.keyOf(item);
            return { item, index, rank: rank.has(key) ? rank.get(key) : Number.MAX_SAFE_INTEGER };
        })
        .sort((a, b) => a.rank - b.rank || a.index - b.index)
        .map((entry) => entry.item);
}

// Returns the width it laid out at, 0 when it measured none.
function layout(container, config) {
    // A board out of sight is not measured: reading it would lay out what its hidden page skips. Shown again, it is
    // laid out at once (widgets.js `render`).
    if (container.checkVisibility?.() === false) return 0;
    const items = orderedItems(container, config);
    if (!items.length) {
        container.style.removeProperty('--masonry-h');
        return 0;
    }
    const width = container.clientWidth;
    if (!width) return 0;
    const spanClass = config.spanClass || 'widgets-card-span-2';
    const keys = items.map((item) => config.keyOf(item));
    const itemSpecs = items.map((item, idx) => ({
        span: item.classList.contains(spanClass) ? 2 : 1,
        height: item.offsetHeight,
        owner: config.spans[keys[idx]],
    }));
    const plan = planMasonryLayout(width, itemSpecs, config);
    items.forEach((item, idx) => {
        const placement = plan.placements[idx];
        item.style.setProperty('--masonry-w', `${placement.width}px`);
        // A card the owner is carrying (`config.held`) stays where the pointer has it.
        if (keys[idx] && keys[idx] === config.held) return;
        item.style.setProperty('--masonry-x', `${placement.left}px`);
        item.style.setProperty('--masonry-y', `${placement.top}px`);
    });
    container.style.setProperty('--masonry-h', `${plan.height}px`);
    // The caller may ask what one card would be under another owner span: a
    // width depends on the spans alone, so the same specs answer, unmeasured;
    // and where every card would go in another key order, at today's heights.
    const specOf = new Map(keys.map((key, idx) => [key, itemSpecs[idx]]));
    config.onLayout?.(plan, items, (index, owner) => planMasonryLayout(
        width, itemSpecs.map((spec, i) => (i === index ? { ...spec, owner } : spec)), config,
    ), (order) => planMasonryLayout(width, order.map((key) => specOf.get(key)).filter(Boolean), config));
    return width;
}

/**
 * Bind (once per container) and schedule a layout. A later call with
 * `options.order` replaces the key order, with `options.spans` the owner's
 * spans by key, with `options.held` the key of a card being carried ('' for
 * none: its position is the caller's), with `options.onLayout` the callback that
 * receives each plan, its items, `replan(index, owner)` and `planOrder(keys)`,
 * and relayouts; every call returns the same idempotent disposer, which
 * disconnects the observers, cancels a pending frame and forgets the container.
 * `options.now` lays out within the call (the board shown again: its first paint
 * has its widths). `options.followWidthOf`, given when binding, is the box the
 * board takes its width from and whose size its own layout never changes (its
 * scroller): a new width is laid out when a ResizeObserver reports that box, after
 * layout and before paint, so no frame paints the cards at the old widths, whatever
 * moved it (a window resize, a page zoom, the shell's layout switch, the sidebar);
 * until then a script reading the layout, or a snapshot drawn outside a frame, still
 * finds them.
 * Otherwise one layout runs per frame, after the change that asked for it was painted.
 */
export function applyMasonry(container, options = {}) {
    if (!container) return () => {};
    const existing = bound.get(container);
    if (existing) {
        if (Array.isArray(options.order)) existing.config.order = options.order.slice();
        if (options.spans) existing.config.spans = { ...options.spans };
        if (typeof options.held === 'string') existing.config.held = options.held;
        if (options.onLayout) existing.config.onLayout = options.onLayout;
        existing.run(options.now === true);
        return existing.dispose;
    }
    const config = {
        itemSelector: options.itemSelector || '.widgets-card',
        gap: options.gap ?? 14,
        minColumnWidth: options.minColumnWidth ?? 280,
        spanClass: options.spanClass || 'widgets-card-span-2',
        keyOf: options.keyOf || ((item) => item.dataset.widgetKey || ''),
        order: Array.isArray(options.order) ? options.order.slice() : [],
        spans: { ...options.spans },
        held: typeof options.held === 'string' ? options.held : '',
        onLayout: options.onLayout || null,
    };
    // One layout per frame however many triggers land before it, or one at once (`now`).
    let frame = 0;
    // The width the board was last laid out at.
    let laidOut = 0;
    const run = (now = false) => {
        if (frame) cancelAnimationFrame(frame);
        frame = 0;
        if (now) {
            laidOut = layout(container, config);
            return;
        }
        frame = requestAnimationFrame(() => {
            frame = 0;
            laidOut = layout(container, config);
        });
    };
    const observedItems = new Set();
    const itemResizeObserver = new ResizeObserver(() => run());
    const observeItems = () => {
        Array.from(observedItems).forEach((item) => {
            if (container.contains(item)) return;
            itemResizeObserver.unobserve(item);
            observedItems.delete(item);
        });
        container.querySelectorAll(config.itemSelector).forEach((item) => {
            if (observedItems.has(item)) return;
            observedItems.add(item);
            itemResizeObserver.observe(item);
        });
    };
    const resizeObserver = new ResizeObserver(() => run());
    resizeObserver.observe(container);
    // Its border box: a scroll bar coming or going there, or the board's own height, is no new width for it, so laying
    // out within its report asks nothing more of it in that frame (no observer loop).
    const widthObserver = options.followWidthOf ? new ResizeObserver(() => {
        if (container.checkVisibility?.() !== false && container.clientWidth !== laidOut) run(true);
    }) : null;
    widthObserver?.observe(options.followWidthOf, { box: 'border-box' });
    const mutationObserver = new MutationObserver(() => {
        observeItems();
        run();
    });
    mutationObserver.observe(container, { childList: true, subtree: true });
    const entry = { config, run };
    entry.dispose = () => {
        if (bound.get(container) !== entry) return;
        bound.delete(container);
        if (frame) cancelAnimationFrame(frame);
        frame = 0;
        resizeObserver.disconnect();
        itemResizeObserver.disconnect();
        mutationObserver.disconnect();
        observedItems.clear();
        widthObserver?.disconnect();
    };
    bound.set(container, entry);
    observeItems();
    run(options.now === true);
    return entry.dispose;
}
