// One layout per batch (docs/development/11-design-system.md "Chat viewport invariant"). A layout read right after a
// DOM write lays the whole document out again; code that reads and writes row by row pays that once per row (a page of
// history: hundreds of layouts, seconds each on a busy Mac). Inside a batch (`batch(fn)`: the reading owner's write is
// one, chat_reading_position.js `mutate`) `measure(read, apply)` defers its read: once `fn` has returned, every
// deferred read runs (one layout serves them all), then every `apply(value)` in the order asked. An `apply` that needs
// the layout it changed asks `measure` again (the next round). Outside a batch `apply(read())` runs at once. `read`
// only reads, `apply` only writes; whatever the reading owner restores after its write sees every round applied.
let queue = null;

export function measure(read, apply) {
    if (!queue) return void apply(read());
    queue.push([read, apply]);
}

// The line's content starts after its leading inset (which can change when it ceases to be the first row).
const contentTop = child => (child.firstElementChild || child).getBoundingClientRect().top;

/** Where a scroll box (a card's timeline) rests before a write: at its end or not, its scroll top, its newest child,
 * and the first child it shows with its content's distance below the scroll top, which a write that adds or frees children
 * before it leaves where it was. Its children lie in plain flow: the one shown is found by halves, one layout for them all. */
export function scrollPlace(el) {
    // Folded speech leaves hidden slots with zero rects, not ordered boxes.
    const children = Array.from(el.children).filter(node => !node.hidden);
    const box = el.getBoundingClientRect(), edge = box.top;
    const scale = el.offsetHeight && box.height / el.offsetHeight || 1;
    let low = 0, high = children.length - 1;
    while (low < high) {
        const mid = (low + high) >> 1;
        if (children[mid].getBoundingClientRect().bottom <= edge) low = mid + 1; else high = mid;
    }
    const child = children[low];
    return { pinned: el.scrollHeight - el.scrollTop - el.clientHeight <= 24, top: el.scrollTop, newest: el.lastElementChild,
        child, offset: child ? (contentTop(child) - edge) / scale : null };
}

/** The scroll top that keeps what `place` showed: a place at its end stays at its end, following a new last child. Its
 * shown child's content keeps its offset even when the line grows or shrinks. A removed or hidden line keeps the old scroll. */
export function keepPlace(el, place) {
    if (place.pinned && el.lastElementChild !== place.newest) return el.scrollHeight;
    const child = place.child;
    if (child?.parentNode !== el || child.hidden) return place.top;
    const box = el.getBoundingClientRect(), scale = el.offsetHeight && box.height / el.offsetHeight || 1;
    return el.scrollTop + (contentTop(child) - box.top) / scale - place.offset;
}

// `settle()` runs before each round's reads: the reading owner wakes the rows its write changed (chat_row_sleep.js), so
// no read lays a sleeping row out on its own.
export function batch(fn, settle = () => {}) {
    const outer = !queue;
    if (outer) queue = [];
    try {
        const result = fn();
        while (queue.length) {
            settle();
            const round = queue.splice(0);
            const values = round.map(([read]) => read());
            round.forEach(([, apply], index) => apply(values[index]));
        }
        return result;
    } finally {
        if (outer) queue = null;
    }
}
