// What a read brings again is not written again: a row keeps its nodes by its key and only its changed words are put in,
// so a reader's selection or focus in the rest outlives the read (DESIGN "A repaint keeps the reading place"), and words
// the translation overlay rewrote in place are not put back in English. Costs' tables, period and rooms, Activity's sections,
// and the list headings on Settings › Accounts and keys and Settings › Models.
import { restoreFocusWithoutReveal } from './scroll_fade.js';

const written = new WeakMap();  // what was last written into a node
const keys = new WeakMap();  // a row's key

function put(node, part, value) {
    if (written.get(node) === value) return false;
    written.set(node, value);
    node[part] = value;
    return true;
}
/** Write a node's words unless they are the ones it was last given; true when they changed. */
export const writeText = (node, text) => put(node, 'textContent', text);
export const writeHtml = (node, html) => put(node, 'innerHTML', html);
/** `node` was just made from markup, before the overlay saw it: what it holds is what it was given. */
export const wroteHtml = (node) => { written.set(node, node.innerHTML); };

/** The one element `html` describes (a table's own rows are made as elements instead). */
export function rowFrom(html) {
    const box = document.createElement('div');
    box.innerHTML = html;
    return box.firstElementChild;
}

// Where the reader's selection starts and ends among `rows`. Taking a row out of the document takes a selection out of
// it, so these rows keep their place and the others move around them; where the two traded places, the start keeps its own.
function heldBySelection(rows) {
    const selection = document.getSelection?.();
    if (!selection?.rangeCount || selection.isCollapsed) return [];
    const range = selection.getRangeAt(0);
    const [from, to] = [range.startContainer, range.endContainer].map((node) => rows.findIndex((row) => row.contains(node)));
    if (from < 0) return to < 0 ? [] : [to];
    return to > from ? [from, to] : [from];
}

/** Draw `items` as `host`'s children: `key(item)` names a row, `make(item)` builds a new one, `write(row, item)` writes
 *  what changed in it and says whether anything did. An unchanged row keeps its place while such rows keep their order;
 *  any other is put in front of the one that follows it, only where it is not there already. */
export function patchRows(host, items, { key, make, write = () => false }) {
    const kept = new Map([...host.children].map((row) => [keys.get(row), row]));
    const placed = items.map((item) => {
        const id = key(item);
        const old = kept.get(id);
        kept.delete(id);
        const row = old || make(item);
        keys.set(row, id);
        const wrote = write(row, item);
        return { row, same: Boolean(old) && !wrote };
    });
    const rows = placed.map(({ row }) => row);
    const live = new Set(rows);
    for (const row of [...host.children]) if (!live.has(row)) row.remove();
    const position = new Map([...host.children].map((row, at) => [row, at]));
    const held = heldBySelection(rows);
    const focused = document.activeElement;
    const focusAt = focused && host.contains(focused) ? rows.findIndex((row) => row.contains(focused)) : -1;
    // Keep the focused branch in place too, unless it would cross a selection endpoint. In that conflict only the
    // focused branch has to move; the native range keeps its existing pins.
    if (focusAt >= 0 && !held.includes(focusAt)
        && held.every((pin) => (pin < focusAt) === (position.get(rows[pin]) < position.get(rows[focusAt])))) {
        held.push(focusAt);
    }
    let last = -1;
    const stays = placed.map(({ row, same }, at) => {
        const here = position.get(row) ?? -1;
        const free = same && held.every((pin) => pin <= at || here < position.get(rows[pin]));
        if (here <= last || !(free || held.includes(at))) return false;
        last = here;
        return true;
    });
    let next = null;
    let movedFocus = false;
    for (let at = rows.length - 1; at >= 0; at -= 1) {
        const row = rows[at];
        if (!stays[at] && (row.parentElement !== host || (row.nextElementSibling || null) !== next)) {
            movedFocus ||= at === focusAt;
            if (at === focusAt && typeof host.moveBefore === 'function') host.moveBefore(row, next);
            else host.insertBefore(row, next);
        }
        next = row;
    }
    // Older engines detach on insertBefore. Restore only a surviving control's lost focus, never a new focus choice.
    if (movedFocus && (!document.activeElement || document.activeElement === document.body)
        && focused.isConnected && host.contains(focused)) restoreFocusWithoutReveal(focused);
}

// Rows given as markup (Activity's sections). Beside each drawn row the markup it was drawn from is kept, parsed by the
// engine, so a draw compares what a row said with what it says now, never the document, whose words the overlay may
// have translated. A row whose root names its work (`data-row-key`) stays that work's row and only its changed parts
// are drawn again: a part whose own tag and attributes stay and which holds nothing but elements is written part by
// part, its parts by their place, or by their own keys where each names one (a group's rows, through `patchRows`); any
// other changed part is drawn whole in its place. A name or an open Details the reader is in thus outlives a caption
// said again beside it or a neighbour arriving in its group, and no other work's row takes those nodes. A row naming
// no key is the same row only while all of its markup is. A fold's state is the owner's, never a change of its row.
const said = new WeakMap();  // a drawn row, or a part put in whole → the markup it was drawn from, parsed, folds aside
const rowKey = (node) => node.dataset?.rowKey;
const elementsOf = (node) => [...node.children];
const sameShell = (a, b) => a.tagName === b.tagName && a.getAttributeNames().length === b.getAttributeNames().length
    && a.getAttributeNames().every((name) => b.getAttribute(name) === a.getAttribute(name));
// Words of its own (other than the spaces between its parts) are said again with the whole part.
const holdsPartsOnly = (node) => node.textContent.replace(/\s+/g, '')
    === elementsOf(node).map((part) => part.textContent).join('').replace(/\s+/g, '');

function unfolded(html) {
    const node = rowFrom(html);
    for (const fold of [node, ...node.querySelectorAll('[open]')]) fold.removeAttribute('open');
    return node;
}

/** `node`, just put in, says `now`: so does each keyed row inside it, which keeps its key there. */
function remember(node, now) {
    const [nodes, nows] = [node, now].map((each) => [each, ...each.querySelectorAll('[data-row-key]')]);
    nodes.forEach((each, at) => {
        said.set(each, nows[at]);
        if (rowKey(nows[at])) keys.set(each, `row:${rowKey(nows[at])}`);
    });
    return node;
}

/** Write over `live`'s parts what `now` says where `was` said otherwise; false where it cannot go part by part. */
function writeParts(live, was, now, fresh) {
    const [lives, wases, nows, freshes] = [live, was, now, fresh].map(elementsOf);
    if (!holdsPartsOnly(was) || !holdsPartsOnly(now)) return false;
    if (nows.length && [...wases, ...nows].every(rowKey)) {
        patchRows(live, nows.map((each, at) => ({ now: each, fresh: () => freshes[at] })), MARKUP_ROWS);
        return true;
    }
    if (lives.length !== wases.length || wases.length !== nows.length) return false;
    nows.forEach((part, at) => {
        if (wases[at].isEqualNode(part) || (sameShell(wases[at], part) && writeParts(lives[at], wases[at], part, freshes[at]))) return;
        live.insertBefore(remember(freshes[at], part), lives[at]);
        lives[at].remove();
    });
    return true;
}

const MARKUP_ROWS = {
    key: (item) => (item.own !== undefined ? `own:${item.own}` : rowKey(item.now) ? `row:${rowKey(item.now)}` : item.html.replaceAll(' open>', '>')),
    make: (item) => remember(item.fresh(), item.now),
    write(row, { now, fresh }) {
        const was = said.get(row);
        said.set(row, now);
        if (!was || was.isEqualNode(now)) return false;
        const node = fresh();
        for (const name of row.getAttributeNames()) if (name !== 'open' && !node.hasAttribute(name)) row.removeAttribute(name);
        for (const name of node.getAttributeNames()) {
            if (name !== 'open' && row.getAttribute(name) !== node.getAttribute(name)) row.setAttribute(name, node.getAttribute(name));
        }
        if (!writeParts(row, was, now, node)) {
            row.replaceChildren(...node.childNodes);
            remember(row, now);
        }
        return true;
    },
};

/** Draw markup rows as `host`'s children, as above. `own[i]`, where given, names row i in place of its `data-row-key`:
 *  a key the page keeps in its script, never written into the document (a fallback head's entry: its route, window, tier). */
export function patchMarkupRows(host, htmls, own = []) {
    patchRows(host, htmls.map((html, at) => ({ html, own: own[at], now: unfolded(html), fresh: () => rowFrom(html) })), MARKUP_ROWS);
}
