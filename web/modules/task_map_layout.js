/**
 * The subagent map's pure parts (docs/DESIGN.md §5 "The subagent map"), the A2 fork:
 * a root's tree of helpers, which members of a team stand as the fork's named rows, the curve from the team's centre
 * token to a row's and what the Team list names. No DOM: the map (task_map.js) draws the answers and the node tests run
 * them on real-shaped trees.
 */

/** The fork's named rows; the rest of a team is counted on its Team door and named in its list. */
export const ROWS = 4;

/**
 * The tree the map draws. `list` holds its members in order of appearance, the root first: `{ id, parent, ... }` with the
 * facts task_map_facts.js reads. A member whose parent is not in the list hangs under the root; one the root cannot
 * reach is left out. `busy(id)` says how much work a branch still runs: its own (working 3, any other live state 2) or
 * the busiest below it, so a branch that still works keeps its row after its lead has finished. `twin(id)` numbers a
 * namesake among its siblings from the second on, in their order of appearance (0 for the first and for a name of its
 * own), so the first keeps its name as the others arrive.
 */
export function mapTree(list, rootName = 'Root') {
    const root = list?.[0];
    if (!root) return null;
    const by = new Map(list.map((n) => [n.id, n]));
    const kids = new Map(list.map((n) => [n.id, []]));
    const parent = new Map(), twin = new Map(), named = new Map();
    for (const n of list.slice(1)) {
        const p = n.parent != null && by.has(n.parent) && n.parent !== n.id ? n.parent : root.id;
        parent.set(n.id, p);
        kids.get(p).push(n);
        const k = `${p}\u0000${n.name}`, seen = (named.get(k) || 0) + 1;
        named.set(k, seen);
        if (seen > 1) twin.set(n.id, seen);
    }
    const size = new Map(), busy = new Map(), order = [];
    const walk = (n, depth) => {
        size.set(n.id, 0);
        order.push(n);
        let s = 0, b = n.view?.shape === 'moving' ? 3 : n.live ? 2 : 0;
        for (const k of kids.get(n.id)) {
            if (size.has(k.id) || depth > 64) continue;
            walk(k, depth + 1);
            s += 1 + size.get(k.id);
            b = Math.max(b, busy.get(k.id));
        }
        size.set(n.id, s);
        busy.set(n.id, b);
    };
    walk(root, 0);
    const up = (n) => (n && n !== root ? by.get(parent.get(n.id)) || root : null);
    const path = (n) => {
        const out = [];
        for (let q = n, g = 0; q && g < 66; q = up(q), g += 1) out.unshift(q);
        return out;
    };
    return { root, by, rootName, nodes: list.filter((n) => size.has(n.id)), kids: (id) => kids.get(id) || [], up, path, size,
        twin: (id) => twin.get(id) || 0, busy: (id) => busy.get(id) || 0, below: (id) => (id === root.id ? order.slice(1) : order.filter((n) => n !== by.get(id)
            && path(n).some((q) => q.id === id))) };
}

/** The team whose fork is read for `sel`: its own when it leads one, else its parent's. */
export const teamOwner = (T, sel) => (T.kids(sel.id).length ? sel : T.up(sel) || T.root);

const frontWeight = (T, n, chosen) => (n.id === chosen ? 1000 : 0) + (n.view?.hue === 'owner' ? 100 : 0)
    + T.busy(n.id) * 10 + (T.kids(n.id).length ? 5 : 0);

/** Did any priority or position that decides the fork's four places change during a live update? */
export function frontChanged(before, T, owner, chosen) {
    const group = T.kids(owner);
    if (!before || group.length <= ROWS) return false;
    const prev = before.kids(owner);
    return group.length !== prev.length || group.some((n, i) => n.id !== prev[i].id
        || frontWeight(T, n, chosen) !== frontWeight(before, prev[i], chosen));
}

/** Which of `group` stand as rows: all that fit; else the chosen member, the owner's move, busy branches and leads
 *  first, each kept in the team's own order. `held`, the ids the fork drew last time: while they still stand they keep
 *  their places and only a free slot (a member gone, a team growing into room) takes the next by that order, so nothing
 *  is reshuffled under the reader; `null` chooses afresh. */
export function front(T, group, chosen = '', held = null, count = ROWS) {
    if (group.length <= count) return group;
    const at = new Map(group.map((n, i) => [n.id, i]));
    const weight = (n) => frontWeight(T, n, chosen);
    const keep = new Set((held || []).filter((id) => at.has(id)).slice(0, count));
    if (chosen && at.has(chosen) && !keep.has(chosen)) {
        // The chosen member always stands: it takes the slot of the quietest one kept.
        if (keep.size >= count) keep.delete([...keep].sort((a, b) => weight(T.by.get(a)) - weight(T.by.get(b)) || at.get(b) - at.get(a))[0]);
        keep.add(chosen);
    }
    if (keep.size < count) {
        for (const n of [...group].sort((a, b) => weight(b) - weight(a) || at.get(a.id) - at.get(b.id))) {
            if (keep.size >= count) break;
            keep.add(n.id);
        }
    }
    return group.filter((n) => keep.has(n.id));
}

const f1 = (v) => String(Math.round(v * 10) / 10);
/** The thin S-curve from the centre token `a` to a row's token `z` (centres, px): it leaves the centre level and arrives
 *  level, its handles at 68% and 32% of the way across. */
export function forkPath(a, z) {
    const dx = z.x - a.x;
    return `M${f1(a.x)},${f1(a.y)} C ${f1(a.x + dx * 0.68)},${f1(a.y)} ${f1(a.x + dx * 0.32)},${f1(z.y)} ${f1(z.x)},${f1(z.y)}`;
}

/** What the Team list names: `ownerId`'s own team, or with `whole` every descendant of the root in the tree's order.
 *  `query` finds by name, title, model, executor, state word and id. A row of the whole list says its way down from
 *  under the root (`path`, its leads from the root's own team to its parent), so two helpers of one name in different
 *  branches read apart, as namesakes of one team do by their number (`mapTree` twin). */
export function rosterOf(T, ownerId, { whole = false, query = '' } = {}) {
    const members = whole ? T.below(T.root.id) : T.by.has(ownerId) ? T.kids(ownerId) : [];
    const q = String(query || '').trim().toLowerCase();
    const hit = (n) => !q || [n.name, n.title, n.id, n.word, n.harnessName, n.basis === 'unknown' ? '' : n.modelWords]
        .join(' ').toLowerCase().includes(q);
    return {
        members,
        rows: members.filter(hit).map((n) => ({ n, path: whole ? T.path(n).slice(1, -1) : [], kids: T.kids(n.id).length })),
    };
}
