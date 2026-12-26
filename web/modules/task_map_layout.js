/**
 * The subagent map's pure parts (docs/DESIGN.md §5 "The subagent map"), the A2 fork:
 * a root's tree of helpers, which members of a team stand as the fork's named rows, the curve from the team's centre
 * token to a row's and what the Team list names. No DOM: the map (task_map.js) draws the answers and the node tests run
 * them on real-shaped trees.
 */

/** The fork's rows. A larger team has the last of them for everyone it does not name (`More subagents`,
 *  task_map_rows.js), so it names one fewer: `rowsFor` a team of `n`. */
export const ROWS = 4;
export const rowsFor = (n) => (n > ROWS ? ROWS - 1 : n);

/**
 * The tree the map draws. `list` holds its members in order of appearance, the root first: `{ id, parent, ... }` with the
 * facts task_map_facts.js reads. A member whose parent is not in the list hangs under the root; one the root cannot
 * reach is left out. `busy(id)` says how much work a branch still runs: its own (working 3, any other live state 2) or
 * the busiest below it, so a branch that still works keeps its row after its lead has finished. `twin(id)` numbers a
 * namesake among its siblings from the second on, in their order of appearance (0 for the first and for a name of its
 * own), so the first keeps its name as the others arrive. `count(id, whole)` is how many a team holds, with `whole`
 * every descendant: the members of the list, each where its card stands, and those only `teamOf(id)` names, which have no
 * card on the page.
 */
export function mapTree(list, rootName = 'Root', teamOf = () => []) {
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
    const count = (id, whole = false) => {
        const seen = new Set(), due = [id];
        while (due.length) {
            const at = due.pop(), cardless = teamOf(at).filter((k) => !by.has(k));
            for (const k of [...(kids.get(at) || []).map((n) => n.id), ...cardless]) {
                if (!seen.has(k)) { seen.add(k); if (whole) due.push(k); }
            }
        }
        return seen.size;
    };
    return { root, by, rootName, nodes: list.filter((n) => size.has(n.id)), kids: (id) => kids.get(id) || [], up, path, size, count,
        twin: (id) => twin.get(id) || 0, busy: (id) => busy.get(id) || 0, below: (id) => (id === root.id ? order.slice(1) : order.filter((n) => n !== by.get(id)
            && path(n).some((q) => q.id === id))) };
}

/** The team whose fork is read for `sel`: its own when it leads one, else its parent's. */
export const teamOwner = (T, sel) => (T.kids(sel.id).length ? sel : T.up(sel) || T.root);

const frontWeight = (T, n, chosen) => (n.id === chosen ? 1000 : 0) + (n.view?.hue === 'owner' ? 100 : 0)
    + T.busy(n.id) * 10 + (T.kids(n.id).length ? 5 : 0);

/** Did any priority or position that decides whom the fork names change during a live update? */
export function frontChanged(before, T, owner, chosen) {
    const group = T.kids(owner);
    if (!before || group.length <= rowsFor(T.count(owner))) return false;
    const prev = before.kids(owner);
    return group.length !== prev.length || group.some((n, i) => n.id !== prev[i].id
        || frontWeight(T, n, chosen) !== frontWeight(before, prev[i], chosen));
}

/** `cards` of one team in its order (`named`, its members' ids as its server and its live frames give them), a card it does
 *  not name after them as it came: a reload that brings them in another order changes no row, number or place. */
export function inTeamOrder(cards, named, idOf) {
    const at = new Map(named.map((id, i) => [id, i])), last = named.length;
    return named.length ? [...cards].sort((a, b) => (at.get(idOf(a)) ?? last) - (at.get(idOf(b)) ?? last)) : cards;
}

/** Which `count` of `group` stand as rows (as buds): all that fit; else the chosen member, the owner's move, busy branches
 *  and leads first, each kept in the team's own order. `held`, the ids the fork drew last time: while they still stand they
 *  keep their places and only a free slot (a member gone, a team growing into room) takes the next by that order, so nothing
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
        rows: members.filter(hit).map((n) => ({ n, path: whole ? T.path(n).slice(1, -1) : [], kids: T.count(n.id) })),
    };
}
