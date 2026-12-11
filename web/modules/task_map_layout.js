/**
 * The subagent map's geometry (docs/DESIGN.md §5 "The subagent map"), the owner's chosen design 6.2 "Loupe+": which
 * members of a work's tree stand as a token with a caption, which as a bead, where each stands and the lines between
 * them. Pure functions without the DOM: the map (task_map.js) draws the answer and the node tests run it on real trees.
 *
 * A node is its executor's token with its caption under it; a step to the right is the next generation; every link
 * leaves its parent's token; the path to the selected member is lit.
 *  - The path from the root to the team being read stands on one horizontal trunk, generation by generation; each node
 *    of the path has its whole team in the next column, in order of appearance, whoever is selected.
 *  - The team being read (the selected member's children, or a leaf with its siblings) stands as captioned tokens; whoever
 *    finds no height keeps its place in that order as a bead on the team's stem, and the rest wait behind a "+N".
 *  - A coordinator's own children in the read team are a cluster of beads right of its token, on its own short stem.
 *  - Earlier generations shrink: the path's node keeps its token, its siblings are beads on the same stem, and in a
 *    tight map one number under the token.
 *  - The trunk never runs through a member: about a third of a rank stands above it, the rest below, so the branches
 *    take different masses. Nothing is reordered for the thread and nothing is hidden while there is room.
 *  - Where even one token each does not fit, the earliest generations wait behind one "…" on the trunk, which lists them;
 *    the read team's parent always stands.
 */

export const TK = 30;
export const BEAD = 8;
export const CELL = 11;
const GAPB = 8;
const LEAF = TK + 2 + 28;          // the token, a gap and two caption lines of 14px
const ROOTW = 34;
const ROOTH = TK + 2 + 14;
const CW0 = 88;
const CWPREF = 100;
const CTX0 = 64;
const CTXMAX = 88;
const NAME = 600;
const SUB = 400;
const PMIN = 16;                    // an earlier generation's narrowest pitch: a 12px token and its lane
const CWMIN = 64;                   // the read column's narrowest width
const FOLDW = 20, FOLDH = 16, FOLDL = 8;   // the "…" holding the earliest generations, and the lane before it
// The one geometry: ranks of a read team, captioned rows per rank, the height budget, the lane between columns, the trunk's
// gap, the widest read column, a link's two corner radii and the stagger of members born in one gesture (task_map.js).
export const LOUPE = Object.freeze({ ranks: 4, rows: 5, hb: 304, lane: 22, trunk: 10, gapY: 4, cwMax: 148, rc: 10, rt: 12, stagger: 10 });
const P = LOUPE;

/**
 * The tree the map draws. `list` holds its members in order of appearance, the root first: `{ id, parent, name, subs,
 * live, harnessName }` (`subs` the model line's forms from the fullest, empty while no record names its model). A member
 * whose parent is not in the list hangs under the root; one the root cannot reach is left out.
 */
export function mapTree(list, rootName = 'Root') {
    const root = list?.[0];
    if (!root) return null;
    const by = new Map(list.map((n) => [n.id, n]));
    const kids = new Map(list.map((n) => [n.id, []]));
    const parent = new Map();
    for (const n of list.slice(1)) {
        const p = n.parent != null && by.has(n.parent) && n.parent !== n.id ? n.parent : root.id;
        parent.set(n.id, p);
        kids.get(p).push(n);
    }
    const size = new Map();
    const walk = (n, depth) => {
        size.set(n.id, 0);
        let s = 0;
        for (const k of kids.get(n.id)) {
            if (size.has(k.id) || depth > 64) continue;
            walk(k, depth + 1);
            s += 1 + size.get(k.id);
        }
        size.set(n.id, s);
    };
    walk(root, 0);
    const up = (n) => (n && n !== root ? by.get(parent.get(n.id)) || root : null);
    const path = (n) => {
        const out = [];
        for (let q = n, g = 0; q && g < 66; q = up(q), g += 1) out.unshift(q);
        return out;
    };
    const T = { root, by, rootName, nodes: list.filter((n) => size.has(n.id)), kids: (id) => kids.get(id) || [], up, path, size };
    T.labels = labelsFor(T);
    return T;
}

// A caption's forms, from the full name to the shortest. Siblings whose names share a beginning lose it in whole words;
// when even that does not fit, the first and last words stay ("G7…astra"). Nothing is cut inside a word.
function shortBase(n) {
    const s = n.name, cut = s.split(/\s[·—|]\s/)[0];
    return cut.length >= 3 && cut.length < s.length ? cut : s;
}
function labelsFor(T) {
    const out = new Map();
    for (const p of T.nodes) {
        const ks = T.kids(p.id);
        if (!ks.length) continue;
        const bases = ks.map(shortBase);
        // Namesakes ("pack10 · … A", "pack10 · … B") keep the word their names part at.
        const same = new Map();
        bases.forEach((b, i) => { if (!same.has(b)) same.set(b, []); same.get(b).push(i); });
        for (const [b, idxs] of same) {
            if (idxs.length < 2) continue;
            const tk = idxs.map((i) => ks[i].name.split(/[\s·—|:,]+/).filter(Boolean));
            const maxLen = Math.max(...tk.map((t) => t.length));
            let d = 0;
            for (; d < maxLen; d += 1) if (new Set(tk.map((t) => t[d] || '')).size > 1) break;
            const lasts = new Set(tk.map((t) => t[t.length - 1] || ''));
            idxs.forEach((i, j) => {
                const last = tk[j][tk[j].length - 1] || '';
                const w = (last.length <= 3 && lasts.size > 1 ? last : (tk[j][d] || '')).replace(/[.,;:!?…]+$/, '');
                if (w) bases[i] = b.length > 18 && /\s/.test(b) ? w : `${b} ${w}`;
            });
        }
        const toks = bases.map((b) => b.split(/([-_]+)/));
        const groups = new Map();
        ks.forEach((k, i) => {
            if (toks[i].length < 3) return;
            if (!groups.has(toks[i][0])) groups.set(toks[i][0], []);
            groups.get(toks[i][0]).push(i);
        });
        const strip = new Map();
        for (const idxs of groups.values()) {
            if (idxs.length < 2) continue;
            let common = 0;
            const minLen = Math.min(...idxs.map((i) => toks[i].length));
            for (let j = 0; j < minLen - 1; j += 2) {
                if (idxs.every((i) => toks[i][j] === toks[idxs[0]][j])) common = j + 2;
                else break;
            }
            // One cut for the whole group: each keeps at least two words and siblings read alike.
            let c = common;
            while (c > 0 && idxs.some((i) => Math.ceil((toks[i].length - c) / 2) < 2)) c -= 2;
            idxs.forEach((i) => strip.set(i, c));
        }
        ks.forEach((k, i) => {
            const full = bases[i], forms = [full];
            const add = (f) => { if (!forms.includes(f)) forms.push(f); };
            const c = strip.get(i) || 0;
            const rest = c > 0 ? toks[i].slice(c).join('') : full;
            if (rest !== full) add(rest);
            // A phrase shortens by whole words from its start; a hyphenated name to its first and last words.
            if (/\s/.test(rest)) {
                const words = rest.split(/\s+/);
                for (let w = Math.min(words.length - 1, 4); w >= 1; w -= 1) add(`${words.slice(0, w).join(' ').replace(/[:,;.]+$/, '')}…`);
            } else {
                const rt = rest.split(/([-_]+)/);
                if (rt.length >= 5) add(`${rt[0]}…${rt[rt.length - 1]}`);
                if (rt.length >= 3) { add(`…${rt[rt.length - 1]}`); add(rt[rt.length - 1]); }
            }
            out.set(k.id, { forms });
        });
    }
    return out;
}

// How many beads fit and what stays behind "+N" (the label takes three cells at the end of the last line).
function beadBox(count, perRow, maxLines) {
    perRow = Math.max(3, perRow | 0);
    const cap = perRow * maxLines;
    let shown = count, more = 0;
    if (count > cap) { shown = Math.max(0, cap - 3); more = count - shown; }
    const cells = shown + (more ? 3 : 0), lines = Math.max(1, Math.ceil(cells / perRow));
    return { shown, more, lines, perRow, w: Math.min(cells, perRow) * CELL, h: lines * CELL };
}
// A coordinator's children right of its token: up to three even lines in the token's height (8 is 4 + 4, never 7 + 1).
function budBox(count, cw) {
    const pmax = Math.floor((cw - TK - GAPB - 2) / CELL);
    if (pmax < 3) return { shown: 0, more: count, lines: 1, perRow: 3, w: 26, h: CELL, label: true };
    if (count > pmax * 3) return beadBox(count, pmax, 3);
    const lines = Math.ceil(count / pmax), per = Math.ceil(count / lines);
    return { shown: count, more: 0, lines, perRow: per, w: Math.min(count, per) * CELL, h: lines * CELL };
}
const runOf = (items, per, lines) => { const box = beadBox(items.length, per, lines); return { type: 'run', items, box, h: box.h + 2 }; };
const hOf = (entries, gap) => entries.reduce((s, e) => s + e.h, 0) + gap * Math.max(0, entries.length - 1);

// Who gets a caption first when not all can: the selected, then coordinators (the larger first), then whoever still
// works, then by order of appearance.
function rank(T, ks, must) {
    const w = (n) => (must.has(n.id) ? 4 : T.kids(n.id).length ? 3 : n.live ? 2 : 1);
    return ks.map((n, i) => ({ n, i, w: w(n), s: T.size.get(n.id) || 0 }))
        .sort((a, b) => (b.w - a.w) || (a.w === 3 ? b.s - a.s : 0) || (a.i - b.i)).map((x) => x.n);
}
// The team in order of appearance: who has a caption is a node, the rest beads in their places between them.
function readEntries(T, ks, faced, geo) {
    const out = [];
    let run = null;
    for (const n of ks) {
        if (faced.has(n.id)) {
            run = null;
            const kc = T.kids(n.id).length;
            out.push({ type: 'node', n, bud: kc ? budBox(kc, geo.cw) : null, h: LEAF });
        } else {
            if (!run) { run = { type: 'run', items: [] }; out.push(run); }
            run.items.push(n);
        }
    }
    return out.map((e) => (e.type === 'run' ? runOf(e.items, geo.per, geo.runLines) : e));
}
// The order never changes: the team is cut into K ranks in a row, about equal in height.
function split(entries, K, gap) {
    const hs = entries.map((e) => e.h + gap), total = hs.reduce((a, b) => a + b, 0), ranks = [];
    let i = 0, acc = 0;
    for (let j = 0; j < K && i < entries.length; j += 1) {
        const goal = (total * (j + 1)) / K, r = [];
        while (i < entries.length && (j === K - 1 || !r.length || acc + hs[i] / 2 <= goal)) { r.push(entries[i]); acc += hs[i]; i += 1; }
        ranks.push(r);
    }
    return ranks;
}
function fitRead(T, ks, must, geo, K) {
    const order = rank(T, ks, must), n = ks.length, lo = Math.max(1, Math.min(n, must.size));
    let best = null;
    for (let c = Math.min(n, K * P.rows); c >= lo; c -= 1) {
        const faced = new Set(order.slice(0, c).map((x) => x.id));
        const ranks = split(readEntries(T, ks, faced, geo), K, P.gapY);
        const h = Math.max(...ranks.map((r) => hOf(r, P.gapY)));
        best = { ranks, faces: c, h };
        if (h <= (c === n ? P.hb * 1.08 : P.hb)) break;
    }
    return best;
}

// Lines a name takes: it breaks at spaces and after a hyphen (never before a digit).
function breakParts(s) {
    const parts = [];
    let cur = '';
    for (let i = 0; i < s.length; i += 1) {
        cur += s[i];
        const nx = s[i + 1];
        if (nx != null && ((/\s/.test(s[i]) && !/\s/.test(nx)) || (s[i] === '-' && !/[\d\s-]/.test(nx)))) { parts.push(cur); cur = ''; }
    }
    if (cur) parts.push(cur);
    return parts;
}
function firstLine(parts, w, measure) {
    let i = 0, line = '';
    while (i < parts.length && measure((line + parts[i]).replace(/\s+$/, ''), NAME) <= w) { line += parts[i]; i += 1; }
    return { i, line };
}
export function lines2(text, w, measure) {
    const s = String(text);
    if (measure(s, NAME) <= w) return 1;
    const parts = breakParts(s), f = firstLine(parts, w, measure);
    if (!f.line) return 3;
    return measure(parts.slice(f.i).join('').replace(/\s+$/, ''), NAME) <= w ? 2 : 3;
}
// A phrase too long for two lines: whole words on the first line, as much as fits on the second with an ellipsis.
function clip1(text, w, measure) {
    const rest = String(text), cut = (k) => `${rest.slice(0, k).replace(/[\s:,;.\-–—]+$/, '')}…`;
    let k = rest.length;
    while (k > 3 && measure(cut(k), NAME) > w) k -= 1;
    return k > 3 ? cut(k) : '';
}
function clip2(text, w, measure) {
    const parts = breakParts(String(text)), f = firstLine(parts, w, measure);
    if (!f.line || f.i >= parts.length) return '';
    const tail = clip1(parts.slice(f.i).join('').replace(/\s+$/, ''), w, measure);
    return tail ? f.line + tail : '';
}
// Where a phrase would keep one word ("Council…"), the line takes as much of the full name as fits.
function fuller(forms, fit, clipped) {
    if ((fit && !(forms.length > 1 && fit === forms[forms.length - 1])) || !/\s/.test(forms[0])) return fit;
    const c = clipped(forms[0]);
    return c && (!fit || c.length > fit.length + 3) ? c : fit;
}
/** A node's caption: the fullest form of its name that fits. The model line stands only where a record names the model
 *  (or the selection asks for one, said as requested); otherwise the name takes both lines, and the token's ring says the
 *  model is unconfirmed. */
export function caption(T, n, w, measure) {
    if (n === T.root) return { name: T.rootName, sub: '', two: false };
    const forms = T.labels.get(n.id)?.forms || [n.name];
    const subs = n.subs || [];
    if (subs.length) {
        const name = fuller(forms, forms.find((f) => measure(f, NAME) <= w - 4), (f) => clip1(f, w - 4, measure));
        return { name: name || forms[forms.length - 1], sub: subs.find((f) => measure(f, SUB) <= w - 4) || subs[subs.length - 1], two: false };
    }
    const name = fuller(forms, forms.find((f) => lines2(f, w - 6, measure) <= 2), (f) => clip2(f, w - 6, measure));
    return { name: name || forms[forms.length - 1], sub: '', two: true };
}

// Siblings whose shortened names coincide: their common beginning and end go, what parts them stays ("Pair scout… B").
function tokens(s) {
    const out = [], re = /[^\s·—|:,;()/\-_]+/g;
    let m;
    while ((m = re.exec(s))) out.push({ t: m[0], s: m.index, e: m.index + m[0].length });
    return out;
}
export function apart(names, i) {
    const tk = names.map(tokens), me = tk[i], full = String(names[i]);
    const minLen = Math.min(...tk.map((t) => t.length));
    if (!me.length || !minLen) return [];
    let cp = 0;
    while (cp < minLen && tk.every((t) => t[cp].t === tk[0][cp].t)) cp += 1;
    let cs = 0;
    while (cs < minLen - cp && tk.every((t) => t[t.length - 1 - cs].t === tk[0][tk[0].length - 1 - cs].t)) cs += 1;
    const a = cp, b = me.length - cs - 1;
    if (b < a) return [];
    const cut = (x, y) => full.slice(me[x].s, me[y].e), out = [];
    if (/\s/.test(full)) {
        const own = b - a <= 1 ? cut(a, b) : `${me[a].t}…${me[b].t}`;
        for (let w = Math.min(cp, 2); w >= 1; w -= 1) out.push(`${full.slice(0, me[w - 1].e)}… ${own}`);
        out.push(cp ? own : `${own}…`);
    } else {
        if (cp && cs) out.push(cut(a - 1, me.length - 1));
        if (cs) out.push(cut(a, me.length - 1));
        if (cp) out.push(cut(a - 1, b));
        out.push(cut(a, b));
    }
    return out.filter((f, k) => f && out.indexOf(f) === k);
}
function distinct(items, fits) {
    const by = new Map();
    for (const e of items) { if (!by.has(e.name)) by.set(e.name, []); by.get(e.name).push(e); }
    const taken = new Set(by.keys());
    for (const list of by.values()) {
        const names = [...new Set(list.map((e) => e.full))];
        if (names.length < 2) continue;
        names.forEach((full, i) => {
            const mine = list.filter((e) => e.full === full);
            const forms = apart(names, i).filter((f) => !taken.has(f));
            const name = forms.find((f) => mine.every((e) => fits(e, f))) || forms[forms.length - 1];
            if (!name) return;
            taken.add(name);
            for (const e of mine) { e.name = name; e.apart = true; }
        });
    }
}
// True namesakes of one team (name and model line alike) under different executors: the line under the name says which.
function twins(items, fits) {
    const by = new Map();
    for (const e of items) {
        if (!e.sub) continue;
        const k = `${e.name}\n${e.sub}`;
        if (!by.has(k)) by.set(k, []);
        by.get(k).push(e);
    }
    for (const list of by.values()) {
        if (list.length < 2 || new Set(list.map((e) => e.n.harnessName || '')).size < 2) continue;
        for (const e of list) {
            const fam = e.n.harnessName || '', both = fam ? `${fam} · ${e.sub}` : e.sub;
            e.sub = fits(e, both) ? both : fam || e.sub;
            e.twin = true;
        }
    }
}
// Members whose cut model lines read alike ("deepseek…") but name different models: each takes its first form that fits
// and that no other of them could read, so variants of one family never read alike on one team.
function models(items, fits) {
    const id = (e) => (e.n.subs || []).find((f) => !f.includes(' · ')) || '';
    const by = new Map();
    for (const e of items) {
        if (!e.sub) continue;
        if (!by.has(e.sub)) by.set(e.sub, []);
        by.get(e.sub).push(e);
    }
    for (const [sub, list] of by) {
        if (new Set(list.map(id)).size < 2) continue;
        for (const e of list) {
            const others = list.filter((o) => id(o) !== id(e));
            const own = (e.n.subs || []).find((f) => f !== sub && fits(e, f) && !others.some((o) => (o.n.subs || []).includes(f)));
            if (own) e.sub = own;
        }
    }
}
/** The read team's captions at their widths, from the members' current facts: each its own caption, then siblings whose
 *  short names coincide take the fragment that parts them, model lines cut alike part, and true namesakes under different
 *  executors say which. The map runs it at every change of facts (task_map.js live), so a namesake's line follows its
 *  record. */
export function captionTeam(T, team, measure) {
    for (const e of team) {
        const c = caption(T, e.n, e.w, measure);
        Object.assign(e, { name: c.name, sub: c.sub, two: c.two, full: e.n.name, apart: false, twin: false });
    }
    distinct(team, (e, f) => (e.two ? lines2(f, e.w - 6, measure) <= 2 : measure(f, NAME) <= e.w - 6));
    models(team, (e, s) => measure(s, SUB) <= e.w - 4);
    twins(team, (e, s) => measure(s, SUB) <= e.w - 4);
}

/** Where everything stands for the selected member `selId` at `width` (measure(text, weight) is the 12px text's width). */
export function layoutMap(T, selId, { width, measure }) {
    const W = Math.max(200, Math.floor(width));
    const found0 = T.by.get(selId);
    const sel = found0 && T.size.has(found0.id) ? found0 : T.root;
    const F = T.kids(sel.id).length ? sel : (T.up(sel) || sel);   // whose team is read
    const chain = T.path(F), fk = T.kids(F.id);
    const R = fk.length ? chain.length : 0, C = Math.max(0, R - 1);   // R team columns; 0: a work without helpers
    const L = P.lane, gapY = P.gapY;

    // 1. Width. A read team folds into ranks only when one column cannot hold it; earlier generations keep their caption,
    //    and when tight they become one token each, the earliest first. A selected coordinator keeps its name and model:
    //    its column is the last to shrink, after the read team's ranks. Where even their tokens do not fit, the earliest
    //    wait behind one "…" (the selected coordinator's caption giving way last), so the map never passes its width.
    const keep = sel === F && C > 0 ? 1 : 0, slimMax = C - keep;
    const fixed0 = ROOTW + C * (L + CTX0);
    const Kcap = Math.max(2, Math.floor((W - fixed0) / (L + CWPREF)));
    const Kwant = R ? Math.max(1, Math.min(P.ranks, Kcap, Math.ceil(fk.length / P.rows))) : 0;
    let K = Kwant, slim = 0, fold = 0, sw = TK, sg = 12, found = !R;
    const foldW = () => (fold ? FOLDL + FOLDW : 0);
    const total = (k, s) => ROOTW + foldW() + (s - fold) * (sg + sw) + (C - s) * (L + CTX0) + (R ? L + k * CW0 + (k - 1) * L : 0);
    for (let k = Kwant; k >= 1 && !found; k -= 1) {
        for (let s = 0; s <= slimMax && !found; s += 1) if (total(k, s) <= W) { K = k; slim = s; found = true; }
    }
    if (!found) {
        K = 1;
        const fits = (kp, f) => (f ? FOLDL + FOLDW : 0) + (C - kp - f) * PMIN <= W - ROOTW - kp * (L + CTX0) - L - CWMIN;
        const foldFor = (kp) => { let f = 0; while (f < C - 1 && !fits(kp, f)) f += 1; return f; };
        let kept = keep;
        fold = foldFor(kept);
        if (kept && !fits(kept, fold)) { kept = 0; fold = foldFor(0); }
        slim = C - kept;
        if (slim > fold) {
            const pitch = Math.max(PMIN, Math.floor((W - ROOTW - foldW() - kept * (L + CTX0) - L - CW0) / (slim - fold)));
            sw = Math.max(12, Math.min(TK, pitch - 6)); sg = Math.max(4, pitch - sw);
        }
    }
    const CW = R ? Math.max(CWMIN, Math.min(P.cwMax, CW0 + Math.floor((W - total(K, slim)) / K))) : 0;
    let spare = Math.max(0, W - total(K, slim) - K * (CW - CW0));
    const colX = [0], colW = [ROOTW], busX = [0], mode = ['root'], ctxW = [];
    for (let g = R - 1; g > slim; g -= 1) { const add = Math.min(CTXMAX - CTX0, spare); ctxW[g] = CTX0 + add; spare -= add; }
    const foldX = ROOTW + FOLDL;
    let cur = ROOTW + foldW();
    for (let g = 1; g < R; g += 1) {
        if (g <= fold) { mode[g] = 'fold'; continue; }
        const m = g <= slim ? 'slim' : 'ctx', lane = m === 'slim' ? sg : L;
        mode[g] = m; busX[g] = cur + lane / 2; colX[g] = cur + lane; colW[g] = m === 'slim' ? sw : ctxW[g]; cur = colX[g] + colW[g];
    }
    const rx = [], rbus = [];
    for (let j = 0; j < K; j += 1) { rbus[j] = cur + L / 2; rx[j] = cur + L; cur = rx[j] + CW; }
    if (R) { mode[R] = 'read'; busX[R] = rbus[0]; colX[R] = rx[0]; colW[R] = cur - rx[0]; }

    // 2. Teams: who stands captioned, who as a bead.
    const cols = [];
    for (let g = fold + 1; g <= R; g += 1) {
        const p = chain[g - 1], ks = T.kids(p.id), next = chain[g] || null, m = mode[g];
        if (g < R) {
            const w = colW[g], tight = m === 'slim' && sw + sg < 3 * CELL + 5;
            const per = m === 'slim' ? 3 : Math.max(3, Math.min(6, Math.floor(w / CELL))), lines = m === 'slim' ? 4 : 3;
            const node = { type: 'node', n: next, bud: null, h: m === 'slim' ? sw : LEAF };
            let entries;
            if (tight) {                                                // tightest: a number under the token
                const rest = ks.length - 1;
                entries = rest ? [node, { type: 'count', count: rest, h: 13 }] : [node];
            } else {                                                    // siblings before the path's node above the trunk, after it below
                const i = ks.indexOf(next);
                entries = [];
                if (i > 0) entries.push(runOf(ks.slice(0, i), per, lines));
                entries.push(node);
                if (i < ks.length - 1) entries.push(Object.assign(runOf(ks.slice(i + 1), per, lines), { tail: true }));
            }
            cols.push({ g, p, m, all: ks.length, faces: 1, gap: m === 'slim' ? 3 : gapY, ranks: [{ x: colX[g], w, bus: busX[g], entries }] });
        } else {
            const must = new Set();
            if (sel !== F) must.add(sel.id);
            const per = Math.max(3, Math.min(8, Math.floor(CW / CELL)));
            const fit = fitRead(T, ks, must, { per, runLines: 2, cw: CW }, K);
            const last = fit.ranks[fit.ranks.length - 1], end = last[last.length - 1];
            if (end.type === 'run') end.tail = true;                    // the order's end: the next arrival stands here
            cols.push({ g, p, m, all: ks.length, faces: fit.faces, gap: gapY, ranks: fit.ranks.map((entries, j) => ({ x: rx[j], w: CW, bus: rbus[j], entries })) });
        }
    }
    for (const c of cols) for (const r of c.ranks) r.h = hOf(r.entries, c.gap);

    // 3. Places.
    const els = [], links = [], tok = new Map(), pos = new Map(), spots = new Map(), tails = new Map(), shown = new Set(), busOf = new Map();
    const put = (e) => { els.push(e); return e; };
    const nodeEl = (n, kind, x, y, w, g, bud) => {
        const k = `n:${n.id}`, r = (kind === 'mark' ? w : TK) / 2, shift = bud ? (GAPB + bud.w) / 2 : 0;   // a token and its cluster centre together
        const cap = kind === 'mark' ? { name: '', sub: '', two: false } : caption(T, n, w, measure);
        put({ k, kind, id: n.id, n, x, y, w, h: kind === 'leaf' ? LEAF : kind === 'root' ? ROOTH : w, g, name: cap.name, sub: cap.sub, two: cap.two, bud: bud ? GAPB + bud.w : 0 });
        tok.set(k, { ax: w / 2 - shift, ay: r, r, out: 2 * r + 2 });
        pos.set(n.id, { x: x + w / 2 - shift, y: y + r });
        shown.add(n.id);
        return k;
    };
    // One group's beads. role: 'bud' a coordinator's children at its token, 'run' siblings on their team's stem; xmax is
    // the right edge the group never passes; tail says the group ends its team's order.
    function beads(items, box, x0, y0, owner, role, xmax, tail) {
        let firstK = null;
        const cell = (i) => ({ x: x0 + (i % box.perRow) * CELL, y: y0 + Math.floor(i / box.perRow) * CELL });
        for (let i = 0; i < box.shown; i += 1) {
            const n = items[i], c = cell(i), k = `b:${n.id}`;
            put({ k, kind: 'bead', id: n.id, n, x: c.x + 1.5, y: c.y + 1.5, w: BEAD, h: BEAD, owner: owner.id, role });
            tok.set(k, { ax: BEAD / 2, ay: BEAD / 2, r: BEAD / 2, out: BEAD + 2 });
            pos.set(n.id, { x: c.x + CELL / 2, y: c.y + CELL / 2 });
            shown.add(n.id);
            if (!firstK) firstK = k;
        }
        const tag = `${owner.id}:${items[0].id}`, pad = role === 'bud' ? 3 : 5;
        if (box.more) {
            const c = box.label ? { x: x0, y: y0 } : cell(box.shown);
            put({ k: `m:${tag}`, kind: 'more', id: owner.id, owner: owner.id, x: c.x, y: c.y, w: box.label ? box.w : 3 * CELL, h: CELL, count: box.more, next: items[box.shown]?.id || '', role });
            if (role === 'bud' || tail) tails.set(owner.id, `m:${tag}`);     // a background arrival adds to this number
        }
        if (box.shown) put({ k: `h:${tag}`, kind: 'hit', id: owner.id, owner: owner.id, x: x0 - pad, y: y0 - pad, w: box.w + 2 * pad, h: box.h + 2 * pad, ids: items.slice(0, box.shown).map((n) => n.id), role });
        if (!box.more && (role === 'bud' || tail)) {                       // the last line's free cells: an arrival stands here, moving no one
            const row = box.lines - 1, used = box.shown - row * box.perRow, free = spots.get(owner.id) || [];
            const limit = box.lines === 1 ? Math.floor((xmax - x0) / CELL) : box.perRow;
            for (let c = used; c < limit && free.length < 6; c += 1) free.push({ x: x0 + c * CELL, y: y0 + row * CELL });
            spots.set(owner.id, free);
        }
        return firstK || (box.more ? `m:${tag}` : null);
    }

    // The path's nodes stand on the trunk. An earlier generation's column holds it by its path node; a read rank lets
    // the trunk pass in the gap between neighbours, about a third of its members above.
    let trunkY = TK / 2, down = ROOTH - TK / 2;
    const TG = P.trunk;
    for (const c of cols) {
        for (const r of c.ranks) {
            const es = r.entries, g = c.gap, m = es.length;
            const yOf = (i) => hOf(es.slice(0, i), g) + (i ? g : 0);
            const cOf = (i) => yOf(i) + (es[i].type === 'node' ? (c.m === 'slim' ? sw : TK) / 2 : 1 + CELL / 2);
            r.cut = 0; r.total = r.h;
            if (c.m !== 'read') r.above = cOf(es.findIndex((e) => e.type === 'node'));
            else if (m === 1 && c.ranks.length === 1 && es[0].type === 'node') r.above = cOf(0);   // the only child is the next generation
            else {
                const s = m < 2 ? 0 : Math.max(1, Math.min(m - 1, Math.round(m / 3)));
                if (!s) r.above = -(g + TG) / 2;                                // alone in its rank: it hangs under the trunk
                else { r.above = yOf(s) + (TG - g) / 2; r.cut = s; r.total = r.h + TG; }
            }
            trunkY = Math.max(trunkY, r.above); down = Math.max(down, r.total - r.above);
        }
    }
    trunkY = Math.ceil(trunkY);
    let H = trunkY + Math.ceil(down);
    const rootTop = trunkY - TK / 2;
    let pk = nodeEl(T.root, 'root', 0, rootTop, ROOTW, 0, null), pcy = rootTop + TK / 2, readBus = 0, lastRead = null, readFrom = null;
    const folded = chain.slice(1, fold + 1).map((n) => n.id), foldK = fold ? `f:${chain[fold].id}` : '';
    if (fold) {                                                         // the earliest generations, behind one "…" on the trunk
        put({ k: foldK, kind: 'fold', id: chain[fold].id, ids: folded, count: fold, x: foldX, y: Math.round(pcy - FOLDH / 2), w: FOLDW, h: FOLDH });
        tok.set(foldK, { ax: FOLDW / 2, ay: FOLDH / 2, r: FOLDW / 2, out: FOLDW + 2 });
        for (const id of folded) pos.set(id, { x: foldX + FOLDW / 2, y: pcy });
        links.push({ k: `l:${chain[fold].id}`, a: pk, b: foldK, kind: 'node', g: fold, bx: foldX - FOLDL / 2 });
        pk = foldK;
    }
    for (const c of cols) {
        const from = pk, half = (c.m === 'slim' ? sw : TK) / 2;
        let nextK = null, nextCy = 0;
        for (const r of c.ranks) {
            const top = Math.round(pcy - r.above);
            let y = top;
            r.entries.forEach((e, i) => {
                if (r.cut && i === r.cut) y += TG;
                if (e.type === 'node') {
                    const k = nodeEl(e.n, c.m === 'slim' ? 'mark' : 'leaf', r.x, y, r.w, c.g, e.bud);
                    links.push({ k: `l:${e.n.id}`, a: from, b: k, kind: 'node', g: c.g, bx: r.bus });
                    busOf.set(e.n.id, r.bus);
                    if (e.bud) {                                            // the cluster stands right of the token, on its own stem
                        const at = pos.get(e.n.id), bx0 = Math.round(at.x + TK / 2 + GAPB), by0 = Math.round(y + TK / 2 - e.bud.h / 2);
                        const ck = beads(T.kids(e.n.id), e.bud, bx0, by0, e.n, 'bud', r.x + r.w, true);
                        // The stem's end at rest, measured from the cluster's first bead: in flight it follows the beads.
                        const first = ck && tok.has(ck) ? { x: bx0 + CELL / 2, y: by0 + CELL / 2 } : null;
                        const ex = at.x + TK / 2 + 2 + (GAPB - 3), ey = at.y;
                        links.push({ k: `s:${e.n.id}`, a: k, kind: 'stem', len: GAPB - 3, c: ck, ...(first ? { dx: ex - first.x, dy: ey - first.y } : {}) });
                    }
                    if (chain[c.g] === e.n) { nextK = k; nextCy = y + half; }
                } else if (e.type === 'count') {
                    put({ k: `m:${c.p.id}:rest`, kind: 'more', id: c.p.id, owner: c.p.id, x: r.x - sg / 2 + 1, y, w: r.w + sg - 2, h: 13, count: e.count, mid: true, next: '', role: 'run' });
                    tails.set(c.p.id, `m:${c.p.id}:rest`);
                } else {                                                    // siblings without a caption: beads on their team's stem
                    const first = beads(e.items, e.box, r.x, y + 1, c.p, 'run', r.x + Math.max(r.w, e.box.w), Boolean(e.tail));
                    if (first && first[0] === 'b') links.push({ k: `r:${e.items[0].id}`, a: from, b: first, kind: 'run', g: c.g, bx: r.bus });
                }
                y += e.h + c.gap;
            });
            r.top = top; r.bottom = y - c.gap;
            H = Math.max(H, r.bottom);
        }
        const last = c.ranks[c.ranks.length - 1];
        if (c.m === 'read') { readBus = c.ranks[0].bus; lastRead = last; readFrom = { a: from, g: c.g }; }
        if (nextK) { pk = nextK; pcy = nextCy; }
    }
    // Under the read team's last rank, when the map is taller, a line waits for arrivals at the order's end. Under a
    // captioned member it starts a rank of its own whose first bead takes its own link to the team's stem.
    if (lastRead && !tails.has(F.id) && lastRead.bottom + 3 + CELL <= H) {
        const free = spots.get(F.id) || [], n = Math.min(6, Math.floor(lastRead.w / CELL));
        const end = lastRead.entries[lastRead.entries.length - 1], own = Boolean(end) && end.type === 'node' && Boolean(readFrom);
        for (let c = 0; c < n && free.length < 6; c += 1) {
            free.push({ x: lastRead.x + c * CELL, y: lastRead.bottom + 3, link: own && !c ? { a: readFrom.a, g: readFrom.g, bx: lastRead.bus } : null });
        }
        spots.set(F.id, free);
    }
    // A press field reaches past its beads but never past the map.
    for (const e of els) {
        if (e.kind !== 'hit') continue;
        const x1 = Math.max(0, e.x), y1 = Math.max(0, e.y), x2 = Math.min(W, e.x + e.w), y2 = Math.min(H, e.y + e.h);
        e.x = x1; e.y = y1; e.w = Math.max(0, x2 - x1); e.h = Math.max(0, y2 - y1);
    }
    const team = els.filter((e) => e.kind === 'leaf' && e.g === R);
    for (const e of team) e.team = true;
    captionTeam(T, team, measure);

    const box = new Map(els.map((e) => [e.k, e])), linkBy = new Map(links.map((l) => [l.k, l]));
    const selK = `n:${sel.id}`;
    // The thread to the reading needs no corridor: a selected coordinator's runs along its own link and down its team's
    // stem; a leaf's down the stem it hangs on.
    let thread = null;
    if (sel !== T.root && box.has(selK)) {
        thread = sel === F ? { k: selK, x: readBus, from: 'side' } : { k: selK, p: `n:${F.id}`, x: busOf.get(sel.id), from: 'bus' };
    }
    // The lit path passes the "…" once, for all it holds.
    const inFold = new Set(folded);
    return {
        w: W, h: H, els, box, links, linkBy, tok, pos, spots, tails, shown, F: F.id, sel: sel.id, fold: fold ? { k: foldK, ids: folded } : null,
        pathKeys: T.path(sel).map((n) => (!inFold.has(n.id) ? `n:${n.id}` : n === chain[fold] ? foldK : '')).filter(Boolean),
        thread, known: new Set(T.nodes.map((n) => n.id)),
    };
}

const f1 = (v) => v.toFixed(1);
/** A link's geometry, one function at rest and in every frame of a motion (`at(key)` is where a token's centre is now):
 *  from the parent token's right edge along its level to the rank's stem, along the stem to the child's level and in. */
export function wirePath(l, at) {
    const A = at(l.a);
    const ax = A.x + A.r + 2, ay = A.y;
    if (l.kind === 'stem') {
        // A coordinator's stem ends where its cluster's first bead is now, so it never stays behind a cluster in flight.
        const B = l.dx != null && l.c ? at(l.c) : null;
        const ex = B ? B.x + l.dx : ax + l.len, ey = B ? B.y + l.dy : ay;
        return ex - ax >= 1 ? `M${f1(ax)},${f1(ay)}L${f1(ex)},${f1(ey)}` : '';
    }
    const B = at(l.b), ex = B.x - B.r - (l.kind === 'run' ? 3 : 2), by = B.y, dy = by - ay;
    if (ex - ax < 2 || Math.abs(dy) < 1.5) return `M${f1(ax)},${f1(ay)}L${f1(ex)},${f1(by)}`;
    const bx = Math.min(Math.max(l.bx, ax + 1), ex - 1), s = dy > 0 ? 1 : -1, ady = Math.abs(dy);
    const rc = Math.max(0, Math.min(P.rc, ady / 2, bx - ax)), rt = Math.max(0, Math.min(P.rt, ady - rc, ex - bx));
    return `M${f1(ax)},${f1(ay)}L${f1(bx - rc)},${f1(ay)}Q${f1(bx)},${f1(ay)} ${f1(bx)},${f1(ay + s * rc)}L${f1(bx)},${f1(by - s * rt)}Q${f1(bx)},${f1(by)} ${f1(bx + rt)},${f1(by)}L${f1(ex)},${f1(by)}`;
}
/** The lit path from the root to the selected member as one continuous line (a token's disc covers the part across it). */
export function tracePath(G, at) {
    let d = '';
    for (let i = 1; i < G.pathKeys.length; i += 1) {
        const l = G.linkBy.get(`l:${G.pathKeys[i].slice(2)}`);
        if (!l) break;
        const seg = wirePath(l, at);
        d += d ? `L${seg.slice(1)}` : seg;
    }
    return d;
}
/** The thread from the selected member down to its reading. `h` is the map's height in this frame; until the token stands
 *  left of its stem there is none, so it never runs back through the token. */
export function threadPath(G, at, h) {
    const th = G.thread;
    if (!th) return '';
    const A = at(th.k), x = th.x, y1 = (h == null ? G.h : h) + 10;
    if (th.from === 'bus') {
        const Q = at(th.p), ax = Q.x + Q.r + 2, ay = Q.y;
        if (x - ax < 1 || y1 - ay < 2) return '';
        if (A.y - ay > 1.5) {                                          // a leaf below its parent: the thread goes on down its stem
            const ex = A.x - A.r - 2, ady = A.y - ay;
            const rc = Math.max(0, Math.min(P.rc, ady / 2, x - ax)), rt = Math.max(0, Math.min(P.rt, ady - rc, ex - x));
            if (y1 - (A.y - rt) < 2) return '';
            return `M${f1(x)},${f1(A.y - rt)}L${f1(x)},${f1(y1)}`;
        }
        const r = Math.max(0, Math.min(P.rc, x - ax, y1 - ay));       // level with its parent or above the trunk: it leaves the trunk downwards
        return `M${f1(x - r)},${f1(ay)}Q${f1(x)},${f1(ay)} ${f1(x)},${f1(ay + r)}L${f1(x)},${f1(y1)}`;
    }
    const ax = A.x + A.r + 2;
    if (x - ax < 1 || y1 - A.y < 2) return '';
    const r = Math.max(0, Math.min(P.rc, x - ax, y1 - A.y));
    return `M${f1(ax)},${f1(A.y)}L${f1(x - r)},${f1(A.y)}Q${f1(x)},${f1(A.y)} ${f1(x)},${f1(A.y + r)}L${f1(x)},${f1(y1)}`;
}
