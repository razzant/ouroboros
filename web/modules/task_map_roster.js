/**
 * A team's list (docs/DESIGN.md §5 "The subagent map"): the page the Team door and the fork's centre open in their
 * root's card at its full width, in place of the fork. It names every member of the team it is opened for, or with All
 * every helper under the root, each with its way down from the root's own team; above a handful it finds by name, model
 * or id, and its Last jumps to the end, Top back, as the list's own scroll stands. The map (task_map.js) owns the view, the way back and what a pick
 * reads; this page owns its rows, its field and its list's own scroll, never the feed's.
 *
 * Rows are kept by member (kept_rows.js), so the keyboard stays on its row through a repaint, and the member read at the
 * list's top edge keeps its place there as rows come, go or grow above it; one row is the list's tab stop and the
 * arrows, Home and End walk the rows (they only move the focus); Enter in the field picks the first match; Escape clears
 * the field first, then goes back (the map's own key). A key that ends an input method's composition is the field's.
 */
import { rosterOf } from './task_map_layout.js';
import { patchRows } from './kept_rows.js';
import { memberLine, metaHtml, teamCounts, tokenHtml } from './task_map_facts.js';
import { statusMarkHtml } from './status_mark.js';
import { SHELL_ICONS, doorSignHtml, fluentIcon } from './page_icons.js';
import { renderBackControl } from './page_header.js';
import { isCoarsePointer } from './layout.js';
import { reducedMotion } from './motion.js';
import { measure } from './layout_batch.js';
import { bindScrollFade, measureEdges, restoreFocusWithoutReveal, revealPastFade } from './scroll_fade.js';
import { fmt, tr } from './i18n.js';
import { escapeHtmlText } from './utils.js';

const FIND_FROM = 5;   // a list this long has its field (and its Last)
const BRANCH = fluentIcon('branch-fork', 14);
const say = (el, attr, text) => { if (el.getAttribute(attr) !== text) el.setAttribute(attr, text); };
const setHidden = (el, hidden) => { if (el.hidden !== hidden) el.hidden = hidden; };

/** `act(kind, value, el)`: the reader's move the map answers — 'pick' a member id, 'back', 'all' — and the control it left
 *  from, where the way back returns the keyboard; `reveal(row)` brings a row the keyboard walked to up into the feed's view. */
export function createRoster({ act, reveal = () => {} }) {
    const el = document.createElement('div');
    el.className = 'task-map-roster';
    el.hidden = true;
    el.innerHTML = renderBackControl({ attrs: 'data-back data-kind="back"' })
        + '<strong class="task-map-owner"></strong><button type="button" class="btn btn-ghost btn-sm task-map-jump" data-last data-kind="jump" hidden></button>'
        + '<div class="task-map-tally"><span class="task-map-total"></span><span class="task-map-states"></span>'
        + '<button type="button" class="btn btn-default btn-sm task-map-all" data-all data-kind="all" hidden></button></div>'
        + `<label class="ui-search task-map-find" hidden>${SHELL_ICONS.search}`
        + '<input type="search" autocomplete="off" spellcheck="false" enterkeyhint="go"></label>'
        + '<div class="task-map-list scroll-fade-y" role="group"></div><p class="ui-empty task-map-none" role="status" hidden></p>';
    const q = (s) => el.querySelector(s);
    const P = { back: q('[data-back]'), owner: q('.task-map-owner'), jump: q('[data-last]'), total: q('.task-map-total'),
        states: q('.task-map-states'), all: q('[data-all]'), find: q('.task-map-find'), input: q('.task-map-find > input'),
        list: q('.task-map-list'), none: q('.task-map-none') };
    const rows = new Map();
    // What it shows; whether its list stands at its end; where its reader reads (`place`: the list's scroll and, once
    // scrolled, the member at its top edge and how far below that edge it starts), which `due` gives back at the next
    // settle whatever the scroll stands at (an opening, a way back).
    let S = null, end = false, place = null, due = false, stop = null;
    const unfade = bindScrollFade(P.list);   // its edges fade where more rows wait (ui.css .scroll-fade-y)
    // Last or Top says where the list's own scroll stands, however it got there (a finger, a wheel, the jump, a way back).
    const scrollMax = () => Math.max(0, P.list.scrollHeight - P.list.clientHeight);
    const atEnd = (edge) => edge.scrolls && !edge.end;
    const said = (now) => { if (now !== end) { end = now; words(); } };
    const jumpVisible = (edge) => setHidden(P.jump, !edge.scrolls || P.find.hidden);
    function syncJump(edge = measureEdges(P.list)) {
        jumpVisible(edge);
        said(atEnd(edge));
    }
    function tabTo(row) {
        if (stop === row) return;
        if (stop) stop.tabIndex = -1;
        stop = row;
        if (stop) stop.tabIndex = 0;
    }
    const onFocus = (e) => { if (e.target.parentElement === P.list) tabTo(e.target); };
    P.list.addEventListener('focusin', onFocus);
    // The member at the list's top edge (its rows stand in one column, so halving finds it in a few reads).
    function placeNow(px = P.list.scrollTop) {
        const kids = P.list.children;
        if (px <= 0 || !kids.length) return { px: Math.max(0, px) };
        const edge = P.list.getBoundingClientRect().top + px - P.list.scrollTop;
        let lo = 0, hi = kids.length - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; if (kids[mid].getBoundingClientRect().bottom > edge) hi = mid; else lo = mid + 1; }
        return { px, id: kids[lo].dataset.member, off: kids[lo].getBoundingClientRect().top - edge };
    }
    // A keyboard pick from a row in view returns to that row. A keyboard the reader scrolled away from does not
    // become the scroll anchor: keep the passage and restore its focus independently.
    function bookmark(from) {
        if (from === document.activeElement && from?.parentElement === P.list && from.matches?.(':focus-visible')) {
            const box = P.list.getBoundingClientRect(), row = from.getBoundingClientRect();
            if (row.bottom > box.top && row.top < box.bottom) {
                return { px: P.list.scrollTop, id: from.dataset.member, off: row.top - box.top };
            }
        }
        return placeNow();
    }
    // The scroll that keeps the reader's member where it stood (read once a paint is laid out): its row moved by what
    // came, went or grew above it; the scroll kept where that member is gone; none where the reader moved meanwhile. A
    // scroll the browser cut to the end of a list grown shorter than it (rows gone above) is no move of the reader's.
    function aim(st, max) {
        if (!place) return null;
        const cut = place.px > max + 1 && Math.abs(st - max) < 1;
        if (!due && !cut && Math.abs(st - place.px) >= 1) { place = placeNow(); return null; }
        const row = place.id ? rows.get(place.id) : null;
        if (!row || row.parentElement !== P.list) {
            const to = Math.min(place.px, max);
            if (place.id) place = placeNow(to);   // Re-anchor even if this paint does not scroll.
            return to;
        }
        return Math.max(0, Math.min(max, st + row.getBoundingClientRect().top - P.list.getBoundingClientRect().top - place.off));
    }
    const onScroll = () => {
        if (!S || el.hidden) return;
        const st = P.list.scrollTop;
        // settle() records the actual offset, including rounding. Keep its anchor until the reader moves the list.
        if (!due && st !== place?.px) place = placeNow(st);
        syncJump();
    };
    P.list.addEventListener('scroll', onScroll, { passive: true });
    // Its height follows the window (style.css): a quiet list that comes to overflow, or stops, says Last or Top as it does.
    const sized = globalThis.ResizeObserver ? new ResizeObserver(() => {
        if (S && !el.hidden) syncJump();
    }) : null;
    sized?.observe(P.list);

    // ---- painting ---------------------------------------------------------------------------------------------------
    function words() {
        say(P.back, 'aria-label', tr('task.map.back', 'Back')); say(P.back, 'title', tr('task.map.back', 'Back'));
        say(P.input, 'aria-label', tr('task.map.find', 'Find a subagent'));
        say(P.input, 'placeholder', tr('task.map.find_hint', 'Search name, model or ID'));
        say(P.list, 'aria-label', tr('task.map.members', 'Team members'));
        const none = tr('task.map.none', 'No matching subagents');
        if (P.none.textContent !== none) P.none.textContent = none;
        const jump = `<span>${escapeHtmlText(end ? tr('task.map.top', 'Top') : tr('task.map.last', 'Last'))}</span>${end ? SHELL_ICONS.orderUp : SHELL_ICONS.orderDown}`;
        if (P.jump.dataset.sig !== jump) { P.jump.innerHTML = jump; P.jump.dataset.sig = jump; }
    }
    // Its way down, nearest lead last (the farther ones give way first on a short line), its name, its line.
    function rowHtml(r, line) {
        const end = r.kids ? `<span class="task-map-kids">${BRANCH}<span>${r.kids}</span></span>` : doorSignHtml();
        const from = r.path.length ? `<span class="task-map-from">${r.path.map((p) => `<span><span>${escapeHtmlText(p.name)}</span></span>`).join('')}</span>` : '';
        return `${tokenHtml(r.n)}<span class="task-map-words">${from}`
            + `<span class="task-map-name">${escapeHtmlText(r.n.name)}</span>${metaHtml(line)}</span>${end}`;
    }
    function fill(live = false) {
        const { T, owner, whole, sel } = S;
        const { members, rows: found } = rosterOf(T, owner, { whole, query: P.input.value });
        const lead = T.by.get(owner), root = whole || !lead || lead === T.root;
        const a = document.activeElement, lostAll = live && root && a === P.all;
        // The root's own team is named by its card right above; a lead's team, or an earlier episode's, by its owner.
        const name = root ? (S.bare ? '' : T.root.title || T.root.name) : lead.name;
        if (P.owner.textContent !== name) P.owner.textContent = name;
        setHidden(P.owner, !name);
        const n = T.count(whole ? T.root.id : owner, whole), total = fmt(n === 1 ? '{n} subagent' : '{n} subagents', { n });
        if (P.total.textContent !== total) P.total.textContent = total;
        const states = teamCounts(members).map((c) => `<span class="task-map-state">${statusMarkHtml('', c.view)}<span>${escapeHtmlText(c.words)}</span></span>`).join('');
        if (P.states.dataset.sig !== states) { P.states.innerHTML = states; P.states.dataset.sig = states; }
        setHidden(P.all, root);
        if (!root) { const all = fmt('All {n}', { n: T.count(T.root.id, true) }); if (P.all.textContent !== all) P.all.textContent = all; }
        // Its field stays while it holds words or the keyboard, so no query it hides filters the list (on Back too).
        setHidden(P.find, members.length < FIND_FROM && !P.input.value && !P.find.contains(document.activeElement));
        // A background handoff keeps the reading place. Use the nearest surviving row before removal, or the first
        // new match once mounted. Only an empty result sends the keyboard to Find or Back.
        const items = found.map((r) => ({ id: r.n.id, r })), ids = new Set(items.map((i) => i.id));
        // A wholly different result has no place to keep. Its first row must be visible when it gets the keyboard.
        if (live && rows.size && ![...rows.keys()].some((id) => ids.has(id))) {
            place = { px: 0 }; due = true;
        }
        const lost = a?.parentElement === P.list && !ids.has(a.dataset.member);
        let next = null;
        if (lost) {
            const near = (step) => { let b = a[step]; while (b && !ids.has(b.dataset.member)) b = b[step]; return b; };
            next = near('nextElementSibling') || near('previousElementSibling');
            restoreFocusWithoutReveal(next);
        }
        patchRows(P.list, items, { key: (i) => i.id, make: made, write: (b, { r }) => paint(b, r, T, sel) });
        rows.clear();
        for (const b of P.list.children) rows.set(b.dataset.member, b);
        if (lostAll || (lost && !next)) restoreFocusWithoutReveal(P.list.firstElementChild || (P.find.hidden ? P.back : P.input));
        // Keep a surviving Tab stop even while the keyboard is in Find or elsewhere.
        const on = document.activeElement;
        tabTo((on?.parentElement === P.list ? on : null) || (stop?.parentElement === P.list ? stop : null)
            || rows.get(sel) || P.list.firstElementChild || null);
        setHidden(P.none, found.length > 0);
    }
    function made({ id }) {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'task-map-member'; b.dataset.member = id; b.dataset.kind = 'member'; b.tabIndex = -1;
        return b;
    }
    // Its state, executor and model; how many it leads stands at its end (the count is said in its name).
    function paint(b, r, T, sel) {
        say(b, 'aria-pressed', String(r.n.id === sel));
        const line = [r.n.word, r.n.harnessWords, r.n.modelWords].filter(Boolean), way = r.path.map((p) => p.name).join(' › ');
        const sig = [r.n.sig, r.n.name, way, r.kids, line.join(' · ')].join('|');
        if (b.dataset.sig === sig) return false;
        b.innerHTML = rowHtml(r, line);
        b.dataset.sig = sig;
        const heard = memberLine(r.n, T), where = way ? fmt('under {name}', { name: way }) : '';
        say(b, 'aria-label', [r.n.name, heard, where].filter(Boolean).join(' — '));
        return true;
    }

    /** Opens it for `owner`'s team (all with `whole`), `sel` pressed, its field and list where the reader left them
     *  (`at`: the place `state` gave, or a scroll); `bare` where the root's card above it names the root. */
    function show(T, { owner, whole = false, sel = '', query = '', at = 0, bare = false } = {}) {
        const same = S && S.owner === owner && S.whole === whole;
        S = { T, owner, whole, sel, bare };
        if (!same) { for (const b of rows.values()) b.remove(); rows.clear(); }
        if (P.input.value !== query) P.input.value = query;
        place = at && typeof at === 'object' ? { ...at } : { px: Number(at) || 0 };
        due = true;
        words(); fill();
        el.hidden = false;
    }
    /** Repaint at the reader's place, including when a lead's now-empty team gives way to the whole tree. */
    function update(T, { owner, whole, sel, bare }) {
        if (!S || el.hidden) return;
        Object.assign(S, { T, owner, whole, sel, bare });
        words(); fill(true);
    }
    function hide() { if (!el.hidden) el.hidden = true; }
    /** After a paint, in the measure's apply (`lie` its extent): the list's own scroll where its reader reads, Last where
     *  the list overflows, Top where that scroll stands at its end. */
    function settle(lie) {
        if (el.hidden || !lie) return;
        const { st, edge, to } = lie, kept = place, restoring = due;
        // The map resolves its landing in this round. The jump must already be focusable; its word can wait for readback.
        jumpVisible(edge);
        due = false;
        if (to != null && kept) {
            if (st !== to && (restoring || Math.abs(st - to) >= 1)) {
                P.list.scrollTop = to;
                // A bounded or rounded offset can differ from the request. Name the end the reader actually reached.
                measure(() => ({ actual: P.list.scrollTop, edge: measureEdges(P.list) }), ({ actual, edge }) => {
                    if (el.hidden || place !== kept) return;
                    kept.px = actual;
                    syncJump(edge);
                });
                return;
            }
            kept.px = st;
        }
        said(atEnd(edge));
    }

    // ---- the reader's moves ------------------------------------------------------------------------------------------
    const items = () => [...P.list.children];
    function walk(to) {
        if (!to) return;
        tabTo(to);
        revealPastFade(P.list, to);
        try { to.focus({ preventScroll: true }); } catch { /* focus is a courtesy */ }
        reveal(to);
    }
    el.addEventListener('click', (e) => {
        const t = e.target;
        if (t.closest?.('[data-back]')) { act('back', '', t.closest('[data-back]')); return; }
        if (t.closest?.('[data-all]')) { act('all', '', t.closest('[data-all]')); return; }
        if (t.closest?.('[data-last]')) {
            // It says the new end once the list stands there (onScroll), not while it travels.
            const list = P.list, to = atEnd(measureEdges(list)) ? 0 : scrollMax();
            try { list.scrollTo({ top: to, behavior: reducedMotion() ? 'auto' : 'smooth' }); } catch { list.scrollTop = to; }
            return;
        }
        const b = t.closest?.('.task-map-member');
        if (b) act('pick', b.dataset.member, b);
    });
    P.input.addEventListener('input', () => {
        if (!S) return;
        fill();
        P.list.scrollTop = 0;
        place = { px: 0 }; due = false;
        syncJump();
    });
    el.addEventListener('keydown', (e) => {
        if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing || e.keyCode === 229) return;
        const inField = e.target === P.input, list = items();
        if (e.key === 'Escape' && inField && P.input.value) {
            e.preventDefault(); e.stopPropagation();
            P.input.value = '';
            P.input.dispatchEvent(new Event('input'));
            return;
        }
        if (inField && e.key === 'Enter') { e.preventDefault(); if (list[0]) act('pick', list[0].dataset.member, P.input); return; }
        if (inField && e.key === 'ArrowDown') { e.preventDefault(); walk(stop || list[0]); return; }
        const b = e.target.closest?.('.task-map-member');
        if (!b) return;
        const i = list.indexOf(b), to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: list.length - 1 }[e.key];
        if (to == null) return;
        e.preventDefault();
        if (to < 0 && !P.find.hidden) { P.input.focus(); return; }
        walk(list[Math.max(0, Math.min(list.length - 1, to))]);
    });

    return {
        el, show, update, hide, settle,
        /** The measured offset and limit, and the offset that restores the reader's place. */
        extent() {
            if (el.hidden) return null;
            const st = P.list.scrollTop, max = scrollMax();
            return { st, edge: measureEdges(P.list), to: aim(st, max) };
        },
        /** What the reader left here: the field's words and where they read in the list, kept for the way back. */
        state: (from = document.activeElement) => ({ query: P.input.value, at: el.hidden ? { px: 0 } : bookmark(from) }),
        /** A shown control by the map's focus keys: `r:<id>` a row, `back`, `all`, `last`, `find`. */
        control(key) {
            const target = key?.startsWith('r:') ? rows.get(key.slice(2)) : { back: P.back, all: P.all, last: P.jump, find: P.input }[key];
            return target && !target.closest('[hidden]') ? target : null;
        },
        keyOf(node) {
            const b = node?.closest?.('.task-map-member');
            if (b) return `r:${b.dataset.member}`;
            return node === P.input ? 'find' : node?.closest?.('[data-back]') ? 'back' : node?.closest?.('[data-all]') ? 'all'
                : node?.closest?.('[data-last]') ? 'last' : '';
        },
        /** Where the reader starts on a fresh open: the field under a pointer, else Back (a phone's keyboard stays down). */
        start() { return !isCoarsePointer() && !P.find.hidden ? P.input : P.back; },
        /** Its first row, under its opening controls (else Back): what a fresh open brings into view. */
        first: () => P.list.firstElementChild || P.back,
        retranslate() { for (const b of rows.values()) delete b.dataset.sig; delete P.states.dataset.sig; if (S && !el.hidden) { words(); fill(); } },
        /** The map lets it go: its rows and its edges' observers with it. */
        dispose() {
            unfade(); sized?.disconnect(); P.list.removeEventListener('scroll', onScroll);
            P.list.removeEventListener('focusin', onFocus);
            for (const b of rows.values()) b.remove();
            rows.clear(); S = null; place = null; stop = null;
        },
    };
}
