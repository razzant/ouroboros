/**
 * The subagent map (docs/DESIGN.md §5 "The subagent map"): the owner's chosen design 6.2 "Loupe+" drawn inside a root
 * work's card over its real helper cards. Who delegated to whom stands on the map (task_map_layout.js places it); the
 * member the reader picks is read under it in its own card, the one record with its Details, Reviews, Reply and controls.
 *
 * The map owns places and drawing only; what a token says is read from the member's own record (task_map_facts.js). Every
 * card stays in the DOM where chat.js keeps it, so counting, hydration and completion read every member whatever is in
 * view. A member card's place (`data-map-place`): `plate` the selected one, read under the map; `path` its ancestors
 * below the root, which give their place to it (style.css); `off` everyone else. The map draws what fits; the read
 * team's list (its "Team" capsule, its "+N", a finger on a row of beads) names every member, its foot jumping to the
 * last one and back, and the trunk's tokens lead back up.
 *
 * A press on a member's token picks it and offers nothing else: the row menu and the swipe to Reply (chat_row_menu.js
 * `MAP_PICK`) never take it for its root's card, and its own card under the map is its door. A pick is the reader's own
 * move: the reading owner keeps the map where it was pressed, even at the live edge (`claim`), until ↓ follows again.
 *
 * Motion answers a gesture only: a pick, the team's capsule, "+N", a quote or a search row landing on a member. The map's
 * height lands at once inside the reading owner's write (`write`, the one scroll owner) while its tokens glide by position
 * and opacity on --ease-sheet. A background change rewrites in place. Once the reader has picked on the map, or
 * while it lies above what they read, a new member takes a free cell of its group, adds to its "+N" or marks its
 * nearest drawn ancestor, never growing the map above them; on the untouched overview in view it lays the map out again
 * without motion. A fully settled tree whose root is closed waits behind its team capsule; the reader's own opening
 * holds until their next gesture.
 */
import { CELL, LOUPE, caption, captionTeam, mapTree, layoutMap, wirePath, tracePath, threadPath } from './task_map_layout.js';
import { factsOf, memberLine, teamCounts, tokenHtml } from './task_map_facts.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { hydrateOpenSettledChild } from './settled_card.js';
import { keepSelection, restoreSelection } from './chat_render_batch.js';
import { bindScrollFade } from './scroll_fade.js';
import { bindMenu } from './ui_interactions.js';
import { measure } from './layout_batch.js';
import { motionMs, reducedMotion } from './motion.js';
import { fmt, tr } from './i18n.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const THREAD_AT = 0.6;   // the thread grows back once the picked token is that far on its way
const WATCHED = ['data-finished', 'data-expanded', 'data-subagent', 'data-subagent-role', 'data-phase', 'data-shape', 'data-hue', 'hidden',
    'aria-label'];   // a chip's accessible words (task_phase_chip.js): the owner's move is said there
// The parts of a card a token says: its chip, its name, its line and its model's own row (card_model.js).
const SAID = '.chat-live-phase, .chat-live-title, .chat-live-meta, .chat-live-model';
// A host without frames or observers (a test's DOM) still renders and closes the chat; the map then simply holds still.
const cancelFrame = (id) => { if (id && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(id); };
// The width the map lays out in, and the one its resize watch compares: its own box, untransformed, to the whole pixel
// below (never past its room). One reader for both, so a change of the map's own height is never taken for a new width.
const widthOf = (el) => Math.max(0, Math.floor(parseFloat(el ? getComputedStyle(el).width : '') || 0));
// Whether the drawn map lies wholly above what its reader sees in the scroller it is read in (the nearest ancestor that
// scrolls): a newcomer then must not change its height (DESIGN §5).
function scrollerOf(el) {
    for (let p = el?.parentElement; p; p = p.parentElement) {
        if (/^(auto|scroll)$/.test(getComputedStyle(p).overflowY)) return p;
    }
    return null;
}

// The one sheet curve and its durations are the stylesheet's (--ease-sheet, --motion-open, --motion-fade; motion.js):
// script keeps their values only for a page whose stylesheet does not answer.
const SHEET = 'cubic-bezier(0.32, 0.72, 0, 1)';
/** A CSS cubic-bezier as a function of a motion's time fraction: Newton's steps find the curve's parameter for that
 *  x, bisection where they stall. */
export function bezierEase(spec = SHEET) {
    const v = (/cubic-bezier\(([^)]*)\)/.exec(String(spec))?.[1] || '').split(',').map(Number);
    const [x1, y1, x2, y2] = v.length === 4 && v.every(Number.isFinite) ? v : [0.32, 0.72, 0, 1];
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx, cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    const X = (t) => ((ax * t + bx) * t + cx) * t, Y = (t) => ((ay * t + by) * t + cy) * t, dX = (t) => (3 * ax * t + 2 * bx) * t + cx;
    return (x) => {
        if (x <= 0) return 0;
        if (x >= 1) return 1;
        let t = x;
        for (let i = 0; i < 8; i += 1) {
            const e = X(t) - x, d = dX(t);
            if (Math.abs(e) < 1e-6) return Y(t);
            if (Math.abs(d) < 1e-6) break;
            t -= e / d;
        }
        let lo = 0, hi = 1;
        for (let i = 0; i < 40; i += 1) { t = (lo + hi) / 2; if (X(t) < x) lo = t; else hi = t; }
        return Y((lo + hi) / 2);
    };
}
let sheetSpec = '', sheetEase = null;
function sheetTiming() {
    let spec = '';
    try { spec = getComputedStyle(document.documentElement).getPropertyValue('--ease-sheet').trim(); } catch { spec = ''; }
    spec = spec || SHEET;
    if (spec !== sheetSpec || !sheetEase) { sheetSpec = spec; sheetEase = bezierEase(spec); }
    return { ease: sheetEase, spec, open: motionMs('--motion-open') || 340, fade: motionMs('--motion-fade') || 180 };
}

// A 12px caption's width in the map's own face (canvas text: no layout read).
let pen = null;
const widths = new Map();
function measurer(family) {
    return (text, weight) => {
        const key = `${weight}|${family}|${text}`;
        let w = widths.get(key);
        if (w != null) return w;
        try {
            pen = pen || document.createElement('canvas').getContext('2d');
            pen.font = `${weight} 12px ${family}`;
            w = pen.measureText(String(text)).width;
        } catch { w = String(text).length * 7; }
        if (widths.size > 4000) widths.clear();
        widths.set(key, w);
        return w;
    };
}

const focusOn = (el) => { try { el?.focus?.({ preventScroll: true }); } catch { /* focus is a courtesy */ } };
// Where the reader is: the keyboard, else the words they selected (a pointer's selection leaves the keyboard on the page).
function readerAt() {
    const a = document.activeElement;
    if (a && a !== document.body) return a;
    const s = document.getSelection?.(), n = s && !s.isCollapsed ? s.focusNode : null;
    return n?.nodeType === 1 ? n : n?.parentElement || null;
}

/**
 * One chat instance's maps. `records` are its live card records; `write(fn, options)` its reading owner's write and
 * `claim()` its way to take the reading place for the reader's own move; `hydrate` the settled card reader a member shown
 * again may need (settled_card.js); `surface(node)` what else a navigation landing on `node` opens (a tucked deck);
 * `disclose(record)` the reader's own opening of a folded card (a member a landing lies inside, or the successor whose
 * history holds an earlier episode's team);
 * `agentModel(record)` the model its card's line reads.
 */
export function createTaskMaps({ records, write = (fn) => fn(), claim = () => {}, hydrate = () => {}, surface: deck = () => null,
    disclose = () => {}, agentModel = (r) => r?.agentModel || '' }) {
    const instances = new Map();   // root container → its map
    const waiting = new Map();     // a released map's pick by its root's id, until a map takes that card in (release)
    let destroyed = false, picks = 0;   // picks: the order of the reader's picks, so a map taken in keeps the newest

    // ---- members: the real cards under a root, in order of appearance ------------------------------------------------
    function collect(I) {
        const out = [], seen = new Set();
        const walk = (box, parentId, depth) => {
            if (!box || depth > 64) return;
            for (const card of box.children) {
                if (!card.classList?.contains('chat-live-card') || !card.classList.contains('subagent')) continue;
                const id = card.dataset.taskId, record = records.get(id);
                if (!id || seen.has(id) || !record) continue;
                seen.add(id);
                out.push({ id, parentId, card, record });
                const own = record.subagentsEl;
                walk(own && I.box.contains(own) ? own : card.querySelector(':scope > .chat-subagents'), id, depth + 1);
            }
        };
        walk(I.box, I.rootId, 0);
        return out;
    }

    // ---- the instance -------------------------------------------------------------------------------------------------
    function mount(I) {
        if (I.el) return;
        const el = document.createElement('div');
        el.className = 'task-map';
        el.innerHTML = '<div class="task-map-counts"><span class="task-map-lead"></span><span class="task-map-groups scroll-fade-x" aria-hidden="true"></span>'
            + '<button type="button" class="btn btn-default btn-sm task-map-door" aria-haspopup="menu" aria-expanded="false" hidden>'
            + `<span>${escapeHtmlText(tr('task.map.team', 'Team'))}</span><span class="ui-caret" aria-hidden="true"></span></button></div>`
            + `<div class="task-map-canvas" role="group" aria-label="${escapeHtmlAttr(tr('task.map.label', 'Subagent map'))}" hidden>`
            + '<svg class="task-map-wires" aria-hidden="true" focusable="false"><g class="task-map-links"></g>'
            + '<path class="task-map-trace" pathLength="1"></path><path class="task-map-thread" pathLength="1"></path>'
            + '<circle class="task-map-knot" r="3.5"></circle></svg><div class="task-map-els"></div><span class="task-map-tag" hidden></span></div>';
        const q = (s) => el.querySelector(s);
        Object.assign(I, { el, lead: q('.task-map-lead'), groups: q('.task-map-groups'), door: q('.task-map-door'), canvas: q('.task-map-canvas'), links: q('.task-map-links'),
            trace: q('.task-map-trace'), thread: q('.task-map-thread'), knot: q('.task-map-knot'), layer: q('.task-map-els'), tag: q('.task-map-tag'),
            measure: measurer(getComputedStyle(I.box).fontFamily || 'system-ui'), countsHtml: '', leadHtml: '' });
        I.box.prepend(el);
        I.box.dataset.map = '1';
        I.unfade = bindScrollFade(I.groups, { axis: 'x' });
        el.addEventListener('click', (e) => onClick(I, e));
        el.addEventListener('keydown', (e) => onKeys(I, e));
        I.layer.addEventListener('pointermove', (e) => { const h = e.target.closest?.('.task-map-hit'); if (h) showTag(I, nearBead(I, h, e)); else if (I.hoverId) hideTag(I); });
        I.layer.addEventListener('pointerdown', (e) => { I.touch = e.pointerType === 'touch'; });
        I.layer.addEventListener('pointerleave', () => hideTag(I));
        if (globalThis.ResizeObserver) {
            // A width that changes in flight (a classic scrollbar's lane, chat.js --chat-feed-lane, catching up with
            // the feed's new height) is read again where the motion lands, never cutting it.
            I.ro = new ResizeObserver(() => { if (I.motion) I.resized = true; else resized(I); });
            I.ro.observe(el);
        }
    }

    // A map whose last paint found no room (a closed disclosure, a hidden page) or no longer shows its selection lays
    // itself out again once it has its width.
    function resized(I) {
        I.resized = false;
        if (I.el && !I.canvas.hidden && (Math.max(200, widthOf(I.el)) !== I.W || I.G?.sel !== I.sel)) schedule(I, 'still');
    }

    function unmount(I) {
        I.list?.binding?.close({ reason: 'gone' });
        stopMotion(I);
        I.ro?.disconnect(); I.ro = null;
        I.unfade?.(); I.unfade = null;
        I.el?.remove();
        I.el = null; I.G = null; I.els = new Map(); I.wires = new Map(); I.extra = []; I.pips = new Map(); I.arrived = new Map();
        delete I.box.dataset.map;
    }

    function unplace(I, card) {
        I.placed.delete(card);
        // A card another root's map now holds (a late parent moved it) keeps the place that map gave it.
        for (const J of instances.values()) if (J !== I && !J.disposed && J.placed.has(card)) return;
        delete card.dataset.mapPlace;
    }
    function adopt(J, held) {
        const took = held.pickedAt > (J.pickedAt || 0) && records.has(held.sel);
        if (took) Object.assign(J, { sel: held.sel, mode: 'open', pickedAt: held.pickedAt });
        if (held.focus) J.focusTo = held.focus;
        return took || Boolean(held.focus);
    }
    const holderOf = (box) => {
        for (let b = box?.parentElement?.closest('.chat-subagents'); b; b = b.parentElement?.closest('.chat-subagents')) {
            const J = instances.get(b);
            if (J && !J.disposed) return J;
        }
        return null;
    };

    // A map ends with its root: gone, a portal, or a card a late parent took in. The map that took it in then reads the
    // member its reader picked here, if no later pick of theirs speaks there, and places it before this one lets go; a
    // parent's card that stands nowhere yet hands it to the map that takes that card in. `focus`: the member whose token
    // had the keyboard, which its token there takes; `held`, what the reader holds there instead (moved).
    const takeIn = (J, held) => { if (adopt(J, held)) write(() => render(J, { kind: 'live' })); };
    function release(I, focus = '', held = { sel: I.sel, pickedAt: I.pickedAt, focus }) {
        if (I.disposed) return;
        I.disposed = true;
        cancelFrame(I.tick);
        I.mo?.disconnect();
        const J = destroyed ? null : holderOf(I.box);
        if (J) takeIn(J, held);
        else if (!destroyed && (held.pickedAt || focus) && I.box.closest('.chat-live-card.subagent')) {
            waiting.set(I.rootId, held);
        }
        unmount(I);
        for (const card of [...I.placed]) unplace(I, card);
        instances.delete(I.box);
    }

    function relevant(I, m) {
        const t = m.target, el = t.nodeType === 1 ? t : t.parentElement;
        if (!el || (I.el && I.el.contains(el))) return false;
        if (m.type === 'childList') return Boolean(el.classList?.contains('chat-subagents') || el.closest?.(SAID));
        if (m.type === 'characterData') return Boolean(el.closest?.(SAID));
        return Boolean(el.classList?.contains('chat-live-card') || el.closest?.('.chat-live-phase'));
    }

    function observe(I, root) {
        I.mo?.disconnect();
        I.observed = root;
        if (typeof MutationObserver !== 'function') return;
        I.mo = new MutationObserver((list) => { if (list.some((m) => relevant(I, m))) schedule(I, 'live'); });
        I.mo.observe(I.box, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: WATCHED });
        if (root?.root) I.mo.observe(root.root, { attributes: true, attributeFilter: ['data-finished', 'data-expanded', 'data-subagent', 'data-portal'] });
        // Its chip, its name and its foot, where its line and its model fact stand (card_model.js): the token follows
        // a model that changes alone.
        for (const part of [root?.phaseEl, root?.footEl, root?.titleEl]) {
            if (part) I.mo.observe(part, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: WATCHED });
        }
    }

    function ensure(record) {
        const box = record.subagentsEl;
        let I = instances.get(box);
        if (!I) {
            I = { box, rootId: record.groupId, sel: record.groupId, mode: 'auto', pickedAt: 0, W: 0, els: new Map(), wires: new Map(), G: null, el: null,
                placed: new Set(), parents: new Map(), arrived: new Map(), pips: new Map(), extra: [], tick: 0, frame: 0, guard: 0, want: null };
            instances.set(box, I);
        }
        if (I.observed !== record) observe(I, record);
        // The map owns its members' visibility from their arrival, before its first paint: a card it has not placed is
        // not shown, so nothing hidden is read for it (settled_card.js reads only what the reader sees).
        if (box.dataset.map !== '1') box.dataset.map = '1';
        if (box.querySelector(':scope > .chat-live-card.subagent')) schedule(I, 'live');
        return I;
    }

    function schedule(I, kind) {
        if (I.disposed || destroyed) return;
        I.want = I.want === 'still' || kind === 'still' ? 'still' : 'live';
        if (I.tick) return;
        I.tick = requestAnimationFrame(() => {
            I.tick = 0;
            const kind2 = I.want;
            I.want = null;
            if (!I.disposed && !destroyed) write(() => render(I, { kind: kind2 }));
        });
    }

    // A map's root is gone, a member or a portal now; its release waits for the next frame (its observer's paint).
    const ended = (I, root = records.get(I.rootId)) => !root || root.subagentsEl !== I.box || root.isSubagent
        || root.root?.dataset.portal === '1';

    // ---- one paint: places, counts and the map ------------------------------------------------------------------------
    function render(I, how) {
        const root = records.get(I.rootId);
        if (ended(I, root)) { release(I); return true; }
        const found = collect(I);
        for (const m of found) { const held = waiting.get(m.id); if (held) { waiting.delete(m.id); adopt(I, held); } }
        const ids = new Set(found.map((m) => m.id));
        for (const card of [...I.placed]) if (!I.box.contains(card) || !ids.has(card.dataset.taskId)) unplace(I, card);
        if (!found.length) { const had = Boolean(I.el); if (had) unmount(I); return had; }
        mount(I);
        const rootFacts = factsOf(root, agentModel, tr('task.map.root', 'Root'));
        const list = [{ id: I.rootId, parent: null, ...rootFacts }];
        for (const m of found) list.push({ id: m.id, parent: m.parentId, ...factsOf(m.record, agentModel) });
        const T = mapTree(list, rootFacts.name);
        if (!T.size.has(I.sel)) I.sel = I.selParent && T.size.has(I.selParent) ? I.selParent : I.rootId;
        I.T = T;
        const members = list.slice(1);
        I.settled = !rootFacts.live && !members.some((n) => n.live);
        // A list its reader holds open keeps the tree's own fold until it closes (openList).
        I.compact = I.settled && (I.mode === 'fold' || (I.mode === 'auto' && !I.list && root.root?.dataset.expanded !== '1'));
        const selNode = T.by.get(I.sel);
        I.selParent = T.up(selNode)?.id || null;
        const path = new Set(selNode && selNode !== T.root ? T.path(selNode).slice(1, -1).map((n) => n.id) : []);
        for (const m of found) {
            const want = I.compact ? 'off' : m.id === I.sel ? 'plate' : path.has(m.id) ? 'path' : 'off';
            I.placed.add(m.card);
            if (m.card.dataset.mapPlace === want) continue;
            m.card.dataset.mapPlace = want;
            if (want === 'plate') hydrateOpenSettledChild(m.record, hydrate);
        }
        paintCounts(I, members);
        if (I.compact) {
            // The keyboard on what the fold hides (a token, the door) goes to its capsule, the way back, not the page.
            const hides = I.el.contains(document.activeElement) && !I.lead.contains(document.activeElement);
            if (!I.canvas.hidden) { stopMotion(I); clearLive(I); I.canvas.hidden = true; I.G = null; I.W = 0; }
            teamDoor(I);
            if (hides) focusOn(I.lead.querySelector('.task-map-team'));
            return true;
        }
        const wasHidden = I.canvas.hidden;
        if (wasHidden) I.canvas.hidden = false;
        measure(() => {
            if (!I.feed?.contains(I.el)) I.feed = scrollerOf(I.el);
            const above = !wasHidden && Boolean(I.feed)
                && I.canvas.getBoundingClientRect().bottom <= I.feed.getBoundingClientRect().top + 0.5;
            return { width: widthOf(I.el), above };
        }, ({ width, above }) => {
            if (!I.el || I.disposed) return;
            // No room to lay out in (a closed disclosure, a hidden page): its width comes back through resized().
            if (width < 120) { I.W = 0; return; }
            paintMap(I, { ...how, width, wasHidden, above });
        });
        return true;
    }

    // The team's count and its states. A fully settled tree folds behind its capsule (DESIGN §5), which says the fold's
    // state; while anything works the map stays open and the count is words beside the states.
    function paintCounts(I, members) {
        const total = members.length, counts = teamCounts(members);
        const team = fmt(total === 1 ? '{n} subagent' : '{n} subagents', { n: total });
        const words = [team, ...counts.map((c) => c.words)].join(', ');
        const lead = I.settled
            ? `<button type="button" class="btn btn-default btn-sm task-map-team" aria-expanded="${!I.compact}" aria-label="${escapeHtmlAttr(words)}">`
                + `<span>${escapeHtmlText(team)}</span><span class="ui-caret" aria-hidden="true"></span></button>`
            : `<span class="task-map-team" role="img" aria-label="${escapeHtmlAttr(words)}">${escapeHtmlText(team)}</span>`;
        // Each state's phrase whole, its number where its language puts it; a narrow card keeps only the number.
        const body = counts.map((c) => `<span class="task-map-state">${statusMarkHtml('', c.view)}<span class="task-map-n">${c.n}</span>`
            + `<span class="task-map-word">${escapeHtmlText(c.words)}</span></span>`).join('');
        if (I.countsHtml === lead + body) return;
        const focused = I.lead.contains(document.activeElement);
        if (I.leadHtml !== lead) { I.lead.innerHTML = lead; I.leadHtml = lead; }
        if (I.groups.innerHTML !== body) I.groups.innerHTML = body;
        I.countsHtml = lead + body;
        if (focused) focusOn(I.lead.querySelector('.task-map-team'));
    }

    // ---- drawing --------------------------------------------------------------------------------------------------------
    function makeEl(e) {
        const el = document.createElement(e.kind === 'bead' ? 'i' : e.kind === 'hit' ? 'span' : 'button');
        if (el.tagName === 'BUTTON') { el.type = 'button'; el.tabIndex = -1; }
        el.dataset.k = e.k; el.dataset.kind = e.kind; el.dataset.id = e.id;   // by `kind` the row menu tells the root (`MAP_PICK`)
        el.className = { bead: 'task-map-bead', hit: 'task-map-hit', more: 'task-map-more', fold: 'task-map-fold' }[e.kind] || 'task-map-node';
        if (e.kind === 'bead' || e.kind === 'hit') el.setAttribute('aria-hidden', 'true');
        return el;
    }
    const sigOf = (I, e) => [e.kind, e.n?.sig || '', e.w, e.h, e.name || '', e.sub || '', e.two ? 2 : 1, e.apart ? 1 : 0, e.count || 0, e.fresh || 0,
        e.id === I.sel ? 1 : 0].join('~');
    function nameHtml(e) {
        // A distinguishing tail ("Pair scout… B") never shrinks: when the line is tight its beginning gives way.
        const cut = e.apart && !e.two ? e.name.lastIndexOf('… ') : -1;
        return cut > 0 ? `<span class="task-map-head">${escapeHtmlText(e.name.slice(0, cut + 1))}</span><span class="task-map-tail">${escapeHtmlText(e.name.slice(cut + 1))}</span>`
            : escapeHtmlText(e.name);
    }
    function fill(I, el, e) {
        const n = e.n;
        if (e.kind === 'bead') {
            // A bead is a member in its mark's shape and hue, painted by the marks' one painter; it stands at rest too.
            paintStatusMark(el, n.view, { stands: true });
            el.classList.toggle('new', Boolean(e.fresh));
            if (e.fresh) el.setAttribute('aria-label', fmt('New: {name}', { name: n.name }));
            return;
        }
        if (e.kind === 'hit') { el.dataset.role = e.role; el.dataset.owner = e.owner; return; }
        if (e.kind === 'more') {
            el.classList.toggle('mid', Boolean(e.mid)); el.classList.toggle('new', Boolean(e.fresh));
            el.textContent = `+${e.count}`;
            el.dataset.owner = e.owner; el.dataset.next = e.next || '';
            if (e.fresh) el.removeAttribute('aria-haspopup'); else el.setAttribute('aria-haspopup', 'menu');
            el.setAttribute('aria-label', e.fresh ? fmt('{n} more, {m} new', { n: e.count, m: e.fresh }) : fmt('{n} more', { n: e.count }));
            return;
        }
        if (e.kind === 'fold') {   // the earliest generations, named in its list
            el.textContent = '…';
            el.setAttribute('aria-haspopup', 'menu'); el.setAttribute('aria-expanded', 'false');
            el.setAttribute('aria-label', fmt(e.count === 1 ? '{n} earlier generation' : '{n} earlier generations', { n: e.count }));
            return;
        }
        const root = n === I.T.root;
        el.setAttribute('aria-pressed', String(e.id === I.sel));
        const who = [n.heard, n.harnessWords, n.modelWords].filter(Boolean).join(', ');
        el.setAttribute('aria-label', `${root ? fmt('Root: {name}', { name: n.title || n.name }) : n.name}${who ? ` — ${who}` : ''}`);
        const cap = e.kind === 'mark' ? '' : `<span class="task-map-cap"><span class="task-map-name${e.two ? ' two' : ''}${e.apart && !e.two && e.name.includes('… ') ? ' apart' : ''}">${nameHtml(e)}</span>`
            + `${e.sub ? `<span class="task-map-model">${escapeHtmlText(e.sub)}</span>` : ''}</span>`;
        el.innerHTML = tokenHtml(n) + cap;
    }
    function sizeEl(el, e) {
        if (e.kind !== 'bead') { el.style.width = `${e.w}px`; el.style.height = `${e.h}px`; }
        if (e.kind === 'mark') el.style.setProperty('--tk', `${e.w}px`); else el.style.removeProperty('--tk');
        if (e.bud) el.style.setProperty('--bud', `${e.bud}px`); else el.style.removeProperty('--bud');
    }
    const setAt = (el, x, y, s, op) => {
        el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)${Math.abs(s - 1) > 0.002 ? ` scale(${s.toFixed(3)})` : ''}`;
        el.style.opacity = op >= 0.999 ? '' : op.toFixed(3);
    };
    const atOf = (G, cur) => (k) => {
        const c = (cur && cur.get(k)) || G.box.get(k), t = G.tok.get(k), s = c.s == null ? 1 : c.s;
        return { x: c.x + t.ax, y: c.y + t.ay, r: t.r * s, out: t.out };
    };
    function drawWires(I, G, cur, knotX) {
        const A = atOf(G, cur);
        G.links.forEach((l) => { const p = I.wires.get(l.k); if (p) p.setAttribute('d', wirePath(l, A)); });
        I.trace.setAttribute('d', tracePath(G, A));
        I.thread.setAttribute('d', threadPath(G, A, G.h));
        const th = G.thread;
        if (I.knot.hasAttribute('hidden') === Boolean(th)) I.knot.toggleAttribute('hidden', !th);
        if (th) { I.knot.setAttribute('cx', (knotX ?? th.x).toFixed(1)); I.knot.setAttribute('cy', String(G.h + 10)); }
    }
    const dash = (v) => (v > 0.999 ? '1.05' : v > 0.001 ? String(v) : '0');

    function stopMotion(I) {
        const m = I.motion;
        if (!m) { I.from = null; return; }
        cancelFrame(I.frame); clearTimeout(I.guard); I.motion = null;
        I.from = new Map(m.cur);   // a new motion continues from where this one was cut
        m.anims.forEach((a) => { if (a.ghost) a.el.remove(); else a.el.classList.remove('fly'); });
        m.ghosts.forEach((g) => g.p.remove());
    }
    function upPos(T, pos, id) {
        let p = T.by.get(id);
        p = p && T.up(p);
        for (let i = 0; p && i < 64; p = T.up(p), i += 1) { const q = pos.get(p.id); if (q) return q; }
        return null;
    }
    function runMotion(I, G, G0, anims, ghosts, o) {
        const t0 = performance.now(), cur = new Map(), gcur = new Map(), byKey = new Map(), gBy = new Map();
        // The lit path draws on over the members' own motion; the thread grows back once the token stands.
        const { ease, open: DUR, fade: FADE } = sheetTiming(), TRACE = DUR, GROW = DUR * THREAD_AT;
        anims.forEach((a) => { (a.ghost ? gBy : byKey).set(a.k, a); if (a.far && !a.ghost) a.el.classList.add('fly'); });
        const at = atOf(G, cur);
        const at0 = (k) => {
            const g = gcur.get(k), t = G0.tok.get(k);
            if (g && t) return { x: g.x + t.ax, y: g.y + t.ay, r: t.r * g.s, out: t.out };
            if (G.box.has(k) && G.tok.has(k)) return at(k);
            throw new Error('gone');
        };
        const knot0 = o.knot0 ?? G.thread?.x;
        const M = { cur, anims, ghosts };
        const settle = () => {
            if (I.motion !== M) return;
            cancelFrame(I.frame); clearTimeout(I.guard); I.motion = null; I.from = null;
            anims.forEach((a) => { if (a.ghost) a.el.remove(); else { setAt(a.el, a.x1, a.y1, 1, 1); a.el.classList.remove('fly'); } });
            ghosts.forEach((g) => g.p.remove());
            I.wires.forEach((p) => { p.style.opacity = ''; });
            drawWires(I, G, null);
            I.trace.style.strokeDashoffset = '0'; I.thread.style.strokeDashoffset = '0';
            afterMotion(I);
            if (I.resized) resized(I);
        };
        const frame = (now) => {
            if (I.motion !== M) return;
            const t = Math.max(0, now - t0);
            let busy = t < DUR;
            anims.forEach((a) => {
                const p = Math.min(1, Math.max(0, (t - (a.delay || 0)) / DUR)), e = ease(p);
                if (p < 1) busy = true;
                const x = a.x0 + (a.x1 - a.x0) * e, y = a.y0 + (a.y1 - a.y0) * e, s = a.s0 + (a.s1 - a.s0) * e, op = a.o0 + (a.o1 - a.o0) * e;
                a.now = op;
                (a.ghost ? gcur : cur).set(a.k, { x, y, s, o: op });
                setAt(a.el, x, y, s, op);
            });
            const pe = ease(Math.min(1, t / DUR));
            drawWires(I, G, cur, knot0 != null && G.thread ? knot0 + (G.thread.x - knot0) * pe : null);
            // A link comes and goes with its member, never with the whole map.
            G.links.forEach((l) => { const a = byKey.get(l.b || l.c), p = I.wires.get(l.k); if (p) p.style.opacity = a && a.now < 0.999 ? a.now.toFixed(3) : ''; });
            ghosts.forEach((g) => {
                if (g.dead) return;
                let d = '';
                try { d = wirePath(g.l, at0); } catch { d = ''; }
                if (!d || /NaN/.test(d)) { g.dead = true; g.p.remove(); return; }
                const a = gBy.get(g.l.b || g.l.c);
                g.p.setAttribute('d', d); g.p.style.opacity = (a ? a.now : 1 - pe).toFixed(3);
            });
            if (o.trace) { const q = Math.min(1, t / TRACE); I.trace.style.strokeDashoffset = dash(1 - ease(q)); if (q < 1) busy = true; }
            if (o.regrow) {   // the thread grows back once the token stands: in flight it crosses nothing
                const q = Math.min(1, Math.max(0, (t - GROW) / FADE));
                I.thread.style.strokeDashoffset = dash(1 - ease(q));
                if (q < 1) busy = true;
            }
            if (busy) I.frame = requestAnimationFrame(frame); else settle();
        };
        I.motion = M;
        I.guard = setTimeout(settle, GROW + FADE + DUR + 600);   // frames that never come (a hidden tab) still settle
        frame(t0);
    }

    // Where the keyboard is: '' on the page, a token of this map by its key (drawn anew, it is the same token), any other
    // control (the Team door, the composer, a card's Details) as itself: taken from one to another, it was moved.
    const focusKey = (I) => {
        const a = document.activeElement;
        if (!a || a === document.body || a.isConnected === false) return '';
        return I.el?.contains(a) && a.dataset?.k ? `k:${a.dataset.k}` : a;
    };
    // The ends of the words selected now, or null (a pointer's selection leaves the keyboard on the page, readerAt).
    const wordsAt = () => {
        const s = document.getSelection?.();
        return s && !s.isCollapsed && s.rangeCount ? [s.anchorNode, s.anchorOffset, s.focusNode, s.focusOffset] : null;
    };
    function afterMotion(I) {
        const el = I.focusSel ? I.els.get(`n:${I.sel}`) : null, now = focusKey(I), words = wordsAt();
        // Focus that fell to the page with the token it was on was not moved by the reader; words selected since the pick
        // were their move, and a focus taken to the token would clear them (WebKit does).
        const chose = Boolean(words) && !(I.wordsWas && words.every((v, i) => v === I.wordsWas[i]));
        const moved = chose || (I.focusWas != null && now !== '' && now !== I.focusWas && document.activeElement !== el);
        if (el && el.isConnected && !moved) focusOn(el);
        I.focusSel = false; I.focusWas = null; I.wordsWas = null;
    }
    function clearLive(I) {
        I.extra.forEach(({ k, el }) => { el.remove(); if (I.els.get(k) === el) I.els.delete(k); });
        I.extra = [];
        I.pips.forEach((r) => r.el.remove());
        I.pips.clear(); I.arrived.clear();
    }
    // One tab stop on the map, the selected member's token; arrows walk the tree from it.
    function rove(I) {
        const stop = I.els.get(`n:${I.sel}`) || I.els.get(`n:${I.rootId}`);
        I.els.forEach((el) => { const t = el === stop ? 0 : -1; if (el.tagName === 'BUTTON' && el.tabIndex !== t) el.tabIndex = t; });
    }
    // Whether a background change can keep the drawn map: the same selection at the same width, nobody gone and nobody
    // moved under another parent, the drawn members and those arrived since (a bead, a "+N", a pip) alike.
    const steady = (I, T, W) => I.G && I.G.sel === I.sel && I.W === W
        && [...I.parents.keys()].every((id) => T.by.has(id) && I.parents.get(id) === (T.up(T.by.get(id))?.id || null));
    // Whether a pick of `id` would draw the map drawn: an arrival since (a bead, "+N" or pip) may make the team read another's.
    const drawnFor = (I, id) => I.sel === id && Boolean(I.G) && !I.compact && I.G.sel === id && !I.arrived.size;

    function paintMap(I, how) {
        const T = I.T, W = Math.max(200, how.width);
        // A background change keeps every drawn member where it stands (DESIGN §5): states change in place, and once the
        // reader has picked on the map newcomers take free room. Before that (the untouched overview, nothing read under
        // it) a newcomer lays the map out again, without motion, unless the map lies above what its reader sees: there
        // it takes free room too, and the overview lays itself out at its next change in view. A gesture or a new
        // width always lays it out.
        const fresh = I.mode === 'auto' && !how.above && T.nodes.some((n) => !I.G?.known.has(n.id));
        if (how.kind === 'live' && !how.wasHidden && !fresh && steady(I, T, W)) { live(I); return; }
        stopMotion(I);
        const G0 = how.wasHidden ? null : I.G, from = I.from;
        const G = (I.G = layoutMap(T, I.sel, { width: W, measure: I.measure }));
        I.W = W;
        I.parents = new Map(T.nodes.map((n) => [n.id, T.up(n)?.id || null]));
        clearLive(I); hideTag(I);
        const next = new Map();
        G.els.forEach((e) => {
            let el = I.els.get(e.k);
            if (!el) { el = makeEl(e); I.layer.append(el); }
            const sig = sigOf(I, e);
            if (el.dataset.sig !== sig) { fill(I, el, e); el.dataset.sig = sig; }
            sizeEl(el, e);
            const t = G.tok.get(e.k);
            if (t) el.style.transformOrigin = `${t.ax}px ${t.ay}px`;
            setAt(el, e.x, e.y, 1, 1);
            next.set(e.k, el);
        });
        const gone = [];
        I.els.forEach((el, k) => { if (!next.has(k)) gone.push([k, el]); });
        I.els = next;
        // Focus on a token that leaves (it became a bead, or its team folded) goes to the token now read, not the page.
        const lost = gone.some(([, el]) => el.contains(document.activeElement));
        const wires = new Map(), goneW = [];
        G.links.forEach((l) => {
            let p = I.wires.get(l.k);
            if (!p) { p = document.createElementNS(SVGNS, 'path'); p.setAttribute('data-k', l.k); I.links.append(p); }
            p.setAttribute('class', `task-map-wire ${l.kind}`);
            p.style.opacity = '';
            wires.set(l.k, p);
        });
        I.wires.forEach((p, k) => { if (!wires.has(k)) goneW.push([k, p]); });
        I.wires = wires;
        rove(I);
        if (lost) focusOn(I.els.get(`n:${I.sel}`) || I.els.get(`n:${I.rootId}`));
        refocus(I);
        teamDoor(I);
        I.canvas.style.height = `${G.h}px`;   // the height lands at once, inside the reading owner's write
        const moving = how.kind === 'gesture' && !reducedMotion();
        if (!moving || !G0) {
            gone.forEach(([, el]) => el.remove());
            goneW.forEach(([, p]) => p.remove());
            drawWires(I, G, null);
            I.trace.style.strokeDashoffset = '0'; I.thread.style.strokeDashoffset = '0'; I.from = null;
            // The team opened from its capsule fades in as one: nothing in it travels from anywhere.
            if (moving && how.wasHidden) { const s = sheetTiming(); I.canvas.animate?.([{ opacity: 0 }, { opacity: 1 }], { duration: s.fade, easing: s.spec }); }
            afterMotion(I);
            return;
        }
        // Where a member travels from: its token's centre stays where it stood, whatever width its node had.
        const oldAt = (k) => { const o = (from && from.get(k)) || G0.box.get(k); return o ? { x: o.x, y: o.y, s: o.s == null ? 1 : o.s, o: o.o == null ? 1 : o.o } : null; };
        const anims = [];
        let bi = 0;
        G.els.forEach((e) => {
            if (e.kind === 'hit') return;
            const el = next.get(e.k), o = oldAt(e.k), t1 = G.tok.get(e.k) || { ax: e.w / 2, ay: e.h / 2, r: 1 };
            if (o) {
                const t0 = G0.tok.get(e.k) || t1;
                const x0 = o.x + t0.ax - t1.ax, y0 = o.y + t0.ay - t1.ay, s0 = o.s * (t0.r / t1.r), far = Math.abs(x0 - e.x) + Math.abs(y0 - e.y);
                if (far > 0.4 || Math.abs(s0 - 1) > 0.01 || o.o < 0.999) anims.push({ el, k: e.k, x0, y0, x1: e.x, y1: e.y, s0, s1: 1, o0: o.o, o1: 1, far: far > 12 });
                return;
            }
            if (e.kind === 'more') { anims.push({ el, k: e.k, x0: e.x, y0: e.y, x1: e.x, y1: e.y, s0: 0.85, s1: 1, o0: 0, o1: 1 }); return; }
            // New on the map: it grows out of its own bead (or the token it was), else out of its nearest drawn ancestor.
            const own = G0.pos.get(e.id), b = own || upPos(T, G0.pos, e.id);
            const delay = e.kind === 'bead' ? 0 : Math.min(bi++, 8) * LOUPE.stagger;
            anims.push({ el, k: e.k, x0: b ? b.x - t1.ax : e.x, y0: b ? b.y - t1.ay : e.y, x1: e.x, y1: e.y,
                s0: e.kind === 'bead' ? 1 : own ? 0.3 : 0.4, s1: 1, o0: own && e.kind !== 'bead' ? 0.6 : 0, o1: 1, delay, far: true });
        });
        gone.forEach(([k, el]) => {
            const o = oldAt(k), kind = el.dataset.kind, id = el.dataset.id;
            if (!o || kind === 'hit') { el.remove(); return; }
            const t = G0.tok.get(k) || { ax: 0, ay: 0 };
            let to = null, s1 = 0.4;
            if (kind === 'more') { to = { x: o.x + t.ax, y: o.y + t.ay }; s1 = 0.85; }
            else if (kind === 'bead') { if (next.has(`n:${id}`)) { el.remove(); return; } to = upPos(T, G.pos, id); s1 = 0.6; }
            else to = G.pos.get(id) || upPos(T, G.pos, id);   // a token goes where this member now stands, or to its parent
            if (!to) { el.remove(); return; }
            el.classList.add('ghost'); el.setAttribute('aria-hidden', 'true');
            if (el.tagName === 'BUTTON') el.tabIndex = -1;
            anims.push({ el, k, x0: o.x, y0: o.y, x1: to.x - t.ax, y1: to.y - t.ay, s0: o.s, s1, o0: o.o, o1: 0, ghost: true });
        });
        const ghosts = [];
        goneW.forEach(([k, p]) => { const l = G0.linkBy.get(k); if (l) { p.classList.add('ghost'); ghosts.push({ p, l }); } else p.remove(); });
        const th0 = G0.thread, th1 = G.thread;
        const regrow = Boolean(th1) && (how.selChanged || !th0 || th0.k !== th1.k || th0.from !== th1.from || Math.abs(th0.x - th1.x) > 0.5);
        runMotion(I, G, G0, anims, ghosts, { trace: Boolean(how.selChanged), regrow, knot0: th0?.x });
    }

    // ---- background: nothing moves ------------------------------------------------------------------------------------
    function land(I, n, spot, role) {
        const G = I.G, k = `b:${n.id}`;
        const e = { k, kind: 'bead', id: n.id, n, x: spot.x + 1.5, y: spot.y + 1.5, w: 8, h: 8, owner: I.T.up(n)?.id, role, fresh: true };
        // The newcomer joins the drawn layout: later events update it here and the next gesture moves it from this cell.
        G.els.push(e); G.box.set(k, e); G.tok.set(k, { ax: 4, ay: 4, r: 4, out: 10 });
        G.pos.set(n.id, { x: spot.x + CELL / 2, y: spot.y + CELL / 2 }); G.shown.add(n.id); G.known.add(n.id);
        const el = document.createElement('button');
        el.type = 'button'; el.tabIndex = -1; el.className = 'task-map-bead new';
        el.dataset.k = k; el.dataset.kind = 'bead'; el.dataset.id = n.id; el.dataset.go = n.id;
        fill(I, el, e); el.dataset.sig = sigOf(I, e);
        setAt(el, e.x, e.y, 1, 1);
        I.layer.append(el); I.els.set(k, el); I.extra.push({ k, el });
        reach(I);
        if (spot.link && !G.linkBy.has(`r:${n.id}`) && G.box.has(spot.link.a)) {
            const l = { k: `r:${n.id}`, a: spot.link.a, b: k, kind: 'run', g: spot.link.g, bx: spot.link.bx };
            G.links.push(l); G.linkBy.set(l.k, l);
            const p = document.createElementNS(SVGNS, 'path');
            p.setAttribute('data-k', l.k); p.setAttribute('class', 'task-map-wire run new');
            p.setAttribute('d', wirePath(l, atOf(G, I.motion ? I.motion.cur : null)));
            I.links.append(p); I.wires.set(l.k, p);
        }
    }
    // Under a finger a newcomer standing alone reaches the touch minimum (ui.css .ui-hit-area); among other members its
    // press opens their team's list at it instead, the one picker a finger can aim in (DESIGN "Touch and containment").
    function reach(I) {
        const R = 22, G = I.G;
        I.extra.forEach(({ k, el }) => {
            const e = G.box.get(k);
            if (!e || el.tagName !== 'BUTTON') return;
            const x = e.x + e.w / 2, y = e.y + e.h / 2;
            const alone = !G.els.some((o) => o !== e && o.kind !== 'hit' && o.x < x + R && o.x + o.w > x - R && o.y < y + R && o.y + o.h > y - R);
            el.classList.toggle('ui-hit-area', alone);
        });
    }
    function bump(I, key) {
        const e = I.G.box.get(key), el = I.els.get(key);
        if (!e || !el) return false;
        e.count += 1; e.fresh = (e.fresh || 0) + 1;
        fill(I, el, e); el.dataset.sig = sigOf(I, e);
        return true;
    }
    // Arrivals under a drawn token `owner` (`k`): it counts and names them all, wherever below it they stand; the pip
    // goes to the newest.
    function pip(I, k, n, owner) {
        const G = I.G, node = I.els.get(k), e = G.box.get(k), t = G.tok.get(k);
        if (!node || !e || !t) return;
        let r = I.pips.get(k);
        if (!r) {
            const el = document.createElement('button');
            el.type = 'button'; el.tabIndex = -1; el.className = 'task-map-pip';
            const left = e.x + t.ax + t.r - 9, top = Math.max(0, e.y + t.ay - t.r - 1);
            el.style.left = `${Math.max(0, Math.min(G.w - 26, left)).toFixed(1)}px`; el.style.top = `${top.toFixed(1)}px`;
            node.after(el);
            r = { el, count: 0 };
            I.pips.set(k, r);
        }
        r.count += 1;
        r.el.textContent = `+${r.count}`; r.el.dataset.owner = owner.id; r.el.dataset.new = n.id;
        sayPip(I, r);
    }
    function sayPip(I, r) {
        const p = I.T.by.get(r.el.dataset.owner), name = !p ? '' : p === I.T.root ? (p.title || p.name) : p.name;
        const label = fmt('{n} new under {name}', { n: r.count, name });
        if (r.el.getAttribute('aria-label') !== label) r.el.setAttribute('aria-label', label);
    }
    function live(I) {
        const G = I.G, T = I.T, team = [];
        G.els.forEach((e) => {
            const n = e.n && T.by.get(e.id);
            if (!n) return;
            e.n = n;
            if (e.kind === 'root') e.name = T.rootName;
            else if (e.team) team.push(e);   // namesakes part again by their current facts, all together
            else if (e.kind === 'leaf') { const c = caption(T, n, e.w, I.measure); e.name = c.name; e.sub = c.sub; e.two = c.two; }
        });
        captionTeam(T, team, I.measure);
        G.els.forEach((e) => {
            const el = I.els.get(e.k), sig = el && sigOf(I, e);
            if (el && el.dataset.sig !== sig) { fill(I, el, e); el.dataset.sig = sig; }
        });
        I.pips.forEach((r) => sayPip(I, r));
        T.nodes.forEach((n) => {
            if (G.known.has(n.id) || I.arrived.has(n.id)) return;
            const p = T.up(n);
            I.arrived.set(n.id, p?.id || null);
            I.parents.set(n.id, p?.id || null);
            if (!p) return;
            const tail = G.tails.get(p.id);
            if (tail && bump(I, tail)) return;
            const free = G.spots.get(p.id), spot = free && free.shift();
            if (spot && spot.x >= 0 && spot.x + CELL <= G.w + 0.5 && spot.y + CELL <= G.h + 0.5) { land(I, n, spot, p.id === G.F ? 'run' : 'bud'); return; }
            for (let q = p, i = 0; q && i < 64; q = T.up(q), i += 1) { if (I.els.has(`n:${q.id}`)) { pip(I, `n:${q.id}`, n, q); return; } }
        });
        if (I.hoverId) showTag(I, I.hoverId, true);
        refocus(I);
        teamDoor(I);
    }
    // The keyboard a map taken in had (release) goes on at its member's token, or the one read, unless the reader has
    // gone on meanwhile.
    function refocus(I) {
        if (!I.focusTo) return;
        const to = I.els.get(`n:${I.focusTo}`) || I.els.get(`n:${I.sel}`), a = document.activeElement;
        I.focusTo = '';
        if (!a || a === document.body) focusOn(to);
    }

    // ---- a team's list: each member by name, whatever the map can draw -----------------------------------------------
    // The map draws what fits; the list reaches everyone else (DESIGN §5). The read team's door and its "+N" open it, a
    // finger in a row of beads too, at the member pressed; its foot jumps to the team's last member and back again.
    function teamDoor(I) {
        const owner = !I.compact && I.G && I.T ? I.T.by.get(I.G.F) : null, n = owner ? I.T.kids(owner.id).length : 0;
        if (I.door.hidden !== n < 2) I.door.hidden = n < 2;   // an unchanged frame writes nothing
        if (n >= 2) {
            const kind = owner === I.T.root ? 'root' : 'team';   // a coordinator's door is no row of the root's card (MAP_PICK)
            const label = kind === 'root' ? fmt('Team: {n} subagents', { n }) : fmt('Team of {name}: {n} subagents', { name: owner.name, n });
            if (I.door.getAttribute('aria-label') !== label) I.door.setAttribute('aria-label', label);
            if (I.door.dataset.kind !== kind) I.door.dataset.kind = kind;
        }
        syncList(I);
    }
    // What a list holds: the team of `owner`, or the earliest generations the trunk's "…" holds.
    const listed = (I, L) => {
        if (!I.el || I.compact || !I.T) return [];
        if (L.fold) return (I.G?.fold?.ids || []).map((id) => I.T.by.get(id)).filter(Boolean);
        return I.T.by.has(L.owner) ? I.T.kids(L.owner) : [];
    };
    const listLabel = (I, L) => {
        if (L.fold) return tr('task.map.earlier', 'Earlier generations');
        const owner = I.T?.by.get(L.owner);
        return !owner || owner === I.T.root ? tr('task.map.team', 'Team') : fmt('Team of {name}', { name: owner.name });
    };
    function syncList(I) {
        const L = I.list;
        if (!L || !L.binding) return;
        const nodes = listed(I, L);
        if (!nodes.length) { L.binding.close({ reason: 'gone' }); return; }
        const label = listLabel(I, L), jump = L.back != null ? tr('task.map.back', 'Back') : tr('task.map.last', 'Last');
        if (L.menu.getAttribute('aria-label') !== label) L.menu.setAttribute('aria-label', label);
        if (L.jump.textContent !== jump) L.jump.textContent = jump;
        const have = new Map([...L.body.children].map((r) => [r.dataset.id, r]));
        for (const n of nodes) {
            let r = have.get(n.id);
            have.delete(n.id);
            if (!r) {
                r = document.createElement('button');
                r.type = 'button'; r.className = 'task-map-row'; r.dataset.id = n.id; r.tabIndex = -1;
                r.setAttribute('role', 'menuitemradio');
                L.body.append(r);
            }
            const line = memberLine(n, I.T), sig = `${n.sig}|${line}`;
            if (r.dataset.sig !== sig) {
                r.innerHTML = `${tokenHtml(n)}<span class="task-map-row-words"><span class="task-map-row-name">${escapeHtmlText(n.name)}</span>`
                    + `${line ? `<span class="task-map-row-line">${escapeHtmlText(line)}</span>` : ''}</span>`;
                r.dataset.sig = sig;
            }
            const checked = String(n.id === I.sel);
            if (r.getAttribute('aria-checked') !== checked) r.setAttribute('aria-checked', checked);
            // Where its chip says the state otherwise to a screen reader (the owner's move), the row is heard as the chip says it.
            const said = n.heard !== n.word ? `${n.name} · ${memberLine(n, I.T, true)}` : '';
            if (said && r.getAttribute('aria-label') !== said) r.setAttribute('aria-label', said);
            else if (!said && r.hasAttribute('aria-label')) r.removeAttribute('aria-label');
        }
        // A member gone from the team leaves its row, unless the reader's focus is on it.
        have.forEach((r) => { if (r === document.activeElement) r.setAttribute('aria-disabled', 'true'); else r.remove(); });
        const over = L.body.scrollHeight > L.body.clientHeight + 1;
        if (L.foot.hidden === over) { L.foot.hidden = !over; L.binding.reposition(); }
    }
    // `ownerId` the team's owner, or with `fold` the trunk's "…". Members' names are their authors' words: the list is
    // marked authored, so the page's language overlay never takes a name for chrome; its own words come from tr/fmt.
    function openList(I, ownerId, anchor, at, fold = false) {
        // The button whose list stands open closes it (Team, "…", "+N"): a menu's own button toggles it.
        if (I.list?.binding && I.list.anchor === anchor && anchor?.tagName === 'BUTTON') {
            I.list.binding.close({ restoreFocus: true, reason: 'toggle' });
            return;
        }
        I.list?.binding?.close({ reason: 'replaced' });
        const L = { owner: ownerId, fold, anchor, back: null, binding: null };
        if (!listed(I, L).length || !anchor?.isConnected) return;
        const menu = document.createElement('div');
        menu.className = 'ui-popup task-map-list';
        menu.setAttribute('role', 'menu');
        menu.setAttribute('data-i18n-authored', '');
        menu.innerHTML = '<div class="ui-popup-body scroll-fade-y"></div><div class="task-map-list-foot" hidden>'
            + '<button type="button" role="menuitem" class="task-map-jump"></button></div>';
        Object.assign(L, { menu, body: menu.firstElementChild, foot: menu.lastElementChild, jump: menu.querySelector('.task-map-jump') });
        document.body.append(menu);
        I.list = L;
        if (anchor.hasAttribute('aria-expanded')) anchor.setAttribute('aria-expanded', 'true');
        L.binding = bindMenu(menu, { anchor, align: 'start', initialFocus: false, onClose: () => {
            menu.remove();
            if (anchor.hasAttribute('aria-expanded')) anchor.setAttribute('aria-expanded', 'false');
            // A settled tree's own fold, held while the list was open, comes once it closes (render).
            if (I.list === L) { I.list = null; if (I.settled) schedule(I, 'live'); }
        } });
        menu.addEventListener('click', (e) => onListClick(I, L, e));
        syncList(I);
        // It opens where the reader is: at the member pressed, else the one read, else the team's first.
        const id = at || I.sel, row = [...L.body.children].find((r) => r.dataset.id === id) || L.body.firstElementChild;
        if (row) {
            const top = row.getBoundingClientRect().top - L.body.getBoundingClientRect().top + L.body.scrollTop;
            L.body.scrollTop = Math.max(0, top - (L.body.clientHeight - row.offsetHeight) / 2);
            focusOn(row);
        }
    }
    function onListClick(I, L, ev) {
        const t = ev.target;
        if (t?.closest?.('.task-map-jump')) {
            // "Last" remembers where the reader was; the same button takes them back there.
            const b = L.body, back = L.back != null, to = back ? L.back : b.scrollHeight - b.clientHeight;
            L.back = back ? null : b.scrollTop;
            try { b.scrollTo({ top: to, behavior: reducedMotion() ? 'auto' : 'smooth' }); } catch { b.scrollTop = to; }
            L.jump.textContent = back ? tr('task.map.last', 'Last') : tr('task.map.back', 'Back');
            return;
        }
        const r = t?.closest?.('.task-map-row');
        if (!r || r.getAttribute('aria-disabled') === 'true') return;
        L.binding.close({ reason: 'action' });
        pick(I, r.dataset.id, 'list');
    }

    // ---- gestures ----------------------------------------------------------------------------------------------------
    function pick(I, id, from) {
        if (!id || !I.T?.by.has(id)) return;
        I.mode = 'open';
        I.pickedAt = ++picks;
        I.focusSel = from === 'map' || from === 'keys' || from === 'list';
        I.focusWas = focusKey(I); I.wordsWas = wordsAt();
        // The map stays where the reader pressed it, even at the live edge and when the pick stands as it was; what
        // changes is below it.
        claim();
        if (drawnFor(I, id)) { afterMotion(I); return; }
        I.sel = id;
        write(() => render(I, { kind: 'gesture', selChanged: true }), { keep: I.el });
    }
    function hideTag(I) {
        I.hoverId = null;
        if (I.tag) I.tag.hidden = true;
        I.layer?.querySelector('.task-map-bead[data-cur]')?.removeAttribute('data-cur');
    }
    // `again`: the member under the pointer still, whose words a background change may have changed.
    function showTag(I, id, again = false) {
        if (!id || (id === I.hoverId && !again) || !I.G) return;
        const n = I.T.by.get(id), p = I.G.pos.get(id), el = I.els.get(`b:${id}`), words = n && [n.name, memberLine(n, I.T)].filter(Boolean).join(' · ');
        if (again && words === I.tag.textContent) return;
        hideTag(I);
        if (!n || !p) return;
        I.hoverId = id;
        if (el) el.dataset.cur = '1';
        I.tag.textContent = words;
        I.tag.hidden = false;
        const w = I.tag.offsetWidth || 120, x = Math.max(0, Math.min(I.G.w - w, p.x - w / 2)), y = p.y - 34 < -10 ? p.y + 10 : p.y - 34;
        I.tag.style.transform = `translate(${x.toFixed(0)}px,${y.toFixed(0)}px)`;
    }
    function nearBead(I, hit, ev) {
        const e = I.G?.box.get(hit.dataset.k);
        if (!e || !e.ids) return null;
        const r = I.canvas.getBoundingClientRect(), sc = (r.width / (I.canvas.offsetWidth || r.width)) || 1;
        const x = (ev.clientX - r.left) / sc, y = (ev.clientY - r.top) / sc;
        let best = null, d = Infinity;
        e.ids.forEach((id) => { const p = I.G.pos.get(id); if (!p) return; const q = (p.x - x) ** 2 + (p.y - y) ** 2; if (q < d) { d = q; best = id; } });
        return best;
    }
    function onClick(I, ev) {
        const t = ev.target;
        if (!t?.closest || t.closest('.task-map-els > .ghost')) return;   // what a flight leaves acts no more (a key on it too)
        if (t.closest('button.task-map-team')) {
            const open = !I.compact;
            I.mode = open ? 'fold' : 'open';
            claim();
            write(() => render(I, { kind: open ? 'still' : 'gesture' }), { keep: I.el });
            focusOn(I.lead.querySelector('.task-map-team'));
            return;
        }
        if (t.closest('.task-map-door')) { if (I.G) openList(I, I.G.F, I.door); return; }
        const fold = t.closest('.task-map-fold');
        if (fold) { openList(I, '', fold, I.G?.fold?.ids.slice(-1)[0], true); return; }
        const pp = t.closest('.task-map-pip');
        if (pp) { pick(I, pp.dataset.new, 'map'); return; }
        const more = t.closest('.task-map-more');
        if (more) {
            // Arrivals open with their newest member; otherwise the number opens its team's list at the first it holds.
            const e = I.G?.box.get(more.dataset.k), owner = more.dataset.owner;
            if (e?.fresh) pick(I, I.T.kids(owner).slice(-1)[0]?.id || owner, 'map');
            else openList(I, owner, more, more.dataset.next);
            return;
        }
        const go = t.closest('.task-map-bead[data-go]');
        if (go) {
            const owner = I.T.up(I.T.by.get(go.dataset.go))?.id;
            if (I.touch && owner && !go.classList.contains('ui-hit-area')) openList(I, owner, go, go.dataset.go);   // reach()
            else pick(I, go.dataset.go, 'map');
            return;
        }
        const hit = t.closest('.task-map-hit');
        if (hit) {
            // A finger in a coordinator's cluster picks the coordinator, whose team then opens with captions; in a row of
            // beads it opens their team's list at the bead under it. A pointer takes the nearest bead, which it names.
            if (I.touch && hit.dataset.role === 'bud') pick(I, hit.dataset.owner, 'map');
            else if (I.touch) openList(I, hit.dataset.owner, hit, nearBead(I, hit, ev));
            else pick(I, nearBead(I, hit, ev) || I.hoverId, 'map');
            return;
        }
        const node = t.closest('.task-map-node');
        if (!node) return;
        pick(I, node.dataset.id, 'map');   // a token is its own member's; its pip is the way to the arrivals
    }
    function onKeys(I, ev) {
        const node = ev.target?.closest?.('.task-map-node');
        if (!node || ev.metaKey || ev.ctrlKey || ev.altKey || !I.T) return;
        // A key's pick still in flight keeps the keyboard on the token it left: the next key goes on from the pick.
        const T = I.T, n = T.by.get(I.motion && I.focusSel ? I.sel : node.dataset.id);
        if (!n) return;
        const par = T.up(n), sib = par ? T.kids(par.id) : [n], i = sib.indexOf(n);
        const to = { ArrowLeft: par, ArrowRight: T.kids(n.id)[0], ArrowUp: sib[i - 1], ArrowDown: sib[i + 1] }[ev.key];
        if (!to) return;
        ev.preventDefault();
        pick(I, to.id, 'keys');
    }

    // ---- the seam -------------------------------------------------------------------------------------------------------
    return {
        /** The record's container for its child cards, under what its Details open (its facts and notes), never behind
         *  them; earlier episodes follow it, an episode's disclosure keeping it after its Reviews. A root's container
         *  carries its map. */
        container(record) {
            let box = record.subagentsEl;
            if (!box) {
                box = document.createElement('div');
                box.className = 'chat-subagents';
                box.dataset.subagentsFor = record.groupId;
                record.subagentsEl = box;
            }
            const own = record.timelineEl?.parentNode === record.root;
            const anchor = own ? record.timelineEl : record.reviewsHostEl || record.timelineEl;
            if (box.parentNode !== anchor?.parentNode || box.previousElementSibling !== anchor) anchor?.insertAdjacentElement('afterend', box);
            if (destroyed) return box;
            for (const I of [...instances.values()]) if (!I.box.isConnected && records.get(I.rootId)?.subagentsEl !== I.box) release(I);
            if (record.isSubagent || record.root?.dataset.portal === '1') { const I = instances.get(box); if (I) release(I); } else ensure(record);
            return box;
        },
        /** A navigation landing on `node` (a quote, a search row, a work's card, a member's notes): the member holding it
         *  becomes the one read under its map, its earlier episode opens and so does its card for a landing inside it, then
         *  a tucked deck opens as before. The innermost member wins, so a walk up through its ancestors never leaves an
         *  ancestor selected. */
        surface(node) {
            // The root's container, drawn or not yet (its first paint waits for a frame): a member's own container has no map.
            let I = null;
            for (let b = node?.closest?.('.chat-subagents'); b && !I; b = b.parentElement?.closest('.chat-subagents')) I = instances.get(b) || null;
            // A map whose root became a portal in this same turn (a page read again, then its binding) lets go now: what
            // the portal holds is its Project's, so a landing opens, picks and reads nothing under it. The same holds for
            // an earlier attempt's map folded into a work that moved (chat_history_reveal.js `elsewhere`); it stays as is.
            if (I && !I.disposed && ended(I)) { release(I); I = null; }
            if (I?.box.closest('[data-portal="1"]')) I = null;
            const card = I && !I.disposed ? node.closest('.chat-live-card.subagent') : null;
            const id = card?.dataset.taskId;
            if (id && I.box.contains(card) && records.has(id)) {
                // An earlier episode's team stands in its successor's history, which a folded card does not show: the
                // card's owner opens it, as for a landing on a line of that history (chat_history_reveal.js exact).
                const host = I.box.closest('.chat-live-episode-history')?.parentElement, owner = host && records.get(host.dataset.taskId);
                if (owner && owner.root === host && host.dataset.expanded !== '1') disclose(owner);
                if (node !== card && card.dataset.expanded !== '1') disclose(records.get(id));   // a landing inside it, as exact() does
                for (let d = I.box.closest('details'); d; d = d.parentElement?.closest('details')) if (!d.open) d.open = true;
                // A map whose last paint found no room (a hidden page) draws this selection once it has its width.
                const moved = !drawnFor(I, id) || card.dataset.mapPlace !== 'plate';
                I.mode = 'open';
                I.sel = id;
                I.pickedAt = ++picks;
                if (moved) write(() => render(I, { kind: 'gesture', selChanged: true }));
            }
            return deck(node) || node || null;
        },
        /** A card a late parent takes in (chat.js): `put()` moves it there. The map it carried as a root lets go at once,
         *  its reader's pick and keyboard (the move itself takes the focus away) read on by the map that takes it in.
         *  Where the reader is, the keyboard or else the words they selected, is their newest place: in the moving cards
         *  (this one or a member under it) that map reads the card holding it; in that map itself, its tokens or the
         *  card it reads, it reads on what it reads, whatever the moving map picked. The focus, caret and selection in
         *  the moving cards stand again once that map has placed them (chat_render_batch.js), only in a mounted place:
         *  chat.js (takeIn) stands a parent not shown yet before it takes a shown card in. */
        moved(record, put = () => {}) {
            const I = record?.isSubagent && !destroyed ? instances.get(record.subagentsEl) : null;
            const a = document.activeElement, focus = I?.el?.contains(a) ? a.closest?.('.task-map-node')?.dataset.id || I.sel : '';
            const place = destroyed ? null : readerAt();
            const at = !focus && record?.root?.contains(place) ? place.closest('.chat-live-card.subagent')?.dataset.taskId : '';
            const held = at ? { sel: at, pickedAt: ++picks, focus } : undefined;
            const saved = record?.root?.isConnected ? keepSelection(document) : null;
            put();
            const J = destroyed ? null : holderOf(record?.root);
            if (J?.box.contains(place) && !record.root.contains(place)) J.pickedAt = ++picks;
            if (I) release(I, focus, held);
            else if (held && J) takeIn(J, held);
            if (saved) restoreSelection(document, record.root, saved);
        },
        /** A card chat.js forgets: the map it carried, with its observers and its open list, goes with it. */
        release(record) {
            waiting.delete(record?.groupId);
            const I = instances.get(record?.subagentsEl);
            if (I) release(I);
        },
        /** The room is covered or left: an open list closes, as the room's other transient menus do. */
        closeLists() {
            for (const I of instances.values()) I.list?.binding?.close({ reason: 'gone' });
        },
        /** The reader's language changed (chat.js handleHistoryLanguage): the maps' own words are said again where they
         *  stand, nothing laid out anew and the selection kept. Members' names are their authors' and stay. */
        retranslate() {
            for (const I of instances.values()) {
                if (!I.el || I.disposed) continue;
                I.door.firstElementChild.textContent = tr('task.map.team', 'Team');
                I.canvas.setAttribute('aria-label', tr('task.map.label', 'Subagent map'));
                I.countsHtml = ''; I.leadHtml = '';
                I.els.forEach((el) => { delete el.dataset.sig; });
                I.list?.body.querySelectorAll('.task-map-row').forEach((r) => { delete r.dataset.sig; });
                schedule(I, 'live');
            }
        },
        dispose() {
            destroyed = true;
            waiting.clear();
            for (const I of [...instances.values()]) release(I);
        },
    };
}
