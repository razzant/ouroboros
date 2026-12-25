/**
 * The subagent map (docs/DESIGN.md §5 "The subagent map"): the A2 fork, drawn in a
 * root work's card over its real helper cards. Beside the root's words, which flow around it (under its foot on a
 * narrow card), its team forks from the team's centre token in thin curves to at most four named rows; the member the
 * reader picks is read under the card in its own card, the one record with its Details, Reviews, Reply and controls,
 * while the root and its controls stay.
 * A lead picked heads its own fork, a leaf is read among its siblings, and Back, Root and its parent lead up again. The
 * team's door, `Team N` first among the root's commands, opens its list in place of the fork at the card's whole width
 * (task_map_roster.js); the way back keeps the list's field, scroll and keyboard.
 *
 * The map owns places and drawing only: what a token says is read from the member's own record (task_map_facts.js),
 * which members stand and how a curve runs from the pure parts (task_map_layout.js). Every card stays in the DOM where
 * chat.js keeps it, so counting, hydration and completion read every member whatever is in view. A member card's place
 * (`data-map-place`): `plate` the selected one; `path` its ancestors below the root, which give their place to it
 * (style.css); `off` everyone else.
 *
 * A press on a member picks it and offers nothing else: the row menu and the swipe to Reply (chat_row_menu.js
 * `MAP_PICK`) take neither it nor the way back for its root's card. A pick is the reader's own move: the reading owner
 * keeps the map where it was pressed, even at the live edge (`claim`), until ↓ follows again.
 *
 * Motion answers a gesture only: a member's token travels to where it stands next and a fork's newcomers enter beside
 * their curves, by position, opacity and a small scale on --ease-sheet (element animations, never a style write); a
 * height lands at once inside the reading owner's write (`write`). A background change rewrites in place: the fork keeps
 * the team it draws and its rows their places while their reader can see them, and states change on them. A settled
 * tree whose root is closed waits behind its Team door; the reader's own opening holds until their next gesture.
 */
import { front, frontChanged, forkPath, mapTree, teamOwner } from './task_map_layout.js';
import { factsOf, memberLine, metaHtml, stateOf, teamCounts, tokenHtml } from './task_map_facts.js';
import { createRoster } from './task_map_roster.js';
import { ensureLiveActionsEl } from './chat_activity.js';
import { afterHold, holdPress, isSubagentCard, repaintMappedLine } from './task_phase_chip.js';
import { paintConvertDoor } from './work_portal.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { hydrateOpenSettledChild } from './settled_card.js';
import { keepSelection, restoreSelection } from './chat_render_batch.js';
import { measure } from './layout_batch.js';
import { motionMs, reducedMotion } from './motion.js';
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { renderBackControl } from './page_header.js';
import { SHELL_ICONS } from './page_icons.js';
import { fmt, tr } from './i18n.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';

const WATCHED = ['data-finished', 'data-expanded', 'data-subagent', 'data-subagent-role', 'data-phase', 'data-shape', 'data-hue', 'hidden',
    'aria-label',   // a chip's accessible words (task_phase_chip.js): the owner's move is said there
    'aria-expanded'];   // a popup's trigger: its popup closing lets go of the card (pressed)
// The parts of a card a token says: its chip, its name, its line and its model's own row (card_model.js).
const SAID = '.chat-live-phase, .chat-live-title, .chat-live-meta, .chat-live-model';
const ENTER = 260, STAGGER = 14;   // a fork's newcomer enters beside its curve, one after another (the owner's A2)
// A host without frames or observers (a test's DOM) still renders and closes the chat; the map then simply holds still.
const cancelFrame = (id) => { if (id && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(id); };
// The scroller the map is read in (the nearest ancestor that scrolls).
function scrollerOf(el) {
    for (let p = el?.parentElement; p; p = p.parentElement) {
        if (/^(auto|scroll)$/.test(getComputedStyle(p).overflowY)) return p;
    }
    return null;
}
// The one sheet curve and its durations are the stylesheet's (--ease-sheet, --motion-open, --motion-fade; motion.js):
// script keeps the curve only for a page whose stylesheet does not answer.
function sheet() {
    let spec = '';
    try { spec = getComputedStyle(document.documentElement).getPropertyValue('--ease-sheet').trim(); } catch { spec = ''; }
    return { spec: spec || 'cubic-bezier(0.32, 0.72, 0, 1)', open: motionMs('--motion-open') || 340, fade: motionMs('--motion-fade') || 180 };
}
const focusOn = (el) => { try { el?.focus?.({ preventScroll: true }); } catch { /* focus is a courtesy */ } };
// A roster landing restores its own scroll. Don't reveal the focused row a second time through scroll_fade.
const focusLanding = (I, el) => (I.view === 'team' ? restoreFocusWithoutReveal : focusOn)(el);
// Where the reader is: the keyboard, else the words they selected (a pointer's selection leaves the keyboard on the page).
function readerAt() {
    const a = document.activeElement;
    if (a && a !== document.body) return a;
    const s = document.getSelection?.(), n = s && !s.isCollapsed ? s.focusNode : null;
    return n?.nodeType === 1 ? n : n?.parentElement || null;
}
const wordsAt = () => {
    const s = document.getSelection?.();
    return s && !s.isCollapsed && s.rangeCount ? [s.anchorNode, s.anchorOffset, s.focusNode, s.focusOffset] : null;
};
const say = (el, attr, text) => { if (el.getAttribute(attr) !== text) el.setAttribute(attr, text); };
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const setHidden = (el, hidden) => { if (el.hidden !== hidden) el.hidden = hidden; };
const nameOf = (T, n) => (n === T.root ? n.title || n.name : n.name);
// What a map standing beside its root's words or going changes on the root's face: its telemetry line (its record's
// writer), its chip's line (task_phase_chip.js) and its Turn into project door (work_portal.js).
const faceOf = (root) => { root.paintMeta?.(); repaintMappedLine(root); paintConvertDoor(root); };

/**
 * One chat instance's maps. `records` are its live card records; `write(fn, options)` its reading owner's write and
 * `claim()` its way to take the reading place for the reader's own move; `hydrate` the settled card reader a member shown
 * again may need (settled_card.js); `surface(node)` what else a navigation landing on `node` opens (a tucked deck);
 * `disclose(record)` the reader's own opening of a folded card (a member a landing lies inside, or the successor whose
 * history holds an earlier episode's team); `agentModel(record)` the model its card's line reads; `feed` its own feed,
 * where a press on a card is taken.
 */
export function createTaskMaps({ records, write = (fn) => fn(), claim = () => {}, hydrate = () => {}, surface: deck = () => null,
    disclose = () => {}, agentModel = (r) => r?.agentModel || '', feed = null }) {
    const instances = new Map();   // root container → its map
    const waiting = new Map();     // a released map's pick by its root's id, until a map takes that card in (release)
    let destroyed = false, picks = 0;   // picks: the order of the reader's picks, so a map taken in keeps the newest

    // ---- members: the real cards under a root, in order of appearance ------------------------------------------------
    function collect(I) {
        const out = [], seen = new Set();
        const walk = (box, parentId, depth) => {
            if (!box || depth > 64) return;
            for (const card of box.children) {
                if (!isSubagentCard(card)) continue;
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
        el.dataset.mapFor = I.rootId;
        el.innerHTML = '<div class="task-map-bar" hidden></div><div class="task-map-page">'
            + `<div class="task-map-head" hidden>${renderBackControl({ attrs: 'data-back data-kind="back"' })}`
            + '<button type="button" class="btn btn-ghost btn-sm task-map-up" data-root data-kind="nav" hidden></button>'
            + `<button type="button" class="btn btn-ghost btn-sm task-map-up" data-parent data-kind="nav" hidden>${SHELL_ICONS.chevron}<span></span></button></div>`
            + '<p class="task-map-lead" hidden></p><div class="task-map-fork" role="group">'
            + '<svg class="task-map-wires" aria-hidden="true" focusable="false"></svg>'
            + '<button type="button" class="task-map-hub"></button><div class="task-map-rows"></div></div></div>';
        const q = (s) => el.querySelector(s);
        const roster = createRoster({ act: (kind, value, from) => onRoster(I, kind, value, from), reveal: (row) => bringUp(I, row) });
        el.append(roster.el);
        Object.assign(I, { el, bar: q('.task-map-bar'), page: q('.task-map-page'), head: q('.task-map-head'), back: q('.task-map-head > [data-back]'),
            up: q('[data-root]'), parent: q('[data-parent]'), lead: q('.task-map-lead'), fork: q('.task-map-fork'), wires: q('.task-map-wires'),
            hub: q('.task-map-hub'), rows: q('.task-map-rows'), roster, rowEls: new Map(), lit: '' });
        el.addEventListener('click', (e) => onClick(I, e));
        el.addEventListener('keydown', (e) => onKeys(I, e));
        // A pointer over a row (not a finger) and the keyboard on one light its curve, as the pressed row's is lit.
        el.addEventListener('pointerover', (e) => { if (e.pointerType !== 'touch') light(I, e.target.closest?.('.task-map-row')?.dataset.member); });
        el.addEventListener('pointerleave', () => light(I, I.rows.contains(document.activeElement) ? document.activeElement.dataset.member : ''));
        el.addEventListener('focusin', (e) => light(I, e.target.closest?.('.task-map-row')?.dataset.member));
        el.addEventListener('focusout', (e) => { if (!I.rows.contains(e.relatedTarget)) light(I, ''); });
        if (globalThis.ResizeObserver) {
            // The curves follow the fork's own size (a card that grows, a wrap of a row's words); a motion draws its own. A
            // card that crossed the width where its words flow around the fork takes the map's other seat on its next frame,
            // words or a fork whose heights cross where the band stands beside it its other form: a write inside this
            // delivery would resize what other observers watch, and a held press holds it (schedule).
            I.ro = new ResizeObserver((seen) => {
                const root = records.get(I.rootId), flows = flowing(I, root);
                if (flows !== I.beside || (flows && banded(I, root) !== I.band)) { I.beside = flows; schedule(I, 'live'); }
                else if (!I.flying && seen.some((e) => e.target === I.fork)) drawWires(I, wiresOf(I));
            });
            for (const part of [I.fork, I.observed?.summaryButtonEl]) if (part) I.ro.observe(part);
        }
    }

    function unmount(I, root = records.get(I.rootId)) {
        stopMotion(I);
        I.ro?.disconnect(); I.ro = null;
        if (root?.root) delete root.root.dataset.band;
        I.roster?.dispose();
        I.el?.remove();
        I.team?.remove();
        // What the gone nodes held goes with them: a map mounted again draws its list and curves anew.
        Object.assign(I, { el: null, team: null, rowEls: new Map(), held: null, listed: '', wiresHtml: '', band: false });
        delete I.box.dataset.map;
        if (root?.root?.dataset.taskMap) { delete root.root.dataset.taskMap; faceOf(root); }
    }

    function unplace(I, card) {
        I.placed.delete(card);
        // A card another root's map now holds (a late parent moved it) keeps the place that map gave it.
        for (const J of instances.values()) if (J !== I && !J.disposed && J.placed.has(card)) return;
        delete card.dataset.mapPlace;
    }
    function adopt(J, held) {
        if (!(held.pickedAt > J.pickedAt) || !records.has(held.sel)) return false;
        Object.assign(J, { sel: held.sel, view: 'fork', trail: [], mode: 'open', pickedAt: held.pickedAt });
        if (held.fork) Object.assign(J, { forkOf: held.fork.owner, held: held.fork });
        // The Team list its reader had open goes on there with its words, its place and the control the keyboard was on: a
        // lead's own team as that team, the whole tree as the whole tree that holds it now, every row it found still there.
        const list = held.list;
        if (list) Object.assign(J, { view: 'team', owner: list.whole ? J.rootId : list.owner, whole: list.whole, query: list.query,
            at: list.at, listed: '' });
        if (held.focus) J.focusTo = held.focus;
        return true;
    }
    // A map's open Team list as its reader left it: its owner's team, or every member under its root.
    const listOf = (I) => (I.view === 'team' && I.el ? { owner: I.owner, whole: I.whole, ...I.roster.state() } : null);
    const holderOf = (box) => {
        for (let b = box?.parentElement?.closest('.chat-subagents'); b; b = b.parentElement?.closest('.chat-subagents')) {
            const J = instances.get(b);
            if (J && !J.disposed) return J;
        }
        return null;
    };

    // A map ends with its root: gone, a portal, or a card a late parent took in. The map that took it in then reads the
    // member its reader picked here, if no later pick of theirs speaks there, and places it before this one lets go; a
    // parent's card that stands nowhere yet hands it to the map that takes that card in. `held` carries the reader's
    // place (moved), including the key of the control that had the keyboard in the moving map. That map paints at once,
    // a hold or not (it holds helpers' paint alone), so the focus and words its reader held in the moving cards stand
    // again in their places (moved).
    const takeIn = (J, held) => { if (adopt(J, held)) write(() => render(J, { kind: 'live' })); };
    function release(I, held = { sel: I.sel, pickedAt: I.pickedAt }) {
        if (I.disposed) return;
        I.disposed = true;
        cancelFrame(I.tick);
        I.mo?.disconnect();
        const J = destroyed ? null : holderOf(I.box);
        if (J) takeIn(J, held);
        else if (!destroyed && held.pickedAt && I.box.closest('.chat-live-card.subagent')) {
            waiting.set(I.rootId, held);
        }
        unmount(I);
        for (const card of [...I.placed]) unplace(I, card);
        instances.delete(I.box);
    }

    function relevant(I, m) {
        const t = m.target, el = t.nodeType === 1 ? t : t.parentElement;
        if (!el || (I.el && I.el.contains(el)) || (I.team && I.team.contains(el))) return false;
        // A paint a hold keeps asks again at every change here: its popup may have gone with the control it opened from.
        if (owed.has(I)) return true;
        // Another command taking the first place in the row (Turn into project) gives it back to the team's door.
        if (m.type === 'childList' && el.classList?.contains('chat-live-actions')) return el === I.team?.parentElement && el.firstElementChild !== I.team;
        if (m.type === 'childList') return Boolean(el.classList?.contains('chat-subagents') || el.closest?.(SAID));
        if (m.type === 'characterData') return Boolean(el.closest?.(SAID));
        if (m.attributeName === 'aria-expanded') return el.hasAttribute('aria-haspopup') && opener(I, el);
        return Boolean(el.classList?.contains('chat-live-card') || el.closest?.('.chat-live-phase'));
    }

    function observe(I, root) {
        I.mo?.disconnect();
        if (I.observed?.summaryButtonEl) I.ro?.unobserve(I.observed.summaryButtonEl);
        I.observed = root;
        if (root?.summaryButtonEl) I.ro?.observe(root.summaryButtonEl);
        if (typeof MutationObserver !== 'function') return;
        I.mo = new MutationObserver((list) => { if (list.some((m) => relevant(I, m))) schedule(I, 'live'); });
        I.mo.observe(I.box, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: WATCHED });
        if (root?.root) I.mo.observe(root.root, { attributes: true, attributeFilter: ['data-finished', 'data-expanded', 'data-subagent', 'data-portal', 'hidden'] });
        // Its chip, its name and its foot, where its line, its model fact and its commands stand (card_model.js): the
        // centre token follows a model that changes alone, the team's door its row.
        for (const part of [root?.phaseEl, root?.footEl, root?.titleEl]) {
            if (part) I.mo.observe(part, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: WATCHED });
        }
    }

    function ensure(record) {
        const box = record.subagentsEl;
        let I = instances.get(box);
        if (!I) {
            I = { box, rootId: record.groupId, sel: record.groupId, view: 'fork', whole: false, owner: '', query: '', at: 0, trail: [],
                mode: 'auto', pickedAt: 0, held: null, el: null, placed: new Set(), tick: 0, want: null, beside: false };
            instances.set(box, I);
        }
        if (I.observed !== record) observe(I, record);
        // The map owns its members' visibility from their arrival, before its first paint: a card it has not placed is
        // not shown, so nothing hidden is read for it (settled_card.js reads only what the reader sees).
        if (box.dataset.map !== '1') box.dataset.map = '1';
        if (Array.from(box.children).some(isSubagentCard)) schedule(I, 'live');
        return I;
    }

    function schedule(I, kind) {
        if (I.disposed || destroyed) return;
        I.want = kind;
        if (I.tick) return;
        if (holds(I)) { owed.add(I); return; }
        I.tick = requestAnimationFrame(() => {
            I.tick = 0;
            if (holds(I)) owed.add(I); else paint(I);   // held, its press's end paints it (letGo)
        });
    }
    const paint = (I) => {
        if (owed.delete(I)) afterHold();   // however its hold ended: what the cards kept first, as at a press's end (letGo)
        const how = I.want;
        I.want = null;
        if (how && !I.disposed && !destroyed) write(() => render(I, { kind: how }));
    };

    // A card its reader holds holds its helpers' paint on its map (a late parent's take-in paints at once: takeIn), its
    // root's line keeps its form, and the root and its members their opened notes' height (task_phase_chip.js): a fork or
    // a line that grows moves the band under the words that flow around the fork (style.css), and notes a first child
    // shortens move a card kept at the feed's end, so a control would leave its pointer, or a popup its control. It is
    // held while a physical press stands on one of its controls (its Team, Stop…, Model, a member's own, the map's own),
    // and while a popup opened from one is open, as its trigger says (aria-expanded, however it closes: a choice, Escape,
    // a deliberate scroll or resize). A map that ended (its root gone, a portal) is never held: its paint releases it.
    // A press is taken in this chat's own feed, before any map exists (the first helper's), and holds to its click's
    // capture: a tap's click (a finger's, a pen's) is hit-tested after its release, so the paint comes at once before the
    // click opens what the control opens where it then stands, a followed end kept in that write (the feed's press let go
    // on its release, chat_reading_position.js). It also ends with no click: a release none follows (a mouse's in its own
    // task, a tap's within a tap's time, whatever a pen hovering then does), a cancel, a drag or a context menu taking it
    // over (WebKit then sends no release; a context menu's pointer is no pointer's), the pointer off the control while it
    // presses, another press, the window's blur or the room left. A press on the map's own control lets go after its click,
    // whose target a paint of the map would take from under it (its centre's token redrawn). Its listeners stand only
    // while it does; the map's observer sees a popup close, or its control withdrawn with it (relevant).
    let press = null;   // { at: the control pressed, id: its pointer, top: its work card, timer }
    const owed = new Set();   // the maps whose paint a hold kept, wherever its control has gone since
    const OPEN = '[aria-haspopup][aria-expanded="true"]';
    // A popup's own controls: its root's commands (its foot) and its members' (its box), never other furniture of the card.
    const opener = (I, el) => Boolean(records.get(I.rootId)?.footEl?.contains(el) || I.box.contains(el));
    const pressed = (I) => (Boolean(press) && holder(I).contains(press.at))
        || [records.get(I.rootId)?.footEl, I.box].some((part) => part?.querySelector(OPEN));
    const holds = (I) => !ended(I) && pressed(I);
    const ENDS = ['pointerdown', 'pointermove', 'pointercancel', 'contextmenu', 'dragstart', 'blur', 'click'];
    const listen = (on) => {
        const how = on ? 'addEventListener' : 'removeEventListener';
        ENDS.forEach((t) => window[how](t, pressing, true));
        window[how]('pointerup', pressing);   // bubbling: after the feed's own press let go
    };
    function letGo() {
        if (!press) return;
        const { top, timer } = press, held = [...owed];
        clearTimeout(timer);
        press = null;
        listen(false);
        owed.clear();
        holdPress(top, false);
        afterHold();   // what the cards kept first, each in its own write: the maps measure under them
        // A map another card's open popup still holds stays owed: that popup's close paints it (its observer).
        for (const I of held) if (holds(I)) owed.add(I); else if (I.want) { cancelFrame(I.tick); I.tick = 0; paint(I); }
    }
    function pressing(e) {
        if (e.type === 'pointerdown' && e.currentTarget === feed) {
            letGo();
            const at = e.isTrusted && e.isPrimary && e.button === 0 ? e.target.closest?.('button, a[href], [role="button"]') : null;
            const card = at?.closest('.chat-live-card'), top = card?.closest('.chat-live-card:not(.subagent)') || card;
            if (!card || destroyed) return;
            press = { at, id: e.pointerId, top, timer: 0 };
            holdPress(top, true);
            listen(true);
            return;
        }
        if (!press || (e.type === 'blur' && e.target !== window)) return;
        // A pointer's own event names its pointer; a context menu's and a drag's take the press over whatever they name.
        if (/^pointer(move|up|cancel)$/.test(e.type) && e.pointerId !== press.id) return;
        // Still over the control by the page's own hit test (its reach under a finger included), whatever holds the
        // pointer's capture; once released, its click or its time ends it, never a pen's hover after it.
        if (e.type === 'pointermove' && (press.timer
            || (e.buttons && press.at.contains(press.at.ownerDocument.elementFromPoint(e.clientX, e.clientY))))) return;
        if (e.type === 'pointerup') { clearTimeout(press.timer); press.timer = setTimeout(letGo, e.pointerType === 'mouse' ? 0 : 600); return; }
        if (e.type === 'click' && press.at.closest('.task-map')) { clearTimeout(press.timer); press.timer = setTimeout(letGo); return; }
        letGo();
    }
    feed?.addEventListener?.('pointerdown', pressing, true);

    // A map's root is gone, a member or a portal now; its release waits for the next frame (its observer's paint).
    const ended = (I, root = records.get(I.rootId)) => !root || root.subagentsEl !== I.box || root.isSubagent
        || root.root?.dataset.portal === '1';

    // ---- one paint: places, the root's layout, the door, the fork or the list -------------------------------------------
    function render(I, how) {
        const root = records.get(I.rootId);
        if (ended(I, root)) { release(I); return true; }
        const found = collect(I);
        for (const m of found) { const held = waiting.get(m.id); if (held) { waiting.delete(m.id); adopt(I, held); } }
        if (!found.length) {
            for (const card of [...I.placed]) unplace(I, card);
            const had = Boolean(I.el);
            if (had) unmount(I, root);
            return had;
        }
        const ids = new Set(found.map((m) => m.id));
        const rootFacts = factsOf(root, agentModel, tr('task.map.root', 'Root'));
        const list = [{ id: I.rootId, parent: null, ...rootFacts }];
        for (const m of found) list.push({ id: m.id, parent: m.parentId, ...factsOf(m.record, agentModel) });
        const previous = I.T, T = (I.T = mapTree(list, rootFacts.name));
        // A namesake reads apart by its number wherever the map names it, the first keeping its name (mapTree twin).
        for (const n of T.nodes) { const k = T.twin(n.id); if (k) n.name = fmt('{name} ({n})', { name: n.name, n: k }); }
        // A member gone takes the reader to the nearest one still standing above it; a list's owner gone, to the root's.
        if (!T.size.has(I.sel)) I.sel = I.selParent && T.size.has(I.selParent) ? I.selParent : I.rootId;
        const lostTeam = I.view === 'team' && !I.whole && !T.kids(I.owner).length;
        const widenList = lostTeam && I.listed === `${I.owner}|0`;
        if (lostTeam) Object.assign(I, { owner: I.rootId, whole: true });
        const sel = T.by.get(I.sel);
        I.selParent = T.up(sel)?.id || null;
        // The team the fork draws: the one the reader's last move drew while it still holds the member read (a member
        // read that comes to lead a team in the background says so in its buds; a press on it opens that team), else
        // the member's own team when it leads one, else its parent's.
        const kept = T.by.get(how.fork || (how.kind === 'live' ? I.forkOf : ''));
        const fork = kept && T.kids(kept.id).length && (kept === sel || T.up(sel) === kept) ? kept : teamOwner(T, sel);
        I.forkOf = fork.id;
        I.settled = !rootFacts.live && !list.some((n) => n.live);
        I.compact = I.settled && I.mode === 'auto' && I.view !== 'team' && root.root?.dataset.expanded !== '1';
        const shown = !I.compact && I.view === 'fork' ? forkRows(I, fork, how, previous) : null;
        for (const card of [...I.placed]) if (!I.box.contains(card) || !ids.has(card.dataset.taskId)) unplace(I, card);
        mount(I);
        const path = new Set(sel !== T.root ? T.path(sel).slice(1, -1).map((n) => n.id) : []);
        for (const m of found) {
            const want = I.compact || I.view === 'team' ? 'off' : m.id === I.sel ? 'plate' : path.has(m.id) ? 'path' : 'off';
            I.placed.add(m.card);
            if (m.card.dataset.mapPlace === want) continue;
            m.card.dataset.mapPlace = want;
            if (want === 'plate') hydrateOpenSettledChild(m.record, hydrate);
        }
        const own = seat(I, root), state = I.compact ? 'fold' : I.view === 'team' ? 'team' : 'fork';
        // The root's card (style.css): `fork` its words flowing around the fork on a wide card; `team` its own composition,
        // the list under it at its width; `fold` a settled tree behind its door. Its money says itself in its Details
        // meanwhile, its team's tails on the map (task_phase_chip.js recordPhase).
        const was = root.root.dataset.taskMap || '', is = own ? state : '';
        if (was !== is) {
            if (is) root.root.dataset.taskMap = is; else delete root.root.dataset.taskMap;
            if (/^(fork|team)$/.test(was) !== /^(fork|team)$/.test(is)) faceOf(root);
        }
        // Its chip's line keeps the server's count of helpers until it holds them all, and a hold's form until it ends.
        repaintMappedLine(root);
        teamDoor(I, root, own);
        // The keyboard on what the fold hides goes to the door, the way back, never to the page.
        const hides = I.compact && I.el.contains(document.activeElement);
        setHidden(I.el, own && I.compact);
        setHidden(I.page, I.compact || I.view === 'team');
        // At home the map's empty place is its root card's; away from home it is the reader's way, no row (MAP_PICK).
        const kind = I.view === 'fork' && I.sel === I.rootId ? 'root' : 'nav';
        if (I.el.dataset.kind !== kind) I.el.dataset.kind = kind;
        if (I.view === 'team') {
            const key = `${I.owner}|${I.whole ? 1 : 0}`, bare = own && (I.whole || I.owner === I.rootId);
            const view = { owner: I.owner, whole: I.whole, sel: I.sel, bare };
            if (I.listed !== key && !widenList) I.roster.show(T, { ...view, query: I.query, at: I.at });
            else I.roster.update(T, view);
            I.listed = key;
        } else { I.roster.hide(); I.listed = ''; }
        if (shown) paintFork(I, sel, fork, shown);
        if (hides) focusOn(I.team);
        const before = how.before;
        const lay = (reseat) => measure(() => {
            if (!I.feed?.contains(I.el)) I.feed = scrollerOf(I.el);
            const flows = flowing(I, root);
            return { flows, band: flows && banded(I, root), wires: wiresOf(I), list: I.roster.extent(), after: before ? rectsOf(I) : null };
        }, ({ flows, band, wires, list, after }) => {
            if (!I.el || I.disposed) return;
            // The stylesheet flows the root's words around the fork, or no longer does: the map takes that seat once and
            // this write reads its layout again (layout_batch.js, the next round), before anything is drawn from the first.
            // A seat that moved the card across that width itself (a feed's scrollbar come or gone) waits for the observer.
            if (reseat && flows !== I.beside) { I.beside = flows; seat(I, root); lay(false); return; }
            I.band = Boolean(flows === I.beside && band);
            if (I.band !== (root.root.dataset.band === 'beside')) {
                if (I.band) root.root.dataset.band = 'beside'; else delete root.root.dataset.band;
            }
            drawWires(I, wires);
            I.roster.settle(list);
            if (how.kind === 'gesture') { land(I, how, after); return; }
            // The keyboard on a control a background paint took away (a row gone, a map taken in) goes on at its
            // member's or the one read, unless the reader has gone on meanwhile (to a control, or over words they
            // selected); in a gesture's flight its landing does that (arrive).
            if (I.flying) return;
            const to = I.focusTo ? control(I, I.focusTo) : null;
            I.focusTo = '';
            if (to && !readerAt()) focusLanding(I, to);
        });
        lay(true);
        return true;
    }

    // Where the map stands: in its own root's card, its open fork between the root's status row and its name while the
    // stylesheet flows the root's words around it (`beside`, a wide card: style.css), else right under the card's foot (a
    // narrow card's fork, the team's list, a fold); an earlier episode's map, whose card its successor folded away, heads
    // its own container. Its DOM order is the order it is seen in, so the keyboard walks it so.
    const owns = (I, root) => Boolean(root?.root) && I.box.parentElement === root.root && !root.root.hidden
        && root.footEl?.parentElement === root.root;
    // Whether the stylesheet flows the root's words around its open fork: its head flows around floats then. Only a laid
    // out card's open fork says; otherwise the map keeps the seat it had (a room not shown keeps its last width).
    const flowing = (I, root) => (owns(I, root) && I.view === 'fork' && !I.compact && root.summaryButtonEl?.getClientRects?.().length
        ? getComputedStyle(root.summaryButtonEl).display === 'block' : I.beside);
    // Whether the root's band stands beside its fork as its words' column (style.css `data-band`): where the fork overhangs
    // the words by more than a command's height, the column ends the card no lower than a band under the fork would; else
    // the band closes the card under both, so the card never grows for it and the commands keep their row as words come.
    // A column stands while the fork overhangs the words at all, a command's height (more than a line) apart, so a latest
    // line that wraps and unwraps near the edge does not move the commands each time. Only an open fork in its own card's
    // head has a form; a card not laid out keeps its own. The words end where the head's flow does, or under the status
    // row, itself a float, on a card with no words yet.
    const bottom = (el) => (el?.getClientRects().length ? el.getBoundingClientRect().bottom : -Infinity);
    const banded = (I, root) => (!owns(I, root) || I.view !== 'fork' || I.compact || I.el?.parentElement !== root.summaryButtonEl ? false
        : I.el.getClientRects().length && root.summaryButtonEl.getClientRects().length
            ? bottom(I.el) - Math.max(bottom(root.summaryButtonEl), bottom(root.phaseEl?.closest('.chat-live-summary')))
                > (I.band || !I.team?.getClientRects().length ? 0 : I.team.getBoundingClientRect().height)
            : Boolean(I.band));
    function seat(I, root) {
        const own = owns(I, root), el = I.el, flows = own && I.beside && I.view === 'fork' && !I.compact;
        const placed = !own ? I.box.firstElementChild === el : flows ? el.nextElementSibling === root.titleEl
            : el.previousElementSibling === root.footEl;
        if (placed) return own;
        // A shown map that moves keeps the keyboard and the words its reader holds in it (chat_render_batch.js).
        const saved = el.isConnected ? keepSelection(document) : null;
        if (!own) I.box.prepend(el); else if (flows) root.titleEl.before(el); else root.footEl.after(el);
        if (saved) restoreSelection(document, el, saved);
        return own;
    }

    // The team's door, first of the root's commands (`Team N`, its caret turned while the list stands open); a card
    // whose row is gone (a Project took it) or an earlier episode's map keeps it in the map's own bar. It counts the
    // team the list would open: the whole tree from the root's fork, a lead's own team from its own. Who there needs
    // attention, folded too, stands beside the count: the owner's move, else a failure, by its mark; the team's states
    // are the door's description (its list says them again).
    function teamDoor(I, root, own) {
        const T = I.T, f = T.by.get(I.view === 'team' ? I.owner : I.forkOf) || T.root;
        const whole = I.view === 'team' ? I.whole : f === T.root, n = whole ? T.nodes.length - 1 : T.kids(f.id).length;
        const counts = teamCounts(whole ? T.below(T.root.id) : T.kids(f.id));
        const urgent = counts.find((c) => c.key === 'owner' || c.key === 'failed');
        const host = (own && ensureLiveActionsEl(root)) || I.bar;
        if (!I.team) {
            I.team = document.createElement('button');
            I.team.type = 'button';
            I.team.className = 'btn btn-default btn-sm ui-hit-area task-map-door';
            I.team.dataset.team = I.rootId;
            I.team.innerHTML = `<span></span><b></b>${statusMarkHtml()}<span class="ui-caret" aria-hidden="true"></span>`;
            I.team.addEventListener('click', (e) => { e.stopPropagation(); onTeam(I); });
            I.team.addEventListener('keydown', (e) => { if (e.key === 'Escape' && I.view === 'team') { e.preventDefault(); e.stopPropagation(); unwind(I); } });
        }
        if (I.team.parentElement !== host || host.firstElementChild !== I.team) {
            const had = document.activeElement === I.team;
            host.prepend(I.team);
            if (had) focusOn(I.team);
        }
        setHidden(I.bar, host !== I.bar);
        put(I.team.firstElementChild, tr('task.map.team', 'Team'));
        put(I.team.children[1], String(n));
        say(I.team, 'aria-label', fmt(n === 1 ? 'Team, {n} subagent' : 'Team, {n} subagents', { n }));
        paintStatusMark(I.team.children[2], urgent?.view);
        const states = counts.map((c) => c.words).join(', ');
        if (states) say(I.team, 'title', states); else I.team.removeAttribute('title');
        say(I.team, 'aria-expanded', String(I.view === 'team'));
        // The root's own team's door is a row of its card (Reply there is about the root); a lead's is a pick (MAP_PICK).
        if (I.team.dataset.kind !== (whole ? 'root' : 'team')) I.team.dataset.kind = whole ? 'root' : 'team';
    }

    // ---- the fork -----------------------------------------------------------------------------------------------------
    // A row's line under its name: a live member's state word and model, a settled one's model with its outcome said
    // first unless it is a plain Done (its chip's typed phase: Done with warnings says itself); the executor before the
    // model where two rows would read alike.
    function lineOf(n, twin) {
        const model = n.model || (n.live && n.harnessWords) || n.modelWords;
        const plain = !n.live && stateOf(n.view) === 'done' && n.phase === 'done';
        return [plain ? '' : n.word, twin && n.model && n.harnessName ? `${n.harnessName} · ${model}` : model].filter(Boolean);
    }
    function budsHtml(T, n) {
        const kids = T.kids(n.id);
        return kids.length ? `<span class="task-map-buds" aria-hidden="true"><span>${'<i class="task-map-bud"></i>'.repeat(Math.min(4, kids.length))}</span>${kids.length}</span>` : '';
    }
    // Read visibility only when ranking changed, before this paint writes. Scrolling itself is no reason to reorder.
    function forkAway(I) {
        if (!I.el || I.el.hidden || I.page.hidden || I.flying || I.focusTo) return false;
        const reader = readerAt();
        if (reader && (I.el.contains(reader) || I.team?.contains(reader))) return false;
        const feed = I.feed?.contains(I.el) ? I.feed : scrollerOf(I.el);
        if (!feed) return false;
        const box = I.el.getBoundingClientRect(), view = feed.getBoundingClientRect();
        return box.bottom > box.top && view.bottom > view.top && (box.bottom <= view.top || box.top >= view.bottom);
    }
    function forkRows(I, fork, how, previous) {
        const T = I.T, group = T.kids(fork.id);
        const kept = I.held?.owner === fork.id ? I.held : null;
        const rerank = kept && how.kind === 'live' && frontChanged(previous, T, fork.id, I.sel) && forkAway(I);
        const shown = front(T, group, I.sel, rerank ? null : kept?.ids);
        I.held = { owner: fork.id, ids: shown.map((n) => n.id) };
        return shown;
    }
    function paintFork(I, sel, f, shown) {
        const T = I.T, home = sel === T.root, par = T.up(sel);
        // The way up: Back, the root where the reader is two steps from it, the parent where it is not the root.
        setHidden(I.head, home);
        if (!home) {
            const deep = Boolean(par && par !== T.root);
            say(I.back, 'aria-label', tr('task.map.back', 'Back')); say(I.back, 'title', tr('task.map.back', 'Back'));
            setHidden(I.up, !(deep || I.trail.length > 1));
            put(I.up, tr('task.map.root', 'Root'));
            say(I.up, 'aria-label', fmt('Go to {name}', { name: nameOf(T, T.root) }));
            setHidden(I.parent, !deep);
            if (deep) { put(I.parent.lastElementChild, par.name); say(I.parent, 'aria-label', fmt('Go to {name}', { name: par.name })); }
        }
        // A lead picked names itself over its own fork; a leaf's fork is its parent's, which its way up names.
        setHidden(I.lead, home || f !== sel);
        if (!I.lead.hidden) put(I.lead, sel.name);
        // The centre: the team's own token. Where the reader stands on it, it opens the team's list; else it picks its lead.
        const current = f === sel, hubKey = `${f.id}|${current ? 1 : 0}|${f.sig}|${T.kids(f.id).length}`;
        if (I.hub.dataset.sig !== hubKey) {
            I.hub.innerHTML = tokenHtml(f, false);
            I.hub.dataset.sig = hubKey;
        }
        I.hub.toggleAttribute('data-current', current);
        if (current) {
            if (I.hub.dataset.hub !== f.id) I.hub.dataset.hub = f.id;
            if (I.hub.dataset.member != null) delete I.hub.dataset.member;
            say(I.hub, 'aria-label', fmt('Open team of {name}', { name: nameOf(T, f) }));
            I.hub.removeAttribute('aria-pressed');
        } else {
            if (I.hub.dataset.member !== f.id) I.hub.dataset.member = f.id;
            if (I.hub.dataset.hub != null) delete I.hub.dataset.hub;
            say(I.hub, 'aria-label', [f === T.root ? fmt('Root: {name}', { name: nameOf(T, f) }) : f.name, memberLine(f, T, true)].filter(Boolean).join(' — '));
            say(I.hub, 'aria-pressed', 'false');
        }
        // The root's own token is its card's (Reply there is about the root); any other centre is a pick (MAP_PICK).
        const kind = f === T.root ? 'root' : current ? 'hub' : 'member';
        if (I.hub.dataset.kind !== kind) I.hub.dataset.kind = kind;
        say(I.fork, 'aria-label', f === T.root ? tr('task.map.label', 'Subagent map') : fmt('Team of {name}', { name: f.name }));
        // The rows: what stood keeps its place while the reader may see it; the chosen member always stands.
        const lines = shown.map((n) => lineOf(n, false).join(' · ')), seen = new Map();
        shown.forEach((n, i) => { const k = `${n.name}|${lines[i]}`; seen.set(k, (seen.get(k) || 0) + 1); });
        let at = I.rows.firstElementChild;
        const keep = new Set();
        shown.forEach((n, i) => {
            let b = I.rowEls.get(n.id);
            if (!b) {
                b = document.createElement('button');
                b.type = 'button'; b.className = 'task-map-row'; b.dataset.member = n.id; b.dataset.kind = 'member';
                I.rowEls.set(n.id, b);
            }
            keep.add(n.id);
            const line = lineOf(n, seen.get(`${n.name}|${lines[i]}`) > 1);
            const kids = T.kids(n.id), sig = [n.sig, n.name, line.join(' · '), kids.map((k) => `${k.view.shape}.${k.view.hue}`).join(',')].join('|');
            if (b.dataset.sig !== sig) {
                b.innerHTML = `${tokenHtml(n)}<span class="task-map-words"><span class="task-map-name">${escapeHtmlText(n.name)}</span>`
                    + `${metaHtml(line)}</span>${budsHtml(T, n)}`;
                // Buds: the first members of its own team by their marks (status_mark.js paints them, standing at rest too).
                const buds = b.querySelectorAll('.task-map-bud');
                front(T, kids).forEach((k, j) => paintStatusMark(buds[j], k.view, { stands: true }));
                b.dataset.sig = sig;
                say(b, 'aria-label', [n.name, memberLine(n, T, true)].filter(Boolean).join(' — '));
            }
            say(b, 'aria-pressed', String(n.id === I.sel));
            if (at !== b) I.rows.insertBefore(b, at); else at = at.nextElementSibling;
        });
        for (const [id, b] of I.rowEls) {
            if (keep.has(id)) continue;
            if (b === document.activeElement) I.focusTo = I.focusTo || (I.rowEls.has(I.sel) && keep.has(I.sel) ? `f:${I.sel}` : 'hub');
            b.remove(); I.rowEls.delete(id);
        }
        if (I.lit && !keep.has(I.lit)) I.lit = '';
    }

    // The curves, from the centre token to each row's, in the fork's own pixels (a scaled card is undone): computed in
    // a read, drawn in its write; the pressed row's curve is lit, and the one under a pointer or the keyboard.
    function wiresOf(I) {
        if (!I.el || I.page.hidden || !I.hub.firstElementChild) return '';
        const box = I.fork.getBoundingClientRect(), k = I.fork.offsetWidth ? box.width / I.fork.offsetWidth || 1 : 1;
        const mid = (el) => { const r = el.getBoundingClientRect(); return { x: (r.left + r.width / 2 - box.left) / k, y: (r.top + r.height / 2 - box.top) / k }; };
        const a = mid(I.hub.firstElementChild);
        return [...I.rows.children].map((b) => {
            const t = b.firstElementChild;
            return t ? `<path data-for="${escapeHtmlAttr(b.dataset.member)}" d="${forkPath(a, mid(t))}"></path>` : '';
        }).join('');
    }
    function drawWires(I, html) {
        if (!I.el) return;
        if (I.wiresHtml !== html) { I.wires.innerHTML = html; I.wiresHtml = html; }
        light(I, I.lit);
    }
    function light(I, id) {
        if (!I.el) return;
        I.lit = id || '';
        for (const p of I.wires.children) p.toggleAttribute('data-lit', p.dataset.for === I.sel || p.dataset.for === I.lit);
    }

    // ---- motion ---------------------------------------------------------------------------------------------------------
    // Where each token of the fork stands before a gesture's write, by its member (`data-key`), in the page's pixels.
    function rectsOf(I) {
        const out = new Map();
        if (!I.el || I.page.hidden) return out;
        for (const t of I.page.querySelectorAll('.task-map-fork .task-map-token[data-key]')) out.set(t.dataset.key, t.getBoundingClientRect());
        return out;
    }
    function stopMotion(I) {
        cancelFrame(I.frame); I.frame = 0;
        (I.anims || []).forEach((a) => { try { a.cancel(); } catch { /* gone with its element */ } });
        I.anims = []; I.flying = false;
    }
    // A gesture's landing, once its write is laid out: a member's token travels from where it stood, a newcomer to the
    // fork enters beside its curve, the fork comes in from a breath of its opacity; the curves follow every frame.
    function land(I, how, after) {
        stopMotion(I);
        // The keyboard the write took off the map (its row gone with the fork it stood in) stands at once where the
        // landing puts it, so a key pressed while the map still moves goes on from there.
        const a = document.activeElement;
        if (how.onMap && I.focusTo && (!a || a === document.body)) focusLanding(I, control(I, I.focusTo));
        const done = () => { I.flying = false; drawWires(I, wiresOf(I)); arrive(I, how); };
        const before = how.before;
        if (!before || !after || reducedMotion() || typeof Element === 'undefined' || !Element.prototype.animate) { done(); return; }
        const s = sheet(), anims = [];
        let n = 0;
        for (const t of I.page.querySelectorAll('.task-map-fork .task-map-token[data-key]')) {
            const r1 = after.get(t.dataset.key), r0 = before.get(t.dataset.key);
            if (!r1) continue;
            if (r0) {
                const dx = (r0.left + r0.width / 2) - (r1.left + r1.width / 2), dy = (r0.top + r0.height / 2) - (r1.top + r1.height / 2);
                if (Math.abs(dx) + Math.abs(dy) < 0.5 && Math.abs(r0.width - r1.width) < 0.5) continue;
                anims.push(t.animate([{ transform: `translate(${dx}px, ${dy}px) scale(${(r0.width / (r1.width || 1)).toFixed(3)})` }, { transform: 'none' }],
                    { duration: s.open, easing: s.spec }));
            } else if (t.parentElement?.classList.contains('task-map-row')) {
                anims.push(t.animate([{ transform: 'translateX(-12px) scale(0.8)', opacity: 0 }, { transform: 'none', opacity: 1 }],
                    { duration: ENTER, delay: Math.min(n++, 8) * STAGGER, easing: s.spec, fill: 'backwards' }));
            }
        }
        if (how.fresh) anims.push((I.view === 'team' ? I.roster.el : I.page).animate([{ opacity: 0.45 }, { opacity: 1 }], { duration: s.fade, easing: s.spec }));
        if (!anims.length) { done(); return; }
        I.anims = anims; I.flying = true;
        const frame = () => { if (!I.flying) return; drawWires(I, wiresOf(I)); I.frame = requestAnimationFrame(frame); };
        I.frame = requestAnimationFrame(frame);
        Promise.all(anims.map((a) => a.finished)).then(() => { if (I.anims === anims) { I.anims = []; cancelFrame(I.frame); done(); } }, () => {});
    }
    // Where the gesture lands, once its motion has: the keyboard on what the reader moved to, unless they went on
    // meanwhile; and after a move to something new (a member picked, a list opened), the member's own card or the list's
    // first row comes up from under the composer (bringUp). A way back keeps the place it gave back.
    function arrive(I, how) {
        const key = I.focusTo, el = key ? control(I, key) : null, now = document.activeElement, words = wordsAt();
        I.focusTo = '';
        const chose = Boolean(words) && !(how.wordsWas && words.every((v, i) => v === how.wordsWas[i]));
        const moved = chose || (how.focusWas && now && now !== document.body && now !== how.focusWas && now !== el);
        if (el && el.isConnected && !moved) focusLanding(I, el);
        // The feed moves once the reading owner's write has kept the card (a landing with nothing to move, under reduced
        // motion or none travelling, arrives inside that write, whose restore would take the move back), and only for
        // the reader's newest move.
        if (how.reveal) queueMicrotask(() => {
            if (I.disposed || !I.el || how.pickedAt !== I.pickedAt) return;
            if (I.view === 'team') bringUp(I, I.roster.first());
            else if (I.sel !== I.rootId) {
                const card = [...I.box.querySelectorAll('.chat-live-card[data-map-place="plate"]')].find((c) => c.dataset.taskId === I.sel);
                bringUp(I, card?.querySelector(':scope > .chat-live-summary-button'));
            }
        });
    }
    // What the reader moved to that lies past the feed's reading floor (the composer floats over its foot; the floor is
    // its scroll padding, style.css) comes up into view, the feed moving the least it can; what stands in view stays.
    function bringUp(I, el) {
        const feed = I.feed || scrollerOf(I.el);
        if (!feed || !el?.isConnected) return;
        const by = el.getBoundingClientRect().bottom - feed.getBoundingClientRect().bottom + (parseFloat(getComputedStyle(feed).scrollPaddingBottom) || 0);
        // Never `scrollBy`: under a page zoom WebKit moves the screen by the unzoomed way (chat_reading_position.js).
        if (by > 0.5) feed.scrollTo({ top: feed.scrollTop + by, behavior: reducedMotion() ? 'auto' : 'smooth' });
    }

    // ---- the reader's moves -------------------------------------------------------------------------------------------
    // A control by its key (`hub`, `team`, `back`, `root`, `parent`, `f:<id>` a fork row, or the list's own:
    // task_map_roster.js), and back.
    function control(I, key) {
        // A folded fork's old row can still be mounted, but its Team door is the only visible landing.
        if (key === 'team' || I.compact) return I.team;
        if (key === 'hub') return I.page.hidden ? I.team : I.hub;
        if (key === 'back') return I.view === 'team' ? I.roster.control('back') : I.back;
        if (key === 'root') return I.up.hidden ? I.hub : I.up;
        if (key === 'parent') return I.parent.hidden ? I.hub : I.parent;
        if (key.startsWith('f:')) {
            const id = key.slice(2);
            if (I.view === 'team') return I.roster.control(`r:${id}`) || I.roster.start();
            return I.rowEls.get(id) || (I.hub.dataset.hub === id || I.hub.dataset.member === id ? I.hub : null) || control(I, 'hub');
        }
        return I.roster.control(key) || (I.view === 'team' ? I.roster.start() : I.hub);
    }
    function keyOf(I, node) {
        if (!node || !I.el) return '';
        if (node === I.team) return 'team';
        if (!I.el.contains(node)) return '';
        if (I.roster.el.contains(node)) return I.roster.keyOf(node);
        if (node === I.hub) return 'hub';
        if (node.closest('.task-map-row')) return `f:${node.closest('.task-map-row').dataset.member}`;
        return node === I.up ? 'root' : node === I.parent ? 'parent' : node.closest('[data-back]') ? 'back' : '';
    }
    // The control the reader lands on with a member: its own fork's centre where it leads a team, else its row.
    const selKey = (I) => (I.T && I.T.kids(I.sel).length ? 'hub' : `f:${I.sel}`);

    // Where the reader stood: what they read, the list's words and scroll, and the control the move left from (`from`,
    // the row or door pressed, the field Enter was pressed in), which a press in Safari does not focus; the keyboard's
    // own place where the move did not come from the map (a landing, a key elsewhere).
    function snapshot(I, from = null) {
        const by = from && (from === I.team || I.el?.contains(from)) ? from : document.activeElement;
        const list = I.view === 'team' ? I.roster.state(by) : { query: '', at: 0 };
        return { sel: I.sel, view: I.view, whole: I.whole, owner: I.owner, query: list.query, at: list.at, mode: I.mode,
            forkOf: I.forkOf, focus: keyOf(I, by), top: holder(I).getBoundingClientRect().top };
    }
    // What stands still through a gesture: the work card the map stands in (its root's own card; for an earlier
    // episode, the container it heads in its successor's history). The map itself moves inside it, beside the root's
    // words for a wide card's fork and under its foot for the Team list, so it is no bookmark
    // (chat_reading_position.js mutate).
    function holder(I) {
        const root = records.get(I.rootId);
        return owns(I, root) ? root.root : I.box;
    }
    // One gesture's write: what the reader held before it (the keyboard, on the map or elsewhere, and words selected),
    // then the change drawn, its card kept where it stands; `fork` the team a way back draws again, `top` the card's
    // drawn top where the reader stood before the move a way back undoes (they may have scrolled since).
    function gesture(I, fresh = false, fork = '', top = NaN, reveal = false) {
        const a = document.activeElement;
        const how = { kind: 'gesture', fresh, fork, reveal, pickedAt: I.pickedAt, focusWas: a, onMap: Boolean(a && (I.el?.contains(a) || a === I.team)),
            wordsWas: wordsAt(), before: reducedMotion() ? null : rectsOf(I) };
        claim();
        write(() => render(I, how), { keep: holder(I), ...(Number.isFinite(top) ? { keepViewportTop: top } : {}) });
    }
    // The team a view draws: its list's, or its fork's (`fork` kept, else the member's own team or its parent's).
    const drawn = (I, fork = '') => (I.view === 'team' ? I.owner : fork || teamOwner(I.T, I.T.by.get(I.sel) || I.T.root).id);
    function go(I, change, focus = '', from = null) {
        if (!I.T || I.disposed) return;
        const was = { view: I.view, owner: I.view === 'team' ? I.owner : I.forkOf };
        I.trail.push(snapshot(I, from));
        if (I.trail.length > 64) I.trail.shift();
        Object.assign(I, { query: '', at: 0 }, change, { mode: 'open', pickedAt: ++picks });
        I.focusTo = focus || (I.view === 'team' ? '' : selKey(I));
        gesture(I, was.view !== I.view || was.owner !== drawn(I), '', NaN, true);
        if (I.view === 'team' && !focus) focusOn(I.roster.start());
    }
    // Back: where the reader was before their last move, or, with nothing kept, a level up; `home` the root's own fork.
    function unwind(I, home = false) {
        if (!I.T || I.disposed) return;
        const T = I.T, was = { view: I.view, owner: I.view === 'team' ? I.owner : I.forkOf };
        let s = home ? null : I.trail.pop();
        while (s && !T.by.has(s.sel)) s = I.trail.pop();
        const first = home ? I.trail[0] : null;
        if (home) {
            I.trail = [];
            Object.assign(I, { sel: I.rootId, view: 'fork', whole: false, owner: '', query: '', at: 0 });
            I.focusTo = 'hub';
        } else if (s) {
            Object.assign(I, { sel: s.sel, view: s.view, whole: s.whole, owner: s.owner, query: s.query, at: s.at, mode: s.mode });
            I.focusTo = s.focus || (s.view === 'team' ? '' : selKey(I));
        } else if (I.view === 'team') {
            Object.assign(I, { view: 'fork' });
            I.focusTo = selKey(I);
        } else {
            const up = T.up(T.by.get(I.sel));
            Object.assign(I, { sel: up ? up.id : I.rootId });
            I.focusTo = selKey(I);
        }
        // Home, or up to it with no earlier place kept: a settled tree folds behind its door again (render keeps a live
        // one and an opened card's open), whatever opened it (a map that took in another's pick included).
        if (!s && I.sel === I.rootId && I.view === 'fork') I.mode = 'auto';
        I.pickedAt = ++picks;
        const fork = s?.view === 'fork' ? s.forkOf || '' : '';
        // A list with no control kept starts where a fresh one does; decided before the write, whose landing may come at
        // once (reduced motion) and put the keyboard on the kept control already.
        const start = I.view === 'team' && !I.focusTo;
        gesture(I, was.view !== I.view || was.owner !== drawn(I, fork), fork, (s || first)?.top);
        if (start) focusOn(I.roster.start());
    }
    // A member pressed (`from` the control pressed): picked; pressed again where it is read, the reader's step back,
    // unless it came to lead a team the fork does not draw yet, which it opens; the root goes home.
    function pick(I, id, from = null) {
        if (!id || !I.T?.by.has(id)) return;
        if (id === I.rootId) { unwind(I, true); return; }
        if (id === I.sel && I.view !== 'team' && (I.forkOf === id || !I.T.kids(id).length)) { unwind(I); return; }
        go(I, { sel: id, view: 'fork' }, '', from);
    }
    function onTeam(I) {
        if (!I.T || I.disposed) return;
        if (I.view === 'team') { unwind(I); return; }
        const f = I.T.by.get(I.forkOf) || I.T.root;
        go(I, { view: 'team', owner: f.id, whole: f === I.T.root }, '', I.team);
    }
    function onRoster(I, kind, value, from) {
        if (kind === 'back') unwind(I);
        else if (kind === 'all') go(I, { view: 'team', owner: I.rootId, whole: true }, '', from);
        else if (kind === 'pick') pick(I, value, from);
    }
    function onClick(I, ev) {
        const t = ev.target;
        if (!t?.closest || I.roster.el.contains(t)) return;   // the list answers its own presses (onRoster)
        const b = t.closest('[data-back], [data-root], [data-parent], [data-hub], [data-member]');
        if (!b || !I.el.contains(b) || !I.T) return;
        if (b.hasAttribute('data-back')) unwind(I);
        else if (b.hasAttribute('data-root')) unwind(I, true);
        else if (b.hasAttribute('data-parent')) pick(I, I.T.up(I.T.by.get(I.sel))?.id, b);
        else if (b.dataset.hub) { const f = I.T.by.get(b.dataset.hub); if (f) go(I, { view: 'team', owner: f.id, whole: f === I.T.root }, '', b); }
        else pick(I, b.dataset.member, b);
    }
    function onKeys(I, ev) {
        // A key that confirms or dismisses an input method's composition (the list's field) is the field's, not a move.
        if (ev.metaKey || ev.ctrlKey || ev.altKey || ev.isComposing || ev.keyCode === 229 || !I.T) return;
        if (ev.key === 'Escape') {
            if (I.view === 'team' || I.sel !== I.rootId || I.trail.length) { ev.preventDefault(); ev.stopPropagation(); unwind(I); }
            return;
        }
        // The arrows walk the fork's rows and its centre; they only move the keyboard, a press picks.
        const rows = [...I.rows.children], i = rows.indexOf(ev.target.closest?.('.task-map-row'));
        const to = ev.target === I.hub ? { ArrowRight: rows.find((b) => b.getAttribute('aria-pressed') === 'true') || rows[0] }[ev.key]
            : i < 0 ? null : { ArrowDown: rows[i + 1], ArrowUp: rows[i - 1], ArrowLeft: I.hub, Home: rows[0], End: rows[rows.length - 1] }[ev.key];
        if (!to) return;
        ev.preventDefault();
        focusOn(to);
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
         *  ancestor selected; Back returns to where the reader was. */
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
                const moved = I.sel !== id || I.view !== 'fork' || card.dataset.mapPlace !== 'plate';
                if (moved && I.T) { I.trail.push(snapshot(I)); if (I.trail.length > 64) I.trail.shift(); }
                Object.assign(I, { sel: id, view: 'fork', mode: 'open', pickedAt: ++picks });
                if (moved) write(() => render(I, { kind: 'jump' }));
            }
            return deck(node) || node || null;
        },
        /** A card a late parent takes in (chat.js): `put()` moves it there. The map it carried as a root lets go at once,
         *  its reader's pick and keyboard (the move itself takes the focus away) read on by the map that takes it in.
         *  Where the reader is, the keyboard or else the words they selected, is their newest place: in the moving cards
         *  (this one or a member under it) that map reads the card holding it; in that map itself, its controls or the
         *  card it reads, it reads on what it reads, whatever the moving map picked. The focus, caret and selection in
         *  the moving cards stand again once that map has placed them (chat_render_batch.js), only in a mounted place:
         *  chat.js (takeIn) stands a parent not shown yet before it takes a shown card in. */
        moved(record, put = () => {}) {
            const I = record?.isSubagent && !destroyed ? instances.get(record.subagentsEl) : null;
            const a = document.activeElement;
            const place = destroyed ? null : readerAt();
            const inMap = I?.el?.contains(place) || I?.team?.contains(place);
            const at = !inMap && record?.root?.contains(place) ? place.closest('.chat-live-card.subagent')?.dataset.taskId : '';
            // Across maps the centre's member may stand in a row, not at the receiving fork's centre.
            const focus = inMap ? (a === I.hub ? `f:${I.forkOf}` : keyOf(I, a)) : '';
            // Returning to an open list or fork is a newer place than either map's last pick, even without a new press.
            const held = at ? { sel: at, pickedAt: ++picks } : I ? { sel: I.sel, pickedAt: inMap ? ++picks : I.pickedAt,
                focus, list: listOf(I) } : undefined;
            // Keep the fork and its visible rows when reading on at the same member. The old root itself joins as a row.
            if (I?.view === 'fork' && held.sel === I.sel && I.sel !== I.rootId && I.held?.owner === I.forkOf) {
                held.fork = I.held;
            }
            const saved = record?.root?.isConnected ? keepSelection(document) : null;
            put();
            const J = destroyed ? null : holderOf(record?.root);
            // That map's own place: its cards, its fork or list (in its root's card) and its Team door.
            const reads = J && [J.box, J.el, J.team].some((part) => part?.contains(place));
            if (reads && !inMap && !record.root.contains(place)) J.pickedAt = ++picks;
            if (I) release(I, held);
            else if (held && J) takeIn(J, held);
            if (saved) restoreSelection(document, record.root, saved);
        },
        /** A card chat.js forgets: the map it carried, with its observers, goes with it. */
        release(record) {
            waiting.delete(record?.groupId);
            const I = instances.get(record?.subagentsEl);
            if (I) release(I);
        },
        /** The room is covered or left: a pointer's light on a row goes out with it (the list is the card's own page). */
        closeLists() {
            letGo();
            for (const I of instances.values()) if (I.el && !I.disposed) light(I, '');
        },
        /** The reader's language changed (chat.js handleHistoryLanguage): the maps' own words are said again where they
         *  stand, nothing laid out anew and the selection kept. Members' names are their authors' and stay. */
        retranslate() {
            for (const I of instances.values()) {
                if (!I.el || I.disposed) continue;
                I.rowEls.forEach((b) => { delete b.dataset.sig; });
                delete I.hub.dataset.sig;
                I.roster.retranslate();
                paintConvertDoor(records.get(I.rootId));   // its root's glyph door is named in words too (work_portal.js)
                schedule(I, 'live');
            }
        },
        dispose() {
            letGo();
            destroyed = true;
            feed?.removeEventListener?.('pointerdown', pressing, true);
            waiting.clear();
            for (const I of [...instances.values()]) release(I);
        },
    };
}
