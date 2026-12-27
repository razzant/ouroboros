/**
 * The subagent map (docs/DESIGN.md §5 "The subagent map"): the A2 fork, drawn in a
 * root work's card over its real helper cards. Beside the root's words, which flow around it (under its foot on a
 * narrow card), its team forks from the team's centre token in thin curves to at most four rows, a larger team's last
 * one standing for everyone it does not name. The member the reader picks is read in its own card, the one record with
 * its Details, Reviews, Reply and controls, which takes the place of the root's words (task_map_face.js): the map stays
 * the root's and stands still, only the card it is inserted in changes (`shown`, `seat`). `‹`, Escape, the same row and
 * the centre bring the root's own words back. The fork is always the team the member read stands in, so a lead pressed
 * moves nothing either: its own team opens from `Team N` on its card. An earlier episode's map stands over its team in
 * its successor's history: the member is read under it there, and Back, Root and its parent lead up.
 * The team's door, `Team N` first among the commands, opens its list in place of the fork at the card's whole width
 * (task_map_roster.js); the way back keeps the list's field, scroll and keyboard.
 *
 * The map owns places and drawing only: what a member says is read from its own record (task_map_facts.js), which
 * members stand and how a curve runs from the pure parts (task_map_layout.js), and a row is written by task_map_rows.js:
 * words that change alone go straight into it (`sayRows`). Every card stays in the DOM where
 * chat.js keeps it, so counting, hydration and completion read every member whatever is in view. A member card's place
 * (`data-map-place`): `plate` the selected one; `path` its ancestors below the root, which give their place to it
 * (style.css); `off` everyone else.
 *
 * A press on a member picks it and offers nothing else: the row menu and the swipe to Reply (chat_row_menu.js
 * `MAP_PICK`) take neither it nor the way back for its root's card. A pick is the reader's own move: the reading owner
 * keeps the map where it was pressed, even at the live edge (`claim`), until ↓ follows again; a card is never lower for
 * it than its reader left it (`floor`).
 *
 * Motion answers a gesture only: a member's token travels to where it stands next and a fork's newcomers enter beside
 * their curves, by position, opacity and a small scale on --ease-sheet (element animations, never a style write); a
 * height lands at once inside the reading owner's write (`write`). A background change rewrites in place: the fork keeps
 * the team it draws and its rows their places while their reader can see them, and states change on them. A settled
 * tree whose root is closed waits behind its Team door; the reader's own opening holds until their next gesture.
 */
import { front, frontChanged, forkPath, inTeamOrder, mapTree, rowsFor, teamOwner } from './task_map_layout.js';
import { factsOf, memberLine, teamCounts, tokenHtml, urgentOf, wordsOf } from './task_map_facts.js';
import { createRoster } from './task_map_roster.js';
import { createRows, rowKey } from './task_map_rows.js';
import { createFaces, selected } from './task_map_face.js';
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
import { escapeHtmlAttr } from './utils.js';

export { keepKeyboard } from './task_map_face.js';

const WATCHED = ['data-finished', 'data-expanded', 'data-subagent', 'data-subagent-role', 'data-phase', 'data-shape', 'data-hue', 'hidden',
    'aria-label',   // a chip's accessible words (task_phase_chip.js): the owner's move is said there
    'aria-expanded'];   // a popup's trigger: its popup closing lets go of the card (pressed)
// The parts of a card a token says: its chip, its name, its facts and its model's own row (card_model.js); and the line
// its row says, whose change alone is no paint (sayRows).
const SAID = '.chat-live-phase, .chat-live-title, .chat-live-meta, .chat-live-model';
const SPOKEN = '.chat-live-activity';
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
 * again may need (settled_card.js); `onFaceOpen(record)` a member just picked, whose card now shows in its root's place
 * (chat.js asks for what it says there), or null as the root's own words come back; `teamOf(id)` the ids of a card's own team in its order, those with no card here too;
 * `surface(node)` what else a navigation landing on `node` opens (a tucked deck);
 * `disclose(record)` the reader's own opening of a folded card (a member a landing lies inside, or the successor whose
 * history holds an earlier episode's team); `agentModel(record)` the model its card's line reads; `feed` its own feed,
 * where a press on a card is taken.
 */
export function createTaskMaps({ records, write = (fn) => fn(), claim = () => {}, hydrate = () => {}, onFaceOpen = () => {}, surface: deck = () => null,
    disclose = () => {}, agentModel = (r) => r?.agentModel || '', teamOf = () => [], feed = null }) {
    const { owns, show, hold, under, stand, grown, room, flowing, banded, seat } = createFaces({ records, onFaceOpen,
        onBack: (I, back) => unwind(I, { step: true, from: back }) });
    const instances = new Map();   // root container → its map
    const waiting = new Map();     // a released map's pick by its root's id, until a map takes that card in (release)
    let destroyed = false, picks = 0;   // picks: the order of the reader's picks, so a map taken in keeps the newest

    // ---- members: the real cards under a root, each team in its own order --------------------------------------------
    function collect(I) {
        const out = [], seen = new Set();
        const walk = (box, parentId, depth) => {
            if (!box || depth > 64) return;
            for (const card of inTeamOrder(Array.from(box.children).filter(isSubagentCard), teamOf(parentId), (c) => c.dataset.taskId)) {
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
            + '<button type="button" class="task-map-lead ui-hit-area" data-kind="nav" hidden></button><div class="task-map-fork" role="group">'
            + '<svg class="task-map-wires" aria-hidden="true" focusable="false"></svg>'
            + '<button type="button" class="task-map-hub" data-kind="root"></button><div class="task-map-rows"></div></div></div>';
        const q = (s) => el.querySelector(s);
        const roster = createRoster({ act: (kind, value, from) => onRoster(I, kind, value, from), reveal: (row) => bringUp(I, row) });
        el.append(roster.el);
        Object.assign(I, { el, bar: q('.task-map-bar'), page: q('.task-map-page'), head: q('.task-map-head'), back: q('.task-map-head > [data-back]'),
            up: q('[data-root]'), parent: q('[data-parent]'), lead: q('.task-map-lead'), fork: q('.task-map-fork'), wires: q('.task-map-wires'),
            hub: q('.task-map-hub'), rows: createRows(q('.task-map-rows')), roster, lit: '' });
        el.addEventListener('click', (e) => onClick(I, e));
        el.addEventListener('keydown', (e) => onKeys(I, e));
        I.box.addEventListener('keydown', I.onEscape = (e) => onEscape(I, e));
        I.box.addEventListener('click', I.onPress = (e) => onPress(I, e));
        // A pointer over a row (not a finger) and the keyboard on one light its curve, as the pressed row's is lit. A row that
        // only keeps the focus for the next key after a press elsewhere (`‹`) does not: nobody points at it.
        const typed = (at) => (I.rows.el.contains(at) && at.matches(':focus-visible') ? rowKey(at) : '');
        el.addEventListener('pointerover', (e) => { if (e.pointerType !== 'touch') light(I, rowKey(e.target)); });
        el.addEventListener('pointerleave', () => light(I, typed(document.activeElement)));
        el.addEventListener('focusin', (e) => light(I, typed(e.target)));
        el.addEventListener('focusout', (e) => { if (!I.rows.el.contains(e.relatedTarget)) light(I, ''); });
        if (globalThis.ResizeObserver) {
            // The curves follow the fork's own size (a card that grows, a wrap of a row's words); a motion draws its own. A
            // card that crossed the width where its words flow around the fork takes the map's other seat on its next frame,
            // words or a fork whose heights cross where the band stands beside it its other form: a write inside this
            // delivery would resize what other observers watch, and a held press holds it (schedule).
            I.ro = new ResizeObserver((seen) => {
                const flows = flowing(I);
                if (flows !== I.beside || (flows && banded(I) !== I.band)) { I.beside = flows; schedule(I, 'live'); }
                else if (I.floor && I.floor.on !== (I.floor.width === I.observed.root.clientWidth)) schedule(I, 'live');
                else if (!I.flying && seen.some((e) => e.target === I.fork)) drawWires(I, wiresOf(I));
            });
            for (const part of [I.fork, I.shown?.summaryButtonEl]) if (part) I.ro.observe(part);
        }
    }

    function unmount(I, root = records.get(I.rootId)) {
        stopMotion(I);
        show(I, root, null);
        room(I);
        I.ro?.disconnect(); I.ro = null;
        I.box.removeEventListener('keydown', I.onEscape);
        I.box.removeEventListener('click', I.onPress);
        if (root?.root) { delete root.root.dataset.band; root.root.style.minHeight = ''; }
        I.roster?.dispose();
        I.el?.remove();
        I.team?.remove();
        // What the gone nodes held goes with them: a map mounted again draws its list and curves anew.
        Object.assign(I, { el: null, team: null, rows: null, held: null, listed: '', wiresHtml: '', band: false, floor: null, atHome: false });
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
        if (held.fork) J.held = held.fork;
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
        show(I, records.get(I.rootId), null);   // the member read has its own form again before another map shows it
        const J = destroyed ? null : holderOf(I.box);
        unmount(I);   // first: the card it stood in may be the very one that map shows, whose layout it then writes
        if (J) takeIn(J, held);
        else if (!destroyed && held.pickedAt && I.box.closest('.chat-live-card.subagent')) {
            waiting.set(I.rootId, held);
        }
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

    const spoken = (m) => Boolean((m.target.nodeType === 1 ? m.target : m.target.parentElement)?.closest?.(SPOKEN));
    // A member's words changed: its row says them where it stands, at once and under a hold too, for no box depends on
    // them. An ending waits for its paint, which says how it ended.
    function sayRows(I) {
        I.rows?.speak((id) => {
            const n = I.T.by.get(id), record = records.get(id);
            return n && record && n.live === (record.root?.dataset.finished !== '1') ? Object.assign(n, wordsOf(record)) : null;
        });
    }

    function observe(I, root) {
        I.mo?.disconnect();
        I.observed = root;
        if (typeof MutationObserver !== 'function') return;
        I.mo = new MutationObserver((list) => {
            if (list.some((m) => relevant(I, m))) schedule(I, 'live');
            if (list.some(spoken)) sayRows(I);
        });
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
                mode: 'auto', pickedAt: 0, held: null, shown: null, floor: null, el: null, placed: new Set(), tick: 0, want: null, beside: false };
            instances.set(box, I);
        }
        if (I.observed !== record) observe(I, record);
        // The map owns its members' visibility from their arrival, before its first paint: a card it has not placed is
        // not shown, so nothing hidden is read for it (settled_card.js reads only what the reader sees).
        if (box.dataset.map !== '1') box.dataset.map = '1';
        // Every frame of a member comes by here. What it changes in a card the map holds asks for its paint, or its words,
        // by itself (observe): news here is a card not placed yet, or its box elsewhere than at the last paint.
        const moved = I.home !== box.parentElement;
        if (Array.from(box.children).some((card) => isSubagentCard(card) && (moved || !I.placed.has(card)))) schedule(I, 'live');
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
        I.home = I.box.parentElement;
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
        const previous = I.T, T = (I.T = mapTree(list, rootFacts.name, teamOf));
        // A namesake reads apart by its number wherever the map names it, the first keeping its name (mapTree twin).
        for (const n of T.nodes) {
            const k = T.twin(n.id), own = n.name;
            if (k) n.tail = (n.name = fmt('{name} ({n})', { name: own, n: k })).slice(own.length);
        }
        // A member gone takes the reader to the nearest one still standing above it; a list's owner gone, to the root's.
        if (!T.reached.has(I.sel)) I.sel = I.selParent && T.reached.has(I.selParent) ? I.selParent : I.rootId;
        const lostTeam = I.view === 'team' && !I.whole && !T.kids(I.owner).length;
        const widenList = lostTeam && I.listed === `${I.owner}|0`;
        if (lostTeam) Object.assign(I, { owner: I.rootId, whole: true });
        const sel = T.by.get(I.sel);
        I.selParent = T.up(sel)?.id || null;
        const fork = teamOwner(T, sel);
        I.forkOf = fork.id;
        I.settled = !rootFacts.live && !list.some((n) => n.live);
        I.compact = I.settled && I.mode === 'auto' && I.view !== 'team' && root.root?.dataset.expanded !== '1';
        const rows = !I.compact && I.view === 'fork' ? forkRows(I, fork, how, previous) : null;
        const own = owns(I, root), card = own && rows && sel !== T.root ? records.get(I.sel) : root;
        hold(I, root, card, own && Boolean(rows) && sel === T.root);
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
        show(I, root, card);
        seat(I, root, card);
        const state = I.compact ? 'fold' : I.view === 'team' ? 'team' : 'fork';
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
        teamDoor(I, root, card, own);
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
        if (rows) paintFork(I, sel, fork, rows, own);
        if (hides) focusOn(I.team);
        const before = how.before;
        const lay = (reseat, stood = false) => measure(() => {
            if (!I.feed?.contains(I.el)) I.feed = scrollerOf(I.el);
            const flows = flowing(I);
            return { flows, foot: under(I), more: grown(I, root), band: flows && banded(I), wires: wiresOf(I), list: I.roster.extent(), after: before ? rectsOf(I) : null };
        }, ({ flows, foot, more, band, wires, list, after }) => {
            if (!I.el || I.disposed) return;
            // The stylesheet flows the root's words around the fork, or no longer does: the map takes that seat once and
            // this write reads its layout again (layout_batch.js, the next round), before anything is drawn from the first.
            // A seat that moved the card across that width itself (a feed's scrollbar come or gone) waits for the observer.
            if (reseat && flows !== I.beside) { I.beside = flows; seat(I, root, card); lay(false); return; }
            if (stand(I, foot) && !stood) { lay(false, true); return; }   // the graph stands elsewhere now
            room(I, more);
            I.band = Boolean(flows === I.beside && band);
            if (I.band !== (card.root.dataset.band === 'beside')) {
                if (I.band) card.root.dataset.band = 'beside'; else delete card.root.dataset.band;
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

    // The team's door, first of the root's commands (`Team N`, its caret turned while the list stands open); a card
    // whose row is gone (a Project took it) or an earlier episode's map keeps it in the map's own bar. It counts the
    // team the list would open: the root's whole tree, or the own team of a lead read, on whose card it stands. Who there needs
    // attention, folded too, stands beside the count: the owner's move, else a failure, by its mark; the team's states
    // are the door's description (its list says them again).
    const doorOf = (I, own) => (I.view === 'team' ? I.owner : I.T.kids(I.sel).length ? I.sel : own ? I.rootId : I.forkOf);
    function teamDoor(I, root, card, own) {
        const T = I.T, f = T.by.get(doorOf(I, own)) || T.root;
        const whole = I.view === 'team' ? I.whole : f === T.root, n = T.count(whole ? T.root.id : f.id, whole);
        const counts = teamCounts(whole ? T.below(T.root.id) : T.kids(f.id)), urgent = urgentOf(counts);
        const host = (own && ensureLiveActionsEl(card !== root && f.id === I.sel ? card : root)) || I.bar;
        if (!I.team) {
            I.team = document.createElement('button');
            I.team.type = 'button';
            I.team.className = 'btn btn-default btn-sm ui-hit-area task-map-door';
            I.team.dataset.team = I.rootId;
            I.team.innerHTML = `<span></span><b></b>${statusMarkHtml()}<span class="ui-caret" aria-hidden="true"></span>`;
            I.team.addEventListener('click', (e) => { e.stopPropagation(); onTeam(I, I.team, doorOf(I, owns(I))); });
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
    // A team grown past its rows gives the last of them to More, so whom the others name is chosen afresh.
    function forkRows(I, fork, how, previous) {
        const T = I.T, group = T.kids(fork.id), count = rowsFor(T.count(fork.id));
        const kept = I.held?.owner === fork.id && I.held.ids.length <= count ? I.held : null;
        const rerank = kept && how.kind === 'live' && frontChanged(previous, T, fork.id, I.sel) && forkAway(I);
        const shown = front(T, group, I.sel, rerank ? null : kept?.ids, count);
        I.held = { owner: fork.id, ids: shown.map((n) => n.id) };
        return shown;
    }
    function paintFork(I, sel, f, shown, own) {
        const T = I.T, home = sel === T.root, par = T.up(sel);
        // The way up over an earlier episode's fork: Back, the root where the reader is two steps from it, the parent
        // where it is not the root. In its root's card the member's card has its `‹`.
        setHidden(I.head, home || own);
        if (!home && !own) {
            const deep = Boolean(par && par !== T.root);
            say(I.back, 'aria-label', tr('task.map.back', 'Back')); say(I.back, 'title', tr('task.map.back', 'Back'));
            setHidden(I.up, !(deep || I.trail.length > 1));
            put(I.up, tr('task.map.root', 'Root'));
            say(I.up, 'aria-label', fmt('Go to {name}', { name: nameOf(T, T.root) }));
            setHidden(I.parent, !deep);
            if (deep) { put(I.parent.lastElementChild, par.name); say(I.parent, 'aria-label', fmt('Go to {name}', { name: par.name })); }
        }
        // A lead's own team stands under its name, which opens the lead's card.
        setHidden(I.lead, !own || f === T.root);
        if (!I.lead.hidden) { put(I.lead, f.name); I.lead.dataset.member = f.id; say(I.lead, 'aria-label', fmt('Go to {name}', { name: f.name })); }
        // The centre is the root's token everywhere: at home it opens the team's list, away it brings the root back.
        const hubKey = `${T.root.sig}|${home ? 1 : 0}`;
        if (I.hub.dataset.sig !== hubKey) {
            I.hub.innerHTML = tokenHtml(T.root, false);
            I.hub.dataset.sig = hubKey;
        }
        I.hub.toggleAttribute('data-current', home);
        if (home) {
            if (I.hub.dataset.hub !== I.rootId) I.hub.dataset.hub = I.rootId;
            if (I.hub.dataset.member != null) delete I.hub.dataset.member;
            say(I.hub, 'aria-label', fmt('Open team of {name}', { name: nameOf(T, T.root) }));
            I.hub.removeAttribute('aria-pressed');
        } else {
            if (I.hub.dataset.member !== I.rootId) I.hub.dataset.member = I.rootId;
            if (I.hub.dataset.hub != null) delete I.hub.dataset.hub;
            say(I.hub, 'aria-label', [fmt('Root: {name}', { name: nameOf(T, T.root) }), memberLine(T.root, T)].filter(Boolean).join(' — '));
            say(I.hub, 'aria-pressed', 'false');
        }
        say(I.fork, 'aria-label', f === T.root ? tr('task.map.label', 'Subagent map') : fmt('Team of {name}', { name: f.name }));
        // The rows: what stood keeps its place while the reader may see it; the chosen member always stands. More stands
        // for the rest of the set its list opens (teamDoor), so the names and its number make the door's.
        const whole = f === T.root, named = new Set(shown);
        const rest = shown.length < T.count(f.id) && { n: T.count(f.id, whole) - shown.length,
            members: (whole ? T.below(f.id) : T.kids(f.id)).filter((n) => !named.has(n)) };
        if (I.rows.paint(T, shown, { sel: I.sel, rest })) {
            I.focusTo ||= rest ? 'more' : I.rows.get(I.sel) ? `f:${I.sel}` : 'hub';
        }
        if (I.lit && !I.rows.get(I.lit)) I.lit = '';
    }

    // The curves, from the centre token to each row's, in the fork's own pixels (a scaled card is undone): computed in
    // a read, drawn in its write; the pressed row's curve is lit, and the one under a pointer or the keyboard.
    function wiresOf(I) {
        if (!I.el || I.page.hidden || !I.hub.firstElementChild) return '';
        const box = I.fork.getBoundingClientRect(), k = I.fork.offsetWidth ? box.width / I.fork.offsetWidth || 1 : 1;
        const mid = (el) => { const r = el.getBoundingClientRect(); return { x: (r.left + r.width / 2 - box.left) / k, y: (r.top + r.height / 2 - box.top) / k }; };
        const a = mid(I.hub.firstElementChild);
        return [...I.rows.el.children].map((b) => `<path data-for="${escapeHtmlAttr(rowKey(b))}" d="${forkPath(a, mid(b.firstElementChild))}"></path>`).join('');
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
        if (how.onMap && I.focusTo && (!a || a === document.body || a.closest('[hidden], [data-map-place="off"]'))) focusLanding(I, control(I, I.focusTo));
        const done = () => { I.flying = false; drawWires(I, wiresOf(I)); arrive(I, how); };
        const before = how.before;
        if (!before || !after || reducedMotion() || typeof Element === 'undefined' || !Element.prototype.animate) { done(); return; }
        const s = sheet(), anims = [], hub = how.still ? [before, after].map((at) => at.get(I.rootId)) : [];
        // The centre stands still on the screen once the write is done (gesture): the rest travels against it.
        const [sx, sy] = hub[0] && hub[1] ? [hub[0].left - hub[1].left, hub[0].top - hub[1].top] : [0, 0];
        let n = 0;
        for (const t of I.page.querySelectorAll('.task-map-fork .task-map-token[data-key]')) {
            const r1 = after.get(t.dataset.key), r0 = before.get(t.dataset.key);
            if (!r1) continue;
            if (r0) {
                const dx = (r0.left + r0.width / 2) - (r1.left + r1.width / 2) - sx, dy = (r0.top + r0.height / 2) - (r1.top + r1.height / 2) - sy;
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
    // meanwhile; and a list opened, or a member picked in it or read under the map, comes into view (bringUp). A pick on
    // the fork and a way back keep the place they were pressed at.
    function arrive(I, how) {
        const key = I.focusTo, el = key ? control(I, key) : null, now = document.activeElement, words = selected();
        I.focusTo = '';
        const chose = Boolean(words) && !(how.wordsWas && words.every((v, i) => v === how.wordsWas[i]));
        const moved = chose || (how.focusWas && now && now !== document.body && now !== how.focusWas && now !== el);
        if (el && el.isConnected && !moved) focusLanding(I, el);
        // The feed moves once the reading owner's write has kept the card (a landing with nothing to move, under reduced
        // motion or none travelling, arrives inside that write, whose restore would take the move back), and only for
        // the reader's newest move.
        if (how.reveal) queueMicrotask(() => {
            if (I.disposed || !I.el || how.pickedAt !== I.pickedAt) return;
            bringUp(I, I.view === 'team' ? I.roster.first() : how.still ? I.hub : records.get(I.sel)?.summaryButtonEl);
        });
    }
    // What the reader moved to that lies past the feed's reading floor (the composer floats over its foot; the floor is
    // its scroll padding, style.css) comes up into view, or down where the feed was scrolled past it, the feed moving the
    // least it can; what stands in view stays.
    function bringUp(I, el) {
        const feed = I.feed || scrollerOf(I.el);
        if (!feed || !el?.isConnected) return;
        const at = el.getBoundingClientRect(), view = feed.getBoundingClientRect(), pad = getComputedStyle(feed);
        const over = at.top - view.top - (parseFloat(pad.scrollPaddingTop) || 0);
        const by = over < 0 ? over : Math.min(over, at.bottom - view.bottom + (parseFloat(pad.scrollPaddingBottom) || 0));
        // Never `scrollBy`: under a page zoom WebKit moves the screen by the unzoomed way (chat_reading_position.js).
        if (over < -0.5 || by > 0.5) feed.scrollTo({ top: feed.scrollTop + by, behavior: reducedMotion() ? 'auto' : 'smooth' });
    }

    // ---- the reader's moves -------------------------------------------------------------------------------------------
    // A control by its key (`hub`, `team`, `back`, `root`, `parent`, `f:<id>` a member's row, `more` the last one, or the
    // list's own: task_map_roster.js), and back.
    function control(I, key) {
        // A folded fork's old row can still be mounted, but its Team door is the only visible landing.
        if (key === 'team' || I.compact) return I.team;
        if (key === 'hub') return I.page.hidden ? I.team : I.hub;
        if (key === 'back') return I.view === 'team' ? I.roster.control('back') : I.shown?.face?.back || I.back;
        if (key === 'root') return I.up.hidden ? I.hub : I.up;
        if (key === 'parent') return I.parent.hidden ? I.hub : I.parent;
        if (key.startsWith('f:')) {
            const id = key.slice(2);
            if (I.view === 'team') return I.roster.control(`r:${id}`) || I.roster.start();
            // A lead whose team the fork draws has no row there: `‹` leads to it.
            return I.rows.get(id) || control(I, id === I.forkOf && id !== I.rootId ? 'back' : 'hub');
        }
        if (key === 'more' && I.view !== 'team') return I.rows.get(key) || control(I, 'hub');
        return I.roster.control(key) || (I.view === 'team' ? I.roster.start() : I.hub);
    }
    function keyOf(I, node) {
        if (!node || !I.el) return '';
        if (node === I.team) return 'team';
        if (node === I.shown?.face?.back) return 'back';
        if (!I.el.contains(node)) return '';
        if (I.roster.el.contains(node)) return I.roster.keyOf(node);
        if (node === I.hub) return 'hub';
        if (node === I.lead) return `f:${I.forkOf}`;
        const row = rowKey(node);
        if (row) return row === 'more' ? row : `f:${row}`;
        return node === I.up ? 'root' : node === I.parent ? 'parent' : node.closest('[data-back]') ? 'back' : '';
    }
    // The control the reader lands on with a member: its row, the centre with the root.
    const selKey = (I) => (I.sel === I.rootId ? 'hub' : `f:${I.sel}`);

    // Where the reader stood: what they read, the list's words and scroll, and the control the move left from (`from`,
    // the row or door pressed, the field Enter was pressed in), which a press in Safari does not focus; the keyboard's
    // own place where the move did not come from the map (a landing, a key elsewhere).
    function snapshot(I, from = null) {
        const by = from && keyOf(I, from) ? from : document.activeElement;
        const list = I.view === 'team' ? I.roster.state(by) : { query: '', at: 0 };
        return { sel: I.sel, view: I.view, whole: I.whole, owner: I.owner, query: list.query, at: list.at, mode: I.mode,
            focus: keyOf(I, by), top: holder(I).getBoundingClientRect().top };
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
    // then the change drawn. What stands still is the fork, by its centre, from one card shown in it to another, wherever
    // the press was (on a narrow card the words over it differ in height; from deep in a helper's Details, whose lines go,
    // the fork comes back into view), else the card; `top` is the card's drawn top where the
    // reader stood before the list a way back leaves (they may have scrolled since).
    function gesture(I, was, { from = null, top = NaN, reveal = false } = {}) {
        const a = document.activeElement, own = owns(I);
        const folds = I.settled && I.mode === 'auto' && records.get(I.rootId)?.root.dataset.expanded !== '1';
        const still = own && was.view === 'fork' && I.view === 'fork' && !folds;
        const how = { kind: 'gesture', fresh: was.view !== I.view || was.owner !== drawn(I), pickedAt: I.pickedAt, focusWas: a,
            onMap: Boolean(a && (keyOf(I, a) || I.box.contains(a))), wordsWas: selected(), before: reducedMotion() ? null : rectsOf(I),
            still, reveal: still ? I.hub.getBoundingClientRect().top < 0 : reveal && (I.view === 'team' || was.view === 'team' || !own) };
        claim();
        write(() => render(I, how), { keep: still ? I.hub : holder(I), ...(Number.isFinite(top) ? { keepViewportTop: top } : {}) });
    }
    // The team a view draws: its list's, or the one the member read stands in.
    const drawn = (I) => (I.view === 'team' ? I.owner : teamOwner(I.T, I.T.by.get(I.sel)).id);
    const now = (I) => ({ view: I.view, owner: I.view === 'team' ? I.owner : I.forkOf });
    // Only a list and what it was opened from are places to come back to: a helper read after another replaces it.
    const mark = (I, from) => { I.trail.push(snapshot(I, from)); if (I.trail.length > 64) I.trail.shift(); };
    function go(I, change, from = null) {
        if (!I.T || I.disposed) return;
        const was = now(I);
        if (I.view === 'team' || change.view === 'team') mark(I, from);
        Object.assign(I, { query: '', at: 0 }, change, { mode: 'open', pickedAt: ++picks });
        I.focusTo = I.view === 'team' ? '' : selKey(I);
        gesture(I, was, { from, reveal: true });
        if (I.view === 'team') focusOn(I.roster.start());
    }
    // The root's own words: a settled tree folds behind its door again (render keeps a live one and an opened card's open).
    const goHome = (I) => Object.assign(I, { sel: I.rootId, view: 'fork', whole: false, owner: '', query: '', at: 0, trail: [], mode: 'auto', pickedAt: ++picks });
    // The way back: out of a list to where it was opened from; out of a member to the whole list it was picked in, else to
    // the root's own words. `step` (‹) goes from a lead's team to that lead first; `home` (the centre) passes every list.
    function unwind(I, { home = false, step = false, from = null } = {}) {
        if (!I.T || I.disposed) return;
        const T = I.T, was = now(I), left = I.sel, trail = I.trail;
        const listed = () => { const last = trail[trail.length - 1]; return last?.view === 'team' && last.whole; };
        let s = null, lead = '';
        if (!home && (was.view === 'team' || listed())) do s = trail.pop(); while (s && !T.by.has(s.sel));
        else if (step && was.owner !== I.rootId) { lead = was.owner; while (trail.length && !listed()) trail.pop(); }
        if (s) {
            Object.assign(I, { sel: s.sel, view: s.view, whole: s.whole, owner: s.owner, query: s.query, at: s.at, mode: s.mode });
            I.focusTo = s.focus || (s.view === 'team' ? '' : selKey(I));
        } else if (was.view === 'team' && !home) {
            I.view = 'fork';
            I.focusTo = selKey(I);
        } else {
            const { trail: held, mode } = I;
            goHome(I);
            if (lead) Object.assign(I, { sel: lead, trail: held, mode });
            I.focusTo = lead ? selKey(I) : from === I.hub ? 'hub' : `f:${left}`;
        }
        if (!s && I.sel === I.rootId && I.view === 'fork') I.mode = 'auto';
        I.pickedAt = ++picks;
        // A list with no control kept starts where a fresh one does; decided before the write, whose landing may come at
        // once (reduced motion) and put the keyboard on the kept control already.
        const start = I.view === 'team' && !I.focusTo;
        gesture(I, was, { from, top: s?.top });
        if (start) focusOn(I.roster.start());
    }
    // A member pressed (`from` the control pressed): picked; pressed again where it is read, the way back; the root, home.
    function pick(I, id, from = null) {
        if (!id || !I.T?.by.has(id)) return;
        if (id === I.rootId) unwind(I, { home: true, from });
        else if (id === I.sel && I.view !== 'team') unwind(I, { from });
        else go(I, { sel: id, view: 'fork' }, from);
    }
    // The list of a team (`id`), opened by its door or by the fork's last row or centre (`from`), where the way back returns.
    function onTeam(I, from, id) {
        if (!I.T || I.disposed) return;
        if (I.view === 'team') { unwind(I); return; }
        const f = I.T.by.get(id) || I.T.root;
        go(I, { view: 'team', owner: f.id, whole: f === I.T.root }, from);
    }
    function onRoster(I, kind, value, from) {
        if (kind === 'back') unwind(I);
        else if (kind === 'all') go(I, { view: 'team', owner: I.rootId, whole: true }, from);
        else if (kind === 'pick') pick(I, value, from);
    }
    function onClick(I, ev) {
        const t = ev.target;
        if (!t?.closest || I.roster.el.contains(t)) return;   // the list answers its own presses (onRoster)
        const b = t.closest('[data-back], [data-root], [data-parent], [data-hub], [data-member], [data-kind="more"]');
        if (!b || !I.el.contains(b) || !I.T) return;
        if (b.hasAttribute('data-back')) unwind(I, { step: true, from: b });
        else if (b.hasAttribute('data-root')) unwind(I, { home: true, from: b });
        else if (b.hasAttribute('data-parent')) pick(I, I.T.up(I.T.by.get(I.sel))?.id, b);
        else if (b.dataset.kind === 'more' || b.dataset.hub) onTeam(I, b, I.forkOf);
        else pick(I, b.dataset.member, b);
    }
    // A key that confirms or dismisses an input method's composition (the list's field) is the field's, not a move.
    const unheard = (I, ev) => ev.metaKey || ev.ctrlKey || ev.altKey || ev.isComposing || ev.keyCode === 229 || !I.T;
    // Escape anywhere on the card of the member read (its Details, its Stop…) is the way back too, once nothing nearer
    // took it: an editor keeps it, an open menu closes by it, and the page's layers (layers.js) leave a taken key alone.
    function onEscape(I, ev) {
        if (ev.key !== 'Escape' || ev.defaultPrevented || unheard(I, ev) || I.view !== 'fork' || I.sel === I.rootId
            || I.box.querySelector(OPEN) || ev.target.closest?.('input, textarea, select, [contenteditable="true"]')) return;
        ev.preventDefault();
        unwind(I);
    }
    // Safari gives a pressed button no keyboard: the card of the member read gives it, so Escape is heard there after a
    // press on its Details too, and not by the page around it.
    function onPress(I, ev) {
        const a = document.activeElement;
        if (I.shown?.face && (!a || a === document.body)) focusOn(ev.target.closest?.('button'));
    }
    function onKeys(I, ev) {
        if (unheard(I, ev)) return;
        if (ev.key === 'Escape') {
            if (I.view === 'team' || I.sel !== I.rootId) { ev.preventDefault(); ev.stopPropagation(); unwind(I); }
            return;
        }
        // The arrows walk the fork's rows and its centre; they only move the keyboard, a press picks.
        const rows = [...I.rows.el.children], i = rows.indexOf(ev.target.closest?.('.task-map-row'));
        const to = ev.target === I.hub ? { ArrowRight: rows.find((b) => b.getAttribute('aria-pressed') === 'true') || rows[0] }[ev.key]
            : i < 0 ? null : { ArrowDown: rows[i + 1], ArrowUp: rows[i - 1], ArrowLeft: I.hub, Home: rows[0], End: rows[rows.length - 1] }[ev.key];
        if (!to) return;
        ev.preventDefault();
        focusOn(to);
    }

    // ---- the seam -------------------------------------------------------------------------------------------------------
    return {
        /** The teams of these members have another order or other names: their maps' next paint draws them. */
        regroup(ids) { for (const I of instances.values()) if (ids.some((id) => I.T?.by.has(id))) schedule(I, 'live'); },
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
            // What the root's card says itself is put away while a helper is read in it (show): the root comes back first.
            for (let c = node?.closest?.('[data-reading-helper]'); c; c = c.parentElement?.closest('[data-reading-helper]')) {
                const I = instances.get(records.get(c.dataset.taskId)?.subagentsEl);
                if (!I || I.box.contains(node)) continue;
                goHome(I);
                write(() => render(I, { kind: 'jump' }));
            }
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
                if (moved && I.T && I.view === 'team') mark(I);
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
            const focus = inMap ? (a === I.hub ? `f:${I.rootId}` : keyOf(I, a)) : '';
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
