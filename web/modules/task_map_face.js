/**
 * The card a map stands in (docs/DESIGN.md §5 "The subagent map"): its root's own, or, while the reader reads a helper on
 * it, that helper's, which stands where the task's words stood. Nothing is copied and no second card is drawn: the map
 * moves into the card that shows (`seat`), and the root's own parts are put away by its `data-reading-helper`
 * (style.css), never the root's card, which holds its helpers'. The map stays the root's (task_map.js).
 *
 * A helper's card takes the root's form there (`openFace`): the way home before its state, how long it has worked with its
 * tokens and price beside that (helper_facts.js), then its name on a line of its own with its doors (`Details`) at the end
 * (chat_activity.js dockChildParts), so the row of its state has the room for them, and its last two steps (tool_steps.js). They are written with the card's facts line (`record.face`, chat_activity.js
 * renderLiveCardMeta), so each paint of the card says them again and no timer does. What the card put away would lose is
 * kept for its return: where its Details were scrolled to, and the words its reader had selected.
 */
import { dockChildParts, metaLineHtml, refitCollapsedActivity } from './chat_activity.js';
import { keepSelection, ownLiveActionsEl, restoreSelection } from './chat_render_batch.js';
import { keepPlace, measure, scrollPlace } from './layout_batch.js';
import { runWords } from './helper_facts.js';
import { renderBackControl } from './page_header.js';
import { tr } from './i18n.js';
import { stepsOf } from './tool_steps.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';

const node = (tag, className) => Object.assign(document.createElement(tag), { className });
const write = (el, html) => { if (el.dataset.said !== html) { el.innerHTML = html; el.dataset.said = html; } };

// `record`'s card takes its root's place; `onBack(control)` answers its `‹`.
function openFace(record, onBack) {
    const row = record.phaseEl.closest('.chat-live-summary');
    row.insertAdjacentHTML('afterbegin', renderBackControl({ attrs: 'data-back data-kind="back"' }));
    const back = row.firstElementChild, run = node('span', 'chat-live-run'), steps = node('div', 'chat-live-steps');
    const name = node('div', 'chat-live-name'), doors = record.disclosureEl.parentElement;
    steps.setAttribute('role', 'list');
    back.classList.add('ui-hit-area');
    back.addEventListener('click', () => onBack(back));
    record.phaseEl.parentElement.append(run);
    record.face = { back, run, steps, name, doors, paint() {
        const words = tr('task.map.back', 'Back');
        if (back.title !== words) { back.title = words; back.setAttribute('aria-label', words); }
        write(run, metaLineHtml(runWords(record).map((part) => `<span class="chat-live-meta-text">${escapeHtmlText(part)}</span>`)));
        write(steps, stepsOf(record).map(({ text, label }) =>
            `<div role="listitem" aria-label="${escapeHtmlAttr(label || text)}">${escapeHtmlText(text)}</div>`).join(''));
    } };
    row.after(name);
    dockChildParts(record);
    name.append(doors);
    name.after(steps);
    refitCollapsedActivity(record);
    record.paintMeta?.();
}

// The card has a helper's own form again.
function closeFace(record) {
    const face = record?.face;
    if (!face) return;
    record.face = null;
    face.back.parentElement.append(face.doors);
    face.name.replaceWith(record.titleEl);
    for (const el of [face.back, face.run, face.steps]) el.remove();
    record.summaryButtonEl.style.minHeight = '';
    dockChildParts(record);
    refitCollapsedActivity(record);
    record.paintMeta?.();
}

const selected = () => {
    const s = document.getSelection?.();
    return s && !s.isCollapsed && s.rangeCount ? [s.anchorNode, s.anchorOffset, s.focusNode, s.focusOffset] : null;
};

// What the reader held in the card shown, read before it is put away: a hidden box has no place to read.
function keepReader(record) {
    const el = record?.timelineEl;
    if (el) record.left = { place: el.getClientRects().length ? scrollPlace(el) : null, words: selected() };
}
// Given back where the card shows again: its Details at the line they showed, and the words unless its reader selected
// others meanwhile.
function returnReader(record) {
    const left = record.left, el = record.timelineEl;
    if (!left) return;
    record.left = null;
    if (left.place) measure(() => (el.getClientRects().length ? keepPlace(el, left.place) : null), (put) => put?.());
    const words = left.words;
    if (!words || selected() || ![words[0], words[2]].every((n) => record.root.contains(n))) return;
    try { document.getSelection().setBaseAndExtent(...words); } catch { /* the words were rewritten meanwhile */ }
}

/** The places of one chat's maps. `I` is a map (task_map.js) and `I.shown` the record whose card it stands in. */
export function createFaces({ records, onBack, onFaceOpen }) {
    // Whether the map stands in its own root's card: an earlier episode's, whose card its successor folded away, heads
    // its container there and shows its member under it.
    const owns = (I, root = records.get(I.rootId)) => Boolean(root?.root) && I.box.parentElement === root.root && !root.root.hidden
        && root.footEl?.parentElement === root.root;

    /** `card` is shown: the root's own, the member's read, or none any more (the map lets go). The root's `data-task-map` stays, its map stands open. */
    function show(I, root, card) {
        const was = I.shown;
        if (was === card) return;
        I.shown = card;
        if (was && was !== root) {
            closeFace(was);
            delete was.root.dataset.taskMap;
            delete was.root.dataset.band;
        }
        if (was?.summaryButtonEl) I.ro?.unobserve(was.summaryButtonEl);
        if (root?.root && (!card || card === root)) delete root.root.dataset.readingHelper;
        if (!card) return;
        if (card.summaryButtonEl) I.ro?.observe(card.summaryButtonEl);
        if (card !== root) {
            root.root.dataset.readingHelper = '1';
            card.root.dataset.taskMap = 'fork';
            openFace(card, (back) => onBack(I, back));
            onFaceOpen(card);
        } else if (was) onFaceOpen(null);
        I.band = card.root.dataset.band === 'beside';
        returnReader(card);
    }

    /** Before a paint writes: what the card put away loses, and what a press never takes from the card, as its reader left
     *  home (`home`: the paint draws the root's fork): its height and, on a narrow card, the height of the words over the
     *  graph (`stand`). Both are let go there and at another width. */
    function hold(I, root, card, home) {
        if (card !== I.shown) keepReader(I.shown);
        const el = root.root;
        if (I.atHome && !home && !I.compact) I.floor = { width: el.clientWidth, height: getComputedStyle(el).height,
            over: I.beside ? 0 : I.el.getBoundingClientRect().top - el.getBoundingClientRect().top };
        else if (home || I.compact || I.floor?.width !== el.clientWidth) I.floor = null;
        I.atHome = home;
        const least = card !== root && I.floor ? I.floor.height : '';
        if (el.style.minHeight !== least) el.style.minHeight = least;
    }
    /** On a narrow card the graph stands under the words: a helper with fewer of them leaves their room over its foot, so
     *  the graph stays where it was. `under` reads its foot's height, `stand` writes the least height of its head and says
     *  whether that changed it. */
    const under = (I) => (I.shown?.face && !I.beside && I.floor ? I.shown.footEl.getBoundingClientRect().height : 0);
    function stand(I, foot) {
        const face = I.shown?.face, least = face && foot && I.floor ? Math.max(0, I.floor.over - foot) : 0;
        if (!face || Math.abs((face.least || 0) - least) < 0.01) return false;   // never by its written style, which rounds
        face.least = least;
        I.shown.summaryButtonEl.style.minHeight = least ? `${least}px` : '';
        return true;
    }

    /** Whether the stylesheet flows the shown card's words around its open fork: its head flows around floats then. Only a
     *  laid out card's open fork says; otherwise the map keeps the seat it had (a room not shown keeps its last width). */
    const flowing = (I, card = I.shown) => (owns(I) && I.view === 'fork' && !I.compact && card?.summaryButtonEl?.getClientRects?.().length
        ? getComputedStyle(card.summaryButtonEl).display === 'block' : I.beside);

    /** Whether the shown card's band stands beside its fork as its words' column (style.css `data-band`): where the fork
     *  overhangs the words by more than a command's height, the column ends the card no lower than a band under the fork
     *  would; else the band closes the card under both, so the card never grows for it and the commands keep their row as
     *  words come. A column stands while the fork overhangs the words at all, a command's height (more than a line) apart,
     *  so a latest line that wraps and unwraps near the edge does not move the commands each time. Only an open fork in
     *  the card's head has a form; a card not laid out keeps its own. The words end where the head's flow does, or under
     *  the status row, itself a float, on a card with no words yet. */
    const bottom = (el) => (el?.getClientRects().length ? el.getBoundingClientRect().bottom : -Infinity);
    const command = (card) => [...ownLiveActionsEl(card)?.children || []].find((el) => el.getClientRects().length);
    const banded = (I, card = I.shown) => (!owns(I) || I.view !== 'fork' || I.compact || I.el?.parentElement !== card?.summaryButtonEl ? false
        : I.el.getClientRects().length && card.summaryButtonEl.getClientRects().length
            ? bottom(I.el) - Math.max(bottom(card.summaryButtonEl), bottom(card.phaseEl?.closest('.chat-live-summary')))
                > (I.band ? 0 : command(card)?.getBoundingClientRect().height || 0)
            : Boolean(I.band));

    /** Where the map stands: in the shown card, its open fork between the status row and the name while the stylesheet
     *  flows the words around it (`beside`, a wide card: style.css), else right under the foot (a narrow card's fork, the
     *  team's list, a fold); an earlier episode's map heads its own container. Its DOM order is the order it is seen in,
     *  so the keyboard walks it so. */
    function seat(I, root, card) {
        const own = owns(I, root), el = I.el, flows = own && I.beside && I.view === 'fork' && !I.compact;
        const name = card?.face?.name || card?.titleEl;
        const placed = !own ? I.box.firstElementChild === el : flows ? el.nextElementSibling === name
            : el.previousElementSibling === card.footEl;
        if (placed) return;
        // A shown map that moves keeps the keyboard and the words its reader holds in it (chat_render_batch.js).
        const saved = el.isConnected ? keepSelection(document) : null;
        if (!own) I.box.prepend(el); else if (flows) name.before(el); else card.footEl.after(el);
        if (saved) restoreSelection(document, el, saved);
    }
    return { owns, show, hold, under, stand, flowing, banded, seat };
}
