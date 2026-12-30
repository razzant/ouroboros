// The installed skills as two columns, `On N` and `Switched off N` (Settings › Extensions › Skills): side by side on a wide
// page, one under the other on a narrow one, one at a time under the strip `On | Off` on a phone (style.css). A row is the
// skill's whole card (skill_card_renderer.js) folded to its name, one fact (its state, else its source) and its switch; a
// press opens the card where it stands. What needs the owner stands first in its column, then what has something waiting
// on its card (an update, tools to connect), then the newest. This module keeps which card stands where, which are open and
// what `Find a skill` shows: it draws no card, reads nothing and changes no skill.
//
// A row keeps its place while the page is on screen, whatever a new listing says of it, and one that went and comes back
// (Undo) stands where it stood: it moves only where its own skill was switched, rises when it begins to need the owner while
// it is folded, and the order is taken anew as the page comes on screen, unless a card was left open.
import { tx } from './i18n.js';
import { foldInstalledPurposes, installedSkillRowKey, installedSourceLabel } from './skill_card_renderer.js';
import { nameMatch, opensDetail, skillNames, sourceWords } from './skill_presentation.js';
import { statusMarkHtml } from './status_mark.js';

const SIDES = ['on', 'off'];
const HEADS = { on: 'On', off: 'Switched off' };
const NONE = { on: 'No skill is on.', off: 'No skill is switched off.' };
const NO_MATCH = 'No match here.';

/** The two columns, empty until a listing is read. */
export const columnsHtml = () => SIDES.map((side) => `<section class="section-group skills-column" data-skills-column="${side}" aria-labelledby="skills-${side}-head">
                        <h3 class="section-group-title" id="skills-${side}-head"><span>${HEADS[side]}</span> <span class="skills-column-count"></span></h3>
                        <div class="ui-card skills-rows"></div><p class="ui-empty" hidden></p>
                    </section>`).join('');

/** The strip that chooses the column a phone shows; a dot where something in it needs the owner. */
export const sidesHtml = () => `<div class="ui-segment-group skills-sides" id="skills-sides" role="group" aria-label="Show" hidden>${[['on', 'On'], ['off', 'Off']].map(([side, word]) =>
    `<button type="button" class="ui-segment" data-skills-side="${side}" aria-pressed="false"><span>${word}</span>&nbsp;<span class="skills-column-count"></span>${statusMarkHtml('skills-side-mark', { shape: 'dot', hue: 'owner' })}</button>`).join('')}</div>`;

/** The column of a listed skill. A record of the queue alone is no skill yet: it waits over those that are on. */
export const sideOf = (skill) => (skill.enabled || skill.lifecycle_virtual ? 'on' : 'off');

const rankOf = (skill, model) => (skill.lifecycle_virtual ? 3 : model.needs ? 2 : model.update || model.waits ? 1 : 0);

const plain = (text) => String(text || '').toLowerCase().replaceAll('’', "'");
/** Does `Find a skill` show it for these words: one of its names, its purpose, where it came from, the words of its chip, that
 *  it needs the owner or that an update waits, whichever of these its row has the room to say. */
export function findsSkill(words, skill, model = {}) {
    if (!words || nameMatch(words, skillNames(skill)) < 3) return true;
    const source = installedSourceLabel(skill);
    const facts = [model.needs && 'Needs you', model.update && 'Update available', model.waits, String(model.chip || '').replace(/<[^>]*>/g, '')].filter(Boolean);
    return [skill.name, skill.description, source, sourceWords(source), ...facts, ...facts.map((fact) => tx(fact))]
        .some((text) => plain(text).includes(plain(words)));
}

/**
 * `list` holds the columns, `strip` the phone's choice, `search` the field, `missed` the line when nothing on the page matches.
 * `modelOf(skill)` answers its owner-facing facts, `html(skill)` and `element(skill)` its card, `patch(card, skill)` writes a new
 * listing into it, and `leaving(card)` hears that a card goes and says whether the keyboard was in something it had open.
 */
export function createSkillColumns({ list, strip, search, missed, modelOf, html, element, patch, leaving = () => false }) {
    const rows = new Map();   // row key → { key, skill, model, side, rank, order, card }
    const open = new Set();   // the keys of the cards that stand open; one that left and comes back is open again
    const left = new Map();   // the key of a card that went → the key of the one it stood over ('' for none)
    const after = new Map();  // and of the one it stood under
    let side = '';            // the column chosen on a phone, or by a door; until then the first that holds a skill
    let landing = '';         // the column asked for before the page came on screen
    const said = {};          // the English last written into each empty column, so a translated line is not rewritten each time
    const parts = Object.fromEntries(SIDES.map((each) => {
        const column = list.querySelector(`[data-skills-column="${each}"]`);
        return [each, { column, body: column.querySelector('.skills-rows'), count: column.querySelector('.skills-column-count'),
            none: column.querySelector('.ui-empty'), choice: strip.querySelector(`[data-skills-side="${each}"]`) }];
    }));
    const rowOf = (card) => rows.get(card?.dataset.skillRow || card?.dataset.skill);
    const nameOf = (card) => card.querySelector('.skills-card-name');
    const focusName = (card) => nameOf(card)?.focus({ preventScroll: true });
    const sorted = (all) => [...all].sort((a, b) => b.rank - a.rank || a.order - b.order);

    // A row is a button that opens its card; an open card's name leads to the skill's sheet again (skills.js).
    function dress({ key, skill, card }) {
        const folded = !skill.lifecycle_virtual && !open.has(key);
        card.toggleAttribute('data-folded', folded);
        if (folded) nameOf(card)?.setAttribute('aria-expanded', 'false');
        else nameOf(card)?.removeAttribute('aria-expanded');
    }

    // Over the card `before`, else the first place among its equals.
    function put(row, before) {
        const { body } = parts[row.side], over = rows.get(before)?.card;
        const next = before === '' ? null : over?.parentElement === body ? over
            : [...body.children].find((card) => card !== row.card && (rowOf(card)?.rank ?? 0) <= row.rank) || null;
        if (row.card.parentElement !== body || (row.card.nextElementSibling || null) !== next) body.insertBefore(row.card, next);
    }

    /** Draw the listing: every card anew with `replace`, or while none stands; else each keeps its element, its place and what
     *  is open in it. */
    function paint(skills, { replace = !rows.size } = {}) {
        // A card that moves lets go of the keyboard in it.
        const at = list.contains(document.activeElement) ? document.activeElement : null, held = at?.closest('.skills-installed-card');
        const byKeys = at?.matches(':focus-visible'), beside = held?.nextElementSibling || held?.previousElementSibling;
        const next = skills.map((skill, order) => {
            const model = modelOf(skill);
            return { key: installedSkillRowKey(skill), skill, model, side: sideOf(skill), rank: rankOf(skill, model), order };
        });
        const gone = new Map(replace ? [] : rows);
        let owed = null;  // the card that stands for one the keyboard was in
        if (replace) {
            rows.clear();
            for (const each of SIDES) {
                const here = sorted(next.filter((row) => row.side === each)), { body } = parts[each];
                body.innerHTML = here.map((row) => html(row.skill)).join('');
                here.forEach((row, index) => { row.card = body.children[index]; rows.set(row.key, row); dress(row); });
            }
        }
        // From the last to the first: each new card takes the first place among its equals.
        else for (const row of next.reverse()) {
            const was = rows.get(row.key);
            gone.delete(row.key);
            // A record of the queue has no controls to patch: the skill it became is drawn as a new card.
            const anew = !was || Boolean(was.skill.lifecycle_virtual) !== Boolean(row.skill.lifecycle_virtual) || opensDetail(was.skill) !== opensDetail(row.skill);
            if (anew) {
                if (was && (leaving(was.card) || was.card.contains(document.activeElement))) owed = row;
                was?.card.remove();
                row.card = element(row.skill);
            } else {
                row.card = was.card;
                patch(row.card, row.skill);
            }
            rows.set(row.key, row);
            dress(row);
            if (anew || was.side !== row.side || (row.model.needs && !was.model.needs && !open.has(row.key))) {
                put(row, was || row.skill.lifecycle_virtual ? undefined : left.get(row.key));  // an install begins on top
            }
            left.delete(row.key);
        }
        for (const row of gone.values()) {
            leaving(row.card);
            left.set(row.key, rowOf(row.card.nextElementSibling)?.key || '');
            after.set(row.key, rowOf(row.card.previousElementSibling)?.key || '');
            row.card.remove();
            rows.delete(row.key);
        }
        find();
        if (owed && !owed.card.hidden) focusName(owed.card);
        // The control itself, its card's name where that control cannot be pressed now, or the row beside: a phone does not
        // show the column a card went to.
        else if (at?.isConnected && document.activeElement !== at) [at, nameOf(held), beside && nameOf(beside)].some((to) => {
            to?.focus({ preventScroll: !byKeys });
            return to && document.activeElement === to;
        });
        land();
    }

    /** What the field asks for: the cards, the number at each head, and what a column without one says. */
    function find() {
        const words = search.value.trim().toLowerCase();
        const seen = { on: 0, off: 0 }, count = { on: 0, off: 0 }, owner = { on: false, off: false };
        for (const { skill, model, side: at, card } of rows.values()) {
            card.hidden = !findsSkill(words, skill, model);
            if (card.hidden) continue;
            seen[at] += 1;
            if (!skill.lifecycle_virtual) count[at] += 1;
            owner[at] ||= model.needs;
        }
        const nothing = Boolean(words && rows.size && !seen.on && !seen.off);
        strip.hidden = !rows.size;
        list.hidden = !rows.size || nothing;
        missed.hidden = !nothing;
        // One column at a time: the one chosen, or the other while only that one holds anything to choose or to find.
        const asked = side || 'on', other = asked === 'on' ? 'off' : 'on', shown = (words || !side) && !seen[asked] && seen[other] ? other : asked;
        list.dataset.side = shown;
        for (const each of SIDES) {
            const { body, none, choice, count: number } = parts[each], line = words ? NO_MATCH : NONE[each];
            number.textContent = choice.querySelector('.skills-column-count').textContent = String(count[each]);
            body.hidden = !seen[each];
            none.hidden = Boolean(seen[each]);
            if (said[each] !== line) none.textContent = said[each] = line;
            choice.classList.toggle('active', each === shown);
            choice.setAttribute('aria-pressed', String(each === shown));
            choice.querySelector('.skills-side-mark').hidden = !owner[each];
            choice.title = owner[each] ? 'Needs you' : '';
        }
        foldInstalledPurposes(list);  // the open cards, measured as painted and shown
    }

    /** The page comes on screen: its order anew, unless a card was left open, and the column it was opened for. */
    function arrive() {
        if (![...rows.values()].some((row) => open.has(row.key))) {
            for (const each of SIDES) {
                const { body } = parts[each];
                sorted([...rows.values()].filter((row) => row.side === each))
                    .forEach((row, at) => { if (body.children[at] !== row.card) body.insertBefore(row.card, body.children[at] || null); });
            }
        }
        find();
        land();
    }

    /** Show one column where the page does not show both at once: chosen on a phone, brought to the top in one column. */
    function show(each) {
        side = landing = each;
        if (!rows.size) return;
        find();
        land();
    }
    function land() {
        const { column } = parts[landing] || {};
        if (!column?.getClientRects().length) return;  // not on screen yet: `arrive` lands
        const other = parts[landing === 'on' ? 'off' : 'on'].column, both = other.getClientRects().length > 0;
        const under = both && landing === 'off';
        landing = '';
        if (both && other.offsetTop === column.offsetTop) return;  // side by side
        if (under) column.scrollIntoView({ block: 'start' });
        else list.closest('.skills-scroll').scrollTop = 0;
    }

    /** Open the card of a row where it stands, whole in view if the page can hold it, or fold it to its row again. */
    function turn(card, on) {
        const row = rowOf(card);
        if (!row || row.skill.lifecycle_virtual) return;
        const held = !on && card.contains(document.activeElement);
        if (on) open.add(row.key); else open.delete(row.key);
        dress(row);
        if (held) focusName(card);  // the control that folded it went with the card
        if (on) foldInstalledPurposes(list);
        card.scrollIntoView({ block: 'nearest' });
    }

    /** Bring a card asked for by name on screen, open: its column on a phone too, and past what is being looked for. */
    function reveal(card) {
        const row = rowOf(card);
        if (!row) return;
        if (card.hidden) search.value = '';
        side = row.side;
        find();
        turn(card, true);
        focusName(card);
    }

    const cards = (name) => [...rows.values()].filter((row) => row.skill.name === name);
    return { paint, find, arrive, show, reveal, open: (card) => turn(card, true), fold: (card) => turn(card, false),
        /** A folder's own card by the skill's name, the one now in the place of a card that went, and the record of an attempt
         *  that no folder carries. */
        heir: (name) => (rows.get(left.get(name)) || rows.get(after.get(name)))?.card || null,
        card: (name) => cards(name).find((row) => !row.skill.lifecycle_virtual)?.card || null,
        attempt: (name) => cards(name).find((row) => row.skill.lifecycle_virtual)?.card || null,
        byKey: (key) => rows.get(key)?.card || null };
}
