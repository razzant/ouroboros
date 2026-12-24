// Where a work card's work came from (DESIGN §5 "Conversation activity block"): the schedule that started it and,
// for work a place called, the host's `place_origin`: the place, the checked kinds that matched and whose event it
// was, as the admitted focus recorded them and as the works that focus starts inherit them. Nothing here infers an
// origin, and an absent fact adds no word. A root card and a Main portal say it in one meta line under their name,
// without the place while the name already is it; a nested child's origin is its parent's. Details keep it whole.
// The same facts decide two things of a card in Main: whether it offers a Project, and whether it stays once it ended.
import { tr } from './i18n.js';
import { escapeHtmlText as escapeHtml } from './utils.js';
import { META_PART_SEPARATOR } from './harness_presentation.js';
import { placeLabelOnce } from './chat_media.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { capitalized, heardFactWord, listWords, sameWords, wakeFactWord } from './consciousness_words.js';
import { historyNodeIsHeld } from './chat_history_replay.js';
import { reviewGroupCounts } from './review_presentation.js';

/** @typedef {import('./place_contract_types.js').PlaceOrigin} PlaceOrigin */

const text = (value) => (typeof value === 'string' ? value.trim() : '');
// The card's meta separator as a part's own tail: the dot holds on to the part's last word, so a wrapped line may
// end with a dot and never starts with one; a copied line reads as it looks.
const SEP = '\u00a0\u00b7 ';

/** The host's `place_origin` as the card reads it, or null when it names no place. A flag counts only when true; an
 *  actor with neither a name nor an id is not identified, never a person and never "not a bot". */
function placeOriginOf(raw) {
    if (!raw || typeof raw !== 'object' || !text(raw.place_id)) return null;
    const actor = raw.actor && typeof raw.actor === 'object' ? raw.actor : {};
    const wakes = (Array.isArray(raw.wakes) ? raw.wakes : []).map(text).filter(Boolean);
    const words = raw.labels && typeof raw.labels === 'object' ? raw.labels : {};
    return {
        placeId: text(raw.place_id), label: placeLabelOnce(text(raw.place_label)), provider: text(raw.provider),
        wakes, labels: Object.fromEntries(wakes.filter((fact) => text(words[fact])).map((fact) => [fact, text(words[fact])])),
        routed: raw.routed === true,
        actor: { id: text(actor.id), label: text(actor.label), owner: actor.owner === true, bot: actor.bot === true },
    };
}

/** The line's parts for one card: the place unless `title` already is it, what called the work in the words a heard
 *  message carries (`every message` names no kind, so it adds none), and whose event it was. `authored` marks words
 *  someone outside wrote (a place's label, a kind's declared words, an account's name), which are never translated;
 *  the host's own words (the reason, `you`) arrive translated. */
export function placeOriginParts(origin, title = '') {
    if (!origin) return [];
    const said = origin.wakes.filter((fact) => heardFactWord(fact, origin.labels));
    const why = listWords(said.map((fact) => heardFactWord(fact, origin.labels)))
        || (origin.routed && !origin.wakes.length ? tr('task.origin.routed', 'ongoing conversation') : '');
    const { owner, label } = origin.actor;
    return [{ text: sameWords(placeLabelOnce(title), origin.label) ? '' : origin.label, authored: true },
        { text: why, authored: said.some((fact) => origin.labels[fact]) },
        { text: owner ? tr('places.account.you', 'you') : label, authored: !owner }].filter((part) => part.text);
}

/** The same origin whole, as rows of the card's Details: the place (its service's id beside a label that does not
 *  name it), each matched kind by its name in the place's "What calls it here" (its connector's own words kept as
 *  written), and the event's author with what the admission recorded about them. A gap is said as a gap. Authored
 *  words keep their boundary exactly as the DOM serializes it (`data-i18n-authored=""`), so an unchanged list equals
 *  its own markup and is never rebuilt under a reader's selection. */
function placeOriginRows(origin) {
    const authored = (value) => `<span data-i18n-authored="">${escapeHtml(value)}</span>`;
    const joined = (parts) => parts.filter(Boolean).join(META_PART_SEPARATOR);
    const place = origin.label || origin.placeId;
    const named = place.toLowerCase().includes(origin.provider.toLowerCase());
    const kinds = listWords(origin.wakes.map((fact) => wakeFactWord(fact, origin.labels)));
    const called = (origin.labels[origin.wakes[0]] ? kinds : capitalized(kinds))
        || (origin.routed ? tr('task.origin.routed.detail', 'An ongoing conversation of its work; no checked kind matched') : '');
    const { actor } = origin;
    const who = actor.label || actor.id;
    return [
        [tr('task.fact.place', 'Place'), joined([authored(place), named ? '' : authored(origin.provider)])],
        [tr('task.fact.called_by', 'What called it'), origin.wakes.some((fact) => origin.labels[fact]) ? authored(called) : escapeHtml(called)],
        [tr('task.fact.from', 'From'), who ? joined([authored(who), actor.owner ? escapeHtml(tr('places.account.you', 'you')) : '',
            actor.bot ? escapeHtml(tr('task.origin.bot', 'bot')) : '', actor.label && actor.id && actor.id !== actor.label ? authored(actor.id) : ''])
            : escapeHtml(tr('places.author_unknown', 'Author not recorded'))],
    ];
}

/** The card's origin line, written only on change; its node is made when there is first something to say and
 *  stands under the card's name, before its episodes and its latest line. Each part is one span that moves to the
 *  next line whole, as the card's meta line does, and an authored part carries its own `data-i18n-authored`. True
 *  when the DOM changed. */
export function paintOrigin(record, retained) {
    const anchor = record?.episodesEl;
    if (!anchor?.ownerDocument || !anchor.parentNode) return false;
    const parts = record.isSubagent ? [] : placeOriginParts(record.placeOrigin, record.titleEl?.textContent || '');
    const words = parts.map((part) => part.text).join(SEP);
    let el = record.originEl;
    if (!el && !words) return false;
    if (!el) {
        el = record.originEl = anchor.ownerDocument.createElement('div');
        el.className = 'chat-live-origin';
        el.dataset.liveOrigin = '';
        anchor.parentNode.insertBefore(el, anchor);
    }
    if (record.originWords === words && el.hidden === !words) return false;
    record.originWords = words;
    // A locale change usually changes one phrase. Do not replace the adjacent authored spans.
    const current = [...el.children];
    const sameShape = current.length === parts.length && parts.every((part, i) =>
        Object.hasOwn(current[i].dataset, 'i18nAuthored') === part.authored);
    const spans = parts.map((part, index) => {
        const span = sameShape ? current[index] : anchor.ownerDocument.createElement('span');
        const line = index < parts.length - 1 ? part.text + SEP : part.text;
        writeTextInPlace(span, line, retained);
        if (!sameShape && part.authored) span.dataset.i18nAuthored = '';
        return span;
    });
    if (!sameShape) el.replaceChildren(...spans);
    el.hidden = !words;
    return true;
}

/** Refresh the card's existing origin presentation before its keyed Details are painted. */
export function resayOrigin(record, retained) {
    if (!record.placeOrigin || record.isSubagent) return;
    record.originRows = placeOriginRows(record.placeOrigin);
    paintOrigin(record, retained);
}

/** Fold a carrier's origin facts into its card's record: a schedule's name and the host's `place_origin` (a row, a
 *  detail or a terminal projection as `detail`, a frame's projected one as `place`). The card's Details rows
 *  (`record.originRows`, read by the meta renderer) follow the record, and its line meets the card's name here as
 *  well: a name another writer gave it since (a start row on a portal) never leaves the place said twice. True when
 *  a fact or the line changed. */
export function noteOrigin(record, detail, place = detail?.place_origin) {
    if (!record) return false;
    const sched = detail?.schedule_name || detail?.scheduleName;
    const named = Boolean(sched) && record.scheduleName !== sched;
    if (named) record.scheduleName = sched;
    const init = typeof detail?.initiator === 'string' ? detail.initiator.trim() : '';
    const initChanged = Boolean(init) && record.initiator !== init;
    if (initChanged) record.initiator = init;
    const conv = detail?.convertible_to_project ?? detail?.convertibleToProject;
    const authoritativeConv = conv === true || record.convertibleToProject !== true
        || detail?.terminal === true || detail?.outcome_final === true;
    const convChanged = typeof conv === 'boolean' && authoritativeConv && record.convertibleToProject !== conv;
    if (convChanged) record.convertibleToProject = conv;
    const mainSent = (detail?.main_message_sent ?? detail?.mainMessageSent) === true;
    const sentChanged = mainSent && !record.mainMessageSent;
    if (sentChanged) record.mainMessageSent = true;
    const repOnly = (detail?.schedule_report_only ?? detail?.scheduleReportOnly) === true;
    const repChanged = repOnly && !record.scheduleReportOnly;
    if (repChanged) record.scheduleReportOnly = true;
    const quietChanged = noteQuiet(record, detail);
    const matCause = detail?.materialCause;
    const matChanged = typeof matCause === 'boolean' && record.materialCauseHeld !== matCause;
    if (matChanged) record.materialCauseHeld = matCause;
    const origin = record.isSubagent ? null : placeOriginOf(place);
    const placed = Boolean(origin) && JSON.stringify(origin) !== JSON.stringify(record.placeOrigin || null);
    if (placed) {
        record.placeOrigin = origin;
        record.originRows = placeOriginRows(origin);
    }
    const painted = Boolean(record.placeOrigin) && paintOrigin(record);
    return named || initChanged || convChanged || sentChanged || repChanged || quietChanged || matChanged || placed || painted;
}

/** A card's silence (`quietEffective`: who is notified and what leaves Main) and, beside it, whether that work answered
 *  someone in another place (`spokeElsewhere`: the label alone reads it, log_events.js `toldNobody`). */
export function noteQuiet(record, detail) {
    const quiet = detail?.quietEffective ?? detail?.quiet_effective, spoke = detail?.spokeElsewhere ?? detail?.spoke_elsewhere;
    const changed = (typeof quiet === 'boolean' && record.quietEffective !== quiet) || (spoke === true && record.spokeElsewhere !== true);
    if (typeof quiet === 'boolean') record.quietEffective = quiet;
    if (spoke === true) record.spokeElsewhere = true;
    return changed;
}
/** The same two facts of a card, as a row states them. */
export const quietFacts = (record) => ({ quiet_effective: record.quietEffective ?? record.historicalTerminal?.quiet_effective,
    spoke_elsewhere: record.spokeElsewhere ?? record.historicalTerminal?.spoke_elsewhere });

// Work no conversation started: Ouroboros's own wake, a turn a place called, a schedule's run.
const startedAlone = (record) => Boolean(record.placeOrigin || record.initiator === 'consciousness'
    || record.scheduleName || record.scheduleReportOnly);
const endedSilent = (record) => (typeof record.quietEffective === 'boolean'
    ? record.quietEffective : record.historicalTerminal?.quiet_effective === true);

/** Single UI consumer of the server's ``convertible_to_project`` truth (pure predicate with pre-census fallback). */
export function isCardConvertible(record, work = null) {
    if (!record || record.isSubagent) return false;
    if (typeof work?.convertible_to_project === 'boolean') return work.convertible_to_project;
    if (typeof record.convertibleToProject === 'boolean') return record.convertibleToProject;
    return !startedAlone(record) && !endedSilent(record);
}

const UNCLEAN_SELECTOR = '.model-fallback, .chat-live-card.subagent[data-finished="0"]';

/** Whether Main keeps no card of this root work: no conversation started it, it told nobody anything and it ended clean.
 *  A pure reading of the record as it stands: a late warning, a hold or an open review makes it false again. The card that
 *  holds an earlier attempt (task_episodes.js) is kept: what broke stands with what came of it. */
export function leavesMain(record) {
    const root = record?.root;  // hidden: the shell of such an attempt
    if (!root || root.hidden || record.episodeHistoryEl?.children.length || record.isSubagent
        || !startedAlone(record) || !endedSilent(record)) return false;
    const phase = record.phaseEl?.classList;
    const remainderKey = `candidate-remainder|${record.groupId}`;
    const hasRemainder = Array.isArray(record.items) && record.items.some((item) => item?.dedupeKey === remainderKey);
    const blockedByCause = typeof record.materialCauseHeld === 'boolean' ? record.materialCauseHeld : Boolean(record.causeHeld);
    return Boolean(root.dataset.portal !== '1' && record.finished && root.dataset.finished === '1'
        && phase?.contains('done') && !phase.contains('warn') && !phase.contains('error') && !phase.contains('cancelled')
        && !blockedByCause && !record.cancelRunBtn && !record.resumeRunBtn && !record.closeRunBtn
        && !isCardConvertible(record)
        && !record.reviewGateTotal && !record.reviewGateLine
        && !reviewGroupCounts(record.reviewController?.groups).activeCount
        && !record.historyRetentionProblem && !hasRemainder
        && !record.historicalUnavailable && !record.historicalUnconfirmed && !root.dataset.receipt
        && !root.querySelector?.(UNCLEAN_SELECTOR));
}

/**
 * The cards of `leavesMain` that still stand in Main's feed, each for its reader. One he has on the screen as it ends, or
 * came to by a door, a quote or a link, stands until it is out of sight and the feed rests, as a settled question's copy
 * does (chat_reading_position.js `whenResting`, `unseen`); one no frame has painted yet (a page of history) never comes.
 * `place(record)` is the room's one placement of a card, which asks `settle`, then `stands`; `reading` owns the viewport.
 */
export function createQuietCards({ isMain, feed, reading, place }) {
    const standing = new Set(), unpainted = new Set();
    function noteUnpainted(record) {
        if (!unpainted.size) requestAnimationFrame(() => unpainted.clear());
        unpainted.add(record);
    }
    const leave = () => {
        for (const record of [...standing]) if (reading.unseen(record.root)) go(record);
        return !standing.size;
    };
    function stay(record) {
        standing.add(record);
        reading.whenResting(leave);
    }
    function go(record) {
        const { root } = record;
        if (!root.isConnected) return void standing.delete(record);
        // A focus left on the card (a jump's own) or in it holds nothing out of sight: with the card gone the feed takes
        // the keyboard on.
        if (historyNodeIsHeld(root, undefined, undefined, false)) return;
        const focused = root.contains(root.ownerDocument.activeElement);
        standing.delete(record);
        noteUnpainted(record);
        reading.mutate(() => { place(record); return true; }, { excludeAnchorNode: root });
        if (focused && !root.isConnected) {
            if (!feed.hasAttribute('tabindex')) feed.setAttribute('tabindex', '-1');
            feed.focus({ preventScroll: true });
        }
    }
    return {
        stands: (record) => !isMain || !leavesMain(record) || standing.has(record),
        settle(record) {
            if (!isMain || record.isSubagent) return;
            const drawn = record.root.parentNode === feed;
            if (!drawn) noteUnpainted(record);
            if (!leavesMain(record)) standing.delete(record);
            else if (drawn && !unpainted.has(record)) stay(record);
        },
        /** Someone came to this card: it stands at its place again. */
        show(record) {
            if (!isMain || !leavesMain(record)) return;
            stay(record);
            place(record);
        },
        /** The reader is back in Main: none of them waits for him there. */
        back() { for (const record of [...standing]) go(record); },
    };
}
