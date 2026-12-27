// One delegated-run observation as a task-card timeline row (#1350). The typed
// `delegated_activity` progress field is produced by ouroboros/delegate_activity.py:
// an exact run-journal range (after_seq, source.read_through], its executor's
// attributed words, thinking, problems and technical events, the retained source
// ref and any range not read yet. This module only projects those facts; it never
// reads the frame's text to decide what is speech.
//
// Identity: every event of an exact record belongs to one part (a joined delta part
// names each fragment's seq and Unicode code point offset in `cuts`) or to the technical seq runs,
// or is a gap inside its range (an event not read whole): no row claims it, it stays visible
// until a later read covers it, and no words join across it.
// `reconcileDelegatedItems` walks a card's items in timeline order and presents each
// (run_id, seq) once while its identity detail fits: a later record shows
// only what no earlier row showed, and one wholly shown before is hidden. The same
// pass runs live, after a reload and after a reconnect, so they agree. Cut/run-budget
// fallbacks disclose possibly repeated text/counts and retain the source. Window rows
// (an engine without the stream) have no seq and stay as they are; a
// provisional window (a failed exact read) folds once exact records cover its range, holes included.
// An engine-keyed utterance (`speech.key` within its run and actor) is one utterance
// in any record: once its complete text exists in the card (its own, or one joining several
// drafts, whose keys `speech.joined` names), its first visible part
// shows it and every other part folds; until then its draft pieces, seq-projected and
// never joined across unread or unshown events or by window rows, show in proven seq groups,
// each keeping its preview note and source. An abandoned draft is marked; the typed final
// answer is its own disclosure. Equal words are never compared to decide identity.
//
// Presentation (DESIGN "Conversation activity block"): the executor's messages are
// readable in the row without a second Expand; thinking sits behind one labelled
// disclosure; technical events are one count line whose ordered detail and source
// downloads open with the row's own Expand; problems and unread ranges stay
// visible. The row is host progress: it never claims a card's title, nor a root's collapsed
// line (promote/human false); on a helper's card its newest message is the helper's last word
// (`newestMessage`, helper_words.js). Consecutive silent rows of one run read as one row.
import { escapeHtmlAttr, escapeHtmlText as escapeHtml, plainActivityText, renderMarkdown } from './utils.js';
import { taskSourceDownloadUrl } from './api_client.js';
import { fmt, tr, tx } from './i18n.js';

const RECENT_TECHNICAL = 24;
// A silent stretch row lists every folded observation's source; past this many the
// next silent observation opens a new row, so each row's list stays short.
const STRETCH_MEMBERS = 40;

export function delegatedActivityOf(evt) {
    const activity = evt?.delegated_activity;
    return activity && typeof activity === 'object' && activity.run_id && Array.isArray(activity.parts)
        ? activity : null;
}

function actorLabel(actor) {
    return actor ? String(actor).split('/').join(' · ') : 'executor';
}

function partsOf(activity) {
    return (activity.parts || []).filter((part) => part && typeof part === 'object' && typeof part.text === 'string');
}

function isExact(activity) {
    return activity.source?.kind === 'run_events' && Number.isInteger(activity.after_seq)
        && Number.isInteger(activity.source.read_through);
}

/** The last seq a record read, or a window's observed cursor. */
const endOf = (activity) => activity.source?.read_through ?? activity.through_seq;

function spanText(after, through) {
    return `seq ${Number(after || 0) + 1}–${through}`;
}

// -- seq interval sets: sorted, merged, inclusive [lo, hi] pairs -------------------------

function claim(list, lo, hi) {
    if (!(hi >= lo)) return list;
    const out = [];
    let next = [lo, hi];
    for (const [a, b] of list) {
        if (b + 1 < next[0]) out.push([a, b]);
        else if (next[1] + 1 < a) { out.push(next); next = [a, b]; }
        else next = [Math.min(a, next[0]), Math.max(b, next[1])];
    }
    out.push(next);
    return out.sort((x, y) => x[0] - y[0]);
}

function has(list, seq) {
    return list.some(([a, b]) => seq >= a && seq <= b);
}

function overlapCount(list, lo, hi) {
    return list.reduce((sum, [a, b]) => sum + Math.max(0, Math.min(b, hi) - Math.max(a, lo) + 1), 0);
}

function covers(list, lo, hi) {
    return hi < lo || overlapCount(list, lo, hi) === hi - lo + 1;
}

function firstFree(list, lo, hi) {
    let seq = lo;
    for (const [a, b] of list) {
        if (b < seq) continue;
        if (a > seq) break;
        seq = b + 1;
    }
    return seq <= hi ? seq : null;
}

// Report what remains unaccounted for without enumerating a gap's seqs.
function remainingSpans(list, lo, hi) {
    const remaining = [];
    for (const [a, b] of list) {
        if (b < lo) continue;
        if (a > hi) break;
        if (lo < a) remaining.push([lo, a - 1]);
        lo = b + 1;
    }
    if (lo <= hi) remaining.push([lo, hi]);
    return remaining;
}

// The producer's reasons for events inside a read range that did not reach it whole
// (ouroboros/delegate_activity.py::_holes).
const NOT_READ_WHOLE = new Set(['not_served', 'unreadable', 'not_read']);

/** Claim what an exact record read: its range less the events it names as not read whole,
 * which no row shows and nothing may be joined across. */
function claimRead(list, activity) {
    const lo = activity.after_seq + 1, hi = activity.source.read_through;
    const inside = (activity.gaps || []).filter((gap) => NOT_READ_WHOLE.has(gap.reason)
        && Number(gap.after_seq) + 1 >= lo && Number(gap.through_seq) <= hi)
        .sort((a, b) => Number(a.after_seq) - Number(b.after_seq));
    let next = lo;
    for (const gap of inside) {
        list = claim(list, next, Number(gap.after_seq));
        next = Math.max(next, Number(gap.through_seq) + 1);
    }
    return claim(list, next, hi);
}

// -- one record against what earlier rows already showed ---------------------------------

function projectPart(part, claimed) {
    if (!Number.isInteger(part.seq)) return { part, text: part.text };
    const fragments = [[part.seq, 0], ...(Array.isArray(part.cuts) ? part.cuts : [])];
    const last = Number.isInteger(part.last_seq) ? part.last_seq : part.seq;
    const fresh = fragments.findIndex(([seq]) => !has(claimed, seq));
    if (fresh >= 0) {
        const [start, offset] = fragments[fresh];
        const repeats = fragments.slice(fresh + 1).some(([seq]) => has(claimed, seq)) || has(claimed, last);
        // Python's cuts count Unicode code points, not JavaScript's UTF-16 code units.
        return { part, ...(fresh ? { text: Array.from(part.text).slice(offset).join(''), continued: true, start }
            : { text: part.text }), ...(repeats ? { repeats } : {}) };
    }
    if (has(claimed, last)) return null;
    // The unseen fragments lie past what this record's preview or cut budget can locate.
    return part.cuts_truncated ? { part, text: part.text, repeats: true } : { part, text: '', beyondPreview: true };
}

// -- engine speech identity ----------------------------------------------------------------

function scopeOf(activity, actor, key) {
    return JSON.stringify([activity.run_id, actor || '', key]);
}

function speechScope(activity, part) {
    const key = part.kind === 'message' && !part.final ? part.speech?.key : null;
    return typeof key === 'string' && key ? scopeOf(activity, part.actor, key) : null;
}

/** An unkeyed message's own event (its seq, a number, is never a key): another record may prove which drafts it joined. */
function eventScope(activity, part) {
    return isExact(activity) && Number.isInteger(part.last_seq) ? scopeOf(activity, part.actor, part.last_seq) : null;
}

const pieceStart = (piece) => piece.start ?? piece.part.seq;
const pieceEnd = (piece) => piece.part.last_seq ?? piece.part.seq;
const wholePiece = (piece) => !piece.repeats && !piece.beyondPreview && !piece.part.truncated && !piece.part.cuts_truncated;

/** A terminal read can supply both sides of an already delivered live fragment. Order by
 * journal seq before testing adjacency, not by row delivery. Join only whole pieces, over
 * read events with no omitted speech of this key (or speech of unknown key). */
function draftGroups(pieces, read, unshown, unproven) {
    const groups = [];
    let through = -1, previousWhole = false;
    for (const piece of pieces.sort((a, b) => pieceStart(a) - pieceStart(b))) {
        const group = groups.at(-1), previous = group?.at(-1);
        const start = pieceStart(piece), end = pieceEnd(piece);
        const whole = wholePiece(piece) && covers(read, start, end);
        if (previousWhole && whole && pieceEnd(previous) === through && through < start
            && covers(read, through + 1, start - 1) && !overlapCount(unshown, through + 1, start - 1)
            && !overlapCount(unproven, through + 1, start - 1)) {
            group.push(piece);
        } else {
            groups.push([piece]);
        }
        through = Math.max(through, end);
        previousWhole = whole;
    }
    return groups;
}

/** Claim fragments in the same order as their timeline rows. Assemble the keyed draft
 * separately in journal order; a bounded window has no seq and joins nothing. */
function speechIndex(activities) {
    const utterances = new Map();
    const of = (scope) => utterances.get(scope)
        || utterances.set(scope, { complete: null, abandoned: false, pieces: [], groups: [] }).get(scope);
    // Before any draft is read: one text that joined several is the complete text of each, so they are one utterance,
    // with its own event, which a record that could not name them (a recovery's, beside the feed's) holds unkeyed.
    for (const activity of activities) {
        for (const part of partsOf(activity)) {
            const scope = speechScope(activity, part);
            for (const key of scope && Array.isArray(part.speech.joined) ? [...part.speech.joined, part.last_seq] : []) {
                utterances.set(scopeOf(activity, part.actor, key), of(scope));
            }
        }
    }
    const claimed = new Map();
    const unshown = new Map();
    const unproven = new Map();
    for (const activity of activities) {
        const run = activity.run_id;
        leftOut(activity, unshown, unproven);
        for (const part of partsOf(activity)) {
            const scope = speechScope(activity, part);
            const utterance = scope ? of(scope) : utterances.get(eventScope(activity, part));
            if (!utterance) continue;
            if (part.speech?.op === 'complete') {
                // A window row's complete text is bounded: an exact record's takes its place.
                if (!utterance.complete || (isExact(activity) && !isExact(utterance.complete.activity))) {
                    utterance.complete = { part, activity };
                }
                continue;
            }
            const piece = isExact(activity) && Number.isInteger(part.seq) && projectPart(part, claimed.get(run) || []);
            // A copy of a joined text's event keeps its record's source, though a row before it said the words.
            if (piece || !scope) utterance.pieces.push({ ...piece, from: activity });
        }
        for (const mark of Array.isArray(activity.speech_abandoned) ? activity.speech_abandoned : []) {
            if (typeof mark?.key === 'string' && mark.key) of(scopeOf(activity, mark.actor, mark.key)).abandoned = true;
        }
        if (isExact(activity)) claimed.set(run, claimRead(claimed.get(run) || [], activity));
    }
    for (const [scope, utterance] of utterances) {
        if (!utterance.pieces.length || utterance.complete) continue;
        const run = utterance.pieces[0].from.run_id;
        utterance.groups = draftGroups(utterance.pieces, claimed.get(run) || [], unshown.get(scope) || [], unproven.get(run) || []);
    }
    return { utterances, owners: new Set(), spoke: new Set() };
}

/** Where a record read speech its preview did not keep: each keyed piece it names (`speech_omitted`) under its
 * utterance, and the whole range of a record that cannot say which (an older record, or past the list's bound). */
function leftOut(activity, unshown, unproven) {
    if (!isExact(activity)) return;
    const named = Array.isArray(activity.speech_omitted) ? activity.speech_omitted : null;
    if (Number(activity.omitted?.message || 0) && (!named || activity.speech_omitted_truncated)) {
        unproven.set(activity.run_id, claim(unproven.get(activity.run_id) || [], activity.after_seq + 1, activity.source.read_through));
    }
    for (const piece of named || []) {
        if (typeof piece?.key !== 'string' || !piece.key || !Number.isInteger(piece.seq)) continue;
        const scope = scopeOf(activity, piece.actor, piece.key);
        unshown.set(scope, claim(unshown.get(scope) || [], piece.seq, Number.isInteger(piece.last_seq) ? piece.last_seq : piece.seq));
    }
}

/** The producer's exact words, including their whitespace. */
function joinedPieces(pieces) {
    if (pieces.length === 1) return pieces[0];
    return { part: pieces[0].part, text: pieces.map((piece) => piece.text).join(''), pieces };
}

/** One part under its utterance, in timeline order. A keyed utterance with a complete text
 * shows it at its first part and folds every other; without one each group of its draft
 * shows joined at the group's first piece and folds the rest, the first view marked when
 * abandoned. A typed final answer folds once the same run and actor spoke before it. */
function speak(activity, part, shown, speech) {
    const voice = scopeOf(activity, part.actor, '');
    if (part.final) return shown && { ...shown, answer: { folded: speech.spoke.has(voice) } };
    const utterance = speech.utterances.get(speechScope(activity, part) || eventScope(activity, part));
    if (utterance?.complete) {
        if (speech.owners.has(utterance)) return null;
        speech.owners.add(utterance);
        speech.spoke.add(voice);
        const { part: complete, activity: from } = utterance.complete, pieces = utterance.pieces;
        // `told`: the record that brought its latest words. A complete text its draft had already told brings none, nor does
        // a copy of its event read after them.
        const worded = pieces.filter((piece) => piece.text);
        const told = worded.length && worded.map((piece) => piece.text).join('') === complete.text ? worded.at(-1).from : from;
        return { part: complete, text: complete.text, from, told, updated: complete.updated === true,
            sources: [...pieces.map((piece) => piece.from), from] };
    }
    const group = utterance?.groups.find((pieces) => pieces.some((piece) => piece.part === part));
    const view = group ? group[0].part === part && joinedPieces(group) : shown;
    // Only whitespace so far (the space between words, read alone): it joins the words around it, never a row.
    if (!view || (!view.beyondPreview && !view.text.trim())) return null;
    if (part.kind === 'message') speech.spoke.add(voice);
    if (!utterance?.abandoned) return view;
    const first = !speech.owners.has(utterance);
    speech.owners.add(utterance);
    return { ...view, dropped: true, ...(first && { abandoned: true }) };
}

function projectTechnical(activity, claimed) {
    const technical = activity.technical;
    if (!technical?.count) return null;
    const recent = (technical.recent || []).filter((row) => !Number.isInteger(row.seq) || !has(claimed, row.seq));
    if (Array.isArray(technical.seqs) && isExact(activity)) {
        const fresh = technical.seqs.reduce((sum, [a, b]) => sum + (b - a + 1) - overlapCount(claimed, a, b), 0);
        const first = technical.seqs.map(([a, b]) => firstFree(claimed, a, b)).find((seq) => seq !== null);
        return fresh ? { count: fresh, of: technical.count, labels: technical.labels || [], otherKinds: technical.other_kinds || 0,
            recent, recentOmitted: technical.recent_omitted || 0, since: first ?? null, partial: fresh < technical.count } : null;
    }
    // No seq runs (window rows, or a record past its run bound): counted as reported.
    const lo = Number(activity.after_seq || 0) + 1, hi = Number(activity.source?.read_through ?? activity.through_seq);
    return { count: technical.count, of: technical.count, labels: technical.labels || [], otherKinds: technical.other_kinds || 0,
        recent, recentOmitted: technical.recent_omitted || 0, since: null, partial: false,
        inexact: isExact(activity) && overlapCount(claimed, lo, hi) > 0 };
}

function isSuperseded(activity, coverage) {
    return Boolean(activity.source?.provisional)
        && covers(coverage, Number(activity.after_seq || 0) + 1, Number(activity.through_seq));
}

/** One record against the card: `claimed`, what earlier rows showed; `observed`, every exact range read, which
 * supersedes a provisional window and answers its "not shown" lines; `coverage`, the events read whole, which alone
 * answers whether a hole was read whole. `unreadableSeen` also includes unreadable lines already reported as such;
 * they can suppress duplicate reports, but never certify a read. */
function project(activity, claimed, observed, coverage, speech = speechIndex([activity]), unreadableSeen = coverage) {
    const exact = isExact(activity);
    const superseded = isSuperseded(activity, observed);
    const gaps = [];
    let accounted = claimed;
    for (const gap of superseded ? [] : activity.gaps || []) {
        const lo = Number(gap.after_seq) + 1, hi = Number(gap.through_seq);
        if (exact && gap.reason === 'unreadable') {
            for (const [a, b] of unreadableSeen) accounted = claim(accounted, Math.max(lo, a), Math.min(hi, b));
            for (const [a, b] of remainingSpans(unreadableSeen, lo, hi)) gaps.push({ ...gap, after_seq: a - 1, through_seq: b });
        } else if (!covers(NOT_READ_WHOLE.has(gap.reason) ? coverage : observed, lo, hi)) {
            gaps.push(gap);
        }
    }
    const parts = superseded ? [] : partsOf(activity).map((part, at) => ({ at, ...speak(activity, part,
        exact ? projectPart(part, accounted) : { part, text: part.text }, speech) })).filter((shown) => shown.part);
    const technical = superseded ? null : projectTechnical(activity, accounted);
    const omitted = Object.entries(activity.omitted || {}).filter(([, n]) => n);
    // An overlap proves only those earlier events were shown. A bounded reread
    // can omit a new tail, whose warning and source must remain visible.
    const fullyShown = exact && covers(claimed, Number(activity.after_seq) + 1, activity.source.read_through);
    // Words shown here from other records (joined draft pieces; a complete text and the draft it
    // replaced) keep those records' sources one click away, though their own rows folded.
    const sources = [activity, ...parts.flatMap((shown) => [...(shown.sources || []), ...(shown.pieces || []).map((piece) => piece.from)])];
    const view = { activity, parts, technical, gaps, omitted, superseded, fullyShown, sources };
    view.empty = !view.parts.length && !view.technical && !view.gaps.length && !superseded
        && !(omitted.length && !fullyShown) && !activity.source?.rows_omitted;
    view.silent = !view.empty && !view.parts.length && !view.gaps.length && !superseded && !omitted.length
        && !activity.source?.provisional && !activity.source?.rows_omitted && Boolean(view.technical);
    return view;
}

function absorb(head, view) {
    const first = head.technical;
    const stretch = head.stretch || (head.stretch = { members: [head.activity], count: first.count, since: first.since,
        labels: new Map(first.labels), otherKinds: first.otherKinds, recent: [...first.recent],
        recentOmitted: first.recentOmitted });
    const next = view.technical;
    stretch.members.push(view.activity);
    head.sources.push(view.activity);
    stretch.count += next.count;
    for (const [label, n] of next.labels) stretch.labels.set(label, (stretch.labels.get(label) || 0) + n);
    stretch.otherKinds = Math.max(stretch.otherKinds, next.otherKinds);
    stretch.recentOmitted += next.recentOmitted + Math.max(0, stretch.recent.length + next.recent.length - RECENT_TECHNICAL);
    stretch.recent = [...stretch.recent, ...next.recent].slice(-RECENT_TECHNICAL);
}

// An older backfill opens its own row. Never replace newer recent detail with older
// detail or claim a single stretch across a hole or an unsequenced preview.
function followsTechnical(head, view) {
    const previous = head.stretch?.members.at(-1) || head.activity;
    const after = previous.source?.read_through;
    return !head.technical.partial && !view.technical.partial && head.technical.since !== null
        && Number.isInteger(after) && view.technical.since === after + 1;
}

// What decides a row's markup for one fixed record: its identity-bearing shape, not its text.
// A keyed part shows words from the records that hold its complete text or its later draft
// pieces, named here, so a same-length correction or a new piece still re-renders the row.
function signature(view) {
    const technical = view.stretch || view.technical;
    const origin = (from) => from ? [from.after_seq, endOf(from), from.source?.events, from.source?.ref?.path] : null;
    return JSON.stringify([view.hidden, view.silent, view.superseded, view.fullyShown,
        typeof view.journalRetryable === 'boolean' ? view.journalRetryable : null,
        view.parts.map((shown) => [shown.part.seq ?? null, shown.text.length, Boolean(shown.continued || shown.repeats || shown.beyondPreview),
            origin(shown.from), Boolean(shown.updated), Boolean(shown.abandoned), shown.answer ? shown.answer.folded : null,
            (shown.pieces || []).map((piece) => [origin(piece.from), pieceStart(piece), pieceEnd(piece), piece.text.length,
                Boolean(piece.repeats || piece.beyondPreview || piece.part.truncated)])]),
        technical && [technical.count, technical.since ?? null, technical.recent.length, Boolean(technical.partial || technical.inexact),
            [...(technical.labels || [])]], view.sources.map(origin),
        view.gaps.map((gap) => [gap.after_seq, gap.through_seq])]);
}

const heldProjections = new WeakMap();

/** Whether a row waits until the reader lets go: one held as drawn, or a new one that could show its words again. */
export function heldDelegatedRow(record, item) {
    return Boolean(heldProjections.get(record)?.has(item));
}

/** Whether a drawn row would still show each of its texts in its own place, grown or not, an open answer open, and count no fewer events. */
const countOf = ({ stretch, technical }) => (stretch || technical)?.count || 0;
const keeps = (shown, next) => shown.hidden || !next.hidden && countOf(next) >= countOf(shown) && shown.parts.every(({ at, text, answer }) =>
    next.parts.some((now) => now.at === at && now.text.startsWith(text.trimEnd()) && (answer?.folded || !now.answer?.folded)));

/**
 * Every delegated row with its view, in timeline order: each (run_id, seq) once within the disclosed identity budgets,
 * provisional windows folded once covered, and silent rows of one run shown as its first row. Writes nothing on the rows.
 */
function projectItems(record) {
    const observed = new Map();
    const coverage = new Map();
    for (const item of record?.items || []) {
        const activity = item.activity;
        if (activity && isExact(activity)) {
            observed.set(activity.run_id, claim(observed.get(activity.run_id) || [], activity.after_seq + 1, activity.source.read_through));
            coverage.set(activity.run_id, claimRead(coverage.get(activity.run_id) || [], activity));
        }
    }
    const speech = speechIndex((record?.items || []).map((item) => item.activity)
        .filter((activity) => activity && !isSuperseded(activity, observed.get(activity.run_id) || [])));
    // A later permanent journal refusal changes the truth of earlier rows too.
    // Keep raw row metadata intact, but project one current retryability fact per
    // run so live and replay views repaint consistently without another read.
    const journalRetryability = new Map();
    for (const item of record?.items || []) {
        const activity = item.activity;
        if (!activity?.run_id) continue;
        const facts = [activity.source?.retryable,
            ...(activity.gaps || []).map((gap) => gap?.retryable)];
        if (facts.includes(false)) journalRetryability.set(activity.run_id, false);
        else if (facts.includes(true) && !journalRetryability.has(activity.run_id)) {
            journalRetryability.set(activity.run_id, true);
        }
    }
    const claimed = new Map(), unreadable = new Map();
    const views = [];
    let stretch = null;
    for (const item of record?.items || []) {
        const activity = item.activity;
        if (!activity) { stretch = null; continue; }
        const run = activity.run_id;
        const read = coverage.get(run) || [];
        let seen = unreadable.get(run) || read;
        const view = project(activity, claimed.get(run) || [], observed.get(run) || [], read, speech, seen);
        view.journalRetryable = journalRetryability.get(run);
        if (isExact(activity)) {
            claimed.set(run, claimRead(claimed.get(run) || [], activity));
            for (const gap of view.gaps) if (gap.reason === 'unreadable') seen = claim(seen, gap.after_seq + 1, gap.through_seq);
            unreadable.set(run, seen);
        }
        view.hidden = view.empty;
        if (view.silent && stretch?.activity.run_id === run && followsTechnical(stretch, view)
            && (stretch.stretch?.members.length || 1) < STRETCH_MEMBERS) {
            absorb(stretch, view);
            view.hidden = true;
        } else if (!view.hidden) {
            stretch = view.silent ? view : null;
        }
        views.push([item, view]);
    }
    // What a failed save lost opens from another read that saved the same events, though its own row folded.
    const saved = views.map(([{ activity }]) => activity).filter(({ source }) => source?.ref);
    for (const [, view] of views) view.sources = view.sources.flatMap((from) => from.source?.retained !== false ? from
        : [from, ...saved.filter((copy) => copy.run_id === from.run_id && copy.after_seq < endOf(from) && from.after_seq < endOf(copy))]);
    return views;
}

/**
 * Give every delegated row its view (`projectItems`). A paint may reconsider its held rows; model-only readers leave their
 * painted views (and source links) in place until that paint can proceed.
 * `delegatedDrawn` is what a row's node shows: only drawing sets it, however often the row is projected before. Without it a row is undrawn.
 */
export function reconcileDelegatedItems(record, interaction) {
    const views = projectItems(record);
    // Speech and technical observations move between lines of the same run. When a line the reader holds would change
    // (a plain frame may grow it, never take its words), every line the run has drawn stays as drawn, so old and new owners
    // cannot both show the same words. An undrawn one waits where it could take some: above those (an older page), or starting
    // before what they show ends (a repeated read, a page back). Lines drawn since go on until one is held too, or would show less.
    if (interaction !== undefined) {
        const before = heldProjections.get(record), held = new Set();
        if (interaction) for (const [item, view] of views) {
            if (!item.delegatedDrawn || !interaction.holds(item) || item.delegatedSignature === signature(view) && keeps(item.delegatedDrawn[0], view)) continue;
            const rows = views.filter(([row]) => row.activity.run_id === item.activity.run_id);
            const drawn = rows.filter(([row]) => row.delegatedDrawn);
            const goesOn = before?.has(item) && drawn.every(([row, next]) => before.has(row) || keeps(row.delegatedDrawn[0], next));
            const kept = goesOn ? drawn.filter(([row]) => before.has(row)) : drawn;
            const last = rows.indexOf(kept.at(-1)), end = Math.max(...kept.flatMap(([row]) => row.delegatedDrawn[0].sources.map(endOf)));
            rows.forEach(([row], index) => { if (index <= last || row.activity.after_seq < end) held.add(row); });
            interaction.defer(item);
        }
        heldProjections.set(record, held);
    }
    const changed = [];
    for (const [item, view] of views) {
        const next = heldDelegatedRow(record, item) ? item.delegatedDrawn : [view, signature(view)];
        if (!next) continue;
        if (item.delegatedSignature !== next[1]) changed.push(item);
        [item.delegatedView, item.delegatedSignature] = next;
        if (interaction !== undefined) item.delegatedDrawn = next;
    }
    return changed;
}

/** The projection a row renders; a row outside a reconciled card stands alone. */
export function delegatedLineView(item) {
    if (item.delegatedView?.activity === item.activity) return item.delegatedView;
    return project(item.activity, [], [], []);
}

/** The newest message on a card, as its rows show it: `{ text, at, attempt }`, the time and the attempt those of the record
 *  that brought its latest words, with `message`, which draft they are where it still streams, and `withdrawn`, the drafts
 *  taken back. A complete text stands whole and a draft as far as it is written; a range read again brings nothing, and an
 *  abandoned draft, a thought, a problem or a count is no message. Rows that wait for a paint, or for the reader to let go,
 *  are read as they will be shown and stay as they are. */
export function newestMessage(record) {
    const items = (record?.items || []).filter((item) => item.activity);
    const current = !heldProjections.get(record)?.size && items.every((item) => item.delegatedView?.activity === item.activity);
    const views = current ? items.map((item) => [item, item.delegatedView]) : projectItems(record);
    const withdrawn = new Set(), brought = new Map();  // a record of the run → the last message it brought words of, whichever row shows it
    const lastSeq = ({ part, pieces }) => pieceEnd(pieces?.at(-1) || { part }) ?? -1;
    for (const [item, view] of views) for (const shown of view.parts) {
        if (shown.dropped) withdrawn.add(speechScope(item.activity, shown.part));
        if (shown.part.kind !== 'message' || shown.dropped || !shown.text.trim()) continue;
        const from = shown.told || shown.pieces?.at(-1).from || shown.from || item.activity, known = brought.get(from);
        if (!known || lastSeq(shown) >= lastSeq(known)) brought.set(from, shown);
    }
    const last = items.findLast((item) => brought.has(item.activity));
    const { part, text } = brought.get(last?.activity) || {};
    return { withdrawn, ...(last && { text, at: last.sourceTs, attempt: last.attempt }),
        ...(part?.speech?.op === 'fragment' && { message: speechScope(last.activity, part) }) };
}

// -- presentation --------------------------------------------------------------------------

function countsLine(technical, seq = true) {
    const count = Number(technical?.count || 0);
    if (!count) return '';
    const labels = technical.labels instanceof Map ? [...technical.labels] : technical.labels || [];
    const kinds = labels.map(([label, n]) => `${label} ×${n}`);
    if (technical.otherKinds) kinds.push(`+${technical.otherKinds} other kinds`);
    const head = `${count} technical event${count === 1 ? '' : 's'}${seq && technical.since ? ` since seq ${technical.since}` : ''}`;
    const note = technical.partial ? ` (${technical.of - count} of this observation's shown elsewhere; kinds cover all ${technical.of})`
        : technical.inexact ? ' (may include events counted above)' : '';
    return [head + note, ...kinds].join(' · ');
}

function gapLine(gap, activity, journalRetryable) {
    const run = activity.run_id;
    if (NOT_READ_WHOLE.has(gap.reason)) {
        return `Not read whole: ${spanText(gap.after_seq, gap.through_seq)} (${gap.reason}). An utterance around it may lack words; the retained source keeps every line served.`;
    }
    if (gap.reason === 'stream_end_before_fence') {
        return `Not shown: ${spanText(gap.after_seq, gap.through_seq)} (stream ended before the observed cursor); coverage unresolved on run ${run}.`;
    }
    // After the engine refused the run's event stream its own `retryable` says whether a later wait can read
    // the rest, and a refusal for good since then (the run's current fact) answers every earlier promise of a read;
    // the range and the engine's code stay quiet in the row's Expand.
    if (gap.retryable === false || journalRetryable === false) {
        return "Not all of this run's events are shown: its journal can no longer be read, so waiting again will not show the rest. The run's result is reported separately.";
    }
    if (gap.retryable === true) {
        return `${tx("Not all of this run's events are shown yet: the engine could not read its journal.")} ${tx(gap.final
            ? 'Another wait on the run tries again.' : "The rest is read at the run's next advance or its end.")}`;
    }
    const span = spanText(gap.after_seq, gap.through_seq);
    if (gap.final) {
        return `Not shown: ${span} (${gap.reason}). The wait returned before reading them; they remain on run ${run}'s journal, and another wait on the run reads them.`;
    }
    return `Not shown yet: ${span} (${gap.reason}); read at the run's next advance or its end.`;
}

function whoOf(view) {
    const activity = view.activity;
    const speakers = view.parts.map(({ part }) => part.actor).filter(Boolean);
    const workers = (view.technical?.recent || activity.technical?.recent || []).map((row) => row.actor).filter(Boolean);
    const actors = [...new Set(speakers.length ? speakers : workers.length ? workers
        : [activity.latest_message?.actor].filter(Boolean))];
    return actors.length ? actors.map(actorLabel).join(', ') : 'executor';
}

function sourceLink(activity, label) {
    const ref = activity.source?.ref;
    const url = taskSourceDownloadUrl(activity.task_id, ref);
    if (!url) return '';
    const name = String(ref.path).split('/').at(-1);
    return `<a class="chat-delegated-source" href="${escapeHtmlAttr(url)}" download="${escapeHtmlAttr(name)}">${escapeHtml(label)}</a>`;
}

// Where an original this row cannot link stands: on the run's journal, unless the engine refused that journal.
// Its own `retryable` rides the record's source or a gap: any false is for good, else true is this time.
function unlinked(activity, onJournal, forGood, thisTime, journalRetryable) {
    const refused = typeof journalRetryable === 'boolean' ? [journalRetryable]
        : [activity.source, ...(activity.gaps || [])].map((fact) => fact?.retryable);
    return refused.includes(false) ? forGood : refused.includes(true) ? thisTime : onJournal;
}

/** What the preview left out, counted, and where it is whole: `source` for a retained original, else the run's journal. */
function omittedLine({ activity, omitted, journalRetryable }, source) {
    return `Not in this row: ${omitted.map(([kind, n]) => `${n} ${kind}`).join(', ')}${source || unlinked(activity,
        " (on the run's journal)", ' (they can no longer be read)', ' (not read yet)', journalRetryable)}.`;
}

function sourceRange(activity) {
    const source = activity.source || {};
    const range = spanText(activity.after_seq, source.read_through ?? activity.through_seq);
    return Number.isSafeInteger(source.events) && source.events >= 0
        ? `${range} (${source.events} ${source.events === 1 ? 'event' : 'events'})` : range;
}

function sourceHtml(activity, { compact = false, journalRetryable, slices = [activity] } = {}) {
    const source = activity.source || {};
    const range = spanText(activity.after_seq, source.read_through ?? activity.through_seq);
    if (source.kind === 'timeline_window') {
        const originals = unlinked(activity, "exact originals stay on the run's journal",
            "the run's journal can no longer be read", "the engine could not read the run's journal",
            journalRetryable);
        return escapeHtml(`Bounded timeline window of run ${activity.run_id} (${source.reason || 'exact event stream unavailable'}); ${originals}.`);
    }
    // The ranges and counts describe observations. Several slices can open the same retained file.
    const ranges = [...new Set(slices.map(sourceRange))].join(', ');
    const link = sourceLink(activity, `${ranges} · Download original (${source.ref?.size} bytes)`);
    if (link) return link;
    const lost = unlinked(activity, "originals stay on the run's journal", 'originals can no longer be read',
        "the engine could not read the run's journal", journalRetryable);
    const availability = source.retained === false
        ? ` (retention failed; ${lost})`
        : typeof journalRetryable === 'boolean' ? ` (${lost})` : '';
    const citation = compact ? range : fmt('Source: run {run} {range}', { run: activity.run_id, range });
    return escapeHtml(citation + availability);
}

function sourcesHtml(sources, journalRetryable) {
    const originals = new Map();
    for (const activity of sources) {
        const key = taskSourceDownloadUrl(activity.task_id, activity.source?.ref) || activity;
        if (!originals.has(key)) originals.set(key, []);
        originals.get(key).push(activity);
    }
    const compact = originals.size > 1;
    const lines = [...originals.values()].map((slices) => sourceHtml(slices[0], { compact, slices, journalRetryable }));
    return `${compact ? `${escapeHtml(tx('Full sources:'))} ` : ''}${lines.join(' · ')}`;
}

// Translations can move the link, but cannot change it or introduce HTML.
function sourceSentence(template, link) {
    const translated = fmt(template);
    const text = translated.split('{source}').length === 2 ? translated : template;
    return escapeHtml(text).replace('{source}', () => link);
}

/** Headline of one projected row. */
export function delegatedHeadline(view) {
    const run = String(view.activity.run_id);
    if (view.superseded) return `${whoOf(view)} · window view (superseded) · ${run}`;
    return view.silent ? `${whoOf(view)} · technical activity · ${run}` : `${whoOf(view)} · ${run}`;
}

/** The row body: messages first, then problems, one Thinking disclosure, counts, gaps. */
export function delegatedActivityBodyHtml(view, { expanded = false } = {}) {
    const activity = view.activity;
    // Speakers are labelled only when words or thoughts come from more than one; a
    // problem names its actor in its own line.
    const named = new Set(view.parts.filter(({ part }) => part.kind !== 'problem').map(({ part }) => part.actor)).size > 1;
    const actor = ({ part }) => (named ? `<span class="chat-delegated-actor">${escapeHtml(actorLabel(part.actor))}</span>` : '');
    const full = sourceLink(activity, tx('open the full source'));
    // A truncated preview already ends in the shared omission note (length included);
    // the row adds where the whole text is, one click away. A complete text replacing its streamed draft says so when they differ; the
    // row's source holds the draft.
    const notes = (shown) => {
        const draft = shown.updated && sourceLink(activity, tx('the full source'));
        return [...(shown.pieces || [shown]).map((piece, index) => {
            const out = [];
            if (piece.continued && !index) out.push('Continues an utterance whose beginning is shown above.');
            if (piece.repeats) out.push('May repeat text shown above.');
            if (piece.beyondPreview) out.push(`Continues beyond the preview shown above (up to seq ${piece.part.last_seq}).`);
            if (shown.abandoned && !index) out.push('Abandoned: the executor never completed these words.');
            const whole = piece.part.truncated || piece.beyondPreview;
            const from = piece.from || shown.from;
            const own = whole && from && from !== activity ? sourceLink(from, tx('open the full source')) : full;
            const where = whole ? (own ? sourceSentence('Read it whole: {source}.', own) : escapeHtml(tx(unlinked(activity, "The run's journal holds it whole.",
                'The rest of it can no longer be read.', 'The rest of it was not read yet.', view.journalRetryable)))) : '';
            return out.length || whole ? `<div class="chat-delegated-note">${[escapeHtml(out.join(' ')), where].filter(Boolean).join(' ')}</div>` : '';
        }), shown.updated ? `<div class="chat-delegated-note">${escapeHtml(tx('Updated.'))} ${draft
            ? sourceSentence('The streamed draft is in {source}.', draft) : escapeHtml(tx(unlinked(activity,
                "The streamed draft stays on the run's journal.", 'The streamed draft can no longer be read.', 'The streamed draft was not read yet.', view.journalRetryable)))}</div>` : '',
        ].join('');
    };
    const text = (shown) => (shown.text ? renderMarkdown(shown.text, { inlineHeadingBreaks: true }) : '');
    const html = [];
    if (view.superseded) {
        html.push(`<div class="chat-delegated-note">${escapeHtml(fmt('The exact read of {range} failed here ({reason}); a later row shows those exact events.',
            { range: spanText(activity.after_seq, activity.through_seq), reason: activity.source.reason }))}</div>`);
    }
    for (const shown of view.parts) {
        const message = `<div class="chat-delegated-message">${actor(shown)}${text(shown)}${notes(shown)}</div>`;
        if (shown.answer) {
            // The run's typed final answer: its own disclosure in the Thinking look.
            html.push(`<details class="chat-delegated-answer"${shown.answer.folded ? '' : ' open'}><summary>${escapeHtml(tr('task.delegated.answer', 'Answer'))}</summary>${message}</details>`);
        } else if (shown.part.kind === 'message') {
            html.push(message);
        } else if (shown.part.kind === 'problem') {
            html.push(`<div class="chat-delegated-problem">${escapeHtml(tr('task.delegated.problem', 'Problem'))}: ${escapeHtml([actorLabel(shown.part.actor), shown.part.label].filter(Boolean).join(' · '))}: ${escapeHtml(shown.text)}${notes(shown)}</div>`);
        }
    }
    const thinking = view.parts.filter((shown) => shown.part.kind === 'thinking');
    if (thinking.length) {
        const count = thinking.length > 1 ? ` (${thinking.length})` : '';
        html.push(`<details class="chat-delegated-thinking"><summary>${escapeHtml(tr('task.progress.thinking', 'Thinking'))}${count}</summary>${thinking.map((shown) => `<div class="chat-delegated-thought">${actor(shown)}${text(shown)}${notes(shown)}</div>`).join('')}</details>`);
    }
    const technical = view.stretch || view.technical;
    const counts = countsLine(technical);
    if (counts) html.push(`<div class="chat-delegated-technical">${escapeHtml(counts)}</div>`);
    if (view.omitted.length && !view.fullyShown) {
        html.push(`<div class="chat-delegated-gap">${escapeHtml(omittedLine(view, full && ' — {source}')).replace('{source}', () => full)}</div>`);
    }
    // A window the engine's refusal left provisional says so in its gap line; the window itself is in Expand.
    if (activity.source?.provisional && !view.superseded && typeof activity.source.retryable !== 'boolean') {
        html.push(`<div class="chat-delegated-gap">${escapeHtml(fmt('Bounded timeline window shown meanwhile: the exact read failed ({reason}).',
            { reason: activity.source.reason }))}</div>`);
    }
    for (const gap of view.gaps) {
        html.push(`<div class="chat-delegated-gap${gap.final ? ' chat-delegated-final' : ''}">${escapeHtml(gapLine(gap, activity, view.journalRetryable))}</div>`);
    }
    const rowsOmitted = Number(activity.source?.rows_omitted || 0);
    if (rowsOmitted) html.push(`<div class="chat-delegated-gap">${escapeHtml(`+${rowsOmitted} earlier timeline rows not shown (bounded window; the run's own timeline has them).`)}</div>`);
    if (expanded) {
        const recent = technical?.recent || [];
        if (recent.length) {
            html.push(`<ol class="chat-delegated-events">${recent.map((row) => `<li><span class="chat-delegated-seq">#${escapeHtml(String(row.seq ?? '?'))}</span> ${escapeHtml(row.label || '')}${row.detail ? ` — ${escapeHtml(row.detail)}` : ''}</li>`).join('')}</ol>`);
        }
        if (technical?.recentOmitted) {
            html.push(`<div class="chat-delegated-note">${escapeHtml(`${Number(technical.recentOmitted)} earlier technical events are listed in the full source${view.stretch?.members.length > 1 ? 's' : ''}.`)}</div>`);
        }
        // The range and code of a refused journal, quiet here beside the source (which may already name the code).
        for (const gap of view.gaps.filter((row) => typeof row.retryable === 'boolean')) {
            const code = gap.reason === activity.source?.reason ? '' : ` (${gap.reason})`;
            html.push(`<div class="chat-delegated-note">${escapeHtml(fmt('Not read: {range}{code}.',
                { range: spanText(gap.after_seq, gap.through_seq), code }))}</div>`);
        }
        html.push(`<div class="chat-delegated-note chat-delegated-sources">${sourcesHtml(new Set(view.sources), view.journalRetryable)}</div>`);
    }
    return html.join('');
}

// A problem an executor reported as a typed envelope (`{"type": …, "message": …}`, the whole text of its typed problem
// part) says its message; any other text stays as written. Only a problem part is read so: a message is authored words.
// Text that cannot open a JSON object (none at all, plain words) is not parsed.
function problemMessage(text) {
    const raw = String(text || '');
    if (!raw.trimStart().startsWith('{')) return raw;
    try {
        const envelope = JSON.parse(raw);
        const message = envelope && typeof envelope === 'object' && typeof envelope.type === 'string' ? envelope.message : null;
        return typeof message === 'string' && message.trim() ? message.trim() : raw;
    } catch { return raw; }
}

/** The summarizer's view of one observation frame, or null for any other frame. Logs reads it without the journal's
 *  sequence numbers (`seq: false`; "since seq N"): the event's record keeps them. Its Logs line (`logBody`) says a
 *  problem's message and how many technical events in owner words; its whole text (`logFull`) keeps each problem as
 *  written and the kinds' count line. Both are plain text: only the messages, authored words, lose Markdown's marks. */
export function delegatedActivityView(evt, { seq = true } = {}) {
    const activity = delegatedActivityOf(evt);
    const type = evt?.type || evt?.event || '';
    if (!activity || !(evt.is_progress || type === 'send_message')) return null;
    const view = project(activity, [], [], []);
    const messages = view.parts.filter(({ part }) => part.kind === 'message').map(({ text }) => text);
    const problems = view.parts.filter(({ part }) => part.kind === 'problem').map(({ text }) => text);
    const counts = countsLine(view.technical, seq);
    const gaps = view.gaps.map((gap) => gapLine(gap, activity));
    const technical = Number(view.technical?.count || 0);
    const technicalWords = technical === 1 ? tr('logs.delegated.one_technical', '1 technical event')
        : technical ? fmt('{count} technical events', { count: technical, n: technical }) : '';
    const said = messages.map((text) => plainActivityText(text));
    const retained = taskSourceDownloadUrl(activity.task_id, activity.source?.ref);
    const omitted = view.omitted.length ? omittedLine(view, retained && '. The record below names its full source') : '';
    const run = String(activity.run_id);
    return {
        phase: 'working',
        headline: delegatedHeadline(view),
        body: messages[0] || problems[0] || counts || gaps[0] || '',
        fullBody: [...messages, counts, ...gaps].filter(Boolean).join('\n\n'),
        logBody: said[0] || problemMessage(problems[0]) || omitted || technicalWords || gaps[0] || '',
        logFull: [...said, ...problems, omitted, counts, ...gaps].filter(Boolean).join('\n\n'),
        activityPreview: '',
        visible: true,
        promote: false,
        human: false,
        dedupeKey: `delegated:${run}:${activity.after_seq}-${activity.source?.read_through ?? activity.through_seq}`,
        activity,
    };
}

/** Live arrival of one observation frame: its own item; the same frame re-delivered is skipped. */
export function appendDelegatedItem(record, summary, { ts, rawTs, syntheticKey, headline }) {
    if (record.items.some((item) => item.dedupeKey === syntheticKey && item.sourceTs === rawTs)) {
        return { timelineUpdate: 'duplicate-skip', patchIndex: -1 };
    }
    const item = {
        phase: summary.phase || 'working', headline: headline || tx('Update'),
        fullHeadline: summary.fullHeadline || headline || tx('Update'),
        body: summary.body || '', fullBody: summary.fullBody || summary.body || '',
        fullRef: '', truncated: false, receipt: false, ts: ts || '', sourceTs: rawTs, count: 1,
        dedupeKey: syntheticKey, lineKey: `line-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        activity: summary.activity, attempt: summary.attempt,
    };
    record.items.push(item);
    // A text that joined drafts rewrites rows the reader may hold, and beside held rows any frame may take what a drawn one
    // shows. Only the paint sees that: the rows stay as last drawn until the paint has regrouped them.
    if (heldProjections.get(record)?.size
        || record.items.some((row) => row.activity && !row.delegatedView && partsOf(row.activity).some((part) => part.speech?.joined))) {
        return { timelineUpdate: 'render', patchIndex: -1 };
    }
    const others = reconcileDelegatedItems(record).filter((changed) => changed !== item);
    return { timelineUpdate: others.length ? 'render' : 'append', patchIndex: -1 };
}
