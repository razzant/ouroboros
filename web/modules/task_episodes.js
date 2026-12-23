/**
 * Continue episodes of one work (owner QB = A, FINAL_DESIGN D10): a Continue is the next episode of
 * the SAME card. The current episode owns the status chip; every episode is one meta line under the
 * title — with its own name, time, past outcome and closing sentence —
 * never a column of chips.
 *
 * The chain is the host's explicit fact only: a settled task's `continued_by` or `continuation_offer`
 * naming its successor once it says `admitted`, or the host's live `owner_continue_admitted`, written only after that
 * admission is durable. A `bound` claim is still pending (its card offers
 * Retry Continue) and is no episode yet. Names, projects or an origin message shared by two tasks are
 * not a chain.
 */
import { escapeHtmlAttr, escapeHtmlText as escapeHtml, formatMsgTime, observedTerminalDate, plainCauseText, terminalTimeNote } from './utils.js';
import { isTerminalTaskDetail, reasonCodesNote, taskDoneIsTerminal, taskPresentation, taskReasonCodes, taskReasonDetail, taskTerminalPhase } from './log_events.js';
import { fmt, tr } from './i18n.js';
import { outcomeTone } from './task_phase_chip.js';
import { attemptOf, keepsHeldLine, ownsClosingSentence, repeatsTiedSentence } from './settled_card.js';
import { compareTimelineOrder, epochIso, nodePlace, timelineTime } from './chat_timeline_order.js';

export const workTitle = (name, ownTimeTitle) => name && ownTimeTitle === true ? tr('task.title.own_time', 'Own time') : name;

// This title and its stamp travel together. An unnumbered queue row is not its census row.
export function verifiedRunTitle(activity, taskId, attempt) {
    const title = activity?.run_title;
    return taskId && activity?.activity_id === taskId && activity.kind !== 'presence'
        && Number.isSafeInteger(attempt) && attempt >= 0 && activity.task_attempt === attempt
        && title?.task_attempt === attempt && typeof title.text === 'string' && title.text.trim()
        ? title : null;
}

export function admittedSuccessor(row) {
    const admitted = (link) => (link && typeof link === 'object' && link.state === 'admitted' ? link.successor_task_id : '');
    return String(admitted(row?.continued_by) || admitted(row?.continuation_offer) || '').trim();
}

/** A record's attempt start as written, as a row's coordinate: an ISO instant, or epoch seconds (a control's first record,
 *  supervisor/queue.py). */
export const durableStart = (raw) => (typeof raw !== 'number' ? String(raw || '') : Number.isFinite(raw) && raw > 0 ? epochIso(raw) : '');

/** A census row's start, where it is one: only a managed task's row a worker holds dates its run
 *  (worker_assignment._bind_running); any other row's `started_at` may be when it was queued (gateway/state.py). */
export const workerStart = (row) => (row?.kind === 'managed_task' && row.carrier === 'worker' ? durableStart(Number(row.started_at)) : '');

// Three independent observations of the same physical task can arrive in any order.
export function roomEpisodeAttempt(record, worker) {
    const attempt = Math.max(record?.cardAttempt ?? -1, record?.episode?.attempt ?? -1, worker?.attempt ?? -1);
    return attempt < 0 ? 1 : attempt;
}

/** A name without the host's own "Continue: " prefixes, however many (project_naming.without_continue, its twin: its
 *  pattern is pinned to the Python constant). */
function withoutContinue(name) {
    const text = String(name || '').trimStart();
    return text.replace(/^(?:Continue: *)+/, '').trim();
}

/** A queued or live run's name on a row. A continuation, by its typed facts (the stamp its admission wrote, or a census
 *  work whose live episode is a later one), is named as its work is (the census's newest name, else the stamped one),
 *  never by the host's "Continue: " prefix; a continuation of a work nobody named yet says so: the host names such a
 *  work by its own id (the work's name is its `work_id`), never a guess from the shape of a name. Any other run is
 *  named by its own name as written: an author's "Continue: …" is theirs. */
export function continuedRunName(task, work = null, projected = null) {
    const stamped = task?.metadata?.continuation;
    const facts = stamped && typeof stamped === 'object' ? stamped : {};
    const continued = Boolean(facts.work_id) || Boolean(work?.work_id && work.episode?.task_id && work.episode.task_id !== work.work_id);
    const own = String(task?.suggested_name || task?.title || '').trim();
    if (!continued && projected) {
        const authored = String(task?.title || '').trim();
        return projected.own_time_title === true && authored
            ? authored : workTitle(projected.text, projected.own_time_title);
    }
    if (!continued) return own;
    const shown = withoutContinue(work?.name || facts.work_name || own);
    const workId = String(work?.work_id || facts.work_id || '');
    return workId && shown === workId ? tr('activity.continued_unnamed', 'Continued task, not named yet') : shown;
}

// The subject inside the host's own "Continue: <subject>" title; "" for any other name.
function continuedSubject(name) {
    const subject = withoutContinue(name);
    return subject !== String(name || '').trim() ? subject : '';
}

// The admission stamp keeps the whole name; the host cuts the title at 80 code points (continuation_admission.py).
const cutTo80 = (text) => Array.from(text).slice(0, 80).join('');

/** A `task_named` folded into what is known of the work's name, on a card or before it mounts (chat.js's early buffer):
 *  a `title` that is this name is the author's adoption, and an ordinary announcement never takes it back, nor a name the
 *  work's own record says as its `title`, all a reload knows of one (`project_naming.work_name_adopted`). The one title
 *  no author wrote is an admitted successor's: either the chain (`successor`) or the record's admission stamp
 *  (`admission`, the subject it proved) identifies the host title. There a plain announcement can name the episode;
 *  the subject stays beside that name, for the work's head. A prefix alone proves nothing.
 *  `frame` is the task_named frame or row that said this name, read for two facts. Its `own_time_title: true`
 *  is the host's stamp that it selected this name: only a name it stamps is translated. A kept name keeps its own
 *  stamp while it stays the same words; an adoption, a changed value or an unstamped announcement carries none,
 *  whatever its words. `model_coined: true` says the namer saved these very words; it holds while they stay. */
export function namedFacts(previous, name, title, successor = false, frame = {}) {
    const { name: held, title: recorded } = previous || {};
    const adopting = Boolean(name) && title === name;
    const adopted = adopting ? name : previous?.adopted;
    const kept = adopted || (!successor && !previous?.admission && held === recorded && held);
    const { own_time_title: stamp, model_coined: coined } = frame || {};
    const stamped = kept ? !adopting && kept === held && previous?.ownTimeTitle === true : stamp === true;
    const next = { ...previous, name: kept || name, ownTimeTitle: stamped, ...(adopted && { adopted }) };
    if (coined === true && name === next.name) next.coinedName = name;
    else if (next.coinedName !== next.name) delete next.coinedName;
    return next;
}

// A row of the work's own record: its `title` is the work's authored name, alone or beside its `suggested_name`. A links,
// card or document row's `title` is its own heading, and any other System row speaks of something else.
const ofRecord = (row) => !row.msg_type && (!row.system_type || ['task_summary', 'task_evidence'].includes(row.system_type));

/** Fold one row's facts into a task's episode: when its attempt started, when and how it ended. */
export function noteEpisodeFacts(previous = {}, row = {}) {
    const attempt = attemptOf(row);
    if (previous.attempt != null && (attempt == null || attempt < previous.attempt)) return previous;
    // Same task, new physical attempt: keep its work name, not the prior interval or outcome.
    const next = attempt == null || attempt === previous.attempt ? { ...previous }
        : { name: previous.name, attempt, ...(previous.ownTimeTitle === true ? { ownTimeTitle: true } : {}),
            ...Object.fromEntries(['title', 'admission', 'adopted', 'coinedName']
                .filter((key) => previous[key]).map((key) => [key, previous[key]])) };
    const own = ofRecord(row);
    const name = String(row.suggested_name || row.task_name || (own && row.title) || '').trim();
    // An older row cannot take back the author's adoption, nor another row's copy (a Main mirror, a replayed answer) the
    // name the work's own record titled: that record is the one word on its current name. The host's stamp travels
    // only with the very name it selected (`own_time_title` beside `suggested_name`), never inferred from equal words.
    if (name && !next.adopted && (own || !next.title)) {
        next.name = name;
        if (row.suggested_name && row.own_time_title === true) next.ownTimeTitle = true;
        else delete next.ownTimeTitle;
        if (next.coinedName !== name) delete next.coinedName;
    }
    if (own && row.title) {
        next.title = String(row.title).trim();
        const stamped = row.metadata?.continuation;
        const subject = cutTo80(String(stamped?.work_name || '')).trimEnd();
        // A plain replay of the same title makes no new claim about its origin. Keep the proven host subject
        // beside the episode's mutable name; another title must establish its own origin.
        const proven = stamped?.work_id && subject && next.title === `Continue: ${subject}` ? subject : '';
        next.admission = proven || (next.title === previous.title ? previous.admission : '') || '';
    }
    // The closing sentence is its own fact: renaming the work must not take it from this episode's history.
    const summary = String(row.wake_summary || '').trim();
    const mirror = row.system_type === 'project_completion_summary';
    // An unmarked older mirror confirms no origin. It can repeat a fact already tied to this attempt's exact name
    // and sentence (and keep its line), but cannot establish it or keep it when either word changes.
    const keeps = repeatsTiedSentence(next, row);
    if (Object.hasOwn(row, 'wake_summary') || (next.summary && ownsClosingSentence(row))) {
        const line = String(row.wake_line || '').trim();  // its longer shown form, read only beside its own sentence
        if (summary && line.startsWith(summary)) next.line = line;
        else if (!keepsHeldLine(next, row, next.summary)) delete next.line;
        next.summary = summary;
    }
    // `cut`: the host's word on whether this exact name came from this exact sentence (`named`; absent is yes). The Main
    // mirror freezes it for its `task_name` (or says none); the work's own untitled record says it as `named_by_summary`,
    // from the whole record (`project_naming.summary_stands_as_name`: a coined name is not the sentence's, an older one
    // may be its whole gist); a legacy record without it, only by equal words, which never take back a word said.
    const named = String(row.suggested_name || '').trim();
    if (mirror) {
        if (row.named_by_summary === true && row.task_name && summary) next.cut = { name: String(row.task_name).trim(), summary };
        else if (!keeps) delete next.cut;
    } else if (own && summary && !row.title && Object.hasOwn(row, 'wake_summary') && named) {
        if (typeof row.named_by_summary === 'boolean') next.cut = { name: named, summary, named: row.named_by_summary };
        else if (named === summary && hostWord({ name: named, summary, cut: next.cut }) === undefined) next.cut = { name: summary, summary };
    }
    const time = row?.terminal_time && typeof row.terminal_time === 'object' ? row.terminal_time : null;
    next.started ||= durableStart(time?.attempt?.started_at || row?.started_at);
    if (row.task_phase === 'finalizing' || row.outcome_final === false) return next;
    const event = row.task_terminal_status || (row.type || row.event) === 'task_done';
    const terminal = row.outcome_final === true || row.system_type === 'task_summary'
        || (event ? taskDoneIsTerminal(row) : isTerminalTaskDetail(row));
    const typed = Object.hasOwn(row, 'terminal_time');
    if (typed && (terminal || (!row.status && !row.task_terminal_status)) && (!next.endSource || next.endSource === 'unknown')) {
        const observed = observedTerminalDate(time);
        if (observed || terminal || next.finished || time?.source === 'unknown') {
            next.endSource = observed ? time.source : 'unknown';
            next.ended = observed ? time.occurred_at : '';
            // An outcome carried by another attempt's history has no publication time of its own.
            next.addedAt = observed ? '' : String(row.ts || next.addedAt || '');
        }
    }
    if (terminal) {
        next.finished = true;
        // Without the host's typed end fact, row.ts is when this receipt was added, not when the task ended.
        if (!typed && !next.endSource) {
            next.endSource = 'unknown';
            next.ended = '';
            next.addedAt = String(row.ts || '');
        }
    }
    if (terminal && (row?.outcome_axes || row?.task_terminal_status || row?.status)) {
        next.phase = taskTerminalPhase(row);
        // A code no sentence describes yet rides beside its neutral cause, for the expanded card (owner 2A).
        const cause = taskReasonDetail(row);
        if (cause || row.reason_code || row.outcome_axes?.execution) Object.assign(next, { cause, codes: taskReasonCodes(row) });
        else next.cause ||= '';
    }
    return next;
}

const shownWords = (text) => plainCauseText(text, 0);  // how a head or a line reads; never what decides a name's origin

/** The host's word (`cut`) for exactly this name, presented or raw, and this sentence; undefined where it said none. */
const hostWord = ({ name, summary, cut }) => (cut && summary === cut.summary && [cut.name, cut.summary].includes(name)
    ? cut.named !== false : undefined);

/** The name stands in for its closing sentence and no author named the work: its record has no `title`, whatever its
 *  words, and no Continue adopted the name (`project_naming.summary_stands_as_name`). The host's word decides; without
 *  one, equal words (`equal`) do, never for a Main portal, whose legacy row gives no such origin. */
const standsIn = (episode, equal = true) => Boolean(episode.name) && !episode.title && !episode.adopted
    && episode.name !== episode.coinedName
    && (hostWord(episode) ?? (equal && episode.name === episode.summary));

/** An episode's head: its name (a portal's read plain), or, where that name stands in for its closing sentence, the
 *  sentence's longer shown line in its place, plain and said once. A portal's name is presented, cut at
 *  80 characters: with no longer line its sentence is shown whole. */
export function episodeHead(episode = {}, portal = false) {
    const name = episode.name || '';
    if (name && episode.ownTimeTitle === true) return workTitle(name, true);  // the host's selected name, never a sentence
    if (!standsIn(episode, !portal)) return portal ? shownWords(name) : name;
    return portal ? shownWords(episode.line || episode.summary) : episode.line ? shownWords(episode.line) : name;
}

/** The closing words an episode shows beside its head, or '' where the head already says them whole. */
const episodeLine = (episode, head) => {
    const words = episode.line || episode.summary || '';
    return words && shownWords(words) !== shownWords(head) ? words : '';
};

const isPortal = (record) => record?.root?.dataset?.portal === '1';

// Independently loaded Reviews and actual timeline content (including Files), not bare lifecycle receipts.
export const hasCardReadingContent = (record) => record.reviewController?.groups.size > 0
    || record.items?.some((item) => !item.receipt && (item.fullField === 'schedule_report'
        || !String(item.dedupeKey || '').startsWith('task_done|')));

const pad = (n) => String(n).padStart(2, '0');
const toDate = (raw) => {
    const value = typeof raw === 'number' ? raw : Date.parse(String(raw || ''));
    return Number.isFinite(value) ? new Date(value) : null;
};
const clock = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
const dayKey = (d) => `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;

/** `17:33–18:15`, `19:42–02:59 next day`, or with dates when an episode spans more. */
export function episodeSpan(started, ended) {
    const a = toDate(started);
    const b = toDate(ended);
    if (!a && !b) return '';
    if (!b) return a ? fmt('since {time}', { time: clock(a) }) : '';
    if (!a) return fmt('until {time}', { time: clock(b) });
    const days = Math.round((new Date(b.getFullYear(), b.getMonth(), b.getDate())
        - new Date(a.getFullYear(), a.getMonth(), a.getDate())) / 86400000);
    if (dayKey(a) === dayKey(b)) return `${clock(a)}–${clock(b)}`;
    if (days === 1) return fmt('{start}–{end} next day', { start: clock(a), end: clock(b) });
    const date = (d) => d.toLocaleDateString('en', { month: 'short', day: 'numeric' });
    return `${date(a)}, ${clock(a)} – ${date(b)}, ${clock(b)}`;
}

function episodeTime(episode, finished, addedAt = episode.addedAt) {
    if (episode.endSource !== 'supervisor_cancel' && !(finished && !toDate(episode.ended))) {
        return episodeSpan(episode.started, episode.ended);
    }
    const started = formatMsgTime(episode.started);
    const end = terminalTimeNote({ source: episode.endSource, occurred_at: episode.ended }, addedAt).short;
    return started ? [fmt('Started {time}', { time: started.short }), end].join(' · ') : end;
}

/**
 * Paint the episode lines. One episode is not a chain: the block stays empty and hidden.
 * `current` is the last episode: its chip is the card's, so its line carries its own name and time.
 */
export function renderEpisodes(el, episodes = [], portal = false) {
    if (!el) return false;
    const lines = episodes.length > 1 ? episodes.map((episode, index) => {
        if (!episode) return ''; // an admitted episode whose page left still occupies its number
        const current = index === episodes.length - 1;
        const span = episodeTime(episode, !current || episode.finished || episode.phase);
        const outcome = !current && episode.phase ? taskPresentation(episode.phase).headline : '';
        const tone = outcomeTone(episode.phase) || 'neutral';  // the chips' outcome tones
        const name = episodeHead(episode, portal);
        const parts = [`<span class="chat-live-episode-label">${escapeHtml(fmt('Episode {n}', { n: index + 1 }))}</span>`];
        if (name) parts.push(`<span class="chat-live-episode-name">${escapeHtml(name)}</span>`);
        if (span) parts.push(`<span class="chat-live-episode-span">${escapeHtml(span)}</span>`);
        if (outcome) {
            const cause = String(episode.cause || '').trim();
            parts.push(`<span class="chat-live-episode-outcome" data-tone="${escapeHtmlAttr(tone)}">${escapeHtml(outcome)}</span>`
                + (cause ? `<span class="chat-live-episode-cause">: ${escapeHtml(cause)}</span>` : ''));
        }
        const line = !current && episodeLine(episode, name);
        if (line) parts.push(`<span class="chat-live-episode-summary" data-i18n-authored>${escapeHtml(line)}</span>`);
        return `<div class="chat-live-episode" data-episode="${index + 1}"${current ? ' data-current="1"' : ''}>${parts.join(' · ')}</div>`;
    }) : [];
    const html = lines.join('');
    const changed = el.innerHTML !== html || el.hidden !== !lines.length;
    if (el.innerHTML !== html) el.innerHTML = html;
    if (el.hidden !== !lines.length) el.hidden = !lines.length;
    return changed;
}

/**
 * The episode chains of one chat instance. `records` is its card registry; `activity(record)` is the census row its
 * controls read. The host's admitted successor carries the SAME work, so its card takes the predecessor's name, and
 * every episode is one meta line on it. Main anchors at the first episode's exact row; a Project anchors at the
 * current episode's start when known, leaving intervening messages in place.
 * Earlier content is disclosed using its original nodes;
 * the hidden physical shell/record stays to take late rows. A successor with no card here runs where
 * this chat sees none of its frames (a Main
 * portal's room): `follow(successorId, predecessor)` may mint its card from the facts it holds.
 * `renamed(record)` hears each name this module sets: the card's one headline owner paints the line under it, and a portal's Project reference names itself again.
 * `meta(record)` paints an earlier episode's facts again once its heading or disclosed content moved: the heading's own words
 * (`episodeHeadingWords`) are not said a second time in the Details beneath it.
 * A released card's work keeps what this chat still holds (`release`): `show(record, options)` places a card again,
 * `expanded(record, open)` restores the Details its reader left, `forget(id)` lets an unheld one go,
 * and `protect(node)` checks whether the reader still holds a source-less successor.
 * `joined(successorId)` hears each edge as this chat learns it (Main's words of one work, earlier_words.js).
 */
export function createTaskEpisodes({ records, isMain = true, reanchor = () => false, activity = () => null, portals = {}, follow = portals.follow,
    expand = () => {}, renamed = () => {}, meta = () => {}, show = () => {}, expanded = () => {}, forget = () => {}, protect = () => false,
    joined = () => {} }) {
    // A host-admitted link never changes. Index it in both directions so a frame looks up its own work only.
    const predecessors = new Map(), successors = new Map();
    /** What still holds a card in its chat: its own rows, its live census row (`activity`), its children, or a run not settled. */
    const held = (record) => Boolean(record.historyIds?.size || activity(record)
        || record.subagentsEl?.querySelector('.chat-live-card') || !record.finished && !record.historicalUnavailable && !record.historicalUnconfirmed);
    const foldedInto = (record) => records.get(record?.root?.dataset?.episodeOf);
    function episodeFacts(record) {
        const facts = record.episode || {};
        if (isMain) return facts;
        const worker = portals.observedRoomAttempt?.(record);
        const attempt = roomEpisodeAttempt(record, worker);
        const current = facts.attempt === attempt || facts.attempt == null && attempt === 1 ? facts : {};
        return { ...current, attempt, started: current.started || (worker?.attempt === attempt ? worker.started : '') };
    }
    /** The newest episode of a work this chat still holds, through episodes whose cards already left. */
    function newest(record) {
        let found = record;
        for (let id = successors.get(record.groupId), seen = new Set([record.groupId]); id && !seen.has(id); id = successors.get(id)) {
            seen.add(id);
            found = records.get(id) || found;
        }
        return found;
    }

    function chainOf(taskId) {
        const chain = [];
        const seen = new Set([taskId]);
        for (let id = predecessors.get(taskId); id && !seen.has(id); id = predecessors.get(id)) {
            seen.add(id);
            chain.unshift(id);
        }
        return chain;
    }

    // Rehome the ORIGINAL content nodes, not snapshots of their DOM or lifecycle. Their physical
    // record/controller still receives late files, reviews and history. Old controls stay in its
    // hidden shell; only the current card offers work controls. The original Reviews door
    // is a reading control and follows its original host/controller into the disclosure.
    function disclose(record, chain) {
        const host = record.episodeHistoryEl;
        if (!host) return;
        let shown = 0;
        for (const [index, previous] of chain.entries()) {
            if (!previous) continue;
            let disclosure = previous.episodeDisclosure;
            if (!disclosure) {
                disclosure = document.createElement('details');
                disclosure.className = 'chat-episode-history';
                disclosure.dataset.episodeTask = previous.groupId;
                const summary = document.createElement('summary');
                const codes = document.createElement('p');
                codes.className = 'chat-episode-codes';
                disclosure.append(summary, codes);
                const onToggle = () => { if (disclosure.open) expand(previous); };
                disclosure.addEventListener('toggle', onToggle);
                // An episode that stood alone again (`unfold`) keeps the Details its reader left open or closed.
                if (previous.unfolded) disclosure.open = previous.root?.dataset?.expanded === '1';
                delete previous.unfolded;
                previous.episodeDisclosure = disclosure;
                previous.episodeDisclosureDispose = () => disclosure.removeEventListener('toggle', onToggle);
            }
            const facts = episodeFacts(previous);
            const name = episodeHead(facts, isPortal(record));
            const label = [fmt('Episode {n}', { n: index + 1 }), name,
                episodeTime(facts, true, ''), facts.phase && taskPresentation(facts.phase).headline,
                facts.cause, episodeLine(facts, name)].filter(Boolean).join(' · ');
            let changed = disclosure.firstElementChild.textContent !== label;
            if (changed) disclosure.firstElementChild.textContent = label;
            previous.episodeHeadingWords = [name, facts.summary, facts.line].filter(Boolean);  // the authored words this heading carries
            const codes = disclosure.querySelector('.chat-episode-codes');
            codes.textContent = reasonCodesNote(facts.codes);
            codes.hidden = !codes.textContent;
            for (const content of [previous.detailsEl, previous.timelineEl, previous.reviewSummaryEl,
                previous.reviewsHostEl, previous.subagentsEl]) {
                if (content && content.parentNode !== disclosure) { disclosure.appendChild(content); changed = true; }
            }
            const position = host.children[shown++] || null;
            if (position !== disclosure) host.insertBefore(disclosure, position);
            if (changed) meta(previous);
        }
        host.hidden = false;
    }

    function sync(record) {
        if (!record || record.isSubagent || !record.root) return false;
        // Its own first row, remembered before Main moves the card to where the work began.
        if (record.ownStartedAt === undefined && record.root.dataset.ts) record.ownStartedAt = Number(record.root.dataset.ts);
        record.episode ||= {};
        // Its own name only: once in a chain, suggestedName carries the work's borrowed one.
        if (!record.episodeName && !record.episode.name && record.suggestedName) {
            Object.assign(record.episode, { name: record.suggestedName, ownTimeTitle: record.ownTimeTitle });
        }
        const latest = newest(record), successor = latest !== record ? latest : foldedInto(record);
        if (successor && successor !== record) return sync(successor);
        const ids = chainOf(record.groupId), chain = ids.map((id) => records.get(id));
        const earliest = chain.find(Boolean);
        const current = { ...episodeFacts(record) };
        // A Project episode's start wins over a frame's arrival time, even if the durable record corrects it forward.
        // Main still uses the work's first place (below).
        let changed = false;
        if (!isMain && ids.length) {
            const { attempt, started, ended, addedAt } = current;
            // A retry's ending keeps its place through history replay until its own start arrives.
            const place = started || (attempt > 1 && (ended || addedAt));
            if (place) changed = reanchor(record, { ...timelineTime(place), exact: true });
        }
        if (!earliest && ids.length) {
            // Its earlier episodes' pages all left: their lines and Details leave with them; the work keeps any name it took.
            if (record.episodeHistoryEl) record.episodeHistoryEl.hidden = true;
            delete record.episodeAnchor;
            changed = renderEpisodes(record.episodesEl, []) || changed;
            if (record.episodeName) return changed;
        }
        // A lone card's head is its line only while its name stands in for its closing sentence; else the name returns.
        // A portal's own rows and a record's own title need no `task_named` to be painted on a cold card.
        if (!earliest) {
            const { episode } = record;
            const portal = isPortal(record), shown = episodeHead(episode, portal);
            // The stamp is its own fact: in English the selected name and its translation read the same.
            const stamped = episode.ownTimeTitle === true, restamped = Boolean(record.ownTimeTitle) !== stamped;
            if (!portal && shown === episode.name && !record.lineHead && episode.title !== episode.name
                && !restamped) return changed;
            record.lineHead = shown !== episode.name;
            record.ownTimeTitle = stamped;
            return head(record, shown) || restamped || changed;
        }
        // The work keeps its first name (a successor's own "Continue: …" title is the mechanism's); a closing
        // sentence standing in for one gives way to the subject the host admitted its successor under.
        const first = earliest.episode || {};
        const retainedName = !chain[0] && (record.episodeName ? record : earliest.episodeName && earliest);
        const sentence = [first.summary, first.line, first.cut?.name];  // a legacy Continue may only repeat it
        const subject = standsIn(first)
            ? [...chain.slice(1), record].filter((r) => r && r !== earliest)
                .map((r) => r.episode?.admission || continuedSubject(r.episode?.name))
                .find(value => value && !sentence.includes(value)) : '';
        const portal = isPortal(record);
        // The work's head carries the host's stamp only where its first name does; an admitted subject is authored.
        const ownTimeTitle = retainedName ? retainedName.ownTimeTitle === true : !subject && (first.name ? first.ownTimeTitle === true
            : Boolean(earliest.suggestedName) && earliest.ownTimeTitle === true);
        const name = retainedName?.episodeName || (subject && (portal ? shownWords(subject) : subject)) || episodeHead(first, portal)
            || workTitle(earliest.suggestedName, earliest.ownTimeTitle) || earliest.titleEl?.textContent || '';
        const restamped = Boolean(name) && Boolean(record.ownTimeTitle) !== ownTimeTitle;
        if (name && (record.episodeName !== name || restamped)) {
            Object.assign(record, { episodeName: name, suggestedName: name, ownTimeTitle });
            changed = true;
        }
        if (name && (record.titleEl.textContent !== name || restamped)) {
            if (record.titleEl.textContent !== name) record.titleEl.textContent = name;
            renamed(record);  // an unnamed successor's latest line stood in for its title; its owner restores the line
            changed = true;
        }
        for (const predecessor of chain) {
            if (!predecessor) continue;
            if (!predecessor.root.hidden) { predecessor.root.hidden = true; changed = true; }
            predecessor.root.dataset.episodeOf = record.groupId;
        }
        disclose(record, chain);
        record.ownStartedAt ??= 0;  // no row of its own before the chain placed it: that place is the work's, not its start
        // Main's work place: its first episode's row, else (that page left) a loaded later episode that already took it.
        const placed = isMain && (chain[0] || chain.find((previous) => previous?.workPlaced));
        if (isMain && !placed) {
            // The painted coordinate survives paging, not a reference to a released shell.
            delete record.episodeAnchor;
        } else if (isMain) {
            const { time, at } = nodePlace(placed.root);
            // Subsequent folded cards can already occupy that slot. Walk only this work's episodes.
            const predecessor = chain.findLast((previous) => previous?.root.isConnected
                && compareTimelineOrder(previous.root.dataset, placed.root.dataset) === 0)?.root || placed.root;
            changed = reanchor(record, time, { at, predecessor }) || changed;
            // Its own node now holds the work's place for a later episode, once it does.
            if (compareTimelineOrder(record.root.dataset, placed.root.dataset) === 0) record.workPlaced = true;
        }
        if (record.finished) current.finished = true;
        // A queued run has no start yet: its census row's time is its queue time, and the card's place in Main is the work's.
        if (isMain) current.started ||= workerStart(activity(record)) || (current.finished || current.ended ? '' : record.ownStartedAt || '');
        return renderEpisodes(record.episodesEl, [...chain.map((r) => r && episodeFacts(r)), current], portal) || changed;
    }

    // The card's one head, written by its naming owner: the name it shows, never the name operations use.
    function head(record, name) {
        const el = record.titleEl;
        if (!name || (record.suggestedName === name && (!el || el.textContent === name))) return false;
        record.suggestedName = name;
        if (el && el.textContent !== name) el.textContent = name;
        renamed(record);
        return true;
    }

    function join(predecessor, successor) {
        const known = predecessors.get(successor) === predecessor;
        predecessors.set(successor, predecessor);
        successors.set(predecessor, successor);
        if (!known) joined(successor);
    }

    /** The host's admitted edge from `record` to `successor` (none: '' only syncs the card). */
    function link(record, successor) {
        const linked = Boolean(successor) && successor !== record.groupId;
        const fresh = linked && predecessors.get(successor) !== record.groupId;
        if (linked) join(record.groupId, successor);
        const changed = sync(record);
        // A card drawn before the link (a failed successor shows alone) becomes the work's card now: its chrome follows.
        const owner = fresh ? foldedInto(record) : null;
        if (owner?.root?.isConnected) show(owner);
        return Boolean((linked && (!isMain || !records.get(successor)?.root?.isConnected) && follow?.(successor, record))
            || changed || owner?.root?.isConnected);
    }

    /** An earlier episode whose work's card was let go: its own content returns to its own card, shown again, and the
     *  loaded episodes before it fold into it. Returns whether its Details were open. */
    function unfold(record) {
        const disclosure = record.episodeDisclosure, open = disclosure?.open === true;
        if (record.reviewSummaryEl && record.disclosureEl?.parentNode) {
            record.disclosureEl.parentNode.insertBefore(record.reviewSummaryEl, record.disclosureEl);
        }
        for (const node of [record.reviewsHostEl, record.detailsEl, record.timelineEl, record.subagentsEl]) {
            if (node && node.parentNode !== record.root) record.root.insertBefore(node, record.episodeHistoryEl);
        }
        record.episodeDisclosureDispose?.();
        disclosure?.remove();
        for (const field of ['episodeDisclosure', 'episodeDisclosureDispose', 'episodeHeadingWords', 'episodeAnchor']) delete record[field];
        record.root.hidden = false;
        delete record.root.dataset.episodeOf;
        record.unfolded = true;
        sync(record);
        meta(record);
        return open;
    }

    return {
        chainOf,
        predecessorOf: id => predecessors.get(id),
        successorOf: id => successors.get(id),
        /** Naming belongs with the chain: physical names and the work heading differ. */
        rename(record, name, title, frame = {}) {
            if (!record || record.isSubagent) return false;
            record.episode = namedFacts(record.episode, name, title, predecessors.has(record.groupId), frame);
            if (record.episodeName) return sync(record);
            const shown = episodeHead(record.episode, isPortal(record));
            record.lineHead = shown !== record.episode.name;
            const stamped = record.episode.ownTimeTitle === true;
            const titleChanged = Boolean(record.titleEl && record.titleEl.textContent !== shown);
            let changed = record.suggestedName !== shown || titleChanged || Boolean(record.ownTimeTitle) !== stamped;
            record.ownTimeTitle = stamped;
            record.suggestedName = shown;
            if (titleChanged) record.titleEl.textContent = shown;
            changed = Boolean(renamed(record)) || changed;  // the owner restores a line deferred until the card had a name
            changed = sync(record) || changed;
            return Boolean(changed && record.root?.isConnected);
        },
        /** A row or task detail of this card landed: its episode facts and the host's chain fact, if any. */
        note(record, row) {
            if (!record || record.isSubagent || !row || typeof row !== 'object') return false;
            record.episode = noteEpisodeFacts(record.episode, row);
            return link(record, admittedSuccessor(row));
        },
        /** A durably admitted edge that this chat has a reason to keep (work_portal.js). Card facts and Continue controls
         *  still come from the card's own reads. */
        admitted(predecessor, successor, anchor) {
            if (anchor?.groupId === predecessor) return link(anchor, successor);
            // The predecessor isn't mounted: keep its physical edge, not a shortcut from a mounted ancestor.
            join(predecessor, successor);
            if (!anchor) return false;  // Back holds the IDs, not cards or detail reads.
            return Boolean(((!isMain || !records.get(successor)?.root?.isConnected) && follow?.(successor, anchor)) || sync(anchor));
        },
        /** A card let go (a page released under a reader elsewhere): the earlier episodes' original content it carries
         *  stays theirs, out of its release. Returns what its work keeps, to run once it has left the registry: a folded
         *  episode's work card shows the episodes still loaded; a work's card hands over to the newest earlier episode this
         *  chat still holds, which stands alone again (`unfold`) while held (`held`), the loaded ones before it folded
         *  into it, or goes too. */
        release(record) {
            if (!record) return null;
            record.episodeDisclosureDispose?.();
            for (const node of [...(record.episodeHistoryEl?.children || [])]) node.remove();
            const owner = foldedInto(record), place = { reorderExisting: true };
            if (owner && owner !== record) {
                // An empty historyIds set means the successor had a saved page and already lost all its rows.
                const details = owner.episodeHistoryEl;
                const last = details?.children.length === 1 && details.firstElementChild === record.episodeDisclosure;
                const retire = last && owner.historyIds?.size === 0 && !isPortal(owner) && !held(owner) && !protect(owner.root);
                return () => retire ? forget(owner.groupId) : show(owner);
            }
            const earlier = chainOf(record.groupId).map((id) => records.get(id)).findLast((r) => r && r !== record);
            return earlier && (() => (held(earlier) ? (expanded(earlier, unfold(earlier)), show(earlier, place)) : forget(earlier.groupId)));
        },
        /** Page rows can leave while an ordinary successor still owns the episode's loaded reading content.
         * Such detail isn't a standalone hold: when the work's card leaves, `release` still consults `held`. */
        letGo(id) {
            const record = records.get(id);
            if (!record || held(record)) return;
            const owner = foldedInto(record);
            if (owner?.root?.isConnected && !isPortal(owner) && (hasCardReadingContent(record) || record.handoverRows?.length)) return;
            forget(id);
        },
        /** A card shown: if it belongs to a known chain, the chain's card takes over. Its own placement (`place`) follows
         *  that sync, but a folded episode is placed first: its work's card then stands beside it, where it now is. */
        sync(record, place = () => false) {
            const owner = foldedInto(record);
            if (owner && owner !== record) return (place(), show(owner, { reorderExisting: true }));
            // An earlier episode drawn again (a late frame after its page left) folds into the work's card still here.
            if (record && (predecessors.has(record.groupId) || successors.has(record.groupId))) sync(record);
            return place();
        },
        /** A continued work's card standing for it: drawn while it is, even with nothing but its summary to show. */
        represents: (record) => Boolean(record && predecessors.has(record.groupId) && !foldedInto(record)),
    };
}
