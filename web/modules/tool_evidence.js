// Folded tool evidence of one work card (docs/DESIGN.md "Conversation activity block"): the turn's tool invocations, the
// host's totals for the selected attempt and the journal's read scope, projected into one row and the card's count.
// chat_activity.js re-exports this fold; it reads no card, render or network module.
import { fmt, tr } from './i18n.js';
import { nextRevisionOrder } from './chat_timeline_order.js';

/** A turn's routine execution is ONE row, whatever a burst costs in calls, so the narration around it stays readable.
 * The accumulator is a state map keyed by invocation rather than a pair of counters: duplicate, reordered and concurrent
 * frames all settle on the same totals. The host's total for the selected attempt is a floor under the calls seen,
 * never added to them, so neither side counts a call twice. */
function ensureToolFold(record) {
    if (!record.toolFold) record.toolFold = { calls: new Map(), host: null, retried: Boolean(record.toolsRetried), gap: record.toolsGap };
    return record.toolFold;
}

/** One frame's fact about one invocation: {key, status, receipt, tool, fact, attempt}. Start, wait and settlement are
 * independent facts, so a late or reordered start never reopens a settled call, and a true result replaces only one
 * the host settled itself (host_error, interrupted). A call a live frame told of is `heard`; a read (`order`) that carries
 * its settlement before then is its `readAt`, and that read's own running aggregate counts it (noteToolHostMetrics
 * `counted`). `attempt` is the producer's own (a live frame's task_attempt): a journal replay has none and never takes
 * its carrier's, because one carrier holds every attempt. A start of an attempt older than the card's, or than the
 * newest the count was told of (`toolsAttempt`), is history: it is never `calling`. */
export function noteToolCall(record, observation, order) {
    const key = observation?.key;
    if (!record || !key) return record;
    const { calls } = ensureToolFold(record);
    const prev = calls.get(key);
    const fact = observation.fact || (['ok', 'error'].includes(observation.status) ? 'settled' : 'started');
    const attempt = prev?.attempt ?? observation.attempt, heard = Boolean(prev?.heard) || order == null;
    const next = { ...prev,
        receipt: prev?.receipt ?? Boolean(observation.receipt),
        tool: observation.tool || prev?.tool || '',
        ...(Number.isSafeInteger(attempt) ? { attempt } : {}),
        ...(heard ? { heard } : {}),
    };
    if (fact === 'settled') {
        const provisional = (settled) => settled.hostError || settled.status === 'interrupted';  // tool_call_log.HOST_SETTLED_STATUSES
        // A replayed settlement names the provisional host error it superseded, as the live rows showed it.
        if (observation.hostError || observation.hadHostError === true) next.hadHostError = true;
        if (!next.settlement || (provisional(next.settlement) && !provisional(observation))) {
            next.settlement = { status: observation.status, hostError: Boolean(observation.hostError),
                ...(observation.notStarted === true ? {notStarted: true} : {}) };
            next.receipt = Boolean(observation.receipt);
        } else if (observation.notStarted === true && observation.status === next.settlement.status
            && Boolean(observation.hostError) === next.settlement.hostError) {
            next.settlement = { ...next.settlement, notStarted: true };
        }
        if (!heard) {
            next.readAt = order;
            if (record.toolFold.host?.aggRead === order) next.counted = true;
        }
    } else if (fact === 'wait_ended') next.waitEnded = true;
    else next.started = true;
    next.live = !record.finished && !next.retired && !(next.attempt < Math.max(record.cardAttempt ?? -1, record.toolsAttempt ?? -1))
        && (next.live || observation.live === true || (!observation.fact && observation.status === 'calling'));
    next.status = next.settlement?.status || (next.waitEnded ? 'wait_ended' : next.live ? 'calling' : 'unknown');
    calls.set(key, next);
    return record;
}

/** The host's totals for the selected attempt, merged FIELD-WISE onto what the host already stated. An ABSENT field
 * (null/undefined) keeps the previous known value, and invocation totals never decrease on replay. A partial snapshot
 * carrying `tool_calls` must not read as "no addressing calls" and turn a block that only addressed work into content,
 * and it must not erase an error or routing count a complete snapshot already gave. `counts` is replaced only by a
 * NON-EMPTY list naming at least as many calls, so an empty or absent `tool_call_counts` keeps the names already known
 * and the row behind Expand is never emptied while the turn counts calls. The journal's evidence folds call by call;
 * overlapping windows can lose a legacy row, so legacy totals keep maxima, never a sum. A read's observations always
 * fold, a stale read's too, and a numbered one tells its attempt as of the read's dispatch (`readOrder`), so the read
 * never fences out its own coverage. That coverage, whole or partial, replaces the held one only when the read was
 * dispatched at or after both the retry boundary and the held coverage's read: a whole read sent before a retry cannot
 * have seen the newer attempt's calls, and an older partial read must not hide a newer read's scope. An incomplete
 * read (failed, or short of this task's own calls: toolEvidenceIncomplete) held from before a retry stays
 * (noteToolRetry): it still says why the count is a minimum; a whole or only globally bounded one does not. The
 * observations fold first and the count is projected once per read. */
export function noteToolHostMetrics(record, host) {
    let clearedNotice = false;
    for (const observation of host?.evidence?.observations || [])
        clearedNotice = foldObservation(record, observation, host.readOrder) || clearedNotice;
    const fold = ensureToolFold(record), legacy = host?.evidence?.legacy, held = fold.legacy;
    const most = key => Math.max(Number(held[key] || 0), Number(legacy[key] || 0));
    const order = host?.readOrder ?? -Infinity;
    const adopted = Boolean(host?.evidence?.coverage) && order >= (record.toolsSince ?? -Infinity) && order >= (fold.coverageOrder ?? -Infinity);
    if (adopted) {
        fold.coverage = host.evidence.coverage;
        fold.coverageOrder = host.readOrder;
        fold.coverageSettled = settlementCount(host.evidence.observations);
    }
    if (legacy) fold.legacy = held
        ? { calls: most('calls'), errors: most('errors'), wait_ended: most('wait_ended') > 0, unknown: most('unknown') > 0 }
        : legacy;
    if (record.finished) restToolCalls(fold);
    // One snapshot that states both addressing counts beside its own total, short of it, proves that attempt did work
    // beyond receipts, whatever receipt calls were seen. An omitted count proves nothing: absent is not zero.
    if ([host?.calls, host?.routing, host?.completion].every(Number.isInteger) && host.routing + host.completion < host.calls)
        fold.worked = Math.max(fold.worked ?? 0, host.calls - host.routing - host.completion);
    const known = fold.host || {};
    const rise = key => (host?.[key] == null ? (known[key] ?? null) : Math.max(host[key], known[key] ?? 0));
    // A gap (noteToolGap) is paid once: by a whole read dispatched since, or within one attempt by a total that counts
    // every call seen and the total kept: the attempt's recorded total in a read sent since the gap (a globally bounded
    // read still carries it whole), or a live measured one (a read replays saved rows, whose totals may predate the
    // gap). A live total that lands while the room still owes its recovery (`toolRecovery`, else its read out:
    // `toolHistory`) may be a superseded attempt's: it is held for this gap only, and pays it when a read sent since the
    // gap, whose own scope did not fail, folds a row numbered with the card's attempt (`host.owned`) without learning a
    // newer one. Calls after it arrive live, so no later read or total reopens it.
    if (fold.gap) {
        const executions = executionsOf([...fold.calls.values()]), seen = executions.length + (fold.legacy?.calls || 0);
        const total = !fold.retried && Number.isInteger(host?.calls) && host.calls >= Math.max(known.calls ?? 0, seen);
        const since = order >= fold.gap, sound = !toolReadFailed(host?.evidence?.coverage);
        const live = total && host.readOrder == null;
        const recovering = live && Boolean(record.toolRecovery?.() || record.toolHistory?.());
        if (recovering) fold.held = { gap: fold.gap, calls: Math.max(fold.held?.gap === fold.gap ? fold.held.calls : 0, host.calls) };
        const held = fold.held?.gap === fold.gap && !fold.retried && since && sound && host.owned === true
            && fold.held.calls >= Math.max(known.calls ?? 0, host.calls ?? 0, seen);
        // Unopened global archives are not a gap in this task when this read's aggregate and identified executions
        // fully agree. Keep the bound in Details. A retry, legacy calls or a shorter task window grant no such proof.
        const matched = total && since && sound && adopted && host.owned === true && host.calls === seen && seen > 0
            && !fold.legacy?.calls && coverageAgrees(fold.coverage, seen)
            && fold.coverageSettled === executions.length;
        if (adopted && !boundedRead(fold.coverage) && !toolReadFailed(fold.coverage) || held || live && !recovering
            || matched || total && since && sound && host.stated === true)
            fold.gap = record.toolsGap = fold.held = undefined;
    }
    // Which calls the total counts. A live total is the attempt's end-of-attempt figure (task_metrics_event, task_eval,
    // task_done, a terminal answer) and a recorded one (`stated`) its last word: either counts every call of the attempt,
    // a straggling frame included (`final`). A running read's aggregate counts delivered results only, and the gateway
    // joins it to the journal separately: it counts just the calls whose settlement its own read carried before any
    // live frame told of them (`counted`, a bounded read's contract, #2400), never a call heard live, still running,
    // or read since, whatever the reads' order or a rise of the value.
    const running = Number.isInteger(host?.calls) && host.readOrder != null && host.stated !== true;
    if (running) for (const call of fold.calls.values()) if (!call.heard && call.readAt === host.readOrder) call.counted = true;
    const aggRead = running && order >= (known.aggRead ?? -Infinity) ? order : known.aggRead;
    // Scope and identified settlements belong to the same read as the aggregate, in either carrier order.
    // A later journal alone cannot fix its deficit. In particular `matched` includes starts and nonexecutions.
    const aggScope = aggRead == null ? undefined : aggRead === fold.coverageOrder
        ? { coverage: fold.coverage, settled: fold.coverageSettled }
        : aggRead === known.aggRead ? known.aggScope : undefined;
    const listed = list => Object.values(list || {}).reduce((sum, n) => sum + (Number(n) || 0), 0);
    const next = host?.counts, size = typeof next === 'object' && listed(next);
    const counts = size && size >= listed(known.counts) ? next : known.counts ?? null;
    fold.host = {
        attempt: record.cardAttempt,
        calls: rise('calls'), errors: host?.errors ?? known.errors ?? null, routing: rise('routing'), completion: rise('completion'), counts,
        final: Boolean(known.final || Number.isInteger(host?.calls) && !running), aggRead, aggScope,
        // A new count names its waits (possibly none); an old one has no such list.
        waits: host?.waits ? new Set(host.waits.map(id => `tool:${record.groupId}:${id}`))
            : host?.errors == null ? known.waits : undefined,
    };
    return { ...toolEvidenceView(record.toolFold), clearedNotice };
}

/** A new attempt rests what it supersedes: a start of an earlier or unknown attempt can no longer be `calling`, and a
 * duplicate start cannot revive it, while its wait and actual outcome may still arrive. A start that `attempt`'s own
 * frames numbered (it can precede the selection that heals a missed task_started) stays as it was. `numbered` rests
 * only calls an earlier attempt numbered: a newer attempt the producer showed before any selection (noteToolRetry)
 * may still own the unnumbered ones. Without an attempt (a finished card), every call rests. */
function restToolCalls(fold, attempt, numbered = false) {
    for (const call of fold.calls.values()) {
        if (call.attempt >= attempt || numbered && !Number.isSafeInteger(call.attempt)) continue;
        call.retired = true; call.live = false; call.status = call.settlement?.status || (call.waitEnded ? 'wait_ended' : 'unknown');
    }
}

/** The work runs again, and `attempt` is the attempt that showed it. Only a read dispatched at or after the boundary
 * (`order`, the read that carried the fact, else now) can prove the count whole; an incomplete read already held can
 * still explain a gap. The boundary moves once per new fact: when the retry is first learned, or for an attempt newer than
 * any the count was told of (`record.toolsAttempt`). A repeated, older or already known attempt (a late selection of
 * an attempt whose calls came first, a duplicate start, an earlier attempt's fact) moves nothing, so it never fences
 * out a read that already proved the count. That newest attempt is the producer's high-water mark: it rests the calls
 * an earlier attempt numbered even before the card selects it, and a switch rests every earlier one. Returns whether
 * the count's certainty may have changed. */
export function noteToolRetry(record, { attempt, order, switched = false } = {}) {
    const fresh = !record.toolsRetried, fold = record.toolFold;
    record.toolsRetried = true;
    if (fold) fold.retried = true;
    if (attempt == null) return fresh;
    const newer = !(attempt <= record.toolsAttempt);
    if (fresh || newer) {
        const since = order ?? nextRevisionOrder();
        record.toolsSince = Math.max(record.toolsSince ?? since, since);
        if (fold && !toolEvidenceIncomplete(fold.coverage) && !(fold.coverageOrder >= record.toolsSince)) fold.coverage = undefined;
    }
    if (newer) record.toolsAttempt = attempt;
    if (fold && (switched || newer)) restToolCalls(fold, attempt, !switched);
    return fresh || newer;
}

/** The room may have missed this unfinished card's frames: its socket dropped, or a room left unheld or a hold that shed
 * frames resumed (room_retire.js). The calls and reads already folded stay, and the count is a known minimum on both
 * faces until proof pays the gap (noteToolHostMetrics). The room says so as frames resume, before it asks for history, so
 * a read sent during the gap proves nothing. `fold` creates the fold when the card already shows a count, so an earlier
 * zero stops reading as proven. */
export function noteToolGap(record, fold = false, order = nextRevisionOrder()) {
    record.toolsGap = order;
    record.toolsSince = Math.max(record.toolsSince ?? order, order);
    if (fold || record.toolFold) Object.assign(ensureToolFold(record), { gap: order, held: undefined });
}

/** Every attempt the card's count is told of: a selection, an adoption, a numbered call or a numbered fact, whether or
 * not it selects. It shows a retry when it follows a run (after attempt 1; after 0 on a host-stamped direct or
 * Presence lane), when it switches the card from another attempt, or when it differs from an attempt already told;
 * noteToolRetry then decides whether the boundary moves. */
export function noteToolAttempt(record, attempt, { order, switched = false } = {}) {
    if (!Number.isSafeInteger(attempt) || attempt < 0) return false;
    const told = record.toolsAttempt;
    if (switched || attempt > (record.zeroBased ? 0 : 1) || told != null && attempt !== told)
        return noteToolRetry(record, { attempt, order, switched });
    if (!(attempt <= told)) record.toolsAttempt = attempt;
    return false;
}

// A host-stamped direct or Presence turn begins at physical attempt 0. This only qualifies its tool count.
export function noteZeroBased(record, observedAttempt, order) {
    if (record.isSubagent) return false;
    record.zeroBased = true;
    const attempt = Math.max(record.cardAttempt ?? 0, record.toolsAttempt ?? 0, observedAttempt ?? 0);
    return attempt > 0 && !record.toolsRetried && noteToolRetry(record, { attempt, order });
}

export function noteToolCount(record, view) {
    record.toolCalls = view.displayCount;
    record.toolCallsAtLeast = view.atLeast ? view.calls : null;
}

/** Fold each invocation before rebuilding its row from observations and totals. A numbered call tells the count its
 * attempt (noteToolAttempt): one of another attempt than the card was told of, or of a later attempt seen first,
 * proves the journal spans attempts, so the count turns into a known minimum at once, before any start or selection;
 * the call never selects the card's attempt or its controls. `order` is the history read that carried the observation,
 * if any; a live call speaks as of now. Returns whether a provisional row left. */
function foldObservation(record, observation, order) {
    const key = observation.key;
    const prior = record.toolFold?.calls.get(key)?.settlement;
    noteToolCall(record, observation, order);
    const call = record.toolFold?.calls.get(key);
    if (observation.direct === true) noteZeroBased(record, call?.attempt, order);
    noteToolAttempt(record, call?.attempt, { order });
    // An accepted failure retires only the provisional wait; its actual diagnostic remains.
    const settled = call?.settlement;
    if (!record.items || !settled || settled.status !== 'ok' && settled === prior) return false;
    const count = record.items.length;
    record.items = record.items.filter(item => item.dedupeKey !== key || !(settled.status === 'ok' || item.provisionalToolWait));
    return count !== record.items.length;
}

export function applyToolObservation(record, observation, order) {
    const clearedNotice = foldObservation(record, observation, order), view = toolEvidenceView(record.toolFold);
    noteToolCount(record, view);
    record.toolErrors = view.errors;
    return Object.assign(view, { clearedNotice });
}

const perToolLine = (entries) => entries
    .filter(([name, n]) => name && n > 0)
    .map(([name, n]) => (n > 1 ? `${name} ×${n}` : name)).join(' · ');

// Every named entry of `list` is within `counts` (a Map of name to calls).
const namedWithin = (list, counts) => list.every(([name, n]) => !name || (counts.get(name) || 0) >= n);

// A read that failed (a recorded gap, an unreadable live file), not one that stopped at a bound.
const toolReadFailed = coverage => Boolean(coverage && (coverage.gaps?.length
    || coverage.source && !Number.isFinite(coverage.live_size)));

const coverageAgrees = (scope, seen) => scope.matched === seen && scope.shown === seen
    && Number.isFinite(scope.live_size) && scope.live_size === scope.live_window;
const settlementCount = observations => new Set((observations || [])
    .filter(call => call.fact === 'settled' && !call.notStarted).map(call => call.key)).size;

// A read that stopped at a bound: a counted call without a record is unread behind it, otherwise missing.
const boundedRead = coverage => Boolean(coverage && (coverage.archives_bounded || coverage.archives_available > coverage.archives
    || coverage.live_size > coverage.live_window || coverage.matched > coverage.shown));

// An invocation proven not started is no execution: it never raises the count.
const executionsOf = calls => calls.filter(call => !call.settlement?.notStarted);

// `matched`/`shown` count logical invocations, proven not-started ones included (memory.py): they witness coverage
// only and never raise the execution count.
export function toolEvidenceIncomplete(coverage) {
    return Boolean(coverage && (toolReadFailed(coverage) || coverage.matched > coverage.shown));
}

// Compact counts belong to this attempt. Look up just the waits it counted, once per invocation.
function retiredWaits(fold) {
    let n = 0;
    for (const key of fold?.host?.waits || []) if (fold.calls.get(key)?.settlement?.status === 'ok') n++;
    return n;
}

/** A wait that ended before its result has no settlement here yet, and no read sent since `order` has looked for one. The
 * waits the ending counted answer for it, none included. An ending without that list (an older count, or metrics that
 * failed) leaves the calls whose wait the journal says ended. This only asks for a read; retiredWaits retires errors. */
export function awaitsNamedWait(fold, order) {
    if (!fold || fold.coverageOrder >= order) return false;
    const named = fold.host?.waits;
    return named ? [...named].some(key => !fold.calls.get(key)?.settlement)
        : [...fold.calls.values()].some(call => call.waitEnded && !call.settlement);
}

/** The compact line's errors: the selected attempt's host count less exactly the waits it named that later settled ok
 * (#5776; a count without wait ids, an old host's, loses none), and never fewer than the work's whole count already
 * folded (`record.toolErrors`: earlier attempts and unnumbered calls included). A lagging or zero count of this
 * attempt thus hides no live or not-started failure, nor a different failure beside a late wait that succeeded. */
export function attemptToolErrors(record) {
    const own = record.attemptMetrics?.toolErrors;
    if (own == null) return record.toolErrors;
    return Math.max(record.toolErrors ?? 0, own - retiredWaits(record.toolFold));
}

/** One tool row combines host counts with invocation facts; names and read scope live behind Expand, and the card's
 * compact line reads the same count and `≥` mark. The count is the larger of the distinct executions seen across all
 * attempts and the selected attempt's total (which can include restored history), deduplicated and never summed. It
 * is a known minimum while the journal is not fully read after a retry, while frames may have been missed (noteToolGap),
 * or while a lagging total sits under an incomplete read. A bounded read is not an unknown invocation outcome. */
export function toolEvidenceView(fold = null) {
    const live = fold?.calls instanceof Map ? [...fold.calls.values()] : [];
    const host = fold?.host || null;
    const executions = executionsOf(live);
    const observed = executions.length + (fold?.legacy?.calls || 0);
    const calls = Math.max(Number.isInteger(host?.calls) ? host.calls : 0, observed);
    const coverage = fold?.coverage, bounded = boundedRead(coverage);
    // Preserve the row's complete-journal fallback for superseded host errors and pre-ID summaries only.
    let retired = retiredWaits(fold);
    if (executions.length === host?.calls && !fold.legacy?.calls && !toolEvidenceIncomplete(coverage) && executions.every(c => c.settlement)) {
        for (const [key, call] of fold.calls) if (call.settlement?.status === 'ok' && !host.waits?.has(key)
            && (call.hadHostError || (!host.waits && call.waitEnded))) retired++;
    }
    const observedErrors = live.filter(call => call.status === 'error').length + (fold?.legacy?.errors || 0);
    const errors = Math.max((Number.isInteger(host?.errors) ? host.errors : 0) - retired, observedErrors);
    const liveCounts = new Map();
    for (const call of executions) liveCounts.set(call.tool, (liveCounts.get(call.tool) || 0) + 1);
    // Never summed: identified calls covering the count outrank differing host names, a whole host list fewer identified calls.
    const named = Object.entries(host?.counts || {}), tally = list => list.reduce((sum, [name, n]) => sum + (name ? n : 0), 0);
    const complete = named.reduce((sum, [, n]) => sum + n, 0) === calls, hostNamed = tally(named), identified = tally([...liveCounts]);
    const useHost = named.length > 0 && (identified < calls ? complete || hostNamed > identified  // else the list naming more
        : complete && named.every(([name, n]) => liveCounts.get(name) === n));
    const partialNames = !complete && (named.length > 0 || liveCounts.size > 0);
    const partial = toolReadFailed(coverage) || (!bounded && observed < calls && (Boolean(coverage) || partialNames));
    // The selected total vouches for the calls seen only when it counts at least as many: a lagging one does not. Nor
    // while it counts calls never identified here (a bounded journal, or a total above every call identified) and some
    // call identified here is not proven among those it counts (noteToolHostMetrics `final`, `counted`): that call may
    // or may not be one of them, so the total stays a known minimum, never summed with it, and a running one stays
    // `calling`, until a terminal or recorded total or a whole read covers them. After a retry, count membership
    // from older reads cannot vouch for the selected attempt's total; use the settlements carried by its own read.
    const legacyCalls = fold?.legacy?.calls || 0;
    const running = Number.isInteger(host?.calls) && !host.final;
    const fresh = call => running && (!call.counted || fold.retried && call.readAt !== host.aggRead);
    const after = executions.filter(fresh).length;
    // A running aggregate can count an unidentified call. Later evidence reaching its number does not prove overlap.
    const torn = toolReadFailed(coverage) || toolReadFailed(host?.aggScope?.coverage);
    const short = running && (torn || host.calls > (host.aggScope?.settled ?? 0));
    const ambiguous = after > 0 && (bounded || short || host.calls > executions.length + legacyCalls)
        && host.calls > executions.length - after + legacyCalls;
    // The gateway samples the running aggregate and the journal separately: more matched entries can mean more
    // executions than the total knows. Never add `matched` to the count; it includes invocations rejected before start.
    const outrun = bounded && running && !fold.retried && coverage.matched > host.calls;
    const vouched = Number.isInteger(host?.calls) && host.calls >= observed && !ambiguous;
    // Frames the room may have missed (noteToolGap) leave calls unread until proof pays the gap (noteToolHostMetrics). A
    // retry may inherit some calls, and a lagging total over an incomplete read leaves calls unread: until the full
    // journal is read, the larger count is a minimum, and no call seen is not a proven zero.
    const gap = Boolean(fold?.gap);
    const unsure = gap || ambiguous || outrun || running && torn
        || (fold?.retried ? !coverage || partial || bounded : !vouched && (partial || bounded));
    const atLeast = calls > 0 && unsure;
    const displayCount = calls === 0 && (partial || unsure) ? null : calls;
    const headline = displayCount === null ? tr('task.tools.history_incomplete', 'Tool history incomplete') : toolCallWords(displayCount, atLeast);
    // While the count is uncertain, two name lists neither of which covers the other both stay, each under its source:
    // the same call can carry different names, so they are neither summed nor erased.
    const apart = (partial || bounded || unsure) && named.length > 0 && liveCounts.size > 0
        && !namedWithin(named, liveCounts) && !namedWithin([...liveCounts], new Map(named));
    const shown = useHost ? hostNamed : identified, unnamed = shown > 0 && !partial && !bounded ? calls - shown : 0;
    // A running aggregate counts delivered results, so it never settles an unsettled live start, including after a
    // retry. An end-of-attempt total can cover live calls of its own attempt when it counts enough. A later attempt
    // or a finished card rests its calls separately (restToolCalls).
    const lagging = Number.isInteger(host?.calls)
        && host.calls < executions.filter(call => call.live || host.attempt == null || !fold.retried).length;
    const calling = live.some(call => call.status === 'calling'
        && (!host?.final || lagging || call.attempt > (host.attempt ?? -1)));
    const waited = host?.waits?.size || live.some(call => call.waitEnded) || fold?.legacy?.wait_ended;
    return {
        phase: errors > 0 ? 'warn' : calling ? 'calling' : 'result',
        headline: headline + (errors > 0 ? ` · ${fmt(errors === 1 ? '{n} error' : '{n} errors', { n: errors })}` : '')
            + (waited ? ` · ${tr('task.tools.wait_ended', 'wait ended')}` : '')
            + (calls && (live.some(call => ['unknown', 'wait_ended'].includes(call.status)) || fold?.legacy?.unknown)
                ? ` · ${tr('task.tools.outcome_unknown', 'outcome unknown')}` : ''),
        body: '',
        fullBody: (partial || bounded || unsure ? (partial || gap || ambiguous && short && !bounded
            ? tr('task.tools.incomplete', 'Invocation evidence is incomplete.')
            : bounded ? tr('task.tools.bounded_window', 'Only recent tool history was read.')
            : tr('task.tools.earlier_attempts', 'Earlier attempts count only the calls seen here.'))
            + (coverage?.source ? ` ${fmt('Source: {source}.', { source: coverage.source })}` : '') + ' ' : '')
            + (apart ? `${fmt('Seen here: {names}.', { names: perToolLine([...liveCounts]) })} ${fmt('Task reports: {names}.', { names: perToolLine(named) })}`
                : perToolLine(useHost ? named : [...liveCounts])  // a counted call no list names (a legacy row) is said, never dropped
                + (unnamed > 0 ? ` · ${fmt(unnamed === 1 ? '{n} more call' : '{n} more calls', { n: unnamed })}` : '')),
        // A proven zero with nothing else to say is a fact of Details (and of Supervision), never a row: the one
        // predicate for keeping, upserting or retiring the folded row. An unproven zero says its gap only when this
        // task's own evidence is short (a failed read, calls matched beyond those shown); a global bound, a retry or a
        // missed frame alone proves no call (gateway/history.py), so a silent turn draws no row and states no zero.
        visible: calls > 0 || errors > 0 || Boolean(waited) || displayCount === null && toolEvidenceIncomplete(coverage),
        // Host-stamped routing/completion acts are receipts, never work: an observed call that is neither stays
        // content whatever the scalars say, and so does a work an attempt's own counts proved (noteToolHostMetrics),
        // whatever receipt calls were seen. Missing aggregates do not erase complete per-invocation receipt evidence.
        receipt: calls > 0 && errors <= 0 && !(fold?.worked > 0) && executions.every((call) => call.receipt)
            && (Number(host?.routing || 0) + Number(host?.completion || 0) >= calls
                || !toolEvidenceIncomplete(coverage) && executions.length >= calls),
        calls, errors, atLeast, displayCount,
    };
}

// Translate the entire phrase so the minimum sign stays with the number in languages with a different word order.
export const toolCallWords = (n, atLeast) => atLeast ? fmt(n === 1 ? '≥{n} tool call' : '≥{n} tool calls', { n })
    : fmt(n === 1 ? '{n} tool call' : '{n} tool calls', { n });
