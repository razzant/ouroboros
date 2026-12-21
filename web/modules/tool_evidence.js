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
    if (!record.toolFold) record.toolFold = { calls: new Map(), host: null, retried: Boolean(record.toolsRetried) };
    return record.toolFold;
}

/** One frame's fact about one invocation: {key, status, receipt, tool, fact, attempt}. Start, wait and settlement are
 * independent facts, so a late or reordered start never reopens a settled call, and a true result replaces only one
 * the host settled itself (host_error, interrupted). `attempt` is the producer's own (a live frame's task_attempt): a
 * journal replay has none and never takes its carrier's, because one carrier holds every attempt. A start of an
 * attempt older than the card's is history: it is never `calling`. */
export function noteToolCall(record, observation) {
    const key = observation?.key;
    if (!record || !key) return record;
    const { calls } = ensureToolFold(record);
    const prev = calls.get(key);
    const fact = observation.fact || (['ok', 'error'].includes(observation.status) ? 'settled' : 'started');
    const attempt = prev?.attempt ?? observation.attempt;
    const next = { ...prev,
        receipt: prev?.receipt ?? Boolean(observation.receipt),
        tool: observation.tool || prev?.tool || '',
        ...(Number.isSafeInteger(attempt) ? { attempt } : {}),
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
    } else if (fact === 'wait_ended') next.waitEnded = true;
    else next.started = true;
    next.live = !record.finished && !next.retired && !(next.attempt < record.cardAttempt)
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
 * overlapping windows can lose a legacy row, so legacy totals keep maxima, never a sum. Even stale reads add their
 * observations. Only a read at or after both the retry and the last accepted coverage can replace the coverage. */
export function noteToolHostMetrics(record, host) {
    let clearedNotice = false;
    for (const observation of host?.evidence?.observations || [])
        clearedNotice = applyToolObservation(record, observation).clearedNotice || clearedNotice;
    const fold = ensureToolFold(record), legacy = host?.evidence?.legacy, held = fold.legacy;
    const most = key => Math.max(Number(held[key] || 0), Number(legacy[key] || 0));
    const order = host?.readOrder ?? -Infinity;
    if (host?.evidence?.coverage && order >= (record.toolsSince ?? -Infinity) && order >= (fold.coverageOrder ?? -Infinity)) {
        fold.coverage = host.evidence.coverage;
        fold.coverageOrder = host.readOrder;
    }
    if (legacy) fold.legacy = held
        ? { calls: most('calls'), errors: most('errors'), wait_ended: most('wait_ended') > 0, unknown: most('unknown') > 0 }
        : legacy;
    if (record.finished) restToolCalls(fold);
    const known = fold.host || {};
    const rise = key => (host?.[key] == null ? (known[key] ?? null) : Math.max(host[key], known[key] ?? 0));
    const listed = list => Object.values(list || {}).reduce((sum, n) => sum + (Number(n) || 0), 0);
    const next = host?.counts, size = typeof next === 'object' && listed(next);
    const counts = size && size >= listed(known.counts) ? next : known.counts ?? null;
    fold.host = {
        calls: rise('calls'), errors: host?.errors ?? known.errors ?? null, routing: rise('routing'), completion: rise('completion'), counts,
        // A new count names its waits (possibly none); an old one has no such list.
        waits: host?.waits ? new Set(host.waits.map(id => `tool:${record.groupId}:${id}`))
            : host?.errors == null ? known.waits : undefined,
    };
    return { ...toolEvidenceView(record.toolFold), clearedNotice };
}

/** A new attempt rests what it supersedes: a start of an earlier or unknown attempt can no longer be `calling`, and a
 * duplicate start cannot revive it, while its wait and actual outcome may still arrive. A start that `attempt`'s own
 * frames numbered (it can precede the selection that heals a missed task_started) stays as it was. Without an
 * attempt (a finished card), every call rests. */
export const restToolCalls = (fold, attempt) => fold.calls.forEach(call => {
    if (call.attempt >= attempt) return;
    call.retired = true; call.live = false; call.status = call.settlement?.status || (call.waitEnded ? 'wait_ended' : 'unknown');
});

// Only a read dispatched on or after the newer attempt can prove its coverage. An older partial read can still explain a gap.
export function noteToolRetry(record, { attempt, order, switched = false } = {}) {
    const fresh = !record.toolsRetried, fold = record.toolFold;
    record.toolsRetried = true;
    if (fold) fold.retried = true;
    if (attempt != null) {
        const since = order ?? nextRevisionOrder();
        record.toolsSince = Math.max(record.toolsSince ?? since, since);
        if (fold && !toolEvidenceIncomplete(fold.coverage) && !(fold.coverageOrder >= record.toolsSince)) fold.coverage = undefined;
        if (switched && fold) restToolCalls(fold, attempt);
    }
    return fresh;
}

// A host-stamped direct or Presence turn begins at physical attempt 0. This only qualifies its tool count.
export function noteZeroBased(record, observedAttempt, order) {
    if (record.isSubagent) return false;
    record.zeroBased = true;
    const attempt = Math.max(record.cardAttempt ?? 0, observedAttempt ?? 0);
    return attempt > 0 && !record.toolsRetried && noteToolRetry(record, { attempt, order });
}

export function noteToolCount(record, view) {
    record.toolCalls = view.displayCount;
    record.toolCallsAtLeast = view.atLeast ? view.calls : null;
}

/** Fold each invocation before rebuilding its row from observations and totals. A call numbered by another attempt
 * than the card's (or than the first numbered call, before the card knows its attempt) proves the journal spans
 * attempts, so the count turns into a known minimum at once; the call never selects the card's attempt or its controls. */
export function applyToolObservation(record, observation) {
    const key = observation.key;
    const prior = record.toolFold?.calls.get(key)?.settlement;
    noteToolCall(record, observation);
    const fold = record.toolFold, attempt = fold.calls.get(key)?.attempt;
    if (observation.direct === true) noteZeroBased(record, attempt);
    if (Number.isSafeInteger(attempt)) {
        const base = record.cardAttempt ?? fold.attempt;
        if (base != null && attempt !== base) noteToolRetry(record);
        if (fold.attempt == null) fold.attempt = attempt;
    }
    const view = toolEvidenceView(fold);
    noteToolCount(record, view);
    record.toolErrors = view.errors;
    // An accepted failure retires only the provisional wait; its actual diagnostic remains.
    const settled = fold.calls.get(key)?.settlement;
    if (record.items && settled && (settled.status === 'ok' || settled !== prior)) {
        const count = record.items.length;
        record.items = record.items.filter(item => item.dedupeKey !== key || !(settled.status === 'ok' || item.provisionalToolWait));
        view.clearedNotice = count !== record.items.length;
    }
    return view;
}

const perToolLine = (entries) => entries
    .filter(([name, n]) => name && n > 0)
    .map(([name, n]) => (n > 1 ? `${name} ×${n}` : name)).join(' · ');

// Every named entry of `list` is within `counts` (a Map of name to calls).
const namedWithin = (list, counts) => list.every(([name, n]) => !name || (counts.get(name) || 0) >= n);

// A read that failed (a recorded gap, an unreadable live file), not one that stopped at a bound.
const toolReadFailed = coverage => Boolean(coverage && (coverage.gaps?.length
    || coverage.source && !Number.isFinite(coverage.live_size)));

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
 * is a known minimum while the journal is not fully read after a retry, or while a lagging total sits under an
 * incomplete read. A bounded read is not an unknown invocation outcome. */
export function toolEvidenceView(fold = null) {
    const live = fold?.calls instanceof Map ? [...fold.calls.values()] : [];
    const host = fold?.host || null;
    const executions = live.filter(call => !call.settlement?.notStarted);
    const observed = executions.length + (fold?.legacy?.calls || 0);
    const calls = Math.max(Number.isInteger(host?.calls) ? host.calls : 0, observed);
    const coverage = fold?.coverage;
    // A counted call without a record is unread behind a bound, otherwise missing.
    const bounded = Boolean(coverage) && (coverage.archives_bounded || coverage.archives_available > coverage.archives
        || coverage.live_size > coverage.live_window || coverage.matched > coverage.shown);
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
    // The selected total vouches for the calls seen only when it counts at least as many: a lagging one does not.
    const vouched = Number.isInteger(host?.calls) && host.calls >= observed;
    // A retry may inherit some calls, and a lagging total over an incomplete read leaves calls unread: until the full
    // journal is read, the larger count is a minimum, and no call seen is not a proven zero.
    const unsure = fold?.retried ? !coverage || partial || bounded : !vouched && (partial || bounded);
    const atLeast = calls > 0 && unsure;
    const displayCount = calls === 0 && (partial || unsure) ? null : calls;
    const headline = displayCount === null ? tr('task.tools.history_incomplete', 'Tool history incomplete') : toolCallWords(displayCount, atLeast);
    // While the count is uncertain, two name lists neither of which covers the other both stay, each under its source:
    // the same call can carry different names, so they are neither summed nor erased.
    const apart = (partial || bounded || unsure) && named.length > 0 && liveCounts.size > 0
        && !namedWithin(named, liveCounts) && !namedWithin([...liveCounts], new Map(named));
    const shown = useHost ? hostNamed : identified, unnamed = shown > 0 && !partial && !bounded ? calls - shown : 0;
    // A host total that states its attempt's facts has settled its calls. A journal read alone leaves a host slot that
    // states nothing (noteToolHostMetrics), so a live start of the selected attempt under it is still `calling`.
    const stated = [host?.calls, host?.errors, host?.routing, host?.completion, host?.counts].some(value => value != null);
    return {
        phase: errors > 0 ? 'warn'
            : ((!stated && live.some((call) => call.status === 'calling')) ? 'calling' : 'result'),
        headline: headline + (errors > 0 ? ` · ${fmt(errors === 1 ? '{n} error' : '{n} errors', { n: errors })}` : '')
            + (host?.waits?.size || live.some(call => call.waitEnded) || fold?.legacy?.wait_ended ? ` · ${tr('task.tools.wait_ended', 'wait ended')}` : '')
            + (calls && (live.some(call => ['unknown', 'wait_ended'].includes(call.status)) || fold?.legacy?.unknown)
                ? ` · ${tr('task.tools.outcome_unknown', 'outcome unknown')}` : ''),
        body: '',
        fullBody: (partial || bounded || unsure ? (partial ? tr('task.tools.incomplete', 'Invocation evidence is incomplete.')
            : bounded ? tr('task.tools.bounded_window', 'Only recent tool history was read.')
            : tr('task.tools.earlier_attempts', 'Earlier attempts count only the calls seen here.'))
            + (coverage?.source ? ` ${fmt('Source: {source}.', { source: coverage.source })}` : '') + ' ' : '')
            + (apart ? `${fmt('Seen here: {names}.', { names: perToolLine([...liveCounts]) })} ${fmt('Task reports: {names}.', { names: perToolLine(named) })}`
                : perToolLine(useHost ? named : [...liveCounts])  // a counted call no list names (a legacy row) is said, never dropped
                + (unnamed > 0 ? ` · ${fmt(unnamed === 1 ? '{n} more call' : '{n} more calls', { n: unnamed })}` : '')),
        visible: true,
        // Host-stamped routing/completion acts are receipts, never work: an observed call that is neither stays
        // content whatever the scalars say. Missing aggregates do not erase complete per-invocation receipt evidence.
        receipt: calls > 0 && errors <= 0 && executions.every((call) => call.receipt) && (Number(host?.routing || 0)
            + Number(host?.completion || 0) >= calls || !toolEvidenceIncomplete(coverage) && executions.length >= calls),
        calls, errors, atLeast, displayCount,
    };
}

// Translate the entire phrase so the minimum sign stays with the number in languages with a different word order.
export const toolCallWords = (n, atLeast) => atLeast ? fmt(n === 1 ? '≥{n} tool call' : '≥{n} tool calls', { n })
    : fmt(n === 1 ? '{n} tool call' : '{n} tool calls', { n });
