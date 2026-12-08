// Unified chronological partitioner shared by direct subagent launch runs and root work-log runs.
// Places both kinds against the same visible feed barriers in one sorted timeline per barrier slot
// so tools and subagents interleave accurately without grouping across each other or inventing timestamps.
import { toolEvidenceView } from './chat_activity.js';
import { compareTimelineOrder, timelineTime } from './chat_timeline_order.js';

/** Visible non-child feed rows split consecutive chronological groups; chrome, hidden rows, and split run wrappers are transparent. */
export function isSplitBarrier(node) {
    if (!node || node.hidden) return false;
    const cls = node.classList;
    if (!cls) return false;
    return !(cls.contains('chat-load-older') || cls.contains('chat-empty-welcome')
        || cls.contains('typing-bubble') || cls.contains('chat-subagents-run')
        || cls.contains('chat-worklog-run'));
}

export function compareTimeOnly(a, b) {
    const at = Number(a?.ts), bt = Number(b?.ts);
    if (!Number.isFinite(at) || !Number.isFinite(bt)) return NaN;
    if (at !== bt) return at - bt;
    const aTail = a?.tsTail || '', bTail = b?.tsTail || '';
    return aTail === bTail ? 0 : aTail > bTail ? 1 : -1;
}

/** Canonical launch/row order: exact timeline timestamp + physical history position, deterministic arrival seq only on ties. */
export function compareLaunchNodes(a, b, seqOf = () => 0) {
    if (a === b) return 0;
    const aTimed = Boolean(a?.dataset?.ts);
    const bTimed = Boolean(b?.dataset?.ts);
    if (aTimed && bTimed) {
        const order = compareTimelineOrder(a.dataset, b.dataset);
        if (Number.isFinite(order) && order !== 0) return order;
    } else if (aTimed !== bTimed) {
        return aTimed ? -1 : 1;
    }
    const sa = seqOf(a), sb = seqOf(b);
    return Number.isFinite(sa) && Number.isFinite(sb) && sa !== sb ? sa - sb : 0;
}

/** Relevant invocations for work-log display: pure non-error receipts never appear; receipt-only turns produce []. */
export function relevantWorkLogInvocations(view) {
    if (!view || view.receipt) return [];
    const list = Array.isArray(view.invocations) ? view.invocations : [];
    return list.filter((call) => !call.receipt || call.status === 'error' || call.waitEnded);
}

/** Quick check whether any non-portal record carries tool-fold evidence worth considering. */
export function hasRecordWorkLogEvidence(records, isPortal = () => false) {
    if (!records) return false;
    for (const r of records.values()) {
        if (r?.toolFold && !isPortal(r)
                && (r.toolFold.calls?.size || r.toolFold.host?.calls || r.toolFold.legacy?.calls || r.toolFold.coverage)) {
            return true;
        }
    }
    return false;
}

/**
 * Whether any direct subagent launch or relevant recorded root tool invocation will partition
 * between `existing` and `next` (used during replay to prevent media galleries from merging across
 * not-yet-mounted chronological runs). Child-scoped tools, receipts, portals, and untimed rows never split.
 */
export function hasPendingTimelineRunBetween({
    existing,
    next,
    records,
    hasSubagents = false,
    isPortal = () => false,
    seqOf = () => 0,
}) {
    if (!existing || !next || !records) return false;
    if (!existing.dataset?.ts || !next.dataset?.ts) return false;
    if (hasSubagents) {
        for (const record of records.values()) {
            if (!record?.isSubagent || !record.parentGroupId || !record.root?.dataset?.ts) continue;
            const parent = records.get(record.parentGroupId);
            if (!parent || parent.isSubagent || isPortal(parent)) continue;
            if (compareLaunchNodes(existing, record.root, seqOf) <= 0
                    && compareLaunchNodes(record.root, next, seqOf) <= 0) {
                return true;
            }
        }
    }
    const existingTs = Number(existing.dataset.ts);
    const nextTs = Number(next.dataset.ts);
    if (!Number.isFinite(existingTs) || !Number.isFinite(nextTs)) return false;
    const existingTime = { ts: existingTs, tsTail: existing.dataset.tsTail || '' };
    const nextTime = { ts: nextTs, tsTail: next.dataset.tsTail || '' };
    for (const record of records.values()) {
        if (!record?.toolFold?.calls?.size || record.isSubagent || isPortal(record)) continue;
        const rootRawTs = record.root?.dataset?.ts;
        if (rootRawTs != null && rootRawTs !== '') {
            const rootTs = Number(rootRawTs);
            if (Number.isFinite(rootTs)
                    && compareTimeOnly(nextTime, { ts: rootTs, tsTail: record.root.dataset.tsTail || '' }) < 0) {
                continue;
            }
        }
        const view = toolEvidenceView(record.toolFold);
        for (const call of relevantWorkLogInvocations(view)) {
            if (!call.firstTs) continue;
            const parsed = timelineTime(call.firstTs);
            if (!Number.isFinite(parsed.ts)) continue;
            if (compareTimeOnly(existingTime, parsed) <= 0 && compareTimeOnly(parsed, nextTime) < 0) {
                return true;
            }
        }
    }
    return false;
}

function compareMixedItem(a, b, seqOf) {
    const cmp = compareTimeOnly(a.time, b.time);
    if (Number.isFinite(cmp) && cmp !== 0) return cmp;
    if (a.kind !== b.kind) return a.kind === 'worklog' ? -1 : 1;
    if (a.kind === 'subagent') return compareLaunchNodes(a.child.root, b.child.root, seqOf);
    if (a.parentId === b.parentId) return a.orderIdx - b.orderIdx;
    const parentOrder = compareLaunchNodes(a.record.root, b.record.root, seqOf);
    if (parentOrder !== 0) return parentOrder;
    return a.parentId < b.parentId ? -1 : a.parentId > b.parentId ? 1 : 0;
}

/**
 * Partition direct subagent launches and root tool invocations together against visible feed barriers:
 * - Consecutive items of the same `(kind, parentId)` in a barrier slot share one collapsible run;
 * - Any intervening feed barrier, another kind (tool vs child), or another parent splits runs;
 * - Inside a parent card's own initial slot, `.chat-worklog` renders above `.chat-subagents`:
 *   an initial worklog run stays inline (and an immediately following subagent run of the same parent
 *   also stays inline below it), whereas an initial subagent run stays inline and any subsequent worklog
 *   splits into a feed-level `.chat-worklog-run` after the card so display order is never inverted;
 * - Child cards (`isSubagent`) keep all of their tool calls strictly inline inside their own card;
 * - Untimed children and untimed/aggregate tool calls stay inline under their parent (no invented timestamps).
 */
export function partitionMixedTimelineRuns({
    feed,
    records,
    isPortal = () => false,
    isBarrier = isSplitBarrier,
    seqOf = () => 0,
}) {
    const inlineSubagentRuns = new Map();
    const inlineWorkLogRuns = new Map();
    const feedRuns = [];
    let latestTimedWorkLog = null;
    let hasTimedWorkLogs = false;
    if (!records) {
        return { inlineSubagentRuns, inlineWorkLogRuns, feedRuns, latestTimedWorkLog, hasTimedWorkLogs };
    }

    const directChildren = [];
    const rootWorkLogs = [];
    for (const record of records.values()) {
        if (!record?.root) continue;
        if (record.isSubagent) {
            if (record.parentGroupId) {
                const parent = records.get(record.parentGroupId);
                if (parent && !parent.isSubagent && !isPortal(parent) && parent.root?.isConnected) {
                    directChildren.push(record);
                }
            }
            if (record.toolFold && !isPortal(record)) {
                const view = toolEvidenceView(record.toolFold);
                if (!view.receipt && (view.calls > 0 || view.gap.partial)) {
                    inlineWorkLogRuns.set(record.groupId, {
                        record,
                        view,
                        invocations: relevantWorkLogInvocations(view),
                        includeGap: true,
                    });
                }
            }
            continue;
        }
        if (record.toolFold && !isPortal(record)) {
            const view = toolEvidenceView(record.toolFold);
            if (view.receipt || (view.calls === 0 && !view.gap.partial)) continue;
            const invocations = relevantWorkLogInvocations(view);
            if (!feed || !record.root.isConnected) {
                inlineWorkLogRuns.set(record.groupId, { record, view, invocations, includeGap: true });
            } else {
                rootWorkLogs.push({ record, view, invocations });
            }
        }
    }

    // Fast exit: avoid enumerating feed DOM when there are no mounted subagents or root work logs to place.
    if (!directChildren.length && !rootWorkLogs.length) {
        return { inlineSubagentRuns, inlineWorkLogRuns, feedRuns, latestTimedWorkLog, hasTimedWorkLogs };
    }

    const managedRoots = new Set(directChildren.map((record) => record.root));
    const barriers = feed
        ? Array.from(feed.children || []).filter((node) => isBarrier(node) && !managedRoots.has(node))
        : [];
    const barrierIndex = new Map(barriers.map((node, index) => [node, index]));
    // Continue reanchors the visible successor at the start of the entire work.
    // Its predecessor still owns its calls, but no longer owns a visible barrier.
    const visibleRoot = record => (record.root.hidden && record.root.dataset?.episodeOf
        && records.get(record.root.dataset.episodeOf)?.root) || record.root;
    const barrierTimes = barriers.map((node) => {
        const raw = node.dataset?.ts;
        if (raw == null || raw === '') return null;
        const ts = Number(raw);
        return Number.isFinite(ts) ? { ts, tsTail: node.dataset.tsTail || '' } : null;
    });
    let monotonicBarriers = true;
    for (let i = 0; i < barrierTimes.length; i += 1) {
        if (!barrierTimes[i] || (i > 0 && compareTimeOnly(barrierTimes[i - 1], barrierTimes[i]) > 0)) {
            monotonicBarriers = false;
            break;
        }
    }

    const byLaunch = (a, b) => compareLaunchNodes(a.root, b.root, seqOf);
    const buckets = Array.from({ length: barriers.length + 1 }, () => []);

    // 1. Place direct subagent launches into barrier buckets (untimed children stay inline).
    const timedChildren = [];
    for (const child of directChildren) {
        const rawTs = child.root.dataset?.ts;
        const numTs = rawTs != null && rawTs !== '' ? Number(rawTs) : NaN;
        if (!Number.isFinite(numTs)) {
            const list = inlineSubagentRuns.get(child.parentGroupId) || [];
            list.push(child);
            inlineSubagentRuns.set(child.parentGroupId, list);
            continue;
        }
        timedChildren.push({ child, time: { ts: numTs, tsTail: child.root.dataset.tsTail || '' } });
    }

    if (monotonicBarriers) {
        for (const { child, time } of timedChildren) {
            const parent = records.get(child.parentGroupId);
            const parentIdx = barrierIndex.has(parent.root) ? barrierIndex.get(parent.root) : -1;
            let lo = parentIdx >= 0 ? parentIdx + 1 : 0;
            let hi = barriers.length;
            while (lo < hi) {
                const mid = (lo + hi) >>> 1;
                if (compareTimeOnly(barrierTimes[mid], time) < 0) lo = mid + 1;
                else hi = mid;
            }
            let slot = lo;
            for (let i = lo; i < barriers.length; i += 1) {
                if (compareLaunchNodes(barriers[i], child.root, seqOf) > 0) break;
                slot = i + 1;
            }
            buckets[slot].push({ kind: 'subagent', parentId: child.parentGroupId, child, time });
        }
    } else {
        const timedByParent = new Map();
        for (const entry of timedChildren) {
            const list = timedByParent.get(entry.child.parentGroupId) || [];
            list.push(entry);
            timedByParent.set(entry.child.parentGroupId, list);
        }
        for (const [parentId, list] of timedByParent) {
            list.sort((a, b) => byLaunch(a.child, b.child));
            const parent = records.get(parentId);
            const parentIdx = barrierIndex.has(parent.root) ? barrierIndex.get(parent.root) : -1;
            let cursor = parentIdx >= 0 ? parentIdx + 1 : 0;
            for (const { child, time } of list) {
                let slot = cursor;
                for (let i = cursor; i < barriers.length; i += 1) {
                    if (compareLaunchNodes(barriers[i], child.root, seqOf) > 0) break;
                    slot = i + 1;
                    if (cursor === i && barrierTimes[i] && compareTimeOnly(barrierTimes[i], time) < 0) cursor = i + 1;
                }
                buckets[slot].push({ kind: 'subagent', parentId, child, time });
            }
        }
    }

    // 2. Place mounted root tool invocations into the same barrier buckets (untimed calls stay inline).
    const rootWorkLogMeta = new Map();
    for (const { record, view, invocations } of rootWorkLogs) {
        const parentIdx = barrierIndex.get(visibleRoot(record)) ?? -1;
        const inlineSlot = parentIdx >= 0 ? parentIdx + 1 : 0;
        const untimed = [];
        rootWorkLogMeta.set(record.groupId, { record, view, inlineTimed: [], untimed, feedRuns: [] });
        for (let orderIdx = 0; orderIdx < invocations.length; orderIdx += 1) {
            const call = invocations[orderIdx];
            const parsed = call.firstTs ? timelineTime(call.firstTs) : { ts: NaN, tsTail: '' };
            if (!Number.isFinite(parsed.ts)) {
                untimed.push(call);
                continue;
            }
            hasTimedWorkLogs = true;
            if (!latestTimedWorkLog || compareTimeOnly(parsed, latestTimedWorkLog) > 0) {
                latestTimedWorkLog = parsed;
            }
            let slot = inlineSlot;
            if (monotonicBarriers) {
                let lo = inlineSlot;
                let hi = barriers.length;
                while (lo < hi) {
                    const mid = (lo + hi) >>> 1;
                    if (compareTimeOnly(barrierTimes[mid], parsed) <= 0) lo = mid + 1;
                    else hi = mid;
                }
                slot = lo;
            } else {
                for (let i = inlineSlot; i < barriers.length; i += 1) {
                    const bTime = barrierTimes[i];
                    if (!bTime || compareTimeOnly(bTime, parsed) > 0) break;
                    slot = i + 1;
                }
            }
            buckets[slot].push({
                kind: 'worklog',
                parentId: record.groupId,
                record,
                view,
                call,
                time: parsed,
                orderIdx,
            });
        }
    }

    // 3. Sort each bucket chronologically across both kinds, group consecutive same-(kind, parentId) runs,
    //    and keep only order-preserving initial runs inline inside their owner card.
    const addInlineSubagents = (parentId, items) => {
        const existing = inlineSubagentRuns.get(parentId) || [];
        for (const item of items) existing.push(item.child);
        inlineSubagentRuns.set(parentId, existing);
    };
    const addInlineWorkLog = (parentId, items) => {
        const meta = rootWorkLogMeta.get(parentId);
        if (!meta) return;
        for (const item of items) meta.inlineTimed.push(item.call);
    };

    for (let slot = 0; slot < buckets.length; slot += 1) {
        const items = buckets[slot];
        if (!items.length) continue;
        items.sort((a, b) => compareMixedItem(a, b, seqOf));
        const runs = [];
        for (const item of items) {
            const prev = runs[runs.length - 1];
            if (prev && prev.kind === item.kind && prev.parentId === item.parentId) {
                prev.items.push(item);
            } else {
                runs.push({ kind: item.kind, parentId: item.parentId, items: [item] });
            }
        }
        const prevBarrier = slot > 0 ? barriers[slot - 1] : null;
        const nextBarrier = slot < barriers.length ? barriers[slot] : null;
        const isInlineOwner = (parent) => {
            if (!parent) return false;
            if (prevBarrier === visibleRoot(parent)) return true;
            return Boolean(parent.root?.hidden && parent.root.dataset?.episodeOf)
                && !(prevBarrier && compareLaunchNodes(prevBarrier, parent.root, seqOf) > 0);
        };

        let startFeedIdx = 0;
        const firstRun = runs[0];
        const firstParent = firstRun ? records.get(firstRun.parentId) : null;
        if (firstRun && isInlineOwner(firstParent)) {
            if (firstRun.kind === 'worklog') {
                addInlineWorkLog(firstRun.parentId, firstRun.items);
                startFeedIdx = 1;
                const secondRun = runs[1];
                if (secondRun && secondRun.kind === 'subagent' && secondRun.parentId === firstRun.parentId) {
                    addInlineSubagents(secondRun.parentId, secondRun.items);
                    startFeedIdx = 2;
                }
            } else {
                addInlineSubagents(firstRun.parentId, firstRun.items);
                startFeedIdx = 1;
            }
        }

        for (let idx = startFeedIdx; idx < runs.length; idx += 1) {
            const run = runs[idx];
            if (run.kind === 'subagent') {
                feedRuns.push({
                    kind: 'subagent',
                    parentId: run.parentId,
                    children: run.items.map((entry) => entry.child),
                    beforeBarrier: nextBarrier,
                    slotOrder: slot,
                    anchorTime: run.items[0]?.time || null,
                });
            } else {
                const first = run.items[0];
                const runObj = {
                    kind: 'worklog',
                    parentId: run.parentId,
                    record: first.record,
                    view: first.view,
                    invocations: run.items.map((entry) => entry.call),
                    beforeBarrier: nextBarrier,
                    slotOrder: slot,
                    anchorTime: first.time || null,
                    includeGap: false,
                };
                feedRuns.push(runObj);
                rootWorkLogMeta.get(run.parentId)?.feedRuns.push(runObj);
            }
        }
    }

    for (const list of inlineSubagentRuns.values()) list.sort(byLaunch);
    for (const [parentId, meta] of rootWorkLogMeta) {
        const inlineList = [...meta.inlineTimed, ...meta.untimed];
        const splitRuns = meta.feedRuns;
        if (splitRuns.length > 0) {
            splitRuns[splitRuns.length - 1].includeGap = true;
        }
        if (inlineList.length > 0 || splitRuns.length === 0) {
            inlineWorkLogRuns.set(parentId, {
                record: meta.record,
                view: meta.view,
                invocations: inlineList,
                includeGap: splitRuns.length === 0,
            });
        }
    }

    return { inlineSubagentRuns, inlineWorkLogRuns, feedRuns, latestTimedWorkLog, hasTimedWorkLogs };
}
