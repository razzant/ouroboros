// Compact in-place disclosures over the canonical card records: grouped direct child cards,
// a live public update_focus Thinking/Thought disclosure, and the room's scroll-step selector.
// No second feed, timers, extra LLM calls, raw provider reasoning, or invented history.
import { LIVE_CHEVRON, formatMsgTime } from './chat_activity.js';
import {
    compareLaunchNodes,
    hasPendingTimelineRunBetween,
    isSplitBarrier,
    partitionMixedTimelineRuns,
} from './chat_timeline_partition.js';
import { keepSelection, restoreSelection } from './chat_render_batch.js';
import { createWorkLogController } from './chat_work_log.js';
import { formatLogDuration } from './log_events.js';
import { fmt, tr } from './i18n.js';
import { isoMicros } from './utils.js';
import { avatarImage, avatarLabel, avatarStack } from './subagent_avatars.js';

export { compareLaunchNodes, isSplitBarrier };

export function directSubagentNodes(container) {
    if (!container?.children) return [];
    return Array.from(container.children).filter(
        (node) => node?.classList?.contains('chat-live-card') && node.classList.contains('subagent'),
    );
}

function nextVisibleBubble(start) {
    let cur = start;
    while (cur && (cur.hidden || !cur.classList?.contains('chat-bubble'))) cur = cur.nextElementSibling;
    return cur || null;
}

/**
 * Partition direct children of placed non-subagent, non-portal roots into chronological launch runs:
 * - adjacent launches of the same known parent share one collapsible group;
 * - any visible non-child row (assistant/owner text, system notice, delivery, another root card),
 *   another parent's launch, or an intervening root work-log call splits groups;
 * - the initial run immediately after its own parent card stays inline in `parent.subagentsEl`;
 * - any run separated by a visible barrier or tool becomes a chronological feed-level `.chat-subagents-run` in `feed`;
 * - untimed children stay inline under their parent (no guessed timing); nested grandchildren stay in their subagent parent.
 */
export function partitionChronologicalRuns({ feed, records, isPortal = () => false, seqOf = () => 0 }) {
    if (!feed || !records) return { inlineRuns: new Map(), feedRuns: [] };
    const { inlineSubagentRuns, feedRuns } = partitionMixedTimelineRuns({
        feed,
        records,
        isPortal,
        isBarrier: isSplitBarrier,
        seqOf,
    });
    return {
        inlineRuns: inlineSubagentRuns,
        feedRuns: feedRuns
            .filter((run) => run.kind === 'subagent')
            .map(({ parentId, children, beforeBarrier }) => ({ parentId, children, beforeBarrier })),
    };
}

const ANCHOR_KEYS = ['ts', 'tsTail', 'historySource', 'historyOffset', 'historyLater'];

function syncRunAnchor(runEl, firstChildRoot) {
    let changed = false;
    for (const key of ANCHOR_KEYS) {
        const value = firstChildRoot?.dataset?.[key];
        if (value === undefined) {
            if (Object.hasOwn(runEl.dataset, key)) { delete runEl.dataset[key]; changed = true; }
        } else if (runEl.dataset[key] !== value) {
            runEl.dataset[key] = value;
            changed = true;
        }
    }
    return changed;
}

function movePreservingSelection(parentEl, node, beforeEl) {
    if (node.parentNode === parentEl && node.nextElementSibling === beforeEl) return false;
    const doc = parentEl.ownerDocument;
    const saved = node.isConnected && doc ? keepSelection(doc) : null;
    parentEl.insertBefore(node, beforeEl || null);
    if (saved) restoreSelection(doc, node, saved);
    return true;
}

function phaseLabel(child) {
    // Use the member's actual painted word, not the scheduler state of its parent or its external run.
    return !child.phaseEl?.hidden && child.phaseEl?.textContent?.trim() || tr('task.chip.activity_unconfirmed', 'Activity unconfirmed');
}

/** Resolve the single confirmed live work explicitly addressed to this room and episode task. */
export function roomEpisodeWork(workState, chatId, taskId) {
    const room = String(chatId);
    const id = String(taskId || '');
    if (!id || !Array.isArray(workState?.works)) return null;
    for (const work of workState.works) {
        if (!work || work.confirmed === false || !work.episode?.live) continue;
        if (String(work.room ?? 0) !== room) continue;
        if (String(work.episode.task_id || '') !== id) continue;
        return work;
    }
    return null;
}

/**
 * Pick the newest vouched live root's public authored progress note in THIS room for `.chat-scroll-step`.
 * Uses explicitly room-and-task-addressed `works[].focus` (`update_focus`) alongside the existing confirmed
 * `activeDirectActivities` narration headline fallback, ordered by exact event timestamp.
 */
export function selectScrollStep({
    works = [],
    activeDirectActivities,
    liveCardRecords,
    chatId,
    isForegroundLiveCard,
    isPortal,
}) {
    const room = String(chatId);
    const liveRoots = new Set();
    const candidates = new Map();
    const consider = (taskId, { text, time, at = '', name = '', priority = 0 }) => {
        const clean = String(text || '').trim();
        if (!taskId || !clean) return;
        const prev = candidates.get(taskId);
        const nextDated = Number.isFinite(time);
        const prevDated = prev ? Number.isFinite(prev.time) : false;
        const wins = !prev
            || (nextDated && !prevDated)
            || (nextDated && prevDated && (time > prev.time || (time === prev.time && priority >= prev.priority)))
            || (!nextDated && !prevDated && priority >= prev.priority);
        if (wins) candidates.set(taskId, { taskId, text: clean, time, at, name: name || prev?.name || '', priority });
        else if (name && !prev.name) prev.name = name;
    };

    for (const work of works || []) {
        if (!work || work.confirmed === false || !work.episode?.live || work.live === false) continue;
        if (String(work.room ?? 0) !== room) continue;
        const taskId = String(work.episode.task_id || '').trim();
        if (!taskId) continue;
        const record = liveCardRecords?.get?.(taskId);
        if (record && (record.isSubagent || isPortal?.(record) || record.finished)) continue;
        liveRoots.add(taskId);
        const focusText = String(work.focus?.text || '').trim();
        if (focusText) {
            const at = String(work.focus?.at || '').trim();
            consider(taskId, {
                text: focusText,
                time: isoMicros(at),
                at,
                name: String(work.name || record?.suggestedName || '').trim(),
                priority: 2,
            });
        }
    }

    for (const [id, activity] of activeDirectActivities || []) {
        if (!activity || activity._activityUnconfirmed) continue;
        const taskId = String(id || '').trim();
        const record = liveCardRecords?.get?.(taskId);
        if (!record || !isForegroundLiveCard?.(record) || record.isSubagent || isPortal?.(record)) continue;
        liveRoots.add(taskId);
        const source = record.lastHumanHeadlineSource;
        const preview = String(source?.preview || '').trim();
        if (!preview) continue;
        consider(taskId, {
            text: preview,
            time: source.time,
            at: source.at || '',
            name: String(record.suggestedName || '').trim(),
            priority: 1,
        });
    }

    let best = null;
    for (const candidate of candidates.values()) {
        if (!best) { best = candidate; continue; }
        const candDated = Number.isFinite(candidate.time);
        const bestDated = Number.isFinite(best.time);
        if ((candDated && !bestDated)
            || (candDated && bestDated && (candidate.time > best.time
                || (candidate.time === best.time && candidate.priority > best.priority)))
            || (!candDated && !bestDated && candidate.priority > best.priority)) {
            best = candidate;
        }
    }
    if (!best) return { note: '', taskId: '', at: '' };
    const title = liveRoots.size > 1 ? (best.name || best.taskId) : '';
    return { note: (title ? `${title}: ` : '') + best.text, taskId: best.taskId, at: best.at };
}

export function createSubagentsGroupController({
    records,
    feed = null,
    isNestedExpandedByDefault,
    withStableViewport,
    onChildReveal,
    chatId = 1,
    getWorkState = () => null,
    isPortal = () => false,
    ensureInlineContainer = () => null,
    updateCount = () => {},
    seqOf = () => 0,
    hasKnownChildren = null,
    hasChildrenForParent = null,
    isExplicitlyExpanded = () => false,
    onFeedNeighborsChanged = () => {},
}) {
    const groupStates = new WeakMap();
    const activeFeedRuns = new Set();
    const feedRunsByParent = new Map();
    const activeInlineParents = new Set();
    let latestTimedChildRoot = null;
    let hasTimedDirectChildren = false;
    const workLog = createWorkLogController({
        feed,
        records,
        chatId,
        withStableViewport,
        isPortal,
    });
    const stateOf = (group) => {
        let state = groupStates.get(group);
        if (!state) { state = { toggleEl: null, lastAvatarStack: '', groupChoice: undefined }; groupStates.set(group, state); }
        return state;
    };
    const isFeedRun = (group) => Boolean(group?.classList?.contains('chat-subagents-run'));
    const readChoice = (group, parent) => (isFeedRun(group) ? stateOf(group).groupChoice : parent?.groupChoice);
    const writeChoice = (group, parent, value) => {
        if (isFeedRun(group)) stateOf(group).groupChoice = value;
        else if (parent) parent.groupChoice = value;
    };

    function setExpanded(group, parent, expanded, explicit = true) {
        if (!group) return false;
        const state = stateOf(group);
        if (!state.toggleEl) return false;
        if (explicit) writeChoice(group, parent, expanded);
        const value = expanded ? '1' : '0';
        if (group.dataset.groupExpanded === value) return false;
        group.dataset.groupExpanded = value;
        state.toggleEl.setAttribute('aria-expanded', String(expanded));
        if (expanded) onChildReveal(parent, group);
        return true;
    }

    function ensureButton(group, parent) {
        const state = stateOf(group);
        if (state.toggleEl?.parentNode === group) return state.toggleEl;
        const btn = group.ownerDocument.createElement('button');
        btn.type = 'button'; btn.className = 'chat-subagents-group-btn';
        btn.dataset.subagentsToggle = parent?.groupId || group.dataset.subagentsFor || '';
        btn.innerHTML = `<span class="chat-subagents-avatars" aria-hidden="true"></span><span class="chat-subagents-copy"><strong data-subagents-count></strong><span class="chat-subagents-status-text"></span></span><span class="chat-group-time" hidden></span>${LIVE_CHEVRON}`;
        btn.addEventListener('click', event => {
            event.stopPropagation?.();
            const owner = records.get(group.dataset.subagentsFor) || parent;
            withStableViewport(() => setExpanded(group, owner, group.dataset.groupExpanded !== '1'));
        });
        group.insertBefore(btn, group.firstChild || null);
        state.toggleEl = btn;
        if (parent && !isFeedRun(group)) parent.subagentsToggleEl = btn;
        return btn;
    }

    function syncThinkingPreview(record) {
        const preview = record?.thinkingPreviewEl;
        if (!preview) return false;
        const expanded = record.thinkingEl?.dataset?.thinkingExpanded === '1';
        const latest = String(record.lastPublicFocus?.text || '').trim();
        const activity = String(record.activityEl?.textContent || '').trim();
        const title = String(record.titleEl?.textContent || '').trim();
        // A saved note has no visible phase label; its preview is the disclosure's caption.
        const redundant = !record.thinkingLabelEl.hidden && (latest === activity || latest === title);
        const text = expanded || redundant ? '' : latest;
        const changed = preview.textContent !== text || preview.hidden !== !text;
        if (preview.textContent !== text) preview.textContent = text;
        if (preview.hidden !== !text) preview.hidden = !text;
        return changed;
    }

    function setThinkingExpanded(record, expanded, explicit = true) {
        const wrap = record?.thinkingEl;
        const btn = record?.thinkingToggleEl;
        const body = record?.thinkingBodyEl;
        if (!wrap || !btn || !body) return false;
        if (explicit) record.thinkingChoice = expanded;
        const value = expanded ? '1' : '0';
        if (wrap.dataset.thinkingExpanded === value && body.hidden === !expanded) return false;
        wrap.dataset.thinkingExpanded = value;
        btn.setAttribute('aria-expanded', String(expanded));
        body.hidden = !expanded;
        syncThinkingPreview(record);
        return true;
    }

    function ensureThinkingBlock(record) {
        if (record.thinkingEl?.parentNode === record.root) return record.thinkingEl;
        const doc = record.root.ownerDocument;
        const bodyId = `chat-live-thinking-${chatId}-${encodeURIComponent(record.groupId)}`;
        const wrap = doc.createElement('div');
        wrap.className = 'chat-live-thinking';
        wrap.dataset.liveThinking = '';
        wrap.dataset.thinkingExpanded = '0';

        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = 'chat-thinking-btn';
        btn.dataset.thinkingToggle = record.groupId;
        btn.setAttribute('aria-expanded', 'false');
        btn.setAttribute('aria-controls', bodyId);

        const label = doc.createElement('span');
        label.className = 'chat-thinking-label';
        const preview = doc.createElement('span');
        preview.className = 'chat-thinking-preview';
        preview.dataset.i18nAuthored = '';
        preview.hidden = true;
        const time = doc.createElement('span');
        time.className = 'chat-thinking-time';
        time.hidden = true;
        const chevronHost = doc.createElement('span');
        chevronHost.innerHTML = LIVE_CHEVRON;
        const chevron = chevronHost.firstElementChild || chevronHost.children[0];
        btn.appendChild(label);
        btn.appendChild(preview);
        btn.appendChild(time);
        if (chevron) btn.appendChild(chevron);
        btn.addEventListener('click', (event) => {
            event.stopPropagation?.();
            withStableViewport(() => setThinkingExpanded(record, wrap.dataset.thinkingExpanded !== '1', true));
        });

        const body = doc.createElement('div');
        body.className = 'chat-thinking-body';
        body.id = bodyId;
        body.hidden = true;
        const textEl = doc.createElement('p');
        textEl.className = 'chat-thinking-text';
        textEl.dataset.i18nAuthored = '';
        body.appendChild(textEl);

        wrap.appendChild(btn);
        wrap.appendChild(body);
        if (record.footEl?.parentNode === record.root) record.root.insertBefore(wrap, record.footEl);
        else record.root.appendChild(wrap);
        record.thinkingEl = wrap;
        record.thinkingToggleEl = btn;
        record.thinkingLabelEl = label;
        record.thinkingPreviewEl = preview;
        record.thinkingTimeEl = time;
        record.thinkingBodyEl = body;
        record.thinkingTextEl = textEl;
        return wrap;
    }

    // Compact live disclosure over ONLY the explicit authored update_focus (`works[].focus`) of a confirmed
    // live work addressed to this room and episode. A working task may be using a tool,
    // not waiting for a model. Only the host's live thinking call gets the Thinking label.
    function syncThinking(record, workState = getWorkState()) {
        if (!record || record.isSubagent || record.root?.dataset?.portal === '1') {
            if (record?.thinkingEl && !record.thinkingEl.hidden) {
                record.thinkingEl.hidden = true;
                return true;
            }
            return false;
        }
        const work = roomEpisodeWork(workState, chatId, record.groupId);
        const focusText = String(work?.focus?.text || '').trim();
        if (focusText) {
            const at = String(work.focus?.at || '').trim();
            const ts = at ? formatMsgTime(at)?.short || '' : '';
            record.lastPublicFocus = { text: focusText, at, ts };
        }
        const focus = record.lastPublicFocus;
        if (!focus?.text) {
            if (record.thinkingEl && !record.thinkingEl.hidden) {
                record.thinkingEl.hidden = true;
                return true;
            }
            return false;
        }
        const wrap = ensureThinkingBlock(record);
        let changed = false;
        if (wrap.hidden) { wrap.hidden = false; changed = true; }
        const activelyWorking = Boolean(!record.finished && work && work.live !== false && work.activity === 'working');
        const labelText = !activelyWorking ? ''
            : work.call === 'thinking' ? tr('chat.live.thinking', 'Thinking') : tr('chat.live.current_step', 'Current step');
        if (record.thinkingLabelEl.hidden !== !activelyWorking) {
            record.thinkingLabelEl.hidden = !activelyWorking;
            // Even when expanded, the saved disclosure is named by the authored note, not just its time.
            if (activelyWorking) record.thinkingToggleEl.removeAttribute('aria-labelledby');
            else record.thinkingToggleEl.setAttribute('aria-labelledby', record.thinkingBodyEl.id);
            changed = true;
        }
        if (record.thinkingLabelEl.textContent !== labelText) {
            record.thinkingLabelEl.textContent = labelText;
            changed = true;
        }
        if (record.thinkingTimeEl.textContent !== focus.ts) {
            record.thinkingTimeEl.textContent = focus.ts;
            changed = true;
        }
        if (record.thinkingTimeEl.hidden !== !focus.ts) {
            record.thinkingTimeEl.hidden = !focus.ts;
            changed = true;
        }
        if (record.thinkingTextEl.textContent !== focus.text) {
            record.thinkingTextEl.textContent = focus.text;
            changed = true;
        }
        if (syncThinkingPreview(record)) changed = true;
        const expanded = record.thinkingChoice ?? false;
        if (setThinkingExpanded(record, expanded, false)) changed = true;
        return changed;
    }

    function syncContainer(group, parent) {
        if (!group) return false;
        const state = stateOf(group);
        const run = isFeedRun(group);
        const children = directSubagentNodes(group).map(node => records.get(node.dataset.taskId)).filter(Boolean);
        if (!children.length) {
            let cleared = false;
            if (state.toggleEl) { state.toggleEl.remove(); state.toggleEl = null; cleared = true; }
            if (!run && parent?.subagentsToggleEl) { parent.subagentsToggleEl = null; }
            state.lastAvatarStack = '';
            if (!run && parent) {
                parent.lastAvatarStack = '';
                activeInlineParents.delete(parent.groupId);
            }
            if (Object.hasOwn(group.dataset, 'subagentCount')) { delete group.dataset.subagentCount; cleared = true; }
            if (Object.hasOwn(group.dataset, 'groupExpanded')) { delete group.dataset.groupExpanded; cleared = true; }
            return cleared;
        }
        if (!run && parent?.groupId) activeInlineParents.add(parent.groupId);
        const btn = ensureButton(group, parent);
        const counts = new Map();
        for (const child of children) {
            const status = phaseLabel(child);
            counts.set(status, (counts.get(status) || 0) + 1);
            const head = child.summaryButtonEl;
            if (!head) continue;
            let avatarChanged = false;
            if (!child.avatarEl || child.avatarEl.parentNode !== head) {
                child.avatarEl = head.ownerDocument.createElement('span');
                child.avatarEl.className = 'chat-agent-circle chat-row-avatar';
                child.avatarEl.setAttribute('role', 'img');
                head.insertBefore(child.avatarEl, head.firstChild || null);
                avatarChanged = true;
            }
            const driver = String(child.executorChip?.harness || '');
            const label = avatarLabel(child);
            if (child.avatarEl.getAttribute('aria-label') !== label) {
                child.avatarEl.setAttribute('aria-label', label);
            }
            if (driver) child.avatarEl.dataset.i18nAuthored = '';
            else delete child.avatarEl.dataset.i18nAuthored;
            if (child.avatarEl.dataset.driver !== driver) {
                child.avatarEl.innerHTML = avatarImage(child);
                child.avatarEl.dataset.driver = driver;
                avatarChanged = true;
            }
            if (avatarChanged) child.paintMeta?.();
        }
        // Repeated snapshots do not replace the disclosure or any focused controls inside its children.
        const stack = avatarStack(children); const avatars = btn.querySelector('.chat-subagents-avatars');
        if (state.lastAvatarStack !== stack) {
            avatars.innerHTML = stack;
            state.lastAvatarStack = stack;
            if (!run && parent) parent.lastAvatarStack = stack;
        }
        const text = fmt(children.length === 1 ? '{n} subagent' : '{n} subagents', { n: children.length });
        const bits = Array.from(counts, ([word, n]) => `${n} ${word}`).join(' · ');
        const count = btn.querySelector('[data-subagents-count]'), summary = btn.querySelector('.chat-subagents-status-text');
        const clock = btn.querySelector('.chat-group-time');
        const duration = !run && Number.isFinite(parent?.durationSec) ? formatLogDuration(parent.durationSec) : '';
        if (clock.textContent !== duration) clock.textContent = duration;
        if (clock.hidden !== !duration) clock.hidden = !duration;
        const changed = count.textContent !== text || summary.textContent !== bits;
        if (count.textContent !== text) count.textContent = text;
        if (summary.textContent !== bits) summary.textContent = bits;
        if (group.dataset.subagentCount !== String(children.length)) group.dataset.subagentCount = String(children.length);
        let parentFinishedChanged = false;
        if (run) {
            const parentFinished = parent?.finished || parent?.root?.dataset?.finished === '1' ? '1' : '0';
            if (group.dataset.parentFinished !== parentFinished) {
                group.dataset.parentFinished = parentFinished;
                parentFinishedChanged = true;
            }
        }
        return setExpanded(group, parent, readChoice(group, parent) ?? isNestedExpandedByDefault(), false) || changed || parentFinishedChanged;
    }

    function sync(parent) {
        return syncContainer(parent?.subagentsEl, parent);
    }

    function orderChildrenInContainer(container, children) {
        let changed = false;
        const toggle = stateOf(container).toggleEl;
        const startIndex = toggle && toggle.parentNode === container ? 1 : 0;
        for (let i = 0; i < children.length; i += 1) {
            const node = children[i].root;
            const currentAtSlot = container.children[startIndex + i] || null;
            if (node.parentNode !== container || currentAtSlot !== node) {
                if (movePreservingSelection(container, node, currentAtSlot)) changed = true;
            }
        }
        return changed;
    }

    function pruneDetachedRuns() {
        if (!activeFeedRuns.size) return;
        for (const runEl of activeFeedRuns) {
            if (runEl.parentNode === feed) continue;
            activeFeedRuns.delete(runEl);
            const parentId = runEl.dataset?.subagentsFor || '';
            const set = feedRunsByParent.get(parentId);
            if (!set) continue;
            set.delete(runEl);
            if (!set.size) feedRunsByParent.delete(parentId);
            const parent = records.get(parentId);
            if (parent) {
                let count = 0;
                for (const remaining of set) count += directSubagentNodes(remaining).length;
                parent.splitSubagentCount = count;
            }
        }
    }

    function hasSubagents() {
        if (activeFeedRuns.size > 0 || activeInlineParents.size > 0) return true;
        if (typeof hasKnownChildren === 'function') return Boolean(hasKnownChildren());
        for (const record of records.values()) {
            if (record?.isSubagent || record?.subagentsEl) return true;
        }
        return false;
    }

    function parentHasChildren(parentId) {
        if (!parentId) return false;
        if (typeof hasChildrenForParent === 'function') return Boolean(hasChildrenForParent(parentId));
        for (const record of records.values()) {
            if (record?.isSubagent && record.parentGroupId === parentId) return true;
        }
        return false;
    }

    function hasSplitRuns(parentId) {
        if (!parentId) return false;
        pruneDetachedRuns();
        const runs = feedRunsByParent.get(parentId);
        return Boolean((runs && runs.size > 0) || workLog.hasSplitRuns(parentId));
    }

    function isMountedInParentGroup(record, parent) {
        if (!record?.isSubagent || !record.root || !parent?.root?.isConnected) return false;
        const host = record.root.parentNode;
        if (!host || !host.isConnected) return false;
        if (parent.isSubagent || isPortal(parent)) {
            return Boolean(parent.subagentsEl && host === parent.subagentsEl);
        }
        if (parent.subagentsEl && host === parent.subagentsEl) return true;
        return Boolean(activeFeedRuns.has(host) && host.parentNode === feed
            && host.dataset?.subagentsFor === parent.groupId);
    }

    let reconciling = false;

    function reconcile() {
        if (!feed || reconciling) return false;
        pruneDetachedRuns();
        workLog.pruneDetachedRuns();
        const hasSubs = hasSubagents();
        const hasWl = workLog.hasAnyEvidence();
        if (!hasSubs && !hasWl) {
            latestTimedChildRoot = null;
            hasTimedDirectChildren = false;
            return false;
        }
        reconciling = true;
        try {
            let changed = false;
            const {
                inlineSubagentRuns: inlineRuns,
                inlineWorkLogRuns,
                feedRuns,
                latestTimedWorkLog,
                hasTimedWorkLogs,
            } = partitionMixedTimelineRuns({ feed, records, isPortal, isBarrier: isSplitBarrier, seqOf });
            const containersToSync = new Map();
            const touchedParents = new Set();

            let nextLatestTimed = null;
            let nextHasTimed = false;
            const noteTimedChild = (child) => {
                if (!child?.root?.dataset?.ts) return;
                nextHasTimed = true;
                if (!nextLatestTimed || compareLaunchNodes(child.root, nextLatestTimed, seqOf) > 0) {
                    nextLatestTimed = child.root;
                }
            };

            // 1. Place inline subagent runs in their parent's canonical .chat-subagents container in chronological order.
            for (const [parentId, children] of inlineRuns) {
                for (const child of children) noteTimedChild(child);
                const parent = records.get(parentId);
                const container = ensureInlineContainer(parentId);
                if (!parent || !container) continue;
                if (orderChildrenInContainer(container, children)) changed = true;
                containersToSync.set(container, parent);
                activeInlineParents.add(parentId);
                touchedParents.add(parent);
            }

            // 2. Keep nested descendants (subagent parents) and portal children ordered chronologically inside their own container.
            const nestedByParent = new Map();
            if (hasSubs) {
                for (const record of records.values()) {
                    if (!record?.isSubagent || !record.parentGroupId || !record.root) continue;
                    const parent = records.get(record.parentGroupId);
                    if (!parent || (!parent.isSubagent && !isPortal(parent))) continue;
                    const list = nestedByParent.get(record.parentGroupId) || [];
                    list.push(record);
                    nestedByParent.set(record.parentGroupId, list);
                }
            }
            const byLaunch = (a, b) => compareLaunchNodes(a.root, b.root, seqOf);
            for (const [parentId, children] of nestedByParent) {
                const parent = records.get(parentId);
                const container = ensureInlineContainer(parentId);
                if (!parent || !container) continue;
                children.sort(byLaunch);
                if (orderChildrenInContainer(container, children)) changed = true;
                containersToSync.set(container, parent);
                activeInlineParents.add(parentId);
                touchedParents.add(parent);
            }

            // 3. Sync or hide inline work logs across all cards.
            const restoreRevealedCalls = hasWl && workLog.keepRevealedCalls();
            if (hasWl && workLog.syncInlineRuns(inlineWorkLogRuns)) changed = true;

            // 4. Plan feed-level chronological runs for BOTH subagents and work logs, reusing containers in place.
            const existingSubRuns = Array.from(activeFeedRuns);
            const claimedSub = new Set();
            const splitCounts = new Map();
            const workLogRuns = feedRuns.filter((run) => run.kind === 'worklog');
            const wlPlan = workLog.planFeedRuns(workLogRuns);

            const planned = [];
            const plannedSub = [];
            const plannedWl = [];
            for (const run of feedRuns) {
                if (run.kind === 'worklog') {
                    const runEl = wlPlan.assigned.get(run);
                    if (!runEl) continue;
                    const entry = { ...run, runEl };
                    planned.push(entry);
                    plannedWl.push(entry);
                    continue;
                }
                for (const child of run.children) noteTimedChild(child);
                splitCounts.set(run.parentId, (splitCounts.get(run.parentId) || 0) + run.children.length);
                let runEl = null;
                for (const child of run.children) {
                    const host = child.root.parentNode;
                    if (host && activeFeedRuns.has(host)
                            && host.dataset.subagentsFor === run.parentId && !claimedSub.has(host)) {
                        runEl = host;
                        break;
                    }
                }
                if (!runEl) {
                    runEl = feed.ownerDocument.createElement('div');
                    runEl.className = 'chat-subagents chat-subagents-run';
                    runEl.dataset.subagentsFor = run.parentId;
                    runEl.dataset.subagentRun = '1';
                    // Inherit explicit expansion only if a child card inside this newly split run was explicitly opened or focused.
                    const anyOpen = run.children.some((c) => isExplicitlyExpanded(c.groupId)
                        || (feed.ownerDocument?.activeElement && c.root?.contains?.(feed.ownerDocument.activeElement)));
                    if (anyOpen) stateOf(runEl).groupChoice = true;
                }
                claimedSub.add(runEl);
                const entry = { ...run, runEl };
                planned.push(entry);
                plannedSub.push(entry);
            }

            // Position ALL mixed feed runs in one reverse pass per barrier so interleaved subagent + work-log gaps
            // stay in exact chronological order and are 100% idempotent (zero no-op moves).
            const typing = planned.length
                ? (feed.lastElementChild?.classList?.contains('typing-bubble')
                    ? feed.lastElementChild : feed.querySelector('.typing-bubble'))
                : null;
            const typingInFeed = typing?.parentNode === feed ? typing : null;
            const cursorByBarrier = new Map();
            const affectedBubbles = new Set();
            for (let i = planned.length - 1; i >= 0; i -= 1) {
                const entry = planned[i];
                const { beforeBarrier, runEl } = entry;
                const barrierKey = beforeBarrier || typingInFeed || null;
                const beforeNode = cursorByBarrier.has(barrierKey) ? cursorByBarrier.get(barrierKey) : barrierKey;
                if (entry.kind === 'worklog') {
                    if (workLog.syncAnchor(runEl, entry.anchorTime)) changed = true;
                } else if (syncRunAnchor(runEl, entry.children[0]?.root)) {
                    changed = true;
                }
                const willMove = runEl.parentNode !== feed || runEl.nextElementSibling !== beforeNode;
                if (willMove && runEl.parentNode === feed) {
                    const oldBelow = nextVisibleBubble(runEl.nextElementSibling);
                    if (oldBelow) affectedBubbles.add(oldBelow);
                }
                if (movePreservingSelection(feed, runEl, beforeNode)) {
                    changed = true;
                    const newBelow = nextVisibleBubble(runEl.nextElementSibling);
                    if (newBelow) affectedBubbles.add(newBelow);
                }
                cursorByBarrier.set(barrierKey, runEl);
                if (entry.kind === 'worklog') {
                    if (workLog.patchRun(runEl, entry)) changed = true;
                } else {
                    const parent = records.get(entry.parentId);
                    if (orderChildrenInContainer(runEl, entry.children)) changed = true;
                    containersToSync.set(runEl, parent);
                    if (parent) touchedParents.add(parent);
                }
            }

            // 5. Remove unclaimed/stale feed runs of both kinds, sync tracked run counts, and queue emptied inline containers.
            const prevSplitParentIds = new Set(feedRunsByParent.keys());
            for (const stale of existingSubRuns) {
                if (claimedSub.has(stale)) continue;
                const parent = records.get(stale.dataset.subagentsFor);
                if (stale.parentNode === feed) {
                    const oldBelow = nextVisibleBubble(stale.nextElementSibling);
                    if (oldBelow) affectedBubbles.add(oldBelow);
                }
                stale.remove();
                activeFeedRuns.delete(stale);
                changed = true;
                if (parent) touchedParents.add(parent);
            }
            if (workLog.commitFeedRuns({
                plannedEntries: plannedWl,
                existingRuns: wlPlan.existingRuns,
                claimed: wlPlan.claimed,
                affectedBubbles,
                latestTimed: latestTimedWorkLog,
                hasTimed: hasTimedWorkLogs,
            })) changed = true;
            if (affectedBubbles.size) onFeedNeighborsChanged(affectedBubbles);

            feedRunsByParent.clear();
            for (const { parentId, runEl } of plannedSub) {
                activeFeedRuns.add(runEl);
                let set = feedRunsByParent.get(parentId);
                if (!set) { set = new Set(); feedRunsByParent.set(parentId, set); }
                set.add(runEl);
            }
            for (const parentId of new Set([...prevSplitParentIds, ...splitCounts.keys()])) {
                const parent = records.get(parentId);
                const nextCount = splitCounts.get(parentId) || 0;
                if (parent && (parent.splitSubagentCount || 0) !== nextCount) {
                    parent.splitSubagentCount = nextCount;
                    touchedParents.add(parent);
                }
            }
            for (const parentId of Array.from(activeInlineParents)) {
                if (inlineRuns.has(parentId) || nestedByParent.has(parentId)) continue;
                activeInlineParents.delete(parentId);
                const record = records.get(parentId);
                if (record?.subagentsEl) {
                    containersToSync.set(record.subagentsEl, record);
                    touchedParents.add(record);
                }
            }

            latestTimedChildRoot = nextLatestTimed;
            hasTimedDirectChildren = nextHasTimed;

            // 6. Project every affected group header once from its final members, then refresh parent counts.
            for (const [container, parent] of containersToSync) {
                if (syncContainer(container, parent)) changed = true;
            }
            for (const parent of touchedParents) updateCount(parent);
            if (restoreRevealedCalls) restoreRevealedCalls();
            return changed;
        } finally {
            reconciling = false;
        }
    }

    function hasChronologicalRuns() {
        return hasSubagents() || workLog.hasTimedWorkLogs();
    }

    function onBarrierInserted(node, { wasMounted = false, moved = false } = {}) {
        if (!feed || !node || !hasChronologicalRuns()) return false;
        if (!isSplitBarrier(node)) return false;
        if (wasMounted && !moved) return false;
        if (!wasMounted) {
            const taskId = node.classList?.contains('chat-live-card') ? node.dataset?.taskId : '';
            const isParentWithRuns = Boolean(taskId && (parentHasChildren(taskId) || records.get(taskId)?.toolFold));
            const next = node.nextElementSibling;
            const atTail = !next || next.classList?.contains('typing-bubble');
            if (!isParentWithRuns && atTail) {
                const affectsChildren = hasTimedDirectChildren
                    && (!latestTimedChildRoot || compareLaunchNodes(node, latestTimedChildRoot, seqOf) <= 0);
                const affectsWorkLogs = workLog.isBeforeLatest(node);
                if (!affectsChildren && !affectsWorkLogs) return false;
            }
        }
        return reconcile();
    }

    function onBarrierRemoved(node) {
        if (!feed || !node || !hasChronologicalRuns()) return false;
        if (!isSplitBarrier(node)) return false;
        return reconcile();
    }

    function expand(target, includeSelf = false) {
        if (!target) return;
        if (target.classList?.contains('chat-subagents')) {
            setExpanded(target, records.get(target.dataset?.subagentsFor), true);
            return;
        }
        const seen = new Set();
        let current = target;
        while (current && !seen.has(current)) {
            seen.add(current);
            const host = current.root?.parentElement;
            if (host?.classList?.contains('chat-subagents')) {
                setExpanded(host, records.get(host.dataset?.subagentsFor || current.parentGroupId), true);
            }
            if (current === target && includeSelf && current.subagentsEl) {
                setExpanded(current.subagentsEl, current, true);
            }
            current = records.get(current.parentGroupId);
        }
    }

    function hasMountedChildren(parentId) {
        if (!parentId) return false;
        const parent = records.get(parentId);
        if (parent?.subagentsEl?.querySelector('.chat-live-card')) return true;
        pruneDetachedRuns();
        const runs = feedRunsByParent.get(parentId);
        if (!runs?.size) return false;
        for (const runEl of runs) {
            if (runEl.querySelector('.chat-live-card')) return true;
        }
        return false;
    }

    function hasPendingRunBetween(existing, next) {
        return hasPendingTimelineRunBetween({
            existing,
            next,
            records,
            hasSubagents: hasSubagents(),
            isPortal,
            seqOf,
        });
    }

    function syncWorkLog(record) {
        if (!record) return false;
        if (!record.toolFold || isPortal(record)) {
            const hid = workLog.hideInline(record);
            if (workLog.hasSplitRuns(record.groupId)) return reconcile() || hid;
            return hid;
        }
        if (record.isSubagent || !feed) {
            return workLog.syncInlineOnly(record);
        }
        return reconcile();
    }

    function removeWorkLogs(taskId) {
        const hadSplit = workLog.hasSplitRuns(taskId);
        const removed = workLog.removeForTask(taskId);
        if (hadSplit && hasSubagents()) return reconcile() || removed;
        return removed;
    }

    return {
        expand,
        reconcile,
        hasSubagents,
        hasChronologicalRuns,
        hasSplitRuns,
        hasMountedChildren,
        hasPendingRunBetween,
        isMountedInParentGroup,
        isBarrier: isSplitBarrier,
        onBarrierInserted,
        onBarrierRemoved,
        sync,
        syncThinking,
        syncWorkLog,
        removeWorkLogs,
        syncSub(record) {
            let changed = false;
            if (record?.subagentsEl && sync(record)) changed = true;
            if (record && !record.isSubagent) {
                if (syncThinking(record)) changed = true;
                const runs = feedRunsByParent.get(record.groupId);
                if (runs?.size) {
                    const parentFinished = record.finished || record.root?.dataset?.finished === '1' ? '1' : '0';
                    for (const runEl of runs) {
                        if (runEl.parentNode === feed && runEl.dataset.parentFinished !== parentFinished) {
                            runEl.dataset.parentFinished = parentFinished;
                            changed = true;
                        }
                    }
                }
            }
            if (record && syncWorkLog(record)) changed = true;
            if (record?.isSubagent) {
                const host = record.root?.parentElement;
                const parent = records.get(record.parentGroupId);
                if (host?.classList?.contains('chat-subagents')) {
                    if (syncContainer(host, parent)) changed = true;
                } else if (parent?.subagentsEl && sync(parent)) {
                    changed = true;
                }
            }
            return changed;
        },
        syncAll() {
            let changed = false;
            const ws = getWorkState();
            for (const r of records.values()) {
                if (r.subagentsEl && sync(r)) changed = true;
                if (!r.isSubagent && syncThinking(r, ws)) changed = true;
            }
            pruneDetachedRuns();
            for (const runEl of activeFeedRuns) {
                if (syncContainer(runEl, records.get(runEl.dataset.subagentsFor))) changed = true;
            }
            if (workLog.hasAnyEvidence() && reconcile()) changed = true;
            return changed;
        },
    };
}
