// Compact borderless T3-style work-log disclosures over canonical card tool evidence (`record.toolFold`).
// Reuses the shared chronological barrier seam (`chat_live_timeline.js`): consecutive relevant tool calls
// group by observed tool counts, split across intervening visible speech/feed barriers, and expand in place
// into indented scrollable per-invocation rows. Never invents labels, timestamps, or outcomes; never exposes
// raw provider reasoning, raw inputs, secrets, or raw tool outputs.
import { LIVE_CHEVRON, toolEvidenceView } from './chat_activity.js';
import {
    compareTimeOnly,
    hasRecordWorkLogEvidence,
    relevantWorkLogInvocations,
} from './chat_timeline_partition.js';
import { keepSelection, restoreSelection } from './chat_render_batch.js';
import { WORKLOG_ICONS } from './page_icons.js';
import { bindScrollFade, replaceScrollFade } from './scroll_fade.js';
import { tr } from './i18n.js';
import { formatWorkLogSummary, invocationDetailView, invocationStatusView, rowTimeLabel, safeDisplayTarget, workLogGapMessage, workLogGlyphKind, workLogToolLabel } from './chat_work_log_view.js';
export { formatWorkLogSummary, invocationDetailView, invocationStatusView, safeDisplayTarget, workLogGapMessage, workLogGlyphKind } from './chat_work_log_view.js';
export { relevantWorkLogInvocations };

function movePreservingSelection(parentEl, node, beforeEl) {
    if (node.parentNode === parentEl && node.nextElementSibling === beforeEl) return false;
    const doc = parentEl.ownerDocument;
    const saved = node.isConnected && doc ? keepSelection(doc) : null;
    parentEl.insertBefore(node, beforeEl || null);
    if (saved) restoreSelection(doc, node, saved);
    return true;
}

function nextVisibleBubble(start) {
    let cur = start;
    while (cur && (cur.hidden || !cur.classList?.contains('chat-bubble'))) cur = cur.nextElementSibling;
    return cur || null;
}

export function createWorkLogController({
    feed = null,
    records,
    chatId = 1,
    withStableViewport,
    isPortal = () => false,
}) {
    const activeFeedRuns = new Set();
    const feedRunsByTask = new Map();
    const expandedByTask = new Map();
    const runStates = new WeakMap();
    let listIdSeq = 0;
    let detailIdSeq = 0;
    let latestTimedWorkLog = null;
    let hasTimedWorkLogs = false;

    function isCallExpanded(taskId, callKey) {
        return Boolean(expandedByTask.get(taskId)?.has(callKey));
    }

    // Keep an explicitly opened, visible call visible if a late barrier moves it.
    // A group the reader closed must stay closed; remember visibility before partitioning.
    function keepRevealedCalls() {
        if (!expandedByTask.size) return null;
        const wraps = id => [records.get(id)?.worklogEl, ...(feedRunsByTask.get(id) || [])];
        const selected = [];
        for (const [id, keys] of expandedByTask) {
            for (const wrap of wraps(id)) {
                const st = runStates.get(wrap);
                if (!st?.choice || wrap.hidden) continue;
                for (const key of keys) {
                    const row = st.rows.get(key);
                    if (row && !row.detailEl.hidden) selected.push([id, key, row.headEl === feed.ownerDocument.activeElement]);
                }
            }
        }
        return () => {
            for (const [id, key, focused] of selected) {
                for (const wrap of wraps(id)) {
                    if (!wrap || wrap.hidden) continue;
                    const row = runStates.get(wrap)?.rows.get(key);
                    if (!row?.expandable) continue;
                    setExpanded(wrap, true);
                    if (focused && row.headEl !== feed.ownerDocument.activeElement) row.headEl.focus({ preventScroll: true });
                    break;
                }
            }
        };
    }

    function setCallExpanded(taskId, callKey, expanded) {
        let set = expandedByTask.get(taskId);
        if (expanded) {
            if (!set) { set = new Set(); expandedByTask.set(taskId, set); }
            set.add(callKey);
        } else if (set) {
            set.delete(callKey);
            if (!set.size) expandedByTask.delete(taskId);
        }
    }

    function stateOf(wrap) {
        let st = runStates.get(wrap);
        if (!st) {
            st = {
                btnEl: null,
                glyphEl: null,
                countsEl: null,
                statusEl: null,
                timeEl: null,
                listEl: null,
                gapEl: null,
                rows: new Map(),
                choice: false,
                glyphKind: '',
                listDispose: null,
            };
            runStates.set(wrap, st);
        }
        return st;
    }

    function setExpanded(wrap, expanded) {
        const st = stateOf(wrap);
        if (!st.btnEl || !st.listEl) return false;
        st.choice = Boolean(expanded);
        const value = expanded ? '1' : '0';
        if (wrap.dataset.worklogExpanded === value && st.listEl.hidden === !expanded) return false;
        wrap.dataset.worklogExpanded = value;
        st.btnEl.setAttribute('aria-expanded', String(Boolean(expanded)));
        st.listEl.hidden = !expanded;
        return true;
    }

    function initWrapDom(wrap, taskId) {
        const st = stateOf(wrap);
        if (st.btnEl?.parentNode === wrap) return st;
        const doc = wrap.ownerDocument;
        const listId = `chat-worklog-list-${chatId}-${++listIdSeq}`;
        wrap.dataset.liveWorklog = '';
        wrap.dataset.worklogFor = taskId;
        wrap.dataset.worklogExpanded = st.choice ? '1' : '0';

        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = 'chat-worklog-btn';
        btn.dataset.worklogToggle = taskId;
        btn.setAttribute('aria-expanded', String(Boolean(st.choice)));
        btn.setAttribute('aria-controls', listId);

        const glyph = doc.createElement('span');
        glyph.className = 'chat-worklog-glyph';
        glyph.setAttribute('aria-hidden', 'true');

        const counts = doc.createElement('span');
        counts.className = 'chat-worklog-counts';

        const status = doc.createElement('span');
        status.className = 'chat-worklog-meta';
        status.hidden = true;

        const time = doc.createElement('span');
        time.className = 'chat-worklog-header-time';
        time.hidden = true;

        const chevronHost = doc.createElement('span');
        chevronHost.innerHTML = LIVE_CHEVRON;
        const chevron = chevronHost.firstElementChild || chevronHost.children[0];

        btn.appendChild(glyph);
        btn.appendChild(counts);
        btn.appendChild(status);
        btn.appendChild(time);
        if (chevron) btn.appendChild(chevron);

        btn.addEventListener('click', (event) => {
            event.stopPropagation?.();
            withStableViewport(() => setExpanded(wrap, wrap.dataset.worklogExpanded !== '1'));
        });

        const list = doc.createElement('div');
        list.className = 'chat-worklog-list scroll-fade-y';
        list.id = listId;
        list.hidden = !st.choice;

        const gap = doc.createElement('div');
        gap.className = 'chat-worklog-gap';
        gap.hidden = true;
        list.appendChild(gap);

        wrap.appendChild(btn);
        wrap.appendChild(list);

        st.btnEl = btn;
        st.glyphEl = glyph;
        st.countsEl = counts;
        st.statusEl = status;
        st.timeEl = time;
        st.listEl = list;
        st.gapEl = gap;
        st.listDispose = bindScrollFade(list, { region: tr('worklog.region', 'Tool work log') });
        return st;
    }

    function ensureInlineWrap(record) {
        const host = record.episodeDisclosure?.isConnected ? record.episodeDisclosure : record.root;
        if (record.worklogEl?.parentNode === host) return record.worklogEl;
        if (record.worklogEl) { host.appendChild(record.worklogEl); return record.worklogEl; }
        const doc = record.root.ownerDocument;
        const wrap = doc.createElement('div');
        wrap.className = 'chat-worklog';
        initWrapDom(wrap, record.groupId);
        // Place cleanly before footEl (right after summary/thinking) without moving Details or subagents.
        if (record.footEl?.parentNode === host) host.insertBefore(wrap, record.footEl);
        else host.appendChild(wrap);
        record.worklogEl = wrap;
        return wrap;
    }

    function setRowExpanded(entry, taskId, callKey, expanded) {
        if (!entry?.expandable) return false;
        const next = Boolean(expanded);
        setCallExpanded(taskId, callKey, next);
        const value = next ? '1' : '0';
        if (entry.row.dataset.rowExpanded === value && entry.detailEl.hidden === !next) return false;
        entry.row.dataset.rowExpanded = value;
        entry.headEl.setAttribute('aria-expanded', String(next));
        entry.detailEl.hidden = !next;
        // Reveal the chosen result in the bounded list, never via scrollIntoView:
        // that would also scroll the conversation the person is reading.
        const list = entry.row.parentElement;
        if (next && list?.clientHeight && list.scrollHeight > list.clientHeight) {
            const box = list.getBoundingClientRect();
            const rowBox = entry.row.getBoundingClientRect();
            const edge = 16; // clear the scroll fade
            const shift = Math.min(rowBox.bottom - box.bottom + edge, rowBox.top - box.top - edge);
            if (shift > 0) list.scrollTop += shift;
        }
        return true;
    }

    function mountRowHead(doc, entry, taskId, callKey, expandable) {
        const nextHead = doc.createElement(expandable ? 'button' : 'div');
        if (expandable) {
            nextHead.type = 'button';
            nextHead.className = 'chat-worklog-row-btn';
            nextHead.dataset.worklogRowToggle = callKey;
            nextHead.setAttribute('aria-controls', entry.detailEl.id);
            const open = isCallExpanded(taskId, callKey);
            nextHead.setAttribute('aria-expanded', String(open));
            nextHead.addEventListener('click', (event) => {
                event.stopPropagation?.();
                withStableViewport(() => setRowExpanded(entry, taskId, callKey, entry.row.dataset.rowExpanded !== '1'));
            });
        } else {
            nextHead.className = 'chat-worklog-row-head';
        }
        nextHead.appendChild(entry.glyph);
        nextHead.appendChild(entry.main);
        nextHead.appendChild(entry.timeEl);
        nextHead.appendChild(entry.statusEl);
        if (expandable) nextHead.appendChild(entry.chevronEl);
        if (entry.headEl?.parentNode === entry.row) {
            entry.row.replaceChild(nextHead, entry.headEl);
        } else {
            entry.row.insertBefore(nextHead, entry.detailEl);
        }
        entry.headEl = nextHead;
        entry.expandable = expandable;
        entry.row.dataset.rowExpandable = expandable ? '1' : '0';
    }

    function createRowNode(doc, call, taskId, expandable) {
        const row = doc.createElement('div');
        row.className = 'chat-worklog-row';
        row.dataset.worklogKey = call.key;
        row.dataset.rowExpandable = expandable ? '1' : '0';
        row.dataset.rowExpanded = '0';

        const glyph = doc.createElement('span');
        glyph.className = 'chat-worklog-row-glyph';
        glyph.setAttribute('aria-hidden', 'true');

        const main = doc.createElement('span');
        main.className = 'chat-worklog-main';

        const toolEl = doc.createElement('span');
        toolEl.className = 'chat-worklog-tool';
        toolEl.dataset.i18nAuthored = '';

        const targetEl = doc.createElement('span');
        targetEl.className = 'chat-worklog-target';
        targetEl.dataset.i18nAuthored = '';

        main.appendChild(toolEl);
        main.appendChild(targetEl);

        const timeEl = doc.createElement('span');
        timeEl.className = 'chat-worklog-time';

        const statusEl = doc.createElement('span');
        statusEl.className = 'chat-worklog-status';

        const chevronEl = doc.createElement('span');
        chevronEl.className = 'chat-worklog-row-chevron';
        chevronEl.setAttribute('aria-hidden', 'true');
        chevronEl.innerHTML = WORKLOG_ICONS.chevronRight;

        const detailEl = doc.createElement('div');
        detailEl.className = 'chat-worklog-detail';
        detailEl.id = `chat-worklog-detail-${chatId}-${++detailIdSeq}`;
        detailEl.hidden = true;

        const detailPathEl = doc.createElement('div');
        detailPathEl.className = 'chat-worklog-detail-path';
        detailPathEl.dataset.i18nAuthored = '';
        detailPathEl.hidden = true;

        const detailNoteEl = doc.createElement('div');
        detailNoteEl.className = 'chat-worklog-detail-note';
        detailNoteEl.hidden = true;

        const detailMetaEl = doc.createElement('div');
        detailMetaEl.className = 'chat-worklog-detail-meta';
        detailMetaEl.hidden = true;

        const detailToolEl = doc.createElement('span');
        detailToolEl.className = 'chat-worklog-detail-tool';
        detailToolEl.dataset.i18nAuthored = '';
        detailToolEl.hidden = true;

        const detailSepEl = doc.createElement('span');
        detailSepEl.className = 'chat-worklog-detail-sep';
        detailSepEl.setAttribute('aria-hidden', 'true');
        detailSepEl.textContent = ' · ';
        detailSepEl.hidden = true;

        const detailFactsEl = doc.createElement('span');
        detailFactsEl.className = 'chat-worklog-detail-facts';
        detailFactsEl.hidden = true;

        detailMetaEl.appendChild(detailToolEl);
        detailMetaEl.appendChild(detailSepEl);
        detailMetaEl.appendChild(detailFactsEl);

        detailEl.appendChild(detailPathEl);
        detailEl.appendChild(detailNoteEl);
        detailEl.appendChild(detailMetaEl);

        row.appendChild(detailEl);

        const entry = {
            row,
            headEl: null,
            glyph,
            main,
            toolEl,
            targetEl,
            timeEl,
            statusEl,
            chevronEl,
            detailEl,
            detailPathEl,
            detailNoteEl,
            detailMetaEl,
            detailToolEl,
            detailSepEl,
            detailFactsEl,
            expandable: null,
            glyphKind: '',
        };
        mountRowHead(doc, entry, taskId, call.key, expandable);
        return entry;
    }

    function patchWrap(wrap, record, view, invocations, { includeGap = true } = {}) {
        const st = initWrapDom(wrap, record.groupId);
        let changed = false;
        if (wrap.hidden) { wrap.hidden = false; changed = true; }

        const summary = formatWorkLogSummary(invocations, view, { includeGap });
        if (st.glyphKind !== summary.primaryGlyph) {
            st.glyphKind = summary.primaryGlyph;
            st.glyphEl.dataset.glyphKind = summary.primaryGlyph;
            st.glyphEl.innerHTML = WORKLOG_ICONS[summary.primaryGlyph] || WORKLOG_ICONS.tool;
            changed = true;
        }
        if (wrap.dataset.tone !== summary.tone) {
            wrap.dataset.tone = summary.tone;
            changed = true;
        }
        if (st.countsEl.textContent !== summary.countsText) {
            st.countsEl.textContent = summary.countsText;
            changed = true;
        }
        if (st.statusEl.textContent !== summary.statusText) {
            st.statusEl.textContent = summary.statusText;
            changed = true;
        }
        if (st.statusEl.hidden !== !summary.statusText) {
            st.statusEl.hidden = !summary.statusText;
            changed = true;
        }
        if (st.timeEl.textContent !== summary.firstTime) {
            st.timeEl.textContent = summary.firstTime;
            changed = true;
        }
        if (st.timeEl.hidden !== !summary.firstTime) {
            st.timeEl.hidden = !summary.firstTime;
            changed = true;
        }

        // Reconcile per-invocation rows in place, keyed by call.key.
        const doc = wrap.ownerDocument;
        const keepKeys = new Set();
        const orderedEntries = [];
        for (const call of invocations) {
            keepKeys.add(call.key);
            const detail = invocationDetailView(call, view);
            let entry = st.rows.get(call.key);
            if (!entry) {
                entry = createRowNode(doc, call, record.groupId, detail.expandable);
                st.rows.set(call.key, entry);
                changed = true;
            } else if (entry.expandable !== detail.expandable) {
                mountRowHead(doc, entry, record.groupId, call.key, detail.expandable);
                changed = true;
            }
            const glyphKind = workLogGlyphKind(call.tool);
            if (entry.glyphKind !== glyphKind) {
                entry.glyphKind = glyphKind;
                entry.glyph.dataset.glyphKind = glyphKind;
                entry.glyph.innerHTML = WORKLOG_ICONS[glyphKind] || WORKLOG_ICONS.tool;
                changed = true;
            }
            const note = call.tool === 'update_focus' && call.status === 'ok' && call.publishedFocus;
            const targetText = note || safeDisplayTarget(call.tool, call.target || '');
            const toolText = note ? '' : workLogToolLabel(call.tool);
            entry.toolEl.hidden = !toolText;
            if (entry.toolEl.textContent !== toolText) {
                entry.toolEl.textContent = toolText;
                changed = true;
            }
            if (entry.targetEl.textContent !== targetText) {
                entry.targetEl.textContent = targetText;
                changed = true;
            }
            if (entry.targetEl.hidden !== !targetText) {
                entry.targetEl.hidden = !targetText;
                changed = true;
            }
            const timeText = rowTimeLabel(call);
            if (entry.timeEl.textContent !== timeText) {
                entry.timeEl.textContent = timeText;
                changed = true;
            }
            if (entry.timeEl.hidden !== !timeText) {
                entry.timeEl.hidden = !timeText;
                changed = true;
            }
            const stView = invocationStatusView(call);
            const quietSuccess = String(stView.kind === 'ok' && !call.waitEnded);
            if (entry.row.dataset.quietSuccess !== quietSuccess) entry.row.dataset.quietSuccess = quietSuccess;
            if (entry.statusEl.textContent !== stView.label) {
                entry.statusEl.textContent = stView.label;
                changed = true;
            }
            if (entry.statusEl.dataset.tone !== stView.tone) {
                entry.statusEl.dataset.tone = stView.tone;
                changed = true;
            }
            if (entry.row.dataset.status !== stView.kind) {
                entry.row.dataset.status = stView.kind;
                changed = true;
            }

            // Patch subordinate inline call-specific detail in place (never raw args/output/reasoning).
            if (entry.detailPathEl.textContent !== detail.path) {
                entry.detailPathEl.textContent = detail.path;
                changed = true;
            }
            if (entry.detailPathEl.hidden !== !detail.path) {
                entry.detailPathEl.hidden = !detail.path;
                changed = true;
            }
            if (entry.detailNoteEl.textContent !== detail.note) {
                entry.detailNoteEl.textContent = detail.note;
                changed = true;
            }
            if (entry.detailNoteEl.hidden !== !detail.note) {
                entry.detailNoteEl.hidden = !detail.note;
                changed = true;
            }
            if (detail.noteAuthored) {
                if (!Object.hasOwn(entry.detailNoteEl.dataset, 'i18nAuthored')) {
                    entry.detailNoteEl.dataset.i18nAuthored = '';
                    changed = true;
                }
            } else if (Object.hasOwn(entry.detailNoteEl.dataset, 'i18nAuthored')) {
                delete entry.detailNoteEl.dataset.i18nAuthored;
                changed = true;
            }
            if (detail.noteTone) {
                if (entry.detailNoteEl.dataset.tone !== detail.noteTone) {
                    entry.detailNoteEl.dataset.tone = detail.noteTone;
                    changed = true;
                }
            } else if (Object.hasOwn(entry.detailNoteEl.dataset, 'tone')) {
                delete entry.detailNoteEl.dataset.tone;
                changed = true;
            }
            if (entry.detailToolEl.textContent !== detail.toolLabel) {
                entry.detailToolEl.textContent = detail.toolLabel;
                changed = true;
            }
            if (entry.detailToolEl.hidden !== !detail.toolLabel) {
                entry.detailToolEl.hidden = !detail.toolLabel;
                changed = true;
            }
            const showSep = Boolean(detail.toolLabel && detail.factsText);
            if (entry.detailSepEl.hidden !== !showSep) {
                entry.detailSepEl.hidden = !showSep;
                changed = true;
            }
            if (entry.detailFactsEl.textContent !== detail.factsText) {
                entry.detailFactsEl.textContent = detail.factsText;
                changed = true;
            }
            if (entry.detailFactsEl.hidden !== !detail.factsText) {
                entry.detailFactsEl.hidden = !detail.factsText;
                changed = true;
            }
            const hasMeta = Boolean(detail.toolLabel || detail.factsText);
            if (entry.detailMetaEl.hidden !== !hasMeta) {
                entry.detailMetaEl.hidden = !hasMeta;
                changed = true;
            }

            const wantOpen = detail.expandable && isCallExpanded(record.groupId, call.key);
            const openVal = wantOpen ? '1' : '0';
            if (entry.row.dataset.rowExpanded !== openVal) {
                entry.row.dataset.rowExpanded = openVal;
                changed = true;
            }
            if (entry.detailEl.hidden !== !wantOpen) {
                entry.detailEl.hidden = !wantOpen;
                changed = true;
            }
            if (detail.expandable && entry.headEl.getAttribute('aria-expanded') !== String(wantOpen)) {
                entry.headEl.setAttribute('aria-expanded', String(wantOpen));
                changed = true;
            }
            orderedEntries.push(entry);
        }

        for (const [key, entry] of [...st.rows.entries()]) {
            if (keepKeys.has(key)) continue;
            entry.row.remove();
            st.rows.delete(key);
            changed = true;
        }

        // Place rows in reverse order before gapEl so unchanged rows perform zero DOM moves.
        let beforeNode = st.gapEl;
        for (let i = orderedEntries.length - 1; i >= 0; i -= 1) {
            const rowNode = orderedEntries[i].row;
            if (movePreservingSelection(st.listEl, rowNode, beforeNode)) changed = true;
            beforeNode = rowNode;
        }

        const gapText = includeGap ? workLogGapMessage(view) : '';
        if (st.gapEl.textContent !== gapText) {
            st.gapEl.textContent = gapText;
            changed = true;
        }
        if (st.gapEl.hidden !== !gapText) {
            st.gapEl.hidden = !gapText;
            changed = true;
        }

        return changed;
    }

    function hideInline(record) {
        if (!record?.worklogEl || record.worklogEl.hidden) return false;
        record.worklogEl.hidden = true;
        return true;
    }

    function disposeWrap(wrap) {
        const st = runStates.get(wrap);
        if (st?.listEl) replaceScrollFade(st.listEl, null);
        if (st) st.listDispose = null;
    }

    function syncAnchorDataset(runEl, anchorTime) {
        let changed = false;
        const tsStr = anchorTime && Number.isFinite(anchorTime.ts) ? String(anchorTime.ts) : undefined;
        const tail = anchorTime?.tsTail || undefined;
        if (tsStr === undefined) {
            if (Object.hasOwn(runEl.dataset, 'ts')) { delete runEl.dataset.ts; changed = true; }
        } else if (runEl.dataset.ts !== tsStr) {
            runEl.dataset.ts = tsStr;
            changed = true;
        }
        if (!tail) {
            if (Object.hasOwn(runEl.dataset, 'tsTail')) { delete runEl.dataset.tsTail; changed = true; }
        } else if (runEl.dataset.tsTail !== tail) {
            runEl.dataset.tsTail = tail;
            changed = true;
        }
        return changed;
    }

    function pruneDetachedRuns() {
        for (const runEl of Array.from(activeFeedRuns)) {
            if (runEl.parentNode !== feed) {
                disposeWrap(runEl);
                activeFeedRuns.delete(runEl);
                const parentId = runEl.dataset?.worklogFor || '';
                const set = feedRunsByTask.get(parentId);
                if (set) {
                    set.delete(runEl);
                    if (!set.size) feedRunsByTask.delete(parentId);
                }
            }
        }
    }

    function hasAnyEvidence() {
        return activeFeedRuns.size > 0 || hasRecordWorkLogEvidence(records, isPortal);
    }

    function syncInlineRuns(inlineRuns) {
        let changed = false;
        for (const record of records.values()) {
            const inline = inlineRuns.get(record.groupId);
            if (!inline) {
                if (hideInline(record)) changed = true;
                continue;
            }
            const wrap = ensureInlineWrap(record);
            if (patchWrap(wrap, record, inline.view, inline.invocations, { includeGap: inline.includeGap })) {
                changed = true;
            }
        }
        return changed;
    }

    function syncInlineOnly(record) {
        if (!record) return false;
        if (!record.toolFold || isPortal(record)) return hideInline(record);
        const view = toolEvidenceView(record.toolFold);
        if (view.receipt || (view.calls === 0 && !view.gap.partial)) return hideInline(record);
        const wrap = ensureInlineWrap(record);
        return patchWrap(wrap, record, view, relevantWorkLogInvocations(view), { includeGap: true });
    }

    function planFeedRuns(workLogFeedRuns) {
        const existingRuns = Array.from(activeFeedRuns);
        const claimed = new Set();
        const assigned = new Map();
        // Pass 1: exact invocation-key overlap preserves DOM identity, focus, and expansion across splits/merges.
        for (const run of workLogFeedRuns) {
            const keys = new Set(run.invocations.map((c) => c.key));
            const match = existingRuns.find((el) => !claimed.has(el)
                && el.dataset.worklogFor === run.parentId
                && [...stateOf(el).rows.keys()].some((k) => keys.has(k)));
            if (match) {
                claimed.add(match);
                assigned.set(run, match);
            }
        }
        // Pass 2: mint fresh containers for newly split runs without stealing surviving runs' state.
        for (const run of workLogFeedRuns) {
            if (assigned.has(run) || !feed) continue;
            const runEl = feed.ownerDocument.createElement('div');
            runEl.className = 'chat-worklog chat-worklog-run';
            runEl.dataset.worklogRun = '1';
            initWrapDom(runEl, run.parentId);
            claimed.add(runEl);
            assigned.set(run, runEl);
        }
        return { assigned, existingRuns, claimed };
    }

    function patchRun(runEl, run) {
        return patchWrap(runEl, run.record, run.view, run.invocations, { includeGap: run.includeGap });
    }

    function commitFeedRuns({ plannedEntries, existingRuns, claimed, affectedBubbles, latestTimed, hasTimed }) {
        let changed = false;
        for (const stale of existingRuns) {
            if (claimed.has(stale)) continue;
            if (stale.parentNode === feed) {
                const oldBelow = nextVisibleBubble(stale.nextElementSibling);
                if (oldBelow && affectedBubbles) affectedBubbles.add(oldBelow);
            }
            disposeWrap(stale);
            stale.remove();
            activeFeedRuns.delete(stale);
            changed = true;
        }
        feedRunsByTask.clear();
        for (const { parentId, runEl } of plannedEntries) {
            activeFeedRuns.add(runEl);
            let set = feedRunsByTask.get(parentId);
            if (!set) { set = new Set(); feedRunsByTask.set(parentId, set); }
            set.add(runEl);
        }
        latestTimedWorkLog = latestTimed;
        hasTimedWorkLogs = Boolean(hasTimed);
        return changed;
    }

    function removeForTask(taskId) {
        let changed = false;
        expandedByTask.delete(taskId);
        const record = records.get(taskId);
        if (record?.worklogEl) {
            disposeWrap(record.worklogEl);
            record.worklogEl.remove();
            record.worklogEl = null;
            changed = true;
        }
        const runs = feedRunsByTask.get(taskId);
        if (runs?.size) {
            for (const runEl of runs) {
                disposeWrap(runEl);
                runEl.remove();
                activeFeedRuns.delete(runEl);
                changed = true;
            }
            feedRunsByTask.delete(taskId);
        }
        return changed;
    }

    return {
        keepRevealedCalls,
        syncInlineOnly,
        syncInlineRuns,
        hideInline,
        pruneDetachedRuns,
        hasAnyEvidence,
        planFeedRuns,
        syncAnchor: syncAnchorDataset,
        patchRun,
        commitFeedRuns,
        removeForTask,
        hasTimedWorkLogs: () => hasTimedWorkLogs || activeFeedRuns.size > 0,
        hasSplitRuns: (taskId) => Boolean(feedRunsByTask.get(taskId)?.size),
        isBeforeLatest: (node) => {
            if (!hasTimedWorkLogs || !latestTimedWorkLog) return false;
            const raw = node?.dataset?.ts;
            if (raw == null || raw === '') return false;
            const ts = Number(raw);
            if (!Number.isFinite(ts)) return false;
            return compareTimeOnly({ ts, tsTail: node.dataset.tsTail || '' }, latestTimedWorkLog) <= 0;
        },
    };
}
