// Chat activity projections and census hydration; work_status.js owns the room's status word.
import { META_PART_SEPARATOR, compactModel, executorIdentityMarkup, executorTitle, harnessPresentation, modelWords, selectionLane } from './harness_presentation.js';
import { cardCoordinatorLine, executorModelFact, modelText, requestedFact } from './executor_card_facts.js';
import { effortChipMarkup, effortFact } from './effort_chip.js';
import { resultFilesItemHtml } from './result_files.js';
import { modelHandoverFact } from './model_handover.js';
import { taskSourceDownloadUrl, taskReviewSourceUrl, readState } from './api_client.js';
import { childLineCause, formatLogDuration, modelExecutionView, serviceOutputLinksHtml, summarizeChatLiveEvent } from './log_events.js';
import { connectionLabel, routeConnectionId } from './connection_labels.js';
import { fitText, fullText } from './text_fit.js';
import { delegatedActivityBodyHtml, delegatedHeadline, delegatedLineView } from './delegated_activity.js';
import { REUSABLE_TASK_IDS } from './task_control_menu.js';
import { mappedRuns, ownLiveDetail, paintLiveDetail, resetChildStart } from './task_phase_chip.js';
import { fmt, tr, tx } from './i18n.js';
import { retriedOnStandardWords, signalStandardRetry, standardRetryStands, takeExecution } from './standard_retry.js';
import { receiptWords } from './processing_choice.js';
import { clearHelperFaceState } from './tool_steps.js';
import { CHILD_REPORT_PARTS, owesFullRead, ownerMessageBubble, shownLine } from './chat_history_replay.js';
import { placeIngressNote } from './chat_attachments.js';
import { hostRowDisplayText, hostSentenceText, hostWords, noticeBody, noticeLine } from './host_notice_text.js';
import { rawTimestampEpoch } from './chat_timeline_order.js';
export { rawTimestampEpoch, stampNodeTimestamp } from './chat_timeline_order.js';
import {
    plainActivityText, accountedUpperBound,
    accountedUpperBoundWithChildren, formatMsgTime, formatUsdKnown,
    escapeHtmlAttr,
    escapeHtmlText as escapeHtml,
    renderMarkdown,
} from './utils.js';
import { formatLimitUsd } from './storage_format.js';
import { captureQuestionTurn } from './confirm_dialog.js';
import { renderSkillIcon } from './page_icons.js';
import { keepSelection, restoreSelection, ownFootEnd, ownLiveActionsEl, paintCardFactMarkup, paintCardFactRows, timelineReplyAttrs } from './chat_render_batch.js';
export { ownLiveActionsEl, resayLiveCard } from './chat_render_batch.js';
import { attemptToolErrors, toolCallWords } from './tool_evidence.js';

// The work card's chevron, the shared control glyph as an element (::after stays the touch hit area): chat.js draws it
// after Details and on Reviews, and a line that unfolds in place wears the same one after the same word.
export const LIVE_CHEVRON = renderSkillIcon('chevron', { size: 14, className: 'chat-live-chevron' });

export function withTaskCostMeta(summary, payload, { replace = false, rawTs = '' } = {}) {
    const projection = taskCostProjection(payload, rawTs);
    // `replace` frames (task_done/task_cost_finalized) never keep the
    // summarizer's own meta strings. Cost renders ONLY from the card's sticky
    // record.costMeta (applyLiveCardState); summarizer-built `cost=` strings
    // are dropped UNCONDITIONALLY — a frame without task-scope accounting
    // evidence must show no money at all, not a bare per-call number.
    const base = replace ? { ...summary, meta: [] } : summary;
    const out = projection ? { ...base, costProjection: projection } : { ...base };
    if (payload?.model_execution && typeof payload.model_execution === 'object') {
        out.modelExecution = payload.model_execution;
    }
    if (Array.isArray(out.meta) && out.meta.length) {
        out.meta = out.meta.filter((entry) => !String(entry || '').startsWith('cost='));
    }
    return out;
}

/** Project card frames and saved full output; lineage and the kept selection stay with the room. */
export function createSubagentCardSummarizer(readLineage, readRequestedExecutor) {
    return (evt, childId, overrides = {}, rawTs = '') => {
        const { parentId = '', role = '', model = '' } = readLineage(childId) || {};
        const summary = summarizeChatLiveEvent({
            ...evt,
            type: 'send_message',
            is_progress: true,
            delegation_role: 'subagent',
            subagent_task_id: childId,
            parent_task_id: parentId,
            subagent_role: role,
            model,
            ...overrides,
        }, readRequestedExecutor(childId));  // its kept selection, for a frame that repeats none
        // The child's effort fact rides every frame that states a level (live, terminal, replay).
        return summary ? withTaskCostMeta({ ...summary, ...(evt.effort_level ? { effort: effortFact(evt) } : {}) }, evt, { rawTs }) : null;
    };
}

// A retained ending names the model only where no live frame did; the repeat is its attempt's own fact either way.
export const applyHistoricalModelExecution = (record, historical) =>
    takeExecution(record, historical?.model_execution, historical?.task_attempt, true);

export function senderLabel(role, isProgress = false, systemType = '', opts = {}) {
    if (role === 'user') {
        if (opts.source === 'telegram') return opts.senderLabel || 'Telegram';
        // The owner's words from another window or device are still the owner's: no session id.
        return opts.senderLabel || 'You';
    }
    if (role === 'system') {
        if (systemType === 'task_summary') return 'Task Summary';
        if (systemType === 'skill_review') return 'Skill Review';
        return 'System';
    }
    if (isProgress) return 'Thought';
    if (systemType === 'peer_letter' && opts.senderLabel) return opts.senderLabel;
    // A self-initiated turn (a consciousness wake-up) signs its final bubble
    // through the same sender line the user bubble uses for its source.
    if (opts.initiator === 'consciousness') return 'Ouroboros · Consciousness';
    return 'Ouroboros';
}

export function isLiveLineExpandable(item) {
    return Boolean(
        (item.fullHeadline && item.fullHeadline !== item.headline)
        || (item.fullBody && item.fullBody !== item.body)
        // P3: even when the preview equals the capped body, a server-truncated line
        // with a fetch ref has MORE to show (the genuinely-full output on demand).
        || (item.fullRef && (item.truncated || item.fetchedFull))
    );
}

// Exact record (#1369) or reviewer report: timeline and card-less System rows share readers; absent selectors offer no link.
export function cardRowEvidenceRef(msg) {
    const source = msg?.late_evidence?.kind === 'merge_review' && msg.late_evidence.review_source;
    if (source?.task_id && source.record_id && source.seat_id && /^[0-9a-f]{64}$/.test(source.sha256 || ''))
        return { href: taskReviewSourceUrl(source.task_id, source.record_id, source.seat_id, source), filename: 'review.txt', label: 'Download the reviewer’s report' };
    const evidence = msg?.late_evidence && typeof msg.late_evidence === 'object'
        ? taskSourceDownloadUrl(String(msg.task_id || '').trim(), msg.late_evidence.source_ref) : '';
    return evidence ? { href: evidence, label: 'Download the review record' } : null;
}

// A restored snapshot keeps its task reader; the download wears chat link ink (md-link), like result-file downloads.
export function evidenceLinkHtml(evidenceRef) {
    const href = typeof evidenceRef?.href === 'string' && evidenceRef.href.startsWith('/api/tasks/') ? evidenceRef.href : '';
    if (!href) return '';
    const english = evidenceRef.label || 'Download the review record';
    return `<p class="chat-live-line-evidence"><a class="md-link" href="${escapeHtmlAttr(href)}" data-english="${escapeHtmlAttr(english)}" download${evidenceRef.filename ? `="${escapeHtmlAttr(evidenceRef.filename)}"` : ''} data-live-line-evidence>${escapeHtml(tx(english))}</a></p>`;
}

// A placed row's first line heads; card_row_id keeps identity, and late reviews
// retain their record link. Only typed host pause copy enters the translator.
export function cardRowSummary(msg, phase, rawTs = '') {
    const text = String(msg.text ?? msg.content ?? '');
    // An older pause notice's recorded words fill its translated frame; a typed notice says itself.
    const lines = hostRowDisplayText(msg, hostWords(msg) && msg.system_type === 'task_pause_notice' && !msg.notice?.code
        ? hostSentenceText(text) : text).split('\n');
    const rowId = String(msg.card_row_id || '').trim() || `${String(msg.system_type || '').trim()}|${rawTs}`;
    return {
        phase, headline: lines[0].trim(), body: lines.slice(1).join('\n').trim(), dedupeKey: `cardrow|${rowId}`,
        cardRowRevision: msg.card_row_revision, evidenceRef: cardRowEvidenceRef(msg),
        cardReview: msg?.late_evidence?.kind === 'merge_review' ? msg.late_evidence : null, ...noticeBody(msg),
        ...(noticeLine(msg) ? { hostProjection: { row: { role: msg.role, text, notice: msg.notice }, slot: 'placed' } } : {}),
    };
}

const timelineMarkdown = new WeakMap();  // Two current source strings per line, independent of its localized chrome.
function markdownPart(item, part, text) {
    const parts = timelineMarkdown.get(item) || {}, saved = parts[part];
    if (saved?.text === text) return saved.html;
    const html = renderMarkdown(text, { inlineHeadingBreaks: true });
    parts[part] = { text, html }; timelineMarkdown.set(item, parts);
    return html;
}
// Stable line keys repeat when Main keeps a card beside its Project. Scope its disclosure body to this timeline.
const lineScopes = new WeakMap();
let lineScopeCount = 0;
function lineScope(record) {
    const el = record.timelineEl;
    if (!el) return '';
    if (!lineScopes.has(el)) lineScopes.set(el, ++lineScopeCount);
    return `${lineScopes.get(el)}-`;
}

const CHILD_READ_GAPS = { result: 'The full result is unavailable.', trace: 'The full trace is unavailable.',
    error: 'The full error details are unavailable.' };

export function buildTimelineItemHtml(line, record) {
    const item = shownLine(line, record);
    if (item.resultArtifacts) return resultFilesItemHtml(item);
    // A delegated observation renders its per-seq projection; one wholly shown by
    // an earlier row, or folded into a silent stretch, keeps only its keyed slot.
    const delegated = item.activity ? delegatedLineView(item) : null;
    if (delegated?.hidden) return `<div class="chat-live-line" data-live-line-key="${escapeHtmlAttr(item.lineKey || '')}" data-delegated-folded hidden></div>`;
    const expandable = Boolean(delegated) || isLiveLineExpandable(item);
    const expanded = expandable && record.expandedLineKeys.has(item.lineKey);
    const displayHeadline = delegated ? delegatedHeadline(delegated)
        : item.remainderFact ? tx('Uncommitted files') : expanded && item.fullHeadline ? item.fullHeadline : item.headline;
    // The full read fills gaps; a later accepted frame owns any fact it states, including an empty debt list.
    const showingFetched = expanded && Boolean(item.fetchedFull);
    const facts = showingFetched && item.fetchedCause && (item.childCause === item.fetchedCauseBasis
        ? item.fetchedCause : { ...item.fetchedCause, ...item.childCause });
    const fetched = facts ? [item.fetchedFull, childLineCause(facts).detail].filter(Boolean).join('\n\n') : item.fetchedFull;
    const displayBody = item.remainderFact ? remainderText(item, expanded)
        : expanded ? (item.fullField && item.fullReadError || fetched || item.fullBody || item.body) : item.body;
    const replyWords = item.replyAddress && item.outputPreview
        && displayBody !== item.outputPreview && String(item.dedupeKey || '').startsWith('subagent-result:')
        ? item.outputPreview.slice(0, 200) : '';
    // The line unfolds in place under the card's Details and chevron; a full text not read yet keeps its own command,
    // which reads it (chat.js fetchFullLineOutput) and stays until a read succeeds. Both words are the install's, read
    // through the seam (the overlay skips the card), and Details is the card's own code. Open and still owed, a line says
    // it is loading only while its read runs; a child's cut words stay above what a refused one came to, and its command
    // is held meanwhile, not taken away: a read that brings nothing changes only the words above it. Their row stands,
    // hidden, before there are any, so the command pressed stays the same node with its focus. They keep to one line
    // unless several parts are refused on a narrow screen (390px: the report and the error take two, 15px more).
    const owed = owesFullRead(line, record), readOwed = owed && !expanded;
    const readNote = !owed || !expanded ? '' : item._fetchingFull ? tr('chat.live.loading_full', 'Loading full output…')
        : item.report && (item.fullReadError || item.fetchedParts)
            ? (item.missingParts ?? CHILD_REPORT_PARTS.filter(part => item.report[`${part}Cut`]))
                .map(part => tx(CHILD_READ_GAPS[part])).join(' ') : !item.fullField && item.fullReadError || '';
    const readAction = expanded && owed && item.report
        ? `<button type="button" class="btn btn-default btn-sm"${item._fetchingFull ? ' aria-disabled="true"' : ''} data-live-line-read="${escapeHtmlAttr(item.lineKey)}">${escapeHtml(tr('chat.live.show_full', 'Show full'))}</button>` : '';
    // A late-review row offers its exact applied review record (`cardRowSummary`).
    const evidenceHtml = item.serviceStop ? serviceOutputLinksHtml(item.serviceStop.links) : evidenceLinkHtml(item.evidenceRef);
    const plainBody = item.bodyFormat === 'text' || item.cardReview?.kind === 'merge_review' || Boolean(item.serviceStop);
    const bodyHtml = !displayBody ? '' : plainBody
        ? escapeHtml(displayBody) : markdownPart(line, 'body', displayBody);
    const richTitle = !item.hostProjection && !delegated && (item.phase === 'working' || item.phase === 'thinking');
    const bodyId = `chat-live-line-body-${lineScope(record)}${String(record.groupId || 'task').replace(/[^A-Za-z0-9_-]/g, '-')}-${String(item.lineKey || '').replace(/[^A-Za-z0-9_-]/g, '-')}`;
    const headContent = `
        <span class="chat-live-line-title"${richTitle ? ' data-chat-markdown-enhanced' : ''}>${richTitle ? markdownPart(line, 'title', displayHeadline) : escapeHtml(displayHeadline)}</span>
        <span class="chat-live-line-repeat" ${item.count > 1 ? '' : 'hidden'}>${item.count > 1 ? `${item.count}x` : ''}</span>
        ${item.ts ? `<span class="chat-live-line-time">${escapeHtml(item.ts)}</span>` : ''}
    `;
    const headHtml = expandable
        ? `
            <div
                role="button" tabindex="0"
                class="chat-live-line-toggle"
                data-live-line-toggle="${escapeHtmlAttr(item.lineKey)}"
                aria-expanded="${expanded ? 'true' : 'false'}"
                ${displayBody ? `aria-controls="${escapeHtmlAttr(bodyId)}"` : ''}
            >
                <span class="chat-live-line-head">${headContent}</span>
                <span class="chat-live-line-expand-label">${readOwed ? escapeHtml(tr('chat.live.show_full', 'Show full'))
                    : `${escapeHtml(tr('chat.live.details', 'Details'))}${LIVE_CHEVRON}`}</span>
            </div>
        `
        : `<div class="chat-live-line-head">${headContent}</div>`;
    return `
        <div
            class="chat-live-line ${item.phase || 'working'}${expandable ? ' expandable' : ''}${item.serviceStop ? ' service-stop-result' : ''}"
            data-live-line-key="${escapeHtmlAttr(item.lineKey || '')}"
            ${delegated ? `data-run-id="${escapeHtmlAttr(String(item.activity.run_id))}"` : ''}
            ${item.historyId ? `data-history-id="${escapeHtmlAttr(item.historyId)}"`
        : item.sourceHistoryId ? `data-source-history-id="${escapeHtmlAttr(item.sourceHistoryId)}"` : ''}
            data-expanded="${expanded ? '1' : '0'}"
            ${timelineReplyAttrs(item, expandable, replyWords)}
        >
            ${headHtml}
            ${delegated ? `<div class="chat-live-line-body chat-delegated-activity" id="${escapeHtmlAttr(bodyId)}">${delegatedActivityBodyHtml(delegated, { expanded })}</div>`
        : displayBody || evidenceHtml ? `<div class="chat-live-line-body${showingFetched ? ' chat-live-line-body-full scroll-fade-y' : ''}"${plainBody ? ' data-body-format="text"' : ''} id="${escapeHtmlAttr(bodyId)}">${bodyHtml}${evidenceHtml}</div>` : ''}
            ${readNote || readAction ? `<div class="chat-live-line-loading" role="status"${readNote ? '' : ' hidden'}>${escapeHtml(readNote)}</div>` : ''}${readAction}
        </div>
    `;
}

// Folded tool evidence (docs/DESIGN.md "Conversation activity block") lives in tool_evidence.js.
export { applyToolObservation, noteToolCall, noteToolHostMetrics, toolEvidenceView } from './tool_evidence.js';

export function durableChatMediaUrl(value) {
    const url = String(value || '');
    return /^\/api\/tasks\/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\/artifacts\/chat-media-[0-9a-f]{64}\.(png|jpg|gif|webp|mp4|webm)$/.test(url) ? url : '';
}

export function chatMediaMessageKey(msg) {
    return [
        msg.msg_type || msg.type,
        String(msg.task_id || ''),
        String(msg.ts || ''),
        String(msg.caption || ''),
        String(msg.mime || ''),
    ].join('|');
}

export function documentMessageKey(msg) {
    return [
        'document',
        String(msg.task_id || ''),
        String(msg.ts || ''),
        String(msg.download_url || ''),
        String(msg.filename || ''),
        String(msg.caption || ''),
    ].join('|');
}

export function isNonTerminalMediaHistoryRow(msg) {
    return msg.system_type === 'photo' || msg.system_type === 'video';
}

/**
 * A history row that carries replay evidence only (a recorded quiz answer, a
 * hidden terminal projection) and mounts nothing: the one owner of that
 * distinction for the replay passes and the pager's page-row count.
 */
export function isReplayEvidenceRow(row) {
    return ['quiz_answer', 'quiz_closed', 'task_evidence'].includes(row?.system_type) || Boolean(row?.summary_kind && row?.historical_terminal);
}

export function isForegroundLiveCard(record) {
    return Boolean(
        record?.root?.isConnected && !record.finished && !record.reviewAnchor && !record.historicalUnavailable && !record.historicalUnconfirmed
    );
}

export function sendPanic({ ws, frame = { type: 'command', cmd: '/panic' }, onAccepted }) {
    const result = ws.send(frame, { onPanicAccepted: onAccepted });
    // Send first, then stop the page's own work (skills' page modules).
    globalThis.dispatchEvent?.(new CustomEvent('ouro:panic'));
    return result;
}

// A task still settling its pause (the durable row says ``pausing``): its
// checkpoint may not be saved yet, so a Restart can interrupt it.
const PAUSING_PHASES = new Set(['budget_pausing', 'pausing']);

/**
 * The truthful body of the ONE Restart confirmation (owner quiz 285597): what
 * the server's owner Restart actually does to running, paused, queued and
 * still-pausing work (supervisor/restart_retention.py). ``activities`` is the
 * live census; ``null`` means it could not be read, and the body says so
 * instead of promising there is nothing still pausing. A live inline Presence
 * turn (`kind` presence) has no saved return: the restart ends its stack;
 * a new event in its place can start another (architecture §12). One moved
 * to a Project as text (`presence_pause`, never a live call) is the
 * exception: the restart saves and returns it.
 * @param {Array<{phase?: string, kind?: string, presence_pause?: boolean}>|null} activities
 * @returns {string}
 */
export function restartConfirmBody(activities) {
    // One line says what happens; the policy is the dialog's Details (RESTART_FACTS); a gap that changes the choice stays.
    const lines = ['Running tasks stop and continue after the restart.'];
    if (!Array.isArray(activities) || activities.some((row) => row?.phase === 'unknown')) {
        lines.push('Pause status could not be read: a task that is still pausing would be interrupted instead of staying paused.');
        if (!Array.isArray(activities)) return lines.join('\n');
    }
    const pausing = activities.filter((row) => PAUSING_PHASES.has(String(row?.phase || ''))).length;
    if (pausing) {
        lines.push(`${pausing} task${pausing === 1 ? ' is' : 's are'} still pausing: a pause not saved when the restart `
            + 'stops it is interrupted instead of staying paused.');
    }
    const inline = activities.filter((row) => row?.kind === 'presence' && row.presence_pause !== true).length;
    if (inline) {
        lines.push(`${inline === 1 ? '1 place conversation is' : `${inline} place conversations are`} mid-turn: the restart `
            + `interrupts ${inline === 1 ? 'it and it does not resume by itself' : 'them and they do not resume by themselves'}; `
            + 'a new message can start another turn.');
    }
    return lines.join('\n');
}

export const RESTART_FACTS = { summary: 'Details', rows: [
    { label: 'Running tasks', value: 'They stop, then eligible saved work resumes after the restart. Sleeping tasks wait for Resume. Tasks already paused stay paused. Runs they started in Claudexor end.' },
    { label: 'Queued tasks', value: 'Runnable ones return to the queue. Existing holds and limits still apply.' },
    { label: 'Settings', value: 'Saved settings apply: work that follows a model setting resumes on the current setting; task-specific choices stay.' },
] };

async function readLiveActivities() {
    const { state: data } = await readState();  // a refusal, an unparsable body or no answer is unknown, never "none"
    if (!Array.isArray(data?.active_chat_activities)) throw new Error('census unavailable');
    // The frozen census lists roots. A parked root can still have a child
    // saving its Pause: Restart must warn about that member too, once per id.
    const activities = new Map(data.active_chat_activities.map((row) => [row.activity_id, row]));
    for (const work of data.works || []) {
        for (const [id, state] of Object.entries(work.members?.states || {})) {
            if (state.confirmed === false) activities.set(id, { ...activities.get(id), phase: 'unknown' });
            else if (state.transition === 'pausing') activities.set(id, { ...activities.get(id), phase: 'pausing' });
        }
    }
    // An incomplete body keeps what it did see, and says the rest is unread.
    const whole = data.active_chat_activities_complete === true && data.works_complete !== false;
    return whole ? [...activities.values()] : [...activities.values(), { phase: 'unknown' }];
}

/**
 * The ONE Restart confirm-and-send both UI Restart buttons use (the chat
 * header and Settings "Restart now"; owner quiz 285597: one shared
 * confirmation, deliberately added to the formerly immediate header button,
 * never two dialogs). Telegram `/restart` and Panic are separate commands and
 * keep their own contracts. `queue:false`: a disconnected page never queues a
 * destructive command for a later reconnect.
 */
export async function confirmAndSendRestart({ openConfirmDialog, ws, readActivities = readLiveActivities }) {
    const newest = captureQuestionTurn();  // the census may answer late: a key meant for what was opened meanwhile restarts nothing
    let activities = null;
    try {
        activities = await readActivities();
    } catch {
        activities = null;
    }
    const asks = newest(), confirmed = asks && await openConfirmDialog({ ...asks,
        title: 'Restart agent', body: restartConfirmBody(activities), details: RESTART_FACTS, confirmLabel: 'Restart', danger: true,
    });
    if (!confirmed) return 'cancelled';
    const result = ws?.send?.({ type: 'command', cmd: '/restart', ui_control: { name: 'restart' } }, { queue: false });
    return result?.status === 'sent' ? 'sent' : 'not_connected';
}

export function getOrCreateChatSessionId(storage, cryptoImpl, now = Date.now, random = Math.random) {
    try {
        const existing = storage.getItem('ouro_chat_session_id');
        if (existing) return existing;
        const created = cryptoImpl && typeof cryptoImpl.randomUUID === 'function'
            ? cryptoImpl.randomUUID()
            : `chat-${now()}-${random().toString(16).slice(2)}`;
        storage.setItem('ouro_chat_session_id', created);
        return created;
    } catch {
        return `chat-${now()}-${random().toString(16).slice(2)}`;
    }
}

export function loadChatInputHistory(storage, key) {
    try {
        const raw = JSON.parse(storage.getItem(key) || '[]');
        return Array.isArray(raw) ? raw.filter(Boolean).slice(-50) : [];
    } catch {
        return [];
    }
}

export function saveChatInputHistory(storage, key, entries) {
    try {
        storage.setItem(key, JSON.stringify(entries.slice(-50)));
    } catch {}
}

// Row-surface disclosure guard (v6.71.0), pure for node tests: returns the
// lineKey to toggle for a click landing on `target`, or '' when the click must
// NOT toggle (nested interactive element, or an active text selection inside
// the line).
export function liveLineRowToggleKey(target, selection = null) {
    const line = target?.closest?.('.chat-live-line.expandable');
    if (!line) return '';
    const control = target.closest('button, a, input, textarea, select, label, summary, [contenteditable="true"], [role="button"]');
    if (control && !control.matches?.('[data-live-line-toggle]')) return '';
    if (selectionInside(line, selection)) return '';
    return (line.dataset && line.dataset.liveLineKey) || '';
}

/** One listener owner survives keyed timeline patches and older-page replay. */
export function bindLiveCardTimeline(el, onActivate) {
    if (!el) return () => {};
    const onClick = (event) => {
        const read = event.target?.closest?.('[data-live-line-read]')?.dataset.liveLineRead;
        const lineKey = read || liveLineRowToggleKey(event.target, el.ownerDocument?.getSelection?.() || globalThis.getSelection?.());
        if (!lineKey) return;
        event.stopPropagation();
        onActivate(lineKey, event, Boolean(read));
    };
    const onKeydown = (event) => {
        if (event.key !== 'Enter' && event.key !== ' ') return;
        const header = event.target?.closest?.('[data-live-line-toggle]');
        if (!header || !el.contains(header)) return;
        const lineKey = liveLineRowToggleKey(event.target);
        if (!lineKey) return;
        event.preventDefault();
        event.stopPropagation();
        if (!event.repeat) onActivate(lineKey, event);
    };
    el.addEventListener('click', onClick);
    el.addEventListener('keydown', onKeydown);
    let released = false;
    return () => {
        if (released) return;
        released = true;
        el.removeEventListener('click', onClick);
        el.removeEventListener('keydown', onKeydown);
    };
}

/** Twins share the role's English projection, independent of the dictionary. */
export function subagentIdentityKey({ parentId = '', role = '' } = {}) {
    return `${parentId}\u0000${subagentRole({ role }) || 'Subagent'}`;
}

export function subagentRole({ role = '' } = {}) {
    return String(role || '').trim();
}

export function subagentIdentityTitle(identity) {
    return subagentRole(identity) || tr('task.title.subagent', 'Subagent');
}

export function subagentTwin(children, childId) {
    const own = children.get(childId);
    if (!own) return false;
    const key = subagentIdentityKey(own);
    let n = 0;
    for (const c of children.values()) if (subagentIdentityKey(c) === key) n += 1;
    return n > 1;
}

/**
 * A non-collapsed text selection touching `el`: the reader is copying,
 * not clicking, so a click-to-toggle surface must not fire (DESIGN.md §5).
 */
export function selectionInside(el, selection = globalThis.getSelection?.()) {
    if (!el || !selection || selection.isCollapsed) return false;
    if (el.contains?.(selection.anchorNode) || el.contains?.(selection.focusNode)) return true;
    // Both endpoints can be outside a header while the selected range crosses it.
    for (let i = 0; i < (selection.rangeCount || 0); i += 1) {
        if (selection.getRangeAt(i).intersectsNode(el)) return true;
    }
    return false;
}

/**
 * A click-to-toggle surface whose content stays selectable (DESIGN.md §5): a
 * pointer click whose drag left a selection inside it does nothing, and Enter /
 * Space activate it like a native button. The surface is a `div[role=button]`
 * because WebKit never lets text inside a real <button> be selected. A surface that is a
 * control only in some of its states passes `isActive`: while it says no, clicks and keys
 * pass through untouched (nothing is stopped, so document-level handlers still see them).
 */
export function bindContentButton(el, onActivate, isActive = () => true) {
    if (!el) return;
    const nestedControl = (event) => {
        const control = event.target?.closest?.('button, a, input, textarea, select, label, summary, [contenteditable="true"], [role="button"]');
        return control && control !== el;
    };
    el.addEventListener('click', (event) => {
        if (!isActive() || nestedControl(event) || (event.detail && selectionInside(el))) return;
        event.stopPropagation?.();
        onActivate(event);
    });
    el.addEventListener('keydown', (event) => {
        if (isActive() && !nestedControl(event) && (event.key === 'Enter' || event.key === ' ')) {
            event.preventDefault();
            event.stopPropagation?.();
            if (!event.repeat) el.click();
        }
    });
}

function optionalFiniteNumber(value) {
    if (value === null || value === undefined || value === '') return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
}

/** Pure presentation projection used by the header and dependency-free tests. `attention` is the owner's move: a
 *  task the spending limit stopped waits for the owner (a Main attention row, main_decisions.py), else the pill is
 *  a neutral fact. */
export function headerBudgetPresentation(data) {
    const attention = Array.isArray(data?.main_attention)
        && data.main_attention.some((row) => row?.attention_reason === 'budget');
    if (!data || data.accounting_loading === true) {
        return { state: 'loading', label: 'Loading…', fillPct: 0, attention };
    }
    if (data?.accounting?.available === false) {
        return { state: 'unavailable', label: 'Unavailable', fillPct: 0, attention };
    }
    // Older state shapes did not carry accounting.available.  Keep accepting
    // them when they contain a real numeric projection, but never coerce null
    // (ledger failure in the new shape) into a convincing $0.
    const spent = optionalFiniteNumber(data.spent_usd);
    if (spent === null) {
        return { state: 'unavailable', label: 'Unavailable', fillPct: 0, attention };
    }
    const rawLimit = optionalFiniteNumber(data.budget_limit);
    const limit = rawLimit !== null && rawLimit > 0 ? rawLimit : 0;
    const label = typeof data.budget_text === 'string' && data.budget_text.trim()
        ? data.budget_text
        : `${formatLimitUsd(spent, limit)} of ${limit > 0 ? formatLimitUsd(limit, limit, 'limit') : '∞'}`;
    return {
        state: 'available',
        label,
        fillPct: limit > 0 ? Math.min(100, Math.max(0, (spent / limit) * 100)) : 0,
        attention,
    };
}

/**
 * Project the producer's scoped carrier (#498) into card meta: strings, not another cost
 * authority, never conflating unknown/non-final values with a final zero. The carrier
 * answers the whole question in one fact — which scope the number describes,
 * whether a zero is EVIDENCED, whether anything in that scope is unpriced — so
 * a frame that has one never re-derives it from two half-matching fields.
 *
 * `null` means "no carrier here, use the legacy derivation below".
 */
export function costPresentationMeta(presentation, context = null) {
    if (!presentation || typeof presentation !== 'object') return null;
    const amount = presentation.tracked_amount;
    const known = presentation.has_rows === true && amount !== null && amount !== undefined
        && Number.isFinite(Number(amount));
    // An unreadable custody view or quarantined ledger is not an in-flight
    // accounting state: without a known subtotal it reads unknown, never pending.
    // A known subtotal keeps the qualification its producer gave it below.
    if (!known && (context?.ledger_integrity_degraded === true
        || context?.cost_custody?.status === 'unavailable')) return ['Cost unknown'];
    if (!presentation.has_rows) {
        // Closed: an intact empty ledger has no line; a run closed without a cost record is unknown, never pending.
        if (!presentation.accounting_open) return presentation.has_unpriced ? ['Cost unknown'] : [];
        // Pending delegated custody has an unpriced row even before a priced
        // row arrives; an empty open carrier is instead an integrity gap.
        return presentation.has_unpriced ? ['Cost pending'] : ['Cost unknown'];
    }
    if (!known) {
        // No priced or bounded row evidenced anything: an empty ledger and a
        // ledger of exclusively unpriced calls both sum to 0.0, and neither is a
        // measured zero. The card says so instead of inventing a free result.
        if (presentation.accounting_open === true) return ['Cost pending'];
        if (presentation.has_unpriced) return ['Cost not priced'];
        return ['Cost unknown'];
    }
    const money = formatUsdKnown(Number(amount));  // never $0.00 for a positive amount
    if (presentation.has_unpriced) return [`Tracked: ${presentation.tracked_final ? money : `up to ${money}`}`];
    return [presentation.tracked_final ? money : `up to ${money}`];
}

/** Why a mixed subtotal reads `Tracked:`: said in the card's details, never a hover-only title. */
export const costPresentationDetail = (presentation, context = null) => {
    const meta = costPresentationMeta(presentation, context);
    const first = meta?.[0] || '';
    if (first === 'Cost pending') return 'Cost: accounting is still open; no amount is counted as $0.';
    if (first === 'Cost not priced') return 'Cost: settled usage has no price, so it is not counted as known spend or as $0.';
    if (!first.startsWith('Tracked: ')) return '';
    return 'Cost: some steps have no price, so Tracked counts only the priced steps.';
};

export function taskCostMeta(payload = {}) {
    // Presence means a VALUE, exactly as in `resolveCostPair`: a browser
    // producer literal (`cardMetaKeys`) materializes every cost name it
    // knows, so a bare own property proves nothing about the frame. Counting
    // those as evidence made an evidence-free terminal frame project
    // "cost pending" and outrank a live ceiling on recency alone — the very
    // thing this projection promises never to do.
    const has = (key) => Object.prototype.hasOwnProperty.call(payload, key)
        && payload[key] !== undefined;
    // Task-scope accounting evidence only (v6.82 P1): a bare `cost_usd` is NOT
    // enough — llm_round_finished carries a per-round delta under that key, and
    // rendering it as task cost lied on the card. Subagent progress_meta and
    // task_done/task_cost_finalized frames carry cost_accounting_status /
    // cost_final alongside cost_usd, so honest task-scope frames still qualify.
    const hasAccountingEvidence = [
        'cost_accounting_status', 'cost_final', 'cost_presentation',
        'cost_usd_with_children', 'cost_with_children_partial',
        'accounted_upper_bound_usd', 'accounted_upper_bound_usd_with_children',
        'reserved_usd', 'unresolved_upper_bound_usd', 'unknown_unmetered',
    ].some(has);
    if (!hasAccountingEvidence) return [];
    if (payload.cost_accounting_status === 'unavailable') return ['cost unavailable'];
    // #498: a producer that had a readable ledger but NO same-scope facts for
    // this frame (a nested child's foreign subtree rollup) sends an explicit
    // null carrier. That amount is unknown to this card, not unreadable: the
    // owner vocabulary for an unknown amount is "Cost unknown" (DESIGN), while
    // "cost unavailable" stays reserved for a ledger that could not be read.
    // The projection below still ranks it `unavailable` so a narrower own zero
    // cannot outrank it (mergeStickyCostMeta).
    if (has('cost_presentation') && payload.cost_presentation === null) return ['Cost unknown'];

    // #498: the producer's own carrier wins, because it was built from the exact
    // ledger bucket it describes. The derivation below stays for legacy frames
    // and is deliberately conservative: it may not know a zero is unevidenced.
    const presented = costPresentationMeta(payload.cost_presentation, payload);
    if (presented) return presented;

    // C2/F12: ONE precedence resolver, shared with the Python seams and with
    // log_events — the deprecated alias wins a diverged pair, so the read side
    // and the write side never pick opposite winners for the same record.
    const own = accountedUpperBound(payload);
    // Compact cards show one complete amount. Prefer the subtree projection
    // when the producer has one; leaf/legacy frames still fall back to own.
    const hasSubtree = has('accounted_upper_bound_usd_with_children') || has('cost_usd_with_children');
    const total = hasSubtree ? accountedUpperBoundWithChildren(payload) : own;
    const finalKnown = payload.cost_final === true
        && payload.cost_with_children_partial !== true;
    const pendingKnown = payload.cost_final === false
        || payload.cost_with_children_partial === true
        || payload.cost_accounting_status === 'available' && !has('cost_final');
    // ONE amount (owner decisions, 2026-09-02): the accounted upper bound already
    // contains settled + reserved + unresolved (cost_projection.py), so the card
    // states that number once and lets its wording carry the openness — a ceiling
    // (`up to`) while the ledger is open, a plain amount once final. Calls with no
    // known price are not named here (owner: no separate counter); component
    // breakdowns and unmetered counts stay on Costs, Logs and task detail.
    if (total === null) return ['Cost unknown'];
    if (!(finalKnown || pendingKnown || total !== 0)) return [];
    const amount = formatUsdKnown(total);
    return [finalKnown ? amount : `up to ${amount}`];
}

/**
 * Project one frame's task-scope cost evidence into the sticky structured form
 * `{meta, ts, final}` (v6.82 P1). Returns null when the frame carries NO
 * task-scope accounting evidence (e.g. an llm_round_finished per-round delta)
 * — such frames must never touch a card's cost. A readable closed-empty carrier is evidence: the versioned clear
 * `{meta: [], cleared, ts, scope}` draws no line yet settles an earlier pending; never final, so a retry still shows.
 */
export function taskCostProjection(payload = {}, rawTs = '') {
    const meta = taskCostMeta(payload);
    const presentation = payload?.cost_presentation;
    if (!meta.length) {
        return presentation?.has_rows === false && presentation.accounting_open === false && !presentation.has_unpriced
            && payload.cost_accounting_status !== 'unavailable'
            ? { meta: [], cleared: true, ts: rawTimestampEpoch(rawTs), scope: presentation.scope, final: false, unavailable: false } : null;
    }
    const detail = costPresentationDetail(payload.cost_presentation, payload);
    const unavailable = payload.cost_accounting_status === 'unavailable' || payload.cost_presentation === null;
    const legacyRollup = payload.cost_presentation === null && (
        payload.accounted_upper_bound_usd_with_children !== undefined || payload.cost_usd_with_children !== undefined);
    return {
        meta,
        ...(detail ? { detail } : {}),
        ts: rawTimestampEpoch(rawTs),
        ...(presentation?.scope ? { scope: presentation.scope } : legacyRollup ? { scope: 'rollup' } : {}),
        // Only a SETTLED ledger value is final. "unavailable" is an honest
        // unknown, not a settled truth: marking it final let one transient
        // ledger-read failure outrank every later real reading. The scoped
        // carrier answers this for its own scope when the frame has one (#498).
        final: presentation && typeof presentation === 'object'
            ? !unavailable && presentation.tracked_final === true
                && presentation.has_unpriced === false && presentation.accounting_open === false
                && payload.cost_final !== false && payload.cost_with_children_partial !== true
            : !unavailable && !meta.includes('Cost unknown') && payload.cost_final === true
                && payload.cost_with_children_partial !== true && !(Number(payload.unknown_unmetered) > 0)
                && !(Number(payload.non_final_rows) > 0) && !payload.ledger_integrity_degraded,
        unavailable,
    };
}

/**
 * Sticky per-card cost precedence (v6.82 P1). The wider scope wins first: the root tree, a rollup, the task's own.
 * Within one scope rank unavailable < pending < final:
 * an honest reading always outranks an unknown (one transient ledger-read failure
 * must not pin the card for the whole run) and a settled value outranks both.
 * Among equal rank the newer raw source timestamp wins, so an older history replay
 * can never overwrite newer evidence; frames without evidence (null `next`) keep
 * the previous projection, so an unavailable snapshot is still sticky (a `cleared` one is pending-rank evidence).
 */
export function mergeStickyCostMeta(previous, next) {
    const evidenced = (p) => Boolean(p && Array.isArray(p.meta) && (p.meta.length || p.cleared === true));
    if (!evidenced(next)) return previous || null;
    if (!evidenced(previous)) return next;
    if (previous.scope === 'root_tree' && next.scope !== 'root_tree') return previous;
    if (next.scope === 'root_tree' && previous.scope !== 'root_tree') return next;
    if (previous.scope === 'rollup' && next.scope === 'own') return previous;
    if (next.scope === 'rollup' && previous.scope === 'own') return next;
    const rank = (p) => (p.final ? 2 : (p.unavailable ? 0 : 1));
    if (rank(previous) !== rank(next)) return rank(next) > rank(previous) ? next : previous;
    const [prevTs, nextTs] = [Number(previous.ts), Number(next.ts)];
    if (Number.isFinite(prevTs) && Number.isFinite(nextTs) && nextTs < prevTs) return previous;
    // A frame whose source timestamp is unreadable must not defeat a
    // timestamped previous value of equal finality.
    if (Number.isFinite(prevTs) && !Number.isFinite(nextTs)) return previous;
    return next;
}

/**
 * Initialize a card's attempt-local presentation, including activity and cost.
 * When a reusable id starts over, its old card is disposed and a fresh record gets these defaults.
 */
export function clearStickyCardState(record) {
    if (!record) return record;
    record.collapsedActivity = '';
    record.collapsedActivityLead = '';
    record.terminalActivity = null;
    record.causeHeld = false;  // an outcome's cause owns the line from then on; equal narration words never take it
    record.costMeta = null;
    // The executor chip, its selection and recorded coordinator are cycle state like the cost projection:
    // a recycled slot must not claim the previous cycle's delegated route, request or coordinator as its own.
    record.executorChip = record.requestedExecutor = record.coordinator = null;
    // A recycled slot must not inherit the previous cycle's finalizing hold —
    // nor the outcome observed under it (#1110), which would otherwise paint the
    // new cycle's chip with the old cycle's Failed.
    Object.assign(record, { finalizingHold: false, censusPhase: '', observedOutcome: '', observedCause: null, workView: null });
    // The activity clock is cycle state too: a recycled slot ('active') would
    // otherwise open showing the previous cycle's "updated" time.
    record.latestActivityTs = '';
    record.latestActivityRaw = '';
    resetChildStart(record);
    clearHelperFaceState(record);
    if (record.activityEl) {
        fitText(record.activityEl, '', 0);  // also drops a portal line's word-cut fit
        record.activityEl.removeAttribute('title');
        if (record.activityEl.dataset) delete record.activityEl.dataset.lead;
    }
    record.modelExecution = null;
    record.standardRetry = null;  // a repeat on Standard is one attempt's fact of one card (standard_retry.js)
    record.effort = null;
    record.toolCalls = record.toolCallsAtLeast = null;
    record.rounds = null;
    record.roundsRecorded = false;  // a recycled slot inherits no recorded count
    record.toolErrors = null;
    // The folded evidence is cycle state too: a recycled slot must not count
    // the previous cycle's invocations.
    record.toolFold = record.toolsRetried = null;
    record.toolsSince = record.toolsAttempt = record.zeroBased = record.toolsGap = undefined;
    // So is the census count (work_portal.js); a new attempt of the same work keeps it.
    record.portalCalls = undefined;
    record.waitFolds = null; if (record.waitFaceEl) record.waitFaceEl.hidden = true;  // and its face line (syncWaitFace)
    record.durationSec = null;
    record.historicalUnavailable = false;
    record.historicalUnconfirmed = false;
    record.historicalTerminal = null;
    record.replayedEnding = null;
    record.cardAttempt = record.attemptMetrics = record.quietEffective = record.spokeElsewhere = undefined;
    record.lastLiveObservedAt = 0;
    return record;
}

/**
 * Decide the collapsed activity line text (v6.82 P1), shared by root and
 * subagent cards. Root cards show the latest activity headline ONLY when a
 * coined name occupies the title — an unnamed card's title already shows the
 * activity, so the line is suppressed to avoid duplication. Subagent titles
 * keep the role · model identity (the id only for twins), so their routed progress body always feeds
 * the line. A frame without new activity keeps `previous`, so finishing a card
 * never blanks its last activity. This character ceiling bounds a child's and a
 * portal's line (their geometry is the fitted one or two lines); an ordinary
 * root's title and line are whole (owner 30.10, B).
 */
export const COLLAPSED_ACTIVITY_MAX = 240;

/** An authored line's whole normalized text: the preview's own projection, never cut. */
export function wholeActivityText(value = '') {
    return plainActivityText(value).replace(/\s+/g, ' ').trim();
}

/** What a frame says of an ending before its wrap-up closes: the outcome takes the chip and its cause, where it says one,
 *  the line. A calm Stopped beside Finalizing… never stands over the work's last step as if that were why. */
export function noteObservedEnding(record, { observedOutcome, observedCause }) {
    if (record.finished || !observedOutcome) return;
    Object.assign(record, { observedOutcome, observedCause: { outcome: observedOutcome, text: boundActivityPreview(observedCause) } });
}
/** The cause of the outcome a card says beside Finalizing…, '' in every other state. */
export const observedCauseOf = ({ finished, finalizingHold, observedOutcome, observedCause }) => (!finished && finalizingHold
    && observedCause?.outcome === observedOutcome && observedCause?.text) || '';

export function boundActivityPreview(value = '') {
    const candidate = wholeActivityText(value);
    if (candidate.length <= COLLAPSED_ACTIVITY_MAX) return candidate;
    return candidate.slice(0, COLLAPSED_ACTIVITY_MAX - 1).trimEnd() + '…';
}

// An ordinary root card: neither a nested child nor a Main portal (both keep a bounded preview and a meta-line clock).
const ordinaryRoot = (record) => Boolean(record) && !record.isSubagent && record.root?.dataset?.portal !== '1';

/**
 * The authored words a card keeps as its line (an unnamed root's title is the same words): an ordinary root's whole
 * normalized text, from the frame's complete words (`fullHeadline`, which the host sends whole, live and on replay);
 * a child's or a portal's bounded preview. A frame with no preview has no line.
 */
export function authoredLine(record, summary = {}) {
    const preview = summary.activityPreview ?? summary.headline;
    return ordinaryRoot(record) && preview ? wholeActivityText(summary.fullHeadline || preview) : boundActivityPreview(preview);
}

/** An unnamed card's title from its newest authored words: an ordinary root's whole line, else the bounded headline. */
export function authoredTitle(record) {
    return (ordinaryRoot(record) && record.lastHumanHeadlineSource?.preview) || record?.lastHumanHeadline || '';
}

export function projectCollapsedActivity({
    record = null, isSubagent = Boolean(record?.isSubagent), portal = record?.root?.dataset?.portal === '1',
    suggestedName = '', headline = '', body = '', previous = '',
} = {}) {
    // A child's and a portal's line is a bounded preview; an ordinary root's is its whole normalized text.
    const shape = isSubagent || portal ? boundActivityPreview : wholeActivityText;
    const current = shape(isSubagent ? body : headline);
    const candidate = current || shape(previous);
    if (!isSubagent && candidate === shape(suggestedName || headline)) return '';
    return candidate;
}

// v6.82 (P5): terminal card phases. 'cancelled' is a first-class terminal phase
// so a force-cancelled root resolves its card instead of re-inflating.
export function isTerminalTaskPhase(phase = '', terminal = false) {
    return Boolean(terminal) || ['done', 'lifecycle_error', 'cancelled'].includes(phase);
}

// In-flight chat activity status (owner decisions 1A-5A; managed continuity).

// The page's single-flight state read lives in state_snapshots.js; its sequencer keeps this public name.
export { createStateSnapshotSequencer } from './state_snapshots.js';

// The same explicit destinations for a live Project and the socket's index of Projects away.
// A log's inner chat_id takes precedence, with the envelope's copies unless the row overrides them.
// Read only addresses here. A heartbeat of another room need never touch its pending row or content.
export function addressedRoomIds(msg, log = false) {
    const data = log && msg?.data;
    const inner = data && typeof data === 'object' && Object.hasOwn(data, 'chat_id');
    const id = inner ? data.chat_id : msg?.chat_id;
    if (log && !inner && Number(id) === 0) return [];  // legacy unowned log: Main alone
    const primary = Number(id ?? 1);
    const also = inner && Object.hasOwn(data, 'also_rooms') ? data.also_rooms : msg?.also_rooms;
    return Array.isArray(also) && also.length ? [...new Set([primary, ...also.map(Number)])] : [primary];
}

/** Main excludes known Project rooms. The bus's registry stamp covers rooms the page has yet
 * to learn. An addressed web echo also keeps its accepted destination through a registry outage.
 * Other positive external chats, including Telegram, retain their implicit Main mirror. */
export function mainThreadAccepts(msg, projectChatIds) {
    if (msg && msg.project_thread) return false;
    const cid = Number(msg?.chat_id ?? 1);
    // chat_id=0 is the internal Skill Review/panel partition. An explicit zero
    // is never a Main conversation. Legacy LOG frames whose inner payload did
    // not carry chat_id are handled separately by mainLogFrameAccepts().
    // Negative ids are reserved for synthetic A2A traffic and never enter a
    // human-facing browser stream.
    if (cid <= 0) return false;
    if (msg?.kind === 'room_echo' && msg.type === 'chat' && msg.role === 'user' && msg.source === 'web'
        && msg.ingress_accepted === true && !addressedRoomIds(msg).includes(1)) return false;
    return !(projectChatIds instanceof Set && projectChatIds.has(cid));
}

/** Main routing for the legacy LocalChatBridge log envelope. */
export function mainLogFrameAccepts(msg, projectChatIds) {
    const data = msg?.data;
    if (data && typeof data === 'object' && Object.prototype.hasOwnProperty.call(data, 'chat_id')) {
        return mainThreadAccepts({ ...data, ...msg, chat_id: data.chat_id }, projectChatIds);
    }
    // Older bridges stamped absent inner identity as outer zero. This is the
    // one compatibility case; a real inner zero above remains panel-only.
    if (Number(msg?.chat_id) === 0) return !msg?.project_thread;
    return mainThreadAccepts(msg, projectChatIds);
}

/** Route one ordinary Chat frame to the current Main or Project instance. */
export function chatThreadAccepts(msg, isMain, chatId, projectChatIds) {
    if (isMain) return mainThreadAccepts(msg, projectChatIds);
    return addressedRoomIds(msg).includes(chatId);
}

/**
 * Route one LocalChatBridge log envelope to the current Chat instance while
 * keeping an explicit inner chat_id=0 in the hidden panel partition.
 */
export function chatLogThreadAccepts(msg, isMain, chatId, projectChatIds) {
    if (isMain) return mainLogFrameAccepts(msg, projectChatIds);
    return addressedRoomIds(msg, true).includes(chatId);
}

export const TERMINAL_TASK_STATUSES = new Set([
    'completed', 'failed', 'cancelled', 'rejected_duplicate',
]);
export const TERMINAL_SUBAGENT_EVENTS = new Set([
    'completed', 'completed_warn', 'failed', 'cancelled', 'rejected',
]);

/**
 * Positive typed task-terminal truth shared by history and live Chat rows.
 * Role + task_id is deliberately insufficient: review references, lifecycle
 * receipts, annotations and media can all carry a real task id mid-run.
 */
export function positiveTaskTerminalFact(row) {
    if (!row || typeof row !== 'object') return false;
    if (String(row.system_type || '') === 'task_summary') return true;
    if (TERMINAL_TASK_STATUSES.has(String(row.task_terminal_status || '').toLowerCase())) return true;
    return String(row.delegation_role || '').toLowerCase() === 'subagent'
        && TERMINAL_SUBAGENT_EVENTS.has(String(row.subagent_event || '').toLowerCase());
}

/**
 * Whether an unkeyed live row ends the unscoped Main turn: only a legacy model final does.
 * Voice confers no finality (DESIGN), so a System row concludes nothing; one answering a
 * submission names its `client_message_id`, and only that `Sending` settles.
 */
export function unkeyedFrameEndsTurn(row) {
    return String(row?.role || '') !== 'system';
}

// Only a reload onto changed code earns a feed notice; any other reload reason or reconnect is silent.
export function restartNoticeText(reason = '') {
    return reason === 'sha-change' ? 'Restart complete' : '';
}

// The message clock is the chat's one compact time format, shared with the terminal time line (utils.js).
export { formatMsgTime };

/**
 * Project one /api/state activity census onto the client's active-activity map.
 *
 * This map is a PROJECTION of the census: the client never inserts into it from
 * a WS frame (a typing frame is a submission receipt, not liveness), so the
 * census is its only inserter (finals and the census delete). Deletion
 * authority follows from that — on a
 * `complete` snapshot every id the census does not list is gone, whatever its
 * kind, with no wall-clock barrier and no generation marker. An incomplete
 * snapshot retains omitted rows as unconfirmed; only its positive rows can
 * affirm current activity.
 *
 * `concludedIds` (Set/Map with .has) is the client-side conclusion ledger: a
 * turn already concluded by its keyed final must never be re-inserted by a
 * snapshot captured while it still ran (activity ids are unique task ids and
 * never restart, so conclusion is final).
 */
export function computeHydratedDirectActivities(existingMap, turnsList, chatId, concludedIds = null, complete = true) {
    const nextMap = new Map(Array.from(existingMap || [], ([id, row]) => [id,
        complete ? row : { ...row, _activityUnconfirmed: true }]));
    if (!Array.isArray(turnsList)) return nextMap;
    const listed = new Set();
    for (const turn of turnsList) {
        if (Number(turn?.chat_id ?? 1) !== chatId) continue;
        const aid = String(turn?.activity_id || '').trim();
        if (!aid || (concludedIds && concludedIds.has(aid))) continue;
        listed.add(aid);
        nextMap.set(aid, {
            ...turn, _activityUnconfirmed: false,
            activityId: aid,
            kind: turn.kind || 'direct_chat',
            phase: turn.phase || 'thinking',
            clientMessageId: turn.client_message_id || nextMap.get(aid)?.clientMessageId || '',
        });
    }
    // The census is the only inserter into this map, so on a complete snapshot
    // every id it does not list is gone, whatever its kind. An incomplete
    // snapshot (supervisor not ready / a source failed) deletes nothing.
    if (complete) for (const aid of nextMap.keys()) if (!listed.has(aid)) nextMap.delete(aid);
    return nextMap;
}

/**
 * Hydrate one authoritative activity census (see
 * computeHydratedDirectActivities for the projection contract) and identify the
 * narrower event that can wake durable task-detail convergence: a host-stamped
 * managed root the client held, now absent from the GLOBAL snapshot. A root
 * still listed under another chat merely departed locally. Direct/ephemeral
 * removals carry no task-detail/card authority, but they ARE conclusions (#369): the caller records them so a late
 * frame cannot resurrect the turn, clears the linked Sending... submission and retires their Stop (`departures`).
 */
export function reconcileHydratedDirectActivities(
    existingMap,
    turnsList,
    chatId,
    concludedIds = null,
    complete = true,
) {
    const activities = computeHydratedDirectActivities(
        existingMap, turnsList, chatId, concludedIds, complete,
    );
    const globallyActiveActivityIds = new Set();
    for (const turn of Array.isArray(turnsList) ? turnsList : []) {
        const activityId = String(turn?.activity_id || '').trim();
        if (activityId) globallyActiveActivityIds.add(activityId);
    }
    const departedManagedTaskIds = [];
    const disappearedManagedTaskIds = [];
    const concludedDirectActivities = [];
    for (const [activityId, entry] of existingMap || []) {
        if (activities.has(activityId)) continue;
        if (concludedIds?.has(activityId)) continue;
        if (String(entry?.kind || '') !== 'managed_task') {
            // A direct/ephemeral row the authoritative snapshot no longer
            // lists is settled: its live final was missed (ephemeral
            // task_done frames never reach the card layer), so the snapshot
            // is the conclusion of record.
            if (!globallyActiveActivityIds.has(activityId)) {
                concludedDirectActivities.push({
                    activityId,
                    clientMessageId: String(entry?.clientMessageId || ''),
                });
            }
            continue;
        }
        departedManagedTaskIds.push(activityId);
        if (globallyActiveActivityIds.has(activityId)) continue;
        disappearedManagedTaskIds.push(activityId);
    }
    return {
        activities,
        departedManagedTaskIds,
        departures: [...departedManagedTaskIds, ...concludedDirectActivities.map(row => row.activityId)],
        disappearedManagedTaskIds,
        concludedDirectActivities,
        globallyActiveActivityIds,
    };
}

/**
 * Card-set durable-truth reconcile (stuck "Working..." card class). A card minted by a replayed frame whose own
 * terminal row never reached this client (lost task_done, lineage-only subagent final re-minting a finished parent)
 * kept its chip on "Working..." forever: every existing terminal path keys on the card's OWN id reaching a snapshot
 * or frame first, and such a card never sets the room's status (the server's work projection does). This selector
 * closes the gap from the card side: given the compact card projection `{id, finished, isSubagent, connected}` and
 * the set of ids the GLOBAL /api/state snapshot confirms live, it returns the mounted unfinished foreground card
 * ids the snapshot does NOT vouch for. Each one is handed to observeMissingManagedTask, whose durable task-detail
 * read finishes the card ONLY on a proven terminal status (`log_events.js::isTerminalTaskDetail`); a 404 or
 * nonterminal detail keeps the id and retries on the next snapshot (owner Q3=A: no timers, no id-shape heuristics,
 * no fabricated terminal).
 *
 * Skipped here: finished cards, detached roots (not part of the reducer's scan), subagent cards (their parent owns
 * the lineage; observe filters them too), reusable slots ('active' — many cycles per id, no single durable result)
 * and the 'chat' fallback group id. Pure for node tests.
 */
export function unconfirmedForegroundCardIds(cards, activeIds) {
    const out = [];
    for (const card of Array.isArray(cards) ? cards : []) {
        const id = String(card?.id || '');
        if (!id || id === 'chat' || REUSABLE_TASK_IDS.has(id)) continue;
        if (card.finished || card.isSubagent || !card.connected) continue;
        if (activeIds?.has(id)) continue;
        out.push(id);
    }
    return out;
}

// В9: the host stamps a typed `ingress_accepted: true` on an owner echo only after the durable chat write, so that
// client_message_id's bubble carries `Input saved` (a tick by its time) — never read or begun. `ingress_pending` keeps that note
// provisional until dispatch is confirmed or the ended host's delivery becomes unknown.
export function markIngressSaved(root, row, bubble = ownerMessageBubble(root, row, 1)) {
    const cmid = String(row?.client_message_id || ''), state = row?.ingress_pending === true ? 'pending' : '';
    if (row?.role !== 'user' || row.declared_author || row.ingress_accepted !== true || !cmid) return false;
    const prior = bubble?.querySelector('[data-ingress-saved]');
    const level = prior?.dataset.ingressSaved;  // `Input saved` and a kept send's delivery doubt are final: only a running host's own fact (dispatched, pending) ends that doubt
    const ended = level === 'unconfirmed' && (row.ingress_dispatched === true || state === 'pending');
    if (!bubble || (prior && !ended && (level !== 'pending' || level === state))) return false;
    const note = Object.assign(document.createElement('div'), { className: 'msg-pending', textContent: tx('Input saved') });
    note.dataset.ingressSaved = state;
    for (const doubt of [prior, bubble.querySelector('[data-ingress-unconfirmed]')]) doubt?.remove();  // the saved row settles a "Send again" doubt
    placeIngressNote(bubble, note);  // the plain saved fact: a quiet tick before the time
    return true;
}

export function resayIngressSaved(root) {
    const words = tx('Input saved', '', { passive: true });
    for (const note of root.querySelectorAll('[data-ingress-saved]')) {
        // A pending copy may carry retry controls. Only the tick and its own text belong to this producer.
        if (!['', 'pending'].includes(note.dataset.ingressSaved)) continue;
        if (note.firstChild?.nodeType === 3 && note.firstChild.data !== words) note.firstChild.data = words;
        if (note.hasAttribute('title') && note.title !== words) note.title = words;
    }
}

// Full narration stays in the timeline, not a mouse-only title.
// How many lines a COLLAPSED card's activity line shows (the CSS clamps say the same: a child 1, a Main portal
// 2); a root card, a helper's card in its place (task_map_face.js) and an expanded card show the whole line (0).
export function collapsedActivityLines(record) {
    const root = record?.root;
    if (!root || record.face || root.dataset?.expanded === '1') return 0;
    if (record.isSubagent || root.dataset?.subagent === '1') return 1;
    return root.dataset?.portal === '1' ? 2 : 0;
}

/** Re-fit the activity line after the card's form changed (expanded, collapsed, bound as a portal). */
export function refitCollapsedActivity(record) {
    const el = record?.activityEl;
    if (!el) return false;
    fitText(el, fullText(el), collapsedActivityLines(record));
    return true;
}

export function renderCollapsedActivity(record, text, activityLead = record?.collapsedActivityLead) {
    if (!record?.activityEl) return false;
    const el = record.activityEl;
    // A child's report names its reader before its words: the label is drawn by CSS from
    // `data-lead`, so the fit below counts its room and a copy of the line keeps only the words.
    const lead = text ? String(activityLead || '') : '';
    const leadChanged = (el.dataset?.lead || '') !== lead;
    if (leadChanged && el.dataset) {
        if (lead) el.dataset.lead = lead;
        else delete el.dataset.lead;
    }
    // A collapsed card's line is cut on a word with a clean ending (never `.…`; text_fit.js).
    const shown = fullText(el);
    const changed = shown !== text || leadChanged || Boolean(el.hasAttribute?.('title'));
    if (shown !== text || leadChanged) fitText(el, text, collapsedActivityLines(record));
    if (el.hasAttribute?.('title')) el.removeAttribute('title');
    return Boolean(changed && el.isConnected);
}

export function readCandidateRemainder(item, detail, ok = true) {
    const paths = ok ? candidateRemainderPaths(detail, item.remainderFact) : null;
    item.fullReadError = paths ? '' : ok
        ? 'The saved file list is unavailable for this observation. Close and reopen this detail to retry.'
        : 'The saved file list could not be loaded. Close and reopen this detail to retry.';
    if (!paths) return null;
    item.remainderPaths = paths;
    item.body = item.fullBody = remainderPreview(item.remainderFact, item.fullRef, true);
    return remainderList(item.remainderFact, paths);
}

const remainderUnknown = fact => fact.state === 'unknown' ? tx('The uncommitted remainder could not be checked.') : '';
function remainderPreview(fact, fullRef, read) {
    const n = fact.paths_omitted;
    const count = read ? (n === 1 ? '{n} recorded file path.' : '{n} recorded file paths.')
        : n === 1 ? '{n} recorded file path is not loaded.' : '{n} recorded file paths are not loaded.';
    return [remainderUnknown(fact), n > 0 ? fmt(count, { n }) : '', read ? '' : tx(fullRef
            ? 'Opening this line reads the saved file list.' : 'The saved file list is unavailable.')]
        .filter(Boolean).join('\n\n');
}

function candidateRemainderPaths(detail, fact) {
    const snapshot = detail?.mutation_evidence?.terminal_candidate_snapshot;
    const exact = fact?.snapshot_at && snapshot?.captured_at === fact.snapshot_at
        && snapshot?.baseline_hash === fact.baseline_hash && Array.isArray(snapshot.surfaces);
    // A newer snapshot never substitutes for the list named by the terminal observation.
    return exact ? snapshot.surfaces.filter(row => Array.isArray(row.uncommitted_paths)).map(row => ({
        root: row.canonical_root, commit: row.base_commit, paths: row.uncommitted_paths,
    })) : Array.isArray(fact?.surfaces) ? fact.surfaces : null;
}
export const candidateRemainderBody = (detail, fact) => remainderList(fact, candidateRemainderPaths(detail, fact));

function remainderList(fact, paths) {
    if (!paths) return null;
    return [remainderUnknown(fact),
        ...paths.filter(row => Array.isArray(row.paths) && row.paths.length).map(row =>
            [fmt('Candidate: {root}', { root: row.root || tx('Saved candidate') }),
                fmt('HEAD: {commit}', { commit: row.commit || tx('unknown') }), '', tx('Files:'), row.paths.join('\n')].join('\n'))]
        .filter(Boolean).join('\n\n');
}

function remainderText({ remainderFact: fact, remainderPaths: paths, fullRef, fullReadError, fetchedFull }, expanded) {
    return expanded && fullReadError ? tx(fullReadError) : (!fetchedFull || expanded ? remainderList(fact, paths) : null)
        ?? remainderPreview(fact, fullRef, Boolean(fetchedFull));
}

export function syncCandidateRemainderItem(record, detail) {
    const fact = detail?.outcome_axes?.execution?.mutation_attribution?.uncommitted_remainder;
    if (!record || !fact) return false;
    const key = `candidate-remainder|${record.groupId}`;
    const index = record.items.findIndex(item => item.dedupeKey === key), previous = record.items[index];
    const same = previous && JSON.stringify(previous.remainderFact) === JSON.stringify(fact);
    const paths = (same && previous.remainderPaths) || candidateRemainderPaths(detail, fact);
    const fullRef = fact.snapshot_at ? String(fact.task_id || detail.task_id || record.groupId) : '';
    const read = Boolean(same && previous.fetchedFull);
    const full = read ? null : remainderList(fact, paths);
    const body = fact.state === 'known' && fact.count === 0 ? '' : read ? remainderPreview(fact, fullRef, true)
        : full ?? remainderPreview(fact, fullRef, false);
    if (!body) {
        if (index < 0) return false;
        record.items.splice(index, 1);
        return true;
    }
    if (same && previous.body === body && paths === previous.remainderPaths) return false;
    const headline = tx('Uncommitted files'), item = { phase: 'info', headline, fullHeadline: headline,
        body, fullBody: body, bodyFormat: 'text', receipt: true, count: 1, ts: '', sourceTs: String(detail.ts || ''),
        dedupeKey: key, lineKey: `candidate-remainder-${String(record.groupId).replace(/[^A-Za-z0-9_-]/g, '-')}`,
        remainderFact: fact, remainderPaths: paths, fullField: 'candidate_remainder', fullRef,
        truncated: read || (full === null && Boolean(fullRef)),
        fetchedFull: same ? previous.fetchedFull : '', fullReadError: same ? previous.fullReadError : '' };
    if (index < 0) record.items.push(item);
    else Object.assign(record.items[index], item);
    return true;
}

// The 15 cost-meta keys shared by both subagent whitelists (the delegation
// trio stays inline in each literal — the wire test scans those literals).
const COST_META_KEYS = [
    'cost_usd', 'accounted_upper_bound_usd', 'accounted_upper_bound_usd_with_children',
    'cost_accounting_status', 'cost_accounting_error', 'cost_final', 'cost_usd_with_children',
    'cost_with_children_partial', 'reserved_usd', 'unresolved_upper_bound_usd',
    'unknown_unmetered', 'non_final_rows', 'cost_presentation', 'cost_custody',
    'ledger_integrity_degraded',
];

const CARD_META_KEYS = [
    ...COST_META_KEYS, 'executor_route', 'requested_executor_route', 'execution_evidence', 'actual_substrate', 'parent_cognitive_route',
    'coordinator_route', 'coordinator_billing', 'coordinator_provenance', 'use_local_model',
    'executor_observation', 'model_execution', 'tool_calls', 'model', 'ts', 'task_attempt', 'initiator', 'continue_requester', 'cancel_origin',
    'delegated_activity', 'outcome_axes', 'delegated_runs_unreconciled', 'task_completion', 'effort_level', 'effort_requested', 'effort_source', 'reasoning', 'place_origin', 'notice',
    'convertible_to_project', 'main_message_sent', 'schedule_report_only', 'schedule_name', 'provenance', 'declared_author', 'refusalExecutor', 'refusalKey', 'stored_history_id',
];
export function cardMetaKeys(src) {
    return Object.fromEntries(CARD_META_KEYS.map((key) => [key, src?.[key]]));
}

/** The root timeline's live and replayed progress share the same notice and voice facts. */
export function rootProgressSummary(msg) {
    return summarizeChatLiveEvent({
        ...cardMetaKeys(msg), type: 'send_message', is_progress: true,
        task_id: msg.task_id, content: msg.content || msg.text || '', lifecycle: msg.lifecycle,
        role: msg.role, system_type: msg.system_type, narration: msg.narration,
        subagent_event: msg.subagent_event, subagent_task_id: msg.subagent_task_id, root_task_id: msg.root_task_id,
        parent_task_id: msg.parent_task_id, delegation_role: msg.delegation_role, subagent_role: msg.subagent_role,
        status: msg.status, result: msg.result, trace_summary: msg.trace_summary, error: msg.error, artifact_status: msg.artifact_status,
    });
}

// the ONE meta-line renderer, fed entirely from record state,
// so a replay batch renders it exactly once per card.
// "updated" names the turn's own last narration in the chat's one time format (formatMsgTime: the
// same words as a bubble's clock), never the host locale's long date.
function updatedTime(record) {
    const time = record.latestActivityRaw ? formatMsgTime(record.latestActivityRaw) : null;
    return time?.short || record.latestActivityTs || '';
}

// An unfinished card always carries a time: its last narration's, else its current attempt's start while its chip is
// not Queued (a portal's worker census row, a child's typed start: task_phase_chip.observeChildStart), else `since` its
// first row. A root card says it in its head beside the chip; a child or a Main portal ends its meta line with it.
function clockLabel(record, started = startTime(record)) {
    if (record.finished) return '';
    const updated = updatedTime(record);
    if (updated) return fmt('updated {time}', { time: updated });
    return started.time ? fmt(started.ran ? 'started {time}' : 'since {time}', started) : '';
}
function startTime(record) {
    const ran = record.phaseEl?.dataset?.phase === 'queued' ? 0 : Number(record.startedAt) || 0, at = ran || Number(record.root?.dataset?.ts) || 0;
    return { ran, time: at > 0 ? formatMsgTime(new Date(at).toISOString())?.short || '' : '' };
}

// The meta line keeps its real ` · ` text separators (a copied line reads as it looks), but each
// separator rides inside the part before it and holds on to that part's last word (a no-break space
// before the dot): a wrapped line may end with a dot, never start with one or keep a dot alone.
const META_SEP_HTML = `<span class="chat-live-meta-sep">${META_PART_SEPARATOR.replace(/^ /, '&nbsp;')}</span>`;
// The dot goes inside the part's last fact when that fact is a plain meta span, so the fact (kept
// whole, as today) carries its dot with it; otherwise it follows the part.
function withTrailingSeparator(part) {
    const lastFact = part.lastIndexOf('<span class="chat-live-meta-text');
    const tail = lastFact >= 0 ? part.slice(lastFact + 1) : '';
    if (lastFact >= 0 && /<\/span>\s*$/.test(part) && !tail.includes('<span') && (tail.match(/<\/span>/g) || []).length === 1) {
        return part.replace(/<\/span>\s*$/, `${META_SEP_HTML}</span>`);
    }
    return part + META_SEP_HTML;
}

export function metaLineHtml(parts) {
    const kept = parts.filter(Boolean);
    return kept.map((part, index) => `<span class="chat-live-meta-part">${index < kept.length - 1
        ? withTrailingSeparator(part) : part}</span>`).join('');
}

/** The author's closing sentence as the card says it, on its line and in Details: the longer shown line where it has one. */
export const closingWords = ({ wakeSummary, wakeLine }) => (wakeSummary && wakeLine?.startsWith(wakeSummary) ? wakeLine : wakeSummary);

function paintLiveFacts(record, rows, kept, retained) {
    const el = ownLiveDetail(record, 'liveFacts');
    if (!el) return false;
    const words = closingWords(record);
    if (words && (record.initiator === 'consciousness' || record.scheduleName || record.causeHeld) && !record.episodeHeadingWords?.includes(words)) rows.unshift(['wake', tr('task.fact.wake_summary', 'In its words'), `<span data-i18n-authored>${escapeHtml(words)}</span>`]);
    return paintCardFactRows(el, rows, kept, retained);
}

/** A model fact as a compact line names it: the model a Claudexor route ran on, not the route's spelling `codex=…`
 *  (Details keep it). */
export const lineModelFact = (fact) => ({ ...fact, model: String(fact?.model || '').replace(/(^|\s)[a-z][\w.-]*=(?=\S)/i, '$1') });

/** The executor and model a card's compact line names, one answer for the line (renderLiveCardMeta) and the subagent map
 *  (task_map.js): its executor chip, whether a harness supervises it, its model execution, its coordinator's words, the
 *  model fact (`requested` for a selection no run has confirmed) and `line`, that fact in the line's own words. */
export function liveCardModel(record, agentModel = record?.agentModel || '') {
    const chip = record.executorChip;
    const supervision = Boolean(chip && harnessPresentation(chip.harness).kind === 'harness');
    const execution = modelExecutionView(record.modelExecution, record.isSubagent);
    const coordinator = compactModel(agentModel, selectionLane(record.requestedExecutor, agentModel, record.coordinator?.route));
    const fact = chip ? executorModelFact(chip, record.requestedExecutor, record.isSubagent && record.finished) : execution && !execution.observed
        ? { model: execution.value } : execution?.model || coordinator ? { model: execution?.model || coordinator } : executorModelFact(null, record.requestedExecutor);
    return { chip, supervision, execution, coordinator, fact, line: chip ? fact : lineModelFact(fact) };
}

export function renderLiveCardMeta(record, { agentModel = record?.agentModel || '', kept, retained } = {}) {
    if (!record?.metaEl) return false;
    // Expandable cards share the evidence row's projection, `≥` included. A portal's live census outranks frozen attempt
    // facts; a census that no longer lists a running work (partial, or gone with the connection) leaves its last count.
    const portal = record.root?.dataset?.portal === '1';
    const census = portal ? record.portalActivity?.tool_calls ?? (record.finished ? null : record.portalCalls) : null;
    const metrics = record.attemptMetrics, toolErrors = attemptToolErrors(record);
    const cardCount = record.toolFold ? record.toolCalls : record.toolsRetried || record.toolsGap ? null : record.toolCalls ?? metrics?.toolCalls;
    const count = Number.isInteger(census) ? census : portal ? metrics?.toolCalls ?? record.toolCalls : cardCount;
    const toolCalls = Number.isInteger(count) ? toolCallWords(count, !portal && count === record.toolCallsAtLeast) : '';
    const n = record.rounds, rounds = Number.isInteger(n) && n >= 0 ? fmt(n === 1 ? '{n} round' : '{n} rounds', { n }) : '';
    const spent = (record.costMeta && Array.isArray(record.costMeta.meta)) ? record.costMeta.meta : [];
    // A Main portal is the collapsed form of a work that lives in its Project room: tool calls · cost · updated, plus the
    // facts that change what the owner may trust. Executor, model and effort details stay on the room's card.
    // A root whose subagent map stands open beside it (task_map.js) says its money in its Details, by its explanation.
    const mapped = !portal && /^(fork|team)$/.test(record.root?.dataset?.taskMap || ''), cost = mapped ? [] : spent;
    // A helper's card that shows in its task's place says how long, how many tokens and how much beside its chip
    // (task_map_face.js), so its line keeps its model as its row on the map names it and what changes trust; the rest, who
    // runs it in full and what this line says elsewhere, is a row of its Details.
    const face = Boolean(record.face);
    // Its external runs, which its chip's line leaves to the map meanwhile, said here while its chip confirms its work.
    const external = (record.runsSaid = mapped ? mappedRuns(record) : '');
    const clock = clockLabel(record);
    // A root card's clock moves whole to its head; a portal and a child keep it last on this line.
    const headClock = ordinaryRoot(record);
    const text = (item) => `<span class="chat-live-meta-text">${escapeHtml(item)}</span>`;
    // The compact line says who ran the work, on what, how long and for how much (DESIGN §5 "A task card's
    // summary outranks its details"). A delegated child names its executor and only the executor's own model
    // evidence (a finished card's never its progress report's), else the model its delegation selected (`requested …`;
    // the request stays in Details when the line says otherwise); any other card the model a usable solve response
    // observed, else its agent model in the lane its selection records, and an unobserved execution in its own words.
    // Effort is the selected leaf's dispatch level, not the nanny's reasoning level or a provider echo
    // (subagent_runtime.resolve_configured_actor_dispatch). Session counters belong to the supervising agent, never the foreign executor.
    const { chip, supervision, execution, coordinator, fact, line: lineModel } = liveCardModel(record, agentModel);
    // Only a session child has a coordinator (DESIGN §5); a root whose own run started one keeps its own model's words.
    const session = Boolean(supervision && record.isSubagent);
    const model = modelText(fact);
    // A key added under Accounts follows its model ("claude-opus-5.5 · Claude credits"); the built-in key adds nothing, nor
    // does a helper's: its card names no local API connection (its dispatch and billing records keep it).
    const keyRoute = chip || record.isSubagent || (execution && !execution.observed) ? '' : execution ? record.modelExecution?.used_model : agentModel;
    const key = connectionLabel(routeConnectionId(keyRoute));
    const updated = record.finished || face ? updatedTime(record) : '', begun = face && !record.finished ? startTime(record) : null;
    const retried = !portal && standardRetryStands(record);
    const settledCall = record.finished && receiptWords(record.modelExecution?.processing);
    const processingDetail = record.processingDetail || (settledCall ? fmt('Last call: {receipt}', { receipt: settledCall }) : '');
    // The executor block is ONE part of this line, joined by the same text separator as the rest: concatenating it left
    // the chip and the first fact touching in a copied line and running together for a screen reader, because only the
    // flex gap separated them.
    const availability = record.historicalUnavailable ? tx('Outcome unavailable')
        : record.historicalUnconfirmed ? tr('task.chip.activity_unconfirmed', 'Activity unconfirmed') : '';
    const html = portal ? metaLineHtml([
        availability,
        !record.finished && record.projectHoldDetail || '',
        record.reviewGateLine || '',  // review_gate_card.js: changes what the owner may trust, so the portal keeps it
        // A settled portal needs no activity clock: its chip states how the work ended and the author's
        // final (with its own end time) arrives as a message.
        toolCalls, ...cost, clock,
    ].filter(Boolean).map(text)) : metaLineHtml([
        chip ? executorIdentityMarkup(chip, { model: fact, face }) : (lineModel.model && !record.lead ? text(key ? `${modelWords(lineModel)} · ${key}` : modelWords(lineModel)) : ''),
        face ? '' : effortChipMarkup(record.effort),
        // A proven repeat on Standard stands with the model in the facts row, live and settled alike (standard_retry.js).
        retried ? `<span class="chat-live-meta-text chat-live-meta-retried">${escapeHtml(retriedOnStandardWords())}</span>` : '',
        ...[
            ...[availability, !record.finished && record.projectHoldDetail, tx(record.historyRetentionProblem), record.reviewGateLine]
                .filter(Boolean).map(text),
            // Under a Done chip the block's own rows name the errors; this line does not repeat them (DESIGN principle 7).
            toolErrors > 0 && !(record.finished && record.phaseEl?.dataset?.phase === 'done')
                ? `<span class="chat-live-meta-text chat-live-meta-error">${escapeHtml(fmt(toolErrors === 1 ? '{n} error' : '{n} errors', { n: toolErrors }))}</span>` : '',
            ...(face ? [] : [
                Number.isFinite(record.durationSec) ? formatLogDuration(record.durationSec) : '',
                external,
                !supervision && count > 0 ? toolCalls : '',
                ...(Array.isArray(record._lastFrameMeta) ? record._lastFrameMeta : []),
                ...cost,
                headClock ? '' : clock,
            ]).filter(Boolean).map(text),
        ].filter(Boolean),
    ]);
    const clockChanged = paintHeadClock(record, headClock ? clock : '');
    const factsChanged = paintLiveFacts(record, portal ? [] : [
        ['executor', tx('Executor'), escapeHtml(executorTitle(chip))],
        // Provenance and billing are recorded facts (chosen_by / coordinator_provenance / coordinator_billing), never
        // inferred here; a session child's coordinator is named here only. A live root's full acting route
        // (source, connection, model, computer) enriches this row without adding a duplicate Model row.
        [session ? 'coordinator' : 'agent-model', session ? tx('Coordinator') : tx('Agent model'), !session && record.leadModelDetail
            ? `<span data-i18n-skip>${escapeHtml(record.leadModelDetail)}</span>`
            : escapeHtml(cardCoordinatorLine(record, chip, session, coordinator))],
        ['requested', tr('task.fact.requested', 'Requested'), escapeHtml(requestedFact(record.requestedExecutor, face && fact.requested ? null : chip, model, record.modelExecution))],
        // A session child's solve response belongs to its coordinator; never label it as the delegated result's model.
        ['execution', session ? (execution?.observed ? tr('task.fact.coordinator_solve', 'Last coordinator solve response') : tr('task.fact.coordinator_execution',
            'Coordinator model execution')) : execution?.label ? tx(execution.label) : tx('Model execution'), execution && (chip || execution.observed) ? escapeHtml(execution.value) : ''],
        ['handover', ...(record.handoverRows?.length ? modelHandoverFact(record.handoverRows, record.isSubagent) : [])],
        ['start', tx('Started by'), record.scheduleName ? `${escapeHtml(tr('task.fact.started_by.schedule', 'Schedule'))} · <span data-i18n-authored>${escapeHtml(record.scheduleName)}</span>` : record.initiator === 'consciousness' ? escapeHtml(tx('Consciousness')) : ''],
        ...(!record.isSubagent && record.originRows || []).map((row, index) => [`origin:${index}`, ...row]),
        ['continue', tx('Continued by'), escapeHtml(record.continueRequester === 'ouroboros' ? 'Ouroboros'
            : record.continueRequester === 'owner' ? tx('You') : record.continueRequester === 'unknown' ? tx('Not recorded') : '')],
        ['effort', tr('task.fact.effort', 'Effort'), face ? effortChipMarkup(record.effort) : ''],
        ['tools', tx('Tool calls'), !supervision && (count === 0 || face && count > 0) ? `${count === record.toolCallsAtLeast ? '≥' : ''}${count}` : ''],
        ['rounds', tx('Rounds'), !supervision && rounds ? escapeHtml(fmt(n === 1 ? '{n} · usable solve response' : '{n} · usable solve responses', { n })) : ''],
        ['supervision', tx('Supervision'), supervision && (rounds || toolCalls) ? escapeHtml(fmt('{counts} (supervising agent; executor session counts are not reported)', { counts: [rounds, toolCalls].filter(Boolean).join(META_PART_SEPARATOR) })) : ''],
        ['updated', updated || !begun ? tx('Updated') : begun.ran ? tr('task.fact.started', 'Started') : tr('task.fact.since', 'Since'),
            escapeHtml(updated || begun?.time || '')],
        // Its tier and what its newest call was asked, sent and served as (card_model.js; CLIENT_CONTRACT works[].processing).
        // A settled card keeps its last call from the ending's own receipt, whether or not the repeat was said (`model_execution.processing`).
        ['processing', tx('Processing'), processingDetail ? `<span data-i18n-skip>${escapeHtml(processingDetail)}</span>` : ''],
        // What the face's mark means (standard_retry.js): one call of the work, a search too and not necessarily the last one
        // the Processing row holds, said once the server proved it and never read from that receipt. The copy claims no
        // success and no charge: the provider refused the requested tier before generation and the call ran again on Standard.
        ['retry', tr('task.fact.retried', 'Retry'), retried ? escapeHtml(tr('task.fact.retried_standard',
            'A call in this work (possibly a web search) was retried on Standard after the provider refused the requested tier before generation.')) : ''],
        ['cost', tr('task.fact.cost', 'Cost'), (mapped || face) && spent.length ? escapeHtml(spent.join(META_PART_SEPARATOR)) : ''],
        ...(record.costBreakdownRows || []).map((row, index) => [`breakdown:${index}`, ...row]),
    ], kept, retained);
    const detailChanged = paintLiveDetail(record, 'liveCostDetail', String(record.costMeta?.detail || ''));
    const lineChanged = paintCardFactMarkup(record.metaEl, html, { kept, retained });
    signalStandardRetry(record, retried && !record.isSubagent);
    record.face?.paint();
    return (lineChanged || detailChanged || factsChanged || clockChanged) && Boolean(record.metaEl.isConnected);
}

// The head's clock (`data-live-when`, beside the chip): written only on change, hidden while it says nothing.
function paintHeadClock(record, text) {
    const el = record.summaryButtonEl?.querySelector?.('[data-live-when]');
    if (!el || (el.textContent === text && el.hidden === !text)) return false;
    el.textContent = text;
    el.hidden = !text;
    return true;
}

// A root card's name stands on its own line under its status row. A child docks its name in its identity row after the
// chip's own group (found as that group, never as the chip's parent) and its Reviews door in its foot before its controls
// (DESIGN "Reviews inside task cards"): the same nodes move, never copies, the words selected and keyboard kept (chat.js).
// While its card is the face of its task's (task_map_face.js) its name stands on its own line, as the root's does.
export function dockChildParts(record) {
    if (!record?.isSubagent) return;
    const door = record.reviewSummaryEl, end = ownFootEnd(record), title = record.titleEl;
    const main = record.summaryButtonEl?.querySelector?.('.chat-live-summary-main'), named = record.face?.name;  // a face's own line for it
    const moves = main && title && title.parentElement !== (named || main.parentElement);
    const saved = moves && title.isConnected ? keepSelection(title.ownerDocument) : null;
    if (moves) { if (named) named.prepend(title); else main.after(title); if (saved) restoreSelection(title.ownerDocument, title, saved); }
    if (door && end && door.parentElement !== end) end.prepend(door);
}

// The row lives at the end of the card's own foot: a root's beside its meta line, right-docked, and under it
// when the two do not fit; a child's and a portal's under the meta line, after the child's docked Reviews door
// or the portal's Project reference. The projection reads only that card's own controls.
export function ensureLiveActionsEl(record) {
    if (!record?.root || record.root.dataset.projectCreated === '1') return null;
    let actions = ownLiveActionsEl(record);
    if (!actions) {
        actions = document.createElement('div');
        actions.className = 'chat-live-actions';
        const end = ownFootEnd(record);
        // The row lives in the card's own foot; without one it stands in the card's own root,
        // before the card's OWN timeline — never before a child's.
        const container = end || record.root;
        const anchor = !end && record.timelineEl?.parentElement === record.root ? record.timelineEl : null;
        container.insertBefore(actions, anchor);
    }
    return actions;
}
