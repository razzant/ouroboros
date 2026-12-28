import { escapeHtmlAttr, isoMicros } from './utils.js';
import { fmt, tr, withPassiveLookups } from './i18n.js';
import { bindCompactMarkdown, destroyChatMarkdown, enhanceChatMarkdown, mountChatMarkdown, resayMarkdownChrome } from './chat_markdown.js';
import { clearReloadParams } from './layers.js';
import { fluentIcon } from './page_icons.js';
import { bindScrollFade } from './scroll_fade.js';
import { createRoomHeader, roomBarHtml } from './chat_header.js';
import { createChatStatus, paintLatestButton, refreshLatestLabels } from './chat_status.js';
import { placeRoomEdges, ROOM_EDGE_HTML, watchRoomEdges } from './page_header.js';
import { pageLabel } from './pages.js';
import { placeNoticesSoon, showToast } from './toast.js';
import { roomCovered, roomNotice, watchRoomCover } from './room_notice.js';
import { anchorCard, bindLiveChildAnswer, childCardRow, childLineKey, createCardEvidence, createChildBubbles, isChildAnswer, lineReplyFields, childRowPlacement, placedCardRow, createPlacedCardAnchors, replayConcludesTask, takeChildAnswer } from './chat_row_placement.js';
import { appendProjectRow, openAnswerAt, PROJECT_ROW_TYPES, refreshProjectAnswerFold, resayProjectAnswerChrome } from './project_answer.js';
import { resayProjectReferences } from './project_reference.js';
import { createWorkPortals, isPortal, reconcilePortalNotes } from './work_portal.js';
import { createTaskEpisodes, episodeHead, hasCardReadingContent, namedFacts, workTitle } from './task_episodes.js';
import { resaySwarmLabels, syncSwarmReceipt } from './swarm_presentation.js';
import { syncCostBreakdown } from './cost_breakdown_presentation.js';
import { createChatMedia, showTaskIncidentToast } from './chat_media.js';
import { createTextBubbles } from './chat_text_bubble.js';
import { endLetters, letterRow } from './peer_letter_card.js';
import { noticeLine } from './host_notice_text.js';
import { createCatchUp, createHeldAdmission, createLookAway, createRoomHistoryReturn, roomToolGaps } from './room_retire.js';
import { createChatPreview, createRoomProfileLifecycle } from './chat_preview.js';
import { createUnconfirmedSends } from './chat_attachments.js';
import { ownerCommand } from './owner_commands.js';
import { createOwnerSendReceipts } from './chat_send_receipts.js';
import { createChatDecision } from './chat_decision.js';
import { resayDecisionNotices } from './question_presentation.js';
import { createRoomWork } from './room_work.js';
import { SERVER_ANSWERS_EVENT } from './ws.js';
import { disposeCardModel, followCardCatalogue, paintCardModel, resayCardModel } from './card_model.js';
import { applyCardWorkViews, cardControls, changedOffers, emptyWorkState, memberActivityEvidenced, memberOffer, noteControlQueue, promoteChildCard, reconcileWorkState, resayCardWorkView, resayWorkControls, syncCardControls } from './work_status.js';
import { closeWindowPreviews, disposeWindowPreview, followWindowPreviews, resayWindowPreview } from './window_preview.js';
import { createMainWaiting } from './main_waiting.js';
import { createHostStart } from './host_starting_status.js';
import { createModelWaitController, isModelWaitReference } from './model_wait.js';
import { acceptLiveFrame, applyCardEnding, attemptOf, childFailureLine, childLifecycleWriter, SUBAGENT_LIFECYCLE_EVENTS, reconcileFailedChildDetail, cardDetailReader, cardMetricFacts, closingLine, foldCardMetrics, grantStop, hydrateOpenSettledChild, hydrateRevealedCard, hydrateRevealedChildren, lateEnding, markBusy, newerSince, noteCardGap, noteCardLane, noteHandoverAttempt, outlivesStop, owesToolProof, readCardDetail, readLineFull, readMissingCardDetail, refreshSettledCardDetail, releaseStop, replayedTerminalRecords, revokeStop, scopeQualifies, syncClosingSentence, syncSettledItems, terminalChildFrame } from './settled_card.js';
import { createChildLineage, tellQuietHelper } from './child_lineage.js';
import { endWords, executorWords, hearHelper } from './helper_words.js';
import { noteRun } from './helper_facts.js';
import { noteStep, readSteps } from './tool_steps.js';
import { createQuietCards, noteOrigin, noteQuiet, paintOrigin, quietFacts, resayOrigin } from './task_origin.js';
import { createChatReadingPosition } from './chat_reading_position.js';
import { createRowSleep } from './chat_row_sleep.js';
import { onRefit } from './text_fit.js';
import { createChatHistoryPager, historyCoverage, historyIslandAtEdge } from './chat_history.js';
import { createProjectReadReceipt, isAtNewestMessage, newestMessageOffset, readBand } from './project_read_state.js';
import { createSharedReadTracker } from './read_ahead.js';
import { createReplayKeys, findPriorBubble, holdsHistory, indexHistoryNodes, messageIdentity, priorHistoryBubble, mergeHistoricalTimelineItem, historyNodeIsProtected, historyRowIds, historyStamps, stampHistoryNode, stampVersion, reconcileAuthoredHeadline, resayAuthoredHeadline, classifyHistoryStamps, releaseLines, retireHistoryNodes, addressedBubble, isRoutingAck, owesFullRead } from './chat_history_replay.js';
import { apiClient, apiFetch, fetchTaskDetailStrict, isStoreMigrating } from './api_client.js';
import { readStateSnapshot } from './state_snapshots.js';
import { syncHistoryRetentionItem } from './history_retention.js';
import {
    getLogTaskGroupId,
    isChatProgressCompanion,
    isGroupedTaskEvent,
    isTerminalTaskDetail,
    lateOutcomeIsCurrent,
    normalizeLogTs,
    ownerHurryProjection,
    summarizeChatLiveEvent,
    taskCancelPending,
    taskPresentation,
    taskSoftStopPending,
    taskDoneIsTerminal,
    taskTerminalSummary,
    taskTerminalPhase,
    toldNobody,
} from './log_events.js';
import { admissionRefusalRow, cardExecutorChip, keepStickyExecutorChip } from './executor_card_facts.js';
import {
    ACTION_FINALIZE,
    REUSABLE_TASK_IDS,
    cancelRunEligibility,
    requestStop,
} from './task_control_menu.js';
import { composerMarkup, createComposer } from './composer.js';
import { composerHeightAtRest, syncShortRoom } from './composer_fold.js';
import { mountEmptyChatWelcome } from './welcome_preference.js';
import { createChatReplies } from './chat_reply.js';
import { createHistoryReveal, protectedHistoryRows } from './chat_history_reveal.js';
import { createChatRowMenu } from './chat_row_menu.js';
import { clearTransientRoutingAnnotations } from './routing_receipt.js';
import { createRowReceipts } from './chat_row_receipts.js';
import { attestedOutcome, takeExecution } from './standard_retry.js';
import {
    captureLiveCardPhaseState,
    censusTaskFacts,
    desiredLiveCardPhase,
    frameObservesPhase,
    markCancelPending,
    markOwnerHurry,
    observeChildPhase,
    replayTerminalPhase,
    resayLiveCardPhase,
    setLiveCardPhase,
    setHistoricalUnavailable,
    setHistoricalUnconfirmed,
    syncParkedPhase,
    updateLiveCardCount,
} from './task_phase_chip.js';
import {
    classifyReviewLifecycle,
    classifyReviewLifecyclePointer,
    createReviewPresentationController,
    createReviewHydrator,
    reviewReferenceFromRow,
    reviewGroupFromHistoryRow,
    reviewGroupsFromTaskDetail,
    resayReviewAnchor, setReviewAnchor,
} from './review_presentation.js';
import {
    applyEarlierChildLine,
    captureLiveCardProjection,
    captureReplayPresentation,
    createHistoryResyncScheduler,
    createHistoryControls,
    createLiveCardBound,
    createLiveCardTimelineRenderer,
    createTimelineAnchors,
    insertTimelineNode,
    liveCardProjectionChanged,
    keepSelection,
    releaseTimelineLine,
    replayedEvidenceTs,
    resayTerminalActivity,
    syncLiveCardToggle,
    syncOutcomeActivity,
    timelineScroll,
    updateLiveTimelineItem,
    childProgressKey,
    upsertToolFoldRow,
} from './chat_render_batch.js';
import { batch, measure } from './layout_batch.js';
import { nextRevisionOrder } from './chat_timeline_order.js';
import { createTaskMaps, keepKeyboard } from './task_map.js';
import { archiveDoor } from './room_archive.js';
import { placeToolDiagnostic, placeReplayedEvidence } from './verification_presentation.js';
import {
    boundActivityPreview,
    authoredLine,
    authoredTitle,
    buildTimelineItemHtml,
    chatLogThreadAccepts,
    chatMediaMessageKey,
    chatThreadAccepts,
    clearStickyCardState,
    documentMessageKey,
    durableChatMediaUrl,
    formatMsgTime,
    getOrCreateChatSessionId,
    isForegroundLiveCard,
    noteObservedEnding,
    observedCauseOf,
    isReplayEvidenceRow,
    isTerminalTaskPhase,
    bindLiveCardTimeline,
    subagentRole,
    mergeStickyCostMeta,
    applyToolObservation,
    noteToolHostMetrics,
    toolEvidenceView,
    projectCollapsedActivity,
    positiveTaskTerminalFact,
    unkeyedFrameEndsTurn,
    stampNodeTimestamp,
    reconcileHydratedDirectActivities,
    restartNoticeText,
    senderLabel,
    taskCostProjection,
    unconfirmedForegroundCardIds,
    withTaskCostMeta,
    applyHistoricalModelExecution,
    rootProgressSummary,
    renderCollapsedActivity,
    syncCandidateRemainderItem,
    renderLiveCardMeta as renderCardMeta,
    ensureLiveActionsEl,
    dockChildParts,
    cardRowEvidenceRef,
    createSubagentCardSummarizer,
    refitCollapsedActivity,
    LIVE_CHEVRON as CHEVRON,
    resayIngressSaved,
    resayLiveCard,
} from './chat_activity.js';

export { createChatInstance as initChat };

const taskKey = (value) => String(value || '').trim();

export function createChatInstance({
    ws, state, openSettings, openDashboardTab,
    stateSnapshots,
    chatId = 1, projectId = '', idPrefix = 'chat', mountEl = null,
    asPanel = false, title = pageLabel('chat'),
    // app.js signal "a project panel is opening right now" — Main
    // defers its first hydration to it (bounded by an unconditional deadline).
    isProjectOpening = null,
    onHistoryRetry = null,
    onNavigate, onReadingLatest, revealQuotedSource, isReadExposed = () => true,
}) {
    const container = mountEl || document.getElementById('content');
    const chatSessionId = getOrCreateChatSessionId(sessionStorage, globalThis.crypto);
    const isMain = chatId === 1;
    const roomProfile = createRoomProfileLifecycle({
        ws, doc: document, chatId, isMain, isProjectOpening,
        isDestroyed: () => destroyed, isLeaving: () => leaving,
        readHistory: args => apiClient.chatHistory(args), nextReadVersion: newest => catchUp.stampRead(newest),
        syncHistory, loadPreferences: () => apiClient.uiPreferences(),
        onPreferences: applyUiPreferences,
        getPreview: () => preview, reconcileSavedSends, kept: () => unconfirmed,
        onPreviewShown: () => { updateMessagesPadding(); reading.followAfterLayout(true); },
    });
    const { storeKey, foreignProfile, fetchHistory, awaitInitialHydration } = roomProfile;

    const page = document.createElement('div');
    page.id = asPanel ? `panel-${idPrefix}` : 'page-chat';
    page.className = asPanel ? 'chat-instance-panel' : 'page active';
    page.innerHTML = `
        ${roomBarHtml({ asPanel, title })}
        <div id="chat-messages"></div>
        <div id="chat-input-area">${ROOM_EDGE_HTML}
            <div class="chat-input-wrap">
                <button class="chat-scroll-bottom-btn ui-hit-area" id="chat-scroll-bottom" type="button" aria-label="Scroll to latest message" title="Scroll to latest message">
                    ${fluentIcon('arrow-down', 16, 'regular')}
                    <span class="chat-scroll-activity-dot" aria-hidden="true" hidden></span>
                </button>
                ${composerMarkup()}
            </div>
        </div>
    `;
    if (idPrefix !== 'chat') {
        // Namespace ids; mirror classes retain the shared composer styling.
        page.querySelectorAll('[id]').forEach((el) => {
            if (el.id.startsWith('chat-')) {
                el.classList.add(el.id);
                el.id = idPrefix + '-' + el.id.slice(5);
            }
        });
    }
    container.appendChild(page);
    // ↓ latest stands on the capsule line, at its right end (style.css .chat-scroll-bottom-btn).
    page.querySelector('.chat-toolbar-row')?.append(page.querySelector('.chat-scroll-bottom-btn'));

    const byId = (suffix) => page.querySelector(`[id="${idPrefix}-${suffix}"]`);
    const messagesDiv = byId('messages');
    const input = byId('input');
    const inputArea = byId('input-area');
    const statusBadge = byId('status');
    const focusPanel = asPanel ? container.closest?.('.project-panel') : null;
    const pageHeader = page.querySelector('.chat-page-header') || (asPanel ? focusPanel?.querySelector?.('.project-panel-bar') : null);
    const scrollBottomBtn = byId('scroll-bottom');
    const scrollActivityDot = scrollBottomBtn?.querySelector('.chat-scroll-activity-dot');
    let nestedSubagentsExpanded = false;
    let _remoteActivityDepth = 0;
    // Wire the composer after the feed, Main’s header after its status.
    let composer = null, header = null;

    // Destroyed instances ignore late async work and animation frames.
    let destroyed = false;
    // destroy() releases every socket subscription; a receipt binds its next frame.
    const wsDisposers = [];
    let rowReceipts = null;
    const onWs = (event, fn) => wsDisposers.push(ws.on(event, msg => fn(rowReceipts?.complete(msg) ?? msg)));
    const wsUp = () => ws.isConnected?.() !== false;
    const replies = createChatReplies({ chatId, feed: messagesDiv, input, composerArea: inputArea, key: storeKey('ouro_chat_reply'),
        reading: () => reading, onDomWrite: withStableViewport, history: () => historyReveal,
        kin: id => [workState.episodes.get(id)?.work_id, ...episodes.chainOf(id)], retained: () => self?.keptRanges,
        onAdopt: node => rowMenu.refresh(node),
        navigate: revealQuotedSource, present: () => !destroyed && isInstanceVisible(), onDraftChange: () => composer?.invalidateDraft() });
    const chatMedia = createChatMedia({
        durableChatMediaUrl,
        formatMsgTime,
        insertMessageNode,
        senderLabel,
        stampNodeTimestamp,
        onDomWrite: withStableViewport,
        replies, composer: () => composer, knownReceipt: row => rowReceipts?.knownReceipt(row),
        retainedRanges: () => self?.keptRanges,
        afterRelease: () => rowReceipts?.interactionReleased(),
        reconcileMedia: row => rowReceipts?.mediaDrawn(row),
        removeMessageNode: releaseMessageNode,
    });
    const liveCardRecords = new Map();
    let historyEndings;
    const toolGaps = roomToolGaps(ws, liveCardRecords, noteCardGap, withStableViewport, owesToolProof, () => activeDirectActivities);
    // A text row as its bubble and doors (chat_text_bubble.js); addMessage keeps its identity and its place.
    const drawTextBubble = createTextBubbles({ chatMedia, replies, feed: messagesDiv, isMain, ownProjectId: projectId,
        onDomWrite: withStableViewport, enhanceMarkdown: enhanceMountedMarkdown, cards: liveCardRecords, cardShown: blockVisible,
        kept: () => self?.keptRanges });
    const mainWaiting = isMain ? createMainWaiting({ page, messagesDiv, insertMessageNode, stampNodeTimestamp,
        openSettings, refresh: refreshHeaderControlState, mutate: withStableViewport,
        decision: () => chatDecision, revealQuestion: (...a) => revealQuestion(...a), reading: () => reading, noticeVisible: () => historyVisible(),
        cardWaits: () => modelWaits, online: wsUp, surface: node => taskMaps.surface(node) }) : null;
    const chatDecision = createChatDecision({
        apiFetch, feed: messagesDiv,
        frameNode: chatMedia.bubbleFrameNode,
        renderMaterial: chatMedia.buildDocumentBubble,
        releaseMaterials: chatMedia.release,
        mountMarkdown: (host, text) => mountChatMarkdown(host, text, { rowLinks: true }),
        enhanceMarkdown: enhanceMountedMarkdown,
        showToast,
        fetchDetail: fetchTaskDetailStrict, foreignProfile,
        onDomWrite: withStableViewport, reading: () => reading,
        isMain, chatId, projectId,
        insertMessageNode,
        onQuestionsChanged: mainWaiting?.refresh,
        // A settled Main question mirror leaves through the ordinary retirement path.
        removeMessageNode: (node) => withStableViewport(() => { releaseMessageNode(node); return true; },
            { excludeAnchorNode: node }),
        focusAfterRemoval: () => input?.focus?.({ preventScroll: true }),
        stampReply: (bubble, row) => replies.stamp(bubble, row),
    });

    // Attachment retry keeps its send ID across a tab reload.
    const unconfirmed = createUnconfirmedSends({ send: (frame, options) => ws.send(frame, options),
        root: () => messagesDiv, onDomWrite: withStableViewport, showToast, compose: (...args) => composer?.prepareNewMessage(...args),
        onGivenUp: (id) => { composer?.releaseNewWork(id); if (pendingSubmissions.delete(id)) syncChatStatus(); },
        onSentAgain: () => syncChatStatus(),
        // Remove expired copies and their keys so a later delivery can draw again.
        release: node => withStableViewport(() => (seenMessageKeys.delete(node.dataset.messageKey), releaseMessageNode(node), true),
            { excludeAnchorNode: node }),
        storage: sessionStorage, storageKey: storeKey('ouro_chat_unconfirmed') });

    let _syncPass1Active = false;
    let replayOrder;  // api_client.js readOrder; 0 for replay without a dispatch stamp
    const isReplayActive = () => replayOrder != null;
    let _historyRow = null;
    let _historyAppending = false;
    let historyInsertions = null;
    // During a page replay, the keys its mounted bubbles carry (createReplayKeys)...
    let replayKeys = null;
    // ...and the selection as the reader left it: every mounted row the page moves keeps it (one read per page, not
    // per move: in Chromium a selection read lays the page out).
    let replaySelection = null;
    let localeSelection = null;
    function noteBubbleKeys(node) { replayKeys?.note(node); }

    const seenMessageKeys = new Set();
    const messageKeyOrder = [];
    // A source read has painted the room (the saved preview never counts).
    let historyLoaded = false;
    let historySyncPromise = null;
    let lastHistorySyncSucceeded = false;
    const coverageCurrent = () => lastHistorySyncSucceeded && !catchUp.owed;
    // One derived physical coverage/status for the mounted reading window.
    let historyWindow = null;
    let _hasNewActivity = false;
    // A room leaving the screen or away (room_retire.js): not shown, not read; `outageAway`: the sends a disconnect doubted.
    let leaving = false;
    let visit = 0, historyReadAbort = null, outageAway = null;
    const roomVisit = () => { const at = visit; return () => !destroyed && !leaving && at === visit; };
    const isInstanceVisible = () => !leaving && Boolean(messagesDiv) && messagesDiv.offsetParent !== null && !document.hidden;
    // A visible but unfocused window can paint arrivals without crediting reads.
    const attended = () => isInstanceVisible() && document.hasFocus?.() !== false;
    const isProtected = (node) => historyNodeIsProtected(node, messagesDiv);
    const LIVE_CARD_CAP = 200;
    const liveCardBound = createLiveCardBound(LIVE_CARD_CAP);
    // A map jump takes the reading place until ↓ follows again.
    const taskMaps = createTaskMaps({ records: liveCardRecords, write: withStableViewport, hydrate: hydrateCardReviews,
        claim: () => { reading.cancel(); reading.stick = false; }, disclose: (r) => { discloseLiveCard(r); hydrateShownDetails(r); },
        surface: replies.surface, agentModel: r => r.isSubagent ? subagentChildParents.get(r.groupId)?.model : r.agentModel,
        teamOf: id => lineage.teamOf(id), feed: messagesDiv,
        onFaceOpen: r => { requestAnimationFrame(() => mainWaiting?.refresh());  // what the root's words ask went with them, or is back
            if (r && !lineage.teamOf(r.groupId).length) void readSteps(r); } });  // a lead's log holds its helpers' calls
    // The server's work projection (work_status.js), re-read on facts only.
    let roomWork = null, workState = emptyWorkState();
    const held = createHeldAdmission({ feed: messagesDiv, chatId, thread: m => isMyThread(m), stored: durableChatMediaUrl, census: refreshHeaderControlState,
        showsQuestion: chatDecision.showsQuestion, learnQuestion: chatDecision.applyQuizStateFrame, routingSend, foreign: foreignProfile, outcome: (m, user) => ownerSends.outcome(m, user),
        row: (m, seen) => portals.rememberHeldBinding(m, seen),
        log: (m, seen) => m.data.type === 'owner_continue_admitted' ? portals.keepsContinue(m.data, seen)
            : isMain && m.data.type === 'task_outcome_updated' && isPortal(liveCardRecords.get(m.data.task_id)) || isMyLogThread(m) });
    const { reread } = held;
    const modelWaits = createModelWaitController({
        chatId,
        getRecord: (id, create = true) => (create ? getLiveCardRecord(id) : liveCardRecords.get(id)),
        openSettings, onDomWrite: withStableViewport, notify: showToast,
        onChange: (id) => { ensureLiveCardVisible(liveCardRecords.get(id)); syncChatStatus(); mainWaiting?.refresh(id); },
    });
    const cardRowAnchors = createPlacedCardAnchors({ repaint: record => renderLiveCardTimeline(record),
        updateCount: updateLiveCardCount, withStableViewport, get: (id, own, card = liveCardRecords.get(id)) => own && isPortal(card) ? undefined : card,
        mint: (msg, id) => (learnSubagentLineage(msg), getLiveCardRecord(id)),
        leaveFallback: msg => { const old = childBubbles.fallback(msg); return !old?.isConnected || leaveBubble(msg, old); },
        show: (record, ts) => { reanchorTaskCard(record, ts); ensureLiveCardVisible(record); },
        watchPending: (record, key) => rowReceipts?.cardPending(record, key),
        observeCancel: (id, msg) => !isReplayActive() && markTaskCancelable(id, attemptOf(msg)),
        readReviews: hydrateCardReviews, syncHistory: () => scheduleHistorySync('settled') });
    const attachCardRow = cardRowAnchors.attach;
    // Drop the node and facts, except when reusing the card slot.
    function forgetLiveCard(id) {
        disposeLiveCard(id);
        lineage.forget(id);
        for (const facts of [explicitCardExpansion, reviewDisclosureByTask, historicalTerminals]) facts.delete(id);
    }
    function disposeLiveCard(id) {
        modelWaits.forget(id);
        const record = liveCardRecords.get(id);
        record?.timelineDispose?.();
        if (record) { rowReceipts?.releaseCard(record); releaseTimeline(record); }
        record?.reviewController?.destroy();
        if (record) reviewHydrator.invalidateApplied(id);
        record?.regions?.forEach((dispose) => dispose());
        const kept = episodes.release(record);
        if (record) { disposeCardModel(record); disposeWindowPreview(record); taskMaps.release(record); }
        if (record?.episodeDisclosure) releaseMessageNode(record.episodeDisclosure);
        if (record?.root) releaseMessageNode(record.root);
        cardRowAnchors.forget(record);
        liveCardRecords.delete(id);
        if (!destroyed) kept?.();
    }
    // Track live-card subscription marks until destroy().
    const unfollowCatalogue = followCardCatalogue({ records: liveCardRecords, viewport: withStableViewport });
    const markReviewAnchor = (r, on = false) => setReviewAnchor(r, on, setLiveCardPhase);
    const explicitCardExpansion = new Map();
    const reviewDisclosureByTask = new Map();
    const reviewHydrator = createReviewHydrator({
        fetchDetail: cardDetailReader(liveCardRecords, fetchTaskDetailStrict),
        onSettled: () => !destroyed && reading.position(),
        applyDetail: (id, d) => !destroyed && attachTaskDetailReviews(id, d, true, activeDirectActivities.has(id)),
        onState: (id, s) => !destroyed
            && (liveCardRecords.get(id)?.reviewController?.setHydrateStatus?.(s) ?? false),
    });
    // Buffer task_named frames that precede their card.
    const pendingSuggestedNames = new Map();
    // Server-confirmed direct/managed activities.
    const activeDirectActivities = new Map();
    // Local user submissions awaiting server confirmation.
    const pendingSubmissions = new Map();
    const hostStart = createHostStart(); // В9 readiness and boot phases; a disconnect and a reconnect forget both
    // Bounded conclusions retain known outcomes for later cards; reusable slots clear on settlement.
    const concludedDirectActivities = new Map();
    const CONCLUDED_ACTIVITY_LEDGER_MAX = 200;
    // Queue-loss candidates and single-flight detail reads.
    const missingManagedTaskIds = new Set();
    const managedTaskDetailReads = new Set();

    function recordConcludedActivity(activityId, phase = '') {
        const aid = taskKey(activityId);
        if (!aid) return;
        missingManagedTaskIds.delete(aid);
        phase ||= concludedDirectActivities.get(aid) || '';
        concludedDirectActivities.delete(aid);
        concludedDirectActivities.set(aid, phase);
        while (concludedDirectActivities.size > CONCLUDED_ACTIVITY_LEDGER_MAX) {
            concludedDirectActivities.delete(concludedDirectActivities.keys().next().value);
        }
    }
    function recordTerminalActivity(taskId, phase = '') {
        const id = taskKey(taskId);
        if (!id) return;
        activeDirectActivities.delete(id);
        missingManagedTaskIds.delete(id);
        if (REUSABLE_TASK_IDS.has(id)) concludedDirectActivities.delete(id);
        else recordConcludedActivity(id, phase);
        settleTerminalRootChildren(id);
    }
    // A stored row's ts is its creation, not its receipt.
    const settleChildFrom = (id, d, enrichChildOutput) => isTerminalTaskDetail(d) && withStableViewport(() =>
        routeSubagentTerminalToCard(id, { ...d, task_id: id, ts: d.updated_at || d.ts, enrichChildOutput }, true));
    function readManagedChild(id, record, take) {
        managedTaskDetailReads.add(id);
        readCardDetail(record).then(take).catch(() => {}).finally(() => managedTaskDetailReads.delete(id));
    }
    // A terminal root reads each open descendant once; only proven child terminality changes its state (#300).
    function settleTerminalRootChildren(rootId) {
        for (const [childId, info] of subagentChildParents) {
            if (info.parentId !== rootId) continue;
            settleTerminalRootChildren(childId);
            const record = liveCardRecords.get(childId);
            if (!record || record.finished || record.managedDetail?.current() || managedTaskDetailReads.has(childId)) continue;
            readManagedChild(childId, record, detail => {
                if (!destroyed && !leaving) settleChildFrom(childId, detail);
            });
        }
    }
    // Root census rows omit children; complete work membership can admit their own result read before the root ends.
    // Unknown/nonterminal replies retry on the next refresh; a confirmed 404 waits for new card evidence or reconnect.
    function settleAbsentChildren(snapshotRequestedAt) {
        for (const [childId, record] of liveCardRecords) {
            if (!record.isSubagent || record.finished || !record.root?.isConnected) continue;
            if (workState.members.has(childId)) {
                record.childDetailRead = undefined;
                if (record.historicalUnavailable
                        || (record.historicalUnconfirmed && memberActivityEvidenced(workState.memberStates?.get(childId)))) withStableViewport(() => {
                    setHistoricalUnavailable(record, false);
                    renderLiveCardMeta(record);
                    return true;
                });
                continue;
            }
            const observedAt = record.lastLiveObservedAt || 0;
            const updates = record.updates;
            if (!workState.complete || observedAt >= snapshotRequestedAt
                    || (record.childDetailRead?.missing && record.childDetailRead.updates === updates)
                    || record.managedDetail?.current() || managedTaskDetailReads.has(childId)
                    || !subagentChildParents.has(childId)) continue;
            // Queue departure and membership share this read; keep the visible hold
            // until actual recovery or terminal evidence, not just absence.
            record.projectHoldQueued = false;
            const observation = record.childDetailRead = { updates };
            readManagedChild(childId, record, detail => {
                if (!record.alive() || !wsUp() || !workState.complete || record.finished
                        || workState.members.has(childId) || record.updates !== updates
                        || record.childDetailRead !== observation) return;
                if (detail === null) {
                    observation.missing = true;
                    withStableViewport(() => settleMissingTaskRecord(record));
                } else settleChildFrom(childId, detail);
            });
        }
    }
    let activeLiveGroupId = '';
    const { mountTyping, seedStatus, syncChatStatus, retranslateStatus, updateRoomWork, withHistoryRoomUpdate, typingVisible,
        historyUpdating, noteHistoryActivity, measureTimelinePin } = createChatStatus({ statusBadge, ws, hostStart,
        workState: () => workState, liveCardRecords, pendingSubmissions, catchingUp: () => catchUp.active,
        isAway: () => leaving, withStableViewport, paintRoomWork: () => roomWork?.update() });
    // A return's or reconnect's read: status once out past its bound, ↓ Retry once it ends unconfirmed (shown only,
    // as a hidden feed reads as at its end).
    const catchUp = createCatchUp(() => { syncChatStatus(); if (!historyUpdating() && isInstanceVisible()) updateScrollButton(); }, 300, pendingSubmissions,
        () => ({ chatId, sessionId: chatSessionId, localOwnerRow: ownerSends.local }));
    const roomReturn = createRoomHistoryReturn({ ws, connected: wsUp, isHidden: () => document.hidden, catchUp,
        toolGaps, profile: roomProfile, visit: roomVisit, succeeded: () => lastHistorySyncSucceeded && !historyWindow?.failed, inFlight: () => historySyncPromise,
        read: args => historyPager.read(args), whenIdle: () => historyPager.whenIdle() });
    const { unopened, canRead: canReadLive } = roomReturn;
    let pendingRestartNotice = '';
    try {
        pendingRestartNotice = restartNoticeText(new URL(window.location.href).searchParams.get('_ouro_reason') || '');
    } catch {}
    function rememberMessageKey(key) {
        if (!key || seenMessageKeys.has(key)) return;
        seenMessageKeys.add(key);
        messageKeyOrder.push(key);
        if (messageKeyOrder.length > 2000) {
            const oldest = messageKeyOrder.shift();
            if (oldest) seenMessageKeys.delete(oldest);
        }
    }

    function syncHeaderControlState(data) {
        composer?.syncState(data);
        header?.update(data);
    }

    // Main portals and Project episodes share this card registry.
    const portals = createWorkPortals({ isMain, chatId, feed: messagesDiv, records: liveCardRecords, onDomWrite: withStableViewport,
        isConnected: wsUp, onConverted: () => composer?.signalFreed(), remember: rememberMessageKey,
        predecessorOf: id => episodes.predecessorOf(id), holdsReadingEpisode: id => roomWork?.holdsReadingEpisode(id),
        append: (msg, text, opts) => appendProjectRow(addMessage, msg, text, opts), actionsOf: ensureLiveActionsEl,
        card: { get: getLiveCardRecord, show: ensureLiveCardVisible, reanchor: reanchorTaskCard, hasWork: blockHasWork,
            restore: (r, hold) => { const changed = restoreCardActivity(r, hold); return markReviewAnchor(r) || changed; },
            meta: renderLiveCardMeta, controls: r => (mainWaiting?.holdPortal(r), syncCancelRunButton(r)), finish: finishLiveCardMutation, note: noteTaskDetails,
            missing: observeMissingManagedTask, summary: appendTaskSummaryToLiveCard, admit: (...a) => episodes.admitted(...a),
            collapse: (record) => (explicitCardExpansion.delete(record.groupId), record.root.dataset.expanded === '1'
                && setLiveCardExpanded(record, false)) } });
    const currentActivity = (r) => isPortal(r) ? portals.activity(r) : activeDirectActivities.get(r?.groupId);
    const episodes = createTaskEpisodes({ records: liveCardRecords, isMain, reanchor: reanchorTaskCard, portals,
        forget: forgetLiveCard, show: ensureLiveCardVisible, expanded: setLiveCardExpanded, protect: isProtected,
        renamed: (record) => (portals.relabel(record), syncCardHeadline(record)), activity: currentActivity, joined: replies.earlier?.joined,
        expand: (record) => { setLiveCardExpanded(record, true); hydrateShownDetails(record); revealChildDetails(record); }, meta: renderLiveCardMeta });
    const flowTop = (node) => reading.flowTop(node);
    const rowMenu = createChatRowMenu({ feed: messagesDiv, replies, cardOf: (id) => liveCardRecords.get(id),
        readControls: cardOffer, afterAction: reread, addressRow: chatDecision.addressRow, flowTop,
        checkPending: row => rowReceipts?.checkPending(row), afterRelease: () => { rowReceipts?.interactionReleased(); reading.releaseHold(); } });

    let childHoldRead = false;
    async function refreshChildProjectHolds() {
        const children = [...liveCardRecords.values()].filter(r => r.isSubagent && !r.finished && r.root?.isConnected);
        if (destroyed || childHoldRead || !children.length) return;
        childHoldRead = true;
        const started = Date.now();
        try {
            const response = await apiFetch('/api/tasks?queue_only=1');
            if (!response.ok) return;
            const { queue } = await response.json();
            if (destroyed || leaving || !Array.isArray(queue?.pending) || !Array.isArray(queue?.running)) return;
            const tasks = new Map([...queue.pending, ...queue.running].map(row => [row.id, row.task]));
            withStableViewport(() => {
                for (const record of children) {
                    if (record.finished || !record.root?.isConnected || record.lastLiveObservedAt > started) continue;
                    const task = tasks.get(record.groupId);
                    if (task && 'project_admission_hold' in task) {
                        missingManagedTaskIds.delete(record.groupId);
                        restoreCardActivity(record, task.project_admission_hold);
                        if (wsUp()) {
                            // A fresh connected read releases the park this client set when it lost the connection.
                            const offline = record.parkedOffline;
                            record.parkedOffline = false;
                            if (record.projectHold && record.censusPhase && (!workState.memberStates || offline)) syncParkedPhase(record, '');
                        }
                        record.projectHoldQueued = Boolean(record.projectHold);
                    } else if (!tasks.has(record.groupId) && record.projectHoldQueued) {
                        record.projectHoldQueued = false;
                        missingManagedTaskIds.add(record.groupId);
                        void reconcileMissingManagedTask(record.groupId);
                    }
                }
            });
        } catch { /* Keep the last fact; absence or a failed read proves no recovery. */ }
        finally { childHoldRead = false; }
    }

    function hydrateStateSnapshot(data, snapshotRequestedAt = Infinity, dispatchOrder) {
        if (destroyed || leaving) return;
        if (document.hidden) return void held.owe();  // read again on its return
        if (data && page.dataset.covered === undefined) void refreshChildProjectHolds();
        const before = workState;
        workState = reconcileWorkState(workState, data, chatId, wsUp(), snapshotRequestedAt, dispatchOrder);
        if (Array.isArray(data?.works)) settleAbsentChildren(snapshotRequestedAt);
        withStableViewport(() => applyCardWorkViews(liveCardRecords, workState));
        withStableViewport(() => followWindowPreviews(liveCardRecords, workState, { room: chatId, census: data, viewport: withStableViewport,
            replies, composer: () => composer }));
        chatDecision.syncWorks(workState);
        for (const [id, work] of workState.episodes) if (work.work_id !== before.episodes.get(id)?.work_id) replies.earlier?.joined(id);
        changedOffers(liveCardRecords, before, workState).filter(r => !isPortal(r)).forEach((r) => {
            syncCancelRunButton(r);
            if (r.finished) ensureLiveCardVisible(r);  // a hold keeps an ended card
        });
        syncHeaderControlState(data ?? { accounting: { available: false } });
        portals.sync(data, Array.isArray(data?.works) ? workState.episodes : null);
        hostStart.read(data);
        const activities = modelWaits.roomSnapshot(data, wsUp());
        if (Array.isArray(activities)) {
            withStableViewport(() => {
                hydrateDirectActivities(activities, snapshotRequestedAt,
                    data.active_chat_activities_complete === true && data.supervisor_ready === true);
                return true;
            });
            for (const activity of activities) {
                if (activity.required_question) chatDecision.appendActivityQuestion(activity.required_question, snapshotRequestedAt, dispatchOrder);
                modelWaits.observeActivity(activity);
                noteHandoverAttempt(liveCardRecords.get(activity.activity_id), activity, withStableViewport);
            }
        }
        mainWaiting?.snapshot(data, snapshotRequestedAt, dispatchOrder);
        syncChatStatus();
    }

    // A page-wide state read taken after this room's own change, coalesced behind one in flight (app.js polls). Hidden, it
    // waits to be shown (`present`).
    async function refreshHeaderControlState(openEvent, showEvent) {
        if (destroyed || leaving) return;
        if (document.hidden) { await looks.whenShown(); if (destroyed || leaving) return; }
        const request = await stateSnapshots.gate(true, openEvent, showEvent);
        if (request) await readStateSnapshot(stateSnapshots, request);
    }

    const ACTUAL_BOTTOM_TOLERANCE_PX = 6;

    const band = () => readBand(messagesDiv, pageHeader, inputArea);
    const { captureVisibleTimelineAnchor, restoreVisibleTimelineAnchor, serializeTimelineAnchor, anchorOwnersReady } =
        createTimelineAnchors({ messagesDiv, liveCardRecords, band, flowTop, surface: replies.earlier?.surface });
    // Far rows skipped once laid out (style.css); a restyle may change every row's size at once, and the reading owner
    // places the passage again. Main away keeps its feed laid out (style.css), so its rows keep their sleep (`suspend`);
    // a Project put away is hidden, and its rows are laid out anew on its return.
    let rowSleep = createRowSleep({ feed: messagesDiv, onRestyle: () => reading.reflow() });
    // Text fitting changes layout a frame later; a follower lands again.
    const offRefit = onRefit((els) => { if (reading.stick && els.some((el) => messagesDiv.contains(el))) reading.reflow(); });
    const reading = createChatReadingPosition({
        feed: messagesDiv, alive: () => !destroyed, band, wakeRow: node => rowSleep.wake(node), menuAnchor: () => rowMenu.anchor,
        afterWrite: () => { rowSleep.flush(); updateRoomWork(); }, activity: () => { _hasNewActivity = true; },
        updateButton: updateScrollButton, onNavigate,
        visible: () => !destroyed && isInstanceVisible(),
        ready: () => historyLoaded && anchorOwnersReady(reading.target?.historyAnchor, reviewHydrator.ready),
        anchors: { serialize: serializeTimelineAnchor, restore: restoreVisibleTimelineAnchor, capture: captureVisibleTimelineAnchor },
        // A settled place is where the reader is (the read receipt).
        changed: () => { syncLoadOlderControl(); updateScrollButton(); readReceipt.note({ discrete: true }); },
        afterScroll: () => { settleHistoryViewport(); readReceipt.note(); }, viewportMoved: () => readReceipt.drew(),
    });

    const quietCards = createQuietCards({ isMain, feed: messagesDiv, reading, place: ensureLiveCardVisible });

    function withStableViewport(mutate, options) { return keepKeyboard(() => reading.mutate(mutate, options)); }
    // Turned back into history, or on the way to a place: not following the newest message.
    const readingHistory = () => !reading.stick || reading.pending;

    function withRemoteActivity(mutate) {
        _remoteActivityDepth += 1;
        try {
            const changed = withStableViewport(mutate, { remoteContent: true });
            if (historyUpdating() && changed) noteHistoryActivity();
            return changed;
        } finally {
            _remoteActivityDepth -= 1;
        }
    }

    function lateWriter() { return _remoteActivityDepth > 0 ? withRemoteActivity : withStableViewport; }

    function enhanceMountedMarkdown(root) {
        // Late rich content refreshes its own fold inside the viewport write.
        const foldedWrite = writer => (mutate, options) => writer(() => {
            const changed = mutate();
            refreshProjectAnswerFold(root.closest?.('.project-answer'));
            return changed;
        }, options);
        return enhanceChatMarkdown(root, {
            onDomWrite: foldedWrite(lateWriter()),
            onThemeDomWrite: foldedWrite(withStableViewport),
            keptSelection: () => self?.keptRanges?.length > 0,
        });
    }
    const {
        renderLiveCardTimeline,
        appendTimelineItem,
        patchLastTimelineItem,
        patchTimelineItemAt,
        oweTimeline, drawOwedTimelines, releaseTimeline, bindHeldTimelines, replayTimelines,
    } = createLiveCardTimelineRenderer({
        withStableViewport, buildTimelineItemHtml, isReplayActive, measureTimelinePin, retainedRanges: () => self?.keptRanges,
        addressed: node => { if (node.contains(rowMenu.anchor)) rowMenu.refresh(); },
    });
    const unbindHeldTimelines = bindHeldTimelines(messagesDiv, isInstanceVisible);

    function insertMessageNode(node, options = {}) {
        if (!node) return false;
        const isMounted = node.parentNode === messagesDiv;
        if (isMounted && !options.reorderExisting) {
            return false;
        }
        return withStableViewport(() => {
            // Typing stays last in this room's own column.
            const last = messagesDiv.lastElementChild;
            const typing = last?.classList?.contains('typing-bubble') ? last : messagesDiv.querySelector('.typing-bubble');
            insertTimelineNode(messagesDiv, node, typing, replaySelection, options.predecessor);
            if (!isMounted && node.dataset.pendingRow) rowReceipts?.drew(node);
            if (!isMounted && historyInsertions && _historyRow && !node.classList.contains('chat-live-card')) {
                historyInsertions.set(node, _historyRow);
            }
            noteBubbleKeys(node);
            replies.syncDerivedQuotes(node, !isMounted);  // a landing row may repeat, or stop repeating, the quote below it
            return true;
        }, {
            forceFollow: Boolean(options.forceStick),
            excludeAnchorNode: isMounted ? node : null,
        });
    }

    function reanchorTaskCard(record, rawTs, { at, predecessor } = {}, seen = new Set()) {
        if (!record || seen.has(record.groupId)) return false;
        seen.add(record.groupId);
        const parent = record.isSubagent && liveCardRecords.get(record.parentGroupId);  // a child alone: its own rows
        if (parent) return reanchorTaskCard(parent, rawTs, { at }, seen);
        if (!anchorCard(record, rawTs, at ?? (_historyRow?.ts === rawTs && _historyRow.history_position), predecessor)) return false;
        if (_syncPass1Active) {
            record._anchorOrderDirty = true;
            return true;
        }
        ensureLiveCardVisible(record, { reorderExisting: true });
        record._anchorOrderDirty = false;
        return true;
    }

    // DESIGN / 16.09: visibility and chrome follow work.
    function blockVisible(record) {
        if (!record || record.isSubagent) return true;
        // A moved work's portal never leaves Main (one work, one card).
        return isPortal(record) || quietCards.stands(record) && blockHasWork(record)
            || !!(record.modelWaiting || record.cancelPendingPolicy || record.reviewAnchor)
            || stopEligible(record)
            || (record.finished && record.phaseEl?.dataset?.phase !== 'done');
    }

    function blockHasWork(record) {
        const id = record.groupId;
        // Visibility depends on work, never the lane.
        return hasCardReadingContent(record) || episodes.represents(record)
            || [...subagentChildParents.values()].some((info) => info.parentId === id)
            || record.toolErrors > 0;
    }

    function cardTitle(record, work = blockHasWork(record)) {
        return record.isSubagent ? childTitle(record) : workTitle(record.suggestedName, record.ownTimeTitle)
            || (work && (authoredTitle(record) || (record.finished && tr('task.title.task_activity', 'Task activity')))) || '';
    }

    // Change only (a rewrite loses a copy selection). A finished root's own sentence, not narration, is its line
    // or its sole head (owner 01.11, A); a held cause stays.
    function syncCardHeadline(record) {
        const title = cardTitle(record);
        const line = record.finished && !record.isSubagent && record.wakeSummary ? closingLine(record, title)
            : observedCauseOf(record) || record.collapsedActivity;
        if (record.titleEl.textContent !== title) { record.titleEl.textContent = title; portals.relabel(record); }
        paintOrigin(record);  // the name may already say the place
        const failure = childFailureLine(record);
        if (failure !== null) return renderCollapsedActivity(record, boundActivityPreview(failure), '');
        // An untitled incident is not the title's duplicate: no other line in this card names its cause.
        return renderCollapsedActivity(record, !title && record.causeHeld && record.showUntitledCause
            ? line : projectCollapsedActivity({ record, suggestedName: title, headline: line, body: line }));
    }

    // Keep early lane stamps without creating cards.
    const pendingCardLanes = new Map();
    function noteToolMetrics(taskId, metrics, rawTs, { attempt, recorded = false } = {}) {
        const facts = taskId && cardMetricFacts(metrics, replayOrder);
        if (!facts) return false;
        const record = liveCardRecords.get(taskId);
        if (!facts.hasMetrics && !scopeQualifies(record, facts)) {
            if (metrics._is_direct_chat !== true) return false;
            const ordinal = attemptOf(metrics);
            if (record) return noteCardLane(record, ordinal, facts.readOrder);
            if ((ordinal ?? 0) > (pendingCardLanes.get(taskId)?.[0] ?? -1)) {
                pendingCardLanes.set(taskId, [ordinal ?? 0, facts.readOrder ?? nextRevisionOrder()]);
                if (pendingCardLanes.size > LIVE_CARD_CAP) pendingCardLanes.delete(pendingCardLanes.keys().next().value);
            }
            return false;
        }
        return withStableViewport(() => {
            const record = getLiveCardRecord(taskId);
            const before = captureLiveCardProjection(record);
            const projection = foldCardMetrics(record, metrics, facts, attempt, recorded);
            if (!projection) return false;
            const { owned, summary } = projection;
            // A dateless current-work carrier belongs last; other attempts can anchor a real call, not today's chip.
            const anchor = owned && !Number.isFinite(Date.parse(rawTs)) ? rawTs : replayedEvidenceTs(facts.evidence, owned ? rawTs : '');
            const changed = summary && placeReplayedEvidence(record, summary, facts.evidence, anchor, normalizeLogTs, summarizeChatLiveEvent)
                && renderLiveCardTimeline(record);
            updateLiveCardCount(record);
            renderLiveCardMeta(record);
            reanchorTaskCard(record, anchor);
            ensureLiveCardVisible(record);
            return Boolean(changed || liveCardProjectionChanged(before, record));
        });
    }

    // P5: Stop grants by task id, each with the attempt that granted it (settled_card.js grantStop).
    const cancelableTaskIds = new Map();

    function queueTaskLiveUpdate(summary, taskId, rawTs) {
        return withStableViewport(() => {
            // Explicit task/review identity owns a card; viewport position never does.
            if (!taskId) return false;
            let changed = false;
            const record = liveCardRecords.get(taskId);
            // Only reusable slots replace finished cards; other late frames update
            // cost/model facts in applyLiveCardState without reviving the phase.
            if (!_historyRow && record?.finished && REUSABLE_TASK_IDS.has(taskId)
                    && !isTerminalTaskPhase(summary.phase || '', summary.terminal)) {
                changed = Boolean(record.root?.isConnected);
                disposeLiveCard(taskId);
            }
            return Boolean(applyLiveCardState(summary, taskId, rawTs) || changed);
        });
    }

    // Main blocks with work offer conversion unless origin bound (same /api/state fact app.js reads);
    // titles use that predicate. A work card offers Reply to that exact work.
    function syncBlockChrome(record) {
        replies.syncCard(record, record.isSubagent || isPortal(record) || blockHasWork(record));
        // A child is never a convertible unit (it inherits its root's Project by
        // lineage) and its title is its role: both root writers skip it.
        const work = !record.isSubagent && blockHasWork(record);
        // The first row of work lands after the title writers ran for its frame: an empty title
        // takes a name here (Working is the chip's word, #1369); the writers own it from then on.
        // A work card is named by the headline writer, so a held cause the empty name hid is drawn too.
        if (!record.titleEl.textContent) {
            if (work) syncCardHeadline(record);
            else if (isPortal(record)) record.titleEl.textContent = cardTitle(record, true);
        }
        portals.syncConvert(record, work);
    }

    function syncCancelRunButton(record) {
        return withStableViewport(() => syncCardControls(record, { read: cardOffer, actionsOf: ensureLiveActionsEl,
            stop: cancelRunFromCard, afterAction: refreshHeaderControlState }));
    }

    // The old Main marker never speaks for a portal. A room row can offer legacy Stop only without a work offer.
    const stopEligible = (record, activity = currentActivity(record), work = undefined) => cancelRunEligibility({
        groupId: record.groupId, isSubagent: record.isSubagent, finished: record.finished,
        cancelable: !record.historicalUnavailable && !record.historicalUnconfirmed && (isPortal(record)
            ? work === null && activity?.cancelable === true
            : activity?.cancelable !== false && (cancelableTaskIds.has(record.groupId) || activity?.cancelable === true
                || activity && activity.kind !== 'direct_chat' && blockHasWork(record))),
    });

    function cardOffer(record) {
        if (destroyed || leaving || liveCardRecords.get(record.groupId) !== record) return {};
        const portal = isPortal(record);
        const attempt = portal ? undefined : workState.attempts.get(record.groupId);
        noteControlQueue(record, attempt);
        const stopOnly = attempt < Math.max(record.controlQueueAttempt ?? 0, record.cardAttempt ?? 0);
        const work = portal ? portals.workOf(record) : stopOnly ? null : undefined;
        const activity = stopOnly ? null : currentActivity(record);
        const offered = record.isSubagent && !stopOnly ? memberOffer(workState, record) : cardControls(workState, record.groupId, work, portal);
        return { ...offered, activity, stopOnly,
            legacy: !offered.work && stopEligible(record, activity, work), episode: record.controlEpisode,
            scope: portal ? record.root.dataset.projectId : '' };
    }

    // Pending intent stays live until settled; soft stop shows Finalizing….
    function markLiveCardCancelPending(taskId = '', soft = false) {
        const record = liveCardRecords.get(taskKey(taskId));
        if (record) record.stopMark = {};
        return markCancelPending(record, soft);
    }

    // Early outcome is not completion.
    function markLiveCardFinalizing(taskId = '', fact = {}) {
        return withStableViewport(() => {
            const record = liveCardRecords.get(taskKey(taskId));
            if (!record || record.finished || !record.phaseEl) return false;
            const anchored = markReviewAnchor(record);
            if (record.cancelPendingPolicy) return anchored;
            const view = taskTerminalSummary({ ...fact, task_phase: 'finalizing' });
            noteObservedEnding(record, portals.summary(record, fact, view));
            record.finalizingHold = true;
            const desired = desiredLiveCardPhase(record);
            const phased = setLiveCardPhase(
                record, desired.phase, desired.text, desired.className, desired.secondary,
            );
            const said = syncCardHeadline(record);
            return Boolean(anchored || phased || said);
        });
    }

    // Durable cancel state wins over legacy status; only settled truth closes the card.
    function reconcileCancelCardFromDetail(record, taskId, stored) {
        if (!stored || !record || record.finished && !isPortal(record)) return false;
        if (taskCancelPending(stored)) {
            return markLiveCardCancelPending(taskId, taskSoftStopPending(stored));
        }
        if (record.isSubagent && isTerminalTaskDetail(stored)) return settleChildFrom(taskId, stored);
        if (taskDoneIsTerminal(stored)) return appendTaskSummaryToLiveCard({ ...stored, task_id: taskId, task_phase: undefined });
        if (isPortal(record)) return portals.observeDetail(record, stored);
        return stored.task_phase === 'finalizing' && markLiveCardFinalizing(taskId, stored);
    }

    async function cancelRunFromCard(record, action = '') {
        const taskId = taskKey(record?.groupId);
        if (!taskId || record.finished) return;
        const soft = action === ACTION_FINALIZE, btn = record.cancelRunBtn;
        const { portalProof, controlEpisode } = record, moved = () => liveCardRecords.get(taskId) !== record || record.controlEpisode !== controlEpisode;
        const priorPhase = captureLiveCardPhaseState(record);
        withStableViewport(() => {
            if (btn) btn.disabled = true;
            return markLiveCardCancelPending(taskId, soft);
        });
        const mark = record.stopMark, newer = newerSince(record, cancelableTaskIds, currentActivity);
        let restore;
        try {
            await requestStop(taskId, action);
        } catch (exc) {
            if (exc?.status !== 404) showToast(fmt('Cancel failed: {reason}', { reason: exc?.message || exc }), 'error');
            restore = exc?.status !== 404 && !record.finished;
            if (!restore && !newer()) revokeManagedTaskCancelAuthority(taskId);
        }
        const stored = await (moved() ? undefined : readCardDetail(record, { fresh: true }).catch(() => {}));
        withStableViewport(() => {
            if (moved() || restore === false && outlivesStop(record, cancelableTaskIds.get(taskId), stored)) {
                return restore !== undefined && !isPortal(record) && releaseStop(record, btn, mark);
            }
            if (btn && !record.finished && soft && record.cancelPendingPolicy === 'finalize') btn.disabled = false;
            if (stored && isPortal(record) && !portals.acceptsDetail(record, stored)) return false;
            if (stored && restore === false) revokeManagedTaskCancelAuthority(taskId, stored);
            const changed = reconcileCancelCardFromDetail(record, taskId, stored);
            if (stored) priorPhase.cancelPendingPolicy = '';
            // The press can be made again: it keeps its request id.
            return restore && releaseStop(record, btn, mark, record.portalProof === portalProof ? priorPhase : undefined) || changed;
        });
    }

    function restoreCardActivity(record, held = {}) {
        if (!setHistoricalUnavailable(markBusy(record), false, held)) return;
        renderLiveCardMeta(record);
        syncCancelRunButton(record);
        return true;
    }

    function settleMissingTaskRecord(record) {
        const historical = record.historicalTerminal;
        if (historical) {
            const changed = applyHistoricalModelExecution(record, historical) && renderLiveCardMeta(record);
            return finishLiveCard(record.groupId, historical.phase) || changed;
        }
        const changed = setHistoricalUnavailable(record, true);
        renderLiveCardMeta(record);
        syncChatStatus();
        return changed;
    }

    function markTaskCancelable(taskId = '', attempt) {
        const id = taskKey(taskId);
        const record = liveCardRecords.get(id);
        if (!id || !grantStop(cancelableTaskIds, record, id, attempt)) return false;
        return syncCancelRunButton(record);
    }

    const reviewAnchorEligible = (id) => !liveCardRecords.has(id) && !activeDirectActivities.has(id);

    function attachReviewGroup(group, rawTs = '') {
        const ownerTaskId = taskKey(group?.presentationOwnerTaskId);
        if (!ownerTaskId) return false;
        const reviewAnchor = reviewAnchorEligible(ownerTaskId);
        const record = getLiveCardRecord(ownerTaskId);
        if (reviewAnchor) markReviewAnchor(record, true);
        const merged = record.reviewController?.update(group);
        const wasMounted = Boolean(record.root?.isConnected);
        if (rawTs) reanchorTaskCard(record, rawTs);
        ensureLiveCardVisible(record);
        const mounted = !wasMounted && Boolean(record.root?.isConnected);
        if (merged && !record.reviewOwnerDetailObserved) {
            record.reviewOwnerDetailObserved = true;
            observeMissingManagedTask(
                ownerTaskId,
                lateWriter(),
            );
        }
        return Boolean(merged || mounted);
    }

    function attachTaskDetailReviews(taskId, detail, stored = false, vouched) {
        return withStableViewport(() => {
            const id = taskKey(taskId), prior = liveCardRecords.get(id);
            if (!id || stored && !prior) return false;
            const portal = stored && isPortal(prior);
            const stale = portal ? !portals.acceptsDetail(prior, detail) : lateEnding(prior, detail, vouched);
            if (!stale) modelWaits.observe(id, detail);
            const groups = reviewGroupsFromTaskDetail(detail, id);
            const record = liveCardRecords.get(id) || (groups.length ? getLiveCardRecord(id) : null);
            const filed = !stale && noteTaskDetails(record, detail, stored);
            const reconciled = !stale && ((stored && reconcileFailedChildDetail(record, id, detail, settleChildFrom))
                || ((portal || groups.length) && reconcileCancelCardFromDetail(record, id, detail)));
            if (!groups.length) return Boolean(filed || reconciled);
            if (!prior) reanchorTaskCard(record, detail?.ts || detail?.timestamp || '');
            const changed = record.reviewController.updateMany(groups);
            ensureLiveCardVisible(record);
            return Boolean(changed || reconciled || filed);
        });
    }

    // Detail facts, independent of the card's lifecycle.
    function noteTaskDetails(record, detail, stored) {
        const files = syncSettledItems(record, detail, { write: withStableViewport, stored });
        if (!stored && !record?.isSubagent) refreshSettledCardDetail(record, detail, hydrateCardReviews);
        const words = syncClosingSentence(record, detail);
        if (words) syncCardHeadline(record);
        const origin = noteOrigin(record, detail);
        const history = syncHistoryRetentionItem(record, detail);
        const candidate = syncCandidateRemainderItem(record, detail);
        const chain = episodes.note(record, detail);
        const receipt = syncSwarmReceipt(record, detail);
        const money = syncCostBreakdown(record, detail);  // a root's "Spent on" / "Ran on" rows in its Details
        return Boolean((words || origin || files || history || candidate || money) && (renderLiveCardMeta(record), updateLiveCardCount(record), renderLiveCardTimeline(record), ensureLiveCardVisible(record), true))
            || chain || receipt;
    }

    function hydrateCardReviews(taskId, revision = null, fresh = false) {
        return destroyed ? Promise.resolve(false) : reviewHydrator.hydrate(taskId, revision, { fresh,
            onDomWrite: lateWriter(),
        });
    }

    function revealChildDetails(record) {
        hydrateRevealedChildren(record, liveCardRecords, hydrateCardReviews);
    }

    function hydrateShownDetails(record, wasOpen = false) {
        hydrateRevealedCard(record, wasOpen, hydrateCardReviews, reviewHydrator.ready);
    }

    function attachReviewFromRow(row, rawTs = '', showPointerAck = false, requestCursor) {
        const pointer = classifyReviewLifecyclePointer(row);
        if (pointer.classification !== 'not_pointer') {
            return withStableViewport(() => {
                const record = pointer.group && liveCardRecords.get(pointer.group.presentationOwnerTaskId);
                let changed = false;
                if (record?.reviewController) {
                    changed = Boolean(record.reviewController.update(pointer.group));
                } else if (showPointerAck) {
                    const ack = String(row?.text || row?.content || '').trim();
                    // A notice is a System row (its line; the original job behind Details); an older row, a progress note.
                    const said = Boolean(noticeLine(row));
                    if (ack) changed = Boolean(addMessage(
                        ack, said ? 'system' : 'assistant', !said && !!row?.markdown, rawTs || row?.ts || null,
                        !said, { systemType: 'lifecycle_pointer', ...(said ? { reply: row } : {}) },
                    ));
                }
                return changed;
            });
        }
        const historyGroup = reviewGroupFromHistoryRow(row, requestCursor);
        if (historyGroup) {
            return withStableViewport(() => attachReviewGroup(
                historyGroup, rawTs || row?.ts || row?.timestamp || '',
            ));
        }
        const lifecycle = classifyReviewLifecycle(row);
        if (lifecycle.classification === 'source_complete') {
            return withStableViewport(() => {
                const attached = attachReviewGroup(lifecycle.group, rawTs || row?.ts || row?.timestamp || '');
                if (lifecycle.group.activeCount === 0 && lifecycle.group.lifecycleStatus) scheduleHistorySync('settled');
                return attached;
            });
        }
        return lifecycle.classification === 'source_incomplete' ? false : undefined;
    }

    // A bubble whose row a card takes leaves; one the reader holds waits for its release.
    function leaveBubble(row, old, held = isProtected(old)) {
        if (held) return !pendingHistoryUpserts.set(row.history_id, row);
        pendingHistoryUpserts.delete(row.history_id);
        releaseMessageNode(old); seenMessageKeys.delete(`history:${row.history_id}`);
        return true;
    }

    function admitCardMetadata(row) {
        if (row.system_type === 'task_evidence') {
            if (!isReplayActive()) noteToolMetrics(row.task_id, row, row.ts);
            const record = getLiveCardRecord(row.task_id); // evidence carrier
            if (noteOrigin(record, row)) syncBlockChrome(record);
            const activity = currentActivity(record);
            if (row.ts) reanchorTaskCard(record, row.ts);
            applySuggestedName(row);
            if (row.task_phase === 'finalizing') markLiveCardFinalizing(row.task_id, row);
            else if (!row.task_terminal_status && !activity && !isPortal(record)) setHistoricalUnconfirmed(record);
            if (isPortal(record)) portals.present(record);
            else if (activity) syncParkedPhase(record, activity.phase, activity);
            // It can be all this page tells of a helper: no other row names or paints its card, unless its ending does below.
            if (record.isSubagent && _syncPass1Active) {
                tellQuietHelper(record, row, replayOrder);
                if (!historyEndings.get(row.task_id)) { syncCardHeadline(record); renderLiveCardMeta(record); }
            }
            syncCancelRunButton(record);
            return true;
        }
        if (isModelWaitReference(row)) {
            const changed = modelWaits.observe(row.task_id, row);
            return row.outcome_axes && (!isReplayActive() || row.task_phase === 'finalizing') ? appendTaskSummaryToLiveCard(row) || changed : changed;
        }
        const reference = reviewReferenceFromRow(row);
        if (!reference) return undefined;
        return withStableViewport(() => {
            const owner = reference.presentationOwnerTaskId;
            const anchor = reviewAnchorEligible(owner);
            const record = getLiveCardRecord(owner);
            const wasVisible = record.root?.isConnected;
            if (row?.ts) reanchorTaskCard(record, row.ts);
            const anchored = anchor && markReviewAnchor(record, true);
            ensureLiveCardVisible(record);
            hydrateCardReviews(owner, reference.stateRevision);
            // Task money follows its carrier, not the review owner.
            const costChanged = renderLiveCardMeta(liveCardRecords.get(taskKey(row.task_id)),
                taskCostProjection(row, row.ts || row.timestamp || ''));
            return Boolean((!wasVisible && record.root?.isConnected) || anchored || costChanged);
        });
    }

    function createLiveCardRecord(normalizedGroupId, options = {}) {
        const timelineId = `chat-live-timeline-${normalizedGroupId.replace(/[^A-Za-z0-9_-]/g, '-')}`;
        const root = document.createElement('div');
        root.className = 'chat-live-card';
        root.dataset.taskId = normalizedGroupId;
        if (options.isSubagent) {
            root.classList.add('subagent');
            root.dataset.subagent = '1';
            root.dataset.parentTaskId = String(options.parentGroupId || '');
            root.dataset.subagentRole = String(options.role || '');
        }
        root.dataset.finished = '0';
        const initialExpanded = explicitCardExpansion.has(normalizedGroupId)
            ? explicitCardExpansion.get(normalizedGroupId)
            : Boolean(options.isSubagent && nestedSubagentsExpanded);
        root.dataset.expanded = initialExpanded ? '1' : '0';
        // Selectable summary; Reviews and Details have independent native controls.
        root.innerHTML = `
            <div class="chat-live-summary-button" data-live-summary-button>
                <div class="chat-live-summary">
                    <div class="chat-live-summary-main">
                        <span class="chat-live-phase working" data-live-phase></span>
                        <span class="chat-live-phase-secondary" data-live-phase-secondary hidden></span>
                        <span class="chat-live-hurry" data-live-hurry role="img" hidden></span>
                        <span class="chat-live-when" data-live-when hidden></span>
                    </div>
                    <div class="chat-live-doors">
                    <button type="button" class="chat-live-review-summary ui-hit-area" data-live-review-summary aria-expanded="false" hidden>${CHEVRON}</button>
                    <button type="button" class="chat-live-summary-side ui-hit-area" data-live-disclosure aria-expanded="false" aria-controls="${escapeHtmlAttr(timelineId)}">
                        <span class="chat-live-count" data-live-count hidden>0 notes</span>
                        <span class="chat-live-toggle" data-live-toggle></span>
                        ${CHEVRON}
                    </button></div>
                </div>
                <div class="chat-live-title" data-live-title data-i18n-authored></div>
                <div class="chat-live-episodes" data-live-episodes hidden></div>
                <div class="chat-live-activity" data-live-activity></div>
            </div>
            <div class="chat-live-foot" data-live-foot>
                <div class="chat-live-model" data-live-model hidden></div>
                <div class="chat-live-meta" data-live-meta></div>
                <div class="chat-live-foot-end" data-live-foot-end></div>
            </div>
            <div data-live-reviews-host></div>
            <div class="chat-live-details scroll-fade-y">
                <div data-live-phase-detail hidden></div>
                <dl class="chat-live-facts" data-live-facts hidden></dl>
                <div data-live-cost-detail hidden></div>
            </div>
            <div class="chat-live-timeline scroll-fade-y" data-live-timeline id="${escapeHtmlAttr(timelineId)}"></div>
            <div class="chat-live-episode-history" data-live-episode-history hidden></div>
        `;
        const part = (name) => root.querySelector(`[data-live-${name}]`);  // the card's own named parts
        const record = {
            groupId: normalizedGroupId,
            root,
            summaryButtonEl: part('summary-button'),
            phaseEl: part('phase'),
            titleEl: part('title'),
            episodesEl: part('episodes'),
            episodeHistoryEl: part('episode-history'),
            activityEl: part('activity'),
            countEl: part('count'),
            disclosureEl: part('disclosure'),
            footEl: part('foot'),
            footEndEl: part('foot-end'),
            modelEl: part('model'),
            metaEl: part('meta'),
            reviewSummaryEl: part('review-summary'),
            toggleEl: part('toggle'),
            // Both actions render lazily from the record's facts (syncBlockChrome,
            // syncCancelRunButton).
            turnProjectBtn: null,
            cancelRunBtn: null,
            timelineEl: part('timeline'),
            detailsEl: root.querySelector('.chat-live-details'),
            reviewsHostEl: part('reviews-host'),
            updates: 0,
            wakeSummary: '',
            finished: false,
            items: [],
            lastHumanHeadline: '',
            lastHumanHeadlineSource: null,
            expandedLineKeys: new Set(),
            _anchorOrderDirty: false,
            _timelineDirty: false,
            _lastFrameMeta: [],
            isSubagent: Boolean(options.isSubagent),
            parentGroupId: String(options.parentGroupId || ''),
            subagentRole: String(options.role || ''),
            subagentsEl: null,
            // The proactively-coined LLM name; becomes the card title when set.
            suggestedName: '',
            reviewOwnerDetailObserved: false,
            // A census or recovery can repaint a card outside a frame.
            paintMeta: () => { renderLiveCardMeta(record); drawTextBubble.follow(record.groupId); },
            paintTimeline: renderLiveCardTimeline,
            paintNotes: () => { updateLiveCardCount(record); if (record.root.isConnected) ensureLiveCardVisible(record); },
            oweToolRetirement: () => (leaving || document.hidden) && (oweTimeline(record, record.paintNotes), true),
            toolHistory: () => catchUp.wait,
            toolRecovery: toolGaps.recovering,
            alive: () => !destroyed && liveCardRecords.get(normalizedGroupId) === record,
            toolFocusRoom: () => historyVisible() && input,
            write: withStableViewport,
        };
        const reviewDisclosure = reviewDisclosureByTask.get(normalizedGroupId) || {
            sectionExpanded: false,
            expandedGroups: new Set(),
        };
        reviewDisclosureByTask.set(normalizedGroupId, reviewDisclosure);
        record.reviewController = createReviewPresentationController({
            host: record.reviewsHostEl,
            summary: record.reviewSummaryEl,
            disclosure: reviewDisclosure,
            onHydrate: () => hydrateCardReviews(normalizedGroupId),
            onRead: (file, trigger, event) => chatMedia.openReview(file, record.root, trigger, event),
            onDomWrite: withStableViewport,
        });
        // A native button: Enter and Space press it. A portal hides it (its room holds what it would open).
        record.disclosureEl?.addEventListener('click', () => {
            if (isPortal(record)) return;
            const nowExpanded = record.root.dataset.expanded !== '1';
            discloseLiveCard(record, nowExpanded);
            if (nowExpanded) hydrateShownDetails(record);
        });
        record.timelineDispose = bindLiveCardTimeline(record.timelineEl, (key, _event, read) =>
            discloseLine(record, key, read || !record.expandedLineKeys.has(key), true));
        // While a part Details opens scrolls inside (style.css) it is a named region the keyboard reaches.
        record.regions = [[record.detailsEl, 'Scrollable task details'], [record.timelineEl, 'Scrollable task notes']]
            .map(([node, region]) => bindScrollFade(node, { region }));
        liveCardRecords.set(normalizedGroupId, record);
        liveCardBound.observe(liveCardRecords.size);
        // apply a name that arrived (task_named) before this card existed.
        const early = pendingSuggestedNames.get(normalizedGroupId);
        if (early && !record.isSubagent) {
            pendingSuggestedNames.delete(normalizedGroupId);
            record.episode = early;
            record.ownTimeTitle = early.ownTimeTitle === true;
            record.suggestedName = record.titleEl.textContent = episodeHead(early);
        }
        clearStickyCardState(record);
        toolGaps.created(record, historyEndings?.get(normalizedGroupId), replayOrder);
        const lane = pendingCardLanes.get(normalizedGroupId);
        if (pendingCardLanes.delete(normalizedGroupId)) noteCardLane(record, ...lane);
        setLiveCardPhase(record, 'working');
        syncLiveCardToggle(record);  // a card born expanded says so from its first paint
        // A card the last complete body does not name asks for a read.
        if (!isReplayActive() && workState.complete && !workState.members.has(normalizedGroupId)) reread();
        applyCardWorkViews([record], workState);
        const activity = activeDirectActivities.get(normalizedGroupId);
        if (activity) syncParkedPhase(record, activity.phase, activity);
        const ended = concludedDirectActivities.get(normalizedGroupId);
        if (ended) finishLiveCardMutation(normalizedGroupId, ended);
        // P5: the cancelable marker may have arrived (scheduled progress frame /
        // history replay) before this card was minted.
        syncCancelRunButton(record);
        // Children that arrived before their parent's evidence nest under it now.
        for (const [childId, info] of subagentChildParents) {
            if (info.parentId === normalizedGroupId) ensureLiveCardVisible(liveCardRecords.get(childId));
        }
        return record;
    }

    // A lineage-known id is minted as the nested card its parent owns, never
    // as a root-shaped shell (#636), whichever path reaches it first.
    function getLiveCardRecord(groupId = '') {
        const normalizedGroupId = groupId || activeLiveGroupId || 'chat';
        const lineage = subagentChildParents.get(normalizedGroupId);
        return liveCardRecords.get(normalizedGroupId) || (lineage
            ? getSubagentCardRecordMutation(normalizedGroupId, lineage.parentId, lineage.role)
            : createLiveCardRecord(normalizedGroupId));
    }

    // Name a visible Main card or buffer an early name. Only task_named adopts `title`; a row title stays an episode fact.
    function applySuggestedName(frame, taskId = frame?.task_id, title = undefined) {
        if (!frame?.suggested_name) return false;
        return withStableViewport(() => applyName(taskKey(taskId), frame, title));
    }

    function applyName(tid, frame, title) {
        const nm = taskKey(frame.suggested_name);
        if (!tid || !nm) return false;
        const record = liveCardRecords.get(tid);
        if (!record) {
            // task_named reaches every instance, so bound the early-name buffer.
            pendingSuggestedNames.set(tid, namedFacts(pendingSuggestedNames.get(tid), nm, title, false, frame));
            if (pendingSuggestedNames.size > 100) {
                pendingSuggestedNames.delete(pendingSuggestedNames.keys().next().value);
            }
            return false;
        }
        return episodes.rename(record, nm, title, frame);
    }

    // A parent card comes only from the parent's OWN evidence here (its record, a census
    // activity, a row of its own this room holds), never a child's bare parent_task_id (A5).
    function ensureSubagentContainer(parentId = '', depth = 0) {
        if (!parentId || !(liveCardRecords.has(parentId) || activeDirectActivities.has(parentId)
                || cardEvidence.has(parentId))) return null;
        // A lineage-known parent is minted as the nested card ITS parent owns,
        // never as a root-shaped shell (#636); depth bounds a lineage cycle.
        const lineage = depth < 32 ? subagentChildParents.get(parentId) : null;
        // The root's box carries its team's map (task_map.js), which also places the box under the card's own lines.
        return taskMaps.container(lineage
            ? getSubagentCardRecordMutation(parentId, lineage.parentId, lineage.role, depth + 1)
            : getLiveCardRecord(parentId));
    }

    function takeIn(record, box) {
        const parent = liveCardRecords.get(record.parentGroupId);
        // A replay's first pass mounts no parent: a shown card waits for its second, keeping what its reader holds.
        if (record.root.isConnected && !box.isConnected) { if (_syncPass1Active) return; ensureLiveCardVisible(parent); }
        if (record.root.parentNode !== box) taskMaps.moved(record, () => box.appendChild(record.root));
        updateLiveCardCount(parent);
    }

    // A child's frame reanchors its parent's card (one this room has or just minted) at the frame's time.
    function getSubagentCardRecord(childId = '', parentId = '', role = '', rawTs = '') {
        const existing = liveCardRecords.get(childId);
        const childBefore = captureLiveCardProjection(existing);
        const parentBefore = captureLiveCardProjection(liveCardRecords.get(parentId));
        let record = null;
        withStableViewport(() => {
            record = getSubagentCardRecordMutation(childId, parentId, role);
            if (rawTs) reanchorTaskCard(record, rawTs);
            return liveCardProjectionChanged(childBefore, record)
                || liveCardProjectionChanged(parentBefore, liveCardRecords.get(parentId));
        });
        return record;
    }

    function getSubagentCardRecordMutation(childId = '', parentId = '', role = '', depth = 0) {
        if (!childId || !parentId) return null;
        const existing = liveCardRecords.get(childId);
        const record = existing || createLiveCardRecord(childId, {
            isSubagent: true,
            parentGroupId: parentId,
            role,
        });
        const promoted = !record.isSubagent;
        record.isSubagent = true;
        record.parentGroupId = parentId;
        record.subagentRole = role || record.subagentRole || '';
        dockChildParts(record);
        if (promoted) {
            record.root.classList.add('subagent');
            record.root.dataset.subagent = '1';
            promoteChildCard(record, workState);
            if (record.finished) setLiveCardPhase(record, replayTerminalPhase(record), record.phaseEl.textContent, record.phaseEl.className);
            syncCancelRunButton(record);
            // This shell received frames before its lineage.
            syncBlockChrome(record);
            refitCollapsedActivity(record);  // a child shows one line
        }
        if (record.root.dataset.parentTaskId !== parentId) record.root.dataset.parentTaskId = parentId;
        if (record.root.dataset.subagentRole !== record.subagentRole) {
            record.root.dataset.subagentRole = record.subagentRole;
        }
        if (existing && !explicitCardExpansion.has(childId)) {
            setLiveCardExpanded(record, nestedSubagentsExpanded);
        }
        const container = ensureSubagentContainer(parentId, depth);
        if (container) takeIn(record, container);
        return record;
    }

    function ensureLiveCardVisible(record, { reorderExisting = false } = {}) {
        if (!record || _syncPass1Active) return;
        const container = record.isSubagent ? ensureSubagentContainer(record.parentGroupId) : null;
        if (container) {
            replies.syncCard(record, true);
            // The container nests a lineage-known parent (#636); the recursion
            // carries the chain up to the inserted root.
            takeIn(record, container);
            ensureLiveCardVisible(liveCardRecords.get(record.parentGroupId));
            return;
        }
        syncBlockChrome(record);
        quietCards.settle(record);
        const below = historyEndings && record.root.nextElementSibling;
        episodes.sync(record, () => (blockVisible(record) ? insertMessageNode(record.root, { reorderExisting, predecessor: record.episodeAnchor })
            : record.root.parentNode === messagesDiv && record.root.remove()));
        if (below && !record.root.isConnected) replies.syncDerivedQuotes(below);  // nothing parts it from its question now
        drawTextBubble.follow(record.groupId);
    }

    function discloseLiveCard(record, expanded = true) {
        explicitCardExpansion.set(record.groupId, expanded);
        setLiveCardExpanded(record, expanded);
    }

    function setLiveCardExpanded(record, expanded) {
        const mutate = () => {
            if (!record?.root) return false;
            const value = expanded ? '1' : '0';
            if (record.root.dataset.expanded === value) return false;
            record.root.dataset.expanded = value;
            // First expansion materializes its deferred timeline.
            if (expanded && record._timelineDirty) renderLiveCardTimeline(record);
            syncLiveCardToggle(record);
            refitCollapsedActivity(record);
            if (expanded && !record.episodeDisclosure) revealChildDetails(record);
            return Boolean(record.root.isConnected);
        };
        return record?.root?.isConnected ? withStableViewport(mutate) : mutate();
    }

    function applyUiPreferences(prefs) {
        nestedSubagentsExpanded = prefs?.nested_subagents_expanded === true;
        if (prefs) emptyWelcome?.setPreference(prefs.welcome);
        const value = nestedSubagentsExpanded ? '1' : '0';
        const cards = [...liveCardRecords.values()].filter(r => r.isSubagent
            && !explicitCardExpansion.has(r.groupId) && r.root?.dataset?.expanded !== value);
        if (!cards.length) return;
        withStableViewport(() => {
            let changed = false;
            for (const record of cards) {
                if (!setLiveCardExpanded(record, nestedSubagentsExpanded)) continue;
                changed = true;
                if (nestedSubagentsExpanded && !leaving) hydrateOpenSettledChild(record, hydrateCardReviews);
            }
            return changed;
        });
    }

    let returned = false, cardHide = 0, whole = isMain;
    // A card read paints within the visit that asked, while the room shows; before the page's first open, initial
    // hydration paints as it lands (hidden, it parks for the show).
    function captureCardVisit() {
        const at = visit, hide = cardHide, socket = ws.ws;
        return () => at === visit && hide === cardHide && !foreignProfile() && (unopened() || socket === ws.ws && wsUp()) && canRefreshRoom();
    }
    const looks = createLookAway({ look: () => { chatDecision.look(); readReceipt.attentionChanged(); }, back: () => {
        if (roomReturn.back()) { historyResyncScheduler.cancel(); asked = null; } else if (asked) scheduleHistorySync(asked.reason);
    } });
    const offerExposedRead = () => readReceipt.note({ discrete: true });
    const hasPaintedHistory = () => lastHistorySyncSucceeded;
    const holdHidden = () => document.hidden && ws.hold?.(held.admits, held.receipt); holdHidden();
    const present = (showEvent) => {
        const back = returned; returned = false;
        looks.wake();
        reading.shown();
        const opened = held.replay(() => withHistoryRoomUpdate(() => {
            const replayed = chatMedia.replayCards(captureCardVisit(),
                () => ws.release?.(back && (!whole || !coverageCurrent()), draw => replayTimelines(draw, noteHistoryActivity), toolGaps.mark),
                { refresh: whole && back });
            drawOwedTimelines();
            return replayed;
        }), back, showEvent);
        if (back) quietCards.back();
        if (back) replies.earlier?.back();
        if (back && !opened && canReadLive()) void roomProfile.refreshPreferences();
        rowReceipts.shown();
        reviewHydrator.resume();
        historyControls.showNotice();
        looks.show(opened);  // after the kept frames: theirs was the look that ended
        if (!reading.pending) requestAnimationFrame(() => !destroyed && attended() && offerExposedRead());
    };
    const unwatch = looks.watch(document, window, { left: () => leaving, shown: present,
        hidden: () => { rowReceipts?.suspend(); cardHide += 1; reading.land(() => 0, reading.arriving); historyResyncScheduler.cancel(); holdHidden(); },
        focused: offerExposedRead });

    function discloseLine(record, key, open = true, requested = false) {
        const keys = record.expandedLineKeys, turned = keys.has(key) !== open;
        if (open) keys.add(key); else keys.delete(key);
        const item = open && record.items.find(row => row.lineKey === key);
        const read = item && owesFullRead(item, record) && (requested || !(item.fullReadError || item.fetchedParts))
            ? item._fetchingFull ||= fetchFullLineOutput(item, record) : undefined;
        if (turned || read) renderLiveCardTimeline(record);
        return read;
    }

    async function fetchFullLineOutput(item, record) {
        // Repaint a closed line when Show full becomes Details.
        if (await readLineFull(item, summarizeSubagentCardFrame) && record.alive()
            && (record.expandedLineKeys.has(item.lineKey) || !owesFullRead(item, record))) {
            (leaving ? oweTimeline : renderLiveCardTimeline)(record);
        }
        reading.position();
    }

    // A quiet read asked for and not landed: a room hidden or left sends none, its return asks again.
    let asked = null;
    function scheduleHistorySync(reason) {
        if (destroyed || isReplayActive()) return;
        asked = { reason };
        if (!leaving && !document.hidden) historyResyncScheduler.schedule(liveCardBound.isArmed(), asked);
    }

    const historyResyncScheduler = createHistoryResyncScheduler({
        isReplayActive,
        // Re-arm if the joined sync fetched its window before the arm.
        run: tags => {
            const sent = asked;
            historyPager.read({ ...tags, current: canReadLive }).catch(() => false).then(landed => {
                if (landed && asked === sent) asked = null;
                if (!destroyed && !leaving && lastHistorySyncSucceeded && liveCardBound.isArmed()) scheduleHistorySync('bound_recheck');
            });
        },
    });

    function applyLiveCardState(summary, groupId, rawTs) {
        return withStableViewport(() => applyLiveCardStateMutation(summary, groupId, rawTs));
    }

    function applyLiveCardStateMutation(summary, groupId, rawTs) {
        const ts = normalizeLogTs(rawTs);
        const nextGroupId = groupId || activeLiveGroupId || 'active';
        const record = getLiveCardRecord(nextGroupId);
        const before = captureLiveCardProjection(record);
        const typingBefore = typingVisible();
        let timelineChanged = false;
        const nextPhase = summary.phase || '';
        const closedPhase = record.finished && !isTerminalTaskPhase(nextPhase, summary.terminal) ? replayTerminalPhase(record) : '';
        const initialContent = record.finished && (!record.updates || (summary.human && !record.lastHumanHeadline));
        // A closed card drops a late live row (below); saved narration joins its timeline and may name it.
        const newest = !summary.timelineOnly && (!closedPhase || initialContent || _historyRow?.history_id)
            && reconcileAuthoredHeadline(record, summary, rawTs, _historyRow?.history_position, authoredLine);
        const heard = record.isSubagent && !summary.terminal && hearHelper(record, summary, rawTs);
        if (summary.timelineOnly || _historyRow?.history_id && record.updates > 0 && !initialContent && !summary.terminal
                && (record.finished || _historyAppending
                    || Date.parse(rawTs) < Date.parse(record.latestSourceTs || ''))) {
            const changed = applyEarlierChildLine(record, summary, _historyRow, ts, rawTs);  // a saved row merges by its source
            reanchorTaskCard(record, rawTs);
            if (changed) { renderLiveCardTimeline(record); updateLiveCardCount(record); }
            if (newest || summary.lent) syncCardHeadline(record);
            if (heard) renderLiveCardMeta(record);
            return changed || liveCardProjectionChanged(before, record);
        }
        const call = summary.toolCall;
        const foldView = call && applyToolObservation(record, call);
        const settlement = call && record.toolFold.calls.get(call.key)?.settlement;
        if (settlement && (call.fact === 'wait_ended' || call.fact === 'settled'
                && (call.status !== settlement.status || Boolean(call.hostError) !== settlement.hostError))) {
            summary = { ...summary, visible: false }; // the accepted settlement owns the diagnostic
        }
        if (closedPhase && !initialContent) {
            if (foldView) {
                upsertToolFoldRow(record, foldView, ts, rawTs);
                // A plain error arriving after the ending stays in the fold, just as on replay.
                const plainError = call.status === 'error' && summary.phase === 'error' && !call.hostError
                    && !summary.hostRefusedStep && !['run_command', 'run_script'].includes(call.tool);
                if (!plainError && call.fact === 'settled' && summary.visible && summary.headline) placeToolDiagnostic(record, summary, ts, rawTs);
                renderLiveCardTimeline(record);
                updateLiveCardCount(record);
                if (!record.isSubagent) reanchorTaskCard(record, rawTs);
            }
            if (summary.modelExecution) takeExecution(record, summary.modelExecution);
            renderLiveCardMeta(record, summary.costProjection);
            return liveCardProjectionChanged(before, record);
        }
        if (!closedPhase && (summary.terminal
                || frameObservesPhase(record, summary, !isReplayActive() && !_syncPass1Active))) {
            restoreCardActivity(record);
            if (!summary.terminal && (!record.isSubagent || wsUp())) {
                if (!record.isSubagent || observeChildPhase(record, summary.phase)) record.livePhaseAt = Date.now();
                record.lastLiveObservedAt = Date.now();
                missingManagedTaskIds.delete(nextGroupId);
            }
        }
        markReviewAnchor(record);
        if (foldView?.clearedNotice) { renderLiveCardTimeline(record); timelineChanged = true; }

        if (!record.isSubagent) {
            if (!closedPhase) activeLiveGroupId = nextGroupId;
            reanchorTaskCard(record, rawTs);
        }
        record.updates += 1;
        const wasFinished = record.finished;
        // Empty frames name nothing (#1369).
        const headline = summary.headline || record.lastHumanHeadline || '';
        const syntheticKey = summary.dedupeKey || `${summary.phase || 'working'}|${headline}|${summary.body || ''}`;
        const isLegacyParentSubagentKey = syntheticKey.startsWith('parent-subagent:');
        // Failure/timeout update one row; success feeds the fold.
        const inPlaceByKey = isLegacyParentSubagentKey
            || ['subagent-lifecycle:', 'subagent-progress:', 'subagent-result:', 'task_done|', 'tool:']
                .some((prefix) => syntheticKey.startsWith(prefix));
        if (!isLegacyParentSubagentKey) {
            record.finished = Boolean(closedPhase) || isTerminalTaskPhase(nextPhase, summary.terminal);
        }
        if (summary.model) record.agentModel = summary.model;
        // Keep the observed initiator.
        if (summary.initiator) record.initiator = summary.initiator;
        noteOrigin(record, summary, summary.placeOrigin);
        if (summary.continueRequester) record.continueRequester = summary.continueRequester;

        // Only task facts own the outcome chip under a hold; failed tools are diagnostics.
        noteObservedEnding(record, summary);
        const desiredPhase = desiredLiveCardPhase(record, closedPhase || (record.finished ? summary.phase || 'done' : ''));
        setLiveCardPhase(record, desiredPhase.phase, desiredPhase.text, desiredPhase.className,
            desiredPhase.secondary);
        // Collapsed: voice or outcome cause, never host notes; a cleared late cause restores voice. Expand keeps all activity.
        const cause = record.isSubagent || summary.human || !summary.terminal ? '' : String(summary.activityPreview || '').trim();
        if (!record.isSubagent) {
            syncOutcomeActivity(record, summary, boundActivityPreview(cause), asPanel && !isPortal(record) && Boolean(summary.providerIncident));
        } else if (summary.terminal) endWords(record, summary, rawTs);
        syncCardHeadline(record);

        const shouldRenderLine = summary.visible !== false && Boolean(headline || summary.body);
        let timelineUpdate = 'none';
        let patchIndex = -1;
        if (_historyRow?.history_id) {
            if (mergeHistoricalTimelineItem(record, summary, _historyRow, ts)) timelineUpdate = 'render';
        } else if (shouldRenderLine && !syntheticKey.startsWith('tools|')) {
            ({ timelineUpdate, patchIndex } = updateLiveTimelineItem(record, summary,
                { ts, rawTs, syntheticKey, headline, inPlaceByKey }));
            if (summary.pendingRow) rowReceipts?.cardPending(record, summary.pendingRow);
        }
        // Failures keep their row and feed the fold.
        if (foldView && !_historyRow?.history_id) {
            const fold = upsertToolFoldRow(record, foldView, ts, rawTs);
            if (timelineUpdate === 'none') ({ timelineUpdate, patchIndex } = fold);
            else if (!['none', 'duplicate-skip'].includes(fold.timelineUpdate)) timelineUpdate = 'render';
        }
        updateLiveCardCount(record);
        // Cost does not move the activity clock, nor does a helper's late frame turn it back.
        if (ts && (summary.human || summary.reasoning || cause)
            && !(record.isSubagent && isoMicros(rawTs) < isoMicros(record.latestActivityRaw))) record.latestActivityTs = ts, record.latestActivityRaw = rawTs || '';
        if (summary.requestedExecutor) record.requestedExecutor = summary.requestedExecutor;  // the child's selection
        const chip = summary.executorChip, adopt = chip && !keepStickyExecutorChip(record.executorChip, chip);
        record.executorChip = cardExecutorChip(record, adopt ? chip : null);
        // Coordinator facts outlive the chip: recorded ones over a pre-evidence chip's.
        const drafted = chip?.coordinator;
        if (summary.coordinator || drafted) record.coordinator = { ...drafted, ...record.coordinator, ...summary.coordinator };
        if (summary.modelExecution) takeExecution(record, summary.modelExecution);
        if (summary.effort) record.effort = summary.effort;
        record._lastFrameMeta = Array.isArray(summary.meta) ? summary.meta : [];
        if (rawTs) record.latestSourceTs = rawTs;
        if (!isReplayActive()) executorWords(record);  // a page's rows are read together, at its end
        renderLiveCardMeta(record, summary.costProjection);
        const lastItem = record.items[record.items.length - 1];
        if (timelineUpdate === 'render' || record._timelineDirty) {
            timelineChanged = renderLiveCardTimeline(record);
        } else if (timelineUpdate === 'append' && lastItem) {
            timelineChanged = appendTimelineItem(lastItem, record);
        } else if (timelineUpdate === 'patch-last' && lastItem) {
            timelineChanged = patchLastTimelineItem(lastItem, record);
        } else if (timelineUpdate === 'patch-at' && patchIndex !== -1) {
            timelineChanged = patchTimelineItemAt(record.items[patchIndex], record);
        }
        ensureLiveCardVisible(record);
        // Log task_done bypasses finishLiveCard; settle Cancel and its marker.
        if (record.finished) settleLiveCard(record, wasFinished);
        syncChatStatus();
        return Boolean(timelineChanged
            || typingBefore !== typingVisible()
            || liveCardProjectionChanged(before, record));
    }

    function finishLiveCard(groupId = '', phase = '') {
        return withStableViewport(() => finishLiveCardMutation(groupId, phase));
    }

    // Author controls end; paid-review waits retain their own lifetime.
    function settleLiveCard(record, wasFinished) {
        record.root.dataset.finished = '1';
        endLetters(messagesDiv, record.groupId);  // its open letters are read no more (peer_letter_card.js)
        if (record.toolFold) {
            upsertToolFoldRow(record, noteToolHostMetrics(record, {}), '', '');
            renderLiveCardTimeline(record);
        }
        cancelableTaskIds.delete(record.groupId);
        missingManagedTaskIds.delete(record.groupId);
        syncCancelRunButton(record);
        paintCardModel(record, null);
        modelWaits.finish(record.groupId);
        syncLiveCardToggle(record);
        ensureLiveCardVisible(record);
        // A lost task_done is healed only by refetching; a block nobody sees
        // owes no refetch.
        if (!wasFinished && blockVisible(record)) scheduleHistorySync('settled');
        if (!wasFinished && record.isSubagent) hydrateOpenSettledChild(record, hydrateCardReviews);
    }

    function finishLiveCardMutation(groupId = '', phase = '') {
        const record = groupId ? liveCardRecords.get(groupId) : null;
        if (!record) return false;
        const before = captureLiveCardProjection(record);
        const typingBefore = typingVisible();
        setHistoricalUnavailable(record, false);
        markReviewAnchor(record);
        const wasFinished = record.finished;
        record.finished = true;
        record.finalizingHold = false;
        const presentation = taskPresentation(phase || 'done', toldNobody(record));
        setLiveCardPhase(record, presentation.phase, presentation.headline);
        syncCardHeadline(record); renderLiveCardMeta(record);
        settleLiveCard(record, wasFinished);
        if (activeLiveGroupId === record.groupId) activeLiveGroupId = '';
        syncChatStatus();
        return Boolean(typingBefore !== typingVisible()
            || liveCardProjectionChanged(before, record));
    }

    function appendTaskSummaryToLiveCard(msg, { currentOutcome = false, drawn = true } = {}) {
        const taskId = msg?.task_id || '';
        const rawTs = msg?.ts || msg?.revision || '';
        // Unkeyed summaries keep durable/log evidence but close no card.
        if (!taskId) return false;
        const record = getLiveCardRecord(taskId);
        let changed = Boolean(record.reviewController?.updateMany(reviewGroupsFromTaskDetail(msg, taskId)));
        if (!acceptLiveFrame(msg, isReplayActive(), () => record, (card, words) => { changed = noteTaskDetails(card, words) || changed; })) {
            return renderLiveCardMeta(record, taskCostProjection(msg, rawTs)) || changed;
        }
        changed = applySuggestedName(msg) || changed;
        const finalizing = msg?.task_phase === 'finalizing' || msg?.outcome_final === false;
        // `currentOutcome` marks the host's composed selected ending: the count it carries is a record.
        changed = noteToolMetrics(taskId, msg, rawTs, { recorded: currentOutcome }) || changed;
        msg = { ...quietFacts(record), ...msg };
        const view = portals.summary(record, msg, taskTerminalSummary(msg));
        changed = noteTaskDetails(record, msg) || changed;
        if (finalizing && !record.finished) record.finalizingHold = true;
        // Early outcome on a borrowed history row paints the chip without placing an ending.
        const visible = drawn && (!finalizing || !isReplayActive() || msg.system_type === 'task_summary');
        changed = applyLiveCardState(
            { ...view, visible, currentOutcome, costProjection: taskCostProjection(msg, rawTs) },
            taskId, rawTs,
        ) || changed;
        return (!finalizing && finishLiveCard(taskId, view.phase)) || changed;
    }

    // Child lineage retains model-less updates; child finality is independent (child_lineage.js).
    const lineage = createChildLineage({ records: liveCardRecords,
        nest: (id, { parentId, role }) => ensureLiveCardVisible(getSubagentCardRecord(id, parentId, role)),
        repaint: cards => cards.forEach(card => { syncCardHeadline(card); renderLiveCardMeta(card); }), regroup: taskMaps.regroup });
    const { children: subagentChildParents, ended: subagentTerminalChildren, registerChild, learnSubagentLineage, childTitle } = lineage;
    const knownChild = id => subagentChildParents.has(id);
    const cardRows = new WeakSet(), childBubbles = createChildBubbles();  // rows replay put in a card: no saved text
    const cardEvidence = createCardEvidence(messagesDiv);  // a parent card's own rows (A5)
    const summarizeSubagentCardFrame = createSubagentCardSummarizer(
        id => subagentChildParents.get(id), id => liveCardRecords.get(id)?.requestedExecutor,
    );

    function renderLiveCardMeta(record, costProjection = null) {
        if (record && costProjection) record.costMeta = mergeStickyCostMeta(record.costMeta, costProjection);
        return renderCardMeta(record, { agentModel: record?.isSubagent
            ? subagentChildParents.get(record.groupId)?.model : record?.agentModel, kept: localeSelection, retained: self?.keptRanges });
    }

    function updateLiveCardFromProgressMessage(msg, grantCancelAuthority) {
        if (msg?.system_type === 'task_checkpoint') return updateLiveCardFromLogEvent({ ...msg, type: 'task_checkpoint', is_progress: false });
        if (msg?.system_type === 'subagent_admission_notice') msg = admissionRefusalRow(msg);  // its parent's row, never the child's
        const taskId = msg?.task_id || '';
        const rawTs = msg?.ts || new Date().toISOString();
        if (!taskId) return false;
        modelWaits.observe(taskId, msg);
        let changed = !isReplayActive() && noteToolMetrics(taskId, msg, rawTs);
        // Only host-attested progress grants Stop authority.
        if (grantCancelAuthority === true && msg.cancelable === true) {
            changed = markTaskCancelable(String(taskId), attemptOf(msg)) || changed;
        }
        const lifecycleParent = taskKey(msg.parent_task_id);
        if (msg.subagent_event && lifecycleParent) {
            const updated = updateSubagentCardFromEvent(msg, rawTs);
            if (updated !== undefined) return Boolean(changed || updated);
        }
        // An admission refusal belongs to its addressed parent even when that parent is itself a child.
        if (subagentChildParents.has(taskId) && msg.system_type !== 'subagent_admission_notice') {
            return Boolean(routeSubagentProgressToCard(taskId, msg) || changed);
        }
        const summary = rootProgressSummary(msg);
        if (!summary) return changed;
        if (!summary.activity) Object.assign(summary, lineReplyFields(msg));
        if (msg.refusalKey) summary.dedupeKey = summary.replyAddress || summary.pendingRow || summary.dedupeKey;
        changed = queueTaskLiveUpdate(withTaskCostMeta(summary, msg, { rawTs }), taskId, rawTs) || changed;
        changed = applySuggestedName(msg, taskId) || changed;
        // Outcome survives a lost summary even while post-work keeps controls live.
        if (
            (msg.task_phase === 'finalizing' || (!isReplayActive() && taskDoneIsTerminal(msg)))
            && (msg.outcome_axes || msg.review_projection || msg.reason_code)
        ) {
            changed = appendTaskSummaryToLiveCard(msg) || changed;
        }
        return changed;
    }

    const updateSubagentCardFromEvent = childLifecycleWriter({
        registerChild, routeSubagentProgressToCard, summarizeSubagentCardFrame, subagentTerminalChildren,
        getSubagentCardRecord, attachTaskDetailReviews, queueTaskLiveUpdate,
        isReplayActive,
    });

    const childCard = (id, ts) => { const { parentId, role } = subagentChildParents.get(id); return getSubagentCardRecord(id, parentId, role, ts); };
    // A known child's own (non-lifecycle) progress updates the linked child card.
    function routeSubagentProgressToCard(childId, msg, ownLine = false) {  // ownLine: the child's own words
        const content = String(msg?.content || msg?.text || '').trim();
        if (!content) return false;
        const rawTs = msg?.ts || new Date().toISOString();
        const record = childCard(childId, rawTs);
        if (ownLine && isChildAnswer(record, msg)) return false;
        const preserveTerminal = Boolean(record?.finished && (ownLine || subagentTerminalChildren.has(childId)));
        // Replay can show progress after terminal; omit `status=running` when history knows the child's final state.
        const summary = summarizeSubagentCardFrame(msg, childId, { content, text: content, subagent_event: 'running',
            status: preserveTerminal ? '' : (msg?.status || '') }, rawTs);
        if (!summary) return false;
        summary.attempt = attemptOf(msg, true);
        // Live notes replace in place; every saved child line keeps its address.
        if (!summary.activity) Object.assign(summary, lineReplyFields(msg));
        const occurrence = `${childId}:${rawTs}:${content}`;
        if (summary.reasoning) summary.dedupeKey = `reasoning:${occurrence}`;
        else if (!summary.activity) {
            summary.occurrenceKey = ownLine ? childLineKey(childId, msg, rawTs) : `subagent-line:${occurrence}`;
            summary.dedupeKey = ownLine || _historyRow?.history_id ? summary.occurrenceKey : childProgressKey(record, summary.occurrenceKey);
        }
        if (preserveTerminal && !(isReplayActive() || _historyRow?.history_id)) Object.assign(summary, { phase: replayTerminalPhase(record), terminal: true, activityPreview: '' });
        return queueTaskLiveUpdate(summary, childId, rawTs);
    }

    function routeSubagentFinalMessageToCard(childId, msg, ending) {
        const text = String(msg?.content || msg?.text || '').trim();
        const rawTs = msg?.ts || new Date().toISOString();
        const record = childCard(childId, rawTs);
        if (drawOwedLine(childId, takeChildAnswer(record, msg, attemptOf, ending?.stamp))) return true;
        const summary = summarizeSubagentCardFrame(msg, childId, { content: '', text: '', result: text, subagent_event: 'completed' }, rawTs);
        if (!summary) return false;
        if (text) Object.assign(summary, lineReplyFields(msg));
        summary.dedupeKey = `subagent-result:${childId}`;
        if (ending || record.finished) Object.assign(summary, { phase: ending?.phase || replayTerminalPhase(record), terminal: true });
        return queueTaskLiveUpdate(summary, childId, rawTs);
    }

    // A line takeChildAnswer owes, drawn under its saved identity; whether its row is that line.
    function drawOwedLine(childId, owed, replayed = _historyRow) {
        if (owed?.words) _historyRow = owed.words, routeSubagentProgressToCard(childId, owed.words, true), _historyRow = replayed;
        owed?.keep?.();
        return owed?.own;
    }

    // A child's card from its task_done or a late review's current outcome (log frames without subagent metadata).
    function routeSubagentTerminalToCard(childId, evt, stored = false, phase) {
        const info = subagentChildParents.get(childId);
        if (!info) return false;
        const record = liveCardRecords.get(childId);
        if (stored) noteHandoverAttempt(record, evt, withStableViewport, true);
        // The card's ending decides; a frame that moved none (nonterminal) speaks only as a later numbered attempt.
        else if (record) drawOwedLine(childId, takeChildAnswer(record, record.answerRow, attemptOf,
            attemptOf(evt) > record.replayedEnding?.attempt ? { attempt: attemptOf(evt) } : record.replayedEnding));
        const alreadyFinished = record?.finished;
        const updated = Boolean(updateSubagentCardFromEvent(terminalChildFrame(childId, info, evt, phase), evt.ts || evt.timestamp));
        if (!stored && alreadyFinished && taskDoneIsTerminal(evt)) hydrateOpenSettledChild(record, hydrateCardReviews);
        return updated;
    }

    const drawLetter = row => letterRow(row, messagesDiv, addMessage, liveCardRecords, replies, roomVisit);
    function updateLiveCardFromLogEvent(evt) {
        if (!evt) return false;
        if (drawLetter(evt)) return true;
        const eventType = evt.type || evt.event || '';
        const progress = eventType === 'send_message' && evt.is_progress === true;
        if (evt.system_type === 'task_checkpoint' || (progress && evt.card_row)) {
            const placed = attachCardRow(evt, evt.ts || '');
            if (placed !== undefined) return placed;
        }
        if (eventType === 'history_retention' || evt.review_overrides) {
            return withStableViewport(() => noteTaskDetails(liveCardRecords.get(taskKey(evt.work_task_id || evt.task_id)), evt));
        }
        const reference = admitCardMetadata(evt);
        if (reference !== undefined) return reference;
        // owner_hurry.py marks an existing card, never progress.
        if (eventType === 'owner_hurry') return markOwnerHurry(ownerHurryProjection(evt).applied ? liveCardRecords.get(getLogTaskGroupId(evt)) : null);
        if (!isGroupedTaskEvent(evt)) return false;
        const taskId = getLogTaskGroupId(evt) || '', late = evt.current_outcome;
        if (!taskId) return false;
        const rawTs = late?.revision || evt.ts || evt.timestamp || new Date().toISOString();
        // Skill lifecycle belongs to its explicit owner.
        const review = attachReviewFromRow(evt, rawTs, progress);
        if (review !== undefined) return review;
        // Preserve the legacy projection of log notes that do not name a dialogue row.
        if (progress && evt.task_id && evt.system_type !== 'task_checkpoint'
                && (evt.row_address || evt.pending_row || evt.stored_history_id)) {
            learnSubagentLineage(evt);
            return updateLiveCardFromProgressMessage(evt, false);
        }
        let changed = false;
        const prior = liveCardRecords.get(taskId), wasFinished = prior?.finished, attempt = prior?.cardAttempt;
        const ending = late || eventType === 'task_done', previousEnd = prior?.replayedEnding?.attempt;
        if ((late && !lateOutcomeIsCurrent(prior, evt)) || ((ending || eventType === 'task_started')
                && !acceptLiveFrame(evt, isReplayActive(), () => getLiveCardRecord(taskId), (card, words) => { changed = noteTaskDetails(card, words); }))) {
            const journal = evt.tool_evidence && noteToolMetrics(taskId, { tool_evidence: evt.tool_evidence }, '');
            return renderLiveCardMeta(liveCardRecords.get(taskId), taskCostProjection(evt, rawTs)) || Boolean(journal) || changed;
        }
        if (wasFinished && !liveCardRecords.get(taskId)?.finished) concludedDirectActivities.delete(taskId);
        if (eventType === 'task_started' && attemptOf(evt) > (attempt ?? 0)) cancelableTaskIds.delete(taskId);
        const metrics = late || evt;
        changed = ((metrics.tool_evidence || Number.isInteger(metrics.rounds)
            || ['task_metrics_event', 'task_eval', 'task_done'].includes(eventType)) && noteToolMetrics(taskId, metrics, rawTs)) || changed;
        const child = knownChild(taskId);
        if (child && ending) {
            if (!late && !isReplayActive()) bindLiveChildAnswer(prior, evt, attemptOf, previousEnd);
            return routeSubagentTerminalToCard(taskId, { ...evt, ...(late && attestedOutcome(evt)), ts: rawTs }) || changed;
        }
        const summary = summarizeChatLiveEvent(evt);
        // Finished children still receive settled costs.
        if (child && subagentTerminalChildren.has(taskId) && !summary?.toolCall && eventType !== 'task_cost_finalized') return false;
        if (child && eventType === 'task_cost_finalized') hydrateOpenSettledChild(liveCardRecords.get(taskId), hydrateCardReviews, true);
        else if (child && summary) noteStep(childCard(taskId, rawTs), evt);
        if (!child || summary) changed = attachTaskDetailReviews(taskId, late ? { ...late, task_id: taskId } : evt) || changed;
        if (!summary) return changed;
        const replace = eventType === 'task_done' || eventType === 'task_cost_finalized';
        const queued = queueTaskLiveUpdate(withTaskCostMeta(summary, evt, { replace, rawTs }), taskId, rawTs);
        if (child) return Boolean(changed || queued);
        const subagentChanged = updateSubagentCardFromEvent(evt, rawTs);
        // Host-attested Stop facts also travel on tool-only turns.
        if (evt.cancelable === true) markTaskCancelable(taskId, attemptOf(evt));
        if (eventType === 'task_done' && summary.terminal) {
            recordTerminalActivity(taskId, summary.phase);
            syncChatStatus();
        }
        return Boolean(changed || queued || subagentChanged);
    }

    function addMessage(text, role, markdown = false, timestamp = null, isProgress = false, opts = {}) {
        const { meta, ts, legacyKey, messageKey, deliveryKey } = messageIdentity(text, role, timestamp, isProgress, opts, chatId);
        const look = { markdown, isProgress, meta, legacyKey, opts };
        const bubbles = () => [...messagesDiv.querySelectorAll('.chat-bubble')];
        const delivered = deliveryKey && seenMessageKeys.has(deliveryKey) && bubbles().find(node => node.dataset.deliveryId === opts.deliveryId);
        if (delivered) { const named = openAnswerAt(delivered, opts.projectRowAddress); return recordBubble(delivered) || named; }
        const prior = opts.receiptTarget || findPriorBubble(bubbles, historyNodes, opts, replayKeys, legacyKey, chatId);
        if (prior && (opts.historyId || isReplayActive())) {
            const placed = opts.receiptTarget ? recordBubble(prior) : (rememberMessageKey(messageKey), false);
            const changed = drawTextBubble.reconcile(prior, text, role, look);
            rowReceipts?.drew(prior, arguments);
            noteBubbleKeys(prior);
            return chatDecision.renderRoutingDecision(prior, opts.chatAnnotation, false, opts.readOrder) || changed || placed;
        }
        if (prior) {
            const revised = drawTextBubble.revise(prior, text, role, look);
            if (revised) { rememberMessageKey(messageKey); noteBubbleKeys(prior); }
            return revised;
        }
        if (messageKey && seenMessageKeys.has(messageKey)) return false;
        const matched = opts.historyId && priorHistoryBubble(bubbles, opts, replayKeys, legacyKey, chatId);
        if (matched) {
            // A later version keeps its first row's place; that bubble holds its history row (holdsHistory).
            const placed = opts.reply?.version_of ? stampVersion(matched, opts.reply, opts.historyId) : recordBubble(matched);
            chatDecision.renderRoutingDecision(matched, opts.chatAnnotation, false, opts.readOrder);
            const changed = drawTextBubble.reconcile(matched, text, role, { ...look, adopt: true });
            rowReceipts?.drew(matched, arguments);
            noteBubbleKeys(matched);
            return placed || changed;
        }
        const { bubble, rich } = drawTextBubble(text, role, { ...look, ts });
        rowReceipts?.drew(bubble, arguments);
        insertMessageNode(bubble, { forceStick: !!opts.forceStick });
        if (role === 'assistant' && !isProgress && !_historyAppending && (historyLoaded || !isReplayActive())
                && !opts.originProjected && !opts.evidenceRef && (!opts.systemType || opts.reply?.completion_answer)) reading.replyArrived(bubble);
        if (rich) enhanceMountedMarkdown(bubble);
        chatDecision.renderRoutingDecision(bubble, opts.chatAnnotation);
        if (isMain) reconcilePortalNotes(messagesDiv, bubble);
        rememberMessageKey(messageKey); noteBubbleKeys(bubble);
        if (deliveryKey) rememberMessageKey(deliveryKey);
        if (opts.pending) ownerSends.sent(meta.clientMessageId, bubble);
        return bubble;

        function recordBubble(node) {
            const positioned = stampHistoryNode(node, opts.historyId, opts.historyPosition);
            noteBubbleKeys(node);
            rememberMessageKey(messageKey);
            return positioned && insertMessageNode(node, { reorderExisting: true });
        }
    }

    const ownerSends = createOwnerSendReceipts({ feed: messagesDiv, chatId, unconfirmed, replies, composer: () => composer,
        sessionId: chatSessionId, write: withStableViewport, pending: pendingSubmissions });

    // Host-owned empty state: never a bubble, a history row or a model reply.
    const emptyWelcome = isMain ? mountEmptyChatWelcome(messagesDiv) : null;

    const historicalTerminals = new Map();
    const pendingHistoryUpserts = new Map();
    const pendingLiveEvictions = new Set();
    function releaseLiveOverflow() {
        // Every card is judged as the reader sees the page, before the first one leaves.
        const due = [...pendingLiveEvictions].filter((id) => {
            const record = liveCardRecords.get(id);
            if (!record) { pendingLiveEvictions.delete(id); return false; }
            return !(record.historyIds?.size || activeDirectActivities.has(id)
                    // A retained successor still owns this physical episode's content/controller.
                    || record.episodeDisclosure?.isConnected
                    || (!record.finished && !record.historicalUnavailable)
                    || isProtected(record.root));
        });
        for (const id of due) {
            forgetLiveCard(id);
            pendingLiveEvictions.delete(id);
        }
    }
    function applyHistoryMessages(messages, { archived = false, direction = '', anchor = null, requestedAt, readOrder, quiet, coverage, requestCursor, window: bounds } = {}) {
        readReceipt.drew();  // a shared read waits for a paint of these rows
        let sourceRows = messages;  // even rows withheld from replay carry their exact identity
        const insertions = direction === 'older' || direction === 'around' ? new Map() : null;
        let work = false;
        const prior = captureReplayPresentation(messagesDiv, liveCardRecords, historyLoaded && !archived, Boolean(insertions));
        historyInsertions = insertions;
        replayOrder = readOrder ?? 0;
        _historyAppending = archived;
        liveCardBound.beginReplay();
        try {
            batch(() => {
                preview.retire();
                cardRowAnchors.beginPage(direction, anchor);
                replayKeys = createReplayKeys();
                noteBubbleKeys(messagesDiv);
                replaySelection = keepSelection(document);
                cardEvidence.replay(messages, direction);
                lineage.learnPage(messages, bounds?.teams);
                // Bubbles a known child's lineage claims move to its card; held ones wait (createChildBubbles).
                const { rows, olds, held } = childBubbles.due(messages, knownChild, messagesDiv);
                messages = (sourceRows = rows).filter(row => {
                    cardRows.delete(row);  // placed anew by each replay
                    const old = olds.get(row);
                    return !old?.isConnected || leaveBubble(row, old, held.has(row)) || !cardRows.add(row);
                });

                const endings = historyEndings = replayedTerminalRecords(messages, liveCardRecords, historicalTerminals);
                // First pass builds card state without DOM insertion.
                _syncPass1Active = true;
                try { for (const msg of messages) {
                    _historyRow = msg;
                    if (['quiz_answer', 'quiz_closed'].includes(msg.system_type)) chatDecision.applyQuizStateFrame(messagesDiv, { ...msg.quiz, task_id: msg.task_id }, { requestedAt });
                    if (msg.system_type !== 'task_evidence' && (isReplayEvidenceRow(msg) || msg.system_type === 'project_question_pointer')) continue;
                    if (msg.role !== 'user' && (msg.is_progress
                            || ['task_summary', 'task_evidence'].includes(msg.system_type)
                            || ['task_metrics_event', 'task_eval', 'task_done'].includes(msg.type || msg.event))) {
                        noteToolMetrics(msg.task_id, msg, msg.ts, { attempt: endings.get(msg.task_id)?.stamp.attempt });
                    }
                    if (admitCardMetadata(msg) !== undefined) continue;
                    if (attachReviewFromRow(msg, msg.ts, false, requestCursor) !== undefined) continue;
                    if (attachCardRow(msg, msg.ts || '') !== undefined) {
                        cardRows.add(msg);  // pass 2 mounts it
                        continue;
                    }
                    // Placement precedes progress; later rows may create the card.
                    if (placedCardRow(msg)) continue;
                    const taskId = msg.task_id || '';
                    if (!taskId || msg.peer_letter_card) continue;
                    if (msg.is_progress) {
                        applySuggestedName(msg, taskId);
                        const count = coverage?.spans?.chat === null ? liveCardRecords.get(taskId)?.items.length ?? 0 : Infinity;
                        const ongoing = !msg.task_terminal_status && msg.task_phase !== 'finalizing';
                        updateLiveCardFromProgressMessage(msg, ongoing && msg.project_mirror !== true);
                        const card = liveCardRecords.get(taskId);
                        // Untyped progress is legacy narration (log_events.js).
                        if ((msg.narration ?? true) === true && card?.items.length > count) prior.told(card);
                        if (msg.review_overrides) noteTaskDetails(card, msg);
                        if (ongoing && card && !card.isSubagent && !isPortal(card) && !activeDirectActivities.has(taskId)
                                && setHistoricalUnconfirmed(card)) {
                            syncCancelRunButton(card);
                            renderLiveCardMeta(card);
                        }
                        if (card && historicalTerminals.has(taskId)) card.historicalTerminal = historicalTerminals.get(taskId);
                        continue;
                    }
                    if (msg.system_type === 'task_summary') {
                        if (endings.has(taskId) || msg.task_phase === 'unfinished') getLiveCardRecord(taskId);
                        else appendTaskSummaryToLiveCard(msg);
                    }
                } } finally { _syncPass1Active = false; _historyRow = null; }

                // Pass 2 inserts cards at the first visible task message, then finishes them.
                const insertedCardTaskIds = new Set();
                function mountReplayedCard(rec) {
                    ensureLiveCardVisible(rec, { reorderExisting: rec?._anchorOrderDirty });
                    if (rec) rec._anchorOrderDirty = false;
                }
                function insertCardIfNeeded(taskId) {
                    if (!taskId || insertedCardTaskIds.has(taskId)) return;
                    insertedCardTaskIds.add(taskId);
                    mountReplayedCard(liveCardRecords.get(taskId));
                }
                const addStoredRow = (msg, taskId, extra) => addMessage(msg.text, msg.role, !!msg.markdown, msg.ts || null, false, {
                    presenceContact: msg.presence_contact,
                    historyId: msg.history_id, historyPosition: msg.history_position,
                    systemType: msg.system_type || '', narration: msg.narration, taskId,
                    source: msg.source || '', initiator: msg.initiator || '',
                    senderLabel: msg.sender_label || '', senderSessionId: msg.sender_session_id || '', reply: msg, requestedAt, readOrder,
                    ...extra,
                });
                for (const msg of messages) {
                    _historyRow = msg;
                    const taskId = msg.task_id || '';
                    if (msg.system_type === 'project_question_pointer') { chatDecision.appendQuestionPointer(msg, { requestedAt: requestedAt ?? -Infinity, dispatchOrder: readOrder }); continue; }
                    if (isReplayEvidenceRow(msg)) continue;
                    // Owner-bound reviews attached in pass 1 are not terminal bubbles.
                    if (
                        admitCardMetadata(msg) !== undefined
                        || attachReviewFromRow(msg, msg.ts, true, requestCursor) !== undefined
                        // A record minted after its row in pass 1 takes the row here.
                        || cardRows.has(msg) || attachCardRow(msg, msg.ts || '') !== undefined
                    ) { cardRows.add(msg); continue; }
                    if (placedCardRow(msg)) {
                        addStoredRow(msg, taskId, { evidenceRef: cardRowEvidenceRef(msg) });
                        continue;
                    }
                    if (drawLetter(msg)) continue;
                    if (msg.is_progress) {
                        // Progress-only/failed tasks still anchor at their first event.
                        insertCardIfNeeded(taskId);
                        // Open post-task checkpoint replays as "Finalizing…".
                        if (msg.task_phase === 'finalizing') markLiveCardFinalizing(taskId, msg);
                        continue;
                    }
                    if (msg.system_type === 'task_summary') continue;
                    if (PROJECT_ROW_TYPES.has(msg.system_type)) {
                        portals.row(msg, msg.text, { historyId: msg.history_id, historyPosition: msg.history_position, taskId });
                        continue;
                    }
                    if (appendDelivery(msg, requestedAt)) continue;
                    const child = knownChild(taskId) && childCardRow(msg);
                    if (child) cardRows.add(msg);  // a line of its card, or its answer
                    if (child && childRowPlacement(msg) === 'line') {
                        insertCardIfNeeded(taskId); routeSubagentProgressToCard(taskId, msg, true); continue;
                    }
                    if (taskId && replayConcludesTask(msg)) {
                        insertCardIfNeeded(taskId);
                        if (child) routeSubagentFinalMessageToCard(taskId, msg, endings.get(taskId));
                        // A replayed early final must not finalize a root's card.
                        if (!child && msg.task_phase === 'finalizing') markLiveCardFinalizing(taskId, msg);
                        else if (!endings.has(taskId) && (child || !msg.historical_terminal || positiveTaskTerminalFact(msg))) {
                            finishLiveCard(taskId, msg.task_terminal_status ? taskTerminalPhase(msg) : replayTerminalPhase(liveCardRecords.get(taskId)));
                        }
                        if (child) continue;
                    }
                    // A durable routing receipt retires Sending like its live frame.
                    if (msg.chat_annotation && ownerSends.local(msg) && msg.client_message_id &&
                            (!msg.chat_annotation.source_row_address || msg.sender_session_id === chatSessionId)) {
                        pendingSubmissions.delete(String(msg.client_message_id));
                    }
                    addStoredRow(msg, taskId, {
                        clientMessageId: msg.client_message_id || '', attachments: msg.attachments,
                        projectId: msg.role === 'assistant' ? msg.project_id || '' : '', projectName: msg.project_name || '',
                        textPlaceholder: msg.text_placeholder === true,
                        originProjected: msg.origin_projected === true,
                        originId: msg.origin_id || '',
                        chatAnnotation: msg.chat_annotation || null,
                        skillReview: msg.system_type === 'skill_review' && msg.skill && msg.job_id
                            ? { skill: msg.skill, jobId: msg.job_id, ...(msg.record_id ? { recordId: msg.record_id } : {}) }
                            : null,
                    });
                    if (msg.role === 'user') ownerSends.confirm(msg);
                    else childBubbles.drawn(msg);
                }
                _historyRow = null;
                for (const [tid, ending] of endings) {
                    if (!ending) continue;
                    const record = liveCardRecords.get(tid);
                    if (!record) continue;
                    const { detail, phase, rich, stamp, drawn } = ending;
                    _historyRow = detail;
                    applyCardEnding(record, stamp, readOrder);
                    if (knownChild(tid)) { routeSubagentTerminalToCard(tid, detail, false, phase); continue; }
                    noteQuiet(record, detail);
                    insertCardIfNeeded(tid);
                    if (rich) appendTaskSummaryToLiveCard(detail, { currentOutcome: true, drawn });
                    else { applySuggestedName(detail, tid);
                        noteTaskDetails(record, detail); takeExecution(record, detail.model_execution); finishLiveCard(tid, phase); }
                }
                _historyRow = null;

                // Cards without terminal or census evidence remain unconfirmed.
                for (const [id, record] of liveCardRecords) {
                    mountReplayedCard(record);
                    if (executorWords(record)) renderLiveCardMeta(record);
                    if (!prior.hasCard(id) && !record.finished && !isPortal(record) && !currentActivity(record)) {
                        setHistoricalUnconfirmed(record);
                        syncCancelRunButton(record);
                        renderLiveCardMeta(record);
                    }
                }
                const lastRows = new Map();  // a task tree → its last saved row here; '' → the page's own last
                for (const row of messages) {
                    let ids = historyRowIds(row);
                    const tree = row.root_task_id || row.task_id;
                    // A helper's carrier has no address of its own: its card stands while its tree's last row here does, or
                    // this page's last where its task works on with no row left here.
                    if (ids.length) lastRows.set(tree, ids[0]).set('', ids[0]);
                    else if (row.system_type === 'task_evidence' && knownChild(row.task_id)) ids = [lastRows.get(tree) || lastRows.get('')].filter(Boolean);
                    const record = liveCardRecords.get(row.presentation_owner_task_id || row.task_id);
                    if (!record) continue;
                    const revision = row.current_outcome?.revision;
                    if (revision && !(isoMicros(revision) < isoMicros(record.latestSourceTs))) record.latestSourceTs = revision;
                    for (const id of ids) (record.historyIds ??= new Set()).add(id);
                }
                replayOrder = undefined;
                // Restore changed cards from one layout and selection snapshot.
                const dirty = [];
                for (const [id, record] of liveCardRecords) {
                    if (record._timelineDirty) dirty.push(record);
                    work ||= prior.landed(id, record, hasCardReadingContent(record));
                }
                measure(() => { const kept = keepSelection(document); return dirty.map(record => ({ scroll: timelineScroll(record), kept })); },
                    (before) => dirty.forEach((record, index) => {
                        const lines = insertions && before[index].scroll ? record.timelineEl.children.length : Infinity;
                        renderLiveCardTimeline(record, before[index]);
                        work ||= record.timelineEl.children.length > lines && record.timelineEl.isConnected
                            && !record.timelineEl.closest('[hidden], details:not([open]), [data-map-place="off"]');
                    }));
                if (prior.newActivity(quiet)) noteHistoryActivity();
            }, () => rowSleep.flush());
        } finally {
            _historyRow = null;
            historyEndings = null;
            replayOrder = undefined;
            _historyAppending = false;
            historyInsertions = null;
            replayKeys = null; replaySelection = null;
            cardEvidence.replayed();
        }
        rowReceipts?.readHistory(sourceRows);
        preview.placed(sourceRows);
        portals.refresh();
        syncChatStatus();
        if (insertions) {
            const landed = new Set([...insertions].filter(([node]) => node.parentNode === messagesDiv && !node.hidden).map(([, row]) => row));
            const at = anchor ? sourceRows.findIndex(row => historyRowIds(row).includes(anchor.history_id)) : -1;
            return { conversation: landed.size > 0, work, above: at > 0 && sourceRows.slice(0, at).some(row => landed.has(row)) };
        }
    }

    async function syncHistory({ fromReconnect = false, ...tags } = {}) {
        if (destroyed || leaving) return false;
        if (foreignProfile()) return false;  // the socket serves another profile: read nothing into this window (#3294)
        if (historySyncPromise) return historySyncPromise;
        historySyncPromise = (async () => {
            const current = roomVisit();
            const abort = historyReadAbort = new AbortController();
            const armedAtStart = liveCardBound.begin();
            const cardsAtStart = new Set(liveCardRecords.keys());
            // Replay can refill the feed without moving the reader's intent.
            const followingAtStart = reading.stick, generationAtStart = reading.generation;
            const landedAtStart = historyPager.arrivalsLanded(), recovering = !coverageCurrent();
            try {
                // No welcome until this read lands.
                emptyWelcome?.historyPending();
                // An empty feed shows the read in flight (#1102); a painted one stays.
                if (historyControls.beginRecent()) syncLoadOlderControl();
                const data = await fetchHistory(null, { signal: abort.signal, tags: { ...tags, mode: 'newest' } });
                // A closed, left or superseded room takes no late response.
                if (!current() || abort.signal.aborted || foreignProfile()) {
                    if (!abort.signal.aborted) lastHistorySyncSucceeded = false;
                    roomProfile.resetInitialHydration();
                    return false;
                }
                if (data.recentVersion < recentApplied) return lastHistorySyncSucceeded;
                const messages = Array.isArray(data.messages) ? data.messages : [];
                const oldRecentIds = retainedRecentIds();
                const admitting = data.recentVersion > recentApplied, nextIds = new Set(messages.flatMap(historyRowIds));
                const pagerBeforeRecent = historyPager.getState();
                const reader = readingHistory(), returning = reading.returning;
                const rechainRecent = admitting && catchUp.wouldConfirm(data) && (!reader || returning) && pagerBeforeRecent.initialized
                    && (returning || pagerBeforeRecent.away && (fromReconnect || recovering || pagerBeforeRecent.retryReturn)
                        || !pagerBeforeRecent.canNewer && [...oldRecentIds].some(id => !nextIds.has(id)));
                // Landed pages draw in applyPage; only a direct refresh needs its own draw here.
                const result = historyPager.acceptRecent(data, rechainRecent && { fromReconnect }, () => withHistoryRoomUpdate(() => {
                    applyHistoryMessages(messages, { requestedAt: data.requestedAt, readOrder: data.readOrder, requestCursor: data.page_cursor, window: data.window });
                    acceptRecentWindow(data, messages);
                }));
                if (result.drawFailed) throw result.error;
                if (admitting && !rechainRecent && !reader && !historyPager.getState().canNewer) releaseHistoryIds(oldRecentIds);
                // Arrivals that landed meanwhile may lie past this page: read them again.
                if (historyPager.arrivalsLanded() !== landedAtStart) void historyPager.read({ reason: tags.reason, decision: 'base_superseded' });
                // Replay and typing must restore the reading place before eviction measures visibility.
                if (armedAtStart) {
                    const represented = new Set(messages.map(row => row.presentation_owner_task_id || row.task_id));
                    for (const id of cardsAtStart) if (!represented.has(id)) pendingLiveEvictions.add(id);
                    withStableViewport(releaseLiveOverflow);
                }

                composer.seedInputHistory(messages);

                const wasFirstLoad = !historyLoaded;
                // The first source read opens at the newest message unless the reader moved.
                const opensAfterPreview = wasFirstLoad && followingAtStart && reading.generation === generationAtStart;
                historyLoaded = true;
                lastHistorySyncSucceeded = true;
                messagesDiv.dataset.historyHydrated = 'true';
                emptyWelcome?.historyRead(data.window?.complete === true);
                liveCardBound.settle({ rebuilt: wasFirstLoad || armedAtStart, size: liveCardRecords.size });
                modelWaits.retainCards(liveCardRecords);
                // Later hydration joins this successful source read.
                roomProfile.settleInitialHydration(historySyncPromise);
                syncLoadOlderControl();
                // A first opening follows the newest message (owner 2026-07-10,
                // 2026-10-05); an in-room intent still awaiting data lands first.
                if (reading.pending) {
                    updateMessagesPadding(false);
                    reading.position();
                } else if ((wasFirstLoad && reading.stick) || opensAfterPreview) {
                    updateMessagesPadding();
                    reading.followAfterLayout();
                }
                readReceipt.settle();
                roomProfile.noteCanonicalHistory(wasFirstLoad);
                return messages.length > 0;
            } catch (err) {
                if (!current() || abort.signal.aborted) { roomProfile.resetInitialHydration(); return false; }
                lastHistorySyncSucceeded = false;
                preview.failed(err);
                emptyWelcome?.historyRead(false);
                roomProfile.resetInitialHydration();
                // Migration keeps a calm note and retries through the existing 700 ms scheduler.
                historyControls.endRecent(err); syncLoadOlderControl();
                roomProfile.noteHistoryFailure(err);  // kept sends may still show, on current proof (chat_preview.js)
                if (isStoreMigrating(err)) { historyResyncScheduler.schedule(true, { reason: 'retry', detail: 'migrating' }); return false; }
                // A fetch that failed while the socket is down is that outage, not an error to report.
                const expectedDisconnect = ws?.ws?.readyState !== WebSocket.OPEN && err instanceof TypeError;
                if (!expectedDisconnect) console.error('Failed to load chat history:', err);
                return false;
            } finally {
                if (historyReadAbort === abort) historyReadAbort = null;
                historySyncPromise = null;
            }
        })();
        return historySyncPromise;
    }

    // A new revision needs a read begun after it: one in flight is awaited, never
    // joined; the sticky hydration answers a covered one (project_read_state.js).
    const newestFacts = { delivered: id => retainedHistoryIds().has(id), nodes: id => historyNodes(id),
        viewport: messagesDiv, header: pageHeader, composer: inputArea };
    const canRefreshRoom = () => !destroyed && isInstanceVisible() && !page.hidden;
    const readExposed = () => isReadExposed(page);
    const sharedRead = createSharedReadTracker({ chatId, feed: messagesDiv, band, moment: () => readReceipt.sample(),
        shown: () => !destroyed && !page.hidden && attended() && readExposed() });
    const RECEIPT = { reason: 'read_receipt' };  // its reads and the pages its opening walks
    const readReceipt = createProjectReadReceipt({ onNote: sharedRead.sample, probe: sharedRead.probe, isConnected: wsUp, isUnopened: unopened,
        isExposed: readExposed, isAttended: attended, isCoverageCurrent: coverageCurrent,
        read: async (fresh, whole, why, current) => {
            const pending = !fresh && (catchUp.wait || !catchUp.owed && roomProfile.initialHydration)
                || historyPager.read({ whole, ...RECEIPT, ...why, current, decision: 'latest_unknown' });
            if (fresh && isMain) catchUp.noteUnread(pending);
            await pending;
            if (catchUp.owed && reading.arriving !== null) await catchUp.settled(current);
            return coverageCurrent();
        },
        isVisible: canRefreshRoom, isShown: () => canRefreshRoom() && !archive?.active,
        // A place still being restored is not where the reader is.
        isReadingLatest: latest => !archive?.active && !destroyed && !catchUp.owed && !reading.pending && !replies.revealing && attended() && isAtNewestMessage(latest, {
            ...newestFacts, atBottom: () => reading.nearBottom() && !historyPager.getState().canNewer,
        }),
        onReadingLatest, arriving: () => reading.arriving, delivered: newestFacts.delivered,
        older: async current => {
            await historyPager.whenIdle();
            const { error, retryDirection } = historyPager.getState();
            // No walk to an unknown target, past a failed page or a refused view; a failed present is repaired.
            const direction = current() && (!error || ['latest', 'recent'].includes(retryDirection)) && readReceipt.continuation(pagerRecent);
            const result = direction === 'older' ? await (error ? historyPager.edge('older', { current, tags: RECEIPT }) : historyPager.older(RECEIPT)) : {};
            return (direction === 'latest' || result.error?.body?.reason_code === 'history_view_changed') && current() ? historyPager.latest(null, RECEIPT) : result;
        },
        present: current => historyPager.whenIdle().then(() => current() && historyPager.getState().canNewer && historyPager.latest(null, RECEIPT)),
        land: (latest, token) => reading.land(() => { replies.earlier?.surface(historyNodes(latest?.history_id)[0]); return newestMessageOffset(latest, newestFacts); }, token),
    });

    function reconcileSavedSends(word) {
        unconfirmed.reconcile(({ frame, reply, views, ts }) => addMessage(frame.content, 'user', false, ts || null,
            false, { source: 'web', senderSessionId: chatSessionId, clientMessageId: frame.client_message_id, attachments: views, reply }), word);
    }

    const opening = roomProfile.startOpening();

    // The composer (composer.js): its field, the room's capsules, attachments and the send path.
    composer = createComposer({ page, byId, ws, replies, chatSessionId, isMain, chatId, projectId, storeKey,
        durableDraft: Boolean(roomProfile.profileScope), refreshState: refreshHeaderControlState,
        openSettings, onLayout: () => updateMessagesPadding(),
        onSent: showSent, readingBack: () => !reading.stick && reading.ownMove, waiting: mainWaiting?.control });

    // Show a sent bubble as `Sending...` until the host's saved echo.
    function showSent({ text, frame, reply, result, views }) {
        const sentTs = new Date().toISOString();
        reading.cancel(); // an accepted Send supersedes any saved place
        const row = addMessage(text, 'user', false, sentTs, false, {
            pending: result?.status === 'queued',
            source: 'web',
            senderSessionId: chatSessionId,
            clientMessageId: result?.clientMessageId || '',
            forceStick: true, reply,
            attachments: views,
        });
        // A host command is not offered again, unless it replies to a letter's part: the host can refuse that.
        if (views.length || frame.reply_excerpt || frame.reply_to?.letter_part || !ownerCommand(text)) unconfirmed.track({ ...frame, client_message_id: result.clientMessageId },
            { views, reply, ts: sentTs, queued: result?.status === 'queued' });
        if (result?.clientMessageId) catchUp.trackSend(result.clientMessageId, result.status === 'queued');
        syncChatStatus();
        composer.resize();
        reading.followAfterLayout();
        return row;  // the sent draft rises into it (send_flight.js)
    }
    // Dynamic CSS reserve keeps the absolute composer from covering messages.

    // A scroll is read on its frame (reading.observe); only navigation changes follow intent.
    messagesDiv?.addEventListener('scroll', reading.observe, { passive: true });
    // An image's load reflows next frame, once its scrolls were read, unless the place holds (reading.held).
    let loadReflowQueued = false;
    messagesDiv?.addEventListener('load', () => {
        if (loadReflowQueued || reading.held) return;
        loadReflowQueued = true;
        requestAnimationFrame(() => { loadReflowQueued = false; if (!destroyed) reading.reflow(); });
    }, true);

    function updateScrollButton() {
        if (!scrollBottomBtn) return;
        _hasNewActivity &&= !reading.nearBottom(ACTUAL_BOTTOM_TOLERANCE_PX);
        const busy = reading.returning || catchUp.unreadPending;
        const retry = historyWindow?.failed || catchUp.retry && !historyWindow?.waiting;
        const visible = Boolean(isInstanceVisible() && (busy || retry || !reading.nearBottom() || (!reading.stick && historyWindow?.gaps)));
        paintLatestButton(scrollBottomBtn, scrollActivityDot, { visible, busy, retry, newActivity: _hasNewActivity });
    }
    // Freshness gates reads, not retained movement.
    function presentHeld() {
        return historyLoaded && !catchUp.owed && !historyWindow?.failed && !historyPager.getState().away && !historyWindow?.horizonGap;
    }
    async function showLatest({ arrive = false, reason = 'navigate', automatic = arrive || reason === 'resume' } = {}) {
        if (reading.returning && reading.arriving === null && !arrive) { reading.followAfterLayout(); return; }
        const here = roomVisit(), claim = reading.claim(arrive, automatic);
        const current = () => here() && claim();
        historyPager.toPresent();
        cardRowAnchors.toPresent();
        const needed = !presentHeld();
        const follow = () => {
            reading.stick = true;
            for (const record of liveCardRecords.values()) record.childDetailRead = undefined;
            reading.followAfterLayout();
            historyControls.showNotice();
        };
        if (!arrive || !needed) follow();
        if (!needed || !wsUp() && !unopened()) return;
        reading.wait(current, true);
        try {
            const shared = catchUp.wait || historySyncPromise || !historyLoaded && opening.then(awaitInitialHydration);
            await shared;
            await catchUp.settled(current);
            if (!current() || !wsUp() && !unopened()) return;
            if (shared && (!lastHistorySyncSucceeded || reason === 'resume' && catchUp.retry)) return;
            if (!presentHeld() && (await historyPager.latest(current, { reason })).status !== 'applied') return;
            await catchUp.settled(current);  // a reconnect during that read still owes feedback
            if (current() && !catchUp.owed && arrive) follow();
        } finally { reading.wait(current, false); }
    }
    scrollBottomBtn?.addEventListener('click', showLatest);
    // Return as left: older reading or following.
    function resume(arrive = false) {
        if (arrive) catchUp.noteUnread(catchUp.reading);
        if ((reading.target || reading).stick === false) {
            _hasNewActivity ||= arrive; reading.position(); updateScrollButton(); return;
        }
        const returning = showLatest({ arrive, reason: 'resume' });
        reading.request(); // Restore following even on failure, without fresh read credit.
        return returning;
    }
    const keepPlace = () => { if (isInstanceVisible()) { reading.cancel(); reading.request(); } };

    function updateMessagesPadding(preserveStickiness = true) {
        // Off screen, keep the last nonzero reserves.
        if (leaving || !page.getClientRects().length) return;
        // Stage only changed CSS properties; then apply the measurements in one timeline transaction.
        const changes = [];
        const setProperty = (name, value, el = page) => el.style.getPropertyValue(name) !== value && (changes.push([el, name, value]), true);
        const shortMoved = syncShortRoom(page);
        let barMoved = false, chromeMoved = false;
        if (pageHeader) {
            // The bar's own height: what floats under it hangs there, and the transcript clears it.
            const bar = pageHeader.offsetHeight;
            barMoved = setProperty('--chat-header-bar', `${bar}px`);
            setProperty('--chat-header-reserve', `${Math.max(56, bar)}px`);
        }
        if (inputArea) {
            setProperty('--chat-composer-height', `${composerHeightAtRest(inputArea)}px`);
            // Keyboard up: all but feed and field text is chrome (style.css), read at rest.
            const box = el => el.getBoundingClientRect();
            if (document.body.classList.contains('keyboard-open') && !inputArea.querySelector('[data-motion]')) {
                const top = readBand(messagesDiv, pageHeader, null).top;
                chromeMoved = setProperty('--chat-keyboard-chrome', `${Math.round(top - box(pageHeader || page).top
                    + box(inputArea).height - box(input).height)}px`);
            }
        }
        // The scrollbar the feed draws (none where scrollbars overlay), on the room that holds its bar: its rows give
        // the lane back at their inline end, keeping the column's edges (style.css "A wide room reads in one column").
        const laneMoved = setProperty('--chat-feed-lane', `${messagesDiv.offsetWidth - messagesDiv.clientWidth}px`, focusPanel || page);
        placeRoomEdges(pageHeader, inputArea);  // a room's edges end at its capsules (page_header.js)
        if (changes.length || shortMoved && composer) {
            const write = () => {
                for (const [el, name, value] of changes) el.style.setProperty(name, value);
                // Search can move with the bar without changing its own size.
                if (barMoved) placeNoticesSoon();
                if (laneMoved) composer?.fit();
            };
            const apply = preserveStickiness ? () => withStableViewport(write) : write;
            if ((chromeMoved || shortMoved) && composer) composer.remeasureInput(apply);
            else apply();
        }
        if (laneMoved && !reading.settled) requestAnimationFrame(reflowViewport);  // a box no ResizeObserver hears
        updateScrollButton();
    }

    // On the instance: leave() and destroy() disconnect it.
    let chatResizeObserver = null;

    function reflowViewport() {
        if (destroyed || leaving) return;
        reading.reflow(updateMessagesPadding);
    }

    let reflowQueued = false;
    function scheduleReflow() {
        if (reflowQueued) return;
        reflowQueued = true;
        requestAnimationFrame(() => {
            reflowQueued = false;
            reflowViewport();
        });
    }

    function installChatResizeObservers() {
        if (typeof ResizeObserver !== 'function') return;
        chatResizeObserver = new ResizeObserver(scheduleReflow);
        chatResizeObserver.observe(messagesDiv);
        if (pageHeader) chatResizeObserver.observe(pageHeader);
        if (inputArea) chatResizeObserver.observe(inputArea);
    }

    const syncComposerReserve = () => updateMessagesPadding();
    inputArea?.addEventListener('ouro:composer-reserve', syncComposerReserve);
    installChatResizeObservers();
    // Away, the edges wait: back, the observers' first reports place them (`reflowViewport`).
    const unwatchEdges = watchRoomEdges(window, () => !leaving && placeRoomEdges(pageHeader, inputArea), () => refreshLatestLabels(scrollBottomBtn), scheduleReflow);

    // Open Project room's feed holds the keys (app.js focusProjectRoom), focus drawn as two corners
    // (style.css): a pointer in panel quiets them; any key restores them (Back to reading from the
    // composer too) but lone modifiers and non-scrolling shortcuts (Cmd+C, Cmd+Shift+4).
    const quietFocus = () => messagesDiv.classList.add('is-quiet-focus');
    const showFocus = ({ key, metaKey, ctrlKey, altKey }) => {
        if (metaKey || ctrlKey || altKey ? /^(Arrow|Page|Home$|End$| $)/.test(key)
            : !/^(Shift|CapsLock|Fn)$/.test(key)) messagesDiv.classList.remove('is-quiet-focus');
    };
    focusPanel?.addEventListener('pointerdown', quietFocus);
    focusPanel?.addEventListener('keydown', showFocus);

    if (asPanel) {
        // Late panels missed socket open; seed from socket and latest snapshot, its works: a working
        // Project opened from row said Online until first read (owner 20.10).
        const { data: latest, dispatchOrder } = stateSnapshots.latestSnapshot?.() ?? { data: stateSnapshots.latest?.() };
        hostStart.read(latest);
        workState = reconcileWorkState(workState, latest, chatId, wsUp(), Infinity, dispatchOrder);
        seedStatus();
    }
    // Both Main and late panels hydrate once; each instance filters its chat. The page's poll is app.js's.
    refreshHeaderControlState();

    mountTyping(messagesDiv, idPrefix);

    const pageHistoryIds = new Map();
    let recentCoverage = null;
    let pagerRecent = {};
    let recentHasOrigins = false;
    let recentHistoryIds = new Set();
    let beforePartialIds = null;
    const retainedRecentIds = () => new Set([...recentHistoryIds, ...(beforePartialIds || [])]);
    let recentApplied = 0;
    // Commit a drawn newest response once, including ↓; the preview follows it.
    function acceptRecentWindow(data, messages) {
        if (data.recentVersion <= recentApplied) return false;
        recentApplied = data.recentVersion;
        const whole = catchUp.confirmWindow(data, messages);
        toolGaps.covered(data, messages);
        preview.save(messages, data);
        historyControls.endRecent(whole ? null : new Error('Some saved history could not be loaded.'), Boolean(data.page_cursor), data);
        recentCoverage = data.coverage ?? null;
        recentHasOrigins = messages.some(row => row.origin_projected);
        readReceipt.recent(data);
        if (whole) beforePartialIds = null;
        else beforePartialIds ??= retainedHistoryIds();
        recentHistoryIds = new Set(messages.flatMap(historyRowIds));
        syncChatStatus();
        return true;
    }
    const pendingHistoryEvictions = new Set();
    const historyNodes = (id) => Array.from(messagesDiv.querySelectorAll('[data-history-id]')).filter(node => holdsHistory(node, id));
    const retainedHistoryIds = () => new Set([...retainedRecentIds(),
        ...[...pageHistoryIds.values()].flatMap(ids => [...ids])]);
    const protectedRows = stamps => protectedHistoryRows(messagesDiv, liveCardRecords, stamps);

    function releaseMessageResources(node) {
        replies.release(node);
        chatMedia.release(node); chatDecision.releaseViews(node); destroyChatMarkdown(node);
    }
    function releaseMessageNode(node) {
        rowReceipts?.released(node);
        sharedRead.release(node);
        if (chatMedia.retireTile?.(node)) replies.release(node);
        else { releaseMessageResources(node); node.remove(); }
    }

    // Retire only after the history draw has painted typing and restored the anchor.
    function releaseHistoryIds(ids) {
        if (ids.size || ids.length) withStableViewport(() => retireHistoryIds(ids));
    }
    function retireHistoryIds(ids) {
        const retained = retainedHistoryIds();
        // The page as the reader sees it decides, before any row leaves: a row or card read, focused or selected stays,
        // a card keeps its timeline's selection. All are read first, in one layout.
        const stamps = classifyHistoryStamps(messagesDiv, ids, retained, protectedRows);
        const { byId, due } = stamps;
        const kept = keepSelection(document);
        // Capture before removing stamped lines: WebKit need not anchor an inner scroller for us.
        const heldCards = new Set(), at = new Map();
        for (const [id, r] of liveCardRecords) {
            const lines = r.items.some(item => due.has(item.historyId || item.sourceHistoryId));
            if (lines) at.set(id, { scroll: timelineScroll(r), kept, retiring: true });
            if ((lines || [...(r.historyIds || [])].some(key => due.has(key)))
                && [r.root, r.episodeDisclosure].some(isProtected)) heldCards.add(id);
        }
        const released = retireHistoryNodes(ids, stamps, pendingHistoryEvictions, seenMessageKeys, {
            release: releaseMessageNode, dispose: releaseMessageResources,
            disposeLine: node => { sharedRead.release(node); releaseTimelineLine(node); },
        });
        cardEvidence.retain(id => !released.has(id) && (retained.has(id) || byId.has(id)));
        if (!released.size) return;
        const affected = new Set();
        for (const [id, record] of liveCardRecords) {
            for (const key of record.historyIds || []) if (released.has(key) && record.historyIds.delete(key)) affected.add(id);
            if (releaseLines(record, released)) {
                renderLiveCardTimeline(record, at.get(id));
                updateLiveCardCount(record);
            }
        }
        // Judged once every released row has left, newest first; a folded episode goes too, a parent with its last child.
        const letGo = (id, up = liveCardRecords.get(id)?.parentGroupId) => {
            if (!heldCards.has(id)) episodes.letGo(id);
            if (up && !liveCardRecords.has(id)) letGo(up);
        };
        [...affected].reverse().forEach((id) => letGo(id));
    }

    // A room's news waits until it is the room shown and leaves when it is covered or left (room_notice.js).
    const historyCovered = roomCovered(asPanel ? focusPanel : pageHeader, pageHeader);
    const historyVisible = () => isInstanceVisible() && !messagesDiv.closest('[inert]') && !historyCovered()
        && !document.body?.classList.contains('nav-drawer-open') && (asPanel || (!isProjectOpening?.()
        && !document.body?.classList.contains('project-panel-open')));
    const archive = isMain && !asPanel ? archiveDoor({ returnFocus: messagesDiv,
        readReceipt, syncHistory, isVisible: historyVisible }) : null;
    const historyControls = createHistoryControls(messagesDiv, { notify: roomNotice, archive, others: [mainWaiting?.notice], isVisible: historyVisible });
    const coverWatch = watchRoomCover(asPanel ? focusPanel : pageHeader, pageHeader,
        () => (historyVisible() ? historyControls.showNotice() : historyControls.hideNotice()));

    // The first gate closed to arrivals ('' none: a hydrated, healthy window that needs no rebuild).
    const arrivalGate = () => (!historyLoaded ? 'not_loaded' : !lastHistorySyncSucceeded ? 'prior_failed'
        : catchUp.owed ? 'catch_up_owed' : liveCardBound.isArmed() ? 'live_card_bound' : '');
    const historyPager = createChatHistoryPager({
        fetchPage: fetchHistory,
        isAlive: () => !destroyed && !leaving,
        applyPage: (messages, descriptor, ids) => {
            if (foreignProfile()) return;  // another profile's history rows never paint here (#3294)
            const latest = descriptor.direction === 'latest';
            const oldRecentIds = latest ? retainedRecentIds() : null;
            const isRecent = latest || descriptor.direction === 'recent';
            let landing;
            const admitted = withHistoryRoomUpdate(() => {
                landing = applyHistoryMessages(messages, { ...descriptor, archived: !isRecent });
                const admitted = isRecent && acceptRecentWindow(descriptor, messages);
                if (!admitted) toolGaps.covered(descriptor, messages, false);
                pageHistoryIds.set(descriptor.id, ids);
                if (isRecent) pagerRecent = descriptor;
                if (!isRecent) {
                    readReceipt.page(descriptor);
                    catchUp.confirmPage(descriptor, messages);
                }
                return admitted;
            });
            if (latest && admitted) {
                if (historyLoaded) lastHistorySyncSucceeded = true;
                releaseHistoryIds(new Set([...oldRecentIds, ...historyStamps(messagesDiv).map(([id]) => id)]));
                if (!descriptor.rechained) readReceipt.settle();  // syncHistory settles its own rechain
            }
            return landing;
        },
        releasePages: descriptors => {
            const ids = new Set();
            for (const { id } of descriptors) {
                for (const row of pageHistoryIds.get(id) || []) ids.add(row);
                pageHistoryIds.delete(id);
            }
            releaseHistoryIds(ids);
        },
        // Rows stored since the newest read join its window (and the saved preview).
        applyArrivals: (messages, { window, requestedAt, readOrder, repairs, quiet }) => {
            if (foreignProfile()) return;
            withHistoryRoomUpdate(() => {
                applyHistoryMessages([...repairs, ...messages], { requestedAt, readOrder, quiet });
                preview.append(messages);
                for (const id of messages.flatMap(historyRowIds)) recentHistoryIds.add(id);
            });
            // A shared read can post synchronously, so sample after status and its viewport correction.
            readReceipt.arrived(window);
        },
        readNewest: syncHistory, newestInFlight: () => historySyncPromise, newestRead: () => [catchUp.newestRequest, recentApplied], catchingUp: () => catchUp.reconnecting,
        canArrive: () => !arrivalGate(), arrivalGate,
        rebaseOlderEdge: ({ canNewer, canOlder }) => historyWindow?.horizonGap && !canNewer && !(canOlder && readingHistory()),
        isPageProtected: (_, ids, sample) => [...(sample.ids ??= protectedRows())].some(id => ids.has(id)),
        mountedIds: () => new Set([...historyStamps(messagesDiv).map(([id]) => id),
            ...[...liveCardRecords.values()].flatMap(record => record.root?.isConnected ? [...(record.historyIds || [])] : [])]),
        // A changed view never re-anchors on a work card's line.
        edgeRows: () => [...new Set([...messagesDiv.querySelectorAll('[data-row-address]')].filter(node => node.dataset.originProjected !== '1'
            && !node.closest('[data-portal="1"], .chat-live-line') && !(node.dataset.historyId || '').startsWith('progress:'))
            .map(node => node.dataset.rowAddress))],
        onState: snapshot => syncLoadOlderControl(snapshot),
    });
    // The saved text shown until the first canonical read (chat_preview.js); `self` carries room_retire.js's kept selection.
    let self = null;
    const preview = createChatPreview({ feed: messagesDiv, room: [chatId, projectId], label: senderLabel, cardRows,
        mutate: withStableViewport, kept: () => self?.keptRanges, canShow: () => ws?.canShowSavedProfile?.() === true });

    function syncLoadOlderControl(snapshot = historyPager.getState()) {
        if (destroyed || leaving) return;
        withStableViewport(() => {
            const coverage = historyCoverage(recentCoverage, snapshot.coverage, snapshot.replaced);
            if (recentHasOrigins && !coverage.complete) coverage.gaps = true;
            historyWindow = historyControls.render(snapshot, coverage, reading.approximate);
            return true;
        });
    }
    function resayHistory(kept) {
        const retained = self?.keptRanges;
        const cards = [...liveCardRecords.values()].map(record => [record, { scroll: timelineScroll(record), kept, language: true }]);
        retranslateStatus();
        syncLoadOlderControl();
        for (const [record, before] of cards) {
            const causeChanged = resayTerminalActivity(record, boundActivityPreview);
            const headlineChanged = resayAuthoredHeadline(record, authoredLine) || causeChanged;
            if (record.episodeName) episodes.sync(record);
            else if (headlineChanged || record.childFailure || record.ownTimeTitle || (record.isSubagent ? !subagentRole(subagentChildParents.get(record.groupId))
                    : record.finished && !record.suggestedName && !authoredTitle(record) && blockHasWork(record))) syncCardHeadline(record);
            resayLiveCard(record, card => renderLiveCardTimeline(card, before), toolEvidenceView);
            resayWorkControls(record);
            resayCardWorkView(record);
            resayLiveCardPhase(record);
            resayOrigin(record, retained);
            resayCardModel(record, retained);
            resayWindowPreview(record, retained);
            renderLiveCardMeta(record);
            resayReviewAnchor(record);
            if (record.reviewController?.groups.size || record.reviewSummaryEl?.hidden === false) record.reviewController?.render();
        }
        preview.resayLabel();
        resaySwarmLabels(messagesDiv);
        resayIngressSaved(messagesDiv);
        resayDecisionNotices(messagesDiv, retained);
        chatDecision.resayQuestionStatuses(retained);
        resayProjectReferences(messagesDiv, retained);
        resayProjectAnswerChrome(messagesDiv, retained);
        resayMarkdownChrome(messagesDiv);
        drawTextBubble.resayNotices();
        replies.retranslate();
        replies.search.retranslate();
        taskMaps.retranslate();  // a map's own words; its members' names are their authors'
    }
    const handleHistoryLanguage = () => withPassiveLookups(() => withStableViewport(() => {
        // A phase repaint can call paintMeta before the card's explicit meta repaint.
        const prior = localeSelection;
        localeSelection = keepSelection(document);
        try { resayHistory(localeSelection); } finally { localeSelection = prior; }
    }));
    window.addEventListener('ouro:language-changed', handleHistoryLanguage);
    async function loadOlderHistory() {
        if (historyControls.recentFailed()) {
            const owned = onHistoryRetry?.();
            return historySyncPromise ? owned : syncHistory({ reason: 'retry' });
        }
        const snapshot = historyPager.getState();
        // ↓'s own failed read is a fresh ↓, later reading supersedes it; a changed view re-anchors or reads the present.
        if (snapshot.retryReturn) return showLatest({ reason: 'retry' });
        if (snapshot.error?.body?.reason_code === 'history_view_changed' && !snapshot.reanchors) {
            reading.cancel();
            return historyPager.latest(null, { reason: 'retry', decision: 'view_changed' });
        }
        return snapshot.error ? historyPager.retry() : historyPager.edge('older');
    }
    historyControls.olderButton.addEventListener('click', loadOlderHistory);

    function settleHistoryViewport() {
        if (destroyed || reading.pending || !historyLoaded || !isInstanceVisible()) return false;
        retryHistoricalUpserts();
        historyPager.trim();
        if (pendingLiveEvictions.size) withStableViewport(releaseLiveOverflow);
        if (pendingHistoryEvictions.size) releaseHistoryIds([...pendingHistoryEvictions]);
        return true;
    }
    function navigateHistoryAtEdge(direction) {
        if (!settleHistoryViewport()) return;
        const snapshot = historyPager.getState();
        if (snapshot.loading || snapshot.error || !snapshot.initialized) return;
        if (direction < 0 && reading.fromStart < 80 && snapshot.canOlder) void historyPager.edge('older');
        else if (direction > 0 && snapshot.canNewer
                && historyIslandAtEdge(messagesDiv, ...historyPager.newerEdgeIds())) {
            void historyPager.edge('newer');
        }
    }
    // Only the owner's own move toward older messages puts a phone keyboard away.
    const disposeReadingGestures = reading.bindGestures(direction => {
        if (direction < 0 && document.activeElement === input && document.body.classList.contains('keyboard-open')) input.blur();
        navigateHistoryAtEdge(direction);
    });
    // One compact Markdown binding, released with the column.
    bindCompactMarkdown(messagesDiv);
    function retryHistoricalUpserts() {
        if (destroyed || leaving || !pendingHistoryUpserts.size) return;
        const nodes = indexHistoryNodes(messagesDiv, pendingHistoryUpserts);
        const ready = [...pendingHistoryUpserts.values()].filter(row => !nodes.get(row.history_id)?.some(isProtected));
        if (ready.length) withHistoryRoomUpdate(() => applyHistoryMessages(ready, { archived: true }));
    }
    document.addEventListener('selectionchange', retryHistoricalUpserts);

    function revokeManagedTaskCancelAuthority(taskId, detail) {
        syncCancelRunButton(revokeStop(cancelableTaskIds, liveCardRecords.get(taskId), taskId, detail));
    }

    function reconcileMissingManagedTask(taskId, onDomWrite = withStableViewport) {
        const record = liveCardRecords.get(taskId), here = roomVisit(), portal = isPortal(record);
        if (!record || destroyed || leaving || managedTaskDetailReads.has(taskId)
                || concludedDirectActivities.has(taskId) || !missingManagedTaskIds.has(taskId)) return;
        const shown = () => here() && liveCardRecords.get(taskId) === record
            && isPortal(record) === portal;
        readMissingCardDetail(record, shown, (detail, epoch) => {
            onDomWrite(() => {
                if (portal) {
                    if (detail !== null) return attachTaskDetailReviews(taskId, detail, true);
                    return !record.finished && !record.observedOutcome && portals.acceptsDetail(record, null, epoch)
                        && settleMissingTaskRecord(record);
                }
                if (record.finished || concludedDirectActivities.has(taskId)) {
                    return isTerminalTaskDetail(detail) && attachTaskDetailReviews(taskId, detail, true);
                }
                const vouched = !missingManagedTaskIds.has(taskId) || activeDirectActivities.has(taskId) || attemptOf(detail) < record.cardAttempt || lateEnding(record, detail);
                const cancelPending = taskCancelPending(detail);
                let changed = attachTaskDetailReviews(taskId, detail, true, vouched);
                if (cancelPending || taskKey(detail?.status)) {
                    changed = setHistoricalUnavailable(record, false) || changed;
                    changed = markReviewAnchor(record) || changed;
                }
                if (!vouched) revokeManagedTaskCancelAuthority(taskId, detail);
                if (!vouched && detail === null) return settleMissingTaskRecord(record) || changed;
                if (!cancelPending && vouched) return changed;
                if (!cancelPending && isTerminalTaskDetail(detail)) {
                    recordTerminalActivity(taskId, taskTerminalPhase(detail));
                } else if (record.isSubagent && detail?.status) {
                    missingManagedTaskIds.delete(taskId);
                }
                return Boolean(reconcileCancelCardFromDetail(record, taskId, detail) || changed);
            });
        }, s => reviewHydrator.note(taskId, s, onDomWrite));
    }

    function observeMissingManagedTask(taskId, onDomWrite = withStableViewport) {
        const id = taskKey(taskId);
        if (!id || concludedDirectActivities.has(id) || knownChild(id) || liveCardRecords.get(id)?.isSubagent) return;
        missingManagedTaskIds.add(id);
        reconcileMissingManagedTask(id, onDomWrite);
    }

    function hydrateDirectActivities(turnsList, snapshotBarrierMs = Infinity, complete = false) {
        if (!Array.isArray(turnsList)) return;
        const connected = wsUp();
        complete &&= connected;
        const {
            activities: nextMap,
            departures,
            disappearedManagedTaskIds,
            concludedDirectActivities: settledDirectRows,
            globallyActiveActivityIds,
        } = reconcileHydratedDirectActivities(
            activeDirectActivities, turnsList, chatId,
            concludedDirectActivities, complete,
        );
        activeDirectActivities.clear();
        for (const [k, v] of nextMap.entries()) {
            if (v.clientMessageId) pendingSubmissions.delete(v.clientMessageId);
            const record = liveCardRecords.get(k);
            if (isPortal(record) || attemptOf(v) < record?.cardAttempt) continue;
            if (!connected) v._activityUnconfirmed = true;
            const facts = censusTaskFacts(v);
            if (facts.ended) {
                recordTerminalActivity(k, facts.outcome);
                if (record) finishLiveCardMutation(k, facts.outcome);
                continue;
            }
            activeDirectActivities.set(k, v);
            restoreCardActivity(record, v.project_admission_hold);
            syncParkedPhase(record, v.phase, v);
            syncCancelRunButton(record);
            markReviewAnchor(record);
            if (v.kind === 'managed_task') missingManagedTaskIds.delete(k);
        }
        toolGaps.listed();
        for (const taskId of globallyActiveActivityIds) {
            if (!isPortal(liveCardRecords.get(taskId))) missingManagedTaskIds.delete(taskId);
        }
        for (const row of settledDirectRows) {
            // Visible task cards settle from durable detail in the scan below.
            const record = liveCardRecords.get(row.activityId);
            if (!REUSABLE_TASK_IDS.has(row.activityId) && !isPortal(record) && !isForegroundLiveCard(record)) {
                recordConcludedActivity(row.activityId);
            }
            if (row.clientMessageId) pendingSubmissions.delete(row.clientMessageId);
        }
        for (const taskId of departures) revokeManagedTaskCancelAuthority(taskId);
        for (const taskId of disappearedManagedTaskIds) {
            if (!isPortal(liveCardRecords.get(taskId))) observeMissingManagedTask(taskId);
        }
        if (complete) for (const taskId of unconfirmedForegroundCardIds(
            Array.from(liveCardRecords, ([id, r]) => ({
                id, finished: r.finished, isSubagent: r.isSubagent, connected: r.root?.isConnected && !isPortal(r),
            })),
            globallyActiveActivityIds,
        )) {
            const record = liveCardRecords.get(taskId), observedAt = record?.lastLiveObservedAt || 0;
            syncCancelRunButton(record);
            if (observedAt < snapshotBarrierMs) {
                // Census absence revokes Stop; a history card's once it awaited detail.
                if (observedAt || missingManagedTaskIds.has(taskId)) revokeManagedTaskCancelAuthority(taskId);
                observeMissingManagedTask(taskId);
            }
        }
        if (complete) for (const taskId of missingManagedTaskIds) {
            const record = liveCardRecords.get(taskId);
            if (!isPortal(record) && !currentActivity(record)) void reconcileMissingManagedTask(taskId);
        }
    }

    onWs('typing', (msg) => {
        if (!isMyThread(msg)) return;  // each column shows typing only for its own thread
        // Typing frame is submission receipt, never liveness: re-reads state at once, retires linked
        // `Sending...` only when that read answers: room steps from Sending... to server's word.
        const cmid = String(msg.client_message_id || '');
        if (!cmid) return;
        reread(undefined, () => {
            if (pendingSubmissions.delete(cmid)) syncChatStatus();
        });
    });

    const isMyThread = msg => chatThreadAccepts(msg, isMain, chatId, state.projectChatIds);
    const isMyLogThread = msg => chatLogThreadAccepts(msg, isMain, chatId, state.projectChatIds);

    onWs('chat', (msg) => {
        if (foreignProfile()) return;  // live frames of another profile never render (#3294)
        if (!isMyThread(msg)) return;
        if (msg.system_type === 'initialization_notice' && (ownerSends.outcome(msg), leaving)) return;
        if (msg.system_type === 'project_question_pointer') { chatDecision.appendQuestionPointer(msg); return; }
        if (msg.role === 'user') {
            const clientMessageId = msg.client_message_id || '';
            const senderSessionId = msg.sender_session_id || '';
            const own = ownerSends.outcome(msg, leaving);  // a send's outcome (chat_send_receipts.js)
            if (leaving) return;
            if (!own) withRemoteActivity(() => addMessage(
                msg.content, 'user', false, msg.ts || null, false, {
                source: msg.source || '',
                senderLabel: msg.sender_label || '',
                senderSessionId,
                clientMessageId,
                taskId: msg.task_id || '',
                attachments: msg.attachments,
                textPlaceholder: msg.text_placeholder === true, reply: msg,
                },
            ));
            withStableViewport(() => ownerSends.confirm(msg));
            syncChatStatus();
            return;
        }

        if (leaving) return void showTaskIncidentToast(msg);  // away, a task's incident toasts; nothing is drawn
        if (msg.role === 'assistant' || msg.role === 'system') {
            return withRemoteActivity(() => {
            const explicitTaskId = msg.task_id || '';
            // Every path syncs status last. Main's number is its room revision, as a Project's (DESIGN "Unread").
            const settled = (result) => {
                syncChatStatus();
                return result;
            };
            if (isModelWaitReference(msg)) reread();
            const reference = admitCardMetadata(msg);
            if (reference !== undefined) return settled(reference);
            const review = attachReviewFromRow(msg, msg.ts || '', true);
            if (review !== undefined) return settled(review);
            const cardRow = attachCardRow(msg, msg.ts || '');
            if (cardRow !== undefined) return settled(cardRow);
            if (PROJECT_ROW_TYPES.has(msg.system_type)) {
                return settled(Boolean(portals.row(msg, msg.content, { taskId: explicitTaskId })));
            }
            learnSubagentLineage(msg);
            if (drawLetter(msg)) return settled(true);
            if (msg.is_progress) {
                showTaskIncidentToast(msg);
                if (SUBAGENT_LIFECYCLE_EVENTS.has(String(msg.subagent_event || '').toLowerCase())) reread();  // members
                return settled(updateLiveCardFromProgressMessage(msg, true));
            }

            // Finalizing awaits task_done/census. A repeat never concludes a later legacy turn.
            const finalizing = Boolean(explicitTaskId) && msg.task_phase === 'finalizing';
            const typedTerminal = positiveTaskTerminalFact(msg);
            if (typedTerminal) reread();
            if (!finalizing && (!explicitTaskId || typedTerminal)) {
                if (explicitTaskId) {
                    // 4A (active set): a keyed final concludes ITS OWN turn (the finished activity and its linked
                    // pending), never a concurrent turn's state (2A keeps later `Sending...`).
                    const finished = activeDirectActivities.get(explicitTaskId);
                    activeDirectActivities.delete(explicitTaskId);
                    if (!REUSABLE_TASK_IDS.has(explicitTaskId)) recordConcludedActivity(explicitTaskId, taskTerminalPhase(msg));
                    if (finished?.clientMessageId) {
                        pendingSubmissions.delete(finished.clientMessageId);
                    }
                } else if (addressedBubble(() => [...messagesDiv.querySelectorAll('.chat-bubble')], msg)) {
                    // A repeat of a row already shown (kept while hidden, or delivered again) ends no later turn.
                } else if (unkeyedFrameEndsTurn(msg)) {  // a legacy model final
                    activeDirectActivities.clear();
                    pendingSubmissions.clear();
                } else pendingSubmissions.delete(String(msg.client_message_id || ''));
            }

            if (msg.system_type === 'task_summary') {
                const changed = appendTaskSummaryToLiveCard(msg);
                return settled(Boolean(changed));
            }
            // A placed host row is never a child's answer; with no card it stays a System row.
            const placed = !msg.card_row && knownChild(explicitTaskId) && childRowPlacement(msg);
            if (placed === 'line') return settled(Boolean(routeSubagentProgressToCard(explicitTaskId, msg, true)));
            if (placed) return settled(Boolean(routeSubagentFinalMessageToCard(explicitTaskId, msg)));
            let changed = false;
            if (finalizing) changed = markLiveCardFinalizing(explicitTaskId, msg) || changed;
            else if (explicitTaskId && typedTerminal) {
                changed = appendTaskSummaryToLiveCard(msg) || changed;
            }
            const routingCleared = clearTransientRoutingAnnotations(messagesDiv);
            const added = addMessage(msg.content, msg.role, msg.markdown, msg.ts || null, false, {
                presenceContact: msg.presence_contact,
                systemType: msg.system_type || '', narration: msg.narration,
                source: msg.source || '',
                initiator: msg.initiator || '',
                taskId: explicitTaskId, reply: msg, projectId: msg.project_id, projectName: msg.project_name,
                // The saved row's own name, as history keys it; this frame's client_message_id is the owner's.
                clientMessageId: msg.row_client_message_id || '',
                // A placed row whose card is not in this chat keeps its record link.
                evidenceRef: placedCardRow(msg) ? cardRowEvidenceRef(msg) : null,
            });
            return settled(Boolean(added || changed || routingCleared));
            });
        }
    });

    // A row the host showed before writing it takes its address in place (chat_row_receipts.js).
    rowReceipts = createRowReceipts({ messagesDiv, chatId, ws, onWs, isMyThread,
        gone: () => destroyed || leaving || document.hidden, withStableViewport,
        replies, chatMedia, rowMenu, liveCardRecords, patchTimelineItemAt, retire: releaseMessageNode,
        applyPlacedRow: row => attachCardRow(row, row.ts),
        retainedRanges: () => self?.keptRanges,
        adoptHistory: (node, [text, role, md, ts, progress, opts]) => addMessage(text, role, md, ts, progress, { ...opts, receiptTarget: node }) });

    function routingSend(msg) {
        const pending = pendingSubmissions.get(String(msg.client_message_id || ''));
        return pending && Number(msg.chat_id ?? 1) === chatId
            && (!msg.source_row_address || msg.source_row_address === pending.rowAddress);
    }
    onWs('message_annotation', (msg) => {
        if (foreignProfile() || !isRoutingAck(msg)) return;
        const own = isMyThread(msg);
        const apply = () => chatDecision.applyRoutingAck(messagesDiv, msg, { own });
        (own && msg.status === 'needs_manual_target' ? withRemoteActivity : withStableViewport)(apply);

        if (!own) return;
        if (routingSend(msg)) pendingSubmissions.delete(String(msg.client_message_id));
        syncChatStatus();  // a receipt names the work that has his words
    });

    onWs('outbound_dropped', (msg) => {
        // Evicted from the offline queue: the submission will never reach
        // the server, so it can never earn a receipt, a turn, or a journal row.
        const cid = String(msg?.clientMessageId || '');
        if (!cid) return;
        unconfirmed.flushed(cid);  // the kept frame offers Send again from now on
        ownerSends.dropped(cid);
        if (pendingSubmissions.delete(cid)) syncChatStatus();
    });

    onWs('log', (msg) => {
        const evt = msg?.data;
        if (!evt || foreignProfile()) return;
        if (isMain && evt.type === 'task_outcome_updated' && isPortal(liveCardRecords.get(evt.task_id))) {
            portals.reflectRecoveredOutcome(msg);
            return;
        }
        // A Continue admitted anywhere names its predecessor (work_portal.js).
        if (evt.type === 'owner_continue_admitted') return portals.continued(evt);
        // The independent log can be the room's only delivery. A companion already has its Chat row here.
        if (!isMyLogThread(msg) || isChatProgressCompanion(evt)) return;
        withRemoteActivity(() => updateLiveCardFromLogEvent({ ...rowReceipts.complete(evt), _live_tool_frame: !evt._historical }));
        drawTextBubble.heard(evt);
        if (!evt._historical && ['task_done', 'task_model_wait'].includes(evt.type)) reread();
    });

    // This broadcast names work by task_id, whether its card is mounted yet or not.
    onWs('task_named', (msg) => {
        withRemoteActivity(() => applySuggestedName(msg, msg?.task_id, msg?.title));
    });

    onWs('outbound_sent', (evt) => {
        const cid = evt?.clientMessageId || '';
        if (cid) {
            catchUp.flushSend(cid);
            unconfirmed.flushed(cid);
            // A socket write is not durable acceptance (2A): settle the
            // bubble only; `Sending...` retires on authoritative evidence.
            ownerSends.delivered(cid);
            syncChatStatus();
        }
    });

    const { appendDelivery, appendQuizMessage } = chatMedia.wireDeliveries({
        onWs,
        isMyThread,
        syncChatStatus,
        seenMessageKeys,
        rememberMessageKey,
        chatMediaMessageKey,
        documentMessageKey,
        buildQuizCard: chatDecision.buildQuizCard,
        applyQuizStateFrame: chatDecision.applyQuizStateFrame,
        messagesRoot: () => messagesDiv,
        deliverContentMutation: withRemoteActivity,
        onQuestionFrame: reread,
        captureCardVisit,
    });

    onWs('open', (msg) => {
        const { first, reconnect, reopened, flight, current, early } = roomReturn.open(msg, historyUpdating());
        if (early) asked ||= { reason: 'resume' };
        // A body polled during a real outage may predate the restart.
        if (reconnect && reopened) hostStart.forget();
        mainWaiting?.setConnected(true);
        reread(msg); chatDecision.look(true);
        syncChatStatus();
        // Main owes a changed-code notice even if away at first open; a Project mounted later owes none.
        if (reconnect && first && !isMain) pendingRestartNotice = '';
        const restartNotice = pendingRestartNotice;
        updateMessagesPadding();
        void flight.then(() => {
            if (!current()) return;
            if (restartNotice && pendingRestartNotice === restartNotice) {
                pendingRestartNotice = '';
                addMessage(restartNotice, 'system', false, null, false, { ephemeral: true, systemType: 'reconnect',
                    reply: { notice: { code: 'reconnect', template: restartNotice } } });
            }
            clearReloadParams();
        });
    });

    // A disconnect: written sends not yet saved say so and the room shows the outage; away, which sends it doubts is
    // decided now (custody) and both are drawn on its return (`stay`).
    onWs('close', () => {
        chatDecision.look(true);
        mainWaiting?.setConnected(false);
        modelWaits.roomSnapshot(null);
        if (roomReturn.disconnected()) {
            historyReadAbort?.abort(); historyPager.cancelArrivals();
        }
        historyResyncScheduler.cancel();
        if (leaving) { outageAway = [...outageAway || [], ...unconfirmed.written()]; return; }
        showOutage();
    });
    onWs(SERVER_ANSWERS_EVENT, () => syncChatStatus());
    roomProfile.listen(onWs);  // a socket's proof (an owed saved text, kept sends), the registry's word on the room
    function showOutage(doubted) {
        unconfirmed.unsettle(doubted);
        workState = reconcileWorkState(workState, null, chatId);
        withStableViewport(() => {
            for (const [id, activity] of activeDirectActivities) {
                activeDirectActivities.set(id, { ...activity, _activityUnconfirmed: true });
            }
            let changed = false;
            for (const [id, record] of liveCardRecords) {
                if (isPortal(record)) continue;
                record.childDetailRead = undefined;
                // This client's own park, not the server's view: no reason stands beside it.
                if (record.isSubagent) noteRun(record), Object.assign(record, { parkedOffline: true, standingCause: '' }), changed = syncCancelRunButton(record) || changed;
                changed = syncParkedPhase(record, 'unknown', activeDirectActivities.get(id)) || changed;
            }
            return changed;
        });
        hostStart.forget();
        portals.retire();
        syncChatStatus();
        syncHeaderControlState({ accounting: { available: false } });
    }

    const revealQuestion = (taskId, quizId, options) => chatDecision.revealQuestion(
        taskId, quizId, projectId, chatId, appendQuizMessage, isInstanceVisible,
        () => { const current = reading.claim(); reading.stick = false; return current; }, reading.scroll, options);
    const historyReveal = createHistoryReveal({ pager: historyPager, reading, feed: messagesDiv, records: liveCardRecords,
        present: isInstanceVisible, expand: discloseLiveCard, expandLine: discloseLine,
        readReview: (id, missing) => reviewHydrator.pending(id) ?? (missing ? hydrateCardReviews(id) : null),
        reviewReady: reviewHydrator.ready,
        hydrate: hydrateShownDetails, pin: cardRowAnchors.pin, surface: taskMaps.surface, show: quietCards.show });
    roomWork = createRoomWork({ page, asPanel, ws, statusBadge, messagesDiv, reading, stateSnapshots, revealQuestion,
        works: () => workState, liveCardRecords, pendingSubmissions, pendingSuggestedNames,
        cancelRunFromCard, refreshHeaderControlState, captureVisibleTimelineAnchor, restoreVisibleTimelineAnchor,
        historyReveal, showLatest, search: replies.search, hostReady: hostStart.ready, hostBoot: () => hostStart.status().bootPhase, episodes });
    // Main's bar: Restart, Panic, the budget and the consciousness chip; a Project's bar is app.js's.
    header = asPanel ? null : createRoomHeader({ bar: pageHeader, ws, shade: roomWork, openDashboardTab,
        refreshState: refreshHeaderControlState });
    header?.followState(stateSnapshots);  // a retired body withdraws the chip's controls too, not only a failed read

    return self = {
        page,
        chatId,
        projectId,
        // The room's composer (composer.js): its draft, its "+" menu and its voice and chips slots.
        composer,
        showLatest,
        resume,
        ws,
        reflowViewport,
        captureReading: () => reading.capture(),
        showHistoryNotice: () => { if (!destroyed) historyControls.showNotice(); },
        refreshHistory: readReceipt.refresh,
        offerExposedRead, readExposed,
        revealQuestion,
        revealSource: replies.reveal,
        drawsSource: replies.draws,
        forJump: () => leaving ? null : catchUp.forJump(reading, historySyncPromise || !historyLoaded && opening, roomVisit()),
        search: replies.search,
        cancelHistoryPaint: readReceipt.cancel,
        // app.js offers each room its /api/state snapshots (it polls); a room away takes none, catching up on return.
        hydrateStateSnapshot,
        hasPaintedHistory,
        // A docked panel can open on saved text; only a canonical read earns credit.
        hasPaintedWords: () => hasPaintedHistory() || preview.shown(),
        archiveOpen: () => archive?.active,
        // An unfinished send or draft keeps the room even if its project goes away (room_retire.js).
        hasPendingWork: () => composer.hasPendingWork() || unconfirmed.count > 0,
        // Under a place what lies over the app closes; under a room, all transient views. Replacement pauses playback.
        closeOver: () => { archive?.close(); chatMedia.closeTransient(); },
        closeTransient: (pause) => { archive?.close(); if (!leaving) roomWork?.leave(); keepPlace(); chatMedia.closeTransient(pause); closeWindowPreviews(liveCardRecords);
            historyControls.hideNotice(); taskMaps.closeLists(); },
        // Away: the `whole` stream if only covered, else a Project's `pending` rows.
        keeps: held,
        back: (showEvent) => { if (ws.holding) { returned = true; if (!document.hidden) present(showEvent); } },
        leave: (under) => {
            if (leaving) return void (under || (roomReturn.left(whole = false), rowSleep.destroy(), replies.search.close()));
            rowReceipts.suspend();
            modelWaits.roomSnapshot(null);
            roomProfile.left();  // copies shown on the core's word leave the feed, kept (chat_preview.js)
            roomReturn.left(whole = isMain || Boolean(under));
            // Leaving during an outage can miss the readiness reset. Keep the boot read before the first open.
            if (!wsUp() && ws.previouslyConnected?.()) hostStart.forget();
            if (under !== 'place') roomWork?.leave();
            keepPlace(); leaving = true; looks.wake(); held.owed(); chatDecision.look(true); looks.reset(); visit += 1; historyControls.hideNotice();
            readReceipt.cancel(); historyReadAbort?.abort(); historyResyncScheduler.cancel();
            if (historyPager.suspend() || historySyncPromise) asked ||= { reason: 'resume' };
            if (whole) rowSleep.suspend(); else rowSleep.destroy();
            chatResizeObserver?.disconnect(); reviewHydrator.suspend(); taskMaps.closeLists();
            if (under !== 'place') { closeWindowPreviews(liveCardRecords); replies.search.close(); }
            reading.suspend();
        },
        stay: () => {
            if (!leaving || destroyed) return;
            leaving = false;
            if (whole) rowSleep.resume(); else rowSleep = createRowSleep({ feed: messagesDiv, onRestyle: () => reading.reflow() });
            installChatResizeObservers();
            if (!ws.holding && !document.hidden) { reviewHydrator.resume(); drawOwedTimelines(); }
            if (outageAway) { const doubted = outageAway; outageAway = null; showOutage(doubted); }
            else if ((ws.socket ?? ws).isConnected?.() === false) retranslateStatus(); // no open to repaint
            roomProfile.stayed();  // an opening's saved text owed since paints at once (chat_preview.js)
            holdHidden();
        },
        // How the room was opened (app.js): pressed open by a pointer, its focus corners wait for a key.
        quietFocus: (quiet) => messagesDiv.classList.toggle('is-quiet-focus', Boolean(quiet)),
        // Release resources before removing the DOM; late callbacks see `destroyed`.
        destroy() {
            if (destroyed) return;
            destroyed = true;
            rowReceipts.destroy();
            catchUp.cancel();
            historyReadAbort?.abort();
            composer.destroy();
            replies.destroy(); taskMaps.dispose();
            rowMenu.destroy();
            rowSleep.destroy();
            offRefit();
            unconfirmed.release();
            emptyWelcome?.dispose();
            readReceipt.cancel();
            sharedRead.dispose();
            for (const dispose of wsDisposers) {
                try { dispose(); } catch {}
            }
            wsDisposers.length = 0;
            historyControls.endRecent();
            historyControls.destroy(); coverWatch?.disconnect();
            window.removeEventListener('ouro:language-changed', handleHistoryLanguage);
            historyPager.destroy();
            disposeReadingGestures();
            unbindHeldTimelines();
            document.removeEventListener('selectionchange', retryHistoricalUpserts);
            closeWindowPreviews(liveCardRecords);
            chatMedia.destroy();
            roomWork?.destroy();
            chatDecision.destroy();
            modelWaits.destroy();
            mainWaiting?.destroy();
            unwatch(); looks.wake();
            header?.destroy();
            focusPanel?.removeEventListener('pointerdown', quietFocus);
            focusPanel?.removeEventListener('keydown', showFocus);
            inputArea?.removeEventListener('ouro:composer-reserve', syncComposerReserve);
            chatResizeObserver?.disconnect();
            chatResizeObserver = null;
            unwatchEdges();
            historyResyncScheduler.cancel();
            preview.destroy();
            for (const id of liveCardRecords.keys()) disposeLiveCard(id);
            unfollowCatalogue();
            reviewHydrator.clear();
            // The buffered collections go last; a page replay never clears the subagent lineage, only this does.
            for (const held of [explicitCardExpansion, reviewDisclosureByTask, pendingSuggestedNames, subagentChildParents,
                subagentTerminalChildren, cancelableTaskIds, missingManagedTaskIds, managedTaskDetailReads, ownerSends,
                seenMessageKeys, pageHistoryIds, historicalTerminals, pendingHistoryEvictions,
                pendingHistoryUpserts, pendingLiveEvictions, pendingCardLanes]) held.clear();
            messageKeyOrder.length = 0;
            recentCoverage = null;
            try { destroyChatMarkdown(page); page.remove(); } catch {}
        },
    };
}
