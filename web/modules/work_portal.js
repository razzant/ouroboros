/**
 * One work, one card (FINAL_DESIGN D11; owner decision 16.10 Q1 = A): a Main card whose work lives in a
 * Project room is that work's PORTAL. It stays the same `.chat-live-card` node at the request's
 * position and only changes form: status chip + quiet fact, title, one latest narration line, the
 * meta line, then one action row: the Project reference first, the controls at its end ([Resume] [Stop…]; Reply is
 * the row menu's) (owner 26.10, B).
 * The timeline, reviews and children live in the room's full card; nothing here appends rows, so Main
 * stays calm.
 *
 * Everything that binds a card ends here (`createWorkPortals`): the owner's Turn into project (the
 * same move the mind makes with `move_to_project`), the `/api/state` `task_bindings` fact, a census row
 * that names the work's Project, and a replayed `project_started` / `project_handoff` row (those rows
 * are data, not a second product; they only say which card moved where). The present comes from the
 * all-chat census (`last_line`, `last_line_at`, `tool_calls`, `detached`; CONTRACTS K8); a fact the
 * row does not carry stays absent, so an older host leaves today's card.
 *
 * A Continue is the next episode of the SAME card (owner QB = A) on every surface, whoever made it:
 * the predecessor's own record (its admitted link) is read again when the owner presses Continue on a
 * card here, or when the census lists a new root that may be its successor. A successor whose frames
 * reach this chat (a room, Main's own work) then joins its card (task_episodes.js); Main sees none of a
 * portal's successor's ordinary frames, so that successor's census row is its live present there.
 */
import { apiClient, fetchTaskDetailStrict } from './api_client.js';
import { fmt, tr, tx } from './i18n.js';
import { showToast } from './toast.js';
import { isTerminalTaskDetail, lateOutcomeIsCurrent, normalizeLogTs, taskPresentation, taskTerminalPhase, toldNobody } from './log_events.js';
import { censusTaskFacts, liveCardLabel, syncParkedPhase } from './task_phase_chip.js';
import { boundActivityPreview, noteObservedEnding, observedCauseOf, refitCollapsedActivity, renderCollapsedActivity, taskCostProjection } from './chat_activity.js';
import { DURABLE_RECEIPTS, receiptNotice } from './project_handoff.js';
import { nameProjectReference, projectReference } from './project_reference.js';
import { PAGE_ICONS } from './page_icons.js';
import { admittedSuccessor, durableStart, roomEpisodeAttempt, workerStart } from './task_episodes.js';
import { isCardConvertible, noteOrigin } from './task_origin.js';
import { createEndingRows } from './ending_continue.js';
import { continueControlSuccessor, READ_EPOCH } from './task_continue.js';
import { acceptLiveFrame, attemptOf, closingLine, observePortalOutcome, readCardDetail } from './settled_card.js';
import { deliveredAnswerCause, taskReasonPhrase } from './task_reason_words.js';
import { applyPortalWorkView, noteControlQueue, shownOutcome } from './work_status.js';

const key = (value) => String(value || '').trim();
const MAIN_CHAT_ID = 1;  // contracts/chat_id_policy WEB_UI_CHAT_ID (task_reference.js, notifications.js)
export const isPortal = (record) => record?.root?.dataset?.portal === '1';

// A census row's ROOM fact is its own address: the host re-homes chat_id and project_id together (a
// durable binding, or the nearest live owner row for a nested one), so the scope ID alone is never a
// room — a Main-addressed row's can be the lease of a registered folder (the server-side placement
// rule reads it the same way: gateway/main_decisions.py). A real move keeps the portal through its
// binding or its re-homed address.
const rowRoomProject = (row) => (Number.isInteger(row?.chat_id) && row.chat_id !== MAIN_CHAT_ID
    ? key(row.project_id) : '');

/** Mark one root card as the portal of its Project. Idempotent; true when the DOM changed. */
export function bindWorkPortal(record, project = {}) {
    const root = record?.root;
    const projectId = key(project?.id);
    if (!root || record.isSubagent || !projectId) return false;
    let changed = false;
    if (root.dataset.portal !== '1') { root.dataset.portal = '1'; changed = true; }
    if (root.dataset.projectId !== projectId) { root.dataset.projectId = projectId; changed = true; }
    // In this form the card discloses nothing (the room holds what it would open): its "Details"
    // button is hidden (style.css) and the summary stays reading content. The reference below is the one door.
    // An unnamed Project reads `Project` (the reference's own rule), never its id; beside a title that already
    // says the Project's name it reads `Project` too, its accessible name whole.
    const target = { id: projectId, name: key(project?.name) };
    if (!record.portalRefEl) {
        record.portalRefEl = projectReference(target, { layout: 'footer', taskId: record.groupId, beside: record.titleEl });
        changed = true;
    } else {
        nameProjectReference(record.portalRefEl, target);
    }
    // The reference leads the card's own action row, under the meta line; the controls stay at the row's end.
    const row = record.footEndEl;
    if (row && row.firstElementChild !== record.portalRefEl) { row.prepend(record.portalRefEl); changed = true; }
    return changed;
}

/**
 * The bound work's present, as the host's live-works census states it. Absent fields stay absent:
 * the card never invents a line or a number.
 */
export function portalPresent(activity) {
    if (!activity || typeof activity !== 'object') return {};
    const line = typeof activity.last_line === 'string' ? activity.last_line.trim() : '';
    return {
        line,
        lineAt: typeof activity.last_line_at === 'string' ? activity.last_line_at : '',
        toolCalls: Number.isInteger(activity.tool_calls) ? activity.tool_calls : null,
    };
}

/**
 * The owner's routing note under his message names the room his words went to. While the moved
 * work's portal stands in the same feed, the portal is that note's whole content (same work, same
 * Project, same reference), so the note steps aside. A later message PASSED ON to that work (a steer,
 * a mailbox delivery) is its own fact: its receipt stays on the owner's message.
 */
const PASSED_ON = ['steer_task', 'mailbox_delivery'];

export function reconcilePortalNotes(feed, scope = feed) {
    if (!feed) return false;
    const notes = scope?.matches?.('.msg-routing-annotation') ? [scope]
        : [...(scope?.querySelectorAll?.('.msg-routing-annotation') || [])];
    let changed = false;
    let portals = null;  // the works the feed shows as portals, read once when a note first asks
    for (const note of notes) {
        const [projectId, , taskId] = String(note.dataset.destinationKey || '').split('|');
        const represented = Boolean(projectId && taskId && !PASSED_ON.includes(note.dataset.annotationAction || '')
            && ['scheduled', 'delivered'].includes(note.dataset.annotationStatus)
            && (portals ??= new Set([...feed.querySelectorAll('.chat-live-card[data-portal="1"]')]
                .map((card) => JSON.stringify([card.dataset.taskId, card.dataset.projectId]))))
                .has(JSON.stringify([taskId, projectId])));
        if (note.hidden !== represented) { note.hidden = represented; changed = true; }
        const actions = note.parentElement?.querySelector('.msg-routing-actions');
        if (actions && actions.hidden !== represented) { actions.hidden = represented; changed = true; }
    }
    return changed;
}

/** A root's Turn into project door in its form: its words, or beside its card's standing subagent map (task_map.js)
 *  the shared Projects glyph alone, named by those words, which are also its tooltip (ui.css .btn-glyph), so the root's
 *  commands keep one row at the end of its band. A conversion in flight says so in either. */
export function paintConvertDoor(record) {
    const btn = record?.turnProjectBtn;
    if (!btn) return false;
    const words = record.root?.dataset?.projectCreating === '1' ? liveCardLabel.creatingProject() : liveCardLabel.turnIntoProject();
    const glyph = /^(fork|team)$/.test(record.root?.dataset?.taskMap || '');
    if (btn.classList.contains('btn-glyph') === glyph && (glyph ? btn.title === words : btn.textContent === words)) return false;
    btn.classList.toggle('btn-glyph', glyph);
    if (glyph) {
        btn.innerHTML = PAGE_ICONS.projects;
        btn.setAttribute('aria-label', words);
        btn.title = words;
    } else {
        btn.textContent = words;
        btn.removeAttribute('aria-label');
        btn.removeAttribute('title');
    }
    return true;
}

/**
 * The portals of one Main chat instance. `records` is the instance's card registry; `card` are its card
 * mechanics (each returns whether the DOM changed): `get(id)` mints or finds a root record, `show(record)`
 * mounts it, `reanchor(record, ts)`, `collapse(record)`, `restore(record, hold)`, `meta(record, cost?)`,
 * `controls(record)` (Stop/Resume), `finish(id, outcome)`, `missing(id)` (durable-detail read),
 * `note(record, detail)` (a settled card's detail), `summary(row)` (a final's typed outcome).
 * `onConverted` is the composer's "this chat is free" cue;
 * `append(row, text, opts)` draws an ordinary Project row, `remember(key)` keeps a history key, `actionsOf(record)`
 * is the card's own action row.
 */
export function createWorkPortals({ isMain, chatId = MAIN_CHAT_ID, feed, records, card, onDomWrite, isConnected = () => true, onConverted = () => {},
    append, remember = () => {}, actionsOf, predecessorOf = () => undefined, holdsReadingEpisode = () => false }) {
    const census = new Map();
    let censusComplete = false;
    let projectedEpisodes = null;
    let bindings = {};
    let bindingsKnown = false;  // the first `task_bindings` is the baseline, not news
    const projects = new Map();
    // History reads newest pages first: a final can arrive before the older row that binds its card.
    const completions = new Map();
    // Main portals waiting for their admitted successor to appear. In a Project the episode chain knows the edge.
    const follows = new Map();
    // One addressed worker start per admitted Project successor, independent of the next census and both cards' DOM.
    const roomStarts = new Map();
    // Followed successors whose own record is being read (one read at a time each).
    const hydrating = new Set();
    // `predecessor|root` pairs whose record already said whether that root is its Continue.
    const asked = new Set();
    // Main's System rows of ended Project works: what each offers, and its continuation's present state.
    const endings = isMain ? createEndingRows(onDomWrite) : null;

    // Keep the last positively matched address, not activity, across missing bindings. A queue row with no Project
    // can still have the work's original pre-move address. The registry and known Project both outrank that row.
    function currentRoom(record, row, work) {
        const project = record.root.dataset.projectId;
        if (!project) return null;
        const binding = bindings[record.groupId];
        const addressed = [binding?.project_id === project && !binding.origin_bound && binding.chat_id,
            projects.get(project)?.chat_id, record.portalRoom,
            row?.project_id === project && row.chat_id, work?.project_id === project && work.room];
        return addressed.find((room) => Number.isInteger(room) && room > MAIN_CHAT_ID) || null;
    }
    function presentSources(record) {
        const id = record.groupId;
        let row = census.get(id), work = projectedEpisodes?.get(id);
        const room = currentRoom(record, row, work);
        const matches = (address, project) => room !== null && address === room && (!project || project === record.root.dataset.projectId);
        if (row?._activityUnconfirmed || !matches(row?.chat_id, row?.project_id)) row = null;
        if (!matches(work?.room, work?.project_id)) work = null;
        const rowAttempt = attemptOf(row), memberAttempt = work?.members?.states?.[id]?.queue_attempt;
        const attempt = [record.controlQueueAttempt, rowAttempt, memberAttempt].filter(Number.isSafeInteger);
        const latest = attempt.length ? Math.max(...attempt) : undefined;
        return { room, attempt: latest, row: rowAttempt < latest ? null : row, work: memberAttempt < latest ? null : work };
    }
    const activity = (record) => isConnected() ? presentSources(record).row : null;
    const workOf = (record) => isConnected() ? presentSources(record).work : null;

    // An unknown helper cannot disown the separately confirmed phase of this episode's root.
    function liveProjection(work, id) {
        if (!work?.episode?.live) return null;
        if (work.confirmed && work.activity !== 'unknown') return work;
        const member = work.members?.states?.[id];
        return member?.confirmed && member.activity !== 'unknown' ? { ...member, episode: work.episode } : null;
    }

    function phaseFacts(record, row, finalizing, outcome) {
        // A settled census row that says the work's word by its own fold gives its cause too; a running one lends nothing.
        const status = row?.outcome_axes?.lifecycle?.status || row?.task_terminal_status || row?.status;
        const same = !outcome || outcome === status || (isTerminalTaskDetail({ status })
            && taskTerminalPhase(row) === taskTerminalPhase(shownOutcome(outcome)));
        const source = same ? row : shownOutcome(outcome);
        const facts = censusTaskFacts(finalizing ? { ...source, phase: 'finalizing' } : source);
        return { ...facts, outcome: observePortalOutcome(record, source, facts.outcome) };
    }

    // Both actual task-detail readers share this GET epoch. Omission cannot roll back the barrier.
    const acceptsDetail = (record, detail, epoch = detail?.[READ_EPOCH]) => epoch > (record.portalProof?.epoch ?? 0)
        && (!detail || (attemptOf(detail) ?? 1) >= (record.cardAttempt ?? 0));

    // A terminal projection proves the author ended, not what it ended with. A live helper's
    // changing census is not a newer result of the already-ended parent.
    function missingEnding(record) {
        if (!record.replayedEnding && record.settledDetailAttempt == null && record.root.isConnected) card.missing(record.groupId);
    }

    function observeDetail(record, detail) {
        if (!isPortal(record) || !detail?.status) return false;
        const row = activity(record), restored = card.restore(record, row?.project_admission_hold);
        const facts = censusTaskFacts(detail);
        if (!facts.outcome) return restored;
        noteObservedEnding(record, { observedOutcome: facts.outcome, observedCause: facts.cause });
        facts.outcome = observePortalOutcome(record, detail, facts.outcome);
        const changed = syncParkedPhase(record, facts.finalizing ? 'finalizing' : record.censusPhase, row || undefined, facts) || restored;
        return (facts.cause && dropLine(record)) || changed;
    }

    function summary(record, source, view) {
        if (!isPortal(record) || !view.observedOutcome) return view;
        // Main's copy of an ending states its phase and cause: it does not carry every fact the host read them from. The
        // page's own line, in its reader's language, stands where it read the same outcome and found the cause itself: a
        // sentence that only says there is none to name yields to the host's. A Done marked `neutral` has no cause but facts
        // for Details, which a copy saved before 23 Dec 2026 stores as its cause, or a count of left files the page reads.
        const { phase: told, cause, neutral } = endsWork(source) && source.completion_notice || {};
        const observedOutcome = observePortalOutcome(record, source, told || view.observedOutcome);
        const own = told === view.observedOutcome && view.activityPreview
            && !['cause_unrecorded', 'reason_undescribed'].some((code) => view.activityPreview.startsWith(taskReasonPhrase(code).replace(/\.$/, '')));
        return { ...view, observedOutcome, ...(view.terminal ? taskPresentation(observedOutcome, toldNobody(view)) : {}),
            ...(observedOutcome === told && !own && cause !== undefined ? { activityPreview: neutral && told === 'done' ? '' : cause } : {}) };
    }

    // Replace the live census line with the closing sentence or held cause, as on the finished card. An ending no census
    // lists any more, its wrap-up still open in its own record, keeps the cause of the word it says between the reads.
    function dropLine(record) {
        const { finished, observedOutcome, observedCause } = record;
        const line = finished ? closingLine(record) : (observedCause?.outcome === observedOutcome && observedCause?.text) || '';
        record.collapsedActivity = line;
        return renderCollapsedActivity(record, line);
    }

    // A record read after a receipt holds that receipt's own delivered answer: its attempt, binding and send.
    const holdsReceipt = (detail, data, recovery) => {
        const held = detail?.finalization_recovery;
        return detail?.task_id === data.task_id && attemptOf(detail) === data.task_attempt
            && Boolean(deliveredAnswerCause(detail, detail.reason_code))
            && held?.delivery_bound === true && held.attempt === data.task_attempt && held.chat_id === recovery.chat_id
            && held.delivery_id === recovery.delivery_id;
    };

    // The owner socket already carries the addressed room's revision. Only the outcome of the exact
    // mounted portal crosses this presentation boundary; no Project timeline, words or delivery details do.
    // A portal that cannot place the receipt on the attempt it shows reads its own record after the receipt.
    // Matching delivery proves that attempt directly, even if a census repaint barred the read from painting
    // ordinary detail. A later attempt, another address, a newer answered read or a newer ending still wins.
    function reflectRecoveredOutcome({ chat_id: room, data }) {
        const record = records.get(data.task_id), outcome = data.current_outcome, recovery = outcome?.finalization_recovery;
        if (!isMain || data._historical || data.parent_task_id || !isPortal(record)
                || !record.root.isConnected || !Number.isSafeInteger(room) || room !== data.chat_id
                || outcome?.outcome_phase !== 'done' || outcome.task_id !== data.task_id
                || !Number.isSafeInteger(data.task_attempt) || outcome.task_attempt !== data.task_attempt
                || outcome.status !== 'failed' || recovery?.delivery_bound !== true || recovery.attempt !== data.task_attempt
                || !Number.isSafeInteger(recovery.chat_id) || recovery.chat_id <= 0) return false;
        const cause = deliveredAnswerCause(outcome, outcome.reason_code);
        if (!cause) return false;
        const project = record.root.dataset.projectId, attempt = data.task_attempt;
        const known = () => Math.max(record.cardAttempt ?? -1, presentSources(record).attempt ?? -1);
        const stillCurrent = () => {
            const binding = bindings[record.groupId];
            return records.get(data.task_id) === record && record.root.isConnected && record.root.dataset.projectId === project
                && currentRoom(record) === room && (binding?.origin_bound || !binding?.project_id || binding.project_id === project)
                && known() <= attempt;
        };
        if (!stillCurrent()) return false;
        const current = { task_id: outcome.task_id, task_attempt: attempt, revision: outcome.revision,
            status: outcome.status, outcome_phase: outcome.outcome_phase };
        const frame = { type: data.type, task_id: data.task_id, task_attempt: attempt,
            outcome_final: true, current_outcome: current };
        const paint = (confirmedAttempt) => onDomWrite(() => {
            if (!stillCurrent() || !lateOutcomeIsCurrent(record, frame, confirmedAttempt)
                    || !acceptLiveFrame(frame, false, () => record)) return false;
            record.portalProof = { epoch: record.readEpoch ?? 0, ended: true };
            observePortalOutcome(record, current, current.outcome_phase, current);
            record.collapsedActivity = boundActivityPreview(taskReasonPhrase(cause));
            record.collapsedActivityLead = '';
            record.causeHeld = true;
            const ended = card.finish(record.groupId, current.outcome_phase);  // an open card's closing line follows its end
            return dropLine(record) || ended;
        });
        if (!record.finished && (record.cardAttempt ?? known()) !== attempt) {
            return onDomWrite(() => {
                const barrier = record.readEpoch ?? 0;
                record.portalProof = { ...record.portalProof, epoch: barrier };
                card.missing(record.groupId);  // join its ordinary GET, but commit the matched receipt independently
                const confirmReceiptRead = (again) => readCardDetail(record, { after: barrier }).then((detail) => {
                    if (!stillCurrent()) return;
                    // A superseding read may already have answered; keep the existing one-read retry, never a poll.
                    if (detail === undefined && again) return confirmReceiptRead(false);
                    const epoch = detail?.[READ_EPOCH];
                    if (epoch > barrier && epoch === record.answeredEpoch && holdsReceipt(detail, data, recovery)) paint(attempt);
                }, () => {});
                void confirmReceiptRead(true);
                return false;
            });
        }
        return paint();
    }

    // A portal's title is renamed by its naming owner (task_episodes.js `renamed`), and any other writer is met at the
    // next census: the Project reference names itself again, `Project` beside the same words.
    function relabel(record) {
        if (isPortal(record) && record.portalRefEl) nameProjectReference(record.portalRefEl);
    }

    function present(record) {
        if (!isPortal(record)) return false;
        const { room, row, work: projected, attempt } = presentSources(record);
        // The work this portal stands for, as a listed snapshot proved it (an episode's work never changes): Back still
        // ties it to that work's let-go cards once the episode ended and left the snapshot (room_work.js goBack).
        if (projected?.work_id) record.portalWork = String(projected.work_id);
        const moved = room !== null && record.portalRoom != null && record.portalRoom !== room;
        if (moved) record.controlEpisode = {};
        if (room !== null) record.portalRoom = room;
        const work = liveProjection(projected, record.groupId);
        const projectedEnding = projected?.episode?.live === false && isTerminalTaskDetail({ status: projected.outcome });
        // Remember the source, not a repaint of the same body or a later gap, as the GET's freshness boundary.
        const source = row || (work && (work === projected ? work : projected.members.states[record.groupId])) || (projectedEnding && projected);
        const sameEnding = projectedEnding && record.portalProof?.ended && attempt === record.controlQueueAttempt;
        if (moved || (source && source !== record.portalProof?.source && !sameEnding)) {
            record.portalProof = { source, epoch: record.readEpoch ?? 0, ended: projectedEnding };
        }
        record.portalActivity = record.finished ? null : row;  // scalar count for the attempt fold, not authority
        // Its last census count outlives a census that omits the work or a lost connection; it grants no control.
        if (!record.finished && Number.isInteger(row?.tool_calls)) record.portalCalls = row.tool_calls;
        noteControlQueue(record, attempt);
        if (record.finished) {
            if (projectedEnding || censusComplete) missingEnding(record);
            const controls = card.controls(record);
            return dropLine(record) || controls;
        }
        relabel(record);
        const finalizing = !projectedEnding && (work?.transition === 'finalizing' || row?.phase === 'finalizing');
        // An explicit immediate cancellation wins even beside older upkeep.
        const stopped = row?.status === 'cancelled';
        const facts = phaseFacts(record, row, finalizing, (finalizing || projectedEnding) && projected?.outcome);
        record.finalizingHold = Boolean(finalizing);
        if (stopped || projectedEnding || (facts.ended && !finalizing)) {
            const changed = card.finish(record.groupId, stopped ? 'cancelled' : facts.outcome);
            if (projectedEnding) missingEnding(record);
            return dropLine(record) || changed;
        }
        let changed = applyPortalWorkView(record, work, Boolean(row));
        const phase = finalizing ? 'finalizing' : row?.phase || (work ? '' : 'unknown');
        if (row || work || !record.historicalUnavailable || record.reviewAnchor) {
            changed = card.restore(record, row?.project_admission_hold) || changed;
        }
        changed = syncParkedPhase(record, phase, row || undefined, facts) || changed;
        if (!row) {
            if (!work && censusComplete && record.root?.isConnected) {
                changed = dropLine(record) || changed;
                card.missing(record.groupId);
            }
            changed = card.meta(record) || changed;
            return Boolean(card.controls(record) || changed);
        }
        // Only a worker's row dates its start (`workerStart`); else the card keeps its first row's time.
        record.startedAt = Date.parse(workerStart(row)) || 0;
        // Its census row also says which place called the work (task_origin.js): a portal has no frame to say it.
        changed = noteOrigin(record, row) || changed;
        const now = portalPresent(row);
        if (now.line) record.collapsedActivity = boundActivityPreview(now.line);
        noteObservedEnding(record, { observedOutcome: facts.outcome, observedCause: facts.cause });
        const line = observedCauseOf(record) || (now.line && record.collapsedActivity);
        if (line) changed = renderCollapsedActivity(record, line) || changed;
        if (now.lineAt) {
            record.latestActivityRaw = now.lineAt;
            record.latestActivityTs = normalizeLogTs(now.lineAt);
        }
        if (Number.isInteger(now.toolCalls)) record.toolCalls = now.toolCalls;
        changed = card.meta(record, taskCostProjection(row, now.lineAt || '')) || changed;
        return Boolean(card.controls(record) || changed);
    }

    // The author's final reached Main (the folded message stays an ordinary message at its time). Its
    // portal settles from the row's own typed outcome when the host stamped one, else from the durable
    // task detail — never from the bare lifecycle word, which cannot tell Done from Failed.
    function settle(row) {
        const id = key(row?.task_id);
        if (!id) return false;
        const record = records.get(id);
        if (!isPortal(record)) {
            completions.set(id, row);
            while (completions.size > 200) completions.delete(completions.keys().next().value);
            // A final of a work Main holds no card for may be a portal's Continue that ended unseen.
            if (!record?.root?.isConnected) askAll(askAbout(id, key(row.project_id)));
            return false;
        }
        completions.delete(id);
        if (row.outcome_axes) return card.summary({ ...row, outcome_final: true });
        if (!record.finished) card.missing(id);
        else missingEnding(record);
        return false;
    }

    /** One door for every binding source; true when the DOM changed. */
    function bind(record, project = {}) {
        if (!isMain || !record || record.isSubagent || !project?.id) return false;
        delete record.root.dataset.projectCreating;
        const fresh = !isPortal(record);
        if (record.root.dataset.projectId !== project.id) {
            if (!fresh) {
                record.controlEpisode = {};
                record.portalProof = { epoch: record.readEpoch ?? 0 };
            }
            record.portalRoom = null;
        }
        let changed = bindWorkPortal(record, { id: project.id, name: project.name || projects.get(project.id)?.name || '' });
        if (!fresh) return changed;
        refitCollapsedActivity(record);  // a portal shows two lines, not three
        // The room holds the timeline: a portal is never shown expanded, and it no longer converts.
        changed = card.collapse(record) || changed;
        if (record.turnProjectBtn) { record.turnProjectBtn.remove(); record.turnProjectBtn = null; changed = true; }
        const completion = completions.get(record.groupId);
        if (completion) changed = settle(completion) || changed;
        changed = present(record) || changed;
        changed = card.meta(record) || changed;
        reconcilePortalNotes(feed);
        return changed;
    }

    // The successor's census row names its Project: its card is minted as that Project's portal, at its own
    // start, and the episode chain then gives it the work's place and first name. No row, no card.
    function adopt(successorId) {
        const row = census.get(successorId);
        const projectId = key(bindings[successorId]?.project_id) || key(row?.project_id);
        if (!isPortal(follows.get(successorId)) || !row || !projectId) return false;
        follows.delete(successorId);
        const record = card.get(successorId);
        if (!record || record.isSubagent) return false;
        // A queued row's time is its queue time, or 0, which would pin the card above the whole feed: only a start places it.
        const started = workerStart(row);
        if (started) card.reanchor(record, started);
        const changed = bind(record, { id: projectId, name: key(row.project_name) });
        card.show(record);
        return Boolean(changed || record.root.isConnected);
    }

    // A successor the census does not list (it may have ended before any census saw it) keeps its own durable record,
    // read through the existing task read; that record is then its whole present here. Read once: an absent record
    // keeps the old card, a failed read asks again at the next census.
    function hydrate(successorId) {
        if (census.has(successorId) || !follows.has(successorId) || hydrating.has(successorId)) return;
        hydrating.add(successorId);
        void fetchTaskDetailStrict(successorId).then((detail) => {
            if (detail) onDomWrite(() => adoptRecord(successorId, detail));
            else follows.delete(successorId);
        }, () => {}).finally(() => hydrating.delete(successorId));
    }

    // The record names the successor's Project and outcome: its card is minted as that Project's portal at its own
    // start, settled from its durable outcome, and the episode chain gives it the work's place and first name. A
    // record that names no Project is no portal's successor: the old card stays.
    function adoptRecord(successorId, detail) {
        if (census.has(successorId) || !isPortal(follows.get(successorId))) return false;
        const projectId = key(bindings[successorId]?.project_id) || key(detail?.project_id);
        follows.delete(successorId);
        const record = projectId ? card.get(successorId) : null;
        if (!record || record.isSubagent) return false;
        const started = durableStart(detail.terminal_time?.attempt?.started_at);
        if (started) card.reanchor(record, started);
        let changed = bind(record, { id: projectId, name: key(detail.project_name) });
        if (!record.finished && isTerminalTaskDetail(detail)) changed = card.summary({ ...detail, task_id: successorId }) || changed;
        card.show(record);
        return Boolean(changed || record.root.isConnected);
    }

    /** The episode chain's hand-off: a portal's admitted successor, which runs where Main sees no frame of it; in a room,
     *  any card's successor, whose frames reach it (`adoptHere`). */
    function follow(successorId, predecessor) {
        const id = key(successorId);
        if (!id || !predecessor) return false;
        if (isMain !== isPortal(predecessor)) return false;
        if (!isMain) return Boolean(onDomWrite(() => adoptHere(id, predecessor.groupId)));
        follows.set(id, predecessor);
        const adopted = Boolean(onDomWrite(() => adopt(id)));
        if (!adopted) hydrate(id);
        return adopted;
    }

    // The census can prove a start without owning a card. Only draw a new card while its predecessor is held.
    function adoptHere(id, predecessorId) {
        const row = census.get(id), held = records.get(id);
        if (held?.isSubagent) return false;
        const started = roomStart(row);
        if (started) {
            const attempt = attemptOf(row) ?? 1, prior = roomStarts.get(id);
            if (attempt < roomEpisodeAttempt(held, prior)) return false;
            if (attempt !== prior?.attempt) {
                roomStarts.delete(id); // a newer observation earns the newest slot in the bounded room cache
                roomStarts.set(id, { started, attempt });
                while (roomStarts.size > 200) roomStarts.delete(roomStarts.keys().next().value);
            } else if (held?.root.isConnected) return false;
        }
        if (!held && !records.has(predecessorId)) return false;
        if (!started) {
            if (!held?.root?.dataset.ts || held.root.isConnected) return false;
            card.show(held);
            return Boolean(held.root.isConnected);
        }
        const record = held || card.get(id);
        const { ts, tsTail } = record.root.dataset, mounted = record.root.isConnected;
        if (!held) card.restore(record, row.project_admission_hold);
        card.show(record);
        return mounted ? ts !== record.root.dataset.ts || tsTail !== record.root.dataset.tsTail
            : Boolean(card.controls(record) || record.root.isConnected);
    }

    function roomStart(row) { return !row?.parent_task_id && row?.chat_id === chatId ? workerStart(row) : ''; }

    // Reading does not retire evidence or the admitted link. The timing owner selects the attempt and its start together.
    const observedRoomAttempt = (record) => roomStarts.get(record.groupId);

    // Read a settled card's own record once for the roots that may be its Continue, all those one census names in one
    // read; the card's normal detail path (`card.note`) then folds an admitted link. An absent record is an answer; a
    // failed read, or a claim on a root still bound, asks again.
    function ask(record, roots, confirmedPress = false) {
        const pair = (rootId) => `${record.groupId}|${rootId}`;
        const asking = record ? roots.filter((rootId) => rootId && (confirmedPress || !asked.has(pair(rootId)))) : [];
        if (!asking.length) return;
        for (const rootId of asking) asked.add(pair(rootId));
        void readCardDetail(record, { fresh: true }).then((detail) => {
            const claimed = detail?.continued_by?.successor_task_id;
            if (asking.includes(claimed) && !admittedSuccessor(detail)) asked.delete(pair(claimed));
            if (detail && record.root?.isConnected) onDomWrite(() => card.note(record, detail));
        }, () => asking.forEach((rootId) => asked.delete(pair(rootId))));
    }
    const askAll = (wanted) => wanted.forEach((roots, record) => ask(record, roots));

    // The owner's own press on a card here (task_continue.js) names its successor at once: read the record now, so
    // the successor joins the same card when its first frame lands, not at the next census.
    feed?.addEventListener?.('ouro:task-continued', (event) => {
        endings?.continued(event?.detail?.taskId, event?.detail?.successorId);
        const record = records.get(key(event?.detail?.taskId));
        if (record?.root?.isConnected) ask(record, [key(event.detail.successorId)], true);
    });
    /** The host's `owner_continue_admitted`, which every socket hears wherever Continue was pressed. It is written only once
     *  the successor is durably admitted, whatever the predecessor's own record still says, so it is the episode edge
     *  itself (`card.admit`, task_episodes.js). Then the one predecessor it names, if this chat draws it, reads its record
     *  once, for its facts and Continue control, however soon the successor ends. Nothing else is asked. */
    const drawnRoot = (id) => {
        const record = records.get(id);
        return record?.root?.isConnected && !record.isSubagent ? record : null;
    };
    function continueAnchor(id) {
        const visited = new Set();
        for (; id && !visited.has(id); id = predecessorOf(id)) {
            const record = drawnRoot(id);
            if (record) return record;
            visited.add(id);
        }
        return null;
    }
    // A mounted root or the room's Back bookmark vouches for an edge. During a hold, earlier kept edges and
    // binding rows also count: the room will process those first when shown.
    function continueEdge(event, seen) {
        const before = key(event.predecessor_task_id), next = key(event.task_id);
        if (event._historical || !before || !next || before === next) return null;
        const anchor = continueAnchor(before);
        return anchor || seen?.continues?.has(before) || holdsReadingEpisode(before) ? { before, next, anchor } : null;
    }
    function keepsContinue(event, seen) {
        const edge = continueEdge(event, seen);
        if (edge) (seen.continues ||= new Set()).add(edge.next);
        return Boolean(edge || endings?.has(event.predecessor_task_id));
    }
    function continued(event) {
        endings?.continued(event.predecessor_task_id, event.task_id);
        const edge = continueEdge(event);
        if (!edge) return;
        const { before, next, anchor } = edge;
        onDomWrite(() => card.admit?.(before, next, anchor));
        if (anchor) ask(drawnRoot(before), [next]);
    }

    // A Continue made anywhere else (another chat or tab, the mind) is written on the predecessor's own record. A work
    // that may be its successor (a new root in the census, or, for a portal, a new binding or a final of a work Main
    // holds no card for) is when a settled card here asks: one whose Continue control names no successor yet, or that
    // work. A root with a frame here or a known start in this room may ask the local cards; a root of another room
    // may ask only its Project's Main portals. Only the predecessor's admitted link joins the cards. Each card's roots
    // gather in `wanted` (card -> roots), for one read of its record however many roots one census lists.
    function askAbout(rootId, projectId = '', startsHere = false, wanted = new Map()) {
        if (!rootId || (isMain ? follows.has(rootId) : predecessorOf(rootId))) return wanted;
        const candidate = records.get(rootId);
        const here = startsHere || candidate?.root?.isConnected;
        for (const record of records.values()) {
            if (record.isSubagent || !record.finished || !record.root?.isConnected || record.root.dataset.episodeOf
                || record === candidate) continue;
            const scoped = here ? !isPortal(record) && !candidate?.episodeName
                : isMain && isPortal(record) && Boolean(projectId) && projectId === record.root.dataset.projectId;
            const named = scoped ? continueControlSuccessor(record) : null;
            if (named !== null && (!named || named === rootId)) wanted.set(record, [...(wanted.get(record) || []), rootId]);
        }
        return wanted;
    }

    function askContinued(wanted = new Map()) {
        for (const row of census.values()) {
            if (row?.kind === 'managed_task' && !row.parent_task_id) {
                askAbout(key(row.activity_id), key(row.project_id), !isMain && Boolean(roomStart(row)), wanted);
            }
        }
        askAll(wanted);
    }

    /** `/api/state`: the census of EVERY chat (a portal's work runs in its room's chat), bindings and names (Main). */
    function sync(data, episodes = null) {
        if (!data || typeof data !== 'object') return retire();
        const current = isConnected() && data.supervisor_ready !== false;
        // Retire only this consumer's current evidence, not the room's retained projection or durable bindings.
        census.clear();
        projectedEpisodes = current ? episodes : null;
        endings?.census(projectedEpisodes);
        censusComplete = false;
        if (current && Array.isArray(data.active_chat_activities)) {
            for (const row of data.active_chat_activities) {
                const id = key(row?.activity_id);
                if (id) census.set(id, row);
            }
            const workReadComplete = data.works_complete === true || (!Array.isArray(data.works) && data.works_complete == null);
            censusComplete = data.active_chat_activities_complete === true && data.supervisor_ready === true && workReadComplete;
        }
        if (!isMain) {
            // Look up admitted edges only for roots this census named. Paging a card does not unsubscribe its ID.
            const waiting = [...census.keys()].map(id => [id, predecessorOf(id)]).filter(([, predecessor]) => predecessor);
            if (waiting.length) onDomWrite(() => {
                let changed = false;
                for (const [id, predecessor] of waiting) changed = adoptHere(id, predecessor) || changed;
                return changed;
            });
            return askContinued();
        }
        if (Array.isArray(data.projects)) for (const project of data.projects) if (project?.id) projects.set(project.id, project);
        let fresh = [];
        if (data.task_bindings && typeof data.task_bindings === 'object') {
            if (bindingsKnown) fresh = Object.keys(data.task_bindings).filter((id) => !(id in bindings));
            bindings = data.task_bindings;
            bindingsKnown = true;
        }
        reconcile({ retry: current });
        const wanted = new Map();
        for (const id of fresh) if (!records.get(id)?.root?.isConnected) askAbout(id, key(bindings[id]?.project_id), false, wanted);
        askContinued(wanted);
    }

    // Every mounted card against the census and bindings last read; a census also reads again the followed successors
    // whose record read failed (`retry`).
    function reconcile({ retry = true } = {}) {
        onDomWrite(() => {
            let changed = false;
            for (const record of records.values()) {
                if (record.isSubagent || !record.root?.isConnected) continue;
                const row = census.get(record.groupId);
                const binding = bindings[record.groupId];
                const projectId = key(!binding?.origin_bound && binding?.project_id) || rowRoomProject(row);
                if (!isPortal(record) && projectId) {
                    changed = bind(record, { id: projectId, name: key(row?.project_name) }) || changed;
                } else changed = present(record) || changed;
                const work = projectedEpisodes?.get(record.groupId);
                if (record.turnProjectBtn && !isCardConvertible(record, work)) {
                    changed = syncConvert(record, false) || changed;
                } else if (!record.turnProjectBtn && work?.convertible_to_project === true && card.hasWork?.(record)) {
                    changed = syncConvert(record, true) || changed;
                }
            }
            for (const successorId of [...follows.keys()]) changed = adopt(successorId) || changed;
            return reconcilePortalNotes(feed) || changed;
        });
        if (retry) for (const successorId of [...follows.keys()]) hydrate(successorId);
    }

    /**
     * Cards a history replay mounted after the last `/api/state` was read meet that census now: a reload's state can
     * arrive before its history draws the cards, and the next census is a poll away. It starts no reads of its own (no
     * Continue asks, no retried successor read): a card it reconciles reads its record through the room's missing-work
     * path, which stays quiet while away.
     */
    function refresh() {
        if (isMain) reconcile({ retry: false });
    }

    /**
     * A disconnect: the census read before it proves nothing after it, so no card meets it (a replay, a first binding)
     * until the next one.
     */
    function retire() {
        censusComplete = false;
        projectedEpisodes = null;
        endings?.census(null);
        census.clear();
        refresh();
    }

    /**
     * A `project_started` / `project_handoff` row says which work moved where: it binds that work's card at
     * the row's place (the request's position) instead of drawing a second entry.
     */
    function bindRow(row) {
        const taskId = key(row?.task_id);
        const projectId = key(row?.project_id);
        if (!isMain || !taskId || !projectId) return false;
        return onDomWrite(() => {
            const record = card.get(taskId);
            if (!record || record.isSubagent) return false;
            const name = key(row.task_name);
            if (name && !record.suggestedName) {
                record.suggestedName = name;
                if (record.titleEl.textContent !== name) record.titleEl.textContent = name;
            }
            if (row.ts) card.reanchor(record, row.ts);
            const changed = bind(record, { id: projectId, name: key(row.project_name) });
            card.show(record);
            // Mounted now: the owner's routing note it represents steps aside.
            reconcilePortalNotes(feed);
            return Boolean(changed || record.root.isConnected);
        });
    }

    // The typed refusals that leave the work in Main. Their one sentence is the server's 409 `error`
    // (``project_placement.NAMING_REFUSALS``), shown as written; this card only picks its translation key.
    const NAMING_REFUSALS = new Set(['project_name_source_unavailable', 'project_name_unavailable',
        'project_naming_route_unavailable', 'project_naming_route_confirmation', 'project_naming_route_upgrade',
        'project_naming_route_engine_scope', 'continuation_pending', 'continuation_family_too_long']);

    // Conversion keeps the card: the same node becomes the work's portal (status, latest line, meta,
    // its controls and the Project reference), so the work never disappears from Main. The timeline
    // lives in the room from now on; the task keeps running and keeps its Stop.
    function converted(record, { project, handoff_receipt }) {
        return onDomWrite(() => {
            const changed = bind(record, project || {});
            // A binding whose Main receipt is not durable keeps its visible gap mark (the toast says why).
            if (handoff_receipt && !DURABLE_RECEIPTS.has(handoff_receipt)) record.root.dataset.receipt = handoff_receipt;
            onConverted();
            return changed;
        });
    }

    /** The owner's Turn into project: the same move the mind makes, then this card becomes its portal. */
    async function turnIntoProject(record) {
        if (!record || isPortal(record) || record.root?.dataset?.projectCreating === '1') return;
        const taskId = key(record.groupId);
        record.root.dataset.projectCreating = '1';
        // The control itself reports the in-flight conversion; Stop stays where it was, because the
        // task keeps running whatever the bind answers.
        const btn = record.turnProjectBtn;
        if (btn) { btn.disabled = true; paintConvertDoor(record); }
        try {
            // The server owns the destination id, reuses a proven title or tries Light once; task controls stay independent.
            const payload = await apiClient.projectFromTask(taskId);
            const project = payload?.project;
            if (!project?.id || payload?.binding?.project_id !== project.id) {
                throw new Error(tx('Project binding response is unconfirmed; check the Project list before retrying.'));
            }
            showToast(fmt(payload.adopted ? 'Project opened: {name}' : 'Project created: {name}', { name: project.name || project.id }), 'ok');
            window.dispatchEvent(new CustomEvent('ouro:project-created', { detail: { project } }));
            converted(record, payload);
            const notice = receiptNotice(payload.handoff_receipt);
            if (notice) showToast(notice, 'warn');
        } catch (exc) {
            if (isPortal(record)) return; // A concurrent reply may already have bound the card.
            const reason = exc?.body?.reason_code;
            const detail = NAMING_REFUSALS.has(reason)
                ? tr(`task.card.project_refused.${reason}`, exc.message)
                : fmt('Project conversion not confirmed: {reason}', { reason: exc.message || exc });
            showToast(detail, 'error', { dismissLabel: tr('toast.dismiss', 'Dismiss notice') });
        } finally {
            delete record.root.dataset.projectCreating;
            const current = record.turnProjectBtn;
            if (!isPortal(record) && current) {
                current.disabled = false;
                paintConvertDoor(record);
            }
        }
    }

    /** The card's Turn into project, wanted on an unbound convertible Main root card with work (server truth). */
    function syncConvert(record, hasWork) {
        const projected = projectedEpisodes?.get(record.groupId);
        if (typeof projected?.convertible_to_project === 'boolean') {
            record.convertibleToProject = projected.convertible_to_project;
        }
        const bound = Boolean((globalThis.window?.__ouroTaskBindings || {})[record.groupId] || bindings[record.groupId]);
        const wanted = Boolean(isMain && hasWork && !record.isSubagent && !isPortal(record) && !bound
            && isCardConvertible(record, projected));
        if (wanted === Boolean(record.turnProjectBtn)) return false;
        if (!wanted) {
            record.turnProjectBtn.remove();
            record.turnProjectBtn = null;
            return true;
        }
        const actions = actionsOf(record);
        if (!actions) return false;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-sm btn-default ui-hit-area';
        btn.dataset.turnIntoProject = '1';
        btn.disabled = record.root.dataset.projectCreating === '1';
        btn.addEventListener('click', (event) => {
            event.stopPropagation();
            turnIntoProject(record);
        });
        record.turnProjectBtn = btn;
        paintConvertDoor(record);
        actions.prepend(btn);
        return true;
    }

    /**
     * A host-stamped Project lifecycle row (ARCHITECTURE §3.1 Main rows), live and replayed alike. A start or transfer
     * row in Main only says where the work went: Main shows that work's own card (its portal), never a second entry
     * beside it; a room has no such row. A completion row is the author's folded final and also settles the portal.
     */
    const endsWork = msg => isMain && msg.system_type === 'project_completion_summary';
    const bindsPortal = msg => isMain && ['project_started', 'project_handoff'].includes(msg.system_type) && msg.task_id && msg.project_id;
    function row(msg, text, opts) {
        if (bindsPortal(msg)) {
            if (opts?.historyId) remember(`history:${opts.historyId}`);
            return bindRow(msg);
        }
        const added = append(msg, text, { ...opts, reply: msg });
        if (endsWork(msg)) {
            settle(msg);
            endings.note(msg, added);
        }
        return added;
    }

    return { activity, workOf, acceptsDetail, observeDetail, summary, bind, bindRow, continued, keepsContinue, follow, observedRoomAttempt, present, refresh, reflectRecoveredOutcome,
        rememberHeldBinding: (msg, seen) => { if (bindsPortal(msg) || endsWork(msg)) (seen.continues ||= new Set()).add(key(msg.task_id)); },
        relabel, retire, row, settle, sync, syncConvert, turnIntoProject };
}
