// What waits on the owner in Main has no section of its own (DESIGN "Project question
// mirror"): questions keep their place in the feed, and a task that cannot continue without
// the owner is one System message there with the task's own controls. One amber pill among the
// composer's pills reaches whichever of them is off screen: straight, or through a list where several
// wait. It owns no polling or saved state:
// `/api/state` names the canonical questions and actions, the feed holds their cards. The work Panic
// stopped is one System message more, the owner's choice of what to resume (panic_recovery.js); a work
// whose card offers only that Resume keeps no second card here — the message's row is its card, with its
// Stop…, and the message the pill's one count — while a card for anything else, or a work the list cannot
// name, stays the owner's door. A wait uses its own mounted card when possible; a System editor in use stays put.
// The pill follows that choice (DESIGN "Deduplicate the same quiz/wait identity").
import { createModelWaitController, setWaitInert } from './model_wait.js';
import { fetchJson, withinRequestLifetime } from './api_client.js';
import { patchRows, writeText } from './kept_rows.js';
import { isCoarsePointer, isStackLayout } from './layout.js';
import { openSheet } from './model_sheet.js';
import { QUESTION_ICON, fluentIcon } from './page_icons.js';
import { createPanicRecovery, panicCards } from './panic_recovery.js';
import { readBand } from './project_read_state.js';
import { projectReference, nameProjectReference } from './project_reference.js';
import { closeExpiredOffer, createTaskCloseButton, createTaskResumeButton, openTaskControlMenu, requestStop, hurryTaskAction, resumeEligible, resumePending,
    resumeTaskAction, taskCloseLabel, taskResumeLabel, ACTION_RESUME, ACTION_HURRY, ACTION_STOP_NOW, TASK_CONTROL_TRIGGER_LABEL } from './task_control_menu.js';
import { desiredLiveCardPhase, setLiveCardPhase, syncParkedPhase } from './task_phase_chip.js';
import { indexDeadlineExpired, memberState, reasonText, resumeAttemptWords, workLine, workOfEpisode } from './work_status.js';
import { ANSWERABLE_QUIZ_STATES, questionChipWords, questionPresentation, questionWaits, questionWords, unknownDeliveryRemovable,
    vouchedBy } from './question_presentation.js';
import { bindScrollFade } from './scroll_fade.js';
import { createSystemMessageActions } from './ui_helpers.js';
import { bindPopoverPosition } from './ui_interactions.js';
import { dayHeading, formatMsgTime } from './utils.js';
import { showToast } from './toast.js';
import { currentLanguage, fmt, patchChromeAttribute, tx, withPassiveLookups } from './i18n.js';
import { normalizeConsciousness } from './consciousness_api.js';
import { allowanceHold, heldWake, monthRules, totalBudgetNow, wakeResumeRoomWords } from './consciousness_words.js';
import { verifiedRunTitle, workTitle } from './task_episodes.js';

const GLYPH = QUESTION_ICON.replace('<svg ', '<svg class="chat-question-nav-glyph" ');
const ARROW = fluentIcon('arrow-up', 12, 'regular').replace('<svg ', '<svg class="chat-question-nav-arrow" ');  // the set's vertical arrow; `.down` turns it when the question lies below
// An unanswered question stays current after its author ends (until answered or closed). A late
// answer whose delivery a restart left unknown waits on the owner too: only they can remove it
// from pending, and its card offers that.
const SETTLED = ['answered', 'closed', 'superseded'];
const waitsAnswer = row => ANSWERABLE_QUIZ_STATES.includes(row.quiz_state);
const waitsOwner = questionWaits;  // the one rule the rooms' amber follows too (question_presentation.js)
const rowKey = row => `${row.task_id}:${row.quiz_id}`;
const waitPortal = node => node?.closest('.chat-live-card[data-portal="1"]');
const TITLE_CHARS = 100;  // two lines of the list, three on a phone
let nameSeq = 0;
const REASONS = { budget: 'Paused at the spending limit. Change the limit if needed, then Resume.',
    restart: 'Needs Resume after the restart.', resume: 'Needs an explicit Resume.',
    model_access: 'Needs you to restore model access.' };
// The spending limit named, where the same body proves which one held its own wake: the past stop, then what the same
// body's budget says now (raising it is the step only while nothing is left).
const TOTAL_BUDGET_REASON = 'Paused when the total budget was spent.';
const MONTH_REASON = 'Paused when the spending limit was reached.';  // the total may have stopped it before a month ruled
const systemSender = () => tx('System', 'chat.sender.system');

// The wake the same body names as held: at its daily share, what its Resume may add (in Costs' words), said beside
// that Resume on its card; by the total budget, that budget as its reason. Any other task, a wake held for another cause
// and a host that does not say add nothing.
function heldWakeRoom(data) {
    const bg = data?.bg_consciousness_state;
    if (!bg || typeof bg !== 'object') return null;
    const wake = normalizeConsciousness(bg, { enabled: data.bg_consciousness_enabled });
    if (!heldWake(wake)) return null;
    const { available, remaining_known_usd, limit_usd, month } = data.accounting || {};
    return { taskId: wake.liveWakeTaskId, wake, accounting: { available, remaining_known_usd, limit_usd, month } };
}

// A direct Project turn's activity need not carry `cancelable`. Join its queue ordinal to the same read's
// Stop offer, never to the member's physical attempt (which starts at zero for a direct turn).
function mirrorStop(data, action, work, id) {
    const member = work?.members?.states?.[id];
    return action.kind === 'direct_chat' && action.project_id && action.activity_id === id
        && Number.isSafeInteger(action.chat_id) && action.chat_id > 1 && String(work?.room) === String(action.chat_id)
        && work?.confirmed === true && member?.confirmed === true && Number.isSafeInteger(action.task_attempt)
        && action.task_attempt > 0 && member.queue_attempt === action.task_attempt && data.supervisor_ready === true
        && Array.isArray(work.controls)
        && work.controls.some(offer => offer?.action === 'stop' && offer.target === id && offer.scope === 'cascade');
}

// `reading` returns the chat's reading position (chat_reading_position.js), read when used like the
// question owner: a landing claims it, as any other navigation does, so the feed stops following the live edge.
export function createMainWaiting({ page, messagesDiv, toolbar = page?.querySelector('.chat-toolbar-row'), insertMessageNode,
    stampNodeTimestamp, openSettings, refresh = () => {}, mutate = fn => fn(), decision = () => null,
    revealQuestion = () => {}, reading = () => null, noticeVisible, cardWaits = () => null,
    online = () => true, surface = node => node }) {
    // The question owner (chat_decision.js), read when used: chat.js creates it after this navigator.
    const owner = () => decision() || {};
    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = 'chat-question-nav ui-hit-area';
    pill.setAttribute('data-i18n-skip', '');
    pill.hidden = true;
    pill.innerHTML = `${GLYPH}<span class="chat-question-nav-count"></span><span class="chat-question-nav-word"></span>${ARROW}`;
    toolbar?.append(pill);
    const records = new Map();
    let questions = [];  // the canonical rows that wait on the owner
    // Rows the latest census named while the socket was open: only these mount with their form
    // live. One kept from an older read (a gap, a failed read, a reconnect) mounts withheld until
    // its own canonical read confirms it.
    let fresh = new Set(), censusEvidence, portalEvidence = new WeakSet();
    let connected = true;
    const reviewEditors = new Map();
    let reviewReads = new AbortController();
    const waits = createModelWaitController({ getRecord: id => records.get(id), openSettings,
        onDomWrite: mutate, includeWait: (id, row) => records.get(id)?.systemWaits.has(row.wait_id) });
    // A work's `Stop…` where it waits on the owner: its card here, or its row in the Panic choice, whose box is its
    // Resume (so that menu offers none). Every effect re-checks `allowed` at press time.
    function stopControl(id, { row, allowed, resume = () => false, stopOnly = () => false }) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'btn btn-sm btn-default ui-hit-area';
        button.textContent = tx(TASK_CONTROL_TRIGGER_LABEL);
        button.addEventListener('click', () => {
            if (!allowed()) return;
            const exact = stopOnly(), opened = row();
            const canAct = action => button.isConnected && allowed() && (!stopOnly() || action === ACTION_STOP_NOW)
                && (!(exact || stopOnly()) || (row().task_attempt === opened.task_attempt && row().chat_id === opened.chat_id
                    && row().project_id === opened.project_id));
            openTaskControlMenu(button, { budgetPaused: row()?.phase === 'budget_paused', resume: resume(),
                actions: exact ? [ACTION_STOP_NOW] : null, canAct,
                onAction: async action => {
                    try {
                        // A Resume keeps its task pending until this re-read has settled (the request owner holds it).
                        if (action === ACTION_RESUME) { await resumeTaskAction(id, { settle: refresh }); return; }
                        if (action === ACTION_HURRY) await hurryTaskAction(id);
                        else await requestStop(id, action);
                        await refresh();
                    } catch (error) { showToast(fmt('Task control not confirmed: {reason}', { reason: error.message || error }), 'error', { translate: false }); }
                } });
        });
        return button;
    }
    const panic = createPanicRecovery({ insertMessageNode, stampNodeTimestamp, mutate, refresh, onChange: () => update(),
        stopControl, ...(noticeVisible ? { isVisible: noticeVisible } : {}) });

    // ---- owner-required actions: one System message per task, the task's own controls
    function recordFor(row) {
        const id = String(row.task_id || row.activity_id || '');
        let record = records.get(id);
        if (record) return record;
        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble system owner-action';
        bubble.dataset.ownerAction = id;
        bubble.tabIndex = -1;  // the pill lands keyboard focus on the message, beside its controls
        const sender = document.createElement('div');
        sender.className = 'sender';
        sender.textContent = systemSender();
        const root = document.createElement('section');
        root.className = 'owner-action-body';
        root.dataset.taskId = id;
        const heading = document.createElement('div');
        heading.className = 'model-wait-heading';
        const title = document.createElement('strong');
        title.setAttribute('data-i18n-authored', '');
        const phaseEl = document.createElement('span');
        const reason = document.createElement('div');
        reason.className = 'owner-action-reason';
        const controls = createSystemMessageActions();
        const timelineEl = document.createElement('div');
        timelineEl.hidden = true;
        heading.append(title, phaseEl);
        root.append(heading, reason, controls, timelineEl);
        bubble.append(sender, root);
        // The message stands only while the census says the task needs the owner, so its chip is the owner's move.
        record = { groupId: id, bubble, root, phaseEl, sender, title, reason, controls, timelineEl, reference: null,
            systemWaits: new Set(), onCard: new Map(), suppressed: new Set(),
            phaseSecondaryEl: null, row, available: true, finished: false, retired: false, ownerMove: true };
        records.set(id, record);
        // The time it is first seen: a blocker is a current fact, so it stands at the live edge.
        stampNodeTimestamp(bubble, new Date().toISOString());
        return record;
    }

    // Leaving attention (including turning on automatic review continuation) is not a grant.
    function releaseCardWait(node) {
        const portal = waitPortal(node), owner = node.dataset.owner !== '0', review = reviewEditors.has(node);
        if (!portal || owner) node.hidden = Boolean(portal);
        if (!portal || owner || review) setWaitInert(node, owner || review);
    }

    function removeAction(id, record) {
        for (const node of record.suppressed) releaseCardWait(node);
        for (const node of record.onCard.values()) releaseCardWait(node);
        waits.forget(id);
        record.bubble.remove();
        records.delete(id);
    }

    function withholdCardWaits(record) {
        for (const node of record.onCard.values()) {
            if (node.dataset.owner !== '0' || reviewEditors.has(node)) setWaitInert(node, true);
        }
    }

    // A quiet wait never gets an attention row. Keep only its already-engaged portal editor, and let a
    // current addressed activity vouch for that exact wait revision without creating a new Main action.
    function placeQuietWaits(id) {
        const cards = cardWaits();
        let changed = false;
        for (const { taskId, row, node, activity } of cards?.quietPortalWaits?.(id) || []) {
            if (cards.reviewAt(taskId, row.wait_id)) continue; // review liveness belongs to the addressed read
            const hidden = !cards.engagedAt(taskId, row.wait_id);
            const source = activity?.model_waits?.[row.wait_id];
            const inert = hidden || !connected || !portalEvidence.has(activity) || source?.state !== 'waiting'
                || source.wait_id !== row.wait_id
                || source.task_attempt !== row.task_attempt || source.revision !== row.revision
                || source.requires_owner_action !== false;
            if (node.hidden !== hidden || node.inert !== inert) {
                node.hidden = hidden;
                setWaitInert(node, inert);
                changed = true;
            }
        }
        return changed;
    }

    // A message a whole census no longer names asks nothing more: its controls are already inert (paint, unavailable),
    // and it leaves at a rest where that moves no line read (reading.unseen), as a settled question's Main copy does.
    function retireAction(id, record) {
        const go = () => removeAction(id, record);
        const rest = reading();
        if (!rest || !record.bubble.isConnected) { go(); return; }
        record.leaving ||= rest.whenResting(() => {
            if (records.get(id) !== record || !record.leaving) return true;
            if (!rest.unseen(record.bubble)) return false;
            record.leaving = null;
            mutate(() => { go(); return true; });
            update();
            return true;
        });
    }

    const canResume = record => connected && record.available && records.get(record.groupId) === record
        && record.row.can_resume === true && record.row.pause_cause !== 'owner' && !record.expired;
    const hasStop = row => row.cancelable === true || row.mirrorStop === true;

    function titleOf({ row, groupId }) {
        const projected = verifiedRunTitle(row, groupId, row.task_attempt);
        const authored = String(row.title || '').trim();
        return projected ? (projected.own_time_title === true && authored
            ? authored : workTitle(projected.text, projected.own_time_title))
            : row.suggested_name || row.task_name || row.title || row.project_name || tx('Task');
    }
    function paintTitle(record) {
        const name = titleOf(record);
        if (record.title.textContent !== name) record.title.textContent = name;
    }

    function reasonOf({ row, expired }) {
        const attempt = resumeAttemptWords(row.last_resume);
        const month = monthRules(row.heldWake?.accounting);
        const budget = row.attention_reason === 'budget' && row.heldWake?.wake.holdCause === 'total_budget';
        const resume = row.attention_reason === 'resume' && row.can_resume === true && row.pause_cause !== 'owner';
        const fallback = Object.hasOwn(REASONS, row.attention_reason) ? tx(REASONS[row.attention_reason])
            : row.reason || row.project_admission_hold?.label || '';
        const needs = expired && row.attention_reason !== 'model_access'
            ? (row.expiredSource ? workLine({ ...row.expiredSource, last_resume: undefined }) : '')
            : resume ? (row.resumeReason?.code === 'technical_pause' && row.resumeReason.text !== 'After a technical problem'
                ? row.resumeReason.text || '' : reasonText(row.resumeReason))
                : budget ? [tx(month ? MONTH_REASON : TOTAL_BUDGET_REASON), totalBudgetNow(row.heldWake.accounting).words].filter(Boolean).join(' ')
                    : fallback;
        const head = needs && attempt && !/[.!?…]$/.test(needs) ? `${needs}.` : needs;
        const room = !expired && allowanceHold(row.heldWake?.wake) ? wakeResumeRoomWords(row.heldWake.wake, { month }) : '';
        const end = words => words && (/[.!?…]$/.test(words) ? words : `${words}.`);
        return [head, end(room), end(attempt)].filter(Boolean).join(' ');
    }
    function paintReason(record) {
        // A retired row asks nothing: the need it named left with the work, and absence from a complete list
        // alone does not say how the work ended.
        const text = record.retired ? '' : reasonOf(record);
        if (record.reason.textContent !== text) record.reason.textContent = text;
        record.reason.hidden = !text;
    }

    function paint(record) {
        const row = record.row;
        // A complete attention list that no longer names the task retires its row: it stops asking for action
        // (its need, its controls, its phase and its waits) while it stays in the feed until a rest removes it.
        const retired = record.retired === true;
        if (record.reference && record.referenceProject !== row.project_id) {
            record.reference.remove();
            record.reference = null;
        }
        const close = closeExpiredOffer(row.close_expired, record.groupId);
        // The status (deadline passed) and the offer (Close) are separate facts; either way nothing waits on the owner.
        const expired = Boolean(close) || row.deadline_expired === true || row.attention_reason === 'deadline_expired';
        record.expired = expired;
        // A distinct request on the same task (a sign-in or model access it waits for) still needs the owner.
        // A retired row is no owner's move: the complete list dropped its work, so nothing here waits on the owner.
        record.ownerMove = !retired && (!expired || record.systemWaits.size > 0
            || (row.attention_reason === 'model_access' && !Object.keys(row.model_waits || {}).length));
        if (record.close && (retired || record.close.offer !== close)) { record.close.remove(); record.close = null; }
        if (!retired && close && !record.close) {
            record.title.id ||= `owner-action-name-${nameSeq += 1}`;
            record.close = createTaskCloseButton(record.groupId, { onSettled: refresh, nameId: record.title.id,
                tokenNow: () => connected && record.available && closeExpiredOffer(record.row.close_expired, record.groupId) === close ? close : '',
            });
            record.close.offer = close;
            record.controls.append(record.close);
        }
        if (record.close) record.close.disabled = !connected || !record.available;
        paintTitle(record);
        paintReason(record);
        if (row.project_id) {
            const project = { id: row.project_id, name: row.project_name };
            if (record.reference) nameProjectReference(record.reference, project);
            else {
                record.reference = projectReference(project, { taskId: record.groupId, beside: record.title });
                record.referenceProject = row.project_id;
                record.controls.prepend(record.reference);
            }
        }
        // A row no census vouches for now (kept from an earlier read, or the socket is down) has no confirmed
        // place: its Project reference leads to no room until a census names it again.
        if (record.reference) record.reference.disabled = !record.available;
        syncParkedPhase(record, connected ? row.phase : 'unknown', row);
        // A retired row claims no phase: the list's silence does not say how the work ended.
        record.phaseEl.hidden = retired;
        if ((expired || retired) && record.resume) { record.resume.remove(); record.resume = null; }
        if (!retired && canResume(record) && !record.resume && !expired) {
            record.resume = createTaskResumeButton(record.groupId, { canResume: () => canResume(record), onSettled: refresh });
            record.controls.append(record.resume);
        }
        if (record.resume) {
            record.resume.hidden = row.can_resume !== true || row.pause_cause === 'owner';
            // A repaint reads the task's one pending fact with the census's authority, never the census alone: a read
            // taken before a press still names the task resumable until the read that follows the press says otherwise.
            record.resume.disabled = !resumeEligible(record.groupId, () => canResume(record));
        }
        // A Stop an earlier read granted leaves with that grant once the deadline has passed; it never lingers disabled.
        // A retired row withdraws its Stop with the rest of its ask.
        if (retired && record.stop) { record.stop.remove(); record.stop = null; }
        else if (!hasStop(row) && record.stop && (expired || record.stopWasExact)) { record.stop.remove(); record.stop = null; }
        if (!retired && hasStop(row) && !record.stop) {
            record.stop = stopControl(record.groupId, { row: () => record.row,
                allowed: () => connected && record.available && hasStop(record.row),
                stopOnly: () => record.row.cancelable !== true && record.row.mirrorStop === true,
                // Resume rides the menu where the server allows it and no Resume button of its own stands beside it
                // (an interrupted owner Resume of a member), and nothing of the task is pending — a request of its
                // own, or the read that reconciles a Resume it just answered.
                resume: () => record.row.can_resume === true && !record.expired && !canResume(record) && !resumePending(record.groupId) });
            record.controls.append(record.stop);
        }
        if (record.stop) {
            record.stopWasExact = row.cancelable !== true && row.mirrorStop === true;
            record.stop.disabled = !connected || !record.available || !hasStop(row);
        }
        if (!waits.observe(record.groupId, row)) waits.refresh(record.groupId);
        const waitHost = record.root.querySelector('.model-waits');
        if (waitHost) {
            // A retired row withdraws its waits' ask with the rest (a retry still pending says no more of it);
            // a merely withheld row keeps its editor, inert.
            waitHost.hidden = retired;
            setWaitInert(waitHost, retired || !connected || !record.available || !record.waitReady);
        }
    }

    // ---- the pill: what waits, oldest first
    // What this tab already saw settle (an answer, a close, a removal from pending) leaves the
    // count at once; the next census only confirms it.
    function stillWaits(row) {
        const seen = owner().observedQuestion?.(row.task_id, row.quiz_id);
        if (!seen) return true;
        // An answer seen here whose delivery a restart left unknown still waits on the owner.
        if (waitsAnswer(row)) return !SETTLED.includes(seen.state)
            || (Boolean(row.project_id) && unknownDeliveryRemovable({ ...row, quiz_state: seen.state, question_delivery: seen.question_delivery }));
        // Only a receipt for this same delivery settles it: the question's publication receipt
        // says nothing about the answer that came later.
        const known = seen.question_delivery;
        return !(known?.kind === row.question_delivery?.kind && (known.dismissed === true || known.state === 'delivered'));
    }
    // A work's action is one identity wherever its door stands (its System message or its own card): its row in the
    // list survives the move.
    const identity = t => (t.kind === 'question' ? `q:${t.row.task_id}:${t.row.quiz_id}` : t.kind === 'panic' ? 'p:' : `a:${t.id}`);
    // The connected keyed view of this wait. A portal may still carry the native card's row after conversion.
    function cardWait(id, waitId) {
        const node = cardWaits()?.shownAt(id, waitId);
        for (let el = node; el; el = el.parentElement) {
            if (el === messagesDiv) return el.isConnected ? node : null;
            if (el !== node && el.hidden) break;
        }
        return null;
    }

    function reviewEditor(id, waitId, node) {
        if (!reviewEditors.has(node)) reviewEditors.set(node, { id, waitId });
        return reviewEditors.get(node);
    }

    // Only an exact, mounted editor is a candidate. A live review can publish a new wait
    // after its author leaves the census; the row supplies the address, not permission to act.
    function reconfirmReviews(data, actions) {
        if (!reviewEditors.size) return;
        const cards = cardWaits();
        const named = new Map(actions.map(row => [String(row.task_id || row.activity_id), row]));
        const panicIds = new Set((Array.isArray(data?.panic_recovery) ? data.panic_recovery : []).map(row => row.task_id));
        const ready = connected && online() && data?.supervisor_ready === true && data.main_attention_complete === true;
        for (const [node, entry] of reviewEditors) {
            const { id, waitId } = entry;
            const row = cards.reviewAt(id, waitId);
            const portal = waitPortal(node), project = portal?.dataset.projectId || '';
            if (!row || cards.shownAt(id, waitId) !== node) {
                reviewEditors.delete(node);
                continue;
            }
            if (named.get(id)?.model_waits?.[waitId]) {
                entry.probe = null; // ordinary placement owns the view (even a mismatching/withdrawn offer)
                continue;
            }
            const binding = data?.task_bindings?.[id];
            const chat = project ? (binding?.chat_id || entry.chat) : 1;
            const engaged = !portal || cards.engagedAt(id, waitId);
            const stop = memberState(data, id);
            const allowed = ready && cardWait(id, waitId) === node && !panicIds.has(id)
                && !stop?.because?.some(reason => reason.code === 'stop_requested') && !(stop?.queue_attempt > row.task_attempt)
                && (!binding?.project_id || binding.project_id === project)
                && engaged && (!portal || chat > 1);
            // A portal can see acceptance at the same revision, but application is reported in the Project.
            // A new claim gets a fresh bounded read, not one on every subsequent census.
            const pending = portal ? row.pending_action?.request_id : undefined;
            const seen = entry.probe;
            if (!allowed || !seen || seen.revision !== row.revision || seen.project !== project
                    || seen.chat !== chat || seen.pending !== pending) {
                entry.probe = null;
                setWaitInert(node, true);
            }
            if (!engaged && row.requires_owner_action === false) node.hidden = true;
            if (!allowed) continue;
            const previous = entry.probe;
            if (previous && !previous.retry) {
                if (previous.confirmed) { node.hidden = false; setWaitInert(node, false); }
                continue;
            }
            const probe = entry.probe = { revision: row.revision, project, chat, pending, confirmed: false };
            const signal = reviewReads.signal;
            const current = () => !signal.aborted && connected && online() && entry.probe === probe
                && cardWait(id, waitId) === node && (waitPortal(node)?.dataset.projectId || '') === project
                && cards.matchesAt(id, row);
            const read = async () => {
                try {
                    const url = `/api/tasks/${encodeURIComponent(id)}?review_wait=${encodeURIComponent(waitId)}`;
                    const answer = await withinRequestLifetime(transport => fetchJson(url,
                        { cache: 'no-store', signal: transport }, { requireBody: true }), { signal });
                    const proof = answer?.review_wait;
                    return current() && proof?.task_id === id && proof.project_id === project && proof.chat_id === chat
                        && proof.wait?.requires_owner_action === row.requires_owner_action && proof.wait?.wait_id === waitId
                        && cards.matchesAt(id, proof.wait) ? proof.wait : null;
                } catch { return null; }
            };
            const refreshProof = async () => {
                const exact = await read();
                if (!current()) return false;
                mutate(() => {
                    // A read can fail once without the wait changing. Try again on the next complete census,
                    // but do not keep probing a retained row whose controller never vouches for it.
                    probe.retry = !exact && (!previous || probe.confirmed);
                    probe.confirmed = Boolean(exact);
                    if (exact) { entry.chat = chat; cards.mergeAttentionAt(id, exact); node.hidden = false; }
                    setWaitInert(node, !exact);
                    return true;
                });
                return probe.confirmed;
            };
            cards.guardReviewAt(id, waitId, refreshProof);
            void refreshProof();
        }
    }

    // Placement is independent of the census that vouches for actions. Reconcile the same row on a census or on its
    // own card mounting; never rescan the feed or repeat the read when progress gives the card after the census.
    function placeAction(record, repaint = false) {
        const row = record.row, id = record.groupId;
        const given = Object.values(row.model_waits || {});
        const system = new Set(), onCard = new Map(), suppressed = new Set();
        const cards = cardWaits();
        const cardInert = (waitId, node) => {
            const portal = waitPortal(node);
            return !connected || !record.available || !record.waitReady || (portal && portal.dataset.projectId !== row.project_id)
                || !cards.matchesAt(id, row.model_waits[waitId]);
        };
        for (const wait of given) {
            if (cards?.withdrawsAttention?.(id, wait)) continue;
            const node = cardWait(id, wait.wait_id);
            const portal = waitPortal(node);
            // A portal uses the System door unless this same card moved with its native editor in use.
            const ownCard = node && (!portal || (portal.dataset.taskId === id && cards?.engagedAt?.(id, wait.wait_id)));
            // Keep the exact controller and its mounted editor, including a remote confirmation or retry receipt.
            const keep = record.systemWaits.has(wait.wait_id)
                && (record.bubble === document.activeElement || waits.engagedAt(id, wait.wait_id));
            if (ownCard && !keep) onCard.set(wait.wait_id, node);
            else {
                system.add(wait.wait_id);
                if (node) suppressed.add(node);
            }
        }
        const changed = system.size !== record.systemWaits.size || [...system].some(id => !record.systemWaits.has(id))
            || onCard.size !== record.onCard.size || [...onCard].some(([key, node]) => record.onCard.get(key) !== node
                || Boolean(node.inert) !== cardInert(key, node))
            || suppressed.size !== record.suppressed.size || [...suppressed].some(node => !record.suppressed.has(node));
        if (!repaint && !changed) return false;
        return mutate(() => {
            for (const node of record.suppressed) if (!suppressed.has(node)) releaseCardWait(node);
            for (const [key, node] of record.onCard) if (onCard.get(key) !== node) releaseCardWait(node);
            for (const node of suppressed) if (!record.suppressed.has(node)) { node.hidden = true; setWaitInert(node, true); }
            for (const [key, node] of onCard) {
                if (waitPortal(node)) node.hidden = false;
                const inert = cardInert(key, node);
                if (!inert) {
                    cards.mergeAttentionAt?.(id, row.model_waits[key]);
                    if (cards.reviewAt?.(id, key)) {
                        cards.guardReviewAt(id, key, null);
                        Object.assign(reviewEditor(id, key, node), { chat: row.chat_id, probe: null });
                    }
                }
                setWaitInert(node, inert);
            }
            Object.assign(record, { systemWaits: system, onCard, suppressed });
            if (given.length && !system.size && row.attention_reason === 'model_access'
                    && row.can_resume !== true && !row.close_expired && row.deadline_expired !== true) {
                waits.refresh(id); // drop only the shadow's no-longer-presented editors, not its revision ledger
                record.bubble.remove();
            } else {
                if (!record.bubble.isConnected) insertMessageNode(record.bubble);
                paint(record);
            }
            return true;
        });
    }

    function cardNode(record) {
        for (const [id, node] of record?.onCard || []) if (cardWait(record.groupId, id) === node) return node;
        return null;
    }
    // Question rows carry ISO times, feed nodes epoch milliseconds: both order as milliseconds.
    function targets() {
        const list = questions.filter(stillWaits).map(row => ({ kind: 'question', row, at: Date.parse(row.ts || '') || 0 }));
        // A card that only offers Close (its deadline passed) needs nothing from the owner: it is never counted as waiting.
        for (const [id, record] of records) {
            if (record.leaving) continue;
            const message = record.bubble.isConnected && record.ownerMove;
            const node = cardNode(record);
            if (message && (!node || !onScreen(record.bubble))) {
                list.push({ kind: 'action', id, row: record.row, at: Number(record.bubble.dataset.ts) || 0 });
                continue;
            }
            let stamped = node;  // the card's own time in the feed
            while (stamped && !stamped.dataset?.ts) stamped = stamped.parentElement;
            if (node) list.push({ kind: 'card', id, row: {}, at: Number(stamped?.dataset.ts) || 0 });
        }
        const stopped = panic.target();  // the Panic choice is one action, however many works it names
        if (stopped) list.push({ kind: 'panic', id: '', row: {}, ...stopped });
        return list.sort((a, b) => a.at - b.at || identity(a).localeCompare(identity(b)));
    }
    function nodeOf(target) {
        if (target.kind === 'panic') return panic.node();
        if (target.kind === 'action') return records.get(target.id)?.bubble || null;
        if (target.kind === 'card') return cardNode(records.get(target.id));
        const card = messagesDiv.querySelector(`.chat-quiz-card[data-task-id="${CSS.escape(String(target.row.task_id))}"][data-quiz-id="${CSS.escape(String(target.row.quiz_id))}"]`);
        return card?.closest('.chat-bubble') || card || null;
    }
    // The reading area between the floating header (with its frosted edge) and the composer.
    function view() {
        return readBand(messagesDiv, page.querySelector('.chat-page-header'), toolbar);
    }
    function onScreen(node) {
        if (!node?.isConnected) return false;
        const rect = node.getBoundingClientRect(), area = view();
        return rect.bottom > area.top + 24 && rect.top < area.bottom - 24;
    }
    // A hidden Team member has no box. Point at its nearest laid-out ancestor until a press surfaces the row.
    function placeOf(target) {
        for (let node = nodeOf(target); node && node !== messagesDiv; node = node.parentElement) {
            const rect = node.getBoundingClientRect();
            if (rect.bottom > rect.top) return rect.top;
        }
        // An unmounted target will stand at its own time (the feed orders by `data-ts`).
        const later = [...messagesDiv.children].find(el => Number(el.dataset.ts) > target.at);
        return later ? later.getBoundingClientRect().top
            : messagesDiv.getBoundingClientRect().top + messagesDiv.scrollHeight - messagesDiv.scrollTop;
    }
    let pillCounts = null;
    function paintPillWords() {
        if (!pillCounts) return;
        const { total, asked } = pillCounts, acts = total - asked;
        const word = acts === 0 ? tx(asked === 1 ? 'question' : 'questions')
            : asked === 0 ? tx(acts === 1 ? 'action' : 'actions') : tx('waiting');
        const language = currentLanguage();
        let count = String(total);
        // The server can accept tags that this engine's Intl does not, e.g. zh-cmn-Hans.
        try { if (language && Intl.NumberFormat.supportedLocalesOf(language).length) count = total.toLocaleString(language); }
        catch { /* keep the unlocalized count without changing the chosen language */ }
        pill.querySelector('.chat-question-nav-count').textContent = count;
        pill.querySelector('.chat-question-nav-word').textContent = ` ${word}`;
        const label = total > 1 ? fmt('{n} waiting for you: show the list', { n: total })
            : acts === 0 ? fmt('{n} unanswered: show the next question', { n: asked })
                : fmt('{n} waiting for you: show the next one', { n: total });
        // The fixed template owns the lookup; the filled title and ARIA are opaque to the chrome overlay.
        patchChromeAttribute(pill, 'aria-label', null, label);
        patchChromeAttribute(pill, 'title', null, label);
    }

    function update() {
        const list = targets();
        const target = list.find(t => !onScreen(nodeOf(t)));  // the oldest one off screen
        pill.hidden = !target;
        pillCounts = target ? { total: list.length, asked: list.filter(t => t.kind === 'question' && waitsAnswer(t.row)).length } : null;
        if (!target) { sheet?.close(); return; }
        paintPillWords();
        pill.querySelector('.chat-question-nav-arrow')?.classList.toggle('down', placeOf(target) >= view().bottom);
        if (sheet) paintList(list);
        if (sheet || list.length > 1) {
            pill.setAttribute('aria-haspopup', 'dialog');
            pill.setAttribute('aria-expanded', String(Boolean(sheet)));
        } else for (const name of ['aria-haspopup', 'aria-expanded']) pill.removeAttribute(name);
    }

    // ---- the list a press opens where several wait: a row for each one the pill counts, under the day it came. A row
    // leads to its card, as the pill does to a single one; it answers and starts nothing.
    let sheet = null, listed = '';
    // To the composer's row the list is one of its capsules (composer_owner_controls.js): one of them is open at a time.
    const control = { el: pill, peers: [], isOpen: () => Boolean(sheet), snapClosed: () => sheet?.close() };
    const rows = document.createElement('div');
    rows.className = 'ui-popup-body scroll-fade-y';
    rows.setAttribute('data-i18n-skip', '');  // people's words, and the page's own said again with the pill's
    // A row names its target in its card's words: a question by its first line, which is its asker's title; an action by
    // its work and what that needs, said here even where the card leaves it to its Resume. A host that does not send a
    // question's text leaves the time it was asked.
    function rowWords({ kind, id, row, needs }) {
        if (kind === 'panic') return [tx('Stopped by Panic'), needs];
        if (kind !== 'question') {
            const record = records.get(id);
            return [titleOf(record), reasonOf(record) || (record.row.can_resume === true ? tx(REASONS.resume) : '')];
        }
        const title = questionWords(String(row.question || '').trim().split('\n', 1)[0].replace(/^#+\s/, ''), TITLE_CHARS);
        return [title || [questionChipWords(), formatMsgTime(row.ts)?.short].filter(Boolean).join(' · '),
            waitsAnswer(row) ? '' : questionPresentation(row).status];
    }
    function makeRow({ day, key }) {
        const node = document.createElement(day ? 'p' : 'button');
        node.className = day ? 'chat-model-section' : 'waiting-row';
        if (day) return node;
        node.type = 'button';
        node.append(...['waiting-title', 'waiting-need'].map(name => Object.assign(document.createElement('span'), { className: name })));
        node.addEventListener('click', () => {
            const target = targets().find(t => identity(t) === key);
            sheet?.close({ focus: true });
            return target && go(target);
        });
        return node;
    }
    function writeRow(node, { day, words }) {
        if (day) return writeText(node, day);
        const [title, need] = node.children;
        need.hidden = !words[1];
        return [writeText(title, words[0]), writeText(need, words[1])].some(Boolean);
    }
    function paintList(list) {
        const items = [];
        let day = '';
        for (const target of list) {
            const came = dayHeading(target.at);
            if (came !== day) items.push({ key: came, day: day = came });
            items.push({ key: identity(target), words: rowWords(target) });
        }
        const said = JSON.stringify(items);
        if (said === listed) return;  // the same rows are neither written nor placed again, so the reader's scroll stays
        listed = said;
        const held = rows.contains(document.activeElement);
        patchRows(rows, items, { key: item => item.key, make: makeRow, write: writeRow });
        if (held && !rows.contains(document.activeElement)) rows.querySelector('button')?.focus({ preventScroll: true });  // its row left
        sheet?.reposition();  // it stands on the pill: a row that came or left moves its top, never its foot
    }
    // The rows are a menu's: the arrows move among them, Home and End to its ends.
    function onListKey(event) {
        const all = [...rows.querySelectorAll('button')], at = all.indexOf(document.activeElement);
        const to = { ArrowDown: at + 1, ArrowUp: Math.max(at, 0) - 1, Home: 0, End: -1 }[event.key];
        if (to === undefined) return;
        event.preventDefault();
        all.at(to % all.length)?.focus();
    }
    function openList() {
        void revealQuestion('', '');  // the reader chooses again: a question still being read no longer lands over the list
        let fade = null;
        sheet = openSheet({ anchor: pill, label: 'What waits for you', name: 'waiting-sheet', parts: [rows], returnFocus: pill,
            paint: () => paintList(targets()), start: () => rows.querySelector('button'),
            stack: () => isStackLayout(), coarse: () => isCoarsePointer(),
            // No scroll of the page moves the pill, so none places the list again.
            place: (el, anchor) => bindPopoverPosition(el, { anchor, align: 'end', onAnchorScroll: () => {} }),
            onClose: () => { fade?.(); sheet = null; update(); } });
        fade = bindScrollFade(rows);
        sheet.el.addEventListener('keydown', onListKey);
        update();
    }

    // The card's head lands just under the chat header; the question text takes focus (never the
    // answer field), so going to a question summons no phone keyboard. An action's landing focuses its
    // explicit Resume where one stands (owner 18.11, A: the pill leads to the System row's own door);
    // focusing never sends the operation.
    function land(node, door = null) {
        const position = reading();
        if (position) { position.claim(); position.stick = false; }
        messagesDiv.scrollTop += node.getBoundingClientRect().top - view().top - 12;
        position?.scroll();  // the app's own move: its place is where it put the feed, read at once
        // An unconfirmed wait stays inert. Keep its place and focus its named section beside the controls.
        const section = node.inert && node.closest('.model-waits');
        if (section) section.tabIndex = -1;
        (door || section || node.querySelector('.chat-quiz-question') || node).focus?.({ preventScroll: true });
    }
    // The action target's own Resume button while a press of it would act and can be made now: the owner's
    // current authority (`resumeEligible`) AND a shown, enabled button (a press keeps its own disabled until its
    // census read settles, and a browser focuses no disabled button); otherwise the message takes the landing.
    function resumeDoor(target) {
        // The Panic choice's next step is choosing: its landing focuses the first box that can be chosen.
        if (target.kind === 'panic') return panic.door();
        const record = target.kind === 'action' ? records.get(target.id) : null;
        const door = record?.resume;
        return door && !door.hidden && !door.disabled && resumeEligible(record.groupId, () => canResume(record)) ? door : null;
    }
    async function go(target) {
        let node = nodeOf(target);
        if (node && target.kind === 'card') node = surface(node);  // its map may hide a member until selected, or the root's own words while one is read
        if (!node && target.kind === 'question') {
            // Outside the loaded history: a Project question's copy mounts at its own date; Main's
            // own question opens through its canonical read.
            if (target.row.project_id) {
                owner().appendQuestionPointer?.(target.row, fresh.has(rowKey(target.row)) ? censusEvidence : { stale: true });
                node = nodeOf(target);
            }
            else {
                // revealQuestion owns the cancellable landing. The card can have appeared meanwhile,
                // which does not give this pill a second claim after the reader cancelled it.
                await revealQuestion(target.row.task_id, target.row.quiz_id, { focus: 'question', atHead: true });
            }
        }
        if (node) land(node, resumeDoor(target));
        if (node && target.kind === 'question') owner().addressQuestion?.(target.row.task_id, target.row.quiz_id);
        requestAnimationFrame(update);
    }
    pill.addEventListener('click', () => {
        if (sheet) { sheet.close({ focus: true }); return undefined; }
        control.peers.forEach(peer => peer.snapClosed());
        const list = targets();
        if (list.length > 1) return openList();
        return list.length ? go(list[0]) : undefined;
    });
    let queued = false;
    messagesDiv.addEventListener('scroll', () => {
        if (queued) return;
        queued = true;
        requestAnimationFrame(() => { queued = false; update(); });
    }, { passive: true });

    const resay = () => mutate(() => withPassiveLookups(() => {
        for (const record of records.values()) if (record.bubble.isConnected) {
            paintTitle(record);
            paintReason(record);
            record.sender.textContent = systemSender();
            const { phase, text, className, secondary } = desiredLiveCardPhase(record);
            setLiveCardPhase(record, phase, text, className, secondary);
            if (record.stop) record.stop.textContent = tx(TASK_CONTROL_TRIGGER_LABEL);
            if (record.resume) record.resume.textContent = taskResumeLabel();
            if (record.close) record.close.textContent = taskCloseLabel();
        }
        panic.resayLabels();
        paintPillWords();
        if (sheet) paintList(targets());
        return true;
    }));
    const languageWindow = globalThis.window;
    languageWindow?.addEventListener('ouro:language-changed', resay);

    return {
        control,
        // A binding can appear before a current census reaches its portal. Do not give that gap a live editor.
        holdPortal(card) {
            const record = records.get(card.groupId);
            const cards = cardWaits();
            for (const { row, node } of cards?.mountedWaits?.(card.groupId) || []) {
                const waitId = row.wait_id;
                if (row.requires_owner_action !== true && !cards.reviewAt(card.groupId, waitId)) continue;
                if (record?.row.project_id === card.root.dataset.projectId && record?.onCard.get(waitId) === node) continue;
                const hide = !cards.engagedAt(card.groupId, waitId);
                setWaitInert(node, true);
                node.hidden = hide;
            }
            if (!card.portalActivity) mutate(() => placeQuietWaits(card.groupId));
        },
        refresh(id) {
            if (id) {
                // Paint reports just this task's rows, even if it no longer has a System action.
                // Only ordinary placement can hand an editor to a converted portal.
                const cards = cardWaits();
                for (const { row, node } of cards?.mountedWaits?.(id) || []) {
                    if (!waitPortal(node) && cards.reviewAt(id, row.wait_id)) reviewEditor(id, row.wait_id, node);
                }
                const record = records.get(id);
                if (!record || record.leaving) return;
                const keys = Object.keys(record.row.model_waits || {});
                if (!keys.length) return;
                placeAction(record);
                // History's first pass builds the wait while its card is detached. Pass two inserts the card in the
                // same write; check that one row after the write, before the browser draws it.
                if (keys.some(key => {
                    const node = cardWaits()?.shownAt(id, key);
                    return node && !node.isConnected;
                })) queueMicrotask(() => {
                    if (records.get(id) === record && !record.leaving && placeAction(record)) update();
                });
            }
            update();
        },
        // One state snapshot feeds both halves: the decision owner's canonical questions first, then
        // task controls. `null` is a failed read: nothing current is known, so both become incomplete.
        snapshot(data, requestedAt = Infinity, dispatchOrder) {
            // HTTP can answer while the socket is down, but frames sent after that body are lost until
            // the reopen, so it restores nothing: only a census the reopen sequences (app.js retires
            // reads begun before it) brings back questions and controls; the disconnect kept the rest.
            if (!connected) return;
            portalEvidence = new WeakSet(data?.supervisor_ready === true && data.active_chat_activities_complete === true
                && Array.isArray(data.active_chat_activities) ? data.active_chat_activities.filter(row => row && typeof row === 'object') : []);
            // An install can carry gaps for good (an old question whose room no import proved), so
            // incompleteness counts only for what the gaps name, never the whole list.
            const vouched = vouchedBy(data);
            owner().syncCurrentQuestions?.(data ? data.current_questions : [], vouched, requestedAt, dispatchOrder);
            const rows = (Array.isArray(data?.current_questions) ? data.current_questions : []).filter(waitsOwner);
            // A partial read keeps what it cannot see: never a count that silently drops to zero.
            censusEvidence = { canonical: true, requestedAt, dispatchOrder };
            fresh = new Set(rows.map(rowKey));
            questions = [...rows, ...questions.filter(row => !fresh.has(rowKey(row)) && !vouched(row.task_id, row.quiz_id))];
            const actions = Array.isArray(data?.main_attention) ? data.main_attention : [];
            const actionsComplete = data?.main_attention_complete === true;
            // The same census names every Panic-held work in both projections (state.py `_panic_recovery`; main_decisions
            // offers its Resume): its card here would be a second card beside the choice's one message and a second pill
            // count of one decision. Only a card that offers just that Resume, of a row the message can act on (its task
            // and the stop it names), is covered (`panicCards`; the row carries its Stop…). A card for anything else (a
            // spending limit, a restart, model access) stays its own; a list that cannot name a work (absent,
            // unreadable, or a row without its hold) leaves its card as the owner's only door here.
            const panicCovered = panicCards(data);
            const wake = heldWakeRoom(data);
            const expiredIds = indexDeadlineExpired(data);
            mutate(() => {
                const current = new Set();
                for (const action of actions) {
                    const id = String(action.task_id || action.activity_id || '');
                    if (!id || panicCovered.has(id)) continue;
                    current.add(id);
                    // The same body's work projection says the task's latest refused Resume (`last_resume`).
                    const member = memberState(data, id);
                    const work = workOfEpisode(data, id);
                    const source = member || work;
                    const late = expiredIds.has(id);
                    const row = { ...action, deadline_expired: action.deadline_expired === true || late,
                        mirrorStop: mirrorStop(data, action, work, id),
                        expiredSource: late ? source : null,
                        last_resume: member?.last_resume || work?.last_resume || action.last_resume,
                        resumeReason: !action.project_id ? member?.because?.[0] : null,
                        heldWake: wake?.taskId === id ? wake : null };
                    const record = recordFor(row);
                    record.leaving?.();
                    record.leaving = null;
                    record.retired = false;  // named again: the row asks once more
                    record.row = row;
                    record.available = true;
                    record.waitReady = online() && data?.supervisor_ready !== false;
                    placeAction(record, true);
                }
                for (const [id, record] of records) if (!current.has(id)) {
                    // The choice's message names this work: its card leaves on this read alone, whatever this read
                    // says of the rest of the attention list.
                    if (panicCovered.has(id)) { removeAction(id, record); continue; }
                    record.available = false;
                    withholdCardWaits(record);
                    // A complete list that no longer names the work says it no longer waits: the row retires and
                    // stops asking. An incomplete list or a lost connection proves nothing, so it keeps the ask.
                    if (actionsComplete) record.retired = true;
                    if (record.bubble.isConnected) paint(record);
                    if (actionsComplete) retireAction(id, record);
                }
                placeQuietWaits();
                reconfirmReviews(data, actions);
                return true;
            });
            panic.snapshot(data, requestedAt);
            update();
        },
        setConnected(value) {
            connected = value;
            if (!value) {
                fresh = new Set();  // what the closed socket last confirmed waits for the next census
                portalEvidence = new WeakSet();
                reviewReads.abort();
                reviewReads = new AbortController();
                for (const record of records.values()) {
                    record.available = false;
                    withholdCardWaits(record);
                }
            }
            mutate(() => {
                if (!value) { placeQuietWaits(); reconfirmReviews(null, []); }
                for (const record of records.values()) if (record.bubble.isConnected) paint(record);
                return true;
            });
            panic.setConnected(value);
            owner().setConnected?.(value);  // the question owner withdraws its forms and voids its reads in flight
        },
        // Main's Panic notice keeps the room seam's rules (chat.js passes it to the history controls).
        notice: panic.notice,
        destroy() {
            sheet?.close();
            reviewReads.abort();
            reviewEditors.clear();
            languageWindow?.removeEventListener('ouro:language-changed', resay);
            panic.destroy();
            waits.destroy();
            for (const [id, record] of records) { record.leaving?.(); removeAction(id, record); }
            pill.remove();
        },
    };
}
