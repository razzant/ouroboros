import { isTerminalTaskDetail, taskPresentation, taskTerminalSummary, toldNobody } from './log_events.js';
import { cardExecutorChip } from './executor_card_facts.js';
import { fmt, tr, tx, withPassiveLookups } from './i18n.js';
import { waitFacts } from './question_presentation.js';
import { strokeIcon } from './page_icons.js';
import { createStatusMark, markView, paintStatusMark } from './status_mark.js';

// The live card's own words. Its root is one the overlay never enters (a transcript), so every
// label is read through the translation seam here, at the producer.
export const liveCardLabel = {
    turnIntoProject: () => tr('task.card.turn_into_project', 'Turn into project'),
    creatingProject: () => tr('task.card.creating_project', 'Creating project…'),
};
export function liveCardCountBits(notes, children) {
    const bits = [];
    if (notes >= 2) bits.push(fmt('{n} notes', { n: notes }));
    if (children) bits.push(fmt(children === 1 ? '{n} child' : '{n} children', { n: children }));
    return bits;
}

// The count beside Details says those bits for the card's own notes and its direct child cards (a nested card
// counts its own), written only on change.
export const isSubagentCard = card => card.classList?.contains('chat-live-card') && card.classList.contains('subagent');
function directSubagentCount(record) {
    let count = 0;
    // A progress frame can arrive per saved line: the card's subtree grows, its immediate team need not.
    for (const card of record?.subagentsEl?.children || []) if (isSubagentCard(card)) count++;
    return count;
}

export function updateLiveCardCount(record) {
    if (!record?.countEl) return;
    const children = directSubagentCount(record);
    // Children keep the card's opened facts and notes short (style.css), so they stay in reach below them. A card its
    // reader holds (held) takes that height when the hold ends (afterHold): a first child never moves a held command.
    const flagged = 'children' in record.root.dataset;
    if (Boolean(children) !== flagged && !held(record)) {
        if (children) record.root.dataset.children = '1'; else delete record.root.dataset.children;
    }
    const bits = liveCardCountBits(record.items.length, children);
    const hidden = bits.length === 0;
    const text = bits.join(' · ');
    if (record.countEl.hidden !== hidden) record.countEl.hidden = hidden;
    if (record.countEl.textContent !== text) record.countEl.textContent = text;
    // Beside a subagent map its number of notes stands after Details (`Details 36`, style.css), the words above its name.
    const notes = record.items.length >= 2 ? String(record.items.length) : '';
    let shown = record.toggleEl?.nextElementSibling;
    if (!shown?.classList.contains('chat-live-notes')) {
        if (!notes || !record.toggleEl) return;
        shown = document.createElement('span');
        shown.className = 'chat-live-notes';
        shown.setAttribute('aria-hidden', 'true');
        record.toggleEl.after(shown);
    }
    if (shown.textContent !== notes) shown.textContent = notes;
}
const translateChip = tr;
const CHIP = {
    finalizing: (tr = translateChip) => tr('task.chip.finalizing', 'Finalizing…'),
    cancelling: (tr = translateChip) => tr('task.chip.cancelling', 'Cancelling…'),
    paused: (tr = translateChip) => tr('task.chip.paused', 'Paused'),
    pausing: (tr = translateChip) => tr('task.chip.pausing', 'Pausing…'),
    waiting: (tr = translateChip) => tr('task.chip.waiting', 'Waiting'),
    unconfirmed: (tr = translateChip) => tr('task.chip.activity_unconfirmed', 'Activity unconfirmed'),
    waitingAccess: () => tr('task.chip.waiting_for_access', 'Waiting for access'),
    working: (tr = translateChip) => tr('task.chip.working', 'Working'),
    preparing: (tr = translateChip) => tr('task.chip.preparing', 'Preparing'),
    sending: (tr = translateChip) => tr('task.chip.sending', 'Sending'),
    rejoining: (tr = translateChip) => tr('task.chip.rejoining', 'Rejoining'),
    thinking: (tr = translateChip) => tr('task.chip.thinking', 'Thinking'),
    queued: (tr = translateChip) => tr('task.chip.queued', 'Queued'),
    ownerWait: (tr = translateChip) => tr('task.chip.waiting_for_answer', 'Waiting for your answer'),
    ownerHurry: () => tr('task.chip.owner_hurry_applied', 'Owner hurry applied'),
    background: () => tr('task.fact.in_background', 'in background'),
};

/** One chip word by its name; the room bar can carry its source and ownership. */
export const chipWord = (name, say) => CHIP[name]?.(say) || '';

// A census pause says its word alone: who or what holds the work is its reason, said beside the word on the work's
// line (work_status.workLine); the census's `owner` cause cannot even tell the owner's Pause from Ouroboros's. A cold
// sleep continues by itself when it is woken: it waits, it is not paused.
export function pausePhaseLabel(phase, cause = '') {
    return phase === 'budget_pausing' ? CHIP.pausing() : cause === 'sleep' ? CHIP.waiting() : CHIP.paused();
}

// Reviewers a settled Pause lets finish run on separately and visibly: said beside its word, in the work line's own
// words. The census names tasks and model sends alike, so it names no count.
const reviewsFinishing = () => tr('work.because.review_work_finishing', 'Review work finishing');

// What a census pause cause says on the card's line, in the work's own sentences (gateway/work_status.py REASON_TEXT).
// The census's `owner` cause cannot tell the owner's Pause from Ouroboros's, so it says nothing there.
const CAUSE_SENTENCES = {
    budget: () => tr('work.because.spending_limit', 'Spending limit reached'),
    restart: () => tr('work.because.after_restart', 'Held after a restart'),
    authority: () => tr('work.because.technical_pause', 'After a technical problem'),
    sleep: () => tr('work.because.sleeping', 'Sleeping until it is woken'),
};

export function activityWaitPhase(activity = {}) {
    const question = activity.owner_wait ?? activity.required_question;
    if (question?.owner_wait_state === 'resumed' || question?.wait_ended_at
        || ['answered', 'expired_terminal', 'superseded', 'closed'].includes(question?.quiz_state || question?.state)) return '';
    if (waitFacts(question || {}).waiting) return 'owner_wait';
    if (activity.required_question_unavailable || question) return 'unknown';
    return '';
}

// What each census phase does, as a status mark (docs/DESIGN.md "Status marks"): the census's own vocabulary
// (gateway/state.py `active_chat_activities`), which the server reads into a work's shape in
// gateway/work_status.classify_member; tests/test_status_marks_census.py holds the two together. A card without a
// projected work says its shape from here; a work's own word comes with the server's `mark`.
export const CENSUS_MARKS = Object.freeze({
    preparing: 'moving', working: 'moving', thinking: 'moving', finalizing: 'moving', budget_pausing: 'moving',
    queued: 'still', budget_paused: 'pause', unknown: 'ring',
});

/** A known outcome's tone, the same on a chip and a Logs headline: Done and Done with warnings succeed (the word says
 *  the warnings), Stopped ended before a result, the rest failed; '' for anything that is not an outcome. */
export function outcomeTone(outcome) {
    const view = markView({ outcome });
    return view.shape === 'dot' ? view.hue : '';
}

// A chip's look beside its words: `mark` its shape, `tone` its body (the live word crimson, the owner's move amber, an
// outcome in its tone, anything else neutral), `owner` whether the owner's amber dot replaces the mark; `pausing` a Pause
// still ending its work, which moves as work does (the typed fact the chip keeps for what counts it, paintTaskPhase).
function phaseView(phase, text, classes = phase, { mark = 'none', tone = 'neutral', owner = false, waiting = false, pausing = false } = {}) {
    return { phase, text, className: `chat-live-phase ${classes}`, mark, tone, owner, waiting, ...(pausing ? { pausing } : {}) };
}

// The live word: crimson, in its phase's shape (a model call that works is `LIVE`).
const live = (phase) => ({ mark: CENSUS_MARKS[phase], tone: 'live' });
const LIVE = { mark: 'moving', tone: 'live' };

// The owner's move on a chip whose word does not say it: the amber dot replaces the mark, a quiet word takes the amber
// body and a live word keeps its own. Nothing is proven about unconfirmed work, so its ring stays.
function withOwner(view, owner) {
    if (!owner || view.mark === 'ring') return view;
    return { ...view, owner: true, tone: view.tone === 'neutral' ? 'owner' : view.tone };
}

function outcomeView(outcome, quietEffective = false) {
    const presentation = taskPresentation(outcome || 'done', quietEffective);
    return { ...phaseView(presentation.phase, presentation.headline, presentation.phase,
        { tone: outcomeTone(presentation.phase) || 'neutral' }), outcome: presentation.phase };
}

// Facts from the active call, not provider reasoning or task lifecycle. The
// transport sends no prompt, model/account details or inferred queue position.
// The chip names the call's state in one short word that keeps its meaning (Sending is
// not Working); ``detail`` keeps the exact phase and admission blockers for the card's details.
export function modelActivityPresentation(activity) {
    const labels = {
        preparing: [CHIP.preparing, 'Preparing request'], queued: [CHIP.queued, 'Request accepted · waiting for admission'],
        dispatching: [CHIP.sending, 'Preparing request dispatch'],
        awaiting_response: [CHIP.sending, 'Sending request / waiting for response'],
        response_ready: [CHIP.working, 'Response available'], response_received: [CHIP.working, 'Response received · processing'],
        rejoining: [CHIP.rejoining, 'Rejoining the same model operation'], unknown: [CHIP.unconfirmed, 'Model operation unconfirmed'],
    };
    const phase = activity?.phase;
    if (!Object.hasOwn(labels, phase)) return null;
    const waiting = ['queued', 'rejoining', 'unknown'].includes(phase);
    const reasons = { global_limit: 'shared capacity limit', class_limit: 'model capacity limit',
        thread_busy: 'conversation busy', stopping: 'engine stopping' };
    const blockers = phase === 'queued' && Array.isArray(activity.blockers) ? activity.blockers : [];
    const detail = [tr(`task.model_activity.${phase}`, labels[phase][1]), ...blockers
        .filter(row => Object.hasOwn(reasons, row?.kind))
        .map(row => tr(`task.model_activity.${row.kind}`, reasons[row.kind]))].join(' · ');
    // A call admitted or rejoining goes on by itself (still); an unconfirmed one is a ring.
    const look = waiting ? { mark: phase === 'unknown' ? 'ring' : 'still', waiting } : LIVE;
    return { ...phaseView('working', labels[phase][0](), waiting ? 'working waiting' : 'working', look), detail, operation: phase };
}

// One pure presentation over task facts, shared by cards, receipts and project
// summaries. Outcome and ongoing finalization are independent; a Failed label
// never moves merely because the task still has post-task work. The look rides with
// the words: a census phase's shape from CENSUS_MARKS, a work's own word in the server's
// shape (`work`, the look work_status.applyCardWorkViews keeps), and the owner's move only
// from proved facts: the chip's own question, a Resume only the owner gives
// (`resumeAction`), an admitted wait that needs the owner (`modelOwnerAction`), a member
// of its work (`work.owner`) or the owner's System message about this task (`ownerMove`).
export function taskActivityPresentation({ phase = 'working', outcome = '', ended = false,
    finalizing = false, ownerWait = '', modelWaiting = false, modelOwnerAction = false, resumeAction = false,
    ownerMove = false, hold = '', pauseCause = '', pauseReason = '', stopPolicy = '', finishingReviews = false, modelActivity = null,
    workView = null, work = null, quietEffective = false } = {}) {
    if (ended) return outcomeView(outcome, quietEffective);
    const theirs = Boolean(ownerMove || work?.owner);
    if (stopPolicy) {
        const moving = ['working', 'thinking', 'finalizing'].includes(phase) && !modelWaiting && !ownerWait && !hold;
        return withOwner(phaseView('working', stopPolicy === 'finalize' ? CHIP.finalizing() : CHIP.cancelling(),
            'working cancelling', { mark: moving ? 'moving' : 'still', tone: 'live', waiting: !moving }), theirs);
    }
    let current;
    const modelPhase = modelActivityPresentation(modelActivity);
    // A recorded queue hold speaks where the server's view of the card cannot be confirmed: its label is the chip's
    // word, parent and child alike, as in 7.11 (an unconfirmed work gave no view there, and children read no member
    // state). The card's own parked unknown still outranks it, as it did then.
    const holdSpeaks = Boolean(hold) && workView?.phase === 'unknown';
    if (phase === 'unknown' && !holdSpeaks) {
        current = phaseView('unknown', CHIP.unconfirmed(), 'warn', { mark: CENSUS_MARKS.unknown });
        if (workView?.phase === 'unknown' && workView.secondary) current.secondary = workView.secondary;
    }
    // The card of a work's current episode says the work's word and its line (work_status.cardWorkView).
    else if (workView && !holdSpeaks) current = { ...phaseView(workView.phase, workView.text, workView.classes, { mark: work?.mark,
        tone: workView.tone, waiting: workView.waiting, pausing: workView.pausing === true }),
        ...(workView.secondary ? { secondary: workView.secondary } : {}),
        // The exact call still explains the work's word in the card's details where both say the same word; a held
        // work's latest refused Resume (`note`, already dated and attributed) explains it there too.
        ...(modelPhase?.detail && modelPhase.text === workView.text ? { detail: modelPhase.detail } : {}),
        ...(workView.note ? { note: workView.note } : {}) };
    else if (['budget_paused', 'budget_pausing'].includes(phase)) {
        // The chip says the word; what holds it, a hold and the reviews a settled Pause lets finish are its quieter
        // second fact.
        const beside = [pauseCause === 'authority' && pauseReason ? tx(pauseReason) : CAUSE_SENTENCES[pauseCause]?.() || '', hold,
            phase === 'budget_paused' && finishingReviews ? reviewsFinishing() : ''].filter(Boolean);
        // A cold sleep wakes by itself: it waits, it is not paused.
        const mark = phase === 'budget_paused' && pauseCause === 'sleep' ? 'still' : CENSUS_MARKS[phase];
        current = withOwner(phaseView(phase === 'budget_paused' ? 'paused' : 'working', pausePhaseLabel(phase, pauseCause),
            phase === 'budget_paused' ? 'warn' : 'working waiting', { mark, waiting: true, pausing: phase === 'budget_pausing' }),
            resumeAction);
        if (beside.length) current.secondary = beside.join(' · ');
    } else if (ownerWait === 'owner_wait') {
        current = phaseView('waiting', CHIP.ownerWait(), 'warn', { mark: 'still', tone: 'owner', owner: true, waiting: true });
    } else if (modelWaiting) {
        current = withOwner(phaseView('working', CHIP.waitingAccess(), 'working waiting', { mark: 'still', waiting: true }),
            modelOwnerAction);
    } else if (hold) current = phaseView('working', hold, 'warn', { mark: 'still', waiting: true });
    else if (ownerWait === 'unknown') current = phaseView('unknown', CHIP.unconfirmed(), 'warn', { mark: CENSUS_MARKS.unknown });
    else if (phase === 'queued') current = phaseView('queued', CHIP.queued(), 'warn', { mark: CENSUS_MARKS.queued });
    else if (finalizing || phase === 'finalizing') current = phaseView('working', CHIP.finalizing(), 'working finalizing', live('finalizing'));
    else if (phase === 'preparing') current = modelActivityPresentation({ phase: 'preparing' });
    else if (modelPhase) current = modelPhase;
    else if (phase === 'thinking') current = phaseView('working', CHIP.thinking(), 'working', live('thinking'));
    else if (phase === 'working') current = phaseView('working', CHIP.working(), 'working', live('working'));
    else current = phaseView('unknown', CHIP.unconfirmed(), 'warn', { mark: CENSUS_MARKS.unknown });
    // Only its work's turn makes the owner's move: its words say what waits there (work_status.turnAmber).
    const said = !current.owner && !ownerMove && work?.owner && work.note ? { ownerNote: work.note } : {};
    current = { ...withOwner(current, theirs), ...said };
    // The outcome owns the chip; the work still running is its quieter second fact, and the owner's move keeps its dot.
    if (finalizing && outcome) return { ...outcomeView(outcome), secondary: [current.text, current.secondary]
        .filter(Boolean).join(' · '), waiting: current.waiting, owner: current.owner, ...said };
    return current;
}

// Outcome knowledge and finalization are shared by the census presenter and
// the full-card adapter. Neither copy infers outcome from its rendered phase.
export function censusTaskFacts(activity, detail = null) {
    const facts = { ...detail, ...activity, ...(activity?.phase === 'finalizing' ? { task_phase: 'finalizing' } : {}) };
    const summary = taskTerminalSummary(facts);
    const ended = isTerminalTaskDetail(facts);
    const finalizing = facts.task_phase === 'finalizing' || Boolean(!summary.terminal && summary.observedOutcome
        && facts.root_phase_checkpoint?.post_task_synthesis);
    return { outcome: summary.observedOutcome || (ended ? summary.phase : ''), ended, finalizing, cause: summary.observedCause,
        ...(typeof facts.quiet_effective === 'boolean' ? { quietEffective: toldNobody(facts) } : {}) };
}

// Current census facts supersede cached detail; a missing/disconnected census
// cannot prove ongoing work. The model-wait owner supplies its validated facts:
// whether an admitted wait is current and whether it needs the owner.
export function censusTaskPhase(activity, detail = null, connected = true, { waiting = false, ownerAction = false } = {}) {
    return taskActivityPresentation({
        ...censusTaskFacts(activity, detail),
        phase: connected && activity && !activity._activityUnconfirmed ? activity.phase || 'unknown' : 'unknown',
        ownerWait: activityWaitPhase(activity || {}), modelWaiting: waiting, modelOwnerAction: waiting && ownerAction,
        resumeAction: activity?.can_resume === true && activity?.pause_cause !== 'owner',
        hold: activity?.project_admission_hold?.label || '', pauseCause: activity?.pause_cause || '', pauseReason: activity?.pause_reason || '',
        finishingReviews: Boolean(activity?.finishing_reviews),
        modelActivity: activity?.model_activity,
    });
}

// While a root's subagent map stands beside its words (fork) or under them (team), its line leaves its team's tails to
// the map (work_status.js projectedCardView): its telemetry line counts its external runs, and the fork and the Team door
// name its helpers once the map has placed a card for each helper the server counts, at any depth; until then (a helper's
// first frame not here yet, an earlier episode's, a card come while a hold keeps the map's paint) its line keeps the
// server's count, which the map's paint placing them drops (task_map.js render). Read in memory, never from history.
const mappedRoot = (record) => !record.isSubagent && /^(fork|team)$/.test(record.root?.dataset?.taskMap || '');
function mappedLine(record, view) {
    if (typeof view.unmapped !== 'string') return view.beside;
    const ids = Array.isArray(view.helpers) ? view.helpers : [];
    const cards = record.subagentsEl?.querySelectorAll?.('.chat-live-card.subagent[data-map-place]') || [];
    const placed = new Set([...cards].map((card) => card.dataset.taskId));
    return ids.length && ids.every((id) => placed.has(id)) ? view.beside : view.unmapped;
}

// A reader holds a card's layout while a press stands on a control of its work card, the top card holding it (the root's,
// a member's or the map's own: task_map.js holdPress), or while a popup opened from that work card's commands or its
// team's is open, as its trigger says. A root and its team are one layout in one feed, so a hold on either holds both:
// what it keeps of each (its height for a first child, its line's form and box) is owed until no hold stands (afterHold).
const OPENED = ':scope > .chat-live-foot [aria-haspopup][aria-expanded="true"], :scope > .chat-subagents [aria-haspopup][aria-expanded="true"]';
const pressedCards = new WeakSet(), owed = new Set(), owedLocale = new WeakSet();
const workCard = (record) => record?.root?.closest?.('.chat-live-card:not(.subagent)') || record?.root;
function held(record) {
    const card = workCard(record), open = card?.querySelector?.(OPENED);
    if (open) wakeOnClose(record, open);
    else if (!pressedCards.has(card)) return false;
    owed.add(record);
    return true;
}
/** A press on a control of the work card `card` began, or ended (task_map.js). */
export function holdPress(card, on) { if (card) pressedCards[on ? 'add' : 'delete'](card); }

// A root its reader holds keeps the form of its line it shows, with or without its helpers' count, while its work's own
// sentence is the one that line was said with (`lineCores`, the last few lines said, a work-list row's too): a count of
// helpers coming before their cards, or one falling to helpers the map already shows, would wrap or unwrap the words
// above the held control. Every other fact says its present at once: a count shown its live number while the server
// counts any (one it no longer counts goes, its box alone kept), external runs on a root with no map, the work's word and
// own sentence.
function rootLine(record, own) {
    const core = typeof own.beside === 'string' ? own.beside : own.secondary;
    const mapped = typeof own.beside === 'string' && mappedRoot(record);
    // Its line with or without its helpers' count: beside a map its runs are its telemetry's, else its line's.
    const form = (helpers) => (mapped ? (helpers ? own.unmapped ?? own.beside : own.beside)
        : helpers ? own.secondary : own.alone ?? own.secondary);
    const fresh = mapped ? mappedLine(record, own) : own.secondary;
    let helpers = fresh !== form(false);
    // Shown its own sentence alone, it says no helpers, whoever wrote it: a plain work has no view to say its empty line
    // here (work_status.js cardWorkView), and a detached one says `in background` in its place (desiredLiveCardPhase).
    const drawn = phaseSecondaryElement(record)?.textContent, said = drawn === CHIP.background() ? '' : drawn;
    const cores = record.lineCores ||= new Map(), was = said === core ? { core, helpers: false } : cores.get(said);
    if (held(record) && typeof said === 'string' && (was ? was.core === core : [form(true), form(false)].includes(said))) {
        helpers = was ? was.helpers : said !== form(false);
    }
    const line = form(helpers);
    cores.delete(line);
    cores.set(line, { core, helpers });
    if (cores.size > 4) cores.delete(cores.keys().next().value);
    return line === own.secondary ? own : { ...own, secondary: line };
}

// A popup's close says what it held once the event that closed it is over (a timer, never inside that event's dispatch:
// a press on another control of the card closes it before the feed takes that press), however it closes, also with no map
// watching the card yet (a census may count helpers before their cards): one observer on its trigger alone, gone at its
// close. A press's end is the map's (task_map.js letGo); either ends in afterHold.
function wakeOnClose(record, trigger) {
    if (record.lineWake?.trigger === trigger || typeof MutationObserver !== 'function') return;
    record.lineWake?.mo.disconnect();
    const mo = new MutationObserver(() => {
        if (trigger.getAttribute('aria-expanded') === 'true') return;
        mo.disconnect();
        record.lineWake = null;
        setTimeout(afterHold);
    });
    mo.observe(trigger, { attributes: true, attributeFilter: ['aria-expanded'] });
    record.lineWake = { trigger, mo };
}

// Words a held line no longer says leave it at once, and its chip's name with them; the box they took stays with it until
// the hold ends, so the status row keeps its lines and a control held at the feed's end its place (style.css `data-held`).
function keepBox(record, line, text) {
    if (!line || line.hidden || line.textContent === text || line.dataset?.held || !held(record)) return;
    const { width, height } = line.getBoundingClientRect?.() || {};
    if (!height) return;   // a member's the map keeps out of view
    line.style.setProperty('--held-inline', `${width}px`);
    line.style.setProperty('--held-block', `${height}px`);
    line.dataset.held = '1';
}
function freeBox({ phaseSecondaryEl: line, phaseEl }) {
    if (!line?.dataset?.held) return;
    delete line.dataset.held;
    line.removeAttribute('style');
    paintPhaseSecondary(line, line.textContent, phaseEl.hidden);
}

/** A hold's end: each card it kept says the present, its height for a first child and its line's form and box, in its
 *  feed's own write (`record.write`, chat.js), before the maps a hold kept paint and measure under them (task_map.js); a
 *  card another hold keeps (a new press, a popup still open) waits for that one. */
export function afterHold() {
    for (const record of [...owed]) {
        const shown = Boolean(record.root?.isConnected);
        if (shown && held(record)) continue;
        owed.delete(record);
        if (!shown) { freeBox(record); continue; }
        (record.write || ((fn) => fn()))(() => {
            freeBox(record);
            if (owedLocale.has(record)) withPassiveLookups(() => resayLiveCardPhase(record));
            else { updateLiveCardCount(record); repaintMappedLine(record); }
        });
    }
}

function recordPhase(record = {}, terminalPhase = 'done') {
    const finishingChild = record.isSubagent && record.finalizingHold;
    const own = finishingChild && !record.workView?.finalizing ? null : record.workView;
    const view = own && !record.isSubagent ? rootLine(record, own) : own;
    if (!record.finished && record.root?.dataset?.portal === '1' && record.parkedPhase === 'unknown'
        && !record.finalizingHold && record.observedOutcome && !record.cancelPendingPolicy) return outcomeView(record.observedOutcome);
    const phase = record.isSubagent ? view?.phase || record.censusPhase || '' : record.censusPhase || 'working';
    // The card's one parked word also represents an optional question gap;
    // its observed census phase distinguishes that from unknown activity.
    const ownerWait = record.parkedPhase === 'owner_wait' ? 'owner_wait'
        : record.parkedPhase === 'unknown' && record.censusPhase && record.censusPhase !== 'unknown' ? 'unknown' : '';
    return taskActivityPresentation({
        phase: ownerWait ? record.censusPhase || 'working'
            : record.parkedPhase || (finishingChild ? 'finalizing' : phase),
        outcome: record.finished ? terminalPhase || 'done' : record.observedOutcome,
        ended: Boolean(record.finished), finalizing: Boolean(record.finalizingHold || view?.finalizing),
        quietEffective: toldNobody(record),
        ownerWait,
        modelWaiting: Boolean(record.modelWaiting), modelOwnerAction: Boolean(record.modelWaiting && record.modelOwnerAction),
        // The census's explicit Resume (main_waiting's rule): the owner's own Pause is not the owner's move.
        resumeAction: record.canResume === true && record.pauseCause !== 'owner',
        // The hold speaks for a card whose member state the server could not confirm, not for a card the client itself
        // parked because it lost the connection (chat.js sets `parkedOffline` and a fresh connected queue read clears it).
        ownerMove: Boolean(record.ownerMove), hold: record.parkedOffline && record.parkedPhase === 'unknown' ? '' : record.projectHold,
        pauseCause: record.pauseCause, pauseReason: record.pauseReason, stopPolicy: record.cancelPendingPolicy,
        finishingReviews: Boolean(record.finishingReviews),
        modelActivity: record.modelActivity, workView: view, work: finishingChild && !view ? null : record.workLook,
    });
}

/** The external runs a root's telemetry line counts beside its standing map (chat_activity.js renderLiveCardMeta, which
 *  keeps what it said in `runsSaid`): its work's, while its chip says its work's word, by the chip's typed phase (never
 *  its translated word); a word that confirms no work (the connection lost, Activity unconfirmed: `unknown`), an outcome
 *  or a Stop on its way counts none. `followRuns` repaints that line when the two part. */
export function mappedRuns(record) {
    const view = record?.workView;
    return mappedRoot(record) && !record.finished && view?.runs && !record.cancelPendingPolicy
        && record.phaseEl?.dataset?.phase === view.phase ? view.runs : '';
}
export function followRuns(record) {
    if (record && (record.runsSaid || '') !== mappedRuns(record)) record.paintMeta?.();
}

/** A root's subagent map came or went, or its members did (task_map.js): its chip's line follows (recordPhase), when
 *  the chip says what its record's view says; a word another path holds (a Stop on its way, a review anchor) keeps its own. */
export function repaintMappedLine(record) {
    if (!record?.phaseEl || record.finished || record.phaseEl.hidden || record.isSubagent) return false;
    const desired = desiredLiveCardPhase(record);
    const words = record.phaseEl.lastChild;
    if (record.phaseEl.dataset.phase !== desired.phase || words?.nodeType !== 3 || words.data !== desired.text) return false;
    return setLiveCardPhase(record, desired.phase, desired.text, desired.className, desired.secondary);
}

// The private chat record is an adapter, never the shared task-fact contract.
export function desiredLiveCardPhase(record = {}, terminalPhase = 'done') {
    const view = recordPhase(record, terminalPhase);
    if (record.expiredPark && !record.finished && record.parkedPhase === 'budget_paused' && !record.cancelPendingPolicy && !record.workView) {
        return { phase: view.phase, text: tr('task.status.deadline_expired', 'Deadline expired'),
            className: view.className, ...chipLook(view), ...(view.secondary ? { secondary: view.secondary } : {}) };
    }
    // A detached work (FINAL_DESIGN D4) that is plainly running says so beside the chip: a fact the
    // chip's own words do not carry. Every other state keeps the chip's established wording.
    const secondary = view.secondary || (record.detached && !record.finished && view.text === CHIP.working()
        ? CHIP.background() : '');
    return { phase: view.phase, text: view.text, className: view.className, ...chipLook(view),
        ...(secondary ? { secondary } : {}), ...(view.detail ? { detail: view.detail } : {}) };
}

// The look a chip's view carries to its painter (and to a work-list row that says a card's words).
function chipLook(view) {
    return { mark: view.mark, tone: view.tone, owner: Boolean(view.owner), ...(view.outcome ? { outcome: view.outcome } : {}),
        ...(view.owner && view.ownerNote ? { ownerNote: view.ownerNote } : {}) };
}

/**
 * Keep an unfinished card's chip on its task's census phase (`/api/state`
 * `active_chat_activities`): paused/pausing/unknown park it until a positive
 * phase releases it. true when the chip changed or a crossed attempt moved its line.
 */
export function syncParkedPhase(record, phase = '', activity = {}, observedFacts = null) {
    if (!record || record.finished) return false;
    const facts = observedFacts || censusTaskFacts({ ...activity, phase: activity.phase || phase });
    if (facts.outcome) record.observedOutcome = facts.outcome;
    if (facts.finalizing) record.finalizingHold = true;
    if (activity._activityUnconfirmed) phase = 'unknown';
    const wait = activityWaitPhase(activity);
    const observed = ['budget_paused', 'budget_pausing', 'unknown'].includes(phase) ? phase
        : wait || phase;
    const parked = ['budget_paused', 'budget_pausing', 'unknown', 'queued', 'owner_wait'].includes(observed) ? observed : '';
    const cause = ['budget_paused', 'budget_pausing'].includes(parked) ? String(activity.pause_cause || '') : '';
    record.parkedPhase = parked;
    record.expiredPark = Boolean(activity.close_expired || activity.deadline_expired === true
        || activity.attention_reason === 'deadline_expired');
    record.pauseCause = cause;
    record.pauseReason = cause ? activity.pause_reason || '' : '';
    record.censusPhase = phase;
    record.canResume = activity.can_resume === true;  // a Resume only the owner gives, unless their own Pause holds it
    record.modelActivity = activity.model_activity || null;
    record.finishingReviews = parked === 'budget_paused' && Boolean(activity.finishing_reviews);
    record.detached = activity.detached === true;  // a detached work's census row (CONTRACTS K7/K8), in any room
    const moved = Boolean(record.isSubagent && advanceChildAttempt(record, validAttempt(activity.task_attempt)).changed);
    const desired = desiredLiveCardPhase(record);
    const changed = setLiveCardPhase(record, desired.phase, desired.text, desired.className, desired.secondary);
    if (moved) record.paintMeta?.();  // its line's clock and executor model moved with the attempt
    return changed || moved;
}

// A fresh frame can settle a gap. An exact member projection still owns its published word and reason. true when the
// card then agrees with this frame (a running member does); a recorded hold ignores it (work_status.applyCardWorkViews).
export function observeChildPhase(record, phase) {
    const parkedUnknown = record.parkedPhase === 'unknown';
    if (!parkedUnknown && record.workView && record.workView.phase !== 'unknown') return record.workView.phase === 'working';
    if (parkedUnknown || record.workView || record.censusPhase !== phase) {
        record.workView = record.workLook = null;
        syncParkedPhase(record, phase);
    }
    return true;
}

const validAttempt = (n) => (Number.isSafeInteger(n) && n >= 0 ? n : null);

export function resetChildStart(record) {
    if (!record) return;
    record.startedAt = record.interruptedAt = 0;
    record.startedAttempt = record.childAttempt = record.interruptedAttempt = null;
    record.childRetried = false;
}

function validChildStart(record, attempt, at) {
    if (!(at > 0) || at <= (record.interruptedAt || 0)) return false;
    if (attempt === null) return !record.childRetried && (record.childAttempt === null || record.childAttempt <= 1);
    return (record.childAttempt === null || attempt === record.childAttempt)
        && (record.interruptedAttempt === null || attempt > record.interruptedAttempt);
}

function clearInvalidChildStart(record) {
    if (!record?.startedAt || validChildStart(record, record.startedAttempt, record.startedAt)) return false;
    record.startedAt = 0;
    record.startedAttempt = null;
    return true;
}

// A crossed boundary retires the start clock and the previous attempt's live executor report together
// (executor_card_facts.cardExecutorChip): the line shows the frozen request until the new attempt reports.
function retireExecutorReport(record) {
    const placed = cardExecutorChip(record, null);
    if (!record.executorChip || placed === record.executorChip) return false;
    record.executorChip = placed;
    return true;
}

function advanceChildAttempt(record, attempt) {
    if (!record) return { ok: true, changed: false };
    if (attempt === null) return { ok: true, changed: retireExecutorReport(record) };
    const prior = record.childAttempt;
    if (prior !== null && attempt < prior) return { ok: false, changed: false };
    if (prior !== null && attempt > prior) record.childRetried = true;
    // Detail reads sent up to now predate this attempt (retireUnstartedAttempt).
    if (attempt !== prior) Object.assign(record, { childAttempt: attempt, childAttemptAfter: record.readEpoch ?? 0 });
    const cleared = clearInvalidChildStart(record);
    return { ok: true, changed: retireExecutorReport(record) || cleared };
}

/** The host numbers a task's record as an attempt is assigned, and an ended record never runs again. So a stored ending read
 *  since an attempt was named, and naming an earlier one or none, proves that attempt never ran: the card returns to the
 *  record's own, which can then end it. An attempt seen to start, or at work in the last census, stands, and a read sent
 *  before the attempt was named proves nothing of it. */
export function retireUnstartedAttempt(record, attempt, epoch) {
    const queued = record?.childAttempt;
    if (queued == null || (attempt ?? -1) >= queued || record.finished || !(epoch > record.childAttemptAfter)
            || record.startedAttempt === queued || record.workView?.phase === 'working') return;
    if (record.cardAttempt === queued) record.cardAttempt = attempt;
    record.childAttempt = attempt ?? null;
}

// Reconcile a child's start clock with its census member view (`queue_attempt`, 0 valid). Returns true when a held
// start was retired, so `applyCardWorkViews` repaints the meta line even when the chip stayed `Working` across retries.
export function observeChildMember(record, view) {
    if (!record || record.isSubagent === false || !view) return false;
    const attempt = validAttempt(view.queue_attempt);
    let { changed } = advanceChildAttempt(record, attempt);
    if (attempt === null && view.phase === 'queued'
            && record.workView && !['queued', 'unknown'].includes(record.workView.phase)) {
        record.childRetried = true;
        const cleared = clearInvalidChildStart(record);
        changed = retireExecutorReport(record) || cleared || changed;
    }
    return changed;
}

// The running agent's own typed note (agent.py `subagent_started`, with its host time and `task_attempt` when known) is
// the one start a child's current attempt has. When an attempt boundary was crossed and a frame's attempt is older or
// missing (ambiguous), neutral `since` wins over claiming a retry start.
export function observeChildStart(record, frame) {
    if (!record) return;
    const attempt = validAttempt(frame?.task_attempt), at = Date.parse(String(frame?.ts || ''));
    if (String(frame?.subagent_event || '').toLowerCase() === 'interrupted') {
        record.childRetried = true;
        if (attempt !== null) record.interruptedAttempt = Math.max(record.interruptedAttempt ?? -1, attempt);
        else if (at > 0) record.interruptedAt = Math.max(record.interruptedAt || 0, at);
        else { record.startedAt = 0; record.startedAttempt = null; }
        advanceChildAttempt(record, attempt);
        clearInvalidChildStart(record);
        return;
    }
    if (!advanceChildAttempt(record, attempt).ok) return;
    if (frame?.system_type !== 'subagent_started' || !validChildStart(record, attempt, at)) return;
    record.startedAt = record.startedAttempt === attempt ? Math.max(Number(record.startedAt) || 0, at) : at;
    record.startedAttempt = attempt;
}

// A live admission can fill a child's unknown phase, never override its later state. A leaf's
// activity speaks for that executor alone; historical frames do not establish current work.
export function frameObservesPhase(record, summary, live) {
    if (!live || (record.isSubagent && summary.activity)) return false;
    const phase = summary.phase;
    if (phase === 'working' || phase === 'thinking') return true;
    if (phase !== 'queued' || record.finished || !record.isSubagent) return false;
    const known = record.workView ? record.workView.phase !== 'unknown'
        : Boolean(record.censusPhase) && record.censusPhase !== 'unknown';
    return !known;
}

// A replayed final may preserve only an already-terminal phase. Ordinary DOM
// progress is presentation state, not terminal outcome truth.
export function replayTerminalPhase(record) {
    return (record?.finished ? record?.phaseEl?.dataset?.phase : '') || 'done';
}

// Preserve the authoritative unfinished phase fact across an optimistic owner
// stop. DOM text alone is insufficient: a failed request must also restore an
// open post-task finalization hold so later progress cannot repaint Working.
export function captureLiveCardPhaseState(record = {}) {
    return {
        phase: String(record?.phaseEl?.dataset?.phase || 'working'),
        finalizingHold: Boolean(record?.finalizingHold),
        observedOutcome: String(record?.observedOutcome || ''),
    };
}

export function restoreLiveCardPhaseState(record, snapshot) {
    if (!record || !snapshot || record.finished) return null;
    record.cancelPendingPolicy = '';
    record.finalizingHold = Boolean(snapshot.finalizingHold);
    record.observedOutcome = String(snapshot.observedOutcome || '');
    return desiredLiveCardPhase(record, snapshot.phase || 'working');
}

const CHIP_TONES = ['live', 'owner', 'ok', 'neutral', 'failed'];

// The chip's anatomy: the shared status mark first, then its words as one text node. Both are made on the chip's
// first paint (a template writes only the chip itself) and kept by every later one.
function chipParts(phaseEl) {
    const doc = phaseEl.ownerDocument || globalThis.document;
    let mark = phaseEl.firstElementChild;
    if (!mark?.classList?.contains('status-mark')) mark = phaseEl.insertBefore(createStatusMark(doc), phaseEl.firstChild || null);
    let words = phaseEl.lastChild;
    if (words?.nodeType !== 3) words = phaseEl.appendChild(doc.createTextNode(''));
    return { mark, words };
}

// One DOM writer for both compact and full task cards. The look is a supplied
// fact (docs/DESIGN.md "Status marks"), never a consequence of a CSS class or of
// the element's ancestry: the body tone as `data-chip-tone`, the mark through the
// shared painter in the chip's own ink.
export function paintTaskPhase(phaseEl, view, secondaryEl = null, isSubagent = false) {
    if (!phaseEl) return false;
    const activePhase = String(view.phase || 'working');
    const activeText = String(view.text || taskPresentation(activePhase).headline);
    const activeClassName = view.className || `chat-live-phase ${activePhase}`;
    const tone = CHIP_TONES.includes(view.tone) ? view.tone : 'neutral';
    const secondaryText = String(view.secondary || '');
    // The owner's move is said in words too, unless the word already says it: the mark is decorative.
    const said = `${activeText} ${secondaryText}`.includes(CHIP.ownerWait());
    const ownerNote = view.owner && !said ? view.ownerNote || tr('work.amber.action', 'Something here waits for you') : '';
    const activeLabel = fmt(isSubagent ? 'Subagent status: {status}' : 'Task status: {status}', { status: activeText })
        + (secondaryText ? `, ${secondaryText}` : '') + (ownerNote ? ` · ${ownerNote}` : '');
    const secondaryChanged = paintPhaseSecondary(secondaryEl, secondaryText, phaseEl.hidden);
    const { mark, words } = chipParts(phaseEl);
    const markChanged = paintStatusMark(mark, markView({ mark: view.mark, owner: view.owner, outcome: view.outcome }));
    // A Pause still ending its work is typed beside its word for what counts it (task_map_facts.js): every paint says it.
    const transition = view.pausing ? 'pausing' : '';
    const changed = phaseEl.dataset.phase !== activePhase
        || phaseEl.dataset.chipTone !== tone
        || phaseEl.className !== activeClassName
        || words.data !== activeText
        || (phaseEl.dataset.transition || '') !== transition;
    if (!transition) delete phaseEl.dataset.transition;
    else if (phaseEl.dataset.transition !== transition) phaseEl.dataset.transition = transition;
    if (phaseEl.dataset.phase !== activePhase) phaseEl.dataset.phase = activePhase;
    if (phaseEl.dataset.chipTone !== tone) phaseEl.dataset.chipTone = tone;
    if (phaseEl.className !== activeClassName) phaseEl.className = activeClassName;
    // Do not make a polite live region re-announce identical routine progress.
    if (words.data !== activeText) words.data = activeText;
    if (phaseEl.getAttribute('role') !== 'status') phaseEl.setAttribute('role', 'status');
    if (phaseEl.getAttribute('aria-live') !== 'polite') phaseEl.setAttribute('aria-live', 'polite');
    if (phaseEl.getAttribute('aria-atomic') !== 'true') phaseEl.setAttribute('aria-atomic', 'true');
    if (phaseEl.getAttribute('aria-label') !== activeLabel) phaseEl.setAttribute('aria-label', activeLabel);
    return changed || markChanged || secondaryChanged;
}

// HQ1: an applied owner hurry is one more fact beside the phase chip, drawn as the
// house fast-forward vector and named for assistive technology; the root attribute
// stays the card's record of it. Returns whether the card changed.
export function markOwnerHurry(record) {
    const root = record?.root;
    if (!root || root.getAttribute('data-owner-hurry') === '1') return false;
    root.setAttribute('data-owner-hurry', '1');
    const mark = root.querySelector('[data-live-hurry]');
    if (mark) {
        mark.innerHTML = strokeIcon('<polygon points="13 19 22 12 13 5 13 19"></polygon><polygon points="2 19 11 12 2 5 2 19"></polygon>', 14);
        sayOwnerHurry(mark);
        mark.hidden = false;
    }
    return true;
}

function sayOwnerHurry(mark) {
    if (!mark) return;
    const words = CHIP.ownerHurry();
    if (mark.getAttribute('aria-label') !== words) mark.setAttribute('aria-label', words);
    if (mark.title !== words) mark.title = words;
}

// A phase painted without its record's view speaking for it (a reused card's first word, a review anchor let go):
// an outcome in its tone, anything else as the census path draws it.
function plainView(phase) {
    return outcomeTone(phase) ? outcomeView(phase) : taskActivityPresentation({ phase });
}

// Preserve the established setter while adapting the card's private facts to
// the same look used by compact cards and the room: the record's own view when it
// speaks for the painted phase.
export function setLiveCardPhase(record, phase = 'working', text = '', className = '', secondary = '') {
    if (!record?.phaseEl) return false;
    const view = recordPhase(record, phase), line = phaseSecondaryElement(record);
    keepBox(record, line, secondary);
    const changed = paintTaskPhase(record.phaseEl, {
        phase, text, className, secondary, ...chipLook(view.phase === phase ? view : plainView(phase)),
        pausing: Boolean(view.pausing) && view.phase === phase && view.text === text,
    }, line, record.isSubagent);
    // The exact phase rides with the chip word it explains, never beside another one; so does a held work's note.
    const detail = view.text !== text ? '' : view.detail ? fmt('Model call: {detail}', { detail: view.detail })
        : view.note || '';
    const detailChanged = paintLiveDetail(record, 'livePhaseDetail', detail);
    if (!record.isSubagent) followRuns(record);
    return changed || detailChanged;
}

// A locale repaint reads the accepted phase, including a settled outcome, without changing any lifecycle fact.
export function resayLiveCardPhase(record) {
    if (!record.phaseEl) return;
    if (record.root?.getAttribute?.('data-owner-hurry') === '1') sayOwnerHurry(record.root.querySelector('[data-live-hurry]'));
    // Fonts and lengths can change with the language even when the phase did not.
    if (held(record)) { owedLocale.add(record); return; }
    owedLocale.delete(record);
    const { phase, text, className, secondary } = desiredLiveCardPhase(record, replayTerminalPhase(record));
    setLiveCardPhase(record, phase, text, className, secondary);
    updateLiveCardCount(record);
}

// An owner's pending Stop outranks a post-task hold until the stop settles.
export function markCancelPending(record, soft) {
    if (!record || record.finished || !record.phaseEl) return false;
    record.cancelPendingPolicy = soft ? 'finalize' : 'immediate';
    record.finalizingHold = false;
    return setLiveCardPhase(record, 'working', chipWord(soft ? 'finalizing' : 'cancelling'), 'chat-live-phase working cancelling');
}

// One line of a card's OWN details block (a nested child card carries its own): what the
// expanded card says about its chip or amount, or its list of labelled facts.
export function ownLiveDetail(record, key) {
    const own = node => Boolean(node?.dataset && key in node.dataset);
    for (const node of (record?.episodeDisclosure || record?.root)?.children || []) {
        if (own(node)) return node;
        if (node.classList?.contains('chat-live-details')) {
            const line = [...(node.children || [])].find(own);
            if (line) return line;
        }
    }
    return null;
}

// Paint one details line (shown with the expanded card, which its summary toggles by pointer,
// touch and keyboard); compact rows and the sidebar keep the chip word or amount alone.
export function paintLiveDetail(record, key, text = '') {
    const el = ownLiveDetail(record, key);
    if (!el || (el.textContent === text && el.hidden === !text)) return false;
    el.textContent = text;
    el.hidden = !text;
    return true;
}

function phaseSecondaryElement(record) {
    if (record.phaseSecondaryEl === undefined) {
        record.phaseSecondaryEl = record.root?.querySelector?.('[data-live-phase-secondary]') || null;
    }
    const el = record.phaseSecondaryEl;
    if (record.isSubagent && el && record.summaryButtonEl && el.parentNode !== record.summaryButtonEl) {
        record.summaryButtonEl.insertBefore(el, record.episodesEl || null);
    }
    return record.phaseSecondaryEl;
}

// The secondary chip is another fact beside the outcome: quiet meta text that never
// moves. The primary chip's accessible name states both so the pair is read as one status.
// An empty one is hidden, unless a hold keeps its box (keepBox).
function paintPhaseSecondary(el, text, primaryHidden) {
    if (!el) return false;
    const hidden = (!text && !el.dataset?.held) || Boolean(primaryHidden);
    const changed = el.textContent !== text || el.hidden !== hidden;
    if (el.textContent !== text) el.textContent = text;
    if (el.hidden !== hidden) el.hidden = hidden;
    return changed;
}

// Shared inert anatomy; the caller retains the reason (review or missing
// historical outcome), and no runtime lifecycle status is invented.
export function setInertCardPresentation(record, enabled) {
    if (!record?.phaseEl) return;
    record.phaseEl.hidden = enabled;
    const view = recordPhase(record);
    const phase = record.phaseEl.dataset.phase || view.phase;
    paintTaskPhase(record.phaseEl, { phase, secondary: view.secondary,
        text: record.phaseEl.textContent || view.text,
        className: record.phaseEl.className || view.className,
        pausing: record.phaseEl.dataset.transition === 'pausing',
        ...chipLook(view.phase === phase ? view : plainView(phase)) },
        phaseSecondaryElement(record), record.isSubagent);
    if (record.root?.dataset) record.root.dataset.inert = enabled ? '1' : '0';
}

// Census/queue reads carry the host's hold fact; {} clears it after recovery.
// Undefined preserves the recorded fact across unrelated presentation writes.
export function setHistoricalUnavailable(record, enabled, held) {
    const label = typeof held === 'string' ? held : held?.label || '';
    const detail = held?.detail || '';
    const holdChanged = Boolean(record) && held !== undefined
        && ((record.projectHold || '') !== label || (record.projectHoldDetail || '') !== detail);
    if (holdChanged) Object.assign(record, { projectHold: label, projectHoldDetail: detail });
    if (!record || (!holdChanged && Boolean(record.historicalUnavailable) === enabled && !record.historicalUnconfirmed)) return false;
    record.historicalUnavailable = enabled;
    record.historicalUnconfirmed = false;
    setInertCardPresentation(record, enabled || Boolean(record.reviewAnchor));
    if (!enabled && !record.reviewAnchor) {
        const desired = desiredLiveCardPhase(record);
        setLiveCardPhase(record, desired.phase, desired.text, desired.className, desired.secondary);
    }
    return true;
}

export function setHistoricalUnconfirmed(record) {
    if (!record || record.finished || record.reviewAnchor || record.historicalUnavailable
            || record.historicalUnconfirmed
            // A nested card its member state already speaks for is no quiet historical row: a known own
            // phase, or its own external work observed beside an unknown one (the view's secondary line,
            // the same fact taskActivityPresentation carries into the unconfirmed chip).
            || (record.isSubagent && record.workView
                && (record.workView.phase !== 'unknown' || record.workView.secondary))) return false;
    record.historicalUnconfirmed = true;
    setInertCardPresentation(record, true);
    return true;
}
