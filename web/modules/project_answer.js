/**
 * Project lifecycle rows in Main (docs/DESIGN.md "Project completion mirror").
 *
 * A Project root that ended with Ouroboros's own final answer reaches Main as an
 * ordinary Ouroboros message, folded when it is long. Every other lifecycle row (a
 * start, an ending with no answer, a row written before the answer rode the row)
 * keeps its System text; an ending with no answer whose row carries the host's typed
 * view reads compactly from it. Either way the row ends with the same
 * Project reference: the voice of a row never chooses how the UI points at its Project.
 */
import { batch, measure } from './layout_batch.js';
import { createSystemMessageActions } from './ui_helpers.js';
import { tr, tx } from './i18n.js';
import { reasonCodesNote, taskPresentation } from './log_events.js';
import { projectReference } from './project_reference.js';
import { syncFoldStops } from './scroll_fade.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { outcomeTone } from './task_phase_chip.js';
import { terminalTimeNote } from './utils.js';

export const PROJECT_ROW_TYPES = new Set(['project_started', 'project_handoff', 'project_completion_summary']);
// A copy mounted before its answer's row was known learns it in place from a later read (chat.js).
export { openAnswerAt } from './project_reference.js';

function foldHeight(message) {
    const style = getComputedStyle(message);
    return parseFloat(style.lineHeight) * parseFloat(style.getPropertyValue('--project-answer-lines'));
}

/** A passage can begin above the seven-line fold and continue behind it. */
export function foldHides(words, row) {
    const message = row.matches('.project-answer.is-folded') ? row.querySelector(':scope > .message') : null;
    if (!message?.contains(words.startContainer)) return false;
    const box = message.getBoundingClientRect(), scale = box.height / message.offsetHeight || 1;
    const edge = box.top + foldHeight(message) * scale + 1;
    return [...words.getClientRects()].some(rect => rect.height && rect.bottom > edge);
}

// Host-stamped Project lifecycle rows (§3.1 Main rows), live and replayed alike:
// a mirrored final answer is an ordinary assistant message, the rest System text.
export function appendProjectRow(addMessage, msg, text, opts) {
    const a = msg.completion_answer;
    return addMessage(a || text, a ? 'assistant' : 'system', !!(a || msg.markdown), msg.ts || null, false, {
        ...opts, ...(a && msg.attachment_access ? { reply: { ...opts?.reply, attachment_access: msg.attachment_access } } : {}),
        systemType: msg.system_type, narration: msg.narration, projectId: msg.project_id || '',
        projectName: msg.project_name || '', taskName: msg.task_name || '', handoffId: msg.handoff_id || '', terminalTime: msg.terminal_time || null,
        taskId: msg.task_id || opts?.taskId || '', completionLimitation: msg.completion_reason || '', deliveryId: msg.delivery_id || '',
        completionNotice: msg.completion_notice || null, projectRowAddress: msg.project_row_address || '',
    });
}

// The fade says "there is more": the body is clipped at the seven-line footprint and marked as a clipped fold
// ([data-fold-clipped], the shared edge in ui.css), whatever else stands under it.
// A row mounted while Chat is not the visible page has no layout box (clientHeight 0): it is left alone and
// measured when Chat is shown; a resize re-measures, because the width decides the height. Answers refreshed in one
// batch (layout_batch.js: the reading owner's write, a frame's re-measure) are measured together, then marked together:
// one layout serves each step for all of them.
const measuredFolds = new WeakSet();  // answers measured at least once: a sleeping one keeps that fold
export function refreshProjectAnswerFold(bubble) {
    if (!bubble?.classList.contains('project-answer')) return;
    measure(() => measureFold(bubble), (seen) => {
        if (!seen) return;
        const { message, folded } = seen;
        measuredFolds.add(bubble);
        bubble.classList.toggle('is-folded', folded);
        message.toggleAttribute('data-fold-clipped', folded);
        // Folded answers offer no keyboard stops (pointer clicks still reach visible links); the Project
        // reference leads to the complete answer. Shared stop owner preserves original/scroller tabindex.
        syncFoldStops(message, folded);
    });
}
function measureFold(bubble) {
    const message = bubble.querySelector('.message');
    if (!message || !message.clientHeight) return null;
    return { message, folded: message.scrollHeight > foldHeight(message) + 1 };
}

// One set of window listeners for the app's lifetime, however many rows exist: a row holds
// only listeners on its own nodes, so a released row needs no disposer here.
let watching = false;
let queued = false;
function afterLayout(work) {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(work);
}
// A feed whose width is still moving lays out only the rows near the screen (chat_reading_position.js marks it
// [data-resizing]); measuring a row it skips would lay that row out again, on every frame of the move. Its rows are
// measured once the width holds. They are measured a frame after the change: a new width wakes the rows that sleep
// in the observers of the frame it is laid out in, after that frame's animation callbacks.
function refreshFoldsSoon() {
    if (queued) return;
    queued = true;
    afterLayout(() => afterLayout(() => {
        queued = false;
        // A sleeping row ([data-laid], chat_row_sleep.js) keeps the fold it was measured with at this width: a row that
        // changes wakes, a new width wakes every row, and a feed that is not shown puts none to sleep. Measuring it
        // would lay it out alone. One that fell asleep before it was ever measured (a feed shown, its rows laid before
        // this frame) has no fold yet and is measured once, or it would stay cut with no fade. A room kept away has no
        // size to measure and keeps its folds until it is back. The rest are measured together, then marked together:
        // one layout serves them all.
        const due = [...(document.querySelectorAll?.('.chat-bubble.project-answer') || [])]
            .filter((bubble) => !bubble.closest('[data-resizing], .chat-instance-panel[hidden]')
                && !(measuredFolds.has(bubble) && bubble.closest('[data-laid]')));
        batch(() => due.forEach(refreshProjectAnswerFold));
    }));
}
// An answer's own box decides its fold: whatever changes its width (the window, a sidebar or panel handle, the drawer, a
// feed whose width is still moving) is seen by observing the body itself, the moment the browser lays it out at that
// width. A row the browser skips (far from the view while the width moves, or asleep, chat_row_sleep.js) is not laid
// out and reports nothing; it is measured when it is laid out again, at the width it is shown at. Measured inside the
// observer's callback, after layout, the reads cost no extra layout.
let sizes = null;
function observeFold(bubble) {
    const message = bubble.querySelector?.('.message');
    if (!message || typeof window === 'undefined' || typeof window.ResizeObserver !== 'function') return;
    sizes ||= new window.ResizeObserver((entries) => batch(() => {
        for (const { target } of entries) {
            const answer = target.parentElement;
            if (answer?.classList.contains('project-answer') && !answer.closest('.chat-instance-panel[hidden]')) refreshProjectAnswerFold(answer);
        }
    }));
    sizes.observe(message);
}
function watchFolds() {
    if (watching || typeof window === 'undefined') return;
    watching = true;
    window.addEventListener('ouro:page-shown', refreshFoldsSoon);
    window.addEventListener('resize', refreshFoldsSoon);
    window.addEventListener('ouro:feed-width-settled', refreshFoldsSoon);
}

export function decorateProjectRow(bubble, { role = 'system', projectId = '', projectName = '', taskName = '', terminalTime, addedAt,
    systemType = '', completion = systemType === 'project_completion_summary', completionNotice = null,
    completionLimitation = '', limitation = completionLimitation, fold = role === 'assistant', taskId = '', projectRowAddress = '' } = {}) {
    if (!bubble || !projectId) return null;
    if (fold) {
        // Measured with the answers around it a frame after it is laid out, and again when its markdown is written
        // (chat.js enhanceMountedMarkdown): an answer whose markdown writes nothing late is measured all the same.
        bubble.classList.add('project-answer');
        watchFolds();
        refreshFoldsSoon();
        observeFold(bubble);
    }
    // A completion's door goes to its answer's own row there, else to the work it ended (app.js `landOnAnswer`).
    const door = completion ? { answer: { address: projectRowAddress, taskId, shown: role === 'assistant' } } : {};
    const actions = createSystemMessageActions(projectReference({ id: projectId, name: projectName }, door));
    const message = bubble.querySelector('.message');
    message?.after(actions);
    if (completion) {
        const notice = endingNotice(completionNotice);
        if (!paintProjectEnding(message, { role, completionNotice, taskName, projectName }) && limitation && role === 'assistant') {
            const warning = bubble.ownerDocument.createElement('div');
            warning.className = 'msg-provenance project-answer-limitation';
            bindProjectChrome(warning, () => endingCauseWords(notice) || limitation, true);
            bubble.insertBefore(warning, actions);
            const details = recordedDetails(bubble.ownerDocument, notice?.codes);
            if (details) bubble.insertBefore(details, actions);
        }
        paintTerminalTime(bubble, terminalTime, addedAt);
    }
    return actions;
}

/** A Project ending's System row with no authored answer reads from the host's typed view when it has one (below):
 *  then its `.message` is painted with it and the answer is true. The row's bubble and the room's search
 *  (chat_search_words.js) read the same words. */
export function paintProjectEnding(message, { role = 'system', completionNotice = null, taskName = '', projectName = '' } = {}) {
    const notice = endingNotice(completionNotice);
    if (role !== 'system' || !message || !notice || !taskName || !outcomeTone(notice.phase)) return false;
    paintEnding(message, notice, taskName === projectName ? '' : taskName);
    return true;
}

// The host's typed view of a Project ending. Older rows without cause keep their retained text, never parsed into fields.
function endingNotice(notice) {
    if (!notice || typeof notice !== 'object' || typeof notice.cause !== 'string') return null;
    const incident = notice.provider_incident;
    return {
        phase: String(notice.phase || ''), cause: notice.cause,
        incident: incident && notice.cause.startsWith(incident) ? incident : '',
        salvage: typeof notice.salvage === 'string' ? notice.salvage : '',
        codes: Array.isArray(notice.undescribed) ? notice.undescribed.map(String).filter(Boolean) : [],
    };
}

function endingCauseWords(notice) {
    const { cause = '', incident } = notice || {};
    return incident ? tx(incident) + cause.slice(incident.length) : cause;
}

// The status sentence's tones (ui.css `.ui-status`) for the chips' outcome hues (status_mark.js).
const ENDING_TONES = { ok: 'ok', failed: 'error' };

// An ending with no authored answer (docs/DESIGN.md "Project completion mirror"): the work's name, its true outcome and
// its cause on one line, the recorded details and the labelled preserved output, in the System voice; the Project is
// named once, by the reference under the row. Display only: Copy, the row's keys and history keep its canonical text.
function paintEnding(message, notice, title) {
    const doc = message.ownerDocument;
    const node = (tag, className, text) => {
        const el = doc.createElement(tag);
        el.className = className;
        el.textContent = text;
        return el;
    };
    const head = node('div', 'project-ending-head', '');
    if (title) head.append(node('span', 'project-ending-title', title), doc.createTextNode(' '));
    const outcome = node('span', 'ui-status', '');
    bindProjectChrome(outcome, () => taskPresentation(notice.phase).headline);
    outcome.dataset.tone = ENDING_TONES[outcomeTone(notice.phase)] || 'neutral';
    head.append(outcome);
    if (notice.cause) {
        const cause = node('span', 'project-ending-cause', notice.cause);
        if (notice.incident) bindProjectChrome(cause, () => endingCauseWords(notice));
        head.append(doc.createTextNode(' · '), cause);
    }
    const parts = [head, recordedDetails(doc, notice.codes),
        notice.salvage && node('p', 'project-ending-salvage', notice.salvage)].filter(Boolean);
    message.classList.add('project-ending');
    // Line breaks between the parts keep the row's words readable where only its text is read (a Reply's snippet).
    message.replaceChildren(...parts.flatMap((part, index) => (index ? [doc.createTextNode('\n'), part] : [part])));
}

const recordedDetailsLabel = () => tr('project.ending.recorded_details', 'Recorded details');
const projectChrome = new WeakMap();

function sayProjectChrome(node, { read, title }, retained) {
    const words = read();
    writeTextInPlace(node, words, retained);
    if (title && node.title !== words) node.title = words;
}

function bindProjectChrome(node, read, title = false) {
    const chrome = { read, title };
    projectChrome.set(node, chrome);
    node.dataset.projectAnswerChrome = '';
    sayProjectChrome(node, chrome);
}

export function resayProjectAnswerChrome(root, retained) {
    for (const node of root.querySelectorAll('[data-project-answer-chrome]')) {
        const chrome = projectChrome.get(node);
        if (chrome) sayProjectChrome(node, chrome, retained);
    }
}

// The cause line says a typed code has no sentence yet; its exact code opens here by pointer, touch and keyboard
// (a native disclosure), and stays on the record.
function recordedDetails(doc, codes) {
    const note = reasonCodesNote(codes);
    if (!note) return null;
    const details = doc.createElement('details');
    details.className = 'project-ending-details';
    const summary = doc.createElement('summary');
    bindProjectChrome(summary, recordedDetailsLabel);
    const line = doc.createElement('p');
    bindProjectChrome(line, () => reasonCodesNote(codes));
    details.append(summary, line);
    return details;
}

// One compact time line (owner 17.10, Q7 A): the row's own time also says when its task ended, both facts only
// when their minutes differ; the full instants are its tooltip and what a screen reader hears.
const terminalTimes = new WeakMap();

export function resayTerminalTime(bubble) {
    const owned = terminalTimes.get(bubble);
    if (!owned) return;
    const { time, shown, spoken, terminalTime, addedAt } = owned;
    const { short, full } = terminalTimeNote(terminalTime, addedAt);
    if (time.title !== full) time.title = full;
    if (shown.textContent !== short) shown.textContent = short;
    if (spoken.textContent !== full) spoken.textContent = full;
}

function paintTerminalTime(bubble, terminalTime, addedAt) {
    const doc = bubble.ownerDocument;
    const time = bubble.querySelector('.msg-time') || bubble.appendChild(doc.createElement('div'));
    time.className = 'msg-time';
    delete time.dataset.messageTime;
    const shown = doc.createElement('span');
    shown.setAttribute('aria-hidden', 'true');
    const spoken = doc.createElement('span');
    spoken.className = 'msg-time-full';
    time.replaceChildren(shown, spoken);
    terminalTimes.set(bubble, { time, shown, spoken, terminalTime, addedAt });
    resayTerminalTime(bubble);
}

/** Kept beside the authored body; adoption never replaces the selected text. */
export function syncSavedProjectContext(bubble, projected, originId = '') {
    if (bubble && originId) bubble.dataset.originId = originId;
    if (!bubble || (projected && bubble.dataset.historyId)) return false;
    const prior = bubble.querySelector('.saved-project-context');
    if (!projected) {
        if (!prior) return false;
        prior.remove(); delete bubble.dataset.originProjected;
        return true;
    }
    if (prior) return false;
    const note = bubble.ownerDocument.createElement('div');
    note.className = 'msg-provenance saved-project-context';
    bindProjectChrome(note, () => tr('project.saved_context_note',
        'Saved project context — original request retained here; surrounding history may still need loading.'));
    bubble.insertBefore(note, bubble.querySelector('.message')?.nextSibling || null);
    bubble.dataset.originProjected = '1';
    return true;
}
