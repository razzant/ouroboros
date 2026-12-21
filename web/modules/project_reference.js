/**
 * The one way the UI points at a Project (docs/DESIGN.md "References and actions").
 *
 * Every place that says "this belongs to that Project — take me there" gets its
 * control here, and only this module raises `ouro:open-project`. Callers choose a
 * LAYOUT, one of two forms; they never write a label, a glyph or a class name,
 * because that freedom is how one intent came to be drawn several ways while each
 * call still "reused the shared chip".
 *
 *   inline  the capsule wherever content points at a Project: under a message or a
 *           System row, at the end of a routing receipt, in a mirrored question's voice line
 *   footer  the capsule that leads a work portal's action row (a task card bound to a Project)
 */
import { AWAY_ICON, PAGE_ICONS } from './page_icons.js';
import { fmt, tr } from './i18n.js';
import { writeTextInPlace } from './selection_lifecycle.js';

// Two forms only: anything else a caller names is the inline capsule. The arrow alone says "opens". The capsule
// keeps a finger's target wherever its row makes it shorter (a question's 28px voice line, a portal's action row):
// `.ui-hit-area`.
const LAYOUT_CLASS = { inline: 'chat-quiz-project ui-hit-area', footer: 'chat-live-bound-pointer ui-hit-area' };

// What a press opens, per mounted reference: a name that arrives later reaches the payload too, as does the row a
// completion copy's door learns later (`openAnswerAt`).
const targets = new WeakMap(), doors = new WeakMap();
// The title a reference stands beside (a work portal's own title), per mounted reference.
const besides = new WeakMap();

// A row that was never named carries its minted id as the name. Only that shape is a non-name:
// an owner's own `blog` has the id `blog` too, and it IS the name.
const MINTED_ID = /^proj_[0-9a-f]+$/;
function displayName(project) {
    const name = String(project?.name || '').trim();
    return name && !(name === String(project?.id || '') && MINTED_ID.test(name)) ? name : tr('project.reference.generic', 'Project');
}

// Beside a title that already says the Project's name, the capsule shows `Project` rather than that name a second
// time (owner 26.10, B: a work portal named like its Project); a differently named Project keeps its name there.
const words = (text) => String(text || '').replace(/\s+/g, ' ').trim().toLocaleLowerCase();
function shownName(node, name) {
    const beside = words(besides.get(node)?.textContent);
    return beside && beside === words(name) ? tr('project.reference.generic', 'Project') : name;
}

/** One name for the tooltip and the accessible name, so they cannot disagree; the visible text is that name, or
 *  `Project` beside a title that already says it. Without `project` it names the reference again from its own
 *  target: what the owner of the title beside it calls after renaming that title. */
export function nameProjectReference(node, project = targets.get(node), retained) {
    const name = displayName(project);
    const target = targets.get(node);
    if (target && target !== project && project?.name) target.name = project.name;
    const label = node.querySelector('.chat-live-project-name');
    const shown = shownName(node, name);
    if (label) writeTextInPlace(label, shown, retained);
    const spoken = fmt(node.dataset.opensQuestion ? 'Open this question in {name}' : node.dataset.opensAnswer ? 'Open this answer in {name}'
        : node.dataset.opensWork ? 'Open this work in {name}' : 'Open project {name}', { name });
    if (node.title !== spoken) node.title = spoken;
    if (node.getAttribute?.('aria-label') !== spoken) node.setAttribute('aria-label', spoken);
    return node;
}

/** A locale repaint says each mounted reference again from the same target and door. */
export function resayProjectReferences(root, retained) {
    for (const node of root.querySelectorAll('[data-intent="open-project"]')) {
        if (targets.has(node)) nameProjectReference(node, undefined, retained);
    }
}

/** `beside` is the title element the reference stands next to, if any; the reference holds no watch on it.
 *  `answer` is a Main completion copy's door (DESIGN "Project completion mirror"): `{ address, taskId, shown }`, the
 *  answer's saved row in that Project when known, the work it ended, and whether the copy shows that answer. */
export function projectReference(project, { layout = 'inline', taskId = '', quizId = '', beside = null, answer = null } = {}) {
    const target = { ...(project || {}) };
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `chat-live-project-card-btn ${LAYOUT_CLASS[layout] || LAYOUT_CLASS.inline}`;
    btn.dataset.intent = 'open-project';
    if (quizId) btn.dataset.opensQuestion = '1';
    else if (answer?.address) btn.dataset.opensAnswer = '1';
    else if (answer?.taskId) btn.dataset.opensWork = '1';
    const door = answer && (answer.address || answer.taskId)
        ? { answer: { address: String(answer.address || ''), task_id: String(answer.taskId || ''), shown: answer.shown === true } } : {};
    const icon = document.createElement('span');
    icon.className = 'chat-live-project-icon';
    icon.setAttribute('aria-hidden', 'true');
    icon.innerHTML = PAGE_ICONS.projects;
    const nameEl = document.createElement('span');
    nameEl.className = 'chat-live-project-name';
    const statusEl = document.createElement('span');
    statusEl.className = 'chat-live-project-status';
    statusEl.setAttribute('aria-hidden', 'true');
    statusEl.innerHTML = AWAY_ICON;
    btn.append(icon, nameEl, statusEl);
    targets.set(btn, target);
    doors.set(btn, door);
    if (beside) besides.set(btn, beside);
    nameProjectReference(btn, target);
    // A press with a pointer (a click's detail counts it; a key's click has none) opens the room quietly.
    btn.addEventListener('click', (event) => window.dispatchEvent(new CustomEvent('ouro:open-project', {
        detail: { project: { ...target }, task_id: String(taskId || ''), quiz_id: String(quizId || ''),
            pointer: event.detail > 0, ...door },
    })));
    return btn;
}

/** A Main completion copy mounted before its answer's row was known (DESIGN "Project completion mirror"): a later
 *  authoritative read that names the row makes its door open that answer, in place and by that name (chat.js). An
 *  unknown address takes no known one away. */
export function openAnswerAt(bubble, address) {
    const btn = address ? bubble?.querySelector?.('[data-intent="open-project"]') : null;
    const answer = btn && doors.get(btn)?.answer;
    if (!answer || answer.address === address) return false;
    answer.address = String(address);
    delete btn.dataset.opensWork;
    btn.dataset.opensAnswer = '1';
    nameProjectReference(btn);
    return true;
}
