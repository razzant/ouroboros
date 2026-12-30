/**
 * The one door from a page to a task's card (docs/DESIGN.md "References and actions").
 *
 * Every place that says "this is that Main task — show me its card" gets its door here, and only this
 * module raises `ouro:open-task`. Main is the default; a run's observed Project room is explicit.
 * app.js lands on the card using around-history when needed, or reports unavailable. The door is inline
 * (`.consciousness-inline-link`, with `.ui-hit-area` for a finger's target).
 */
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { catalogLabel, tr as translate } from './i18n.js';
import { writeTextInPlace } from './selection_lifecycle.js';

const MAIN_CHAT_ID = 1;

/** The door for an identified task and room, or no door. `sourceOnly` keeps keyed markup stable until mounted. */
export function taskReferenceHtml(taskId, chatId = MAIN_CHAT_ID, { sourceOnly = false } = {}) {
    const room = Number(chatId);
    if (!taskId || !Number.isSafeInteger(room) || room < MAIN_CHAT_ID) return '';
    const tr = sourceOnly ? (_code, english) => english : translate;
    // Keep both literal fallbacks beside their controls for the UI control inventory.
    if (room !== MAIN_CHAT_ID) return `<button type="button" class="consciousness-inline-link ui-hit-area" data-open-task="${escapeHtml(taskId)}" data-task-chat="${room}">${escapeHtml(tr('schedule.open_run', 'Open run'))} ↗</button>`;
    return `<button type="button" class="consciousness-inline-link ui-hit-area" data-open-task="${escapeHtml(taskId)}">${escapeHtml(tr('consciousness.open_main', 'Open in Main'))} ↗</button>`;
}

/** A producer-owned door's new words, without replacing its button or target. */
export function sayTaskReferenceAgain(button) {
    if (!button) return;
    const [code, english] = Number(button.dataset.taskChat ?? MAIN_CHAT_ID) === MAIN_CHAT_ID
        ? ['consciousness.open_main', 'Open in Main'] : ['schedule.open_run', 'Open run'];
    // A scoped import of the full door label keeps the arrow where the translator placed it.
    if (!button.hasAttribute('data-i18n-skip')) button.setAttribute('data-i18n-skip', '');
    writeTextInPlace(button, catalogLabel(button, code, english, ' ↗'));
}

/** Open an identified task's card in its room (Main by default): what a door does, for a row that is the door itself.
 *  `opener` is the door pressed: the way back from the room gives it the focus, however long the card's read takes. */
export function openTask(taskId, chatId = MAIN_CHAT_ID, opener = null) {
    const room = Number(chatId);
    if (taskId && Number.isSafeInteger(room) && room >= MAIN_CHAT_ID) window.dispatchEvent(new CustomEvent('ouro:open-task', { detail: { task_id: String(taskId), chat_id: room, opener } }));
}

/** A click handler for a region holding doors: a press on one opens its task. True when it was a door's. */
export function openTaskReference(event) {
    const door = event?.target?.closest?.('[data-open-task]');
    if (!door) return false;
    openTask(door.dataset.openTask, door.dataset.taskChat ?? MAIN_CHAT_ID, door);
    return true;
}
