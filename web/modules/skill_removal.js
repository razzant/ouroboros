// A removed skill waits for its notice (Settings › Extensions › Skills). Nothing is asked: its row leaves at once, a notice
// says so with `Undo`, and the request goes out as that notice leaves: by its time or its ×, because another act on skills
// begins, or because the page is put away or closed (the request outlives the page). `Undo` sends nothing, the skill was
// there all along. The request names the revision that was removed: another copy installed under the name meanwhile stays. One
// skill waits at a time. A page that dies before the request goes leaves the skill installed; a refusal brings the row back
// with the server's own sentence, and where no answer came the listing says whether it was done.
import { skillSourcesApi } from './api_client.js';
import { fmt } from './i18n.js';
import { skillTitle } from './skill_presentation.js';
import { showToast } from './toast.js';
import { errorWords } from './ui_primitives.js';
import { emitSkillLifecycle } from './utils.js';

/**
 * `repaint()` draws the list again without the skills that are `gone` (or with one that came back), `forget(name)` takes a
 * removed one out of the listing last read, `read()` reads that listing anew and answers its rows (null: it could not), and `land(name)` shows where that skill stands
 * again, or stood, and puts the keyboard there if the notice held it. `foot` holds the notice with `Undo` (style.css); a
 * refusal is the page's own notice, which outlives the window.
 */
export function createSkillRemoval({ repaint, forget, read, land = () => {}, foot = null, api = skillSourcesApi, notify = showToast }) {
    let waiting = null;       // { name, title, shown, notice }: said to be gone, nothing sent
    const sent = new Map();   // name → the request on its way

    function undo(mine) {
        if (waiting !== mine) return;
        waiting = null;
        repaint();
        land(mine.name);
    }

    /** Send what waits; answers when the request has its answer (at once when nothing waits). */
    async function send() {
        const mine = waiting;
        if (!mine) return;
        waiting = null;
        mine.notice?.dispose?.();
        const request = api.uninstallSkill(mine.name, mine.shown);
        sent.set(mine.name, request);
        let refusal = null;
        try { emitSkillLifecycle('uninstall', mine.name, await request); }
        catch (error) { refusal = error; }
        // Another window, or Ouroboros, was first: it is gone, as was asked.
        if (refusal?.body?.code === 'not_installed') refusal = null;
        if (!refusal) forget(mine.name);
        const rows = await read();  // until then the queue last read may still show its job under way
        if (refusal && !refusal.status && rows?.every(({ name }) => name !== mine.name)) refusal = null;  // no answer came, and it is gone
        sent.delete(mine.name);
        repaint();
        if (refusal) notify(fmt('{name}: {error}', { name: mine.title, error: errorWords(refusal).text }), 'danger');
    }

    /** The row leaves and the notice comes. `keyboard`: the press was a key's, so the notice's Undo takes the focus, which
     *  holds the notice until it is left; a pointer finds it by itself. */
    function start(skill, { keyboard = false } = {}) {
        void send();
        const mine = waiting = { name: skill.name, title: skillTitle(skill), shown: skill.content_hash || '' };
        repaint();
        mine.notice = notify(fmt('{name} is removed', { name: mine.title }), 'info', { host: foot,
            action: { label: 'Undo', run: () => undo(mine) },
            gone() {
                const held = keyboard && mine.notice?.contains(document.activeElement);  // its × was a key's press too
                mine.notice = null;
                if (waiting === mine) void send();
                if (held) land(mine.name);
            } });
        if (keyboard) mine.notice?.querySelector?.('.toast-action')?.focus({ preventScroll: true });
    }

    return { start, send,
        /** Is it said to be gone: waiting, or on its way out. */
        gone: (name) => waiting?.name === name || sent.has(name),
        /** Another act on skills begins; one on a skill of this very name comes after its removal has its answer. */
        settled(name) { void send(); return Promise.resolve(sent.get(name)).catch(() => null); } };
}
