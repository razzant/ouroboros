// Pin and Unpin of a Project (docs/DESIGN.md "Navigation"), asked in its row's menu or by the row's own glyph.
//
// `save(project, pinned)` asks the registry for the state its label named, so one shown before another window changed the
// pin never flips it back. While that save is on its way the row and its menu say so (`saving(id)`) and the Project takes
// no second one; neither predicts the answer: the row moves only once the registry has confirmed it. A save that failed
// says so and leaves the row as it was, for the owner to press again.
//
// The page makes this before the list that offers it, so what it works on is asked at a press: `nav` (projects_nav.js),
// `rows` (the feed's) and `snapshots` (the state reader). `paint` draws the list with the save on its way, `repaint` the
// rows as the answer left them, `refresh` reads the state again.
import { apiClient } from './api_client.js';
import { fmt } from './i18n.js';
import { showToast } from './toast.js';

export function createProjectPin({ sidebar, nav, rows, snapshots, paint, repaint, refresh, api = apiClient, notice = showToast }) {
    const onTheWay = new Set();

    async function save(project, pinned) {
        if (onTheWay.has(project.id)) return;
        onTheWay.add(project.id);
        const focused = document.activeElement;
        try {
            paint();
            const { project: saved } = await api.projectUpdate(project.id, { pinned });
            if (saved?.id !== project.id || saved.pinned !== pinned) throw new Error('Pin state was not confirmed');
            // Pre-response reads cannot overwrite this confirmation. The next forced
            // read shares the existing sequencer; only pinned is merged into the summary.
            snapshots().retire();
            const row = rows().find((each) => each.id === project.id);
            if (row) row.pinned = saved.pinned;
            nav().noteChange(project.id, { pinned: saved.pinned });  // a row beyond the feed too, newest now
            repaint();
            keepInSight(focused, project.id);
        } catch (err) {
            notice(fmt('Could not save project pin: {error}', { error: err?.body?.error || err.message }), 'error');
        } finally {
            onTheWay.delete(project.id);
            paint();
            refresh();
        }
    }

    // The keyboard's row has moved in the list: it is brought back into view, clear of a short window's pinned head.
    function keepInSight(focused, id) {
        let keyboard = false;
        try { keyboard = focused?.matches(':focus-visible') === true; } catch { /* older selector support */ }
        if (!keyboard || focused !== document.activeElement || !focused?.isConnected
            || focused.closest('.nav-project-item')?.dataset.navProjectId !== id) return;
        focused.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        const head = sidebar.querySelector('.sidebar-head');
        if (!head || getComputedStyle(head).position !== 'sticky') return;
        const overlap = head.getBoundingClientRect().bottom - focused.getBoundingClientRect().top;
        if (overlap > 0) sidebar.scrollTop -= overlap;
    }

    return { save, saving: (id) => onTheWay.has(id) };
}
