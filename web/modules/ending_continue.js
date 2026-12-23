/**
 * What a Project work that ended before its result offers on its own System row in Main (docs/DESIGN.md "Project
 * completion mirror"): Continue while the server offers it and, once the work went on, `Continued` with the
 * continuation's present state. The row's outcome, time and cause are history, and nothing here rewrites them.
 *
 * Every fact is one the page already holds: the offer a row states, live and replayed alike, an admission a press or
 * the socket announces, the census, and the endings drawn in this feed. `Continued` proves an admission, never a start:
 * with no fresh state it stands alone beside the row's Project reference.
 */
import { tr } from './i18n.js';
import { taskPresentation } from './log_events.js';
import { continueControl, continueOfferView, paintContinue } from './task_continue.js';
import { outcomeTone, paintTaskPhase } from './task_phase_chip.js';
import { workRowView } from './work_status.js';

const key = (value) => String(value || '').trim();

/** One feed's ending rows. `onDomWrite` is its stable-viewport seam. */
export function createEndingRows({ feed, onDomWrite = (write) => write() }) {
    const rows = new Map();  // task → its System ending row here
    const offers = new Map();  // task → the offer its newest row states
    const successors = new Map();  // task → the work admitted to continue it
    const endings = new Map();  // task → the phase its own ending row says
    let works = null;  // the census's works by their latest episode; null while nothing current is known

    // A continuation can itself have ended and gone on: the last one admitted is the present.
    function latest(id) {
        const seen = new Set([id]);
        let next = successors.get(id);
        while (next && !seen.has(next)) {
            seen.add(next);
            if (!successors.has(next)) return next;
            next = successors.get(next);
        }
        return '';
    }
    function presentOf(id) {
        const next = latest(id), work = works?.get(next);
        if (work?.episode?.live && work.confirmed !== false) {
            const view = workRowView(work);
            return { phase: view.outcome || 'working', text: view.word, mark: view.mark, owner: view.owner, outcome: view.outcome,
                tone: outcomeTone(view.outcome) || (view.owner ? 'owner' : view.tone === 'live' ? 'live' : 'neutral') };
        }
        const phase = endings.get(next);
        return phase ? { phase, text: taskPresentation(phase).headline, outcome: phase, tone: outcomeTone(phase) } : null;
    }

    function slot(row) {
        const actions = row.querySelector('.system-message-actions');
        const own = actions?.querySelector('.project-ending-next');
        if (own || !actions) return own || null;
        const node = document.createElement('span');
        node.className = 'project-ending-next';
        return actions.appendChild(node);
    }
    function paint(id) {
        const row = rows.get(id);
        if (!row?.isConnected) return rows.delete(id) && false;
        const went = successors.has(id), view = went ? { kind: 'successor' } : continueOfferView({ continuation_offer: offers.get(id) });
        const shown = ['offer', 'retry', 'successor'].includes(view.kind);
        const next = shown ? slot(row) : row.querySelector('.project-ending-next');
        if (!next) return false;
        if (!shown) return void next.remove() || true;
        let word = next.querySelector('.project-ending-continued');
        if (!went) {
            const button = next.querySelector('[data-continue-task]') || continueControl(id);
            paintContinue(button, view, (successorId) => continued(id, successorId));
            if (button.parentNode !== next) next.replaceChildren(button);
            return true;
        }
        if (!word) {
            word = document.createElement('span');
            word.className = 'project-ending-continued';
            next.replaceChildren(word);
        }
        const said = tr('task.continue.continued', 'Continued');
        if (word.textContent !== said) word.textContent = said;
        const present = presentOf(id), chip = next.querySelector('.chat-live-phase');
        if (present) paintTaskPhase(chip || next.appendChild(document.createElement('span')), present);
        else chip?.remove();
        return true;
    }
    const repaint = (ids) => ids.length > 0 && onDomWrite(() => ids.map(paint).some(Boolean));

    /** The host's word that `next` continues `before` (a press here, the socket, a row's own offer). */
    function continued(before, next) {
        const id = key(before), successor = key(next);
        if (!id || !successor || id === successor || successors.get(id) === successor) return;
        successors.set(id, successor);
        repaint([...rows.keys()].filter((task) => task === id || successors.has(task)));
    }
    feed?.addEventListener?.('ouro:task-continued', (event) => continued(event?.detail?.taskId, event?.detail?.successorId));

    /** One completion row of this feed, live or replayed: how that work ended, and what its attempt offers now. */
    function note(msg, drawn) {
        const id = key(msg?.task_id);
        if (!id) return;
        const phase = key(msg.completion_notice?.phase), offer = msg.continuation_offer;
        if (phase) endings.set(id, phase);
        if (offer) offers.set(id, offer);
        const row = drawn?.classList ? drawn : rows.get(id)?.isConnected ? rows.get(id) : msg.delivery_id
            && [...feed.querySelectorAll('.chat-bubble.system')].find((node) => node.dataset.deliveryId === msg.delivery_id);
        if (row?.classList?.contains('system')) rows.set(id, row);
        const admitted = continueOfferView({ continuation_offer: offer });
        if (admitted.kind === 'successor') successors.set(id, admitted.successorId);
        repaint([...rows.keys()].filter((task) => task === id || successors.has(task)));
    }

    /** The census now (`episodes`, null while it says nothing current): the present state beside `Continued`. */
    function census(episodes) {
        works = episodes;
        repaint([...rows.keys()].filter((task) => successors.has(task)));
    }

    return { census, continued, note, shows: (id) => rows.get(key(id))?.isConnected === true };
}
