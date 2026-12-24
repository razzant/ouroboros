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
// An admitted continuation its work holds back: what works meanwhile are the helpers and runs of the earlier attempt.
const NOT_BEGUN = new Set(['earlier_attempt_finishing', 'earlier_runs_finishing']);
const span = (className, words = '') => Object.assign(document.createElement('span'), { className, textContent: words });

/** One feed's ending rows. `onDomWrite` is its stable-viewport seam. */
export function createEndingRows(onDomWrite) {
    const ended = new Map();  // task → how it ended here: its System `row`, its `phase`, its `offer`, the `next` work admitted
    let works = null;  // the census's works by their latest episode; null while nothing current is known
    const ending = (id) => ended.get(id) || ended.set(id, {}).get(id);

    // What the continuation does now: the census's word, else its own ending's in this feed. A continuation that ended
    // and went on in its turn is followed to the last one admitted.
    function present(next) {
        for (const seen = new Set(); ended.get(next)?.next && !seen.has(next); next = ended.get(next).next) seen.add(next);
        const work = works?.get(next), phase = ended.get(next)?.phase;
        if (work?.because?.some((reason) => NOT_BEGUN.has(reason?.code))) return null;
        if (work?.episode?.live && work.confirmed !== false) {
            const { word: text, mark, owner, outcome, tone } = workRowView(work);
            return { phase: outcome || 'working', text, mark, owner, outcome,
                tone: outcomeTone(outcome) || (tone === 'live' ? 'live' : owner ? 'owner' : 'neutral') };  // as its card's (withOwner)
        }
        return phase && { phase, text: taskPresentation(phase).headline, outcome: phase, tone: outcomeTone(phase) };
    }

    function paint(id) {
        const { row, offer, next } = ended.get(id), actions = row?.querySelector('.system-message-actions');
        if (!actions) return;
        const view = continueOfferView({ continuation_offer: offer });
        let end = actions.querySelector('.project-ending-next');
        if (!next && view.kind !== 'offer' && view.kind !== 'retry') { end?.remove(); return; }
        end ||= actions.appendChild(span('project-ending-next'));
        if (!next) {
            paintContinue(end.firstElementChild || end.appendChild(continueControl(id)), view);
            return;
        }
        if (!end.querySelector('.project-ending-continued')) {
            end.replaceChildren(span('project-ending-continued', tr('task.continue.continued', 'Continued')));
        }
        const now = present(next), chip = end.querySelector('.chat-live-phase');
        if (now) paintTaskPhase(chip || end.appendChild(span('')), now);
        else chip?.remove();
    }
    // The row of `id` and every row that says what a continuation does now. A row the page unloaded is let go here too.
    function repaint(id = '') {
        for (const [task, end] of ended) if (task !== id && end.row?.isConnected === false) end.row = null;
        const ids = [...ended.keys()].filter((task) => ended.get(task).row && (task === id || ended.get(task).next));
        if (ids.length) onDomWrite(() => ids.forEach(paint));
    }

    return {
        /** Whether this feed knows `before`, a link of a chain with no row to write on too: a Continue admitted while Main
         *  is covered is then kept for the row that says where the chain stands. */
        has: (before) => ended.has(key(before)),
        /** The host's word that `next` continues `before` (a press here, or the socket). */
        continued(before, next) {
            const id = key(before);
            if (!id || !key(next)) return;
            ending(id).next = key(next);
            repaint(id);
        },
        /** One completion row of this feed, live or replayed; `drawn`: the bubble it made, if it made one. */
        note(msg, drawn) {
            const id = key(msg.task_id), view = continueOfferView(msg), end = ending(id);
            end.phase = msg.completion_notice?.phase || end.phase;
            end.offer = msg.continuation_offer || end.offer;
            if (view.kind === 'successor') end.next = view.successorId;
            if (drawn?.classList?.contains('system')) end.row = drawn;
            repaint(id);
        },
        /** The census now (`episodes`; null while it says nothing current). */
        census(episodes) {
            works = episodes;
            repaint();
        },
    };
}
