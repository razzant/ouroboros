/**
 * The rows of a team's fork (docs/DESIGN.md §5 "The subagent map"): one for each member the fork names and, under a team
 * larger than its rows, the last one for everyone else (`More subagents`, its token `+N`). A row says its member's name
 * and, on one line under it, the member's last words with its model at the line's end.
 *
 * A row's box is its name's alone: that line is always one line high, words or none, cut where it ends (style.css), and
 * the model gives way before the words do. So a member talks, stands, ends or changes its model in the row it has: each
 * fact is written into the node that says it and only where it changed (`paint`), a phrase alone into its line and the
 * row's accessible name (`speak`), and no row moves, is made anew or lets go of the keyboard or the pointer over it.
 */
import { front, ROWS } from './task_map_layout.js';
import { memberLine, restTokenHtml, stateOf, teamCounts, tokenHtml, urgentOf } from './task_map_facts.js';
import { paintStatusMark } from './status_mark.js';
import { tr } from './i18n.js';

const ROW = '<span class="task-map-token"></span><span class="task-map-words"><span class="task-map-named"><span class="task-map-name"></span>'
    + '<span class="task-map-tail"></span></span><span class="task-map-line"><span class="task-map-said"></span>'
    + '<span class="task-map-model"></span></span></span><span class="task-map-buds" aria-hidden="true"></span>';
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const say = (el, attr, text) => { if (el.getAttribute(attr) !== text) el.setAttribute(attr, text); };

/** What stands under a member's name: its last words while its mark alone says it works or is plainly done. Any other
 *  state says itself first (a wrap-up moves as work does, Done with warnings shares Done's mark), then why the member
 *  stands, then those words. With no words yet, or none left, the state's word. */
export function rowLine(n) {
    const plain = n.live ? n.view.shape === 'moving' && !n.pausing && !n.ending : stateOf(n.view) === 'done' && n.phase === 'done';
    if (plain) return n.said || n.word;
    const parts = [n.word, n.live ? n.cause : '', n.said].filter(Boolean);
    return parts.filter((part, i) => parts.indexOf(part) === i).join(' · ');
}

/** A row's key: its member's id, `more` for the last row of a larger team, '' for no row. */
export const rowKey = (node) => { const b = node?.closest?.('.task-map-row'); return b?.dataset.member || b?.dataset.kind || ''; };

/** The rows drawn in `el`. */
export function createRows(el) {
    const rows = new Map();   // key → its button and the parts it says
    let T = null;

    function rowOf(key) {
        const had = rows.get(key);
        if (had) return had;
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'task-map-row'; b.dataset.kind = key === 'more' ? 'more' : 'member';
        if (key !== 'more') b.dataset.member = key;
        b.innerHTML = ROW;
        const part = (name) => b.querySelector(`.task-map-${name}`);
        const row = { b, name: part('name'), tail: part('tail'), said: part('said'), model: part('model'), buds: part('buds'), token: '', led: '' };
        rows.set(key, row);
        return row;
    }
    function token(row, html) {
        if (row.token === html) return;
        row.token = html;
        row.b.firstElementChild.outerHTML = html;
    }
    // Buds: the first members of its own team by their marks (status_mark.js paints them, standing at rest too), then how
    // many it leads.
    function buds(row, id) {
        const kids = T.kids(id), n = T.count(id);
        const led = n ? `<span>${'<i class="task-map-bud"></i>'.repeat(Math.min(ROWS, kids.length))}</span>${n}` : '';
        if (row.led !== led) { row.led = led; row.buds.innerHTML = led; }
        const marks = row.buds.querySelectorAll('.task-map-bud');
        front(T, kids).forEach((k, i) => paintStatusMark(marks[i], k.view, { stands: true }));
    }
    function words(row, n) {
        put(row.said, rowLine(n));
        say(row.b, 'aria-label', [n.name, memberLine(n, T, n.said)].filter(Boolean).join(' — '));
    }

    /** Draws `shown`, members of the tree `tree`, `sel` the one read, and `rest` ({ n, members }) the ones More stands for.
     *  True where a row that held the keyboard went. */
    function paint(tree, shown, { sel = '', rest = null } = {}) {
        T = tree;
        const keys = new Set(shown.map((n) => n.id)), held = el.contains(document.activeElement) ? document.activeElement : null;
        if (rest) keys.add('more');
        for (const [key, row] of rows) if (!keys.has(key)) { row.b.remove(); rows.delete(key); }
        for (const n of shown) {
            const row = rowOf(n.id);
            token(row, tokenHtml(n));
            put(row.name, n.tail ? n.name.slice(0, -n.tail.length) : n.name);
            put(row.tail, n.tail);
            put(row.model, n.model);
            buds(row, n.id);
            words(row, n);
            say(row.b, 'aria-pressed', String(n.id === sel));
        }
        if (rest) {
            const row = rowOf('more'), counts = teamCounts(rest.members), more = tr('task.map.more', 'More subagents');
            token(row, restTokenHtml(rest.n, urgentOf(counts)?.view));
            put(row.name, more);
            put(row.said, counts.map((c) => c.words).join(' · '));
            say(row.b, 'aria-label', [`${more}, ${rest.n}`, counts.map((c) => c.words).join(', ')].filter(Boolean).join(' — '));
        }
        let at = el.firstElementChild;
        for (const key of keys) {
            const { b } = rows.get(key);
            if (at === b) at = b.nextElementSibling; else el.insertBefore(b, at);
        }
        // A row put in another place of the team's order loses the keyboard on its way there.
        if (held?.isConnected && held !== document.activeElement) held.focus({ preventScroll: true });
        return Boolean(held) && !held.isConnected;
    }

    return {
        el, paint,
        /** The members' words alone changed: `now(id)` gives a drawn member's facts with the words it says now, or none. */
        speak(now) {
            for (const [key, row] of rows) { const n = key === 'more' ? null : now(key); if (n) words(row, n); }
        },
        get: (key) => rows.get(key)?.b || null,
    };
}
