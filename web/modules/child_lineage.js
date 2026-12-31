/**
 * Who a room's helpers are: each one's parent, role and model as its frames and rows say them (`children`), those a frame
 * said ended (`ended`), the whole team of a parent in the order it was made, and the title a helper's card wears. The
 * cards are chat.js's; this module says which of them a newly learned fact renames.
 *
 * A team is the server's list of it (a newest page's `window.teams`: every member, one without a card here too), then the
 * members this page learned since. An older server lists none, and a team is whom the page learned.
 */
import { subagentIdentityKey, subagentIdentityTitle, subagentTwin, TERMINAL_SUBAGENT_EVENTS } from './chat_activity.js';
import { taskDoneIsTerminal } from './log_events.js';
import { effortFact } from './effort_chip.js';
import { cardExecutorChip, executorChip, keepStickyExecutorChip, requestedExecutor } from './executor_card_facts.js';
import { offerWords } from './helper_words.js';
import { adoptCardAttempt, attemptOf, selectCardAttempt } from './settled_card.js';

const taskKey = (value) => String(value || '').trim();

/** `records` are the room's cards by id; `nest(id, child)` puts a card that stood as a root under its parent; `repaint(cards)`
 *  says the title and the model of those cards again; `regroup(ids)` draws the teams of those parents in their new order. */
export function createChildLineage({ records, nest, repaint, regroup }) {
    const children = new Map();   // child id → { parentId, role, model }; a frame without a model keeps the one known
    const ended = new Set();      // late progress must not revive one of these
    const teams = new Map();      // parent id → its members' ids as the server lists them
    let families = null;          // parent id → the children learned under it, grouped again once one comes or goes
    let renamed = null;           // while a page is learned: the cards it renames

    function setSubagentParent(childId, { parentId = '', role = '', model = '' } = {}) {
        const prev = children.get(childId) || {};
        const next = {
            parentId: parentId || prev.parentId || '',
            role: role || prev.role || '',
            model: taskKey(model) || prev.model || '',
        };
        if (['parentId', 'role', 'model'].every((k) => next[k] === prev[k])) return;
        children.set(childId, next);
        families = null;
        // Lineage reclassifies a root-shaped shell the moment it is learned,
        // whatever the frame that carries it goes on to render.
        if (next.parentId && records.get(childId)?.isSubagent === false) nest(childId, next);
        // Its own card, and those whose title gains or loses a short id with it: its namesakes, of now and of before.
        const names = [prev.parentId ? subagentIdentityKey(prev) : '', subagentIdentityKey(next)];
        const cards = renamed || new Set();
        for (const [id, child] of children) {
            const card = records.get(id);
            if (card?.isSubagent && (id === childId || names[0] !== names[1] && names.includes(subagentIdentityKey(child)))) cards.add(card);
        }
        if (!renamed && cards.size) repaint(cards);
    }

    function registerChild(msg) {  // a refusal names a child id it never admitted (admissionRefusalRow)
        if (String(msg?.delegation_role || '').toLowerCase() !== 'subagent' || msg.system_type === 'subagent_admission_notice') return null;
        const parentId = taskKey(msg.parent_task_id);
        const childId = taskKey(msg.subagent_task_id || msg.task_id);
        if (!parentId || !childId || parentId === childId) return null;
        const role = taskKey(msg.subagent_role);
        setSubagentParent(childId, { parentId, role, model: msg.model });
        return { childId, parentId, role };
    }

    function learnSubagentLineage(msg) {
        const child = registerChild(msg);
        if (!child) return '';
        const event = String(msg.subagent_event || '').toLowerCase();
        const replayTerminal = msg.task_terminal_status && taskDoneIsTerminal(msg);
        if (replayTerminal || TERMINAL_SUBAGENT_EVENTS.has(event)) ended.add(child.childId);
        return child.childId;
    }

    /** A page of history, before any of its rows is drawn: the teams it lists, then everyone its rows name. The cards that
     *  stand here are said again once, when all are known, and those the page makes are made under their whole team. */
    function learnPage(rows, listed) {
        const moved = Object.entries(listed || {}).filter(([parentId, ids]) => String(teams.get(parentId)) !== String(ids));
        for (const [parentId, ids] of moved) teams.set(parentId, ids);
        if (moved.length) regroup(moved.map(([parentId]) => parentId));
        renamed = new Set();
        try { rows.forEach(learnSubagentLineage); } finally {
            const cards = renamed;
            renamed = null;
            if (cards.size) repaint(cards);
        }
    }

    /** The ids of `parentId`'s own team, in the order it was made. */
    function teamOf(parentId) {
        if (!families) {
            families = new Map();
            for (const [id, child] of children) {
                if (!families.has(child.parentId)) families.set(child.parentId, []);
                families.get(child.parentId).push(id);
            }
        }
        const listed = teams.get(parentId) || [], learned = families.get(parentId) || [];
        if (!listed.length) return learned;
        const known = new Set(listed);
        return [...listed, ...learned.filter((id) => !known.has(id))];
    }

    // A child's title is its lineage identity plus, for twins (one displayed identity under
    // one parent), the short id; re-projected on every title write and lineage change
    // (terminal children too).
    function childTitle(record) {
        const twin = subagentTwin(children, record.groupId);
        return subagentIdentityTitle(children.get(record.groupId))
            + (twin ? ` (${record.groupId.slice(0, 8)})` : '');
    }

    function forget(id) {
        for (const facts of [children, ended, teams]) facts.delete(id);
        families = null;
    }

    return { children, ended, registerChild, learnSubagentLineage, learnPage, teamOf, childTitle, forget };
}

/**
 * A helper that no row of a newest page tells of, as the server's carrier for it does (`task_evidence`, CLIENT_CONTRACT §5):
 * its attempt, who carries it out and the last words it saved. How it ended goes the way of every replayed ending
 * (settled_card.js), and what only a receipt proves of its run stays in its result. `order` is the read that brought it
 * (api_client.js `readOrder`).
 */
export function tellQuietHelper(record, row, order) {
    const attempt = attemptOf(row, true);
    if (!adoptCardAttempt(record, attempt, order)) selectCardAttempt(record, attempt, order);
    record.requestedExecutor = requestedExecutor(row) || record.requestedExecutor;
    const { task_terminal_status: ended, outcome_axes: _ending, ...work } = row, sent = executorChip(work, record.requestedExecutor);
    if (ended && sent?.dispatchTitle) sent.dispatchTitle.receipt = false;  // none is due any more
    record.executorChip = cardExecutorChip(record, keepStickyExecutorChip(record.executorChip, sent) ? null : sent);
    record.effort = effortFact(row) || record.effort;
    offerWords(record, { text: row.last_line, at: row.last_line_at, attempt, saved: true });
}
