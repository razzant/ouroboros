// One room over the chat DOM double with a task and its helpers, fed what the server sends: rows of a history page, the
// carrier of a helper that has none on it, live frames, log events and state bodies (docs/CLIENT_CONTRACT.md §5).
import { createChatInstance } from '../../modules/chat.js';
import { ownLiveActionsEl } from '../../modules/chat_render_batch.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from '../chat_dom_fixture.js';
import { projection, room, work } from '../work_fixture.js';

export const ROOT = 'root-1';
export const at = (second) => new Date(Date.UTC(2026, 11, 26, 9) + second * 1000).toISOString();
export const epoch = (second) => Date.UTC(2026, 11, 26, 9) / 1000 + second;
export const lineage = (id, role = 'reader', parent = ROOT) => ({ delegation_role: 'subagent', subagent_task_id: id,
    parent_task_id: parent, root_task_id: ROOT, subagent_role: role });
const saved = (offset) => ({ chat_id: 1, history_id: `progress:${offset}`, history_position: { source: 'progress', offset } });
/** The task's own row on the page: a helper's carrier comes only under a task the page holds. */
export const rootRow = (second = 0) => ({ role: 'assistant', is_progress: true, narration: true, text: 'The task works', task_id: ROOT,
    ts: at(second), ...saved(second + 1) });
/** A helper's own words as its live frame (`content`) and as their saved row (`text`). */
export const said = (id, text, second, extra = {}) => ({ role: 'assistant', is_progress: true, narration: true, content: text, text,
    task_id: id, ts: at(second), subagent_event: 'progress', task_attempt: 1, ...lineage(id), ...extra });
export const row = (frame, offset) => ({ ...frame, ...saved(offset) });
/** The carrier of a helper no row of the newest page tells of. */
export const carrier = (id, extra = {}, role = 'reader', parent = ROOT) => ({ task_id: id, ts: '', role: 'system', system_type: 'task_evidence',
    text: '', is_progress: false, narration: false, ...lineage(id, role, parent), model: 'claude-opus-5-6', effort_level: 'high', task_attempt: 1,
    executor_route: 'claude=claude-opus-5-6:high', requested_executor_route: { kind: 'agent_session', target_id: 'claude=claude-opus-5-6:high' }, ...extra });
export const UNENDED = { task_phase: 'unfinished' };
export const member = (activity, extra = {}) => ({ activity, transition: 'none', call: '', release: 'self', live: activity === 'working',
    confirmed: true, turn: [], because: [], tails: [], mark: activity === 'working' ? 'moving' : 'still', ...extra });
/** A state body in which the task works with these helpers. */
export function stateOf(states) {
    const activity = { activity_id: ROOT, chat_id: 1, kind: 'managed_task', phase: 'working' };
    return { supervisor_ready: true, active_chat_activities_complete: true, active_chat_activities: [activity],
        ...projection(1, [work(activity, { members: { ids: [ROOT, ...Object.keys(states)], states } })], room('working')) };
}

// The double finds a node by its selector among its direct parts; a card's parts lie deeper.
function deepQueries(t) {
    const query = ElementStub.prototype.querySelector;
    ElementStub.prototype.querySelector = function (selector) {
        const direct = query.call(this, selector);
        if (direct) return direct;
        for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
        return null;
    };
    t.after(() => { ElementStub.prototype.querySelector = query; });
}

/** `page()` answers each history read: its `messages` and, from a server that lists them, `teams`; `tasks` are the stored results;
 *  `answer(url, init)` may answer any request first. */
export function helperRoom(t, page = () => ({ messages: [rootRow()] }), tasks = {}, answer = () => undefined) {
    deepQueries(t);
    const reads = [], handlers = new Map();
    let online = true;
    const emit = (type, frame) => handlers.get(type).forEach((fn) => fn(frame));
    const { prior, mount } = installDom(async (raw, init = {}) => {
        const url = String(raw);
        reads.push(url);
        const own = await answer(url, init);
        if (own) return own;
        if (url.startsWith('/api/chat/history')) {
            const { messages, teams } = page();
            return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, page_cursor: 'page:0', next_cursor: null, has_more: false,
                messages, window: { complete: true, truncated_by: [], ...(teams && { teams }) } }) };
        }
        const task = url.startsWith('/api/tasks/') && tasks[url.slice('/api/tasks/'.length).split('?')[0]];
        return task ? { ok: true, json: async () => task } : { ok: !url.startsWith('/api/tasks/'), status: 404, json: async () => ({ active_direct_turns: [] }) };
    });
    // The room keeps its card records to itself; a test of what a record knows meets them where the room files them.
    let revision = 0, generation = 0, records = null;
    const file = Map.prototype.set;
    Map.prototype.set = function (key, value) {
        if (value?.reviewsHostEl && value.groupId === key) records = this;
        return file.call(this, key, value);
    };
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, [...handlers.get(type) || [], fn]); return () => {}; }, isConnected: () => online, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId: 1, idPrefix: 'chat', mountEl: mount,
    });
    t.after(() => { Map.prototype.set = file; instance.destroy(); restoreDom(prior); });
    const messages = globalThis.document.byId.get('chat-messages');
    const card = (id) => walkCard(messages, id), part = (id, name) => card(id)?.querySelector(`[data-live-${name}]`);
    return {
        card, reads, record: (id) => records?.get(id),
        line: (id) => part(id, 'activity').textContent, lead: (id) => part(id, 'activity').dataset.lead || '',
        title: (id) => part(id, 'title').textContent, chip: (id) => part(id, 'phase').textContent, lineEl: (id) => part(id, 'activity'),
        meta: (id) => part(id, 'meta').innerHTML.replace(/<[^>]*>/g, '').replaceAll('&nbsp;', ' '), facts: (id) => part(id, 'facts').innerHTML,
        open: (id) => part(id, 'disclosure').listeners.get('click')[0]({ detail: 0 }),
        refresh: () => instance.refreshHistory({ revision: ++revision }),
        chat: (frame) => emit('chat', { chat_id: 1, ...frame }),
        // The button that stops this very card, and the helper's card in the place the task's map shows (task_map.js).
        stopOf: (id) => ownLiveActionsEl(records.get(id))?.querySelector('[data-cancel-run]') ?? null,
        shown: (id, on = true) => { card(id).dataset.mapPlace = on ? 'plate' : 'off'; },
        offline: () => { online = false; emit('close', {}); },
        online: () => { online = true; },
        log: (data) => emit('log', { chat_id: 1, data }),
        state: (states) => instance.hydrateStateSnapshot(stateOf(states), Infinity, ++generation),
    };
}
