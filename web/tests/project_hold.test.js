import test from 'node:test';
import assert from 'node:assert/strict';
import { computeHydratedDirectActivities } from '../modules/chat_activity.js';
import { IDLE_SUMMARY, pictureOwner, summarizeRoom } from '../modules/project_activity.js';
import { tr } from '../modules/i18n.js';
import { markView, paintStatusMark } from '../modules/status_mark.js';
import { censusTaskPhase, desiredLiveCardPhase, setHistoricalUnavailable, setLiveCardPhase, syncParkedPhase } from '../modules/task_phase_chip.js';
import { emptyWorkState, roomStatusView, workRowView } from '../modules/work_status.js';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { ElementStub, TextStub } from './chat_dom_fixture.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { projection, room, work } from './work_fixture.js';

// A chip as the page has it: the shared status mark first, its words one text node beside it.
const chipDoc = { createElement: (tag) => new ElementStub(tag, chipDoc), createTextNode: (data) => new TextStub(data) };
const markOf = (chip) => {
    const mark = chip.firstElementChild;
    return mark && !mark.hidden ? `${mark.dataset.shape}/${mark.dataset.hue}` : 'none';
};

const hold = { label: 'Waiting for Project verification', reason: 'project_routing_fence_lookup_failed', detail: 'Authority is unreadable.' };
const held = { activity_id: 'same-id', chat_id: 7, kind: 'managed_task', phase: 'queued', project_admission_hold: hold };
// The server classifies a Project or task-scope hold as a wait whose reason is the hold's own label.
const heldWork = (row, label = hold.label) => work(row, { activity: 'waiting',
    because: [{ code: 'project_admission', text: label }] });
const inRoom = (activity, extra = {}) => ({ ...emptyWorkState(), room: room(activity, extra) });

test('a known non-Project wait keeps its scope label, on its row: the header says Waiting', () => {
    const scopeHold = { ...hold, label: 'Waiting for task scope verification' };
    const row = { ...held, chat_id: 1, project_admission_hold: scopeHold };
    assert.equal(roomStatusView(inRoom('waiting')).text, 'Waiting');
    assert.deepEqual([workRowView(heldWork(row, scopeHold.label)).word, workRowView(heldWork(row, scopeHold.label)).secondary],
        ['Waiting', scopeHold.label]);
});

test('a held task is stationary in Chat and the sidebar, its label beside the word', () => {
    assert.deepEqual(roomStatusView(inRoom('waiting')),
        { kind: 'online', text: 'Waiting', tone: 'held', mark: 'still', owner: false, amber: '' });
    const sidebar = summarizeRoom({ ...room('waiting'), works: ['same-id'] }, [heldWork(held)]);
    // The row's second line (owner 12.11, fifth round) carries the work's line, its own name and its focus.
    assert.deepEqual(sidebar, { mark: 'still', owner: false, word: 'Waiting', note: '', line: hold.label, name: '', focus: '',
        label: `Waiting · ${hold.label}` });
});

for (const [activity, extra, text, kind, mark, tone] of [
    ['working', { transition: 'pausing' }, 'Pausing…', 'thinking', 'moving', 'held'],
    ['paused', {}, 'Paused', 'online', 'pause', 'held'],
    ['unknown', {}, 'Activity unconfirmed', 'online', 'ring', 'unknown'],
    ['waiting', {}, 'Waiting', 'online', 'still', 'held'],
]) {
    test(`a held task's room says ${text}; a card's hold never sets the header`, () => {
        const view = roomStatusView(inRoom(activity, extra));
        assert.deepEqual([view.kind, view.text, view.tone, view.mark], [kind, text, tone, mark]);
        // Same-id recovery: the server's room works again.
        assert.equal(roomStatusView(inRoom('working')).text, 'Working');
    });
}

test('same-ID recovery clears the hold on its row; independent work and a pause remain truthful', () => {
    const activities = computeHydratedDirectActivities(new Map(), [held], 7);
    const recovered = computeHydratedDirectActivities(activities, [{ ...held, phase: 'working', project_admission_hold: undefined }], 7);
    assert.equal(recovered.get('same-id').project_admission_hold, undefined);
    assert.equal(roomStatusView(inRoom('working')).text, 'Working');
    const sibling = { ...held, activity_id: 'sibling', phase: 'working', project_admission_hold: undefined };
    const mixed = summarizeRoom({ ...room('working'), works: ['sibling', 'same-id'] }, [work(sibling), heldWork(held)]);
    assert.equal(mixed.mark, 'moving');
    // One room word: a budget pause, the owner's Pause and a Restart hold all read Paused; the row says which.
    assert.equal(roomStatusView(inRoom('paused')).text, 'Paused');
});

test('the census phase (a Main portal\'s chip source) keeps a budget pause beside the Project wait, as the sidebar does', () => {
    const paused = { ...held, phase: 'budget_paused' };
    // The chip says the pause's word; the Project wait is the line beside it.
    assert.deepEqual([censusTaskPhase(paused, null).text, censusTaskPhase(paused, null).secondary], ['Paused', hold.label]);
    assert.equal(censusTaskPhase(paused, null).mark, 'pause');
    const pausing = censusTaskPhase({ ...held, phase: 'budget_pausing' }, null);
    assert.deepEqual([pausing.text, pausing.secondary], ['Pausing…', hold.label]);
    assert.equal(pausing.mark, 'moving');
    assert.equal(censusTaskPhase({ ...paused, finishing_reviews: true }, null).secondary, `${hold.label} · Review work finishing`);
    assert.equal(censusTaskPhase(held, null).text, hold.label);
    assert.deepEqual([censusTaskPhase(held, null).mark, censusTaskPhase(held, null).tone], ['still', 'neutral']);
    assert.equal(censusTaskPhase(paused, { status: 'cancelled' }).text, 'Stopped');
});

test('a held card with retained progress waits statically; Stop, terminal and same-ID recovery outrank it', () => {
    const card = { finished: false, isSubagent: false, root: { dataset: {} },
        phaseEl: new ElementStub('span', chipDoc),
        phaseSecondaryEl: { hidden: true, textContent: '', isConnected: true } };
    setLiveCardPhase(card, 'working', 'Working', 'chat-live-phase working');  // replayed progress
    assert.equal(markOf(card.phaseEl), 'moving/ink');
    assert.equal(setHistoricalUnavailable(card, false, hold.label), true);  // census restore
    assert.equal(card.phaseEl.textContent, hold.label);
    assert.equal(card.phaseEl.className, 'chat-live-phase warn');
    // A hold goes on by itself: neutral and still, never the owner's amber, nothing that moves.
    assert.deepEqual([markOf(card.phaseEl), card.phaseEl.dataset.chipTone], ['still/ink', 'neutral']);
    assert.equal(card.phaseEl.dataset.phase, 'working');  // still unfinished, never a terminal phase
    assert.equal(setHistoricalUnavailable(card, false), false);  // no census fact: the hold stays
    assert.equal(desiredLiveCardPhase({ ...card, cancelPendingPolicy: 'immediate' }).text, 'Cancelling…');
    assert.equal(desiredLiveCardPhase({ ...card, finished: true }, 'error').phase, 'error');
    assert.equal(setHistoricalUnavailable(card, false, ''), true);  // same-ID recovery
    assert.equal(card.phaseEl.textContent, 'Working');
    assert.deepEqual([markOf(card.phaseEl), card.phaseEl.dataset.chipTone], ['moving/ink', 'live']);
});


for (const [parkedPhase, phase, label, mark] of [
    ['budget_paused', 'paused', 'Paused', 'pause/ink'], ['unknown', 'unknown', 'Activity unconfirmed', 'ring/ink'],
]) {
    for (const releaseFirst of ['Project', 'parked']) {
        test(`Project hold and ${parkedPhase} recover independently (${releaseFirst} first)`, () => {
            const card = { finished: false, root: { dataset: {} }, phaseEl: new ElementStub('span', chipDoc) };
            setLiveCardPhase(card, 'working', 'Working', 'chat-live-phase working');
            assert.equal(markOf(card.phaseEl), 'moving/ink');
            syncParkedPhase(card, parkedPhase);
            setHistoricalUnavailable(card, false, hold);
            assert.equal(card.parkedPhase, parkedPhase);
            assert.equal(card.projectHold, hold.label);
            assert.equal(card.projectHoldDetail, hold.detail);
            assert.equal(card.phaseEl.dataset.phase, phase);
            assert.ok(card.phaseEl.textContent.includes(label), 'the parked fact remains visible');
            assert.equal(markOf(card.phaseEl), mark);

            if (releaseFirst === 'Project') {
                setHistoricalUnavailable(card, false, {});
                assert.equal(card.projectHold, '');
                assert.equal(card.projectHoldDetail, '');
                assert.equal(card.parkedPhase, parkedPhase, 'Project recovery cannot release another hold');
                assert.equal(card.phaseEl.dataset.phase, phase);
                assert.equal(card.phaseEl.textContent, label);
                assert.equal(markOf(card.phaseEl), mark, 'the remaining parked phase keeps its own mark');
                syncParkedPhase(card, 'working');
            } else {
                syncParkedPhase(card, 'working');
                assert.equal(card.parkedPhase, '');
                assert.equal(card.projectHold, hold.label, 'a positive task phase cannot clear the Project hold');
                assert.equal(card.phaseEl.textContent, hold.label);
                assert.equal(card.phaseEl.className, 'chat-live-phase warn');
                assert.equal(markOf(card.phaseEl), 'still/ink', 'the remaining Project hold stays still');
                setHistoricalUnavailable(card, false, {});
            }
            assert.equal(card.parkedPhase, '');
            assert.equal(card.projectHold, '');
            assert.equal(card.phaseEl.dataset.phase, 'working');
            assert.equal(card.phaseEl.textContent, 'Working');
            assert.equal(card.phaseEl.className, 'chat-live-phase working');
            assert.equal(markOf(card.phaseEl), 'moving/ink', 'clearing both causes restores real activity');
        });
    }
}

test('nested wait keeps the host cause as text and clears it only on a recovery fact', () => {
    const card = { isSubagent: true };
    setHistoricalUnavailable(card, false, hold);
    assert.equal(card.projectHoldDetail, hold.detail);
    assert.equal(card.projectHold, hold.label);
    setHistoricalUnavailable(card, false);
    assert.equal(card.projectHoldDetail, hold.detail);
    const unconfirmed = { label: 'Waiting for previous run verification', reason: 'project_dispatch_unconfirmed',
        detail: 'The previous run cannot be confirmed; automatic recovery is not authorized.' };
    setHistoricalUnavailable(card, false, unconfirmed);
    assert.equal(desiredLiveCardPhase(card).text, unconfirmed.label);
    assert.equal(card.projectHoldDetail, unconfirmed.detail);
    setHistoricalUnavailable(card, false, {});
    assert.equal(card.projectHoldDetail, '');
    assert.equal(desiredLiveCardPhase(card).text, 'Activity unconfirmed', 'releasing a hold does not show the child working');
    syncParkedPhase(card, 'working');
    assert.equal(desiredLiveCardPhase(card).text, 'Working', 'a positive observation of this child shows it working');
});

test('held children never vote on the room: the server room speaks whatever the cards hold', () => {
    const child = { groupId: 'child', isSubagent: true, root: { isConnected: true }, projectHold: hold.label };
    const state = (activity) => ({ ...inRoom(activity), works: [] });
    assert.equal(roomStatusView(state('waiting')).text, 'Waiting');
    assert.equal(roomStatusView(state('working')).text, 'Working', 'a held child under working work');
    assert.equal(child.projectHold, hold.label, 'its hold stays its own card\'s fact');
});

// `unconfirmed`: the work's member view names the child as unknown (its receipt cannot be read), so the recorded hold
// speaks while connected; the client's own park on a lost connection still outranks it until a fresh queue read.
async function childQueueHydration({ unconfirmed = false } = {}) {
    const { createChatInstance } = await import('../modules/chat.js');
    const { installDom, restoreDom, walkCard } = await import('./chat_dom_fixture.js');
    const settle = () => new Promise(resolve => setImmediate(resolve));
    let queue = { pending: [], running: [{ id: 'child', task: { project_admission_hold: {} } }] };
    let connected = true;
    let detailStatus = 'running';
    const reads = [];
    let queueReads = 0;
    const { prior, mount } = installDom(async url => {
        url = String(url);
        if (url === '/api/tasks?queue_only=1') { queueReads += 1; return { ok: true, json: async () => ({ queue }) }; }
        if (url.startsWith('/api/tasks/')) {
            reads.push(url);
            return { ok: true, json: async () => ({ task_id: url.split('/').at(-1), status: detailStatus }) };
        }
        return { ok: true, json: async () => url.startsWith('/api/chat/history')
            ? { messages: [] } : { active_direct_turns: [] } };
    });
    const handlers = socketListeners();
    const ws = { on: handlers.on,
        isConnected: () => connected, send() {} };
    let instance;
    try {
        instance = createChatInstance({ ws, state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
            updateUnreadBadge() {}, stateSnapshots: { gate: async () => ({}), isCurrent: () => true, apply() {} },
            chatId: 7, idPrefix: 'chat', mountEl: mount, asPanel: true });
        await instance.refreshHistory({ revision: 1 });
        const frame = (id, fields = {}) => handlers.get('chat')({ chat_id: 7, role: 'assistant', is_progress: true,
            task_id: id, content: 'Inspecting sources', ts: '2026-09-30T10:00:00Z', ...fields });
        frame('same-id');
        if (!unconfirmed) {
            // Exercise the actual room census writer that reads the hold, not the spelling of its call.
            const chip = walkCard(globalThis.document.byId.get('chat-messages'), 'same-id').querySelector('[data-live-phase]');
            instance.hydrateStateSnapshot({ active_chat_activities: [held], supervisor_ready: true });
            assert.deepEqual([chip.textContent, markOf(chip)], [hold.label, 'still/ink']);
            instance.hydrateStateSnapshot({ active_chat_activities: [{ ...held, phase: 'working', project_admission_hold: {} }],
                supervisor_ready: true });
            assert.deepEqual([chip.textContent, markOf(chip)], ['Working', 'moving/ink']);
        }
        const childFrame = id => frame(id, { delegation_role: 'subagent', subagent_event: 'scheduled',
            subagent_task_id: id, parent_task_id: 'same-id', root_task_id: 'same-id', subagent_role: 'reader' });
        childFrame('child');
        // Work membership names all queued and running children, unlike the root census.
        const members = () => ['same-id', ...[...queue.pending, ...queue.running].map(row => row.id)];
        const snapshot = () => instance.hydrateStateSnapshot({ active_chat_activities: [held],
            active_chat_activities_complete: true, supervisor_ready: true,
            ...projection(7, [{ ...heldWork(held), members: { ids: members(), ...(unconfirmed ? { states: members().includes('child') ? { child: {
                activity: 'unknown', confirmed: false, transition: 'none', mark: 'ring', because: [], tails: [], turn: [] } } : {} } : {}) } }],
            room('waiting')) });
        const status = () => globalThis.document.byId.get('chat-status').textContent;
        snapshot(); await settle();
        assert.equal(status(), 'Waiting', 'the room says what the server says');
        queue.pending = queue.running.splice(0);
        queue.pending[0].task.project_admission_hold = hold;
        snapshot();
        assert.equal(status(), 'Waiting', 'the snapshot finishes before its queue read');
        await settle();
        assert.equal(status(), 'Waiting', 'the child\'s queue read paints its card, never the room\'s header');
        const messages = globalThis.document.byId.get('chat-messages');
        const child = walkCard(messages, 'child');
        assert.equal(child.querySelector('[data-live-phase]').textContent, hold.label);
        connected = false; handlers.get('close')();
        snapshot(); await settle();
        assert.equal(child.querySelector('[data-live-phase]').textContent, 'Activity unconfirmed');
        assert.equal(markOf(child.querySelector('[data-live-phase]')), 'ring/ink');
        connected = true;
        snapshot(); await settle();
        assert.equal(child.querySelector('[data-live-phase]').textContent, hold.label,
            'a fresh child queue read restores its own hold after reconnect');
        assert.equal(markOf(child.querySelector('[data-live-phase]')), 'still/ink');
        if (unconfirmed) return;
        const before = queueReads;
        instance.page.dataset.covered = '';  // a place lies over the room (room_retire.js `cover`), which goes on living
        snapshot(); await settle();
        assert.equal(queueReads, before, 'a covered room asks for no queue');
        delete instance.page.dataset.covered;
        snapshot(); await settle();
        assert.equal(queueReads, before + 1, 'the next ordinary read catches up');
        queue.pending[0].task.project_admission_hold = {};
        snapshot(); await settle();
        assert.equal(child.querySelector('[data-live-phase]').textContent, 'Activity unconfirmed');
        assert.deepEqual([markOf(child.querySelector('[data-live-phase]')),
            child.querySelector('[data-live-phase]').dataset.chipTone], ['ring/ink', 'neutral']);
        queue.pending[0].task.project_admission_hold = hold;
        snapshot(); await settle();
        const heldRow = queue.pending[0];
        queue.pending = [{ id: 'child' }];
        snapshot(); await settle();
        assert.equal(child.querySelector('[data-live-phase]').textContent, hold.label);
        assert.equal(reads.filter(url => url === '/api/tasks/child').length, 0);
        queue.pending = [heldRow];
        frame('working-sibling');
        assert.equal(status(), 'Waiting', 'a card the projection does not list never sets the header');
        handlers.get('log')({ chat_id: 7, data: { type: 'task_done', task_id: 'working-sibling', status: 'cancelled' } });

        childFrame('review-child');
        queue.running.push({ id: 'review-child', task: { project_admission_hold: {} } });
        handlers.get('chat')({ chat_id: 7, role: 'system', system_type: 'skill_review', task_id: 'review-child',
            review_group: { surface: 'skill', id: 'task:review-child:alpha', presentation_owner_task_id: 'review-child',
                skill: 'alpha', status: 'clean', attempts: [{ job_id: 'job-child', skill: 'alpha', status: 'clean' }] } });
        for (let pass = 0; pass < 3; pass++) { snapshot(); await settle(); }
        assert.equal(reads.filter(url => url === '/api/tasks/review-child').length, 0,
            'an ordinary child review never joins root-census absence reconciliation');

        queue.pending = [];
        snapshot(); await settle();
        assert.equal(reads.filter(url => url === '/api/tasks/child').length, 1, 'held queue departure reads detail once');
        for (let pass = 0; pass < 3; pass++) { snapshot(); await settle(); }
        assert.equal(reads.filter(url => url === '/api/tasks/child').length, 4,
            'later complete bodies retry an absent nonterminal child without inventing hold recovery');
        assert.equal(child.querySelector('[data-live-phase]').textContent, hold.label);
        queue.pending = [{ id: 'child', task: { project_admission_hold: hold } }];
        snapshot(); await settle();
        queue.pending = [];
        detailStatus = 'cancelled';
        snapshot(); await settle();
        assert.equal(reads.filter(url => url === '/api/tasks/child').length, 5, 'a new queue departure is a new observation');
        assert.equal(child.dataset.finished, '1', 'terminal detail heals a missing terminal frame');
        for (let pass = 0; pass < 3; pass++) { snapshot(); await settle(); }
        assert.equal(reads.filter(url => url === '/api/tasks/child').length, 5);
    } finally { instance?.destroy(); restoreDom(prior); }
}

test('actual child queue hydration refreshes room status once and reconciles departure without polling reviews', () => childQueueHydration());

test('a held child whose member state is unconfirmed shows its hold; a lost connection parks it as unconfirmed until a fresh read',
    () => childQueueHydration({ unconfirmed: true }));

// A named work with a focus line (owner 12.11, the fifth round): a room's summary carries the line of its work, the
// work's own name and its focus, and Ouroboros's card says on its second line what Main is doing now (app.js
// paintMainRow): the work's name, else its focus, else its line, after the word while it is paused, nothing at rest.
test("a named work with a focus line: the summary carries its name and focus, and Ouroboros's card says them", () => {
    const named = work(held, { activity: 'waiting', because: [{ code: 'project_admission', text: hold.label }],
        name: 'Tidy the release notes', focus: { text: 'Reading the changelog' } });
    const summary = summarizeRoom({ ...room('waiting'), works: ['same-id'] }, [named]);
    assert.deepEqual(summary, { mark: 'still', owner: false, word: 'Waiting', note: '', line: hold.label,
        name: 'Tidy the release notes', focus: 'Reading the changelog', label: `Waiting · ${hold.label}` });
    // Another room's work listed first never lends its name: not to a room it speaks for, and not to a room whose
    // word no work says (there the room's own listed work leads).
    const elsewhere = work({ activity_id: 'elsewhere', chat_id: 9, kind: 'managed_task' },
        { activity: 'waiting', because: [{ code: 'project_admission', text: 'Another room' }],
            name: "Another room's work", focus: { text: 'Somewhere else' } });
    assert.deepEqual(summarizeRoom({ ...room('waiting'), works: ['same-id'] }, [elsewhere, named]), summary);
    const unsaid = summarizeRoom({ ...room('paused'), works: ['same-id'] }, [elsewhere, named]);
    assert.deepEqual([unsaid.word, unsaid.line, unsaid.name, unsaid.focus],
        ['Paused', '', 'Tidy the release notes', 'Reading the changelog'], 'its own work, though none says Paused');

    const app = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
    const from = app.indexOf('\nfunction paintMainRow(');
    assert.ok(from >= 0, 'paintMainRow is a top-level function in app.js');
    const nodes = { '.nav-mark': { dataset: { shape: 'none', hue: 'ink' }, hidden: true }, '.nav-row-words': { textContent: '' },
        '.nav-ava-mark': { dataset: { shape: 'none', hue: 'ink' }, hidden: true }, '.nav-ouro-work': { textContent: '', hidden: true } };
    // A Project room stands before Main in the map: the card reads Main's room ('1'), never the first one.
    const project = summarizeRoom({ ...room('waiting'), works: ['elsewhere'] }, [elsewhere]);
    const context = vm.createContext({ IDLE_SUMMARY, markView, paintStatusMark, pictureOwner, tr, MAIN_ROW_TITLE: 'Main Ouroboros chat',
        projectRooms: new Map([['9', project]]), projectActivityIndex: { aggregate: { owner: false } },
        navMainRow: { title: 'Main Ouroboros chat', querySelector: (selector) => nodes[selector] || null } });
    vm.runInContext(`let mainRowTitle = MAIN_ROW_TITLE;\n${app.slice(from + 1, app.indexOf('\n}\n', from + 1) + 2)}\nglobalThis.paint = paintMainRow;`, context);
    const second = (main) => {
        if (main) context.projectRooms.set('1', main); else context.projectRooms.delete('1');
        context.paint();
        const line = nodes['.nav-ouro-work'];
        return line.hidden ? null : line.textContent;
    };
    assert.equal(second(summary), 'Tidy the release notes', "the work's own name first");
    assert.equal(second({ ...summary, name: '' }), 'Reading the changelog', 'its focus when it has no name');
    assert.equal(second({ ...summary, name: '', focus: '' }), hold.label, 'its line when it has neither');
    assert.equal(second({ ...summary, mark: 'pause', word: 'Paused' }), 'Tidy the release notes',
        'paused: the same line, its two bars and the card\'s words say Paused (owner 28.11, R5)');
    assert.equal(second({ ...summary, mark: 'ring' }), null, 'unconfirmed: no line');
    assert.equal(second(null), null, 'at rest: no line');
    assert.equal(nodes['.nav-ouro-work'].textContent, '');

    // The card's picture says another chat's wait, a Project the feed can show: its own dot (never the mark of Main's
    // room), the card's words for readers and its tooltip. Main's own wait is its room's mark at the card's end alone,
    // one mark for one request (owner 27.11.2026); the tooltip still says something waits. Without a wait all rest.
    const picture = () => [nodes['.nav-ava-mark'].hidden ? 'none' : `${nodes['.nav-ava-mark'].dataset.shape}/${nodes['.nav-ava-mark'].dataset.hue}`,
        nodes['.nav-row-words'].textContent, context.navMainRow.title];
    const own = () => (nodes['.nav-mark'].hidden ? 'none' : nodes['.nav-mark'].dataset.hue);
    assert.deepEqual(picture(), ['none', '', 'Main Ouroboros chat']);
    context.projectActivityIndex = { aggregate: { owner: true } };  // a Project alone waits
    second(summary);
    assert.deepEqual(picture(), ['dot/owner', ` · ${summary.label} · Something in a project waits for you`,
        'Main Ouroboros chat · something waits for you']);
    assert.equal(nodes['.nav-mark'].dataset.hue, 'ink', "Main's own mark keeps Main's room");
    context.projectActivityIndex = { aggregate: { owner: false } };  // Main alone waits
    second({ ...summary, owner: true });
    assert.deepEqual(picture(), ['none', ` · ${summary.label}`, 'Main Ouroboros chat · something waits for you'],
        "Main's own request is one mark, its room's");
    assert.equal(own(), 'owner');
    context.projectActivityIndex = { aggregate: { owner: true } };  // both wait: two requests, two marks
    second({ ...summary, owner: true });
    assert.deepEqual(picture(), ['dot/owner', ` · ${summary.label} · Something in a project waits for you`,
        'Main Ouroboros chat · something waits for you']);
    assert.equal(own(), 'owner');
    context.projectActivityIndex = { aggregate: { owner: false } };
    second(null);
    assert.deepEqual(picture(), ['none', '', 'Main Ouroboros chat']);
});
