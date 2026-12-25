import assert from 'node:assert/strict';
import test from 'node:test';
import { taskTerminalSummary, taskTerminalPhase } from '../modules/log_events.js';
import { buildTimelineItemHtml, candidateRemainderBody, readCandidateRemainder, syncCandidateRemainderItem } from '../modules/chat_activity.js';
import { createChatInstance } from '../modules/chat.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { applyPayload, CODE_PREFIX, currentPayload, setMissTransport, withPassiveLookups } from '../modules/i18n.js';

const id = 'candidate-task';
const fact = (state = 'known', count = 2) => ({ state, count, surfaces: [{ root: '/saved/candidate', commit: 'abc123', paths: count ? ['src/one.py', 'src/two.py'] : [] }] });
const detail = (remainder, objective = {}) => ({ task_id: id, status: 'completed', outcome_final: true, outcome_axes: {
    lifecycle: { status: 'completed' }, execution: { status: 'ok', mutation_attribution: { uncommitted_remainder: remainder } },
    objective: { status: 'pass', ...objective }, review: { status: 'not_requested' },
} });

test('one short fact, zero omitted, unknown not zero, no outcome mutation', () => {
    for (const [value, expected] of [[fact(), /2 uncommitted files remain/], [fact('known', 0), /^$/],
        [fact('unknown', null), /could not be checked/]]) {
        const record = detail(value);
        const before = JSON.stringify(record);
        const summary = taskTerminalSummary(record);
        assert.match(summary.activityPreview || '', expected);
        assert.equal(taskTerminalPhase(record), 'done');
        assert.equal(JSON.stringify(record), before);
    }
});

test('candidate remainder clause translates counts from the same terminal fact', () => {
    const prior = currentPayload();
    const words = {
        'Uncommitted files in the saved candidate could not be checked': { text: 'Не удалось проверить файлы' },
        '{n} uncommitted file remains in the saved candidate': { text: 'Остался {n} файл' },
        '{n} uncommitted files remain in the saved candidate': { text: 'Осталось файлов: {n}' },
    };
    try {
        applyPayload({ language: 'ru', english: false, entries: words });
        const show = (remainder) => withPassiveLookups(() => taskTerminalSummary(detail(remainder)).activityPreview || '');
        assert.equal(show(fact('known', 1)), 'Остался 1 файл.');
        assert.equal(show(fact()), 'Осталось файлов: 2.');
        assert.equal(show(fact('unknown', null)), 'Не удалось проверить файлы.');
        assert.equal(show(fact('known', 0)), '');
    } finally { applyPayload(prior); }
});

test('paths and HEAD use the existing keyed Details item, clearing known zero', () => {
    const record = { groupId: id, items: [] };
    assert.equal(syncCandidateRemainderItem(record, detail(fact())), true);
    assert.equal(syncCandidateRemainderItem(record, detail(fact())), false);
    assert.match(record.items[0].body, /HEAD: abc123\n\nFiles:\nsrc\/one.py\nsrc\/two.py/);
    assert.equal(syncCandidateRemainderItem(record, {}), false, 'old sparse event does not erase a fact');
    assert.equal(syncCandidateRemainderItem(record, detail(fact('known', 0))), true);
    assert.equal(record.items.length, 0);
});

test('Details keeps file names literal and separate after a record round trip', () => {
    const record = { groupId: id, items: [], expandedLineKeys: new Set() };
    const value = fact();
    value.surfaces[0].paths = ['two  spaces.py', '`code`/**name**.py', '<img src=x>.py', '[link](https://example.com).py'];
    syncCandidateRemainderItem(record, detail(value));
    const item = JSON.parse(JSON.stringify(record.items[0]));
    const { prior } = installDom();
    try {
        const html = buildTimelineItemHtml(item, record);
        assert.match(html, /data-body-format="text"/);
        assert.ok(html.includes(value.surfaces[0].paths.slice(0, 2).join('\n')));
        assert.ok(html.includes('&lt;img src=x&gt;.py'));
        assert.doesNotMatch(html, /<code|<strong|<img|<a /);
    } finally { restoreDom(prior); }
});

test('bounded terminal fact loads all exact paths from the existing task detail, never a newer snapshot', () => {
    const paths = Array.from({ length: 5000 }, (_, i) => `generated/${i}/<literal> **file**.py`);
    const compact = { state: 'known', count: 5000, paths_omitted: 5000, task_id: 'owning-root',
        snapshot_at: '2026-10-25T12:00:00Z', baseline_hash: 'baseline' };
    const source = { mutation_evidence: { terminal_candidate_snapshot: { captured_at: compact.snapshot_at,
        baseline_hash: compact.baseline_hash, surfaces: [{ canonical_root: '/saved/candidate', base_commit: 'abc123', uncommitted_paths: paths }] } } };
    const record = { groupId: id, items: [] };
    syncCandidateRemainderItem(record, detail(compact));
    assert.equal(record.items[0].fullRef, 'owning-root');
    assert.equal(record.items[0].truncated, true);
    assert.match(record.items[0].body, /5000 recorded file paths are not loaded/);
    assert.equal(candidateRemainderBody({}, compact), null, 'no invented exact data on an unavailable read');
    const text = candidateRemainderBody(source, compact);
    assert.equal(text, `Candidate: /saved/candidate\nHEAD: abc123\n\nFiles:\n${paths.join('\n')}`);
    syncCandidateRemainderItem(record, { ...detail(compact), ...source });
    assert.equal(record.items[0].body, text);
    assert.equal(record.items[0].truncated, false);
    syncCandidateRemainderItem(record, detail(compact));
    assert.equal(record.items[0].body, text, 'a later compact frame does not erase loaded details');
    source.mutation_evidence.terminal_candidate_snapshot.captured_at = '2026-10-25T13:00:00Z';
    assert.equal(candidateRemainderBody(source, compact), null, 'a different snapshot is not the summary source');
});

// A list read on demand: until it is read the closed line says how many paths wait and that opening the line reads
// them; once read and kept, the line keeps the count alone, also when the same observation arrives whole later, and its
// Details unfolds the paths in place. No hint names a control (review W5, W8).
test('read once, the closed line keeps its count and stops asking to be read', () => {
    const compact = { state: 'known', count: 2, paths_omitted: 2, task_id: 'owning-root',
        snapshot_at: '2026-10-25T12:00:00Z', baseline_hash: 'baseline' };
    const source = { mutation_evidence: { terminal_candidate_snapshot: { captured_at: compact.snapshot_at, baseline_hash: 'baseline',
        surfaces: [{ canonical_root: '/saved/candidate', base_commit: 'abc123', uncommitted_paths: ['one.txt', 'two.txt'] }] } } };
    const record = { groupId: id, items: [], expandedLineKeys: new Set() };
    syncCandidateRemainderItem(record, detail(compact));
    const { prior } = installDom();
    try {
        const line = () => buildTimelineItemHtml(record.items[0], record);
        assert.match(line(), /2 recorded file paths are not loaded\.\n\nOpening this line reads the saved file list\./);
        assert.match(line(), /class="chat-live-line-expand-label">Show full</);
        record.items[0].fetchedFull = readCandidateRemainder(record.items[0], source);  // the read chat.js makes
        // The card's own read of the same observation may answer later, whole: it unfolds nothing (review W8).
        const later = { 'the same full detail': { ...detail(compact), ...source }, 'a later compact frame': detail(compact) };
        for (const when of ['read', 'the same full detail', 'a later compact frame']) {
            if (when !== 'read') syncCandidateRemainderItem(record, later[when]);
            assert.match(line(), /2 recorded file paths\.</, when);
            assert.doesNotMatch(line(), /not loaded|reads the saved file list|Expand/, when);
            assert.match(line(), /class="chat-live-line-expand-label">Details</, when);
        }
        record.expandedLineKeys.add(record.items[0].lineKey);
        assert.match(line(), /Files:\none\.txt\ntwo\.txt/, 'its Details unfolds the paths in place');
    } finally { restoreDom(prior); }
});

// The line's own command is drawn in the install's language, so the closed line's words name no control: under a
// translated Show full they never say the English one (review W9).
test('an unread list\'s closed line names no control, in English or under a translated command', () => {
    const compact = { state: 'known', count: 2, paths_omitted: 2, task_id: 'owning-root',
        snapshot_at: '2026-10-25T12:00:00Z', baseline_hash: 'baseline' };
    const prior = currentPayload();
    setMissTransport(() => Promise.resolve(null));
    const unread = (words) => {
        applyPayload(words);
        const record = { groupId: id, items: [], expandedLineKeys: new Set() };
        syncCandidateRemainderItem(record, detail(compact));
        const { prior: dom } = installDom();
        try {
            const html = buildTimelineItemHtml(record.items[0], record);
            return [html.match(/class="chat-live-line-expand-label">([^<]*)/)?.[1], record.items[0].body];
        } finally { restoreDom(dom); }
    };
    const body = '2 recorded file paths are not loaded.\n\nOpening this line reads the saved file list.';
    try {
        assert.deepEqual(unread({ language: '', english: true, entries: {} }), ['Show full', body]);
        assert.deepEqual(unread({ language: 'fr', english: false, entries: {
            [CODE_PREFIX + 'chat.live.show_full']: { text: 'Tout afficher' },
            '{n} recorded file paths are not loaded.': { text: '{n} chemins à charger.' },
            'Opening this line reads the saved file list.': { text: 'Ouvrir la liste enregistrée.' },
        } }), ['Tout afficher', '2 chemins à charger.\n\nOuvrir la liste enregistrée.'],
            'the command is the install\'s; the words under it name none');
    } finally { applyPayload(prior); }
});

test('repaint rewords the remainder labels and keeps the exact fetched list', (t) => {
    const prior = currentPayload(), { prior: dom } = installDom();
    t.after(() => { applyPayload(prior); restoreDom(dom); });
    applyPayload({ language: 'en' });
    const record = { groupId: id, items: [], expandedLineKeys: new Set() };
    const value = { state: 'known', count: 2, paths_omitted: 2, snapshot_at: 'ts', baseline_hash: 'base' };
    syncCandidateRemainderItem(record, detail(value));
    const [item] = record.items;
    const snapshot = { captured_at: 'ts', baseline_hash: 'base', surfaces: [
        { canonical_root: 'Files:', base_commit: 'HEAD', uncommitted_paths: ['Candidate:  two spaces', '<file>'] },
    ] };
    const english = readCandidateRemainder(item, { mutation_evidence: { terminal_candidate_snapshot: snapshot } });
    item.fetchedFull = english;
    record.expandedLineKeys.add(item.lineKey);
    const source = JSON.stringify(snapshot);
    applyPayload({ language: 'ru', entries: {
        'Uncommitted files': { text: 'Несохранённые файлы' }, 'Files:': { text: 'Файлы:' },
        'Candidate: {root}': { text: 'Копия: {root}' }, 'HEAD: {commit}': { text: 'Коммит: {commit}' },
        '{n} recorded file paths.': { text: 'Путей: {n}.' },
    } });
    const markup = () => buildTimelineItemHtml(item, record);
    assert.match(markup(), /Несохранённые файлы/);
    assert.match(markup(), /Копия: Files:\nКоммит: HEAD\n\nФайлы:\nCandidate:  two spaces\n&lt;file&gt;/);
    assert.match(markup(), /aria-expanded="true"/);
    assert.equal(item.fetchedFull, english);
    assert.equal(JSON.stringify(snapshot), source);
    record.expandedLineKeys.clear();
    assert.match(markup(), /Путей: 2\./);
    applyPayload({ language: 'en' });
    assert.match(markup(), /2 recorded file paths\./);
    assert.equal(record.items[0], item);
});

test('the remainder sentence is terminated before the existing task-time note', () => {
    const summary = taskTerminalSummary({ ...detail(fact()), system_type: 'task_summary',
        terminal_time: { source: 'unknown' }, ts: '2026-10-25T12:00:00Z' });
    assert.match(summary.body, /2 uncommitted files remain in the saved candidate\.\nTask end time not recorded/);
});

for (const replay of [false, true]) test(`real chat card ${replay ? 'cold replay' : 'live terminal'} keeps Done and a visible remainder`, async () => {
    const previous = currentPayload();
    applyPayload({ language: 'en' });
    const requests = [];
    const rows = [
        { task_id: id, chat_id: 1, role: 'system', is_progress: true, content: 'Saving the candidate', ts: '2026-10-25T12:00:00Z' },
        { ...detail(fact(), { warnings: ['receipt_absent'] }), chat_id: 1, role: 'system', system_type: 'task_summary', content: 'Finished.',
            task_terminal_status: 'completed', ts: '2026-10-25T12:01:00Z', terminal_time: { source: 'unknown' } },
    ];
    const { prior, mount } = installDom(async (url) => {
        requests.push(String(url));
        return { ok: true, json: async () => String(url).startsWith('/api/tasks/') ? detail(fact())
            : String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: replay ? rows : [] } : { active_direct_turns: [] } };
    }, { windowEvents: true, timelineText: true });
    const handlers = new Map();
    let instance;
    try {
        instance = createChatInstance({ ws: { on(type, fn) { handlers.set(type, fn); return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
            chatId: 1, idPrefix: 'chat', mountEl: mount });
        if (replay) await instance.refreshHistory({ revision: 1 });
        else { await new Promise(r => setTimeout(r, 0)); rows.forEach(row => handlers.get('chat')(row)); }
        const card = walkCard(globalThis.document.byId.get('chat-messages'), id);
        assert.equal(card.dataset.finished, '1');
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
        const activity = card.querySelector('[data-live-activity]');
        // The short fact is the line's; what asks nothing of a person is said in Details alone, in either language.
        assert.equal(activity.textContent, '2 uncommitted files remain in the saved candidate.');
        const disclosure = card.querySelector('[data-live-disclosure]');
        if (card.dataset.expanded !== '1') disclosure.listeners.get('click')[0]({ detail: 0 });
        assert.equal(disclosure.getAttribute('aria-expanded'), 'true');
        const timeline = card.querySelector('[data-live-timeline]');
        assert.equal(timeline.children.filter(node => node.dataset.liveLineKey === `candidate-remainder-${id}`).length, 1);
        const terminal = timeline.children.find(node => node !== timeline.querySelector(`[data-live-line-key="candidate-remainder-${id}"]`)
            && node.querySelector('.chat-live-line-title')?.textContent === 'Done');
        const title = terminal.querySelector('.chat-live-line-title');
        const time = terminal.querySelector('.chat-live-line-time'), timeText = time?.textContent;
        const body = () => terminal.querySelector('.chat-live-line-body');
        assert.match(body().textContent, /No confirmed check run .* · 2 uncommitted files remain in the saved candidate\.\s+Task end time not recorded/);
        const chip = card.querySelector('[data-live-phase]'), expanded = card.dataset.expanded;
        const readCount = requests.length;
        applyPayload({ language: 'ru', entries: { 'code:task.headline.done': { text: 'Готово' },
            'Task status: {status}': { text: 'Статус: {status}' }, 'Uncommitted files': { text: 'Несохранённые файлы' },
            '{n} uncommitted files remain in the saved candidate': { text: 'В сохранённой копии осталось файлов: {n}' },
            'Saving the candidate': { text: 'Do not translate the author' } } });
        assert.equal(card.querySelector('[data-live-phase]'), chip);
        assert.equal(chip.textContent, 'Готово');
        assert.equal(chip.getAttribute('aria-label'), 'Статус: Готово');
        assert.equal(card.dataset.finished, '1');
        assert.equal(card.dataset.expanded, expanded);
        assert.equal(disclosure.getAttribute('aria-expanded'), 'true');
        assert.ok(timeline.children.includes(terminal));
        assert.equal(terminal.querySelector('.chat-live-line-title'), title);
        assert.equal(title.textContent, chip.textContent);
        assert.equal(terminal.querySelector('.chat-live-line-time'), time);
        assert.equal(time?.textContent, timeText);
        assert.equal(activity.textContent, 'В сохранённой копии осталось файлов: 2.');
        assert.match(body().textContent, /No confirmed check run .* · В сохранённой копии осталось файлов: 2\.\s+Task end time not recorded/);
        assert.ok(timeline.children.some(node => node.querySelector('.chat-live-line-title')?.textContent === 'Saving the candidate'));
        applyPayload({ language: 'en' });
        assert.equal(title.textContent, 'Done');
        assert.match(activity.textContent, /2 uncommitted files remain/);
        assert.match(body().textContent, /2 uncommitted files remain/);
        assert.equal(requests.length, readCount);
    } finally { instance?.destroy(); applyPayload(previous); restoreDom(prior); }
});
