import assert from 'node:assert/strict';
import test from 'node:test';
import { admissionRefusalRow } from '../modules/executor_card_facts.js';
import { authoredLine, authoredTitle, buildTimelineItemHtml, renderLiveCardMeta, resayIngressSaved, rootProgressSummary } from '../modules/chat_activity.js';
import { mergeHistoricalTimelineItem, reconcileAuthoredHeadline, resayAuthoredHeadline } from '../modules/chat_history_replay.js';
import { resayLiveCard, updateLiveTimelineItem } from '../modules/chat_render_batch.js';
import { applyPayload, currentPayload, pendingMisses, withPassiveLookups } from '../modules/i18n.js';
import { summarizeChatLiveEvent } from '../modules/log_events.js';
import { keepSelection, rebaseSelectionText } from '../modules/selection_lifecycle.js';
import { createChatInstance } from '../modules/chat.js';
import { installDom, nextFrame, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { domDouble } from './dom_double.js';

test.beforeEach(t => {
    const { prior } = installDom();
    t.after(() => restoreDom(prior));
});

const REFUSAL = 'The helper pool is full.';
test('a dictionary revision preserves the delivery doubt and actions on a pending saved message', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    const root = document.createElement('div');
    for (const state of ['', 'pending', 'unconfirmed']) {
        const note = document.createElement('div');
        note.dataset.ingressSaved = state;
        const text = document.createTextNode(state === 'unconfirmed' ? 'Saved; delivery not confirmed.' : 'Input saved');
        note.appendChild(text);
        if (state) note.appendChild(document.createElement('button'));
        else note.setAttribute('title', 'Input saved');
        root.appendChild(note);
    }
    const [quiet, pending, unknown] = root.children;
    const retry = pending.lastChild, sendNew = unknown.lastChild;
    applyPayload({ language: 'ru', entries: { 'Input saved': { text: 'Сохранено' } } });
    resayIngressSaved(root);
    assert.equal(quiet.title, 'Сохранено');
    assert.equal(pending.firstChild.data, 'Сохранено');
    assert.equal(unknown.firstChild.data, 'Saved; delivery not confirmed.');
    assert.equal(pending.lastChild, retry);
    assert.equal(unknown.lastChild, sendNew);
});
const REVIEW = 'Skill review finished.';
const LANG = { language: 'ru', entries: {
    [REFUSAL]: { text: 'Нет места для помощника.' }, [REVIEW]: { text: 'Ревью навыка завершено.' },
    'requested {model}': { text: 'запрошен {model}' }, 'Safety check ended': { text: 'Проверка безопасности завершена' },
    Files: { text: 'Файлы' }, 'Download the review record': { text: 'Скачать <отзыв>' },
} };
const rawTs = '2026-12-17T12:00:00Z', ts = '12:00';
const blank = () => ({ groupId: 'parent', items: [], expandedLineKeys: new Set() });
const live = (record, summary, sourceTs = rawTs) => updateLiveTimelineItem(record, summary,
    { ts, rawTs: sourceTs, syntheticKey: summary.dedupeKey, headline: summary.headline, inPlaceByKey: Boolean(summary.cardRowRevision) });

test('a typed pool refusal stays on the parent and its requested executor follows the repaint', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    applyPayload({ language: 'en' });
    const refusal = { role: 'system', system_type: 'subagent_admission_notice', content: `⚠️ ${REFUSAL}`,
        notice: { code: 'refusal', template: REFUSAL, details: 'pool <diagnostic>' },
        task_id: 'parent', subagent_task_id: 'child', parent_task_id: 'parent', delegation_role: 'subagent', subagent_event: 'rejected',
        requested_executor_route: { kind: 'agent_session', target_id: 'codex=gpt-6' } };
    const parent = admissionRefusalRow(refusal), summary = rootProgressSummary(parent);
    assert.equal(parent.task_id, 'parent');
    assert.equal(parent.subagent_task_id, undefined);
    assert.equal(summary.requestedExecutor, undefined, 'the refused request never sets the parent\'s executor');
    assert.equal(summary.terminal, false);
    assert.equal(summary.headline, `${REFUSAL} · requested Codex · gpt-6`);
    for (const fromHistory of [false, true]) {
        const record = blank();
        if (fromHistory) mergeHistoricalTimelineItem(record, summary, { history_id: 'saved', ts: rawTs }, ts);
        else live(record, summary);
        const [original] = record.items;
        applyPayload(LANG);
        let paints = 0;
        resayLiveCard(record, (card) => { assert.equal(card, record); paints++; });
        assert.equal(paints, 1);
        assert.equal(record.items[0], original);
        assert.equal(original.headline, 'Нет места для помощника. · запрошен Codex · gpt-6');
        assert.equal(original.fullBody, 'pool <diagnostic>');
        assert.match(buildTimelineItemHtml(original, record), /Нет места для помощника/);
        applyPayload({ language: 'en' });
        resayLiveCard(record, () => {});
        assert.equal(original.headline, summary.headline);
    }
});

test('lifecycle rebroadcast and a completed wait retain source facts through one card repaint', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    applyPayload({ language: 'en' });
    const record = blank();
    const lifecycle = { role: 'system', narration: false, task_id: record.groupId, content: REVIEW,
        notice: { code: 'skill_review_finished', template: REVIEW, details: 'saved raw facts' },
        lifecycle: { id: 'review', kind: 'review', status: 'succeeded', phase: 'complete' } };
    live(record, rootProgressSummary(lifecycle));
    live(record, summarizeChatLiveEvent({ ...lifecycle, type: 'send_message' }));
    for (const phase of ['started', 'ended']) live(record, summarizeChatLiveEvent({ type: 'task_checkpoint',
        task_id: record.groupId, checkpoint_kind: 'safety_check_wait', episode_id: 'safety-1', phase, elapsed_sec: 8 }));
    const [review, wait] = record.items;
    assert.equal(record.items.length, 2);
    record.expandedLineKeys.add(review.lineKey);
    review.evidenceRef = { href: '/api/tasks/parent/artifacts/review.json', label: 'Download the review record' };
    applyPayload(LANG);
    let paints = 0;
    resayLiveCard(record, card => { assert.equal(record, card); paints++; });
    assert.equal(paints, 1);
    assert.deepEqual(record.items, [review, wait]);
    assert.equal(review.headline, 'Ревью навыка завершено.');
    assert.equal(review.fullBody, 'saved raw facts');
    assert.equal(wait.headline, 'Проверка безопасности завершена · 8.0 s');
    assert.match(buildTimelineItemHtml(review, record), /aria-expanded="true"/);
    assert.match(buildTimelineItemHtml(review, record), /data-english="Download the review record"[^>]*>Скачать &lt;отзыв&gt;/);
});

test('a time checkpoint rewords its measure in place, live and after loading saved history', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    for (const replay of [false, true]) {
        applyPayload({ language: 'en' });
        const record = blank(), evt = { type: 'task_checkpoint', task_id: 'parent', phase: 'elapsed',
            checkpoint_kind: 'time_budget_milestone', milestone: '10 min', private_source: 'do not retain' };
        const summary = summarizeChatLiveEvent(evt);
        if (!replay) live(record, summary);
        else mergeHistoricalTimelineItem(record, summary, { history_id: 'checkpoint', ts: rawTs }, ts);
        const [item] = record.items;
        assert.deepEqual(item.hostProjection.checkpoint, { checkpoint_kind: 'time_budget_milestone', phase: 'elapsed', milestone: '10 min' });
        applyPayload({ language: 'ru', entries: { 'Time budget: {milestone} remaining': { text: 'Осталось {milestone}' } } });
        withPassiveLookups(() => resayLiveCard(record, () => {}));
        assert.equal(record.items[0], item);
        assert.equal(item.headline, 'Осталось 10 min');
        assert.equal(item.fullHeadline, item.headline);
        assert.equal(item.sourceTs, rawTs);
        assert.equal(item.ts, ts);
        applyPayload({ language: 'en' });
        resayLiveCard(record, () => {});
        assert.equal(item.headline, 'Time budget: 10 min remaining');
    }
});

test('only the winning lifecycle or authored frame owns the promoted headline', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    const record = { ...blank(), collapsedActivity: '', suggestedName: 'Explicit name' };
    const both = { role: 'system', system_type: 'skill_lifecycle', narration: false, task_id: 'parent',
        content: 'Skill {name} enabled.', notice: { code: 'skill_enabled', template: 'Skill {name} enabled.', values: { name: 'My exact name' } },
        lifecycle: { id: 'skill', kind: 'enable', status: 'succeeded', phase: 'complete' } };
    applyPayload({ language: 'en' });
    reconcileAuthoredHeadline(record, rootProgressSummary(both), rawTs, { offset: 2 }, authoredLine);
    applyPayload({ language: 'ru', entries: { 'Skill {name} enabled.': { text: 'Подключён {name}.' } } });
    assert.equal(resayAuthoredHeadline(record, authoredLine), true);
    assert.equal(authoredTitle(record), 'Подключён My exact name.');
    assert.equal(record.collapsedActivity, 'Подключён My exact name.');
    assert.equal(record.suggestedName, 'Explicit name');
    const authored = { human: true, headline: 'Model prose' };
    assert.equal(reconcileAuthoredHeadline(record, authored, rawTs, { offset: 3 }, authoredLine), true);
    assert.equal(reconcileAuthoredHeadline(record, rootProgressSummary(both), rawTs, { offset: 2 }, authoredLine), false);
    applyPayload({ language: 'en' });
    assert.equal(resayAuthoredHeadline(record, authoredLine), false);
    assert.equal(authoredTitle(record), 'Model prose');
    assert.equal(record.collapsedActivity, 'Model prose');
});

test('a passive facts repaint escapes translations, keeps literal values and adds no misses', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    const root = document.createElement('div');
    root.innerHTML = '<div class="chat-live-details"><dl data-live-facts></dl></div><div data-live-meta></div>';
    const record = { root, detailsEl: root.firstChild, metaEl: root.lastChild,
        rounds: 2, toolCalls: 0, scheduleName: '<original schedule>', continueRequester: 'owner' };
    applyPayload({ language: 'ru', entries: {
        'Tool calls': { text: 'Вызовы' }, Rounds: { text: 'Раунды' },
        'code:task.fact.started_by.schedule': { text: '<Расписание>' }, You: { text: 'Вы' },
        '{n} · usable solve responses': { text: 'ответов: {n} <проверено>' },
    } });
    const before = pendingMisses();
    withPassiveLookups(() => renderLiveCardMeta(record));
    const html = root.querySelector('[data-live-facts]').innerHTML;
    assert.match(html, /<dt>Вызовы<\/dt><dd>0<\/dd>/);
    assert.match(html, /<dt>Раунды<\/dt><dd>ответов: 2 &lt;проверено&gt;<\/dd>/);
    assert.match(html, /&lt;Расписание&gt; · <span data-i18n-authored[^>]*>&lt;original schedule&gt;<\/span>/);
    assert.match(html, /<dd>Вы<\/dd>/);
    assert.deepEqual(pendingMisses(), before);
});

test('a shifted prefix moves both live selection directions and the retained room offsets to the literal name', () => {
    const leaf = { nodeValue: 'Time budget: 10 min remaining' };
    const other = document.createTextNode('Another line');
    const from = leaf.nodeValue.indexOf('10 min'), to = from + '10 min'.length;
    const next = 'Осталось 10 min', at = next.indexOf('10 min'), end = at + '10 min'.length;
    const saved = { ranges: [[leaf, from, leaf, to]], endpoints: [leaf, to, leaf, from] };
    const retained = [[leaf, from, other, 3]];
    rebaseSelectionText(leaf, next, saved, retained);
    assert.deepEqual(saved.ranges[0], [leaf, at, leaf, end]);
    assert.deepEqual(saved.endpoints, [leaf, end, leaf, at]);
    assert.deepEqual(retained[0], [leaf, at, other, 3]);
});

test('equal refusal sentences keep separate request identities in live and canonical replay', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    const refusals = ['codex=gpt-6', 'claude=opus'].map((target_id, index) => ({
        role: 'system', system_type: 'subagent_admission_notice', content: `⚠️ ${REFUSAL}`,
        notice: { code: 'refusal', template: REFUSAL, details: 'same diagnosis' },
        task_id: 'parent', subagent_task_id: `request-${index}`, parent_task_id: 'parent', ts: rawTs,
        delegation_role: 'subagent', subagent_event: 'rejected', requested_executor_route: { kind: 'agent_session', target_id },
    }));
    for (const order of ['live', 'history', 'overlap']) {
        applyPayload({ language: 'en' });
        const record = blank(), summaries = refusals.map(msg => rootProgressSummary(admissionRefusalRow(msg)));
        assert.notEqual(summaries[0].dedupeKey, summaries[1].dedupeKey);
        assert.notEqual(summaries[0].dedupeKey, rootProgressSummary(admissionRefusalRow({
            ...refusals[0], subagent_task_id: 'same-route-another-request',
        })).dedupeKey);
        if (order !== 'history') for (const summary of [...summaries, summaries[0]]) live(record, summary);
        if (order !== 'live') for (const [index, summary] of summaries.entries()) {
            mergeHistoricalTimelineItem(record, summary, { history_id: `refusal-${index}`, ts: rawTs }, ts);
        }
        const items = [...record.items];
        assert.equal(items.length, 2, order);
        const en = items.map(item => item.headline);
        assert.deepEqual(en, [`${REFUSAL} · requested Codex · gpt-6`, `${REFUSAL} · requested Claude Code · opus`], order);
        applyPayload(LANG);
        resayLiveCard(record, () => {});
        items.forEach((item, i) => {
            assert.equal(record.items[i], item, order);
            assert.equal(item.headline, en[i].replace(REFUSAL, 'Нет места для помощника.').replace('requested ', 'запрошен '));
        });
        assert.ok(summaries.every(summary => !summary.requestedExecutor && !summary.executorChip && !summary.terminal));
    }
});

test('service stop words follow the dictionary while the launch, revision and download stay', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    const task_id = 'ab123456', path = 'output.txt', href = `/api/tasks/${task_id}/artifacts/${path}`;
    const evt = { type: 'task_checkpoint', checkpoint_kind: 'service_stop', task_id, card_row_revision: 2,
        service_stop: { launch_id: 'launch-ab12', name: 'Service <name>', process: { state: 'stopped', returncode: 0 },
            journal: { state: 'retained' }, outputs: [{ name: 'Our <output>', state: 'saved', files: [
                { name: 'Our <output>', path, download_url: href }, { name: 'Wrong', path, download_url: '/not-an-artifact' },
            ] }] } };
    for (const history of [false, true]) {
        applyPayload({ language: 'en' });
        const record = { ...blank(), groupId: task_id }, summary = summarizeChatLiveEvent(evt);
        if (history) mergeHistoricalTimelineItem(record, summary, { history_id: 'service-stop', ts: rawTs }, ts);
        else live(record, summary);
        const [item] = record.items, before = item.serviceStop.links;
        assert.match(item.headline, /Background service stop · Service <name>/);
        assert.match(item.fullBody, /Stopped · exit 0/);
        applyPayload({ language: 'ru', entries: {
            'Background service stop': { text: 'Итог остановки' }, 'code:service.stop.stopped': { text: 'Остановлен' },
            'service.stop.exit_code': { text: 'код {code}' }, 'service.stop.journal': { text: 'Журнал: {state}' },
            'code:service.stop.state.retained': { text: 'сохранён' }, 'code:service.stop.state.saved': { text: 'записан' },
        } });
        resayLiveCard(record, () => {});
        assert.equal(record.items[0], item);
        assert.equal(item.headline, 'Итог остановки · Service <name>');
        assert.equal(item.fullBody, 'Остановлен · код 0\nЖурнал: сохранён\nOur <output>: записан');
        assert.equal(item.cardRowRevision, 2);
        assert.equal(item.serviceStop.links, before);
        assert.equal(before.length, 1);
        const html = buildTimelineItemHtml(item, record);
        assert.ok(html.includes(`href="${href}"`));
        assert.match(html, /Our &lt;output&gt;/);
        assert.doesNotMatch(html, /not-an-artifact/);
        applyPayload({ language: 'en' });
        resayLiveCard(record, () => {});
        assert.equal(item.fullBody, summary.fullBody);
    }
});

test('failure to record a refusal and its recovery keep two source notices for the same request', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    const before = `${REFUSAL} The refusal was not recorded; recovery keeps the request.`;
    const after = 'Workspace preparation was interrupted before admission.';
    for (const addressed of [true, false]) {
        applyPayload({ language: 'en' });
        const notices = [before, after].map((template, i) => {
            const ts = `2026-12-17T12:00:0${i + 1}Z`;
            return { ts, role: 'system', system_type: 'subagent_admission_notice', content: `⚠️ ${template}`,
                notice: { code: 'task_schedule_refused', template }, task_id: 'parent', subagent_task_id: 'one-request',
                requested_executor_route: { kind: 'agent_session', target_id: 'codex=gpt-6' },
                ...(addressed && { row_address: `row:1@${ts}#00000000000${i}` }) };
        });
        const record = blank(), reduce = row => rootProgressSummary(admissionRefusalRow(row));
        // The recovered event may arrive before a history page that contains both outcomes.
        live(record, reduce(notices[1]), notices[1].ts);
        for (const [i, { content: text, ...notice }] of notices.entries()) {
            const fromHistory = { ...notice, text, history_id: `progress:${i + 1}` };
            mergeHistoricalTimelineItem(record, reduce(fromHistory), fromHistory, ts);
        }
        assert.equal(record.items.length, 2);
        assert.deepEqual(record.items.map(row => row.headline), [before, after].map(text => `${text} · requested Codex · gpt-6`));
        const keys = record.items.map(item => item.lineKey);
        applyPayload({ ...LANG, entries: { ...LANG.entries, [before]: { text: 'Запись отказа не удалась.' },
            [after]: { text: 'Подготовка не состоялась.' } } });
        resayLiveCard(record, () => {});
        live(record, reduce(notices[1]), notices[1].ts);
        assert.deepEqual(record.items.map(item => item.lineKey), keys);
        assert.deepEqual(record.items.map(item => item.headline), [
            'Запись отказа не удалась. · запрошен Codex · gpt-6', 'Подготовка не состоялась. · запрошен Codex · gpt-6',
        ]);
    }
});

// Expose leading text as a selectable DOM Text node in the shared DOM double.
function selectableFactsDom() {
    const { doc } = domDouble({ parseHtml: true });
    const create = doc.createElement, { set } = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(doc.body), 'innerHTML');
    const enhance = node => {
        if (node._text) {
            const leaf = doc.createTextNode(node._text);
            Object.defineProperty(leaf, 'nodeValue', { get: () => leaf.textContent, set: value => { leaf.textContent = value; } });
            Object.assign(leaf, { nodeName: '#text', nodeType: 3 });
            node._text = '';
            node.prepend(leaf);
        }
        Object.defineProperties(node, {
            nodeName: { value: node.tagName }, attributes: { value: [] },
            outerHTML: { get: () => JSON.stringify([node.tagName, node.dataset, node.childNodes.map(n => n.outerHTML ?? n.nodeValue)]) },
            innerHTML: { get: () => node.html || '', set: value => { set.call(node, value); node.children.forEach(enhance); } },
        });
        for (const child of node.childNodes) if (child.nodeType === 1) enhance(child);
        return node;
    };
    doc.createElement = tag => enhance(create(tag));
    return doc;
}

test('card facts reword labels in place with visible and retained selection', (t) => {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    applyPayload({ language: 'en' });
    const doc = selectableFactsDom(), root = doc.createElement('div');
    root.innerHTML = '<div class="chat-live-details"><dl data-live-facts></dl></div><div data-live-meta></div>';
    doc.body.append(root);
    const record = { root, detailsEl: root.children[0], metaEl: root.children[1], scheduleName: 'Exact schedule',
        executorChip: { harness: 'codex', dispatchTitle: { model: 'gpt-exact' } } };
    renderLiveCardMeta(record);
    const list = root.querySelector('[data-live-facts]');
    const executor = list.querySelector('[data-live-fact-key="executor"]'), schedule = list.querySelector('[data-live-fact-key="start"]');
    const name = executor.querySelector('dd').childNodes[0], literal = schedule.querySelector('[data-i18n-authored]').childNodes[0];
    const from = name.nodeValue.indexOf('gpt-exact'), to = from + 'gpt-exact'.length;
    const retained = [[name, from, name, to], [literal, 0, literal, literal.nodeValue.length]];
    let restored;
    doc.selection = { rangeCount: 1, anchorNode: name, anchorOffset: to, focusNode: name, focusOffset: from,
        getRangeAt: () => ({ startContainer: name, startOffset: from, endContainer: name, endOffset: to }),
        setBaseAndExtent: (...args) => { restored = args; } };
    const kept = keepSelection(doc);
    applyPayload({ language: 'ru', entries: {
        Executor: { text: 'Исполнитель' }, 'Started by': { text: 'Запущено из' },
        'Selected {name}{request}': { text: 'Использован {name}{request}' },
        ', model {model} (requested)': { text: ' с выбранной {model}' },
        'code:task.fact.started_by.schedule': { text: 'Расписание' },
    } });
    assert.equal(withPassiveLookups(() => renderLiveCardMeta(record, { kept, retained })), true);
    assert.equal(list.querySelector('[data-live-fact-key="executor"]'), executor);
    assert.equal(list.querySelector('[data-live-fact-key="start"]'), schedule);
    assert.equal(executor.querySelector('dt').textContent, 'Исполнитель');
    assert.equal(schedule.querySelector('dd').textContent, 'Расписание · Exact schedule');
    assert.equal(schedule.querySelector('[data-i18n-authored]').childNodes[0], literal);
    assert.equal(executor.querySelector('dd').childNodes[0], name);
    const at = name.nodeValue.indexOf('gpt-exact'), end = at + 'gpt-exact'.length;
    assert.notEqual(at, from);
    assert.deepEqual(restored, [name, end, name, at]);
    assert.deepEqual(retained, [[name, at, name, end], [literal, 0, literal, literal.nodeValue.length]]);
});

test('the mounted tool fold rewords its counts and evidence in place without a new read', async () => {
    const words = currentPayload(), requests = [], task_id = 'fold-repaint', source = 'logs/tool_calls.jsonl';
    const evidence = { role: 'system', system_type: 'task_evidence', task_id, ts: rawTs, text: '',
        tool_evidence: { coverage: { source, live_size: 200, live_window: 100, matched: 3, shown: 2 }, observations: [
            { key: 'call-1', tool: 'read_file', fact: 'wait_ended', ts: rawTs },
            { key: 'call-2', tool: 'read_file', fact: 'settled', status: 'error', ts: '2026-12-17T12:00:01Z' },
        ] } };
    const { prior, mount } = installDom(async url => {
        requests.push(String(url));
        return { ok: true, json: async () => String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: [evidence] } : { active_direct_turns: [] } };
    }, { windowEvents: true, timelineText: true });
    let instance;
    try {
        applyPayload({ language: 'en' });
        instance = createChatInstance({ ws: { on() { return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
            chatId: 1, idPrefix: 'chat', mountEl: mount });
        await instance.refreshHistory({ revision: 1 });
        const card = walkCard(document.byId.get('chat-messages'), task_id);
        const timeline = card.querySelector('[data-live-timeline]');
        const title = line => line.querySelector('.chat-live-line-title');
        // One attempt read only to a bound, with no host total: the two calls read are a known minimum, on the line and the row.
        const row = timeline.children.find(line => title(line)?.textContent.startsWith('≥2 tool calls'));
        const toggle = row.querySelector('[data-live-line-toggle]');
        let pressed = false;
        for (const listener of timeline.listeners.get('keydown')) listener({ key: 'Enter', target: toggle,
            preventDefault() { pressed = true; }, stopPropagation() {} });
        assert.equal(pressed, true, 'the timeline accepted the keyboard press');
        nextFrame();
        assert.equal(toggle.getAttribute('aria-expanded'), 'true');
        const body = row.querySelector('.chat-live-line-body'), time = row.querySelector('.chat-live-line-time');
        assert.match(title(row).textContent, /≥2 tool calls · 1 error · wait ended · outcome unknown/);
        assert.match(body.textContent, /Only recent tool history was read\. Source: logs\/tool_calls\.jsonl\. read_file ×2/);
        assert.match(card.querySelector('[data-live-meta]').innerHTML, /≥2 tool calls/);
        const before = requests.length;
        applyPayload({ language: 'ru', entries: {
            '≥{n} tool calls': { text: 'Вызовов: ≥{n}' }, '{n} error': { text: 'Ошибок: {n}' },
            'code:task.tools.wait_ended': { text: 'ожидание закончилось' }, 'code:task.tools.outcome_unknown': { text: 'исход неизвестен' },
            'code:task.tools.bounded_window': { text: 'Прочитаны последние вызовы.' }, 'Source: {source}.': { text: 'Источник: {source}.' },
            read_file: { text: 'Do not translate a tool name' }, [source]: { text: 'Do not translate a source path' },
        } });
        assert.ok(timeline.children.includes(row));
        assert.equal(row.querySelector('[data-live-line-toggle]'), toggle);
        assert.equal(toggle.getAttribute('aria-expanded'), 'true');
        assert.equal(row.querySelector('.chat-live-line-time'), time);
        assert.equal(row.querySelector('.chat-live-line-body'), body);
        assert.match(title(row).textContent, /Вызовов: ≥2 · Ошибок: 1 · ожидание закончилось · исход неизвестен/);
        assert.match(body.textContent, /Прочитаны последние вызовы\. Источник: logs\/tool_calls\.jsonl\. read_file ×2/);
        assert.match(card.querySelector('[data-live-meta]').innerHTML, /Вызовов: ≥2/);
        assert.equal(requests.length, before);
    } finally { instance?.destroy(); restoreDom(prior); applyPayload(words); }
});
