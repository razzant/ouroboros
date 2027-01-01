// A known host sentence is painted without the pictograph its producer opens it with;
// the row keeps its bytes. Matching is typed ownership (`system_type`) plus the exact
// source prefix — never a pattern over symbols — so authored rows, unknown types,
// untyped rows and unlisted phrases render exactly as stored, and Copy keeps its input.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import test from 'node:test';

import { createChatInstance } from '../modules/chat.js';
import { applyPayload, currentPayload, pendingMisses, sentence, setMissTransport } from '../modules/i18n.js';
import { HOST_NOTICE_PREFIXES, RETIRED_HOST_NOTICE_PREFIXES, hostNoticeDisplayText, hostRowDisplayText, noticeLine, noticeWords, toolErrorDisplayText } from '../modules/host_notice_text.js';
import { summarizeChatLiveEvent } from '../modules/log_events.js';
import { cardRowSummary } from '../modules/chat_row_placement.js';
import { loadSkillReviewDetail, renderSkillReviewDisclosure, summarizeSkillReviewMessage } from '../modules/skill_review_card.js';
import { installDom, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';

const STARTUP = '♻️ Restored pending queue from snapshot: 2 tasks.';
const TS = '2026-10-10T12:00:00Z';

test('a typed known prefix loses only its leading mark; everything else stays', () => {
    assert.equal(hostNoticeDisplayText(STARTUP, 'startup_notice'), 'Restored pending queue from snapshot: 2 tasks.');
    assert.equal(hostNoticeDisplayText('♻️ Settling 1 task that was still running when the server stopped.', 'startup_notice'),
        'Settling 1 task that was still running when the server stopped.');
    assert.equal(hostNoticeDisplayText('♻️ Restored pending queue: 1 tasks.', 'startup_notice'),
        'Restored pending queue: 1 tasks.');
    for (const words of ['This request is waiting in the model queue under Requests at once per model', 'The model queue could not start this request.',
        'No local model slot was free', 'No local model slot is free']) {
        assert.equal(hostNoticeDisplayText(`🌐 ${words}`, 'host_progress'), words);
    }
    // Recorded history keeps its old bytes and display treatment.
    assert.equal(hostNoticeDisplayText('♻️ Cancelling 1 task that was still running when the server stopped.', 'startup_notice'),
        'Cancelling 1 task that was still running when the server stopped.');
    assert.equal(hostNoticeDisplayText('⚠️ Restart skipped: dirty tree', 'restart_notice'), 'Restart skipped: dirty tree');
    // Typed ownership: the same bytes under an authored or unknown type, or untyped, stay.
    for (const type of ['reminder', 'skill_notice', 'project_completion_summary', 'a_future_notice', '', undefined, 'constructor']) {
        assert.equal(hostNoticeDisplayText(STARTUP, type), STARTUP, String(type));
    }
    // Source-specific prefix: an unlisted sentence of a listed type keeps its mark.
    assert.equal(hostNoticeDisplayText('♻️ Something new happened.', 'startup_notice'), '♻️ Something new happened.');
    assert.equal(hostNoticeDisplayText('🎉 Restored pending queue from snapshot: 2 tasks.', 'startup_notice'),
        '🎉 Restored pending queue from snapshot: 2 tasks.');
    // The at-limit pass names the limit in force: both of its openings are known.
    assert.equal(hostNoticeDisplayText('🚫 The monthly limit is reached. Queued tasks wait.', 'budget_notice'), 'The monthly limit is reached. Queued tasks wait.');
    // A translated sentence (a `tx` type) loses the same mark; the match reads the stored English.
    assert.equal(hostNoticeDisplayText('🧠 Memory: kept.', 'legacy_memory_notice', '🧠 Память: сохранена.'), 'Память: сохранена.');
    assert.equal(hostNoticeDisplayText('🧠 Memory: kept.', 'legacy_memory_notice', 'Память: сохранена.'), 'Память: сохранена.');
    // The per-call ceiling notice as `upgrade_notices.command_timeout_notice` writes it, with and without a value.
    assert.equal(hostNoticeDisplayText("⏱️ The separate per-call ceiling of earlier versions (1800 s by default; 900 s in this install's settings) is retired.",
        'command_timeout_notice'), "The separate per-call ceiling of earlier versions (1800 s by default; 900 s in this install's settings) is retired.");
    assert.equal(hostNoticeDisplayText('⏱️ The separate per-call ceiling of earlier versions (1800 s by default) is retired.',
        'command_timeout_notice'), 'The separate per-call ceiling of earlier versions (1800 s by default) is retired.');
});

// Each entry is one producer's prefix: its mark (variation selector included) and its
// opening words must exist in the backend sources, or the table silently cleans nothing.
// A failed tool call's result opens with the host's warning mark before its code; its chip says the failure.
test('a call typed as failed loses the host\'s warning mark before its error; any other text keeps it', () => {
    const error = '⚠️ TOOL_ARG_ERROR (await_messages): this task has no continuation owner to sleep under';
    assert.equal(toolErrorDisplayText({ is_error: true }, error), error.slice('⚠️ '.length));
    for (const evt of [{}, { is_error: false }, { is_error: 'true' }]) assert.equal(toolErrorDisplayText(evt, error), error);
    assert.equal(toolErrorDisplayText({ is_error: true }, 'exit 1 ⚠️ later'), 'exit 1 ⚠️ later', 'only a leading mark');
    assert.equal(toolErrorDisplayText({ is_error: true }, undefined), undefined);
    const producer = ['loop_tool_execution.py', 'tool_call_log.py']  // a batch member's text: ``batch_member_text``
        .map((name) => readFileSync(new URL(`../../ouroboros/${name}`, import.meta.url), 'utf8')).join('\n');
    assert.ok(producer.includes('f"⚠️ TOOL_ERROR ({label})') && producer.includes('f"⚠️ TOOL_TIMEOUT ({call_label(fn_name)})'), 'the mark the host writes');
});

test('every table entry names a mark and words a backend producer actually writes', () => {
    const root = new URL('../../', import.meta.url);
    const sources = [];
    const walk = (dir) => {
        for (const name of readdirSync(dir)) {
            const path = new URL(name, dir);
            if (statSync(path).isDirectory()) walk(new URL(`${name}/`, dir));
            else if (name.endsWith('.py')) sources.push(readFileSync(path, 'utf8'));
        }
    };
    walk(new URL('ouroboros/', root));
    walk(new URL('supervisor/', root));
    sources.push(readFileSync(new URL('server.py', root), 'utf8'));
    const backend = sources.join('\n');
    for (const [type, prefixes] of HOST_NOTICE_PREFIXES) {
        assert.ok(backend.includes(`"${type}"`), `system_type ${type} is stamped by a producer`);
        for (const prefix of prefixes) {
            const cut = prefix.indexOf(' ') + 1;
            assert.ok(cut > 1, prefix);
            assert.ok(backend.includes(prefix.slice(0, cut)), `mark of ${JSON.stringify(prefix)}`);
            assert.ok(backend.includes(prefix.slice(cut).trimEnd()), `words of ${JSON.stringify(prefix)}`);
        }
    }
});

test('a retired producer\'s old rows still lose only their mark, and nothing writes its prefix again', () => {
    const root = new URL('../../', import.meta.url);
    const sources = [];
    const walk = (dir) => {
        for (const name of readdirSync(dir)) {
            const path = new URL(name, dir);
            if (statSync(path).isDirectory()) walk(new URL(`${name}/`, dir));
            else if (name.endsWith('.py')) sources.push(readFileSync(path, 'utf8'));
        }
    };
    walk(new URL('ouroboros/', root));
    walk(new URL('supervisor/', root));
    sources.push(readFileSync(new URL('server.py', root), 'utf8'));
    const backend = sources.join('\n');
    assert.ok(RETIRED_HOST_NOTICE_PREFIXES.size > 0);
    for (const [type, prefixes] of RETIRED_HOST_NOTICE_PREFIXES) {
        for (const prefix of prefixes) {
            assert.ok(!backend.includes(prefix.trimEnd()), `a producer writes the retired ${JSON.stringify(prefix)} again`);
            const words = prefix.slice(prefix.indexOf(' ') + 1);
            assert.equal(hostNoticeDisplayText(`${prefix}x`, type), `${words}x`);
            assert.equal(hostNoticeDisplayText(`${prefix}x`, 'another_type'), `${prefix}x`, 'only its own type');
        }
    }
});

function chatFixture(history = []) {
    const env = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : { active_direct_turns: [] } }));
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
            isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId: 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    const nodes = (node) => [node, ...(node?.children || []).flatMap(nodes)];
    return {
        instance,
        systemBubbles: () => nodes(messages).filter((n) => n.classList?.contains('chat-bubble') && n.classList.contains('system')),
        emit: (row) => handlers.get('chat')({ chat_id: 1, ts: TS, ...row }),
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

async function copied(bubble) {
    const priorNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    let written = null;
    Object.defineProperty(globalThis, 'navigator', { configurable: true,
        value: { clipboard: { writeText: async (value) => { written = value; } } } });
    try {
        bubble.children.find((child) => child.classList.contains('chat-message-copy')).click();
        await new Promise((resolve) => setTimeout(resolve, 0));
    } finally {
        if (priorNavigator) Object.defineProperty(globalThis, 'navigator', priorNavigator);
        else delete globalThis.navigator;
    }
    return written;
}

test('an old startup row replayed from history paints without ♻ and copies its stored bytes', async () => {
    const f = chatFixture([{ role: 'system', system_type: 'startup_notice', text: STARTUP, content: STARTUP,
        ts: TS, chat_id: 1 }]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const [bubble] = f.systemBubbles();
        assert.ok(bubble, 'the replayed row is a System bubble (the existing amber treatment)');
        assert.match(bubble.innerHTML, /<div class="sender">System<\/div>/);
        assert.match(bubble.innerHTML, /<div class="message">Restored pending queue from snapshot: 2 tasks\.<\/div>/);
        assert.doesNotMatch(bubble.innerHTML, /♻/);
        assert.match(bubble.dataset.messageKey, /♻️ Restored pending queue/, 'the message key keeps the stored text');
        assert.equal(await copied(bubble), STARTUP, 'Copy keeps the stored sentence, mark included');
    } finally { f.close(); }
});

test('a live startup row paints the same; authored, unknown and untyped System rows stay verbatim', async () => {
    const f = chatFixture();
    try {
        await f.instance.refreshHistory({ revision: 1 });
        f.emit({ role: 'system', system_type: 'startup_notice', content: STARTUP, text: STARTUP });
        const reminder = 'Reminder · Ouroboros · written 09:00 · for 12:00\n♻️ Restarting. 🎉 water the plants';
        f.emit({ role: 'system', system_type: 'reminder', content: reminder, text: reminder, ts: '2026-10-10T12:00:01Z' });
        f.emit({ role: 'system', system_type: 'a_future_notice', content: '♻️ Restarting.', text: '♻️ Restarting.',
            ts: '2026-10-10T12:00:02Z' });
        f.emit({ role: 'system', content: '⚠️ Restart skipped: untyped', text: '⚠️ Restart skipped: untyped',
            ts: '2026-10-10T12:00:03Z' });
        const [startup, authored, unknown, untyped] = f.systemBubbles();
        assert.match(startup.innerHTML, /class="message">Restored pending queue from snapshot: 2 tasks\.</);
        assert.equal(await copied(startup), STARTUP);
        assert.match(authored.innerHTML, /♻️ Restarting\. 🎉 water the plants/);
        assert.equal(await copied(authored), reminder);
        assert.match(unknown.innerHTML, /class="message">♻️ Restarting\.</);
        assert.match(untyped.innerHTML, /class="message">⚠️ Restart skipped: untyped</);
        for (const bubble of [startup, authored, unknown, untyped]) {
            assert.match(bubble.innerHTML, /<div class="sender">System<\/div>/);
        }
    } finally { f.close(); }
});

// A host notice (ouroboros/host_notice.py): the window draws it as its server assembled it — the phrase and its step
// in the install's language, the line Telegram and Copy say — with its raw details behind Details (DESIGN principle 7).
const NOTICE = { code: 'task_exception', details: 'ValueError: boom', line: 'This turn stopped on an unexpected error.' };

test('a host notice says its one line wherever it is drawn; any other row keeps its own words', () => {
    const row = { role: 'system', system_type: 'task_error', text: 'This turn stopped on an unexpected error.', notice: NOTICE };
    assert.equal(noticeLine(row), NOTICE.line);
    for (const other of [{ ...row, role: 'assistant' }, { ...row, narration: true }, { ...row, notice: { code: 'x' } }, { ...row, notice: null }]) {
        assert.equal(noticeLine(other), '', JSON.stringify(other));
    }
    assert.equal(hostRowDisplayText({ ...row, notice: undefined, text: '⚠️ Error: X: y' }), 'Error: X: y', 'an older row keeps the table');
    const prior = currentPayload(), translated = 'Этот ход остановился на непредвиденной ошибке.';
    try {
        applyPayload({ language: 'ru', english: false, entries: {} });
        assert.equal(hostRowDisplayText({ ...row, notice: { ...NOTICE, line: translated } }), translated, 'legacy server-line compatibility');
        const line = summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't1', role: 'system', narration: false,
            system_type: 'worker_failure', text: 'No conversation carrier could start, so this turn continues inside the server process.',
            notice: { code: 'conversation_degraded_executor', details: 'carrier_boot_failed', line: 'Нет носителя разговора.' } });
        assert.equal(line.headline, 'Нет носителя разговора.', 'a card line says the notice line too');
    } finally { applyPayload(prior); }
});

// Cross-language parity from the actual producer (tests/test_stop_receipt_lines.py), including literal paragraphs.
const RECEIPTS = JSON.parse(readFileSync(new URL('./fixtures/stop_receipt_parity.json', import.meta.url), 'utf8'));
const RECEIPTS_SAID = { language: RECEIPTS.language, english: false, entries: RECEIPTS.entries };
const receiptRow = ({ text, notice }, extra = {}) => ({ role: 'system', system_type: 'cancel_receipt', text, notice, ...extra });
const receiptLiterals = ({ notice }) => notice.lines.filter((line) => typeof line === 'string' && line);
// In this producer fixture, pictographs at the start of a line occur only on host framing.
const paintedStop = (words) => words.replace(/^(?:⚠️|✅) /gmu, '');
function withReceiptDictionary(payload, check) {
    const prior = currentPayload();
    try { applyPayload(payload); check(); } finally { applyPayload(prior); }
}

test('the window says each Stop as the server says it, omitting host pictographs, and reports no miss', () => {
    const reported = [];
    setMissTransport((payload) => { reported.push(payload); return null; });
    try {
        withReceiptDictionary(RECEIPTS_SAID, () => {
            assert.ok(RECEIPTS.cases.length >= 8);
            for (const item of RECEIPTS.cases) {
                const shown = paintedStop(item.expected);
                assert.deepEqual(noticeWords(receiptRow(item)), { phrase: shown, line: shown }, item.name);
                assert.equal(hostRowDisplayText(receiptRow(item)), shown, item.name);
            }
            assert.deepEqual(pendingMisses(), []);
        });
    } finally { setMissTransport(null); }
    assert.equal(reported.length, 0);
});

test('English paints each structured Stop; a changed, malformed or signed receipt keeps its stored words', () => {
    withReceiptDictionary({ language: 'en', english: true, entries: {} }, () => {
        for (const item of RECEIPTS.cases) assert.equal(noticeLine(receiptRow(item)), paintedStop(item.text), item.name);
        const literal = '⚠️ DELEGATED RUNS NOT RECONCILED: part of the author’s excerpt.\n✅ A second literal line.';
        const text = `⚠️ The task stopped.\n\n${literal}`;
        const row = receiptRow({ text, notice: { lines: [[{ template: '⚠️' }, { template: 'The task stopped.' }], '', literal] } });
        assert.equal(noticeLine(row), `The task stopped.\n\n${literal}`);
        assert.equal(row.text, text);
    });
    withReceiptDictionary(RECEIPTS_SAID, () => {
        const [item] = RECEIPTS.cases;
        const edited = receiptRow({ ...item, text: `${item.text} ` });
        assert.equal(noticeWords(edited), null, 'words that are not its lines stand');
        assert.equal(hostRowDisplayText(edited), edited.text);
        for (const lines of [[], 'text', null, [[]], [7], [[{ template: '' }]], [[{ template: 'Task {task} was stopped.', values: 3 }]],
            [[{ template: '{cause}.', values: { cause: 'x' }, terms: { cause: {} } }]]]) {
            assert.equal(noticeWords(receiptRow({ ...item, notice: { lines } })), null, JSON.stringify(lines));
        }
        assert.equal(hostRowDisplayText(receiptRow({ ...item, notice: undefined })), item.text, 'an older row keeps its bytes');
        assert.equal(noticeLine(receiptRow(item, { narration: true })), '');
    });
});

test('entries keyed by an entire Stop receipt, the agent\'s words, a mark or a slot never replace them', () => withReceiptDictionary(RECEIPTS_SAID, () => {
    const agent = RECEIPTS.cases.filter((item) => receiptLiterals(item).length);
    assert.ok(agent.length >= 3);
    for (const item of RECEIPTS.cases) {
        assert.match(sentence(item.text), /^SUBSTITUTED/, item.name); // positive control for the imported key
        assert.doesNotMatch(noticeLine(receiptRow(item)), /SUBSTITUTED|PREFIX/, item.name);
    }
    for (const item of agent) {
        for (const literal of receiptLiterals(item)) {
            assert.ok(noticeLine(receiptRow(item)).includes(literal), item.name);
            for (const words of [literal, ...literal.split('\n').filter(Boolean)]) assert.match(sentence(words), /^SUBSTITUTED/);
        }
    }
    for (const mark of ['⚠️', '✅', '{lead}', '{cause}.']) assert.notEqual(sentence(mark), null, mark);
    assert.ok(RECEIPTS.cases.every((item) => /^(⚠️|✅) /.test(item.text) && !/^(⚠️|✅) /m.test(noticeLine(receiptRow(item)))));
}));

test('a live notice row says its line, Copy keeps that line and its raw details open from Details', async () => {
    const f = chatFixture();
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const step = { code: 'budget_exhausted', step: 'raise_total_budget',
            line: 'The total budget is spent, so this turn did not start. Raise Total budget in Dashboard → Costs.' };
        f.emit({ role: 'system', system_type: 'task_error', content: 'This turn stopped on an unexpected error.',
            text: 'This turn stopped on an unexpected error.', notice: NOTICE });
        f.emit({ role: 'system', system_type: 'task_not_started', ts: '2026-10-10T12:00:01Z',
            content: 'The total budget is spent, so this turn did not start.', notice: step });
        const [error, budget] = f.systemBubbles();
        assert.match(error.innerHTML, /class="message">This turn stopped on an unexpected error\.</);
        const details = error.children.find((child) => child.tagName === 'DETAILS');
        assert.ok(details && details.className === 'ui-disclosure', 'the shared disclosure part holds the raw error');
        assert.equal(details.children[0].textContent, 'Details');
        assert.equal(details.children[1].className, 'ui-result-details');
        assert.equal(details.children[1].textContent, 'ValueError: boom');
        assert.doesNotMatch(error.querySelector('.message').innerHTML, /ValueError/, 'the raw error is not in the main line');
        assert.equal(await copied(error), NOTICE.line);
        assert.match(budget.innerHTML, /Raise Total budget in Dashboard → Costs\./, 'the step follows the phrase');
        assert.equal(budget.children.find((child) => child.tagName === 'DETAILS'), undefined, 'no details, no disclosure');
        assert.equal(await copied(budget), step.line);
    } finally { f.close(); }
});

test('a typed host progress line shows words in the card; narration and the dedupe key keep their bytes', () => {
    const host = summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't1', role: 'system',
        system_type: 'host_progress', narration: false, text: '💬 🌐 Connection restored — continuing from saved work in a new attempt.' });
    assert.equal(host.headline, 'Connection restored — continuing from saved work in a new attempt.');
    assert.equal(host.fullHeadline, host.headline);
    assert.equal(host.dedupeKey, 'progress:🌐 Connection restored — continuing from saved work in a new attempt.');
    const scheduled = summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't1', role: 'system',
        system_type: 'task_scheduled', text: '🗓️ Scheduled subagent c1 (reviewer): read the diff' });
    assert.equal(scheduled.headline, 'Scheduled subagent c1 (reviewer): read the diff');
    const said = summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't1', role: 'assistant',
        system_type: 'model_narration', narration: true, text: '💬 🌐 Connection restored, I think' });
    assert.equal(said.headline, '🌐 Connection restored, I think', 'model narration keeps its own pictograph');
});

test('authored progress wins over a stale host system_type', () => {
    const words = '🌐 Connection restored — these are my words.';
    for (const role of ['assistant', 'user', 'system']) {
        const row = summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't1',
            role, narration: true, system_type: 'host_progress', text: `💬 ${words}` });
        assert.equal(row.headline, words);
    }
    const row = summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't1',
        role: 'assistant', narration: false, system_type: 'host_progress', text: `💬 ${words}` });
    assert.equal(row.headline, words);
});


test('placed host rows keep receipt severity and quoted content without decorating the headline', () => {
    const text = '⚠️ PR #12 merge: merged; review coverage unknown\nQuoted: 🎉 keep my words';
    const row = { role: 'system', narration: false, system_type: 'host_progress', text, card_row_id: 'r12' };
    const shown = cardRowSummary(row, 'warn');
    assert.equal(shown.headline, 'Warning: PR #12 merge: merged; review coverage unknown');
    assert.equal(shown.body, 'Quoted: 🎉 keep my words');
    assert.equal(row.text, text);
    assert.equal(shown.dedupeKey, 'cardrow|r12');
    assert.equal(cardRowSummary({ ...row, narration: true }, 'warn').headline, text.split('\n')[0]);
    assert.equal(cardRowSummary({ ...row, role: 'assistant' }, 'warn').headline, text.split('\n')[0]);
});

test('skill review paint changes only its generated opening, in legacy and lazy detail', async () => {
    const text = '⚠️ Skill review round 1 — snapshot abc (attempt 1): `demo` — status=warnings\n'
        + '## Findings\n- [FAIL advisory] clarity: 🎉 is quoted evidence\n'
        + '```text\n⚠️ Skill review round 9 is a quoted answer\n```';
    const painted = text.slice('⚠️ '.length);
    assert.match(summarizeSkillReviewMessage(text).headline, /^Skill review round 1/);
    let rendered = '';
    renderSkillReviewDisclosure(text, null, { render: (value) => { rendered = value; return value; } });
    assert.equal(rendered, painted);
    const full = { dataset: {}, setAttribute() {}, innerHTML: '' };
    await loadSkillReviewDetail(full, { skill: 'demo', jobId: 'j1' }, {
        fetchImpl: async () => ({ ok: true, json: async () => ({ markdown: text }) }), render: (value) => value,
    });
    assert.equal(full.innerHTML, painted);
    assert.match(full.innerHTML, /\n⚠️ Skill review round 9 is a quoted answer/);
});

// Probe independently selected real producer phrases, rather than enumerating the
// display table (which cannot detect a missing producer entry).
// The paused-evolution row is a host notice now (supervisor/evolution_lifecycle.py): the rows it wrote before keep
// losing their mark through the retired table.
test('command and plan producer variants are covered', () => {
    const cases = [
        ['ouroboros/consciousness_view.py', 'command_reply', '🧠 Consciousness: ', 'Only when you write to it — 2 places are heard, not answered.'],
        ['ouroboros/tools/plan_ask.py', 'host_progress', '📐 Plan: ', 'ask a1 on revision 1 — sending to 2 participants.'],
        // An OpenAI attempt and the stream's own search event stay two rows, each without its mark.
        ['ouroboros/tools/search.py', 'host_progress', '🔍 Trying ', 'OpenAI web search: q'],
        ['ouroboros/tools/search.py', 'host_progress', '🔍 Searching: ', 'q'],
        // The route walk's attempt, adoption and no-adoption rows all open with the one known prefix.
        ['ouroboros/loop_model_call.py', 'host_progress', '⚡ Fallback: trying ', 'alt/a after a rejected request on primary.'],
        ['ouroboros/primary_route_observation.py', 'host_progress', '⚡ Fallback: ', 'alt/a is now the active route; it answered.'],
        ['ouroboros/primary_route_observation.py', 'host_progress', '⚡ Fallback: the last attempt, on ', 'alt/a, ended without a usable reply.'],
        // The engine wait's entry and recovery rows (`loop_transport.reconcile_transport_wait`).
        ['ouroboros/loop_transport.py', 'host_progress', '🌐 The local Claudexor engine is not answering, ', 'so this request was not sent ($0 for it).'],
        ['ouroboros/loop_transport.py', 'host_progress', '🌐 Model response received after ', '2.0 min — resuming.'],
    ];
    for (const [path, type, prefix, suffix] of cases) {
        assert.ok(readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8').includes(prefix));
        const raw = prefix + suffix;
        assert.equal(hostNoticeDisplayText(raw, type), raw.slice(raw.indexOf(' ') + 1));
        assert.equal(hostNoticeDisplayText(raw, 'reminder'), raw);
    }
});

test('the switch-off row from /bg stop and from the mind\'s own toggle loses its mark like every consciousness notice', () => {
    // consciousness_view.off_sentence opens the row (owner 09.11); /bg (server.py) and the runtime control add «🧠 ».
    assert.ok(readFileSync(new URL('../../ouroboros/consciousness_view.py', import.meta.url), 'utf8').includes('Consciousness off: Ouroboros acts only when you write to it'));
    const raw = '🧠 Consciousness off: Ouroboros acts only when you write to it. 2 places are heard, not answered. Stopping now: its wake-up.';
    for (const [path, type] of [['server.py', 'command_reply'], ['supervisor/events_runtime_controls.py', 'consciousness_notice']]) {
        assert.ok(readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8').includes('f"🧠 {result}'));
        assert.equal(hostNoticeDisplayText(raw, type), raw.slice('🧠 '.length));
    }
    assert.equal(hostNoticeDisplayText(raw, 'reminder'), raw);
});

test('a stored fallback row of the old producer keeps its own words and loses the same mark', () => {
    const stored = '⚡ Fallback: primary → alt-a. Trying the next model after a rejected request.';
    assert.equal(hostNoticeDisplayText(stored, 'host_progress'), 'Fallback: primary → alt-a. Trying the next model after a rejected request.');
    assert.equal(hostRowDisplayText({ role: 'system', narration: false, is_progress: true, system_type: 'host_progress', text: `💬 ${stored}` }),
        'Fallback: primary → alt-a. Trying the next model after a rejected request.');
    assert.equal(hostNoticeDisplayText(stored, 'reminder'), stored);
});

test('child host progress shares root presentation without changing its raw dedupe identity', () => {
    const text = '💬 ⚡ Fallback: host route';
    const event = { type: 'send_message', is_progress: true, task_id: 'child', parent_task_id: 'root',
        subagent_task_id: 'child', delegation_role: 'subagent', subagent_event: 'progress',
        role: 'system', system_type: 'host_progress', narration: false, text };
    const host = summarizeChatLiveEvent(event);
    assert.equal(host.body, 'Fallback: host route');
    assert.equal(host.fullBody, 'Fallback: host route');
    assert.equal(host.activityPreview, 'Fallback: host route');
    assert.ok(host.dedupeKey.endsWith('⚡ Fallback: host route'));
    for (const authored of [{ role: 'assistant' }, { narration: true }]) {
        const row = summarizeChatLiveEvent({ ...event, ...authored });
        assert.equal(row.body, '⚡ Fallback: host route');
        assert.equal(row.fullBody, '⚡ Fallback: host route');
        assert.equal(row.dedupeKey, host.dedupeKey);
    }
});

test('new warning words use the installed translation memory without translating quoted text', async () => {
    const { applyPayload, currentPayload, CODE_PREFIX } = await import('../modules/i18n.js');
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: { [CODE_PREFIX + 'task.host.warning']: { text: 'Внимание' } } });
        const raw = '⚠️ PR #12 merge: quoted 🎉 evidence';
        assert.equal(hostNoticeDisplayText(raw, 'host_progress'), 'Внимание: PR #12 merge: quoted 🎉 evidence');
        assert.equal(hostNoticeDisplayText(raw, 'reminder'), raw);
    } finally { applyPayload(prior); }
});

test('a progress wrapper is removed only with a known host opening', () => {
    const text = '💬 ⚡ Fallback: route changed';
    const row = { role: 'system', narration: false, is_progress: true, system_type: 'host_progress', text };
    assert.equal(hostRowDisplayText(row), 'Fallback: route changed');
    for (const other of [{ narration: true }, { role: 'assistant' }, { system_type: 'reminder' }, { is_progress: false }]) {
        assert.equal(hostRowDisplayText({ ...row, ...other }), text);
    }
    const unknown = '💬 🦊 an unlisted host note';
    assert.equal(hostRowDisplayText({ ...row, text: unknown }), unknown);
    assert.equal(hostRowDisplayText({ ...row, text: unknown }, '💬 translated unknown'), '💬 translated unknown');
    assert.equal(row.text, text);
});

test('the turn-on receipt at a $0 or spent allowance loses its mark like the ordinary one (review r3)', () => {
    // consciousness_view.on_sentence opens the row; /bg (server.py) and the runtime control add «🧠 ».
    const source = readFileSync(new URL('../../ouroboros/consciousness_view.py', import.meta.url), 'utf8');
    assert.ok(source.includes('Consciousness on, but its allowance is $0.00') && source.includes('Consciousness on, but its allowance for the last 24 hours is spent'));
    for (const type of ['command_reply', 'consciousness_notice']) {
        const raw = '🧠 Consciousness on, but its allowance is $0.00: it cannot wake until you raise it in Costs.';
        assert.equal(hostNoticeDisplayText(raw, type), raw.slice(raw.indexOf(' ') + 1));
    }
});
