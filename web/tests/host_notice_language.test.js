// A host notice is said in the interface language from what its row stores, in place, without a read or a report to
// the generator (owner 17.12: the context-mode notice read English in a Russian interface). #5639 tree contract, part B.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { createChatInstance } from '../modules/chat.js';
import { resayLiveCard } from '../modules/chat_activity.js';
import { createTextBubbles } from '../modules/chat_text_bubble.js';
import { mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { updateLiveTimelineItem } from '../modules/chat_render_batch.js';
import { hostSentenceText, noticeLine } from '../modules/host_notice_text.js';
import { applyPayload, currentPayload, fmt, pendingMisses, setMissTransport, tr, translateString, tx, withPassiveLookups } from '../modules/i18n.js';
import { summarizeChatLiveEvent } from '../modules/log_events.js';
import { installDom, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';

const ENGLISH = 'New work in this room uses the updated context mode ({old} → {new}, changed by the owner).';
const term = (text) => ({ text, scope: '.chat-context-strip' });
const TERMS = { old: term('Max'), new: term('Low') };
const NOTICE = { code: 'context_mode_changed', template: ENGLISH, values: { old: 'Max', new: 'Low' }, terms: TERMS };
const RU = 'Для новых задач режим контекста изменён владельцем ({old} → {new}).';
const PAYLOAD = { language: 'ru', english: false, plural_select: { map: { 2: 'few', 5: 'many' } }, entries: {
    [ENGLISH]: { text: RU }, Max: { text: 'Макс' }, Low: { text: 'Низкий' },
    '{n} tasks await {name}.': { forms: { few: '{n} задачи ждут {name}.', many: '{n} задач ждут {name}.', other: '{n} задачи ожидают {name}.' } },
    'code:notice.step.try_again': { text: 'Можно повторить.' },
    System: { text: 'Система' },
    '{setting}: {old} → {new}.': { text: '{setting}: было {old}, стало {new}.' }, 'Changed by Ouroboros.': { text: 'Изменено Уроборосом.' },
} };
const row = (notice, text = ENGLISH, extra = {}) => ({ role: 'system', system_type: 'context_mode_changed', text, notice, ...extra });

test('the server\'s parity fixture: the browser says what the server\'s line says', () => {
    const file = new URL('../../tests/fixtures/host_notice_parity.json', import.meta.url);
    const { language, plural_select: pluralSelect, entries, cases } = JSON.parse(readFileSync(file, 'utf8'));
    const prior = currentPayload();
    try {
        for (const { text, notice, expected, plural_select = pluralSelect, invalid_translations = [], invalid_forms } of cases) {
            applyPayload({ language, english: false, entries, plural_select });
            assert.equal(noticeLine({ role: 'system', text, notice }), expected, text);
            const stepped = { ...notice, step: 'try_again', step_text: 'You can try it again.' };
            for (const invalid of [...invalid_translations.map(text => ({ text })), ...(invalid_forms ? [{ forms: invalid_forms }] : [])]) {
                applyPayload({ language, english: false, entries: { ...entries, [notice.template]: invalid }, plural_select });
                assert.equal(noticeLine({ role: 'system', text, notice: stepped }), `${text} ${stepped.step_text}`);
            }
        }
    } finally { applyPayload(prior); }
});

test('a notice is said from its template, its terms as their selectors say them, a count read as a number', () => {
    const prior = currentPayload();
    try {
        applyPayload(PAYLOAD);
        assert.equal(noticeLine(row(NOTICE)), RU.replace('{old}', 'Макс').replace('{new}', 'Низкий'));
        applyPayload({ ...PAYLOAD, entries: { ...PAYLOAD.entries, 'Low\x1f.chat-context-strip': { text: 'Сокращённый' } } });
        const selector = { closest: scope => scope === TERMS.new.scope };
        assert.equal(translateString('Low', selector), 'Сокращённый');
        assert.equal(noticeLine(row(NOTICE)), RU.replace('{old}', 'Макс').replace('{new}', translateString('Low', selector)));
        const option = '[data-mode="low"]';
        const modeButton = { closest: scope => scope === TERMS.new.scope || scope === option };
        applyPayload({ ...PAYLOAD, entries: { ...PAYLOAD.entries, 'Low\x1f.chat-context-strip': { text: 'Сокращённый' },
            [`Low\x1f${option}`]: { text: 'Короткий' } } });
        assert.equal(translateString('Low', modeButton), 'Короткий');
        assert.equal(noticeLine(row(NOTICE)), RU.replace('{old}', 'Макс').replace('{new}', 'Короткий'));
        applyPayload(PAYLOAD);
        // A free value that happens to equal a dictionary key stays as written; only a listed term is translated.
        assert.equal(noticeLine(row({ code: 'c', template: '{n} tasks await {name}.', values: { n: '2', name: 'Low' },
            step: 'try_again', step_text: 'You can try it again.' })), '2 задачи ждут Low. Можно повторить.');
        assert.equal(noticeLine(row({ code: 'c', template: '{n} tasks await {name}.', values: { n: '5', name: 'Low' } })), '5 задач ждут Low.');
        assert.equal(noticeLine(row({ code: 'c', parts: [{ template: '{setting}: {old} → {new}.', values: { setting: 'EXAMPLE_MODE', old: 'Low', new: 'Max' } },
            { template: 'Changed by Ouroboros.', values: {} }] }, 'EXAMPLE_MODE: Low → Max. Changed by Ouroboros.')),
        'EXAMPLE_MODE: было Low, стало Max. Изменено Уроборосом.');
        // A phrase the memory lacks stays English whole, from its English template with its values; its step with it.
        assert.equal(noticeLine(row({ code: 'c', template: 'Unknown {x} phrase.', values: { x: 'Low' }, step: 'try_again',
            step_text: 'You can try it again.' }, 'Unknown Low phrase.')), 'Unknown Low phrase. You can try it again.');
        // A term the memory lacks is a missing word of the phrase.
        assert.equal(noticeLine(row({ ...NOTICE, values: { old: 'Medium', new: 'Low' }, terms: { ...TERMS, old: term('Medium') } })),
            ENGLISH.replace('{old}', 'Medium').replace('{new}', 'Low'));
        assert.equal(noticeLine(row({ code: 'c', line: 'Сказано сервером.' }, 'Said by the server.')), 'Сказано сервером.');
        assert.equal(noticeLine(row({ code: 'c', step: 'try_again', line: 'Старая строка. Можно повторить.' }, 'Older row.')),
            'Старая строка. Можно повторить.');
        // A constant phrase the memory lacks stays English, and its step with it, as the server's line reads.
        assert.equal(noticeLine({ role: 'system', text: 'Older row.', notice: { code: 'c', step: 'try_again', step_text: 'You can try it again.',
            phrase: 'Старая строка.', line: 'Старая строка. Можно повторить.' } }),
            'Older row. You can try it again.');
        // An older row whose notice carries no step text keeps the step its own English line said after the phrase.
        assert.equal(noticeLine({ role: 'system', text: 'Said in this language.', notice: { code: 'c', step: 'try_again', line: 'Said in this language. You can try it again.' } }),
            'Said in this language. You can try it again.');
        assert.equal(noticeLine(row({ code: 'c', template: 'Other {x}.', values: { x: 'q' }, step: 'try_again', step_text: 'You can try it again.', line: 'Другое q. Можно повторить.' },            'Other q. You can try it again.')), 'Other q. You can try it again.');
    } finally { applyPayload(prior); }
    assert.equal(noticeLine(row(NOTICE)), ENGLISH.replace('{old}', 'Max').replace('{new}', 'Low'), 'English paints its English template');
    assert.equal(noticeLine(row({ ...NOTICE, template: 'No mark {old} → {new}.' }, '⚠️ No mark: Max → Low.')), 'No mark Max → Low.',
        'a decorative mark kept in the stored row is not said: the template has none');
});

test('the step locks the phrase to English on a stale miss but a pin survives; slot-only clauses need no key', () => {
    const prior = currentPayload();
    try {
        const stepKey = 'code:notice.step.try_again';
        const entries = { ...PAYLOAD.entries, [stepKey]: { text: 'Старый шаг.', source: 'Different step.', provenance: 'generated' } };
        const notice = { ...NOTICE, step: 'try_again', step_text: 'You can try it again.' };
        applyPayload({ ...PAYLOAD, entries });
        assert.equal(noticeLine(row(notice)), 'New work in this room uses the updated context mode (Max → Low, changed by the owner). You can try it again.');
        const parts = [{ template: '{old} → {new}', values: { old: 'Max', new: 'Low' }, terms: TERMS },
            { template: 'Changed by Ouroboros.' }];
        assert.equal(noticeLine(row({ code: 'c', parts })), 'Макс → Низкий Изменено Уроборосом.');
        for (const [n, expected] of [['-2', '-2 задачи ждут Low.'], ['02', '02 задачи ожидают Low.'], ['-0', '-0 задачи ожидают Low.'],
            ['9007199254740992', '9007199254740992 задачи ожидают Low.']]) {
            assert.equal(noticeLine(row({ code: 'c', template: '{n} tasks await {name}.', values: { n, name: 'Low' } })), expected);
        }
        applyPayload({ ...PAYLOAD, entries: { ...entries, [stepKey]: { ...entries[stepKey], provenance: 'imported' },
            'Pinned line.': { text: 'Закреплено.', source: 'Different line.', provenance: 'owner' } } });
        assert.equal(noticeLine(row({ code: 'c', line: 'Старое серверное слово.' }, 'Pinned line.')), 'Закреплено.');
        assert.equal(noticeLine(row(notice)), 'Для новых задач режим контекста изменён владельцем (Макс → Низкий). Старый шаг.');
    } finally { applyPayload(prior); }
});

test('signed rows, narration and other roles keep their words even with a notice beside them', () => {
    const prior = currentPayload();
    try {
        applyPayload(PAYLOAD);
        for (const extra of [{ system_type: 'reminder' }, { system_type: 'skill_notice' }, { system_type: 'project_notice' },
            { system_type: 'agent_note_received' }, { system_type: 'safety_notice' }, { provenance: 'agent_note' },
            { declared_author: { label: 'System' } }, { narration: true }]) {
            assert.equal(noticeLine(row(NOTICE, 'My own words', extra)), '', JSON.stringify(extra));
        }
        assert.equal(noticeLine({ ...row(NOTICE), role: 'assistant' }), '');
        assert.equal(noticeLine({ role: 'system', text: ENGLISH }), '', 'an older row without a notice keeps the prefix table');
    } finally { applyPayload(prior); }
});

test('saying a row again reports no miss to the generator', () => {
    const prior = currentPayload();
    const reported = [];
    setMissTransport((payload) => { reported.push(payload); return null; });
    try {
        applyPayload({ language: 'ru', english: false, entries: { Low: { text: 'Низкий' } } });
        const line = noticeLine(row({ ...NOTICE, values: { old: 'Max', new: 'Low' } }));
        assert.equal(line, ENGLISH.replace('{old}', 'Max').replace('{new}', 'Low'));
        assert.equal(fmt('A missing {word}.', { word: 'do not report this' }, undefined, { passive: true }), 'A missing do not report this.');
        const paused = 'You paused this task: Keep my words. Its work is retained; Resume continues it.';
        assert.equal(hostSentenceText(paused), paused);
        assert.equal(hostSentenceText('A missing literal sentence.'), 'A missing literal sentence.');
        assert.deepEqual(pendingMisses(), []);
        assert.equal(reported.length, 0);
    } finally { setMissTransport(null); applyPayload(prior); }
});

test('scoped passive lookup suppresses only the wrapped synchronous redraw, even when nested or thrown', async () => {
    const prior = currentPayload();
    try {
        applyPayload({ language: 'ru', english: false, entries: {} });
        assert.equal(withPassiveLookups(() => {
            assert.throws(() => withPassiveLookups(() => { tr('nested', 'Nested label'); throw new Error('test'); }), /test/);
            fmt('Passive {value} label', { value: 'private' });
            return tx('Only a repaint');
        }), 'Only a repaint');
        assert.deepEqual(pendingMisses(), []);
        await withPassiveLookups(async () => { await Promise.resolve(); tr('after', 'After redraw'); });
        assert.deepEqual(pendingMisses(), ['code:after']);
    } finally { applyPayload(prior); }
});

test('a live notice row and its history replay share one identity, whatever language each line was read in', () => {
    const live = { type: 'send_message', is_progress: true, task_id: 't1', role: 'system', narration: false, text: ENGLISH, notice: { ...NOTICE, line: ENGLISH } };
    const replay = { ...live, notice: { ...NOTICE, line: 'Для новых задач режим контекста изменён владельцем (Макс → Низкий).' } };
    assert.equal(summarizeChatLiveEvent(live).dedupeKey, summarizeChatLiveEvent(replay).dedupeKey);
    assert.match(summarizeChatLiveEvent(live).dedupeKey, /^progress:New work in this room/);
    assert.equal(summarizeChatLiveEvent(live).hostProjection.row.text, ENGLISH);
});

function chatFixture() {
    const env = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: [], window: { complete: true } } : { active_direct_turns: [] } }));
    const handlers = new Map();
    // The flat fixture has no CustomEvent: the room's language handler is kept and called by hand, as the event would.
    globalThis.CustomEvent = globalThis.CustomEvent || class { constructor(type, opts) { this.type = type; this.detail = opts?.detail; } };
    const add = window.addEventListener.bind(window);
    window.addEventListener = (type, fn, ...rest) => { if (type === 'ouro:language-changed') handlers.set('language', fn); return add(type, fn, ...rest); };
    let generation = 0;
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId: 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    const nodes = (node) => [node, ...(node?.children || []).flatMap(nodes)];
    const bubbles = () => nodes(messages).filter((node) => node.classList?.contains('chat-bubble') && node.classList.contains('system'));
    return { instance, bubbles, env, handlers, emit: (data) => handlers.get('chat')({ chat_id: 1, ts: '2026-12-17T14:00:00Z', ...data }) };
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

test('a mounted notice keeps its node, and Copy says the language of the moment; the flat fixture cannot show a repainted text', async () => {
    // The flat DOM (chat_dom_fixture.js) keeps a bubble's markup as one string: a repaint of its `.message` is seen in a real
    // browser (tests/test_host_notice_presentation_browser.py, run on the integrated candidate), not here.
    const prior = currentPayload();
    const f = chatFixture();
    try {
        await f.instance.refreshHistory({ revision: 1 });
        f.emit({ ...row({ ...NOTICE, line: ENGLISH }), content: ENGLISH });
        f.emit({ role: 'system', system_type: 'task_error', text: 'This turn stopped on an unexpected error.', content: 'This turn stopped on an unexpected error.',
            notice: { code: 'task_exception', details: 'ValueError: boom', line: 'This turn stopped on an unexpected error.' } });
        const [bubble, other] = f.bubbles();
        assert.match(bubble.innerHTML, /updated context mode \(Max → Low/, 'English paints its English template');
        assert.match(bubble.innerHTML, /<div class="sender">System<\/div>/);
        assert.equal(bubble.dataset.noticePhrase, ENGLISH.replace('{old}', 'Max').replace('{new}', 'Low'));
        assert.equal(bubble.dataset.noticeRow, undefined, 'raw notice stays outside the DOM');
        const copy = bubble.children.find((child) => child.classList.contains('chat-message-copy'));
        assert.equal(await copied(bubble), ENGLISH.replace('{old}', 'Max').replace('{new}', 'Low'));
        applyPayload(PAYLOAD);
        f.handlers.get('language')();
        assert.equal(f.bubbles()[0], bubble, 'the same bubble node');
        assert.equal(bubble.children.find((child) => child.classList.contains('chat-message-copy')), copy, 'the same Copy');
        assert.equal(await copied(bubble), 'Для новых задач режим контекста изменён владельцем (Макс → Низкий).', 'Copy reads its line again at each press');
        assert.equal(await copied(other), 'This turn stopped on an unexpected error.', 'a phrase the memory lacks stays English');
        applyPayload({ language: '', english: true, entries: {} });
        f.handlers.get('language')();
        assert.equal(await copied(bubble), ENGLISH.replace('{old}', 'Max').replace('{new}', 'Low'));
        assert.equal(f.bubbles().length, 2, 'nothing was added');
    } finally { f.instance.destroy(); restoreDom(f.env.prior); applyPayload(prior); }
});
test('language repaint touches only the host sender and preserves a user name equal to a UI word', () => {
    const prior = currentPayload(), env = installDom();
    try {
        const feed = document.createElement('div');
        const draw = createTextBubbles({ feed, chatMedia: { attachCopyControl() {} }, replies: { decorate() {} } });
        for (const [role, meta] of [['system', {}], ['user', { senderLabel: 'System' }]]) {
            const { bubble } = draw('Original body', role, { meta });
            // The flat fixture materializes class selectors without populating their text.
            bubble.querySelector('.sender').textContent = 'System';
            bubble.querySelector('.message').textContent = 'Original body';
            feed.appendChild(bubble);
        }
        const [system, authored] = feed.children;
        const body = system.querySelector('.message');
        applyPayload(PAYLOAD);
        draw.resayNotices();
        assert.equal(system.querySelector('.sender').textContent, 'Система');
        assert.equal(authored.querySelector('.sender').textContent, 'System');
        assert.equal(system.querySelector('.message'), body);
        assert.equal(body.textContent, 'Original body');
        applyPayload({ language: 'en', english: true, entries: {} });
        draw.resayNotices();
        assert.equal(system.querySelector('.sender').textContent, 'System');
        assert.equal(system.querySelector('.message'), body);
    } finally { restoreDom(env.prior); applyPayload(prior); }
});

test('live and replayed root and child cards repaint the same timeline key', () => {
    const prior = currentPayload();
    const env = installDom();
    try {
        const text = ENGLISH.replace('{old}', 'Max').replace('{new}', 'Low');
        for (const history of [false, true]) for (const child of [false, true]) {
            applyPayload({ language: 'en', english: true, entries: {} });
            const evt = { ...row({ ...NOTICE, details: 'Raw facts' }, text), type: 'send_message', is_progress: true, narration: false,
                task_id: 'work', ...(child ? { delegation_role: 'subagent', subagent_role: 'Helper', trace_summary: 'Preserved trace' } : {}) };
            const summary = summarizeChatLiveEvent(evt);
            const record = { items: [] }, ts = '12:00', rawTs = '2026-12-17T12:00:00Z';
            if (history) mergeHistoricalTimelineItem(record, summary, { history_id: '42', ts: rawTs }, ts);
            else updateLiveTimelineItem(record, summary, { ts, rawTs, syntheticKey: summary.dedupeKey, headline: summary.headline });
            const original = record.items[0], identity = [original.lineKey, original.dedupeKey];
            let patched = 0;
            applyPayload(PAYLOAD);
            resayLiveCard(record, (owner) => { assert.equal(owner.items[0], original); assert.equal(owner, record); patched++; });
            assert.equal(patched, 1);
            assert.deepEqual([original.lineKey, original.dedupeKey], identity);
            assert.match(child ? original.body : original.headline, /Макс → Низкий/);
            assert.match(original.fullBody, /Raw facts/);
            if (child) assert.match(original.fullBody, /Preserved trace/);
            applyPayload({ language: 'en', english: true, entries: {} });
            resayLiveCard(record, () => {});
            assert.equal(child ? original.body : original.headline, text);
        }
    } finally { restoreDom(env.prior); applyPayload(prior); }
});
