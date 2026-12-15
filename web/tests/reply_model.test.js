// The model that wrote an answer (docs/DESIGN.md "Chat authorship and System rows"): its name after the answer's time,
// live and after a reload alike, only from the row's own `reply_model`; a row without one says nothing.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { markReplyModel } from '../modules/chat_text_bubble.js';
import { installDom, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';

const TS = '2026-12-14T09:31:00Z';

test('the label: `· model` after the time, only on an Ouroboros answer whose row names one, once', () => {
    const { prior } = installDom();
    try {
        const bubble = document.createElement('div');
        const time = document.createElement('div');
        time.className = 'msg-time';
        bubble.append(time);
        const row = { reply_model: 'vendor/model-5' };
        for (const [said, how] of [[row, { role: 'user' }], [row, { role: 'system' }], [row, { role: 'assistant', isProgress: true }],
            [{}, { role: 'assistant' }], [{ reply_model: ' ' }, { role: 'assistant' }], [{ reply_model: { name: 'x' } }, { role: 'assistant' }],
            [undefined, { role: 'assistant' }]]) assert.equal(markReplyModel(bubble, said, how), false);
        assert.equal(time.children.length, 0);
        assert.equal(markReplyModel(bubble, row, { role: 'assistant' }), true);
        const [dot, name] = time.children;
        assert.deepEqual([dot.className, dot.textContent, dot.getAttribute('aria-hidden')], ['msg-time-sep', '·', 'true']);
        assert.deepEqual([name.className, name.textContent], ['msg-model', 'vendor/model-5']);
        assert.equal(markReplyModel(bubble, row, { role: 'assistant' }), false, 'once');
    } finally { restoreDom(prior); }
});

test('chat: the live answer and its reloaded row carry the same name; an unnamed answer has none', async () => {
    const answer = (id, extra = {}) => ({ role: 'assistant', text: `answer ${id}`, ts: TS, chat_id: 1, task_id: `t-${id}`,
        history_id: `chat:${id}`, system_type: '', ...extra });
    const history = [answer('1', { reply_model: 'vendor/model-5' }), answer('2')];
    const env = installDom(async (url) => ({ ok: true, json: async () => String(url).startsWith('/api/chat/history')
        ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
        : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true } }));
    const handlers = new Map();
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send: () => ({ status: 'sent' }) },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        chatId: 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {}, fail() {}, latest: () => null },
    });
    try {
        const feed = document.byId.get('chat-messages');
        await instance.refreshHistory({ revision: 1 });
        const name = (find) => feed.children.find(find)?.querySelector('.msg-time')?.querySelector('.msg-model')?.textContent ?? null;
        assert.equal(name((node) => node.dataset.historyId === 'chat:1'), 'vendor/model-5');
        assert.equal(name((node) => node.dataset.historyId === 'chat:2'), null);
        handlers.get('chat')({ role: 'assistant', chat_id: 1, ts: '2026-12-14T09:32:00Z', task_id: 't-live', content: 'a live answer',
            reply_model: 'vendor/fallback' });
        assert.equal(name((node) => node.dataset.taskId === 't-live'), 'vendor/fallback');
    } finally { instance.destroy(); restoreDom(env.prior); }
});

test('a reply Auto chose the model for says `· Auto · model` and tells its pane which model Auto chose', () => {
    const { prior } = installDom();
    try {
        const bubble = document.createElement('div');
        const time = document.createElement('div');
        time.className = 'msg-time';
        bubble.append(time);
        const heard = [];
        // The fixture's element stub keeps listeners but has no dispatchEvent: catch what the bubble dispatches.
        bubble.dispatchEvent = (event) => { if (event.type === 'ouro:auto-reply' && event.bubbles) heard.push(event.detail); return true; };
        assert.equal(markReplyModel(bubble, { reply_model: 'gpt-6.2-astra', reply_basis: 'auto', ts: TS }, { role: 'assistant' }), true);
        const name = time.children[1];
        assert.deepEqual([name.textContent, name.dataset.basis], ['Auto · gpt-6.2-astra', 'auto']);
        assert.deepEqual(heard, [{ model: 'gpt-6.2-astra', ts: TS }]);
    } finally { restoreDom(prior); }
});
