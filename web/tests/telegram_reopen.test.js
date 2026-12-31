import assert from 'node:assert/strict';
import test from 'node:test';
import { applyPayload, pendingMisses } from '../modules/i18n.js';
import { bindTelegramReopen, REOPEN_AFTER_MS, REOPEN_AFTER_RESTART } from '../modules/telegram_reopen.js';
import { channelVerdict } from '../modules/updates.js';

// A Telegram window left open over a restart (web/modules/telegram_reopen.js): its address is gone, so it says what to
// do. The socket, the notice and Telegram's mark on the page are stand-ins.

function world({ host = 'telegram' } = {}) {
    const target = () => {
        const listeners = new Map();
        return { listeners, addEventListener: (name, fn) => listeners.set(name, fn), removeEventListener: (name) => listeners.delete(name),
            fire: (name) => listeners.get(name)?.() };
    };
    const notices = [], heard = new Map();
    const state = { connected: true, answers: false };
    const doc = { ...target(), documentElement: { dataset: host ? { ouroborosHost: host } : {} }, hidden: false };
    const win = { ...target(), navigator: { onLine: true } };
    const ws = { isConnected: () => state.connected, serverAnswersWhileDown: () => state.answers,
        on: (name, fn) => { heard.set(name, fn); return () => heard.delete(name); } };
    const toast = (words, tone, options) => {
        const notice = { words, tone, options, shown: true, dispose: () => { notice.shown = false; } };
        notices.push(notice);
        return notice;
    };
    const bound = bindTelegramReopen({ ws, win, doc, toast });
    return { notices, doc, win, bound, heard, shown: () => notices.filter((notice) => notice.shown).length,
        lose() { state.connected = false; heard.get('close')?.(); }, open() { state.connected = true; heard.get('open')?.(); },
        answer(value) { state.answers = value; heard.get('server_answers')?.(); } };
}

test('a lost window says once what to do, and the connection\'s return takes that away', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const page = world();
    page.lose();
    t.mock.timers.tick(REOPEN_AFTER_MS - 1);
    page.heard.get('close')();  // each failed attempt ends with its own close: the wait is one, not one for each
    assert.equal(page.notices.length, 0);
    t.mock.timers.tick(1);
    assert.equal(page.shown(), 1);
    assert.match(page.notices[0].words, /Copy any unsent text, close the window and open Ouroboros again from the bot\.$/);
    assert.deepEqual([page.notices[0].tone, page.notices[0].options], ['info', { ttl: 0 }]);
    page.notices[0].dispose();  // its ×
    page.heard.get('close')();
    t.mock.timers.tick(REOPEN_AFTER_MS * 4);
    assert.equal(page.notices.length, 1, 'closed, it stays away for this loss');
    page.open();
    page.lose();
    t.mock.timers.tick(REOPEN_AFTER_MS);
    assert.equal(page.shown(), 1, 'the next loss is told again');
    page.open();
    assert.equal(page.shown(), 0);
    page.lose();
    page.bound.dispose();
    t.mock.timers.tick(REOPEN_AFTER_MS);
    assert.deepEqual([page.shown(), page.heard.size, page.doc.listeners.size, page.win.listeners.size], [0, 0, 0, 0]);
});

test('the wait counts only a shown page of an online device that nothing answers', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    for (const turn of [
        (page, off) => { page.doc.hidden = off; page.doc.fire('visibilitychange'); },
        (page, off) => { page.win.navigator.onLine = !off; page.win.fire(off ? 'offline' : 'online'); },
        (page, off) => page.answer(off),
    ]) {
        const page = world();
        page.lose();
        t.mock.timers.tick(REOPEN_AFTER_MS - 1);
        turn(page, true);
        t.mock.timers.tick(REOPEN_AFTER_MS * 4);
        turn(page, false);
        t.mock.timers.tick(REOPEN_AFTER_MS - 1);
        assert.equal(page.notices.length, 0, 'the return starts the wait anew');
        t.mock.timers.tick(1);
        assert.equal(page.shown(), 1);
        page.answer(true);
        assert.equal(page.shown(), 0, 'a server that answers has kept its address');
    }
});

test('the words are asked for in the interface\'s language with every dictionary, before they are needed', (t) => {
    t.after(() => applyPayload(null));
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const page = world();
    const dictionary = (language) => { applyPayload({ language, revision: 1, entries: {} }); page.win.fire('ouro:language-changed'); };
    dictionary('en');
    assert.deepEqual(pendingMisses(), []);
    for (let read = 0; read < 2; read += 1) {  // each dictionary drops what was asked before it
        dictionary('ru');
        assert.deepEqual(pendingMisses().length, 2);
        assert.ok(pendingMisses().includes(REOPEN_AFTER_RESTART));
    }
});

test('outside Telegram the page says none of this', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const page = world({ host: '' });
    page.lose();
    t.mock.timers.tick(REOPEN_AFTER_MS);
    assert.deepEqual([page.notices.length, page.heard.size, page.doc.listeners.size], [0, 0, 0]);
});

test('Updates promises a page that returns by itself only where the address stays', (t) => {
    const hint = () => channelVerdict({}, 'restarting').hint;
    assert.equal(hint(), 'This page updates itself when the server is back.');
    const before = globalThis.document;
    t.after(() => { globalThis.document = before; });
    globalThis.document = { documentElement: { dataset: { ouroborosHost: 'telegram' } } };
    assert.equal(hint(), REOPEN_AFTER_RESTART);
});
