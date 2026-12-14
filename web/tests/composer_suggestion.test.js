import assert from 'node:assert/strict';
import test from 'node:test';
import { bindPromptSuggestion } from '../modules/composer_suggestion.js';
import { installDomDouble } from './dom_double.js';

const done = { type: 'task_done', status: 'completed', task_id: 'turn', _is_direct_chat: true, terminal_origin: 'model_final' };

function room(t) {
    const { el, restore } = installDomDouble();
    const hint = el('span', { attrs: { 'data-prompt-suggestion': '' } },
        el('span', { attrs: { 'data-prompt-text': '' } }), el('button', { attrs: { 'data-prompt-tab': '' } }));
    const input = el('textarea');
    input.value = '';
    hint.hidden = true;
    const page = el('div', {}, input, hint);
    let ordinary = true;
    const before = globalThis.fetch;
    const requests = [];
    globalThis.fetch = (_, opts) => new Promise(resolve => requests.push({
        signal: opts.signal, reply: suggestion => resolve({ ok: true, json: async () => ({ suggestion }) }),
    }));
    const preview = bindPromptSuggestion({ input, page, chatId: 1, ready: () => ordinary, insert: text => { input.value = text; } });
    t.after(() => { preview.destroy(); globalThis.fetch = before; restore(); });
    function start(id = 'mine') {
        preview.sent(id);
        preview.typing({ client_message_id: id, activity_id: 'turn' });
        preview.chat({ role: 'assistant', task_id: 'turn', task_terminal_status: 'completed', content: 'Done' });
        return preview.finished(done);
    }
    return { input, hint, button: page.querySelector('[data-prompt-tab]'), preview, requests, start, stage() { ordinary = false; preview.check(); } };
}

test('only the sending turn can ask once, and Escape discards without taking the next Tab', async t => {
    const { input, preview, requests, start, hint } = room(t);
    preview.sent('mine');
    preview.typing({ client_message_id: 'other', activity_id: 'turn' });
    await preview.finished(done);
    await preview.finished({ ...done, _historical: true });
    assert.equal(requests.length, 0);
    const pending = start();
    await preview.finished(done);
    assert.equal(requests.length, 1);
    requests[0].reply('Show the diff');
    await pending;
    assert.equal(hint.hidden, false);
    for (const flags of [{ isComposing: true }, { keyCode: 229 }, { repeat: true }, { shiftKey: true }, { ctrlKey: true }]) {
        assert.ok(!input.emit('keydown', { key: 'Tab', ...flags }).defaultPrevented);
    }
    assert.ok(input.emit('keydown', { key: 'Escape' }).defaultPrevented);
    assert.ok(hint.hidden);
    assert.ok(!input.emit('keydown', { key: 'Tab' }).defaultPrevented);
    assert.equal(input.value, '');
});

test('a late reply cannot replace typed text, a staged file, a newer turn or another sender', async t => {
    const { input, preview, requests, start, hint, stage } = room(t);
    const older = start();
    const newer = start('second');
    requests[1].reply('New words');
    await newer;
    assert.ok(requests[0].signal.aborted);
    requests[0].reply('Stale');
    await older;
    input.emit('keydown', { key: 'ArrowRight' });
    assert.equal(input.value, 'New words');
    input.value = '';
    const pending = start();
    input.value = 'My draft';
    requests[2].reply('Stale');
    await pending;
    assert.ok(hint.hidden);
    assert.equal(input.value, 'My draft');
    input.value = '';
    const other = start();
    preview.chat({ role: 'user', client_message_id: 'another device' });
    requests[3].reply('Outdated');
    await other;
    assert.ok(hint.hidden);
    const last = start();
    stage();
    requests[4].reply('Outdated');
    await last;
    assert.ok(hint.hidden);
});

test('a later answer in the room supersedes a reply still finalizing', async t => {
    const { preview, requests } = room(t);
    preview.sent('mine');
    preview.typing({ client_message_id: 'mine', activity_id: 'turn' });
    preview.chat({ role: 'assistant', task_id: 'turn', task_terminal_status: 'completed', task_phase: 'finalizing' });
    preview.chat({ role: 'assistant', task_id: 'other', task_terminal_status: 'completed' });
    const finish = preview.finished(done);
    requests[0]?.reply('Earlier');
    await finish;
    assert.equal(requests.length, 0);
});

test('a live question or attachment replaces the suggestion, and pressing the key keeps focus', async t => {
    const { hint, button, input, start, requests, preview } = room(t);
    const first = start();
    requests[0].reply('A draft');
    await first;
    preview.chat({ role: 'system', system_type: 'project_question_pointer' });
    assert.ok(hint.hidden);
    const second = start('next');
    preview.delivery();
    requests[1].reply('Before the attachment');
    await second;
    assert.ok(hint.hidden);
    const last = start('last');
    requests[2].reply('After the attachment');
    await last;
    assert.ok(button.emit('mousedown').defaultPrevented);
    button.emit('click');
    assert.equal(input.value, 'After the attachment');
});
