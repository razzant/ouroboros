// A classic module widget whose entry its route refuses (widget_module.js): the mount fails like any other start, so the
// host that asked for the frame says it. A card in a message keeps its own words with the reason and Retry, and a frame
// that a stop already took leaves nothing behind. Native module entries fail the same way (their file lease refuses).
import assert from 'node:assert/strict';
import test from 'node:test';

import { createChatCards } from '../modules/chat_cards.js';
import { mountModuleWidget } from '../modules/widget_module.js';
import { overlayPage } from './helpers/overlay_page.js';

const flush = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const reply = (status, text) => ({ ok: status < 400, status, text: async () => text, json: async () => JSON.parse(text) });
const TAB = { key: 'clock:face', skill: 'clock', tab_id: 'face', title: 'Clock', revision: '1', generation: 'g1',
    render: { kind: 'module', entry: 'widget.js' } };
const REFUSAL = JSON.stringify({ error: "extension 'clock' not live" });

function page(t, answers) {
    const shown = overlayPage(t), prior = globalThis.fetch;
    globalThis.fetch = async (url) => {
        const answer = answers[String(url)];
        return (typeof answer === 'function' ? answer() : answer) || reply(404, '{}');
    };
    t.after(() => { globalThis.fetch = prior; });
    return shown;
}

test('a card whose widget script is refused keeps its words, says why and starts on Retry', async (t) => {
    let refused = true;
    const shown = page(t, {
        '/api/cards/card_w1': reply(200, JSON.stringify({ card_id: 'card_w1', kind: 'widget', title: 'Clock', fallback_text: 'Ten past ten',
            revision: 1, widget: { skill: 'clock', tab_id: 'face' } })),
        '/api/widgets': reply(200, JSON.stringify({ ui_tabs: [TAB] })),
        '/api/extensions/clock/module/widget.js': () => (refused ? reply(409, REFUSAL) : reply(200, '// the entry')),
        '/api/widgets/asset-leases': reply(200, JSON.stringify({ token: 'route-lease', base_url: '/api/widget-resources/route-lease/',
            expires_in: 120, renew_after: 40 })),
    });
    const cards = createChatCards({ composer: () => null, settleMs: 5, frameNode: (_msg, node) => {
        const bubble = document.createElement('div');
        bubble.append(node);
        return bubble;
    } });
    try {
        const card = cards.buildCard({ type: 'card', role: 'assistant', fallback_text: 'Ten past ten',
            card: { card_id: 'card_w1', kind: 'widget', title: 'Clock', revision: 1 } });
        await flush();
        card.querySelector('[data-card-open]')?.click();
        await flush();
        assert.equal(card.querySelector('.chat-card-fallback')?.textContent, 'Ten past ten', 'the card keeps its own words');
        assert.equal(card.querySelector('[data-card-status-words]').textContent.trim(), "The widget could not start: extension 'clock' not live");
        assert.equal(card.querySelector('.skills-load-error'), null, 'the loader draws nothing of its own into a message');
        assert.ok(shown.asked().includes('The widget could not start: {error}'));
        assert.ok(!shown.asked().some((words) => words.includes('not live')), 'the dictionary is asked for the sentence, never for the answer');
        const retry = card.querySelector('[data-card-retry]');
        assert.ok(retry, 'Retry is offered');
        refused = false;
        retry.click();
        await flush();
        card.querySelector('[data-card-open]')?.click();
        await flush();
        assert.ok(card.querySelector('iframe'), 'the entry answers: the frame is up');
    } finally { cards.destroy(); }
});

test('the mount fails with the route\'s own words and draws nothing', async (t) => {
    let answer = null;
    page(t, { '/api/extensions/clock/module/widget.js': () => answer });
    for (const [status, body, words] of [[409, REFUSAL, "extension 'clock' not live"], [500, 'quill.js: no such file', 'quill.js: no such file'],
        [502, '', 'HTTP 502']]) {
        answer = reply(status, body);
        const mount = document.createElement('div');
        await assert.rejects(mountModuleWidget(mount, TAB, TAB.render), (error) => error.message === words && error.status === status);
        assert.equal(mount.childNodes.length, 0, 'the words are its host\'s to draw');
    }
});

test('a start stopped while its script was refused stays quiet', async (t) => {
    const stop = new AbortController();
    page(t, { '/api/extensions/clock/module/widget.js': () => { stop.abort(); return reply(409, REFUSAL); } });
    const mount = document.createElement('div');
    assert.equal(await mountModuleWidget(mount, TAB, TAB.render, stop.signal), undefined);
    assert.equal(mount.childNodes.length, 0);
});
