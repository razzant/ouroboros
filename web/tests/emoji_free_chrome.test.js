// Built-in chrome carries no decorative emoji (DESIGN "Chat authorship and System rows"):
// labels and banners are words, a pictorial control is a monochrome vector (the player's are the set's Regular
// glyphs) whose accessible name follows its state, and an applied owner hurry is a named element, not
// a CSS-only glyph. Authored content is outside this guard.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { createChatInstance } from '../modules/chat.js';
import { applyPayload, currentPayload } from '../modules/i18n.js';
import { restartNoticeText, senderLabel } from '../modules/chat_activity.js';
import { outcomeLine } from '../modules/settings_controls.js';
import { rowById } from '../modules/settings_rows.js';
import { skipReviewButtonHtml } from '../modules/skill_presentation.js';
import { installDom, restoreDom, walkCard } from './chat_dom_fixture.js';
import { fixture as mediaFixture } from './helpers/media_dom.js';
import { FLUENT } from '../modules/fluent_glyphs.js';

const web = new URL('../', import.meta.url);
const read = (path) => readFileSync(new URL(path, web), 'utf8');

test('sender labels and the restart notice are words; any other reload says nothing', () => {
    assert.equal(senderLabel('system', false, 'startup_notice'), 'System');
    assert.equal(senderLabel('system', false, 'task_summary'), 'Task Summary');
    assert.equal(senderLabel('system', false, 'skill_review'), 'Skill Review');
    assert.equal(senderLabel('assistant', true), 'Thought');
    assert.equal(restartNoticeText('sha-change'), 'Restart complete');
    for (const reason of ['sha-unknown', 'ui-source', 'socket-disconnect', 'ws-drop', '']) {
        assert.equal(restartNoticeText(reason), '', reason);
    }
});

test('fixed warning decoration is gone while the tone and words stay', () => {
    // Skip review keeps its warning as the set's glyph beside the words, never an emoji: as rendered, the button's
    // decoration is exactly the set's warning, hidden from the accessible name, which is the words alone.
    const skip = skipReviewButtonHtml('data-skip="1"', 'Skip review');
    const glyph = skip.match(/<span class="skills-skip-glyph" aria-hidden="true">(<svg [^>]*>(.*?)<\/svg>)<\/span>/);
    assert.ok(glyph, skip);
    assert.equal(glyph[2], FLUENT['warning-20-filled']);
    assert.match(glyph[1], /fill="currentColor"/);
    assert.match(skip, /^<button type="button" class="btn btn-default btn-sm skills-skip-btn" data-skip="1">/);
    assert.equal(skip.replace(glyph[0], '').replace(/<[^>]+>/g, ''), 'Skip review');
    assert.doesNotMatch(skip + read('modules/skill_presentation.js'), /\u26a0/);
    // A setting row's save result says the server's warnings in words, in the warning tone, and no decoration is
    // prefixed to either.
    const warned = outcomeLine(rowById('TOTAL_BUDGET'),
        { state: 'saved', effect: 'now', withheld: '', old: 200, new: 150, message: 'Limit is below known spend. Cap lowered.', code: '' });
    assert.equal(warned.text, 'Saved · was 200');
    assert.equal(warned.note, 'Limit is below known spend. Cap lowered.');
    assert.equal(warned.tone, 'warn');
    assert.doesNotMatch(warned.text + warned.note, /\p{Extended_Pictographic}/u);
    assert.match(read('style.css'), /\.chat-delegated-problem \{\s*color: var\(--status-warn-fg\);/);
});

test('an applied owner hurry is a visible, named mark on its card', () => {
    const env = installDom(undefined, { windowEvents: true }), previous = currentPayload();
    const handlers = new Map();
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId: 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    try {
        const ts = '2026-10-10T12:00:00Z';
        handlers.get('chat')({ chat_id: 1, ts, task_id: 'h1', role: 'assistant', is_progress: true,
            text: '💬 Reading the diff', content: '💬 Reading the diff' });
        const card = walkCard(document.byId.get('chat-messages'), 'h1');
        assert.ok(card, 'the task has a live card');
        const mark = card.querySelector('[data-live-hurry]');
        assert.ok(mark, 'the card carries the hurry slot');
        handlers.get('log')({ chat_id: 1, data: { type: 'owner_hurry', task_id: 'h1', phase: 'requested', is_progress: false, ts } });
        assert.equal(card.getAttribute('data-owner-hurry'), '', 'a requested hurry is not an applied one');
        handlers.get('log')({ chat_id: 1, data: { type: 'owner_hurry', task_id: 'h1', phase: 'applied', is_progress: false, ts } });
        assert.equal(card.getAttribute('data-owner-hurry'), '1');
        assert.equal(mark.hidden, false);
        assert.equal(mark.getAttribute('aria-label'), 'Owner hurry applied');
        assert.match(mark.innerHTML, /^<svg [^>]*stroke="currentColor"[^>]*><polygon points="13 19 22 12 13 5 13 19">/);
        const icon = mark.innerHTML;
        applyPayload({ language: 'ru', entries: { 'code:task.chip.owner_hurry_applied': { text: 'Запрос ускорения применён' } } });
        assert.equal(card.querySelector('[data-live-hurry]'), mark);
        assert.deepEqual([mark.innerHTML, mark.hidden, mark.title, mark.getAttribute('aria-label')],
            [icon, false, 'Запрос ускорения применён', 'Запрос ускорения применён']);
    } finally {
        instance.destroy();
        restoreDom(env.prior);
        applyPayload(previous);
    }
    assert.match(read('modules/chat.js'), /<span class="chat-live-hurry" data-live-hurry role="img" hidden><\/span>/);
    assert.doesNotMatch(read('style.css'), /data-owner-hurry\][^{]*::after/);
});

test('player controls are the set\'s glyphs whose icon and name follow mute and play state', async () => {
    const fx = mediaFixture();
    // The control draws exactly this glyph of the set (a path is compared whole, so an empty or another glyph fails).
    const draws = (html, key) => {
        const body = FLUENT[`${key}-20-regular`];
        assert.ok(body?.startsWith('<path d="'), key);
        return html.includes(`${body}</svg>`);
    };
    // The stub keeps the markup a node was given; the drawn player is read from it as built.
    const markupOf = (node) => [node.innerHTML, ...(node.children || []).map(markupOf)].join('');
    try {
        const bubble = fx.controller.buildMediaBubble({ type: 'video', role: 'assistant', video_base64: 'aGVsbG8=', mime: 'video/mp4' });
        const control = (action) => bubble.querySelector(`[data-media-action="${action}"]`);
        const built = markupOf(bubble);
        const button = (action) => built.match(new RegExp(`<button [^>]*data-media-action="${action}"[^>]*>([\\s\\S]*?)</button>`));
        for (const [action, key] of [['play', 'play'], ['mute', 'speaker-2'], ['fullscreen', 'full-screen-maximize'],
            ['repeat', 'arrow-clockwise'], ['download', 'arrow-download']]) {
            assert.ok(control(action).querySelector('svg'), `${action} draws a vector`);
            assert.ok(draws(button(action)?.[1] || '', key), `${action} draws ${key}`);
        }
        // Repeat plays the clip once more from its start, so it is the one turn back, never the looping repeat-all.
        assert.match(button('repeat')[0], /aria-label="Repeat"/);
        const video = bubble.querySelector('video');
        await control('mute').click();
        assert.equal(video.muted, true);
        assert.equal(control('mute').attributes.get('aria-label'), 'Unmute');
        assert.ok(draws(control('mute').innerHTML, 'speaker-mute') && !draws(control('mute').innerHTML, 'speaker-2'), 'muted: the struck speaker');
        await control('mute').click();
        assert.equal(video.muted, false);
        assert.equal(control('mute').attributes.get('aria-label'), 'Mute');
        assert.ok(draws(control('mute').innerHTML, 'speaker-2') && !draws(control('mute').innerHTML, 'speaker-mute'), 'sound on: the speaker');
        await control('play').click();
        assert.equal(video.paused, false);
        assert.equal(control('play').attributes.get('aria-label'), 'Pause');
        assert.ok(draws(control('play').innerHTML, 'pause') && !draws(control('play').innerHTML, 'play'), 'playing: Pause');
    } finally {
        fx.controller.destroy();
        fx.restore();
    }
});
