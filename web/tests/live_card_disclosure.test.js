// The work card's one disclosure (DESIGN §5; owner 17.10, plan P6; refined A 21.10): "Details", its notes count kept
// in its name, is a real button and the only thing that opens the card; the summary band above it and the body below are reading content, which
// neither answers a click nor paints under the pointer (the half-card tint read as a seam on a whole object).
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createChatInstance } from '../modules/chat.js';
import { LIVE_CHEVRON, buildTimelineItemHtml } from '../modules/chat_activity.js';
import { liveCardCountBits } from '../modules/task_phase_chip.js';
import { applyPayload, CODE_PREFIX, currentPayload, setMissTransport } from '../modules/i18n.js';
import { installDom, restoreDom, walkCard } from './chat_dom_fixture.js';

const ROOT = 'root-p6';

function fixture() {
    const env = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { messages: [], window: { complete: true } } : { active_direct_turns: [] } }));
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId: 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    return {
        card: (id) => walkCard(messages, id),
        emit: (row) => handlers.get('chat')({ chat_id: 1, role: 'system', is_progress: true, ts: '2026-10-17T18:40:00Z', ...row }),
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

test('the disclosure count starts at two notes and counts children independently', () => {
    assert.deepEqual(liveCardCountBits(0, 0), []);
    assert.deepEqual(liveCardCountBits(1, 0), []);
    assert.deepEqual(liveCardCountBits(2, 0), ['2 notes']);
    assert.deepEqual(liveCardCountBits(1, 1), ['1 child']);
    assert.deepEqual(liveCardCountBits(3, 2), ['3 notes', '2 children']);
});

test('the summary band is reading content; "Details" is the one disclosure, a real button', () => {
    const f = fixture();
    try {
        f.emit({ role: 'assistant', task_id: ROOT, content: 'Reading the third project', narration: true });
        const card = f.card(ROOT);
        const band = card.querySelector('[data-live-summary-button]');
        const disclosure = card.querySelector('[data-live-disclosure]');
        assert.ok(band, 'the band stays the card\'s timeline anchor');
        assert.equal(band.listeners.get('click'), undefined, 'the band answers no click');
        assert.equal(band.listeners.get('keydown'), undefined, 'nor a key');
        const bandTag = card.innerHTML.match(/<div class="chat-live-summary-button"[^>]*>/)[0];
        assert.doesNotMatch(bandTag, /role=|tabindex=|aria-/, 'no role, tab stop or state on reading content');
        assert.equal(disclosure?.tagName, 'BUTTON');
        const buttonTag = card.innerHTML.match(/<button[^>]*data-live-disclosure[^>]*>/)[0];
        assert.match(buttonTag, /type="button"/);
        assert.match(buttonTag, /aria-controls="chat-live-timeline-root-p6"/, 'it controls the timeline it opens');
        assert.equal(disclosure.getAttribute('aria-expanded'), 'false', 'it states the card\'s state from birth');
        disclosure.click();
        assert.equal(card.dataset.expanded, '1');
        assert.equal(disclosure.getAttribute('aria-expanded'), 'true');
        // The word stays; aria-expanded (and the turned chevron) say open or closed.
        assert.equal(card.querySelector('[data-live-toggle]').textContent, 'Details');
        disclosure.click();
        assert.equal(card.dataset.expanded, '0');
        assert.equal(disclosure.getAttribute('aria-expanded'), 'false');
        assert.equal(card.querySelector('[data-live-toggle]').textContent, 'Details');
    } finally { f.close(); }
});

test('nothing on the work card paints under the pointer but its disclosure, and only for a hovering pointer', () => {
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    assert.doesNotMatch(css, /\.chat-live-summary-button[^{}]*:hover/, 'the summary band never tints (the seam)');
    // Every hover rule of the disclosure sits inside `@media (hover: hover)`: a tap must not leave a tint behind.
    const hovers = [...css.matchAll(/\.chat-live-summary-side:hover/g)];
    assert.ok(hovers.length > 0, 'the disclosure has its own quiet hover');
    for (const { index } of hovers) {
        const before = css.slice(0, index);
        const media = before.lastIndexOf('@media');
        assert.ok(media >= 0 && /^@media \(hover: hover\)/.test(before.slice(media))
            && !/\n\}/.test(before.slice(media)), 'the disclosure hover is gated by (hover: hover)');
    }
    // A finger gets the shared touch minimum around it, without a taller row: the one ui.css recipe.
    const chat = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8');
    assert.match(chat, /class="chat-live-summary-side ui-hit-area" data-live-disclosure/);
    assert.doesNotMatch(css, /\.chat-live-summary-side::after/, 'no second copy of the hit-area recipe');
});

// A line inside the card that unfolds in place says the card's word with the card's chevron after it, turned by the line's
// own state (the owner's choice of 27.11.2026, #4373 item 9); a full text not read yet keeps its own command, Show full,
// until a read succeeds. The label as the line's markup draws it.
const lineLabel = (html) => html.match(/<span class="chat-live-line-expand-label">([\s\S]*?)<\/span>/)?.[1] ?? null;

test('a line unfolds under the card\'s Details and chevron; only a full text not read yet says Show full', () => {
    assert.equal(lineLabel('<span class="chat-live-line-expand-label">Expand</span>'), 'Expand', 'the scanner reads the old word');
    const f = fixture();  // the builder escapes through the document
    try {
        const at = (item, open) => buildTimelineItemHtml({ count: 1, phase: 'result', ...item },
            { groupId: ROOT, expandedLineKeys: new Set(open ? [item.lineKey] : []) });
        const local = { lineKey: 'tools', headline: '2 tool calls', body: '', fullBody: 'read_file · web_search' };
        const owed = { lineKey: 'report', headline: 'Report', body: 'The capped report', truncated: true, fullRef: 'child-1' };
        const details = `Details${LIVE_CHEVRON}`;
        assert.equal(lineLabel(at(local, false)), details, 'closed: the word, then the card\'s chevron');
        assert.equal(lineLabel(at(local, true)), details, 'open: the same word; the line\'s own state turns the chevron');
        assert.match(at(local, true), /data-live-line-toggle="tools"\s+aria-expanded="true"/);
        assert.equal(lineLabel(at(owed, false)), 'Show full', 'a read not made yet is its own command, with no chevron');
        assert.equal(lineLabel(at(owed, true)), details, 'opened, the line folds back in place while its read runs');
        assert.equal(lineLabel(at({ ...owed, fullReadError: 'The saved report is unavailable.' }, false)), 'Show full',
            'a failed read stays owed: pressing it reads again');
        assert.equal(lineLabel(at({ ...owed, fetchedFull: 'The whole report' }, false)), details, 'read once, it unfolds in place');
        // The card's own Details wears the same chevron after its word.
        f.emit({ role: 'assistant', task_id: ROOT, content: 'Reading the third project', narration: true });
        const card = f.card(ROOT);
        // The DOM fixture registers the descendants on the card, without nesting them.
        assert.equal(card.querySelector('[data-live-toggle]').textContent, 'Details');
        const disclosureMarkup = card.innerHTML.match(/<button[^>]*data-live-disclosure[^>]*>([\s\S]*?)<\/button>/)[1];
        assert.equal(disclosureMarkup.split('data-live-toggle></span>')[1]?.trim(), LIVE_CHEVRON,
            'the shared chevron immediately follows the disclosure label');
    } finally { f.close(); }
});

// The card sits where the language overlay never walks, so both words are read through the seam when the line is drawn:
// a translated install shows its own word on the card and on its lines alike (the card's code), escaped as text, and an
// English one keeps Details and Show full (review W3).
test('the card and its lines say Details and Show full in the install\'s language, escaped as text', () => {
    const prior = currentPayload();
    setMissTransport(() => Promise.resolve(null));
    const local = { lineKey: 'tools', headline: '2 tool calls', body: '', fullBody: 'read_file · web_search', count: 1, phase: 'result' };
    const owed = { lineKey: 'report', headline: 'Report', body: 'The capped report', truncated: true, fullRef: 'child-1', count: 1, phase: 'result' };
    const read = (words) => {
        applyPayload(words);  // before the fixture's document, as at boot
        const f = fixture();
        try {
            const at = (item) => lineLabel(buildTimelineItemHtml(item, { groupId: ROOT, expandedLineKeys: new Set() }));
            f.emit({ role: 'assistant', task_id: ROOT, content: 'Reading the third project', narration: true });
            return [at(local), at(owed), f.card(ROOT).querySelector('[data-live-toggle]').textContent];
        } finally { f.close(); }
    };
    try {
        assert.deepEqual(read({ language: '', english: true, entries: {} }), [`Details${LIVE_CHEVRON}`, 'Show full', 'Details']);
        assert.deepEqual(read({ language: 'fr', english: false, entries: {
            [CODE_PREFIX + 'chat.live.details']: { text: 'Détails & co' }, [CODE_PREFIX + 'chat.live.show_full']: { text: 'Tout <lire>' },
        } }), [`Détails &amp; co${LIVE_CHEVRON}`, 'Tout &lt;lire&gt;', 'Détails & co'], 'the same translated word on the card and its line');
    } finally { applyPayload(prior); }
});
