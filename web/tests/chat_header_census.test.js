// The chat header says the server's room (/api/state `rooms`, the work projection) and the owner's own
// unconfirmed sends — never a WS `typing` frame and never a card the projection does not list. A typing
// frame is a submission receipt: it pulls the state at once and retires the linked `Sending...` once that
// read has answered. Cards keep their own words from the census. These cases pin that contract, including
// the incident replay (kind-less subagent typing kept "Thinking..." forever) and the #866 shape where the
// same phantom entry shielded a card from durable reconcile.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { applyPayload, pendingMisses, SCOPE_SEPARATOR } from '../modules/i18n.js';
import { createRoomRetirement, roomSocket } from '../modules/room_retire.js';
import { ElementStub, PREVIEW_SCOPE, installDom, modelChromeOverlay, nextFrame, restoreDom, toastMessages, walkCard } from './chat_dom_fixture.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { projection, room, SERVER_CASES, work } from './work_fixture.js';
import { resumeAttemptWords, workLine } from '../modules/work_status.js';

// The flat fixture's querySelector does not descend; lazily inserted controls
// (the status badge, card internals) need a real descendant lookup.
const originalQuery = ElementStub.prototype.querySelector;
ElementStub.prototype.querySelector = function (selector) {
    const direct = originalQuery.call(this, selector);
    if (direct) return direct;
    for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
    return null;
};
// A chip's status mark (docs/DESIGN.md "Status marks"): its shape and hue, or `none` while it is hidden.
const markOf = (chip) => {
    const mark = chip.firstElementChild;
    return mark && !mark.hidden ? `${mark.dataset.shape}/${mark.dataset.hue}` : 'none';
};

function makeInstance({ details = {}, calls = [], state = { census: null }, chatId = 1, asPanel = false, hook = null,
    latest = () => null, readState = true, windowEvents = false, initiallyConnected = true, retained = false, more = {} } = {}) {
    const env = installDom(async (url) => {
        calls.push(String(url));
        // A test's own answer for one address (held, refused), else the fixture's.
        const hooked = hook && await hook(String(url));
        if (hooked) return hooked;
        const id = String(url).split('/').at(-1);
        if (String(url).startsWith('/api/tasks/')) {
            return details[id]
                ? { ok: true, json: async () => details[id] }
                : { ok: false, status: 404, json: async () => ({ error: 'missing' }) };
        }
        // `state.census` is what a fetched /api/state answers with (null = idle);
        // `state.fail` makes the read reject like a dropped connection.
        if (state.fail) throw new Error('offline');
        // The served document proves the fixture's profile scope (chat_dom_fixture.PREVIEW_SCOPE), so its history
        // answers must prove the same one (gateway/history.py, #3294); an answer without it is a page the core never serves.
        if (String(url).startsWith('/api/chat/history') && state.pages) {
            const cursor = new URL(String(url), 'http://local').searchParams.get('cursor') || 'recent';
            assert.ok(state.pages.has(cursor), cursor);
            return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, ...state.pages.get(cursor) }) };
        }
        if (String(url).startsWith('/api/chat/history') && state.history) {
            return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, messages: state.history, window: { complete: true } }) };
        }
        return { ok: true, json: async () => state.census || { active_direct_turns: [] } };
    }, { windowEvents });
    const handlers = socketListeners();
    let generation = 0;
    let statusReads = 0;
    let connected = initiallyConnected;
    let inst = null;
    const socket = {
        on: handlers.on,
        isConnected: () => connected,
        // On an open socket only the header status derivation reads this input.
        serverAnswersWhileDown: () => { statusReads += 1; return state.serverAnswers === true; },
        send: () => ({ status: state.sendStatus || 'sent', clientMessageId: state.messageId || 'cm-send' }),
    };
    const instance = createChatInstance({
        ws: retained ? roomSocket(socket) : socket,
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {},
        stateSnapshots: {
            begin: () => ({ generation: ++generation, requestedAt: Date.now() }),
            gate() { return Promise.resolve(readState ? this.begin() : null); },
            isCurrent: () => true,
            latest,
            // The page-wide sequencer fans a fetched census into the instance.
            apply: (request, data) => { inst?.hydrateStateSnapshot(data, request.requestedAt); },
        },
        chatId, idPrefix: 'chat', mountEl: env.mount, asPanel, ...more,
    });
    inst = instance;
    const status = () => env.mount.querySelector('.status-badge')?.textContent;
    // Record every header write so a test can prove no transient state blinked.
    const watchStatus = () => {
        const badge = env.mount.querySelector('.status-badge');
        const seen = [];
        const desc = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'textContent');
        Object.defineProperty(badge, 'textContent', {
            configurable: true,
            get() { return desc.get.call(this); },
            set(value) { seen.push(String(value)); desc.set.call(this, value); },
        });
        return seen;
    };
    const settle = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };
    return {
        ...env, handlers, instance, calls, state, status, watchStatus, settle, statusReads: () => statusReads,
        close() { connected = false; handlers.get('close')(); },
        open() { connected = true; handlers.get('open')({ previouslyConnected: true }); },
        // The indicator is created with createElement, so it never lands in the
        // fixture's id index — find it by its class among the message children.
        typingHidden: () => globalThis.document.byId.get('chat-messages').children
            .find((node) => String(node.className || '').includes('typing-bubble'))?.style.display === 'none',
        card: (id) => walkCard(globalThis.document.byId.get('chat-messages'), id),
        // One body: the census rows (the cards' facts) beside the server's room for this chat and one work per row.
        census: (rows, complete, requestedAt = Infinity, serverRoom = null) => instance.hydrateStateSnapshot({
            active_chat_activities: rows,
            active_chat_activities_complete: complete,
            supervisor_ready: true,
            ...body(rows, serverRoom, complete),
        }, requestedAt, ++generation),
    };
    function body(rows, serverRoom = null, complete = true) {
        const mine = rows.filter((row) => Number(row.chat_id ?? 1) === chatId);
        const paused = { budget_paused: 'paused', budget_pausing: 'working', unknown: 'unknown', queued: 'queued' };
        // Each work's shape as the server names it (gateway/work_status.mark_of).
        const marks = { working: 'moving', queued: 'still', paused: 'pause', unknown: 'ring' };
        return projection(chatId, mine.map((row) => {
            const activity = paused[row.phase] || 'working';
            return work(row, { activity, transition: row.phase === 'budget_pausing' ? 'pausing' : 'none', mark: marks[activity] });
        }), serverRoom, complete);
    }
}

test('status disclosure keeps polling and honors a valid scope beside a malformed import', () => {
    const fx = makeInstance({ windowEvents: true, readState: false });
    const poll = () => {
        fx.instance.hydrateStateSnapshot({ supervisor_ready: true, ...structuredClone(SERVER_CASES.direct_preparing) }, Infinity);
        nextFrame();
    };
    try {
        poll();
        const trigger = fx.mount.querySelector('.rw-trigger');
        const badge = fx.mount.querySelector('.status-badge');
        modelChromeOverlay(document, [trigger, badge], [badge]);
        const whole = 'Preparing · Building context';
        const scope = '.rw-trigger[data-open="1"]';
        const irrelevant = '[data-theme-control]';
        const checked = [];
        const invalid = () => { throw new DOMException('Invalid selector', 'SyntaxError'); };
        document.documentElement.matches = selector => {
            checked.push(selector);
            return selector === '[' ? invalid() : false;
        };
        const matched = [];
        const closest = trigger.closest.bind(trigger);
        trigger.closest = selector => {
            if (selector === '[') invalid();
            if (selector === irrelevant || selector === scope) matched.push(selector);
            return selector === scope && trigger.dataset.open === '1' ? trigger : closest(selector);
        };
        // The shared DOM double does not match i18n exclusion attributes on arbitrary elements.
        const badgeClosest = badge.closest.bind(badge);
        badge.closest = selector => selector.includes('[data-i18n-skip]') && badge.hasAttribute('data-i18n-skip')
            ? badge : badgeClosest(selector);
        const label = { text: 'Préparation' }, step = { text: 'Construction du contexte' };
        const partial = { language: 'fr', entries: { Preparing: label, 'code:work.because.turn_context_building': step } };
        applyPayload({ ...partial, entries: { ...partial.entries,
            'code:task.chip.preparing': { text: 'En préparation' },
            [`${whole}${SCOPE_SEPARATOR}[`]: { text: 'Invalide', provenance: 'imported' },
            [`Light${SCOPE_SEPARATOR}[`]: { text: 'Invalide aussi', provenance: 'imported' },
            [`Light${SCOPE_SEPARATOR}${irrelevant}`]: { text: 'Clair', provenance: 'imported' },
            [whole]: { text: 'Préparation · Construction du contexte' },
            [`${whole}${SCOPE_SEPARATOR}${scope}`]: { text: 'Construction du contexte en cours', provenance: 'imported' },
        } });
        nextFrame();
        assert.deepEqual(checked, ['[', irrelevant, scope], 'each selector is parsed once at payload application');
        assert.equal(badge.textContent, 'En préparation');
        assert.equal(badge.dataset.step, step.text);
        assert.equal(trigger.title, 'Préparation · Construction du contexte');
        const name = () => trigger.getAttribute('aria-label');
        assert.equal(name(), 'En préparation · Construction du contexte', 'the name says the badge\'s own word and its step');

        const writes = [];
        const set = trigger.setAttribute.bind(trigger);
        trigger.setAttribute = (attr, value) => { writes.push(attr); set(attr, value); };
        poll();
        assert.equal(trigger.title, 'Préparation · Construction du contexte', 'an equal census cannot promote the translated badge to source');
        assert.deepEqual(writes, [], 'an equal census does not rewrite title or aria-expanded');
        trigger.click();
        assert.equal(name(), 'En préparation · Construction du contexte');
        assert.equal(trigger.title, 'Construction du contexte en cours', 'opening changes the scope without changing the English title');
        trigger.click();
        assert.equal(trigger.title, 'Préparation · Construction du contexte');
        assert.ok(matched.length > 0 && matched.every(selector => selector === scope), 'only candidate scopes match');
        fx.census([], true);
        nextFrame();
        assert.equal(trigger.title, 'Online', 'a fresh census still replaces the old status');
        assert.deepEqual(checked, ['[', irrelevant, scope], 'paint never reparses the dictionary');

        poll();
        applyPayload(partial);
        nextFrame();
        assert.equal(badge.textContent, label.text);
        assert.equal(trigger.title, `${label.text} · ${step.text}`, 'use the translated parts when there is no whole title');
        assert.ok(!pendingMisses().some(key => key.includes(step.text) || key === 'En préparation'),
            'localized compounds and the old code translation never become generator keys');
        applyPayload({ language: 'fr', entries: { Preparing: label } });
        nextFrame();
        assert.equal(badge.dataset.step, 'Building context');
        assert.equal(trigger.title, `${label.text} · Building context`, 'a missing part still reads in English');
        applyPayload({ language: 'en' });
        nextFrame();
        assert.equal(badge.textContent, 'Preparing');
        assert.deepEqual([trigger.title, name()], [whole, whole]);
    } finally { applyPayload({ language: 'en' }); fx.instance.destroy(); restoreDom(fx.prior); }
});

test('word-only status and wait note refresh child scopes without repaints on equal polls', () => {
    const fx = makeInstance({ windowEvents: true, readState: false });
    const poll = (owner = true, activity = 'idle') => { fx.census([], true, Infinity, room(activity, {
        turn: owner ? [{ kind: 'open_question', task_id: 'finished', quiz_id: 'q' }] : [],
    })); nextFrame(); };
    try {
        poll();
        const trigger = fx.mount.querySelector('.rw-trigger'), badge = fx.mount.querySelector('.status-badge');
        const note = trigger.querySelector('.rw-sr');
        modelChromeOverlay(document, [trigger, badge, note], [badge, note]);
        const statusScope = '.rw-trigger[data-open="1"] .status-badge';
        const noteScope = '.rw-trigger[data-open="1"] .rw-sr';
        const ownerScope = '.status-badge[data-owner="1"]';
        const liveScope = '.rw-trigger[data-tone="live"] .rw-sr';
        for (const [node, scope] of [[badge, statusScope], [note, noteScope]]) {
            const closest = node.closest.bind(node);
            node.closest = selector => selector === scope && trigger.dataset.open === '1' ? node : closest(selector);
        }
        const badgeClosest = badge.closest.bind(badge), noteClosest = note.closest.bind(note);
        badge.closest = selector => selector === ownerScope && badge.dataset.owner === '1' ? badge : badgeClosest(selector);
        note.closest = selector => selector === liveScope && trigger.dataset.tone === 'live' ? note : noteClosest(selector);
        const waiting = 'An unanswered question is here';
        applyPayload({ language: 'fr', entries: {
            Online: { text: 'En ligne' },
            [`Online${SCOPE_SEPARATOR}${statusScope}`]: { text: 'Disponible', provenance: 'imported' },
            [`Online${SCOPE_SEPARATOR}${ownerScope}`]: { text: 'Une question', provenance: 'imported' },
            [waiting]: { text: 'Question ouverte' },
            [`${waiting}${SCOPE_SEPARATOR}${noteScope}`]: { text: 'Question dans la liste', provenance: 'imported' },
            [`${waiting}${SCOPE_SEPARATOR}${liveScope}`]: { text: 'Question pendant le travail', provenance: 'imported' },
        } });
        nextFrame();
        const labels = () => {
            // The control's name is what the badge and the note say now, once each, also where the title's scope differs.
            assert.equal(trigger.getAttribute('aria-label'), [badge.textContent, note.hidden ? '' : note.textContent].filter(Boolean).join(' · '));
            return [badge.textContent, note.textContent, trigger.title];
        };
        assert.equal(note.hidden, false);
        assert.deepEqual(labels(), ['Une question', 'Question ouverte', 'En ligne']);
        const name = () => trigger.getAttribute('aria-label');
        assert.equal(name(), 'Une question · Question ouverte');
        trigger.click();
        assert.equal(name(), 'Disponible · Question dans la liste', 'opening changes the badge\'s scope, so the name too');
        assert.deepEqual(labels(), ['Disponible', 'Question dans la liste', 'En ligne']);
        const nodes = [badge.firstChild, note.firstChild];
        poll();
        assert.deepEqual(labels(), ['Disponible', 'Question dans la liste', 'En ligne']);
        assert.equal(badge.firstChild, nodes[0]);
        assert.equal(note.firstChild, nodes[1]);
        trigger.click();
        assert.deepEqual(labels(), ['Une question', 'Question ouverte', 'En ligne']);
        poll(false);
        assert.deepEqual(labels(), ['En ligne', '', 'En ligne'], 'a census alone leaves the old owner scope');
        assert.equal(note.hidden, true);
        poll(true);
        assert.deepEqual(labels(), ['Une question', 'Question ouverte', 'En ligne']);
        poll(true, 'working');
        assert.equal(note.textContent, 'Question pendant le travail', 'same note source under a new live tone');
        poll(true);
        assert.deepEqual(labels(), ['Une question', 'Question ouverte', 'En ligne']);
    } finally { applyPayload({ language: 'en' }); fx.instance.destroy(); restoreDom(fx.prior); }
});

test('a catalog status and wait note do not leak to the next dictionary, but a word-only title keeps its scope', () => {
    const fx = makeInstance({ windowEvents: true, readState: false });
    try {
        fx.census([], true, Infinity, room('working', { turn: [{ kind: 'open_question', task_id: 'finished', quiz_id: 'q' }] }));
        nextFrame();
        const trigger = fx.mount.querySelector('.rw-trigger'), badge = fx.mount.querySelector('.status-badge');
        const note = trigger.querySelector('.rw-sr');
        modelChromeOverlay(document, [trigger, badge, note], [badge, note]);
        for (const node of [badge, note]) {
            const closest = node.closest.bind(node);
            node.closest = selector => selector.includes('[data-i18n-skip]') && node.hasAttribute('data-i18n-skip')
                ? node : closest(selector);
        }
        const scope = '.rw-trigger[data-open="1"]';
        const closest = trigger.closest.bind(trigger);
        trigger.closest = selector => selector === scope && trigger.dataset.open === '1' ? trigger : closest(selector);
        const fr = { language: 'fr', entries: {
            'code:task.chip.working': { text: 'En cours', provenance: 'imported' },
            Working: { text: 'Activité', provenance: 'imported' },
            'code:work.amber.unanswered': { text: 'Une nouvelle question' },
            [`Working${SCOPE_SEPARATOR}${scope}`]: { text: 'Travail dans la liste', provenance: 'imported' },
        } };
        const labels = () => {
            // The control's name is what the badge and the note say now, once each, also where the title's scope differs.
            assert.equal(trigger.getAttribute('aria-label'), [badge.textContent, note.hidden ? '' : note.textContent].filter(Boolean).join(' · '));
            return [badge.textContent, note.textContent, trigger.title];
        };
        applyPayload(fr); nextFrame();
        assert.deepEqual(labels(), ['En cours', 'Une nouvelle question', 'En cours']);
        trigger.click();
        // closest(scope) includes ancestors: the open trigger scopes its own title and the badge inside it.
        assert.equal(badge.closest(scope), trigger);
        assert.deepEqual(labels(), ['Travail dans la liste', 'Une nouvelle question', 'Travail dans la liste']);
        trigger.click();
        assert.deepEqual(labels(), ['En cours', 'Une nouvelle question', 'En cours']);

        const imported = { Working: { text: 'Arbeitet' }, 'An unanswered question is here': { text: 'Offene Frage' } };
        applyPayload({ language: 'de', entries: imported }); nextFrame();
        assert.deepEqual(labels(), ['Arbeitet', 'Offene Frage', 'Arbeitet'], 'missing codes still allow text imports');
        assert.ok(!pendingMisses().some(key => /En cours|Une nouvelle question|Travail dans la liste/.test(key)));
        applyPayload({ language: 'de', entries: { ...imported, 'code:task.chip.working': { text: 'Working' } } }); nextFrame();
        assert.deepEqual(labels(), ['Working', 'Offene Frage', 'Working'], 'the code wins on a tie even when its pin equals English');
        assert.equal(badge.hasAttribute('data-i18n-skip'), true);
        applyPayload({ language: 'de', entries: { ...imported, Working: { text: 'In Arbeit', provenance: 'owner' },
            'code:task.chip.working': { text: 'Working', provenance: 'imported' } } }); nextFrame();
        assert.deepEqual(labels(), ['In Arbeit', 'Offene Frage', 'In Arbeit'], 'a stronger literal correction applies to both');
        assert.ok(!pendingMisses().includes('In Arbeit'));
    } finally { applyPayload({ language: 'en' }); fx.instance.destroy(); restoreDom(fx.prior); }
});

test('a dictionary change repaints boot and reconnect without a new census, and never translates a boot error', () => {
    const fx = makeInstance({ windowEvents: true, readState: false, state: { serverAnswers: true } });
    const error = 'Boot token error: unique local diagnostic';
    const fr = { language: 'fr', entries: {
        'Starting…': { text: 'Démarrage…' }, 'Start failed': { text: 'Échec du démarrage' },
        [error]: { text: 'Not the original error' },
        'code:host_start.step.skills': { text: 'préparation des compétences', provenance: 'imported' },
        'preparing skills': { text: 'Prépare les compétences', provenance: 'imported' },
        'code:host_start.unsaved': { text: 'Le chat attend les données.' },
        'code:room_work.failed.lead': { text: 'Ouroboros n’a pas démarré.' },
        'code:room_work.failed.details': { text: 'Détails' },
        'Reconnecting…': { text: 'Reconnexion…' },
        'code:work.server_answers.step': { text: 'le serveur répond' },
        'code:work.server_answers': { text: 'Le serveur répond mais le direct est indisponible.' },
    } };
    const en = { language: 'en' };
    const set = payload => { applyPayload(payload); nextFrame(); };
    const boot = facts => {
        fx.instance.hydrateStateSnapshot({ supervisor_ready: false, ...projection(1), boot: facts }, Infinity);
        nextFrame();
    };
    try {
        boot({ phase: 'serving', steps: [{ name: 'skills', state: 'running' }] });
        const trigger = fx.mount.querySelector('.rw-trigger'), badge = fx.mount.querySelector('.status-badge');
        const note = fx.mount.querySelector('.rw-note');
        modelChromeOverlay(document, [trigger, badge], [badge]);
        set(fr);
        assert.equal(badge.dataset.step, 'préparation des compétences');
        assert.equal(badge.title, 'préparation des compétences');
        assert.equal(trigger.title, 'Démarrage… · préparation des compétences');
        assert.match(note.textContent, /^Le chat attend les données\./);
        assert.ok(!pendingMisses().some(key => key.includes('préparation des compétences')));
        set({ language: 'fr', entries: { 'preparing skills': { text: 'Prépare les compétences' } } });
        assert.equal(badge.title, 'Prépare les compétences', 'a diagnostic-free title accepts a text-key import');
        set({ language: 'fr', entries: { ...fr.entries, 'preparing skills': { text: 'Prépare les compétences', provenance: 'owner' } } });
        assert.equal(badge.title, 'Prépare les compétences', 'a stronger literal beats the code for a single boot label');
        boot({ phase: 'serving', steps: [{ name: 'skills', state: 'running' }, { name: 'extensions', state: 'running' }] });
        set({ language: 'fr', entries: { ...fr.entries, 'preparing skills · loading extensions': { text: 'Préparation générale' } } });
        assert.equal(badge.title, 'Préparation générale', 'a known whole boot title can replace the composition');
        boot({ phase: 'serving', steps: [{ name: 'skills', state: 'running' }] });
        set(en);
        assert.equal(trigger.title, 'Starting… · preparing skills');
        assert.match(note.textContent, /^The chat opens/);

        boot({ phase: 'failed', error });
        set(fr);
        const failure = fx.mount.querySelector('.rw-failure');
        assert.equal(trigger.title, `Échec du démarrage · ${error}`);
        assert.equal(badge.title, error);
        assert.equal(failure.querySelector('.rw-failure-lead').textContent, 'Ouroboros n’a pas démarré.');
        assert.equal(failure.querySelector('summary').textContent, 'Détails');
        assert.equal(failure.querySelector('.ui-result-details').textContent, error);
        assert.ok(!pendingMisses().some(key => key.includes(error)));

        set(en);
        fx.close();
        nextFrame();
        set(fr);
        assert.equal(trigger.title, 'Reconnexion… · le serveur répond');
        assert.equal(badge.title, 'Le serveur répond mais le direct est indisponible.');
        assert.ok(!pendingMisses().some(key => key.includes('le serveur répond')));
        const title = 'The server answers, but live updates cannot connect.';
        const unscoped = { text: 'Le serveur est disponible sans direct' };
        const badgeClosest = badge.closest.bind(badge);
        badge.closest = selector => selector === '#chat-status' && badge.id === 'chat-status' ? badge : badgeClosest(selector);
        set({ language: 'fr', entries: { ...fr.entries, [title]: unscoped } });
        assert.equal(badge.title, fr.entries['code:work.server_answers'].text, 'an equally ranked text key does not replace this code');
        set({ language: 'fr', entries: { [title]: unscoped } });
        assert.equal(badge.title, unscoped.text, 'an English text key works without the reconnect code');
        set({ language: 'fr', entries: { [title]: unscoped,
            'code:work.server_answers': { text: 'Le direct est indisponible', provenance: 'owner' },
            [`${title}${SCOPE_SEPARATOR}#chat-status`]: { text: 'Direct indisponible', provenance: 'imported' },
        } });
        assert.equal(badge.title, 'Direct indisponible');
        assert.ok(!pendingMisses().some(key => key.includes(unscoped.text)));
        set(en);
        assert.equal(badge.dataset.step, 'server answers');
        assert.equal(trigger.title, 'Reconnecting… · server answers');
        assert.equal(badge.title, 'The server answers, but live updates cannot connect.');
    } finally { applyPayload(en); fx.instance.destroy(); restoreDom(fx.prior); }
});

test('the initial language change keeps Connecting until the chat observes an outage', () => {
    const fx = makeInstance({ windowEvents: true, readState: false, initiallyConnected: false, retained: true });
    try {
        const badge = fx.mount.querySelector('.status-badge');
        const trigger = fx.mount.querySelector('.rw-trigger');
        modelChromeOverlay(document, [trigger, badge], [badge]);
        badge.textContent = 'Connecting…';  // the fixture does not parse the markup's text
        applyPayload({ language: 'fr', entries: { 'Connecting…': { text: 'Connexion…' }, 'Reconnecting…': { text: 'Reconnexion…' } } });
        nextFrame();
        assert.equal(badge.textContent, 'Connexion…');
        assert.equal(trigger.title, 'Connexion…');
        const rooms = createRoomRetirement({ instances: new Map() });
        rooms.suspend(fx.instance);
        applyPayload({ language: 'en' }); nextFrame();
        rooms.restore(fx.instance); nextFrame();
        assert.equal(trigger.title, 'Connecting…', 'return before the first connection still says Connecting');
        applyPayload({ language: 'fr', entries: { 'Reconnecting…': { text: 'Reconnexion…' } } });
        fx.close(); nextFrame();
        assert.equal(badge.dataset.tone, 'offline', 'an observed close still paints an actual reconnect');
        assert.equal(trigger.title, 'Reconnexion…');
    } finally { applyPayload({ language: 'en' }); fx.instance.destroy(); restoreDom(fx.prior); }
});

test('a room returned from Settings during an outage repaints reconnect chrome without an open or census', async () => {
    const fx = makeInstance({ windowEvents: true, readState: false, retained: true, state: { serverAnswers: true, history: [] } });
    const rooms = createRoomRetirement({ instances: new Map() });
    const en = { language: 'en' };
    const fr = { language: 'fr', entries: {
        'Reconnecting…': { text: 'Reconnexion…' },
        'code:work.server_answers.step': { text: 'le serveur répond' },
        'code:work.server_answers': { text: 'Le serveur répond mais le direct est indisponible.', provenance: 'owner' },
    } };
    try {
        const badge = fx.mount.querySelector('.status-badge'), trigger = fx.mount.querySelector('.rw-trigger');
        modelChromeOverlay(document, [trigger, badge], [badge]);
        fx.close(); nextFrame();
        const labels = () => [badge.dataset.step, badge.title, trigger.title];
        const english = ['server answers', 'The server answers, but live updates cannot connect.', 'Reconnecting… · server answers'];
        const french = ['le serveur répond', 'Le serveur répond mais le direct est indisponible.', 'Reconnexion… · le serveur répond'];
        assert.deepEqual(labels(), english);
        // Main defers its opening history read. Count requests only after that page has actually painted.
        const hydrationDeadline = Date.now() + 1000;
        while (!fx.instance.hasPaintedHistory() && Date.now() < hydrationDeadline) await fx.settle();
        assert.ok(fx.instance.hasPaintedHistory(), 'Main painted its opening history page');
        const calls = fx.calls.slice();
        for (const [payload, before, after] of [[fr, english, french], [en, french, english]]) {
            rooms.suspend(fx.instance); // Same leave-then-pause as Main behind Settings.
            assert.equal(fx.instance.ws.paused, true);
            assert.equal(fx.instance.ws.serverAnswersWhileDown(), false, 'the paused view masks the page socket fact');
            applyPayload(payload); nextFrame();
            assert.equal(badge.dataset.step, before[0], 'the away room has not derived a new status');
            rooms.restore(fx.instance); // stay() precedes resume(), which emits no open while the socket is down.
            nextFrame();
            assert.equal(fx.instance.ws.paused, false);
            assert.deepEqual(labels(), after);
        }
        await fx.settle();
        assert.deepEqual(fx.calls, calls, 'retranslating a retained status starts no reads');
    } finally { applyPayload(en); fx.instance.destroy(); restoreDom(fx.prior); }
});

function replayWait(revision, state = 'resolved', waitId = 'earlier') {
    return { chat_id: 7, task_id: 'replay-model-access', role: 'main', system_type: 'task_model_wait',
        wait_id: waitId, revision, task_attempt: 1, state, reason: 'quota', model: 'test', auto_continue: true,
        ts: new Date(Date.UTC(2026, 9, 11, 0, 0, revision)).toISOString(), history_id: `wait:${waitId}:${revision}` };
}

const waitPage = (messages, cursor = 'page:recent', next = null) => ({
    messages, page_cursor: cursor, has_more: next !== null, next_cursor: next, window: { complete: true },
});

for (const mode of ['shown', 'pending', 'hidden']) {
    test(`history in a ${mode} room paints the final status and visits remote sessions a bounded number of times`, async t => {
        let scans = 0;
        const snapshot = { get computers() { scans++; return null; } };
        const rows = [replayWait(1, 'waiting'),
            ...Array.from({ length: 48 }, (_, index) => replayWait(index + 2)),
            replayWait(50, 'waiting', 'current')];
        const pages = new Map([['recent', waitPage(rows)]]);
        const fx = makeInstance({ chatId: 7, asPanel: true, state: { pages }, latest: () => snapshot, readState: false,
            hook(url) { if (mode === 'hidden' && url.startsWith('/api/chat/history')) document.hidden = true; } });
        t.after(() => { fx.instance.destroy(); restoreDom(fx.prior); });
        fx.census([], true, Infinity, room('idle'));
        if (mode !== 'shown') fx.instance.closeTransient(false);
        const feed = document.byId.get('chat-messages');
        const statusWrites = fx.watchStatus();
        const beforeReplay = fx.statusReads();
        scans = 0;
        await fx.instance.refreshHistory({ revision: 1 });
        assert.equal(fx.statusReads() - beforeReplay, 1, 'the nested newest-page draw and the newest read share one status derivation');
        assert.equal(fx.status(), 'Online');
        assert.deepEqual(statusWrites, [], 'the equal derived word stays mounted');
        // The surrounding load and read-receipt writes can still refresh the work list.
        assert.ok(scans > 0 && scans < 12, `remote sessions were scanned ${scans} times for ${rows.length} rows`);
        const card = fx.card('replay-model-access');
        const waits = card.querySelector('.model-waits');
        assert.equal(waits.querySelector('[data-wait-id="earlier"]'), null);
        const editor = waits.querySelector('[data-wait-id="current"]');
        assert.ok(editor?.isConnected, 'the final wait has a mounted editor');
        assert.equal(card.dataset.modelWaiting, '1');
        if (mode === 'hidden') {
            assert.equal(feed.scrollTop, 0, 'hidden replay does not move the feed');
            document.hidden = false;
        }
        const beforeLive = fx.statusReads();
        fx.handlers.get('log')({ chat_id: 7, data: { ...replayWait(51, 'resolved', 'current'), type: 'task_model_wait' } });
        assert.equal(editor.isConnected, false);
        assert.equal(card.dataset.modelWaiting, '0');
        assert.ok(fx.statusReads() > beforeLive, 'a live resolution derives immediately after replay');
    });
}

test('a failed history draw reports the original error and leaves live status and retry available', async t => {
    const fault = new Error('Interrupted history draw');
    const pages = new Map([['recent', waitPage([replayWait(1, 'waiting'), {
        role: 'assistant', text: 'Row whose paint fails', history_id: 'chat:broken', ts: '2026-10-11T00:01:00Z',
    }])]]);
    const fx = makeInstance({ chatId: 7, asPanel: true, state: { pages }, readState: false });
    t.after(() => { fx.instance.destroy(); restoreDom(fx.prior); });
    let attempts = 0;
    const html = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
    t.mock.setter(ElementStub.prototype, 'innerHTML', function (value) {
        if (String(value).includes('Row whose paint fails')) { attempts++; throw fault; }
        html.set.call(this, value);
    });
    const errors = t.mock.method(console, 'error', () => {});
    const beforeFault = fx.statusReads();
    assert.equal((await fx.instance.refreshHistory({ revision: 1 })).painted, false);
    assert.equal(attempts, 1, 'a failed draw of an admitted page is not drawn again by the fallback');
    assert.ok(errors.mock.calls.some(({ arguments: args }) => args.includes(fault)));
    assert.equal(fx.card('replay-model-access').dataset.modelWaiting, '1');
    assert.ok(fx.statusReads() > beforeFault, 'settle the retained card change even when a later row fails');
    const beforeLive = fx.statusReads();
    fx.handlers.get('log')({ chat_id: 7, data: { ...replayWait(2), type: 'task_model_wait' } });
    assert.ok(fx.statusReads() > beforeLive, 'failure releases the status deferral before the next live frame');
    pages.set('recent', waitPage([replayWait(1, 'waiting'), replayWait(2), replayWait(3, 'waiting', 'retry')], 'page:retry', 'before:retry'));
    pages.set('before:retry', waitPage([{ role: 'user', text: 'Older words', history_id: 'chat:older' }], 'page:older'));
    const older = document.byId.get('chat-messages').querySelector('.chat-load-older-btn');
    assert.equal(older.textContent, 'Retry loading messages');
    const press = async () => { for (const handler of older.listeners.get('click')) await handler({ target: older }); };
    const beforeRetry = fx.statusReads();
    await press();
    assert.equal(fx.instance.hasPaintedHistory(), true);
    assert.equal(fx.statusReads() - beforeRetry, 1, 'Retry also derives the header only once');
    assert.ok(fx.card('replay-model-access').querySelector('[data-wait-id="retry"]')?.isConnected);
    await press();
    assert.ok(fx.calls.some(url => url.includes('cursor=before%3Aretry')), 'Retry registered its real continuation');
    assert.ok(document.byId.get('chat-messages').querySelector('[data-history-id="chat:older"]'));
});

for (const chatId of [1, 7]) {
    test(`equal polls don't rewrite the status badge, and changed work still reaches the open list (chat ${chatId})`, () => {
        const fx = makeInstance({ chatId, asPanel: chatId !== 1 });
        const active = room('working', { call: 'working' });
        const row = { activity_id: 'quiet-poll', chat_id: chatId, kind: 'direct_chat' };
        const poll = (name, state = active) => fx.instance.hydrateStateSnapshot({
            supervisor_ready: true, ...projection(chatId, [work(row, { name })], state),
        });
        try {
            poll('Initial work');
            nextFrame();
            fx.mount.querySelector('.rw-trigger').click();
            nextFrame();
            const workName = () => fx.mount.querySelector('.rw-name')?.textContent;
            assert.equal(workName(), 'Initial work');
            const seen = fx.watchStatus();
            const badge = fx.mount.querySelector('.status-badge');
            const writes = [];
            badge.dataset = new Proxy(badge.dataset, {
                set(target, key, value) { writes.push(key); return Reflect.set(target, key, value); },
            });
            const css = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'className');
            Object.defineProperty(badge, 'className', {
                get() { return css.get.call(this); }, set(value) { writes.push('className'); css.set.call(this, value); },
            });
            let title = badge.title;
            Object.defineProperty(badge, 'title', {
                get: () => title, set: value => { writes.push('title'); title = value; },
            });
            const set = badge.setAttribute.bind(badge);
            badge.setAttribute = (name, value) => { writes.push(name); set(name, value); };
            poll('Initial work');
            poll('Renamed work');
            nextFrame();
            assert.deepEqual(seen, [], 'neither poll rewrites the identical status word');
            assert.deepEqual(writes, [], 'neither poll rewrites identical status attributes');
            assert.equal(workName(), 'Renamed work');
            poll('Renamed work', room('working', { transition: 'pausing' }));
            assert.equal(fx.status(), 'Pausing…');
            assert.deepEqual(writes, ['tone'], 'the changed tone is not guarded by the unchanged mark');
            writes.length = 0;
            fx.instance.hydrateStateSnapshot({ ...projection(chatId, [], room('idle')), supervisor_ready: false,
                boot: { phase: 'failed', error: 'The saved facts could not be read' } });
            assert.equal(fx.status(), 'Start failed');
            assert.equal(badge.className, 'status-badge failed');
            assert.equal(badge.title, 'The saved facts could not be read');
            assert.ok(writes.includes('className') && writes.includes('title'), 'the spies see changed class and title');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });

    test(`plain direct work stays neutral and explicit legacy thinking survives (chat ${chatId})`, () => {
        const fx = makeInstance({ chatId });
        const row = { activity_id: 'neutral-call', chat_id: chatId, kind: 'direct_chat', phase: 'working' };
        try {
            fx.handlers.get('chat')({ task_id: row.activity_id, chat_id: chatId, role: 'assistant',
                is_progress: true, content: 'Inspecting current work', ts: '2026-10-11T00:00:00Z' });
            // The header says the server room's exact call (gateway/work_status._call); the card its own chip.
            const show = (facts, expected, call) => {
                fx.census([{ ...row, ...facts }], true, Infinity, room('working', { call }));
                assert.equal(fx.status(), expected);
                assert.equal(fx.card(row.activity_id).querySelector('[data-live-phase]').textContent, expected);
            };
            const detail = () => fx.card(row.activity_id).querySelector('[data-live-phase-detail]');
            show({}, 'Working', 'working');
            show({ phase: 'thinking' }, 'Thinking', 'thinking');
            show({ phase: 'preparing' }, 'Preparing', 'preparing');
            show({ model_activity: { phase: 'response_received' } }, 'Working', 'working');
            assert.equal(detail().textContent, 'Model call: Response received · processing');
            show({}, 'Working', 'working'); // finished call cleared its observation, not the task's work
            assert.equal(detail().hidden, true);
            // Works whose calls differ: the server's room names no call, and the header says Working.
            fx.census([row, { ...row, activity_id: 'another-call', phase: 'preparing' }], true, Infinity, room('working'));
            assert.equal(fx.status(), 'Working', 'different active phases never imply provider reasoning');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });

    test(`a preparing turn's start step rides beside the header word, and its started call clears it (chat ${chatId})`, () => {
        const fx = makeInstance({ chatId });
        const hydrate = (name) => {
            const served = structuredClone(SERVER_CASES[name]);
            fx.state.census = { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true,
                ...served, works: served.works.map((item) => ({ ...item, room: chatId })), rooms: { [chatId]: served.rooms[1] } };
            fx.instance.hydrateStateSnapshot(fx.state.census, Infinity);
            nextFrame();  // the room's control takes the badge's words on its frame
            const badge = fx.mount.querySelector('.status-badge');
            return [badge.textContent, badge.dataset.step, fx.mount.querySelector('.rw-trigger')?.title];
        };
        try {
            assert.deepEqual(hydrate('direct_preparing'), ['Preparing', 'Building context', 'Preparing · Building context']);
            assert.deepEqual(hydrate('direct_requested'), ['Working', '', 'Working']);
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });

    test(`the header says the server's room over mixed census rows; each card keeps its own words (chat ${chatId})`, () => {
        const fx = makeInstance({ chatId });
        const row = { activity_id: 'queued-call', chat_id: chatId, kind: 'direct_chat', phase: 'working',
            model_activity: { phase: 'queued' } };
        const other = { activity_id: 'settling-task', chat_id: chatId, kind: 'managed_task', phase: 'budget_pausing' };
        const chip = (id) => fx.card(id)?.querySelector('[data-live-phase]').textContent;
        try {
            fx.handlers.get('chat')({ task_id: row.activity_id, chat_id: chatId, role: 'assistant',
                is_progress: true, content: 'Waiting for admission', ts: '2026-10-11T00:00:00Z' });
            // One turn works while another settles its Pause: the room works (the server rolls it up so).
            fx.census([row, other], true, Infinity, room('working', { call: 'working' }));
            assert.equal(fx.status(), 'Working');
            assert.equal(chip(row.activity_id), 'Queued', 'the card keeps its own model-call word');
            fx.census([{ ...row, model_activity: undefined }, other], true, Infinity, room('working', { call: 'working' }));
            assert.equal(fx.status(), 'Working', 'a model observation never reorders the room');
            fx.census([row, other], true, Infinity, room('working', { transition: 'pausing' }));
            assert.equal(fx.status(), 'Pausing…', 'every working work settling its Pause: the room says so');
            fx.census([{ ...row, phase: 'budget_paused', pause_cause: 'owner' }], true, Infinity, room('paused'));
            assert.equal(fx.status(), 'Paused', 'the reason (who paused) stays on the row, never in the header');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });

    test(`model observations reach header and card without typing or new polling (chat ${chatId})`, () => {
        const fx = makeInstance({ chatId });
        const row = { activity_id: 'observed-call', chat_id: chatId, kind: 'direct_chat', phase: 'working', task_attempt: 1 };
        const show = (phase, call = 'working') => fx.census([{ ...row, model_activity: { phase, operation_id: 'same',
            invocation_id: 'same-send' } }], true, Infinity, room('working', { call }));
        try {
            fx.handlers.get('chat')({ task_id: row.activity_id, chat_id: chatId, role: 'assistant',
                is_progress: true, content: 'Inspecting current work', ts: '2026-10-11T00:00:00Z' });
            // The room names the exact call the server reads (Sending for a dispatched request, else Working).
            for (const [phase, expected, exact, call] of [
                ['queued', 'Queued', 'Request accepted · waiting for admission', 'working'],
                ['dispatching', 'Sending', 'Preparing request dispatch', 'sending'],
                ['awaiting_response', 'Sending', 'Sending request / waiting for response', 'sending'],
                ['rejoining', 'Rejoining', 'Rejoining the same model operation', 'working'],
                ['response_received', 'Working', 'Response received · processing', 'working'],
            ]) {
                show(phase, call);
                assert.equal(fx.status(), call === 'sending' ? 'Sending' : 'Working');
                assert.equal(fx.card(row.activity_id).querySelector('[data-live-phase]').textContent, expected);
                // The exact phase waits in the card's details, the same card the chip names.
                assert.equal(fx.card(row.activity_id).querySelector('[data-live-phase-detail]').textContent, `Model call: ${exact}`);
                assert.equal(fx.card(row.activity_id).querySelector('[data-wait-id]'), null);
            }
            fx.close();
            assert.equal(fx.status(), 'Reconnecting…');
            fx.handlers.get('chat')({ task_id: row.activity_id, chat_id: chatId, role: 'assistant',
                content: 'Done', system_type: 'task_summary', task_terminal_status: 'completed', ts: '2026-10-11T00:00:01Z' });
            show('queued');
            assert.equal(fx.card(row.activity_id).querySelector('[data-live-phase]').textContent, 'Done');
            assert.notEqual(fx.status(), 'Queued');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });
}

test('incident replay: a finished turn whose subagent typed with no kind returns to Online', async () => {
    const fx = makeInstance();
    try {
        fx.census([], true);
        assert.equal(fx.status(), 'Online');
        // Neither typing frame is liveness: the header must not move.
        fx.handlers.get('typing')({
            chat_id: 1, activity_id: 'a80d495c', kind: 'direct_chat', client_message_id: 'cm1',
        });
        fx.handlers.get('typing')({ chat_id: 1, activity_id: 'fd5c28b5', kind: '' });
        assert.equal(fx.status(), 'Online');

        for (const event of ['running', 'completed']) {
            fx.handlers.get('chat')({
                chat_id: 1, role: 'system', is_progress: true, task_id: 'fd5c28b5',
                subagent_task_id: 'fd5c28b5', parent_task_id: 'a80d495c',
                delegation_role: 'subagent', subagent_event: event,
                content: `child ${event}`, ts: `2026-09-14T10:00:0${event === 'running' ? 0 : 1}Z`,
            });
        }
        fx.handlers.get('chat')({
            chat_id: 1, task_id: 'a80d495c', role: 'assistant', system_type: 'task_summary',
            task_terminal_status: 'completed', content: 'Done', ts: '2026-09-14T10:00:02Z',
        });
        fx.census([], true, Date.now() + 1);
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(fx.status(), 'Online');
        assert.equal(fx.typingHidden(), true);
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

for (const chatId of [1, 7]) {
    const progress = (fx, id) => fx.handlers.get('chat')({ chat_id: chatId, task_id: id,
        role: 'assistant', is_progress: true, content: 'Inspecting the work.', ts: '2026-10-08T10:00:00Z' });
    // The chip's facts: its words, its status mark, the quieter late fact beside it and whether the card settled.
    const observed = fx => id => {
        const card = fx.card(id);
        return { text: card.querySelector('[data-live-phase]').textContent,
            mark: markOf(card.querySelector('[data-live-phase]')),
            secondary: card.querySelector('[data-live-phase-secondary]').textContent, finished: card.dataset.finished };
    };
    test(`R1 census-only outcome reaches the actual full card and updates at the same phase (chat ${chatId})`, () => {
        const fx = makeInstance({ chatId });
        try {
            const id = 'census-outcome', row = { activity_id: id, chat_id: chatId, kind: 'managed_task', phase: 'finalizing' };
            progress(fx, id);
            fx.census([row], true);
            assert.equal(observed(fx)(id).text, 'Finalizing…');
            const failed = { ...row, status: 'failed', root_phase_checkpoint: { post_task_synthesis: 'running' },
                outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed' } } };
            fx.census([failed], true);
            assert.deepEqual(observed(fx)(id), { text: 'Stopped', mark: 'dot/neutral', secondary: 'Finalizing…',
                finished: '0' });
            fx.census([row], true); // Missing optional metadata cannot erase already observed evidence.
            assert.equal(observed(fx)(id).text, 'Stopped');
            fx.census([{ ...failed, status: 'cancelled', outcome_axes: { lifecycle: { status: 'cancelled' } } }], true);
            assert.deepEqual(observed(fx)(id), { text: 'Stopped', mark: 'dot/neutral', secondary: '',
                finished: '1' });
            fx.census([failed], true); // The original in-flight snapshot cannot revive a concluded task.
            assert.equal(observed(fx)(id).text, 'Stopped');
            const later = `${id}-mounted-after-census`;
            fx.census([{ ...failed, activity_id: later }], true);
            progress(fx, later);
            assert.equal(observed(fx)(later).text, 'Stopped');
            assert.equal(observed(fx)(later).secondary, 'Finalizing…');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });

    test(`R1 real close/open parks full cards until each receives a fresh positive activity (chat ${chatId})`, async () => {
        const fx = makeInstance({ chatId });
        try {
            const id = 'late-failure', sibling = 'independent-work', settled = 'already-done';
            progress(fx, id); progress(fx, sibling); progress(fx, settled);
            fx.handlers.get('chat')({ chat_id: chatId, task_id: id, role: 'system', system_type: 'task_summary',
                status: 'failed', task_phase: 'finalizing', content: 'Task failed.', ts: '2026-10-08T10:00:01Z' });
            fx.handlers.get('chat')({ chat_id: chatId, task_id: settled, role: 'system', system_type: 'task_summary',
                status: 'completed', content: 'Task done.', ts: '2026-10-08T10:00:02Z' });
            const failed = { activity_id: id, chat_id: chatId, kind: 'managed_task', phase: 'finalizing', status: 'failed',
                root_phase_checkpoint: { post_task_synthesis: 'running' } };
            const working = { activity_id: sibling, chat_id: chatId, kind: 'managed_task', phase: 'working' };
            fx.census([failed, working], true);
            assert.equal(observed(fx)(id).secondary, 'Finalizing…');
            fx.close();
            const offline = { text: 'Stopped', mark: 'dot/neutral', secondary: 'Activity unconfirmed', finished: '0' };
            assert.deepEqual(observed(fx)(id), offline);
            fx.census([failed, working], true); // A REST answer while the socket is down cannot restore motion.
            assert.deepEqual(observed(fx)(id), offline);
            assert.equal(observed(fx)(sibling).mark, 'ring/ink');
            assert.equal(observed(fx)(settled).text, 'Done');
            assert.equal(observed(fx)(settled).finished, '1');
            fx.state.fail = true; // Open is connectivity, not a successful new census/history read.
            fx.open();
            await fx.settle();
            assert.deepEqual(observed(fx)(id), offline);
            fx.census([], false);
            assert.deepEqual(observed(fx)(id), offline);
            fx.census([working], false);
            assert.equal(observed(fx)(sibling).mark, 'moving/ink');
            assert.deepEqual(observed(fx)(id), offline);
            fx.census([failed], false);
            assert.equal(observed(fx)(id).text, 'Stopped');
            assert.equal(observed(fx)(id).secondary, 'Finalizing…');
            assert.equal(observed(fx)(sibling).mark, 'ring/ink', 'an omitted row is retained as unknown, not reanimated');
            assert.equal(observed(fx)(settled).text, 'Done');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });
}

test('the server room alone moves the header between Thinking... and Online', () => {
    const fx = makeInstance();
    try {
        fx.census([{ activity_id: 'direct-1', chat_id: 1, kind: 'direct_chat', phase: 'thinking' }], true, Infinity,
            room('working', { call: 'thinking' }));
        assert.equal(fx.status(), 'Thinking');
        assert.equal(fx.typingHidden(), false);
        fx.census([], true);
        assert.equal(fx.status(), 'Online');
        assert.equal(fx.typingHidden(), true);
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

// The bubble with three dots stands under the owner's last message until its own answer or card is there; another
// work's card, running above it in every case below, never hides it (docs/DESIGN.md "Room work status").
const typingBubble = () => globalThis.document.byId.get('chat-messages').children
    .find((node) => node.classList.contains('typing-bubble'));
const dots = () => (typingBubble().style.display === 'none' ? '' : typingBubble().firstElementChild.dataset.shape);
const OTHER = { activity_id: 'other', kind: 'managed_task', phase: 'working' };
const MINE = { activity_id: 'mine', kind: 'direct_chat', phase: 'working', client_message_id: 'cm-send' };
const ASKED = { role: 'user', source: 'web', text: 'Check the restart', history_id: 'chat:2', client_message_id: 'cm-send',
    row_address: 'row:1@a#1', ts: '2026-12-16T08:19:00Z' };
const words = (task, extra = {}) => ({ role: 'assistant', task_id: task, text: `Words of ${task}`, history_id: `chat:${task}`,
    ts: '2026-12-16T08:19:30Z', ...extra });
const note = (task, ts) => words(task, { is_progress: true, history_id: `progress:${task}`, ts });
const question = (task, state = 'open') => words(task, { text: 'Which server?', msg_type: 'quiz', history_id: `chat:q-${task}`, row_address: 'row:1@a#9',
    quiz: { quiz_id: `q-${task}`, state, answered_index: state === 'answered' ? 0 : null, options: [{ label: 'The test one' }, { label: 'Both' }] } });
const askedFor = (kind) => ({ turn: [{ kind, task_id: 'mine', quiz_id: 'q-mine' }] });
const receipt = (action, status, target) => ({ ...ASKED, chat_annotation: { action, status, target } });
const atRest = (activity) => ({ activity, live: false });

// ---- the first answer to his words grows out of the dots (chat_status.js); what is seen is tests/test_status_marks_room_browser.py's

/** An engine that animates. The feed is 600 px of a longer one, at its end; a new row is `row(at)`. */
function living(t, chatId = 1, more = {}) {
    const { animate, cloneNode } = ElementStub.prototype, played = [];
    Object.assign(ElementStub.prototype, {
        animate(frames, timing) {
            const track = { row: this, frames, ...timing, cancel() { track.cancelled = true; } };
            track.finished = new Promise((end) => { track.end = end; });
            played.push(track);
            return track;
        },
        cloneNode() { return Object.assign(new ElementStub(this.tagName, this.ownerDocument), { picture: true }); },
    });
    t.after(() => { Object.assign(ElementStub.prototype, { animate, cloneNode }); });
    // Idle at once, so Main has read its history (chat_preview.js) before a test lays the feed out. An engine that cannot
    // say so is asked 50 ms on: on Windows or a loaded machine that is the middle of a test, and its row measures anew.
    globalThis.requestIdleCallback = (look) => queueMicrotask(look);
    t.after(() => { delete globalThis.requestIdleCallback; });
    const fx = makeInstance({ chatId, asPanel: chatId !== 1, more }), { document, window } = globalThis;
    t.after(() => { fx.instance.destroy(); restoreDom(fx.prior); });
    const css = { '--motion-open': '340ms', '--motion-close': '280ms', '--motion-fade': '180ms', '--ease-sheet': 'sheet' };
    const feed = document.byId.get('chat-messages'), box = (top, height, width = 600, left = 20) => ({ top, height, left, width, bottom: top + height, right: left + width });
    document.defaultView = Object.assign(window, { matchMedia: () => ({ matches: feed.still === true }),
        getComputedStyle: () => ({ direction: 'ltr', borderTopLeftRadius: '18px', getPropertyValue: (name) => css[name] || '' }) });
    const at = (node, ...rect) => { node.getBoundingClientRect = () => box(...rect); };
    at(feed, 0, 600);
    feed.clientHeight = 600;
    const typing = typingBubble();
    Object.assign(typing, { offsetWidth: 56, offsetHeight: 47, clientLeft: 1, clientTop: 1 });
    Object.assign(typing.firstElementChild, { offsetLeft: 18, offsetTop: 12 });
    const rows = () => feed.children.filter((node) => node !== typing);
    return { ...fx, feed, at, played, rows,
        /** The rows that opened out of the dots since the last question. */
        grew: async () => { await fx.settle(); return played.splice(0).filter(({ frames }) => frames[0].clipPath).map(({ row }) => row); },
        say(task, extra) { fx.handlers.get('chat')({ ...words(task), content: `Words of ${task}`, chat_id: chatId, ts: '2126-12-16T08:20:00Z', ...extra }); return rows().at(-1); },
        works: (...mine) => fx.census(mine.map((row) => ({ ...row, chat_id: chatId })), true, Infinity, room('working')),
        async send(id) {
            fx.state.messageId = id;
            document.byId.get('chat-input').value = `Message ${id}`;
            document.byId.get('chat-send').listeners.get('click')[0]();
            await fx.settle();
        } };
}
const TAKEN = (task, message) => ({ activity_id: task, kind: 'direct_chat', phase: 'working', client_message_id: message });

for (const chatId of [1, 7]) {
    test(`the first answer to his words grows out of the dots, once; another work's never does (chat ${chatId})`, async (t) => {
        const fx = living(t, chatId);
        fx.say('other', { is_progress: true, content: 'The first step' });  // its card speaks for it
        await fx.send('cm-a');
        fx.works(TAKEN('a', 'cm-a'), OTHER);
        await fx.send('cm-b');
        fx.works(TAKEN('a', 'cm-a'), TAKEN('b', 'cm-b'), OTHER);
        assert.equal(dots(), 'moving');
        fx.say('other', { system_type: 'proactive_message' });
        assert.deepEqual(await fx.grew(), [], 'another work finished first');
        fx.say('a');
        assert.deepEqual(await fx.grew(), [], 'the dots stand for his last words, not for the ones before');
        const answer = fx.say('b', { task_phase: 'finalizing', row_address: 'row:b' });
        assert.deepEqual([await fx.grew(), dots()], [[answer], ''], 'words sent before the work says Done are the answer');
        fx.say('b', { task_phase: 'finalizing', row_address: 'row:b' });
        assert.deepEqual(await fx.grew(), [], 'delivered again it is the same row');
        fx.say('b', { content: 'One more thing' });
        assert.deepEqual(await fx.grew(), [], 'the second answer has no dots to grow out of');
    });
}

test('the dots are lent once, and to a row that comes where they stand', async (t) => {
    const fx = living(t);
    await fx.send('cm-a');
    fx.works(TAKEN('a', 'cm-a'), OTHER);
    const later = fx.say('a', { ts: '2126-12-16T08:21:00Z' });
    assert.deepEqual([await fx.grew(), dots()], [[later], 'moving'], 'another work keeps the dots moving');
    fx.say('a', { content: 'Said before it', ts: '2126-12-16T08:20:30Z' });
    assert.deepEqual([fx.rows().at(-1), await fx.grew()], [later, []], 'words of the same turn that come late, over it');
    await fx.send('cm-b');
    fx.works(TAKEN('b', 'cm-b'), OTHER);
    fx.say('other', { system_type: 'proactive_message', ts: '2126-12-16T08:30:00Z' });
    fx.say('b', { ts: '2126-12-16T08:29:00Z' });
    assert.deepEqual(await fx.grew(), [], 'another work stands where the dots stood');
    await fx.send('cm-c');
    fx.works(TAKEN('c', 'cm-c'));
    const quiz = (state) => fx.handlers.get('quiz')({ ...question('c', state), type: 'quiz', chat_id: 1, ts: '2126-12-16T08:40:00Z' });
    quiz('open');
    assert.deepEqual([(await fx.grew()).length, dots()], [1, ''], 'its question comes out of them');
    quiz('answered');
    fx.works(TAKEN('c', 'cm-c'));
    assert.equal(dots(), 'moving', 'his answer sends it on');
    assert.deepEqual(await fx.grew(), []);
    const answer = fx.say('c', { ts: '2126-12-16T08:41:00Z' });
    assert.deepEqual(await fx.grew(), [answer], 'and what it says then comes out of these');
});

test('at rest nobody looks for an answer among the rows', async (t) => {
    const fx = living(t), rest = () => fx.census([], true, Infinity, room('idle'));
    fx.handlers.get('chat')({ ...ASKED, type: 'chat', chat_id: 1, content: 'Written on the phone', client_message_id: 'cm-a', row_address: 'row:mine', ts: '2126-12-16T08:19:00Z' });
    for (let n = 0; n < 5; n += 1) fx.say('other', { system_type: 'proactive_message', content: `Night report ${n}`, row_address: `row:n${n}` });
    rest();
    await fx.settle();
    const { querySelector } = ElementStub.prototype;
    let asked = 0;
    ElementStub.prototype.querySelector = function (selector) { asked += selector.startsWith('.chat-quote') ? 1 : 0; return querySelector.call(this, selector); };
    t.after(() => { ElementStub.prototype.querySelector = querySelector; });
    rest();
    assert.deepEqual([asked, dots()], [0, '']);
    fx.works(TAKEN('a', 'cm-a'));
    assert.deepEqual([asked > 0, dots()], [true, 'moving'], 'the case: while his words wait, it is looked for');
});

test('an answer still growing is read by nobody; as it stands the room is offered its read', async (t) => {
    let offers = 0;
    const fx = living(t, 7, { onReadingLatest: () => { offers += 1; } });
    await fx.send('cm-a');
    fx.works(TAKEN('a', 'cm-a'));
    const answer = fx.say('a', { row_address: 'row:a', content: 'Words of a' });
    fx.at(globalThis.document.byId.get('chat-input-area'), 560, 40);
    fx.at(answer, 300, 220, 500);
    answer.closest = (selector) => (selector.includes('[data-growing]') && answer.hasAttribute('data-growing') ? answer : null);
    await fx.settle();
    fx.state.pages = new Map([['recent', { messages: [words('a', { history_id: 'chat:a', row_address: 'row:a', ts: '2126-12-16T08:20:00Z' })],
        window: { complete: true, latest_message: { history_id: 'chat:a', out_of_order: false } } }]]);
    const early = await fx.instance.refreshHistory({ revision: 3 });
    assert.deepEqual([answer.dataset.historyId, answer.hasAttribute('data-growing'), early.painted, early.read, offers], ['chat:a', true, true, false, 0]);
    fx.played.forEach((track) => track.end());
    await fx.settle();
    assert.deepEqual([answer.hasAttribute('data-growing'), offers], [false, 1]);
    assert.equal((await fx.instance.refreshHistory({ revision: 3 })).read, true);
});

test('a landing meets the rows where they stand: Find\'s match is not carried away by the answer', async (t) => {
    const fx = living(t), { feed, at } = fx;
    fx.say('other', { system_type: 'proactive_message', row_address: 'row:found' });
    const found = fx.rows().at(-1);
    await fx.send('cm-a');
    fx.works(TAKEN('a', 'cm-a'));
    const answer = fx.say('a');
    // The feed has followed it to its end: 1953 px that the rows above ride.
    at(answer, -1453, 2000, 500);
    at(found, -1600, 40);
    Object.assign(feed, { scrollTop: 3000, scrollHeight: 3600 });
    await fx.settle();
    const ride = fx.played.find(({ row, frames }) => row === answer && frames[0].clipPath);
    assert.ok(ride, 'the case: it grows');
    const drawn = (top) => ({ top, bottom: top + 40, left: 20, right: 620, width: 600, height: 40 });
    found.getBoundingClientRect = () => drawn(ride.cancelled ? -1600 : -819);  // four tenths of the way to go
    const { state } = await fx.instance.revealSource('row:found', undefined, null, { focus: false, locate: () => null });
    assert.deepEqual([state, fx.played.every((track) => track.cancelled), answer.hasAttribute('data-growing')], ['found', true, false], 'all of it has ended');
    assert.ok(Math.abs(feed.scrollTop - (3000 - 1600)) < 100, `it lands on the place the row has: ${feed.scrollTop}`);
});

test('the card of the work that took his words grows out of the dots', async (t) => {
    const fx = living(t);
    await fx.send('cm-a');
    fx.works(TAKEN('a', 'cm-a'));
    fx.say('a', { is_progress: true, content: 'Reading the log' });
    assert.deepEqual(await fx.grew(), [fx.card('a')]);
    fx.say('a', { content: 'Done: nothing breaks' });
    assert.deepEqual(await fx.grew(), [], 'its answer comes under the card, as ever');
});

test('what no frame of the present brought stands at once: history, frames kept for a return, a relation learned later', async (t) => {
    const fx = living(t);
    const asked = async (id) => { await fx.send(id); fx.works(TAKEN(id, id)); assert.equal(dots(), 'moving'); };
    await asked('cm-a');
    fx.close();
    fx.state.history = [{ ...ASKED, client_message_id: 'cm-a', row_address: 'row:a' }, words('cm-a', { history_id: 'chat:a', row_address: 'row:a2', ts: '2126-12-16T08:19:30Z' })];
    fx.open();
    await fx.instance.refreshHistory({ revision: 2 });
    fx.works(TAKEN('cm-a', 'cm-a'));
    assert.deepEqual([await fx.grew(), dots()], [[], ''], 'an answer a reconnect found in history');
    await asked('cm-a2');
    const live = fx.say('cm-a2', { row_address: 'row:a3' });
    assert.deepEqual(await fx.grew(), [live], 'the case: in this same room one that comes live does grow');
    fx.say('cm-a2', { row_address: 'row:a3' });
    assert.deepEqual(await fx.grew(), [], 'and not again as it is delivered again');
    await asked('cm-b');
    globalThis.document.hidden = true;
    fx.say('cm-b');
    assert.deepEqual(await fx.grew(), [], 'nobody sees it come');
    globalThis.document.hidden = false;
    await fx.send('cm-c');
    fx.say('cm-c');
    await fx.settle();
    fx.works(TAKEN('cm-c', 'cm-c'));
    assert.deepEqual([await fx.grew(), dots()], [[], ''], 'a row that stood before its work was known to be his');
    fx.feed.still = true;
    await asked('cm-e');
    fx.played.length = 0;
    fx.say('cm-e');
    await fx.settle();
    assert.deepEqual(fx.played, [], 'with less motion nothing plays');
    fx.feed.still = false;
    fx.census([], true, Infinity, room('idle'));
    fx.handlers.get('chat')({ ...ASKED, type: 'chat', chat_id: 1, content: 'Written on the phone', client_message_id: 'cm-f', row_address: 'row:f', ts: '2126-12-16T08:21:00Z' });
    assert.equal(dots(), '', 'nobody is known to have the words');
    fx.say('f', { is_progress: true, content: 'Reading the log', ts: '2126-12-16T08:22:00Z' });
    fx.works(TAKEN('f', 'cm-f'));
    assert.deepEqual([await fx.grew(), fx.card('f').isConnected], [[], true], 'where no dots stood');
});

test('the row lies in its place whole; its box opens from the dots, and what stood above rides up with it', async (t) => {
    const fx = living(t), { feed, at } = fx;
    await fx.send('cm-a');
    fx.works(TAKEN('a', 'cm-a'));
    const mine = fx.rows().at(-1), above = new ElementStub('div', globalThis.document), gone = new ElementStub('div', globalThis.document);
    for (const node of [gone, above]) { node.className = 'chat-bubble assistant'; feed.insertBefore(node, mine); }
    await fx.settle();
    const answer = fx.say('a');
    // The feed has followed it to its end: 220 px of answer stand where 47 px of dots stood.
    at(gone, -400, 200); at(above, -190, 150); at(mine, 250, 80, 200, 420); at(answer, 344, 220, 500);
    Object.assign(feed, { scrollTop: 1000, scrollHeight: 1600 });
    await fx.settle();
    const { played } = fx, opens = played.find(({ row, frames }) => row === answer && frames[0].clipPath);
    assert.deepEqual([opens.frames[0].clipPath, opens.duration, opens.easing], ['inset(173px 444px 0px 0px round 18px)', 280, 'sheet'], 'the dots, where they stood');
    assert.equal(played.some(({ row, frames }) => row === answer && frames[0].transform), false, 'the row itself never leaves its place, nor lengthens the feed');
    const rides = played.filter(({ frames }) => frames[0].transform === 'translateY(173px)').map(({ row }) => row);
    assert.deepEqual([above, mine, gone].map((node) => rides.includes(node)), [true, true, false], 'what was in sight, no more');
    assert.ok(answer.children.filter((node) => !node.picture).every((node) => rides.includes(node)), 'its words stand in their places in it');
    const picture = answer.children.find((node) => node.picture);
    assert.deepEqual(played.filter(({ row, frames }) => row === picture && 'opacity' in frames[0]).map(({ duration }) => duration), [180], 'the dots melt over them');
    assert.equal(answer.style.overflow, 'hidden');
    played.forEach((track) => track.end());
    await fx.settle();
    assert.deepEqual([answer.children.includes(picture), answer.style.overflow || ''], [false, ''], 'nothing of it is left');

    // A reader who has turned back: nothing above moves, and the box opens where the dots stand.
    fx.played.length = 0;
    await fx.send('cm-b');
    fx.works(TAKEN('b', 'cm-b'));
    const next = fx.say('b');
    at(next, 500, 220, 500);
    Object.assign(feed, { scrollTop: 700, scrollHeight: 1600 });
    await fx.settle();
    assert.equal(fx.played.find(({ row, frames }) => row === next && frames[0].clipPath).frames[0].clipPath, 'inset(0px 444px 173px 0px round 18px)');
    assert.deepEqual(fx.played.filter(({ frames }) => frames[0].transform), []);
    fx.played.length = 0;
    // Another work goes on, so do the dots, under the answer: it comes out from where they stood, and they never leave it.
    await fx.send('cm-b2');
    fx.works(TAKEN('b2', 'cm-b2'), OTHER);
    const amid = fx.say('b2');
    at(amid, 283, 220, 500); at(typingBubble(), 517, 47, 56);
    Object.assign(feed, { scrollTop: 1000, scrollHeight: 1600 });
    await fx.settle();
    assert.equal(dots(), 'moving');
    assert.equal(fx.played.find(({ row, frames }) => row === amid && frames[0].clipPath).frames[0].clipPath, 'inset(234px 444px -61px 0px round 18px)');
    await fx.grew();
    fx.say('b2', { content: 'And one more thing' });
    assert.deepEqual(await fx.grew(), [], 'these dots are no longer his');
    fx.played.length = 0;
    await fx.send('cm-c');
    fx.works(TAKEN('c', 'cm-c'));
    at(fx.say('c'), 900, 220, 500);
    Object.assign(feed, { scrollTop: 300, scrollHeight: 1600 });
    assert.deepEqual(await fx.grew(), [], 'out of sight nothing plays');
});

for (const [chatId, asPanel] of [[1, false], [7, true]]) {
    for (const [name, shape, mine, last = ASKED, under = []] of [
        ['its turn works', 'moving', {}],
        ['its task waits in the queue', 'still', atRest('queued')],
        ['its work is paused', 'still', atRest('paused')],
        ['its turn has answered and still closes', '', {}, ASKED, [words('mine')]],
        ['its answer came from a turn that has left its task queued', '', atRest('queued'), ASKED,
            [words('gone', { reply_to: { address: ASKED.row_address, role: 'user', kind: 'message', snippet: 'Check the restart' } })]],
        ['its work has a card under it', '', {}, ASKED, [note('mine', '2026-12-16T08:19:30Z')]],
        ['its turn asks him', '', { ...atRest('waiting'), ...askedFor('question') }, ASKED, [question('mine')]],
        ['its turn asked him and goes on', '', askedFor('open_question'), ASKED, [question('mine')]],
        ['his answer sent its turn on', 'moving', {}, ASKED, [question('mine', 'answered')]],
        ['another work asked him under it', 'moving', {}, ASKED, [question('other')]],
        ['its work still waits for the answer to an earlier question', 'still', { ...atRest('waiting'), ...askedFor('question') }],
        ['a program wrote under it', 'moving', {}, ASKED, [{ ...ASKED, text: 'Night report', history_id: 'chat:3', client_message_id: 'cm-note',
            row_address: 'row:1@a#2', ts: '2026-12-16T08:19:20Z', declared_author: { kind: 'agent', label: 'Night report' } }]],
        ['a running work took the words', 'moving', null, receipt('mailbox_delivery', 'delivered', 'other')],
        ['the work that took them has read them', 'moving', null, receipt('mailbox_delivery', 'read', 'other')],
        ['the work that took them has answered and works on', '', null, receipt('mailbox_delivery', 'read', 'other'),
            [words('other', { system_type: 'proactive_message' })]],
        ['the work that took them has only written to another work', 'moving', null, receipt('mailbox_delivery', 'read', 'other'),
            [words('other', { system_type: 'relay_entry' })]],
        ['their delivery is not confirmed', '', null, receipt('mailbox_delivery', 'unconfirmed', 'other')],
        ['the work that took them ended without an answer', '', null, receipt('mailbox_delivery', 'unanswered', 'other')],
        ['a turn passed them on', '', null, receipt('steer_task', 'delivered', 'other')],
        ['they went to another room', '', null, receipt('route_to_project', 'scheduled', 'elsewhere')],
        ['no work names it (an older host)', '', { client_message_id: undefined }],
    ]) {
        test(`the owner's last message, ${name}: ${shape || 'no'} dots under it (chat ${chatId})`, async () => {
            const fx = makeInstance({ chatId, asPanel, state: { history: [note('other', '2026-12-16T08:16:00Z'), last, ...under] } });
            try {
                await fx.instance.refreshHistory({ revision: 1 });
                const rows = [OTHER, ...(mine ? [MINE] : [])].map((row) => ({ ...row, chat_id: chatId }));
                fx.instance.hydrateStateSnapshot({ active_chat_activities: rows, active_chat_activities_complete: true, supervisor_ready: true,
                    ...projection(chatId, rows.map((row) => work(row, row.activity_id === 'mine' ? mine : {})), room('working')) }, Infinity);
                assert.equal(markOf(fx.card('other').querySelector('[data-live-phase]')), 'moving/ink');
                assert.equal(dots(), shape);
            } finally { fx.instance.destroy(); restoreDom(fx.prior); }
        });
    }

    test(`the dots start with Send, and only their own answer, card or a lost connection touches them (chat ${chatId})`, async () => {
        const fx = makeInstance({ chatId, asPanel });
        const say = (task, extra) => fx.handlers.get('chat')({ ...words(task), content: `Words of ${task}`, chat_id: chatId, ...extra });
        const works = (...rows) => fx.census(rows.map((row) => ({ ...row, chat_id: chatId })), true, Infinity, room('working'));
        const send = async (id) => {
            fx.state.messageId = id;
            globalThis.document.byId.get('chat-input').value = `Message ${id}`;
            globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
            await fx.settle();
        };
        try {
            say('other', { is_progress: true });
            works(OTHER);
            assert.equal(dots(), '', 'a running card speaks for its room while no message waits');
            await send('cm-send');
            assert.equal(dots(), 'moving');
            const seen = [], style = typingBubble().style;
            typingBubble().style = new Proxy(style, { set(target, key, value) { seen.push(value); return Reflect.set(target, key, value); } });
            say('other', { is_progress: true, content: 'The next step' });
            works(OTHER, MINE);  // the turn that took the words is listed: the send is settled
            say('other', { is_progress: true, content: 'One more step' });
            assert.deepEqual([dots(), seen], ['moving', []], 'another card\'s frames never blink the dots');
            fx.close();
            assert.equal(dots(), 'still', 'without a connection nothing is seen to move');
            fx.open();
            works(OTHER, MINE);
            assert.equal(dots(), 'moving');
            seen.length = 0;
            say('mine', { ts: '2126-12-16T08:20:00Z' });
            assert.deepEqual([dots(), seen], ['', ['none']], 'the answer takes the bubble\'s place in one write');
            works(OTHER, MINE, { activity_id: 'wake', kind: 'direct_chat', phase: 'working' });
            assert.equal(dots(), '', 'work that answers nobody still leaves the word to a running card');
            fx.close();
            fx.state.sendStatus = 'queued';
            await send('cm-offline');
            assert.equal(dots(), '', 'a message that has not left shows no dots');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });

    for (const other of [true, false]) {
        test(`a send cut off by a lost connection has no dots until a work names it (${other ? 'a card' : 'nothing else'} runs, chat ${chatId})`, async () => {
            const fx = makeInstance({ chatId, asPanel });
            const works = (...rows) => fx.census([...(other ? [OTHER] : []), ...rows].map((row) => ({ ...row, chat_id: chatId })), true, Infinity,
                room(other || rows.length ? 'working' : 'idle'));
            try {
                if (other) fx.handlers.get('chat')({ ...words('other'), content: 'Words of other', chat_id: chatId, is_progress: true });
                works();
                globalThis.document.byId.get('chat-input').value = 'Check the restart';
                globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
                await fx.settle();
                assert.equal(dots(), 'moving');
                fx.close();
                const mine = globalThis.document.byId.get('chat-messages').children.find((node) => node.dataset.clientMessageId === 'cm-send');
                assert.ok(mine.querySelector('[data-unconfirmed-action]'), 'its row offers to send it again');
                assert.equal(dots(), '', 'nobody is known to have the words');
                fx.open();
                works();
                assert.equal(dots(), '', 'the connection alone proves nothing');
                works(MINE);
                assert.equal(dots(), 'moving', 'a work that names it does');
            } finally { fx.instance.destroy(); restoreDom(fx.prior); }
        });
    }

    for (const [choice, shape, status] of [['retry', 'moving', 'Sending'], ['discard', '', 'Online']]) {
        test(`a send in doubt, then ${choice}: ${shape || 'no'} dots, and the bar says ${status} (chat ${chatId})`, async () => {
            const fx = makeInstance({ chatId, asPanel });
            try {
                fx.census([], true, Infinity, room('idle'));
                globalThis.document.byId.get('chat-input').value = 'Check the restart';
                globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
                await fx.settle();
                fx.close();
                fx.open();
                fx.census([], true, Infinity, room('idle'));
                const mine = globalThis.document.byId.get('chat-messages').children.find((node) => node.dataset.clientMessageId === 'cm-send');
                mine.querySelector(`[data-unconfirmed-action="${choice}"]`).click();
                assert.deepEqual([dots(), fx.status()], [shape, status]);
                fx.census([], true, Infinity, room('idle'));
                assert.deepEqual([dots(), fx.status()], [shape, status], 'and the next read says the same');
                // The host had it all along: it starts no turn, its saved row ends the wait.
                fx.state.history = [{ ...ASKED, chat_id: chatId, row_address: `row:${chatId}@a#1`, ingress_accepted: true, ingress_dispatched: true }];
                await fx.instance.refreshHistory({ revision: 2 });
                await fx.settle();
                assert.deepEqual([dots(), fx.status()], ['', 'Online']);
            } finally { fx.instance.destroy(); restoreDom(fx.prior); }
        });
    }

    test(`a receipt or a question that arrives alone repaints the dots at once, in a window that sent nothing too (chat ${chatId})`, async () => {
        const fx = makeInstance({ chatId, asPanel });
        const said = (row) => fx.handlers.get('chat')({ ...row, content: row.text, chat_id: chatId });
        const receive = (row, status) => fx.handlers.get('message_annotation')({ type: 'message_annotation', annotation_type: 'routing_ack',
            chat_id: chatId, client_message_id: row.client_message_id, source_row_address: row.row_address, action: 'mailbox_delivery', status, target: 'other' });
        const later = { ...ASKED, text: 'And the test server', history_id: 'chat:5', client_message_id: 'cm-later', row_address: 'row:1@a#5', ts: '2026-12-16T08:20:00Z' };
        try {
            said(note('other', '2026-12-16T08:16:00Z'));
            fx.census([{ ...OTHER, chat_id: chatId }], true, Infinity, room('working'));
            said(ASKED);
            assert.equal(dots(), '', 'nothing yet says who has the words');
            receive(ASKED, 'delivered');
            assert.equal(dots(), 'moving');
            fx.handlers.get('quiz')({ ...question('other'), type: 'quiz', content: 'Which server?', chat_id: chatId });
            assert.equal(dots(), '', 'its question takes the place of the dots');
            fx.close();
            assert.equal(dots(), '', 'and keeps it while nobody can say whether it still stands');
            fx.open();
            fx.census([{ ...OTHER, chat_id: chatId }], true, Infinity, room('working'));
            assert.equal(dots(), '');
            fx.handlers.get('quiz_state')({ type: 'quiz_state', task_id: 'other', quiz_id: 'q-other', state: 'answered', answered_index: 0 });
            assert.equal(dots(), 'moving', 'answered, it gives the place back');
            said(later);
            receive(later, 'delivered');
            assert.equal(dots(), 'moving', 'an earlier question answers no later message');
            receive(later, 'unanswered');
            assert.equal(dots(), '');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });
}

test('with no card running, work that answers no message here still shows moving dots, an answered turn does not', () => {
    const fx = makeInstance();
    try {
        fx.handlers.get('chat')({ ...ASKED, content: ASKED.text, chat_id: 1 });
        fx.handlers.get('chat')({ ...words('mine'), content: 'It holds.', chat_id: 1 });
        fx.census([{ ...MINE, chat_id: 1 }], true, Infinity, room('working'));
        assert.deepEqual([fx.status(), dots()], ['Working', ''], 'the turn still closes under its own answer');
        fx.census([{ ...MINE, chat_id: 1 }, { activity_id: 'wake', chat_id: 1, kind: 'direct_chat', phase: 'working' }], true, Infinity, room('working'));
        assert.equal(dots(), 'moving');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

for (const withdrawBeforeMount of [false, true]) {
    test(`R2 terminal census precedes its card, withdrawal first=${withdrawBeforeMount}`, async () => {
        const fx = makeInstance();
        try {
            const id = 'early-cancel', row = { activity_id: id, chat_id: 1, kind: 'managed_task', phase: 'finalizing',
                status: 'cancelled', root_phase_checkpoint: { post_task_synthesis: 'running' } };
            fx.census([row], true);
            if (withdrawBeforeMount) fx.census([], true);
            fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', is_progress: true,
                content: 'A progress frame already in transit.', ts: '2026-10-08T10:00:00Z' });
            const card = fx.card(id);
            assert.ok(card);
            assert.equal(card.dataset.finished, '1');
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Stopped');
            assert.equal(markOf(card.querySelector('[data-live-phase]')), 'dot/neutral');
            fx.census([row], true);
            fx.census([], true);
            await fx.settle();
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Stopped');
            assert.equal(card.dataset.finished, '1');
            assert.equal(fx.calls.filter(url => url.endsWith(`/api/tasks/${id}`)).length, 0, 'the known outcome needs no rescue read');
            const fresh = { activity_id: 'independent', chat_id: 1, kind: 'managed_task', phase: 'working', status: 'running' };
            fx.census([fresh], true);
            fx.handlers.get('chat')({ chat_id: 1, task_id: 'independent', role: 'assistant', is_progress: true,
                content: 'A different task is running.', ts: '2026-10-08T10:00:01Z' });
            assert.equal(fx.card('independent').dataset.finished, '0');
            assert.equal(markOf(fx.card('independent').querySelector('[data-live-phase]')), 'moving/ink');
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });
}

for (const firstCarrier of ['narration', 'metrics', 'tool span']) {
    test(`R3 a cached terminal keeps initial authored content after ${firstCarrier}`, () => {
        const fx = makeInstance();
        try {
            const id = 'initial-content';
            fx.census([{ activity_id: id, chat_id: 1, kind: 'managed_task', phase: 'working', status: 'cancelled' }], true);
            if (firstCarrier !== 'narration') {
                fx.handlers.get('log')({ chat_id: 1, data: { task_id: id, ts: '2026-10-08T10:00:00Z',
                    ...(firstCarrier === 'metrics' ? { type: 'task_metrics_event', tool_calls: 1 }
                        : { type: 'tool_call_started', tool: 'read_file', tool_call_id: 'initial-span' }) } });
                assert.equal(fx.card(id).querySelector('[data-live-phase]').textContent, 'Stopped');
                assert.equal(markOf(fx.card(id).querySelector('[data-live-phase]')), 'dot/neutral');
            }
            const text = 'I found the relevant state transition.';
            fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', system_type: 'model_narration',
                is_progress: true, narration: true, content: text, ts: '2026-10-08T10:00:01Z' });
            const card = fx.card(id);
            assert.equal(card.querySelector('[data-live-title]').textContent, text);
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Stopped');
            assert.equal(card.dataset.finished, '1');
            assert.equal(markOf(card.querySelector('[data-live-phase]')), 'dot/neutral');
            assert.ok(card.querySelector('[data-live-timeline]').children.length > 0, 'initial content reaches the timeline renderer');
            const count = card.querySelector('[data-live-count]').textContent;
            fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', is_progress: true, narration: true,
                content: 'Late progress must not replace the established finished card.', ts: '2026-10-08T10:00:02Z' });
            assert.equal(card.querySelector('[data-live-title]').textContent, text);
            assert.equal(card.querySelector('[data-live-count]').textContent, count);
            assert.equal(fx.calls.filter(url => url.endsWith(`/api/tasks/${id}`)).length, 0);
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    });
}

for (const [status, label, mark] of [['completed', 'Done', 'dot/ok'], ['failed', 'Stopped', 'dot/neutral']]) {
    test(`R3 off-screen ${status} card rematerializes with its retained narrative`, async () => {
        const id = 'evicted-root', text = 'Reading the repository before completion';
        const progress = { chat_id: 1, task_id: id, role: 'assistant', is_progress: true, narration: true,
            text, content: text, ts: '2026-10-08T10:00:00Z', history_id: 'old-progress', history_position: { source: 'progress', offset: 1 } };
        const terminal = { chat_id: 1, task_id: id, role: 'assistant', system_type: 'task_summary', status,
            task_terminal_status: status, text: 'Finished', content: 'Finished', ts: '2026-10-08T10:00:05Z',
            history_id: 'old-terminal', history_position: { source: 'chat', offset: 2 } };
        const page = (messages, cursor, next = null) => ({ messages, progress: [], page_cursor: cursor,
            next_cursor: next, has_more: Boolean(next), window: { complete: !next }, coverage: null });
        const pages = new Map([['recent', page([progress, terminal], 'recent-first')]]);
        const fx = makeInstance({ state: { pages, census: { active_chat_activities: [],
            active_chat_activities_complete: true, supervisor_ready: true } } });
        const descriptor = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
        const rect = ElementStub.prototype.getBoundingClientRect, rects = ElementStub.prototype.getClientRects, rendered = [];
        Object.defineProperty(ElementStub.prototype, 'innerHTML', { ...descriptor,
            set(value) { rendered.push(String(value)); descriptor.set.call(this, value); } });
        const settle = async () => { for (let n = 0; n < 30; n += 1) await new Promise(resolve => setTimeout(resolve, 0)); };
        try {
            fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', is_progress: true, narration: true,
                content: text, ts: progress.ts });
            fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', system_type: 'task_summary',
                task_terminal_status: status, content: 'Finished', ts: terminal.ts });
            fx.open(); await settle();
            const original = fx.card(id);
            assert.ok(original);
            const messages = globalThis.document.byId.get('chat-messages');
            ElementStub.prototype.getBoundingClientRect = function () { return this === messages || this === fx.mount
                ? { top: 0, bottom: 800, left: 0, right: 1000, width: 1000, height: 800 }
                : { top: -5000, bottom: -4980, left: 0, right: 100, width: 100, height: 20 }; };
            ElementStub.prototype.getClientRects = function () { return [this.getBoundingClientRect()]; };
            pages.set('recent', page([{ chat_id: 1, role: 'user', text: 'A newer request', content: 'A newer request',
                ts: '2026-10-08T10:10:00Z', history_id: 'newer-owner', history_position: { source: 'chat', offset: 9 } }],
                'recent-second', 'older-first'));
            pages.set('older-first', page([progress, terminal], 'older-first'));
            fx.close(); fx.open(); await settle();
            assert.equal(fx.card(id), null, 'the real history owner evicts the finished off-screen card');
            rendered.length = 0;
            const older = messages.querySelector('.chat-load-older-btn');
            assert.equal(older.hidden, false);
            older.listeners.get('click')[0]({ target: older }); await settle();
            const restored = fx.card(id);
            assert.ok(restored, 'Load more history restores the retained work');
            assert.notEqual(restored, original);
            assert.equal(restored.querySelector('[data-live-title]').textContent, text);
            assert.equal(restored.querySelector('[data-live-count]').textContent, '2 notes');
            assert.equal(restored.querySelector('[data-live-phase]').textContent, label);
            assert.equal(markOf(restored.querySelector('[data-live-phase]')), mark);
            assert.equal(restored.dataset.finished, '1');
            assert.equal(restored.dataset.ts, String(Date.parse(progress.ts)));
            assert.ok(rendered.some(value => value.includes(text) && value.includes('chat-live-line')));
        } finally {
            fx.instance.destroy(); restoreDom(fx.prior);
            ElementStub.prototype.getBoundingClientRect = rect; ElementStub.prototype.getClientRects = rects;
            Object.defineProperty(ElementStub.prototype, 'innerHTML', descriptor);
        }
    });
}

test('R2 a terminal census retires only its linked Sending receipt without a typing frame', async () => {
    const fx = makeInstance();
    try {
        fx.census([], true);
        const input = globalThis.document.byId.get('chat-input');
        const send = () => globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
        input.value = 'Complete this request'; send(); await fx.settle();
        assert.equal(fx.status(), 'Sending');
        const row = { activity_id: 'completed-before-receipt', client_message_id: 'cm-send', chat_id: 1,
            kind: 'direct_chat', phase: 'thinking', status: 'completed',
            root_phase_checkpoint: { post_task_synthesis: 'completed' } };
        fx.census([row], true);
        assert.equal(fx.status(), 'Online');
        fx.state.messageId = 'second-send'; input.value = 'Another request'; send(); await fx.settle();
        fx.census([row], true);
        assert.equal(fx.status(), 'Sending', 'an old completion cannot retire a different request');
        fx.census([{ activity_id: 'second', client_message_id: 'second-send', chat_id: 1,
            kind: 'direct_chat', phase: 'thinking' }], true, Infinity, room('working', { call: 'thinking' }));
        assert.equal(fx.status(), 'Thinking');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

test('R2 only fresh connected child activity releases disconnect uncertainty; replay, waits and terminals stay factual', async () => {
    const fx = makeInstance();
    try {
        const root = { activity_id: 'parent', chat_id: 1, kind: 'managed_task', phase: 'working' };
        const childFrame = { chat_id: 1, task_id: 'child', subagent_task_id: 'child', root_task_id: 'parent',
            parent_task_id: 'parent', delegation_role: 'subagent', subagent_role: 'research', subagent_event: 'running',
            role: 'system', is_progress: true, content: 'Inspecting the evidence.', ts: '2026-10-08T10:00:00Z' };
        fx.handlers.get('chat')({ chat_id: 1, task_id: 'parent', role: 'assistant', is_progress: true,
            content: 'Working with a child.', ts: '2026-10-08T09:59:00Z' });
        fx.handlers.get('chat')(childFrame);
        fx.census([root], true);
        const phase = () => fx.card('child').querySelector('[data-live-phase]');
        assert.equal(markOf(phase()), 'moving/ink');
        fx.close();
        assert.equal(phase().textContent, 'Activity unconfirmed');
        fx.handlers.get('chat')({ ...childFrame, content: 'Already buffered before the socket closed.' });
        assert.equal(markOf(phase()), 'ring/ink');
        const historyText = 'Retained history-only child evidence';
        fx.state.history = [{ ...childFrame, subagent_event: 'progress', history_id: 'progress:r2-child', text: historyText, content: historyText,
            ts: '2026-10-08T10:00:00.500Z', is_progress: true }];
        fx.state.census = { active_chat_activities: [root], active_chat_activities_complete: true, supervisor_ready: true };
        fx.open(); await fx.instance.refreshHistory({ revision: 1 }); await fx.settle();
        const replayed = fx.card('child');
        if (replayed.dataset.expanded !== '1') replayed.querySelector('[data-live-disclosure]').listeners.get('click')[0]({});
        const rendered = node => [node.textContent, node.innerHTML, ...node.children.map(rendered)].join(' ');
        assert.match(rendered(replayed), /Retained history-only child evidence/,
            'the negative control must have admitted and rendered the historical row');
        assert.equal(phase().textContent, 'Activity unconfirmed', 'history replay and the fresh parent do not prove child activity');
        fx.handlers.get('chat')({ ...childFrame, content: 'Fresh child progress.', ts: '2026-10-08T10:00:01Z' });
        assert.equal(phase().textContent, 'Working');
        assert.equal(markOf(phase()), 'moving/ink');
        const wait = { wait_id: 'child-wait', revision: 1, task_attempt: 1, state: 'waiting', reason: 'quota', role: 'main', model: 'test' };
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_model_wait', chat_id: 1, task_id: 'child', ...wait } });
        fx.close(); fx.open(); await fx.settle();
        fx.handlers.get('chat')({ ...childFrame, content: 'Fresh progress with an unresolved model wait.', ts: '2026-10-08T10:00:02Z' });
        assert.equal(phase().textContent, 'Waiting for access');
        // A quota wait resumes by itself: neutral and still, never the owner's amber.
        assert.deepEqual([markOf(phase()), phase().dataset.chipTone], ['still/ink', 'neutral']);
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_model_wait', chat_id: 1, task_id: 'child',
            ...wait, revision: 2, state: 'resolved' } });
        assert.equal(markOf(phase()), 'moving/ink');
        fx.handlers.get('chat')({ ...childFrame, subagent_event: 'completed', status: 'completed', content: 'Child result.',
            ts: '2026-10-08T10:00:03Z' });
        assert.equal(fx.card('child').dataset.finished, '1');
        fx.handlers.get('chat')({ ...childFrame, content: 'Late old progress.', ts: '2026-10-08T10:00:04Z' });
        assert.equal(fx.card('child').dataset.finished, '1');
        assert.equal(markOf(phase()), 'dot/ok');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

test('a direct owner Pause agrees between the actual card and header, then Resume restores Thinking', () => {
    const fx = makeInstance();
    try {
        const id = 'paused-direct-turn';
        fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', is_progress: true,
            _is_direct_chat: true, cancelable: true, content: 'Checking the saved work.', ts: '2026-09-28T06:00:00Z' });
        const row = { activity_id: id, chat_id: 1, kind: 'direct_chat' };
        fx.census([{ ...row, phase: 'thinking' }], true, Infinity, room('working', { call: 'thinking' }));
        assert.equal(fx.status(), 'Thinking');
        fx.census([{ ...row, phase: 'budget_pausing' }], true, Infinity, room('working', { transition: 'pausing' }));
        assert.equal(fx.status(), 'Pausing…');
        assert.equal(fx.card(id).querySelector('[data-live-phase]')?.textContent, 'Pausing…');
        fx.census([{ ...row, phase: 'budget_paused' }], true, Infinity, room('paused'));
        assert.equal(fx.status(), 'Paused');
        assert.equal(fx.typingHidden(), true);
        assert.equal(fx.card(id).querySelector('[data-live-phase]')?.textContent, 'Paused');
        assert.equal(markOf(fx.card(id).querySelector('[data-live-phase]')), 'pause/ink');
        fx.census([{ ...row, phase: 'unknown' }], false, Infinity, room('unknown'));
        assert.equal(fx.status(), 'Activity unconfirmed');
        assert.equal(fx.typingHidden(), true);
        assert.equal(fx.card(id).querySelector('[data-live-phase]')?.textContent, 'Activity unconfirmed');
        assert.equal(markOf(fx.card(id).querySelector('[data-live-phase]')), 'ring/ink');
        fx.census([{ ...row, phase: 'budget_paused' }], true, Infinity, room('paused'));
        assert.equal(fx.status(), 'Paused');
        fx.census([{ ...row, phase: 'thinking' }], true, Infinity, room('working', { call: 'thinking' }));
        assert.equal(fx.status(), 'Thinking');
        assert.equal(fx.card(id).querySelector('[data-live-phase]')?.textContent, 'Thinking');
        assert.equal(markOf(fx.card(id).querySelector('[data-live-phase]')), 'moving/ink');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

for (const kind of ['', undefined, 'direct_chat', 'managed_task', 'future_kind']) {
    test(`a complete census concludes a '${kind}' entry; an incomplete one concludes nothing`, () => {
        const seed = [{ activity_id: 'seeded', chat_id: 1, kind, phase: 'thinking' }];
        for (const complete of [true, false]) {
            const fx = makeInstance();
            try {
                fx.census(seed, true, Infinity, room('working', { call: kind === 'managed_task' ? 'working' : 'thinking' }));
                assert.equal(fx.status(), kind === 'managed_task' ? 'Working' : 'Thinking');
                fx.census([], complete);
                assert.equal(fx.status(), complete ? 'Online' : 'Activity unconfirmed');
            } finally { fx.instance.destroy(); restoreDom(fx.prior); }
        }
    });
}

test('a typing frame is a receipt: Sending... steps to the census verdict, never through Online', async () => {
    const fx = makeInstance();
    try {
        fx.census([], true);
        const stateCalls = () => fx.calls.filter((url) => url.startsWith('/api/state')).length;
        const before = stateCalls();
        // An unkeyed frame carries no receipt: nothing to retire, nothing to pull.
        fx.handlers.get('typing')({ chat_id: 1, activity_id: 'anon', kind: '' });
        assert.equal(stateCalls(), before);
        assert.equal(fx.status(), 'Online');

        const seen = fx.watchStatus();
        const input = globalThis.document.byId.get('chat-input');
        input.value = 'hello';
        globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
        await fx.settle();
        assert.equal(fx.status(), 'Sending', 'the owner\'s own unconfirmed send owns the header');

        // The census answers the receipt's read with the turn listed: the header
        // moves Sending... -> Thinking... with no Online in between.
        const turn = { activity_id: 'turn-1', chat_id: 1, kind: 'direct_chat', phase: 'thinking', client_message_id: 'cm-send' };
        fx.state.census = {
            active_chat_activities: [turn], active_chat_activities_complete: true, supervisor_ready: true,
            ...projection(1, [work(turn)], room('working', { call: 'thinking' })),
        };
        fx.handlers.get('typing')({ chat_id: 1, activity_id: 'turn-1', kind: 'direct_chat', client_message_id: 'cm-send' });
        await fx.settle();
        assert.equal(fx.status(), 'Thinking');
        assert.ok(stateCalls() > before, 'the receipt pulled the authoritative census at once');
        assert.ok(seen.includes('Sending'), `the send was observed: ${seen.join(' > ')}`);
        assert.ok(!seen.slice(seen.indexOf('Sending')).includes('Online'), `no Online blink: ${seen.join(' > ')}`);

        // A receipt whose census does not list the turn settles at Online.
        fx.state.census = { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true,
            ...projection(1) };
        fx.handlers.get('typing')({ chat_id: 1, activity_id: 'turn-1', kind: 'direct_chat', client_message_id: 'cm-send' });
        await fx.settle();
        assert.equal(fx.status(), 'Online');

        // A fresh send whose receipt's census lists nothing is retired by the
        // read's own settlement (no census row carries the cmid any more).
        input.value = 'again';
        globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
        await fx.settle();
        assert.equal(fx.status(), 'Sending');
        fx.handlers.get('typing')({ chat_id: 1, activity_id: 'turn-2', kind: 'direct_chat', client_message_id: 'cm-send' });
        await fx.settle();
        assert.equal(fx.status(), 'Online', 'the settled read retired the send the census never listed');

        // A read that fails (dropped connection) still settles the receipt.
        input.value = 'once more';
        globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
        await fx.settle();
        assert.equal(fx.status(), 'Sending');
        fx.state.fail = true;
        fx.handlers.get('typing')({ chat_id: 1, activity_id: 'turn-3', kind: 'direct_chat', client_message_id: 'cm-send' });
        await fx.settle();
        fx.state.fail = false;
        assert.equal(fx.status(), 'Online', 'a failed census read still retires the send');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

test('#1403: an unrelated System row keeps Working and Sending; a refusal settles only its own submission', async () => {
    const fx = makeInstance();
    const notice = (extra = {}) => fx.handlers.get('chat')({ chat_id: 1, role: 'system', system_type: 'budget_notice',
        task_id: '', content: '🚫 Model budget reached. Unrelated runtime fact.', ts: '2026-10-13T09:00:00Z', ...extra });
    const send = async (text, cmid) => {
        fx.state.messageId = cmid;
        globalThis.document.byId.get('chat-input').value = text;
        globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
        await fx.settle();
    };
    try {
        fx.census([{ activity_id: 'turn-1', chat_id: 1, kind: 'direct_chat', phase: 'working' }], true, Infinity,
            room('working', { call: 'working' }));
        assert.equal(fx.status(), 'Working');
        notice();
        assert.equal(fx.status(), 'Working', 'a runtime notice concludes no turn');
        fx.census([], true);
        await send('first', 'cm-first');
        await send('second', 'cm-second');
        assert.equal(fx.status(), 'Sending');
        notice();
        assert.equal(fx.status(), 'Sending', 'nor retires a submission it does not name');
        // A host refusal names the submission it answers: only that one settles.
        notice({ system_type: 'task_admission_notice', content: '🚫 Budget exhausted. Task rejected.',
            client_message_id: 'cm-first' });
        assert.equal(fx.status(), 'Sending', 'the other submission is still unanswered');
        notice({ system_type: 'command_reply', content: '🧠 Background consciousness: on', client_message_id: 'cm-second' });
        assert.equal(fx.status(), 'Online');
        // A legacy unkeyed model final still ends the unscoped turn, as documented.
        await send('third', 'cm-third');
        fx.handlers.get('chat')({ chat_id: 1, role: 'assistant', task_id: '', content: 'Done.', ts: '2026-10-13T09:01:00Z' });
        assert.equal(fx.status(), 'Online');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

test('#866: a progress-minted card the census never lists is not shielded from durable reconcile', async () => {
    const id = 'presence-0adf5b78';
    const fx = makeInstance({ details: { [id]: { task_id: id, status: 'completed', phase: 'done', ts: '2026-09-14T10:00:00Z' } } });
    try {
        fx.handlers.get('chat')({
            chat_id: 1, task_id: id, role: 'assistant', is_progress: true,
            content: 'Working on it', ts: '2026-09-14T09:59:00Z',
        });
        assert.ok(fx.card(id), 'the progress row minted a foreground card');
        assert.equal(fx.card(id).dataset.finished, '0');
        // On the base tree this kind-less frame entered the live-set and
        // shielded the card from the durable reconcile; it must be inert.
        fx.handlers.get('typing')({ chat_id: 1, activity_id: id, kind: '' });
        fx.census([], true, Date.now() + 1_000);
        await new Promise((resolve) => setTimeout(resolve, 0));
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(fx.card(id).dataset.finished, '1', 'the durable task detail settled the orphan card');
        assert.equal(fx.status(), 'Online');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

test('a progress-only root the census omits loses Stop authority at once, then settles from durable detail', async () => {
    const id = 'progress-only-root';
    const fx = makeInstance({ details: { [id]: { task_id: id, status: 'completed', phase: 'done', ts: '2026-09-14T10:00:00Z' } } });
    try {
        fx.handlers.get('chat')({
            chat_id: 1, task_id: id, role: 'assistant', is_progress: true, cancelable: true,
            content: 'Working.', ts: '2026-09-14T09:59:00Z',
        });
        assert.ok(fx.card(id).querySelector('[data-cancel-run]'), 'the cancelable progress row granted Stop');
        assert.notEqual(fx.status(), 'Working', 'a card the projection does not list never sets the header');
        // The queue census omits the root: Stop has no row to target, and the
        // card is handed to the durable-detail read (one /api/tasks call).
        fx.census([], true, Date.now() + 1_000);
        assert.equal(fx.card(id).querySelector('[data-cancel-run]'), null, 'census omission revoked Stop before the detail settled');
        await new Promise((resolve) => setTimeout(resolve, 0));
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(fx.calls.filter((url) => url.endsWith(`/api/tasks/${id}`)).length, 1);
        assert.equal(fx.card(id).dataset.finished, '1');
        assert.equal(fx.status(), 'Online');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

test('a finished card keeps the Stop… of a work the body still lists and drops it with the next body', async () => {
    const id = 'post-task-tail';
    const fx = makeInstance({ details: { [id]: { task_id: id, status: 'completed', phase: 'done', ts: '2026-10-19T09:00:05Z' } } });
    const row = { activity_id: id, chat_id: 1, kind: 'managed_task', phase: 'working' };
    const listed = work(row, { controls: [{ action: 'stop', target: id }] });
    // One body; a read the instance makes itself (a terminal's re-read) answers the same.
    const body = (rows, works) => {
        fx.state.census = { active_chat_activities: rows, active_chat_activities_complete: true, supervisor_ready: true,
            ...projection(1, works, works.length ? room('working') : null, true) };
        fx.instance.hydrateStateSnapshot(fx.state.census, Infinity);
    };
    const stop = () => fx.card(id).querySelector('[data-cancel-run]');
    try {
        fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', is_progress: true,
            content: 'Delivering the files', ts: '2026-10-19T09:00:00Z' });
        body([row], [listed]);
        assert.ok(stop(), 'a listed work offers its Stop… on its card');
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_done', task_id: id, status: 'completed',
            ts: '2026-10-19T09:00:05Z' } });
        await fx.settle();
        // The census has let the task go while its work (the post-task tail) is still listed.
        body([], [listed]);
        await fx.settle();
        assert.equal(fx.card(id).dataset.finished, '1');
        assert.ok(stop(), 'the finished card keeps the Stop… of a work the server still lists');
        body([], []);
        // A boolean: a failing comparison would otherwise print the whole stub DOM around the button.
        assert.equal(Boolean(stop()), false, 'the first body without the work takes its Stop… off the finished card');
    } finally { fx.instance.destroy(); restoreDom(fx.prior); }
});

// A browser click on the fixture's stub (each control stops its own event); the nodes under a stub that match.
const press = (node) => { for (const fn of node.listeners.get('click') || []) fn({ target: node, stopPropagation() {}, preventDefault() {} }); };
const collect = (node, predicate, out = []) => {
    if (predicate(node)) out.push(node);
    for (const child of node?.children || []) collect(child, predicate, out);
    return out;
};

for (const [chatId, asPanel] of [[1, false], [7, true]]) {
    for (const complete of [true, false]) {
        test(`a finished parent keeps its work's Stop… while its helper works and the Stop reaches the tree (${asPanel ? 'Project room' : 'Main'}, ${complete ? 'complete' : 'partial'} body)`, async () => {
            const fx = makeInstance({ chatId, asPanel, details: {
                p: { task_id: 'p', status: 'completed', phase: 'done', ts: '2026-10-19T09:00:05Z' },
                cancel: { ok: true, task_id: 'p', cancel_state: 'requested', cascade: true },
            } });
            const parent = { activity_id: 'p', chat_id: chatId, kind: 'managed_task', phase: 'working' };
            const helper = { activity_id: 'h', chat_id: chatId, kind: 'managed_task', phase: 'working',
                parent_task_id: 'p', root_task_id: 'p' };
            const running = work(parent, { controls: [{ action: 'pause', target: 'p' }, { action: 'stop', target: 'p', scope: 'cascade' }] });
            // The server's own work once the parent has finished and its helper still works (episode not live).
            const after = { ...structuredClone(SERVER_CASES.helper_after_parent.works[0]), room: chatId };
            const body = (rows, works, whole = true) => {
                fx.state.census = { active_chat_activities: rows, active_chat_activities_complete: whole, supervisor_ready: true,
                    ...projection(chatId, works, works.length ? room('working') : null, whole) };
                fx.instance.hydrateStateSnapshot(fx.state.census, Infinity);
            };
            const stop = () => fx.card('p').querySelector('[data-cancel-run]');
            const priorObserver = globalThis.IntersectionObserver;
            globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
            const page = new ElementStub('body', globalThis.document);
            page.isConnected = true;
            globalThis.document.body = page;
            try {
                fx.handlers.get('chat')({ chat_id: chatId, task_id: 'p', role: 'assistant', is_progress: true,
                    content: 'Handing the survey to a helper', ts: '2026-10-19T09:00:00Z' });
                body([parent, helper], [running]);
                assert.ok(stop(), 'the running work offers its Stop… on the parent card');
                fx.handlers.get('log')({ chat_id: chatId, data: { type: 'task_done', task_id: 'p', status: 'completed',
                    ts: '2026-10-19T09:00:05Z' } });
                await fx.settle();
                body([helper], [after], complete);
                await fx.settle();
                assert.equal(fx.card('p').dataset.finished, '1');
                assert.ok(stop(), 'the finished parent keeps the Stop… its work offers while the helper works');
                press(stop());
                const [stopNow] = collect(page, (node) => node?.dataset?.taskControl === 'stop_now');
                assert.ok(stopNow, 'the Stop… opens the work\'s Stop');
                press(stopNow);
                for (let i = 0; i < 10 && !fx.calls.includes('/api/tasks/p/cancel'); i += 1) await fx.settle();
                assert.ok(fx.calls.includes('/api/tasks/p/cancel'), 'the finished card\'s Stop reaches its tree\'s door');
                // An incomplete body that leaves the work out keeps it unconfirmed, and an unconfirmed work offers
                // no controls anywhere (reconcileWorkState): the Stop… goes until a body lists the work again.
                body([helper], [], false);
                assert.equal(Boolean(stop()), false, 'an omitted, unconfirmed work offers no Stop…');
                body([helper], [after]);
                assert.ok(stop(), 'a body that lists the work again brings its Stop… back');
                body([], []);
                assert.equal(Boolean(stop()), false, 'once a complete body no longer lists the work, its Stop… goes');
            } finally {
                fx.instance.destroy();
                globalThis.IntersectionObserver = priorObserver;
                restoreDom(fx.prior);
            }
        });
    }
}

for (const [chatId, asPanel, refused] of [[1, false, true], [7, true, true], [1, false, false], [7, true, false]]) {
    test(`a Stop out when its parent finished is usable again once ${refused ? 'refused' : 'accepted'} and stops the tree (${asPanel ? 'Project room' : 'Main'})`, async () => {
        let release = null;
        const cancels = [];
        const accepted = { ok: true, status: 200, json: async () => ({ ok: true, task_id: 'p', cascade: true }) };
        // The first Stop is held, then answered (refused as the host refuses an unrecorded intent, or accepted).
        const hook = (url) => {
            if (url !== '/api/tasks/p/cancel') return null;
            cancels.push(url);
            return cancels.length > 1 ? accepted : new Promise((resolve) => { release = () => resolve(refused
                ? { ok: false, status: 503, json: async () => ({ reason_code: 'cancel_intent_write_failed',
                    error: 'durable cancel intent could not be recorded; nothing was cancelled' }) } : accepted); });
        };
        const fx = makeInstance({ chatId, asPanel, hook,
            details: { p: { task_id: 'p', status: 'running', phase: 'working', ts: '2026-10-19T09:00:00Z' } } });
        const parent = { activity_id: 'p', chat_id: chatId, kind: 'managed_task', phase: 'working' };
        const helper = { activity_id: 'h', chat_id: chatId, kind: 'managed_task', phase: 'working',
            parent_task_id: 'p', root_task_id: 'p' };
        const running = work(parent, { controls: [{ action: 'wrap_up', target: 'p' }, { action: 'stop', target: 'p', scope: 'cascade' }] });
        const after = { ...structuredClone(SERVER_CASES.helper_after_parent.works[0]), room: chatId };
        const body = (rows, works) => {
            fx.state.census = { active_chat_activities: rows, active_chat_activities_complete: true, supervisor_ready: true,
                ...projection(chatId, works, works.length ? room('working') : null, true) };
            fx.instance.hydrateStateSnapshot(fx.state.census, Infinity);
        };
        const stop = () => fx.card('p').querySelector('[data-cancel-run]');
        const priorObserver = globalThis.IntersectionObserver;
        globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
        const page = new ElementStub('body', globalThis.document);
        page.isConnected = true;
        globalThis.document.body = page;
        const item = (action) => collect(page, (node) => node?.dataset?.taskControl === action).at(-1);
        try {
            fx.handlers.get('chat')({ chat_id: chatId, task_id: 'p', role: 'assistant', is_progress: true, cancelable: true,
                content: 'Handing the survey to a helper', ts: '2026-10-19T09:00:00Z' });
            body([parent, helper], [running]);
            press(stop());
            press(item('finalize'));
            await fx.settle();
            assert.equal(cancels.length, 1, 'the Wrap up is out');
            assert.equal(stop().disabled, true, 'its Stop… waits for the answer');
            // The parent finishes while the request is out; its helper still works.
            fx.handlers.get('log')({ chat_id: chatId, data: { type: 'task_done', task_id: 'p', status: 'completed',
                ts: '2026-10-19T09:00:05Z' } });
            await fx.settle();
            body([helper], [after]);
            assert.equal(fx.card('p').dataset.finished, '1');
            // The answer has settled once the card has read its task's detail after it.
            const reads = () => fx.calls.filter((url) => url === '/api/tasks/p').length, before = reads();
            release();
            for (let i = 0; i < 20 && reads() === before; i += 1) await fx.settle();
            await fx.settle();
            const toasts = toastMessages(page);
            // A refusal is said as a running card says it; an accepted Stop says nothing.
            assert.equal(toasts.some((text) => text.startsWith('Cancel failed: durable cancel intent could not be recorded')),
                refused, toasts);
            assert.equal(stop()?.disabled, false, 'the Stop… the work still offers is usable again');
            press(stop());
            press(item('stop_now'));
            for (let i = 0; i < 10 && cancels.length < 2; i += 1) await fx.settle();
            assert.equal(cancels.length, 2, 'pressed again, it reaches the tree\'s Stop door');
        } finally {
            fx.instance.destroy();
            globalThis.IntersectionObserver = priorObserver;
            restoreDom(fx.prior);
        }
    });
}

// Races of the same Stop (astra's reviews of eedc75c55 and 6a311ccaf): the parent's end learned only from the detail
// read that follows a refused or 404 answer; a Stop… replaced while the request is out (a partial body takes it, the
// next one mounts another) before the refusal arrives; and the same with no Stop… mounted until after the answer
// ('gone'). Every way, the card keeps a usable Stop… and the request says its refusal once.
for (const [chatId, asPanel] of [[1, false], [7, true]]) {
    for (const [race, answer] of [['learned', 503], ['learned', 404], ['replaced', 503], ['replaced', 0],
        ['gone', 503], ['gone', 0]]) {
        test(`a Stop out across the parent's end settles the card as it is now (${race}, ${answer || 'network error'}, ${asPanel ? 'Project room' : 'Main'})`, async () => {
            let release = null;
            const cancels = [];
            const hook = (url) => {
                if (url !== '/api/tasks/p/cancel') return null;
                cancels.push(url);
                if (cancels.length > 1) return { ok: true, status: 200, json: async () => ({ ok: true, task_id: 'p', cascade: true }) };
                return new Promise((resolve, reject) => { release = () => (answer ? resolve({ ok: false, status: answer,
                    json: async () => ({ error: answer === 404 ? 'no such live task' : 'durable cancel intent could not be recorded' }) })
                    : reject(new TypeError('network down'))); });
            };
            // The detail read after the answer: the parent's end when it is learned there, else still running.
            const detail = race === 'learned' ? { task_id: 'p', status: 'completed', phase: 'done', ts: '2026-10-19T09:00:05Z' }
                : { task_id: 'p', status: 'running', phase: 'working', ts: '2026-10-19T09:00:00Z' };
            const fx = makeInstance({ chatId, asPanel, hook, details: { p: detail } });
            const parent = { activity_id: 'p', chat_id: chatId, kind: 'managed_task', phase: 'working' };
            const helper = { activity_id: 'h', chat_id: chatId, kind: 'managed_task', phase: 'working',
                parent_task_id: 'p', root_task_id: 'p' };
            const running = work(parent, { controls: [{ action: 'wrap_up', target: 'p' }, { action: 'stop', target: 'p', scope: 'cascade' }] });
            const after = { ...structuredClone(SERVER_CASES.helper_after_parent.works[0]), room: chatId };
            const body = (rows, works, whole = true) => {
                fx.state.census = { active_chat_activities: rows, active_chat_activities_complete: whole, supervisor_ready: true,
                    ...projection(chatId, works, works.length ? room('working') : null, whole) };
                fx.instance.hydrateStateSnapshot(fx.state.census, Infinity);
            };
            const stop = () => fx.card('p').querySelector('[data-cancel-run]');
            const priorObserver = globalThis.IntersectionObserver;
            globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
            const page = new ElementStub('body', globalThis.document);
            page.isConnected = true;
            globalThis.document.body = page;
            const item = (action) => collect(page, (node) => node?.dataset?.taskControl === action).at(-1);
            const refusals = () => toastMessages(page).filter((text) => text.startsWith('Cancel failed:')).length;
            try {
                fx.handlers.get('chat')({ chat_id: chatId, task_id: 'p', role: 'assistant', is_progress: true, cancelable: true,
                    content: 'Handing the survey to a helper', ts: '2026-10-19T09:00:00Z' });
                body([parent, helper], [running]);
                const first = stop();
                press(first);
                press(item('finalize'));
                await fx.settle();
                assert.equal(cancels.length, 1, 'the Wrap up is out');
                assert.equal(first.disabled, true, 'its Stop… waits for the answer');
                if (race !== 'learned') {
                    fx.handlers.get('log')({ chat_id: chatId, data: { type: 'task_done', task_id: 'p', status: 'completed',
                        ts: '2026-10-19T09:00:05Z' } });
                    await fx.settle();
                    body([helper], [after]);
                    body([helper], [], false);
                    assert.equal(Boolean(stop()), false, 'a partial body takes the Stop… away');
                }
                if (race === 'replaced') {
                    body([helper], [after]);
                    assert.ok(stop() && stop() !== first, 'the next body mounts another Stop…');
                }
                // The answer has settled once the card has read its task's detail after it.
                const reads = () => fx.calls.filter((url) => url === '/api/tasks/p').length, before = reads();
                release();
                for (let i = 0; i < 20 && reads() === before; i += 1) await fx.settle();
                await fx.settle();
                // A refusal is said by the request itself, even with no Stop… on the card when it arrives ('gone').
                if (race === 'gone') assert.equal(Boolean(stop()), false, 'no Stop… is mounted at the answer');
                // Once the parent's end is known, the census lists the work its helper keeps going.
                body([helper], [after]);
                assert.equal(fx.card('p').dataset.finished, '1');
                assert.equal(refusals(), answer === 404 ? 0 : 1, 'a refusal is said once; a 404 is no refusal');
                assert.equal(stop()?.disabled, false, 'the Stop… the work still offers is usable');
                press(stop());
                press(item('stop_now'));
                for (let i = 0; i < 10 && cancels.length < 2; i += 1) await fx.settle();
                assert.equal(cancels.length, 2, 'pressed again, it reaches the tree\'s Stop door');
            } finally {
                fx.instance.destroy();
                globalThis.IntersectionObserver = priorObserver;
                restoreDom(fx.prior);
            }
        });
    }
}

// #2380/#2411: a paused card says its refused Resume as the server sends it (dated at the end of its line, the door's
// words in its Details), again in a fresh instance (as after a reload); a body without it drops both.
test('a paused card says its refused Resume dated on its line and in words in its Details; a fresh read keeps it', () => {
    const work = SERVER_CASES.paused_resume_refused.works[0];
    const served = (keep) => {
        const body = structuredClone(SERVER_CASES.paused_resume_refused);
        const works = body.works.map((item) => ({ ...item, room: 1 }));
        if (!keep) for (const item of works) [item, ...Object.values(item.members.states)].forEach((s) => delete s.last_resume);
        return { active_chat_activities: [{ activity_id: 'rr', chat_id: 1, kind: 'managed_task', phase: 'budget_paused',
            pause_cause: 'owner', can_resume: false, task_attempt: 1 }], active_chat_activities_complete: true,
            supervisor_ready: true, ...body, works, rooms: { 1: Object.values(body.rooms)[0] } };
    };
    for (const round of ['live', 'fresh read']) {
        const fx = makeInstance({ chatId: 1 });
        const paint = (keep) => {
            fx.instance.hydrateStateSnapshot(served(keep), Infinity);
            const card = fx.card('rr'), detail = card.querySelector('[data-live-phase-detail]');
            return [card.querySelector('[data-live-phase]').textContent,
                card.querySelector('[data-live-phase-secondary]').textContent, detail.hidden ? '' : detail.textContent];
        };
        try {
            fx.handlers.get('chat')({ task_id: 'rr', chat_id: 1, role: 'assistant', is_progress: true,
                content: 'Comparing the saved notes', ts: '2026-10-17T14:00:00Z' });
            assert.deepEqual(paint(true), ['Paused', workLine(work), resumeAttemptWords(work.last_resume)], round);
            assert.deepEqual(paint(false), ['Paused', workLine({ ...work, last_resume: undefined }), ''], round);
        } finally { fx.instance.destroy(); restoreDom(fx.prior); }
    }
});
