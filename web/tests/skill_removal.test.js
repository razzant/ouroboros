// A removed skill that can be undone (skill_removal.js), over the page's real notice (toast.js) and its real request
// (api_client.js): what is sent and when, and that every way out ends with the skill there or gone and the page saying which.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createSkillRemoval } from '../modules/skill_removal.js';
import { showToast } from '../modules/toast.js';
import { settle, world } from './helpers/settings_dom.js';

const WEATHER = { name: 'weather', title: 'Weather', content_hash: 'w1' }, NOTES = { name: 'notes' };
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** A list of two skills as the page keeps it: `shown()` is what stands on screen, `log` what happened and in what order. */
function removalOf(t, { answer = async () => ({ ok: true, name: 'weather' }), life = 0, rows = null } = {}) {
    const { env } = world(t), make = env.document.createElement.bind(env.document);
    // A notice that leaves is pinned where it stood; the box at the page's foot takes no focus.
    env.document.createElement = (tag) => Object.assign(make(tag), { style: { setProperty() {} } });
    const foot = Object.assign(env.document.createElement('div'), { focus: null });
    env.document.body.appendChild(foot);
    const log = [], requests = [];
    let listed = ['weather', 'notes'];
    const reply = (status, body) => ({ ok: status === 200, status, json: async () => body });
    for (const name of listed) {
        env.routes.set(`/api/skills/${name}/uninstall`, async (_url, init) => {
            requests.push([name, init.method, init.keepalive, JSON.parse(init.body)]);
            const [status, body] = await Promise.resolve(answer(name)).then((value) => (Array.isArray(value) ? value : [200, value]));
            return reply(status, body);
        });
    }
    env.window.addEventListener('ouro:skill-lifecycle', ({ detail }) => log.push(`${detail.action} ${detail.name}`));
    const removal = createSkillRemoval({ foot, repaint: () => log.push(`shows ${shown().join(' ') || 'nothing'}`), land: (name) => log.push(`lands on ${name}`),
        forget: (name) => { listed = listed.filter((each) => each !== name); }, read: async () => { log.push('read'); return rows; },
        // The page's own notice, living shorter than six seconds.
        notify: (message, tone, options) => showToast(message, tone, { ...options, ttl: life }) });
    const shown = () => listed.filter((name) => !removal.gone(name));
    const notices = () => env.document.body.querySelectorAll('.toast').filter((toast) => !toast.classList.contains('is-hiding'));
    return { env, foot, removal, log, requests, shown, notices, press: (selector) => notices().at(-1).querySelector(selector).fire('click', { stopPropagation() {} }) };
}

test('the row leaves at once and nothing is asked or sent while the notice stands; Undo sends nothing and the row stands again', async (t) => {
    const { env, foot, removal, log, requests, shown, notices, press } = removalOf(t);
    removal.start(WEATHER);
    assert.deepEqual([shown(), requests], [['notes'], []]);
    assert.equal(foot.contains(notices()[0]), true, 'it stands at the foot of the page');
    assert.deepEqual([notices().length, notices()[0].querySelector('.toast-words').textContent, notices()[0].querySelector('.toast-action').textContent], [1, 'Weather is removed', 'Undo']);
    assert.equal(env.document.activeElement?.className?.includes('toast-action') ?? false, false, 'a pointer keeps the keyboard where it was');
    await press('.toast-action');
    await settle();
    assert.deepEqual([shown(), requests, notices().length], [['weather', 'notes'], [], 0]);
    assert.deepEqual(log, ['shows notes', 'shows weather notes', 'lands on weather']);
});

test('the request goes as the notice leaves, by itself or by its ×: once, outliving its page, and the row stays gone while it is on its way', async (t) => {
    for (const life of [20, 0]) {
        let finish;
        const { removal, log, requests, shown, press } = removalOf(t, { life, answer: () => new Promise((resolve) => { finish = resolve; }) });
        removal.start(WEATHER);
        if (life) await pause(60); else await press('.toast-dismiss');
        await settle();
        assert.deepEqual(requests, [['weather', 'POST', true, { expected_content_hash: 'w1' }]], life ? 'its time' : 'its ×');
        assert.deepEqual(shown(), ['notes'], 'a listing drawn again meanwhile does not bring the row back');
        finish({ ok: true, name: 'weather' });
        await settle();
        assert.deepEqual([shown(), log.slice(1)], [['notes'], ['uninstall weather', 'read', 'shows notes']]);
        await removal.send();
        assert.equal(requests.length, 1, 'nothing waits any more');
    }
});

test('another act on skills, a second removal and the page put away send what waits at once and take its notice along', async (t) => {
    const { env, removal, requests, shown, notices } = removalOf(t);
    removal.start(WEATHER);
    removal.start(NOTES);
    await settle();
    assert.deepEqual([requests.map(([name]) => name), shown(), notices().map((toast) => toast.querySelector('.toast-words').textContent)],
        [['weather'], [], ['notes is removed']], 'one skill waits at a time');
    void removal.send();
    assert.deepEqual(requests.map(([name]) => name), ['weather', 'notes'], 'the request is out before the page can go');
    await settle();
    assert.equal(notices().length, 0);
    assert.equal(env.document.body.querySelectorAll('.toast').length, 0, 'nothing is left to undo');
});

test('a refusal brings the row back with the server\'s sentence; a lost connection says so; a skill another window removed first is simply gone', async (t) => {
    const refused = { ok: false, code: 'still_connected', error: 'weather is used by Claude Desktop; remove it there first.' };
    const lost = () => { throw new TypeError('Failed to fetch'); };
    for (const [answer, words, left, rows] of [
        [() => [409, refused], 'Weather: Weather is used by Claude Desktop; remove it there first.', ['weather', 'notes'], [WEATHER, NOTES]],
        [lost, 'Weather: Couldn\'t reach Ouroboros.', ['weather', 'notes']],
        [lost, 'Weather: Couldn\'t reach Ouroboros.', ['weather', 'notes'], [WEATHER, NOTES]],
        [lost, null, ['weather', 'notes'], [NOTES]],  // it was done all the same: the listing read after it says so
        [() => [404, { ok: false, code: 'not_installed', error: 'weather is not installed.' }], null, ['notes']],
    ]) {
        const { foot, removal, shown, notices, log } = removalOf(t, { answer: async () => answer(), rows });
        removal.start(WEATHER);
        await removal.send();
        await settle();
        assert.deepEqual([shown(), notices().map((toast) => toast.querySelector('.toast-words').textContent)], [left, words ? [words] : []]);
        assert.equal(notices().some((toast) => foot.contains(toast)), false, 'a refusal is said where the closed window cannot hide it');
        assert.ok(log.includes('read'), 'and the list is read again, whatever the answer');
    }
});

test('a removal pressed with a key leaves the keyboard on Undo, which holds the notice until it is left; its × gives the keyboard back to the list', async (t) => {
    for (const keyboard of [true, false]) {
        const { env, removal, notices, log, requests, press } = removalOf(t);
        removal.start(WEATHER, { keyboard });
        assert.equal(env.document.activeElement === notices()[0].querySelector('.toast-action'), keyboard);
        notices()[0].querySelector('.toast-dismiss').focus();
        await press('.toast-dismiss');
        await settle();
        assert.deepEqual([log.includes('lands on weather'), requests.length], [keyboard, 1], 'a pointer that pressed × stays where it is');
    }
});

test('a skill installed again while its removal waits comes after the answer to that removal; another skill does not wait for it', async (t) => {
    let finish;
    const { removal, requests } = removalOf(t, { answer: () => new Promise((resolve) => { finish = resolve; }) });
    removal.start(WEATHER);
    await removal.settled('notes');
    assert.deepEqual(requests.map(([name]) => name), ['weather'], 'an act on skills began: what waited is sent');
    let over = false;
    const again = removal.settled('weather').then(() => { over = true; });
    await settle();
    assert.equal(over, false);
    finish({ ok: true });
    await again;
    assert.equal(over, true);
});
