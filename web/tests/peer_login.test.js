import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const builtIn = readFileSync(new URL('../../ouroboros/server_auth.py', import.meta.url), 'utf-8')
    .split('_END_OF_SESSION_SCRIPT = """')[1].split('"""')[0];
const selected = readFileSync(new URL('../../docs/examples/client_views/auth/login.js', import.meta.url), 'utf-8');
const origin = 'https://velm.example';
const VISIT = 'ouroboros.peer-visit', SIGN_IN = 'ouroboros.peer-sign-in', DEPARTURE = 'ouroboros.peer-departure';
const guestNext = '/?_ouro_visit=peer-entry&_ouro_guest=1';

function fixture(code, { next = guestNext, state = null, record = null, initiallyAway = false, postNext, departure = null,
    navType = 'navigate' } = {}) {
    const posts = [], gets = [], lifecycle = new Map();
    const storage = new Map([...(record ? [[VISIT, JSON.stringify(record)]] : []), ...(departure ? [[DEPARTURE, JSON.stringify(departure)]] : [])]);
    let submit;
    const password = { value: 'fixture-secret' }, button = { disabled: false }, field = { value: next };
    const form = { elements: { next: field, password }, addEventListener: (_, fn) => { submit = fn; },
        querySelector: (selector) => selector === 'button' ? button : { textContent: '' } };
    runInNewContext(code, {
        URL, URLSearchParams,
        window: { __ouroPeerAway: initiallyAway, addEventListener: (name, fn) => lifecycle.set(name, fn) },
        location: { origin, search: `?next=${encodeURIComponent(next)}`, hash: '',
            replace: (url) => gets.push(url), assign: (url) => gets.push(url) },
        history: { state, length: 3 },
        performance: { getEntriesByType: (type) => (type === 'navigation' ? [{ type: navType }] : []) },
        document: { referrer: next === guestNext ? '' : origin + next, querySelector: (selector) => ({
            'form.gate': form, '#login': form, '#next': field, '#password': password,
            '#error': { textContent: '' }, '#recovery': { addEventListener() {} },
        })[selector] },
        sessionStorage: { getItem: (key) => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value),
            removeItem: (key) => storage.delete(key) },
        fetch: async (url, init) => {
            assert.equal(url, '/auth/login');
            assert.equal(init.method, 'POST');
            const body = JSON.parse(init.body);
            posts.push(body);
            return { ok: true, json: async () => ({ ok: true, next: postNext ?? body.next }) };
        },
    });
    return { posts, gets, storage, button, password, field, hasSubmit: () => !!submit,
        submit: () => submit({ preventDefault() {}, currentTarget: form }),
        show: (away) => lifecycle.get('ouro-peer-visibility')?.({ detail: { away, main: !away } }),
        leave: () => lifecycle.get('pagehide')?.() };
}

for (const [name, code] of [['builtin', builtIn], ['selected', selected]]) {
    test(`${name} login keeps the approved GET until navigation, even when native Home cancels it`, async () => {
        for (const initiallyAway of [false, true]) {
            const view = fixture(code, { initiallyAway });
            await view.submit();
            assert.equal(view.password.value, '');
            assert.equal(view.button.disabled, true);
            assert.equal(view.gets.length, initiallyAway ? 0 : 1);
            view.show(true); // the original form is still this guest: no GET committed
            view.show(false);
            view.show(false);
            await view.submit(); // a second click (or Enter) still cannot replay the POST
            assert.equal(view.posts.length, 1);
            assert.deepEqual(view.gets, Array(initiallyAway ? 1 : 2).fill(origin + guestNext));
            view.leave();
            view.show(true);
            view.show(false);
            assert.equal(view.gets.length, initiallyAway ? 1 : 2, 'pagehide retires the attempted navigation');
        }
    });

    test(`${name} login restores a clean reloaded visit only when this entry and its tab record agree`, async () => {
        const next = '/?kept=1#main', restored = '/?kept=1&_ouro_visit=peer-entry#main';
        const record = { link: 'peer-entry', guest: false, back: 2 };
        for (const [entry, back] of [[{ ouroPeerBack: 1, ouroLayers: 1 }, 2], [{ ouroPeerBack: 1 }, 1], [{}, 0]]) {
            const view = fixture(code, { next, record, state: { ouroPeerArrival: 'peer-entry', ...entry } });
            await view.submit();
            assert.equal(view.posts[0].next, restored);
            assert.deepEqual(view.gets, [origin + restored]);
            assert.deepEqual(JSON.parse(view.storage.get(SIGN_IN)), { link: 'peer-entry', next: restored, back, signedIn: true });
        }
        for (const state of [null, { ouroPeerArrival: 'older-visit', ouroPeerBack: 1, ouroLayers: 1 }]) {
            const plain = fixture(code, { next, record, state });
            assert.equal(plain.field.value, next);
            if (plain.hasSubmit()) await plain.submit();
            assert.ok(!plain.gets.some((url) => url.includes('_ouro_visit')));
            assert.equal(plain.storage.has(SIGN_IN), false);
        }
    });

    test(`${name} login resumes a reload that lost its entry state only from the handoff that entry left`, async () => {
        const next = '/?kept=1#main';
        for (const restored of ['/?kept=1&_ouro_visit=peer-entry#main', '/?kept=1&_ouro_visit=peer-entry&_ouro_guest=1#main']) {
            const departure = { link: 'peer-entry', next: restored, back: 2 };
            const view = fixture(code, { next, departure, navType: 'reload' });
            assert.equal(view.field.value, restored);
            await view.submit();
            assert.equal(view.posts[0].next, restored);
            assert.deepEqual(view.gets, [origin + restored]);
            assert.deepEqual(JSON.parse(view.storage.get(SIGN_IN)), { ...departure, signedIn: true });
            assert.equal(view.storage.has(DEPARTURE), true, 'a reload of this sign-in page still stands in that entry');
        }
        // A new or traversed entry, another address or a broken handoff: an ordinary sign-in, and the handoff is gone.
        const departure = { link: 'peer-entry', next: '/?kept=1&_ouro_visit=peer-entry#main', back: 2 };
        for (const [navType, left] of [['navigate', departure], ['back_forward', departure],
            ['reload', { ...departure, next: '/?kept=2&_ouro_visit=peer-entry#main' }], ['reload', { ...departure, link: '' }],
            ['reload', { ...departure, back: -1 }]]) {
            const plain = fixture(code, { next, departure: left, navType });
            assert.equal(plain.field.value, next);
            if (plain.hasSubmit()) await plain.submit();
            assert.ok(!plain.gets.some((url) => url.includes('_ouro_visit')));
            assert.equal(plain.storage.has(SIGN_IN), false);
            assert.equal(plain.storage.has(DEPARTURE), false);
        }
        // A marked destination (the shell's own sign-in) carries its handoff; a page's leftover is not needed.
        const marked = fixture(code, { departure, navType: 'reload' });
        assert.equal(marked.field.value, guestNext);
        assert.equal(marked.storage.has(DEPARTURE), false);
    });

    test(`${name} login never keeps a foreign destination from a receipt`, async () => {
        const view = fixture(code, { postNext: 'https://unrelated.example/' });
        await view.submit();
        view.show(true);
        view.show(false);
        assert.deepEqual(view.gets, []);
        assert.equal(view.button.disabled, false);
        assert.equal(view.storage.has(SIGN_IN), false);
    });
}
