// A message's card opens its own object: `inline.input` (chat_cards.js passes the card's `widget.input`) reaches the
// widget as `OuroborosWidget.input`, for a classic module, a native one and every own document of a route page that loads
// the bridge. Both sides are the real ones: the parent mounts the frame, and the bridge runs as the frame receives it
// (the srcdoc's own script, the served file) in a context of its own, over a channel that clones as a real one does. The
// value travels on that channel alone. Real engines are checked in tests/test_card_object_browser.py.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

import { mountModuleWidget, mountRouteIframeWidget } from '../modules/widget_module.js';
import { installCardDom } from './helpers/card_dom.js';
import { FakeMessageChannel } from './helpers/fake_channel.js';

const flush = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const token = (n) => String(n).padStart(43, 'L');
const TAB = Object.freeze({ key: 'museum:hall', skill: 'museum', tab_id: 'hall', title: 'Hall', revision: '1', generation: 'g1' });
const ENTRIES = {
    classic: { kind: 'module', entry: 'widget.js', height: 320 },
    esm: { kind: 'module', entry_type: 'module', entry: 'app/main.js', height: 320 },
    route: { kind: 'iframe', route: 'page' },
};
const BRIDGE_FILE = readFileSync(new URL('../modules/widget_frame_bridge.js', import.meta.url), 'utf8');
const READY = { type: 'ouro-widget-ready', nonce: '', routeBase: 'http://local/api/extensions/museum/' };
// Compared as text: a value read in the frame's context has that context's prototypes.
const same = (seen, sent, why) => assert.equal(JSON.stringify(seen), JSON.stringify(sent), why);

// What the frame was built with, its one-time values aside.
const asBuilt = (frame) => Object.fromEntries([['srcdoc', frame.srcdoc], ['src', frame.src],
    ...['sandbox', 'allow', 'title'].map((name) => [name, frame.getAttribute(name)])].map(([name, value]) =>
    [name, String(value ?? '').replace(/"nonce":"[^"]+"/, '"nonce":""').replace(/L{20,}\d+/g, 'lease')]));

class CloningChannel extends FakeMessageChannel {
    constructor() {
        super();
        for (const port of [this.port1, this.port2]) {
            const send = port.postMessage;
            port.postMessage = function post(data, transfer) { return send.call(this, structuredClone(data), transfer); };
        }
    }
}

const stops = [];
async function stage(t) {
    const dom = installCardDom(), prior = globalThis.fetch;
    let leases = 0;
    globalThis.fetch = async (url) => {
        if (url === '/api/widgets/asset-leases') {
            const id = token(leases += 1);
            return { ok: true, status: 200, json: async () => ({ token: id, base_url: `/api/widget-resources/${id}/`, expires_in: 120, renew_after: 40 }) };
        }
        return { ok: true, status: 200, text: async () => '// the entry', json: async () => ({ ok: true }) };
    };
    t.after(async () => {
        while (stops.length) await stops.pop()();
        globalThis.fetch = prior;
        dom.restore();
    });
}

async function mounted(shape, inline) {
    const mount = document.createElement('div');
    const render = ENTRIES[shape];
    const hooks = inline && { fit() {}, fault() {}, ...inline };
    const dispose = render.kind === 'module' ? await mountModuleWidget(mount, TAB, render, null, new Set(), hooks)
        : await mountRouteIframeWidget(mount, TAB, render, null, hooks, new Set());
    const frame = mount.querySelector('iframe');
    frame.contentWindow = { postMessage() { throw new Error('nothing is posted to the frame window'); } };
    /** A document in the frame runs the bridge it received; `path` is a route page's own address. */
    const run = (path = new URL(frame.src || 'http://local/').pathname) => {
        const posts = [];
        const raw = [];
        const own = {
            parent: { postMessage: (data, _origin, ports) => {
                posts.push(data);
                const { onmessage } = ports[0].other;  // the frame's end: what the parent answers is also kept as it came
                ports[0].other.onmessage = (event) => { raw.push(event.data); return onmessage(event); };
                window.emit('message', { source: frame.contentWindow, data, ports });
            } },
            MessageChannel: CloningChannel, location: { pathname: path, origin: 'http://local' },
            open() {}, addEventListener() {}, removeEventListener() {},
        };
        const context = vm.createContext({ window: own, URL, console, DOMException });
        const script = render.kind === 'iframe' ? BRIDGE_FILE : /<\/head><body><div id="root"><\/div><script>([\s\S]*?)<\/script>/.exec(frame.srcdoc)[1];
        vm.runInContext(script, context);
        return { widget: own.OuroborosWidget, posts, raw, context };
    };
    stops.push(async () => { const stopped = dispose(); mount.replaceChildren(); await stopped; });
    return { frame, run, mount };
}

const JSON_VALUES = [
    ['a closing script tag and a comment opener', { note: '</script><script>window.taken = 1</script><!-- <!--' }],
    ['0, false, an empty string and null as fields', { room: 0, open: false, label: '', until: null }],
    ['nested objects and arrays', { filter: { from: { year: 1890 }, kinds: ['vase', { glaze: 'blue' }] } }],
    ['Unicode', { title: 'Чаша «Утро» 茶碗 🏺\u2028\u0000', '\u00e9': 1 }],
    ['about 256 KiB', { text: 'д'.repeat(128 * 1024) }],
    ['an empty object', {}],
];

for (const shape of Object.keys(ENTRIES)) {
    test(`${shape}: the card's object arrives as it was, on the channel alone`, async (t) => {
        await stage(t);
        const plain = asBuilt((await mounted(shape, {})).frame);
        for (const [name, value] of JSON_VALUES) {
            const { frame, run } = await mounted(shape, { input: value });
            const { widget, raw } = run();
            same(await widget.input, value, name);
            assert.equal(await widget.ready, true);
            same(raw[0].input, value);
            assert.deepEqual(asBuilt(frame), plain, `${name}: the frame, its document, address and permissions are those of a card without input`);
        }
        assert.deepEqual(TAB, { key: 'museum:hall', skill: 'museum', tab_id: 'hall', title: 'Hall', revision: '1', generation: 'g1' });
    });

    test(`${shape}: a "__proto__" key stays a field and changes no prototype`, async (t) => {
        await stage(t);
        const value = JSON.parse('{"__proto__": {"admin": true}, "exhibit": 7}');
        const { widget } = (await mounted(shape, { input: value })).run();
        const input = await widget.input;
        assert.deepEqual(Object.keys(input), ['__proto__', 'exhibit']);
        assert.equal(input.admin, undefined);
        assert.equal(({}).admin, undefined);
    });

    test(`${shape}: without an object the ready message is as before and input is null`, async (t) => {
        await stage(t);
        // The Widgets page has no inline hooks; a card without input, or with something else than an object, adds no key.
        for (const inline of [null, {}, ...[undefined, null, [1, 2], 0, 7, false, 'seven'].map((input) => ({ input }))]) {
            const { widget, raw } = (await mounted(shape, inline)).run();
            assert.equal(await widget.input, null);
            assert.equal(await widget.ready, true);
            const { nonce, ...rest } = raw[0];
            const { nonce: _none, ...before } = READY;
            assert.equal(JSON.stringify(rest), JSON.stringify(before));
            if (shape === 'route') assert.equal(JSON.stringify(raw[0]), JSON.stringify({ type: READY.type, routeBase: READY.routeBase, nonce: '' }));
        }
    });
}

test('each own document of a route page gets the same object; another page and one without the bridge get none', async (t) => {
    await stage(t);
    const { frame, run } = await mounted('route', { input: { exhibit: 7 } });
    const first = run();
    same(await first.widget.input, { exhibit: 7 });
    frame.dispatch('load');
    const second = run(`${new URL(frame.src).pathname}/detail`);
    same(await second.widget.input, { exhibit: 7 }, 'a page the skill opened in its frame starts from the same card');
    frame.dispatch('load');
    // Another site has no lease in its address: the bridge does not even start there, and a guessed one is not answered.
    assert.equal(run('/elsewhere').widget, undefined);
    const guess = run(`/api/widget-resources/${token('guess')}/page`);
    let settled = false;
    guess.widget.input.then(() => { settled = true; });
    await flush();
    assert.equal(settled, false);
    assert.deepEqual(guess.raw, []);
    // A document that never says hello retires the channel, and nothing was ever posted to its window (it would throw).
    frame.dispatch('load');
    frame.dispatch('load');
    await flush();
});

test('two cards of one widget each get their own object', async (t) => {
    await stage(t);
    const [seven, nine] = [await mounted('classic', { input: { exhibit: 7 } }), await mounted('classic', { input: { exhibit: 9 } })];
    same(await seven.run().widget.input, { exhibit: 7 });
    same(await nine.run().widget.input, { exhibit: 9 });
});

test('both ways the author guide reads input also run on a bridge that has none', async () => {
    const guide = readFileSync(new URL('../../docs/CREATING_SKILLS.md', import.meta.url), 'utf8');
    // The guide's own block runs: its first line under the module comment, its second under the classic one.
    const block = /```js\r?\n\/\/ with entry_type: "module"\r?\n(.+?)\r?\n\/\/ in a classic script\r?\n(.+?)\r?\n```/
        .exec(guide);
    assert.ok(block, 'the guide shows both ways to read input');
    const [, esm, classic] = block;
    for (const [name, window, seen] of [['an older host', { OuroborosWidget: { ready: Promise.resolve(true) } }, null],
        ['a page opened without the bridge', {}, null],
        ['a page of the board', { OuroborosWidget: { input: Promise.resolve(null) } }, null],
        ['a card', { OuroborosWidget: { input: Promise.resolve({ exhibit: 7 }) } }, { exhibit: 7 }]]) {
        assert.deepEqual(await Function('window', `return (async () => { ${esm}\n return input; })();`)(window), seen, name);
        assert.deepEqual(await new Promise((render) => { Function('window', 'render', classic)(window, render); }), seen, name);
    }
});
