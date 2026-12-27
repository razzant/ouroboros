// Skills' page modules (host_modules.js) over the real contributions store and a fake page: the versioned context
// and nothing else, every failure (import, throw, reject, no start in time, a provider it does not declare) turning
// that one contribution off with one ordinary notice while the rest run, disposal on leave, revision change, Panic and
// unload, and recovery through the start ledger: an entry before every import, a module held after a start the page did
// not outlive (named once, Start it mounts it, a new revision mounts as usual), and `?hold=all`. What stands is a case
// (`pageModuleCases`): one per contribution and revision, followed by the facts listeners as it comes and goes.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyPayload, pendingMisses, tx } from '../modules/i18n.js';
import { createContributionsStore } from '../modules/contributions.js';
import { createHolds, HOLDS_KEY } from '../modules/holds.js';
import { createHostModules, originFacts, pageModuleCases } from '../modules/host_modules.js';

const tick = (ms = 0) => new Promise((resolve) => setTimeout(resolve, ms));

function events() {
    const listeners = new Map();
    return {
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
        },
        removeEventListener(type, fn) { listeners.get(type)?.delete(fn); },
        emit(type, event = {}) { for (const fn of [...(listeners.get(type) || [])]) fn({ type, ...event }); },
        listenerCount: () => [...listeners.values()].reduce((count, set) => count + set.size, 0),
    };
}

function storage({ refuse = false } = {}) {
    const map = new Map();
    return { map, getItem: (key) => (map.has(key) ? map.get(key) : null),
        setItem(key, value) { if (refuse) throw new Error('QuotaExceededError'); map.set(key, String(value)); },
        removeItem: (key) => map.delete(key) };
}

const hostItem = (key, extra = {}) => {
    const [skill, id] = key.split(':');
    return { key, skill, skill_label: skill, id, label: skill, title: '', icon: '', order: 0, revision: 'r1',
        render: { kind: 'host', url: `/api/extensions/${skill}/ui/r1/ui/${id}.js` }, ...extra };
};

const ledger = (store) => JSON.parse(store.map.get(HOLDS_KEY) || 'null')?.entries || {};
const seeded = (entries) => {
    const local = storage();
    local.setItem(HOLDS_KEY, JSON.stringify({ v: 1, entries }));
    return local;
};

async function setup({ items = [], modules = {}, href = 'http://127.0.0.1:8765/#chat', local = storage(),
    session = storage(), now = 1_000_000, start = true, page = {} } = {}) {
    let payload = { contributions: items };
    const reads = [];
    const store = createContributionsStore({ client: { uiContributions: async () => { reads.push(1); return payload; } } });
    const clock = { now };
    const win = Object.assign(events(), {
        location: { href, hostname: new URL(href).hostname, replace: (url) => win.navigations.push(url) },
        navigations: [], localStorage: local, sessionStorage: session, isSecureContext: true,
        matchMedia: (query) => ({ matches: query.includes('reduce') }),
    });
    const doc = Object.assign(events(), { documentElement: { dataset: { theme: 'dark' } } }, page);
    const imported = [];
    const ledgerAtImport = [];
    const notices = [];
    const drafts = [];
    // The ledger's own page-lifetime listener sits on a window of its own: the runtime's listeners are counted below.
    const holds = createHolds({ win: { location: win.location, localStorage: local, sessionStorage: session }, now: () => clock.now });
    const runtime = createHostModules({ store, win, doc, holds, mountTimeoutMs: 40, settleMs: 10,
        draft: { insert: (text) => { drafts.push(text); return true; } },
        notice: (text, tone, options = {}) => {
            const entry = { text, tone, ...options, disposed: false, dispose() { entry.disposed = true; } };
            notices.push(entry);
            return entry;
        },
        importModule: async (url) => {
            imported.push(url);
            ledgerAtImport.push({ ...ledger(local), ...ledger(session) });
            const found = modules[url];
            if (found instanceof Error) throw found;
            return typeof found === 'function' ? found() : found;
        } });
    await store.refresh();
    if (start) runtime.start();
    await tick();
    return { store, runtime, holds, win, doc, local, session, clock, imported, ledgerAtImport, notices, drafts, reads,
        async publish(next) { payload = { contributions: next }; await store.refresh(); await tick(); } };
}

test('a live page module mounts with exactly the versioned context and is let go when its skill leaves', async () => {
    const seen = [];
    let disposed = 0;
    const impl = { label: 'Device voice', voices: () => [], speak: async () => {}, stop() {} };
    const voice = hostItem('device_voice:tts', { provides: 'tts', runtime: 'client', destination: 'device',
        label: 'Device voice', skill_label: 'Device voice' });
    const plain = { ...hostItem('templates:simpler'), placement: 'composer.plus', render: { kind: 'declarative', url: '' } };
    const h = await setup({ items: [voice, plain], modules: { [voice.render.url]: { mount(ctx) {
        seen.push(ctx);
        ctx.providers.register('tts', impl);
        return { dispose() { disposed += 1; } };
    } } } });
    assert.deepEqual(h.imported, [voice.render.url], 'only render.kind host runs page code');
    const [ctx] = seen;
    assert.deepEqual(Object.keys(ctx).sort(), ['api', 'draft', 'key', 'notice', 'origin', 'providers', 'signal', 'skill', 'style', 'theme'],
        'nothing else: no composer, no feed, no stubs');
    assert.equal(Object.isFrozen(ctx), true);
    assert.deepEqual([ctx.api, ctx.skill, ctx.key], [1, 'device_voice', 'device_voice:tts']);
    assert.deepEqual(Object.keys(ctx.providers), ['register']);
    assert.deepEqual(Object.keys(ctx.draft), ['insert']);
    assert.deepEqual({ ...ctx.origin }, { secure: true, loopback: true });
    assert.equal(ctx.theme.dark, true);
    h.doc.documentElement.dataset.theme = 'light';
    assert.equal(ctx.theme.dark, false, 'theme facts are read when asked');
    assert.equal(ctx.theme.reducedMotion, true);
    assert.equal(ctx.draft.insert('Read this to me'), true);
    assert.deepEqual(h.drafts, ['Read this to me']);
    ctx.notice('No voices on this device');
    assert.deepEqual(h.notices.map((notice) => notice.text), ['Device voice: No voices on this device'], 'a notice names its skill');
    assert.deepEqual(h.runtime.mounted(), ['device_voice:tts']);
    assert.deepEqual(h.runtime.clientProviders('tts').map((entry) => [entry.key, entry.kind, entry.destination, entry.impl]),
        [['device_voice:tts', 'tts', 'device', impl]]);
    assert.deepEqual(h.runtime.clientProviders('stt'), []);
    let heard = 0;
    h.runtime.onProvidersChange(() => { heard += 1; });
    await h.publish([plain]);
    assert.equal(disposed, 1, 'a skill that left is disposed');
    assert.equal(ctx.signal.aborted, true);
    assert.deepEqual(h.runtime.clientProviders('tts'), [], 'and its provider is gone');
    assert.equal(heard, 1);
    assert.equal(ctx.draft.insert('late'), false, 'a disposed module can no longer write');
    assert.deepEqual(h.drafts, ['Read this to me']);
});

// A look is a skill's own stylesheet (owner 22.12.2026): no edit of the core, and nothing left behind.
test('a page module\'s stylesheet is on the page with it and gone with it; only a file of its own that loads goes there', async () => {
    const own = 'http://127.0.0.1:8765/api/extensions/my-look/ui/r1/ui/look.css';
    const look = async (path, { loads = true, leave = null, before = null } = {}) => {
        const item = hostItem('my-look:look'), sheets = [], seen = [];
        const h = await setup({ items: [item], start: false, modules: { [item.render.url]: { async mount(ctx) {
            await before?.(h);
            await ctx.style(path).catch((error) => { seen.push(error.message); throw error; });
            seen.push(sheets.map((node) => [node.rel, node.href]));
        } } } });
        Object.assign(h.doc, { createElement: () => { const node = { remove: () => sheets.splice(sheets.indexOf(node), 1) }; return node; },
            head: { append(node) { sheets.push(node); if (loads !== null) setTimeout(() => (loads ? node.onload() : node.onerror())); } } });
        h.runtime.start();
        await tick(5);
        await leave?.(h);
        return { seen, left: sheets.length, notices: h.notices.map(({ text }) => text) };
    };
    for (const leave of [(h) => h.publish([]), (h) => h.win.emit('ouro:panic')]) {
        assert.deepEqual(await look('./look.css', { leave }), { seen: [[['stylesheet', own]]], left: 0, notices: [] });
    }
    assert.equal((await look('./look.css')).left, 1, 'it stays while the module does');
    // Off while the sheet loads or before it is asked for: the module's start ends, with no sheet and no fault of the skill.
    for (const when of ['leave', 'before']) {
        assert.deepEqual(await look('./look.css', { loads: null, [when]: (h) => h.publish([]) }), { seen: ['the module was let go'], left: 0, notices: [] }, when);
    }
    for (const [path, loads, reason] of [['./look.css', false, 'did not load'], ['../plugin.css', true, 'is not a file of this skill'],
        [`${'../'.repeat(2)}r0/ui/look.css`, true, 'is not a file of this skill'], ['https://example.com/x.css', true, 'is not a file of this skill']]) {
        const { left, notices } = await look(path, { loads });
        assert.deepEqual([left, notices.length], [0, 1], path);
        assert.ok(notices[0].includes(reason), notices[0]);
    }
});

// The page a look lives in: its sheets in order, how often the host told the charts, and what the last page left.
async function lookPage({ early = [], local = storage(), href, items = [hostItem('my-look:look')], mount, loads = true } = {}) {
    const sheets = [], page = { repaints: 0, sheets, hrefs: () => sheets.map((node) => node.href.split('/ui/').pop()) };
    const node = (init = {}) => ({ dataset: {}, isConnected: true, sheet: null, ...init,
        remove() { if (sheets.includes(this)) sheets.splice(sheets.indexOf(this), 1); this.isConnected = false; } });
    for (const [key, file, sheet = {}] of early) {
        sheets.push(node({ dataset: { look: key }, sheet, href: `http://127.0.0.1:8765/api/extensions/my-look/ui/r1/ui/${file}` }));
    }
    const h = await setup({ items, local, ...(href ? { href } : {}), start: false,
        page: { querySelectorAll: () => [...sheets], createElement: () => node(),
            head: { append(link) { sheets.push(link); setTimeout(() => { if (loads) { link.sheet = {}; link.onload(); } else link.onerror(); }); } } },
        modules: Object.fromEntries(items.map((item) => [item.render.url, { mount: mount || ((ctx) => ctx.style('./look.css')) }])) });
    h.win.ouroTheme = { repainted: () => { page.repaints += 1; } };
    h.runtime.start();
    await tick(5);
    return Object.assign(page, h, { looks: () => JSON.parse(local.map.get(HOLDS_KEY) || 'null')?.looks });
}
const OWN = 'http://127.0.0.1:8765/api/extensions/my-look/ui/r1/ui/look.css';

test('a stylesheet that comes or goes tells the charts once, and one that never applied tells nothing', async () => {
    const page = await lookPage();
    assert.equal(page.repaints, 1, 'it came');
    await page.publish([]);
    assert.deepEqual([page.repaints, page.sheets.length], [2, 0], 'it went');
    assert.equal((await lookPage({ loads: false })).repaints, 0);
    const leaving = await lookPage();
    leaving.win.emit('pagehide');
    assert.deepEqual([leaving.repaints, leaving.sheets.length], [1, 0], 'a page that goes away redraws nothing');
    const stopped = await lookPage();
    stopped.win.emit('ouro:panic');
    assert.equal(stopped.repaints, 2, 'Panic leaves the page on screen');
});

test('a start the page outlived leaves its stylesheets to the next page; a failed or a later one does not', async () => {
    const page = await lookPage();
    assert.equal(page.looks(), undefined, 'not before the start settled');
    await tick(20);
    assert.deepEqual(page.looks(), { 'module:my-look:look': [{ href: OWN, place: 0 }] });
    const failed = await lookPage({ mount: async (ctx) => { await ctx.style('./look.css'); throw new Error('broke'); } });
    await tick(20);
    assert.equal(failed.looks(), undefined);
    let late;
    const slow = await lookPage({ mount: (ctx) => { late = ctx; } });
    await late.style('./look.css');
    await tick(20);
    assert.deepEqual([slow.looks(), slow.sheets.length], [undefined, 1], 'a sheet asked for after the start is no part of it');
});

test('a sheet is remembered at its place among the looks, not at the moment its start settled', async () => {
    const [slow, quick] = [hostItem('my-look:slow'), hostItem('my-look:quick')];
    const page = await lookPage({ items: [slow, quick], mount: async (ctx) => {
        await ctx.style(`./${ctx.key.split(':')[1]}.css`);
        if (ctx.key === slow.key) await tick(20);
    } });
    await tick(45);
    assert.deepEqual(page.hrefs(), ['slow.css', 'quick.css']);
    assert.deepEqual(Object.entries(page.looks()).map(([key, [{ place }]]) => [key, place]),
        [['module:my-look:quick', 1], ['module:my-look:slow', 0]]);
});

test('the module takes over the sheet the page opened with: no second one, no repaint; off removes it as usual', async () => {
    for (const sheet of [{}, null]) {
        const page = await lookPage({ early: [['module:my-look:look', 'look.css', sheet]] });
        const [link] = page.sheets;
        if (!sheet) { assert.deepEqual(page.runtime.mounted(), [], 'its start waits for it'); link.sheet = {}; link.onload(); await tick(); }
        assert.deepEqual([page.runtime.mounted(), page.sheets.length, page.repaints], [['my-look:look'], 1, 0]);
        await page.publish([]);
        assert.deepEqual([page.sheets.length, page.repaints], [0, 1]);
    }
});

test('an early sheet no module asks for leaves the page: another file, a skill that is off, a held module, Panic', async () => {
    const early = [['module:my-look:look', 'old.css']];
    assert.deepEqual((await lookPage({ early })).hrefs(), ['look.css'], 'the module asked for another file');
    assert.deepEqual((await lookPage({ early, items: [] })).hrefs(), [], 'the skill is off');
    const held = await lookPage({ early, href: 'http://127.0.0.1:8765/?hold=all#chat' });
    assert.deepEqual([held.hrefs(), held.imported], [[], []]);
    const stopped = await lookPage({ early, mount: () => new Promise(() => {}) });
    assert.deepEqual(stopped.hrefs(), ['old.css'], 'it stays while its module starts');
    stopped.win.emit('ouro:panic');
    assert.deepEqual(stopped.hrefs(), []);
});

test('page-module facts stay observable after a producer failure', async () => {
    const item = hostItem('demo:voice', { runtime: 'client', provides: 'tts' });
    const h = await setup({ items: [item], modules: { [item.render.url]: new Error('broken module') }, start: false });
    let changes = 0;
    const off = h.runtime.onFactsChange(() => { changes += 1; });
    h.runtime.start();
    await tick(10);
    assert.equal(h.runtime.pageModuleFacts().faults[0].key, item.key);
    assert.ok(changes >= 1, 'a producer failure reaches the Skills consumer');
    off();
    h.runtime.destroy();
});

test('held-module facts expose one owner recovery path', async () => {
    const item = hostItem('demo:voice', { runtime: 'client', provides: 'tts' });
    const local = seeded({ [`module:${item.key}`]: { reason: 'start', rev: 'r1', at: 1 } });
    const h = await setup({ items: [item], local, modules: { [item.render.url]: { mount: () => ({ dispose() {} }) } } });
    assert.equal(h.runtime.pageModuleFacts().held[0].key, item.key);
    assert.equal(h.runtime.startHeldModule(item.key), true);
    await tick();
    assert.deepEqual(h.runtime.mounted(), [item.key]);
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()), [], 'the started module is no case');
    assert.equal(h.notices.length, 1, 'starting it tells nothing again');
    h.runtime.destroy();
});

test('Start it starts only what is held now: a second press while the first start is in flight keeps its ledger entry', async () => {
    const item = hostItem('demo:voice', { runtime: 'client', provides: 'tts' });
    const local = seeded({ [`module:${item.key}`]: { reason: 'start', rev: 'r1', at: 1 } });
    // The import never answers within this test: the start is in flight when the other surface is pressed.
    const h = await setup({ items: [item], local, modules: { [item.render.url]: () => new Promise(() => {}) } });
    const [notice] = h.notices;
    assert.equal(h.runtime.startHeldModule(item.key, 'r1'), true, 'started from Settings or Skills');
    assert.equal(ledger(h.local)[`module:${item.key}`]?.reason, 'start', 'its start stands in the ledger');
    notice.action.run();  // the notice still shows its Start it
    // The page dies before the start settles: the next load finds the hold and does not run the module by itself.
    const next = await setup({ items: [item], local: seeded(ledger(h.local)), modules: { [item.render.url]: { mount: () => ({ dispose() {} }) } } });
    assert.deepEqual(next.imported, [], 'the next load still holds the module');
    assert.equal(next.runtime.pageModuleFacts().held[0]?.key, item.key);
    assert.equal(h.runtime.startHeldModule(item.key, 'r1'), false, 'a module no longer held starts nothing');
    next.runtime.destroy();
    h.runtime.destroy();
});

test('held recovery refuses after the page has stopped', async () => {
    const item = hostItem('demo:voice', { runtime: 'client', provides: 'tts' });
    const local = seeded({ [`module:${item.key}`]: { reason: 'start', rev: 'r1', at: 1 } });
    const h = await setup({ items: [item], local, modules: { [item.render.url]: { mount: () => ({ dispose() {} }) } } });
    let factChanges = 0;
    const off = h.runtime.onFactsChange(() => { factChanges += 1; });
    h.runtime.stop();
    assert.equal(h.runtime.startHeldModule(item.key), false);
    assert.equal(h.runtime.pageModuleFacts().held[0].key, item.key, 'the hold stays available for a fresh page');
    assert.equal(h.runtime.pageModuleFacts().stopped, true, 'the consumer can distinguish a stopped page runtime');
    assert.ok(factChanges >= 1, 'stopping the page repaints Skills consumers');
    assert.equal(h.notices[0].disposed, true, 'stopping the page removes the dead toast recovery action');
    off();
    h.runtime.destroy();
});

test('after this page\'s Panic the facts are still told when they move: an update or a removal takes the case away', async () => {
    const item = hostItem('demo:voice', { runtime: 'client', provides: 'tts' });
    const next = hostItem('demo:voice', { revision: 'r2', render: { kind: 'host', url: '/api/extensions/demo/ui/r2/ui/voice.js' } });
    const local = seeded({ [`module:${item.key}`]: { reason: 'start', rev: 'r1', at: 1 } });
    const h = await setup({ items: [item], local, modules: { [item.render.url]: { mount: () => ({ dispose() {} }) } } });
    h.runtime.stop();
    let heard = 0;
    h.runtime.onFactsChange(() => { heard += 1; });
    await h.publish([item]);
    assert.equal(heard, 0, 'a store change that moves no fact tells nobody');
    await h.publish([next]);
    assert.equal(heard, 1, 'a new revision while stopped is told');
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()), [], 'and the old case is gone');
    assert.deepEqual(h.imported, [], 'nothing mounts after Panic');
    h.runtime.destroy();
});

test('a held notice that has left is let go: Panic withdraws only the notices still shown', async () => {
    const one = hostItem('one:x');
    const two = hostItem('two:x');
    const modules = Object.fromEntries([one, two].map((item) => [item.render.url, { mount: () => ({ dispose() {} }) }]));
    const h = await setup({ items: [one, two], modules, href: 'http://127.0.0.1:8765/?hold=all#chat',
        local: seeded({ 'module:one:x': { reason: 'start', rev: 'r1', at: 1 } }) });
    assert.equal(h.notices.length, 2, 'one notice per reason');
    const [left, shown] = h.notices;
    let leftDisposals = 0;
    Object.assign(left, { isConnected: false, dispose() { leftDisposals += 1; } });  // its time ran out
    shown.isConnected = true;
    h.runtime.stop();
    assert.equal(leftDisposals, 0, 'a notice that left is no longer held');
    assert.equal(shown.disposed, true, 'the one still shown loses its Start it');
    h.runtime.destroy();
});

test('a module that fails in any way is off for this page with one notice naming it; the others run', async () => {
    const good = hostItem('good:ok');
    const failing = {
        missing: [hostItem('missing:x'), new Error('HTTP 404')],
        thrower: [hostItem('thrower:x'), { mount() { throw new Error('boom'); } }],
        rejecter: [hostItem('rejecter:x'), { mount: async () => { throw new Error('nope'); } }],
        silent: [hostItem('silent:x', { label: 'Silent clock', skill_label: 'Clock' }), { mount: () => new Promise(() => {}) }],
        empty: [hostItem('empty:x'), {}],
    };
    const modules = { [good.render.url]: { mount: () => ({ dispose() {} }) } };
    for (const [item, module] of Object.values(failing)) modules[item.render.url] = module;
    const h = await setup({ items: [good, ...Object.values(failing).map(([item]) => item)], modules });
    await tick(80);
    assert.deepEqual(h.runtime.mounted(), ['good:ok']);
    assert.deepEqual(Object.fromEntries(Object.values(failing).map(([item]) => [item.key, h.store.fault(item.key)])), {
        'missing:x': 'HTTP 404', 'thrower:x': 'boom', 'rejecter:x': 'nope', 'silent:x': 'it did not start in time',
        'empty:x': 'the module exports no mount(ctx)' });
    assert.equal(h.notices.length, 5);
    assert.ok(h.notices.every((notice) => notice.tone === 'warn' && notice.ttl === undefined),
        'each one has the ordinary lifetime and leaves by itself');
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()).map((item) => `${item.key} ${item.action}`).sort(),
        Object.values(failing).map(([item]) => `${item.key} open`).sort(), 'while each fault stands as its case');
    assert.ok(h.notices.some((notice) => notice.text === 'Silent clock (Clock) stopped working: it did not start in time. '
        + 'It stays off until you reload or update the skill.'));
    assert.equal(h.reads.length, 2, 'a failed import reads the projection again before it calls the module broken');
    const other = { ...hostItem('other:y'), placement: 'composer.plus', render: { kind: 'declarative', url: '' } };
    await h.publish([good, other, ...Object.values(failing).map(([item]) => item)]);
    assert.equal(h.imported.length, 6, 'a changed projection with the same revisions mounts none of them again');
    const fixed = hostItem('thrower:x', { revision: 'r2', render: { kind: 'host', url: '/api/extensions/thrower/ui/r2/ui/x.js' } });
    modules[fixed.render.url] = { mount: () => ({ dispose() {} }) };
    await h.publish([good, fixed]);
    assert.deepEqual(h.runtime.mounted().sort(), ['good:ok', 'thrower:x'], 'the skill\'s next revision is back on');
});

test('a revision change disposes the old module before the new revision mounts; a late start is let go', async () => {
    const order = [];
    let release = null;
    const first = hostItem('clock:x');
    const second = hostItem('clock:x', { revision: 'r2', render: { kind: 'host', url: '/api/extensions/clock/ui/r2/ui/x.js' } });
    const slow = hostItem('slow:x');
    const h = await setup({ items: [first, slow], modules: {
        [first.render.url]: { mount: () => { order.push('mount r1'); return { dispose: () => order.push('dispose r1') }; } },
        [second.render.url]: { mount: () => { order.push('mount r2'); return { dispose: () => order.push('dispose r2') }; } },
        [slow.render.url]: { mount: () => new Promise((resolve) => { release = resolve; }) },
    } });
    await h.publish([second, slow]);
    assert.deepEqual(order, ['mount r1', 'dispose r1', 'mount r2']);
    await tick(80);
    assert.equal(h.store.fault('slow:x'), 'it did not start in time');
    let lateDisposed = 0;
    release({ dispose: () => { lateDisposed += 1; } });
    await tick();
    assert.equal(lateDisposed, 1, 'a module that starts after its bound is disposed when it lands');
});

test('a module may register only the client provider its contribution declares', async () => {
    const placed = hostItem('notes:panel', { placement: 'composer.plus' });
    const voice = hostItem('speech:stt', { provides: 'stt', runtime: 'client', destination: 'vendor:Google' });
    const h = await setup({ items: [placed, voice], modules: {
        [placed.render.url]: { mount(ctx) { ctx.providers.register('stt', { start() {} }); } },
        [voice.render.url]: { mount(ctx) { ctx.providers.register('stt', null); } },
    } });
    assert.equal(h.store.fault('notes:panel'), 'notes:panel declares no client stt provider to register');
    assert.equal(h.store.fault('speech:stt'), 'providers.register(kind, impl) needs the provider object');
    assert.deepEqual(h.runtime.clientProviders('stt'), []);
    const fine = hostItem('speech:stt', { provides: 'stt', runtime: 'client', destination: 'vendor:Google', revision: 'r2',
        render: { kind: 'host', url: '/api/extensions/speech/ui/r2/ui/stt.js' } });
    const impl = { label: 'Browser speech', available: () => ({ ok: true }), start() {} };
    let unregister = null;
    const h2 = await setup({ items: [fine], modules: { [fine.render.url]: { mount(ctx) {
        unregister = ctx.providers.register('stt', impl);
        return { dispose() {} };
    } } } });
    assert.deepEqual(h2.runtime.clientProviders('stt').map((entry) => [entry.key, entry.destination, entry.impl]),
        [['speech:stt', 'vendor:Google', impl]]);
    unregister();
    assert.deepEqual(h2.runtime.clientProviders('stt'), [], 'a module may withdraw its provider itself');
});

test('each start stands in the ledger before its import and goes a second after it settled', async () => {
    const one = hostItem('one:x');
    const two = hostItem('two:x');
    const h = await setup({ items: [one, two], modules: {
        [one.render.url]: { mount: () => ({ dispose() {} }) }, [two.render.url]: new Error('HTTP 404') } });
    assert.equal(h.ledgerAtImport.length, 2);
    assert.deepEqual(h.ledgerAtImport[0]['module:one:x'], { reason: 'start', rev: 'r1', at: 1_000_000, n: 1 },
        'written before the module\'s first byte runs');
    await tick(30);
    assert.deepEqual(ledger(h.local), {}, 'a start that mounted or failed with the page alive leaves nothing');
});

test('a module whose last start the page did not outlive is held, named once, and Start it mounts it', async () => {
    const one = hostItem('one:x', { skill_label: 'Device voice' });
    const two = hostItem('two:x');
    let mounted = 0;
    const modules = { [one.render.url]: { mount: () => { mounted += 1; return { dispose() {} }; } },
        [two.render.url]: { mount: () => ({ dispose() {} }) } };
    const local = seeded({ 'module:one:x': { reason: 'start', rev: 'r1', at: 1 }, 'module:two:x': { reason: 'start', rev: 'r0', at: 1 } });
    const h = await setup({ items: [one, two], modules, local });
    assert.deepEqual(h.imported, [two.render.url], 'a hold of an older revision is not this revision\'s');
    const [held] = h.notices;
    assert.equal(held.text, 'Device voice did not start: the page stopped while it was starting last time.');
    assert.deepEqual([held.tone, held.ttl, held.action.label], ['warn', undefined, 'Start it'],
        'an ordinary notice that keeps Start it while it shows');
    await h.publish([one, two, { ...hostItem('plain:z'), placement: 'composer.plus', render: { kind: 'declarative', url: '' } }]);
    assert.equal(h.notices.length, 1, 'a lifecycle change neither mounts it nor names it again');
    held.action.run();
    await tick();
    assert.equal(mounted, 1);
    assert.deepEqual(h.runtime.mounted().sort(), ['one:x', 'two:x']);
    const fixed = hostItem('one:x', { revision: 'r2', render: { kind: 'host', url: '/api/extensions/one/ui/r2/ui/x.js' } });
    modules[fixed.render.url] = { mount: () => ({ dispose() {} }) };
    const updated = await setup({ items: [fixed], modules, local: seeded({ 'module:one:x': { reason: 'start', rev: 'r1', at: 1 } }) });
    assert.deepEqual(updated.runtime.mounted(), ['one:x'], 'the skill\'s next revision starts as usual');
    assert.deepEqual(updated.notices, []);
});

test('a held case leaves with its contribution, and the facts listeners hear it', async () => {
    const item = hostItem('demo:voice', { runtime: 'client', provides: 'tts' });
    const local = seeded({ [`module:${item.key}`]: { reason: 'start', rev: 'r1', at: 1 } });
    const h = await setup({ items: [item], local, modules: { [item.render.url]: { mount: () => ({ dispose() {} }) } }, start: false });
    let heard = 0;
    h.runtime.onFactsChange(() => { heard += 1; });
    h.runtime.start();
    assert.equal(heard, 1, 'a hold found at the start is told to the places that say it');
    assert.equal(pageModuleCases(h.runtime.pageModuleFacts()).length, 1);
    await h.publish([item, { ...hostItem('plain:z'), placement: 'composer.plus', render: { kind: 'declarative', url: '' } }]);
    assert.equal(heard, 1, 'a store change that moves no page-module fact tells nobody');
    await h.publish([]);
    assert.equal(heard, 2, 'the skill leaving is told without a reopen');
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()), []);
    assert.equal(h.notices.length, 1, 'and nothing is told again');
    h.runtime.destroy();
});

test('one case per contribution and revision: two modules of one skill are two, a working one none', () => {
    const facts = {
        faults: [{ key: 'voice:stt', revision: 'r1', skill: 'voice', skill_label: 'Voice', label: 'Dictation', reason: 'boom', current: true },
            { key: 'voice:old', revision: 'r0', skill: 'voice', label: 'Old', reason: 'gone', current: false }],
        held: [{ key: 'voice:tts', revision: 'r1', skill: 'voice', skill_label: 'Voice', label: 'Reading', reason: 'start' },
            { key: 'voice:stt', revision: 'r1', skill: 'voice', skill_label: 'Voice', label: 'Dictation', reason: 'start' }],
    };
    assert.deepEqual(pageModuleCases(facts).map((item) => [item.id, item.kind, item.action, item.label, item.text, item.note]), [
        ['voice:stt@r1', 'fault', 'open', 'Open', 'Dictation (Voice) stopped working', 'boom'],
        ['voice:tts@r1', 'held', 'start', 'Start it', 'Reading (Voice) did not start',
            'Held back: the page stopped while this was starting last time.'],
    ], 'a fault first; a replaced revision\'s fault and a second fact of the same case are no case of their own');
    assert.deepEqual(pageModuleCases({ ...facts, stopped: true }).map((item) => [item.action, item.note]),
        [['open', 'boom'], ['open', 'Reload this page to restore it.']], 'after Panic a hold opens its skill and says why');
    assert.deepEqual(pageModuleCases({ faults: [], held: [] }), []);
    assert.deepEqual(pageModuleCases(), []);
});

test('starting one of two held modules tells nothing again; a stale button cannot start a replaced revision', async () => {
    const one = hostItem('voice:tts');
    const two = hostItem('voice:stt');
    const next = hostItem('voice:stt', { revision: 'r2', render: { kind: 'host', url: '/api/extensions/voice/ui/r2/ui/stt.js' } });
    const modules = Object.fromEntries([one, two, next].map((item) => [item.render.url, { mount: () => ({ dispose() {} }) }]));
    const h = await setup({ items: [one, two], modules, href: 'http://127.0.0.1:8765/?hold=all#chat' });
    assert.equal(h.notices.length, 1, 'held together, told once');
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()).map((item) => item.id), ['voice:tts@r1', 'voice:stt@r1']);
    assert.equal(h.runtime.startHeldModule('voice:tts', 'r1'), true);
    await tick();
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()).map((item) => item.id), ['voice:stt@r1'], 'exactly one case left');
    assert.equal(h.notices.length, 1, 'no second notice for the one still held');
    await h.publish([one, next]);
    assert.deepEqual(pageModuleCases(h.runtime.pageModuleFacts()).map((item) => item.id), ['voice:stt@r2'], 'a new revision retires the old case');
    assert.equal(h.runtime.startHeldModule('voice:stt', 'r1'), false, 'a button drawn for r1 starts nothing');
    assert.deepEqual(h.runtime.mounted(), ['voice:tts']);
    assert.equal(h.runtime.startHeldModule('voice:stt', 'r2'), true);
    await tick();
    assert.deepEqual(h.runtime.mounted().sort(), ['voice:stt', 'voice:tts']);
    h.runtime.destroy();
});

test('?hold=all holds every page module for that load, each released by Start it', async () => {
    const one = hostItem('one:x');
    const modules = { [one.render.url]: { mount: () => ({ dispose() {} }) } };
    const h = await setup({ items: [one], modules, href: 'http://127.0.0.1:8765/?hold=all#chat' });
    assert.deepEqual(h.imported, []);
    const [held] = h.notices;
    assert.equal(held.text, 'one did not start: this page was opened with everything held.');
    held.action.run();
    await tick();
    assert.deepEqual(h.runtime.mounted(), ['one:x']);
    const plain = await setup({ items: [one], modules });
    assert.deepEqual(plain.runtime.mounted(), ['one:x'], 'without the flag and with no hold, page code runs');
    assert.deepEqual(plain.notices, []);
});

test('Panic and an unload dispose every module and none mounts again; a page kept for back-forward keeps them', async () => {
    let disposed = 0;
    const one = hostItem('one:x');
    const modules = { [one.render.url]: { mount: () => ({ dispose: () => { disposed += 1; } }) } };
    const h = await setup({ items: [one], modules });
    h.win.emit('pagehide', { persisted: true });
    assert.deepEqual([disposed, h.runtime.mode()], [0, 'running']);
    h.win.emit('ouro:panic');
    assert.deepEqual([disposed, h.runtime.mode()], [1, 'stopped']);
    const next = hostItem('one:x', { revision: 'r2', render: { kind: 'host', url: '/api/extensions/one/ui/r2/ui/x.js' } });
    await h.publish([next]);
    assert.equal(h.imported.length, 1, 'after Panic nothing mounts again in this page');
    const u = await setup({ items: [one], modules });
    u.win.emit('pagehide', { persisted: false });
    assert.deepEqual([disposed, u.runtime.mode()], [2, 'stopped']);
    assert.deepEqual(ledger(u.local), {}, 'an orderly end leaves no hold');
    u.runtime.destroy();
    assert.equal(u.win.listenerCount() + u.doc.listenerCount(), 0, 'destroy releases the page listeners');
});

test('where local storage refuses a write the ledger lives in session storage', async () => {
    const one = hostItem('one:x');
    const h = await setup({ items: [one], local: storage({ refuse: true }),
        modules: { [one.render.url]: { mount: () => ({ dispose() {} }) } } });
    assert.ok(h.ledgerAtImport[0]['module:one:x'], 'the entry stood during the import');
    await tick(30);
    assert.deepEqual(ledger(h.session), {}, 'and went after it');
});

test('origin facts', () => {
    assert.deepEqual(originFacts({ location: { hostname: 'ouro.localhost' }, isSecureContext: true }), { secure: true, loopback: true });
    assert.deepEqual(originFacts({ location: { hostname: '192.168.1.20' }, isSecureContext: false }), { secure: false, loopback: false });
    assert.deepEqual(originFacts({ location: { hostname: '[::1]' } }), { secure: false, loopback: true });
});

test('a module’s own words in a notice stand as written beside its skill’s name, and neither is asked of the translator', async (t) => {
    applyPayload({ language: 'ru', english: false, revision: 1, entries: { Settings: { text: 'Настройки' } } });
    t.after(() => applyPayload({ language: '', english: true, revision: 0, entries: {} }));
    const item = hostItem('quill:look', { skill_label: 'Settings', label: 'Settings' });
    const h = await setup({ items: [item], modules: { [item.render.url]: { mount(ctx) { ctx.notice('quill has no voices'); throw new Error('quill broke'); } } } });
    await tick();
    assert.deepEqual(h.notices.map(({ text }) => tx(text)), ['Settings: quill has no voices', 'Settings stopped working: quill broke. It stays off until you reload or update the skill.']);
    assert.deepEqual(pendingMisses(), ['{name} stopped working: {reason}. It stays off until you reload or update the skill.']);
});
