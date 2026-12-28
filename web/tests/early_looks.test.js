// The looks of the window's last page before the first paint (early_looks.js): its sheets go on the page in order, once per
// record and for a second at most until they load, never against a hold or `?hold=all`. The start ledger, written here by
// the real holds.js, is only read, and in the one store this page keeps it in.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createHolds, HOLDS_KEY } from '../modules/holds.js';
import { LOOKS_KEY } from '../modules/host_modules.js';

const source = fs.readFileSync(new URL('../early_looks.js', import.meta.url), 'utf8');
const ORIGIN = 'http://127.0.0.1:8765';
const sheet = (skill, file = 'look.css') => `${ORIGIN}/api/extensions/${skill}/ui/r1/ui/${file}`;
const row = (skill, file) => ({ key: `module:${skill}:look`, rev: 'r1', href: sheet(skill, file) });

function storage({ refuse = () => false } = {}) {
    const map = new Map(), writes = [];
    return { map, writes, getItem: (key) => map.get(key) ?? null, removeItem: (key) => map.delete(key),
        setItem(key, value) { if (refuse()) throw new Error('QuotaExceededError'); writes.push(key); map.set(key, String(value)); } };
}

/** The window's session storage as its last page left it: host_modules.js writes these rows. */
function recordOf(...rows) {
    const session = storage();
    session.map.set(LOOKS_KEY, JSON.stringify(rows));
    return session;
}

const ledgerOf = (local, session) => createHolds({ win: { location: { href: `${ORIGIN}/` }, localStorage: local, sessionStorage: session } });

function open({ local = storage(), session = storage(), href = `${ORIGIN}/#chat` } = {}) {
    const links = [], timers = [];
    let repaints = 0;
    // `rel` and `href` are properties here, the rest attributes; a clone listens to nothing, as in the DOM.
    const link = (init = {}) => {
        const on = {};
        return { dataset: {}, attributes: {}, ...init,
            setAttribute(name, value) { this.attributes[name] = value; },
            hasAttribute(name) { return name in this.attributes; },
            removeAttribute(name) { if (name === 'rel') this.rel = ''; else delete this.attributes[name]; },
            addEventListener: (type, fn) => { on[type] = fn; }, emit: (type) => on[type](),
            cloneNode() { return link({ rel: this.rel, href: this.href, dataset: { ...this.dataset }, attributes: { ...this.attributes } }); },
            replaceWith(next) { if (links.includes(this)) links.splice(links.indexOf(this), 1, next); } };
    };
    const win = { location: new URL(href), localStorage: local, sessionStorage: session,
        ouroTheme: { repainted: () => { repaints += 1; } } };
    vm.runInContext(source, vm.createContext({ URL, window: win, location: win.location,
        setTimeout: (fn, ms) => timers.push({ fn, ms }),
        document: { createElement: () => link(), head: { append: (node) => links.push(node) } } }));
    return { win, links, repaints: () => repaints,
        shown: () => links.filter(({ rel }) => rel === 'stylesheet').map(({ dataset, href: url }) => [dataset.look, url]),
        waited: (ms) => timers.filter((timer) => timer.ms <= ms).forEach((timer) => timer.fn()) };
}

test('the sheets of the last page are back in their order, holding the first paint; the next load has them only if written again', () => {
    const rows = [row('a'), row('b'), row('a', 'more.css')], session = recordOf(...rows);
    const page = open({ session });
    assert.deepEqual(page.shown(), rows.map(({ key, href }) => [key, href]));
    assert.ok(page.links.every((link) => link.attributes.blocking === 'render'));
    page.links[0].emit('load');
    assert.equal(page.repaints(), 1, 'a chart drawn before the sheet came hears it');
    assert.deepEqual(open({ session }).links, [], 'a page that died with a look does not meet it again');
});

test('the page waits a second at most: a sheet that is late or refused leaves only its place, one that came stays', () => {
    const page = open({ session: recordOf(row('a', 'slow.css'), row('off'), row('a')) });
    const [, off, came] = page.links;
    off.emit('error');  // 404: the skill is off now, or has another revision
    came.emit('load');
    page.waited(999);
    assert.deepEqual(page.shown(), [['module:a:look', sheet('a', 'slow.css')], ['module:a:look', sheet('a')]]);
    page.waited(1000);
    assert.deepEqual(page.links.map((link) => [link.rel, link.href, link.dataset.look, link.hasAttribute('blocking')]), [
        ['', sheet('a', 'slow.css'), 'module:a:look', true], ['', sheet('off'), 'module:off:look', true],
        ['stylesheet', sheet('a'), 'module:a:look', false]], 'a place asks for nothing, and `blocking` tells the host the two apart');
    assert.equal(page.repaints(), 1);
});

test('?hold=all spends the handoff without applying or passing on the look', () => {
    const session = recordOf(row('a'));
    assert.deepEqual(open({ session, href: `${ORIGIN}/?hold=all#chat` }).links, []);
    assert.equal(session.getItem(LOOKS_KEY), null);
    assert.deepEqual(open({ session }).links, []);
});

test('a module held after a start the page did not outlive brings no look; the others do; the ledger is only read', () => {
    const local = storage(), ledger = ledgerOf(local);
    ledger.starting('module:a:look', 'r1');
    ledger.starting('module:b:look', 'r0');
    ledger.stop('module:c:look');
    ledger.stop('card:1');
    const written = local.map.get(HOLDS_KEY);
    local.writes.length = 0;
    const page = open({ local, session: recordOf(row('a'), row('b'), row('c')) });
    page.links[0].emit('load');
    page.waited(1000);
    assert.deepEqual(page.shown(), [['module:b:look', sheet('b')]]);
    assert.deepEqual([local.map.get(HOLDS_KEY), local.writes.includes(HOLDS_KEY)], [written, false], 'another tab may be writing a Close');
});

test('the handoff leaves room for the fallback ledger probe, and the whole page keeps that store', () => {
    let full = true;  // the last page found no room in local storage and kept its ledger in the session
    const local = storage({ refuse: () => full }), session = storage({ refuse: () => session.map.has(LOOKS_KEY) });
    ledgerOf(local, session).starting('module:a:look', 'r1');
    session.setItem(LOOKS_KEY, JSON.stringify([row('a'), row('b')]));
    const page = open({ local, session });
    assert.equal(page.win.ouroHoldsStore, session);
    assert.deepEqual(page.shown(), [['module:b:look', sheet('b')]], 'the hold is obeyed where it lies');
    full = false;  // another tab made room before the app reads the ledger
    const holds = createHolds({ win: page.win });
    assert.equal(holds.reason('module:a:look', 'r1'), 'start');
    holds.stop('card:1');
    assert.deepEqual([local.map.size, ledgerOf(null, session).reason('card:1')], [0, 'owner']);
    // The same ordering applies on a recovery load, even if the early script itself could not load.
    full = true;
    session.setItem(LOOKS_KEY, JSON.stringify([row('b')]));
    const recovery = open({ local, session, href: `${ORIGIN}/?hold=all#chat` });
    assert.deepEqual(recovery.links, []);
    assert.equal(recovery.win.ouroHoldsStore, session);
    session.setItem(LOOKS_KEY, JSON.stringify([row('b')]));
    assert.equal(ledgerOf(local, session).reason('card:1'), 'owner');
    assert.deepEqual([...session.map.keys()], [HOLDS_KEY]);
});

test('only a file of that very skill\'s ui folder and revision goes on the page; a record or store nobody can read brings none', () => {
    const accented = 'nuit-caf\u00e9';
    const own = [row('a'), row('a', 'dark/ui/deep%20blue.css?v=2'), { ...row(accented), href: sheet(encodeURIComponent(accented)) }];
    const others = [sheet('a').replace(ORIGIN, 'https://example.com'), '/static/style.css', sheet('b'), sheet('a', '../plugin.css'),
        sheet('a').replace('/api', '/static/api'), sheet('a').replace('/r1/', '/r0/')];
    assert.deepEqual(open({ session: recordOf(...others.map((href) => ({ ...row('a'), href })), ...own) }).shown(),
        own.map(({ key, href }) => [key, href]));
    for (const text of ['{', '{}', 'null', '[7]', '[{"key":7}]']) {
        const session = storage();
        session.map.set(LOOKS_KEY, text);
        assert.deepEqual(open({ session }).links, [], text);
    }
    const local = storage();
    local.map.set(HOLDS_KEY, '{');
    assert.deepEqual(open({ local, session: recordOf(row('a')) }).links, []);
    assert.deepEqual(open({ local: null, session: null }).links, []);
});
