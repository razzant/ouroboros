// The looks of the last start before the first paint (early_looks.js) over a ledger the real holds.js wrote: the sheets
// go on the page in order, once per record, and never against a hold, `?hold=all` or a storage that keeps no change.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createHolds, HOLDS_KEY } from '../modules/holds.js';

const source = fs.readFileSync(new URL('../early_looks.js', import.meta.url), 'utf8');
const ORIGIN = 'http://127.0.0.1:8765';
const sheet = (skill, file = 'look.css') => `${ORIGIN}/api/extensions/${skill}/ui/r1/ui/${file}`;

function storage({ refuse = () => false } = {}) {
    const map = new Map();
    return { map, getItem: (key) => map.get(key) ?? null, removeItem: (key) => map.delete(key),
        setItem(key, value) { if (refuse()) throw new Error('QuotaExceededError'); map.set(key, String(value)); } };
}

/** A ledger as the last page left it: each `[key, hrefs]` a settled start (a sheet's `place` counts on unless the start
 *  names its own as `[key, hrefs, first]`), each `died` a start that page did not outlive. */
function ledgerOf(looks, { died = [], ...options } = {}) {
    const local = storage(options);
    const holds = createHolds({ win: { location: { href: `${ORIGIN}/` }, localStorage: local } });
    let next = 0;
    for (const [key, hrefs, first = next] of looks) {
        holds.starting(key, 'r1', () => hrefs.map((href, idx) => ({ href, place: first + idx })))();
        next += hrefs.length;
    }
    for (const key of died) holds.starting(key, 'r1');
    return local;
}

function open(localStorage, href = `${ORIGIN}/#chat`) {
    const links = [];
    let repaints = 0;
    const createElement = () => {
        const on = {};
        return { dataset: {}, attributes: {}, setAttribute(name, value) { this.attributes[name] = value; },
            addEventListener: (type, fn) => { on[type] = fn; }, emit: (type) => on[type](),
            remove() { links.splice(links.indexOf(this), 1); } };
    };
    const context = vm.createContext({ URL, JSON, Object, localStorage, location: new URL(href),
        document: { createElement, head: { append: (link) => links.push(link) } } });
    context.window = { ouroTheme: { repainted: () => { repaints += 1; } } };
    vm.runInContext(source, context);
    return { links, repaints: () => repaints, shown: () => links.map((link) => [link.dataset.look, link.href]) };
}

test('the sheets of the last starts are back, in order, holding the first paint; the next load has them only if written again', () => {
    const local = ledgerOf([['module:a:look', [sheet('a'), sheet('a', 'more.css')]], ['module:b:look', [sheet('b')]]]);
    const page = open(local);
    assert.deepEqual(page.shown(), [['module:a:look', sheet('a')], ['module:a:look', sheet('a', 'more.css')], ['module:b:look', sheet('b')]]);
    assert.ok(page.links.every((link) => link.rel === 'stylesheet' && link.attributes.blocking === 'render'));
    page.links[0].emit('load');
    assert.equal(page.repaints(), 1, 'a chart drawn before the sheet came hears it');
    page.links[2].emit('error');
    assert.equal(page.links.length, 2, 'a skill that is off now answers 404 and leaves nothing');
    assert.deepEqual(open(local).shown(), [], 'a page that died with a look does not meet it again');
});

test('two looks keep their order on the page, whichever start settled first', () => {
    const local = ledgerOf([['module:late:look', [sheet('late')], 1], ['module:first:look', [sheet('first')], 0]]);
    assert.deepEqual(open(local).shown().map(([key]) => key), ['module:first:look', 'module:late:look']);
});

test('?hold=all opens the page without any look, for that load only', () => {
    const local = ledgerOf([['module:a:look', [sheet('a')]]]);
    assert.deepEqual(open(local, `${ORIGIN}/?hold=all#chat`).shown(), []);
    assert.equal(open(local).links.length, 1);
});

test('a module held after a start the page did not outlive brings no look; the others do', () => {
    const local = ledgerOf([['module:a:look', [sheet('a')]], ['module:b:look', [sheet('b')]]], { died: ['module:a:look'] });
    assert.deepEqual(open(local).shown(), [['module:b:look', sheet('b')]]);
    assert.equal(JSON.parse(local.map.get(HOLDS_KEY)).entries['module:a:look'].reason, 'start', 'the hold itself stays');
});

test('only a file of a skill\'s own ui folder on this address goes on the page; a record that cannot be spent does not', () => {
    const local = ledgerOf([['module:a:look', ['https://example.com/api/extensions/a/ui/r1/ui/look.css', '/static/style.css', sheet('a')]]]);
    assert.deepEqual(open(local).shown(), [['module:a:look', sheet('a')]]);
    let full = false;
    const kept = ledgerOf([['module:a:look', [sheet('a')]]], { refuse: () => full });
    full = true;
    assert.deepEqual(open(kept).shown(), []);
    for (const text of ['{', '[]', '{"looks":{"module:a:look":7}}']) {
        const broken = storage();
        broken.map.set(HOLDS_KEY, text);
        assert.deepEqual(open(broken).shown(), [], text);
    }
});
