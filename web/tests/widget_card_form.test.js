// What a declarative widget shown in a message keeps (widgets.js `mountDeclarativeWidget` with `card`, widget_memory.js):
// its form belongs to one object, the skill's tab with the card's whole `input`. Another object opens clean; an updated
// description of the same one keeps what was typed, never an answer or a job of the route it replaced. The open copies of
// one card keep one record: each field as it was typed last, each part with the answer, the status and the job of its
// latest start that came to something, in whichever copy, and the inner tabs of the copy the person started something in.
// A copy that shows an older description brings only what is typed in the fields the newer one still has, a copy of
// another object nothing, nor one opened before the card showed another object and then its own again. Nor does an older
// revision of the card shown late take the record from a newer one. Without `card` (Widgets, Costs) nothing of this
// applies but the end of a job.
import assert from 'node:assert/strict';
import test from 'node:test';

import { endReplacedCardSession, forgetWidgetSessionState, mountDeclarativeWidget, mountTabInto } from '../modules/widgets.js';
import { Element, installCardDom } from './helpers/card_dom.js';

const flush = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };

// The double has no form.elements and gives a control no value of its own: as an engine, a control holds what was typed,
// else what its markup says.
const controlOf = (node) => node && {
    get value() {
        if ('typed' in node) return node.typed;
        if (node.tagName === 'TEXTAREA') return node.textContent;
        if (node.tagName !== 'SELECT') return node.getAttribute('value') ?? '';
        const options = node.querySelectorAll('option');
        return (options.find((option) => option.hasAttribute('selected')) || options[0])?.getAttribute('value') ?? '';
    },
    get checked() { return 'typed' in node ? node.typed : node.hasAttribute('checked'); },
};
Object.defineProperty(Element.prototype, 'elements', {
    configurable: true,
    get() { return { namedItem: (name) => controlOf(this.querySelector(`[name="${name}"]`)) }; },
});

let cards = 0;  // the page's memory outlives a test: no two of them share a card

// The skill's routes by `METHOD route?query`: a body, a promise of one, or a number for a refusal of that status.
function stand(t, routes = {}) {
    const dom = installCardDom();
    const calls = [];
    const open = new Set();
    const priorFetch = globalThis.fetch;
    globalThis.fetch = (url, { method = 'GET', signal } = {}) => {
        const call = `${method} ${String(url).replace(/^\/api\/extensions\/[^/]+\//, '')}`;
        calls.push(call);
        const answer = async () => {
            const body = await (typeof routes[call] === 'function' ? routes[call]() : routes[call] ?? 404);
            const status = typeof body === 'number' ? body : 200;
            return { ok: status < 300, status, headers: { get: () => 'application/json' }, json: async () => (status < 300 ? body : {}) };
        };
        return new Promise((resolve, reject) => {
            signal?.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
            answer().then(resolve, reject);
        });
    };
    t.after(() => {
        for (const copy of open) copy.close();
        globalThis.fetch = priorFetch;
        dom.restore();
    });
    // Each call of a place is one more copy of its card, in a mount of its own.
    const place = (id = `card-${++cards}`) => async (render, { input, card = {}, title = 'Watering' } = {}) => {
        const named = card && { skill: 'greenhouse', tab_id: 'beds', ...card };
        const mount = document.createElement('div');
        document.body.append(mount);
        const tab = { skill: named?.skill || 'greenhouse', tab_id: named?.tab_id || 'beds', title, key: named ? `card:${id}` : id };
        const dispose = await mountDeclarativeWidget(mount, tab, render,
            { ...(input === undefined ? {} : { input }), ...(named ? { card: named } : {}) });
        await flush();
        const forms = () => mount.querySelectorAll('[data-widget-form]');
        const control = (name, at) => forms()[at]?.querySelector(`[name="${name}"]`);
        const copy = {
            mount,
            close() { if (open.delete(copy)) dispose(); },
            value: (name, at = 0) => controlOf(control(name, at))?.value,
            checked: (name, at = 0) => controlOf(control(name, at))?.checked,
            async type(name, value, at = 0) { control(name, at).typed = value; control(name, at).dispatch('input'); await flush(); },
            async submit(at = 0) { forms()[at].dispatch('submit'); await flush(); },
            async press(selector, at = 0) { mount.querySelectorAll(selector)[at].click(); await flush(); },
            busy: (at = 0) => forms()[at].querySelector('[type="submit"]').disabled,
            feedback: () => mount.querySelectorAll('[data-widget-feedback]').map((node) => node.textContent),
            status: () => mount.querySelectorAll('[data-state]').find((node) => !node.hasAttribute('data-widget-feedback'))?.dataset.state,
        };
        open.add(copy);
        return copy;
    };
    return { calls, place };
}

const NOTE = { name: 'note', type: 'textarea' };
const BED = { name: 'bed' };
const watering = (extra = {}) => ({ type: 'form', route: 'water', method: 'POST', fields: [BED, NOTE], ...extra });
const described = (...components) => ({ kind: 'declarative', schema_version: 1, components });
const PROGRESS = { type: 'status', idle: 'Nothing asked', loading: 'Asking', success: 'Answered', error: 'Refused' };
const ANSWER = { type: 'kv', fields: [{ label: 'Plan', path: 'plan' }] };
const STATUS = (job) => `GET status?job_id=${job}`;
// The body a message draws: its revision of the card, about that bed.
const shows = (revision, bed) => ({ input: { bed }, card: { revision } });

test('another object in the same card opens clean, and so does the first one when it returns', async (t) => {
    const { place } = stand(t, { 'POST water': { plan: 'Ten litres at dawn' } });
    const render = described(PROGRESS, watering(), ANSWER);
    const open = place();
    const clean = (copy, bed) => {
        assert.deepEqual([copy.value('bed'), copy.value('note')], [bed, '']);
        assert.doesNotMatch(copy.mount.textContent, /Ten litres|Answered|Completed/);
        assert.equal(copy.status(), 'idle');
    };
    const used = async (options) => {
        const copy = await open(render, options);
        await copy.type('note', 'Mind the seedlings');
        await copy.submit();
        assert.match(copy.mount.textContent, /Answered.*Completed.*Ten litres at dawn/s);
        copy.close();
    };
    await t.test('bed 8 after bed 7, then bed 7 again', async () => {
        await used({ input: { bed: '7' } });
        const other = await open(render, { input: { bed: '8' } });
        clean(other, '8');
        other.close();
        const back = await open(render, { input: { bed: '7' } });
        clean(back, '7');
        back.close();
    });
    // The object is the whole input, the skill and the tab: a value no field shows, a number for its digits, another tab.
    for (const [why, options] of [
        ['a value no field shows', { input: { bed: '7', season: 2 } }],
        ['a number for its digits', { input: { bed: 7 } }],
        ['another tab', { input: { bed: '7' }, card: { tab_id: 'frames' } }],
        ['another skill', { input: { bed: '7' }, card: { skill: 'orchard' } }],
    ]) await t.test(why, async () => {
        await used({ input: { bed: '7' } });
        const copy = await open(render, options);
        clean(copy, '7');
        copy.close();
    });
});

test('a new title, the keys of the input in another order, and no input for an empty one are the same object', async (t) => {
    const { place } = stand(t);
    for (const [why, first, next] of [
        ['title', { input: { bed: '7' }, title: 'Watering' }, { input: { bed: '7' }, title: 'Evening watering' }],
        ['key order', { input: { bed: '7', plan: { litres: 10, hour: 5 } } }, { input: { plan: { hour: 5, litres: 10 }, bed: '7' } }],
        ['no input', {}, { input: null }],
    ]) await t.test(why, async () => {
        const open = place();
        const copy = await open(described(watering()), first);
        await copy.type('note', 'Mind the seedlings');
        copy.close();
        const again = await open(described(watering()), next);
        assert.equal(again.value('note'), 'Mind the seedlings');
        again.close();
    });
});

test('a field an update adds takes its value from the input; what was typed stays', async (t) => {
    const { place } = stand(t);
    const open = place();
    const input = { bed: '7', litres: '12' };
    const copy = await open(described(watering()), { input });
    await copy.type('bed', '9');
    await copy.type('note', 'Mind the seedlings');
    copy.close();
    const updated = await open(described(watering({ fields: [BED, NOTE, { name: 'litres', default: '1' }] })), { input });
    assert.equal(updated.value('litres'), '12', 'from the input, not the field’s default');
    assert.deepEqual([updated.value('bed'), updated.value('note')], ['9', 'Mind the seedlings']);
    updated.close();
    const retyped = await open(described(watering({ fields: [BED, { name: 'note', type: 'number' }] })), { input });
    assert.equal(retyped.value('note'), '', 'a field of another type starts anew');
});

test('a type written another way is the same field, as the form draws it', async (t) => {
    const { place } = stand(t);
    for (const [before, after] of [['TEXTAREA', 'textarea'], [undefined, 'Text'], ['date', 'text']]) await t.test(`${before} → ${after}`, async () => {
        const open = place();
        const noted = (type) => described(watering({ fields: [BED, { name: 'note', ...(type && { type }) }] }));
        const copy = await open(noted(before), { input: { bed: '7' } });
        await copy.type('note', 'Mind the seedlings');
        copy.close();
        assert.equal((await open(noted(after), { input: { bed: '7' } })).value('note'), 'Mind the seedlings');
    });
});

test('an update that asks another route or gives up jobs keeps the fields and drops the job, the answer and the status', async (t) => {
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J1' }, [STATUS('J1')]: { status: 'running', plan: 'Half done' } });
    for (const [why, next] of [
        ['another route', watering({ mode: 'job', route: 'irrigate' })],
        ['no job any more', watering()],
    ]) await t.test(why, async () => {
        const open = place();
        const copy = await open(described(PROGRESS, watering({ mode: 'job' }), ANSWER), { input: { bed: '7' } });
        await copy.type('note', 'Mind the seedlings');
        await copy.submit();
        assert.equal(copy.busy(), true);
        assert.match(copy.mount.textContent, /Half done/);
        copy.close();
        calls.length = 0;
        const updated = await open(described(PROGRESS, next, ANSWER), { input: { bed: '7' } });
        assert.deepEqual([updated.value('bed'), updated.value('note')], ['7', 'Mind the seedlings']);
        assert.equal(updated.busy(), false, 'the button is free');
        assert.deepEqual(calls, [], 'the old job is not asked for');
        assert.deepEqual([updated.status(), updated.feedback()], ['idle', []]);
        assert.doesNotMatch(updated.mount.textContent, /Half done/);
        updated.close();
    });
});

const bed = (title, ...components) => ({ type: 'group', title, components });
const notes = (copy) => copy.mount.querySelectorAll('[data-widget-form]').map((_form, at) => copy.value('note', at));

test('an update leaves a form its own text or none, never another form’s, even under equal field names', async (t) => {
    const { place } = stand(t);
    const input = { bed: '7' };
    const intro = { type: 'callout', text: 'Before you water' };
    const water = watering();
    const feed = watering({ route: 'feed' });
    const prune = watering({ route: 'prune' });
    const [dawn, dusk] = ['Dawn', 'Dusk'].map((title) => watering({ title }));
    const rows = watering({ title: 'Rows', fields: [BED, NOTE, { name: 'row' }] });
    const [at7, at8, at9] = ['7', '8', '9'].map((value) => (words, help) => watering({
        title: words, submit_label: words, fields: [{ ...BED, default: value, label: words, help }, NOTE] }));
    const [draft, post] = ['draft', 'post'].map((route) => watering({ route }));
    for (const [why, before, after, expected] of [
        ['a heading before the only form', [water], [intro, watering({ title: 'Water' })], ['one']],
        ['a heading before two', [water, feed], [intro, water, feed], ['one', 'two']],
        ['a heading before two, both reworded', [water, feed], [intro, { ...water, title: 'Water' }, { ...feed, title: 'Feed' }], ['', '']],
        ['the first of two of one route reworded', [dawn, dusk], [{ ...dawn, title: 'Early' }, dusk], ['one', 'two']],
        ['the second of two of one route reworded', [dawn, dusk], [dawn, { ...dusk, title: 'Late' }], ['one', 'two']],
        ['the first of two reworded', [water, feed], [{ ...water, title: 'Water' }, feed], ['one', 'two']],
        ['two of their own routes reworded where they stand', [water, feed], [{ ...water, title: 'Water' }, { ...feed, title: 'Feed' }], ['one', 'two']],
        ['two of one route told apart by their fields, reworded where they stand', [dawn, rows],
            [{ ...dawn, title: 'Early' }, { ...rows, title: 'By the row' }], ['one', 'two']],
        ['two of one route told apart by a default, all their words new', [at7('Dawn'), at8('Dusk')], [at7('Early', 'By six'), at8('Late', 'By ten')], ['one', 'two']],
        ['those two in another order, all their words new', [at7('Dawn'), at8('Dusk')], [at8('Late'), at7('Early')], ['', '']],
        ['those two and a new one first, all their words new', [at7('Dawn'), at8('Dusk')], [at9('Night'), at7('Early'), at8('Late')], ['', '', '']],
        ['two of one route reworded: they may have changed places', [dawn, dusk], [{ ...dusk, title: 'Late' }, { ...dawn, title: 'Early' }], ['', '']],
        ['two of one route in another order, one reworded', [dawn, dusk], [{ ...dusk, title: 'Late' }, dawn], ['', 'one']],
        ['a field added to the first of two', [water, feed], [{ ...rows, title: undefined }, feed], ['one', 'two']],
        ['another form where the first one stood', [water, feed], [prune, feed], ['', 'two']],
        ['a new form first', [water, feed], [prune, water, feed], ['', 'one', 'two']],
        ['a new form first, the old one reworded', [water], [prune, { ...water, title: 'Water' }], ['', '']],
        ['the two in another order', [water, feed], [feed, water], ['two', 'one']],
        ['a form gone', [water, feed], [feed], ['two']],
        ['two of one route in another order', [dawn, dusk], [dusk, dawn], ['two', 'one']],
        ['two of one route in another order, in groups with new titles', [bed('North', dawn), bed('South', dusk)],
            [bed('South side', dusk), bed('North side', dawn)], ['two', 'one']],
        ['two that could each be the old one', [water], [dawn, dusk], ['', '']],
        ['two of new routes in another order', [water, feed], [{ ...feed, route: 'feed-2' }, { ...water, route: 'water-2' }], ['', '']],
        ['two declared alike', [water, water], [intro, water, water], ['', '']],
        ['one of two declared alike gone', [water, water], [intro, water], ['']],
        ['the only form of another route', [draft], [intro, post], ['one']],
        ['the only form without a name, of another route', [{ ...feed, id: 'f' }, draft], [post, { ...feed, id: 'f' }], ['two', 'one']],
        ['named forms, moved into a group', [{ ...water, id: 'w' }, { ...feed, id: 'f' }],
            [{ type: 'group', components: [{ ...feed, id: 'f', title: 'Feed' }, { ...water, id: 'w', title: 'Water' }] }], ['two', 'one']],
        ['named forms of one route, reworded in another order', [{ ...dawn, id: 'a' }, { ...dusk, id: 'b' }],
            [{ ...dusk, id: 'b', title: 'Late' }, { ...dawn, id: 'a', title: 'Early' }], ['two', 'one']],
        ['a form that gets a name', [water], [{ ...water, id: 'w' }], ['']],
        ['a named form gone for one without a name', [{ ...draft, id: 'private' }], [post], ['']],
        ['a named form gone, the other one stays', [{ ...draft, id: 'private' }, post], [post], ['two']],
        ['a form of another name', [{ ...water, id: 'w' }], [{ ...prune, id: 'p' }], ['']],
    ]) await t.test(why, async () => {
        const open = place();
        const copy = await open(described(...before), { input });
        await copy.type('note', 'one', 0);
        if (before.length > 1) await copy.type('note', 'two', 1);
        copy.close();
        const updated = await open(described(...after), { input });
        assert.deepEqual(notes(updated), expected);
        assert.equal(updated.value('bed'), '7');
        updated.close();
    });
});

test('forms declared alike keep their own text where the parts around them or their places still tell them apart', async (t) => {
    const { place } = stand(t);
    const water = watering();
    const callout = (text) => ({ type: 'callout', text });
    const [dry, wet, dawn, dusk] = ['Dry', 'Wet', 'Dawn', 'Dusk'].map(callout);
    const [north, south, east] = ['north', 'south', 'east'].map((id) => (...components) => ({ type: 'group', id, components }));
    for (const [why, before, after, expected] of [
        ['a callout reworded beside named groups', [dry, north(water), south(water)], [wet, north(water), south(water)], ['one', 'two']],
        ['a callout put before named groups', [north(water), south(water)], [dry, north(water), south(water)], ['one', 'two']],
        ['named groups in another order', [north(water), south(water)], [south(water), north(water)], ['two', 'one']],
        ['the first named group gone', [north(water), south(water)], [south(water)], ['two']],
        ['another named group where one stood', [north(water), south(water)], [north(water), east(water)], ['one', '']],
        ['both reworded where they stand, each in its named group', [north(water), south(water)],
            [dry, north({ ...water, title: 'Early' }), south({ ...water, title: 'Late' })], ['one', 'two']],
        ['named groups dissolved', [north(water), south(water)], [water, water], ['', '']],
        ['two in one named group that moved', [north(water, water), dry], [dry, north(water, water)], ['one', 'two']],
        ['callouts reworded beside titled groups', [dry, bed('North', water), dawn, bed('South', water)],
            [wet, bed('North', water), dusk, bed('South', water)], ['one', 'two']],
        ['titled groups in another order', [bed('North', water), bed('South', water)], [bed('South', water), bed('North', water)], ['two', 'one']],
        ['one titled group renamed', [bed('North', water), bed('South', water)], [bed('North side', water), bed('South', water)], ['one', 'two']],
        ['both titled groups renamed: they may have changed places', [bed('North', water), bed('South', water)],
            [bed('South side', water), bed('North side', water)], ['', '']],
        ['a callout reworded before two', [dry, water, water], [wet, water, water], ['one', 'two']],
        ['a callout reworded between two', [water, dry, water], [water, wet, water], ['one', 'two']],
        ['a part added after two', [water, water, dawn], [water, water, dry, dawn], ['one', 'two']],
        ['headings of two that changed places', [dawn, water, dusk, water], [dusk, water, dawn, water], ['', '']],
        ['the lines under two that changed places', [water, dawn, water, dusk], [water, dusk, water, dawn], ['', '']],
        ['groups without a name whose content changed places', [bed('', dawn), water, bed('', dusk), water],
            [bed('', dusk), water, bed('', dawn), water], ['', '']],
        ['named groups that head two and changed places', [north(dawn), water, south(dusk), water],
            [south(dusk), water, north(dawn), water], ['', '']],
        ['a heading of one named group given to a callout of another', [north(dawn, water, dusk, water), south(dry)],
            [north(dawn, water, dusk, water), south(dawn)], ['one', 'two']],
        ['a heading of one named group moved to another', [north(dawn, water, dusk, water), south(dry)],
            [north(wet, water, dusk, water), south(dawn)], ['', '']],
        ['a form and its heading moved to another named group', [north(dawn, water, dusk, water), south(dry)],
            [north(wet, water, dusk, water), south(dawn, water)], ['', '', '']],
        ['headings that changed places inside a named group', [north(dawn, water, dusk, water), south(dry)],
            [north(dusk, water, dawn, water), south(dry)], ['', '']],
        ['one of two gone, the place of the first still taken', [water, water], [water], ['']],
        ['a third one added', [water, water], [water, water, water], ['', '', '']],
    ]) await t.test(why, async () => {
        const open = place();
        const copy = await open(described(...before));
        await copy.type('note', 'one', 0);
        await copy.type('note', 'two', 1);
        copy.close();
        assert.deepEqual(notes(await open(described(...after))), expected);
    });
});

test('alike forms in the tabs of one part go by the names of the tabs', async (t) => {
    const { place } = stand(t);
    const beds = (...labels) => ({ type: 'tabs', tabs: labels.map((label) => ({ label, components: [watering()] })) });
    const open = place();
    const copy = await open(described({ type: 'callout', text: 'Dry' }, beds('North', 'South')));
    await copy.type('note', 'one');
    await copy.press('[data-widget-tab-key]', 1);
    await copy.type('note', 'two');
    copy.close();
    const updated = await open(described({ type: 'callout', text: 'Wet' }, beds('South', 'North')));
    assert.equal(updated.value('note'), 'two');
    await updated.press('[data-widget-tab-key]', 1);
    assert.equal(updated.value('note'), 'one');
});

test('an update reads each declaration a set number of times, however many forms there are', async (t) => {
    const { place } = stand(t);
    const reads = async (count) => {
        let read = 0;
        const rows = (word) => Array.from({ length: count }, (_none, at) => ({ ...watering({ title: `${word} ${at}` }), get columns() { read += 1; return 1; } }));
        const open = place();
        await open(described(...rows('Bed')));
        read = 0;
        await open(described(...rows('Row')));
        return read;
    };
    assert.equal(await reads(40), 4 * await reads(10));
});

test('a copy of the replaced object that closes late leaves the newer record alone', async (t) => {
    const { place } = stand(t);
    const open = place();
    const main = await open(described(watering()), { input: { bed: '7' } });
    await main.type('note', 'For bed 7');
    const project = await open(described(watering()), { input: { bed: '8' } });
    await project.type('note', 'For bed 8');
    project.close();
    main.close();
    const again = await open(described(watering()), { input: { bed: '8' } });
    assert.deepEqual([again.value('bed'), again.value('note')], ['8', 'For bed 8']);
    // Nor does it have to be typed in: the newer object replaced the record as it was shown.
    const newer = await open(described(watering()), { input: { bed: '9' } });
    again.close();
    newer.close();
    assert.equal((await open(described(watering()), { input: { bed: '8' } })).value('note'), '');
});

test('typing in a copy of the replaced object or description does not take the record from the newer one', async (t) => {
    const { place } = stand(t);
    const bed = (value) => ({ input: { bed: value } });
    const reworded = described(watering({ title: 'Evening watering' }));
    for (const [why, [olderRender, older], [newerRender, newer]] of [
        ['another object', [described(watering()), bed('7')], [described(watering()), bed('8')]],
        ['another description', [described(watering()), bed('7')], [reworded, bed('7')]],
    ]) for (const order of ['older last', 'newer last']) await t.test(`${why}, ${order}`, async () => {
        const open = place();
        const main = await open(olderRender, older);
        const project = await open(newerRender, newer);
        await project.type('note', 'For the newer one');
        await main.type('note', 'For the older one');
        await main.submit();
        const beside = await open(newerRender, newer);
        assert.equal(beside.value('note'), 'For the newer one');
        beside.close();
        for (const copy of order === 'older last' ? [project, main] : [main, project]) copy.close();
        const again = await open(newerRender, newer);
        assert.deepEqual([again.value('bed'), again.value('note'), again.feedback()], [newer.input.bed, 'For the newer one', []]);
        again.close();
    });
});

test('what is typed in a copy of the declaration an update replaced is kept in the fields the update left', async (t) => {
    const { place } = stand(t);
    const input = { bed: '7' };
    const plan = (extra = {}) => described(watering({ id: 'plan', ...extra }));
    const retitled = plan({ title: 'Evening watering' });
    // [what is typed, in turn: the copy (the older one opened first, the newer one after the update), the field, the value]
    for (const [why, edits, expected] of [
        ['a note in the older copy', [['older', 'note', 'Mind the seedlings']], { note: 'Mind the seedlings' }],
        ['the first value of the input cleared there', [['older', 'bed', '']], { bed: '' }],
        ['another field in each copy', [['older', 'bed', '9'], ['newer', 'note', 'Mind the seedlings']], { bed: '9', note: 'Mind the seedlings' }],
        ['one field in both, the newer copy last', [['older', 'note', 'first'], ['newer', 'note', 'second']], { note: 'second' }],
        ['one field in both, the older copy last', [['newer', 'note', 'first'], ['older', 'note', 'second'], ['older', 'bed', '9']], { bed: '9', note: 'first' }],
        ['one field by turns', [['older', 'note', 'first'], ['newer', 'note', 'second'], ['older', 'note', 'third']], { note: 'second' }],
    ]) for (const order of [['older', 'newer'], ['newer', 'older']]) await t.test(`${why}; the ${order[1]} copy closed last`, async () => {
        const open = place();
        const copies = { older: await open(plan(), { input }), newer: await open(retitled, { input }) };
        for (const [copy, name, value] of edits) await copies[copy].type(name, value);
        const shown = (copy) => ({ bed: copy.value('bed'), note: copy.value('note') });
        const beside = await open(retitled, { input });
        assert.deepEqual(shown(beside), { ...input, note: '', ...expected }, 'at once, not when the copy closes');
        order.forEach((name) => copies[name].close());
        beside.close();
        assert.deepEqual(shown(await open(retitled, { input })), { ...input, note: '', ...expected });
    });
    await t.test('the older declaration drawn after the newer one goes on from the text it shows', async () => {
        const open = place();
        const newer = await open(retitled, shows(2, '7'));
        await newer.type('note', 'Mind');
        const late = await open(plan(), shows(1, '7'));
        assert.equal(late.value('note'), 'Mind');
        await late.type('note', 'Mind the seedlings');
        assert.equal((await open(retitled, shows(2, '7'))).value('note'), 'Mind the seedlings');
        await newer.type('note', 'Mind the hose');
        await late.type('note', 'Mind the seedlings again');
        assert.equal((await open(retitled, shows(2, '7'))).value('note'), 'Mind the hose');
    });
    await t.test('over two updates', async () => {
        const open = place();
        const first = await open(described(watering()), { input });
        const second = await open(described({ type: 'callout', text: 'Dry' }, watering()), { input });
        await open(described({ type: 'callout', text: 'Wet' }, watering({ title: 'Evening watering' })), { input });
        await first.type('note', 'Mind the seedlings');
        await second.type('bed', '9');
        const last = await open(described({ type: 'callout', text: 'Wet' }, watering({ title: 'Evening watering' })), { input });
        assert.deepEqual([last.value('bed'), last.value('note')], ['9', 'Mind the seedlings']);
    });
});

test('typing in an older copy reaches no other object, no other form and no field of another type', async (t) => {
    const { place } = stand(t);
    const noted = (type, extra) => described(watering({ id: 'plan', fields: [BED, { name: 'note', type }], ...extra }));
    for (const [why, before, after] of [
        ['a field of another type', noted('text'), noted('number')],
        ['a password that was a text', noted('text'), noted('password')],
        ['a text that was a password', noted('password'), noted('text')],
        ['a form of another name', noted('text'), noted('text', { id: 'other' })],
        ['a form that lost its name', noted('text'), noted('text', { id: undefined })],
    ]) await t.test(why, async () => {
        const open = place();
        const older = await open(before);
        const newer = await open(after);
        await older.type('note', 'open sesame');
        for (const copy of [newer, older]) copy.close();
        const again = await open(after);
        assert.equal(again.value('note'), '');
        assert.doesNotMatch(again.mount.innerHTML, /sesame/);
    });
    // The card showed something else in between: its older copy, still open, is of a record that ended.
    for (const [why, between] of [
        ['another object', async (open) => (await open(noted('text'), shows(2, '8'))).close()],
        ['a card without a widget', async (_open, id) => endReplacedCardSession({ key: `card:${id}` }, null, 2)],
    ]) await t.test(`the same object after ${why}`, async () => {
        const id = `ended-${why}`;
        const open = place(id);
        const older = await open(noted('text'), shows(1, '7'));
        await between(open, id);
        const newer = await open(noted('text', { title: 'Evening watering' }), shows(3, '7'));
        await older.type('note', 'open sesame');
        for (const copy of [newer, older]) copy.close();
        assert.equal((await open(noted('text', { title: 'Evening watering' }), shows(3, '7'))).value('note'), '');
    });
});

test('a copy of the object the card shows again saves what is typed in it', async (t) => {
    const { place } = stand(t);
    const open = place();
    const render = described(watering());
    const project = await open(render, { input: { bed: '8' } });
    // Main draws an older body of the card first, then the current one: the project's copy shows the same as Main again.
    (await open(render, { input: { bed: '7' } })).close();
    const main = await open(render, { input: { bed: '8' } });
    await project.type('note', 'Mind the seedlings');
    main.close();
    project.close();
    assert.equal((await open(render, { input: { bed: '8' } })).value('note'), 'Mind the seedlings');
});

test('a copy opened before the card was replaced brings neither text nor a job when the same object returns', async (t) => {
    let start;
    const { calls, place } = stand(t, { 'POST water': () => { start = deferred(); return start.promise; }, [STATUS('J1')]: { status: 'running' } });
    const job = (extra) => described(watering({ mode: 'job', ...extra }));
    const bodies = { old: [job(), shows(1, '7')], updated: [job({ title: 'Evening watering' }), shows(2, '7')], other: [job(), shows(3, '8')] };
    for (const [why, ...shown] of [
        ['a card without a widget between', 'old', 'none'],
        ['another object between', 'old', 'other'],
        ['an update and another object between', 'old', 'updated', 'other'],
        ['the old copy drawn late, beside another object', 'other', 'old'],
    ]) for (const order of [['old', 'current'], ['current', 'old']]) await t.test(`${why}; the ${order[1]} copy closed last`, async () => {
        const id = `replaced-${why}-${order[0]}`;
        const open = place(id);
        const copies = {};
        for (const name of shown) {
            if (name === 'none') endReplacedCardSession({ key: `card:${id}` }, null, 3);
            else copies[name] = await open(...bodies[name]);
            if (name === 'old') await copies.old.submit();
        }
        copies.current = await open(job(), shows(4, '7'));
        await copies.current.type('note', 'current');
        await copies.old.type('note', 'retired');
        start.resolve({ job_id: 'J1' });
        await flush();
        assert.deepEqual([copies.old.value('note'), copies.old.busy()], ['retired', true], 'the old copy goes on by itself');
        order.forEach((name) => copies[name].close());
        calls.length = 0;
        const again = await open(job(), shows(4, '7'));
        assert.deepEqual([again.value('note'), again.busy(), again.feedback(), calls], ['current', false, [], []]);
    });
});

test('an older revision of the card shown late, of another object or description, leaves the newer record alone', async (t) => {
    const { place } = stand(t);
    const render = described(watering());
    for (const [why, older, newer] of [
        ['another object', [render, shows(1, '7')], [render, shows(2, '8')]],
        ['another description', [described(watering({ fields: [BED] })), shows(1, '7')], [render, shows(2, '7')]],
    ]) for (const closes of ['before the late one opens', 'before the late one closes', 'last']) {
        await t.test(`${why}; the newer copy closes ${closes}`, async () => {
            const open = place();
            const project = await open(...newer);
            await project.type('note', 'Mind the seedlings');
            if (closes === 'before the late one opens') project.close();
            const late = await open(...older);
            assert.equal(late.value('bed'), '7');
            if (closes === 'before the late one closes') project.close();
            late.close();
            project.close();
            const again = await open(...newer);
            assert.deepEqual([again.value('bed'), again.value('note')], [newer[1].input.bed, 'Mind the seedlings']);
            again.close();
        });
    }
});

test('a room that drew the older revision late shows the note as soon as it draws the newer one', async (t) => {
    const { place } = stand(t);
    const render = described(watering());
    for (const [last, order] of [['Main closed last', ['project', 'main']], ['the project closed last', ['main', 'project']]]) await t.test(last, async () => {
        const open = place();
        const project = await open(render, shows(2, '8'));
        await project.type('note', 'Mind the seedlings');
        (await open(render, shows(1, '7'))).close();
        const main = await open(render, shows(2, '8'));
        assert.deepEqual([main.value('bed'), main.value('note')], ['8', 'Mind the seedlings']);
        const copies = { main, project };
        order.forEach((name) => copies[name].close());
        assert.equal((await open(render, shows(2, '8'))).value('note'), 'Mind the seedlings');
    });
});

test('what is typed and sent in the older revision shown late stays in that copy', async (t) => {
    const { place } = stand(t, { 'POST water': { plan: 'Ten litres at dawn' } });
    const render = described(PROGRESS, watering(), ANSWER);
    const open = place();
    const project = await open(render, shows(2, '8'));
    await project.type('note', 'For bed 8');
    const late = await open(render, shows(1, '7'));
    assert.deepEqual([late.value('bed'), late.value('note')], ['7', '']);
    await late.type('note', 'For bed 7');
    await late.submit();
    assert.equal(late.value('note'), 'For bed 7');
    assert.match(late.mount.textContent, /Answered.*Completed.*Ten litres at dawn/s);
    for (const close of [() => {}, () => late.close(), () => project.close()]) {
        close();
        const again = await open(render, shows(2, '8'));
        assert.deepEqual([again.value('bed'), again.value('note'), again.status(), again.feedback()], ['8', 'For bed 8', 'idle', []]);
        again.close();
    }
});

test('the first object opens clean when the card returns to it, and the revision between does not take it away', async (t) => {
    const { place } = stand(t);
    const render = described(watering());
    for (const last of ['the late copy', 'the newest copy']) await t.test(`${last} closed last`, async () => {
        const open = place();
        for (const [revision, bed] of [[1, '7'], [2, '8']]) {
            const copy = await open(render, shows(revision, bed));
            await copy.type('note', `Revision ${revision}`);
            copy.close();
        }
        const newest = await open(render, shows(3, '7'));
        assert.deepEqual([newest.value('bed'), newest.value('note')], ['7', '']);
        await newest.type('note', 'Mind the seedlings');
        const late = await open(render, shows(2, '8'));
        assert.deepEqual([late.value('bed'), late.value('note')], ['8', '']);
        for (const copy of last === 'the late copy' ? [newest, late] : [late, newest]) copy.close();
        assert.equal((await open(render, shows(3, '7'))).value('note'), 'Mind the seedlings');
    });
});

test('the newest revision shown counts whichever copy of its object writes the record after', async (t) => {
    const { place } = stand(t);
    const render = described(watering());
    // A new title alone is a new revision of the same object: `first` keeps the record it wrote.
    for (const [why, then] of [
        ['nobody writes', () => {}],
        ['the first copy is typed in', ({ first }) => first.type('bed', '9')],
        ['the retitled copy closes', ({ retitled }) => retitled.close()],
        ['the two are typed in by turns', async ({ first, retitled }) => { await retitled.type('bed', '8'); await first.type('bed', '9'); }],
        ['both close and the first title is shown again', async ({ first, retitled, open }) => {
            first.close();
            retitled.close();
            (await open(render, shows(1, '7'))).close();
        }],
    ]) await t.test(why, async () => {
        const open = place();
        const first = await open(render, shows(1, '7'));
        await first.type('note', 'Mind the seedlings');
        const retitled = await open(render, { ...shows(3, '7'), title: 'Evening watering' });
        await then({ first, retitled, open });
        (await open(render, shows(2, '8'))).close();
        first.close();
        retitled.close();
        assert.equal((await open(render, shows(3, '7'))).value('note'), 'Mind the seedlings');
    });
});

test('at an equal or a greater revision, or without a number for it, the object shown last has the record', async (t) => {
    const { place } = stand(t);
    const render = described(watering());
    for (const [why, before, after] of [
        ['none', undefined, undefined], ['null', null, null], ['not a number', NaN, NaN], ['words', '2', '1'],
        ['the same one', 2, 2], ['a greater one', 1, 2],
    ]) await t.test(why, async () => {
        const open = place();
        const project = await open(render, shows(before, '8'));
        await project.type('note', 'For bed 8');
        const main = await open(render, shows(after, '7'));
        await main.type('note', 'For bed 7');
        main.close();
        project.close();
        const again = await open(render, shows(after, '7'));
        assert.equal(again.value('note'), 'For bed 7');
        again.close();
        assert.equal((await open(render, shows(after, '8'))).value('note'), '');
    });
});

test('a message and the board of a skill named `card` keep their forms apart', async (t) => {
    const { place } = stand(t);
    const render = described(watering());
    const message = await place('evening')(render, { input: { bed: '7' } });
    await message.type('note', 'In the message');
    message.close();
    const board = await place('card:evening')(render, { card: null });
    assert.deepEqual([board.value('bed'), board.value('note')], ['', '']);
    await board.type('note', 'On the board');
    board.close();
    assert.equal((await place('evening')(render, { input: { bed: '7' } })).value('note'), 'In the message');
});

const TABS = { type: 'tabs', tabs: [{ label: 'Plan', components: [] }, { label: 'Log', components: [] }] };
const chosen = (copy) => copy.mount.querySelectorAll('[data-widget-tab-key]').findIndex((tab) => tab.getAttribute('aria-selected') === 'true');

test('a copy opened after the others closed keeps the record in its turn, an inner tab too', async (t) => {
    const { place } = stand(t);
    const open = place();
    const render = described(watering(), TABS);
    const first = await open(render, { input: { bed: '7' } });
    await first.type('note', 'Mind the seedlings');
    first.close();
    const second = await open(render, { input: { bed: '7' } });
    assert.equal(chosen(second), 0);
    await second.press('[data-widget-tab-key]', 1);
    second.close();
    const again = await open(render, { input: { bed: '7' } });
    assert.deepEqual([again.value('note'), chosen(again)], ['Mind the seedlings', 1]);
    await again.press('[data-widget-tab-key]', 0);
    again.close();
    assert.equal(chosen(await open(render, { input: { bed: '7' } })), 0);
});

test('an old copy that only turns to another tab keeps neither the note nor the job of the copy used last from being kept', async (t) => {
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J8' }, [STATUS('J8')]: { status: 'running' } });
    const open = place();
    const render = described(watering({ mode: 'job' }), TABS);
    const main = await open(render, { input: { bed: '7' } });
    const project = await open(render, { input: { bed: '7' } });
    await project.type('note', 'Mind the seedlings');
    await project.submit();
    await main.press('[data-widget-tab-key]', 1);
    project.close();
    main.close();
    calls.length = 0;
    const again = await open(render, { input: { bed: '7' } });
    assert.equal(again.value('note'), 'Mind the seedlings');
    assert.equal(again.busy(), true);
    assert.deepEqual(calls, [STATUS('J8')], 'the job is taken up again');
});

// Two copies wait for one job: Main asked for it, the project took it up. `asks` holds their GETs in the order sent.
const WAITS = described(PROGRESS, watering({ mode: 'job', interval_ms: 1000 }), ANSWER, TABS);
async function twoWaiting(t, render = WAITS, routes = {}) {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const asks = [];
    const { calls, place } = stand(t, {
        'POST water': { job_id: 'J9' }, [STATUS('J9')]: () => { asks.push(deferred()); return asks.at(-1).promise; },
        ...routes,
    });
    const open = place();
    const main = await open(render, { input: { bed: '7' } });
    await main.type('note', 'Mind the seedlings');
    await main.submit();
    const project = await open(render, { input: { bed: '7' } });
    assert.equal(asks.length, 2);
    return {
        main, project, calls, open,
        async answer(at, body) { asks[at].resolve(body); await flush(); },
        async tick() { t.mock.timers.tick(1000); await flush(); },
        async reopened(answered) {
            calls.length = 0;
            const again = await open(render, { input: { bed: '7' } });
            assert.match(again.mount.textContent, answered);
            assert.equal(again.busy(), false, 'the button is free');
            assert.equal(again.value('note'), 'Mind the seedlings');
            assert.deepEqual(calls, [], 'the server is not asked again');
        },
    };
}
const VERDICTS = [
    ['success', { status: 'done', result: { plan: 'Ten litres at dawn' } }, /Answered.*Completed.*Ten litres at dawn/s],
    ['failure', { status: 'failed', error: 'The pump is dry' }, /Refused.*The pump is dry/s],
    ['failure without words', { status: 'failed' }, /Refused.*job failed/s],
];
const CLOSED = [['Main closed last', ['project', 'main']], ['the project closed last', ['main', 'project']]];

test('the answer to a job is kept whichever copy got it and whichever closed last', async (t) => {
    // [what happens to the two after the project got the answer to its GET, or before it (`first`)]
    const cases = [
        ['nothing else', {}],
        ['Main hears `running` late', { then: (two) => two.answer(0, { status: 'running', plan: 'Half done' }) }],
        ['Main cannot read it', { then: (two) => two.answer(0, 503) }],
        ['Main hears of no such job', { then: (two) => two.answer(0, 404) }],
        ['Main hears something else', { then: (two) => two.answer(0, []) }],
        ['Main had heard of no such job', { first: (two) => two.answer(0, 404) }],
        ['Main is typed in', { then: (two) => two.main.type('bed', '9') }],
        ['Main is turned to another tab', { then: (two) => two.main.press('[data-widget-tab-key]', 1) }],
    ];
    for (const [verdict, body, answered] of VERDICTS) for (const [why, { first, then }] of cases) for (const [last, order] of CLOSED) {
        await t.test(`${verdict}; ${why}; ${last}`, async (t) => {
            const two = await twoWaiting(t);
            await first?.(two);
            await two.answer(1, body);
            assert.match(two.project.mount.textContent, answered);
            await then?.(two);
            assert.match(two.project.mount.textContent, answered);
            order.forEach((name) => two[name].close());
            await two.reopened(answered);
        });
    }
    for (const [verdict, body, answered] of VERDICTS) {
        await t.test(`${verdict}; Main closed before the answer came`, async (t) => {
            const two = await twoWaiting(t);
            two.main.close();
            await two.answer(1, body);
            two.project.close();
            await two.reopened(answered);
        });
        await t.test(`${verdict}; the project was typed in, Main got the answer and closed`, async (t) => {
            const two = await twoWaiting(t);
            await two.project.type('note', 'Mind the seedlings');
            await two.answer(0, body);
            two.main.close();
            two.project.close();
            await two.reopened(answered);
        });
    }
});

test('a copy that waits shows the answer another one got at its next turn, without asking', async (t) => {
    for (const [verdict, body, answered] of VERDICTS) await t.test(verdict, async (t) => {
        const two = await twoWaiting(t);
        await two.answer(0, { status: 'running' });
        await two.answer(1, body);
        two.calls.length = 0;
        await two.tick();
        assert.match(two.main.mount.textContent, answered);
        assert.equal(two.main.busy(), false);
        await two.tick();
        assert.deepEqual(two.calls, []);
    });
});

test('what ends the waiting of one copy without an answer leaves the other one waiting', async (t) => {
    const render = described(PROGRESS, watering({ mode: 'job', interval_ms: 1000, max_ticks: 1 }), ANSWER);
    const [, body, answered] = VERDICTS[0];
    for (const [last, order] of CLOSED) await t.test(`its time ran out, then the project got the answer; ${last}`, async (t) => {
        const two = await twoWaiting(t, render);
        await two.answer(0, { status: 'running' });
        assert.match(two.main.mount.textContent, /job timed out waiting for result/);
        assert.equal(two.project.busy(), true);
        await two.answer(1, body);
        assert.match(two.project.mount.textContent, answered);
        order.forEach((name) => two[name].close());
        await two.reopened(answered);
    });
    await t.test('it heard of no such job, and nobody got an answer', async (t) => {
        const two = await twoWaiting(t);
        await two.answer(0, 404);
        assert.deepEqual([two.main.busy(), two.main.feedback()], [false, ['HTTP 404']]);
        assert.deepEqual([two.project.busy(), two.project.feedback()], [true, ['Job started.']]);
        two.project.close();
        two.main.close();
        await two.reopened(/Refused.*HTTP 404/s);
    });
});

test('each way a job ends is shown once, frees the button and asks no more, with a card or without', async (t) => {
    const body = {};
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J9' }, [STATUS('J9')]: () => Promise.resolve(body.now) });
    for (const card of [{}, null]) for (const [why, answer, status, feedback, shown] of [
        ['a result', { status: 'done', result: { plan: 'Ten litres' } }, 'success', 'Completed.', /Ten litres/],
        ['an answer without a result of its own', { state: 'Completed', plan: 'Ten litres' }, 'success', 'Completed.', /Ten litres/],
        ['a failure', { status: 'failed', error: 'The pump is dry' }, 'error', 'The pump is dry', /Refused/],
        ['a failure without words', { status: 'cancelled' }, 'error', 'job failed', /Refused/],
        ['a refusal', 404, 'error', 'HTTP 404', /Refused/],
        ['no object', [], 'error', 'invalid job status response', /Refused/],
        ['no status', { plan: 'Ten litres' }, 'error', 'invalid job status response', /Refused/],
    ]) await t.test(`${why}, ${card ? 'a card' : 'no card'}`, async () => {
        body.now = answer;
        calls.length = 0;
        const open = place();
        const render = described(PROGRESS, watering({ mode: 'job' }), ANSWER);
        const ended = (copy) => {
            assert.deepEqual([copy.status(), copy.busy(), copy.feedback()], [status, false, [feedback]]);
            assert.match(copy.mount.textContent, shown);
            assert.equal(calls.filter((call) => call === STATUS('J9')).length, 1);
        };
        const copy = await open(render, { card });
        await copy.submit();
        ended(copy);
        copy.close();
        const again = await open(render, { card });
        ended(again);
        again.close();
    });
});

test('a new run is not ended by the answer to the one given up before it', async (t) => {
    const runs = [{ job_id: 'J1' }];
    const reads = [];
    const { place } = stand(t, {
        'POST water': () => runs.shift(),
        [STATUS('J1')]: () => { reads.push(deferred()); return reads.at(-1).promise; },
        [STATUS('J2')]: { status: 'done', result: { plan: 'Twelve litres at dusk' } },
    });
    const open = place();
    const render = described(PROGRESS, watering({ mode: 'job' }), ANSWER, TABS);
    const main = await open(render, { input: { bed: '7' } });
    await main.submit();
    const project = await open(render, { input: { bed: '7' } });
    reads[0].resolve(404);
    await flush();
    assert.equal(main.busy(), false, 'Main gave the first run up');
    const second = deferred();
    runs.push(second.promise);
    await main.submit();
    reads[1].resolve({ status: 'done', result: { plan: 'Ten litres at dawn' } });
    await flush();
    assert.match(project.mount.textContent, /Ten litres at dawn/);
    await main.press('[data-widget-tab-key]', 1);
    assert.deepEqual([main.status(), main.busy(), main.feedback()], ['loading', true, ['Working…']]);
    second.resolve({ job_id: 'J2' });
    await flush();
    assert.match(main.mount.textContent, /Twelve litres at dusk/);
    main.close();
    project.close();
    assert.match((await open(render, { input: { bed: '7' } })).mount.textContent, /Twelve litres at dusk/);
});

test('the asking about an answered run stops, though the next run of the form goes on', async (t) => {
    // [what of the first run is still ahead in Main when the second one starts, before that, after that]
    for (const [why, before, after] of [
        ['the answer to its GET', () => {}, (reads) => reads[0].resolve({ status: 'running' })],
        ['its next turn', (reads) => reads[0].resolve({ status: 'running' }), () => {}],
    ]) await t.test(why, async (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const runs = [{ job_id: 'J1' }, { job_id: 'J2' }];
        const reads = [];
        const { calls, place } = stand(t, {
            'POST water': () => runs.shift(),
            [STATUS('J1')]: () => { reads.push(deferred()); return reads.at(-1).promise; },
            [STATUS('J2')]: { status: 'running' },
        });
        const open = place();
        const main = await open(WAITS, { input: { bed: '7' } });
        await main.submit();
        await open(WAITS, { input: { bed: '7' } });
        before(reads);
        await flush();
        reads[1].resolve({ status: 'done', result: { plan: 'Ten litres at dawn' } });
        await flush();
        await main.press('[data-widget-tab-key]', 1);
        assert.equal(main.busy(), false, 'Main shows the answer the project got');
        await main.submit();
        after(reads);
        const tick = async () => { t.mock.timers.tick(1000); await flush(); };
        await tick();
        // Each drawing of a widget parses its markup in one template.
        const { createElement } = document;
        let drawings = 0;
        document.createElement = (name) => { drawings += name === 'template' ? 1 : 0; return createElement.call(document, name); };
        calls.length = 0;
        for (let turn = 0; turn < 3; turn += 1) await tick();
        document.createElement = createElement;
        assert.deepEqual(calls, Array(3).fill(STATUS('J2')));
        assert.equal(drawings, 3, 'one drawing for each answer');
        assert.deepEqual([main.status(), main.busy()], ['loading', true]);
    });
});

test('what a copy asked for first is kept though another copy opened before the answer', async (t) => {
    let asked;
    const { calls, place } = stand(t, {
        'POST water': () => asked.promise, [STATUS('J77')]: { status: 'running' },
        'POST feed': { job_id: 'J5' }, [STATUS('J5')]: { status: 'running' }, 'GET sensors': { plan: 'Dry' },
    });
    for (const [why, form, answer, resumed] of [
        ['its job', watering({ mode: 'job' }), { job_id: 'J77' }, [STATUS('J5'), STATUS('J77')]],
        ['its answer', watering(), { plan: 'Ten litres' }, [STATUS('J5')]],
    ]) await t.test(why, async () => {
        asked = deferred();
        const open = place();
        // The second copy takes up a running job and starts a poll by itself, which is no act of a person either.
        const render = described(form, ANSWER, watering({ route: 'feed', mode: 'job', target: 'feed' }),
            { type: 'poll', route: 'sensors', target: 'sensors', auto_start: true });
        const main = await open(render, { input: { bed: '7' } });
        await main.submit(1);
        await main.submit(0);
        const project = await open(render, { input: { bed: '7' } });
        asked.resolve(answer);
        await flush();
        main.close();
        project.close();
        calls.length = 0;
        const again = await open(render, { input: { bed: '7' } });
        assert.deepEqual([again.busy(0), again.busy(1)], [Boolean(answer.job_id), true]);
        assert.deepEqual(calls.filter((call) => call.includes('job_id')).sort(), resumed);
        assert.doesNotMatch(again.mount.textContent, /No result received/);
        if (answer.plan) assert.match(again.mount.textContent, /Ten litres/);
        again.close();
    });
});

// A form that starts a job and, beside it, a poll of the soil started by hand, each with an answer of its own.
const SOIL = { type: 'poll', route: 'soil', target: 'soil', stop_path: 'soil', stop_value: 'Dry', label: 'Read the soil' };
const READ = { type: 'kv', target: 'soil', fields: [{ label: 'Soil', path: 'soil' }] };
const PROBLEM = { type: 'kv', fields: [{ label: 'Problem', path: 'error' }] };
const SOILED = described(PROGRESS, watering({ mode: 'job' }), ANSWER, SOIL, READ);
// The same with one answer for both, as when no part names a `target`.
const SHARED = described(PROGRESS, watering({ mode: 'job' }), ANSWER, { ...SOIL, target: undefined }, { ...READ, target: undefined });
const poll = (copy) => copy.press('[data-widget-poll]');

test('a job started in one copy goes on whatever is started in the other, with what each of them has brought', async (t) => {
    const asked = {};
    const held = () => { asked.now = deferred(); return asked.now.promise; };
    const running = { status: 'running', plan: 'Half done' };
    const { calls, place } = stand(t, { 'POST water': held, 'GET soil': { soil: 'Dry' }, [STATUS('J1')]: () => (asked.reopened ? held() : running) });
    const accept = async () => { asked.now.resolve({ job_id: 'J1' }); await flush(); };
    // [when the soil is read in the other copy, of the two]
    for (const [when, act] of [
        ['after the job started', async (job, other) => { await job.submit(); await accept(); await poll(other); }],
        ['before it', async (job, other) => { await poll(other); await job.submit(); await accept(); }],
        ['while the form waits for the job', async (job, other) => { await job.submit(); await poll(other); await accept(); }],
        ['while the form waits for the job, that copy closed at once', async (job, other) => { await job.submit(); await poll(other); other.close(); await accept(); }],
    ]) for (const [where, names] of [['Main', ['main', 'project']], ['the project', ['project', 'main']]]) for (const [last, order] of CLOSED) {
        for (const [answers, render] of [['their own answers', SOILED], ['one answer for both', SHARED]]) {
            await t.test(`${answers}; the soil read ${when}, the job of ${where}; ${last}`, async () => {
                asked.reopened = false;
                const open = place();
                const copies = { project: await open(render, { input: { bed: '7' } }), main: await open(render, { input: { bed: '7' } }) };
                await act(...names.map((name) => copies[name]));
                order.forEach((name) => copies[name].close());
                calls.length = 0;
                asked.reopened = true;
                const again = await open(render, { input: { bed: '7' } });
                assert.deepEqual([again.busy(), calls], [true, [STATUS('J1')]], 'the job is taken up again');
                // What the two had brought by then stands before the server says anything more; one answer has the later.
                assert.match(again.mount.textContent, /Dry|Half done/);
                if (render === SOILED) assert.match(again.mount.textContent, /Asking.*Half done.*Dry/s);
                asked.now.resolve(running);
                await flush();
                assert.match(again.mount.textContent, /Asking.*Half done/s);
                again.close();
            });
        }
    }
});

test('the answers of two parts stay, each from the copy where it was asked for', async (t) => {
    const { place } = stand(t, { 'POST water': { plan: 'Ten litres' }, 'GET soil': { soil: 'Dry' } });
    const render = described(PROGRESS, watering(), ANSWER, SOIL, READ);
    for (const [last, order] of CLOSED) await t.test(last, async () => {
        const open = place();
        const copies = { main: await open(render), project: await open(render) };
        await copies.main.submit();
        await poll(copies.project);
        const shown = /Answered.*Completed.*Ten litres.*Dry/s;
        assert.match((await open(render)).mount.textContent, shown);
        order.forEach((name) => copies[name].close());
        assert.match((await open(render)).mount.textContent, shown);
    });
});

test('an answer that came after a job ended stays, though the two share one', async (t) => {
    let ending;
    const { place } = stand(t, { 'POST water': { job_id: 'J1' }, [STATUS('J1')]: () => ending, 'GET soil': { soil: 'Dry' } });
    for (const [why, body] of [
        ['done', { status: 'done', result: { plan: 'Ten litres at dawn' } }],
        ['failed', { status: 'failed' }],
        ['failed with an error of its own', { status: 'failed', error: 'No water' }],
    ]) for (const [last, order] of CLOSED) await t.test(`${why}; ${last}`, async () => {
        ending = body;
        const open = place();
        const copies = { main: await open(SHARED), project: await open(SHARED) };
        await copies.main.submit();
        await poll(copies.project);
        order.forEach((name) => copies[name].close());
        assert.match((await open(SHARED)).mount.textContent, /Dry/);
    });
});

test('a job one copy gave up goes on for the other that still hears of it, without the error of the first', async (t) => {
    const reads = [];
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J1' }, [STATUS('J1')]: () => { reads.push(deferred()); return reads.at(-1).promise; } });
    const render = described(PROGRESS, watering({ mode: 'job' }), ANSWER, PROBLEM);
    for (const [last, order] of CLOSED) await t.test(last, async () => {
        reads.length = 0;
        const open = place();
        const main = await open(render);
        await main.submit();
        const copies = { main, project: await open(render) };
        for (const [at, body] of [404, { status: 'running', plan: 'Half done' }].entries()) {
            reads[at].resolve(body);
            await flush();
        }
        order.forEach((name) => copies[name].close());
        calls.length = 0;
        const again = await open(render);
        assert.deepEqual(calls, [STATUS('J1')]);
        assert.match(again.mount.textContent, /Asking.*Half done/s);
        assert.doesNotMatch(again.mount.textContent, /HTTP 404/);
        again.close();
    });
});

test('a card opened again shows the words of a first reading refused, and never less of a job than before', async (t) => {
    const reads = [{ status: 'running', progress_pct: 60 }, { status: 'running', progress_pct: 40 }];
    const { place } = stand(t, { 'GET soil': 500, 'POST water': { job_id: 'J1' }, [STATUS('J1')]: () => reads.shift() });
    for (const [render, act, shown] of [
        [described({ ...SOIL, max_ticks: 1 }, { ...PROBLEM, target: 'soil' }), poll, /HTTP 500/],
        [described(watering({ mode: 'job' }), { type: 'progress', value_key: 'progress_pct' }), (copy) => copy.submit(), /60%/],
    ]) {
        const open = place();
        const copy = await open(render);
        await act(copy);
        assert.match(copy.mount.textContent, shown);
        copy.close();
        assert.match((await open(render)).mount.textContent, shown);
    }
    assert.deepEqual(reads, [], 'the job was asked about again, and the answer said less');
});

test('a copy with an old answer never brings it back over a newer one', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const soil = [];
    const { place } = stand(t, { 'POST water': { job_id: 'J1' }, [STATUS('J1')]: { status: 'running', plan: 'Half done' },
        'GET soil': () => soil.shift(), 'POST drain': { plan: 'Drained' }, 'POST rinse': () => deferred().promise });
    const once = { ...SOIL, max_ticks: 1 };
    const action = (route) => ({ type: 'action', route, method: 'POST' });
    const oneAnswer = [ANSWER, { ...once, target: undefined }, { ...READ, target: undefined }];
    const shared = described(PROGRESS, watering({ mode: 'job', interval_ms: 1000 }), ...oneAnswer);
    // [what the copy does, the parts, how, what is shown after both closed]
    for (const [why, render, stale, shown = /Dry/] of [
        ['its own reading refused', described({ type: 'status', target: 'soil', error: 'Refused' }, once, READ), async (copy) => { soil.push(500); await poll(copy); }, /Refused.*Dry/s],
        ['another part of it asked', described(once, READ, action('drain')), (copy) => copy.press('[data-widget-action]')],
        ['its own start cut off by closing', described(PROGRESS, action('rinse'), ...oneAnswer), (copy) => copy.press('[data-widget-action]'), /Answered.*No result received.*Dry/s],
        ['a job it takes up heard of', shared, async () => { t.mock.timers.tick(1000); await flush(); }],
    ]) for (const [last, order] of CLOSED) await t.test(`${why}; ${last}`, async () => {
        const open = place();
        const main = await open(render);
        // A third copy starts that job: with one answer for both, the copy that waits for it reads nothing.
        if (render === shared) await (await open(render)).submit();
        soil.push({ soil: 'Wet' });
        await poll(main);
        const project = await open(render);
        soil.push({ soil: 'Dry' });
        await poll(main);
        await stale(project);
        const copies = { main, project };
        order.forEach((name) => copies[name].close());
        const again = await open(render);
        assert.match(again.mount.textContent, shown);
        assert.doesNotMatch(again.mount.textContent, /Wet/);
        again.close();
    });
    await t.test('a reading that goes on is heard after another copy asked last and closed', async () => {
        const open = place();
        const often = described({ ...SOIL, interval_ms: 1000 }, READ);
        const copies = [await open(often), await open(often)];
        soil.push({ soil: 'Wet' }, { soil: 'Damp' }, { soil: 'Dry' });
        for (const copy of copies) await poll(copy);
        copies[1].close();
        t.mock.timers.tick(1000);
        await flush();
        copies[0].close();
        assert.match((await open(often)).mount.textContent, /Dry/);
    });
});

test('a stream is kept as the copy that heard it last has it, and one that broke off brings back nothing older', async (t) => {
    const streams = [];
    const prior = globalThis.EventSource;
    globalThis.EventSource = class { constructor() { streams.push(this); } close() {} };
    t.after(() => { globalThis.EventSource = prior; });
    const { place } = stand(t);
    const render = described({ type: 'stream', route: 'live', target: 'soil' }, READ);
    for (const [last, order] of CLOSED) await t.test(last, async () => {
        streams.length = 0;
        const open = place();
        const copies = { main: await open(render), project: await open(render) };
        for (const [at, soil] of [[0, 'Wet'], [1, 'Wet'], [1, 'Dry']]) streams[at].onmessage({ data: JSON.stringify({ soil }) });
        streams[0].onerror();
        order.forEach((name) => copies[name].close());
        assert.match((await open(render)).mount.textContent, /Dry/);
    });
});

test('of two runs of one form the later is kept, and one that came to nothing does not end the other', async (t) => {
    const starts = [];
    const reads = {};
    const read = (job) => () => { reads[job] = deferred(); return reads[job].promise; };
    const { calls, place } = stand(t, { 'POST water': () => { starts.push(deferred()); return starts.at(-1).promise; },
        [STATUS('J1')]: read('J1'), [STATUS('J2')]: read('J2') });
    const answer = async (deferral, body) => { deferral.resolve(body); await flush(); };
    const first = { job_id: 'J1' }, second = { job_id: 'J2' };
    // Main sends the form, then the project does. [what comes after, the job the card goes on with, what else it shows]
    for (const [why, then, resumed, shown = /Asking/] of [
        ['both accepted in turn', async () => { await answer(starts[0], first); await answer(starts[1], second); }, 'J2'],
        ['the first accepted late', async () => { await answer(starts[1], second); await answer(starts[0], first); }, 'J2'],
        ['the first one over late', async () => {
            await answer(starts[0], first);
            await answer(starts[1], second);
            await answer(reads.J1, { status: 'done', result: { plan: 'Ten litres at dawn' } });
        }, 'J2'],
        ['the second refused', async () => { await answer(starts[0], first); await answer(starts[1], 409); }, 'J1'],
        ['the second refused before the first was accepted', async () => { await answer(starts[1], 409); await answer(starts[0], first); }, 'J1'],
        ['the project closed before its answer', async ({ project }) => { await answer(starts[0], first); project.close(); }, 'J1'],
        ['the project closed before either answer', async ({ project }) => { project.close(); await answer(starts[0], first); }, 'J1'],
        ['both refused', async () => { await answer(starts[0], 500); await answer(starts[1], 409); }, null, /Refused.*HTTP 409/s],
    ]) for (const [last, order] of CLOSED) await t.test(`${why}; ${last}`, async () => {
        starts.length = 0;
        const open = place();
        const copies = { main: await open(SOILED), project: await open(SOILED) };
        await copies.main.submit();
        await copies.project.submit();
        await then(copies);
        order.forEach((name) => copies[name].close());
        calls.length = 0;
        const again = await open(SOILED);
        assert.deepEqual(calls, resumed ? [STATUS(resumed)] : []);
        assert.equal(again.busy(), Boolean(resumed));
        assert.match(again.mount.textContent, shown);
        assert.doesNotMatch(again.mount.textContent, /Ten litres at dawn|No result received/);
        again.close();
    });
});

test('an answer to an earlier form that comes late does not stand for the later one that was refused', async (t) => {
    const starts = [];
    const { place } = stand(t, { 'POST water': () => { starts.push(deferred()); return starts.at(-1).promise; } });
    const render = described({ ...PROGRESS, success: 'Saved' }, watering(), ANSWER);
    // [the order of the answers: to Main's form, sent first, and to the project's; what the card shows]
    for (const [why, answers, shown] of [
        ['the first one late', [[1, 409], [0, { plan: 'Ten litres' }]], /Refused.*HTTP 409/s],
        ['the first one refused late', [[1, 409], [0, 500]], /Refused.*HTTP 409/s],
        ['in turn', [[0, { plan: 'Ten litres' }], [1, 409]], /Refused.*HTTP 409/s],
        ['the project closed before its answer', [[1, null], [0, { plan: 'Ten litres' }]], /Refused.*No result received/s],
        ['the later one saved', [[0, 500], [1, { plan: 'Two litres' }]], /Saved.*Completed.*Two litres/s],
    ]) for (const [last, order] of CLOSED) await t.test(`${why}; ${last}`, async () => {
        starts.length = 0;
        const open = place();
        const copies = { main: await open(render), project: await open(render) };
        await copies.main.type('note', 'first');
        await copies.main.submit();
        await copies.project.type('note', 'second');
        await copies.project.submit();
        for (const [at, body] of answers) {
            if (body === null) copies.project.close();
            else starts[at].resolve(body);
            await flush();
        }
        order.forEach((name) => copies[name].close());
        const again = await open(render);
        assert.equal(again.value('note'), 'second');
        assert.match(again.mount.textContent, shown);
        assert.doesNotMatch(again.mount.textContent, /Ten litres|HTTP 500/);
        // A refusal is of its start alone: the next one is heard.
        await again.submit();
        starts.at(-1).resolve({ plan: 'Three litres' });
        await flush();
        again.close();
        assert.match((await open(render)).mount.textContent, /Saved.*Completed.*Three litres/s);
    });
});

test('a declaration that returns after another one hears only what is typed in its earlier copy', async (t) => {
    let start;
    const { calls, place } = stand(t, { 'POST water': () => { start = deferred(); return start.promise; }, [STATUS('J1')]: { status: 'running' } });
    for (const [why, extra, body] of [['an answer', {}, { plan: 'Ten litres' }], ['a refusal', {}, 409], ['a job', { mode: 'job' }, { job_id: 'J1' }]]) {
        for (const [last, order] of [['the old copy closed last', ['now', 'old']], ['the new copy closed last', ['old', 'now']]]) await t.test(`${why}; ${last}`, async () => {
            const open = place();
            const render = described(PROGRESS, watering(extra), ANSWER, TABS);
            const old = await open(render, shows(1, '7'));
            await old.submit();
            (await open(described(PROGRESS, watering({ ...extra, title: 'Evening' }), ANSWER, TABS), shows(2, '7'))).close();
            const copies = { old, now: await open(render, shows(3, '7')) };
            start.resolve(body);
            await flush();
            await old.type('note', 'Mind the seedlings');
            await old.press('[data-widget-tab-key]', 1);
            order.forEach((name) => copies[name].close());
            calls.length = 0;
            const again = await open(render, shows(3, '7'));
            assert.deepEqual([again.value('note'), again.status(), again.feedback(), again.busy(), chosen(again), calls],
                ['Mind the seedlings', 'idle', [], false, 0, []]);
        });
    }
});

test('no copy shows or leaves less of a job than another one has seen', async (t) => {
    const render = described(PROGRESS, watering({ mode: 'job', interval_ms: 1000 }), { type: 'progress', value_key: 'progress_pct' });
    const at = (progress_pct) => ({ status: 'running', progress_pct });
    for (const [last, order] of CLOSED) await t.test(last, async (t) => {
        const two = await twoWaiting(t, render);
        await two.answer(0, at(75));
        await two.answer(1, at(30));
        assert.match(two.project.mount.textContent, /75%/);
        await two.tick();
        await two.answer(2, at(80));
        await two.answer(3, at(75));
        order.forEach((name) => two[name].close());
        assert.match((await two.open(render, { input: { bed: '7' } })).mount.textContent, /80%/);
    });
});

test('no other answer in its place takes away how far a job has come, and another job begins anew', async (t) => {
    const bar = { type: 'progress', value_key: 'progress_pct' };
    const action = (route) => ({ type: 'action', route, method: 'POST' });
    const at = (progress_pct) => ({ status: 'running', progress_pct });
    const press = (copy) => copy.press('[data-widget-action]');
    // The project's own readings of the sensors, of those all copies ask for: its first, and the one after a tick.
    const read = async (copy, sensors, nth) => { sensors[[1, 3][nth]].resolve({ soil: 'Wet' }); await flush(); };
    for (const [who, other, answered] of [
        ['an action', action('rinse'), press],
        ['an action refused', action('sweep'), press],
        ['a poll', { type: 'poll', route: 'sensors', auto_start: true, interval_ms: 1000 }, read],
    ]) await t.test(who, async (t) => {
        const jobs = ['J9', 'J10'], next = [], sensors = [];
        const render = described(PROGRESS, watering({ mode: 'job', interval_ms: 1000 }), bar, other);
        const two = await twoWaiting(t, render, {
            'POST water': () => ({ job_id: jobs.shift() }), 'POST rinse': { rinsed: true },
            'GET sensors': () => { sensors.push(deferred()); return sensors.at(-1).promise; },
            [STATUS('J10')]: () => { next.push(deferred()); return next.at(-1).promise; },
        });
        const says = async (body) => { next.shift().resolve(body); await flush(); };
        await two.answer(0, at(10));
        await two.answer(1, at(10));
        await two.tick();
        await two.answer(2, at(75));
        await answered(two.project, sensors, 0);
        await two.answer(3, at(30));
        assert.match(two.project.mount.textContent, /75%/);
        const late = await two.open(render, { input: { bed: '7' } });
        await two.answer(4, at(20));
        assert.match(late.mount.textContent, /75%/);
        late.close();

        await two.tick();
        await two.answer(5, { status: 'done' });
        await two.main.submit();
        await says(at(40));
        assert.match(two.main.mount.textContent, /40%/, 'another job is not held to the first one');
        await answered(two.project, sensors, 1);
        const again = await two.open(render, { input: { bed: '7' } });
        await says(at(20));
        assert.match(again.mount.textContent, /40%/, 'nor does the first one come back over it');
    });
});

test('the error of a download goes with the next one, in whichever copy, and takes nothing else away', async (t) => {
    const { place } = stand(t, { 'POST water': { plan: 'Ten litres' } });
    const api = {};
    window.pywebview = { api };
    const file = (label) => ({ type: 'file', route: 'export', label });
    const render = described({ ...PROGRESS, target: 'download' }, file('Plan'), file('Log'), { ...PROBLEM, target: 'download' },
        watering({ target: 'download' }), { ...ANSWER, target: 'download' });
    const [refused, saved] = [() => { throw new Error('No such file'); }, () => ({ ok: true, path: '/private/plan.pdf' })];
    const download = async (copy, how, at = 0) => {
        api.download_file_to_downloads = async () => how();
        await copy.press('[data-widget-download-url]', at);
    };
    for (const card of [{}, null]) await t.test(card ? 'a card' : 'no card', async () => {
        const open = place();
        const opened = async () => { const copy = await open(render, { card }); copy.close(); return copy; };
        const main = await open(render, { card });
        const project = card ? await open(render, { card }) : main;
        await download(main, refused);
        assert.match((await opened()).mount.textContent, /Refused.*No such file.*No such file/s);
        await download(project, saved, 1);
        assert.match((await opened()).mount.textContent, /Refused.*No such file/s, 'the other file is not this one');
        await download(project, saved);
        const after = await opened();
        assert.deepEqual([after.status(), after.feedback()], ['idle', ['Download requested.', 'Download requested.']]);
        assert.doesNotMatch(after.mount.innerHTML, /No such file|private/);
        await download(project, refused);
        await project.submit();
        await download(project, saved);
        assert.match((await opened()).mount.textContent, /Answered.*Ten litres/s, 'an answer that came since stays');
    });
});

test('a widget that got a frame opens clean when it is drawn by the page again; an off and on keeps its form', async (t) => {
    const { place } = stand(t, { 'POST water': { plan: 'Ten litres' } });
    const render = described(PROGRESS, watering(), ANSWER);
    const widget = { skill: 'greenhouse', tab_id: 'beds', input: { bed: '7' } };
    // [the revision a room draws the card at, in a frame or not, the revision after, is the form kept]
    for (const [why, revision, framed, after, kept] of [
        ['a frame', 2, true, 3, false],
        ['a frame at the same revision: the skill changed', 1, true, 1, false],
        ['a frame of an older revision, drawn late', 0, true, 1, true],
        ['the widget off and on again', 1, undefined, 1, true],
    ]) await t.test(why, async () => {
        const id = `framed-${why}`;
        const open = place(id);
        const old = await open(render, shows(1, '7'));
        await old.type('note', 'Mind the seedlings');
        await old.submit();
        endReplacedCardSession({ key: `card:${id}` }, widget, revision, framed);
        const next = await open(render, shows(after, '7'));
        assert.deepEqual([next.value('note'), next.status()], kept ? ['Mind the seedlings', 'success'] : ['', 'idle']);
        await old.type('note', 'Mind the hose');
        old.close();
        next.close();
        assert.equal((await open(render, shows(after, '7'))).value('note'), kept ? 'Mind the hose' : '');
    });
});

test('a copy opened while another one waits shows no wait: that answer comes to the other', async (t) => {
    const asked = deferred();
    const answers = [];
    const { place } = stand(t, { 'POST water': () => answers.shift() || asked.promise, 'GET sensors': () => asked.promise });
    const render = described(PROGRESS, watering(), ANSWER, { type: 'poll', route: 'sensors', label: 'Read the sensors' });
    const poll = (copy) => copy.mount.querySelector('[data-widget-poll]');
    for (const [why, before, ask, shown] of [
        ['a form', [], (copy) => copy.submit(), 'idle'],
        ['a poll', [], (copy) => copy.press('[data-widget-poll]'), 'idle'],
        ['a form that has an answer', [{ plan: 'Ten litres' }], (copy) => copy.submit(), 'success'],
        ['a poll beside a refusal', [500], (copy) => copy.press('[data-widget-poll]'), 'error'],
    ]) await t.test(why, async () => {
        const open = place();
        const main = await open(render, { input: { bed: '7' } });
        answers.push(...before);
        if (before.length) await main.submit();
        await ask(main);
        assert.match(main.status(), /loading|refreshing/, 'the copy that asked waits');
        const project = await open(render, { input: { bed: '7' } });
        assert.deepEqual([project.status(), poll(project).disabled, project.busy()], [shown, false, false]);
        assert.doesNotMatch(project.mount.textContent, /Working…/);
        if (shown === 'success') assert.match(project.mount.textContent, /Ten litres/);
        project.close();
        main.close();
    });
});

test('a poll cut off by closing leaves neither a held button nor an error behind', async (t) => {
    const { place } = stand(t, { 'GET sensors': () => new Promise(() => {}) });
    const render = described(PROGRESS, { type: 'poll', route: 'sensors', label: 'Read the sensors' }, { type: 'json' });
    const open = place();
    const copy = await open(render);
    await copy.press('[data-widget-poll]');
    copy.close();
    await flush();
    const again = await open(render);
    assert.equal(again.mount.querySelector('[data-widget-poll]').disabled, false);
    assert.equal(again.status(), 'idle');
    assert.doesNotMatch(again.mount.textContent, /aborted/);
});

test('each field keeps what was typed in it last, in whichever copy, a clearing too', async (t) => {
    const { place } = stand(t);
    const render = described(watering({ fields: [BED, NOTE, { name: 'mulch', type: 'checkbox', default: true }, { name: 'hour', type: 'select', options: ['5', '20'] }] }));
    const input = { bed: '7' };
    // [what is typed, in turn: the copy, the field, the value; what a copy opened next shows]
    const cases = [
        ['another field in each copy', [['main', 'note', 'Mind the seedlings'], ['project', 'bed', '9']], { bed: '9', note: 'Mind the seedlings' }],
        ['one field in both, the project last', [['main', 'note', 'first'], ['project', 'note', 'second']], { note: 'second' }],
        ['one field in both, Main last', [['project', 'note', 'first'], ['main', 'note', 'second'], ['project', 'bed', '9']], { bed: '9', note: 'second' }],
        ['a note cleared in the other copy', [['main', 'note', 'first'], ['project', 'note', 'second'], ['main', 'note', '']], { note: '' }],
        ['the first value of the input cleared', [['project', 'bed', ''], ['main', 'note', 'first']], { bed: '', note: 'first' }],
        ['a box unticked and an hour chosen', [['main', 'mulch', false], ['project', 'hour', '20']], { mulch: false, hour: '20' }],
    ];
    for (const [why, edits, expected] of cases) for (const [last, order] of CLOSED) await t.test(`${why}; ${last}`, async () => {
        const open = place();
        const copies = { main: await open(render, { input }), project: await open(render, { input }) };
        for (const [copy, name, value] of edits) await copies[copy].type(name, value);
        const shown = (copy) => ({ bed: copy.value('bed'), note: copy.value('note'), mulch: copy.checked('mulch'), hour: copy.value('hour') });
        const all = { bed: '7', note: '', mulch: true, hour: '5', ...expected };
        const beside = await open(render, { input });
        assert.deepEqual(shown(beside), all, 'written as it is typed, not when the copy closes');
        order.forEach((name) => copies[name].close());
        beside.close();
        assert.deepEqual(shown(await open(render, { input })), all);
    });
});

test('a password is kept nowhere, whatever else is typed and started', async (t) => {
    const { place } = stand(t, { 'POST water': { plan: 'Ten litres' } });
    const open = place();
    const render = described(watering({ fields: [BED, NOTE, { name: 'code', type: 'password' }] }), ANSWER);
    const input = { bed: '7', code: 'from the input' };
    const main = await open(render, { input });
    const project = await open(render, { input });
    // Nothing but sending the form so much as reads it: no markup would tell of a kept one.
    const code = main.mount.querySelector('[name="code"]');
    let read = 0;
    Object.defineProperty(code, 'typed', { get() { read += 1; return 'open sesame'; } });
    code.dispatch('input');
    await main.type('note', 'Mind the seedlings');
    await project.submit();
    for (const copy of [project, main]) copy.close();
    assert.equal(read, 0);
    const again = await open(render, { input });
    assert.deepEqual([again.value('note'), again.value('code')], ['Mind the seedlings', '']);
    assert.doesNotMatch(again.mount.innerHTML, /sesame|from the input/);
});

const BOARD = { type: 'kanban', columns: [{ id: 'dry' }, { id: 'wet' }], cards: [{ id: 'b7', column: 'dry' }], on_move: { route: 'move' } };
const moved = (value) => async (copy) => {
    const select = copy.mount.querySelector('[data-widget-kanban-move]');
    select.value = value;
    select.dispatch('change');
    await flush();
};

test('a note typed in one copy stays whatever is started in the other, with the answer that came there', async (t) => {
    const { calls, place } = stand(t, {
        'POST water': { plan: 'Ten litres' }, 'POST drain': { plan: 'Drained' }, 'POST move': { plan: 'Moved' }, 'GET ready': { plan: 'Dry' },
        'POST long': { job_id: 'J5' }, [STATUS('J5')]: { status: 'running', plan: 'Half done' },
    });
    // [what is started, the parts beside the form, how, what the answer says]
    const cases = [
        ['the same form sent', [], (copy) => copy.submit(), /Ten litres/],
        ['an action', [{ type: 'action', route: 'drain', method: 'POST' }], (copy) => copy.press('[data-widget-action]'), /Drained/],
        ['a card moved on a board', [BOARD], moved('wet'), /Moved/],
        ['a poll', [{ type: 'poll', route: 'ready', stop_path: 'plan', stop_value: 'Dry' }], (copy) => copy.press('[data-widget-poll]'), /Dry/],
        ['a job', [{ type: 'action', route: 'long', method: 'POST', mode: 'job' }], (copy) => copy.press('[data-widget-action]'), /Half done/],
    ];
    for (const [why, parts, start, answered] of cases) for (const typed of ['before', 'after']) for (const [last, order] of CLOSED) {
        await t.test(`${why}, the note typed ${typed} it; ${last}`, async () => {
            const open = place();
            const render = described(watering(), ...parts, ANSWER);
            const main = await open(render, { input: { bed: '7' } });
            const project = await open(render, { input: { bed: '7' } });
            if (typed === 'before') await main.type('note', 'Mind the seedlings');
            await start(project);
            if (typed === 'after') await main.type('note', 'Mind the seedlings');
            const copies = { main, project };
            order.forEach((name) => copies[name].close());
            calls.length = 0;
            const again = await open(render, { input: { bed: '7' } });
            assert.deepEqual([again.value('bed'), again.value('note')], ['7', 'Mind the seedlings']);
            assert.match(again.mount.textContent, answered);
            assert.deepEqual(calls, why === 'a job' ? [STATUS('J5')] : []);
            again.close();
        });
    }
});

test('the inner tabs kept are those of the copy a person started something in last; the note stays in any case', async (t) => {
    const sensors = [];
    const { place } = stand(t, {
        'POST water': { plan: 'Ten litres' }, 'POST drain': { plan: 'Drained' }, 'POST move': { plan: 'Moved' },
        'GET sensors': () => { sensors.push(deferred()); return sensors.at(-1).promise; },
        'GET ready': { plan: 'Dry' },
        'POST long': { job_id: 'J5' }, [STATUS('J5')]: () => { sensors.push(deferred()); return sensors.at(-1).promise; },
    });
    const answered = async (body) => { sensors.forEach(({ resolve }) => resolve(body)); await flush(); };
    const inner = { type: 'tabs', tabs: ['Plan', 'Log', 'Tools'].map((label) => ({ label, components: [] })) };
    // [what the second copy does, the parts beside the form, are its tabs the kept ones then, what stands before it opens]
    const cases = [
        ['a submit', [], (copy) => copy.submit(), true],
        ['an action', [{ type: 'action', route: 'drain', method: 'POST' }], (copy) => copy.press('[data-widget-action]'), true],
        ['a card moved on a board', [BOARD], moved('wet'), true],
        ['a poll started by hand', [{ type: 'poll', route: 'ready', stop_path: 'plan', stop_value: 'Dry' }], (copy) => copy.press('[data-widget-poll]'), true],
        ['typing', [], (copy) => copy.type('bed', '9'), false],
        ['another tab inside', [], (copy) => copy.press('[data-widget-tab-key]', 2), false],
        ['a download', [{ type: 'file', route: 'export', label: 'Export' }], (copy) => copy.press('[data-widget-download-url]'), false],
        ['a poll that starts by itself', [{ type: 'poll', route: 'sensors', auto_start: true, max_ticks: 1 }], () => answered({ plan: 'Dry' }), false],
        ['a job taken up again', [{ type: 'form', route: 'long', method: 'POST', mode: 'job', fields: [] }], () => answered({ status: 'done' }), false,
            (first) => first.submit(1)],
        ['a press on a poll that already runs', [{ type: 'poll', route: 'ready', auto_start: true }], (copy) => copy.press('[data-widget-poll]'), false],
        ['a submit of a disabled form', [{ type: 'form', route: 'water', method: 'POST', fields: [], disabled: true }], (copy) => copy.submit(1), false],
        ['a card moved nowhere', [BOARD], moved(''), false],
    ];
    for (const [why, parts, act, takes, before] of cases) await t.test(why, async () => {
        sensors.length = 0;
        const open = place();
        const render = described(watering(), ...parts, inner);
        const first = await open(render, { input: { bed: '7' } });
        await before?.(first);
        const second = await open(render, { input: { bed: '7' } });
        await first.type('note', 'first');
        await first.press('[data-widget-tab-key]', 1);
        await act(second);
        // The copy whose tabs are not to be kept closes last.
        for (const copy of takes ? [second, first] : [first, second]) copy.close();
        const again = await open(render, { input: { bed: '7' } });
        assert.deepEqual([again.value('note'), chosen(again)], ['first', takes ? 0 : 1]);
        again.close();
    });
});

test('a job whose time ran out is asked for no more; one kept from before that is, with a card or without', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    // The server never says the job is over; asked without end, it falls silent, so this test ends.
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J9' },
        [STATUS('J9')]: () => (asked() < 20 ? { status: 'running', plan: 'Half done' } : new Promise(() => {})) });
    const asked = () => calls.filter((call) => call === STATUS('J9')).length;
    const tick = async (times) => { for (let at = 0; at < times; at += 1) { t.mock.timers.tick(1000); await flush(); } };
    for (const card of [{}, null]) for (const [why, ticks, before] of [
        ['at its first answer', 1, 0], ['at its third one', 3, 0], ['at its third one after the widget was closed and opened', 3, 1],
    ]) await t.test(`${why}, ${card ? 'a card' : 'no card'}`, async () => {
        calls.length = 0;
        const open = place();
        const render = described(PROGRESS, watering({ mode: 'job', interval_ms: 1000, max_ticks: ticks }), ANSWER);
        let copy = await open(render, { card });
        await copy.submit();
        if (before) {
            copy.close();
            await tick(2);
            assert.equal(asked(), 1, 'a closed widget asks nothing');
            copy = await open(render, { card });
            assert.deepEqual([copy.busy(), asked()], [true, 2], 'the job is taken up again');
        }
        await tick(ticks - 1);
        const ended = (shown) => assert.deepEqual([shown.status(), shown.busy(), shown.feedback(), asked()],
            ['error', false, ['job timed out waiting for result'], before + ticks]);
        ended(copy);
        await tick(5);
        ended(copy);
        copy.close();
        const again = await open(render, { card });
        await tick(5);
        ended(again);
        again.close();
    });
});

test('a job that ends as another one is drawn is not started anew, with a card or without', async (t) => {
    const reads = {};
    const ask = (job) => () => { reads[job] = deferred(); return reads[job].promise; };
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J1' }, 'POST feed': { job_id: 'J2' }, [STATUS('J1')]: ask('J1'), [STATUS('J2')]: ask('J2') });
    for (const card of [{}, null]) await t.test(card ? 'a card' : 'no card', async () => {
        calls.length = 0;
        const copy = await place()(described(watering({ mode: 'job' }), watering({ route: 'feed', mode: 'job', target: 'fed' })), { card });
        await copy.submit(0);
        await copy.submit(1);
        reads.J1.resolve({ status: 'running' });
        reads.J2.resolve(404);
        await flush();
        assert.deepEqual([copy.busy(0), copy.busy(1)], [true, false]);
        assert.deepEqual(calls.filter((call) => call === STATUS('J2')), [STATUS('J2')]);
        copy.close();
    });
});

test('without a card the widget keeps its form as before: over an update, a poll cut off, and until Costs forgets it', async (t) => {
    const { calls, place } = stand(t, { 'POST water': { job_id: 'J1' }, [STATUS('J1')]: { status: 'running' }, 'GET sensors': () => new Promise(() => {}) });
    const open = place('greenhouse:beds');
    const page = await open(described(watering({ mode: 'job' })), { card: null });
    await page.type('note', 'Mind the seedlings');
    await page.submit();
    page.close();
    calls.length = 0;
    const updated = await open(described(watering({ mode: 'job', route: 'irrigate', title: 'Irrigate' })), { card: null });
    assert.equal(updated.value('note'), 'Mind the seedlings');
    assert.equal(updated.busy(), true, 'the job goes on under the update');
    assert.deepEqual(calls, [STATUS('J1')]);
    // Two copies under one key: the last one drawn or closed is the one kept.
    const beside = await open(described(watering({ mode: 'job', route: 'irrigate', title: 'Irrigate' })), { card: null });
    await updated.type('note', 'typed first');
    await beside.type('note', 'typed last');
    beside.close();
    updated.close();
    const again = await open(described(watering({ mode: 'job', route: 'irrigate', title: 'Irrigate' })), { card: null });
    assert.equal(again.value('note'), 'typed first', 'closed last');
    again.close();

    const auto = described(PROGRESS, { type: 'poll', route: 'sensors', auto_start: true }, { type: 'json' });
    const board = place('greenhouse:sensors');
    (await board(auto, { card: null })).close();
    await flush();
    const returned = await board(auto, { card: null });
    assert.doesNotMatch(returned.mount.textContent, /aborted|Refused/);
    returned.close();

    const costs = async () => {
        const mount = document.createElement('div');
        document.body.append(mount);
        const dispose = await mountTabInto(mount, { skill: 'greenhouse', tab_id: 'beds', render: described(watering()) }, { key: 'costs:greenhouse:beds' });
        const note = mount.querySelector('[name="note"]');
        return { note: () => controlOf(note).value, type: (value) => { note.typed = value; note.dispatch('input'); }, dispose };
    };
    const placed = await costs();
    assert.equal(placed.note(), '', 'its own key, not the board’s');
    placed.type('Spent on water');
    placed.dispose();
    const shown = await costs();
    assert.equal(shown.note(), 'Spent on water');
    shown.dispose();
    forgetWidgetSessionState('costs:greenhouse:beds');
    const fresh = await costs();
    assert.equal(fresh.note(), '');
    fresh.dispose();
});
