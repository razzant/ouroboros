// The two columns of Settings › Extensions › Skills (skill_columns.js): which card stands where, which is open, and what
// `Find a skill` shows. The cards here are bare ones; the real card is skill_card_renderer.test.js, the page around the
// columns skills_page.test.js, their look the browser tests.
import assert from 'node:assert/strict';
import test from 'node:test';
import { installedSkillModel } from '../modules/skill_card_renderer.js';
import { columnsHtml, createSkillColumns, findsSkill, sideOf, sidesHtml } from '../modules/skill_columns.js';
import { Stub, world } from './helpers/settings_dom.js';

const rowKey = (skill) => (skill.collision_row_id ? `collision:${skill.collision_row_id}` : skill.lifecycle_name_level ? `attempt:${skill.name}` : '');
const cardHtml = (skill) => `<article class="skills-installed-card" data-skill="${skill.name}"${rowKey(skill) ? ` data-skill-row="${rowKey(skill)}"` : ''}><button class="skills-card-name">${skill.name}</button><button data-skill-fold></button><input class="skills-toggle"></article>`;

/** The columns over skills as a listing gives them: `needs`, `update` and `waits` stand for the facts of the real card's model. */
function columnsOf(t, { boxes = null } = {}) {
    const { env } = world(t);
    const page = new Stub('div');
    page.className = 'skills-scroll';
    page.innerHTML = `<input id="search">${sidesHtml()}<div id="list" class="skills-list">${columnsHtml()}</div><p id="missed" hidden></p>`;
    env.document.body.appendChild(page);
    const [list, search, strip, missed] = ['#list', '#search', '#skills-sides', '#missed'].map((id) => page.querySelector(id));
    search.value = '';
    const drawn = [], patched = [], left = [];
    const element = (skill) => { drawn.push(skill.name); const box = new Stub('div'); box.innerHTML = cardHtml(skill); return box.firstElementChild; };
    const columns = createSkillColumns({ list, strip, search, missed, html: cardHtml, element,
        modelOf: (skill) => ({ needs: Boolean(skill.needs), update: Boolean(skill.update), waits: skill.waits || '' }),
        patch: (card, skill) => patched.push(skill.name), leaving: (card) => { left.push(card.dataset.skill); return false; } });
    const column = (side) => list.querySelector(`[data-skills-column="${side}"]`);
    if (boxes) boxes(column('on'), column('off'), list);
    const names = (side) => column(side).querySelector('.skills-rows').children.filter((card) => !card.hidden).map((card) => card.dataset.skill);
    const head = (side) => column(side).querySelector('.skills-column-count').textContent;
    return { env, page, list, search, strip, missed, columns, column, names, head, drawn, patched, left, card: columns.card,
        name: (skill) => columns.card(skill).querySelector('.skills-card-name') };
}

const on = (name, more = {}) => ({ name, enabled: true, source: 'external', ...more });
const off = (name, more = {}) => on(name, { enabled: false, ...more });

test('a skill stands under On or Switched off by its own switch; a record of the queue alone waits over those that are on', () => {
    assert.deepEqual([on('a'), off('b'), { name: 'c', lifecycle_virtual: true }].map(sideOf), ['on', 'off', 'on']);
});

test('each head counts its column; what needs you stands first, then what has something waiting, then the newest; an install under way is no skill yet', (t) => {
    const { columns, names, head, list } = columnsOf(t);
    assert.equal(head('on'), '', 'no number before a listing is read');
    columns.paint([{ name: 'coming', lifecycle_virtual: true }, on('newest'), on('newer', { update: true }), off('spare'), on('older', { waits: 'Tools not connected' }), on('old', { needs: true }), off('broken', { needs: true })], { replace: true });
    assert.deepEqual([names('on'), names('off')], [['coming', 'old', 'newer', 'older', 'newest'], ['broken', 'spare']]);
    assert.deepEqual([head('on'), head('off'), list.hidden], ['4', '2', false]);
});

test('a row is its card folded, its name the one press that opens it; open, the name is the card\'s own again, and it folds back to the same row', (t) => {
    const { env, columns, card, name } = columnsOf(t);
    columns.paint([on('one'), on('two'), { name: 'coming', lifecycle_virtual: true }], { replace: true });
    assert.deepEqual([card('one').hasAttribute('data-folded'), name('one').getAttribute('aria-expanded')], [true, 'false']);
    columns.open(card('one'));
    assert.deepEqual([card('one').hasAttribute('data-folded'), name('one').getAttribute('aria-expanded'), card('two').hasAttribute('data-folded')], [false, null, true]);
    // A listing read again keeps it open; the control that folds it goes with the card, so the keyboard is left on the row.
    columns.paint([on('one'), on('two')]);
    assert.equal(card('one').hasAttribute('data-folded'), false);
    card('one').querySelector('[data-skill-fold]').focus();
    columns.fold(card('one'));
    assert.deepEqual([card('one').hasAttribute('data-folded'), env.document.activeElement === name('one')], [true, true]);
    // A record of the queue says its one sentence at once: it has no switch and is never a row.
    columns.paint([{ name: 'coming', lifecycle_virtual: true }, on('one')]);
    assert.equal(columns.attempt('coming').hasAttribute('data-folded'), false);
    columns.fold(columns.attempt('coming'));
    assert.equal(columns.attempt('coming').hasAttribute('data-folded'), false);
});

test('a switched skill goes to the other column with the keyboard still on its switch; nothing else moves under the reader', (t) => {
    const { env, columns, names, head, card, drawn, patched } = columnsOf(t);
    const listed = [on('a', { needs: true }), on('b'), on('c'), off('x', { needs: true }), off('y')];
    columns.paint(listed, { replace: true });
    const kept = card('b'), toggle = kept.querySelector('.skills-toggle');
    toggle.focus();
    // `a` no longer needs anybody and `c` got an update: neither is worth taking a row from under the reader's eyes.
    columns.paint([on('a'), off('b'), on('c', { update: true }), off('x', { needs: true }), off('y')]);
    assert.deepEqual([names('on'), names('off')], [['a', 'c'], ['x', 'b', 'y']], 'under what needs you, over the rest');
    assert.deepEqual([head('on'), head('off')], ['2', '3']);
    assert.deepEqual([card('b') === kept, env.document.activeElement === toggle, drawn], [true, true, []]);
    assert.deepEqual(patched, ['y', 'x', 'c', 'b', 'a'], 'each card is written into, none is drawn anew');
});

test('a row rises when it begins to need you, an open card never goes from under its reader; the page shown again puts all in order', (t) => {
    const { columns, names, card } = columnsOf(t);
    columns.paint([on('a'), on('b'), on('c')], { replace: true });
    columns.paint([on('a'), on('b'), on('c', { needs: true })]);
    assert.deepEqual(names('on'), ['c', 'a', 'b']);
    columns.open(card('b'));
    columns.paint([on('a'), on('b', { needs: true }), on('c')]);
    assert.deepEqual(names('on'), ['c', 'a', 'b'], 'the card being read stays where it is');
    columns.arrive();
    assert.deepEqual(names('on'), ['c', 'a', 'b'], 'and so does the page while a card is left open');
    columns.fold(card('b'));
    columns.arrive();
    assert.deepEqual(names('on'), ['b', 'a', 'c']);
});

test('a skill that comes and one that goes: the new one first among its equals, the gone one with what it had open', (t) => {
    const { columns, names, left, drawn } = columnsOf(t);
    columns.paint([on('a', { needs: true }), on('b'), { name: 'n', lifecycle_virtual: true }], { replace: true });
    columns.paint([on('n'), on('a', { needs: true }), on('b')]);
    assert.deepEqual([names('on'), drawn], [['a', 'n', 'b'], ['n']], 'the skill an install became is a new card');
    columns.paint([on('n'), on('a', { needs: true })]);
    assert.deepEqual([names('on'), left], [['a', 'n'], ['n', 'b']]);
    // One that comes back is open again, as it was left.
    columns.open(columns.card('n'));
    columns.paint([on('a', { needs: true })]);
    columns.paint([on('n'), on('a', { needs: true })]);
    assert.equal(columns.card('n').hasAttribute('data-folded'), false);
});

test('one that went and comes back stands where it stood, in the middle or at the end, open if it was; an install of that name begins on top', (t) => {
    const { columns, names, card } = columnsOf(t);
    const all = [on('one'), on('two'), on('three')], without = (name) => all.filter((skill) => skill.name !== name);
    columns.paint(all, { replace: true });
    columns.open(card('two'));
    for (const name of ['two', 'three']) {
        columns.paint(without(name));
        assert.deepEqual([names('on'), columns.heir(name)?.dataset.skill], [without(name).map((skill) => skill.name), name === 'two' ? 'three' : 'two'], 'and whose place the keyboard takes: the last one\'s, the row before it');
        columns.paint(all);
        assert.deepEqual(names('on'), ['one', 'two', 'three'], name);
    }
    assert.equal(card('two').hasAttribute('data-folded'), false);
    columns.paint(without('two'));
    columns.paint([...without('two'), { name: 'two', lifecycle_virtual: true }]);
    assert.deepEqual(names('on'), ['two', 'one', 'three']);
    columns.paint(all);
    assert.deepEqual(names('on'), ['two', 'one', 'three'], 'the place of long ago is forgotten by then');
});

test('Find a skill answers to a name, a purpose and what the row says: where it came from, that it needs you, that an update waits', () => {
    const skill = { name: 'kit-export', title: 'Files export', description: 'Pictures as files.', install: { source: { name: 'Hub Skills' } } };
    for (const words of ['', 'files exp', 'kit_export', 'pictures', 'hub sk']) assert.equal(findsSkill(words, skill), true, words);
    assert.equal(findsSkill('made here', skill), false);
    assert.equal(findsSkill('made here', { name: 'mine', source: 'self_authored' }), true);
    assert.equal(findsSkill('built in', { name: 'x', source: 'native' }), true);
    assert.deepEqual([findsSkill('update', skill), findsSkill('update', skill, { update: true })], [false, true]);
    assert.deepEqual([findsSkill('needs you', skill), findsSkill('needs you', skill, { needs: true })], [false, true]);
    // What its chip says is on the screen, and is found as it is typed.
    const refused = { ...skill, name: 'x', enabled: true, review_status: 'clean', executable_review: true, load_error: 'no such file' }, model = installedSkillModel(refused);
    assert.match(model.chip, /Couldn’t start/);
    for (const words of ["couldn't start", 'couldn’t st']) assert.deepEqual([findsSkill(words, refused, model), findsSkill(words, refused, {})], [true, false], words);
    assert.equal(findsSkill('span', refused, model), false, 'its words, not its markup');
    assert.deepEqual([findsSkill('tools', skill), findsSkill('tools', skill, { waits: 'Tools not connected' })], [false, true]);
});

test('a search counts what it finds in each column, says so where one has nothing, and says once that nothing on the page matches', (t) => {
    const { columns, search, names, head, list, missed, column, strip } = columnsOf(t);
    const none = (side) => { const line = column(side).querySelector('.ui-empty'); return line.hidden ? null : line.textContent; };
    columns.paint([on('alpha'), on('beta'), off('alpine')], { replace: true });
    assert.deepEqual([none('on'), none('off')], [null, null]);
    search.value = ' Alp ';
    columns.find();
    assert.deepEqual([names('on'), names('off'), head('on'), head('off')], [['alpha'], ['alpine'], '1', '1']);
    search.value = 'beta';
    columns.find();
    assert.deepEqual([names('off'), head('off'), none('off'), column('off').querySelector('.skills-rows').hidden], [[], '0', 'No match here.', true]);
    search.value = 'nothing';
    columns.find();
    assert.deepEqual([list.hidden, missed.hidden, strip.hidden], [true, false, false], 'one line for the page; the strip keeps its place');
    search.value = '';
    columns.find();
    assert.deepEqual([list.hidden, missed.hidden, head('on')], [false, true, '2']);
    // A column without a skill says what is true of it, never a bare number.
    columns.paint([on('alpha')]);
    assert.deepEqual([none('off'), head('off')], ['No skill is switched off.', '0']);
    columns.paint([off('alpha')]);
    assert.deepEqual([none('on'), none('off')], ['No skill is on.', null]);
    columns.paint([]);
    assert.deepEqual([list.hidden, missed.hidden, strip.hidden], [true, true, true], 'the page has its own words for no skills at all');
});

test('a phone shows one column at a time: the one pressed, or the only one that holds what is looked for; a dot says where something needs you', (t) => {
    const { columns, search, strip, list, page } = columnsOf(t, { boxes: (first, second, all) => {  // style.css draws the chosen one alone
        for (const [side, each] of [['on', first], ['off', second]]) each.getClientRects = () => (all.dataset.side === side ? [{}] : []);
    } });
    const choice = (side) => strip.querySelector(`[data-skills-side="${side}"]`);
    const chosen = () => ['on', 'off'].filter((side) => choice(side).classList.contains('active') && choice(side).getAttribute('aria-pressed') === 'true');
    const said = (side) => [choice(side).querySelector('.skills-column-count').textContent, !choice(side).querySelector('.skills-side-mark').hidden, choice(side).title];
    columns.paint([on('alpha'), on('beta'), off('gamma', { needs: true })], { replace: true });
    assert.deepEqual([chosen(), list.dataset.side, said('on'), said('off')], [['on'], 'on', ['2', false, ''], ['1', true, 'Needs you']]);
    page.scrollTop = 400;
    columns.show('off');
    assert.deepEqual([chosen(), list.dataset.side, page.scrollTop], [['off'], 'off', 0], 'the other list starts at its top');
    search.value = 'beta';
    columns.find();
    assert.deepEqual([chosen(), said('on')[0], said('off')[0]], [['on'], '1', '0'], 'the match is shown, wherever it is');
    search.value = '';
    columns.find();
    assert.deepEqual(chosen(), ['off'], 'and the choice stands when the words are gone');
});

test('with nothing chosen a phone begins with the column that holds a skill; one that was pressed stays, empty or not', (t) => {
    const { columns, column, list } = columnsOf(t);
    columns.paint([off('gamma')], { replace: true });
    assert.equal(list.dataset.side, 'off');
    columns.show('on');
    assert.deepEqual([list.dataset.side, column('on').querySelector('.ui-empty').textContent, column('on').querySelector('.ui-empty').hidden], ['on', 'No skill is on.', false]);
    columns.paint([on('gamma')]);
    assert.deepEqual([list.dataset.side, column('off').querySelector('.ui-empty').textContent], ['on', 'No skill is switched off.']);
});

test('one column on a computer: a door that names a column brings it to the top as the page comes, or once its listing is read', (t) => {
    const seen = [];
    let shown = false;
    const { columns, page } = columnsOf(t, { boxes: (first, second) => {
        [first.offsetTop, second.offsetTop] = [0, 900];
        for (const each of [first, second]) each.getClientRects = () => (shown ? [{}] : []);
        second.scrollIntoView = (how) => seen.push(how.block);
    } });
    columns.show('off');
    columns.paint([on('a'), off('b')], { replace: true });
    assert.deepEqual(seen, [], 'nothing is on screen yet');
    shown = true;
    columns.arrive();
    columns.arrive();
    assert.deepEqual(seen, ['start'], 'once');
    page.scrollTop = 500;
    columns.show('on');
    assert.equal(page.scrollTop, 0, 'the first column starts with what stands over it');
});

test('a skill asked for by name is shown whole: found past a search, its column chosen, its card open, the keyboard on its name', (t) => {
    const { env, columns, search, list, card, name } = columnsOf(t);
    columns.paint([on('alpha'), off('beta')], { replace: true });
    search.value = 'alpha';
    columns.find();
    columns.reveal(card('beta'));
    assert.deepEqual([search.value, card('beta').hidden, list.dataset.side, card('beta').hasAttribute('data-folded'), env.document.activeElement === name('beta')],
        ['', false, 'off', false, true], 'the search that hid it is over, and is not another one');
});

test('two folders of one name keep a row each; a name alone leads to a folder\'s card, and to an attempt that no folder carries', (t) => {
    const { columns, head } = columnsOf(t);
    columns.paint([{ name: 'twin', lifecycle_virtual: true, lifecycle_name_level: true }, on('twin', { collision_row_id: 'a' }), off('twin', { collision_row_id: 'b' })], { replace: true });
    columns.open(columns.byKey('collision:b'));
    assert.deepEqual(['attempt:twin', 'collision:a', 'collision:b'].map((key) => columns.byKey(key).hasAttribute('data-folded')), [false, true, false]);
    assert.deepEqual([columns.card('twin') === columns.byKey('collision:a'), columns.attempt('twin') === columns.byKey('attempt:twin'), columns.card('other')], [true, true, null]);
    assert.deepEqual([head('on'), head('off')], ['1', '1']);
});
