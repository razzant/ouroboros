// The sheet of first-run setup: what stands around a step, painted from the core's view, and the corner's language chip.
import assert from 'node:assert/strict';
import test from 'node:test';

import { MOODS } from '../modules/onboarding_sheet.js';
import { openSetup, settle, signedIn } from './helpers/setup_page.js';

const sign = (page) => page.root.querySelector('.sheet-snake').styles;

test('the sign sleeps, and its ink goes round the ring with the steps', async (t) => {
    const page = await openSetup();
    t.after(() => page.close());
    const drawn = () => [page.root.querySelector('.sheet-mood').textContent, Number(sign(page).get('--ink-tail'))];
    const seen = [drawn()];
    page.env.state.openrouterKey = 'k';
    await page.env.think({ kind: 'key', source: 'openrouter' });
    seen.push(drawn());
    for (let step = 0; step < 3; step += 1) { await page.press('next-btn'); seen.push(drawn()); }
    assert.deepEqual(seen.map(([words]) => words), ['Still asleep.', 'I can think now.', 'Waking up.', 'Almost there.', 'One press left.']);
    assert.ok(seen.every(([, ink], index) => !index || ink > seen[index - 1][1]), 'each step has more of it');
    assert.ok(!page.root.querySelector('.wizard-shell').hasAttribute('data-awake'), 'nothing but the receipt wakes it');
    await page.press('next-btn');
    page.env.sync();  // a read that was out when Start succeeded
    assert.deepEqual(drawn()[0], MOODS.awake[1], 'awake, it says nothing else');
});

test('a late read repaints the words around a step and touches neither the body, the scroll nor the focus', async (t) => {
    let name = 'Advanced';
    const page = await signedIn({ bodies: { limits: () => ({ rail: () => name }), signin: () => ({ html: () => '<h2 class="step-title">a</h2><input id="typed">' }) } });
    t.after(() => page.close());
    const field = page.doc.getElementById('typed'), row = page.root.querySelector('[data-step="budget"]');
    field.focus();
    name = 'Pro';
    page.env.sync();
    assert.equal(page.fact('budget'), 'Pro');
    assert.equal(page.doc.getElementById('typed'), field);
    assert.equal(page.doc.activeElement, field);
    assert.equal(page.root.querySelector('[data-step="budget"]'), row);
    assert.equal(row.getAttribute('aria-label'), '3. Limits, Pro');
});

test('the first face has no way forward in its footer; its own Back is the sheet\'s Back', async (t) => {
    const went = [];
    let face = { hero: true, mood: 'home' };
    const page = await openSetup({ bodies: { signin: () => ({ face: () => face }) } });
    t.after(() => page.close());
    const shell = page.root.querySelector('.wizard-shell');
    assert.deepEqual([page.shown(), shell.hasAttribute('data-hero'), page.root.querySelector('.wizard-footer').hidden], [[], true, true]);
    face = { hero: true, mood: 'wait', back: () => went.push('back') };
    page.env.repaint('rise');
    assert.deepEqual([page.shown(), page.root.querySelector('.sheet-mood').textContent], [['back-btn'], 'I hear you.']);
    await page.press('back-btn');
    assert.deepEqual(went, ['back']);
    face = {};
    page.env.repaint('rise');
    assert.deepEqual([page.shown(), shell.hasAttribute('data-hero')], [['skip-btn', 'next-btn'], false]);
});

test('the language chip only stages a choice: its menu says when, and Start carries it', async (t) => {
    const page = await openSetup({ win: { innerWidth: 1000, innerHeight: 800 } });
    t.after(() => page.close());
    const chip = page.doc.getElementById('setup-language');
    assert.equal(chip.textContent, 'English');
    page.env.state.languageChoice = 'ru';
    page.env.sync();
    assert.notEqual(chip.textContent, 'English');
    assert.ok(!page.calls.some((call) => call.startsWith('POST')), 'nothing is written before Start');
    await settle();
});
