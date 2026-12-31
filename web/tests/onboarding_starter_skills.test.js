// The Skills step of first-run setup (owner 2026-11-21): every skill in sight with its box, ticks = the maintainer's
// recommended marks, built-ins first and those that need a key last, the rows arriving once per entry, one line under
// the list that says what a row does or how the catalog's skills install, Review's rows back to the step, and one
// payload the atomic Finish carries: nothing when the list could not be read or the step is not offered.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

import { createStarterSkillsStep, installWords, needsText, normalizeStarterGroups, starterDraftHasKey } from '../modules/onboarding_starter_skills.js';
import { checkIdentity, normalizeConnection, pairingCode } from '../modules/onboarding_connection_card.js';
import { qrSvg } from '../modules/qr_svg.js';
import { applyPayload, setMissTransport } from '../modules/i18n.js';
import { Element, installCardDom } from './helpers/card_dom.js';
import { overlaid } from './helpers/overlay_page.js';

// The vendored encoder as a page loads it: a classic script that defines the global `qrcodegen`.
vm.runInThisContext(readFileSync(new URL('../vendor/qrcodegen/qrcodegen.js', import.meta.url), 'utf8'));

const STARTER = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/onboarding_starter_skills.json', import.meta.url), 'utf8'));

function fakeHost(view = 'step') {
    const handlers = {};
    const count = { textContent: '' };
    return {
        isConnected: true, innerHTML: '', handlers, count, dataset: { starterSkills: view },
        addEventListener(type, fn) { handlers[type] = fn; },
        removeEventListener(type) { delete handlers[type]; },
        querySelector(selector) { return selector === '.skills-starter-count' ? count : null; },
    };
}
const target = (attrs) => ({ closest: (selector) => {
    const key = Object.keys(attrs).find((name) => selector.includes(name));
    return key ? attrs[key] : null;
} });
const text = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
const rowOf = (html, id) => (html.split('<label ').find((part) => part.includes(`data-starter-skill="${id}"`)) || '').split('</label>')[0];

test('built-ins lead as their own group; the host’s category order stays', () => {
    const lifted = normalizeStarterGroups([
        { category: 'messaging', label: 'Messaging', items: [{ id: 'builtin/telegram', name: 'telegram', builtin: true }, { id: 'h/x', name: 'x' }] },
        { category: 'computer', label: 'Computer control', items: [{ id: 'builtin/ucu', name: 'unix_computer_use', builtin: true }] },
    ]);
    assert.deepEqual(lifted.map((group) => [group.label, group.items.map((item) => item.name)]), [
        ['Built in', ['telegram', 'unix_computer_use']],
        ['Messaging', ['x']],
    ]);
    // The host's answer groups built-ins inside their categories; the step lifts them into one group first.
    assert.deepEqual(normalizeStarterGroups(STARTER.groups).map((group) => group.label), [
        'Built in', 'Messaging', 'Documents', 'Search & research', 'About Ouroboros', 'Writing & review']);
    assert.deepEqual(normalizeStarterGroups(null), []);
});

test('the prerequisite is the catalog’s own words; without them, the settings the skill reads in words', () => {
    assert.equal(needsText({ needs: 'Needs a Telegram bot token', needs_keys: ['TELEGRAM_BOT_TOKEN'] }), 'Needs a Telegram bot token');
    assert.equal(needsText({ needs: '', needs_keys: ['KEENABLE_API_KEY'] }), '', 'a blank one says the key is optional');
    assert.equal(needsText({ needs: null, needs_keys: ['KEENABLE_API_KEY'] }), 'Uses your Keenable API key');
    assert.equal(needsText({ needs_keys: ['OPENROUTER_API_KEY'] }, { OPENROUTER_API_KEY: 'OpenRouter API Key' }), 'Uses your OpenRouter API Key');
    assert.equal(needsText({ needs_keys: ['SLACK_BOT_TOKEN', 'SLACK_APP_TOKEN'] }), 'Uses your Slack bot token and 1 more setting');
    assert.equal(needsText({ needs_keys: ['A_B', 'C', 'D'] }), 'Uses your A b and 2 more settings');
    assert.equal(needsText({ needs_keys: [] }), '');
});

test('the step: the contract’s title over one list of names, each with what it does and lacks in its accessible text', async () => {
    const step = createStarterSkillsStep({ read: async () => STARTER });
    assert.match(step.html({ title: 'What I start with', copy: 'Connect your phone, and untick what you don’t need.' }),
        /<h2 class="step-title">What I start with<\/h2>[\s\S]*<p class="step-copy"[^>]*>Untick what you don’t need\.<\/p>[\s\S]*data-starter-skills="step"/, 'no phone is promised where no card is offered');
    await step.loading;
    const host = fakeHost();
    step.mount(host);
    const html = host.innerHTML;
    assert.match(text(html), /^Skills 6 of 10 on Tick all · Untick all Built in unix_computer_use /);
    assert.equal(step.rail(), '6 of 10 on');
    // A group's head is its name; categories of one skill stand together as «More»; those that lack something close the list.
    assert.deepEqual((html.match(/<h3 style[^>]*>[^<]*<\/h3>/g) || []).map((head) => text(head)), ['Built in', 'Documents', 'Search &amp; research', 'More', 'Need a key or an account']);
    // The catalog's words translate; a slug and an author's description keep their own.
    assert.match(rowOf(html, 'builtin/telegram'), /<strong>Telegram<\/strong>\s*<span class="skills-starter-pitch">Chat with Ouroboros from your phone<\/span>\s*<span class="skills-starter-needs">Needs a Telegram bot token<\/span>/);
    assert.match(rowOf(html, 'builtin/unix_computer_use'), /<strong data-i18n-authored>unix_computer_use<\/strong>[\s\S]*<span class="skills-starter-pitch" data-i18n-authored>Desktop control: screenshots/);
    assert.doesNotMatch(rowOf(html, 'ouroboros/keenable'), /skills-starter-needs/, 'its key is optional: no word of it');
    assert.match(rowOf(html, 'ouroboros/slack-bridge'), /<span class="skills-starter-needs" data-i18n-authored>Uses your Slack bot token and 1 more setting<\/span>/);
    assert.match(rowOf(html, 'ouroboros/duckduckgo'), /^class="skills-starter-skill"[\s\S]*data-starter-item="ouroboros\/duckduckgo" checked/);
    // Inside a group the recommended ones lead.
    const order = [...html.matchAll(/data-starter-skill="([^"]+)"/g)].map((match) => match[1]);
    assert.deepEqual(order, ['builtin/unix_computer_use', 'ouroboros/pdf_tools', 'ouroboros/word_tools', 'ouroboros/duckduckgo', 'ouroboros/keenable', 'ouroboros/anti-slop', 'ouroboros/memory-atlas',
        'builtin/telegram', 'ouroboros/perplexity', 'ouroboros/slack-bridge']);
    assert.match(text(html), /Official ones install at once, the community’s after a review\.$/);
    assert.deepEqual(step.payload(), { starter_skills: ['builtin/telegram', 'ouroboros/pdf_tools', 'ouroboros/word_tools', 'ouroboros/duckduckgo', 'ouroboros/memory-atlas', 'ouroboros/anti-slop'] },
        'no source is confirmed that nobody chose here');
});

test('how the catalog’s skills install is said as the sources stand now', () => {
    const row = (part, trust, name = part) => ({ id: name, name, part, trust });
    assert.equal(installWords([row('official', 'trusted'), row('community', 'trusted')]), 'Official ones and the community’s install at once.');
    assert.equal(installWords([row('official', 'review'), row('community', 'review'), row('', 'review', 'Quill')]), 'Official ones, the community’s and those from Quill install after a review.');
    assert.equal(installWords([]), '');
});

test('Tick all, Untick all (an explicit empty choice) and one box; the wizard hears of each', async () => {
    let edits = 0;
    const step = createStarterSkillsStep({ read: async () => STARTER, edited: () => { edits += 1; } });
    await step.loading;
    const host = fakeHost();
    step.mount(host);
    host.handlers.click({ target: target({ '[data-starter-all]': { dataset: { starterAll: '0' } } }) });
    assert.deepEqual(step.payload().starter_skills, []);
    assert.match(text(host.innerHTML), /^Skills 0 of 10 on/);
    host.handlers.click({ target: target({ '[data-starter-all]': { dataset: { starterAll: '1' } } }) });
    assert.equal(step.payload().starter_skills.length, 10);
    const box = { checked: false, dataset: { starterItem: 'ouroboros/keenable' }, closest: () => null };
    host.handlers.change({ target: { closest: (sel) => (sel === '[data-starter-item]' ? box : null) } });
    assert.ok(!step.payload().starter_skills.includes('ouroboros/keenable'));
    assert.equal(host.count.textContent, '9 of 10 on', 'the count changes in place');
    assert.deepEqual([edits, step.rail()], [3, '9 of 10 on']);
});

test('Review’s row says how many are on, and its Change returns to the step', async () => {
    let opened = 0;
    const step = createStarterSkillsStep({ read: async () => STARTER, open: () => { opened += 1; } });
    await step.loading;
    const row = fakeHost('row');
    step.mount(row);
    assert.equal(text(row.innerHTML), 'Skills 6 of 10 on Change');
    assert.doesNotMatch(row.innerHTML, /data-starter-skill/);
    row.handlers.click({ target: target({ '[data-starter-change]': {} }) });
    assert.equal(opened, 1);
    const host = fakeHost();
    step.mount(host);
    host.handlers.click({ target: target({ '[data-starter-all]': { dataset: { starterAll: '0' } } }) });
    step.mount(fakeHost('row'));
    assert.deepEqual(step.payload().starter_skills, [], 'the cleared ticks survive the walk to Review');
});

test('the rows arrive once per entry: never on a re-render or a refresh, again after leaving and coming back', async () => {
    const step = createStarterSkillsStep({ read: async () => STARTER });
    await step.loading;
    const first = fakeHost();
    step.mount(first);
    assert.match(first.innerHTML, /<div class="skills-starter-list" data-arrive>/);
    assert.match(rowOf(first.innerHTML, 'ouroboros/slack-bridge'), /style="--arrive: 9"/);
    assert.match(first.innerHTML, /<h3 style="--arrive: 1">Documents/, 'a group head arrives before its rows');
    const rerendered = fakeHost();  // the wizard re-renders the step it is on: a new node, the same entry
    step.mount(rerendered);
    assert.match(rerendered.innerHTML, /<div class="skills-starter-list">/);
    rerendered.handlers.click({ target: target({ '[data-starter-all]': { dataset: { starterAll: '1' } } }) });
    assert.doesNotMatch(rerendered.innerHTML, /data-arrive/, 'a repaint never replays it');
    step.mount(fakeHost('row'));  // Summary
    const again = fakeHost();
    step.mount(again);
    assert.match(again.innerHTML, /data-arrive/, 'entering the step again plays it again');
    const capped = createStarterSkillsStep({ read: async () => ({ ...STARTER, groups: [{ category: 'x', label: 'X',
        items: Array.from({ length: 30 }, (_, index) => ({ id: `h/s${index}`, name: `s${index}`, recommended: true })) }] }) });
    await capped.loading;
    const many = fakeHost();
    capped.mount(many);
    assert.equal(Math.max(...[...many.innerHTML.matchAll(/--arrive: (\d+)/g)].map((match) => Number(match[1]))), 12,
        'from the twelfth row on they arrive together');
});

test('an unreadable list leaves the host defaults and says so; the Finish payload adds nothing', async () => {
    const step = createStarterSkillsStep({ read: async () => { throw new Error('offline'); } });
    await step.loading;
    const host = fakeHost();
    step.mount(host);
    assert.match(text(host.innerHTML), /^The list couldn’t be read \(offline\)\. Ouroboros installs the recommended skills after it starts\. Manage them in Extensions › Skills\.$/);
    assert.doesNotMatch(host.innerHTML, /data-arrive/);
    const row = fakeHost('row');
    step.mount(row);
    assert.match(text(row.innerHTML), /^Skills The recommended set The list couldn’t be read \(offline\).* Change$/);
    assert.deepEqual(step.payload(), {});
    const empty = createStarterSkillsStep({ read: async () => ({}) });
    await empty.loading;
    assert.deepEqual(empty.payload(), {});
});

test('a step the server does not offer shows no ticks; Review says where skills change, and Finish hears nothing', async () => {
    const step = createStarterSkillsStep({ offered: false, read: async () => withCard() });
    await step.loading;
    assert.equal(step.offered(), false);
    const stepHost = fakeHost('step');
    step.mount(stepHost);
    assert.equal(stepHost.innerHTML, '', 'no step, so no tick Finish would ignore');
    const row = fakeHost('row');
    step.mount(row);
    assert.equal(text(row.innerHTML), 'Skills As they are now Add or remove them in Extensions › Skills.', 'and no card to connect');
    assert.deepEqual(step.payload(), {});
});

function pollingStep(read, draftHasKey) {
    let time = 0;
    let id = 0;
    const timers = new Map();
    const step = createStarterSkillsStep({ read, draftHasKey, now: () => time,
        setTimer(fn, ms) { timers.set(++id, { fn, ms }); return id; }, clearTimer(key) { timers.delete(key); } });
    return { step, timers, advance(ms) { time += ms; }, async tick() {
        const [key, timer] = [...timers][0];
        timers.delete(key);
        assert.equal(timer.ms, 3000);
        time += timer.ms;
        await timer.fn();
    } };
}
const freshOffer = () => ({ ...structuredClone(STARTER),
    groups: STARTER.groups.map((group) => ({ ...group, items: group.items.filter((item) => item.builtin) })).filter((group) => group.items.length),
    sources: STARTER.sources.map((source) => ({ ...source, state: source.kind === 'hub' ? 'reading' : source.state })),
});

// The row's own notice, when it has one, is a node the change handler may remove: the ids whose notice went.
function changeBox(host, id, checked) {
    const removed = [];
    const notice = { remove: () => removed.push(id) };
    const row = { classList: { toggle() {} }, querySelector: (selector) => (selector === '[data-starter-recheck]' ? notice : null) };
    const box = { checked, dataset: { starterItem: id }, closest: () => row };
    host.handlers.change({ target: { closest: () => box } });
    return removed;
}

test('fresh-root polling merges recommended additions, preserves edits, and stops once ready', async () => {
    let calls = 0;
    const poll = pollingStep(async () => ++calls === 1 ? freshOffer() : STARTER);
    await poll.step.loading;
    const host = fakeHost();
    poll.step.mount(host);
    assert.match(text(host.innerHTML), /Reading the Ouroboros hub…/);
    assert.match(text(host.innerHTML), /installs the default starter list once it can read the hub/);
    assert.equal('starter_skills' in poll.step.payload(), false, 'untouched incomplete offer leaves defaults to the host');
    changeBox(host, 'builtin/telegram', false);
    changeBox(host, 'builtin/unix_computer_use', true);
    assert.deepEqual(poll.step.payload().starter_skills, ['builtin/unix_computer_use']);
    await poll.tick();
    assert.equal(calls, 2);
    assert.equal(poll.timers.size, 0);
    assert.deepEqual(poll.step.payload().starter_skills, ['builtin/unix_computer_use', 'ouroboros/pdf_tools', 'ouroboros/word_tools', 'ouroboros/duckduckgo', 'ouroboros/memory-atlas', 'ouroboros/anti-slop']);
    assert.doesNotMatch(text(host.innerHTML), /Reading the Ouroboros hub|default starter list/);
    assert.doesNotMatch(host.innerHTML, /data-arrive/, 'the rows the hub brings join without a second entrance');
});

test('a read that changes nothing rewrites nothing', async () => {
    const poll = pollingStep(async () => freshOffer());
    await poll.step.loading;
    const host = fakeHost();
    poll.step.mount(host);
    const painted = host.innerHTML;
    host.innerHTML = 'kept';  // a stand-in for the live nodes a rewrite would replace
    await poll.tick();
    assert.equal(host.innerHTML, 'kept');
    assert.match(painted, /data-arrive/);
});

test('an untouched draft voice default follows Accounts, but late lists keep explicit ticks', async () => {
    const id = 'builtin/test_voice';
    const voice = { id, name: 'Test voice', builtin: true, recommended: false, default_with_keys: { TEST_VOICE_KEY: false } };
    const untilHub = freshOffer();
    untilHub.groups[0].items.push(voice);
    const ready = structuredClone(STARTER);
    ready.groups[0].items.push(voice);
    let calls = 0, typed = false;
    const poll = pollingStep(async () => ++calls === 1 ? untilHub : ready, () => typed);
    await poll.step.loading;
    let host = fakeHost();
    poll.step.mount(host);
    assert.doesNotMatch(rowOf(host.innerHTML, id), / checked/);
    assert.equal('starter_skills' in poll.step.payload(), false, 'untouched incomplete list leaves defaults to the host');
    poll.step.mount(null);  // Back to Accounts, supply the key, return to Skills
    typed = true;
    host = fakeHost();
    poll.step.mount(host);
    assert.match(rowOf(host.innerHTML, id), / checked/);
    changeBox(host, id, false);
    await poll.tick();
    assert.ok(!poll.step.payload().starter_skills.includes(id), 'the manually cleared checkbox survives the refresh');
    assert.ok(poll.step.payload().starter_skills.includes('ouroboros/duckduckgo'), 'other late recommended rows still join');
    changeBox(host, id, true);
    typed = false;
    poll.step.mount(fakeHost());
    assert.ok(poll.step.payload().starter_skills.includes(id), 'a manual tick survives clearing the key');
});

test('the OpenAI voice checkbox follows matching saved or newly entered key presence', async () => {
    const id = 'builtin/openai_realtime', key = 'OPENAI_API_KEY', marker = '***set***';
    const fields = [{ settingKey: key, stateKey: 'openaiKey' }];
    const dedicated = { compatibleBaseUrl: 'https://dedicated.example.invalid/v1' };
    const legacy = { legacyCompatibleBaseUrl: 'https://legacy.example.invalid/v1' };
    const cases = [
        ['unavailable draft field keeps the saved fact', {}, true, true],
        ['configured marker keeps a matching saved key', { openaiKey: marker }, true, true],
        ['an eight-character mask keeps the saved fact', { openaiKey: 'abcdefgh...' }, false, false],
        ['a four-character prefix is a literal key', { openaiKey: 'abcd...' }, false, true],
        ['blank draft clears a saved key', { openaiKey: ' ' }, true, false],
        ['a direct draft key can coexist with a compatible connection', { ...dedicated, openaiKey: 'fixture-key' }, false, true],
        ['a legacy address keeps the OpenAI voice default off', { ...legacy, openaiKey: 'fixture-key' }, false, false],
        ['the dedicated address does not erase legacy ownership', { ...dedicated, ...legacy, openaiKey: 'fixture-key' }, false, false],
    ];
    for (const [label, draft, saved, expected] of cases) {
        const voice = { id, name: 'OpenAI voice', builtin: true, recommended: saved, default_with_keys: { [key]: saved } };
        const step = createStarterSkillsStep({
            read: async () => ({ groups: [{ category: 'builtin', items: [voice] }] }),
            draftHasKey: (settingKey) => starterDraftHasKey(settingKey, draft, fields, marker),
        });
        await step.loading;
        const host = fakeHost();
        step.mount(host);
        assert.equal(rowOf(host.innerHTML, id).includes(' checked'), expected, label);
        assert.deepEqual(step.payload().starter_skills, expected ? [id] : [], label);
    }
});

test('an unconfirmed voice declaration stays unticked even with a draft key', async () => {
    const id = 'ouroboros/fixture-voice';
    const before = freshOffer(), after = structuredClone(STARTER);
    before.groups[0].items.push({ id, name: 'Fixture voice', recommended: true, default_with_keys: { TEST_VOICE_KEY: true } });
    after.groups[0].items.push({ id, name: 'Fixture voice', recommended: false, default_with_keys: {} });
    let calls = 0;
    const poll = pollingStep(async () => ++calls === 1 ? before : after, () => true);
    await poll.step.loading;
    const host = fakeHost();
    poll.step.mount(host);
    assert.ok(poll.step.snapshot().ticked.includes(id));
    await poll.tick();
    assert.ok(!poll.step.payload().starter_skills.includes(id));
    changeBox(host, id, true);
    poll.step.mount(fakeHost());
    assert.ok(poll.step.payload().starter_skills.includes(id), 'an unsupported default does not block a manual tick');
});

test('Untick all also leaves newly discovered recommended rows unticked', async () => {
    let calls = 0;
    const poll = pollingStep(async () => ++calls === 1 ? freshOffer() : STARTER);
    await poll.step.loading;
    const host = fakeHost();
    poll.step.mount(host);
    host.handlers.click({ target: target({ '[data-starter-all]': { dataset: { starterAll: '0' } } }) });
    assert.deepEqual(poll.step.payload().starter_skills, []);
    await poll.tick();
    assert.deepEqual(poll.step.payload().starter_skills, []);
});

test('polling is bounded to three minutes and an untouched failed hub still leaves the default payload', async () => {
    let calls = 0;
    const poll = pollingStep(async () => { calls += 1; return freshOffer(); });
    await poll.step.loading;
    poll.step.mount(fakeHost());
    while (poll.timers.size) await poll.tick();
    assert.equal(calls, 61, 'one initial read and at most sixty three-second polls');
    assert.equal('starter_skills' in poll.step.payload(), false);
    const failed = freshOffer();
    failed.sources.forEach((source) => { if (source.kind === 'hub') source.state = 'error'; });
    const offline = pollingStep(async () => failed);
    await offline.step.loading;
    assert.equal(offline.timers.size, 0);
    assert.equal('starter_skills' in offline.step.payload(), false);
});

test('destroy cancels polling and ignores an in-flight answer', async () => {
    let resolve;
    let calls = 0;
    const poll = pollingStep(() => ++calls === 1 ? freshOffer() : new Promise((done) => { resolve = done; }));
    await poll.step.loading;
    poll.step.mount(fakeHost());
    const pending = poll.tick();
    poll.step.destroy();
    resolve(STARTER);
    await pending;
    assert.equal(poll.step.snapshot().groups.flatMap((group) => group.items).length, 2);
    assert.equal(poll.timers.size, 0);
    const mounted = pollingStep(async () => freshOffer());
    await mounted.step.loading;
    mounted.step.mount(fakeHost());
    mounted.step.destroy();
    assert.equal(mounted.timers.size, 0);
});

test('the polling window starts when the step (or Summary) first shows after a long setup and does not reset', async () => {
    let calls = 0;
    const poll = pollingStep(async () => { calls += 1; return freshOffer(); });
    await poll.step.loading;
    assert.equal(calls, 1, 'the initial offer can be prefetched');
    assert.equal(poll.timers.size, 0, 'earlier wizard steps do not spend the polling window');
    poll.advance(300_000);
    poll.step.mount(fakeHost());
    assert.equal(poll.timers.size, 1, 'the step starts polling even after five minutes in setup');
    await poll.tick();
    assert.equal(calls, 2);
    poll.step.mount(fakeHost('row'));
    assert.equal(poll.timers.size, 1, 'Summary does not add a poller');
    while (poll.timers.size) await poll.tick();
    assert.equal(calls, 61, 'three minutes are measured from first mount');
    poll.step.mount(fakeHost());
    assert.equal(poll.timers.size, 0, 'remounting does not renew the bounded window');
    poll.step.destroy();
});

// A skill's declared connection card (the agreed manifest shape, with the skill's own words) on its starter item.
const CARD = {
    skill: 'telegram', token: 'botToken',
    pairing: { link: 'https://t.me/{username}?start={code}', hint: 'Scan it with your phone’s camera, then press Start in Telegram.',
        note: 'You can finish setup now; the bot answers once Ouroboros starts.' },
    title: 'Phone via Telegram', pitch: 'Write to Ouroboros and get its results on your phone',
    steps: [{ text: 'Open @BotFather in Telegram', link: 'https://t.me/BotFather', action: 'Open @BotFather' }, { text: 'Send /newbot' },
        { text: 'Choose a name, then a username ending in “bot”' }, { text: 'BotFather replies with a token: paste it here and press Check' }],
    options: [{ key: 'TELEGRAM_NOTIFY_TASKS', label: 'Send results and errors of work here', on: 'on', off: 'off', new_connection: true,
        store: 'skill_settings', route: 'settings/save' }],
};
const TOKEN = '123456789:AAF-secret-token-value';
function withCard(declaration = CARD) {
    const answer = structuredClone(STARTER);
    answer.groups.flatMap((group) => group.items).find((item) => item.id === 'builtin/telegram').connection = declaration;
    return answer;
}
const settle = () => new Promise((done) => setTimeout(done, 0));
async function cardStep(answer, check) {
    const checks = [];
    const step = createStarterSkillsStep({ read: async () => answer, card: { random: (bytes) => bytes.fill(7), encoder: async () => globalThis.qrcodegen,
        check: async (skill, token) => { checks.push([skill, token]); return check(token); } } });
    await step.loading;
    const host = fakeHost();
    step.mount(host);
    return { step, host, checks };
}
const paste = (host, value) => host.handlers.input({ target: target({ '[data-connection-token]': { value } }), inputType: 'insertFromPaste' });
const cardOf = (html) => html.split(/<div class="(?:skills-starter-bar|sheet-row skills-starter-fold)">/)[0];

test('a declared connection card leads the step as one row with Connect; its skill leaves its group, not the count', async () => {
    const { host } = await cardStep(withCard(), () => ({ status: 'ok', username: 'my_ouro_bot' }));
    const card = cardOf(host.innerHTML);
    assert.match(text(card), /^Phone via Telegram Write to Ouroboros and get its results on your phone Connect$/);
    assert.match(card, /class="skills-connection" data-connection="telegram" style="--arrive: 0"/);
    assert.match(card, /data-starter-item="builtin\/telegram" checked/, 'its box is the skill’s starter tick');
    assert.match(text(host.innerHTML), /Skills 6 of 10 on Tick all · Untick all Built in unix_computer_use .* Documents /);
    assert.equal((host.innerHTML.match(/data-starter-skill="builtin\/telegram"/g) || []).length, 1);
    // Without a declaration, or with one the card cannot show, the skill stays a row of the list.
    for (const broken of [undefined, { ...CARD, pairing: { ...CARD.pairing, link: 'https://t.me/bot' } }, { ...CARD, token: '' }]) {
        const plain = await cardStep(broken ? withCard(broken) : STARTER, () => ({ status: 'ok', username: 'x' }));
        assert.doesNotMatch(plain.host.innerHTML, /skills-connection/);
        assert.match(text(plain.host.innerHTML), /Need a key or an account .*Telegram /);
    }
    assert.equal(normalizeConnection({ ...CARD, pairing: { ...CARD.pairing, link: 'http://t.me/{username}?start={code}' } }), null, 'https only');
});

test('Connect opens the skill’s steps and its token field; a checked token shows the QR of the link with a code made here', async () => {
    const { step, host, checks } = await cardStep(withCard(), () => ({ status: 'ok', username: 'my_ouro_bot' }));
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    const code = step.snapshot().connection.code;
    assert.equal(code, pairingCode((bytes) => bytes.fill(7)));
    assert.match(code, /^[A-Za-z0-9_-]{32}$/, 'as the skill mints one: 24 random bytes');
    let card = cardOf(host.innerHTML);
    assert.match(text(card), /Phone via Telegram .* Hide Open @BotFather in Telegram Open @BotFather Send \/newbot Choose a name, then a username ending in “bot” BotFather replies with a token: paste it here and press Check Bot token Check$/);
    // The field stands under the skill's last step, which says what to paste; its own name is read out, not shown.
    assert.match(card, /<li class="skills-connection-token"><span>BotFather replies with a token: paste it here and press Check<\/span><label for="connection-telegram-token" class="skills-starter-sr">Bot token<\/label>/);
    assert.match(card, /href="https:\/\/t\.me\/BotFather" target="_blank" rel="noopener noreferrer"/);
    assert.match(card, /type="password" autocomplete="off" spellcheck="false" placeholder="Bot token" data-connection-token/);
    assert.doesNotMatch(card, /<svg|data-connection-account/, 'no QR before a token is checked');
    paste(host, TOKEN);
    await settle();
    assert.deepEqual(checks, [['telegram', TOKEN]]);
    card = cardOf(host.innerHTML);
    const link = `https://t.me/my_ouro_bot?start=${code}`;
    assert.ok(card.includes(qrSvg(link, { label: 'QR code for @my_ouro_bot' })), 'the QR is the link with this card’s code');
    assert.match(text(card), /@my_ouro_bot Open @my_ouro_bot Scan it with your phone’s camera, then press Start in Telegram\. You can finish setup now; the bot answers once Ouroboros starts\. On this device\? Open @my_ouro_bot Send results and errors of work here$/);
    assert.match(card, new RegExp(`href="${link.replace(/[.?]/g, '\\$&')}" target="_blank" rel="noopener noreferrer" data-connection-link`));
    // On the phone itself the QR, its scan hint and «On this device?» step aside and the link alone stays (owner, 27.11).
    assert.match(card, /<span data-connection-qr-hint>Scan it with your phone’s camera/);
    assert.match(card, /<span data-connection-this-device>On this device\? </);
    const css = readFileSync(new URL('../onboarding_steps.css', import.meta.url), 'utf8');
    assert.match(css, /@media \(pointer: coarse\) \{\s*@container setup \(max-width: 719px\) \{\s*\.skills-connection-qr, \[data-connection-qr-hint\], \[data-connection-this-device\] \{ display: none; \}\s*\.skills-connection-facts \.skills-connection-go \{ display: inline-flex; \}/);
    assert.match(css, /@media \(pointer: coarse\) and \(max-height: 30rem\) \{[^{}]*\n\s*\.skills-connection-qr, \[data-connection-qr-hint\], \[data-connection-this-device\] \{ display: none; \}/,
        'the same phone turned sideways keeps the link alone');
    assert.match(card, /data-connection-option="TELEGRAM_NOTIFY_TASKS" checked/, 'on for a new connection');
    assert.equal(card.split(TOKEN).length - 1, 1, 'the token is the field’s own value only: never in the QR or a link');
    // The code is made once: hiding and opening again, or checking again, keeps it.
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    assert.match(text(cardOf(host.innerHTML)), /^Phone via Telegram @my_ouro_bot · connects when I start Show$/);
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    host.handlers.click({ target: target({ '[data-connection-check]': {} }) });
    await settle();
    assert.equal(step.snapshot().connection.code, code);
    assert.equal(checks.length, 1, 'a settled answer for this token is not asked again');
    // Its values ride the one completion apart from the settings, the option as the box says.
    host.handlers.change({ target: target({ '[data-connection-option]': { checked: false, dataset: { connectionOption: 'TELEGRAM_NOTIFY_TASKS' } } }) });
    const payload = step.payload();
    assert.deepEqual(payload.connections, { telegram: { fields: { botToken: TOKEN }, code, options: { TELEGRAM_NOTIFY_TASKS: 'off' } } });
    assert.ok(!Object.keys(payload).some((key) => key.startsWith('TELEGRAM_')), 'nothing of the card in the settings part');
    const row = fakeHost('row');
    step.mount(row);
    assert.match(text(row.innerHTML), /^Skills 6 of 10 on Change Telegram @my_ouro_bot connects when I start Change$/);
    // Unticked, the skill is not installed and its card sends nothing.
    step.mount(host);
    host.handlers.change({ target: { closest: (selector) => (selector === '[data-starter-item]' ? { checked: false, dataset: { starterItem: 'builtin/telegram' } } : null) } });
    assert.equal(step.payload().connections, undefined);
});

test('looking at an unticked connection from Review connects nothing; Connect and the box do', async () => {
    const { step, host } = await cardStep(withCard(), () => ({ status: 'ok', username: 'my_ouro_bot' }));
    const press = (attrs) => host.handlers.click({ target: target(attrs) });
    const box = (checked) => host.handlers.change({ target: { closest: (selector) => (selector === '[data-starter-item]' ? { checked, dataset: { starterItem: 'builtin/telegram' }, closest: () => null } : null) } });
    press({ '[data-connection-toggle]': {} });
    paste(host, TOKEN);
    await settle();
    press({ '[data-connection-toggle]': {} });
    press({ '[data-starter-all]': { dataset: { starterAll: '0' } } });
    assert.match(text(cardOf(host.innerHTML)), /^Phone via Telegram (?!@).* Connect$/, 'nothing says that it connects');
    const row = fakeHost('row');
    step.mount(row);
    assert.match(text(row.innerHTML), /Telegram Not connected Change$/);
    row.handlers.click({ target: target({ '[data-starter-change]': { dataset: { starterChange: 'card' } } }) });
    step.mount(host);
    assert.deepEqual([step.snapshot().ticked, step.payload().starter_skills, step.payload().connections], [[], [], undefined]);
    press({ '[data-connection-toggle]': {} });
    assert.deepEqual([step.payload().starter_skills, Object.keys(step.payload().connections)], [['builtin/telegram'], ['telegram']], 'Connect is the person’s word');
    box(false);
    assert.match(text(cardOf(host.innerHTML)), /Tick the box above to connect it\./);
    assert.doesNotMatch(text(cardOf(host.innerHTML)), /connects when I start|answers once/);
    box(true);
    assert.match(text(cardOf(host.innerHTML)), /answers once Ouroboros starts/);
});

test('each failure says only its own cause and never blocks; a token the service refused is not sent', async () => {
    const words = {};
    for (const answer of [{ status: 'refused' }, { status: 'unreachable' }, { status: 'unavailable', reason: 'HTTP 404' }]) {
        const { step, host } = await cardStep(withCard(), () => answer);
        host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        paste(host, TOKEN);
        await settle();
        words[answer.status] = text(cardOf(host.innerHTML)).replace(/^.* Check /, '');
        assert.doesNotMatch(host.innerHTML, /<svg|data-connection-option/, 'no QR, and no options without it');
        // No QR was drawn, so no code is armed: the token alone rides the completion (the service's refusal: nothing).
        assert.deepEqual(step.payload().connections, answer.status === 'refused' ? undefined : { telegram: { fields: { botToken: TOKEN } } });
    }
    assert.match(words.refused, /^Telegram did not accept this token\. Copy it again\.$/);
    assert.match(words.unreachable, /^Could not reach Telegram from here, so there is no QR code\. The token is still saved when I start\.$/);
    assert.match(words.unavailable, /^The token could not be checked \(HTTP 404\), so there is no QR code\. The token is still saved when I start\.$/);
    assert.doesNotMatch(words.refused, /reach|checked/);
    assert.doesNotMatch(words.unreachable, /accept/);
});

test('a code is armed only with the QR that shows it: none while the check runs, never ran or failed', async () => {
    let answer = null;
    const { step, host, checks } = await cardStep(withCard(), () => new Promise((done) => { answer = done; }));
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    host.handlers.input({ target: target({ '[data-connection-token]': { value: TOKEN } }), inputType: 'insertText' });
    assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: TOKEN } } }, 'typed, never checked: the token alone');
    host.handlers.click({ target: target({ '[data-connection-check]': {} }) });
    assert.equal(checks.length, 1);
    assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: TOKEN } } }, 'still checking: the token alone');
    answer({ status: 'ok', username: 'my_ouro_bot' });
    await settle();
    assert.match(host.innerHTML, /<svg/);
    const { code } = step.snapshot().connection;
    assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: TOKEN }, code, options: { TELEGRAM_NOTIFY_TASKS: 'on' } } },
        'the QR drawn: its code and the options ride with the token');
});

test('a code rides only with a QR the page painted: a check answering once the card is hidden or the step left arms none', async () => {
    for (const away of ['hide', 'leave']) {
        let answer = null;
        const { step, host } = await cardStep(withCard(), () => new Promise((done) => { answer = done; }));
        const row = fakeHost('row');
        host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        paste(host, TOKEN);  // the check starts at once
        if (away === 'hide') host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        else step.mount(row);  // Continue, before the answer
        answer({ status: 'ok', username: 'my_ouro_bot' });
        await settle();
        assert.doesNotMatch(host.innerHTML + row.innerHTML, /skills-connection-qr|data-connection-link/, `${away}: nothing was painted`);
        assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: TOKEN } } }, `${away}: the token alone`);
        if (away === 'hide') assert.match(text(cardOf(host.innerHTML)), /^Phone via Telegram Token checked · QR not shown yet Change$/);
        step.mount(row);
        assert.match(text(row.innerHTML), /Telegram Token checked Its QR code was not shown yet Change$/, `${away}: no account named`);
        // Back on the step, opening the card paints the QR: its code rides now, and leaving the step again keeps it.
        step.mount(host);
        if (away === 'hide' || !host.innerHTML.includes('data-connection-link')) host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        assert.match(host.innerHTML, /data-connection-link/, `${away}: the QR painted`);
        const { code } = step.snapshot().connection;
        step.mount(row);
        assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: TOKEN }, code, options: { TELEGRAM_NOTIFY_TASKS: 'on' } } });
        assert.match(text(row.innerHTML), /Telegram @my_ouro_bot connects when I start Change$/);
    }
});

test('a changed draft takes the shown check of the one before off the page at once, the field kept; going back shows it again', async () => {
    const { step, host } = await cardStep(withCard(), () => ({ status: 'ok', username: 'former_bot' }));
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    paste(host, TOKEN);
    await settle();
    assert.match(host.innerHTML, /data-connection-link/);
    let html = host.innerHTML;
    let writes = 0;
    Object.defineProperty(host, 'innerHTML', { get: () => html, set(value) { writes += 1; html = value; } });
    const removed = [];
    const typed = (value) => {
        const node = { querySelectorAll: (selector) => selector.split(', ').map((one) => ({ remove: () => removed.push(one) })) };
        const field = { value, closest: (selector) => ({ '[data-connection-token]': field, '[data-connection]': node })[selector] || null };
        host.handlers.input({ target: field, inputType: 'insertText' });
    };
    typed(TOKEN);  // the checked token itself: nothing leaves
    assert.deepEqual([removed, writes], [[], 0]);
    typed(TOKEN + '8');
    assert.deepEqual(removed, ['.skills-connection-pair', '[data-connection-status]'], 'the old QR, link and words leave at once');
    assert.equal(writes, 0, 'nothing rewritten: the field being typed into stays, caret and all');
    assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: `${TOKEN}8` } } }, 'an unchecked draft: no code');
    typed(TOKEN + '89');
    assert.deepEqual([removed.length, writes], [2, 0], 'nothing of the old check is left to take');
    // Back to the token it checked: its QR shows again (the step writes anew), and its code rides.
    typed(TOKEN);
    assert.equal(writes, 1);
    assert.match(html, /data-connection-link/);
    const { code } = step.snapshot().connection;
    assert.deepEqual(step.payload().connections, { telegram: { fields: { botToken: TOKEN }, code, options: { TELEGRAM_NOTIFY_TASKS: 'on' } } });
});

test('a draft that is no token is said here, never checked and never sent; the service’s words stay its own', async () => {
    for (const [draft, words] of [[`${TOKEN} more`, /^A token has no spaces or line breaks inside, so this one is not saved\.$/],
        [`${TOKEN}\nsecond line`, /^A token has no spaces or line breaks inside, so this one is not saved\.$/],
        ['x'.repeat(513), /^A token is at most 512 characters, so this one is not saved\.$/]]) {
        const { step, host, checks } = await cardStep(withCard(), () => ({ status: 'ok', username: 'my_ouro_bot' }));
        host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        paste(host, draft);
        await settle();
        assert.deepEqual(checks, [], 'nothing went to the check');
        assert.match(text(cardOf(host.innerHTML)).replace(/^.* Check /, ''), words);
        assert.doesNotMatch(host.innerHTML, /did not accept/);
        assert.equal(step.payload().connections, undefined, 'a completion never carries it');
        host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        assert.match(text(cardOf(host.innerHTML)), /^Phone via Telegram Not a token · not saved Change$/);
    }
    // At the bound and without inner spaces, a draft is checked as usual (the ends are trimmed).
    const { checks, host } = await cardStep(withCard(), () => ({ status: 'refused' }));
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    paste(host, ` ${'x'.repeat(512)} `);
    await settle();
    assert.deepEqual(checks, [['telegram', 'x'.repeat(512)]]);
});

test('a repaint never rewrites the step inside another: an edit the removed field reports is checked and shown after it', async () => {
    // Chromium reports a focused field's unreported edit (`change`) from inside the rewrite that removes it, and a
    // rewrite from that handler makes the outer one throw («…moved in a 'blur' event handler?»). This host does the
    // same: its focused token field's pending edit is reported from inside its rewrite; a rewrite inside it is recorded.
    let loaded = null;
    const checks = [];
    const step = createStarterSkillsStep({ read: async () => withCard(), card: { random: (bytes) => bytes.fill(7),
        encoder: () => new Promise((done) => { loaded = done; }),  // the QR encoder still loading
        check: async (skill, token) => { checks.push(token); return token === TOKEN ? new Promise(() => {}) : { status: 'refused' }; } } });
    await step.loading;
    const host = fakeHost();
    const nested = [];
    let html = '';
    let writing = false;
    host.edit = null;  // what the person typed into the focused token field, not yet reported by the browser
    Object.defineProperty(host, 'innerHTML', { get: () => html, set(value) {
        if (writing) { nested.push(value); return; }
        writing = true;
        try {
            const edit = host.edit;
            host.edit = null;
            const field = { value: edit, closest: (selector) => (selector === '[data-connection-token]' ? field : null) };
            if (edit !== null) host.handlers.change({ target: field });
            html = value;
        } finally { writing = false; }
    } });
    step.mount(host);
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    host.handlers.input({ target: target({ '[data-connection-token]': { value: '123:wrong' } }), inputType: 'insertText' });
    host.handlers.click({ target: target({ '[data-connection-check]': {} }) });
    assert.match(text(cardOf(host.innerHTML)), /Checking the token$/, 'a repaint of its own writes at once');
    await settle();
    assert.match(text(cardOf(host.innerHTML)), /Telegram did not accept this token\. Copy it again\.$/);
    // A new token typed into the still focused field; then the encoder finishes loading and repaints the step.
    host.handlers.input({ target: target({ '[data-connection-token]': { value: TOKEN } }), inputType: 'insertText' });
    host.edit = TOKEN;
    loaded(globalThis.qrcodegen);
    await settle();
    assert.deepEqual(nested, [], 'no rewrite inside a rewrite');
    assert.deepEqual(checks, ['123:wrong', TOKEN], 'the edit the removed field reported is checked');
    assert.match(text(cardOf(host.innerHTML)), /Checking the token$/, 'and shown, right after the rewrite that removed the field');
    step.destroy();
});

test('the card’s declared words translate as the catalog’s do; an account’s @name stays; composed words go through fmt', async () => {
    const { host } = await cardStep(withCard(), () => ({ status: 'ok', username: 'my_ouro_bot' }));
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    paste(host, TOKEN);
    await settle();
    const card = cardOf(host.innerHTML);
    // Title, pitch, steps, the step's button, hint, note and option label carry no mark that keeps them English.
    assert.deepEqual(card.match(/<[^>]*data-i18n-authored[^>]*>/g), ['<div class="skills-connection-qr" data-i18n-authored>',
        '<strong data-connection-account data-i18n-authored>'], 'only the QR (its label names the account) and the @name');
    assert.match(card, /data-i18n-fmt="Open @\{account\}">Open @my_ouro_bot<\/a>/, 'the link’s words are composed, not keyed with a name');
    assert.match(card, /<span>Send results and errors of work here<\/span>/);
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    assert.match(cardOf(host.innerHTML), /<span class="skills-starter-pitch" data-i18n-fmt="@\{account\} · connects when I start">@my_ouro_bot · connects when I start<\/span>/);
    // A language with a memory: a failure's sentence names the service through the composed seam, never keyed with it.
    setMissTransport(() => {});
    applyPayload({ language: 'ru', english: false, entries: {
        '{service} did not accept this token. Copy it again.': { text: '{service} не принял этот токен. Скопируйте его ещё раз.' } } });
    try {
        const refused = await cardStep(withCard(), () => ({ status: 'refused' }));
        refused.host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
        paste(refused.host, TOKEN);
        await settle();
        assert.match(cardOf(refused.host.innerHTML), /data-connection-status="refused"><span data-i18n-fmt="\{service\} did not accept this token\. Copy it again\.">Telegram не принял этот токен\. Скопируйте его ещё раз\.<\/span><\/p>/);
    } finally {
        applyPayload({ language: 'en', english: true });
    }
});

test('where the install grants skills nothing on its own, the card says the skill starts once allowed, never «connects»', async () => {
    const { host } = await cardStep(withCard({ ...CARD, needs_allow: true }), () => ({ status: 'ok', username: 'my_ouro_bot' }));
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    paste(host, TOKEN);
    await settle();
    const card = cardOf(host.innerHTML);
    assert.match(text(card), /@my_ouro_bot Open @my_ouro_bot Scan it with your phone’s camera, then press Start in Telegram\. Telegram starts after you allow it in Extensions\. On this device\? Open @my_ouro_bot /);
    assert.doesNotMatch(text(card), /the bot answers once Ouroboros starts|connects when I start/, 'the skill’s note would promise what this install does not do');
    host.handlers.click({ target: target({ '[data-connection-toggle]': {} }) });
    assert.match(text(cardOf(host.innerHTML)), /^Phone via Telegram @my_ouro_bot · starts after you allow it in Extensions Show$/);
    assert.equal(normalizeConnection(CARD).allow, false);
    assert.equal(normalizeConnection({ ...CARD, needs_allow: 'true' }).allow, false, 'only the host’s own true');
});

test('the host’s identity check: its two causes, its answer and anything else as a check that did not run', async () => {
    const answer = (status, body) => async (url, init) => {
        assert.equal(url, '/api/onboarding/connection/identity');
        assert.deepEqual(JSON.parse(init.body), { skill: 'telegram', token: TOKEN });
        return { ok: status < 400, status, json: async () => body };
    };
    assert.deepEqual(await checkIdentity('telegram', TOKEN, answer(200, { ok: true, username: 'my_ouro_bot' })), { status: 'ok', username: 'my_ouro_bot' });
    assert.deepEqual(await checkIdentity('telegram', TOKEN, answer(200, { ok: false, cause: 'refused' })), { status: 'refused' });
    assert.deepEqual(await checkIdentity('telegram', TOKEN, answer(200, { ok: false, cause: 'unreachable' })), { status: 'unreachable' });
    assert.deepEqual(await checkIdentity('telegram', TOKEN, answer(404, { error: 'Not Found' })), { status: 'unavailable', reason: 'HTTP 404' });
    assert.deepEqual(await checkIdentity('telegram', TOKEN, answer(200, { ok: true, username: 'not an account' })),
        { status: 'unavailable', reason: 'an answer it could not read' });
    const failed = await checkIdentity('telegram', TOKEN, async () => { throw new Error(`fetch ${TOKEN}`); });
    assert.deepEqual(failed, { status: 'unavailable', reason: 'the request did not complete' }, 'never the token or the error text');
    assert.notEqual(pairingCode(), pairingCode());
});

test('the line under the list counts the catalog’s other skills; no count while the catalog is unread', async () => {
    const lines = [];
    for (const more of [24, 1, 0, null, undefined]) {
        const answer = { ...structuredClone(STARTER), hub_rows: [], ...(more === undefined ? {} : { catalog_more: more }) };
        const step = createStarterSkillsStep({ read: async () => answer });
        await step.loading;
        const host = fakeHost();
        step.mount(host);
        lines.push((host.innerHTML.match(/<p class="skills-starter-sub" data-starter-more[^>]*>([^<]*)<\/p>/) || [])[1] || '');
    }
    assert.deepEqual(lines, ['24 more in Extensions.', '1 more skill in Extensions.', '', '', '']);
});

test('the line under the list says what a row does, for the pointer, the keyboard and a press; a phone, which shows it, is told nothing', async (t) => {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const step = createStarterSkillsStep({ read: async () => withCard() });
    const body = dom.doc.createElement('div'), other = dom.doc.createElement('button');
    dom.doc.body.append(body, other);
    body.innerHTML = step.html({ title: 'Skills', copy: 'Connect your phone, and untick what you don’t need.' });
    let wide = 1;  // the words' width: read out only where a hand points, drawn under the name on a phone
    Element.prototype.getBoundingClientRect = () => ({ top: 0, left: 0, bottom: 1, width: wide });
    t.after(() => { delete Element.prototype.getBoundingClientRect; });
    await step.loading;
    step.mount(body.querySelector('[data-starter-skills]'));
    assert.equal(body.querySelector('.step-copy').textContent, 'Connect your phone, and untick what you don’t need.');
    const at = (id) => body.querySelector(`[data-starter-item="${id}"]`), line = () => body.querySelector('.skills-starter-line');
    const told = () => (line().hasAttribute('data-telling') ? line().querySelector('[data-starter-tell]').textContent.replace(/\s+/g, ' ').trim() : '');
    at('ouroboros/pdf_tools').dispatch('mouseover');
    assert.match(told(), /^PDF/);
    at('ouroboros/slack-bridge').dispatch('mouseover');
    assert.match(told(), /threads, replies, files\. Uses your Slack bot token and 1 more setting$/, 'and what it needs first');
    body.querySelector('[data-starter-skills]').dispatch('mouseleave');
    assert.equal(told(), '', 'the catalog’s line is back');
    dom.doc.activeElement = at('ouroboros/word_tools');
    at('ouroboros/word_tools').dispatch('focusin');
    assert.match(told(), /^Word/);
    body.querySelector('[data-starter-skills]').dispatch('mouseleave');
    assert.match(told(), /^Word/, 'the keyboard’s row stands while the pointer goes');
    const box = at('ouroboros/duckduckgo');
    box.checked = false;
    box.dispatch('change');
    assert.match(told(), /^DuckDuckGo|^Web/i);
    body.querySelector('[data-starter-all="1"]').click();
    assert.ok(told(), 'a repaint keeps the line');
    wide = 200;
    at('ouroboros/pdf_tools').dispatch('mouseover');
    assert.equal(told(), '');
});

test('an open connection card folds the list into one row, whose Show closes the card; a refused source opens the list', async (t) => {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const step = createStarterSkillsStep({ read: async () => withCard(), card: { encoder: async () => null } });
    await step.loading;
    const body = dom.doc.createElement('div');
    dom.doc.body.append(body);
    body.innerHTML = step.html({});
    Element.prototype.getBoundingClientRect = () => ({ top: 0, left: 0, bottom: 1, width: 1 });
    t.after(() => { delete Element.prototype.getBoundingClientRect; });
    step.mount(body.querySelector('[data-starter-skills]'));
    const shown = () => [body.querySelectorAll('[data-starter-item]').length, Boolean(body.querySelector('[data-starter-show]'))];
    assert.deepEqual(shown(), [10, false]);
    body.querySelector('[data-connection-toggle]').click();
    assert.deepEqual([...shown(), body.querySelector('.skills-starter-fold').textContent.replace(/\s+/g, ' ').trim()], [1, true, 'Skills6 of 10 on Show']);
    body.querySelector('[data-starter-show]').click();
    assert.deepEqual([...shown(), dom.doc.activeElement === body.querySelector('[data-connection-toggle]')], [10, false, true]);
    body.querySelector('[data-connection-toggle]').click();
    await step.reconfirm(['ouroboros/duckduckgo']);
    assert.deepEqual([...shown(), body.querySelectorAll('[data-starter-recheck]').length], [10, false, 1]);
});

test('categories of one skill stand together as «More»; a list without them has none', async () => {
    const pairs = structuredClone(STARTER);
    pairs.groups = [{ category: 'a', label: 'A', items: [{ id: 'h/a1', name: 'a1' }, { id: 'h/a2', name: 'a2' }] },
        { category: 'b', label: 'B', items: [{ id: 'h/b1', name: 'b1' }, { id: 'h/b2', name: 'b2' }] }];
    const even = createStarterSkillsStep({ read: async () => pairs });
    await even.loading;
    const host = fakeHost();
    even.mount(host);
    assert.deepEqual((host.innerHTML.match(/<h3 style[^>]*>[^<]*<\/h3>/g) || []).map((head) => text(head)), ['A', 'B']);
    pairs.groups.push({ category: 'c', label: 'C', items: [{ id: 'h/c1', name: 'c1' }] });
    const lone = createStarterSkillsStep({ read: async () => pairs });
    await lone.loading;
    const other = fakeHost();
    lone.mount(other);
    assert.deepEqual((other.innerHTML.match(/<h3 style[^>]*>[^<]*<\/h3>/g) || []).map((head) => text(head)), ['A', 'B', 'More']);
    assert.doesNotMatch(other.innerHTML, /<h3[^>]*>C</);
});

// Synthetic views: the step keeps the opaque `source_view` each item was offered from and Finish sends it back.
const viewed = (view = (item) => (item.builtin ? 'builtin|' : 'git:shown|official')) => ({ ...STARTER,
    groups: STARTER.groups.map((group) => ({ ...group, items: group.items.map((item) => ({ ...item, source_view: view(item) })) })) });

test('each tick rides Finish with the source view it was shown from; a list without views sends none', async () => {
    const step = createStarterSkillsStep({ read: async () => viewed() });
    await step.loading;
    step.mount(fakeHost());
    const sent = step.payload();
    assert.deepEqual(Object.keys(sent.starter_sources).sort(), [...sent.starter_skills].sort());
    assert.equal(sent.starter_sources['builtin/telegram'], 'builtin|');
    assert.equal(sent.starter_sources['ouroboros/duckduckgo'], 'git:shown|official');
    const older = createStarterSkillsStep({ read: async () => STARTER });
    await older.loading;
    older.mount(fakeHost());
    assert.ok(older.payload().starter_skills.length && !('starter_sources' in older.payload()));
});

test('a later read that changes a ticked skill’s source unticks it and asks again; ticking it again binds the new one', async () => {
    let calls = 0;
    const poll = pollingStep(async () => (++calls === 1 ? { ...viewed(), sources: [{ id: 'ouroboros', kind: 'hub', state: 'reading' }] }
        : viewed((item) => (item.id === 'ouroboros/duckduckgo' ? 'git:replaced|official' : item.builtin ? 'builtin|' : 'git:shown|official'))));
    await poll.step.loading;
    const host = fakeHost();
    poll.step.mount(host);
    changeBox(host, 'builtin/telegram', false);  // an unrelated edit of the draft
    await poll.tick();
    const sent = poll.step.payload();
    assert.ok(!sent.starter_skills.includes('ouroboros/duckduckgo'), 'never carried over to the replaced source');
    assert.ok(!sent.starter_skills.includes('builtin/telegram') && sent.starter_skills.includes('ouroboros/pdf_tools'));
    assert.match(text(rowOf(host.innerHTML, 'ouroboros/duckduckgo')), /The source for this skill changed\. Tick it again to install it\./);
    assert.doesNotMatch(text(rowOf(host.innerHTML, 'ouroboros/pdf_tools')), /Tick it again/);
    assert.deepEqual(poll.step.snapshot().recheck, ['ouroboros/duckduckgo']);
    assert.deepEqual(changeBox(host, 'ouroboros/pdf_tools', false), [], 'an untick removes no notice');
    assert.deepEqual(changeBox(host, 'ouroboros/duckduckgo', true), ['ouroboros/duckduckgo'], 'the row\'s notice goes at once');
    assert.equal(poll.step.payload().starter_sources['ouroboros/duckduckgo'], 'git:replaced|official');
    assert.deepEqual(poll.step.snapshot().recheck, []);
});

test('a tick whose item moved category, or whose read came back without its view, is asked again, never carried', async () => {
    let calls = 0;
    const moved = () => {   // the same item now offered from another source in another category
        const next = viewed();
        const from = next.groups.find((group) => group.items.some((item) => item.id === 'ouroboros/duckduckgo'));
        const item = from.items.find((entry) => entry.id === 'ouroboros/duckduckgo');
        from.items = from.items.filter((entry) => entry !== item);
        next.groups = [...next.groups, { category: 'elsewhere', label: 'Elsewhere', items: [{ ...item, source_view: 'git:replaced|official' }] }];
        return next;
    };
    const bare = () => viewed((item) => (item.id === 'ouroboros/pdf_tools' ? undefined : item.builtin ? 'builtin|' : 'git:shown|official'));
    const poll = pollingStep(async () => {
        calls += 1;
        const reading = { sources: [{ id: 'ouroboros', kind: 'hub', state: 'reading' }] };
        return calls === 1 ? { ...viewed(), ...reading } : calls === 2 ? { ...moved(), ...reading } : bare();
    });
    await poll.step.loading;
    poll.step.mount(fakeHost());
    assert.ok(poll.step.snapshot().ticked.includes('ouroboros/duckduckgo'));
    await poll.tick();
    assert.deepEqual(poll.step.snapshot().recheck, ['ouroboros/duckduckgo'], 'another category is no escape');
    const rows = poll.step.snapshot().groups.flatMap((group) => group.items).filter((item) => item.id === 'ouroboros/duckduckgo');
    assert.deepEqual(rows.map((item) => item.source_view), ['git:replaced|official'], 'one row per id: no stale twin');
    const asked = poll.step.payload();   // the hub is still being read, yet the list is explicit from here
    assert.ok(Array.isArray(asked.starter_skills) && !asked.starter_skills.includes('ouroboros/duckduckgo'));
    await poll.tick();
    const { ticked, recheck } = poll.step.snapshot();
    assert.ok(!ticked.includes('ouroboros/duckduckgo') && !ticked.includes('ouroboros/pdf_tools'));
    assert.ok(ticked.includes('ouroboros/word_tools'), 'a tick whose view held stays');
    assert.deepEqual(recheck.sort(), ['ouroboros/duckduckgo', 'ouroboros/pdf_tools']);
    assert.ok(poll.step.payload().starter_skills, 'a tick asked again counts as an edit: the list is explicit');
});

test('Finish’s refusal asks again for exactly the named ticks, reads the list anew and keeps every other choice', async () => {
    let calls = 0, opened = 0;
    const step = createStarterSkillsStep({ open: () => { opened += 1; }, now: () => 0, read: async () => (++calls === 1 ? viewed()
        : viewed((item) => (item.id === 'ouroboros/duckduckgo' ? 'git:replaced|official' : item.builtin ? 'builtin|' : 'git:shown|official'))) });
    await step.loading;
    const host = fakeHost();
    step.mount(host);
    changeBox(host, 'ouroboros/pdf_tools', false);
    await step.reconfirm(['ouroboros/duckduckgo']);
    assert.equal(opened, 1, 'the same Skills step opens for the new decision');
    assert.equal(calls, 2, 'the list is read again, whatever the polling window');
    const sent = step.payload();
    assert.ok(!sent.starter_skills.includes('ouroboros/duckduckgo') && !sent.starter_skills.includes('ouroboros/pdf_tools'));
    assert.ok(sent.starter_skills.includes('builtin/telegram'), 'an untouched tick stays');
    assert.match(text(rowOf(host.innerHTML, 'ouroboros/duckduckgo')), /Tick it again to install it\./);
    changeBox(host, 'ouroboros/duckduckgo', true);
    assert.equal(step.payload().starter_sources['ouroboros/duckduckgo'], 'git:replaced|official');
});

test('a hub the owner added and a read\'s error are never asked of the translator; the sentences that hold them are', async () => {
    const drawn = async (read) => {
        const step = createStarterSkillsStep({ read });
        await step.loading;
        return () => { const host = fakeHost(); step.mount(host); step.destroy(); return host.innerHTML; };
    };
    const own = await drawn(async () => ({ ...STARTER, hub_rows: [...STARTER.hub_rows, { id: 'q', name: 'Quill hub', trust: 'review', part: '' }, { id: 's', name: 'Settings', trust: 'review', part: '' }] }));
    const failed = await drawn(async () => { throw new Error('quill@private.test refused'); });
    const plain = await drawn(async () => STARTER);
    const { page, asked } = overlaid(() => own() + failed());
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    assert.match(page.textContent, /those from Quill hub and those from Settings after a review/, 'a hub may be called Settings');
    for (const key of ['Official ones install at once, the community’s, those from {hub1} and those from {hub2} after a review.',
        'The list couldn’t be read ({error}). Ouroboros installs the recommended skills after it starts. Manage them in Extensions › Skills.']) assert.ok(asked.includes(key), `${key} is asked for`);
    assert.ok(overlaid(plain).asked.includes('Official ones install at once, the community’s after a review.'), 'without one the sentence is asked for as before');
});
