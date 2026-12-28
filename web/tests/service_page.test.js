// One service's own page, Settings › Extensions › <service> (service_page.js; docs/DESIGN.md §10 "A section with pages"): what it
// says of the service, the one switch for all its parts with Undo, its chats with Pause, its accounts, and the way to every part.
import assert from 'node:assert/strict';
import test from 'node:test';

import '../modules/settings.js';
import { connections, connector, google, linesOf, listed, place, refused, rowWordsOf, server, signedIn, skill, stopped, words } from './helpers/connections_host.js';

const ready = (name, more = {}) => skill(name, { review_status: 'clean', executable_review: true, ...more });
/** Slack: a bot with three chats in two circles, a server added by hand that says whose it is, and an account. */
const slack = (more = {}) => ({
    skills: [ready('slack_bot', { title: 'Slack bot', connects: ['Slack'] })], servers: [server('docs'), server('slack', { destination: 'vendor:Slack' })], rows: [listed('docs'), listed('slack', 11)],
    connectors: [connector('slack_bot', 'Slack')], circles: [{ circle_id: 'home', name: 'Home' }, { circle_id: 'team', name: 'Team' }],
    places: [place('p1', 'slack_bot', { label: 'Walks', circle: { circle_id: 'home' } }), place('p2', 'slack_bot', { label: 'Games', state: 'silent', circle: { circle_id: 'team' } }), place('p3', 'slack_bot', { label: 'Books', circle: { circle_id: 'team' } })],
    services: [google('slack_bot', [signedIn('me@example.test')])], ...more });
const lead = (page) => [words(page.find('.connection-lead-words')), words(page.find('[data-service-switch]'))];
const note = (page) => { const line = page.find('[data-service-head]').querySelector('.connections-note'); return line ? [words(line.querySelector('span')), ...line.querySelectorAll('button').map(words)] : []; };
const rows = (page, selector) => page.find('[data-service-body]').querySelectorAll('.connection-row').filter((row) => row.querySelector(`[${selector}]`)).map(rowWordsOf);
const opened = (w) => w.opened.splice(0).map(([kind, what]) => [kind, what]);

test('the page says what the service does, whose accounts it has, its chats by circle and what it is made of, by any address of it', async (t) => {
    const w = await connections(t, { ...slack(), forms: [{ skill: 'slack_bot', section_id: 'connection', title: 'Connection' }] });
    for (const path of ['extensions/skill/slack_bot', 'extensions/server/slack']) {
        const page = await w.open(path);
        assert.deepEqual([w.host.title, lead(page)], ['Slack', ['Talks in 3 chats', 'Switch off']]);
        const chats = page.find('[data-service-body]').querySelectorAll('.section-group').map((group) => [words(group.querySelector('.section-group-title')), group.querySelectorAll('.connection-row').map(rowWordsOf)]);
        assert.deepEqual(chats, [['Home', [['Walks', '', 'Pause']]], ['Team', [['Games', 'silent', 'Pause'], ['Books', '', 'Pause']]]]);
        assert.deepEqual(rows(page, 'data-skill'), [['Slack bot', 'Skill', '']]);
        assert.deepEqual(rows(page, 'data-service-door'), [['Skill settings', '', ''], ['Server settings', 'slack · 11 tools', '']]);
        assert.match(words(page.find('[data-service-accounts]')), /Google.*me@example\.test/);
        assert.deepEqual([linesOf(page), note(page)], [[], []]);
        page.close();
    }
    assert.deepEqual(w.did, [], 'nothing is asked of a server or changed because the page opened');
});

test('from the sheet to a service and back the skills and the chats are not read again: while a page of theirs stands their changes are heard', async (t) => {
    const w = await connections(t, slack());
    await w.open('extensions');
    const reads = () => ['/api/extensions', '/api/places', '/api/mcp/status'].map((url) => w.env.calls.filter((each) => each === url).length);
    const [skills, chats, status] = reads();
    await w.open('extensions/skill/slack_bot');
    await w.shown('extensions');
    assert.deepEqual(reads(), [skills, chats, status + 2], 'nobody says that a server stopped, so its status is read');
    await w.shown('extensions/skills');
    await w.shown('extensions');
    assert.deepEqual(reads().slice(0, 2), [skills + 1, chats + 1], 'come from any other page, all of it is');
});

test('every part keeps its own way: a skill\'s card, its settings, a server\'s settings, a chat\'s sheet', async (t) => {
    const w = await connections(t, { ...slack(), forms: [{ skill: 'slack_bot', section_id: 'connection', title: 'Connection' }] }), page = await w.open('extensions/skill/slack_bot');
    for (const selector of ['[data-skill="slack_bot"]', '[data-service-door="skill/slack_bot"]', '[data-service-door="tools/slack"]']) await page.press(page.find('[data-service-body]').querySelector(selector));
    assert.deepEqual(opened(w), [['skill card', 'slack_bot'], ['page', 'skill/slack_bot'], ['page', 'tools/slack']]);
});

test('Switch off turns its server and then its skill and says so, with what stays; Undo puts back what the press moved, the skill first', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    const button = page.find('[data-service-switch]');
    w.env.document.activeElement = button;
    await page.press(button);
    assert.deepEqual(w.did.splice(0), [['servers', 'docs:true', 'slack:false'], ['skill', 'slack_bot', false]], 'the neighbour in the list is as it was');
    assert.deepEqual([lead(page), note(page)], [['Switched off', 'Switch on'], ['Slack is off. You stay signed in.', 'Undo']]);
    assert.equal(page.find('[data-service-switch]'), button, 'the pressed button is the same one, and keeps the focus');
    assert.deepEqual(rows(page, 'data-service-door'), [['Server settings', 'slack · Off', '']], 'with everything off the one switch above is for all of it');
    w.env.document.activeElement = page.find('[data-service-undo]');
    await page.press(page.find('[data-service-undo]'));
    assert.deepEqual(w.did, [['skill', 'slack_bot', true], ['servers', 'docs:true', 'slack:true']]);
    assert.deepEqual([lead(page), note(page)], [['Talks in 3 chats', 'Switch off'], []]);
});

test('the line stands while the page does; later Switch on is for every part, and a part that was off before comes on with it', async (t) => {
    const facts = slack({ services: [] });
    facts.servers.push(server('slack_two', { destination: 'vendor:Slack', enabled: false }));
    facts.rows.push(listed('slack_two', 0, { enabled: false }));
    const w = await connections(t, facts);
    let page = await w.open('extensions/skill/slack_bot');
    assert.deepEqual(lead(page), ['Partly on', 'Switch off']);
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual(note(page), ['Slack is off.', 'Undo'], 'nobody is signed in, so nothing is said of it');
    page.close();
    page = await w.open('extensions/skill/slack_bot');
    assert.deepEqual([lead(page), note(page)], [['Switched off', 'Switch on'], []]);
    w.did.length = 0;
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual([w.did, lead(page), note(page)], [[['skill', 'slack_bot', true], ['servers', 'docs:true', 'slack:true', 'slack_two:true']], ['Talks in 3 chats', 'Switch off'], []]);
});

test('a turn that was refused says which part and why; Try again goes on from there, and Undo is still for all the press has moved', async (t) => {
    let refuse = true;
    const w = await connections(t, slack());
    const page = await w.open('extensions/skill/slack_bot');
    const { sayExtensions, skillPages } = await import('../modules/service_facts.js');
    const lent = skillPages();
    sayExtensions({ ...lent, turn: async (name, on, options) => { if (refuse) { w.did.push(['refused', name]); throw new Error('It is being updated now.'); } return lent.turn(name, on, options); } });
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual([lead(page), note(page)], [['Partly on', 'Switch off'], ['Slack bot is still on. It is being updated now.', 'Try again', 'Undo']]);
    assert.deepEqual(rows(page, 'data-service-door'), [['Server settings', 'slack · Off', 'Switch on']], 'and the part that is off can be put on by itself');
    refuse = false;
    await page.press(page.find('[data-service-again]'));
    assert.deepEqual(note(page), ['Slack is off. You stay signed in.', 'Undo']);
    w.did.length = 0;
    await page.press(page.find('[data-service-undo]'));
    assert.deepEqual([w.did, note(page)], [[['skill', 'slack_bot', true], ['servers', 'docs:true', 'slack:true']], []]);
    // Undo leaves alone what somebody else has put on meanwhile.
    await page.press(page.find('[data-service-switch]'));
    w.host.servers = w.host.servers.map((entry) => ({ ...entry, enabled: true })); w.host.revision += 1; w.host.rows = w.host.rows.map((row) => ({ ...row, enabled: true }));
    await w.shown('extensions/skill/slack_bot');
    w.did.length = 0;
    await page.press(page.find('[data-service-undo]'));
    assert.deepEqual(w.did, [['skill', 'slack_bot', true]]);
});

test('a page left while the turn is under way: it goes on, the page opened again says how it goes and then how it ended', async (t) => {
    const w = await connections(t, slack());
    let page = await w.open('extensions/skill/slack_bot');
    const { sayExtensions, skillPages } = await import('../modules/service_facts.js');
    const lent = skillPages();
    let go;
    sayExtensions({ ...lent, turn: async (...args) => { await new Promise((resolve) => { go = resolve; }); return lent.turn(...args); } });
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual([note(page), page.find('[data-service-switch]').getAttribute('aria-disabled')], [['Switching Slack off…'], 'true'], 'nothing is said to be off yet');
    await page.press(page.find('[data-service-switch]'));
    page.close();
    page = await w.open('extensions/server/slack');
    assert.deepEqual(note(page), ['Switching Slack off…']);
    go(); await w.settle();
    assert.deepEqual([lead(page), note(page), w.did.length], [['Switched off', 'Switch on'], ['Slack is off. You stay signed in.', 'Undo'], 2]);
});

test('what the organization keeps on is named and left; with nothing that moves there is no switch', async (t) => {
    const w = await connections(t, slack({ skills: [ready('slack_bot', { title: 'Slack bot', connects: ['Slack'], deployment: { name: 'slack_bot', when_unmet: 'block' } })] }));
    const page = await w.open('extensions/skill/slack_bot');
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual([w.did, lead(page)[0], note(page)], [[['servers', 'docs:true', 'slack:false']], 'Partly on', ['Slack is partly on. Slack bot stays on: Required by your organization.', 'Undo']]);
    assert.equal(page.find('[data-service-switch]'), null, 'what is left here is not the owner\'s to switch');
});

test('a server that stopped and a sign-in that ended have their lines here too; the sign-in begins in its own block on this page', async (t) => {
    const facts = slack({ services: [google('slack_bot', [refused('me@example.test')])] });
    facts.rows[1] = stopped('slack');
    const w = await connections(t, facts), page = await w.open('extensions/server/slack');
    assert.deepEqual(linesOf(page).map(([said, , button]) => [said, button]), [['Slack stopped', 'Reconnect'], ['Slack needs sign-in again', 'Sign in again']]);
    assert.equal(lead(page)[0], 'On', 'the lines say what is wrong');
    const [mend, sign] = page.all('[data-line-act]');
    await page.press(mend);
    assert.deepEqual([w.did, linesOf(page)[0]], [[['ask', 'slack']], ['Slack answers again', '11 tools', '']]);
    await page.press(sign);
    const editors = page.find('[data-service-accounts]').querySelectorAll('[data-sign-in-editor="sign_in"]');
    assert.ok(editors.length, 'its form is open in the accounts of the service');
});

test('a service that is one server says its tools once, in the head of its page, over the one door to its settings', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/server/docs');
    assert.deepEqual([lead(page), rows(page, 'data-service-door')], [['3 tools', 'Switch off'], [['Server settings', '', '']]]);
});

test('the servers\' own switch off is said beside a service that has a server on, with the page it is on', async (t) => {
    const w = await connections(t, slack({ enabled: false })), page = await w.open('extensions/server/docs');
    assert.deepEqual([lead(page), note(page)], [['On', 'Switch off'], ['MCP servers are off.', 'Open']]);
    await page.press(page.find('[data-service-head]').querySelector('[data-service-door]'));
    assert.deepEqual([opened(w), w.did], [[['page', 'tools']], []], 'nothing here turns it for every server at once');
});

test('Pause is one press on a chat, and Undo puts back what it did before, on the revision the pause made; a pause from before opens its choices', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    const button = page.find('[data-chat-pause="p2"]');
    w.env.document.activeElement = button;
    await page.press(button);
    assert.deepEqual([w.did.splice(0), rows(page, 'data-place')[1]], [[['place', 'p2', 'paused', 1]], ['Games', 'paused', 'Undo']]);
    assert.equal(w.env.document.activeElement, page.find('[data-chat-undo="p2"]'));
    await page.press(page.find('[data-chat-undo="p2"]'));
    assert.deepEqual([w.did.splice(0), rows(page, 'data-place')[1]], [[['place', 'p2', 'silent', 2]], ['Games', 'silent', 'Pause']], 'silent before, silent again');
    await page.press(page.find('[data-chat-pause="p1"]'));
    page.close();
    const again = await w.open('extensions/skill/slack_bot');
    assert.deepEqual(rows(again, 'data-place')[0], ['Walks', 'paused', 'Resume…'], 'what it did before is not known any more: its sheet has the choice');
});

test('a chat changed elsewhere meanwhile is not overwritten: the page says so and shows it as it stands', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    Object.assign(w.host.places[0], { state: 'silent', revision: 7 });
    await page.press(page.find('[data-chat-pause="p1"]'));
    assert.deepEqual([w.did, rows(page, 'data-place')[0]], [[['place', 'p1', 'paused', 1]], ['Walks', 'Changed elsewhere; this is the current choice', 'Pause']]);
    await page.press(page.find('[data-chat-pause="p1"]'));
    assert.deepEqual([w.did.at(-1), w.host.places[0].state], [['place', 'p1', 'paused', 7], 'paused'], 'the next press is on what is shown');
});

test('a skill whose tools are not connected yet offers it here, with the question it has; nothing else here turns the client on', async (t) => {
    const w = await connections(t, { skills: [ready('browser', { title: 'Browser', connects: [], mcp_servers: [{ id: 'chrome', title: 'Chrome', configured: false }] })],
        services: [google('browser')], servers: [], rows: [] });
    const page = await w.open('extensions/skill/browser');
    assert.deepEqual(rows(page, 'data-skill')[0].slice(0, 1).concat(rows(page, 'data-skill')[0][2]), ['Browser', 'Connect tools']);
    await page.press(page.find('[data-connect-tools]'));
    assert.deepEqual(w.did, [['act', 'browser', 'connect_tools']]);
});

test('a service that is gone says so; its chats that are left keep a page with nothing to switch', async (t) => {
    const w = await connections(t, slack());
    const gone = await w.open('extensions/server/no_such');
    assert.equal(words(gone.find('.connection-none')), 'Nothing is connected here now.');
    gone.close();
    w.host.skills = []; w.host.connectors = []; w.host.services = []; w.host.servers = [server('docs')]; w.host.rows = [listed('docs')];
    const left = await w.open('extensions/skill/slack_bot');
    assert.deepEqual([left.find('[data-service-switch]'), rows(left, 'data-place').length], [null, 3]);
});
