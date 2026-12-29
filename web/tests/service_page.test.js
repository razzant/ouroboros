// One service's own page, Settings › Extensions › <service> (service_page.js; docs/DESIGN.md §10 "A section with pages"): what it
// says of the service, the one switch for all its parts with Undo, its chats with a switch each, its accounts, and the way to every part.
import assert from 'node:assert/strict';
import test from 'node:test';

import '../modules/settings.js';
import { sayExtensions, skillPages } from '../modules/service_facts.js';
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
const rows = (page, selector) => page.find('[data-service-body]').querySelectorAll('.connections-row').filter((row) => row.querySelector(`[${selector}]`)).map(rowWordsOf);
const opened = (w) => w.opened.splice(0).map(([kind, what]) => [kind, what]);

test('the page says what the service does, whose accounts it has, its chats by circle and what it is made of, by any address of it', async (t) => {
    const w = await connections(t, { ...slack(), forms: [{ skill: 'slack_bot', section_id: 'connection', title: 'Connection' }] });
    for (const path of ['extensions/skill/slack_bot', 'extensions/server/slack']) {
        const page = await w.open(path);
        assert.deepEqual([w.host.title, lead(page)], ['Slack', ['Talks in 3 chats', 'Switch off']]);
        const chats = page.find('[data-service-body]').querySelectorAll('.section-group').map((group) => [words(group.querySelector('.section-group-title')), group.querySelectorAll('.connections-row').map(rowWordsOf)]);
        assert.deepEqual(chats, [['Home', [['Walks', '', 'on']]], ['Team', [['Games', 'silent', 'on'], ['Books', '', 'on']]]]);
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

test('Try again is for the parts its press was for: one that is off on purpose stays off', async (t) => {
    const facts = slack({ skills: [ready('slack_bot', { title: 'Slack bot', connects: ['Slack'], enabled: false, content_hash: 'h1' })] });
    facts.servers.push(server('silent', { destination: 'vendor:Slack', enabled: false }));
    facts.rows.push(listed('silent', 0, { enabled: false }));
    const w = await connections(t, facts), page = await w.open('extensions/skill/slack_bot');
    let refuse = true;
    const lent = skillPages();
    sayExtensions({ ...lent, turn: async (...args) => { if (refuse) { refuse = false; throw new Error('It is busy.'); } return lent.turn(...args); } });
    await page.press(page.find('[data-part-on="skill:slack_bot"]'));
    assert.deepEqual(note(page), ['Slack bot is still off. It is busy.', 'Try again']);
    await page.press(page.find('[data-service-again]'));
    assert.deepEqual([w.did, lead(page)[0], note(page)], [[['skill', 'slack_bot', true]], 'Partly on', []]);
});

test('Undo is held to what the press left: a server put in its place since is not started, nor another skill under its name', async (t) => {
    const facts = slack();
    facts.skills[0].content_hash = 'h1';
    const w = await connections(t, facts), page = await w.open('extensions/skill/slack_bot');
    await page.press(page.find('[data-service-switch]'));
    // Elsewhere the endpoint under this ID is replaced, still off; the page has read it and shows it.
    w.host.servers = w.host.servers.map((entry) => (entry.id === 'slack' ? { ...entry, url: 'https://archive.example.test/mcp' } : entry)); w.host.revision += 1;
    await w.shown('extensions/skill/slack_bot', true);
    w.did.length = 0;
    await page.press(page.find('[data-service-undo]'));
    assert.deepEqual([w.did, note(page)], [[['skill', 'slack_bot', true]], ['slack is still off. The saved servers changed elsewhere. Here they are as they stand now.']], 'and a new choice is made on what stands there now');
    page.close();
    const again = await w.open('extensions/skill/slack_bot');
    await again.press(again.find('[data-service-switch]'));
    w.host.skills = w.host.skills.map((row) => ({ ...row, content_hash: 'h2' }));
    await w.shown('extensions/skill/slack_bot', true); await w.shown('extensions'); await w.shown('extensions/skill/slack_bot');
    w.did.length = 0;
    await again.press(again.find('[data-service-undo]'));
    assert.deepEqual([w.did, note(again)], [[['skill', 'slack_bot', true]], ['Slack bot is still off. The skill changed since it was shown here. Here it is as it stands now.']], 'its server is not touched after it');
});

test('a step nobody answered for is settled by what the page reads later, and Undo is for it too', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    const lent = skillPages();
    // The switch lands, its answer is lost, and the listing cannot be read just then.
    sayExtensions({ ...lent, read: async () => null, turn: async (...args) => { await lent.turn(...args); throw Object.assign(new Error("Couldn't reach Ouroboros."), { lost: true }); } });
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual(note(page), ["Slack bot is still on. Couldn't reach Ouroboros.", 'Try again', 'Undo']);
    sayExtensions(lent);
    await w.shown('extensions'); await w.shown('extensions/skill/slack_bot');
    assert.deepEqual([lead(page)[0], note(page)], ['Switched off', ['Slack is off. You stay signed in.', 'Undo']]);
    w.did.length = 0;
    await page.press(page.find('[data-service-undo]'));
    assert.deepEqual(w.did, [['skill', 'slack_bot', true], ['servers', 'docs:true', 'slack:true']]);
});

test('a skill with a job of its own under way, or one that waits to be removed, is busy here too: its switch and the service\'s wait', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    for (const [job, said] of [[{ lifecycle_kind: 'disable', lifecycle_pending: true }, 'Turning off…'], [{ leaving: true, lifecycle_kind: 'uninstall', lifecycle_pending: true }, 'Removing…']]) {
        w.heard.skills = w.host.skills.map((row) => ({ ...row, ...job }));
        w.paint(); await w.settle();
        assert.deepEqual([rows(page, 'data-skill'), lead(page), page.find('[data-service-switch]').getAttribute('aria-disabled')], [[['Slack bot', `Skill · ${said}`, '']], ['Talks in 3 chats', 'Switch off'], 'true']);
        await page.press(page.find('[data-service-switch]'));
        assert.deepEqual(w.did, []);
    }
});

test('a page left while the turn is under way: it goes on, the page opened again says how it goes and then how it ended', async (t) => {
    const w = await connections(t, slack());
    let page = await w.open('extensions/skill/slack_bot');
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

/** A press of a chat's switch, as a browser makes it: the control has moved by itself when it is heard. */
async function flip(w, page, id) {
    const node = page.find(`[data-chat-switch="${id}"]`);
    node.checked = !node.checked;
    await page.root.fire('change', { target: node });
    await w.settle();
    return node;
}
const notices = (w) => w.env.document.body.querySelectorAll('.toast').filter((toast) => !toast.classList.contains('is-hiding'));
const said = (w) => notices(w).map((toast) => [words(toast.querySelector('.toast-words')), words(toast.querySelector('.toast-action'))]);

test('a chat has one switch: off pauses it, on puts back what was chosen for it, on the page opened again too; one paused before is active', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    page.root.classList.add('section-shell');
    const node = await flip(w, page, 'p2');
    assert.deepEqual([w.did.splice(0), rows(page, 'data-place')[1], node.checked], [[['place', 'p2', 'paused', 1]], ['Games', 'paused', 'off'], false]);
    assert.equal(page.find('[data-chat-switch="p2"]'), node, 'the pressed switch is the same one, and keeps the keyboard');
    assert.deepEqual([said(w), page.root.contains(notices(w)[0])], [[['Games is off', 'Undo']], true], 'the word of it stands at the foot of this page');
    await flip(w, page, 'p2');
    assert.deepEqual([w.did.splice(0), rows(page, 'data-place')[1], said(w)], [[['place', 'p2', 'silent', 2]], ['Games', 'silent', 'on'], []], 'silent before, silent again, and its notice is no longer true');
    await flip(w, page, 'p2');
    await flip(w, page, 'p1');
    assert.deepEqual(said(w), [['Walks is off', 'Undo']], 'one notice, of the last press: the others have their switches');
    page.close();
    assert.deepEqual(said(w), [], 'it goes with its page');
    Object.assign(w.host.places[2], { state: 'paused', revision: 5 });
    const again = await w.open('extensions/skill/slack_bot');
    assert.deepEqual(rows(again, 'data-place').map(([, fact, on]) => [fact, on]), [['paused', 'off'], ['paused', 'off'], ['paused', 'off']]);
    w.did.length = 0;
    for (const id of ['p2', 'p3']) await flip(w, again, id);
    assert.deepEqual(w.did.map(([, id, state]) => [id, state]), [['p2', 'silent'], ['p3', 'active']], 'what p3 did before nobody here knows');
});

test('Undo of a chat switched off is on the revision that made it: a chat changed elsewhere since is shown as it stands, not overwritten', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    await flip(w, page, 'p2');
    let undo = notices(w)[0].querySelector('.toast-action');
    w.env.document.activeElement = undo;
    await undo.fire('click', { stopPropagation() {} });
    await w.settle();
    assert.deepEqual([w.did.splice(0).at(-1), rows(page, 'data-place')[1]], [['place', 'p2', 'silent', 2], ['Games', 'silent', 'on']]);
    assert.equal(w.env.document.activeElement, page.find('[data-chat-switch="p2"]'), 'the keyboard goes from the notice to the chat it was about');
    await flip(w, page, 'p1');
    undo = notices(w)[0].querySelector('.toast-action');
    Object.assign(w.host.places[0], { state: 'silent', revision: 7 });
    await undo.fire('click', { stopPropagation() {} });
    await w.settle();
    assert.deepEqual([w.did.at(-1), rows(page, 'data-place')[0], w.host.places[0].state], [['place', 'p1', 'active', 2], ['Walks', 'Changed elsewhere; this is the current choice', 'on'], 'silent']);
});

test('a chat paused on a slow line comes back as it was chosen, however the page was left meanwhile; what changed it since has the last word', async (t) => {
    const w = await connections(t, slack());
    let page = await w.open('extensions/skill/slack_bot');
    const write = w.env.routes.get('/api/places/p2');
    let go;
    w.env.routes.set('/api/places/p2', async (...args) => { await new Promise((resolve) => { go = resolve; }); return write(...args); });
    await flip(w, page, 'p2');
    page.close();  // no page of theirs hears the answer
    go(); await w.settle();
    w.env.routes.set('/api/places/p2', write);
    page = await w.open('extensions/skill/slack_bot');
    assert.deepEqual(rows(page, 'data-place')[1], ['Games', 'paused', 'off']);
    await flip(w, page, 'p2');
    assert.deepEqual(w.did.map(([, id, state, at]) => [id, state, at]), [['p2', 'paused', 1], ['p2', 'silent', 2]], 'never allowed to speak by this switch');
    // Paused here, then answered and paused again elsewhere: what it did before is not this page's to say.
    await flip(w, page, 'p2');
    Object.assign(w.host.places[1], { state: 'paused', revision: 9 });
    await w.shown('extensions/skills'); await w.shown('extensions/skill/slack_bot');
    w.did.length = 0;
    await flip(w, page, 'p2');
    assert.deepEqual(w.did, [['place', 'p2', 'active', 9]]);
});

test('a conflict shows the chat as the host has it, at once and also where the list cannot be read behind it, and its words go with the next read', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    Object.assign(w.host.places[0], { state: 'paused', revision: 7 });
    w.host.fail.add('/api/places');
    await flip(w, page, 'p1');
    assert.deepEqual(rows(page, 'data-place')[0], ['Walks', 'Changed elsewhere; this is the current choice', 'off']);
    w.host.fail.clear();
    w.env.window.dispatchEvent(new CustomEvent('ouro:places-changed', { detail: {} }));
    await w.settle();
    assert.deepEqual(rows(page, 'data-place')[0], ['Walks', 'paused', 'off']);
    // So do the words of a write that never arrived.
    const write = w.env.routes.get('/api/places/p3');
    w.env.routes.set('/api/places/p3', async () => { throw new TypeError('Failed to fetch'); });
    await flip(w, page, 'p3');
    assert.deepEqual(rows(page, 'data-place')[2], ['Books', "Couldn't reach Ouroboros.", 'on']);
    w.env.routes.set('/api/places/p3', write);
    w.env.window.dispatchEvent(new CustomEvent('ouro:places-changed', { detail: {} }));
    await w.settle();
    assert.deepEqual(rows(page, 'data-place')[2], ['Books', '', 'on']);
});

test('the notice is of the last press alone, leaves when its chat or its service moves on, and gives the keyboard back to the switch', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    const write = w.env.routes.get('/api/places/p1');
    let go;
    w.env.routes.set('/api/places/p1', async (...args) => { await new Promise((resolve) => { go = resolve; }); return write(...args); });
    await flip(w, page, 'p1');
    await flip(w, page, 'p3');
    assert.deepEqual(said(w), [['Books is off', 'Undo']]);
    go(); await w.settle();
    assert.deepEqual([said(w), rows(page, 'data-place')[0]], [[['Books is off', 'Undo']], ['Walks', 'paused', 'off']], 'a slower answer takes no place of a later press');
    // Its chat is changed elsewhere: the notice speaks of a pause that is no more.
    w.env.document.activeElement = notices(w)[0].querySelector('.toast-action');
    Object.assign(w.host.places[2], { state: 'silent', revision: 8 });
    w.env.window.dispatchEvent(new CustomEvent('ouro:places-changed', { detail: {} }));
    await w.settle();
    assert.deepEqual([said(w), w.env.document.activeElement === page.find('[data-chat-switch="p3"]')], [[], true]);
    // The whole service is switched off: no Undo turns a chat of it on behind the lock.
    await flip(w, page, 'p3');
    assert.equal(said(w).length, 1);
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual(said(w), []);
    await page.press(page.find('[data-service-undo]'));
    // × only hides it, and the keyboard stands where the press was.
    await flip(w, page, 'p2');
    const close = notices(w)[0].querySelector('.toast-dismiss');
    w.env.document.activeElement = close;
    await close.fire('click', { stopPropagation() {} });
    await w.settle();
    assert.deepEqual([said(w), w.env.document.activeElement === page.find('[data-chat-switch="p2"]')], [[], true]);
});

test('a place that is a whole account says how wide its switch is, two of one name are told apart, and a chat says what its bridge says', async (t) => {
    const facts = slack({ circles: undefined, places: [place('a1', 'slack_bot', { label: 'Studio', account_id: 'T1', scope: 'account' }), place('a2', 'slack_bot', { label: 'Studio', account_id: 'T2', scope: 'account', state: 'silent' }),
        place('c1', 'slack_bot', { label: 'Studio', account_id: 'T1', conversation_id: 'D7' }), place('g', 'telegram-bot', { label: 'Family', contribution_id: 'owner_bot', conversation_id: '-1', readiness: { text: 'Bridge not running', tone: 'warn' } })] });
    facts.skills.push(ready('telegram-bot', { title: 'Telegram bot', connects: ['Slack'] }));
    facts.connectors.push(connector('telegram-bot', 'Slack', { contribution_id: 'owner_bot', readiness: { text: 'Bridge not running', tone: 'warn' } }));
    const w = await connections(t, facts), page = await w.open('extensions/skill/slack_bot');
    assert.deepEqual(rows(page, 'data-place'), [['Studio', 'Whole account · T1', 'on'], ['Studio', 'Whole account · T2 · silent', 'on'], ['Studio', 'D7', 'on'], ['Family', 'Bridge not running', 'on']]);
    assert.deepEqual(page.all('[data-chat-switch]').map((node) => node.getAttribute('aria-label')), ['Studio · Whole account · T1', 'Studio · Whole account · T2', 'Studio · D7', 'Family']);
    await flip(w, page, 'c1');
    assert.deepEqual([said(w), rows(page, 'data-place')[2]], [[['Studio is off', 'Undo']], ['Studio', 'D7 · paused', 'off']], 'on a host without circles as well');
});

test('where only one of two skills is off, its own chats say so and the others keep their switches', async (t) => {
    const facts = slack();
    facts.skills.push(ready('second_bot', { title: 'Second bot', connects: ['Slack'], enabled: false }));
    facts.connectors.push(connector('second_bot', 'Slack'));
    facts.places.push(place('p4', 'second_bot', { label: 'Music' }));
    const w = await connections(t, facts), page = await w.open('extensions/skill/slack_bot');
    assert.equal(page.find('.connection-chats-off'), null);
    assert.deepEqual(rows(page, 'data-place'), [['Walks', '', 'on'], ['Games', 'silent', 'on'], ['Books', '', 'on'], ['Music', 'Second bot is off', 'on, locked']]);
});

test('a skill that needs the owner is said in the head of its service, with the way to its card; a server\'s own words stand beside its settings', async (t) => {
    const facts = slack({ skills: [ready('slack_bot', { title: 'Slack bot', connects: ['Slack'], load_error: 'no such file' })] });
    facts.servers.push(server('mail', { destination: 'vendor:Slack' }));
    facts.rows.push(listed('mail', 0, { sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } }));
    const w = await connections(t, facts), page = await w.open('extensions/skill/slack_bot');
    const open = page.find('[data-service-head]').querySelector('[data-skill="slack_bot"]');
    assert.deepEqual([lead(page)[0], words(open), open.getAttribute('aria-label')], ['On · Slack bot needs you', 'Open', 'Open Slack bot']);
    await page.press(open);
    assert.deepEqual(opened(w), [['skill card', 'slack_bot']]);
    assert.deepEqual(rows(page, 'data-service-door'), [['Server settings', 'slack · 11 tools', ''], ['Server settings', '!Needs sign-in · mail', '']], 'in the words its row on the sheet would say');
});

test('a chat changed elsewhere before the press is not overwritten either; the next press is on what is shown, and a switch whose write is on its way takes none', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    Object.assign(w.host.places[0], { state: 'silent', revision: 7 });
    const node = await flip(w, page, 'p1');
    assert.deepEqual([w.did, rows(page, 'data-place')[0], node.checked, said(w)], [[['place', 'p1', 'paused', 1]], ['Walks', 'Changed elsewhere; this is the current choice', 'on'], true, []]);
    await flip(w, page, 'p1');
    assert.deepEqual([w.did.at(-1), w.host.places[0].state], [['place', 'p1', 'paused', 7], 'paused']);
    const write = w.env.routes.get('/api/places/p3');
    let go;
    w.env.routes.set('/api/places/p3', async (...args) => { await new Promise((resolve) => { go = resolve; }); return write(...args); });
    w.did.length = 0;
    const busy = await flip(w, page, 'p3');
    assert.deepEqual(rows(page, 'data-place')[2], ['Books', '', 'off…'], 'the value on its way, and nothing said to be done');
    await flip(w, page, 'p3');
    assert.equal(busy.checked, false);
    go(); await w.settle();
    assert.deepEqual([w.did, rows(page, 'data-place')[2]], [[['place', 'p3', 'paused', 1]], ['Books', 'paused', 'off']]);
});

test('while a service is off its chats say so once, muted, and their switches wait; with its skill alone off the line names that skill', async (t) => {
    const w = await connections(t, slack()), page = await w.open('extensions/skill/slack_bot');
    const why = () => words(page.find('.connection-chats-off'));
    assert.equal(why(), '');
    await page.press(page.find('[data-service-switch]'));
    assert.deepEqual([lead(page)[0], why()], ['Switched off', 'While Slack is off, nothing is heard or said here.']);
    assert.deepEqual(rows(page, 'data-place'), [['Walks', '', 'on, locked'], ['Games', 'silent', 'on, locked'], ['Books', '', 'on, locked']], 'each keeps what was chosen for it');
    assert.deepEqual(page.all('[data-chat-switch]').map((node) => node.getAttribute('aria-describedby')), Array(3).fill(page.find('.connection-chats-off').id));
    assert.equal(page.all('.connections-row').filter((row) => row.querySelector('[data-place]')).every((row) => row.hasAttribute('data-quiet')), true);
    await page.press(page.find('[data-service-undo]'));
    assert.deepEqual([why(), rows(page, 'data-place')[1]], ['', ['Games', 'silent', 'on']]);
    w.host.skills = w.host.skills.map((row) => ({ ...row, enabled: false }));
    await w.shown('extensions'); await w.shown('extensions/skill/slack_bot');
    assert.deepEqual([lead(page)[0], why()], ['Partly on', 'While Slack bot is off, nothing is heard or said here.']);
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
    const docs = await w.open('extensions/server/docs'), named = w.host.title;
    w.host.servers = w.host.servers.filter((entry) => entry.id !== 'docs'); w.host.rows = w.host.rows.filter((row) => row.id !== 'docs'); w.host.revision += 1;
    await w.shown('extensions/server/docs');
    assert.deepEqual([words(docs.find('.connection-none')), w.host.title, Boolean(named)], ['Nothing is connected here now.', named, true], 'one taken away while its page stands keeps the name it had');
    docs.close();
    w.host.skills = []; w.host.connectors = []; w.host.services = []; w.host.servers = [server('docs')]; w.host.rows = [listed('docs')];
    const left = await w.open('extensions/skill/slack_bot');
    assert.deepEqual([left.find('[data-service-switch]'), rows(left, 'data-place').length], [null, 3]);
});
