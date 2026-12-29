// The sheet of connections, Settings › Extensions (extensions_sheet.js; docs/DESIGN.md §10 "A section with pages"): what a person
// reads on it, where each press leads, how one press mends what stopped, the sign-in that opens in a row and the search.
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';

import '../modules/settings.js';
import { createLayerStack } from '../modules/layers.js';
import { connections, connector, google, groupsOf, linesOf, listed, place, refused, server, signedIn, skill, stopped, words } from './helpers/connections_host.js';

const ready = (name, more = {}) => skill(name, { review_status: 'clean', executable_review: true, ...more });
/** What the accepted picture shows: Slack's server says whose it is and stopped, Mail has no account and no chat yet. */
const picture = () => ({
    skills: [ready('slack_bot', { title: 'Slack bot', connects: ['Slack'] }), ready('tg', { title: 'Telegram bot', connects: ['Telegram'] }), ready('mail', { title: 'Mail tools', connects: ['Mail'] }),
        ready('screen', { title: 'This computer', destination: 'host', catalog_pitch: 'Screen and keyboard' }), ready('weather', { title: 'Weather' }), ready('chess', { title: 'Chess', enabled: false })],
    servers: [server('slack', { destination: 'vendor:Slack' }), server('jira', { name: 'Jira' }), server('old', { name: 'Old wiki', enabled: false })],
    rows: [stopped('slack'), listed('jira', 41), listed('old', 0, { enabled: false })],
    connectors: [connector('slack_bot', 'Slack'), connector('tg', 'Telegram'), connector('mail', 'Mail')],
    places: [place('s1', 'slack_bot'), place('t1', 'tg', { circle_id: 'home' }), place('t2', 'tg')],
    services: [google('mail')],
});
const pages = (opened) => opened.filter(([kind]) => kind === 'page').map(([, path]) => path);

test('nothing connected: the search, the way to all servers and three rows, the shape every install has', async (t) => {
    const w = await connections(t, { skills: [ready('weather', { title: 'Weather' }), ready('chess', { title: 'Chess', enabled: false })] });
    Object.assign(w.heard, { sources: 5, catalog: 122 });
    const page = await w.open('extensions');
    assert.ok(page.find('[data-connections-search]'));
    const skills = (more) => ['Skills', [['1 on', 'Weather', ''], ['1 switched off', 'Chess', ''], ['Browse more', more, '']]];
    assert.deepEqual(groupsOf(page), [['Your work', [['All MCP servers', '0', '']]], skills('122 from 5 sources')]);
    assert.deepEqual([linesOf(page), page.find('[data-connections-note]').hidden, page.find('[data-connections-found]').hidden], [[], true, true]);
    assert.deepEqual(w.did, [], 'and nothing is asked of anybody because the page opened');
    w.heard.sourcesFailed = true;
    w.paint(); await w.settle();
    assert.deepEqual(groupsOf(page)[1], skills(''), 'a number that could not be read again is not said');
});

test('the group of your work ends with all MCP servers and their number, whatever they are part of, and leads to their page', async (t) => {
    const w = await connections(t, picture()), page = await w.open('extensions');
    assert.deepEqual(groupsOf(page)[1][1].at(-1), ['All MCP servers', '3', '']);
    const door = page.find('[data-connection-groups]').querySelector('[data-extensions-open="tools"]');
    await page.press(door);
    assert.deepEqual(w.opened, [['page', 'tools', door]]);
});

test('no list of the product shares a class with the rows of these pages: another list\'s styles would lay them out', () => {
    const css = readFileSync(new URL('../settings.css', import.meta.url), 'utf8'), modules = new URL('../modules/', import.meta.url);
    const ours = new Set(css.slice(css.indexOf('Settings › Extensions: the sheet of connections')).match(/\.connections?(?:-[a-z]+)*/g).map((name) => name.slice(1)));
    const pages = ['extensions_sheet.js', 'service_page.js', 'service_facts.js'];
    const drawn = readdirSync(modules).filter((name) => name.endsWith('.js') && !pages.includes(name)).flatMap((name) =>
        [...readFileSync(new URL(name, modules), 'utf8').matchAll(/class="([^"]*)"/g)].flatMap(([, names]) => names.split(/\s+/).filter((each) => ours.has(each)).map((each) => `${name}: ${each}`)));
    assert.ok(ours.has('connections-row'));
    assert.deepEqual(drawn, []);
});

test('each service is one row by what it is for: what stopped on top with its button, one fact at a row\'s end, what is off folded', async (t) => {
    const w = await connections(t, picture()), page = await w.open('extensions');
    assert.deepEqual(linesOf(page), [['Slack stopped', 'Its tools could not be listed', 'Reconnect']]);
    assert.deepEqual(groupsOf(page), [
        ['Where it talks', [['Slack', '!Stopped', ''], ['Telegram', '2 chats', ''], ['Mail', '', 'Connect']]],
        ['Your work', [['Jira', '41 tools', ''], ['Old wiki', '', ''], ['All MCP servers', '3', '']]],
        ['On this computer', [['This computer', 'Screen and keyboard', '']]],
        ['Skills', [['5 on', 'Weather', ''], ['1 switched off', 'Chess', ''], ['Browse more', '', '']]]]);
    assert.equal(words(page.find('.connection-off').querySelector('summary')), '1 switched off');
    assert.ok(page.find('.connection-off').querySelector('[data-extensions-open="extensions/server/old"]'), 'the one that is off has its page there');
    assert.deepEqual(w.did, []);
});

test('a row opens its service\'s page, a count its side of the skills, Browse more the catalog; the pressed control is where Back leads', async (t) => {
    const w = await connections(t, picture()), page = await w.open('extensions');
    for (const [path, more] of [['extensions/skill/slack_bot'], ['extensions/server/jira'], ['extensions/browse']]) {
        const door = page.find(`[data-extensions-open="${path}"]`);
        await page.press(door);
        assert.deepEqual(w.opened.splice(0), [['page', path, door], ...(more ? [more] : [])]);
    }
    const [on, off] = page.all('[data-side]');
    await page.press(on); await page.press(off);
    assert.deepEqual(w.opened.map(([kind, what]) => [kind, what]), [['side', 'on'], ['page', 'extensions/skills'], ['side', 'off'], ['page', 'extensions/skills']]);
});

test('one press mends: only that server is asked, once however often it is pressed, and its line says that it answers again, in its place', async (t) => {
    const facts = picture();
    facts.servers.push(server('wiki', { name: 'Wiki' }));
    facts.rows.push(stopped('wiki', { name: 'Wiki' }));
    const w = await connections(t, facts), page = await w.open('extensions');
    const line = page.find('[data-connection-line="server:slack"]'), button = line.querySelector('[data-line-act]');
    w.env.document.activeElement = button;
    let answer;
    const later = w.host.answer;
    w.host.answer = (body) => new Promise((resolve) => { answer = () => resolve(later(body)); });
    await page.press(button);
    assert.deepEqual([linesOf(page)[0], button.getAttribute('aria-disabled')], [['Slack stopped', 'Asking again...', 'Reconnect'], 'true']);
    await page.press(button);
    assert.deepEqual(w.did, [['ask', 'slack']]);
    answer(); await w.settle();
    assert.deepEqual(linesOf(page), [['Slack answers again', '11 tools', ''], ['Wiki stopped', 'Its tools could not be listed', 'Reconnect']], 'the other one still waits, with its button');
    assert.equal(page.find('[data-connection-line="server:slack"]'), line, 'the line kept its place');
    assert.deepEqual([line.dataset.tone, w.env.document.activeElement], ['ok', line], 'and the focus its button had');
    assert.equal(words(page.find('[data-connections-said]')), 'Slack answers again: 11 tools', 'a reader hears it');
    assert.deepEqual(groupsOf(page)[0][1][0], ['Slack', '1 chat', '']);
    // What a press was told belongs to its visit: come back later, and the line is gone.
    await w.shown('extensions/browse');
    await w.shown('extensions');
    assert.deepEqual(linesOf(page).map(([said]) => said), ['Wiki stopped']);
});

test('a server that answers again with a part of its list says so in amber, with no mark of a thing done', async (t) => {
    const w = await connections(t, picture()), page = await w.open('extensions');
    const whole = w.host.answer;
    w.host.answer = (body) => { whole(body); return { ok: true, status: 200, json: async () => ({ ok: true, complete: true, published: true, partial: true, server_id: body.server_id, tool_count: 4 }) }; };
    await page.press(page.find('[data-line-act]'));
    const line = page.find('[data-connection-line]');
    assert.deepEqual([linesOf(page)[0][0], line.dataset.tone, line.querySelector('[data-row-key="done"]')], ['Slack answers again', 'warn', null]);
});

test('what has to be corrected or signed in to is done on the server\'s own page; the sheet leads there', async (t) => {
    const facts = picture();
    facts.rows[0] = listed('slack', 0, { code: 'MCP_CONFIG_ERROR' });
    facts.rows[1] = listed('jira', 0, { name: 'Jira', sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } });
    const w = await connections(t, facts), page = await w.open('extensions');
    assert.deepEqual(linesOf(page).map(([said, , button]) => [said, button]), [['Slack stopped', 'Open']]);
    await page.press(page.find('[data-line-act]'));
    assert.deepEqual(groupsOf(page)[1][1][0], ['Jira', '', 'Connect'], 'a first sign-in is offered in the row, never as something broken');
    await page.press(page.find('[data-connect="extensions/server/jira"]'));
    assert.deepEqual([pages(w.opened), w.did], [['tools/slack', 'tools/jira'], []]);
});

test('Connect opens the sign-in its skill declares under the row; a refusal stays there and the rest of the sheet stays in use', async (t) => {
    const facts = picture();
    facts.services.push({ ...google('mail'), service: 'contacts', label: 'Contacts' });
    const w = await connections(t, facts), page = await w.open('extensions');
    const button = page.find('[data-connect="extensions/skill/mail"]');
    await page.press(button);
    const step = page.find('[data-connection-step]'), group = step.parentElement;
    assert.equal(group.children[group.children.indexOf(step) - 1].dataset.rowKey, 'extensions/skill/mail', 'under its own row');
    const blocks = () => step.querySelectorAll('[data-sign-in-part="head"]').map(words);
    assert.ok(blocks().length, 'the block its card has');
    assert.ok(blocks().every((words) => /Google/.test(words)), 'and of it the one service the row asked for');
    assert.equal(w.env.document.activeElement, step);
    // Something else is pressed and read meanwhile: the sign-in stands as it was.
    await page.press(page.find('[data-line-act]'));
    assert.deepEqual([w.did, page.find('[data-connection-step]') === step, blocks().length > 0], [[['ask', 'slack']], true, true]);
    await page.press(step.querySelector('[data-step-close]'));
    assert.deepEqual([page.find('[data-connection-step]'), w.env.document.activeElement], [null, button], 'closed, the focus is back on its button');
    // Signed in, the row asks for the next thing: where it talks.
    w.host.services = [google('mail', [signedIn('me@example.test')])];
    await w.shown('extensions');
    assert.deepEqual(groupsOf(page)[0][1][2], ['Mail', '', 'Choose where']);
});

test('a sign-in that ended is a line on top; its button opens the sign-in of that very account under the line', async (t) => {
    const facts = picture();
    facts.services = [google('mail', [signedIn('old@example.test'), refused('me@example.test')])];
    const w = await connections(t, facts), page = await w.open('extensions');
    const line = page.all('[data-connection-line]')[1];
    assert.deepEqual([linesOf(page)[1][0], linesOf(page)[1][2]], ['Mail needs sign-in again', 'Sign in again']);
    assert.match(linesOf(page)[1][1], /no longer accepts the sign-in for me@example\.test/);
    await page.press(line.querySelector('[data-line-act]'));
    const step = page.find('[data-connection-step]');
    assert.equal(step.parentElement, page.find('[data-connection-lines]'));
    assert.equal(step.parentElement.children.indexOf(step), 2);
    // Its account signed in again: the line has gone, and what the sign-in says stays until the owner closes it.
    w.host.services = [google('mail', [signedIn('old@example.test'), signedIn('me@example.test')])];
    await w.shown('extensions');
    assert.deepEqual([linesOf(page).length, page.find('[data-connection-step]')], [1, step]);
});

test('Cancel, Escape and the host\'s Back close the open sign-in alone, each with the focus back on what opened it', async (t) => {
    const layers = createLayerStack({ win: { addEventListener() {}, removeEventListener() {} }, history: null });
    const w = await connections(t, { ...picture(), layers }), page = await w.open('extensions');
    const connect = () => page.find('[data-connect="extensions/skill/mail"]'), step = () => page.find('[data-connection-step]');
    const cancel = () => {
        const body = step().querySelector('[data-step-body]');
        body.querySelector('[data-sign-in-groups]').children.forEach((group) => group.setAttribute('data-sign-in-group', 'google'));  // this document keeps `dataset` apart
        return body.fire('click', { target: body.querySelector('[data-sign-in-act="close"]') });
    };
    const ways = { cancel, close: () => page.press(step().querySelector('[data-step-close]')), escape: () => layers.back('escape'), back: () => layers.back('history') };
    for (const [name, close] of Object.entries(ways)) {
        await page.press(connect());
        assert.deepEqual([Boolean(step()), layers.size(), layers.page()?.back], [true, 1, undefined], 'the band has no Back where the page under it has none');
        await close(); await w.settle();
        assert.deepEqual([step(), layers.size(), w.env.document.activeElement === connect()], [null, 0, true], name);
    }
    // Put away with its page, it takes no Escape of the room; shown again, it is a layer again.
    await page.press(connect());
    await w.shown('extensions/skills');
    w.paint(); await w.settle();
    assert.equal(layers.size(), 0);
    await w.shown('extensions');
    assert.equal(layers.size(), 1);
});

test('the search finds services, chats, skills and the pages behind the sheet, and always ends with the two ways to more', async (t) => {
    const w = await connections(t, picture()), page = await w.open('extensions');
    const found = async (query) => { await page.type(query); return page.find('[data-connections-found]').querySelectorAll('.connections-row').map((row) => words(row.querySelector('.connection-name'))); };
    assert.deepEqual(await found('slack'), ['Slack', 'Browse more', 'Add a server by hand']);
    assert.equal(page.find('[data-connection-groups]').hidden, true);
    w.host.circles = [{ circle_id: 'home', name: 'Home' }];
    w.host.places.find((each) => each.place_id === 't1').circle = { circle_id: 'home' };
    w.env.window.dispatchEvent(new CustomEvent('ouro:places-changed', { detail: {} }));
    await w.settle();
    assert.deepEqual(await found('chat t1'), ['Chat t1', 'Browse more', 'Add a server by hand']);
    assert.equal(words(page.find('[data-connections-found]').querySelector('.connection-fact')), 'Home · Telegram', 'a chat found by its name says whose it is');
    w.host.circles = undefined;  // a host that knows no circles
    w.env.window.dispatchEvent(new CustomEvent('ouro:places-changed', { detail: {} }));
    await w.settle();
    assert.deepEqual([await found('chat t1'), words(page.find('[data-connections-found]').querySelector('.connection-fact'))], [['Chat t1', 'Browse more', 'Add a server by hand'], 'Telegram']);
    assert.deepEqual(await found('weat'), ['Weather', 'Browse more', 'Add a server by hand']);
    for (const words of ['mcp', 'mcp.json', 'timeout', 'client', 'Claude', 'cursor', 'refresh all', 'import']) assert.deepEqual(await found(words), ['All MCP servers', 'Browse more', 'Add a server by hand'], words);
    assert.deepEqual(await found('sources'), ['Sources', 'Browse more', 'Add a server by hand']);
    w.host.servers[1].name = 'Jira · team · a.long.address@example.test'; w.host.revision += 1;
    await w.shown('extensions');
    await found('jira');
    assert.equal(page.find('[data-connections-found]').querySelector('.connection-name').textContent, 'Jira ·\u00a0team ·\u00a0a.long.address@example.test', 'a name that takes a second line breaks before a dot, never after it');
    assert.deepEqual(await found('no such thing'), ['Browse more', 'Add a server by hand']);
    assert.equal(words(page.find('.connection-none')), 'Nothing here has these words.');
    // The two last rows carry the words on: Browse searches them, a new server begins at its form.
    await page.press(page.find('[data-browse]'));
    await page.press(page.find('[data-connections-found]').querySelector('[data-extensions-open="tools/+new"]'));
    assert.deepEqual([w.opened[0], pages(w.opened)], [['browse', 'no such thing'], ['tools/+new']]);
    // Enter opens the closest find; a skill without a row opens its card, and an empty field is the sheet again.
    w.opened.length = 0;
    const field = await page.type('weather');
    let kept = true;
    page.find('[data-connections-found]').querySelector('.connection-door').click = function click() { void page.press(this); };
    await field.fire('keydown', { key: 'Enter', preventDefault() { kept = false; } });
    await w.settle();
    assert.deepEqual([w.opened, kept], [[['skill card', 'weather']], false]);
    await page.type('');
    assert.deepEqual([page.find('[data-connection-groups]').hidden, page.find('[data-connections-found]').hidden], [false, true]);
});

test('a read that failed is said once with its Retry, and what was read stands; the client switched off is a quiet fact with its door', async (t) => {
    const facts = picture();
    const w = await connections(t, facts), page = await w.open('extensions');
    const note = page.find('[data-connections-note]'), retry = note.querySelector('[data-note-act]');
    w.host.fail.add('/api/mcp/status');
    await w.shown('extensions');
    assert.deepEqual([words(note.querySelector('[data-note-words]')), words(retry), linesOf(page), groupsOf(page)[1][1][0]],
        ['MCP status unavailable.', 'Retry', [], ['Jira', '', '']], 'nothing is said of a server that was not read');
    w.host.fail.clear();
    await page.press(retry);
    assert.deepEqual([note.hidden, linesOf(page).length], [true, 1]);
    w.host.enabled = false;
    await w.shown('extensions');
    assert.deepEqual([words(note.querySelector('[data-note-words]')), words(retry), linesOf(page), groupsOf(page)[1][1][0]], ['MCP servers are off.', 'Open', [], ['Jira', '', '']], 'one cause is said once, above the rows');
    await page.press(retry);
    assert.deepEqual(pages(w.opened), ['tools'], 'their switch is on the page of the servers; nothing here turns it');
});

test('sign-ins that could not be read are said with the same Retry; what was known of them stands and asks for nothing', async (t) => {
    const facts = picture();
    facts.services = [google('mail', [refused('me@example.test')])];
    const w = await connections(t, facts), page = await w.open('extensions');
    const note = page.find('[data-connections-note]'), retry = note.querySelector('[data-note-act]');
    assert.equal(linesOf(page).length, 2);
    w.host.fail.add('/api/sign-in/status');
    await w.shown('extensions');
    assert.deepEqual([words(note.querySelector('[data-note-words]')), words(retry), linesOf(page).map(([said]) => said), groupsOf(page)[0][1].find(([name]) => name === 'Mail')],
        ['The sign-ins could not be read.', 'Retry', ['Slack stopped'], ['Mail', 'me@example.test', '']]);
    w.host.fail.clear();
    await page.press(retry);
    assert.deepEqual([note.hidden, linesOf(page).length], [true, 2]);
});

test('while the saved servers are not read, what the status names is said and nothing asks a server that may be another by now', async (t) => {
    const w = await connections(t, { ...picture(), fail: new Set(['/api/settings']) }), page = await w.open('extensions');
    assert.deepEqual([words(page.find('[data-note-words]')), linesOf(page)], ['The MCP server settings could not be read.', [['slack stopped', 'Its tools could not be listed', '']]]);
    assert.deepEqual(groupsOf(page).find(([title]) => title === 'Your work')[1].at(-1), ['All MCP servers', '3', ''], 'their number is known all the same');
    w.host.fail.clear();
    await page.press(page.find('[data-note-act]'));
    assert.deepEqual([page.find('[data-connections-note]').hidden, linesOf(page)], [true, [['Slack stopped', 'Its tools could not be listed', 'Reconnect']]]);
});

test('a service keeps its shape while one of its skills waits to be removed; one that is that skill alone has gone, and no count and no search knows it', async (t) => {
    const facts = picture();
    facts.skills.push(ready('memo', { title: 'Memo' }));
    facts.services = [google('memo', [signedIn('me@example.test')])];
    facts.servers.push(server('reader', { skill: 'slack_bot', destination: 'vendor:Telegram' }));
    facts.rows.push(listed('reader'));
    const w = await connections(t, facts), page = await w.open('extensions');
    const all = groupsOf(page);
    assert.deepEqual([all[1][1].map(([name]) => name), all.at(-1)[1][0]], [['Jira', 'Memo', 'Old wiki', 'All MCP servers'], ['6 on', 'Weather', '']]);
    const leave = async (...names) => { w.heard.skills = w.heard.skills.map((each) => ({ ...each, leaving: names.includes(each.name), lifecycle_kind: 'uninstall', lifecycle_pending: names.includes(each.name) })); w.paint(); await w.settle(); };
    await leave('slack_bot');
    assert.deepEqual([groupsOf(page).slice(0, 3), groupsOf(page).at(-1)[1][0]], [all.slice(0, 3), ['5 on', 'Weather', '']], 'its server went to no other service');
    await leave('memo');
    assert.deepEqual([groupsOf(page)[1][1].map(([name]) => name), groupsOf(page).at(-1)[1][0]], [['Jira', 'Old wiki', 'All MCP servers'], ['5 on', 'Weather', '']]);
    await page.type('memo');
    assert.equal(words(page.find('.connection-none')), 'Nothing here has these words.');
});

test('a status of another list than the saved one is read once more with the list; still apart, it is said and no button is offered from it', async (t) => {
    const w = await connections(t, { ...picture(), statusRevision: 'list@0' });
    const page = await w.open('extensions');
    const reads = w.env.calls.filter((url) => url === '/api/mcp/status').length;
    assert.deepEqual([linesOf(page), words(page.find('[data-note-words]'))], [[], 'MCP status unavailable.'], 'a reused ID can name another server');
    await w.settle();
    assert.equal(w.env.calls.filter((url) => url === '/api/mcp/status').length, reads, 'and it is not read over and over');
    w.host.statusRevision = null;
    await page.press(page.find('[data-note-act]'));
    assert.deepEqual([linesOf(page).length, page.find('[data-connections-note]').hidden], [1, true]);
});

test('what another page did to a service is said where the person lands, until that page is left', async (t) => {
    const w = await connections(t, picture()), page = await w.open('extensions');
    const told = page.find('[data-connections-told]');
    w.env.window.dispatchEvent(new CustomEvent('ouro:connection-told', { detail: { words: 'Removed Jira.' } }));
    assert.deepEqual([words(told), told.hidden], ['Removed Jira.', false]);
    await w.shown('extensions', true);
    assert.equal(told.hidden, false, 'the same visit seen again');
    await w.shown('extensions/skills');
    await w.shown('extensions');
    assert.deepEqual([words(told), told.hidden], ['', true]);
});
