// The join of what Ouroboros is connected to (connections.js): which parts make one service, where it stands, what its row
// says, what stands above the rows and what the search finds. Every listing here is invented.
import assert from 'node:assert/strict';
import test from 'node:test';

import { normalizePlacesResponse } from '../modules/consciousness_api.js';
import { breakLines, findConnections, needsOwner, rowOf, rowWords, serviceNamed, serviceRows, servicesDeclared, skillCounts, stateWords, statusPairs } from '../modules/connections.js';
import { seenOf } from '../modules/mcp_mend.js';

const skill = (name, more = {}) => ({ name, title: more.title ?? name, enabled: true, permissions: [], connects: [], mcp_servers: [], ...more });
const server = (id, more = {}) => ({ id, name: more.name ?? id, enabled: true, transport: 'streamable_http', ...more });
const listed = (id, tool_count = 3, more = {}) => ({ id, name: more.name ?? id, enabled: true, tool_count, listed_at: '2026-12-28T10:00:00Z',
    latest_attempt: { ok: true, error: '' }, ...more });
const stopped = (id, more = {}) => listed(id, 11, { latest_attempt: { ok: false, error: 'timed out' }, ...more });
const status = (...servers) => ({ enabled: true, sdk_available: true, servers });
const connector = (name, label, more = {}) => ({ connector: name, contribution_id: 'place', label, destination: `vendor:${label}`, connect_mode: 'any',
    readiness: { text: 'Connector on', tone: 'ok' }, facts: ['any_message', 'direct_message'], ...more });
const place = (id, name, more = {}) => ({ place_id: id, connector: name, contribution_id: 'place', provider: name, label: `Chat ${id}`, state: 'active', revision: 1, ...more });
const places = (connectors, list = [], circles = []) => normalizePlacesResponse({ connectors, places: list, circles });
const google = (name, accounts = [], more = {}) => ({ skill: name, service: 'google', label: 'Google', optional: true, admission: '', scopes: [], accounts, ...more });
const signedIn = (label) => ({ key: label, label, state: 'signed_in', verified: true });
const refused = (label) => ({ key: label, label, state: 'sign_in_required', reason: 'refresh_rejected' });

const shape = (rows) => rows.map((row) => [row.group, row.name, row.parts.map((part) => `${part.kind}:${part.kind === 'skill' ? part.name : part.id}`).join(' ')]);
const says = (rows) => Object.fromEntries(rows.map((row) => [row.name, [rowWords(row).text, rowWords(row).owner, row.connect?.act || '']]));

test('nothing connected: no row, no line, no step', () => {
    for (const facts of [{}, { skills: [], servers: [], status: status(), signIn: { services: [] }, places: places([]) }]) {
        const rows = serviceRows(facts);
        assert.deepEqual([rows, breakLines(rows)], [[], []]);
    }
    assert.deepEqual(skillCounts([]), { on: { n: 0, names: [] }, off: { n: 0, names: [] } });
});

test('a hundred skills and nothing declared: they are two counts, and a server added by hand is a row of its own', () => {
    const skills = Array.from({ length: 100 }, (_, at) => skill(`skill_${String(at).padStart(3, '0')}`, { enabled: at % 5 !== 0 }));
    assert.deepEqual(serviceRows({ skills, servers: [], status: status(), signIn: { services: [] }, places: places([]) }), []);
    const counts = skillCounts(skills);
    assert.deepEqual([counts.on.n, counts.off.n, counts.on.names, counts.off.names],
        [80, 20, ['skill_001', 'skill_002', 'skill_003'], ['skill_000', 'skill_005', 'skill_010']]);
    const rows = serviceRows({ skills, servers: [server('docs', { name: 'Docs' })], status: status(listed('docs', 41)), signIn: { services: [] }, places: places([]) });
    assert.deepEqual(shape(rows), [['work', 'Docs', 'server:docs']]);
    assert.deepEqual([rows[0].path, rowWords(rows[0])], ['extensions/server/docs', { text: '41 tools', owner: false }]);
});

test('two skills of one service stand in its row, under the first spelling declared; a skill that names none or several stands alone', () => {
    const skills = [skill('slack_bot', { title: 'Slack bot', connects: ['Slack'] }), skill('slack_manners', { title: 'Good manners', destination: 'vendor:slack' }),
        skill('bridge', { title: 'Two bridges', connects: ['Matrix', 'Discord'] }), skill('weather', { title: 'Weather' })];
    const rows = serviceRows({ skills, servers: [], status: status(), places: places([connector('slack_bot', 'Slack')], [place('p1', 'slack_bot')]) });
    assert.deepEqual(shape(rows), [['talk', 'Slack', 'skill:slack_bot skill:slack_manners'], ['talk', 'Two bridges', 'skill:bridge']]);
    assert.deepEqual(servicesDeclared(skills[2]), ['Matrix', 'Discord']);
    assert.deepEqual(servicesDeclared({ connects: ['Slack'], destination: 'vendor:SLACK' }), ['Slack'], 'one service named twice is one');
    assert.deepEqual([serviceNamed('vendor: Slack '), serviceNamed('host'), serviceNamed('vendor:'), serviceNamed(undefined)], ['Slack', '', '', '']);
    assert.deepEqual([serviceNamed(['vendor:Slack']), serviceNamed(`vendor:${'a'.repeat(113)}`).length, serviceNamed(`vendor:${'a'.repeat(114)}`)], ['', 113, ''],
        'a word the host does not take joins nothing');
    assert.equal(skillCounts(skills, rows).on.n, 4, 'the count is of every installed skill, as on their page');
    assert.deepEqual(skillCounts(skills, rows).on.names, ['Weather'], 'its examples are the ones without a row');
});

test('a skill that only says which service it is about, with no chat, server or sign-in behind it, is no connection', () => {
    const rows = serviceRows({ skills: [skill('manners', { destination: 'vendor:Slack' })], servers: [], places: places([]) });
    assert.deepEqual(rows, []);
    // One that writes into the owner's chat from that service is: there the owner is talked with, though no place stands for it.
    const bridge = skill('telegram', { destination: 'vendor:Telegram', permissions: ['net', 'inject_chat'], catalog_pitch: 'Chat from your phone' });
    const [row] = serviceRows({ skills: [bridge], servers: [], places: places([]) });
    assert.deepEqual([row.group, row.name, rowWords(row).text, row.connect], ['talk', 'Telegram', 'Chat from your phone', null]);
});

test('a server bound to a skill stands in that skill\'s row whatever else it says; an unbound one goes by its own word, else alone', () => {
    const skills = [skill('jira', { title: 'Jira tools', connects: [] }), skill('slack_bot', { connects: ['Slack'] })];
    const servers = [server('jira_api', { skill: 'jira', transport: 'stdio', destination: 'vendor:Slack' }), server('slack_user', { name: 'Slack as you', destination: 'vendor:Slack' }),
        server('mac', { name: 'This machine', destination: 'host' }), server('plain', { name: 'Slack' })];
    const rows = serviceRows({ skills, servers, status: status(listed('jira_api'), listed('slack_user'), listed('mac', 1), listed('plain')), places: places([connector('slack_bot', 'Slack')]) });
    assert.deepEqual(shape(rows), [['talk', 'Slack', 'skill:slack_bot server:slack_user'], ['host', 'This machine', 'server:mac'],
        ['work', 'Jira tools', 'skill:jira server:jira_api'], ['work', 'Slack', 'server:plain']]);
    assert.equal(rowWords(rows[1]).text, '1 tool');
    // The skill it was bound to is gone: the server is still reachable, and nothing offers to switch a skill that is not there.
    const orphan = serviceRows({ skills: [], servers: [servers[0]], status: status(listed('jira_api')) });
    assert.deepEqual([shape(orphan), orphan[0].path], [[['work', 'Slack', 'server:jira_api']], 'extensions/server/jira_api']);
});

test('names that look alike join nothing: a stranger\'s server, a second connector and a sign-in\'s label stay where they were declared', () => {
    const skills = [skill('mail', { title: 'Mail', connects: ['Email'] }), skill('calendar', { title: 'Calendar' })];
    const servers = [server('mail', { name: 'Mail' }), server('Mail-2', { name: 'mail' }), server('google', { name: 'Google' })];
    const signIn = { services: [google('mail', [signedIn('me@example.com')]), google('calendar', [signedIn('me@example.com'), signedIn('work@example.com')])] };
    const rows = serviceRows({ skills, servers, status: status(listed('mail', 4), listed('mail_2', 5), listed('google', 6)), signIn, places: places([connector('mail', 'Email')], [place('p1', 'mail')]) });
    assert.deepEqual(shape(rows), [['talk', 'Email', 'skill:mail'], ['work', 'Calendar', 'skill:calendar'], ['work', 'Google', 'server:google'],
        ['work', 'Mail', 'server:mail'], ['work', 'mail', 'server:mail_2']]);
    assert.deepEqual(rows.map((row) => rowWords(row).text), ['1 chat', '2 accounts', '6 tools', '4 tools', '5 tools']);
    // Two folders of one name are two skills nobody can tell apart: neither speaks for a service, both are counted.
    const twins = [skill('mail', { connects: ['Email'], identity_collision: true }), skill('mail', { connects: ['Email'], identity_collision: true })];
    assert.deepEqual([serviceRows({ skills: twins, places: places([]) }), skillCounts(twins).on.n], [[], 2]);
});

test('no part stands in two rows and no part of a service is lost, on a listing of every kind at once', () => {
    const skills = [skill('a', { connects: ['X'] }), skill('b', { connects: ['x'] }), skill('c', { connects: ['X', 'Y'] }), skill('d', { destination: 'host' }), skill('e'), skill('f')];
    const servers = [server('s1', { skill: 'a' }), server('s2', { skill: 'e' }), server('s3', { destination: 'vendor:X' }), server('s4'), server('s5', { skill: 'gone', destination: 'vendor:Y' }), {}, 'text'];
    const rows = serviceRows({ skills, servers, status: status(), signIn: { services: [google('f')] }, places: places([connector('a', 'X'), connector('c', 'Y')], [place('p', 'a'), place('q', 'left')]) });
    const parts = rows.flatMap((row) => row.parts.map((part) => `${part.kind}:${part.kind === 'skill' ? part.name : part.id}`));
    assert.deepEqual([...parts].sort(), ['server:', 'server:s1', 'server:s2', 'server:s3', 'server:s4', 'server:s5', 'skill:a', 'skill:b', 'skill:c', 'skill:d', 'skill:e', 'skill:f']);
    assert.equal(new Set(parts).size, parts.length);
    assert.equal(new Set(rows.map((row) => row.path)).size, rows.length, 'and every row has a page of its own');
    assert.equal(rows.flatMap((row) => row.places).length, 2);
});

test('a connector that was removed leaves its chats a row with nothing to switch; another Ouroboros of the owner\'s is no connector', () => {
    const gone = { readiness: { text: 'Connector unavailable', tone: 'warn' } };
    const rows = serviceRows({ skills: [], servers: [], places: places([], [place('p1', 'slack_bot', { provider: 'slack', state: 'paused', ...gone }), place('peer', 'ouroboros')]) });
    assert.deepEqual([shape(rows), rows[0].path, rows[0].on, rows[0].connect, rowWords(rows[0]).text], [[['talk', 'slack', '']], 'extensions/skill/slack_bot', true, null, 'Connector unavailable']);
    assert.equal(rowOf(rows, 'extensions/skill/slack_bot'), rows[0]);
});

test('one part off: the row is on and says which part is off; with every part off it is off and waits for nothing', () => {
    const facts = (bot, user) => ({ skills: [skill('slack_bot', { connects: ['Slack'], enabled: bot })],
        servers: [server('slack', { destination: 'vendor:Slack', enabled: user })], status: status(user ? listed('slack') : { ...stopped('slack'), enabled: false }),
        signIn: { services: [google('slack_bot', [refused('me@example.com')])] }, places: places([connector('slack_bot', 'Slack')], [place('p1', 'slack_bot')]) });
    const row = (...switches) => serviceRows(facts(...switches))[0];
    assert.deepEqual([row(false, true).on, rowWords(row(false, true))], [true, { text: 'Skill off', owner: false }]);
    assert.deepEqual([row(true, false).on, row(true, false).moves.map((move) => move.kind)], [true, ['ended']], 'the bot still needs its sign-in');
    assert.deepEqual([row(false, false).on, rowWords(row(false, false)), row(false, false).moves, breakLines([row(false, false)])],
        [false, { text: '', owner: false }, [], []]);
});

test('three breaks are three lines, one for each part, the stopped first; one that waits for its first sign-in is none', () => {
    const skills = [skill('mail', { connects: ['Email'] }), skill('cal', { title: 'Calendar' })];
    const servers = [server('atlas', { name: 'Atlas' }), server('slack', { name: 'Slack · my team', destination: 'vendor:Slack' }), server('zed', { name: 'Zed' }), server('fresh', { name: 'Fresh' })];
    const state = status(listed('atlas', 2, { name: 'Atlas', sign_in: { state: 'signed_in', reason: 'insufficient_scope' } }), stopped('slack', { name: 'Slack · my team' }),
        stopped('zed', { name: 'Zed', latest_attempt: { ok: true }, latest_call: { ok: false, code: 'MCP_TIMEOUT' } }),
        listed('fresh', 0, { name: 'Fresh', sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } }));
    const signIn = { services: [google('mail', [refused('me@example.com')]), google('cal', [signedIn('me@example.com')])] };
    const rows = serviceRows({ skills, servers, status: state, signIn, places: places([connector('mail', 'Email')], [place('p1', 'mail')]) });
    const lines = breakLines(rows, { status: state });
    assert.deepEqual(lines.map((line) => [line.said, line.why, line.act, line.button, line.tone]), [
        ['Slack stopped', 'its tools could not be listed', 'reconnect', 'Reconnect', 'warn'],
        ['Zed stopped', 'no answer in time', 'reconnect', 'Reconnect', 'warn'],
        ['Email needs sign-in again', undefined, 'account', 'Sign in again', 'warn'],
        ['Atlas needs more access', '', 'sign_in', 'Sign in again', 'warn']]);
    assert.match(lines[2].whyHtml, /Google<\/span> no longer accepts the sign-in for .*me@example\.com/, 'the card\'s own words');
    assert.deepEqual([lines[2].service.service, lines[2].account.key, lines[2].part.name], ['google', 'me@example.com', 'mail']);
    assert.deepEqual(says(rows), { Email: ['Sign-in ended', true, ''], Atlas: ['Needs more access', true, ''], Calendar: ['me@example.com', false, ''],
        Slack: ['Stopped', true, ''], Zed: ['Stopped', true, ''], Fresh: ['', false, 'server'] });
});

test('two broken servers of one service: one that answers again keeps its line and its word, the other still waits', () => {
    const servers = [server('slack_a', { name: 'As me', destination: 'vendor:Slack' }), server('slack_b', { name: 'As the bot', destination: 'vendor:Slack' })];
    const mends = new Map(), before = status(stopped('slack_a', { name: 'As me' }), stopped('slack_b', { name: 'As the bot' }));
    const lines = (state) => breakLines(serviceRows({ servers, status: state }), { mends, status: state }).map((line) => [line.key, line.said, line.act || '', line.why, line.tone]);
    assert.deepEqual(lines(before), [['server:slack_a', 'As me stopped', 'reconnect', 'its tools could not be listed', 'warn'],
        ['server:slack_b', 'As the bot stopped', 'reconnect', 'its tools could not be listed', 'warn']], 'several servers of a service go by their own names');
    mends.set('slack_a', { asking: { said: 'As me stopped', act: 'reconnect', button: 'Reconnect', why: '' } });
    assert.deepEqual(lines(before)[0], ['server:slack_a', 'As me stopped', 'reconnect', 'asking again...', 'warn']);
    const after = status(listed('slack_a', 11, { name: 'As me' }), before.servers[1]);
    mends.set('slack_a', { answers: true, text: '11 tools', tone: 'ok', seen: seenOf('', after.servers[0], after) });
    assert.deepEqual(lines(after), [['server:slack_a', 'As me answers again', '', '11 tools', 'ok'], ['server:slack_b', 'As the bot stopped', 'reconnect', 'its tools could not be listed', 'warn']]);
    assert.equal(rowWords(serviceRows({ servers, status: after })[0]).text, 'Stopped', 'the service is not mended by one of its servers');
    // The first status that says something newer ends the words of the press.
    const later = status(listed('slack_a', 12, { name: 'As me', listed_at: '2026-12-28T12:00:00Z' }), before.servers[1]);
    assert.deepEqual(lines(later).map(([key]) => key), ['server:slack_b']);
});

test('a status of another list says nothing of these servers: no state, no step, no line', () => {
    const servers = [server('docs', { name: 'Docs, the new one' })];
    const other = { ...status(stopped('docs')), server_list_token: 'list@1' };
    const rows = serviceRows({ servers, token: 'list@2', status: other });
    assert.deepEqual([rows[0].name, rowWords(rows[0]), rows[0].parts[0].waits, breakLines(rows, { status: other, token: 'list@2' })],
        ['Docs, the new one', { text: '', owner: false }, 'unread', []]);
    assert.deepEqual([statusPairs(other, 'list@2'), statusPairs(other, 'list@1'), statusPairs(status(), 'list@2'), statusPairs(other, ''), statusPairs(null, 'x')], [false, true, true, true, true]);
    assert.equal(rowWords(serviceRows({ servers, token: 'list@1', status: other })[0]).text, 'Stopped');
});

test('the MCP client off or missing is no fact of a row, whose own switch stands: it is said once for all of them (noteOf)', () => {
    const servers = [server('docs'), server('old', { enabled: false }), server('slack', { destination: 'vendor:Slack' })];
    const skills = [skill('slack_bot', { connects: ['Slack'] })], where = places([connector('slack_bot', 'Slack')], [place('p1', 'slack_bot'), place('p2', 'slack_bot')]);
    const off = { ...status(stopped('docs'), { ...listed('old'), enabled: false }, stopped('slack')), enabled: false };
    const rows = serviceRows({ skills, servers, status: off, places: where });
    assert.deepEqual(rows.map((row) => [row.name, row.on, rowWords(row).text]), [['Slack', true, '2 chats'], ['docs', true, ''], ['old', false, '']]);
    assert.deepEqual(rows.map(stateWords), ['Talks in 2 chats', 'On', 'Switched off']);
    assert.deepEqual(rows.flatMap((row) => row.parts.filter((part) => part.kind === 'server').map((part) => part.waits)), ['off', 'off', 'off']);
    assert.deepEqual(breakLines(rows, { status: off }), []);
    assert.equal(serviceRows({ servers, status: { ...status(), sdk_available: false } })[0].parts[0].waits, 'missing');
});

test('while the saved settings are not read, the servers the status names stand as rows without a word of whose they are', () => {
    const rows = serviceRows({ skills: [skill('jira', { title: 'Jira tools' })], servers: null, status: status(listed('jira_api', 41, { name: 'Jira' }), { ...listed('old', 0), enabled: false }) });
    assert.deepEqual([shape(rows), rows.map((row) => row.on), rowWords(rows[0]).text], [[['work', 'Jira', 'server:jira_api'], ['work', 'old', 'server:old']], [true, false], '41 tools']);
    assert.deepEqual(serviceRows({ skills: [], servers: null, status: null }), []);
});

test('servers that share an ID are one part without a switch, and so are entries without one; both lead to where they are corrected', () => {
    const servers = [server('docs', { name: 'Docs' }), server('docs', { name: 'Docs too', enabled: false }), { transport: 'stdio' }, null];
    const state = status({ id: 'docs', name: 'Docs', enabled: true, tool_count: 0, code: 'MCP_ID_AMBIGUOUS', configured_count: 2 });
    const rows = serviceRows({ servers, status: state });
    assert.deepEqual(rows.map((row) => [row.name, row.path, row.on, row.parts[0].lock]), [['An MCP server', 'tools', false, 'shared'], ['Docs', 'extensions/server/docs', true, 'shared']]);
    const [line] = breakLines(rows, { status: state });
    assert.deepEqual([line.act, line.button, line.part.path], ['open', 'Open', 'tools/docs']);
    assert.match(line.why, /^2 saved servers use this ID/);
});

test('the first step of a service: its sign-in, then its first chat, a server\'s own sign-in; none where something works, waits or is unread', () => {
    const mail = skill('mail', { title: 'Email', connects: ['Email'] }), here = places([connector('mail', 'Email')]);
    const step = (facts) => serviceRows({ skills: [mail], servers: [], status: status(), ...facts })[0]?.connect;
    assert.deepEqual(step({ signIn: { services: [google('mail')] }, places: here }), { act: 'sign-in', skill: 'mail', service: 'google' });
    assert.equal(step({ signIn: { services: [google('mail', [signedIn('me@example.com')])] }, places: here }).act, 'place', 'signed in: where it talks comes next');
    assert.equal(step({ signIn: { services: [] }, places: here }).connector.connector, 'mail');
    assert.equal(step({ signIn: { services: [google('mail')] }, places: places([connector('mail', 'Email')], [place('p1', 'mail')]) }), null, 'it talks already');
    assert.equal(step({ signIn: { services: [google('mail')] }, places: null }), null, 'an unread fact offers nothing from its absence');
    assert.equal(step({ signIn: { services: [google('mail', [], { admission: 'not_reviewed' })] }, places: places([connector('mail', 'Email', { readiness: { text: 'Review required', tone: 'warn' } })]) }), null);
    assert.equal(step({ skills: [{ ...mail, enabled: false }], signIn: { services: [google('mail')] }, places: here }), null, 'nor one that is off');
    assert.equal(step({ look: () => ({ needs: true }), signIn: { services: [google('mail')] }, places: here }), null, 'nor one whose skill waits for the owner');
    const fresh = status(listed('docs', 0, { sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } }));
    const [row] = serviceRows({ servers: [server('docs')], status: fresh });
    assert.deepEqual([row.connect.act, row.connect.part.path, rowWords(row)], ['server', 'tools/docs', { text: '', owner: false }]);
    // Beside a server that works, the one never signed in is said in words: the row leads to the service's page.
    const two = serviceRows({ servers: [server('docs', { destination: 'vendor:Docs' }), server('more', { destination: 'vendor:Docs' })], status: status(...fresh.servers, listed('more')) });
    assert.deepEqual([two[0].connect, rowWords(two[0])], [null, { text: 'Needs sign-in', owner: true }]);
    // The owner's own Telegram bot is a second way into a connector's chats, never the first step of the connector.
    const bot = skill('telegram-bot', { connects: ['Telegram'] });
    assert.equal(step({ skills: [bot], signIn: { services: [] }, places: places([connector('telegram-bot', 'Telegram', { contribution_id: 'owner_bot' })]) }), null);
});

test('a row says a fact where nothing waits: its chats or places, a connector that does not run, its catalog\'s words, its tools, its account', () => {
    const word = (facts) => rowWords(serviceRows({ status: status(), ...facts })[0]).text;
    const two = [place('p1', 'bot'), place('p2', 'bot')], bot = skill('bot', { connects: ['Hub'], catalog_pitch: 'Follows your issues' });
    assert.equal(word({ skills: [bot], places: places([connector('bot', 'Hub')], two) }), '2 chats');
    assert.equal(word({ skills: [bot], places: places([connector('bot', 'Hub', { facts: ['new_issue', 'mention'] })], two) }), '2 places');
    assert.equal(word({ skills: [bot], places: places([connector('bot', 'Hub', { readiness: { text: 'Connector not running', tone: 'warn' } })], two) }), 'Connector not running');
    const docs = { servers: [server('docs', { skill: 'bot' }), server('more', { skill: 'bot' })], status: status(listed('docs', 40), listed('more', 1)) };
    assert.equal(word({ skills: [{ ...bot, connects: [] }], ...docs }), 'Follows your issues');
    assert.equal(word({ skills: [{ ...bot, connects: [], catalog_pitch: '' }], ...docs }), '41 tools');
    assert.equal(word({ skills: [skill('cal')], signIn: { services: [google('cal', [signedIn('me@example.com')])] } }), 'me@example.com');
    assert.equal(word({ skills: [skill('cal')], signIn: { services: [google('cal', [signedIn('me@example.com')])] }, look: () => ({ needs: true }) }), 'Needs you');
});

test('the groups follow each other as the sheet draws them, and a service that is still to be connected stands last in its own', () => {
    const skills = [skill('a_mail', { connects: ['A mail'] }), skill('slack', { connects: ['Slack'] }), skill('desktop', { title: 'Computer control', destination: 'host' })];
    const rows = serviceRows({ skills, servers: [server('b', { name: 'beta' }), server('a', { name: 'Alpha' })], status: status(listed('a'), listed('b')), signIn: { services: [] },
        places: places([connector('a_mail', 'A mail'), connector('slack', 'Slack')], [place('p1', 'slack')]) });
    assert.deepEqual(rows.map((row) => [row.group, row.name]), [['talk', 'Slack'], ['talk', 'A mail'], ['host', 'Computer control'], ['work', 'Alpha'], ['work', 'beta']]);
});

test('an address names one part and finds the row it stands in, also after a word declared later joined it to another', () => {
    const skills = [skill('a bot', { connects: ['Slack'] })], servers = [server('slack_user')];
    const apart = serviceRows({ skills, servers, status: status() });
    assert.deepEqual([rowOf(apart, 'extensions/skill/a%20bot').name, rowOf(apart, 'extensions/server/slack_user').name], ['Slack', 'slack_user']);
    assert.equal(apart[0].path, 'extensions/skill/a%20bot');
    const joined = serviceRows({ skills, servers: [server('slack_user', { destination: 'vendor:Slack' })], status: status() });
    assert.equal(rowOf(joined, 'extensions/server/slack_user'), rowOf(joined, 'extensions/skill/a%20bot'));
    assert.deepEqual([rowOf(joined, 'extensions/server/gone'), rowOf(joined, 'extensions/skill/slack_user'), rowOf(joined, 'extensions'), rowOf(joined, 'extensions/skill/%')], [null, null, null, null]);
});

test('paused chats are not counted as talking, and a whole account is no one chat', () => {
    const bot = skill('bot', { connects: ['Hub'] }), chat = (id, more = {}) => place(id, 'bot', { conversation_id: id, account_id: 'T1', ...more });
    const said = (...list) => { const [row] = serviceRows({ skills: [bot], servers: [], places: places([connector('bot', 'Hub')], list) }); return [rowWords(row).text, stateWords(row)]; };
    assert.deepEqual(said(chat('p1'), chat('p2', { state: 'paused' }), chat('p3', { state: 'silent' })), ['2 chats', 'Talks in 2 chats']);
    assert.deepEqual(said(chat('p1', { state: 'paused' }), chat('p2', { state: 'paused' })), ['Paused', 'Paused']);
    assert.deepEqual(said(chat('p1'), place('all', 'bot', { account_id: 'T1', scope: 'account' })), ['2 places', 'Works in 2 places']);
    assert.deepEqual(said(chat('p1'), place('all', 'bot', { account_id: 'T1', state: 'paused' })), ['1 chat', 'Talks in 1 chat'], 'a paused account is counted nowhere');
});

test('one quiet cause of all the chats, and the skill that needs the owner, are said whatever else the head says', () => {
    const quiet = { word: 'The allowance is spent', cause: 'allowance' }, bot = skill('bot', { title: 'Team bot', connects: ['Slack'] });
    const facts = { skills: [bot], servers: [server('slack', { destination: 'vendor:Slack' })], places: places([connector('bot', 'Slack')], [place('p1', 'bot', { quiet }), place('p2', 'bot', { quiet })]) };
    assert.equal(stateWords(serviceRows({ ...facts, status: status(listed('slack')) })[0]), 'Talks in 2 chats · The allowance is spent');
    assert.equal(stateWords(serviceRows({ ...facts, status: status(stopped('slack')) })[0]), 'On · The allowance is spent', 'also where a server stopped');
    const needs = serviceRows({ ...facts, status: status(listed('slack')), look: () => ({ needs: true }) })[0];
    assert.deepEqual([stateWords(needs), needsOwner(needs).title, rowWords(needs)], ['On · The allowance is spent', 'Team bot', { text: 'Needs you', owner: true }]);
});

test('the warning of the owner\'s own bot is a row\'s word where a chat goes through it, and none of its business while it only could be', () => {
    const bot = skill('telegram-bot', { connects: ['Telegram'] }), idle = { readiness: { text: 'Bridge not running', tone: 'warn' }, contribution_id: 'owner_bot' };
    const both = [connector('telegram-bot', 'Telegram'), connector('telegram-bot', 'Telegram', idle)];
    const word = (...list) => rowWords(serviceRows({ skills: [bot], places: places(both, list) })[0]).text;
    assert.equal(word(place('p1', 'telegram-bot')), '1 chat');
    assert.equal(word(place('p1', 'telegram-bot'), place('p2', 'telegram-bot', idle)), 'Bridge not running');
    assert.equal(word(place('p1', 'telegram-bot'), place('p2', 'telegram-bot', { ...idle, state: 'paused' })), '1 chat');
});

test('accounts are counted by who they are and not by their label; a sign-in a skill cannot work without is owed beside another one', () => {
    const two = [skill('mail'), skill('cal')], rows = (services, skills = two.slice(0, 1)) => serviceRows({ skills, signIn: { services }, status: status() });
    const work = (key) => ({ ...signedIn('Work'), key });
    assert.equal(rowWords(rows([google('mail', [work('a'), work('b')])])[0]).text, '2 accounts');
    const joined = serviceRows({ skills: two.map((each) => ({ ...each, destination: 'vendor:Google' })), signIn: { services: [google('mail', [work('a')]), google('cal', [work('a')])] } });
    assert.equal(rowWords(joined[0]).text, 'Work', 'one account two skills of the service hold is one');
    const second = { ...google('mail'), service: 'contacts', label: 'Contacts' };
    assert.deepEqual(rows([google('mail', [work('a')]), { ...second, optional: false }])[0].connect, { act: 'sign-in', skill: 'mail', service: 'contacts' });
    assert.equal(rows([google('mail', [work('a')]), second])[0].connect, null, 'an optional one is not');
});

test('sign-ins that could not be read again keep their accounts and ask for nothing', () => {
    const skills = [skill('mail', { title: 'Mail' }), skill('cal', { title: 'Calendar' })], services = [google('mail', [refused('me@example.com')]), google('cal')];
    const read = serviceRows({ skills, signIn: { services } }), stale = serviceRows({ skills, signIn: { services, stale: true } });
    assert.deepEqual([read.map((row) => rowWords(row).text), breakLines(read).length, read.map((row) => row.connect?.act || '')], [['Sign-in ended', ''], 1, ['', 'sign-in']]);
    assert.deepEqual([stale.map((row) => [row.name, rowWords(row).text]), breakLines(stale), stale.map((row) => row.connect)], [[['Calendar', ''], ['Mail', 'me@example.com']], [], [null, null]]);
    // Never read at all, nobody knows whether a service has to be signed in to first: it offers no step.
    const chat = { skills: [skill('chat', { connects: ['Chat'] })], places: places([connector('chat', 'Chat')]) };
    assert.deepEqual([serviceRows(chat)[0].connect, serviceRows({ ...chat, signIn: { services: [] } })[0].connect?.act], [null, 'place']);
});

test('a server is not pressed while the saved list is not read, and one bound to a skill waits alone until the skills are', () => {
    const away = status(stopped('slack', { name: 'Slack' })), [row] = serviceRows({ skills: [], servers: null, status: away }), [line] = breakLines([row], { status: away });
    assert.deepEqual([row.parts[0].lock, line.said, line.act, line.tone], ['unread', 'Slack stopped', '', 'warn'], 'what it says is said, and no button asks the server that may stand there now');
    const bound = [server('read', { skill: 'a', destination: 'vendor:Mail' })], mail = skill('b', { destination: 'vendor:Mail' });
    assert.deepEqual(shape(serviceRows({ skills: null, servers: bound })), [['work', 'read', 'server:read']]);
    assert.deepEqual(shape(serviceRows({ skills: [skill('a', { title: 'Chat' }), mail], servers: bound })), [['work', 'Chat', 'skill:a server:read']]);
    // Saved with a label alone, it goes by that, as the loader names it.
    assert.equal(serviceRows({ servers: [{ ...server('my_feed'), name: undefined, label: 'Press room' }] })[0].name, 'Press room');
});

test('the search finds a service by any name of its parts, a chat by its own and a skill without a row, the closest first', () => {
    const skills = [skill('slack_bot', { title: 'Team bot', connects: ['Slack'] }), skill('weather', { title: 'Weather' }), skill('slacker', { title: 'Slacker news', enabled: false })];
    const servers = [server('jira_api', { name: 'Atlassian' })], where = places([connector('slack_bot', 'Slack')], [place('p1', 'slack_bot', { label: 'Slack walks' }), place('p2', 'slack_bot', { label: 'Garden' }), place('p3', 'ouroboros', { label: 'Garden too' })]);
    const signIn = { services: [google('slack_bot', [signedIn('me@example.com')])] };
    const rows = serviceRows({ skills, servers, status: status(), signIn, places: where });
    const found = (query) => { const hits = findConnections(query, { rows, places: where, skills }); return [hits.rows.map((row) => row.name), hits.places.map((each) => each.id), hits.skills.map((each) => each.name)]; };
    assert.deepEqual(found('slack'), [['Slack'], ['p1'], ['slacker']]);
    assert.deepEqual(found('jira api'), [['Atlassian'], [], []], 'a server by its ID, as a message elsewhere names it');
    assert.deepEqual(found('team BOT'), [['Slack'], [], []]);
    assert.deepEqual(found('me@example'), [['Slack'], [], []]);
    assert.deepEqual(found('garden'), [[], ['p2'], []]);
    assert.deepEqual(found('weath'), [[], [], ['weather']]);
    assert.deepEqual([found('no such thing'), found('  ')], [[[], [], []], [[], [], []]]);
});
