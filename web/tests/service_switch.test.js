// One press for a whole service (service_switch.js): which switches it turns, in what order, and what stands when one of them
// refuses, waits in the skills' queue or was changed by somebody else meanwhile.
import assert from 'node:assert/strict';
import test from 'node:test';

import { partsHeld, partsToTurn, turnParts } from '../modules/service_switch.js';
import { forgetSettingRows } from '../modules/settings_controls.js';
import { readSkills } from '../modules/settings_extension_forms.js';
import { setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const server = (id, on, more = {}) => ({ kind: 'server', id, name: id, on, lock: '', ...more });
const skill = (name, on, more = {}) => ({ kind: 'skill', name, title: name, on, lock: '', ...more });

/** The host: one saved list with its revision, the installed skills and their queue; `did` is what was asked of it, in order. */
function host(t, { servers = [], skills = {}, answer = null } = {}) {
    forgetSettingRows();
    const env = setup(t), did = [];
    const kept = { list: servers, revision: 1, skills, queue: { events: [], active: null } };
    const document = () => ({ MCP_SERVERS: kept.list, _meta: { tokens: { MCP_SERVERS: `list@${kept.revision}` }, effects: { MCP_SERVERS: 'now' } } });
    env.routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') return response(document());
        const body = JSON.parse(init.body);
        did.push(body.MCP_SERVERS.map((entry) => `${entry.id || '-'}:${entry.enabled}`).join(' '));
        if (body.if_unchanged.MCP_SERVERS !== `list@${kept.revision}`) return response({ code: 'settings_changed_elsewhere', error: 'MCP_SERVERS changed' }, 409);
        const landed = () => { kept.list = body.MCP_SERVERS; kept.revision += 1; return { ok: true, status: 'saved', changes: { MCP_SERVERS: { withheld: 'structure', token: `list@${kept.revision}` } } }; };
        return answer ? answer(landed) : response(landed());
    });
    env.routes.set('/api/extensions', async () => response({ skills: Object.entries(kept.skills).map(([name, enabled]) => ({ name, enabled })), live: {} }));
    env.routes.set('/api/skills/lifecycle-queue', async () => response(kept.queue));
    const turn = async (name, on, { say } = {}) => { did.push(`${name}:${on}`); kept.skills[name] = on; say?.(`${name} is ${on ? 'on' : 'off'}`, 'ok'); return { ok: true }; };
    return { kept, did, turn, revision: () => `list@${kept.revision}` };
}
const entry = (id, enabled, more = {}) => ({ id, name: id, enabled, transport: 'streamable_http', url: `https://${id}.example.test/mcp`, ...more });
const names = (parts) => parts.map((part) => part.id || part.name);

test('Off writes the servers of a service once and then turns its skills; On goes the other way; what is there already is not asked again', async (t) => {
    const w = host(t, { servers: [entry('docs', true), entry('slack', true), entry('slack_two', false, { note: 'kept' }), entry('slack_three', true)], skills: { bot: true, manners: false } });
    const parts = [skill('bot', true), skill('manners', false), server('slack', true), server('slack_two', false), server('slack_three', true)];
    const off = await turnParts(parts, false, { ...w });
    assert.deepEqual(w.did, ['docs:true slack:false slack_two:false slack_three:false', 'bot:false'], 'one write, the neighbour as it was, then the skill');
    assert.deepEqual([names(off.done), off.failed, off.warning], [['slack', 'slack_three', 'bot'], null, '']);
    assert.equal(w.kept.list[2].note, 'kept', 'an entry is changed in its switch alone');
    w.did.length = 0;
    const on = await turnParts(parts.map((part) => ({ ...part, on: false })), true, { ...w });
    assert.deepEqual(w.did, ['bot:true', 'manners:true', 'docs:true slack:true slack_two:true slack_three:true'], 'later On turns every part on');
    assert.deepEqual([names(on.done), on.failed], [['bot', 'manners', 'slack', 'slack_two', 'slack_three'], null]);
    // The list holds it already (another window was first): nothing is posted, and the part stands where it was asked to.
    w.did.length = 0;
    assert.deepEqual([names((await turnParts([server('slack', false)], true, { ...w })).done), w.did], [['slack'], []]);
});

test('a list that changed since it was drawn is not written: neither one changed elsewhere nor one whose ID names no entry or several', async (t) => {
    for (const [list, revision] of [[[entry('slack', true)], 'list@0'], [[entry('docs', true)], 'list@1'], [[entry('slack', true), entry('Slack', false)], 'list@1']]) {
        const w = host(t, { servers: list, skills: { bot: true } });
        const { done, failed } = await turnParts([skill('bot', true), server('slack', true)], false, { ...w, revision: () => revision });
        assert.deepEqual([done, failed.part.id, w.did], [[], 'slack', []], 'nothing is written, and the skill after it is not turned');
        assert.equal(failed.words, 'The saved servers changed elsewhere. Here they are as they stand now.');
    }
});

test('the first refusal stops the walk with what was done kept; a question the owner cancelled is no failure', async (t) => {
    const w = host(t, { servers: [entry('slack', true)], skills: { bot: true, manners: true } });
    const parts = [skill('bot', true), skill('manners', true), server('slack', true)];
    const refuse = (error) => async (name) => { w.did.push(name); throw error; };
    const stopped = await turnParts(parts, false, { ...w, turn: refuse(new Error('It is being updated now.')) });
    assert.deepEqual([names(stopped.done), stopped.failed.part.name, stopped.failed.words, w.did], [['slack'], 'bot', 'It is being updated now.', ['slack:false', 'bot']]);
    const cancelled = await turnParts([skill('bot', false)], true, { ...w, turn: refuse(Object.assign(new Error('Cancelled.'), { cancelled: true })) });
    assert.deepEqual([cancelled.done, cancelled.failed.words], [[], '']);
});

test('a queued job is no switch yet: the walk waits for its end and for a listing read after it, and says neither before', async (t) => {
    const w = host(t, { servers: [entry('slack', false)], skills: { bot: false } });
    const told = [], pending = async (name) => { w.did.push(`${name}:queued`); return { ok: true, pending: true, job_id: 'job-1', message: 'Installing its packages…' }; };
    w.kept.queue.active = { id: 'job-1', status: 'running' };
    let answer = null;
    const walk = turnParts([skill('bot', false), server('slack', false)], true, { ...w, turn: pending, tell: (words) => told.push(words) }).then((result) => { answer = result; });
    await settle();
    assert.deepEqual([answer, w.did, told], [null, ['bot:queued'], ['', 'Installing its packages…']], 'its server waits with it');
    await readSkills();  // something else was read meanwhile: the job still runs
    await settle();
    assert.equal(answer, null);
    w.kept.queue = { events: [{ id: 'job-1', status: 'succeeded' }], active: null };
    w.kept.skills.bot = true;
    await readSkills();
    await walk;
    assert.deepEqual([names(answer.done), answer.failed, w.did.at(-1)], [['bot', 'slack'], null, 'slack:true']);
    // A job that failed leaves its part where it was, in the job's own words; one the queue lost is judged by the listing.
    for (const [events, words] of [[[{ id: 'job-1', status: 'failed', error: 'Its key was not granted.' }], 'Its key was not granted.'], [[], 'It did not finish.']]) {
        w.kept.queue = { events, active: null };
        w.kept.skills.bot = false;
        const failed = await turnParts([skill('bot', false)], true, { ...w, turn: pending });
        assert.deepEqual([failed.done, failed.failed.words], [[], words]);
    }
});

test('a reply that was lost is settled by the list itself; a save that landed with a warning is done, and the warning is told', async (t) => {
    const lost = host(t, { servers: [entry('slack', true)], answer: (landed) => { landed(); throw new TypeError('Failed to fetch'); } });
    const landed = await turnParts([server('slack', true)], false, { ...lost });
    assert.deepEqual([names(landed.done), landed.failed, lost.kept.list[0].enabled], [['slack'], null, false]);
    const never = host(t, { servers: [entry('slack', true)], answer: () => { throw new TypeError('Failed to fetch'); } });
    const unknown = await turnParts([server('slack', true)], false, { ...never });
    assert.deepEqual([unknown.done, unknown.failed.part.id, never.kept.list[0].enabled], [[], 'slack', true]);
    assert.ok(unknown.failed.words, 'and says that nothing is confirmed');
    const warned = host(t, { skills: { bot: false } });
    const on = await turnParts([skill('bot', false)], true, { ...warned, turn: async (name, _on, { say }) => { warned.kept.skills[name] = true; say('Bot is on — it couldn’t start', 'warn'); return { ok: true }; } });
    assert.deepEqual([names(on.done), on.warning], [['bot'], 'Bot is on — it couldn’t start']);
});

test('a part whose switch does not move is left out of the walk and named with its reason', () => {
    const parts = [skill('bot', true, { title: 'Team bot', lock: 'Required by your organization.' }), server('slack', true, { lock: 'shared' }), server('docs', true)];
    assert.deepEqual(names(partsToTurn(parts, false)), ['docs']);
    assert.deepEqual(partsHeld(parts, false), ['Team bot stays on: Required by your organization.', 'slack stays on: several saved servers use its ID.']);
    assert.deepEqual(partsHeld(parts, true), [], 'nothing is said of a part that is there already');
});
