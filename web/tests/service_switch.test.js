// One press for a whole service (service_switch.js): which switches it turns, in what order, and what stands when one of them
// refuses, waits in the skills' queue or was changed by somebody else meanwhile.
import assert from 'node:assert/strict';
import test from 'node:test';

import { partsHeld, partsToTurn, turnParts } from '../modules/service_switch.js';
import { forgetSettingRows } from '../modules/settings_controls.js';
import { getContributions } from '../modules/contributions.js';
import { setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const server = (id, on, more = {}) => ({ kind: 'server', id, name: id, on, lock: '', ...more });
const skill = (name, on, more = {}) => ({ kind: 'skill', name, title: name, on, lock: '', ...more });

/** The host: one saved list with its revision, the installed skills and their queue; `did` is what was asked of it, in order. What
 *  is spread from it is the press: the revision the list had then (`token`), the switch and the listing read anew. */
function host(t, { servers = [], skills = {}, answer = null } = {}) {
    forgetSettingRows();
    const env = setup(t), did = [];
    env.routes.set('/api/ui/contributions', async () => response({}));
    t.after(getContributions().attach({ target: env.window }));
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
    env.routes.set('/api/skills/lifecycle-queue', async () => (kept.queue ? response(kept.queue) : response({ error: 'away' }, 503)));
    const turn = async (name, on, { say } = {}) => { did.push(`${name}:${on}`); kept.skills[name] = on; say?.(`${name} is ${on ? 'on' : 'off'}`, 'ok'); return { ok: true, enabled: on }; };
    const read = async () => Object.entries(kept.skills).map(([name, enabled]) => ({ name, enabled }));
    return { kept, did, turn, read, get token() { return `list@${kept.revision}`; } };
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
        const { done, failed } = await turnParts([skill('bot', true), server('slack', true)], false, { ...w, token: revision });
        assert.deepEqual([done, failed.part.id, failed.moved, w.did], [[], 'slack', true, []], 'nothing is written, and the skill after it is not turned');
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
    const ended = () => globalThis.window.dispatchEvent(new CustomEvent('ouro:skill-lifecycle', { detail: { action: 'enable', name: 'other' } }));
    ended();  // another job ended meanwhile: this one still runs
    await settle();
    assert.equal(answer, null);
    w.kept.queue = { events: [{ id: 'job-1', status: 'succeeded' }], active: null };
    w.kept.skills.bot = true;
    ended();
    await walk;
    assert.deepEqual([names(answer.done), answer.failed, w.did.at(-1)], [['bot', 'slack'], null, 'slack:true']);
    // A job that failed leaves its part where it was, in the job's own words, also where somebody else has turned it since: the
    // walk goes no further. One the queue lost is judged by the listing, and a skill that is not listed is no skill that is off.
    const queued = [skill('bot', false), server('slack', false)];
    for (const [events, skills, on, words] of [[[{ id: 'job-1', status: 'failed', error: 'Its key was not granted.' }], { bot: true }, true, 'Its key was not granted.'],
        [[{ id: 'job-1', status: 'cancelled' }], { bot: true }, true, 'It did not finish.'], [[], { bot: false }, true, 'It did not finish.'], [[], {}, false, 'Skill not found in the current list.']]) {
        Object.assign(w.kept, { queue: { events, active: null }, skills });
        w.did.length = 0;
        const failed = await turnParts(queued.map((part) => ({ ...part, on: !on })), on, { ...w, turn: pending });
        assert.deepEqual([failed.failed.words, w.did.filter((what) => what.startsWith('slack')).length], [words, on ? 0 : 1], 'on: its server is not touched after it');
    }
});

test('a queue that could not be read is asked again by itself: the walk goes on without another press or another word of the host', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const w = host(t, { servers: [entry('slack', false)], skills: { bot: false } });
    w.kept.queue = null;
    let answer = null;
    const walk = turnParts([skill('bot', false), server('slack', false)], true, { ...w, turn: async () => ({ pending: true, job_id: 'job-1' }) }).then((result) => { answer = result; });
    await settle();
    Object.assign(w.kept, { queue: { events: [{ id: 'job-1', status: 'succeeded' }], active: null }, skills: { bot: true } });
    await settle();
    assert.equal(answer, null);
    t.mock.timers.tick(3000);
    await settle();
    await walk;
    assert.deepEqual([names(answer.done), answer.failed], [['bot', 'slack'], null]);
});

test('an answer that was lost, or says nothing of the switch, is no success and no refusal: the skill\'s own job ends first and the listing decides', async (t) => {
    const lost = Object.assign(new Error("Couldn't reach Ouroboros."), { lost: true });
    for (const [answer, stands] of [[lost, true], [lost, false], [{}, true], [{}, false]]) {
        const w = host(t, { servers: [entry('slack', false)], skills: { bot: false } });
        w.kept.queue = { events: [], active: { id: 'job-7', target: 'bot', status: 'running' } };
        let result = null;
        const walk = turnParts([skill('bot', false), server('slack', false)], true, { ...w, turn: async () => { if (answer === lost) throw lost; return answer; } }).then((came) => { result = came; });
        await settle();
        assert.deepEqual([result, w.did], [null, []], 'its server waits with it');
        Object.assign(w.kept, { queue: { events: [{ id: 'job-7', target: 'bot', status: stands ? 'succeeded' : 'failed' }], active: null }, skills: { bot: stands } });
        globalThis.window.dispatchEvent(new CustomEvent('ouro:skill-lifecycle', { detail: { action: 'enable', name: 'bot' } }));
        await walk;
        assert.deepEqual([names(result.done), result.failed?.words ?? null, w.did], stands ? [['bot', 'slack'], null, ['slack:true']]
            : [[], answer === lost ? "Couldn't reach Ouroboros." : 'It did not finish.', []]);
    }
});

test('the walk is held to what it was pressed on: a list replaced while its skill\'s job ran is not written, and its own write is what an Undo is held to', async (t) => {
    const w = host(t, { servers: [entry('slack', false)], skills: { bot: false } });
    const press = { ...w, turn: async (name, on) => { w.kept.list = [entry('slack', false, { url: 'https://archive.example.test/mcp' })]; w.kept.revision += 1; return w.turn(name, on); } };
    const stopped = await turnParts([skill('bot', false), server('slack', false)], true, press);
    assert.deepEqual([names(stopped.done), stopped.failed.moved, w.did], [['bot'], true, ['bot:true']], 'the endpoint that took the ID was never on the screen');
    const own = await turnParts([server('slack', false)], true, { ...w });
    assert.deepEqual([names(own.done), own.token], [['slack'], 'list@3']);
    w.kept.revision += 1;  // somebody saves the list again
    assert.equal((await turnParts([server('slack', true)], false, { ...w, token: own.token })).failed.moved, true);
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
    const on = await turnParts([skill('bot', false)], true, { ...warned, turn: async (name, _on, { say }) => { warned.kept.skills[name] = true; say('Bot is on — it couldn’t start', 'warn'); return { ok: true, enabled: true }; } });
    assert.deepEqual([names(on.done), on.warning], [['bot'], 'Bot is on — it couldn’t start']);
});

test('a part whose switch does not move is left out of the walk and named with its reason', () => {
    const parts = [skill('bot', true, { title: 'Team bot', lock: 'Required by your organization.' }), server('slack', true, { lock: 'shared' }), server('docs', true)];
    assert.deepEqual(names(partsToTurn(parts, false)), ['docs']);
    assert.deepEqual(partsToTurn([skill('bot', true, { busy: 'Turning off…' })], false), [], 'nor is one whose own job is under way asked again');
    assert.deepEqual(partsHeld([server('slack', true, { lock: 'unread' })], false), ['slack stays on: its settings are not read yet.']);
    assert.deepEqual(partsHeld(parts, false), ['Team bot stays on: Required by your organization.', 'slack stays on: several saved servers use its ID.']);
    assert.deepEqual(partsHeld(parts, true), [], 'nothing is said of a part that is there already');
});
