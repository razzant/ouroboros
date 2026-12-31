// One writer (docs/DESIGN.md "Settings"): a setting is written by the row helper, settings_controls.js, and by
// nothing else under web/modules. No other module posts to /api/settings, to the owner settings endpoints or to a
// computer's silence interval (`/api/engine-connections/{name}/silent-period`), and none reads the old save answer
// (`immediate_changed`, `next_task_changed`, `restart_required`) to say when a change applies: the helper says that
// from `_meta.effects`. An editor's Save goes through the helper too.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import test from 'node:test';

import { APP_SETTINGS_ORIGIN } from '../modules/api_client.js';
import { forgetSettingRows, intervalWrite, writeInterval } from '../modules/settings_controls.js';

const MODULES = new URL('../modules/', import.meta.url);
const WRITER = 'settings_controls.js';

// The transports the helper calls, and the writers that are not Settings rows.
const ALLOWED_WRITES = {
    'api_client.js': 'the HTTP client: it defines the calls, the helper makes them',
    'consciousness_api.js': 'the owner endpoints\' client, called by the helper',
    'composer_owner_controls.js': 'the composer\'s Context capsule writes Main\'s value through its own owner endpoint',
    'agent_computer_field.js': 'the roster\'s checker adapter, which the helper\'s writeEntry calls for every roster write',
};
// The same word for another fact: an update's progress, the wizard's completion answer, and the home's read of
// GET /api/settings `_meta` (a restart that waits, the Access that runs).
const ALLOWED_READS = {
    'updates.js': 'an update that needs a restart', 'update_status.js': 'an update that needs a restart',
    'onboarding_wizard.js': 'the wizard\'s completion answer', 'onboarding_overlay.js': 'the wizard\'s completion message',
    'onboarding_agents_step.js': 'the wizard\'s preview answer',
    'settings_home.js': '`_meta.restart_state` and `_meta.policy_state` of the read, never a save answer',
};
// Modules another lane is still converting to rows. Empty on the integrated tree: a name that no longer writes or
// reads fails below until it is removed.
const PENDING = {};

const WRITES = /apiClient\.saveSettings\(|\bowner(RuntimeMode|AutoGrant|ContextMode|SafetyMode)\(|\bsave(SafetyLevel|SafetyRules|CheckerSettings)\(|['"`]\/api\/owner\/(runtime-mode|auto-grant|context-mode|safety-mode|safety-rules|safety-model)\b|['"`]\/api\/settings['"`][^\n]*method:\s*['"]POST|\.engineConnectionSilentPeriod\(|['"`/]silent-period['"`]/;
const READS = /\b(immediate_changed|next_task_changed|restart_required)\b/;

/** What a module's source does that only the helper may: `write`, `read`, both, or nothing. Comments do not count. */
function offences(source) {
    const code = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '').replace(/\s\/\/ .*$/gm, '');
    // Apply uses 'restart_required' as a status value. Keep checking the client for reads of the field.
    const fields = code.replace(/\.status\s*===\s*(['"])restart_required\1/g, '');
    return [WRITES.test(code) ? 'write' : '', READS.test(fields) ? 'read' : ''].filter(Boolean);
}

test('the guard fires on a second writer and on a reader of the old answer, and is quiet on the helper\'s callers', () => {
    assert.deepEqual(offences("await apiClient.saveSettings({ TOTAL_BUDGET: 1 }, { headers });"), ['write']);
    assert.deepEqual(offences("await apiFetch('/api/owner/safety-rules', { method: 'POST' });"), ['write']);
    assert.deepEqual(offences("fetchJson('/api/settings', { method: 'POST', body });"), ['write']);
    assert.deepEqual(offences('await api.engineConnectionSilentPeriod(name, { period_sec: 3600, if_unchanged });'), ['write']);
    assert.deepEqual(offences("jsonPost(engineConnectionPath(name, 'silent-period'), body);"), ['write']);
    assert.deepEqual(offences('jsonPost(`/api/engine-connections/${encodeURIComponent(name)}/silent-period`, body);'), ['write']);
    assert.deepEqual(offences('<button data-silent-period="3600">1 h</button>'), [], 'the strip\'s own attribute writes nothing');
    assert.deepEqual(offences('if (data.next_task_changed) say("applies to new tasks");'), ['read']);
    assert.deepEqual(offences("if (body?.status === 'restart_required') return body;"), []);
    assert.deepEqual(offences("if (body?.status === 'restart_required' || body.restart_required) restart();"), ['read']);
    assert.deepEqual(offences("const outcome = await commitSetting(row, value); // never apiClient.saveSettings(\nconst data = await fetchJson('/api/settings', { cache: 'no-store' });"), []);
    assert.deepEqual(offences('/* restart_required */ const row = settingsRow(rowById(id));'), []);
});

test('outside settings_controls.js no module writes a setting or reads the old save answer', () => {
    const found = {};
    for (const name of readdirSync(MODULES).filter((file) => file.endsWith('.js') && !file.endsWith('_types.js'))) {
        const kinds = offences(readFileSync(new URL(name, MODULES), 'utf8'));
        if (kinds.length) found[name] = kinds;
    }
    assert.deepEqual(found[WRITER], ['write'], 'the helper is the writer, and reads no old answer field');
    const excused = (name, kind) => name === WRITER || Object.hasOwn(PENDING, name)
        || Object.hasOwn(kind === 'write' ? ALLOWED_WRITES : ALLOWED_READS, name);
    const strangers = Object.entries(found).flatMap(([name, kinds]) => kinds.filter((kind) => !excused(name, kind)).map((kind) => `${name}: ${kind}`));
    assert.deepEqual(strangers, []);
    // The lists only say what is true: an excused module that no longer does it comes off its list.
    for (const name of Object.keys(ALLOWED_WRITES)) assert.ok(found[name]?.includes('write'), `${name} writes nothing: remove it from ALLOWED_WRITES`);
    for (const name of Object.keys(ALLOWED_READS)) assert.ok(found[name]?.includes('read'), `${name} reads none of them: remove it from ALLOWED_READS`);
    for (const [name, why] of Object.entries(PENDING)) assert.ok(found[name], `${name} is converted: remove it from PENDING (${why})`);
});

/* ---- A computer's silence interval: one write per saved subject, outliving the page that pressed it -------------- */

const TOKENS = Object.freeze({ OUROBOROS_ENGINE_CONNECTIONS: 'engines-1', OUROBOROS_ENGINE_TRUST: 'trust-1', OUROBOROS_ENGINE_SILENT_PERIODS: 'periods-1' });
const subjectOf = (host, store) => JSON.stringify(['vps', host, '~/.claudexor/v3', { store, principal: `host-key-${store}` }]);

test('an interval write outlives the page that pressed it: one conditional POST, held for the next page, answered once', async (t) => {
    forgetSettingRows();
    const posts = [];
    const previous = globalThis.fetch;
    globalThis.fetch = (url, init = {}) => new Promise((resolve, reject) => {
        posts.push({ url: String(url), method: init.method, headers: init.headers, body: JSON.parse(init.body), resolve, reject });
    });
    t.after(() => { globalThis.fetch = previous; forgetSettingRows(); });
    const answer = (post, data, status = 200) => post.resolve({ ok: status < 400, status, json: async () => data });
    const subject = subjectOf('fixture@a.invalid', 'a');

    // A page presses 4 h and is gone before the answer: the write is the shared writer's, kept by its saved subject.
    const write = writeInterval({ subject, name: 'vps', sec: 14_400, tokens: TOKENS });
    assert.deepEqual(posts.map(({ url, method, headers, body }) => ({ url, method, headers, body })), [{
        url: '/api/engine-connections/vps/silent-period', method: 'POST', headers: { 'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN },
        body: { period_sec: 14_400, if_unchanged: TOKENS } }], 'one conditional POST with the three tokens of the read it was pressed on');
    // The page opened again finds it out, and its own press sends nothing while it is.
    assert.equal(intervalWrite(subject), write);
    assert.deepEqual([write.answered, write.seen], [false, false]);
    assert.equal(writeInterval({ subject, name: 'vps', sec: 900, tokens: TOKENS }), null);
    assert.equal(posts.length, 1);
    answer(posts[0], { period_sec: 14_400 });
    assert.equal(await write.done, write);
    assert.deepEqual([write.answered, write.answer, write.seen], [true, { period_sec: 14_400 }, false],
        'answered, and kept until a page has read the settings again and said how it ended');
    assert.equal(intervalWrite(subject), write);

    // A refusal and a lost answer are answers too: `done` never rejects, and nothing is sent again.
    const conflict = writeInterval({ subject, name: 'vps', sec: 900, tokens: TOKENS });
    answer(posts[1], { error: 'Changed on another device.', saved: false, code: 'settings_changed_elsewhere' }, 409);
    assert.equal(await conflict.done, conflict);
    assert.deepEqual([conflict.answered, conflict.error.status, conflict.error.body.code], [true, 409, 'settings_changed_elsewhere']);
    assert.equal(intervalWrite(subject), conflict, 'the last press of a subject replaces the one already answered');
    const lost = writeInterval({ subject, name: 'vps', sec: 3600, tokens: TOKENS });
    posts[2].reject(new TypeError('Failed to fetch'));
    assert.equal(await lost.done, lost);
    assert.deepEqual([lost.answered, lost.error.message], [true, 'Failed to fetch']);

    // A replaced destination or trust is another subject: the old write never answers for it, and its press has its own tokens.
    const replaced = subjectOf('fixture@b.invalid', 'b');
    assert.equal(intervalWrite(replaced), null);
    const next = { ...TOKENS, OUROBOROS_ENGINE_CONNECTIONS: 'engines-2' };
    const other = writeInterval({ subject: replaced, name: 'vps', sec: 7200, tokens: next });
    answer(posts[3], { period_sec: 7200 });
    await other.done;
    assert.deepEqual(posts.map(({ body }) => body.period_sec), [14_400, 900, 3600, 7200], 'each press was sent once, none again');
    assert.deepEqual(posts[3].body.if_unchanged, next);
    assert.equal(intervalWrite(subject), lost);
    forgetSettingRows();
    assert.deepEqual([intervalWrite(subject), intervalWrite(replaced)], [null, null], 'a signed-out page forgets them');
});
