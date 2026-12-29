import assert from 'node:assert/strict';
import test from 'node:test';
import {
    connectSkillTools, createMySkillsDestination, firstStartTrustHtml, openUpdateDialog, sourceProbeWarning, sourceProblemsHtml, sourceTarget, sourceViewSentence,
    updateWithoutReview,
} from '../modules/skill_dialogs.js';
import { skillSourcesApi } from '../modules/api_client.js';
import { renderConfirmDialogDetails } from '../modules/confirm_dialog.js';
import { overlayPage } from './helpers/overlay_page.js';

test('rejected update confirms its exact version and sends only that release after literal confirmation', async () => {
    const skill = { name: 'demo', install: { update_rejected: { version: '2.0', digest: 'd'.repeat(64), reason: 'review_blockers' },
        update_available: { version: '2.0', digest: 'd'.repeat(64) } } };
    for (const decision of [false, null, undefined, { confirmed: true }, true]) {
        const calls = [];
        const result = await updateWithoutReview(skill, {
            dialog: async (model) => {
                assert.match(model.title, /demo to 2\.0 without review/);
                assert.match(model.body, /its review found problems; the previous version runs\./);
                assert.equal(model.confirmLabel, 'Update without review');
                return decision;
            },
            update: async (...args) => { calls.push(args); return { ok: true }; },
        });
        assert.deepEqual(calls, decision === true ? [['demo', 'replace', 'd'.repeat(64), '', { skipReview: true }]] : []);
        assert.deepEqual(result, decision === true ? { ok: true } : null);
    }
});

test('the author chosen with a rejected update is named before its release may run without review', async () => {
    const asked = [];
    await updateWithoutReview({ name: 'weather', install: { update_rejected: { version: '2.0', digest: 'd', reason: 'review_blockers', author: 'bob' } } },
        { dialog: async (model) => { asked.push(model); return false; } });
    assert.equal(asked[0].title, 'Update weather to 2.0 by bob without review?');
    assert.match(asked[0].body, /^Update to 2\.0 by bob: its review found problems;/);
});

test('a changed ClawHub copy is replaced whole or left: no merge is offered, and nothing goes without a literal yes', async () => {
    for (const [answer, mode] of [[true, 'replace'], [false, null], [undefined, null]]) {
        const asked = [];
        assert.equal(await openUpdateDialog({ name: 'weather', update: { version: '2.0', digest: '', author: 'steipete' }, baseKnown: false },
            { dialog: async (model) => { asked.push(model); return answer; } }), mode);
        assert.equal(asked[0].title, 'Update weather to v2.0 by steipete?');
        assert.match(asked[0].body, /^The original files of weather aren’t known.* published by steipete\. Your current copy is kept until the next update; ask Ouroboros if you need anything from it\.$/);
        assert.equal(asked[0].confirmLabel, 'Replace this copy', 'nobody is told of changes nobody knows of');
    }
});

test('before a copy without a recorded author becomes one author\'s, the question says so and what follows', async () => {
    const body = async (facts) => {
        const asked = [];
        await openUpdateDialog({ name: 'weather', sourceName: 'ClawHub', update: { version: '2.0', digest: '', author: 'thcjp', unsigned: true }, installedVersion: '1.0', ...facts },
            { dialog: async (model) => { asked.push(model); return false; } });
        return [asked[0].body, asked[0].confirmLabel];
    };
    const whose = 'The author of your copy of weather isn’t recorded, and several authors can publish a skill of that name.';
    const taken = 'You get v2.0 exactly as published by thcjp in ClawHub, and later updates come from this author.';
    assert.deepEqual(await body({ modified: false }), [`${whose} ${taken} Your current copy is kept until the next update; ask Ouroboros if you need anything from it.`, 'Replace this copy'],
        'nobody is told of changes there are none of');
    assert.deepEqual(await body({ modified: true }), [`weather was changed on this computer: its files differ from v1.0 you installed. ${whose} ${taken} Your changed version is kept until the next update; ask Ouroboros if you need anything from it.`, 'Replace my changes']);
});

// Compare or «what to keep» pressed in the detail sheet: the choice lies in that native modal; Back ends the choice alone.
test('a choice asked over a sheet lies in it, and the system Back ends the choice and leaves the sheet', async (t) => {
    const { doc } = overlayPage(t);
    const sheet = doc.body.appendChild(doc.createElement('dialog'));
    t.mock.method(sheet, 'matches', () => true);
    doc.querySelectorAll = () => [sheet];
    const answer = openUpdateDialog({ name: 'weather', update: { version: '2.0', digest: 'd' } });
    assert.ok(sheet.querySelector('[role="radiogroup"]'));
    const back = { type: 'cancel', target: sheet, preventDefault() { this.kept = true; }, stopImmediatePropagation() { this.alone = true; } };
    for (const heard of sheet.listeners.get('cancel')) heard(back);
    assert.deepEqual([await answer, back.kept, back.alone, sheet.children.length], [null, true, true, 0]);
    assert.deepEqual(['cancel', 'close'].map((type) => sheet.listeners.get(type).size), [0, 0], 'the sheet has its own ways out again');
});

test('owner skip needs a rejected digest and is hidden only for a known different candidate', async () => {
    for (const install of [
        { update_rejected: { digest: 'rejected' }, update_available: { digest: 'newer' } },
        { update_rejected: { version: '2.0' } }, {},
    ]) {
        await updateWithoutReview({ name: 'demo', install }, {
            dialog: () => assert.fail('no exact rejected release is offered'),
            update: () => assert.fail('nothing was confirmed'),
        });
    }
    for (const [reason, cause] of Object.entries({ review_unfinished: "its review didn't finish", preflight_failed: 'its file checks failed', landing_failed: "it couldn't be installed" })) {
        await updateWithoutReview({ name: 'demo', install: {
            update_rejected: { version: '2.0', digest: 'd', reason }, update_available: { digest: 'd' },
        } }, { dialog: async (model) => { assert.ok(model.body.includes(cause)); return false; } });
    }
});

test('owner skip with no catalog candidate confirms and sends the rejected release for registry and unread sources', async () => {
    for (const kind of ['registry', 'git']) {
        for (const candidate of [null, undefined]) {
            for (const confirmed of [true, false, null, { confirmed: true }]) {
                const calls = [];
                const result = await updateWithoutReview({ name: 'demo', install: {
                    source: { kind }, update_rejected: { version: '2.0', digest: 'rejected', reason: 'review_unfinished' },
                    ...(candidate === undefined ? {} : { update_available: candidate }),
                } }, {
                    dialog: async (model) => { assert.match(model.title, /demo to 2\.0 without review/); return confirmed; },
                    update: async (...args) => { calls.push(args); return { ok: true }; },
                });
                assert.deepEqual(calls, confirmed === true ? [['demo', 'replace', 'rejected', '', { skipReview: true }]] : []);
                assert.deepEqual(result, confirmed === true ? { ok: true } : null);
            }
        }
    }
});

test('every repository address form the host accepts is sent as an address, whatever its host; anything else is a folder', () => {
    for (const url of ['https://gitverse.ru/team/skills', 'http://git.local/x', 'ssh://git@git.example.org:2222/t/s.git',
        'git@gitverse.ru:team/skills.git', 'deploy@git.example.org:team/skills.git', 'file:///srv/git/skills.git', 'FILE:///x']) {
        assert.deepEqual(sourceTarget(`  ${url} `), { url });
    }
    for (const path of ['/Users/me/skills', '~/skills', 'C:\\skills', 'gitverse.ru/team/skills']) {
        assert.deepEqual(sourceTarget(path), { path });
    }
    assert.deepEqual(sourceTarget('git@gitverse.ru:team/skills.git', { revision: ' v1.2 ', subfolder: ' skills/team ' }),
        { url: 'git@gitverse.ru:team/skills.git', revision: 'v1.2', subfolder: 'skills/team' });
    assert.deepEqual(sourceTarget('/srv/skills', { revision: 'main', subfolder: '' }), { path: '/srv/skills', revision: 'main' },
        'a folder keeps what the owner typed so the host can refuse it by name');
});

test('the checked view says what will be read and whether it can update', () => {
    const commit = 'f'.repeat(40);
    assert.equal(sourceViewSentence({}, commit), 'Follows the default branch (now at fffffff).');
    assert.equal(sourceViewSentence({ revision: 'v1.2', subfolder: 'skills/team' }, commit), 'Follows v1.2 (now at fffffff), reading the folder skills/team.');
    assert.equal(sourceViewSentence({ revision: 'a'.repeat(40) }, 'a'.repeat(40)), 'Stays at commit aaaaaaa: its skills don’t update.');
});

test('problems are a warning count over the exact reasons, closed on a row and open where the owner decides', () => {
    assert.equal(sourceProblemsHtml([]), '');
    const html = sourceProblemsHtml(['a <b>: c'], { open: true });
    assert.match(html, /^<details class="skills-source-problems" open><summary><span class="ui-status skills-status" data-tone="warn">/);
    assert.match(html, /1 problem<\/span>/);
    assert.match(html, /<li data-i18n-authored>a &lt;b&gt;: c<\/li>/);
    assert.doesNotMatch(sourceProblemsHtml(['x', 'y']), / open>/);
});

test('an unencrypted probe discloses the warning; a regular probe has none', () => {
    assert.equal(sourceProbeWarning({ warning: 'not_encrypted' }), 'This address is not encrypted: anyone on the network path could change what you install.');
    assert.equal(sourceProbeWarning({ kind: 'git' }), '');
});

test('first-start trust discloses that suggestions apply and keeps either supplied choice selected', () => {
    for (const trust of ['trusted', 'review']) {
        const html = firstStartTrustHtml([{ id: 'hub', name: 'Team <hub>', trust }]);
        assert.match(html, /Suggested choices apply until you choose\./);
        assert.match(html, new RegExp(`aria-checked="true" data-trust="${trust}"`));
        assert.equal((html.match(/aria-checked="true"/g) || []).length, 1);
        assert.match(html, /Team &lt;hub&gt;/);
    }
});

test('My skills selects the source from both create and connect answers', async () => {
    for (const created of [false, true]) {
        for (const privateValue of [true, false, undefined, 'true']) {
            const choice = await createMySkillsDestination(async () => ({ ok: true, created, private: privateValue,
                repository: 'owner/ouroboros-skills', source: { id: 'owner-skills', name: 'My renamed skills' } }));
            const visibility = privateValue === true ? ' (private)' : privateValue === false ? ' (public)' : '';
            assert.equal(choice.value, 'source:owner-skills');
            assert.equal(choice.private, typeof privateValue === 'boolean' ? privateValue : undefined);
            assert.equal(choice.repository, 'owner/ouroboros-skills');
            assert.match(choice.label, /My renamed skills/);
            assert.ok(choice.label.includes(`owner/ouroboros-skills${visibility}`));
            assert.equal(choice.status, `${created ? 'Created' : 'Connected'} owner/ouroboros-skills${visibility}.`);
        }
    }
});

test('My skills failures give the next step for typed refusals and network failures', async () => {
    const messages = { no_token: /Add GITHUB_TOKEN in Settings/, cannot_create: /allow repository access/, failed: /check your GitHub connection/ };
    for (const [code, expected] of Object.entries(messages)) {
        await assert.rejects(createMySkillsDestination(async () => ({ ok: false, code })), expected);
        await assert.rejects(createMySkillsDestination(async () => { throw { body: { code } }; }), expected);
    }
    await assert.rejects(createMySkillsDestination(async () => { throw new Error('offline'); }), /check your GitHub connection/);
});

test('owner skip and My skills API calls use the shared HTTP contract', async () => {
    const before = globalThis.fetch;
    const calls = [];
    globalThis.fetch = async (url, init) => { calls.push([url, JSON.parse(init.body)]); return { ok: true, json: async () => ({ ok: true }) }; };
    try {
        await skillSourcesApi.mySkills();
        await skillSourcesApi.updateSkill('demo', 'replace', 'a'.repeat(64), '', { skipReview: true });
        await skillSourcesApi.updateSkill('demo', 'replace', 'b'.repeat(64));
        assert.deepEqual(calls, [
            ['/api/skill-sources/my-skills', {}],
            ['/api/skills/demo/update', { mode: 'replace', digest: 'a'.repeat(64), skip_review: true }],
            ['/api/skills/demo/update', { mode: 'replace', digest: 'b'.repeat(64) }],
        ]);
    } finally { globalThis.fetch = before; }
});

test('Connect tools: one confirmation names what runs and the servers MCP starts, then sends the preview identities', async () => {
    const server = { id: 'chrome_browser', title: 'Chrome (shared tab)', change: 'add', conflict: '', task_session: true, browser_policy: true,
        executable: { command: '/opt/node', args: ['/skills/chrome/scripts/server.mjs'], cwd: '/skills/chrome' } };
    const preview = { ok: true, ready: true, changed: true, enables_mcp: true, content_hash: 'h', settings_digest: 'd', servers: [server],
        other_servers: [{ id: 'github', name: 'GitHub' }], grant_note: 'Saved keys are not supplied through the skill grant.' };
    for (const decision of [false, null, true]) {
        const sent = [];
        const result = await connectSkillTools({ name: 'chrome' }, {
            api: { skillMcpConnectPreview: async () => preview, skillMcpConnect: async (...args) => { sent.push(args); return { ok: true, saved: true }; } },
            dialog: async (model) => {
                assert.equal(model.title, 'Connect the tools of chrome?');
                assert.equal(model.body, 'Ouroboros adds Chrome (shared tab) to MCP servers. It turns MCP on. Ouroboros starts the server to list its tools, then uses it for tool calls. '
                    + 'Turning MCP on also starts 1 server previously enabled in Settings: GitHub.');
                assert.deepEqual(model.details.rows.map((row) => row.value), ['/opt/node /skills/chrome/scripts/server.mjs', '/skills/chrome',
                    'one process per task; Ouroboros checks its browser requests', preview.grant_note]);
                assert.equal(model.confirmLabel, 'Connect tools');
                return decision;
            },
        });
        assert.deepEqual(sent, decision === true ? [['chrome', { expected_content_hash: 'h', settings_digest: 'd', confirm_other_servers: true }]] : []);
        assert.deepEqual(result, decision === true ? { ok: true, saved: true } : null);
    }
    const alerts = [];
    for (const blocked of [{ ...preview, ready: false, blockers: ['review_stale', "server 'chrome_browser': no usable node runtime was found"],
        next_action: 'Finish setup.' }, { ...preview, ready: false, blockers: ['skill_disabled'], next_action: '' },
    { ...preview, servers: [{ ...server, change: 'conflict', conflict: 'Settings already has server id chrome_browser added by hand' }] }]) {
        const result = await connectSkillTools({ name: 'chrome' }, {
            api: { skillMcpConnectPreview: async () => blocked, skillMcpConnect: () => assert.fail('nothing is confirmed') },
            dialog: async (model) => { alerts.push(model); return true; },
        });
        assert.equal(result, null);
    }
    assert.ok(alerts.every((model) => model.alert === true && model.title === 'chrome can’t connect its tools yet'));
    // Not ready: the outcome in words; the host's readiness tokens and launch diagnostics, whole, under Details.
    assert.equal(alerts[0].body, 'It can’t run them now, so nothing was changed.');
    assert.doesNotMatch(alerts[0].body + alerts[1].body, /review_stale|skill_disabled|chrome_browser|Finish setup/);
    assert.deepEqual(alerts[0].details, { summary: 'What stops it', rows: [
        { label: 'Reasons', value: "review_stale; server 'chrome_browser': no usable node runtime was found", authored: true },
        { label: 'Next step', value: 'Finish setup.' }] });
    assert.deepEqual(alerts[1].details.rows, [{ label: 'Reason', value: 'skill_disabled', authored: true }]);
    assert.match(renderConfirmDialogDetails(alerts[0].details), /<summary>What stops it<\/summary>[\s\S]*<dd data-i18n-authored>review_stale; server &#39;chrome_browser&#39;: no usable node runtime was found<\/dd>/);
    assert.match(alerts[2].body, /added by hand\. Remove or rename that server/);
    assert.equal(alerts[2].details, null);
    const unchanged = await connectSkillTools({ name: 'chrome' }, {
        api: { skillMcpConnectPreview: async () => ({ ...preview, changed: false }), skillMcpConnect: () => assert.fail('no write') },
        dialog: () => assert.fail('nothing to confirm'),
    });
    assert.deepEqual(unchanged, { ok: true, saved: false, changed: false });
    await connectSkillTools({ name: 'chrome', title: 'Chrome' }, {
        api: { skillMcpConnectPreview: async () => ({ ...preview, enables_mcp: false, other_servers: [], servers: [{ ...server, change: 'enable' }] }),
            skillMcpConnect: async () => ({ ok: true }) },
        dialog: async (model) => {
            assert.equal(model.title, 'Connect the tools of Chrome?');
            assert.equal(model.body, 'Ouroboros turns Chrome (shared tab) on again in MCP servers. Ouroboros starts the server to list its tools, then uses it for tool calls.');
            return false;
        },
    });
});

test('a question about tools names a skill, its servers, a command and a refusal as written, and asks only for its own phrases', async (t) => {
    const page = overlayPage(t);
    const drawn = [];
    // The shared dialog's own marks for a question said by its caller (`composed`).
    const dialog = async (model) => {
        const mark = model.composed ? ' data-i18n-fmt="confirm"' : '';
        drawn.push(page.draw(`<h3>${model.title}</h3><p${mark}>${model.body}</p>${renderConfirmDialogDetails(model.details, model.composed)}`));
        return false;
    };
    const server = { id: 'quill_srv', title: 'Settings', change: 'add', executable: { command: '/opt/quill', args: [], cwd: '/srv/quill' } };
    const preview = { ready: true, changed: true, enables_mcp: true, servers: [server], other_servers: [{ id: 'quill_o', name: 'Quill other' }],
        grant_note: 'Saved in Settings, not supplied by this skill: QUILL_KEY.' };
    for (const answer of [preview, { ...preview, ready: false, blockers: ['quill is stale'] },
        { ...preview, servers: [{ ...server, change: 'conflict', conflict: 'Settings already has server id quill_srv added by hand' }] }]) {
        await connectSkillTools({ name: 'quill', title: 'Settings' }, { dialog, api: { skillMcpConnectPreview: async () => answer } });
    }
    await updateWithoutReview({ name: 'quill', install: { update_rejected: { version: '2.0', digest: 'd', reason: 'review_blockers' } } }, { dialog });
    await openUpdateDialog({ name: 'quill', sourceName: 'Settings', update: { digest: '', version: '2.0-quill', author: 'quill', unsigned: true }, installedVersion: '1.0' }, { dialog });
    assert.equal(drawn[0].querySelector('h3').textContent, 'Connect the tools of Settings?', 'a skill may be called Settings');
    assert.equal(drawn[0].querySelector('dt').textContent, 'Settings', 'and so may its server');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Connect the tools of {skill}?', 'Ouroboros adds {servers} to MCP servers.', 'It turns MCP on.', 'Folder', 'one process per call',
        'Turning MCP on also starts {n} server previously enabled in Settings: {names}.', '{skill} can’t connect its tools yet', 'What stops it',
        '{conflict}. Remove or rename that server in Extensions → All MCP servers.', 'Update {name} to {version} without review?', 'Update {name} to {version} by {author}?',
        'The author of your copy of {name} isn’t recorded, and several authors can publish a skill of that name.']) assert.ok(asked.includes(key), `${key} is asked for`);
});
