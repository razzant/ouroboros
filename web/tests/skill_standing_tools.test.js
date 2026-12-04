import assert from 'node:assert/strict';
import test from 'node:test';

import { renderInstalledSkillCard } from '../modules/skill_card_renderer.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import { handleStandingToggle, parseStandingTools, toggleSkillStanding } from '../modules/skill_standing_tools.js';
import { setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });

test('parseStandingTools handles comma lists, newlines, JSON arrays, and duplicates', () => {
    assert.deepEqual(parseStandingTools(''), []);
    assert.deepEqual(parseStandingTools('unix_computer_use, commit_reviewed, unix_computer_use'), ['unix_computer_use', 'commit_reviewed']);
    assert.deepEqual(parseStandingTools('["unix_computer_use", "plan_task"]'), ['unix_computer_use', 'plan_task']);
});

test('Schemas from task start switch renders on extension skill cards only, never instruction or script skills', () => {
    const ext = {
        name: 'unix_computer_use', type: 'extension', enabled: true, review_status: 'pass',
        tool_surfaces: [{ name: 'ext_17_unix_computer_use_click' }],
    };
    const instr = { name: 'anti-slop', type: 'instruction', enabled: true, review_status: 'pass', always_in_context: true };
    const script = { name: 'my_script', type: 'script', enabled: true, review_status: 'pass', runnable_via_skill_exec: true };

    const extOffHtml = renderInstalledSkillCard(ext, new Set(), new Set(), {}, { standingSkills: new Set() });
    assert.match(extOffHtml, /data-skill-standing-row/);
    assert.match(extOffHtml, /Schemas from task start/);
    assert.match(extOffHtml, /On demand via call_tool/);
    assert.doesNotMatch(extOffHtml, /class="skills-standing-toggle"[^>]*\schecked(?=\s|>)/);
    assert.match(extOffHtml, /class="skills-standing-toggle"[^>]*aria-checked="false"/);

    const extOnHtml = renderInstalledSkillCard(ext, new Set(), new Set(), {}, { standingSkills: new Set(['unix_computer_use']) });
    assert.match(extOnHtml, /class="skills-standing-toggle"[^>]*\schecked(?=\s|>)/);
    assert.match(extOnHtml, /class="skills-standing-toggle"[^>]*aria-checked="true"/);
    assert.match(extOnHtml, /Loaded in Low and Max \(next task\)/);

    const instrHtml = renderInstalledSkillCard(instr, new Set(), new Set(), {}, { standingSkills: new Set() });
    assert.doesNotMatch(instrHtml, /data-skill-standing-row/);

    const scriptHtml = renderInstalledSkillCard(script, new Set(), new Set(), {}, { standingSkills: new Set() });
    assert.doesNotMatch(scriptHtml, /data-skill-standing-row/);
});

test('toggleSkillStanding persists OUROBOROS_STANDING_TOOLS via settings_controls commitSetting with optimistic token', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const posts = [];
    let currentValue = 'commit_reviewed';
    let version = 1;
    env.routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') {
            return response({
                OUROBOROS_STANDING_TOOLS: currentValue,
                _meta: { effects: { OUROBOROS_STANDING_TOOLS: 'next_task' }, tokens: { OUROBOROS_STANDING_TOOLS: `tok@${version}` } },
            });
        }
        const body = JSON.parse(init.body);
        posts.push(body);
        const old = currentValue;
        currentValue = body.OUROBOROS_STANDING_TOOLS;
        version += 1;
        return response({ status: 'saved', changes: { OUROBOROS_STANDING_TOOLS: { old, new: currentValue, token: `tok@${version}` } } });
    });
    await readSettings();
    const added = await toggleSkillStanding('unix_computer_use', true);
    assert.equal(added.ok, true);
    assert.deepEqual([...added.set], ['commit_reviewed', 'unix_computer_use']);
    assert.deepEqual(posts[0], {
        OUROBOROS_STANDING_TOOLS: 'commit_reviewed, unix_computer_use',
        if_unchanged: { OUROBOROS_STANDING_TOOLS: 'tok@1' },
    });

    const removed = await toggleSkillStanding('unix_computer_use', false);
    assert.equal(removed.ok, true);
    assert.deepEqual([...removed.set], ['commit_reviewed']);
    assert.equal(posts[1].OUROBOROS_STANDING_TOOLS, 'commit_reviewed');

    // handleStandingToggle invokes toast & onSaved cleanly
    const toasts = [];
    let savedSet = null;
    const fakeInput = {
        dataset: { skill: 'unix_computer_use' },
        checked: true,
        disabled: false,
        attrs: {},
        setAttribute(k, v) { this.attrs[k] = v; },
    };
    await handleStandingToggle(fakeInput, {
        onSaved: (set) => { savedSet = set; },
        showToast: (msg, tone) => toasts.push([msg, tone]),
    });
    assert.equal(fakeInput.disabled, false);
    assert.equal(fakeInput.attrs['aria-checked'], 'true');
    assert.ok(savedSet.has('unix_computer_use'));
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0][1], 'ok');
});
