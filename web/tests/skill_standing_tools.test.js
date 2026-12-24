import assert from 'node:assert/strict';
import test from 'node:test';

import { patchInstalledSkillEnrichment, renderInstalledSkillCard } from '../modules/skill_card_renderer.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import { applyStandingSnapshot, handleStandingToggle, parseStandingTools, toggleSkillStanding } from '../modules/skill_standing_tools.js';
import { tx } from '../modules/i18n.js';
import { overlayPage } from './helpers/overlay_page.js';
import { world } from './helpers/settings_dom.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });

test('parseStandingTools handles comma lists, newlines, JSON arrays, and duplicates', () => {
    assert.deepEqual(parseStandingTools(''), []);
    assert.deepEqual(parseStandingTools('unix_computer_use, commit_reviewed, unix_computer_use'), ['unix_computer_use', 'commit_reviewed']);
    assert.deepEqual(parseStandingTools('["unix_computer_use", "plan_task"]'), ['unix_computer_use', 'plan_task']);
});

test('Schemas from task start switch uses real server facts, hides tool-less/non-extension skills', () => {
    const ext = {
        name: 'unix_computer_use', type: 'extension', enabled: true, review_status: 'pass',
        tool_count: 4, schemas_at_start: false, standing_pin_token: 'ext_17_unix_computer_use',
    };
    const extPinned = { ...ext, schemas_at_start: true };
    const toolLess = { name: 'ui_only_ext', type: 'extension', enabled: true, review_status: 'pass', tool_count: 0, schemas_at_start: false };
    const instr = { name: 'anti-slop', type: 'instruction', enabled: true, review_status: 'pass', always_in_context: true };
    const script = { name: 'my_script', type: 'script', enabled: true, review_status: 'pass', runnable_via_skill_exec: true };

    const extOffHtml = renderInstalledSkillCard(ext, new Set(), new Set(), {}, {});
    assert.match(extOffHtml, /data-skill-standing-row/);
    assert.match(extOffHtml, /data-standing-token="ext_17_unix_computer_use"/);
    assert.match(extOffHtml, /On demand via call_tool/);
    assert.doesNotMatch(extOffHtml, /class="skills-standing-toggle"[^>]*\schecked(?=\s|>)/);
    assert.match(extOffHtml, /class="skills-standing-toggle"[^>]*aria-checked="false"/);

    const extOnHtml = renderInstalledSkillCard(extPinned, new Set(), new Set(), {}, {});
    assert.match(extOnHtml, /class="skills-standing-toggle"[^>]*\schecked(?=\s|>)/);
    assert.match(extOnHtml, /class="skills-standing-toggle"[^>]*aria-checked="true"/);
    assert.match(extOnHtml, /Loaded in Low and Max \(next task\)/);

    // Enabled extension with 0 tools and not pinned does not render a dead switch.
    assert.doesNotMatch(renderInstalledSkillCard(toolLess, new Set(), new Set(), {}, {}), /data-skill-standing-row/);
    assert.doesNotMatch(renderInstalledSkillCard(instr, new Set(), new Set(), {}, {}), /data-skill-standing-row/);
    assert.doesNotMatch(renderInstalledSkillCard(script, new Set(), new Set(), {}, {}), /data-skill-standing-row/);
});

test('toggleSkillStanding persists canonical ext token via FIFO queue, handles saved_then_failed, conflict, and note repaint', async (t) => {
    forgetSettingRows();
    const { env } = world(t);
    const posts = [];
    let currentValue = 'commit_reviewed';
    let version = 1;
    let nextMode = 'saved';
    env.routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') {
            return response({
                OUROBOROS_STANDING_TOOLS: currentValue,
                _meta: { effects: { OUROBOROS_STANDING_TOOLS: 'next_task' }, tokens: { OUROBOROS_STANDING_TOOLS: `tok@${version}` } },
            });
        }
        const body = JSON.parse(init.body);
        posts.push(body);
        if (nextMode === 'conflict') {
            nextMode = 'saved';
            return response({
                code: 'settings_changed_elsewhere',
                message: 'Changed elsewhere',
                current: { OUROBOROS_STANDING_TOOLS: 'other_tool' },
                tokens: { OUROBOROS_STANDING_TOOLS: `tok@${version + 5}` },
            }, 409);
        }
        if (nextMode === 'saved_then_failed') {
            nextMode = 'saved';
            const old = currentValue;
            currentValue = body.OUROBOROS_STANDING_TOOLS;
            version += 1;
            return response({
                saved: true,
                code: 'post_commit_failed',
                message: 'Supervisor reload failed',
                changes: { OUROBOROS_STANDING_TOOLS: { old, new: currentValue, token: `tok@${version}` } },
            }, 500);
        }
        const old = currentValue;
        currentValue = body.OUROBOROS_STANDING_TOOLS;
        version += 1;
        return response({ status: 'saved', changes: { OUROBOROS_STANDING_TOOLS: { old, new: currentValue, token: `tok@${version}` } } });
    });
    await readSettings();

    // 1. Canonical pinToken is written (avoiding built-in name collisions) and concurrent toggles serialize cleanly.
    const [r1, r2] = await Promise.all([
        toggleSkillStanding('alpha', true, { pinToken: 'ext_5_alpha' }),
        toggleSkillStanding('beta', true, { pinToken: 'ext_4_beta' }),
    ]);
    assert.equal(r1.ok, true);
    assert.equal(r2.ok, true);
    assert.deepEqual([...r2.set], ['commit_reviewed', 'ext_5_alpha', 'ext_4_beta']);
    assert.equal(posts[1].if_unchanged.OUROBOROS_STANDING_TOOLS, 'tok@2');

    // 2. handleStandingToggle clears skillPending BEFORE onSaved so live DOM patch updates .skills-detail-note.
    const origCreate = env.document.createElement;
    env.document.createElement = (tag) => {
        const node = origCreate(tag);
        if (tag === 'template') node.content = node;
        return node;
    };
    const ElementProto = Object.getPrototypeOf(env.document.createElement('div'));
    const origHtmlDesc = Object.getOwnPropertyDescriptor(ElementProto, 'innerHTML');
    const serialize = (el) => {
        const kids = (el.children || []).map((c) => {
            const t = c.tagName.toLowerCase();
            const a = Object.entries(c.attrs || {}).map(([k, v]) => ` ${k}="${v}"`).join('');
            return ['input', 'br', 'hr', 'img'].includes(t) ? `<${t}${a}>` : `<${t}${a}>${serialize(c)}</${t}>`;
        }).join('');
        return (el._text || '') + kids;
    };
    Object.defineProperty(ElementProto, 'innerHTML', {
        configurable: true,
        get() { return serialize(this); },
        set(v) { origHtmlDesc.set.call(this, v); },
    });
    Object.defineProperty(ElementProto, 'attributes', {
        configurable: true,
        get() { return Object.entries(this.attrs || {}).map(([name, value]) => ({ name, value })); },
    });
    t.after(() => {
        delete ElementProto.attributes;
        if (origHtmlDesc) Object.defineProperty(ElementProto, 'innerHTML', origHtmlDesc);
    });
    const host = env.document.createElement('template');
    const skillObj = {
        name: 'alpha', type: 'extension', enabled: true, review_status: 'pass',
        tool_count: 2, schemas_at_start: false, standing_pin_token: 'ext_5_alpha',
    };
    const pageSnapshot = { rawSkills: [skillObj] };
    host.innerHTML = renderInstalledSkillCard(skillObj, new Set(), new Set(), {}, {});
    const card = host.content.firstElementChild;
    const toggle = card.querySelector('.skills-standing-toggle');
    toggle.checked = true;
    let pendingDuringOnSaved = null;
    const toasts = [];
    await handleStandingToggle(toggle, {
        onSaved: (res) => {
            pendingDuringOnSaved = toggle.dataset.skillPending;
            applyStandingSnapshot(pageSnapshot, res);
            patchInstalledSkillEnrichment(card, pageSnapshot.rawSkills[0], new Set(), new Set(), {}, {});
        },
        showToast: (msg, tone) => toasts.push([msg, tone]),
    });
    assert.equal(pendingDuringOnSaved, undefined);
    assert.equal(pageSnapshot.rawSkills[0].schemas_at_start, true);
    assert.equal(toggle.disabled, false);
    assert.match(card.querySelector('.skills-detail-note').textContent, /Loaded in Low and Max/);

    // 2b. Unpinning a skill whose name collides with a built-in preserves the owner's bare built-in pin.
    currentValue = 'commit_reviewed, ext_15_commit_reviewed';
    await toggleSkillStanding('commit_reviewed', false, { pinToken: 'ext_15_commit_reviewed', nameCollides: true });
    assert.equal(currentValue, 'commit_reviewed');

    // 3. 409 changed_elsewhere surfaces the real shared wording, reverts switch, and triggers onConflict refresh.
    nextMode = 'conflict';
    let conflicted = 0;
    toggle.checked = false;
    await handleStandingToggle(toggle, {
        onConflict: () => { conflicted += 1; },
        showToast: (msg, tone) => toasts.push([msg, tone]),
    });
    assert.equal(conflicted, 1);
    assert.equal(toggle.checked, true);
    assert.match(toasts.at(-1)[0], /Changed on another device/);
    assert.equal(toasts.at(-1)[1], 'warn');

    // 4. saved_then_failed keeps switch landed (checked) and shows a warning toast instead of falsely reverting.
    nextMode = 'saved_then_failed';
    toggle.checked = false;
    await handleStandingToggle(toggle, {
        showToast: (msg, tone) => toasts.push([msg, tone]),
    });
    assert.equal(toggle.checked, false);
    assert.match(toasts.at(-1)[0], /Saved/);
    assert.equal(toasts.at(-1)[1], 'warn');

    // 5. In another language the skill and the host's own words stand as written; the sentences around them are asked for.
    const page = overlayPage(t, { doc: env.document });
    nextMode = 'saved_then_failed';
    toggle.dataset.skill = 'Quill';
    for (const wanted of [true, false]) {
        toggle.checked = wanted;
        await handleStandingToggle(toggle, { showToast: (msg) => toasts.push([tx(msg)]) });
    }
    assert.deepEqual(toasts.slice(-2).map(([msg]) => msg), ['Quill: Saved. Supervisor reload failed.', 'Quill: schemas on demand via call_tool (next task)']);
    assert.deepEqual(page.asked(), ['Saved. {message}', '{name}: schemas on demand via call_tool (next task)']);
});
