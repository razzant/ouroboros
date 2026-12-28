// Installed skill cards (Extensions → Skills): one head shared with Browse, the switch as
// the run state (a chip only for a state it cannot show), at most two attention trays (one sentence + its actions), and
// Details for the record. Rows come from the listing fixture shaped as SPEC §8.1.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import {
    continuableReview, fillFindingsOnOpen, foldInstalledPurposes, installedSkillModel, installedWhoHtml, isMadeHere, paintPageModuleCases,
    renderInstalledSkillCard, reviewSentence,
} from '../modules/skill_card_renderer.js';
import { blockingGrantItems, grantBlocks } from '../modules/utils.js';
import { RUSSIAN, overlayPage, speak } from './helpers/overlay_page.js';
import { drawn, moreTriggerFaults } from './helpers/shared_parts.js';
import { FLUENT } from '../modules/fluent_glyphs.js';

const LISTING = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/extensions_v4.json', import.meta.url), 'utf8'));
const row = (name) => structuredClone(LISTING.skills.find((skill) => skill.name === name));
// The words a card's name prints: its door's text without the › (skill_presentation.skillDoorNameHtml).
const doorName = (html) => html.match(/<(button|span)[^>]*class="skills-card-name[^"]*"[^>]*>([\s\S]*?)<\/\1>/)[2].replace(/<[^>]+>/g, '').replace('›', '');
const FIXES = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/extensions_fix_r1.json', import.meta.url), 'utf8')).skills;
const ROUND2 = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/extensions_fix_r2.json', import.meta.url), 'utf8')).skills;
const chipOf = (html) => html.match(/<span class="skills-card-status"><span class="ui-chip skills-chip" data-tone="([^"]+)"[^>]*>(?:<span class="status-mark"[^>]*>(?:<i><\/i>){3}<\/span>)?([^<]+)</);
const MOVING = /<span class="status-mark" aria-hidden="true" data-shape="moving" data-hue="ink">/;
const traysOf = (html) => html.split('data-skill-trays>')[1].split('<div data-skill-errors>')[0];

function skill(overrides = {}) {
    return {
        name: 'demo', type: 'extension', version: '1.0.0', description: 'Demo skill', enabled: false,
        source: 'external', payload_root: 'skills/external/demo', review_status: 'clean', review_stale: false,
        review_gate: { executable_review: true }, executable_review: true, permissions: [],
        grants: { all_granted: true }, owner_attestable: true, ...overrides,
    };
}

test('one head: the name opens the detail sheet, marks stay beside it, the who line names the source', () => {
    const html = renderInstalledSkillCard(row('weather'));
    assert.match(html, /<button type="button" class="skills-card-name ui-hit-area" data-skill="weather" data-skill-action="open_detail"><span data-i18n-authored>weathe<\/span><span class="ui-door-end"><span data-i18n-authored>r<\/span><span class="ui-door-sign" aria-hidden="true"><svg [^>]*>[^]*?<\/svg><\/span><\/span><\/button>/);
    assert.match(html, /data-official-mark[^>]*>[\s\S]*?Official<\/button>/, 'Official comes from the install record');
    assert.match(installedWhoHtml(row('weather')), /^<span data-i18n-authored>Ouroboros<\/span> · v0\.3\.1 · installed .* by Ouroboros$/);
    assert.match(installedWhoHtml(row('telegram')), /^Built in · v1\.3\.0 · came with Ouroboros /);
    assert.match(installedWhoHtml(row('zoom_meeting')), /^Made here · v0\.1\.0 · made here /);
    assert.equal((renderInstalledSkillCard(row('telegram')).match(/data-official-mark/g) || []).length, 1, 'built-in release carries one Official mark');
    // No explanation lives in a hover title: a tooltip only repeats a control's own name (its More's, owner decision
    // 27.11.2026), so an explanation in a title still fails here.
    const titles = [...html.matchAll(/<[^>]*\btitle="([^"]*)"[^>]*>/g)].filter(([tag, title]) => !tag.includes(`aria-label="${title}"`));
    assert.deepEqual(titles.map(([, title]) => title), [], 'no explanation lives in a hover title');
});

test('Details lists each placed control in the Details row layout with a polarity-true Hide/Show', () => {
    const rows = [{ key: 'demo:chip', label: 'Meter', place: 'Chip above the composer', hidden: false },
        { key: 'demo:save', label: 'Save', place: 'On replies', hidden: true }];
    const html = renderInstalledSkillCard(skill(), new Set(), new Set(), {}, { contributionVisibility: () => rows });
    const section = html.split('data-skill-detail-contributions>')[1].split('<div class="skills-details-facts" data-skill-detail-facts>')[0];
    assert.match(section, /<span class="skills-detail-label">Shown in chat<\/span>/);
    assert.match(section, /data-contribution-row="demo:chip"><span class="skills-detail-label">Meter<\/span><span class="skills-detail-value">Chip above the composer <button[^>]*data-skill-action="toggle_contribution"[^>]*data-contribution-key="demo:chip" data-contribution-hidden="false" aria-label="Hide Meter, chip above the composer">Hide<\/button>/);
    assert.match(section, /On replies · hidden <button[^>]*data-contribution-hidden="true" aria-label="Show Save, on replies">Show<\/button>/);
    assert.doesNotMatch(section, /<small>|<strong>|<h4>/, 'no raw small text or ad-hoc headings');
    assert.doesNotMatch(renderInstalledSkillCard(skill(), new Set(), new Set(), {}, { contributionVisibility: () => [] }),
        /data-skill-detail-contributions/, 'a skill without placed controls has no such rows');
});

test('normal On and Off state lives in the switch; only attention states get a status chip', () => {
    assert.equal(chipOf(renderInstalledSkillCard(row('telegram'))), null);
    assert.equal(chipOf(renderInstalledSkillCard(skill())), null);
    // Amber is the owner's move: a grant, a review, a review to try again (each offers the owner's own action).
    assert.deepEqual(chipOf(renderInstalledSkillCard(row('zoom_meeting'))).slice(1), ['warn', 'Needs access']);
    assert.deepEqual(chipOf(renderInstalledSkillCard(row('claudexor_quotas'))).slice(1), ['warn', 'Not reviewed yet']);
    const unfinished = skill({ review_status: 'pending', review_gate: { executable_review: false }, executable_review: false,
        skill_review: { current: { lifecycle_status: 'timeout', terminal_reason: 'the reviewer timed out' } } });
    assert.deepEqual(chipOf(renderInstalledSkillCard(unfinished)).slice(1), ['warn', 'Review didn’t finish']);
    assert.equal(installedSkillModel(unfinished).needs, true);
    assert.deepEqual(chipOf(renderInstalledSkillCard(row('minecraft-widget'))).slice(1), ['danger', 'Review found problems']);
    // Skipping the review was the owner's own choice: a neutral fact in Details, never amber.
    assert.match(renderInstalledSkillCard(skill({ review_profile: 'owner_attested' })), /data-tone="neutral">review skipped by you</);
    // A job in flight goes on by itself: a neutral chip with the shared moving mark.
    assert.deepEqual(chipOf(renderInstalledSkillCard(row('whoop-health'))).slice(1), ['neutral', 'Reviewing…']);
    assert.match(renderInstalledSkillCard(row('whoop-health')), MOVING, 'live work is the moving mark');
    assert.deepEqual(chipOf(renderInstalledSkillCard(skill(), new Set(), new Set(['demo']))).slice(1), ['neutral', 'Asking Ouroboros…']);
    assert.doesNotMatch(renderInstalledSkillCard(row('telegram')), /status-mark/, 'nothing moves when nothing works');
});

test('each attention tray is one sentence with its own actions, visible without hover', () => {
    const access = traysOf(renderInstalledSkillCard(row('zoom_meeting')));
    assert.match(access, /Wants your permission to live in a place for you: hear, speak and act there\./);
    assert.match(access, /data-skill-action="grant" data-keys="presence"[^>]*>Grant access</);

    const problems = traysOf(renderInstalledSkillCard(row('minecraft-widget')));
    assert.match(problems, /data-tone="danger"/);
    assert.match(problems, /Review found 1 problem and 1 note\. First: “widget\.js::set permits a new removal when modified already has 4096 keys\.”/);
    assert.match(problems, /Installed, but it doesn’t run and gets no keys until you decide\./);
    assert.match(problems, />Read findings</);
    assert.match(problems, /data-skill-action="repair"[^>]*>Ask Ouroboros to fix</);
    // Skip review keeps its warning beside its words: exactly the set's warning, as rendered.
    const skip = problems.match(/skills-skip-btn[^>]*data-skill-action="attest_review"[^>]*><span class="skills-skip-glyph" aria-hidden="true"><svg [^>]*>(.*?)<\/svg><\/span>Skip review</);
    assert.equal(skip?.[1], FLUENT['warning-20-filled']);

    const reviewing = traysOf(renderInstalledSkillCard(row('whoop-health')));
    assert.match(reviewing, /Ouroboros reviews it before it runs or gets your keys\./);
    assert.match(reviewing, />Skip review</);

    const otherEdit = traysOf(renderInstalledSkillCard(row('claudexor_quotas')));
    assert.match(otherEdit, /Its files changed here since it was installed, so it waits for a review\. Review it, or skip the review\./);
    assert.match(otherEdit, /data-skill-action="rereview"[^>]*>Review</);
});

test('a queued or polled skill review shows only the matching active job’s measured progress', () => {
    const current = { lifecycle_status: 'running', job_id: 'job', content_hash: 'v2', started_at: new Date().toISOString(),
        progress: { rounds: 37, total_tokens: 12345, total_usd: null } };
    const reviewing = skill({ content_hash: 'v2', lifecycle_kind: 'review', lifecycle_job_id: 'job', lifecycle_pending: true,
        review_status: 'pending', executable_review: false, review_gate: { executable_review: false }, skill_review: { current } });
    const tray = () => traysOf(renderInstalledSkillCard(reviewing));
    assert.ok(tray().includes(`37 rounds · ${(12345).toLocaleString()} tokens · started just now · cost unknown`));
    assert.match(tray(), />Skip review</);
    current.progress = { rounds: 38, total_tokens: 19000, total_usd: 0 };
    assert.ok(tray().includes(`38 rounds · ${(19000).toLocaleString()} tokens · started just now · $0.00`));
    reviewing.lifecycle_job_id = 'another';
    assert.doesNotMatch(tray(), /38 rounds|19,000 tokens/);
    reviewing.lifecycle_job_id = 'job';
    reviewing.content_hash = 'v3';
    assert.doesNotMatch(tray(), /38 rounds|19,000 tokens/);
    reviewing.content_hash = current.content_hash;
    reviewing.lifecycle_stale = true;
    const stale = renderInstalledSkillCard(reviewing);
    assert.deepEqual(chipOf(stale).slice(1), ['warn', 'Review stopped responding']);
    assert.match(traysOf(stale), /try again when the current review ends or its process stops/);
    assert.match(traysOf(stale), /data-skill-action="read_findings"[^>]*>Review details</);
    assert.doesNotMatch(stale, MOVING);
});

test('a first review, changed files and a missing reviewer key have distinct next steps', () => {
    const pending = skill({ content_hash: 'v2', review_status: 'pending', source: 'user_repo',
        review_stale: true, review_gate: { executable_review: false }, executable_review: false,
        install: { source: { id: 'example', name: 'Example' } } });
    const tray = () => traysOf(renderInstalledSkillCard(pending));
    assert.match(tray(), /hasn’t reviewed it yet/);
    assert.doesNotMatch(tray(), /since the last review/);
    assert.doesNotMatch(renderInstalledSkillCard(pending), />Review again</);
    pending.reviewed_content_hash = 'v1';
    assert.match(tray(), /files changed since the last review/);
    assert.match(renderInstalledSkillCard(pending), />Review again</);
    pending.skill_review = { current: { content_hash: 'v2', lifecycle_status: 'failed', dispatch_refusal_code: 'missing_credential' } };
    assert.match(tray(), /reviewer’s API key or sign in/);
    assert.match(tray(), /data-skill-action="open_secrets"/);
    pending.skill_review.current.content_hash = 'v1';
    assert.doesNotMatch(tray(), /reviewer’s API key/);
});

test('page-module faults and holds are owner-visible and keep recovery discoverable', () => {
    const faulty = renderInstalledSkillCard(skill({ enabled: true }), new Set(), new Set(), {}, {
        pageModules: { faults: [{ skill: 'demo', reason: 'boom', current: true }], held: [] },
    });
    assert.deepEqual(chipOf(faulty).slice(1), ['warn', 'Off in this window']);
    assert.match(traysOf(faulty), /page module stopped in this window: boom/);
    assert.doesNotMatch(traysOf(faulty), /data-host-module-key/);
    const held = renderInstalledSkillCard(skill({ enabled: true }), new Set(), new Set(), {}, {
        pageModules: { faults: [], held: [{ key: 'demo:voice', skill: 'demo', reason: 'start' }] },
    });
    assert.match(traysOf(held), /Held back: the page stopped while this was starting last time\./);
    assert.match(held, /data-skill-action="start_host_module"[^>]*data-host-module-key="demo:voice"/);
    const stale = renderInstalledSkillCard(skill({ enabled: true }), new Set(), new Set(), {}, {
        pageModules: { faults: [{ skill: 'demo', reason: 'old', current: false }], held: [] },
    });
    assert.equal(chipOf(stale), null, 'stale faults do not add a chip to the normal enabled switch');
    assert.match(stale, /class="skills-toggle"[^>]*checked/);
});

// The card that starts Skills: one row per standing case, in the words Settings uses, with the same action, and none
// at all without a case.
test('the Skills card holds a row per page-module case with its own action, and stands only while one does', () => {
    const card = { innerHTML: '', hidden: true };
    const facts = {
        faults: [{ key: 'demo:stt', revision: 'r3', skill: 'demo', skill_label: 'Demo', label: 'Dictation', reason: 'boom <b>', current: true }],
        held: [{ key: 'demo:tts', revision: 'r3', skill: 'demo', skill_label: 'Demo', label: 'Reading', reason: 'start' }],
    };
    paintPageModuleCases(card, facts);
    assert.equal(card.hidden, false);
    const rows = card.innerHTML.split('<div class="ui-row" ').slice(1);
    assert.equal(rows.length, 2, 'two modules of one skill are two rows');
    assert.match(rows[0], /data-page-module-case="demo:stt@r3"/);
    assert.match(rows[0], />Dictation \(Demo\) stopped working</);
    assert.match(rows[0], /boom &lt;b&gt;/, 'an authored reason is text');
    assert.match(rows[0], /<button[^>]*data-skills-reveal="demo"[^>]*>Open</);
    assert.doesNotMatch(rows[0], /start_host_module/);
    assert.match(rows[1], />Reading \(Demo\) did not start</);
    assert.match(rows[1], /data-skill-action="start_host_module"[^>]*data-host-module-key="demo:tts" data-host-module-revision="r3"[^>]*>Start it</);
    assert.match(card.innerHTML, /class="status-mark"[^>]*data-shape="dot" data-hue="owner"/, 'each row wears the owner\'s dot');
    paintPageModuleCases(card, { ...facts, stopped: true });
    assert.doesNotMatch(card.innerHTML, /start_host_module/, 'after Panic no Start it is offered');
    assert.match(card.innerHTML, /Reload this page to restore it\./);
    paintPageModuleCases(card, { faults: [], held: [] });
    assert.deepEqual([card.hidden, card.innerHTML], [true, ''], 'no case: no card');
    paintPageModuleCases(null, facts);  // a page without the card draws nothing
});

test('a skill\'s own Start it names the revision it was drawn for', () => {
    const held = renderInstalledSkillCard(skill({ enabled: true }), new Set(), new Set(), {}, {
        pageModules: { faults: [], held: [{ key: 'demo:voice', revision: 'r7', skill: 'demo', reason: 'start' }] },
    });
    assert.match(held, /data-host-module-key="demo:voice" data-host-module-revision="r7"/);
});

test('faults and held siblings of one skill both retain their page facts', () => {
    const html = renderInstalledSkillCard(skill({ enabled: true }), new Set(), new Set(), {}, {
        pageModules: {
            faults: [{ skill: 'demo', reason: 'voice failed', current: true }],
            held: [{ key: 'demo:tts', skill: 'demo', reason: 'start' }],
        },
    });
    assert.match(html, /page module stopped in this window: voice failed/);
    assert.match(html, /data-skill-action="start_host_module"[^>]*data-host-module-key="demo:tts"/);
});

test('page attention keeps an overflow update fact in Details', () => {
    const row = skill({
        enabled: true,
        install: { update_available: { version: '2.0.0' }, release: { version: '1.0.0' } },
    });
    const html = renderInstalledSkillCard(row, new Set(['demo']), new Set(), {}, {
        pageModules: { faults: [], held: [{ key: 'demo:voice', skill: 'demo', reason: 'start' }] },
    });
    assert.match(html, /data-skill-detail-overflow/);
    assert.match(html, /2\.0\.0 is available/);
    assert.match(html, /data-skill-action="update"/);
});

test('updates: one click for an unmodified skill, «Update…» asks what to keep for a modified one', () => {
    const plain = traysOf(renderInstalledSkillCard(row('weather')));
    assert.match(plain, /v0\.3\.2 is available\./);
    assert.match(plain, /data-skill-action="update"[^>]*>Update</);
    const modified = renderInstalledSkillCard(row('anime_studio'));
    assert.match(traysOf(modified), /Ouroboros Community has v3\.2\.0\. You changed this skill here, so updating asks what to keep\./,
        'the host recorded the owner’s edit of these bytes');
    const unrecordedUpdate = row('anime_studio');
    unrecordedUpdate.review_gate = { executable_review: false, blocking_reason: 'review_pending' };
    assert.match(traysOf(renderInstalledSkillCard(unrecordedUpdate)), /This skill was changed here, so updating asks what to keep\./);
    assert.match(traysOf(modified), />Update…</);
    assert.match(modified, /Modified · edited by you/, 'the host recorded the owner’s edit of these bytes');
    assert.equal(installedWhoHtml(row('anime_studio')).split(' · ').slice(-1)[0], 'edited by you here (now v3.3.0)');
    assert.match(installedWhoHtml(row('anime_studio')), /^<span data-i18n-authored>Ouroboros Community<\/span> · installed v2\.12\.0 /);
    const unrecorded = row('claudexor_quotas');
    assert.match(renderInstalledSkillCard(unrecorded), /data-tone="neutral">Modified</, 'nobody recorded who changed it');
    assert.equal(installedWhoHtml(unrecorded).split(' · ').slice(-1)[0], 'changed here');
    const unknownBase = row('weather');
    unknownBase.install.base_known = false;
    assert.match(traysOf(renderInstalledSkillCard(unknownBase)), /Ouroboros has v0\.3\.2\. Its original files aren’t known, so updating asks what to keep\./);
    const sameLabel = row('weather');
    sameLabel.install.update_available.version = '0.3.1';
    assert.match(traysOf(renderInstalledSkillCard(sameLabel)), /changed the files of v0\.3\.1 \(same version label\)/);
});

test('withdrawn and left-source skills say so; a withdrawn one offers Uninstall', () => {
    const withdrawn = traysOf(renderInstalledSkillCard(row('old_tool')));
    assert.match(withdrawn, /Ouroboros Community withdrew v0\.2\.0 on 16 Oct: Sends data to an unnamed server\./);
    assert.match(withdrawn, /data-skill-action="uninstall"[^>]*>Uninstall</);
    assert.equal(installedSkillModel(row('old_tool')).needs, true);
    assert.match(traysOf(renderInstalledSkillCard(row('gone_tool'))), /No longer in Ouroboros Community\. It keeps working; it won’t get updates\./);
    assert.equal(installedSkillModel(row('gone_tool')).needs, false);
});

test('a rejected update names the restored state and offers findings and owner skip; a pending update stays off', () => {
    const rejected = FIXES.find((skill) => skill.name === 'update_rejected');
    const html = renderInstalledSkillCard(rejected);
    assert.match(traysOf(html), /its review found problems; the previous version runs\./);
    assert.match(traysOf(html), /data-skill-action="read_findings"[^>]*>See findings</);
    assert.match(traysOf(html), /data-skill-action="update_without_review"[^>]*>Update without review</);
    assert.match(traysOf(html), /data-skill-action="update"[^>]*>Update</);
    assert.equal(chipOf(html), null);
    const pending = renderInstalledSkillCard(FIXES.find((skill) => skill.name === 'pending_update'));
    assert.match(traysOf(pending), /Updating to 2\.0\.0: it stays off until the review finishes\./);
    assert.match(pending, /class="skills-toggle"[^>]*disabled/);
    assert.doesNotMatch(traysOf(pending), /data-skill-action="update"/);
    const ordinary = renderInstalledSkillCard(row('weather'));
    assert.doesNotMatch(ordinary, /previous version runs|data-skill-action="update_without_review"/);
});

test('self-check is escaped, abbreviated in the review sentence, complete in Details and has no pending chip', () => {
    const checked = FIXES.find((skill) => skill.name === 'self_checked');
    const html = renderInstalledSkillCard(checked);
    assert.match(reviewSentence(checked), /^Ouroboros read it before accepting it and recorded why: “/);
    assert.ok(reviewSentence(checked).length < checked.install.check.notes.length);
    assert.doesNotMatch(html, /<script>|>pending<|Reviewed on this computer/);
    assert.match(html, /&lt;script&gt;/);
    assert.ok(html.includes(checked.install.check.notes.replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')));
    const changed = structuredClone(checked);
    changed.review_gate = { ...changed.review_gate, executable_review: false, blocking_reason: 'review_pending' };
    changed.executable_review = false;
    assert.equal(reviewSentence(changed), 'Not reviewed for its current files.');
});

test('a passed review stays the evidence while a newer round has no verdict: one sentence, no pending chip', () => {
    const detailsReview = (html) => html.split('data-skill-detail-review>')[1].split('</div>')[0];
    const waiting = skill({ review_status: 'pending', skill_review: { current: { review_round: 2, snapshot_attempt: 2, content_hash: 'd853fe070533aa', status: 'pending' }, history: [] } });
    assert.equal(reviewSentence(waiting), 'Reviewed on this computer · passed · a new review (round 2) is pending.');
    assert.doesNotMatch(detailsReview(renderInstalledSkillCard(waiting)), /ui-chip/, 'no verdict yet is no chip, never a green pending');
    // Without a newer round the passed review is said alone, beside its verdict.
    assert.equal(reviewSentence(skill()), 'Reviewed on this computer · passed.');
    // Allowed to run is not passed: findings, an author's acceptance and Cyber Pro's judgment each say what they are.
    const runs = (reason, facts = {}) => reviewSentence(skill({ review_gate: { executable_review: true, blocking_reason: reason }, ...facts }));
    assert.equal(runs('blockers_allowed_by_advisory_enforcement', { review_status: 'blockers' }), 'Review found problems; it may still run.');
    for (const [reason, facts] of [['cyber_authority', { review_status: 'pending' }], ['cyber_authority', { review_status: 'blockers', review_stale: true }],
        ['author_accepted_advisory', { review_status: 'clean', review_stale: true }], ['author_accepted_advisory', { review_status: 'pending' }]]) {
        assert.equal(runs(reason, facts), 'No review passed its current files; it may still run.', `${reason} ${JSON.stringify(facts)}`);
    }
    assert.equal(runs('cyber_authority', { review_status: 'blockers' }), 'Review found problems; it may still run.');
    assert.equal(runs('cyber_authority'), 'Reviewed on this computer · passed.', 'a current clean verdict passed, whoever admits it');
    assert.equal(runs('author_accepted_advisory', { review_status: 'warnings' }), 'Reviewed on this computer · passed with notes.');
    assert.match(detailsReview(renderInstalledSkillCard(skill())), /data-tone="ok"[^>]*>clean</);
    // The word of a review of earlier files never stands beside "No review passed its current files"; current findings keep theirs.
    const gate = { executable_review: true, blocking_reason: 'author_accepted_advisory' };
    assert.doesNotMatch(detailsReview(renderInstalledSkillCard(skill({ review_gate: gate, review_status: 'clean', review_stale: true }))), /ui-chip/);
    assert.match(detailsReview(renderInstalledSkillCard(skill({ review_gate: gate, review_status: 'blockers' }))), /data-tone="danger"[^>]*>blockers</);
});

test('per-release withdrawal names the withdrawn version supplied by the host', () => {
    const withdrawn = structuredClone(FIXES.find((skill) => skill.name === 'old_tool'));
    withdrawn.install.withdrawn.version = '0.1.9';
    assert.match(traysOf(renderInstalledSkillCard(withdrawn)), /Version 0\.1\.9 was withdrawn by Ouroboros Community: Sends data to an unnamed server\./);
    withdrawn.install.update_available = { version: '0.1.8', digest: 'c'.repeat(64) };
    const tray = traysOf(renderInstalledSkillCard(withdrawn));
    assert.match(tray, /data-skill-action="update"[^>]*>Update</);
    assert.match(tray, /data-skill-action="uninstall"[^>]*>Uninstall</);
    assert.match(tray, /v0\.1\.8/);
    delete withdrawn.install.withdrawn.version;
    assert.doesNotMatch(traysOf(renderInstalledSkillCard(withdrawn)), /data-skill-action="update"/);
});

test('each rejected update states its cause and keeps the reviewed retry; only findings have a findings action', () => {
    const causes = { rejected_newer: 'its review found problems', review_unfinished: 'its review didn&#39;t finish',
        preflight_failed: 'its file checks failed', landing_failed: 'it couldn&#39;t be installed',
        registry_rejected: 'its review didn&#39;t finish' };
    for (const row of ROUND2) {
        const tray = traysOf(renderInstalledSkillCard(row));
        assert.ok(tray.includes(`${causes[row.name]}; the previous version runs.`), tray);
        assert.equal(tray.includes('data-skill-action="update"'), Boolean(row.install.update_available));
        assert.equal(tray.includes('data-skill-action="read_findings"'), ['review_blockers', 'preflight_failed'].includes(row.install.update_rejected.reason));
        assert.equal(tray.includes('data-skill-action="update_without_review"'), row.name !== 'rejected_newer');
        if (row.name === 'rejected_newer') assert.match(tray, /v0\.3\.3 is available/);
        const unavailable = structuredClone(row);
        unavailable.install.update_available = null;
        assert.doesNotMatch(traysOf(renderInstalledSkillCard(unavailable)), /data-skill-action="update"/);
        assert.match(traysOf(renderInstalledSkillCard(unavailable)), /data-skill-action="update_without_review"/);
        delete unavailable.install.update_available;
        assert.match(traysOf(renderInstalledSkillCard(unavailable)), /data-skill-action="update_without_review"/);
        delete unavailable.install.update_rejected.digest;
        assert.doesNotMatch(traysOf(renderInstalledSkillCard(unavailable)), /data-skill-action="update_without_review"/);
    }
});

test('conflicts lock an off switch with a visible reason but never trap an enabled skill', () => {
    const conflict = { code: 'skill_conflict', skills: ['beta'], omitted: 0 };
    const off = renderInstalledSkillCard(skill({ conflict }));
    assert.match(off, /class="ui-switch is-locked"/);
    assert.match(off, /input type="checkbox" class="skills-toggle"[^>]*disabled/);
    assert.match(traysOf(off), /Uses the same tool names as beta\. Turn one of them off to use the other\./);
    assert.match(off, /aria-describedby="skill-trays-demo"/, 'the locked switch points at the visible explanation');
    const on = renderInstalledSkillCard(skill({ conflict, enabled: true }));
    assert.doesNotMatch(on, /input type="checkbox" class="skills-toggle"[^>]*disabled/);
});

test('a pending lifecycle job shows its words and locks the switch on the intended side', () => {
    const html = renderInstalledSkillCard(skill({ enabled: true, lifecycle_pending: true, lifecycle_kind: 'disable', lifecycle_status: 'running' }));
    assert.deepEqual(chipOf(html).slice(1), ['neutral', 'Turning off…']);
    assert.match(html, MOVING);
    assert.match(html, /input type="checkbox" class="skills-toggle"[^>]*data-skill="demo"\s+disabled/);
    const failed = renderInstalledSkillCard(skill({ lifecycle_status: 'failed', lifecycle_kind: 'enable', lifecycle_error: 'reconcile failed' }));
    assert.deepEqual(chipOf(failed).slice(1), ['danger', 'Enable failed']);
    assert.match(failed, /reconcile failed/);
});

test('#335: a repairable preflight failure offers Ask Ouroboros to fix and never Skip review', () => {
    const preflight = skill({
        type: 'extension', review_status: 'pending', review_gate: { executable_review: false, preflight_failed: true },
        executable_review: false,
        review_findings: [{ item: 'skill_preflight', verdict: 'FAIL', severity: 'critical',
            reason: JSON.stringify({ manifest: [{ item: 'manifest_entry_exists', ok: false, detail: 'missing entry: plugin.py' }], ok: false }) }],
    });
    const html = renderInstalledSkillCard(preflight);
    assert.match(traysOf(html), /First: “Preflight failed — manifest_entry_exists: missing entry: plugin\.py”/);
    assert.match(traysOf(html), /data-skill-action="repair"[^>]*>Ask Ouroboros to fix</);
    assert.doesNotMatch(html, /attest_review/, 'Skip review would be refused by the file check');
    assert.doesNotMatch(html, /skills-menu-item skills-review"/, 'Review again would fail the same way');
    // A non-repairable native payload keeps its Review path.
    const native = renderInstalledSkillCard({ ...preflight, source: 'native', payload_root: '' });
    assert.doesNotMatch(native, /data-skill-action="repair"/);
    assert.match(native, /skills-menu-item skills-review"/);
});

test('a stale recorded preflight failure keeps Review first and offers the fix from the menu (D11)', () => {
    const html = renderInstalledSkillCard(skill({
        review_status: 'pending', review_stale: true, executable_review: false,
        review_gate: { executable_review: false, preflight_failed: false, preflight_failed_stale: true },
    }));
    assert.match(traysOf(html), /The last file check failed on earlier files\. Review the current files, or ask Ouroboros to fix it\./);
    assert.match(traysOf(html), /data-skill-action="rereview"[^>]*>Review</);
    assert.match(html, /skills-menu-item skills-repair-stale" data-skill="demo" data-skill-action="repair">Ask Ouroboros to fix</);
});

test('the menu carries details, review again, make runnable, publish and exactly the removal the host names', () => {
    const made = renderInstalledSkillCard(skill({ type: 'instruction', source: 'self_authored', is_self_authored: true, removal: 'delete' }));
    assert.match(made, /skills-make-runnable" data-skill="demo" data-skill-action="repair">Make runnable</);
    assert.match(made, /skills-delete-local"[^>]*data-skill-action="delete"[^>]*>Delete</);
    assert.doesNotMatch(made, /skills-uninstall/);
    const sourced = renderInstalledSkillCard(row('weather'));
    assert.match(sourced, /skills-uninstall"[^>]*>Uninstall</);
    assert.doesNotMatch(sourced, /skills-delete-local/);
    // Inverted pin: a built-in is removed like any skill (owner decision 17.10 «7. A»); the host says so.
    assert.match(renderInstalledSkillCard(row('telegram')), /skills-uninstall"[^>]*>Uninstall</);
    const unnamed = renderInstalledSkillCard({ ...row('weather'), removal: '' });
    assert.doesNotMatch(unnamed, /skills-uninstall|skills-delete-local/, 'the card derives no removal of its own');
});

test('Publish follows the host verdict: task_start_allowed decides, a missing token is said in Details', () => {
    const allowed = renderInstalledSkillCard(skill({ submit_hub: { visible: true, task_start_allowed: true, disabled: true, reason: '' } }));
    assert.match(allowed, /skills-submit-hub"[^>]*data-submit-disabled="false"[^>]*>Publish…</);
    const legacy = renderInstalledSkillCard(skill(), new Set(), new Set(), {}, { githubTokenConfigured: false });
    assert.match(legacy, /data-submit-disabled="true"/);
    assert.match(legacy, /Publishing needs a GitHub token: Settings › Accounts and keys › GitHub\./);
    assert.doesNotMatch(renderInstalledSkillCard(skill({ source: 'native' })), /skills-submit-hub/);
});

test('the head\'s first line holds the name, the chip, then ⋯ and the switch at the very end; purpose and who run under it, Show less beside Details', () => {
    const html = renderInstalledSkillCard(skill({ enabled: true, description: 'Reads the forecast.', lifecycle_pending: true, lifecycle_kind: 'disable' }));
    const row = /<div class="skills-card-head-row">(.*?)<\/div>\s*<p class="skills-card-purpose" data-i18n-authored>/s.exec(html)?.[1] || '';
    assert.ok(row, 'the purpose follows the first line, outside it');
    const order = ['skills-head-title', 'skills-card-status', 'skills-card-menu-trigger', 'ui-switch'].map((name) => row.indexOf(name));
    assert.ok(order.every((at, i) => at >= 0 && (i === 0 || at > order[i - 1])), `one line in reading order: ${order}`);
    // Its More is the shell's one ⋯, its name also its tooltip (owner decision 27.11.2026), read from the drawn button.
    const card = drawn(html);
    assert.deepEqual(moreTriggerFaults(card), []);
    // It opens a menu and is drawn shut, before any use.
    assert.deepEqual(card.querySelectorAll('.skills-card-menu-trigger').map((more) => [more.dataset.skillMenuTrigger, more.getAttribute('aria-label'),
        more.getAttribute('aria-haspopup'), more.getAttribute('aria-expanded')]), [['', 'More actions for demo', 'menu', 'false']]);
    assert.match(html, /<p class="skills-card-purpose" data-i18n-authored>Reads the forecast\.<\/p>\s*<div class="skills-card-who">/);
    // Details opens on a Purpose row, hidden and empty until the two lines on the card are measured to cut the words.
    assert.match(html, /<div class="skills-details-body">\s*<div class="skills-detail-row" data-skill-detail-purpose hidden><span class="skills-detail-label">Purpose<\/span><span class="skills-detail-value" data-i18n-authored><\/span><\/div>/);
    assert.equal(html.split('Reads the forecast.').length, 2, 'the words are drawn once');
});

test('folded to a row, a card says beside its name where it came from and the one thing that waits: its chip, else that it needs you, else tools or an update', () => {
    const said = (extra) => {
        const html = renderInstalledSkillCard(skill({ enabled: true, ...extra }));
        return html.match(/<span class="skills-card-row">(.*?)<\/span><span class="skills-card-status">(.*?)<\/span><\/div><div class="skills-card-toggle">/s)
            .slice(1).map((part) => part.replace(/<[^>]+>/g, ''));
    };
    const install = { source: { id: 'hub', name: 'Hub Skills', kind: 'hub' }, release: { version: '1.0.0' } };
    const update = { ...install, update_available: { version: '2.0.0', digest: 'd' } };
    assert.deepEqual(said({}), ['Made here', '']);
    assert.deepEqual(said({ source: 'ouroboroshub', install }), ['Hub Skills', '']);
    assert.deepEqual(said({ source: 'ouroboroshub', install: update }), ['Hub Skills · update available', '']);
    // A chip says it already, and stays the only word of it; what needs the owner without a chip of its own says that much.
    assert.deepEqual(said({ source: 'ouroboroshub', install: update, enabled: false, review_status: 'pending', review_gate: null, executable_review: false }), ['Hub Skills', 'Not reviewed yet']);
    assert.deepEqual(said({ source: 'ouroboroshub', install: { ...update, withdrawn: { reason: 'broken' } } }), ['Hub SkillsNeeds you', '']);
    const server = (facts) => ({ mcp_servers: [{ id: 'mail', configured: true, listed: true, ...facts }] });
    assert.deepEqual([{}, { configured: false }, { configured: false, bound: true }, { error: 'refused' }].map((facts) => said(server(facts))[0]),
        ['Made here', 'Made here · tools not connected', 'Made here · tools off', 'Made here · tools unavailable']);
    assert.deepEqual(said({ deployment: { state: 'met' } }), ['Made here · required by your organization', ''], 'why its switch is locked on');
    // A record of the queue is never a row.
    assert.deepEqual(said({ lifecycle_virtual: true, lifecycle_status: 'running', lifecycle_kind: 'install', lifecycle_pending: true }), ['', 'Installing…']);
    // The control that folds the card stands after Details, a fold that is open now; a record of the queue has none.
    assert.match(renderInstalledSkillCard(skill()), /<\/details><button type="button" class="btn btn-ghost btn-sm skills-card-fold" data-skill-fold aria-expanded="true">Show less<\/button>/);
    assert.doesNotMatch(renderInstalledSkillCard(skill({ lifecycle_virtual: true })), /data-skill-fold/);
});

test('a purpose folds on the shared edge only when its words overflow, and Details shows it whole only then', () => {
    // A list of installed cards as a page holds them: each card its purpose (or none) and its Details row.
    const card = ({ scrollHeight = 0, clientHeight = 0, clipped = false, purpose = true, queued = false } = {}) => {
        const words = { textContent: clipped ? 'Long words.' : '' };
        const row = queued ? null : { hidden: !clipped, querySelector: () => words };
        const element = { hasAttribute: (name) => queued && name === 'data-lifecycle-virtual',
            querySelector: (selector) => (selector === '.skills-card-purpose' ? node : selector === '[data-skill-detail-purpose]' ? row : null) };
        const node = purpose ? { scrollHeight, clientHeight, textContent: 'Long words.', attrs: new Set(clipped ? ['data-fold-clipped'] : []),
            toggleAttribute(name, on) { if (on) this.attrs.add(name); else this.attrs.delete(name); },
            closest: (selector) => (['.skills-card', '.skills-installed-card'].includes(selector) ? element : null) } : null;
        return { element, node, row, words };
    };
    const long = card({ scrollHeight: 72, clientHeight: 48 }), short = card({ scrollHeight: 24, clientHeight: 48 });
    const shrunk = card({ scrollHeight: 48, clientHeight: 48, clipped: true });
    const cleared = card({ purpose: false, clipped: true }), queued = card({ scrollHeight: 72, clientHeight: 48, queued: true });
    const cards = [long, short, shrunk, cleared, queued];
    foldInstalledPurposes({ querySelectorAll: (selector) => (selector.includes('skills-card-purpose')
        ? cards.filter((one) => one.node).map((one) => one.node) : cards.map((one) => one.element)) });
    assert.ok(long.node.attrs.has('data-fold-clipped') && !long.row.hidden && long.words.textContent === 'Long words.', 'cut: faded, whole in Details');
    assert.ok(!short.node.attrs.has('data-fold-clipped') && short.row.hidden && short.words.textContent === '', 'whole already: no fade, no repeat');
    assert.ok(!shrunk.node.attrs.has('data-fold-clipped') && shrunk.row.hidden && shrunk.words.textContent === '', 'a wider card that fits it drops both');
    assert.ok(cleared.row.hidden && cleared.words.textContent === '', 'a purpose the listing cleared leaves Details with its words');
    assert.ok(!queued.node.attrs.has('data-fold-clipped'), 'a queued install keeps its words whole, unfolded');
});

test('a locked Publish says why under itself; Open Settings stands only where the verdict names the key to set', () => {
    const missing = { visible: true, task_start_allowed: false, disabled: true, state: 'hard_block',
        reason: 'Configure GITHUB_TOKEN in Settings → Accounts and keys', needs_key: 'GITHUB_TOKEN' };
    const locked = renderInstalledSkillCard(skill({ submit_hub: missing }));
    // Still aria-disabled, never disabled: a later verdict unlocks the same open menu in place.
    assert.match(locked, /skills-submit-hub"[^>]*aria-disabled="true" aria-describedby="skill-publish-reason-demo">Publish…<\/button><p class="ui-menu-note" role="none" id="skill-publish-reason-demo" data-submit-note>Configure GITHUB_TOKEN in Settings → Accounts and keys<\/p><button type="button" role="menuitem" class="skills-menu-item" data-skill="demo" data-skill-action="open_secrets" data-keys="GITHUB_TOKEN" data-submit-remedy aria-describedby="skill-publish-reason-demo">Open Settings<\/button>/);
    assert.doesNotMatch(locked, /skills-submit-hub"[^>]* disabled[ >]/);
    // The same words without a typed key (here a host that refuses for another reason) offer no Open Settings.
    const other = renderInstalledSkillCard(skill({ submit_hub: { ...missing, needs_key: '' } }));
    assert.match(other, /data-submit-note>Configure GITHUB_TOKEN/);
    assert.doesNotMatch(other, /data-submit-remedy|Open Settings/, 'a remedy is never read out of the reason');
    // An admitted Publish with an advisory reason and a hidden one say nothing under the item.
    const admitted = renderInstalledSkillCard(skill({ submit_hub: { visible: true, task_start_allowed: true, disabled: false,
        reason: 'Open Publish to check the current bytes before publication', needs_key: '' } }));
    assert.doesNotMatch(admitted, /data-submit-note|data-submit-remedy|aria-describedby="skill-publish-reason/);
    assert.doesNotMatch(renderInstalledSkillCard(skill({ submit_hub: { ...missing, visible: false } })), /skills-submit-hub|data-submit-note/);
    // The page's own token fact for a listing without a verdict: a missing token is the same typed key, an unknown one none.
    const legacy = renderInstalledSkillCard(skill(), new Set(), new Set(), {}, { githubTokenConfigured: false });
    assert.match(legacy, /data-submit-note>Publishing needs a GitHub token: Settings › Accounts and keys › GitHub\.<\/p><button[^>]*data-keys="GITHUB_TOKEN" data-submit-remedy/);
    const unknown = renderInstalledSkillCard(skill(), new Set(), new Set(), {}, { githubTokenConfigured: null });
    assert.match(unknown, /data-submit-note>GitHub token status unavailable\. Try again at the top of the page\.<\/p>/);
    assert.doesNotMatch(unknown, /data-submit-remedy/);
    // Each card's reason has its own id: two skills' menus never point at one note.
    const ids = [skill({ submit_hub: missing }), skill({ name: 'other', submit_hub: missing })]
        .map((row) => /id="(skill-publish-reason-[^"]+)"/.exec(renderInstalledSkillCard(row))[1]);
    assert.deepEqual(ids, ['skill-publish-reason-demo', 'skill-publish-reason-other']);
});

test('Details keep the record: review sentence and verdict, what it can use, the install record and live state', () => {
    const weather = renderInstalledSkillCard(row('weather'), new Set(), new Set(), LISTING.live);
    assert.match(weather, /Installed without review on 20 Sept? because you trust Ouroboros\./, 'the locale’s own month abbreviation');
    assert.doesNotMatch(weather, /data-tone="ok">pending</, 'no «pending» verdict beside a skill that runs on its install basis');
    assert.match(weather, /Internet · A widget and a settings section · Its own pages inside Ouroboros/);
    // Ouroboros installed it: the host's listing carries the task and the reason from the install record (B8).
    assert.match(weather, /v0\.3\.1 · <code data-i18n-authored>0305fd55a4c7786753043df9<\/code> · installed without review — you trusted <span data-i18n-authored>Ouroboros<\/span> · by Ouroboros · in task <span data-i18n-authored>t-weather<\/span> · because: <span data-i18n-authored>the owner asked for the forecast</);
    assert.match(weather, />Loaded</);
    // The host's acceptance basis for these exact bytes decides the sentence, not the install basis alone.
    const install = { source: { id: 'ouroboros', name: 'Ouroboros' }, basis: 'trusted', installed_at: '2026-10-12T10:00:00Z', release: { version: '1.0.0' } };
    const trusted = skill({ review_status: 'pending', review_gate: { executable_review: true, blocking_reason: 'trusted_source' }, install });
    assert.equal(reviewSentence(trusted), 'Installed without review on 12 Oct because you trust Ouroboros.');
    const changed = skill({ review_status: 'pending', review_gate: { executable_review: false, blocking_reason: 'review_pending' }, install });
    assert.equal(reviewSentence(changed), 'Not reviewed for its current files.', 'a trusted install whose bytes changed is not «installed without review»');
    const reviewed = skill({ review_status: 'clean', review_gate: { executable_review: true, blocking_reason: 'trusted_source' }, install });
    assert.equal(reviewSentence(reviewed), 'Reviewed on this computer · passed.', 'a passed review of these bytes is said first');
    assert.equal(reviewSentence(skill({ review_status: 'pending', review_gate: { executable_review: true, blocking_reason: 'owner_skip' } })),
        'You skipped the review; it runs unreviewed.');
    assert.equal(reviewSentence(row('anime_studio')), 'Edited by you here; it runs without a new review.');
    assert.equal(reviewSentence(skill({ review_profile: 'owner_attested' })), 'You skipped the review; it runs unreviewed.');
    // Without a recorded task or reason the line says neither.
    const untold = row('weather');
    delete untold.install.task_id;
    delete untold.install.reason;
    assert.match(renderInstalledSkillCard(untold), /· by Ouroboros</);
    const worker = renderInstalledSkillCard(skill({ enabled: true, live_loaded: true, dispatch_live: true, process: 'worker' }));
    assert.match(worker, />Loaded · worker</);
});

test('a place is the owner\'s choice on its sheet: no Presence runtime form on the card, even from an old listing', () => {
    const html = renderInstalledSkillCard(skill({
        presence_runtime: {
            defaults: { model_slot: 'main', inline_max_rounds: 10 }, overrides: { model_slot: 'light', inline_max_rounds: 7 },
            workspace_root: '/work/reports & notes', state_fingerprint: 'a'.repeat(64),
        },
    }));
    assert.doesNotMatch(html, /presence-runtime|name="workspace_root"|Inline rounds/);
});

test('a connector card wears its icon and «Connects …»; a chat writer without a place says whose its messages are', () => {
    const connector = renderInstalledSkillCard(skill({ connects: ['Slack'], icon: { name: 'chat' } }));
    assert.match(connector, /<span class="skills-card-icon" aria-hidden="true"><svg/);
    assert.match(connector, /data-tone="neutral">Connects Slack</);
    assert.doesNotMatch(renderInstalledSkillCard(skill()), /skills-card-icon|Connects /);
    const bridge = renderInstalledSkillCard(skill({ permissions: ['net', 'inject_chat'] }));
    assert.match(bridge, /<p class="skills-card-facts">Messages from here count as yours<\/p>/);
    const place = renderInstalledSkillCard(skill({ permissions: ['inject_chat', 'presence'], connects: ['A2A'] }));
    assert.doesNotMatch(place, /count as yours/, 'a place declaration speaks for its messages instead');
});

test('findings are built on first open from the rows in memory, once', () => {
    const rows = [row('minecraft-widget')];
    const details = (open, built = false, name = 'minecraft-widget') => ({
        open, dataset: { skillFindings: name }, childElementCount: built ? 2 : 1, inserted: [],
        insertAdjacentHTML(where, markup) { this.inserted.push([where, markup]); },
    });
    const closed = details(false);
    assert.equal(fillFindingsOnOpen(closed, rows), false);
    const opened = details(true);
    assert.equal(fillFindingsOnOpen(opened, rows), true);
    assert.match(opened.inserted[0][1], /widget\.js::set permits/);
    assert.equal(fillFindingsOnOpen(details(true, true), rows), false, 'a built list survives re-opening');
    const gone = details(true, false, 'vanished');
    fillFindingsOnOpen(gone, rows);
    assert.match(gone.inserted[0][1], /not in the current list/);
    assert.equal(fillFindingsOnOpen({ open: true, dataset: {} }, rows), false, 'other disclosures are not ours');
});

test('made here means created on this computer without an install record', () => {
    assert.equal(isMadeHere(row('zoom_meeting')), true);
    assert.equal(isMadeHere(row('weather')), false);
    assert.equal(isMadeHere(row('telegram')), false);
});

test('skill titles prefer the optional title, then connector label, then canonical id', () => {
    const connector = { connects: ['Mail'], contributes: [{ provides: 'place', label: 'Mailbox' }] };
    for (const [fields, expected] of [[{ ...connector, title: 'Email tools' }, 'Email tools'],
        [connector, 'Mailbox'], [{ connects: ['Mail'] }, 'demo'], [{}, 'demo']]) {
        const html = renderInstalledSkillCard(skill(fields));
        assert.equal(doorName(html), expected);
        assert.match(html, /data-skill="demo"/);
        assert.match(html, /skills-detail-label">ID<\/span><span class="skills-detail-value"><code data-i18n-authored>demo<\/code><\/span>/);
    }
});

test('a stopped Skills-page reviewer of these bytes is continued by its own action beside a new review', () => {
    // The real projection after a stopped seat (gateway /api/extensions): the job failed without a verdict
    // and its record's card row offers the seat (skill_review_history.ledger_history_rows).
    const offer = { seat_id: 'review-s', operation_id: 'op-1', run_id: 'run-1', cause: 'Account limit reached' };
    const stopped = (rows) => skill({ review_status: 'pending', review_gate: { executable_review: false }, executable_review: false,
        content_hash: 'h1', skill_review: { current: { lifecycle_status: 'failed', content_hash: 'h1', record_id: 'rl-1',
            terminal_reason: 'no verdict was formed' }, history: rows } });
    const row = { record_id: 'rl-1', content_hash: 'h1', task_id: 'api_skill_review', continuable_seats: [offer] };
    const html = traysOf(renderInstalledSkillCard(stopped([row])));
    assert.match(html, /The review didn’t finish: no verdict was formed/);
    assert.match(html, /A reviewer stopped with work it can continue from where it stopped\./);
    const actions = [...html.matchAll(/<button[^>]*data-skill-action="([^"]+)"[^>]*>([^<]+)</g)].map((m) => [m[1], m[2]]);
    assert.deepEqual(actions.slice(0, 2), [['continue_review', 'Continue review'], ['review', 'Try again']]);
    assert.deepEqual(continuableReview(stopped([row])), row);
    // Other bytes, nothing offered, or no record: a new review is the only move.
    for (const other of [{ ...row, content_hash: 'h0' }, { ...row, continuable_seats: [] }, { ...row, record_id: '' }]) {
        assert.equal(continuableReview(stopped([other])), null);
        assert.doesNotMatch(renderInstalledSkillCard(stopped([other])), /continue_review/);
    }
});

test('a declared secret that is not set is a neutral tray with Open Accounts and keys and puts the card in Needs you; unknown is said, never a value', () => {
    const fields = (state) => ({ secret_config: { fields: [{ id: 'botToken', key: 'TELEGRAM_BOT_TOKEN', state }] } });
    const missing = renderInstalledSkillCard(skill({ enabled: true, ...fields('missing') }));
    assert.match(traysOf(missing), /TELEGRAM_BOT_TOKEN is not set\.<div class="skills-tray-note">Save it in Settings › Accounts and keys\.<\/div>/);
    assert.doesNotMatch(traysOf(missing), /next read|some skills|Disable and Enable/, 'when it applies is the skill’s own status');
    assert.match(traysOf(missing), /data-skill-action="open_secrets"[^>]*>Open Accounts and keys</);
    // The button names the keys it is about, so Accounts and keys opens at that key's row (skills.js `row`).
    const keysOf = (html) => /data-skill-action="open_secrets" data-keys="([^"]*)"/.exec(traysOf(html))?.[1];
    assert.equal(keysOf(missing), 'TELEGRAM_BOT_TOKEN');
    const two = renderInstalledSkillCard(skill({ enabled: true, secret_config: { fields: [
        { id: 'botToken', key: 'TELEGRAM_BOT_TOKEN', state: 'missing' }, { id: 'proxy', key: 'TELEGRAM_PROXY', state: 'missing' }] } }));
    assert.match(traysOf(two), /TELEGRAM_BOT_TOKEN, TELEGRAM_PROXY are not set\.<div class="skills-tray-note">Save them in Settings › Accounts and keys\.<\/div>/);
    assert.equal(keysOf(two), 'TELEGRAM_BOT_TOKEN,TELEGRAM_PROXY');
    const mixed = renderInstalledSkillCard(skill({ enabled: true, secret_config: { fields: [
        { id: 'proxy', key: 'TELEGRAM_PROXY', state: 'unknown' }, { id: 'botToken', key: 'TELEGRAM_BOT_TOKEN', state: 'missing' }] } }));
    assert.equal(keysOf(mixed), 'TELEGRAM_BOT_TOKEN', 'a key that is not set leads; one that cannot be read waits');
    assert.doesNotMatch(traysOf(missing), /data-tone="(warn|danger)"/, 'a fact, not the owner’s amber move');
    assert.equal(chipOf(missing), null);
    // Saving it is the owner's move, so the card is under Needs you; the tray stays neutral and adds no chip.
    assert.equal(installedSkillModel(skill({ enabled: true, ...fields('missing') })).needs, true);
    assert.match(missing, /<article [^>]*data-needs-you[ >]/);
    const unknown = traysOf(renderInstalledSkillCard(skill({ enabled: true, ...fields('unknown') })));
    assert.match(unknown, /Saved settings can’t be read now, so whether TELEGRAM_BOT_TOKEN is set is unknown\./);
    assert.doesNotMatch(unknown, /skills-tray-note|Save it/, 'an unreadable value is not a reason to save it again');
    assert.match(unknown, /data-skill-action="open_secrets" data-keys="TELEGRAM_BOT_TOKEN"/);
    // Configured, an off skill, or a grant still missing: nothing here (the grant tray speaks for itself).
    assert.doesNotMatch(renderInstalledSkillCard(skill({ enabled: true, ...fields('configured') })), /open_secrets/);
    assert.doesNotMatch(renderInstalledSkillCard(skill({ ...fields('missing') })), /open_secrets/);
    assert.doesNotMatch(renderInstalledSkillCard(skill({ enabled: true, grants: { all_granted: false, missing_keys: ['TELEGRAM_BOT_TOKEN'] },
        ...fields('missing') })), /open_secrets/);
    // Needs you follows the tray's own condition: an unreadable, a configured or an off skill's secret asks nothing;
    // a grant still missing is already Needs access, once.
    for (const overrides of [{ enabled: true, ...fields('unknown') }, { enabled: true, ...fields('configured') }, fields('missing')]) {
        assert.equal(installedSkillModel(skill(overrides)).needs, false, JSON.stringify(overrides));
        assert.doesNotMatch(renderInstalledSkillCard(skill(overrides)), /data-needs-you/);
    }
    const ungranted = skill({ enabled: true, grants: { all_granted: false, missing_keys: ['TELEGRAM_BOT_TOKEN'] }, ...fields('missing') });
    assert.equal(installedSkillModel(ungranted).needs, true);
    assert.deepEqual(chipOf(renderInstalledSkillCard(ungranted)).slice(1), ['warn', 'Needs access']);
});

test('a grant left behind by a byte change is named as the earlier version’s grant, never as missing keys', () => {
    const earlier = { all_granted: false, missing_keys: ['GOOGLE_OAUTH_CLIENT_ID'],
        earlier_grant: { keys: ['GOOGLE_OAUTH_CLIENT_ID'], permissions: [] } };
    const named = traysOf(renderInstalledSkillCard(skill({ enabled: true, grants: earlier })));
    assert.match(named, /Wants to use GOOGLE_OAUTH_CLIENT_ID\./);
    assert.match(named, /class="skills-tray-note">You granted this to an earlier version of the skill/);
    // A new version asking for more than the earlier grant covered: the note does not claim all of it.
    const wider = traysOf(renderInstalledSkillCard(skill({ enabled: true, grants: { ...earlier, missing_keys: ['GOOGLE_OAUTH_CLIENT_ID', 'NEW_KEY'] } })));
    assert.match(wider, /Wants to use GOOGLE_OAUTH_CLIENT_ID, NEW_KEY\./);
    assert.match(wider, /You granted some of this to an earlier version/);
    assert.match(named, /data-skill-action="grant" data-keys="GOOGLE_OAUTH_CLIENT_ID"/, 'the same Grant access button restores it');
    // Never granted: the tray asks, and says nothing about an earlier version.
    const fresh = traysOf(renderInstalledSkillCard(skill({ enabled: true, grants: { all_granted: false, missing_keys: ['GOOGLE_OAUTH_CLIENT_ID'] } })));
    assert.doesNotMatch(fresh, /earlier version|skills-tray-note/);
});

test('Enable asks first only for the access the host says stops the skill', () => {
    // A pending key is not a blocker; an ungranted permission is.
    const pending = { all_granted: false, blocked: false, missing_keys: ['LATER_KEY'], pending_keys: ['LATER_KEY'] };
    assert.equal(grantBlocks({ grants: pending }), false);
    assert.deepEqual(blockingGrantItems(pending), []);
    const mixed = { ...pending, blocked: true, missing_keys: ['LATER_KEY', 'OPENAI_API_KEY'],
        missing_permissions: ['notify_owner'] };
    assert.equal(grantBlocks({ grants: mixed }), true);
    assert.deepEqual(blockingGrantItems(mixed), ['OPENAI_API_KEY', 'notify_owner'], 'only what blocks is asked on Enable');
    const mixedPendingNotify = { ...mixed, pending_permissions: ['notify_owner'] };
    assert.equal(grantBlocks({ grants: mixedPendingNotify }), true);
    assert.deepEqual(blockingGrantItems(mixedPendingNotify), ['OPENAI_API_KEY'], 'pending permission is omitted when Enable asks for blocking access');
    assert.match(traysOf(renderInstalledSkillCard(skill({ enabled: true, grants: mixedPendingNotify }))),
        /data-skill-action="grant" data-keys="LATER_KEY[^"]*OPENAI_API_KEY[^"]*notify_owner"/,
        'voluntary Grant access still offers pending permission alongside missing keys');
    const mixedPendingWithRequiredPerm = { all_granted: false, blocked: true, missing_keys: [],
        missing_permissions: ['write_calendar', 'notify_owner'], pending_permissions: ['notify_owner'] };
    assert.equal(grantBlocks({ grants: mixedPendingWithRequiredPerm }), true);
    assert.deepEqual(blockingGrantItems(mixedPendingWithRequiredPerm), ['write_calendar']);
    const pendingNotifyOnly = { all_granted: false, blocked: false, missing_keys: [],
        missing_permissions: ['notify_owner'], pending_permissions: ['notify_owner'] };
    assert.equal(grantBlocks({ grants: pendingNotifyOnly }), false);
    assert.deepEqual(blockingGrantItems(pendingNotifyOnly), []);
    assert.match(traysOf(renderInstalledSkillCard(skill({ enabled: true, grants: pendingNotifyOnly }))),
        /data-skill-action="grant" data-keys="notify_owner"/,
        'voluntary Grant access still offers a pending permission on its own');
    assert.equal(grantBlocks({ grants: { all_granted: false } }), true, 'an older host without `blocked` answers by all_granted');
    assert.deepEqual(blockingGrantItems({ all_granted: false, missing_keys: ['K'] }), ['K']);
    assert.deepEqual(blockingGrantItems({ all_granted: false, missing_keys: ['K'], missing_permissions: ['notify_owner'], pending_permissions: ['notify_owner'] }), ['K', 'notify_owner']);
    assert.equal(grantBlocks({ grants: { all_granted: true } }), false);
});

test('access the host says stops nothing stays a voluntary grant: Connect tools stays, no Needs access chip', () => {
    const server = { id: 'example', title: 'Example', conflict: false, configured: false, tool_count: 0, listed: false, error: '' };
    const pending = skill({ type: 'script', enabled: true, mcp_servers: [server], grants: {
        all_granted: false, blocked: false, usable: true, missing_keys: ['LATER_KEY'], pending_keys: ['LATER_KEY'] } });
    const html = renderInstalledSkillCard(pending);
    assert.match(traysOf(html), /data-skill-action="connect_tools"[^>]*>Connect tools</);
    assert.match(traysOf(html), /data-skill-action="grant" data-keys="LATER_KEY"/, 'the key is still offered for a grant');
    assert.match(traysOf(html), /LATER_KEY is saved in Settings but not granted to this skill\./);
    assert.notDeepEqual((chipOf(html) || []).slice(2), ['Needs access']);
    assert.equal(installedSkillModel(pending).needs, false);
    // A setting whose name does not say that keys sit inside it says so where the grant is asked.
    const servers = traysOf(renderInstalledSkillCard(skill({ ...pending, grants: { ...pending.grants, missing_keys: ['MCP_SERVERS'], pending_keys: ['MCP_SERVERS'] } })));
    assert.match(servers, /Wants to use your MCP servers and any tokens or sign-in headers saved with them \(MCP_SERVERS\)\./);
    assert.match(servers, /data-skill-action="grant" data-keys="MCP_SERVERS"/);
    const blocked = renderInstalledSkillCard(skill({ ...pending, grants: { ...pending.grants, blocked: true, pending_keys: [] } }));
    assert.doesNotMatch(blocked, /connect_tools|saved in Settings/);
    assert.deepEqual(chipOf(blocked).slice(1), ['warn', 'Needs access']);
});

test('declared MCP servers: Connect tools once the skill is ready, then the configured and listed facts', () => {
    const server = { id: 'chrome_browser', title: 'Chrome (shared tab)', conflict: false, configured: false, tool_count: 0, listed: false, error: '' };
    const ready = skill({ type: 'script', enabled: true, mcp_servers: [server] });
    assert.match(traysOf(renderInstalledSkillCard(ready)), /data-skill-action="connect_tools"[^>]*>Connect tools</);
    assert.match(renderInstalledSkillCard(ready), /Chrome \(shared tab\): not connected/);
    for (const blocked of [skill({ type: 'script', enabled: false, mcp_servers: [server] }),
        skill({ type: 'script', enabled: true, grants: { all_granted: false, missing_permissions: ['net'] }, mcp_servers: [server] })]) {
        assert.doesNotMatch(renderInstalledSkillCard(blocked), /connect_tools/);
    }
    const pending = renderInstalledSkillCard(skill({ ...ready, mcp_servers: [{ ...server, configured: true }] }));
    assert.match(pending, /Chrome \(shared tab\): configured · listing its tools\. The skill’s own instructions say what else its tools need\./);
    assert.doesNotMatch(pending, /…\./);
    const listed = renderInstalledSkillCard(skill({ type: 'script', enabled: true, mcp_servers: [{ ...server, configured: true, listed: true, tool_count: 25 }] }));
    assert.doesNotMatch(traysOf(listed), /connect_tools/);
    assert.match(listed, /Chrome \(shared tab\): configured · 25 tools listed\. The skill’s own instructions say what else its tools need\./);
    // The tray says the outcome in words; the host's refusal (code, ids, readiness tokens) is a Details fact, escaped.
    const refusal = 'MCP_SKILL_UNAVAILABLE: server \'chrome_browser\' runs from skill \'demo\', which cannot run it now (review_stale). <b>x</b>';
    const failedCard = renderInstalledSkillCard(skill({ type: 'script', enabled: true, mcp_servers: [{ ...server, configured: true, error: refusal }] }));
    const failed = traysOf(failedCard);
    assert.match(failed, /data-tone="danger"/);
    assert.match(failed, /Its tools are configured but can’t be used now\.<div class="skills-tray-note">Details say why\.<\/div>/);
    assert.doesNotMatch(failed, /MCP_SKILL_UNAVAILABLE|review_stale|chrome_browser/);
    assert.match(failedCard, /<span class="skills-detail-label">Why unavailable<\/span><span class="skills-detail-value"><span data-i18n-authored>MCP_SKILL_UNAVAILABLE: server &#39;chrome_browser&#39;[^<]*\(review_stale\)\. &lt;b&gt;x&lt;\/b&gt;<\/span>/);
    const pair = renderInstalledSkillCard(skill({ type: 'script', enabled: true, mcp_servers: [{ ...server, configured: true, listed: true, tool_count: 25, error: 'x' },
        { ...server, id: 'second', title: 'Second', configured: true, listed: true, tool_count: 2 }] }));
    assert.match(pair, /Chrome \(shared tab\): configured · unavailable now; Second: configured · 2 tools listed\./);
    assert.match(pair, /Why unavailable<\/span><span class="skills-detail-value"><span data-i18n-authored>Chrome \(shared tab\)<\/span>: <span data-i18n-authored>x<\/span><\/span>/);
    const longReason = 'diagnostic '.repeat(100) + 'last detail';
    assert.ok(renderInstalledSkillCard(skill({ type: 'script', enabled: true,
        mcp_servers: [{ ...server, configured: true, error: longReason }] })).includes(longReason));
    assert.doesNotMatch(renderInstalledSkillCard(ready), /Why unavailable/);
    const conflict = traysOf(renderInstalledSkillCard(skill({ type: 'script', enabled: true, mcp_servers: [{ ...server, conflict: true }] })));
    assert.match(conflict, /already has an MCP server named chrome_browser that isn’t this skill’s/);
    assert.doesNotMatch(conflict, /connect_tools/);
});


test('declared MCP catalog notes and off binding stay independent from failures', () => {
    const server = { id: 'chrome_browser', title: 'Chrome', bound: true, configured: true,
        listed: true, tool_count: 1, error: '', notes: 'Some tools omitted <detail>' };
    const render = (...servers) => renderInstalledSkillCard(skill({ type: 'script', enabled: true, mcp_servers: servers }));
    const partial = render(server);
    assert.match(partial, /configured · 1 tool listed/);
    assert.match(partial, /Catalog notes<\/span><span class="skills-detail-value">Some tools omitted &lt;detail&gt;/);
    assert.doesNotMatch(partial, /configured · unavailable|can’t be used|connect_tools/);
    const off = render({ ...server, configured: false });
    assert.match(off, /Chrome: off/);
    assert.match(off, /Its tools are off/);
    assert.match(off, /data-skill-action="connect_tools"/);
    assert.doesNotMatch(off, /not connected/);
    const failed = render({ ...server, error: 'Latest listing failed' });
    assert.match(failed, /configured · unavailable now/);
    assert.match(failed, /Latest listing failed/);
    assert.match(failed, /can’t be used/);
});

test('an active review follows the files, while newly queued work can lack a checkpoint hash', () => {
    const current = { lifecycle_status: 'running', content_hash: 'earlier', job_id: 'old' };
    const s = skill({ content_hash: 'now', review_status: 'pending', executable_review: false,
        review_gate: { executable_review: false }, lifecycle_kind: 'review', lifecycle_pending: true,
        lifecycle_job_id: 'old', skill_review: { current } });
    const model = installedSkillModel(s);
    assert.equal(model.reviewing, false);
    assert.match(traysOf(renderInstalledSkillCard(s)), /earlier files/i);
    assert.match(traysOf(renderInstalledSkillCard(s)), /Review these files after it ends/);
    assert.doesNotMatch(renderInstalledSkillCard(s), /data-skill-action="(?:review|rereview|continue_review)"/);
    assert.doesNotMatch(model.lockReason, /until the review finishes/);
    const accepted = skill({ ...s, review_status: 'clean', review_gate: { executable_review: true }, executable_review: true });
    assert.doesNotMatch(renderInstalledSkillCard(accepted), /class="skills-toggle"[^>]* disabled/);
    assert.doesNotMatch(reviewSentence(accepted), /new review/);
    const stopped = renderInstalledSkillCard({ ...accepted, lifecycle_stale: true });
    assert.doesNotMatch(stopped, /class="skills-toggle"[^>]* disabled|Review stopped responding|>Reviewing…</);
    s.lifecycle_job_id = 'new';
    assert.equal(installedSkillModel(s).reviewing, true);
    delete current.content_hash;
    s.lifecycle_job_id = 'old';
    assert.equal(installedSkillModel(s).reviewing, true);
});

test('an unavailable reviewer connection points to its settings only for the same files', () => {
    const s = skill({ content_hash: 'v2', review_status: 'pending', executable_review: false,
        review_gate: { executable_review: false }, skill_review: { current: {
            lifecycle_status: 'failed', content_hash: 'v2', dispatch_refusal_code: 'connection_unavailable',
        } } });
    const html = renderInstalledSkillCard(s);
    assert.deepEqual(chipOf(html).slice(1), ['warn', 'Reviewer connection unavailable']);
    assert.match(traysOf(html), />Open Accounts and keys</);
    assert.doesNotMatch(traysOf(html), /sign in/);
    s.skill_review.current.dispatch_refusal_settings = 'engines';
    const remote = traysOf(renderInstalledSkillCard(s));
    assert.match(remote, /data-skill-action="open_engines"[^>]*>Open Claudexor engines</);
    assert.doesNotMatch(remote, /Accounts and keys/);
    s.skill_review.current.content_hash = 'v1';
    assert.doesNotMatch(traysOf(renderInstalledSkillCard(s)), />Open Accounts and keys</);
});

test('a skill too large for a reviewer without tools says why it stays off and offers both ways out', () => {
    const s = skill({ content_hash: 'v2', review_status: 'pending', executable_review: false,
        review_gate: { executable_review: false }, skill_review: { current: {
            lifecycle_status: 'failed', content_hash: 'v2', dispatch_refusal_code: 'payload_too_large', dispatch_refusal_settings: 'agents',
        } } });
    const html = renderInstalledSkillCard(s);
    assert.deepEqual(chipOf(html).slice(1), ['warn', 'Too large for the reviewer']);
    assert.match(traysOf(html), /don’t fit in one request, and a reviewer set to “Packet” can’t open them itself/);
    assert.match(traysOf(html), /Use only reviewers that read the work themselves/, 'one more reader beside a Packet one is no quorum');
    for (const [action, label] of [['open_reviewers', 'Open Agents'], ['review', 'Try again'], ['attest_review', '.*Skip review']]) {
        assert.match(traysOf(html), new RegExp(`data-skill-action="${action}"[^>]*>${label}<`));
    }
    assert.match(html, /class="skills-toggle"[^>]* disabled/);
    s.skill_review.current.content_hash = 'v1';
    assert.doesNotMatch(traysOf(renderInstalledSkillCard(s)), /Packet|Open Agents/, 'other files may fit');
});

test('an owner action in flight keeps its moving chip over a reviewer refusal for the same files', () => {
    for (const [code, idle] of [['missing_credential', 'Reviewer needs access'], ['connection_unavailable', 'Reviewer connection unavailable'],
        ['payload_too_large', 'Too large for the reviewer']]) {
        const s = skill({ content_hash: 'v2', review_status: 'pending', executable_review: false,
            review_gate: { executable_review: false }, skill_review: { current: {
                lifecycle_status: 'failed', content_hash: 'v2', dispatch_refusal_code: code } } });
        assert.deepEqual(chipOf(renderInstalledSkillCard(s)).slice(1), ['warn', idle]);
        for (const [kind, label] of [['attest', 'Working…'], ['uninstall', 'Removing…'], ['delete', 'Deleting…']]) {
            const html = renderInstalledSkillCard({ ...s, lifecycle_pending: true, lifecycle_kind: kind });
            assert.deepEqual(chipOf(html).slice(1), ['neutral', label], `${kind} over ${code}`);
            assert.match(html, MOVING);
            assert.match(traysOf(html), /data-skill-action="review"[^>]*>Try again</);  // its next step once the action ends
        }
    }
});

test('a live worker with a missed heartbeat still polls and opens Details', () => {
    const current = { lifecycle_status: 'running', content_hash: 'v2', stale: true, stale_reason: 'heartbeat_stale',
        heartbeat_timeout_seconds: 900 };
    const s = skill({ content_hash: 'v2', review_status: 'pending', executable_review: false,
        review_gate: { executable_review: false }, skill_review: { current } });
    const html = renderInstalledSkillCard(s);
    assert.deepEqual(chipOf(html).slice(1), ['warn', 'Review stopped responding']);
    assert.match(traysOf(html), /data-skill-action="read_findings"[^>]*>Review details</);
    assert.match(traysOf(html), /progress resumes/);
    assert.match(traysOf(html), /process stops or after 15 minutes without progress/);
    assert.doesNotMatch(html, />Try again<|skills-menu-item skills-review"/);
    assert.equal(installedSkillModel(s).needs, false);
    assert.equal(installedSkillModel(s).reviewing, true);
    current.content_hash = 'v1';
    assert.equal(installedSkillModel(s).reviewingEarlier, true);
});

test('a card keeps every name, key, error and hash as written and asks for none of them; its own words are asked for', (t) => {
    const page = overlayPage(t);
    const source = { id: 'q', name: 'Settings', kind: 'git' };
    const install = { source, release: { version: '1.0.0', digest: 'quill0123456789abcdef0123' }, basis: 'trusted', installed_at: '2026-10-12T10:00:00Z',
        task_id: 'quill-task', reason: 'quill asked', check: { notes: 'quill notes' } };
    const draw = (overrides, options) => page.draw(renderInstalledSkillCard(skill({ name: 'quill_skill', title: 'Settings', description: 'Quill’s own words', ...overrides }),
        new Set(), new Set(), {}, options));
    const card = draw({ install, enabled: true, review_status: 'pending', review_gate: { executable_review: true, blocking_reason: 'trusted_source' },
        grants: { all_granted: true, requested_keys: ['QUILL_TOKEN'], granted_keys: ['QUILL_TOKEN'] },
        mcp_servers: [{ id: 'quill_srv', title: 'Quill server', configured: true, error: 'quill refused' }] });
    assert.equal(card.querySelector('.skills-card-name').textContent, 'Settings', 'a skill may be called Settings');
    assert.match(card.querySelector('.skills-card-who').textContent, /^Settings · v1\.0\.0 · installed /, 'and so may its source');
    assert.equal(card.querySelector('.skills-toggle').getAttribute('aria-label'), 'quill_skill');
    assert.equal(card.querySelector('[data-skill-menu-trigger]').getAttribute('title'), 'More actions for quill_skill');
    draw({ load_error: 'quill broke', enabled: true, left_running: { 812: 'Quill Browser', 813: '' } });
    draw({ review_status: 'blockers', review_gate: { executable_review: false }, review_findings: [{ verdict: 'FAIL', severity: 'critical', reason: 'quill is wrong.' }] });
    draw({ conflict: { code: 'skill_conflict', skills: ['quill_a'] } });
    const wants = draw({ enabled: true, grants: { all_granted: false, missing_keys: ['QUILL_TOKEN'], missing_permissions: ['inject_chat'] } });
    draw({ content_hash: 'quillhash1234', review_status: 'pending', review_gate: { executable_review: false },
        skill_review: { current: { lifecycle_status: 'failed', content_hash: 'quillhash1234', terminal_reason: 'quill timed out' } } });
    draw({ health_regressed: true, last_known_good: { version: '7.1', sha: 'quillabcdef0' }, lifecycle_status: 'failed', lifecycle_kind: 'enable', lifecycle_error: 'quill failed' });
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Installed without review on {when} because you trust {source}.', 'Asks for {asked} · granted {granted}. Access granted.', 'More actions for {name}',
        'installed {n} months ago', 'installed without review — you trusted', '{servers}. The skill’s own instructions say what else its tools need.',
        '{problems} First: “{finding}”', 'Uses the same tool names as {skills}. Turn one of them off to use the other.', 'Wants to use {keys}. Wants your permission to {permissions}.',
        'Left running: {programs}.', '{program} (process {pid})', 'a program',
        'write into your chat', 'The review didn’t finish: {reason}', 'Skill review round {round} — snapshot {snapshot} (attempt {attempt})', 'Reason: {reason}',
        'Regression: was live at {version} ({sha}); broken after a code update.', 'Read findings']) assert.ok(asked.includes(key), `${key} is asked for`);
    speak({ ...RUSSIAN, revision: 2, entries: { 'write into your chat': { text: 'писать в ваш чат' } } });
    assert.match(page.read(wants).textContent, /Wants your permission to писать в ваш чат\./, 'one permission alone follows its translation too');
});

test('what the app or a hub publishes of a skill translates, and so does the app’s own name for its source; a purpose written here stands', (t) => {
    const page = overlayPage(t, { entries: { 'Built in': { text: 'Встроенный' } } });
    const shown = (name) => page.draw(renderInstalledSkillCard(row(name)));
    shown('weather');
    assert.match(shown('telegram').querySelector('.skills-details').textContent, /Встроенный/);
    shown('zoom_meeting');
    const asked = page.asked();
    assert.ok(asked.includes(row('weather').description) && asked.includes(row('telegram').description));
    assert.equal(asked.includes(row('zoom_meeting').description), false, 'made on this computer');
    assert.ok(asked.includes('came with Ouroboros {n} months ago'));
});
