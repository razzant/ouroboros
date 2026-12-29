// The Skills page controller: lifecycle merge, what the page asks of its two columns (skill_columns.test.js) and of a
// removal that can be undone (skill_removal.test.js), «Update N», publish destinations and the repair prompt.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createMySkillsDestination } from '../modules/skill_dialogs.js';
import { grantItemLabel, opensDetail, plural, publicationDisclosure, versionText } from '../modules/skill_presentation.js';
import { browseCardState } from '../modules/skill_browse.js';
import { installedSkillModel, installedSkillRowKey, patchInstalledSkillEnrichment, renderInstalledSkillCard } from '../modules/skill_card_renderer.js';
import { getContributions } from '../modules/contributions.js';
import { pageModuleCases } from '../modules/host_modules.js';
import { skillPages } from '../modules/service_facts.js';
import { readSkills } from '../modules/settings_extension_forms.js';
import { ResizeObserverStub } from './helpers/resize_observer.js';
import { settle, Stub, world } from './helpers/settings_dom.js';
import { sharedClose, wayOut } from './helpers/way_out.js';
import { overlayPage } from './helpers/overlay_page.js';
import { mountSkillPages } from './helpers/skill_pages.js';
import { fmt, pendingMisses, tx } from '../modules/i18n.js';

import {
    buildHealPrompt, carryAnsweredFailures, destinationFromChoice, inFlightCount, lifecycleEventsFromQueue,
    listedReadyOn, mergeLifecycleEvents, publishDestinations, readAnsweredFailures, tickFailures,
    updateAllCandidates, skillsViewsTemplate, visibleJobIds, writeAnsweredFailures,
    SKILLS_ACTIONS,
} from '../modules/skills.js';

const LISTING = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/extensions_v4.json', import.meta.url), 'utf8'));
const SOURCES = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/skill_sources.json', import.meta.url), 'utf8')).sources;
const rows = () => structuredClone(LISTING.skills);
const byName = (name) => rows().find((skill) => skill.name === name);
const needsYou = (skills, facts = {}) => skills.filter((skill) => installedSkillModel(skill, facts).needs).map((skill) => skill.name);
/** Press a skill's row open, as its first press does; an open card keeps what its name does. */
async function openRow(press, card) {
    if (card.hasAttribute('data-folded')) await press(card.querySelector('.skills-card-name'));
    assert.equal(card.hasAttribute('data-folded'), false, 'the row is its open card now');
    return card;
}

test('each skill page is a page of Settings with its own address: its search and the choice of a column stay above its own scroller, the actions belong to the band', () => {
    const drawn = new Stub('div');
    drawn.innerHTML = skillsViewsTemplate();
    const pages = drawn.children.map((page) => [page.dataset.settingsPage, page.getAttribute('aria-label'), page.hidden, page.querySelectorAll('.scroll-fade-y').length]);
    assert.deepEqual(pages, [['extensions/skills', 'Skills', true, 1], ['extensions/browse', 'Browse', true, 1], ['extensions/sources', 'Sources', true, 1]]);
    for (const [at, pane, ...chromes] of [[0, 'skills-pane-installed', 'skills-installed-search', 'skills-sides'], [1, 'skills-pane-browse', 'skills-browse-chrome'], [2, 'skills-pane-sources']]) {
        const page = drawn.children[at], scroll = page.querySelector('.skills-scroll');
        assert.ok(scroll.contains(page.querySelector(`#${pane}`)), pane);
        for (const id of chromes) {
            const chrome = page.querySelector(`#${id}`);
            assert.ok(chrome, id);
            assert.equal(scroll.contains(chrome), false, `${id} stays above the scroller`);
        }
    }
    // Update and Refresh are the band's end (settings.js draws them there from SKILLS_ACTIONS);
    // the pages keep no action of their own, and no tab strip of the retired page survives.
    assert.match(SKILLS_ACTIONS, /id="skills-update-all"/);
    assert.match(SKILLS_ACTIONS, /id="skills-refresh"/);
    for (const selector of ['#skills-update-all', '#skills-refresh', '.skills-tabs']) {
        assert.equal(drawn.querySelector(selector), null, `${selector} is not part of the pages`);
    }
});

test('Skills starts with the page-module card, outside the columns its search hides; its row still counts skills', () => {
    const page = new Stub('div');
    page.innerHTML = skillsViewsTemplate();
    const card = page.querySelector('#skills-page-modules');
    assert.ok(card, 'the card has its place');
    assert.equal(page.querySelector('#skills-pane-installed').children[0], card, 'first on Skills');
    assert.equal(page.querySelector('#skills-list').contains(card), false, 'not a card the search reaches');
    assert.match(card.className, /\bui-card\b/);
    assert.equal(card.hasAttribute('hidden'), true, 'no case: no card');
    // Two modules of one skill: two cases on the card, one skill that needs you on the section's Skills row.
    const skill = { ...byName('weather'), enabled: true };
    const facts = { held: [], faults: ['stt', 'tts'].map((id) => ({ key: `${skill.name}:${id}`, revision: 'r1', skill: skill.name,
        reason: 'boom', current: true })) };
    assert.equal(pageModuleCases(facts).length, 2);
    assert.deepEqual(needsYou([skill], { pageModules: facts }), [skill.name]);
});

test('Browse\'s chip rail starts at the column edge, and on a phone runs to the page\'s edges as Logs\' rail does', () => {
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    assert.doesNotMatch(css, /\.skills-category-strip \{[^}]*margin(-left)?: [^;}]*calc\(-1 \* var\(--space-2\)\)/,
        'the chip rail does not start 8px left of the column');
    assert.match(css, /html\[data-layout="stack"\] \.skills-category-strip \{[^}]*margin-inline: calc\(-1 \* var\(--page-header-padding-x\)\);\s*padding-inline: var\(--page-header-padding-x\);\s*scroll-padding-inline: var\(--page-header-padding-x\);/);
});

test('Update counts trusted candidates briefly in the band, one alone too, and keeps the full scope in its accessible name; Refresh is Browse\'s and Sources\'', () => {
    const source = readFileSync(new URL('../modules/skills.js', import.meta.url), 'utf8');
    const button = { setAttribute(key, value) { this[key] = value; } }, refreshBtn = {};
    const context = vm.createContext({ snapshot: { rawSkills: true }, projected: () => [], plural,
        updateAllCandidates: () => Array.from({ length: context.count }), cache: {}, activeTab: 'installed',
        updateAllBtn: button, refreshBtn, paintExtensions() {} });
    vm.runInContext(source.match(/    function paintChrome\(\) \{[\s\S]+?\n    \}/)[0], context);
    for (const [count, name] of [[4, 'Update 4 trusted skills'], [1, 'Update 1 trusted skill'], [0, null]]) {
        context.count = count; context.paintChrome();
        assert.equal(button.textContent, `Update ${count}`);
        if (name) assert.equal(button['aria-label'], name);
        assert.deepEqual([button.hidden, refreshBtn.hidden], [count === 0, true], 'Skills itself is read as it is shown and after every change');
    }
    for (context.activeTab of ['browse', 'sources']) {
        context.count = 4; context.paintChrome();
        assert.deepEqual([button.hidden, refreshBtn.hidden], [true, false], context.activeTab);
    }
});

test('a skill opens Widgets as a jump; what it needs in Settings and Browse open over its card, with Back to the control that was pressed', async () => {
    const source = readFileSync(new URL('../modules/skills.js', import.meta.url), 'utf8');
    const shown = [], gone = [];
    const opener = {};
    const context = vm.createContext({ ctx: { showPage: (...args) => shown.push(args) }, activeTab: 'installed', visible: true,
        go: (path, { row = '', opener, view = '' }) => { gone.push([path, row, view, opener]); },
        browse: { searchFor: (name) => gone.push(['search', name]) } });
    vm.runInContext(source.match(/    async function runInstalledAction\([\s\S]+?\n    \}/)[0], context);
    await context.runInstalledAction('example', 'open_widgets');
    assert.deepEqual(shown, [['widgets']], 'the action does not press a primary map row');
    await context.runInstalledAction('example', 'open_widgets', { opener });
    assert.equal(shown[1][0], 'widgets');
    assert.equal(shown[1][1].opener, opener, 'the sheet hands the same jump its underlying Browse control');
    await context.runInstalledAction('example', 'find_in_browse', { node: opener });
    assert.deepEqual(gone.splice(0), [['extensions/browse', '', '', opener], ['search', 'example']]);
    // A menu's item is gone by then: its menu's button takes the focus back.
    const trigger = {}, item = { closest: () => ({ querySelector: () => trigger }) }, button = { closest: () => null };
    await context.runInstalledAction('example', 'open_secrets', { node: button, keys: 'DEMO_KEY, OTHER' });
    await context.runInstalledAction('example', 'open_reviewers', { node: item });
    await context.runInstalledAction('example', 'open_engines', { node: item });
    assert.deepEqual(gone, [['accounts', 'DEMO_KEY', '', button], ['agents', '', 'reviewers', trigger], ['engines', '', '', trigger]]);
});

test('the page polls while a review of a skill runs, by the review\'s own facts, never by its chip\'s words', () => {
    const source = readFileSync(new URL('../modules/skills.js', import.meta.url), 'utf8');
    const polled = (row) => {
        const timers = [];
        const context = vm.createContext({
            pollTimer: 0, clearTimeout() {}, setTimeout: (fn, ms) => { timers.push(ms); return 1; }, destroyed: false, visible: true,
            document: { hidden: false }, listingReadState: 'ok', snapshot: { rawSkills: [row], queue: null }, pendingListingHint: false,
            inFlightCount: () => 0, lifecycleEventsFromQueue: () => [], projected: () => [row], reviewingSkills: new Set(),
            installedSkillModel, pageModuleFacts: () => ({}), awaitsNewerListing: () => false, WORK_POLL_MS: 3000, REVIEW_POLL_MS: 15000,
        });
        vm.runInContext(source.match(/    function schedulePoll\(\) \{[\s\S]+?\n    \}/)[0], context);
        context.schedulePoll();
        return timers.length > 0;
    };
    const running = byName('whoop-health');  // its review job runs
    assert.equal(installedSkillModel(running).reviewing, true);
    assert.equal(polled(running), true);
    const update = { ...byName('weather'), install: { ...(byName('weather').install || {}), pending_update: { version: '2.0.0' } } };
    assert.match(renderInstalledSkillCard(update), />Reviewing…</);
    assert.deepEqual([installedSkillModel(update).reviewing, polled(update)], [true, true], 'an update waits for its review');
    const idle = byName('weather');
    assert.deepEqual([installedSkillModel(idle).reviewing, polled(idle)], [false, false]);
    // A chip that only says the word (here a job's own message) is no review: the words decide nothing.
    const wordy = { ...idle, lifecycle_pending: true, lifecycle_kind: 'enable', lifecycle_message: 'Reviewing the files before turning on…' };
    assert.match(renderInstalledSkillCard(wordy), />Reviewing the files before turning on…</);
    assert.deepEqual([installedSkillModel(wordy).reviewing, polled(wordy)], [false, false]);
    // A queue-only card (two folders share the name, so no listed row owns the job) answers the same fact.
    const virtual = (kind) => mergeLifecycleEvents([{ name: 'notes' }, { name: 'notes' }], [{ target: 'notes', status: 'running', kind }])
        .find((row) => row.lifecycle_virtual);
    assert.match(renderInstalledSkillCard(virtual('review')), />Reviewing…</);
    assert.deepEqual([installedSkillModel(virtual('review')).reviewing, installedSkillModel(virtual('install')).reviewing], [true, false]);
});

test('the active lifecycle job joins the event stream once', () => {
    const active = { id: 'j2', target: 'b', status: 'running', kind: 'install' };
    assert.deepEqual(lifecycleEventsFromQueue({ events: [{ id: 'j1', target: 'a', status: 'failed' }, active], active }),
        [{ id: 'j1', target: 'a', status: 'failed' }, active]);
    assert.deepEqual(lifecycleEventsFromQueue(null), []);
});

test('an in-flight job annotates the existing card; an unknown target becomes a virtual row; the newest event wins', () => {
    const merged = mergeLifecycleEvents([{ name: 'a', enabled: true }], [
        { target: 'a', status: 'running', kind: 'disable' },
        { target: 'n', status: 'queued', kind: 'install', message: 'Installing n' },
    ]);
    assert.equal(merged.length, 2);
    const a = merged.find((skill) => skill.name === 'a');
    assert.equal(a.lifecycle_pending, true);
    assert.equal(a.lifecycle_kind, 'disable');
    const n = merged.find((skill) => skill.name === 'n');
    assert.equal(n.lifecycle_virtual, true);
    assert.equal(n.description, 'Installing n');
    const settled = mergeLifecycleEvents([{ name: 'a' }], [
        { target: 'a', status: 'running', kind: 'enable' },
        { target: 'a', status: 'succeeded', kind: 'enable' },
    ]);
    assert.equal(settled[0].lifecycle_pending, undefined, 'a newer terminal event clears the older pending one');
    assert.equal(inFlightCount([{ target: 'a', status: 'running' }, { target: 'a', status: 'succeeded' }, { target: 'b', status: 'queued' }]), 1);
});

// An installed extension the host lists On, loaded and `ready`: the one row that can outlive an earlier failed Enable.
const READY_EXTENSION = { name: 'mail', type: 'extension', enabled: true, live_loaded: true, live_reason: 'ready', review_status: 'clean', grants: { all_granted: true } };

test('only an affirmatively ready On extension can outlive a failed Enable', () => {
    assert.equal(listedReadyOn(READY_EXTENSION), true);
    const proves = (changes) => listedReadyOn({ ...READY_EXTENSION, ...changes });
    for (const [why, changes] of Object.entries({
        'not an extension': { type: 'script' }, 'an instruction': { type: 'instruction' }, 'no type': { type: undefined },
        'Off': { enabled: false }, 'a load error': { load_error: 'Port busy' }, 'not loaded': { live_loaded: false }, 'load unknown': { live_loaded: undefined },
        'no live reason': { live_reason: undefined }, 'not_extension': { live_reason: 'not_extension' }, 'an unfamiliar reason': { live_reason: 'something_new' },
        'health unavailable': { live_reason: 'health_unavailable' }, 'restart pending': { live_reason: 'companion_refresh_pending' },
        'retained unresolved': { live_reason: 'retained_unresolved' }, 'a process still exiting': { retained_companions: { daemon: 'stop requested' } },
        'missing access': { grants: { all_granted: false, missing_keys: ['KEY'] } }, 'a colliding identity': { identity_collision: true },
        'tools still listing': { mcp_servers: [{ id: 'm', configured: true, listed: false }] },
        'tools failing': { mcp_servers: [{ id: 'm', configured: true, listed: true, error: 'refused' }] },
    })) assert.equal(proves(changes), false, why);
    assert.equal(listedReadyOn(undefined), false);
    assert.equal(listedReadyOn({ ...READY_EXTENSION, lifecycle_virtual: true }), false);
});

test('an answered failed Enable leaves a ready On card; every other failure and the history stay', () => {
    const failed = { id: 'j1', target: 'mail', status: 'failed', kind: 'enable', error: 'Port busy' };
    const answered = () => true;
    const row = (skills, events, options) => mergeLifecycleEvents(skills, events, options).filter((item) => item.name === 'mail');
    const [card] = row([READY_EXTENSION], [failed], { superseded: answered });
    assert.equal(card.lifecycle_status, undefined, 'the answered Enable stops annotating the card');
    assert.equal(card.lifecycle_error, undefined);
    assert.equal(installedSkillModel(card).needs, false);
    const [open] = row([READY_EXTENSION], [failed], { superseded: () => false });
    assert.deepEqual([open.lifecycle_status, open.lifecycle_error, open.lifecycle_job_id, installedSkillModel(open).needs], ['failed', 'Port busy', 'j1', true]);
    // No answer at all, and an unknown one, are no recovery.
    assert.equal(row([READY_EXTENSION], [failed])[0].lifecycle_status, 'failed', 'no proof offered');
    assert.equal(row([READY_EXTENSION], [failed], { superseded: () => undefined })[0].lifecycle_status, 'failed', 'an unknown answer');
    const running = { id: 'j2', target: 'mail', status: 'running', kind: 'enable' };
    assert.equal(row([READY_EXTENSION], [failed, running], { superseded: answered })[0].lifecycle_pending, true, 'the newest running event wins over an answered older failure');
    assert.equal(row([READY_EXTENSION], [running, failed], { superseded: answered })[0].lifecycle_status, undefined, 'a failure newer than the running job is the one answered');
    assert.equal(mergeLifecycleEvents([READY_EXTENSION], [{ ...failed, target: 'ghost' }], { superseded: answered })
        .find((item) => item.name === 'ghost')?.lifecycle_virtual, true, 'a failed install with no listed row stays a row');
});

test('a name the listing carries twice is never answered; its job stands beside the directories, on none of them', () => {
    const failed = { id: 'j1', target: 'mail', status: 'failed', kind: 'enable', error: 'Port busy' };
    const asked = [];
    const answer = (event, listed) => { asked.push(listed.collision_row_id || 'unmarked'); return true; };
    const twins = [{ ...READY_EXTENSION, identity_collision: true, collision_row_id: 'a' }, { ...READY_EXTENSION, identity_collision: true, collision_row_id: 'b' }];
    for (const pair of [twins, [...twins].reverse(), [{ ...READY_EXTENSION }, { ...READY_EXTENSION }]]) {
        const merged = mergeLifecycleEvents(pair, [failed], { superseded: answer });
        assert.deepEqual(merged.filter((item) => !item.lifecycle_virtual).map((item) => [item.collision_row_id, item.lifecycle_status, item.lifecycle_error, item.lifecycle_job_id]),
            pair.map((item) => [item.collision_row_id, undefined, undefined, undefined]), 'both directories keep their identity, and neither carries the job');
        const attempts = merged.filter((item) => item.lifecycle_virtual);
        assert.deepEqual(attempts.map((item) => [item.name, item.lifecycle_status, item.lifecycle_error, item.lifecycle_pending, item.collision_row_id]),
            [['mail', 'failed', 'Port busy', false, undefined]], 'one name-level attempt carries the actual error');
        assert.match(attempts[0].description, /this is not one of them/, 'it says it is an attempt, not another directory');
    }
    assert.deepEqual(asked, [], 'the caller is not even asked for a duplicated name');
    // Its stable row identity is its own (no directory has it, and the one directory left of a name is keyed by the name), so
    // the card patches in place whichever order the listing gives.
    const [attempt, ...directories] = mergeLifecycleEvents(twins, [failed]);
    assert.deepEqual([installedSkillRowKey(attempt), ...directories.map(installedSkillRowKey)], ['attempt:mail', 'collision:a', 'collision:b']);
    const card = renderInstalledSkillCard(attempt);
    assert.match(card, /data-lifecycle-virtual/);
    assert.match(card, /data-skill-row="attempt:mail"/);
    assert.doesNotMatch(card, /skills-toggle|skills-card-menu|<details|collision:|Nothing was installed/,
        'no switch, menu or Details, no directory identity, and no claim that nothing was installed beside installed folders');
    assert.deepEqual([...card.matchAll(/data-skill-action="([^"]+)"/g)].map((match) => match[1]), ['find_in_browse'],
        'the attempt can only Find in Browse: no operation on a directory');
    // A job in flight is the same: it moves no directory's switch, and a settled one makes no row at all.
    for (const status of ['queued', 'running']) {
        const [pending, ...rest] = mergeLifecycleEvents(twins, [{ id: 'j9', target: 'mail', status, kind: 'enable' }]);
        assert.deepEqual([pending.lifecycle_virtual, pending.lifecycle_pending, ...rest.map((item) => item.lifecycle_pending)], [true, true, undefined, undefined], status);
    }
    assert.equal(mergeLifecycleEvents(twins, [{ id: 'j9', target: 'mail', status: 'succeeded', kind: 'enable' }]).length, 2);
    const [single] = mergeLifecycleEvents([READY_EXTENSION, { ...READY_EXTENSION, name: 'other' }], [failed], { superseded: answer });
    assert.equal(single.lifecycle_status, undefined, 'a name listed once beside another is answered');
    assert.deepEqual(asked, ['unmarked']);
});

test('an answered job is settled by its queue id before the join by name: a doubled name, in either order, carries none of it', () => {
    const failed = { id: 'j1', target: 'mail', status: 'failed', kind: 'enable', error: 'Port busy' };
    const twins = [{ ...READY_EXTENSION, identity_collision: true, collision_row_id: 'a' }, { ...READY_EXTENSION, identity_collision: true, collision_row_id: 'b' }];
    const offered = [];
    const options = { answered: (event) => event.id === 'j1', superseded: (event) => { offered.push(event.id); return true; } };
    const events = [failed];
    for (const order of [twins, [...twins].reverse()]) {
        const merged = mergeLifecycleEvents(order, events, options);
        assert.deepEqual(merged.map((item) => item.collision_row_id), order.map((item) => item.collision_row_id));
        assert.deepEqual(merged.map((item) => item.lifecycle_status), [undefined, undefined], 'neither row carries an answered job');
    }
    assert.deepEqual(offered, [], 'a doubled name is never offered a new answer');
    assert.deepEqual(events, [failed], 'the history entry is the queue\'s, untouched');
    // A newer job of the name nobody answered is shown, as one row of its own: neither directory takes it, in either order,
    // and the answered older job's words are nowhere.
    const other = { ...failed, id: 'j2', error: 'Port 9090 busy' };
    for (const order of [twins, [...twins].reverse()]) {
        const merged = mergeLifecycleEvents(order, [failed, other], options);
        assert.deepEqual(merged.filter((item) => item.lifecycle_virtual).map((item) => [item.name, item.lifecycle_error]), [['mail', 'Port 9090 busy']]);
        assert.deepEqual(merged.filter((item) => !item.lifecycle_virtual).map((item) => [item.collision_row_id, item.lifecycle_status, item.lifecycle_error]),
            order.map((item) => [item.collision_row_id, undefined, undefined]), 'both directories keep their identity and carry nothing');
        assert.ok(!JSON.stringify(merged).includes('Port busy'), 'the answered job is not exposed behind the newer one');
    }
    assert.deepEqual(offered, [], 'the newer job of a doubled name is no more offered a new answer');
    // The newest job of a name speaks: an answered one does not expose an older failure, nor hide a newer running job.
    // (Nothing here proves a new answer, so the older failure could only be hidden by the answered newest one.)
    const alone = { answered: options.answered };
    const older = { ...failed, id: 'j0', error: 'Older' };
    assert.equal(mergeLifecycleEvents([READY_EXTENSION], [older, failed], alone)[0].lifecycle_status, undefined);
    assert.equal(mergeLifecycleEvents([READY_EXTENSION], [older], alone)[0].lifecycle_status, 'failed', 'the older one is not itself answered');
    const running = { id: 'j3', target: 'mail', status: 'running', kind: 'enable' };
    assert.equal(mergeLifecycleEvents([READY_EXTENSION], [failed, running], alone)[0].lifecycle_pending, true);
    const asked = [];
    mergeLifecycleEvents([READY_EXTENSION], [failed, running], { answered: (event) => { asked.push(event.id); return true; } });
    assert.deepEqual(asked, [], 'only a failed job is ever asked about');
    // No answer given, or an unknown one: the failure stays.
    assert.equal(mergeLifecycleEvents([READY_EXTENSION], [failed], { answered: () => undefined })[0].lifecycle_status, 'failed');
});

// Two folders of one name, then fewer: the name listed once and Off, or by no folder at all.
const TWO_FOLDERS = [{ ...READY_EXTENSION, enabled: false, identity_collision: true, collision_row_id: 'a' },
    { ...READY_EXTENSION, enabled: false, identity_collision: true, collision_row_id: 'b' }];
const ONE_LEFT = { ...READY_EXTENSION, enabled: false };
// What the page keeps (skills.js): a failed job it reads while its name is listed more than once stays name-level.
const memoryOfSharedNames = (seen = new Set()) => ({ seen, nameLevel: (event, shared) => { if (shared) seen.add(event.id); return seen.has(event.id); } });
const failedEnable = (id, error) => ({ id, target: 'mail', status: 'failed', kind: 'enable', error });

test('a failed job read beside two folders stays an attempt of its own when fewer are listed, and the folder left carries none of it', () => {
    const job = failedEnable('j2', 'Port 9090 busy');
    const events = [job];
    const memory = memoryOfSharedNames();
    const shared = mergeLifecycleEvents(TWO_FOLDERS, events, memory);
    assert.deepEqual([...memory.seen], ['j2'], 'read while the name was listed twice');
    assert.match(shared[0].description, /this is not one of them/);
    const merged = mergeLifecycleEvents([ONE_LEFT], events, memory);
    assert.equal(merged.length, 2);
    const [attempt, folder] = merged;
    assert.deepEqual([attempt.name, attempt.lifecycle_virtual, attempt.lifecycle_name_level, attempt.lifecycle_status, attempt.lifecycle_error, attempt.lifecycle_pending],
        ['mail', true, true, 'failed', 'Port 9090 busy', false], 'the job stays the attempt it was, with its own error');
    assert.deepEqual([folder.name, folder.enabled, folder.lifecycle_virtual, folder.lifecycle_status, folder.lifecycle_error, folder.lifecycle_job_id, folder.lifecycle_pending],
        ['mail', false, undefined, undefined, undefined, undefined, undefined], 'the folder keeps its own state, Off, and nothing of the job');
    assert.deepEqual(merged.map(installedSkillRowKey), ['attempt:mail', 'mail'], 'two rows, two identities: neither is patched or looked up as the other');
    assert.doesNotMatch(attempt.description, /More than one installed folder uses it|not one of them/, 'it no longer says two folders exist');
    assert.match(attempt.description, /seen while more than one installed folder shared the name/);
    assert.match(attempt.description, /can.t say which folder it was for/);
    assert.deepEqual(events, [job], 'the queue\'s history is untouched');
    // The same words stay in any later read of one folder; two folders again says what is true then.
    assert.equal(mergeLifecycleEvents([ONE_LEFT], events, memory)[0].description, attempt.description);
    assert.match(mergeLifecycleEvents([...TWO_FOLDERS].reverse(), events, memory)[0].description, /this is not one of them/);
    // The row is a placeholder: no switch, menu or Details, nothing that operates on the folder of its name; its text is safe.
    const card = renderInstalledSkillCard(attempt);
    assert.match(card, /data-lifecycle-virtual/);
    assert.match(card, /data-skill-row="attempt:mail"/);
    assert.doesNotMatch(card, /skills-toggle|skills-card-menu|<details|collision:|Nothing was installed|More than one installed folder uses it/);
    assert.deepEqual([...card.matchAll(/data-skill-action="([^"]+)"/g)].map((match) => match[1]), ['find_in_browse']);
    assert.match(renderInstalledSkillCard({ ...attempt, name: 'a"b' }), /data-skill-row="attempt:a&quot;b"/);
    assert.match(renderInstalledSkillCard({ ...attempt, lifecycle_error: '<b>busy</b>' }), /&lt;b&gt;busy&lt;\/b&gt;/);
    // Its tray id is in the attempt namespace (as a collision row's is in its own, with a colon); a real skill named
    // `attempt-mail` keeps the plain id, so the two never meet.
    assert.match(card, /id="skill-trays-attempt:mail"/);
    assert.match(renderInstalledSkillCard({ ...byName('weather'), name: 'attempt-mail' }), /id="skill-trays-attempt-mail"/);
});

test('a job first seen in flight beside two folders is remembered too: it stays its own attempt while it runs and after it fails', () => {
    const memory = memoryOfSharedNames();
    const live = { id: 'j9', target: 'mail', status: 'running', kind: 'enable', message: 'Turning on mail' };
    const shared = mergeLifecycleEvents(TWO_FOLDERS, [live], memory);
    assert.deepEqual([...memory.seen], ['j9'], 'read while the name was listed twice, before any failure');
    assert.deepEqual([shared[0].lifecycle_virtual, shared[0].lifecycle_pending], [true, true]);
    assert.match(shared[0].description, /this is not one of them/);
    assert.deepEqual(shared.slice(1).map((item) => item.lifecycle_status), [undefined, undefined], 'neither folder carries it while both are listed');
    // One folder is left while the job still runs: the survivor's toggle, busy state and words stay its own.
    const [attempt, folder] = mergeLifecycleEvents([ONE_LEFT], [live], memory);
    assert.deepEqual([attempt.lifecycle_virtual, attempt.lifecycle_name_level, attempt.lifecycle_status, attempt.lifecycle_pending],
        [true, true, 'running', true]);
    assert.match(attempt.description, /seen while more than one installed folder shared the name/);
    assert.deepEqual([folder.lifecycle_status, folder.lifecycle_pending, folder.lifecycle_job_id, folder.lifecycle_message, folder.lifecycle_error],
        [undefined, undefined, undefined, undefined, undefined], 'the job in flight never moves onto the survivor');
    // It then fails: still its own attempt, with its own error; the survivor still carries none of it.
    const [failedAttempt, survivor] = mergeLifecycleEvents([ONE_LEFT], [{ ...live, status: 'failed', error: 'Port 9090 busy' }], memory);
    assert.deepEqual([failedAttempt.lifecycle_virtual, failedAttempt.lifecycle_name_level, failedAttempt.lifecycle_status, failedAttempt.lifecycle_error],
        [true, true, 'failed', 'Port 9090 busy']);
    assert.match(failedAttempt.description, /seen while more than one installed folder shared the name/);
    assert.deepEqual([survivor.lifecycle_status, survivor.lifecycle_error, survivor.lifecycle_job_id], [undefined, undefined, undefined]);
    // A new job first seen beside the one folder keeps the ordinary behavior: on that row, remembered as nothing.
    const fresh = memoryOfSharedNames();
    const [row] = mergeLifecycleEvents([ONE_LEFT], [{ ...live, id: 'j10' }], fresh);
    assert.deepEqual([row.lifecycle_virtual, row.lifecycle_job_id, row.lifecycle_pending, row.lifecycle_message],
        [undefined, 'j10', true, 'Turning on mail']);
    assert.deepEqual([...fresh.seen], []);
});

test('the active job shadows a queued same-name job in display, not in ambiguity memory', () => {
    const active = { id: 'active', target: 'mail', status: 'running', kind: 'enable' };
    const queued = { ...active, id: 'queued', status: 'queued' };
    const older = failedEnable('older', 'Older failure');
    const memory = memoryOfSharedNames();
    const read = (skills, events, active = null) => mergeLifecycleEvents(skills, lifecycleEventsFromQueue({ events, active }), memory);
    const [first, ...folders] = read(TWO_FOLDERS, [older, active, queued], active);
    assert.equal(first.lifecycle_status, 'running');
    assert.deepEqual(folders, TWO_FOLDERS);
    assert.deepEqual(memory.seen, new Set(['active', 'queued', 'older']));
    for (const job of [queued, { ...queued, status: 'running' }, failedEnable(queued.id, 'Queued job failed')]) {
        const [attempt, survivor] = read([ONE_LEFT], [{ ...active, status: 'succeeded' }, job], job.status === 'running' ? job : null);
        assert.deepEqual([attempt.lifecycle_name_level, attempt.lifecycle_status, survivor], [true, job.status, ONE_LEFT]);
    }
    const [fresh] = read([ONE_LEFT], [queued, { ...active, id: 'fresh' }]);
    assert.deepEqual([fresh.lifecycle_virtual, fresh.lifecycle_job_id, fresh.lifecycle_pending], [undefined, 'fresh', true]);
});

test('a job the page never read beside two folders can only be read as the one listed folder\'s: the first view is all there is', () => {
    // The queue names no directory and is read apart from the listing: with no memory (a new tab, or storage that refuses)
    // nothing says which folder the job was for, so a name listed once shows it on that row, as every failed job of such a name does.
    for (const options of [memoryOfSharedNames(), {}]) {
        const [row, ...rest] = mergeLifecycleEvents([ONE_LEFT], [failedEnable('j1', 'Port 8080 busy')], options);
        assert.deepEqual([rest.length, row.lifecycle_virtual, row.lifecycle_name_level, row.lifecycle_status, row.lifecycle_job_id, row.lifecycle_error],
            [0, undefined, undefined, 'failed', 'j1', 'Port 8080 busy']);
    }
    const memory = memoryOfSharedNames();
    mergeLifecycleEvents([ONE_LEFT], [failedEnable('j1', 'Port 8080 busy')], memory);
    assert.deepEqual([...memory.seen], [], 'a listing of one folder remembers nothing');
    // With no memory at all, two folders still show the job as an attempt for as long as they are listed.
    assert.equal(mergeLifecycleEvents(TWO_FOLDERS, [failedEnable('j1', 'Port 8080 busy')], {})[0].lifecycle_name_level, true);
});

test('a name no folder carries: a job remembered beside several keeps its reading, any other is the ordinary placeholder', () => {
    const none = (id) => mergeLifecycleEvents([], [failedEnable(id, 'Port 8080 busy')], memoryOfSharedNames(new Set(['j7'])));
    const [ordinary] = none('j1');
    assert.deepEqual([ordinary.lifecycle_virtual, ordinary.lifecycle_name_level, installedSkillRowKey(ordinary), ordinary.description], [true, undefined, 'mail', 'Port 8080 busy']);
    assert.match(renderInstalledSkillCard(ordinary), /Nothing was installed\./, 'a missing skill\'s failed job keeps its own words and note');
    const [named] = none('j7');
    assert.deepEqual([named.lifecycle_virtual, named.lifecycle_name_level, installedSkillRowKey(named)], [true, true, 'attempt:mail']);
    assert.equal(named.description, mergeLifecycleEvents([ONE_LEFT], [failedEnable('j7', 'x')], memoryOfSharedNames(new Set(['j7'])))[0].description,
        'the same words and identity as with one folder listed, so the card patches in place when the last one goes');
    assert.doesNotMatch(renderInstalledSkillCard(named), /Nothing was installed/);
});

test('after the folder is left alone, a newer job is an ordinary one and no older job comes back', () => {
    const memory = memoryOfSharedNames(new Set(['j2']));
    const older = failedEnable('j1', 'Port 8080 busy');
    const attemptJob = failedEnable('j2', 'Port 9090 busy');
    const newer = failedEnable('j3', 'Port 7070 busy');
    const events = [older, attemptJob, newer];
    const history = structuredClone(events);
    // A newer failed Enable is on the one folder as on any single folder; the attempt is no longer the newest job of the name.
    const merged = mergeLifecycleEvents([ONE_LEFT], events, memory);
    assert.equal(merged.length, 1);
    assert.deepEqual([merged[0].lifecycle_virtual, merged[0].lifecycle_status, merged[0].lifecycle_job_id, merged[0].lifecycle_error],
        [undefined, 'failed', 'j3', 'Port 7070 busy']);
    assert.ok(!JSON.stringify(merged).includes('9090') && !JSON.stringify(merged).includes('8080'));
    // The newest status speaks for the name: a job in flight annotates the folder; a settled one leaves nothing, and neither
    // brings the attempt back.
    const running = { id: 'j4', target: 'mail', status: 'running', kind: 'enable' };
    const [pending, ...rest] = mergeLifecycleEvents([ONE_LEFT], [attemptJob, running], memory);
    assert.deepEqual([rest.length, pending.lifecycle_virtual, pending.lifecycle_pending, pending.lifecycle_job_id], [0, undefined, true, 'j4']);
    for (const status of ['succeeded', 'cancelled']) {
        const [only, ...more] = mergeLifecycleEvents([ONE_LEFT], [attemptJob, { id: 'j5', target: 'mail', status, kind: 'enable' }], memory);
        assert.deepEqual([more.length, only.lifecycle_virtual, only.lifecycle_status, only.lifecycle_error], [0, undefined, undefined, undefined], status);
    }
    // Answered stays answered: the attempt is not shown again, nor an older failure exposed behind an answered newest job.
    const answeredAttempt = { answered: (event) => event.id === 'j2', nameLevel: memory.nameLevel };
    assert.deepEqual(mergeLifecycleEvents([ONE_LEFT], [attemptJob], answeredAttempt), [ONE_LEFT]);
    assert.deepEqual(mergeLifecycleEvents([ONE_LEFT], [older, attemptJob], answeredAttempt), [ONE_LEFT]);
    const answeredNewest = { answered: (event) => event.id === 'j3', nameLevel: memory.nameLevel };
    assert.deepEqual(mergeLifecycleEvents([ONE_LEFT], [attemptJob, newer], answeredNewest), [ONE_LEFT], 'an answered newest job takes the name from the attempt');
    assert.deepEqual(events, history, 'the history is the queue\'s, untouched');
});

test('no listed row answers an attempt read beside several folders; an ordinary failed Enable of one row is answered as before', () => {
    const attemptJob = failedEnable('j2', 'Port 9090 busy');
    const ordinary = failedEnable('j3', 'Port 7070 busy');
    const asked = [];
    // The caller proves every row it is asked about ready and On.
    const options = { ...memoryOfSharedNames(new Set(['j2'])), superseded: (event, row) => { asked.push([event.id, row.name]); return true; } };
    // The one folder left is proven ready, and cannot say it was the one the job was for: nobody is even asked, and it stays.
    const [held, folder] = mergeLifecycleEvents([ONE_LEFT], [attemptJob], options);
    assert.deepEqual([asked, held.lifecycle_virtual, held.lifecycle_error, folder.lifecycle_status], [[], true, 'Port 9090 busy', undefined]);
    assert.equal(mergeLifecycleEvents([], [attemptJob], options)[0].lifecycle_name_level, true, 'nor does an empty listing answer it');
    assert.deepEqual(asked, []);
    // An ordinary failed Enable of the same single row is asked, and answered: the card stops carrying it.
    assert.deepEqual(mergeLifecycleEvents([ONE_LEFT], [ordinary], options), [ONE_LEFT]);
    assert.deepEqual(asked, [['j3', 'mail']]);
    // The attempt leaves with a newer job of its name, or with the queue's own eviction of it.
    assert.deepEqual(mergeLifecycleEvents([ONE_LEFT], [attemptJob, { id: 'j4', target: 'mail', status: 'succeeded', kind: 'enable' }], options), [ONE_LEFT]);
    assert.deepEqual(mergeLifecycleEvents([ONE_LEFT], [], options), [ONE_LEFT]);
    assert.deepEqual(asked, [['j3', 'mail']]);
});

test('the tab keeps name-level job ids apart from the answered ones, bounded and best effort the same way', async () => {
    const { readNameLevelFailures, writeNameLevelFailures } = await import('../modules/skills.js');
    const data = new Map();
    const store = { getItem: (key) => data.get(key) ?? null, setItem: (key, value) => data.set(key, String(value)), removeItem: (key) => data.delete(key) };
    writeAnsweredFailures(new Set(['a']), store);
    writeNameLevelFailures(new Set(['n1', 'n2']), store);
    assert.deepEqual([...readAnsweredFailures(store)], ['a'], 'the answered ones are not the name-level ones');
    assert.deepEqual([...readNameLevelFailures(store)], ['n1', 'n2']);
    assert.ok([...data.values()].every((value) => JSON.parse(value).every((id) => typeof id === 'string')), 'ids and nothing else');
    // Bounded as the answered ones are: what an accepted queue read no longer lists as failed goes, and no read takes none.
    assert.deepEqual([...carryAnsweredFailures(readNameLevelFailures(store), new Map([['n2', 3]]))], ['n2']);
    assert.deepEqual([...carryAnsweredFailures(readNameLevelFailures(store), undefined)], ['n1', 'n2']);
    writeNameLevelFailures(new Set(), store);
    assert.deepEqual([...readNameLevelFailures(store)], []);
    assert.deepEqual([...readAnsweredFailures(store)], ['a'], 'clearing one leaves the other');
    const refusing = { getItem() { throw new Error('denied'); }, setItem() { throw new Error('full'); }, removeItem() { throw new Error('denied'); } };
    for (const unusable of [refusing, null]) {
        assert.deepEqual([...readNameLevelFailures(unusable)], []);
        assert.doesNotThrow(() => writeNameLevelFailures(new Set(['j1']), unusable));
        assert.doesNotThrow(() => writeNameLevelFailures(new Set(), unusable));
    }
});

test('answered ids stay until an accepted queue read no longer lists their job as failed', () => {
    const answered = new Set(['a', 'b']);
    assert.deepEqual([...carryAnsweredFailures(answered, undefined)], ['a', 'b'], 'no accepted read yet: none is dropped');
    assert.deepEqual([...carryAnsweredFailures(answered, new Map([['b', 3], ['c', 4]]))], ['b'],
        'a job still listed as failed stays; one no longer listed goes; one never answered is not made');
    assert.deepEqual([...carryAnsweredFailures(answered, new Map())], [], 'an accepted queue with no failed job takes them all');
    assert.deepEqual([...answered], ['a', 'b'], 'the earlier snapshot keeps its own');
});

test('name-level ids are pruned by any visible queue record of their job, not only a failed one', () => {
    const events = [{ id: 'run', target: 'mail', status: 'running', kind: 'enable' },
        { id: 'wait', target: 'mail', status: 'queued', kind: 'enable' },
        { id: 'done', target: 'mail', status: 'succeeded', kind: 'enable' },
        { id: 'lost', target: 'mail', status: 'failed', kind: 'enable' },
        { id: '', target: 'mail', status: 'running', kind: 'enable' }, { target: 'mail', status: 'running' },
        { id: 7, target: 'mail', status: 'failed', kind: 'enable' }];
    const visible = visibleJobIds(events);
    assert.deepEqual([...visible].sort(), ['lost', 'run', 'wait'], 'every visibly listed job with a string id, of any visible status');
    assert.deepEqual([...carryAnsweredFailures(new Set(['run', 'done', 'lost', 'gone']), visible)].sort(), ['lost', 'run'],
        'a job still queued or running keeps its ambiguity id; a settled or unlisted one goes');
    assert.deepEqual([...carryAnsweredFailures(new Set(['run']), undefined)], ['run'], 'no accepted read yet: none is dropped');
    assert.deepEqual([...carryAnsweredFailures(new Set(['run']), visibleJobIds([]))], [], 'a queue with nothing visible takes them all');
});

test('this tab keeps only the answered job ids, and a store that refuses costs the page nothing', () => {
    const tab = () => {
        const data = new Map();
        return { data, getItem: (key) => data.get(key) ?? null, setItem: (key, value) => data.set(key, String(value)), removeItem: (key) => data.delete(key) };
    };
    const store = tab();
    writeAnsweredFailures(new Set(['skill-job-1', 'skill-job-2']), store);
    const [key] = store.data.keys();
    assert.equal(key, 'ouroboros.skills.answeredFailures');
    assert.deepEqual(JSON.parse(store.data.get(key)), ['skill-job-1', 'skill-job-2'], 'ids and nothing else');
    assert.deepEqual([...readAnsweredFailures(store)], ['skill-job-1', 'skill-job-2']);
    writeAnsweredFailures(new Set(), store);
    assert.equal(store.data.size, 0, 'no ids, no key');
    for (const garbage of ['', '{', 'null', '[]', '{"a":1}', '"j1"', '[7,null,"",{"a":1}]']) {
        store.data.set(key, garbage);
        assert.deepEqual([...readAnsweredFailures(store)], [], `kept as ${JSON.stringify(garbage)}`);
    }
    store.data.set(key, '["j1",7,"","j2",null]');
    assert.deepEqual([...readAnsweredFailures(store)], ['j1', 'j2'], 'what is no id is dropped');
    const refusing = { getItem() { throw new Error('denied'); }, setItem() { throw new Error('full'); }, removeItem() { throw new Error('denied'); } };
    for (const unusable of [refusing, null]) {
        assert.deepEqual([...readAnsweredFailures(unusable)], []);
        assert.doesNotThrow(() => writeAnsweredFailures(new Set(['j1']), unusable));
        assert.doesNotThrow(() => writeAnsweredFailures(new Set(), unusable));
    }
    // The tab's own store is sessionStorage, and one whose very access is refused is no store.
    const original = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    try {
        const session = tab();
        Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: session });
        writeAnsweredFailures(new Set(['j1']));
        assert.deepEqual([...readAnsweredFailures()], ['j1']);
        assert.equal(session.data.size, 1);
        Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, get() { throw new Error('SecurityError'); } });
        assert.deepEqual([...readAnsweredFailures()], []);
        assert.doesNotThrow(() => writeAnsweredFailures(new Set(['j1'])));
    } finally {
        if (original) Object.defineProperty(globalThis, 'sessionStorage', original);
        else delete globalThis.sessionStorage;
    }
});

test('failure marks follow the accepted queue read: carried over, stamped once, dropped with the job, never invented', () => {
    let tick = 10;
    const next = () => ++tick;
    const failedJob = (id, kind = 'enable') => ({ id, target: 'mail', kind, status: 'failed' });
    const first = tickFailures([failedJob('a'), failedJob('b'), { id: 'c', target: 'mail', kind: 'enable', status: 'running' },
        { target: 'mail', kind: 'enable', status: 'failed' }, { id: '', target: 'mail', kind: 'enable', status: 'failed' }, { id: 7, target: 'mail', kind: 'enable', status: 'failed' }], undefined, next);
    assert.deepEqual([...first], [['a', 11], ['b', 12]], 'only failed jobs with a string id; a running one and an id-less one take none');
    const earlier = new Map(first);
    const second = tickFailures([failedJob('b'), failedJob('d'), { id: 'a', target: 'mail', kind: 'enable', status: 'succeeded' }], earlier, next);
    assert.deepEqual([...second], [['b', 12], ['d', 13]], 'b keeps its mark, d is new, a is gone with its failure');
    assert.deepEqual([...earlier], [['a', 11], ['b', 12]], 'the marks of the visible snapshot are not touched');
    assert.deepEqual([...tickFailures([], earlier, next)], [], 'a queue that lists nothing keeps nothing');
    const events = Array.from({ length: 80 }, (_, index) => failedJob(`job-${index}`));
    const kept = tickFailures(events, tickFailures(events, undefined, next), next);
    assert.equal(kept.size, 80, 'bounded by the queue\'s own cap, however many reads have passed');
    assert.equal(tickFailures([failedJob('active')], undefined, next).size, 1);
});

test('Sources Publish one opens Skills on the retained cards, with what was made here found even while the refresh is pending and if it fails; Back is Sources, on the control pressed', async (t) => {
    const { env, state, layers, showPage } = world(t);
    const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
    const initial = reply({ skills: [
        { name: 'local-example', source: 'external' },
        { name: 'downloaded-example', source: 'external', install: { source: { id: 'catalog-example', name: 'Example catalog' } } },
    ] });
    let finish;
    env.routes.set('/api/extensions', () => new Promise((resolve) => { finish = resolve; }));
    env.routes.set('/api/state', reply({ github_token_configured: false }));
    env.routes.set('/api/sign-in/status', () => new Promise(() => {}));  // a card drawn again for them is not this fixture's
    env.routes.set('/api/skills/lifecycle-queue', reply({ events: [] }));
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        const { document } = env;
        document.getElementById('skills-installed-search').value = '';
        const list = document.getElementById('skills-list');
        await controls.open('installed');
        await settle(); // Let optional facts arrive before the first list; this fixture does not model template enrichment.
        finish(initial);
        await settle();
        const answer = () => controls.page.querySelectorAll('[data-side]').map((row) => row.querySelector('.connection-name').textContent).join(', ');
        const good = answer();
        assert.match(good, /^\d on, \d switched off$/, 'the sheet under the page counts them');
        const local = list.querySelector('[data-skill="local-example"]');
        const downloaded = list.querySelector('[data-skill="downloaded-example"]');
        assert.equal(local.hidden, false);
        assert.equal(downloaded.hidden, false);

        await controls.open('sources');
        await settle();
        finish = undefined;
        let finishState;
        env.routes.set('/api/state', () => new Promise(resolve => { finishState = resolve; }));
        const pane = document.getElementById('skills-pane-sources'), publish = pane.querySelector('[data-source-action="made_here"]');
        await pane.fire('click', { target: publish });
        assert.equal(typeof finish, 'function', 'the fresh listing has started but has not answered');
        assert.equal(state.settingsPath, 'extensions/skills');
        assert.equal(document.getElementById('skills-installed-search').value, 'Made here', 'the field says what is looked for, and clears it');
        assert.equal(list.querySelector('[data-skills-column="off"]').querySelector('.skills-column-count').textContent, '1', 'and the head its number');
        assert.equal(local.hidden, false);
        assert.equal(downloaded.hidden, true, 'the retained cards already match Made here');

        finish(reply({ error: 'fixture unavailable' }, 503));
        await settle();
        finishState(reply({ github_token_configured: false }));
        await settle();
        assert.match(document.getElementById('skills-status').textContent, /Showing the previous list/);
        const again = document.getElementById('skills-retry');
        assert.equal(again.hidden, false, 'a list that could not be read offers to read it again, beside the line that says so');
        assert.equal(answer(), good);
        assert.equal(controls.page.querySelector('[data-note-words]').textContent, 'The installed skills could not be read.');
        assert.equal(list.querySelector('[data-skill="local-example"]'), local);
        assert.equal(list.querySelector('[data-skill="downloaded-example"]'), downloaded);
        assert.equal(local.hidden, false);
        assert.equal(downloaded.hidden, true);
        again.focus();
        await again.fire('click');
        finishState(reply({ github_token_configured: false }));
        finish(reply({ skills: [] }));
        await settle();
        assert.equal(answer(), '0 on, 0 switched off');
        assert.deepEqual([again.hidden, document.activeElement?.dataset?.settingsPage], [true, 'extensions/skills'], 'the way to read again goes with what it was for, and the keyboard stays on the page');
        layers.back('escape');
        await settle();
        assert.deepEqual([state.settingsPath, document.activeElement === publish], ['extensions/sources', true]);
    } finally {
        controls.destroy();
    }
});

test('Find a skill finds a card by every name it is shown by: its own, its connector\'s, its source entry\'s, its widget\'s and its id', async (t) => {
    const { env, state, layers, showPage } = world(t);
    const reply = (body) => ({ ok: true, status: 200, json: async () => body });
    // The listing names a skill as its manifest does (title or place label); `catalog_title` is its own source's
    // entry title and `widget_title` the title its widget declares (skill_source_catalog.install_listing).
    env.routes.set('/api/extensions', reply({ skills: [
        { name: 'claudexor_quotas', catalog_title: 'Account limits', widget_title: 'Claudexor Quotas',
            description: 'Shows what is left of each subscription.', source: 'external' },
        { name: 'mail_bridge', description: 'Reads and sends mail.', source: 'external', catalog_title: 'Email inbox',
            contributes: [{ provides: 'place', label: 'Team inbox' }] },
        { name: 'relay_post', title: 'Messages for others', widget_title: 'Courier Desk', description: 'Hands notes on.', source: 'external' },
        { name: 'weather', description: 'Forecasts for your city.', source: 'external' },
    ] }));
    env.routes.set('/api/state', reply({ github_token_configured: false }));
    env.routes.set('/api/skills/lifecycle-queue', reply({ events: [] }));
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        const { document } = env;
        const search = document.getElementById('skills-installed-search');
        search.value = '';
        const list = document.getElementById('skills-list');
        await controls.open('installed');
        await settle();
        const names = ['claudexor_quotas', 'mail_bridge', 'relay_post', 'weather'];
        const card = (name) => list.querySelector(`[data-skill="${name}"]`);
        const shown = async (words) => {
            search.value = words;
            await search.fire('input');
            return names.filter((name) => !card(name).hidden);
        };
        // What each card prints: its own name first, its source entry's only when it has none, else its id.
        const printed = (name) => card(name).querySelector('.skills-card-name').textContent.replace('›', '').trim();
        assert.deepEqual(names.map(printed), ['Account limits', 'Team inbox', 'Messages for others', 'weather']);
        for (const words of ['Account limits', 'account LIMITS', 'Claudexor Quotas', 'claudexor_quotas', 'claudexor-quotas', 'subscription']) {
            assert.deepEqual(await shown(words), ['claudexor_quotas'], words);
        }
        for (const words of ['Team inbox', 'Email inbox', 'mail bridge']) assert.deepEqual(await shown(words), ['mail_bridge'], words);
        for (const words of ['Messages for others', 'Courier Desk', 'relay-post']) assert.deepEqual(await shown(words), ['relay_post'], words);
        assert.deepEqual(await shown('weather'), ['weather'], 'a neighbour finds only itself');
        assert.deepEqual(await shown('Desk Courier'), [], 'a name is matched as typed, in order');
        assert.deepEqual(await shown(''), names);
    } finally {
        controls.destroy();
    }
});

test('a press opens a skill\'s row, its switch moves it with the keyboard on it, Uninstall takes it away until Undo or the next act on skills, and one asked for by name stands open', async (t) => {
    const page = browsePage(t), { env, state, layers, showPage, document, reply, press } = page;
    enrichmentWorld(t, page);
    const skill = (name, enabled) => ({ name, source: 'ouroboroshub', type: 'instruction', enabled, review_status: 'clean', executable_review: true, removal: 'uninstall' });
    let listed = [skill('weather', false), skill('notes', true)];
    const sent = [];
    env.routes.set('/api/extensions', () => reply({ skills: listed }));
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    env.routes.set('/api/skills/weather/toggle', (_url, init) => {
        const { enabled } = JSON.parse(init.body);
        sent.push(`weather ${enabled ? 'on' : 'off'}`);
        listed = listed.map((each) => (each.name === 'weather' ? { ...each, enabled } : each));
        return reply({ ok: true });
    });
    env.routes.set('/api/skills/notes/uninstall', () => {
        sent.push('notes removed');
        listed = listed.filter((each) => each.name !== 'notes');
        return reply({ ok: true, name: 'notes' });
    });
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('installed');
        await settle();
        const list = document.getElementById('skills-list');
        const column = (side) => list.querySelector(`[data-skills-column="${side}"]`);
        const names = () => ['on', 'off'].map((side) => column(side).querySelectorAll('.skills-installed-card').map((card) => card.dataset.skill).join(' '));
        const heads = () => ['on', 'off'].map((side) => column(side).querySelector('.skills-column-count').textContent);
        const card = (name) => list.querySelectorAll('.skills-installed-card').find((each) => each.dataset.skill === name);
        const turn = async (name, on) => {
            const toggle = card(name).querySelector('.skills-toggle');
            toggle.focus();
            toggle.checked = on;
            for (let at = toggle; at; at = at.parentElement) await at.fire('change', { target: toggle });
            await settle();
            return toggle;
        };
        assert.deepEqual([names(), heads()], [['notes', 'weather'], ['1', '1']]);
        const weather = await openRow(press, card('weather'));
        const toggle = await turn('weather', true);
        assert.deepEqual([names(), heads(), sent], [['weather notes', ''], ['2', '0'], ['weather on']]);
        assert.deepEqual([card('weather') === weather, weather.hasAttribute('data-folded'), document.activeElement === toggle], [true, false, true]);
        await press(weather.querySelector('[data-skill-fold]'));
        assert.equal(weather.hasAttribute('data-folded'), true);

        const uninstall = async () => press((await openRow(press, card('notes'))).querySelector('.skills-uninstall'));
        const notice = () => document.body.querySelectorAll('.toast').find((toast) => !toast.classList.contains('is-hiding') && toast.querySelector('.toast-words').textContent === 'notes is removed');
        await uninstall();
        assert.deepEqual([names(), heads(), sent.length, Boolean(notice())], [['weather', ''], ['1', '0'], 1, true]);
        assert.equal(document.body.querySelector('.confirm-dialog'), null, 'nothing is asked');
        await notice().querySelector('.toast-action').fire('click', { stopPropagation() {} });
        await settle();
        assert.deepEqual([names(), sent.length], [['weather notes', ''], 1], 'nothing was sent, and it stands where it was');
        await uninstall();
        await turn('weather', false);
        assert.deepEqual([names(), heads(), sent.slice(1), notice()], [['', 'weather'], ['0', '1'], ['notes removed', 'weather off'], undefined]);

        env.window.dispatchEvent({ type: 'ouro:open-skills', detail: { skill: 'weather' } });
        await settle();
        assert.deepEqual([card('weather').hasAttribute('data-folded'), document.activeElement === card('weather').querySelector('.skills-card-name')], [false, true]);
    } finally {
        controls.destroy();
    }
});

test('a count of the sheet opens the very column it counts; what a page of a service asks of a skill is what its own card does, and a removal that waits is in no count', async (t) => {
    const page = browsePage(t), { env, state, layers, showPage, document, reply, press } = page;
    enrichmentWorld(t, page);
    const skill = (name, enabled, more = {}) => ({ name, source: 'ouroboroshub', type: 'instruction', enabled, review_status: 'clean', executable_review: true, removal: 'uninstall', ...more });
    let listed = [skill('weather', true), skill('notes', true), skill('mail', true, { install: { source: { id: 'hub', name: 'Hub', kind: 'hub' }, withdrawn: { reason: 'broken' } } }), skill('games', false, { content_hash: 'h', grants: { all_granted: false, missing_keys: ['KEY'], missing_permissions: ['net'] } })];
    const sent = [];
    env.routes.set('/api/extensions', () => reply({ skills: listed }));
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    env.routes.set('/api/skills/weather/toggle', (_url, init) => {
        const { enabled } = JSON.parse(init.body);
        sent.push(`weather ${enabled ? 'on' : 'off'}`);
        listed = listed.map((each) => (each.name === 'weather' ? { ...each, enabled } : each));
        return reply({ ok: true, enabled });
    });
    env.routes.set('/api/skills/mail/uninstall', () => { sent.push('mail removed');
        listed = listed.filter((each) => each.name !== 'mail'); return reply({ ok: true, name: 'mail' }); });
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('extensions');
        await settle();
        const list = document.getElementById('skills-list'), counts = () => controls.page.querySelectorAll('[data-side]');
        const sheet = () => counts().map((row) => [row.querySelector('.connection-name').textContent, row.querySelector('.connection-fact').textContent]);
        const heads = () => ['on', 'off'].map((side) => list.querySelector(`[data-skills-column="${side}"]`).querySelector('.skills-column-count').textContent);
        const notices = () => document.body.querySelectorAll('.toast').filter((toast) => !toast.classList.contains('is-hiding')).map((toast) => toast.querySelector('.toast-words').textContent);
        assert.deepEqual([sheet(), heads()], [[['3 on', '1 needs you'], ['1 switched off', '1 needs you']], ['3', '1']], 'each count says what of its own column needs the owner');
        for (const side of ['off', 'on']) {
            await press(counts().find((row) => row.dataset.side === side));
            assert.deepEqual([state.settingsPath, list.dataset.side], ['extensions/skills', side], 'one column at a time, that is the one shown');
            layers.back('escape');
            await settle();
        }

        await skillPages().act('mail', 'uninstall', {});
        await settle();
        assert.deepEqual([sheet(), heads(), notices(), sent, document.body.querySelector('.confirm-dialog')], [[['2 on', 'weather, notes'], ['1 switched off', '1 needs you']], ['2', '1'], ['mail is removed'], [], null]);
        await document.body.querySelectorAll('.toast').at(-1).querySelector('.toast-action').fire('click', { stopPropagation() {} });
        await settle();
        assert.deepEqual([sheet()[0], sent], [['3 on', '1 needs you'], []], 'Undo brings it back into both');

        await skillPages().act('mail', 'uninstall', {});
        const said = [], answered = await skillPages().turn('weather', false, { say: (...words) => said.push(words[0]) });
        await settle();
        assert.deepEqual([answered.enabled, said, sent], [false, ['weather is off'], ['mail removed', 'weather off']], 'what waited goes before the next act, whichever page asks it');
        assert.deepEqual([sheet(), heads()], [[['1 on', 'notes'], ['2 switched off', '1 needs you']], ['1', '2']]);

        const opener = counts()[0];
        await skillPages().showSkill('weather', opener);
        await settle();
        const card = list.querySelectorAll('.skills-installed-card').find((each) => each.dataset.skill === 'weather');
        assert.deepEqual([state.settingsPath, card.hasAttribute('data-folded'), document.activeElement === card.querySelector('.skills-card-name')], ['extensions/skills', false, true], 'the whole card, not its row');
        layers.back('escape');
        await settle();
        assert.deepEqual([state.settingsPath, document.activeElement === opener], ['extensions', true]);

        env.routes.set('/api/skills/notes/toggle', reply({ ok: true, pending: true, job_id: 'j1', message: 'Behind a review.' }));
        const queued = await skillPages().turn('notes', false, { say() {} });
        assert.deepEqual([queued.pending, queued.job_id], [true, 'j1'], 'a queued act answers its job, which the caller can follow');
        await assert.rejects(skillPages().turn('games', true, { say() {}, ask: async () => false }), { cancelled: true });
    } finally {
        controls.destroy();
    }
});

/** The skill pages with the list of Settings beside them, over a host of these skills: `sent` keeps every write in its order. */
async function joined(t, listed, more = {}) {
    let controls = null;
    t.after(() => controls.destroy());  // before the page's own end takes the window away
    const page = browsePage(t), { env, state, layers, showPage, document, reply } = page;
    enrichmentWorld(t, page);
    const host = { listed: listed.map((each) => ({ source: 'ouroboroshub', type: 'instruction', enabled: true, review_status: 'clean', executable_review: true, removal: 'uninstall', content_hash: `${each.name}@1`, ...each })),
        services: [], away: new Set(), sent: [], ...more };
    const answer = (url, read) => env.routes.set(url, () => (host.away.has(url) ? reply({ error: 'away' }, 503) : reply(read())));
    answer('/api/extensions', () => ({ skills: host.listed }));
    answer('/api/sign-in/status', () => ({ ok: true, services: host.services }));
    answer('/api/skill-sources', () => ({ sources: [] }));
    answer('/api/skill-catalog', () => ({ items: [], sources: [] }));
    for (const { name } of host.listed) {
        const act = (what, done) => env.routes.set(`/api/skills/${name}/${what}`, (_url, init) => {
            const body = JSON.parse(init.body);
            host.sent.push([what, name, ...(what === 'toggle' ? [body.enabled] : []), body.expected_content_hash || '']);
            return host.answer?.(what, name, body) ?? reply(done(body));
        });
        act('toggle', ({ enabled }) => { host.listed = host.listed.map((each) => (each.name === name ? { ...each, enabled } : each)); return { ok: true, enabled }; });
        act('uninstall', () => { host.listed = host.listed.filter((each) => each.name !== name); return { ok: true, name }; });
    }
    controls = mountSkillPages({ env, list: true, state, layers, showPage });
    document.getElementById('skills-installed-search').value = '';
    const text = (node) => (node ? node.textContent.replace(/\s+/g, ' ').trim() : '');
    return { ...page, host, controls, lent: skillPages, text, list: document.getElementById('skills-list'), search: document.getElementById('skills-installed-search'),
        left: () => text(controls.page.querySelector('[data-settings-open="extensions"]').querySelector('[data-settings-answer]')).split(' · ')[0],
        counts: () => controls.page.querySelectorAll('[data-side]').map((row) => [text(row.querySelector('.connection-name')), text(row.querySelector('.connection-fact'))]),
        services: () => controls.page.querySelectorAll('[data-group="work"] .connection-name').map(text),
        toasts: () => document.body.querySelectorAll('.toast').filter((toast) => !toast.classList.contains('is-hiding')) };
}
const account = (more = {}) => ({ skill: 'notes', service: 'hub', label: 'Hub', issuer: 'https://hub.example.test', optional: true, admission: '', scopes: [], clients: [],
    accounts: [{ key: 'me', label: 'me@example.test', state: 'signed_in', verified: true, ...more }] });

test('the list of Settings, the sheet and Skills have one list of what is installed: a skill that waits to be removed, or was removed before a read that failed, is on none of them', async (t) => {
    const w = await joined(t, [{ name: 'weather' }, { name: 'notes', title: 'Notes' }], { services: [account()] });
    await w.controls.open('extensions');
    await settle();
    const said = () => [w.left(), w.counts()[0], w.controls.page.querySelector('[data-connection-groups]').querySelectorAll('[data-extensions-open="extensions/skill/notes"]').length];
    assert.deepEqual(said(), ['2 skills', ['2 on', 'weather'], 1]);
    await w.lent().act('notes', 'uninstall', {});
    await settle();
    assert.deepEqual(said(), ['1 skill', ['1 on', 'weather'], 0]);
    await w.toasts()[0].querySelector('.toast-action').fire('click', { stopPropagation() {} });
    await settle();
    assert.deepEqual(said(), ['2 skills', ['2 on', 'weather'], 1], 'Undo brings it back everywhere');
    await w.lent().act('notes', 'uninstall', {});
    w.host.away.add('/api/extensions');
    await w.toasts()[0].querySelector('.toast-dismiss').fire('click', { stopPropagation() {} });
    await settle();
    assert.deepEqual([w.host.sent, said()], [[['uninstall', 'notes', 'notes@1']], ['1 skill', ['1 on', 'weather'], 0]], 'the request names what was shown, and the list last read does not bring it back');
    assert.equal(w.text(w.controls.page.querySelector('[data-note-words]')), 'The installed skills could not be read.');
});

test('the sign-ins have one reader: an account signed in again stops counting wherever it was read, and a read that failed is said with the way to try again', async (t) => {
    const w = await joined(t, [{ name: 'weather' }, { name: 'notes', title: 'Notes' }], { services: [account({ state: 'sign_in_required', reason: 'refresh_rejected' })] });
    await w.controls.open('extensions');
    await settle();
    assert.deepEqual(w.counts()[0], ['2 on', '1 needs you']);
    w.host.services = [account()];
    await w.lent().readSignIn();  // as the block of its accounts on a service's page reads them
    await settle();
    assert.deepEqual(w.counts()[0], ['2 on', 'weather']);
    w.host.away.add('/api/sign-in/status');
    w.host.services = [account({ state: 'sign_in_required', reason: 'refresh_rejected' })];
    await w.controls.open('extensions/skills');
    await settle();
    const again = w.document.getElementById('skills-retry');
    assert.deepEqual([w.document.getElementById('skills-status').textContent, again.hidden], ['Sign-ins could not be refreshed; earlier facts are kept.', false]);
    w.host.away.clear();
    await again.fire('click');
    await settle();
    assert.deepEqual([again.hidden, w.counts()[0]], [true, ['2 on', '1 needs you']]);
});

test('a switch turned on names the revision it was pressed on: a skill that is another by now is not started, and nothing is asked for it', async (t) => {
    const w = await joined(t, [{ name: 'weather', enabled: false }, { name: 'mail', enabled: false }, { name: 'games', enabled: false, grants: { all_granted: false, usable: false, blocking_items: ['net'], missing_permissions: ['net'], requested_permissions: ['net'] } }, { name: 'notes' }]);
    await w.controls.open('installed');
    await settle();
    const turned = async (name, on) => {
        const toggle = w.list.querySelectorAll('.skills-toggle').find((node) => node.dataset.skill === name);
        toggle.checked = on;
        for (let at = toggle; at; at = at.parentElement) await at.fire('change', { target: toggle });
        await settle();
    };
    const moved = 'The skill changed since it was shown here. Here it is as it stands now.';
    await turned('weather', true);
    assert.deepEqual(w.host.sent.splice(0), [['toggle', 'weather', true, 'weather@1']]);
    w.host.listed = w.host.listed.map((each) => ({ ...each, content_hash: `${each.name}@2` }));  // updated in another window, not read here
    await assert.rejects(w.lent().turn('games', true, { say() {}, ask: async () => assert.fail('asked') }), { moved: true, message: moved });
    await turned('notes', false);
    assert.deepEqual(w.host.sent.splice(0), [['toggle', 'notes', false, '']], 'an Off starts nothing: whatever copy runs is stopped');
    w.host.answer = () => w.reply({ ok: false, code: 'revision_changed', error: 'selected skill revision changed; inspect it before repeating the action' }, 409);
    await turned('mail', true);
    assert.equal(w.text(w.toasts().at(-1).querySelector('.toast-words')), `mail: ${moved}`, 'also where the host alone has seen the change');
    // An answer cut off on the way is no refusal and no success: whoever pressed is told that nothing is known.
    w.host.answer = () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('cut'); } });
    await assert.rejects(w.lent().turn('weather', false, { say() {} }), { lost: true, message: 'Not confirmed yet' });
});

test('every act that writes sends what waits to be removed first, one that asks for access or hides a control too; one that only leads somewhere does not', async (t) => {
    const w = await joined(t, [{ name: 'weather' }, { name: 'notes' }, { name: 'mail' }, { name: 'games', enabled: false, grants: { all_granted: false, usable: false, blocking_items: ['net'], missing_permissions: ['net'], requested_permissions: ['net'] } }]);
    await w.controls.open('installed');
    await settle();
    const contributions = getContributions(), kept = contributions.setHidden;
    contributions.setHidden = async () => { w.host.sent.push(['hidden']); };
    t.after(() => { contributions.setHidden = kept; });
    await w.lent().act('weather', 'uninstall', {});
    await w.lent().act('games', 'read_findings', {});
    assert.deepEqual(w.host.sent, []);
    await assert.rejects(w.lent().turn('games', true, { say() {}, ask: async () => { w.host.sent.push(['asked']); return false; } }), { cancelled: true });
    await w.lent().act('notes', 'uninstall', {});
    await w.lent().act('games', 'toggle_contribution', { contributionKey: 'games:tile' });
    assert.deepEqual(w.host.sent.map(([what, name]) => [what, name || '']), [['uninstall', 'weather'], ['asked', ''], ['uninstall', 'notes'], ['hidden', '']]);
});

test('a skill opened by its name leaves nothing in the search, and a count of the sheet opens its whole column whatever was looked for before', async (t) => {
    const w = await joined(t, [{ name: 'weather' }, { name: 'notes', enabled: false }]);
    await w.controls.open('extensions');
    await settle();
    await w.lent().showSkill('notes');
    await settle();
    const card = (name) => w.list.querySelectorAll('.skills-installed-card').find((each) => each.dataset.skill === name);
    assert.deepEqual([w.search.value, card('notes').hasAttribute('data-folded'), card('weather').hidden, w.list.dataset.side], ['', false, false, 'off']);
    w.search.value = 'weather';
    await w.search.fire('input');
    assert.deepEqual([card('notes').hidden, w.list.dataset.side], [true, 'on'], 'a search shows the column that holds a match');
    w.layers.back('escape');
    await settle();
    await w.press(w.controls.page.querySelectorAll('[data-side]').find((row) => row.dataset.side === 'off'));
    assert.deepEqual([w.state.settingsPath, w.search.value, w.list.dataset.side, card('notes').hidden], ['extensions/skills', '', 'off', false]);
});

test('an answer another page asked for is the same list: Settings\' list counts it, and Skills shows its cards before its own read answers', async (t) => {
    const w = await joined(t, [{ name: 'weather' }]);
    await w.controls.open('appearance');
    await settle();
    assert.equal(w.left(), '1 skill');
    w.host.listed = [...w.host.listed, { ...w.host.listed[0], name: 'notes' }];
    await readSkills();
    await settle();
    assert.equal(w.left(), '2 skills');
    w.env.routes.set('/api/extensions', () => new Promise(() => {}));
    await w.controls.open('installed');
    await settle();
    assert.deepEqual(w.list.querySelectorAll('.skills-installed-card').map((card) => card.dataset.skill).sort(), ['notes', 'weather']);
});

test('Sources arrival and Refresh use one authoritative list for both its row and page', async (t) => {
    const { env, state, layers, showPage } = world(t);
    const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
    const reads = [];
    env.routes.set('/api/extensions', reply({ skills: [] }));
    env.routes.set('/api/state', reply({ github_token_configured: false }));
    env.routes.set('/api/skills/lifecycle-queue', reply({ events: [] }));
    env.routes.set('/api/skill-sources', () => new Promise(resolve => reads.push(resolve)));
    const catalog = reply({ items: [], sources: [] });
    env.routes.set('/api/skill-catalog', catalog);
    let finishCatalog;
    env.routes.set('/api/skill-catalog?refresh=1', () => new Promise(resolve => { finishCatalog = resolve; }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        env.document.getElementById('skills-installed-search').value = '';
        const answer = () => controls.page.querySelector('[data-extensions-open="extensions/browse"]').querySelector('.connection-fact').textContent;
        const pane = env.document.getElementById('skills-pane-sources');
        const refresh = env.document.getElementById('skills-refresh');
        const status = () => pane.querySelector('.skills-sources-id')?.textContent || '';
        const settleRead = async (finish, result) => { finish(result); await settle(); };
        const fail = reply({ error: 'fixture unavailable' }, 503);
        await controls.open('sources');
        await settle();
        assert.equal(reads.length, 1, 'the arriving page and place share one request');
        assert.equal(answer(), '');
        assert.doesNotMatch(status(), /0 sources/);
        await settleRead(reads[0], fail);
        assert.equal(answer(), '', 'a list that was never read is not counted');
        assert.match(status(), /couldn’t be read:/);
        assert.equal(reads.length, 1, 'a first-start check does not retry a failed arrival');

        await showPage('chat');
        await controls.open('sources');
        await settle();
        assert.equal(reads.length, 2, 'the return starts one fresh read');
        const pending = refresh.fire('click');
        await settle();
        assert.equal(reads.length, 3, 'an explicit Refresh supersedes the arrival read');
        await settleRead(reads[2], reply({ sources: [{ id: 'one', kind: 'git', name: 'Fresh list' }] }));
        assert.equal(answer(), '1 source');
        assert.match(status(), /1 source connected/);
        assert.match(pane.querySelector('[data-source-row="one"]').textContent, /Fresh list/);
        await settleRead(reads[1], fail);
        assert.equal(answer(), '1 source');
        assert.match(status(), /1 source connected/, 'an obsolete failure cannot repaint the view, even with catalog health pending');
        finishCatalog(catalog);
        await pending;

        const failed = refresh.fire('click');
        await settle();
        assert.equal(reads.length, 4);
        await settleRead(reads[3], fail);
        assert.equal(answer(), '', 'a number that could not be read again is not said');
        assert.match(status(), /couldn’t be read:/);
        assert.match(pane.querySelector('[data-source-row="one"]').textContent, /Fresh list/);
        finishCatalog(catalog);
        await failed;
        assert.equal(reads.length, 4);
    } finally {
        controls.destroy();
    }
});

for (const [on, address, list] of [['a skill page', 'installed', false], ['the page with their rows', 'extensions', false], ['a skill page beside Settings\' list', 'installed', true]]) {
    test(`the tab shown again and the socket reopened are each read once: ${on}`, async (t) => {
        const { env, state, layers, showPage } = world(t);
        const reply = (body) => ({ ok: true, status: 200, json: async () => body });
        env.routes.set('/api/extensions', reply({ skills: [{ name: 'one' }, { name: 'two' }] }));
        env.routes.set('/api/state', reply({ github_token_configured: false }));
        env.routes.set('/api/skills/lifecycle-queue', reply({ events: [] }));
        env.routes.set('/api/skill-sources', reply({ sources: [] }));
        env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
        // As with the real socket, Settings and the views hear the same event object, in registration order.
        const heard = new Map();
        const ws = { ...env.ws, on(type, fn) {
            if (!heard.has(type)) heard.set(type, new Set());
            heard.get(type).add(fn);
            return () => heard.get(type).delete(fn);
        } };
        const emit = (type, event = {}) => [...(heard.get(type) || [])].forEach((fn) => fn(event));
        const controls = mountSkillPages({ env, state, layers, showPage, ws, list });
        try {
            const { document } = env;
            document.getElementById('skills-installed-search').value = '';
            await controls.open(address);
            const listings = () => env.calls.filter((url) => url === '/api/extensions').length;
            // Past the 300 ms a hint waits for its one read, and that read's answer.
            const quiet = async () => { await settle(); await new Promise((resolve) => setTimeout(resolve, 400)); await settle(); };
            await quiet();
            const arrived = listings();
            assert.equal(arrived, 1, 'one read as it opens');
            const row = controls.page.querySelector('[data-settings-open="extensions"]').querySelector('[data-settings-answer]').textContent;
            if (list) assert.equal(row, '2 skills · No MCP servers', 'the list hears the page\'s read');

            document.hidden = true;
            document.dispatchEvent({ type: 'visibilitychange' });
            await quiet();
            assert.equal(listings(), arrived, 'a hidden tab reads nothing');
            document.hidden = false;
            document.dispatchEvent({ type: 'visibilitychange' });
            await quiet();
            assert.equal(listings(), arrived + 1, 'the return starts one read, not one for the rows and another for the hint');

            emit('open', { previouslyConnected: true });
            await quiet();
            assert.equal(listings(), arrived + 2, 'the reopened socket starts one read');

            emit('extension_health_changed');
            emit('extension_lifecycle', { action: 'enable', skill: 'example' });
            await quiet();
            assert.equal(listings(), arrived + 3, 'hints of one burst share a read');

            emit('extension_lifecycle', { skill: 'ouroboros', action: 'place_changed', data: { place_id: 'p-velm' } });
            await quiet();
            assert.equal(listings(), arrived + 3, 'a place notice reads no listing');
        } finally {
            env.document.hidden = false;
            controls.destroy();
        }
    });
}

// Browse through the real page: the test answers the place's shared reads. Observers don't deliver layout events.
function browsePage(t) {
    const page = world(t);
    class MutationObserverStub { observe() {} disconnect() {} }
    const absent = Object.entries({ ResizeObserver: ResizeObserverStub, MutationObserver: MutationObserverStub, CSS: { escape: String } })
        .filter(([name]) => globalThis[name] === undefined);
    for (const [name, value] of absent) globalThis[name] = value;
    const inert = { removeProperty() {}, setProperty() {}, getPropertyValue: () => '' };
    const styled = 'style' in Stub.prototype;
    if (!styled) Object.defineProperty(Stub.prototype, 'style', { configurable: true, get: () => inert });
    t.after(() => {
        for (const [name] of absent) delete globalThis[name];
        if (!styled) delete Stub.prototype.style;
    });
    const { document } = page.env;
    const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
    page.env.routes.set('/api/state', reply({ github_token_configured: false }));
    page.env.routes.set('/api/skills/lifecycle-queue', reply({ events: [] }));
    const pane = () => document.getElementById('skills-pane-browse');
    const card = (id) => pane().querySelectorAll('.marketplace-card').find((node) => node.dataset.item === id);
    return { ...page, document, reply, card,
        says: (id) => card(id).querySelector('.skills-status-text').textContent,
        // A press as the page hears it: every listener from the pressed node up, the document's last.
        async press(node) {
            for (let at = node; at; at = at.parentElement) await at.fire('click', { target: node, preventDefault() {} });
            await settle();
        },
        // The browser tab put away (true) or shown again (false): the page under it stays where it was.
        tab(hidden) {
            document.hidden = hidden;
            document.dispatchEvent({ type: 'visibilitychange' });
        },
        // An entry as the host's catalog gives it: its source's id, name, address and trust ride on the entry itself.
        entry: (source, name, extra = {}) => ({ id: `${source.id}/${name}`, name, description: `About ${name}.`, version: '1.0.0',
            source_id: source.id, source_name: source.name, trust: source.trust, repo_url: source.url, ...extra }) };
}

test('Browse shown again draws its new catalog at once, whatever its sources take to answer', async (t) => {
    const { env, state, layers, showPage, document, reply, card, entry } = browsePage(t);
    const hub = { id: 'hub', name: 'Example hub', kind: 'hub', url: 'https://example.test/hub', trust: 'trusted' };
    const catalog = (description) => reply({ items: [entry(hub, 'weather', { description })], sources: [hub], categories: [] });
    env.routes.set('/api/skill-catalog', catalog('The first words.'));
    env.routes.set('/api/skill-sources', reply({ sources: [hub] }));
    env.routes.set('/api/extensions', reply({ skills: [] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('browse');
        await settle();
        assert.match(card('hub/weather').textContent, /The first words\./);
        await controls.open('installed');
        await settle();
        const asked = () => env.calls.filter((path) => path === '/api/skill-sources').length, before = asked();
        env.routes.set('/api/skill-sources', () => new Promise(() => {}));
        env.routes.set('/api/skill-catalog', catalog('The words of today.'));
        await controls.open('browse');
        await settle();
        assert.equal(asked(), before + 1, 'the sources are read again behind it');
        assert.match(card('hub/weather').textContent, /The words of today\./);
    } finally { controls.destroy(); }
});

test('Browse Update uses the card provenance and digest, including a cold listing without a detail link', async (t) => {
    const { env, state, layers, showPage, document, reply, card, press, entry } = browsePage(t);
    const hub = { id: 'hub', name: 'Example hub', kind: 'hub', url: 'https://example.test/hub', trust: 'trusted' };
    const name = 'weather';
    const digest = 'a'.repeat(64);
    const candidate = entry(hub, name, { source_key: 'git-a', digest, title: 'Local weather' });
    const listing = { name, version: '0.9.0', enabled: true, review_status: 'clean', source: 'ouroboroshub',
        source_key: 'git-a', catalog_id: null, content_hash: 'b'.repeat(64),
        install: { source: { id: 'hub', kind: 'hub' }, release: { version: '0.9.0' }, update_available: { digest, version: '1.0.0' } } };
    let row = listing;
    env.routes.set('/api/skill-catalog', reply({ items: [candidate], sources: [hub], categories: [] }));
    env.routes.set('/api/skill-sources', reply({ sources: [hub] }));
    env.routes.set('/api/extensions', () => reply({ skills: [row] }));
    env.routes.set('/api/skill-catalog/item/hub/weather', () => new Promise(() => {}));
    env.routes.set('/api/skills/weather/update', reply({ ok: true }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    const updates = () => env.calls.filter((path) => path === '/api/skills/weather/update').length;
    const action = (verb) => card(candidate.id).querySelector(`[data-browse-action="${verb}"]`);
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('browse');
        await settle();
        // A fresh GET /extensions inside the real action must not substitute a newer release than Browse advertised.
        const first = action('update');
        assert.ok(first, 'null detail link is independent of an exact source/name match');
        row = { ...listing, install: { ...listing.install, update_available: { digest: 'c'.repeat(64), version: '2.0.0' } } };
        await press(first);
        assert.equal(updates(), 0);
        row = { ...listing, catalog_id: candidate.id };
        await controls.open('browse');
        await settle();
        await press(action('update'));
        assert.equal(updates(), 1, 'an exact warm listing advertises and dispatches its actual digest');
        await press(action('open'));
        const sheet = document.body.querySelector('.skills-detail-sheet');
        const shown = sheet.querySelector('[data-sheet-action="update"]');
        assert.ok(shown);
        row = { ...row, source_key: 'git-b' };
        await press(shown);
        assert.equal(updates(), 1, 'a reused detail id cannot redirect an action');
    } finally { controls.destroy(); }
});

test('a ClawHub copy of unknown author is updated from the author whose card is pressed, once the person says so', async (t) => {
    const { env, state, layers, showPage, document, reply, card, press, entry } = browsePage(t);
    const registry = { id: 'clawhub', name: 'ClawHub', kind: 'registry', trust: 'review' };
    const byAuthor = (author) => entry(registry, 'weather', { id: `clawhub/${author}/weather`, registry_slug: `${author}/weather`,
        source_key: 'registry-a', owner: author, digest: '' });
    const copy = { name: 'weather', version: '0.9.0', enabled: true, review_status: 'clean', source: 'clawhub', source_key: 'registry-a',
        registry_slug: 'weather', content_hash: 'b'.repeat(64),
        install: { source: { id: 'clawhub', kind: 'registry' }, base_known: true, modified: false, release: { version: '0.9.0' } } };
    env.routes.set('/api/skill-catalog', reply({ items: [byAuthor('steipete'), byAuthor('thcjp')], sources: [registry], categories: [] }));
    env.routes.set('/api/skill-sources', reply({ sources: [registry] }));
    env.routes.set('/api/extensions', () => reply({ skills: [copy] }));
    const sent = [];
    env.routes.set('/api/skills/weather/update', (_path, options) => { sent.push(JSON.parse(options.body)); return reply({ ok: true }); });
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('browse');
        await settle();
        const choose = async (answer, asker = card('clawhub/thcjp/weather').querySelector('[data-browse-action="update"]')) => {
            void press(asker);
            await settle();
            assert.match(document.getElementById('confirm-dialog-body').textContent, /^The author of your copy of weather isn’t recorded/);
            assert.deepEqual(sent, [], 'the press alone changes nothing');
            await press(document.body.querySelector(`[data-confirm-${answer}]`));
            assert.equal(document.getElementById('confirm-dialog-body'), null);
        };
        await choose('cancel');
        // The same from its detail sheet, where people read whose skill it is.
        await press(card('clawhub/thcjp/weather').querySelector('.skills-card-name'));
        await choose('cancel', document.body.querySelector('.skills-detail-sheet').querySelector('[data-sheet-action="update"]'));
        assert.deepEqual(sent, []);
        await choose('ok');
        const taken = { mode: 'replace', digest: '', local_digest: 'b'.repeat(64), author: 'thcjp', version: '1.0.0' };
        assert.deepEqual(sent, [taken]);
        // From then on the author is on record: a newer version of an unchanged copy goes at the press, unasked.
        copy.registry_slug = 'thcjp/weather';
        await controls.open('browse');
        await settle();
        await press(card('clawhub/thcjp/weather').querySelector('[data-browse-action="update"]'));
        assert.deepEqual([sent, document.getElementById('confirm-dialog-body')], [[taken, taken], null]);
    } finally { controls.destroy(); }
});

test('an installed skill\'s sheet is named as its card, before and after Browse read the catalog; only the name is authored', async (t) => {
    const { env, state, layers, showPage, document, reply, press, entry } = browsePage(t);
    const hub = { id: 'hub', name: 'Example hub', kind: 'hub', part: 'official', url: 'https://example.test/hub', trust: 'trusted', confirmed: true };
    // The catalog's entry is titled otherwise than the card, which prints the skill's own manifest title.
    env.routes.set('/api/skill-catalog', reply({ categories: [], sources: [{ ...hub, state: 'ready' }], items: [
        entry(hub, 'provider_keys', { title: 'Provider balances', official: true })] }));
    env.routes.set('/api/skill-sources', reply({ sources: [hub] }));
    env.routes.set('/api/extensions', reply({ skills: [{ name: 'provider_keys', title: 'Provider keys', catalog_title: 'Provider balances',
        description: 'Balances of provider keys.', version: '1.0.0', source: 'ouroboroshub', enabled: true,
        install: { source: { id: 'hub', name: 'Example hub', kind: 'hub' }, official: true, release: { version: '1.0.0' } } }] }));
    env.routes.set('/api/skill-catalog/item/hub/provider_keys', () => new Promise(() => {}));
    const controls = mountSkillPages({ env, state, layers, showPage });
    const sheetTitle = async () => {
        const card = await openRow(press, document.getElementById('skills-list').querySelector('[data-skill="provider_keys"]'));
        await press(card.querySelector('.skills-card-name'));
        const sheet = document.body.querySelectorAll('.skills-detail-sheet').at(-1);
        const title = sheet.querySelector('.document-reader-title');
        const name = title.querySelector('[data-i18n-authored]');
        const mark = title.querySelector('[data-mark="official"]');
        const words = [name?.textContent, mark ? Boolean(mark.closest('[data-i18n-authored]')) : 'no mark'];
        await press(sheet.querySelector('[data-sheet-close]'));
        return words;
    };
    try {
        document.getElementById('skills-installed-search').value = '';
        const list = document.getElementById('skills-list');
        await controls.open('installed');
        await settle();
        assert.deepEqual(await sheetTitle(), ['Provider keys', false], 'named as the card; the Official mark stays chrome');
        // Browse reads the catalog; the same card opens its sheet again (this DOM double repaints no second listing).
        await controls.open('browse');
        await settle();
        assert.ok(env.calls.includes('/api/skill-catalog'), 'Browse read the catalog the sheet could borrow from');
        assert.deepEqual(await sheetTitle(), ['Provider keys', false], 'the catalog Browse read lends the card no other name');
    } finally {
        controls.destroy();
    }
});

test('Installed keeps its own version, Official state and access when the catalog offers another release', async (t) => {
    const { env, state, layers, showPage, document, reply, press, entry } = browsePage(t);
    const hub = { id: 'hub', name: 'Example hub', kind: 'hub', trust: 'review' };
    const installed = { name: 'weather', title: 'My Weather', description: 'Installed description.', version: '1.0.0',
        source: 'ouroboroshub', source_key: 'git-a', content_hash: 'a'.repeat(64), catalog_id: 'hub/weather',
        manifest_file: 'SKILL.md', grants: { requested_keys: ['OWN_KEY'] },
        install: { source: hub, official: false, release: { version: '1.0.0', digest: 'a'.repeat(64) } } };
    const other = entry(hub, 'weather', { title: 'Weather from the catalog', version: '2.0.0', digest: 'b'.repeat(64),
        source_key: installed.source_key, official: true, author_repo: 'https://github.com/example/different' });
    let detail = { item: other, about: 'Other release description.', uses: [{ kind: 'key', id: 'OTHER_KEY' }],
        versions: [{ version: other.version, current: true }] };
    env.routes.set('/api/extensions', reply({ skills: [installed] }));
    env.routes.set('/api/skill-sources', reply({ sources: [hub] }));
    env.routes.set('/api/skill-catalog', reply({ categories: [], sources: [hub], items: [other] }));
    env.routes.set('/api/skill-catalog/item/hub/weather', () => reply(detail));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        const list = document.getElementById('skills-list');
        await controls.open('installed');
        await controls.open('browse');
        await settle();
        const open = async () => {
            await press((await openRow(press, list.querySelector('[data-skill="weather"]'))).querySelector('.skills-card-name'));
            return document.body.querySelector('.skills-detail-sheet');
        };
        let sheet = await open();
        assert.equal(sheet.querySelector('.document-reader-title').textContent, installed.title);
        assert.match(sheet.querySelector('.document-reader-meta').textContent, /v1\.0\.0/);
        assert.equal(sheet.querySelector('[data-mark="official"]'), null);
        assert.match(sheet.textContent, /could not confirm details for these installed files/);
        assert.match(sheet.textContent, /Installed description/);
        assert.match(sheet.textContent, /OWN_KEY/);
        assert.doesNotMatch(sheet.textContent, /Other release description|OTHER_KEY|v2\.0\.0|example\/different/);
        await press(sheet.querySelector('[data-sheet-close]'));
        detail = { item: { ...other, version: installed.version, digest: installed.content_hash }, about: 'Exact installed release details.', uses: detail.uses };
        sheet = await open();
        assert.match(sheet.textContent, /Exact installed release details/);
        assert.match(sheet.textContent, /OWN_KEY/);
        assert.doesNotMatch(sheet.textContent, /OTHER_KEY/);
        assert.equal(sheet.querySelector('[data-mark="official"]'), null, 'even an exact catalog detail does not set installed Official');
    } finally { controls.destroy(); }
});

test('an installed skill\'s sheet reads and borrows the entry its catalog_id confirms: none for null, the source-and-name entry for a listing without the field', async (t) => {
    const { env, state, layers, showPage, document, reply, press, entry } = browsePage(t);
    const source = (id, kind = 'hub') => ({ id, name: id, kind, url: `https://example.test/${id}`, trust: 'review', confirmed: true });
    const by = (id, name) => entry(source(id), name, { author_repo: `https://github.com/example/${id}-${name}` });
    const catalog = [by('hub', 'moved'), by('mirror', 'field_notes'), by('hub', 'unconfirmed'), by('hub', 'older'), by('shop', 'listed'), by('builtin', 'bundled')];
    const from = (id, kind = 'hub') => ({ source: 'ouroboroshub', install: { source: { id, name: id, kind } } });
    const skills = [
        { name: 'moved', ...from('hub'), catalog_id: 'mirror/field_notes' },  // confirmed under another source and name
        { name: 'unconfirmed', ...from('hub'), catalog_id: null },
        { name: 'older', ...from('hub') },  // an older host sends no field
        { name: 'listed', ...from('shop', 'registry') },
        { name: 'bundled', source: 'native', install: null, catalog_id: 'builtin/bundled' },
    ].map((skill) => ({ description: `About ${skill.name}.`, version: '1.0.0', ...skill }));
    env.routes.set('/api/extensions', reply({ skills }));
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ categories: [], sources: [], items: catalog }));
    for (const { id } of catalog) env.routes.set(`/api/skill-catalog/item/${id}`, () => new Promise(() => {}));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        const list = document.getElementById('skills-list');
        await controls.open('installed');
        await settle();
        await controls.open('browse');  // the cached catalog every sheet could borrow from, other entries included
        await settle();
        const opened = async (name) => {
            const before = env.calls.length;
            await press((await openRow(press, list.querySelector(`[data-skill="${name}"]`))).querySelector('.skills-card-name'));
            const sheet = document.body.querySelectorAll('.skills-detail-sheet').at(-1);
            const authors = [...sheet.textContent.matchAll(/example\/[a-z]+-[a-z_]+/g)].map(([found]) => found);
            await press(sheet.querySelector('[data-sheet-close]'));
            return { reads: env.calls.slice(before).filter((url) => url.startsWith('/api/skill-catalog/item/')), borrows: [...new Set(authors)] };
        };
        assert.deepEqual(await opened('moved'), { reads: ['/api/skill-catalog/item/mirror/field_notes'], borrows: ['example/mirror-field_notes'] });
        assert.deepEqual(await opened('unconfirmed'), { reads: [], borrows: [] }, 'a null id takes nothing of the same name');
        assert.deepEqual(await opened('older'), { reads: ['/api/skill-catalog/item/hub/older'], borrows: ['example/hub-older'] });
        assert.deepEqual((await opened('listed')).reads, [], 'a registry install reads nothing back');
        assert.deepEqual(await opened('bundled'), { reads: ['/api/skill-catalog/item/builtin/bundled'], borrows: ['example/builtin-bundled'] },
            'a confirmed id needs no install record');
    } finally {
        controls.destroy();
    }
});

function enrichmentWorld(t, { env } = world(t)) {
    const create = env.document.createElement;  // this DOM double parses a template's markup into the node itself
    env.document.createElement = (tag) => {
        const node = create(tag);
        if (tag === 'template') node.content = node;
        return node;
    };
    const Element = Object.getPrototypeOf(env.document.createElement('div'));
    Object.defineProperty(Element, 'attributes', { configurable: true,
        get() { return Object.entries(this.attrs).map(([name, value]) => ({ name, value })); } });
    t.after(() => delete Element.attributes);
    return env;
}

test('a refreshed listing\'s new title rewrites the shown heading, which stays the same focused control', (t) => {
    const env = enrichmentWorld(t);
    const skill = (title) => ({ name: 'claudexor_quotas', description: 'Quotas.', source: 'external', catalog_title: title });
    const template = env.document.createElement('template');
    template.innerHTML = renderInstalledSkillCard(skill('Account limits'));
    const card = template.content.firstElementChild;
    const heading = card.querySelector('.skills-card-name');
    heading.focus();
    patchInstalledSkillEnrichment(card, skill('Claudexor Quotas'), new Set(), new Set(), {}, {});
    assert.equal(card.querySelector('.skills-card-name'), heading);
    assert.equal(env.document.activeElement, heading);
    assert.equal(heading.textContent.replace('›', '').trim(), 'Claudexor Quotas');
});

test('an open menu follows a review from its first request to a new verdict', (t) => {
    const env = enrichmentWorld(t);
    const s = { name: 'demo', source: 'external', content_hash: 'abc', review_status: 'pending' };
    const template = env.document.createElement('template');
    template.innerHTML = renderInstalledSkillCard(s);
    const card = template.content.firstElementChild;
    const menu = card.querySelector('.skills-card-menu-dialog');
    const old = menu.querySelector('.skills-review');
    assert.equal(old.textContent, 'Review');
    old.focus();
    const refresh = () => patchInstalledSkillEnrichment(card, s, new Set(), new Set(), {}, {}, menu);
    s.skill_review = { current: { lifecycle_status: 'running', content_hash: 'abc' } };
    refresh();
    assert.equal(menu.querySelector('.skills-review'), null);
    assert.equal(env.document.activeElement, menu.querySelector('[data-skill-action="open_detail"]'));
    s.skill_review.current.lifecycle_status = 'succeeded';
    s.review_status = 'clean';
    refresh();
    const again = menu.querySelector('.skills-review');
    assert.equal(again.textContent, 'Review again');
    again.focus();
    s.review_stale = true;
    refresh();
    assert.equal(again.dataset.skillAction, 'rereview');
    assert.equal(env.document.activeElement, again);
});

test('a verdict that changes under an open menu changes Publish, its reason and Open Settings in place', (t) => {
    const env = enrichmentWorld(t);
    const locked = { visible: true, task_start_allowed: false, disabled: true, state: 'hard_block',
        reason: 'Configure GITHUB_TOKEN in Settings → Accounts and keys', needs_key: 'GITHUB_TOKEN' };
    const open = { visible: true, task_start_allowed: true, disabled: false, state: 'needs_attention',
        reason: 'Open Publish to check the current bytes before publication', needs_key: '' };
    const skill = (submit) => ({ name: 'demo', description: 'Demo.', source: 'external', submit_hub: submit });
    const template = env.document.createElement('template');
    template.innerHTML = renderInstalledSkillCard(skill(locked));
    const card = template.content.firstElementChild;
    const menu = card.querySelector('.skills-card-menu-dialog');
    const publish = menu.querySelector('.skills-submit-hub');
    menu.querySelector('[data-submit-remedy]').focus();
    // A token saved meanwhile: the same Publish unlocks, and the reason and Open Settings leave with the caret on Publish.
    patchInstalledSkillEnrichment(card, skill(open), new Set(), new Set(), {}, {}, menu);
    assert.equal(menu.querySelector('.skills-submit-hub'), publish);
    assert.equal(publish.getAttribute('aria-disabled'), 'false');
    assert.equal(publish.getAttribute('aria-describedby'), null);
    assert.equal(menu.querySelector('[data-submit-note]'), null);
    assert.equal(menu.querySelector('[data-submit-remedy]'), null);
    assert.equal(env.document.activeElement, publish);
    // The token removed again: the reason and Open Settings come back right under the same Publish.
    patchInstalledSkillEnrichment(card, skill(locked), new Set(), new Set(), {}, {}, menu);
    const note = menu.querySelector('[data-submit-note]');
    assert.equal(menu.querySelector('.skills-submit-hub'), publish);
    assert.equal(publish.getAttribute('aria-disabled'), 'true');
    assert.equal(publish.nextElementSibling, note);
    assert.equal(note.textContent, locked.reason);
    assert.equal(note.nextElementSibling, menu.querySelector('[data-submit-remedy]'));
    assert.equal(publish.getAttribute('aria-describedby'), note.getAttribute('id'));
    // Changed words keep their nodes: an open menu is patched, never rebuilt.
    patchInstalledSkillEnrichment(card, skill({ ...locked, reason: 'Publishing needs a GitHub token.' }), new Set(), new Set(), {}, {}, menu);
    assert.equal(menu.querySelector('[data-submit-note]'), note);
    assert.equal(note.textContent, 'Publishing needs a GitHub token.');
});

test('Find a skill uses its listing aliases and qualified identifiers, never an unbound live tab', async (t) => {
    const { env, state, layers, showPage } = world(t);
    const reply = (body) => ({ ok: true, status: 200, json: async () => body });
    // Only the listing binds widget names to the exact folder. A raw tab names a skill, not a folder.
    const twin = (folder) => ({ name: 'twin', description: 'One of two folders.', source: 'external', identity_collision: true, collision_row_id: folder });
    const tab = (skill, title) => ({ key: `${skill}:now`, skill, tab_id: 'now', title });
    env.routes.set('/api/extensions', reply({ skills: [
        { name: 'provider_keys', description: 'Balances of provider keys.', source: 'external', search_names: ['Account limits'] },
        { name: 'weather', description: 'Forecasts for your city.', source: 'external', catalog_id: 'mirror/weather',
            search_names: ['Right now outside'] },
        { name: 'acme__notes', description: 'Write notes.', source: 'clawhub', provenance: { slug: 'acme/notes' } },
        twin('first'), twin('second'),
    ], live: { ui_tabs: [tab('weather', 'Other Weather'), tab('twin', 'Shared board'), tab('calendar', 'Agenda board')] } }));
    env.routes.set('/api/state', reply({ github_token_configured: false }));
    env.routes.set('/api/skills/lifecycle-queue', reply({ events: [
        { id: 'j', target: 'calendar', kind: 'install', status: 'running', source: 'skills', message: 'Installing calendar' }] }));
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        const { document } = env;
        const search = document.getElementById('skills-installed-search');
        search.value = '';
        const list = document.getElementById('skills-list');
        await controls.open('installed');
        await settle();
        const shown = async (words) => {
            search.value = words;
            await search.fire('input');
            return list.querySelectorAll('.skills-installed-card').filter((card) => !card.hidden)
                .map((card) => card.dataset.skillRow || card.dataset.skill).sort();
        };
        const rows = ['acme__notes', 'calendar', 'collision:first', 'collision:second', 'provider_keys', 'weather'];
        assert.deepEqual(await shown(''), rows);
        assert.deepEqual(await shown('Account limits'), ['provider_keys'], 'a name the listing already knows it by');
        assert.deepEqual(await shown('Right now outside'), ['weather'], 'the listing confirms its published header');
        assert.deepEqual(await shown('mirror/weather'), ['weather']);
        assert.deepEqual(await shown('acme/notes'), ['acme__notes']);
        assert.deepEqual(await shown('Other Weather'), [], 'even a unique local name does not bind a live tab');
        assert.deepEqual(await shown('account limits'), ['provider_keys'], 'typed either way');
        assert.deepEqual(await shown('Right now'), ['weather']);
        assert.deepEqual(await shown('Shared board'), [], 'a tab of a shared name is given to neither folder');
        assert.deepEqual(await shown('Agenda board'), [], 'nor to a queue record');
        assert.deepEqual(await shown('twin'), ['collision:first', 'collision:second'], 'both stay found by their own name');
        assert.deepEqual(await shown('calendar'), ['calendar']);
    } finally {
        controls.destroy();
    }
});

test('Browse says how an entry installs only while its source’s setting holds: a later source list changes no card or open detail, a saved choice re-reads the catalog', async (t) => {
    const { env, state, layers, showPage, document, reply, card, says, press, entry } = browsePage(t);
    // A new install: the hub's settings are suggested, not confirmed. The host installs by them all the same.
    const hub = { id: 'hub', name: 'Example hub', kind: 'hub', part: 'official', url: 'https://example.test/hub', trust: 'trusted', confirmed: false };
    const shared = { id: 'shared', name: 'Example shared', kind: 'git', url: 'https://example.test/shared', trust: 'review', confirmed: true };
    const catalogOf = (...sources) => ({ categories: [], sources: sources.map((source) => ({ ...source, state: 'ready' })),
        items: [entry(sources[0], 'tiles', { official: true }), entry(sources[1], 'labels')] });
    let catalog = catalogOf(hub, shared);
    const sourceReads = [];
    const posts = [];
    env.routes.set('/api/extensions', reply({ skills: [] }));
    env.routes.set('/api/skill-sources', () => new Promise((resolve) => sourceReads.push(resolve)));
    env.routes.set('/api/skill-catalog', async () => reply(catalog));
    env.routes.set('/api/skill-catalog/item/shared/labels', () => new Promise(() => {}));
    env.routes.set('/api/skill-sources/hub', async (_url, init) => { posts.push(JSON.parse(init.body)); return reply({ ok: true }); });
    const controls = mountSkillPages({ env, state, layers, showPage });
    const settleSources = async (...rows) => { sourceReads.at(-1)(reply({ sources: rows })); await settle(); };
    const firstStart = () => document.body.querySelector('.skills-dialog');
    const reviewOf = (sheet) => sheet.querySelectorAll('.skills-sheet-section')
        .find((section) => section.querySelector('h3')?.textContent === 'Review').querySelector('p');
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('browse');
        await settle();
        await settleSources(hub, shared);
        assert.equal(says('hub/tiles'), 'Installs without review while that is the suggested setting for Example hub',
            'the effective default, labelled as suggested');
        assert.equal(says('shared/labels'), 'Reviewed before it runs while that is the setting for Example shared');
        // Arriving on a new install asks once how the hub installs. The owner chooses to review its skills: the
        // write is followed by one read of the sources and one of the catalog under Browse, whose cards then say so.
        assert.ok(firstStart(), 'the first-start question opened over Browse');
        const chosen = { ...hub, trust: 'review', confirmed: true };
        catalog = catalogOf(chosen, shared);
        const row = firstStart().querySelectorAll('[data-row]').find((node) => node.dataset.row === 'hub');
        await press(row.querySelectorAll('[data-trust]').find((node) => node.dataset.trust === 'review'));
        await press(firstStart().querySelector('[data-first-ok]'));
        assert.deepEqual(posts, [{ trust: 'review', confirmed: true }]);
        assert.equal(sourceReads.length, 2, 'the saved choice read the sources again');
        await settleSources(chosen, shared);
        assert.equal(firstStart(), null);
        assert.equal(says('hub/tiles'), 'Reviewed before it runs while that is the setting for Example hub');

        // The place is shown again: its fresh source list is still on its way when a detail is opened.
        await showPage('chat');
        await controls.open('browse');
        await settle();
        assert.equal(sourceReads.length, 3, 'the return started one fresh read of the sources');
        const tiles = card('hub/tiles');
        await press(card('shared/labels').querySelector('.skills-card-name'));
        const sheet = document.body.querySelector('.skills-detail-sheet');
        const review = reviewOf(sheet);
        const shown = 'Ouroboros reviews it on this computer before it runs while that is the setting for the Example shared source. You can skip the review.';
        assert.equal(review.textContent, shown);
        const install = sheet.querySelector('[data-sheet-action="install"]');
        install.focus();
        // That list answers: Example shared was set to install without review somewhere else, same id and address.
        // An Install pressed now would go without review, since the host reads the source at the press. Nothing on
        // screen says otherwise: each sentence holds only while the setting it names does, and none is repainted
        // from a list that is no fact of the shown entries.
        await settleSources(chosen, { ...shared, trust: 'trusted' });
        assert.equal(card('hub/tiles'), tiles, 'no card was rebuilt');
        assert.equal(says('shared/labels'), 'Reviewed before it runs while that is the setting for Example shared');
        assert.equal(reviewOf(sheet), review);
        assert.equal(review.textContent, shown);
        assert.equal(sheet.querySelector('[data-sheet-action="install"]'), install, 'the open detail keeps its action');
        assert.equal(document.activeElement, install, 'and the keyboard its place');
        // The Official mark of a card is explained from that entry too, under the same condition.
        await press(tiles.querySelector('[data-official-mark]'));
        const popup = document.body.querySelector('.skills-mark-popup');
        assert.equal(popup.querySelector('p').textContent, 'Official — the maintainer of Ouroboros vouches for this exact version. '
            + 'It comes from the Example hub source (example.test/hub). A new install is still reviewed while that is the setting for the Example hub source.');
        await press(popup.querySelector('[data-popup-close]'));
        await press(sheet.querySelector('[data-sheet-close]'));
        assert.deepEqual(posts, [{ trust: 'review', confirmed: true }], 'nothing else was written');
    } finally {
        controls.destroy();
    }
});

test('a waiting Installed Grant cannot replace a newer Browse Compare or keep its control busy', async (t) => {
    const { env, state, layers, showPage, document, reply, card, press, entry } = browsePage(t);
    const shared = { id: 'shared', name: 'Example shared', kind: 'git', url: 'https://example.test/shared', trust: 'review', confirmed: true };
    const hash = 'a'.repeat(64);
    const listing = reply({ skills: [
        { name: 'alpha', source: 'external', type: 'extension', enabled: false, review_status: 'clean', content_hash: hash,
            grants: { all_granted: false, missing_keys: ['DEMO_KEY'] } },
        { name: 'notes', version: '0.9.0', enabled: true, install: { source: { name: 'Elsewhere', kind: 'git' } } },
    ] });
    let finishRead, retry;
    const sent = [];
    const waitForListing = () => new Promise(() => {});
    env.routes.set('/api/extensions', () => new Promise((resolve) => { finishRead = resolve; }));
    env.routes.set('/api/skill-sources', reply({ sources: [shared] }));
    env.routes.set('/api/skill-catalog', reply({ sources: [{ ...shared, state: 'ready' }], items: [entry(shared, 'notes')] }));
    env.routes.set('/api/skills/alpha/grants', (_url, init) => { sent.push(JSON.parse(init.body)); return reply({ ok: true }); });
    const controls = mountSkillPages({ env, state, layers, showPage });
    const grantButton = () => document.getElementById('skills-list').querySelector('[data-skill-action="grant"]');
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('installed');
        await settle();  // draw the real controls after the optional facts; this DOM has no template enrichment
        finishRead(listing);
        await settle();
        const grant = grantButton();
        assert.ok(grant);
        grant.focus();
        finishRead = undefined;
        env.routes.set('/api/extensions', () => new Promise((resolve) => { finishRead = resolve; }));
        const pending = press(grant);
        await settle();
        assert.equal(grant.disabled, true);
        assert.equal(typeof finishRead, 'function');
        env.routes.set('/api/extensions', waitForListing);

        await controls.open('browse');
        await settle();
        await press(card('shared/notes').querySelector('[data-browse-action="compare"]'));
        const compare = document.body.querySelector('.skills-dialog');
        const focused = document.activeElement;
        assert.match(compare.querySelector('h3').textContent, /Two skills are called/);
        finishRead(listing);
        await settle();
        assert.equal(document.body.querySelector('.skills-dialog') === compare, true, 'late Grant left Compare mounted');
        assert.equal(document.activeElement === focused, true, 'late Grant left its focus alone');
        assert.equal(document.body.querySelector('[data-confirm-ok]'), null);
        await pending;
        assert.equal(grant.disabled, false);
        assert.deepEqual(sent, []);
        await press(compare.querySelector('[data-dialog-cancel]'));

        await controls.open('installed');
        await settle();
        // Only finish the action's fresh read, not a background listing unrelated to the question.
        env.routes.set('/api/extensions', listing);
        retry = press(grantButton());
        await settle();
        env.routes.set('/api/extensions', waitForListing);
        assert.match(document.body.querySelector('.confirm-dialog').querySelector('h3').textContent, /Grant access to alpha/);
        await press(document.body.querySelector('[data-confirm-ok]'));
        assert.deepEqual(sent, [{ items: ['DEMO_KEY'], expected_content_hash: hash }]);
        assert.equal(grantButton().disabled, false);
    } finally {
        const cancel = document.body.querySelector('[data-confirm-cancel], [data-dialog-cancel]');
        if (cancel) await press(cancel);
        controls.destroy();
        await retry;  // destroying ends the post-action listing, which this test did not answer
    }
});

test('Grant, Delete and a blocked Publish still ask once the browser tab is back, but not after another page or a newer question', async (t) => {
    const { env, state, layers, showPage, document, reply, press, tab } = browsePage(t);
    const listing = reply({ skills: [{ name: 'alpha', source: 'external', type: 'extension', enabled: false, review_status: 'clean',
        content_hash: 'a'.repeat(64), payload_root: 'skills/external/alpha', removal: 'delete',
        submit_hub: { visible: true, task_start_allowed: true }, grants: { all_granted: false, missing_keys: ['DEMO_KEY'] } }] });
    const refusal = reply({ ok: false, state: 'hard_block', skill: 'alpha', repository: 'example/skills' }, 409);
    let answer;
    const held = () => new Promise((resolve) => { answer = resolve; });
    env.routes.set('/api/extensions', held);
    env.routes.set('/api/skills/alpha/publish-preflight', held);
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    const action = (name) => document.getElementById('skills-list').querySelector(`[data-skill-action="${name}"]`);
    const question = () => document.body.querySelector('.confirm-dialog')?.querySelector('h3').textContent;
    const dismiss = () => press(document.body.querySelector('[data-confirm-cancel], [data-dialog-cancel], [data-confirm-ok]'));
    // What happened between a press and the answer to its read, and whether the press may still ask.
    const meanwhile = [
        ['the tab went away and came back', true, async (finish) => { tab(true); tab(false); finish(); }],
        ['the answer came while the tab was away', true, async (finish) => { tab(true); finish(); await settle(); tab(false); }],
        ['another page was opened and left', false, async (finish) => { await controls.open('sources'); await controls.open('installed'); finish(); }],
        ['a newer question was asked and dismissed', false, async (finish) => {
            const newer = press(action('review'));
            await settle();
            await dismiss();
            await newer;
            finish();
        }],
    ];
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('installed');
        await settle();  // the optional facts first: this DOM draws the list once and patches no card
        answer(listing);
        await settle();
        void document.getElementById('skills-retry').fire('click');  // the page's own listing stays on its way: only a press's read is answered
        await settle();
        for (const [name, title, body] of [['grant', 'Grant access to alpha', listing], ['delete', 'Delete alpha?', listing],
            ['submit_hub', 'Can’t publish: alpha', refusal]]) {
            for (const [what, asks, happen] of meanwhile) {
                const pending = press(action(name));
                await settle();
                if (name === 'submit_hub') await press(document.body.querySelector('[data-dialog-ok]'));  // the destination first, then the check
                const finish = answer;  // this press's read: a page opened meanwhile starts one of its own
                await happen(() => finish(body));
                await settle();
                assert.equal(question(), asks ? title : undefined, `${name}: ${what}`);
                if (asks) await dismiss();
                await pending;
            }
        }
    } finally {
        if (question()) await dismiss();
        controls.destroy();
    }
});

test('the first-start question opens by itself only in a tab on screen, also when the tab was away while the sources were read', async (t) => {
    const { env, state, layers, showPage, document, reply, press, tab } = browsePage(t);
    const hub = { id: 'hub', name: 'Example hub', kind: 'hub', part: 'official', url: 'https://example.test/hub', trust: 'trusted', confirmed: false };
    let finishSources;
    env.routes.set('/api/extensions', reply({ skills: [] }));
    env.routes.set('/api/skill-sources', () => new Promise((resolve) => { finishSources = resolve; }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    const firstStart = () => document.body.querySelector('.skills-dialog');
    const settleSources = async () => { finishSources(reply({ sources: [hub] })); await settle(); };
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('browse');
        await settle();
        tab(true);
        await settleSources();
        assert.equal(firstStart(), null, 'nothing opens by itself in a tab put away');
        tab(false);

        await showPage('chat');
        await controls.open('browse');
        await settle();
        tab(true);
        tab(false);
        await settleSources();
        assert.ok(firstStart(), 'the tab is back on the same visit of Browse');
    } finally {
        if (firstStart()) await press(firstStart().querySelector('[data-dialog-cancel]'));
        controls.destroy();
    }
});

test('Compare… promises no review and no absence of one: the replacement installs as its source is set at that moment', async (t) => {
    const { env, state, layers, showPage, document, reply, card, says, press, entry } = browsePage(t);
    const shared = { id: 'shared', name: 'Example shared', kind: 'git', url: 'https://example.test/shared', trust: 'review', confirmed: true };
    // The name is taken by a copy from a source that is not connected now: the listing names no id for it.
    const mine = { name: 'notes', version: '0.9.0', enabled: true, description: 'Mine.', install: { source: { name: 'Elsewhere', kind: 'git' } } };
    let finishListing, finishSources;
    env.routes.set('/api/extensions', () => new Promise((resolve) => { finishListing = resolve; }));
    env.routes.set('/api/skill-sources', () => new Promise((resolve) => { finishSources = resolve; }));
    env.routes.set('/api/skill-catalog', reply({ categories: [], sources: [{ ...shared, state: 'ready' }], items: [entry(shared, 'notes')] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('browse');
        await settle();  // the optional facts first: this fixture draws the installed list once and patches no card
        finishListing(reply({ skills: [mine] }));
        await settle();
        finishSources(reply({ sources: [shared] }));  // then the board is drawn, with the installed listing known
        await settle();
        assert.equal(says('shared/notes'), 'You have another “notes” (from Elsewhere)');
        await press(card('shared/notes').querySelector('[data-browse-action="compare"]'));
        const dialog = document.body.querySelector('.skills-dialog');
        assert.match(dialog.querySelector('h3').textContent, /Two skills are called “notes”/);
        const note = dialog.querySelector('.skills-dialog-note').textContent;
        assert.equal(note, 'Keeping yours changes nothing. Using the other one replaces yours and keeps a backup of it; '
            + 'its source’s setting in Sources decides whether it is reviewed first.');
        assert.doesNotMatch(dialog.textContent, /reviewed before it runs|without review/, 'the entry’s setting as read is no promise of the install');
        // The dialog's head closes it with the shared ×, named, the name also its tooltip (#4373 item 7).
        assert.deepEqual(wayOut(dialog.querySelector('.ui-modal-head').querySelector('[data-dialog-cancel]')), sharedClose('Close'));
        await press(dialog.querySelector('[data-dialog-cancel]'));
        assert.equal(document.body.querySelector('.skills-dialog'), null);
    } finally {
        controls.destroy();
    }
});

test('a queue-only install names no origin, and only a queued or running one opens details; a folder with no read manifest states no access', () => {
    const job = (status, extra = {}) => ({ id: 'j', target: 'calendar', kind: 'install', status, source: 'skills', message: 'Installing calendar', error: 'x', ...extra });
    const [pending] = mergeLifecycleEvents([], [job('running')]);
    const [failed] = mergeLifecycleEvents([], [job('failed')]);
    assert.equal(opensDetail(pending), true);
    assert.equal(opensDetail(failed), false, 'a terminal install names no installation to describe');
    assert.equal(opensDetail({ ...pending, lifecycle_status: 'succeeded' }), false, 'only an explicitly queued or running install opens');
    for (const virtual of [pending, failed]) {
        for (const invented of ['source', 'version', 'type', 'enabled', 'review_status', 'review_stale', 'permissions', 'grants']) {
            assert.equal(invented in virtual, false, `a queue record carries no ${invented}`);
        }
    }
    for (const virtual of [pending, failed]) {
        assert.equal(installedSkillModel(virtual).sourceName, '', 'the queue source is the caller, not the package origin');
        assert.doesNotMatch(renderInstalledSkillCard(virtual), /Made here|Built in/);
    }
    assert.match(renderInstalledSkillCard(failed), /<span class="skills-card-name" tabindex="-1">/);
    assert.match(renderInstalledSkillCard(failed), /Find in Browse/);
    const real = { name: 'folder', type: 'instruction', enabled: false, source: 'external', payload_root: 'skills/external/folder',
        review_status: 'pending', permissions: [], grants: {}, load_error: 'manifest parse error' };
    assert.doesNotMatch(renderInstalledSkillCard({ ...real, manifest_file: '' }), />Can use</);
    assert.match(renderInstalledSkillCard({ ...real, manifest_file: 'SKILL.md' }), /Can use[\s\S]*Nothing beyond its own folder/);
    assert.match(renderInstalledSkillCard(real), />Can use</, 'an older host sends no field: its rows read as before');
});

test('Needs you counts an enabled, permitted skill whose declared secret is not set, and nothing else for that secret', () => {
    const secret = (state) => ({ secret_config: { fields: [{ id: 'botToken', key: 'TELEGRAM_BOT_TOKEN', state }] } });
    const withTelegram = (overrides) => rows().map((skill) => (skill.name === 'telegram' ? { ...skill, ...overrides } : skill));
    const base = needsYou(rows());
    assert.ok(base.length === 4 && !base.includes('telegram'), base.join());
    const asked = (overrides) => needsYou(withTelegram(overrides)).filter((name) => !base.includes(name));
    assert.deepEqual(asked(secret('missing')), ['telegram']);
    for (const state of ['unknown', 'configured']) assert.deepEqual(asked(secret(state)), [], state);
    assert.deepEqual(asked({ ...secret('missing'), enabled: false }), [], 'an off skill\'s secret asks nothing');
    const ungranted = { ...secret('missing'), grants: { all_granted: false, missing_keys: ['TELEGRAM_BOT_TOKEN'] } };
    assert.deepEqual(asked(ungranted), ['telegram'], 'Needs access, counted once');
});

test('page-module faults put a skill among those that need you, on Skills and in Browse', () => {
    const telegram = byName('telegram');
    const pageModules = { faults: [{ skill: telegram.name, current: true, reason: 'fixture failed' }], held: [] };
    assert.equal(installedSkillModel(telegram, { pageModules }).needs, true);
    assert.equal(needsYou(rows(), { pageModules }).length, 5, 'a page-local fault must be reflected in Needs you');
    const browse = browseCardState(
        { id: 'telegram-row', name: telegram.name, source_id: telegram.install?.source?.id, source_name: 'built-in', installed: true },
        { installed: telegram, listed: true, pageModules },
    );
    assert.match(browse.status, /needs you/);
});

test('a held page module after Panic explains reload instead of offering a dead Start it action', () => {
    const telegram = byName('telegram');
    const model = installedSkillModel(telegram, {
        pageModules: { faults: [], held: [{ key: 'module:telegram', skill: telegram.name, reason: 'start' }], stopped: true },
    });
    const html = model.trays.join('');
    assert.equal(model.needs, true);
    assert.match(html, /Reload this page to restore it/);
    assert.doesNotMatch(html, /start_host_module/);
});

test('«Update N» covers only unmodified updates installed through trust from a row still trusted', () => {
    const list = rows();
    assert.deepEqual(updateAllCandidates(list, SOURCES).map((skill) => skill.name), ['weather']);
    const second = structuredClone(byName('weather'));
    second.name = 'weather2';
    assert.deepEqual(updateAllCandidates([...list, second], SOURCES).map((skill) => skill.name), ['weather', 'weather2']);
    const reviewNow = SOURCES.map((source) => (source.id === 'ouroboros' ? { ...source, trust: 'review' } : source));
    assert.deepEqual(updateAllCandidates([...list, second], reviewNow), [], 'a row switched to review drops out');
    assert.deepEqual(updateAllCandidates([...list, second], null).length, 2, 'without the sources read, the install basis decides');
    const unknownBase = structuredClone(second);
    unknownBase.install.base_known = false;
    assert.deepEqual(updateAllCandidates([unknownBase], SOURCES), [], 'an install whose original is unknown asks what to keep');
    for (const fixed of [{ deployment: { name: 'weather' } }, { trust: { state: 'trusted', administered: true } },
        { trust: { state: 'untrusted', administered: false } }]) {
        const managed = { ...byName('weather'), ...fixed };
        assert.equal(installedSkillModel(managed).update, false);
        assert.deepEqual(updateAllCandidates([managed], SOURCES), [], 'bulk update follows the card’s organization policy');
    }
    const permitted = { ...byName('weather'), trust: { state: 'trusted', administered: false } };
    assert.equal(installedSkillModel(permitted).update, true);
    assert.deepEqual(updateAllCandidates([permitted], SOURCES), [permitted]);
});

test('publish destinations: back to the origin, the owner’s git source, the community catalog', () => {
    const withGit = [...SOURCES, { id: 'mine', name: 'My skills repo', kind: 'git', trust: 'trusted' }];
    const madeHere = publishDestinations(byName('minecraft-widget'), withGit);
    assert.deepEqual(madeHere.map((choice) => choice.value), ['source:mine', 'source:ouroboros-community']);
    assert.match(madeHere[0].label, /^My skills repo — your own source$/);
    assert.match(madeHere[1].detail, /New skills and new authors are read by the maintainer first\./);
    // The hub's two rows are one repository: a skill from it goes back as its origin, or beside it as a new skill.
    const fromCommunity = publishDestinations(byName('anime_studio'), withGit);
    assert.deepEqual(fromCommunity.map((choice) => choice.value), ['origin:ouroboros-community', 'source:mine', 'new:ouroboros-community']);
    assert.equal(fromCommunity[0].label, 'Back to Ouroboros Community — where it came from');
    assert.equal(fromCommunity[2].label, 'Ouroboros Community — as a new skill');
    const fromOfficial = publishDestinations(byName('weather'), SOURCES);
    assert.deepEqual(fromOfficial.map((choice) => choice.value), ['origin:ouroboros', 'new:ouroboros-community'],
        'from either half of the hub: never «share with everyone» into the same repository');
    const pointer = byName('anime_studio');
    pointer.install.release.repo = 'https://github.com/CrossRead/anime';
    assert.equal(publishDestinations(pointer, withGit)[0].label, 'Back to CrossRead/anime — its author’s repository',
        'a hub entry that points at its author’s repository goes back there');
    // The destination the host takes ({source_id, mode}: origin | entry | new_entry).
    assert.deepEqual(destinationFromChoice('origin:ouroboros-community'), { source_id: 'ouroboros-community', mode: 'origin' });
    assert.deepEqual(destinationFromChoice('new:ouroboros-community'), { source_id: 'ouroboros-community', mode: 'new_entry' });
    assert.deepEqual(destinationFromChoice('source:mine'), { source_id: 'mine', mode: 'entry' });
    assert.equal(destinationFromChoice(''), null);
    assert.equal(destinationFromChoice('default'), null, 'no connected destination keeps the host default, never an invented source id');
    // A hub read from a folder of its repository takes no entries; its pointer entries still go back to their authors.
    const folderHub = { id: 'team-hub', name: 'Team hub', kind: 'hub', url: 'https://github.com/team/tools', path: 'catalog' };
    const fromFolderHub = byName('anime_studio');
    fromFolderHub.install.source = { id: 'team-hub', kind: 'hub', name: 'Team hub' };
    assert.deepEqual(publishDestinations(fromFolderHub, [...withGit, folderHub]).map((choice) => choice.value),
        ['source:mine', 'source:ouroboros-community']);
    fromFolderHub.install.release.repo = 'https://github.com/CrossRead/anime';
    assert.equal(publishDestinations(fromFolderHub, [...withGit, folderHub])[0].value, 'origin:team-hub');
    // A view pinned to a commit never reads a publication: not a destination of its own.
    const pinned = { id: 'pinned', name: 'Pinned', kind: 'git', url: 'https://github.com/alice/skills', commit: 'a'.repeat(40) };
    assert.deepEqual(publishDestinations(byName('minecraft-widget'), [...withGit, pinned]).map((choice) => choice.value),
        ['source:mine', 'source:ouroboros-community']);
    // Neither does a view of a tag named in full; a branch named in full is an ordinary destination.
    const tagged = { ...pinned, id: 'tagged', commit: undefined, ref: 'refs/tags/v1.0.0' };
    const branch = { ...pinned, id: 'branch', commit: undefined, ref: 'refs/heads/main' };
    assert.deepEqual(publishDestinations(byName('minecraft-widget'), [...withGit, tagged, branch]).map((choice) => choice.value),
        ['source:mine', 'source:branch', 'source:ouroboros-community']);
    assert.deepEqual(publishDestinations(byName('telegram'), SOURCES).map((choice) => choice.value), ['source:ouroboros-community']);
    assert.deepEqual(publishDestinations(byName('telegram'), SOURCES.filter((row) => row.kind !== 'hub')), [],
        'nothing to choose: the host publishes to its default');
});

test('a copy whose view is connected again under another id follows the source the host matches now', () => {
    // Team now reads another view of the repository; Shared reads the view the copy came from. The host names
    // Shared in the listing, under the name the copy was installed with.
    const team = { id: 'team', name: 'Team', kind: 'git', url: 'https://github.com/example/skills', ref: 'next', path: 'pack', trust: 'trusted' };
    const shared = { ...team, id: 'shared', name: 'Shared', ref: 'stable', trust: 'review' };
    const alpha = byName('weather');
    alpha.install.source = { id: 'shared', name: 'Team', kind: 'git' };
    assert.deepEqual(publishDestinations(alpha, [team, shared]).map((choice) => choice.value), ['origin:shared', 'source:team']);
    assert.deepEqual(updateAllCandidates([alpha], [team, shared]), [], 'its updates come from Shared, a review row');
    assert.deepEqual(updateAllCandidates([alpha], [team, { ...shared, trust: 'trusted' }]).map((skill) => skill.name), ['weather']);
});

test('the repair prompt carries bounded diagnostics as data', () => {
    const prompt = buildHealPrompt({ ...byName('minecraft-widget'), load_error: 'x'.repeat(5000) });
    assert.match(prompt, /Repair and run the installed Ouroboros skill selected in the Skills UI\./);
    assert.match(prompt, /"name": "minecraft-widget"/);
    assert.match(prompt, /widget_safety/);
    assert.ok(prompt.length < 9000, 'the load error is bounded');
});

test('saved My skills and git origins keep unknown visibility after a private connection', async () => {
    const answer = JSON.parse(readFileSync(new URL('./fixtures/skills_v4/my_skills.json', import.meta.url), 'utf8')).private;
    const connected = await createMySkillsDestination(async () => answer);
    assert.match(publicationDisclosure(connected.private, connected.repository), /your private repository/);
    const saved = publishDestinations(byName('minecraft-widget'), [answer.source])[0];
    assert.equal(saved.repository, answer.repository);
    assert.equal(saved.private, undefined, 'the saved source contains no visibility fact');
    assert.equal(publicationDisclosure(saved.private, saved.repository),
        "Everything in the skill's folder goes to owner/ouroboros-skills; whoever can read that repository can see it.");
    for (const kind of ['git', 'hub']) {
        const source = { ...answer.source, kind };
        const origin = publishDestinations({ install: { source } }, [source])[0];
        assert.equal(origin.repository, answer.repository);
        assert.match(publicationDisclosure(origin.private, origin.repository), /whoever can read that repository/);
    }
    const pointer = byName('anime_studio');
    pointer.install.release.repo = 'https://github.com/author/private-skill';
    const choice = publishDestinations(pointer, SOURCES)[0];
    assert.equal(choice.repository, 'author/private-skill');
    assert.match(publicationDisclosure(choice.private, choice.repository), /goes to author\/private-skill; whoever can read/);
});

test('what a press of a skill’s action answers names the skill, its source and a refusal as written; its phrases alone are asked for', async (t) => {
    const page = overlayPage(t);
    const source = readFileSync(new URL('../modules/skills.js', import.meta.url), 'utf8');
    const said = [];
    const skill = { name: 'quill', content_hash: 'h', payload_root: 'skills/external/quill', install: { source: { name: 'Settings' }, update_available: { digest: 'd', version: '2.0.0' } } };
    let answer = { ok: true };
    const context = vm.createContext({ fmt, tx, versionText, grantItemLabel, window: {}, document: { body: null }, showToast: (text) => said.push(tx(text)),
        openConfirmDialog: async (question) => { said.push(question.title, question.composed ? '' : question.body, ...(question.details?.rows || []).filter((row) => !row.authored).map((row) => row.value)); return true; },
        currentSkill: async () => skill, postWithFeedback: async () => answer, emitSkillLifecycle() {}, readInstalled() {}, removal: { send() {} },
        skillSourcesApi: { updateSkill: async () => answer }, apiClient: { deleteSkill: async () => answer, skillGrants: async () => answer },
        requestMissingKeyGrants: null, offeredUpdate: () => null });
    for (const name of ['stillWorking', 'toggleSkillEnabled', 'updateSkill', 'deleteLocal', 'requestMissingKeyGrants']) {
        vm.runInContext(source.match(new RegExp(`    (?:async )?function ${name}\\([\\s\\S]+?\\n    \\}`))[0], context);
    }
    await context.toggleSkillEnabled('quill', true);
    await context.updateSkill('quill');
    await context.requestMissingKeyGrants('quill', ['QUILL_TOKEN', 'inject_chat'], 'h', context.openConfirmDialog);
    answer = { ok: false, error: 'quill is busy' };
    await context.deleteLocal('quill', '', context.openConfirmDialog);
    answer = { pending: true, message: 'Turning quill off' };
    await context.toggleSkillEnabled('quill', false);
    assert.ok(said.includes('quill: delete failed — quill is busy') && said.includes('quill: updating to v2.0.0') && said.includes('Grant access to quill'));
    page.draw(said.map((line) => `<p>${line}</p>`).join(''));
    const asked = pendingMisses();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['{name} is on', '{name}: updating to {version}', 'Let {name} use these keys and permissions?',
        'write into your chat', '{name}: delete failed — {error}', '{name}: {state} It finishes in the background; you can leave this page.']) assert.ok(asked.includes(key), `${key} is asked for`);
});

test('the detail sheet keeps a source, an author, a hash, a folder and key names as written and asks for its own words', async (t) => {
    const { state, layers, showPage, env, document, reply, press } = browsePage(t);
    env.routes.set('/api/skill-sources', reply({ sources: [] }));
    env.routes.set('/api/skill-catalog', reply({ items: [], sources: [] }));
    env.routes.set('/api/extensions', reply({ skills: [{ name: 'quill', title: 'Settings', description: 'Quill’s own words', version: '1.0.0', content_hash: 'quillhash', source: 'external',
        payload_root: 'skills/external/quill', grants: { requested_keys: ['QUILL_TOKEN'] }, install: { source: { id: 'q', name: 'Quill source', kind: 'git' }, check: { notes: 'quill notes' } } }] }));
    env.routes.set('/api/skill-catalog/item/q/quill', () => new Promise(() => {}));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        await controls.open('installed');
        await settle();
        const page = overlayPage(t, { doc: document });
        await press((await openRow(press, document.getElementById('skills-list').querySelector('.skills-installed-card'))).querySelector('.skills-card-name'));
        const sheet = page.read(document.body.querySelectorAll('.skills-detail-sheet').at(-1));
        assert.equal(sheet.querySelector('.document-reader-title').querySelector('[data-i18n-authored]').textContent, 'Settings', 'a skill may be called Settings');
        assert.match(sheet.querySelector('.skills-sheet-status').textContent, /^Reading Settings from Quill source…/);
        const asked = page.asked();
        assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
        for (const key of ['Reading {name} from {source}…', 'Your keys:', 'Exact version', 'Installed folder', 'What it can use']) assert.ok(asked.includes(key), `${key} is asked for`);
    } finally {
        controls.destroy();
    }
});

test('Browse names a registry, a source and what was typed as written in its status line and its Source filter; the phrases around them are asked for', async (t) => {
    const { env, state, layers, showPage, document, reply, entry } = browsePage(t);
    const hub = { id: 'hub', name: 'Settings', kind: 'hub', url: 'https://quill.example/hub', trust: 'trusted', confirmed: true };
    const registry = { id: 'reg', name: 'Quill registry', kind: 'registry', trust: 'review' };
    env.routes.set('/api/extensions', reply({ skills: [] }));
    env.routes.set('/api/skill-sources', reply({ sources: [hub, registry, { id: 'builtin', name: 'Built in', kind: 'builtin' }] }));
    env.routes.set('/api/skill-catalog', reply({ categories: [], items: [entry(hub, 'quill')], sources: [{ ...hub, state: 'error', error: 'quill is offline' }] }));
    const controls = mountSkillPages({ env, state, layers, showPage });
    try {
        document.getElementById('skills-installed-search').value = '';
        const page = overlayPage(t, { doc: document });
        await controls.open('browse');
        await settle();
        const chrome = page.read(document.getElementById('skills-browse-chrome')), pane = page.read(document.getElementById('skills-pane-browse'));
        assert.equal(pane.querySelector('[data-browse-status]').textContent,
            '1 skill from 1 source · Quill registry joins the list when you search · Settings couldn’t be read just now (quill is offline)');
        assert.deepEqual(chrome.querySelector('[data-browse-source]').querySelectorAll('option').map((option) => option.textContent),
            ['All sources', 'Settings (1)', 'Quill registry', 'Built in (0)'], 'a source may be called Settings');
        const asked = page.asked();
        assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
        for (const key of ['{n1} skill from {n2} source', '{source} joins the list when you search', '{source} couldn’t be read just now ({error})', 'All sources', 'Built in ({n})',
            'Installs without review while you trust {source}']) assert.ok(asked.includes(key), `${key} is asked for`);
    } finally {
        controls.destroy();
    }
});
