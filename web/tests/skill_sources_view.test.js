// Extensions → Sources rows and the dialogs' shared trust cards: the trust value is a
// setting, health is live evidence, and the first-start rows show their suggestion.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { createSkillSources, renderSourceRow, sourceHealthHtml, unconfirmedHubRows } from '../modules/skill_sources_view.js';
import { choiceCardsHtml, firstStartTrustHtml, openAddSourceDialog, sourceViewSentence, trustChoices } from '../modules/skill_dialogs.js';
import { applyPayload } from '../modules/i18n.js';
import { overlayPage } from './helpers/overlay_page.js';
import { drawn, moreTriggerFaults } from './helpers/shared_parts.js';
import { NodeStub, orderedText, setup } from './dashboard_dom_fixture.js';
import { shellStack } from './helpers/shell_stack.js';

const fixture = (name) => JSON.parse(readFileSync(new URL(`./fixtures/skills_v4/${name}`, import.meta.url), 'utf8'));
const SOURCES = fixture('skill_sources.json').sources;
const CATALOG = fixture('skill_catalog.json');
const source = (id) => SOURCES.find((row) => row.id === id);
const health = (id) => CATALOG.sources.find((row) => row.id === id);
const items = (id) => CATALOG.items.filter((item) => item.source_id === id);
const text = (html) => html.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
// The fixtures' sources were last read on 17 Oct 2026, 13:00–15:00 UTC; a test that shows
// their age holds the clock at 15:10 that day, so it says the same whatever day it runs.
const FIXTURE_NOW = Date.parse('2026-10-17T15:10:00Z');

test('Sources keeps a door focused during a pending return read, without taking focus from elsewhere', async (t) => {
    const { mount, document } = setup(t);
    let read = async () => SOURCES;
    const view = createSkillSources({ pane: mount, host: { sources: () => read(), sourceSnapshot: () => ({ rows: SOURCES }), catalog: async () => CATALOG,
        installedSkills: () => [] } });
    await view.show({});
    let finish;
    read = () => new Promise((resolve) => { finish = resolve; });
    for (const action of ['made_here', 'auto_grant', 'skill_sources']) {
        const pending = view.show({});
        const door = mount.querySelector(`[data-source-action="${action}"]`);
        door.focus();
        finish(SOURCES);
        await pending;
        assert.equal(mount.querySelector(`[data-source-action="${action}"]`), door, 'the return holds the same door across redraw');
        assert.equal(document.activeElement, door);
    }
    const pending = view.show({});
    const elsewhere = new NodeStub('button');
    document.body.append(elsewhere); elsewhere.focus();
    finish(SOURCES);
    await pending;
    assert.equal(document.activeElement, elsewhere, 'a late read leaves another focused control alone');
    view.destroy();
});

test('a row a late catalog draws again keeps the focus on its Official mark', async (t) => {
    const { mount, document } = setup(t);
    let finish;
    const view = createSkillSources({ pane: mount, host: { sources: async () => SOURCES, sourceSnapshot: () => ({ rows: SOURCES }),
        catalog: () => new Promise((resolve) => { finish = resolve; }), installedSkills: () => [] } });
    const pending = view.show({});
    const mark = () => mount.querySelector('[data-official-mark]');
    const first = mark();
    first.focus();
    finish(CATALOG);
    await pending;
    assert.notEqual(mark(), first, 'the catalog drew the row again');
    assert.equal(document.activeElement, mark());
    view.destroy();
});

test('a saved source this version cannot use stands in the list with its reason, and its one act takes it out', async (t) => {
    const { mount, document } = setup(t);
    const unusable = [{ id: '#list', name: 'Saved list of sources', kind: '', error: 'It is <not> a list.' }];
    const removed = [];
    const view = createSkillSources({ pane: mount, api: { remove: async (id) => { removed.push(id); } }, host: {
        sources: async () => SOURCES, sourceSnapshot: () => ({ rows: SOURCES, problem: 'Not all of it is in use.', unusable }),
        catalog: async () => CATALOG, installedSkills: () => [], reloadAll: async () => {}, toast: () => {} } });
    try {
        await view.show({});
        const row = mount.querySelector('[data-source-row="#list"]');
        assert.equal(row.querySelector('strong').textContent, 'Saved list of sources');
        assert.equal(row.querySelector('.skills-source-about').textContent, 'It is &lt;not&gt; a list.');  // the stub keeps it escaped
        assert.deepEqual(['strong', '.skills-source-about'].map((part) => row.querySelector(part).hasAttribute('data-i18n-authored')), [false, true],
            'the list is named by the program; the reason quotes what was saved');
        const [remove, ...others] = row.querySelectorAll('button');
        assert.equal(others.length, 0, 'nothing else can be done with it');
        assert.equal(remove.textContent, 'Use defaults…', 'the whole list goes back, no one source is removed');
        const pending = mount.fire('click', { target: remove });
        await new Promise((resolve) => setTimeout(resolve, 0));
        const ok = document.body.querySelector('[data-confirm-ok]');
        assert.match(ok.closest('[role="dialog"]').textContent, /default sources come back, and what the saved list says now is deleted/);
        assert.match(ok.closest('[role="dialog"]').textContent, /Go back to the default sources\?/);
        await ok.closest('[role="dialog"]').parentElement.fire('click', { target: ok });
        await pending;
        assert.deepEqual(removed, ['#list']);
    } finally {
        view.destroy();
    }
});

// Where each footer door leads (#4373 item 8): Made here and the skills folder's own page stay in Extensions (the
// chevron), Permissions and checks leaves for Settings (↗).
test("Sources' footer doors say where each leads: two stay in Extensions, Permissions leaves", async (t) => {
    const { mount } = setup(t);
    const view = createSkillSources({ pane: mount, host: { sources: async () => SOURCES, sourceSnapshot: () => ({ rows: SOURCES }),
        catalog: async () => CATALOG, installedSkills: () => [] } });
    await view.show({});
    const kind = (action) => {
        const sign = mount.querySelector(`[data-source-action="${action}"]`).querySelector('.ui-door-sign');
        return sign ? (sign.hasAttribute('data-out') ? 'out' : 'in') : 'none';
    };
    assert.deepEqual(['made_here', 'auto_grant', 'skill_sources'].map(kind), ['in', 'out', 'in']);
    view.destroy();
});

test('Sources translates its Made here sentence on language and dictionary changes without replacing its doors', async (t) => {
    const { mount, document, window } = setup(t);
    document.documentElement = new NodeStub('html');
    // Exercise the actual i18n event; the DOM stub does not model the static chrome overlay.
    document.createTreeWalker = () => ({ nextNode: () => null });
    const english = { language: 'en', english: true, entries: {} };
    const unknown = 'Skills made on this computer don’t come from a source.';
    const counted = 'Skills made on this computer ({n}) don’t come from a source.';
    const french = { language: 'fr', revision: 1, entries: {
        [unknown]: { text: 'Les compétences locales ne viennent pas d’une source.' },
        [counted]: { text: 'Les compétences locales ({n}) ne viennent pas d’une source.' },
    } };
    let installed = null;
    const view = createSkillSources({ pane: mount, host: { sources: async () => [], sourceSnapshot: () => ({ rows: [] }), catalog: async () => null,
        installedSkills: () => installed } });
    try {
        await view.show();
        const copy = mount.querySelector('[data-source-made-copy]');
        const actions = ['made_here', 'auto_grant', 'skill_sources'];
        const door = (action) => mount.querySelector(`[data-source-action="${action}"]`);
        const doors = actions.map(door);
        doors[0].focus();
        const check = (words) => {
            assert.equal(mount.querySelector('[data-source-made-copy]'), copy);
            assert.equal(copy.textContent, words);
            actions.forEach((action, i) => assert.equal(door(action), doors[i]));
            assert.equal(document.activeElement, doors[0]);
        };
        check(unknown);
        applyPayload(french);
        check(french.entries[unknown].text);

        installed = [{ source: 'external' }];
        await view.show();
        check('Les compétences locales (1) ne viennent pas d’une source.');
        const addSource = door('add');
        applyPayload({ ...french, revision: 2, entries: { ...french.entries,
            [counted]: { text: 'Compétences créées ici : {n}, sans source.' },
        } });
        check('Compétences créées ici : 1, sans source.');
        assert.equal(door('add'), addSource, 'a dictionary update does not redraw the source rows');
        applyPayload(english);
        check(counted.replace('{n}', '1'));
    } finally {
        view.destroy();
        applyPayload(english);
    }
    assert.equal(window.events.get('ouro:language-changed')?.length, 0, 'destroy removes the window listener');
});

test('the official hub row carries the Official glyph; the folder row says Folder; counts come from the catalog', (t) => {
    t.mock.timers.enable({ apis: ['Date'], now: FIXTURE_NOW });
    const official = renderSourceRow(source('ouroboros'), { items: items('ouroboros'), health: health('ouroboros') });
    assert.match(official, /<strong data-i18n-authored>Ouroboros<\/strong><button type="button" class="skills-mark ui-hit-area"/);
    assert.match(official, /data-official-mark data-official-source="ouroboros"/, 'the row\'s mark is bound to the row itself');
    assert.match(text(official), /github\.com\/razzant\/OuroborosHub at main · 4 skills · read 12 min ago/);
    assert.match(text(official), /The Ouroboros project’s own skills, marked Official by its maintainer\./);
    const community = renderSourceRow(source('ouroboros-community'), { items: items('ouroboros-community'), health: health('ouroboros-community') });
    assert.doesNotMatch(community, /data-official-mark/);
    assert.match(text(community), /4 skills by 4 authors/);
    const folder = renderSourceRow(source('my-folder'), { items: items('my-folder'), health: health('my-folder') });
    assert.match(folder, /data-tone="neutral">Folder</);
    assert.match(text(folder), /~\/ouroboros-skills · 1 skill/);
});

test('a repository row says the revision it follows or the commit it stays at, and its folder', () => {
    const row = { id: 'team', name: 'Team', kind: 'git', trust: 'review', confirmed: true, url: 'ssh://git@git.example.org/team/skills.git' };
    assert.match(text(renderSourceRow(row)), /ssh:\/\/git@git\.example\.org\/team\/skills\.git · not read yet$/);
    assert.match(text(renderSourceRow({ ...row, ref: 'v1.2', path: 'skills/team' })), /team\/skills\.git at v1\.2 · folder skills\/team · not read yet$/);
    assert.match(text(renderSourceRow({ ...row, commit: 'ab'.repeat(20) })), /team\/skills\.git at commit abababa · not read yet$/);
    const folder = text(renderSourceRow(source('my-folder')));
    assert.match(folder, /~\/ouroboros-skills · /);
    assert.doesNotMatch(folder, / at |folder ~/, 'a folder on this computer is only its path');
});

test('what a source could not offer is a warning count that opens to the exact reasons', () => {
    const problems = ['.agents/skills/alpha: not offered, skills/alpha already offers the name \'alpha\'', 'entries/x.json: entry schema_version must be 2'];
    const html = renderSourceRow(source('ouroboros-community'), { health: { ...health('ouroboros-community'), problems } });
    assert.match(html, /<details class="skills-source-problems"><summary><span class="ui-status skills-status" data-tone="warn">/);
    assert.match(text(html), /2 problems \.agents\/skills\/alpha: not offered, skills\/alpha already offers the name &#39;alpha&#39;\s*entries\/x\.json/);
    assert.doesNotMatch(renderSourceRow(source('ouroboros-community'), { health: health('ouroboros-community') }), /skills-source-problems/);
});

test('a row a build supplied says so; it keeps its trust value and ⋯ like any other', () => {
    const managed = renderSourceRow({ ...source('ouroboros'), managed: true });
    assert.match(managed, /data-tone="neutral">Set by your organization</);
    assert.match(managed, /data-source-action="trust"/);
    // Its More is the shell's one ⋯, its name also its tooltip (owner decision 27.11.2026), read from the drawn button.
    const shown = drawn(managed);
    assert.deepEqual(moreTriggerFaults(shown), []);
    const more = shown.querySelector('[data-source-menu="ouroboros"]');
    assert.ok(more.className.includes('skills-card-menu-trigger') && /^More actions for /.test(more.getAttribute('aria-label')));
    assert.deepEqual([more.getAttribute('aria-haspopup'), more.getAttribute('aria-expanded')], ['menu', 'false'], 'it opens a menu, drawn shut');
    assert.ok(SOURCES.every((row) => !row.managed), 'an owner’s own list has no such row');
    assert.doesNotMatch(renderSourceRow(source('ouroboros')), /Set by your organization/);
});

test('trust is a setting on the right, marked suggested until the owner confirms the hub rows', () => {
    const suggested = renderSourceRow(source('ouroboros'), {});
    assert.match(suggested, /class="[^"]*skills-trust-value is-suggested[^"]*" data-source-action="trust" data-source-id="ouroboros"[^>]*>Installs without review \(suggested\)<span class="ui-door-sign" aria-hidden="true"><svg /);
    const confirmed = renderSourceRow(source('clawhub'), {});
    assert.match(confirmed, /class="[^"]*skills-trust-value[^"]*" data-source-action="trust"[^>]*>Reviews each skill<span class="ui-door-sign" aria-hidden="true"><svg /);
    assert.deepEqual(unconfirmedHubRows(SOURCES).map((row) => row.id), ['ouroboros', 'ouroboros-community']);
    assert.deepEqual(unconfirmedHubRows(SOURCES.map((row) => ({ ...row, confirmed: true }))), []);
});

test('health is a status sentence: read, reading, couldn’t be read with Try again, registry on demand', (t) => {
    t.mock.timers.enable({ apis: ['Date'], now: FIXTURE_NOW });
    const ago = (ms) => new Date(Date.now() - ms).toISOString();
    assert.match(text(sourceHealthHtml(source('ouroboros'), { state: 'ready', last_read_at: ago(120_000) })), /^read 2 min ago$/);
    assert.match(sourceHealthHtml(source('ouroboros'), { state: 'reading' }), /data-work/);
    assert.equal(text(sourceHealthHtml(source('ouroboros'), { state: 'ready', last_read_at: ago(3_600_000 * 3), refreshing: true })),
        'reading… (list from 3 h ago)', 'a refresh in flight keeps the age of the list shown');
    // The host keeps the last list when a fetch fails: state ready, the failure in `error`.
    const failed = sourceHealthHtml(source('ouroboros-community'), health('ouroboros-community'));
    assert.match(failed, /data-tone="warn"/);
    assert.match(text(failed), /couldn’t be read: GitHub didn&#39;t answer \(timed out after 60 s\) — showing the list from 2 h ago Try again/);
    assert.match(failed, /data-source-action="refresh" data-source-id="ouroboros-community"/);
    // That list's age follows the clock: a day after the read it says yesterday, three days after, 3 days ago.
    t.mock.timers.setTime(Date.parse('2026-10-18T13:00:00Z'));
    assert.match(text(sourceHealthHtml(source('ouroboros-community'), health('ouroboros-community'))), /— showing the list from yesterday Try again$/);
    t.mock.timers.setTime(Date.parse('2026-10-20T13:00:00Z'));
    assert.match(text(sourceHealthHtml(source('ouroboros-community'), health('ouroboros-community'))), /— showing the list from 3 days ago Try again$/);
    const never = sourceHealthHtml(source('ouroboros'), { state: 'error', error: 'repository not found' });
    assert.equal(text(never), 'couldn’t be read: repository not found Try again', 'no list was ever read: no age is claimed');
    assert.equal(text(sourceHealthHtml(source('clawhub'), { state: 'search' })), 'read when chosen or searched');
    assert.equal(text(sourceHealthHtml(source('ouroboros'), null)), 'not read yet');
    assert.equal(sourceHealthHtml(source('builtin'), { state: 'ready' }), '', 'built-in skills ship with the app: nothing is read');
});

test('a count is a fact of a list read for this source: never 0 from an unread one, and "count not read" said once', (t) => {
    t.mock.timers.enable({ apis: ['Date'], now: FIXTURE_NOW });
    // The Sources list says the folder was read, but no catalogue read has answered for it here: its count is unknown.
    const own = text(renderSourceRow(source('my-folder')));
    assert.match(own, /~\/ouroboros-skills · count not read · read 10 min ago$/);
    assert.doesNotMatch(own, /\d+ skills?/, 'a ready source without its own list is never 0');
    // Its catalogue read answered, empty: 0 is a fact; answered with one, 1.
    assert.match(text(renderSourceRow(source('my-folder'), { items: [], health: health('my-folder') })), /~\/ouroboros-skills · 0 skills · read 10 min ago$/);
    assert.match(text(renderSourceRow(source('my-folder'), { items: items('my-folder'), health: health('my-folder') })), /· 1 skill · read/);
    // A health sentence that already says the list is unread is the one thing said: no count, no second "not read".
    const unread = renderSourceRow({ ...source('ouroboros'), state: 'reading', last_read_at: '' });
    assert.doesNotMatch(text(unread), /skills ·|count not read/);
    assert.match(unread, /data-work/);
    const failed = text(renderSourceRow(source('ouroboros'), { items: [], health: { state: 'error', error: 'repository not found' } }));
    assert.match(failed, /couldn’t be read: repository not found Try again$/);
    assert.doesNotMatch(failed, /skills ·|count not read|0 skills/);
    assert.match(text(renderSourceRow(source('ouroboros'))), /· count not read · read 12 min ago$/);
    assert.doesNotMatch(text(renderSourceRow({ ...source('ouroboros'), state: undefined })), /count not read/, '"not read yet" says it');
    // A list kept behind a failed refresh keeps its count, beside the age it is from.
    assert.match(text(renderSourceRow(source('ouroboros-community'), { items: items('ouroboros-community'), health: health('ouroboros-community') })),
        /4 skills by 4 authors · couldn’t be read: .* — showing the list from 2 h ago Try again$/);
    // A source searched on demand has no total.
    assert.doesNotMatch(text(renderSourceRow(source('clawhub'), { items: [], health: health('clawhub') })), /skills ·|count not read/);
});

test('Built in counts the built-in skills installed here, never the catalogue\'s offer; unread, its count is not read', () => {
    const builtin = (options) => text(renderSourceRow(source('builtin'), options));
    assert.match(builtin({ items: items('builtin'), health: health('builtin'), installed: 11 }), /11 installed$/);
    assert.doesNotMatch(builtin({ items: items('builtin'), health: health('builtin'), installed: 11 }), /\d+ skills?|count not read| read /);
    assert.match(builtin({ installed: 0 }), /0 installed$/, 'none installed is a fact too');
    assert.match(builtin({ items: items('builtin'), health: health('builtin') }), /count not read$/);
    assert.doesNotMatch(builtin({ items: items('builtin'), health: health('builtin') }), /\d+ skills?|not read yet| read \d/);
});

test('Sources counts each row from its own read list and Built in from the whole installed list, as reads arrive', async (t) => {
    t.mock.timers.enable({ apis: ['Date'], now: FIXTURE_NOW });
    const { mount } = setup(t);
    orderedText(t);  // an address stands in its own element before the words beside it
    let catalog = async () => { throw new Error('no answer'); };
    let installed = null;
    const view = createSkillSources({ pane: mount, host: { sources: async () => SOURCES, sourceSnapshot: () => ({ rows: SOURCES }),
        catalog: () => catalog(), installedSkills: () => installed } });
    const facts = (id) => mount.querySelector(`[data-source-row="${id}"]`).querySelector('.skills-source-facts').textContent.replace(/\s+/g, ' ').trim();
    try {
        await view.show({});
        // The catalogue read failed: no row is 0; each says once that its count is not read, or its read failure says it.
        for (const id of ['builtin', 'ouroboros', 'ouroboros-community', 'my-folder']) assert.doesNotMatch(facts(id), /\d+ skills?|installed/, id);
        for (const id of ['builtin', 'ouroboros', 'my-folder']) assert.equal(facts(id).match(/count not read/g)?.length, 1, id);
        assert.match(facts('ouroboros-community'), /^github\.com\/razzant\/OuroborosHub at main · couldn’t be read: GitHub didn/);
        assert.doesNotMatch(facts('ouroboros-community'), /count not read/);
        // The installed list arrives: Built in counts its built-in rows (a queued install is not one yet), and the footer
        // its skills made here; only those words change, so every row and its ⋯ (an open menu's anchor) stay mounted.
        const mounted = (selector) => [...mount.querySelectorAll(selector)];
        const rows = mounted('[data-source-row]'), triggers = mounted('[data-source-menu]');
        const same = (selector, nodes) => mounted(selector).length === nodes.length && mounted(selector).every((node, i) => node === nodes[i]);
        installed = [{ name: 'telegram', source: 'native' }, { name: 'mine', source: 'external' },
            { name: 'calendar', source: 'native', lifecycle_virtual: true }];
        view.repaintInstalledCounts();
        assert.equal(facts('builtin'), '1 installed');
        assert.equal(mount.querySelector('[data-source-made-copy]').textContent, 'Skills made on this computer (1) don’t come from a source.');
        assert.ok(rows.length && same('[data-source-row]', rows) && same('[data-source-menu]', triggers), 'no row or ⋯ is drawn again');
        // The catalogue answers: each other row counts its own list, an empty one 0; Built in keeps the installed count.
        const answered = { ...CATALOG, items: CATALOG.items.filter((item) => item.source_id !== 'my-folder') };
        catalog = async () => answered;
        await view.show({});
        assert.match(facts('ouroboros'), /at main · 4 skills · read 12 min ago$/);
        assert.match(facts('my-folder'), /0 skills · read 10 min ago$/);
        assert.equal(facts('builtin'), '1 installed');
    } finally {
        view.destroy();
    }
});

test('the first-start question names a count only from each hub row\'s own read list, never 0 from an unread one', async (t) => {
    const { mount, document } = setup(t);
    let catalog = async () => { throw new Error('no answer'); };
    const view = createSkillSources({ pane: mount, host: { sources: async () => SOURCES, sourceSnapshot: () => ({ rows: SOURCES }),
        catalog: () => catalog(), installedSkills: () => [] } });
    const abouts = () => document.body.querySelectorAll('.skills-first-about').map((node) => node.textContent);
    const later = () => document.body.querySelector('.ui-modal-backdrop').fire('click', { target: document.body.querySelector('[data-dialog-cancel]') });
    try {
        // The catalogue read failed: the question says what each hub offers without a number.
        let asked = view.confirmFirstStart();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(abouts(), ['Skills marked Official by the maintainer', 'Skills shared by other people']);
        await later();
        await asked;
        // It answered: each row counts its own list.
        catalog = async () => CATALOG;
        asked = view.confirmFirstStart();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(abouts(), [`${items('ouroboros').length} skills marked Official by the maintainer`,
            `${items('ouroboros-community').length} skills shared by other people`]);
        await later();
        await asked;
        // Counts that differ (the fixture lists four in each): the official hub's four never stand for the community's
        // list, which read empty says 0 and still reading says no number. A fresh view asks each, as at a first start.
        const official = items('ouroboros');
        assert.equal(official.length, 4);
        for (const [community, about] of [
            [{ id: 'ouroboros-community', state: 'ready', last_read_at: health('ouroboros-community').last_read_at }, '0 skills shared by other people'],
            [{ id: 'ouroboros-community', state: 'reading' }, 'Skills shared by other people'],
        ]) {
            const read = { ...CATALOG, sources: [health('ouroboros'), community], items: official };
            const fresh = createSkillSources({ pane: mount, host: { sources: async () => SOURCES, sourceSnapshot: () => ({ rows: SOURCES }),
                catalog: async () => read, installedSkills: () => [] } });
            try {
                asked = fresh.confirmFirstStart();
                await new Promise((resolve) => setTimeout(resolve, 0));
                assert.deepEqual(abouts(), ['4 skills marked Official by the maintainer', about], community.state);
                await later();
                await asked;
            } finally {
                fresh.destroy();
            }
        }
    } finally {
        view.destroy();
    }
});

test('Add a source is one layer for both its steps: Back cancels it from either', async (t) => {
    const layers = shellStack(t);
    const { document } = setup(t);
    const dialog = () => document.body.querySelector('[role="dialog"]');
    for (const step of [1, 2]) {
        const answer = openAddSourceDialog({ api: { probe: async () => ({ found: ['notes', 'plans'], suggested_name: 'Team skills' }),
            add: () => assert.fail('Back adds nothing') } });
        if (step === 2) {
            const typed = { address: 'https://example.com/skills.git', revision: '', subfolder: '' };
            for (const [name, value] of Object.entries(typed)) dialog().querySelector(`[data-source-${name}]`).value = value;
            await dialog().querySelector('[data-add-check]').fire('click');
            assert.ok(dialog().querySelector('[data-add-ok]'), 'the second step is drawn in the same dialog');
        }
        assert.deepEqual([layers.size(), layers.get(layers.top())?.el === dialog()], [1, true], `step ${step}`);
        layers.back('host-back');
        assert.deepEqual([await answer, dialog(), layers.size()], [null, null, 0], `step ${step}`);
    }
});

test('the trust cards say what each choice costs: review sends files to review models, trust hands out keys', () => {
    const [review, trusted] = trustChoices();
    assert.equal(review.label, 'Review each skill before it runs');
    assert.match(review.detail, /A review sends the skill’s files to your review models\./);
    assert.equal(trusted.label, 'Trust this source — install without review');
    assert.match(trusted.detail, /While automatic keys are on, they get the keys they ask for\./);
    const html = choiceCardsHtml(trustChoices(), 'review', { label: 'Trust' });
    assert.match(html, /role="radiogroup" aria-label="Trust"/);
    assert.match(html, /class="chat-quiz-option chosen" role="radio" aria-checked="true" tabindex="0" data-choice="review"/);
    assert.match(html, /class="chat-quiz-option" role="radio" aria-checked="false" tabindex="-1" data-choice="trusted"/);
});

test('a source’s name, address, branch and read error stand as written; the row’s own words are asked for', (t) => {
    const page = overlayPage(t);
    const quill = { id: 'q', kind: 'git', name: 'Settings', url: 'https://github.com/quill/skills', ref: 'quill-branch', path: 'quill/dir', trust: 'trusted' };
    const root = page.draw(renderSourceRow(quill, { items: [], health: { state: 'error', error: 'quill did not answer' } })
        + renderSourceRow({ ...quill, name: 'Quill', confirmed: false }, { items: [], health: { state: 'ready', problems: ['quill/x has no SKILL.md'] } })
        + firstStartTrustHtml([{ id: 'q', name: 'Settings', trust: 'review' }]) + choiceCardsHtml(trustChoices('Quill'), 'review')
        + `<p data-view>${sourceViewSentence({ revision: 'quill-branch', subfolder: 'quill/dir' }, 'f'.repeat(40))}</p>`);
    assert.deepEqual(root.querySelectorAll('.skills-source-main').map((node) => node.querySelector('strong').textContent), ['Settings', 'Quill'], 'a source may be called Settings');
    assert.equal(root.querySelector('.skills-first-name').querySelector('strong').textContent, 'Settings');
    assert.equal(root.querySelector('[data-view]').textContent, 'Follows quill-branch (now at fffffff), reading the folder quill/dir.');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['More actions for {source}', '{source}: {setting}. Change', 'Installs without review', 'couldn’t be read: {error}', 'How skills from {source} install',
        'Trust {source} — install without review', 'Follows {revision} (now at {commit}), reading the folder {folder}.', 'A git repository with skills.']) assert.ok(asked.includes(key), `${key} is asked for`);
});
