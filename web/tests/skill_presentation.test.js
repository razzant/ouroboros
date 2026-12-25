// Words shared by every Skills surface: ages, versions, popularity (unknown is
// said, never 0), who lines, trust sentences, permissions and the Official promise.
import assert from 'node:assert/strict';
import test from 'node:test';

import { overlayPage } from './helpers/overlay_page.js';

import {
    catalogNeedsText, catalogWhoHtml, chipHtml, connectsText, declaredPermissionWords, factsText, officialMarkHtml, officialPromise, permissionWords, popularityText, relativeAge,
    publicationDisclosure, quotingWords, repositoryName, routeExternalLink, skillDoorNameHtml, sourceAboutText, sourceAddressText, statusHtml, trayHtml, trustSentence, trustValueText, versionText,
} from '../modules/skill_presentation.js';
import { doorSignHtml, fluentIcon } from '../modules/page_icons.js';
import { renderSubmissionHistory } from '../modules/utils.js';

const NOW = Date.parse('2026-10-17T15:00:00Z');

test('a door name joins its sign to its last character, a whole grapheme, in one run that does not break', () => {
    // é written as e and a combining acute: the run takes both, so the sign never stands apart from the letter it follows.
    // The sign is the shared drawn chevron (the skill's sheet opens over this page), never a typed ›.
    assert.equal(skillDoorNameHtml({ name: 'Cafe\u0301' }), '<span data-i18n-authored>Caf</span><span class="ui-door-end">'
        + `<span data-i18n-authored>e\u0301</span>${doorSignHtml()}</span>`);
    assert.equal(skillDoorNameHtml({ name: 'x', title: '<b>' }), '<span data-i18n-authored>&lt;b</span><span class="ui-door-end">'
        + `<span data-i18n-authored>&gt;</span>${doorSignHtml()}</span>`, 'the title, escaped');
    assert.match(doorSignHtml(), /^<span class="ui-door-sign" aria-hidden="true"><svg [^>]*data-glyph="fluent"/);
});

test('ages read as people say them', () => {
    assert.equal(relativeAge(NOW - 30_000, NOW), 'just now');
    assert.equal(relativeAge(NOW - 12 * 60_000, NOW), '12 min ago');
    assert.equal(relativeAge(NOW - 5 * 3600_000, NOW), '5 h ago');
    assert.equal(relativeAge(NOW - 3 * 86400_000, NOW), '3 days ago');
    assert.equal(relativeAge(NOW - 49 * 86400_000, NOW), '7 weeks ago');
    assert.equal(relativeAge(NOW - 120 * 86400_000, NOW), '4 months ago');
    assert.equal(relativeAge('', NOW), '');
    assert.equal(relativeAge('not a date', NOW), '');
});

test('version labels are opaque and never double-prefixed', () => {
    assert.equal(versionText('0.3.2'), 'v0.3.2');
    assert.equal(versionText('v1.0'), 'v1.0');
    assert.equal(versionText(''), '');
});

test('popularity: one number with its noun; counted zero, uncounted and unknown are different words', () => {
    assert.equal(popularityText({ signals: { votes: 25 } }), '▲ 25 votes');
    assert.equal(popularityText({ signals: { votes: 1 } }), '▲ 1 vote');
    assert.equal(popularityText({ signals: { votes: 0 } }), 'No votes yet');
    assert.equal(popularityText({ signals: { comments: 3 } }), 'Votes not counted yet');
    assert.equal(popularityText({ signals: null }), 'No data');
    assert.equal(popularityText({ source_id: 'builtin', signals: null }), '', 'built-ins have no discussion to count');
    // A registry hit carries the registry's own counts (stars, downloads), never votes.
    assert.equal(popularityText({ signals: null, registry_stats: { stars: 429, downloads: 171800, comments: 6, installs: 6520 } }), '★ 429 · 171.8k downloads · 6 comments');
    assert.equal(popularityText({ signals: null, registry_stats: { stars: 0, downloads: 887 } }), 'No stars yet · 887 downloads');
    assert.equal(popularityText({ signals: null, registry_stats: {} }), 'No data', 'a registry hit without counts is unknown');
    assert.equal(popularityText({ signals: { stars: 4 } }), 'Votes not counted yet', 'signals carry votes; stars there are not a vote count');
    assert.equal(factsText({ signals: { votes: 20 }, needs_keys: ['A', 'B'] }), '▲ 20 votes · 2 key fields');
    assert.equal(factsText({ signals: { votes: 2 }, needs_keys: ['A'] }), '▲ 2 votes · 1 key field');
});

test('keys: the catalog\'s words say what a skill needs; only where it says nothing are the settings it reads counted, as fields', () => {
    const reads = { signals: { votes: 2 }, needs_keys: ['A', 'B'] };
    // `needs_keys` is what the skill reads, required or not: counted, never called a need.
    for (const silent of [{}, { needs: null }, { needs: undefined }, { needs: 7 }]) assert.equal(factsText({ ...reads, ...silent }), '▲ 2 votes · 2 key fields');
    // The catalog spoke (`""`, blank included, says none): no count, whatever the skill reads; its words are drawn beside the line.
    for (const needs of ['', ' ', 'Needs a Gemini API key', 'Your own bot works; a second token is optional']) assert.equal(factsText({ ...reads, needs }), '▲ 2 votes');
    assert.equal(catalogNeedsText({ needs: ' Needs a Gemini API key ' }), 'Needs a Gemini API key');
    for (const none of [undefined, {}, { needs: null }, { needs: '' }, { needs: ' ' }, { needs: 7 }]) assert.equal(catalogNeedsText(none), '', JSON.stringify(none));
    assert.equal(factsText({ source_id: 'builtin', needs_keys: ['A'] }), '1 key field', 'a built-in has no popularity to say first');
});

test('the who line names source, author, the author repository and the update age', () => {
    // A pointer entry's `author_repo` is the author's repository; `repo_url` is the source's own and stays out of the line.
    const html = catalogWhoHtml({ source_name: 'Ouroboros Community', owner: 'l1nkberry', repo_url: 'https://github.com/razzant/OuroborosHub',
        author_repo: 'https://github.com/CrossRead/scholion', updated_at: new Date(Date.now() - 2 * 86400_000).toISOString() });
    assert.equal(html, '<span data-i18n-authored>Ouroboros Community</span> · by l1nkberry · '
        + '<a class="skills-link" href="https://github.com/CrossRead/scholion" target="_blank" rel="noopener noreferrer" data-skill-external data-i18n-authored>CrossRead/scholion '
        + `<span class="external-link-mark" aria-hidden="true">${fluentIcon('arrow-up-right', 14, 'regular')}</span></a> · updated 2 days ago`);
    assert.equal(catalogWhoHtml({ source_name: 'Ouroboros', owner: 'razzant', repo_url: 'https://github.com/razzant/OuroborosHub' }), '<span data-i18n-authored>Ouroboros</span> · by razzant',
        'a hosted entry has no author repository; no date is said when the host gives none');
    assert.equal(catalogWhoHtml({ source_name: 'Ouroboros', owner: '' }), '<span data-i18n-authored>Ouroboros</span>', 'an unknown author is omitted, never «by unknown»');
    assert.equal(catalogWhoHtml({ source_id: 'builtin' }), 'Comes with the app · updates with Ouroboros');
    assert.doesNotMatch(catalogWhoHtml({ source_name: 'X', author_repo: 'javascript:alert(1)' }), /href/);
});

test('publication history marks only valid external receipt links and keeps the other facts', () => {
    const receipt = { version: '1.0', pr_number: 123, pr_url: 'https://example.com/pull/123', local_differs: true };
    const mark = `<span class="external-link-mark" aria-hidden="true">${fluentIcon('arrow-up-right', 14, 'regular')}</span>`;
    assert.equal(renderSubmissionHistory(receipt), 'Submitted v1.0 · <a href="https://example.com/pull/123" target="_blank" rel="noopener noreferrer" data-skill-external>PR #123 '
        + `${mark}</a> · Local files differ from the submitted copy`);
    assert.equal(renderSubmissionHistory({ ...receipt, pr_url: 'javascript:alert(1)' }),
        'Submitted v1.0 · PR #123 · Local files differ from the submitted copy');
});

test('the consequence of Install is the source\'s setting as it was read, said only while it holds; an unconfirmed one is the suggested one', () => {
    const hub = { name: 'Ouroboros', trust: 'trusted' };
    const community = { name: 'Ouroboros Community', trust: 'review' };
    // Every sentence is conditional: the host reads the source again when Install is pressed and installs by that.
    assert.equal(trustSentence({ ...hub, confirmed: true }), 'Installs without review while you trust Ouroboros');
    assert.equal(trustSentence({ ...community, confirmed: true }), 'Reviewed before it runs while that is the setting for Ouroboros Community');
    // The host installs by the row's trust whether or not the owner confirmed it (a new install's hub rows).
    assert.equal(trustSentence({ ...hub, confirmed: false }), 'Installs without review while that is the suggested setting for Ouroboros');
    assert.equal(trustSentence({ ...community, confirmed: false }), 'Reviewed before it runs while that is the suggested setting for Ouroboros Community');
    // «You trust» is the owner's confirmed choice: an entry whose source row is not in its catalog claims none.
    assert.equal(trustSentence(hub), 'Installs without review while that is the setting for Ouroboros');
    assert.equal(trustSentence(community), 'Reviewed before it runs while that is the setting for Ouroboros Community');
    assert.equal(trustSentence({ trust: 'trusted', confirmed: true }), 'Installs without review while you trust its source');
    // Where a skill comes from is not how it is reviewed: the built-in source installs by its own setting.
    assert.equal(trustSentence({ kind: 'builtin', name: 'Built in', trust: 'review', confirmed: true }), 'Reviewed before it runs while that is the setting for Built in');
    assert.equal(trustSentence({ kind: 'builtin', name: 'Built in', trust: 'trusted', confirmed: true }), 'Installs without review while you trust Built in');
    // No trust fact, no promise of a review or of its absence.
    for (const unknown of [null, {}, { name: 'Ouroboros', trust: 'unexpected', confirmed: true }]) {
        assert.equal(trustSentence(unknown), 'Its source’s setting decides the review');
        assert.equal(trustSentence(unknown, { detail: true }), 'Whether Ouroboros reviews it before it runs is its source’s setting in Sources.');
    }
    // The sheet has room to say «the X source»: the product and a source can share the name Ouroboros.
    assert.equal(trustSentence({ ...hub, confirmed: true }, { detail: true }), 'Installs without review while you trust the Ouroboros source.');
    assert.equal(trustSentence({ ...hub, confirmed: false }, { detail: true }), 'Installs without review while that is the suggested setting for the Ouroboros source.');
    assert.equal(trustSentence({ ...community, confirmed: true }, { detail: true }),
        'Ouroboros reviews it on this computer before it runs while that is the setting for the Ouroboros Community source. You can skip the review.');
    assert.equal(trustSentence({ ...community, confirmed: false }, { detail: true }),
        'Ouroboros reviews it on this computer before it runs while that is the suggested setting for the Ouroboros Community source. You can skip the review.');
    assert.equal(trustSentence({ trust: 'review' }, { detail: true }), 'Ouroboros reviews it on this computer before it runs while that is the setting for its source. You can skip the review.');
    // None of them is a bare promise of what a later press does.
    for (const policy of [hub, community].flatMap((row) => [true, false, undefined].map((confirmed) => ({ ...row, confirmed })))) {
        for (const detail of [false, true]) assert.match(trustSentence(policy, { detail }), / while /);
    }
    assert.equal(trustValueText({ trust: 'trusted' }), 'Installs without review');
    assert.equal(trustValueText({ trust: 'review' }), 'Reviews each skill');
    assert.match(sourceAboutText({ kind: 'hub', part: 'official' }), /marked Official by its maintainer/);
    assert.match(sourceAboutText({ kind: 'registry' }), /they appear when you search/);
});

test('the Official promise vouches for the version; how a new install goes is said only of the source the mark is bound to, while its setting holds', () => {
    const lead = 'Official — the maintainer of Ouroboros vouches for this exact version.';
    const hub = { name: 'Ouroboros', url: 'https://github.com/razzant/OuroborosHub', trust: 'trusted', confirmed: true };
    const from = 'It comes from the Ouroboros source (github.com/razzant/OuroborosHub).';
    assert.equal(officialPromise(hub), `${lead} ${from} A new install skips the review while you trust the Ouroboros source.`);
    assert.equal(officialPromise({ ...hub, trust: 'review' }), `${lead} ${from} A new install is still reviewed while that is the setting for the Ouroboros source.`);
    // An unconfirmed row still decides the install: its setting is said, as the suggested one.
    assert.equal(officialPromise({ ...hub, confirmed: false }), `${lead} ${from} A new install skips the review while that is the suggested setting for the Ouroboros source.`);
    assert.equal(officialPromise({ ...hub, trust: 'review', confirmed: false }),
        `${lead} ${from} A new install is still reviewed while that is the suggested setting for the Ouroboros source.`);
    assert.equal(officialPromise({ name: 'Built in', trust: 'trusted', confirmed: true }),
        `${lead} It comes from the Built in source. A new install skips the review while you trust the Built in source.`);
    // No row of its own: no claim of the owner's choice. No name: none invented.
    assert.equal(officialPromise({ name: 'Ouroboros', trust: 'trusted' }),
        `${lead} It comes from the Ouroboros source. A new install skips the review while that is the setting for the Ouroboros source.`);
    assert.equal(officialPromise({ trust: 'review', confirmed: true }),
        `${lead} It comes from its source. A new install is still reviewed while that is the setting for its source.`);
    // The sentence is about a new install while the setting holds, never about a copy installed earlier under
    // another setting, and never a bare promise of what a later press does.
    for (const promise of [true, false, undefined].flatMap((confirmed) => ['trusted', 'review'].map((trust) => officialPromise({ ...hub, trust, confirmed })))) {
        assert.match(promise, /A new install (skips the review|is still reviewed) while /);
        assert.doesNotMatch(promise, /it installs without review|still reviews it|because you chose/);
    }
    // An unbound mark, or a source whose setting is unknown, borrows no source and promises nothing.
    for (const unbound of [null, { name: 'Ouroboros' }, { name: 'Ouroboros', trust: 'unexpected' }]) {
        assert.equal(officialPromise(unbound), `${lead} The mark doesn’t decide the review: a new install follows its source’s setting in Sources.`);
    }
    assert.match(officialMarkHtml(), /^<button type="button" class="skills-mark ui-hit-area" data-mark="official" data-official-mark aria-haspopup="dialog">/);
    assert.match(officialMarkHtml({ control: false }), /^<span class="skills-mark"/);
    assert.match(officialMarkHtml({ sourceId: 'builtin' }), /data-official-source="builtin"/);
    assert.match(officialMarkHtml({ sourceId: 'x"<y' }), /data-official-source="x&quot;&lt;y"/);
});

test('permissions read as plain words, once each', () => {
    assert.deepEqual(permissionWords(['net', 'tool', 'subscribe_event:chat.outbound', 'subscribe_event:chat.typing', 'unknown']),
        ['Internet', 'New tools for Ouroboros', 'Sees app events']);
});

test('declared permissions keep their id when no friendlier word exists, and invent none', () => {
    assert.deepEqual(declaredPermissionWords(['page_module', 'net', 'subscribe_event:chat.typing', 'net', ' page_module ', 'odd:id']),
        ['page_module', 'Internet', 'Sees app events', 'odd:id']);
    // Only a non-empty string is an id: nothing is made of a malformed entry, and a prototype key is an id, not a word.
    assert.deepEqual(declaredPermissionWords(['', ' ', null, undefined, 7, {}, ['net'], 'constructor']), ['constructor']);
    assert.deepEqual(declaredPermissionWords(undefined), []);
    assert.deepEqual(declaredPermissionWords('net'), []);
    // Browse's and the grant dialogs' words are unchanged: an id with no word is left out there.
    assert.deepEqual(permissionWords(['page_module', 'net']), ['Internet']);
});

test('status sentences and trays are markup the page styles, with escaped words', () => {
    // Live work is the shared moving mark (web/modules/status_mark.js) in the sentence's or chip's own ink.
    const moving = '<span class="status-mark" aria-hidden="true" data-shape="moving" data-hue="ink"><i></i><i></i><i></i></span>';
    assert.equal(statusHtml('Installing…', 'muted', { work: true }),
        `<span class="ui-status skills-status" data-tone="muted" data-work>${moving}<span class="skills-status-text">Installing…</span></span>`);
    assert.equal(chipHtml('Reviewing…', 'neutral', { work: true }),
        `<span class="ui-chip skills-chip" data-tone="neutral">${moving}Reviewing…</span>`);
    assert.doesNotMatch(statusHtml('On · v1', 'ok') + chipHtml('On', 'ok'), /status-mark|data-work/, 'at rest a sentence keeps its own dot');
    assert.equal(trayHtml({ sentence: '' }), '');
    assert.match(trayHtml({ sentence: 'One sentence.', note: 'A note.', tone: 'danger' }), /data-tone="danger"[\s\S]*One sentence\.<div class="skills-tray-note">A note\.<\/div>/);
});

test('an external link press goes through the host opener during the gesture', () => {
    const opened = [];
    let prevented = false;
    const link = { getAttribute: () => 'https://github.com/x/y' };
    const event = { target: { closest: (sel) => (sel === 'a[data-skill-external]' ? link : null) }, preventDefault() { prevented = true; } };
    assert.equal(routeExternalLink(event, (url) => { opened.push(url); }), true);
    assert.equal(prevented, true);
    assert.deepEqual(opened, ['https://github.com/x/y']);
    assert.equal(routeExternalLink({ target: { closest: () => null } }), false);
});

test('a source, an author, an address and a quoted message stand as written; the phrase around each is what is asked for', (t) => {
    const page = overlayPage(t);
    const policy = { name: 'Settings', url: 'https://github.com/quill/skills', trust: 'trusted', confirmed: true };
    const said = [trustSentence(policy), trustSentence(policy, { detail: true }), officialPromise(policy), connectsText({ connects: ['Quill Chat'] }),
        quotingWords('Not saved. quill refused it', 'quill refused it'),
        quotingWords(publicationDisclosure(undefined, 'https://github.com/quill/skills.git'), repositoryName('https://github.com/quill/skills.git'), 'repository')];
    assert.equal(said[0], 'Installs without review while you trust Settings', 'a source may be called Settings');
    const root = page.draw(said.map((line) => `<p>${line}</p>`).join('') + `<div>${catalogWhoHtml({ source_name: 'Settings', owner: 'quill',
        author_repo: 'https://github.com/quill/own', updated_at: '2026-10-12T10:00:00Z' })}</div>`);
    assert.deepEqual(root.querySelectorAll('p').map((node) => node.textContent), said, 'each stays as it was said');
    assert.match(root.querySelector('div').textContent, /^Settings · by quill · quill\/own  · updated /);
    assert.equal(sourceAddressText({ url: 'https://github.com/quill/skills', ref: 'main', path: 'team' }), 'github.com/quill/skills at main · folder team');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Installs without review while you trust {source}', 'Installs without review while you trust the {source} source.', 'Connects {services}', 'Not saved. {message}',
        'Everything in the skill\'s folder goes to {repository}; whoever can read that repository can see it.', 'by {owner}', 'updated {n} months ago']) assert.ok(asked.includes(key), `${key} is asked for`);
    // The app's own name for its source is a label, inside a phrase too; the publish task quotes the disclosure to the agent in English.
    trustSentence({ ...policy, name: 'Built in' });
    assert.ok(page.asked().includes('Built in'));
    assert.equal(publicationDisclosure(false), "Everything in the skill's folder becomes public.");
});
