// Search in Settings (docs/DESIGN.md "Settings"): a literal, case-folded match over the words on screen and the words
// they replaced. Every row is found by its name, by an old name and by its key, in English and as a translated
// install shows it; the tabs Settings had still lead somewhere; and the last line hands the words to Ouroboros.
import assert from 'node:assert/strict';
import test from 'node:test';

import '../modules/extensions_sheet.js';
import { resultsHtml, searchEntries, searchSettings } from '../modules/settings_home.js';
import { HAND_WRITTEN, HOME_ROWS, ROWS } from '../modules/settings_rows.js';

const ids = (query, ...rest) => searchSettings(query, ...rest).map((entry) => entry.id);

test('every row is found by its name, an old name and its key; every home row by its name and each alias', () => {
    const entries = searchEntries({ forms: [] });
    for (const row of [...ROWS, ...HAND_WRITTEN]) {
        // A title its page had (`was`) is an old name of every row on that page, as the page's title is one of its words.
        const was = HOME_ROWS.find((home) => home.to === row.page)?.was || [];
        for (const words of [row.name, ...(row.aliases || []), ...(row.keys || []), ...was].filter(Boolean)) {
            assert.ok(ids(words, entries).includes(row.id), `${row.id} by "${words}"`);
            assert.ok(ids(String(words).toUpperCase(), entries).includes(row.id), `${row.id} by "${words}" in capitals`);
        }
        const hit = searchSettings(row.keys?.[0] || row.id, entries).find((entry) => entry.id === row.id);
        assert.deepEqual([hit.to, hit.row], [row.page, row.id], 'a result opens the row\'s page at the row');
    }
    for (const row of HOME_ROWS) {
        for (const words of [row.name, ...(row.was || []), ...row.aliases]) assert.ok(ids(words, entries).includes(row.id), `${row.id} by "${words}"`);
    }
    // The review cap answers to the name Ouroboros's own messages give it and to the name it carried on this page before.
    for (const words of ['Max Review Cycles', 'Paid review rounds for one change']) {
        assert.ok(ids(words, entries).includes('OUROBOROS_REVIEW_MAX_CYCLES'), words);
    }
    assert.deepEqual(ids('', entries), [], 'no words, no results');
    assert.deepEqual(ids('zzz-no-setting-has-this', entries), []);
});

test('the tabs Settings had are aliases, and a row is found by its page\'s title', () => {
    const entries = searchEntries({ forms: [] });
    const dead = { Behavior: 'home:permissions', Advanced: 'home:computer', Secrets: 'home:accounts', Providers: 'home:accounts' };
    for (const [tab, home] of Object.entries(dead)) assert.ok(ids(tab, entries).includes(home), tab);
    // A name the owner replaced still finds what it named, and so does the name that replaced it: the host's page and a
    // row on it by This computer and by Host computer (a page under it keeps its own title), the level by Evolves and by
    // Changes itself.
    assert.equal(HOME_ROWS.find((row) => row.id === 'home:computer').name, 'Host computer');
    for (const name of ['This computer', 'Host computer']) {
        assert.deepEqual(['home:computer', 'computer:about', 'OUROBOROS_TOOL_TIMEOUT_SEC'].filter((id) => ids(name, entries).includes(id)),
            ['home:computer', 'computer:about'], name);
    }
    for (const name of ['Evolves', 'Changes itself']) assert.ok(ids(name, entries).includes('OUROBOROS_CONSCIOUSNESS_AUTONOMY'), name);
    // The wake range reads in minutes (owner 27.11.2026): it is found by the unit too, and still by its names in seconds.
    for (const words of ['minutes', 'Shortest wake interval (s)', 'wake interval']) assert.ok(ids(words, entries).includes('OUROBOROS_BG_WAKEUP'), words);
    // A Costs row lives on a page both lists show: its result opens that page in Settings on its row, like any other
    // row's (its page title is the home row that opens it), with no ↗ and no other place in its name.
    const costs = searchSettings('costs', entries);
    assert.deepEqual(costs.filter((entry) => entry.id === 'TOTAL_BUDGET').map(({ where, to, row, glyph }) => [where, to, row, glyph]),
        [['Costs', 'costs', 'TOTAL_BUDGET', 'wallet']]);
    assert.deepEqual(costs.filter((entry) => entry.id === 'home:costs').map((entry) => entry.to), ['costs']);
    const rowOf = (html, id) => html.split('<button').find((button) => button.includes(`data-settings-result="${id}"`));
    for (const id of ['home:costs', 'TOTAL_BUDGET']) {
        assert.doesNotMatch(rowOf(resultsHtml('costs', costs), id), /data-section-out|aria-label|Dashboard/, id);
    }
    // Extensions is a page of Settings: what lies in it says the way to it on its second line, and leaves for no other place.
    for (const [query, id, where, to] of [['Extensions', 'home:skills', '', 'extensions'], ['Skill settings', 'door:skill', 'Extensions', 'skill'],
        ['Browse', 'door:browse', 'Extensions', 'extensions/browse'], ['sources', 'door:sources', 'Extensions', 'extensions/sources'],
        ['Use MCP servers', 'MCP_ENABLED', 'Extensions › MCP servers', 'tools'], ['Skills folder', 'OUROBOROS_SKILLS_REPO_PATH', 'Extensions › Sources › Skill sources', 'skill-sources']]) {
        const found = searchSettings(query, entries), row = rowOf(resultsHtml(query, found), id);
        assert.deepEqual(found.filter((entry) => entry.id === id).map((entry) => [entry.where, entry.to]), [[where, to]]);
        assert.ok(row.includes(`data-settings-open="${to}"`) && row.includes(`>${where}</span>`), id);
        assert.doesNotMatch(row, /data-section-out|aria-label/, id);
    }
    // What lives elsewhere still leaves.
    assert.ok(rowOf(resultsHtml('Circles', searchSettings('Circles', entries)), 'home:circles').includes('data-section-out'));
});

test('a translated install finds a row by the words on its screen, and still by the English', () => {
    const memory = { 'Total budget': 'Общий бюджет', 'Paid work stops when known spend reaches it.': 'Платная работа останавливается на этой сумме.',
        Costs: 'Расходы', 'Skills folder': 'Папка навыков' };
    const translate = (text) => memory[text] ?? text;
    const entries = searchEntries({ forms: [] });
    assert.ok(ids('общий бюджет', entries, translate).includes('TOTAL_BUDGET'), 'by the translated name');
    assert.ok(ids('ОСТАНАВЛИВАЕТСЯ', entries, translate).includes('TOTAL_BUDGET'), 'by the translated meta, case-folded');
    assert.ok(ids('расходы', entries, translate).includes('OUROBOROS_PER_TASK_COST_USD'), 'by the translated page title');
    assert.ok(ids('папка', entries, translate).includes('OUROBOROS_SKILLS_REPO_PATH'));
    assert.ok(ids('total budget', entries, translate).includes('TOTAL_BUDGET'), 'the English words still find it');
    assert.deepEqual(ids('общий бюджет', entries, (text) => text), [], 'without the memory those words are nobody\'s');
});

test('search finds the existing Codex credit controls, without guessing which account to open', () => {
    const entries = searchEntries({ forms: [] });
    for (const words of ['credits', 'Allow credits', 'Turn off credits', 'Codex', 'Credits after included usage']) {
        const hits = searchSettings(words, entries);
        const hit = hits.find(entry => entry.id === 'door:codex-credits');
        assert.deepEqual([hit.to, hit.row], ['accounts/codex', '']);
        assert.match(resultsHtml(words, hits), /Accounts and keys › Codex › More on an account/);
    }
});

test('a form a skill registered is found by its title and its skill, and opens that skill\'s page', () => {
    const forms = [{ skill: 'live_conversation', name: 'Calls', sections: [{ section_id: 'config', title: 'Calls (beta)' }] }];
    const entries = searchEntries({ forms });
    const [hit] = searchSettings('calls (beta)', entries);
    assert.deepEqual([hit.id, hit.to, hit.where], ['skill:live_conversation:config', 'skill/live_conversation', 'Extensions › Calls']);
    assert.ok(ids('live_conversation', entries).includes('skill:live_conversation:config'));
    assert.ok(!ids('calls (beta)', searchEntries({ forms: [] })).length, 'only a registered form is listed');
});

test('the match is literal: no intents and no synonyms stand in for the words', () => {
    const entries = searchEntries({ forms: [] });
    // "spend less" names no row, alias or key, so it finds nothing; the Ask line carries it instead.
    assert.deepEqual(ids('spend less', entries), []);
    assert.deepEqual(ids('quieter', entries), []);
});

test('the last line asks Ouroboros with the words, whatever was found', () => {
    const none = resultsHtml('never email my clients', []);
    assert.match(none, /No setting has these words\./);
    assert.match(none, /data-settings-ask/);
    assert.match(none, /Ask Ouroboros: “never email my clients”/);
    const entries = searchEntries({ forms: [] });
    const some = resultsHtml(' Total budget ', searchSettings('Total budget', entries));
    assert.match(some, /data-settings-result="TOTAL_BUDGET"/);
    assert.match(some, /Ask Ouroboros: “Total budget”/, 'the words are carried trimmed');
    assert.ok(some.lastIndexOf('data-settings-ask') > some.lastIndexOf('data-settings-result'), 'the Ask line is the last line');
    assert.doesNotMatch(some, /No setting has these words/);
});
